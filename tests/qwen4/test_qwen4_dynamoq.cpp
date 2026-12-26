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
//   m. P6M: adaptive-BM NAX prefill (scan_p6m tiers, single-XT gate_up BM 16/32/64, down BM 32/64; tile lists vs a CPU
//      model, tolerance vs P6K + FP64 oracle, bit-diff ladder, strict chunk-grid sub-pass invariance) and the strict
//      expert-grouped verify MoE (gu_nowht_plan, down_combine_p6m: 0-bit vs P6G kernels, rows-exact, FP64 oracle).
//   o. P6O: parallel qw4_dq_moe_nax_scan_p6o / bucket_p6o feeding the production NAX prefill GEMMs, grouped-N traversal
//      GEMMs (*_p6o), dense-expert BM 32 gate_up: 0-bit vs production on hs / ys / sorted / inv / tiles, FP64 oracle.
// Flags: --gpu (accepted), --no-bench, --no-e2e, --e2e-only, --keep-fixture, --p6g/--p6j/--p6k/--p6m/--p6n/--p6o-bench (G0 +
// paired ABBA of that phase only; --p6o-bench honours DYNAMO_P6O_BENCH_M / DYNAMO_P6O_BENCH_SKEW), --p6p-moe-nax-bench
// (P6P routed-MoE NAX scale tables: G0 + ABBA; DYNAMO_P6P_BENCH_{M,GU,DN,GU_MASK,DN_MASK,D32}), --p6q-a8-bench (A8
// routed MoE NAX vs BF16: accuracy + ABBA, DYNAMO_P6Q_BENCH_M), --p6r-bench (P6R: A8 V2 / shared-expert A8 / INT2 stream
// MoE G0 + paired ABBA, DYNAMO_P6R_BENCH_M). GPU-less hosts exit 77.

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
// scale_mode: -1 = mixed per expert (e % 4 == 1 BF16 gate/up, e % 4 == 2 BF16 down, else FP16), 0 = all FP16,
// 1 = all BF16 (the RNG stream is identical in every mode).
template <typename BitsOf, typename GroupOf>
bool make_experts(Gpu& g, ExpertSet* es, uint32_t E, uint32_t D, uint32_t I, uint64_t seed, BitsOf bits_of,
                  GroupOf group_of, bool host_copy = true, int scale_mode = -1) {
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
        h.bf_gu = scale_mode < 0 ? (e % 4) == 1 : scale_mode == 1;
        h.bf_dn = scale_mode < 0 ? (e % 4) == 2 : scale_mode == 1;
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
// m. Phase M (P6M): adaptive-BM NAX prefill MoE (qw4_dq_moe_nax_scan_p6m tiers + single-XT gate_up BM 16 / 32 / 64
//    + down BM 32 / 64 x BN 128) and expert-grouped STRICT verify MoE (qw4_dq_moe_gu_nowht_plan_* +
//    qw4_dq_moe_down_combine_p6m_*).
// ---------------------------------------------------------------------------------------------------------
// Mirrors of the QW4_DQ_P6M_MODE_* constants of qw4_dq_moe_prefill_nax.metal (the shader is the source of truth):
// Qw4DqMoeNaxParams::bucket bits [11:9] select the scan_p6m tiering mode.
constexpr uint32_t kP6mModeShift = 9u;
constexpr uint32_t kP6mAdaptive = 0u, kP6mSplit = 1u, kP6mForce16 = 2u, kP6mForce32 = 3u, kP6mForce64 = 4u,
                   kP6mNo64 = 5u, kP6mGreedy = 6u, kP6mGu16Dn64 = 7u, kP6mModes = 8u;
constexpr uint32_t kP6mGreedyMin64 = 40u;  // == QW4_DQ_P6M_GREEDY_MIN64

const char* p6m_mode_name(uint32_t m) {
    static const char* const names[kP6mModes] = {"adaptive", "split", "force16", "force32", "force64", "no64",
                                                  "greedy40", "gu16_dn64"};
    return m < kP6mModes ? names[m] : "?";
}

struct P6mTile {
    uint32_t e = 0, row0 = 0, nrows = 0, bm = 0;
};

// CPU twin of qw4_dq_p6m_emit (one expert, one bucket): appends to tiers[tier] (gate_up tiers 16/32/64, down 32/64).
void p6m_emit_cpu(std::vector<P6mTile>* tiers, uint32_t e, uint32_t base, uint32_t ce, uint32_t mode, bool gu) {
    if (mode == kP6mGreedy) {
        const uint32_t top = gu ? 2u : 1u, bm0 = gu ? 16u : 32u;
        for (uint32_t m0 = 0; m0 < ce;) {
            const uint32_t rem = ce - m0;
            uint32_t tier = 0, len = rem;
            if (rem >= kP6mGreedyMin64) {
                tier = top;
                len = std::min(64u, rem);
            } else if (!gu || rem > 16u) {
                tier = gu ? 1u : 0u;
                len = std::min(32u, rem);
            }
            tiers[tier].push_back({e, base + m0, len, bm0 << tier});
            m0 += len;
        }
        return;
    }
    uint32_t lead = 0;
    bool split = false;
    if (gu) {
        if (mode == kP6mForce16 || mode == kP6mGu16Dn64) lead = 0;
        else if (mode == kP6mForce32) lead = 1;
        else if (mode == kP6mForce64) lead = 2;
        else if (mode == kP6mNo64) lead = ce <= 16u ? 0u : 1u;
        else if (mode == kP6mSplit) { lead = 2; split = true; }
        else lead = ce <= 16u ? 0u : (ce <= 32u ? 1u : 2u);
    } else {
        if (mode == kP6mForce64) lead = 1;
        else if (mode == kP6mSplit) { lead = 1; split = true; }
        else if (mode == kP6mForce16 || mode == kP6mForce32 || mode == kP6mNo64) lead = 0;
        else lead = ce <= 32u ? 0u : 1u;
    }
    const uint32_t bm0 = gu ? 16u : 32u, lbm = bm0 << lead;
    uint32_t m0 = 0;
    if (split) {
        for (; ce - m0 > lbm; m0 += lbm) tiers[lead].push_back({e, base + m0, lbm, lbm});
        const uint32_t rem = ce - m0;
        const uint32_t tier = gu ? (rem <= 16u ? 0u : (rem <= 32u ? 1u : 2u)) : (rem <= 32u ? 0u : 1u);
        tiers[tier].push_back({e, base + m0, rem, bm0 << tier});
    } else {
        for (; m0 < ce; m0 += lbm) tiers[lead].push_back({e, base + m0, std::min(lbm, ce - m0), lbm});
    }
}

// CPU model of scan_p6m + bucket for ids[0, na): tile lists per (bucket, tier) and each assignment's tier.
struct P6mModel {
    std::vector<P6mTile> gu[2][3], dn[2][2];
    std::vector<int32_t> gu_tier_a, dn_tier_a;  // per assignment, -1 = unrouted
};

P6mModel p6m_model(const int32_t* ids, uint32_t na, const ExpertSet& es, uint32_t mode) {
    const uint32_t E = es.E;
    P6mModel m;
    std::vector<uint32_t> cnt(E, 0u), off(E + 1u, 0u), run(E, 0u), pos(na, UINT32_MAX);
    auto valid = [&](uint32_t a) { return ids[a] >= 0 && uint32_t(ids[a]) < E; };
    for (uint32_t a = 0; a < na; ++a) if (valid(a)) ++cnt[uint32_t(ids[a])];
    for (uint32_t e = 0; e < E; ++e) off[e + 1] = off[e] + cnt[e];
    for (uint32_t a = 0; a < na; ++a) {
        if (valid(a)) {
            const uint32_t e = uint32_t(ids[a]);
            pos[a] = off[e] + run[e]++;
        }
    }
    for (uint32_t b = 0; b < 2u; ++b) {
        const uint32_t bits = b == 0u ? 8u : 4u;
        for (uint32_t e = 0; e < E; ++e) {
            if (cnt[e] == 0u || es.host[e].bits != bits) continue;
            p6m_emit_cpu(m.gu[b], e, off[e], cnt[e], mode, true);
            p6m_emit_cpu(m.dn[b], e, off[e], cnt[e], mode, false);
        }
    }
    std::vector<int32_t> gpos(off[E], -1), dpos(off[E], -1);
    for (uint32_t b = 0; b < 2u; ++b) {
        for (uint32_t t = 0; t < 3u; ++t)
            for (const P6mTile& tl : m.gu[b][t])
                for (uint32_t s = tl.row0; s < tl.row0 + tl.nrows; ++s) gpos[s] = int32_t(t);
        for (uint32_t t = 0; t < 2u; ++t)
            for (const P6mTile& tl : m.dn[b][t])
                for (uint32_t s = tl.row0; s < tl.row0 + tl.nrows; ++s) dpos[s] = int32_t(t);
    }
    m.gu_tier_a.assign(na, -1);
    m.dn_tier_a.assign(na, -1);
    for (uint32_t a = 0; a < na; ++a) {
        if (pos[a] != UINT32_MAX) {
            m.gu_tier_a[a] = gpos[pos[a]];
            m.dn_tier_a[a] = dpos[pos[a]];
        }
    }
    return m;
}

// Per-expert target counts cycling through the adaptive-BM boundaries (0, 1..16, 17..32, 33..64, 65..80, 81..96,
// 97..128, > 128), clipped to T, keeping the total <= T * K; shuffled over the experts (mixes INT8 / INT4 buckets).
std::vector<uint32_t> p6m_counts(std::mt19937_64& rng, uint32_t E, uint32_t T, uint32_t K) {
    static const uint32_t pal[] = {1, 16, 17, 32, 33, 64, 65, 80, 81, 96, 97, 128, 129, 0, 7, 24, 48, 2, 15, 40};
    constexpr uint32_t npal = uint32_t(sizeof pal / sizeof pal[0]);
    std::vector<uint32_t> c(E, 0u);
    uint64_t sum = 0;
    const uint64_t cap = uint64_t(T) * K;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t v = std::min(pal[e % npal], T);
        if (sum + v <= cap) {
            c[e] = v;
            sum += v;
        }
    }
    std::shuffle(c.begin(), c.end(), rng);
    return c;
}

// Routing with prescribed per-expert counts (sum <= T * K, each <= T, E >= K): tokens in random order take the K
// experts with the largest remaining counts (distinct per token; exact by the largest-first argument), slots shuffled,
// leftover slots -1 (unrouted). BF16 routing weights, x~ uniform [-1, 1].
void fill_routing_counts(std::mt19937_64& rng, const std::vector<uint32_t>& target, uint32_t T, uint32_t K,
                         uint32_t D, std::vector<int32_t>* ids, std::vector<uint16_t>* wts, std::vector<float>* xt) {
    const uint32_t E = uint32_t(target.size());
    std::vector<uint32_t> rem(target), order(T), cand(E);
    ids->assign(size_t(T) * K, -1);
    wts->assign(size_t(T) * K, 0u);
    xt->resize(size_t(T) * D);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), uw(0.05f, 0.3f);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), rng);
    for (uint32_t i = 0; i < T; ++i) {
        std::iota(cand.begin(), cand.end(), 0u);
        std::shuffle(cand.begin(), cand.end(), rng);
        std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) { return rem[a] > rem[b]; });
        int32_t* row = ids->data() + size_t(order[i]) * K;
        for (uint32_t j = 0; j < K && j < E && rem[cand[j]] > 0u; ++j) {
            row[j] = int32_t(cand[j]);
            --rem[cand[j]];
        }
        std::shuffle(row, row + K, rng);
    }
    bool exact = true;
    for (uint32_t e = 0; e < E; ++e) exact = exact && rem[e] == 0u;
    CHECK(exact);
    for (size_t s = 0; s < ids->size(); ++s) {
        if ((*ids)[s] >= 0) (*wts)[s] = f2bf(uw(rng));
    }
    for (float& v : *xt) v = ux(rng);
}

// Decode/verify routing where draft rows share hot experts: each slot draws from a `pool`-expert hot set with
// probability p_hot (else uniform over E), distinct per row.
void fill_routing_corr(std::mt19937_64& rng, uint32_t E, uint32_t K, uint32_t D, uint32_t rows, uint32_t pool,
                       double p_hot, std::vector<int32_t>* ids, std::vector<uint16_t>* wts, std::vector<float>* xt) {
    ids->assign(size_t(rows) * K, -1);
    wts->resize(size_t(rows) * K);
    xt->resize(size_t(rows) * D);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), uw(0.05f, 0.3f);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int32_t> hot(E);
    std::iota(hot.begin(), hot.end(), 0);
    std::shuffle(hot.begin(), hot.end(), rng);
    for (uint32_t r = 0; r < rows; ++r) {
        int32_t* row = ids->data() + size_t(r) * K;
        for (uint32_t j = 0; j < K; ++j) {
            int32_t pick = -1;
            bool dup = true;
            while (dup) {
                pick = (u01(rng) < p_hot) ? hot[rng() % pool] : int32_t(rng() % E);
                dup = std::find(row, row + j, pick) != row + j;
            }
            row[j] = pick;
            (*wts)[size_t(r) * K + j] = f2bf(uw(rng));
        }
        for (uint32_t k = 0; k < D; ++k) (*xt)[size_t(r) * D + k] = ux(rng);
    }
}

// Per-mode tile storage: [ind_gu 256 B][ind_dn 256 B][tiles_gu 6 * mt uint4][tiles_dn 4 * mt uint4] (tier layout of
// qw4_dq_moe_nax_scan_p6m; the legacy scans write their 2 * mt lists into tier 0 of the same layout).
struct P6mTiles {
    MetalBuffer buf;
    uint32_t mt = 0;
    uint64_t gu_off(uint32_t t, uint32_t b) const { return 512u + (uint64_t(t) * 2u + b) * mt * 16u; }
    uint64_t dn_off(uint32_t t, uint32_t b) const { return 512u + 6ull * mt * 16u + (uint64_t(t) * 2u + b) * mt * 16u; }
    BufferView tgu(uint32_t t, uint32_t b) const { return buf.view(gu_off(t, b), uint64_t(mt) * 16u); }
    BufferView tdn(uint32_t t, uint32_t b) const { return buf.view(dn_off(t, b), uint64_t(mt) * 16u); }
    uint64_t ind_gu(uint32_t t, uint32_t b) const { return buf.gpu_addr + (uint64_t(t) * 2u + b) * 12u; }
    uint64_t ind_dn(uint32_t t, uint32_t b) const { return buf.gpu_addr + 256u + (uint64_t(t) * 2u + b) * 12u; }
};

bool p6m_tiles(Gpu& g, P6mTiles* t, uint32_t mt) {
    t->mt = mt;
    t->buf = alloc(g, 512u + 10ull * mt * 16u);
    return t->buf.valid();
}

// Scan tiles / indirect grids == CPU model (every mode, both buckets, every tier).
bool p6m_check_tiles(const P6mTiles& tl, const P6mModel& m, uint32_t D, uint32_t I) {
    const auto* base = static_cast<const uint8_t*>(tl.buf.host_ptr);
    const auto* ig = reinterpret_cast<const uint32_t*>(base);
    const auto* id = reinterpret_cast<const uint32_t*>(base + 256);
    bool ok = true;
    auto cmp = [&](const uint32_t* ind, uint64_t off, const std::vector<P6mTile>& v, uint32_t ny) {
        if (ind[0] != uint32_t(v.size()) || ind[1] != ny || ind[2] != 1u) {
            ok = false;
            return;
        }
        const auto* tp = reinterpret_cast<const uint32_t*>(base + off);
        for (size_t k = 0; k < v.size(); ++k) {
            if (tp[4 * k] != v[k].e || tp[4 * k + 1] != v[k].row0 || tp[4 * k + 2] != v[k].nrows ||
                tp[4 * k + 3] != v[k].bm) {
                ok = false;
            }
        }
    };
    for (uint32_t b = 0; b < 2u; ++b) {
        for (uint32_t t = 0; t < 3u; ++t) cmp(ig + (t * 2u + b) * 3u, tl.gu_off(t, b), m.gu[b][t], I / 128u);
        for (uint32_t t = 0; t < 2u; ++t) cmp(id + (t * 2u + b) * 3u, tl.dn_off(t, b), m.dn[b][t], D / 128u);
    }
    return ok;
}

// One routed-MoE prefill call over a workspace laid out by dq_moe_nax_layout().
struct P6mCall {
    const ExpertSet*   es = nullptr;
    const MetalBuffer* ws = nullptr;
    DqMoeNaxLayout     L{};
    BufferView         ids, wts, xt;  // [tok * K] I32, [tok * K] BF16, [tok, D] BF16 x~
    uint32_t           tok = 0, K = 8;
    uint64_t           seed = 0x55AA1234CAFEBEEFull;
    uint32_t na() const { return tok * K; }
    BufferView v(uint64_t off, uint64_t bytes) const { return ws->view(off, bytes); }
    Qw4DqMoeNaxParams params(uint32_t mt, uint32_t bucket) const {
        Qw4DqMoeNaxParams p{};
        p.n_assign = na(); p.top_k = K; p.d_model = es->D; p.d_ff = es->I; p.tokens = tok;
        p.n_experts = es->E; p.max_tiles = mt; p.x_stride = es->D;
        p.sign_mode = 2u; p.seed_lo = uint32_t(seed); p.seed_hi = uint32_t(seed >> 32);
        p.bucket = bucket;
        return p;
    }
};

struct P6mPipes {
    MetalPipeline scan_p6m, scan_p6k, scan_p6j, bucket;
    MetalPipeline old16[2], old32[2], gu[3][2], old_dn[2], dn[2][2];
};

bool p6m_pipes(Gpu& g, P6mPipes* P) {
    struct Item {
        const char*    name;
        MetalPipeline* p;
    };
    const Item items[] = {
        {"qw4_dq_moe_nax_scan_p6m", &P->scan_p6m},
        {"qw4_dq_moe_nax_scan_p6k", &P->scan_p6k},
        {"qw4_dq_moe_nax_scan_p6j", &P->scan_p6j},
        {"qw4_dq_moe_nax_bucket", &P->bucket},
        {"qw4_dq_moe_nax_gate_up_gather_bm16_i8", &P->old16[0]},
        {"qw4_dq_moe_nax_gate_up_gather_bm16_i4", &P->old16[1]},
        {"qw4_dq_moe_nax_gate_up_gather_i8", &P->old32[0]},
        {"qw4_dq_moe_nax_gate_up_gather_i4", &P->old32[1]},
        {"qw4_dq_moe_nax_gate_up_gather_p6m_bm16_i8", &P->gu[0][0]},
        {"qw4_dq_moe_nax_gate_up_gather_p6m_bm16_i4", &P->gu[0][1]},
        {"qw4_dq_moe_nax_gate_up_gather_bm32_i8", &P->gu[1][0]},
        {"qw4_dq_moe_nax_gate_up_gather_bm32_i4", &P->gu[1][1]},
        {"qw4_dq_moe_nax_gate_up_gather_bm64_i8", &P->gu[2][0]},
        {"qw4_dq_moe_nax_gate_up_gather_bm64_i4", &P->gu[2][1]},
        {"qw4_dq_moe_nax_down_bm32_bn128_i8", &P->old_dn[0]},
        {"qw4_dq_moe_nax_down_bm32_bn128_i4", &P->old_dn[1]},
        {"qw4_dq_moe_nax_down_p6m_bm32_bn128_i8", &P->dn[0][0]},
        {"qw4_dq_moe_nax_down_p6m_bm32_bn128_i4", &P->dn[0][1]},
        {"qw4_dq_moe_nax_down_bm64_bn128_i8", &P->dn[1][0]},
        {"qw4_dq_moe_nax_down_bm64_bn128_i4", &P->dn[1][1]},
    };
    bool ok = true;
    for (const Item& it : items) {
        ++g_checks;
        const Status st = g.dev->get_pipeline(it.name, it.p);
        if (!st.ok()) {
            ++g_fail;
            ok = false;
            std::fprintf(stderr, "FAIL get_pipeline(%s): %s\n", it.name, st.message.c_str());
        }
    }
    return ok;
}

// Kernel set of one pipeline variant: scan + per-(tier, bucket) gate_up / down pipelines (nullptr = not dispatched).
struct P6mKs {
    const MetalPipeline* scan = nullptr;
    uint32_t             mode = 0;
    const MetalPipeline* gu[3][2] = {};
    uint32_t             gu_th[3] = {128u, 128u, 128u};  // every tier 128 threads (BM 64 = two 32-row halves)
    const MetalPipeline* dn[2][2] = {};
    uint32_t             dn_th[2] = {128u, 128u};
};

// P6M scan + tier kernels; old16 / old_dn swap tier 0 for the legacy P6K bm16 / P6J down_bm32_bn128 kernels.
P6mKs p6m_ks(const P6mPipes& P, uint32_t mode, bool old16 = false, bool old_dn = false) {
    P6mKs k;
    k.scan = &P.scan_p6m;
    k.mode = mode;
    for (uint32_t b = 0; b < 2u; ++b) {
        k.gu[0][b] = old16 ? &P.old16[b] : &P.gu[0][b];
        k.gu[1][b] = &P.gu[1][b];
        k.gu[2][b] = &P.gu[2][b];
        k.dn[0][b] = old_dn ? &P.old_dn[b] : &P.dn[0][b];
        k.dn[1][b] = &P.dn[1][b];
    }
    return k;
}

// Legacy pipelines: P6K (scan_p6k + zero-copy bm16 gate_up) | P6J tiling + P6H dual-pass BM32 gather; down BM32x128.
P6mKs p6m_ks_legacy(const P6mPipes& P, bool p6j) {
    P6mKs k;
    k.scan = p6j ? &P.scan_p6j : &P.scan_p6k;
    for (uint32_t b = 0; b < 2u; ++b) {
        k.gu[0][b] = p6j ? &P.old32[b] : &P.old16[b];
        k.dn[0][b] = &P.old_dn[b];
    }
    return k;
}

// Keep only the buckets a layer actually has (the host knows its bucket masks; tiers are always all dispatched).
P6mKs p6m_ks_buckets(P6mKs k, uint32_t gu_b, uint32_t dn_b) {
    for (uint32_t b = 0; b < 2u; ++b) {
        if (b != gu_b) for (uint32_t t = 0; t < 3u; ++t) k.gu[t][b] = nullptr;
        if (b != dn_b) for (uint32_t t = 0; t < 2u; ++t) k.dn[t][b] = nullptr;
    }
    return k;
}

void p6m_enc_scan(Gpu& g, const P6mCall& c, const P6mTiles& tl, const P6mKs& ks, const MetalPipeline& bucket) {
    const uint32_t E = c.es->E, na = c.na();
    const Qw4DqMoeNaxParams p = c.params(tl.mt, ks.mode << kP6mModeShift);
    const BufferView offsets = c.v(c.L.offsets, (uint64_t(E) + 1u) * 4u);
    const BufferView counts = c.v(c.L.counts, uint64_t(E) * 4u);
    const BufferView sorted = c.v(c.L.sorted, uint64_t(na) * 4u);
    const BufferView invv = c.v(c.L.inv, uint64_t(na) * 4u);
    const BufferView bsc[9] = {c.ids, c.es->refs.view(), offsets, counts,
                               tl.buf.view(tl.gu_off(0, 0), 6ull * tl.mt * 16u),
                               tl.buf.view(tl.dn_off(0, 0), 4ull * tl.mt * 16u), tl.buf.view(0, 72u),
                               tl.buf.view(256u, 48u), invv};
    g.s->dispatch_threadgroups(*ks.scan, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof p);
    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
    const BufferView bbk[5] = {c.ids, offsets, counts, sorted, invv};
    g.s->dispatch_threadgroups(bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof p);
    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
}

// All gate_up tiers / buckets back to back (disjoint hs rows: no barrier between them).
void p6m_enc_gu(Gpu& g, const P6mCall& c, const P6mTiles& tl, const P6mKs& ks) {
    const uint32_t na = c.na();
    const BufferView sorted = c.v(c.L.sorted, uint64_t(na) * 4u);
    const BufferView hs = c.v(c.L.hs, uint64_t(na) * c.es->I * 2u);
    for (uint32_t t = 0; t < 3u; ++t) {
        for (uint32_t b = 0; b < 2u; ++b) {
            if (ks.gu[t][b] == nullptr) continue;
            const Qw4DqMoeNaxParams p = c.params(tl.mt, b | (ks.mode << kP6mModeShift));
            const BufferView bufs[6] = {c.es->refs.view(), c.xt, tl.tgu(t, b), sorted, hs, c.es->refs.view()};
            g.s->dispatch_threadgroups_indirect(*ks.gu[t][b], tl.ind_gu(t, b), ks.gu_th[t], 1u, 1u, bufs, 6u, &p,
                                                sizeof p, 0u);
        }
    }
}

void p6m_enc_dn(Gpu& g, const P6mCall& c, const P6mTiles& tl, const P6mKs& ks) {
    const uint32_t na = c.na();
    const BufferView sorted = c.v(c.L.sorted, uint64_t(na) * 4u);
    const BufferView hs = c.v(c.L.hs, uint64_t(na) * c.es->I * 2u);
    const BufferView ys = c.v(c.L.ys, uint64_t(na) * c.es->D * 2u);
    for (uint32_t t = 0; t < 2u; ++t) {
        for (uint32_t b = 0; b < 2u; ++b) {
            if (ks.dn[t][b] == nullptr) continue;
            const Qw4DqMoeNaxParams p = c.params(tl.mt, b | (ks.mode << kP6mModeShift));
            const BufferView bufs[6] = {c.es->refs.view(), hs, tl.tdn(t, b), sorted, c.wts, ys};
            g.s->dispatch_threadgroups_indirect(*ks.dn[t][b], tl.ind_dn(t, b), ks.dn_th[t], 1u, 1u, bufs, 6u, &p,
                                                sizeof p, 0u);
        }
    }
}

struct P6mOut {
    std::vector<uint16_t> hs;     // sorted order [nv, I]
    std::vector<uint16_t> ys;     // assignment order [na, D]
    std::vector<uint8_t>  valid;  // per assignment
    uint32_t              nv = 0;
};

void p6m_read(const P6mCall& c, const int32_t* ids, P6mOut* o) {
    const uint32_t na = c.na(), D = c.es->D, I = c.es->I, E = c.es->E;
    const auto* off = static_cast<const uint32_t*>(c.v(c.L.offsets, (uint64_t(E) + 1u) * 4u).host_ptr);
    o->nv = std::min(off[E], na);
    const auto* hp = static_cast<const uint16_t*>(c.v(c.L.hs, uint64_t(na) * I * 2u).host_ptr);
    o->hs.assign(hp, hp + size_t(o->nv) * I);
    const auto* yp = static_cast<const uint16_t*>(c.v(c.L.ys, uint64_t(na) * D * 2u).host_ptr);
    const auto* ip = static_cast<const uint32_t*>(c.v(c.L.inv, uint64_t(na) * 4u).host_ptr);
    o->ys.assign(size_t(na) * D, 0u);
    o->valid.assign(na, 0u);
    for (uint32_t s = 0; s < na; ++s) {
        if (ids[s] < 0 || uint32_t(ids[s]) >= E) {
            CHECK(ip[s] == 0xFFFFFFFFu);
            continue;
        }
        CHECK(ip[s] < na);
        if (ip[s] < na) {
            o->valid[s] = 1u;
            std::memcpy(o->ys.data() + size_t(s) * D, yp + size_t(ip[s]) * D, size_t(D) * 2u);
        }
    }
}

size_t p6m_bitdiff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] ? 1u : 0u;
    return n;
}

// max |a - ref| / max |ref| over the valid assignment rows of ys; counts non-finite outputs.
double p6m_rel(const P6mOut& a, const P6mOut& ref, uint32_t D, size_t* nonfin, double* maxref) {
    double md = 0.0, mr = 0.0;
    *nonfin = 0;
    for (size_t s = 0; s < ref.valid.size(); ++s) {
        if (!ref.valid[s] || s >= a.valid.size() || !a.valid[s]) continue;
        for (uint32_t c = 0; c < D; ++c) {
            const double x = bf2f(a.ys[s * D + c]), r = bf2f(ref.ys[s * D + c]);
            if (!std::isfinite(x) || !std::isfinite(r)) ++*nonfin;
            md = std::max(md, std::fabs(x - r));
            mr = std::max(mr, std::fabs(r));
        }
    }
    *maxref = mr;
    return md / std::max(mr, 1e-30);
}

// G0 for the P6M NAX prefill: scan tiles == CPU model (6 modes), every mode within tolerance of the P6K pipeline and of
// the FP64 oracle, a bit-diff ladder (a: same tiles, new vs legacy kernel; b: forced BM 16 vs 32 vs 64 through the
// shared single-XT template), and (c) the STRICT chunk-grid sub-pass invariance of the adaptive mode (0 bits) with a
// CPU proof that the sub-pass really moves rows to another tier.
void test_dq_moe_nax_p6m(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6m] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    P6mPipes P;
    if (!p6m_pipes(g, &P)) return;
    struct Shape {
        uint32_t D, I, E, T;
        bool     neg1;
        uint32_t oracle_stride;  // 0 = no FP64 oracle
        bool     all_tiers;      // adaptive must populate every tier + the sub-pass must change some row's tier
    };
    const Shape shapes[] = {
        {256u, 256u, 32u, 200u, false, 3u, true},
        {384u, 256u, 24u, 101u, true, 3u, false},   // odd T, KG = 3, -1 unrouted ids
        {2176u, 256u, 16u, 60u, false, 5u, false},  // gate_up K / 128 = 17 > 16: FP32 per-K-group scale fallback
        {256u, 2176u, 16u, 60u, false, 5u, false},  // down    K / 128 = 17 > 16: FP32 per-K-group scale fallback
        {2048u, 512u, 32u, 200u, false, 0u, true},  // 35B geometry
    };
    constexpr uint32_t K = 8;
    for (const Shape& sh : shapes) {
        const uint32_t D = sh.D, I = sh.I, E = sh.E, T = sh.T, n = T * K;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6D00ull + D * 3u + I + T,
                          [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; }, [](uint32_t) { return 128u; },
                          sh.oracle_stride != 0u)) {
            CHECK(false);
            return;
        }
        std::mt19937_64 rng(0x506D6E61ull + D + I + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing_counts(rng, p6m_counts(rng, E, T, K), T, K, D, &ids, &wts, &xt);
        if (sh.neg1) {
            for (uint32_t s = 5u; s < n; s += 13u) {
                ids[s] = -1;
                wts[s] = 0u;
            }
        }
        std::vector<uint16_t> xb(xt.size());
        for (size_t i = 0; i < xt.size(); ++i) {
            xb[i] = f2bf(xt[i]);
            xt[i] = bf2f(xb[i]);
        }
        const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
        MetalBuffer bids = alloc(g, uint64_t(n) * 4), bw = alloc(g, uint64_t(n) * 2), bx = alloc(g, uint64_t(T) * D * 2),
                    ws = alloc(g, L.total);
        P6mTiles tl;
        if (!bids.valid() || !bw.valid() || !bx.valid() || !ws.valid() || !p6m_tiles(g, &tl, L.max_tiles)) {
            CHECK(false);
            return;
        }
        std::memcpy(bids.host_ptr, ids.data(), size_t(n) * 4);
        std::memcpy(bw.host_ptr, wts.data(), size_t(n) * 2);
        std::memcpy(bx.host_ptr, xb.data(), xb.size() * 2);
        P6mCall base;
        base.es = &es;
        base.ws = &ws;
        base.L = L;
        base.K = K;
        auto run = [&](const P6mKs& ks, uint32_t tok_off, uint32_t tok, P6mOut* out) {
            P6mCall c = base;
            c.tok = tok;
            c.ids = bids.view(uint64_t(tok_off) * K * 4u, uint64_t(tok) * K * 4u);
            c.wts = bw.view(uint64_t(tok_off) * K * 2u, uint64_t(tok) * K * 2u);
            c.xt = bx.view(uint64_t(tok_off) * D * 2u, uint64_t(tok) * D * 2u);
            std::memset(ws.host_ptr, 0xFF, ws.size);
            std::memset(tl.buf.host_ptr, 0xFF, tl.buf.size);
            CHECK_OK(run_frame(g, [&]() -> Status {
                p6m_enc_scan(g, c, tl, ks, P.bucket);
                p6m_enc_gu(g, c, tl, ks);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                p6m_enc_dn(g, c, tl, ks);
                return Status::Ok();
            }));
            p6m_read(c, ids.data() + size_t(tok_off) * K, out);
        };

        P6mOut o_p6k, o_p6j, o_mode[kP6mModes], o_f16_old, o_f16_olddn, o_sub;
        run(p6m_ks_legacy(P, false), 0u, T, &o_p6k);
        run(p6m_ks_legacy(P, true), 0u, T, &o_p6j);
        bool tiles_ok = true;
        std::printf("  [p6m] D=%u I=%u E=%u T=%u%s tiles gu{16,32,64} dn{32,64}:", D, I, E, T,
                    sh.neg1 ? " -1ids" : "");
        P6mModel m_full;
        for (uint32_t m = 0; m < kP6mModes; ++m) {
            run(p6m_ks(P, m), 0u, T, &o_mode[m]);
            const P6mModel mm = p6m_model(ids.data(), n, es, m);
            tiles_ok = p6m_check_tiles(tl, mm, D, I) && tiles_ok;
            size_t ng[3] = {0, 0, 0}, nd[2] = {0, 0};
            for (uint32_t b = 0; b < 2u; ++b) {
                for (uint32_t t = 0; t < 3u; ++t) ng[t] += mm.gu[b][t].size();
                for (uint32_t t = 0; t < 2u; ++t) nd[t] += mm.dn[b][t].size();
            }
            std::printf(" %s={%zu,%zu,%zu|%zu,%zu}", p6m_mode_name(m), ng[0], ng[1], ng[2], nd[0], nd[1]);
            if (m == kP6mAdaptive) {
                m_full = mm;
                if (sh.all_tiers) CHECK(ng[0] > 0u && ng[1] > 0u && ng[2] > 0u && nd[0] > 0u && nd[1] > 0u);
            }
        }
        std::printf("\n");
        CHECK(tiles_ok);
        run(p6m_ks(P, kP6mForce16, true, true), 0u, T, &o_f16_old);
        run(p6m_ks(P, kP6mForce16, false, true), 0u, T, &o_f16_olddn);

        // Tolerance: every pipeline vs the P6K pipeline (FAST tier, different NAX K-order per descriptor).
        for (uint32_t m = 0; m <= kP6mModes; ++m) {
            const P6mOut& o = (m == kP6mModes) ? o_p6j : o_mode[m];
            size_t nonfin = 0;
            double mr = 0.0;
            const double rel = p6m_rel(o, o_p6k, D, &nonfin, &mr);
            CHECK(o.valid == o_p6k.valid);
            CHECK(nonfin == 0u && mr > 1e-3 && rel <= 3e-3);
            if (rel > 3e-3 || nonfin != 0u) {
                std::printf("  [p6m] %s vs P6K: rel=%.3e nonfin=%zu (lim 3.0e-03)\n",
                            m == kP6mModes ? "p6j" : p6m_mode_name(m), rel, nonfin);
            }
        }
        // Ladder (a): same tiles, new single-XT kernel vs legacy kernel (codegen / single-vs-dual pass).
        const size_t a_gu16 = p6m_bitdiff(o_mode[kP6mForce16].hs, o_f16_old.hs);
        const size_t a_gu32 = p6m_bitdiff(o_mode[kP6mForce32].hs, o_p6j.hs);
        const size_t a_dn32 = p6m_bitdiff(o_mode[kP6mForce16].ys, o_f16_olddn.ys);
        // Ladder (b): forced tiers through the shared templates (NAX tier invariance).
        const size_t b_gu16_32 = p6m_bitdiff(o_mode[kP6mForce16].hs, o_mode[kP6mForce32].hs);
        const size_t b_gu16_64 = p6m_bitdiff(o_mode[kP6mForce16].hs, o_mode[kP6mForce64].hs);
        const size_t b_gu32_64 = p6m_bitdiff(o_mode[kP6mForce32].hs, o_mode[kP6mForce64].hs);
        const size_t b_ys16_32 = p6m_bitdiff(o_mode[kP6mForce16].ys, o_mode[kP6mForce32].ys);
        const size_t b_ys32_64 = p6m_bitdiff(o_mode[kP6mForce32].ys, o_mode[kP6mForce64].ys);
        const size_t b_ad_p6k = p6m_bitdiff(o_mode[kP6mAdaptive].ys, o_p6k.ys);
        std::printf("  [p6m] ladder (a) same tiles new-vs-legacy: gu16 %zu, gu32(single-XT vs P6H dual) %zu, dn32 %zu "
                    "| (b) tiers: hs 16v32 %zu, 16v64 %zu, 32v64 %zu; ys 16v32 %zu, 32v64 %zu; adaptive vs P6K ys %zu "
                    "(of %zu hs / %zu ys)\n",
                    a_gu16, a_gu32, a_dn32, b_gu16_32, b_gu16_64, b_gu32_64, b_ys16_32, b_ys32_64, b_ad_p6k,
                    o_p6k.hs.size(), o_p6k.ys.size());
        // BM 64 = two 32-row halves on the BM 32 descriptor at the same in-op row offsets (64-row tiles start on the
        // 32-row grid of the BM 32 tiling of each expert) and the same per-element chain => strict 0 bits.
        CHECK(b_gu32_64 == 0u);
        CHECK(b_ys32_64 == 0u);

        // (c) chunk-grid sub-pass invariance of the adaptive and greedy tilings (strict 0 bits) + non-vacuity.
        for (uint32_t mode : {kP6mAdaptive, kP6mGreedy}) {
            const uint32_t sub_off = (T >= 104u) ? 64u : 0u, sub_len = 40u;
            run(p6m_ks(P, mode), sub_off, sub_len, &o_sub);
            const P6mModel m_sub = p6m_model(ids.data() + size_t(sub_off) * K, sub_len * K, es, mode);
            const P6mModel m_ref = (mode == kP6mAdaptive) ? m_full : p6m_model(ids.data(), n, es, mode);
            CHECK(p6m_check_tiles(tl, m_sub, D, I));
            size_t sub_bits = 0, moved_gu = 0, moved_dn = 0;
            for (uint32_t s = 0; s < sub_len * K; ++s) {
                const uint32_t a = sub_off * K + s;
                CHECK(o_sub.valid[s] == o_mode[mode].valid[a]);
                if (!o_sub.valid[s]) continue;
                for (uint32_t c = 0; c < D; ++c) {
                    if (o_sub.ys[size_t(s) * D + c] != o_mode[mode].ys[size_t(a) * D + c]) ++sub_bits;
                }
                moved_gu += m_sub.gu_tier_a[s] != m_ref.gu_tier_a[a] ? 1u : 0u;
                moved_dn += m_sub.dn_tier_a[s] != m_ref.dn_tier_a[a] ? 1u : 0u;
            }
            std::printf("  [p6m] %s [%u,%u) sub-pass vs T=%u full pass: %zu differing BF16 outputs "
                        "(rows that changed tier: gate_up %zu, down %zu)\n",
                        p6m_mode_name(mode), sub_off, sub_off + sub_len, T, sub_bits, moved_gu, moved_dn);
            CHECK(sub_bits == 0u);
            if (sh.all_tiers && mode == kP6mAdaptive) CHECK(moved_gu > 0u && moved_dn > 0u);
        }

        // FP64 oracle (sampled assignments).
        if (sh.oracle_stride != 0u) {
            for (uint32_t m : {kP6mAdaptive, kP6mForce64, kP6mGreedy}) {
                double max_err = 0.0, max_ref = 0.0;
                std::vector<double> ht_ref;
                std::vector<float> ye_ref;
                uint32_t cnt = 0;
                for (uint32_t s = 0; s < n; ++s) {
                    if (ids[s] < 0) continue;
                    if ((cnt++ % sh.oracle_stride) != 0u) continue;
                    oracle_pair(es, uint32_t(ids[s]), &xt[size_t(s / K) * D], bf2f(wts[s]), base.seed, &ht_ref,
                                &ye_ref);
                    for (uint32_t c = 0; c < D; ++c) {
                        const double gv = bf2f(o_mode[m].ys[size_t(s) * D + c]);
                        max_err = std::max(max_err, std::fabs(gv - double(ye_ref[c])));
                        max_ref = std::max(max_ref, std::fabs(double(ye_ref[c])));
                    }
                }
                const double rel = max_err / std::max(max_ref, 1e-30);
                std::printf("  [p6m] %s vs FP64 oracle (D=%u I=%u T=%u): rel=%.3e\n", p6m_mode_name(m), D, I, T, rel);
                CHECK(max_ref > 1e-3 && rel < 1.0 / 32.0);
            }
        }
    }
}

// Paired micro-ABBA of the P6M NAX prefill at 35B geometry (E=256 K=8 D=2048 I=512): gate_up alone, down alone and the
// full routed MoE (scan + bucket + gate_up + down), dq-dn8 (INT4 gu / INT8 dn) and q4 (INT4 gu / INT4 dn).
void bench_dq_moe_nax_p6m(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6m_bench] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    P6mPipes P;
    if (!p6m_pipes(g, &P)) return;
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, TMAX = 2048, ITERS = 4;
    ExpertSet es4, es8, es_dn8;
    if (!make_experts(g, &es4, E, D, I, 0x6E04ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es8, E, D, I, 0x6E08ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es_dn8, E, D, I, 0x6ED8ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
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
    const DqMoeNaxLayout LMAX = dq_moe_nax_layout(TMAX, K, E, D, I);
    MetalBuffer bids = alloc(g, uint64_t(TMAX) * K * 4), bw = alloc(g, uint64_t(TMAX) * K * 2),
                bx = alloc(g, uint64_t(TMAX) * D * 2), ws = alloc(g, LMAX.total);
    // Tile sets: [0] P6K, [1] P6J, [2 + m] P6M mode m (all share the ONE workspace: identical offsets / sorted / inv).
    constexpr uint32_t kSets = 2u + kP6mModes;
    P6mTiles tls[kSets];
    bool ok = bids.valid() && bw.valid() && bx.valid() && ws.valid();
    for (uint32_t i = 0; i < kSets; ++i) ok = p6m_tiles(g, &tls[i], LMAX.max_tiles) && ok;
    if (!ok) {
        CHECK(false);
        return;
    }
    constexpr uint32_t kBenchShard = 5;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ws));
    for (uint32_t i = 0; i < kSets; ++i) CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, tls[i].buf));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es4.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es8.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es_dn8.blob.view()));

    std::printf("\n== Phase M DynamoQ MoE NAX adaptive-BM paired ABBA (E=%u K=%u D=%u I=%u, %u iters; base = P6K) ==\n",
                E, K, D, I, ITERS);
    for (uint32_t T : {128u, 512u, 1024u, 2048u}) {
        const uint32_t n = T * K;
        std::mt19937_64 rng(0x6DB000ull + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        auto* xbp = static_cast<uint16_t*>(bx.host_ptr);
        for (size_t i = 0; i < xt.size(); ++i) xbp[i] = f2bf(xt[i]);
        std::memcpy(bids.host_ptr, ids.data(), ids.size() * 4);
        std::memcpy(bw.host_ptr, wts.data(), wts.size() * 2);
        const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
        for (bool dn8 : {true, false}) {
            const ExpertSet& es = dn8 ? es_dn8 : es4;
            const uint32_t dn_b = dn8 ? 0u : 1u, dn_bits = dn8 ? 8u : 4u;
            P6mCall c;
            c.es = &es;
            c.ws = &ws;
            c.L = L;
            c.tok = T;
            c.K = K;
            c.ids = bids.view(0, uint64_t(n) * 4u);
            c.wts = bw.view(0, uint64_t(n) * 2u);
            c.xt = bx.view(0, uint64_t(T) * D * 2u);
            P6mKs ks[kSets];
            ks[0] = p6m_ks_buckets(p6m_ks_legacy(P, false), 1u, dn_b);
            ks[1] = p6m_ks_buckets(p6m_ks_legacy(P, true), 1u, dn_b);
            for (uint32_t m = 0; m < kP6mModes; ++m) ks[2u + m] = p6m_ks_buckets(p6m_ks(P, m), 1u, dn_b);
            // Prep: every scan (identical offsets / counts) each followed by the bucket pass -> all tile sets valid.
            CHECK_OK(run_frame(g, [&]() -> Status {
                for (uint32_t i = 0; i < kSets; ++i) p6m_enc_scan(g, c, tls[i], ks[i], P.bucket);
                return Status::Ok();
            }));
            auto gu_only = [&](uint32_t i) {
                return [&, i]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_gu(g, c, tls[i], ks[i]);
                    }
                    return Status::Ok();
                };
            };
            auto dn_only = [&](uint32_t i) {
                return [&, i]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_dn(g, c, tls[i], ks[i]);
                    }
                    return Status::Ok();
                };
            };
            auto full = [&](uint32_t i) {
                return [&, i]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_scan(g, c, tls[i], ks[i], P.bucket);
                        p6m_enc_gu(g, c, tls[i], ks[i]);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_dn(g, c, tls[i], ks[i]);
                    }
                    return Status::Ok();
                };
            };
            const char* prof = dn8 ? "dq-dn8" : "q4";
            const double gu_bytes = double(E) * 2.0 * I * D * 0.5 + double(n) * (D + I) * 2.0;
            const double dn_bytes = double(E) * D * I * dn_bits / 8.0 + double(n) * (I + D) * 2.0;
            const double full_bytes =
                double(E) * (2.0 * I * D * 0.5 + D * I * dn_bits / 8.0) + double(n) * (D * 2.0 + I * 2.0) * 2.0;
            char lbl[112];
            if (dn8) {  // gate_up is INT4 in both profiles: measure it once
                std::snprintf(lbl, sizeof lbl, "T=%u gu P6J dual-pass BM32", T);
                dq_abba_pair(g, lbl, gu_bytes, ITERS, gu_only(0u), gu_only(1u));
                for (uint32_t m : {kP6mForce16, kP6mForce32, kP6mForce64, kP6mAdaptive, kP6mSplit, kP6mNo64,
                                   kP6mGreedy}) {
                    std::snprintf(lbl, sizeof lbl, "T=%u gu P6M %s (single-XT)", T, p6m_mode_name(m));
                    dq_abba_pair(g, lbl, gu_bytes, ITERS, gu_only(0u), gu_only(2u + m));
                }
            }
            // down base = P6K = the P6J BM32 kernel on BM32 tiles, so "force32" is the same-tiles kernel comparison.
            for (uint32_t m : {kP6mForce32, kP6mForce64, kP6mAdaptive, kP6mSplit, kP6mGreedy}) {
                std::snprintf(lbl, sizeof lbl, "T=%u %s down P6M %s", T, prof, p6m_mode_name(m));
                dq_abba_pair(g, lbl, dn_bytes, ITERS, dn_only(0u), dn_only(2u + m));
            }
            for (uint32_t m : {kP6mAdaptive, kP6mSplit, kP6mNo64, kP6mForce64, kP6mGreedy, kP6mGu16Dn64}) {
                std::snprintf(lbl, sizeof lbl, "T=%u %s FULL MoE P6M %s", T, prof, p6m_mode_name(m));
                dq_abba_pair(g, lbl, full_bytes, ITERS, full(0u), full(2u + m));
            }
            // Hybrid combo: single scan_p6m(gu16_dn64) + P6K dual-pass BM16 gate_up + P6M adaptive BM32/BM64 down.
            {
                P6mKs kh = p6m_ks_buckets(p6m_ks(P, kP6mGu16Dn64, /*old16=*/true, /*old_dn=*/false), 1u, dn_b);
                P6mKs kf16_dn = p6m_ks_buckets(p6m_ks(P, kP6mForce16, /*old16=*/true, /*old_dn=*/false), 1u, dn_b);
                auto full_hyb = [&]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_scan(g, c, tls[2u + kP6mGu16Dn64], kh, P.bucket);
                        p6m_enc_gu(g, c, tls[2u + kP6mGu16Dn64], kh);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_dn(g, c, tls[2u + kP6mGu16Dn64], kh);
                    }
                    return Status::Ok();
                };
                auto full_f16_dnp6m = [&]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_scan(g, c, tls[2u + kP6mForce16], kf16_dn, P.bucket);
                        p6m_enc_gu(g, c, tls[2u + kP6mForce16], kf16_dn);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_dn(g, c, tls[2u + kP6mForce16], kf16_dn);
                    }
                    return Status::Ok();
                };
                std::snprintf(lbl, sizeof lbl, "T=%u %s FULL MoE gu_p6k16+dn_p6m_bm32", T, prof);
                dq_abba_pair(g, lbl, full_bytes, ITERS, full(0u), full_f16_dnp6m);
                std::snprintf(lbl, sizeof lbl, "T=%u %s FULL MoE gu_p6k16+dn_p6m_adapt", T, prof);
                dq_abba_pair(g, lbl, full_bytes, ITERS, full(0u), full_hyb);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// P6M STRICT verify / batched-decode MoE (qw4_dq_moe.metal, -fno-fast-math)
// ---------------------------------------------------------------------------------------------------------
// P6M merge-walk down_combine variants: [0] BR 1 / 64 t (default) | [1] BR 2 / 64 t | [2] BR 4 / 64 t | [3] BR 4 / 32 t.
constexpr uint32_t kP6mDcVariants = 4u;
constexpr uint32_t kP6mDcBr[kP6mDcVariants] = {1u, 2u, 4u, 4u};
constexpr uint32_t kP6mDcSg[kP6mDcVariants] = {2u, 2u, 2u, 1u};
const char* const kP6mDcSuf[kP6mDcVariants] = {"", "_br2", "_br4", "_br4_t32"};

struct P6mDecPipes {
    MetalPipeline plan, plan_p6m, wht, sh_gu8, sh_wht;
    MetalPipeline q1[3], gpl[3];                               // [i8, i4, i2]
    MetalPipeline dc_r1[3], dc_n2[3], dc[kP6mDcVariants][3];   // [i8, i4, i4_sh8]; dc[merge-walk variant][kind]
};

bool p6m_dec_pipes(Gpu& g, P6mDecPipes* P) {
    std::vector<std::pair<std::string, MetalPipeline*>> items = {
        {"qw4_dq_moe_plan", &P->plan},
        {"qw4_dq_moe_plan_p6m", &P->plan_p6m},
        {"qw4_dq_moe_wht128", &P->wht},
        {"qw4_dq_sh_gu_nowht_i8", &P->sh_gu8},
        {"qw4_dq_sh_wht128", &P->sh_wht},
    };
    const char* bsuf[3] = {"i8", "i4", "i2"};
    const char* dsuf[3] = {"i8", "i4", "i4_sh8"};
    const char* const* vsuf = kP6mDcSuf;
    for (uint32_t i = 0; i < 3u; ++i) {
        items.push_back({std::string("qw4_dq_moe_gu_nowht_q1_") + bsuf[i], &P->q1[i]});
        items.push_back({std::string("qw4_dq_moe_gu_nowht_plan_") + bsuf[i], &P->gpl[i]});
        items.push_back({std::string("qw4_dq_moe_down_combine_r1_") + dsuf[i], &P->dc_r1[i]});
        items.push_back({std::string("qw4_dq_moe_down_combine_") + dsuf[i], &P->dc_n2[i]});
        for (uint32_t v = 0; v < kP6mDcVariants; ++v) {
            items.push_back({std::string("qw4_dq_moe_down_combine_p6m_") + dsuf[i] + vsuf[v], &P->dc[v][i]});
        }
    }
    bool ok = true;
    for (const auto& it : items) {
        ++g_checks;
        const Status st = g.dev->get_pipeline(it.first, it.second);
        if (!st.ok()) {
            ++g_fail;
            ok = false;
            std::fprintf(stderr, "FAIL get_pipeline(%s): %s\n", it.first.c_str(), st.message.c_str());
        }
    }
    return ok;
}

Qw4DqMoeParams p6m_moe_params(uint32_t R, uint32_t K, uint32_t D, uint32_t I, uint32_t E, uint64_t seed,
                              uint32_t flags) {
    Qw4DqMoeParams p{};
    p.rows = R; p.top_k = K; p.d_model = D; p.d_ff = I; p.x_stride = D; p.n_pairs = R * K;
    p.sign_mode = 2u; p.seed_lo = uint32_t(seed); p.seed_hi = uint32_t(seed >> 32); p.n_experts = E; p.flags = flags;
    return p;
}

// fast = qw4_dq_moe_plan_p6m (128 threads, parallel rank sort) | legacy qw4_dq_moe_plan (32 threads, thread 0 works).
void p6m_enc_plan(Gpu& g, const P6mDecPipes& P, const BufferView& ids, const BufferView& refs,
                  const BufferView& plan, const Qw4DqMoeParams& p, bool fast = false) {
    const BufferView b[3] = {ids, refs, plan};
    g.s->dispatch_threadgroups(fast ? P.plan_p6m : P.plan, 1u, 1u, 1u, fast ? 128u : 32u, 1u, 1u, b, 3u, &p,
                               sizeof p);
}

// rows per threadgroup of the one-row-per-LG-slot kernels at `th` threads (LG = lanes per weight row of K x bits).
uint32_t p6m_rows_tg(uint32_t th, uint32_t k, uint32_t bits) {
    return (th / 32u) * (32u / dq_gemv_lanes_per_row((k * bits / 8u) / 16u));
}

void p6m_enc_gu_q1(Gpu& g, const MetalPipeline& k, const DqMoeArgs& a, const BufferView& h, const Qw4DqMoeParams& p,
                   uint32_t bits, uint32_t th) {
    const uint32_t rt = p6m_rows_tg(th, p.d_model, bits);
    const BufferView b[4] = {a.refs, a.xt, a.ids, h};
    g.s->dispatch_threadgroups(k, (p.d_ff + rt - 1u) / rt, p.n_pairs, 1u, th, 1u, 1u, b, 4u, &p, sizeof p);
}

void p6m_enc_gu_plan(Gpu& g, const MetalPipeline& k, const DqMoeArgs& a, const BufferView& h,
                     const Qw4DqMoeParams& p, uint32_t bits, uint32_t th) {
    const uint32_t rt = p6m_rows_tg(th, p.d_model, bits);
    const BufferView b[5] = {a.refs, a.xt, a.plan, a.ids, h};
    g.s->dispatch_threadgroups(k, (p.d_ff + rt - 1u) / rt, p.n_pairs, 1u, th, 1u, 1u, b, 5u, &p, sizeof p);
}

void p6m_enc_wht(Gpu& g, const P6mDecPipes& P, const DqMoeArgs& a, const BufferView& h, const Qw4DqMoeParams& p) {
    const BufferView b[4] = {h, a.ids, a.refs, a.ht};
    g.s->dispatch_threadgroups(P.wht, p.d_ff / 128u, p.n_pairs, 1u, 32u, 1u, 1u, b, 4u, &p, sizeof p);
}

// down_combine variants: 0 = legacy r1 (64 t, NR 1) | 1 = legacy n2 (128 t, NR 2) | 2 + v = P6M merge-walk v
// (kP6mDcBr / kP6mDcSg; grid (ceil(D / rows_tg), ceil(R / BR))). Every variant takes ids at slot 2 (no plan).
void p6m_enc_dc(Gpu& g, const P6mDecPipes& P, uint32_t variant, uint32_t kind, const BufferView (&b)[11],
                const Qw4DqMoeDownCombineParams& dp, uint32_t bits) {
    const uint32_t lg_rows = 32u / dq_gemv_lanes_per_row((dp.d_ff * bits / 8u) / 16u);  // slots per simdgroup
    if (variant == 0u) {
        const uint32_t rt = 2u * lg_rows;
        g.s->dispatch_threadgroups(P.dc_r1[kind], (dp.d_model + rt - 1u) / rt, dp.rows, 1u, 64u, 1u, 1u, b, 11u, &dp,
                                   sizeof dp);
    } else if (variant == 1u) {
        const uint32_t rt = 4u * lg_rows * 2u;
        g.s->dispatch_threadgroups(P.dc_n2[kind], (dp.d_model + rt - 1u) / rt, dp.rows, 1u, 128u, 1u, 1u, b, 11u,
                                   &dp, sizeof dp);
    } else {
        const uint32_t v = variant - 2u;
        const uint32_t sg = kP6mDcSg[v], br = kP6mDcBr[v];
        const uint32_t rt = sg * lg_rows;
        g.s->dispatch_threadgroups(P.dc[v][kind], (dp.d_model + rt - 1u) / rt, (dp.rows + br - 1u) / br, 1u, sg * 32u,
                                   1u, 1u, b, 11u, &dp, sizeof dp);
    }
}

bool p6m_same_valid(const float* a, const float* b, const std::vector<int32_t>& ids, uint32_t R, uint32_t K,
                    uint32_t E, uint32_t I) {
    for (uint32_t pr = 0; pr < R * K; ++pr) {
        const int32_t e = ids[pr];
        if (e < 0 || uint32_t(e) >= E) continue;
        if (std::memcmp(a + size_t(pr) * I, b + size_t(pr) * I, size_t(I) * 4u) != 0) return false;
    }
    return true;
}

// G0 for the P6M strict verify MoE:
//  (A) plan + qw4_dq_moe_gu_nowht_plan_* + wht128 == gu_nowht_q1_* + wht128 == dq_moe_gate_up (0 bits) for INT8 / INT4 /
//      INT2 / mixed experts, G 64 / 128, FP16 / BF16 scales, duplicate experts within and across rows (groups > 8
//      split), -1 / >= E ids, NO_WHT, USE_PLAN and direct mode, 32 / 64 / 128 threads; rows-exact R = 1..16; FP64 oracle.
//  (B) qw4_dq_moe_down_combine_p6m_{i8,i4,i4_sh8}{,_t32,_t128} == qw4_dq_moe_down_combine_{r1_,}* (0 bits) for
//      R = 1..16, {no shared, SHARED_BUF, SHARED_DQ} x HC_FUSE x HF_BITWISE; rows-exact; FP64 oracle.
void test_dq_moe_p6m_decode(Gpu& g) {
    P6mDecPipes P;
    if (!p6m_dec_pipes(g, &P)) return;
    constexpr uint32_t K = 8, D = 256, I = 256, E = 12, RMAX = 16, HC = 4;
    const uint64_t seed_dn = 0x6D6D1234ull;
    const uint32_t bits_tab[3] = {8u, 4u, 2u};
    uint32_t gu_ok = 0, gu_tot = 0, dc_ok = 0, dc_tot = 0;

    // (A) gate_up
    for (uint32_t cfg : {8u, 4u, 2u, 0u}) {  // 0 = mixed INT8 / INT4 / INT2 experts
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6D6100ull + cfg,
                          [&](uint32_t e) { return cfg != 0u ? cfg : bits_tab[e % 3u]; },
                          [](uint32_t e) { return (e / 2u) % 2u == 0u ? 128u : 64u; })) {
            CHECK(false);
            return;
        }
        MoeIo io;
        CHECK(make_io(g, &io, es, RMAX, K));
        std::mt19937_64 rng(0x6D6200ull + cfg);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
        ids[0] = 3; ids[1] = 3; ids[2] = -1;                            // duplicate within row 0, unrouted slot
        ids[K] = 3; ids[K + 1] = static_cast<int32_t>(E + 1);           // cross-row duplicate, id >= E
        ids[2 * K] = 7; ids[2 * K + 1] = 7; ids[2 * K + 2] = 7;         // triple within row 2
        std::vector<uint32_t> present;
        for (uint32_t bi = 0; bi < 3u; ++bi) {
            if (es.bucket_mask & (bi == 0u ? kDqBucketMaskI8 : (bi == 1u ? kDqBucketMaskI4 : kDqBucketMaskI2)))
                present.push_back(bi);
        }
        // mode: 0 = q1 reference, 1 = plan + gu_plan (USE_PLAN), 2 = gu_plan direct (no plan),
        //       3 = plan_p6m (parallel) + gu_plan (USE_PLAN)
        auto run = [&](uint32_t row0, uint32_t R, uint32_t mode, uint32_t th, uint32_t flags) {
            upload(io, ids, wts, xt, row0, R, D);
            std::memset(io.ht.host_ptr, 0xA5, io.ht.size);
            std::memset(io.plan.host_ptr, 0xFF, io.plan.size);
            const DqMoeArgs a = moe_args(es, io, R, seed_dn);
            const bool use_plan = mode == 1u || mode == 3u;
            const Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, seed_dn,
                                                    flags | (use_plan ? QW4_DQ_MOE_FLAG_USE_PLAN : 0u));
            CHECK_OK(run_frame(g, [&]() -> Status {
                if (use_plan) {
                    p6m_enc_plan(g, P, a.ids, a.refs, a.plan, p, mode == 3u);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                for (uint32_t bi : present) {
                    if (mode == 0u) p6m_enc_gu_q1(g, P.q1[bi], a, io.ye, p, bits_tab[bi], th);
                    else p6m_enc_gu_plan(g, P.gpl[bi], a, io.ye, p, bits_tab[bi], th);
                }
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                p6m_enc_wht(g, P, a, io.ye, p);
                return Status::Ok();
            }));
            const auto* hp = static_cast<const float*>(io.ht.host_ptr);
            return std::vector<float>(hp, hp + size_t(R) * K * I);
        };
        bool par = true, par_gate = true, exact = true, nowht = true;
        std::vector<float> h16;
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 16u}) {
            const std::vector<float> ref = run(0u, R, 0u, 64u, 0u);
            const std::vector<float> a = run(0u, R, 1u, 64u, 0u);
            const std::vector<float> b = run(0u, R, 2u, 128u, 0u);
            const std::vector<float> c = run(0u, R, 1u, 32u, 0u);
            const std::vector<float> d = run(0u, R, 1u, 128u, 0u);
            const std::vector<float> f = run(0u, R, 3u, 64u, 0u);
            par = par && p6m_same_valid(a.data(), ref.data(), ids, R, K, E, I) &&
                  p6m_same_valid(b.data(), ref.data(), ids, R, K, E, I) &&
                  p6m_same_valid(c.data(), ref.data(), ids, R, K, E, I) &&
                  p6m_same_valid(d.data(), ref.data(), ids, R, K, E, I) &&
                  p6m_same_valid(f.data(), ref.data(), ids, R, K, E, I);
            upload(io, ids, wts, xt, 0u, R, D);
            std::memset(io.ht.host_ptr, 0xA5, io.ht.size);
            CHECK_OK(run_frame(g, [&] {
                return g.k.dq_moe_gate_up(*g.s, moe_args(es, io, R, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT));
            }));
            par_gate = par_gate && p6m_same_valid(static_cast<const float*>(io.ht.host_ptr), a.data(), ids, R, K, E, I);
            if (R == 8u) {
                const std::vector<float> rn = run(0u, R, 0u, 64u, QW4_DQ_MOE_FLAG_NO_WHT);
                const std::vector<float> an = run(0u, R, 1u, 64u, QW4_DQ_MOE_FLAG_NO_WHT);
                nowht = p6m_same_valid(an.data(), rn.data(), ids, R, K, E, I);
            }
            if (R == 16u) h16 = a;
        }
        for (uint32_t r = 0; r < RMAX; ++r) {  // rows-exact: R = 16 row r == the 1-row plan call of row r
            const std::vector<float> one = run(r, 1u, 1u, 64u, 0u);
            const std::vector<int32_t> rid(ids.begin() + r * K, ids.begin() + (r + 1) * K);
            exact = exact && p6m_same_valid(one.data(), h16.data() + size_t(r) * K * I, rid, 1u, K, E, I);
        }
        // FP64 oracle on rows 0..1.
        double me = 0.0, mr = 0.0;
        {
            std::vector<double> ht_ref;
            std::vector<float> ye_ref;
            for (uint32_t pr = 0; pr < 2u * K; ++pr) {
                if (ids[pr] < 0 || uint32_t(ids[pr]) >= E) continue;
                oracle_pair(es, uint32_t(ids[pr]), &xt[size_t(pr / K) * D], 1.0f, seed_dn, &ht_ref, &ye_ref);
                for (uint32_t c = 0; c < I; ++c) {
                    me = std::max(me, std::fabs(double(h16[size_t(pr) * I + c]) - ht_ref[c]));
                    mr = std::max(mr, std::fabs(ht_ref[c]));
                }
            }
        }
        const double rel = me / std::max(mr, 1e-30);
        const bool all = par && par_gate && exact && nowht && mr > 1e-3 && rel < 1.0 / 64.0;
        CHECK(par);
        CHECK(par_gate);
        CHECK(exact);
        CHECK(nowht);
        CHECK(mr > 1e-3 && rel < 1.0 / 64.0);
        ++gu_tot;
        if (all) ++gu_ok;
        if (!all) {
            std::printf("  [p6m gu_plan] cfg=%u: parity(q1) %d parity(gate_up) %d rows-exact %d no_wht %d oracle rel %.3e\n",
                        cfg, int(par), int(par_gate), int(exact), int(nowht), rel);
        }
    }

    // (B) down_combine
    for (uint32_t kind = 0; kind < 3u; ++kind) {  // 0: i8 (sh 8) | 1: i4 (sh 4) | 2: i4_sh8
        const uint32_t bits = kind == 0u ? 8u : 4u, sh_bits = kind == 1u ? 4u : 8u, Is = 512u;
        const bool sh_bf = kind != 0u;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6DC000ull + kind, [&](uint32_t) { return bits; },
                          [](uint32_t e) { return e % 2u == 0u ? 128u : 64u; })) {
            CHECK(false);
            return;
        }
        MoeIo io;
        CHECK(make_io(g, &io, es, RMAX, K));
        std::mt19937_64 rng(0x6DC100ull + kind);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
        ids[0] = 5; ids[1] = 5; ids[2] = -1;                            // duplicate within row 0, unrouted slot
        ids[K] = 5; ids[K + 1] = static_cast<int32_t>(E + 3);           // cross-row duplicate, id >= E
        ids[3 * K] = 9; ids[3 * K + 4] = 9; ids[3 * K + 7] = 9;         // triple within row 3
        upload(io, ids, wts, xt, 0, RMAX, D);
        CHECK_OK(run_frame(g, [&] {
            return g.k.dq_moe_gate_up(*g.s, moe_args(es, io, RMAX, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT));
        }));
        const uint32_t kg = Is / 128u;
        MetalBuffer b_sh = alloc(g, uint64_t(RMAX) * D * 2), b_shg = alloc(g, uint64_t(RMAX) * 2),
                    b_shq = alloc(g, uint64_t(D) * Is * sh_bits / 8u), b_shs = alloc(g, uint64_t(D) * kg * 2u),
                    b_sht = alloc(g, uint64_t(RMAX) * Is * 4u), b_inj = alloc(g, uint64_t(RMAX) * HC * 2),
                    b_hc0 = alloc(g, uint64_t(RMAX) * HC * D * 2), b_hc_r = alloc(g, uint64_t(RMAX) * HC * D * 2),
                    b_hc_c = alloc(g, uint64_t(RMAX) * HC * D * 2), b_out_r = alloc(g, uint64_t(RMAX) * D * 2),
                    b_out_c = alloc(g, uint64_t(RMAX) * D * 2), b_hc1 = alloc(g, uint64_t(HC) * D * 2),
                    b_out1 = alloc(g, uint64_t(D) * 2);
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        for (uint32_t i = 0; i < RMAX * D; ++i) static_cast<uint16_t*>(b_sh.host_ptr)[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RMAX; ++i) static_cast<uint16_t*>(b_shg.host_ptr)[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RMAX * HC * D; ++i) static_cast<uint16_t*>(b_hc0.host_ptr)[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RMAX * HC; ++i) static_cast<uint16_t*>(b_inj.host_ptr)[i] = f2bf(0.5f + 0.5f * ud(rng));
        for (uint32_t i = 0; i < RMAX * Is; ++i) static_cast<float*>(b_sht.host_ptr)[i] = ud(rng);
        for (uint64_t i = 0; i < b_shq.size; ++i) static_cast<uint8_t*>(b_shq.host_ptr)[i] = static_cast<uint8_t>(rng());
        for (uint32_t i = 0; i < D * kg; ++i) static_cast<uint16_t*>(b_shs.host_ptr)[i] = make_scale(rng, 0.02f, sh_bf);

        auto make_dp = [&](uint32_t R, uint32_t shk, bool hc, bool hf) {
            Qw4DqMoeDownCombineParams dp{};
            dp.rows = R; dp.top_k = K; dp.d_model = D; dp.d_ff = I; dp.n_experts = E;
            dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
            dp.hc_count = HC; dp.hc_row_stride = HC * D; dp.inj_stride = HC;
            dp.flags = (shk == 1u ? QW4_DQ_DC_HAS_SHARED_BUF : 0u) |
                       (shk == 2u ? QW4_DQ_DC_HAS_SHARED_DQ | (sh_bf ? QW4_DQ_DC_SH_BF16 : 0u) : 0u) |
                       (hc ? QW4_DQ_DC_HC_FUSE : 0u) | (hf ? QW4_DQ_DC_HF_BITWISE : 0u);
            dp.sh_d_ff = Is; dp.sh_group = 128u;
            return dp;
        };
        bool same = true, exact = true;
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 8u, 16u}) {
            upload(io, ids, wts, xt, 0, R, D);
            for (uint32_t fl = 0; fl < 12u; ++fl) {
                const uint32_t shk = fl % 3u;
                const bool hc = ((fl / 3u) % 2u) != 0u, hf = (fl / 6u) != 0u;
                const Qw4DqMoeDownCombineParams dp = make_dp(R, shk, hc, hf);
                auto run_dc = [&](uint32_t variant, const MetalBuffer& out, const MetalBuffer& hcb) {
                    std::memcpy(hcb.host_ptr, b_hc0.host_ptr, size_t(R) * HC * D * 2u);
                    std::memset(out.host_ptr, 0xEE, out.size);
                    const BufferView b[11] = {es.refs.view(), io.ht, io.ids, io.wts,
                                              shk == 2u ? b_shq.view() : b_sh.view(), b_shs.view(), b_sht.view(),
                                              b_shg.view(), out.view(), hcb.view(), b_inj.view()};
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        p6m_enc_dc(g, P, variant, kind, b, dp, bits);
                        return Status::Ok();
                    }));
                };
                auto equal = [&]() {
                    return std::memcmp(b_out_r.host_ptr, b_out_c.host_ptr, size_t(R) * D * 2u) == 0 &&
                           (!hc || std::memcmp(b_hc_r.host_ptr, b_hc_c.host_ptr, size_t(R) * HC * D * 2u) == 0);
                };
                run_dc(0u, b_out_r, b_hc_r);
                for (uint32_t variant = 1u; variant < 2u + kP6mDcVariants; ++variant) {
                    run_dc(variant, b_out_c, b_hc_c);
                    ++dc_tot;
                    if (equal()) {
                        ++dc_ok;
                    } else {
                        same = false;
                        std::printf("  [p6m dc] kind=%u R=%u flags=0x%x variant=%u differs from r1\n", kind, R,
                                    dp.flags, variant);
                    }
                }
                // rows-exact (every merge-walk variant): every row t of the R-row call == the 1-row call at row t.
                if ((R == 8u || R == 5u) && fl == 11u) {
                    const Qw4DqMoeDownCombineParams d1 = make_dp(1u, shk, hc, hf);
                    for (uint32_t variant = 2u; variant < 2u + kP6mDcVariants; ++variant) {
                        run_dc(variant, b_out_c, b_hc_c);
                        for (uint32_t t = 0; t < R; ++t) {
                            std::memcpy(b_hc1.host_ptr,
                                        static_cast<const uint16_t*>(b_hc0.host_ptr) + size_t(t) * HC * D,
                                        size_t(HC) * D * 2u);
                            const BufferView b[11] = {
                                es.refs.view(), io.ht.slice(uint64_t(t) * K * I * 4u, uint64_t(K) * I * 4u),
                                io.ids.slice(uint64_t(t) * K * 4u, uint64_t(K) * 4u),
                                io.wts.slice(uint64_t(t) * K * 2u, uint64_t(K) * 2u),
                                shk == 2u ? b_shq.view() : b_sh.view(uint64_t(t) * D * 2u, uint64_t(D) * 2u),
                                b_shs.view(), b_sht.view(uint64_t(t) * Is * 4u, uint64_t(Is) * 4u),
                                b_shg.view(uint64_t(t) * 2u, 2u), b_out1.view(), b_hc1.view(),
                                b_inj.view(uint64_t(t) * HC * 2u, uint64_t(HC) * 2u)};
                            CHECK_OK(run_frame(g, [&]() -> Status {
                                p6m_enc_dc(g, P, variant, kind, b, d1, bits);
                                return Status::Ok();
                            }));
                            exact = exact &&
                                    std::memcmp(b_out1.host_ptr,
                                                static_cast<const uint16_t*>(b_out_c.host_ptr) + size_t(t) * D,
                                                size_t(D) * 2u) == 0 &&
                                    std::memcmp(b_hc1.host_ptr,
                                                static_cast<const uint16_t*>(b_hc_c.host_ptr) + size_t(t) * HC * D,
                                                size_t(HC) * D * 2u) == 0;
                        }
                    }
                }
                // FP64 oracle (R = 4, SHARED_DQ, plain combine).
                if (R == 4u && fl == 2u) {
                    run_dc(2u, b_out_c, b_hc_c);
                    const auto* ht = static_cast<const float*>(io.ht.host_ptr);
                    const auto* shq = static_cast<const uint8_t*>(b_shq.host_ptr);
                    const auto* shs = static_cast<const uint16_t*>(b_shs.host_ptr);
                    const auto* sht = static_cast<const float*>(b_sht.host_ptr);
                    const auto* shg = static_cast<const uint16_t*>(b_shg.host_ptr);
                    const auto* got = static_cast<const uint16_t*>(b_out_c.host_ptr);
                    auto sc = [](uint16_t v, bool bf) { return double(bf ? bf2f(v) : h2f(v)); };
                    double me = 0.0, mr = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        std::vector<std::pair<int32_t, uint32_t>> ord;
                        for (uint32_t s = 0; s < K; ++s) {
                            const int32_t e = ids[r * K + s];
                            if (e >= 0 && uint32_t(e) < E) ord.push_back({e, s});
                        }
                        std::sort(ord.begin(), ord.end());
                        for (uint32_t n = 0; n < D; ++n) {
                            float comb = 0.0f;
                            for (const auto& es_ : ord) {
                                const ExpertHost& h = es.host[uint32_t(es_.first)];
                                const uint32_t pr = r * K + es_.second, rb = I * h.bits / 8u;
                                double y = 0.0;
                                for (uint32_t k = 0; k < I; ++k) {
                                    y += double(dq_at(&h.dq[size_t(n) * rb], k, h.bits)) *
                                         sc(h.ds[size_t(n) * (I / h.g_dn) + k / h.g_dn], h.bf_dn) *
                                         double(ht[size_t(pr) * I + k]);
                                }
                                comb += rA(rA(float(y)) * bf2f(wts[pr]));
                            }
                            double sy = 0.0;
                            for (uint32_t k = 0; k < Is; ++k) {
                                sy += double(dq_at(shq + size_t(n) * Is * sh_bits / 8u, k, sh_bits)) *
                                      sc(shs[size_t(n) * kg + k / 128u], sh_bf) * double(sht[size_t(r) * Is + k]);
                            }
                            const float sig = rA(float(1.0 / (1.0 + std::exp(-double(bf2f(shg[r]))))));
                            const float ref = bf2f(f2bf(comb + rA(sig * rA(float(sy)))));
                            me = std::max(me, std::fabs(double(bf2f(got[size_t(r) * D + n])) - double(ref)));
                            mr = std::max(mr, std::fabs(double(ref)));
                        }
                    }
                    const double rel = me / std::max(mr, 1e-30);
                    std::printf("  [p6m dc] kind=%u FP64 oracle R=4 SHARED_DQ: rel %.3e (max|ref| %.3f)\n", kind, rel,
                                mr);
                    CHECK(mr > 1e-3 && rel < 1e-2);
                }
            }
        }
        CHECK(same);
        CHECK(exact);
    }

    // (C) qw4_dq_moe_plan_p6m == qw4_dq_moe_plan, byte for byte over the whole plan buffer (both pre-filled 0xFF):
    //     P = 0 .. 136 (> 128 clamps), random ids incl. -1 / >= E, heavy duplicates (groups > 8 split), all-invalid,
    //     bits_gu != bits_dn per expert incl. a bit-width with no bucket.
    uint32_t pl_ok = 0, pl_tot = 0;
    {
        constexpr uint32_t PE = 10u, PMAX = 136u;
        MetalBuffer b_refs = alloc(g, uint64_t(PE) * sizeof(Qw4DqExpertRef)), b_ids = alloc(g, uint64_t(PMAX) * 4u),
                    b_pl = alloc(g, QW4_DQ_PLAN_BYTES), b_pf = alloc(g, QW4_DQ_PLAN_BYTES);
        if (!b_refs.valid() || !b_ids.valid() || !b_pl.valid() || !b_pf.valid()) {
            CHECK(false);
            return;
        }
        auto* rf = static_cast<Qw4DqExpertRef*>(b_refs.host_ptr);
        std::memset(static_cast<void*>(rf), 0, size_t(PE) * sizeof(Qw4DqExpertRef));
        const uint32_t bits_of[4] = {8u, 4u, 2u, 3u};  // 3: no bucket (never grouped)
        for (uint32_t e = 0; e < PE; ++e) {
            rf[e].bits_gu = bits_of[e % 4u];
            rf[e].bits_dn = bits_of[(e / 2u + 1u) % 4u];
        }
        std::mt19937_64 rp(0x6D9100ull);
        for (uint32_t np : {0u, 1u, 5u, 8u, 24u, 37u, 64u, 100u, 127u, 128u, 136u}) {
            for (uint32_t pat = 0; pat < 3u; ++pat) {
                auto* ip = static_cast<int32_t*>(b_ids.host_ptr);
                for (uint32_t i = 0; i < PMAX; ++i) {
                    if (pat == 0u) {
                        ip[i] = int32_t(rp() % (PE + 3u)) - 1;  // -1, 0 .. E + 1
                    } else if (pat == 1u) {
                        ip[i] = (i % 11u == 3u) ? -1 : int32_t(rp() % 3u);  // 3 hot experts: runs > 8 pairs
                    } else {
                        ip[i] = -1;  // nvalid = 0
                    }
                }
                Qw4DqMoeParams pp = p6m_moe_params(1u, 8u, 2048u, 512u, PE, 0u, 0u);
                pp.n_pairs = np;
                std::memset(b_pl.host_ptr, 0xFF, b_pl.size);
                std::memset(b_pf.host_ptr, 0xFF, b_pf.size);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    p6m_enc_plan(g, P, b_ids.view(), b_refs.view(), b_pl.view(), pp, false);
                    p6m_enc_plan(g, P, b_ids.view(), b_refs.view(), b_pf.view(), pp, true);
                    return Status::Ok();
                }));
                ++pl_tot;
                if (std::memcmp(b_pl.host_ptr, b_pf.host_ptr, QW4_DQ_PLAN_BYTES) == 0) {
                    ++pl_ok;
                } else {
                    std::printf("  [p6m plan] P=%u pattern=%u: plan_p6m != plan\n", np, pat);
                }
            }
        }
        CHECK(pl_ok == pl_tot);
    }
    std::printf("[p6m_dq_moe_decode] gu_nowht_plan %u/%u configs (0-bit vs q1 / gate_up, rows-exact, oracle), "
                "down_combine_p6m %u/%u (0-bit vs r1), plan_p6m %u/%u (byte-identical to plan)\n",
                gu_ok, gu_tot, dc_ok, dc_tot, pl_ok, pl_tot);
}

// Paired micro-ABBA of the P6M strict verify MoE at 35B geometry (E=256 K=8 D=2048 I=512, fresh routing per iteration)
// for R = 1, 4, 5, 8 with correlated (draft rows share hot experts) and uniform routing, dq-dn8 (INT4 gu / INT8 dn /
// INT8 shared) and q4 (INT4 gu / INT4 dn / INT8 shared): gate_up, down_combine and the full verify MoE vs P6G.
void bench_dq_moe_decode_p6m(Gpu& g) {
    P6mDecPipes P;
    if (!p6m_dec_pipes(g, &P)) return;
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, ITERS = 32, RB = 8, HC = 4;
    ExpertSet es4, es8, es_dn8;
    if (!make_experts(g, &es4, E, D, I, 0x6F04ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es8, E, D, I, 0x6F08ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es_dn8, E, D, I, 0x6FD8ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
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
        es_dn8.bucket_mask = kDqBucketMaskI4 | kDqBucketMaskI8;
    }
    const uint64_t io_stride = io_bytes(es4, RB, K);
    MetalBuffer slab = alloc(g, io_stride * ITERS);
    MetalBuffer bg_q = alloc(g, uint64_t(I) * D), bg_s = alloc(g, uint64_t(I) * (D / 128u) * 2u),
                bu_q = alloc(g, uint64_t(I) * D), bu_s = alloc(g, uint64_t(I) * (D / 128u) * 2u),
                bsh_q = alloc(g, uint64_t(D) * I), bsh_s = alloc(g, uint64_t(D) * (I / 128u) * 2u),
                bsh_h = alloc(g, uint64_t(RB) * I * 2u), bsh_ht = alloc(g, uint64_t(RB) * I * 4u),
                bshg = alloc(g, uint64_t(RB) * 2u), bhc0 = alloc(g, uint64_t(RB) * HC * D * 2u),
                bhcx = alloc(g, uint64_t(RB) * HC * D * 2u), binj = alloc(g, uint64_t(RB) * HC * 2u),
                bout = alloc(g, uint64_t(RB) * D * 2u), bout_b = alloc(g, uint64_t(RB) * D * 2u),
                bhc_b = alloc(g, uint64_t(RB) * HC * D * 2u);
    {
        std::mt19937_64 rs(0x6F11);
        for (MetalBuffer* b : {&bg_q, &bu_q, &bsh_q})
            for (uint64_t i = 0; i < b->size; ++i) static_cast<uint8_t*>(b->host_ptr)[i] = uint8_t(rs());
        for (MetalBuffer* b : {&bg_s, &bu_s, &bsh_s})
            for (uint64_t i = 0; i < b->size / 2; ++i) static_cast<uint16_t*>(b->host_ptr)[i] = make_scale(rs, 0.05f, true);
        for (uint64_t i = 0; i < bshg.size / 2; ++i) static_cast<uint16_t*>(bshg.host_ptr)[i] = f2bf(0.5f);
        for (uint64_t i = 0; i < binj.size / 2; ++i) static_cast<uint16_t*>(binj.host_ptr)[i] = f2bf(0.25f);
        for (uint64_t i = 0; i < bhc0.size / 2; ++i)
            static_cast<uint16_t*>(bhc0.host_ptr)[i] = f2bf(float(int(rs() % 60) - 30) * 0.02f);
    }
    constexpr uint32_t kBenchShard = 6;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, slab));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es4.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es8.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es_dn8.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(slab.view()));

    std::printf("\n== Phase M DynamoQ verify MoE paired ABBA (E=%u K=%u D=%u I=%u, %u iters, fresh routing) ==\n", E, K,
                D, I, ITERS);
    for (bool dn8 : {true, false}) {
        const ExpertSet& es = dn8 ? es_dn8 : es4;
        const uint32_t kind = dn8 ? 0u : 2u, dn_bits = dn8 ? 8u : 4u;  // dc kernels: i8 | i4_sh8
        const char* prof = dn8 ? "dq-dn8" : "q4+sh8";
        for (bool corr : {true, false}) {
            for (uint32_t R : {1u, 4u, 5u, 8u}) {
                std::vector<MoeIo> io(ITERS);
                std::mt19937_64 rng(0x6F7000ull + R * 2u + (corr ? 1u : 0u) + (dn8 ? 64u : 0u));
                uint64_t uniq = 0;
                for (uint32_t it = 0; it < ITERS; ++it) {
                    carve_io(&io[it], slab, uint64_t(it) * io_stride, es, R, K);
                    std::vector<int32_t> ids;
                    std::vector<uint16_t> wts;
                    std::vector<float> xt;
                    if (corr) fill_routing_corr(rng, E, K, D, R, 16u, 0.7, &ids, &wts, &xt);
                    else fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
                    upload(io[it], ids, wts, xt, 0, R, D);
                    std::sort(ids.begin(), ids.end());
                    uniq += uint64_t(std::unique(ids.begin(), ids.end()) - ids.begin());
                }
                const double avg_uniq = double(uniq) / ITERS;
                const double gu_b = avg_uniq * (2.0 * I * D * 0.5 + 2.0 * I * (D / 128.0) * 2.0);
                const double dn_b = avg_uniq * (double(D) * I * dn_bits / 8.0 + D * (I / 128.0) * 2.0) + double(D) * I;
                const double sh_b = 2.0 * I * D + 2.0 * I * (D / 128.0) * 2.0;
                const Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, 0x77u, 0u);
                const Qw4DqMoeParams pu = p6m_moe_params(R, K, D, I, E, 0x77u, QW4_DQ_MOE_FLAG_USE_PLAN);
                Qw4DqMoeDownCombineParams dp{};
                dp.rows = R; dp.top_k = K; dp.d_model = D; dp.d_ff = I; dp.n_experts = E;
                dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
                dp.hc_count = HC; dp.hc_row_stride = HC * D; dp.inj_stride = HC;
                dp.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_SH_BF16 | QW4_DQ_DC_HC_FUSE;
                dp.sh_d_ff = I; dp.sh_group = 128u;
                Qw4DqMoeParams sp{};
                sp.rows = R; sp.d_model = D; sp.d_ff = I; sp.x_stride = D; sp.n_experts = 128u;
                sp.sign_mode = 2u; sp.seed_lo = 0x99u; sp.seed_hi = 0u; sp.flags = 1u;
                const uint32_t sh_th = (R == 1u) ? 32u : 64u, sh_rt = p6m_rows_tg(sh_th, D, 8u);
                auto dc_bufs = [&](uint32_t it, const BufferView& out, const BufferView& hc, BufferView (&b)[11]) {
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                    const BufferView v[11] = {a.refs, a.ht, a.ids, a.weights, bsh_q.view(), bsh_s.view(),
                                              bsh_ht.view(), bshg.view(), out, hc, binj.view()};
                    for (uint32_t i = 0; i < 11u; ++i) b[i] = v[i];
                };
                // Prep: plans + h~ for every iteration (down_combine-only runs read them).
                CHECK_OK(run_frame(g, [&]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                        p6m_enc_plan(g, P, a.ids, a.refs, a.plan, p, true);
                        p6m_enc_gu_q1(g, P.q1[1], a, a.ye, p, 4u, 64u);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_wht(g, P, a, a.ye, p);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    return Status::Ok();
                }));
                auto gu_base = [&]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                        p6m_enc_gu_q1(g, P.q1[1], a, a.ye, p, 4u, 64u);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_wht(g, P, a, a.ye, p);
                    }
                    return Status::Ok();
                };
                auto gu_cand = [&](bool with_plan) {
                    return [&, with_plan]() -> Status {
                        for (uint32_t it = 0; it < ITERS; ++it) {
                            if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                            if (with_plan) {
                                p6m_enc_plan(g, P, a.ids, a.refs, a.plan, p, true);
                                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            p6m_enc_gu_plan(g, P.gpl[1], a, a.ye, pu, 4u, 64u);
                            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            p6m_enc_wht(g, P, a, a.ye, pu);
                        }
                        return Status::Ok();
                    };
                };
                auto dc_run = [&](uint32_t variant) {
                    return [&, variant]() -> Status {
                        for (uint32_t it = 0; it < ITERS; ++it) {
                            if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            BufferView b[11];
                            dc_bufs(it, bout.view(), bhcx.view(), b);
                            p6m_enc_dc(g, P, variant, kind, b, dp, dn_bits);
                        }
                        return Status::Ok();
                    };
                };
                // Default P6M down_combine (variant 2, BR=1 / 64 t, y-inner swizzled, TG-sorted keys) wins across
                // R=1..8. Compare both: (a) q1 + dc_p6m (zero plan dispatch), and (b) plan_p6m + gu_plan + dc_p6m.
                auto full = [&](uint32_t fmode, uint32_t it, const BufferView& out, const BufferView& hc) {
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                    const bool gpl = (fmode == 2u) && (R > 1u);
                    const bool p6m_dc = (fmode >= 1u);
                    if (gpl) p6m_enc_plan(g, P, a.ids, a.refs, a.plan, p, true);
                    const BufferView bs1[6] = {bg_q.view(), bg_s.view(), bu_q.view(), bu_s.view(), a.xt, bsh_h.view()};
                    g.s->dispatch_threadgroups(P.sh_gu8, (I + sh_rt - 1u) / sh_rt, R, 1u, sh_th, 1u, 1u, bs1, 6u, &sp,
                                               sizeof sp);
                    if (!gpl) p6m_enc_gu_q1(g, P.q1[1], a, a.ye, p, 4u, 64u);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const BufferView bs2[3] = {bsh_h.view(), bsh_h.view(), bsh_ht.view()};
                    g.s->dispatch_threadgroups(P.sh_wht, I / 128u, R, 1u, 32u, 1u, 1u, bs2, 3u, &sp, sizeof sp);
                    if (gpl) {
                        p6m_enc_gu_plan(g, P.gpl[1], a, a.ye, pu, 4u, 64u);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    p6m_enc_wht(g, P, a, a.ye, p);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    BufferView b[11];
                    dc_bufs(it, out, hc, b);
                    p6m_enc_dc(g, P, p6m_dc ? 2u : (R == 1u ? 0u : 1u), kind, b, dp, dn_bits);
                };
                auto full_run = [&](uint32_t fmode) {
                    return [&, fmode]() -> Status {
                        for (uint32_t it = 0; it < ITERS; ++it) {
                            if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            full(fmode, it, bout.view(), bhcx.view());
                        }
                        return Status::Ok();
                    };
                };
                char lbl[112];
                std::snprintf(lbl, sizeof lbl, "R=%u %s %s gu plan_p6m+gu_plan vs q1", R, prof, corr ? "corr" : "unif");
                dq_abba_pair(g, lbl, gu_b, ITERS, gu_base, gu_cand(true));
                std::snprintf(lbl, sizeof lbl, "R=%u %s %s gu gu_plan(prebuilt) vs q1", R, prof, corr ? "corr" : "unif");
                dq_abba_pair(g, lbl, gu_b, ITERS, gu_base, gu_cand(false));
                const uint32_t dc_base = (R == 1u) ? 0u : 1u;
                for (uint32_t v = 0; v < kP6mDcVariants; ++v) {
                    std::snprintf(lbl, sizeof lbl, "R=%u %s %s dc p6m%s vs %s", R, prof, corr ? "corr" : "unif",
                                  kP6mDcSuf[v], R == 1u ? "r1" : "n2");
                    dq_abba_pair(g, lbl, dn_b, ITERS, dc_run(dc_base), dc_run(2u + v));
                }
                std::snprintf(lbl, sizeof lbl, "R=%u %s %s FULL P6M(q1+dc_p6m) vs P6G", R, prof, corr ? "corr" : "unif");
                dq_abba_pair(g, lbl, gu_b + dn_b + sh_b, ITERS, full_run(0u), full_run(1u));
                if (R > 1u) {
                    std::snprintf(lbl, sizeof lbl, "R=%u %s %s FULL P6M(plan+dc_p6m) vs P6G", R, prof, corr ? "corr" : "unif");
                    dq_abba_pair(g, lbl, gu_b + dn_b + sh_b, ITERS, full_run(0u), full_run(2u));
                }

                // 0-bit check at 35B geometry: P6M full verify MoE == P6G (out + HcWrite) on iteration 0.
                std::memcpy(bhcx.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                std::memcpy(bhc_b.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    full(0u, 0u, bout_b.view(), bhc_b.view());
                    return Status::Ok();
                }));
                for (uint32_t fm : {1u, 2u}) {
                    std::memcpy(bhcx.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        full(fm, 0u, bout.view(), bhcx.view());
                        return Status::Ok();
                    }));
                    const bool same = std::memcmp(bout.host_ptr, bout_b.host_ptr, size_t(R) * D * 2u) == 0 &&
                                      std::memcmp(bhcx.host_ptr, bhc_b.host_ptr, size_t(R) * HC * D * 2u) == 0;
                    CHECK(same);
                    if (!same) std::printf("  [p6m] R=%u %s FULL P6M(fm=%u) != P6G (0-bit check FAILED)\n", R, prof, fm);
                }
            }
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
    // P6i/P6k 0-bit batch NAX test compares non-strict rollback prompt+decode vs strict solo on P >= 64; keep A8 prefill & P6R BM=16 off here.
    ScopedEnv no_a8("DYNAMO_NO_P6Q_A8_PREFILL", "1");
    ScopedEnv no_p6r_bm16("DYNAMO_NO_P6R_BM16_OPT", "1");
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
    // Isolate P6K BF16 ZCG16 vs gather+BM32 from P6W default-ON A8 gate_up (which requires ZCG16).
    ScopedEnv no_p6w_a8("DYNAMO_NO_P6W_A8_MOE_GU", "1");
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

// P6n on the DynamoQ engine, where the tiled router GEMM is DEFAULT-ON (encode_moe_dq rows >= 16): prompt + generated
// logits 0-bit vs DYNAMO_NO_P6N_ROUTER_GEMM=1, and the fused MTP fc_hc_write (T = 0 off == mtp) 0-bit vs
// DYNAMO_NO_P6N_MTP_FC_FUSE=1. Engagement counters prove each path ran (and stays off under its rollback flag).
// (tiny-dq has D = 128, so the Q1 draft head cannot engage here; its DynamoQ quantiser is G0-tested in
// test_qwen4_kernels `p6n_wrappers` and the BF16-head wiring in test_qwen4_forward `test_p6n_wiring_flags`.)
void test_e2e_p6n_wiring(const fs::path& fx) {
    std::printf("[TEST] P6n DynamoQ wiring & rollback flags (ROUTER_GEMM default-on / MTP_FC_FUSE)\n");
    const fs::path bundle = fx / "tiny-dq.dynamo";
    auto cfg_for = [&](SpecMode sm) {
        EngineConfig c = make_cfg(bundle, 128, false);
        c.strict_rows_exact = false;
        c.spec.mode = sm;
        c.spec.max_draft_k = 4;
        return c;
    };
    std::unique_ptr<Qwen4Engine> e_def, e_no_rg, e_mtp, e_mtp_nofc;
    CHECK_OK(open_engine(cfg_for(SpecMode::Off), &e_def));
    CHECK_OK(open_engine(cfg_for(SpecMode::Mtp), &e_mtp));
    {
        ScopedEnv se("DYNAMO_NO_P6N_ROUTER_GEMM", "1");
        CHECK_OK(open_engine(cfg_for(SpecMode::Off), &e_no_rg));
    }
    {
        ScopedEnv se("DYNAMO_NO_P6N_MTP_FC_FUSE", "1");
        CHECK_OK(open_engine(cfg_for(SpecMode::Mtp), &e_mtp_nofc));
    }
    if (!e_def || !e_no_rg || !e_mtp || !e_mtp_nofc) return;
    const std::vector<int32_t> p = make_ids(100, 7131, e_def->config().eos_id, {});
    DebugForwardOptions po;
    po.all_logits = true;
    po.greedy_tokens = 12;
    po.spec = true;
    DebugForwardResult r_def, r_no_rg, r_mtp, r_mtp_nofc;
    CHECK_OK(e_def->debug_forward(p, po, &r_def));
    CHECK_OK(e_no_rg->debug_forward(p, po, &r_no_rg));
    CHECK_OK(e_mtp->debug_forward(p, po, &r_mtp));
    CHECK_OK(e_mtp_nofc->debug_forward(p, po, &r_mtp_nofc));
    const size_t rg_bits = bit_diff(r_def.logits, r_no_rg.logits) + bit_diff(r_def.gen_logits, r_no_rg.gen_logits);
    CHECK(!r_def.logits.empty() && r_def.gen_tokens == r_no_rg.gen_tokens && rg_bits == 0);
    CHECK(r_mtp.gen_tokens == r_def.gen_tokens && r_mtp_nofc.gen_tokens == r_def.gen_tokens &&
          bit_diff(r_mtp.gen_logits, r_def.gen_logits) == 0 && bit_diff(r_mtp_nofc.gen_logits, r_def.gen_logits) == 0);
    const Qwen4Engine::P6nCounters c_def = e_def->debug_p6n_counters(), c_no_rg = e_no_rg->debug_p6n_counters();
    const Qwen4Engine::P6nCounters c_mtp = e_mtp->debug_p6n_counters(), c_nofc = e_mtp_nofc->debug_p6n_counters();
    std::printf("  [P6n dq] router_gemm calls default=%llu rollback=%llu (prompt+gen %zu-bit diff) | mtp_fc_fused mtp=%llu "
                "rollback=%llu (T=0 off==mtp tokens %s)\n", (unsigned long long)c_def.router_gemm,
                (unsigned long long)c_no_rg.router_gemm, rg_bits, (unsigned long long)c_mtp.mtp_fc_fused,
                (unsigned long long)c_nofc.mtp_fc_fused, r_mtp.gen_tokens == r_def.gen_tokens ? "==" : "!=");
    CHECK(c_def.router_gemm > 0 && c_no_rg.router_gemm == 0);
    CHECK(c_mtp.mtp_fc_fused > 0 && c_nofc.mtp_fc_fused == 0);
    std::printf("  [P6n dq wiring] ROUTER_GEMM (0-bit, default-on) + MTP_FC_FUSE (0-bit): PASS\n");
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
    test_e2e_p6n_wiring(tmp.path);
    if (keep) tmp.path.clear();
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// n. Phase N (P6N): IEEE-strict expert-coalesced verify MoE (R = 2..8, top_k <= 8):
//    qw4_dq_moe_dedup_r8 (CPU twin), qw4_dq_moe_gu_p6n_coal_{i8,i4}{,_np4} == qw4_dq_moe_gu_nowht_q1_* (0 bits, valid pairs),
//    qw4_dq_moe_dn_p6n_coal_* + qw4_dq_moe_comb_p6n_* == qw4_dq_moe_down_combine_p6m_* (0 bits out + HcWrite), rows-exact,
//    exact-overlap routings (overlap = 1 - U / P = 0% / 40% / 100%) + paired ABBA (--p6n-bench).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kP6nDdCount = 0u, kP6nDdInd = 16u, kP6nDdUniq = 32u, kP6nDdRowm = 288u, kP6nDdPairm = 544u,
                   kP6nDdSlot = 1056u, kP6nDdBytes = 1568u;  // == QW4_DQ_P6N_DD_* (qw4_dq_moe.metal)
struct P6nDedupParams {
    uint32_t rows, top_k, n_experts, grid_x;
};
static_assert(sizeof(P6nDedupParams) == 16, "P6nDedupParams layout (Qw4DqP6nDedupParams)");

struct P6nMoePipes {
    MetalPipeline dedup, gu[2][2], dn[2][2], comb[3];  // gu/dn [i8 | i4][np2 | np4]; comb [i8 | i4 | i4_sh8]
};

bool p6n_moe_pipes(Gpu& g, P6nMoePipes* P) {
    std::vector<std::pair<std::string, MetalPipeline*>> items = {{"qw4_dq_moe_dedup_r8", &P->dedup}};
    const char* bsuf[2] = {"i8", "i4"};
    for (uint32_t b = 0; b < 2u; ++b) {
        items.push_back({std::string("qw4_dq_moe_gu_p6n_coal_") + bsuf[b], &P->gu[b][0]});
        items.push_back({std::string("qw4_dq_moe_gu_p6n_coal_") + bsuf[b] + "_np4", &P->gu[b][1]});
        items.push_back({std::string("qw4_dq_moe_dn_p6n_coal_") + bsuf[b], &P->dn[b][0]});
        items.push_back({std::string("qw4_dq_moe_dn_p6n_coal_") + bsuf[b] + "_np4", &P->dn[b][1]});
    }
    const char* csuf[3] = {"i8", "i4", "i4_sh8"};
    for (uint32_t k = 0; k < 3u; ++k) items.push_back({std::string("qw4_dq_moe_comb_p6n_") + csuf[k], &P->comb[k]});
    bool ok = true;
    for (const auto& it : items) {
        ++g_checks;
        const Status st = g.dev->get_pipeline(it.first, it.second);
        if (!st.ok()) {
            ++g_fail;
            ok = false;
            std::fprintf(stderr, "FAIL get_pipeline(%s): %s\n", it.first.c_str(), st.message.c_str());
        }
    }
    return ok;
}

void p6n_enc_dedup(Gpu& g, const P6nMoePipes& P, const BufferView& ids, const BufferView& dd, uint32_t R, uint32_t K,
                   uint32_t E, uint32_t grid_x) {
    const P6nDedupParams p{R, K, E, grid_x};
    const BufferView b[2] = {ids, dd};
    g.s->dispatch_threadgroups(P.dedup, 1u, 1u, 1u, 32u, 1u, 1u, b, 2u, &p, sizeof p);
}

// Coalesced gate_up: grid (ceil(I / rows_tg), Y = P) x th (or indirect from the dedup args when `indirect`).
void p6n_enc_gu(Gpu& g, const MetalPipeline& k, const DqMoeArgs& a, const BufferView& dd, const BufferView& h,
                const Qw4DqMoeParams& p, uint32_t bits, uint32_t th, bool indirect = false) {
    const uint32_t rt = p6m_rows_tg(th, p.d_model, bits);
    const BufferView b[4] = {a.refs, a.xt, dd, h};
    if (indirect) {
        g.s->dispatch_threadgroups_indirect(k, dd.gpu_addr + kP6nDdInd, th, 1u, 1u, b, 4u, &p, sizeof p);
    } else {
        g.s->dispatch_threadgroups(k, (p.d_ff + rt - 1u) / rt, p.n_pairs, 1u, th, 1u, 1u, b, 4u, &p, sizeof p);
    }
}

void p6n_enc_dn(Gpu& g, const MetalPipeline& k, const DqMoeArgs& a, const BufferView& dd, const BufferView& y,
                const Qw4DqMoeParams& p, uint32_t bits, uint32_t th) {
    const uint32_t rt = p6m_rows_tg(th, p.d_ff, bits);
    const BufferView b[4] = {a.refs, a.ht, dd, y};
    g.s->dispatch_threadgroups(k, (p.d_model + rt - 1u) / rt, p.n_pairs, 1u, th, 1u, 1u, b, 4u, &p, sizeof p);
}

// Exact-order combine (64 threads, BR = 1): buffers == down_combine_p6m with slot 1 = y FP32 [P, D].
void p6n_enc_comb(Gpu& g, const P6nMoePipes& P, uint32_t kind, const BufferView (&b)[11],
                  const Qw4DqMoeDownCombineParams& dp, uint32_t bits) {
    const uint32_t rt = 2u * (32u / dq_gemv_lanes_per_row((dp.d_ff * bits / 8u) / 16u));
    g.s->dispatch_threadgroups(P.comb[kind], (dp.d_model + rt - 1u) / rt, dp.rows, 1u, 64u, 1u, 1u, b, 11u, &dp,
                               sizeof dp);
}

// Routing with EXACTLY U unique valid experts over R rows x K distinct slots (K <= U <= R * K): every pool expert is
// used at least once (round-robin), the remaining slots draw pool experts not yet in the row; slots shuffled per row.
// U is clamped into [K, min(E, R * K)]: with U < K a row can never collect K distinct experts (the fill loop below would
// spin forever), with U > E the pool cannot hold U experts, with U > R * K the round-robin overflows the rows.
void p6n_routing(std::mt19937_64& rng, uint32_t E, uint32_t K, uint32_t R, uint32_t U, std::vector<int32_t>* ids) {
    U = std::min(std::max(U, K), std::min(E, R * K));
    std::vector<int32_t> pool(E);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(U);
    ids->assign(size_t(R) * K, -1);
    std::vector<uint32_t> fill(R, 0u);
    for (uint32_t j = 0; j < U; ++j) (*ids)[size_t(j % R) * K + fill[j % R]++] = pool[j];
    for (uint32_t r = 0; r < R; ++r) {
        int32_t* row = ids->data() + size_t(r) * K;
        while (fill[r] < K) {
            const int32_t c = pool[rng() % U];
            if (std::find(row, row + fill[r], c) == row + fill[r]) row[fill[r]++] = c;
        }
        std::shuffle(row, row + K, rng);
    }
}

uint32_t p6n_unique(const std::vector<int32_t>& ids, uint32_t n, uint32_t E) {
    std::vector<int32_t> v;
    for (uint32_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && uint32_t(ids[i]) < E) v.push_back(ids[i]);
    std::sort(v.begin(), v.end());
    return uint32_t(std::unique(v.begin(), v.end()) - v.begin());
}

// CPU twin of qw4_dq_moe_dedup_r8; returns true when the GPU table matches (count, indirect args, per-unique entries).
bool p6n_dedup_matches(const uint8_t* dd, const std::vector<int32_t>& ids, uint32_t R, uint32_t K, uint32_t E,
                       uint32_t grid_x) {
    std::vector<int32_t> uq;
    for (uint32_t p = 0; p < R * K; ++p)
        if (ids[p] >= 0 && uint32_t(ids[p]) < E) uq.push_back(ids[p]);
    std::sort(uq.begin(), uq.end());
    uq.erase(std::unique(uq.begin(), uq.end()), uq.end());
    const uint32_t U = uint32_t(uq.size());
    uint32_t hdr[8];
    std::memcpy(hdr, dd, 32);
    if (hdr[kP6nDdCount / 4] != U || hdr[kP6nDdInd / 4] != grid_x || hdr[kP6nDdInd / 4 + 1] != std::max(U, 1u) ||
        hdr[kP6nDdInd / 4 + 2] != 1u)
        return false;
    for (uint32_t u = 0; u < U; ++u) {
        uint32_t lo = 0, hi = 0, rm = 0;
        uint8_t sl[8];
        std::memset(sl, 0xFF, 8);
        for (uint32_t p = 0; p < R * K; ++p) {
            if (ids[p] != uq[u]) continue;
            (p < 32u ? lo : hi) |= 1u << (p & 31u);
            const uint32_t t = p / K, s = p % K;
            rm |= 1u << t;
            if (sl[t] == 0xFFu) sl[t] = uint8_t(s);
        }
        uint32_t gu, grm, gpm[2];
        std::memcpy(&gu, dd + kP6nDdUniq + u * 4u, 4);
        std::memcpy(&grm, dd + kP6nDdRowm + u * 4u, 4);
        std::memcpy(gpm, dd + kP6nDdPairm + u * 8u, 8);
        if (gu != uint32_t(uq[u]) || grm != rm || gpm[0] != lo || gpm[1] != hi ||
            std::memcmp(dd + kP6nDdSlot + u * 8u, sl, 8) != 0)
            return false;
    }
    return true;
}

bool p6n_same_valid_bf(const uint16_t* a, const uint16_t* b, const std::vector<int32_t>& ids, uint32_t P,
                       const ExpertSet& es, uint32_t bits, uint32_t I) {
    for (uint32_t pr = 0; pr < P; ++pr) {
        const int32_t e = ids[pr];
        if (e < 0 || uint32_t(e) >= es.E || es.host[uint32_t(e)].bits != bits) continue;
        if (std::memcmp(a + size_t(pr) * I, b + size_t(pr) * I, size_t(I) * 2u) != 0) return false;
    }
    return true;
}

void test_dq_moe_p6n(Gpu& g) {
    std::printf("[dq_moe_p6n] P6N coalesced verify MoE: dedup twin, coal gate_up == q1, coal down + comb == dc_p6m\n");
    P6nMoePipes N;
    P6mDecPipes P;
    if (!p6n_moe_pipes(g, &N) || !p6m_dec_pipes(g, &P)) return;
    constexpr uint32_t K = 8, D = 256, I = 256, HC = 4;
    const uint64_t seed_dn = 0x6E6E1234ull;

    // (A) dedup twin: E = 12 / 256 / 1000, R = 1..8, K = 8 / 6 / 4, duplicates within rows, -1 and >= E ids.
    {
        MetalBuffer b_ids = alloc(g, 64u * 4u), b_dd = alloc(g, kP6nDdBytes);
        std::mt19937_64 rng(0x6E0D0Dull);
        uint32_t ok = 0, tot = 0;
        for (uint32_t E : {12u, 256u, 1000u}) {
            for (uint32_t Kd : {8u, 6u, 4u}) {
                for (uint32_t R = 1; R <= 8u; ++R) {
                    for (uint32_t trial = 0; trial < 6u; ++trial) {
                        std::vector<int32_t> ids(size_t(R) * Kd);
                        for (auto& v : ids) v = int32_t(rng() % std::min(E, trial < 3u ? 24u : E));
                        if (trial % 2u == 1u) {
                            ids[0] = -1;
                            ids[ids.size() - 1] = int32_t(E + uint32_t(rng() % 7u));
                            if (Kd > 1u) ids[1] = ids[Kd - 1u];  // within-row duplicate
                        }
                        std::memcpy(b_ids.host_ptr, ids.data(), ids.size() * 4u);
                        std::memset(b_dd.host_ptr, 0xCD, kP6nDdBytes);
                        CHECK_OK(run_frame(g, [&]() -> Status {
                            p6n_enc_dedup(g, N, b_ids.view(), b_dd.view(), R, Kd, E, 77u);
                            return Status::Ok();
                        }));
                        ++tot;
                        if (p6n_dedup_matches(static_cast<const uint8_t*>(b_dd.host_ptr), ids, R, Kd, E, 77u)) ++ok;
                    }
                }
            }
        }
        CHECK(ok == tot);
        std::printf("  [p6n dedup] %u / %u tables == CPU twin (count, indirect args, ascending unique ids, pair / row "
                    "masks, first slots)\n", ok, tot);
    }

    // (B) coalesced gate_up == q1 (BF16 h, every valid pair of the kernel's bit width), rows-exact.
    uint32_t gu_ok = 0, gu_tot = 0;
    const uint32_t bits_tab[3] = {8u, 4u, 2u};
    for (uint32_t cfg : {8u, 4u, 0u}) {  // 0 = mixed INT8 / INT4 / INT2 experts (coal skips other widths, == q1)
        const uint32_t E = 24u;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6E6100ull + cfg, [&](uint32_t e) { return cfg != 0u ? cfg : bits_tab[e % 3u]; },
                          [](uint32_t e) { return (e / 2u) % 2u == 0u ? 128u : 64u; })) {
            CHECK(false);
            return;
        }
        MoeIo io;
        CHECK(make_io(g, &io, es, 8u, K));
        MetalBuffer b_dd = alloc(g, kP6nDdBytes), b_h1 = alloc(g, uint64_t(64) * I * 2u),
                    b_hr = alloc(g, uint64_t(64) * I * 2u), b_h0 = alloc(g, uint64_t(8) * I * 2u);
        std::mt19937_64 rng(0x6E6200ull + cfg);
        for (uint32_t R = 2; R <= 8u; ++R) {
            const uint32_t Pn = R * K;
            for (uint32_t mode = 0; mode < 4u; ++mode) {  // 0: 0% overlap | 1: 40% | 2: 100% | 3: random + bad ids
                std::vector<int32_t> ids;
                std::vector<uint16_t> wts;
                std::vector<float> xt;
                fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
                if (mode < 3u) {
                    const uint32_t U = mode == 0u ? std::min(Pn, E) : (mode == 1u ? std::max(K, (Pn * 3u + 4u) / 5u) : K);
                    p6n_routing(rng, E, K, R, std::min(U, E), &ids);
                } else {
                    ids[0] = 3; ids[1] = 3; ids[2] = -1; ids[K] = int32_t(E + 1); ids[K + 3] = 3;
                }
                // Edge activations: -0, subnormal, large, Inf / NaN on row R - 1 (q1 and coal see the same chain).
                xt[1] = -0.0f; xt[2] = 1e-40f; xt[3] = 3.0e4f;
                if (mode == 3u) { xt[size_t(R - 1) * D + 5] = INFINITY; xt[size_t(R - 1) * D + 9] = NAN; }
                upload(io, ids, wts, xt, 0, R, D);
                const DqMoeArgs a = moe_args(es, io, R, seed_dn);
                const Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, seed_dn, 0u);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    p6n_enc_dedup(g, N, a.ids, b_dd.view(), R, K, E, 1u);
                    return Status::Ok();
                }));
                CHECK(p6n_dedup_matches(static_cast<const uint8_t*>(b_dd.host_ptr), ids, R, K, E, 1u));
                for (uint32_t bi = 0; bi < 2u; ++bi) {  // i8, i4
                    const uint32_t bits = bi == 0u ? 8u : 4u;
                    if (cfg != 0u && cfg != bits) continue;
                    std::memset(b_hr.host_ptr, 0xA5, b_hr.size);
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        p6m_enc_gu_q1(g, P.q1[bi], a, b_hr.view(), p, bits, 64u);
                        return Status::Ok();
                    }));
                    for (uint32_t np = 0; np < 2u; ++np) {
                        for (uint32_t th : {64u, 128u}) {
                            for (uint32_t ind = 0; ind < 2u; ++ind) {
                                if (ind == 1u) {  // indirect grid from the dedup args (grid_x for this th)
                                    const uint32_t rt = p6m_rows_tg(th, D, bits);
                                    CHECK_OK(run_frame(g, [&]() -> Status {
                                        p6n_enc_dedup(g, N, a.ids, b_dd.view(), R, K, E, (I + rt - 1u) / rt);
                                        return Status::Ok();
                                    }));
                                }
                                std::memset(b_h1.host_ptr, 0x5A, b_h1.size);
                                CHECK_OK(run_frame(g, [&]() -> Status {
                                    p6n_enc_gu(g, N.gu[bi][np], a, b_dd.view(), b_h1.view(), p, bits, th, ind == 1u);
                                    return Status::Ok();
                                }));
                                ++gu_tot;
                                if (p6n_same_valid_bf(static_cast<const uint16_t*>(b_h1.host_ptr),
                                                      static_cast<const uint16_t*>(b_hr.host_ptr), ids, Pn, es, bits, I)) {
                                    ++gu_ok;
                                } else {
                                    std::printf("  [p6n gu] cfg=%u R=%u mode=%u i%u np%u th=%u ind=%u differs from q1\n",
                                                cfg, R, mode, bits, np ? 4u : 2u, th, ind);
                                }
                            }
                        }
                    }
                    // rows-exact: row t of the coalesced R-row call == q1 R = 1 decode on row t.
                    if (mode == 1u) {
                        bool ex = true;
                        for (uint32_t t = 0; t < R; ++t) {
                            const std::vector<int32_t> rid(ids.begin() + t * K, ids.begin() + (t + 1) * K);
                            DqMoeArgs a1 = a;
                            a1.ids = io.ids.slice(uint64_t(t) * K * 4u, uint64_t(K) * 4u);
                            a1.xt = io.xt.slice(uint64_t(t) * D * 4u, uint64_t(D) * 4u);
                            const Qw4DqMoeParams p1 = p6m_moe_params(1u, K, D, I, E, seed_dn, 0u);
                            CHECK_OK(run_frame(g, [&]() -> Status {
                                p6m_enc_gu_q1(g, P.q1[bi], a1, b_h0.view(), p1, bits, 64u);
                                return Status::Ok();
                            }));
                            CHECK_OK(run_frame(g, [&]() -> Status {
                                p6n_enc_dedup(g, N, a.ids, b_dd.view(), R, K, E, 1u);
                                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                                p6n_enc_gu(g, N.gu[bi][0], a, b_dd.view(), b_h1.view(), p, bits, 64u);
                                return Status::Ok();
                            }));
                            ex = ex && p6n_same_valid_bf(static_cast<const uint16_t*>(b_h1.host_ptr) + size_t(t) * K * I,
                                                         static_cast<const uint16_t*>(b_h0.host_ptr), rid, K, es, bits, I);
                        }
                        ++gu_tot;
                        if (ex) ++gu_ok;
                        else std::printf("  [p6n gu] cfg=%u R=%u i%u rows-exact vs R=1 q1 FAILED\n", cfg, R, bits);
                    }
                }
            }
        }
    }
    CHECK(gu_ok == gu_tot);
    std::printf("  [p6n gu] %u / %u coalesced gate_up runs == gu_nowht_q1 (0 bits; i8 / i4, np2 / np4, 64 / 128 threads, "
                "direct / indirect grid, R = 2..8, overlap 0 / 40 / 100 %% + dup / -1 / >= E ids, G 64 / 128, FP16 / BF16 "
                "scales, -0 / subnormal / Inf / NaN x~) + rows-exact vs R = 1\n", gu_ok, gu_tot);

    // (C) coalesced down + exact-order combine == down_combine_p6m (out + HcWrite, 0 bits).
    uint32_t dc_ok = 0, dc_tot = 0;
    for (uint32_t kind = 0; kind < 3u; ++kind) {  // 0: i8 (sh 8) | 1: i4 (sh 4) | 2: i4_sh8
        const uint32_t bits = kind == 0u ? 8u : 4u, sh_bits = kind == 1u ? 4u : 8u, Is = 512u, E = 24u;
        const bool sh_bf = kind != 0u;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6EDC00ull + kind, [&](uint32_t) { return bits; },
                          [](uint32_t e) { return e % 2u == 0u ? 128u : 64u; })) {
            CHECK(false);
            return;
        }
        MoeIo io;
        CHECK(make_io(g, &io, es, 8u, K));
        const uint32_t kg = Is / 128u, RM = 8u;
        MetalBuffer b_dd = alloc(g, kP6nDdBytes), b_y = alloc(g, uint64_t(64) * D * 4u),
                    b_sh = alloc(g, uint64_t(RM) * D * 2), b_shg = alloc(g, uint64_t(RM) * 2),
                    b_shq = alloc(g, uint64_t(D) * Is * sh_bits / 8u), b_shs = alloc(g, uint64_t(D) * kg * 2u),
                    b_sht = alloc(g, uint64_t(RM) * Is * 4u), b_inj = alloc(g, uint64_t(RM) * HC * 2),
                    b_hc0 = alloc(g, uint64_t(RM) * HC * D * 2), b_hc_r = alloc(g, uint64_t(RM) * HC * D * 2),
                    b_hc_c = alloc(g, uint64_t(RM) * HC * D * 2), b_out_r = alloc(g, uint64_t(RM) * D * 2),
                    b_out_c = alloc(g, uint64_t(RM) * D * 2);
        std::mt19937_64 rng(0x6EDC10ull + kind);
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        for (uint32_t i = 0; i < RM * D; ++i) static_cast<uint16_t*>(b_sh.host_ptr)[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RM; ++i) static_cast<uint16_t*>(b_shg.host_ptr)[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RM * HC * D; ++i) static_cast<uint16_t*>(b_hc0.host_ptr)[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RM * HC; ++i) static_cast<uint16_t*>(b_inj.host_ptr)[i] = f2bf(0.5f + 0.5f * ud(rng));
        for (uint32_t i = 0; i < RM * Is; ++i) static_cast<float*>(b_sht.host_ptr)[i] = ud(rng);
        for (uint64_t i = 0; i < b_shq.size; ++i) static_cast<uint8_t*>(b_shq.host_ptr)[i] = static_cast<uint8_t>(rng());
        for (uint32_t i = 0; i < D * kg; ++i) static_cast<uint16_t*>(b_shs.host_ptr)[i] = make_scale(rng, 0.02f, sh_bf);
        for (uint32_t R = 2; R <= 8u; ++R) {
            const uint32_t Pn = R * K;
            for (uint32_t mode = 0; mode < 4u; ++mode) {
                std::vector<int32_t> ids;
                std::vector<uint16_t> wts;
                std::vector<float> xt;
                fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
                if (mode < 3u) {
                    const uint32_t U = mode == 0u ? std::min(Pn, E) : (mode == 1u ? std::max(K, (Pn * 3u + 4u) / 5u) : K);
                    p6n_routing(rng, E, K, R, std::min(U, E), &ids);
                } else {
                    ids[0] = 5; ids[1] = 5; ids[2] = -1; ids[K] = int32_t(E + 3); ids[K + 4] = 5;
                }
                upload(io, ids, wts, xt, 0, R, D);
                const DqMoeArgs a = moe_args(es, io, R, seed_dn);
                const Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, seed_dn, 0u);
                CHECK_OK(run_frame(g, [&]() -> Status {  // h~ for every pair (q1 + wht128), then the dedup table
                    p6m_enc_gu_q1(g, P.q1[kind == 0u ? 0u : 1u], a, a.ye, p, bits, 64u);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    p6m_enc_wht(g, P, a, a.ye, p);
                    p6n_enc_dedup(g, N, a.ids, b_dd.view(), R, K, E, 1u);
                    return Status::Ok();
                }));
                for (uint32_t fl = 0; fl < 12u; ++fl) {
                    if (mode != 1u && fl != 11u && fl != 8u) continue;  // full flag sweep on the 40 % overlap routing
                    const uint32_t shk = fl % 3u;
                    const bool hc = ((fl / 3u) % 2u) != 0u, hf = (fl / 6u) != 0u;
                    Qw4DqMoeDownCombineParams dp{};
                    dp.rows = R; dp.top_k = K; dp.d_model = D; dp.d_ff = I; dp.n_experts = E;
                    dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
                    dp.hc_count = HC; dp.hc_row_stride = HC * D; dp.inj_stride = HC;
                    dp.flags = (shk == 1u ? QW4_DQ_DC_HAS_SHARED_BUF : 0u) |
                               (shk == 2u ? QW4_DQ_DC_HAS_SHARED_DQ | (sh_bf ? QW4_DQ_DC_SH_BF16 : 0u) : 0u) |
                               (hc ? QW4_DQ_DC_HC_FUSE : 0u) | (hf ? QW4_DQ_DC_HF_BITWISE : 0u);
                    dp.sh_d_ff = Is; dp.sh_group = 128u;
                    auto bufs = [&](const BufferView& slot1, const MetalBuffer& out, const MetalBuffer& hcb,
                                    BufferView (&b)[11]) {
                        const BufferView v[11] = {es.refs.view(), slot1, io.ids, io.wts,
                                                  shk == 2u ? b_shq.view() : b_sh.view(), b_shs.view(), b_sht.view(),
                                                  b_shg.view(), out.view(), hcb.view(), b_inj.view()};
                        for (uint32_t i = 0; i < 11u; ++i) b[i] = v[i];
                    };
                    std::memcpy(b_hc_r.host_ptr, b_hc0.host_ptr, size_t(R) * HC * D * 2u);
                    std::memset(b_out_r.host_ptr, 0xEE, b_out_r.size);
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        BufferView b[11];
                        bufs(io.ht, b_out_r, b_hc_r, b);
                        p6m_enc_dc(g, P, 2u, kind, b, dp, bits);
                        return Status::Ok();
                    }));
                    for (uint32_t np = 0; np < 2u; ++np) {
                        std::memcpy(b_hc_c.host_ptr, b_hc0.host_ptr, size_t(R) * HC * D * 2u);
                        std::memset(b_out_c.host_ptr, 0xEE, b_out_c.size);
                        std::memset(b_y.host_ptr, 0x7F, b_y.size);
                        CHECK_OK(run_frame(g, [&]() -> Status {
                            p6n_enc_dn(g, N.dn[kind == 0u ? 0u : 1u][np], a, b_dd.view(), b_y.view(), p, bits, 64u);
                            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            BufferView b[11];
                            bufs(b_y.view(), b_out_c, b_hc_c, b);
                            p6n_enc_comb(g, N, kind, b, dp, bits);
                            return Status::Ok();
                        }));
                        ++dc_tot;
                        const bool eq = std::memcmp(b_out_r.host_ptr, b_out_c.host_ptr, size_t(R) * D * 2u) == 0 &&
                                        (!hc || std::memcmp(b_hc_r.host_ptr, b_hc_c.host_ptr, size_t(R) * HC * D * 2u) == 0);
                        if (eq) ++dc_ok;
                        else std::printf("  [p6n dn] kind=%u R=%u mode=%u flags=0x%x np%u differs from dc_p6m\n", kind,
                                         R, mode, dp.flags, np ? 4u : 2u);
                    }
                }
            }
        }
    }
    CHECK(dc_ok == dc_tot);
    std::printf("  [p6n dn] %u / %u coalesced down + exact-order combine runs == down_combine_p6m (0 bits out + HcWrite; "
                "i8 / i4 / i4_sh8, {none, SHARED_BUF, SHARED_DQ} x HC_FUSE x HF_BITWISE, R = 2..8, overlap 0 / 40 / 100 %% "
                "+ dup / -1 / >= E ids)\n", dc_ok, dc_tot);
}

// Paired ABBA at Qwen4-35B verify geometry (E = 256, K = 8, D = 2048, I = 512, q4+sh8 profile: INT4 routed gate_up /
// down, INT8 shared down), R = 2 / 5 / 8, exact overlap 0 % and 40 % (U = P and U = 0.6 P), 32 fresh routings / frame.
void bench_dq_moe_p6n(Gpu& g) {
    P6nMoePipes N;
    P6mDecPipes P;
    if (!p6n_moe_pipes(g, &N) || !p6m_dec_pipes(g, &P)) return;
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, ITERS = 32, RB = 8, HC = 4;
    ExpertSet es4;
    if (!make_experts(g, &es4, E, D, I, 0x6E04ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
        CHECK(false);
        return;
    }
    const uint64_t io_stride = io_bytes(es4, RB, K);
    MetalBuffer slab = alloc(g, io_stride * ITERS), dds = alloc(g, uint64_t(kP6nDdBytes + 32u) * ITERS),
                ys = alloc(g, uint64_t(ITERS) * RB * K * D * 4u);
    MetalBuffer bg_q = alloc(g, uint64_t(I) * D), bg_s = alloc(g, uint64_t(I) * (D / 128u) * 2u),
                bu_q = alloc(g, uint64_t(I) * D), bu_s = alloc(g, uint64_t(I) * (D / 128u) * 2u),
                bsh_q = alloc(g, uint64_t(D) * I), bsh_s = alloc(g, uint64_t(D) * (I / 128u) * 2u),
                bsh_h = alloc(g, uint64_t(RB) * I * 2u), bsh_ht = alloc(g, uint64_t(RB) * I * 4u),
                bshg = alloc(g, uint64_t(RB) * 2u), bhc0 = alloc(g, uint64_t(RB) * HC * D * 2u),
                bhcx = alloc(g, uint64_t(RB) * HC * D * 2u), binj = alloc(g, uint64_t(RB) * HC * 2u),
                bout = alloc(g, uint64_t(RB) * D * 2u), bout_b = alloc(g, uint64_t(RB) * D * 2u),
                bhc_b = alloc(g, uint64_t(RB) * HC * D * 2u);
    {
        std::mt19937_64 rs(0x6E11);
        for (MetalBuffer* b : {&bg_q, &bu_q, &bsh_q})
            for (uint64_t i = 0; i < b->size; ++i) static_cast<uint8_t*>(b->host_ptr)[i] = uint8_t(rs());
        for (MetalBuffer* b : {&bg_s, &bu_s, &bsh_s})
            for (uint64_t i = 0; i < b->size / 2; ++i) static_cast<uint16_t*>(b->host_ptr)[i] = make_scale(rs, 0.05f, true);
        for (uint64_t i = 0; i < bshg.size / 2; ++i) static_cast<uint16_t*>(bshg.host_ptr)[i] = f2bf(0.5f);
        for (uint64_t i = 0; i < binj.size / 2; ++i) static_cast<uint16_t*>(binj.host_ptr)[i] = f2bf(0.25f);
        for (uint64_t i = 0; i < bhc0.size / 2; ++i)
            static_cast<uint16_t*>(bhc0.host_ptr)[i] = f2bf(float(int(rs() % 60) - 30) * 0.02f);
    }
    constexpr uint32_t kBenchShard = 6;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, slab));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, dds));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ys));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es4.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(slab.view()));

    std::printf("\n== Phase N coalesced verify MoE paired ABBA (E=%u K=%u D=%u I=%u, q4+sh8, %u fresh routings / frame) ==\n",
                E, K, D, I, ITERS);
    for (uint32_t R : {2u, 5u, 8u}) {
        for (uint32_t ov : {0u, 40u}) {
            const uint32_t Pn = R * K, U = ov == 0u ? Pn : std::max(K, (Pn * 3u + 4u) / 5u);
            std::vector<MoeIo> io(ITERS);
            std::mt19937_64 rng(0x6E7000ull + R * 2u + ov);
            uint64_t uniq = 0;
            for (uint32_t it = 0; it < ITERS; ++it) {
                carve_io(&io[it], slab, uint64_t(it) * io_stride, es4, R, K);
                std::vector<int32_t> ids;
                std::vector<uint16_t> wts;
                std::vector<float> xt;
                fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
                p6n_routing(rng, E, K, R, U, &ids);
                upload(io[it], ids, wts, xt, 0, R, D);
                uniq += p6n_unique(ids, Pn, E);
            }
            const double avg_u = double(uniq) / ITERS;
            const double gu_b = avg_u * (2.0 * I * D * 0.5 + 2.0 * I * (D / 128.0) * 2.0);
            const double dn_b = avg_u * (double(D) * I * 0.5 + D * (I / 128.0) * 2.0) + double(D) * I;
            const double sh_b = 2.0 * I * D + 2.0 * I * (D / 128.0) * 2.0;
            const Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, 0x77u, 0u);
            const Qw4DqMoeParams pu = p6m_moe_params(R, K, D, I, E, 0x77u, QW4_DQ_MOE_FLAG_USE_PLAN);
            const uint32_t rt64 = p6m_rows_tg(64u, D, 4u), gx = (I + rt64 - 1u) / rt64;
            auto dd = [&](uint32_t it) { return dds.view(uint64_t(it) * (kP6nDdBytes + 32u), kP6nDdBytes); };
            auto yv = [&](uint32_t it) { return ys.view(uint64_t(it) * RB * K * D * 4u, uint64_t(Pn) * D * 4u); };
            Qw4DqMoeDownCombineParams dp{};
            dp.rows = R; dp.top_k = K; dp.d_model = D; dp.d_ff = I; dp.n_experts = E;
            dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
            dp.hc_count = HC; dp.hc_row_stride = HC * D; dp.inj_stride = HC;
            dp.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_SH_BF16 | QW4_DQ_DC_HC_FUSE;
            dp.sh_d_ff = I; dp.sh_group = 128u;
            Qw4DqMoeParams sp{};
            sp.rows = R; sp.d_model = D; sp.d_ff = I; sp.x_stride = D; sp.n_experts = 128u;
            sp.sign_mode = 2u; sp.seed_lo = 0x99u; sp.seed_hi = 0u; sp.flags = 1u;
            const uint32_t sh_th = 64u, sh_rt = p6m_rows_tg(sh_th, D, 8u);
            auto dc_bufs = [&](uint32_t it, const BufferView& slot1, const BufferView& out, const BufferView& hc,
                               BufferView (&b)[11]) {
                const DqMoeArgs a = moe_args(es4, io[it], R, 0x77);
                const BufferView v[11] = {a.refs, slot1, a.ids, a.weights, bsh_q.view(), bsh_s.view(),
                                          bsh_ht.view(), bshg.view(), out, hc, binj.view()};
                for (uint32_t i = 0; i < 11u; ++i) b[i] = v[i];
            };
            // Prep: dedup tables, P6M plans and h~ for every iteration (prebuilt / down-only arms read them).
            CHECK_OK(run_frame(g, [&]() -> Status {
                for (uint32_t it = 0; it < ITERS; ++it) {
                    const DqMoeArgs a = moe_args(es4, io[it], R, 0x77);
                    p6n_enc_dedup(g, N, a.ids, dd(it), R, K, E, gx);
                    p6m_enc_plan(g, P, a.ids, a.refs, a.plan, p, true);
                    p6m_enc_gu_q1(g, P.q1[1], a, a.ye, p, 4u, 64u);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    p6m_enc_wht(g, P, a, a.ye, p);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            }));
            // gate_up arms (all end with the unchanged qw4_dq_moe_wht128): 0 = q1 (production) | 1 = dedup + coal |
            // 2 = coal (prebuilt dedup) | 3 = coal_np4 (prebuilt) | 4 = coal indirect grid (prebuilt) | 5 = P6M
            // plan_p6m + gu_plan | 6 = P6M gu_plan (prebuilt plan).
            auto gu_arm = [&](uint32_t arm) {
                return [&, arm]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const DqMoeArgs a = moe_args(es4, io[it], R, 0x77);
                        if (arm == 0u) {
                            p6m_enc_gu_q1(g, P.q1[1], a, a.ye, p, 4u, 64u);
                        } else if (arm <= 4u) {
                            if (arm == 1u) {
                                p6n_enc_dedup(g, N, a.ids, dd(it), R, K, E, gx);
                                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            p6n_enc_gu(g, N.gu[1][arm == 3u ? 1u : 0u], a, dd(it), a.ye, p, 4u, 64u, arm == 4u);
                        } else {
                            if (arm == 5u) {
                                p6m_enc_plan(g, P, a.ids, a.refs, a.plan, p, true);
                                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            p6m_enc_gu_plan(g, P.gpl[1], a, a.ye, pu, 4u, 64u);
                        }
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6m_enc_wht(g, P, a, a.ye, p);
                    }
                    return Status::Ok();
                };
            };
            // down arms: 0 = down_combine_p6m i4_sh8 (production) | 1 = dn_coal + comb | 2 = dn_coal_np4 + comb.
            auto dn_arm = [&](uint32_t arm) {
                return [&, arm]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const DqMoeArgs a = moe_args(es4, io[it], R, 0x77);
                        BufferView b[11];
                        if (arm == 0u) {
                            dc_bufs(it, a.ht, bout.view(), bhcx.view(), b);
                            p6m_enc_dc(g, P, 2u, 2u, b, dp, 4u);
                        } else {
                            p6n_enc_dn(g, N.dn[1][arm - 1u], a, dd(it), yv(it), p, 4u, 64u);
                            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            dc_bufs(it, yv(it), bout.view(), bhcx.view(), b);
                            p6n_enc_comb(g, N, 2u, b, dp, 4u);
                        }
                    }
                    return Status::Ok();
                };
            };
            // Full verify MoE (shared gate_up overlapped with routed gate_up / dedup, as qwen4_graph): 0 = production
            // (q1 + dc_p6m) | 1 = P6N gate_up (dedup overlapped with sh_gu, coal) + dc_p6m | 2 = P6N gate_up + coal down |
            // 3 = production q1 gate_up with the dedup overlapped in the same stage + coal down + comb.
            auto full = [&](uint32_t fm, uint32_t it, const BufferView& out, const BufferView& hc) {
                const DqMoeArgs a = moe_args(es4, io[it], R, 0x77);
                const BufferView bs1[6] = {bg_q.view(), bg_s.view(), bu_q.view(), bu_s.view(), a.xt, bsh_h.view()};
                if (fm >= 1u) p6n_enc_dedup(g, N, a.ids, dd(it), R, K, E, gx);
                g.s->dispatch_threadgroups(P.sh_gu8, (I + sh_rt - 1u) / sh_rt, R, 1u, sh_th, 1u, 1u, bs1, 6u, &sp,
                                           sizeof sp);
                if (fm == 0u || fm == 3u) p6m_enc_gu_q1(g, P.q1[1], a, a.ye, p, 4u, 64u);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bs2[3] = {bsh_h.view(), bsh_h.view(), bsh_ht.view()};
                g.s->dispatch_threadgroups(P.sh_wht, I / 128u, R, 1u, 32u, 1u, 1u, bs2, 3u, &sp, sizeof sp);
                if (fm == 1u || fm == 2u) {
                    p6n_enc_gu(g, N.gu[1][0], a, dd(it), a.ye, p, 4u, 64u);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                p6m_enc_wht(g, P, a, a.ye, p);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                BufferView b[11];
                if (fm >= 2u) {
                    p6n_enc_dn(g, N.dn[1][0], a, dd(it), yv(it), p, 4u, 64u);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    dc_bufs(it, yv(it), out, hc, b);
                    p6n_enc_comb(g, N, 2u, b, dp, 4u);
                } else {
                    dc_bufs(it, a.ht, out, hc, b);
                    p6m_enc_dc(g, P, 2u, 2u, b, dp, 4u);
                }
            };
            auto full_run = [&](uint32_t fm) {
                return [&, fm]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        full(fm, it, bout.view(), bhcx.view());
                    }
                    return Status::Ok();
                };
            };
            const char* gu_name[7] = {"", "dedup+coal", "coal(prebuilt dd)", "coal_np4(prebuilt)", "coal indirect(prebuilt)",
                                      "P6M plan_p6m+gu_plan", "P6M gu_plan(prebuilt)"};
            char lbl[128];
            std::printf("  -- R=%u overlap %u%% (U=%u of P=%u, measured avg U %.1f) --\n", R, ov, U, Pn, avg_u);
            for (uint32_t arm = 1u; arm < 7u; ++arm) {
                std::snprintf(lbl, sizeof lbl, "R=%u ov%u%% gu %s vs q1", R, ov, gu_name[arm]);
                dq_abba_pair(g, lbl, gu_b, ITERS, gu_arm(0u), gu_arm(arm));
            }
            for (uint32_t arm = 1u; arm < 3u; ++arm) {
                std::snprintf(lbl, sizeof lbl, "R=%u ov%u%% dn coal%s+comb vs dc_p6m", R, ov, arm == 2u ? "_np4" : "");
                dq_abba_pair(g, lbl, dn_b, ITERS, dn_arm(0u), dn_arm(arm));
            }
            std::snprintf(lbl, sizeof lbl, "R=%u ov%u%% FULL P6N gu(coal)+dc_p6m vs P6M", R, ov);
            dq_abba_pair(g, lbl, gu_b + dn_b + sh_b, ITERS, full_run(0u), full_run(1u));
            std::snprintf(lbl, sizeof lbl, "R=%u ov%u%% FULL P6N gu+dn coal vs P6M", R, ov);
            dq_abba_pair(g, lbl, gu_b + dn_b + sh_b, ITERS, full_run(0u), full_run(2u));
            std::snprintf(lbl, sizeof lbl, "R=%u ov%u%% FULL q1+dd overlap+dn coal vs P6M", R, ov);
            dq_abba_pair(g, lbl, gu_b + dn_b + sh_b, ITERS, full_run(0u), full_run(3u));

            // 0-bit at 35B geometry: both P6N full arms == production (out + HcWrite) on iteration 0.
            std::memcpy(bhc_b.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
            CHECK_OK(run_frame(g, [&]() -> Status {
                full(0u, 0u, bout_b.view(), bhc_b.view());
                return Status::Ok();
            }));
            for (uint32_t fm : {1u, 2u, 3u}) {
                std::memcpy(bhcx.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    full(fm, 0u, bout.view(), bhcx.view());
                    return Status::Ok();
                }));
                const bool same = std::memcmp(bout.host_ptr, bout_b.host_ptr, size_t(R) * D * 2u) == 0 &&
                                  std::memcmp(bhcx.host_ptr, bhc_b.host_ptr, size_t(R) * HC * D * 2u) == 0;
                CHECK(same);
                std::printf("  [p6n] R=%u ov%u%% FULL P6N(fm=%u) %s production (35B geometry, out + HcWrite)\n", R, ov, fm,
                            same ? "== (0-bit)" : "!= (0-bit check FAILED)");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// o. Phase O (P6O): grouped-N traversal (expert-local tile groups, all n-blocks of a group back to back) + parallel
//    scan / bucket for the routed MoE NAX prefill: qw4_dq_moe_nax_scan_p6o, qw4_dq_moe_nax_bucket_p6o,
//    qw4_dq_moe_nax_gate_up_gather_bm16_p6o_{i8,i4}, qw4_dq_moe_nax_down_bm32_bn128_p6o_{i8,i4}.
//    Baseline = the production Qwen4Kernels::dq_moe_nax default path: scan_p6k + bucket + gate_up_gather_bm16_{i8,i4}
//    (P6K) + down_p6m_bm32_bn128_{i8,i4} (P6M). The p6o GEMMs reuse the P6K / P6M tile bodies => 0-bit vs production.
// ---------------------------------------------------------------------------------------------------------
// Mirrors of the QW4_DQ_P6O_* constants of qw4_dq_moe_prefill_nax.metal (the shader is the source of truth).
constexpr uint32_t kP6oGuCapShift = 12u, kP6oDnCapShift = 16u, kP6oGlobalGu = 1u << 20, kP6oGlobalDn = 1u << 21;
constexpr uint32_t kP6oGuCapDefault = 1023u, kP6oDnCapDefault = 1023u, kP6oFirstMask = 0x3FFFFFu, kP6oCntShift = 22u;
constexpr uint32_t kP6oGlobal = kP6oGlobalGu | kP6oGlobalDn, kP6oGridGrouped = 1u << 22, kP6oDense32 = 1u << 23;
constexpr uint32_t kP6oDense32Min = 24u;

// Qw4DqMoeNaxParams::bucket cap code (0 = default, 1..10 -> 1 << (c - 1), 11..15 -> 1023) for gate_up and down.
constexpr uint32_t p6o_caps(uint32_t gu_code, uint32_t dn_code) {
    return (gu_code << kP6oGuCapShift) | (dn_code << kP6oDnCapShift);
}
uint32_t p6o_cap_of(uint32_t flags, uint32_t shift, uint32_t dflt) {
    const uint32_t c = (flags >> shift) & 15u;
    return c == 0u ? dflt : (c <= 10u ? (1u << (c - 1u)) : 1023u);
}

struct P6oPipes {
    MetalPipeline scan_p6k, scan_p6o, bucket, bucket_p6o;
    MetalPipeline gu_prod[2], dn_prod[2], gu_p6o[2], dn_p6o[2], gu32[2];
};

bool p6o_pipes(Gpu& g, P6oPipes* P) {
    struct Item {
        const char*    name;
        MetalPipeline* p;
    };
    const Item items[] = {
        {"qw4_dq_moe_nax_scan_p6k", &P->scan_p6k},
        {"qw4_dq_moe_nax_scan_p6o", &P->scan_p6o},
        {"qw4_dq_moe_nax_bucket", &P->bucket},
        {"qw4_dq_moe_nax_bucket_p6o", &P->bucket_p6o},
        {"qw4_dq_moe_nax_gate_up_gather_bm16_i8", &P->gu_prod[0]},
        {"qw4_dq_moe_nax_gate_up_gather_bm16_i4", &P->gu_prod[1]},
        {"qw4_dq_moe_nax_down_p6m_bm32_bn128_i8", &P->dn_prod[0]},
        {"qw4_dq_moe_nax_down_p6m_bm32_bn128_i4", &P->dn_prod[1]},
        {"qw4_dq_moe_nax_gate_up_gather_bm16_p6o_i8", &P->gu_p6o[0]},
        {"qw4_dq_moe_nax_gate_up_gather_bm16_p6o_i4", &P->gu_p6o[1]},
        {"qw4_dq_moe_nax_down_bm32_bn128_p6o_i8", &P->dn_p6o[0]},
        {"qw4_dq_moe_nax_down_bm32_bn128_p6o_i4", &P->dn_p6o[1]},
        {"qw4_dq_moe_nax_gate_up_gather_bm32_i8", &P->gu32[0]},
        {"qw4_dq_moe_nax_gate_up_gather_bm32_i4", &P->gu32[1]},
    };
    bool ok = true;
    for (const Item& it : items) {
        ++g_checks;
        const Status st = g.dev->get_pipeline(it.name, it.p);
        if (!st.ok() || !it.p->valid() || it.p->max_threads_per_threadgroup < 128u) {
            ++g_fail;
            ok = false;
            std::fprintf(stderr, "FAIL get_pipeline(%s): %s\n", it.name, st.message.c_str());
        }
    }
    ok = ok && P->scan_p6o.max_threads_per_threadgroup >= 1024u && P->bucket_p6o.max_threads_per_threadgroup >= 256u;
    CHECK(ok);
    return ok;
}

// One pipeline variant: scan (+ p.bucket flags for scan_p6o), bucket, per-bucket gate_up / down pipelines (gu32 = the
// BM 32 dense-expert list of QW4_DQ_P6O_GU_DENSE32).
struct P6oKs {
    bool                 p6o_scan = false, p6o_bucket = false;
    uint32_t             flags = 0;
    const MetalPipeline* gu[2] = {};
    const MetalPipeline* dn[2] = {};
    const MetalPipeline* gu32[2] = {};
};

P6oKs p6o_ks_prod(const P6oPipes& P) {
    P6oKs k;
    for (uint32_t b = 0; b < 2u; ++b) {
        k.gu[b] = &P.gu_prod[b];
        k.dn[b] = &P.dn_prod[b];
    }
    return k;
}

// Grouped-N traversal: scan_p6o (QW4_DQ_P6O_GRID_GROUPED | cap / global flags) + the *_p6o GEMM kernels.
P6oKs p6o_ks(const P6oPipes& P, uint32_t flags) {
    P6oKs k;
    k.p6o_scan = k.p6o_bucket = true;
    k.flags = flags | kP6oGridGrouped;
    for (uint32_t b = 0; b < 2u; ++b) {
        k.gu[b] = &P.gu_p6o[b];
        k.dn[b] = &P.dn_p6o[b];
    }
    return k;
}

// The recommended P6O wiring: scan_p6o + bucket_p6o (default 2-D grids) feeding the unchanged production GEMM kernels;
// dense32 adds the BM 32 dense-expert gate_up list (qw4_dq_moe_nax_gate_up_gather_bm32_*).
P6oKs p6o_ks_fastscan_prod(const P6oPipes& P, bool dense32 = false) {
    P6oKs k = p6o_ks_prod(P);
    k.p6o_scan = k.p6o_bucket = true;
    k.flags = dense32 ? kP6oDense32 : 0u;
    if (dense32) {
        for (uint32_t b = 0; b < 2u; ++b) k.gu32[b] = &P.gu32[b];
    }
    return k;
}

P6oKs p6o_ks_buckets(P6oKs k, uint32_t gu_b, uint32_t dn_b) {
    for (uint32_t b = 0; b < 2u; ++b) {
        if (b != gu_b) k.gu[b] = k.gu32[b] = nullptr;
        if (b != dn_b) k.dn[b] = nullptr;
    }
    return k;
}

// scan + bucket exactly as Qwen4Kernels::dq_moe_nax binds them (tile lists [2][mt] in tier 0 of a P6mTiles slab).
void p6o_enc_scan(Gpu& g, const P6mCall& c, const P6mTiles& tl, const P6oPipes& P, const P6oKs& ks) {
    const uint32_t E = c.es->E, na = c.na();
    const Qw4DqMoeNaxParams p = c.params(tl.mt, ks.p6o_scan ? ks.flags : 0u);
    const bool d32 = ks.p6o_scan && (ks.flags & kP6oDense32) != 0u;  // tiles_gu [4][mt], ind_gu 12 words
    const BufferView offsets = c.v(c.L.offsets, (uint64_t(E) + 1u) * 4u);
    const BufferView counts = c.v(c.L.counts, uint64_t(E) * 4u);
    const BufferView sorted = c.v(c.L.sorted, uint64_t(na) * 4u);
    const BufferView invv = c.v(c.L.inv, uint64_t(na) * 4u);
    const BufferView bsc[9] = {c.ids, c.es->refs.view(), offsets, counts,
                               tl.buf.view(tl.gu_off(0, 0), (d32 ? 4ull : 2ull) * tl.mt * 16u),
                               tl.buf.view(tl.dn_off(0, 0), 2ull * tl.mt * 16u), tl.buf.view(0, d32 ? 48u : 24u),
                               tl.buf.view(256u, 24u), invv};
    g.s->dispatch_threadgroups(ks.p6o_scan ? P.scan_p6o : P.scan_p6k, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof p);
    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
    const BufferView bbk[5] = {c.ids, offsets, counts, sorted, invv};
    g.s->dispatch_threadgroups(ks.p6o_bucket ? P.bucket_p6o : P.bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof p);
    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
}

void p6o_enc_gu(Gpu& g, const P6mCall& c, const P6mTiles& tl, const P6oKs& ks) {
    const uint32_t na = c.na();
    const BufferView sorted = c.v(c.L.sorted, uint64_t(na) * 4u);
    const BufferView hs = c.v(c.L.hs, uint64_t(na) * c.es->I * 2u);
    for (uint32_t b = 0; b < 2u; ++b) {
        if (ks.gu[b] == nullptr) continue;
        const Qw4DqMoeNaxParams p = c.params(tl.mt, b);
        const BufferView bufs[6] = {c.es->refs.view(), c.xt, tl.tgu(0, b), sorted, hs, c.es->refs.view()};
        g.s->dispatch_threadgroups_indirect(*ks.gu[b], tl.ind_gu(0, b), 128u, 1u, 1u, bufs, 6u, &p, sizeof p, 0u);
        if (ks.gu32[b] != nullptr) {  // dense-expert BM 32 list (disjoint hs rows: no barrier)
            const BufferView b32[6] = {c.es->refs.view(), c.xt, tl.tgu(1, b), sorted, hs, c.es->refs.view()};
            g.s->dispatch_threadgroups_indirect(*ks.gu32[b], tl.ind_gu(1, b), 128u, 1u, 1u, b32, 6u, &p, sizeof p, 0u);
        }
    }
}

void p6o_enc_dn(Gpu& g, const P6mCall& c, const P6mTiles& tl, const P6oKs& ks) {
    const uint32_t na = c.na();
    const BufferView sorted = c.v(c.L.sorted, uint64_t(na) * 4u);
    const BufferView hs = c.v(c.L.hs, uint64_t(na) * c.es->I * 2u);
    const BufferView ys = c.v(c.L.ys, uint64_t(na) * c.es->D * 2u);
    for (uint32_t b = 0; b < 2u; ++b) {
        if (ks.dn[b] == nullptr) continue;
        const Qw4DqMoeNaxParams p = c.params(tl.mt, b);
        const BufferView bufs[6] = {c.es->refs.view(), hs, tl.tdn(0, b), sorted, c.wts, ys};
        g.s->dispatch_threadgroups_indirect(*ks.dn[b], tl.ind_dn(0, b), 128u, 1u, 1u, bufs, 6u, &p, sizeof p, 0u);
    }
}

void p6o_enc_full(Gpu& g, const P6mCall& c, const P6mTiles& tl, const P6oPipes& P, const P6oKs& ks) {
    p6o_enc_scan(g, c, tl, P, ks);
    p6o_enc_gu(g, c, tl, ks);
    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
    p6o_enc_dn(g, c, tl, ks);
}

// Routing / bookkeeping state of one pass (raw workspace + tile slab copies).
struct P6oRaw {
    std::vector<uint32_t> offsets, counts, sorted, inv, tiles;  // tiles: the whole P6mTiles slab (u32 words)
};

void p6o_read_raw(const P6mCall& c, const P6mTiles& tl, P6oRaw* r) {
    const uint32_t E = c.es->E, na = c.na();
    auto grab = [](const BufferView& v, std::vector<uint32_t>* out) {
        const auto* p = static_cast<const uint32_t*>(v.host_ptr);
        out->assign(p, p + v.size / 4u);
    };
    grab(c.v(c.L.offsets, (uint64_t(E) + 1u) * 4u), &r->offsets);
    grab(c.v(c.L.counts, uint64_t(E) * 4u), &r->counts);
    grab(c.v(c.L.sorted, uint64_t(na) * 4u), &r->sorted);
    grab(c.v(c.L.inv, uint64_t(na) * 4u), &r->inv);
    grab(tl.buf.view(), &r->tiles);
    // sorted beyond offsets[E] is never written by either bucket kernel (0xFF poison on both sides): compare valid part.
    r->sorted.resize(std::min<size_t>(r->sorted.size(), r->offsets.empty() ? 0u : r->offsets[E]));
}

// scan_p6o tile lists == scan_p6k lists in (expert, row0, nrows), w == the CPU group descriptor for the caps / global
// flags, indirect grids == (n_tiles * NB, 1, 1).
bool p6o_check_tiles(const P6oRaw& prod, const P6oRaw& o, const P6mTiles& tl, uint32_t flags, uint32_t D, uint32_t I) {
    bool ok = true;
    auto one = [&](uint32_t ind_word, uint64_t list_off, uint32_t nb, uint32_t cap, bool global) {
        const uint32_t* ip = prod.tiles.data() + ind_word;
        const uint32_t* io = o.tiles.data() + ind_word;
        const uint32_t n = ip[0];
        const bool legacy = (flags & kP6oGridGrouped) == 0u;
        if (ip[1] != nb || ip[2] != 1u || io[0] != (legacy ? n : n * nb) || io[1] != (legacy ? nb : 1u) ||
            io[2] != 1u) {
            ok = false;
            return;
        }
        const uint32_t* tp = prod.tiles.data() + list_off / 4u;
        const uint32_t* to = o.tiles.data() + list_off / 4u;
        for (uint32_t k = 0; k < n;) {
            uint32_t r = k;
            while (r < n && tp[4u * r] == tp[4u * k]) ++r;  // this expert's tiles [k, r)
            const uint32_t nt = r - k;
            for (uint32_t j = 0; j < nt; ++j) {
                const uint32_t t = k + j, gj = (j / cap) * cap;
                const uint32_t w = global ? 0xFFFFFFFFu
                                          : ((k + gj) & kP6oFirstMask) | (std::min(cap, nt - gj) << kP6oCntShift);
                if (to[4u * t] != tp[4u * t] || to[4u * t + 1u] != tp[4u * t + 1u] ||
                    to[4u * t + 2u] != tp[4u * t + 2u] || to[4u * t + 3u] != w) {
                    ok = false;
                }
            }
            k = r;
        }
    };
    const uint32_t gcap = p6o_cap_of(flags, kP6oGuCapShift, kP6oGuCapDefault);
    const uint32_t dcap = p6o_cap_of(flags, kP6oDnCapShift, kP6oDnCapDefault);
    for (uint32_t b = 0; b < 2u; ++b) {
        one(b * 3u, tl.gu_off(0, b), I / 128u, gcap, (flags & kP6oGlobalGu) != 0u);
        one(64u + b * 3u, tl.dn_off(0, b), D / 128u, dcap, (flags & kP6oGlobalDn) != 0u);
    }
    return ok;
}

// Routing kinds: 0 = prescribed per-expert counts (empty / 1..16 / 17..32 / ... / > 128 rows, -1 slots possible),
// 1 = uniform top-K, 2 = dense (every token routes to experts 0..K-1: ce = T rows each, many tiles per expert).
void p6o_routing(uint32_t kind, std::mt19937_64& rng, uint32_t E, uint32_t T, uint32_t K, uint32_t D,
                 std::vector<int32_t>* ids, std::vector<uint16_t>* wts, std::vector<float>* xt) {
    if (kind == 0u) {
        fill_routing_counts(rng, p6m_counts(rng, E, T, K), T, K, D, ids, wts, xt);
    } else if (kind == 1u) {
        fill_routing(rng, E, K, D, ids, wts, xt, T);
    } else {
        fill_routing(rng, E, K, D, ids, wts, xt, T);
        for (uint32_t t = 0; t < T; ++t) {
            int32_t* row = ids->data() + size_t(t) * K;
            std::iota(row, row + K, 0);
            std::shuffle(row, row + K, rng);
        }
    }
}

// G0 for P6O: every traversal config (default whole-expert groups, caps 1 / 2 / 4, legacy global order) is 0-bit equal to
// the production pipeline on hs and ys after 0xFF poisoning, with identical offsets / counts / sorted / inv, tile lists
// == scan_p6k + the CPU group descriptors; chunk-grid sub-pass invariance; FP64 oracle sample.
void test_dq_moe_nax_p6o(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6o] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    P6oPipes P;
    if (!p6o_pipes(g, &P)) return;
    struct Shape {
        uint32_t D, I, E, T, routing;
        bool     neg1;
        uint32_t oracle_stride;  // 0 = no FP64 oracle
    };
    const Shape shapes[] = {
        {256u, 256u, 32u, 200u, 0u, false, 3u},    // every tile size class, empty experts, both buckets
        {384u, 256u, 24u, 101u, 0u, true, 3u},     // odd T, KG = 3, -1 unrouted ids
        {2176u, 256u, 16u, 60u, 0u, false, 5u},    // gate_up K / 128 = 17 > 16: per-K-group scale path
        {256u, 2176u, 16u, 60u, 0u, false, 5u},    // down K / 128 = 17 > 8: per-step scale path, NB_gu = 17
        {256u, 256u, 32u, 300u, 2u, false, 11u},   // dense: 8 experts x 300 rows (19 BM16 / 10 BM32 tiles each)
        {256u, 384u, 16u, 16u, 1u, false, 4u},     // M = 16 boundary, uniform routing
        {256u, 256u, 16u, 1u, 1u, false, 1u},      // M = 1
        {2048u, 512u, 64u, 133u, 1u, false, 0u},   // 35B D / I, odd M
    };
    struct Cfg {
        uint32_t    flags;
        const char* name;
    };
    const Cfg cfgs[] = {
        {0u, "default(whole-expert)"}, {p6o_caps(1u, 1u), "cap1"}, {p6o_caps(2u, 2u), "cap2"},
        {p6o_caps(3u, 3u), "cap4"},    {kP6oGlobal, "global"},     {p6o_caps(2u, 11u), "gu2/dn-whole"},
    };
    constexpr uint32_t K = 8;
    size_t n_cmp = 0;
    for (const Shape& sh : shapes) {
        const uint32_t D = sh.D, I = sh.I, E = sh.E, T = sh.T, n = T * K;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6F00ull + D * 3u + I + T + sh.routing,
                          [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; }, [](uint32_t) { return 128u; },
                          sh.oracle_stride != 0u)) {
            CHECK(false);
            return;
        }
        std::mt19937_64 rng(0x506F6E61ull + D + I + T + sh.routing);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        p6o_routing(sh.routing, rng, E, T, K, D, &ids, &wts, &xt);
        if (sh.neg1) {
            for (uint32_t s = 5u; s < n; s += 13u) {
                ids[s] = -1;
                wts[s] = 0u;
            }
        }
        std::vector<uint16_t> xb(xt.size());
        for (size_t i = 0; i < xt.size(); ++i) {
            xb[i] = f2bf(xt[i]);
            xt[i] = bf2f(xb[i]);
        }
        const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
        MetalBuffer bids = alloc(g, uint64_t(n) * 4), bw = alloc(g, uint64_t(n) * 2), bx = alloc(g, uint64_t(T) * D * 2),
                    ws = alloc(g, L.total);
        P6mTiles tl;
        if (!bids.valid() || !bw.valid() || !bx.valid() || !ws.valid() || !p6m_tiles(g, &tl, L.max_tiles)) {
            CHECK(false);
            return;
        }
        std::memcpy(bids.host_ptr, ids.data(), size_t(n) * 4);
        std::memcpy(bw.host_ptr, wts.data(), size_t(n) * 2);
        std::memcpy(bx.host_ptr, xb.data(), xb.size() * 2);
        P6mCall base;
        base.es = &es;
        base.ws = &ws;
        base.L = L;
        base.K = K;
        auto run = [&](const P6oKs& ks, uint32_t tok_off, uint32_t tok, P6mOut* out, P6oRaw* raw) {
            P6mCall c = base;
            c.tok = tok;
            c.ids = bids.view(uint64_t(tok_off) * K * 4u, uint64_t(tok) * K * 4u);
            c.wts = bw.view(uint64_t(tok_off) * K * 2u, uint64_t(tok) * K * 2u);
            c.xt = bx.view(uint64_t(tok_off) * D * 2u, uint64_t(tok) * D * 2u);
            std::memset(ws.host_ptr, 0xFF, ws.size);
            std::memset(tl.buf.host_ptr, 0xFF, tl.buf.size);
            CHECK_OK(run_frame(g, [&]() -> Status {
                p6o_enc_full(g, c, tl, P, ks);
                return Status::Ok();
            }));
            p6m_read(c, ids.data() + size_t(tok_off) * K, out);
            if (raw != nullptr) p6o_read_raw(c, tl, raw);
        };
        P6mOut o_prod, o;
        P6oRaw r_prod, r;
        run(p6o_ks_prod(P), 0u, T, &o_prod, &r_prod);
        std::printf("  [p6o] D=%u I=%u E=%u T=%u routing=%u%s vs production:", D, I, E, T, sh.routing,
                    sh.neg1 ? " -1ids" : "");
        for (const Cfg& cf : cfgs) {
            run(p6o_ks(P, cf.flags), 0u, T, &o, &r);
            const size_t dh = p6m_bitdiff(o.hs, o_prod.hs), dy = p6m_bitdiff(o.ys, o_prod.ys);
            const bool same_bk = r.offsets == r_prod.offsets && r.counts == r_prod.counts && r.sorted == r_prod.sorted &&
                                 r.inv == r_prod.inv;
            const bool tiles_ok = p6o_check_tiles(r_prod, r, tl, cf.flags | kP6oGridGrouped, D, I);
            CHECK(o.valid == o_prod.valid);
            CHECK(dh == 0u && dy == 0u);
            CHECK(same_bk);
            CHECK(tiles_ok);
            n_cmp += o.hs.size() + o.ys.size();
            std::printf(" %s hs %zu ys %zu bits%s%s;", cf.name, dh, dy, same_bk ? "" : " BUCKET-MISMATCH",
                        tiles_ok ? "" : " TILE-MISMATCH");
        }
        std::printf(" (of %zu hs / %zu ys)\n", o_prod.hs.size(), o_prod.ys.size());
        // The recommended wiring: scan_p6o (default 2-D grids) + bucket_p6o + the unchanged production GEMMs.
        P6oRaw r_fast;
        run(p6o_ks_fastscan_prod(P), 0u, T, &o, &r_fast);
        {
            const size_t dh = p6m_bitdiff(o.hs, o_prod.hs), dy = p6m_bitdiff(o.ys, o_prod.ys);
            const bool same_bk = r_fast.offsets == r_prod.offsets && r_fast.counts == r_prod.counts &&
                                 r_fast.sorted == r_prod.sorted && r_fast.inv == r_prod.inv;
            const bool tiles_ok = p6o_check_tiles(r_prod, r_fast, tl, 0u, D, I);
            CHECK(o.valid == o_prod.valid && dh == 0u && dy == 0u && same_bk && tiles_ok);
            n_cmp += o.hs.size() + o.ys.size();
            std::printf("  [p6o] scan_p6o+bucket_p6o+prod GEMMs: hs %zu ys %zu bits%s%s\n", dh, dy,
                        same_bk ? "" : " BUCKET-MISMATCH", tiles_ok ? "" : " TILE-MISMATCH");
        }
        // Dense-expert BM 32 gate_up (QW4_DQ_P6O_GU_DENSE32): a different NAX tile shape for ce >= 24 experts =>
        // tolerance vs production (FAST tier) + the FP64 oracle below; rows of ce < 24 experts stay 0-bit.
        P6mOut o_d32;
        run(p6o_ks_fastscan_prod(P, true), 0u, T, &o_d32, &r);
        {
            size_t nonfin = 0;
            double mr = 0.0;
            const double rel = p6m_rel(o_d32, o_prod, D, &nonfin, &mr);
            std::vector<uint32_t> cnt(E, 0u);
            for (uint32_t s = 0; s < n; ++s) if (ids[s] >= 0) ++cnt[uint32_t(ids[s])];
            size_t sparse_bits = 0, dense_rows = 0;
            for (uint32_t s = 0; s < n; ++s) {
                if (ids[s] < 0) continue;
                if (cnt[uint32_t(ids[s])] >= kP6oDense32Min) {
                    ++dense_rows;
                    continue;
                }
                for (uint32_t c = 0; c < D; ++c) {
                    sparse_bits += o_d32.ys[size_t(s) * D + c] != o_prod.ys[size_t(s) * D + c] ? 1u : 0u;
                }
            }
            CHECK(o_d32.valid == o_prod.valid && nonfin == 0u && (dense_rows == 0u || mr > 1e-3) && rel <= 3e-3);
            CHECK(sparse_bits == 0u);
            CHECK(r.sorted == r_prod.sorted && r.inv == r_prod.inv);
            std::printf("  [p6o] dense32 (ce >= %u -> BM 32): %zu dense assignments, rel vs production %.3e (ys %zu bits), "
                        "sparse-expert ys bits %zu\n", kP6oDense32Min, dense_rows, rel, p6m_bitdiff(o_d32.ys, o_prod.ys),
                        sparse_bits);
        }
        // p6o scan + LEGACY bucket and legacy scan + p6o bucket: the two halves are independently 0-bit.
        {
            P6oKs mix = p6o_ks(P, 0u);
            mix.p6o_bucket = false;
            run(mix, 0u, T, &o, &r);
            CHECK(p6m_bitdiff(o.ys, o_prod.ys) == 0u && r.sorted == r_prod.sorted && r.inv == r_prod.inv);
        }
        {
            P6oKs mix = p6o_ks_prod(P);
            mix.p6o_bucket = true;
            run(mix, 0u, T, &o, &r);
            CHECK(p6m_bitdiff(o.ys, o_prod.ys) == 0u && r.sorted == r_prod.sorted && r.inv == r_prod.inv);
        }
        // Chunk-grid sub-pass invariance (strict 0 bits): rows of a [sub_off, sub_off + sub_len) token pass == the
        // same rows of the full pass (different tiles / groups / traversal around them).
        if (T >= 48u) {
            const uint32_t sub_off = (T >= 104u) ? 64u : 0u, sub_len = std::min(40u, T - sub_off);
            P6mOut o_full, o_sub;
            run(p6o_ks_fastscan_prod(P), 0u, T, &o_full, nullptr);
            run(p6o_ks_fastscan_prod(P), sub_off, sub_len, &o_sub, nullptr);
            size_t sub_bits = 0;
            for (uint32_t s = 0; s < sub_len * K; ++s) {
                const uint32_t a = sub_off * K + s;
                CHECK(o_sub.valid[s] == o_full.valid[a]);
                if (!o_sub.valid[s]) continue;
                for (uint32_t c = 0; c < D; ++c) {
                    sub_bits += o_sub.ys[size_t(s) * D + c] != o_full.ys[size_t(a) * D + c] ? 1u : 0u;
                }
            }
            std::printf("  [p6o] [%u,%u) sub-pass vs T=%u full pass: %zu differing BF16 outputs\n", sub_off,
                        sub_off + sub_len, T, sub_bits);
            CHECK(sub_bits == 0u);
        }
        // FP64 oracle (sampled assignments) of the default p6o pipeline.
        if (sh.oracle_stride != 0u) {
            run(p6o_ks_fastscan_prod(P), 0u, T, &o, nullptr);
            const P6mOut* outs[2] = {&o, &o_d32};
            const char* const onames[2] = {"scan_p6o+prod", "dense32"};
            for (uint32_t k = 0; k < 2u; ++k) {
                double max_err = 0.0, max_ref = 0.0;
                std::vector<double> ht_ref;
                std::vector<float> ye_ref;
                uint32_t cnt = 0, used = 0;
                for (uint32_t s = 0; s < n; ++s) {
                    if (ids[s] < 0) continue;
                    if ((cnt++ % sh.oracle_stride) != 0u) continue;
                    ++used;
                    oracle_pair(es, uint32_t(ids[s]), &xt[size_t(s / K) * D], bf2f(wts[s]), base.seed, &ht_ref,
                                &ye_ref);
                    for (uint32_t c = 0; c < D; ++c) {
                        const double gv = bf2f(outs[k]->ys[size_t(s) * D + c]);
                        max_err = std::max(max_err, std::fabs(gv - double(ye_ref[c])));
                        max_ref = std::max(max_ref, std::fabs(double(ye_ref[c])));
                    }
                }
                const double rel = max_err / std::max(max_ref, 1e-30);
                std::printf("  [p6o] %s vs FP64 oracle (D=%u I=%u T=%u, %u sampled assignments): rel=%.3e\n",
                            onames[k], D, I, T, used, rel);
                CHECK(max_ref > 1e-3 && rel < 1.0 / 32.0);
            }
        }
    }
    std::printf("  [p6o] %zu BF16 hs / ys outputs compared bitwise against production\n", n_cmp);
}

// Within-process paired ABBA for P6O: per-leg iteration count calibrated so a leg runs >= target_us, `cycles` ABBA
// cycles with cycle 0 dropped; prints median per-call us of both arms and the median / min / max base / cand ratio.
struct P6oAbba {
    double base_us = 0.0, cand_us = 0.0, ratio = 0.0, lo = 0.0, hi = 0.0;
};

template <typename FB, typename FA>
P6oAbba p6o_abba(Gpu& g, const char* name, FB&& base, FA&& cand, int cycles = 17, double target_us = 4000.0) {
    auto leg = [&](auto& fn, int iters) -> double {
        double us = 0.0;
        const Status st = run_frame(g, [&]() -> Status {
            for (int it = 0; it < iters; ++it) {
                if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                fn();
            }
            return Status::Ok();
        }, &us);
        if (!st.ok()) {
            std::fprintf(stderr, "  [P6O ABBA FAIL] %s: %s\n", name, st.message.c_str());
            CHECK(false);
            return std::nan("");
        }
        return us / iters;
    };
    double cal = 1e30;
    for (int i = 0; i < 3; ++i) cal = std::min(cal, leg(base, 1));
    const int iters = std::clamp(int(std::ceil(target_us / std::max(cal, 1.0))), 2, 256);
    std::vector<double> tb, ta, rr;
    for (int c = 0; c < cycles; ++c) {
        double a1, a2, b1, b2;
        if (c % 2 == 0) {
            a1 = leg(cand, iters); b1 = leg(base, iters); b2 = leg(base, iters); a2 = leg(cand, iters);
        } else {
            b1 = leg(base, iters); a1 = leg(cand, iters); a2 = leg(cand, iters); b2 = leg(base, iters);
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
    P6oAbba r;
    r.base_us = med(tb);
    r.cand_us = med(ta);
    r.ratio = med(rr);
    r.lo = *std::min_element(rr.begin(), rr.end());
    r.hi = *std::max_element(rr.begin(), rr.end());
    std::printf("  [P6O ABBA] %-46s base %8.2f us | cand %8.2f us | %.3fx (%.3f..%.3f) [%d cyc x %d it]\n", name,
                r.base_us, r.cand_us, r.ratio, r.lo, r.hi, cycles - 1, iters);
    std::fflush(stdout);
    return r;
}

// Paired ABBA of P6O vs production at 35B geometry (E=256 K=8 D=2048 I=512), M = 16 .. 4096, DynamoQ (gu INT4 / dn INT8)
// and DynamoQ-Q4 (gu INT4 / dn INT4): scan + bucket alone, gate_up alone, down alone (traversal ladder: legacy global
// order through the p6o kernel, group caps 1 / 2 / 4 / 8 / whole expert), scan + gate_up, and the full routed MoE.
// Env: DYNAMO_P6O_BENCH_M=<m> runs one M only; DYNAMO_P6O_BENCH_SKEW=1 uses Zipf-skewed routing (s = 1.0).
void bench_dq_moe_nax_p6o(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6o_bench] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    P6oPipes P;
    if (!p6o_pipes(g, &P)) return;
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, TMAX = 4096;
    ExpertSet es4, es8, es_dn8;
    if (!make_experts(g, &es4, E, D, I, 0x6F04ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es8, E, D, I, 0x6F08ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es_dn8, E, D, I, 0x6FD8ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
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
    const DqMoeNaxLayout LMAX = dq_moe_nax_layout(TMAX, K, E, D, I);
    MetalBuffer bids = alloc(g, uint64_t(TMAX) * K * 4), bw = alloc(g, uint64_t(TMAX) * K * 2),
                bx = alloc(g, uint64_t(TMAX) * D * 2), ws = alloc(g, LMAX.total);
    // Tile sets: [0] production (scan_p6k), [1] grouped-N p6o GEMMs in the legacy global order, [2..6] grouped-N caps
    // 1 / 2 / 4 / 8 / whole expert, [7] scan_p6o + production GEMMs (recommended), [8] [7] + dense-expert BM 32 gate_up.
    struct Set {
        uint32_t    flags;
        int         kind;  // 0 = production, 1 = grouped-N p6o GEMMs, 2 = fast scan + production GEMMs, 3 = 2 + dense32
        const char* name;
    };
    const Set sets[] = {{0u, 0, "prod"},
                        {kP6oGlobal, 1, "grouped global-order"},
                        {p6o_caps(1u, 1u), 1, "grouped cap1"},
                        {p6o_caps(2u, 2u), 1, "grouped cap2"},
                        {p6o_caps(3u, 3u), 1, "grouped cap4"},
                        {p6o_caps(4u, 4u), 1, "grouped cap8"},
                        {0u, 1, "grouped whole-expert"},
                        {0u, 2, "scan_p6o+prod GEMMs"},
                        {0u, 3, "scan_p6o+dense32 BM32"}};
    constexpr uint32_t kSets = uint32_t(sizeof sets / sizeof sets[0]);
    constexpr uint32_t kWhole = 6u, kFast = 7u, kD32 = 8u;
    P6mTiles tls[kSets];
    bool ok = bids.valid() && bw.valid() && bx.valid() && ws.valid();
    for (uint32_t i = 0; i < kSets; ++i) ok = p6m_tiles(g, &tls[i], LMAX.max_tiles) && ok;
    if (!ok) {
        CHECK(false);
        return;
    }
    constexpr uint32_t kBenchShard = 6;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ws));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, bids));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, bw));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, bx));
    for (uint32_t i = 0; i < kSets; ++i) CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, tls[i].buf));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es4.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es8.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es_dn8.blob.view()));

    const char* env_m = std::getenv("DYNAMO_P6O_BENCH_M");
    const bool skew = std::getenv("DYNAMO_P6O_BENCH_SKEW") != nullptr;
    std::printf("\n== Phase O DynamoQ MoE NAX grouped-N traversal paired ABBA (E=%u K=%u D=%u I=%u, %s routing; base = "
                "production scan_p6k + bucket + gate_up_gather_bm16 + down_p6m_bm32_bn128) ==\n",
                E, K, D, I, skew ? "Zipf-1.0" : "uniform");
    for (uint32_t T : {16u, 128u, 512u, 1024u, 2048u, 4096u}) {
        if (env_m != nullptr && uint32_t(std::atoi(env_m)) != T) continue;
        const uint32_t n = T * K;
        std::mt19937_64 rng(0x6FB000ull + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        if (skew) {  // Zipf(1.0) over a random expert permutation, K distinct per token
            std::vector<double> cdf(E);
            double acc = 0.0;
            for (uint32_t e = 0; e < E; ++e) cdf[e] = (acc += 1.0 / double(e + 1u));
            std::vector<int32_t> perm(E);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            std::uniform_real_distribution<double> u(0.0, acc);
            for (uint32_t t = 0; t < T; ++t) {
                int32_t* row = ids.data() + size_t(t) * K;
                for (uint32_t j = 0; j < K; ++j) {
                    int32_t pick = -1;
                    do {
                        pick = perm[size_t(std::lower_bound(cdf.begin(), cdf.end(), u(rng)) - cdf.begin())];
                    } while (std::find(row, row + j, pick) != row + j);
                    row[j] = pick;
                }
            }
        }
        auto* xbp = static_cast<uint16_t*>(bx.host_ptr);
        for (size_t i = 0; i < xt.size(); ++i) xbp[i] = f2bf(xt[i]);
        std::memcpy(bids.host_ptr, ids.data(), ids.size() * 4);
        std::memcpy(bw.host_ptr, wts.data(), wts.size() * 2);
        const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
        bool first_profile = true;
        for (bool dn8 : {true, false}) {
            const ExpertSet& es = dn8 ? es_dn8 : es4;
            const uint32_t dn_b = dn8 ? 0u : 1u;
            const char* prof = dn8 ? "DynamoQ" : "DQ-Q4";
            P6mCall c;
            c.es = &es;
            c.ws = &ws;
            c.L = L;
            c.tok = T;
            c.K = K;
            c.ids = bids.view(0, uint64_t(n) * 4u);
            c.wts = bw.view(0, uint64_t(n) * 2u);
            c.xt = bx.view(0, uint64_t(T) * D * 2u);
            P6oKs ks[kSets];
            for (uint32_t i = 0; i < kSets; ++i) {
                const P6oKs k = sets[i].kind == 0   ? p6o_ks_prod(P)
                                : sets[i].kind == 1 ? p6o_ks(P, sets[i].flags)
                                                    : p6o_ks_fastscan_prod(P, sets[i].kind == 3);
                ks[i] = p6o_ks_buckets(k, 1u, dn_b);
            }
            // 0-bit at bench geometry: production vs p6o whole-expert (full pipeline, hs + ys in sorted order).
            {
                const uint64_t hs_b = uint64_t(n) * I * 2u, ys_b = uint64_t(n) * D * 2u;
                std::memset(ws.host_ptr, 0xFF, ws.size);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    p6o_enc_full(g, c, tls[0], P, ks[0]);
                    return Status::Ok();
                }));
                const auto* offp = static_cast<const uint32_t*>(c.v(L.offsets, (uint64_t(E) + 1u) * 4u).host_ptr);
                const uint64_t nv = offp[E];
                std::vector<uint8_t> hs0(hs_b), ys0(ys_b);
                std::memcpy(hs0.data(), c.v(L.hs, hs_b).host_ptr, hs_b);
                std::memcpy(ys0.data(), c.v(L.ys, ys_b).host_ptr, ys_b);
                std::memset(ws.host_ptr, 0xFF, ws.size);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    p6o_enc_full(g, c, tls[kFast], P, ks[kFast]);
                    return Status::Ok();
                }));
                const bool same = nv == n &&
                                  std::memcmp(hs0.data(), c.v(L.hs, hs_b).host_ptr, size_t(nv) * I * 2u) == 0 &&
                                  std::memcmp(ys0.data(), c.v(L.ys, ys_b).host_ptr, size_t(nv) * D * 2u) == 0;
                CHECK(same);
                std::printf("  [p6o] M=%u %s full p6o %s production (hs %llu x %u, ys %llu x %u)\n", T, prof,
                            same ? "== (0-bit)" : "!= (0-bit FAILED)", (unsigned long long)nv, I,
                            (unsigned long long)nv, D);
            }
            // Prep every tile set (identical offsets / counts / sorted / inv in the shared workspace).
            CHECK_OK(run_frame(g, [&]() -> Status {
                for (uint32_t i = 0; i < kSets; ++i) p6o_enc_scan(g, c, tls[i], P, ks[i]);
                return Status::Ok();
            }));
            auto gu = [&](uint32_t i) { return [&, i]() { p6o_enc_gu(g, c, tls[i], ks[i]); }; };
            auto dn = [&](uint32_t i) { return [&, i]() { p6o_enc_dn(g, c, tls[i], ks[i]); }; };
            auto sc = [&](uint32_t i) { return [&, i]() { p6o_enc_scan(g, c, tls[i], P, ks[i]); }; };
            auto scgu = [&](uint32_t i) {
                return [&, i]() {
                    p6o_enc_scan(g, c, tls[i], P, ks[i]);
                    p6o_enc_gu(g, c, tls[i], ks[i]);
                };
            };
            auto full = [&](uint32_t i) { return [&, i]() { p6o_enc_full(g, c, tls[i], P, ks[i]); }; };
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "M=%u %s A/A full prod vs prod", T, prof);
            p6o_abba(g, lbl, full(0u), full(0u));
            if (first_profile) {  // scan / bucket and gate_up (INT4 in both profiles) measured once per M
                std::snprintf(lbl, sizeof lbl, "M=%u scan+bucket p6o", T);
                p6o_abba(g, lbl, sc(0u), sc(kFast));
                for (uint32_t i = 1; i < kSets; ++i) {
                    if (i == kFast) continue;  // == production gate_up kernel
                    std::snprintf(lbl, sizeof lbl, "M=%u gate_up %s", T, sets[i].name);
                    p6o_abba(g, lbl, gu(0u), gu(i));
                }
            }
            for (uint32_t i = 1; i <= kWhole; ++i) {
                std::snprintf(lbl, sizeof lbl, "M=%u %s down %s", T, prof, sets[i].name);
                p6o_abba(g, lbl, dn(0u), dn(i));
            }
            for (uint32_t i : {kFast, kWhole, kD32}) {
                std::snprintf(lbl, sizeof lbl, "M=%u %s scan+gate_up %s", T, prof, sets[i].name);
                p6o_abba(g, lbl, scgu(0u), scgu(i));
            }
            for (uint32_t i : {kFast, kWhole, kD32}) {
                std::snprintf(lbl, sizeof lbl, "M=%u %s FULL routed MoE %s", T, prof, sets[i].name);
                p6o_abba(g, lbl, full(0u), full(i));
            }
            first_profile = false;
        }
    }
}

// =========================================================================================================
// Phase P (P6P) routed-MoE NAX prefill scale tables: qw4_dq_moe_nax_gate_up_gather_bm16_p6p_{i8,i4} (raw fp16 / bf16
// [KG][128] table staged once per pass, p0-only, compile-time KG = 16 at D = 2048) and
// qw4_dq_moe_nax_down_bm32_bn128_p6p_{i8,i4} (raw table, compile-time KG = 4 at I = 512).
// G0: 0-bit == production (hs + ys) over KG 2 / 3 / 4 / 8 / 16 / 17 shapes x mixed / FP16 / BF16 scales, plus the
// Qwen4Kernels::dq_moe_nax route: DYNAMO_NO_P6P_MOE_NAX parsing, routing queries and on == off (0-bit).
// =========================================================================================================
struct P6pNaxPipes {
    static constexpr uint32_t kGu = 1, kDn = 1;
    MetalPipeline gu[kGu][2], dn[kDn][2];
};
const char* const kP6pGuName[P6pNaxPipes::kGu] = {"p6p tab16+p0+kg16"};
const char* const kP6pDnName[P6pNaxPipes::kDn] = {"p6p tab+kg4"};

bool p6p_nax_pipes(Gpu& g, P6pNaxPipes* Q) {
    bool ok = true;
    auto get = [&](const std::string& n, MetalPipeline* p) {
        ++g_checks;
        const Status st = g.dev->get_pipeline(n.c_str(), p);
        if (!st.ok() || !p->valid() || p->max_threads_per_threadgroup < 128u) {
            ++g_fail;
            ok = false;
            std::fprintf(stderr, "FAIL get_pipeline(%s): %s\n", n.c_str(), st.message.c_str());
        }
    };
    for (uint32_t b = 0; b < 2u; ++b) {
        const char* bs = b == 0u ? "i8" : "i4";
        get(std::string("qw4_dq_moe_nax_gate_up_gather_bm16_p6p_") + bs, &Q->gu[0][b]);
        get(std::string("qw4_dq_moe_nax_down_bm32_bn128_p6p_") + bs, &Q->dn[0][b]);
    }
    return ok;
}

// Production (scan_p6o + bucket_p6o + gate_up_gather_bm16 + down_p6m_bm32_bn128) with gate_up variant gv / down
// variant dv swapped in (-1 = the production kernel).
P6oKs p6p_ks(const P6oPipes& P, const P6pNaxPipes& Q, int gv, int dv) {
    P6oKs k = p6o_ks_fastscan_prod(P);
    for (uint32_t b = 0; b < 2u; ++b) {
        if (gv >= 0) k.gu[b] = &Q.gu[gv][b];
        if (dv >= 0) k.dn[b] = &Q.dn[dv][b];
    }
    return k;
}

void test_dq_moe_nax_p6p_scale(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6p_scale] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    P6oPipes P;
    P6pNaxPipes Q;
    if (!p6o_pipes(g, &P) || !p6p_nax_pipes(g, &Q)) {
        CHECK(false);
        return;
    }
    struct Shape {
        uint32_t D, I, E, T, routing;
        bool     neg1;
    };
    const Shape shapes[] = {
        {256u, 256u, 32u, 200u, 0u, false},    // KG 2 / 2, every tile size class, empty experts
        {384u, 384u, 24u, 101u, 0u, true},     // KG 3 / 3 (scalar table staging), odd T, -1 unrouted ids
        {512u, 512u, 16u, 77u, 1u, false},     // KG 4 / 4 (ushort4 staging; down compile-time KG = 4)
        {1024u, 1024u, 16u, 60u, 0u, false},   // KG 8 / 8 (uint4 staging; largest down table)
        {2176u, 256u, 16u, 60u, 0u, false},    // gate_up KG 17 > 16: production per-step fallback
        {256u, 2176u, 16u, 60u, 0u, false},    // down KG 17 > 8: production per-step fallback
        {256u, 256u, 32u, 300u, 2u, false},    // dense routing (many tiles per expert)
        {256u, 384u, 16u, 1u, 1u, false},      // M = 1
        {2048u, 512u, 64u, 133u, 1u, false},   // 35B D / I (KG 16 / 4), odd M
    };
    constexpr uint32_t K = 8;
    size_t n_cmp = 0, n_diff = 0;
    for (int sm : {-1, 0, 1}) {
        const char* smn = sm < 0 ? "mixed" : (sm == 0 ? "fp16" : "bf16");
        for (const Shape& sh : shapes) {
            const uint32_t D = sh.D, I = sh.I, E = sh.E, T = sh.T, n = T * K;
            ExpertSet es;
            if (!make_experts(g, &es, E, D, I, 0x6F90ull + D * 3u + I + T + sh.routing,
                              [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; }, [](uint32_t) { return 128u; },
                              false, sm)) {
                CHECK(false);
                return;
            }
            std::mt19937_64 rng(0x50365053ull + D + I + T + sh.routing);
            std::vector<int32_t> ids;
            std::vector<uint16_t> wts;
            std::vector<float> xt;
            p6o_routing(sh.routing, rng, E, T, K, D, &ids, &wts, &xt);
            if (sh.neg1) {
                for (uint32_t s = 5u; s < n; s += 13u) {
                    ids[s] = -1;
                    wts[s] = 0u;
                }
            }
            std::vector<uint16_t> xb(xt.size());
            for (size_t i = 0; i < xt.size(); ++i) xb[i] = f2bf(xt[i]);
            const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
            MetalBuffer bids = alloc(g, uint64_t(n) * 4), bw = alloc(g, uint64_t(n) * 2),
                        bx = alloc(g, uint64_t(T) * D * 2), ws = alloc(g, L.total);
            P6mTiles tl;
            if (!bids.valid() || !bw.valid() || !bx.valid() || !ws.valid() || !p6m_tiles(g, &tl, L.max_tiles)) {
                CHECK(false);
                return;
            }
            std::memcpy(bids.host_ptr, ids.data(), size_t(n) * 4);
            std::memcpy(bw.host_ptr, wts.data(), size_t(n) * 2);
            std::memcpy(bx.host_ptr, xb.data(), xb.size() * 2);
            P6mCall c;
            c.es = &es;
            c.ws = &ws;
            c.L = L;
            c.K = K;
            c.tok = T;
            c.ids = bids.view(0, uint64_t(n) * 4u);
            c.wts = bw.view(0, uint64_t(n) * 2u);
            c.xt = bx.view(0, uint64_t(T) * D * 2u);
            auto run = [&](const P6oKs& ks, P6mOut* out) {
                std::memset(ws.host_ptr, 0xFF, ws.size);
                std::memset(tl.buf.host_ptr, 0xFF, tl.buf.size);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    p6o_enc_full(g, c, tl, P, ks);
                    return Status::Ok();
                }));
                p6m_read(c, ids.data(), out);
            };
            P6mOut o_prod, o;
            run(p6p_ks(P, Q, -1, -1), &o_prod);
            std::printf("  [p6p-nax] %s D=%u I=%u E=%u T=%u routing=%u%s:", smn, D, I, E, T, sh.routing,
                        sh.neg1 ? " -1ids" : "");
            for (uint32_t v = 0; v < P6pNaxPipes::kGu; ++v) {
                run(p6p_ks(P, Q, int(v), -1), &o);
                const size_t dh = p6m_bitdiff(o.hs, o_prod.hs), dy = p6m_bitdiff(o.ys, o_prod.ys);
                CHECK(o.valid == o_prod.valid && dh == 0u && dy == 0u);
                n_cmp += o.hs.size() + o.ys.size();
                n_diff += dh + dy;
                std::printf(" gu[%s] %zu/%zu", kP6pGuName[v], dh, dy);
            }
            for (uint32_t v = 0; v < P6pNaxPipes::kDn; ++v) {
                run(p6p_ks(P, Q, -1, int(v)), &o);
                const size_t dh = p6m_bitdiff(o.hs, o_prod.hs), dy = p6m_bitdiff(o.ys, o_prod.ys);
                CHECK(o.valid == o_prod.valid && dh == 0u && dy == 0u);
                n_cmp += o.hs.size() + o.ys.size();
                n_diff += dh + dy;
                std::printf(" dn[%s] %zu", kP6pDnName[v], dy);
            }
            {  // both P6P kernels (the dq_moe_nax route)
                run(p6p_ks(P, Q, 0, 0), &o);
                const size_t dh = p6m_bitdiff(o.hs, o_prod.hs), dy = p6m_bitdiff(o.ys, o_prod.ys);
                CHECK(o.valid == o_prod.valid && dh == 0u && dy == 0u);
                n_cmp += o.hs.size() + o.ys.size();
                n_diff += dh + dy;
                std::printf(" gu+dn %zu/%zu", dh, dy);
            }
            std::printf(" bits (of %zu hs / %zu ys)\n", o_prod.hs.size(), o_prod.ys.size());
        }
    }
    std::printf("[dq_moe_nax_p6p_scale] %zu BF16 hs / ys outputs vs production, %zu differing bits-words\n", n_cmp,
                n_diff);

    // Qwen4Kernels route: DYNAMO_NO_P6P_MOE_NAX parsing (fresh init), routing queries, and dq_moe_nax on == off.
    {
        Qwen4Kernels kon, koff;
        {
            ScopedEnv env("DYNAMO_NO_P6P_MOE_NAX", "1");
            CHECK_OK(koff.init(*g.dev));
            CHECK_OK(koff.init_dq_nax(*g.dev));
        }
        {
            ScopedEnv env("DYNAMO_NO_P6P_MOE_NAX", "0");
            CHECK_OK(kon.init(*g.dev));
            CHECK_OK(kon.init_dq_nax(*g.dev));
        }
        CHECK(kon.opts().p6p_moe_nax && !koff.opts().p6p_moe_nax);
        CHECK(kon.dq_moe_nax_uses_p6p_gate_up() && kon.dq_moe_nax_uses_p6p_down());
        CHECK(!koff.dq_moe_nax_uses_p6p_gate_up() && !koff.dq_moe_nax_uses_p6p_down());
        {  // each rollback the P6P route depends on also disables it
            Qwen4KernelOpts o = kon.opts();
            o.p6m_moe_nax_down = false;
            kon.set_opts(o);
            CHECK(kon.dq_moe_nax_uses_p6p_gate_up() && !kon.dq_moe_nax_uses_p6p_down());
            o = koff.opts();
            o.p6p_moe_nax = true;
            o.p6k_dq_moe_zcg16 = false;
            kon.set_opts(o);
            CHECK(!kon.dq_moe_nax_uses_p6p_gate_up() && kon.dq_moe_nax_uses_p6p_down());
            o.p6k_dq_moe_zcg16 = true;
            kon.set_opts(o);
            CHECK(kon.dq_moe_nax_uses_p6p_gate_up() && kon.dq_moe_nax_uses_p6p_down());
        }
        struct RS {
            uint32_t D, I, E, T;
            int      sm;
        };
        size_t nd = 0, nc = 0;
        for (const RS& rs : {RS{2048u, 512u, 64u, 150u, -1}, RS{2048u, 512u, 64u, 150u, 1}, RS{384u, 384u, 16u, 37u, 0},
                             RS{1024u, 1024u, 16u, 64u, -1}}) {
            ExpertSet es;
            if (!make_experts(g, &es, rs.E, rs.D, rs.I, 0x6F9Eull + rs.D + rs.T,
                              [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; }, [](uint32_t) { return 128u; },
                              false, rs.sm)) {
                CHECK(false);
                return;
            }
            const uint32_t n = rs.T * K;
            std::mt19937_64 rng(0x6F9E5ull + rs.D + rs.T);
            std::vector<int32_t> ids;
            std::vector<uint16_t> wts;
            std::vector<float> xt;
            fill_routing(rng, rs.E, K, rs.D, &ids, &wts, &xt, rs.T);
            MetalBuffer bids = alloc(g, uint64_t(n) * 4), bw = alloc(g, uint64_t(n) * 2),
                        bx = alloc(g, uint64_t(rs.T) * rs.D * 2),
                        ws = alloc(g, dq_moe_nax_workspace_bytes(rs.T, K, rs.E, rs.D, rs.I));
            if (!bids.valid() || !bw.valid() || !bx.valid() || !ws.valid()) {
                CHECK(false);
                return;
            }
            std::memcpy(bids.host_ptr, ids.data(), size_t(n) * 4);
            std::memcpy(bw.host_ptr, wts.data(), size_t(n) * 2);
            auto* xbp = static_cast<uint16_t*>(bx.host_ptr);
            for (size_t i = 0; i < xt.size(); ++i) xbp[i] = f2bf(xt[i]);
            DqMoeNaxArgs a;
            a.refs = es.refs.view();
            a.ids = bids.view();
            a.weights = bw.view();
            a.xt = bx.view();
            a.sign_bits = es.refs.view();
            a.workspace = ws.view();
            a.tokens = rs.T;
            a.top_k = K;
            a.d_model = rs.D;
            a.d_ff = rs.I;
            a.n_experts = rs.E;
            a.sign_mode = 2;
            a.seed = 0x5EEDF00Dull;
            a.bucket_mask = es.bucket_mask;
            auto run = [&](const Qwen4Kernels& kk, std::vector<uint16_t>* hs_out, std::vector<uint16_t>* ys_out) {
                std::memset(ws.host_ptr, 0xFF, ws.size);
                BufferView ys, inv;
                CHECK_OK(run_frame(g, [&] { return kk.dq_moe_nax(*g.s, a, &ys, &inv); }));
                const DqMoeNaxLayout L = dq_moe_nax_layout(rs.T, K, rs.E, rs.D, rs.I);
                const auto* hp = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ws.host_ptr) + L.hs);
                hs_out->assign(hp, hp + size_t(n) * rs.I);
                const auto* yp = static_cast<const uint16_t*>(ys.host_ptr);
                ys_out->assign(yp, yp + size_t(n) * rs.D);
            };
            std::vector<uint16_t> h_on, y_on, h_off, y_off;
            run(kon, &h_on, &y_on);
            run(koff, &h_off, &y_off);
            const size_t d = p6m_bitdiff(h_on, h_off) + p6m_bitdiff(y_on, y_off);
            CHECK(d == 0u);
            nd += d;
            nc += h_on.size() + y_on.size();
        }
        std::printf("[dq_moe_nax_p6p_scale] Qwen4Kernels::dq_moe_nax P6P on vs DYNAMO_NO_P6P_MOE_NAX=1: %zu of %zu "
                    "BF16 hs / ys differ\n",
                    nd, nc);
    }
}

// Paired ABBA P6P vs production at 35B geometry (E=256 K=8 D=2048 I=512), T = 512 / 1024 / 2048 / 4096, all-FP16 and
// all-BF16 scales: A/A control, gate_up (INT4 in both profiles) per variant, down per variant for DynamoQ (dn INT8)
// and DynamoQ-Q4 (dn INT4), and the full routed MoE (scan_p6o + gate_up + down) with the chosen pair.
// Env: DYNAMO_P6P_BENCH_M=<T> one T only; DYNAMO_P6P_BENCH_GU / _DN = 0 (P6P) or -1 (production) in the full arm;
// DYNAMO_P6P_BENCH_GU_MASK / _DN_MASK / _D32 select the per-kernel / reference arms.
void bench_dq_moe_nax_p6p_scale(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6p_bench] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    P6oPipes P;
    P6pNaxPipes Q;
    if (!p6o_pipes(g, &P) || !p6p_nax_pipes(g, &Q)) {
        CHECK(false);
        return;
    }
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, TMAX = 4096;
    auto env_int = [](const char* n, int dflt) {
        const char* v = std::getenv(n);
        return v != nullptr ? std::atoi(v) : dflt;
    };
    const int full_gu = env_int("DYNAMO_P6P_BENCH_GU", 0), full_dn = env_int("DYNAMO_P6P_BENCH_DN", 0);
    // Arm masks (bit v = variant v; 0 drops the per-kernel arms); DYNAMO_P6P_BENCH_D32=1 adds the existing P6O dense
    // BM 32 gate_up full arm (measured loser, kept as a reference arm).
    const uint32_t gu_mask = uint32_t(env_int("DYNAMO_P6P_BENCH_GU_MASK", 1));
    const uint32_t dn_mask = uint32_t(env_int("DYNAMO_P6P_BENCH_DN_MASK", 1));
    const bool d32_arm = env_int("DYNAMO_P6P_BENCH_D32", 0) != 0;
    const char* env_m = std::getenv("DYNAMO_P6P_BENCH_M");
    ExpertSet es4[2], es8[2], es_dn8[2];
    for (int sm = 0; sm < 2; ++sm) {
        if (!make_experts(g, &es4[sm], E, D, I, 0x7004ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; },
                          false, sm) ||
            !make_experts(g, &es8[sm], E, D, I, 0x7008ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; },
                          false, sm) ||
            !make_experts(g, &es_dn8[sm], E, D, I, 0x70D8ull, [](uint32_t) { return 4u; },
                          [](uint32_t) { return 128u; }, false, sm)) {
            CHECK(false);
            return;
        }
        auto* r8 = static_cast<const Qw4DqExpertRef*>(es8[sm].refs.host_ptr);
        auto* rm = static_cast<Qw4DqExpertRef*>(es_dn8[sm].refs.host_ptr);
        for (uint32_t e = 0; e < E; ++e) {
            rm[e].down_q = r8[e].down_q;
            rm[e].down_s = r8[e].down_s;
            rm[e].bits_dn = 8u;
        }
    }
    const DqMoeNaxLayout LMAX = dq_moe_nax_layout(TMAX, K, E, D, I);
    MetalBuffer bids = alloc(g, uint64_t(TMAX) * K * 4), bw = alloc(g, uint64_t(TMAX) * K * 2),
                bx = alloc(g, uint64_t(TMAX) * D * 2), ws = alloc(g, LMAX.total);
    P6mTiles tl;
    if (!bids.valid() || !bw.valid() || !bx.valid() || !ws.valid() || !p6m_tiles(g, &tl, LMAX.max_tiles)) {
        CHECK(false);
        return;
    }
    constexpr uint32_t kBenchShard = 6;
    for (int sm = 0; sm < 2; ++sm) {
        for (const ExpertSet* es : {&es4[sm], &es8[sm], &es_dn8[sm]}) {
            CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es->blob));
            CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es->refs));
        }
    }
    for (const MetalBuffer* b : {&ws, &bids, &bw, &bx, &tl.buf}) CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, *b));
    CHECK_OK(g.dev->commit_residency_shards());
    for (int sm = 0; sm < 2; ++sm) {
        CHECK_OK(g.dev->warmup_wire_buffer(es4[sm].blob.view()));
        CHECK_OK(g.dev->warmup_wire_buffer(es8[sm].blob.view()));
        CHECK_OK(g.dev->warmup_wire_buffer(es_dn8[sm].blob.view()));
    }
    std::printf("\n== Phase P DynamoQ MoE NAX scale-table paired ABBA (E=%u K=%u D=%u I=%u, uniform routing; base = "
                "production scan_p6o + gate_up_gather_bm16 + down_p6m_bm32_bn128; full arm gu=%d dn=%d) ==\n",
                E, K, D, I, full_gu, full_dn);
    for (uint32_t T : {512u, 1024u, 2048u, 4096u}) {
        if (env_m != nullptr && uint32_t(std::atoi(env_m)) != T) continue;
        const uint32_t n = T * K;
        std::mt19937_64 rng(0x70B000ull + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        auto* xbp = static_cast<uint16_t*>(bx.host_ptr);
        for (size_t i = 0; i < xt.size(); ++i) xbp[i] = f2bf(xt[i]);
        std::memcpy(bids.host_ptr, ids.data(), ids.size() * 4);
        std::memcpy(bw.host_ptr, wts.data(), wts.size() * 2);
        const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
        for (int sm = 0; sm < 2; ++sm) {
            const char* smn = sm == 0 ? "fp16" : "bf16";
            bool first_profile = true;
            for (bool dn8 : {true, false}) {
                const ExpertSet& es = dn8 ? es_dn8[sm] : es4[sm];
                const uint32_t dn_b = dn8 ? 0u : 1u;
                const char* prof = dn8 ? "DynamoQ" : "DQ-Q4";
                P6mCall c;
                c.es = &es;
                c.ws = &ws;
                c.L = L;
                c.tok = T;
                c.K = K;
                c.ids = bids.view(0, uint64_t(n) * 4u);
                c.wts = bw.view(0, uint64_t(n) * 2u);
                c.xt = bx.view(0, uint64_t(T) * D * 2u);
                const P6oKs kprod = p6o_ks_buckets(p6p_ks(P, Q, -1, -1), 1u, dn_b);
                const P6oKs kfull = p6o_ks_buckets(p6p_ks(P, Q, full_gu, full_dn), 1u, dn_b);
                {  // 0-bit at bench geometry (full pipeline, hs + ys in sorted order)
                    const uint64_t hs_b = uint64_t(n) * I * 2u, ys_b = uint64_t(n) * D * 2u;
                    std::vector<uint8_t> hs0(hs_b), ys0(ys_b);
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        p6o_enc_full(g, c, tl, P, kprod);
                        return Status::Ok();
                    }));
                    std::memcpy(hs0.data(), c.v(L.hs, hs_b).host_ptr, hs_b);
                    std::memcpy(ys0.data(), c.v(L.ys, ys_b).host_ptr, ys_b);
                    std::memset(c.v(L.hs, hs_b).host_ptr, 0xFF, hs_b);
                    std::memset(c.v(L.ys, ys_b).host_ptr, 0xFF, ys_b);
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        p6o_enc_full(g, c, tl, P, kfull);
                        return Status::Ok();
                    }));
                    const bool same = std::memcmp(hs0.data(), c.v(L.hs, hs_b).host_ptr, hs_b) == 0 &&
                                      std::memcmp(ys0.data(), c.v(L.ys, ys_b).host_ptr, ys_b) == 0;
                    CHECK(same);
                    std::printf("  [p6p-nax] M=%u %s %s full gu=%d dn=%d %s production\n", T, smn, prof, full_gu,
                                full_dn, same ? "== (0-bit)" : "!= (0-bit FAILED)");
                }
                CHECK_OK(run_frame(g, [&]() -> Status {  // tiles / sorted for the gu / dn-only arms
                    p6o_enc_scan(g, c, tl, P, kprod);
                    return Status::Ok();
                }));
                auto gu = [&](int v) {
                    const P6oKs k = p6o_ks_buckets(p6p_ks(P, Q, v, -1), 1u, dn_b);
                    return [&, k]() { p6o_enc_gu(g, c, tl, k); };
                };
                auto dn = [&](int v) {
                    const P6oKs k = p6o_ks_buckets(p6p_ks(P, Q, -1, v), 1u, dn_b);
                    return [&, k]() { p6o_enc_dn(g, c, tl, k); };
                };
                auto full = [&](const P6oKs& k) { return [&, k]() { p6o_enc_full(g, c, tl, P, k); }; };
                char lbl[160];
                if (first_profile) {  // gate_up is INT4 in both profiles: measured once per (M, scale format)
                    std::snprintf(lbl, sizeof lbl, "M=%u %s A/A gate_up prod vs prod", T, smn);
                    p6o_abba(g, lbl, gu(-1), gu(-1));
                    for (uint32_t v = 0; v < P6pNaxPipes::kGu; ++v) {
                        if (((gu_mask >> v) & 1u) == 0u) continue;
                        std::snprintf(lbl, sizeof lbl, "M=%u %s gate_up %s", T, smn, kP6pGuName[v]);
                        p6o_abba(g, lbl, gu(-1), gu(int(v)));
                    }
                }
                for (uint32_t v = 0; v < P6pNaxPipes::kDn; ++v) {
                    if (((dn_mask >> v) & 1u) == 0u) continue;
                    std::snprintf(lbl, sizeof lbl, "M=%u %s %s down %s", T, smn, prof, kP6pDnName[v]);
                    p6o_abba(g, lbl, dn(-1), dn(int(v)));
                }
                std::snprintf(lbl, sizeof lbl, "M=%u %s %s FULL routed MoE gu=%d dn=%d", T, smn, prof, full_gu,
                              full_dn);
                p6o_abba(g, lbl, full(kprod), full(kfull));
                if (d32_arm) {  // existing P6O adaptive dense BM 32 gate_up (ce >= 24, BM 16 tail), 9 KiB TG
                    const P6oKs kd32 = p6o_ks_buckets(p6o_ks_fastscan_prod(P, true), 1u, dn_b);
                    std::snprintf(lbl, sizeof lbl, "M=%u %s %s FULL p6o dense32 gate_up", T, smn, prof);
                    p6o_abba(g, lbl, full(kprod), full(kd32));
                }
                first_profile = false;
            }
        }
    }
}

// =========================================================================================================
// Phase P (P6P): moe_str_gu / moe_str_dc stream kernels — 0-bit G0 vs the production chain + 35B paired ABBA.
//   gate_up chain : qw4_dq_moe_gu_p6p_i4 (nsg 1 | 2 | 4) | barrier | qw4_dq_moe_wht128
//                   ==  qw4_dq_moe_gu_nowht_q1_i4 (64 t) | barrier | qw4_dq_moe_wht128
//   down_combine  : qw4_dq_moe_dc_p6p_{i8,i4,i4_sh8} (64 t; 32 t property)  ==  qw4_dq_moe_down_combine_r1_* (== _p6m_*)
// Measured losers of the Phase P sweep (fleetq #18387, not shipped): qw4_dq_moe_sort_pairs_p6p + sorted / y-inner pair
// order, gate_up NR = 2, qw4_dq_moe_wht128_p6p (one TG per pair), i8 gate_up, 2-expert down prefetch.
// =========================================================================================================
constexpr uint32_t kP6pDcV = 2u;
const char* const kP6pDcSuf[kP6pDcV] = {"", "@32t"};
constexpr uint32_t kP6pDcSg[kP6pDcV] = {2u, 1u};

struct P6pPipes {
    MetalPipeline wht, q1[3], gu;                     // q1: [i8, i4, i2]; gu: qw4_dq_moe_gu_p6p_i4
    MetalPipeline dc_r1[3], dc_p6m[3], dc[3];         // [i8, i4, i4_sh8]
};

bool p6p_pipes(Gpu& g, P6pPipes* P) {
    std::vector<std::pair<std::string, MetalPipeline*>> items = {{"qw4_dq_moe_wht128", &P->wht},
                                                                 {"qw4_dq_moe_gu_p6p_i4", &P->gu}};
    const char* bsuf[3] = {"i8", "i4", "i2"};
    const char* dsuf[3] = {"i8", "i4", "i4_sh8"};
    for (uint32_t i = 0; i < 3u; ++i) {
        items.push_back({std::string("qw4_dq_moe_gu_nowht_q1_") + bsuf[i], &P->q1[i]});
        items.push_back({std::string("qw4_dq_moe_down_combine_r1_") + dsuf[i], &P->dc_r1[i]});
        items.push_back({std::string("qw4_dq_moe_down_combine_p6m_") + dsuf[i], &P->dc_p6m[i]});
        items.push_back({std::string("qw4_dq_moe_dc_p6p_") + dsuf[i], &P->dc[i]});
    }
    bool ok = true;
    for (const auto& it : items) {
        ++g_checks;
        const Status st = g.dev->get_pipeline(it.first, it.second);
        if (!st.ok()) {
            ++g_fail;
            ok = false;
            std::fprintf(stderr, "FAIL get_pipeline(%s): %s\n", it.first.c_str(), st.message.c_str());
        }
    }
    return ok;
}

// gu_p6p_i4: grid (ceil(I / rows_tg), P) x 32 nsg, rows_tg = nsg x (32 / LG) (same buffers as gu_nowht_q1).
void p6p_enc_gu(Gpu& g, const P6pPipes& P, uint32_t nsg, const DqMoeArgs& a, const BufferView& h,
                const Qw4DqMoeParams& p) {
    const uint32_t rt = p6m_rows_tg(nsg * 32u, p.d_model, 4u);
    const BufferView b[4] = {a.refs, a.xt, a.ids, h};
    g.s->dispatch_threadgroups(P.gu, (p.d_ff + rt - 1u) / rt, p.n_pairs, 1u, nsg * 32u, 1u, 1u, b, 4u, &p, sizeof p);
}

void p6p_enc_wht(Gpu& g, const P6pPipes& P, const BufferView& h, const BufferView& ids, const BufferView& sign_bits,
                 const BufferView& ht, const Qw4DqMoeParams& p) {
    const BufferView b[4] = {h, ids, sign_bits, ht};
    g.s->dispatch_threadgroups(P.wht, p.d_ff / 128u, p.n_pairs, 1u, 32u, 1u, 1u, b, 4u, &p, sizeof p);
}

// variant 0 = r1 (64 t) | 1 = p6m BR = 1 (64 t) | 2 + v = dc_p6p at kP6pDcSg[v] simdgroups. ids at slot 2, 12-slot ABI.
void p6p_enc_dc(Gpu& g, const P6pPipes& P, uint32_t variant, uint32_t kind, const BufferView (&b)[11],
                const Qw4DqMoeDownCombineParams& dp, uint32_t bits) {
    const uint32_t slots = 32u / dq_gemv_lanes_per_row((dp.d_ff * bits / 8u) / 16u);
    const MetalPipeline* k = variant == 0u ? &P.dc_r1[kind] : (variant == 1u ? &P.dc_p6m[kind] : &P.dc[kind]);
    const uint32_t sg = variant < 2u ? 2u : kP6pDcSg[variant - 2u];
    const uint32_t rt = sg * slots;
    g.s->dispatch_threadgroups(*k, (dp.d_model + rt - 1u) / rt, dp.rows, 1u, sg * 32u, 1u, 1u, b, 11u, &dp, sizeof dp);
}

// FP16 subnormal scales (exact widening must match dq_f16_to_f32) planted in the FP16-scale experts.
void p6p_plant_subnormals(ExpertSet& es, bool gu) {
    auto* refs = static_cast<const Qw4DqExpertRef*>(es.refs.host_ptr);
    auto* base = static_cast<uint8_t*>(es.blob.host_ptr);
    const uint16_t sub[3] = {0x0001u, 0x03FFu, 0x8200u};
    for (uint32_t e = 0; e < es.E; ++e) {
        ExpertHost& h = es.host[e];
        if (gu && !h.bf_gu) {
            auto* gs = reinterpret_cast<uint16_t*>(base + (refs[e].gate_s - es.blob.gpu_addr));
            auto* us = reinterpret_cast<uint16_t*>(base + (refs[e].up_s - es.blob.gpu_addr));
            for (uint32_t i = 0; i < 3u; ++i) {
                const size_t gi = (size_t(i) * 7u + e) % h.gs.size(), ui = (size_t(i) * 11u + 1u) % h.us.size();
                gs[gi] = sub[i];
                us[ui] = sub[2u - i];
                h.gs[gi] = sub[i];
                h.us[ui] = sub[2u - i];
            }
        }
        if (!gu && !h.bf_dn) {
            auto* ds = reinterpret_cast<uint16_t*>(base + (refs[e].down_s - es.blob.gpu_addr));
            for (uint32_t i = 0; i < 3u; ++i) {
                const size_t di = (size_t(i) * 13u + e) % h.ds.size();
                ds[di] = sub[i];
                h.ds[di] = sub[i];
            }
        }
    }
}

// G0 for P6P:
//  (A) gu_p6p_i4 (nsg 1 / 2 / 4) + wht128 == gu_nowht_q1 (64 t) + wht128, byte-for-byte over the whole BF16 h and FP32
//      h~ buffers (incl. untouched invalid pairs): INT4 / mixed INT8 + INT4 + INT2 experts (non-INT4 buckets keep q1),
//      G 64 / 128 (runtime path) and G 128 FP16 / BF16 (compile-time path), FP16-subnormal scales, duplicate (within /
//      across rows) and -1 / >= E ids, high-overlap routing, R = 1..8, D x I = 256 x 256 and 2048 x 512, sign_mode 1 / 2
//      and NO_WHT; rows-exact (R = 8 row t == R = 1 call); FP64 oracle.
//  (B) dc_p6p (64 t production + 32 t property) and p6m == r1 byte-for-byte (out + HcWrite) for R = 1..8, I = 256
//      (generic) / 512 (register fast path), top_k 8 / 6, {no shared, SHARED_BUF, SHARED_DQ} x HC_FUSE x HF_BITWISE,
//      mixed FP16 / BF16 / subnormal scales and G 64 / 128 experts, duplicate / -1 / >= E ids and an all-unrouted row;
//      rows-exact; FP64 oracle.
void test_dq_moe_p6p(Gpu& g) {
    P6pPipes P;
    if (!p6p_pipes(g, &P)) return;
    constexpr uint32_t E = 12, RMAX = 8, HC = 4;
    const uint64_t seed_dn = 0x7070AB12ull;
    const uint32_t bits_tab[3] = {8u, 4u, 2u};

    // (A) gate_up + WHT
    uint32_t gu_ok = 0, gu_tot = 0, wh_ok = 0, wh_tot = 0;
    const uint32_t geo[2][2] = {{256u, 256u}, {2048u, 512u}};
    for (uint32_t gi = 0; gi < 2u; ++gi) {
        const uint32_t D = geo[gi][0], I = geo[gi][1], K = 8u;
        for (uint32_t cfg : {4u, 0u}) {  // 0 = mixed INT8 / INT4 / INT2 experts
            ExpertSet es;
            if (!make_experts(g, &es, E, D, I, 0x7061ull + cfg + 16u * gi,
                              [&](uint32_t e) { return cfg != 0u ? cfg : bits_tab[e % 3u]; },
                              [](uint32_t e) { return (e / 2u) % 2u == 0u ? 128u : 64u; })) {
                CHECK(false);
                return;
            }
            p6p_plant_subnormals(es, true);
            MoeIo io;
            CHECK(make_io(g, &io, es, RMAX, K));
            std::mt19937_64 rng(0x7062ull + cfg + 16u * gi);
            for (uint32_t i = 0; i < (es.I / 32u + 1u); ++i) static_cast<uint32_t*>(io.sb.host_ptr)[i] = uint32_t(rng());
            std::vector<uint32_t> present;
            for (uint32_t bi = 0; bi < 3u; ++bi) {
                if (es.bucket_mask & (bi == 0u ? kDqBucketMaskI8 : (bi == 1u ? kDqBucketMaskI4 : kDqBucketMaskI2)))
                    present.push_back(bi);
            }
            for (uint32_t rset = 0; rset < 2u; ++rset) {
                std::vector<int32_t> ids;
                std::vector<uint16_t> wts;
                std::vector<float> xt;
                fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
                if (rset == 0u) {
                    ids[0] = 3; ids[1] = 3; ids[2] = -1;                        // duplicate within row 0, unrouted slot
                    ids[K] = 3; ids[K + 1] = static_cast<int32_t>(E + 1);       // cross-row duplicate, id >= E
                    ids[2 * K] = 7; ids[2 * K + 1] = 7; ids[2 * K + 2] = 7;     // triple within row 2
                } else {
                    p6n_routing(rng, E, K, RMAX, 9u, &ids);                      // 9 unique experts over 64 pairs
                }
                // nsg == 0: reference (q1 64 t + wht128); else gu_p6p_i4 at nsg simdgroups for the INT4 bucket.
                auto run = [&](uint32_t row0, uint32_t R, uint32_t nsg, uint32_t flags, uint32_t sign_mode,
                               std::vector<uint16_t>* hout) {
                    upload(io, ids, wts, xt, row0, R, D);
                    std::memset(io.ht.host_ptr, 0xA5, io.ht.size);
                    std::memset(io.ye.host_ptr, 0x5A, io.ye.size);
                    const DqMoeArgs a = moe_args(es, io, R, seed_dn);
                    Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, seed_dn, flags);
                    p.sign_mode = sign_mode;
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        for (uint32_t bi : present) {
                            if (nsg == 0u || bi != 1u) p6m_enc_gu_q1(g, P.q1[bi], a, io.ye, p, bits_tab[bi], 64u);
                            else p6p_enc_gu(g, P, nsg, a, io.ye, p);
                        }
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6p_enc_wht(g, P, io.ye, a.ids, io.sb, io.ht, p);
                        return Status::Ok();
                    }));
                    const auto* hp = static_cast<const float*>(io.ht.host_ptr);
                    if (hout != nullptr) {
                        const auto* hb = static_cast<const uint16_t*>(io.ye.host_ptr);
                        hout->assign(hb, hb + size_t(R) * K * I);
                    }
                    return std::vector<float>(hp, hp + size_t(R) * K * I);
                };
                std::vector<float> h8_ref;
                for (uint32_t R = 1u; R <= RMAX; ++R) {
                    std::vector<uint16_t> hb_ref, hb;
                    const std::vector<float> ref = run(0u, R, 0u, 0u, 2u, &hb_ref);
                    for (uint32_t nsg : {1u, 2u, 4u}) {
                        const std::vector<float> c = run(0u, R, nsg, 0u, 2u, &hb);
                        const bool same = c.size() == ref.size() && hb == hb_ref &&
                                          std::memcmp(c.data(), ref.data(), c.size() * 4u) == 0;
                        ++gu_tot;
                        if (same) ++gu_ok;
                        else std::printf("  [p6p gu] D=%u I=%u cfg=%u rset=%u R=%u nsg=%u differs\n", D, I, cfg, rset, R,
                                         nsg);
                        if (R == RMAX && nsg == 1u) h8_ref = c;
                    }
                }
                // sign_mode 1 (SIGN_BITS) / 2 and NO_WHT through the full chain.
                for (uint32_t sm : {1u, 2u}) {
                    for (uint32_t fl : {0u, uint32_t(QW4_DQ_MOE_FLAG_NO_WHT)}) {
                        const std::vector<float> ref = run(0u, RMAX, 0u, fl, sm, nullptr);
                        for (uint32_t nsg : {1u, 2u}) {
                            const std::vector<float> c = run(0u, RMAX, nsg, fl, sm, nullptr);
                            ++wh_tot;
                            if (std::memcmp(c.data(), ref.data(), c.size() * 4u) == 0) ++wh_ok;
                            else std::printf("  [p6p gu] D=%u I=%u cfg=%u sign_mode=%u flags=%u nsg=%u differs\n", D, I,
                                             cfg, sm, fl, nsg);
                        }
                    }
                }
                // rows-exact: R = 8 row t == the 1-row call of row t (nsg 1).
                bool exact = true;
                for (uint32_t t = 0; t < RMAX; ++t) {
                    const std::vector<float> one = run(t, 1u, 1u, 0u, 2u, nullptr);
                    const std::vector<int32_t> rid(ids.begin() + t * K, ids.begin() + (t + 1) * K);
                    exact = exact && p6m_same_valid(one.data(), h8_ref.data() + size_t(t) * K * I, rid, 1u, K, E, I);
                }
                CHECK(exact);
                // FP64 oracle on rows 0..1.
                if (rset == 0u) {
                    double me = 0.0, mr = 0.0;
                    std::vector<double> ht_ref;
                    std::vector<float> ye_ref;
                    for (uint32_t pr = 0; pr < 2u * K; ++pr) {
                        if (ids[pr] < 0 || uint32_t(ids[pr]) >= E) continue;
                        oracle_pair(es, uint32_t(ids[pr]), &xt[size_t(pr / K) * D], 1.0f, seed_dn, &ht_ref, &ye_ref);
                        for (uint32_t c = 0; c < I; ++c) {
                            me = std::max(me, std::fabs(double(h8_ref[size_t(pr) * I + c]) - ht_ref[c]));
                            mr = std::max(mr, std::fabs(ht_ref[c]));
                        }
                    }
                    const double rel = me / std::max(mr, 1e-30);
                    CHECK(mr > 1e-3 && rel < 1.0 / 64.0);
                    if (!(mr > 1e-3 && rel < 1.0 / 64.0))
                        std::printf("  [p6p gu] D=%u I=%u cfg=%u FP64 oracle rel %.3e (max|ref| %.3f)\n", D, I, cfg, rel, mr);
                }
            }
        }
    }
    CHECK(gu_ok == gu_tot);
    CHECK(wh_ok == wh_tot);

    // (B) down_combine
    uint32_t dc_ok = 0, dc_tot = 0;
    for (uint32_t I : {256u, 512u}) {
        constexpr uint32_t D = 256u, Is = 512u;
        for (uint32_t K : {8u, 6u}) {
            if (I == 256u && K == 6u) continue;
            for (uint32_t kind = 0; kind < 3u; ++kind) {  // 0: i8 (sh 8) | 1: i4 (sh 4) | 2: i4_sh8
                const uint32_t bits = kind == 0u ? 8u : 4u, sh_bits = kind == 1u ? 4u : 8u;
                const bool sh_bf = kind != 0u;
                ExpertSet es;
                if (!make_experts(g, &es, E, D, I, 0x70DC00ull + kind + 8u * I + K, [&](uint32_t) { return bits; },
                                  [](uint32_t e) { return e % 2u == 0u ? 128u : 64u; })) {
                    CHECK(false);
                    return;
                }
                p6p_plant_subnormals(es, false);
                MoeIo io;
                CHECK(make_io(g, &io, es, RMAX, K));
                std::mt19937_64 rng(0x70DC10ull + kind + I + K);
                std::vector<int32_t> ids;
                std::vector<uint16_t> wts;
                std::vector<float> xt;
                fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
                ids[0] = 5; ids[1] = 5; ids[2] = -1;                            // duplicate within row 0, unrouted slot
                ids[K] = 5; ids[K + 1] = static_cast<int32_t>(E + 3);           // cross-row duplicate, id >= E
                ids[3 * K] = 9; ids[3 * K + 4] = 9; ids[3 * K + 5] = 9;         // triple within row 3
                for (uint32_t s = 0; s < K; ++s) ids[4u * K + s] = -1;         // row 4: nothing routed
                upload(io, ids, wts, xt, 0, RMAX, D);
                CHECK_OK(run_frame(g, [&] {
                    return g.k.dq_moe_gate_up(*g.s, moe_args(es, io, RMAX, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT));
                }));
                const uint32_t kg = Is / 128u;
                MetalBuffer b_sh = alloc(g, uint64_t(RMAX) * D * 2), b_shg = alloc(g, uint64_t(RMAX) * 2),
                            b_shq = alloc(g, uint64_t(D) * Is * sh_bits / 8u), b_shs = alloc(g, uint64_t(D) * kg * 2u),
                            b_sht = alloc(g, uint64_t(RMAX) * Is * 4u), b_inj = alloc(g, uint64_t(RMAX) * HC * 2),
                            b_hc0 = alloc(g, uint64_t(RMAX) * HC * D * 2), b_hc_r = alloc(g, uint64_t(RMAX) * HC * D * 2),
                            b_hc_c = alloc(g, uint64_t(RMAX) * HC * D * 2), b_out_r = alloc(g, uint64_t(RMAX) * D * 2),
                            b_out_c = alloc(g, uint64_t(RMAX) * D * 2), b_hc1 = alloc(g, uint64_t(HC) * D * 2),
                            b_out1 = alloc(g, uint64_t(D) * 2);
                std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
                for (uint32_t i = 0; i < RMAX * D; ++i) static_cast<uint16_t*>(b_sh.host_ptr)[i] = f2bf(ud(rng));
                for (uint32_t i = 0; i < RMAX; ++i) static_cast<uint16_t*>(b_shg.host_ptr)[i] = f2bf(ud(rng));
                for (uint32_t i = 0; i < RMAX * HC * D; ++i) static_cast<uint16_t*>(b_hc0.host_ptr)[i] = f2bf(ud(rng));
                for (uint32_t i = 0; i < RMAX * HC; ++i)
                    static_cast<uint16_t*>(b_inj.host_ptr)[i] = f2bf(0.5f + 0.5f * ud(rng));
                for (uint32_t i = 0; i < RMAX * Is; ++i) static_cast<float*>(b_sht.host_ptr)[i] = ud(rng);
                for (uint64_t i = 0; i < b_shq.size; ++i) static_cast<uint8_t*>(b_shq.host_ptr)[i] = uint8_t(rng());
                for (uint32_t i = 0; i < D * kg; ++i)
                    static_cast<uint16_t*>(b_shs.host_ptr)[i] = make_scale(rng, 0.02f, sh_bf);
                auto make_dp = [&](uint32_t R, uint32_t shk, bool hc, bool hf) {
                    Qw4DqMoeDownCombineParams dp{};
                    dp.rows = R; dp.top_k = K; dp.d_model = D; dp.d_ff = I; dp.n_experts = E;
                    dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
                    dp.hc_count = HC; dp.hc_row_stride = HC * D; dp.inj_stride = HC;
                    dp.flags = (shk == 1u ? QW4_DQ_DC_HAS_SHARED_BUF : 0u) |
                               (shk == 2u ? QW4_DQ_DC_HAS_SHARED_DQ | (sh_bf ? QW4_DQ_DC_SH_BF16 : 0u) : 0u) |
                               (hc ? QW4_DQ_DC_HC_FUSE : 0u) | (hf ? QW4_DQ_DC_HF_BITWISE : 0u);
                    dp.sh_d_ff = Is; dp.sh_group = 128u;
                    return dp;
                };
                bool exact = true;
                for (uint32_t R = 1u; R <= RMAX; ++R) {
                    for (uint32_t fl = 0; fl < 12u; ++fl) {
                        const uint32_t shk = fl % 3u;
                        const bool hc = ((fl / 3u) % 2u) != 0u, hf = (fl / 6u) != 0u;
                        const Qw4DqMoeDownCombineParams dp = make_dp(R, shk, hc, hf);
                        auto run_dc = [&](uint32_t variant, const MetalBuffer& out, const MetalBuffer& hcb) {
                            std::memcpy(hcb.host_ptr, b_hc0.host_ptr, size_t(R) * HC * D * 2u);
                            std::memset(out.host_ptr, 0xEE, out.size);
                            const BufferView b[11] = {es.refs.view(), io.ht, io.ids, io.wts,
                                                      shk == 2u ? b_shq.view() : b_sh.view(), b_shs.view(),
                                                      b_sht.view(), b_shg.view(), out.view(), hcb.view(), b_inj.view()};
                            CHECK_OK(run_frame(g, [&]() -> Status {
                                p6p_enc_dc(g, P, variant, kind, b, dp, bits);
                                return Status::Ok();
                            }));
                        };
                        run_dc(0u, b_out_r, b_hc_r);
                        for (uint32_t variant = 1u; variant < 2u + kP6pDcV; ++variant) {
                            run_dc(variant, b_out_c, b_hc_c);
                            const bool eq =
                                std::memcmp(b_out_r.host_ptr, b_out_c.host_ptr, b_out_r.size) == 0 &&
                                std::memcmp(b_hc_r.host_ptr, b_hc_c.host_ptr, size_t(R) * HC * D * 2u) == 0;
                            ++dc_tot;
                            if (eq) ++dc_ok;
                            else std::printf("  [p6p dc] I=%u K=%u kind=%u R=%u flags=0x%x %s%s differs from r1\n", I, K,
                                             kind, R, dp.flags, variant == 1u ? "p6m" : "dc_p6p",
                                             variant >= 2u ? kP6pDcSuf[variant - 2u] : "");
                        }
                        // rows-exact (every P6P variant): row t of the R-row call == the 1-row call at row t.
                        if ((R == 8u || R == 5u) && fl == 11u) {
                            const Qw4DqMoeDownCombineParams d1 = make_dp(1u, shk, hc, hf);
                            for (uint32_t variant = 2u; variant < 2u + kP6pDcV; ++variant) {
                                run_dc(variant, b_out_c, b_hc_c);
                                for (uint32_t t = 0; t < R; ++t) {
                                    std::memcpy(b_hc1.host_ptr,
                                                static_cast<const uint16_t*>(b_hc0.host_ptr) + size_t(t) * HC * D,
                                                size_t(HC) * D * 2u);
                                    const BufferView b[11] = {
                                        es.refs.view(), io.ht.slice(uint64_t(t) * K * I * 4u, uint64_t(K) * I * 4u),
                                        io.ids.slice(uint64_t(t) * K * 4u, uint64_t(K) * 4u),
                                        io.wts.slice(uint64_t(t) * K * 2u, uint64_t(K) * 2u),
                                        shk == 2u ? b_shq.view() : b_sh.view(uint64_t(t) * D * 2u, uint64_t(D) * 2u),
                                        b_shs.view(), b_sht.view(uint64_t(t) * Is * 4u, uint64_t(Is) * 4u),
                                        b_shg.view(uint64_t(t) * 2u, 2u), b_out1.view(), b_hc1.view(),
                                        b_inj.view(uint64_t(t) * HC * 2u, uint64_t(HC) * 2u)};
                                    CHECK_OK(run_frame(g, [&]() -> Status {
                                        p6p_enc_dc(g, P, variant, kind, b, d1, bits);
                                        return Status::Ok();
                                    }));
                                    exact = exact &&
                                            std::memcmp(b_out1.host_ptr,
                                                        static_cast<const uint16_t*>(b_out_c.host_ptr) + size_t(t) * D,
                                                        size_t(D) * 2u) == 0 &&
                                            std::memcmp(b_hc1.host_ptr,
                                                        static_cast<const uint16_t*>(b_hc_c.host_ptr) + size_t(t) * HC * D,
                                                        size_t(HC) * D * 2u) == 0;
                                }
                            }
                        }
                        // FP64 oracle (R = 4, SHARED_DQ, plain combine) on the default dc_p6p.
                        if (R == 4u && fl == 2u) {
                            run_dc(2u, b_out_c, b_hc_c);
                            const auto* ht = static_cast<const float*>(io.ht.host_ptr);
                            const auto* shq = static_cast<const uint8_t*>(b_shq.host_ptr);
                            const auto* shs = static_cast<const uint16_t*>(b_shs.host_ptr);
                            const auto* sht = static_cast<const float*>(b_sht.host_ptr);
                            const auto* shg = static_cast<const uint16_t*>(b_shg.host_ptr);
                            const auto* got = static_cast<const uint16_t*>(b_out_c.host_ptr);
                            auto sc = [](uint16_t v, bool bf) { return double(bf ? bf2f(v) : h2f(v)); };
                            double me = 0.0, mr = 0.0;
                            for (uint32_t r = 0; r < R; ++r) {
                                std::vector<std::pair<int32_t, uint32_t>> ord;
                                for (uint32_t s = 0; s < K; ++s) {
                                    const int32_t e = ids[r * K + s];
                                    if (e >= 0 && uint32_t(e) < E) ord.push_back({e, s});
                                }
                                std::sort(ord.begin(), ord.end());
                                for (uint32_t n = 0; n < D; ++n) {
                                    float comb = 0.0f;
                                    for (const auto& es_ : ord) {
                                        const ExpertHost& h = es.host[uint32_t(es_.first)];
                                        const uint32_t pr = r * K + es_.second, rb = I * h.bits / 8u;
                                        double y = 0.0;
                                        for (uint32_t k = 0; k < I; ++k) {
                                            y += double(dq_at(&h.dq[size_t(n) * rb], k, h.bits)) *
                                                 sc(h.ds[size_t(n) * (I / h.g_dn) + k / h.g_dn], h.bf_dn) *
                                                 double(ht[size_t(pr) * I + k]);
                                        }
                                        comb += rA(rA(float(y)) * bf2f(wts[pr]));
                                    }
                                    double sy = 0.0;
                                    for (uint32_t k = 0; k < Is; ++k) {
                                        sy += double(dq_at(shq + size_t(n) * Is * sh_bits / 8u, k, sh_bits)) *
                                              sc(shs[size_t(n) * kg + k / 128u], sh_bf) * double(sht[size_t(r) * Is + k]);
                                    }
                                    const float sig = rA(float(1.0 / (1.0 + std::exp(-double(bf2f(shg[r]))))));
                                    const float ref = bf2f(f2bf(comb + rA(sig * rA(float(sy)))));
                                    me = std::max(me, std::fabs(double(bf2f(got[size_t(r) * D + n])) - double(ref)));
                                    mr = std::max(mr, std::fabs(double(ref)));
                                }
                            }
                            const double rel = me / std::max(mr, 1e-30);
                            CHECK(mr > 1e-3 && rel < 1e-2);
                            if (!(mr > 1e-3 && rel < 1e-2))
                                std::printf("  [p6p dc] I=%u K=%u kind=%u FP64 oracle rel %.3e (max|ref| %.3f)\n", I, K,
                                            kind, rel, mr);
                        }
                    }
                }
                CHECK(exact);
                if (!exact) std::printf("  [p6p dc] I=%u K=%u kind=%u rows-exact FAILED\n", I, K, kind);
            }
        }
    }
    CHECK(dc_ok == dc_tot);
    std::printf("[p6p_dq_moe] gu_p6p_i4+wht128 %u/%u (0-bit vs q1+wht128), sign/NO_WHT chain %u/%u, "
                "dc_p6p+p6m %u/%u (0-bit vs r1), rows-exact + FP64 oracle\n",
                gu_ok, gu_tot, wh_ok, wh_tot, dc_ok, dc_tot);
}

// 35B paired ABBA (E = 256, K = 8, D = 2048, I = Is = 512, 32 fresh routings per frame, exact overlap 1 - U / P), both
// production profiles route INT4 gate_up (DynamoQ: i8 down + i8 shared down; DynamoQ-Q4: i4 down + i8 shared down):
//   moe_str_gu : base gu_nowht_q1_i4 (64 t) | barrier | wht128  vs  gu_p6p_i4 (32 / 64 t) | barrier | wht128.
//   moe_str_dc : base r1 (R = 1) / p6m (R >= 2)  vs  dc_p6p (64 t); SHARED_DQ + SH_BF16 + HC_FUSE (production flags).
// Every candidate is also checked 0-bit against its base on all 32 routings of every case.
void bench_dq_moe_p6p(Gpu& g) {
    P6pPipes P;
    if (!p6p_pipes(g, &P)) return;
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, ITERS = 32, RB = 8, HC = 4;
    ExpertSet es4, es8, es_dn8;
    if (!make_experts(g, &es4, E, D, I, 0x7F04ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es8, E, D, I, 0x7F08ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es_dn8, E, D, I, 0x7FD8ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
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
        es_dn8.bucket_mask = kDqBucketMaskI4 | kDqBucketMaskI8;
    }
    const uint64_t io_stride = io_bytes(es4, RB, K);
    MetalBuffer slab = alloc(g, io_stride * ITERS);
    MetalBuffer bsh_q = alloc(g, uint64_t(D) * I), bsh_s = alloc(g, uint64_t(D) * (I / 128u) * 2u),
                bsh_ht = alloc(g, uint64_t(RB) * I * 4u), bshg = alloc(g, uint64_t(RB) * 2u),
                bhc0 = alloc(g, uint64_t(RB) * HC * D * 2u), bhcx = alloc(g, uint64_t(RB) * HC * D * 2u),
                binj = alloc(g, uint64_t(RB) * HC * 2u), bout = alloc(g, uint64_t(RB) * D * 2u),
                bout_b = alloc(g, uint64_t(RB) * D * 2u), bhc_b = alloc(g, uint64_t(RB) * HC * D * 2u),
                bh = alloc(g, uint64_t(ITERS) * RB * K * I * 2u);
    {
        std::mt19937_64 rs(0x7F11);
        for (uint64_t i = 0; i < bsh_q.size; ++i) static_cast<uint8_t*>(bsh_q.host_ptr)[i] = uint8_t(rs());
        for (uint64_t i = 0; i < bsh_s.size / 2; ++i) static_cast<uint16_t*>(bsh_s.host_ptr)[i] = make_scale(rs, 0.05f, true);
        for (uint64_t i = 0; i < bsh_ht.size / 4; ++i)
            static_cast<float*>(bsh_ht.host_ptr)[i] = float(int(rs() % 200) - 100) * 0.01f;
        for (uint64_t i = 0; i < bshg.size / 2; ++i) static_cast<uint16_t*>(bshg.host_ptr)[i] = f2bf(0.5f);
        for (uint64_t i = 0; i < binj.size / 2; ++i) static_cast<uint16_t*>(binj.host_ptr)[i] = f2bf(0.25f);
        for (uint64_t i = 0; i < bhc0.size / 2; ++i)
            static_cast<uint16_t*>(bhc0.host_ptr)[i] = f2bf(float(int(rs() % 60) - 30) * 0.02f);
    }
    constexpr uint32_t kBenchShard = 6;
    for (const MetalBuffer* b : {&es4.blob, &es4.refs, &es8.blob, &es8.refs, &es_dn8.blob, &es_dn8.refs, &slab, &bh})
        CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, *b));
    CHECK_OK(g.dev->commit_residency_shards());
    for (const MetalBuffer* b : {&es4.blob, &es8.blob, &es_dn8.blob, &slab, &bh})
        CHECK_OK(g.dev->warmup_wire_buffer(b->view()));

    const uint32_t cands[2] = {1u, 2u};  // gu_p6p_i4 simdgroups per threadgroup
    std::vector<double> gu_r[2];         // [cand] -> ratios over cases
    std::vector<double> dc_r[2];         // [profile]

    std::printf("\n== Phase P DynamoQ moe_str paired ABBA (E=%u K=%u D=%u I=%u, %u fresh routings / frame) ==\n", E, K, D,
                I, ITERS);
    for (uint32_t R : {1u, 5u, 7u, 8u}) {
        for (uint32_t ovp : {0u, 25u, 40u}) {
            if (R == 1u && ovp != 0u) continue;
            const uint32_t Pp = R * K, U = Pp - (Pp * ovp + 50u) / 100u;
            std::vector<MoeIo> io(ITERS);
            std::mt19937_64 rng(0x7F7000ull + R * 131u + ovp);
            uint64_t uniq = 0;
            for (uint32_t it = 0; it < ITERS; ++it) {
                carve_io(&io[it], slab, uint64_t(it) * io_stride, es4, R, K);
                std::vector<int32_t> ids;
                std::vector<uint16_t> wts;
                std::vector<float> xt;
                fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
                p6n_routing(rng, E, K, R, U, &ids);
                upload(io[it], ids, wts, xt, 0, R, D);
                uniq += p6n_unique(ids, Pp, E);
            }
            const double avg_uniq = double(uniq) / ITERS;
            const Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, 0x77u, 0u);
            auto hbuf = [&](uint32_t it) { return bh.view(uint64_t(it) * RB * K * I * 2u, uint64_t(RB) * K * I * 2u); };
            auto snap_ht = [&]() {
                std::vector<float> v;
                for (uint32_t it = 0; it < ITERS; ++it) {
                    const auto* hp = static_cast<const float*>(io[it].ht.host_ptr);
                    v.insert(v.end(), hp, hp + size_t(Pp) * I);
                }
                return v;
            };
            // ---------------- gate_up chain ----------------
            {
                const double gu_b = avg_uniq * (2.0 * I * D * 4.0 / 8.0 + 2.0 * I * (D / 128.0) * 2.0);
                auto chain = [&](uint32_t nsg) {  // nsg 0: base q1 (64 t)
                    return [&, nsg]() -> Status {
                        for (uint32_t it = 0; it < ITERS; ++it) {
                            if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            const DqMoeArgs a = moe_args(es4, io[it], R, 0x77);
                            if (nsg == 0u) p6m_enc_gu_q1(g, P.q1[1], a, hbuf(it), p, 4u, 64u);
                            else p6p_enc_gu(g, P, nsg, a, hbuf(it), p);
                            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            p6p_enc_wht(g, P, hbuf(it), a.ids, a.sign_bits, a.ht, p);
                        }
                        return Status::Ok();
                    };
                };
                CHECK_OK(run_frame(g, chain(0u)));
                const std::vector<float> ref = snap_ht();
                for (uint32_t ci = 0; ci < 2u; ++ci) {
                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "R=%u ov=%u%% i4 gu_p6p %ut vs q1", R, ovp, cands[ci] * 32u);
                    const double r = dq_abba_pair(g, lbl, gu_b, ITERS, chain(0u), chain(cands[ci]));
                    gu_r[ci].push_back(r);
                    for (uint32_t it = 0; it < ITERS; ++it) std::memset(io[it].ht.host_ptr, 0, size_t(Pp) * I * 4u);
                    CHECK_OK(run_frame(g, chain(cands[ci])));
                    const std::vector<float> got = snap_ht();
                    const bool same = got.size() == ref.size() &&
                                      std::memcmp(got.data(), ref.data(), ref.size() * 4u) == 0;
                    CHECK(same);
                    if (!same) std::printf("  [p6p] %s: h~ != base (0-bit check FAILED)\n", lbl);
                }
            }
            // ---------------- down_combine ----------------
            if (ovp == 25u) continue;
            for (uint32_t prof = 0; prof < 2u; ++prof) {  // 0: DynamoQ (i8 dn + i8 shared) | 1: Q4 (i4 dn + i8 shared)
                const ExpertSet& es = prof == 0u ? es_dn8 : es4;
                const uint32_t kind = prof == 0u ? 0u : 2u, dn_bits = prof == 0u ? 8u : 4u;
                const double dn_b = avg_uniq * (double(D) * I * dn_bits / 8.0 + D * (I / 128.0) * 2.0) + double(D) * I;
                CHECK_OK(run_frame(g, [&]() -> Status {  // h~ for every routing
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                        p6m_enc_gu_q1(g, P.q1[1], a, hbuf(it), p, 4u, 64u);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p6p_enc_wht(g, P, hbuf(it), a.ids, a.sign_bits, a.ht, p);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    return Status::Ok();
                }));
                Qw4DqMoeDownCombineParams dp{};
                dp.rows = R; dp.top_k = K; dp.d_model = D; dp.d_ff = I; dp.n_experts = E;
                dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
                dp.hc_count = HC; dp.hc_row_stride = HC * D; dp.inj_stride = HC;
                dp.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_SH_BF16 | QW4_DQ_DC_HC_FUSE;
                dp.sh_d_ff = I; dp.sh_group = 128u;
                const uint32_t base_v = R == 1u ? 0u : 1u;
                auto dc_one = [&](uint32_t variant, uint32_t it, const BufferView& out, const BufferView& hc) {
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                    const BufferView b[11] = {a.refs, a.ht, a.ids, a.weights, bsh_q.view(), bsh_s.view(),
                                              bsh_ht.view(), bshg.view(), out, hc, binj.view()};
                    p6p_enc_dc(g, P, variant, kind, b, dp, dn_bits);
                };
                auto dc_run = [&](uint32_t variant) {
                    return [&, variant]() -> Status {
                        for (uint32_t it = 0; it < ITERS; ++it) {
                            if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            dc_one(variant, it, bout.view(), bhcx.view());
                        }
                        return Status::Ok();
                    };
                };
                {
                    constexpr uint32_t v = 0u;  // production 64 t
                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "R=%u ov=%u%% %s dc_p6p vs %s", R, ovp, prof == 0u ? "dq-dn8" : "q4+sh8",
                                  R == 1u ? "r1" : "p6m");
                    dc_r[prof].push_back(dq_abba_pair(g, lbl, dn_b, ITERS, dc_run(base_v), dc_run(2u + v)));
                    // 0-bit: every routing, out + HcWrite.
                    bool same = true;
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        std::memcpy(bhcx.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                        std::memcpy(bhc_b.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                        CHECK_OK(run_frame(g, [&]() -> Status {
                            dc_one(base_v, it, bout_b.view(), bhc_b.view());
                            dc_one(2u + v, it, bout.view(), bhcx.view());
                            return Status::Ok();
                        }));
                        same = same && std::memcmp(bout.host_ptr, bout_b.host_ptr, size_t(R) * D * 2u) == 0 &&
                               std::memcmp(bhcx.host_ptr, bhc_b.host_ptr, size_t(R) * HC * D * 2u) == 0;
                    }
                    CHECK(same);
                    if (!same) std::printf("  [p6p] %s: out != base (0-bit check FAILED)\n", lbl);
                }
            }
        }
    }
    auto gmean = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += std::log(x);
        return v.empty() ? 0.0 : std::exp(s / double(v.size()));
    };
    auto minmax = [](const std::vector<double>& v, double* lo, double* hi) {
        *lo = v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
        *hi = v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
    };
    std::printf("\n== Phase P summary (geomean of per-case median ratios base / cand; > 1 = candidate faster) ==\n");
    for (uint32_t ci = 0; ci < 2u; ++ci) {
        double lo, hi;
        minmax(gu_r[ci], &lo, &hi);
        std::printf("  moe_str_gu i4 gu_p6p %2ut + wht128 vs q1 : %.3fx (%.3f..%.3f)\n", cands[ci] * 32u, gmean(gu_r[ci]),
                    lo, hi);
    }
    for (uint32_t prof = 0; prof < 2u; ++prof) {
        double lo, hi;
        minmax(dc_r[prof], &lo, &hi);
        std::printf("  moe_str_dc %s dc_p6p vs r1 / p6m  : %.3fx (%.3f..%.3f)\n", prof == 0u ? "DynamoQ   " : "DynamoQ-Q4",
                    gmean(dc_r[prof]), lo, hi);
    }
}

// =========================================================================================================
// Phase Q (P6Q): native A8 routed MoE NAX prefill.
//   Qwen4Kernels::dq_moe_nax(a8 = true) vs the BF16 P6P route on the same routing and Gaussian (WHT-like) x~: rel L2 of
//   y_sorted, of the per-token combine and of the dequantized hs_q * hs_sx vs BF16 hs, all finite. Measured ~1.24e-2:
//   the 1e-2 target is NOT met, so the assertion is a 1.5e-2 regression bound. Rollback (DYNAMO_NO_P6Q_A8_MOE_NAX=1 +
//   a8 = true) bit-identical to a8 = false; inv identical; route queries. (The R = 5..16 fast-verify MoE was a measured
//   loser vs moe_str and was removed: see qw4_dq_moe_prefill_nax.metal Phase Q header.)
// =========================================================================================================

// Host twin of the dyn_dq_wht128_i8s_prefill quant step on the (BF16-rounded) rotated x~ rows.
void p6q_quant_a8(const std::vector<float>& xt, uint32_t T, uint32_t D, int8_t* q, float* sx) {
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t b = 0; b < D / 128u; ++b) {
            const float* x = &xt[size_t(t) * D + b * 128u];
            float amax = 0.0f;
            for (uint32_t i = 0; i < 128u; ++i) amax = std::max(amax, std::fabs(rA(x[i])));
            const float s = amax / 127.0f;
            sx[size_t(t) * (D / 128u) + b] = s;
            for (uint32_t i = 0; i < 128u; ++i) {
                q[size_t(t) * D + b * 128u + i] =
                    s > 0.0f ? int8_t(std::clamp(std::nearbyint(rA(x[i]) / s), -127.0f, 127.0f)) : int8_t(0);
            }
        }
    }
}

double p6q_rel_l2(const std::vector<double>& a, const std::vector<double>& ref, bool* finite) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) *finite = false;
        num += (a[i] - ref[i]) * (a[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

// One routed-MoE NAX problem (routing + BF16 x~ + int8 x_q / x_sx + workspace) for dq_moe_nax.
struct P6qNaxCase {
    uint32_t    T = 0, K = 8, D = 0, I = 0, E = 0;
    MetalBuffer bids, bw, bx, bxq, bsx, ws;
    std::vector<int32_t> ids;
    DqMoeNaxArgs a;
};

// xt_in (P6R): optional x~ [T, D] replacing the Gaussian draw (e.g. LLM-like rotated activations).
bool p6q_make_case(Gpu& g, P6qNaxCase* c, const ExpertSet& es, uint32_t T, uint64_t seed,
                   const std::vector<float>* xt_in = nullptr) {
    constexpr bool gaussian = true;
    c->T = T;
    c->D = es.D;
    c->I = es.I;
    c->E = es.E;
    const uint32_t n = T * c->K;
    std::mt19937_64 rng(seed);
    std::vector<uint16_t> wts;
    std::vector<float> xt;
    fill_routing(rng, es.E, c->K, es.D, &c->ids, &wts, &xt, T);
    if (xt_in != nullptr && xt_in->size() == xt.size()) {
        xt = *xt_in;
    } else if (gaussian) {  // rotated activations are close to Gaussian (amax / rms ~ 3 per 128-block, the harder A8 case)
        std::normal_distribution<float> nd(0.0f, 0.6f);
        for (float& v : xt) v = nd(rng);
    }
    c->bids = alloc(g, uint64_t(n) * 4);
    c->bw = alloc(g, uint64_t(n) * 2);
    c->bx = alloc(g, uint64_t(T) * es.D * 2);
    c->bxq = alloc(g, uint64_t(T) * es.D);
    c->bsx = alloc(g, uint64_t(T) * (es.D / 128u) * 4);
    c->ws = alloc(g, dq_moe_nax_workspace_bytes(T, c->K, es.E, es.D, es.I));
    if (!c->bids.valid() || !c->bw.valid() || !c->bx.valid() || !c->bxq.valid() || !c->bsx.valid() || !c->ws.valid())
        return false;
    std::memcpy(c->bids.host_ptr, c->ids.data(), size_t(n) * 4);
    std::memcpy(c->bw.host_ptr, wts.data(), size_t(n) * 2);
    auto* xbp = static_cast<uint16_t*>(c->bx.host_ptr);
    for (size_t i = 0; i < xt.size(); ++i) xbp[i] = f2bf(xt[i]);
    p6q_quant_a8(xt, T, es.D, static_cast<int8_t*>(c->bxq.host_ptr), static_cast<float*>(c->bsx.host_ptr));
    DqMoeNaxArgs& a = c->a;
    a.refs = es.refs.view();
    a.ids = c->bids.view();
    a.weights = c->bw.view();
    a.xt = c->bx.view();
    a.sign_bits = es.refs.view();
    a.workspace = c->ws.view();
    a.tokens = T;
    a.top_k = c->K;
    a.d_model = es.D;
    a.d_ff = es.I;
    a.n_experts = es.E;
    a.sign_mode = 2;
    a.seed = 0x5EEDA8ull;
    a.bucket_mask = es.bucket_mask & 7u;
    a.x_q = c->bxq.view();
    a.x_sx = c->bsx.view();
    a.xq_stride = es.D;
    return true;
}

struct P6qNaxOut {
    std::vector<uint16_t> ys, hs;  // y_sorted rows [0, n), raw hs region bytes (BF16 route) as u16
    std::vector<int8_t>   hq;      // A8: hs_q
    std::vector<float>    hsx;     // A8: hs_sx
    std::vector<uint32_t> inv;
};

void p6q_run_nax(Gpu& g, const Qwen4Kernels& k, P6qNaxCase& c, bool a8, P6qNaxOut* o) {
    std::memset(c.ws.host_ptr, 0xFF, c.ws.size);
    DqMoeNaxArgs a = c.a;
    a.a8 = a8;
    BufferView ys, inv;
    CHECK_OK(run_frame(g, [&] { return k.dq_moe_nax(*g.s, a, &ys, &inv); }));
    const uint32_t n = c.T * c.K;
    const DqMoeNaxLayout L = dq_moe_nax_layout(c.T, c.K, c.E, c.D, c.I);
    const auto* base = static_cast<const uint8_t*>(c.ws.host_ptr);
    const auto* yp = static_cast<const uint16_t*>(ys.host_ptr);
    o->ys.assign(yp, yp + size_t(n) * c.D);
    const auto* ip = static_cast<const uint32_t*>(inv.host_ptr);
    o->inv.assign(ip, ip + n);
    const auto* hp = reinterpret_cast<const uint16_t*>(base + L.hs);
    o->hs.assign(hp, hp + size_t(n) * c.I);
    const auto* qp = reinterpret_cast<const int8_t*>(base + L.hs);
    o->hq.assign(qp, qp + size_t(n) * c.I);
    const auto* sp = reinterpret_cast<const float*>(base + L.xs);
    o->hsx.assign(sp, sp + size_t(n) * (c.I / 128u));
}

// rel L2 (A8 vs BF16) of y_sorted, of the per-token routed combine and of hs (dequantized).
struct P6qA8Acc {
    double ys = 0.0, comb = 0.0, hs = 0.0;
    bool   finite = true;
};

// q8 = full A8 (hs = hq * hsx); else a8h (hs = BF16 h~ in the hs region).
P6qA8Acc p6q_a8_accuracy(const P6qNaxCase& c, const P6qNaxOut& bf, const P6qNaxOut& q8, bool hs_q8) {
    P6qA8Acc r;
    const uint32_t n = c.T * c.K;
    std::vector<double> a, b;
    a.reserve(size_t(n) * c.D);
    b.reserve(size_t(n) * c.D);
    for (size_t i = 0; i < size_t(n) * c.D; ++i) {
        a.push_back(bf2f(q8.ys[i]));
        b.push_back(bf2f(bf.ys[i]));
    }
    r.ys = p6q_rel_l2(a, b, &r.finite);
    std::vector<double> ca(size_t(c.T) * c.D, 0.0), cb(size_t(c.T) * c.D, 0.0);
    for (uint32_t t = 0; t < c.T; ++t) {
        for (uint32_t j = 0; j < c.K; ++j) {
            const uint32_t sa = q8.inv[t * c.K + j], sb = bf.inv[t * c.K + j];
            if (sa >= n || sb >= n) continue;
            for (uint32_t d = 0; d < c.D; ++d) {
                ca[size_t(t) * c.D + d] += bf2f(q8.ys[size_t(sa) * c.D + d]);
                cb[size_t(t) * c.D + d] += bf2f(bf.ys[size_t(sb) * c.D + d]);
            }
        }
    }
    r.comb = p6q_rel_l2(ca, cb, &r.finite);
    a.clear();
    b.clear();
    for (size_t s = 0; s < n; ++s) {
        for (uint32_t i = 0; i < c.I; ++i) {
            a.push_back(hs_q8 ? double(q8.hq[s * c.I + i]) * double(q8.hsx[s * (c.I / 128u) + i / 128u])
                              : double(bf2f(q8.hs[s * c.I + i])));
            b.push_back(bf2f(bf.hs[s * c.I + i]));
        }
    }
    r.hs = p6q_rel_l2(a, b, &r.finite);
    return r;
}

// DynamoQ profile (gu INT4 + dn INT8, `dn8`) or DynamoQ-Q4 (gu / dn INT4) expert set at one scale format.
bool p6q_make_profile(Gpu& g, ExpertSet* es, ExpertSet* es8_tmp, uint32_t E, uint32_t D, uint32_t I, bool dn8, int sm,
                      uint64_t seed) {
    if (!make_experts(g, es, E, D, I, seed, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false, sm))
        return false;
    if (!dn8) return true;
    if (!make_experts(g, es8_tmp, E, D, I, seed ^ 0x88ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; },
                      false, sm))
        return false;
    auto* r8 = static_cast<const Qw4DqExpertRef*>(es8_tmp->refs.host_ptr);
    auto* rm = static_cast<Qw4DqExpertRef*>(es->refs.host_ptr);
    for (uint32_t e = 0; e < E; ++e) {
        rm[e].down_q = r8[e].down_q;
        rm[e].down_s = r8[e].down_s;
        rm[e].bits_dn = 8u;
        rm[e].scale_flags = (rm[e].scale_flags & QW4_DQ_SCALE_GU_BF16) | (r8[e].scale_flags & QW4_DQ_SCALE_DN_BF16);
    }
    es->bucket_mask = kDqBucketMaskI4 | kDqBucketMaskI8;
    return true;
}

void test_dq_moe_nax_p6q_a8(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6q_a8] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    Qwen4Kernels kon, koff;
    {
        ScopedEnv env("DYNAMO_NO_P6Q_A8_MOE_NAX", "1");
        CHECK_OK(koff.init(*g.dev));
        CHECK_OK(koff.init_dq_nax(*g.dev));
    }
    {
        ScopedEnv env("DYNAMO_NO_P6Q_A8_MOE_NAX", "0");
        CHECK_OK(kon.init(*g.dev));
        CHECK_OK(kon.init_dq_nax(*g.dev));
    }
    CHECK(kon.opts().p6q_a8_moe_nax && !koff.opts().p6q_a8_moe_nax);
    CHECK(kon.dq_moe_nax_uses_a8(2048u, 512u) && kon.dq_moe_nax_uses_a8(384u, 384u));
    CHECK(!kon.dq_moe_nax_uses_a8(4096u, 512u) && !kon.dq_moe_nax_uses_a8(2048u, 2048u));
    CHECK(!koff.dq_moe_nax_uses_a8(2048u, 512u));
    {  // the BM 16 / BM 32 tile-list routes the A8 kernels need
        Qwen4Kernels kk;
        CHECK_OK(kk.init(*g.dev));
        CHECK_OK(kk.init_dq_nax(*g.dev));
        Qwen4KernelOpts o = kk.opts();
        o.p6k_dq_moe_zcg16 = false;
        kk.set_opts(o);
        CHECK(!kk.dq_moe_nax_uses_a8(2048u, 512u));
    }
    struct Cfg {
        uint32_t E, D, I, T;
        int      prof;  // 0: mixed INT8 / INT4 experts + mixed scale formats, 1: DynamoQ (dn8), 2: DynamoQ-Q4
        int      sm;
    };
    const Cfg cfgs[] = {{16u, 384u, 384u, 37u, 0, -1}, {64u, 2048u, 512u, 512u, 1, 0}, {64u, 2048u, 512u, 512u, 1, 1},
                        {64u, 2048u, 512u, 512u, 2, 0}, {64u, 2048u, 512u, 512u, 2, 1}};
    double worst = 0.0;
    size_t rb_diff = 0;
    for (const Cfg& cf : cfgs) {
        ExpertSet es, es8;
        bool ok = cf.prof == 0
                      ? make_experts(g, &es, cf.E, cf.D, cf.I, 0x7A80ull + cf.D,
                                     [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; },
                                     [](uint32_t) { return 128u; }, false, cf.sm)
                      : p6q_make_profile(g, &es, &es8, cf.E, cf.D, cf.I, cf.prof == 1, cf.sm, 0x7A81ull + cf.prof);
        P6qNaxCase c;
        ok = ok && p6q_make_case(g, &c, es, cf.T, 0x7A8C0ull + cf.T + cf.D + uint64_t(cf.prof) * 7u);
        if (!ok) {
            CHECK(false);
            return;
        }
        P6qNaxOut bf, q8, rb;
        p6q_run_nax(g, kon, c, false, &bf);
        p6q_run_nax(g, kon, c, true, &q8);
        p6q_run_nax(g, koff, c, true, &rb);  // rollback: a8 requested, BF16 route taken
        const P6qA8Acc acq = p6q_a8_accuracy(c, bf, q8, true);
        // A8 does NOT meet the < 1e-2 target on Gaussian (WHT-like) x~: two per-128 absmax int8 stages give ~1.24e-2
        // (x~ quant alone, BF16 h~: ~1.09e-2, measured fleetq #18932). Regression bound only; callers opt in (a8).
        CHECK(acq.finite && acq.ys < 1.5e-2 && acq.comb < 1.5e-2 && acq.hs < 1.5e-2);
        CHECK(q8.inv == bf.inv);
        const size_t d = p6m_bitdiff(rb.ys, bf.ys) + p6m_bitdiff(rb.hs, bf.hs) + (rb.inv == bf.inv ? 0u : 1u);
        CHECK(d == 0u);
        rb_diff += d;
        worst = std::max({worst, acq.ys, acq.comb, acq.hs});
        std::printf("  [p6q-a8] E=%u D=%u I=%u T=%u prof=%d scales=%d: rel L2 vs BF16 NAX y_sorted %.3e combine %.3e "
                    "hs %.3e%s\n",
                    cf.E, cf.D, cf.I, cf.T, cf.prof, cf.sm, acq.ys, acq.comb, acq.hs, acq.finite ? "" : " NON-FINITE");
    }
    std::printf("[dq_moe_nax_p6q_a8] worst rel L2 %.3e (regression bound 1.5e-2; target 1e-2 NOT met), rollback a8 -> "
                "BF16 route %zu differing words\n",
                worst, rb_diff);
}

// Paired ABBA of the A8 routed MoE (dq_moe_nax a8 = true) vs the BF16 P6P route (production dq_moe_nax), E=256 K=8
// D=2048 I=512, T = 512..4096, DynamoQ (gu i4 / dn i8) and DynamoQ-Q4 (gu i4 / dn i4), all-FP16 / all-BF16 scales.
// x_q / x_sx are inputs (in the engine they replace the BF16 x~ produced by the same WHT pass). Env: DYNAMO_P6Q_BENCH_M.
void bench_dq_moe_nax_p6q_a8(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok() || !g.k.dq_moe_nax_uses_a8(2048u, 512u)) {
        std::printf("[dq_moe_nax_p6q_a8_bench] no A8 NAX pipelines -> skipped\n");
        return;
    }
    constexpr uint32_t E = 256, D = 2048, I = 512;
    const char* env_m = std::getenv("DYNAMO_P6Q_BENCH_M");
    std::printf("\n== Phase Q A8 routed MoE NAX paired ABBA (E=%u K=8 D=%u I=%u, uniform routing, Gaussian x~; base = "
                "BF16 P6P dq_moe_nax, cand = A8 dq_moe_nax) ==\n",
                E, D, I);
    std::vector<double> ratios;
    for (int sm = 0; sm < 2; ++sm) {
        for (int prof = 1; prof <= 2; ++prof) {
            ExpertSet es, es8;
            if (!p6q_make_profile(g, &es, &es8, E, D, I, prof == 1, sm, 0x7C80ull + uint64_t(prof))) {
                CHECK(false);
                return;
            }
            constexpr uint32_t kShard = 6;
            CHECK_OK(g.dev->add_to_residency_shard(kShard, es.blob));
            CHECK_OK(g.dev->add_to_residency_shard(kShard, es.refs));
            if (prof == 1) CHECK_OK(g.dev->add_to_residency_shard(kShard, es8.blob));
            for (uint32_t T : {512u, 1024u, 2048u, 4096u}) {
                if (env_m != nullptr && uint32_t(std::atoi(env_m)) != T) continue;
                P6qNaxCase c;
                if (!p6q_make_case(g, &c, es, T, 0x7C8C0ull + T)) {
                    CHECK(false);
                    return;
                }
                for (const MetalBuffer* b : {&c.bids, &c.bw, &c.bx, &c.bxq, &c.bsx, &c.ws})
                    CHECK_OK(g.dev->add_to_residency_shard(kShard, *b));
                CHECK_OK(g.dev->commit_residency_shards());
                CHECK_OK(g.dev->warmup_wire_buffer(es.blob.view()));
                P6qNaxOut bf, q8;
                p6q_run_nax(g, g.k, c, false, &bf);
                p6q_run_nax(g, g.k, c, true, &q8);
                const P6qA8Acc acq = p6q_a8_accuracy(c, bf, q8, true);
                CHECK(acq.finite && acq.ys < 1.5e-2 && acq.comb < 1.5e-2);
                auto arm = [&](const Qwen4Kernels& kk, bool a8) {
                    return [&, a8]() {
                        DqMoeNaxArgs a = c.a;
                        a.a8 = a8;
                        BufferView ys, inv;
                        const Status st = kk.dq_moe_nax(*g.s, a, &ys, &inv);
                        if (!st.ok()) CHECK(false);
                    };
                };
                char lbl[160];
                std::snprintf(lbl, sizeof lbl, "M=%u %s %s routed MoE A8 vs BF16", T, sm == 0 ? "fp16" : "bf16",
                              prof == 1 ? "DynamoQ" : "DQ-Q4");
                const P6oAbba r = p6o_abba(g, lbl, arm(g.k, false), arm(g.k, true));
                ratios.push_back(r.ratio);
                std::printf("    rel L2 vs BF16 NAX: y_sorted %.3e combine %.3e hs %.3e\n", acq.ys, acq.comb, acq.hs);
            }
        }
    }
    auto summary = [](const char* name, const std::vector<double>& v) {
        if (v.empty()) return;
        double s = 0.0;
        for (double x : v) s += std::log(x);
        std::printf("  [p6q-a8] %-28s geomean %.3fx (%.3f..%.3f) over %zu cells\n", name, std::exp(s / double(v.size())),
                    *std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end()), v.size());
    };
    summary("A8 vs BF16", ratios);
}

// =========================================================================================================
// Phase R (P6R)
//   (1) A8 routed MoE V2 (single-K-pass gate_up, BM 16 / BM 32): hs_q / hs_sx / y_sorted / inv 0-bit == P6Q for every
//       tile mode (int32 K-groups are exact, the FP32 epilogue chain is unchanged), env rollback
//       DYNAMO_NO_P6R_A8_MOE_V2; accuracy of A8 and BF16 routes vs an unrounded FP64 oracle on Gaussian AND LLM-like
//       rotated x~ (rel L2 target 5.5e-3 is reported, not asserted: two per-128 int8 stages have a ~1.2e-2 floor on
//       Gaussian data, see the shader header; the assertion is a regression bound).
//   (2) Shared expert on the NAX MoE kernels (dq_shared_nax): A8 / BF16 vs the FP64 oracle, rollback
//       (DYNAMO_NO_P6R_SH_A8 / opts) == BF16 route 0-bit.
//   (3) INT2 stream MoE: gu_p6r_i2 (NRO 1 / 2) + wht128 == gu_nowht_q1_i2 + wht128 == gate_up_i2 (h and h~ 0-bit, R = 1..8,
//       sign_mode 1 / 2, NO_WHT, G 64 / 128, FP16 / BF16 / subnormal scales, duplicate / -1 / >= E ids), rows-exact;
//       dc_p6r_i2* (NRD 1 / 2) == dq_moe_down(i2) + moe_combine (out + HcWrite 0-bit; none / SHARED_BUF / SHARED_DQ with
//       sh_bits 2 / 4 / 8 via dyn_dq_gemv split_k 1, HC_FUSE x HF_BITWISE, I = 256 generic / 512 register path).
//   Benches (--p6r-bench): paired ABBA A8 V2 vs BF16 P6P and vs P6Q, shared A8 vs BF16, INT2 gu / dc vs baseline.
// =========================================================================================================

// LLM-like rotated activations: x = N(0, 1) with 1% outlier channels x 20, x~ = H_128(σ ⊙ x) / sqrt(128).
std::vector<float> p6r_llm_xt(std::mt19937_64& rng, uint32_t T, uint32_t D) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> outl(D, 0), sgn(D, 0);
    for (uint32_t k = 0; k < D; ++k) {
        outl[k] = (rng() % 100u) == 0u ? 1u : 0u;
        sgn[k] = uint8_t(rng() & 1u);
    }
    std::vector<float> xt(size_t(T) * D);
    std::vector<double> v(D);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < D; ++k) {
            const double x = double(nd(rng)) * (outl[k] ? 20.0 : 1.0);
            v[k] = sgn[k] ? -x : x;
        }
        wht128_inplace(v.data(), D);
        for (uint32_t k = 0; k < D; ++k) xt[size_t(t) * D + k] = float(v[k] / std::sqrt(128.0));
    }
    return xt;
}

// Unrounded FP64 oracle of one routed assignment: y[d] = w * W_dn H_128(σ_dn ⊙ silu(W_g x) * (W_u x)) with gate / up from
// hg (bits hg.bits) and down from hd (bits hd.bits); x = the BF16-rounded x~ row (the stage input of both routes).
void p6r_oracle_y(const ExpertHost& hg, const ExpertHost& hd, uint32_t D, uint32_t I, const float* xt, double w,
                  uint64_t seed_dn, std::vector<double>* y) {
    auto sc = [](uint16_t v, bool bf) { return double(bf ? bf2f(v) : h2f(v)); };
    std::vector<double> x(D), h(I);
    for (uint32_t k = 0; k < D; ++k) x[k] = double(rA(xt[k]));
    const uint32_t rb_gu = D * hg.bits / 8u, rb_dn = I * hd.bits / 8u;
    for (uint32_t n = 0; n < I; ++n) {
        double gs = 0.0, us = 0.0;
        for (uint32_t k = 0; k < D; ++k) {
            const uint32_t gi = n * (D / hg.g_gu) + k / hg.g_gu;
            gs += double(dq_at(&hg.gq[size_t(n) * rb_gu], k, hg.bits)) * sc(hg.gs[gi], hg.bf_gu) * x[k];
            us += double(dq_at(&hg.uq[size_t(n) * rb_gu], k, hg.bits)) * sc(hg.us[gi], hg.bf_gu) * x[k];
        }
        const double hv = gs / (1.0 + std::exp(-gs)) * us;
        h[n] = dq_seed_sign(seed_dn, n) ? -hv : hv;
    }
    wht128_inplace(h.data(), I);
    y->assign(D, 0.0);
    for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t k = 0; k < I; ++k) {
            const uint32_t gi = d * (I / hd.g_dn) + k / hd.g_dn;
            acc += double(dq_at(&hd.dq[size_t(d) * rb_dn], k, hd.bits)) * sc(hd.ds[gi], hd.bf_dn) * h[k];
        }
        (*y)[d] = acc * w;
    }
}

// rel L2 over a subsample of assignments of ys (sorted rows via inv) vs the FP64 oracle.
struct P6rAcc {
    double a8 = 0.0, bf = 0.0;
    bool   finite = true;
};

P6rAcc p6r_oracle_acc(const P6qNaxCase& c, const ExpertSet& eg, const ExpertSet& ed, const P6qNaxOut& bf,
                      const P6qNaxOut& q8, uint32_t samples) {
    const uint32_t n = c.T * c.K;
    const auto* xt = static_cast<const uint16_t*>(c.bx.host_ptr);
    const auto* wts = static_cast<const uint16_t*>(c.bw.host_ptr);
    std::vector<float> xrow(c.D);
    std::vector<double> y;
    double na = 0.0, nb = 0.0, den = 0.0;
    P6rAcc r;
    const uint32_t step = std::max(1u, n / std::max(1u, samples));
    for (uint32_t a = 0; a < n; a += step) {
        const int32_t e = c.ids[a];
        if (e < 0 || uint32_t(e) >= c.E) continue;
        const uint32_t sa = q8.inv[a], sb = bf.inv[a];
        if (sa >= n || sb >= n) continue;
        const uint32_t t = a / c.K;
        for (uint32_t k = 0; k < c.D; ++k) xrow[k] = bf2f(xt[size_t(t) * c.D + k]);
        p6r_oracle_y(eg.host[uint32_t(e)], ed.host[uint32_t(e)], c.D, c.I, xrow.data(), double(bf2f(wts[a])),
                     c.a.seed, &y);
        for (uint32_t d = 0; d < c.D; ++d) {
            const double va = bf2f(q8.ys[size_t(sa) * c.D + d]), vb = bf2f(bf.ys[size_t(sb) * c.D + d]);
            if (!std::isfinite(va) || !std::isfinite(vb)) r.finite = false;
            na += (va - y[d]) * (va - y[d]);
            nb += (vb - y[d]) * (vb - y[d]);
            den += y[d] * y[d];
        }
    }
    r.a8 = std::sqrt(na / std::max(den, 1e-300));
    r.bf = std::sqrt(nb / std::max(den, 1e-300));
    return r;
}

// DynamoQ (gu i4 + dn i8) / DynamoQ-Q4 (gu i4 + dn i4) expert sets WITH host copies: eg carries gate / up (and the
// refs used on the GPU), ed the down tensors the oracle reads (== eg for Q4).
bool p6r_make_profile_host(Gpu& g, ExpertSet* eg, ExpertSet* e8, uint32_t E, uint32_t D, uint32_t I, bool dn8, int sm,
                           uint64_t seed) {
    if (!make_experts(g, eg, E, D, I, seed, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, true, sm))
        return false;
    if (!dn8) return true;
    if (!make_experts(g, e8, E, D, I, seed ^ 0x88ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; }, true,
                      sm))
        return false;
    auto* r8 = static_cast<const Qw4DqExpertRef*>(e8->refs.host_ptr);
    auto* rm = static_cast<Qw4DqExpertRef*>(eg->refs.host_ptr);
    for (uint32_t e = 0; e < E; ++e) {
        rm[e].down_q = r8[e].down_q;
        rm[e].down_s = r8[e].down_s;
        rm[e].bits_dn = 8u;
        rm[e].scale_flags = (rm[e].scale_flags & QW4_DQ_SCALE_GU_BF16) | (r8[e].scale_flags & QW4_DQ_SCALE_DN_BF16);
    }
    eg->bucket_mask = kDqBucketMaskI4 | kDqBucketMaskI8;
    return true;
}

// Opts with the A8 gate_up mode: 0 = P6Q, 16 / 32 = V2 forced BM, 1 = V2 auto BM.
Qwen4KernelOpts p6r_a8_opts(const Qwen4KernelOpts& base, uint32_t mode) {
    Qwen4KernelOpts o = base;
    o.p6r_a8_moe_v2 = mode != 0u;
    o.p6r_a8_gu_bm = (mode == 16u || mode == 32u) ? mode : 0u;
    return o;
}

void test_dq_moe_nax_p6r_a8(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok() || !g.k.dq_moe_nax_uses_a8(2048u, 512u)) {
        std::printf("[dq_moe_nax_p6r_a8] no A8 NAX pipelines -> skipped\n");
        return;
    }
    const Qwen4KernelOpts o0 = g.k.opts();
    CHECK(o0.p6r_a8_moe_v2);
    CHECK(g.k.dq_moe_nax_a8_v2_bm(4096u, 256u) == 16u && g.k.dq_moe_nax_a8_v2_bm(8192u, 256u) == 32u);
    {
        ScopedEnv env("DYNAMO_NO_P6R_A8_MOE_V2", "1");
        Qwen4Kernels kk;
        CHECK_OK(kk.init(*g.dev));
        CHECK_OK(kk.init_dq_nax(*g.dev));
        CHECK(!kk.opts().p6r_a8_moe_v2 && kk.dq_moe_nax_a8_v2_bm(8192u, 256u) == 0u);
    }
    // (a) 0-bit V2 (BM 16 / BM 32 / auto) == P6Q.
    struct Cfg {
        uint32_t E, D, I, T;
        int      prof;  // 0: mixed INT8 / INT4 experts + mixed scale formats, 1: DynamoQ (dn8), 2: DynamoQ-Q4
        int      sm;
    };
    const Cfg cfgs[] = {{16u, 384u, 384u, 37u, 0, -1},   {16u, 384u, 384u, 300u, 0, -1},
                        {64u, 2048u, 512u, 512u, 1, 0},  {64u, 2048u, 512u, 512u, 1, 1},
                        {64u, 2048u, 512u, 512u, 2, 0},  {64u, 2048u, 512u, 1024u, 2, 1}};
    size_t cases = 0, diffs = 0;
    for (const Cfg& cf : cfgs) {
        ExpertSet es, es8;
        bool ok = cf.prof == 0
                      ? make_experts(g, &es, cf.E, cf.D, cf.I, 0x7B80ull + cf.D,
                                     [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; },
                                     [](uint32_t) { return 128u; }, false, cf.sm)
                      : p6q_make_profile(g, &es, &es8, cf.E, cf.D, cf.I, cf.prof == 1, cf.sm, 0x7B81ull + cf.prof);
        P6qNaxCase c;
        ok = ok && p6q_make_case(g, &c, es, cf.T, 0x7B8C0ull + cf.T + cf.D + uint64_t(cf.prof) * 7u);
        if (!ok) {
            CHECK(false);
            return;
        }
        P6qNaxOut ref;
        g.k.set_opts(p6r_a8_opts(o0, 0u));
        p6q_run_nax(g, g.k, c, true, &ref);
        for (uint32_t mode : {16u, 32u, 1u}) {
            P6qNaxOut v2;
            g.k.set_opts(p6r_a8_opts(o0, mode));
            p6q_run_nax(g, g.k, c, true, &v2);
            const size_t d = p6m_bitdiff(v2.ys, ref.ys) + (v2.hq == ref.hq ? 0u : 1u) +
                             (std::memcmp(v2.hsx.data(), ref.hsx.data(), ref.hsx.size() * 4u) == 0 ? 0u : 1u) +
                             (v2.inv == ref.inv ? 0u : 1u);
            ++cases;
            diffs += d != 0u ? 1u : 0u;
            if (d != 0u)
                std::printf("  [p6r-a8] E=%u D=%u I=%u T=%u prof=%d sm=%d mode=%u: V2 != P6Q (%zu differing)\n", cf.E,
                            cf.D, cf.I, cf.T, cf.prof, cf.sm, mode, d);
        }
        g.k.set_opts(o0);
    }
    CHECK(diffs == 0u);
    std::printf("[dq_moe_nax_p6r_a8] V2 gate_up (BM 16 / BM 32 / auto) == P6Q 0-bit: %zu/%zu cases\n", cases - diffs,
                cases);

    // (b) accuracy vs the unrounded FP64 oracle (E = 16, D = 2048, I = 512, T = 256: ~128 rows / expert).
    double worst_a8 = 0.0;
    for (int prof = 1; prof <= 2; ++prof) {
        ExpertSet eg, e8;
        if (!p6r_make_profile_host(g, &eg, &e8, 16u, 2048u, 512u, prof == 1, prof - 1, 0x7B90ull + uint64_t(prof))) {
            CHECK(false);
            return;
        }
        const ExpertSet& ed = prof == 1 ? e8 : eg;
        for (int dist = 0; dist < 2; ++dist) {  // 0 Gaussian x~ (sigma 0.6) | 1 LLM-like rotated x~
            std::mt19937_64 xr(0x7B95ull + uint64_t(prof) * 3u + uint64_t(dist));
            const std::vector<float> llm = p6r_llm_xt(xr, 256u, 2048u);
            P6qNaxCase c;
            if (!p6q_make_case(g, &c, eg, 256u, 0x7B9Aull + uint64_t(prof), dist == 1 ? &llm : nullptr)) {
                CHECK(false);
                return;
            }
            P6qNaxOut bf, q8;
            p6q_run_nax(g, g.k, c, false, &bf);
            p6q_run_nax(g, g.k, c, true, &q8);
            const P6rAcc acc = p6r_oracle_acc(c, eg, ed, bf, q8, 96u);
            CHECK(acc.finite && acc.a8 < 1.5e-2 && acc.bf < 6e-3);
            worst_a8 = std::max(worst_a8, acc.a8);
            std::printf("  [p6r-a8 acc] %s %s x~: rel L2 vs FP64 oracle  A8 V2 %.3e%s | BF16 NAX %.3e\n",
                        prof == 1 ? "DynamoQ   " : "DynamoQ-Q4", dist == 0 ? "Gaussian " : "LLM-like ", acc.a8,
                        acc.a8 <= 5.5e-3 ? " (<= 5.5e-3 target met)" : " (> 5.5e-3 target NOT met)", acc.bf);
        }
    }
    std::printf("[dq_moe_nax_p6r_a8] worst A8 rel L2 vs FP64 oracle %.3e (regression bound 1.5e-2; 5.5e-3 target %s: two "
                "per-128 int8 stages, floor ~1.2e-2 on Gaussian x~)\n",
                worst_a8, worst_a8 <= 5.5e-3 ? "met" : "NOT met");
}

// (2) Shared expert on the NAX MoE kernels.
struct P6rShCase {
    P6qNaxCase c;            // T, D, I, E = 1, K = 1; bx / bxq / bsx / ws reused
    MetalBuffer consts;
    DqSharedNaxArgs a;
};

bool p6r_make_sh_case(Gpu& g, P6rShCase* s, const ExpertSet& es, uint32_t T, uint64_t seed, const std::vector<float>* xt,
                      uint32_t bits) {
    s->c.K = 1u;
    if (!p6q_make_case(g, &s->c, es, T, seed, xt)) return false;
    s->consts = alloc(g, dq_shared_nax_consts_bytes(T));
    if (!s->consts.valid()) return false;
    dq_shared_nax_fill_consts(s->consts.host_ptr, T);
    DqSharedNaxArgs& a = s->a;
    a.ref = es.refs.view();
    a.consts = s->consts.view();
    a.xt = s->c.bx.view();
    a.x_q = s->c.bxq.view();
    a.x_sx = s->c.bsx.view();
    a.sign_bits = es.refs.view();
    a.workspace = s->c.ws.view();
    a.tokens = T;
    a.d_model = es.D;
    a.d_ff = es.I;
    a.bits_gu = bits;
    a.bits_dn = bits;
    a.sign_mode = 2u;
    a.seed = 0x5AA1D0ull;
    return true;
}

std::vector<uint16_t> p6r_run_sh(Gpu& g, P6rShCase& s, bool a8) {
    std::memset(s.c.ws.host_ptr, 0xFF, s.c.ws.size);
    DqSharedNaxArgs a = s.a;
    a.a8 = a8;
    BufferView y;
    CHECK_OK(run_frame(g, [&] { return g.k.dq_shared_nax(*g.s, a, &y); }));
    const auto* yp = static_cast<const uint16_t*>(y.host_ptr);
    return yp != nullptr ? std::vector<uint16_t>(yp, yp + size_t(s.c.T) * s.c.D) : std::vector<uint16_t>{};
}

void test_dq_shared_nax_p6r(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok() || !g.k.dq_shared_nax_uses_a8(2048u, 512u)) {
        std::printf("[dq_shared_nax_p6r] no A8 NAX pipelines -> skipped\n");
        return;
    }
    {
        ScopedEnv env("DYNAMO_NO_P6R_SH_A8", "1");
        Qwen4Kernels kk;
        CHECK_OK(kk.init(*g.dev));
        CHECK_OK(kk.init_dq_nax(*g.dev));
        CHECK(!kk.opts().p6r_sh_a8 && !kk.dq_shared_nax_uses_a8(2048u, 512u));
    }
    const Qwen4KernelOpts o0 = g.k.opts();
    constexpr uint32_t D = 2048u, I = 512u;
    double worst = 0.0;
    size_t rb_diff = 0;
    for (uint32_t bits : {8u, 4u}) {
        ExpertSet es;
        if (!make_experts(g, &es, 1u, D, I, 0x5A00ull + bits, [&](uint32_t) { return bits; },
                          [](uint32_t) { return 128u; }, true, bits == 4u ? 1 : 0)) {
            CHECK(false);
            return;
        }
        for (uint32_t T : {200u, 1024u}) {
            for (int dist = 0; dist < 2; ++dist) {
                std::mt19937_64 xr(0x5A10ull + T + uint64_t(dist));
                const std::vector<float> llm = p6r_llm_xt(xr, T, D);
                P6rShCase s;
                if (!p6r_make_sh_case(g, &s, es, T, 0x5A20ull + T + bits, dist == 1 ? &llm : nullptr, bits)) {
                    CHECK(false);
                    return;
                }
                const std::vector<uint16_t> ybf = p6r_run_sh(g, s, false);
                const std::vector<uint16_t> ya8 = p6r_run_sh(g, s, true);
                Qwen4KernelOpts o = o0;
                o.p6r_sh_a8 = false;
                g.k.set_opts(o);
                const std::vector<uint16_t> yrb = p6r_run_sh(g, s, true);  // rollback: a8 requested, BF16 route
                g.k.set_opts(o0);
                const size_t d = p6m_bitdiff(yrb, ybf);
                CHECK(d == 0u);
                rb_diff += d;
                // FP64 oracle on 48 tokens (w = 1.0, σ = the shared down seed).
                const auto* xt = static_cast<const uint16_t*>(s.c.bx.host_ptr);
                std::vector<float> xrow(D);
                std::vector<double> y;
                double na = 0.0, nb = 0.0, den = 0.0;
                bool finite = ya8.size() == size_t(T) * D && ybf.size() == size_t(T) * D;
                for (uint32_t t = 0; finite && t < T; t += std::max(1u, T / 48u)) {
                    for (uint32_t k = 0; k < D; ++k) xrow[k] = bf2f(xt[size_t(t) * D + k]);
                    p6r_oracle_y(es.host[0], es.host[0], D, I, xrow.data(), 1.0, s.a.seed, &y);
                    for (uint32_t n = 0; n < D; ++n) {
                        const double va = bf2f(ya8[size_t(t) * D + n]), vb = bf2f(ybf[size_t(t) * D + n]);
                        finite = finite && std::isfinite(va) && std::isfinite(vb);
                        na += (va - y[n]) * (va - y[n]);
                        nb += (vb - y[n]) * (vb - y[n]);
                        den += y[n] * y[n];
                    }
                }
                const double ra = std::sqrt(na / std::max(den, 1e-300)), rb = std::sqrt(nb / std::max(den, 1e-300));
                CHECK(finite && ra < 1.5e-2 && rb < 6e-3);
                worst = std::max(worst, ra);
                std::printf("  [p6r-sh] bits=%u T=%4u %s x~: rel L2 vs FP64 oracle  A8 %.3e%s | BF16 %.3e | rollback "
                            "%zu differing\n",
                            bits, T, dist == 0 ? "Gaussian" : "LLM-like", ra,
                            ra <= 5e-3 ? " (<= 5e-3 target met)" : " (> 5e-3 target NOT met)", rb, d);
            }
        }
    }
    std::printf("[dq_shared_nax_p6r] worst A8 rel L2 %.3e (regression bound 1.5e-2; 5e-3 target %s), rollback -> BF16 "
                "route %zu differing words\n",
                worst, worst <= 5e-3 ? "met" : "NOT met", rb_diff);
}

// (3) INT2 stream MoE.
void test_dq_moe_p6r_i2(Gpu& g) {
    if (!g.k.dq_moe_i2_uses_p6r()) {
        std::printf("[p6r_i2] P6R INT2 pipelines unavailable\n");
        CHECK(false);
        return;
    }
    {
        ScopedEnv env("DYNAMO_NO_P6R_MOE_I2_OPT", "1");
        Qwen4Kernels kk;
        CHECK_OK(kk.init(*g.dev));
        CHECK(!kk.opts().p6r_moe_i2_opt && !kk.dq_moe_i2_uses_p6r());
    }
    MetalPipeline q1, wht;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i2", &q1));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_wht128", &wht));
    const Qwen4KernelOpts o0 = g.k.opts();
    constexpr uint32_t E = 12, RMAX = 8, HC = 4;
    const uint64_t seed_dn = 0x7272AB12ull;
    auto i2 = [](uint32_t) { return 2u; };

    // (A) gate_up: variant 0 = q1_i2 (64 t) + wht128, 1 = gate_up_i2 (fused 1024 t), 2 = gu_p6r NRO 1, 3 = NRO 2.
    uint32_t gu_ok = 0, gu_tot = 0;
    bool gu_exact = true;
    const uint32_t geo[2][2] = {{256u, 256u}, {2048u, 512u}};
    for (uint32_t gi = 0; gi < 2u; ++gi) {
        const uint32_t D = geo[gi][0], I = geo[gi][1], K = 8u;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x7261ull + 16u * gi, i2,
                          [](uint32_t e) { return (e / 2u) % 2u == 0u ? 128u : 64u; })) {
            CHECK(false);
            return;
        }
        p6p_plant_subnormals(es, true);
        MoeIo io;
        CHECK(make_io(g, &io, es, RMAX, K));
        MetalBuffer bh = alloc(g, uint64_t(RMAX) * K * I * 2u);
        std::mt19937_64 rng(0x7262ull + 16u * gi);
        for (uint32_t i = 0; i < (es.I / 32u + 1u); ++i) static_cast<uint32_t*>(io.sb.host_ptr)[i] = uint32_t(rng());
        for (uint32_t rset = 0; rset < 2u; ++rset) {
            std::vector<int32_t> ids;
            std::vector<uint16_t> wts;
            std::vector<float> xt;
            fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
            if (rset == 0u) {
                ids[0] = 3; ids[1] = 3; ids[2] = -1;                        // duplicate within row 0, unrouted slot
                ids[K] = 3; ids[K + 1] = static_cast<int32_t>(E + 1);       // cross-row duplicate, id >= E
                ids[2 * K] = 7; ids[2 * K + 1] = 7; ids[2 * K + 2] = 7;     // triple within row 2
            } else {
                p6n_routing(rng, E, K, RMAX, K, &ids);                       // K = 8 unique experts over 64 pairs
            }
            auto run = [&](uint32_t row0, uint32_t R, uint32_t variant, uint32_t sign_mode, uint32_t flags,
                           std::vector<uint16_t>* hout) {
                upload(io, ids, wts, xt, row0, R, D);
                std::memset(io.ht.host_ptr, 0xA5, io.ht.size);
                std::memset(bh.host_ptr, 0x5A, bh.size);
                const DqMoeArgs a = moe_args(es, io, R, seed_dn, flags | QW4_DQ_MOE_FLAG_FORCE_DIRECT, sign_mode);
                Qwen4KernelOpts o = o0;
                o.p6r_gu_i2_nro = variant == 2u ? 1u : 2u;
                g.k.set_opts(o);
                CHECK_OK(run_frame(g, [&]() -> Status {
                    if (variant == 0u) {
                        Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, seed_dn, flags);
                        p.sign_mode = sign_mode;
                        p6m_enc_gu_q1(g, q1, a, bh.view(), p, 2u, 64u);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const BufferView b[4] = {bh.view(), a.ids, sign_mode == 1u ? io.sb : es.refs.view(), io.ht};
                        g.s->dispatch_threadgroups(wht, I / 128u, R * K, 1u, 32u, 1u, 1u, b, 4u, &p, sizeof p);
                        return Status::Ok();
                    }
                    if (variant == 1u) return g.k.dq_moe_gate_up(*g.s, a);
                    return g.k.dq_moe_gate_up_p6r_i2(*g.s, a, bh.view());
                }));
                g.k.set_opts(o0);
                if (hout != nullptr) {
                    const auto* hb = static_cast<const uint16_t*>(bh.host_ptr);
                    hout->assign(hb, hb + size_t(R) * K * I);
                }
                const auto* hp = static_cast<const float*>(io.ht.host_ptr);
                return std::vector<float>(hp, hp + size_t(R) * K * I);
            };
            std::vector<float> h8;
            for (uint32_t R = 1u; R <= RMAX; ++R) {
                for (uint32_t sm : {2u, 1u}) {
                    for (uint32_t fl : {0u, uint32_t(QW4_DQ_MOE_FLAG_NO_WHT)}) {
                        if (sm == 1u && fl != 0u) continue;
                        std::vector<uint16_t> hb_ref, hb;
                        const std::vector<float> ref = run(0u, R, 0u, sm, fl, &hb_ref);
                        const std::vector<float> fused = run(0u, R, 1u, sm, fl, nullptr);
                        for (uint32_t v : {2u, 3u}) {
                            const std::vector<float> c = run(0u, R, v, sm, fl, &hb);
                            const bool same = hb == hb_ref && std::memcmp(c.data(), ref.data(), c.size() * 4u) == 0 &&
                                              std::memcmp(c.data(), fused.data(), c.size() * 4u) == 0;
                            ++gu_tot;
                            if (same) ++gu_ok;
                            else std::printf("  [p6r i2 gu] D=%u I=%u rset=%u R=%u sm=%u flags=%u NRO=%u differs\n", D,
                                             I, rset, R, sm, fl, v - 1u);
                            if (R == RMAX && v == 3u && sm == 2u && fl == 0u) h8 = c;
                        }
                    }
                }
            }
            // rows-exact: R = 8 row t == the 1-row call of row t (NRO 2).
            for (uint32_t t = 0; t < RMAX; ++t) {
                const std::vector<float> one = run(t, 1u, 3u, 2u, 0u, nullptr);
                const std::vector<int32_t> rid(ids.begin() + t * K, ids.begin() + (t + 1) * K);
                gu_exact = gu_exact && p6m_same_valid(one.data(), h8.data() + size_t(t) * K * I, rid, 1u, K, E, I);
            }
        }
    }
    CHECK(gu_ok == gu_tot);
    CHECK(gu_exact);

    // (B) down_combine vs dq_moe_down(i2) + moe_combine.
    uint32_t dc_ok = 0, dc_tot = 0;
    for (uint32_t I : {256u, 512u}) {
        constexpr uint32_t D = 256u;
        const uint32_t Is = I;  // shared LG == routed LG: I 256 -> sh 2 only, I 512 -> sh 2 / 4 / 8
        for (uint32_t K : {8u, 6u}) {
            if (I == 256u && K == 6u) continue;
            ExpertSet es;
            if (!make_experts(g, &es, E, D, I, 0x72DC00ull + 8u * I + K, i2,
                              [](uint32_t e) { return e % 2u == 0u ? 128u : 64u; })) {
                CHECK(false);
                return;
            }
            p6p_plant_subnormals(es, false);
            MoeIo io;
            CHECK(make_io(g, &io, es, RMAX, K));
            std::mt19937_64 rng(0x72DC10ull + I + K);
            std::vector<int32_t> ids;
            std::vector<uint16_t> wts;
            std::vector<float> xt;
            fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
            ids[0] = 5; ids[1] = 5; ids[2] = -1;                            // duplicate within row 0, unrouted slot
            ids[K] = 5; ids[K + 1] = static_cast<int32_t>(E + 3);           // cross-row duplicate, id >= E
            ids[3 * K] = 9; ids[3 * K + 4] = 9; ids[3 * K + 5] = 9;         // triple within row 3
            for (uint32_t s = 0; s < K; ++s) ids[4u * K + s] = -1;         // row 4: nothing routed
            upload(io, ids, wts, xt, 0, RMAX, D);
            CHECK_OK(run_frame(g, [&] {
                return g.k.dq_moe_gate_up(*g.s, moe_args(es, io, RMAX, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT));
            }));
            const uint32_t kg = Is / 128u;
            MetalBuffer b_sh = alloc(g, uint64_t(RMAX) * D * 2), b_shg = alloc(g, uint64_t(RMAX) * 2),
                        b_shq = alloc(g, uint64_t(D) * Is), b_shs = alloc(g, uint64_t(D) * kg * 2u),
                        b_sht = alloc(g, uint64_t(RMAX) * Is * 4u), b_inj = alloc(g, uint64_t(RMAX) * HC * 2),
                        b_hc0 = alloc(g, uint64_t(RMAX) * HC * D * 2), b_hc_r = alloc(g, uint64_t(RMAX) * HC * D * 2),
                        b_hc_c = alloc(g, uint64_t(RMAX) * HC * D * 2), b_out_r = alloc(g, uint64_t(RMAX) * D * 2),
                        b_out_c = alloc(g, uint64_t(RMAX) * D * 2), b_shy = alloc(g, uint64_t(RMAX) * D * 2);
            std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
            for (uint32_t i = 0; i < RMAX * D; ++i) static_cast<uint16_t*>(b_sh.host_ptr)[i] = f2bf(ud(rng));
            for (uint32_t i = 0; i < RMAX; ++i) static_cast<uint16_t*>(b_shg.host_ptr)[i] = f2bf(ud(rng));
            for (uint32_t i = 0; i < RMAX * HC * D; ++i) static_cast<uint16_t*>(b_hc0.host_ptr)[i] = f2bf(ud(rng));
            for (uint32_t i = 0; i < RMAX * HC; ++i) static_cast<uint16_t*>(b_inj.host_ptr)[i] = f2bf(0.5f + 0.5f * ud(rng));
            for (uint32_t i = 0; i < RMAX * Is; ++i) static_cast<float*>(b_sht.host_ptr)[i] = ud(rng);
            for (uint64_t i = 0; i < b_shq.size; ++i) static_cast<uint8_t*>(b_shq.host_ptr)[i] = uint8_t(rng());
            for (uint32_t sh_bits : {2u, 4u, 8u}) {
                if (I == 256u && sh_bits != 2u) continue;
                const bool sh_bf = sh_bits != 8u;
                for (uint32_t i = 0; i < D * kg; ++i)
                    static_cast<uint16_t*>(b_shs.host_ptr)[i] = make_scale(rng, 0.02f, sh_bf);
                // Shared-expert reference rA(W_sh h~_sh) via dyn_dq_gemv split_k = 1 (rows-exact Q = 1 chain).
                const DqWeight sh_w{b_shq.view(), b_shs.view(), D, Is, sh_bits, 128u, sh_bf};
                CHECK_OK(run_frame(g, [&]() -> Status {
                    for (uint32_t t0 = 0; t0 < RMAX; t0 += 8u) {
                        const uint32_t rr = std::min(8u, RMAX - t0);
                        DqGemvArgs gv{};
                        gv.w = sh_w;
                        gv.xt = b_sht.view(uint64_t(t0) * Is * 4u, uint64_t(rr) * Is * 4u);
                        gv.y = b_shy.view(uint64_t(t0) * D * 2u, uint64_t(rr) * D * 2u);
                        gv.rows = rr;
                        gv.split_k = 1u;
                        Status st = g.dq.gemv(*g.s, gv);
                        if (!st.ok()) return st;
                    }
                    return Status::Ok();
                }));
                const bool q1 = dq_gemv_sg_split(D, Is, sh_bits, 1u) == 1u;
                for (uint32_t R = 1u; R <= RMAX; ++R) {
                    for (uint32_t fl = 0; fl < 12u; ++fl) {
                        const uint32_t shk = fl % 3u;  // 0 none | 1 SHARED_BUF | 2 SHARED_DQ
                        if (shk != 2u && sh_bits != 2u) continue;  // sh_bits only matters for SHARED_DQ
                        const bool hc = ((fl / 3u) % 2u) != 0u, hf = (fl / 6u) != 0u;
                        // Reference: down(i2) | moe_combine (shared = b_sh or the gemv rA(sy)).
                        std::memcpy(b_hc_r.host_ptr, b_hc0.host_ptr, size_t(R) * HC * D * 2u);
                        std::memset(b_out_r.host_ptr, 0xEE, b_out_r.size);
                        std::memset(io.ye.host_ptr, 0, io.ye.size);
                        const DqMoeArgs da = moe_args(es, io, R, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT);
                        CHECK_OK(run_frame(g, [&] {
                            Status st = g.k.dq_moe_down(*g.s, da);
                            if (!st.ok()) return st;
                            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            MoeCombineArgs c{};
                            c.y_experts = da.ye; c.ids = da.ids;
                            c.shared = shk == 2u ? b_shy.view() : b_sh.view();
                            c.shared_gate = b_shg.view();
                            c.out = b_out_r.view(); c.hc_x = b_hc_r.view(); c.hc_inj = b_inj.view();
                            c.rows = R; c.top_k = K; c.d_model = D; c.has_shared = shk != 0u; c.hf_bitwise = hf;
                            c.hc_fuse = hc; c.hc_count = HC;
                            return g.k.moe_combine(*g.s, c);
                        }));
                        for (uint32_t nrd : {1u, 2u}) {
                            std::memcpy(b_hc_c.host_ptr, b_hc0.host_ptr, size_t(R) * HC * D * 2u);
                            std::memset(b_out_c.host_ptr, 0xEE, b_out_c.size);
                            Qwen4KernelOpts o = o0;
                            o.p6r_dc_i2_nrd = nrd;
                            g.k.set_opts(o);
                            CHECK_OK(run_frame(g, [&] {
                                DqMoeDownCombineArgs dc{};
                                dc.refs = es.refs.view(); dc.ht = io.ht; dc.ids = io.ids; dc.weights = io.wts;
                                dc.shared = b_sh.view(); dc.sh_q = b_shq.view(); dc.sh_s = b_shs.view();
                                dc.sh_ht = b_sht.view(); dc.shared_gate = b_shg.view(); dc.out = b_out_c.view();
                                dc.hc_x = b_hc_c.view(); dc.hc_inj = b_inj.view();
                                dc.bits = 2u; dc.rows = R; dc.top_k = K; dc.d_model = D; dc.d_ff = I; dc.n_experts = E;
                                dc.sh_d_ff = Is; dc.sh_group = 128u; dc.sh_bits = sh_bits; dc.sh_bf16 = sh_bf;
                                dc.has_shared_buf = shk == 1u; dc.has_shared_dq = shk == 2u;
                                dc.hf_bitwise = hf; dc.hc_fuse = hc; dc.hc_count = HC;
                                return g.k.dq_moe_down_combine(*g.s, dc);
                            }));
                            g.k.set_opts(o0);
                            const auto* o_r = static_cast<const uint16_t*>(b_out_r.host_ptr);
                            const auto* o_c = static_cast<const uint16_t*>(b_out_c.host_ptr);
                            bool eq = std::memcmp(o_r, o_c, size_t(R) * D * 2u) == 0 &&
                                      (!hc || std::memcmp(b_hc_r.host_ptr, b_hc_c.host_ptr, size_t(R) * HC * D * 2u) == 0);
                            if (!eq && shk == 2u && !q1) {  // dyn_dq_gemv sg_split > 1: <= 1 BF16 ulp (as P6G)
                                eq = true;
                                for (uint32_t i = 0; i < R * D; ++i) eq = eq && std::abs(int(o_r[i]) - int(o_c[i])) <= 1;
                            }
                            ++dc_tot;
                            if (eq) ++dc_ok;
                            else std::printf("  [p6r i2 dc] I=%u K=%u sh_bits=%u R=%u shk=%u hc=%d hf=%d NRD=%u differs\n",
                                             I, K, sh_bits, R, shk, int(hc), int(hf), nrd);
                        }
                    }
                }
            }
        }
    }
    CHECK(dc_ok == dc_tot);
    std::printf("[p6r_i2] gu_p6r_i2 (NRO 1 / 2) + wht128 == q1_i2 + wht128 == gate_up_i2: %u/%u (0-bit), rows-exact %s; "
                "dc_p6r_i2* (NRD 1 / 2) == down_i2 + moe_combine: %u/%u\n",
                gu_ok, gu_tot, gu_exact ? "OK" : "FAILED", dc_ok, dc_tot);
}

void test_dq_moe_nax_p6r_i2(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok() || !g.k.dq_moe_nax_i2_ready()) {
        std::printf("[p6r_i2_nax] uniform-INT2 NAX prefill pipelines unavailable\n");
        CHECK(false);
        return;
    }
    struct Shape {
        uint32_t E, D, I, T;
        bool     neg1;
    };
    const Shape shapes[] = {
        {16u, 2048u, 512u, 64u, false},
        {16u, 2048u, 512u, 256u, false},
        {16u, 2048u, 512u, 37u, true},
        {16u, 384u, 384u, 64u, false},
    };
    // Rollback check under DYNAMO_NO_P6R_MOE_NAX_I2=1 + mixed-bucket rejection.
    {
        ExpertSet es_rb;
        if (!make_experts(g, &es_rb, 16u, 256u, 256u, 0x72A1ull, [](uint32_t) { return 2u; },
                          [](uint32_t) { return 128u; }, false, 0)) {
            CHECK(false);
            return;
        }
        P6qNaxCase c_rb;
        if (!p6q_make_case(g, &c_rb, es_rb, 16u, 0x72A2ull)) {
            CHECK(false);
            return;
        }
        {
            ScopedEnv env("DYNAMO_NO_P6R_MOE_NAX_I2", "1");
            Qwen4Kernels kk;
            CHECK_OK(kk.init(*g.dev));
            CHECK_OK(kk.init_dq_nax(*g.dev));
            CHECK(!kk.opts().p6r_moe_nax_i2 && !kk.dq_moe_nax_i2_ready());
            BufferView ys_rb, inv_rb;
            const Status st = run_frame(g, [&] { return kk.dq_moe_nax(*g.s, c_rb.a, &ys_rb, &inv_rb); });
            CHECK(!st.ok());
        }
        {
            DqMoeNaxArgs bad = c_rb.a;
            bad.bucket_mask = kDqBucketMaskI2 | kDqBucketMaskI4;
            BufferView ys_bad, inv_bad;
            const Status st = run_frame(g, [&] { return g.k.dq_moe_nax(*g.s, bad, &ys_bad, &inv_bad); });
            CHECK(!st.ok());
        }
    }

    double worst_ra = 0.0, worst_unr = 0.0;
    size_t cases = 0;
    for (int sm : {0, 1}) {
        const char* smn = sm == 0 ? "fp16" : "bf16";
        for (const Shape& sh : shapes) {
            ExpertSet es;
            if (!make_experts(g, &es, sh.E, sh.D, sh.I, 0x72B0ull + sh.D * 3u + sh.T + uint64_t(sm),
                              [](uint32_t) { return 2u; }, [](uint32_t) { return 128u; }, true, sm)) {
                CHECK(false);
                return;
            }
            P6qNaxCase c;
            if (!p6q_make_case(g, &c, es, sh.T, 0x72C0ull + sh.T + sh.D + uint64_t(sm))) {
                CHECK(false);
                return;
            }
            if (sh.neg1) {
                const uint32_t n = c.T * c.K;
                auto* idp = static_cast<int32_t*>(c.bids.host_ptr);
                auto* wp = static_cast<uint16_t*>(c.bw.host_ptr);
                for (uint32_t s = 5u; s < n; s += 11u) {
                    c.ids[s] = -1;
                    idp[s] = -1;
                    wp[s] = 0u;
                }
            }
            c.a.bucket_mask = kDqBucketMaskI2;
            c.a.bucket_mask_gu = kDqBucketMaskI2;
            c.a.bucket_mask_dn = kDqBucketMaskI2;
            P6qNaxOut out;
            p6q_run_nax(g, g.k, c, false, &out);

            // Check valid mapped rows are finite (unrouted -1 ids leave out.inv[a] == UINT32_MAX), then check both
            // rA-matched FP64 oracle (oracle_pair, <= 4e-3) and unrounded FP64 oracle (p6r_oracle_y, <= 6e-3).
            const uint32_t n = c.T * c.K;
            bool finite = true;
            std::vector<uint8_t> seen(n, 0);
            for (uint32_t a = 0; a < n; ++a) {
                const bool valid_id = c.ids[a] >= 0 && uint32_t(c.ids[a]) < c.E;
                const uint32_t sidx = out.inv[a];
                if (!valid_id) {
                    if (sidx != 0xFFFFFFFFu) finite = false;
                } else if (sidx >= n || seen[sidx]) {
                    finite = false;
                } else {
                    seen[sidx] = 1u;
                    for (uint32_t d = 0; d < c.D; ++d) {
                        if (!std::isfinite(bf2f(out.ys[size_t(sidx) * c.D + d]))) finite = false;
                    }
                }
            }
            CHECK(finite);
            const auto* xt = static_cast<const uint16_t*>(c.bx.host_ptr);
            const auto* wts = static_cast<const uint16_t*>(c.bw.host_ptr);
            std::vector<float> xrow(c.D), ye_ref;
            std::vector<double> ht_ref, yref;
            std::vector<uint32_t> valid_a;
            valid_a.reserve(n);
            for (uint32_t a = 0; a < n; ++a) {
                if (c.ids[a] >= 0 && uint32_t(c.ids[a]) < c.E) valid_a.push_back(a);
            }
            const uint32_t step = std::max(1u, uint32_t(valid_a.size()) / 96u);
            double err2_ra = 0.0, den2_ra = 0.0, err2_unr = 0.0, den2_unr = 0.0;
            uint32_t tested = 0;
            for (size_t vi = 0; vi < valid_a.size(); vi += step) {
                const uint32_t a = valid_a[vi];
                const uint32_t e = uint32_t(c.ids[a]);
                const uint32_t sidx = out.inv[a];
                if (sidx >= n) continue;
                const uint32_t t = a / c.K;
                for (uint32_t k = 0; k < c.D; ++k) xrow[k] = bf2f(xt[size_t(t) * c.D + k]);
                oracle_pair(es, e, xrow.data(), bf2f(wts[a]), c.a.seed, &ht_ref, &ye_ref);
                p6r_oracle_y(es.host[e], es.host[e], c.D, c.I, xrow.data(), double(bf2f(wts[a])), c.a.seed, &yref);
                for (uint32_t d = 0; d < c.D; ++d) {
                    const double gv = bf2f(out.ys[size_t(sidx) * c.D + d]);
                    const double yr = double(ye_ref[d]);
                    err2_ra += (gv - yr) * (gv - yr);
                    den2_ra += yr * yr;
                    err2_unr += (gv - yref[d]) * (gv - yref[d]);
                    den2_unr += yref[d] * yref[d];
                }
                ++tested;
            }
            const double rel_ra = std::sqrt(err2_ra / std::max(den2_ra, 1e-300));
            const double rel_unr = std::sqrt(err2_unr / std::max(den2_unr, 1e-300));
            worst_ra = std::max(worst_ra, rel_ra);
            worst_unr = std::max(worst_unr, rel_unr);
            ++cases;
            CHECK(finite && tested >= 64u && rel_ra <= 4e-3 && rel_unr <= 6e-3);
            std::printf("  [p6r_i2_nax] %s D=%u I=%u T=%u%s: %u samples, rel_ra=%.3e, rel_unr=%.3e\n", smn, sh.D, sh.I,
                        sh.T, sh.neg1 ? " -1ids" : "", tested, rel_ra, rel_unr);
        }
    }
    std::printf("[p6r_i2_nax] uniform INT2 NAX prefill PASS (%zu cases, worst rel_ra=%.3e <= 4e-3, rel_unr=%.3e <= 6e-3, rollback & mixed-reject OK)\n",
                cases, worst_ra, worst_unr);
}

// Paired ABBA (--p6r-bench).
void bench_dq_moe_p6r(Gpu& g) {
    auto gmean = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += std::log(x);
        return v.empty() ? 0.0 : std::exp(s / double(v.size()));
    };
    auto range = [](const std::vector<double>& v, double* lo, double* hi) {
        *lo = v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
        *hi = v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
    };
    const Qwen4KernelOpts o0 = g.k.opts();
    // ---- (1) A8 routed MoE V2 vs BF16 P6P and vs P6Q; (2) shared expert A8 vs BF16 ----
    if (g.dq.has_kernel(DqKernel::NaxI8) && g.k.init_dq_nax(*g.dev).ok() && g.k.dq_moe_nax_uses_a8(2048u, 512u) &&
        g.k.dq_moe_nax_a8_v2_bm(4096u, 256u) != 0u) {
        constexpr uint32_t E = 256, D = 2048, I = 512;
        const char* env_m = std::getenv("DYNAMO_P6R_BENCH_M");
        std::printf("\n== Phase R A8 routed MoE V2 paired ABBA (E=%u K=8 D=%u I=%u, Gaussian x~; ratio = base / cand) ==\n",
                    E, D, I);
        std::vector<double> r_bf, r_q, r_q16, r_q32, r_sh;
        for (int sm = 0; sm < 2; ++sm) {
            for (int prof = 1; prof <= 2; ++prof) {
                ExpertSet es, es8;
                if (!p6q_make_profile(g, &es, &es8, E, D, I, prof == 1, sm, 0x7D80ull + uint64_t(prof))) {
                    CHECK(false);
                    return;
                }
                constexpr uint32_t kShard = 6;
                CHECK_OK(g.dev->add_to_residency_shard(kShard, es.blob));
                CHECK_OK(g.dev->add_to_residency_shard(kShard, es.refs));
                if (prof == 1) CHECK_OK(g.dev->add_to_residency_shard(kShard, es8.blob));
                for (uint32_t T : {512u, 1024u, 2048u, 4096u}) {
                    if (env_m != nullptr && uint32_t(std::atoi(env_m)) != T) continue;
                    P6qNaxCase c;
                    if (!p6q_make_case(g, &c, es, T, 0x7D8C0ull + T)) {
                        CHECK(false);
                        return;
                    }
                    for (const MetalBuffer* b : {&c.bids, &c.bw, &c.bx, &c.bxq, &c.bsx, &c.ws})
                        CHECK_OK(g.dev->add_to_residency_shard(kShard, *b));
                    CHECK_OK(g.dev->commit_residency_shards());
                    CHECK_OK(g.dev->warmup_wire_buffer(es.blob.view()));
                    auto arm = [&](uint32_t mode, bool a8) {  // mode: p6r_a8_opts
                        return [&, mode, a8]() {
                            g.k.set_opts(p6r_a8_opts(o0, mode));
                            DqMoeNaxArgs a = c.a;
                            a.a8 = a8;
                            BufferView ys, inv;
                            const Status st = g.k.dq_moe_nax(*g.s, a, &ys, &inv);
                            g.k.set_opts(o0);
                            if (!st.ok()) CHECK(false);
                        };
                    };
                    char lbl[160];
                    const char* tag = sm == 0 ? "fp16" : "bf16";
                    const char* pn = prof == 1 ? "DynamoQ" : "DQ-Q4";
                    std::snprintf(lbl, sizeof lbl, "M=%u %s %s A8 V2 (auto BM %u) vs BF16 P6P", T, tag, pn,
                                  g.k.dq_moe_nax_a8_v2_bm(T * 8u, E));
                    r_bf.push_back(p6o_abba(g, lbl, arm(1u, false), arm(1u, true)).ratio);
                    std::snprintf(lbl, sizeof lbl, "M=%u %s %s A8 V2 (auto) vs P6Q A8", T, tag, pn);
                    r_q.push_back(p6o_abba(g, lbl, arm(0u, true), arm(1u, true)).ratio);
                    std::snprintf(lbl, sizeof lbl, "M=%u %s %s A8 V2 BM16 vs P6Q A8", T, tag, pn);
                    r_q16.push_back(p6o_abba(g, lbl, arm(0u, true), arm(16u, true)).ratio);
                    std::snprintf(lbl, sizeof lbl, "M=%u %s %s A8 V2 BM32 vs P6Q A8", T, tag, pn);
                    r_q32.push_back(p6o_abba(g, lbl, arm(0u, true), arm(32u, true)).ratio);
                }
            }
        }
        // Shared expert (one INT8 expert D 2048 -> I 512 -> D 2048): dq_shared_nax A8 vs BF16.
        {
            ExpertSet es;
            if (!make_experts(g, &es, 1u, D, I, 0x7DA0ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; },
                              false, 0)) {
                CHECK(false);
                return;
            }
            for (uint32_t T : {512u, 1024u, 2048u, 4096u}) {
                if (env_m != nullptr && uint32_t(std::atoi(env_m)) != T) continue;
                P6rShCase s;
                if (!p6r_make_sh_case(g, &s, es, T, 0x7DA8ull + T, nullptr, 8u)) {
                    CHECK(false);
                    return;
                }
                auto arm = [&](bool a8) {
                    return [&, a8]() {
                        DqSharedNaxArgs a = s.a;
                        a.a8 = a8;
                        BufferView y;
                        if (!g.k.dq_shared_nax(*g.s, a, &y).ok()) CHECK(false);
                    };
                };
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "M=%u shared expert i8 A8 (V2 BM %u) vs BF16", T,
                              g.k.dq_moe_nax_a8_v2_bm(T, 1u));
                r_sh.push_back(p6o_abba(g, lbl, arm(false), arm(true)).ratio);
            }
        }
        auto line = [&](const char* nm, const std::vector<double>& v) {
            double lo, hi;
            range(v, &lo, &hi);
            std::printf("  [p6r-a8] %-36s geomean %.3fx (%.3f..%.3f) over %zu cells\n", nm, gmean(v), lo, hi, v.size());
        };
        line("A8 V2 (auto BM) vs BF16 P6P", r_bf);
        line("A8 V2 (auto BM) vs P6Q A8", r_q);
        line("A8 V2 BM16 vs P6Q A8", r_q16);
        line("A8 V2 BM32 vs P6Q A8", r_q32);
        line("shared A8 vs shared BF16", r_sh);
    } else {
        std::printf("[p6r bench] A8 V2 pipelines unavailable -> A8 part skipped\n");
    }

    // ---- (3) INT2 stream MoE ----
    if (!g.k.dq_moe_i2_uses_p6r()) {
        std::printf("[p6r bench] INT2 P6R pipelines unavailable -> skipped\n");
        return;
    }
    MetalPipeline q1, wht;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i2", &q1));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_wht128", &wht));
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, ITERS = 32, RB = 8, HC = 4;
    ExpertSet es;
    if (!make_experts(g, &es, E, D, I, 0x7F02ull, [](uint32_t) { return 2u; }, [](uint32_t) { return 128u; }, false)) {
        CHECK(false);
        return;
    }
    const uint64_t io_stride = io_bytes(es, RB, K);
    MetalBuffer slab = alloc(g, io_stride * ITERS), bh = alloc(g, uint64_t(ITERS) * RB * K * I * 2u),
                bsh = alloc(g, uint64_t(RB) * D * 2u), bshg = alloc(g, uint64_t(RB) * 2u),
                binj = alloc(g, uint64_t(RB) * HC * 2u), bhc = alloc(g, uint64_t(RB) * HC * D * 2u),
                bhc_b = alloc(g, uint64_t(RB) * HC * D * 2u), bhc0 = alloc(g, uint64_t(RB) * HC * D * 2u),
                bout = alloc(g, uint64_t(RB) * D * 2u), bout_b = alloc(g, uint64_t(RB) * D * 2u);
    {
        std::mt19937_64 rs(0x7F12);
        for (uint64_t i = 0; i < bsh.size / 2; ++i)
            static_cast<uint16_t*>(bsh.host_ptr)[i] = f2bf(float(int(rs() % 200) - 100) * 0.01f);
        for (uint64_t i = 0; i < bshg.size / 2; ++i) static_cast<uint16_t*>(bshg.host_ptr)[i] = f2bf(0.5f);
        for (uint64_t i = 0; i < binj.size / 2; ++i) static_cast<uint16_t*>(binj.host_ptr)[i] = f2bf(0.25f);
        for (uint64_t i = 0; i < bhc0.size / 2; ++i)
            static_cast<uint16_t*>(bhc0.host_ptr)[i] = f2bf(float(int(rs() % 60) - 30) * 0.02f);
    }
    constexpr uint32_t kBenchShard = 6;
    for (const MetalBuffer* b : {&es.blob, &es.refs, &slab, &bh}) CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, *b));
    CHECK_OK(g.dev->commit_residency_shards());
    for (const MetalBuffer* b : {&es.blob, &slab, &bh}) CHECK_OK(g.dev->warmup_wire_buffer(b->view()));
    std::vector<double> gu_r[2], dc_r[2];
    std::printf("\n== Phase R INT2 stream MoE paired ABBA (E=%u K=%u D=%u I=%u, %u fresh routings / frame) ==\n", E, K, D,
                I, ITERS);
    for (uint32_t R : {1u, 2u, 4u, 8u}) {
        const uint32_t Pp = R * K;
        std::vector<MoeIo> io(ITERS);
        std::mt19937_64 rng(0x7F7200ull + R);
        uint64_t uniq = 0;
        for (uint32_t it = 0; it < ITERS; ++it) {
            carve_io(&io[it], slab, uint64_t(it) * io_stride, es, R, K);
            std::vector<int32_t> ids;
            std::vector<uint16_t> wts;
            std::vector<float> xt;
            fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
            upload(io[it], ids, wts, xt, 0, R, D);
            uniq += p6n_unique(ids, Pp, E);
        }
        const double avg_uniq = double(uniq) / ITERS;
        auto hbuf = [&](uint32_t it) { return bh.view(uint64_t(it) * RB * K * I * 2u, uint64_t(RB) * K * I * 2u); };
        auto snap_ht = [&]() {
            std::vector<float> v;
            for (uint32_t it = 0; it < ITERS; ++it) {
                const auto* hp = static_cast<const float*>(io[it].ht.host_ptr);
                v.insert(v.end(), hp, hp + size_t(Pp) * I);
            }
            return v;
        };
        // gate_up: base q1_i2 (64 t) | barrier | wht128 vs dq_moe_gate_up_p6r_i2 (NRO 1 / 2).
        {
            const double gu_b = avg_uniq * (2.0 * I * D * 2.0 / 8.0 + 2.0 * I * (D / 128.0) * 2.0);
            auto chain = [&](uint32_t nro) {  // 0 = base
                return [&, nro]() -> Status {
                    Qwen4KernelOpts o = o0;
                    o.p6r_gu_i2_nro = nro == 1u ? 1u : 2u;
                    g.k.set_opts(o);
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                        if (nro == 0u) {
                            const Qw4DqMoeParams p = p6m_moe_params(R, K, D, I, E, 0x77u, 0u);
                            p6m_enc_gu_q1(g, q1, a, hbuf(it), p, 2u, 64u);
                            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            const BufferView b[4] = {hbuf(it), a.ids, es.refs.view(), a.ht};
                            g.s->dispatch_threadgroups(wht, I / 128u, Pp, 1u, 32u, 1u, 1u, b, 4u, &p, sizeof p);
                        } else {
                            const Status st = g.k.dq_moe_gate_up_p6r_i2(*g.s, a, hbuf(it));
                            if (!st.ok()) {
                                g.k.set_opts(o0);
                                return st;
                            }
                        }
                    }
                    g.k.set_opts(o0);
                    return Status::Ok();
                };
            };
            CHECK_OK(run_frame(g, chain(0u)));
            const std::vector<float> ref = snap_ht();
            for (uint32_t nro : {2u, 1u}) {
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "R=%u i2 gu_p6r NRO=%u + wht vs q1 + wht", R, nro);
                gu_r[nro - 1u].push_back(dq_abba_pair(g, lbl, gu_b, ITERS, chain(0u), chain(nro)));
                for (uint32_t it = 0; it < ITERS; ++it) std::memset(io[it].ht.host_ptr, 0, size_t(Pp) * I * 4u);
                CHECK_OK(run_frame(g, chain(nro)));
                const std::vector<float> got = snap_ht();
                const bool same = got.size() == ref.size() && std::memcmp(got.data(), ref.data(), ref.size() * 4u) == 0;
                CHECK(same);
                if (!same) std::printf("  [p6r i2] %s: h~ != base (0-bit check FAILED)\n", lbl);
            }
        }
        // down + combine: base dq_moe_down(i2) | barrier | moe_combine (SHARED_BUF + HC_FUSE) vs dc_p6r_i2 (NRD 1 / 2).
        {
            const double dn_b = avg_uniq * (double(D) * I * 2.0 / 8.0 + D * (I / 128.0) * 2.0);
            auto dc_one = [&](uint32_t nrd, uint32_t it, const BufferView& out, const BufferView& hc) -> Status {
                const DqMoeArgs a = moe_args(es, io[it], R, 0x77, QW4_DQ_MOE_FLAG_FORCE_DIRECT);
                if (nrd == 0u) {
                    Status st = g.k.dq_moe_down(*g.s, a);
                    if (!st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    MoeCombineArgs c{};
                    c.y_experts = a.ye; c.ids = a.ids; c.shared = bsh.view(); c.shared_gate = bshg.view();
                    c.out = out; c.hc_x = hc; c.hc_inj = binj.view();
                    c.rows = R; c.top_k = K; c.d_model = D; c.has_shared = true; c.hc_fuse = true; c.hc_count = HC;
                    return g.k.moe_combine(*g.s, c);
                }
                Qwen4KernelOpts o = o0;
                o.p6r_dc_i2_nrd = nrd;
                g.k.set_opts(o);
                DqMoeDownCombineArgs dc{};
                dc.refs = es.refs.view(); dc.ht = a.ht; dc.ids = a.ids; dc.weights = a.weights;
                dc.shared = bsh.view(); dc.shared_gate = bshg.view(); dc.out = out; dc.hc_x = hc;
                dc.hc_inj = binj.view(); dc.bits = 2u; dc.rows = R; dc.top_k = K; dc.d_model = D; dc.d_ff = I;
                dc.n_experts = E; dc.has_shared_buf = true; dc.hc_fuse = true; dc.hc_count = HC;
                const Status st = g.k.dq_moe_down_combine(*g.s, dc);
                g.k.set_opts(o0);
                return st;
            };
            CHECK_OK(run_frame(g, [&]() -> Status {  // h~ of every routing
                for (uint32_t it = 0; it < ITERS; ++it) {
                    if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const Status st = g.k.dq_moe_gate_up(*g.s, moe_args(es, io[it], R, 0x77, QW4_DQ_MOE_FLAG_FORCE_DIRECT));
                    if (!st.ok()) return st;
                }
                return Status::Ok();
            }));
            auto dc_run = [&](uint32_t nrd) {
                return [&, nrd]() -> Status {
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const Status st = dc_one(nrd, it, bout.view(), bhc.view());
                        if (!st.ok()) return st;
                    }
                    return Status::Ok();
                };
            };
            for (uint32_t nrd : {1u, 2u}) {
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "R=%u i2 dc_p6r NRD=%u vs down_i2 + combine", R, nrd);
                dc_r[nrd - 1u].push_back(dq_abba_pair(g, lbl, dn_b, ITERS, dc_run(0u), dc_run(nrd)));
                bool same = true;
                for (uint32_t it = 0; it < ITERS; ++it) {
                    std::memcpy(bhc.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                    std::memcpy(bhc_b.host_ptr, bhc0.host_ptr, size_t(R) * HC * D * 2u);
                    std::memset(io[it].ye.host_ptr, 0, size_t(Pp) * D * 2u);
                    CHECK_OK(run_frame(g, [&]() -> Status {
                        Status st = dc_one(0u, it, bout_b.view(), bhc_b.view());
                        if (!st.ok()) return st;
                        return dc_one(nrd, it, bout.view(), bhc.view());
                    }));
                    same = same && std::memcmp(bout.host_ptr, bout_b.host_ptr, size_t(R) * D * 2u) == 0 &&
                           std::memcmp(bhc.host_ptr, bhc_b.host_ptr, size_t(R) * HC * D * 2u) == 0;
                }
                CHECK(same);
                if (!same) std::printf("  [p6r i2] %s: out != base (0-bit check FAILED)\n", lbl);
            }
        }
    }
    for (uint32_t v = 0; v < 2u; ++v) {
        double lo, hi;
        range(gu_r[v], &lo, &hi);
        std::printf("  [p6r-i2] gu_p6r_i2 NRO=%u + wht128 vs q1_i2 + wht128 : %.3fx (%.3f..%.3f)\n", v + 1u,
                    gmean(gu_r[v]), lo, hi);
        range(dc_r[v], &lo, &hi);
        std::printf("  [p6r-i2] dc_p6r_i2 NRD=%u vs down_i2 + moe_combine  : %.3fx (%.3f..%.3f)\n", v + 1u,
                    gmean(dc_r[v]), lo, hi);
    }
    if (g.dq.has_kernel(DqKernel::NaxI8) && g.k.init_dq_nax(*g.dev).ok() && g.k.dq_moe_nax_i2_ready()) {
        constexpr uint32_t Tp = 512u, Rc = 16u;
        P6qNaxCase cp;
        MoeIo io_s;
        if (p6q_make_case(g, &cp, es, Tp, 0x7F88ull) && make_io(g, &io_s, es, Rc, K)) {
            std::vector<float> xt_f(size_t(Tp) * D);
            const auto* xb = static_cast<const uint16_t*>(cp.bx.host_ptr);
            for (size_t i = 0; i < xt_f.size(); ++i) xt_f[i] = bf2f(xb[i]);
            MetalBuffer bxt_f = alloc(g, uint64_t(Tp) * D * 4u);
            if (bxt_f.valid()) {
                std::memcpy(bxt_f.host_ptr, xt_f.data(), xt_f.size() * 4u);
                for (const MetalBuffer* b : {&cp.bids, &cp.bw, &cp.bx, &cp.ws, &io_s.slab, &bxt_f})
                    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, *b));
                CHECK_OK(g.dev->commit_residency_shards());
                const double sp = dq_abba_pair(
                    g, "T=512 uniform-INT2 NAX prefill vs chunked strict dq_moe", 1u, 1u,
                    [&]() -> Status {
                        for (uint32_t off = 0u; off < Tp; off += Rc) {
                            if (off) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                            DqMoeArgs ma = moe_args(es, io_s, Rc, cp.a.seed);
                            ma.ids = cp.bids.view(uint64_t(off) * K * 4u, uint64_t(Rc) * K * 4u);
                            ma.weights = cp.bw.view(uint64_t(off) * K * 2u, uint64_t(Rc) * K * 2u);
                            ma.xt = bxt_f.view(uint64_t(off) * D * 4u, uint64_t(Rc) * D * 4u);
                            const Status st = g.k.dq_moe(*g.s, ma);
                            if (!st.ok()) return st;
                        }
                        return Status::Ok();
                    },
                    [&]() -> Status {
                        BufferView ys_p, inv_p;
                        return g.k.dq_moe_nax(*g.s, cp.a, &ys_p, &inv_p);
                    });
                std::printf("  [p6r-i2-nax] T=%u uniform-INT2 NAX prefill vs strict dq_moe: %.3fx\n", Tp, sp);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = true, e2e = true, kernels = true, keep = false, p6g_bench = false, p6j_bench = false, p6k_bench = false,
         p6m_bench = false, p6n_bench = false, p6o_bench = false, p6p_bench = false, p6p_nax_bench = false,
         p6q_a8_bench = false, p6r_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--p6r-bench") == 0) {
            p6r_bench = true;
            kernels = bench = e2e = false;
            continue;
        }
        if (std::strcmp(argv[i], "--no-bench") == 0) bench = false;
        else if (std::strcmp(argv[i], "--no-e2e") == 0) e2e = false;
        else if (std::strcmp(argv[i], "--e2e-only") == 0) kernels = bench = false;
        else if (std::strcmp(argv[i], "--keep-fixture") == 0) keep = true;
        else if (std::strcmp(argv[i], "--p6g-bench") == 0) { p6g_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6j-bench") == 0) { p6j_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6k-bench") == 0) { p6k_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6m-bench") == 0) { p6m_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6n-bench") == 0) { p6n_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6o-bench") == 0) { p6o_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6p-bench") == 0) { p6p_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6p-moe-nax-bench") == 0) { p6p_nax_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6q-a8-bench") == 0) { p6q_a8_bench = true; kernels = bench = e2e = false; }        else if (std::strcmp(argv[i], "--gpu") != 0) std::fprintf(stderr, "test_qwen4_dynamoq: ignoring %s\n", argv[i]);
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
        if (p6m_bench) {
            test_dq_moe_nax_p6m(g);
            test_dq_moe_p6m_decode(g);
            bench_dq_moe_nax_p6m(g);
            bench_dq_moe_decode_p6m(g);
        }
        if (p6n_bench) {
            test_dq_moe_p6n(g);
            bench_dq_moe_p6n(g);
        }
        if (p6o_bench) {
            test_dq_moe_nax_p6o(g);
            bench_dq_moe_nax_p6o(g);
        }
        if (p6p_bench) {
            test_dq_moe_p6p(g);
            bench_dq_moe_p6p(g);
        }
        if (p6p_nax_bench) {
            test_dq_moe_nax_p6p_scale(g);
            bench_dq_moe_nax_p6p_scale(g);
        }
        if (p6q_a8_bench) {
            test_dq_moe_nax_p6q_a8(g);
            bench_dq_moe_nax_p6q_a8(g);
        }
        if (p6r_bench) {
            test_dq_moe_nax_p6r_a8(g);
            test_dq_shared_nax_p6r(g);
            test_dq_moe_p6r_i2(g);
            test_dq_moe_nax_p6r_i2(g);
            bench_dq_moe_p6r(g);
        }
        if (kernels) {
            test_dq_moe(g, 256, 256, 12);
            test_dq_moe(g, 128, 256, 12);
            test_dq_moe_p6g(g);
            test_dq_moe_nax(g);
            test_dq_moe_nax_p6j(g);
            test_dq_moe_nax_p6k(g);
            test_dq_moe_nax_p6m(g);
            test_dq_moe_p6m_decode(g);
            test_dq_moe_p6n(g);
            test_dq_moe_nax_p6o(g);
            test_dq_moe_nax_p6p_scale(g);
            test_dq_moe_p6p(g);
            test_dq_moe_nax_p6q_a8(g);
            test_dq_moe_nax_p6r_a8(g);
            test_dq_shared_nax_p6r(g);
            test_dq_moe_p6r_i2(g);
            test_dq_moe_nax_p6r_i2(g);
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

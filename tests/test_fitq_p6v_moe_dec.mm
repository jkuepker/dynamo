// tests/test_fitq_p6v_moe_dec.mm — G0 + paired ABBA bench for the Phase V FITQ routed-MoE decode / verify
// (src/kernels/fitq_moe_p6v.{hpp,mm}, shaders/common/dyn_fitq_moe_p6v.metal: gu + dn + cb), lane p6v-fitq-moe-dec.
//
// Geometry: Qwen4-35B-A3B routed experts D = 2048, I = 512, top_k = 8, E = 256 distinct experts carved from one random
// 768 MiB pool (any bit pattern decodes for every code; plain8-sized regions so every code fits).
// Code configs: all 8 codes (t2, t2p5, t3, t3p5, t4, t5, t6, plain8 for every gate_up and down matrix) + a mixed-code
// layer (gate_up / down codes cycling over t3 / t3p5 / t4 / t5 / t6 per expert, offset between the two).
//
// Checks (per config; variants k4 = default, k1 = strict):
//   1. strict : k1 vs the strict per-code dyn_fitq_moe gate_up / down / combine (slot order, R = 8, one slot = -1):
//               0-bit (rel_l2 = 0). k4 vs the same reference reports rel_l2 next to the production chain's own value
//               (moe_decode_fast split_k = 4 vs strict = the BF16 re-association floor) and must equal production 0-bit.
//   2. prod   : k4 in production form (ascending expert order + shared expert + HcWrite) == moe_decode_fast
//               (split_k = 4) + qw4_moe_combine on out AND hc_x, 0-bit.
//   3. rows   : every variant, production form: R = 1 per row (fresh hc_x) == rows of R = 2, 4, 5, 8, 0-bit (out, hc_x).
// Bench (always on; within-process paired ABBA, cycle 0 dropped, 16 dependent layer reps per frame with a different
// routing per rep so expert lines stream from DRAM): baseline = moe_decode_fast (split_k = 4, exact ct masks) +
// dyn_fitq_moe_combine vs p6v gu + dn + cb (same semantics); production form = baseline + qw4_moe_combine (shared +
// HcWrite) vs p6v production form; R = 1, 2, 4, 5, 8 (+ correlated routing at R = 8); k4 vs k1 sweep; stage breakdown.
//
// Expert-grouped verify (FitqMoeP6v::run with opts.grouped, rows >= 2: group + gu_grp + dn_grp + cb):
//   G0 (check): grouped == ungrouped run(), 0-bit on out, hc_x AND the gu / y scratch, every code config (+ cfg 9:
//               gate_up / down codes over t3..plain8, offset => per-stage chunk / single lists diverge) x variant
//               (k4, k1) x routing {uniform (one -1 slot), hot-pool correlated, disjoint, tail (an expert in 16 / 9 / 5 /
//               4 / 3 / 2 / 1 rows => chunk counts 1..4 + multi-chunk experts, one -1 slot)} x R = 2, 4, 8, 12, 16;
//               rows-exact: grouped R = 2, 4, 8, 12, 16 == R = 1 per row, 0-bit.
//   grp (bench): paired ABBA ungrouped vs grouped run() (production form), hot-pool correlated R = 4, 8, 12, 16
//               (P / U ~ 2.2-2.4), disjoint R = 8 (U == P), uniform R = 8, + the group pass alone.
//
// Usage: test_fitq_p6v_moe_dec [path/x.metallib] [check|bench|sweep|grp]. Exit 0 pass, 1 fail, 77 no Metal 4 / NAX.

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "kernels/fitq_kernels.hpp"
#include "kernels/fitq_moe_p6v.hpp"

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace dynamo;

namespace {

// =====================================================================================================================
// Harness
// =====================================================================================================================
int g_checks = 0, g_failures = 0;

bool report(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> stream;
    FitqKernels                         fk;
    FitqMoeP6v                          p6v;
    MetalPipeline                       qw4_combine;
};
Gpu* g_gpu = nullptr;

struct Buf {
    MetalBuffer mb;
    template <typename T> T* as() const { return static_cast<T*>(mb.host_ptr); }
    BufferView view() const { return mb.view(); }
    BufferView from(uint64_t off) const { return mb.view(off); }
};

Buf make_buf(uint64_t bytes) {
    Buf b;
    const Status st = g_gpu->dev->alloc_shared(std::max<uint64_t>(bytes, 16), 256, &b.mb);
    if (!st.ok() || b.mb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_shared(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.mb.host_ptr, 0, size_t(b.mb.size));
    return b;
}

template <typename F> Status run_frame(F&& enc) {
    MetalCommandStream& s = *g_gpu->stream;
    Status st = s.begin_frame();
    if (!st.ok()) return st;
    const Status est = enc(s);
    uint64_t v = 0;
    st = s.commit(&v);
    if (!st.ok()) return st;
    st = s.wait_event(v);
    if (!st.ok()) return st;
    return est;
}

uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void fill_random(void* p, size_t bytes, uint64_t seed) {
    const size_t nw = bytes / 8;
    uint64_t* w = static_cast<uint64_t*>(p);
    const size_t chunk = size_t(1) << 20;
    dispatch_apply((nw + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        const size_t lo = c * chunk, hi = std::min(nw, lo + chunk);
        for (size_t i = lo; i < hi; ++i) w[i] = splitmix(seed ^ (i * 0xD6E8FEB86659FD93ull));
    });
    for (size_t i = nw * 8; i < bytes; ++i) static_cast<uint8_t*>(p)[i] = uint8_t(splitmix(seed + i));
}

float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

struct Rel {
    double num = 0, den = 0, max_abs = 0;
    size_t n = 0, diff = 0, nonfinite = 0;
    void add(double got, double ref) {
        ++n;
        if (!std::isfinite(got)) ++nonfinite;
        const double e = got - ref;
        if (e != 0.0) ++diff;
        max_abs = std::max(max_abs, std::fabs(e));
        num += e * e;
        den += ref * ref;
    }
    double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

Rel rel_bf16(const uint16_t* got, const uint16_t* ref, size_t n) {
    Rel r;
    for (size_t i = 0; i < n; ++i) r.add(bf2f(got[i]), bf2f(ref[i]));
    return r;
}

// =====================================================================================================================
// Fixture: E = 256 experts, D = 2048, I = 512, top_k = 8
// =====================================================================================================================
constexpr uint32_t E = 256, D = 2048, I = 512, TOPK = 8, RMAX = 16, HC = 4;
constexpr uint32_t R0 = 8;  // legacy checks (strict / production / rows) run at R <= 8
constexpr uint32_t NSET = 16;                                   // routing sets (bench rotates through them)
constexpr uint64_t kGuBytesMax = uint64_t(2 * I) * D;          // plain8 gate_up [1024, 2048]
constexpr uint64_t kDnBytesMax = uint64_t(D) * I;              // plain8 down [2048, 512]
constexpr uint64_t kExpertStride = kGuBytesMax + kDnBytesMax;  // 3 MiB
constexpr uint32_t kSrowPerExpert = 2 * I + D;                 // fp16 entries
constexpr uint32_t kOsPerExpert = (2 * I + D) / 8;             // bytes of out_signs (gate_up 128 + down 256)

// Same spec units as tests/test_kernels_fitq.mm (kSpec[].unit).
const double kUnit[8] = {0.0209, 0.0209, 0.02089974470436573, 0.14546477794647217, 0.12019883841276169,
                         0.033017490059137344, 0.036778420209884644, 1.0};
const char* const kCodeName[8] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8"};

struct Fx {
    Buf pool, srow, osig, sdn, sgu, x, xrot, ids, ids_corr, wts, shared, shg, hcx0, hcx, inj;
    Buf refs_gu, refs_dn, h_a, h_b, y, y_b, ws_dec, out_a, out_b, out_c, hcx_a, hcx_b, cat_out, cat_hcx;
    Buf ids_g, gws, gu_g, y_g;  // grouped: generated routing [NSET, RMAX, TOPK], group workspace, 2nd gu / y scratch
    FitqExpertRef hg[E], hd[E];
    uint32_t mask_gu = 0, mask_dn = 0;
};
Fx* g_fx = nullptr;

void fx_init() {
    Fx& f = *g_fx;
    f.pool = make_buf(uint64_t(E) * kExpertStride);
    fill_random(f.pool.as<uint8_t>(), size_t(f.pool.mb.size), 0xF17B6Aull);
    f.srow = make_buf(uint64_t(E) * kSrowPerExpert * 2);
    uint16_t* s = f.srow.as<uint16_t>();
    for (uint64_t i = 0; i < uint64_t(E) * kSrowPerExpert; ++i) {
        const uint64_t h = splitmix(0x5C0ull + i);
        s[i] = uint16_t(((13 + h % 3) << 10) | ((h >> 8) & 1023));  // positive normal in [0.25, 2)
    }
    f.osig = make_buf(uint64_t(E) * kOsPerExpert);
    fill_random(f.osig.as<uint8_t>(), size_t(f.osig.mb.size), 0x51605ull);
    f.sdn = make_buf(uint64_t(E) * I / 8);
    fill_random(f.sdn.as<uint8_t>(), size_t(f.sdn.mb.size), 0xD2ull);
    f.sgu = make_buf(D / 8);
    fill_random(f.sgu.as<uint8_t>(), D / 8, 0x71ull);
    f.x = make_buf(uint64_t(RMAX) * D * 2);
    for (uint32_t i = 0; i < RMAX * D; ++i) {
        f.x.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x410ull + i) % 2001) - 1000) / 300.0f);
    }
    f.xrot = make_buf(uint64_t(RMAX) * D * 4);
    // Routing: NSET sets x RMAX rows x TOPK distinct experts (+ one -1 slot in set 0, row 5, slot 3).
    f.ids = make_buf(uint64_t(NSET) * RMAX * TOPK * 4);
    f.wts = make_buf(uint64_t(NSET) * RMAX * TOPK * 2);
    for (uint32_t t = 0; t < NSET * RMAX; ++t) {
        uint32_t perm[E];
        for (uint32_t i = 0; i < E; ++i) perm[i] = i;
        for (uint32_t j = 0; j < TOPK; ++j) {
            const uint32_t k = j + uint32_t(splitmix(0x2D5ull + t * 977 + j) % (E - j));
            std::swap(perm[j], perm[k]);
            f.ids.as<int32_t>()[t * TOPK + j] = int32_t(perm[j]);
            f.wts.as<uint16_t>()[t * TOPK + j] = f2bf(0.1f + float(splitmix(0x4417ull + t * 8 + j) % 800) / 1000.0f);
        }
    }
    f.ids.as<int32_t>()[5 * TOPK + 3] = -1;
    // Correlated routing (adjacent verify rows share 6 of 8 experts): NSET sets x RMAX rows.
    f.ids_corr = make_buf(uint64_t(NSET) * RMAX * TOPK * 4);
    for (uint32_t set = 0; set < NSET; ++set) {
        for (uint32_t t = 0; t < RMAX; ++t) {
            int32_t* row = f.ids_corr.as<int32_t>() + (set * RMAX + t) * TOPK;
            const int32_t* base = f.ids.as<int32_t>() + ((set + 1) % NSET) * RMAX * TOPK;  // row 0 of a -1-free set
            for (uint32_t j = 0; j < TOPK; ++j) row[j] = base[j];
            for (uint32_t j = 6; j < TOPK; ++j) {  // slots 6, 7: per-row experts distinct from the base
                int32_t e2 = int32_t(splitmix(0xC022ull + set * 131 + t * 17 + j) % E);
                while (std::find(row, row + TOPK, e2) != row + TOPK) e2 = (e2 + 1) % int32_t(E);
                row[j] = e2;
            }
        }
    }
    f.shared = make_buf(uint64_t(RMAX) * D * 2);
    for (uint32_t i = 0; i < RMAX * D; ++i) {
        f.shared.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x5A4ull + i) % 2001) - 1000) / 50.0f);
    }
    f.shg = make_buf(uint64_t(RMAX) * 2);
    for (uint32_t r = 0; r < RMAX; ++r) f.shg.as<uint16_t>()[r] = f2bf(float(int(splitmix(0x56ull + r) % 801) - 400) / 100.0f);
    f.hcx0 = make_buf(uint64_t(RMAX) * HC * D * 2);
    for (uint32_t i = 0; i < RMAX * HC * D; ++i) {
        f.hcx0.as<uint16_t>()[i] = f2bf(float(int(splitmix(0xACull + i) % 2001) - 1000) / 20.0f);
    }
    f.hcx = make_buf(uint64_t(RMAX) * HC * D * 2);
    f.inj = make_buf(uint64_t(RMAX) * HC * 2);
    for (uint32_t i = 0; i < RMAX * HC; ++i) f.inj.as<uint16_t>()[i] = f2bf(0.25f + float(splitmix(0x11ull + i) % 1000) / 600.0f);
    f.refs_gu = make_buf(E * sizeof(FitqExpertRef));
    f.refs_dn = make_buf(E * sizeof(FitqExpertRef));
    f.h_a = make_buf(uint64_t(RMAX) * TOPK * I * 2);
    f.h_b = make_buf(fitq_moe_p6v_gu_bytes(RMAX, TOPK, I));
    f.y = make_buf(uint64_t(RMAX) * TOPK * D * 2);
    f.y_b = make_buf(fitq_moe_p6v_y_bytes(RMAX, TOPK, D));
    f.ws_dec = make_buf(fitq_moe_decode_ws_bytes(RMAX, TOPK, I, 4));
    f.out_a = make_buf(uint64_t(RMAX) * D * 2);
    f.out_b = make_buf(uint64_t(RMAX) * D * 2);
    f.out_c = make_buf(uint64_t(RMAX) * D * 2);
    f.hcx_a = make_buf(uint64_t(RMAX) * HC * D * 2);
    f.hcx_b = make_buf(uint64_t(RMAX) * HC * D * 2);
    f.cat_out = make_buf(uint64_t(RMAX) * D * 2);
    f.cat_hcx = make_buf(uint64_t(RMAX) * HC * D * 2);
    f.ids_g = make_buf(uint64_t(NSET) * RMAX * TOPK * 4);
    f.gws = make_buf(fitq_moe_p6v_group_ws_bytes(RMAX * TOPK, E));
    std::memset(f.gws.as<uint8_t>(), 0xCD, size_t(f.gws.mb.size));  // stale garbage: the group pass must not rely on 0s
    f.gu_g = make_buf(fitq_moe_p6v_gu_bytes(RMAX, TOPK, I));
    f.y_g = make_buf(fitq_moe_p6v_y_bytes(RMAX, TOPK, D));
}

// ---- Generated routing for the grouped path (f.ids_g, all NSET sets; rows distinct within a row) ----
enum RouteMode : int { kRouteUniform = 0, kRouteCorr = 1, kRouteDisjoint = 2, kRouteTail = 3 };
const char* route_name(int m) {
    static const char* const n[4] = {"uniform", "corr", "disjoint", "tail"};
    return n[m];
}

// Partial Fisher-Yates: the first k entries of a seeded permutation of [0, n).
void sample_distinct(uint32_t n, uint32_t k, uint64_t seed, uint32_t* out) {
    std::vector<uint32_t> perm(n);
    for (uint32_t i = 0; i < n; ++i) perm[i] = i;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t q = j + uint32_t(splitmix(seed + j * 0x9E37ull) % (n - j));
        std::swap(perm[j], perm[q]);
        out[j] = perm[j];
    }
}

// Fills all NSET sets for an R-row block (rows >= R are filled too, unused). Returns mean P / U (valid pairs / distinct
// experts) of the R-row blocks.
double gen_routing(int mode, uint32_t R) {
    Fx& f = *g_fx;
    double ratio = 0;
    for (uint32_t set = 0; set < NSET; ++set) {
        int32_t* blk = f.ids_g.as<int32_t>() + uint64_t(set) * RMAX * TOPK;
        const uint64_t sd = 0xA11CEull + uint64_t(mode) * 0x1000003ull + uint64_t(R) * 0x10001ull + set * 7919ull;
        if (mode == kRouteUniform) {
            std::memcpy(blk, f.ids.as<int32_t>() + uint64_t(set) * RMAX * TOPK, size_t(RMAX) * TOPK * 4);
        } else if (mode == kRouteCorr) {
            // Hot pool of H ~ P / 2.2 experts; every row draws top_k distinct experts from it (verify-block locality).
            const uint32_t H = std::max<uint32_t>(TOPK, uint32_t(double(R * TOPK) / 2.2 + 0.5));
            std::vector<uint32_t> pool(H), pick(TOPK);
            sample_distinct(E, H, sd, pool.data());
            for (uint32_t t = 0; t < RMAX; ++t) {
                sample_distinct(H, TOPK, sd ^ (0x5157ull + t * 131ull), pick.data());
                for (uint32_t j = 0; j < TOPK; ++j) blk[t * TOPK + j] = int32_t(pool[pick[j]]);
            }
        } else if (mode == kRouteDisjoint) {
            std::vector<uint32_t> all(RMAX * TOPK);
            sample_distinct(E, RMAX * TOPK, sd, all.data());  // 128 distinct experts: U == P for every R
            for (uint32_t i = 0; i < RMAX * TOPK; ++i) blk[i] = int32_t(all[i]);
        } else {
            // Tail: X in rows 0..15 (16 = 4 full chunks), A rows 0..8 (9 = 4+4+1), B rows 0..4 (5 = 4+1), C rows 5..8 (4),
            // Dd rows 9..11 (3), Ee rows 12..13 (2), F row 14 (1); filler from a 40-expert pool; -1 at row 3 slot 7.
            const int32_t X = 3, A = 17, B = 42, C = 99, Dd = 128, Ee = 200, F = 255;
            const int32_t special[7] = {X, A, B, C, Dd, Ee, F};
            std::vector<uint32_t> pool(48);
            sample_distinct(E, 48, sd, pool.data());
            std::vector<int32_t> filler;
            for (uint32_t e : pool) {
                if (std::find(special, special + 7, int32_t(e)) == special + 7 && filler.size() < 40) filler.push_back(int32_t(e));
            }
            for (uint32_t t = 0; t < RMAX; ++t) {
                int32_t* row = blk + t * TOPK;
                for (uint32_t j = 0; j < TOPK; ++j) row[j] = -2;  // unassigned
                row[0] = X;
                if (t <= 8) row[1] = A;
                if (t <= 4) row[2] = B;
                else if (t <= 8) row[2] = C;
                else if (t <= 11) row[2] = Dd;
                else if (t <= 13) row[2] = Ee;
                else if (t == 14) row[2] = F;
                for (uint32_t j = 1, q = 0; j < TOPK; ++j) {
                    if (row[j] != -2) continue;
                    int32_t e;
                    do {
                        e = filler[size_t(splitmix(sd + t * 977ull + j * 31ull + q++) % filler.size())];
                    } while (std::find(row, row + TOPK, e) != row + TOPK);
                    row[j] = e;
                }
            }
            if (set == 0 || set == 5) blk[3 * TOPK + 7] = -1;
        }
        std::vector<int32_t> v;
        for (uint32_t i = 0; i < R * TOPK; ++i) {
            if (blk[i] >= 0) v.push_back(blk[i]);
        }
        const size_t n = v.size();
        std::sort(v.begin(), v.end());
        const size_t u = size_t(std::unique(v.begin(), v.end()) - v.begin());
        ratio += u ? double(n) / double(u) : 0.0;
    }
    return ratio / NSET;
}

// Code config: cfg 0..7 = one code everywhere; cfg 8 = mixed t3 / t3p5 / t4 / t5 / t6; cfg 9 (grouped G0 only) =
// mixed t3 .. plain8 with gate_up and down codes offset, so an expert's gu and dn often differ in plain8-ness (the
// grouped per-stage chunk / single lists diverge: e.g. tail expert 17 = plain8 gu (9 singles), t4 dn (4+4+1)).
const char* cfg_name(int cfg) { return cfg < 8 ? kCodeName[cfg] : cfg == 8 ? "mixed" : "mix+p8"; }

void set_config(int cfg) {
    Fx& f = *g_fx;
    f.mask_gu = f.mask_dn = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t cg = cfg < 8 ? uint32_t(cfg) : cfg == 8 ? 2u + e % 5u : 2u + e % 6u;
        const uint32_t cd = cfg < 8 ? uint32_t(cfg) : cfg == 8 ? 2u + (e + 2u) % 5u : 2u + (e + 3u) % 6u;
        const uint64_t base = uint64_t(e) * kExpertStride;
        FitqExpertRef& g = f.hg[e];
        g = FitqExpertRef{};
        g.streams = f.pool.from(base).gpu_addr;
        g.s_row = f.srow.from(uint64_t(e) * kSrowPerExpert * 2).gpu_addr;
        g.out_signs = f.osig.from(uint64_t(e) * kOsPerExpert).gpu_addr;
        g.unit = float(cg == 7 ? 1.0 / 4096.0 : double(float(kUnit[cg])) / 128.0);
        g.ct = cg;
        FitqExpertRef& d = f.hd[e];
        d = FitqExpertRef{};
        d.streams = f.pool.from(base + kGuBytesMax).gpu_addr;
        d.s_row = f.srow.from((uint64_t(e) * kSrowPerExpert + 2 * I) * 2).gpu_addr;
        d.out_signs = f.osig.from(uint64_t(e) * kOsPerExpert + (2 * I) / 8).gpu_addr;
        d.sign_in = f.sdn.from(uint64_t(e) * I / 8).gpu_addr;
        d.unit = float(cd == 7 ? 1.0 / 64.0 : double(float(kUnit[cd])));
        d.ct = cd;
        f.mask_gu |= 1u << cg;
        f.mask_dn |= 1u << cd;
    }
    std::memcpy(f.refs_gu.as<uint8_t>(), f.hg, sizeof f.hg);
    std::memcpy(f.refs_dn.as<uint8_t>(), f.hd, sizeof f.hd);
}

// =====================================================================================================================
// Encoders (rows t0 .. t0 + R - 1 of routing set `set`)
// =====================================================================================================================
struct Mode {
    bool prod = false;  // ascending expert order + shared expert + HcWrite (qw4_moe_combine semantics)
};

BufferView ids_view(uint32_t set, uint32_t t0, bool corr = false) {
    return (corr ? g_fx->ids_corr : g_fx->ids).from((uint64_t(set) * RMAX + t0) * TOPK * 4);
}
BufferView wts_view(uint32_t set, uint32_t t0) { return g_fx->wts.from((uint64_t(set) * RMAX + t0) * TOPK * 2); }

// Variants: gate_up + down kernels (combine is always dyn_fitq_moe_cb_p6v).
struct Variant {
    const char*   name;
    FitqMoeP6vKernel gu, dn;
};
const Variant kVariants[] = {
    {"k4", FitqMoeP6vKernel::GuK4, FitqMoeP6vKernel::Dn},  // default: == moe_decode_fast split_k = 4
    {"k1", FitqMoeP6vKernel::GuK1, FitqMoeP6vKernel::Dn},  // strict: == per-code dyn_fitq_moe
};
constexpr int kNumVariants = int(sizeof(kVariants) / sizeof(kVariants[0]));
constexpr int kVarDefault = 0;
bool is_leg_k1(int vi) { return vi == 1; }
bool is_leg_k4(int vi) { return vi == 0; }

Status enc_p6v(MetalCommandStream& s, const Variant& v, uint32_t R, uint32_t t0, uint32_t set, Mode m,
               const BufferView& out, const BufferView& hcx, bool corr = false, int part = 0) {
    Fx& f = *g_fx;
    FitqMoeP6vArgs a;
    a.x_rot = f.xrot.from(uint64_t(t0) * D * 4);
    a.ids = ids_view(set, t0, corr);
    a.weights = wts_view(set, t0);
    a.gate_up_refs = f.refs_gu.view();
    a.down_refs = f.refs_dn.view();
    a.gu = f.h_b.view();
    a.out = out;
    a.rows = R;
    a.top_k = TOPK;
    a.d_model = D;
    a.d_ff = I;
    a.x_stride = D;
    a.out_stride = D;
    a.expert_order = m.prod;
    a.has_shared = m.prod;
    a.hc_fuse = m.prod;
    if (m.prod) {
        a.shared = f.shared.from(uint64_t(t0) * D * 2);
        a.shared_gate = f.shg.from(uint64_t(t0) * 2);
        a.hc_x = hcx;
        a.hc_inj = f.inj.from(uint64_t(t0) * HC * 2);
        a.hc_count = HC;
    }
    a.y = f.y_b.view();
    FitqMoeP6v& k = g_gpu->p6v;
    auto down_part = [&]() -> Status {
        const Status e = k.down(s, a, v.dn);
        if (!e.ok()) return e;
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        return k.combine(s, a);
    };
    if (part == 1) return k.gate_up(s, a, v.gu);  // gate_up only (timing)
    if (part == 2) return down_part();            // down (+ combine) only (timing)
    Status st = k.gate_up(s, a, v.gu);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    return down_part();
}

struct Qw4CombineParams {  // Qw4MoeCombineParams (shaders/qwen4/qw4_common.h)
    uint32_t rows, top_k, d_model, hf_bitwise, has_shared, shared_stride, gate_stride, out_stride, hc_fuse, hc_count,
        hc_row_stride, inj_stride;
};
static_assert(sizeof(Qw4CombineParams) == 48, "Qw4MoeCombineParams");

// Baseline: moe_decode_fast (split_k = 4, exact ct masks) -> y, then dyn_fitq_moe_combine (slot order) or, in
// production mode, qw4_moe_combine (ascending expert id + shared expert + HcWrite).
Status enc_base(MetalCommandStream& s, uint32_t R, uint32_t t0, uint32_t set, Mode m, const BufferView& out,
                const BufferView& hcx, bool corr = false) {
    Fx& f = *g_fx;
    FitqMoeDecodeFastArgs fa;
    fa.x_rot = f.xrot.from(uint64_t(t0) * D * 4);
    fa.ids = ids_view(set, t0, corr);
    fa.weights = wts_view(set, t0);
    fa.gate_up_refs = f.refs_gu.view();
    fa.down_refs = f.refs_dn.view();
    fa.h = f.h_a.view();
    fa.y = f.y.view();
    fa.workspace = f.ws_dec.view();
    fa.rows = R;
    fa.top_k = TOPK;
    fa.d_model = D;
    fa.d_ff = I;
    fa.x_stride = D;
    fa.split_k = 4;
    fa.ct_mask_gu = f.mask_gu;
    fa.ct_mask_dn = f.mask_dn;
    fa.act = FitqMoeActivation::SiluSwiglu;
    Status st = g_gpu->fk.moe_decode_fast(s, fa);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    if (!m.prod) {
        FitqMoeDecodeArgs ca;
        ca.y = f.y.view();
        ca.ids = fa.ids;
        ca.out = out;
        ca.rows = R;
        ca.top_k = TOPK;
        ca.d_model = D;
        ca.d_ff = I;
        ca.out_stride = D;
        return g_gpu->fk.moe_combine(s, ca);
    }
    Qw4CombineParams p{R, TOPK, D, 0u, 1u, D, 1u, D, 1u, HC, HC * D, HC};
    const BufferView b[7] = {f.y.view(), fa.ids, f.shared.from(uint64_t(t0) * D * 2), f.shg.from(uint64_t(t0) * 2),
                             out, hcx, f.inj.from(uint64_t(t0) * HC * 2)};
    s.dispatch_threadgroups(g_gpu->qw4_combine, (D + 255) / 256, R, 1, 256, 1, 1, b, 7, &p, sizeof p, 0);
    return Status::Ok();
}

// Strict per-code reference: dyn_fitq_moe_gate_up_{code} / down_{code} / combine (slot order).
Status enc_strict(MetalCommandStream& s, uint32_t R, uint32_t t0, uint32_t set, const BufferView& out) {
    Fx& f = *g_fx;
    FitqMoeDecodeArgs d;
    d.x_rot = f.xrot.from(uint64_t(t0) * D * 4);
    d.h = f.h_a.view();
    d.ids = ids_view(set, t0);
    d.weights = wts_view(set, t0);
    d.y = f.y.view();
    d.out = out;
    d.rows = R;
    d.top_k = TOPK;
    d.d_model = D;
    d.d_ff = I;
    d.x_stride = D;
    d.out_stride = D;
    d.act = FitqMoeActivation::SiluSwiglu;
    d.refs = f.refs_gu.view();
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (!(f.mask_gu & (1u << ct))) continue;
        const Status st = g_gpu->fk.moe_gate_up(s, d, static_cast<FitqCode>(ct + 1));
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    d.refs = f.refs_dn.view();
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (!(f.mask_dn & (1u << ct))) continue;
        const Status st = g_gpu->fk.moe_down(s, d, static_cast<FitqCode>(ct + 1));
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    return g_gpu->fk.moe_combine(s, d);
}

#define RUN_OK(what, ...)                                                                    \
    do {                                                                                     \
        const Status _st = run_frame([&](MetalCommandStream& s) -> Status { __VA_ARGS__ }); \
        if (!_st.ok()) {                                                                     \
            report(false, "%s: %s", what, _st.message.c_str());                              \
            return false;                                                                    \
        }                                                                                    \
    } while (0)

void reset_hcx(const Buf& dst) { std::memcpy(dst.as<uint8_t>(), g_fx->hcx0.as<uint8_t>(), size_t(RMAX) * HC * D * 2); }
void zero(const Buf& b) { std::memset(b.as<uint8_t>(), 0, size_t(b.mb.size)); }

// =====================================================================================================================
// Checks
// =====================================================================================================================
bool check_config(int cfg) {
    Fx& f = *g_fx;
    set_config(cfg);
    const char* cn = cfg_name(cfg);
    const size_t nout = size_t(R0) * D;
    const size_t nhc = size_t(R0) * HC * D;
    const Mode slot{false}, prod{true};

    // ---- 1. strict reference (R = 8, set 0 with one -1 slot) and every variant vs it. The production chain
    //         (moe_decode_fast split_k = 4) is measured against the same reference: its rel_l2 is the BF16 rounding
    //         floor of ANY FP32 re-association (single-ulp flips at the rA points), reported next to each variant.
    zero(f.out_a);
    RUN_OK("strict", { return enc_strict(s, R0, 0, 0, f.out_a.view()); });
    zero(f.y);
    RUN_OK("base slot", { return enc_base(s, R0, 0, 0, slot, f.out_c.view(), f.hcx_a.view()); });
    const Rel floor_r = rel_bf16(f.out_c.as<uint16_t>(), f.out_a.as<uint16_t>(), nout);
    std::printf("  [info] %-6s production moe_decode_fast(sk=4)+combine vs strict per-code: rel_l2 %.3e (%zu/%zu bf16 "
                "diffs) = BF16 re-association floor\n", cn, floor_r.rel(), floor_r.diff, floor_r.n);
    for (int vi = 0; vi < kNumVariants; ++vi) {
        const Variant& v = kVariants[vi];
        std::memset(f.out_b.as<uint8_t>(), 0xFF, nout * 2);
        RUN_OK("p6v slot", { return enc_p6v(s, v, R0, 0, 0, slot, f.out_b.view(), f.hcx.view()); });
        const Rel r = rel_bf16(f.out_b.as<uint16_t>(), f.out_a.as<uint16_t>(), nout);
        if (is_leg_k1(vi)) {
            report(r.diff == 0 && r.rel() <= 1e-4, "%-6s %-10s vs strict per-code dyn_fitq_moe (R=8, -1 slot): rel_l2 "
                   "%.3e, %s", cn, v.name, r.rel(), r.diff == 0 ? "0-bit" : "MISMATCH");
        } else {
            const bool same = std::memcmp(f.out_b.as<uint8_t>(), f.out_c.as<uint8_t>(), nout * 2) == 0;
            report(same, "%-6s %-10s vs strict per-code: rel_l2 %.3e (== production floor %.3e; %s vs "
                   "moe_decode_fast(sk=4)+dyn_fitq_moe_combine)", cn, v.name, r.rel(), floor_r.rel(),
                   same ? "0-bit" : "MISMATCH");
        }
    }

    // ---- 2. production form (expert order + shared expert + HcWrite) == moe_decode_fast(sk=4) + qw4_moe_combine
    zero(f.y);
    reset_hcx(f.hcx_a);
    RUN_OK("base prod", { return enc_base(s, R0, 0, 0, prod, f.out_a.view(), f.hcx_a.view()); });
    for (int vi = 0; vi < kNumVariants; ++vi) {
        if (!is_leg_k4(vi)) continue;
        reset_hcx(f.hcx_b);
        RUN_OK("p6v prod", { return enc_p6v(s, kVariants[vi], R0, 0, 0, prod, f.out_b.view(), f.hcx_b.view()); });
        const Rel r = rel_bf16(f.out_b.as<uint16_t>(), f.out_a.as<uint16_t>(), nout);
        const Rel rx = rel_bf16(f.hcx_b.as<uint16_t>(), f.hcx_a.as<uint16_t>(), nhc);
        report(r.diff == 0 && rx.diff == 0, "%-6s %-10s (expert order + shared + HcWrite) == moe_decode_fast(sk=4) + "
               "qw4_moe_combine: out %s, hc_x %s", cn, kVariants[vi].name, r.diff == 0 ? "0-bit" : "MISMATCH",
               rx.diff == 0 ? "0-bit" : "MISMATCH");
    }
    // ---- 3. rows-exact (production mode): R = 1 per row == rows of R = 2, 4, 5, 8, 0-bit on out and hc_x
    for (int vi = 0; vi < kNumVariants; ++vi) {
        const Variant& v = kVariants[vi];
        reset_hcx(f.cat_hcx);
        for (uint32_t t = 0; t < R0; ++t) {
            RUN_OK("rows R=1", {
                return enc_p6v(s, v, 1, t, 0, prod, f.cat_out.from(uint64_t(t) * D * 2),
                               f.cat_hcx.from(uint64_t(t) * HC * D * 2));
            });
        }
        bool exact = true;
        uint32_t bad_r = 0;
        for (uint32_t R : {2u, 4u, 5u, 8u}) {
            reset_hcx(f.hcx_b);
            std::memset(f.out_b.as<uint8_t>(), 0xFF, nout * 2);
            RUN_OK("rows R", { return enc_p6v(s, v, R, 0, 0, prod, f.out_b.view(), f.hcx_b.view()); });
            const bool ok = std::memcmp(f.out_b.as<uint8_t>(), f.cat_out.as<uint8_t>(), size_t(R) * D * 2) == 0 &&
                            std::memcmp(f.hcx_b.as<uint8_t>(), f.cat_hcx.as<uint8_t>(), size_t(R) * HC * D * 2) == 0;
            if (!ok && exact) bad_r = R;
            exact = exact && ok;
        }
        char msg[48];
        std::snprintf(msg, sizeof msg, exact ? "0-bit" : "MISMATCH at R=%u", bad_r);
        report(exact, "%-6s %-14s rows-exact R=1 == R=2,4,5,8 (out + hc_x, shared + HcWrite): %s", cn, v.name, msg);
    }
    return true;
}

// =====================================================================================================================
// Grouped verify: FitqMoeP6v::run() with opts.grouped on / off (production form), routing from f.ids_g
// =====================================================================================================================
FitqMoeP6vArgs grp_args(uint32_t R, uint32_t t0, uint32_t set, const BufferView& out, const BufferView& hcx,
                        const BufferView& gu, const BufferView& y) {
    Fx& f = *g_fx;
    FitqMoeP6vArgs a;
    a.x_rot = f.xrot.from(uint64_t(t0) * D * 4);
    a.ids = f.ids_g.from((uint64_t(set) * RMAX + t0) * TOPK * 4);
    a.weights = wts_view(set, t0);
    a.gate_up_refs = f.refs_gu.view();
    a.down_refs = f.refs_dn.view();
    a.gu = gu;
    a.y = y;
    a.out = out;
    a.rows = R;
    a.top_k = TOPK;
    a.d_model = D;
    a.d_ff = I;
    a.x_stride = D;
    a.out_stride = D;
    a.expert_order = true;
    a.has_shared = true;
    a.hc_fuse = true;
    a.shared = f.shared.from(uint64_t(t0) * D * 2);
    a.shared_gate = f.shg.from(uint64_t(t0) * 2);
    a.hc_x = hcx;
    a.hc_inj = f.inj.from(uint64_t(t0) * HC * 2);
    a.hc_count = HC;
    a.group_ws = f.gws.view();
    a.n_experts = E;
    return a;
}

Status enc_run(MetalCommandStream& s, bool grouped, bool strict, const FitqMoeP6vArgs& a) {
    FitqMoeP6v& k = g_gpu->p6v;
    FitqMoeP6vOpts o = k.opts();
    o.grouped = grouped;
    o.strict = strict;
    k.set_opts(o);
    return k.run(s, a);
}

void fill(const Buf& b, uint8_t v) { std::memset(b.as<uint8_t>(), v, size_t(b.mb.size)); }

bool check_grouped(int cfg) {
    Fx& f = *g_fx;
    set_config(cfg);
    const char* cn = cfg_name(cfg);
    const uint32_t kRs[5] = {2, 4, 8, 12, 16};
    for (int vi = 0; vi < kNumVariants; ++vi) {
        const bool strict = is_leg_k1(vi);
        for (int mode = 0; mode < 4; ++mode) {
            bool exact = true, took = true;
            char where[96] = "";
            double pu[5] = {0, 0, 0, 0, 0};
            for (int ri = 0; ri < 5; ++ri) {
                const uint32_t R = kRs[ri];
                pu[ri] = gen_routing(mode, R);
                const uint32_t P = R * TOPK;
                for (uint32_t set : {0u, 5u}) {
                    // A: ungrouped run() -> out_a / hcx_a / h_b / y_b ; B: grouped -> out_b / hcx_b / gu_g / y_g
                    fill(f.h_b, 0x5A); fill(f.gu_g, 0x5A); fill(f.y_b, 0xA5); fill(f.y_g, 0xA5);
                    fill(f.out_a, 0xEE); fill(f.out_b, 0xEE);
                    reset_hcx(f.hcx_a);
                    reset_hcx(f.hcx_b);
                    const FitqMoeP6vArgs aa = grp_args(R, 0, set, f.out_a.view(), f.hcx_a.view(), f.h_b.view(), f.y_b.view());
                    const FitqMoeP6vArgs ab = grp_args(R, 0, set, f.out_b.view(), f.hcx_b.view(), f.gu_g.view(), f.y_g.view());
                    RUN_OK("grp A", { return enc_run(s, false, strict, aa); });
                    RUN_OK("grp B", { return enc_run(s, true, strict, ab); });
                    {
                        FitqMoeP6vOpts o = g_gpu->p6v.opts();
                        o.grouped = true;
                        g_gpu->p6v.set_opts(o);
                        took = took && g_gpu->p6v.grouped_ok(ab);
                    }
                    const bool o_ok = std::memcmp(f.out_a.as<uint8_t>(), f.out_b.as<uint8_t>(), size_t(R) * D * 2) == 0;
                    const bool h_ok = std::memcmp(f.hcx_a.as<uint8_t>(), f.hcx_b.as<uint8_t>(), size_t(R) * HC * D * 2) == 0;
                    const bool g_ok = std::memcmp(f.h_b.as<uint8_t>(), f.gu_g.as<uint8_t>(), size_t(P) * 2 * I * 2) == 0;
                    const bool y_ok = std::memcmp(f.y_b.as<uint8_t>(), f.y_g.as<uint8_t>(), size_t(P) * D * 2) == 0;
                    if (!(o_ok && h_ok && g_ok && y_ok) && exact) {
                        std::snprintf(where, sizeof where, " MISMATCH R=%u set %u (out %d hc_x %d gu %d y %d)", R, set,
                                      int(o_ok), int(h_ok), int(g_ok), int(y_ok));
                    }
                    exact = exact && o_ok && h_ok && g_ok && y_ok;
                }
            }
            report(exact && took, "%-6s %-3s grouped == ungrouped run() [%-8s P/U %.2f %.2f %.2f %.2f %.2f @ R=2,4,8,12,16]: "
                   "out + hc_x + gu + y %s%s", cn, kVariants[vi].name, route_name(mode), pu[0], pu[1], pu[2], pu[3], pu[4],
                   exact ? "0-bit" : "", took ? where : " (grouped path NOT taken)");
        }
        // rows-exact: R = 1 per row (direct chain) == rows of grouped R = 2, 4, 8, 12, 16 (correlated + tail routing)
        for (int mode : {int(kRouteCorr), int(kRouteTail)}) {
            gen_routing(mode, RMAX);
            reset_hcx(f.cat_hcx);
            for (uint32_t t = 0; t < RMAX; ++t) {
                const FitqMoeP6vArgs a1 = grp_args(1, t, 0, f.cat_out.from(uint64_t(t) * D * 2),
                                                   f.cat_hcx.from(uint64_t(t) * HC * D * 2), f.h_b.view(), f.y_b.view());
                RUN_OK("grp rows R=1", { return enc_run(s, true, strict, a1); });
            }
            bool exact = true;
            uint32_t bad_r = 0;
            for (uint32_t R : kRs) {
                reset_hcx(f.hcx_b);
                fill(f.out_b, 0xFF);
                const FitqMoeP6vArgs ab = grp_args(R, 0, 0, f.out_b.view(), f.hcx_b.view(), f.gu_g.view(), f.y_g.view());
                RUN_OK("grp rows R", { return enc_run(s, true, strict, ab); });
                const bool ok = std::memcmp(f.out_b.as<uint8_t>(), f.cat_out.as<uint8_t>(), size_t(R) * D * 2) == 0 &&
                                std::memcmp(f.hcx_b.as<uint8_t>(), f.cat_hcx.as<uint8_t>(), size_t(R) * HC * D * 2) == 0;
                if (!ok && exact) bad_r = R;
                exact = exact && ok;
            }
            char msg[48];
            std::snprintf(msg, sizeof msg, exact ? "0-bit" : "MISMATCH at R=%u", bad_r);
            report(exact, "%-6s %-3s grouped rows-exact [%-8s] R=1 == R=2,4,8,12,16 (out + hc_x): %s", cn,
                   kVariants[vi].name, route_name(mode), msg);
        }
    }
    FitqMoeP6vOpts o = g_gpu->p6v.opts();
    o.grouped = true;
    o.strict = false;
    g_gpu->p6v.set_opts(o);
    return true;
}

// =====================================================================================================================
// Paired ABBA bench
// =====================================================================================================================
constexpr uint32_t kReps = 16;    // dependent layer reps per frame (routing set rotates per rep)
constexpr int      kCycles = 7;   // ABBA cycles; cycle 0 dropped

struct AbResult {
    double a_us = 0, b_us = 0, ratio = 0, rmin = 0, rmax = 0;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

// enc(s, which, rep): which 0 = A, 1 = B. Returns median per-rep GPU us of A, B and the median per-cycle ratio A / B.
template <typename F> bool abba(F&& enc, AbResult* out) {
    std::vector<double> ta, tb, ratio;
    for (int c = 0; c < kCycles; ++c) {
        double t[2] = {0, 0};
        const int order[4] = {0, 1, 1, 0};
        for (int q = 0; q < 4; ++q) {
            const int which = (c & 1) ? 1 - order[q] : order[q];
            const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                for (uint32_t rep = 0; rep < kReps; ++rep) {
                    const Status e = enc(s, which, rep);
                    if (!e.ok()) return e;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            });
            if (!st.ok()) {
                report(false, "bench frame: %s", st.message.c_str());
                return false;
            }
            t[which] += g_gpu->stream->last_gpu_duration_us() / kReps / 2.0;
        }
        if (c == 0) continue;
        ta.push_back(t[0]);
        tb.push_back(t[1]);
        ratio.push_back(t[0] / t[1]);
    }
    out->a_us = median(ta);
    out->b_us = median(tb);
    out->ratio = median(ratio);
    out->rmin = *std::min_element(ratio.begin(), ratio.end());
    out->rmax = *std::max_element(ratio.begin(), ratio.end());
    return true;
}

bool bench(bool full) {
    Fx& f = *g_fx;
    std::printf("\n-- Paired ABBA (within-process, cycle 0 dropped, %d cycles, %u layer reps/frame, routing rotates per rep;"
                " GPU us per layer, median)\n", kCycles - 1, kReps);
    // ---- per-kernel breakdown of the default variant (median GPU us per layer, 6 frames after 1 warm-up)
    for (int cfg : {8, 5, 0, 7}) {
        set_config(cfg);
        for (uint32_t R : {1u, 4u, 8u}) {
            double tp[3] = {0, 0, 0};
            for (int part = 0; part < 3; ++part) {
                std::vector<double> ts;
                for (int i = 0; i < 7; ++i) {
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        for (uint32_t rep = 0; rep < kReps; ++rep) {
                            const Status e = enc_p6v(s, kVariants[kVarDefault], R, 0, rep % NSET, Mode{true},
                                                     f.out_b.view(), f.hcx_b.view(), false, part);
                            if (!e.ok()) return e;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    });
                    if (!st.ok()) {
                        report(false, "breakdown frame: %s", st.message.c_str());
                        return false;
                    }
                    if (i > 0) ts.push_back(g_gpu->stream->last_gpu_duration_us() / kReps);
                }
                tp[part] = median(ts);
            }
            std::printf("[parts] %-6s R=%u default %s: gu+dn+cb %7.1f us | gu only %7.1f us | dn+cb only %7.1f us\n",
                        cfg_name(cfg), R, kVariants[kVarDefault].name, tp[0], tp[1], tp[2]);
        }
    }
    // ---- variant sweep: every variant vs the baseline
    for (int cfg : {8, 5, 0, 7}) {
        set_config(cfg);
        for (uint32_t R : {1u, 4u, 8u}) {
            for (int vi = 0; vi < kNumVariants; ++vi) {
                const Variant& v = kVariants[vi];
                AbResult r;
                if (!abba([&](MetalCommandStream& s, int which, uint32_t rep) -> Status {
                        const uint32_t set = rep % NSET;
                        return which == 0 ? enc_base(s, R, 0, set, Mode{false}, f.out_a.view(), f.hcx_a.view())
                                          : enc_p6v(s, v, R, 0, set, Mode{false}, f.out_b.view(), f.hcx_b.view());
                    }, &r)) {
                    return false;
                }
                std::printf("[sweep] %-6s R=%u %-14s base %8.1f us  p6v %8.1f us  speedup %.3fx [%.3f..%.3f]\n",
                            cfg_name(cfg), R, v.name, r.a_us, r.b_us, r.ratio, r.rmin, r.rmax);
            }
        }
    }
    if (!full) return true;
    // ---- main table: default variant, all configs x R, slot-order (== moe_decode_fast + moe_combine) and production
    const Variant& dv = kVariants[kVarDefault];
    double geo_slot = 0, geo_prod = 0;
    int n_geo = 0;
    bool all_ok = true;
    for (int cfg = 0; cfg < 9; ++cfg) {
        set_config(cfg);
        for (uint32_t R : {1u, 2u, 4u, 5u, 8u, 0u}) {
            const bool corr = R == 0;
            const uint32_t RR = corr ? 8u : R;
            if (corr && cfg != 8 && cfg != 5) continue;
            AbResult rs, rp;
            if (!abba([&](MetalCommandStream& s, int which, uint32_t rep) -> Status {
                    const uint32_t set = rep % NSET;
                    return which == 0 ? enc_base(s, RR, 0, set, Mode{false}, f.out_a.view(), f.hcx_a.view(), corr)
                                      : enc_p6v(s, dv, RR, 0, set, Mode{false}, f.out_b.view(), f.hcx_b.view(), corr);
                }, &rs)) {
                return false;
            }
            if (!abba([&](MetalCommandStream& s, int which, uint32_t rep) -> Status {
                    const uint32_t set = rep % NSET;
                    return which == 0 ? enc_base(s, RR, 0, set, Mode{true}, f.out_a.view(), f.hcx_a.view(), corr)
                                      : enc_p6v(s, dv, RR, 0, set, Mode{true}, f.out_b.view(), f.hcx_b.view(), corr);
                }, &rp)) {
                return false;
            }
            std::printf("[bench] %-6s R=%u%s | moe_decode_fast+moe_combine %8.1f us -> p6v %8.1f us = %.3fx [%.3f..%.3f]"
                        " | +qw4_moe_combine(shared,HC) %8.1f us -> p6v fused %8.1f us = %.3fx [%.3f..%.3f]\n",
                        cfg_name(cfg), RR, corr ? " corr" : "     ", rs.a_us, rs.b_us, rs.ratio, rs.rmin, rs.rmax,
                        rp.a_us, rp.b_us, rp.ratio, rp.rmin, rp.rmax);
            if (!corr) {
                geo_slot += std::log(rs.ratio);
                geo_prod += std::log(rp.ratio);
                ++n_geo;
            }
            all_ok = all_ok && rs.ratio >= 1.0 && rp.ratio >= 1.0;
        }
    }
    std::printf("[bench] geomean speedup over %d (code, R) cases: %.3fx (vs moe_decode_fast+moe_combine), %.3fx "
                "(production combine)\n", n_geo, std::exp(geo_slot / n_geo), std::exp(geo_prod / n_geo));
    report(all_ok, "p6v default (k4+s4) never slower than the baseline (every code, R = 1,2,4,5,8, correlated R=8)");
    return true;
}

// Median per-rep GPU us of `enc(s, rep)` (kReps per frame, 6 frames after 1 warm-up); < 0 on error.
template <typename F> double time_reps(F&& enc) {
    std::vector<double> ts;
    for (int i = 0; i < 7; ++i) {
        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
            for (uint32_t rep = 0; rep < kReps; ++rep) {
                const Status e = enc(s, rep);
                if (!e.ok()) return e;
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return Status::Ok();
        });
        if (!st.ok()) {
            report(false, "timing frame: %s", st.message.c_str());
            return -1.0;
        }
        if (i > 0) ts.push_back(g_gpu->stream->last_gpu_duration_us() / kReps);
    }
    return median(ts);
}

// Bench config list: P6V_GRP_CFGS="8,4,7" (default mixed, t4, t5, t3, t2, t6, plain8).
std::vector<int> grp_cfgs() {
    std::vector<int> v;
    const char* e = std::getenv("P6V_GRP_CFGS");
    if (e != nullptr && *e) {
        for (const char* q = e; *q;) {
            v.push_back(std::atoi(q));
            while (*q && *q != ',') ++q;
            if (*q == ',') ++q;
        }
        return v;
    }
    return {8, 4, 5, 2, 0, 6, 7};
}

// Stage breakdown (k4): ungrouped gu | dn vs group | group+gu_grp | group+dn_grp, per layer.
bool bench_grp_parts(int cfg) {
    Fx& f = *g_fx;
    FitqMoeP6v& k = g_gpu->p6v;
    set_config(cfg);
    struct Case {
        int mode;
        uint32_t R;
    };
    for (const Case c : {Case{kRouteCorr, 4}, Case{kRouteCorr, 8}, Case{kRouteCorr, 16}, Case{kRouteDisjoint, 8}}) {
        gen_routing(c.mode, c.R);
        auto args = [&](uint32_t rep) {
            return grp_args(c.R, 0, rep % NSET, f.out_b.view(), f.hcx_b.view(), f.gu_g.view(), f.y_g.view());
        };
        const double gu = time_reps([&](MetalCommandStream& s, uint32_t rep) {
            return k.gate_up(s, args(rep), FitqMoeP6vKernel::GuK4);
        });
        const double dn = time_reps([&](MetalCommandStream& s, uint32_t rep) {
            return k.down(s, args(rep), FitqMoeP6vKernel::Dn);
        });
        const double gr = time_reps([&](MetalCommandStream& s, uint32_t rep) { return k.group(s, args(rep)); });
        const double ggu = time_reps([&](MetalCommandStream& s, uint32_t rep) {
            Status st = k.group(s, args(rep));
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            return k.gate_up_grouped(s, args(rep), FitqMoeP6vKernel::GuGrpK4);
        });
        const double gdn = time_reps([&](MetalCommandStream& s, uint32_t rep) {
            Status st = k.group(s, args(rep));
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            return k.down_grouped(s, args(rep));
        });
        if (gu < 0 || dn < 0 || gr < 0 || ggu < 0 || gdn < 0) return false;
        std::printf("[grp-parts] %-6s %-8s R=%-2u | gu %7.1f  dn %7.1f | group %5.1f  group+gu_grp %7.1f (gu_grp ~%7.1f)  "
                    "group+dn_grp %7.1f (dn_grp ~%7.1f) us\n", cfg_name(cfg), route_name(c.mode), c.R, gu, dn, gr, ggu,
                    ggu - gr, gdn, gdn - gr);
    }
    return true;
}

// Grouped verify ABBA: A = ungrouped run(), B = grouped run(), production form, routing set rotates per rep.
bool bench_grp() {
    Fx& f = *g_fx;
    std::printf("\n-- Grouped verify paired ABBA (A = ungrouped gu+dn+cb, B = group+gu_grp+dn_grp+cb; production form; "
                "%d cycles, %u layer reps/frame; GPU us per layer, median)\n", kCycles - 1, kReps);
    struct Case {
        int mode;
        uint32_t R;
    };
    const Case cases[] = {{kRouteCorr, 2},  {kRouteCorr, 4},     {kRouteCorr, 8},    {kRouteCorr, 12},
                          {kRouteCorr, 16}, {kRouteDisjoint, 8}, {kRouteUniform, 8}, {kRouteUniform, 16}};
    double geo[2] = {0, 0};
    int ngeo = 0;
    bool no_regress = true;
    const std::vector<int> cfgs = grp_cfgs();
    for (int cfg : cfgs) {
        if (!bench_grp_parts(cfg)) return false;
    }
    for (int cfg : cfgs) {
        set_config(cfg);
        for (const Case& c : cases) {
            const double pu = gen_routing(c.mode, c.R);
            for (int vi = 0; vi < kNumVariants; ++vi) {
                if (vi != kVarDefault && cfg != 8) continue;  // k1 (strict) only on the mixed layer
                const bool strict = is_leg_k1(vi);
                AbResult r;
                if (!abba([&](MetalCommandStream& s, int which, uint32_t rep) -> Status {
                        const uint32_t set = rep % NSET;
                        const FitqMoeP6vArgs a = which == 0
                            ? grp_args(c.R, 0, set, f.out_a.view(), f.hcx_a.view(), f.h_b.view(), f.y_b.view())
                            : grp_args(c.R, 0, set, f.out_b.view(), f.hcx_b.view(), f.gu_g.view(), f.y_g.view());
                        return enc_run(s, which == 1, strict, a);
                    }, &r)) {
                    return false;
                }
                std::printf("[grp] %-6s %-3s %-8s R=%-2u P/U %.2f | ungrouped %8.1f us -> grouped %8.1f us = %.3fx "
                            "[%.3f..%.3f]\n", cfg_name(cfg), kVariants[vi].name, route_name(c.mode), c.R, pu, r.a_us,
                            r.b_us, r.ratio, r.rmin, r.rmax);
                if (vi == kVarDefault && c.mode == kRouteCorr && c.R >= 4) {
                    geo[0] += std::log(r.ratio);
                    ++ngeo;
                }
                if (c.mode == kRouteDisjoint && r.ratio < 0.97) no_regress = false;
            }
        }
    }
    geo[1] = ngeo ? std::exp(geo[0] / ngeo) : 0.0;
    std::printf("[grp] geomean speedup k4 correlated R=4,8,12,16 over %d (code, R) cases: %.3fx\n", ngeo, geo[1]);
    report(no_regress, "grouped not slower than ungrouped (> 3%%) on disjoint routing (U == P), R = 8");
    FitqMoeP6vOpts o = g_gpu->p6v.opts();
    o.grouped = true;
    o.strict = false;
    g_gpu->p6v.set_opts(o);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::printf("=== dynamo FITQ Phase V MoE decode (tests/test_fitq_p6v_moe_dec) ===\n");
        Gpu gpu;
        g_gpu = &gpu;
        Fx fx;
        g_fx = &fx;
        Status st = MetalDevice::create(&gpu.dev);
        if (!st.ok()) {
            std::printf("SKIP: no Metal 4 device (%s)\n", st.message.c_str());
            return 77;
        }
        if (!gpu.dev->caps().supports_nax) {
            std::printf("SKIP: device %s has no NAX (Apple M5+ required)\n", gpu.dev->caps().name.c_str());
            return 77;
        }
        EngineConfig cfg{};
        const char* only = nullptr;
        for (int i = 1; i < argc; ++i) {
            const size_t n = std::strlen(argv[i]);
            if (n > 9 && std::strcmp(argv[i] + n - 9, ".metallib") == 0) {
                cfg.metallib_path = argv[i];
            } else {
                only = argv[i];
            }
        }
        std::string path;
        st = resolve_metallib_path(cfg, "qwen4.metallib", &path);
        if (st.ok()) st = gpu.dev->load_metallib(path);
        if (st.ok()) st = MetalCommandStream::create(*gpu.dev, kMaxArgTableSlots, &gpu.stream);
        if (st.ok()) st = gpu.fk.init(*gpu.dev);
        if (st.ok()) st = gpu.p6v.init(*gpu.dev, FitqMoeP6vOpts{});
        if (st.ok()) st = gpu.dev->get_pipeline("qw4_moe_combine", &gpu.qw4_combine);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: setup: %s\n", st.message.c_str());
            return 1;
        }
        for (int k = 0; k < int(kFitqMoeP6vKernelCount); ++k) {
            MetalPipeline pl;
            st = gpu.p6v.pipeline(static_cast<FitqMoeP6vKernel>(k), &pl);
            if (!report(st.ok(), "pipeline %s (max threads/TG %u)", fitq_moe_p6v_kernel_name(static_cast<FitqMoeP6vKernel>(k)),
                        pl.max_threads_per_threadgroup)) {
                std::printf("  %s\n", st.message.c_str());
            }
        }
        std::printf("Device: %s | metallib: %s\n", gpu.dev->caps().name.c_str(), path.c_str());
        fx_init();
        {
            const Status rs = run_frame([&](MetalCommandStream& s) -> Status {
                FitqRotInArgs ri;
                ri.x = fx.x.view();
                ri.sign_bits = fx.sgu.view();
                ri.x_rot = fx.xrot.view();
                ri.rows = RMAX;
                ri.cols = D;
                ri.rot_in = 2048;
                ri.x_stride = D;
                ri.out_stride = D;
                return gpu.fk.rot_in(s, ri);
            });
            if (!rs.ok()) {
                std::fprintf(stderr, "FAIL: rot_in: %s\n", rs.message.c_str());
                return 1;
            }
        }
        const bool do_check = only == nullptr || std::strcmp(only, "check") == 0;
        const bool do_sweep = only != nullptr && std::strcmp(only, "sweep") == 0;
        const bool do_bench = only == nullptr || std::strcmp(only, "bench") == 0 || do_sweep;
        const bool do_grp = only != nullptr && std::strcmp(only, "grp") == 0;
        if (do_check) {
            std::printf("\n-- G0: strict tolerance, LEG 0-bit, rows-exact (E=%u D=%u I=%u top_k=%u)\n", E, D, I, TOPK);
            for (int c = 0; c < 9; ++c) {
                if (!check_config(c)) break;
            }
            std::printf("\n-- G0 grouped verify: grouped == ungrouped run(), 0-bit; grouped rows-exact\n");
            for (int c = 0; c < 10; ++c) {
                if (!check_grouped(c)) break;
            }
        }
        if (do_bench) bench(!do_sweep);
        if (do_grp) bench_grp();
        std::printf("\n=== FITQ p6v summary: %d checks, %d failures ===\n", g_checks, g_failures);
        g_gpu = nullptr;
        g_fx = nullptr;
        if (g_checks <= 1) {
            std::printf("FAILED (no checks ran)\n");
            return 1;
        }
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        return g_failures == 0 ? 0 : 1;
    }
}

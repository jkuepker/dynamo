// shaders/qwen4/qw4_dq_moe.metal — STRICT (-fno-fast-math: no nax/prefill/screen in the file name) rows-exact
// DynamoQ routed-expert MoE for decode / verify / batched decode (spec §3.2, §3.4; P = R * top_k <= 128 pairs,
// R = 1..8 verify rows or B = 1..16 batched slots x top-8).
//
//   qw4_dq_moe_plan           : valid (row, slot) pairs sorted ascending by (expert, pair) and grouped per expert into
//                               chunks of <= 8 pairs (`uint4 {expert, pair_offset, count, bits}`), one group list per
//                               bit-width bucket (INT8 / INT4 / INT2) + group counts / grids (batched decode, P > 64).
//   qw4_dq_moe_gate_up_{bits} : per (128-wide block of I, pair or group): g = rA(W''_g x~), u = rA(W''_u x~) over the
//                               PRE-ROTATED FP32 x~ = H_128(σ_gu ⊙ x) (ONE rotation per row shared by all top-k experts
//                               and the shared expert), h = rA(rA(silu(g)) * u) (== qw4_swiglu), then IN REGISTERS the
//                               unnormalized h~ = H_128(σ_dn ⊙ h) of that block (dyn_wht.h, NORM = false, σ_dn from
//                               dq_splitmix64 / SIGN_BITS exactly as dyn_dq_wht128_rows) -> FP32 h~ [P, I]. No extra
//                               dispatch for the down-input rotation.
//   qw4_dq_moe_down_{bits}    : y = rA(W''_d h~), y_e = rA(y * w[pair]) -> BF16 [P, D] (pair-major), then the existing
//                               qw4_moe_combine (ascending-expert FP32 sum + shared expert + HcWrite) — identical
//                               combine semantics to the FP8 / FITQ paths.
//
// Work assignment (direct dispatches, grid.y = P; no indirect arguments, no entry barrier):
//   * DIRECT (default, decode / verify P <= 64): threadgroup y serves pair y (expert ids[y]; threadgroups of an invalid
//     pair or of another bit-width bucket exit on their first instruction). Two pairs of one expert re-read the
//     expert's lines (the second from the SLC) — rare at decode (E = 256, top-8).
//   * PLAN (Qw4DqMoeParams.flags & QW4_DQ_MOE_FLAG_USE_PLAN; batched decode P > 64): threadgroup y serves group y of the
//     qw4_dq_moe_plan list (<= 8 pairs of one expert, walked one pair at a time while the lines are cache-hot).
// A pair's h~ / y_e rows are written at its own pair index by the same operation sequence in both modes => identical.
//
// Arithmetic: weights stream as 16-byte `uint4` chunks (16 INT8 | 32 INT4 | 64 INT2), LG = min(8, pow2floor(chunks
// per row)) lanes per weight row (one 128-B line per row per step), 32-bit words unpacked on the fly:
// p4 = fma(float4(q4), x4, p4) (fixed element order), pr = (p4.x + p4.y) + (p4.z + p4.w), acc = fma(pr, s[n, g], acc)
// with chunks (hence groups g) ascending per lane, then a fixed simd_shuffle_xor tree over the LG lanes (qw4_dq_row).
// ONE row per LG-lane slot (minimum registers): gate_up 1024 threads = 128 slots = the gate rows then the up rows of
// one 128-wide h block (contiguous 128-row slabs of gate_q, then up_q); down 1024 threads = 128 contiguous output rows
// per threadgroup. LG depends only on (K, bits) — never on R, B, the threadgroup size, the grouping mode or the
// bucket => row r of an R-row dispatch == the 1-row dispatch and B = 1..16 batched == B = 1, 0-bit.
//
// Buffers / grids: see each kernel. Params: Qw4DqMoeParams (qw4_dq_moe.h).

#include "qw4_dq_moe.h"
#include "dyn_dq.h"

static inline char4 qw4_dq_c4(uint v) { return as_type<char4>(v); }

// ---------------------------------------------------------------------------------------------------------
// 16-byte chunk dot over NR weight rows (exact two's complement, |q| <= 128 exact in fp16; per-row fma order
// identical to the dyn_dq_gemv helpers).
// ---------------------------------------------------------------------------------------------------------
template <uint BITS, uint NR>
static inline void qw4_dq_dot(thread const uint4* w, device const float4* xp, thread float* out) {
    float4 p[NR];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        p[nr] = float4(0.0f);
    }
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 4u; ++j) {
        if constexpr (BITS == 8u) {
            const float4 a = xp[j];  // elements 4j .. 4j+3
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                p[nr] = fma(float4(half4(qw4_dq_c4(w[nr][j]))), a, p[nr]);
            }
        } else if constexpr (BITS == 4u) {
            const float4 a0 = xp[2u * j + 0u];  // elements 8j + 0..3
            const float4 a1 = xp[2u * j + 1u];  // elements 8j + 4..7
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                const uint wj = w[nr][j];
                const char4 lo = qw4_dq_c4((wj & 0x0F0F0F0Fu) << 4) >> 4;  // elements 8j + {0, 2, 4, 6}
                const char4 hi = qw4_dq_c4(wj & 0xF0F0F0F0u) >> 4;         // elements 8j + {1, 3, 5, 7}
                p[nr] = fma(float4(half4(char4(lo.x, hi.x, lo.y, hi.y))), a0, p[nr]);
                p[nr] = fma(float4(half4(char4(lo.z, hi.z, lo.w, hi.w))), a1, p[nr]);
            }
        } else {
            const float4 a = xp[4u * j + 0u];
            const float4 b = xp[4u * j + 1u];
            const float4 c = xp[4u * j + 2u];
            const float4 d = xp[4u * j + 3u];
            const float4 x0 = float4(a.x, b.x, c.x, d.x);
            const float4 x1 = float4(a.y, b.y, c.y, d.y);
            const float4 x2 = float4(a.z, b.z, c.z, d.z);
            const float4 x3 = float4(a.w, b.w, c.w, d.w);
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                const uint wj = w[nr][j];  // 2-bit fields, LSB-first: field t of byte i = element 16j + 4i + t
                p[nr] = fma(float4(qw4_dq_c4((wj & 0x03030303u) << 6) >> 6), x0, p[nr]);
                p[nr] = fma(float4(qw4_dq_c4((wj & 0x0C0C0C0Cu) << 4) >> 6), x1, p[nr]);
                p[nr] = fma(float4(qw4_dq_c4((wj & 0x30303030u) << 2) >> 6), x2, p[nr]);
                p[nr] = fma(float4(qw4_dq_c4(wj & 0xC0C0C0C0u) >> 6), x3, p[nr]);
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        out[nr] = (p[nr].x + p[nr].y) + (p[nr].z + p[nr].w);
    }
}

// LG = min(lg_max, pow2floor(chunks per row)).
static inline uint qw4_dq_lg_max(uint chunks, uint lg_max) {
    uint l = lg_max;
    while (l > chunks && l > 1u) {
        l >>= 1;
    }
    return l;
}
static inline uint qw4_dq_lg(uint chunks) { return qw4_dq_lg_max(chunks, QW4_DQ_MOE_LG_MAX); }

static inline uint qw4_dq_bucket(uint bits) { return bits == 8u ? 0u : (bits == 4u ? 1u : (bits == 2u ? 2u : 3u)); }

// Down output rows per threadgroup at `threads` threads (simdgroups x 32 / LG slots, one row per slot).
static inline uint qw4_dq_dn_rows_per_tg(uint bits, uint k, uint threads) {
    const uint cpr = k * bits / 8u / 16u;
    return (threads / 32u) * (32u / qw4_dq_lg(cpr));
}

// ---------------------------------------------------------------------------------------------------------
// Plan. Grid 1 x 32 threads (thread 0 works; P <= 128 insertion sort is O(P^2) worst case, ~0.1% of a layer).
// Buffers: 0 ids (int [P]) | 1 refs (Qw4DqExpertRef [E]) | 2 plan (QW4_DQ_PLAN_* layout) | 3 Qw4DqMoeParams.
// ind_{gu,dn}[3 b + 1] = number of groups of bucket b (read by the USE_PLAN dispatches).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_dq_moe_plan(device const int*            ids  [[buffer(0)]],
                            device const Qw4DqExpertRef* refs [[buffer(1)]],
                            device uchar*                plan [[buffer(2)]],
                            constant Qw4DqMoeParams&     p    [[buffer(3)]],
                            uint                         tid  [[thread_index_in_threadgroup]]) {
    if (tid != 0u) {
        return;
    }
    device uint*  pairs = reinterpret_cast<device uint*>(plan + QW4_DQ_PLAN_PAIRS_OFF);
    device uint4* g_gu  = reinterpret_cast<device uint4*>(plan + QW4_DQ_PLAN_GU_OFF);
    device uint4* g_dn  = reinterpret_cast<device uint4*>(plan + QW4_DQ_PLAN_DN_OFF);
    device uint*  i_gu  = reinterpret_cast<device uint*>(plan + QW4_DQ_PLAN_IND_GU_OFF);
    device uint*  i_dn  = reinterpret_cast<device uint*>(plan + QW4_DQ_PLAN_IND_DN_OFF);
    const uint P = min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS);
    int  key_e[QW4_DQ_MOE_MAX_PAIRS];
    uint val_p[QW4_DQ_MOE_MAX_PAIRS];
    uint nvalid = 0u;
    for (uint pair = 0u; pair < P; ++pair) {
        const int e = ids[pair];
        if (e < 0 || uint(e) >= p.n_experts) {
            continue;
        }
        uint j = nvalid;
        while (j > 0u && key_e[j - 1u] > e) {  // stable: equal experts keep ascending pair order
            key_e[j] = key_e[j - 1u];
            val_p[j] = val_p[j - 1u];
            --j;
        }
        key_e[j] = e;
        val_p[j] = pair;
        ++nvalid;
    }
    for (uint i = 0u; i < nvalid; ++i) {
        pairs[i] = val_p[i];
    }
    uint cnt_gu[QW4_DQ_MOE_BUCKETS] = {0u, 0u, 0u};
    uint cnt_dn[QW4_DQ_MOE_BUCKETS] = {0u, 0u, 0u};
    uint i = 0u;
    while (i < nvalid) {
        const int e = key_e[i];
        uint j = i + 1u;
        while (j < nvalid && key_e[j] == e) {
            ++j;
        }
        const uint bgu = refs[e].bits_gu;
        const uint bdn = refs[e].bits_dn;
        const uint kgu = qw4_dq_bucket(bgu);
        const uint kdn = qw4_dq_bucket(bdn);
        for (uint off = i; off < j; off += QW4_DQ_MOE_GROUP_ROWS) {
            const uint cnt = min(QW4_DQ_MOE_GROUP_ROWS, j - off);
            if (kgu < QW4_DQ_MOE_BUCKETS && cnt_gu[kgu] < QW4_DQ_MOE_MAX_PAIRS) {
                g_gu[kgu * QW4_DQ_MOE_MAX_PAIRS + cnt_gu[kgu]++] = uint4(uint(e), off, cnt, bgu);
            }
            if (kdn < QW4_DQ_MOE_BUCKETS && cnt_dn[kdn] < QW4_DQ_MOE_MAX_PAIRS) {
                g_dn[kdn * QW4_DQ_MOE_MAX_PAIRS + cnt_dn[kdn]++] = uint4(uint(e), off, cnt, bdn);
            }
        }
        i = j;
    }
    const uint bits_of[QW4_DQ_MOE_BUCKETS] = {8u, 4u, 2u};
    for (uint b = 0u; b < QW4_DQ_MOE_BUCKETS; ++b) {
        const uint rpt = qw4_dq_dn_rows_per_tg(bits_of[b], p.d_ff, QW4_DQ_MOE_DN_THREADS);
        i_gu[b * 3u + 0u] = cnt_gu[b] != 0u ? p.d_ff / QW4_DQ_MOE_BLOCK : 0u;
        i_gu[b * 3u + 1u] = cnt_gu[b];
        i_gu[b * 3u + 2u] = 1u;
        i_dn[b * 3u + 0u] = cnt_dn[b] != 0u ? (p.d_model + rpt - 1u) / rpt : 0u;
        i_dn[b * 3u + 1u] = cnt_dn[b];
        i_dn[b * 3u + 2u] = 1u;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Work item of threadgroup y (threadgroup-uniform; every thread reads it directly — no barrier).
// ---------------------------------------------------------------------------------------------------------
struct Qw4DqWork {
    uint expert;
    uint count;      // 0: nothing to do
    uint pair_off;   // PLAN: offset into the sorted pair list
    bool use_plan;
};

template <bool GU, uint BITS>
static inline Qw4DqWork qw4_dq_work(device const int* ids, device const Qw4DqExpertRef* refs, device const uchar* plan,
                                    constant Qw4DqMoeParams& p, uint y) {
    Qw4DqWork w;
    w.expert = 0u;
    w.count = 0u;
    w.pair_off = 0u;
    w.use_plan = (p.flags & QW4_DQ_MOE_FLAG_USE_PLAN) != 0u;
    if (w.use_plan) {
        const uint bucket = qw4_dq_bucket(BITS);
        device const uint* ind =
            reinterpret_cast<device const uint*>(plan + (GU ? QW4_DQ_PLAN_IND_GU_OFF : QW4_DQ_PLAN_IND_DN_OFF));
        if (y < ind[bucket * 3u + 1u]) {
            device const uint4* groups =
                reinterpret_cast<device const uint4*>(plan + (GU ? QW4_DQ_PLAN_GU_OFF : QW4_DQ_PLAN_DN_OFF));
            const uint4 grp = groups[bucket * QW4_DQ_MOE_MAX_PAIRS + y];
            if (grp.w == BITS && grp.z <= QW4_DQ_MOE_GROUP_ROWS && grp.x < p.n_experts) {
                w.expert = grp.x;
                w.count = grp.z;
                w.pair_off = grp.y;
            }
        }
    } else if (y < min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS)) {
        const int e = ids[y];
        if (e >= 0 && uint(e) < p.n_experts && (GU ? refs[e].bits_gu : refs[e].bits_dn) == BITS) {
            w.expert = uint(e);
            w.count = 1u;
        }
    }
    return w;
}

static inline uint qw4_dq_work_pair(Qw4DqWork w, device const uchar* plan, uint y, uint r) {
    return w.use_plan ? reinterpret_cast<device const uint*>(plan + QW4_DQ_PLAN_PAIRS_OFF)[w.pair_off + r] : y;
}

// One weight row (K = CPR 16-B chunks) dotted with x: LG lanes, chunks ascending per lane, xor tree. Every lane of
// the LG-lane slot returns the full sum. Shared by gate_up and down (one row per slot keeps both kernels at minimum
// register pressure -> 1024-thread threadgroups at full occupancy).
template <uint BITS>
static inline float qw4_dq_row(device const uchar* wrow, device const ushort* srow, bool ok, device const float* xr,
                               uint li, uint LG, uint CPR, uint G, bool bf) {
    constexpr uint EPC = 128u / BITS;
    float acc = 0.0f;
    for (uint c = li; c < CPR; c += LG) {
        const uint k0 = c * EPC;
        const uint4 w = ok ? *reinterpret_cast<device const uint4*>(wrow + ulong(c) * 16ul) : uint4(0u);
        const float sc = ok ? dq_scale(srow[k0 / G], bf) : 0.0f;
        float d;
        qw4_dq_dot<BITS, 1u>(&w, reinterpret_cast<device const float4*>(xr + k0), &d);
        acc = fma(d, sc, acc);
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        acc += simd_shuffle_xor(acc, ushort(o));
    }
    return acc;
}

// ---------------------------------------------------------------------------------------------------------
// gate_up + SwiGLU + fused down-input WHT-128.
// Direct grid {I / 128, P, 1} x 1024 threads (the host falls back to 512 / 256 if the pipeline cannot run 1024; the
// kernel is thread-count agnostic, >= 8 simdgroups); static threadgroup memory 8 x 128 FP32.
// Buffers: 0 refs | 1 x~ (FP32 [R, x_stride]) | 2 plan (USE_PLAN; else any buffer) | 3 h~ (FP32 [P, I]) | 4 σ_dn
//          SIGN_BITS (sign_mode 1, else any buffer) | 5 ids (int [P]) | 6 Qw4DqMoeParams.
// Params flags bit QW4_DQ_MOE_FLAG_NO_WHT (tests only): store the pre-rotation h instead of h~.
// ---------------------------------------------------------------------------------------------------------
template <uint BITS>
static inline void qw4_dq_gu(device const Qw4DqExpertRef* refs, device const float* xt, device const uchar* plan,
                             device float* ht, device const uint* sign_bits, device const int* ids,
                             constant Qw4DqMoeParams& p, uint2 tg, uint sg, uint nsg, uint lane,
                             threadgroup float* hbuf) {
    const Qw4DqWork wk = qw4_dq_work<true, BITS>(ids, refs, plan, p, tg.y);
    if (wk.count == 0u) {
        return;  // threadgroup-uniform
    }
    device const Qw4DqExpertRef& ref = refs[wk.expert];
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint G = ref.group_gu;
    const uint KG = D / G;
    const uint RB = D * BITS / 8u;
    const uint CPR = RB / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint NSLOT = nsg * SLOTS;  // 128 at 1024 threads / LG = 8: one h element per slot
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    const uint n0 = tg.x * QW4_DQ_MOE_BLOCK;

    for (uint r = 0u; r < wk.count; ++r) {  // threadgroup-uniform
        const uint pair = qw4_dq_work_pair(wk, plan, tg.y, r);
        device const float* xr = xt + ulong(pair / p.top_k) * ulong(p.x_stride);
        for (uint s0 = 0u; s0 < QW4_DQ_MOE_BLOCK; s0 += NSLOT) {  // threadgroup-uniform (1 pass at 1024 threads)
            const uint sid = s0 + sg * SLOTS + slot;
            const bool ok = sid < QW4_DQ_MOE_BLOCK;
            const ulong n = ulong(n0 + (ok ? sid : 0u));
            const float gv = qw4_dq_row<BITS>(ref.gate_q + n * ulong(RB), ref.gate_s + n * ulong(KG), ok, xr, li, LG,
                                              CPR, G, bf);
            const float uv = qw4_dq_row<BITS>(ref.up_q + n * ulong(RB), ref.up_s + n * ulong(KG), ok, xr, li, LG, CPR,
                                              G, bf);
            if (ok && li == 0u) {  // == qw4_swiglu: h = rA(rA(silu(g)) * u)
                hbuf[r * QW4_DQ_MOE_BLOCK + sid] = qw4_rA(qw4_rA(qw4_silu(qw4_rA(gv))) * qw4_rA(uv));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= wk.count) {
        return;  // simdgroup-uniform: simdgroup j finishes pair j
    }
    const uint pair = qw4_dq_work_pair(wk, plan, tg.y, sg);
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = hbuf[sg * QW4_DQ_MOE_BLOCK + 4u * lane + i];
    }
    if ((p.flags & QW4_DQ_MOE_FLAG_NO_WHT) == 0u) {
        const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), n0 + 4u * lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = dq_sign_apply(v[i], (sb >> i) & 1u);
        }
        dyn_wht_sg<128u, false>(v, lane);
    }
    *reinterpret_cast<device float4*>(ht + ulong(pair) * ulong(I) + n0 + 4u * lane) = float4(v[0], v[1], v[2], v[3]);
}

// ---------------------------------------------------------------------------------------------------------
// down + routing weight. Direct grid {ceil(D / rows_per_tg), P, 1} x 1024 threads: one row per LG-lane slot,
// rows_per_tg = (threads / 32) x (32 / LG) contiguous output rows (128 at LG = 8: I = 512 INT8 / INT4). The host
// falls back to 512 / 256 threads (and recomputes grid.x) if the pipeline cannot run 1024; the kernel is thread-count
// agnostic and per-row arithmetic does not depend on the threadgroup size.
// Buffers: 0 refs | 1 h~ (FP32 [P, I]) | 2 plan (USE_PLAN; else any buffer) | 3 w (BF16 [P] routing weights)
//          | 4 y_e (BF16 [P, D]) | 5 ids (int [P]) | 6 params.
// ---------------------------------------------------------------------------------------------------------
template <uint BITS>
static inline void qw4_dq_dn(device const Qw4DqExpertRef* refs, device const float* ht, device const uchar* plan,
                             device const ushort* wts, device ushort* ye, device const int* ids,
                             constant Qw4DqMoeParams& p, uint2 tg, uint sg, uint nsg, uint lane) {
    const Qw4DqWork wk = qw4_dq_work<false, BITS>(ids, refs, plan, p, tg.y);
    if (wk.count == 0u) {
        return;  // threadgroup-uniform
    }
    device const Qw4DqExpertRef& ref = refs[wk.expert];
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint G = ref.group_dn;
    const uint KG = I / G;
    const uint RB = I * BITS / 8u;
    const uint CPR = RB / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n_raw = tg.x * (nsg * SLOTS) + sg * SLOTS + slot;
    const bool ok = n_raw < D;
    const ulong n = ulong(ok ? n_raw : 0u);
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    device const uchar* wrow = ref.down_q + n * ulong(RB);
    device const ushort* srow = ref.down_s + n * ulong(KG);

    for (uint r = 0u; r < wk.count; ++r) {  // threadgroup-uniform
        const uint pair = qw4_dq_work_pair(wk, plan, tg.y, r);
        const float y = qw4_dq_row<BITS>(wrow, srow, ok, ht + ulong(pair) * ulong(I), li, LG, CPR, G, bf);
        if (ok && li == 0u) {  // y_e = rA(rA(Wd h) * w)
            ye[ulong(pair) * ulong(D) + n] = qw4_f2bf(qw4_rA(y) * qw4_bf2f(wts[pair]));
        }
    }
}

#define QW4_DQ_MOE_KERNELS(SUF, BITS)                                                                               \
    [[max_total_threads_per_threadgroup(QW4_DQ_MOE_GU_THREADS)]]                                                    \
    kernel void qw4_dq_moe_gate_up_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                          \
                                         device const float* xt [[buffer(1)]],                                     \
                                         device const uchar* plan [[buffer(2)]],                                   \
                                         device float* ht [[buffer(3)]],                                           \
                                         device const uint* sign_bits [[buffer(4)]],                               \
                                         device const int* ids [[buffer(5)]],                                      \
                                         constant Qw4DqMoeParams& p [[buffer(6)]],                                 \
                                         uint2 tg [[threadgroup_position_in_grid]],                                \
                                         uint sg [[simdgroup_index_in_threadgroup]],                               \
                                         uint nsg [[simdgroups_per_threadgroup]],                                  \
                                         uint lane [[thread_index_in_simdgroup]]) {                                \
        threadgroup float hbuf[QW4_DQ_MOE_GROUP_ROWS * QW4_DQ_MOE_BLOCK];                                           \
        qw4_dq_gu<BITS>(refs, xt, plan, ht, sign_bits, ids, p, tg, sg, nsg, lane, hbuf);                           \
    }                                                                                                               \
    [[max_total_threads_per_threadgroup(QW4_DQ_MOE_DN_THREADS)]]                                                    \
    kernel void qw4_dq_moe_down_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                             \
                                      device const float* ht [[buffer(1)]],                                        \
                                      device const uchar* plan [[buffer(2)]],                                      \
                                      device const ushort* wts [[buffer(3)]],                                      \
                                      device ushort* ye [[buffer(4)]],                                             \
                                      device const int* ids [[buffer(5)]],                                         \
                                      constant Qw4DqMoeParams& p [[buffer(6)]],                                    \
                                      uint2 tg [[threadgroup_position_in_grid]],                                   \
                                      uint sg [[simdgroup_index_in_threadgroup]],                                  \
                                      uint nsg [[simdgroups_per_threadgroup]],                                     \
                                      uint lane [[thread_index_in_simdgroup]]) {                                   \
        qw4_dq_dn<BITS>(refs, ht, plan, wts, ye, ids, p, tg, sg, nsg, lane);                                       \
    }

QW4_DQ_MOE_KERNELS(i8, 8u)
QW4_DQ_MOE_KERNELS(i4, 4u)
QW4_DQ_MOE_KERNELS(i2, 2u)

// ---------------------------------------------------------------------------------------------------------
// DynamoQ WHT-INT8 lm_head -> Q4-g64 draft head (load time, once). The Q4 head lives in the SAME rotated basis as
// the INT8 head, so every Q4 consumer rotates its BF16 input with the lm_head σ first (x~ = H_128(σ ⊙ x)).
// value(n, k) = float(q[n, k]) * s[n, k / group]; per 64-group: sh = half(amax / 7), q4 = clamp(rint(v / sh), -7, 7)
// (bit-identical recipe to qw4_head_quantize_q4_g64 / _plain8: rint(float(q) * (s / sh))).
// Grid ceil(V * D / 64 / 256) x 256. Buffers: 0 q INT8 [V, D] | 1 scales F16|BF16 [V, D / group] | 2 q4 U8 [V, D / 2]
// | 3 sc F16 [V, D / 64] | 4 Qw4DqHeadQ4Params.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_dq_head_quantize_q4_g64_i8(device const uchar*          wq  [[buffer(0)]],
                                           device const ushort*         ws  [[buffer(1)]],
                                           device uchar*                q4  [[buffer(2)]],
                                           device half*                 sc  [[buffer(3)]],
                                           constant Qw4DqHeadQ4Params&  p   [[buffer(4)]],
                                           uint                         gid [[thread_position_in_grid]]) {
    const ulong ngroups = ulong(p.vocab) * ulong(p.groups);
    if (ulong(gid) >= ngroups) {
        return;
    }
    const ulong n = ulong(gid) / ulong(p.groups);
    const ulong g = ulong(gid) % ulong(p.groups);
    const uint kg = p.d / p.group_size;
    const ulong sidx = n * ulong(kg) + (g * 64ul) / ulong(p.group_size);
    const float scale = dq_scale(ws[sidx], p.scale_bf16 != 0u);
    const bool sr_ok = qw4_bits_isfinite(scale);
    const ulong e0 = n * ulong(p.d) + g * 64ul;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(wq + e0);
    uint words[16];
    uint amax_q = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint4 v = w4[i];
        words[i * 4u + 0u] = v.x;
        words[i * 4u + 1u] = v.y;
        words[i * 4u + 2u] = v.z;
        words[i * 4u + 3u] = v.w;
    }
    for (uint i = 0u; i < 16u; ++i) {
        const char4 c = qw4_dq_c4(words[i]);
        for (uint b = 0u; b < 4u; ++b) {
            const int q = int(c[b]);
            amax_q = max(amax_q, uint(q < 0 ? -q : q));
        }
    }
    const float amax = float(amax_q) * fabs(scale);
    const half  sh = half(amax * (1.0f / 7.0f));
    const float sf = float(sh);
    const bool  ok = sr_ok && amax_q != 0u && qw4_bits_isfinite(sf) && sf > 0.0f;
    const float inv = ok ? (scale / sf) : 0.0f;
    sc[gid] = ok ? sh : half(0.0f);
    device uint4* o4 = reinterpret_cast<device uint4*>(q4 + e0 / 2ul);
    for (uint i = 0u; i < 2u; ++i) {
        uint out_words[4];
        for (uint k = 0u; k < 4u; ++k) {
            uint ow = 0u;
            for (uint h = 0u; h < 2u; ++h) {
                const char4 c = qw4_dq_c4(words[i * 8u + k * 2u + h]);
                for (uint m = 0u; m < 2u; ++m) {
                    const int q0 = ok ? int(clamp(rint(float(c[2u * m + 0u]) * inv), -7.0f, 7.0f)) : 0;
                    const int q1 = ok ? int(clamp(rint(float(c[2u * m + 1u]) * inv), -7.0f, 7.0f)) : 0;
                    ow |= ((uint(q0) & 0xFu) | ((uint(q1) & 0xFu) << 4)) << (8u * (2u * h + m));
                }
            }
            out_words[k] = ow;
        }
        o4[i] = uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    }
}

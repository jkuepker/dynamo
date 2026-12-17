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
// Plan, parallel (P6M): byte-identical output to qw4_dq_moe_plan (same 4-buffer ABI, same bytes written: pairs[0, nvalid),
// the group lists, ind_{gu,dn}) in O(P) per thread instead of an O(P^2) scalar insertion sort on one lane.
// Grid 1 x 128 threads (one thread per pair slot; QW4_DQ_MOE_MAX_PAIRS == 128), 1 KiB threadgroup memory, 2 barriers:
//   1. tg_e[t] = expert of pair t (or -1: invalid / t >= P).
//   2. pair t (valid): lt = #valid pairs with a smaller expert, eqb = #pairs of the same expert before t, eqt = #pairs of
//      the same expert => stable rank = lt + eqb (== the insertion-sort position), pairs[rank] = t. A pair with
//      eqb % GROUP_ROWS == 0 leads the group {expert, rank, min(GROUP_ROWS, eqt - eqb), bits} (== the legacy chunking).
//   3. a leader's index in its bit-width bucket = #leaders of the same bucket at a smaller sorted position (gate_up and
//      down buckets counted separately: bits_gu != bits_dn is legal); threads 0..2 count each bucket's groups.
// ---------------------------------------------------------------------------------------------------------
#define QW4_DQ_P6M_PLAN_THREADS 128u
#define QW4_DQ_P6M_PLAN_NONE    0xFFFFFFFFu

[[max_total_threads_per_threadgroup(QW4_DQ_P6M_PLAN_THREADS)]]
kernel void qw4_dq_moe_plan_p6m(device const int*            ids  [[buffer(0)]],
                                device const Qw4DqExpertRef* refs [[buffer(1)]],
                                device uchar*                plan [[buffer(2)]],
                                constant Qw4DqMoeParams&     p    [[buffer(3)]],
                                uint                         tid  [[thread_index_in_threadgroup]]) {
    threadgroup int  tg_e[QW4_DQ_P6M_PLAN_THREADS];
    threadgroup uint tg_lead[QW4_DQ_P6M_PLAN_THREADS];  // per sorted position: kgu | kdn << 8 (leaders), else NONE
    device uint*  pairs = reinterpret_cast<device uint*>(plan + QW4_DQ_PLAN_PAIRS_OFF);
    device uint4* g_gu  = reinterpret_cast<device uint4*>(plan + QW4_DQ_PLAN_GU_OFF);
    device uint4* g_dn  = reinterpret_cast<device uint4*>(plan + QW4_DQ_PLAN_DN_OFF);
    device uint*  i_gu  = reinterpret_cast<device uint*>(plan + QW4_DQ_PLAN_IND_GU_OFF);
    device uint*  i_dn  = reinterpret_cast<device uint*>(plan + QW4_DQ_PLAN_IND_DN_OFF);
    const uint P = min(min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS), QW4_DQ_P6M_PLAN_THREADS);
    int e = -1;
    if (tid < P) {
        const int v = ids[tid];
        e = (v >= 0 && uint(v) < p.n_experts) ? v : -1;
    }
    const bool valid = e >= 0;
    if (tid < QW4_DQ_P6M_PLAN_THREADS) {
        tg_e[tid] = e;
        tg_lead[tid] = QW4_DQ_P6M_PLAN_NONE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nvalid = 0u, lt = 0u, eqb = 0u, eqt = 0u;
    for (uint j = 0u; j < P; ++j) {
        const int ej = tg_e[j];
        nvalid += ej >= 0 ? 1u : 0u;
        lt += (ej >= 0 && ej < e) ? 1u : 0u;  // e == -1 (invalid) => never true
        eqb += (valid && ej == e && j < tid) ? 1u : 0u;
        eqt += (valid && ej == e) ? 1u : 0u;
    }
    const uint rank = lt + eqb;
    const bool lead = valid && (eqb % QW4_DQ_MOE_GROUP_ROWS) == 0u;
    uint bgu = 0u, bdn = 0u, kgu = QW4_DQ_MOE_BUCKETS, kdn = QW4_DQ_MOE_BUCKETS;
    if (valid) {
        pairs[rank] = tid;
    }
    if (lead) {
        bgu = refs[e].bits_gu;
        bdn = refs[e].bits_dn;
        kgu = qw4_dq_bucket(bgu);
        kdn = qw4_dq_bucket(bdn);
        tg_lead[rank] = kgu | (kdn << 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lead) {
        uint igu = 0u, idn = 0u;
        for (uint s = 0u; s < rank; ++s) {
            const uint l = tg_lead[s];
            if (l != QW4_DQ_P6M_PLAN_NONE) {
                igu += (l & 0xFFu) == kgu ? 1u : 0u;
                idn += ((l >> 8) & 0xFFu) == kdn ? 1u : 0u;
            }
        }
        const uint cnt = min(QW4_DQ_MOE_GROUP_ROWS, eqt - eqb);
        if (kgu < QW4_DQ_MOE_BUCKETS && igu < QW4_DQ_MOE_MAX_PAIRS) {
            g_gu[kgu * QW4_DQ_MOE_MAX_PAIRS + igu] = uint4(uint(e), rank, cnt, bgu);
        }
        if (kdn < QW4_DQ_MOE_BUCKETS && idn < QW4_DQ_MOE_MAX_PAIRS) {
            g_dn[kdn * QW4_DQ_MOE_MAX_PAIRS + idn] = uint4(uint(e), rank, cnt, bdn);
        }
    }
    if (tid < QW4_DQ_MOE_BUCKETS) {
        const uint b = tid;
        uint cg = 0u, cd = 0u;
        for (uint s = 0u; s < nvalid; ++s) {
            const uint l = tg_lead[s];
            if (l != QW4_DQ_P6M_PLAN_NONE) {
                cg += (l & 0xFFu) == b ? 1u : 0u;
                cd += ((l >> 8) & 0xFFu) == b ? 1u : 0u;
            }
        }
        const uint bits = b == 0u ? 8u : (b == 1u ? 4u : 2u);
        const uint rpt = qw4_dq_dn_rows_per_tg(bits, p.d_ff, QW4_DQ_MOE_DN_THREADS);
        i_gu[b * 3u + 0u] = cg != 0u ? p.d_ff / QW4_DQ_MOE_BLOCK : 0u;
        i_gu[b * 3u + 1u] = cg;
        i_gu[b * 3u + 2u] = 1u;
        i_dn[b * 3u + 0u] = cd != 0u ? (p.d_model + rpt - 1u) / rpt : 0u;
        i_dn[b * 3u + 1u] = cd;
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

// Single-pass paired dot sharing ONE xr load across two weight rows (gate/up at the same output row, or
// two consecutive output rows of down/sh_down). Exact same per-row fma chain + xor tree => 0-bit identical.
template <uint BITS>
static inline void qw4_dq_row_nr2_bf(device const uchar* wrow0, device const ushort* srow0, bool ok0,
                                     device const uchar* wrow1, device const ushort* srow1, bool ok1,
                                     device const float* xr, uint li, uint LG, uint CPR, uint G, bool bf0, bool bf1,
                                     thread float* out0, thread float* out1) {
    constexpr uint EPC = 128u / BITS;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint c = li; c < CPR; c += LG) {
        const uint k0 = c * EPC;
        const uint sidx = k0 / G;
        const uint4 w0 = ok0 ? *reinterpret_cast<device const uint4*>(wrow0 + ulong(c) * 16ul) : uint4(0u);
        const uint4 w1 = ok1 ? *reinterpret_cast<device const uint4*>(wrow1 + ulong(c) * 16ul) : uint4(0u);
        const float sc0 = ok0 ? dq_scale(srow0[sidx], bf0) : 0.0f;
        const float sc1 = ok1 ? dq_scale(srow1[sidx], bf1) : 0.0f;
        const uint4 w[2] = {w0, w1};
        float d[2];
        qw4_dq_dot<BITS, 2u>(w, reinterpret_cast<device const float4*>(xr + k0), d);
        acc0 = fma(d[0], sc0, acc0);
        acc1 = fma(d[1], sc1, acc1);
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        acc0 += simd_shuffle_xor(acc0, ushort(o));
        acc1 += simd_shuffle_xor(acc1, ushort(o));
    }
    *out0 = acc0;
    *out1 = acc1;
}

template <uint BITS>
static inline void qw4_dq_row_nr2(device const uchar* wrow0, device const ushort* srow0, bool ok0,
                                  device const uchar* wrow1, device const ushort* srow1, bool ok1,
                                  device const float* xr, uint li, uint LG, uint CPR, uint G, bool bf,
                                  thread float* out0, thread float* out1) {
    qw4_dq_row_nr2_bf<BITS>(wrow0, srow0, ok0, wrow1, srow1, ok1, xr, li, LG, CPR, G, bf, bf, out0, out1);
}

// Multi-row weight dot sharing ONE xr load across NR consecutive rows n0 .. n0+NR-1: exact same per-row fma chain
// and xor tree => 0-bit identical to qw4_dq_row<BITS> for any NR in {1, 2, 4}.
template <uint BITS, uint NR>
static inline void qw4_dq_row_n(device const uchar* wbase, device const ushort* sbase, uint n0, uint D, uint RB,
                                uint KG, device const float* xr, uint li, uint LG, uint CPR, uint G, bool bf,
                                thread float* out) {
    constexpr uint EPC = 128u / BITS;
    float acc[NR];
    bool ok[NR];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        acc[nr] = 0.0f;
        ok[nr] = (n0 + nr) < D;
    }
    for (uint c = li; c < CPR; c += LG) {
        const uint k0 = c * EPC;
        const uint sidx = k0 / G;
        uint4 w[NR];
        float sc[NR];
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            const ulong n = ulong(ok[nr] ? (n0 + nr) : 0u);
            w[nr] = ok[nr] ? *reinterpret_cast<device const uint4*>(wbase + n * ulong(RB) + ulong(c) * 16ul)
                           : uint4(0u);
            sc[nr] = ok[nr] ? dq_scale(sbase[n * ulong(KG) + sidx], bf) : 0.0f;
        }
        float d[NR];
        qw4_dq_dot<BITS, NR>(w, reinterpret_cast<device const float4*>(xr + k0), d);
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            acc[nr] = fma(d[nr], sc[nr], acc[nr]);
        }
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            acc[nr] += simd_shuffle_xor(acc[nr], ushort(o));
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        out[nr] = acc[nr];
    }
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
            float gv = 0.0f, uv = 0.0f;
            qw4_dq_row_nr2<BITS>(ref.gate_q + n * ulong(RB), ref.gate_s + n * ulong(KG), ok,
                                 ref.up_q + n * ulong(RB), ref.up_s + n * ulong(KG), ok,
                                 xr, li, LG, CPR, G, bf, &gv, &uv);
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
// Phase G: Zero-barrier small-TG gate_up (qw4_dq_moe_gu_nowht_q1_* + qw4_dq_moe_wht128), zero-barrier shared
// gate+up+SwiGLU (qw4_dq_sh_gu_nowht_* + qw4_dq_sh_wht128), and mixed-bit INT4+INT8 down_combine (rollback:
// DYNAMO_NO_P6G_MOE_OPT=1). All kernels are IEEE-strict:
//   * Routed gate_up (gu_nowht_q1 + moe_wht128) is 0-bit identical to qw4_dq_moe_gate_up_*.
//   * Shared gate+up (qw4_dq_sh_gu_nowht_*) and mixed down_combine (*_sh8) use Q=1 single-chain reduction
//     (0-bit rows-exact across all R=1..16+; not bitwise vs split-K dq_linear at 35B dims).
// ---------------------------------------------------------------------------------------------------------

// Shared paired gate+up row dot + SwiGLU BF16 store (Q = 1, 0 TG mem, 0 barriers).
template <uint BITS>
static inline void qw4_dq_gu_pair_swiglu_bf(device const uchar* wqg, device const ushort* wsg,
                                            device const uchar* wqu, device const ushort* wsu,
                                            device const float* xr, device ushort* hout,
                                            uint D, uint I, uint G, bool bf_g, bool bf_u, uint out_row,
                                            uint2 tg, uint sg, uint nsg, uint lane) {
    const uint KG = D / G;
    const uint RB = D * BITS / 8u;
    const uint CPR = RB / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n_raw = tg.x * (nsg * SLOTS) + sg * SLOTS + slot;
    const bool ok = n_raw < I;
    const ulong n = ulong(ok ? n_raw : 0u);

    float gv = 0.0f, uv = 0.0f;
    qw4_dq_row_nr2_bf<BITS>(wqg + n * ulong(RB), wsg + n * ulong(KG), ok,
                            wqu + n * ulong(RB), wsu + n * ulong(KG), ok,
                            xr, li, LG, CPR, G, bf_g, bf_u, &gv, &uv);
    if (ok && li == 0u) {
        hout[ulong(out_row) * ulong(I) + n] = qw4_f2bf(qw4_rA(qw4_rA(qw4_silu(qw4_rA(gv))) * qw4_rA(uv)));
    }
}

template <uint BITS>
static inline void qw4_dq_gu_pair_swiglu(device const uchar* wqg, device const ushort* wsg,
                                         device const uchar* wqu, device const ushort* wsu,
                                         device const float* xr, device ushort* hout,
                                         uint D, uint I, uint G, bool bf, uint out_row,
                                         uint2 tg, uint sg, uint nsg, uint lane) {
    qw4_dq_gu_pair_swiglu_bf<BITS>(wqg, wsg, wqu, wsu, xr, hout, D, I, G, bf, bf, out_row, tg, sg, nsg, lane);
}

// Shared BF16[4] -> optional σ_dn sign flip + unnormalized WHT-128 -> FP32[4] store.
static inline void qw4_dq_store_wht128(device const ushort* h, device const uint* sign_bits, device float* ht,
                                       uint row, uint n0, uint I, uint sign_mode, ulong seed,
                                       bool apply_wht, uint lane) {
    const ulong off = ulong(row) * ulong(I) + n0 + 4u * lane;
    const ushort4 hb = *reinterpret_cast<device const ushort4*>(h + off);
    float v[4] = {qw4_bf2f(hb.x), qw4_bf2f(hb.y), qw4_bf2f(hb.z), qw4_bf2f(hb.w)};
    if (apply_wht) {
        const uint sb = dq_lane_signs<4u>(sign_mode, sign_bits, seed, n0 + 4u * lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = dq_sign_apply(v[i], (sb >> i) & 1u);
        }
        dyn_wht_sg<128u, false>(v, lane);
    }
    *reinterpret_cast<device float4*>(ht + off) = float4(v[0], v[1], v[2], v[3]);
}

// Phase G gate_up Stage 1 (Q = 1, 0 TG mem, 0 barriers): 0-bit identical to qw4_dq_moe_gate_up_*.
template <uint BITS>
static inline void qw4_dq_gu_nowht_q1_impl(device const Qw4DqExpertRef* refs, device const float* xt,
                                           device const int* ids, device ushort* h, constant Qw4DqMoeParams& p,
                                           uint2 tg, uint sg, uint nsg, uint lane) {
    const uint pair = tg.y;
    if (pair >= min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS)) {
        return;
    }
    const int e = ids[pair];
    if (e < 0 || uint(e) >= p.n_experts) {
        return;
    }
    device const Qw4DqExpertRef& ref = refs[uint(e)];
    if (ref.bits_gu != BITS) {
        return;
    }
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    device const float* xr = xt + ulong(pair / p.top_k) * ulong(p.x_stride);
    qw4_dq_gu_pair_swiglu<BITS>(ref.gate_q, ref.gate_s, ref.up_q, ref.up_s, xr, h,
                                p.d_model, p.d_ff, ref.group_gu, bf, pair, tg, sg, nsg, lane);
}

// Phase G gate_up Stage 2: BF16 h [P, I] -> unnormalized WHT-128 (+σ_dn) -> FP32 h~ [P, I].
// Grid: (I / 128, P, 1) x 32 threads (1 simdgroup, 0 TG mem, 0 barriers).
kernel void qw4_dq_moe_wht128(device const ushort*     h         [[buffer(0)]],
                              device const int*        ids       [[buffer(1)]],
                              device const uint*       sign_bits [[buffer(2)]],
                              device float*            ht        [[buffer(3)]],
                              constant Qw4DqMoeParams& p         [[buffer(4)]],
                              uint2                    tg        [[threadgroup_position_in_grid]],
                              uint                     lane      [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y;
    if (pair >= min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS)) {
        return;
    }
    const int e = ids[pair];
    if (e < 0 || uint(e) >= p.n_experts) {
        return;
    }
    const uint n0 = tg.x * QW4_DQ_MOE_BLOCK;
    if (n0 >= p.d_ff) {
        return;
    }
    qw4_dq_store_wht128(h, sign_bits, ht, pair, n0, p.d_ff, p.sign_mode, dq_seed(p.seed_lo, p.seed_hi),
                        (p.flags & QW4_DQ_MOE_FLAG_NO_WHT) == 0u, lane);
}

#define QW4_DQ_MOE_GU_P6G(SUF, BITS)                                                                                \
    kernel void qw4_dq_moe_gu_nowht_q1_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                       \
                                             device const float* xt [[buffer(1)]],                                  \
                                             device const int* ids [[buffer(2)]],                                   \
                                             device ushort* h [[buffer(3)]],                                        \
                                             constant Qw4DqMoeParams& p [[buffer(4)]],                              \
                                             uint2 tg [[threadgroup_position_in_grid]],                             \
                                             uint sg [[simdgroup_index_in_threadgroup]],                            \
                                             uint nsg [[simdgroups_per_threadgroup]],                               \
                                             uint lane [[thread_index_in_simdgroup]]) {                             \
        qw4_dq_gu_nowht_q1_impl<BITS>(refs, xt, ids, h, p, tg, sg, nsg, lane);                                      \
    }

QW4_DQ_MOE_GU_P6G(i8, 8u)
QW4_DQ_MOE_GU_P6G(i4, 4u)
QW4_DQ_MOE_GU_P6G(i2, 2u)
#undef QW4_DQ_MOE_GU_P6G

// Phase G shared-expert fused gate + up + SwiGLU (Q = 1, 0 TG mem, 0 barriers, 0-bit rows-exact R=1..RX;
// not bitwise vs split-K dq_linear).
// Params: Qw4DqMoeParams (n_experts carries group_size, flags bit0 carries scale_bf16 so ABI stays frozen).
// Buffers: 0 wg | 1 sg | 2 wu | 3 su | 4 xt (FP32 [R, x_stride]) | 5 h (BF16 [R, Is]) | 6 params.
#define QW4_DQ_SH_GU_P6G(SUF, BITS)                                                                                 \
    kernel void qw4_dq_sh_gu_nowht_##SUF(device const uchar* wg [[buffer(0)]],                                      \
                                         device const ushort* sgs [[buffer(1)]],                                    \
                                         device const uchar* wu [[buffer(2)]],                                      \
                                         device const ushort* sus [[buffer(3)]],                                    \
                                         device const float* xt [[buffer(4)]],                                      \
                                         device ushort* h [[buffer(5)]],                                            \
                                         constant Qw4DqMoeParams& p [[buffer(6)]],                                  \
                                         uint2 tg [[threadgroup_position_in_grid]],                                 \
                                         uint sg [[simdgroup_index_in_threadgroup]],                                \
                                         uint nsg [[simdgroups_per_threadgroup]],                                   \
                                         uint lane [[thread_index_in_simdgroup]]) {                                 \
        const uint r = tg.y;                                                                                        \
        if (r >= p.rows) {                                                                                          \
            return;                                                                                                 \
        }                                                                                                           \
        const bool bf_g = (p.flags & 1u) != 0u;                                                                    \
        const bool bf_u = ((p.flags & 2u) != 0u) ? ((p.flags & 4u) != 0u) : bf_g;                                   \
        qw4_dq_gu_pair_swiglu_bf<BITS>(wg, sgs, wu, sus, xt + ulong(r) * ulong(p.x_stride), h, p.d_model, p.d_ff,   \
                                       p.n_experts, bf_g, bf_u, r, tg, sg, nsg, lane);                              \
    }

QW4_DQ_SH_GU_P6G(i8, 8u)
QW4_DQ_SH_GU_P6G(i4, 4u)
#undef QW4_DQ_SH_GU_P6G

// Standalone BF16 h [R, I] -> unnormalized WHT-128 (+σ) -> FP32 h~ [R, I].
// Grid: (I / 128, R, 1) x 32 threads. Buffers: 0 h | 1 sign_bits | 2 ht | 3 params.
kernel void qw4_dq_sh_wht128(device const ushort*     h         [[buffer(0)]],
                             device const uint*       sign_bits [[buffer(1)]],
                             device float*            ht        [[buffer(2)]],
                             constant Qw4DqMoeParams& p         [[buffer(3)]],
                             uint2                    tg        [[threadgroup_position_in_grid]],
                             uint                     lane      [[thread_index_in_simdgroup]]) {
    const uint r = tg.y;
    const uint n0 = tg.x * QW4_DQ_MOE_BLOCK;
    if (r >= p.rows || n0 >= p.d_ff) {
        return;
    }
    qw4_dq_store_wht128(h, sign_bits, ht, r, n0, p.d_ff, p.sign_mode, dq_seed(p.seed_lo, p.seed_hi), true, lane);
}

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

// ---------------------------------------------------------------------------------------------------------
// Companion L2 error-bound pass for Q4-g64 HeadScreen on DynamoQ WHT-INT8 lm_head.
// Grid ceil(V / 8) x 256 (one simdgroup per vocab row).
// Buffers: 0 wq INT8 [V, D] | 1 ws F16|BF16 [V, D / group_size] | 2 q4 U8 [V, D / 2] | 3 sc F16 [V, D / 64]
//          4 err F32 [V] | 5 Qw4DqHeadQ4Params.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_dq_head_q4_err_i8(device const uchar*         wq   [[buffer(0)]],
                                  device const ushort*        ws   [[buffer(1)]],
                                  device const uchar*         q4   [[buffer(2)]],
                                  device const half*          sc   [[buffer(3)]],
                                  device float*               err  [[buffer(4)]],
                                  constant Qw4DqHeadQ4Params& p    [[buffer(5)]],
                                  uint                        tg   [[threadgroup_position_in_grid]],
                                  uint                        sg   [[simdgroup_index_in_threadgroup]],
                                  uint                        lane [[thread_index_in_simdgroup]]) {
    const uint n = tg * 8u + sg;
    if (n >= p.vocab) {
        return;
    }
    const uint kg = p.d / p.group_size;
    const bool bf = p.scale_bf16 != 0u;
    device const uchar*  wqr = wq + ulong(n) * ulong(p.d);
    device const ushort* wsr = ws + ulong(n) * ulong(kg);
    device const uchar*  q4r = q4 + ulong(n) * ulong(p.d / 2u);
    device const ushort* scr = reinterpret_cast<device const ushort*>(sc) + ulong(n) * ulong(p.groups);

    float sb = 0.0f;
    float sw = 0.0f;
    float sq = 0.0f;
    uint bad = 0u;
    for (uint g = lane; g < p.groups; g += 32u) {
        const float scale = dq_scale(wsr[(g * 64u) / p.group_size], bf);
        const float sf = dq_f16_to_f32(scr[g]);
        bad |= (qw4_bits_isfinite(scale) && qw4_bits_isfinite(sf)) ? 0u : 1u;
        device const uint4* w4 = reinterpret_cast<device const uint4*>(wqr + ulong(g) * 64ul);
        device const uint4* o4 = reinterpret_cast<device const uint4*>(q4r + ulong(g) * 32ul);
        const uint4 qv0 = o4[0];
        const uint4 qv1 = o4[1];
        const uint qwords[8] = {qv0.x, qv0.y, qv0.z, qv0.w, qv1.x, qv1.y, qv1.z, qv1.w};
        for (uint i = 0u; i < 4u; ++i) {
            const uint4 v = w4[i];
            const uint wv[4] = {v.x, v.y, v.z, v.w};
            for (uint k = 0u; k < 4u; ++k) {
                const char4 c8 = qw4_dq_c4(wv[k]);
                const uint qw = qwords[(i * 4u + k) >> 1];
                const uint shift_base = ((i * 4u + k) & 1u) * 16u;
                for (uint b = 0u; b < 4u; ++b) {
                    const int q8 = int(c8[b]);
                    const int q4v = as_type<int>(qw << (28u - (shift_base + 4u * b))) >> 28;
                    const float f8 = float(q8) * scale;
                    const float f4 = float(q4v) * sf;
                    const float d = f8 - f4;
                    sb = fma(d, d, sb);
                    sw = fma(f8, f8, sw);
                    sq = fma(f4, f4, sq);
                }
            }
        }
    }
    sb = simd_sum(sb);
    sw = simd_sum(sw);
    sq = simd_sum(sq);
    bad = simd_max(bad);
    if (lane == 0u) {
        const float m = 1.0f + 0x1p-8f;
        const float e = (sqrt(sb) * m + p.gemv_gamma * (sqrt(sw) * m) + p.screen_gamma * (sqrt(sq) * m)) * m +
                        0x1p-56f;
        const bool ok = (bad == 0u) && qw4_bits_isfinite(e);
        err[n] = ok ? e : as_type<float>(0x7F800000u);
    }
}

// ---------------------------------------------------------------------------------------------------------
// IEEE-strict candidate re-evaluation for DynamoQ Q4 HeadScreen (`qw4_dq_head_gather_i8`).
// 2 simdgroups = 64 threads, LG = 8, SLOTS = 4 => 8 rows per threadgroup (matches ind[0] = ceil(count / 8)).
// Arithmetic calls qw4_dq_row<8u> directly -> 0-bit identical to dyn_dq_gemv_i8 (S=1, Q=1).
// Buffers: 0 xt F32 [D] | 1 wq U8 [V, D] | 2 ws U16 [V, D/G] | 3 list U32 [cap] | 4 hdr U32 [4]
//          5 z F32 [V] | 6 Qw4DqHeadQ4Params.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_dq_head_gather_i8(device const float*         xt   [[buffer(0)]],
                                  device const uchar*         wq   [[buffer(1)]],
                                  device const ushort*        ws   [[buffer(2)]],
                                  device const uint*          list [[buffer(3)]],
                                  device const uint*          hdr  [[buffer(4)]],
                                  device float*               z    [[buffer(5)]],
                                  constant Qw4DqHeadQ4Params& p    [[buffer(6)]],
                                  uint                        tg   [[threadgroup_position_in_grid]],
                                  uint                        sg   [[simdgroup_index_in_threadgroup]],
                                  uint                        lane [[thread_index_in_simdgroup]]) {
    const uint CPR = p.d / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint i = tg * (2u * SLOTS) + sg * SLOTS + slot;
    if (i >= hdr[0]) {
        return;  // LG-slot uniform
    }
    const uint row = (hdr[1] != 0u) ? i : list[i];
    const uint G = p.group_size;
    const uint KG = p.d / G;
    const bool bf = p.scale_bf16 != 0u;
    const float val = qw4_dq_row<8u>(wq + ulong(row) * ulong(p.d), ws + ulong(row) * ulong(KG), true, xt, li, LG,
                                     CPR, G, bf);
    if (li == 0u) {
        z[i] = val;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Stage E-3: 0-bit WHT-128 fusions (qw4_rmsnorm_gated_wht128, qw4_swiglu_wht128), IEEE-strict.
// Eliminates standalone dyn_dq_wht128_rows launches + barriers before GDN out_proj and shared_expert down_proj.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rmsnorm_gated_wht128(
    device const ushort*           x         [[buffer(0)]],
    device const ushort*           z         [[buffer(1)]],
    device const ushort*           w         [[buffer(2)]],
    device const uint*             sign_bits [[buffer(3)]],
    device void*                   out       [[buffer(4)]],
    constant Qw4GatedNormWhtParams& p        [[buffer(5)]],
    uint2                          tg        [[threadgroup_position_in_grid]],
    uint                           lane      [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= p.heads || r >= p.rows) {
        return;
    }
    device const ushort* xr = x + ulong(r) * ulong(p.x_row_stride) + ulong(h) * 128ul;
    device const ushort* zr = z + ulong(r) * ulong(p.z_row_stride) + ulong(h) * 128ul;
    float ss = 0.0f;
    for (uint c = lane; c < 128u; c += 32u) {
        const float xv = qw4_bf2f(xr[c]);
        ss = fma(xv, xv, ss);
    }
    ss = qw4_simd_sum(ss);
    const float rs = precise::rsqrt(precise::divide(ss, 128.0f) + p.eps);
    const uint base = 4u * lane;
    const uint col0 = h * 128u + base;
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), col0);
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint c = base + i;
        const float nv = qw4_rA(qw4_bf2f(xr[c]) * rs);
        const float mv = qw4_rA(qw4_bf2f(w[c]) * nv);
        const float yv = qw4_rA(mv * qw4_sigmoid(qw4_bf2f(zr[c])));
        v[i] = dq_sign_apply(yv, (sb >> i) & 1u);
    }
    dyn_wht128_sg<false>(v, lane);
    const ulong off = ulong(r) * ulong(p.out_stride) + col0;
    if ((p.flags & 1u) != 0u) {
        *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(out) + off) =
            ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    } else {
        *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(out) + off) =
            float4(v[0], v[1], v[2], v[3]);
    }
}

kernel void qw4_swiglu_wht128(
    device const ushort*        g         [[buffer(0)]],
    device const ushort*        u         [[buffer(1)]],
    device const uint*          sign_bits [[buffer(2)]],
    device void*                out       [[buffer(3)]],
    constant Qw4SwigluWhtParams& p        [[buffer(4)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    const uint b0 = tg.x * 128u;
    const uint r = tg.y;
    if (b0 + 128u > p.n || r >= p.rows) {
        return;
    }
    device const ushort* gr = g + ulong(r) * ulong(p.g_stride) + b0;
    device const ushort* ur = u + ulong(r) * ulong(p.u_stride) + b0;
    const uint base = 4u * lane;
    const uint col0 = b0 + base;
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), col0);
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const float gv = qw4_bf2f(gr[base + i]);
        const float uv = qw4_bf2f(ur[base + i]);
        const float hv = qw4_rA(qw4_rA(qw4_silu(gv)) * uv);
        v[i] = dq_sign_apply(hv, (sb >> i) & 1u);
    }
    dyn_wht128_sg<false>(v, lane);
    const ulong off = ulong(r) * ulong(p.out_stride) + col0;
    if ((p.flags & 1u) != 0u) {
        *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(out) + off) =
            ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    } else {
        *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(out) + off) =
            float4(v[0], v[1], v[2], v[3]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Stage E-4: Fused routed down + combine + shared-expert down/gate + HcWrite (qw4_dq_moe_down_combine_{i8,i4}).
//   * R >= 2 (or DYNAMO_NO_P6F_MOE_DC_R1=1): 128 threads (4 simdgroups x (32 / LG) slots x NR=2 output rows/slot).
//   * R == 1 (qw4_dq_moe_down_combine_r1_{i8,i4}): 64 threads (2 simdgroups x (32 / LG) slots x NR=1 output row/slot)
//     -> 4x more threadgroups across all 40 M5 Max cores, 0-bit identical arithmetic.
// ---------------------------------------------------------------------------------------------------------
template <uint BITS, uint SH_BITS, uint SG, uint NR>
static inline void qw4_dq_dc_impl(device const Qw4DqExpertRef*         refs,
                                  device const float*                  ht,
                                  device const int*                    ids,
                                  device const ushort*                 wts,
                                  device const uchar*                  sh_buf_or_q,
                                  device const ushort*                 sh_s,
                                  device const float*                  sh_ht,
                                  device const ushort*                 sh_gate,
                                  device ushort*                       out,
                                  device ushort*                       hc_x,
                                  device const ushort*                 hc_inj,
                                  constant Qw4DqMoeDownCombineParams&  p,
                                  uint2                                tg,
                                  uint                                 sg,
                                  uint                                 lane)
{
    const uint r = tg.y;
    const uint D = p.d_model;
    const uint I = p.d_ff;
    if (r >= p.rows) {
        return;
    }
    const uint CPR = (I * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n0 = tg.x * (SG * SLOTS * NR) + (sg * SLOTS + slot) * NR;
    if (n0 >= D) {
        return;  // LG-slot uniform
    }

    const uint K = min(p.top_k, 16u);
    uint ord[16];
    int  key[16];
    for (uint s = 0u; s < K; ++s) {
        const int e = ids[ulong(r) * K + s];
        uint j = s;
        while (j > 0u && key[j - 1u] > e) {
            key[j] = key[j - 1u];
            ord[j] = ord[j - 1u];
            --j;
        }
        key[j] = e;
        ord[j] = s;
    }

    float comb[NR];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        comb[nr] = 0.0f;
    }
    const bool hf_bw = (p.flags & QW4_DQ_DC_HF_BITWISE) != 0u;
    for (uint s = 0u; s < K; ++s) {
        const int e = key[s];
        if (e < 0 || uint(e) >= p.n_experts) {
            continue;
        }
        const uint pair = r * K + ord[s];
        device const Qw4DqExpertRef& ref = refs[uint(e)];
        const uint G = ref.group_dn;
        const uint KG = I / G;
        const uint RB = I * BITS / 8u;
        const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
        float yv[NR];
        qw4_dq_row_n<BITS, NR>(ref.down_q, ref.down_s, n0, D, RB, KG,
                               ht + ulong(pair) * ulong(I), li, LG, CPR, G, bf, yv);
        const float wk = qw4_bf2f(wts[pair]);
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            const float ye = qw4_rA(qw4_rA(yv[nr]) * wk);
            comb[nr] = hf_bw ? qw4_rA(comb[nr] + ye) : (comb[nr] + ye);
        }
    }

    float shv[NR];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        shv[nr] = 0.0f;
    }
    if ((p.flags & QW4_DQ_DC_HAS_SHARED_DQ) != 0u) {
        const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(sh_gate[ulong(r) * p.gate_stride])));
        const uint sh_I = p.sh_d_ff;
        const uint sh_G = p.sh_group;
        const uint sh_KG = sh_I / sh_G;
        const uint sh_RB = sh_I * SH_BITS / 8u;
        const uint sh_CPR = sh_RB / 16u;
        const bool sh_bf = (p.flags & QW4_DQ_DC_SH_BF16) != 0u;
        float sy[NR];
        qw4_dq_row_n<SH_BITS, NR>(sh_buf_or_q, sh_s, n0, D, sh_RB, sh_KG,
                                  sh_ht + ulong(r) * ulong(sh_I), li, LG, sh_CPR, sh_G, sh_bf, sy);
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            shv[nr] = qw4_rA(sig * qw4_rA(sy[nr]));
        }
    } else if ((p.flags & QW4_DQ_DC_HAS_SHARED_BUF) != 0u) {
        const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(sh_gate[ulong(r) * p.gate_stride])));
        device const ushort* sb = reinterpret_cast<device const ushort*>(sh_buf_or_q);
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            if (n0 + nr < D) {
                shv[nr] = qw4_rA(sig * qw4_bf2f(sb[ulong(r) * p.shared_stride + n0 + nr]));
            }
        }
    }

    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            const uint n = n0 + nr;
            if (n < D) {
                const ushort ob = qw4_f2bf(comb[nr] + shv[nr]);
                out[ulong(r) * p.out_stride + n] = ob;
                if ((p.flags & QW4_DQ_DC_HC_FUSE) != 0u) {
                    const float ov = qw4_bf2f(ob);
                    for (uint st = 0u; st < p.hc_count; ++st) {
                        const ulong xi = ulong(r) * p.hc_row_stride + ulong(st) * ulong(D) + n;
                        hc_x[xi] = qw4_hc_write_elem(hc_x[xi], ov,
                                                     qw4_bf2f(hc_inj[ulong(r) * p.inj_stride + st]));
                    }
                }
            }
        }
    }
}

#define QW4_DQ_DC_KERNEL_SH(SUF, BITS, SH_BITS, SG, NR)                                                             \
    kernel void qw4_dq_moe_down_combine_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                      \
                                              device const float* ht [[buffer(1)]],                                 \
                                              device const int* ids [[buffer(2)]],                                  \
                                              device const ushort* wts [[buffer(3)]],                               \
                                              device const uchar* sh_buf_or_q [[buffer(4)]],                        \
                                              device const ushort* sh_s [[buffer(5)]],                              \
                                              device const float* sh_ht [[buffer(6)]],                              \
                                              device const ushort* sh_gate [[buffer(7)]],                           \
                                              device ushort* out [[buffer(8)]],                                     \
                                              device ushort* hc_x [[buffer(9)]],                                    \
                                              device const ushort* hc_inj [[buffer(10)]],                           \
                                              constant Qw4DqMoeDownCombineParams& p [[buffer(11)]],                 \
                                              uint2 tg [[threadgroup_position_in_grid]],                            \
                                              uint sg [[simdgroup_index_in_threadgroup]],                           \
                                              uint lane [[thread_index_in_simdgroup]]) {                            \
        qw4_dq_dc_impl<BITS, SH_BITS, SG, NR>(refs, ht, ids, wts, sh_buf_or_q, sh_s, sh_ht, sh_gate, out, hc_x,    \
                                              hc_inj, p, tg, sg, lane);                                             \
    }

#define QW4_DQ_DC_KERNEL(SUF, BITS, SG, NR) QW4_DQ_DC_KERNEL_SH(SUF, BITS, BITS, SG, NR)

QW4_DQ_DC_KERNEL(i8, 8u, 4u, 2u)
QW4_DQ_DC_KERNEL(i4, 4u, 4u, 2u)
QW4_DQ_DC_KERNEL(r1_i8, 8u, 2u, 1u)
QW4_DQ_DC_KERNEL(r1_i4, 4u, 2u, 1u)
// Phase G mixed-bit down_combine (INT4 routed + INT8 shared WHT-INT8 down fused at Q=1, S=1:
// 0-bit rows-exact R=1..16+; ~1 ULP FP32 reassociation vs split-K dq_linear at 35B dims).
QW4_DQ_DC_KERNEL_SH(r1_i4_sh8, 4u, 8u, 2u, 1u)
QW4_DQ_DC_KERNEL_SH(i4_sh8, 4u, 8u, 4u, 2u)

// =========================================================================================================
// Phase M (P6M): expert-grouped verify / batched-decode MoE — ONE weight fetch per (expert, output row) for every pair
// that routes to the expert (gate_up) and ONE routed / shared-expert down fetch for all rows of a row block that share it
// (down_combine merge-walk). IEEE-strict:
//   * qw4_dq_moe_gu_nowht_plan_{i8,i4,i2} + qw4_dq_moe_wht128 is 0-bit identical to qw4_dq_moe_gu_nowht_q1_* +
//     qw4_dq_moe_wht128 (and hence to qw4_dq_moe_gate_up_*), rows-exact for R = 1..16.
//   * qw4_dq_moe_down_combine_p6m_* is 0-bit identical to qw4_dq_moe_down_combine_{r1_,}{i8,i4,i4_sh8}, rows-exact.
// Why exact: every pair still gets the per-row chain of qw4_dq_row / qw4_dq_row_nr2 — chunks c = li, li + LG, ...
// ascending, p4 = fma(float4(q4), x4, p4) in the fixed element order of qw4_dq_dot, pr = (p.x + p.y) + (p.z + p.w),
// acc = fma(pr, s, acc), then the same simd_shuffle_xor tree over the same LG lanes (LG depends only on (K, bits)).
// Only the weight LOADS (and the INT4 / INT2 unpacking into exact lanes) are shared across the pairs; the
// int -> float conversions are exact (|q| <= 128) so float4(half4(c)) == float4(c) bit for bit.
// Register discipline (P6M fix): a 16-B weight chunk is unpacked ONE 32-bit word at a time and consumed by every x row
// before the next word (no per-chunk char4[4 | 8 | 16] arrays stay live), and pair sub-batches are capped at NP = 2.
// ---------------------------------------------------------------------------------------------------------
template <uint BITS>
struct Qw4DqP6mQ {
    enum : uint { value = BITS == 8u ? 1u : (BITS == 4u ? 2u : 4u) };  // float4 quads per 32-bit weight word
};

// Word j of a 16-B chunk -> Q exact float4 quads in qw4_dq_dot element order.
template <uint BITS>
static inline void qw4_dq_p6m_lanes(uint wj, thread float4* q) {
    if constexpr (BITS == 8u) {
        q[0] = float4(half4(qw4_dq_c4(wj)));  // elements 4j .. 4j+3
    } else if constexpr (BITS == 4u) {
        const char4 lo = qw4_dq_c4((wj & 0x0F0F0F0Fu) << 4) >> 4;  // elements 8j + {0, 2, 4, 6}
        const char4 hi = qw4_dq_c4(wj & 0xF0F0F0F0u) >> 4;         // elements 8j + {1, 3, 5, 7}
        q[0] = float4(half4(char4(lo.x, hi.x, lo.y, hi.y)));
        q[1] = float4(half4(char4(lo.z, hi.z, lo.w, hi.w)));
    } else {  // 2-bit fields, LSB-first: field t of byte i = element 16j + 4i + t
        q[0] = float4(qw4_dq_c4((wj & 0x03030303u) << 6) >> 6);
        q[1] = float4(qw4_dq_c4((wj & 0x0C0C0C0Cu) << 4) >> 6);
        q[2] = float4(qw4_dq_c4((wj & 0x30303030u) << 2) >> 6);
        q[3] = float4(qw4_dq_c4(wj & 0xC0C0C0C0u) >> 6);
    }
}

// The x quads matching qw4_dq_p6m_lanes for word j of the chunk at xp.
template <uint BITS>
static inline void qw4_dq_p6m_xq(device const float4* xp, uint j, thread float4* a) {
    if constexpr (BITS == 8u) {
        a[0] = xp[j];
    } else if constexpr (BITS == 4u) {
        a[0] = xp[2u * j + 0u];
        a[1] = xp[2u * j + 1u];
    } else {
        const float4 xa = xp[4u * j + 0u];
        const float4 xb = xp[4u * j + 1u];
        const float4 xc = xp[4u * j + 2u];
        const float4 xd = xp[4u * j + 3u];
        a[0] = float4(xa.x, xb.x, xc.x, xd.x);
        a[1] = float4(xa.y, xb.y, xc.y, xd.y);
        a[2] = float4(xa.z, xb.z, xc.z, xd.z);
        a[3] = float4(xa.w, xb.w, xc.w, xd.w);
    }
}

// NR weight chunks w[0, NR) dotted with NP x chunks (x + xoff[u] + k0): out[nr * NP + u]. Per (nr, u) exactly the chain
// of qw4_dq_dot<BITS, 1> (words j ascending, quads in element order, (p.x + p.y) + (p.z + p.w)).
template <uint BITS, uint NR, uint NP>
static inline void qw4_dq_p6m_dotn(thread const uint4* w, device const float* x, thread const ulong* xoff, uint k0,
                                   thread float* out) {
    constexpr uint Q = Qw4DqP6mQ<BITS>::value;
    float4 pa[NR * NP];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < NR * NP; ++i) {
        pa[i] = float4(0.0f);
    }
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 4u; ++j) {
        float4 wq[NR * Q];
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            qw4_dq_p6m_lanes<BITS>(w[nr][j], wq + nr * Q);
        }
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < NP; ++u) {
            float4 xq[Q];
            qw4_dq_p6m_xq<BITS>(reinterpret_cast<device const float4*>(x + xoff[u] + k0), j, xq);
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    pa[nr * NP + u] = fma(wq[nr * Q + q], xq[q], pa[nr * NP + u]);
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < NR * NP; ++i) {
        out[i] = (pa[i].x + pa[i].y) + (pa[i].z + pa[i].w);
    }
}

// gate + up rows n (one LG-lane slot) dotted with NP x rows x + xoff[u]: weights / scales loaded ONCE per chunk.
// Per pair: identical to qw4_dq_row_nr2 (gate acc, up acc, xor tree).
template <uint BITS, uint NP>
static inline void qw4_dq_p6m_gu_rows(device const uchar* wrg, device const ushort* srg, device const uchar* wru,
                                      device const ushort* sru, bool ok, device const float* x,
                                      thread const ulong* xoff, uint li, uint LG, uint CPR, uint G, bool bf,
                                      thread float* gv, thread float* uv) {
    constexpr uint EPC = 128u / BITS;
    float ag[NP];
    float au[NP];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < NP; ++u) {
        ag[u] = 0.0f;
        au[u] = 0.0f;
    }
    for (uint c = li; c < CPR; c += LG) {
        const uint k0 = c * EPC;
        const uint sidx = k0 / G;
        const uint4 w0 = ok ? *reinterpret_cast<device const uint4*>(wrg + ulong(c) * 16ul) : uint4(0u);
        const uint4 w1 = ok ? *reinterpret_cast<device const uint4*>(wru + ulong(c) * 16ul) : uint4(0u);
        const float sc0 = ok ? dq_scale(srg[sidx], bf) : 0.0f;
        const float sc1 = ok ? dq_scale(sru[sidx], bf) : 0.0f;
        const uint4 w[2] = {w0, w1};
        float d[2u * NP];  // d[u] = gate . x_u, d[NP + u] = up . x_u
        qw4_dq_p6m_dotn<BITS, 2u, NP>(w, x, xoff, k0, d);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < NP; ++u) {
            ag[u] = fma(d[u], sc0, ag[u]);
            au[u] = fma(d[NP + u], sc1, au[u]);
        }
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < NP; ++u) {
            ag[u] += simd_shuffle_xor(ag[u], ushort(o));
            au[u] += simd_shuffle_xor(au[u], ushort(o));
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < NP; ++u) {
        gv[u] = ag[u];
        uv[u] = au[u];
    }
}

// One weight row (wrow / srow) dotted with NP x rows: per pair identical to qw4_dq_row / qw4_dq_row_n<BITS, 1>.
template <uint BITS, uint NP>
static inline void qw4_dq_p6m_rows(device const uchar* wrow, device const ushort* srow, device const float* x,
                                   thread const ulong* xoff, uint li, uint LG, uint CPR, uint G, bool bf,
                                   thread float* out) {
    constexpr uint EPC = 128u / BITS;
    float acc[NP];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < NP; ++u) {
        acc[u] = 0.0f;
    }
    for (uint c = li; c < CPR; c += LG) {
        const uint k0 = c * EPC;
        const uint4 w = *reinterpret_cast<device const uint4*>(wrow + ulong(c) * 16ul);
        const float sc = dq_scale(srow[k0 / G], bf);
        float d[NP];
        qw4_dq_p6m_dotn<BITS, 1u, NP>(&w, x, xoff, k0, d);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < NP; ++u) {
            acc[u] = fma(d[u], sc, acc[u]);
        }
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < NP; ++u) {
            acc[u] += simd_shuffle_xor(acc[u], ushort(o));
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < NP; ++u) {
        out[u] = acc[u];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_dq_moe_gu_nowht_plan_{i8,i4,i2}: expert-grouped gate_up + SwiGLU -> BF16 h [P, I] (then qw4_dq_moe_wht128).
// Work item of threadgroup y = qw4_dq_work<true, BITS> (same as qw4_dq_moe_gate_up_*):
//   * Qw4DqMoeParams.flags & QW4_DQ_MOE_FLAG_USE_PLAN: group y of the qw4_dq_moe_plan gate_up list of this BITS
//     bucket (<= 8 pairs of ONE expert, ascending pair order): gate/up rows are fetched ONCE per chunk and dotted with
//     all of the group's x~ rows (pair sub-batches of 2 / 1 fully unrolled => no dynamically indexed arrays);
//     grid.y >= number of groups (e.g. P or ind_gu[bucket * 3 + 1] read back); extra threadgroups exit at once. The plan
//     can come from qw4_dq_moe_plan or the byte-identical parallel qw4_dq_moe_plan_p6m.
//   * otherwise: pair y (ids[y], bits_gu == BITS), grid.y = P — exactly qw4_dq_moe_gu_nowht_q1_*.
// Grid (ceil(I / rows_tg), Y, 1) x (32 * nsg) threads, rows_tg = nsg * (32 / LG) (thread-count agnostic; 0 TG memory,
// 0 barriers). Buffers: 0 refs | 1 x~ FP32 [R, x_stride] | 2 plan (USE_PLAN; else any buffer) | 3 ids int [P]
//          | 4 h BF16 [P, I] | 5 Qw4DqMoeParams.
// ---------------------------------------------------------------------------------------------------------
template <uint BITS, uint NP>
static inline void qw4_dq_p6m_gu_step(device const Qw4DqExpertRef& ref, device const float* xt, device const uchar* plan,
                                      device ushort* h, constant Qw4DqMoeParams& p, Qw4DqWork wk, uint y, uint u0,
                                      uint n, bool ok, uint li, uint LG, uint CPR, bool bf) {
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint G = ref.group_gu;
    const uint KG = D / G;
    const uint RB = D * BITS / 8u;
    uint pr[NP];
    ulong xoff[NP];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < NP; ++u) {
        pr[u] = qw4_dq_work_pair(wk, plan, y, u0 + u);
        xoff[u] = ulong(pr[u] / p.top_k) * ulong(p.x_stride);
    }
    float gv[NP];
    float uv[NP];
    qw4_dq_p6m_gu_rows<BITS, NP>(ref.gate_q + ulong(n) * ulong(RB), ref.gate_s + ulong(n) * ulong(KG),
                                 ref.up_q + ulong(n) * ulong(RB), ref.up_s + ulong(n) * ulong(KG), ok, xt, xoff, li,
                                 LG, CPR, G, bf, gv, uv);
    if (ok && li == 0u) {  // == qw4_swiglu: h = rA(rA(silu(g)) * u)
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < NP; ++u) {
            h[ulong(pr[u]) * ulong(I) + n] = qw4_f2bf(qw4_rA(qw4_rA(qw4_silu(qw4_rA(gv[u]))) * qw4_rA(uv[u])));
        }
    }
}

template <uint BITS>
static inline void qw4_dq_gu_plan_impl(device const Qw4DqExpertRef* refs, device const float* xt,
                                       device const uchar* plan, device const int* ids, device ushort* h,
                                       constant Qw4DqMoeParams& p, uint2 tg, uint sg, uint nsg, uint lane) {
    const Qw4DqWork wk = qw4_dq_work<true, BITS>(ids, refs, plan, p, tg.y);
    if (wk.count == 0u) {
        return;  // threadgroup-uniform
    }
    device const Qw4DqExpertRef& ref = refs[wk.expert];
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint CPR = (D * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n_raw = tg.x * (nsg * SLOTS) + sg * SLOTS + slot;
    const bool ok = n_raw < I;
    const uint n = ok ? n_raw : 0u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    // Pair sub-batches of 2 (then 1): NP = 2 halves the live accumulators / x pointers of the old NP = 4 path (higher
    // occupancy for EVERY threadgroup, incl. the common count == 1 groups); count 3..8 re-reads the expert's lines from L1.
    uint u0 = 0u;
    while (u0 < wk.count) {  // threadgroup-uniform; count <= 8
        if (wk.count - u0 >= 2u) {
            qw4_dq_p6m_gu_step<BITS, 2u>(ref, xt, plan, h, p, wk, tg.y, u0, n, ok, li, LG, CPR, bf);
            u0 += 2u;
        } else {
            qw4_dq_p6m_gu_step<BITS, 1u>(ref, xt, plan, h, p, wk, tg.y, u0, n, ok, li, LG, CPR, bf);
            u0 += 1u;
        }
    }
}

#define QW4_DQ_MOE_GU_P6M(SUF, BITS)                                                                                \
    kernel void qw4_dq_moe_gu_nowht_plan_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                     \
                                               device const float* xt [[buffer(1)]],                                \
                                               device const uchar* plan [[buffer(2)]],                              \
                                               device const int* ids [[buffer(3)]],                                 \
                                               device ushort* h [[buffer(4)]],                                      \
                                               constant Qw4DqMoeParams& p [[buffer(5)]],                            \
                                               uint2 tg [[threadgroup_position_in_grid]],                           \
                                               uint sg [[simdgroup_index_in_threadgroup]],                          \
                                               uint nsg [[simdgroups_per_threadgroup]],                             \
                                               uint lane [[thread_index_in_simdgroup]]) {                           \
        qw4_dq_gu_plan_impl<BITS>(refs, xt, plan, ids, h, p, tg, sg, nsg, lane);                                    \
    }

QW4_DQ_MOE_GU_P6M(i8, 8u)
QW4_DQ_MOE_GU_P6M(i4, 4u)
QW4_DQ_MOE_GU_P6M(i2, 2u)
#undef QW4_DQ_MOE_GU_P6M

// ---------------------------------------------------------------------------------------------------------
// qw4_dq_moe_down_combine_p6m_{i8,i4,i4_sh8}{,_br2,_br1,_br4_t32}: PLAN-FREE multi-row merge-walk fused routed down +
// combine + shared-expert down / gate + HcWrite. One threadgroup = one slice of output rows (one row per LG-lane slot,
// NR = 1) x one block of BR token rows (BR = 4 default | _br2 | _br1; SG = 2 simdgroups = 64 threads, _br4_t32: SG = 1).
//   * Sort: threads 0 .. BR-1 each insertion-sort the VALID (expert, slot) keys (e << 4 | slot) of one row into
//     threadgroup memory (<= 256 B), ONE barrier — no per-thread ord[16] / key[16] stack arrays, no qw4_dq_moe_plan
//     dispatch or entry barrier. The order is exactly the stable insertion order of qw4_dq_dc_impl.
//   * Merge-walk over the BR sorted lists (cursors and comb[BR] in registers, constant-indexed only): each step takes
//     the smallest expert id among the list heads; every row whose head has that expert advances by ONE entry, and the
//     expert's down row n is fetched ONCE for up to 2 matching rows (NP = 2 dot; a 3rd / 4th match re-reads it from L1).
//     Row b therefore sees its experts in ascending (expert, slot) order and comb[b] gets the same y_e values in the same
//     order with the same rounding as qw4_dq_dc_impl (rA(comb + y_e) under QW4_DQ_DC_HF_BITWISE) => 0-bit.
//   * Shared (QW4_DQ_DC_HAS_SHARED_DQ): sh_down row n fetched once per 2 rows of the block (NP = 2) instead of per row.
//   * y-inner swizzle: linear threadgroup id = tg.y * grid.x + tg.x is remapped to (slice = id / grid.y, row block =
//     id % grid.y), so consecutive threadgroups run every row block of ONE output slice back to back (the slice's
//     sh_down lines and shared experts are read while hot in the SLC).
// The routed bit-width is not checked per expert (same contract as qw4_dq_moe_down_combine_*: uniform down layer).
// Expert ids must be < 2^28 (key packing; E <= 1024 in practice). Any R (R * top_k bounded only by the ids buffer).
// Grid (ceil(D / rows_tg), ceil(R / BR), 1) x (32 * SG) threads, rows_tg = SG * (32 / LG) (LG of the ROUTED down rows).
// Buffers: IDENTICAL to qw4_dq_moe_down_combine_* (12 slots, ids at slot 2):
//          0 refs | 1 ht FP32 [P, I] | 2 ids int [P] | 3 w BF16 [P] | 4 sh_buf_or_q | 5 sh_s | 6 sh_ht FP32 [R, sh_I]
//          | 7 sh_gate | 8 out | 9 hc_x | 10 hc_inj | 11 Qw4DqMoeDownCombineParams.
// ---------------------------------------------------------------------------------------------------------
#define QW4_DQ_DC_P6M_KMAX 16u  // top_k <= 16 (== qw4_dq_dc_impl)

// a[b] for a runtime b < N with constant register indexing only.
template <uint N>
static inline uint qw4_dq_p6m_sel(thread const uint* a, uint b) {
    uint v = a[0];
    _Pragma("clang loop unroll(full)")
    for (uint i = 1u; i < N; ++i) {
        v = (b == i) ? a[i] : v;
    }
    return v;
}

// comb[b] += y_e (runtime b < N, constant register indexing only); y_e = rA(rA(y) * w[pair]) exactly as qw4_dq_dc_impl.
template <uint N>
static inline void qw4_dq_p6m_comb_add(thread float* comb, uint b, float y, float wk, bool hf_bw) {
    const float ye = qw4_rA(qw4_rA(y) * wk);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < N; ++i) {
        if (i == b) {
            comb[i] = hf_bw ? qw4_rA(comb[i] + ye) : (comb[i] + ye);
        }
    }
}

static inline void qw4_dq_p6m_dc_store(device ushort* out, device ushort* hc_x, device const ushort* hc_inj,
                                       constant Qw4DqMoeDownCombineParams& p, uint r, uint n, float comb, float shv) {
    const ushort ob = qw4_f2bf(comb + shv);
    out[ulong(r) * p.out_stride + n] = ob;
    if ((p.flags & QW4_DQ_DC_HC_FUSE) != 0u) {
        const float ov = qw4_bf2f(ob);
        for (uint st = 0u; st < p.hc_count; ++st) {
            const ulong xi = ulong(r) * p.hc_row_stride + ulong(st) * ulong(p.d_model) + n;
            hc_x[xi] = qw4_hc_write_elem(hc_x[xi], ov, qw4_bf2f(hc_inj[ulong(r) * p.inj_stride + st]));
        }
    }
}

// Shared-expert value of row r: rA(rA(sigmoid(gate_r)) * rA(sy)) (== qw4_dq_dc_impl, SHARED_DQ).
static inline float qw4_dq_p6m_shv(device const ushort* sh_gate, constant Qw4DqMoeDownCombineParams& p, uint r,
                                   float sy) {
    const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(sh_gate[ulong(r) * p.gate_stride])));
    return qw4_rA(sig * qw4_rA(sy));
}

template <uint BITS, uint SH_BITS, uint SG, uint BR>
static inline void qw4_dq_dc_mw_impl(device const Qw4DqExpertRef*         refs,
                                     device const float*                  ht,
                                     device const int*                    ids,
                                     device const ushort*                 wts,
                                     device const uchar*                  sh_buf_or_q,
                                     device const ushort*                 sh_s,
                                     device const float*                  sh_ht,
                                     device const ushort*                 sh_gate,
                                     device ushort*                       out,
                                     device ushort*                       hc_x,
                                     device const ushort*                 hc_inj,
                                     constant Qw4DqMoeDownCombineParams&  p,
                                     uint2                                tg,
                                     uint2                                ntg,
                                     uint                                 sg,
                                     uint                                 lane,
                                     threadgroup uint*                    tg_key,   // [BR][KMAX]
                                     threadgroup uint*                    tg_cnt)   // [BR]
{
    static_assert(BR >= 1u && BR <= 4u, "merge-walk block of 1..4 rows");
    // y-inner swizzle (bijective on the launched grid): consecutive threadgroups = the row blocks of one output slice.
    const uint ny = max(ntg.y, 1u);
    const uint lin = tg.y * ntg.x + tg.x;
    const uint bx = lin / ny;
    const uint by = lin - bx * ny;
    const uint R = p.rows;
    const uint r0 = by * BR;
    if (r0 >= R) {
        return;  // threadgroup-uniform (before the only barrier)
    }
    const uint nb = min(BR, R - r0);
    const uint K = min(p.top_k, QW4_DQ_DC_P6M_KMAX);
    const uint tid = sg * 32u + lane;
    if (tid < nb) {  // stable insertion sort of row r0 + tid's valid (expert, slot) keys (== qw4_dq_dc_impl order)
        threadgroup uint* key = tg_key + tid * QW4_DQ_DC_P6M_KMAX;
        uint cnt = 0u;
        for (uint s = 0u; s < K; ++s) {
            const int e = ids[ulong(r0 + tid) * K + s];
            if (e < 0 || uint(e) >= p.n_experts) {
                continue;
            }
            const uint kv = (uint(e) << 4) | s;
            uint j = cnt;
            while (j > 0u && key[j - 1u] > kv) {
                key[j] = key[j - 1u];
                --j;
            }
            key[j] = kv;
            ++cnt;
        }
        tg_cnt[tid] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint CPR = (I * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n = bx * (SG * SLOTS) + sg * SLOTS + slot;
    if (n >= D) {
        return;  // LG-slot uniform; no barriers below
    }

    uint cur[BR];
    uint cnt[BR];
    float comb[BR];
    _Pragma("clang loop unroll(full)")
    for (uint b = 0u; b < BR; ++b) {
        cur[b] = 0u;
        cnt[b] = b < nb ? tg_cnt[b] : 0u;
        comb[b] = 0.0f;
    }
    const bool hf_bw = (p.flags & QW4_DQ_DC_HF_BITWISE) != 0u;
    const uint RB = I * BITS / 8u;
    while (true) {  // threadgroup-uniform (threadgroup data only); <= nb * K steps
        uint kv[BR];
        uint emin = 0xFFFFFFFFu;
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < BR; ++b) {
            kv[b] = cur[b] < cnt[b] ? tg_key[b * QW4_DQ_DC_P6M_KMAX + cur[b]] : 0xFFFFFFFFu;
            emin = cur[b] < cnt[b] ? min(emin, kv[b] >> 4) : emin;
        }
        if (emin == 0xFFFFFFFFu) {
            break;
        }
        uint mask = 0u;
        uint pr[BR];
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < BR; ++b) {
            const bool m = cur[b] < cnt[b] && (kv[b] >> 4) == emin;
            mask |= m ? (1u << b) : 0u;
            pr[b] = (r0 + b) * K + (kv[b] & 15u);
            cur[b] += m ? 1u : 0u;
        }
        device const Qw4DqExpertRef& ref = refs[emin];
        const uint G = ref.group_dn;
        const uint KG = I / G;
        const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
        device const uchar* wrow = ref.down_q + ulong(n) * ulong(RB);
        device const ushort* srow = ref.down_s + ulong(n) * ulong(KG);
        while (mask != 0u) {  // threadgroup-uniform; one entry per matching row
            const uint b0 = ctz(mask);
            mask &= mask - 1u;
            const uint p0 = qw4_dq_p6m_sel<BR>(pr, b0);
            if (mask != 0u) {
                const uint b1 = ctz(mask);
                mask &= mask - 1u;
                const uint p1 = qw4_dq_p6m_sel<BR>(pr, b1);
                const ulong xoff[2] = {ulong(p0) * ulong(I), ulong(p1) * ulong(I)};
                float y[2];
                qw4_dq_p6m_rows<BITS, 2u>(wrow, srow, ht, xoff, li, LG, CPR, G, bf, y);
                qw4_dq_p6m_comb_add<BR>(comb, b0, y[0], qw4_bf2f(wts[p0]), hf_bw);
                qw4_dq_p6m_comb_add<BR>(comb, b1, y[1], qw4_bf2f(wts[p1]), hf_bw);
            } else {
                const ulong xoff[1] = {ulong(p0) * ulong(I)};
                float y[1];
                qw4_dq_p6m_rows<BITS, 1u>(wrow, srow, ht, xoff, li, LG, CPR, G, bf, y);
                qw4_dq_p6m_comb_add<BR>(comb, b0, y[0], qw4_bf2f(wts[p0]), hf_bw);
            }
        }
    }

    float shv[BR];
    _Pragma("clang loop unroll(full)")
    for (uint b = 0u; b < BR; ++b) {
        shv[b] = 0.0f;
    }
    if ((p.flags & QW4_DQ_DC_HAS_SHARED_DQ) != 0u) {
        const uint sh_I = p.sh_d_ff;
        const uint sh_G = p.sh_group;
        const uint sh_KG = sh_I / sh_G;
        const uint sh_RB = sh_I * SH_BITS / 8u;
        const uint sh_CPR = sh_RB / 16u;
        const bool sh_bf = (p.flags & QW4_DQ_DC_SH_BF16) != 0u;
        device const uchar* wrow = sh_buf_or_q + ulong(n) * ulong(sh_RB);
        device const ushort* srow = sh_s + ulong(n) * ulong(sh_KG);
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < BR; b += 2u) {  // threadgroup-uniform conditions; constant indices
            if (b + 1u < nb) {
                const ulong xoff[2] = {ulong(r0 + b) * ulong(sh_I), ulong(r0 + b + 1u) * ulong(sh_I)};
                float sy[2];
                qw4_dq_p6m_rows<SH_BITS, 2u>(wrow, srow, sh_ht, xoff, li, LG, sh_CPR, sh_G, sh_bf, sy);
                shv[b] = qw4_dq_p6m_shv(sh_gate, p, r0 + b, sy[0]);
                if (b + 1u < BR) {
                    shv[b + 1u] = qw4_dq_p6m_shv(sh_gate, p, r0 + b + 1u, sy[1]);
                }
            } else if (b < nb) {
                const ulong xoff[1] = {ulong(r0 + b) * ulong(sh_I)};
                float sy[1];
                qw4_dq_p6m_rows<SH_BITS, 1u>(wrow, srow, sh_ht, xoff, li, LG, sh_CPR, sh_G, sh_bf, sy);
                shv[b] = qw4_dq_p6m_shv(sh_gate, p, r0 + b, sy[0]);
            }
        }
    } else if ((p.flags & QW4_DQ_DC_HAS_SHARED_BUF) != 0u) {
        device const ushort* sb = reinterpret_cast<device const ushort*>(sh_buf_or_q);
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < BR; ++b) {
            if (b < nb) {
                const uint r = r0 + b;
                const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(sh_gate[ulong(r) * p.gate_stride])));
                shv[b] = qw4_rA(sig * qw4_bf2f(sb[ulong(r) * p.shared_stride + n]));
            }
        }
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < BR; ++b) {
            if (b < nb) {
                qw4_dq_p6m_dc_store(out, hc_x, hc_inj, p, r0 + b, n, comb[b], shv[b]);
            }
        }
    }
}

#define QW4_DQ_DC_P6M_KERNEL(SUF, BITS, SH_BITS, SG, BR)                                                            \
    [[max_total_threads_per_threadgroup(SG * 32u)]]                                                                 \
    kernel void qw4_dq_moe_down_combine_p6m_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                  \
                                                  device const float* ht [[buffer(1)]],                             \
                                                  device const int* ids [[buffer(2)]],                              \
                                                  device const ushort* wts [[buffer(3)]],                           \
                                                  device const uchar* sh_buf_or_q [[buffer(4)]],                    \
                                                  device const ushort* sh_s [[buffer(5)]],                          \
                                                  device const float* sh_ht [[buffer(6)]],                          \
                                                  device const ushort* sh_gate [[buffer(7)]],                       \
                                                  device ushort* out [[buffer(8)]],                                 \
                                                  device ushort* hc_x [[buffer(9)]],                                \
                                                  device const ushort* hc_inj [[buffer(10)]],                       \
                                                  constant Qw4DqMoeDownCombineParams& p [[buffer(11)]],             \
                                                  uint2 tg [[threadgroup_position_in_grid]],                        \
                                                  uint2 ntg [[threadgroups_per_grid]],                              \
                                                  uint sg [[simdgroup_index_in_threadgroup]],                       \
                                                  uint lane [[thread_index_in_simdgroup]]) {                        \
        threadgroup uint tg_key[BR * QW4_DQ_DC_P6M_KMAX];                                                           \
        threadgroup uint tg_cnt[BR];                                                                                \
        qw4_dq_dc_mw_impl<BITS, SH_BITS, SG, BR>(refs, ht, ids, wts, sh_buf_or_q, sh_s, sh_ht, sh_gate, out, hc_x,  \
                                                 hc_inj, p, tg, ntg, sg, lane, tg_key, tg_cnt);                     \
    }

// Default: BR = 1 token row x 8 output rows per 64-thread threadgroup at LG 8 (grid (D / 8, R), y-inner swizzled,
// 68 B TG, zero per-thread stack sort arrays — beats r1/n2 across R=1..8 up to 1.144x in paired ABBA).
QW4_DQ_DC_P6M_KERNEL(i8, 8u, 8u, 2u, 1u)
QW4_DQ_DC_P6M_KERNEL(i4, 4u, 4u, 2u, 1u)
QW4_DQ_DC_P6M_KERNEL(i4_sh8, 4u, 8u, 2u, 1u)
// ABBA candidates: BR = 2 / BR = 4 (64 threads) and BR = 4 at 32 threads (4 output rows per threadgroup).
QW4_DQ_DC_P6M_KERNEL(i8_br2, 8u, 8u, 2u, 2u)
QW4_DQ_DC_P6M_KERNEL(i4_br2, 4u, 4u, 2u, 2u)
QW4_DQ_DC_P6M_KERNEL(i4_sh8_br2, 4u, 8u, 2u, 2u)
QW4_DQ_DC_P6M_KERNEL(i8_br4, 8u, 8u, 2u, 4u)
QW4_DQ_DC_P6M_KERNEL(i4_br4, 4u, 4u, 2u, 4u)
QW4_DQ_DC_P6M_KERNEL(i4_sh8_br4, 4u, 8u, 2u, 4u)
QW4_DQ_DC_P6M_KERNEL(i8_br4_t32, 8u, 8u, 1u, 4u)
QW4_DQ_DC_P6M_KERNEL(i4_br4_t32, 4u, 4u, 1u, 4u)
QW4_DQ_DC_P6M_KERNEL(i4_sh8_br4_t32, 4u, 8u, 1u, 4u)
#undef QW4_DQ_DC_P6M_KERNEL

// =========================================================================================================
// Phase N (P6N): IEEE-strict expert-COALESCED verify MoE for R = 2..8 token rows x top_k <= 8 (P = R * top_k <= 64).
//   qw4_dq_moe_dedup_r8        : ONE threadgroup of 32 threads. ids [R, K] -> the U unique VALID experts (0 <= e < E) in
//                                ascending id order, per unique expert its 64-bit PAIR mask (bit p of pair p = row * K +
//                                slot; a duplicate expert inside one row is simply a second bit), its row mask (bit t =
//                                row t routes to it), the first slot of each row (slot_idx [u * 8 + t], 0xFF = none), U and
//                                indirect threadgroup-grid args {grid_x, max(U, 1), 1}. Expert ids >= E / < 0 are skipped.
//   qw4_dq_moe_gu_p6n_coal_*   : threadgroup (x, u) fetches unique expert u's gate / up rows ONCE per 16-B chunk and dots
//                                them with the x~ rows of ALL of u's pairs (pair sub-batches of NP <= 2 | <= 4 in registers)
//                                via qw4_dq_p6m_gu_rows, i.e. per pair EXACTLY the qw4_dq_row_nr2 chain of
//                                qw4_dq_moe_gu_nowht_q1_* (chunks ascending per lane, fixed element order, same LG, same
//                                xor tree) -> BF16 h [P, I] 0-bit identical to gu_nowht_q1 (then the unchanged
//                                qw4_dq_moe_wht128). Experts whose bits_gu != BITS are skipped (== q1).
//   qw4_dq_moe_dn_p6n_coal_*   : threadgroup (x, u) fetches unique expert u's down rows ONCE and writes the raw FP32 dot
//                                y[p, n] = W_d[n] . h~_p for all of u's pairs (qw4_dq_p6m_rows: per pair == qw4_dq_row_n).
//   qw4_dq_moe_comb_p6n_*      : per (output row, token row) the stable (expert, slot) order of qw4_dq_dc_impl over the
//                                precomputed y: comb += rA(rA(y) * w) (rA'd under HF_BITWISE) + shared-expert down / gate
//                                + HcWrite exactly as qw4_dq_moe_down_combine_p6m_* (BR = 1, same LG) -> 0-bit identical.
// Rows-exact: per-pair arithmetic never depends on R, U, the overlap or the threadgroup => row t of an R-row call == the
// R = 1 decode kernels (gu_nowht_q1 / down_combine) on row t.
// Paired ABBA (fleetq #17973, E = 256, K = 8, D = 2048, I = 512, q4+sh8, exact overlap 1 - U / P, 32 routings / frame):
//   gate_up coal vs q1 + wht: 0.926x..1.016x at R = 5 / 8 even with a FREE (prebuilt) dedup (duplicate expert lines
//     already come from the SLC; 1.08x..1.14x only at R = 2 / 40 %) -> LOSER, do not wire.
//   down coal + comb vs down_combine_p6m: 1.084x..1.150x at 40 % overlap, 0.880x..0.974x at 0 %.
//   FULL verify MoE, q1 gate_up + dedup overlapped with sh_gu + coal down: 1.017x..1.025x at 40 %, 0.947x..0.958x at 0 %
//     (marginal; only worth it if the live verify overlap is reliably >= 40 %).
// =========================================================================================================
#define QW4_DQ_P6N_MAX_PAIRS 64u
#define QW4_DQ_P6N_DD_COUNT  0u     // u32 U
#define QW4_DQ_P6N_DD_IND    16u    // u32 [3] indirect threadgroup grid {grid_x, max(U, 1), 1}
#define QW4_DQ_P6N_DD_UNIQ   32u    // u32 [64] expert id of unique u (ascending)
#define QW4_DQ_P6N_DD_ROWM   288u   // u32 [64] row mask of unique u
#define QW4_DQ_P6N_DD_PAIRM  544u   // uint2 [64] pair mask of unique u (x: pairs 0..31, y: pairs 32..63)
#define QW4_DQ_P6N_DD_SLOT   1056u  // u8 [64 * 8] first slot of row t routed to unique u (0xFF: none)
#define QW4_DQ_P6N_DD_BYTES  1568u

struct Qw4DqP6nDedupParams {
    uint rows;       // R <= 8
    uint top_k;      // K <= 8
    uint n_experts;  // E <= 1024
    uint grid_x;     // x extent written into the indirect args
};

static inline uint qw4_dq_p6n_ballot(bool c) {
    return uint(static_cast<simd_vote::vote_t>(simd_ballot(c)));
}

// Buffers: 0 ids int [R * K] | 1 dd (QW4_DQ_P6N_DD_* layout, QW4_DQ_P6N_DD_BYTES) | 2 Qw4DqP6nDedupParams.
// Grid 1 x 32. R * K > 64, K > 8, R > 8 or E > 1024 -> U = 0 (host contract violation; no work downstream).
kernel void qw4_dq_moe_dedup_r8(device const int*                  ids  [[buffer(0)]],
                                device uchar*                      dd   [[buffer(1)]],
                                constant Qw4DqP6nDedupParams&      p    [[buffer(2)]],
                                uint                               lane [[thread_index_in_simdgroup]]) {
    const uint K = p.top_k;
    const uint P = p.rows * K;
    const uint E = p.n_experts;
    const bool fits = P <= QW4_DQ_P6N_MAX_PAIRS && K <= 8u && p.rows <= 8u && E <= 1024u;
    const int  e_lo = (fits && lane < P) ? ids[lane] : -1;
    const int  e_hi = (fits && lane + 32u < P) ? ids[lane + 32u] : -1;
    const bool v_lo = e_lo >= 0 && uint(e_lo) < E;
    const bool v_hi = e_hi >= 0 && uint(e_hi) < E;
    const uint W = (E + 31u) / 32u;  // <= 32 presence-bitmap words; lane w keeps word w
    uint word = 0u;
    for (uint w = 0u; w < W; ++w) {
        const uint b = ((v_lo && (uint(e_lo) >> 5) == w) ? (1u << (uint(e_lo) & 31u)) : 0u) |
                       ((v_hi && (uint(e_hi) >> 5) == w) ? (1u << (uint(e_hi) & 31u)) : 0u);
        const uint o = simd_or(b);
        word = (lane == w) ? o : word;
    }
    const uint pc = popcount(word);
    const uint excl = simd_prefix_exclusive_sum(pc);
    const uint U = fits ? simd_sum(pc) : 0u;
    // Unique index (ascending expert order) of each lane's two pairs.
    const uint wl = v_lo ? (uint(e_lo) >> 5) : 0u;
    const uint wh = v_hi ? (uint(e_hi) >> 5) : 0u;
    const uint wd_l = simd_shuffle(word, ushort(wl));
    const uint ex_l = simd_shuffle(excl, ushort(wl));
    const uint wd_h = simd_shuffle(word, ushort(wh));
    const uint ex_h = simd_shuffle(excl, ushort(wh));
    const uint u_lo = v_lo ? ex_l + popcount(wd_l & ((1u << (uint(e_lo) & 31u)) - 1u)) : 0xFFFFFFFFu;
    const uint u_hi = v_hi ? ex_h + popcount(wd_h & ((1u << (uint(e_hi) & 31u)) - 1u)) : 0xFFFFFFFFu;
    device uint*  uniq = reinterpret_cast<device uint*>(dd + QW4_DQ_P6N_DD_UNIQ);
    device uint*  rowm = reinterpret_cast<device uint*>(dd + QW4_DQ_P6N_DD_ROWM);
    device uint2* pairm = reinterpret_cast<device uint2*>(dd + QW4_DQ_P6N_DD_PAIRM);
    device uchar* slot = dd + QW4_DQ_P6N_DD_SLOT;
    const uint kmask = (K >= 32u) ? 0xFFFFFFFFu : ((1u << K) - 1u);
    for (uint u = 0u; u < U; ++u) {  // uniform; O(1) per unique expert (lane t < 8 owns row t's slot)
        const uint mlo = qw4_dq_p6n_ballot(u_lo == u);
        const uint mhi = qw4_dq_p6n_ballot(u_hi == u);
        const uint p0 = mlo != 0u ? ctz(mlo) : 32u + ctz(mhi);
        const int  eu = simd_shuffle(p0 < 32u ? e_lo : e_hi, ushort(p0 & 31u));
        const ulong pm = (ulong(mhi) << 32) | ulong(mlo);
        const uint t = lane;
        const uint bits = (t < p.rows) ? (uint(pm >> (t * K)) & kmask) : 0u;  // pairs [t K, t K + K) of row t
        const uint rm = qw4_dq_p6n_ballot(t < 8u && bits != 0u);
        if (t < 8u) {
            slot[u * 8u + t] = uchar(bits != 0u ? ctz(bits) : 0xFFu);
        }
        if (lane == 0u) {
            uniq[u] = uint(eu);
            rowm[u] = rm;
            pairm[u] = uint2(mlo, mhi);
        }
    }
    if (lane == 0u) {
        device uint* hdr = reinterpret_cast<device uint*>(dd);
        hdr[QW4_DQ_P6N_DD_COUNT / 4u] = U;
        hdr[QW4_DQ_P6N_DD_IND / 4u + 0u] = p.grid_x;
        hdr[QW4_DQ_P6N_DD_IND / 4u + 1u] = max(U, 1u);
        hdr[QW4_DQ_P6N_DD_IND / 4u + 2u] = 1u;
    }
}

// Pop the lowest set pair of (lo, hi) (non-empty).
static inline uint qw4_dq_p6n_pop(thread uint& lo, thread uint& hi) {
    if (lo != 0u) {
        const uint b = ctz(lo);
        lo &= lo - 1u;
        return b;
    }
    const uint b = 32u + ctz(hi);
    hi &= hi - 1u;
    return b;
}

// Unique expert u of the dedup table (threadgroup-uniform): false when u >= U or the id is out of range.
static inline bool qw4_dq_p6n_unique(device const uchar* dd, uint u, uint n_experts, thread uint& e, thread uint& lo,
                                     thread uint& hi) {
    const uint U = reinterpret_cast<device const uint*>(dd + QW4_DQ_P6N_DD_COUNT)[0];
    if (u >= min(U, QW4_DQ_P6N_MAX_PAIRS)) {
        return false;
    }
    e = reinterpret_cast<device const uint*>(dd + QW4_DQ_P6N_DD_UNIQ)[u];
    const uint2 m = reinterpret_cast<device const uint2*>(dd + QW4_DQ_P6N_DD_PAIRM)[u];
    lo = m.x;
    hi = m.y;
    return e < n_experts;
}

template <uint BITS, uint NP>
static inline void qw4_dq_p6n_gu_step(device const Qw4DqExpertRef& ref, device const float* xt, device ushort* h,
                                      constant Qw4DqMoeParams& p, thread uint& lo, thread uint& hi, uint n, bool ok,
                                      uint li, uint LG, uint CPR, bool bf) {
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint G = ref.group_gu;
    const uint KG = D / G;
    const uint RB = D * BITS / 8u;
    uint pr[NP];
    ulong xoff[NP];
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < NP; ++u) {
        pr[u] = qw4_dq_p6n_pop(lo, hi);
        xoff[u] = ulong(pr[u] / p.top_k) * ulong(p.x_stride);
    }
    float gv[NP];
    float uv[NP];
    qw4_dq_p6m_gu_rows<BITS, NP>(ref.gate_q + ulong(n) * ulong(RB), ref.gate_s + ulong(n) * ulong(KG),
                                 ref.up_q + ulong(n) * ulong(RB), ref.up_s + ulong(n) * ulong(KG), ok, xt, xoff, li,
                                 LG, CPR, G, bf, gv, uv);
    if (ok && li == 0u) {  // == qw4_swiglu: h = rA(rA(silu(g)) * u)
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < NP; ++u) {
            h[ulong(pr[u]) * ulong(I) + n] = qw4_f2bf(qw4_rA(qw4_rA(qw4_silu(qw4_rA(gv[u]))) * qw4_rA(uv[u])));
        }
    }
}

// Grid (ceil(I / rows_tg), Y, 1) x (32 * nsg) threads, rows_tg = nsg * (32 / LG) (production: 64 threads, == q1), Y >= U
// (64, or the dedup's indirect args). Buffers: 0 refs | 1 x~ FP32 [R, x_stride] | 2 dd (qw4_dq_moe_dedup_r8) | 3 h BF16
// [P, I] | 4 Qw4DqMoeParams (rows, top_k, d_model, d_ff, x_stride, n_experts).
template <uint BITS, uint NPM>
static inline void qw4_dq_gu_coal_impl(device const Qw4DqExpertRef* refs, device const float* xt,
                                       device const uchar* dd, device ushort* h, constant Qw4DqMoeParams& p,
                                       uint2 tg, uint sg, uint nsg, uint lane) {
    uint e = 0u, lo = 0u, hi = 0u;
    if (!qw4_dq_p6n_unique(dd, tg.y, p.n_experts, e, lo, hi)) {
        return;  // threadgroup-uniform
    }
    device const Qw4DqExpertRef& ref = refs[e];
    if (ref.bits_gu != BITS) {
        return;
    }
    const uint CPR = (p.d_model * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n_raw = tg.x * (nsg * SLOTS) + sg * SLOTS + slot;
    const bool ok = n_raw < p.d_ff;
    const uint n = ok ? n_raw : 0u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    while ((lo | hi) != 0u) {  // threadgroup-uniform; popcount <= 64
        const uint left = popcount(lo) + popcount(hi);
        if (NPM >= 4u && left >= 4u) {
            qw4_dq_p6n_gu_step<BITS, (NPM >= 4u ? 4u : 1u)>(ref, xt, h, p, lo, hi, n, ok, li, LG, CPR, bf);
        } else if (left >= 2u) {
            qw4_dq_p6n_gu_step<BITS, 2u>(ref, xt, h, p, lo, hi, n, ok, li, LG, CPR, bf);
        } else {
            qw4_dq_p6n_gu_step<BITS, 1u>(ref, xt, h, p, lo, hi, n, ok, li, LG, CPR, bf);
        }
    }
}

#define QW4_DQ_MOE_GU_P6N(SUF, BITS, NPM)                                                                           \
    kernel void qw4_dq_moe_gu_p6n_coal_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                       \
                                             device const float* xt [[buffer(1)]],                                  \
                                             device const uchar* dd [[buffer(2)]],                                  \
                                             device ushort* h [[buffer(3)]],                                        \
                                             constant Qw4DqMoeParams& p [[buffer(4)]],                              \
                                             uint2 tg [[threadgroup_position_in_grid]],                             \
                                             uint sg [[simdgroup_index_in_threadgroup]],                            \
                                             uint nsg [[simdgroups_per_threadgroup]],                               \
                                             uint lane [[thread_index_in_simdgroup]]) {                             \
        qw4_dq_gu_coal_impl<BITS, NPM>(refs, xt, dd, h, p, tg, sg, nsg, lane);                                      \
    }

QW4_DQ_MOE_GU_P6N(i8, 8u, 2u)
QW4_DQ_MOE_GU_P6N(i4, 4u, 2u)
QW4_DQ_MOE_GU_P6N(i8_np4, 8u, 4u)
QW4_DQ_MOE_GU_P6N(i4_np4, 4u, 4u)
#undef QW4_DQ_MOE_GU_P6N

// Coalesced routed down: grid (ceil(D / rows_tg), Y, 1) x (32 * nsg), rows_tg = nsg * (32 / LG(I, BITS)).
// Buffers: 0 refs | 1 h~ FP32 [P, I] | 2 dd | 3 y FP32 [P, D] (raw dots) | 4 Qw4DqMoeParams.
template <uint BITS, uint NPM>
static inline void qw4_dq_dn_coal_impl(device const Qw4DqExpertRef* refs, device const float* ht,
                                       device const uchar* dd, device float* y, constant Qw4DqMoeParams& p,
                                       uint2 tg, uint sg, uint nsg, uint lane) {
    uint e = 0u, lo = 0u, hi = 0u;
    if (!qw4_dq_p6n_unique(dd, tg.y, p.n_experts, e, lo, hi)) {
        return;
    }
    device const Qw4DqExpertRef& ref = refs[e];
    if (ref.bits_dn != BITS) {
        return;
    }
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint CPR = (I * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n = tg.x * (nsg * SLOTS) + sg * SLOTS + slot;
    if (n >= D) {
        return;  // LG-slot uniform; no barriers
    }
    const uint G = ref.group_dn;
    const uint KG = I / G;
    const uint RB = I * BITS / 8u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    device const uchar* wrow = ref.down_q + ulong(n) * ulong(RB);
    device const ushort* srow = ref.down_s + ulong(n) * ulong(KG);
    while ((lo | hi) != 0u) {  // threadgroup-uniform
        const uint left = popcount(lo) + popcount(hi);
        if (NPM >= 4u && left >= 4u) {
            constexpr uint NP = NPM >= 4u ? 4u : 1u;
            uint pr[NP];
            ulong xoff[NP];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < NP; ++u) {
                pr[u] = qw4_dq_p6n_pop(lo, hi);
                xoff[u] = ulong(pr[u]) * ulong(I);
            }
            float yv[NP];
            qw4_dq_p6m_rows<BITS, NP>(wrow, srow, ht, xoff, li, LG, CPR, G, bf, yv);
            if (li == 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < NP; ++u) {
                    y[ulong(pr[u]) * ulong(D) + n] = yv[u];
                }
            }
        } else if (left >= 2u) {
            uint pr[2];
            ulong xoff[2];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 2u; ++u) {
                pr[u] = qw4_dq_p6n_pop(lo, hi);
                xoff[u] = ulong(pr[u]) * ulong(I);
            }
            float yv[2];
            qw4_dq_p6m_rows<BITS, 2u>(wrow, srow, ht, xoff, li, LG, CPR, G, bf, yv);
            if (li == 0u) {
                y[ulong(pr[0]) * ulong(D) + n] = yv[0];
                y[ulong(pr[1]) * ulong(D) + n] = yv[1];
            }
        } else {
            const uint pr = qw4_dq_p6n_pop(lo, hi);
            const ulong xoff[1] = {ulong(pr) * ulong(I)};
            float yv[1];
            qw4_dq_p6m_rows<BITS, 1u>(wrow, srow, ht, xoff, li, LG, CPR, G, bf, yv);
            if (li == 0u) {
                y[ulong(pr) * ulong(D) + n] = yv[0];
            }
        }
    }
}

#define QW4_DQ_MOE_DN_P6N(SUF, BITS, NPM)                                                                           \
    kernel void qw4_dq_moe_dn_p6n_coal_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                       \
                                             device const float* ht [[buffer(1)]],                                  \
                                             device const uchar* dd [[buffer(2)]],                                  \
                                             device float* y [[buffer(3)]],                                         \
                                             constant Qw4DqMoeParams& p [[buffer(4)]],                              \
                                             uint2 tg [[threadgroup_position_in_grid]],                             \
                                             uint sg [[simdgroup_index_in_threadgroup]],                            \
                                             uint nsg [[simdgroups_per_threadgroup]],                               \
                                             uint lane [[thread_index_in_simdgroup]]) {                             \
        qw4_dq_dn_coal_impl<BITS, NPM>(refs, ht, dd, y, p, tg, sg, nsg, lane);                                      \
    }

QW4_DQ_MOE_DN_P6N(i8, 8u, 2u)
QW4_DQ_MOE_DN_P6N(i4, 4u, 2u)
QW4_DQ_MOE_DN_P6N(i8_np4, 8u, 4u)
QW4_DQ_MOE_DN_P6N(i4_np4, 4u, 4u)
#undef QW4_DQ_MOE_DN_P6N

// Exact-order combine over the precomputed raw routed dots y [P, D] (+ shared expert + HcWrite): per row r, the stable
// insertion order of the valid (expert, slot) keys (== qw4_dq_dc_impl / qw4_dq_dc_mw_impl), comb += rA(rA(y) * w); the
// shared-expert down uses the ROUTED LG (BITS) exactly like qw4_dq_dc_mw_impl. Grid (ceil(D / rows_tg), R, 1) x (32 SG),
// rows_tg = SG * (32 / LG), y-inner swizzled as down_combine_p6m. Buffers: IDENTICAL to qw4_dq_moe_down_combine_p6m_*
// except slot 1 = y FP32 [P, D] (instead of h~): 0 refs | 1 y | 2 ids | 3 w | 4 sh_buf_or_q | 5 sh_s | 6 sh_ht | 7 sh_gate
// | 8 out | 9 hc_x | 10 hc_inj | 11 Qw4DqMoeDownCombineParams.
template <uint BITS, uint SH_BITS, uint SG>
static inline void qw4_dq_comb_p6n_impl(device const float*                 y,
                                        device const int*                   ids,
                                        device const ushort*                wts,
                                        device const uchar*                 sh_buf_or_q,
                                        device const ushort*                sh_s,
                                        device const float*                 sh_ht,
                                        device const ushort*                sh_gate,
                                        device ushort*                      out,
                                        device ushort*                      hc_x,
                                        device const ushort*                hc_inj,
                                        constant Qw4DqMoeDownCombineParams& p,
                                        uint2                               tg,
                                        uint2                               ntg,
                                        uint                                sg,
                                        uint                                lane,
                                        threadgroup uint*                   tg_key,
                                        threadgroup uint*                   tg_cnt) {
    const uint ny = max(ntg.y, 1u);
    const uint lin = tg.y * ntg.x + tg.x;
    const uint bx = lin / ny;
    const uint r = lin - bx * ny;
    if (r >= p.rows) {
        return;  // threadgroup-uniform (before the only barrier)
    }
    const uint K = min(p.top_k, QW4_DQ_DC_P6M_KMAX);
    if (sg == 0u && lane == 0u) {
        uint cnt = 0u;
        for (uint s = 0u; s < K; ++s) {
            const int e = ids[ulong(r) * K + s];
            if (e < 0 || uint(e) >= p.n_experts) {
                continue;
            }
            const uint kv = (uint(e) << 4) | s;
            uint j = cnt;
            while (j > 0u && tg_key[j - 1u] > kv) {
                tg_key[j] = tg_key[j - 1u];
                --j;
            }
            tg_key[j] = kv;
            ++cnt;
        }
        tg_cnt[0] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint D = p.d_model;
    const uint CPR = (p.d_ff * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n = bx * (SG * SLOTS) + sg * SLOTS + slot;
    if (n >= D) {
        return;  // LG-slot uniform; no barriers below
    }
    const bool hf_bw = (p.flags & QW4_DQ_DC_HF_BITWISE) != 0u;
    float comb = 0.0f;
    const uint cnt = tg_cnt[0];
    for (uint i = 0u; i < cnt; ++i) {
        const uint pr = r * K + (tg_key[i] & 15u);
        const float ye = qw4_rA(qw4_rA(y[ulong(pr) * ulong(D) + n]) * qw4_bf2f(wts[pr]));
        comb = hf_bw ? qw4_rA(comb + ye) : (comb + ye);
    }
    float shv = 0.0f;
    if ((p.flags & QW4_DQ_DC_HAS_SHARED_DQ) != 0u) {
        const uint sh_I = p.sh_d_ff;
        const uint sh_G = p.sh_group;
        const uint sh_KG = sh_I / sh_G;
        const uint sh_RB = sh_I * SH_BITS / 8u;
        const uint sh_CPR = sh_RB / 16u;
        const bool sh_bf = (p.flags & QW4_DQ_DC_SH_BF16) != 0u;
        const ulong xoff[1] = {ulong(r) * ulong(sh_I)};
        float sy[1];
        qw4_dq_p6m_rows<SH_BITS, 1u>(sh_buf_or_q + ulong(n) * ulong(sh_RB), sh_s + ulong(n) * ulong(sh_KG), sh_ht,
                                     xoff, li, LG, sh_CPR, sh_G, sh_bf, sy);
        shv = qw4_dq_p6m_shv(sh_gate, p, r, sy[0]);
    } else if ((p.flags & QW4_DQ_DC_HAS_SHARED_BUF) != 0u) {
        device const ushort* sb = reinterpret_cast<device const ushort*>(sh_buf_or_q);
        const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(sh_gate[ulong(r) * p.gate_stride])));
        shv = qw4_rA(sig * qw4_bf2f(sb[ulong(r) * p.shared_stride + n]));
    }
    if (li == 0u) {
        qw4_dq_p6m_dc_store(out, hc_x, hc_inj, p, r, n, comb, shv);
    }
}

#define QW4_DQ_COMB_P6N_KERNEL(SUF, BITS, SH_BITS, SG)                                                              \
    [[max_total_threads_per_threadgroup(SG * 32u)]]                                                                 \
    kernel void qw4_dq_moe_comb_p6n_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                          \
                                          device const float* y [[buffer(1)]],                                      \
                                          device const int* ids [[buffer(2)]],                                      \
                                          device const ushort* wts [[buffer(3)]],                                   \
                                          device const uchar* sh_buf_or_q [[buffer(4)]],                            \
                                          device const ushort* sh_s [[buffer(5)]],                                  \
                                          device const float* sh_ht [[buffer(6)]],                                  \
                                          device const ushort* sh_gate [[buffer(7)]],                               \
                                          device ushort* out [[buffer(8)]],                                         \
                                          device ushort* hc_x [[buffer(9)]],                                        \
                                          device const ushort* hc_inj [[buffer(10)]],                               \
                                          constant Qw4DqMoeDownCombineParams& p [[buffer(11)]],                     \
                                          uint2 tg [[threadgroup_position_in_grid]],                                \
                                          uint2 ntg [[threadgroups_per_grid]],                                      \
                                          uint sg [[simdgroup_index_in_threadgroup]],                               \
                                          uint lane [[thread_index_in_simdgroup]]) {                                \
        (void)refs;                                                                                                 \
        threadgroup uint tg_key[QW4_DQ_DC_P6M_KMAX];                                                                \
        threadgroup uint tg_cnt[1];                                                                                 \
        qw4_dq_comb_p6n_impl<BITS, SH_BITS, SG>(y, ids, wts, sh_buf_or_q, sh_s, sh_ht, sh_gate, out, hc_x, hc_inj, p,  \
                                                tg, ntg, sg, lane, tg_key, tg_cnt);                                 \
    }

QW4_DQ_COMB_P6N_KERNEL(i8, 8u, 8u, 2u)
QW4_DQ_COMB_P6N_KERNEL(i4, 4u, 4u, 2u)
QW4_DQ_COMB_P6N_KERNEL(i4_sh8, 4u, 8u, 2u)
#undef QW4_DQ_COMB_P6N_KERNEL

// =========================================================================================================
// P6O (additive; every existing kernel name / struct / ABI above is unchanged)
// =========================================================================================================

// ---------------------------------------------------------------------------------------------------------
// qw4_dq_moe_gu_wht128_p6o_{i8,i4}: ONE dispatch == qw4_dq_moe_gu_nowht_q1_{i8,i4} -> barrier -> qw4_dq_moe_wht128
// (0-bit h~), without the BF16 h [P, I] round trip and without the second dispatch + barrier.
//   threadgroup (x, y) = (128-wide block x of I, pair y): the 128 gate + 128 up rows of the block are dotted with x~
//   (row y / top_k) by LG-lane slots (gate n / up n share ONE x~ float4 load; per-row chain == qw4_dq_row_nr2),
//   h = rA(rA(silu(rA(g))) * rA(u)) stays in FP32 threadgroup memory (== q1's BF16 store + wht128's load: h is
//   BF16-representable), then simdgroup 0 applies σ_dn (dq_lane_signs<4>) + the unnormalized dyn_wht_sg<128> and stores
//   FP32 h~ [P, I] (== qw4_dq_store_wht128). QW4_DQ_MOE_FLAG_NO_WHT (tests) stores h (== wht128 with NO_WHT).
// Skips (h~ untouched) exactly where q1 skips: pair >= min(n_pairs, 128), ids[pair] < 0 or >= n_experts,
// bits_gu != BITS (uniform-bucket layers only, as the q1 + wht128 production route).
// Thread-count agnostic: any power of two 32..1024 (512 B threadgroup memory, 1 barrier). Measured (fleetq #18189,
// #18195, #18201): wins only at INT8 R = 1 with 512 / 1024 threads (the whole q1 + wht128 headroom is 1.00x-1.09x:
// moe_str_gu is the expert-weight stream); 128 threads under-fill the GPU at small P (0.17x-0.55x at R = 1).
// Buffers: 0 refs | 1 x~ (FP32 [R, x_stride]) | 2 ids (int [P]) | 3 σ_dn SIGN_BITS (sign_mode 1, else any buffer)
//          | 4 h~ (FP32 [P, I]) | 5 Qw4DqMoeParams.   Grid: (I / 128, P, 1) x threads.
// ---------------------------------------------------------------------------------------------------------
template <uint BITS>
static inline void qw4_dq_p6o_gu_row(device const Qw4DqExpertRef& ref, uint n, bool ok, device const float* xr,
                                     uint li, uint LG, uint CPR, uint G, uint RB, uint KG, bool bf,
                                     thread float* gv, thread float* uv) {
    constexpr uint EPC = 128u / BITS;
    float acc[2] = {0.0f, 0.0f};  // gate, up
    for (uint c = li; c < CPR; c += LG) {
        const uint k0 = c * EPC;
        const uint sidx = k0 / G;
        const ulong nn = ulong(n);
        uint4 w[2];
        w[0] = ok ? *reinterpret_cast<device const uint4*>(ref.gate_q + nn * ulong(RB) + ulong(c) * 16ul) : uint4(0u);
        w[1] = ok ? *reinterpret_cast<device const uint4*>(ref.up_q + nn * ulong(RB) + ulong(c) * 16ul) : uint4(0u);
        const float sg = ok ? dq_scale(ref.gate_s[nn * ulong(KG) + sidx], bf) : 0.0f;
        const float su = ok ? dq_scale(ref.up_s[nn * ulong(KG) + sidx], bf) : 0.0f;
        float d[2];
        qw4_dq_dot<BITS, 2u>(w, reinterpret_cast<device const float4*>(xr + k0), d);
        acc[0] = fma(d[0], sg, acc[0]);
        acc[1] = fma(d[1], su, acc[1]);
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        acc[0] += simd_shuffle_xor(acc[0], ushort(o));
        acc[1] += simd_shuffle_xor(acc[1], ushort(o));
    }
    *gv = acc[0];
    *uv = acc[1];
}

template <uint BITS>
static inline void qw4_dq_p6o_gu_impl(device const Qw4DqExpertRef* refs, device const float* xt, device const int* ids,
                                      device const uint* sign_bits, device float* ht, constant Qw4DqMoeParams& p,
                                      uint2 tg, uint sg, uint nsg, uint lane, threadgroup float* hbuf) {
    const uint pair = tg.y;
    if (pair >= min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS)) {
        return;  // threadgroup-uniform (before the barrier)
    }
    const int e = ids[pair];
    if (e < 0 || uint(e) >= p.n_experts) {
        return;
    }
    device const Qw4DqExpertRef& ref = refs[uint(e)];
    if (ref.bits_gu != BITS) {
        return;
    }
    const uint I = p.d_ff;
    const uint n0 = tg.x * QW4_DQ_MOE_BLOCK;
    if (n0 >= I) {
        return;
    }
    const uint D = p.d_model;
    const uint G = ref.group_gu;
    const uint KG = D / G;
    const uint RB = D * BITS / 8u;
    const uint CPR = RB / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint STEP = nsg * SLOTS;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    device const float* xr = xt + ulong(pair / p.top_k) * ulong(p.x_stride);

    for (uint s0 = 0u; s0 < QW4_DQ_MOE_BLOCK; s0 += STEP) {  // threadgroup-uniform
        const uint sid = s0 + sg * SLOTS + slot;
        const bool ok = sid < QW4_DQ_MOE_BLOCK;
        float gv = 0.0f, uv = 0.0f;
        qw4_dq_p6o_gu_row<BITS>(ref, n0 + (ok ? sid : 0u), ok, xr, li, LG, CPR, G, RB, KG, bf, &gv, &uv);
        if (ok && li == 0u) {  // == qw4_swiglu / q1: h = rA(rA(silu(rA(g))) * rA(u))
            hbuf[sid] = qw4_rA(qw4_rA(qw4_silu(qw4_rA(gv))) * qw4_rA(uv));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) {
        return;  // simdgroup-uniform: simdgroup 0 rotates the block
    }
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = hbuf[4u * lane + i];
    }
    if ((p.flags & QW4_DQ_MOE_FLAG_NO_WHT) == 0u) {  // == qw4_dq_store_wht128
        const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), n0 + 4u * lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = dq_sign_apply(v[i], (sb >> i) & 1u);
        }
        dyn_wht_sg<128u, false>(v, lane);
    }
    *reinterpret_cast<device float4*>(ht + ulong(pair) * ulong(I) + n0 + 4u * lane) = float4(v[0], v[1], v[2], v[3]);
}

#define QW4_DQ_MOE_GU_P6O(SUF, BITS)                                                                                \
    [[max_total_threads_per_threadgroup(1024)]]                                                                     \
    kernel void qw4_dq_moe_gu_wht128_p6o_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                     \
                                               device const float* xt [[buffer(1)]],                                \
                                               device const int* ids [[buffer(2)]],                                 \
                                               device const uint* sign_bits [[buffer(3)]],                          \
                                               device float* ht [[buffer(4)]],                                      \
                                               constant Qw4DqMoeParams& p [[buffer(5)]],                            \
                                               uint2 tg [[threadgroup_position_in_grid]],                           \
                                               uint sg [[simdgroup_index_in_threadgroup]],                          \
                                               uint nsg [[simdgroups_per_threadgroup]],                             \
                                               uint lane [[thread_index_in_simdgroup]]) {                           \
        threadgroup float hbuf[QW4_DQ_MOE_BLOCK];                                                                   \
        qw4_dq_p6o_gu_impl<BITS>(refs, xt, ids, sign_bits, ht, p, tg, sg, nsg, lane, hbuf);                         \
    }

QW4_DQ_MOE_GU_P6O(i8, 8u)
QW4_DQ_MOE_GU_P6O(i4, 4u)
#undef QW4_DQ_MOE_GU_P6O

// ---------------------------------------------------------------------------------------------------------
// qw4_dq_lm_head_argmax_i8_p6o_r{5,6,7,8}: greedy DynamoQ WHT-INT8 lm_head stage 1, ONE monomorphic body per verify
// row count (drop-in for qw4_dq_lm_head_argmax_i8_p6m_r{6,8}: same 6-slot ABI, same NSG = 4 / NR = 2 geometry =>
// ROWS_TG = 32 at K >= 128, IDENTICAL n_blocks / blk_val / blk_id layout consumed by the unchanged
// qw4_dq_lm_head_argmax_stage2, so dq_lm_head_argmax_scratch_bytes(rows, n) is unchanged).
// Root cause of the p6m R >= 5 jump (fleetq #18189 / #18195 / #18201, V = 248320, D = 2048):
//   (1) host routing R = 5 -> p6m_r6, R = 7 -> p6m_r8 runs the PREDICATED non-FULL_R body sized for 6 / 8 rows
//       (p6m_r6 / r8 at R = 4 already cost 0.95x / 0.85x of p6m_r4 on identical work); an exact-R body wins 1.27x-1.31x;
//   (2) beyond the R ~ 4 DRAM floor (~0.95 ms) every verify row adds ~0.2 ms of contract-mandated FP32 work (4 float4
//       x~ L1 loads + 20 FP32 ops per 16-B weight chunk per row per vocab pair); R = 6 / 8 exact bodies sit on that
//       floor. Threadgroup-staged x~ (<= 4 KiB, conflict-free layout, prefetched) measured 1.14x / 0.89x / 1.22x / 1.02x
//       at R = 5..8 vs p6m route (slower than device x~: x~ is L1-resident, staging only adds 2 barriers per K tile);
//       NR = 4 spilled (0.42x-0.78x); 8 simdgroups / hoisted FP32 weights / no prefetch were within noise.
// Per (row, vocab n) arithmetic is line-for-line qw4_dq_head_argmax_p6m_run (chunks c = li, li + LG, .. ascending,
// float4 fma chain from 0, (x + y) + (z + w), fma by the group scale, LG-lane xor sum); the winner order (NaN last,
// larger value, then lower id) is a strict total order => 0-bit == dyn_dq_gemv_i8 + qw4_argmax (lowest-id ties).
// The next chunk's weights + scales are prefetched into registers while the current chunk is consumed.
// Buffers: 0 w (I8 [N, K]) | 1 s (F16|BF16 [N, K / G]) | 2 x~ (F32 [R, x_stride], x_stride % 4 == 0)
//          | 3 blk_val (F32 [R, n_blocks]) | 4 blk_id (U32 [R, n_blocks]) | 5 params (== Qw4DqHeadArgmaxParams).
// Grid: (n_blocks = ceil(N / ROWS_TG), ceil(R / RR), 1) x 128 threads; ROWS_TG = 4 x (32 / LG) x 2.
// ---------------------------------------------------------------------------------------------------------
struct Qw4DqP6oHeadArgmaxParams {  // byte-identical to Qw4DqHeadArgmaxParams (qw4_sampler.metal / qwen4_kernels.mm)
    uint N;
    uint K;
    uint G;
    uint R;
    uint x_stride;
    uint n_blocks;
    uint mode;  // kDqScaleBf16 (4): scales are BF16
    uint pad0;
};

#define QW4_DQ_P6O_HEAD_NSG 4u
#define QW4_DQ_P6O_HEAD_NR  2u

static inline bool qw4_dq_p6o_better(float va, uint ia, float vb, uint ib) {  // == qw4_better (qw4_sampler.metal)
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

static inline void qw4_dq_p6o_head_wload(device const uchar* w, device const ushort* s, uint n0, uint N, uint K,
                                         uint KG, uint G, uint c, uint CPT, bool bf, thread uint4* wv,
                                         thread float* sc) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < QW4_DQ_P6O_HEAD_NR; ++q) {
        const uint n = n0 + q;
        const bool ok = n < N && c < CPT;
        wv[q] = ok ? *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(K) + ulong(c) * 16ul) : uint4(0u);
        sc[q] = ok ? dq_scale(s[ulong(n) * ulong(KG) + (c * 16u) / G], bf) : 0.0f;
    }
}

template <uint RR, bool FULL_R>
static inline void qw4_dq_p6o_head_run(device const uchar* w, device const ushort* s, device const float* xt,
                                       device float* blk_val, device uint* blk_id,
                                       constant Qw4DqP6oHeadArgmaxParams& p, uint tg, uint row_base, uint Rw, uint sg,
                                       uint lane, threadgroup float* tv, threadgroup uint* ti) {
    constexpr uint NSG = QW4_DQ_P6O_HEAD_NSG;
    constexpr uint NR = QW4_DQ_P6O_HEAD_NR;
    const uint N = p.N;
    const uint K = p.K;
    const uint G = p.G;
    const uint CPT = K / 16u;
    uint LG = 8u;
    while (LG > CPT && LG > 1u) {
        LG >>= 1;
    }
    const uint SLOTS = 32u / LG;
    const uint ROWS_TG = NSG * SLOTS * NR;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n0 = tg * ROWS_TG + (sg * SLOTS + slot) * NR;
    const uint KG = K / G;
    const bool bf = dq_scale_is_bf16(p.mode);
    const uint nr = FULL_R ? RR : Rw;

    float acc[NR][RR];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < NR; ++q) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RR; ++r) {
            acc[q][r] = 0.0f;
        }
    }
    uint4 wn[NR];
    float sn[NR];
    qw4_dq_p6o_head_wload(w, s, n0, N, K, KG, G, li, CPT, bf, wn, sn);
    // Simdgroup-uniform step loop (t < NT; lane chunk c = t * LG + li, guarded): measured 6-10% faster than a per-lane
    // `c < CPT` loop (fleetq #18216 / #18220 vs #18195 / #18201).
    const uint NT = (CPT + LG - 1u) / LG;
    for (uint t = 0u; t < NT; ++t) {
        uint4 wc[NR];
        float scc[NR];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < NR; ++q) {
            wc[q] = wn[q];
            scc[q] = sn[q];
        }
        const uint c = t * LG + li;
        if (t + 1u < NT) {  // prefetch the lane's next chunk while this one is consumed
            qw4_dq_p6o_head_wload(w, s, n0, N, K, KG, G, c + LG, CPT, bf, wn, sn);
        }
        if (c >= CPT) {
            continue;  // partial last step (CPT % LG != 0): this lane has no chunk
        }
        half4 h[NR][4];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < NR; ++q) {
            h[q][0] = half4(as_type<char4>(wc[q].x));
            h[q][1] = half4(as_type<char4>(wc[q].y));
            h[q][2] = half4(as_type<char4>(wc[q].z));
            h[q][3] = half4(as_type<char4>(wc[q].w));
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RR; ++r) {
            if (FULL_R || r < Rw) {
                device const float4* xp =
                    reinterpret_cast<device const float4*>(xt + ulong(row_base + r) * ulong(p.x_stride) + c * 16u);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                const float4 x2 = xp[2];
                const float4 x3 = xp[3];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < NR; ++q) {
                    float4 p4 = float4(0.0f);
                    p4 = fma(float4(h[q][0]), x0, p4);
                    p4 = fma(float4(h[q][1]), x1, p4);
                    p4 = fma(float4(h[q][2]), x2, p4);
                    p4 = fma(float4(h[q][3]), x3, p4);
                    const float d = (p4.x + p4.y) + (p4.z + p4.w);
                    acc[q][r] = fma(d, scc[q], acc[q][r]);
                }
            }
        }
    }
    // Cross-simdgroup winner reduction (== qw4_dq_head_argmax_p6m_run).
    const uint tid = sg * 32u + lane;
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RR; ++r) {
        if (FULL_R || r < Rw) {
            float bvr = as_type<float>(0x7FC00000u);
            uint bir = 0xFFFFFFFFu;
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < NR; ++q) {
                float v = acc[q][r];
                for (uint o = 1u; o < LG; o <<= 1) {
                    v += simd_shuffle_xor(v, ushort(o));
                }
                const uint n = n0 + q;
                if (li == 0u && n < N && qw4_dq_p6o_better(v, n, bvr, bir)) {
                    bvr = v;
                    bir = n;
                }
            }
            for (uint o = 16u; o >= LG; o >>= 1) {
                const float ov = simd_shuffle_xor(bvr, ushort(o));
                const uint oi = simd_shuffle_xor(bir, ushort(o));
                if (qw4_dq_p6o_better(ov, oi, bvr, bir)) {
                    bvr = ov;
                    bir = oi;
                }
            }
            if (lane == 0u) {
                tv[sg * RR + r] = bvr;
                ti[sg * RR + r] = bir;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nr) {
        float wv = tv[tid];
        uint wi = ti[tid];
        for (uint ss = 1u; ss < NSG; ++ss) {
            const float ov = tv[ss * RR + tid];
            const uint oi = ti[ss * RR + tid];
            if (qw4_dq_p6o_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        blk_val[ulong(row_base + tid) * ulong(p.n_blocks) + tg] = wv;
        blk_id[ulong(row_base + tid) * ulong(p.n_blocks) + tg] = wi;
    }
}

template <uint RR>
[[max_total_threads_per_threadgroup(QW4_DQ_P6O_HEAD_NSG * 32u)]]
kernel void qw4_dq_lm_head_argmax_i8_p6o(device const uchar*                 w       [[buffer(0)]],
                                         device const ushort*                s       [[buffer(1)]],
                                         device const float*                 xt      [[buffer(2)]],
                                         device float*                       blk_val [[buffer(3)]],
                                         device uint*                        blk_id  [[buffer(4)]],
                                         constant Qw4DqP6oHeadArgmaxParams&  p       [[buffer(5)]],
                                         uint2                               tg      [[threadgroup_position_in_grid]],
                                         uint                                sg      [[simdgroup_index_in_threadgroup]],
                                         uint                                lane    [[thread_index_in_simdgroup]]) {
    threadgroup float tv[QW4_DQ_P6O_HEAD_NSG * RR];
    threadgroup uint ti[QW4_DQ_P6O_HEAD_NSG * RR];
    const uint row_base = tg.y * RR;
    if (row_base >= p.R) {
        return;  // threadgroup-uniform, before the barrier (also covers p.R == 0)
    }
    const uint Rw = min(p.R - row_base, RR);
    if (Rw == RR) {
        qw4_dq_p6o_head_run<RR, true>(w, s, xt, blk_val, blk_id, p, tg.x, row_base, RR, sg, lane, tv, ti);
    } else {
        qw4_dq_p6o_head_run<RR, false>(w, s, xt, blk_val, blk_id, p, tg.x, row_base, Rw, sg, lane, tv, ti);
    }
}

#define QW4_DQ_P6O_HEAD_SIG                                                                                        \
    device const uchar*, device const ushort*, device const float*, device float*, device uint*,                   \
    constant Qw4DqP6oHeadArgmaxParams&, uint2, uint, uint
template [[host_name("qw4_dq_lm_head_argmax_i8_p6o_r5")]] kernel void qw4_dq_lm_head_argmax_i8_p6o<5u>(QW4_DQ_P6O_HEAD_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6o_r6")]] kernel void qw4_dq_lm_head_argmax_i8_p6o<6u>(QW4_DQ_P6O_HEAD_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6o_r7")]] kernel void qw4_dq_lm_head_argmax_i8_p6o<7u>(QW4_DQ_P6O_HEAD_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6o_r8")]] kernel void qw4_dq_lm_head_argmax_i8_p6o<8u>(QW4_DQ_P6O_HEAD_SIG);
#undef QW4_DQ_P6O_HEAD_SIG

// =========================================================================================================
// Phase P (P6P): IEEE-strict verify / decode routed-MoE stream kernels (moe_str_gu / moe_str_dc), 0-bit identical to the
// production chain (measured winners only; sorted / y-inner pair order, NR = 2, one-TG-per-pair WHT-128, i8 gate_up and
// 2-expert down prefetch were measured losers / neutral and are not shipped):
//   qw4_dq_moe_gu_p6p_i4 : == qw4_dq_moe_gu_nowht_q1_i4 (BF16 h [P, I], same skips; the qw4_dq_moe_wht128 Stage 2 is
//                          unchanged). Per weight row the exact chain of qw4_dq_row_nr2 (chunks c = li, li + LG, ..
//                          ascending, qw4_dq_dot fixed element order, (x + y) + (z + w), fma by the group scale, LG-lane
//                          xor tree). Only LOADS change: the next chunk's gate / up weights + raw scales are prefetched
//                          into registers (software pipeline) and G = 128 experts use k0 >> 7 with a compile-time FP16 |
//                          BF16 scale decode (any other group size: the runtime dq_scale path). Grid (ceil(I / rows_tg),
//                          P, 1) x (32 nsg) threads (nsg = 1 | 2 | 4), rows_tg = nsg x (32 / LG). Buffers == q1.
//   qw4_dq_moe_dc_p6p_{i8,i4,i4_sh8}
//                        : == qw4_dq_moe_down_combine_r1_* / _p6m_* (BR = 1): one token row x 2 x (32 / LG) output rows
//                          per threadgroup, y-inner swizzled like p6m. The row's (expert, slot) keys are rank-sorted
//                          lane-parallel in every simdgroup (simd_shuffle; 0 threadgroup memory, 0 barriers, no stack
//                          arrays) => the exact stable insertion order of qw4_dq_dc_impl. I = 512 (LG = 8): each expert's
//                          CPL chunks (weights + raw scales) are loaded as one register block, then dotted with the
//                          compile-time scale decode; other I: the generic qw4_dq_row_n chain. Shared expert + HcWrite
//                          exactly as p6m BR = 1. Same 12-slot ABI / params as qw4_dq_moe_down_combine_p6m_*; grid
//                          (ceil(D / rows_tg), R, 1) x 64 threads, rows_tg = 2 x (32 / LG). top_k <= 16.
// =========================================================================================================

// Scale decode: SC 0 = FP16 (exact widening), 1 = BF16, 2 = runtime (dq_scale).
template <uint SC>
static inline float qw4_dq_p6p_scale(ushort raw, bool bf) {
    if constexpr (SC == 0u) {
        return float(as_type<half>(raw));
    } else if constexpr (SC == 1u) {
        return as_type<float>(uint(raw) << 16);
    } else {
        return dq_scale(raw, bf);
    }
}

// Gate / up row n0 of one LG-lane slot; SC < 2 => group 128.
template <uint BITS, uint SC>
static inline void qw4_dq_p6p_gu_body(device const Qw4DqExpertRef& ref, device const float* xr, device ushort* hrow,
                                      uint n0, uint D, uint li, uint LG, uint CPR, bool bf) {
    constexpr uint EPC = 128u / BITS;
    const uint G = ref.group_gu;
    const uint KG = (SC < 2u) ? (D >> 7) : D / G;
    const ulong RB = ulong(D * BITS / 8u);
    device const uchar* wg = ref.gate_q + ulong(n0) * RB;
    device const uchar* wu = ref.up_q + ulong(n0) * RB;
    device const ushort* sgp = ref.gate_s + ulong(n0) * ulong(KG);
    device const ushort* sup = ref.up_s + ulong(n0) * ulong(KG);
    float ag = 0.0f;
    float au = 0.0f;
    uint4 wn[2] = {uint4(0u), uint4(0u)};
    ushort sn[2] = {ushort(0), ushort(0)};
    uint c = li;
    if (c < CPR) {
        const uint sidx = (SC < 2u) ? ((c * EPC) >> 7) : (c * EPC) / G;
        wn[0] = *reinterpret_cast<device const uint4*>(wg + ulong(c) * 16ul);
        wn[1] = *reinterpret_cast<device const uint4*>(wu + ulong(c) * 16ul);
        sn[0] = sgp[sidx];
        sn[1] = sup[sidx];
    }
    for (; c < CPR; c += LG) {
        const uint4 w[2] = {wn[0], wn[1]};
        const ushort s0 = sn[0];
        const ushort s1 = sn[1];
        const uint cn = c + LG;
        if (cn < CPR) {  // software pipeline: next chunk in flight while this one is consumed
            const uint sidx = (SC < 2u) ? ((cn * EPC) >> 7) : (cn * EPC) / G;
            wn[0] = *reinterpret_cast<device const uint4*>(wg + ulong(cn) * 16ul);
            wn[1] = *reinterpret_cast<device const uint4*>(wu + ulong(cn) * 16ul);
            sn[0] = sgp[sidx];
            sn[1] = sup[sidx];
        }
        float d[2];
        qw4_dq_dot<BITS, 2u>(w, reinterpret_cast<device const float4*>(xr + c * EPC), d);
        ag = fma(d[0], qw4_dq_p6p_scale<SC>(s0, bf), ag);
        au = fma(d[1], qw4_dq_p6p_scale<SC>(s1, bf), au);
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        ag += simd_shuffle_xor(ag, ushort(o));
        au += simd_shuffle_xor(au, ushort(o));
    }
    if (li == 0u) {  // == qw4_dq_gu_pair_swiglu: h = rA(rA(silu(rA(g))) * rA(u))
        hrow[n0] = qw4_f2bf(qw4_rA(qw4_rA(qw4_silu(qw4_rA(ag))) * qw4_rA(au)));
    }
}

template <uint BITS>
static inline void qw4_dq_gu_p6p_impl(device const Qw4DqExpertRef* refs, device const float* xt, device const int* ids,
                                      device ushort* h, constant Qw4DqMoeParams& p, uint2 tg, uint sg, uint nsg,
                                      uint lane) {
    const uint pair = tg.y;
    if (pair >= min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS)) {
        return;
    }
    const int e = ids[pair];
    if (e < 0 || uint(e) >= p.n_experts) {
        return;
    }
    device const Qw4DqExpertRef& ref = refs[uint(e)];
    if (ref.bits_gu != BITS) {
        return;
    }
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint CPR = (D * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n0 = tg.x * (nsg * SLOTS) + sg * SLOTS + slot;
    if (n0 >= I) {
        return;  // LG-slot uniform (the xor tree never crosses slots)
    }
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    device const float* xr = xt + ulong(pair / p.top_k) * ulong(p.x_stride);
    device ushort* hrow = h + ulong(pair) * ulong(I);
    if (ref.group_gu == 128u && (D & 127u) == 0u) {
        if (bf) {
            qw4_dq_p6p_gu_body<BITS, 1u>(ref, xr, hrow, n0, D, li, LG, CPR, true);
        } else {
            qw4_dq_p6p_gu_body<BITS, 0u>(ref, xr, hrow, n0, D, li, LG, CPR, false);
        }
    } else {
        qw4_dq_p6p_gu_body<BITS, 2u>(ref, xr, hrow, n0, D, li, LG, CPR, bf);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qw4_dq_moe_gu_p6p_i4(device const Qw4DqExpertRef* refs [[buffer(0)]],
                                 device const float*          xt   [[buffer(1)]],
                                 device const int*            ids  [[buffer(2)]],
                                 device ushort*               h    [[buffer(3)]],
                                 constant Qw4DqMoeParams&     p    [[buffer(4)]],
                                 uint2                        tg   [[threadgroup_position_in_grid]],
                                 uint                         sg   [[simdgroup_index_in_threadgroup]],
                                 uint                         nsg  [[simdgroups_per_threadgroup]],
                                 uint                         lane [[thread_index_in_simdgroup]]) {
    qw4_dq_gu_p6p_impl<4u>(refs, xt, ids, h, p, tg, sg, nsg, lane);
}

// ---- dc_p6p ----------------------------------------------------------------------------------------------
// Per-expert register block of the I = 512 fast path: CPL chunks of one LG = 8 lane (chunk c = li + 8 j).
template <uint BITS>
struct Qw4DqP6pCpl {
    enum : uint { value = (512u * BITS / 8u / 16u) / 8u };  // i8: 4, i4: 2
};

template <uint BITS>
struct Qw4DqP6pDnBlk {
    uint4  w[Qw4DqP6pCpl<BITS>::value];
    ushort s[Qw4DqP6pCpl<BITS>::value];
    uint   pair;
    bool   bf;
};

template <uint BITS>
static inline void qw4_dq_p6p_dn_load(device const Qw4DqExpertRef* refs, uint kv, uint r, uint K, uint n, uint li,
                                      thread Qw4DqP6pDnBlk<BITS>& b) {
    constexpr uint CPL = Qw4DqP6pCpl<BITS>::value;
    constexpr uint EPC = 128u / BITS;
    constexpr uint RB = 512u * BITS / 8u;
    device const Qw4DqExpertRef& ref = refs[kv >> 4];
    const uint G = ref.group_dn;
    const bool g128 = G == 128u;
    const uint KG = g128 ? 4u : 512u / G;
    b.pair = r * K + (kv & 15u);
    b.bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    device const uchar* wrow = ref.down_q + ulong(n) * ulong(RB);
    device const ushort* srow = ref.down_s + ulong(n) * ulong(KG);
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < CPL; ++j) {
        const uint c = li + 8u * j;
        b.w[j] = *reinterpret_cast<device const uint4*>(wrow + ulong(c) * 16ul);
        b.s[j] = srow[g128 ? ((c * EPC) >> 7) : (c * EPC) / G];
    }
}

template <uint BITS, uint SC>
static inline float qw4_dq_p6p_dn_dot(thread const Qw4DqP6pDnBlk<BITS>& b, device const float* x, uint li) {
    constexpr uint CPL = Qw4DqP6pCpl<BITS>::value;
    constexpr uint EPC = 128u / BITS;
    float acc = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < CPL; ++j) {
        const uint c = li + 8u * j;
        float d;
        qw4_dq_dot<BITS, 1u>(&b.w[j], reinterpret_cast<device const float4*>(x + c * EPC), &d);
        acc = fma(d, qw4_dq_p6p_scale<SC>(b.s[j], b.bf), acc);
    }
    return acc;
}

template <uint BITS, uint SH_BITS>
static inline void qw4_dq_dc_p6p_impl(device const Qw4DqExpertRef*         refs,
                                      device const float*                  ht,
                                      device const int*                    ids,
                                      device const ushort*                 wts,
                                      device const uchar*                  sh_buf_or_q,
                                      device const ushort*                 sh_s,
                                      device const float*                  sh_ht,
                                      device const ushort*                 sh_gate,
                                      device ushort*                       out,
                                      device ushort*                       hc_x,
                                      device const ushort*                 hc_inj,
                                      constant Qw4DqMoeDownCombineParams&  p,
                                      uint2                                tg,
                                      uint2                                ntg,
                                      uint                                 sg,
                                      uint                                 nsg,
                                      uint                                 lane) {
    const uint ny = max(ntg.y, 1u);
    const uint lin = tg.y * ntg.x + tg.x;
    const uint bx = lin / ny;
    const uint r = lin - bx * ny;
    if (r >= p.rows) {
        return;  // threadgroup-uniform
    }
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint K = min(p.top_k, QW4_DQ_DC_P6M_KMAX);

    // Lane-parallel stable rank sort of row r's valid (expert, slot) keys (every simdgroup, all 32 lanes active).
    const bool lv = lane < K;
    const int e_l = lv ? ids[ulong(r) * K + lane] : -1;
    const bool v_l = lv && e_l >= 0 && uint(e_l) < p.n_experts;
    const uint key = v_l ? ((uint(e_l) << 4) | lane) : 0xFFFFFFFFu;
    uint rank = 0u;
    for (uint j = 0u; j < K; ++j) {
        rank += simd_shuffle(key, ushort(j)) < key ? 1u : 0u;
    }
    uint sk = 0xFFFFFFFFu;  // lane l: the l-th smallest valid key
    uint nvalid = 0u;
    for (uint j = 0u; j < K; ++j) {
        const uint kj = simd_shuffle(key, ushort(j));
        const uint rj = simd_shuffle(rank, ushort(j));
        const bool vj = kj != 0xFFFFFFFFu;
        nvalid += vj ? 1u : 0u;
        sk = (vj && rj == lane) ? kj : sk;
    }

    const uint CPR = (I * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n_raw = bx * (nsg * SLOTS) + sg * SLOTS + slot;
    const bool ok = n_raw < D;
    const uint n = ok ? n_raw : 0u;  // all lanes stay in the (uniform) walk; only stores are predicated

    float comb = 0.0f;
    const bool hf_bw = (p.flags & QW4_DQ_DC_HF_BITWISE) != 0u;
    for (uint i = 0u; i < nvalid; ++i) {  // threadgroup-uniform
        const uint kv = simd_shuffle(sk, ushort(i));
        float y;
        uint pair;
        if (I == 512u && LG == 8u) {
            Qw4DqP6pDnBlk<BITS> b;
            qw4_dq_p6p_dn_load<BITS>(refs, kv, r, K, n, li, b);
            device const float* x = ht + ulong(b.pair) * ulong(I);
            y = b.bf ? qw4_dq_p6p_dn_dot<BITS, 1u>(b, x, li) : qw4_dq_p6p_dn_dot<BITS, 0u>(b, x, li);
            for (uint o = 1u; o < 8u; o <<= 1) {
                y += simd_shuffle_xor(y, ushort(o));
            }
            pair = b.pair;
        } else {  // generic I: == qw4_dq_row_n<BITS, 1>
            device const Qw4DqExpertRef& ref = refs[kv >> 4];
            pair = r * K + (kv & 15u);
            const uint G = ref.group_dn;
            const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
            float yv[1];
            qw4_dq_row_n<BITS, 1u>(ref.down_q, ref.down_s, n, D, I * BITS / 8u, I / G, ht + ulong(pair) * ulong(I), li,
                                   LG, CPR, G, bf, yv);
            y = yv[0];
        }
        const float ye = qw4_rA(qw4_rA(y) * qw4_bf2f(wts[pair]));
        comb = hf_bw ? qw4_rA(comb + ye) : (comb + ye);
    }

    float shv = 0.0f;
    if ((p.flags & QW4_DQ_DC_HAS_SHARED_DQ) != 0u) {
        const uint sh_I = p.sh_d_ff;
        const uint sh_G = p.sh_group;
        const uint sh_KG = sh_I / sh_G;
        const uint sh_RB = sh_I * SH_BITS / 8u;
        const uint sh_CPR = sh_RB / 16u;
        const bool sh_bf = (p.flags & QW4_DQ_DC_SH_BF16) != 0u;
        const ulong xoff[1] = {ulong(r) * ulong(sh_I)};
        float sy[1];
        qw4_dq_p6m_rows<SH_BITS, 1u>(sh_buf_or_q + ulong(n) * ulong(sh_RB), sh_s + ulong(n) * ulong(sh_KG), sh_ht, xoff,
                                     li, LG, sh_CPR, sh_G, sh_bf, sy);
        shv = qw4_dq_p6m_shv(sh_gate, p, r, sy[0]);
    } else if ((p.flags & QW4_DQ_DC_HAS_SHARED_BUF) != 0u) {
        const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(sh_gate[ulong(r) * p.gate_stride])));
        device const ushort* sb = reinterpret_cast<device const ushort*>(sh_buf_or_q);
        shv = qw4_rA(sig * qw4_bf2f(sb[ulong(r) * p.shared_stride + n]));
    }
    if (ok && li == 0u) {
        qw4_dq_p6m_dc_store(out, hc_x, hc_inj, p, r, n, comb, shv);
    }
}

#define QW4_DQ_DC_P6P_KERNEL(SUF, BITS, SH_BITS)                                                                    \
    [[max_total_threads_per_threadgroup(64)]]                                                                       \
    kernel void qw4_dq_moe_dc_p6p_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                            \
                                        device const float* ht [[buffer(1)]],                                       \
                                        device const int* ids [[buffer(2)]],                                        \
                                        device const ushort* wts [[buffer(3)]],                                     \
                                        device const uchar* sh_buf_or_q [[buffer(4)]],                              \
                                        device const ushort* sh_s [[buffer(5)]],                                    \
                                        device const float* sh_ht [[buffer(6)]],                                    \
                                        device const ushort* sh_gate [[buffer(7)]],                                 \
                                        device ushort* out [[buffer(8)]],                                           \
                                        device ushort* hc_x [[buffer(9)]],                                          \
                                        device const ushort* hc_inj [[buffer(10)]],                                 \
                                        constant Qw4DqMoeDownCombineParams& p [[buffer(11)]],                       \
                                        uint2 tg [[threadgroup_position_in_grid]],                                  \
                                        uint2 ntg [[threadgroups_per_grid]],                                        \
                                        uint sg [[simdgroup_index_in_threadgroup]],                                 \
                                        uint nsg [[simdgroups_per_threadgroup]],                                    \
                                        uint lane [[thread_index_in_simdgroup]]) {                                  \
        qw4_dq_dc_p6p_impl<BITS, SH_BITS>(refs, ht, ids, wts, sh_buf_or_q, sh_s, sh_ht, sh_gate, out, hc_x, hc_inj,  \
                                          p, tg, ntg, sg, nsg, lane);                                               \
    }

QW4_DQ_DC_P6P_KERNEL(i8, 8u, 8u)
QW4_DQ_DC_P6P_KERNEL(i4, 4u, 4u)
QW4_DQ_DC_P6P_KERNEL(i4_sh8, 4u, 8u)
#undef QW4_DQ_DC_P6P_KERNEL

// =========================================================================================================
// Phase Q (P6Q) expert-DEDUPLICATED verify MoE (R = 2..8): MEASURED LOSER, removed (nothing wired; the P6P stream
// kernels above stay the R = 1..8 moe_str_gu / moe_str_dc path). Second independent design after P6N (coal above).
//   Tried (0-bit vs production: gu 768/768 + rows-exact 384/384, dc 4608/4608 + rows-exact 1404/1404, i8 / i4 / i4_sh8,
//   mixed FP16 / BF16 / subnormal scales, G 64 / 128, -1 / >= E ids, identical / disjoint / m > 8 routings):
//     gu_dedup_{i8,i4}   : gu_p6p grid, O(1) ballot leader election per pair (no bucketer dispatch), leader TG fetches
//                          each gate / up chunk ONCE for all m <= 8 pairs (qw4_dq_p6m_dotn, NP = m switch).
//     dc_dedup_*_s{1,2,4}: grid (D / 4) x 32 S, all R rows per TG, in-register ascending unique-expert walk, S
//                          simdgroups split the experts (next block prefetched), ye / shv staged in 1.1 KiB TG memory,
//                          exact (expert, slot) combine + shared + HcWrite by simdgroup 0.
//   Paired ABBA (fleetq #19000, E 256, K 8, D 2048, I = Is = 512, 32 fresh routings / frame, 9 cycles, cycle 0 dropped;
//   ratio = production / dedup, > 1 = dedup faster; "real" U = 8 + 4.4 (R - 1) = 12 / 21 / 30 / 34 / 39 at R = 2..8):
//     gu i4 (both 35B profiles) vs gu_p6p_i4 64 t : real 0.778 / 0.841 / 0.904 / 0.935 / 0.955, disj 0.95..1.00
//     gu i8 vs gu_nowht_q1_i8 64 t                : real 0.95..1.02, disj 0.98..1.01 (neutral)
//     dc DynamoQ (i8 dn + i8 sh) vs dc_p6p        : S = 2 | 4: real 0.56..0.72, disj 0.59..0.71 (S = 1: 0.44..0.61)
//     dc DynamoQ-Q4 (i4_sh8) vs dc_p6p            : S = 2: real 0.78..0.84, disj 0.59..0.70 (S = 1 | 4 worse)
//     R = 1 (no dedup possible): gu i4 1.011x vs gu_p6p (production R = 1 is q1), dc 0.68..0.88x -> no R = 1 win.
//   Why (base GB/s on UNIQUE expert bytes, real vs disjoint): i8 gate_up 538 / 544 (R = 6), 530 / 546 (R = 8) GB/s of
//   614 nominal and i8 down 473 / 505, 472 / 518 => base time already scales with U, not R K: duplicate expert lines are
//   served by the SLC while the first fetch is in flight, so there are no DRAM bytes left to deduplicate. INT4 gate_up
//   time scales with P instead (136 us real vs 139 us disjoint at R = 8): it is bound by the per-pair FP32 x~ operand
//   traffic (4 B / element, ~0.27 GB of L1 loads per R = 8 call) + FMAs, which dedup cannot reduce — it only serializes m pairs
//   into the leader threadgroup (and the NP = 8 register allocation costs occupancy even at m = 1). The fused dc loses R x
//   threadgroup parallelism vs dc_p6p's (D / 8, R) grid and every simdgroup re-walks up to 64 ids.
// =========================================================================================================

// =========================================================================================================
// Phase R (P6R): barrier-free INT2 routed-MoE stream kernels for DynamoQ-Q3 decode / verify (R = 1..8 rows, P <= 128
// pairs). Rollback DYNAMO_NO_P6R_MOE_I2_OPT=1 (host keeps qw4_dq_moe_gu_nowht_q1_i2 / gate_up_i2 + down_i2 + combine).
// IEEE-strict, 0 threadgroup memory, 0 barriers, rows-exact (a row's bits never depend on R or on the other rows).
//   qw4_dq_moe_gu_p6r_i2{,_n1}: == qw4_dq_moe_gu_nowht_q1_i2 (BF16 h [P, I], same skips; qw4_dq_moe_wht128 Stage 2
//       unchanged). Per weight row the exact qw4_dq_row_nr2 chain (chunks c = li, li + LG, .. ascending, qw4_dq_dot fixed
//       element order, (x + y) + (z + w), fma by the group scale, LG-lane xor tree, h = rA(rA(silu(rA(g))) * rA(u))).
//       Load schedule of gu_p6p (next chunk's weights + raw scales prefetched into registers, compile-time FP16 | BF16
//       scale decode for G = 128) plus, in the default NRO = 2 variant, TWO consecutive output rows per LG-lane slot:
//       an INT2 chunk is 16 B of weights against 64 FP32 x~ elements (256 B of L1 operand traffic), so sharing each x~
//       chunk between 4 weight rows (gate / up of rows n, n + 1) halves the dominant operand traffic. `_n1` (NRO = 1) is
//       the gu_p6p<2> twin kept for the ABBA. Grid (ceil(I / rows_tg), P, 1) x (32 nsg) threads, rows_tg =
//       nsg x (32 / LG) x NRO. Buffers == q1: 0 refs | 1 x~ F32 [R, x_stride] | 2 ids | 3 h BF16 [P, I] | 4 params.
//   qw4_dq_moe_dc_p6r_i2{,_sh4,_sh8}{,_n2}: fused INT2 down + combine + shared expert + HcWrite. Per (token row, output
//       row): y = the exact qw4_dq_row chain of qw4_dq_moe_down_i2, y_e = rA(rA(y) * w), combine in ascending
//       (expert, slot) order (lane-parallel stable rank sort of dc_p6p; FP32 sum, or rA per step with HF_BITWISE),
//       shared = rA(rA(sigmoid(gate)) * rA(W_sh h~_sh)) (SHARED_DQ, SH_BITS-bit) or rA(rA(sigmoid(gate)) * shared[n])
//       (SHARED_BUF), out = bf16(comb + shared), HcWrite => 0-bit == qw4_dq_moe_down_i2 + qw4_moe_combine (SHARED_BUF)
//       and == the dc_impl / dc_p6p chain. I = 512 (LG = 8, one chunk per lane) dots in registers; other I take the
//       generic qw4_dq_row_n chain. `_n2`: TWO output rows per slot (each h~ chunk shared by 2 weight rows; ABBA
//       candidate). Same 12-slot ABI / params as qw4_dq_moe_dc_p6p_*; grid (ceil(D / rows_tg), R, 1) x 64 threads,
//       rows_tg = 2 x (32 / LG) x NRD. top_k <= 16.
// =========================================================================================================

template <uint SC>
static inline float qw4_dq_p6r_scale(ushort raw, bool bf) {
    return qw4_dq_p6p_scale<SC>(raw, bf);
}

// NRO output rows n0 .. n0 + NRO - 1 of one LG-lane slot (weight rows 2 j = gate, 2 j + 1 = up of row n0 + j). Rows
// >= I clamp to I - 1 for the (never stored) computation so every lane of the slot stays in the uniform walk.
template <uint BITS, uint SC, uint NRO>
static inline void qw4_dq_p6r_gu_body(device const Qw4DqExpertRef& ref, device const float* xr, device ushort* hrow,
                                      uint n0, uint I, uint D, uint li, uint LG, uint CPR, bool bf) {
    constexpr uint EPC = 128u / BITS;
    constexpr uint NW = 2u * NRO;
    const uint G = ref.group_gu;
    const uint KG = (SC < 2u) ? (D >> 7) : D / G;
    const ulong RB = ulong(D * BITS / 8u);
    device const uchar* wrow[NW];
    device const ushort* srow[NW];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NRO; ++j) {
        const ulong n = ulong(min(n0 + j, I - 1u));
        wrow[2u * j + 0u] = ref.gate_q + n * RB;
        wrow[2u * j + 1u] = ref.up_q + n * RB;
        srow[2u * j + 0u] = ref.gate_s + n * ulong(KG);
        srow[2u * j + 1u] = ref.up_s + n * ulong(KG);
    }
    float acc[NW];
    uint4 wn[NW];
    ushort sn[NW];
    _Pragma("clang loop unroll(full)")
    for (uint k = 0u; k < NW; ++k) {
        acc[k] = 0.0f;
        wn[k] = uint4(0u);
        sn[k] = ushort(0);
    }
    uint c = li;
    if (c < CPR) {
        const uint sidx = (SC < 2u) ? ((c * EPC) >> 7) : (c * EPC) / G;
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < NW; ++k) {
            wn[k] = *reinterpret_cast<device const uint4*>(wrow[k] + ulong(c) * 16ul);
            sn[k] = srow[k][sidx];
        }
    }
    for (; c < CPR; c += LG) {
        uint4 w[NW];
        ushort s[NW];
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < NW; ++k) {
            w[k] = wn[k];
            s[k] = sn[k];
        }
        const uint cn = c + LG;
        if (cn < CPR) {  // software pipeline: next chunk in flight while this one is consumed
            const uint sidx = (SC < 2u) ? ((cn * EPC) >> 7) : (cn * EPC) / G;
            _Pragma("clang loop unroll(full)")
            for (uint k = 0u; k < NW; ++k) {
                wn[k] = *reinterpret_cast<device const uint4*>(wrow[k] + ulong(cn) * 16ul);
                sn[k] = srow[k][sidx];
            }
        }
        float d[NW];
        qw4_dq_dot<BITS, NW>(w, reinterpret_cast<device const float4*>(xr + c * EPC), d);
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < NW; ++k) {
            acc[k] = fma(d[k], qw4_dq_p6r_scale<SC>(s[k], bf), acc[k]);
        }
    }
    for (uint o = 1u; o < LG; o <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < NW; ++k) {
            acc[k] += simd_shuffle_xor(acc[k], ushort(o));
        }
    }
    if (li == 0u) {  // == qw4_dq_gu_pair_swiglu: h = rA(rA(silu(rA(g))) * rA(u))
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRO; ++j) {
            if (n0 + j < I) {
                hrow[n0 + j] = qw4_f2bf(qw4_rA(qw4_rA(qw4_silu(qw4_rA(acc[2u * j]))) * qw4_rA(acc[2u * j + 1u])));
            }
        }
    }
}

template <uint BITS, uint NRO>
static inline void qw4_dq_gu_p6r_impl(device const Qw4DqExpertRef* refs, device const float* xt, device const int* ids,
                                      device ushort* h, constant Qw4DqMoeParams& p, uint2 tg, uint sg, uint nsg,
                                      uint lane) {
    const uint pair = tg.y;
    if (pair >= min(p.n_pairs, QW4_DQ_MOE_MAX_PAIRS)) {
        return;
    }
    const int e = ids[pair];
    if (e < 0 || uint(e) >= p.n_experts) {
        return;
    }
    device const Qw4DqExpertRef& ref = refs[uint(e)];
    if (ref.bits_gu != BITS) {
        return;
    }
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint CPR = (D * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n0 = (tg.x * (nsg * SLOTS) + sg * SLOTS + slot) * NRO;
    if (n0 >= I) {
        return;  // LG-slot uniform (the xor tree never crosses slots)
    }
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    device const float* xr = xt + ulong(pair / p.top_k) * ulong(p.x_stride);
    device ushort* hrow = h + ulong(pair) * ulong(I);
    if (ref.group_gu == 128u && (D & 127u) == 0u) {
        if (bf) {
            qw4_dq_p6r_gu_body<BITS, 1u, NRO>(ref, xr, hrow, n0, I, D, li, LG, CPR, true);
        } else {
            qw4_dq_p6r_gu_body<BITS, 0u, NRO>(ref, xr, hrow, n0, I, D, li, LG, CPR, false);
        }
    } else {
        qw4_dq_p6r_gu_body<BITS, 2u, NRO>(ref, xr, hrow, n0, I, D, li, LG, CPR, bf);
    }
}

#define QW4_DQ_MOE_GU_P6R(SUF, BITS, NRO)                                                                           \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void qw4_dq_moe_gu_p6r_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                            \
                                        device const float* xt [[buffer(1)]],                                       \
                                        device const int* ids [[buffer(2)]],                                        \
                                        device ushort* h [[buffer(3)]],                                             \
                                        constant Qw4DqMoeParams& p [[buffer(4)]],                                   \
                                        uint2 tg [[threadgroup_position_in_grid]],                                  \
                                        uint sg [[simdgroup_index_in_threadgroup]],                                 \
                                        uint nsg [[simdgroups_per_threadgroup]],                                    \
                                        uint lane [[thread_index_in_simdgroup]]) {                                  \
        qw4_dq_gu_p6r_impl<BITS, NRO>(refs, xt, ids, h, p, tg, sg, nsg, lane);                                     \
    }

QW4_DQ_MOE_GU_P6R(i2, 2u, 2u)
QW4_DQ_MOE_GU_P6R(i2_n1, 2u, 1u)
#undef QW4_DQ_MOE_GU_P6R

// ---- dc_p6r ----------------------------------------------------------------------------------------------
// y of NRD consecutive output rows nb .. nb + NRD - 1 (I = 512, LG = 8 register path): CPL chunks c = li + 8 j per lane,
// acc = fma(dot_j, s_j, acc) for j ascending (== qw4_dq_row / qw4_dq_p6p_dn_dot), then the 8-lane xor tree.
template <uint BITS, uint NRD>
static inline void qw4_dq_p6r_dn_rows(device const Qw4DqExpertRef& ref, thread const uint* nn, device const float* x,
                                      uint li, thread float* y) {
    constexpr uint CPL = Qw4DqP6pCpl<BITS>::value;
    constexpr uint EPC = 128u / BITS;
    constexpr uint RB = 512u * BITS / 8u;
    const uint G = ref.group_dn;
    const bool g128 = G == 128u;
    const uint KG = g128 ? 4u : 512u / G;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    float acc[NRD];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NRD; ++j) {
        acc[j] = 0.0f;
    }
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < CPL; ++q) {
        const uint c = li + 8u * q;
        const uint sidx = g128 ? ((c * EPC) >> 7) : (c * EPC) / G;
        uint4 w[NRD];
        float sc[NRD];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRD; ++j) {
            w[j] = *reinterpret_cast<device const uint4*>(ref.down_q + ulong(nn[j]) * ulong(RB) + ulong(c) * 16ul);
            const ushort raw = ref.down_s[ulong(nn[j]) * ulong(KG) + sidx];
            sc[j] = bf ? qw4_dq_p6r_scale<1u>(raw, true) : qw4_dq_p6r_scale<0u>(raw, false);
        }
        float d[NRD];
        qw4_dq_dot<BITS, NRD>(w, reinterpret_cast<device const float4*>(x + c * EPC), d);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRD; ++j) {
            acc[j] = fma(d[j], sc[j], acc[j]);
        }
    }
    for (uint o = 1u; o < 8u; o <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRD; ++j) {
            acc[j] += simd_shuffle_xor(acc[j], ushort(o));
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NRD; ++j) {
        y[j] = acc[j];
    }
}

template <uint BITS, uint SH_BITS, uint NRD>
static inline void qw4_dq_dc_p6r_impl(device const Qw4DqExpertRef*         refs,
                                      device const float*                  ht,
                                      device const int*                    ids,
                                      device const ushort*                 wts,
                                      device const uchar*                  sh_buf_or_q,
                                      device const ushort*                 sh_s,
                                      device const float*                  sh_ht,
                                      device const ushort*                 sh_gate,
                                      device ushort*                       out,
                                      device ushort*                       hc_x,
                                      device const ushort*                 hc_inj,
                                      constant Qw4DqMoeDownCombineParams&  p,
                                      uint2                                tg,
                                      uint2                                ntg,
                                      uint                                 sg,
                                      uint                                 nsg,
                                      uint                                 lane) {
    const uint ny = max(ntg.y, 1u);
    const uint lin = tg.y * ntg.x + tg.x;
    const uint bx = lin / ny;
    const uint r = lin - bx * ny;
    if (r >= p.rows) {
        return;  // threadgroup-uniform
    }
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint K = min(p.top_k, QW4_DQ_DC_P6M_KMAX);

    // Lane-parallel stable rank sort of row r's valid (expert, slot) keys (== qw4_dq_dc_p6p_impl).
    const bool lv = lane < K;
    const int e_l = lv ? ids[ulong(r) * K + lane] : -1;
    const bool v_l = lv && e_l >= 0 && uint(e_l) < p.n_experts;
    const uint key = v_l ? ((uint(e_l) << 4) | lane) : 0xFFFFFFFFu;
    uint rank = 0u;
    for (uint j = 0u; j < K; ++j) {
        rank += simd_shuffle(key, ushort(j)) < key ? 1u : 0u;
    }
    uint sk = 0xFFFFFFFFu;
    uint nvalid = 0u;
    for (uint j = 0u; j < K; ++j) {
        const uint kj = simd_shuffle(key, ushort(j));
        const uint rj = simd_shuffle(rank, ushort(j));
        const bool vj = kj != 0xFFFFFFFFu;
        nvalid += vj ? 1u : 0u;
        sk = (vj && rj == lane) ? kj : sk;
    }

    const uint CPR = (I * BITS / 8u) / 16u;
    const uint LG = qw4_dq_lg(CPR);
    const uint SLOTS = 32u / LG;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint nb = (bx * (nsg * SLOTS) + sg * SLOTS + slot) * NRD;
    bool okr[NRD];
    uint nn[NRD];
    float comb[NRD];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NRD; ++j) {
        okr[j] = nb + j < D;
        nn[j] = okr[j] ? nb + j : 0u;  // all lanes stay in the (uniform) walk; only stores are predicated
        comb[j] = 0.0f;
    }

    const bool hf_bw = (p.flags & QW4_DQ_DC_HF_BITWISE) != 0u;
    for (uint i = 0u; i < nvalid; ++i) {  // threadgroup-uniform
        const uint kv = simd_shuffle(sk, ushort(i));
        device const Qw4DqExpertRef& ref = refs[kv >> 4];
        const uint pair = r * K + (kv & 15u);
        device const float* x = ht + ulong(pair) * ulong(I);
        float y[NRD];
        if (I == 512u && LG == 8u) {
            qw4_dq_p6r_dn_rows<BITS, NRD>(ref, nn, x, li, y);
        } else {  // generic I: == qw4_dq_row_n<BITS, NRD> (row-for-row == qw4_dq_row)
            const uint G = ref.group_dn;
            const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
            qw4_dq_row_n<BITS, NRD>(ref.down_q, ref.down_s, nb, D, I * BITS / 8u, I / G, x, li, LG, CPR, G, bf, y);
        }
        const float wk = qw4_bf2f(wts[pair]);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRD; ++j) {
            const float ye = qw4_rA(qw4_rA(y[j]) * wk);
            comb[j] = hf_bw ? qw4_rA(comb[j] + ye) : (comb[j] + ye);
        }
    }

    float shv[NRD];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NRD; ++j) {
        shv[j] = 0.0f;
    }
    if ((p.flags & QW4_DQ_DC_HAS_SHARED_DQ) != 0u) {
        const uint sh_I = p.sh_d_ff;
        const uint sh_G = p.sh_group;
        const uint sh_KG = sh_I / sh_G;
        const uint sh_RB = sh_I * SH_BITS / 8u;
        const uint sh_CPR = sh_RB / 16u;
        const bool sh_bf = (p.flags & QW4_DQ_DC_SH_BF16) != 0u;
        const ulong xoff[1] = {ulong(r) * ulong(sh_I)};
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRD; ++j) {
            float sy[1];
            qw4_dq_p6m_rows<SH_BITS, 1u>(sh_buf_or_q + ulong(nn[j]) * ulong(sh_RB), sh_s + ulong(nn[j]) * ulong(sh_KG),
                                         sh_ht, xoff, li, LG, sh_CPR, sh_G, sh_bf, sy);
            shv[j] = qw4_dq_p6m_shv(sh_gate, p, r, sy[0]);
        }
    } else if ((p.flags & QW4_DQ_DC_HAS_SHARED_BUF) != 0u) {
        const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(sh_gate[ulong(r) * p.gate_stride])));
        device const ushort* sb = reinterpret_cast<device const ushort*>(sh_buf_or_q);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRD; ++j) {
            shv[j] = qw4_rA(sig * qw4_bf2f(sb[ulong(r) * p.shared_stride + nn[j]]));
        }
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NRD; ++j) {
            if (okr[j]) {
                qw4_dq_p6m_dc_store(out, hc_x, hc_inj, p, r, nn[j], comb[j], shv[j]);
            }
        }
    }
}

#define QW4_DQ_DC_P6R_KERNEL(SUF, BITS, SH_BITS, NRD)                                                               \
    [[max_total_threads_per_threadgroup(64)]]                                                                       \
    kernel void qw4_dq_moe_dc_p6r_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                            \
                                        device const float* ht [[buffer(1)]],                                       \
                                        device const int* ids [[buffer(2)]],                                        \
                                        device const ushort* wts [[buffer(3)]],                                     \
                                        device const uchar* sh_buf_or_q [[buffer(4)]],                              \
                                        device const ushort* sh_s [[buffer(5)]],                                    \
                                        device const float* sh_ht [[buffer(6)]],                                    \
                                        device const ushort* sh_gate [[buffer(7)]],                                 \
                                        device ushort* out [[buffer(8)]],                                           \
                                        device ushort* hc_x [[buffer(9)]],                                          \
                                        device const ushort* hc_inj [[buffer(10)]],                                 \
                                        constant Qw4DqMoeDownCombineParams& p [[buffer(11)]],                       \
                                        uint2 tg [[threadgroup_position_in_grid]],                                  \
                                        uint2 ntg [[threadgroups_per_grid]],                                        \
                                        uint sg [[simdgroup_index_in_threadgroup]],                                 \
                                        uint nsg [[simdgroups_per_threadgroup]],                                    \
                                        uint lane [[thread_index_in_simdgroup]]) {                                  \
        qw4_dq_dc_p6r_impl<BITS, SH_BITS, NRD>(refs, ht, ids, wts, sh_buf_or_q, sh_s, sh_ht, sh_gate, out, hc_x,     \
                                               hc_inj, p, tg, ntg, sg, nsg, lane);                                  \
    }

QW4_DQ_DC_P6R_KERNEL(i2, 2u, 2u, 1u)
QW4_DQ_DC_P6R_KERNEL(i2_sh4, 2u, 4u, 1u)
QW4_DQ_DC_P6R_KERNEL(i2_sh8, 2u, 8u, 1u)
QW4_DQ_DC_P6R_KERNEL(i2_n2, 2u, 2u, 2u)
QW4_DQ_DC_P6R_KERNEL(i2_sh4_n2, 2u, 4u, 2u)
QW4_DQ_DC_P6R_KERNEL(i2_sh8_n2, 2u, 8u, 2u)
#undef QW4_DQ_DC_P6R_KERNEL

// =========================================================================================================
// Phase U (P6U) strict verify MoE stream ABBA (test_qwen4_kernels p6u_moe_str_bench, fleetq #19603, M5 Max,
// E = 256 top-8 D = 2048 I = Is = 512, cold expert rings, paired ABBA vs production p6p 64 t):
//   * Measured losers (removed / not wired — do not retry):
//     - qw4_dq_moe_gu_p6p_i4 at 128t (R >= 4): +2.5%..+3.1% micro (#19603), but live 35B A-B-B-A (#19639) regressed
//       -0.97% (145.05 -> 143.65 tok/s on DynamoQ + nd16-v2); kept on 64t (2 simdgroups).
//     - multi-row gu_p6u_i4_{nr2,nr4} (0.731x / 0.518x geomean), expert-pipelined dc_p6u_{i8,i4,i4_sh8}
//       (0.898x / 0.906x / 0.869x) and dc_p6u_*_nr2 (0.678x / 0.641x / 0.608x).
// =========================================================================================================

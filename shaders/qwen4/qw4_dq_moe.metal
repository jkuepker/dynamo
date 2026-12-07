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

// Single-pass paired dot sharing ONE xr load across two weight rows (gate/up at the same output row, or
// two consecutive output rows of down/sh_down). Exact same per-row fma chain + xor tree => 0-bit identical.
template <uint BITS>
static inline void qw4_dq_row_nr2(device const uchar* wrow0, device const ushort* srow0, bool ok0,
                                  device const uchar* wrow1, device const ushort* srow1, bool ok1,
                                  device const float* xr, uint li, uint LG, uint CPR, uint G, bool bf,
                                  thread float* out0, thread float* out1) {
    constexpr uint EPC = 128u / BITS;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint c = li; c < CPR; c += LG) {
        const uint k0 = c * EPC;
        const uint sidx = k0 / G;
        const uint4 w0 = ok0 ? *reinterpret_cast<device const uint4*>(wrow0 + ulong(c) * 16ul) : uint4(0u);
        const uint4 w1 = ok1 ? *reinterpret_cast<device const uint4*>(wrow1 + ulong(c) * 16ul) : uint4(0u);
        const float sc0 = ok0 ? dq_scale(srow0[sidx], bf) : 0.0f;
        const float sc1 = ok1 ? dq_scale(srow1[sidx], bf) : 0.0f;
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
//     (0-bit rows-exact across all R=1..16+; ~1 ULP FP32 reassociation vs split-K dq_linear at 35B dims).
// ---------------------------------------------------------------------------------------------------------

// Shared paired gate+up row dot + SwiGLU BF16 store (Q = 1, 0 TG mem, 0 barriers).
template <uint BITS>
static inline void qw4_dq_gu_pair_swiglu(device const uchar* wqg, device const ushort* wsg,
                                         device const uchar* wqu, device const ushort* wsu,
                                         device const float* xr, device ushort* hout,
                                         uint D, uint I, uint G, bool bf, uint out_row,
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
    qw4_dq_row_nr2<BITS>(wqg + n * ulong(RB), wsg + n * ulong(KG), ok,
                         wqu + n * ulong(RB), wsu + n * ulong(KG), ok,
                         xr, li, LG, CPR, G, bf, &gv, &uv);
    if (ok && li == 0u) {
        hout[ulong(out_row) * ulong(I) + n] = qw4_f2bf(qw4_rA(qw4_rA(qw4_silu(qw4_rA(gv))) * qw4_rA(uv)));
    }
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
// ~1 ULP FP32 reduction-order difference vs split-K dq_linear).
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
        qw4_dq_gu_pair_swiglu<BITS>(wg, sgs, wu, sus, xt + ulong(r) * ulong(p.x_stride), h, p.d_model, p.d_ff,      \
                                    p.n_experts, (p.flags & 1u) != 0u, r, tg, sg, nsg, lane);                       \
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

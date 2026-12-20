// shaders/common/dyn_fitq_moe_p6v.metal — STRICT (-fno-fast-math by file name: no nax/prefill/screen) rows-exact
// FITQ routed-expert MoE decode / verify (Phase V, lane p6v-fitq-moe-dec). Host: src/kernels/fitq_moe_p6v.{hpp,mm}.
//
// Replaces FitqKernels::moe_decode_fast (plan + 8 indirect gate_up_sk + gate_up_combine + rot_down + 8 indirect
// down_prerot) + the combine with THREE direct dispatches: zero decode_plan, zero indirect dispatch, zero per-code
// dispatch loop (a mixed-code layer is one launch: `switch (ref.ct)` is threadgroup-uniform), zero part_gu and h_rot
// DRAM round trips. P = R * top_k pairs.
//
//   dyn_fitq_moe_gu_p6v_*: grid (2I / 128, P) x (256 * KS). Threadgroup = one 128-row block nb of the fused [2I, D]
//       gate_up matrix (nb < I / 128: gate rows, else up rows) of pair `pair`; simdgroup s -> 16-row tile s % 8, K slice
//       s / 8 of KS. Partials reduced in fixed order 0.0f + p_0 + .. + p_{KS-1}, * unit * s_row, σ_out ⊙ Ĥ_128, rA:
//       gu[pair, nb * 128 + n] = BF16 g | u. (More, smaller threadgroups than a gate+up block: 64 at R = 1.)
//   dyn_fitq_moe_dn_p6v_*: grid (D / 128, P) x 256. Prologue h = rA(rA(act(g)) * u) (== dyn_fitq_glu, the legacy h
//       bits), h' = Ĥ_256(σ_down,e ⊙ h) into threadgroup memory (== dyn_fitq_moe_rot_down); simdgroup s -> 16 output
//       rows over the full K = I; y[pair, n] = rA(rA(σ_out ⊙ Ĥ_128(acc * unit * s_row)) * w[pair]).
//   dyn_fitq_moe_cb_p6v  : grid (D / 256, R) x 256. Combine: ascending expert id (== qw4_moe_combine; invalid ids sort
//       first and add +0.0f) or slot order (== dyn_fitq_moe_combine; invalid skipped), FP32 sum; optional shared expert
//       + rA(rA(sigmoid(gate)) * shared); out = bf16(.); optional HcWrite X = bf16(X + rA(out * inj)) per stream.
//
// Per-lane dot chain: tiles ascending, j = 0..7 ascending, acc = fma(float(q_j) - c, x[k + j], acc), then
// acc + simd_shuffle_xor(acc, 16) — the exact chain of dyn_fitq_moe_gate_up_sk / dyn_fitq_moe_down_prerot.
// => gu_k4 + dn + cb == moe_decode_fast(split_k = 4) + dyn_fitq_moe_combine / qw4_moe_combine, 0-bit (production), and
//    gu_k1 + dn + cb == the per-code strict dyn_fitq_moe_gate_up / down / combine, 0-bit. Every tree depends only on
// (shape, variant) — never on R or other rows => row r of an R-row dispatch == the 1-row dispatch (P2a).
// Raw tile words of PF consecutive k-tiles are loaded back to back before any decode (PF loads in flight); the decode
// uses 3 coarse-word shuffles (not 4) and a branchless f = 3 fine gather — same words, same integer ops, same bits.
//
// Expert-grouped verify (R >= 2, FitqMoeP6v::run): dyn_fitq_moe_group_p6v (1 threadgroup) buckets the P pairs by
// expert per stage into chunks of 2..4 pairs + single-pair lists and writes the indirect args (no CPU sync);
// dyn_fitq_moe_{gu_grp_p6v_k4,gu_grp_p6v_k1,dn_grp_p6v} decode each 16x16 tile of chunk.expert ONCE and run the
// per-pair chains above for every row of the chunk (dyn_p6v_dotm: same fma order per row), and
// dyn_fitq_moe_{gu_one_p6v_k4,gu_one_p6v_k1,dn_one_p6v} run the ungrouped bodies on the single pairs => gu, y and the
// combine are 0-bit identical to the ungrouped chain (and rows-exact).

#include "dyn_fitq.h"

#define DYN_P6V_FLAG_EXPERT_ORDER 1u  // combine in ascending expert id (qw4_moe_combine), else slot order
#define DYN_P6V_FLAG_SHARED       2u  // + rA(rA(sigmoid(gate)) * shared)
#define DYN_P6V_FLAG_HC           4u  // HcWrite of out into hc_x

#define DYN_P6V_MAX_K 8u
#define DYN_P6V_MAX_I 512u

// Host twin: dynamo::FitqMoeP6vParams (src/kernels/fitq_moe_p6v.hpp), 64 bytes.
struct DynFitqMoeP6vParams {
    uint R;
    uint top_k;          // <= 8
    uint I;              // d_ff (<= 512, % 256 == 0)
    uint D;              // d_model
    uint x_stride;       // gu: x' FP32 row stride
    uint act;            // 0 GELU-tanh, 1 SiLU
    uint flags;          // DYN_P6V_FLAG_*
    uint out_stride;     // cb: out BF16 row stride
    uint shared_stride;  // cb: shared expert output BF16 row stride
    uint gate_stride;    // cb: shared gate logit BF16 row stride
    uint hc_count;       // cb: hyper-connection streams
    uint hc_row_stride;  // cb: hc_x BF16 row stride (>= hc_count * D)
    uint inj_stride;     // cb: hc_inj BF16 row stride
    uint gx_gu;          // group: indirect grid x of gu_grp (2I / 128)
    uint gx_dn;          // group: indirect grid x of dn_grp (D / 128)
    uint n_experts;      // group: ids outside [0, n_experts) are skipped (like -1)
};

// Expert-grouped verify (R >= 2): dyn_fitq_moe_group_p6v writes the group workspace (host twin
// fitq_moe_p6v_group_ws_bytes, 4160 B), separately for the gate_up (gu) and down (dn) stage:
//   indirect args (uint3, bytes): gu_grp @ 0, dn_grp @ 12, gu_one @ 24, dn_one @ 36
//   multi-pair chunks (2..4 pairs routed to one expert; <= P / 2 of them): gu @ 64, dn @ 1600
//   single-pair lists (experts with one pair, the 1-pair tail of 4k+1 experts, and every pair of an expert whose
//   matrix for that stage is plain8): gu @ 3136, dn @ 3648
// Singles run the lean ungrouped kernel body (no 4-row registers / threadgroup memory => no occupancy loss when
// U ~ P). plain8 is DRAM / L2-bound (a duplicate expert's lines already hit in cache) and gains nothing from sharing a
// decode, while a 4-row plain8 threadgroup is a long serial tail => plain8 matrices always take the single path.
#define DYN_P6V_GRP_M         4u    // pairs per chunk
#define DYN_P6V_GRP_MAX_P     128u  // R * top_k
#define DYN_P6V_GRP_CHUNK_GU  64u
#define DYN_P6V_GRP_CHUNK_DN  (DYN_P6V_GRP_CHUNK_GU + 24u * (DYN_P6V_GRP_MAX_P / 2u))  // 1600
#define DYN_P6V_GRP_ONE_GU    (DYN_P6V_GRP_CHUNK_DN + 24u * (DYN_P6V_GRP_MAX_P / 2u))  // 3136
#define DYN_P6V_GRP_ONE_DN    (DYN_P6V_GRP_ONE_GU + 4u * DYN_P6V_GRP_MAX_P)            // 3648
#define DYN_P6V_CT_PLAIN8     7u
struct DynFitqMoeP6vChunk {
    uint expert;
    uint count;  // 1..4
    uint pairs[DYN_P6V_GRP_M];
};

static inline device const DynFitqMoeP6vChunk* dyn_p6v_chunks(device const uint* ws, uint off) {
    return reinterpret_cast<device const DynFitqMoeP6vChunk*>(ws + off / 4u);
}

// qw4_sigmoid twin (IEEE precise; family-agnostic copy, AGENTS.md §2.3).
static inline float dyn_p6v_sigmoid(float x) { return precise::divide(1.0f, 1.0f + precise::exp(-x)); }

// ---------------------------------------------------------------------------------------------------------
// Split tile fetch: raw words first, decode from registers later.
// dyn_p6v_decode(dyn_p6v_raw(...)) == fitq_fetch_tile_sg<CT>(...) bit for bit (same words, same integer decode).
// ---------------------------------------------------------------------------------------------------------
template <int CT>
static inline uint2 dyn_p6v_raw(device const uint* streams, uint K, uint nt, uint kt, uint lane) {
    typedef FitqTraits<CT> Tr;
    if constexpr (Tr::PLAIN) {
        return fitq_plain8_tile_sg(reinterpret_cast<device const uchar*>(streams), K, nt * 16u, kt * 16u, lane);
    } else {
        device const uint* tile = streams + (ulong(nt) * ulong(K / 16u) + ulong(kt)) * ulong(Tr::W);
        const uint wc = lane < Tr::WC ? tile[lane] : 0u;
        uint wf = 0u;
        if constexpr (Tr::SPLIT) {
            wf = lane < Tr::WF ? tile[Tr::WC + lane] : 0u;
        }
        return uint2(wc, wf);
    }
}

// fitq_decode_tile_sg<CT> on pre-loaded words (raw.x = this lane's coarse word, raw.y = fine word), with 3 coarse
// shuffles (step t0 + 1 starts KS < 32 bits after step t0, so its first word is word j00 or word j10) and a branchless
// f = 3 fine-bit gather. Same words, same integer ops => identical values.
template <int CT>
static inline uint2 dyn_p6v_decode(uint2 raw, thread const FitqLaneMap& m, uint lane) {
    typedef FitqTraits<CT> Tr;
    if constexpr (Tr::PLAIN) {
        return raw;
    } else {
        const uint wc = raw.x;
        const uint wa = simd_shuffle(wc, ushort(m.j00));
        const uint wb = simd_shuffle(wc, ushort(m.j10));
        const uint wd = simd_shuffle(wc, ushort(m.j11));
        const bool same = m.j01 == m.j00;
        uint x0 = fitq_window(wa, wb, m.off0);
        uint x1 = fitq_window(same ? wa : wb, same ? wb : wd, m.off1);
        if constexpr (Tr::L == 24u) {
            x0 >>= 8;
            x1 >>= 8;
        }
        const uint ph0 = 2u * m.kh, ph1 = ph0 + 1u;
        if constexpr (!Tr::SPLIT) {
            return uint2(fitq_syav(x0, ph0), fitq_syav(x1, ph1));
        } else {
            const uint wf = raw.y;
            const uint cv0 = Tr::Q2 ? fitq_coarse_q2(x0, ph0) : fitq_coarse_q3(x0, ph0);
            const uint cv1 = Tr::Q2 ? fitq_coarse_q2(x1, ph1) : fitq_coarse_q3(x1, ph1);
            uint fv0, fv1;
            if constexpr (Tr::F == 2u) {
                const uint u = simd_shuffle(wf, ushort(m.n));
                const uint sh = 4u * m.kh;
                fv0 = (u >> sh) & 0x03030303u;
                fv1 = (u >> (sh + 2u)) & 0x03030303u;
            } else if constexpr (Tr::F == 3u) {
                const uint g = m.n >> 1;
                const uint sel = ((m.n & 1u) << 1) | m.kh;
                const uint u0 = simd_shuffle(wf, ushort(3u * g + (sel == 3u ? 0u : sel)));
                const uint u1 = simd_shuffle(wf, ushort(3u * g + 1u));
                const uint u2 = simd_shuffle(wf, ushort(3u * g + 2u));
                const uint a0 = u0 & 0x07070707u;
                const uint a1 = (u0 >> 3) & 0x07070707u;
                const uint b0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                const uint b1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                fv0 = sel == 3u ? b0 : a0;
                fv1 = sel == 3u ? b1 : a1;
            } else {
                const uint u = simd_shuffle(wf, ushort(2u * m.n + m.kh));
                fv0 = u & 0x0F0F0F0Fu;
                fv1 = (u >> 4) & 0x0F0F0F0Fu;
            }
            return uint2(Tr::SC * cv0 + Tr::DELTA * fv0, Tr::SC * cv1 + Tr::DELTA * fv1);
        }
    }
}

// q - c of the 4 bytes of w (byte order): float(q) - c, exact (|q - c| < 256 with 8 fractional bits).
static inline float4 dyn_p6v_qmc4(uint w, float c) {
    return float4(float(w & 0xFFu) - c, float((w >> 8) & 0xFFu) - c, float((w >> 16) & 0xFFu) - c,
                  float(w >> 24) - c);
}

static inline float4 dyn_p6v_ld4(device const float* p) { return *reinterpret_cast<device const float4*>(p); }
static inline float4 dyn_p6v_ld4(threadgroup const float* p) { return *reinterpret_cast<threadgroup const float4*>(p); }

// ---------------------------------------------------------------------------------------------------------
// One 16-row tile nt over k-tiles [kt0, kt1) ((kt1 - kt0) % PF == 0) against an FP32 row x (device or threadgroup).
// PF only changes how many raw tile loads are in flight — never the arithmetic.
// ---------------------------------------------------------------------------------------------------------
template <int CT, uint PF, typename XP>
static inline float dyn_p6v_dot(device const uint* streams, uint K, uint nt, uint kt0, uint kt1, XP x, uint lane) {
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint kh8 = 8u * (lane >> 4);
    const float c = fitq_centre<CT>();
    float acc = 0.0f;
    for (uint kt = kt0; kt < kt1; kt += PF) {
        uint2 rw[PF];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < PF; ++q) {
            rw[q] = dyn_p6v_raw<CT>(streams, K, nt, kt + q, lane);
        }
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < PF; ++q) {
            const uint2 v = dyn_p6v_decode<CT>(rw[q], m, lane);
            const uint k = (kt + q) * 16u + kh8;
            const float4 x0 = dyn_p6v_ld4(x + k);
            const float4 x1 = dyn_p6v_ld4(x + k + 4u);
            const float4 w0 = dyn_p6v_qmc4(v.x, c);
            const float4 w1 = dyn_p6v_qmc4(v.y, c);
            acc = fma(w0.x, x0.x, acc);
            acc = fma(w0.y, x0.y, acc);
            acc = fma(w0.z, x0.z, acc);
            acc = fma(w0.w, x0.w, acc);
            acc = fma(w1.x, x1.x, acc);
            acc = fma(w1.y, x1.y, acc);
            acc = fma(w1.z, x1.z, acc);
            acc = fma(w1.w, x1.w, acc);
        }
    }
    return acc + simd_shuffle_xor(acc, ushort(16));
}

// Grouped twin of dyn_p6v_dot: ONE tile decode feeds M rows x + xo[m] (m < M). Per row m the op sequence is exactly
// dyn_p6v_dot's (acc_m = fma(w, x_m, acc_m) in the same order, then acc_m + shuffle_xor 16) => out[m] is bit-identical
// to dyn_p6v_dot on row m alone.
template <int CT, uint PF, uint M, typename XP>
static inline void dyn_p6v_dotm(device const uint* streams, uint K, uint nt, uint kt0, uint kt1, XP x,
                                thread const uint* xo, uint lane, thread float* out) {
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint kh8 = 8u * (lane >> 4);
    const float c = fitq_centre<CT>();
    float acc[M];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < M; ++r) {
        acc[r] = 0.0f;
    }
    for (uint kt = kt0; kt < kt1; kt += PF) {
        uint2 rw[PF];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < PF; ++q) {
            rw[q] = dyn_p6v_raw<CT>(streams, K, nt, kt + q, lane);
        }
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < PF; ++q) {
            const uint2 v = dyn_p6v_decode<CT>(rw[q], m, lane);
            const uint k = (kt + q) * 16u + kh8;
            const float4 w0 = dyn_p6v_qmc4(v.x, c);
            const float4 w1 = dyn_p6v_qmc4(v.y, c);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < M; ++r) {
                const float4 x0 = dyn_p6v_ld4(x + xo[r] + k);
                const float4 x1 = dyn_p6v_ld4(x + xo[r] + k + 4u);
                float a = acc[r];
                a = fma(w0.x, x0.x, a);
                a = fma(w0.y, x0.y, a);
                a = fma(w0.z, x0.z, a);
                a = fma(w0.w, x0.w, a);
                a = fma(w1.x, x1.x, a);
                a = fma(w1.y, x1.y, a);
                a = fma(w1.z, x1.z, a);
                a = fma(w1.w, x1.w, a);
                acc[r] = a;
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < M; ++r) {
        out[r] = acc[r] + simd_shuffle_xor(acc[r], ushort(16));
    }
}

template <int CT, uint PF, typename XP>
static inline void dyn_p6v_dotm_n(uint cnt, device const uint* streams, uint K, uint nt, uint kt0, uint kt1, XP x,
                                  thread const uint* xo, uint lane, thread float* out) {
    switch (cnt) {
        case 1u: dyn_p6v_dotm<CT, PF, 1u>(streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 2u: dyn_p6v_dotm<CT, PF, 2u>(streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 3u: dyn_p6v_dotm<CT, PF, 3u>(streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        default: dyn_p6v_dotm<CT, PF, 4u>(streams, K, nt, kt0, kt1, x, xo, lane, out); break;
    }
}

// cnt (1..4) rows; ct and cnt are threadgroup-uniform.
template <uint PF, uint PFP, typename XP>
static inline void dyn_p6v_dotm_ct(uint ct, uint cnt, device const uint* streams, uint K, uint nt, uint kt0, uint kt1,
                                   XP x, thread const uint* xo, uint lane, thread float* out) {
    switch (ct) {
        case 0u: dyn_p6v_dotm_n<0, PF>(cnt, streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 1u: dyn_p6v_dotm_n<1, PF>(cnt, streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 2u: dyn_p6v_dotm_n<2, PF>(cnt, streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 3u: dyn_p6v_dotm_n<3, PF>(cnt, streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 4u: dyn_p6v_dotm_n<4, PF>(cnt, streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 5u: dyn_p6v_dotm_n<5, PF>(cnt, streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 6u: dyn_p6v_dotm_n<6, PF>(cnt, streams, K, nt, kt0, kt1, x, xo, lane, out); break;
        case 7u:  // plain8 matrices are routed to the single path by the group pass; kept correct (row by row at
                  // depth PFP, no 4-row plain8 register footprint) for direct callers.
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < DYN_P6V_GRP_M; ++r) {
                if (r < cnt) {
                    dyn_p6v_dotm<7, PFP, 1u>(streams, K, nt, kt0, kt1, x, &xo[r], lane, &out[r]);
                }
            }
            break;
        default: break;
    }
}

// PF: tile loads in flight for the packed codes; PFP: for plain8 (memory-bound, wants deeper prefetch).
template <uint PF, uint PFP, typename XP>
static inline float dyn_p6v_dot_ct(uint ct, device const uint* streams, uint K, uint nt, uint kt0, uint kt1, XP x,
                                   uint lane) {
    switch (ct) {
        case 0u: return dyn_p6v_dot<0, PF>(streams, K, nt, kt0, kt1, x, lane);
        case 1u: return dyn_p6v_dot<1, PF>(streams, K, nt, kt0, kt1, x, lane);
        case 2u: return dyn_p6v_dot<2, PF>(streams, K, nt, kt0, kt1, x, lane);
        case 3u: return dyn_p6v_dot<3, PF>(streams, K, nt, kt0, kt1, x, lane);
        case 4u: return dyn_p6v_dot<4, PF>(streams, K, nt, kt0, kt1, x, lane);
        case 5u: return dyn_p6v_dot<5, PF>(streams, K, nt, kt0, kt1, x, lane);
        case 6u: return dyn_p6v_dot<6, PF>(streams, K, nt, kt0, kt1, x, lane);
        case 7u: return dyn_p6v_dot<7, PFP>(streams, K, nt, kt0, kt1, x, lane);
        default: return 0.0f;
    }
}

// =========================================================================================================
// gate_up: grid (2I / 128, P) x (256 * KS). Buffers: 0 refs | 1 x' FP32 [R, x_stride] | 2 ids [P] |
// 3 gu BF16 [P, 2I] | 4 params. TG memory: part [KS][128] + b [128].
// =========================================================================================================
template <uint KS, uint PF, uint PFP>
static inline void dyn_p6v_gu_impl(device const DynFitqExpertRef* refs, device const float* xr, device const int* ids,
                                   device ushort* gu, constant DynFitqMoeP6vParams& p, uint pair, uint2 tg, uint sg,
                                   uint lane, uint tid, threadgroup float* part, threadgroup float* b) {
    const int e = ids[pair];
    if (e < 0) {
        return;  // threadgroup-uniform, before any barrier
    }
    const DynFitqExpertRef ref = refs[e];
    const uint r = pair / p.top_k;
    const uint K = p.D;
    const uint n0 = tg.x * 128u;  // row offset in the fused [2I, D] matrix
    device const float* x = xr + ulong(r) * ulong(p.x_stride);
    const uint rt = sg & 7u;
    const uint ks = sg >> 3;
    const uint KT = K / 16u;
    const uint kt0 = ks * (KT / KS);
    const float a = dyn_p6v_dot_ct<PF, PFP>(ref.ct, ref.streams, K, n0 / 16u + rt, kt0, kt0 + KT / KS, x, lane);
    if (lane < 16u) {
        part[ks * 128u + rt * 16u + lane] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        float v = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < KS; ++s) {
            v += part[s * 128u + tid];
        }
        b[tid] = (v * ref.unit) * fitq_f16(ref.s_row[n0 + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = b[4u * lane + i];
        }
        dyn_wht_sg<128u, true>(v, lane);
        const uint sb = dyn_wht_lane_sign_bits<128u>(ref.out_signs, n0, lane);
        device ushort* o = gu + ulong(pair) * ulong(2u * p.I) + n0 + 4u * lane;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            o[i] = dyn_f2bf(dyn_sign_apply(v[i], (sb >> i) & 1u));  // f2bf(v) == bits of rA(v)
        }
    }
}

// =========================================================================================================
// down: grid (D / 128, P) x 256. Buffers: 0 refs | 1 gu BF16 [P, 2I] | 2 ids [P] | 3 w BF16 [P] | 4 y BF16 [P, D] |
// 5 params. TG memory: hs [I] + buf [128].
// =========================================================================================================
template <uint PF, uint PFP>
static inline void dyn_p6v_dn_impl(device const DynFitqExpertRef* refs, device const ushort* gu, device const int* ids,
                                   device const ushort* w, device ushort* y, constant DynFitqMoeP6vParams& p, uint pair,
                                   uint2 tg, uint sg, uint lane, threadgroup float* hs, threadgroup float* buf) {
    const int e = ids[pair];
    if (e < 0) {
        return;
    }
    const DynFitqExpertRef ref = refs[e];
    const uint I = p.I;
    const uint n0 = tg.x * 128u;
    device const ushort* gr = gu + ulong(pair) * ulong(2u * I);
    for (uint base = sg * 256u; base < I; base += 8u * 256u) {
        const uint sb = dyn_wht_lane_sign_bits<256u>(ref.sign_in, base, lane);
        float v[8];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            const uint k = base + 8u * lane + i;
            const float hv = dyn_bf2f(dyn_f2bf(dyn_fitq_glu(dyn_bf2f(gr[k]), dyn_bf2f(gr[I + k]), p.act)));
            v[i] = dyn_sign_apply(hv, (sb >> i) & 1u);
        }
        dyn_wht_sg<256u, true>(v, lane);
        threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(hs + base + 8u * lane);
        dst[0] = float4(v[0], v[1], v[2], v[3]);
        dst[1] = float4(v[4], v[5], v[6], v[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float a = dyn_p6v_dot_ct<PF, PFP>(ref.ct, ref.streams, I, n0 / 16u + sg, 0u, I / 16u,
                                            static_cast<threadgroup const float*>(hs), lane);
    if (lane < 16u) {
        const uint nl = sg * 16u + lane;
        buf[nl] = (a * ref.unit) * fitq_f16(ref.s_row[n0 + nl]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = buf[4u * lane + i];
        }
        dyn_wht_sg<128u, true>(v, lane);
        const uint sb = dyn_wht_lane_sign_bits<128u>(ref.out_signs, n0, lane);
        const float wt = dyn_bf2f(w[pair]);
        device ushort* o = y + ulong(pair) * ulong(p.D) + n0 + 4u * lane;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            o[i] = dyn_f2bf(dyn_rA(dyn_sign_apply(v[i], (sb >> i) & 1u)) * wt);
        }
    }
}

// =========================================================================================================
// Expert grouping: grid 1 x 256. Buffers: 0 ids [P] | 1 ws (group workspace) | 2 gate_up refs | 3 down refs |
// 4 params. P = R * top_k <= 128.
// Pair a with a valid id e: rank = #{a' < a : ids[a'] == e}, tot = #{a' : ids[a'] == e}, lead = first a' with e.
// Per stage, expert e's pairs (ascending a) form tot / 4 full chunks + a tail of tot % 4: a tail of 2..3 is one more
// chunk, a tail of 1 is a single; a plain8 matrix makes all tot pairs singles. Chunks and singles of all experts are
// laid out in first-appearance order (prefix sum over leaders of 4 packed 8-bit counts, each total <= 128).
// Deterministic, no atomics. Invalid ids (< 0 or >= n_experts) are skipped: the ungrouped kernels never write their
// gu / y rows either, and cb never reads them.
// =========================================================================================================
static inline void dyn_p6v_grp_place(device uint* ws, uint chunk_off, uint one_off, uint base_m, uint base_s, uint nm,
                                     uint rank, uint tot, uint e, uint pair) {
    const uint q = rank / DYN_P6V_GRP_M;
    if (q < nm) {
        device DynFitqMoeP6vChunk* ch = reinterpret_cast<device DynFitqMoeP6vChunk*>(ws + chunk_off / 4u) + base_m + q;
        const uint slot = rank % DYN_P6V_GRP_M;
        ch->pairs[slot] = pair;
        if (slot == 0u) {
            ch->expert = e;
            ch->count = min(DYN_P6V_GRP_M, tot - rank);
        }
    } else {
        ws[one_off / 4u + base_s + (rank - DYN_P6V_GRP_M * nm)] = pair;
    }
}

kernel void dyn_fitq_moe_group_p6v(device const int* ids [[buffer(0)]], device uint* ws [[buffer(1)]],
                                   device const DynFitqExpertRef* refs_gu [[buffer(2)]],
                                   device const DynFitqExpertRef* refs_dn [[buffer(3)]],
                                   constant DynFitqMoeP6vParams& p [[buffer(4)]],
                                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int4 sid4[DYN_P6V_GRP_MAX_P / 4u];
    threadgroup uint excl[DYN_P6V_GRP_MAX_P];
    threadgroup uint sgt[8];
    threadgroup int* sid = reinterpret_cast<threadgroup int*>(sid4);
    const uint P = min(p.R * p.top_k, DYN_P6V_GRP_MAX_P);
    int e = -1;
    if (tid < P) {
        e = ids[tid];
        e = (e >= 0 && uint(e) < p.n_experts) ? e : -1;
    }
    if (tid < DYN_P6V_GRP_MAX_P) {
        sid[tid] = e;  // slots >= P hold -1 and never match a valid id
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0u, tot = 0u, lead = tid;
    bool p8g = false, p8d = false;
    if (e >= 0) {
        p8g = refs_gu[e].ct == DYN_P6V_CT_PLAIN8;
        p8d = refs_dn[e].ct == DYN_P6V_CT_PLAIN8;
        for (uint q = 0u; q < (P + 3u) / 4u; ++q) {
            const bool4 eq = sid4[q] == int4(e);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 4u; ++i) {
                const uint b = 4u * q + i;
                if (eq[i]) {
                    lead = min(lead, b);
                    rank += b < tid ? 1u : 0u;
                    ++tot;
                }
            }
        }
    }
    const uint tail = tot % DYN_P6V_GRP_M;
    const uint nm = tot / DYN_P6V_GRP_M + (tail >= 2u ? 1u : 0u);
    const uint ns = tail == 1u ? 1u : 0u;
    const uint nm_g = p8g ? 0u : nm, ns_g = p8g ? tot : ns;
    const uint nm_d = p8d ? 0u : nm, ns_d = p8d ? tot : ns;
    // 4 packed 8-bit counts per leader: [gu chunks | gu singles | dn chunks | dn singles]; every total <= 128.
    const uint c4 = (e >= 0 && rank == 0u) ? (nm_g | (ns_g << 8) | (nm_d << 16) | (ns_d << 24)) : 0u;
    const uint ex = simd_prefix_exclusive_sum(c4);
    if (lane == 31u) {
        sgt[sg] = ex + c4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sbase = 0u, total = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint s = 0u; s < 8u; ++s) {
        const uint t = sgt[s];
        sbase += s < sg ? t : 0u;
        total += t;
    }
    if (tid < DYN_P6V_GRP_MAX_P) {
        excl[tid] = sbase + ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e >= 0) {
        const uint base = excl[lead];
        dyn_p6v_grp_place(ws, DYN_P6V_GRP_CHUNK_GU, DYN_P6V_GRP_ONE_GU, base & 0xFFu, (base >> 8) & 0xFFu, nm_g, rank,
                          tot, uint(e), tid);
        dyn_p6v_grp_place(ws, DYN_P6V_GRP_CHUNK_DN, DYN_P6V_GRP_ONE_DN, (base >> 16) & 0xFFu, base >> 24, nm_d, rank,
                          tot, uint(e), tid);
    }
    if (tid == 0u) {
        ws[0] = p.gx_gu;
        ws[1] = total & 0xFFu;
        ws[2] = 1u;
        ws[3] = p.gx_dn;
        ws[4] = (total >> 16) & 0xFFu;
        ws[5] = 1u;
        ws[6] = p.gx_gu;
        ws[7] = (total >> 8) & 0xFFu;
        ws[8] = 1u;
        ws[9] = p.gx_dn;
        ws[10] = total >> 24;
        ws[11] = 1u;
    }
}

// =========================================================================================================
// Grouped gate_up: indirect grid (2I / 128, chunks) x (256 * KS). Buffers: 0 refs | 1 x' FP32 [R, x_stride] |
// 2 ws (chunks) | 3 gu BF16 [P, 2I] | 4 params. TG memory: part [4][KS][128] (pair m's reduced row in part[m][0]).
// Each 16x16 tile of chunk.expert is decoded once and applied to the cnt rows x'[pair_m / top_k]; per pair the
// accumulation, reduction and epilogue are dyn_p6v_gu_impl's op for op (epilogue of pair m on simdgroup m).
// =========================================================================================================
template <uint KS, uint PF, uint PFP>
static inline void dyn_p6v_gu_grp_impl(device const DynFitqExpertRef* refs, device const float* xr,
                                       device const uint* ws, device ushort* gu, constant DynFitqMoeP6vParams& p,
                                       uint2 tg, uint sg, uint lane, uint tid, threadgroup float* part) {
    device const DynFitqMoeP6vChunk& ch = dyn_p6v_chunks(ws, DYN_P6V_GRP_CHUNK_GU)[tg.y];
    const uint cnt = clamp(ch.count, 1u, DYN_P6V_GRP_M);
    const DynFitqExpertRef ref = refs[ch.expert];
    const uint K = p.D;
    const uint n0 = tg.x * 128u;
    uint xo[DYN_P6V_GRP_M];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < DYN_P6V_GRP_M; ++r) {
        xo[r] = (ch.pairs[min(r, cnt - 1u)] / p.top_k) * p.x_stride;
    }
    const uint rt = sg & 7u;
    const uint ks = sg >> 3;
    const uint KT = K / 16u;
    const uint kt0 = ks * (KT / KS);
    float a[DYN_P6V_GRP_M];
    dyn_p6v_dotm_ct<PF, PFP>(ref.ct, cnt, ref.streams, K, n0 / 16u + rt, kt0, kt0 + KT / KS, xr, xo, lane, a);
    if (lane < 16u) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < DYN_P6V_GRP_M; ++r) {
            if (r < cnt) {
                part[(r * KS + ks) * 128u + rt * 16u + lane] = a[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cnt * 128u; i += 256u * KS) {
        const uint r = i / 128u, n = i % 128u;
        float v = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < KS; ++s) {
            v += part[(r * KS + s) * 128u + n];
        }
        part[r * KS * 128u + n] = (v * ref.unit) * fitq_f16(ref.s_row[n0 + n]);  // in place: only this thread
    }                                                                              // touches column (r, n)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < cnt) {
        const uint pair = ch.pairs[sg];
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = part[sg * KS * 128u + 4u * lane + i];
        }
        dyn_wht_sg<128u, true>(v, lane);
        const uint sb = dyn_wht_lane_sign_bits<128u>(ref.out_signs, n0, lane);
        device ushort* o = gu + ulong(pair) * ulong(2u * p.I) + n0 + 4u * lane;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            o[i] = dyn_f2bf(dyn_sign_apply(v[i], (sb >> i) & 1u));
        }
    }
}

// =========================================================================================================
// Grouped down: indirect grid (D / 128, chunks) x 256. Buffers: 0 refs | 1 gu BF16 [P, 2I] | 2 ws (chunks) |
// 3 w BF16 [P] | 4 y BF16 [P, D] | 5 params. TG memory: hs [4][I] + buf [4][128].
// Prologue: the (pair m, 256-block) items of dyn_p6v_dn_impl spread over the 8 simdgroups; then one decode per tile
// for the cnt rows h'_m; epilogue of pair m on simdgroup m. Per pair op for op == dyn_p6v_dn_impl.
// =========================================================================================================
template <uint PF, uint PFP>
static inline void dyn_p6v_dn_grp_impl(device const DynFitqExpertRef* refs, device const ushort* gu,
                                       device const uint* ws, device const ushort* w, device ushort* y,
                                       constant DynFitqMoeP6vParams& p, uint2 tg, uint sg, uint lane,
                                       threadgroup float* hs, threadgroup float* buf) {
    device const DynFitqMoeP6vChunk& ch = dyn_p6v_chunks(ws, DYN_P6V_GRP_CHUNK_DN)[tg.y];
    const uint cnt = clamp(ch.count, 1u, DYN_P6V_GRP_M);
    const DynFitqExpertRef ref = refs[ch.expert];
    const uint I = p.I;
    const uint n0 = tg.x * 128u;
    const uint nb = I / 256u;
    for (uint it = sg; it < cnt * nb; it += 8u) {
        const uint r = it / nb;
        const uint base = (it % nb) * 256u;
        device const ushort* gr = gu + ulong(ch.pairs[r]) * ulong(2u * I);
        const uint sb = dyn_wht_lane_sign_bits<256u>(ref.sign_in, base, lane);
        float v[8];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            const uint k = base + 8u * lane + i;
            const float hv = dyn_bf2f(dyn_f2bf(dyn_fitq_glu(dyn_bf2f(gr[k]), dyn_bf2f(gr[I + k]), p.act)));
            v[i] = dyn_sign_apply(hv, (sb >> i) & 1u);
        }
        dyn_wht_sg<256u, true>(v, lane);
        threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(hs + r * I + base + 8u * lane);
        dst[0] = float4(v[0], v[1], v[2], v[3]);
        dst[1] = float4(v[4], v[5], v[6], v[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint xo[DYN_P6V_GRP_M];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < DYN_P6V_GRP_M; ++r) {
        xo[r] = min(r, cnt - 1u) * I;
    }
    float a[DYN_P6V_GRP_M];
    dyn_p6v_dotm_ct<PF, PFP>(ref.ct, cnt, ref.streams, I, n0 / 16u + sg, 0u, I / 16u,
                             static_cast<threadgroup const float*>(hs), xo, lane, a);
    if (lane < 16u) {
        const uint nl = sg * 16u + lane;
        const float sr = fitq_f16(ref.s_row[n0 + nl]);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < DYN_P6V_GRP_M; ++r) {
            if (r < cnt) {
                buf[r * 128u + nl] = (a[r] * ref.unit) * sr;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < cnt) {
        const uint pair = ch.pairs[sg];
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = buf[sg * 128u + 4u * lane + i];
        }
        dyn_wht_sg<128u, true>(v, lane);
        const uint sb = dyn_wht_lane_sign_bits<128u>(ref.out_signs, n0, lane);
        const float wt = dyn_bf2f(w[pair]);
        device ushort* o = y + ulong(pair) * ulong(p.D) + n0 + 4u * lane;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            o[i] = dyn_f2bf(dyn_rA(dyn_sign_apply(v[i], (sb >> i) & 1u)) * wt);
        }
    }
}

// =========================================================================================================
// combine: grid (ceil(D / 256), R) x 256. Buffers: 0 y BF16 [P, D] | 1 ids | 2 out | 3 shared | 4 shared gate |
// 5 hc_x | 6 hc_inj | 7 params.
// =========================================================================================================
kernel void dyn_fitq_moe_cb_p6v(device const ushort* y [[buffer(0)]], device const int* ids [[buffer(1)]],
                                device ushort* out [[buffer(2)]], device const ushort* sh [[buffer(3)]],
                                device const ushort* shg [[buffer(4)]], device ushort* hc_x [[buffer(5)]],
                                device const ushort* hc_inj [[buffer(6)]], constant DynFitqMoeP6vParams& p [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint r = tg.y;
    const uint n = tg.x * 256u + tid;
    if (n >= p.D) {
        return;
    }
    const uint TK = min(p.top_k, DYN_P6V_MAX_K);
    device const int* idr = ids + ulong(r) * ulong(p.top_k);
    device const ushort* yr = y + ulong(r) * ulong(p.top_k) * ulong(p.D) + n;
    float acc = 0.0f;
    if ((p.flags & DYN_P6V_FLAG_EXPERT_ORDER) != 0u) {
        uint ord[DYN_P6V_MAX_K];
        int key[DYN_P6V_MAX_K];
        for (uint s = 0u; s < TK; ++s) {
            const int ev = idr[s];
            uint j = s;
            while (j > 0u && key[j - 1u] > ev) {
                key[j] = key[j - 1u];
                ord[j] = ord[j - 1u];
                --j;
            }
            key[j] = ev;
            ord[j] = s;
        }
        for (uint i = 0u; i < TK; ++i) {
            acc += key[i] >= 0 ? dyn_bf2f(yr[ulong(ord[i]) * ulong(p.D)]) : 0.0f;
        }
    } else {
        for (uint j = 0u; j < TK; ++j) {
            if (idr[j] >= 0) {
                acc += dyn_bf2f(yr[ulong(j) * ulong(p.D)]);
            }
        }
    }
    float res = acc;
    if ((p.flags & DYN_P6V_FLAG_SHARED) != 0u) {
        const float sig = dyn_rA(dyn_p6v_sigmoid(dyn_bf2f(shg[ulong(r) * ulong(p.gate_stride)])));
        res = acc + dyn_rA(sig * dyn_bf2f(sh[ulong(r) * ulong(p.shared_stride) + n]));
    }
    const ushort ob = dyn_f2bf(res);
    out[ulong(r) * ulong(p.out_stride) + n] = ob;
    if ((p.flags & DYN_P6V_FLAG_HC) != 0u) {
        const float ov = dyn_bf2f(ob);
        for (uint st = 0u; st < p.hc_count; ++st) {
            const ulong xi = ulong(r) * ulong(p.hc_row_stride) + ulong(st) * ulong(p.D) + n;
            const float t = dyn_rA(ov * dyn_bf2f(hc_inj[ulong(r) * ulong(p.inj_stride) + st]));
            hc_x[xi] = dyn_f2bf(dyn_bf2f(hc_x[xi]) + t);
        }
    }
}

#define DYN_P6V_GU_KERNEL(SUF, KS, PF, PFP)                                                                        \
    [[max_total_threads_per_threadgroup(256 * KS)]] kernel void dyn_fitq_moe_gu_p6v_##SUF(                         \
        device const DynFitqExpertRef* refs [[buffer(0)]], device const float* xr [[buffer(1)]],                  \
        device const int* ids [[buffer(2)]], device ushort* gu [[buffer(3)]],                                      \
        constant DynFitqMoeP6vParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],                  \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                       \
        uint tid [[thread_index_in_threadgroup]]) {                                                                \
        threadgroup float part[128u * KS];                                                                         \
        threadgroup float b[128];                                                                                  \
        dyn_p6v_gu_impl<KS, PF, PFP>(refs, xr, ids, gu, p, tg.y, tg, sg, lane, tid, part, b);                      \
    }

#define DYN_P6V_DN_KERNEL(PF, PFP)                                                                                 \
    [[max_total_threads_per_threadgroup(256)]] kernel void dyn_fitq_moe_dn_p6v(                                    \
        device const DynFitqExpertRef* refs [[buffer(0)]], device const ushort* gu [[buffer(1)]],                 \
        device const int* ids [[buffer(2)]], device const ushort* w [[buffer(3)]], device ushort* y [[buffer(4)]], \
        constant DynFitqMoeP6vParams& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],                  \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                     \
        threadgroup float hs[DYN_P6V_MAX_I];                                                                       \
        threadgroup float buf[128];                                                                                \
        dyn_p6v_dn_impl<PF, PFP>(refs, gu, ids, w, y, p, tg.y, tg, sg, lane, hs, buf);                             \
    }

#define DYN_P6V_GU_GRP_KERNEL(SUF, KS, PF, PFP)                                                                    \
    [[max_total_threads_per_threadgroup(256 * KS)]] kernel void dyn_fitq_moe_gu_grp_p6v_##SUF(                     \
        device const DynFitqExpertRef* refs [[buffer(0)]], device const float* xr [[buffer(1)]],                  \
        device const uint* ws [[buffer(2)]], device ushort* gu [[buffer(3)]],                                      \
        constant DynFitqMoeP6vParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],                  \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                       \
        uint tid [[thread_index_in_threadgroup]]) {                                                                \
        threadgroup float part[DYN_P6V_GRP_M * KS * 128u];                                                         \
        dyn_p6v_gu_grp_impl<KS, PF, PFP>(refs, xr, ws, gu, p, tg, sg, lane, tid, part);                            \
    }

#define DYN_P6V_DN_GRP_KERNEL(PF, PFP)                                                                             \
    [[max_total_threads_per_threadgroup(256)]] kernel void dyn_fitq_moe_dn_grp_p6v(                                \
        device const DynFitqExpertRef* refs [[buffer(0)]], device const ushort* gu [[buffer(1)]],                 \
        device const uint* ws [[buffer(2)]], device const ushort* w [[buffer(3)]], device ushort* y [[buffer(4)]], \
        constant DynFitqMoeP6vParams& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],                  \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                     \
        threadgroup float hs[DYN_P6V_GRP_M * DYN_P6V_MAX_I];                                                       \
        threadgroup float buf[DYN_P6V_GRP_M * 128u];                                                               \
        dyn_p6v_dn_grp_impl<PF, PFP>(refs, gu, ws, w, y, p, tg, sg, lane, hs, buf);                                \
    }

// Single pairs of the grouped path: the ungrouped bodies on pair = ones[tg.y] (indirect grid (.., singles)).
// Buffers as the ungrouped twins with the group workspace inserted before params (gu: 4, dn: 5).
#define DYN_P6V_GU_ONE_KERNEL(SUF, KS, PF, PFP)                                                                    \
    [[max_total_threads_per_threadgroup(256 * KS)]] kernel void dyn_fitq_moe_gu_one_p6v_##SUF(                     \
        device const DynFitqExpertRef* refs [[buffer(0)]], device const float* xr [[buffer(1)]],                  \
        device const int* ids [[buffer(2)]], device ushort* gu [[buffer(3)]],                                      \
        device const uint* ws [[buffer(4)]], constant DynFitqMoeP6vParams& p [[buffer(5)]],                        \
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                     \
        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {                       \
        threadgroup float part[128u * KS];                                                                         \
        threadgroup float b[128];                                                                                  \
        dyn_p6v_gu_impl<KS, PF, PFP>(refs, xr, ids, gu, p, ws[DYN_P6V_GRP_ONE_GU / 4u + tg.y], tg, sg, lane, tid,  \
                                     part, b);                                                                     \
    }

#define DYN_P6V_DN_ONE_KERNEL(PF, PFP)                                                                             \
    [[max_total_threads_per_threadgroup(256)]] kernel void dyn_fitq_moe_dn_one_p6v(                                \
        device const DynFitqExpertRef* refs [[buffer(0)]], device const ushort* gu [[buffer(1)]],                 \
        device const int* ids [[buffer(2)]], device const ushort* w [[buffer(3)]], device ushort* y [[buffer(4)]], \
        device const uint* ws [[buffer(5)]], constant DynFitqMoeP6vParams& p [[buffer(6)]],                        \
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                     \
        uint lane [[thread_index_in_simdgroup]]) {                                                                 \
        threadgroup float hs[DYN_P6V_MAX_I];                                                                       \
        threadgroup float buf[128];                                                                                \
        dyn_p6v_dn_impl<PF, PFP>(refs, gu, ids, w, y, p, ws[DYN_P6V_GRP_ONE_DN / 4u + tg.y], tg, sg, lane, hs,     \
                                 buf);                                                                             \
    }

// Measured (paired ABBA, tests/test_fitq_p6v_moe_dec.mm): pf 2 for the packed codes (pf 4 / 8 spill and lose up to
// 2x on the split codes), pf 8 for plain8 (DRAM-bound: +10-20%); split 4 beats split 1 at R = 1 (+5-12%), ties at R = 8.
// The grouped kernels keep the same split / pf (PF never changes the arithmetic; split must match the ungrouped twin).
//                        suffix  split  pf  plain8 pf
DYN_P6V_GU_KERNEL(k4,         4u,    2u, 8u)  // dyn_fitq_moe_gu_p6v_k4
DYN_P6V_GU_KERNEL(k1,         1u,    2u, 8u)  // dyn_fitq_moe_gu_p6v_k1
DYN_P6V_DN_KERNEL(2u, 8u)                     // dyn_fitq_moe_dn_p6v
DYN_P6V_GU_GRP_KERNEL(k4,     4u,    2u, 8u)  // dyn_fitq_moe_gu_grp_p6v_k4
DYN_P6V_GU_GRP_KERNEL(k1,     1u,    2u, 8u)  // dyn_fitq_moe_gu_grp_p6v_k1
DYN_P6V_DN_GRP_KERNEL(2u, 8u)                 // dyn_fitq_moe_dn_grp_p6v
DYN_P6V_GU_ONE_KERNEL(k4,     4u,    2u, 8u)  // dyn_fitq_moe_gu_one_p6v_k4
DYN_P6V_GU_ONE_KERNEL(k1,     1u,    2u, 8u)  // dyn_fitq_moe_gu_one_p6v_k1
DYN_P6V_DN_ONE_KERNEL(2u, 8u)                 // dyn_fitq_moe_dn_one_p6v

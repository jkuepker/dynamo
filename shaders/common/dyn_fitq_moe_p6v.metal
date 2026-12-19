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
    uint pad0, pad1, pad2;
};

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
                                   device ushort* gu, constant DynFitqMoeP6vParams& p, uint2 tg, uint sg, uint lane,
                                   uint tid, threadgroup float* part, threadgroup float* b) {
    const uint pair = tg.y;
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
                                   device const ushort* w, device ushort* y, constant DynFitqMoeP6vParams& p, uint2 tg,
                                   uint sg, uint lane, threadgroup float* hs, threadgroup float* buf) {
    const uint pair = tg.y;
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
        dyn_p6v_gu_impl<KS, PF, PFP>(refs, xr, ids, gu, p, tg, sg, lane, tid, part, b);                            \
    }

#define DYN_P6V_DN_KERNEL(PF, PFP)                                                                                 \
    [[max_total_threads_per_threadgroup(256)]] kernel void dyn_fitq_moe_dn_p6v(                                    \
        device const DynFitqExpertRef* refs [[buffer(0)]], device const ushort* gu [[buffer(1)]],                 \
        device const int* ids [[buffer(2)]], device const ushort* w [[buffer(3)]], device ushort* y [[buffer(4)]], \
        constant DynFitqMoeP6vParams& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],                  \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                     \
        threadgroup float hs[DYN_P6V_MAX_I];                                                                       \
        threadgroup float buf[128];                                                                                \
        dyn_p6v_dn_impl<PF, PFP>(refs, gu, ids, w, y, p, tg, sg, lane, hs, buf);                                   \
    }

// Measured (paired ABBA, tests/test_fitq_p6v_moe_dec.mm): pf 2 for the packed codes (pf 4 / 8 spill and lose up to
// 2x on the split codes), pf 8 for plain8 (DRAM-bound: +10-20%); split 4 beats split 1 at R = 1 (+5-12%), ties at R = 8.
//                    suffix  split  pf  plain8 pf
DYN_P6V_GU_KERNEL(k4,     4u,    2u, 8u)  // dyn_fitq_moe_gu_p6v_k4
DYN_P6V_GU_KERNEL(k1,     1u,    2u, 8u)  // dyn_fitq_moe_gu_p6v_k1
DYN_P6V_DN_KERNEL(2u, 8u)                 // dyn_fitq_moe_dn_p6v

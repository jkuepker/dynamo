// shaders/common/dyn_fitq_moe.metal — STRICT (-fno-fast-math by file name) rows-exact routed-expert FITQ MoE
// (spec §2.3.1, decode / verify, R = 1..8 rows, top_k slots per row).
//
//   dyn_fitq_moe_gate_up_{code}: per (row r, slot j), expert e = ids[r, j] (gate_up matrix [2I, D], gate rows
//       0..I-1, up rows I..2I-1, rot_out = 128): g = rA(σ_out ⊙ Ĥ_128(W~_g x'_r ·unit·s_row)), u likewise,
//       h[r, j, :] = rA(rA(act(g)) * u)  (act: 0 = GELU-tanh, 1 = SiLU; FP32).  x' = Ĥ_rot_gu(σ_gu ⊙ x) shared.
//   dyn_fitq_moe_down_{code}: h' = Ĥ_256(σ_down,e ⊙ h[r, j]) (fused, per-expert signs, FP32 in threadgroup memory),
//       y[r, j, :] = rA(rA(σ_out ⊙ Ĥ_128(W~_d h' ·unit·s_row)) * w[r, j]).
//   dyn_fitq_moe_combine: out[r, :] = rA(Σ_{j ascending, ids >= 0} y[r, j, :]) (FP32 sum).
//
// Every (r, j) pair is one threadgroup column (grid.y = R * top_k); its math depends only on x'_r, h[r, j], the
// expert's weights and fixed per-lane FMA order => row r of an R-row dispatch == the 1-row dispatch, 0-bit (P2a).
// Mixed-code layers: one dispatch per code present; a pair whose expert has another code returns immediately.
// Experts are addressed through a DynFitqExpertRef table (no fixed stride between experts).

#include "dyn_fitq.h"

struct DynFitqMoeParams {
    uint R;
    uint top_k;
    uint N;           // gate_up: d_ff (I); down: d_model (D)
    uint K;           // gate_up: d_model; down: d_ff
    uint x_stride;    // gate_up: x' FP32 row stride
    uint act;         // 0 GELU-tanh, 1 SiLU
    uint ct;          // unused by the kernels (monomorphic); host bookkeeping
    uint out_stride;  // combine: output row stride
};

// One 16-row tile (nt) dot product over K for one activation row x (device or threadgroup FP32), FMA order:
// tiles ascending, j = 0..7 ascending, then the two k-halves combined with simd_shuffle_xor(16).
template <int CT, typename XP>
static inline float dyn_fitq_moe_dot(device const uint* streams, uint K, uint nt, XP x, thread const FitqLaneMap& m,
                                     uint lane) {
    const float c = fitq_centre<CT>();
    float acc = 0.0f;
    for (uint kt = 0u; kt < K / 16u; ++kt) {
        const uint2 v = fitq_fetch_tile_sg<CT>(streams, K, nt, kt, m, lane);
        const uint k = kt * 16u + 8u * (lane >> 4);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            acc = fma(float(fitq_byte(v, j)) - c, x[k + j], acc);
        }
    }
    return acc + simd_shuffle_xor(acc, ushort(16));
}

template <int CT>
static inline void dyn_fitq_moe_gate_up_impl(device const DynFitqExpertRef* refs, device const float* xr,
                                             device const int* ids, device ushort* h, constant DynFitqMoeParams& p,
                                             uint2 tg, uint sg, uint lane, uint tid, threadgroup float* bg,
                                             threadgroup float* bu) {
    const uint pair = tg.y;
    const int e = ids[pair];
    if (e < 0) {
        return;
    }
    const DynFitqExpertRef ref = refs[e];
    if (ref.ct != uint(CT)) {
        return;
    }
    const uint r = pair / p.top_k;
    const uint I = p.N;
    const uint n0 = tg.x * 128u;
    device const float* x = xr + ulong(r) * ulong(p.x_stride);
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint ntg = n0 / 16u + sg;
    const uint ntu = (I + n0) / 16u + sg;
    const float ag = dyn_fitq_moe_dot<CT>(ref.streams, p.K, ntg, x, m, lane);
    const float au = dyn_fitq_moe_dot<CT>(ref.streams, p.K, ntu, x, m, lane);
    if (lane < 16u) {
        const uint nl = sg * 16u + lane;
        bg[nl] = (ag * ref.unit) * fitq_f16(ref.s_row[n0 + nl]);
        bu[nl] = (au * ref.unit) * fitq_f16(ref.s_row[I + n0 + nl]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        threadgroup float* b = sg == 0u ? bg : bu;
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = b[4u * lane + i];
        }
        dyn_wht_sg<128u, true>(v, lane);
        const uint sb = dyn_wht_lane_sign_bits<128u>(ref.out_signs, (sg == 0u ? 0u : I) + n0, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = dyn_rA(dyn_sign_apply(v[i], (sb >> i) & 1u));
        }
        simdgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            b[4u * lane + i] = v[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        h[ulong(pair) * ulong(I) + n0 + tid] = dyn_f2bf(dyn_fitq_glu(bg[tid], bu[tid], p.act));
    }
}

template <int CT>
static inline void dyn_fitq_moe_down_impl(device const DynFitqExpertRef* refs, device const ushort* h,
                                          device const int* ids, device const ushort* w, device ushort* y,
                                          constant DynFitqMoeParams& p, uint2 tg, uint sg, uint lane,
                                          threadgroup float* xs, threadgroup float* buf) {
    const uint pair = tg.y;
    const int e = ids[pair];
    if (e < 0) {
        return;
    }
    const DynFitqExpertRef ref = refs[e];
    if (ref.ct != uint(CT)) {
        return;
    }
    const uint I = p.K;
    const uint D = p.N;
    device const ushort* hr = h + ulong(pair) * ulong(I);
    // Fused per-expert input rotation h' = Ĥ_256(σ_down,e ⊙ h) (register/shuffle butterflies, FP32 staging only).
    for (uint base = sg * 256u; base < I; base += 8u * 256u) {
        float v[8];
        const uint sb = dyn_wht_lane_sign_bits<256u>(ref.sign_in, base, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = dyn_sign_apply(dyn_bf2f(hr[base + 8u * lane + i]), (sb >> i) & 1u);
        }
        dyn_wht_sg<256u, true>(v, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            xs[base + 8u * lane + i] = v[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n0 = tg.x * 128u;
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const float a = dyn_fitq_moe_dot<CT>(ref.streams, I, n0 / 16u + sg, xs, m, lane);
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
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            const float o = dyn_rA(dyn_sign_apply(v[i], (sb >> i) & 1u));
            y[ulong(pair) * ulong(D) + n0 + 4u * lane + i] = dyn_f2bf(o * wt);
        }
    }
}

#define DYN_FITQ_MOE_KERNELS(SUF, CT)                                                                            \
    kernel void dyn_fitq_moe_gate_up_##SUF(device const DynFitqExpertRef* refs [[buffer(0)]],                  \
                                           device const float* xr [[buffer(1)]],                                \
                                           device const int* ids [[buffer(2)]], device ushort* h [[buffer(3)]], \
                                           constant DynFitqMoeParams& p [[buffer(4)]],                          \
                                           uint2 tg [[threadgroup_position_in_grid]],                           \
                                           uint sg [[simdgroup_index_in_threadgroup]],                          \
                                           uint lane [[thread_index_in_simdgroup]],                             \
                                           uint tid [[thread_index_in_threadgroup]]) {                          \
        threadgroup float bg[128];                                                                               \
        threadgroup float bu[128];                                                                               \
        dyn_fitq_moe_gate_up_impl<CT>(refs, xr, ids, h, p, tg, sg, lane, tid, bg, bu);                          \
    }                                                                                                            \
    kernel void dyn_fitq_moe_down_##SUF(device const DynFitqExpertRef* refs [[buffer(0)]],                     \
                                        device const ushort* h [[buffer(1)]], device const int* ids [[buffer(2)]], \
                                        device const ushort* w [[buffer(3)]], device ushort* y [[buffer(4)]],   \
                                        constant DynFitqMoeParams& p [[buffer(5)]],                             \
                                        uint2 tg [[threadgroup_position_in_grid]],                              \
                                        uint sg [[simdgroup_index_in_threadgroup]],                             \
                                        uint lane [[thread_index_in_simdgroup]]) {                              \
        threadgroup float xs[2048];                                                                              \
        threadgroup float buf[128];                                                                              \
        dyn_fitq_moe_down_impl<CT>(refs, h, ids, w, y, p, tg, sg, lane, xs, buf);                               \
    }

DYN_FITQ_MOE_KERNELS(t2, DYN_FITQ_CT_T2)
DYN_FITQ_MOE_KERNELS(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_MOE_KERNELS(t3, DYN_FITQ_CT_T3)
DYN_FITQ_MOE_KERNELS(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_MOE_KERNELS(t4, DYN_FITQ_CT_T4)
DYN_FITQ_MOE_KERNELS(t5, DYN_FITQ_CT_T5)
DYN_FITQ_MOE_KERNELS(t6, DYN_FITQ_CT_T6)
DYN_FITQ_MOE_KERNELS(plain8, DYN_FITQ_CT_PLAIN8)

// out[r, n] = rA(Σ_{j ascending} y[r, j, n]) over valid slots. Grid (ceil(D/256), R) x 256.
kernel void dyn_fitq_moe_combine(device const ushort* y [[buffer(0)]], device const int* ids [[buffer(1)]],
                                 device ushort* out [[buffer(2)]], constant DynFitqMoeParams& p [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint r = tg.y;
    const uint n = tg.x * 256u + tid;
    if (n >= p.N) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        const uint pair = r * p.top_k + j;
        if (ids[pair] >= 0) {
            acc += dyn_bf2f(y[ulong(pair) * ulong(p.N) + n]);
        }
    }
    out[ulong(r) * ulong(p.out_stride) + n] = dyn_f2bf(acc);
}

// =========================================================================================================
// Fast STRICT (-fno-fast-math) rows-exact MoE decode (P = R * top_k <= 128, P6b optimization)
// =========================================================================================================
// Plan (Grid 1 x 1 x 64): sorts valid (e, pair) ascending by (e, pair) into pairs[128], groups consecutive
// pairs sharing expert e into chunks of <= 8 (`uint4 {e, pair_offset, count, 0}`), emits per-CT group arrays
// `groups_gu/dn [8 * 128]`, and sets 8 indirect dispatch tuples {N_blocks, n_grp, split_k|1}.
// Zero idle TGs for absent codes, single expert weight fetch across up to 8 rows sharing an expert.
// Params: p.N = d_ff, p.K = d_model, p.R = rows, p.top_k = top_k, p.ct = split_k (1|2|4|8).
kernel void dyn_fitq_moe_decode_plan(device const int*              ids         [[buffer(0)]],
                                     device const DynFitqExpertRef* gu_refs     [[buffer(1)]],
                                     device const DynFitqExpertRef* dn_refs     [[buffer(2)]],
                                     device uint*                   pairs       [[buffer(3)]],
                                     device uint4*                  groups_gu   [[buffer(4)]],
                                     device uint4*                  groups_dn   [[buffer(5)]],
                                     device uint*                   indirect_gu [[buffer(6)]],
                                     device uint*                   indirect_dn [[buffer(7)]],
                                     constant DynFitqMoeParams&     p           [[buffer(8)]],
                                     uint                           tid         [[thread_index_in_threadgroup]]) {
    if (tid != 0u) {
        return;
    }
    const uint P = min(p.R * p.top_k, 128u);
    int  key_e[128];
    uint val_p[128];
    uint nvalid = 0u;
    for (uint pair = 0u; pair < P; ++pair) {
        const int e = ids[pair];
        if (e < 0) {
            continue;
        }
        uint j = nvalid;
        while (j > 0u && key_e[j - 1u] > e) {
            key_e[j] = key_e[j - 1u];
            val_p[j] = val_p[j - 1u];
            --j;
        }
        key_e[j] = e;
        val_p[j] = pair;
        ++nvalid;
    }
    uint cnt_gu[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint cnt_dn[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint i = 0u; i < nvalid; ++i) {
        pairs[i] = val_p[i];
    }
    uint i = 0u;
    while (i < nvalid) {
        const int e = key_e[i];
        uint j = i + 1u;
        while (j < nvalid && key_e[j] == e) {
            ++j;
        }
        const uint gct = gu_refs[e].ct;
        const uint dct = dn_refs[e].ct;
        for (uint off = i; off < j; off += 8u) {
            const uint cnt = min(8u, j - off);
            const uint4 grp = uint4(uint(e), off, cnt, 0u);
            if (gct < 8u && cnt_gu[gct] < 128u) {
                groups_gu[gct * 128u + cnt_gu[gct]++] = grp;
            }
            if (dct < 8u && cnt_dn[dct] < 128u) {
                groups_dn[dct * 128u + cnt_dn[dct]++] = grp;
            }
        }
        i = j;
    }
    const uint sk = max(p.ct, 1u);
    const uint gx_gu = p.N / 128u;
    const uint gx_dn = p.K / 128u;
    for (uint ct = 0u; ct < 8u; ++ct) {
        indirect_gu[ct * 3u + 0u] = cnt_gu[ct] ? gx_gu : 0u;
        indirect_gu[ct * 3u + 1u] = cnt_gu[ct];
        indirect_gu[ct * 3u + 2u] = cnt_gu[ct] ? sk : 1u;
        indirect_dn[ct * 3u + 0u] = cnt_dn[ct] ? gx_dn : 0u;
        indirect_dn[ct * 3u + 1u] = cnt_dn[ct];
        indirect_dn[ct * 3u + 2u] = 1u;
    }
}

// Gate/Up grouped split-K partials: Indirect grid {d_ff/128, cnt_gu[ct], split_k} x 256.
// Buffers: 0 refs | 1 xr | 2 pairs | 3 groups_gu | 4 part_gu | 5 params.
// Params: p.N = d_ff (I), p.K = d_model (D), p.ct = split_k, p.out_stride = P (R * top_k).
template <int CT>
static inline void dyn_fitq_moe_gate_up_sk_impl(device const DynFitqExpertRef* refs, device const float* xr,
                                                device const uint* pairs, device const uint4* groups_gu,
                                                device float* part_gu, constant DynFitqMoeParams& p,
                                                uint3 tg, uint sg, uint lane) {
    const uint4 grp = groups_gu[uint(CT) * 128u + tg.y];
    const uint cnt = min(grp.z, 8u);
    if (cnt == 0u) {
        return;
    }
    const DynFitqExpertRef ref = refs[grp.x];
    const uint I = p.N;
    const uint P = p.out_stride;
    const uint S = max(p.ct, 1u);
    const uint KT = p.K / 16u;
    const uint kt0 = tg.z * (KT / S);
    const uint kt1 = kt0 + (KT / S);
    const uint n0 = tg.x * 128u;
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint ntg = n0 / 16u + sg;
    const uint ntu = (I + n0) / 16u + sg;
    const float c = fitq_centre<CT>();
    uint pr[8];
    uint rr[8];
    float ag[8];
    float au[8];
    for (uint j = 0u; j < cnt; ++j) {
        pr[j] = pairs[grp.y + j];
        rr[j] = pr[j] / p.top_k;
        ag[j] = 0.0f;
        au[j] = 0.0f;
    }
    for (uint kt = kt0; kt < kt1; ++kt) {
        const uint2 vg = fitq_fetch_tile_sg<CT>(ref.streams, p.K, ntg, kt, m, lane);
        const uint2 vu = fitq_fetch_tile_sg<CT>(ref.streams, p.K, ntu, kt, m, lane);
        float wg[8];
        float wu[8];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            wg[i] = float(fitq_byte(vg, i)) - c;
            wu[i] = float(fitq_byte(vu, i)) - c;
        }
        const uint k = kt * 16u + 8u * (lane >> 4);
        for (uint j = 0u; j < cnt; ++j) {
            device const float* x = xr + ulong(rr[j]) * ulong(p.x_stride);
            float sg_acc = ag[j];
            float su_acc = au[j];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 8u; ++i) {
                const float xv = x[k + i];
                sg_acc = fma(wg[i], xv, sg_acc);
                su_acc = fma(wu[i], xv, su_acc);
            }
            ag[j] = sg_acc;
            au[j] = su_acc;
        }
    }
    for (uint j = 0u; j < cnt; ++j) {
        ag[j] += simd_shuffle_xor(ag[j], ushort(16));
        au[j] += simd_shuffle_xor(au[j], ushort(16));
        if (lane < 16u) {
            const uint n = n0 + sg * 16u + lane;
            const uint pair = pr[j];
            part_gu[(ulong(tg.z * 2u) * ulong(P) + ulong(pair)) * ulong(I) + n] = ag[j];
            part_gu[(ulong(tg.z * 2u + 1u) * ulong(P) + ulong(pair)) * ulong(I) + n] = au[j];
        }
    }
}

// Gate/Up split-K combine + Ĥ_128 + σ_out + GLU -> h [P, I]. Grid (d_ff/128, P) x 256.
kernel void dyn_fitq_moe_gate_up_combine(device const DynFitqExpertRef* refs [[buffer(0)]],
                                         device const int*              ids  [[buffer(1)]],
                                         device const float*            part_gu [[buffer(2)]],
                                         device ushort*                 h    [[buffer(3)]],
                                         constant DynFitqMoeParams&     p    [[buffer(4)]],
                                         uint2 tg   [[threadgroup_position_in_grid]],
                                         uint  sg   [[simdgroup_index_in_threadgroup]],
                                         uint  lane [[thread_index_in_simdgroup]],
                                         uint  tid  [[thread_index_in_threadgroup]]) {
    threadgroup float bg[128];
    threadgroup float bu[128];
    const uint pair = tg.y;
    const int e = ids[pair];
    if (e < 0) {
        return;
    }
    const DynFitqExpertRef ref = refs[e];
    const uint I = p.N;
    const uint P = p.out_stride;
    const uint S = max(p.ct, 1u);
    const uint n0 = tg.x * 128u;
    if (tid < 128u) {
        const uint n = n0 + tid;
        float ag = 0.0f;
        float au = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            ag += part_gu[(ulong(s * 2u) * ulong(P) + ulong(pair)) * ulong(I) + n];
            au += part_gu[(ulong(s * 2u + 1u) * ulong(P) + ulong(pair)) * ulong(I) + n];
        }
        bg[tid] = (ag * ref.unit) * fitq_f16(ref.s_row[n]);
        bu[tid] = (au * ref.unit) * fitq_f16(ref.s_row[I + n]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        threadgroup float* b = sg == 0u ? bg : bu;
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = b[4u * lane + i];
        }
        dyn_wht_sg<128u, true>(v, lane);
        const uint sb = dyn_wht_lane_sign_bits<128u>(ref.out_signs, (sg == 0u ? 0u : I) + n0, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = dyn_rA(dyn_sign_apply(v[i], (sb >> i) & 1u));
        }
        simdgroup_barrier(mem_flags::mem_none);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            b[4u * lane + i] = v[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        h[ulong(pair) * ulong(I) + n0 + tid] = dyn_f2bf(dyn_fitq_glu(bg[tid], bu[tid], p.act));
    }
}

// Per-pair down input rotation computed ONCE across all N tiles: h_rot[pair] = Ĥ_256(σ_down,e ⊙ h[pair]).
// Bit-identical to dyn_fitq_moe_down_impl's input rotation. Grid (div_up(P, 8), 1) x 256; p.K = I, p.out_stride = P.
kernel void dyn_fitq_moe_rot_down(device const DynFitqExpertRef* refs [[buffer(0)]],
                                  device const ushort*           h    [[buffer(1)]],
                                  device const int*              ids  [[buffer(2)]],
                                  device float*                  h_rot [[buffer(3)]],
                                  constant DynFitqMoeParams&     p    [[buffer(4)]],
                                  uint tg   [[threadgroup_position_in_grid]],
                                  uint sg   [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg * 8u + sg;
    if (pair >= p.out_stride) {
        return;
    }
    const int e = ids[pair];
    if (e < 0) {
        return;
    }
    const DynFitqExpertRef ref = refs[e];
    const uint I = p.K;
    device const ushort* hr = h + ulong(pair) * ulong(I);
    device float* ho = h_rot + ulong(pair) * ulong(I);
    for (uint base = 0u; base < I; base += 256u) {
        float v[8];
        const uint sb = dyn_wht_lane_sign_bits<256u>(ref.sign_in, base, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = dyn_sign_apply(dyn_bf2f(hr[base + 8u * lane + i]), (sb >> i) & 1u);
        }
        dyn_wht_sg<256u, true>(v, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            ho[base + 8u * lane + i] = v[i];
        }
    }
}

// Down over pre-rotated h_rot [P, I]: indirect grid {D/128, cnt_dn[ct], 1} x 256, only 512 B TG memory.
// Buffers: 0 refs | 1 h_rot | 2 pairs | 3 groups_dn | 4 w | 5 y | 6 params.
template <int CT>
static inline void dyn_fitq_moe_down_prerot_impl(device const DynFitqExpertRef* refs, device const float* h_rot,
                                                 device const uint* pairs, device const uint4* groups_dn,
                                                 device const ushort* w, device ushort* y,
                                                 constant DynFitqMoeParams& p, uint2 tg, uint sg, uint lane,
                                                 threadgroup float* buf) {
    const uint4 grp = groups_dn[uint(CT) * 128u + tg.y];
    const uint cnt = min(grp.z, 8u);
    if (cnt == 0u) {
        return;
    }
    const DynFitqExpertRef ref = refs[grp.x];
    const uint I = p.K;
    const uint D = p.N;
    const uint n0 = tg.x * 128u;
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint nt = n0 / 16u + sg;
    const float c = fitq_centre<CT>();
    uint pr[8];
    float acc[8];
    for (uint j = 0u; j < cnt; ++j) {
        pr[j] = pairs[grp.y + j];
        acc[j] = 0.0f;
    }
    for (uint kt = 0u; kt < I / 16u; ++kt) {
        const uint2 v = fitq_fetch_tile_sg<CT>(ref.streams, I, nt, kt, m, lane);
        float wd[8];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            wd[i] = float(fitq_byte(v, i)) - c;
        }
        const uint k = kt * 16u + 8u * (lane >> 4);
        for (uint j = 0u; j < cnt; ++j) {
            device const float* xs = h_rot + ulong(pr[j]) * ulong(I);
            float accj = acc[j];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 8u; ++i) {
                accj = fma(wd[i], xs[k + i], accj);
            }
            acc[j] = accj;
        }
    }
    for (uint j = 0u; j < cnt; ++j) {
        const float a = acc[j] + simd_shuffle_xor(acc[j], ushort(16));
        if (lane < 16u) {
            const uint nl = sg * 16u + lane;
            buf[nl] = (a * ref.unit) * fitq_f16(ref.s_row[n0 + nl]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint pair = pr[j];
            float v[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 4u; ++i) {
                v[i] = buf[4u * lane + i];
            }
            dyn_wht_sg<128u, true>(v, lane);
            const uint sb = dyn_wht_lane_sign_bits<128u>(ref.out_signs, n0, lane);
            const float wt = dyn_bf2f(w[pair]);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 4u; ++i) {
                const float o = dyn_rA(dyn_sign_apply(v[i], (sb >> i) & 1u));
                y[ulong(pair) * ulong(D) + n0 + 4u * lane + i] = dyn_f2bf(o * wt);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DYN_FITQ_MOE_FAST_KERNELS(SUF, CT)                                                                         \
    kernel void dyn_fitq_moe_gate_up_sk_##SUF(device const DynFitqExpertRef* refs [[buffer(0)]],                   \
                                              device const float* xr [[buffer(1)]],                                \
                                              device const uint* pairs [[buffer(2)]],                              \
                                              device const uint4* groups_gu [[buffer(3)]],                         \
                                              device float* part_gu [[buffer(4)]],                                 \
                                              constant DynFitqMoeParams& p [[buffer(5)]],                          \
                                              uint3 tg [[threadgroup_position_in_grid]],                           \
                                              uint sg [[simdgroup_index_in_threadgroup]],                          \
                                              uint lane [[thread_index_in_simdgroup]]) {                           \
        dyn_fitq_moe_gate_up_sk_impl<CT>(refs, xr, pairs, groups_gu, part_gu, p, tg, sg, lane);                    \
    }                                                                                                              \
    kernel void dyn_fitq_moe_down_prerot_##SUF(device const DynFitqExpertRef* refs [[buffer(0)]],                  \
                                               device const float* h_rot [[buffer(1)]],                            \
                                               device const uint* pairs [[buffer(2)]],                             \
                                               device const uint4* groups_dn [[buffer(3)]],                        \
                                               device const ushort* w [[buffer(4)]], device ushort* y [[buffer(5)]], \
                                               constant DynFitqMoeParams& p [[buffer(6)]],                         \
                                               uint2 tg [[threadgroup_position_in_grid]],                          \
                                               uint sg [[simdgroup_index_in_threadgroup]],                         \
                                               uint lane [[thread_index_in_simdgroup]]) {                          \
        threadgroup float buf[128];                                                                                \
        dyn_fitq_moe_down_prerot_impl<CT>(refs, h_rot, pairs, groups_dn, w, y, p, tg, sg, lane, buf);              \
    }

DYN_FITQ_MOE_FAST_KERNELS(t2, DYN_FITQ_CT_T2)
DYN_FITQ_MOE_FAST_KERNELS(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_MOE_FAST_KERNELS(t3, DYN_FITQ_CT_T3)
DYN_FITQ_MOE_FAST_KERNELS(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_MOE_FAST_KERNELS(t4, DYN_FITQ_CT_T4)
DYN_FITQ_MOE_FAST_KERNELS(t5, DYN_FITQ_CT_T5)
DYN_FITQ_MOE_FAST_KERNELS(t6, DYN_FITQ_CT_T6)
DYN_FITQ_MOE_FAST_KERNELS(plain8, DYN_FITQ_CT_PLAIN8)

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

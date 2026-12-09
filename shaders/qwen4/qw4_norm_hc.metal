// shaders/qwen4/qw4_norm_hc.metal — Qwen4 norms, 4-stream Hyper-Connections, embedding init and partial
// interleaved mRoPE-64. IEEE-strict.
//
// Contract §2.1 Qwen4MoeTextRMSNorm (zero-centred, optionally grouped):
//     r = rsqrt(mean(xf^2) + eps);  y = rA( (xf * r) * (1.0f + float(w)) )      (1 + w formed in FP32)
// Contract §2.2 RMSNormGated (GDN `linear_attn.norm`, plain w, SIGMOID gate, 3 roundings):
//     n = rA(xf * rsqrt(mean(xf^2) + eps));  m = rA(float(w) * n);  y = rA(m * sigmoid(float(z)))
// Contract §3.2 HcRead (composed by the host wrapper):
//     N = hc_norm(X) [qw4_rmsnorm, grouped 2048] -> d = rA(W_dn . N), raw = rA(W_inj . N) [qw4_bf16_gemv]
//     -> a = rA(silu(rA(d / 4))), inj_s = 2 * rA(sigmoid(rA(raw_s / 4))) [qw4_hc_lowrank_act]
//     -> u = rA(W_up . a) [qw4_bf16_gemv] -> M = rA(sigmoid(u)), P_s = rA(M_s * N_s),
//        x_in = rA((P_0 + P_1 + P_2 + P_3) / 4) (FP32, ascending s) [qw4_hc_mix]
//   HcWrite: X_s <- rA(X_s + rA(y * inj_s)) [qw4_hc_write, or fused in GEMV / MoE combine epilogues]
// Contract §6.2 mRoPE-64: theta_i = float(p_axis(i)) * inv_freq[i] (single FP32 multiply), cos/sin rounded to
//     BF16, NeoX pairs (d, d + 32) on dims 0..63:  y_d = rA(rA(x_d c) + rA(-x_{d+32} s)),
//     y_{d+32} = rA(rA(x_{d+32} c) + rA(x_d s)); dims 64.. pass through. Slot i takes axis H iff
//     i % 3 == 1 && i < 3 * sec_h, W iff i % 3 == 2 && i < 3 * sec_w, else T ([11, 11, 10] interleaved).
//
// All reductions: per-thread fma chains over a fixed stride + fixed xor tree + fixed simdgroup order.

#include "qw4_common.h"
#include "dyn_dq.h"

// ---------------------------------------------------------------------------------------------------------
// qw4_rmsnorm. Buffers: 0 x BF16 | 1 w BF16 [w_len] | 2 y BF16 | 3 params. Grid (n_seg, rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rmsnorm(
    device const ushort*       x    [[buffer(0)]],
    device const ushort*       w    [[buffer(1)]],
    device ushort*             y    [[buffer(2)]],
    constant Qw4RmsNormParams& p    [[buffer(3)]],
    uint2                      tg   [[threadgroup_position_in_grid]],
    uint                       tid  [[thread_index_in_threadgroup]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    const uint j = tg.x;
    const uint r = tg.y;
    const uint L = p.seg_len;
    device const ushort* xin = x + ulong(r) * p.x_row_stride + ulong(j) * p.x_seg_stride;
    device ushort*       yout = y + ulong(r) * p.y_row_stride + ulong(j) * p.y_seg_stride;

    float ss = 0.0f;
    for (uint c = tid; c < L; c += 256u) {
        const float v = qw4_bf2f(xin[c]);
        ss = fma(v, v, ss);
    }
    const float total = qw4_tg_sum256(ss, red, sg, lane);
    const float mean = precise::divide(total, float(L));
    const float rs = precise::rsqrt(mean + p.eps);
    const uint wsegs = max(p.w_len / L, 1u);
    device const ushort* wseg = w + ulong(j % wsegs) * L;
    for (uint c = tid; c < L; c += 256u) {
        const float v = qw4_bf2f(xin[c]);
        const float wv = qw4_bf2f(wseg[c]);
        const float g = (p.add_one != 0u) ? (1.0f + wv) : wv;
        yout[c] = qw4_f2bf((v * rs) * g);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase K / P6k: qw4_rmsnorm_v8 — 16-byte (8 x BF16) aligned fast path of qw4_rmsnorm, 0-bit identical.
// The row segment is staged into threadgroup memory with uint4 loads, then every thread re-reads its ORIGINAL
// strided elements c = tid, tid + 256, ... (ascending) for the fma chain, so the per-thread chain and the 256-thread
// qw4_tg_sum256 tree are unchanged; the elementwise output pass is vectorised (uint4 x / w loads, uint4 y store).
// Requires: seg_len % 8 == 0, seg_len <= 4096, every x / y / w stride a multiple of 8 and 16-byte aligned views.
// Buffers / grid: as qw4_rmsnorm.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rmsnorm_v8(
    device const ushort*       x    [[buffer(0)]],
    device const ushort*       w    [[buffer(1)]],
    device ushort*             y    [[buffer(2)]],
    constant Qw4RmsNormParams& p    [[buffer(3)]],
    uint2                      tg   [[threadgroup_position_in_grid]],
    uint                       tid  [[thread_index_in_threadgroup]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]])
{
    threadgroup uint4 xs4[512];
    threadgroup float red[8];
    const uint j = tg.x;
    const uint r = tg.y;
    const uint L = p.seg_len;
    const uint L8 = L >> 3;
    device const ushort* xin = x + ulong(r) * p.x_row_stride + ulong(j) * p.x_seg_stride;
    device ushort*       yout = y + ulong(r) * p.y_row_stride + ulong(j) * p.y_seg_stride;
    device const uint4*  x4 = reinterpret_cast<device const uint4*>(xin);
    for (uint i = tid; i < L8; i += 256u) {
        xs4[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const ushort* xs = reinterpret_cast<threadgroup const ushort*>(xs4);

    float ss = 0.0f;
    for (uint c = tid; c < L; c += 256u) {
        const float v = qw4_bf2f(xs[c]);
        ss = fma(v, v, ss);
    }
    const float total = qw4_tg_sum256(ss, red, sg, lane);
    const float mean = precise::divide(total, float(L));
    const float rs = precise::rsqrt(mean + p.eps);
    const uint wsegs = max(p.w_len / L, 1u);
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(j % wsegs) * L);
    device uint4*       y4 = reinterpret_cast<device uint4*>(yout);
    for (uint i = tid; i < L8; i += 256u) {
        float xf[8];
        float wf[8];
        qw4_unpack8(xs4[i], xf);
        qw4_unpack8(w4[i], wf);
        uint o[4];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < 4u; ++q) {
            const float g0 = (p.add_one != 0u) ? (1.0f + wf[2u * q]) : wf[2u * q];
            const float g1 = (p.add_one != 0u) ? (1.0f + wf[2u * q + 1u]) : wf[2u * q + 1u];
            const uint lo = uint(qw4_f2bf((xf[2u * q] * rs) * g0));
            const uint hi = uint(qw4_f2bf((xf[2u * q + 1u] * rs) * g1));
            o[q] = lo | (hi << 16);
        }
        y4[i] = uint4(o[0], o[1], o[2], o[3]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase K / P6k: qw4_hc_down_inj_gemv — ONE launch for the HcRead W_dn (n_dn = rank rows, hc_act = 1) and W_inj
// (n_inj = hc_count rows, hc_act = 2) BF16 GEMVs. Per (row, output) arithmetic is line-for-line
// qw4_bf16_gemv_rf's aligned path (lane chunk chain c = lane, lane + 32, ... ascending, 8-element fma chain,
// qw4_simd_sum xor tree, rA, qw4_hc_act_bits) => 0-bit identical to the two bf16_gemv launches.
// Buffers: 0 x BF16 [R, x_stride] | 1 W_dn BF16 [n_dn, K] | 2 W_inj BF16 [n_inj, K] | 3 a BF16 [R, a_stride]
//          4 inj BF16 [R, inj_stride] | 5 params.   K % 8 == 0, 16-byte aligned x / W_dn / W_inj.
// Grid: (ceil((n_dn + n_inj) / 4), ceil(rows / RMAX)) x 128 threads (4 simdgroups, one output each).
// ---------------------------------------------------------------------------------------------------------
struct Qw4HcDownInjParams {
    uint rows;
    uint k;
    uint n_dn;
    uint n_inj;
    uint x_stride;
    uint a_stride;
    uint inj_stride;
    uint hc_count;
};
static_assert(sizeof(Qw4HcDownInjParams) == 32, "Qw4HcDownInjParams layout");

template <uint RMAX>
kernel void qw4_hc_down_inj_gemv(
    device const ushort*          x     [[buffer(0)]],
    device const ushort*          w_dn  [[buffer(1)]],
    device const ushort*          w_inj [[buffer(2)]],
    device ushort*                a_out [[buffer(3)]],
    device ushort*                inj_out [[buffer(4)]],
    constant Qw4HcDownInjParams&  p     [[buffer(5)]],
    uint2                         tg    [[threadgroup_position_in_grid]],
    uint                          sg    [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]])
{
    const uint n    = tg.x * 4u + sg;
    const uint row0 = tg.y * RMAX;
    if (n >= p.n_dn + p.n_inj || row0 >= p.rows) {
        return; // uniform per simdgroup
    }
    const bool  is_inj = n >= p.n_dn;
    const uint  R  = min(p.rows - row0, RMAX);
    const uint  kv = p.k >> 3;
    device const ushort* wrow = is_inj ? (w_inj + ulong(n - p.n_dn) * ulong(p.k)) : (w_dn + ulong(n) * ulong(p.k));
    float acc[RMAX];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RMAX; ++r) {
        acc[r] = 0.0f;
    }
    for (uint c = lane; c < kv; c += 32u) {
        float wf[8];
        qw4_unpack8(*reinterpret_cast<device const uint4*>(wrow + ulong(c) * 8u), wf);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RMAX; ++r) {
            if (r < R) {
                float xf[8];
                qw4_unpack8(*reinterpret_cast<device const uint4*>(x + ulong(row0 + r) * ulong(p.x_stride) +
                                                                   ulong(c) * 8u), xf);
                float a = acc[r];
                _Pragma("clang loop unroll(full)")
                for (uint e = 0u; e < 8u; ++e) {
                    a = fma(wf[e], xf[e], a);
                }
                acc[r] = a;
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RMAX; ++r) {
        if (r < R) {
            const float s = qw4_simd_sum(acc[r]);
            if (lane == (r & 31u)) {
                const ushort yb = qw4_hc_act_bits(qw4_f2bf(s), is_inj ? 2u : 1u, p.hc_count);
                if (is_inj) {
                    inj_out[ulong(row0 + r) * p.inj_stride + (n - p.n_dn)] = yb;
                } else {
                    a_out[ulong(row0 + r) * p.a_stride + n] = yb;
                }
            }
        }
    }
}

#define QW4_HC_DOWN_INJ_SIG                                                                                 \
    device const ushort*, device const ushort*, device const ushort*, device ushort*, device ushort*,      \
    constant Qw4HcDownInjParams&, uint2, uint, uint
template [[host_name("qw4_hc_down_inj_gemv_r4")]] kernel void qw4_hc_down_inj_gemv<4u>(QW4_HC_DOWN_INJ_SIG);
template [[host_name("qw4_hc_down_inj_gemv_r8")]] kernel void qw4_hc_down_inj_gemv<8u>(QW4_HC_DOWN_INJ_SIG);
#undef QW4_HC_DOWN_INJ_SIG

// ---------------------------------------------------------------------------------------------------------
// qw4_rmsnorm_gated. Buffers: 0 o BF16 [R, H*dim] | 1 z BF16 | 2 w BF16 [dim] | 3 y BF16 | 4 params.
// Grid (heads, rows) x 32 (one simdgroup per (row, head)).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rmsnorm_gated(
    device const ushort*         x    [[buffer(0)]],
    device const ushort*         z    [[buffer(1)]],
    device const ushort*         w    [[buffer(2)]],
    device ushort*               y    [[buffer(3)]],
    constant Qw4GatedNormParams& p    [[buffer(4)]],
    uint2                        tg   [[threadgroup_position_in_grid]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    const uint D = p.dim;
    device const ushort* xr = x + ulong(r) * p.x_row_stride + ulong(h) * D;
    device const ushort* zr = z + ulong(r) * p.z_row_stride + ulong(h) * D;
    device ushort*       yr = y + ulong(r) * p.y_row_stride + ulong(h) * D;
    float ss = 0.0f;
    for (uint c = lane; c < D; c += 32u) {
        const float v = qw4_bf2f(xr[c]);
        ss = fma(v, v, ss);
    }
    ss = qw4_simd_sum(ss);
    const float rs = precise::rsqrt(precise::divide(ss, float(D)) + p.eps);
    for (uint c = lane; c < D; c += 32u) {
        const float n = qw4_rA(qw4_bf2f(xr[c]) * rs);
        const float m = qw4_rA(qw4_bf2f(w[c]) * n);
        yr[c] = qw4_f2bf(m * qw4_sigmoid(qw4_bf2f(zr[c])));
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_lowrank_act. Buffers: 0 d BF16 [R, rank] | 1 a BF16 | 2 inj_raw BF16 [R, hc] | 3 inj BF16 | 4 params.
// Grid (ceil(max(rank, hc) / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_hc_lowrank_act(
    device const ushort*     d       [[buffer(0)]],
    device ushort*           a       [[buffer(1)]],
    device const ushort*     inj_raw [[buffer(2)]],
    device ushort*           inj     [[buffer(3)]],
    constant Qw4HcActParams& p       [[buffer(4)]],
    uint2                    gid     [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint r = gid.y;
    if (r >= p.rows) {
        return;
    }
    const float hc = float(p.hc_count);
    if (i < p.rank) {
        const float dv = qw4_bf2f(d[ulong(r) * p.d_stride + i]);
        const float dq = qw4_rA(precise::divide(dv, hc));
        a[ulong(r) * p.a_stride + i] = qw4_f2bf(qw4_silu(dq));
    }
    if (p.has_inj != 0u && i < p.hc_count) {
        const float raw = qw4_bf2f(inj_raw[ulong(r) * p.inj_in_stride + i]);
        const float q = qw4_rA(precise::divide(raw, hc));
        inj[ulong(r) * p.inj_out_stride + i] = qw4_f2bf(2.0f * qw4_rA(qw4_sigmoid(q)));
    }
}

// Qw4HcMixWhtParams is defined in shaders/qwen4/qw4_common.h.

// ---------------------------------------------------------------------------------------------------------
// Phase J: qw4_hc_mix_wht128 / qw4_hc_mix_tap_wht128 (IEEE-strict, 0-bit identical to qw4_hc_mix (+_tap) +
// dyn_dq_wht128_rows). Grid (D / 128, rows) x 32 (one simdgroup per (block, row), 4 elements per lane).
// Buffers (qw4_hc_mix_wht128):     0 nrm | 1 u | 2 sign_bits | 3 out | 4 xt | 5 params
// Buffers (qw4_hc_mix_tap_wht128): 0 nrm | 1 u | 2 sign_bits | 3 out | 4 tap | 5 xt | 6 params
// ---------------------------------------------------------------------------------------------------------
template <bool TAP>
inline void qw4_hc_mix_wht128_body(
    device const ushort*        nrm,
    device const ushort*        u,
    device const uint*          sign_bits,
    device ushort*              out,
    device ushort*              tap,
    device void*                xt,
    constant Qw4HcMixWhtParams& p,
    uint2                       tg,
    uint                        lane)
{
    const uint col0 = tg.x * 128u;
    const uint r = tg.y;
    if (col0 >= p.d_model || r >= p.rows) {
        return;  // uniform per simdgroup
    }
    const uint c0 = col0 + 4u * lane;
    const ulong row_w = ulong(r) * ulong(p.hc_count) * ulong(p.d_model);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < p.hc_count; ++s) {
        const ulong off = row_w + ulong(s) * ulong(p.d_model) + c0;
        const ushort4 u4 = *reinterpret_cast<device const ushort4*>(u + off);
        const ushort4 n4 = *reinterpret_cast<device const ushort4*>(nrm + off);
        const ushort uv[4] = {u4.x, u4.y, u4.z, u4.w};
        const ushort nv[4] = {n4.x, n4.y, n4.z, n4.w};
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            const float m = qw4_rA(qw4_sigmoid(qw4_bf2f(uv[i])));
            const float pv = qw4_rA(m * qw4_bf2f(nv[i]));
            acc[i] += pv;
        }
    }
    const float hc_f = float(p.hc_count);
    ushort out_u[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        out_u[i] = qw4_f2bf(precise::divide(acc[i], hc_f));
    }
    const ushort4 out4 = ushort4(out_u[0], out_u[1], out_u[2], out_u[3]);
    *reinterpret_cast<device ushort4*>(out + ulong(r) * ulong(p.d_model) + c0) = out4;
    if (TAP) {
        const uint tap_stride = (p._pad0 != 0u) ? p._pad0 : p.d_model;
        *reinterpret_cast<device ushort4*>(tap + ulong(r) * ulong(tap_stride) + c0) = out4;
    }
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), c0);
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = dq_sign_apply(qw4_bf2f(out_u[i]), (sb >> i) & 1u);
    }
    dyn_wht128_sg<false>(v, lane);
    const ulong xt_off = ulong(r) * ulong(p.d_model) + c0;
    if (p.out_bf16 != 0u) {
        *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(xt) + xt_off) =
            ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    } else {
        *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(xt) + xt_off) =
            float4(v[0], v[1], v[2], v[3]);
    }
}

kernel void qw4_hc_mix_wht128(
    device const ushort*        nrm       [[buffer(0)]],
    device const ushort*        u         [[buffer(1)]],
    device const uint*          sign_bits [[buffer(2)]],
    device ushort*              out       [[buffer(3)]],
    device void*                xt        [[buffer(4)]],
    constant Qw4HcMixWhtParams& p         [[buffer(5)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    qw4_hc_mix_wht128_body<false>(nrm, u, sign_bits, out, out, xt, p, tg, lane);
}

kernel void qw4_hc_mix_tap_wht128(
    device const ushort*        nrm       [[buffer(0)]],
    device const ushort*        u         [[buffer(1)]],
    device const uint*          sign_bits [[buffer(2)]],
    device ushort*              out       [[buffer(3)]],
    device ushort*              tap       [[buffer(4)]],
    device void*                xt        [[buffer(5)]],
    constant Qw4HcMixWhtParams& p         [[buffer(6)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    qw4_hc_mix_wht128_body<true>(nrm, u, sign_bits, out, tap, xt, p, tg, lane);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_mix. Buffers: 0 N BF16 [R, hc*D] | 1 u BF16 [R, hc*D] | 2 x_in BF16 [R, D] | 3 params.
// Grid (ceil(D / 256), rows) x 256.
// P6 AttnNext tap epilogue (qw4_hc_mix_tap; DFlash2 targets only): the same x_in bits are also stored to
// tap[r * p._pad0 (= tap_stride) + c]. Buffers: 0 N | 1 u | 2 x_in | 3 tap | 4 params. qw4_hc_mix (TAP = false)
// keeps the M3/M4 bindings and code.
// ---------------------------------------------------------------------------------------------------------
template <bool TAP>
inline void qw4_hc_mix_body(
    device const ushort*     nrm,
    device const ushort*     u,
    device ushort*           out,
    constant Qw4HcMixParams& p,
    device ushort*           tap,
    uint2                    gid)
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        const ulong o = ulong(s) * p.d_model + c;
        const float m = qw4_rA(qw4_sigmoid(qw4_bf2f(u[ulong(r) * p.u_row_stride + o])));
        const float pv = qw4_rA(m * qw4_bf2f(nrm[ulong(r) * p.n_row_stride + o]));
        acc += pv;
    }
    const ushort v = qw4_f2bf(precise::divide(acc, float(p.hc_count)));
    out[ulong(r) * p.out_stride + c] = v;
    if (TAP) {
        tap[ulong(r) * p._pad0 + c] = v;
    }
}

kernel void qw4_hc_mix(
    device const ushort*     nrm [[buffer(0)]],
    device const ushort*     u   [[buffer(1)]],
    device ushort*           out [[buffer(2)]],
    constant Qw4HcMixParams& p   [[buffer(3)]],
    uint2                    gid [[thread_position_in_grid]])
{
    qw4_hc_mix_body<false>(nrm, u, out, p, out, gid);
}

kernel void qw4_hc_mix_tap(
    device const ushort*     nrm [[buffer(0)]],
    device const ushort*     u   [[buffer(1)]],
    device ushort*           out [[buffer(2)]],
    device ushort*           tap [[buffer(3)]],
    constant Qw4HcMixParams& p   [[buffer(4)]],
    uint2                    gid [[thread_position_in_grid]])
{
    qw4_hc_mix_body<true>(nrm, u, out, p, tap, gid);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_up_mix (M4 fused HcRead tail, DYNAMO_NO_QW4_M4_HC_FUSE=1 restores qw4_bf16_gemv + qw4_hc_mix):
//   u_s = rA(W_up[s*D + d] . a[r])  -- EXACTLY the qw4_bf16_gemv dot: lane l owns the 8-element chunks
//         c = l, l + 32, .. (ascending), per-row fma chain over elements 0..7, then the qw4_simd_sum xor tree;
//   M_s = rA(sigmoid(u_s)); P_s = rA(M_s * N[r, s*D + d]); x_in[r, d] = rA((P_0 + .. + P_{hc-1}) / hc)
//         -- line-for-line qw4_hc_mix (FP32 acc from 0, ascending s, precise::divide by float(hc)).
// u never touches memory. One simdgroup owns output column d for every stream s and every row r (the row's
// activation chunk is re-read per stream from L1); after the per-row xor trees lane r finalises row r.
// Buffers: 0 a BF16 [R, a_stride] | 1 W_up BF16 [hc * D, rank] | 2 N BF16 [R, n_row_stride]
//          3 x_in BF16 [R, out_stride] | 4 params.  rank % 8 == 0 (AL: a / W_up 16-byte aligned).
// Grid: ceil(D / 8) threadgroups x 256 threads (8 simdgroups = 8 columns).
// ---------------------------------------------------------------------------------------------------------
// P6 AttnNext tap epilogue (qw4_hc_up_mix_*_tap): x_in is also stored to tap[r * p._pad0 (= tap_stride) + d]
// (identical bits). Tap buffers: 0 a | 1 W_up | 2 N | 3 x_in | 4 tap | 5 params. The plain qw4_hc_up_mix_* entry
// points (TAP = false) keep the M4 bindings and code.
template <uint RMAX, bool AL, bool TAP>
inline void qw4_hc_up_mix_body(
    device const ushort*       a,
    device const ushort*       w,
    device const ushort*       nrm,
    device ushort*             out,
    constant Qw4HcUpMixParams& p,
    device ushort*             tap,
    uint                       tg,
    uint                       sg,
    uint                       lane)
{
    const uint d = tg * 8u + sg;
    if (d >= p.d_model) {
        return; // uniform per simdgroup
    }
    const uint R  = min(p.rows, RMAX);
    const uint K  = p.rank;
    const uint kv = K >> 3;
    float xacc = 0.0f; // lane r: FP32 stream sum of row r
    for (uint s = 0u; s < p.hc_count; ++s) {
        const ulong o = ulong(s) * p.d_model + d;
        const ulong wbase = o * ulong(K);
        float acc[RMAX];
        for (uint r = 0u; r < RMAX; ++r) {
            acc[r] = 0.0f;
        }
        for (uint c = lane; c < kv; c += 32u) {
            float wf[8];
            if (AL) {
                qw4_unpack8(*reinterpret_cast<device const uint4*>(w + wbase + ulong(c) * 8u), wf);
            } else {
                for (uint e = 0u; e < 8u; ++e) {
                    wf[e] = qw4_bf2f(w[wbase + ulong(c) * 8u + e]);
                }
            }
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    device const ushort* xr = a + ulong(r) * p.a_stride + ulong(c) * 8u;
                    float xf[8];
                    if (AL) {
                        qw4_unpack8(*reinterpret_cast<device const uint4*>(xr), xf);
                    } else {
                        for (uint e = 0u; e < 8u; ++e) {
                            xf[e] = qw4_bf2f(xr[e]);
                        }
                    }
                    float t = acc[r];
                    for (uint e = 0u; e < 8u; ++e) {
                        t = fma(wf[e], xf[e], t);
                    }
                    acc[r] = t;
                }
            }
        }
        float mine = 0.0f;
        for (uint r = 0u; r < RMAX; ++r) {
            if (r < R) {
                const float sm = qw4_simd_sum(acc[r]);
                if (lane == r) {
                    mine = sm;
                }
            }
        }
        if (lane < R) {
            const float u  = qw4_rA(mine);                     // BF16 GEMV output u = rA(dot)
            const float m  = qw4_rA(qw4_sigmoid(u));
            const float pv = qw4_rA(m * qw4_bf2f(nrm[ulong(lane) * p.n_row_stride + o]));
            xacc += pv;
        }
    }
    if (lane < R) {
        const ushort v = qw4_f2bf(precise::divide(xacc, float(p.hc_count)));
        out[ulong(lane) * p.out_stride + d] = v;
        if (TAP) {
            tap[ulong(lane) * p._pad0 + d] = v;
        }
    }
}

template <uint RMAX, bool AL>
kernel void qw4_hc_up_mix(
    device const ushort*       a    [[buffer(0)]],
    device const ushort*       w    [[buffer(1)]],
    device const ushort*       nrm  [[buffer(2)]],
    device ushort*             out  [[buffer(3)]],
    constant Qw4HcUpMixParams& p    [[buffer(4)]],
    uint                       tg   [[threadgroup_position_in_grid]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]])
{
    qw4_hc_up_mix_body<RMAX, AL, false>(a, w, nrm, out, p, out, tg, sg, lane);
}

template <uint RMAX, bool AL>
kernel void qw4_hc_up_mix_tap(
    device const ushort*       a    [[buffer(0)]],
    device const ushort*       w    [[buffer(1)]],
    device const ushort*       nrm  [[buffer(2)]],
    device ushort*             out  [[buffer(3)]],
    device ushort*             tap  [[buffer(4)]],
    constant Qw4HcUpMixParams& p    [[buffer(5)]],
    uint                       tg   [[threadgroup_position_in_grid]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]])
{
    qw4_hc_up_mix_body<RMAX, AL, true>(a, w, nrm, out, p, tap, tg, sg, lane);
}

#define QW4_HC_UP_MIX_SIG                                                                                   \
    device const ushort*, device const ushort*, device const ushort*, device ushort*,                      \
    constant Qw4HcUpMixParams&, uint, uint, uint
#define QW4_HC_UP_MIX_TAP_SIG                                                                               \
    device const ushort*, device const ushort*, device const ushort*, device ushort*, device ushort*,      \
    constant Qw4HcUpMixParams&, uint, uint, uint
template [[host_name("qw4_hc_up_mix_r1")]]  kernel void qw4_hc_up_mix<1u, true>(QW4_HC_UP_MIX_SIG);
template [[host_name("qw4_hc_up_mix_r4")]]  kernel void qw4_hc_up_mix<4u, true>(QW4_HC_UP_MIX_SIG);
template [[host_name("qw4_hc_up_mix_r8")]]  kernel void qw4_hc_up_mix<8u, true>(QW4_HC_UP_MIX_SIG);
template [[host_name("qw4_hc_up_mix_r16")]] kernel void qw4_hc_up_mix<16u, true>(QW4_HC_UP_MIX_SIG);
template [[host_name("qw4_hc_up_mix_ua")]]  kernel void qw4_hc_up_mix<16u, false>(QW4_HC_UP_MIX_SIG);
template [[host_name("qw4_hc_up_mix_r1_tap")]]  kernel void qw4_hc_up_mix_tap<1u, true>(QW4_HC_UP_MIX_TAP_SIG);
template [[host_name("qw4_hc_up_mix_r4_tap")]]  kernel void qw4_hc_up_mix_tap<4u, true>(QW4_HC_UP_MIX_TAP_SIG);
template [[host_name("qw4_hc_up_mix_r8_tap")]]  kernel void qw4_hc_up_mix_tap<8u, true>(QW4_HC_UP_MIX_TAP_SIG);
template [[host_name("qw4_hc_up_mix_r16_tap")]] kernel void qw4_hc_up_mix_tap<16u, true>(QW4_HC_UP_MIX_TAP_SIG);
template [[host_name("qw4_hc_up_mix_ua_tap")]]  kernel void qw4_hc_up_mix_tap<16u, false>(QW4_HC_UP_MIX_TAP_SIG);
#undef QW4_HC_UP_MIX_TAP_SIG
#undef QW4_HC_UP_MIX_SIG

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_write. Buffers: 0 X BF16 [R, x_row_stride] (in/out) | 1 y BF16 [R, y_stride] | 2 inj BF16 | 3 params.
// Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_hc_write(
    device ushort*             hx  [[buffer(0)]],
    device const ushort*       y   [[buffer(1)]],
    device const ushort*       inj [[buffer(2)]],
    constant Qw4HcWriteParams& p   [[buffer(3)]],
    uint2                      gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    const float yv = qw4_bf2f(y[ulong(r) * p.y_stride + c]);
    for (uint s = 0u; s < p.hc_count; ++s) {
        const ulong xi = ulong(r) * p.x_row_stride + ulong(s) * p.d_model + c;
        hx[xi] = qw4_hc_write_elem(hx[xi], yv, qw4_bf2f(inj[ulong(r) * p.inj_stride + s]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_embed_hc_init. Buffers: 0 ids I32 [R] | 1 embed BF16 [vocab, D] | 2 X BF16 [R, x_row_stride] | 3 params.
// Out-of-range ids produce zeros. Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_embed_hc_init(
    device const int*        ids   [[buffer(0)]],
    device const ushort*     embed [[buffer(1)]],
    device ushort*           hx    [[buffer(2)]],
    constant Qw4EmbedParams& p     [[buffer(3)]],
    uint2                    gid   [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    const int id = ids[r];
    const ushort v = (id >= 0 && uint(id) < p.vocab) ? embed[ulong(id) * p.d_model + c] : ushort(0);
    for (uint s = 0u; s < p.hc_count; ++s) {
        hx[ulong(r) * p.x_row_stride + ulong(s) * p.d_model + c] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_rope64. Buffers: 0 x BF16 | 1 positions I32 [3, pos_stride] | 2 inv_freq F32 [32] | 3 y BF16 | 4 params.
// In-place (x == y) is allowed. Grid (heads, rows) x 64.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rope64(
    device const ushort*    x        [[buffer(0)]],
    device const int*       pos      [[buffer(1)]],
    device const float*     inv_freq [[buffer(2)]],
    device ushort*          y        [[buffer(3)]],
    constant Qw4RopeParams& p        [[buffer(4)]],
    uint2                   tg       [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    device const ushort* xr = x + ulong(r) * p.x_row_stride + ulong(h) * p.x_head_stride;
    device ushort*       yr = y + ulong(r) * p.y_row_stride + ulong(h) * p.y_head_stride;
    if (tid < QW4_ROT_PAIRS) {
        const uint i = tid;
        uint axis = 0u;
        if ((i % 3u) == 1u && i < 3u * p.sec_h) {
            axis = 1u;
        } else if ((i % 3u) == 2u && i < 3u * p.sec_w) {
            axis = 2u;
        }
        const float theta = float(pos[ulong(axis) * p.pos_stride + r]) * inv_freq[i];
        ushort y1;
        ushort y2;
        qw4_rope_pair(qw4_bf2f(xr[i]), qw4_bf2f(xr[i + QW4_ROT_PAIRS]), theta, y1, y2);
        yr[i] = y1;
        yr[i + QW4_ROT_PAIRS] = y2;
    }
    for (uint d = QW4_ROT_DIM + tid; d < p.head_dim; d += 64u) {
        yr[d] = xr[d];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_mtp_qsa_compress (M3 MTP layer). Same math and buffer ABI as qw4_qsa_compress (qw4_qsa_attn.metal) with the
// groups taken over the MTP CACHE index c (pos0 = cache index of row 0) and the compressed key roped at the
// group's first MTP position 4g + rope_offset (MTP cache row c sits at RoPE position c + 1).
// Buffers: 0 k_rows BF16 [R, k_stride] | 1 tail BF16 [4, 128] | 2 k_layernorm w BF16 [128] | 3 inv_freq F32 [32]
//   4 pool BF16 [G, 128] | 5 params. Grid (g_hi - g_lo) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_mtp_qsa_compress(
    device const ushort*             k_rows   [[buffer(0)]],
    device const ushort*             tail     [[buffer(1)]],
    device const ushort*             w        [[buffer(2)]],
    device const float*              inv_freq [[buffer(3)]],
    device ushort*                   pool     [[buffer(4)]],
    constant Qw4MtpQsaCompressParams& p       [[buffer(5)]],
    uint                             tg       [[threadgroup_position_in_grid]],
    uint                             tid      [[thread_index_in_threadgroup]],
    uint                             sg       [[simdgroup_index_in_threadgroup]],
    uint                             lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_red[4];
    threadgroup float tg_kn[QW4_QSA_DIM];
    const uint g = p.g_lo + tg;
    const uint d = tid;

    float sum = 0.0f;
    for (uint i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint c = g * QW4_QSA_RATIO + i;
        const ushort b = (c < p.pos0) ? tail[(c % QW4_QSA_RATIO) * QW4_QSA_DIM + d]
                                      : k_rows[ulong(c - p.pos0) * p.k_stride + d];
        sum += qw4_bf2f(b);
    }
    const float kbar = qw4_rA(sum * 0.25f);
    const float ss = qw4_tg_sum128(kbar * kbar, tg_red, sg, lane);
    const float rs = precise::rsqrt(precise::divide(ss, float(QW4_QSA_DIM)) + p.eps);
    tg_kn[d] = qw4_rA((kbar * rs) * (1.0f + qw4_bf2f(w[d])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* dst = pool + ulong(g) * QW4_QSA_DIM;
    if (d < QW4_ROT_PAIRS) {
        const float theta = float(g * QW4_QSA_RATIO + p.rope_offset) * inv_freq[d];
        ushort y1;
        ushort y2;
        qw4_rope_pair(tg_kn[d], tg_kn[d + QW4_ROT_PAIRS], theta, y1, y2);
        dst[d] = y1;
        dst[d + QW4_ROT_PAIRS] = y2;
    } else if (d >= QW4_ROT_DIM) {
        dst[d] = qw4_f2bf(tg_kn[d]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase I: qw4_rmsnorm_wht128 (IEEE-strict, 0-bit identical to qw4_rmsnorm + barrier + dyn_dq_wht128_rows).
// seg_len must be a multiple of 128; x / w / out 8-byte (or 16-byte for FP32 out) aligned per block.
// Buffers: 0 x BF16 | 1 w BF16 [w_len] | 2 sign_bits u32 | 3 out (FP32 or BF16) | 4 params (qw4_common.h).
// Grid (n_seg, rows) x 256.
// ---------------------------------------------------------------------------------------------------------

kernel void qw4_rmsnorm_wht128(
    device const ushort*          x         [[buffer(0)]],
    device const ushort*          w         [[buffer(1)]],
    device const uint*            sign_bits [[buffer(2)]],
    device void*                  out       [[buffer(3)]],
    constant Qw4RmsNormWhtParams& p         [[buffer(4)]],
    uint2                         tg        [[threadgroup_position_in_grid]],
    uint                          tid       [[thread_index_in_threadgroup]],
    uint                          sg        [[simdgroup_index_in_threadgroup]],
    uint                          lane      [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    const uint j = tg.x;
    const uint r = tg.y;
    if (j >= p.n_seg || r >= p.rows) {
        return;
    }
    const uint L = p.seg_len;
    device const ushort* xin = x + ulong(r) * p.x_row_stride + ulong(j) * p.x_seg_stride;

    float ss = 0.0f;
    for (uint c = tid; c < L; c += 256u) {
        const float v = qw4_bf2f(xin[c]);
        ss = fma(v, v, ss);
    }
    const float total = qw4_tg_sum256(ss, red, sg, lane);
    const float mean = precise::divide(total, float(L));
    const float rs = precise::rsqrt(mean + p.eps);

    const uint wsegs = max(p.w_len / L, 1u);
    device const ushort* wseg = w + ulong(j % wsegs) * L;
    const uint nblk = L / 128u;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const bool out_bf16 = (p.flags & 1u) != 0u;

    for (uint b = sg; b < nblk; b += 8u) {
        const uint off_in = b * 128u + 4u * lane;
        const uint col0 = j * L + off_in;
        const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, col0);
        const ushort4 x4 = *reinterpret_cast<device const ushort4*>(xin + off_in);
        const ushort4 w4 = *reinterpret_cast<device const ushort4*>(wseg + off_in);
        const ushort xv[4] = {x4.x, x4.y, x4.z, x4.w};
        const ushort wv[4] = {w4.x, w4.y, w4.z, w4.w};
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            const float xf = qw4_bf2f(xv[i]);
            const float wf = qw4_bf2f(wv[i]);
            const float g = (p.add_one != 0u) ? (1.0f + wf) : wf;
            const float yv = qw4_rA((xf * rs) * g);
            v[i] = dq_sign_apply(yv, (sb >> i) & 1u);
        }
        dyn_wht128_sg<false>(v, lane);
        const ulong out_off = ulong(r) * ulong(p.y_row_stride) + ulong(j) * ulong(p.y_seg_stride) + off_in;
        if (out_bf16) {
            *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(out) + out_off) =
                ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
        } else {
            *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(out) + out_off) =
                float4(v[0], v[1], v[2], v[3]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase L: Fused MTP embedding gather + RMSNorm (`qw4_mtp_embed_norm`, 0-bit identical to
// qw4_embed_hc_init(hc=1) + qw4_rmsnorm(add_one=1)).
// Buffers: 0 ids I32 [R] | 1 embed BF16 [V, D] | 2 w BF16 [D] | 3 out BF16 [R, D] | 4 params.
// Grid (1, rows, 1) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
struct Qw4MtpEmbedNormParams {
    uint  rows;
    uint  d_model;
    uint  vocab;
    uint  add_one;
    float eps;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};
static_assert(sizeof(Qw4MtpEmbedNormParams) == 32, "Qw4MtpEmbedNormParams layout");

kernel void qw4_mtp_embed_norm(
    device const int*              ids   [[buffer(0)]],
    device const ushort*           embed [[buffer(1)]],
    device const ushort*           w     [[buffer(2)]],
    device ushort*                 out   [[buffer(3)]],
    constant Qw4MtpEmbedNormParams& p    [[buffer(4)]],
    uint2                          tg    [[threadgroup_position_in_grid]],
    uint                           tid   [[thread_index_in_threadgroup]],
    uint                           sg    [[simdgroup_index_in_threadgroup]],
    uint                           lane  [[thread_index_in_simdgroup]])
{
    threadgroup uint4 xs4[512];
    threadgroup float red[8];
    const uint r = tg.y;
    if (r >= p.rows) {
        return;
    }
    const uint L = p.d_model;
    const int id = ids[r];
    const bool valid = (id >= 0 && uint(id) < p.vocab);
    device const ushort* src = valid ? (embed + ulong(id) * L) : embed;
    device ushort* dst = out + ulong(r) * L;

    if (L <= 4096u && (L & 7u) == 0u) {
        const uint L8 = L >> 3;
        device const uint4* e4 = reinterpret_cast<device const uint4*>(src);
        for (uint i = tid; i < L8; i += 256u) {
            xs4[i] = valid ? e4[i] : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const ushort* xs = reinterpret_cast<threadgroup const ushort*>(xs4);
        float ss = 0.0f;
        for (uint c = tid; c < L; c += 256u) {
            const float v = qw4_bf2f(xs[c]);
            ss = fma(v, v, ss);
        }
        const float total = qw4_tg_sum256(ss, red, sg, lane);
        const float rs = precise::rsqrt(precise::divide(total, float(L)) + p.eps);
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w);
        device uint4* y4 = reinterpret_cast<device uint4*>(dst);
        for (uint i = tid; i < L8; i += 256u) {
            float xf[8];
            float wf[8];
            qw4_unpack8(xs4[i], xf);
            qw4_unpack8(w4[i], wf);
            uint o[4];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < 4u; ++q) {
                const float g0 = (p.add_one != 0u) ? (1.0f + wf[2u * q]) : wf[2u * q];
                const float g1 = (p.add_one != 0u) ? (1.0f + wf[2u * q + 1u]) : wf[2u * q + 1u];
                const uint lo = uint(qw4_f2bf((xf[2u * q] * rs) * g0));
                const uint hi = uint(qw4_f2bf((xf[2u * q + 1u] * rs) * g1));
                o[q] = lo | (hi << 16);
            }
            y4[i] = uint4(o[0], o[1], o[2], o[3]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint c = tid; c < L; c += 256u) {
        const float v = valid ? qw4_bf2f(src[c]) : 0.0f;
        ss = fma(v, v, ss);
    }
    const float total = qw4_tg_sum256(ss, red, sg, lane);
    const float rs = precise::rsqrt(precise::divide(total, float(L)) + p.eps);
    for (uint c = tid; c < L; c += 256u) {
        const float v = valid ? qw4_bf2f(src[c]) : 0.0f;
        const float g = (p.add_one != 0u) ? (1.0f + qw4_bf2f(w[c])) : qw4_bf2f(w[c]);
        dst[c] = qw4_f2bf((v * rs) * g);
    }
}

// Pure-compute 16-byte copy replacing small DispatchToBlit -> copy_buffer -> BlitToDispatch flushes.
struct Qw4CopyU4Params {
    uint count_u4;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};
static_assert(sizeof(Qw4CopyU4Params) == 16, "Qw4CopyU4Params layout");

kernel void qw4_copy_u4(
    device const uint4*      src [[buffer(0)]],
    device uint4*            dst [[buffer(1)]],
    constant Qw4CopyU4Params& p  [[buffer(2)]],
    uint                     gid [[thread_position_in_grid]])
{
    if (gid < p.count_u4) {
        dst[gid] = src[gid];
    }
}


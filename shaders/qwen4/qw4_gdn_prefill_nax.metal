// shaders/qwen4/qw4_gdn_prefill_nax.metal — Qwen4 M3.1 chunked Gated DeltaNet prefill on the M5 NAX,
// compiled -ffast-math by file name (every transcendental / norm below is `precise::`).
//
// Contract §4.3 / §4.5 (chunk C = 64 on the ABSOLUTE grid; padded rows q = k = v = 0, g = beta = 0):
//   khat = l2norm(k), qhat = l2norm(q) * 128^-0.5 (eps inside rsqrt); gamma_i = sum_{u <= i} g_u (in-chunk)
//   Gamma_ij = exp(gamma_i - gamma_j) (j <= i, masked BEFORE exp)
//   L = -strictlower(diag(beta) Khat Khat^T . Gamma),  T = (I - L)^-1 by forward substitution (L + I form)
//   U = T diag(beta) V,  W = T diag(beta e^gamma) Khat,  Aqk = (Qhat Khat^T) . Gamma (diag included)
//   Q' = diag(e^gamma) Qhat,  K' = diag(e^(gamma_63 - gamma)) Khat
//   per chunk (sequential):  V_new = U - W S;  O = Q' S + Aqk V_new;  S <- e^gamma_63 S + K'^T V_new
//
// NAX numerics (contract §0.5 / §4.5): every matrix product runs as `matmul2d<bfloat, bfloat, float>` on
// SPLIT-PRECISION operands X = X_hi + X_lo (both BF16, RNE): A.B ~= A_hi B_hi + A_hi B_lo + A_lo B_hi
// (3 NAX passes, FP32 accumulate; relative error ~2^-16 instead of BF16's 2^-8). Exact-BF16 operands (V)
// need only the hi pass of the other factor split (2 passes). The recurrent state S is held in FP32 inside a
// cooperative tensor for the whole call and stored FP32; its hi/lo split only feeds the NAX.
// Forward substitution and gates stay FP32 SIMT.
//
// Grid determinism: every per-chunk computation depends only on (chunk inputs, incoming FP32 state), never
// on the call length or chunk index, so [0, 128) in one call == [0, 64) + resumed [64, 128) bitwise.
//
// Kernels:
//   qw4_gdn_prefill_nax_norm  grid ceil(t_pad * (2 Hk + Hv) / 4) x 128 : khat / qhat split planes, padded V
//   qw4_gdn_prefill_nax_prep  grid (n_chunks, Hv) x PREP_THREADS (256) : per-(chunk, v head) WY/UT records
//   qw4_gdn_prefill_nax_scan  grid (128 / SW, Hv) x SCAN_THREADS (128) : sequential chunk scan per SW-col slice
//   qw4_gdn_prefill_nax_prep_p6m  drop-in prep variant: single BF16 hi pass for KK / QK / U / W (6 vs 16 NAX
//                             passes), everything feeding the FP32 state path otherwise as in _prep
//   qw4_gdn_prefill_nax_prep_p6n / _scan_p6n  P6N 16 KiB drop-ins, 0-bit identical to _prep / _scan
//   qw4_gdn_prefill_nax_prep_p6r / _scan_p6r  P6R guarded-FP16 mixed precision (own record layout; see the P6R
//                             block at the end of this file): prep 11 -> 5 NAX passes, scan 12 -> 6
// Workspace (bytes): khi | klo | qhi | qlo [t_pad, Hk, 128] BF16 | vpad [t_pad, Hv, 128] BF16
//                    | records [n_chunks, Hv] x QW4_NAX_GDN_REC_BYTES (256-B aligned)

#include "qw4_nax_common.h"

using namespace mpp::tensor_ops;

constant constexpr float kQw4GdnL2Eps  = 1e-6f;
constant constexpr float kQw4GdnQScale = 0.08838834764831845f; // 128^-0.5
constant constexpr uint  kQw4GdnC      = QW4_NAX_GDN_C;
constexpr constant uint  kQw4PrepT     = QW4_NAX_GDN_PREP_THREADS;      // prep threads per threadgroup
constexpr constant int   kQw4PrepSG    = int(QW4_NAX_GDN_PREP_THREADS / 32u);
constexpr constant uint  kQw4PrepTr    = 4096u / QW4_NAX_GDN_PREP_THREADS; // 64 x 64 elements per thread
constexpr constant int   kQw4ScanSG    = int(QW4_NAX_GDN_SCAN_THREADS / 32u);

struct Qw4GdnPlanes {
    device bfloat* khi;
    device bfloat* klo;
    device bfloat* qhi;
    device bfloat* qlo;
    device bfloat* vpad;
    device uchar*  rec;
};

static inline Qw4GdnPlanes qw4_gdn_planes(device uchar* ws, constant Qw4NaxGdnParams& p) {
    const ulong kq = ulong(p.t_pad) * p.hk * QW4_GDN_DK * 2u;
    const ulong vb = ulong(p.t_pad) * p.hv * QW4_GDN_DV * 2u;
    Qw4GdnPlanes P;
    P.khi  = reinterpret_cast<device bfloat*>(ws);
    P.klo  = reinterpret_cast<device bfloat*>(ws + kq);
    P.qhi  = reinterpret_cast<device bfloat*>(ws + 2u * kq);
    P.qlo  = reinterpret_cast<device bfloat*>(ws + 3u * kq);
    P.vpad = reinterpret_cast<device bfloat*>(ws + 4u * kq);
    P.rec  = ws + ((4u * kq + vb + 255u) & ~ulong(255u));
    return P;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_norm. Buffers: 0 qkv BF16 [tokens, qkv_stride] | 1 workspace | 2 params.
// One simdgroup per (token t < t_pad, unit u): u < Hk -> k head, u < 2 Hk -> q head, else v head u - 2 Hk.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_prefill_nax_norm(
    device const ushort*      qkv  [[buffer(0)]],
    device uchar*             ws   [[buffer(1)]],
    constant Qw4NaxGdnParams& p    [[buffer(2)]],
    uint                      tg   [[threadgroup_position_in_grid]],
    uint                      sg   [[simdgroup_index_in_threadgroup]],
    uint                      lane [[thread_index_in_simdgroup]])
{
    const uint units = 2u * p.hk + p.hv;
    const uint gid   = tg * 4u + sg;
    if (gid >= p.t_pad * units) {
        return;
    }
    const uint t = gid / units;
    const uint u = gid % units;
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    const bool valid = t < p.tokens;
    const uint d0 = lane * 4u;

    uint2 raw = uint2(0u);
    if (u < 2u * p.hk) {
        const bool isq = u >= p.hk;
        const uint hh  = isq ? (u - p.hk) : u;
        const uint off = (isq ? 0u : p.hk * QW4_GDN_DK) + hh * QW4_GDN_DK + d0; // q | k | v channel order
        if (valid) {
            raw = *reinterpret_cast<device const uint2*>(qkv + ulong(t) * p.qkv_stride + off);
        }
        float x[4];
        qw4_unpack4(raw, x);
        float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
        ss = simd_sum(ss);
        const float rs = precise::rsqrt(ss + kQw4GdnL2Eps);
        const ulong po = (ulong(t) * p.hk + hh) * QW4_GDN_DK + d0;
        device bfloat* hi = isq ? P.qhi : P.khi;
        device bfloat* lo = isq ? P.qlo : P.klo;
        for (uint i = 0u; i < 4u; ++i) {
            const float v = isq ? ((x[i] * rs) * kQw4GdnQScale) : (x[i] * rs);
            bfloat bh;
            bfloat bl;
            qw4_nax_split(valid ? v : 0.0f, bh, bl);
            hi[po + i] = bh;
            lo[po + i] = bl;
        }
    } else {
        const uint j = u - 2u * p.hk;
        if (valid) {
            raw = *reinterpret_cast<device const uint2*>(qkv + ulong(t) * p.qkv_stride + 2u * p.hk * QW4_GDN_DK +
                                                         j * QW4_GDN_DV + d0);
        }
        *reinterpret_cast<device uint2*>(P.vpad + (ulong(t) * p.hv + j) * QW4_GDN_DV + d0) = raw;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_prep. Buffers: 0 beta F32 [tokens, Hv] | 1 g F32 [tokens, Hv] | 2 workspace | 3 params.
// Grid (n_chunks, Hv) x QW4_NAX_GDN_PREP_THREADS (8 simdgroups: twice the latency hiding per threadgroup-memory
// footprint of 4; measured 457 -> 351 us at T = 1024, Hv = 32).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_prefill_nax_prep(
    device const float*       beta [[buffer(0)]],
    device const float*       g    [[buffer(1)]],
    device uchar*             ws   [[buffer(2)]],
    constant Qw4NaxGdnParams& p    [[buffer(3)]],
    uint2                     tg   [[threadgroup_position_in_grid]],
    uint                      tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tg_L[kQw4GdnC * kQw4GdnC];   // L (FP32) -> T in place, later the T-operand hi | lo tiles
    threadgroup float tg_X[3u * 16u * 16u];         // off-diagonal forward-substitution scratch
    threadgroup float tg_beta[kQw4GdnC];
    threadgroup float tg_gam[kQw4GdnC];
    threadgroup float tg_eq[kQw4GdnC];              // e^gamma_i
    threadgroup float tg_ek[kQw4GdnC];              // e^(gamma_63 - gamma_i)

    const uint c  = tg.x;
    const uint j  = tg.y;
    const uint hk = j / max(p.hv / p.hk, 1u);
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
    device float* gam_out = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_GAM);

    // 1. beta, gamma (parallel loads, then one sequential in-chunk cumsum in a fixed order).
    if (tid < kQw4GdnC) {
        const uint t = c * kQw4GdnC + tid;
        tg_beta[tid] = (t < p.tokens) ? beta[ulong(t) * p.hv + j] : 0.0f;
        tg_gam[tid]  = (t < p.tokens) ? g[ulong(t) * p.hv + j] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < kQw4GdnC; ++i) {
            acc += tg_gam[i];
            tg_gam[i] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kQw4GdnC) {
        gam_out[tid] = tg_gam[tid];
        tg_eq[tid] = precise::exp(tg_gam[tid]);
        tg_ek[tid] = precise::exp(tg_gam[kQw4GdnC - 1u] - tg_gam[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Plane views of this chunk (rows = tokens).
    const ulong kq_row = ulong(p.hk) * QW4_GDN_DK;
    const ulong kq0    = (ulong(c) * kQw4GdnC * p.hk + hk) * QW4_GDN_DK;
    using tdev = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    tdev tKhi(P.khi + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});
    tdev tKlo(P.klo + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});
    tdev tQhi(P.qhi + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});
    tdev tQlo(P.qlo + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});

    // 2. Q' = e^gamma Qhat, K' = e^(gamma_63 - gamma) Khat (split planes into the record).
    {
        device bfloat* qp_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_HI);
        device bfloat* qp_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_LO);
        device bfloat* kp_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_HI);
        device bfloat* kp_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_LO);
        // 4 consecutive d per thread-iteration (8-byte vector loads / stores of every plane).
        for (uint e4 = tid; e4 < kQw4GdnC * QW4_GDN_DK / 4u; e4 += kQw4PrepT) {
            const uint i = e4 / (QW4_GDN_DK / 4u);
            const uint e = e4 * 4u;
            const ulong pi = kq0 + ulong(i) * kq_row + (e % QW4_GDN_DK);
            float qh[4];
            float ql[4];
            float kh[4];
            float kl[4];
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qhi + pi), qh);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qlo + pi), ql);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.khi + pi), kh);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.klo + pi), kl);
            const float eq = tg_eq[i];
            const float ek = tg_ek[i];
            ushort qa[4];
            ushort qb[4];
            ushort ka[4];
            ushort kb[4];
            for (uint q = 0u; q < 4u; ++q) {
                bfloat a;
                bfloat b;
                qw4_nax_split((qh[q] + ql[q]) * eq, a, b);
                qa[q] = as_type<ushort>(a);
                qb[q] = as_type<ushort>(b);
                qw4_nax_split((kh[q] + kl[q]) * ek, a, b);
                ka[q] = as_type<ushort>(a);
                kb[q] = as_type<ushort>(b);
            }
            *reinterpret_cast<device uint2*>(qp_hi + e) = uint2(uint(qa[0]) | (uint(qa[1]) << 16), uint(qa[2]) | (uint(qa[3]) << 16));
            *reinterpret_cast<device uint2*>(qp_lo + e) = uint2(uint(qb[0]) | (uint(qb[1]) << 16), uint(qb[2]) | (uint(qb[3]) << 16));
            *reinterpret_cast<device uint2*>(kp_hi + e) = uint2(uint(ka[0]) | (uint(ka[1]) << 16), uint(ka[2]) | (uint(ka[3]) << 16));
            *reinterpret_cast<device uint2*>(kp_lo + e) = uint2(uint(kb[0]) | (uint(kb[1]) << 16), uint(kb[2]) | (uint(kb[3]) << 16));
        }
    }

    // 3. KK = Khat Khat^T and QK = Qhat Khat^T (split precision, 3 passes each) -> L (TG) and Aqk (record).
    {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<kQw4PrepSG>> op;
        auto kk = op.template get_destination_cooperative_tensor<tdev, tdev, float>();
        auto qk = op.template get_destination_cooperative_tensor<tdev, tdev, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
            if (kk.is_valid_element(i)) {
                kk[i] = 0.0f;
                qk[i] = 0.0f;
            }
        }
        op.run(tKhi, tKhi, kk);
        op.run(tKhi, tKlo, kk);
        op.run(tKlo, tKhi, kk);
        op.run(tQhi, tKhi, qk);
        op.run(tQhi, tKlo, qk);
        op.run(tQlo, tKhi, qk);
        auto ah = op.template get_destination_cooperative_tensor<tdev, tdev, bfloat>();
        auto al = op.template get_destination_cooperative_tensor<tdev, tdev, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
            if (!kk.is_valid_element(i)) {
                continue;
            }
            const auto cc = kk.get_multidimensional_index(i);
            const uint jj = uint(cc[0]);
            const uint ii = uint(cc[1]);
            const bool low = jj <= ii;
            const float dec = low ? precise::exp(tg_gam[ii] - tg_gam[jj]) : 0.0f;
            tg_L[ii * kQw4GdnC + jj] = (jj < ii) ? -((kk[i] * tg_beta[ii]) * dec) : 0.0f;
            bfloat h;
            bfloat l;
            qw4_nax_split(low ? qk[i] * dec : 0.0f, h, l);
            ah[i] = h;
            al[i] = l;
        }
        using trec = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;
        trec tAh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_HI), extents<int, 64, 64>(), array<int, 2>{1, 64});
        trec tAl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_LO), extents<int, 64, 64>(), array<int, 2>{1, 64});
        ah.store(tAh);
        al.store(tAl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. T = (I - L)^-1 (i.e. T = I + L T), in place, by 4 x 16 blocks (fixed FP32 order, grid independent):
    //    (i)  diagonal blocks T_bb = (I - L_bb)^-1: simdgroup b, lane l < 16 owns column l in registers
    //         (column recurrence T[r][l] = sum_{m < r} L[r][m] T[m][l], T[l][l] = 1) — no threadgroup barriers;
    //    (ii) block rows a = 1..3: X_ab = sum_{c = b}^{a - 1} L_ac T_cb, then T_ab = T_aa X_ab (b < a).
    if ((tid >> 5) < 4u) {
        const uint b = tid >> 5;
        const uint l = tid & 31u;
        threadgroup const float* Lb = tg_L + (16u * b) * kQw4GdnC + 16u * b;
        float col[16];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 16u; ++r) {
            float acc = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint m = 0u; m < r; ++m) {
                acc = fma(Lb[r * kQw4GdnC + m], col[m], acc);
            }
            col[r] = (r > l) ? acc : ((r == l) ? 1.0f : 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (l < 16u) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 16u; ++r) {
                tg_L[(16u * b + r) * kQw4GdnC + 16u * b + l] = col[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = 1u; a < 4u; ++a) {
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b   = e >> 8;
            const uint row = 16u * a + ((e >> 4) & 15u);
            const uint cj  = 16u * b + (e & 15u);
            float acc = 0.0f;
            for (uint m = 16u * b; m < 16u * a; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + m], tg_L[m * kQw4GdnC + cj], acc);
            }
            tg_X[e] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b = e >> 8;
            const uint r = (e >> 4) & 15u;
            const uint q = e & 15u;
            const uint row = 16u * a + r;
            float acc = 0.0f;
            for (uint m = 0u; m <= r; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + 16u * a + m], tg_X[(b << 8) + (m << 4) + q], acc);
            }
            tg_L[row * kQw4GdnC + 16u * b + q] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. T = L + I into registers (thread owns elements e = tid + kQw4PrepT s), then reuse tg_L for operand tiles.
    float Treg[kQw4PrepTr];
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        const uint i = e >> 6;
        const uint jj = e & 63u;
        Treg[s] = (i == jj) ? 1.0f : ((jj < i) ? tg_L[e] : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* t_hi = reinterpret_cast<threadgroup bfloat*>(tg_L);
    threadgroup bfloat* t_lo = t_hi + kQw4GdnC * kQw4GdnC;
    using ttg = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ttg tThi(t_hi, extents<int, 64, 64>(), array<int, 2>{1, 64});
    ttg tTlo(t_lo, extents<int, 64, 64>(), array<int, 2>{1, 64});
    constexpr auto desc_n = matmul2d_descriptor(64, 64, 64, false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_n, execution_simdgroups<kQw4PrepSG>> op_n;
    using tdev_n = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;

    // 6. U = (T diag(beta)) V   (V exact BF16: 2 passes), two 64-column halves.
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        bfloat a;
        bfloat b;
        qw4_nax_split(Treg[s] * tg_beta[e & 63u], a, b);
        t_hi[e] = a;
        t_lo[e] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const ulong v_row = ulong(p.hv) * QW4_GDN_DV;
        device bfloat* v0 = P.vpad + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV;
        device float* U = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_U);
        for (uint nh = 0u; nh < 2u; ++nh) {
            tdev_n tV(v0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(v_row)});
            auto ct = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    ct[i] = 0.0f;
                }
            }
            op_n.run(tThi, tV, ct);
            op_n.run(tTlo, tV, ct);
            tensor<device float, extents<int, 64, 64>, tensor_inline> tU(U + nh * 64u, extents<int, 64, 64>(),
                                                                         array<int, 2>{1, int(QW4_GDN_DV)});
            ct.store(tU);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. W = (T diag(beta e^gamma)) Khat   (3 passes), split into the record.
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        const uint jj = e & 63u;
        bfloat a;
        bfloat b;
        qw4_nax_split(Treg[s] * (tg_beta[jj] * tg_eq[jj]), a, b);
        t_hi[e] = a;
        t_lo[e] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        device bfloat* w_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_HI);
        device bfloat* w_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_LO);
        for (uint nh = 0u; nh < 2u; ++nh) {
            tdev_n tKh(P.khi + kq0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(kq_row)});
            tdev_n tKl(P.klo + kq0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(kq_row)});
            auto ct = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    ct[i] = 0.0f;
                }
            }
            op_n.run(tThi, tKh, ct);
            op_n.run(tThi, tKl, ct);
            op_n.run(tTlo, tKh, ct);
            auto ch = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, bfloat>();
            auto cl = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    bfloat a;
                    bfloat b;
                    qw4_nax_split(ct[i], a, b);
                    ch[i] = a;
                    cl[i] = b;
                }
            }
            tdev_n tWh(w_hi + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(QW4_GDN_DK)});
            tdev_n tWl(w_lo + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(QW4_GDN_DK)});
            ch.store(tWh);
            cl.store(tWl);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_scan. Buffers: 0 workspace | 1 state_in F32 [Hv, 128, 128] | 2 state_out F32
//   (may alias state_in: each threadgroup reads / writes only its own SW-column slice) | 3 out BF16 [T, Hv, 128]
//   | 4 params. Grid (128 / QW4_NAX_GDN_SW, Hv) x QW4_NAX_GDN_SCAN_THREADS (4 simdgroups; 8 and SW = 16 both
//   measured slower).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_prefill_nax_scan(
    device uchar*             ws        [[buffer(0)]],
    device float*             state_in  [[buffer(1)]],
    device float*             state_out [[buffer(2)]],
    device ushort*            out       [[buffer(3)]],
    constant Qw4NaxGdnParams& p         [[buffer(4)]],
    uint2                     tg        [[threadgroup_position_in_grid]])
{
    constexpr int SW = int(QW4_NAX_GDN_SW);
    threadgroup bfloat s_hi[QW4_GDN_DK * SW];
    threadgroup bfloat s_lo[QW4_GDN_DK * SW];
    threadgroup bfloat n_hi[kQw4GdnC * SW];
    threadgroup bfloat n_lo[kQw4GdnC * SW];

    const uint slice = tg.x;
    const uint j     = tg.y;
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV + slice * uint(SW);

    using t_s   = tensor<threadgroup bfloat, extents<int, SW, 128>, tensor_inline>;   // S [128 k x SW v]
    using t_n   = tensor<threadgroup bfloat, extents<int, SW, 64>, tensor_inline>;    // V_new [64 x SW]
    using t_r128 = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;       // [64 x 128] record
    using t_r64  = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;        // [64 x 64] record
    t_s tShi(s_hi, extents<int, SW, 128>(), array<int, 2>{1, SW});
    t_s tSlo(s_lo, extents<int, SW, 128>(), array<int, 2>{1, SW});
    t_n tNhi(n_hi, extents<int, SW, 64>(), array<int, 2>{1, SW});
    t_n tNlo(n_lo, extents<int, SW, 64>(), array<int, 2>{1, SW});

    // S master copy: FP32 cooperative tensor of the K'^T V_new product ([128 x SW]).
    constexpr auto desc_s = matmul2d_descriptor(128, SW, 64, true, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_s, execution_simdgroups<kQw4ScanSG>> op_s;
    // [64 x SW] products (W S, Q' S, Aqk V_new): one dynamic-K op so they share a destination layout.
    constexpr auto desc_o = matmul2d_descriptor(64, SW, static_cast<int>(dynamic_extent), false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o, execution_simdgroups<kQw4ScanSG>> op_o;

    auto S = op_s.template get_destination_cooperative_tensor<t_r128, t_n, float>();
    {
        tensor<device float, extents<int, SW, 128>, tensor_inline> tS0(state_in + sbase, extents<int, SW, 128>(),
                                                                       array<int, 2>{1, int(QW4_GDN_DV)});
        S.load(tS0);
    }
    auto Sh = op_s.template get_destination_cooperative_tensor<t_r128, t_n, bfloat>();
    auto Sl = op_s.template get_destination_cooperative_tensor<t_r128, t_n, bfloat>();

    for (uint c = p.chunk0; c < p.n_chunks; ++c) {
        device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
        t_r128 tWh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tWl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tQh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tQl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r64  tAh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_HI), extents<int, 64, 64>(), array<int, 2>{1, 64});
        t_r64  tAl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_LO), extents<int, 64, 64>(), array<int, 2>{1, 64});
        device const float* U = reinterpret_cast<device const float*>(rec + QW4_NAX_GDN_U);
        const float glast = reinterpret_cast<device const float*>(rec + QW4_NAX_GDN_GAM)[kQw4GdnC - 1u];

        // (a) S -> split operand tiles.
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            if (S.is_valid_element(i)) {
                bfloat a;
                bfloat b;
                qw4_nax_split(S[i], a, b);
                Sh[i] = a;
                Sl[i] = b;
            }
        }
        Sh.store(tShi);
        Sl.store(tSlo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (b) V_new = U - W S.
        auto d1 = op_o.template get_destination_cooperative_tensor<t_r128, t_s, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
            d1[i] = 0.0f;
        }
        op_o.run(tWh, tShi, d1);
        op_o.run(tWh, tSlo, d1);
        op_o.run(tWl, tShi, d1);
        auto nh = op_o.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
        auto nl = op_o.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
            if (d1.is_valid_element(i)) {
                const auto cc = d1.get_multidimensional_index(i);
                const float vn = U[uint(cc[1]) * QW4_GDN_DV + slice * uint(SW) + uint(cc[0])] - d1[i];
                bfloat a;
                bfloat b;
                qw4_nax_split(vn, a, b);
                nh[i] = a;
                nl[i] = b;
            }
        }
        nh.store(tNhi);
        nl.store(tNlo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (c) O = Q' S + Aqk V_new  -> out (valid rows only).
        auto o = op_o.template get_destination_cooperative_tensor<t_r128, t_s, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o.get_capacity(); ++i) {
            o[i] = 0.0f;
        }
        op_o.run(tQh, tShi, o);
        op_o.run(tQh, tSlo, o);
        op_o.run(tQl, tShi, o);
        op_o.run(tAh, tNhi, o);
        op_o.run(tAh, tNlo, o);
        op_o.run(tAl, tNhi, o);
        if ((c + 1u) * kQw4GdnC <= p.tokens) {
            auto ob = op_o.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (o.is_valid_element(i)) {
                    ob[i] = qw4_nax_bf(o[i]);
                }
            }
            tensor<device bfloat, extents<int, SW, 64>, tensor_inline> tO(
                reinterpret_cast<device bfloat*>(out) + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV + slice * uint(SW),
                extents<int, SW, 64>(), array<int, 2>{1, int(p.hv * QW4_GDN_DV)});
            ob.store(tO);
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (!o.is_valid_element(i)) {
                    continue;
                }
                const auto cc = o.get_multidimensional_index(i);
                const uint t = c * kQw4GdnC + uint(cc[1]);
                if (t < p.tokens) {
                    out[(ulong(t) * p.hv + j) * QW4_GDN_DV + slice * uint(SW) + uint(cc[0])] = qw4_f2bf(o[i]);
                }
            }
        }

        // (d) S <- e^gamma_63 S + K'^T V_new.
        const float sdec = precise::exp(glast);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            S[i] *= sdec;
        }
        op_s.run(tKh, tNhi, S);
        op_s.run(tKh, tNlo, S);
        op_s.run(tKl, tNhi, S);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<device float, extents<int, SW, 128>, tensor_inline> tS1(state_out + sbase, extents<int, SW, 128>(),
                                                                   array<int, 2>{1, int(QW4_GDN_DV)});
    S.store(tS1);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_prep_p6m (P6M_GDN_PREP). Drop-in for qw4_gdn_prefill_nax_prep: identical buffers
// (0 beta | 1 g | 2 workspace | 3 params), grid (n_chunks, Hv) x QW4_NAX_GDN_PREP_THREADS and record layout, so
// qw4_gdn_prefill_nax_norm / _scan run unchanged around it.
//
// Precision split (the P6L all-BF16 GDN lost KL21 in the recurrent scan, so the scan inputs that touch the
// FP32 state stay split precision):
//   * FP32 / split, unchanged : beta, gamma cumsum, e^gamma, e^(gamma_63 - gamma); Q' and K' from the full
//     (hi + lo) Qhat / Khat into split QP / KP planes; T = (I - L)^-1 forward substitution in FP32; the record
//     planes A, W keep their hi | lo split of the FP32 product (FP32 decay applied before the split).
//   * single BF16 hi pass     : KK = Khat_hi Khat_hi^T, QK = Qhat_hi Khat_hi^T, U = rA(T diag(beta)) V,
//     W = rA(T diag(beta e^gamma)) Khat_hi — 6 NAX passes (2 x 64x64x128 + 4 x 64x64x64) instead of 16.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_prefill_nax_prep_p6m(
    device const float*       beta [[buffer(0)]],
    device const float*       g    [[buffer(1)]],
    device uchar*             ws   [[buffer(2)]],
    constant Qw4NaxGdnParams& p    [[buffer(3)]],
    uint2                     tg   [[threadgroup_position_in_grid]],
    uint                      tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tg_L[kQw4GdnC * kQw4GdnC];   // L (FP32) -> T in place, later the BF16 T-operand tile
    threadgroup float tg_X[3u * 16u * 16u];         // off-diagonal forward-substitution scratch
    threadgroup float tg_beta[kQw4GdnC];
    threadgroup float tg_gam[kQw4GdnC];
    threadgroup float tg_eq[kQw4GdnC];              // e^gamma_i
    threadgroup float tg_ek[kQw4GdnC];              // e^(gamma_63 - gamma_i)

    const uint c  = tg.x;
    const uint j  = tg.y;
    const uint hk = j / max(p.hv / p.hk, 1u);
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
    device float* gam_out = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_GAM);

    // 1. beta, gamma (parallel loads, then one sequential in-chunk cumsum in a fixed order).
    if (tid < kQw4GdnC) {
        const uint t = c * kQw4GdnC + tid;
        tg_beta[tid] = (t < p.tokens) ? beta[ulong(t) * p.hv + j] : 0.0f;
        tg_gam[tid]  = (t < p.tokens) ? g[ulong(t) * p.hv + j] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < kQw4GdnC; ++i) {
            acc += tg_gam[i];
            tg_gam[i] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kQw4GdnC) {
        gam_out[tid] = tg_gam[tid];
        tg_eq[tid] = precise::exp(tg_gam[tid]);
        tg_ek[tid] = precise::exp(tg_gam[kQw4GdnC - 1u] - tg_gam[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Plane views of this chunk (rows = tokens).
    const ulong kq_row = ulong(p.hk) * QW4_GDN_DK;
    const ulong kq0    = (ulong(c) * kQw4GdnC * p.hk + hk) * QW4_GDN_DK;
    using tdev = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    tdev tKhi(P.khi + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});
    tdev tQhi(P.qhi + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});

    // 2. Q' = e^gamma Qhat, K' = e^(gamma_63 - gamma) Khat from the full split planes (split into the record).
    {
        device bfloat* qp_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_HI);
        device bfloat* qp_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_LO);
        device bfloat* kp_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_HI);
        device bfloat* kp_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_LO);
        for (uint e4 = tid; e4 < kQw4GdnC * QW4_GDN_DK / 4u; e4 += kQw4PrepT) {
            const uint i = e4 / (QW4_GDN_DK / 4u);
            const uint e = e4 * 4u;
            const ulong pi = kq0 + ulong(i) * kq_row + (e % QW4_GDN_DK);
            float qh[4];
            float ql[4];
            float kh[4];
            float kl[4];
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qhi + pi), qh);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qlo + pi), ql);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.khi + pi), kh);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.klo + pi), kl);
            const float eq = tg_eq[i];
            const float ek = tg_ek[i];
            ushort qa[4];
            ushort qb[4];
            ushort ka[4];
            ushort kb[4];
            for (uint q = 0u; q < 4u; ++q) {
                bfloat a;
                bfloat b;
                qw4_nax_split((qh[q] + ql[q]) * eq, a, b);
                qa[q] = as_type<ushort>(a);
                qb[q] = as_type<ushort>(b);
                qw4_nax_split((kh[q] + kl[q]) * ek, a, b);
                ka[q] = as_type<ushort>(a);
                kb[q] = as_type<ushort>(b);
            }
            *reinterpret_cast<device uint2*>(qp_hi + e) = uint2(uint(qa[0]) | (uint(qa[1]) << 16), uint(qa[2]) | (uint(qa[3]) << 16));
            *reinterpret_cast<device uint2*>(qp_lo + e) = uint2(uint(qb[0]) | (uint(qb[1]) << 16), uint(qb[2]) | (uint(qb[3]) << 16));
            *reinterpret_cast<device uint2*>(kp_hi + e) = uint2(uint(ka[0]) | (uint(ka[1]) << 16), uint(ka[2]) | (uint(ka[3]) << 16));
            *reinterpret_cast<device uint2*>(kp_lo + e) = uint2(uint(kb[0]) | (uint(kb[1]) << 16), uint(kb[2]) | (uint(kb[3]) << 16));
        }
    }

    // 3. KK = Khat_hi Khat_hi^T and QK = Qhat_hi Khat_hi^T (one pass each) -> L (TG) and split Aqk (record).
    {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<kQw4PrepSG>> op;
        auto kk = op.template get_destination_cooperative_tensor<tdev, tdev, float>();
        auto qk = op.template get_destination_cooperative_tensor<tdev, tdev, float>();
        op.run(tKhi, tKhi, kk);
        op.run(tQhi, tKhi, qk);
        auto ah = op.template get_destination_cooperative_tensor<tdev, tdev, bfloat>();
        auto al = op.template get_destination_cooperative_tensor<tdev, tdev, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
            if (!kk.is_valid_element(i)) {
                continue;
            }
            const auto cc = kk.get_multidimensional_index(i);
            const uint jj = uint(cc[0]);
            const uint ii = uint(cc[1]);
            const bool low = jj <= ii;
            const float dec = low ? precise::exp(tg_gam[ii] - tg_gam[jj]) : 0.0f;
            tg_L[ii * kQw4GdnC + jj] = (jj < ii) ? -((kk[i] * tg_beta[ii]) * dec) : 0.0f;
            bfloat h;
            bfloat l;
            qw4_nax_split(low ? qk[i] * dec : 0.0f, h, l);
            ah[i] = h;
            al[i] = l;
        }
        using trec = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;
        trec tAh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_HI), extents<int, 64, 64>(), array<int, 2>{1, 64});
        trec tAl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_LO), extents<int, 64, 64>(), array<int, 2>{1, 64});
        ah.store(tAh);
        al.store(tAl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. T = (I - L)^-1 by 4 x 16 blocks in FP32 (bit-identical procedure to qw4_gdn_prefill_nax_prep).
    if ((tid >> 5) < 4u) {
        const uint b = tid >> 5;
        const uint l = tid & 31u;
        threadgroup const float* Lb = tg_L + (16u * b) * kQw4GdnC + 16u * b;
        float col[16];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 16u; ++r) {
            float acc = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint m = 0u; m < r; ++m) {
                acc = fma(Lb[r * kQw4GdnC + m], col[m], acc);
            }
            col[r] = (r > l) ? acc : ((r == l) ? 1.0f : 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (l < 16u) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 16u; ++r) {
                tg_L[(16u * b + r) * kQw4GdnC + 16u * b + l] = col[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = 1u; a < 4u; ++a) {
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b   = e >> 8;
            const uint row = 16u * a + ((e >> 4) & 15u);
            const uint cj  = 16u * b + (e & 15u);
            float acc = 0.0f;
            for (uint m = 16u * b; m < 16u * a; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + m], tg_L[m * kQw4GdnC + cj], acc);
            }
            tg_X[e] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b = e >> 8;
            const uint r = (e >> 4) & 15u;
            const uint q = e & 15u;
            const uint row = 16u * a + r;
            float acc = 0.0f;
            for (uint m = 0u; m <= r; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + 16u * a + m], tg_X[(b << 8) + (m << 4) + q], acc);
            }
            tg_L[row * kQw4GdnC + 16u * b + q] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. T = L + I into registers, then reuse tg_L for the single BF16 T-operand tile.
    float Treg[kQw4PrepTr];
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        const uint i = e >> 6;
        const uint jj = e & 63u;
        Treg[s] = (i == jj) ? 1.0f : ((jj < i) ? tg_L[e] : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* t_hi = reinterpret_cast<threadgroup bfloat*>(tg_L);
    using ttg = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ttg tThi(t_hi, extents<int, 64, 64>(), array<int, 2>{1, 64});
    constexpr auto desc_n = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_n, execution_simdgroups<kQw4PrepSG>> op_n;
    using tdev_n = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;

    // 6. U = rA(T diag(beta)) V (one pass per 64-column half), FP32 into the record.
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        t_hi[e] = qw4_nax_bf(Treg[s] * tg_beta[e & 63u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const ulong v_row = ulong(p.hv) * QW4_GDN_DV;
        device bfloat* v0 = P.vpad + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV;
        device float* U = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_U);
        for (uint nh = 0u; nh < 2u; ++nh) {
            tdev_n tV(v0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(v_row)});
            auto ct = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, float>();
            op_n.run(tThi, tV, ct);
            tensor<device float, extents<int, 64, 64>, tensor_inline> tU(U + nh * 64u, extents<int, 64, 64>(),
                                                                         array<int, 2>{1, int(QW4_GDN_DV)});
            ct.store(tU);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. W = rA(T diag(beta e^gamma)) Khat_hi (one pass per 64-column half), split into the record.
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        const uint jj = e & 63u;
        t_hi[e] = qw4_nax_bf(Treg[s] * (tg_beta[jj] * tg_eq[jj]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        device bfloat* w_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_HI);
        device bfloat* w_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_LO);
        for (uint nh = 0u; nh < 2u; ++nh) {
            tdev_n tKh(P.khi + kq0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(kq_row)});
            auto ct = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, float>();
            op_n.run(tThi, tKh, ct);
            auto ch = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, bfloat>();
            auto cl = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    bfloat a;
                    bfloat b;
                    qw4_nax_split(ct[i], a, b);
                    ch[i] = a;
                    cl[i] = b;
                }
            }
            tdev_n tWh(w_hi + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(QW4_GDN_DK)});
            tdev_n tWl(w_lo + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(QW4_GDN_DK)});
            ch.store(tWh);
            cl.store(tWl);
        }
    }
}

// =========================================================================================================
// P6N 16 KiB threadgroup-memory variants, 0-bit identical to the default qw4_gdn_prefill_nax_prep /
// qw4_gdn_prefill_nax_scan: same buffers, grid, threads, record layout, and the SAME FP32 / split-precision
// arithmetic in the same order — only where intermediates live changes.
// Measured (test_qwen4_nax `p6n_gdn`, Hv = 32, Hk = 16, fleetq #17958 / #17966): prep_p6n 0.99x..1.03x, scan_p6n
// 1.01x..1.06x, norm + prep_p6n + scan_p6n chain 1.008x..1.023x at T = 1024 / 2048 / 4096 (several paired ranges
// cross 1.0) — below the 1.04x bar. Occupancy is NOT the scan's limiter: the default scan takes ~0.7 ms at T = 2048
// with 40 or 44 threadgroups (Hv = 10 / 11) and ~0.89 ms with 128 (Hv = 32), i.e. it is bound by the per-threadgroup
// sequential chunk chain (~21 us / chunk: 12 dependent NAX passes on device-memory operands + 3 barriers).
// LOSERS (removed): a 2-barrier scan with the recurrent update issued before the Aqk V_new passes (0.98x..1.00x) and
// the same plus a next-chunk record prefetch (0.84x..0.89x, CLEAN LOSS).
// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_prep_p6n: drop-in for qw4_gdn_prefill_nax_prep (0 beta | 1 g | 2 workspace | 3 params, grid
// (n_chunks, Hv) x QW4_NAX_GDN_PREP_THREADS). The default prep holds tg_L (16 KiB) + tg_X (3 KiB) + 4 x 64 gate
// floats (1 KiB) = 20 KiB. The forward substitution never reads the strictly-upper 16 x 16 tiles of tg_L, so:
//   * the off-diagonal scratch X_ab (block b = 0..2) lives in tiles (0, b + 1): X[b][m][q] -> tg_L[m][16 (b + 1) + q];
//   * beta | gamma | e^gamma | e^(gamma_63 - gamma) live in tiles (1, 2) / (1, 3): rows 16..23, cols 32..63;
//   * the KK -> L epilogue writes only lower / diagonal tiles (the default's upper zeros were never read);
//   * before tg_L becomes the T-operand hi | lo tiles, each thread pulls the only gate values it still needs
//     (beta and e^gamma of column tid & 63, since e & 63 == tid & 63 for every element it owns) into registers.
// ---------------------------------------------------------------------------------------------------------
#define QW4_P6N_AUX(k, i) tg_L[(16u + (((k) * 64u + (i)) >> 5)) * kQw4GdnC + 32u + (((k) * 64u + (i)) & 31u)]
#define QW4_P6N_X(b, m, q) tg_L[(m) * kQw4GdnC + 16u * ((b) + 1u) + (q)]

kernel void qw4_gdn_prefill_nax_prep_p6n(
    device const float*       beta [[buffer(0)]],
    device const float*       g    [[buffer(1)]],
    device uchar*             ws   [[buffer(2)]],
    constant Qw4NaxGdnParams& p    [[buffer(3)]],
    uint2                     tg   [[threadgroup_position_in_grid]],
    uint                      tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tg_L[kQw4GdnC * kQw4GdnC];   // the ONLY threadgroup allocation (16 KiB)

    const uint c  = tg.x;
    const uint j  = tg.y;
    const uint hk = j / max(p.hv / p.hk, 1u);
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
    device float* gam_out = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_GAM);

    // 1. beta, gamma (parallel loads, then one sequential in-chunk cumsum in a fixed order).
    if (tid < kQw4GdnC) {
        const uint t = c * kQw4GdnC + tid;
        QW4_P6N_AUX(0u, tid) = (t < p.tokens) ? beta[ulong(t) * p.hv + j] : 0.0f;
        QW4_P6N_AUX(1u, tid) = (t < p.tokens) ? g[ulong(t) * p.hv + j] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < kQw4GdnC; ++i) {
            acc += QW4_P6N_AUX(1u, i);
            QW4_P6N_AUX(1u, i) = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kQw4GdnC) {
        const float gi = QW4_P6N_AUX(1u, tid);
        gam_out[tid] = gi;
        QW4_P6N_AUX(2u, tid) = precise::exp(gi);
        QW4_P6N_AUX(3u, tid) = precise::exp(QW4_P6N_AUX(1u, kQw4GdnC - 1u) - gi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kq_row = ulong(p.hk) * QW4_GDN_DK;
    const ulong kq0    = (ulong(c) * kQw4GdnC * p.hk + hk) * QW4_GDN_DK;
    using tdev = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    tdev tKhi(P.khi + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});
    tdev tKlo(P.klo + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});
    tdev tQhi(P.qhi + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});
    tdev tQlo(P.qlo + kq0, extents<int, 128, 64>(), array<int, 2>{1, int(kq_row)});

    // 2. Q' = e^gamma Qhat, K' = e^(gamma_63 - gamma) Khat (split planes into the record).
    {
        device bfloat* qp_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_HI);
        device bfloat* qp_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_LO);
        device bfloat* kp_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_HI);
        device bfloat* kp_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_LO);
        for (uint e4 = tid; e4 < kQw4GdnC * QW4_GDN_DK / 4u; e4 += kQw4PrepT) {
            const uint i = e4 / (QW4_GDN_DK / 4u);
            const uint e = e4 * 4u;
            const ulong pi = kq0 + ulong(i) * kq_row + (e % QW4_GDN_DK);
            float qh[4];
            float ql[4];
            float kh[4];
            float kl[4];
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qhi + pi), qh);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qlo + pi), ql);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.khi + pi), kh);
            qw4_unpack4(*reinterpret_cast<device const uint2*>(P.klo + pi), kl);
            const float eq = QW4_P6N_AUX(2u, i);
            const float ek = QW4_P6N_AUX(3u, i);
            ushort qa[4];
            ushort qb[4];
            ushort ka[4];
            ushort kb[4];
            for (uint q = 0u; q < 4u; ++q) {
                bfloat a;
                bfloat b;
                qw4_nax_split((qh[q] + ql[q]) * eq, a, b);
                qa[q] = as_type<ushort>(a);
                qb[q] = as_type<ushort>(b);
                qw4_nax_split((kh[q] + kl[q]) * ek, a, b);
                ka[q] = as_type<ushort>(a);
                kb[q] = as_type<ushort>(b);
            }
            *reinterpret_cast<device uint2*>(qp_hi + e) = uint2(uint(qa[0]) | (uint(qa[1]) << 16), uint(qa[2]) | (uint(qa[3]) << 16));
            *reinterpret_cast<device uint2*>(qp_lo + e) = uint2(uint(qb[0]) | (uint(qb[1]) << 16), uint(qb[2]) | (uint(qb[3]) << 16));
            *reinterpret_cast<device uint2*>(kp_hi + e) = uint2(uint(ka[0]) | (uint(ka[1]) << 16), uint(ka[2]) | (uint(ka[3]) << 16));
            *reinterpret_cast<device uint2*>(kp_lo + e) = uint2(uint(kb[0]) | (uint(kb[1]) << 16), uint(kb[2]) | (uint(kb[3]) << 16));
        }
    }

    // 3. KK = Khat Khat^T and QK = Qhat Khat^T (split precision, 3 passes each) -> L (lower / diagonal tiles of
    //    tg_L only) and Aqk (record).
    {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<kQw4PrepSG>> op;
        auto kk = op.template get_destination_cooperative_tensor<tdev, tdev, float>();
        auto qk = op.template get_destination_cooperative_tensor<tdev, tdev, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
            if (kk.is_valid_element(i)) {
                kk[i] = 0.0f;
                qk[i] = 0.0f;
            }
        }
        op.run(tKhi, tKhi, kk);
        op.run(tKhi, tKlo, kk);
        op.run(tKlo, tKhi, kk);
        op.run(tQhi, tKhi, qk);
        op.run(tQhi, tKlo, qk);
        op.run(tQlo, tKhi, qk);
        auto ah = op.template get_destination_cooperative_tensor<tdev, tdev, bfloat>();
        auto al = op.template get_destination_cooperative_tensor<tdev, tdev, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
            if (!kk.is_valid_element(i)) {
                continue;
            }
            const auto cc = kk.get_multidimensional_index(i);
            const uint jj = uint(cc[0]);
            const uint ii = uint(cc[1]);
            const bool low = jj <= ii;
            const float dec = low ? precise::exp(QW4_P6N_AUX(1u, ii) - QW4_P6N_AUX(1u, jj)) : 0.0f;
            if ((jj >> 4) <= (ii >> 4)) {
                tg_L[ii * kQw4GdnC + jj] = (jj < ii) ? -((kk[i] * QW4_P6N_AUX(0u, ii)) * dec) : 0.0f;
            }
            bfloat h;
            bfloat l;
            qw4_nax_split(low ? qk[i] * dec : 0.0f, h, l);
            ah[i] = h;
            al[i] = l;
        }
        using trec = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;
        trec tAh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_HI), extents<int, 64, 64>(), array<int, 2>{1, 64});
        trec tAl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_LO), extents<int, 64, 64>(), array<int, 2>{1, 64});
        ah.store(tAh);
        al.store(tAl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. T = (I - L)^-1 by 4 x 16 blocks in FP32 (bit-identical procedure to qw4_gdn_prefill_nax_prep; X in the
    //    upper tiles of block row 0).
    if ((tid >> 5) < 4u) {
        const uint b = tid >> 5;
        const uint l = tid & 31u;
        threadgroup const float* Lb = tg_L + (16u * b) * kQw4GdnC + 16u * b;
        float col[16];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 16u; ++r) {
            float acc = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint m = 0u; m < r; ++m) {
                acc = fma(Lb[r * kQw4GdnC + m], col[m], acc);
            }
            col[r] = (r > l) ? acc : ((r == l) ? 1.0f : 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (l < 16u) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 16u; ++r) {
                tg_L[(16u * b + r) * kQw4GdnC + 16u * b + l] = col[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = 1u; a < 4u; ++a) {
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b   = e >> 8;
            const uint row = 16u * a + ((e >> 4) & 15u);
            const uint cj  = 16u * b + (e & 15u);
            float acc = 0.0f;
            for (uint m = 16u * b; m < 16u * a; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + m], tg_L[m * kQw4GdnC + cj], acc);
            }
            QW4_P6N_X(b, (e >> 4) & 15u, e & 15u) = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b = e >> 8;
            const uint r = (e >> 4) & 15u;
            const uint q = e & 15u;
            const uint row = 16u * a + r;
            float acc = 0.0f;
            for (uint m = 0u; m <= r; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + 16u * a + m], QW4_P6N_X(b, m, q), acc);
            }
            tg_L[row * kQw4GdnC + 16u * b + q] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. T = L + I into registers (+ the gate values of column tid & 63), then reuse tg_L for operand tiles.
    float Treg[kQw4PrepTr];
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        const uint i = e >> 6;
        const uint jj = e & 63u;
        Treg[s] = (i == jj) ? 1.0f : ((jj < i) ? tg_L[e] : 0.0f);
    }
    const float my_beta = QW4_P6N_AUX(0u, tid & 63u);
    const float my_eq   = QW4_P6N_AUX(2u, tid & 63u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* t_hi = reinterpret_cast<threadgroup bfloat*>(tg_L);
    threadgroup bfloat* t_lo = t_hi + kQw4GdnC * kQw4GdnC;
    using ttg = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ttg tThi(t_hi, extents<int, 64, 64>(), array<int, 2>{1, 64});
    ttg tTlo(t_lo, extents<int, 64, 64>(), array<int, 2>{1, 64});
    constexpr auto desc_n = matmul2d_descriptor(64, 64, 64, false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_n, execution_simdgroups<kQw4PrepSG>> op_n;
    using tdev_n = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;

    // 6. U = (T diag(beta)) V   (V exact BF16: 2 passes), two 64-column halves.
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        bfloat a;
        bfloat b;
        qw4_nax_split(Treg[s] * my_beta, a, b);
        t_hi[e] = a;
        t_lo[e] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const ulong v_row = ulong(p.hv) * QW4_GDN_DV;
        device bfloat* v0 = P.vpad + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV;
        device float* U = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_U);
        for (uint nh = 0u; nh < 2u; ++nh) {
            tdev_n tV(v0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(v_row)});
            auto ct = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    ct[i] = 0.0f;
                }
            }
            op_n.run(tThi, tV, ct);
            op_n.run(tTlo, tV, ct);
            tensor<device float, extents<int, 64, 64>, tensor_inline> tU(U + nh * 64u, extents<int, 64, 64>(),
                                                                         array<int, 2>{1, int(QW4_GDN_DV)});
            ct.store(tU);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. W = (T diag(beta e^gamma)) Khat   (3 passes), split into the record.
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        bfloat a;
        bfloat b;
        qw4_nax_split(Treg[s] * (my_beta * my_eq), a, b);
        t_hi[e] = a;
        t_lo[e] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        device bfloat* w_hi = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_HI);
        device bfloat* w_lo = reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_LO);
        for (uint nh = 0u; nh < 2u; ++nh) {
            tdev_n tKh(P.khi + kq0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(kq_row)});
            tdev_n tKl(P.klo + kq0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(kq_row)});
            auto ct = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    ct[i] = 0.0f;
                }
            }
            op_n.run(tThi, tKh, ct);
            op_n.run(tThi, tKl, ct);
            op_n.run(tTlo, tKh, ct);
            auto ch = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, bfloat>();
            auto cl = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    bfloat a;
                    bfloat b;
                    qw4_nax_split(ct[i], a, b);
                    ch[i] = a;
                    cl[i] = b;
                }
            }
            tdev_n tWh(w_hi + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(QW4_GDN_DK)});
            tdev_n tWl(w_lo + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(QW4_GDN_DK)});
            ch.store(tWh);
            cl.store(tWl);
        }
    }
}
#undef QW4_P6N_AUX
#undef QW4_P6N_X

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_scan_p6n: drop-in for qw4_gdn_prefill_nax_scan (0 workspace | 1 state_in | 2 state_out |
// 3 out | 4 params, grid (128 / SW, Hv) x QW4_NAX_GDN_SCAN_THREADS). The default holds the S hi | lo tiles (16 KiB)
// AND the V_new hi | lo tiles (8 KiB) = 24 KiB. Here the Q' S passes of O run right after W S (both read the S tiles;
// O accumulates in the same order: Q'S hi.hi, hi.lo, lo.hi, then Aqk V_new hi.hi, hi.lo, lo.hi), so after one extra
// barrier V_new overwrites the S tiles: 16 KiB. The FP32 state S never leaves its FP32 cooperative tensor.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_prefill_nax_scan_p6n(
    device uchar*             ws        [[buffer(0)]],
    device float*             state_in  [[buffer(1)]],
    device float*             state_out [[buffer(2)]],
    device ushort*            out       [[buffer(3)]],
    constant Qw4NaxGdnParams& p         [[buffer(4)]],
    uint2                     tg        [[threadgroup_position_in_grid]])
{
    constexpr int SW = int(QW4_NAX_GDN_SW);
    threadgroup bfloat tg_r[2u * QW4_GDN_DK * SW];   // S hi | S lo; V_new hi | lo alias its first half
    threadgroup bfloat* s_hi = tg_r;
    threadgroup bfloat* s_lo = tg_r + QW4_GDN_DK * SW;
    threadgroup bfloat* n_hi = tg_r;
    threadgroup bfloat* n_lo = tg_r + kQw4GdnC * SW;

    const uint slice = tg.x;
    const uint j     = tg.y;
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV + slice * uint(SW);

    using t_s   = tensor<threadgroup bfloat, extents<int, SW, 128>, tensor_inline>;
    using t_n   = tensor<threadgroup bfloat, extents<int, SW, 64>, tensor_inline>;
    using t_r128 = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    using t_r64  = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;
    t_s tShi(s_hi, extents<int, SW, 128>(), array<int, 2>{1, SW});
    t_s tSlo(s_lo, extents<int, SW, 128>(), array<int, 2>{1, SW});
    t_n tNhi(n_hi, extents<int, SW, 64>(), array<int, 2>{1, SW});
    t_n tNlo(n_lo, extents<int, SW, 64>(), array<int, 2>{1, SW});

    constexpr auto desc_s = matmul2d_descriptor(128, SW, 64, true, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_s, execution_simdgroups<kQw4ScanSG>> op_s;
    constexpr auto desc_o = matmul2d_descriptor(64, SW, static_cast<int>(dynamic_extent), false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o, execution_simdgroups<kQw4ScanSG>> op_o;

    auto S = op_s.template get_destination_cooperative_tensor<t_r128, t_n, float>();
    {
        tensor<device float, extents<int, SW, 128>, tensor_inline> tS0(state_in + sbase, extents<int, SW, 128>(),
                                                                       array<int, 2>{1, int(QW4_GDN_DV)});
        S.load(tS0);
    }
    auto Sh = op_s.template get_destination_cooperative_tensor<t_r128, t_n, bfloat>();
    auto Sl = op_s.template get_destination_cooperative_tensor<t_r128, t_n, bfloat>();

    for (uint c = p.chunk0; c < p.n_chunks; ++c) {
        device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
        t_r128 tWh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tWl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tQh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tQl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r64  tAh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_HI), extents<int, 64, 64>(), array<int, 2>{1, 64});
        t_r64  tAl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_LO), extents<int, 64, 64>(), array<int, 2>{1, 64});
        device const float* U = reinterpret_cast<device const float*>(rec + QW4_NAX_GDN_U);
        const float glast = reinterpret_cast<device const float*>(rec + QW4_NAX_GDN_GAM)[kQw4GdnC - 1u];

        // (a) S -> split operand tiles.
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            if (S.is_valid_element(i)) {
                bfloat a;
                bfloat b;
                qw4_nax_split(S[i], a, b);
                Sh[i] = a;
                Sl[i] = b;
            }
        }
        Sh.store(tShi);
        Sl.store(tSlo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (b) W S and the Q' S part of O (both read the S tiles).
        auto d1 = op_o.template get_destination_cooperative_tensor<t_r128, t_s, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
            d1[i] = 0.0f;
        }
        op_o.run(tWh, tShi, d1);
        op_o.run(tWh, tSlo, d1);
        op_o.run(tWl, tShi, d1);
        auto o = op_o.template get_destination_cooperative_tensor<t_r128, t_s, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o.get_capacity(); ++i) {
            o[i] = 0.0f;
        }
        op_o.run(tQh, tShi, o);
        op_o.run(tQh, tSlo, o);
        op_o.run(tQl, tShi, o);
        auto nh = op_o.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
        auto nl = op_o.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
            if (d1.is_valid_element(i)) {
                const auto cc = d1.get_multidimensional_index(i);
                const float vn = U[uint(cc[1]) * QW4_GDN_DV + slice * uint(SW) + uint(cc[0])] - d1[i];
                bfloat a;
                bfloat b;
                qw4_nax_split(vn, a, b);
                nh[i] = a;
                nl[i] = b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // every simdgroup is done reading the S tiles
        nh.store(tNhi);
        nl.store(tNlo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (c) O += Aqk V_new -> out (valid rows only).
        op_o.run(tAh, tNhi, o);
        op_o.run(tAh, tNlo, o);
        op_o.run(tAl, tNhi, o);
        if ((c + 1u) * kQw4GdnC <= p.tokens) {
            auto ob = op_o.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (o.is_valid_element(i)) {
                    ob[i] = qw4_nax_bf(o[i]);
                }
            }
            tensor<device bfloat, extents<int, SW, 64>, tensor_inline> tO(
                reinterpret_cast<device bfloat*>(out) + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV + slice * uint(SW),
                extents<int, SW, 64>(), array<int, 2>{1, int(p.hv * QW4_GDN_DV)});
            ob.store(tO);
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (!o.is_valid_element(i)) {
                    continue;
                }
                const auto cc = o.get_multidimensional_index(i);
                const uint t = c * kQw4GdnC + uint(cc[1]);
                if (t < p.tokens) {
                    out[(ulong(t) * p.hv + j) * QW4_GDN_DV + slice * uint(SW) + uint(cc[0])] = qw4_f2bf(o[i]);
                }
            }
        }

        // (d) S <- e^gamma_63 S + K'^T V_new.
        const float sdec = precise::exp(glast);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            S[i] *= sdec;
        }
        op_s.run(tKh, tNhi, S);
        op_s.run(tKh, tNlo, S);
        op_s.run(tKl, tNhi, S);
        threadgroup_barrier(mem_flags::mem_threadgroup); // V_new tiles are overwritten by the next chunk's S tiles
    }

    tensor<device float, extents<int, SW, 128>, tensor_inline> tS1(state_out + sbase, extents<int, SW, 128>(),
                                                                   array<int, 2>{1, int(QW4_GDN_DV)});
    S.store(tS1);
}

// =========================================================================================================
// P6P: Fused conv4 + SiLU + conv_state_out + l2norm + qw4_nax_split directly into khi/klo/qhi/qlo/vpad.
// Buffers: 0 mixed BF16 [tokens, x_stride] | 1 conv_state_in BF16 [3, C] | 2 conv_w BF16 [C, 4] |
//   3 conv_state_out BF16 [3, C] (!= conv_state_in) | 4 workspace | 5 params (qkv_stride = x_stride).
// Grid (2 * Hk + Hv, t_pad / 32, 1) x 128 (4 simdgroups x 8 consecutive tokens, 32 lanes x 4 dims = 128).
// Bitwise 0-bit identical to qw4_gdn_conv + qw4_gdn_prefill_nax_norm.
// =========================================================================================================
kernel void qw4_gdn_prefill_conv_norm_p6p(
    device const ushort*      mixed          [[buffer(0)]],
    device const ushort*      conv_state_in  [[buffer(1)]],
    device const ushort*      conv_w         [[buffer(2)]],
    device ushort*            conv_state_out [[buffer(3)]],
    device uchar*             ws             [[buffer(4)]],
    constant Qw4NaxGdnParams& p              [[buffer(5)]],
    uint2                     tg             [[threadgroup_position_in_grid]],
    uint                      sg             [[simdgroup_index_in_threadgroup]],
    uint                      lane           [[thread_index_in_simdgroup]])
{
    const uint u     = tg.x;
    const uint units = 2u * p.hk + p.hv;
    if (u >= units) {
        return;
    }
    const uint r0 = tg.y * 32u + sg * 8u;
    if (r0 >= p.t_pad) {
        return;
    }
    const uint C  = units * QW4_GDN_DK; // 2*Hk*128 + Hv*128 (DK == DV == 128)
    const uint d0 = lane * 4u;
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);

    const bool is_v = u >= 2u * p.hk;
    const bool isq  = !is_v && (u >= p.hk);
    const uint hh   = is_v ? (u - 2u * p.hk) : (isq ? (u - p.hk) : u);
    const uint off  = (is_v ? (2u * p.hk * QW4_GDN_DK + hh * QW4_GDN_DV)
                            : ((isq ? 0u : p.hk * QW4_GDN_DK) + hh * QW4_GDN_DK)) +
                      d0;

    if (r0 == 0u) {
        for (uint i = 0u; i < 3u; ++i) {
            const uint idx = p.tokens + i;
            const uint2 sbits = (idx < 3u)
                ? *reinterpret_cast<device const uint2*>(conv_state_in + ulong(idx) * C + off)
                : *reinterpret_cast<device const uint2*>(mixed + ulong(idx - 3u) * p.qkv_stride + off);
            *reinterpret_cast<device uint2*>(conv_state_out + ulong(i) * C + off) = sbits;
        }
    }

    if (r0 >= p.tokens) {
        for (uint rt = 0u; rt < 8u; ++rt) {
            const uint t = r0 + rt;
            if (is_v) {
                *reinterpret_cast<device uint2*>(P.vpad + (ulong(t) * p.hv + hh) * QW4_GDN_DV + d0) = uint2(0u);
            } else {
                const ulong po = (ulong(t) * p.hk + hh) * QW4_GDN_DK + d0;
                device bfloat* hi = isq ? P.qhi : P.khi;
                device bfloat* lo = isq ? P.qlo : P.klo;
                *reinterpret_cast<device uint2*>(hi + po) = uint2(0u);
                *reinterpret_cast<device uint2*>(lo + po) = uint2(0u);
            }
        }
        return;
    }

    float w0[4], w1[4], w2[4], w3[4];
    for (uint q = 0u; q < 4u; ++q) {
        const uint2 wraw = *reinterpret_cast<device const uint2*>(conv_w + ulong(off + q) * 4u);
        float wf[4];
        qw4_unpack4(wraw, wf);
        w0[q] = wf[0];
        w1[q] = wf[1];
        w2[q] = wf[2];
        w3[q] = wf[3];
    }

    float m0[4], m1[4], m2[4];
    {
        const int s0 = int(r0) - 3;
        const int s1 = int(r0) - 2;
        const int s2 = int(r0) - 1;
        const uint2 raw0 = (s0 >= 0)
            ? *reinterpret_cast<device const uint2*>(mixed + ulong(s0) * p.qkv_stride + off)
            : *reinterpret_cast<device const uint2*>(conv_state_in + ulong(3 + s0) * C + off);
        const uint2 raw1 = (s1 >= 0)
            ? *reinterpret_cast<device const uint2*>(mixed + ulong(s1) * p.qkv_stride + off)
            : *reinterpret_cast<device const uint2*>(conv_state_in + ulong(3 + s1) * C + off);
        const uint2 raw2 = (s2 >= 0)
            ? *reinterpret_cast<device const uint2*>(mixed + ulong(s2) * p.qkv_stride + off)
            : *reinterpret_cast<device const uint2*>(conv_state_in + ulong(3 + s2) * C + off);
        qw4_unpack4(raw0, m0);
        qw4_unpack4(raw1, m1);
        qw4_unpack4(raw2, m2);
    }

    device bfloat* hi = isq ? P.qhi : P.khi;
    device bfloat* lo = isq ? P.qlo : P.klo;

    for (uint rt = 0u; rt < 8u; ++rt) {
        const uint t = r0 + rt;
        if (t < p.tokens) {
            const uint2 raw3 = *reinterpret_cast<device const uint2*>(mixed + ulong(t) * p.qkv_stride + off);
            float m3[4];
            qw4_unpack4(raw3, m3);
            ushort yb[4];
            float x[4];
            for (uint q = 0u; q < 4u; ++q) {
                float acc = 0.0f;
                acc = fma(w0[q], m0[q], acc);
                acc = fma(w1[q], m1[q], acc);
                acc = fma(w2[q], m2[q], acc);
                acc = fma(w3[q], m3[q], acc);
                yb[q] = qw4_f2bf(qw4_silu(qw4_rA(acc)));
                x[q] = qw4_bf2f(yb[q]);
                m0[q] = m1[q];
                m1[q] = m2[q];
                m2[q] = m3[q];
            }
            if (is_v) {
                *reinterpret_cast<device uint2*>(P.vpad + (ulong(t) * p.hv + hh) * QW4_GDN_DV + d0) =
                    uint2(uint(yb[0]) | (uint(yb[1]) << 16), uint(yb[2]) | (uint(yb[3]) << 16));
            } else {
                float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
                ss = simd_sum(ss);
                const float rs = precise::rsqrt(ss + kQw4GdnL2Eps);
                const ulong po = (ulong(t) * p.hk + hh) * QW4_GDN_DK + d0;
                ushort bh_u[4];
                ushort bl_u[4];
                for (uint i = 0u; i < 4u; ++i) {
                    const float v = isq ? ((x[i] * rs) * kQw4GdnQScale) : (x[i] * rs);
                    bfloat bh;
                    bfloat bl;
                    qw4_nax_split(v, bh, bl);
                    bh_u[i] = as_type<ushort>(bh);
                    bl_u[i] = as_type<ushort>(bl);
                }
                *reinterpret_cast<device uint2*>(hi + po) =
                    uint2(uint(bh_u[0]) | (uint(bh_u[1]) << 16), uint(bh_u[2]) | (uint(bh_u[3]) << 16));
                *reinterpret_cast<device uint2*>(lo + po) =
                    uint2(uint(bl_u[0]) | (uint(bl_u[1]) << 16), uint(bl_u[2]) | (uint(bl_u[3]) << 16));
            }
        } else {
            if (is_v) {
                *reinterpret_cast<device uint2*>(P.vpad + (ulong(t) * p.hv + hh) * QW4_GDN_DV + d0) = uint2(0u);
            } else {
                const ulong po = (ulong(t) * p.hk + hh) * QW4_GDN_DK + d0;
                *reinterpret_cast<device uint2*>(hi + po) = uint2(0u);
                *reinterpret_cast<device uint2*>(lo + po) = uint2(0u);
            }
        }
    }
}

// =========================================================================================================
// P6P Scan: static-K op_o128 / op_o64, bulk ct_u.load(tU), 16 KiB aliased TG (SW = 32, 4 SG).
// =========================================================================================================
kernel void qw4_gdn_prefill_nax_scan_p6p(
    device uchar*             ws        [[buffer(0)]],
    device float*             state_in  [[buffer(1)]],
    device float*             state_out [[buffer(2)]],
    device ushort*            out       [[buffer(3)]],
    constant Qw4NaxGdnParams& p         [[buffer(4)]],
    uint2                     tg        [[threadgroup_position_in_grid]])
{
    constexpr int SW  = int(QW4_NAX_GDN_SW); // 32
    constexpr int NSG = kQw4ScanSG;          // 4
    threadgroup bfloat tg_r[2u * QW4_GDN_DK * SW]; // S hi | S lo; V_new hi | lo alias first half
    threadgroup bfloat* s_hi = tg_r;
    threadgroup bfloat* s_lo = tg_r + QW4_GDN_DK * SW;
    threadgroup bfloat* n_hi = tg_r;
    threadgroup bfloat* n_lo = tg_r + kQw4GdnC * SW;

    const uint slice = tg.x;
    const uint j     = tg.y;
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV + slice * uint(SW);

    using t_s    = tensor<threadgroup bfloat, extents<int, SW, 128>, tensor_inline>;
    using t_n    = tensor<threadgroup bfloat, extents<int, SW, 64>, tensor_inline>;
    using t_r128 = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    using t_r64  = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;
    t_s tShi(s_hi, extents<int, SW, 128>(), array<int, 2>{1, SW});
    t_s tSlo(s_lo, extents<int, SW, 128>(), array<int, 2>{1, SW});
    t_n tNhi(n_hi, extents<int, SW, 64>(), array<int, 2>{1, SW});
    t_n tNlo(n_lo, extents<int, SW, 64>(), array<int, 2>{1, SW});

    constexpr auto desc_s = matmul2d_descriptor(128, SW, 64, true, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_s, execution_simdgroups<NSG>> op_s;
    constexpr auto desc_o128 = matmul2d_descriptor(64, SW, 128, false, false, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o128, execution_simdgroups<NSG>> op_o128;
    constexpr auto desc_o64 = matmul2d_descriptor(64, SW, 64, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o64, execution_simdgroups<NSG>> op_o64;

    auto S = op_s.template get_destination_cooperative_tensor<t_r128, t_n, float>();
    {
        tensor<device float, extents<int, SW, 128>, tensor_inline> tS0(state_in + sbase, extents<int, SW, 128>(),
                                                                       array<int, 2>{1, int(QW4_GDN_DV)});
        S.load(tS0);
    }

    for (uint c = p.chunk0; c < p.n_chunks; ++c) {
        device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
        t_r128 tWh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tWl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_W_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tQh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tQl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_QP_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r64  tAh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_HI), extents<int, 64, 64>(), array<int, 2>{1, 64});
        t_r64  tAl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_A_LO), extents<int, 64, 64>(), array<int, 2>{1, 64});
        device float* U = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_U);
        const float glast = reinterpret_cast<device const float*>(rec + QW4_NAX_GDN_GAM)[kQw4GdnC - 1u];

        // (a) S -> split operand tiles (scoped so Sh / Sl die immediately after store).
        {
            auto Sh = op_s.template get_destination_cooperative_tensor<t_r128, t_n, bfloat>();
            auto Sl = op_s.template get_destination_cooperative_tensor<t_r128, t_n, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    bfloat a;
                    bfloat b;
                    qw4_nax_split(S[i], a, b);
                    Sh[i] = a;
                    Sl[i] = b;
                }
            }
            Sh.store(tShi);
            Sl.store(tSlo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (b) W S and Q' S -> V_new = U - W S into aliased TG tiles.
        auto d1 = op_o128.template get_destination_cooperative_tensor<t_r128, t_s, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
            d1[i] = 0.0f;
        }
        op_o128.run(tWh, tShi, d1);
        op_o128.run(tWh, tSlo, d1);
        op_o128.run(tWl, tShi, d1);

        auto o = op_o128.template get_destination_cooperative_tensor<t_r128, t_s, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o.get_capacity(); ++i) {
            o[i] = 0.0f;
        }
        op_o128.run(tQh, tShi, o);
        op_o128.run(tQh, tSlo, o);
        op_o128.run(tQl, tShi, o);
        {
            auto ct_u = op_o128.template get_destination_cooperative_tensor<t_r128, t_s, float>();
            tensor<device float, extents<int, SW, 64>, tensor_inline> tU(
                U + slice * uint(SW), extents<int, SW, 64>(), array<int, 2>{1, int(QW4_GDN_DV)});
            ct_u.load(tU);
            auto nh = op_o128.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
            auto nl = op_o128.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
                if (d1.is_valid_element(i)) {
                    const float vn = ct_u[i] - d1[i];
                    bfloat a;
                    bfloat b;
                    qw4_nax_split(vn, a, b);
                    nh[i] = a;
                    nl[i] = b;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            nh.store(tNhi);
            nl.store(tNlo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (c) O += Aqk V_new -> out (valid rows only).
        op_o64.run(tAh, tNhi, o);
        op_o64.run(tAh, tNlo, o);
        op_o64.run(tAl, tNhi, o);
        if ((c + 1u) * kQw4GdnC <= p.tokens) {
            auto ob = op_o128.template get_destination_cooperative_tensor<t_r128, t_s, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (o.is_valid_element(i)) {
                    ob[i] = qw4_nax_bf(o[i]);
                }
            }
            tensor<device bfloat, extents<int, SW, 64>, tensor_inline> tO(
                reinterpret_cast<device bfloat*>(out) + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV + slice * uint(SW),
                extents<int, SW, 64>(), array<int, 2>{1, int(p.hv * QW4_GDN_DV)});
            ob.store(tO);
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (!o.is_valid_element(i)) {
                    continue;
                }
                const auto cc = o.get_multidimensional_index(i);
                const uint t = c * kQw4GdnC + uint(cc[1]);
                if (t < p.tokens) {
                    out[(ulong(t) * p.hv + j) * QW4_GDN_DV + slice * uint(SW) + uint(cc[0])] = qw4_f2bf(o[i]);
                }
            }
        }

        // (d) S <- e^gamma_63 S + K'^T V_new.
        const float sdec = precise::exp(glast);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            S[i] *= sdec;
        }
        op_s.run(tKh, tNhi, S);
        op_s.run(tKh, tNlo, S);
        op_s.run(tKl, tNhi, S);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<device float, extents<int, SW, 128>, tensor_inline> tS1(state_out + sbase, extents<int, SW, 128>(),
                                                                   array<int, 2>{1, int(QW4_GDN_DV)});
    S.store(tS1);
}

// =========================================================================================================
// P6R (p6r_gdn_mixed; rollback DYNAMO_NO_P6R_GDN_MIXED=1): guarded-FP16 mixed-precision prep + scan.
//
// Kept FP32 / exact (no drift source): gamma / e^gamma / Gamma, L, T = (I - L)^-1 (FP32 forward substitution),
// U = T diag(beta) V (2-pass split BF16, V exact BF16), the recurrent state S (FP32 cooperative tensor for the
// whole call), every accumulation (NAX FP32 accumulate), and the state update S <- e^gamma_63 S + K'^T V_new
// (3-pass split BF16 exactly as _scan_p6p: the one product whose rounding is integrated into S every chunk).
// Single-pass FP16 x FP16 NAX (FP32 accumulate; FP16 carries 11 significant bits vs BF16's 8) with exact
// power-of-two guards so no operand can leave the FP16 range (|x| <= 65504) or sink into its subnormals:
//   prep:  KK = Khat Khat^T, QK = (2^8 Qhat) Khat^T (|khat| <= 1, |qhat| <= 128^-0.5: fixed scale only),
//          W = T' Khat with T' = T diag(beta e^gamma) scaled per ROW by 2^-e_i (row amax -> [2^7, 2^8), so
//          |W16| <= 64 * 2^8 = 2^14); the record keeps 2^e_i.
//   scan:  W S and (2^8 Qhat) S with S16 = S * 2^-eS (per threadgroup and chunk, amax -> [2^14, 2^15));
//          Aqk V_new with A16 = 2^8 Aqk and V16 = V_new * 2^-eV (same rule). e^gamma_i and 2^e_i are applied
//          to the FP32 accumulator rows; the shifts are exact, so only the FP16 operand roundings remain.
// Every scale depends only on (this chunk's inputs, incoming FP32 state): [0, 128) == [0, 64) + [64, 128) bitwise.
// NAX passes per (chunk, head): prep 11 -> 5 (KK 1, QK 1, U 2, W 1); scan 12 -> 6 (W S 1, Q S 1, A V 1, K'^T V 3).
//
// Record (inside QW4_NAX_GDN_REC_BYTES; FP16 planes reuse the 2-byte *_HI slots):
//   W16   @ W_HI   half [64][128]  W_i * 2^-e_i              AUX @ W_LO  float [64] 2^e_i | float [64] e^gamma_i
//   QH16  @ QP_HI  half [64][128]  2^8 Qhat                  KP_HI | KP_LO  bf16 split K' (as _prep)
//   A16   @ A_HI   half [64][64]   2^8 Aqk                   U @ U float [64][128], gamma @ GAM float [64]
// =========================================================================================================
constant constexpr uint  kQw4P6rRecAux = QW4_NAX_GDN_W_LO;
constant constexpr float kQw4P6rQs     = 256.0f;      // fixed 2^8 prescale of qhat / Aqk
constant constexpr float kQw4P6rQsInv  = 0.00390625f; // 2^-8

// 2^e as an FP32 bit pattern (exact; e in [-126, 127]).
static inline float qw4_p6r_pow2(int e) {
    return as_type<float>(uint(127 + e) << 23);
}

// Shift e such that amax * 2^-e lies in [2^(top-1), 2^top) (0 for a zero / subnormal amax), clamped to +-lim.
// Pure integer exponent arithmetic on the bit pattern (fast-math safe).
static inline int qw4_p6r_shift(float amax, int top, int lim) {
    const uint bits = as_type<uint>(amax) & 0x7FFFFFFFu;
    if (bits < 0x00800000u) {
        return 0;
    }
    return clamp(int(bits >> 23) - 127 + 1 - top, -lim, lim);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_prep_p6r. Buffers / grid as qw4_gdn_prefill_nax_prep: (n_chunks, Hv) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_prefill_nax_prep_p6r(
    device const float*       beta [[buffer(0)]],
    device const float*       g    [[buffer(1)]],
    device uchar*             ws   [[buffer(2)]],
    constant Qw4NaxGdnParams& p    [[buffer(3)]],
    uint2                     tg   [[threadgroup_position_in_grid]],
    uint                      tid  [[thread_index_in_threadgroup]],
    uint                      sg   [[simdgroup_index_in_threadgroup]],
    uint                      lane [[thread_index_in_simdgroup]])
{
    static_assert(QW4_NAX_GDN_PREP_THREADS == 256u, "prep_p6r row ownership assumes 256 threads");
    threadgroup float tg_L[kQw4GdnC * kQw4GdnC];   // L -> T (FP32); aliased: FP16 / BF16 operand tiles
    threadgroup float tg_X[3u * 16u * 16u];
    threadgroup float tg_beta[kQw4GdnC];
    threadgroup float tg_gam[kQw4GdnC];
    threadgroup float tg_eq[kQw4GdnC];
    threadgroup float tg_ek[kQw4GdnC];
    threadgroup float tg_rmax[kQw4GdnC][2];

    const uint c  = tg.x;
    const uint j  = tg.y;
    const uint hk = j / max(p.hv / p.hk, 1u);
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
    device float* gam_out = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_GAM);
    device float* aux = reinterpret_cast<device float*>(rec + kQw4P6rRecAux);

    // 1. beta, gamma (identical to _prep); e^gamma also into the record for the scan.
    if (tid < kQw4GdnC) {
        const uint t = c * kQw4GdnC + tid;
        tg_beta[tid] = (t < p.tokens) ? beta[ulong(t) * p.hv + j] : 0.0f;
        tg_gam[tid]  = (t < p.tokens) ? g[ulong(t) * p.hv + j] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < kQw4GdnC; ++i) {
            acc += tg_gam[i];
            tg_gam[i] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kQw4GdnC) {
        gam_out[tid] = tg_gam[tid];
        tg_eq[tid] = precise::exp(tg_gam[tid]);
        tg_ek[tid] = precise::exp(tg_gam[kQw4GdnC - 1u] - tg_gam[tid]);
        aux[kQw4GdnC + tid] = tg_eq[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kq_row = ulong(p.hk) * QW4_GDN_DK;
    const ulong kq0    = (ulong(c) * kQw4GdnC * p.hk + hk) * QW4_GDN_DK;
    threadgroup half* h_a = reinterpret_cast<threadgroup half*>(tg_L);   // [64][64] FP16 tile
    threadgroup half* h_b = h_a + kQw4GdnC * kQw4GdnC;                  // [64][64] FP16 tile
    using tsh = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;
    tsh tHa(h_a, extents<int, 64, 64>(), array<int, 2>{1, 64});
    tsh tHb(h_b, extents<int, 64, 64>(), array<int, 2>{1, 64});

    // 2 + 3. Per 64-dim half: Khat / 2^8 Qhat -> FP16 tiles (+ the QH16 and split K' record planes), then
    //        KK += Khat Khat^T and QK += (2^8 Qhat) Khat^T (single-pass FP16 NAX, FP32 accumulate).
    constexpr auto desc_t = matmul2d_descriptor(64, 64, 64, false, true, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_t, execution_simdgroups<kQw4PrepSG>> op_t;
    auto kk = op_t.template get_destination_cooperative_tensor<tsh, tsh, float>();
    auto qk = op_t.template get_destination_cooperative_tensor<tsh, tsh, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
        if (kk.is_valid_element(i)) {
            kk[i] = 0.0f;
            qk[i] = 0.0f;
        }
    }
    {
        device ushort* qh16  = reinterpret_cast<device ushort*>(rec + QW4_NAX_GDN_QP_HI);
        device ushort* kp_hi = reinterpret_cast<device ushort*>(rec + QW4_NAX_GDN_KP_HI);
        device ushort* kp_lo = reinterpret_cast<device ushort*>(rec + QW4_NAX_GDN_KP_LO);
        for (uint dh = 0u; dh < 2u; ++dh) {
            for (uint e4 = tid; e4 < kQw4GdnC * 64u / 4u; e4 += kQw4PrepT) {
                const uint i   = e4 >> 4;
                const uint col = (e4 & 15u) * 4u;
                const uint d   = dh * 64u + col;
                const ulong pi = kq0 + ulong(i) * kq_row + d;
                float qh[4];
                float ql[4];
                float kh[4];
                float kl[4];
                qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qhi + pi), qh);
                qw4_unpack4(*reinterpret_cast<device const uint2*>(P.qlo + pi), ql);
                qw4_unpack4(*reinterpret_cast<device const uint2*>(P.khi + pi), kh);
                qw4_unpack4(*reinterpret_cast<device const uint2*>(P.klo + pi), kl);
                const float ek = tg_ek[i];
                ushort qa[4];
                ushort ka[4];
                ushort kb[4];
                for (uint q = 0u; q < 4u; ++q) {
                    const half hq = half((qh[q] + ql[q]) * kQw4P6rQs);
                    const float kv = kh[q] + kl[q];
                    h_a[i * 64u + col + q] = hq;
                    h_b[i * 64u + col + q] = half(kv);
                    qa[q] = as_type<ushort>(hq);
                    bfloat a;
                    bfloat b;
                    qw4_nax_split(kv * ek, a, b);
                    ka[q] = as_type<ushort>(a);
                    kb[q] = as_type<ushort>(b);
                }
                const uint e = i * QW4_GDN_DK + d;
                *reinterpret_cast<device uint2*>(qh16 + e)  = uint2(uint(qa[0]) | (uint(qa[1]) << 16), uint(qa[2]) | (uint(qa[3]) << 16));
                *reinterpret_cast<device uint2*>(kp_hi + e) = uint2(uint(ka[0]) | (uint(ka[1]) << 16), uint(ka[2]) | (uint(ka[3]) << 16));
                *reinterpret_cast<device uint2*>(kp_lo + e) = uint2(uint(kb[0]) | (uint(kb[1]) << 16), uint(kb[2]) | (uint(kb[3]) << 16));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_t.run(tHb, tHb, kk);
            op_t.run(tHa, tHb, qk);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // L (FP32, TG) and A16 = 2^8 Aqk (record); masks applied before exp as in _prep.
    {
        auto ah = op_t.template get_destination_cooperative_tensor<tsh, tsh, half>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
            if (!kk.is_valid_element(i)) {
                continue;
            }
            const auto cc = kk.get_multidimensional_index(i);
            const uint jj = uint(cc[0]);
            const uint ii = uint(cc[1]);
            const bool low = jj <= ii;
            const float dec = low ? precise::exp(tg_gam[ii] - tg_gam[jj]) : 0.0f;
            tg_L[ii * kQw4GdnC + jj] = (jj < ii) ? -((kk[i] * tg_beta[ii]) * dec) : 0.0f;
            ah[i] = half(low ? qk[i] * dec : 0.0f);
        }
        tensor<device half, extents<int, 64, 64>, tensor_inline> tA(reinterpret_cast<device half*>(rec + QW4_NAX_GDN_A_HI),
                                                                    extents<int, 64, 64>(), array<int, 2>{1, 64});
        ah.store(tA);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. T = (I - L)^-1 in place (identical to _prep: fixed FP32 order).
    if ((tid >> 5) < 4u) {
        const uint b = tid >> 5;
        const uint l = tid & 31u;
        threadgroup const float* Lb = tg_L + (16u * b) * kQw4GdnC + 16u * b;
        float col[16];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 16u; ++r) {
            float acc = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint m = 0u; m < r; ++m) {
                acc = fma(Lb[r * kQw4GdnC + m], col[m], acc);
            }
            col[r] = (r > l) ? acc : ((r == l) ? 1.0f : 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (l < 16u) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 16u; ++r) {
                tg_L[(16u * b + r) * kQw4GdnC + 16u * b + l] = col[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = 1u; a < 4u; ++a) {
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b   = e >> 8;
            const uint row = 16u * a + ((e >> 4) & 15u);
            const uint cj  = 16u * b + (e & 15u);
            float acc = 0.0f;
            for (uint m = 16u * b; m < 16u * a; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + m], tg_L[m * kQw4GdnC + cj], acc);
            }
            tg_X[e] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < a * 256u; e += kQw4PrepT) {
            const uint b = e >> 8;
            const uint r = (e >> 4) & 15u;
            const uint q = e & 15u;
            const uint row = 16u * a + r;
            float acc = 0.0f;
            for (uint m = 0u; m <= r; ++m) {
                acc = fma(tg_L[row * kQw4GdnC + 16u * a + m], tg_X[(b << 8) + (m << 4) + q], acc);
            }
            tg_L[row * kQw4GdnC + 16u * b + q] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. T = L + I into registers (thread owns elements e = tid + 256 s: row (tid >> 6) + 4 s, column tid & 63).
    float Treg[kQw4PrepTr];
    for (uint s = 0u; s < kQw4PrepTr; ++s) {
        const uint e = tid + kQw4PrepT * s;
        const uint i = e >> 6;
        const uint jj = e & 63u;
        Treg[s] = (i == jj) ? 1.0f : ((jj < i) ? tg_L[e] : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. U = (T diag(beta)) V (V exact BF16: 2-pass split BF16, identical to _prep).
    {
        threadgroup bfloat* t_hi = reinterpret_cast<threadgroup bfloat*>(tg_L);
        threadgroup bfloat* t_lo = t_hi + kQw4GdnC * kQw4GdnC;
        using ttg = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
        ttg tThi(t_hi, extents<int, 64, 64>(), array<int, 2>{1, 64});
        ttg tTlo(t_lo, extents<int, 64, 64>(), array<int, 2>{1, 64});
        constexpr auto desc_n = matmul2d_descriptor(64, 64, 64, false, false, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_n, execution_simdgroups<kQw4PrepSG>> op_n;
        using tdev_n = tensor<device bfloat, extents<int, 64, 64>, tensor_inline>;
        for (uint s = 0u; s < kQw4PrepTr; ++s) {
            const uint e = tid + kQw4PrepT * s;
            bfloat a;
            bfloat b;
            qw4_nax_split(Treg[s] * tg_beta[e & 63u], a, b);
            t_hi[e] = a;
            t_lo[e] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong v_row = ulong(p.hv) * QW4_GDN_DV;
        device bfloat* v0 = P.vpad + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV;
        device float* U = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_U);
        for (uint nh = 0u; nh < 2u; ++nh) {
            tdev_n tV(v0 + nh * 64u, extents<int, 64, 64>(), array<int, 2>{1, int(v_row)});
            auto ct = op_n.template get_destination_cooperative_tensor<ttg, tdev_n, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    ct[i] = 0.0f;
                }
            }
            op_n.run(tThi, tV, ct);
            op_n.run(tTlo, tV, ct);
            tensor<device float, extents<int, 64, 64>, tensor_inline> tU(U + nh * 64u, extents<int, 64, 64>(),
                                                                         array<int, 2>{1, int(QW4_GDN_DV)});
            ct.store(tU);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. W = T' Khat, T' = T diag(beta e^gamma) row-scaled by 2^-e_i (row amax -> [2^7, 2^8)): single-pass FP16.
    {
        const uint jj = tid & 63u;
        const float cj = tg_beta[jj] * tg_eq[jj];
        float tv[kQw4PrepTr];
        for (uint s = 0u; s < kQw4PrepTr; ++s) {
            tv[s] = Treg[s] * cj;
            const float rm = simd_max(abs(tv[s]));
            if (lane == 0u) {
                tg_rmax[(tid >> 6) + 4u * s][sg & 1u] = rm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < kQw4PrepTr; ++s) {
            const uint i = (tid >> 6) + 4u * s;
            const int ei = qw4_p6r_shift(max(tg_rmax[i][0], tg_rmax[i][1]), 8, 60);
            h_a[tid + kQw4PrepT * s] = half(tv[s] * qw4_p6r_pow2(-ei));
            if (jj == 0u) {
                aux[i] = qw4_p6r_pow2(ei);
            }
        }
    }
    {
        constexpr auto desc_w = matmul2d_descriptor(64, 64, 64, false, false, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_w, execution_simdgroups<kQw4PrepSG>> op_w;
        device half* w16 = reinterpret_cast<device half*>(rec + QW4_NAX_GDN_W_HI);
        for (uint nh = 0u; nh < 2u; ++nh) {
            for (uint e4 = tid; e4 < kQw4GdnC * 64u / 4u; e4 += kQw4PrepT) {
                const uint i   = e4 >> 4;
                const uint col = (e4 & 15u) * 4u;
                const ulong pi = kq0 + ulong(i) * kq_row + nh * 64u + col;
                float kh[4];
                float kl[4];
                qw4_unpack4(*reinterpret_cast<device const uint2*>(P.khi + pi), kh);
                qw4_unpack4(*reinterpret_cast<device const uint2*>(P.klo + pi), kl);
                for (uint q = 0u; q < 4u; ++q) {
                    h_b[i * 64u + col + q] = half(kh[q] + kl[q]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto ct = op_w.template get_destination_cooperative_tensor<tsh, tsh, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    ct[i] = 0.0f;
                }
            }
            op_w.run(tHa, tHb, ct);
            auto ch = op_w.template get_destination_cooperative_tensor<tsh, tsh, half>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    ch[i] = half(ct[i]);
                }
            }
            tensor<device half, extents<int, 64, 64>, tensor_inline> tW(w16 + nh * 64u, extents<int, 64, 64>(),
                                                                        array<int, 2>{1, int(QW4_GDN_DK)});
            ch.store(tW);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_prefill_nax_scan_p6r. Buffers / grid as qw4_gdn_prefill_nax_scan_p6p: (128 / SW, Hv) x 128.
// Per chunk: (a) S16 = S * 2^-eS | (b) d = W16 S16, o = QH16 S16 (1 pass each); V_new = U - 2^(eS + e_i) d
// | (c) o = e^gamma_i 2^(eS - 8) o + 2^(eV - 8) (A16 V16) | (d) S <- e^gamma_63 S + K'^T V_new (3-pass split
// BF16). Threadgroup memory 12 KiB + 32 B (V_new hi | lo alias S16).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_prefill_nax_scan_p6r(
    device uchar*             ws        [[buffer(0)]],
    device float*             state_in  [[buffer(1)]],
    device float*             state_out [[buffer(2)]],
    device ushort*            out       [[buffer(3)]],
    constant Qw4NaxGdnParams& p         [[buffer(4)]],
    uint2                     tg        [[threadgroup_position_in_grid]],
    uint                      sg        [[simdgroup_index_in_threadgroup]],
    uint                      lane      [[thread_index_in_simdgroup]])
{
    constexpr int SW  = int(QW4_NAX_GDN_SW); // 32
    constexpr int NSG = kQw4ScanSG;          // 4
    threadgroup half  s16[QW4_GDN_DK * SW];  // S * 2^-eS; V_new hi | lo (BF16 [64][SW] each) alias it
    threadgroup half  n16[kQw4GdnC * SW];    // V_new * 2^-eV
    threadgroup float red_s[NSG];
    threadgroup float red_v[NSG];
    threadgroup bfloat* n_hi = reinterpret_cast<threadgroup bfloat*>(s16);
    threadgroup bfloat* n_lo = n_hi + kQw4GdnC * SW;

    const uint slice = tg.x;
    const uint j     = tg.y;
    const Qw4GdnPlanes P = qw4_gdn_planes(ws, p);
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV + slice * uint(SW);

    using t_s16  = tensor<threadgroup half, extents<int, SW, 128>, tensor_inline>;
    using t_n    = tensor<threadgroup bfloat, extents<int, SW, 64>, tensor_inline>;
    using t_n16  = tensor<threadgroup half, extents<int, SW, 64>, tensor_inline>;
    using t_r128 = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    using t_h128 = tensor<device half, extents<int, 128, 64>, tensor_inline>;
    using t_h64  = tensor<device half, extents<int, 64, 64>, tensor_inline>;
    t_s16 tS16(s16, extents<int, SW, 128>(), array<int, 2>{1, SW});
    t_n   tNhi(n_hi, extents<int, SW, 64>(), array<int, 2>{1, SW});
    t_n   tNlo(n_lo, extents<int, SW, 64>(), array<int, 2>{1, SW});
    t_n16 tN16(n16, extents<int, SW, 64>(), array<int, 2>{1, SW});

    constexpr auto desc_s = matmul2d_descriptor(128, SW, 64, true, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_s, execution_simdgroups<NSG>> op_s;
    constexpr auto desc_o128 = matmul2d_descriptor(64, SW, 128, false, false, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o128, execution_simdgroups<NSG>> op_o128;
    constexpr auto desc_o64 = matmul2d_descriptor(64, SW, 64, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o64, execution_simdgroups<NSG>> op_o64;

    auto S = op_s.template get_destination_cooperative_tensor<t_r128, t_n, float>();
    {
        tensor<device float, extents<int, SW, 128>, tensor_inline> tS0(state_in + sbase, extents<int, SW, 128>(),
                                                                       array<int, 2>{1, int(QW4_GDN_DV)});
        S.load(tS0);
    }

    for (uint c = p.chunk0; c < p.n_chunks; ++c) {
        device uchar* rec = P.rec + (ulong(c) * p.hv + j) * QW4_NAX_GDN_REC_BYTES;
        t_h128 tW16(reinterpret_cast<device half*>(rec + QW4_NAX_GDN_W_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_h128 tQ16(reinterpret_cast<device half*>(rec + QW4_NAX_GDN_QP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKh(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_HI), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_r128 tKl(reinterpret_cast<device bfloat*>(rec + QW4_NAX_GDN_KP_LO), extents<int, 128, 64>(), array<int, 2>{1, 128});
        t_h64  tA16(reinterpret_cast<device half*>(rec + QW4_NAX_GDN_A_HI), extents<int, 64, 64>(), array<int, 2>{1, 64});
        device float* U = reinterpret_cast<device float*>(rec + QW4_NAX_GDN_U);
        device const float* aux = reinterpret_cast<device const float*>(rec + kQw4P6rRecAux);
        const float glast = reinterpret_cast<device const float*>(rec + QW4_NAX_GDN_GAM)[kQw4GdnC - 1u];

        // (a) S16 = S * 2^-eS (threadgroup-wide amax of this slice -> [2^14, 2^15)).
        float lm = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            if (S.is_valid_element(i)) {
                lm = max(lm, abs(S[i]));
            }
        }
        lm = simd_max(lm);
        if (lane == 0u) {
            red_s[sg] = lm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int eS = qw4_p6r_shift(max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3])), 15, 64);
        const float invS = qw4_p6r_pow2(eS);
        {
            const float scS = qw4_p6r_pow2(-eS);
            auto Sh = op_s.template get_destination_cooperative_tensor<t_r128, t_n, half>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    Sh[i] = half(S[i] * scS);
                }
            }
            Sh.store(tS16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (b) W S and (2^8 Qhat) S (single-pass FP16) -> V_new = U - W S (FP32); O rows -> 2^8 e^gamma_i Qhat S.
        auto d1 = op_o128.template get_destination_cooperative_tensor<t_h128, t_s16, float>();
        auto o  = op_o128.template get_destination_cooperative_tensor<t_h128, t_s16, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
            d1[i] = 0.0f;
            o[i]  = 0.0f;
        }
        op_o128.run(tW16, tS16, d1);
        op_o128.run(tQ16, tS16, o);
        lm = 0.0f;
        {
            auto ct_u = op_o128.template get_destination_cooperative_tensor<t_h128, t_s16, float>();
            tensor<device float, extents<int, SW, 64>, tensor_inline> tU(
                U + slice * uint(SW), extents<int, SW, 64>(), array<int, 2>{1, int(QW4_GDN_DV)});
            ct_u.load(tU);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
                if (d1.is_valid_element(i)) {
                    const uint r   = uint(d1.get_multidimensional_index(i)[1]);
                    const float vn = ct_u[i] - d1[i] * (invS * aux[r]);
                    d1[i] = vn;
                    lm = max(lm, abs(vn));
                    o[i] *= invS * aux[kQw4GdnC + r];
                }
            }
        }
        lm = simd_max(lm);
        if (lane == 0u) {
            red_v[sg] = lm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // all S16 reads done (aliased below); red_v published
        const int eV = qw4_p6r_shift(max(max(red_v[0], red_v[1]), max(red_v[2], red_v[3])), 15, 64);
        const float scV = qw4_p6r_pow2(-eV);
        {
            auto nh = op_o128.template get_destination_cooperative_tensor<t_h128, t_s16, bfloat>();
            auto nl = op_o128.template get_destination_cooperative_tensor<t_h128, t_s16, bfloat>();
            auto n6 = op_o128.template get_destination_cooperative_tensor<t_h128, t_s16, half>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < d1.get_capacity(); ++i) {
                if (d1.is_valid_element(i)) {
                    bfloat a;
                    bfloat b;
                    qw4_nax_split(d1[i], a, b);
                    nh[i] = a;
                    nl[i] = b;
                    n6[i] = half(d1[i] * scV);
                }
            }
            nh.store(tNhi);
            nl.store(tNlo);
            n6.store(tN16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (c) O = 2^(eV - 8) ( 2^-eV (2^8 Q' S) + A16 V16 ) -> out (valid rows only).
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o.get_capacity(); ++i) {
            o[i] *= scV;
        }
        op_o64.run(tA16, tN16, o);
        {
            const float post = qw4_p6r_pow2(eV) * kQw4P6rQsInv;
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                o[i] *= post;
            }
        }
        if ((c + 1u) * kQw4GdnC <= p.tokens) {
            auto ob = op_o128.template get_destination_cooperative_tensor<t_h128, t_s16, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (o.is_valid_element(i)) {
                    ob[i] = qw4_nax_bf(o[i]);
                }
            }
            tensor<device bfloat, extents<int, SW, 64>, tensor_inline> tO(
                reinterpret_cast<device bfloat*>(out) + (ulong(c) * kQw4GdnC * p.hv + j) * QW4_GDN_DV + slice * uint(SW),
                extents<int, SW, 64>(), array<int, 2>{1, int(p.hv * QW4_GDN_DV)});
            ob.store(tO);
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o.get_capacity(); ++i) {
                if (!o.is_valid_element(i)) {
                    continue;
                }
                const auto cc = o.get_multidimensional_index(i);
                const uint t = c * kQw4GdnC + uint(cc[1]);
                if (t < p.tokens) {
                    out[(ulong(t) * p.hv + j) * QW4_GDN_DV + slice * uint(SW) + uint(cc[0])] = qw4_f2bf(o[i]);
                }
            }
        }

        // (d) S <- e^gamma_63 S + K'^T V_new (3-pass split BF16, as _scan_p6p).
        const float sdec = precise::exp(glast);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            S[i] *= sdec;
        }
        op_s.run(tKh, tNhi, S);
        op_s.run(tKh, tNlo, S);
        op_s.run(tKl, tNhi, S);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<device float, extents<int, SW, 128>, tensor_inline> tS1(state_out + sbase, extents<int, SW, 128>(),
                                                                   array<int, 2>{1, int(QW4_GDN_DV)});
    S.store(tS1);
}


// shaders/nemochonk/nc_gdp_wy_prefill_nax.metal — NemoChonk GDP (rank-3 Householder gated delta product)
// chunk-parallel Compact-WY prefill on M5 NAX (`bfloat x bfloat -> float`), compiled -ffast-math by file name.
// Prefill only: results match `nc_gdp_householder_step` to rel_l2 < 2e-3, not bit for bit.
// Rollback: `DYNAMO_NO_NC_W10_GDP_WY=1`. Never used with `strict_rows_exact`, verify rows or a pending tape replay.
//
// A chunk is <= 16 tokens = 48 sub-steps (j = 3 t + r), aligned to absolute multiples of 16 positions. With
// G_t = inclusive prefix sum of the log gates, rk = 1 / ||k||, D_j = e^{G_t} rk_j and
//   L_ij = beta_i rk_i rk_j e^{G_ti - G_tj} (k_i . k_j)    (j < i),        A = (I + L)^{-1},  B = diag(beta)
//   P_tj = rk_q_t / sqrt(128) rk_j e^{G_t - G_tj} (q_t . k_j)              (j <= 3 t + 2)
// the chunk is
//   R = V_raw - D (K_raw S^T),  V' = (A B) R,  o_t = e^{G_t} rq_t / sqrt(128) (S q_t) + (P A B) R,
//   S <- e^{G_last} S + V'^T diag(e^{G_last - G_tj} rk_j) K_raw.
//
//   nc_gdp_wy_prep_nax : everything independent of S, one TG per (chunk, head) -> [A B ; P A B] as BF16 hi / lo,
//                        G, rk, rq. All chunks of all sequences run in parallel.
//   nc_gdp_wy_scan_nax : one TG per (16 state rows, head, sequence) sweeps the sequence's chunks in order.
//
// Stored matrices order sub-steps as s = 16 r + t ("storage order"): for a fixed r the rows are consecutive tokens,
// and simdgroup r of the scan owns exactly reflection r. Only the triangular solve walks natural order.

#include "nc_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant uint  kNcWyRows       = 64u;              // 48 k sub-steps + 16 q tokens
constant uint  kNcWyM          = NC_GDP_WY_M;      // 48
constant float kNcWyInvSqrtDk  = 0.08838834764831845f;  // 1 / sqrt(128)
constant float kNcWyMinLogG    = -1.0e4f;

static inline ushort nc_wy_lo(float x, ushort hi) {
    return nc_f2bf(x - nc_bf2f(hi));
}

// Storage index s = 16 r + t <-> natural sub-step j = 3 t + r.
static inline uint nc_wy_nat(uint s) { return 3u * (s & 15u) + (s >> 4); }
static inline uint nc_wy_sto(uint j) { return (j % 3u) * 16u + j / 3u; }

// Stage the chunk's K (storage order, rows 0..47) and Q (rows 48..63) rows into a [64][128] BF16 tile.
static inline void nc_wy_stage_kq(
    threadgroup uint4*   dst,
    device const ushort* q,
    device const ushort* k,
    uint                 t0,
    uint                 n,
    uint                 nh,
    uint                 h,
    uint                 tid)
{
    for (uint idx = tid; idx < kNcWyRows * 16u; idx += 128u) {
        const uint row = idx >> 4;
        const uint u   = idx & 15u;
        const uint t   = row & 15u;
        uint4 val = uint4(0u);
        if (t < n) {
            const ulong th = ulong(t0 + t) * nh + h;
            device const ushort* src = (row < kNcWyM) ? k + (th * 3ul + (row >> 4)) * NC_GDP_DK : q + th * NC_GDP_DK;
            val = reinterpret_cast<device const uint4*>(src)[u];
        }
        dst[row * 16u + u] = val;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Pass 1. Grid: (num_chunks, num_heads) x 128 threads (4 simdgroups). ~29 KiB threadgroup memory.
// ---------------------------------------------------------------------------------------------------------
kernel void nc_gdp_wy_prep_nax(
    device const ushort*    q       [[buffer(0)]],
    device const ushort*    k       [[buffer(1)]],
    device const ushort*    decay   [[buffer(2)]],
    device const ushort*    beta    [[buffer(3)]],
    device const float*     a_log   [[buffer(4)]],
    device const float*     dt_bias [[buffer(5)]],
    device const uint2*     chunks  [[buffer(6)]],  // {first row, tokens}
    device uchar*           ws      [[buffer(7)]],
    constant NcGdpWyParams& p       [[buffer(8)]],
    uint2                   tg      [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 s_raw4[kNcWyRows * NC_GDP_DK / 8u];  // 16 KiB: raw BF16 [64][128], later F32 A^T [48][48]
    threadgroup float  s_lp[kNcWyRows * kNcWyM];            // 12 KiB: L [48][48] | P [16][48]
    threadgroup float  s_g[16];
    threadgroup float  s_rk[kNcWyRows];
    threadgroup float  s_bt[kNcWyM];

    const uint h = tg.y;
    if (tg.x >= p.num_chunks || h >= p.num_heads) return;
    const uint t0 = chunks[tg.x].x;
    const uint n  = chunks[tg.x].y;
    const uint nh = p.num_heads;

    threadgroup bfloat* s_raw = reinterpret_cast<threadgroup bfloat*>(s_raw4);
    nc_wy_stage_kq(reinterpret_cast<threadgroup uint4*>(s_raw4), q, k, t0, n, nh, h, tid);

    if (tid < 16u) {
        float g = 0.0f;
        if (tid < n) {
            const float ld = -precise::exp(a_log[h]) * nc_softplus(nc_bf2f(decay[ulong(t0 + tid) * nh + h]) + dt_bias[h]);
            g = max(ld, kNcWyMinLogG);
        }
        s_g[tid] = g;
    }
    if (tid < kNcWyM) {
        const uint t = tid & 15u;
        s_bt[tid] = (t < n) ? nc_sigmoid(nc_bf2f(beta[(ulong(t0 + t) * nh + h) * 3ul + (tid >> 4)])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint t = 0u; t < 16u; ++t) {
            acc += s_g[t];
            s_g[t] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Gram [64][64] = [K ; Q] [K ; Q]^T; simdgroup `sg` owns rows [16 sg, 16 sg + 16). Exact BF16 products.
    {
        constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using ta = tensor<threadgroup bfloat, extents<int, 128, 16>, tensor_inline>;
        using tb = tensor<threadgroup bfloat, extents<int, 128, 64>, tensor_inline>;
        ta tA(s_raw + sg * 16u * NC_GDP_DK, extents<int, 128, 16>());
        tb tB(s_raw, extents<int, 128, 64>());
        auto acc = op.template get_destination_cooperative_tensor<ta, tb, float>();
        op.run(tA, tB, acc);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto c   = acc.get_multidimensional_index(i);
            const uint col = uint(c[0]);
            const uint row = sg * 16u + uint(c[1]);
            if (col == row) s_rk[row] = ((row & 15u) < n) ? precise::rsqrt(acc[i] + p.l2_eps) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto c   = acc.get_multidimensional_index(i);
            const uint col = uint(c[0]);
            const uint row = sg * 16u + uint(c[1]);
            if (col >= kNcWyM) continue;
            const uint t  = row & 15u;
            const uint tc = col & 15u;
            float val = 0.0f;
            if (t < n) {
                const float common_f = s_rk[row] * s_rk[col] * exp(min(s_g[t] - s_g[tc], 0.0f)) * acc[i];
                if (row < kNcWyM) {
                    if (nc_wy_nat(col) < nc_wy_nat(row)) val = s_bt[row] * common_f;
                } else if (nc_wy_nat(col) <= 3u * t + 2u) {
                    val = kNcWyInvSqrtDk * common_f;
                }
            }
            s_lp[row * kNcWyM + col] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // `s_raw` is dead: A^T reuses its storage

    // A = (I + L)^{-1} by forward substitution; thread j owns natural column j (row nc_wy_sto(j) of A^T).
    threadgroup float* s_at = reinterpret_cast<threadgroup float*>(s_raw4);
    if (tid < kNcWyM) {
        const uint sj = nc_wy_sto(tid);
        threadgroup float* aj = s_at + sj * kNcWyM;
        for (uint e = 0u; e < kNcWyM; ++e) aj[e] = (e == sj) ? 1.0f : 0.0f;
        for (uint i = tid + 1u; i < 3u * n; ++i) {
            const uint si = nc_wy_sto(i);
            threadgroup const float* li = s_lp + si * kNcWyM;
            float acc = 0.0f;
            for (uint l = tid; l < i; ++l) {
                const uint sl = nc_wy_sto(l);
                acc = fma(li[sl], aj[sl], acc);
            }
            aj[si] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar*  rec = ws + (ulong(tg.x) * nh + h) * NC_GDP_WY_REC_BYTES;
    device ushort* thi = reinterpret_cast<device ushort*>(rec);
    device ushort* tlo = thi + kNcWyRows * kNcWyM;
    for (uint e = tid; e < kNcWyRows * kNcWyM; e += 128u) {
        const uint row = e / kNcWyM;
        const uint col = e % kNcWyM;
        threadgroup const float* aj = s_at + col * kNcWyM;  // aj[l] = A[l][col]
        float v;
        if (row < kNcWyM) {
            v = aj[row];
        } else {
            v = 0.0f;
            for (uint l = 0u; l < kNcWyM; ++l) v = fma(s_lp[row * kNcWyM + l], aj[l], v);
        }
        v *= s_bt[col];
        const ushort hi = nc_f2bf(v);
        thi[e] = hi;
        tlo[e] = nc_wy_lo(v, hi);
    }
    device float* gates = reinterpret_cast<device float*>(rec + NC_GDP_WY_GATES_OFF);
    if (tid < 16u) gates[tid] = s_g[tid];
    if (tid < kNcWyRows) gates[16u + tid] = s_rk[tid];  // rk [48] then rq [16]
}

// ---------------------------------------------------------------------------------------------------------
// Pass 2. Grid: (4, num_heads, num_seqs) x 128 threads (4 simdgroups). 28 KiB threadgroup memory.
// A TG owns 16 of the 64 state rows. S [16][128] lives across chunks in the op3 cooperative tensor (FP32,
// 16 floats per thread; simdgroup `sg` holds k columns [32 sg, 32 sg + 32)).
// ---------------------------------------------------------------------------------------------------------
kernel void nc_gdp_wy_scan_nax(
    device const ushort*    q      [[buffer(0)]],
    device const ushort*    k      [[buffer(1)]],
    device const ushort*    v      [[buffer(2)]],
    device uchar*           ws     [[buffer(3)]],
    device float*           state  [[buffer(4)]],
    device const uint2*     chunks [[buffer(5)]],
    device const int4*      seqs   [[buffer(6)]],  // {first chunk, chunks, state record in, state record out}
    device ushort*          out    [[buffer(7)]],
    constant NcGdpWyParams& p      [[buffer(8)]],
    uint3                   tg     [[threadgroup_position_in_grid]],
    uint                    tid    [[thread_index_in_threadgroup]],
    uint                    sg     [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 s_kq4[kNcWyRows * NC_GDP_DK / 8u];  // 16 KiB: raw BF16 [K ; Q]
    threadgroup bfloat s_shi[16 * 128];                    //  4 KiB
    threadgroup bfloat s_slo[16 * 128];                    //  4 KiB
    threadgroup bfloat s_rhi[16 * 48];                     //  R^T, then diag-scaled V'^T: [v][s]
    threadgroup bfloat s_rlo[16 * 48];
    threadgroup float  s_o[16 * 16];                       //  S q term: [t][v]

    const uint h = tg.y;
    if (tg.x >= 4u || h >= p.num_heads || tg.z >= p.num_seqs) return;
    const int4 seq = seqs[tg.z];
    if (seq.y <= 0) return;
    const uint nh = p.num_heads;
    const uint v0 = tg.x * 16u;
    const ulong head_off = (ulong(h) * NC_GDP_DV + v0) * NC_GDP_DK;

    threadgroup bfloat* s_kq = reinterpret_cast<threadgroup bfloat*>(s_kq4);

    using ts_t  = tensor<threadgroup bfloat, extents<int, 128, 16>, tensor_inline>;  // 16 rows x K=128
    using trt_t = tensor<threadgroup bfloat, extents<int, 48, 16>, tensor_inline>;   // 16 rows x K=48
    using tk_t  = tensor<threadgroup bfloat, extents<int, 32, 48>, tensor_inline>;   // K=48 rows x 32 cols
    using tt_t  = tensor<device bfloat, extents<int, 48, 16>, tensor_inline>;        // 16 rows x K=48

    constexpr auto d1 = matmul2d_descriptor(16, 16, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d2 = matmul2d_descriptor(16, 16, 48, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d3 = matmul2d_descriptor(16, 32, 48, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d2, execution_simdgroup> op2;
    matmul2d<d3, execution_simdgroup> op3;

    auto st = op3.template get_destination_cooperative_tensor<trt_t, tk_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < st.get_capacity(); ++i) {
        if (!st.is_valid_element(i)) continue;
        const auto c   = st.get_multidimensional_index(i);
        const uint col = sg * 32u + uint(c[0]);
        const uint row = uint(c[1]);
        st[i] = (seq.z >= 0) ? state[ulong(uint(seq.z)) * p.state_stride_floats + head_off + row * NC_GDP_DK + col]
                             : 0.0f;
    }

    const uint c_end = uint(seq.x) + uint(seq.y);
    for (uint ci = uint(seq.x); ci < c_end; ++ci) {
        const uint t0 = chunks[ci].x;
        const uint n  = chunks[ci].y;
        device uchar*  rec = ws + (ulong(ci) * nh + h) * NC_GDP_WY_REC_BYTES;
        device bfloat* thi = reinterpret_cast<device bfloat*>(rec);
        device bfloat* tlo = thi + kNcWyRows * kNcWyM;
        device const float* gg = reinterpret_cast<device const float*>(rec + NC_GDP_WY_GATES_OFF);
        device const float* rk = gg + 16;

        threadgroup_barrier(mem_flags::mem_threadgroup);  // previous chunk's readers are done
        nc_wy_stage_kq(reinterpret_cast<threadgroup uint4*>(s_kq4), q, k, t0, n, nh, h, tid);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < st.get_capacity(); ++i) {
            if (!st.is_valid_element(i)) continue;
            const auto c   = st.get_multidimensional_index(i);
            const uint at  = uint(c[1]) * NC_GDP_DK + sg * 32u + uint(c[0]);
            const float x  = st[i];
            const ushort hi = nc_f2bf(x);
            s_shi[at] = as_type<bfloat>(hi);
            s_slo[at] = as_type<bfloat>(nc_wy_lo(x, hi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (1) [K ; Q] S^T : simdgroup `sg` owns rows [16 sg, 16 sg + 16) (reflection sg, or the q rows).
        {
            tensor<threadgroup bfloat, extents<int, 128, 16>, tensor_inline> tA(s_kq + sg * 16u * NC_GDP_DK,
                                                                               extents<int, 128, 16>());
            ts_t tHi(s_shi, extents<int, 128, 16>());
            ts_t tLo(s_slo, extents<int, 128, 16>());
            auto acc = op1.template get_destination_cooperative_tensor<ts_t, ts_t, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            }
            op1.run(tA, tHi, acc);
            op1.run(tA, tLo, acc);

            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                const auto c  = acc.get_multidimensional_index(i);
                const uint vc = uint(c[0]);
                const uint t  = uint(c[1]);
                if (sg < 3u) {
                    const uint s = sg * 16u + t;
                    float r = 0.0f;
                    if (t < n) {
                        const float vr = nc_bf2f(v[((ulong(t0 + t) * nh + h) * 3ul + sg) * NC_GDP_DV + v0 + vc]);
                        r = vr - exp(gg[t]) * rk[s] * acc[i];
                    }
                    const ushort hi = nc_f2bf(r);
                    s_rhi[vc * 48u + s] = as_type<bfloat>(hi);
                    s_rlo[vc * 48u + s] = as_type<bfloat>(nc_wy_lo(r, hi));
                } else {
                    s_o[t * 16u + vc] = (t < n) ? rk[kNcWyM + t] * kNcWyInvSqrtDk * exp(gg[t]) * acc[i] : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (2) [A B ; P A B] R : simdgroups 0..2 -> V' (storage rows), simdgroup 3 -> the token outputs.
        {
            tt_t tThi(thi + sg * 16u * kNcWyM, extents<int, 48, 16>());
            tt_t tTlo(tlo + sg * 16u * kNcWyM, extents<int, 48, 16>());
            trt_t tRhi(s_rhi, extents<int, 48, 16>());
            trt_t tRlo(s_rlo, extents<int, 48, 16>());
            auto acc = op2.template get_destination_cooperative_tensor<tt_t, trt_t, float>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                const auto c = acc.get_multidimensional_index(i);
                acc[i] = (sg == 3u) ? s_o[uint(c[1]) * 16u + uint(c[0])] : 0.0f;
            }
            op2.run(tThi, tRhi, acc);
            op2.run(tThi, tRlo, acc);
            op2.run(tTlo, tRhi, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup has read R

            const float g_last = gg[n - 1u];
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                const auto c  = acc.get_multidimensional_index(i);
                const uint vc = uint(c[0]);
                const uint t  = uint(c[1]);
                if (sg < 3u) {
                    const uint s = sg * 16u + t;
                    const float x = (t < n) ? acc[i] * exp(min(g_last - gg[t], 0.0f)) * rk[s] : 0.0f;
                    const ushort hi = nc_f2bf(x);
                    s_rhi[vc * 48u + s] = as_type<bfloat>(hi);
                    s_rlo[vc * 48u + s] = as_type<bfloat>(nc_wy_lo(x, hi));
                } else if (t < n) {
                    out[(ulong(t0 + t) * nh + h) * NC_GDP_DV + v0 + vc] = nc_f2bf(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (3) S <- e^{G_last} S + V'^T_scaled K
        const float e_last = exp(gg[n - 1u]);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < st.get_capacity(); ++i) {
            if (st.is_valid_element(i)) st[i] = st[i] * e_last;
        }
        {
            trt_t tVhi(s_rhi, extents<int, 48, 16>());
            trt_t tVlo(s_rlo, extents<int, 48, 16>());
            tk_t tK(s_kq + sg * 32u, extents<int, 32, 48>(), array<int, 2>{1, int(NC_GDP_DK)});
            op3.run(tVhi, tK, st);
            op3.run(tVlo, tK, st);
        }

        // R1 single-pass prefix-cache mid-chunk checkpoint: dump FP32 state S at the exact 16-row WY boundary
        // without splitting the prompt into two passes or reloading state from memory.
        if (p.ckpt_rec >= 0 && tg.z == p.ckpt_seq && (ci + 1u) == p.ckpt_chunk) {
            const ulong cb = ulong(uint(p.ckpt_rec)) * p.state_stride_floats + head_off;
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < st.get_capacity(); ++i) {
                if (!st.is_valid_element(i)) continue;
                const auto c = st.get_multidimensional_index(i);
                state[cb + uint(c[1]) * NC_GDP_DK + sg * 32u + uint(c[0])] = st[i];
            }
        }
    }

    if (seq.w >= 0) {
        const ulong ob = ulong(uint(seq.w)) * p.state_stride_floats + head_off;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < st.get_capacity(); ++i) {
            if (!st.is_valid_element(i)) continue;
            const auto c = st.get_multidimensional_index(i);
            state[ob + uint(c[1]) * NC_GDP_DK + sg * 32u + uint(c[0])] = st[i];
        }
    }
}

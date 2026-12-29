// shaders/nemochonk/nc_dsa_prefill_nax.metal — NemoChonk DSA prefill on the M5 NAX (W7), compiled -ffast-math
// by file name. Three kernels, all over a "run": rows of ONE slot at consecutive positions run_pos0 + r.
//
//   nc_dsa_score_nax_*       Lightning Indexer scores (same formula as nc_dsa_idx_scores)
//   nc_mqa_prefill_nax_dense_*   attention over [0, pos]          (rows with pos + 1 <= topk, "Dense-2K")
//   nc_mqa_prefill_nax_sparse_*  attention over the row's topk positions (rows with pos + 1 > topk)
//
// Tiling follows the measured qw4 QSA / attention NAX kernels. Requirements checked by the dispatcher:
// page_tokens % 64 == 0 (key blocks never straddle a page) and kv_head_dim in {128, 256}.
// Fast-math rules: masks are finite (-1e30) with explicit selects, never infinities.

#include "nc_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant constexpr float kNcNaxNegBig = -1.0e30f;
constant constexpr float kNcNaxLog2e  = 1.4426950408889634f;

static inline ulong nc_nax_row(device const int* pt_row, uint pos, uint page_tokens) {
    return ulong(uint(pt_row[pos / page_tokens])) * page_tokens + pos % page_tokens;
}

// ---------------------------------------------------------------------------------------------------------
// score[r, j] = sum_h (w[r, h] * weights_scale) * max(0, q[r, h] . ik[j])   for j <= run_pos0 + r
// Entries past the row's own position are unspecified: nc_dsa_idx_select only reads j <= pos.
// Grid: (ceil(L_max / 64), ceil(rows / BM)) x 128 threads
// ---------------------------------------------------------------------------------------------------------
template <int BM>
static inline void nc_dsa_score_nax_impl(
    device bfloat* q_idx, device const ushort* w_idx, device bfloat* ik_slab, device const int* page_table,
    device float* scores, constant NcDsaIdxParams& p, uint2 tg)
{
    constexpr uint BN = 64u;
    const uint row0 = tg.y * uint(BM);
    const uint j0   = tg.x * BN;
    if (row0 >= p.num_tokens) return;
    const uint nrows = min(uint(BM), p.num_tokens - row0);
    if (j0 > p.run_pos0 + row0 + nrows - 1u || j0 >= p.scores_stride) return;  // fully causal-masked tile

    device const int* pt_row = page_table + ulong(p.run_slot) * p.max_pages_per_slot;
    const int IHD = int(p.idx_head_dim);
    const int qs  = int(p.idx_n_heads * p.idx_head_dim);
    device bfloat* kp = ik_slab + nc_nax_row(pt_row, j0, p.page_tokens) * p.idx_head_dim;
    device bfloat* qp = q_idx + ulong(row0) * uint(qs);

    constexpr auto desc = matmul2d_descriptor(BM, int(BN), static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ten = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    ten tK(kp, dextents<int, 2>(IHD, int(BN)), array<int, 2>{1, IHD});
    auto part = op.template get_destination_cooperative_tensor<ten, ten, float>();
    auto acc  = op.template get_destination_cooperative_tensor<ten, ten, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint h = 0u; h < p.idx_n_heads; ++h) {
        ten tQ(qp + ulong(h) * p.idx_head_dim, dextents<int, 2>(IHD, int(nrows)), array<int, 2>{1, qs});
        op.run(tQ, tK, part);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (!part.is_valid_element(i)) continue;
            const uint m = uint(part.get_multidimensional_index(i)[1]);
            if (m >= nrows) continue;
            const float w = nc_bf2f(w_idx[ulong(row0 + m) * p.idx_n_heads + h]) * p.weights_scale;
            acc[i] += w * max(part[i], 0.0f);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto c = acc.get_multidimensional_index(i);
        const uint j = j0 + uint(c[0]);
        const uint m = uint(c[1]);
        if (m >= nrows || j >= p.scores_stride) continue;
        scores[ulong(row0 + m) * p.scores_stride + j] = acc[i];
    }
}

kernel void nc_dsa_score_nax(
    device bfloat*           q_idx      [[buffer(0)]],
    device const ushort*     w_idx      [[buffer(1)]],
    device bfloat*           ik_slab    [[buffer(2)]],
    device const int*        page_table [[buffer(3)]],
    device float*            scores     [[buffer(4)]],
    constant NcDsaIdxParams& p          [[buffer(5)]],
    uint2                    tg         [[threadgroup_position_in_grid]])
{
    nc_dsa_score_nax_impl<64>(q_idx, w_idx, ik_slab, page_table, scores, p, tg);
}

// ---------------------------------------------------------------------------------------------------------
// Dense causal attention: threadgroup = (32 query rows, head h), absolute 32-key blocks, 8 simdgroups.
//   S = Q K^T: simdgroup s owns 16 rows (s & 1) x 16 keys ((s >> 1) & 1) over half the dims (s >> 2)
//   O += P V : simdgroup s owns 16 rows (s & 1) x a quarter of the dims (s >> 1)
// Grid: (ceil(rows / 32), num_q_heads) x 256 threads
// ---------------------------------------------------------------------------------------------------------
template <uint HD>
static inline void nc_mqa_dense_impl(
    device bfloat* q, device bfloat* k_slab, device bfloat* v_slab, device const int* page_table,
    device ushort* out, constant NcDsaMqaParams& p,
    threadgroup float (&s_part)[2][32][32], threadgroup bfloat (&p_tg)[32][32],
    threadgroup bfloat (&v_tg)[32][HD], threadgroup float (&row_m)[32],
    threadgroup float (&row_l)[32], threadgroup float (&row_f)[32],
    uint2 tg, uint2 grid, uint tid, uint sg)
{
    constexpr int DH = int(HD / 2u);
    constexpr int DQ = int(HD / 4u);
    const uint r0 = (grid.x - 1u - tg.x) * 32u;  // latest (longest) query blocks first
    const uint h  = tg.y;
    if (r0 >= p.num_tokens || h >= p.num_q_heads) return;
    const uint nq     = min(32u, p.num_tokens - r0);
    const uint t0     = p.run_pos0 + r0;
    const uint t_last = t0 + nq - 1u;
    const uint n_kb   = t_last / 32u + 1u;
    const uint q_rs   = p.num_q_heads * HD;
    const float c     = p.attn_scale * kNcNaxLog2e;
    device const int* pt_row = page_table + ulong(p.run_slot) * p.max_pages_per_slot;

    if (tid < 32u) {
        row_m[tid] = kNcNaxNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    device bfloat* qb = q + ulong(r0) * q_rs + ulong(h) * HD;
    const uint qk_rb = sg & 1u;
    const uint qk_cb = (sg >> 1) & 1u;
    const uint qk_dh = sg >> 2;
    const uint qk_nr = (qk_rb * 16u < nq) ? min(16u, nq - qk_rb * 16u) : 0u;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, DH, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    using ten_q  = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using ten_k  = tensor<device bfloat, extents<int, DH, 16>, tensor_inline>;
    ten_q tQ(qb + ulong(qk_rb * 16u) * q_rs + qk_dh * uint(DH), dextents<int, 2>(DH, int(max(qk_nr, 1u))),
             array<int, 2>{1, int(q_rs)});

    const uint pv_rb = sg & 1u;
    const uint pv_dq = sg >> 1;
    constexpr auto pv_desc = matmul2d_descriptor(16, DQ, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using ten_vd = tensor<device bfloat, extents<int, DQ, 32>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, DQ, 32>, tensor_inline>;
    ten_p tP(&p_tg[pv_rb * 16u][0], extents<int, 32, 16>(), array<int, 2>{1, 32});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vd, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_kb; ++kb) {
        const uint  key0    = kb * 32u;
        const ulong kv0     = nc_nax_row(pt_row, key0, p.page_tokens) * HD;
        const bool  partial = key0 + 31u > t_last;  // block holds slots no row of this TG may read

        if (qk_nr > 0u) {
            ten_k tK(k_slab + kv0 + ulong(qk_cb * 16u) * HD + qk_dh * uint(DH), extents<int, DH, 16>(),
                     array<int, 2>{1, int(HD)});
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[qk_dh][qk_rb * 16u][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, 32});
            auto s_ct = qk_op.template get_destination_cooperative_tensor<ten_q, ten_k, float>();
            qk_op.run(tQ, tK, s_ct);
            s_ct.store(tS);
        }
        if (partial) {
            // Zero V rows past t_last so an unwritten slot (possibly NaN) never reaches P V.
            for (uint u = tid; u < 32u * (HD / 8u); u += 256u) {
                const uint kk = u / (HD / 8u);
                const uint dd = (u % (HD / 8u)) * 8u;
                uint4 v = uint4(0u);
                if (key0 + kk <= t_last) {
                    v = *reinterpret_cast<device const uint4*>(v_slab + kv0 + ulong(kk) * HD + dd);
                }
                *reinterpret_cast<threadgroup uint4*>(&v_tg[kk][dd]) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {   // online softmax: 8 threads per row, 4 keys each
            const uint lr  = tid >> 3;
            const uint sub = tid & 7u;
            float sv[4];
            float tmax = kNcNaxNegBig;
            for (uint j = 0u; j < 4u; ++j) {
                const uint kk  = sub * 4u + j;
                const bool vis = (lr < nq) && (key0 + kk <= t0 + lr);
                const float s  = vis ? (s_part[0][lr][kk] + s_part[1][lr][kk]) * c : kNcNaxNegBig;
                sv[j] = s;
                tmax  = max(tmax, s);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const float m_new = max(m_old, tmax);
            const float fac   = exp2(m_old - m_new);
            float lsum = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const ushort pb = nc_f2bf((sv[j] > -1.0e29f) ? exp2(sv[j] - m_new) : 0.0f);
                p_tg[lr][sub * 4u + j] = as_type<bfloat>(pb);
                lsum += nc_bf2f(pb);
            }
            lsum += simd_shuffle_xor(lsum, ushort(1));
            lsum += simd_shuffle_xor(lsum, ushort(2));
            lsum += simd_shuffle_xor(lsum, ushort(4));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0u) {
                row_m[lr] = m_new;
                row_l[lr] = fma(row_l[lr], fac, lsum);
                row_f[lr] = fac;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (!o_ct.is_valid_element(i)) continue;
            o_ct[i] *= row_f[pv_rb * 16u + uint(o_ct.get_multidimensional_index(i)[1])];
        }
        if (!partial) {
            ten_vd tV(v_slab + kv0 + pv_dq * uint(DQ), extents<int, DQ, 32>(), array<int, 2>{1, int(HD)});
            pv_op.run(tP, tV, o_ct);
        } else {
            ten_vt tV(&v_tg[0][pv_dq * uint(DQ)], extents<int, DQ, 32>(), array<int, 2>{1, int(HD)});
            pv_op.run(tP, tV, o_ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) continue;
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = pv_rb * 16u + uint(cc[1]);
        const uint d   = pv_dq * uint(DQ) + uint(cc[0]);
        if (row >= nq) continue;
        out[ulong(r0 + row) * q_rs + ulong(h) * HD + d] = nc_f2bf(precise::divide(o_ct[i], row_l[row]));
    }
}

#define NC_MQA_DENSE_ARGS    \
    device bfloat* q [[buffer(0)]], device bfloat* k_slab [[buffer(1)]], device bfloat* v_slab [[buffer(2)]], \
    device const int* page_table [[buffer(3)]], device const int* topk_pos [[buffer(4)]], \
    device ushort* out [[buffer(5)]], constant NcDsaMqaParams& p [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]

kernel void nc_mqa_prefill_nax_dense_hd256(NC_MQA_DENSE_ARGS)
{
    threadgroup float  s_part[2][32][32];
    threadgroup bfloat p_tg[32][32];
    threadgroup bfloat v_tg[32][256u];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_f[32];
    nc_mqa_dense_impl<256u>(q, k_slab, v_slab, page_table, out, p, s_part, p_tg, v_tg, row_m, row_l, row_f,
                          tg, grid, tid, sg);
}

kernel void nc_mqa_prefill_nax_dense_hd128(NC_MQA_DENSE_ARGS)
{
    threadgroup float  s_part[2][32][32];
    threadgroup bfloat p_tg[32][32];
    threadgroup bfloat v_tg[32][128u];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_f[32];
    nc_mqa_dense_impl<128u>(q, k_slab, v_slab, page_table, out, p, s_part, p_tg, v_tg, row_m, row_l, row_f,
                          tg, grid, tid, sg);
}

#undef NC_MQA_DENSE_ARGS

// ---------------------------------------------------------------------------------------------------------
// Sparse attention: threadgroup = (token r, 16-head group). The heads share the token's topk positions
// (single KV head), gathered 16 keys at a time; simdgroup s owns a quarter of the dims.
// Grid: (rows, ceil(num_q_heads / 16)) x 128 threads
// ---------------------------------------------------------------------------------------------------------
template <uint HD>
static inline void nc_mqa_sparse_impl(
    device bfloat* q, device const ushort* k_slab, device const ushort* v_slab, device const int* page_table,
    device const int* topk_pos, device ushort* out, constant NcDsaMqaParams& p,
    threadgroup bfloat (&k_tg)[16][HD], threadgroup bfloat (&v_tg)[16][HD],
    threadgroup float (&s_part)[4][16][16], threadgroup bfloat (&p_tg)[16][16],
    threadgroup float (&row_m)[16], threadgroup float (&row_l)[16], threadgroup float (&row_f)[16],
    uint2 tg, uint tid, uint sg)
{
    constexpr int DQ = int(HD / 4u);
    const uint r  = tg.x;
    const uint h0 = tg.y * 16u;
    if (r >= p.num_tokens || h0 >= p.num_q_heads) return;
    const uint G    = min(16u, p.num_q_heads - h0);
    const uint pos  = p.run_pos0 + r;
    const uint nvis = p.topk;
    device const int* sel    = topk_pos + ulong(r) * p.topk;
    device const int* pt_row = page_table + ulong(p.run_slot) * p.max_pages_per_slot;
    const float c = p.attn_scale * kNcNaxLog2e;

    if (tid < 16u) {
        row_m[tid] = kNcNaxNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    device bfloat* qr = q + (ulong(r) * p.num_q_heads + h0) * HD;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, DQ, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, DQ, 16, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_q = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using ten_t = tensor<threadgroup bfloat, extents<int, DQ, 16>, tensor_inline>;
    using ten_p = tensor<threadgroup bfloat, extents<int, 16, 16>, tensor_inline>;
    ten_q tQ(qr + sg * uint(DQ), dextents<int, 2>(DQ, int(G)), array<int, 2>{1, int(HD)});
    ten_t tK(&k_tg[0][sg * uint(DQ)], extents<int, DQ, 16>(), array<int, 2>{1, int(HD)});
    ten_t tV(&v_tg[0][sg * uint(DQ)], extents<int, DQ, 16>(), array<int, 2>{1, int(HD)});
    ten_p tP(&p_tg[0][0], extents<int, 16, 16>(), array<int, 2>{1, 16});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }

    const uint nblk = (nvis + 15u) / 16u;
    for (uint kb = 0u; kb < nblk; ++kb) {
        {   // gather 16 keys: 8 threads per key, HD / 8 dims each
            const uint kk = tid >> 3;
            const uint i  = kb * 16u + kk;
            const int  j  = (i < nvis) ? sel[i] : -1;
            const bool ok = j >= 0 && uint(j) <= pos;
            const ulong a = ok ? nc_nax_row(pt_row, uint(j), p.page_tokens) * HD : 0ul;
            for (uint dd = (tid & 7u) * 8u; dd < HD; dd += 64u) {
                uint4 kv = uint4(0u);
                uint4 vv = uint4(0u);
                if (ok) {
                    kv = *reinterpret_cast<device const uint4*>(k_slab + a + dd);
                    vv = *reinterpret_cast<device const uint4*>(v_slab + a + dd);
                }
                *reinterpret_cast<threadgroup uint4*>(&k_tg[kk][dd]) = kv;
                *reinterpret_cast<threadgroup uint4*>(&v_tg[kk][dd]) = vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[sg][0][0], extents<int, 16, 16>(), array<int, 2>{1, 16});
            auto s_ct = qk_op.template get_destination_cooperative_tensor<ten_q, ten_t, float>();
            qk_op.run(tQ, tK, s_ct);
            s_ct.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {   // online softmax: 8 threads per head row, 2 keys each
            const uint lr  = tid >> 3;
            const uint sub = tid & 7u;
            float sv[2];
            float tmax = kNcNaxNegBig;
            for (uint u = 0u; u < 2u; ++u) {
                const uint kk  = sub * 2u + u;
                const uint i   = kb * 16u + kk;
                const bool vis = (lr < G) && (i < nvis) && sel[i] >= 0 && uint(sel[i]) <= pos;
                const float s  = vis ? (((s_part[0][lr][kk] + s_part[1][lr][kk]) + s_part[2][lr][kk]) +
                                        s_part[3][lr][kk]) * c
                                     : kNcNaxNegBig;
                sv[u] = s;
                tmax  = max(tmax, s);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const float m_new = max(m_old, tmax);
            const float fac   = exp2(m_old - m_new);
            float lsum = 0.0f;
            for (uint u = 0u; u < 2u; ++u) {
                const ushort pb = nc_f2bf((sv[u] > -1.0e29f) ? exp2(sv[u] - m_new) : 0.0f);
                p_tg[lr][sub * 2u + u] = as_type<bfloat>(pb);
                lsum += nc_bf2f(pb);
            }
            lsum += simd_shuffle_xor(lsum, ushort(1));
            lsum += simd_shuffle_xor(lsum, ushort(2));
            lsum += simd_shuffle_xor(lsum, ushort(4));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0u) {
                row_m[lr] = m_new;
                row_l[lr] = fma(row_l[lr], fac, lsum);
                row_f[lr] = fac;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) o_ct[i] *= row_f[uint(o_ct.get_multidimensional_index(i)[1])];
        }
        pv_op.run(tP, tV, o_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) continue;
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = uint(cc[1]);
        if (row >= G) continue;
        const uint d = sg * uint(DQ) + uint(cc[0]);
        out[(ulong(r) * p.num_q_heads + h0 + row) * HD + d] = nc_f2bf(precise::divide(o_ct[i], row_l[row]));
    }
}

#define NC_MQA_SPARSE_ARGS    \
    device bfloat* q [[buffer(0)]], device const ushort* k_slab [[buffer(1)]], \
    device const ushort* v_slab [[buffer(2)]], device const int* page_table [[buffer(3)]], \
    device const int* topk_pos [[buffer(4)]], device ushort* out [[buffer(5)]], \
    constant NcDsaMqaParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]

kernel void nc_mqa_prefill_nax_sparse_hd256(NC_MQA_SPARSE_ARGS)
{
    threadgroup bfloat k_tg[16][256u];
    threadgroup bfloat v_tg[16][256u];
    threadgroup float  s_part[4][16][16];
    threadgroup bfloat p_tg[16][16];
    threadgroup float  row_m[16];
    threadgroup float  row_l[16];
    threadgroup float  row_f[16];
    nc_mqa_sparse_impl<256u>(q, k_slab, v_slab, page_table, topk_pos, out, p, k_tg, v_tg, s_part, p_tg,
                           row_m, row_l, row_f, tg, tid, sg);
}

kernel void nc_mqa_prefill_nax_sparse_hd128(NC_MQA_SPARSE_ARGS)
{
    threadgroup bfloat k_tg[16][128u];
    threadgroup bfloat v_tg[16][128u];
    threadgroup float  s_part[4][16][16];
    threadgroup bfloat p_tg[16][16];
    threadgroup float  row_m[16];
    threadgroup float  row_l[16];
    threadgroup float  row_f[16];
    nc_mqa_sparse_impl<128u>(q, k_slab, v_slab, page_table, topk_pos, out, p, k_tg, v_tg, s_part, p_tg,
                           row_m, row_l, row_f, tg, tid, sg);
}

#undef NC_MQA_SPARSE_ARGS

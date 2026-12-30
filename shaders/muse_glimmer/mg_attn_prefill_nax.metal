// shaders/muse_glimmer/mg_attn_prefill_nax.metal — Muse-Glimmer tiled attention prefill on the M5 NAX
// (head_dim 128, paged BF16 KV, GQA), compiled -ffast-math by file name.
//
//   s_j = (q . k_j) * scale over the visible keys of row r (t = pos0 + r):
//     causal (SWA-2048 / full NoPE): [max(lo_min, t - (window - 1)), t]    (window 0 = full)
//     non-causal (DFlash-2 block):   [max(lo_min, anchor - (window - 1)), kv_end - 1]
//   online FP32 softmax (log2 domain), P -> BF16, o = rb(sum p_j v_j / l)
//
// Threadgroup = (32 query rows, head h), 4 simdgroups (128 threads), absolute 32-key blocks (page_tokens % 32 == 0,
// so a block never straddles a page and K / V are zero-staging strided device tensors):
//   S = Q K^T : simdgroup s computes S[16 rows (s & 1)][16 keys (s >> 1)] over all 128 dims (NAX bfloat x bfloat);
//   softmax   : 4 threads / row, finite -1e30 masks with explicit selects (fast-math safe);
//   O += P V  : simdgroup s owns O[16 rows (s & 1)][64 dims (s >> 1)] in a FP32 cooperative tensor.
// Blocks reaching outside [lo(first row), hi(last row)] stage V through threadgroup memory with zero rows there, so
// unwritten / stale pool slots (any bit pattern, incl. NaN) never reach P.V.
// Buffers: 0 q BF16 [rows, q_stride] | 1 k_pool | 2 v_pool | 3 page_table I32 | 4 out BF16 [rows, o_stride] | 5 params

#define MG_NAX 1
#include "mg_common.h"

using namespace mpp::tensor_ops;

constant constexpr uint kMgAD  = MG_HEAD_DIM;
constant constexpr uint kMgABQ = MG_NAX_ATTN_BQ;
constant constexpr uint kMgABK = MG_NAX_ATTN_BK;

static inline void mg_prefill_range(constant MgAttnPrefillParams& p, uint t, thread uint& lo, thread uint& hi) {
    const uint base = (p.causal != 0u) ? t : p.anchor;
    lo = p.lo_min;
    if (p.window > 0u && base + 1u > p.window) {
        lo = max(lo, base - (p.window - 1u));
    }
    hi = (p.causal != 0u) ? t : (p.kv_end - 1u);
}

kernel void mg_attn_prefill_nax(
    device bfloat*                q          [[buffer(0)]],
    device bfloat*                k_pool     [[buffer(1)]],
    device bfloat*                v_pool     [[buffer(2)]],
    device const int*             page_table [[buffer(3)]],
    device ushort*                out        [[buffer(4)]],
    constant MgAttnPrefillParams& p          [[buffer(5)]],
    uint2                         tg         [[threadgroup_position_in_grid]],
    uint2                         grid       [[threadgroups_per_grid]],
    uint                          tid        [[thread_index_in_threadgroup]],
    uint                          sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  s_tg[kMgABQ][kMgABK];
    threadgroup bfloat p_tg[kMgABQ][kMgABK];
    threadgroup bfloat v_tg[kMgABK][kMgAD];
    threadgroup float  row_m[kMgABQ];
    threadgroup float  row_l[kMgABQ];
    threadgroup float  row_f[kMgABQ];

    const uint qb  = grid.x - 1u - tg.x;     // longest (latest) query blocks first
    const uint h   = tg.y;
    const uint G   = max(p.hq / max(p.hkv, 1u), 1u);
    const uint kvh = h / G;
    const uint r0  = qb * kMgABQ;
    if (r0 >= p.rows) {
        return;
    }
    const uint nq = min(kMgABQ, p.rows - r0);
    uint lo_first, hi_first, lo_last, hi_last;
    mg_prefill_range(p, p.pos0 + r0, lo_first, hi_first);
    mg_prefill_range(p, p.pos0 + r0 + nq - 1u, lo_last, hi_last);
    (void)hi_first;
    (void)lo_last;
    const uint  kb_lo = lo_first / kMgABK;
    const uint  kb_hi = hi_last / kMgABK;
    const float c     = p.scale * kMgLog2e;
    const ulong kv_rs = ulong(p.hkv) * kMgAD;

    if (tid < kMgABQ) {
        row_m[tid] = kMgNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    device bfloat* qb_ptr = q + ulong(r0) * p.q_stride + ulong(h) * kMgAD;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(qb_ptr, dextents<int, 2>(int(kMgAD), int(nq)),
                                                              array<int, 2>{1, int(p.q_stride)});

    const uint qk_rb = sg & 1u;   // 16-row half
    const uint qk_cb = sg >> 1;   // 16-key half
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    const uint pv_rb = sg & 1u;   // 16-row half
    const uint pv_dh = sg >> 1;   // 64-dim half
    constexpr auto pv_desc = matmul2d_descriptor(16, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using ten_vd = tensor<device bfloat, extents<int, 64, 32>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>;
    ten_p tP(&p_tg[pv_rb * 16u][0], extents<int, 32, 16>(), array<int, 2>{1, int(kMgABK)});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vd, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = kb_lo; kb <= kb_hi; ++kb) {
        const uint  key0 = kb * kMgABK;
        const ulong kv0  = mg_kv_addr(page_table, key0, p.page_tokens, p.hkv, kvh);
        const bool  partial = key0 < lo_first || (key0 + kMgABK - 1u) > hi_last;

        // ---- S = Q K^T -------------------------------------------------------------------------------------
        {
            tensor<device bfloat, extents<int, 128, 32>, tensor_inline> tK(k_pool + kv0, extents<int, 128, 32>(),
                                                                           array<int, 2>{1, int(kv_rs)});
            auto sK = tK.template slice<128, 16>(0, int(qk_cb * 16u));
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_tg[qk_rb * 16u][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, int(kMgABK)});
            if (nq == kMgABQ) {
                auto sQ = tQ.template slice<128, 16>(0, int(qk_rb * 16u));
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            } else if (qk_rb * 16u < nq) {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> sQ(
                    qb_ptr + ulong(qk_rb * 16u) * p.q_stride, dextents<int, 2>(128, int(min(16u, nq - qk_rb * 16u))),
                    array<int, 2>{1, int(p.q_stride)});
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            }
        }
        if (partial) {
            for (uint u = tid; u < kMgABK * (kMgAD / 8u); u += 128u) {
                const uint kk = u / (kMgAD / 8u);
                const uint dd = (u % (kMgAD / 8u)) * 8u;
                const uint kp = key0 + kk;
                uint4 v = uint4(0u);
                if (kp >= lo_first && kp <= hi_last) {
                    v = *reinterpret_cast<device const uint4*>(v_pool + kv0 + ulong(kk) * kv_rs + dd);
                }
                *reinterpret_cast<threadgroup uint4*>(&v_tg[kk][dd]) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- online softmax: 4 threads per row, 8 keys each ------------------------------------------------
        {
            const uint lr  = tid >> 2;
            const uint sub = tid & 3u;
            uint lo_r, hi_r;
            mg_prefill_range(p, p.pos0 + r0 + lr, lo_r, hi_r);
            float sv[8];
            float tmax = kMgNegBig;
            for (uint j = 0u; j < 8u; ++j) {
                const uint kk  = sub * 8u + j;
                const uint kp  = key0 + kk;
                const bool vis = (lr < nq) && kp >= lo_r && kp <= hi_r;
                sv[j] = vis ? s_tg[lr][kk] * c : kMgNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            const float m_old = row_m[lr];
            const float m_new = max(m_old, tmax);
            const float fac   = exp2(m_old - m_new);
            float lsum = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                const float pe = (sv[j] > -1.0e29f) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = mg_f2bf(pe);
                p_tg[lr][sub * 8u + j] = as_type<bfloat>(pb);
                lsum += mg_bf2f(pb);
            }
            lsum += simd_shuffle_xor(lsum, ushort(1));
            lsum += simd_shuffle_xor(lsum, ushort(2));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0u) {
                row_m[lr] = m_new;
                row_l[lr] = fma(row_l[lr], fac, lsum);
                row_f[lr] = fac;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- O = O * fac + P V -----------------------------------------------------------------------------
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                const auto cc = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_f[pv_rb * 16u + uint(cc[1])];
            }
        }
        if (!partial) {
            ten_vd tV(v_pool + kv0 + pv_dh * 64u, extents<int, 64, 32>(), array<int, 2>{1, int(kv_rs)});
            pv_op.run(tP, tV, o_ct);
        } else {
            ten_vt tV(&v_tg[0][pv_dh * 64u], extents<int, 64, 32>(), array<int, 2>{1, int(kMgAD)});
            pv_op.run(tP, tV, o_ct);
        }
        // The next block writes s_tg (and v_tg if partial) before its first barrier. s_tg was last read by the softmax
        // above, p_tg / row_f are rewritten only after that barrier, so the one hazard left is v_tg: this PV reading
        // the staged tile while the next block stages over it.
        const uint next0        = key0 + kMgABK;
        const bool next_partial = next0 < lo_first || (next0 + kMgABK - 1u) > hi_last;
        if (p.elide_pv_barrier == 0u || (partial && next_partial)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ---- epilogue: o = rb(O / l) ------------------------------------------------------------------------------
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) {
            continue;
        }
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = pv_rb * 16u + uint(cc[1]);
        const uint d   = pv_dh * 64u + uint(cc[0]);
        if (row >= nq) {
            continue;
        }
        const float l = row_l[row];
        const float ov = (l > 0.0f) ? precise::divide(o_ct[i], l) : 0.0f;
        out[ulong(r0 + row) * p.o_stride + ulong(h) * kMgAD + d] = mg_f2bf(ov);
    }
}

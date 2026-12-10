// shaders/qwen4/qw4_attn_prefill_nax.metal — Qwen4 M3.1 gated full-attention prefill on the M5 NAX
// (head_dim 256, paged BF16 KV, GQA, fused sigmoid output gate), compiled -ffast-math by file name.
//
// Contract §6.3 / §6.5 (same visible sets, KV layout and outputs as qw4_qsa_attn.metal):
//   s_j = (q . k_j) * scale over V(t);  online FP32 softmax (log2 domain);  o = rA(sum p_j v_j / l)
//   a   = rA(o * rA(sigmoid(gate)))                          gate = the per-head half of the interleaved q_proj
//   KV pool element (page, slot, kvh, d) = ((page * page_tokens + slot) * Hk + kvh) * 256 + d   (ALL ulong)
//   V(t) dense regime (t <= 4 * budget + 2): {0..t};  sparse regime: {4g + o : g in sel(t)} U {4 cg(t) .. t}
//
// qw4_attn_prefill_nax_dense — FlashAttention over absolute 32-key blocks (page_tokens % 32 == 0, so a block
//   never straddles a page and K / V blocks are zero-staging strided device tensors).
//   Threadgroup = (32 query rows, head h), 8 simdgroups:
//     S = Q K^T    : simdgroup s computes S[16 rows (s&1)][16 keys ((s>>1)&1)] over 128 dims (s>>2) — the two
//                    dim halves are summed in FP32 by the softmax pass;
//     softmax      : 8 threads / row, finite -1e30 masks with explicit selects (fast-math safe), P -> BF16;
//     O += P V     : simdgroup s owns O[16 rows (s&1)][64 dims (s>>1)] in a FP32 cooperative tensor.
//   The last (partial) key block stages V through threadgroup memory with zero rows past the newest key, so
//   unwritten pool slots (any bit pattern, incl. NaN) can never reach P.V.
// qw4_attn_prefill_nax_sparse — one threadgroup per (sparse query row, KV head): the G = H / Hk query heads of
//   that token share the token's QSA visible set. Visible keys are gathered 16 at a time (selected groups
//   ascending, then the incomplete-group tail) into threadgroup K / V tiles; S = Q K^T and O += P V on the NAX.
//
// Buffers (both kernels): 0 q BF16 | 1 gate BF16 | 2 k_pool BF16 | 3 v_pool BF16 | 4 page_table I32
//   5 sel I32 [rows, sel_stride] | 6 sel_count U32 [rows] | 7 out BF16 | 8 params (Qw4NaxAttnParams)

#include "qw4_nax_common.h"

using namespace mpp::tensor_ops;

constant constexpr uint kQw4AttnD   = QW4_NAX_ATTN_D;
constant constexpr uint kQw4AttnBQ  = QW4_NAX_ATTN_BQ;
constant constexpr uint kQw4AttnBK  = QW4_NAX_ATTN_BK;
constant constexpr uint kQw4AttnSBK = QW4_NAX_ATTN_SBK;

static inline ulong qw4_nax_kv_addr(device const int* page_table, uint pos, uint page_tokens, uint hk, uint kvh) {
    const ulong page = ulong(uint(page_table[pos / page_tokens]));
    const ulong slot = ulong(pos % page_tokens);
    return ((page * ulong(page_tokens) + slot) * ulong(hk) + ulong(kvh)) * ulong(kQw4AttnD);
}

static inline float qw4_nax_sigmoid(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

// ---------------------------------------------------------------------------------------------------------
// Dense causal kernel. Grid (ceil((row_hi - row_lo) / 32), H) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_prefill_nax_dense(
    device bfloat*             q          [[buffer(0)]],
    device const ushort*       gate       [[buffer(1)]],
    device bfloat*             k_pool     [[buffer(2)]],
    device bfloat*             v_pool     [[buffer(3)]],
    device const int*          page_table [[buffer(4)]],
    device const int*          sel        [[buffer(5)]],
    device const uint*         sel_count  [[buffer(6)]],
    device ushort*             out        [[buffer(7)]],
    constant Qw4NaxAttnParams& p          [[buffer(8)]],
    uint2                      tg         [[threadgroup_position_in_grid]],
    uint2                      grid       [[threadgroups_per_grid]],
    uint                       tid        [[thread_index_in_threadgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  s_part[2][kQw4AttnBQ][kQw4AttnBK];
    threadgroup bfloat p_tg[kQw4AttnBQ][kQw4AttnBK];
    threadgroup bfloat v_tg[kQw4AttnBK][kQw4AttnD];
    threadgroup float  row_m[kQw4AttnBQ];
    threadgroup float  row_l[kQw4AttnBQ];
    threadgroup float  row_f[kQw4AttnBQ];

    const uint qb  = grid.x - 1u - tg.x;          // longest (latest) query blocks first
    const uint h   = tg.y;
    const uint G   = max(p.heads / p.hk, 1u);
    const uint kvh = h / G;
    const uint r0  = p.row_lo + qb * kQw4AttnBQ;
    if (r0 >= p.row_hi) {
        return;
    }
    const uint nq     = min(kQw4AttnBQ, p.row_hi - r0);
    const uint t0     = p.pos0 + r0;              // first query position of the block
    const uint t_last = t0 + nq - 1u;             // newest key any row of the block may see
    const uint n_kb   = t_last / kQw4AttnBK + 1u; // absolute 32-key blocks 0 .. t_last / 32
    const float c     = p.scale * kQw4NaxLog2e;
    const ulong kv_rs = ulong(p.hk) * kQw4AttnD;  // elements between consecutive token rows of one KV head

    if (tid < kQw4AttnBQ) {
        row_m[tid] = kQw4NaxNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    // Q block (rows r0 .. r0 + nq - 1 of head h).
    device bfloat* qb_ptr = q + ulong(r0) * p.q_row_stride + ulong(h) * p.q_head_stride;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(qb_ptr, dextents<int, 2>(int(kQw4AttnD), int(nq)),
                                                              array<int, 2>{1, int(p.q_row_stride)});

    // QK geometry of this simdgroup.
    const uint qk_rb = sg & 1u;          // 16-row half
    const uint qk_cb = (sg >> 1) & 1u;   // 16-key half
    const uint qk_dh = sg >> 2;          // 128-dim half
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    // PV geometry of this simdgroup.
    const uint pv_rb = sg & 1u;          // 16-row half
    const uint pv_dq = sg >> 1;          // 64-dim quarter
    constexpr auto pv_desc = matmul2d_descriptor(16, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using ten_vd = tensor<device bfloat, extents<int, 64, 32>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>;
    ten_p tP(&p_tg[pv_rb * 16u][0], extents<int, 32, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vd, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_kb; ++kb) {
        const uint key0 = kb * kQw4AttnBK;
        const ulong kv0 = qw4_nax_kv_addr(page_table, key0, p.page_tokens, p.hk, kvh);
        const bool partial = (key0 + kQw4AttnBK - 1u) > t_last;  // keys past the newest written position

        // ---- S = Q K^T (two FP32 dim-half partials) -------------------------------------------------------
        {
            tensor<device bfloat, extents<int, 256, 32>, tensor_inline> tK(k_pool + kv0, extents<int, 256, 32>(),
                                                                           array<int, 2>{1, int(kv_rs)});
            auto sK = tK.template slice<128, 16>(int(qk_dh * 128u), int(qk_cb * 16u));
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[qk_dh][qk_rb * 16u][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
            if (nq == kQw4AttnBQ) {
                auto sQ = tQ.template slice<128, 16>(int(qk_dh * 128u), int(qk_rb * 16u));
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            } else if (qk_rb * 16u < nq) {
                // Ragged query block: exact (128, rows) extents so the NAX never reads past row r0 + nq - 1.
                tensor<device bfloat, dextents<int, 2>, tensor_inline> sQ(
                    qb_ptr + ulong(qk_rb * 16u) * p.q_row_stride + qk_dh * 128u,
                    dextents<int, 2>(128, int(min(16u, nq - qk_rb * 16u))), array<int, 2>{1, int(p.q_row_stride)});
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            }
        }
        // Stage a partial last V block (zero rows past t_last) into threadgroup memory.
        if (partial) {
            for (uint u = tid; u < kQw4AttnBK * (kQw4AttnD / 8u); u += 256u) {
                const uint kk = u / (kQw4AttnD / 8u);
                const uint dd = (u % (kQw4AttnD / 8u)) * 8u;
                uint4 v = uint4(0u);
                if (key0 + kk <= t_last) {
                    v = *reinterpret_cast<device const uint4*>(v_pool + kv0 + ulong(kk) * kv_rs + dd);
                }
                *reinterpret_cast<threadgroup uint4*>(&v_tg[kk][dd]) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- online softmax: 8 threads per row, 4 keys each ------------------------------------------------
        {
            const uint lr  = tid >> 3;
            const uint sub = tid & 7u;
            const uint t   = t0 + lr;
            float sv[4];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 4u; ++j) {
                const uint kk  = sub * 4u + j;
                const bool vis = (lr < nq) && (key0 + kk <= t);
                const float s  = (s_part[0][lr][kk] + s_part[1][lr][kk]) * c;
                sv[j] = vis ? s : kQw4NaxNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const float m_new = max(m_old, tmax);
            const float fac   = exp2(m_old - m_new);
            float lsum = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const float pe = (sv[j] > -1.0e29f) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = qw4_f2bf(pe);
                p_tg[lr][sub * 4u + j] = as_type<bfloat>(pb);
                lsum += qw4_bf2f(pb);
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

        // ---- O = O * fac + P V -----------------------------------------------------------------------------
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                const auto cc = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_f[pv_rb * 16u + uint(cc[1])];
            }
        }
        if (!partial) {
            ten_vd tV(v_pool + kv0 + pv_dq * 64u, extents<int, 64, 32>(), array<int, 2>{1, int(kv_rs)});
            pv_op.run(tP, tV, o_ct);
        } else {
            ten_vt tV(&v_tg[0][pv_dq * 64u], extents<int, 64, 32>(), array<int, 2>{1, int(kQw4AttnD)});
            pv_op.run(tP, tV, o_ct);
        }
    }

    // ---- epilogue: a = rA(rA(O / l) * rA(sigmoid(gate))) ---------------------------------------------------
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) {
            continue;
        }
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = pv_rb * 16u + uint(cc[1]);
        const uint d   = pv_dq * 64u + uint(cc[0]);
        if (row >= nq) {
            continue;
        }
        const float ov = qw4_rA(precise::divide(o_ct[i], row_l[row]));
        const ulong r  = ulong(r0 + row);
        const float gv = qw4_rA(qw4_nax_sigmoid(qw4_bf2f(gate[r * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        out[r * p.o_row_stride + ulong(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// QSA sparse kernel. Grid (row_hi - row_lo, Hk) x 128 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_prefill_nax_sparse(
    device bfloat*             q          [[buffer(0)]],
    device const ushort*       gate       [[buffer(1)]],
    device const ushort*       k_pool     [[buffer(2)]],
    device const ushort*       v_pool     [[buffer(3)]],
    device const int*          page_table [[buffer(4)]],
    device const int*          sel        [[buffer(5)]],
    device const uint*         sel_count  [[buffer(6)]],
    device ushort*             out        [[buffer(7)]],
    constant Qw4NaxAttnParams& p          [[buffer(8)]],
    uint2                      tg         [[threadgroup_position_in_grid]],
    uint                       tid        [[thread_index_in_threadgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat k_tg[kQw4AttnSBK][kQw4AttnD];
    threadgroup bfloat v_tg[kQw4AttnSBK][kQw4AttnD];
    threadgroup float  s_part[4][16][kQw4AttnSBK];
    threadgroup bfloat p_tg[16][kQw4AttnSBK];
    threadgroup float  row_m[16];
    threadgroup float  row_l[16];
    threadgroup float  row_f[16];

    const uint r   = p.row_lo + tg.x;
    const uint kvh = tg.y;
    if (r >= p.row_hi) {
        return;
    }
    const uint G   = min(max(p.heads / p.hk, 1u), 16u);
    const uint h0  = kvh * G;
    const uint t   = p.pos0 + r;
    const uint cg  = (t + 1u) / QW4_QSA_RATIO;
    const uint nsel4 = sel_count[r] * QW4_QSA_RATIO;
    const uint tail0 = cg * QW4_QSA_RATIO;
    const uint nvis  = nsel4 + (t + 1u - tail0);
    device const int* selrow = sel + ulong(r) * p.sel_stride;
    const float c = p.scale * kQw4NaxLog2e;

    if (tid < 16u) {
        row_m[tid] = kQw4NaxNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    // Q: the G heads of token r (rows = heads, stride q_head_stride).
    device bfloat* qr = q + ulong(r) * p.q_row_stride + ulong(h0) * p.q_head_stride;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(qr, dextents<int, 2>(int(kQw4AttnD), int(G)),
                                                              array<int, 2>{1, int(p.q_head_stride)});
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 64, 16, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_kt = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 16, 16>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    ten_kt tK(&k_tg[0][sg * 64u], extents<int, 64, 16>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_vt tV(&v_tg[0][sg * 64u], extents<int, 64, 16>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_p  tP(&p_tg[0][0], extents<int, 16, 16>(), array<int, 2>{1, int(kQw4AttnSBK)});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vt, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
        }
    }

    const uint nblk = (nvis + kQw4AttnSBK - 1u) / kQw4AttnSBK;
    for (uint kb = 0u; kb < nblk; ++kb) {
        // ---- gather 16 visible keys (K and V rows of KV head kvh) -------------------------------------------
        {
            const uint kk = tid >> 3;            // key slot 0..15
            const uint dd = (tid & 7u) * 32u;    // 32-dim chunk
            const uint i  = kb * kQw4AttnSBK + kk;
            uint4 kv[4];
            uint4 vv[4];
            if (i < nvis) {
                const uint pos = (i < nsel4) ? (uint(selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO))
                                             : (tail0 + (i - nsel4));
                const ulong a = qw4_nax_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh) + dd;
                for (uint u = 0u; u < 4u; ++u) {
                    kv[u] = *reinterpret_cast<device const uint4*>(k_pool + a + u * 8u);
                    vv[u] = *reinterpret_cast<device const uint4*>(v_pool + a + u * 8u);
                }
            } else {
                for (uint u = 0u; u < 4u; ++u) {
                    kv[u] = uint4(0u);
                    vv[u] = uint4(0u);
                }
            }
            for (uint u = 0u; u < 4u; ++u) {
                *reinterpret_cast<threadgroup uint4*>(&k_tg[kk][dd + u * 8u]) = kv[u];
                *reinterpret_cast<threadgroup uint4*>(&v_tg[kk][dd + u * 8u]) = vv[u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- S partial over dims [64 sg, 64 sg + 64) --------------------------------------------------------
        {
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(&s_part[sg][0][0], extents<int, 16, 16>(),
                                                                              array<int, 2>{1, int(kQw4AttnSBK)});
            if (G == 16u) {
                auto sQ = tQ.template slice<64, 16>(int(sg * 64u), 0);
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), ten_kt, float>();
                qk_op.run(sQ, tK, s_ct);
                s_ct.store(tS);
            } else {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> sQ(qr + sg * 64u, dextents<int, 2>(64, int(G)),
                                                                          array<int, 2>{1, int(p.q_head_stride)});
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), ten_kt, float>();
                qk_op.run(sQ, tK, s_ct);
                s_ct.store(tS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- online softmax: 8 threads per head row, 2 keys each --------------------------------------------
        {
            const uint lr  = tid >> 3;
            const uint sub = tid & 7u;
            float sv[2];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 2u; ++j) {
                const uint kk  = sub * 2u + j;
                const bool vis = (lr < G) && (kb * kQw4AttnSBK + kk < nvis);
                const float s  = (((s_part[0][lr][kk] + s_part[1][lr][kk]) + s_part[2][lr][kk]) + s_part[3][lr][kk]) * c;
                sv[j] = vis ? s : kQw4NaxNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const float m_new = max(m_old, tmax);
            const float fac   = exp2(m_old - m_new);
            float lsum = 0.0f;
            for (uint j = 0u; j < 2u; ++j) {
                const float pe = (sv[j] > -1.0e29f) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = qw4_f2bf(pe);
                p_tg[lr][sub * 2u + j] = as_type<bfloat>(pb);
                lsum += qw4_bf2f(pb);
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

        // ---- O = O * fac + P V (dims [64 sg, 64 sg + 64)) ----------------------------------------------------
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                const auto cc = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_f[uint(cc[1])];
            }
        }
        pv_op.run(tP, tV, o_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) {
            continue;
        }
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = uint(cc[1]);
        const uint d   = sg * 64u + uint(cc[0]);
        if (row >= G) {
            continue;
        }
        const uint h   = h0 + row;
        const float ov = qw4_rA(precise::divide(o_ct[i], row_l[row]));
        const float gv = qw4_rA(qw4_nax_sigmoid(qw4_bf2f(gate[ulong(r) * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        out[ulong(r) * p.o_row_stride + ulong(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase L2 (P6L_QSA_BQ32): Sparse QSA prefill kernel batched over BQ = 32 queries per threadgroup.
//
// Each threadgroup owns 32 queries [r0, r0 + nq) of ONE query head h (`kvh = h / (H / Hk)`):
//   - Phase A computes the sorted union of `sel[r0..r0+nq-1]` (all sorted strictly ascending by group id)
//     in batches of 8 groups (= 32 keys), tracking a 32-bit query visibility bitmask per group, and executes
//     the exact same 8-simdgroup (16x16x128 QK^T, 16x64x32 PV) NAX tiles as `qw4_attn_prefill_nax_dense`.
//   - Phase B covers the disjoint trailing keys `[tail0_min, t_last]` with per-query `[tail0_q, t_q]` masking.
// Because 32 queries share each gathered K/V tile, sparse K/V gather traffic & dispatch count drop drastically
// vs `qw4_attn_prefill_nax_sparse` (1 query/TG, BK=16, 64-row blocks). Grid: (ceil((row_hi - row_lo)/32), H) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_prefill_nax_sparse_bq32(
    device bfloat*             q          [[buffer(0)]],
    device const ushort*       gate       [[buffer(1)]],
    device const ushort*       k_pool     [[buffer(2)]],
    device const ushort*       v_pool     [[buffer(3)]],
    device const int*          page_table [[buffer(4)]],
    device const int*          sel        [[buffer(5)]],
    device const uint*         sel_count  [[buffer(6)]],
    device ushort*             out        [[buffer(7)]],
    constant Qw4NaxAttnParams& p          [[buffer(8)]],
    uint2                      tg         [[threadgroup_position_in_grid]],
    uint2                      grid       [[threadgroups_per_grid]],
    uint                       tid        [[thread_index_in_threadgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]])
{
    threadgroup bfloat kv_tg[kQw4AttnBQ][kQw4AttnD];
    threadgroup float  s_part[2][kQw4AttnBQ][kQw4AttnBK];
    threadgroup bfloat p_tg[kQw4AttnBQ][kQw4AttnBK];
    threadgroup float  row_m[kQw4AttnBQ];
    threadgroup float  row_l[kQw4AttnBQ];
    threadgroup float  row_f[kQw4AttnBQ];
    threadgroup uint   tg_g[8];
    threadgroup uint   tg_mask[8];
    threadgroup uint   tg_ng;

    const uint qb  = grid.x - 1u - tg.x;
    const uint h   = tg.y;
    const uint G   = max(p.heads / p.hk, 1u);
    const uint kvh = h / G;
    // Align tiles to absolute (pos / 32) blocks so every 64-grid chunk decomposition is bit-identical.
    const uint t_start = p.pos0 + p.row_lo;
    const uint t_end   = p.pos0 + p.row_hi;
    const uint tile0   = t_start / kQw4AttnBQ;
    const uint tblk    = (tile0 + qb) * kQw4AttnBQ;
    const uint t_a     = max(t_start, tblk);
    const uint t_b     = min(t_end, tblk + kQw4AttnBQ);
    if (t_a >= t_b) {
        return;
    }
    const uint r0    = t_a - p.pos0;
    const uint nq    = t_b - t_a;
    const float c    = p.scale * kQw4NaxLog2e;
    const uint kk    = tid >> 3;
    const uint d0    = (tid & 7u) * 32u;

    if (tid < kQw4AttnBQ) {
        row_m[tid] = kQw4NaxNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    device bfloat* qb_ptr = q + ulong(r0) * p.q_row_stride + ulong(h) * p.q_head_stride;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(qb_ptr, dextents<int, 2>(int(kQw4AttnD), int(nq)),
                                                              array<int, 2>{1, int(p.q_row_stride)});

    const uint qk_rb = sg & 1u;
    const uint qk_cb = (sg >> 1) & 1u;
    const uint qk_dh = sg >> 2;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    const uint pv_rb = sg & 1u;
    const uint pv_dq = sg >> 1;
    constexpr auto pv_desc = matmul2d_descriptor(16, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using ten_kt = tensor<threadgroup bfloat, extents<int, 256, 32>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>;
    ten_p  tP(&p_tg[pv_rb * 16u][0], extents<int, 32, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
    ten_kt tK(&kv_tg[0][0], extents<int, 256, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_vt tV(&kv_tg[0][pv_dq * 64u], extents<int, 64, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vt, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase A sorted-union cursor state held in simdgroup 0 (lane l owns query r0 + l).
    uint cur_i = 0u;
    const uint lim = (sg == 0u && lane < nq) ? sel_count[r0 + lane] : 0u;
    device const int* sel_row = (sg == 0u && lane < nq) ? (sel + ulong(r0 + lane) * p.sel_stride) : nullptr;
    uint cur_g = (cur_i < lim) ? uint(sel_row[0]) : 0xFFFFFFFFu;

    for (;;) {
        if (sg == 0u) {
            uint u = 0u;
            for (; u < 8u; ++u) {
                const uint mg = simd_min(cur_g);
                if (mg == 0xFFFFFFFFu) {
                    break;
                }
                const uint mask = simd_or((cur_g == mg) ? (1u << lane) : 0u);
                if (lane == 0u) {
                    tg_g[u] = mg;
                    tg_mask[u] = mask;
                }
                if (cur_g == mg) {
                    ++cur_i;
                    cur_g = (cur_i < lim) ? uint(sel_row[cur_i]) : 0xFFFFFFFFu;
                }
            }
            if (lane == 0u) {
                tg_ng = u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ng = tg_ng;
        if (ng == 0u) {
            break;
        }
        const uint nk = ng * QW4_QSA_RATIO;
        const bool vkey = kk < nk;
        const ulong kv_addr = vkey
                                  ? (qw4_nax_kv_addr(page_table, tg_g[kk >> 2] * QW4_QSA_RATIO + (kk & 3u),
                                                     p.page_tokens, p.hk, kvh) +
                                     d0)
                                  : 0ul;
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(k_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sK = tK.template slice<128, 16>(int(qk_dh * 128u), int(qk_cb * 16u));
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[qk_dh][qk_rb * 16u][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
            if (nq == kQw4AttnBQ) {
                auto sQ = tQ.template slice<128, 16>(int(qk_dh * 128u), int(qk_rb * 16u));
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            } else if (qk_rb * 16u < nq) {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> sQ(
                    qb_ptr + ulong(qk_rb * 16u) * p.q_row_stride + qk_dh * 128u,
                    dextents<int, 2>(128, int(min(16u, nq - qk_rb * 16u))), array<int, 2>{1, int(p.q_row_stride)});
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Softmax on s_part -> p_tg / row_* overlapped with V gather into kv_tg (disjoint buffers).
        {
            const uint lr  = tid >> 3;
            const uint sub = tid & 7u;
            float sv[4];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 4u; ++j) {
                const uint kk_j = sub * 4u + j;
                const bool vis = (lr < nq) && (kk_j < nk) && (((tg_mask[kk_j >> 2] >> lr) & 1u) != 0u);
                const float s = (s_part[0][lr][kk_j] + s_part[1][lr][kk_j]) * c;
                sv[j] = vis ? s : kQw4NaxNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const bool any_vis = tmax > -1.0e29f;
            const float m_new = any_vis ? max(m_old, tmax) : m_old;
            const float fac   = any_vis ? exp2(m_old - m_new) : 1.0f;
            float lsum = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const float pe = (any_vis && (sv[j] > -1.0e29f)) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = qw4_f2bf(pe);
                p_tg[lr][sub * 4u + j] = as_type<bfloat>(pb);
                lsum += qw4_bf2f(pb);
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
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(v_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                const auto cc = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_f[pv_rb * 16u + uint(cc[1])];
            }
        }
        pv_op.run(tP, tV, o_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase B: trailing ungrouped / partial-group keys in [tail0_min, t_last].
    const uint tail0_min = ((p.pos0 + r0 + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
    const uint t_last    = p.pos0 + r0 + nq - 1u;
    for (uint kp0 = tail0_min; kp0 <= t_last; kp0 += kQw4AttnBK) {
        const uint kpos = kp0 + kk;
        const bool vkey = kpos <= t_last;
        const ulong kv_addr = vkey ? (qw4_nax_kv_addr(page_table, kpos, p.page_tokens, p.hk, kvh) + d0) : 0ul;
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(k_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sK = tK.template slice<128, 16>(int(qk_dh * 128u), int(qk_cb * 16u));
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[qk_dh][qk_rb * 16u][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
            if (nq == kQw4AttnBQ) {
                auto sQ = tQ.template slice<128, 16>(int(qk_dh * 128u), int(qk_rb * 16u));
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            } else if (qk_rb * 16u < nq) {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> sQ(
                    qb_ptr + ulong(qk_rb * 16u) * p.q_row_stride + qk_dh * 128u,
                    dextents<int, 2>(128, int(min(16u, nq - qk_rb * 16u))), array<int, 2>{1, int(p.q_row_stride)});
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
                qk_op.run(sQ, sK, s_ct);
                s_ct.store(tS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint lr  = tid >> 3;
            const uint sub = tid & 7u;
            const uint tq  = p.pos0 + r0 + lr;
            const uint tail0_q = ((tq + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
            float sv[4];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 4u; ++j) {
                const uint kk_j = sub * 4u + j;
                const uint pos_j = kp0 + kk_j;
                const bool vis = (lr < nq) && (pos_j >= tail0_q) && (pos_j <= tq);
                const float s = (s_part[0][lr][kk_j] + s_part[1][lr][kk_j]) * c;
                sv[j] = vis ? s : kQw4NaxNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const bool any_vis = tmax > -1.0e29f;
            const float m_new = any_vis ? max(m_old, tmax) : m_old;
            const float fac   = any_vis ? exp2(m_old - m_new) : 1.0f;
            float lsum = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const float pe = (any_vis && (sv[j] > -1.0e29f)) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = qw4_f2bf(pe);
                p_tg[lr][sub * 4u + j] = as_type<bfloat>(pb);
                lsum += qw4_bf2f(pb);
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
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(v_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                const auto cc = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_f[pv_rb * 16u + uint(cc[1])];
            }
        }
        pv_op.run(tP, tV, o_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) {
            continue;
        }
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = pv_rb * 16u + uint(cc[1]);
        const uint d   = pv_dq * 64u + uint(cc[0]);
        if (row >= nq) {
            continue;
        }
        const float ov = qw4_rA(precise::divide(o_ct[i], row_l[row]));
        const ulong r  = ulong(r0 + row);
        const float gv = qw4_rA(qw4_nax_sigmoid(qw4_bf2f(gate[r * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        out[r * p.o_row_stride + ulong(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase L2 (P6L_QSA_BQ2G8): Sparse QSA prefill kernel batched over (BQ = 2 queries) x (G = H / Hk <= 8 heads)
// per threadgroup (16 rows x 128 threads / 4 simdgroups, ~29.3 KiB TG).
// Fixes the 16K QSA sorted-union blowup of BQ=32 while keeping NAX 16x16x128 QK^T and 16x64x32 PV.
// Grid: (n_tiles_bq2, Hk, 1) x 128 threads, aligned to abs_pos / 2 blocks for 0-bit 64-grid parity.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_prefill_nax_sparse_bq2g8(
    device const bfloat*       q          [[buffer(0)]],
    device const ushort*       gate       [[buffer(1)]],
    device const ushort*       k_pool     [[buffer(2)]],
    device const ushort*       v_pool     [[buffer(3)]],
    device const int*          page_table [[buffer(4)]],
    device const int*          sel        [[buffer(5)]],
    device const uint*         sel_count  [[buffer(6)]],
    device ushort*             out        [[buffer(7)]],
    constant Qw4NaxAttnParams& p          [[buffer(8)]],
    uint2                      tg         [[threadgroup_position_in_grid]],
    uint2                      grid       [[threadgroups_per_grid]],
    uint                       tid        [[thread_index_in_threadgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]])
{
    threadgroup bfloat q_tg[16][kQw4AttnD];
    threadgroup bfloat kv_tg[kQw4AttnBK][kQw4AttnD];
    threadgroup float  s_part[2][16][kQw4AttnBK];
    threadgroup bfloat p_tg[16][kQw4AttnBK];
    threadgroup float  row_m[16];
    threadgroup float  row_l[16];
    threadgroup float  row_f[16];
    threadgroup uint   tg_g[8];
    threadgroup uint   tg_mask[8];
    threadgroup uint   tg_ng;

    const uint qb  = grid.x - 1u - tg.x;
    const uint kvh = tg.y;
    const uint G   = max(p.heads / p.hk, 1u);
    const uint t_start = p.pos0 + p.row_lo;
    const uint t_end   = p.pos0 + p.row_hi;
    const uint tile0   = t_start >> 1;
    const uint tblk    = (tile0 + qb) << 1;
    const uint t_a     = max(t_start, tblk);
    const uint t_b     = min(t_end, tblk + 2u);
    if (t_a >= t_b) {
        return;
    }
    const uint r0    = t_a - p.pos0;
    const uint nq    = t_b - t_a;
    const uint nrow  = nq * G;
    const float c    = p.scale * kQw4NaxLog2e;

    if (tid < 16u) {
        row_m[tid] = kQw4NaxNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    // Load up to 2 queries x G heads (<= 16 rows x 256 BF16) into q_tg; zero-pad inactive rows.
    {
        const uint row   = tid >> 3;
        const uint qd0   = (tid & 7u) * 32u;
        const uint q_idx = row / G;
        const uint g_idx = row - q_idx * G;
        const bool vq    = q_idx < nq;
        const ulong q_addr =
            vq ? (ulong(r0 + q_idx) * p.q_row_stride + ulong(kvh * G + g_idx) * p.q_head_stride + qd0) : 0ul;
        device const ushort* qb_dev = reinterpret_cast<device const ushort*>(q);
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&q_tg[row][qd0 + u * 8u]) =
                vq ? *reinterpret_cast<device const uint4*>(qb_dev + q_addr + u * 8u) : uint4(0u);
        }
    }

    const uint qk_cb = sg & 1u;
    const uint qk_dh = sg >> 1;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(16, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_qt = tensor<threadgroup bfloat, extents<int, 256, 16>, tensor_inline>;
    using ten_kt = tensor<threadgroup bfloat, extents<int, 256, 32>, tensor_inline>;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>;
    ten_qt tQ(&q_tg[0][0], extents<int, 256, 16>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_kt tK(&kv_tg[0][0], extents<int, 256, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_p  tP(&p_tg[0][0], extents<int, 32, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
    ten_vt tV(&kv_tg[0][sg * 64u], extents<int, 64, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vt, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kk = tid >> 2;
    const uint d0 = (tid & 3u) * 64u;

    // Phase A: 2-way sorted merge over sel[r0] and (optional) sel[r0 + 1], 8 groups (32 keys) per step.
    uint i0 = 0u;
    uint i1 = 0u;
    const uint lim0 = (tid == 0u) ? sel_count[r0] : 0u;
    const uint lim1 = (tid == 0u && nq > 1u) ? sel_count[r0 + 1u] : 0u;
    device const int* sel0 = sel + ulong(r0) * p.sel_stride;
    device const int* sel1 = (nq > 1u) ? (sel + ulong(r0 + 1u) * p.sel_stride) : sel0;
    uint g0 = (tid == 0u && i0 < lim0) ? uint(sel0[0]) : 0xFFFFFFFFu;
    uint g1 = (tid == 0u && i1 < lim1) ? uint(sel1[0]) : 0xFFFFFFFFu;

    for (;;) {
        if (tid == 0u) {
            uint u = 0u;
            for (; u < 8u; ++u) {
                const uint mg = min(g0, g1);
                if (mg == 0xFFFFFFFFu) {
                    break;
                }
                uint m = 0u;
                if (g0 == mg) {
                    m |= 1u;
                    ++i0;
                    g0 = (i0 < lim0) ? uint(sel0[i0]) : 0xFFFFFFFFu;
                }
                if (g1 == mg) {
                    m |= 2u;
                    ++i1;
                    g1 = (i1 < lim1) ? uint(sel1[i1]) : 0xFFFFFFFFu;
                }
                tg_g[u] = mg;
                tg_mask[u] = m;
            }
            tg_ng = u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ng = tg_ng;
        if (ng == 0u) {
            break;
        }
        const uint nk = ng * QW4_QSA_RATIO;
        const bool vkey = kk < nk;
        const ulong kv_addr = vkey
                                  ? (qw4_nax_kv_addr(page_table, tg_g[kk >> 2] * QW4_QSA_RATIO + (kk & 3u),
                                                     p.page_tokens, p.hk, kvh) +
                                     d0)
                                  : 0ul;
        for (uint u = 0u; u < 8u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(k_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sQ = tQ.template slice<128, 16>(int(qk_dh * 128u), 0);
            auto sK = tK.template slice<128, 16>(int(qk_dh * 128u), int(qk_cb * 16u));
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[qk_dh][0][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
            auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
            qk_op.run(sQ, sK, s_ct);
            s_ct.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint lr    = tid >> 3;
            const uint sub   = tid & 7u;
            const uint q_idx = lr / G;
            float sv[4];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 4u; ++j) {
                const uint kk_j = sub * 4u + j;
                const bool vis = (lr < nrow) && (kk_j < nk) && (((tg_mask[kk_j >> 2] >> q_idx) & 1u) != 0u);
                const float s = (s_part[0][lr][kk_j] + s_part[1][lr][kk_j]) * c;
                sv[j] = vis ? s : kQw4NaxNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const bool any_vis = tmax > -1.0e29f;
            const float m_new = any_vis ? max(m_old, tmax) : m_old;
            const float fac   = any_vis ? exp2(m_old - m_new) : 1.0f;
            float lsum = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const float pe = (any_vis && (sv[j] > -1.0e29f)) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = qw4_f2bf(pe);
                p_tg[lr][sub * 4u + j] = as_type<bfloat>(pb);
                lsum += qw4_bf2f(pb);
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
        for (uint u = 0u; u < 8u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(v_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                const auto cc = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_f[uint(cc[1])];
            }
        }
        pv_op.run(tP, tV, o_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase B: trailing ungrouped / partial-group keys in [tail0_min, t_last].
    const uint tail0_min = ((p.pos0 + r0 + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
    const uint t_last    = p.pos0 + r0 + nq - 1u;
    for (uint kp0 = tail0_min; kp0 <= t_last; kp0 += kQw4AttnBK) {
        const uint kpos = kp0 + kk;
        const bool vkey = kpos <= t_last;
        const ulong kv_addr = vkey ? (qw4_nax_kv_addr(page_table, kpos, p.page_tokens, p.hk, kvh) + d0) : 0ul;
        for (uint u = 0u; u < 8u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(k_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sQ = tQ.template slice<128, 16>(int(qk_dh * 128u), 0);
            auto sK = tK.template slice<128, 16>(int(qk_dh * 128u), int(qk_cb * 16u));
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[qk_dh][0][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
            auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
            qk_op.run(sQ, sK, s_ct);
            s_ct.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint lr      = tid >> 3;
            const uint sub     = tid & 7u;
            const uint q_idx   = lr / G;
            const uint tq      = p.pos0 + r0 + q_idx;
            const uint tail0_q = ((tq + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
            float sv[4];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 4u; ++j) {
                const uint kk_j = sub * 4u + j;
                const uint pos_j = kp0 + kk_j;
                const bool vis = (lr < nrow) && (pos_j >= tail0_q) && (pos_j <= tq);
                const float s = (s_part[0][lr][kk_j] + s_part[1][lr][kk_j]) * c;
                sv[j] = vis ? s : kQw4NaxNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const bool any_vis = tmax > -1.0e29f;
            const float m_new = any_vis ? max(m_old, tmax) : m_old;
            const float fac   = any_vis ? exp2(m_old - m_new) : 1.0f;
            float lsum = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const float pe = (any_vis && (sv[j] > -1.0e29f)) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = qw4_f2bf(pe);
                p_tg[lr][sub * 4u + j] = as_type<bfloat>(pb);
                lsum += qw4_bf2f(pb);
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
        for (uint u = 0u; u < 8u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) =
                vkey ? *reinterpret_cast<device const uint4*>(v_pool + kv_addr + u * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                const auto cc = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_f[uint(cc[1])];
            }
        }
        pv_op.run(tP, tV, o_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) {
            continue;
        }
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = uint(cc[1]);
        const uint d   = sg * 64u + uint(cc[0]);
        if (row >= nrow) {
            continue;
        }
        const uint q_idx = row / G;
        const uint g_idx = row - q_idx * G;
        const uint h     = kvh * G + g_idx;
        const float ov   = qw4_rA(precise::divide(o_ct[i], row_l[row]));
        const ulong r    = ulong(r0 + q_idx);
        const float gv   = qw4_rA(qw4_nax_sigmoid(qw4_bf2f(gate[r * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        out[r * p.o_row_stride + ulong(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase M (P6M_QSA_BQ4G8): Sparse QSA prefill kernel batched over (BQ = 4 queries) x (G = H / Hk <= 8 heads)
// = up to 32 rows per threadgroup, BK = 16 gathered keys per step, 256 threads (8 simdgroups).
//
// Tiles are aligned to absolute (pos / 4) blocks, i.e. exactly one QSA compress group of query positions, so
//   * every 64-grid chunk decomposition is 0-bit identical (64 % 4 == 0), and
//   * the Phase B tail [tail0_min, t_last] spans at most 4 keys (one BK = 16 step).
// Row lr = q_idx * G + g_idx holds query r0 + q_idx, head kvh * G + g_idx (zero-padded rows lr >= nq * G).
//
// Per BK = 16 step (all 8 simdgroups on the NAX in both products):
//   S = Q K^T : simdgroup sg -> rows [16 rb, 16 rb + 16) (rb = sg & 1) over dims [64 dq, 64 dq + 64) (dq = sg >> 1),
//               16x16x64. dq in {0, 1} store FP32 partials to s_part[dq]; after a barrier dq in {2, 3} add theirs
//               element-wise into s_part[dq - 2]. Softmax sums (s_part[0] + s_part[1]) = ((s0 + s2) + (s1 + s3)).
//   softmax   : 8 threads per row, 2 keys each (32 rows x 8 = 256 threads), finite -1e30 masks.
//   O += P V  : simdgroup sg owns O[16 rows (sg & 1)][64 dims (sg >> 1)], 16x64x16.
// V rows are prefetched into registers with K and written into kv_tg once QK^T has consumed K.
//
// Threadgroup memory (bytes, <= 30 KiB so occupancy >= bq2g8's 29.3 KiB footprint):
//   q_tg   [32][256] bf16  16384
//   kv_tg  [16][256] bf16   8192   (K, then V of the same 16 keys)
//   s_part [2][32][16] f32  4096
//   p_tg   [32][16] bf16    1024
//   row_m / row_l / row_f [32] f32  384
//   tg_g[4] + tg_mask[4] + tg_ng u32  36
//   total                  30116 B (29.41 KiB)
// Grid: (((pos0 + row_hi - 1) >> 2) - ((pos0 + row_lo) >> 2) + 1, Hk, 1) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_prefill_nax_sparse_bq4g8(
    device const bfloat*       q          [[buffer(0)]],
    device const ushort*       gate       [[buffer(1)]],
    device const ushort*       k_pool     [[buffer(2)]],
    device const ushort*       v_pool     [[buffer(3)]],
    device const int*          page_table [[buffer(4)]],
    device const int*          sel        [[buffer(5)]],
    device const uint*         sel_count  [[buffer(6)]],
    device ushort*             out        [[buffer(7)]],
    constant Qw4NaxAttnParams& p          [[buffer(8)]],
    uint2                      tg         [[threadgroup_position_in_grid]],
    uint2                      grid       [[threadgroups_per_grid]],
    uint                       tid        [[thread_index_in_threadgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]])
{
    constexpr uint BQ   = 4u;
    constexpr uint ROWS = 32u;
    constexpr uint BK   = kQw4AttnSBK;                 // 16 keys = 4 QSA groups
    constexpr uint NGB  = BK / QW4_QSA_RATIO;          // groups per step
    threadgroup bfloat q_tg[ROWS][kQw4AttnD];
    threadgroup bfloat kv_tg[BK][kQw4AttnD];
    threadgroup float  s_part[2][ROWS][BK];
    threadgroup bfloat p_tg[ROWS][BK];
    threadgroup float  row_m[ROWS];
    threadgroup float  row_l[ROWS];
    threadgroup float  row_f[ROWS];
    threadgroup uint   tg_g[NGB];
    threadgroup uint   tg_mask[NGB];
    threadgroup uint   tg_ng;

    const uint qb  = grid.x - 1u - tg.x;
    const uint kvh = tg.y;
    const uint G   = max(p.heads / p.hk, 1u);
    const uint t_start = p.pos0 + p.row_lo;
    const uint t_end   = p.pos0 + p.row_hi;
    const uint tile0   = t_start >> 2;
    const uint tblk    = (tile0 + qb) << 2;
    const uint t_a     = max(t_start, tblk);
    const uint t_b     = min(t_end, tblk + BQ);
    if (t_a >= t_b || G > 8u) {
        return;
    }
    const uint r0   = t_a - p.pos0;
    const uint nq   = t_b - t_a;
    const uint nrow = nq * G;
    const float c   = p.scale * kQw4NaxLog2e;

    if (tid < ROWS) {
        row_m[tid] = kQw4NaxNegBig;
        row_l[tid] = 0.0f;
        row_f[tid] = 1.0f;
    }

    // Q: up to 4 queries x G heads (<= 32 rows x 256 BF16) -> q_tg; rows >= nrow are zero.
    {
        const uint row   = tid >> 3;
        const uint qd0   = (tid & 7u) * 32u;
        const uint q_idx = row / G;
        const uint g_idx = row - q_idx * G;
        const bool vq    = q_idx < nq;
        const ulong q_addr =
            vq ? (ulong(r0 + q_idx) * p.q_row_stride + ulong(kvh * G + g_idx) * p.q_head_stride + qd0) : 0ul;
        device const ushort* qb_dev = reinterpret_cast<device const ushort*>(q);
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&q_tg[row][qd0 + u * 8u]) =
                vq ? *reinterpret_cast<device const uint4*>(qb_dev + q_addr + u * 8u) : uint4(0u);
        }
    }

    // NAX geometry (identical split for S = Q K^T and O += P V).
    const uint rb   = sg & 1u;              // 16-row half
    const uint dq   = sg >> 1;              // 64-dim quarter
    const bool live = rb * 16u < nrow;      // simdgroup-uniform: skip the all-zero second row half
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 64, 16, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_qt = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using ten_kt = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using ten_st = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 16, 16>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    ten_qt tQ(&q_tg[rb * 16u][dq * 64u], extents<int, 64, 16>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_kt tK(&kv_tg[0][dq * 64u], extents<int, 64, 16>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_st tS(&s_part[dq & 1u][rb * 16u][0], extents<int, 16, 16>(), array<int, 2>{1, int(BK)});
    ten_p  tP(&p_tg[rb * 16u][0], extents<int, 16, 16>(), array<int, 2>{1, int(BK)});
    ten_vt tV(&kv_tg[0][dq * 64u], extents<int, 64, 16>(), array<int, 2>{1, int(kQw4AttnD)});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vt, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
        }
    }

    // K / V gather: 16 threads per key row, 16 BF16 (2 x uint4) each — fully coalesced 512-B rows.
    const uint kk = tid >> 4;
    const uint d0 = (tid & 15u) * 16u;

    // Phase A sorted-union cursor state in simdgroup 0 (lane l < nq owns query r0 + l).
    uint cur_i = 0u;
    const bool own = sg == 0u && lane < nq;
    const uint lim = own ? sel_count[r0 + lane] : 0u;
    device const int* sel_row = sel + ulong(own ? (r0 + lane) : r0) * p.sel_stride;
    uint cur_g = (cur_i < lim) ? uint(sel_row[0]) : 0xFFFFFFFFu;
    // Next <= 4 union groups (ascending) with their 4-bit query masks -> tg_g / tg_mask / tg_ng (simdgroup 0).
    auto merge = [&]() {
        uint u = 0u;
        for (; u < NGB; ++u) {
            const uint mg = simd_min(cur_g);
            if (mg == 0xFFFFFFFFu) {
                break;
            }
            const uint mask = simd_or((cur_g == mg) ? (1u << lane) : 0u);
            if (lane == 0u) {
                tg_g[u] = mg;
                tg_mask[u] = mask;
            }
            if (cur_g == mg) {
                ++cur_i;
                cur_g = (cur_i < lim) ? uint(sel_row[cur_i]) : 0xFFFFFFFFu;
            }
        }
        if (lane == 0u) {
            tg_ng = u;
        }
    };
    if (sg == 0u) {
        merge();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One BK = 16 step: gathered keys (K / V rows already addressed) -> online softmax update of O.
    //   phase_b = false: key kk_j belongs to union group slot kk_j >> 2 (visible iff its query bit is set);
    //   phase_b = true : key kk_j sits at kp0 + kk_j (visible iff tail0_q <= pos <= t_q).
    // `next_merge` runs the following Phase A merge in simdgroup 0 once tg_g / tg_mask are dead.
    auto step = [&](const ulong kv_addr, const bool vkey, const uint nk, const bool phase_b, const uint kp0,
                    const bool next_merge) {
        uint4 kr[2];
        uint4 vr[2];
        for (uint u = 0u; u < 2u; ++u) {
            kr[u] = vkey ? *reinterpret_cast<device const uint4*>(k_pool + kv_addr + u * 8u) : uint4(0u);
            vr[u] = vkey ? *reinterpret_cast<device const uint4*>(v_pool + kv_addr + u * 8u) : uint4(0u);
        }
        for (uint u = 0u; u < 2u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) = kr[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q K^T: 8 partial 16x16x64 tiles -> 2 FP32 partials per element.
        auto s_ct = qk_op.template get_destination_cooperative_tensor<ten_qt, ten_kt, float>();
        if (live) {
            qk_op.run(tQ, tK, s_ct);
            if (dq < 2u) {
                s_ct.store(tS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 2u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) = vr[u];
        }
        if (live && dq >= 2u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) {
                    const auto cc = s_ct.get_multidimensional_index(i);
                    s_part[dq & 1u][rb * 16u + uint(cc[1])][uint(cc[0])] += s_ct[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax: 8 threads per row, 2 keys each.
        {
            const uint lr      = tid >> 3;
            const uint sub     = tid & 7u;
            const uint q_idx   = lr / G;
            const uint tq      = p.pos0 + r0 + q_idx;
            const uint tail0_q = ((tq + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
            float sv[2];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 2u; ++j) {
                const uint kk_j = sub * 2u + j;
                bool vis;
                if (phase_b) {
                    const uint pos_j = kp0 + kk_j;
                    vis = (lr < nrow) && (pos_j >= tail0_q) && (pos_j <= tq);
                } else {
                    const uint slot  = kk_j >> 2;
                    const uint pos_j = tg_g[slot] * QW4_QSA_RATIO + (kk_j & 3u);
                    vis = (lr < nrow) && (kk_j < nk) && (((tg_mask[slot] >> q_idx) & 1u) != 0u) && (pos_j <= tq);
                }
                const float s = (s_part[0][lr][kk_j] + s_part[1][lr][kk_j]) * c;
                sv[j] = vis ? s : kQw4NaxNegBig;
                tmax  = max(tmax, sv[j]);
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
            const float m_old = row_m[lr];
            const bool any_vis = tmax > -1.0e29f;
            const float m_new = any_vis ? max(m_old, tmax) : m_old;
            const float fac   = any_vis ? exp2(m_old - m_new) : 1.0f;
            float lsum = 0.0f;
            for (uint j = 0u; j < 2u; ++j) {
                const float pe = (any_vis && (sv[j] > -1.0e29f)) ? exp2(sv[j] - m_new) : 0.0f;
                const ushort pb = qw4_f2bf(pe);
                p_tg[lr][sub * 2u + j] = as_type<bfloat>(pb);
                lsum += qw4_bf2f(pb);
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

        // tg_g / tg_mask / tg_ng are dead for this step: simdgroup 0 prepares the next union batch.
        if (next_merge && sg == 0u) {
            merge();
        }
        if (live) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
                if (o_ct.is_valid_element(i)) {
                    const auto cc = o_ct.get_multidimensional_index(i);
                    o_ct[i] *= row_f[rb * 16u + uint(cc[1])];
                }
            }
            pv_op.run(tP, tV, o_ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    // Phase A: union of the selected groups, 4 groups (16 keys) per step.
    for (;;) {
        const uint ng = tg_ng;
        if (ng == 0u) {
            break;
        }
        const uint nk   = ng * QW4_QSA_RATIO;
        const bool vkey = kk < nk;
        const ulong kv_addr =
            vkey ? (qw4_nax_kv_addr(page_table, tg_g[kk >> 2] * QW4_QSA_RATIO + (kk & 3u), p.page_tokens, p.hk, kvh) + d0)
                 : 0ul;
        step(kv_addr, vkey, nk, false, 0u, true);
    }

    // Phase B: trailing ungrouped / partial-group keys [tail0_min, t_last] (<= 4 keys: one step at most).
    const uint tail0_min = ((p.pos0 + r0 + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
    const uint t_last    = p.pos0 + r0 + nq - 1u;
    for (uint kp0 = tail0_min; kp0 <= t_last; kp0 += BK) {
        const uint kpos = kp0 + kk;
        const bool vkey = kpos <= t_last;
        const ulong kv_addr = vkey ? (qw4_nax_kv_addr(page_table, kpos, p.page_tokens, p.hk, kvh) + d0) : 0ul;
        step(kv_addr, vkey, 0u, true, kp0, false);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) {
            continue;
        }
        const auto cc  = o_ct.get_multidimensional_index(i);
        const uint row = rb * 16u + uint(cc[1]);
        const uint d   = dq * 64u + uint(cc[0]);
        if (row >= nrow) {
            continue;
        }
        const uint q_idx = row / G;
        const uint g_idx = row - q_idx * G;
        const uint h     = kvh * G + g_idx;
        const float ov   = qw4_rA(precise::divide(o_ct[i], row_l[row]));
        const ulong r    = ulong(r0 + q_idx);
        const float gv   = qw4_rA(qw4_nax_sigmoid(qw4_bf2f(gate[r * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        out[r * p.o_row_stride + ulong(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

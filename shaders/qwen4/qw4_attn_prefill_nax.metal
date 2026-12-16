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
// Batched sparse variants: _bq32 (Phase L2), _bq2g8 (Phase L2), _bq4g8 (Phase M), _bq8g8_p6r (Phase R: 8 tokens
//   x 8 heads, threadgroup bitmap union instead of a serial device-load merge; see its block comment), _bq2g8_p6r
//   (Phase R wave 2: 0-bit bq2g8 with a parallel rank-merge union and a prefetched 256-thread gather).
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

// ---------------------------------------------------------------------------------------------------------
// Phase R (P6R_QSA16K, rollback DYNAMO_NO_P6R_QSA16K=1): qw4_attn_prefill_nax_sparse_bq8g8_p6r.
//
// (BQ = 8 queries) x (G = H / Hk <= 8 heads) = 64 rows per threadgroup, BK = 32 gathered keys (8 QSA groups) per
// step, 256 threads (8 simdgroups). Tiles are aligned to absolute (pos / 8) blocks, so every 64-grid chunk
// decomposition is 0-bit identical, and the Phase B tail [tail0_min, t_last] spans <= 11 keys (one step).
//
// Why: the earlier batched kernels merge the BQ sorted `sel` rows with a SERIAL cursor walk in one thread /
// simdgroup — every union group costs one dependent device load (~8 per 32-key step), so a step is latency bound.
// Here the union of the tile's selections is built ONCE per window as a threadgroup bitmap (one byte per group,
// bit q = query q selected it; 256 threads, independent coalesced loads + TG atomic_or), and each step's next
// 8 union groups come from a 32-wide ballot / popcount scan of that bitmap in simdgroup 0 (no device loads,
// overlapped with the in-flight gather). With realistic QSA selections (consecutive tokens share most groups)
// the union of 8 tokens stays far below 8 x 512, so K / V gather traffic per token drops ~2-4x vs bq2g8 while the
// NAX tiles grow to 64 rows.
//
// Per step (4 threadgroup barriers; the K / V rows of step k + 1 are loaded into registers during O += P V of
// step k, and simdgroup 0 runs the bitmap merge of step k + 1 at the top of step k):
//   S = Q K^T : simdgroup g = query head kvh * G + g, rows = the BQ tokens (Q straight from device, ragged
//               dextents => rows >= nq never read), 16 x 32 x 256 NAX, FP32 -> s_tg[g * 8 + q][key].
//   softmax   : 4 threads per row, 8 keys each, finite -1e30 masks with explicit selects (fast-math safe);
//               running max / sum live in the registers of the row's threads; P (BF16) overwrites the S row
//               in place (same simdgroup, after a simdgroup barrier).
//   O += P V  : simdgroup s owns O[16 rows (heads 2 (s & 3), 2 (s & 3) + 1)][128 dims (s >> 2)], 2 x 16x64x32.
// Threadgroup memory: kv_tg 16384 + s_tg / P 8192 + bitmap 4096 + row_f 256 + merge slots 136 = 29064 B.
// Union windows of 4096 groups (contexts <= 16K tokens: one window); longer contexts loop over windows in
// ascending group order, so the step sequence (and every output bit) is independent of the window count.
// Grid: (((pos0 + row_hi - 1) >> 3) - ((pos0 + row_lo) >> 3) + 1, Hk, 1) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
constant constexpr uint kQw4P6rBQ  = 8u;     // queries per tile
constant constexpr uint kQw4P6rBK  = 32u;    // keys per step (8 QSA groups)
constant constexpr uint kQw4P6rWin = 4096u;  // groups per union-bitmap window

kernel void qw4_attn_prefill_nax_sparse_bq8g8_p6r(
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
    constexpr uint BQ   = kQw4P6rBQ;
    constexpr uint BK   = kQw4P6rBK;
    constexpr uint ROWS = 8u * BQ;                 // 64
    constexpr uint NGB  = BK / QW4_QSA_RATIO;      // 8 groups per step
    constexpr uint WG   = kQw4P6rWin;
    constexpr uint PST  = 2u * BK;                 // P row stride (BF16 elements) == one S row (FP32)
    threadgroup bfloat      kv_tg[BK][kQw4AttnD];
    threadgroup float       s_tg[ROWS][BK];
    threadgroup atomic_uint bm[WG / 4u];
    threadgroup float       row_f[ROWS];
    threadgroup uint        tg_g[2][NGB];
    threadgroup uint        tg_mask[2][NGB];
    threadgroup uint        tg_ng[2];

    const uint qb      = grid.x - 1u - tg.x;
    const uint kvh     = tg.y;
    const uint G       = max(p.heads / p.hk, 1u);
    const uint t_start = p.pos0 + p.row_lo;
    const uint t_end   = p.pos0 + p.row_hi;
    const uint tblk    = (t_start / BQ + qb) * BQ;
    const uint t_a     = max(t_start, tblk);
    const uint t_b     = min(t_end, tblk + BQ);
    if (t_a >= t_b || G > 8u) {
        return;
    }
    const uint r0     = t_a - p.pos0;
    const uint nq     = t_b - t_a;
    const uint t_last = t_b - 1u;
    const float c     = p.scale * kQw4NaxLog2e;

    // Softmax role: row lr = g * 8 + q (query head kvh * G + g, token t_a + q), 4 threads x 8 keys.
    const uint lr      = tid >> 2;
    const uint sub     = tid & 3u;
    const uint rg      = lr >> 3;
    const uint rq      = lr & 7u;
    const bool rvalid  = rg < G && rq < nq;
    const uint tq      = t_a + rq;
    const uint tail0_q = ((tq + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
    float m_run = kQw4NaxNegBig;
    float l_run = 0.0f;

    // Gather role: key kk (0..31), 32 dims (64 B of K and of V) per thread.
    const uint kk = tid >> 3;
    const uint d0 = (tid & 7u) * 32u;

    // S = Q K^T geometry (simdgroup = query head).
    const bool qk_live = sg < G;
    device bfloat* qg_ptr = q + ulong(r0) * p.q_row_stride + ulong(kvh * G + min(sg, G - 1u)) * p.q_head_stride;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(qg_ptr, dextents<int, 2>(int(kQw4AttnD), int(nq)),
                                                              array<int, 2>{1, int(p.q_row_stride)});
    using ten_kt = tensor<threadgroup bfloat, extents<int, 256, 32>, tensor_inline>;
    ten_kt tK(&kv_tg[0][0], extents<int, 256, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    constexpr auto qk_desc = matmul2d_descriptor(16, int(BK), int(kQw4AttnD), false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    // O += P V geometry.
    const uint rb      = sg & 3u;                  // rows [16 rb, 16 rb + 16) = heads 2 rb, 2 rb + 1
    const uint dh      = sg >> 2;                  // dims [128 dh, 128 dh + 128)
    const bool pv_live = 2u * rb < G;
    threadgroup bfloat* p_base = reinterpret_cast<threadgroup bfloat*>(&s_tg[0][0]);
    using ten_p  = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>;
    ten_p  tP(p_base + rb * 16u * PST, extents<int, 32, 16>(), array<int, 2>{1, int(PST)});
    ten_vt tV0(&kv_tg[0][dh * 128u], extents<int, 64, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_vt tV1(&kv_tg[0][dh * 128u + 64u], extents<int, 64, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    constexpr auto pv_desc = matmul2d_descriptor(16, 64, int(BK), false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto o0 = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vt, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vt, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f;
            o1[i] = 0.0f;
        }
    }

    // K / V rows of the next step, held in registers between the issue and the threadgroup stores.
    uint4 kr[4];
    uint4 vr[4];
    auto issue_at = [&](const bool vkey, const uint pos) {
        const ulong a = vkey ? (qw4_nax_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh) + d0) : 0ul;
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            kr[u] = vkey ? *reinterpret_cast<device const uint4*>(k_pool + a + u * 8u) : uint4(0u);
            vr[u] = vkey ? *reinterpret_cast<device const uint4*>(v_pool + a + u * 8u) : uint4(0u);
        }
    };
    auto issue_union = [&](const uint b) {
        const bool vkey = kk < tg_ng[b] * QW4_QSA_RATIO;
        issue_at(vkey, vkey ? (tg_g[b][kk >> 2] * QW4_QSA_RATIO + (kk & 3u)) : 0u);
    };

    // Simdgroup 0: next <= 8 union groups of the current window from the bitmap (ballot / popcount scan).
    uint w0  = 0u;   // window base group
    uint wn  = 0u;   // groups in the window
    uint cur = 0u;   // scan cursor (window relative)
    auto merge = [&](const uint nb) {
        uint filled = 0u;
        while (filled < NGB && cur < wn) {
            const uint gi = cur + lane;
            uint m = 0u;
            if (gi < wn) {
                m = (atomic_load_explicit(&bm[gi >> 2], memory_order_relaxed) >> ((gi & 3u) * 8u)) & 0xFFu;
            }
            const uint bal   = uint(static_cast<simd_vote::vote_t>(simd_ballot(m != 0u)));
            const uint below = popcount(bal & ((1u << lane) - 1u));
            const uint need  = NGB - filled;
            if (m != 0u && below < need) {
                tg_g[nb][filled + below]    = w0 + gi;
                tg_mask[nb][filled + below] = m;
            }
            const uint cnt = popcount(bal);
            if (cnt <= need) {
                filled += cnt;
                cur += 32u;
            } else {
                uint bb = bal;
                for (uint i = 1u; i < need; ++i) {
                    bb &= bb - 1u;           // clear the lowest need - 1 set bits
                }
                cur += ctz(bb) + 1u;         // one past the need-th selected group
                filled = NGB;
            }
        }
        if (lane == 0u) {
            tg_ng[nb] = filled;
        }
    };

    // S = Q K^T (K in kv_tg) -> s_tg rows g * 8 + q.
    auto qk = [&]() {
        if (qk_live) {
            auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(tQ), ten_kt, float>();
            qk_op.run(tQ, tK, s_ct);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) {
                    const auto cc = s_ct.get_multidimensional_index(i);
                    const uint row = uint(cc[1]);
                    if (row < BQ) {
                        s_tg[sg * BQ + row][uint(cc[0])] = s_ct[i];
                    }
                }
            }
        }
    };

    // Online softmax of one step. phase_b = false: key kj sits in union slot kj >> 2 of buffer b (visible iff
    // the row's query bit is set); phase_b = true: key kj sits at kp0 + kj (visible iff tail0_q <= pos <= t_q).
    auto softmax = [&](const bool phase_b, const uint nk, const uint kp0, const uint b) {
        float sv[8];
        float tmax = kQw4NaxNegBig;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            const uint kj = sub * 8u + j;
            bool vis;
            if (phase_b) {
                const uint pos = kp0 + kj;
                vis = rvalid && pos >= tail0_q && pos <= tq;
            } else {
                const uint slot = kj >> 2;
                vis = rvalid && kj < nk && ((tg_mask[b][slot] >> rq) & 1u) != 0u &&
                      (tg_g[b][slot] * QW4_QSA_RATIO + (kj & 3u)) <= tq;
            }
            const float s = s_tg[lr][kj] * c;
            sv[j] = vis ? s : kQw4NaxNegBig;
            tmax  = max(tmax, sv[j]);
        }
        tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
        tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
        const bool any_vis = tmax > -1.0e29f;
        const float m_new  = any_vis ? max(m_run, tmax) : m_run;
        const float fac    = any_vis ? exp2(m_run - m_new) : 1.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup); // every S read of this row precedes the in-place P writes
        float lsum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            const float pe  = (any_vis && (sv[j] > -1.0e29f)) ? exp2(sv[j] - m_new) : 0.0f;
            const ushort pb = qw4_f2bf(pe);
            p_base[lr * PST + sub * 8u + j] = as_type<bfloat>(pb);
            lsum += qw4_bf2f(pb);
        }
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        m_run = m_new;
        l_run = fma(l_run, fac, lsum);
        if (sub == 0u) {
            row_f[lr] = fac;
        }
    };

    // Front half of a step: K -> kv_tg | S = Q K^T | V -> kv_tg + softmax. Ends after the barrier that publishes
    // P / row_f (the caller then issues the next step's loads and runs pv()).
    auto front = [&](const bool phase_b, const uint nk, const uint kp0, const uint b) {
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) = kr[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) = vr[u];
        }
        softmax(phase_b, nk, kp0, b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    auto pv = [&]() {
        if (pv_live) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    const float f = row_f[rb * 16u + uint(o0.get_multidimensional_index(i)[1])];
                    o0[i] *= f;
                    o1[i] *= f;
                }
            }
            pv_op.run(tP, tV0, o0);
            pv_op.run(tP, tV1, o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    // Phase A: the selected groups of the tile, ascending, window by window.
    const uint cg_last = (t_last + 1u) / QW4_QSA_RATIO;
    uint cnt_q[BQ];
    uint cmax = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint qi = 0u; qi < BQ; ++qi) {
        const uint cq = sel_count[r0 + min(qi, nq - 1u)];   // clamped: never addresses rows past the tile
        cnt_q[qi] = qi < nq ? cq : 0u;
        cmax = max(cmax, cnt_q[qi]);
    }
    for (w0 = 0u; w0 < cg_last; w0 += WG) {
        wn  = min(WG, cg_last - w0);
        cur = 0u;
        for (uint i = tid; i < (wn + 3u) / 4u; i += 256u) {
            atomic_store_explicit(&bm[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0u; base < cmax; base += 512u) {
            uint gv[2][BQ];
            _Pragma("clang loop unroll(full)")
            for (uint qi = 0u; qi < BQ; ++qi) {
                device const int* srow = sel + ulong(r0 + min(qi, nq - 1u)) * p.sel_stride;
                _Pragma("clang loop unroll(full)")
                for (uint h2 = 0u; h2 < 2u; ++h2) {
                    const uint idx = base + tid + 256u * h2;
                    gv[h2][qi] = idx < cnt_q[qi] ? uint(srow[idx]) : 0xFFFFFFFFu;
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint qi = 0u; qi < BQ; ++qi) {
                _Pragma("clang loop unroll(full)")
                for (uint h2 = 0u; h2 < 2u; ++h2) {
                    const uint gl = gv[h2][qi] - w0;  // wraps for groups below the window
                    if (gv[h2][qi] >= w0 && gl < wn) {
                        atomic_fetch_or_explicit(&bm[gl >> 2], (1u << qi) << ((gl & 3u) * 8u), memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            merge(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint b = 0u;
        if (tg_ng[0] == 0u) {
            continue;
        }
        issue_union(0u);
        for (;;) {
            if (sg == 0u) {
                merge(b ^ 1u);
            }
            front(false, tg_ng[b] * QW4_QSA_RATIO, 0u, b);
            const uint nn = tg_ng[b ^ 1u];
            if (nn != 0u) {
                issue_union(b ^ 1u);
            }
            pv();
            b ^= 1u;
            if (nn == 0u) {
                break;
            }
        }
    }

    // Phase B: trailing ungrouped / partial-group keys [tail0_min, t_last] (<= 11 keys: one step).
    const uint tail0_min = ((t_a + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
    for (uint kp0 = tail0_min; kp0 <= t_last; kp0 += BK) {
        const uint kpos = kp0 + kk;
        issue_at(kpos <= t_last, kpos);
        front(true, 0u, kp0, 0u);
        pv();
    }

    if (sub == 0u) {
        row_f[lr] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!pv_live) {
        return;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (!o0.is_valid_element(i)) {
            continue;
        }
        const auto cc  = o0.get_multidimensional_index(i);
        const uint row = rb * 16u + uint(cc[1]);
        const uint g   = row >> 3;
        const uint qi  = row & 7u;
        if (g >= G || qi >= nq) {
            continue;
        }
        const uint h     = kvh * G + g;
        const float lsum = row_f[row];
        const ulong r    = ulong(r0 + qi);
        const uint dA    = dh * 128u + uint(cc[0]);
        const uint dB    = dA + 64u;
        const ulong gb   = r * p.g_row_stride + ulong(h) * p.g_head_stride;
        const ulong ob   = r * p.o_row_stride + ulong(h) * p.o_head_stride;
        const float oa   = qw4_rA(precise::divide(o0[i], lsum));
        const float obv  = qw4_rA(precise::divide(o1[i], lsum));
        out[ob + dA] = qw4_f2bf(oa * qw4_rA(qw4_nax_sigmoid(qw4_bf2f(gate[gb + dA]))));
        out[ob + dB] = qw4_f2bf(obv * qw4_rA(qw4_nax_sigmoid(qw4_bf2f(gate[gb + dB]))));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Phase R wave 2 (P6R_QSA16K_V2, rollback DYNAMO_NO_P6R_QSA16K_V2=1): qw4_attn_prefill_nax_sparse_bq2g8_p6r.
//
// 0-bit drop-in for qw4_attn_prefill_nax_sparse_bq2g8: same (BQ = 2) x (G <= 8) = 16-row tiles on the absolute
// pos / 2 grid, same BK = 32 step sequence (ascending union, 8 groups per step, then the Phase B tail), same NAX
// S tiles (simdgroup s < 4 -> 16x16x128 over (key half s & 1, dim half s >> 1), summed s_part[0] + s_part[1]), same
// softmax threads / shuffle tree and the same epilogue; O += P V runs the same per-element K = 32 key reduction,
// split over all 8 simdgroups (16x32x32 over dims [32 s, 32 s + 32) instead of 16x64x32 on 4). Every output bit
// equals bq2g8's (test_qwen4_nax p6r_qsa_v2: 0-bit on every case); only the schedule changes:
//   * bq2g8 walks the 2-way sorted merge with ONE thread, one dependent device load per union group (~8 per
//     step) — the step is latency bound on that chain (~0.07 us/step aggregate at 16K, flat in the overlap).
//     Here the whole union is built ONCE per tile, in parallel: both sel rows are staged (coalesced) in kv_tg,
//     every element finds its rank in the other row by a 10-step binary search, and a threadgroup prefix sum of
//     the duplicate flags gives each group its slot in the ascending union (u_g, 2-bit query masks in u_m).
//   * 256 threads (8 simdgroups): the gather is 64 B of K + 64 B of V per thread (4 x uint4 each, 512-B rows
//     coalesced over 8 lanes); the K / V rows of step k + 1 are register-prefetched while step k runs
//     (K right after K(k) is published, V right after V(k) is published), and the page-table entry of step
//     k + 2 is resolved one step ahead, so the only device loads on the critical path are the in-flight K / V.
//   * QK^T and the softmax (threads 0..127) run on simdgroups 0..3 exactly as in bq2g8; P V uses all 8.
// Measured (test_qwen4_nax p6r_qsa_v2_bench, H = 16, Hk = 2, budget 512, rows = 2048, pos0 4096..14336): 1.40-1.47x
// vs bq2g8 at 80 / 40 / 15 % consecutive-token overlap alike — the step sequence is bq2g8's, each step is cheaper.
// The cost per union group is the same with cache-resident K / V (keep = 1.0 diagnostic), i.e. the step is bound by
// on-chip work (barriers / NAX / TG traffic), not DRAM. Rejected: guarded-half NAX (AGENTS.md §1.4 forbids
// bfloat x half; converting Q / K / V / P to half adds ALU on a step-bound loop and breaks the 0-bit contract) and
// BQ >= 4 tiles (masked NAX work per token grows with the BQ-token union: union4 / union2 = 1.32 / 1.65 / 1.75 at
// 80 / 40 / 15 % overlap, and the step is on-chip bound, so the K / V bytes saved do not pay for it).
// Requires sel_count <= 512 per row and group ids < 65536 (contexts < 262144 tokens); the host falls back to
// bq2g8 otherwise.
// Threadgroup memory: q 8192 + kv 16384 + s_part 4096 + P 1024 + row m/l/f 192 + u_g 2048 + u_m 256 + 32 = 32224 B.
// Grid: (((pos0 + row_hi - 1) >> 1) - ((pos0 + row_lo) >> 1) + 1, Hk, 1) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
constant constexpr uint kQw4P6r2Sel = 512u;              // max sel_count per row
constant constexpr uint kQw4P6r2Cap = 2u * kQw4P6r2Sel;  // max union groups per 2-token tile

// Number of elements < x in the ascending 512-entry array a (entries past the row count are 0xFFFFFFFF).
static inline uint qw4_p6r2_rank(threadgroup const uint* a, uint x) {
    uint pos = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint step = 512u; step > 0u; step >>= 1) {
        if (pos + step <= kQw4P6r2Sel && a[pos + step - 1u] < x) {
            pos += step;
        }
    }
    return pos;
}

kernel void qw4_attn_prefill_nax_sparse_bq2g8_p6r(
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
    threadgroup bfloat      q_tg[16][kQw4AttnD];
    threadgroup bfloat      kv_tg[kQw4AttnBK][kQw4AttnD];
    threadgroup float       s_part[2][16][kQw4AttnBK];
    threadgroup bfloat      p_tg[16][kQw4AttnBK];
    threadgroup float       row_m[16];
    threadgroup float       row_l[16];
    threadgroup float       row_f[16];
    threadgroup ushort      u_g[kQw4P6r2Cap];
    threadgroup atomic_uint u_m[kQw4P6r2Cap / 16u];
    threadgroup uint        sg_tot[8];

    const uint qb  = grid.x - 1u - tg.x;
    const uint kvh = tg.y;
    const uint G   = max(p.heads / p.hk, 1u);
    const uint t_start = p.pos0 + p.row_lo;
    const uint t_end   = p.pos0 + p.row_hi;
    const uint tile0   = t_start >> 1;
    const uint tblk    = (tile0 + qb) << 1;
    const uint t_a     = max(t_start, tblk);
    const uint t_b     = min(t_end, tblk + 2u);
    if (t_a >= t_b || G > 8u) {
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
    if (tid < kQw4P6r2Cap / 16u) {
        atomic_store_explicit(&u_m[tid], 0u, memory_order_relaxed);
    }

    // Q: 2 queries x G heads (<= 16 rows x 256 BF16) -> q_tg, rows >= nrow zero (16 threads per row, 2 x uint4).
    {
        const uint row   = tid >> 4;
        const uint qd0   = (tid & 15u) * 16u;
        const uint q_idx = row / G;
        const uint g_idx = row - q_idx * G;
        const bool vq    = q_idx < nq;
        const ulong q_addr =
            vq ? (ulong(r0 + q_idx) * p.q_row_stride + ulong(kvh * G + g_idx) * p.q_head_stride + qd0) : 0ul;
        device const ushort* qb_dev = reinterpret_cast<device const ushort*>(q);
        for (uint u = 0u; u < 2u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&q_tg[row][qd0 + u * 8u]) =
                vq ? *reinterpret_cast<device const uint4*>(qb_dev + q_addr + u * 8u) : uint4(0u);
        }
    }

    // ---- Phase A union, built once: rank merge of sel[r0] (A) and sel[r0 + 1] (B) in kv_tg scratch ------------
    uint n_union = 0u;
    {
        threadgroup uint* sA = reinterpret_cast<threadgroup uint*>(&kv_tg[0][0]);
        threadgroup uint* sB = sA + kQw4P6r2Sel;
        threadgroup uint* dP = sB + kQw4P6r2Sel;   // [513]: duplicates among B[0 .. j)
        const uint n0 = min(sel_count[r0], kQw4P6r2Sel);
        const uint n1 = nq > 1u ? min(sel_count[r0 + 1u], kQw4P6r2Sel) : 0u;
        device const int* sel0 = sel + ulong(r0) * p.sel_stride;
        device const int* sel1 = sel + ulong(r0 + (nq > 1u ? 1u : 0u)) * p.sel_stride;
        for (uint i = tid; i < kQw4P6r2Sel; i += 256u) {
            sA[i] = i < n0 ? uint(sel0[i]) : 0xFFFFFFFFu;
            sB[i] = i < n1 ? uint(sel1[i]) : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // B elements j = 2 tid, 2 tid + 1: rank in A and duplicate flag.
        uint xb[2], lba[2];
        bool dup[2];
        for (uint u = 0u; u < 2u; ++u) {
            const uint j = 2u * tid + u;
            xb[u]  = sB[j];
            lba[u] = qw4_p6r2_rank(sA, xb[u]);
            dup[u] = j < n1 && lba[u] < n0 && sA[lba[u]] == xb[u];
        }
        const uint nd   = uint(dup[0]) + uint(dup[1]);
        const uint excl = simd_prefix_exclusive_sum(nd);
        const uint tot  = simd_sum(nd);
        if (lane == 0u) {
            sg_tot[sg] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base = 0u, ndup = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            base += s < sg ? sg_tot[s] : 0u;
            ndup += sg_tot[s];
        }
        const uint dp0 = base + excl;
        const uint dp1 = dp0 + uint(dup[0]);
        dP[2u * tid]      = dp0;
        dP[2u * tid + 1u] = dp1;
        if (tid == 255u) {
            dP[kQw4P6r2Sel] = ndup;
        }
        for (uint u = 0u; u < 2u; ++u) {
            const uint j = 2u * tid + u;
            if (j < n1 && !dup[u]) {
                const uint pos = j - (u == 0u ? dp0 : dp1) + lba[u];
                u_g[pos] = ushort(xb[u]);
                atomic_fetch_or_explicit(&u_m[pos >> 4], 2u << ((pos & 15u) * 2u), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A elements i = 2 tid, 2 tid + 1: slot = i + #(B < a) - #(duplicates among those B).
        for (uint u = 0u; u < 2u; ++u) {
            const uint i = 2u * tid + u;
            if (i < n0) {
                const uint a   = sA[i];
                const uint lbb = qw4_p6r2_rank(sB, a);
                const bool d   = lbb < n1 && sB[lbb] == a;
                const uint pos = i + lbb - dP[lbb];
                u_g[pos] = ushort(a);
                atomic_fetch_or_explicit(&u_m[pos >> 4], (d ? 3u : 1u) << ((pos & 15u) * 2u), memory_order_relaxed);
            }
        }
        n_union = n0 + n1 - ndup;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // NAX geometry: identical to bq2g8 on simdgroups 0..3.
    const bool nax = sg < 4u;
    const uint qk_cb = sg & 1u;
    const uint qk_dh = (sg >> 1) & 1u;
    const uint pv_do = sg * 32u;                // P V: simdgroup sg -> dims [32 sg, 32 sg + 32)
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using ten_qt = tensor<threadgroup bfloat, extents<int, 256, 16>, tensor_inline>;
    using ten_kt = tensor<threadgroup bfloat, extents<int, 256, 32>, tensor_inline>;
    using ten_p  = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using ten_vt = tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline>;
    ten_qt tQ(&q_tg[0][0], extents<int, 256, 16>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_kt tK(&kv_tg[0][0], extents<int, 256, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    ten_p  tP(&p_tg[0][0], extents<int, 32, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
    ten_vt tV(&kv_tg[0][pv_do], extents<int, 32, 32>(), array<int, 2>{1, int(kQw4AttnD)});
    auto o_ct = pv_op.template get_destination_cooperative_tensor<ten_p, ten_vt, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
        }
    }

    // Step schedule: n_a Phase A steps (8 union groups each), then the Phase B tail [tail0_min, t_last].
    const uint n_a       = (n_union + 7u) / 8u;
    const uint tail0_min = ((p.pos0 + r0 + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
    const uint t_last    = p.pos0 + r0 + nq - 1u;
    const uint n_b       = tail0_min <= t_last ? (t_last - tail0_min) / kQw4AttnBK + 1u : 0u;
    const uint n_steps   = n_a + n_b;

    // Gather role: key kk (0..31), dims [d0, d0 + 32) of K and V.
    const uint kk = tid >> 3;
    const uint d0 = (tid & 7u) * 32u;
    // Address of this thread's K / V slice for step s (page table resolved here, one step ahead of its use).
    auto addr_of = [&](const uint s, thread bool& v) -> ulong {
        uint pos;
        if (s < n_a) {
            const uint e = s * 8u + (kk >> 2);
            v   = e < n_union;
            pos = v ? uint(u_g[e]) * QW4_QSA_RATIO + (kk & 3u) : 0u;
        } else {
            pos = tail0_min + (s - n_a) * kQw4AttnBK + kk;
            v   = s < n_steps && pos <= t_last;
        }
        return v ? (qw4_nax_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh) + d0) : 0ul;
    };
    uint4 kr[4];
    uint4 vr[4];
    bool  v_nx = false;
    ulong a_nx = 0ul;
    if (n_steps > 0u) {
        bool v0;
        const ulong a0 = addr_of(0u, v0);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            kr[u] = v0 ? *reinterpret_cast<device const uint4*>(k_pool + a0 + u * 8u) : uint4(0u);
            vr[u] = v0 ? *reinterpret_cast<device const uint4*>(v_pool + a0 + u * 8u) : uint4(0u);
        }
        a_nx = addr_of(1u, v_nx);
    }

    for (uint s = 0u; s < n_steps; ++s) {
        const bool phase_b = s >= n_a;
        const bool more    = s + 1u < n_steps;
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) = kr[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (more) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 4u; ++u) {
                kr[u] = v_nx ? *reinterpret_cast<device const uint4*>(k_pool + a_nx + u * 8u) : uint4(0u);
            }
        }

        if (nax) {
            auto sQ = tQ.template slice<128, 16>(int(qk_dh * 128u), 0);
            auto sK = tK.template slice<128, 16>(int(qk_dh * 128u), int(qk_cb * 16u));
            tensor<threadgroup float, extents<int, 16, 16>, tensor_inline> tS(
                &s_part[qk_dh][0][qk_cb * 16u], extents<int, 16, 16>(), array<int, 2>{1, int(kQw4AttnBK)});
            auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
            qk_op.run(sQ, sK, s_ct);
            s_ct.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // V(s) -> kv_tg (K(s) consumed), V(s + 1) issue, page table of step s + 2, softmax (threads 0..127).
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            *reinterpret_cast<threadgroup uint4*>(&kv_tg[kk][d0 + u * 8u]) = vr[u];
        }
        if (more) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 4u; ++u) {
                vr[u] = v_nx ? *reinterpret_cast<device const uint4*>(v_pool + a_nx + u * 8u) : uint4(0u);
            }
            a_nx = addr_of(s + 2u, v_nx);
        }
        if (nax) {
            const uint lr    = tid >> 3;
            const uint sub   = tid & 7u;
            const uint q_idx = lr / G;
            const uint tq      = p.pos0 + r0 + q_idx;
            const uint tail0_q = ((tq + 1u) / QW4_QSA_RATIO) * QW4_QSA_RATIO;
            const uint kp0     = tail0_min + (s - n_a) * kQw4AttnBK;
            float sv[4];
            float tmax = kQw4NaxNegBig;
            for (uint j = 0u; j < 4u; ++j) {
                const uint kk_j = sub * 4u + j;
                bool vis;
                if (phase_b) {
                    const uint pos_j = kp0 + kk_j;
                    vis = (lr < nrow) && (pos_j >= tail0_q) && (pos_j <= tq);
                } else {
                    const uint e = s * 8u + (kk_j >> 2);
                    const uint m = e < n_union
                                       ? (atomic_load_explicit(&u_m[e >> 4], memory_order_relaxed) >> ((e & 15u) * 2u))
                                       : 0u;
                    vis = (lr < nrow) && (e < n_union) && (((m >> q_idx) & 1u) != 0u);
                }
                const float sc = (s_part[0][lr][kk_j] + s_part[1][lr][kk_j]) * c;
                sv[j] = vis ? sc : kQw4NaxNegBig;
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
        const uint d   = pv_do + uint(cc[0]);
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

// shaders/qwen4/qw4_qsa_prefill_nax.metal — Qwen4 M5 QSA indexer scoring on the M5 NAX (prefill), compiled
// -ffast-math by file name.
//
// Contract §6 (same math as the IEEE-strict M2 qw4_qsa_score, different but fixed FP32 dot order):
//   score[r, g] = (sum_{h = 0 .. n_heads-1} max(0, q[r, h] . pool[g])) / sqrt(128)   for g <  cg(pos0 + r)
//               = -inf                                                               for g >= cg(pos0 + r)
//   cg(t) = (t + 1) / 4, columns written: g < n_groups = cg(pos0 + rows - 1).
// Per head, one `matmul2d<bfloat, bfloat, float>` [BM x 64] x K = 128 tile (BF16 products are exact in FP32,
// NAX FP32 accumulation); the ReLU-sum runs over the heads in ascending order in the FP32 cooperative tensor and
// the final division is `precise::divide` exactly as M2. Tiles that lie completely in the causal-masked region
// (g0 >= cg of the tile's last row) skip the NAX work and only store -inf.
//
// Fast-math rules (qw4_nax_common.h): -inf is stored through its bit pattern, never produced by arithmetic or
// compared against.

#include "qw4_nax_common.h"

using namespace mpp::tensor_ops;

constant constexpr uint  kQw4QsaNaxBN       = QW4_NAX_QSA_BN;
constant constexpr float kQw4NaxSqrtQsaDim  = 11.313708498984761f; // sqrt(128), == kQw4SqrtQsaDim (M2)
constant constexpr uint  kQw4NaxNegInfBits  = 0xFF800000u;

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_score_nax{,_bm32}. Buffers: 0 q BF16 [rows, q_row_stride] (heads at q_head_stride)
//   1 pool BF16 [n_groups, 128] | 2 scores F32 [rows, score_stride] | 3 params (Qw4QsaScoreParams).
// Grid (ceil(n_groups / 64), ceil(rows / BM)) x (BM / 16 * 32). Requires q 16-byte aligned with q_row_stride and
// q_head_stride multiples of 8 elements (the dispatcher falls back to M2 qw4_qsa_score otherwise).
// ---------------------------------------------------------------------------------------------------------
template <uint BM>
static inline void qw4_qsa_score_nax_impl(device bfloat* q, device bfloat* pool, device float* scores,
                                          constant Qw4QsaScoreParams& p, uint2 tg, uint tid) {
    constexpr uint BN  = kQw4QsaNaxBN;
    constexpr uint NSG = BM / 16u;
    const uint g0   = tg.x * BN;
    const uint row0 = tg.y * BM;
    if (g0 >= p.n_groups || row0 >= p.rows) {
        return;
    }
    const uint nrows = min(BM, p.rows - row0);
    const uint ncols = min(BN, p.n_groups - g0);
    device uint* scores_u = reinterpret_cast<device uint*>(scores);

    // Fully causal-masked tile: cg is non-decreasing in r, so the last row bounds the whole tile.
    const uint cg_last = (p.pos0 + row0 + nrows) / QW4_QSA_RATIO;
    if (g0 >= cg_last) {
        for (uint i = tid; i < nrows * ncols; i += NSG * 32u) {
            const uint m = i / ncols;
            const uint n = i - m * ncols;
            scores_u[ulong(row0 + m) * p.score_stride + g0 + n] = kQw4NaxNegInfBits;
        }
        return;
    }

    device bfloat* qt = q + ulong(row0) * p.q_row_stride;
    device bfloat* pt = pool + ulong(g0) * QW4_QSA_DIM;

    auto store = [&](thread auto& acc) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) {
                continue;
            }
            const auto cc = acc.get_multidimensional_index(i);
            const uint n = uint(cc[0]);
            const uint m = uint(cc[1]);
            if (m >= nrows || n >= ncols) {
                continue;
            }
            const uint r  = row0 + m;
            const uint g  = g0 + n;
            const uint cg = (p.pos0 + r + 1u) / QW4_QSA_RATIO;
            scores_u[ulong(r) * p.score_stride + g] =
                (g < cg) ? as_type<uint>(precise::divide(acc[i], kQw4NaxSqrtQsaDim)) : kQw4NaxNegInfBits;
        }
    };

    if (nrows == BM && ncols == BN) {
        // Interior: static [BM x 128] x [64 x 128] tiles, no bounds handling in the NAX op.
        constexpr auto sdesc = matmul2d_descriptor(int(BM), int(BN), int(QW4_QSA_DIM), false, true, false,
                                                   matmul2d_descriptor::mode::multiply);
        matmul2d<sdesc, execution_simdgroups<NSG>> sop;
        using sq = tensor<device bfloat, extents<int, int(QW4_QSA_DIM), int(BM)>, tensor_inline>;
        using sk = tensor<device bfloat, extents<int, int(QW4_QSA_DIM), int(BN)>, tensor_inline>;
        sk tK(pt, extents<int, int(QW4_QSA_DIM), int(BN)>(), array<int, 2>{1, int(QW4_QSA_DIM)});
        auto part = sop.template get_destination_cooperative_tensor<sq, sk, float>();
        auto acc  = sop.template get_destination_cooperative_tensor<sq, sk, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            acc[i] = 0.0f;
        }
        for (uint h = 0u; h < p.n_heads; ++h) {
            sq tQ(qt + ulong(h) * p.q_head_stride, extents<int, int(QW4_QSA_DIM), int(BM)>(),
                  array<int, 2>{1, int(p.q_row_stride)});
            sop.run(tQ, tK, part);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                acc[i] += max(part[i], 0.0f);
            }
        }
        store(acc);
        return;
    }

    // Ragged edge (rows % BM or n_groups % 64): dynamic extents, the NAX op bounds-checks both operands.
    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    using tq = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tk = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    tk tK(pt, dextents<int, 2>(int(QW4_QSA_DIM), int(ncols)), array<int, 2>{1, int(QW4_QSA_DIM)});
    auto part = op.template get_destination_cooperative_tensor<tq, tk, float>();
    auto acc  = op.template get_destination_cooperative_tensor<tq, tk, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint h = 0u; h < p.n_heads; ++h) {
        tq tQ(qt + ulong(h) * p.q_head_stride, dextents<int, 2>(int(QW4_QSA_DIM), int(nrows)),
              array<int, 2>{1, int(p.q_row_stride)});
        op.run(tQ, tK, part);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                acc[i] += max(part[i], 0.0f);
            }
        }
    }
    store(acc);
}

kernel void qw4_qsa_score_nax(
    device bfloat*              q      [[buffer(0)]],
    device bfloat*              pool   [[buffer(1)]],
    device float*               scores [[buffer(2)]],
    constant Qw4QsaScoreParams& p      [[buffer(3)]],
    uint2                       tg     [[threadgroup_position_in_grid]],
    uint                        tid    [[thread_index_in_threadgroup]])
{
    qw4_qsa_score_nax_impl<64u>(q, pool, scores, p, tg, tid);
}

kernel void qw4_qsa_score_nax_bm32(
    device bfloat*              q      [[buffer(0)]],
    device bfloat*              pool   [[buffer(1)]],
    device float*               scores [[buffer(2)]],
    constant Qw4QsaScoreParams& p      [[buffer(3)]],
    uint2                       tg     [[threadgroup_position_in_grid]],
    uint                        tid    [[thread_index_in_threadgroup]])
{
    qw4_qsa_score_nax_impl<32u>(q, pool, scores, p, tg, tid);
}

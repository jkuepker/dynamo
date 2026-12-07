// shaders/qwen4/qw4_dq_moe_prefill_nax.metal — FAST (-ffast-math: "nax"/"prefill" in the file name), -std=metal4.0.
// DynamoQ grouped routed-expert MoE prefill on the native Metal 4 NAX operands (spec §3.2, §3.4):
//
//   x~ = H_128(σ_gu ⊙ x)  BF16 [T, D], the shared moe_in rotation (also feeds the shared expert's NAX GEMMs)
//   assignments a = t * top_k + j sorted by (expert, a) on the GPU (scan + bucket; tiles never straddle experts,
//   one tile list per bit-width bucket: 0 = INT8 (int8_t), 1 = INT4 (int4b_format); INT2 layers never reach here —
//   the host routes them through the STRICT qw4_dq_moe path)
//   qw4_dq_moe_nax_gather       : xs[s] = x~[t(s)]                                         (BF16 [n_assign, D])
//   qw4_dq_moe_nax_gate_up_{b}  : g, u = Σ_{g asc} s[n, g] · (xs · q[n, :])_g  (bfloat x int -> float, tilek = 128)
//                                 h = rA(rA(silu(rA(g))) * rA(u)), then IN REGISTERS h~ = H_128(σ_dn ⊙ h) of the 128-wide
//                                 block (dyn_wht.h, unnormalized) -> hs[s] = rA(h~)            (BF16 [n_assign, I])
//   qw4_dq_moe_nax_down_{b}     : y_sorted[s] = rA(rA(W''_d hs[s]) * w[a(s)])                 (BF16 [n_assign, D])
//   then Qwen4NaxKernels::moe_combine_inv (ascending expert id + shared expert + HcWrite) on the host side.
// Every bfloat x int product is exact in FP32; only the per-chunk K-reduction order is implementation-defined =>
// FAST tier (prompt passes >= 16 rows only, tolerance-checked vs the FP64 oracle and the STRICT path). A row's result
// never depends on which other rows share its tile (no cross-row reduction), so chunked resume on the 64-grid is
// bitwise equal to a cold pass.
// Tiles: uint4 {expert, row0 (sorted position), nrows <= 64, 0}; grids (n_tiles, N / 128) x 128 threads (indirect).
// Params: Qw4DqMoeNaxParams (qw4_dq_moe.h).

#define DYN_DQ_NAX_CORE 1
#include "dyn_dq.h"
#include "qw4_dq_moe.h"

// ---------------------------------------------------------------------------------------------------------
// Scan: histogram + offsets + per-bucket tile lists + indirect grids. Grid 1 x 1024 (E <= 1024).
// Buffers: 0 ids I32 [n_assign] | 1 refs | 2 offsets U32 [E + 1] | 3 counts U32 [E] | 4 tiles_gu uint4 [2, max_tiles]
//          | 5 tiles_dn uint4 [2, max_tiles] | 6 ind_gu U32 [2, 3] | 7 ind_dn U32 [2, 3] | 8 inv U32 [n_assign]
//          | 9 params
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_dq_moe_nax_scan(device const int*            ids      [[buffer(0)]],
                                device const Qw4DqExpertRef* refs     [[buffer(1)]],
                                device uint*                 offsets  [[buffer(2)]],
                                device uint*                 counts   [[buffer(3)]],
                                device uint4*                tiles_gu [[buffer(4)]],
                                device uint4*                tiles_dn [[buffer(5)]],
                                device uint*                 ind_gu   [[buffer(6)]],
                                device uint*                 ind_dn   [[buffer(7)]],
                                device uint*                 inv      [[buffer(8)]],
                                constant Qw4DqMoeNaxParams&  p        [[buffer(9)]],
                                uint                         tid      [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[1024];
    const uint E = min(p.n_experts, 1024u);
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    for (uint a = tid; a < p.n_assign; a += 1024u) {
        inv[a] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = tid; a < p.n_assign; a += 1024u) {
        const int e = ids[a];
        if (e >= 0 && uint(e) < E) {
            atomic_fetch_add_explicit(&hist[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) {
        return;
    }
    uint off = 0u;
    for (uint e = 0u; e < E; ++e) {
        const uint ce = atomic_load_explicit(&hist[e], memory_order_relaxed);
        offsets[e] = off;
        counts[e] = ce;
        off += ce;
    }
    offsets[E] = off;
    for (uint b = 0u; b < 2u; ++b) {
        const uint bits = b == 0u ? 8u : 4u;
        uint kgu = 0u;
        uint kdn = 0u;
        for (uint e = 0u; e < E; ++e) {
            const uint ce = counts[e];
            if (ce == 0u) {
                continue;
            }
            const uint base = offsets[e];
            for (uint m0 = 0u; m0 < ce; m0 += QW4_DQ_NAX_BM) {
                const uint4 t = uint4(e, base + m0, min(QW4_DQ_NAX_BM, ce - m0), 0u);
                if (refs[e].bits_gu == bits && kgu < p.max_tiles) {
                    tiles_gu[b * p.max_tiles + kgu++] = t;
                }
                if (refs[e].bits_dn == bits && kdn < p.max_tiles) {
                    tiles_dn[b * p.max_tiles + kdn++] = t;
                }
            }
        }
        ind_gu[b * 3u + 0u] = kgu;
        ind_gu[b * 3u + 1u] = p.d_ff / QW4_DQ_NAX_BN;
        ind_gu[b * 3u + 2u] = 1u;
        ind_dn[b * 3u + 0u] = kdn;
        ind_dn[b * 3u + 1u] = p.d_model / QW4_DQ_NAX_BN;
        ind_dn[b * 3u + 2u] = 1u;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Bucket: stable (expert, a) order. Grid n_experts x 256.
// Buffers: 0 ids | 1 offsets | 2 counts | 3 sorted U32 [n_assign] | 4 inv U32 [n_assign] | 5 params
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_dq_moe_nax_bucket(device const int*           ids     [[buffer(0)]],
                                  device const uint*          offsets [[buffer(1)]],
                                  device const uint*          counts  [[buffer(2)]],
                                  device uint*                sorted  [[buffer(3)]],
                                  device uint*                inv     [[buffer(4)]],
                                  constant Qw4DqMoeNaxParams& p       [[buffer(5)]],
                                  uint                        e       [[threadgroup_position_in_grid]],
                                  uint                        tid     [[thread_index_in_threadgroup]],
                                  uint                        sg      [[simdgroup_index_in_threadgroup]],
                                  uint                        lane    [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_tot[8];
    const uint ce = counts[e];
    if (ce == 0u) {
        return;  // threadgroup-uniform
    }
    const uint base = offsets[e];
    uint run = 0u;
    for (uint a0 = 0u; a0 < p.n_assign && run < ce; a0 += 256u) {
        const uint a = a0 + tid;
        const uint m = (a < p.n_assign && ids[a] == int(e)) ? 1u : 0u;
        const uint ex = simd_prefix_exclusive_sum(m);
        if (lane == 31u) {
            sg_tot[sg] = ex + m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = 0u;
        uint total = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            before += (i < sg) ? sg_tot[i] : 0u;
            total += sg_tot[i];
        }
        if (m != 0u) {
            const uint pos = base + run + before + ex;
            sorted[pos] = a;
            inv[a] = pos;
        }
        run += total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Gather: xs[s] = x~[sorted[s] / top_k] (BF16 rows, 16-byte copies). Grid n_assign x 128.
// Buffers: 0 x~ BF16 [T, x_stride] | 1 sorted | 2 offsets (E + 1: valid count at [E]) | 3 xs BF16 [n_assign, D]
//          | 4 params
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_dq_moe_nax_gather(device const ushort*        xt      [[buffer(0)]],
                                  device const uint*          sorted  [[buffer(1)]],
                                  device const uint*          offsets [[buffer(2)]],
                                  device ushort*              xs      [[buffer(3)]],
                                  constant Qw4DqMoeNaxParams& p       [[buffer(4)]],
                                  uint                        s       [[threadgroup_position_in_grid]],
                                  uint                        tid     [[thread_index_in_threadgroup]]) {
    if (s >= p.n_assign) {
        return;
    }
    device uint4* dst = reinterpret_cast<device uint4*>(xs + ulong(s) * ulong(p.d_model));
    const uint nv = p.d_model / 8u;
    if (s >= offsets[min(p.n_experts, 1024u)]) {
        for (uint k = tid; k < nv; k += 128u) {
            dst[k] = uint4(0u);  // unrouted tail rows (never stored back): defined zeros
        }
        return;
    }
    const uint t = sorted[s] / p.top_k;
    device const uint4* src = reinterpret_cast<device const uint4*>(xt + ulong(t) * ulong(p.x_stride));
    for (uint k = tid; k < nv; k += 128u) {
        dst[k] = src[k];
    }
}

// ---------------------------------------------------------------------------------------------------------
// Grouped GEMM tiles
// ---------------------------------------------------------------------------------------------------------
// Stage rows [16 * pass, 16 * pass + 16) of a 64 x 128 accumulator into threadgroup memory [16, 128] FP32.
template <typename CT>
static inline void qw4_dq_nax_stage16(threadgroup float* st, thread CT& acc, uint pass) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml >= 16u * pass && ml < 16u * pass + 16u) {
                st[(ml - 16u * pass) * QW4_DQ_NAX_BN + nl] = acc[i];
            }
        }
    }
}

// gate_up tile: one expert, rows [row0, row0 + mrows) of xs, output block n0 (gate rows n0.., up rows n0..).
// FULL: row0 + 64 <= n_assign (static slices; rows >= mrows belong to the next expert and are discarded).
template <typename TB, bool FULL>
static inline void qw4_dq_nax_gu_tile(device const Qw4DqExpertRef& ref, device const bfloat* xs, device ushort* hs,
                                      device const uint* sign_bits, constant Qw4DqMoeNaxParams& p, uint row0,
                                      uint mrows, uint n0, uint sg, uint lane, threadgroup float* st_g,
                                      threadgroup float* st_u) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_BM);
    constexpr int BN = int(QW4_DQ_NAX_BN);
    const uint K = p.d_model;
    const uint I = p.d_ff;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(const_cast<device bfloat*>(xs), dextents<int, 2>(int(K), int(p.n_assign)), array<int, 2>{1, int(K)});
    TBT tG(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
           dextents<int, 2>(int(K), int(I)), array<int, 2>{1, int(K)});
    TBT tU(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.up_q)),
           dextents<int, 2>(int(K), int(I)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(row0));
    auto sB0 = dq_nax_slice<GK, BN, true>(tG, 0, int(n0));
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }
    }
    for (uint g = 0u; g < KG; ++g) {  // groups ascending
        auto sA = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
        auto sG = dq_nax_slice<GK, BN, true>(tG, int(g * 128u), int(n0));
        op.run(sA, sG, part);
        dq_nax_scale_acc<true>(part, acc_g, ref.gate_s, n0, I, KG, g, bf);
        auto sU = dq_nax_slice<GK, BN, true>(tU, int(g * 128u), int(n0));
        op.run(sA, sU, part);
        dq_nax_scale_acc<true>(part, acc_u, ref.up_s, n0, I, KG, g, bf);
    }
    // Epilogue: 16 rows per pass staged to threadgroup memory; simdgroup sg finishes rows 4 sg .. 4 sg + 3 of the pass
    // (SwiGLU, σ_dn, register WHT-128 over the 128-wide block: lane owns elements 4 lane .. 4 lane + 3).
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, n0 + 4u * lane);
    const uint npass = (mrows + 15u) / 16u;
    for (uint pass = 0u; pass < npass; ++pass) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw4_dq_nax_stage16(st_g, acc_g, pass);
        qw4_dq_nax_stage16(st_u, acc_u, pass);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < 4u; ++q) {
            const uint rr = 4u * sg + q;
            const uint ml = 16u * pass + rr;
            if (ml < mrows) {  // simdgroup-uniform
                float v[4];
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 4u; ++i) {
                    const float gv = dq_rA(st_g[rr * QW4_DQ_NAX_BN + 4u * lane + i]);
                    const float uv = dq_rA(st_u[rr * QW4_DQ_NAX_BN + 4u * lane + i]);
                    v[i] = dq_sign_apply(dq_rA(dq_rA(qw4_silu(gv)) * uv), (sb >> i) & 1u);
                }
                dyn_wht_sg<128u, false>(v, lane);
                *reinterpret_cast<device ushort4*>(hs + ulong(row0 + ml) * ulong(I) + n0 + 4u * lane) =
                    ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
            }
        }
    }
}

// down tile: y_sorted[s, n0 + nl] = rA(rA(acc) * w[sorted[s]]).
template <typename TB, bool FULL>
static inline void qw4_dq_nax_dn_tile(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                      device const uint* sorted, device const ushort* wts, device ushort* ys,
                                      constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_BM);
    constexpr int BN = int(QW4_DQ_NAX_BN);
    const uint K = p.d_ff;
    const uint D = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(const_cast<device bfloat*>(hs), dextents<int, 2>(int(K), int(p.n_assign)), array<int, 2>{1, int(K)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.down_q)),
           dextents<int, 2>(int(K), int(D)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(row0));
    auto sB0 = dq_nax_slice<GK, BN, true>(tB, 0, int(n0));
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint g = 0u; g < KG; ++g) {
        auto sA = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
        auto sB = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
        op.run(sA, sB, part);
        dq_nax_scale_acc<true>(part, acc, ref.down_s, n0, D, KG, g, bf);
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                const uint s = row0 + ml;
                const float wt = dq_bf16_to_f32(wts[sorted[s]]);
                ys[ulong(s) * ulong(D) + n0 + nl] = dq_f2bf(dq_rA(acc[i]) * wt);
            }
        }
    }
}

#define QW4_DQ_MOE_NAX_KERNELS(SUF, TB, BITS)                                                                       \
    kernel void qw4_dq_moe_nax_gate_up_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                       \
                                             device const bfloat* xs [[buffer(1)]],                                 \
                                             device const uint4* tiles [[buffer(2)]],                               \
                                             device ushort* hs [[buffer(3)]],                                       \
                                             device const uint* sign_bits [[buffer(4)]],                            \
                                             constant Qw4DqMoeNaxParams& p [[buffer(5)]],                           \
                                             uint2 tg [[threadgroup_position_in_grid]],                             \
                                             uint sg [[simdgroup_index_in_threadgroup]],                            \
                                             uint lane [[thread_index_in_simdgroup]]) {                             \
        threadgroup float st_g[16u * QW4_DQ_NAX_BN];                                                                \
        threadgroup float st_u[16u * QW4_DQ_NAX_BN];                                                                \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (t.z == 0u || ref.bits_gu != BITS || ref.group_gu != 128u) {                                             \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        const uint n0 = tg.y * QW4_DQ_NAX_BN;                                                                       \
        if (t.y + QW4_DQ_NAX_BM <= p.n_assign) {                                                                    \
            qw4_dq_nax_gu_tile<TB, true>(ref, xs, hs, sign_bits, p, t.y, t.z, n0, sg, lane, st_g, st_u);           \
        } else {                                                                                                    \
            qw4_dq_nax_gu_tile<TB, false>(ref, xs, hs, sign_bits, p, t.y, t.z, n0, sg, lane, st_g, st_u);          \
        }                                                                                                           \
    }                                                                                                               \
    kernel void qw4_dq_moe_nax_down_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                          \
                                          device const bfloat* hs [[buffer(1)]],                                    \
                                          device const uint4* tiles [[buffer(2)]],                                  \
                                          device const uint* sorted [[buffer(3)]],                                  \
                                          device const ushort* wts [[buffer(4)]],                                   \
                                          device ushort* ys [[buffer(5)]],                                          \
                                          constant Qw4DqMoeNaxParams& p [[buffer(6)]],                              \
                                          uint2 tg [[threadgroup_position_in_grid]]) {                              \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (t.z == 0u || ref.bits_dn != BITS || ref.group_dn != 128u) {                                             \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        const uint n0 = tg.y * QW4_DQ_NAX_BN;                                                                       \
        if (t.y + QW4_DQ_NAX_BM <= p.n_assign) {                                                                    \
            qw4_dq_nax_dn_tile<TB, true>(ref, hs, sorted, wts, ys, p, t.y, t.z, n0);                                \
        } else {                                                                                                    \
            qw4_dq_nax_dn_tile<TB, false>(ref, hs, sorted, wts, ys, p, t.y, t.z, n0);                               \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_KERNELS(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_KERNELS(i4, int4b_format, 4u)

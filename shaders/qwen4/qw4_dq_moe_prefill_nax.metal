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
//   qw4_dq_moe_nax_gate_up_gather_{b} (P6H): gather + gate_up fused, xs never materialized (see its header below)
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
        ind_gu[b * 3u + 1u] = p.d_ff / QW4_DQ_NAX_GU_BN;
        ind_gu[b * 3u + 2u] = 1u;
        ind_dn[b * 3u + 0u] = kdn;
        ind_dn[b * 3u + 1u] = p.d_model / QW4_DQ_NAX_DN_BN;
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
// gate_up tile (BM=32 x BN=128): two passes over K sharing ONE 8 KiB st_h[BM * BN] buffer + 1 KiB tg_s0/1
// (9 KiB TG total). Pass 1 writes rA(g) into st_h; Pass 2 computes SwiGLU rA(silu(rA(g)) * rA(u)) in-place
// into st_h; then 4 simdgroups each transform 8 rows with σ_dn + unnormalized WHT-128 in registers -> hs.
template <typename TB, bool FULL, bool PASS_UP>
static inline void qw4_dq_nax_gu_pass(device const Qw4DqExpertRef& ref, device const bfloat* xs,
                                      threadgroup ushort* st_h, constant Qw4DqMoeNaxParams& p, uint row0,
                                      uint mrows, uint n0, uint tid, threadgroup float* tg_s0,
                                      threadgroup float* tg_s1, threadgroup float* tg_s_all) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_BM);
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    const uint K = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    device const uchar* w_q = PASS_UP ? ref.up_q : ref.gate_q;
    device const ushort* w_s = PASS_UP ? ref.up_s : ref.gate_s;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(const_cast<device bfloat*>(xs), dextents<int, 2>(int(K), int(p.n_assign)), array<int, 2>{1, int(K)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w_q)),
           dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(row0));
    auto sB0 = dq_nax_slice<GK, BN, true>(tB, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto p1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    if (KG <= 16u) {
        // Row-coalesced scale preload (adjacent threads read adjacent kg of one row); hardware fp16 decode.
        for (uint i = tid; i < KG * QW4_DQ_NAX_GU_BN; i += 128u) {
            const uint c = i / KG;
            const uint kg = i - c * KG;
            tg_s_all[kg * QW4_DQ_NAX_GU_BN + c] = dq_nax_scale(w_s[ulong(n0 + c) * ulong(KG) + kg], bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = 0u;
        for (; g + 1u < KG; g += 2u) {
            threadgroup const float* s0p = tg_s_all + g * QW4_DQ_NAX_GU_BN;
            threadgroup const float* s1p = tg_s_all + (g + 1u) * QW4_DQ_NAX_GU_BN;
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA0, tB0, p0);
            op.run(tA1, tB1, p1);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p1[i], s1p[cn], fma(p0[i], s0p[cn], acc[i]));
                }
            }
        }
        if (g < KG) {
            threadgroup const float* s0p = tg_s_all + g * QW4_DQ_NAX_GU_BN;
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(tA0, tB0, p0);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p0[i], s0p[cn], acc[i]);
                }
            }
        }
    } else {
        uint g = 0u;
        for (; g + 1u < KG; g += 2u) {
            if (g > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < QW4_DQ_NAX_GU_BN) {
                tg_s0[tid] = dq_nax_scale(w_s[ulong(n0 + tid) * ulong(KG) + g], bf);
                tg_s1[tid] = dq_nax_scale(w_s[ulong(n0 + tid) * ulong(KG) + (g + 1u)], bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA0, tB0, p0);
            op.run(tA1, tB1, p1);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p1[i], tg_s1[cn], fma(p0[i], tg_s0[cn], acc[i]));
                }
            }
        }
        if (g < KG) {
            if (g > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < QW4_DQ_NAX_GU_BN) {
                tg_s0[tid] = dq_nax_scale(w_s[ulong(n0 + tid) * ulong(KG) + g], bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(tA0, tB0, p0);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p0[i], tg_s0[cn], acc[i]);
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                const uint idx = ml * uint(BN) + nl;
                if (!PASS_UP) {
                    st_h[idx] = dq_f2bf(acc[i]);
                } else {
                    const float gv = dq_bf16_to_f32(st_h[idx]);
                    const float uv = dq_rA(acc[i]);
                    st_h[idx] = dq_f2bf(dq_rA(qw4_silu(gv)) * uv);
                }
            }
        }
    }
}

static inline void qw4_dq_nax_gu_wht_store(device ushort* hs, device const uint* sign_bits,
                                           constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                           threadgroup ushort* st_h);

template <typename TB, bool FULL>
static inline void qw4_dq_nax_gu_tile(device const Qw4DqExpertRef& ref, device const bfloat* xs, device ushort* hs,
                                      device const uint* sign_bits, constant Qw4DqMoeNaxParams& p, uint row0,
                                      uint mrows, uint n0, uint tid, threadgroup ushort* st_h,
                                      threadgroup float* tg_s0, threadgroup float* tg_s1,
                                      threadgroup float* tg_s_all) {
    qw4_dq_nax_gu_pass<TB, FULL, false>(ref, xs, st_h, p, row0, mrows, n0, tid, tg_s0, tg_s1, tg_s_all);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_nax_gu_pass<TB, FULL, true>(ref, xs, st_h, p, row0, mrows, n0, tid, tg_s0, tg_s1, tg_s_all);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_nax_gu_wht_store(hs, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// h~ = H_128(σ_dn ⊙ h) of the 128-wide block (rows of st_h [BM, 128] BF16), 4 simdgroups x 8 rows -> hs.
// Caller guarantees a threadgroup barrier between the last st_h write and this call.
static inline void qw4_dq_nax_gu_wht_store(device ushort* hs, device const uint* sign_bits,
                                           constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                           threadgroup ushort* st_h) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), n0 + 4u * lane);
    for (uint r0 = 0u; r0 < 8u; ++r0) {
        const uint r = sg * 8u + r0;
        if (r >= mrows) {
            break;
        }
        const threadgroup ushort4* sp =
            reinterpret_cast<const threadgroup ushort4*>(st_h + r * QW4_DQ_NAX_GU_BN) + lane;
        const ushort4 a = *sp;
        float v[4];
        v[0] = dq_sign_apply(dq_bf16_to_f32(a.x), (sb >> 0u) & 1u);
        v[1] = dq_sign_apply(dq_bf16_to_f32(a.y), (sb >> 1u) & 1u);
        v[2] = dq_sign_apply(dq_bf16_to_f32(a.z), (sb >> 2u) & 1u);
        v[3] = dq_sign_apply(dq_bf16_to_f32(a.w), (sb >> 3u) & 1u);
        dyn_wht128_sg<false>(v, lane);
        device ushort4* dp =
            reinterpret_cast<device ushort4*>(hs + ulong(row0 + r) * ulong(p.d_ff) + n0) + lane;
        *dp = ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Zero-copy gather + gate_up (P6H): the 32 x 128 A rows of x~ are gathered straight from xt (sorted -> token row) into
// threadgroup memory, so the [n_assign, D] `xs` buffer of qw4_dq_moe_nax_gather never exists (no DRAM round trip).
// Two passes over K (pass 0 = gate, pass 1 = up), each with g += 2: K-groups g and g + 1 (contiguous 512 B of an xt row)
// are staged per barrier and their two products issued back to back (p0, p1). Per element the arithmetic is the legacy
// chain acc = Σ_{g asc} fma(part_g, s[n, g], acc), pass 0 stores rA(g) in st_h, pass 1 computes
// h = rA(rA(silu(rA(g))) * rA(u)), then H_128(σ_dn ⊙ h) -> hs: bitwise identical to gather + gate_up.
// Threadgroup memory 25 KiB: st_h 8 KiB + st_x 16 KiB (two K-groups) + tg_s0 / tg_s1 1 KiB.
// REGISTER RULE (M5 Max NAX, measured): at most THREE 32-float cooperative tensors per thread (p0, p1, acc);
// four or more spill to the device stack (-35..-45%). Scales are read from threadgroup memory without a per-column
// cache (a data-dependent `cn != last` in the FMA loops costs 30-40%).
// ---------------------------------------------------------------------------------------------------------
template <typename TB>
static inline void qw4_dq_nax_gu_gather_tile(device const Qw4DqExpertRef& ref, device const ushort* xt,
                                             device const uint* sorted, device ushort* hs,
                                             device const uint* sign_bits, constant Qw4DqMoeNaxParams& p,
                                             uint row0, uint mrows, uint n0, uint tid, threadgroup ushort* st_h,
                                             threadgroup uint4* st_x16, threadgroup float* tg_s0,
                                             threadgroup float* tg_s1) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_BM);
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    const uint K = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    // Staging map: thread -> uint4 column c16 (8 bf16) of rows r0, r0 + 8, r0 + 16, r0 + 24. Token rows are resolved
    // once; rows >= mrows / >= n_assign / token out of range stay zero.
    const uint c16 = tid & 15u;
    const uint r0 = tid >> 4u;
    ulong rbase[4];
    bool rv[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint ml = r0 + 8u * j;
        bool valid = ml < mrows && (row0 + ml) < p.n_assign;
        uint tok = 0u;
        if (valid) {
            tok = sorted[row0 + ml] / p.top_k;
            valid = tok < p.tokens;
        }
        rv[j] = valid;
        rbase[j] = ulong(tok) * ulong(p.x_stride);
    }
    using TAT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup bfloat*>(st_x16), dextents<int, 2>(GK, 2 * BM), array<int, 2>{1, GK});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA_0 = dq_nax_slice<GK, BM, true>(tA, 0, 0);
    auto sA_1 = dq_nax_slice<GK, BM, true>(tA, 0, BM);
    TBT tB0(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    auto sB_0 = dq_nax_slice<GK, BN, true>(tB0, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), float>();
    auto p1 = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), float>();
    for (uint pass = 0u; pass < 2u; ++pass) {
        device const uchar* wq = pass == 0u ? ref.gate_q : ref.up_q;
        device const ushort* ws = pass == 0u ? ref.gate_s : ref.up_s;
        TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(wq)),
               dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = 0.0f;
            }
        }
        for (uint g = 0u; g < KG; g += 2u) {
            const bool two = g + 1u < KG;
            if (g > 0u || pass > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR on st_x / tg_s0 / tg_s1
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint4 v0 = uint4(0u), v1 = uint4(0u);
                if (rv[j]) {
                    device const ushort* src = xt + rbase[j] + ulong(g) * 128ul + 8ul * c16;
                    v0 = *reinterpret_cast<device const uint4*>(src);
                    if (two) {
                        v1 = *reinterpret_cast<device const uint4*>(src + 128);
                    }
                }
                const uint o = (r0 + 8u * j) * 16u + c16;
                st_x16[o] = v0;
                st_x16[512u + o] = v1;
            }
            if (tid < 128u) {
                tg_s0[tid] = dq_nax_scale(ws[ulong(n0 + tid) * ulong(KG) + g], bf);
                if (two) {
                    tg_s1[tid] = dq_nax_scale(ws[ulong(n0 + tid) * ulong(KG) + g + 1u], bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tb0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(sA_0, tb0, p0);
            if (two) {
                auto tb1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
                op.run(sA_1, tb1, p1);
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    if (acc.is_valid_element(i)) {
                        const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                        acc[i] = fma(p1[i], tg_s1[cn], fma(p0[i], tg_s0[cn], acc[i]));
                    }
                }
            } else {
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    if (acc.is_valid_element(i)) {
                        acc[i] = fma(p0[i], tg_s0[uint(acc.get_multidimensional_index(i)[0])], acc[i]);
                    }
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto c = acc.get_multidimensional_index(i);
                const uint nl = uint(c[0]);
                const uint ml = uint(c[1]);
                if (ml < mrows) {
                    if (pass == 0u) {
                        st_h[ml * uint(BN) + nl] = dq_f2bf(acc[i]);
                    } else {
                        const float gv = dq_bf16_to_f32(st_h[ml * uint(BN) + nl]);
                        const float uv = dq_rA(acc[i]);
                        st_h[ml * uint(BN) + nl] = dq_f2bf(dq_rA(qw4_silu(gv)) * uv);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_nax_gu_wht_store(hs, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// down tile (BM=64 x BN=64): y_sorted[s, n0 + nl] = rA(rA(acc) * w[sorted[s]]).
template <typename TB, bool FULL>
static inline void qw4_dq_nax_dn_tile(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                      device const uint* sorted, device const ushort* wts, device ushort* ys,
                                      constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                      threadgroup float* tg_s0, threadgroup float* tg_s1, threadgroup float* tg_wt,
                                      threadgroup float* tg_s_all) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_BM);
    constexpr int BN = int(QW4_DQ_NAX_DN_BN);
    const uint K = p.d_ff;
    const uint D = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    if (tid < mrows) {
        tg_wt[tid] = dq_bf16_to_f32(wts[sorted[row0 + tid]]);
    }
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(const_cast<device bfloat*>(hs), dextents<int, 2>(int(K), int(p.n_assign)), array<int, 2>{1, int(K)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.down_q)),
           dextents<int, 2>(int(K), int(D)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(row0));
    auto sB0 = dq_nax_slice<GK, BN, true>(tB, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto p1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    if (KG <= 16u) {
        // Row-coalesced scale preload (adjacent threads read adjacent kg of one row); one barrier covers tg_wt too.
        for (uint i = tid; i < KG * QW4_DQ_NAX_DN_BN; i += 128u) {
            const uint c = i / KG;
            const uint kg = i - c * KG;
            tg_s_all[kg * QW4_DQ_NAX_DN_BN + c] = dq_nax_scale(ref.down_s[ulong(n0 + c) * ulong(KG) + kg], bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = 0u;
        for (; g + 1u < KG; g += 2u) {
            threadgroup const float* s0p = tg_s_all + g * QW4_DQ_NAX_DN_BN;
            threadgroup const float* s1p = tg_s_all + (g + 1u) * QW4_DQ_NAX_DN_BN;
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA0, tB0, p0);
            op.run(tA1, tB1, p1);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p1[i], s1p[cn], fma(p0[i], s0p[cn], acc[i]));
                }
            }
        }
        if (g < KG) {
            threadgroup const float* s0p = tg_s_all + g * QW4_DQ_NAX_DN_BN;
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(tA0, tB0, p0);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p0[i], s0p[cn], acc[i]);
                }
            }
        }
    } else {
        uint g = 0u;
        for (; g + 1u < KG; g += 2u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < QW4_DQ_NAX_DN_BN) {
                tg_s0[tid] = dq_scale(ref.down_s[ulong(n0 + tid) * ulong(KG) + g], bf);
            } else {
                const uint c = tid - QW4_DQ_NAX_DN_BN;
                tg_s1[c] = dq_scale(ref.down_s[ulong(n0 + c) * ulong(KG) + (g + 1u)], bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA0, tB0, p0);
            op.run(tA1, tB1, p1);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p1[i], tg_s1[cn], fma(p0[i], tg_s0[cn], acc[i]));
                }
            }
        }
        if (g < KG) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < QW4_DQ_NAX_DN_BN) {
                tg_s0[tid] = dq_scale(ref.down_s[ulong(n0 + tid) * ulong(KG) + g], bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(tA0, tB0, p0);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p0[i], tg_s0[cn], acc[i]);
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                ys[ulong(row0 + ml) * ulong(D) + n0 + nl] = dq_f2bf(dq_rA(acc[i]) * tg_wt[ml]);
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
                                             uint tid [[thread_index_in_threadgroup]]) {                            \
        threadgroup ushort4 st_h4[QW4_DQ_NAX_BM * (QW4_DQ_NAX_GU_BN / 4u)];                                         \
        /* tg_s0 / tg_s1 (KG > 16 only) alias tg_s_all (KG <= 16 only): 8 + 8 KiB = 16 KiB => 2 TGs / core */      \
        threadgroup float tg_s_all[16u * QW4_DQ_NAX_GU_BN];                                                         \
        threadgroup float* tg_s0 = tg_s_all;                                                                        \
        threadgroup float* tg_s1 = tg_s_all + QW4_DQ_NAX_GU_BN;                                                     \
        threadgroup ushort* st_h = reinterpret_cast<threadgroup ushort*>(st_h4);                                    \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (t.z == 0u || ref.bits_gu != BITS || ref.group_gu != 128u) {                                             \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        const uint n0 = tg.y * QW4_DQ_NAX_GU_BN;                                                                    \
        if (t.y + QW4_DQ_NAX_BM <= p.n_assign) {                                                                    \
            qw4_dq_nax_gu_tile<TB, true>(ref, xs, hs, sign_bits, p, t.y, t.z, n0, tid, st_h, tg_s0, tg_s1,         \
                                         tg_s_all);                                                                 \
        } else {                                                                                                    \
            qw4_dq_nax_gu_tile<TB, false>(ref, xs, hs, sign_bits, p, t.y, t.z, n0, tid, st_h, tg_s0, tg_s1,        \
                                          tg_s_all);                                                                \
        }                                                                                                           \
    }                                                                                                               \
    kernel void qw4_dq_moe_nax_down_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                          \
                                          device const bfloat* hs [[buffer(1)]],                                    \
                                          device const uint4* tiles [[buffer(2)]],                                  \
                                          device const uint* sorted [[buffer(3)]],                                  \
                                          device const ushort* wts [[buffer(4)]],                                   \
                                          device ushort* ys [[buffer(5)]],                                          \
                                          constant Qw4DqMoeNaxParams& p [[buffer(6)]],                              \
                                          uint2 tg [[threadgroup_position_in_grid]],                                \
                                          uint tid [[thread_index_in_threadgroup]]) {                               \
        threadgroup float tg_wt[QW4_DQ_NAX_BM];                                                                     \
        threadgroup float tg_s_all[16u * QW4_DQ_NAX_DN_BN];                                                         \
        threadgroup float* tg_s0 = tg_s_all;                                                                        \
        threadgroup float* tg_s1 = tg_s_all + QW4_DQ_NAX_DN_BN;                                                     \
        /* x-major: consecutive threadgroups = consecutive M-tiles (same expert) => expert weights are reused */    \
        /* through the cache (an N-major remap measured 1.75x slower on down). */                                   \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (t.z == 0u || ref.bits_dn != BITS || ref.group_dn != 128u) {                                             \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        const uint n0 = tg.y * QW4_DQ_NAX_DN_BN;                                                                    \
        if (t.y + QW4_DQ_NAX_BM <= p.n_assign) {                                                                    \
            qw4_dq_nax_dn_tile<TB, true>(ref, hs, sorted, wts, ys, p, t.y, t.z, n0, tid, tg_s0, tg_s1, tg_wt,      \
                                         tg_s_all);                                                                 \
        } else {                                                                                                    \
            qw4_dq_nax_dn_tile<TB, false>(ref, hs, sorted, wts, ys, p, t.y, t.z, n0, tid, tg_s0, tg_s1, tg_wt,     \
                                          tg_s_all);                                                                \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_KERNELS(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_KERNELS(i4, int4b_format, 4u)

// Zero-copy gather + gate_up (P6H). Replaces qw4_dq_moe_nax_gather + qw4_dq_moe_nax_gate_up_{i8,i4} (which stay for
// rollback): same tiles / grid as gate_up, `xs` never materialized.
// Buffers: 0 refs | 1 xt BF16 x~ [tokens, p.x_stride] (16-B aligned rows: x_stride % 8 == 0, 16-B aligned base)
//          | 2 tiles uint4 {expert, row0, mrows <= 32, 0} | 3 sorted U32 [n_assign] (a = tok * top_k + slot)
//          | 4 hs BF16 [n_assign, d_ff] | 5 sign_bits | 6 Qw4DqMoeNaxParams
// Indirect grid: ind_gu[bucket] = (n_tiles, d_ff / 128, 1) x 128 threads. Requires d_model % 128 == 0, d_ff % 128 == 0.
// Unrouted rows (row0 + ml >= n_assign) are never read or written; invalid token rows stage zeros.
// Threadgroup memory 25 KiB (st_h 8 KiB + st_x 16 KiB + tg_s0 / tg_s1 1 KiB), 3 cooperative tensors (p0, p1, acc);
// bitwise identical to qw4_dq_moe_nax_gather + qw4_dq_moe_nax_gate_up_{i8,i4}.
// Grid x-major: consecutive threadgroups are consecutive M-tiles (same expert) => expert weights are reused through
// the cache (an N-major remap measured 1.75x slower on down).
#define QW4_DQ_MOE_NAX_GATHER_KERNEL(SUF, TB, BITS)                                                                 \
    kernel void qw4_dq_moe_nax_gate_up_gather_##SUF(                                                                \
                     device const Qw4DqExpertRef* refs [[buffer(0)]], device const ushort* xt [[buffer(1)]],         \
                     device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],            \
                     device ushort* hs [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],                  \
                     constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],       \
                     uint tid [[thread_index_in_threadgroup]]) {                                                    \
        threadgroup ushort4 st_h4[QW4_DQ_NAX_BM * (QW4_DQ_NAX_GU_BN / 4u)];                                         \
        threadgroup uint4 st_x16[2u * QW4_DQ_NAX_BM * (QW4_DQ_NAX_GU_BN / 8u)];                                     \
        threadgroup float tg_s01[2u * QW4_DQ_NAX_GU_BN];                                                            \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (t.z == 0u || t.y >= p.n_assign || ref.bits_gu != BITS || ref.group_gu != 128u) {                       \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_BM), p.n_assign - t.y);                                          \
        qw4_dq_nax_gu_gather_tile<TB>(ref, xt, sorted, hs, sign_bits, p, t.y, mrows, tg.y * QW4_DQ_NAX_GU_BN, tid,  \
                                      reinterpret_cast<threadgroup ushort*>(st_h4), st_x16, tg_s01,                 \
                                      tg_s01 + QW4_DQ_NAX_GU_BN);                                                   \
    }

QW4_DQ_MOE_NAX_GATHER_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_GATHER_KERNEL(i4, int4b_format, 4u)

// =========================================================================================================
// Phase J: BM=32 x BN=128 NAX grouped MoE down prefill (additive; BM=32/BN=64 kernels above untouched)
// Paired ABBA at E=256 K=8 D=2048 I=512 T=512..2048 proved BM=32 x BN=128 (1.25x-1.46x) beats BM=64x128
// (0.45x-0.87x) and BM=64x64 (0.50x-0.75x): 32 floats/CT avoids stack spill and matches <= 64 rows/expert.
// =========================================================================================================

// Scan (Phase J): identical 10-buffer ABI to qw4_dq_moe_nax_scan, writing BM=32 tiles for gate_up (BN=128)
// and BM=32 tiles for down (BN=128).
kernel void qw4_dq_moe_nax_scan_p6j(device const int*            ids      [[buffer(0)]],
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
            if (refs[e].bits_gu == bits) {
                for (uint m0 = 0u; m0 < ce && kgu < p.max_tiles; m0 += QW4_DQ_NAX_BM) {
                    tiles_gu[b * p.max_tiles + kgu++] = uint4(e, base + m0, min(QW4_DQ_NAX_BM, ce - m0), 0u);
                }
            }
            if (refs[e].bits_dn == bits) {
                for (uint m0 = 0u; m0 < ce && kdn < p.max_tiles; m0 += QW4_DQ_NAX_DN_BM) {
                    tiles_dn[b * p.max_tiles + kdn++] = uint4(e, base + m0, min(QW4_DQ_NAX_DN_BM, ce - m0), 0u);
                }
            }
        }
        ind_gu[b * 3u + 0u] = kgu;
        ind_gu[b * 3u + 1u] = p.d_ff / QW4_DQ_NAX_GU_BN;
        ind_gu[b * 3u + 2u] = 1u;
        ind_dn[b * 3u + 0u] = kdn;
        ind_dn[b * 3u + 1u] = p.d_model / QW4_DQ_NAX_DN_BN_128;
        ind_dn[b * 3u + 2u] = 1u;
    }
}

// Phase J down tile (BM=32 x BN=128, 4 simdgroups, 32 floats/CT):
// tg_wt[32] (128 B) + tg_s_all[8 * 128] (4096 B) = 4224 B (4.125 KiB) TG total.
template <typename TB, bool FULL>
static inline void qw4_dq_nax_dn_bm32_bn128_tile(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                                  device const uint* sorted, device const ushort* wts,
                                                  device ushort* ys, constant Qw4DqMoeNaxParams& p, uint row0,
                                                  uint mrows, uint n0, uint tid, threadgroup float* tg_s0,
                                                  threadgroup float* tg_s1, threadgroup float* tg_wt,
                                                  threadgroup float* tg_s_all) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_DN_BM);
    constexpr int BN = int(QW4_DQ_NAX_DN_BN_128);
    const uint K = p.d_ff;
    const uint D = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    if (tid < mrows) {
        tg_wt[tid] = dq_bf16_to_f32(wts[sorted[row0 + tid]]);
    }
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(const_cast<device bfloat*>(hs), dextents<int, 2>(int(K), int(p.n_assign)), array<int, 2>{1, int(K)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.down_q)),
           dextents<int, 2>(int(K), int(D)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(row0));
    auto sB0 = dq_nax_slice<GK, BN, true>(tB, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto p1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    if (KG <= 8u) {
        for (uint i = tid; i < KG * QW4_DQ_NAX_DN_BN_128; i += 128u) {
            const uint c = i / KG;
            const uint kg = i - c * KG;
            tg_s_all[kg * QW4_DQ_NAX_DN_BN_128 + c] = dq_nax_scale(ref.down_s[ulong(n0 + c) * ulong(KG) + kg], bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = 0u;
        for (; g + 1u < KG; g += 2u) {
            threadgroup const float* s0p = tg_s_all + g * QW4_DQ_NAX_DN_BN_128;
            threadgroup const float* s1p = tg_s_all + (g + 1u) * QW4_DQ_NAX_DN_BN_128;
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA0, tB0, p0);
            op.run(tA1, tB1, p1);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p1[i], s1p[cn], fma(p0[i], s0p[cn], acc[i]));
                }
            }
        }
        if (g < KG) {
            threadgroup const float* s0p = tg_s_all + g * QW4_DQ_NAX_DN_BN_128;
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(tA0, tB0, p0);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p0[i], s0p[cn], acc[i]);
                }
            }
        }
    } else {
        uint g = 0u;
        for (; g + 1u < KG; g += 2u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < QW4_DQ_NAX_DN_BN_128) {
                tg_s0[tid] = dq_nax_scale(ref.down_s[ulong(n0 + tid) * ulong(KG) + g], bf);
                tg_s1[tid] = dq_nax_scale(ref.down_s[ulong(n0 + tid) * ulong(KG) + (g + 1u)], bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA0, tB0, p0);
            op.run(tA1, tB1, p1);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p1[i], tg_s1[cn], fma(p0[i], tg_s0[cn], acc[i]));
                }
            }
        }
        if (g < KG) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < QW4_DQ_NAX_DN_BN_128) {
                tg_s0[tid] = dq_nax_scale(ref.down_s[ulong(n0 + tid) * ulong(KG) + g], bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
            auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(tA0, tB0, p0);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                    acc[i] = fma(p0[i], tg_s0[cn], acc[i]);
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                ys[ulong(row0 + ml) * ulong(D) + n0 + nl] = dq_f2bf(dq_rA(acc[i]) * tg_wt[ml]);
            }
        }
    }
}

#define QW4_DQ_MOE_NAX_DN_BM32_BN128_KERNEL(SUF, TB, BITS)                                                          \
    kernel void qw4_dq_moe_nax_down_bm32_bn128_##SUF(device const Qw4DqExpertRef* refs [[buffer(0)]],                 \
                                                     device const bfloat* hs [[buffer(1)]],                         \
                                                     device const uint4* tiles [[buffer(2)]],                       \
                                                     device const uint* sorted [[buffer(3)]],                       \
                                                     device const ushort* wts [[buffer(4)]],                        \
                                                     device ushort* ys [[buffer(5)]],                               \
                                                     constant Qw4DqMoeNaxParams& p [[buffer(6)]],                   \
                                                     uint2 tg [[threadgroup_position_in_grid]],                     \
                                                     uint tid [[thread_index_in_threadgroup]]) {                    \
        threadgroup float tg_wt[QW4_DQ_NAX_DN_BM];                                                                  \
        threadgroup float tg_s_all[8u * QW4_DQ_NAX_DN_BN_128];                                                      \
        threadgroup float* tg_s0 = tg_s_all;                                                                        \
        threadgroup float* tg_s1 = tg_s_all + QW4_DQ_NAX_DN_BN_128;                                                 \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        const uint n0 = tg.y * QW4_DQ_NAX_DN_BN_128;                                                                \
        if (t.z == 0u || t.y >= p.n_assign || n0 + QW4_DQ_NAX_DN_BN_128 > p.d_model ||                              \
            ref.bits_dn != BITS || ref.group_dn != 128u) {                                                          \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        const uint mrows = min(t.z, QW4_DQ_NAX_DN_BM);                                                              \
        if (t.y + QW4_DQ_NAX_DN_BM <= p.n_assign) {                                                                 \
            qw4_dq_nax_dn_bm32_bn128_tile<TB, true>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_s0,        \
                                                    tg_s1, tg_wt, tg_s_all);                                        \
        } else {                                                                                                    \
            qw4_dq_nax_dn_bm32_bn128_tile<TB, false>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_s0,       \
                                                     tg_s1, tg_wt, tg_s_all);                                       \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_DN_BM32_BN128_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_DN_BM32_BN128_KERNEL(i4, int4b_format, 4u)

// =========================================================================================================
// Phase K: BM=16 x BN=128 Zero-Copy Gather + gate_up (qw4_dq_moe_nax_scan_p6k +
// qw4_dq_moe_nax_gate_up_gather_bm16_{i8,i4})
// Paired ABBA on E=256, K=8, D=2048, I=512 (dq-dn8) beats gather+gate_up by 1.237x (T=512), 1.116x (T=1024),
// 1.069x (T=2048) and full dq-dn8 MoE by 1.099x / 1.075x / 1.034x. 13 KiB TG (4 KiB st_h + 8 KiB st_x + 1 KiB
// tg_s01), p0+p1 (48 CT regs/thread), hoisted float4 scale loads (self-checked per thread).
// =========================================================================================================

// Scan (Phase K): identical 10-buffer ABI to qw4_dq_moe_nax_scan_p6j, emitting BM=16 tiles for gate_up
// (or BM=32 when DQ_MODE_NO_P6K_OPT is set in p.bucket) and BM=32 tiles for down (BN=128).
// Note: when P6K is active, caller must size both tiles_gu and tiles_dn with p.max_tiles >= ceil(n_assign/16) + E.
kernel void qw4_dq_moe_nax_scan_p6k(device const int*            ids      [[buffer(0)]],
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
    const uint gu_bm = (p.bucket & DQ_MODE_NO_P6K_OPT) == 0u ? QW4_DQ_NAX_GU_BM_16 : QW4_DQ_NAX_BM;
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
            if (refs[e].bits_gu == bits) {
                for (uint m0 = 0u; m0 < ce && kgu < p.max_tiles; m0 += gu_bm) {
                    tiles_gu[b * p.max_tiles + kgu++] = uint4(e, base + m0, min(gu_bm, ce - m0), 0u);
                }
            }
            if (refs[e].bits_dn == bits) {
                for (uint m0 = 0u; m0 < ce && kdn < p.max_tiles; m0 += QW4_DQ_NAX_DN_BM) {
                    tiles_dn[b * p.max_tiles + kdn++] = uint4(e, base + m0, min(QW4_DQ_NAX_DN_BM, ce - m0), 0u);
                }
            }
        }
        ind_gu[b * 3u + 0u] = kgu;
        ind_gu[b * 3u + 1u] = p.d_ff / QW4_DQ_NAX_GU_BN;
        ind_gu[b * 3u + 2u] = 1u;
        ind_dn[b * 3u + 0u] = kdn;
        ind_dn[b * 3u + 1u] = p.d_model / QW4_DQ_NAX_DN_BN_128;
        ind_dn[b * 3u + 2u] = 1u;
    }
}

static inline void qw4_dq_nax_gu_wht_store_bm16(device ushort* hs, device const uint* sign_bits,
                                                constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0,
                                                uint tid, threadgroup ushort* st_h) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), n0 + 4u * lane);
    for (uint r0 = 0u; r0 < 4u; ++r0) {
        const uint r = sg * 4u + r0;
        if (r >= mrows) {
            break;
        }
        const threadgroup ushort4* sp =
            reinterpret_cast<const threadgroup ushort4*>(st_h + r * QW4_DQ_NAX_GU_BN) + lane;
        const ushort4 a = *sp;
        float v[4];
        v[0] = dq_sign_apply(dq_bf16_to_f32(a.x), (sb >> 0u) & 1u);
        v[1] = dq_sign_apply(dq_bf16_to_f32(a.y), (sb >> 1u) & 1u);
        v[2] = dq_sign_apply(dq_bf16_to_f32(a.z), (sb >> 2u) & 1u);
        v[3] = dq_sign_apply(dq_bf16_to_f32(a.w), (sb >> 3u) & 1u);
        dyn_wht128_sg<false>(v, lane);
        device ushort4* dp =
            reinterpret_cast<device ushort4*>(hs + ulong(row0 + r) * ulong(p.d_ff) + n0) + lane;
        *dp = ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    }
}

template <typename TB>
static inline void qw4_dq_nax_gu_gather_bm16_tile(device const Qw4DqExpertRef& ref, device const ushort* xt,
                                                  device const uint* sorted, device ushort* hs,
                                                  device const uint* sign_bits, constant Qw4DqMoeNaxParams& p,
                                                  uint row0, uint mrows, uint n0, uint tid, threadgroup ushort* st_h,
                                                  threadgroup uint4* st_x16, threadgroup float* tg_s0,
                                                  threadgroup float* tg_s1) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_GU_BM_16);
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    const uint K = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    const uint c16 = tid & 15u;
    const uint r0 = tid >> 4u;
    ulong rbase[2];
    bool rv[2];
    for (uint j = 0u; j < 2u; ++j) {
        const uint ml = r0 + 8u * j;
        bool valid = ml < mrows && (row0 + ml) < p.n_assign;
        uint tok = 0u;
        if (valid) {
            tok = sorted[row0 + ml] / p.top_k;
            valid = tok < p.tokens;
        }
        rv[j] = valid;
        rbase[j] = ulong(tok) * ulong(p.x_stride);
    }
    using TAT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup bfloat*>(st_x16), dextents<int, 2>(GK, 2 * BM), array<int, 2>{1, GK});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA_0 = dq_nax_slice<GK, BM, true>(tA, 0, 0);
    auto sA_1 = dq_nax_slice<GK, BM, true>(tA, 0, BM);
    TBT tB0(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    auto sB_0 = dq_nax_slice<GK, BN, true>(tB0, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), float>();
    auto p1 = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), float>();
    bool hoist4 = (acc.get_capacity() == 16u);
    const uint col_lo = hoist4 ? uint(acc.get_multidimensional_index(uint16_t(0))[0]) : 0u;
    const uint col_hi = hoist4 ? uint(acc.get_multidimensional_index(uint16_t(8))[0]) : 0u;
    hoist4 = hoist4 && ((col_lo & 3u) == 0u) && ((col_hi & 3u) == 0u);
    if (hoist4) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < 16u; ++i) {
            if (!acc.is_valid_element(i) ||
                uint(acc.get_multidimensional_index(i)[0]) != (((i & 8u) == 0u ? col_lo : col_hi) + (i & 3u))) {
                hoist4 = false;
            }
        }
    }
    for (uint pass = 0u; pass < 2u; ++pass) {
        device const uchar* wq = pass == 0u ? ref.gate_q : ref.up_q;
        device const ushort* ws = pass == 0u ? ref.gate_s : ref.up_s;
        TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(wq)),
               dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = 0.0f;
            }
        }
        for (uint g = 0u; g < KG; g += 2u) {
            const bool two = g + 1u < KG;
            if (g > 0u || pass > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint j = 0u; j < 2u; ++j) {
                uint4 v0 = uint4(0u), v1 = uint4(0u);
                if (rv[j]) {
                    device const ushort* src = xt + rbase[j] + ulong(g) * 128ul + 8ul * c16;
                    v0 = *reinterpret_cast<device const uint4*>(src);
                    if (two) {
                        v1 = *reinterpret_cast<device const uint4*>(src + 128);
                    }
                }
                const uint o = (r0 + 8u * j) * 16u + c16;
                st_x16[o] = v0;
                st_x16[256u + o] = v1;
            }
            if (tid < 128u) {
                tg_s0[tid] = dq_nax_scale(ws[ulong(n0 + tid) * ulong(KG) + g], bf);
                if (two) {
                    tg_s1[tid] = dq_nax_scale(ws[ulong(n0 + tid) * ulong(KG) + g + 1u], bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tb0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(sA_0, tb0, p0);
            if (two) {
                auto tb1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
                op.run(sA_1, tb1, p1);
                if (hoist4) {
                    const float4 s0l = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_lo);
                    const float4 s0h = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_hi);
                    const float4 s1l = *reinterpret_cast<threadgroup const float4*>(tg_s1 + col_lo);
                    const float4 s1h = *reinterpret_cast<threadgroup const float4*>(tg_s1 + col_hi);
                    _Pragma("clang loop unroll(full)")
                    for (uint16_t i = 0; i < 16u; ++i) {
                        const float sc0 = ((i & 8u) == 0u) ? s0l[i & 3u] : s0h[i & 3u];
                        const float sc1 = ((i & 8u) == 0u) ? s1l[i & 3u] : s1h[i & 3u];
                        acc[i] = fma(p1[i], sc1, fma(p0[i], sc0, acc[i]));
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                        if (acc.is_valid_element(i)) {
                            const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                            acc[i] = fma(p1[i], tg_s1[cn], fma(p0[i], tg_s0[cn], acc[i]));
                        }
                    }
                }
            } else {
                if (hoist4) {
                    const float4 slo = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_lo);
                    const float4 shi = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_hi);
                    _Pragma("clang loop unroll(full)")
                    for (uint16_t i = 0; i < 16u; ++i) {
                        const float sc = ((i & 8u) == 0u) ? slo[i & 3u] : shi[i & 3u];
                        acc[i] = fma(p0[i], sc, acc[i]);
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                        if (acc.is_valid_element(i)) {
                            acc[i] = fma(p0[i], tg_s0[uint(acc.get_multidimensional_index(i)[0])], acc[i]);
                        }
                    }
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto c = acc.get_multidimensional_index(i);
                const uint nl = uint(c[0]);
                const uint ml = uint(c[1]);
                if (ml < mrows) {
                    if (pass == 0u) {
                        st_h[ml * uint(BN) + nl] = dq_f2bf(acc[i]);
                    } else {
                        const float gv = dq_bf16_to_f32(st_h[ml * uint(BN) + nl]);
                        const float uv = dq_rA(acc[i]);
                        st_h[ml * uint(BN) + nl] = dq_f2bf(dq_rA(qw4_silu(gv)) * uv);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_nax_gu_wht_store_bm16(hs, sign_bits, p, row0, mrows, n0, tid, st_h);
}

#define QW4_DQ_MOE_NAX_ZCG_BM16_KERNEL(SUF, TB, BITS)                                                              \
    kernel void qw4_dq_moe_nax_gate_up_gather_bm16_##SUF(                                                           \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const ushort* xt [[buffer(1)]],                     \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device ushort* hs [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],                                \
        constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                                                 \
        threadgroup ushort4 st_h4[QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 4u)];                                   \
        threadgroup uint4 st_x16[2u * QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 8u)];                               \
        threadgroup float4 tg_s01_4[2u * (QW4_DQ_NAX_GU_BN / 4u)];                                                  \
        threadgroup float* tg_s01 = reinterpret_cast<threadgroup float*>(tg_s01_4);                                 \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (t.z == 0u || t.y >= p.n_assign || ref.bits_gu != BITS || ref.group_gu != 128u) {                       \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_GU_BM_16), p.n_assign - t.y);                                    \
        qw4_dq_nax_gu_gather_bm16_tile<TB>(ref, xt, sorted, hs, sign_bits, p, t.y, mrows, tg.y * QW4_DQ_NAX_GU_BN,  \
                                           tid, reinterpret_cast<threadgroup ushort*>(st_h4), st_x16, tg_s01,       \
                                           tg_s01 + QW4_DQ_NAX_GU_BN);                                              \
    }

QW4_DQ_MOE_NAX_ZCG_BM16_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_ZCG_BM16_KERNEL(i4, int4b_format, 4u)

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
//   P6M (end of file): qw4_dq_moe_nax_scan_p6m adaptive BM tiers + single-XT-load gate_up BM 16 / 32 / 64 + down
//                      BM 32 / 64 x BN 128 (every tier 128 threads; BM 64 = two 32-row halves)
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

// =========================================================================================================
// Phase M (P6M): adaptive-BM grouped MoE prefill — scan_p6m + single-XT-load gate_up (BM = 16 / 32 / 64) +
// down (BM = 32 / 64, BN = 128). Additive: every kernel above is untouched (P6K / P6J / P6H rollback intact).
//
// Tier layout (static slices, so every tier kernel indexes `tiles[tg.x]` of its own sub-list exactly like
// qw4_dq_moe_nax_gate_up_gather_bm16_* / qw4_dq_moe_nax_down_bm32_bn128_* do):
//   tiles_gu uint4 [3 tiers][2 buckets][max_tiles]  tier t, bucket b at (t * 2 + b) * max_tiles
//            tier 0 = BM 16 | tier 1 = BM 32 | tier 2 = BM 64              (tier 0 == the P6K BM=16 slice)
//   tiles_dn uint4 [2 tiers][2 buckets][max_tiles]  tier 0 = BM 32 | tier 1 = BM 64 (tier 0 == the P6K slice)
//   ind_gu   u32   [3][2][3]  (t * 2 + b) * 3 + {0, 1, 2} = {n_tiles, d_ff / 128, 1}      (72 B <= 256-B slab)
//   ind_dn   u32   [2][2][3]  (t * 2 + b) * 3 + {0, 1, 2} = {n_tiles, d_model / 128, 1}   (48 B <= 256-B slab)
// Capacity: every (tier, bucket) sub-list holds at most ceil(n / 16) + min(E, n) == dq_moe_nax_layout().max_tiles
// tiles in EVERY mode below (no truncation for any routing), so the caller sizes tiles_gu = 6 * max_tiles and
// tiles_dn = 4 * max_tiles uint4 (vs 2 * max_tiles for P6K).
// Tile entry: uint4 {expert, row0 (sorted position), nrows <= BM, BM} (.w is informational; kernels ignore it).
//
// Tier modes: Qw4DqMoeNaxParams::bucket bits [11:9] (bits [7:0] = bit-width bucket, bit 8 = DQ_MODE_NO_P6K_OPT):
//   0 ADAPTIVE (default): one tier per expert (its tiles stay consecutive in ONE dispatch => weights stay hot):
//                         gate_up ce <= 16 -> one BM16 tile | ce <= 32 -> one BM32 tile | else ceil(ce / 64) BM64
//                         down    ce <= 32 -> one BM32 tile | else ceil(ce / 64) BM64
//   1 SPLIT             : BM64 chunks while > 64 rows remain, the 1..64-row tail classified 16 / 32 / 64
//                         (down: 32 / 64)
//   2 FORCE16           : gate_up BM16 only, down BM32 only (== P6K tiling)
//   3 FORCE32           : gate_up BM32 only, down BM32 only (== P6J tiling)
//   4 FORCE64           : gate_up BM64 only, down BM64 only
//   5 NO64              : gate_up ce <= 16 -> BM16 else BM32 chunks, down BM32 only
//   6 GREEDY            : per expert, while rows remain: rem >= 40 -> BM64 chunk of min(64, rem) | gate_up rem > 16 or
//                         down -> BM32 chunk of min(32, rem) | else BM16 (e.g. 65 -> 64 + 16, 100 -> 64 + 32 + 16,
//                         36 -> 32 + 16); never opens a BM64 tile for < 40 rows
// Bitwise note: a row's result never depends on which rows share its tile, but it MAY depend on the tier (NAX K-order
// per descriptor); test_qwen4_dynamoq checks tier invariance and the chunk-grid sub-pass invariance explicitly. All BM 32
// and BM 64 tiles use the same 32 x 128 x 128 descriptor (BM 64 = two 32-row halves).
// =========================================================================================================
#define QW4_DQ_P6M_MODE_SHIFT    9u
#define QW4_DQ_P6M_MODE_MASK     7u
#define QW4_DQ_P6M_MODE_ADAPTIVE 0u
#define QW4_DQ_P6M_MODE_SPLIT    1u
#define QW4_DQ_P6M_MODE_FORCE16  2u
#define QW4_DQ_P6M_MODE_FORCE32  3u
#define QW4_DQ_P6M_MODE_FORCE64  4u
#define QW4_DQ_P6M_MODE_NO64     5u
#define QW4_DQ_P6M_MODE_GREEDY   6u
#define QW4_DQ_P6M_MODE_GU16_DN64 7u  // gate_up BM16 (tier 0) + down adaptive BM32/BM64 (tiers 0/1)
#define QW4_DQ_P6M_GREEDY_MIN64  40u  // GREEDY: smallest remainder that opens a BM64 tile
#define QW4_DQ_P6M_GU_TIERS      3u
#define QW4_DQ_P6M_DN_TIERS      2u
#define QW4_DQ_P6M_DN_TAB_KG     8u   // down: FP32 scale table of every K-group when d_ff / 128 <= 8 (4 KiB)

// Emit the tiles of one expert [base, base + ce) for one bucket. kt[tier] = running tile count of that tier.
static inline void qw4_dq_p6m_emit(device uint4* tiles, uint cap, uint b, thread uint* kt, uint e, uint base, uint ce,
                                   uint mode, bool gu) {
    if (mode == QW4_DQ_P6M_MODE_GREEDY) {
        const uint top = gu ? 2u : 1u;
        const uint bm0 = gu ? 16u : 32u;
        uint m0 = 0u;
        while (m0 < ce) {
            const uint rem = ce - m0;
            uint tier = 0u;
            uint len = rem;
            if (rem >= QW4_DQ_P6M_GREEDY_MIN64) {
                tier = top;
                len = min(64u, rem);
            } else if (!gu || rem > 16u) {
                tier = gu ? 1u : 0u;
                len = min(32u, rem);
            }
            if (kt[tier] < cap) {
                tiles[(tier * 2u + b) * cap + kt[tier]++] = uint4(e, base + m0, len, bm0 << tier);
            }
            m0 += len;
        }
        return;
    }
    uint lead = 0u;
    bool split = false;
    if (gu) {
        if (mode == QW4_DQ_P6M_MODE_FORCE16 || mode == QW4_DQ_P6M_MODE_GU16_DN64) {
            lead = 0u;
        } else if (mode == QW4_DQ_P6M_MODE_FORCE32) {
            lead = 1u;
        } else if (mode == QW4_DQ_P6M_MODE_FORCE64) {
            lead = 2u;
        } else if (mode == QW4_DQ_P6M_MODE_NO64) {
            lead = ce <= 16u ? 0u : 1u;
        } else if (mode == QW4_DQ_P6M_MODE_SPLIT) {
            lead = 2u;
            split = true;
        } else {
            lead = ce <= 16u ? 0u : (ce <= 32u ? 1u : 2u);
        }
    } else {
        if (mode == QW4_DQ_P6M_MODE_FORCE64) {
            lead = 1u;
        } else if (mode == QW4_DQ_P6M_MODE_SPLIT) {
            lead = 1u;
            split = true;
        } else if (mode == QW4_DQ_P6M_MODE_FORCE16 || mode == QW4_DQ_P6M_MODE_FORCE32 ||
                   mode == QW4_DQ_P6M_MODE_NO64) {
            lead = 0u;
        } else {
            lead = ce <= 32u ? 0u : 1u;
        }
    }
    const uint bm0 = gu ? 16u : 32u;
    const uint lbm = bm0 << lead;
    uint m0 = 0u;
    if (split) {
        for (; ce - m0 > lbm; m0 += lbm) {
            if (kt[lead] < cap) {
                tiles[(lead * 2u + b) * cap + kt[lead]++] = uint4(e, base + m0, lbm, lbm);
            }
        }
        const uint rem = ce - m0;  // 1 .. lbm
        const uint tier = gu ? (rem <= 16u ? 0u : (rem <= 32u ? 1u : 2u)) : (rem <= 32u ? 0u : 1u);
        if (kt[tier] < cap) {
            tiles[(tier * 2u + b) * cap + kt[tier]++] = uint4(e, base + m0, rem, bm0 << tier);
        }
    } else {
        for (; m0 < ce; m0 += lbm) {
            if (kt[lead] < cap) {
                tiles[(lead * 2u + b) * cap + kt[lead]++] = uint4(e, base + m0, min(lbm, ce - m0), lbm);
            }
        }
    }
}

// Scan (Phase M): identical 10-buffer ABI to qw4_dq_moe_nax_scan_p6k (grid 1 x 1024, E <= 1024), offsets / counts /
// inv identical to every other scan; tile lists / indirect grids in the tier layout above.
kernel void qw4_dq_moe_nax_scan_p6m(device const int*            ids      [[buffer(0)]],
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
    const uint mode = (p.bucket >> QW4_DQ_P6M_MODE_SHIFT) & QW4_DQ_P6M_MODE_MASK;
    for (uint b = 0u; b < 2u; ++b) {
        const uint bits = b == 0u ? 8u : 4u;
        uint kgu[QW4_DQ_P6M_GU_TIERS] = {0u, 0u, 0u};
        uint kdn[QW4_DQ_P6M_DN_TIERS] = {0u, 0u};
        for (uint e = 0u; e < E; ++e) {
            const uint ce = counts[e];
            if (ce == 0u) {
                continue;
            }
            const uint base = offsets[e];
            if (refs[e].bits_gu == bits) {
                qw4_dq_p6m_emit(tiles_gu, p.max_tiles, b, kgu, e, base, ce, mode, true);
            }
            if (refs[e].bits_dn == bits) {
                qw4_dq_p6m_emit(tiles_dn, p.max_tiles, b, kdn, e, base, ce, mode, false);
            }
        }
        for (uint t = 0u; t < QW4_DQ_P6M_GU_TIERS; ++t) {
            ind_gu[(t * 2u + b) * 3u + 0u] = kgu[t];
            ind_gu[(t * 2u + b) * 3u + 1u] = p.d_ff / QW4_DQ_NAX_GU_BN;
            ind_gu[(t * 2u + b) * 3u + 2u] = 1u;
        }
        for (uint t = 0u; t < QW4_DQ_P6M_DN_TIERS; ++t) {
            ind_dn[(t * 2u + b) * 3u + 0u] = kdn[t];
            ind_dn[(t * 2u + b) * 3u + 1u] = p.d_model / QW4_DQ_NAX_DN_BN_128;
            ind_dn[(t * 2u + b) * 3u + 2u] = 1u;
        }
    }
}

// Verify once per thread (outside the K loop) that the CAP-element cooperative tensor has the 4-aligned two-block
// column layout (col_lo + 0..3 for i & 8 == 0, col_hi + 0..3 otherwise) so scale loads hoist as one vector each.
// Any other layout (e.g. a different 8-simdgroup distribution) falls back to the exact per-element path.
template <uint CAP, typename CT>
static inline bool qw4_dq_p6m_hoist4(thread const CT& ct, thread uint& col_lo, thread uint& col_hi) {
    static_assert(CAP >= 16u && (CAP % 16u) == 0u, "hoist4 layout needs >= 16 elements per thread");
    col_lo = 0u;
    col_hi = 0u;
    if (ct.get_capacity() != CAP) {
        return false;
    }
    col_lo = uint(ct.get_multidimensional_index(uint16_t(0))[0]);
    col_hi = uint(ct.get_multidimensional_index(uint16_t(8))[0]);
    if ((col_lo & 3u) != 0u || (col_hi & 3u) != 0u) {
        return false;
    }
    bool ok = true;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
        if (!ct.is_valid_element(i) ||
            uint(ct.get_multidimensional_index(i)[0]) != (((i & 8u) == 0u ? col_lo : col_hi) + (i & 3u))) {
            ok = false;
        }
    }
    return ok;
}

// acc = fma(part, s[n], acc) per element, s = FP32 scales [128] of ONE K-group in threadgroup memory (decoded with
// dq_nax_scale when STAGED, so the K loop has no fp16 / bf16 branch and no bit shifts). Same per-element chain as every
// other DynamoQ NAX tile (g ascending).
template <uint CAP, typename CT>
static inline void qw4_dq_p6m_acc1(thread const CT& part, thread CT& acc, bool hoist4, uint col_lo, uint col_hi,
                                   threadgroup const float* s) {
    if (hoist4) {
        const float4 slo = *reinterpret_cast<threadgroup const float4*>(s + col_lo);
        const float4 shi = *reinterpret_cast<threadgroup const float4*>(s + col_hi);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
            const float sc = ((i & 8u) == 0u) ? slo[i & 3u] : shi[i & 3u];
            acc[i] = fma(part[i], sc, acc[i]);
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = fma(part[i], s[uint(acc.get_multidimensional_index(i)[0])], acc[i]);
            }
        }
    }
}

// Two consecutive K-groups: acc = fma(p1, s1[n], fma(p0, s0[n], acc)) (== two qw4_dq_p6m_acc1 calls, bit for bit).
template <uint CAP, typename CT>
static inline void qw4_dq_p6m_acc2(thread const CT& p0, thread const CT& p1, thread CT& acc, bool hoist4, uint col_lo,
                                   uint col_hi, threadgroup const float* s0, threadgroup const float* s1) {
    if (hoist4) {
        const float4 s0l = *reinterpret_cast<threadgroup const float4*>(s0 + col_lo);
        const float4 s0h = *reinterpret_cast<threadgroup const float4*>(s0 + col_hi);
        const float4 s1l = *reinterpret_cast<threadgroup const float4*>(s1 + col_lo);
        const float4 s1h = *reinterpret_cast<threadgroup const float4*>(s1 + col_hi);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
            const float sc0 = ((i & 8u) == 0u) ? s0l[i & 3u] : s0h[i & 3u];
            const float sc1 = ((i & 8u) == 0u) ? s1l[i & 3u] : s1h[i & 3u];
            acc[i] = fma(p1[i], sc1, fma(p0[i], sc0, acc[i]));
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                acc[i] = fma(p1[i], s1[cn], fma(p0[i], s0[cn], acc[i]));
            }
        }
    }
}

// h~ = H_128(σ_dn ⊙ h) of the 128-wide block, RPS rows per simdgroup (rows of st_h [BM, 128] BF16) -> hs.
// Caller guarantees a threadgroup barrier between the last st_h write and this call.
template <uint RPS>
static inline void qw4_dq_p6m_wht_store(device ushort* hs, device const uint* sign_bits, constant Qw4DqMoeNaxParams& p,
                                        uint row0, uint mrows, uint n0, uint tid, threadgroup const ushort* st_h) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), n0 + 4u * lane);
    for (uint r0 = 0u; r0 < RPS; ++r0) {
        const uint r = sg * RPS + r0;
        if (r >= mrows) {
            break;
        }
        const ushort4 a = *(reinterpret_cast<threadgroup const ushort4*>(st_h + r * QW4_DQ_NAX_GU_BN) + lane);
        float v[4];
        v[0] = dq_sign_apply(dq_bf16_to_f32(a.x), (sb >> 0u) & 1u);
        v[1] = dq_sign_apply(dq_bf16_to_f32(a.y), (sb >> 1u) & 1u);
        v[2] = dq_sign_apply(dq_bf16_to_f32(a.z), (sb >> 2u) & 1u);
        v[3] = dq_sign_apply(dq_bf16_to_f32(a.w), (sb >> 3u) & 1u);
        dyn_wht128_sg<false>(v, lane);
        device ushort4* dp = reinterpret_cast<device ushort4*>(hs + ulong(row0 + r) * ulong(p.d_ff) + n0) + lane;
        *dp = ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Single-XT-load zero-copy gather + gate_up tiles (P6M). ALL tiers run 128 threads = 4 simdgroups with
// execution_simdgroups<4> NAX ops (no 8-simdgroup op). Every K-group of the gathered x~ rows is staged ONCE into
// threadgroup memory and feeds BOTH the gate and the up NAX products; gate / up scales are decoded to FP32
// (dq_nax_scale) WHILE STAGING, so the K loop has no fp16 / bf16 branch, no bit shifts and only hoisted float4 loads.
// Per element: acc = Σ_{g asc} fma(part_g, s[n, g], acc) (identical chain to the dual-pass kernels), then
// h = rA(rA(silu(rA(g))) * rA(u)) into st_h (ALIASES st_x once the K loop is done), then H_128(σ_dn ⊙ h) -> hs.
//   BM 16: TWO K-groups staged per barrier (KG / 2 barrier pairs, 2 x 512 B in flight per gathered row), 4 cooperative
//          tensors of 16 floats (p_g, p_u, acc_g, acc_u = 64 floats): the gate and up NAX products of a K-group are
//          issued back to back, then one FMA pass. TG = st_x 2 x [16, 128] BF16 8 KiB + FP32 scales [4][128] 2 KiB
//          = 10 KiB (3 TGs per 32 KiB).
//   BM 32: one K-group per barrier, p0 + acc_g + acc_u (3 x 32 floats = the REGISTER RULE maximum).
//          TG = st_x [32, 128] BF16 8 KiB + FP32 scales [2][128] 1 KiB = 9 KiB (3 TGs per 32 KiB).
//   BM 64: two 32-row halves (rows 0..31 / 32..63) on the SAME 32 x 128 descriptor as BM 32, gate pass then up pass
//          (acc_lo + acc_hi + p0 = 3 x 32 floats): each gate / up weight K-slice feeds 64 rows. rA(gate) is parked
//          between the passes in the tile's OWN hs rows (BF16 == exactly the rA(acc_g) the epilogue needs; only
//          ml < mrows is written, other rows belong to other tiles); the hi half skips its NAX ops when mrows <= 32.
//          TG = st_x [64, 128] BF16 16 KiB + FP32 scales [128] 512 B + token ids [64] 256 B = 16.75 KiB.
// ---------------------------------------------------------------------------------------------------------
#define QW4_DQ_P6M_TOK_NONE 0xFFFFFFFFu

// st_h[ml][nl] = rA(rA(silu(rA(g))) * rA(u)) for the valid rows (ml = mofs + CT row) of one cooperative-tensor pair.
template <typename CT>
static inline void qw4_dq_p6m_swiglu_st(thread const CT& acc_g, thread const CT& acc_u, uint mofs, uint mrows,
                                        threadgroup ushort* st_h) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            const auto c = acc_g.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = mofs + uint(c[1]);
            if (ml < mrows) {
                const float gv = dq_rA(acc_g[i]);
                const float uv = dq_rA(acc_u[i]);
                st_h[ml * QW4_DQ_NAX_GU_BN + nl] = dq_f2bf(dq_rA(qw4_silu(gv)) * uv);
            }
        }
    }
}

// Token-row base offsets of the RPT staged rows (ml = r0 + 8 j) of a 128-thread tile.
template <uint RPT>
static inline void qw4_dq_p6m_rows_of(device const uint* sorted, constant Qw4DqMoeNaxParams& p, uint row0, uint mrows,
                                      uint r0, thread ulong* rbase, thread bool* rv) {
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < RPT; ++j) {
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
}

// BM 16 (2 K-groups per barrier, back-to-back gate + up NAX). tg_s = [4][128] FP32 (gate g, gate g+1, up g, up g+1).
template <typename TB>
static inline void qw4_dq_p6m_gu16_tile(device const Qw4DqExpertRef& ref, device const ushort* xt,
                                        device const uint* sorted, device ushort* hs, device const uint* sign_bits,
                                        constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                        threadgroup uint4* st_x16, threadgroup float* tg_s) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = 16;
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    constexpr uint CAP = 16u;
    const uint K = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    const uint c16 = tid & 15u;
    const uint r0 = tid >> 4u;  // staged rows r0, r0 + 8
    ulong rbase[2];
    bool rv[2];
    qw4_dq_p6m_rows_of<2u>(sorted, p, row0, mrows, r0, rbase, rv);
    using TAT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup bfloat*>(st_x16), dextents<int, 2>(GK, 2 * BM), array<int, 2>{1, GK});
    TBT tBg(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    TBT tBu(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.up_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA_0 = dq_nax_slice<GK, BM, true>(tA, 0, 0);
    auto sA_1 = dq_nax_slice<GK, BM, true>(tA, 0, BM);
    auto sB0 = dq_nax_slice<GK, BN, true>(tBg, 0, int(n0));
    auto p_g = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB0), float>();
    auto p_u = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB0), float>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }
    }
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = qw4_dq_p6m_hoist4<CAP>(acc_g, col_lo, col_hi);
    threadgroup float* s_g0 = tg_s;
    threadgroup float* s_g1 = tg_s + QW4_DQ_NAX_GU_BN;
    threadgroup float* s_u0 = tg_s + 2u * QW4_DQ_NAX_GU_BN;
    threadgroup float* s_u1 = tg_s + 3u * QW4_DQ_NAX_GU_BN;
    const uint sc = tid & (QW4_DQ_NAX_GU_BN - 1u);  // 128 threads: one scale column each
    device const ushort* gsr = ref.gate_s + ulong(n0 + sc) * ulong(KG);
    device const ushort* usr = ref.up_s + ulong(n0 + sc) * ulong(KG);
    for (uint g = 0u; g < KG; g += 2u) {
        const bool two = g + 1u < KG;
        if (g > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR on st_x / tg_s
        }
        _Pragma("clang loop unroll(full)")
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
            st_x16[uint(BM) * 16u + o] = v1;
        }
        s_g0[sc] = dq_nax_scale(gsr[g], bf);
        s_u0[sc] = dq_nax_scale(usr[g], bf);
        if (two) {
            s_g1[sc] = dq_nax_scale(gsr[g + 1u], bf);
            s_u1[sc] = dq_nax_scale(usr[g + 1u], bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tbg0 = dq_nax_slice<GK, BN, true>(tBg, int(g * 128u), int(n0));
        auto tbu0 = dq_nax_slice<GK, BN, true>(tBu, int(g * 128u), int(n0));
        op.run(sA_0, tbg0, p_g);
        op.run(sA_0, tbu0, p_u);
        qw4_dq_p6m_acc1<CAP>(p_g, acc_g, hoist4, col_lo, col_hi, s_g0);
        qw4_dq_p6m_acc1<CAP>(p_u, acc_u, hoist4, col_lo, col_hi, s_u0);
        if (two) {
            auto tbg1 = dq_nax_slice<GK, BN, true>(tBg, int((g + 1u) * 128u), int(n0));
            auto tbu1 = dq_nax_slice<GK, BN, true>(tBu, int((g + 1u) * 128u), int(n0));
            op.run(sA_1, tbg1, p_g);
            op.run(sA_1, tbu1, p_u);
            qw4_dq_p6m_acc1<CAP>(p_g, acc_g, hoist4, col_lo, col_hi, s_g1);
            qw4_dq_p6m_acc1<CAP>(p_u, acc_u, hoist4, col_lo, col_hi, s_u1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup is done reading st_x: reuse it as st_h
    threadgroup ushort* st_h = reinterpret_cast<threadgroup ushort*>(st_x16);
    qw4_dq_p6m_swiglu_st(acc_g, acc_u, 0u, mrows, st_h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_p6m_wht_store<4u>(hs, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// BM 32 (one K-group per barrier). tg_s = [2][128] FP32 (gate g, up g).
template <typename TB>
static inline void qw4_dq_p6m_gu32_tile(device const Qw4DqExpertRef& ref, device const ushort* xt,
                                        device const uint* sorted, device ushort* hs, device const uint* sign_bits,
                                        constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                        threadgroup uint4* st_x16, threadgroup float* tg_s) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = 32;
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    constexpr uint CAP = 32u;
    const uint K = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    const uint c16 = tid & 15u;
    const uint r0 = tid >> 4u;  // staged rows r0 + 8 j, j < 4
    ulong rbase[4];
    bool rv[4];
    qw4_dq_p6m_rows_of<4u>(sorted, p, row0, mrows, r0, rbase, rv);
    using TAT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup bfloat*>(st_x16), dextents<int, 2>(GK, BM), array<int, 2>{1, GK});
    TBT tBg(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    TBT tBu(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.up_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = dq_nax_slice<GK, BM, true>(tA, 0, 0);
    auto sB0 = dq_nax_slice<GK, BN, true>(tBg, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), float>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }
    }
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = qw4_dq_p6m_hoist4<CAP>(acc_g, col_lo, col_hi);
    threadgroup float* s_g = tg_s;
    threadgroup float* s_u = tg_s + QW4_DQ_NAX_GU_BN;
    const uint sc = tid & (QW4_DQ_NAX_GU_BN - 1u);
    device const ushort* gsr = ref.gate_s + ulong(n0 + sc) * ulong(KG);
    device const ushort* usr = ref.up_s + ulong(n0 + sc) * ulong(KG);
    for (uint g = 0u; g < KG; ++g) {
        if (g > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR on st_x / tg_s
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            uint4 v = uint4(0u);
            if (rv[j]) {
                v = *reinterpret_cast<device const uint4*>(xt + rbase[j] + ulong(g) * 128ul + 8ul * c16);
            }
            st_x16[(r0 + 8u * j) * 16u + c16] = v;
        }
        s_g[sc] = dq_nax_scale(gsr[g], bf);
        s_u[sc] = dq_nax_scale(usr[g], bf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tbg = dq_nax_slice<GK, BN, true>(tBg, int(g * 128u), int(n0));
        op.run(sA, tbg, p0);
        qw4_dq_p6m_acc1<CAP>(p0, acc_g, hoist4, col_lo, col_hi, s_g);
        auto tbu = dq_nax_slice<GK, BN, true>(tBu, int(g * 128u), int(n0));
        op.run(sA, tbu, p0);
        qw4_dq_p6m_acc1<CAP>(p0, acc_u, hoist4, col_lo, col_hi, s_u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup is done reading st_x: reuse it as st_h
    threadgroup ushort* st_h = reinterpret_cast<threadgroup ushort*>(st_x16);
    qw4_dq_p6m_swiglu_st(acc_g, acc_u, 0u, mrows, st_h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_p6m_wht_store<8u>(hs, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// BM 64 (two 32-row halves, gate pass then up pass). tg_s = FP32 scales [128] + token ids [64] (as uint).
template <typename TB>
static inline void qw4_dq_p6m_gu64_tile(device const Qw4DqExpertRef& ref, device const ushort* xt,
                                        device const uint* sorted, device ushort* hs, device const uint* sign_bits,
                                        constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                        threadgroup uint4* st_x16, threadgroup float* tg_s) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int HB = 32;  // rows per half
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    constexpr uint CAP = 32u;
    const uint K = p.d_model;
    const uint I = p.d_ff;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    const uint c16 = tid & 15u;
    const uint r0 = tid >> 4u;  // staged rows r0 + 8 j, j < 8
    threadgroup float* s = tg_s;
    threadgroup uint* tok_tg = reinterpret_cast<threadgroup uint*>(tg_s + QW4_DQ_NAX_GU_BN);
    if (tid < 2u * uint(HB)) {
        const uint ml = tid;
        uint tok = QW4_DQ_P6M_TOK_NONE;
        if (ml < mrows && (row0 + ml) < p.n_assign) {
            const uint t = sorted[row0 + ml] / p.top_k;
            tok = t < p.tokens ? t : QW4_DQ_P6M_TOK_NONE;
        }
        tok_tg[ml] = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tok_tg
    using TAT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup bfloat*>(st_x16), dextents<int, 2>(GK, 2 * HB), array<int, 2>{1, GK});
    TBT tB0(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(I)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(HB, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA_lo = dq_nax_slice<GK, HB, true>(tA, 0, 0);
    auto sA_hi = dq_nax_slice<GK, HB, true>(tA, 0, HB);
    auto sB0 = dq_nax_slice<GK, BN, true>(tB0, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA_lo), decltype(sB0), float>();
    auto acc_lo = op.template get_destination_cooperative_tensor<decltype(sA_lo), decltype(sB0), float>();
    auto acc_hi = op.template get_destination_cooperative_tensor<decltype(sA_lo), decltype(sB0), float>();
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = qw4_dq_p6m_hoist4<CAP>(acc_lo, col_lo, col_hi);
    const bool hi_on = mrows > uint(HB);  // threadgroup-uniform
    const uint sc = tid & (QW4_DQ_NAX_GU_BN - 1u);
    for (uint pass = 0u; pass < 2u; ++pass) {  // 0 = gate, 1 = up
        TBT tB(reinterpret_cast<typename TBT::data_handle_type>(
                   const_cast<device uchar*>(pass == 0u ? ref.gate_q : ref.up_q)),
               dextents<int, 2>(int(K), int(I)), array<int, 2>{1, int(K)});
        device const ushort* ssr = (pass == 0u ? ref.gate_s : ref.up_s) + ulong(n0 + sc) * ulong(KG);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc_lo.get_capacity(); ++i) {
            if (acc_lo.is_valid_element(i)) {
                acc_lo[i] = 0.0f;
                acc_hi[i] = 0.0f;
            }
        }
        for (uint g = 0u; g < KG; ++g) {
            if (g > 0u || pass > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR on st_x / s
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 8u; ++j) {
                const uint ml = r0 + 8u * j;
                const uint tok = tok_tg[ml];
                uint4 v = uint4(0u);
                if (tok != QW4_DQ_P6M_TOK_NONE) {
                    v = *reinterpret_cast<device const uint4*>(xt + ulong(tok) * ulong(p.x_stride) + ulong(g) * 128ul +
                                                               8ul * c16);
                }
                st_x16[ml * 16u + c16] = v;
            }
            s[sc] = dq_nax_scale(ssr[g], bf);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tb = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(sA_lo, tb, p0);
            qw4_dq_p6m_acc1<CAP>(p0, acc_lo, hoist4, col_lo, col_hi, s);
            if (hi_on) {
                op.run(sA_hi, tb, p0);
                qw4_dq_p6m_acc1<CAP>(p0, acc_hi, hoist4, col_lo, col_hi, s);
            }
        }
        if (pass == 0u) {  // park rA(gate) in this tile's own hs rows (this thread re-reads exactly these elements)
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc_lo.get_capacity(); ++i) {
                if (acc_lo.is_valid_element(i)) {
                    const auto c = acc_lo.get_multidimensional_index(i);
                    const uint nl = uint(c[0]);
                    const uint ml = uint(c[1]);
                    if (ml < mrows) {
                        hs[ulong(row0 + ml) * ulong(I) + n0 + nl] = dq_f2bf(acc_lo[i]);
                    }
                    if (hi_on && uint(HB) + ml < mrows) {
                        hs[ulong(row0 + uint(HB) + ml) * ulong(I) + n0 + nl] = dq_f2bf(acc_hi[i]);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup is done reading st_x: reuse it as st_h
    threadgroup ushort* st_h = reinterpret_cast<threadgroup ushort*>(st_x16);
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc_lo.get_capacity(); ++i) {
        if (acc_lo.is_valid_element(i)) {
            const auto c = acc_lo.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                const float gv = dq_bf16_to_f32(hs[ulong(row0 + ml) * ulong(I) + n0 + nl]);  // == rA(acc_g)
                const float uv = dq_rA(acc_lo[i]);
                st_h[ml * uint(BN) + nl] = dq_f2bf(dq_rA(qw4_silu(gv)) * uv);
            }
            if (hi_on && uint(HB) + ml < mrows) {
                const uint mh = uint(HB) + ml;
                const float gv = dq_bf16_to_f32(hs[ulong(row0 + mh) * ulong(I) + n0 + nl]);
                const float uv = dq_rA(acc_hi[i]);
                st_h[mh * uint(BN) + nl] = dq_f2bf(dq_rA(qw4_silu(gv)) * uv);
            }
        }
    }
    // st_h complete AND every parked-gate read of hs done before the WHT store overwrites those hs rows.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    qw4_dq_p6m_wht_store<16u>(hs, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// Single-XT gather + gate_up kernels (P6M). Same 7-buffer ABI as qw4_dq_moe_nax_gate_up_gather_bm16_{i8,i4}:
// Buffers: 0 refs | 1 xt BF16 x~ [tokens, p.x_stride] (16-B aligned rows) | 2 tiles uint4 {expert, row0, mrows, BM}
//          (the (tier, bucket) sub-list) | 3 sorted U32 [n_assign] | 4 hs BF16 [n_assign, d_ff] | 5 sign_bits
//          | 6 Qw4DqMoeNaxParams
// Indirect grids ind_gu[(tier * 2 + bucket) * 3] = (n_tiles, d_ff / 128, 1); EVERY tier runs 128 threads:
//   qw4_dq_moe_nax_gate_up_gather_p6m_bm16_{i8,i4} : tier 0, 10 KiB TG
//   qw4_dq_moe_nax_gate_up_gather_bm32_{i8,i4}     : tier 1,  9 KiB TG
//   qw4_dq_moe_nax_gate_up_gather_bm64_{i8,i4}     : tier 2, 16.75 KiB TG
// Requires d_model % 128 == 0, d_ff % 128 == 0. The three tier dispatches write disjoint hs rows (no barrier needed
// between them, only before the down phase).
#define QW4_DQ_MOE_NAX_P6M_GU_KERNEL(SUF, TB, BITS, BM, TILE, NXT, NS)                                              \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void qw4_dq_moe_nax_gate_up_gather_##SUF(                                                                \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const ushort* xt [[buffer(1)]],                     \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device ushort* hs [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],                                \
        constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                                                 \
        threadgroup uint4 st_x16[NXT];                                                                              \
        threadgroup float4 tg_s4[NS / 4u];                                                                          \
        const uint4 t = tiles[tg.x];                                                                                \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts) {                                                 \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        const uint n0 = tg.y * QW4_DQ_NAX_GU_BN;                                                                    \
        if (n0 + QW4_DQ_NAX_GU_BN > p.d_ff || ref.bits_gu != BITS || ref.group_gu != 128u) {                        \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, BM), p.n_assign - t.y);                                                     \
        TILE<TB>(ref, xt, sorted, hs, sign_bits, p, t.y, mrows, n0, tid, st_x16,                                    \
                 reinterpret_cast<threadgroup float*>(tg_s4));                                                      \
    }

// st_x (uint4 = 8 BF16): BM 16 = 2 K-groups x 16 rows x 16 | BM 32 = 32 x 16 | BM 64 = 64 x 16.
// FP32 scale slab: BM 16 = 4 x 128 | BM 32 = 2 x 128 | BM 64 = 128 + 64 token ids.
QW4_DQ_MOE_NAX_P6M_GU_KERNEL(p6m_bm16_i8, int8_t, 8u, 16u, qw4_dq_p6m_gu16_tile, 512u, 512u)
QW4_DQ_MOE_NAX_P6M_GU_KERNEL(p6m_bm16_i4, int4b_format, 4u, 16u, qw4_dq_p6m_gu16_tile, 512u, 512u)
QW4_DQ_MOE_NAX_P6M_GU_KERNEL(bm32_i8, int8_t, 8u, 32u, qw4_dq_p6m_gu32_tile, 512u, 256u)
QW4_DQ_MOE_NAX_P6M_GU_KERNEL(bm32_i4, int4b_format, 4u, 32u, qw4_dq_p6m_gu32_tile, 512u, 256u)
QW4_DQ_MOE_NAX_P6M_GU_KERNEL(bm64_i8, int8_t, 8u, 64u, qw4_dq_p6m_gu64_tile, 1024u, 192u)
QW4_DQ_MOE_NAX_P6M_GU_KERNEL(bm64_i4, int4b_format, 4u, 64u, qw4_dq_p6m_gu64_tile, 1024u, 192u)
#undef QW4_DQ_MOE_NAX_P6M_GU_KERNEL

// ---------------------------------------------------------------------------------------------------------
// Down tiles (P6M, 128 threads = 4 simdgroups, execution_simdgroups<4>, BN = 128): y_sorted[s, n0 + nl] =
// rA(rA(acc) * w[sorted[s]]), A = hs straight from device memory (no staging). Scales are FP32 in threadgroup memory
// (dq_nax_scale at staging: no fp16 / bf16 branch in the K loop), hoisted as float4 pairs when the layout allows:
// a table of every K-group when d_ff / 128 <= 8 (one barrier), else 2 x [128] (BM 32) | [128] (BM 64) per step.
//   BM 32: p0 + p1 back to back over 2 K-groups per step (g += 2) + acc = 3 x 32 floats (== the P6J chain, plus hoist4).
//   BM 64: two 32-row halves on the SAME 32 x 128 descriptor: per K-group ONE weight K-slice feeds op.run(lo) and
//          op.run(hi) (acc_lo + acc_hi + p0 = 3 x 32 floats); the hi half is skipped when mrows <= 32 (its A origin
//          row0 + 32 may lie past n_assign), so down_q streams once per 64 rows.
// TG: tg_wt[BM] FP32 + tg_s [8][128] FP32 => BM 32: 4,224 B | BM 64: 4,352 B.
// ---------------------------------------------------------------------------------------------------------
template <typename TB, bool FULL>
static inline void qw4_dq_p6m_dn32_tile(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                        device const uint* sorted, device const ushort* wts, device ushort* ys,
                                        constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                        threadgroup float* tg_wt, threadgroup float* tg_s) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = 32;
    constexpr int BN = int(QW4_DQ_NAX_DN_BN_128);
    constexpr uint CAP = 32u;
    const uint K = p.d_ff;
    const uint D = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    const bool tab = KG <= QW4_DQ_P6M_DN_TAB_KG;  // threadgroup-uniform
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
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = qw4_dq_p6m_hoist4<CAP>(acc, col_lo, col_hi);
    const uint sc = tid & (QW4_DQ_NAX_DN_BN_128 - 1u);
    device const ushort* dsr = ref.down_s + ulong(n0 + sc) * ulong(KG);
    if (tab) {
        for (uint kg = 0u; kg < KG; ++kg) {
            tg_s[kg * QW4_DQ_NAX_DN_BN_128 + sc] = dq_nax_scale(dsr[kg], bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tg_wt (+ the scale table)
    for (uint g = 0u; g < KG; g += 2u) {
        const bool two = g + 1u < KG;
        if (!tab) {
            if (g > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR on tg_s
            }
            tg_s[sc] = dq_nax_scale(dsr[g], bf);
            if (two) {
                tg_s[QW4_DQ_NAX_DN_BN_128 + sc] = dq_nax_scale(dsr[g + 1u], bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup const float* s0 = tg_s + (tab ? g * QW4_DQ_NAX_DN_BN_128 : 0u);
        threadgroup const float* s1 = s0 + QW4_DQ_NAX_DN_BN_128;
        auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
        auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
        op.run(tA0, tB0, p0);
        if (two) {
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA1, tB1, p1);
            qw4_dq_p6m_acc2<CAP>(p0, p1, acc, hoist4, col_lo, col_hi, s0, s1);
        } else {
            qw4_dq_p6m_acc1<CAP>(p0, acc, hoist4, col_lo, col_hi, s0);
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

template <typename TB, bool FULL>
static inline void qw4_dq_p6m_dn64_tile(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                        device const uint* sorted, device const ushort* wts, device ushort* ys,
                                        constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                        threadgroup float* tg_wt, threadgroup float* tg_s) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int HB = 32;  // rows per half
    constexpr int BN = int(QW4_DQ_NAX_DN_BN_128);
    constexpr uint CAP = 32u;
    const uint K = p.d_ff;
    const uint D = p.d_model;
    const uint KG = K / 128u;
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    const bool tab = KG <= QW4_DQ_P6M_DN_TAB_KG;  // threadgroup-uniform
    const bool hi_on = mrows > uint(HB);          // threadgroup-uniform
    if (tid < mrows) {
        tg_wt[tid] = dq_bf16_to_f32(wts[sorted[row0 + tid]]);
    }
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(const_cast<device bfloat*>(hs), dextents<int, 2>(int(K), int(p.n_assign)), array<int, 2>{1, int(K)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.down_q)),
           dextents<int, 2>(int(K), int(D)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(HB, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, HB, FULL>(tA, 0, int(row0));
    auto sB0 = dq_nax_slice<GK, BN, true>(tB, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc_lo = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc_hi = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc_lo.get_capacity(); ++i) {
        if (acc_lo.is_valid_element(i)) {
            acc_lo[i] = 0.0f;
            acc_hi[i] = 0.0f;
        }
    }
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = qw4_dq_p6m_hoist4<CAP>(acc_lo, col_lo, col_hi);
    const uint sc = tid & (QW4_DQ_NAX_DN_BN_128 - 1u);
    device const ushort* dsr = ref.down_s + ulong(n0 + sc) * ulong(KG);
    if (tab) {
        for (uint kg = 0u; kg < KG; ++kg) {
            tg_s[kg * QW4_DQ_NAX_DN_BN_128 + sc] = dq_nax_scale(dsr[kg], bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tg_wt (+ the scale table)
    for (uint g = 0u; g < KG; ++g) {
        if (!tab) {
            if (g > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR on tg_s
            }
            tg_s[sc] = dq_nax_scale(dsr[g], bf);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup const float* s0 = tg_s + (tab ? g * QW4_DQ_NAX_DN_BN_128 : 0u);
        auto tBg = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
        auto tAlo = dq_nax_slice<GK, HB, FULL>(tA, int(g * 128u), int(row0));
        op.run(tAlo, tBg, p0);
        qw4_dq_p6m_acc1<CAP>(p0, acc_lo, hoist4, col_lo, col_hi, s0);
        if (hi_on) {  // same weight K-slice, rows 32..63
            auto tAhi = dq_nax_slice<GK, HB, FULL>(tA, int(g * 128u), int(row0 + uint(HB)));
            op.run(tAhi, tBg, p0);
            qw4_dq_p6m_acc1<CAP>(p0, acc_hi, hoist4, col_lo, col_hi, s0);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc_lo.get_capacity(); ++i) {
        if (acc_lo.is_valid_element(i)) {
            const auto c = acc_lo.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                ys[ulong(row0 + ml) * ulong(D) + n0 + nl] = dq_f2bf(dq_rA(acc_lo[i]) * tg_wt[ml]);
            }
            if (hi_on && uint(HB) + ml < mrows) {
                const uint mh = uint(HB) + ml;
                ys[ulong(row0 + mh) * ulong(D) + n0 + nl] = dq_f2bf(dq_rA(acc_hi[i]) * tg_wt[mh]);
            }
        }
    }
}

// Down kernels (P6M). Same 7-buffer ABI as qw4_dq_moe_nax_down_bm32_bn128_{i8,i4}:
// Buffers: 0 refs | 1 hs BF16 [n_assign, d_ff] | 2 tiles (the (tier, bucket) sub-list) | 3 sorted | 4 w BF16 [n_assign]
//          | 5 y_sorted BF16 [n_assign, d_model] | 6 Qw4DqMoeNaxParams
// Indirect grids ind_dn[(tier * 2 + bucket) * 3] = (n_tiles, d_model / 128, 1); BOTH tiers run 128 threads:
//   qw4_dq_moe_nax_down_p6m_bm32_bn128_{i8,i4} : tier 0
//   qw4_dq_moe_nax_down_bm64_bn128_{i8,i4}     : tier 1
// Grid x-major: consecutive threadgroups = consecutive tiles of one expert (weights reused through the cache).
#define QW4_DQ_MOE_NAX_P6M_DN_KERNEL(SUF, TB, BITS, BM, TILE)                                                       \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void qw4_dq_moe_nax_down_##SUF(                                                                          \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const bfloat* hs [[buffer(1)]],                     \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device const ushort* wts [[buffer(4)]], device ushort* ys [[buffer(5)]],                                    \
        constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                                                 \
        threadgroup float tg_wt[BM];                                                                                \
        threadgroup float4 tg_s4[QW4_DQ_P6M_DN_TAB_KG * QW4_DQ_NAX_DN_BN_128 / 4u];                                \
        threadgroup float* tg_s = reinterpret_cast<threadgroup float*>(tg_s4);                                      \
        const uint4 t = tiles[tg.x];                                                                                \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts) {                                                 \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        const uint n0 = tg.y * QW4_DQ_NAX_DN_BN_128;                                                                \
        if (n0 + QW4_DQ_NAX_DN_BN_128 > p.d_model || ref.bits_dn != BITS || ref.group_dn != 128u) {                 \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, BM), p.n_assign - t.y);                                                     \
        if (t.y + BM <= p.n_assign) {                                                                               \
            TILE<TB, true>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tg_s);                          \
        } else {                                                                                                    \
            TILE<TB, false>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tg_s);                         \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_P6M_DN_KERNEL(p6m_bm32_bn128_i8, int8_t, 8u, 32u, qw4_dq_p6m_dn32_tile)
QW4_DQ_MOE_NAX_P6M_DN_KERNEL(p6m_bm32_bn128_i4, int4b_format, 4u, 32u, qw4_dq_p6m_dn32_tile)
QW4_DQ_MOE_NAX_P6M_DN_KERNEL(bm64_bn128_i8, int8_t, 8u, 64u, qw4_dq_p6m_dn64_tile)
QW4_DQ_MOE_NAX_P6M_DN_KERNEL(bm64_bn128_i4, int4b_format, 4u, 64u, qw4_dq_p6m_dn64_tile)
#undef QW4_DQ_MOE_NAX_P6M_DN_KERNEL

// =========================================================================================================
// Phase O (P6O): parallel scan / bucket for the routed MoE NAX prefill (+ grouped-N traversal GEMMs, measured neutral).
// Additive: every kernel above is untouched (P6K / P6J / P6M rollback intact).
//
// Measured diagnosis (E=256 K=8 D=2048 I=512, paired ABBA in test_qwen4_dynamoq --p6o-bench):
//   * scan_p6k is single-threaded (thread 0 walks E experts x 2 buckets with device-memory reloads) and the legacy bucket
//     walks the ids 256 at a time with 2 barriers per step in each of the E threadgroups: 63 us (M=16) .. 254-356 us
//     (M=4096) per call, i.e. ~10% of the routed MoE at M=16..128 and still ~4-5% at M=4096.
//     scan_p6o + bucket_p6o: 8-9 .. 38-56 us (6.4x .. 13x), bitwise identical offsets / counts / sorted / inv / tiles.
//     Routed MoE (scan_p6o + bucket_p6o + the unchanged production GEMMs): 1.16x (M=16) .. 1.05x (M=4096).
//   * Grid traversal is NOT the bottleneck: the 2-D (n_tiles, NB) grids of the production GEMMs already run as fast as
//     an explicit expert-local grouped-N order (caps 1 / 2 / 4 / 8 / whole expert all 1.00x +- 1% on gate_up and down
//     at M = 16 .. 4096), while the SAME kernel forced into the literal X-innermost legacy order through a 1-D grid is
//     0.84x - 0.91x on down at M = 4096 (hs = M * K * I * 2 B = 32 MiB re-streamed NB = 16 times): the hardware's 2-D
//     threadgroup rasterization already keeps the hs / x~ rows of neighbouring tiles hot. The unique x~ source is only
//     M * D * 2 B (16 MiB at M = 4096) and stays SLC-resident under the gather.
//   * Inner loop: register prefetch of the next x~ / scale step (+2..4% at M <= 512, -4% at M >= 2048),
//     [[max_total_threads_per_threadgroup(128)]] (1.00x) and BM 32 tiles for dense experts (ce >= 24, P6M 9 KiB TG:
//     0.84x - 0.96x on gate_up at M >= 512, bitwise equal to BM 16) all fail the >= 1.04x bar; the BM 16 P6K gate_up
//     stays.
//
// Kernels:
//   qw4_dq_moe_nax_scan_p6o    : RECOMMENDED. Same 10-buffer ABI / outputs as qw4_dq_moe_nax_scan_p6k (gate_up BM 16,
//                                down BM 32, [2 buckets][max_tiles] each, ind grids (n_tiles, NB, 1)), computed in
//                                parallel (one thread per expert, threadgroup prefix sums). Optional p.bucket flags below.
//   qw4_dq_moe_nax_bucket_p6o  : RECOMMENDED. Same 6-buffer ABI / output as qw4_dq_moe_nax_bucket (stable (expert, a)
//                                order, bitwise identical sorted / inv), 8 ids per thread per step (8x fewer barrier steps).
//   *_p6o GEMM kernels         : GATED (QW4_DQ_P6O_GRID_GROUPED, neutral 1.00x; not for wiring): 1-D grid L in
//                                [0, n_tiles * NB): consecutive threadgroups walk ONE group of <= cap consecutive tiles of
//                                ONE expert across all NB n-blocks (n outer, tile inner); P6K / P6M tile bodies => bitwise
//                                identical to production.
// Tile entry: uint4 {expert, row0, nrows, w}, w = first tile of the group (bits [21:0], relative to the bucket sub-list)
// | group size (bits [31:22], 1..1023); w == 0xFFFFFFFF = legacy global order (one group = the whole list).
// Remap: ta = L / NB lies inside L's group by construction (a group of c tiles starting at f owns [f * NB, (f+c) * NB)),
// so tiles[ta].w gives (f, c) with no search: nb = (L - f * NB) / c, tile = f + (L - f * NB) % c.
// Group caps: Qw4DqMoeNaxParams::bucket bits [15:12] (gate_up) / [19:16] (down): 0 = default, c = 1..10 -> 1 << (c-1),
// 11..15 -> 1023 (whole expert); bit 20 / 21 = legacy global order (diagnostic A/B of the traversal alone).
// =========================================================================================================
#define QW4_DQ_P6O_GU_CAP_SHIFT   12u
#define QW4_DQ_P6O_DN_CAP_SHIFT   16u
#define QW4_DQ_P6O_CAP_MASK       15u
#define QW4_DQ_P6O_GLOBAL_GU      (1u << 20)
#define QW4_DQ_P6O_GLOBAL_DN      (1u << 21)
#define QW4_DQ_P6O_GRID_GROUPED   (1u << 22)  // 1-D grouped-N grids (n_tiles * NB, 1, 1) for the *_p6o GEMM kernels
#define QW4_DQ_P6O_GU_DENSE32     (1u << 23)  // gate_up: experts with ce >= 24 rows take BM 32 tiles (second list)
#define QW4_DQ_P6O_DENSE32_MIN    24u
#define QW4_DQ_P6O_GU_CAP_DEFAULT 1023u
#define QW4_DQ_P6O_DN_CAP_DEFAULT 1023u
#define QW4_DQ_P6O_FIRST_MASK     0x3FFFFFu
#define QW4_DQ_P6O_CNT_SHIFT      22u
#define QW4_DQ_P6O_CNT_MAX        1023u
#define QW4_DQ_P6O_W_GLOBAL       0xFFFFFFFFu
#define QW4_DQ_P6O_SCAN_NV        7u  // offsets, gate_up BM16 tiles b0 / b1, down b0 / b1, gate_up BM32 b0 / b1

static inline uint qw4_dq_p6o_cap(uint bucket, uint shift, uint dflt) {
    const uint c = (bucket >> shift) & QW4_DQ_P6O_CAP_MASK;
    return c == 0u ? dflt : (c <= 10u ? (1u << (c - 1u)) : QW4_DQ_P6O_CNT_MAX);
}

// Tiles [k0, k0 + nt) of one expert (BM rows each, ce rows total) -> list (capacity cap_tiles), grouped by gcap.
static inline void qw4_dq_p6o_emit(device uint4* list, uint cap_tiles, uint k0, uint e, uint base, uint ce, uint bm,
                                   uint gcap, bool global) {
    const uint nt = (ce + bm - 1u) / bm;
    for (uint j = 0u; j < nt && k0 + j < cap_tiles; ++j) {
        const uint gj = (j / gcap) * gcap;
        // Group size also clamped to the list capacity: a truncated list never sends the remap past its end.
        const uint gc = min(min(gcap, nt - gj), cap_tiles - (k0 + gj));
        const uint w = global ? QW4_DQ_P6O_W_GLOBAL : ((k0 + gj) & QW4_DQ_P6O_FIRST_MASK) | (gc << QW4_DQ_P6O_CNT_SHIFT);
        list[k0 + j] = uint4(e, base + j * bm, min(bm, ce - j * bm), w);
    }
}

// Scan (P6O): ABI of qw4_dq_moe_nax_scan_p6k. Grid 1 x 1024 (E <= 1024), one thread per expert + TG prefix sums.
// Buffers: 0 ids I32 [n_assign] | 1 refs | 2 offsets U32 [E + 1] | 3 counts U32 [E] | 4 tiles_gu uint4 [2, max_tiles]
//          | 5 tiles_dn uint4 [2, max_tiles] | 6 ind_gu U32 [2, 3] | 7 ind_dn U32 [2, 3] | 8 inv U32 [n_assign]
//          | 9 params. offsets / counts / inv and the tile (x, y, z) lists are identical to qw4_dq_moe_nax_scan_p6k.
// p.bucket (scan only; GEMM dispatches keep p.bucket = bit-width bucket):
//   0 (default)            : ind_gu[b] = (n_tiles_gu, d_ff / 128, 1), ind_dn[b] = (n_tiles_dn, d_model / 128, 1)
//                            == scan_p6k => drives the production 2-D kernels qw4_dq_moe_nax_gate_up_gather_bm16_* and
//                            qw4_dq_moe_nax_down_p6m_bm32_bn128_* unchanged.
//   QW4_DQ_P6O_GRID_GROUPED : ind_gu[b] = (n_tiles_gu * d_ff / 128, 1, 1), ind_dn[b] = (n_tiles_dn * d_model / 128, 1, 1)
//                            for the grouped-N *_p6o GEMM kernels (+ cap / global bits [21:12]).
//   QW4_DQ_P6O_GU_DENSE32   : (measured loser, kept for the A/B) gate_up tiles of experts with ce >= 24 go to a SECOND
//                            BM 32 list tiles_gu[2 + b] with 2-D grid ind_gu[2 + b] (caller sizes tiles_gu 4 x max_tiles,
//                            ind_gu 12 words) for qw4_dq_moe_nax_gate_up_gather_bm32_{i8,i4}.
// tile.w = traversal group descriptor (always written; ignored by the 2-D kernels).
kernel void qw4_dq_moe_nax_scan_p6o(device const int*            ids      [[buffer(0)]],
                                    device const Qw4DqExpertRef* refs     [[buffer(1)]],
                                    device uint*                 offsets  [[buffer(2)]],
                                    device uint*                 counts   [[buffer(3)]],
                                    device uint4*                tiles_gu [[buffer(4)]],
                                    device uint4*                tiles_dn [[buffer(5)]],
                                    device uint*                 ind_gu   [[buffer(6)]],
                                    device uint*                 ind_dn   [[buffer(7)]],
                                    device uint*                 inv      [[buffer(8)]],
                                    constant Qw4DqMoeNaxParams&  p        [[buffer(9)]],
                                    uint                         tid      [[thread_index_in_threadgroup]],
                                    uint                         sg       [[simdgroup_index_in_threadgroup]],
                                    uint                         lane     [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[1024];
    threadgroup uint sg_tot[32u * QW4_DQ_P6O_SCAN_NV];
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
    const bool grouped = (p.bucket & QW4_DQ_P6O_GRID_GROUPED) != 0u;
    const bool dense32 = (p.bucket & QW4_DQ_P6O_GU_DENSE32) != 0u;
    const uint e = tid;
    uint ce = 0u, bgu = 2u, bdn = 2u;  // bucket 2 = none (INT2 / other widths never get NAX tiles)
    if (e < E) {
        ce = atomic_load_explicit(&hist[e], memory_order_relaxed);
        const uint bg = refs[e].bits_gu, bd = refs[e].bits_dn;
        bgu = bg == 8u ? 0u : (bg == 4u ? 1u : 2u);
        bdn = bd == 8u ? 0u : (bd == 4u ? 1u : 2u);
    }
    const bool gu32 = dense32 && ce >= QW4_DQ_P6O_DENSE32_MIN;
    const uint ngu = gu32 ? 0u : (ce + QW4_DQ_NAX_GU_BM_16 - 1u) / QW4_DQ_NAX_GU_BM_16;
    const uint ngu32 = gu32 ? (ce + QW4_DQ_NAX_BM - 1u) / QW4_DQ_NAX_BM : 0u;
    const uint ndn = (ce + QW4_DQ_NAX_DN_BM - 1u) / QW4_DQ_NAX_DN_BM;
    uint v[QW4_DQ_P6O_SCAN_NV] = {ce,
                                  bgu == 0u ? ngu : 0u,
                                  bgu == 1u ? ngu : 0u,
                                  bdn == 0u ? ndn : 0u,
                                  bdn == 1u ? ndn : 0u,
                                  bgu == 0u ? ngu32 : 0u,
                                  bgu == 1u ? ngu32 : 0u};
    uint ex[QW4_DQ_P6O_SCAN_NV];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < QW4_DQ_P6O_SCAN_NV; ++i) {
        ex[i] = simd_prefix_exclusive_sum(v[i]);
        if (lane == 31u) {
            sg_tot[sg * QW4_DQ_P6O_SCAN_NV + i] = ex[i] + v[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot[QW4_DQ_P6O_SCAN_NV] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint s = 0u; s < 32u; ++s) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < QW4_DQ_P6O_SCAN_NV; ++i) {
            const uint x = sg_tot[s * QW4_DQ_P6O_SCAN_NV + i];
            ex[i] += s < sg ? x : 0u;
            tot[i] += x;
        }
    }
    if (e < E) {
        offsets[e] = ex[0];
        counts[e] = ce;
    }
    const uint gcap = qw4_dq_p6o_cap(p.bucket, QW4_DQ_P6O_GU_CAP_SHIFT, QW4_DQ_P6O_GU_CAP_DEFAULT);
    const uint dcap = qw4_dq_p6o_cap(p.bucket, QW4_DQ_P6O_DN_CAP_SHIFT, QW4_DQ_P6O_DN_CAP_DEFAULT);
    if (ce != 0u && bgu < 2u) {
        if (gu32) {
            qw4_dq_p6o_emit(tiles_gu + (2u + bgu) * p.max_tiles, p.max_tiles, ex[5u + bgu], e, ex[0], ce,
                            QW4_DQ_NAX_BM, gcap, false);
        } else {
            qw4_dq_p6o_emit(tiles_gu + bgu * p.max_tiles, p.max_tiles, ex[1u + bgu], e, ex[0], ce,
                            QW4_DQ_NAX_GU_BM_16, gcap, (p.bucket & QW4_DQ_P6O_GLOBAL_GU) != 0u);
        }
    }
    if (ce != 0u && bdn < 2u) {
        qw4_dq_p6o_emit(tiles_dn + bdn * p.max_tiles, p.max_tiles, ex[3u + bdn], e, ex[0], ce, QW4_DQ_NAX_DN_BM, dcap,
                        (p.bucket & QW4_DQ_P6O_GLOBAL_DN) != 0u);
    }
    if (tid == 0u) {
        offsets[E] = tot[0];
        const uint nbg = p.d_ff / QW4_DQ_NAX_GU_BN;
        const uint nbd = p.d_model / QW4_DQ_NAX_DN_BN_128;
        for (uint b = 0u; b < 2u; ++b) {
            const uint kg = min(tot[1u + b], p.max_tiles);
            const uint kd = min(tot[3u + b], p.max_tiles);
            ind_gu[b * 3u + 0u] = grouped ? kg * nbg : kg;
            ind_gu[b * 3u + 1u] = grouped ? 1u : nbg;
            ind_gu[b * 3u + 2u] = 1u;
            ind_dn[b * 3u + 0u] = grouped ? kd * nbd : kd;
            ind_dn[b * 3u + 1u] = grouped ? 1u : nbd;
            ind_dn[b * 3u + 2u] = 1u;
            if (dense32) {
                ind_gu[(2u + b) * 3u + 0u] = min(tot[5u + b], p.max_tiles);
                ind_gu[(2u + b) * 3u + 1u] = nbg;
                ind_gu[(2u + b) * 3u + 2u] = 1u;
            }
        }
    }
}

// Bucket (P6O): ABI / outputs of qw4_dq_moe_nax_bucket (stable (expert, a) order; bitwise identical sorted / inv).
// Grid n_experts x 256; every thread owns 8 consecutive assignments per step (2048 ids per barrier pair).
// Buffers: 0 ids | 1 offsets | 2 counts | 3 sorted U32 [n_assign] | 4 inv U32 [n_assign] | 5 params
#define QW4_DQ_P6O_BK_PER 8u
kernel void qw4_dq_moe_nax_bucket_p6o(device const int*           ids     [[buffer(0)]],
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
    for (uint a0 = 0u; a0 < p.n_assign && run < ce; a0 += 256u * QW4_DQ_P6O_BK_PER) {
        const uint ab = a0 + tid * QW4_DQ_P6O_BK_PER;
        uint mask = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < QW4_DQ_P6O_BK_PER; ++j) {
            const uint a = ab + j;
            mask |= (a < p.n_assign && ids[a] == int(e)) ? (1u << j) : 0u;
        }
        const uint m = popcount(mask);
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
        uint pos = base + run + before + ex;
        while (mask != 0u) {
            const uint j = ctz(mask);
            mask &= mask - 1u;
            sorted[pos] = ab + j;
            inv[ab + j] = pos;
            ++pos;
        }
        run += total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// L (1-D threadgroup index) -> tile entry + n-block (see the P6O header). Returns z = 0 for an out-of-range n-block.
static inline uint4 qw4_dq_p6o_tile(device const uint4* tiles, uint L, uint ntg, uint NB, thread uint& nb) {
    const uint ta = L / NB;
    const uint4 t0 = tiles[ta];
    uint f = 0u;
    uint c = ntg / NB;
    if (t0.w != QW4_DQ_P6O_W_GLOBAL) {
        f = t0.w & QW4_DQ_P6O_FIRST_MASK;
        c = t0.w >> QW4_DQ_P6O_CNT_SHIFT;
    }
    c = max(c, 1u);
    const uint loc = L - f * NB;
    nb = loc / c;
    const uint ti = f + (loc - nb * c);
    uint4 t = ti == ta ? t0 : tiles[ti];
    if (nb >= NB) {
        t.z = 0u;
    }
    return t;
}

// gate_up (P6O): the P6K BM 16 zero-copy gather tile (qw4_dq_nax_gu_gather_bm16_tile, 13 KiB TG) on the grouped-N
// traversal, bitwise identical to qw4_dq_moe_nax_gate_up_gather_bm16_{i8,i4}.
// Buffers: 0 refs | 1 xt BF16 x~ [tokens, p.x_stride] (16-B aligned rows) | 2 tiles (bucket sub-list of scan_p6o)
//          | 3 sorted U32 [n_assign] | 4 hs BF16 [n_assign, d_ff] | 5 sign_bits | 6 Qw4DqMoeNaxParams
// Indirect grid ind_gu[bucket] = (n_tiles * d_ff / 128, 1, 1) x 128 threads: REQUIRES scan_p6o with
// QW4_DQ_P6O_GRID_GROUPED (tile.w = group descriptor + 1-D grids). The legacy scans write w = 0, which leaves most
// (tile, n-block) pairs unprocessed.
#define QW4_DQ_MOE_NAX_P6O_GU_KERNEL(SUF, TB, BITS)                                                                 \
    kernel void qw4_dq_moe_nax_gate_up_gather_bm16_p6o_##SUF(                                                   \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const ushort* xt [[buffer(1)]],                     \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device ushort* hs [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],                                \
        constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint tgl [[threadgroup_position_in_grid]],                     \
        uint ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {                             \
        threadgroup ushort4 st_h4[QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 4u)];                                   \
        threadgroup uint4 st_x16[2u * QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 8u)];                               \
        threadgroup float4 tg_s01_4[2u * (QW4_DQ_NAX_GU_BN / 4u)];                                                  \
        threadgroup float* tg_s01 = reinterpret_cast<threadgroup float*>(tg_s01_4);                                 \
        uint nb = 0u;                                                                                               \
        const uint4 t = qw4_dq_p6o_tile(tiles, tgl, ntg, p.d_ff / QW4_DQ_NAX_GU_BN, nb);                            \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts) {                                                 \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (ref.bits_gu != BITS || ref.group_gu != 128u) {                                                          \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_GU_BM_16), p.n_assign - t.y);                                    \
        qw4_dq_nax_gu_gather_bm16_tile<TB>(ref, xt, sorted, hs, sign_bits, p, t.y, mrows, nb * QW4_DQ_NAX_GU_BN,    \
                                           tid, reinterpret_cast<threadgroup ushort*>(st_h4), st_x16, tg_s01,       \
                                           tg_s01 + QW4_DQ_NAX_GU_BN);                                              \
    }

QW4_DQ_MOE_NAX_P6O_GU_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6O_GU_KERNEL(i4, int4b_format, 4u)
#undef QW4_DQ_MOE_NAX_P6O_GU_KERNEL

// down (P6O): the P6M BM 32 x BN 128 tile (qw4_dq_p6m_dn32_tile, 4.1 KiB TG, bitwise identical to
// qw4_dq_moe_nax_down_p6m_bm32_bn128_{i8,i4}) on the grouped-N traversal.
// Buffers: 0 refs | 1 hs BF16 [n_assign, d_ff] | 2 tiles (bucket sub-list of scan_p6o) | 3 sorted | 4 w BF16 [n_assign]
//          | 5 y_sorted BF16 [n_assign, d_model] | 6 Qw4DqMoeNaxParams
// Indirect grid ind_dn[bucket] = (n_tiles * d_model / 128, 1, 1) x 128 threads.
#define QW4_DQ_MOE_NAX_P6O_DN_KERNEL(SUF, TB, BITS)                                                                 \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void qw4_dq_moe_nax_down_bm32_bn128_p6o_##SUF(                                                           \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const bfloat* hs [[buffer(1)]],                     \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device const ushort* wts [[buffer(4)]], device ushort* ys [[buffer(5)]],                                    \
        constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint tgl [[threadgroup_position_in_grid]],                     \
        uint ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {                             \
        threadgroup float tg_wt[QW4_DQ_NAX_DN_BM];                                                                  \
        threadgroup float4 tg_s4[QW4_DQ_P6M_DN_TAB_KG * QW4_DQ_NAX_DN_BN_128 / 4u];                                \
        threadgroup float* tg_s = reinterpret_cast<threadgroup float*>(tg_s4);                                      \
        uint nb = 0u;                                                                                               \
        const uint4 t = qw4_dq_p6o_tile(tiles, tgl, ntg, p.d_model / QW4_DQ_NAX_DN_BN_128, nb);                     \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts) {                                                 \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (ref.bits_dn != BITS || ref.group_dn != 128u) {                                                          \
            return;                                                                                                 \
        }                                                                                                           \
        const uint n0 = nb * QW4_DQ_NAX_DN_BN_128;                                                                  \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_DN_BM), p.n_assign - t.y);                                       \
        if (t.y + QW4_DQ_NAX_DN_BM <= p.n_assign) {                                                                 \
            qw4_dq_p6m_dn32_tile<TB, true>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tg_s);          \
        } else {                                                                                                    \
            qw4_dq_p6m_dn32_tile<TB, false>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tg_s);         \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_P6O_DN_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6O_DN_KERNEL(i4, int4b_format, 4u)
#undef QW4_DQ_MOE_NAX_P6O_DN_KERNEL

// =========================================================================================================
// Phase P (P6P): routed-MoE NAX prefill scale tables + compile-time K-group counts (DYNAMO_NO_P6P_MOE_NAX=1 reverts).
// Additive: every kernel above is untouched. Same ABIs / tiles / 2-D indirect grids as the production kernels
// qw4_dq_moe_nax_gate_up_gather_bm16_{i8,i4} / qw4_dq_moe_nax_down_p6m_bm32_bn128_{i8,i4}.
// The tile's 128 output rows own ONE contiguous [128, KG] block of the scale tensor; it is staged ONCE per (tile, pass)
// as RAW fp16 / bf16 bits with row-coalesced uint4 (KG % 8 == 0) / ushort4 (KG % 4 == 0) block loads (.dynamo tensors
// are 128-B aligned; the block starts at n0 * KG * 2 B with n0 % 128 == 0; other KG: scalar loads) into a transposed
// [KG][128] ushort table, so the K loop has no scale global load / per-step scale barrier work. The scale format is
// per expert (threadgroup-uniform) and selected ONCE as a template parameter; the float4-hoisted decode at use is
// exact (== dq_nax_scale). Same NAX descriptors and the same FMA chain (K-groups ascending) => 0-bit == production.
// Measured (test_qwen4_dynamoq --p6p-moe-nax-bench, E=256 K=8 D=2048 I=512, T=512..4096, all-FP16 / all-BF16 scales,
// paired ABBA vs production): gate_up 1.017x..1.059x, down 1.002x..1.044x, full routed MoE 1.009x..1.042x.
// Measured losers (removed): gate_up p0+p1 table (0.994x..1.015x), table aliased onto st_h with the gate accumulator
// kept in registers (13 KiB TG; 0.976x..1.009x), gate_up p0+p1 + KG 16 (1.005x..1.039x, < p0 + KG 16), down table
// without KG 4 (0.992x..1.019x), down p0 + KG 4 (0.996x..1.019x), P6O dense BM 32 gate_up (0.903x..0.989x).
// =========================================================================================================
#define QW4_DQ_P6P_GU_TAB_KG 16u  // gate_up: d_model / 128 <= 16 => raw [16][128] table (4 KiB)
#define QW4_DQ_P6P_DN_TAB_KG 8u   // down   : d_ff / 128 <= 8   => raw [8][128] table (2 KiB)

template <bool BF>
static inline float4 qw4_dq_p6p_sc4(ushort4 raw) {
    if (BF) {
        return as_type<float4>(uint4(raw) << 16u);
    }
    return float4(as_type<half4>(raw));
}

template <bool BF>
static inline float qw4_dq_p6p_sc(ushort raw) {
    return BF ? as_type<float>(uint(raw) << 16u) : float(as_type<half>(raw));
}

// tbl[kg * 128 + c] = s[c * KG + kg], c < 128, kg < KG (128 threads; the caller barriers before use).
static inline void qw4_dq_p6p_stage_tab(threadgroup ushort* tbl, device const ushort* s, uint KG, uint tid) {
    if ((KG & 7u) == 0u) {
        const uint qpr = KG >> 3u;  // uint4 per row
        for (uint q = tid; q < 16u * KG; q += 128u) {
            const uint4 v = reinterpret_cast<device const uint4*>(s)[q];
            const uint c = q / qpr;
            threadgroup ushort* d = tbl + (q - c * qpr) * 8u * 128u + c;
            d[0u * 128u] = ushort(v.x);
            d[1u * 128u] = ushort(v.x >> 16u);
            d[2u * 128u] = ushort(v.y);
            d[3u * 128u] = ushort(v.y >> 16u);
            d[4u * 128u] = ushort(v.z);
            d[5u * 128u] = ushort(v.z >> 16u);
            d[6u * 128u] = ushort(v.w);
            d[7u * 128u] = ushort(v.w >> 16u);
        }
    } else if ((KG & 3u) == 0u) {
        const uint qpr = KG >> 2u;  // ushort4 per row
        for (uint q = tid; q < 32u * KG; q += 128u) {
            const ushort4 v = reinterpret_cast<device const ushort4*>(s)[q];
            const uint c = q / qpr;
            threadgroup ushort* d = tbl + (q - c * qpr) * 4u * 128u + c;
            d[0u * 128u] = v.x;
            d[1u * 128u] = v.y;
            d[2u * 128u] = v.z;
            d[3u * 128u] = v.w;
        }
    } else {
        for (uint i = tid; i < 128u * KG; i += 128u) {
            const uint c = i / KG;
            tbl[(i - c * KG) * 128u + c] = s[i];
        }
    }
}

// acc = fma(part, s[n], acc) (s = raw table row of ONE K-group) == qw4_dq_p6m_acc1 bit for bit.
template <bool BF, uint CAP, typename CT>
static inline void qw4_dq_p6p_acc1(thread const CT& part, thread CT& acc, bool hoist4, uint col_lo, uint col_hi,
                                   threadgroup const ushort* s) {
    if (hoist4) {
        const float4 slo = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s + col_lo));
        const float4 shi = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s + col_hi));
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
            const float sc = ((i & 8u) == 0u) ? slo[i & 3u] : shi[i & 3u];
            acc[i] = fma(part[i], sc, acc[i]);
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = fma(part[i], qw4_dq_p6p_sc<BF>(s[uint(acc.get_multidimensional_index(i)[0])]), acc[i]);
            }
        }
    }
}

// acc = fma(p1, s1[n], fma(p0, s0[n], acc)) == qw4_dq_p6m_acc2 bit for bit.
template <bool BF, uint CAP, typename CT>
static inline void qw4_dq_p6p_acc2(thread const CT& p0, thread const CT& p1, thread CT& acc, bool hoist4, uint col_lo,
                                   uint col_hi, threadgroup const ushort* s0, threadgroup const ushort* s1) {
    if (hoist4) {
        const float4 s0l = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s0 + col_lo));
        const float4 s0h = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s0 + col_hi));
        const float4 s1l = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s1 + col_lo));
        const float4 s1h = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s1 + col_hi));
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
            const float sc0 = ((i & 8u) == 0u) ? s0l[i & 3u] : s0h[i & 3u];
            const float sc1 = ((i & 8u) == 0u) ? s1l[i & 3u] : s1h[i & 3u];
            acc[i] = fma(p1[i], sc1, fma(p0[i], sc0, acc[i]));
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                acc[i] = fma(p1[i], qw4_dq_p6p_sc<BF>(s1[cn]), fma(p0[i], qw4_dq_p6p_sc<BF>(s0[cn]), acc[i]));
            }
        }
    }
}

// gate_up BM 16 x BN 128 (P6P): qw4_dq_nax_gu_gather_bm16_tile with the per-pass raw scale table (KG <= 16) and ONE
// partial tensor (p0-only: the two staged K-groups run back to back on p0, each followed by its FMA pass; same chain).
// KGC != 0 = compile-time KG (d_model == 128 * KGC). TG = st_h 4 KiB + st_x16 8 KiB + table 4 KiB = 16 KiB
// (2 threadgroups / 32 KiB, as P6K). The table is (re)staged at g == 0 of each pass, after the pass-boundary barrier.
template <typename TB, bool BF, uint KGC>
static inline void qw4_dq_p6p_gu16_tile(device const Qw4DqExpertRef& ref, device const ushort* xt,
                                        device const uint* sorted, device ushort* hs, device const uint* sign_bits,
                                        constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                        threadgroup ushort* st_h, threadgroup uint4* st_x16, threadgroup ushort* tbl) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_GU_BM_16);
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    constexpr uint CAP = 16u;
    const uint K = KGC != 0u ? KGC * 128u : p.d_model;
    const uint KG = KGC != 0u ? KGC : K / 128u;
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
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), float>();
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = qw4_dq_p6m_hoist4<CAP>(acc, col_lo, col_hi);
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
            if (g == 0u) {  // WAR vs the previous pass's table reads: covered by the barrier above
                qw4_dq_p6p_stage_tab(tbl, ws + ulong(n0) * ulong(KG), KG, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const ushort* s0 = tbl + g * 128u;
            auto tb0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(sA_0, tb0, p0);
            qw4_dq_p6p_acc1<BF, CAP>(p0, acc, hoist4, col_lo, col_hi, s0);
            if (two) {
                auto tb1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
                op.run(sA_1, tb1, p0);
                qw4_dq_p6p_acc1<BF, CAP>(p0, acc, hoist4, col_lo, col_hi, s0 + 128u);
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

// d_model == 2048 (Qwen4-35B) runs the compile-time KGC = 16 body; KG > 16 keeps the production per-step scale path
// (its FP32 scale pair is carved from the front of the table storage).
template <typename TB>
static inline void qw4_dq_p6p_gu16_run(device const Qw4DqExpertRef& ref, device const ushort* xt,
                                       device const uint* sorted, device ushort* hs, device const uint* sign_bits,
                                       constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                       threadgroup ushort* st_h, threadgroup uint4* st_x16, threadgroup uint4* tbq) {
    threadgroup ushort* tbl = reinterpret_cast<threadgroup ushort*>(tbq);
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;
    if (p.d_model / 128u > QW4_DQ_P6P_GU_TAB_KG) {
        threadgroup float* s01 = reinterpret_cast<threadgroup float*>(tbq);
        qw4_dq_nax_gu_gather_bm16_tile<TB>(ref, xt, sorted, hs, sign_bits, p, row0, mrows, n0, tid, st_h, st_x16, s01,
                                           s01 + QW4_DQ_NAX_GU_BN);
    } else if (p.d_model == 2048u) {
        if (bf) {
            qw4_dq_p6p_gu16_tile<TB, true, 16u>(ref, xt, sorted, hs, sign_bits, p, row0, mrows, n0, tid, st_h, st_x16,
                                                tbl);
        } else {
            qw4_dq_p6p_gu16_tile<TB, false, 16u>(ref, xt, sorted, hs, sign_bits, p, row0, mrows, n0, tid, st_h,
                                                 st_x16, tbl);
        }
    } else if (bf) {
        qw4_dq_p6p_gu16_tile<TB, true, 0u>(ref, xt, sorted, hs, sign_bits, p, row0, mrows, n0, tid, st_h, st_x16, tbl);
    } else {
        qw4_dq_p6p_gu16_tile<TB, false, 0u>(ref, xt, sorted, hs, sign_bits, p, row0, mrows, n0, tid, st_h, st_x16, tbl);
    }
}

// gate_up (P6P). ABI / grid of qw4_dq_moe_nax_gate_up_gather_bm16_{i8,i4}:
// Buffers: 0 refs | 1 xt BF16 x~ [tokens, p.x_stride] (16-B aligned rows) | 2 tiles (bucket sub-list, BM 16)
//          | 3 sorted U32 [n_assign] | 4 hs BF16 [n_assign, d_ff] | 5 sign_bits | 6 Qw4DqMoeNaxParams
// Indirect grid ind_gu[bucket] = (n_tiles, d_ff / 128, 1) x 128 threads.
#define QW4_DQ_MOE_NAX_P6P_GU_KERNEL(SUF, TB, BITS)                                                                 \
    kernel void qw4_dq_moe_nax_gate_up_gather_bm16_p6p_##SUF(                                                       \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const ushort* xt [[buffer(1)]],                     \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device ushort* hs [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],                                \
        constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                                                 \
        threadgroup ushort4 st_h4[QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 4u)];                                   \
        threadgroup uint4 st_x16[2u * QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 8u)];                               \
        threadgroup uint4 tbq[QW4_DQ_P6P_GU_TAB_KG * QW4_DQ_NAX_GU_BN / 8u];                                        \
        const uint4 t = tiles[tg.x];                                                                                \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (t.z == 0u || t.y >= p.n_assign || ref.bits_gu != BITS || ref.group_gu != 128u) {                       \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_GU_BM_16), p.n_assign - t.y);                                    \
        qw4_dq_p6p_gu16_run<TB>(ref, xt, sorted, hs, sign_bits, p, t.y, mrows, tg.y * QW4_DQ_NAX_GU_BN, tid,         \
                                reinterpret_cast<threadgroup ushort*>(st_h4), st_x16, tbq);                         \
    }

QW4_DQ_MOE_NAX_P6P_GU_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6P_GU_KERNEL(i4, int4b_format, 4u)
#undef QW4_DQ_MOE_NAX_P6P_GU_KERNEL

// down BM 32 x BN 128 (P6P): qw4_dq_p6m_dn32_tile with the raw table (KG <= 8: one coalesced block load of the
// [128, KG] scale rows, no FP32 decode while staging, 2 KiB instead of 4 KiB), the format as a template parameter and
// KGC != 0 = compile-time KG (d_ff == 128 * KGC). p0 + p1 pairs (same chain as P6M).
template <typename TB, bool FULL, bool BF, uint KGC>
static inline void qw4_dq_p6p_dn32_tile(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                        device const uint* sorted, device const ushort* wts, device ushort* ys,
                                        constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                        threadgroup float* tg_wt, threadgroup ushort* tbl) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = 32;
    constexpr int BN = int(QW4_DQ_NAX_DN_BN_128);
    constexpr uint CAP = 32u;
    const uint K = KGC != 0u ? KGC * 128u : p.d_ff;
    const uint D = p.d_model;
    const uint KG = KGC != 0u ? KGC : K / 128u;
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
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = qw4_dq_p6m_hoist4<CAP>(acc, col_lo, col_hi);
    qw4_dq_p6p_stage_tab(tbl, ref.down_s + ulong(n0) * ulong(KG), KG, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tg_wt + the scale table
    for (uint g = 0u; g < KG; g += 2u) {
        threadgroup const ushort* s0 = tbl + g * QW4_DQ_NAX_DN_BN_128;
        auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
        auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
        op.run(tA0, tB0, p0);
        if (g + 1u < KG) {
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA1, tB1, p1);
            qw4_dq_p6p_acc2<BF, CAP>(p0, p1, acc, hoist4, col_lo, col_hi, s0, s0 + QW4_DQ_NAX_DN_BN_128);
        } else {
            qw4_dq_p6p_acc1<BF, CAP>(p0, acc, hoist4, col_lo, col_hi, s0);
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

template <typename TB, bool FULL, bool BF>
static inline void qw4_dq_p6p_dn32_kg(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                      device const uint* sorted, device const ushort* wts, device ushort* ys,
                                      constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                      threadgroup float* tg_wt, threadgroup ushort* tbl) {
    if (p.d_ff == 512u) {  // Qwen4-35B I = 512: compile-time KG = 4
        qw4_dq_p6p_dn32_tile<TB, FULL, BF, 4u>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
    } else {
        qw4_dq_p6p_dn32_tile<TB, FULL, BF, 0u>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
    }
}

// KG > 8 keeps the production P6M per-step path (it then uses only FP32 tg_s[0 .. 256) = 1 KiB of the table storage).
template <typename TB>
static inline void qw4_dq_p6p_dn32_run(device const Qw4DqExpertRef& ref, device const bfloat* hs,
                                       device const uint* sorted, device const ushort* wts, device ushort* ys,
                                       constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                       threadgroup float* tg_wt, threadgroup uint4* tbq) {
    const bool full = row0 + QW4_DQ_NAX_DN_BM <= p.n_assign;
    threadgroup ushort* tbl = reinterpret_cast<threadgroup ushort*>(tbq);
    if (p.d_ff / 128u > QW4_DQ_P6P_DN_TAB_KG) {
        threadgroup float* tgs = reinterpret_cast<threadgroup float*>(tbq);
        if (full) {
            qw4_dq_p6m_dn32_tile<TB, true>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tgs);
        } else {
            qw4_dq_p6m_dn32_tile<TB, false>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tgs);
        }
    } else if ((ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u) {
        if (full) {
            qw4_dq_p6p_dn32_kg<TB, true, true>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
        } else {
            qw4_dq_p6p_dn32_kg<TB, false, true>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
        }
    } else {
        if (full) {
            qw4_dq_p6p_dn32_kg<TB, true, false>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
        } else {
            qw4_dq_p6p_dn32_kg<TB, false, false>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
        }
    }
}

// down (P6P). ABI / grid of qw4_dq_moe_nax_down_p6m_bm32_bn128_{i8,i4}:
// Buffers: 0 refs | 1 hs BF16 [n_assign, d_ff] | 2 tiles (bucket sub-list, BM 32) | 3 sorted | 4 w BF16 [n_assign]
//          | 5 y_sorted BF16 [n_assign, d_model] | 6 Qw4DqMoeNaxParams
// Indirect grid ind_dn[bucket] = (n_tiles, d_model / 128, 1) x 128 threads. TG: tg_wt 128 B + table 2 KiB.
#define QW4_DQ_MOE_NAX_P6P_DN_KERNEL(SUF, TB, BITS)                                                                 \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void qw4_dq_moe_nax_down_bm32_bn128_p6p_##SUF(                                                           \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const bfloat* hs [[buffer(1)]],                     \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device const ushort* wts [[buffer(4)]], device ushort* ys [[buffer(5)]],                                    \
        constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                                                 \
        threadgroup float tg_wt[QW4_DQ_NAX_DN_BM];                                                                  \
        threadgroup uint4 tbq[QW4_DQ_P6P_DN_TAB_KG * QW4_DQ_NAX_DN_BN_128 / 8u];                                   \
        const uint4 t = tiles[tg.x];                                                                                \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts) {                                                 \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        const uint n0 = tg.y * QW4_DQ_NAX_DN_BN_128;                                                                \
        if (n0 + QW4_DQ_NAX_DN_BN_128 > p.d_model || ref.bits_dn != BITS || ref.group_dn != 128u) {                 \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_DN_BM), p.n_assign - t.y);                                       \
        qw4_dq_p6p_dn32_run<TB>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tbq);                      \
    }

QW4_DQ_MOE_NAX_P6P_DN_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6P_DN_KERNEL(i4, int4b_format, 4u)
#undef QW4_DQ_MOE_NAX_P6P_DN_KERNEL

// =========================================================================================================
// Phase Q (P6Q): native A8 routed-MoE NAX prefill. Additive: every kernel above is untouched.
//
// A8 (int8_t x {int8_t, int4b_format} -> int32 per K-group; rollback DYNAMO_NO_P6Q_A8_MOE_NAX=1; caller opt-in via
// DqMoeNaxArgs::a8). FAST / lossy, never rows-exact. Measured (E=256 K=8 D=2048 I=512, Gaussian WHT-like x~):
// 1.157x geomean vs BF16 P6P (1.033x..1.256x, T=512..4096, fleetq #18938) but rel L2 1.24e-2 vs BF16 NAX — does NOT
// meet the 1e-2 target (two per-128 absmax int8 stages; x~ quant alone costs ~1.05e-2 on h~).
//   qw4_dq_moe_nax_gate_up_gather_bm16_a8_{i8,i4}: P6P BM 16 x BN 128 gate_up on the gathered int8 x_q rows with the
//       per-(row, K-group) x_sx scales: acc += (x_sx[m, g] * s[n, g]) * float(int32_part_g), g ascending (the dense
//       dyn_dq_gemm_nax_a8 epilogue), then h = rA(rA(silu(rA(g))) * rA(u)) (as BF16), h~ = H_128(σ_dn ⊙ h) in registers
//       and the dynamic per-row 128-group quant of dyn_dq_wht128_i8s_prefill: hs_sx = max|h~| / 127,
//       hs_q = clamp(rne(h~ / hs_sx), -127, 127) (0 when hs_sx == 0). One tile n-block == one WHT block == one group.
//   qw4_dq_moe_nax_down_bm32_bn128_a8_{i8,i4}: P6P BM 32 x BN 128 down on device int8 hs_q rows (sorted order) with the
//       staged hs_sx row scales; y_sorted = rA(rA(acc) * w) as every other down tile.
//   Same tiles / 2-D indirect grids / raw [KG][128] scale tables + compile-time KG = 16 (gate_up, d_model = 2048) /
//   KG = 4 (down, d_ff = 512) as P6P. Row scales are hoisted per thread when the cooperative tensor's rows depend
//   only on element bits 2 / 4 (verified per thread, exact per-element fallback otherwise).
//
// Reverted losers (do not retry), paired ABBA E=256 K=8 D=2048 I=512:
//   * a8h (int8 x gate_up -> BF16 h~ -> BF16 P6P down): rel L2 1.085e-2..1.096e-2 (still > 1e-2) at 1.083x geomean
//     (1.009x..1.133x, #18932) — dominated by full A8.
//   * Plan-free fast-verify MoE qw4_dq_moe_verify_p6q_{gu,dn}_{i8,i4} (expert-coalesced BM 16 NAX, no scan / bucket,
//     0-bit == scan_p6o + P6P route) vs moe_str (gu_p6p_i4 | wht128 | dc_p6p / down_combine) R = 5..16 on a quiet GPU:
//     0.831x geomean (#18938) / 0.962x (#18941); DynamoQ (dn i8) 0.68x..0.94x at every R, DQ-Q4 (dn i4) 0.83x..1.15x
//     (sign flips run to run at R >= 10). moe_str streams at 415..478 GB/s of unique-expert bytes (R = 5..8).
//     Earlier 1.09x..1.12x geomeans (#18920 / #18932) were measured behind concurrent GPU jobs that slowed moe_str.
//   * Hybrid qw4_dq_moe_verify_p6q_gu_ht (NAX gate_up -> pair-order FP32 ht, moe_str down unchanged): 0.888x (#18938)
//     / 0.966x (#18941) geomean.
// =========================================================================================================

// Rows of a CAP-element cooperative tensor, verified per thread: row(i) == rt[((i >> 2) & 1) | ((i >> 3) & 2)].
template <uint CAP, typename CT>
static inline bool qw4_dq_p6q_rows(thread const CT& ct, thread uint* rt) {
    rt[0] = 0u;
    rt[1] = 0u;
    rt[2] = 0u;
    rt[3] = 0u;
    if (ct.get_capacity() != CAP) {
        return false;
    }
    rt[0] = uint(ct.get_multidimensional_index(uint16_t(0))[1]);
    rt[1] = uint(ct.get_multidimensional_index(uint16_t(4))[1]);
    if (CAP >= 32u) {
        rt[2] = uint(ct.get_multidimensional_index(uint16_t(16))[1]);
        rt[3] = uint(ct.get_multidimensional_index(uint16_t(20))[1]);
    }
    bool ok = true;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
        if (!ct.is_valid_element(i) ||
            uint(ct.get_multidimensional_index(i)[1]) != rt[((i >> 2) & 1u) | ((i >> 3) & 2u)]) {
            ok = false;
        }
    }
    return ok;
}

// A8 epilogue of ONE K-group g: acc[i] = fma(x_sx[m, g] * s_w[n, g], float(part[i]), acc[i]) (dense A8 order).
// s = raw scale table row of K-group g; sx = staged FP32 row scales [rows][sxs].
template <bool BF, uint CAP, typename PT>
static inline void qw4_dq_p6q_a8_acc(thread const PT& part, thread float* acc, bool fast, uint col_lo, uint col_hi,
                                     thread const uint* rt, threadgroup const ushort* s, threadgroup const float* sx,
                                     uint sxs, uint g) {
    if (fast) {
        const float4 slo = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s + col_lo));
        const float4 shi = qw4_dq_p6p_sc4<BF>(*reinterpret_cast<threadgroup const ushort4*>(s + col_hi));
        float xr[4];
        xr[0] = sx[rt[0] * sxs + g];
        xr[1] = sx[rt[1] * sxs + g];
        xr[2] = CAP >= 32u ? sx[rt[2] * sxs + g] : 0.0f;
        xr[3] = CAP >= 32u ? sx[rt[3] * sxs + g] : 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
            const float sw = ((i & 8u) == 0u) ? slo[i & 3u] : shi[i & 3u];
            acc[i] = fma(xr[((i >> 2) & 1u) | ((i >> 3) & 2u)] * sw, float(part[i]), acc[i]);
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
            if (part.is_valid_element(i)) {
                const auto c = part.get_multidimensional_index(i);
                acc[i] = fma(sx[uint(c[1]) * sxs + g] * qw4_dq_p6p_sc<BF>(s[uint(c[0])]), float(part[i]), acc[i]);
            }
        }
    }
}

// h~ = H_128(σ_dn ⊙ h) of the 128-wide block (rows of st_h [BM, 128] BF16), RPS rows per simdgroup, then the dynamic
// int8 quant of dyn_dq_wht128_i8s_prefill -> hq INT8 [n_assign, d_ff], hsx FP32 [n_assign, d_ff / 128].
// Caller guarantees a threadgroup barrier between the last st_h write and this call.
template <uint RPS>
static inline void qw4_dq_p6q_wht_q8_store(device char* hq, device float* hsx, device const uint* sign_bits,
                                           constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                           threadgroup const ushort* st_h) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), n0 + 4u * lane);
    const uint nblk = p.d_ff / 128u;
    for (uint r0 = 0u; r0 < RPS; ++r0) {
        const uint r = sg * RPS + r0;
        if (r >= mrows) {
            break;  // simdgroup-uniform
        }
        const ushort4 a = *(reinterpret_cast<threadgroup const ushort4*>(st_h + r * QW4_DQ_NAX_GU_BN) + lane);
        float v[4];
        v[0] = dq_sign_apply(dq_bf16_to_f32(a.x), (sb >> 0u) & 1u);
        v[1] = dq_sign_apply(dq_bf16_to_f32(a.y), (sb >> 1u) & 1u);
        v[2] = dq_sign_apply(dq_bf16_to_f32(a.z), (sb >> 2u) & 1u);
        v[3] = dq_sign_apply(dq_bf16_to_f32(a.w), (sb >> 3u) & 1u);
        dyn_wht128_sg<false>(v, lane);
        const float amax = simd_max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
        const float s = amax / 127.0f;
        char o[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            o[i] = s > 0.0f ? char(clamp(rint(v[i] / s), -127.0f, 127.0f)) : char(0);
        }
        *reinterpret_cast<device char4*>(hq + ulong(row0 + r) * ulong(p.d_ff) + n0 + 4u * lane) =
            char4(o[0], o[1], o[2], o[3]);
        if (lane == 0u) {
            hsx[ulong(row0 + r) * ulong(nblk) + n0 / 128u] = s;
        }
    }
}

// A8 gate_up BM 16 x BN 128. x_q INT8 [tokens, p.x_stride] (16-B aligned rows), x_sx FP32 [tokens, d_model / 128].
// TG = st_h 4 KiB + st_x8 4 KiB (two int8 K-groups) + raw table 4 KiB + tsx 1 KiB = 13 KiB. KGC != 0 = compile-time KG.
template <typename TB, bool BF, uint KGC>
static inline void qw4_dq_p6q_gu16_a8_tile(device const Qw4DqExpertRef& ref, device const char* xq,
                                           device const float* xsx, device const uint* sorted, device char* hq,
                                           device float* hsx, device const uint* sign_bits,
                                           constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                           threadgroup ushort* st_h, threadgroup uint4* st_x8, threadgroup ushort* tbl,
                                           threadgroup float* tsx) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_GU_BM_16);
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    constexpr uint CAP = 16u;
    const uint K = KGC != 0u ? KGC * 128u : p.d_model;
    const uint KG = KGC != 0u ? KGC : K / 128u;
    // Staging map: thread -> 16-byte column c8 of row r (16 rows x 8 uint4 per int8 K-group).
    const uint c8 = tid & 7u;
    const uint r = tid >> 3u;
    bool rv = r < mrows && (row0 + r) < p.n_assign;
    uint tok = 0u;
    if (rv) {
        tok = sorted[row0 + r] / p.top_k;
        rv = tok < p.tokens;
    }
    const ulong rbase = ulong(tok) * ulong(p.x_stride);
    for (uint kg = c8; kg < KG; kg += 8u) {  // x_sx rows of the tile (0 for invalid rows, staged as int8 0 too)
        tsx[r * KG + kg] = rv ? xsx[ulong(tok) * ulong(KG) + kg] : 0.0f;
    }
    using TAT = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup int8_t*>(st_x8), dextents<int, 2>(GK, 2 * BM), array<int, 2>{1, GK});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA_0 = dq_nax_slice<GK, BM, true>(tA, 0, 0);
    auto sA_1 = dq_nax_slice<GK, BM, true>(tA, 0, BM);
    TBT tB0(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    auto sB_0 = dq_nax_slice<GK, BN, true>(tB0, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), int>();
    float acc[CAP];
    uint col_lo = 0u, col_hi = 0u;
    uint rt[4];
    const bool hc = qw4_dq_p6m_hoist4<CAP>(p0, col_lo, col_hi);
    const bool fast = qw4_dq_p6q_rows<CAP>(p0, rt) && hc;
    for (uint pass = 0u; pass < 2u; ++pass) {
        device const uchar* wq = pass == 0u ? ref.gate_q : ref.up_q;
        device const ushort* ws = pass == 0u ? ref.gate_s : ref.up_s;
        TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(wq)),
               dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < CAP; ++i) {
            acc[i] = 0.0f;
        }
        for (uint g = 0u; g < KG; g += 2u) {
            const bool two = g + 1u < KG;
            if (g > 0u || pass > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint4 v0 = uint4(0u), v1 = uint4(0u);
            if (rv) {
                device const char* src = xq + rbase + ulong(g) * 128ul + 16ul * c8;
                v0 = *reinterpret_cast<device const uint4*>(src);
                if (two) {
                    v1 = *reinterpret_cast<device const uint4*>(src + 128);
                }
            }
            st_x8[r * 8u + c8] = v0;
            st_x8[128u + r * 8u + c8] = v1;
            if (g == 0u) {  // WAR vs the previous pass's table reads: covered by the barrier above
                qw4_dq_p6p_stage_tab(tbl, ws + ulong(n0) * ulong(KG), KG, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tb0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
            op.run(sA_0, tb0, p0);
            qw4_dq_p6q_a8_acc<BF, CAP>(p0, acc, fast, col_lo, col_hi, rt, tbl + g * 128u, tsx, KG, g);
            if (two) {
                auto tb1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
                op.run(sA_1, tb1, p0);
                qw4_dq_p6q_a8_acc<BF, CAP>(p0, acc, fast, col_lo, col_hi, rt, tbl + (g + 1u) * 128u, tsx, KG, g + 1u);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
            if (p0.is_valid_element(i)) {
                const auto c = p0.get_multidimensional_index(i);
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
    qw4_dq_p6q_wht_q8_store<4u>(hq, hsx, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// gate_up A8. ABI of the P6P gate_up plus the two scale buffers (tiles / grid of scan_p6o / scan_p6k, BM 16):
// Buffers: 0 refs | 1 x_q INT8 [tokens, p.x_stride] | 2 tiles | 3 sorted | 4 hs_q INT8 [n_assign, d_ff] | 5 sign_bits
//          | 6 x_sx FP32 [tokens, d_model / 128] | 7 hs_sx FP32 [n_assign, d_ff / 128] | 8 Qw4DqMoeNaxParams
// Indirect grid ind_gu[bucket] = (n_tiles, d_ff / 128, 1) x 128 threads. d_model <= 2048 (host-gated).
#define QW4_DQ_MOE_NAX_P6Q_A8_GU_KERNEL(SUF, TB, BITS)                                                              \
    kernel void qw4_dq_moe_nax_gate_up_gather_bm16_a8_##SUF(                                                        \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const char* xq [[buffer(1)]],                       \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device char* hq [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],                                  \
        device const float* xsx [[buffer(6)]], device float* hsx [[buffer(7)]],                                     \
        constant Qw4DqMoeNaxParams& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                                                 \
        threadgroup ushort4 st_h4[QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 4u)];                                   \
        threadgroup uint4 st_x8[2u * QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 16u)];                               \
        threadgroup uint4 tbq[QW4_DQ_P6P_GU_TAB_KG * QW4_DQ_NAX_GU_BN / 8u];                                        \
        threadgroup float4 tsx4[QW4_DQ_NAX_GU_BM_16 * QW4_DQ_P6P_GU_TAB_KG / 4u];                                   \
        const uint4 t = tiles[tg.x];                                                                                \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts || p.d_model > 128u * QW4_DQ_P6P_GU_TAB_KG) {      \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (ref.bits_gu != BITS || ref.group_gu != 128u) {                                                          \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_GU_BM_16), p.n_assign - t.y);                                    \
        const uint n0 = tg.y * QW4_DQ_NAX_GU_BN;                                                                    \
        threadgroup ushort* st_h = reinterpret_cast<threadgroup ushort*>(st_h4);                                    \
        threadgroup ushort* tbl = reinterpret_cast<threadgroup ushort*>(tbq);                                       \
        threadgroup float* tsx = reinterpret_cast<threadgroup float*>(tsx4);                                        \
        const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;                                             \
        if (p.d_model == 2048u) {                                                                                   \
            if (bf) {                                                                                               \
                qw4_dq_p6q_gu16_a8_tile<TB, true, 16u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y, mrows, n0, \
                                                       tid, st_h, st_x8, tbl, tsx);                                 \
            } else {                                                                                                \
                qw4_dq_p6q_gu16_a8_tile<TB, false, 16u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y, mrows,    \
                                                        n0, tid, st_h, st_x8, tbl, tsx);                            \
            }                                                                                                       \
        } else if (bf) {                                                                                            \
            qw4_dq_p6q_gu16_a8_tile<TB, true, 0u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y, mrows, n0, tid, \
                                                  st_h, st_x8, tbl, tsx);                                           \
        } else {                                                                                                    \
            qw4_dq_p6q_gu16_a8_tile<TB, false, 0u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y, mrows, n0,     \
                                                   tid, st_h, st_x8, tbl, tsx);                                     \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_P6Q_A8_GU_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6Q_A8_GU_KERNEL(i4, int4b_format, 4u)
#undef QW4_DQ_MOE_NAX_P6Q_A8_GU_KERNEL

// A8 down BM 32 x BN 128 on device int8 hs_q rows (raw table, KG <= 8; KGC != 0 = compile-time KG). p0 + p1 pairs.
template <typename TB, bool FULL, bool BF, uint KGC>
static inline void qw4_dq_p6q_dn32_a8_tile(device const Qw4DqExpertRef& ref, device const char* hq,
                                           device const float* hsx, device const uint* sorted,
                                           device const ushort* wts, device ushort* ys, constant Qw4DqMoeNaxParams& p,
                                           uint row0, uint mrows, uint n0, uint tid, threadgroup float* tg_wt,
                                           threadgroup ushort* tbl, threadgroup float* tsx) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = 32;
    constexpr int BN = int(QW4_DQ_NAX_DN_BN_128);
    constexpr uint CAP = 32u;
    const uint K = KGC != 0u ? KGC * 128u : p.d_ff;
    const uint D = p.d_model;
    const uint KG = KGC != 0u ? KGC : K / 128u;
    if (tid < mrows) {
        tg_wt[tid] = dq_bf16_to_f32(wts[sorted[row0 + tid]]);
    }
    for (uint i = tid; i < uint(BM) * KG; i += 128u) {
        const uint m = i / KG;
        tsx[i] = m < mrows ? hsx[ulong(row0 + m) * ulong(KG) + (i - m * KG)] : 0.0f;
    }
    using TAT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device int8_t*>(const_cast<device char*>(hq)), dextents<int, 2>(int(K), int(p.n_assign)),
           array<int, 2>{1, int(K)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.down_q)),
           dextents<int, 2>(int(K), int(D)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(row0));
    auto sB0 = dq_nax_slice<GK, BN, true>(tB, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    auto p1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    float acc[CAP];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < CAP; ++i) {
        acc[i] = 0.0f;
    }
    uint col_lo = 0u, col_hi = 0u;
    uint rt[4];
    const bool hc = qw4_dq_p6m_hoist4<CAP>(p0, col_lo, col_hi);
    const bool fast = qw4_dq_p6q_rows<CAP>(p0, rt) && hc;
    qw4_dq_p6p_stage_tab(tbl, ref.down_s + ulong(n0) * ulong(KG), KG, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tg_wt + tsx + the scale table
    for (uint g = 0u; g < KG; g += 2u) {
        auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * 128u), int(row0));
        auto tB0 = dq_nax_slice<GK, BN, true>(tB, int(g * 128u), int(n0));
        op.run(tA0, tB0, p0);
        if (g + 1u < KG) {
            auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((g + 1u) * 128u), int(row0));
            auto tB1 = dq_nax_slice<GK, BN, true>(tB, int((g + 1u) * 128u), int(n0));
            op.run(tA1, tB1, p1);
            qw4_dq_p6q_a8_acc<BF, CAP>(p0, acc, fast, col_lo, col_hi, rt, tbl + g * QW4_DQ_NAX_DN_BN_128, tsx, KG, g);
            qw4_dq_p6q_a8_acc<BF, CAP>(p1, acc, fast, col_lo, col_hi, rt, tbl + (g + 1u) * QW4_DQ_NAX_DN_BN_128, tsx,
                                       KG, g + 1u);
        } else {
            qw4_dq_p6q_a8_acc<BF, CAP>(p0, acc, fast, col_lo, col_hi, rt, tbl + g * QW4_DQ_NAX_DN_BN_128, tsx, KG, g);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
        if (p0.is_valid_element(i)) {
            const auto c = p0.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                ys[ulong(row0 + ml) * ulong(D) + n0 + nl] = dq_f2bf(dq_rA(acc[i]) * tg_wt[ml]);
            }
        }
    }
}

template <typename TB, bool FULL>
static inline void qw4_dq_p6q_dn32_a8_run(device const Qw4DqExpertRef& ref, device const char* hq,
                                          device const float* hsx, device const uint* sorted, device const ushort* wts,
                                          device ushort* ys, constant Qw4DqMoeNaxParams& p, uint row0, uint mrows,
                                          uint n0, uint tid, threadgroup float* tg_wt, threadgroup ushort* tbl,
                                          threadgroup float* tsx) {
    const bool bf = (ref.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
    if (p.d_ff == 512u) {  // Qwen4-35B I = 512: compile-time KG = 4
        if (bf) {
            qw4_dq_p6q_dn32_a8_tile<TB, FULL, true, 4u>(ref, hq, hsx, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt,
                                                        tbl, tsx);
        } else {
            qw4_dq_p6q_dn32_a8_tile<TB, FULL, false, 4u>(ref, hq, hsx, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt,
                                                         tbl, tsx);
        }
    } else if (bf) {
        qw4_dq_p6q_dn32_a8_tile<TB, FULL, true, 0u>(ref, hq, hsx, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl,
                                                    tsx);
    } else {
        qw4_dq_p6q_dn32_a8_tile<TB, FULL, false, 0u>(ref, hq, hsx, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt,
                                                     tbl, tsx);
    }
}

// down A8. ABI of the P6P down plus hs_sx (tiles / grid of scan_p6o / scan_p6k, BM 32):
// Buffers: 0 refs | 1 hs_q INT8 [n_assign, d_ff] | 2 tiles | 3 sorted | 4 w BF16 [n_assign] | 5 y_sorted BF16
//          [n_assign, d_model] | 6 hs_sx FP32 [n_assign, d_ff / 128] | 7 Qw4DqMoeNaxParams
// Indirect grid ind_dn[bucket] = (n_tiles, d_model / 128, 1) x 128 threads. d_ff <= 1024 (host-gated).
#define QW4_DQ_MOE_NAX_P6Q_A8_DN_KERNEL(SUF, TB, BITS)                                                              \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void qw4_dq_moe_nax_down_bm32_bn128_a8_##SUF(                                                            \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const char* hq [[buffer(1)]],                       \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device const ushort* wts [[buffer(4)]], device ushort* ys [[buffer(5)]],                                    \
        device const float* hsx [[buffer(6)]], constant Qw4DqMoeNaxParams& p [[buffer(7)]],                         \
        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {                      \
        threadgroup float tg_wt[QW4_DQ_NAX_DN_BM];                                                                  \
        threadgroup uint4 tbq[QW4_DQ_P6P_DN_TAB_KG * QW4_DQ_NAX_DN_BN_128 / 8u];                                   \
        threadgroup float4 tsx4[QW4_DQ_NAX_DN_BM * QW4_DQ_P6P_DN_TAB_KG / 4u];                                      \
        const uint4 t = tiles[tg.x];                                                                                \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts || p.d_ff > 128u * QW4_DQ_P6P_DN_TAB_KG) {         \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        const uint n0 = tg.y * QW4_DQ_NAX_DN_BN_128;                                                                \
        if (n0 + QW4_DQ_NAX_DN_BN_128 > p.d_model || ref.bits_dn != BITS || ref.group_dn != 128u) {                 \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, QW4_DQ_NAX_DN_BM), p.n_assign - t.y);                                       \
        threadgroup ushort* tbl = reinterpret_cast<threadgroup ushort*>(tbq);                                       \
        threadgroup float* tsx = reinterpret_cast<threadgroup float*>(tsx4);                                        \
        if (t.y + QW4_DQ_NAX_DN_BM <= p.n_assign) {                                                                 \
            qw4_dq_p6q_dn32_a8_run<TB, true>(ref, hq, hsx, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tbl,     \
                                             tsx);                                                                  \
        } else {                                                                                                    \
            qw4_dq_p6q_dn32_a8_run<TB, false>(ref, hq, hsx, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tbl,    \
                                              tsx);                                                                 \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_P6Q_A8_DN_KERNEL(i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6Q_A8_DN_KERNEL(i4, int4b_format, 4u)
#undef QW4_DQ_MOE_NAX_P6Q_A8_DN_KERNEL

// =========================================================================================================
// Phase R (P6R): A8 routed-MoE gate_up V2 (rollback DYNAMO_NO_P6R_A8_MOE_V2=1 -> the P6Q kernels above).
//
// ACCURACY (root cause of rel L2 ~1.24e-2 vs BF16 NAX, P6Q, measured on i.i.d. Gaussian x~): NOT a kernel bug. Every
// suspect was checked against the dense dyn_dq_gemm_nax_a8 + dyn_dq_wht128_q8_rows recipe: RNE (rint) rounding, s =
// amax / 127 with a +-127 clamp (no shift / clamping of the scale), the unnormalized WHT-128 (per-block absmax quant is
// scale invariant, so the missing rsqrt(128) cannot change any relative error), tsx / rt / hoisted-scale indexing, the
// SwiGLU -> q8 path (h~ is quantized from the same BF16 h the BF16 route rotates) and the engine's x_q producer
// (dq_a8_act on X.gate[0]'s act group / sign mode / seed == the BF16 x~ basis). The error is the information floor of
// TWO cascaded per-128 absmax int8 stages on WHT-rotated (near-Gaussian) data:
//   * one int8 stage: rel err = E[amax / rms] / (127 sqrt(12)) ~= 2.86 / 440 ~= 6.5e-3 (amax of 128 Gaussians);
//   * x~ quant feeds BOTH g and u and h = silu(g) u is a product: rel err(h) ~= sqrt(2) x 6.5e-3 ~= 9e-3 (P6Q measured
//     a8h = int8 x~ + BF16 h~: 1.085e-2..1.096e-2);
//   * the h~ requant adds one more stage in quadrature: sqrt(1.09^2 + 0.65^2) e-2 ~= 1.27e-2 == the measured 1.24e-2.
// The dense A8 4.6e-3 is ONE stage on LLM-like outlier data whose rotated blocks are near constant-magnitude (lower
// amax / rms). <= 5.5e-3 on Gaussian x~ is below the floor of even a single int8 stage (6.5e-3): no single-plane int8
// scheme can reach it; it needs >= 9-bit activations (e.g. a residual int8 plane = 2x the int8 NAX work, slower than BF16
// NAX). V2 therefore keeps the P6Q numerics EXACTLY (0-bit == P6Q) and only removes work.
//
// SPEED: P6Q's gate_up walks K TWICE (pass 0 gate, pass 1 up), re-staging every x_q K-group and paying two barriers per
// K-group pair per pass. V2 walks K ONCE: each staged x_q K-group feeds BOTH the gate and the up NAX products; both raw
// [KG][128] scale tables are staged once per tile (8 KiB), st_h aliases dead staging memory after the K loop.
//   qw4_dq_moe_nax_gate_up_gather_bm16_a8v2_{i8,i4}: BM 16 (P6K scan lists, == P6Q tiles), two K-groups per barrier,
//       p_g + p_u + acc_g + acc_u = 4 x 16 floats (the gate and up NAX ops issue back to back). TG = st_x8 4 KiB (two
//       int8 K-groups; st_h aliases it after the loop) + tables 8 KiB + tsx 1 KiB = 13 KiB.
//   qw4_dq_moe_nax_gate_up_gather_bm32_a8v2_{i8,i4}: BM 32 (scan_p6k with DQ_MODE_NO_P6K_OPT: BM 32 gate_up tiles, the
//       same BM 32 down tiles), one K-group per barrier, p + acc_g + acc_u = 3 x 32 floats (REGISTER RULE maximum);
//       each weight K-slice feeds 32 rows (half the B-operand traffic per row of BM 16). TG = st_x8 4 KiB + tables
//       8 KiB (st_h 8 KiB aliases them after the loop) + tsx 2 KiB = 14 KiB.
// Per element: acc = fma(x_sx[m, g] * s[n, g], float(int32 part_g), acc), g ascending (== P6Q, int8 x int -> int32 is
// exact per K-group, so the tile shape cannot change a bit), h = rA(rA(silu(rA(g))) * rA(u)), H_128(σ_dn ⊙ h), dynamic
// per-row 128-group q8 => hs_q / hs_sx 0-bit == qw4_dq_moe_nax_gate_up_gather_bm16_a8_*. The A8 down is unchanged
// (qw4_dq_moe_nax_down_bm32_bn128_a8_*). Same buffers / indirect grid as the P6Q gate_up.
// =========================================================================================================

// Staging map of a 128-thread tile: thread -> 16-byte column c8 of rows r + 16 j (j < RPT), int8 K-group rows.
// x_sx of the tile rows -> tsx[ml * KG + kg] (0 for invalid rows; their int8 rows stage as zeros).
template <uint RPT>
static inline void qw4_dq_p6r_a8_rows(device const uint* sorted, device const float* xsx, constant Qw4DqMoeNaxParams& p,
                                      uint row0, uint mrows, uint KG, uint tid, thread bool* rv, thread ulong* rbase,
                                      threadgroup float* tsx) {
    const uint c8 = tid & 7u;
    const uint r = tid >> 3u;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < RPT; ++j) {
        const uint ml = r + 16u * j;
        bool v = ml < mrows && (row0 + ml) < p.n_assign;
        uint tok = 0u;
        if (v) {
            tok = sorted[row0 + ml] / p.top_k;
            v = tok < p.tokens;
        }
        rv[j] = v;
        rbase[j] = ulong(tok) * ulong(p.x_stride);
        for (uint kg = c8; kg < KG; kg += 8u) {
            tsx[ml * KG + kg] = v ? xsx[ulong(tok) * ulong(KG) + kg] : 0.0f;
        }
    }
}

// h of the valid rows of one (gate, up) accumulator pair -> st_h (BF16): h = rA(rA(silu(rA(g))) * rA(u)) (== P6Q's
// pass-1 epilogue: rA(g) is exactly the BF16 value P6Q parks in st_h between its passes).
template <uint CAP, typename CT>
static inline void qw4_dq_p6r_a8_swiglu(thread const CT& ct, thread const float* ag, thread const float* au, uint mrows,
                                        threadgroup ushort* st_h) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < uint16_t(CAP); ++i) {
        if (ct.is_valid_element(i)) {
            const auto c = ct.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                const float gv = dq_bf16_to_f32(dq_f2bf(ag[i]));
                const float uv = dq_rA(au[i]);
                st_h[ml * QW4_DQ_NAX_GU_BN + nl] = dq_f2bf(dq_rA(qw4_silu(gv)) * uv);
            }
        }
    }
}

// BM 16, two K-groups per barrier. tbl = [2][KG][128] raw (gate table, then up table at + 16 * 128).
template <typename TB, bool BF, uint KGC>
static inline void qw4_dq_p6r_gu16_a8_tile(device const Qw4DqExpertRef& ref, device const char* xq,
                                           device const float* xsx, device const uint* sorted, device char* hq,
                                           device float* hsx, device const uint* sign_bits,
                                           constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                           threadgroup uint4* st_x8, threadgroup ushort* tbl, threadgroup float* tsx) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_GU_BM_16);
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    constexpr uint CAP = 16u;
    constexpr uint TBU = QW4_DQ_P6P_GU_TAB_KG * QW4_DQ_NAX_GU_BN;  // up-table offset (ushort)
    const uint K = KGC != 0u ? KGC * 128u : p.d_model;
    const uint KG = KGC != 0u ? KGC : K / 128u;
    const uint c8 = tid & 7u;
    const uint r = tid >> 3u;
    bool rv[1];
    ulong rbase[1];
    qw4_dq_p6r_a8_rows<1u>(sorted, xsx, p, row0, mrows, KG, tid, rv, rbase, tsx);
    qw4_dq_p6p_stage_tab(tbl, ref.gate_s + ulong(n0) * ulong(KG), KG, tid);
    qw4_dq_p6p_stage_tab(tbl + TBU, ref.up_s + ulong(n0) * ulong(KG), KG, tid);
    using TAT = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup int8_t*>(st_x8), dextents<int, 2>(GK, 2 * BM), array<int, 2>{1, GK});
    TBT tBg(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    TBT tBu(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.up_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA_0 = dq_nax_slice<GK, BM, true>(tA, 0, 0);
    auto sA_1 = dq_nax_slice<GK, BM, true>(tA, 0, BM);
    auto sB_0 = dq_nax_slice<GK, BN, true>(tBg, 0, int(n0));
    auto pg = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), int>();
    auto pu = op.template get_destination_cooperative_tensor<decltype(sA_0), decltype(sB_0), int>();
    float ag[CAP], au[CAP];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < CAP; ++i) {
        ag[i] = 0.0f;
        au[i] = 0.0f;
    }
    uint col_lo = 0u, col_hi = 0u;
    uint rt[4];
    const bool hc = qw4_dq_p6m_hoist4<CAP>(pg, col_lo, col_hi);
    const bool fast = qw4_dq_p6q_rows<CAP>(pg, rt) && hc;
    for (uint g = 0u; g < KG; g += 2u) {
        const bool two = g + 1u < KG;
        if (g > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR: the previous pair's NAX reads of st_x8
        }
        uint4 v0 = uint4(0u), v1 = uint4(0u);
        if (rv[0]) {
            device const char* src = xq + rbase[0] + ulong(g) * 128ul + 16ul * c8;
            v0 = *reinterpret_cast<device const uint4*>(src);
            if (two) {
                v1 = *reinterpret_cast<device const uint4*>(src + 128);
            }
        }
        st_x8[r * 8u + c8] = v0;
        st_x8[128u + r * 8u + c8] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);  // (g == 0: also tsx + both tables)
        auto tg0 = dq_nax_slice<GK, BN, true>(tBg, int(g * 128u), int(n0));
        auto tu0 = dq_nax_slice<GK, BN, true>(tBu, int(g * 128u), int(n0));
        op.run(sA_0, tg0, pg);
        op.run(sA_0, tu0, pu);
        qw4_dq_p6q_a8_acc<BF, CAP>(pg, ag, fast, col_lo, col_hi, rt, tbl + g * 128u, tsx, KG, g);
        qw4_dq_p6q_a8_acc<BF, CAP>(pu, au, fast, col_lo, col_hi, rt, tbl + TBU + g * 128u, tsx, KG, g);
        if (two) {
            auto tg1 = dq_nax_slice<GK, BN, true>(tBg, int((g + 1u) * 128u), int(n0));
            auto tu1 = dq_nax_slice<GK, BN, true>(tBu, int((g + 1u) * 128u), int(n0));
            op.run(sA_1, tg1, pg);
            op.run(sA_1, tu1, pu);
            qw4_dq_p6q_a8_acc<BF, CAP>(pg, ag, fast, col_lo, col_hi, rt, tbl + (g + 1u) * 128u, tsx, KG, g + 1u);
            qw4_dq_p6q_a8_acc<BF, CAP>(pu, au, fast, col_lo, col_hi, rt, tbl + TBU + (g + 1u) * 128u, tsx, KG, g + 1u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every NAX read of st_x8 done: st_h aliases it
    threadgroup ushort* st_h = reinterpret_cast<threadgroup ushort*>(st_x8);
    qw4_dq_p6r_a8_swiglu<CAP>(pg, ag, au, mrows, st_h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_p6q_wht_q8_store<4u>(hq, hsx, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// BM 32, one K-group per barrier, p reused for gate then up (3 x 32-float tensors).
template <typename TB, bool BF, uint KGC>
static inline void qw4_dq_p6r_gu32_a8_tile(device const Qw4DqExpertRef& ref, device const char* xq,
                                           device const float* xsx, device const uint* sorted, device char* hq,
                                           device float* hsx, device const uint* sign_bits,
                                           constant Qw4DqMoeNaxParams& p, uint row0, uint mrows, uint n0, uint tid,
                                           threadgroup uint4* st_x8, threadgroup ushort* tbl, threadgroup float* tsx) {
    using namespace mpp::tensor_ops;
    constexpr int GK = 128;
    constexpr int BM = int(QW4_DQ_NAX_BM);
    constexpr int BN = int(QW4_DQ_NAX_GU_BN);
    constexpr uint CAP = 32u;
    constexpr uint TBU = QW4_DQ_P6P_GU_TAB_KG * QW4_DQ_NAX_GU_BN;
    const uint K = KGC != 0u ? KGC * 128u : p.d_model;
    const uint KG = KGC != 0u ? KGC : K / 128u;
    const uint c8 = tid & 7u;
    const uint r = tid >> 3u;
    bool rv[2];
    ulong rbase[2];
    qw4_dq_p6r_a8_rows<2u>(sorted, xsx, p, row0, mrows, KG, tid, rv, rbase, tsx);
    qw4_dq_p6p_stage_tab(tbl, ref.gate_s + ulong(n0) * ulong(KG), KG, tid);
    qw4_dq_p6p_stage_tab(tbl + TBU, ref.up_s + ulong(n0) * ulong(KG), KG, tid);
    using TAT = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<threadgroup int8_t*>(st_x8), dextents<int, 2>(GK, BM), array<int, 2>{1, GK});
    TBT tBg(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.gate_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    TBT tBu(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(ref.up_q)),
            dextents<int, 2>(int(K), int(p.d_ff)), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = dq_nax_slice<GK, BM, true>(tA, 0, 0);
    auto sB_0 = dq_nax_slice<GK, BN, true>(tBg, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB_0), int>();
    float ag[CAP], au[CAP];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < CAP; ++i) {
        ag[i] = 0.0f;
        au[i] = 0.0f;
    }
    uint col_lo = 0u, col_hi = 0u;
    uint rt[4];
    const bool hc = qw4_dq_p6m_hoist4<CAP>(p0, col_lo, col_hi);
    const bool fast = qw4_dq_p6q_rows<CAP>(p0, rt) && hc;
    for (uint g = 0u; g < KG; ++g) {
        if (g > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // WAR: the previous K-group's NAX reads of st_x8
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 2u; ++j) {
            uint4 v = uint4(0u);
            if (rv[j]) {
                v = *reinterpret_cast<device const uint4*>(xq + rbase[j] + ulong(g) * 128ul + 16ul * c8);
            }
            st_x8[(r + 16u * j) * 8u + c8] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // (g == 0: also tsx + both tables)
        auto tg0 = dq_nax_slice<GK, BN, true>(tBg, int(g * 128u), int(n0));
        op.run(sA, tg0, p0);
        qw4_dq_p6q_a8_acc<BF, CAP>(p0, ag, fast, col_lo, col_hi, rt, tbl + g * 128u, tsx, KG, g);
        auto tu0 = dq_nax_slice<GK, BN, true>(tBu, int(g * 128u), int(n0));
        op.run(sA, tu0, p0);
        qw4_dq_p6q_a8_acc<BF, CAP>(p0, au, fast, col_lo, col_hi, rt, tbl + TBU + g * 128u, tsx, KG, g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every table read done: st_h (8 KiB) aliases the tables
    threadgroup ushort* st_h = tbl;
    qw4_dq_p6r_a8_swiglu<CAP>(p0, ag, au, mrows, st_h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qw4_dq_p6q_wht_q8_store<8u>(hq, hsx, sign_bits, p, row0, mrows, n0, tid, st_h);
}

// gate_up A8 V2. ABI == qw4_dq_moe_nax_gate_up_gather_bm16_a8_* (buffers 0 refs | 1 x_q | 2 tiles | 3 sorted | 4 hs_q |
// 5 sign_bits | 6 x_sx | 7 hs_sx | 8 params); BMV = 16 (P6K BM 16 tiles) | 32 (BM 32 tiles). d_model <= 2048.
#define QW4_DQ_MOE_NAX_P6R_A8_GU_KERNEL(BMV, SUF, TB, BITS)                                                         \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void qw4_dq_moe_nax_gate_up_gather_bm##BMV##_a8v2_##SUF(                                                 \
        device const Qw4DqExpertRef* refs [[buffer(0)]], device const char* xq [[buffer(1)]],                       \
        device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],                           \
        device char* hq [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],                                  \
        device const float* xsx [[buffer(6)]], device float* hsx [[buffer(7)]],                                     \
        constant Qw4DqMoeNaxParams& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                                                 \
        threadgroup uint4 st_x8[256u]; /* BM 16: 2 K-groups x 16 rows | BM 32: 1 K-group x 32 rows (int8) */        \
        threadgroup uint4 tbq[2u * QW4_DQ_P6P_GU_TAB_KG * QW4_DQ_NAX_GU_BN / 8u];                                   \
        threadgroup float4 tsx4[BMV * QW4_DQ_P6P_GU_TAB_KG / 4u];                                                   \
        const uint4 t = tiles[tg.x];                                                                                \
        if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts || p.d_model > 128u * QW4_DQ_P6P_GU_TAB_KG) {      \
            return; /* threadgroup-uniform */                                                                       \
        }                                                                                                           \
        device const Qw4DqExpertRef& ref = refs[t.x];                                                               \
        if (ref.bits_gu != BITS || ref.group_gu != 128u) {                                                          \
            return;                                                                                                 \
        }                                                                                                           \
        const uint mrows = min(min(t.z, uint(BMV)), p.n_assign - t.y);                                              \
        const uint n0 = tg.y * QW4_DQ_NAX_GU_BN;                                                                    \
        threadgroup ushort* tbl = reinterpret_cast<threadgroup ushort*>(tbq);                                       \
        threadgroup float* tsx = reinterpret_cast<threadgroup float*>(tsx4);                                        \
        const bool bf = (ref.scale_flags & QW4_DQ_SCALE_GU_BF16) != 0u;                                             \
        if (p.d_model == 2048u) {                                                                                   \
            if (bf) {                                                                                               \
                qw4_dq_p6r_gu##BMV##_a8_tile<TB, true, 16u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y, mrows, \
                                                            n0, tid, st_x8, tbl, tsx);                              \
            } else {                                                                                                \
                qw4_dq_p6r_gu##BMV##_a8_tile<TB, false, 16u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y,      \
                                                             mrows, n0, tid, st_x8, tbl, tsx);                      \
            }                                                                                                       \
        } else if (bf) {                                                                                            \
            qw4_dq_p6r_gu##BMV##_a8_tile<TB, true, 0u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y, mrows, n0,  \
                                                       tid, st_x8, tbl, tsx);                                       \
        } else {                                                                                                    \
            qw4_dq_p6r_gu##BMV##_a8_tile<TB, false, 0u>(ref, xq, xsx, sorted, hq, hsx, sign_bits, p, t.y, mrows,    \
                                                        n0, tid, st_x8, tbl, tsx);                                  \
        }                                                                                                           \
    }

QW4_DQ_MOE_NAX_P6R_A8_GU_KERNEL(16, i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6R_A8_GU_KERNEL(16, i4, int4b_format, 4u)
QW4_DQ_MOE_NAX_P6R_A8_GU_KERNEL(32, i8, int8_t, 8u)
QW4_DQ_MOE_NAX_P6R_A8_GU_KERNEL(32, i4, int4b_format, 4u)
#undef QW4_DQ_MOE_NAX_P6R_A8_GU_KERNEL


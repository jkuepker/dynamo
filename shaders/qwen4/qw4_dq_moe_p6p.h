#pragma once
// shaders/qwen4/qw4_dq_moe_p6p.h — Shared Metal 4 NAX MoE P6P templates (shared between -std=metal4.0
// `qw4_dq_moe_prefill_nax.metal` {i8, i4} and -std=metal4.1 `qw4_dq_moe_prefill_nax_i2.metal` {i2}).
// Caller must set `#define DYN_DQ_NAX_CORE 1` before including this header.

#include "dyn_dq.h"
#include "qw4_dq_moe.h"

#ifndef QW4_DQ_P6M_DN_TAB_KG
#define QW4_DQ_P6M_DN_TAB_KG 8u
#endif
#define QW4_DQ_P6P_GU_TAB_KG 16u  // gate_up: d_model / 128 <= 16 => raw [16][128] table (4 KiB)
#define QW4_DQ_P6P_DN_TAB_KG 8u   // down   : d_ff / 128 <= 8   => raw [8][128] table (2 KiB)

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
                qw4_dq_p6m_acc2<16u>(p0, p1, acc, hoist4, col_lo, col_hi, tg_s0, tg_s1);
            } else {
                qw4_dq_p6m_acc1<16u>(p0, acc, hoist4, col_lo, col_hi, tg_s0);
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
    const bool tab = KG <= QW4_DQ_P6M_DN_TAB_KG;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < KG; g += 2u) {
        const bool two = g + 1u < KG;
        if (!tab) {
            if (g > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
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

static inline void qw4_dq_p6p_stage_tab(threadgroup ushort* tbl, device const ushort* s, uint KG, uint tid) {
    if ((KG & 7u) == 0u) {
        const uint qpr = KG >> 3u;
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
        const uint qpr = KG >> 2u;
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
            if (g == 0u) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    if (p.d_ff == 512u) {
        qw4_dq_p6p_dn32_tile<TB, FULL, BF, 4u>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
    } else {
        qw4_dq_p6p_dn32_tile<TB, FULL, BF, 0u>(ref, hs, sorted, wts, ys, p, row0, mrows, n0, tid, tg_wt, tbl);
    }
}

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

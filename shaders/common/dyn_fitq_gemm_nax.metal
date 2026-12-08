// shaders/common/dyn_fitq_gemm_nax.metal — FAST (-ffast-math: "nax" in the file name) FITQ prefill GEMMs on the
// Metal 4 NAX (`mpp::tensor_ops::matmul2d`, spec §1.1, §1.5 C1/C2, §1.6, §2.3.3). M >= 9 rows, tolerance-checked.
//
//   dyn_fitq_gemm_nax_{t2..t6}       : trellis -> threadgroup int8 `q - z_ct` -> bfloat x int8 -> float (N-OP-2)
//                                      y~ = (acc - Δc * Σ_k rA(x'_k)) * unit * f16(s_row)
//   dyn_fitq_gemm_nax_plain8          : XOR-0x80 staged int8 (Δc = 0)
//   dyn_fitq_gemm_nax_plain8_u8direct : bfloat x device uint8 (N-OP-3), y~ = (acc - 128 * Σ_k rA(x'_k)) * s_row
//   dyn_fitq_gemm_nax_a8_{code}       : opt-in A8 int8 x int8 -> int32 (N-OP-9) per 256-block, FP32 epilogue
//                                      y~ = Σ_blk s_x * (acc32 - Δc * qsum) * unit * f16(s_row)
// Output: rot_out = 128 => σ_out ⊙ Ĥ_128 over each 128-column block (staged 16 rows at a time in threadgroup memory,
// register/shuffle butterflies) -> BF16; rot_out = 1 => BF16 or FP32 (flags bit0) per element.
// Grid (ceil(N/128), ceil(M/64)) x 128 threads. Activations = left operand, weights = right operand (NT).
//
// Buffers (bf / u8direct): 0 streams | 1 s_row | 2 out_signs | 3 x_bf16 [M, x_stride] | 4 row_sums F32 [M]
//                          5 y [M, y_stride] | 6 DynFitqNaxParams
// Buffers (a8)           : 0 streams | 1 s_row | 2 out_signs | 3 q I8 [M, x_stride] | 4 s_x F32 [M, K/256]
//                          5 qsum I32 [M, K/256] | 6 y | 7 DynFitqNaxParams

#define DYN_FITQ_NAX_CORE 1
#include "dyn_fitq.h"

struct DynFitqNaxParams {
    uint  M, N, K, x_stride, y_stride, rot_out, flags, pad0;
    float unit;
    uint  pad1, pad2, pad3;
};

// Epilogue: y~ = (v - dc * rs[m]) * unit * f16(s_row[n]), then the output transform and store.
struct DynFitqNaxEpi {
    device void*          y;
    device const ushort*  s_row;
    device const uint*    out_signs;
    device const float*   rs;      // row sums of this M tile (nullptr-free: only read when use_rs)
    threadgroup float*    stage;   // [16][128]
    uint                  ys, m0, mrows, n0, N, rot_out, sg, lane;
    float                 dc, unit;
    bool                  use_rs, out_f32;

    template <typename V, typename C> void operator()(thread V& v, thread V&, thread C& ct) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                const uint nl = uint(c[0]);
                const uint ml = uint(c[1]);
                if (ml < mrows && n0 + nl < N) {
                    float a = v[i];
                    if (use_rs) {
                        a -= dc * rs[ml];
                    }
                    v[i] = (a * unit) * fitq_f16(s_row[n0 + nl]);
                }
            }
        }
        device float* yf = reinterpret_cast<device float*>(y);
        device ushort* yb = reinterpret_cast<device ushort*>(y);
        if (rot_out != 128u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    const auto c = ct.get_multidimensional_index(i);
                    const uint nl = uint(c[0]);
                    const uint ml = uint(c[1]);
                    if (ml < mrows && n0 + nl < N) {
                        const ulong o = ulong(m0 + ml) * ulong(ys) + ulong(n0 + nl);
                        if (out_f32) {
                            yf[o] = v[i];
                        } else {
                            yb[o] = dyn_f2bf(v[i]);
                        }
                    }
                }
            }
            return;
        }
        const uint npass = (mrows + 15u) / 16u;
        for (uint pass = 0u; pass < npass; ++pass) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_nax_stage_rows(stage, v, ct, mrows, pass);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < 4u; ++q) {
                const uint rr = 4u * sg + q;
                const uint ml = 16u * pass + rr;
                if (ml < mrows) {
                    const float4 o = dyn_nax_rot_row(stage + rr * DYN_NAX_BN, out_signs, n0, lane);
                    const ulong base = ulong(m0 + ml) * ulong(ys) + ulong(n0 + 4u * lane);
                    if (out_f32) {
                        *reinterpret_cast<device float4*>(yf + base) = o;
                    } else {
                        yb[base + 0] = dyn_f2bf(o.x);
                        yb[base + 1] = dyn_f2bf(o.y);
                        yb[base + 2] = dyn_f2bf(o.z);
                        yb[base + 3] = dyn_f2bf(o.w);
                    }
                }
            }
        }
    }
};

static inline DynFitqNaxEpi dyn_fitq_nax_epi(device void* y, device const ushort* s_row, device const uint* out_signs,
                                             device const float* rs, threadgroup float* stage,
                                             constant DynFitqNaxParams& p, uint2 tg, uint sg, uint lane, float dc,
                                             bool use_rs) {
    DynFitqNaxEpi e;
    e.y = y;
    e.s_row = s_row;
    e.out_signs = out_signs;
    e.m0 = tg.y * DYN_NAX_BM;
    e.rs = rs + e.m0;
    e.stage = stage;
    e.ys = p.y_stride;
    e.mrows = min(DYN_NAX_BM, p.M - e.m0);
    e.n0 = tg.x * DYN_NAX_BN;
    e.N = p.N;
    e.rot_out = p.rot_out;
    e.sg = sg;
    e.lane = lane;
    e.dc = dc;
    e.unit = p.unit;
    e.use_rs = use_rs;
    e.out_f32 = (p.flags & 1u) != 0u;
    return e;
}

template <int CT>
static inline void dyn_fitq_gemm_nax_impl(device const uint* streams, device const ushort* s_row,
                                          device const uint* out_signs, device bfloat* xb, device const float* rs,
                                          device void* y, constant DynFitqNaxParams& p, uint2 tg, uint sg,
                                          uint lane, threadgroup int8_t* wt, threadgroup float* stage) {
    const uint m0 = tg.y * DYN_NAX_BM;
    const uint n0 = tg.x * DYN_NAX_BN;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }
    const uint mrows = min(DYN_NAX_BM, p.M - m0);
    const uint ncols = min(DYN_NAX_BN, p.N - n0);
    const float dc = fitq_delta_c<CT>();
    DynFitqNaxEpi epi = dyn_fitq_nax_epi(y, s_row, out_signs, rs, stage, p, tg, sg, lane, dc, dc != 0.0f);
    dyn_fitq_nax_gemm_bf_i8<CT, 1u>(xb + ulong(m0) * ulong(p.x_stride), p.x_stride, mrows, p.K, streams, n0,
                                    streams, n0, ncols, wt, sg, lane, epi);
}

#define DYN_FITQ_GEMM_NAX_KERNEL(SUF, CT)                                                                         \
    kernel void dyn_fitq_gemm_nax_##SUF(device const uint* streams [[buffer(0)]],                                \
                                        device const ushort* s_row [[buffer(1)]],                                \
                                        device const uint* out_signs [[buffer(2)]],                              \
                                        device bfloat* xb [[buffer(3)]], device const float* rs [[buffer(4)]],   \
                                        device void* y [[buffer(5)]],                                            \
                                        constant DynFitqNaxParams& p [[buffer(6)]],                              \
                                        uint2 tg [[threadgroup_position_in_grid]],                               \
                                        uint sg [[simdgroup_index_in_threadgroup]],                              \
                                        uint lane [[thread_index_in_simdgroup]]) {                               \
        threadgroup uint tg_raw[4096];                                                                            \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                   \
        threadgroup float* stage = reinterpret_cast<threadgroup float*>(tg_raw);                                  \
        dyn_fitq_gemm_nax_impl<CT>(streams, s_row, out_signs, xb, rs, y, p, tg, sg, lane, wt, stage);             \
    }

DYN_FITQ_GEMM_NAX_KERNEL(t2, DYN_FITQ_CT_T2)
DYN_FITQ_GEMM_NAX_KERNEL(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_GEMM_NAX_KERNEL(t3, DYN_FITQ_CT_T3)
DYN_FITQ_GEMM_NAX_KERNEL(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_GEMM_NAX_KERNEL(t4, DYN_FITQ_CT_T4)
DYN_FITQ_GEMM_NAX_KERNEL(t5, DYN_FITQ_CT_T5)
DYN_FITQ_GEMM_NAX_KERNEL(t6, DYN_FITQ_CT_T6)
DYN_FITQ_GEMM_NAX_KERNEL(plain8, DYN_FITQ_CT_PLAIN8)

// plain8 direct-from-device (`bfloat x uint8_t`), K % 128 == 0 (row stride policy, spec §1.1 consequence 5).
kernel void dyn_fitq_gemm_nax_plain8_u8direct(device const uint* streams [[buffer(0)]],
                                              device const ushort* s_row [[buffer(1)]],
                                              device const uint* out_signs [[buffer(2)]],
                                              device bfloat* xb [[buffer(3)]], device const float* rs [[buffer(4)]],
                                              device void* y [[buffer(5)]],
                                              constant DynFitqNaxParams& p [[buffer(6)]],
                                              uint2 tg [[threadgroup_position_in_grid]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stage[16u * DYN_NAX_BN];
    const uint m0 = tg.y * DYN_NAX_BM;
    const uint n0 = tg.x * DYN_NAX_BN;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }
    const uint mrows = min(DYN_NAX_BM, p.M - m0);
    const uint ncols = min(DYN_NAX_BN, p.N - n0);
    DynFitqNaxEpi epi = dyn_fitq_nax_epi(y, s_row, out_signs, rs, stage, p, tg, sg, lane, 128.0f, true);
    device uchar* w = reinterpret_cast<device uchar*>(const_cast<device uint*>(streams)) + ulong(n0) * ulong(p.K);
    dyn_fitq_nax_gemm_bf_u8(xb + ulong(m0) * ulong(p.x_stride), p.x_stride, mrows, p.K, w, ncols, epi);
}

template <int CT>
static inline void dyn_fitq_gemm_nax_a8_impl(device const uint* streams, device const ushort* s_row,
                                             device const uint* out_signs, device int8_t* q,
                                             device const float* s_x, device const int* qsum, device void* y,
                                             constant DynFitqNaxParams& p, uint2 tg, uint sg, uint lane,
                                             threadgroup int8_t* wt, threadgroup float* stage) {
    const uint m0 = tg.y * DYN_NAX_BM;
    const uint n0 = tg.x * DYN_NAX_BN;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }
    const uint mrows = min(DYN_NAX_BM, p.M - m0);
    const uint ncols = min(DYN_NAX_BN, p.N - n0);
    const uint nb = p.K / 256u;
    DynFitqNaxEpi epi = dyn_fitq_nax_epi(y, s_row, out_signs, s_x, stage, p, tg, sg, lane, 0.0f, false);
    dyn_fitq_nax_gemm_i8_i8<CT>(q + ulong(m0) * ulong(p.x_stride), p.x_stride, mrows, p.K, s_x + ulong(m0) * nb,
                                qsum + ulong(m0) * nb, streams, n0, ncols, wt, sg, lane, fitq_delta_c<CT>(), epi);
}

#define DYN_FITQ_GEMM_NAX_A8_KERNEL(SUF, CT)                                                                       \
    kernel void dyn_fitq_gemm_nax_a8_##SUF(device const uint* streams [[buffer(0)]],                              \
                                           device const ushort* s_row [[buffer(1)]],                              \
                                           device const uint* out_signs [[buffer(2)]],                            \
                                           device int8_t* q [[buffer(3)]], device const float* s_x [[buffer(4)]], \
                                           device const int* qsum [[buffer(5)]], device void* y [[buffer(6)]],    \
                                           constant DynFitqNaxParams& p [[buffer(7)]],                            \
                                           uint2 tg [[threadgroup_position_in_grid]],                             \
                                           uint sg [[simdgroup_index_in_threadgroup]],                            \
                                           uint lane [[thread_index_in_simdgroup]]) {                             \
        threadgroup uint tg_raw[4096];                                                                             \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                    \
        threadgroup float* stage = reinterpret_cast<threadgroup float*>(tg_raw);                                   \
        dyn_fitq_gemm_nax_a8_impl<CT>(streams, s_row, out_signs, q, s_x, qsum, y, p, tg, sg, lane, wt, stage);     \
    }

DYN_FITQ_GEMM_NAX_A8_KERNEL(t2, DYN_FITQ_CT_T2)
DYN_FITQ_GEMM_NAX_A8_KERNEL(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_GEMM_NAX_A8_KERNEL(t3, DYN_FITQ_CT_T3)
DYN_FITQ_GEMM_NAX_A8_KERNEL(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_GEMM_NAX_A8_KERNEL(t4, DYN_FITQ_CT_T4)
DYN_FITQ_GEMM_NAX_A8_KERNEL(t5, DYN_FITQ_CT_T5)
DYN_FITQ_GEMM_NAX_A8_KERNEL(t6, DYN_FITQ_CT_T6)
DYN_FITQ_GEMM_NAX_A8_KERNEL(plain8, DYN_FITQ_CT_PLAIN8)

// ---------------------------------------------------------------------------------------------------------
// BM = 16 x BN = 64 small-M tile (rot_out == 1 only; Phase H). Grid (ceil(N/64), ceil(M/16)) x 128 threads, 8 KiB
// weight staging. Same math / epilogue as dyn_fitq_gemm_nax_<code> (bfloat x int8 -> float, Δc row-sum correction,
// `(acc * unit) * f16(s_row)`, BF16 | FP32 store); only the tile geometry and the 3-op SWAR `q - z` differ.
// Buffers identical to dyn_fitq_gemm_nax_<code>: 0 streams | 1 s_row | 2 out_signs | 3 x_bf16 | 4 row_sums | 5 y | 6 p.
// ---------------------------------------------------------------------------------------------------------
#define DYN_NAX16_BM 16u
#define DYN_NAX16_BN 64u

// Packed per-byte (q - Z) as int8 for Z < 128 without cross-byte borrow: lo7 = (a | 0x80) - Z never borrows across
// bytes, and bit 7 of (a - Z) = a7 ^ ~d7. Bit-identical to fitq_sub_z.
template <int CT> static inline uint dyn_fitq_sub_z_swar(uint v) {
    constexpr int Z = FitqTraits<CT>::Z;
    if constexpr (Z == 128) {
        return v ^ 0x80808080u;
    } else if constexpr (Z == 0) {
        return v;
    } else {
        return ((v | 0x80808080u) - 0x01010101u * uint(Z)) ^ (~v & 0x80808080u);
    }
}

template <int CT>
static inline void dyn_fitq_nax16_stage_b(threadgroup int8_t* wt, device const uint* streams, uint K, uint nrow0,
                                          uint ncols, uint k0, uint kc, uint sg, uint lane) {
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint tiles_k = kc / 16u;
    const uint ntiles = (ncols / 16u) * tiles_k;
    for (uint i = sg; i < ntiles; i += 4u) {
        const uint tn = i / tiles_k;
        const uint tk = i % tiles_k;
        const uint2 v = fitq_fetch_tile_sg<CT>(streams, K, nrow0 / 16u + tn, k0 / 16u + tk, m, lane);
        *reinterpret_cast<threadgroup uint2*>(wt + (tn * 16u + (lane & 15u)) * DYN_NAX_BK + tk * 16u +
                                              8u * (lane >> 4)) =
            uint2(dyn_fitq_sub_z_swar<CT>(v.x), dyn_fitq_sub_z_swar<CT>(v.y));
    }
}

template <int CT>
static inline void dyn_fitq_gemm_nax_bm16_impl(device const uint* streams, device const ushort* s_row,
                                               device const uint* out_signs, device bfloat* xb,
                                               device const float* rs, device void* y,
                                               constant DynFitqNaxParams& p, uint2 tg, uint sg, uint lane,
                                               threadgroup int8_t* wt) {
    using namespace mpp::tensor_ops;
    const uint m0 = tg.y * DYN_NAX16_BM;
    const uint n0 = tg.x * DYN_NAX16_BN;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }
    const uint mrows = min(DYN_NAX16_BM, p.M - m0);
    const uint ncols = min(DYN_NAX16_BN, p.N - n0);
    const float dc = fitq_delta_c<CT>();
    DynFitqNaxEpi epi = dyn_fitq_nax_epi(y, s_row, out_signs, rs, reinterpret_cast<threadgroup float*>(wt), p, tg, sg,
                                         lane, dc, dc != 0.0f);
    epi.m0 = m0;
    epi.mrows = mrows;
    epi.n0 = n0;
    epi.rs = rs + m0;
    constexpr auto desc = matmul2d_descriptor(int(DYN_NAX16_BM), int(DYN_NAX16_BN), static_cast<int>(dynamic_extent),
                                              false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using TA = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TB = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    device bfloat* A = xb + ulong(m0) * ulong(p.x_stride);
    auto acc0 = op.template get_destination_cooperative_tensor<TA, TB, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
        }
    }
    for (uint k0 = 0u; k0 < p.K; k0 += DYN_NAX_BK) {
        const uint kc = min(DYN_NAX_BK, p.K - k0);
        TA tA(A + k0, dextents<int, 2>(int(kc), int(mrows)), array<int, 2>{1, int(p.x_stride)});
        TB tB(wt, dextents<int, 2>(int(kc), int(ncols)), array<int, 2>{1, int(DYN_NAX_BK)});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dyn_fitq_nax16_stage_b<CT>(wt, streams, p.K, n0, ncols, k0, kc, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc0);
    }
    epi(acc0, acc0, acc0);
}

#define DYN_FITQ_GEMM_NAX_BM16_KERNEL(SUF, CT)                                                                     \
    kernel void dyn_fitq_gemm_nax_bm16_##SUF(device const uint* streams [[buffer(0)]],                            \
                                             device const ushort* s_row [[buffer(1)]],                            \
                                             device const uint* out_signs [[buffer(2)]],                          \
                                             device bfloat* xb [[buffer(3)]], device const float* rs [[buffer(4)]], \
                                             device void* y [[buffer(5)]],                                        \
                                             constant DynFitqNaxParams& p [[buffer(6)]],                          \
                                             uint2 tg [[threadgroup_position_in_grid]],                           \
                                             uint sg [[simdgroup_index_in_threadgroup]],                          \
                                             uint lane [[thread_index_in_simdgroup]]) {                           \
        threadgroup uint tg_raw[(DYN_NAX16_BN * DYN_NAX_BK) / 4u];                                                \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                   \
        dyn_fitq_gemm_nax_bm16_impl<CT>(streams, s_row, out_signs, xb, rs, y, p, tg, sg, lane, wt);              \
    }

DYN_FITQ_GEMM_NAX_BM16_KERNEL(t2, DYN_FITQ_CT_T2)
DYN_FITQ_GEMM_NAX_BM16_KERNEL(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_GEMM_NAX_BM16_KERNEL(t3, DYN_FITQ_CT_T3)
DYN_FITQ_GEMM_NAX_BM16_KERNEL(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_GEMM_NAX_BM16_KERNEL(t4, DYN_FITQ_CT_T4)
DYN_FITQ_GEMM_NAX_BM16_KERNEL(t5, DYN_FITQ_CT_T5)
DYN_FITQ_GEMM_NAX_BM16_KERNEL(t6, DYN_FITQ_CT_T6)
DYN_FITQ_GEMM_NAX_BM16_KERNEL(plain8, DYN_FITQ_CT_PLAIN8)

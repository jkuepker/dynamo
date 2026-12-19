// shaders/common/dyn_fitq_gemm_nax_p6v.metal — FAST (-ffast-math: "nax" in the file name) Phase V FITQ dense NAX GEMMs
// (lane p6v-fitq-dense-nax). Host: src/kernels/fitq_nax_p6v.{hpp,mm}; G0 + bench: tests/test_fitq_p6v_dense_nax.mm.
//
// GEMM orientation (spec §0.1, §1.1): C[M, N] = A[M, K] . W[N, K]^T (activations left, weights right, NT layout).
// Every operand pair is a legal Metal 4 NAX pair (AGENTS.md §1.4): bfloat x int8_t | bfloat x uint8_t -> float,
// int8_t x int8_t -> int32. Never float x float.
//
// Kernels (all `dyn_fitq_p6v_*`):
//   decode_{code}          : packed trellis streams (or plain8 u8) -> row-major int8 `q - z_ct` [N, K] (decode ONCE per
//                            projection; plain8 => u8 ^ 0x80). SWAR `q - z` (bit-identical to fitq_sub_z).
//   rot_a8_b{128,256,2048} : x' = Ĥ_b(σ ⊙ x) (FP32 registers) -> per 128-block int8 q (s = amax / 127, rne, ±127),
//                            s_x F32 [M, K/128], rsq F32 [M] = Σ_blk s_x * Σ q (the Δc correction of A8).
//   bf_i8_<tile>           : bfloat x' (device) x int8 (device, the decoded scratch)          -> float acc
//   bf_u8_<tile>           : bfloat x' (device) x uint8 (device, plain8 u8 direct, Δc = 128)  -> float acc
//   bf_stg_{code}_<tile>   : bfloat x' (device) x int8 staged in threadgroup memory by an in-kernel cooperative
//                            trellis decode (BK = 64 => BN x 64 B = 8 KiB at BN = 128), multiply_accumulate.
//   a8_i8_<tile>           : int8 q (device) x int8 (device scratch) -> exact int32 per 128-block (cooperative `int`
//                            partial), folded into a cooperative FP32 accumulator with a threadgroup s_x table:
//                            acc = Σ_blk s_x[m, blk] * float(part_blk)  (no thread-array spills, 2 cooperative tensors)
//   bf_u8_bm16n64_argmax   : plain8 lm_head BM = 16 tile, greedy argmax epilogue -> per (row, 64-col tile) partial
//   argmax_blocks          : stage 2 of the argmax (lowest token id on exact ties; total order)
//   hc_write               : standalone Qwen4 HcWrite (X_s <- rA(X_s + rA(y * inj_s)), == qw4_hc_write bitwise)
// Tiles: <tile> = bm64n128 (8 simdgroups) | bm64n64 | bm16n128 | bm16n64 (4 simdgroups). L2 M-tile swizzle (p.swz).
//
// Epilogue (every GEMM): y~ = ((acc - dc * rs[m]) * unit) * f16(s_row[n])   (rs = BF16 row sums | A8 rsq; flag RS)
//   rot_out = 128 (BN = 128 only): σ_out ⊙ Ĥ_128 per 128-column block (16 rows staged at a time, shuffle butterflies)
//   store BF16 | FP32 (flag OUT_F32); HC (BF16 only): also X[m, s*N + n] <- rA(X + rA(y_bf16 * inj[m, s])), s < hc_count
//
// Buffers (GEMM): 0 w | 1 s_row fp16 [N] | 2 out_signs | 3 A (x' BF16 | q I8) [M, x_stride] | 4 rs F32 [M]
//                 5 s_x F32 [M, K/128] (A8) | 6 y | 7 hc_x BF16 | 8 hc_inj BF16 | 9 DynFitqP6vParams
// Grid (GEMM): (ceil(N / BN), ceil(M / BM)) x (32 * NSG) threads.

#define DYN_FITQ_NAX_CORE 1
#include "dyn_fitq.h"

struct DynFitqP6vParams {
    uint  M, N, K, x_stride;
    uint  y_stride, rot_out, flags, nb;  // nb = K / 128 (A8 blocks)
    float unit, dc;
    uint  swz, pad0;                      // swz = log2 of the M tiles per L2 group (0 = row-major)
    uint  hc_count, hc_row_stride, inj_stride, pad1;
};

#define DYN_P6V_OUT_F32 1u
#define DYN_P6V_HC      2u
#define DYN_P6V_RS      4u

#define DYN_P6V_QB 128u  // A8 activation block (= NAX K chunk)

// ---------------------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------------------
static inline uint2 dyn_p6v_swizzle(uint2 tg, uint tiles_m, uint tiles_n, uint swz_log) {
    if (swz_log == 0u) {
        return tg;
    }
    const uint swz = 1u << swz_log;
    const uint linear = tg.y * tiles_n + tg.x;
    const uint grp = linear / (swz * tiles_n);
    const uint rem = linear - grp * (swz * tiles_n);
    const uint y0 = grp * swz;
    const uint rows = min(swz, tiles_m - y0);
    const uint tx = rem / rows;
    const uint ty = y0 + (rem - tx * rows);
    return uint2(tx, ty);
}

template <int KX, int OX, bool FULL, typename T>
static inline auto dyn_p6v_slice(thread T& t, int k, int o) {
    if constexpr (FULL) {
        return t.template slice<KX, OX>(k, o);
    } else {
        return t.slice(k, o);
    }
}

// Packed per-byte (q - Z) as int8 without cross-byte borrow (Z < 128): bit-identical to fitq_sub_z.
template <int CT> static inline uint dyn_p6v_sub_z(uint v) {
    constexpr int Z = FitqTraits<CT>::Z;
    if constexpr (Z == 128) {
        return v ^ 0x80808080u;
    } else {
        return ((v | 0x80808080u) - 0x01010101u * uint(Z)) ^ (~v & 0x80808080u);
    }
}

static inline float dyn_p6v_srow(device const ushort* s_row, uint n) { return float(as_type<half>(s_row[n])); }

// Exact Qwen4 HcWrite element (== qw4_hc_write_elem: the product of two BF16 values is exact in FP32, rA / f2bf are
// integer ops, so no contraction can change it under -ffast-math).
static inline ushort dyn_p6v_hc_elem(ushort x_bits, float yv, float inj) {
    return dyn_f2bf(dyn_bf2f(x_bits) + dyn_rA(yv * inj));
}

// Store one output element (BF16 | FP32) + optional HcWrite.
static inline void dyn_p6v_store1(device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                  constant DynFitqP6vParams& p, uint m, uint n, float v) {
    const ulong o = ulong(m) * ulong(p.y_stride) + ulong(n);
    if ((p.flags & DYN_P6V_OUT_F32) != 0u) {
        reinterpret_cast<device float*>(y)[o] = v;
        return;
    }
    const ushort b = dyn_f2bf(v);
    reinterpret_cast<device ushort*>(y)[o] = b;
    if ((p.flags & DYN_P6V_HC) != 0u) {
        const float yv = dyn_bf2f(b);
        for (uint s = 0u; s < p.hc_count; ++s) {
            const ulong xi = ulong(m) * ulong(p.hc_row_stride) + ulong(s) * ulong(p.N) + ulong(n);
            hc_x[xi] = dyn_p6v_hc_elem(hc_x[xi], yv, dyn_bf2f(hc_inj[ulong(m) * ulong(p.inj_stride) + s]));
        }
    }
}

// Store 4 consecutive output columns n .. n + 3 of row m (rot_out = 128 path; n % 4 == 0, strides % 4 == 0).
static inline void dyn_p6v_store4(device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                  constant DynFitqP6vParams& p, uint m, uint n, float4 v) {
    const ulong o = ulong(m) * ulong(p.y_stride) + ulong(n);
    if ((p.flags & DYN_P6V_OUT_F32) != 0u) {
        *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(y) + o) = v;
        return;
    }
    const ushort4 b = ushort4(dyn_f2bf(v.x), dyn_f2bf(v.y), dyn_f2bf(v.z), dyn_f2bf(v.w));
    *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(y) + o) = b;
    if ((p.flags & DYN_P6V_HC) != 0u) {
        const float4 yv = float4(dyn_bf2f(b.x), dyn_bf2f(b.y), dyn_bf2f(b.z), dyn_bf2f(b.w));
        for (uint s = 0u; s < p.hc_count; ++s) {
            const float inj = dyn_bf2f(hc_inj[ulong(m) * ulong(p.inj_stride) + s]);
            device ushort4* xp = reinterpret_cast<device ushort4*>(
                hc_x + ulong(m) * ulong(p.hc_row_stride) + ulong(s) * ulong(p.N) + ulong(n));
            const ushort4 xo = *xp;
            *xp = ushort4(dyn_p6v_hc_elem(xo.x, yv.x, inj), dyn_p6v_hc_elem(xo.y, yv.y, inj),
                          dyn_p6v_hc_elem(xo.z, yv.z, inj), dyn_p6v_hc_elem(xo.w, yv.w, inj));
        }
    }
}

// Scale epilogue in place: acc <- ((acc - dc * rs[m]) * unit) * f16(s_row[n]) on the valid (m < M, n < N) elements.
template <bool FULL, typename CT>
static inline void dyn_p6v_scale(thread CT& acc, device const ushort* s_row, device const float* rs,
                                 constant DynFitqP6vParams& p, uint m0, uint n0) {
    const bool use_rs = (p.flags & DYN_P6V_RS) != 0u;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint m = m0 + uint(c[1]);
            if (FULL || (m < p.M && n < p.N)) {
                float a = acc[i];
                if (use_rs) {
                    a -= p.dc * rs[m];
                }
                acc[i] = (a * p.unit) * dyn_p6v_srow(s_row, n);
            }
        }
    }
}

// Output transform + store of the scaled tile. rot_out = 128 needs BN = 128 (one rotation block per N tile).
// `stage` >= 16 x BN floats of threadgroup memory (callers alias it with their K-loop staging).
template <uint BM, uint BN, uint NSG, bool FULL, typename CT>
static inline void dyn_p6v_store_tile(thread CT& acc, device const uint* out_signs, device void* y, device ushort* hc_x,
                                      device const ushort* hc_inj, constant DynFitqP6vParams& p, uint m0, uint n0,
                                      threadgroup float* stage, uint sg, uint lane) {
    if (BN == 128u && p.rot_out == 128u) {
        const uint mrows = min(BM, p.M - m0);
        const uint npass = (mrows + 15u) / 16u;
        constexpr uint RPS = 16u / NSG;  // rows per simdgroup per pass
        for (uint pass = 0u; pass < npass; ++pass) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto c = acc.get_multidimensional_index(i);
                    const uint ml = uint(c[1]);
                    if (ml >= 16u * pass && ml < 16u * pass + 16u) {
                        stage[(ml - 16u * pass) * 128u + uint(c[0])] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < RPS; ++q) {
                const uint rr = RPS * sg + q;
                const uint ml = 16u * pass + rr;
                if (ml < mrows) {  // simdgroup-uniform
                    const float4 o = dyn_nax_rot_row(stage + rr * 128u, out_signs, n0, lane);
                    dyn_p6v_store4(y, hc_x, hc_inj, p, m0 + ml, n0 + 4u * lane, o);
                }
            }
        }
        return;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint m = m0 + uint(c[1]);
            if (FULL || (m < p.M && n < p.N)) {
                dyn_p6v_store1(y, hc_x, hc_inj, p, m, n, acc[i]);
            }
        }
    }
}

// rot_out = 1 interior tiles without HcWrite: cooperative tile stores (BF16 via a bfloat destination tensor, FP32 direct).
template <uint BM, uint BN, typename CT, typename OP, typename SA, typename SB>
static inline bool dyn_p6v_coop_store(thread CT& acc, thread OP& op, thread SA& sA0, thread SB& sB0, device void* y,
                                      constant DynFitqP6vParams& p, uint m0, uint n0) {
    if (p.rot_out == 128u || (p.flags & DYN_P6V_HC) != 0u || (p.y_stride & 7u) != 0u) {
        return false;
    }
    if ((p.flags & DYN_P6V_OUT_F32) != 0u) {
        tensor<device float, dextents<int, 2>, tensor_inline> tY(reinterpret_cast<device float*>(y),
                                                                 dextents<int, 2>(int(p.N), int(p.M)),
                                                                 array<int, 2>{1, int(p.y_stride)});
        auto sY = tY.template slice<int(BN), int(BM)>(int(n0), int(m0));
        acc.store(sY);
        return true;
    }
    auto cb = op.template get_destination_cooperative_tensor<SA, SB, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            cb[i] = bfloat(acc[i]);
        }
    }
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tY(reinterpret_cast<device bfloat*>(y),
                                                              dextents<int, 2>(int(p.N), int(p.M)),
                                                              array<int, 2>{1, int(p.y_stride)});
    auto sY = tY.template slice<int(BN), int(BM)>(int(n0), int(m0));
    cb.store(sY);
    return true;
}

// Tile coordinates (swizzled); returns false for out-of-range threadgroups (threadgroup-uniform).
template <uint BM, uint BN>
static inline bool dyn_p6v_tile(constant DynFitqP6vParams& p, uint2 tg, thread uint& m0, thread uint& n0,
                                thread bool& full) {
    const uint tiles_m = (p.M + BM - 1u) / BM;
    const uint tiles_n = (p.N + BN - 1u) / BN;
    const uint2 t = dyn_p6v_swizzle(tg, tiles_m, tiles_n, p.swz);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return false;
    }
    m0 = t.y * BM;
    n0 = t.x * BN;
    full = m0 + BM <= p.M && n0 + BN <= p.N;
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// bfloat x' (device) x {int8_t | uint8_t} W (device): multiply_accumulate over K in 128-wide static chunks.
// ---------------------------------------------------------------------------------------------------------
template <typename TBW, uint BM, uint BN, uint NSG, bool FULL>
static inline void dyn_p6v_bf_dev_tile(device const uchar* w, device const ushort* s_row, device const uint* out_signs,
                                       device const void* a, device const float* rs, device void* y,
                                       device ushort* hc_x, device const ushort* hc_inj, constant DynFitqP6vParams& p,
                                       uint m0, uint n0, threadgroup float* stage, uint sg, uint lane) {
    using namespace mpp::tensor_ops;
    constexpr int BK = 128;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TBW, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(a)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<device TBW*>(const_cast<device uchar*>(w)), dextents<int, 2>(int(p.K), int(p.N)),
           array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto sA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, 0, int(m0));
    auto sB0 = dyn_p6v_slice<BK, int(BN), FULL>(tB, 0, int(n0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint k = 0u; k < p.K; k += uint(BK)) {
        auto tA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, int(k), int(m0));
        auto tB0 = dyn_p6v_slice<BK, int(BN), FULL>(tB, int(k), int(n0));
        op.run(tA0, tB0, acc);
    }
    dyn_p6v_scale<FULL>(acc, s_row, rs, p, m0, n0);
    if (FULL && dyn_p6v_coop_store<BM, BN>(acc, op, sA0, sB0, y, p, m0, n0)) {
        return;
    }
    dyn_p6v_store_tile<BM, BN, NSG, FULL>(acc, out_signs, y, hc_x, hc_inj, p, m0, n0, stage, sg, lane);
}

#define DYN_P6V_GEMM_ARGS                                                                                          \
    device const uchar *w [[buffer(0)]], device const ushort *s_row [[buffer(1)]],                                 \
        device const uint *out_signs [[buffer(2)]], device const void *a [[buffer(3)]],                            \
        device const float *rs [[buffer(4)]], device const float *s_x [[buffer(5)]], device void *y [[buffer(6)]], \
        device ushort *hc_x [[buffer(7)]], device const ushort *hc_inj [[buffer(8)]],                              \
        constant DynFitqP6vParams &p [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],                     \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

#define DYN_P6V_BF_DEV_KERNEL(NAME, TBW, BM, BN, NSG)                                                             \
    kernel void dyn_fitq_p6v_##NAME(DYN_P6V_GEMM_ARGS) {                                                           \
        threadgroup float stage[16u * BN];                                                                         \
        (void)s_x;                                                                                                 \
        uint m0 = 0u, n0 = 0u;                                                                                     \
        bool full = false;                                                                                         \
        if (!dyn_p6v_tile<BM, BN>(p, tg, m0, n0, full)) {                                                          \
            return;                                                                                                \
        }                                                                                                          \
        if (full) {                                                                                                \
            dyn_p6v_bf_dev_tile<TBW, BM, BN, NSG, true>(w, s_row, out_signs, a, rs, y, hc_x, hc_inj, p, m0, n0,    \
                                                        stage, sg, lane);                                          \
        } else {                                                                                                   \
            dyn_p6v_bf_dev_tile<TBW, BM, BN, NSG, false>(w, s_row, out_signs, a, rs, y, hc_x, hc_inj, p, m0, n0,   \
                                                         stage, sg, lane);                                         \
        }                                                                                                          \
    }

DYN_P6V_BF_DEV_KERNEL(bf_i8_bm64n128, int8_t, 64u, 128u, 8u)
DYN_P6V_BF_DEV_KERNEL(bf_i8_bm64n64, int8_t, 64u, 64u, 4u)
DYN_P6V_BF_DEV_KERNEL(bf_i8_bm16n128, int8_t, 16u, 128u, 4u)
DYN_P6V_BF_DEV_KERNEL(bf_i8_bm16n64, int8_t, 16u, 64u, 4u)
DYN_P6V_BF_DEV_KERNEL(bf_u8_bm64n128, uint8_t, 64u, 128u, 8u)
DYN_P6V_BF_DEV_KERNEL(bf_u8_bm64n64, uint8_t, 64u, 64u, 4u)
DYN_P6V_BF_DEV_KERNEL(bf_u8_bm16n128, uint8_t, 16u, 128u, 4u)
DYN_P6V_BF_DEV_KERNEL(bf_u8_bm16n64, uint8_t, 16u, 64u, 4u)
// Measured losers (removed, fleetq #20191 / #20194, M = 2048 full chain): a 128 x 128 / 8-simdgroup tile was 1.20x - 1.30x
// slower than bm64n128 on every Qwen4 shape; a BF16 decode-once scratch + bfloat x bfloat GEMM was 1.03x - 1.10x slower
// than bfloat x int8 (the mixed operand pair is not the NAX bottleneck).

// ---------------------------------------------------------------------------------------------------------
// bfloat x' (device) x int8 W staged in threadgroup memory by an in-kernel cooperative trellis decode.
// BK = 64: wt = [BN][64] int8 (8 KiB at BN = 128). One 16 x 16 tile per simdgroup iteration (simdgroup-uniform loop).
// ---------------------------------------------------------------------------------------------------------
#define DYN_P6V_SBK 64u

template <int CT, uint BN, uint NSG>
static inline void dyn_p6v_stage_b(threadgroup int8_t* wt, device const uint* streams, uint K, uint nrow0, uint ncols,
                                   uint k0, thread const FitqLaneMap& lm, uint sg, uint lane) {
    constexpr uint TK = DYN_P6V_SBK / 16u;
    const uint ntiles = (ncols / 16u) * TK;
    for (uint i = sg; i < ntiles; i += NSG) {
        const uint tn = i / TK;
        const uint tk = i - tn * TK;
        const uint2 v = fitq_fetch_tile_sg<CT>(streams, K, nrow0 / 16u + tn, k0 / 16u + tk, lm, lane);
        *reinterpret_cast<threadgroup uint2*>(wt + (tn * 16u + (lane & 15u)) * DYN_P6V_SBK + tk * 16u +
                                              8u * (lane >> 4)) = uint2(dyn_p6v_sub_z<CT>(v.x), dyn_p6v_sub_z<CT>(v.y));
    }
}

template <int CT, uint BM, uint BN, uint NSG, bool FULL>
static inline void dyn_p6v_bf_stg_tile(device const uint* streams, device const ushort* s_row,
                                       device const uint* out_signs, device const void* a, device const float* rs,
                                       device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                       constant DynFitqP6vParams& p, uint m0, uint n0, threadgroup int8_t* wt,
                                       uint sg, uint lane) {
    using namespace mpp::tensor_ops;
    constexpr int BK = int(DYN_P6V_SBK);
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(a)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(wt, dextents<int, 2>(BK, int(BN)), array<int, 2>{1, BK});
    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto sA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, 0, int(m0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), TBT, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    const FitqLaneMap lm = fitq_lane_map<CT>(lane);
    const uint ncols = min(BN, p.N - n0);
    for (uint k = 0u; k < p.K; k += uint(BK)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dyn_p6v_stage_b<CT, BN, NSG>(wt, streams, p.K, n0, ncols, k, lm, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, int(k), int(m0));
        op.run(tA0, tB, acc);
    }
    dyn_p6v_scale<FULL>(acc, s_row, rs, p, m0, n0);
    if (FULL && dyn_p6v_coop_store<BM, BN>(acc, op, sA0, tB, y, p, m0, n0)) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the epilogue stage aliases wt
    dyn_p6v_store_tile<BM, BN, NSG, FULL>(acc, out_signs, y, hc_x, hc_inj, p, m0, n0,
                                          reinterpret_cast<threadgroup float*>(wt), sg, lane);
}

#define DYN_P6V_BF_STG_KERNEL(SUF, CT, TILE, BM, BN, NSG)                                                         \
    kernel void dyn_fitq_p6v_bf_stg_##SUF##_##TILE(DYN_P6V_GEMM_ARGS) {                                            \
        threadgroup uint tg_raw[(16u * BN * 4u > BN * DYN_P6V_SBK ? 16u * BN * 4u : BN * DYN_P6V_SBK) / 4u];     \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                    \
        (void)s_x;                                                                                                 \
        device const uint* streams = reinterpret_cast<device const uint*>(w);                                     \
        uint m0 = 0u, n0 = 0u;                                                                                     \
        bool full = false;                                                                                         \
        if (!dyn_p6v_tile<BM, BN>(p, tg, m0, n0, full)) {                                                          \
            return;                                                                                                \
        }                                                                                                          \
        if (full) {                                                                                                \
            dyn_p6v_bf_stg_tile<CT, BM, BN, NSG, true>(streams, s_row, out_signs, a, rs, y, hc_x, hc_inj, p, m0,   \
                                                       n0, wt, sg, lane);                                          \
        } else {                                                                                                   \
            dyn_p6v_bf_stg_tile<CT, BM, BN, NSG, false>(streams, s_row, out_signs, a, rs, y, hc_x, hc_inj, p, m0,  \
                                                        n0, wt, sg, lane);                                         \
        }                                                                                                          \
    }

#define DYN_P6V_BF_STG_CODE(SUF, CT)                                     \
    DYN_P6V_BF_STG_KERNEL(SUF, CT, bm64n128, 64u, 128u, 8u)              \
    DYN_P6V_BF_STG_KERNEL(SUF, CT, bm64n64, 64u, 64u, 4u)                \
    DYN_P6V_BF_STG_KERNEL(SUF, CT, bm16n128, 16u, 128u, 4u)              \
    DYN_P6V_BF_STG_KERNEL(SUF, CT, bm16n64, 16u, 64u, 4u)

DYN_P6V_BF_STG_CODE(t2, DYN_FITQ_CT_T2)
DYN_P6V_BF_STG_CODE(t2p5, DYN_FITQ_CT_T2P5)
DYN_P6V_BF_STG_CODE(t3, DYN_FITQ_CT_T3)
DYN_P6V_BF_STG_CODE(t3p5, DYN_FITQ_CT_T3P5)
DYN_P6V_BF_STG_CODE(t4, DYN_FITQ_CT_T4)
DYN_P6V_BF_STG_CODE(t5, DYN_FITQ_CT_T5)
DYN_P6V_BF_STG_CODE(t6, DYN_FITQ_CT_T6)
DYN_P6V_BF_STG_CODE(plain8, DYN_FITQ_CT_PLAIN8)

// ---------------------------------------------------------------------------------------------------------
// A8: int8 q (device) x int8 W (device scratch), one exact int32 128-block per NAX step into a cooperative `int`
// partial, folded into the cooperative FP32 accumulator: acc += s_x[m, blk] * float(part). s_x of the whole tile is
// preloaded once into threadgroup memory ([nb][BM] floats, nb = K / 128 <= 32 => <= 8 KiB at BM = 64), aliased by the
// epilogue stage after the K loop. The Δc correction uses rs = rsq[m] = Σ_blk s_x * qsum (flag RS).
// ---------------------------------------------------------------------------------------------------------
#define DYN_P6V_A8_MAX_NB 32u

template <uint BM, uint BN, uint NSG, bool FULL>
static inline void dyn_p6v_a8_tile(device const uchar* w, device const ushort* s_row, device const uint* out_signs,
                                   device const void* a, device const float* rs, device const float* s_x,
                                   device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                   constant DynFitqP6vParams& p, uint m0, uint n0, threadgroup float* tsx, uint sg,
                                   uint lane) {
    using namespace mpp::tensor_ops;
    constexpr int BK = int(DYN_P6V_QB);
    using TAT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device int8_t*>(const_cast<device void*>(a)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<device int8_t*>(const_cast<device uchar*>(w)), dextents<int, 2>(int(p.K), int(p.N)),
           array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto sA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, 0, int(m0));
    auto sB0 = dyn_p6v_slice<BK, int(BN), FULL>(tB, 0, int(n0));
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    const uint nb = p.nb;
    const uint tid = sg * 32u + lane;
    for (uint i = tid; i < nb * BM; i += 32u * NSG) {  // row-coalesced: adjacent threads read adjacent blocks of a row
        const uint r = i / nb;
        const uint b = i - r * nb;
        const uint m = m0 + r;
        tsx[b * BM + r] = (FULL || m < p.M) ? s_x[ulong(m) * ulong(nb) + b] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < nb; ++b) {
        auto tA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, int(b * DYN_P6V_QB), int(m0));
        auto tB0 = dyn_p6v_slice<BK, int(BN), FULL>(tB, int(b * DYN_P6V_QB), int(n0));
        op.run(tA0, tB0, part);
        threadgroup const float* sxb = tsx + b * BM;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const uint ml = uint(part.get_multidimensional_index(i)[1]);
                acc[i] = fma(sxb[ml], float(part[i]), acc[i]);
            }
        }
    }
    dyn_p6v_scale<FULL>(acc, s_row, rs, p, m0, n0);
    if (FULL && dyn_p6v_coop_store<BM, BN>(acc, op, sA0, sB0, y, p, m0, n0)) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the epilogue stage aliases tsx
    dyn_p6v_store_tile<BM, BN, NSG, FULL>(acc, out_signs, y, hc_x, hc_inj, p, m0, n0, tsx, sg, lane);
}

#define DYN_P6V_A8_KERNEL(TILE, BM, BN, NSG)                                                                       \
    kernel void dyn_fitq_p6v_a8_i8_##TILE(DYN_P6V_GEMM_ARGS) {                                                     \
        threadgroup float tsx[(16u * BN > DYN_P6V_A8_MAX_NB * BM) ? 16u * BN : DYN_P6V_A8_MAX_NB * BM];           \
        uint m0 = 0u, n0 = 0u;                                                                                     \
        bool full = false;                                                                                         \
        if (!dyn_p6v_tile<BM, BN>(p, tg, m0, n0, full)) {                                                          \
            return;                                                                                                \
        }                                                                                                          \
        if (full) {                                                                                                \
            dyn_p6v_a8_tile<BM, BN, NSG, true>(w, s_row, out_signs, a, rs, s_x, y, hc_x, hc_inj, p, m0, n0, tsx,   \
                                               sg, lane);                                                          \
        } else {                                                                                                   \
            dyn_p6v_a8_tile<BM, BN, NSG, false>(w, s_row, out_signs, a, rs, s_x, y, hc_x, hc_inj, p, m0, n0, tsx,  \
                                                sg, lane);                                                         \
        }                                                                                                          \
    }

DYN_P6V_A8_KERNEL(bm64n128, 64u, 128u, 8u)
DYN_P6V_A8_KERNEL(bm64n64, 64u, 64u, 4u)
DYN_P6V_A8_KERNEL(bm16n128, 16u, 128u, 4u)

// ---------------------------------------------------------------------------------------------------------
// plain8 lm_head greedy argmax (BM = 16 x BN = 64, 128 threads, bfloat x' x uint8 u8 direct, rot_out = 1).
// The scaled FP32 tile (identical to what the FP32 store would write) is reduced per row to (max, lowest id of max):
//   y = partials: FP32 vals [M, T] then u32 ids [M, T] right behind them (T = ceil(N / 64)).
// ---------------------------------------------------------------------------------------------------------
static inline bool dyn_p6v_argmax_better(float v, uint i, float best, uint best_i) {
    return v > best || (v == best && i < best_i);
}

template <bool FULL>
static inline void dyn_p6v_argmax_tile(device const uchar* w, device const ushort* s_row, device const void* a,
                                       device const float* rs, device void* y, constant DynFitqP6vParams& p, uint m0,
                                       uint n0, uint tile, threadgroup float* tg, uint sg, uint lane) {
    using namespace mpp::tensor_ops;
    constexpr int BK = 128;
    constexpr uint BM = 16u, BN = 64u;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device uint8_t, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(a)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<device uint8_t*>(const_cast<device uchar*>(w)), dextents<int, 2>(int(p.K), int(p.N)),
           array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, 0, int(m0));
    auto sB0 = dyn_p6v_slice<BK, int(BN), FULL>(tB, 0, int(n0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint k = 0u; k < p.K; k += uint(BK)) {
        auto tA0 = dyn_p6v_slice<BK, int(BM), FULL>(tA, int(k), int(m0));
        auto tB0 = dyn_p6v_slice<BK, int(BN), FULL>(tB, int(k), int(n0));
        op.run(tA0, tB0, acc);
    }
    dyn_p6v_scale<FULL>(acc, s_row, rs, p, m0, n0);
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            tg[uint(c[1]) * BN + uint(c[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    const uint row = tid >> 3;  // 16 rows x 8 threads; each thread scans 8 ascending columns
    const uint sub = tid & 7u;
    float best = -FLT_MAX;
    uint best_i = 0xFFFFFFFFu;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 8u; ++j) {
        const uint cn = sub * 8u + j;
        const uint n = n0 + cn;
        if (n < p.N) {
            const float v = tg[row * BN + cn];
            if (dyn_p6v_argmax_better(v, n, best, best_i)) {
                best = v;
                best_i = n;
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint off = 1u; off < 8u; off <<= 1) {
        const float ov = simd_shuffle_xor(best, ushort(off));
        const uint oi = simd_shuffle_xor(best_i, ushort(off));
        if (dyn_p6v_argmax_better(ov, oi, best, best_i)) {
            best = ov;
            best_i = oi;
        }
    }
    const uint m = m0 + row;
    if (sub == 0u && m < p.M) {
        const uint T = (p.N + BN - 1u) / BN;
        device float* pv = reinterpret_cast<device float*>(y);
        device uint* pi = reinterpret_cast<device uint*>(pv + ulong(p.M) * ulong(T));
        pv[ulong(m) * ulong(T) + tile] = best;
        pi[ulong(m) * ulong(T) + tile] = best_i;
    }
}

kernel void dyn_fitq_p6v_bf_u8_bm16n64_argmax(DYN_P6V_GEMM_ARGS) {
    threadgroup float tgr[16u * 64u];
    (void)out_signs;
    (void)s_x;
    (void)hc_x;
    (void)hc_inj;
    uint m0 = 0u, n0 = 0u;
    bool full = false;
    if (!dyn_p6v_tile<16u, 64u>(p, tg, m0, n0, full)) {
        return;
    }
    if (full) {
        dyn_p6v_argmax_tile<true>(w, s_row, a, rs, y, p, m0, n0, n0 / 64u, tgr, sg, lane);
    } else {
        dyn_p6v_argmax_tile<false>(w, s_row, a, rs, y, p, m0, n0, n0 / 64u, tgr, sg, lane);
    }
}

// Stage 2: one 1024-thread threadgroup per row reduces `blocks` (value, id) candidates in the exact greedy total order
// (larger value wins, exact tie => lowest id). flags bit0: implicit ids (vals = raw FP32 logits, id = index).
struct DynFitqP6vArgmaxParams {
    uint rows, blocks, row_stride, flags;
};

kernel void dyn_fitq_p6v_argmax_blocks(device const float* vals [[buffer(0)]], device const uint* ids [[buffer(1)]],
                                       device uint* out_id [[buffer(2)]], device float* out_val [[buffer(3)]],
                                       constant DynFitqP6vArgmaxParams& p [[buffer(4)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    threadgroup float tv[32];
    threadgroup uint ti[32];
    const bool implicit_ids = (p.flags & 1u) != 0u;
    const ulong base = ulong(row) * ulong(p.row_stride);
    float best = -FLT_MAX;
    uint best_i = 0xFFFFFFFFu;
    for (uint b = tid; b < p.blocks; b += 1024u) {
        const float v = vals[base + b];
        const uint i = implicit_ids ? b : ids[base + b];
        if (dyn_p6v_argmax_better(v, i, best, best_i)) {
            best = v;
            best_i = i;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(best, ushort(off));
        const uint oi = simd_shuffle_xor(best_i, ushort(off));
        if (dyn_p6v_argmax_better(ov, oi, best, best_i)) {
            best = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        tv[sg] = best;
        ti[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best = tv[lane];
        best_i = ti[lane];
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best, ushort(off));
            const uint oi = simd_shuffle_xor(best_i, ushort(off));
            if (dyn_p6v_argmax_better(ov, oi, best, best_i)) {
                best = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            out_id[row] = best_i;
            out_val[row] = best;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Decode once: packed streams (or plain8 u8) -> row-major int8 `q - z_ct` [N, K].
// Grid (K / 64, N / 16) x 128 threads: simdgroup sg decodes the 16 x 16 tile (n-tile tg.y, k-tile 4 * tg.x + sg).
// Buffers: 0 streams | 1 out int8 [N, K] | 2 DynFitqP6vParams (N, K).
// ---------------------------------------------------------------------------------------------------------
template <int CT>
static inline void dyn_p6v_decode(device const uint* streams, device uchar* out, constant DynFitqP6vParams& p, uint2 tg,
                                  uint sg, uint lane) {
    const uint nt = tg.y;
    const uint kt = 4u * tg.x + sg;
    if (nt * 16u >= p.N || kt * 16u >= p.K) {
        return;  // simdgroup-uniform
    }
    const FitqLaneMap lm = fitq_lane_map<CT>(lane);
    const uint2 v = fitq_fetch_tile_sg<CT>(streams, p.K, nt, kt, lm, lane);
    *reinterpret_cast<device uint2*>(out + ulong(nt * 16u + (lane & 15u)) * ulong(p.K) + kt * 16u + 8u * (lane >> 4)) =
        uint2(dyn_p6v_sub_z<CT>(v.x), dyn_p6v_sub_z<CT>(v.y));
}

#define DYN_P6V_DECODE_KERNEL(SUF, CT)                                                                             \
    kernel void dyn_fitq_p6v_decode_##SUF(device const uint* streams [[buffer(0)]], device uchar* out [[buffer(1)]], \
                                          constant DynFitqP6vParams& p [[buffer(2)]],                              \
                                          uint2 tg [[threadgroup_position_in_grid]],                               \
                                          uint sg [[simdgroup_index_in_threadgroup]],                              \
                                          uint lane [[thread_index_in_simdgroup]]) {                               \
        dyn_p6v_decode<CT>(streams, out, p, tg, sg, lane);                                                         \
    }

DYN_P6V_DECODE_KERNEL(t2, DYN_FITQ_CT_T2)
DYN_P6V_DECODE_KERNEL(t2p5, DYN_FITQ_CT_T2P5)
DYN_P6V_DECODE_KERNEL(t3, DYN_FITQ_CT_T3)
DYN_P6V_DECODE_KERNEL(t3p5, DYN_FITQ_CT_T3P5)
DYN_P6V_DECODE_KERNEL(t4, DYN_FITQ_CT_T4)
DYN_P6V_DECODE_KERNEL(t5, DYN_FITQ_CT_T5)
DYN_P6V_DECODE_KERNEL(t6, DYN_FITQ_CT_T6)
DYN_P6V_DECODE_KERNEL(plain8, DYN_FITQ_CT_PLAIN8)

// ---------------------------------------------------------------------------------------------------------
// A8 input rotation + quantisation: x' = Ĥ_B(σ ⊙ x) in FP32 registers, then per 128-block (DYN_P6V_QB):
//   s = amax / 127, q = clamp(rne(x' / s), -127, 127) (s = 0 => q = 0), s_x[r, blk] = s, rsq[r] = Σ_blk s * Σ q.
// One simdgroup per row (8 rows per 256-thread threadgroup). Buffers: 0 x BF16 | 1 sign bits | 2 q I8 [rows, out_stride]
// | 3 s_x F32 [rows, cols / 128] | 4 rsq F32 [rows] | 5 DynFitqP6vRotParams.
// ---------------------------------------------------------------------------------------------------------
struct DynFitqP6vRotParams {
    uint rows, cols, x_stride, out_stride, flags, pad0, pad1, pad2;
};

template <uint B>
static inline void dyn_p6v_rot_block(device const ushort* xr, device const uint* signs, bool use_signs, uint base,
                                     uint lane, thread float* v) {
    if constexpr (B == 2048u) {
        _Pragma("clang loop unroll(full)")
        for (uint ih = 0u; ih < 16u; ++ih) {
            const uint nib = use_signs ? dyn_wht2048_sign_nib(signs, base, ih, lane) : 0u;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                v[4u * ih + j] = dyn_sign_apply(dyn_bf2f(xr[base + 128u * ih + 4u * lane + j]), (nib >> j) & 1u);
            }
        }
        dyn_wht2048_kron<true>(v, lane);
    } else {
        constexpr uint E = B / 32u;
        const uint sb = use_signs ? dyn_wht_lane_sign_bits<B>(signs, base, lane) : 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            v[i] = dyn_sign_apply(dyn_bf2f(xr[base + E * lane + i]), (sb >> i) & 1u);
        }
        dyn_wht_sg<B, true>(v, lane);
    }
}

// Quantise the E contiguous values of this lane in a 128-block spread over WIDTH aligned lanes (E * WIDTH == 128).
// Returns the block scale; q[E]; qsum = Σ q over the block (all WIDTH lanes agree).
template <uint E, uint WIDTH>
static inline float dyn_p6v_quant(thread const float* v, thread char* q, thread int& qsum) {
    float amax = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < E; ++i) {
        amax = max(amax, fabs(v[i]));
    }
    _Pragma("clang loop unroll(full)")
    for (uint off = 1u; off < WIDTH; off <<= 1) {
        amax = max(amax, simd_shuffle_xor(amax, ushort(off)));
    }
    const float s = amax / 127.0f;
    int ls = 0;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < E; ++i) {
        q[i] = dyn_quant_i8(v[i], s);
        ls += int(q[i]);
    }
    _Pragma("clang loop unroll(full)")
    for (uint off = 1u; off < WIDTH; off <<= 1) {
        ls += simd_shuffle_xor(ls, ushort(off));
    }
    qsum = ls;
    return s;
}

template <uint B>
static inline void dyn_p6v_rot_a8_row(device const ushort* x, device const uint* signs, device char* q,
                                      device float* s_x, device float* rsq, constant DynFitqP6vRotParams& p, uint row,
                                      uint lane) {
    const bool use_signs = (p.flags & 1u) != 0u;
    const uint nb = p.cols / DYN_P6V_QB;
    device const ushort* xr = x + ulong(row) * ulong(p.x_stride);
    device char* qo = q + ulong(row) * ulong(p.out_stride);
    device float* sxr = s_x + ulong(row) * ulong(nb);
    float rsum = 0.0f;
    for (uint base = 0u; base < p.cols; base += B) {
        if constexpr (B == 2048u) {
            float v[64];
            dyn_p6v_rot_block<2048u>(xr, signs, use_signs, base, lane, v);
            _Pragma("clang loop unroll(full)")
            for (uint ih = 0u; ih < 16u; ++ih) {  // 128-block ih: lane values 4 * lane .. + 3 (Kronecker layout)
                char qq[4];
                int qs = 0;
                const float s = dyn_p6v_quant<4u, 32u>(v + 4u * ih, qq, qs);
                *reinterpret_cast<device char4*>(qo + base + 128u * ih + 4u * lane) = char4(qq[0], qq[1], qq[2], qq[3]);
                if (lane == 0u) {
                    sxr[(base + 128u * ih) / DYN_P6V_QB] = s;
                }
                rsum += s * float(qs);
            }
        } else {
            constexpr uint E = B / 32u;           // contiguous values per lane
            constexpr uint W = DYN_P6V_QB / E;    // lanes per 128-block (B = 128: 32, B = 256: 16)
            float v[E];
            dyn_p6v_rot_block<B>(xr, signs, use_signs, base, lane, v);
            char qq[E];
            int qs = 0;
            const float s = dyn_p6v_quant<E, W>(v, qq, qs);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < E; i += 4u) {
                *reinterpret_cast<device char4*>(qo + base + E * lane + i) = char4(qq[i], qq[i + 1], qq[i + 2], qq[i + 3]);
            }
            if ((lane % W) == 0u) {
                sxr[(base + E * lane) / DYN_P6V_QB] = s;
            }
            const float c = s * float(qs);
            float tot = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 32u / W; ++h) {  // blocks ascending
                tot += simd_shuffle(c, ushort(h * W));
            }
            rsum += tot;
        }
    }
    if (lane == 0u) {
        rsq[row] = rsum;
    }
}

#define DYN_P6V_ROT_A8_KERNEL(B)                                                                                   \
    kernel void dyn_fitq_p6v_rot_a8_b##B(device const ushort* x [[buffer(0)]], device const uint* signs [[buffer(1)]], \
                                         device char* q [[buffer(2)]], device float* s_x [[buffer(3)]],            \
                                         device float* rsq [[buffer(4)]],                                          \
                                         constant DynFitqP6vRotParams& p [[buffer(5)]],                            \
                                         uint tg [[threadgroup_position_in_grid]],                                 \
                                         uint sg [[simdgroup_index_in_threadgroup]],                               \
                                         uint lane [[thread_index_in_simdgroup]]) {                                \
        const uint row = tg * 8u + sg;                                                                             \
        if (row >= p.rows) {                                                                                       \
            return;                                                                                                \
        }                                                                                                          \
        dyn_p6v_rot_a8_row<B##u>(x, signs, q, s_x, rsq, p, row, lane);                                             \
    }

DYN_P6V_ROT_A8_KERNEL(128)
DYN_P6V_ROT_A8_KERNEL(256)
DYN_P6V_ROT_A8_KERNEL(2048)

// ---------------------------------------------------------------------------------------------------------
// Standalone HcWrite (== qw4_hc_write): X[r, s*N + c] <- rA(X + rA(y[r, c] * inj[r, s])), s < hc_count.
// Buffers: 0 X BF16 | 1 y BF16 [M, y_stride] | 2 inj BF16 [M, inj_stride] | 3 DynFitqP6vParams (M, N, y_stride, hc_*).
// Grid (ceil(N / 256), M) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void dyn_fitq_p6v_hc_write(device ushort* hx [[buffer(0)]], device const ushort* y [[buffer(1)]],
                                  device const ushort* inj [[buffer(2)]], constant DynFitqP6vParams& p [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.N || r >= p.M) {
        return;
    }
    const float yv = dyn_bf2f(y[ulong(r) * ulong(p.y_stride) + c]);
    for (uint s = 0u; s < p.hc_count; ++s) {
        const ulong xi = ulong(r) * ulong(p.hc_row_stride) + ulong(s) * ulong(p.N) + c;
        hx[xi] = dyn_p6v_hc_elem(hx[xi], yv, dyn_bf2f(inj[ulong(r) * ulong(p.inj_stride) + s]));
    }
}

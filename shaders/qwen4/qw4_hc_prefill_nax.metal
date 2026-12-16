// shaders/qwen4/qw4_hc_prefill_nax.metal — P6o fused HcRead on the M5 NAX (compiled -ffast-math by file name).
//
// Contract §3.2 HcRead (rounding points exactly those of the IEEE chain in qw4_norm_hc.metal):
//     N = hc_norm(X)                                         [qw4_rmsnorm, unchanged, separate dispatch]
//     a     = rA(silu(rA(rA(W_dn . N) / hc)))                [qw4_hc_down_act_nax_*]   (no `d` round trip)
//     inj_s = 2 rA(sigmoid(rA(rA(W_inj_s . N) / hc)))        [qw4_hc_inj_act_nax_p6o*] (no `inj_raw` round trip)
//     u_s   = rA(W_up[s*D + d] . a);  M_s = rA(sigmoid(u_s));  P_s = rA(M_s * N[s*D + d])
//     x_in  = rA((P_0 + .. + P_{hc-1}) / hc)   (FP32 from 0, ascending s)   [qw4_hc_up_mix_nax_*] (no `u` round trip)
// Chain (Qwen4NaxKernels::hc_read_nax): rmsnorm | barrier | down + inj | barrier | up-mix (+ tap, + WHT-128 xt).
//
// Bit exactness vs the 6-dispatch NAX hc_read of qwen4_graph.cpp (rmsnorm | dense down | IEEE GEMV inj |
// qw4_hc_lowrank_act | dense up | qw4_hc_mix(_tap) / qw4_hc_mix(_tap)_wht128):
//   * T64x64 down uses the dense GEMM's descriptor / slices / zero-staging operands => same FP32 accumulators; its
//     epilogue applies the IEEE rounding points (integer RNE qw4_f2bf, precise:: silu / sigmoid / divide).
//   * up: NAX accumulation over K = rank is tile-independent (measured bit-identical across 64x64 / 32x64 / 16x64 /
//     32x128 / 16x128 tiles and 1 / 2 / 4 / 8 simdgroups), so u == the dense up GEMM's u for any up-mix variant.
//   * inj replicates the qw4_bf16_gemv(_rf) per-(row, output) chain (lane chunks c = lane, lane + 32, .. ascending,
//     8-element fma chain from 0, qw4_simd_sum, rA) + qw4_hc_act_bits(act 2).
//   * T16x64 (<= 16-row passes) runs the split-K down (qw4_hc_down_part_nax_16x64, S = 16): tolerance-exact (FP32
//     partial-sum order), per-row deterministic and independent of M. With DYNAMO_NO_P6O_HC_SPLITK=1 it is 0-bit too.
//   * WHT-128 (DynamoQ xt): qw4_hc_mix_wht128_body's lane layout / code in the up-mix consumers; fast-math TU =>
//     tolerance-checked (measured bit-identical) against the IEEE kernel.
//
// DRAM eliminated per call (M rows, W = hc * D): d [M, rank] write + read, inj_raw [M, hc] write + read,
// u [M, W] write + read (2 * M * W * 2 bytes = 64 MiB at M = 2048) and two dispatches + two barriers.
//
// Threadgroup memory: down / down_part / inj 0 B; up-mix 16 KiB (BM = 32) | 8 KiB (BM = 16).
// Grids:
//   down      : (ceil(rank / 64), ceil(M / BM)) x 128 threads, swizzled (qw4_nax_swizzle, p.swz_log)
//   down_part : (ceil(rank / 64), ceil(M / 16), S) x 128 threads
//   inj       : (ceil(M / RT)) x (hc_count * 32) threads (RT = 8; RT = 1 variant `_r1` for small passes)
//   up        : (D / 128, ceil(M / BM)) x (producers + 4 consumers) * 32 threads, swizzled
// Buffers:
//   down      : 0 N BF16 [M, n_stride] | 1 W_dn BF16 [rank, W] | 2 a BF16 [M, a_stride] | 3 params
//   down_part : 0 N | 1 W_dn | 2 ws F32 [S, M, rank] | 3 params
//   inj       : 0 N BF16 [M, n_stride] | 1 W_inj BF16 [hc, W]  | 2 inj BF16 [M, inj_stride] | 3 params
//   up        : 0 a | 1 W_up BF16 [W, rank] | 2 N | 3 x_in BF16 [M, out_stride] | 4 tap BF16 [M, tap_stride] (tap)
//               | 5 sign_bits U32 [D / 32] (wht128, sign_mode 1) | 6 xt BF16 | F32 [M, xt_stride] (wht128)
//               | 7 ws F32 (split-K) | 8 params

#include "qw4_nax_common.h"
#include "dyn_dq.h"

using namespace mpp::tensor_ops;

// Host twin: dynamo::qwen4::Qw4HcNaxParams (src/models/qwen4/kernels/qwen4_nax_kernels.hpp), static_assert-pinned.
struct Qw4HcNaxParams {
    uint m;           // rows M
    uint d_model;     // D (% 128 == 0)
    uint hc_count;    // streams (4), 1..8
    uint rank;        // low rank (256), % 8 == 0
    uint n_stride;    // elements between rows of N (>= hc * D, % 8 == 0)
    uint a_stride;    // elements between rows of a (>= rank, % 8 == 0)
    uint out_stride;  // elements between rows of x_in
    uint tap_stride;  // elements between rows of tap (tap variants)
    uint inj_stride;  // elements between rows of inj
    uint sign_mode;   // wht128: 0 none | 1 SIGN_BITS | 2 seeded
    uint seed_lo;
    uint seed_hi;
    uint xt_bf16;     // wht128: 1 = BF16 xt, 0 = F32 xt
    uint xt_stride;   // wht128: elements between rows of xt
    uint swz_log;     // L2 / SLC tile swizzle (down, up)
    uint splitk;      // S > 1: split-K down partials ws[S][M][rank] (F32), reduced + act1 in the up-mix prologue
};
static_assert(sizeof(Qw4HcNaxParams) == 64, "Qw4HcNaxParams layout");

constant constexpr int kQw4HcNaxBN = 64;   // NAX tile columns (== qw4_bf16_dense_prefill_nax_*)
constant constexpr uint kQw4HcInjRT = 8u;  // inj rows per threadgroup
constant constexpr uint kQw4HcSplitKMax = 16u; // max split-K S (host kHcNaxDownSplitK16)

// =========================================================================================================
// qw4_hc_down_act_nax_{64x64,16x64}: a = act1(rA(N . W_dn^T))  (== dense Store + qw4_hc_lowrank_act, 0-bit)
// =========================================================================================================
template <typename CT>
static inline void qw4_hc_down_act_elems(thread CT& ct, device ushort* a_out, constant Qw4HcNaxParams& p, uint m0,
                                         uint n0) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (!ct.is_valid_element(i)) {
            continue;
        }
        const auto c = ct.get_multidimensional_index(i);
        const uint n = n0 + uint(c[0]);
        const uint m = m0 + uint(c[1]);
        if (m >= p.m || n >= p.rank) {
            continue;
        }
        a_out[ulong(m) * p.a_stride + n] = qw4_hc_act_bits(qw4_f2bf(ct[i]), 1u, p.hc_count);
    }
}

template <int BM, int NSG>
static inline void qw4_hc_down_act(device bfloat* x, device bfloat* w, device bfloat* a_out,
                                   constant Qw4HcNaxParams& p, uint2 tg) {
    constexpr int BN = kQw4HcNaxBN;
    const uint tiles_m = (p.m + uint(BM) - 1u) / uint(BM);
    const uint tiles_n = (p.rank + uint(BN) - 1u) / uint(BN);
    const uint2 t = qw4_nax_swizzle(tg, tiles_m, tiles_n, p.swz_log);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return;
    }
    const uint m0 = t.y * uint(BM), n0 = t.x * uint(BN);
    const int M = int(p.m), N = int(p.rank), K = int(p.hc_count * p.d_model);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tX(x, dextents<int, 2>(K, M),
                                                              array<int, 2>{1, int(p.n_stride)});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(w, dextents<int, 2>(K, N), array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    device ushort* ab = reinterpret_cast<device ushort*>(a_out);
    if (int(m0) + BM <= M && int(n0) + BN <= N) {
        auto sA = tX.template slice<dynamic_extent, BM>(0, int(m0));
        auto sW = tW.template slice<dynamic_extent, BN>(0, int(n0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        if ((p.a_stride & 7u) == 0u) {
            auto cb = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    cb[i] = as_type<bfloat>(qw4_hc_act_bits(qw4_f2bf(ct[i]), 1u, p.hc_count));
                }
            }
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY(a_out, dextents<int, 2>(N, M),
                                                                      array<int, 2>{1, int(p.a_stride)});
            auto sY = tY.template slice<BN, BM>(int(n0), int(m0));
            cb.store(sY);
        } else {
            qw4_hc_down_act_elems(ct, ab, p, m0, n0);
        }
    } else {
        auto sA = tX.slice(0, int(m0));
        auto sW = tW.slice(0, int(n0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        qw4_hc_down_act_elems(ct, ab, p, m0, n0);
    }
}

kernel void qw4_hc_down_act_nax_64x64(
    device bfloat*            x     [[buffer(0)]],
    device bfloat*            w     [[buffer(1)]],
    device bfloat*            a_out [[buffer(2)]],
    constant Qw4HcNaxParams&  p     [[buffer(3)]],
    uint2                     tg    [[threadgroup_position_in_grid]])
{
    qw4_hc_down_act<64, 4>(x, w, a_out, p, tg);
}

kernel void qw4_hc_down_act_nax_16x64(
    device bfloat*            x     [[buffer(0)]],
    device bfloat*            w     [[buffer(1)]],
    device bfloat*            a_out [[buffer(2)]],
    constant Qw4HcNaxParams&  p     [[buffer(3)]],
    uint2                     tg    [[threadgroup_position_in_grid]])
{
    qw4_hc_down_act<16, 4>(x, w, a_out, p, tg);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_down_part_nax_16x64 (T16x64 small-M path): split-K down partials. Threadgroup (n tile, m tile, z) computes
// ws[z][m][n] = N[m, k0 .. k0 + K/S) . W_dn[n, k0 .. k0 + K/S) (FP32, 16 x 64 NAX tile, 4 simdgroups), k0 = z K / S.
// The rank x K = 256 x 8192 GEMM of a <= 16-row pass is 4 threadgroups unsplit (57 us at M = 16, latency-bound);
// S = 16 gives 64 threadgroups. qw4_hc_up_mix_nax_16x64* then reduces the S partials in ascending z (FP32) and applies
// act1 => a = rA(silu(rA(rA(sum_z ws) / hc))) (tolerance-exact vs the single-pass GEMM; per-row deterministic and
// independent of M). Buffers: 0 N | 1 W_dn | 2 ws F32 [S, M, rank] | 3 params.  Grid (rank / 64, ceil(M / 16), S).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_hc_down_part_nax_16x64(
    device bfloat*            x     [[buffer(0)]],
    device bfloat*            w     [[buffer(1)]],
    device float*             ws    [[buffer(2)]],
    constant Qw4HcNaxParams&  p     [[buffer(3)]],
    uint3                     tg    [[threadgroup_position_in_grid]])
{
    constexpr int BM = 16, BN = kQw4HcNaxBN;
    const uint m0 = tg.y * uint(BM), n0 = tg.x * uint(BN), z = tg.z;
    if (m0 >= p.m || n0 >= p.rank || z >= p.splitk) {
        return;
    }
    const int M = int(p.m), N = int(p.rank), K = int(p.hc_count * p.d_model), KS = K / int(p.splitk);
    const uint k0 = z * uint(KS);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tX(x + k0, dextents<int, 2>(KS, M),
                                                              array<int, 2>{1, int(p.n_stride)});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(w + k0, dextents<int, 2>(KS, N), array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    device float* wz = ws + ulong(z) * ulong(p.m) * ulong(p.rank);
    if (int(m0) + BM <= M && int(n0) + BN <= N) {
        auto sA = tX.template slice<dynamic_extent, BM>(0, int(m0));
        auto sW = tW.template slice<dynamic_extent, BN>(0, int(n0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        tensor<device float, dextents<int, 2>, tensor_inline> tY(wz, dextents<int, 2>(N, M), array<int, 2>{1, N});
        auto sY = tY.template slice<BN, BM>(int(n0), int(m0));
        ct.store(sY);
    } else {
        auto sA = tX.slice(0, int(m0));
        auto sW = tW.slice(0, int(n0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                const uint n = n0 + uint(c[0]), m = m0 + uint(c[1]);
                if (m < p.m && n < p.rank) {
                    wz[ulong(m) * p.rank + n] = ct[i];
                }
            }
        }
    }
}

// =========================================================================================================
// qw4_hc_inj_act_nax_p6o: inj[r, n] = act2(rA(N[r] . W_inj[n]))  — multi-row tiled (RT = 8 rows per threadgroup),
// one simdgroup per stream n (hc_count simdgroups), 0 B threadgroup memory. Per (row, n) arithmetic is
// qw4_bf16_gemv(_rf)'s aligned chain: lane l owns the 8-element chunks c = l, l + 32, .. (ascending), fma chain
// from 0 over e = 0..7, qw4_simd_sum xor tree, then qw4_hc_act_bits(rA(.), 2) => 0-bit == GEMV + qw4_hc_lowrank_act.
// The W_inj row chunk is loaded once per chunk and reused across the RT rows (x rows are shared by the hc
// simdgroups through L1). K = hc * D % 8 == 0; 16-byte aligned N / W_inj, n_stride % 8 == 0.
// =========================================================================================================
template <uint RT>
kernel void qw4_hc_inj_act_nax(
    device const ushort*      x     [[buffer(0)]],
    device const ushort*      w     [[buffer(1)]],
    device ushort*            inj   [[buffer(2)]],
    constant Qw4HcNaxParams&  p     [[buffer(3)]],
    uint                      tg    [[threadgroup_position_in_grid]],
    uint                      sg    [[simdgroup_index_in_threadgroup]],
    uint                      lane  [[thread_index_in_simdgroup]])
{
    const uint n    = sg;
    const uint row0 = tg * RT;
    if (n >= p.hc_count || row0 >= p.m) {
        return; // uniform per simdgroup (no barriers)
    }
    const uint R  = min(p.m - row0, RT);
    const uint K  = p.hc_count * p.d_model;
    const uint kv = K >> 3;
    device const ushort* wrow = w + ulong(n) * ulong(K);
    device const ushort* xrow = x + ulong(row0) * ulong(p.n_stride);
    float acc[RT];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RT; ++r) {
        acc[r] = 0.0f;
    }
    for (uint c = lane; c < kv; c += 32u) {
        float wf[8];
        qw4_unpack8(*reinterpret_cast<device const uint4*>(wrow + ulong(c) * 8u), wf);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            if (r < R) {
                float xf[8];
                qw4_unpack8(*reinterpret_cast<device const uint4*>(xrow + ulong(r) * ulong(p.n_stride) +
                                                                   ulong(c) * 8u), xf);
                float a = acc[r];
                _Pragma("clang loop unroll(full)")
                for (uint e = 0u; e < 8u; ++e) {
                    a = fma(wf[e], xf[e], a);
                }
                acc[r] = a;
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RT; ++r) {
        if (r < R) {
            const float s = qw4_simd_sum(acc[r]);
            if (lane == r) {
                inj[ulong(row0 + r) * p.inj_stride + n] = qw4_hc_act_bits(qw4_f2bf(s), 2u, p.hc_count);
            }
        }
    }
}

#define QW4_HC_INJ_SIG                                                                                      \
    device const ushort*, device const ushort*, device ushort*, constant Qw4HcNaxParams&, uint, uint, uint
template [[host_name("qw4_hc_inj_act_nax_p6o")]] kernel void qw4_hc_inj_act_nax<kQw4HcInjRT>(QW4_HC_INJ_SIG);
// RT = 1 (rows <= 64): M * hc simdgroups instead of M / 8 * hc (the per-(row, n) chain is unchanged => same bits).
template [[host_name("qw4_hc_inj_act_nax_p6o_r1")]] kernel void qw4_hc_inj_act_nax<1u>(QW4_HC_INJ_SIG);
#undef QW4_HC_INJ_SIG

// =========================================================================================================
// qw4_hc_up_mix_nax_{64x64,16x64}{,_tap}{,_wht128}: x_in = mix(N, rA(a . W_up^T)) without the u round trip.
// Producer / consumer threadgroup over a BM x 128 output tile (BM = 32: `_64x64`, BM = 16: `_16x64`, the host picks
// the 16-row variant for passes <= 64 rows; bit-neutral):
//   * producers: per stream one cooperative OPM x OPN NAX op (32 x 128 on 4 simdgroups | 16 x 128 on 2 simdgroups;
//     K = rank, operands straight from device) => u = rA(acc) (BF16) into a threadgroup stage buffer [SP][BM][128].
//     NAX accumulation over K is tile-independent (measured bit-identical to the dense 64x64 tile), so u is the dense
//     up GEMM's u.
//   * consumers (4 simdgroups): simdgroup c owns rows c, c + 4, .., lane l owns columns 4l .. 4l + 3 of the 128-block
//     (coalesced N loads, 8-byte x_in / tap stores; exactly qw4_hc_mix_wht128_body's lane layout):
//     M = rA(sigmoid(u)), P = rA(M * N[m, s*D + d]), FP32 acc from 0 over ascending s, x_in = rA(acc / hc).
//   * stages (SP = 1 stream each) are double-buffered: producers fill stage t while consumers drain stage t - 1,
//     one threadgroup barrier per stage.
//   * _wht128: the consumer's registers ARE the dyn_wht128_sg layout => sign + butterfly + xt store in place.
//   * split-K (p.splitk > 1): prologue reduces the down partials of the tile's rows into `a` (see down_part).
// Threadgroup memory: 2 * SP * BM * 128 * 2 B = 16 KiB (BM = 32) | 8 KiB (BM = 16).
// Grid: (D / 128, ceil(M / BM)) x (producers + 4) * 32 threads (256 | 192).  D % 128 == 0, rank % 8 == 0,
// out / tap strides % 4 == 0 for vector stores (else element stores), 16-byte aligned a / W_up / N, 8-byte x_in / tap.
// =========================================================================================================
constant constexpr uint kQw4HcUpConsumers = 4u;

template <bool FULL, int OPM, int OPN, int OPS>
static inline void qw4_hc_up_produce_op(device bfloat* a, device bfloat* w, threadgroup ushort* ub,
                                        constant Qw4HcNaxParams& p, uint mr, uint col, uint ub_row0, uint ub_col0) {
    const int M = int(p.m), K = int(p.rank), WT = int(p.hc_count * p.d_model);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(a, dextents<int, 2>(K, M),
                                                              array<int, 2>{1, int(p.a_stride)});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(w, dextents<int, 2>(K, WT), array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(OPM, OPN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OPS>> op;
    auto sW = tW.template slice<dynamic_extent, OPN>(0, int(col));
    if (FULL) {
        auto sA = tA.template slice<dynamic_extent, OPM>(0, int(mr));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                ub[(ub_row0 + uint(c[1])) * 128u + ub_col0 + uint(c[0])] = qw4_f2bf(ct[i]);
            }
        }
    } else {
        auto sA = tA.slice(0, int(mr));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                if (mr + uint(c[1]) < p.m) {
                    ub[(ub_row0 + uint(c[1])) * 128u + ub_col0 + uint(c[0])] = qw4_f2bf(ct[i]);
                }
            }
        }
    }
}

// Producer simdgroups per stream: (BM / OPM) x (128 / OPN) ops of OPS simdgroups each.
template <int BM, int OPM, int OPN, int OPS>
constexpr uint qw4_hc_up_pps() {
    return uint(BM / OPM) * uint(128 / OPN) * uint(OPS);
}

template <int BM, int SP, int OPM, int OPN, int OPS>
static inline void qw4_hc_up_produce(device bfloat* a, device bfloat* w, threadgroup ushort* ub,
                                     constant Qw4HcNaxParams& p, uint st, uint m0, uint c0, uint sg) {
    constexpr uint PPS = qw4_hc_up_pps<BM, OPM, OPN, OPS>();
    constexpr uint CB = uint(128 / OPN); // column ops per row block
    const uint sp = sg / PPS, rem = sg - sp * PPS, oi = rem / uint(OPS), rb = oi / CB, cb = oi - rb * CB;
    const uint s = st * uint(SP) + sp;
    const uint mr = m0 + uint(OPM) * rb;
    if (s >= p.hc_count || mr >= p.m) {
        return; // uniform per op group; no barrier inside
    }
    const uint col = s * p.d_model + c0 + uint(OPN) * cb;
    const uint ub_row0 = sp * uint(BM) + uint(OPM) * rb;
    if (mr + uint(OPM) <= p.m) {
        qw4_hc_up_produce_op<true, OPM, OPN, OPS>(a, w, ub, p, mr, col, ub_row0, uint(OPN) * cb);
    } else {
        qw4_hc_up_produce_op<false, OPM, OPN, OPS>(a, w, ub, p, mr, col, ub_row0, uint(OPN) * cb);
    }
}

template <int BM, int SP>
static inline void qw4_hc_up_consume(threadgroup const ushort* ub, device const ushort* nrm,
                                     constant Qw4HcNaxParams& p, uint st, uint m0, uint c0, uint c, uint lane,
                                     thread float (&xacc)[BM / 4][4]) {
    constexpr uint CR = uint(BM) / kQw4HcUpConsumers;
    _Pragma("clang loop unroll(full)")
    for (uint sp = 0u; sp < uint(SP); ++sp) {
        const uint s = st * uint(SP) + sp;
        if (s >= p.hc_count) {
            break;
        }
        const ulong ncol = ulong(s) * p.d_model + c0 + 4u * lane;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < CR; ++j) {
            const uint r = c + kQw4HcUpConsumers * j;
            if (m0 + r < p.m) {
                const ushort4 u4 = *reinterpret_cast<threadgroup const ushort4*>(ub + (sp * uint(BM) + r) * 128u +
                                                                                 4u * lane);
                const ushort4 n4 = *reinterpret_cast<device const ushort4*>(nrm + ulong(m0 + r) * p.n_stride + ncol);
                const ushort uu[4] = {u4.x, u4.y, u4.z, u4.w};
                const ushort nn[4] = {n4.x, n4.y, n4.z, n4.w};
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 4u; ++i) {
                    const float mm = qw4_rA(qw4_sigmoid(qw4_bf2f(uu[i])));
                    xacc[j][i] += qw4_rA(mm * qw4_bf2f(nn[i]));
                }
            }
        }
    }
}

template <int BM, int SP, int OPM, int OPN, int OPS, bool TAP, bool WHT>
kernel void qw4_hc_up_mix_nax(
    device bfloat*            a         [[buffer(0)]],
    device bfloat*            w         [[buffer(1)]],
    device const ushort*      nrm       [[buffer(2)]],
    device ushort*            out       [[buffer(3)]],
    device ushort*            tap       [[buffer(4)]],
    device const uint*        sign_bits [[buffer(5)]],
    device void*              xt        [[buffer(6)]],
    device const float*       ws        [[buffer(7)]],
    constant Qw4HcNaxParams&  p         [[buffer(8)]],
    uint2                     tg        [[threadgroup_position_in_grid]],
    uint                      tid       [[thread_index_in_threadgroup]],
    uint                      sg        [[simdgroup_index_in_threadgroup]],
    uint                      lane      [[thread_index_in_simdgroup]])
{
    constexpr uint NP   = uint(SP) * qw4_hc_up_pps<BM, OPM, OPN, OPS>(); // producer simdgroups
    constexpr uint BUF  = uint(SP) * uint(BM) * 128u;                   // ushort per stage buffer
    constexpr uint NBUF = 2u * BUF * 2u <= 16384u ? 2u : 1u;            // double-buffer when it fits 16 KiB
    constexpr uint CR   = uint(BM) / kQw4HcUpConsumers;
    static_assert(NBUF * BUF * 2u <= 16384u, "P6o up-mix threadgroup memory must stay <= 16 KiB");
    threadgroup ushort ub[NBUF * BUF];

    const uint tiles_m = (p.m + uint(BM) - 1u) / uint(BM);
    const uint tiles_n = p.d_model / 128u;
    const uint2 t = qw4_nax_swizzle(tg, tiles_m, tiles_n, p.swz_log);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return; // uniform per threadgroup, before any barrier
    }
    const uint m0 = t.y * uint(BM), c0 = t.x * 128u;
    if (p.splitk > 1u) {
        // Split-K prologue: a[m0 .. m0 + BM) = act1(rA(sum_z ws[z])) (ascending z, FP32). Every column tile of this
        // row block computes the identical bits; each threadgroup only reads back the rows it wrote itself.
        // float4 groups (rank % 8 == 0); z ascending per element.
        constexpr uint NT = (NP + kQw4HcUpConsumers) * 32u;
        const uint rows = min(uint(BM), p.m - m0);
        const uint r4 = p.rank >> 2;
        device ushort* ab = reinterpret_cast<device ushort*>(a);
        const ulong zs = ulong(p.m) * ulong(p.rank);
        for (uint e = tid; e < rows * r4; e += NT) {
            const uint r = e / r4, n = (e - r * r4) * 4u;
            const ulong o = ulong(m0 + r) * p.rank + n;
            // Loads issued together (unrolled to the host's S = 16), summed in ascending z.
            float4 part[kQw4HcSplitKMax];
            _Pragma("clang loop unroll(full)")
            for (uint z = 0u; z < kQw4HcSplitKMax; ++z) {
                part[z] = z < p.splitk ? *reinterpret_cast<device const float4*>(ws + ulong(z) * zs + o) : float4(0.0f);
            }
            float4 acc = float4(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint z = 0u; z < kQw4HcSplitKMax; ++z) {
                if (z < p.splitk) {
                    acc += part[z];
                }
            }
            device ushort* ar = ab + ulong(m0 + r) * p.a_stride + n;
            ar[0] = qw4_hc_act_bits(qw4_f2bf(acc.x), 1u, p.hc_count);
            ar[1] = qw4_hc_act_bits(qw4_f2bf(acc.y), 1u, p.hc_count);
            ar[2] = qw4_hc_act_bits(qw4_f2bf(acc.z), 1u, p.hc_count);
            ar[3] = qw4_hc_act_bits(qw4_f2bf(acc.w), 1u, p.hc_count);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    const uint nst = (p.hc_count + uint(SP) - 1u) / uint(SP);
    const bool prod = sg < NP;
    const uint c = sg - NP; // consumer index (valid when !prod)
    float xacc[CR][4];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < CR; ++j) {
        xacc[j][0] = 0.0f;
        xacc[j][1] = 0.0f;
        xacc[j][2] = 0.0f;
        xacc[j][3] = 0.0f;
    }
    if (NBUF == 2u) {
        for (uint it = 0u; it <= nst; ++it) {
            if (prod && it < nst) {
                qw4_hc_up_produce<BM, SP, OPM, OPN, OPS>(a, w, ub + (it & 1u) * BUF, p, it, m0, c0, sg);
            }
            if (!prod && it >= 1u) {
                qw4_hc_up_consume<BM, SP>(ub + ((it - 1u) & 1u) * BUF, nrm, p, it - 1u, m0, c0, c, lane, xacc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint st = 0u; st < nst; ++st) {
            if (prod) {
                qw4_hc_up_produce<BM, SP, OPM, OPN, OPS>(a, w, ub, p, st, m0, c0, sg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!prod) {
                qw4_hc_up_consume<BM, SP>(ub, nrm, p, st, m0, c0, c, lane, xacc);
            }
            if (st + 1u < nst) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (prod) {
        return;
    }
    // Finalise (== qw4_hc_mix_body / qw4_hc_mix_wht128_body per element).
    const float hc_f = float(p.hc_count);
    const uint cc = c0 + 4u * lane;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const bool vec_out = (p.out_stride & 3u) == 0u;
    const bool vec_tap = (p.tap_stride & 3u) == 0u;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < CR; ++j) {
        const uint m = m0 + c + kQw4HcUpConsumers * j;
        if (m >= p.m) {
            continue; // uniform per simdgroup
        }
        const ushort4 v4 = ushort4(qw4_f2bf(precise::divide(xacc[j][0], hc_f)), qw4_f2bf(precise::divide(xacc[j][1], hc_f)),
                                   qw4_f2bf(precise::divide(xacc[j][2], hc_f)), qw4_f2bf(precise::divide(xacc[j][3], hc_f)));
        device ushort* orow = out + ulong(m) * p.out_stride + cc;
        if (vec_out) {
            *reinterpret_cast<device ushort4*>(orow) = v4;
        } else {
            orow[0] = v4.x; orow[1] = v4.y; orow[2] = v4.z; orow[3] = v4.w;
        }
        if (TAP) {
            device ushort* trow = tap + ulong(m) * p.tap_stride + cc;
            if (vec_tap) {
                *reinterpret_cast<device ushort4*>(trow) = v4;
            } else {
                trow[0] = v4.x; trow[1] = v4.y; trow[2] = v4.z; trow[3] = v4.w;
            }
        }
        if (WHT) {
            const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, cc);
            float v[4];
            v[0] = dq_sign_apply(qw4_bf2f(v4.x), sb & 1u);
            v[1] = dq_sign_apply(qw4_bf2f(v4.y), (sb >> 1) & 1u);
            v[2] = dq_sign_apply(qw4_bf2f(v4.z), (sb >> 2) & 1u);
            v[3] = dq_sign_apply(qw4_bf2f(v4.w), (sb >> 3) & 1u);
            dyn_wht128_sg<false>(v, lane);
            const ulong xo = ulong(m) * p.xt_stride + cc;
            if (p.xt_bf16 != 0u) {
                *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(xt) + xo) =
                    ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
            } else {
                *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(xt) + xo) =
                    float4(v[0], v[1], v[2], v[3]);
            }
        }
    }
}

#define QW4_HC_UP_MIX_NAX_SIG                                                                               \
    device bfloat*, device bfloat*, device const ushort*, device ushort*, device ushort*, device const uint*, \
    device void*, device const float*, constant Qw4HcNaxParams&, uint2, uint, uint, uint
// T64x64: 32 x 128 tiles, one cooperative 32 x 128 producer op (4 simdgroups) per stream, 4 consumers (256 threads).
// T16x64: 16 x 128 tiles, one cooperative 16 x 128 producer op (2 simdgroups) per stream, 4 consumers (192 threads).
// (op-shape sweep, M = 16 / 64 / 1024 / 2048, all bit-identical: 32x128/4 1.13x / 1.29x and 16x128/2 best per tile.)
#define QW4_HC_UP64 32, 1, 32, 128, 4
#define QW4_HC_UP16 16, 1, 16, 128, 2
template [[host_name("qw4_hc_up_mix_nax_64x64")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP64, false, false>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16, false, false>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_64x64_tap")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP64, true, false>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_tap")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16, true, false>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_64x64_wht128")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP64, false, true>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_wht128")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16, false, true>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_64x64_tap_wht128")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP64, true, true>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_tap_wht128")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16, true, true>(QW4_HC_UP_MIX_NAX_SIG);
// P6Q (p6q_hc_opt, DYNAMO_NO_P6Q_HC_OPT=1 reverts): <= 16-row passes run the up-mix with SP = 2 streams per stage —
// 2 x (16 x 128 / 2 SG) producer ops in flight (4 producer + 4 consumer simdgroups, 256 threads, 2 x 8 KiB stages).
// The <= 16-row grid is only D / 128 = 16 threadgroups, so the per-stream W_up stream (64 KiB / threadgroup) was a
// 4-deep serial latency chain; SP = 2 halves it. Same u bits (K accumulation tile-independent), same consumer order
// (ascending s from 0.0f) => 0-bit. hc_read_nax(T16x64) cold-weight paired ABBA vs SP = 1 (plain | tap | tap+wht128):
// M = 1 1.23 / 1.22 / 1.20x, 4 1.24 / 1.21 / 1.22x, 8 1.21 / 1.21 / 1.19x, 16 1.14 / 1.10 / 1.10x (every min > 1.08);
// M = 64 only 1.02..1.03x (not routed). Reverted losers: SP = 4 (16 x 128 / 2 SG; 16 x 64 / 1 SG; 16 x 32 / 1 SG):
// 1.09..1.31x at M <= 8 but 0.92..0.98x at M = 16 and 0.94..0.96x at M = 64; prefill (T64x64, plain) 32-row SP = 2:
// 0.85 / 0.90 / 0.90x and 16-row SP = 2: 0.90 / 0.88 / 0.84x at M = 256 / 1024 / 2048.
#define QW4_HC_UP16S2 16, 2, 16, 128, 2
template [[host_name("qw4_hc_up_mix_nax_16x64_sp2")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16S2, false, false>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_sp2_tap")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16S2, true, false>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_sp2_wht128")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16S2, false, true>(QW4_HC_UP_MIX_NAX_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_sp2_tap_wht128")]] kernel void qw4_hc_up_mix_nax<QW4_HC_UP16S2, true, true>(QW4_HC_UP_MIX_NAX_SIG);
#undef QW4_HC_UP16S2
#undef QW4_HC_UP16
#undef QW4_HC_UP64
#undef QW4_HC_UP_MIX_NAX_SIG

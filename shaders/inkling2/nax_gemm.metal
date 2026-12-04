// shaders/nax_gemm.metal — Metal 4.0 Neural Accelerator (`mpp::tensor_ops::matmul2d`) GEMMs
//
// Compiled with `-std=metal4.0 -O3 -ffast-math` (matching CMakeLists.txt FAST_MATH_SOURCES).
// Implements:
//   1. `nax_gemm_bf16_{bf16,f32}`         : Zero-staging (`tensor_inline` + `static_slice`) BF16 NAX GEMMs
//   2. `nax_gemm_bf16_gated_bf16`         : Fused `sigmoid(gate) * attn_out` + `wo_ud` BF16 NAX GEMM
//   3. `nax_inproj_unified_bf16`          : Single-launch zero-staging BF16 NAX GEMM for 6/8-slice `in_proj`
//   4. `nax_gemm_p12_{bf16,f32}`          : Zero-scratch P12 -> TG `bfloat` NAX GEMMs (+ unified `in_proj`)
//   5. `nax_gemm_fp8_{bf16,f32}`          : Zero-scratch Per-Row FP8 -> TG `bfloat` NAX GEMMs (+ `in_proj`)
//   6. `nax_gemm_nvfp4_{bf16,f32}`        : Zero-scratch NVFP4 -> TG `bfloat` NAX GEMMs (+ `in_proj_main`)
//   7. `nax_cast_bf16_to_half` + `nax_gemm_half_fp8e4m3_{bf16,f32}` :
//        Range-guarded `half` NAX path (`half x metal_fp8_e4m3_format` when SDK target >= 27.0,
//        else `device half x threadgroup half -> float` NAX w/ `cooperative_tensor` scale epilogue).

#include "ink_common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

struct NaxGemmParams {
    uint  m;            // M rows
    uint  n;            // N cols
    uint  k;            // K inner dim
    uint  swz_log;      // L2/SLC tile swizzle log2 (default 0 or 2)
    uint  flags;        // bit0: fuse_gate, bit1: scale_per_row, bit2: amax_per_row
    float outer_denom;  // 2688.0f for NVFP4
    uint  pad[2];
};

struct NaxInProjParams {
    uint  m;              // T tokens
    uint  k;              // 2304
    uint  total_out_rows; // 8600 | 8664 | 8192
    uint  flags;          // bit0: is_full_layer, bit5..6: amax_mode (0=scalar, 1=subtensor4, 2=per_row)
    float outer_denom;    // 2688.0f
    uint  pad[3];
};

// ============================================================================
// 1. Zero-Staging BF16 NAX GEMM (`tensor_inline` + `static_slice`, 62+ TFLOP/s)
// ============================================================================
template <int BM, int BN, int NSG, typename OutT>
inline void nax_bf16_tile_run(device bfloat* A, device bfloat* W, device OutT* C,
                              int M, int N, int K, int m0, int n0) {
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(A, dextents<int, 2>(K, M));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(W, dextents<int, 2>(K, N));
    tensor<device OutT,   dextents<int, 2>, tensor_inline> tC(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    if (m0 + BM <= M && n0 + BN <= N) {
        auto sA = tA.template slice<dynamic_extent, BM>(0, m0);
        auto sW = tW.template slice<dynamic_extent, BN>(0, n0);
        auto sC = tC.template slice<BN, BM>(n0, m0);
        if constexpr (is_same_v<OutT, bfloat>) {
            op.run(sA, sW, sC);
        } else {
            auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
            op.run(sA, sW, ct);
            ct.store(sC);
        }
    } else {
        auto sA = tA.slice(0, m0);
        auto sW = tW.slice(0, n0);
        auto sC = tC.slice(n0, m0);
        if constexpr (is_same_v<OutT, bfloat>) {
            op.run(sA, sW, sC);
        } else {
            auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
            op.run(sA, sW, ct);
            ct.store(sC);
        }
    }
}

#define DEFINE_NAX_BF16_GEMM(NAME, BM, BN, NSG, OUT_T)                                           \
kernel void NAME(device bfloat*          A [[buffer(0)]],                                        \
                 device bfloat*          W [[buffer(1)]],                                        \
                 device OUT_T*           C [[buffer(2)]],                                        \
                 constant NaxGemmParams& p [[buffer(3)]],                                        \
                 uint2 tg [[threadgroup_position_in_grid]]) {                                    \
    const int M = int(p.m), N = int(p.n), K = int(p.k);                                          \
    const int tiles_m = (M + (BM) - 1) / (BM);                                                   \
    const int tiles_n = (N + (BN) - 1) / (BN);                                                   \
    const int ty = int((tg.y << p.swz_log) + (tg.x & ((1u << p.swz_log) - 1u)));                 \
    const int tx = int(tg.x >> p.swz_log);                                                       \
    if (tx >= tiles_n || ty >= tiles_m) return;                                                  \
    nax_bf16_tile_run<BM, BN, NSG, OUT_T>(A, W, C, M, N, K, ty * (BM), tx * (BN));               \
}

DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_bf16_t64x64w4, 64, 64, 4, bfloat)
DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_bf16_t32x64w2, 32, 64, 2, bfloat)
DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_f32_t64x64w4,  64, 64, 4, float)
DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_f32_t32x64w2,  32, 64, 2, float)

// ============================================================================
// 2. Zero-Staging Multi-Slice BF16 NAX `in_proj` (1 Launch for all 6/8 outputs!)
// ============================================================================
inline void map_nax_unified_seg(uint tx, bool is_full,
                                device bfloat* x_q, device bfloat* x_k, device bfloat* x_v,
                                device bfloat* out_q, device bfloat* out_r, device bfloat* out_gate,
                                device bfloat* out_sink, device bfloat* out_k, device bfloat* out_v,
                                device bfloat* out_kt, device bfloat* out_vt,
                                thread uint& wrow_off, thread int& seg_n, thread int& local_tx,
                                thread device bfloat*& A_sel, thread device bfloat*& C_sel) {
    if (tx < 48u) {
        wrow_off = 0u;    seg_n = 3072; local_tx = int(tx);        A_sel = x_q; C_sel = out_q;
    } else if (tx < 54u) {
        wrow_off = 3072u; seg_n = 384;  local_tx = int(tx - 48u);  A_sel = x_q; C_sel = out_r;
    } else if (tx < 102u) {
        wrow_off = 3456u; seg_n = 3072; local_tx = int(tx - 54u);  A_sel = x_q; C_sel = out_gate;
    } else if (tx < 103u) {
        wrow_off = 6528u; seg_n = 24;   local_tx = 0;              A_sel = x_q; C_sel = out_sink;
    } else if (tx < 119u) {
        wrow_off = 6552u; seg_n = 1024; local_tx = int(tx - 103u); A_sel = x_k; C_sel = out_k;
    } else if (tx < 135u) {
        wrow_off = 7576u; seg_n = 1024; local_tx = int(tx - 119u); A_sel = x_v; C_sel = out_v;
    } else if (is_full && tx == 135u) {
        wrow_off = 8600u; seg_n = 32;   local_tx = 0;              A_sel = x_k; C_sel = out_kt;
    } else {
        wrow_off = 8632u; seg_n = 32;   local_tx = 0;              A_sel = x_v; C_sel = out_vt;
    }
}

kernel void nax_inproj_unified_bf16_t64x64w4(device bfloat*            W        [[buffer(0)]],
                                             device bfloat*            x_q      [[buffer(1)]],
                                             device bfloat*            x_k      [[buffer(2)]],
                                             device bfloat*            x_v      [[buffer(3)]],
                                             device bfloat*            out_q    [[buffer(4)]],
                                             device bfloat*            out_r    [[buffer(5)]],
                                             device bfloat*            out_gate [[buffer(6)]],
                                             device bfloat*            out_sink [[buffer(7)]],
                                             device bfloat*            out_k    [[buffer(8)]],
                                             device bfloat*            out_v    [[buffer(9)]],
                                             device bfloat*            out_kt   [[buffer(10)]],
                                             device bfloat*            out_vt   [[buffer(11)]],
                                             constant NaxInProjParams& p        [[buffer(12)]],
                                             uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int BM = 64, BN = 64, NSG = 4;
    const bool is_full = (p.flags & 1u) != 0u;
    const uint max_tx  = is_full ? 137u : 135u;
    const int  M       = int(p.m);
    const int  K       = int(p.k);
    if (tg.x >= max_tx || int(tg.y) * BM >= M) return;

    uint wrow_off;
    int seg_n, local_tx;
    device bfloat* A_sel;
    device bfloat* C_sel;
    map_nax_unified_seg(tg.x, is_full, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                        out_k, out_v, out_kt, out_vt, wrow_off, seg_n, local_tx, A_sel, C_sel);

    nax_bf16_tile_run<BM, BN, NSG, bfloat>(A_sel, W + ulong(wrow_off) * uint(K), C_sel,
                                           M, seg_n, K, int(tg.y) * BM, local_tx * BN);
}

kernel void nax_inproj_unified_bf16_t32x64w2(device bfloat*            W        [[buffer(0)]],
                                             device bfloat*            x_q      [[buffer(1)]],
                                             device bfloat*            x_k      [[buffer(2)]],
                                             device bfloat*            x_v      [[buffer(3)]],
                                             device bfloat*            out_q    [[buffer(4)]],
                                             device bfloat*            out_r    [[buffer(5)]],
                                             device bfloat*            out_gate [[buffer(6)]],
                                             device bfloat*            out_sink [[buffer(7)]],
                                             device bfloat*            out_k    [[buffer(8)]],
                                             device bfloat*            out_v    [[buffer(9)]],
                                             device bfloat*            out_kt   [[buffer(10)]],
                                             device bfloat*            out_vt   [[buffer(11)]],
                                             constant NaxInProjParams& p        [[buffer(12)]],
                                             uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int BM = 32, BN = 64, NSG = 2;
    const bool is_full = (p.flags & 1u) != 0u;
    const uint max_tx  = is_full ? 137u : 135u;
    const int  M       = int(p.m);
    const int  K       = int(p.k);
    if (tg.x >= max_tx || int(tg.y) * BM >= M) return;

    uint wrow_off;
    int seg_n, local_tx;
    device bfloat* A_sel;
    device bfloat* C_sel;
    map_nax_unified_seg(tg.x, is_full, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                        out_k, out_v, out_kt, out_vt, wrow_off, seg_n, local_tx, A_sel, C_sel);

    nax_bf16_tile_run<BM, BN, NSG, bfloat>(A_sel, W + ulong(wrow_off) * uint(K), C_sel,
                                           M, seg_n, K, int(tg.y) * BM, local_tx * BN);
}

// ============================================================================
// 3. High-Throughput TG-Staged NAX Engine for P12, Per-Row FP8, NVFP4 & Fused-Gate BF16
//    (BM=64, BN=64, BK=32 -> SM=32, SN=32 per simdgroup, 4 simdgroups = 128 threads!)
//    Zero `C_epi` TG SRAM (direct cooperative_tensor register epilogue + store) and
//    zero `As` TG SRAM when `!fuse_gate` (direct `device bfloat` NAX DMA -> 5 KiB TG SRAM = 6 TGs/core!)
// ============================================================================
enum NaxWeightMode : uint {
    NAX_W_BF16_GATED = 0u,
    NAX_W_P12        = 1u,
    NAX_W_FP8_PERROW = 2u,
    NAX_W_NVFP4      = 3u,
};

constant constexpr uint NAX_STG_BM = 64u;
constant constexpr uint NAX_STG_BN = 64u;
constant constexpr uint NAX_STG_BK = 32u;
constant constexpr uint NAX_STG_LD = NAX_STG_BK + 8u; // 40 (80B bank-conflict-free stride, 10,240B <= 10,922B = 3 TGs/core!)

template <uint WMODE>
inline void nax_stage_b_k32(device const uchar* W,
                            device const uchar* S_bytes,
                            const thread P12Row& p12_r0,
                            const thread P12Row& p12_r1,
                            threadgroup bfloat* Bs_dst,
                            uint seg_N,
                            uint K,
                            uint wrow_off,
                            uint n0,
                            uint k0,
                            bool w_a16,
                            uint tid) {
    constexpr uint LD = NAX_STG_LD;
    if constexpr (WMODE == NAX_W_BF16_GATED) {
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < 2u; ++step) {
            const uint idx = tid + step * 128u;
            const uint br  = idx / 4u;
            const uint bq  = idx % 4u;
            uint4 wv = uint4(0u);
            if ((n0 + br) < seg_N && (k0 + bq * 8u) < K) {
                const ulong wr = ulong(wrow_off + n0 + br) * K + k0 + bq * 8u;
                wv = bf_load8(((device const ushort*)W) + wr, w_a16);
            }
            *(threadgroup uint4*)(Bs_dst + br * LD + bq * 8u) = wv;
        }
    } else if constexpr (WMODE == NAX_W_P12) {
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < 2u; ++step) {
            const uint idx = tid * 2u + step;
            const uint br  = idx / 4u;
            const uint bq  = idx % 4u;
            uint4 wv = uint4(0u);
            if ((n0 + br) < seg_N && (k0 + bq * 8u) < K) {
                wv = p12_load_chunk((step == 0u) ? p12_r0 : p12_r1, (k0 / 8u) + bq);
            }
            *(threadgroup uint4*)(Bs_dst + br * LD + bq * 8u) = wv;
        }
    } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
        const uint br = tid / 2u;
        const uint bq = tid % 2u;
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_dst + br * LD + bq * 16u;
        if ((n0 + br) < seg_N && gk < K) {
            device const uchar* wp = W + ulong(wrow_off + n0 + br) * K + gk;
            uint4 v;
            if (w_a16) {
                v = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                v = uint4(a.x, a.y, b.x, b.y);
            }
            fp8_decode_block16_to_bf16(v, dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u);
            zp[1] = uint4(0u);
        }
    } else if constexpr (WMODE == NAX_W_NVFP4) {
        const uint br = tid / 2u;
        const uint bq = tid % 2u;
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_dst + br * LD + bq * 16u;
        if ((n0 + br) < seg_N && gk < K) {
            const ulong gr = ulong(wrow_off + n0 + br);
            device const uchar* wp = W + gr * (K / 2ul) + gk / 2u;
            const uint2 raw = (((ulong(wp) & 7ul) == 0ul)) ? *(device const uint2*)wp
                                                           : uint2(*(device const packed_uint2*)wp);
            const uint sb   = uint(S_bytes[gr * (K / 16ul) + gk / 16u]);
            nv_decode_block16_to_bf16(raw, sb, dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u);
            zp[1] = uint4(0u);
        }
    }
}

template <uint WMODE, bool FUSE_GATE, typename OutT>
inline void nax_staged_gemm_tile(device const ushort* X,
                                 device const ushort* G,
                                 device const uchar*  W,
                                 device const uchar*  S_bytes,
                                 device const float*  amax_or_scales,
                                 device OutT*         Y,
                                 threadgroup bfloat*  As,
                                 threadgroup bfloat*  Bs,
                                 uint M,
                                 uint seg_N,
                                 uint K,
                                 uint total_W_rows,
                                 uint wrow_off,
                                 uint m0,
                                 uint n0,
                                 uint scale_mode,
                                 uint sub_idx,
                                 float outer_denom,
                                 uint tid,
                                 uint sg) {
    constexpr uint BM = NAX_STG_BM, BK = NAX_STG_BK;
    constexpr uint SM = 32u, SN = 32u;
    constexpr uint LD = NAX_STG_LD;

    const uint sr   = (sg / 2u) * SM;
    const uint sc   = (sg % 2u) * SN;
    const uint rows = min(BM, M - m0);
    const uint k8   = K / 8u;

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b  = extents<int, int(BK), int(SN)>;
    using ten_b  = tensor<threadgroup bfloat, ext_b, tensor_inline>;

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_dev((device bfloat*)X, dextents<int, 2>(int(K), int(M)));
    using ext_a_tg   = extents<int, int(BK), int(SM)>;
    using ten_a_tg   = tensor<threadgroup bfloat, ext_a_tg, tensor_inline>;
    using ten_a_stat = decltype(tA_dev.template slice<int(BK), int(SM)>(0, 0));
    using ten_a_t    = conditional_t<FUSE_GATE, ten_a_tg, ten_a_stat>;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_t, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    P12Row p12_r0{};
    P12Row p12_r1{};
    if constexpr (WMODE == NAX_W_P12) {
        const uint r_a  = (tid * 2u) / 4u;
        const uint r_b  = (tid * 2u + 1u) / 4u;
        const uint gr_a = wrow_off + min(n0 + r_a, seg_N - 1u);
        const uint gr_b = wrow_off + min(n0 + r_b, seg_N - 1u);
        p12_r0 = p12_row(W, (device const uint*)S_bytes, total_W_rows, gr_a, k8);
        p12_r1 = (gr_b == gr_a) ? p12_r0 : p12_row(W, (device const uint*)S_bytes, total_W_rows, gr_b, k8);
    }

    const uint fp8_br    = tid / 2u;
    const uint fp8_bq    = tid % 2u;
    const bool fp8_bok   = (n0 + fp8_br) < seg_N;
    const ulong fp8_gr   = ulong(wrow_off + min(n0 + fp8_br, seg_N - 1u));
    device const uchar* fp8_wrow = W + fp8_gr * ((WMODE == NAX_W_NVFP4) ? (K / 2ul) : ulong(K));
    device const uchar* nv_srow  = S_bytes + fp8_gr * (K / 16ul);
    const bool nv_wa8    = ((ulong(fp8_wrow) & 7ul) == 0ul);
    const bool w_a16     = ((ulong(W) & 15ul) == 0ul) && ((K & 15u) == 0u);
    array<int, 2> st     = {1, int(LD)};

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        if constexpr (WMODE == NAX_W_FP8_PERROW) {
            const uint gk = k0 + fp8_bq * 16u;
            threadgroup bfloat* dp = Bs_buf + fp8_br * LD + fp8_bq * 16u;
            if (fp8_bok && gk < K) {
                device const uchar* wp = fp8_wrow + gk;
                uint4 v;
                if (w_a16) {
                    v = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    v = uint4(a.x, a.y, b.x, b.y);
                }
                fp8_decode_block16_to_bf16(v, dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        } else if constexpr (WMODE == NAX_W_NVFP4) {
            const uint gk = k0 + fp8_bq * 16u;
            threadgroup bfloat* dp = Bs_buf + fp8_br * LD + fp8_bq * 16u;
            if (fp8_bok && gk < K) {
                device const uchar* wp = fp8_wrow + gk / 2u;
                const uint2 raw = nv_wa8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                nv_decode_block16_to_bf16(raw, uint(nv_srow[gk / 16u]), dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        } else {
            nax_stage_b_k32<WMODE>(W, S_bytes, p12_r0, p12_r1, Bs_buf, seg_N, K, wrow_off, n0, k0, w_a16, tid);
        }
    };

    if constexpr (!FUSE_GATE) {
        constexpr uint B_STRIDE = NAX_STG_BN * NAX_STG_LD;
        const uint n_steps = (K + BK - 1u) / BK;
        const bool stat_a  = (m0 + BM <= M) && ((K & (BK - 1u)) == 0u);
        stage_b(0u, Bs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (stat_a) {
            for (uint s = 0u; s + 1u < n_steps; ++s) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_dev.template slice<int(BK), int(SM)>(int(s * BK), int(m0 + sr));
                op.run(sA, tB, ct);
                stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_dev.template slice<int(BK), int(SM)>(int(s_last * BK), int(m0 + sr));
            op.run(sA, tB, ct);
        } else {
            for (uint s = 0u; s + 1u < n_steps; ++s) {
                if (m0 + sr < M) {
                    ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                    auto sA = tA_dev.slice(int(s * BK), int(m0 + sr));
                    op.run(sA, tB, ct);
                }
                stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (m0 + sr < M) {
                const uint s_last = n_steps - 1u;
                ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_dev.slice(int(s_last * BK), int(m0 + sr));
                op.run(sA, tB, ct);
            }
        }
    } else {
        const bool x_a16 = ((ulong(X) & 15ul) == 0ul) && ((K & 7u) == 0u);
        const bool g_a16 = (G != nullptr) && ((ulong(G) & 15ul) == 0ul) && ((K & 7u) == 0u);
        for (uint k0 = 0u; k0 < K; k0 += BK) {
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < 2u; ++step) {
                const uint idx = tid + step * 128u;
                const uint ar  = idx / 4u;
                const uint aq  = idx % 4u;
                uint4 av = uint4(0u);
                if (ar < rows && (k0 + aq * 8u) < K) {
                    const ulong x_idx = ulong(m0 + ar) * K + k0 + aq * 8u;
                    av = bf_load8(X + x_idx, x_a16);
                    if (G != nullptr) {
                        const uint4 gv = bf_load8(G + x_idx, g_a16);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            const float a0 = bf_lo(av[j]), a1 = bf_hi(av[j]);
                            const float g0 = bf_lo(gv[j]), g1 = bf_hi(gv[j]);
                            const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-g0));
                            const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-g1));
                            av[j] = bf_pack2(a0 * s0, a1 * s1);
                        }
                    }
                }
                *(threadgroup uint4*)(As + ar * LD + aq * 8u) = av;
            }
            stage_b(k0, Bs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ten_b tB(Bs + sc * LD, ext_b(), st);
            ten_a_tg tA(As + sr * LD, ext_a_tg(), st);
            op.run(tA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m0 + sr < M && n0 + sc < seg_N) {
        using OutMtl = conditional_t<is_same_v<OutT, ushort>, bfloat, float>;
        tensor<device OutMtl, dextents<int, 2>, tensor_inline> tC((device OutMtl*)Y, dextents<int, 2>(int(seg_N), int(M)));

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                if constexpr (WMODE == NAX_W_FP8_PERROW) {
                    const auto coords = ct.get_multidimensional_index(i);
                    const uint c_col  = min(n0 + sc + uint(coords[0]), seg_N - 1u);
                    const uint gr     = wrow_off + c_col;
                    ct[i] = (ct[i] * 256.0f) * amax_or_scales[(scale_mode != 0u) ? gr : 0u];
                } else if constexpr (WMODE == NAX_W_NVFP4) {
                    const auto coords = ct.get_multidimensional_index(i);
                    const uint c_col  = min(n0 + sc + uint(coords[0]), seg_N - 1u);
                    const uint gr     = wrow_off + c_col;
                    const uint ai     = (scale_mode == 2u) ? gr : ((scale_mode == 1u) ? sub_idx : 0u);
                    ct[i] = ct[i] * nv_global_scale(amax_or_scales[ai], outer_denom);
                }
            }
        }

        const bool full_c = (m0 + sr + SM <= M) && (n0 + sc + SN <= seg_N);
        if constexpr (is_same_v<OutT, float>) {
            if (full_c) {
                auto sC = tC.template slice<int(SN), int(SM)>(int(n0 + sc), int(m0 + sr));
                ct.store(sC);
            } else {
                auto sC = tC.slice(int(n0 + sc), int(m0 + sr));
                ct.store(sC);
            }
        } else {
            auto cb = op.template get_destination_cooperative_tensor<ten_a_t, ten_b, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i]);
            }
            if (full_c) {
                auto sC = tC.template slice<int(SN), int(SM)>(int(n0 + sc), int(m0 + sr));
                cb.store(sC);
            } else {
                auto sC = tC.slice(int(n0 + sc), int(m0 + sr));
                cb.store(sC);
            }
        }
    }
}

#define DEFINE_NAX_STAGED_GATED(NAME, WMODE)                                                     \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device ushort*          Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup bfloat As[NAX_STG_BM * NAX_STG_LD];                                              \
    threadgroup bfloat Bs[NAX_STG_BN * NAX_STG_LD];                                              \
    const uint m0 = tg.y * NAX_STG_BM, n0 = tg.x * NAX_STG_BN;                                   \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    const bool fg = (p.flags & 1u) != 0u;                                                        \
    nax_staged_gemm_tile<WMODE, true, ushort>(X, fg ? G : nullptr, W, S_b, amax_s, Y, As, Bs,    \
                                              p.m, p.n, p.k, p.n, 0u, m0, n0,                    \
                                              smode, 0u, p.outer_denom, tid, sg);                \
}

#define DEFINE_NAX_STAGED_SINGLE(NAME, WMODE, OUT_T)                                             \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    (void)G;                                                                                     \
    threadgroup bfloat Bs[2u * NAX_STG_BN * NAX_STG_LD];                                         \
    const uint m0 = tg.y * NAX_STG_BM, n0 = tg.x * NAX_STG_BN;                                   \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    nax_staged_gemm_tile<WMODE, false, OUT_T>(X, nullptr, W, S_b, amax_s, Y, nullptr, Bs,        \
                                              p.m, p.n, p.k, p.n, 0u, m0, n0,                    \
                                              smode, 0u, p.outer_denom, tid, sg);                \
}

DEFINE_NAX_STAGED_GATED(nax_gemm_bf16_gated_bf16,  NAX_W_BF16_GATED)
DEFINE_NAX_STAGED_GATED(nax_gemm_p12_gated_bf16,   NAX_W_P12)
DEFINE_NAX_STAGED_GATED(nax_gemm_fp8_gated_bf16,   NAX_W_FP8_PERROW)
DEFINE_NAX_STAGED_GATED(nax_gemm_nvfp4_gated_bf16, NAX_W_NVFP4)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_p12_bf16,        NAX_W_P12,        ushort)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_p12_f32,         NAX_W_P12,        float)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_fp8_bf16,        NAX_W_FP8_PERROW, ushort)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_fp8_f32,         NAX_W_FP8_PERROW, float)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_nvfp4_bf16,      NAX_W_NVFP4,      ushort)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_nvfp4_f32,       NAX_W_NVFP4,      float)

#define DEFINE_NAX_INPROJ_UNIFIED_STAGED(NAME, WMODE)                                            \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       scales   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_r    [[buffer(7)]],                               \
                 device ushort*            out_gate [[buffer(8)]],                               \
                 device ushort*            out_sink [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 device ushort*            out_kt   [[buffer(12)]],                              \
                 device ushort*            out_vt   [[buffer(13)]],                              \
                 constant NaxInProjParams& p        [[buffer(14)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup bfloat Bs[2u * NAX_STG_BN * NAX_STG_LD];                                         \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? 137u : 135u;                                                  \
    const uint m0      = tg.y * NAX_STG_BM;                                                      \
    if (tg.x >= max_tx || m0 >= p.m) return;                                                     \
    uint wrow_off; int seg_n_i, local_tx_i;                                                      \
    device bfloat* A_bf; device bfloat* C_bf;                                                    \
    map_nax_unified_seg(tg.x, is_full,                                                           \
                        (device bfloat*)x_q, (device bfloat*)x_k, (device bfloat*)x_v,           \
                        (device bfloat*)out_q, (device bfloat*)out_r, (device bfloat*)out_gate,  \
                        (device bfloat*)out_sink, (device bfloat*)out_k, (device bfloat*)out_v,  \
                        (device bfloat*)out_kt, (device bfloat*)out_vt,                          \
                        wrow_off, seg_n_i, local_tx_i, A_bf, C_bf);                              \
    nax_staged_gemm_tile<WMODE, false, ushort>((device const ushort*)A_bf, nullptr, W, S_b,      \
                                               scales, (device ushort*)C_bf, nullptr, Bs,        \
                                               p.m, uint(seg_n_i), p.k, p.total_out_rows,        \
                                               wrow_off, m0, uint(local_tx_i) * 64u,             \
                                               1u, 0u, p.outer_denom, tid, sg);                  \
}

DEFINE_NAX_INPROJ_UNIFIED_STAGED(nax_inproj_unified_p12, NAX_W_P12)
DEFINE_NAX_INPROJ_UNIFIED_STAGED(nax_inproj_unified_fp8, NAX_W_FP8_PERROW)

#define DEFINE_NAX_INPROJ_MAIN_STAGED(NAME, WMODE)                                               \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_gate [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 constant NaxInProjParams& p        [[buffer(10)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup bfloat Bs[2u * NAX_STG_BN * NAX_STG_LD];                                         \
    const uint m0 = tg.y * NAX_STG_BM;                                                           \
    if (tg.x >= 128u || m0 >= p.m) return;                                                       \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 48u) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;       X_sel = x_q; Y_sel = out_q;    \
    } else if (tg.x < 96u) {                                                                     \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - 48u; X_sel = x_q; Y_sel = out_gate; \
    } else if (tg.x < 112u) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - 96u; X_sel = x_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - 112u;X_sel = x_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? 1u : ((p.flags >> 5) & 3u);               \
    nax_staged_gemm_tile<WMODE, false, ushort>(X_sel, nullptr, W, S_b, amax_s, Y_sel, nullptr,   \
                                               Bs, p.m, seg_n, p.k, 8192u, wrow_off, m0,         \
                                               local_tx * 64u, smode, sub_idx,                   \
                                               p.outer_denom, tid, sg);                          \
}

DEFINE_NAX_INPROJ_MAIN_STAGED(nax_inproj_main_fp8,   NAX_W_FP8_PERROW)
DEFINE_NAX_INPROJ_MAIN_STAGED(nax_inproj_main_nvfp4, NAX_W_NVFP4)

// ============================================================================
// 4. Native Metal 4 Zero-Staging (`tgMem = 0`, ~62-78 TFLOP/s) `half x metal_fp8_e4m3_format`
//    with Lossless Power-of-Two (`2^k`) Per-Row Range Guard & Pre-Fused `sigmoid(gate)`!
// ============================================================================
kernel void nax_cast_bf16_to_half(device const ushort* x_bf16 [[buffer(0)]],
                                  device half*         x_half [[buffer(1)]],
                                  constant uint&       count  [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    const uint base = gid * 8u;
    if (base >= count) return;
    for (uint i = 0u; i < 8u && (base + i) < count; ++i) {
        const float v = clamp(bf2f(x_bf16[base + i]), -65504.0f, 65504.0f);
        x_half[base + i] = half(v);
    }
}

// One-pass `attn_out * sigmoid(gate) -> X_gated` BF16 pre-pass (eliminates 36x redundant `exp(-g)` & `As` in `wo_ud`!):
kernel void nax_apply_gate_bf16(device const ushort* x_bf16 [[buffer(0)]],
                                device const ushort* g_bf16 [[buffer(1)]],
                                device ushort*       y_bf16 [[buffer(2)]],
                                constant uint2&      dims   [[buffer(3)]], // .x = M, .y = K (multiple of 8)
                                uint tg   [[threadgroup_position_in_grid]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint m = tg * 8u + sg;
    if (m >= dims.x) return;
    const uint K     = dims.y;
    const uint k8    = K >> 3;
    const bool x_a16 = ((ulong(x_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool g_a16 = ((ulong(g_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    device const ushort* xr = x_bf16 + ulong(m) * K;
    device const ushort* gr = g_bf16 + ulong(m) * K;
    device uint4*        yr = (device uint4*)(y_bf16 + ulong(m) * K);

    for (uint c = lane; c < k8; c += 32u) {
        uint4 av = bf_load8(xr + (c << 3), x_a16);
        const uint4 gv = bf_load8(gr + (c << 3), g_a16);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            const float a0 = bf_lo(av[j]), a1 = bf_hi(av[j]);
            const float g0 = bf_lo(gv[j]), g1 = bf_hi(gv[j]);
            const float s0 = ink_isnan(g0) ? g0 : precise::divide(1.0f, 1.0f + exp2(-1.44269504f * clamp(g0, -88.0f, 88.0f)));
            const float s1 = ink_isnan(g1) ? g1 : precise::divide(1.0f, 1.0f + exp2(-1.44269504f * clamp(g1, -88.0f, 88.0f)));
            av[j] = bf_pack2(a0 * s0, a1 * s1);
        }
        yr[c] = av;
    }
}

// 2D-parallelized `attn_out * sigmoid(gate) -> X_gated` BF16 pre-pass (`grid_x = ceil_div(k8, 32)`, `grid_y = M`, `tg_x = 32`):
// Saturates all 40 cores even at small `M = 5..32` (12x more TGs than 1D `M/8`!).
kernel void nax_apply_gate_bf16_2d(device const ushort* x_bf16 [[buffer(0)]],
                                   device const ushort* g_bf16 [[buffer(1)]],
                                   device ushort*       y_bf16 [[buffer(2)]],
                                   constant uint2&      dims   [[buffer(3)]], // .x = M, .y = K (multiple of 8)
                                   uint2 tg   [[threadgroup_position_in_grid]],
                                   uint  lane [[thread_index_in_simdgroup]]) {
    const uint m  = tg.y;
    const uint K  = dims.y;
    const uint k8 = K >> 3;
    const uint c  = tg.x * 32u + lane;
    if (m >= dims.x || c >= k8) return;
    const bool x_a16 = ((ulong(x_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool g_a16 = ((ulong(g_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    uint4 av = bf_load8(x_bf16 + ulong(m) * K + (c << 3), x_a16);
    const uint4 gv = bf_load8(g_bf16 + ulong(m) * K + (c << 3), g_a16);
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        const float a0 = bf_lo(av[j]), a1 = bf_hi(av[j]);
        const float g0 = bf_lo(gv[j]), g1 = bf_hi(gv[j]);
        const float s0 = ink_isnan(g0) ? g0 : precise::divide(1.0f, 1.0f + exp2(-1.44269504f * clamp(g0, -88.0f, 88.0f)));
        const float s1 = ink_isnan(g1) ? g1 : precise::divide(1.0f, 1.0f + exp2(-1.44269504f * clamp(g1, -88.0f, 88.0f)));
        av[j] = bf_pack2(a0 * s0, a1 * s1);
    }
    ((device uint4*)(y_bf16 + ulong(m) * K))[c] = av;
}

// Lossless `2^k` row-scaled `BF16 -> half` (+ optional fused `sigmoid(gate)` & zero-pad to `M_pad = p.w`):
// Single-pass register-cached for `K <= 3072` (`k8 <= 384` -> 12 `uint4`/lane: 1x DRAM read & 1x `exp(-g)`!)
inline void nax_cast_bf16_to_half_rowscale_impl(device const ushort* x_bf16,
                                                device const ushort* g_bf16,
                                                device half*         x_half,
                                                device float*        row_scales,
                                                uint4                p, // .x=M, .y=K, .z=flags(bit0:fuse_gate), .w=M_pad
                                                uint                 m,
                                                uint                 lane) {
    const uint M     = p.x;
    const uint M_pad = (p.w > M) ? p.w : M;
    if (m >= M_pad) return;
    const uint K     = p.y;
    const uint k8    = K >> 3;
    device uint4* dst = (device uint4*)(x_half + ulong(m) * K);

    if (m >= M) {
        if (lane == 0u) row_scales[m] = 1.0f;
        for (uint c = lane; c < k8; c += 32u) dst[c] = uint4(0u);
        return;
    }

    const bool fgate = (p.z & 1u) != 0u;
    const bool x_a16 = ((ulong(x_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool g_a16 = fgate && ((ulong(g_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    device const ushort* xr = x_bf16 + ulong(m) * K;
    device const ushort* gr = fgate ? (g_bf16 + ulong(m) * K) : nullptr;

    if (k8 <= 384u) {
        uint4 cache[12];
        float lmax = 0.0f;
        uint n_it = 0u;
        for (uint c = lane; c < k8; c += 32u, ++n_it) {
            uint4 v = bf_load8(xr + (c << 3), x_a16);
            if (fgate) {
                const uint4 gv = bf_load8(gr + (c << 3), g_a16);
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                    const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-bf_lo(gv[j])));
                    const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-bf_hi(gv[j])));
                    v[j] = bf_pack2(bf_lo(v[j]) * s0, bf_hi(v[j]) * s1);
                }
            }
            cache[n_it] = v;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                lmax = max(lmax, max(fabs(bf_lo(v[j])), fabs(bf_hi(v[j]))));
            }
        }
        const float  amax   = simd_max(lmax);
        const float2 sc     = ink_bf16_half_row_scale(amax);
        const bool   finite = ink_isfinite(amax);
        if (lane == 0u) row_scales[m] = sc.x;

        for (uint idx = 0u; idx < n_it; ++idx) {
            const uint  c = lane + (idx << 5);
            const uint4 v = cache[idx];
            if (finite) {
                const half2 h0 = half2(float2(as_type<bfloat2>(v.x)) * sc.y);
                const half2 h1 = half2(float2(as_type<bfloat2>(v.y)) * sc.y);
                const half2 h2 = half2(float2(as_type<bfloat2>(v.z)) * sc.y);
                const half2 h3 = half2(float2(as_type<bfloat2>(v.w)) * sc.y);
                dst[c] = uint4(as_type<uint>(h0), as_type<uint>(h1), as_type<uint>(h2), as_type<uint>(h3));
            } else {
                uint o[4];
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                    const float a0 = bf_lo(v[j]) * sc.y;
                    const float a1 = bf_hi(v[j]) * sc.y;
                    const half  h0 = ink_isnan(a0) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a0, -65504.0f, 65504.0f));
                    const half  h1 = ink_isnan(a1) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a1, -65504.0f, 65504.0f));
                    o[j] = uint(as_type<ushort>(h0)) | (uint(as_type<ushort>(h1)) << 16);
                }
                dst[c] = uint4(o[0], o[1], o[2], o[3]);
            }
        }
        return;
    }

    float lmax = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        uint4 v = bf_load8(xr + (c << 3), x_a16);
        if (fgate) {
            const uint4 gv = bf_load8(gr + (c << 3), g_a16);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-bf_lo(gv[j])));
                const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-bf_hi(gv[j])));
                v[j] = bf_pack2(bf_lo(v[j]) * s0, bf_hi(v[j]) * s1);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            lmax = max(lmax, max(fabs(bf_lo(v[j])), fabs(bf_hi(v[j]))));
        }
    }
    const float  amax   = simd_max(lmax);
    const float2 sc     = ink_bf16_half_row_scale(amax);
    const bool   finite = ink_isfinite(amax);
    if (lane == 0u) row_scales[m] = sc.x;

    for (uint c = lane; c < k8; c += 32u) {
        uint4 v = bf_load8(xr + (c << 3), x_a16);
        if (fgate) {
            const uint4 gv = bf_load8(gr + (c << 3), g_a16);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-bf_lo(gv[j])));
                const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-bf_hi(gv[j])));
                v[j] = bf_pack2(bf_lo(v[j]) * s0, bf_hi(v[j]) * s1);
            }
        }
        if (finite) {
            const half2 h0 = half2(float2(as_type<bfloat2>(v.x)) * sc.y);
            const half2 h1 = half2(float2(as_type<bfloat2>(v.y)) * sc.y);
            const half2 h2 = half2(float2(as_type<bfloat2>(v.z)) * sc.y);
            const half2 h3 = half2(float2(as_type<bfloat2>(v.w)) * sc.y);
            dst[c] = uint4(as_type<uint>(h0), as_type<uint>(h1), as_type<uint>(h2), as_type<uint>(h3));
        } else {
            uint o[4];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const float a0 = bf_lo(v[j]) * sc.y;
                const float a1 = bf_hi(v[j]) * sc.y;
                const half  h0 = ink_isnan(a0) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a0, -65504.0f, 65504.0f));
                const half  h1 = ink_isnan(a1) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a1, -65504.0f, 65504.0f));
                o[j] = uint(as_type<ushort>(h0)) | (uint(as_type<ushort>(h1)) << 16);
            }
            dst[c] = uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

kernel void nax_cast_bf16_to_half_rowscale(device const ushort* x_bf16     [[buffer(0)]],
                                           device const ushort* g_bf16     [[buffer(1)]],
                                           device half*         x_half     [[buffer(2)]],
                                           device float*        row_scales [[buffer(3)]],
                                           constant uint4&      p          [[buffer(4)]],
                                           uint tg   [[threadgroup_position_in_grid]],
                                           uint sg   [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    nax_cast_bf16_to_half_rowscale_impl(x_bf16, g_bf16, x_half, row_scales, p, tg * 8u + sg, lane);
}

// 1 SG/TG (`tg_x = 32`, `grid_x = M_pad`) for small M <= 64 -> saturates all 40 cores!
kernel void nax_cast_bf16_to_half_rowscale_1sg(device const ushort* x_bf16     [[buffer(0)]],
                                               device const ushort* g_bf16     [[buffer(1)]],
                                               device half*         x_half     [[buffer(2)]],
                                               device float*        row_scales [[buffer(3)]],
                                               constant uint4&      p          [[buffer(4)]],
                                               uint tg   [[threadgroup_position_in_grid]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    nax_cast_bf16_to_half_rowscale_impl(x_bf16, g_bf16, x_half, row_scales, p, tg, lane);
}

// v0.10.0 Batched 1-dispatch QKV cast (`grid_y = n_uniq ∈ {1,2,3}`): eliminates 2 redundant cast
// dispatches per full/looped FP8 `in_proj` visit!
kernel void nax_cast_bf16_to_half_rowscale_qkv(device const ushort* x0 [[buffer(0)]],
                                               device const ushort* x1 [[buffer(1)]],
                                               device const ushort* x2 [[buffer(2)]],
                                               device half*         y0 [[buffer(3)]],
                                               device half*         y1 [[buffer(4)]],
                                               device half*         y2 [[buffer(5)]],
                                               device float*        s0 [[buffer(6)]],
                                               device float*        s1 [[buffer(7)]],
                                               device float*        s2 [[buffer(8)]],
                                               constant uint4&      p  [[buffer(9)]], // .x=M, .y=K, .z=n_uniq, .w=M_pad
                                               uint2 tg   [[threadgroup_position_in_grid]],
                                               uint  sg   [[simdgroup_index_in_threadgroup]],
                                               uint  lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= p.z) return;
    device const ushort* xs = (tg.y == 0u) ? x0 : ((tg.y == 1u) ? x1 : x2);
    device half*         ys = (tg.y == 0u) ? y0 : ((tg.y == 1u) ? y1 : y2);
    device float*        ss = (tg.y == 0u) ? s0 : ((tg.y == 1u) ? s1 : s2);
    nax_cast_bf16_to_half_rowscale_impl(xs, nullptr, ys, ss, uint4(p.x, p.y, 0u, p.w), tg.x * 8u + sg, lane);
}

kernel void nax_cast_bf16_to_half_rowscale_qkv_1sg(device const ushort* x0 [[buffer(0)]],
                                                   device const ushort* x1 [[buffer(1)]],
                                                   device const ushort* x2 [[buffer(2)]],
                                                   device half*         y0 [[buffer(3)]],
                                                   device half*         y1 [[buffer(4)]],
                                                   device half*         y2 [[buffer(5)]],
                                                   device float*        s0 [[buffer(6)]],
                                                   device float*        s1 [[buffer(7)]],
                                                   device float*        s2 [[buffer(8)]],
                                                   constant uint4&      p  [[buffer(9)]],
                                                   uint2 tg   [[threadgroup_position_in_grid]],
                                                   uint  lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= p.z) return;
    device const ushort* xs = (tg.y == 0u) ? x0 : ((tg.y == 1u) ? x1 : x2);
    device half*         ys = (tg.y == 0u) ? y0 : ((tg.y == 1u) ? y1 : y2);
    device float*        ss = (tg.y == 0u) ? s0 : ((tg.y == 1u) ? s1 : s2);
    nax_cast_bf16_to_half_rowscale_impl(xs, nullptr, ys, ss, uint4(p.x, p.y, 0u, p.w), tg.x, lane);
}

template <int BM, int BN, int NSG, typename OutT>
inline void nax_half_fp8e4m3_tile(device half*        A_half,
                                  device uchar*       W_fp8,
                                  device const float* x_scales,
                                  device const float* w_scales,
                                  device OutT*        C,
                                  threadgroup float*  s_xs,
                                  threadgroup float*  s_ws,
                                  int M, int N, int K, int m0, int n0, uint wrow_off,
                                  bool scale_per_row, uint tid, int M_pad = 0) {
    const int rows_m = min(BM, M - m0);
    const int cols_n = min(BN, N - n0);
    if (rows_m <= 0 || cols_n <= 0) return;
    const int M_eff  = max(M, M_pad);

    for (uint i = tid; i < uint(rows_m); i += uint(NSG * 32)) {
        s_xs[i] = (x_scales != nullptr) ? x_scales[m0 + int(i)] : 1.0f;
    }
    for (uint i = tid; i < uint(cols_n); i += uint(NSG * 32)) {
        s_ws[i] = w_scales[scale_per_row ? (wrow_off + uint(n0 + int(i))) : 0u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> stA = {1, K};
    array<int, 2> stW = {1, K};

    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const bool a_stat_ok = (m0 + BM <= M_eff);
    tensor<device half,                  dextents<int, 2>, tensor_inline> tA(
        A_half + ulong(uint(m0)) * uint(K), dextents<int, 2>(K, a_stat_ok ? BM : rows_m), stA);
    tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline> tW(
        W_fp8 + ulong(wrow_off + uint(n0)) * uint(K), dextents<int, 2>(K, cols_n), stW);

    using ten_a_stat = decltype(tA.template slice<dynamic_extent, BM>(0, 0));
    using ten_w_stat = decltype(tW.template slice<dynamic_extent, BN>(0, 0));
    auto ct = op.template get_destination_cooperative_tensor<ten_a_stat, ten_w_stat, float>();
    if (a_stat_ok && cols_n == BN) {
        auto sA = tA.template slice<dynamic_extent, BM>(0, 0);
        auto sW = tW.template slice<dynamic_extent, BN>(0, 0);
        op.run(sA, sW, ct);
    } else {
        op.run(tA, tW, ct);
    }

    array<int, 2> stC = {1, N};
    tensor<device OutT, dextents<int, 2>, tensor_inline> tC(
        C + ulong(uint(m0)) * uint(N) + uint(n0), dextents<int, 2>(cols_n, rows_m), stC);

    if constexpr (is_same_v<OutT, float>) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto coords = ct.get_multidimensional_index(i);
                const int c_loc   = int(coords[0]);
                const int r_loc   = int(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    ct[i] *= (s_xs[r_loc] * s_ws[c_loc]);
                }
            }
        }
        if (rows_m == BM && cols_n == BN) {
            auto sC = tC.template slice<BN, BM>(0, 0);
            ct.store(sC);
        } else {
            ct.store(tC);
        }
    } else {
        // Zero-`s_bf` hardware cooperative BF16 store (eliminates 9 KiB TG staging & bank traffic!)
        auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_w_stat, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto coords = ct.get_multidimensional_index(i);
                const int c_loc   = int(coords[0]);
                const int r_loc   = int(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    cb[i] = bfloat(ct[i] * (s_xs[r_loc] * s_ws[c_loc]));
                } else {
                    cb[i] = bfloat(0.0f);
                }
            }
        }
        if (rows_m == BM && cols_n == BN) {
            auto sC = tC.template slice<BN, BM>(0, 0);
            cb.store(sC);
        } else {
            cb.store(tC);
        }
    }
}

inline uint2 nax_swizzle_tile(uint2 tg, uint M, uint N, uint BM, uint BN, uint swz_log) {
    if (swz_log == 0u) return tg;
    const uint swz    = 1u << swz_log;
    const uint ny     = (M + BM - 1u) / BM;
    const uint nx     = (N + BN - 1u) / BN;
    const uint linear = tg.y * nx + tg.x;
    const uint g_id   = linear / (swz * nx);
    const uint g_rem  = linear - g_id * (swz * nx);
    const uint y0     = g_id * swz;
    const uint g_rows = min(swz, ny - y0);
    const uint tx     = g_rem / g_rows;
    const uint ty     = y0 + (g_rem - tx * g_rows);
    return uint2(tx, ty);
}

#define DEFINE_NAX_HALF_FP8(NAME, BM, BN, NSG, OUT_T)                                            \
kernel void NAME(device half*            A_half [[buffer(0)]],                                   \
                 device uchar*           W_fp8  [[buffer(1)]],                                   \
                 device const float*     scales [[buffer(2)]],                                   \
                 device OUT_T*           C      [[buffer(3)]],                                   \
                 constant NaxGemmParams& p      [[buffer(4)]],                                   \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), uint(BN), p.swz_log);             \
    const int M = int(p.m), N = int(p.n), K = int(p.k);                                          \
    const int m0 = int(stg.y) * (BM), n0 = int(stg.x) * (BN);                                    \
    if (m0 >= M || n0 >= N) return;                                                              \
    nax_half_fp8e4m3_tile<BM, BN, NSG, OUT_T>(A_half, W_fp8, nullptr, scales, C, s_xs, s_ws,     \
                                              M, N, K, m0, n0, 0u, (p.flags & 2u) != 0u, tid);   \
}

DEFINE_NAX_HALF_FP8(nax_gemm_half_fp8e4m3_bf16_t64x64w4, 64, 64, 4, bfloat)
DEFINE_NAX_HALF_FP8(nax_gemm_half_fp8e4m3_f32_t64x64w4,  64, 64, 4, float)

#define DEFINE_NAX_HALF_FP8_SCALED(NAME, BM, BN, NSG, OUT_T)                                     \
kernel void NAME(device half*            A_half   [[buffer(0)]],                                 \
                 device uchar*           W_fp8    [[buffer(1)]],                                 \
                 device const float*     x_scales [[buffer(2)]],                                 \
                 device const float*     w_scales [[buffer(3)]],                                 \
                 device OUT_T*           C        [[buffer(4)]],                                 \
                 constant NaxGemmParams& p        [[buffer(5)]],                                 \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), uint(BN), p.swz_log);             \
    const int M = int(p.m), N = int(p.n), K = int(p.k);                                          \
    const int M_pad = int(p.pad[0] > p.m ? p.pad[0] : p.m);                                      \
    const int m0 = int(stg.y) * (BM), n0 = int(stg.x) * (BN);                                    \
    if (m0 >= M || n0 >= N) return;                                                              \
    nax_half_fp8e4m3_tile<BM, BN, NSG, OUT_T>(A_half, W_fp8, x_scales, w_scales, C, s_xs, s_ws,  \
                                              M, N, K, m0, n0, 0u, (p.flags & 2u) != 0u, tid, M_pad);\
}

DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t64,     64,  64, 4, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t32,     32,  64, 2, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t64,      64,  64, 4, float)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t32,      32,  64, 2, float)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t16x32,  16,  32, 2, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t64x32,  64,  32, 4, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t128x64,  128,  64, 8, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t128x128, 128, 128, 8, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t128x128,  128, 128, 8, float)
// v0.13.0 Zero-padded static-slice F32 `lm_head` (`R = 5..32`, `V = 200058, D = 2304`):
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t16x32,     16,  32, 2, float)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t32x32,     32,  32, 2, float)
// v0.15.0 Zero-padded static-slice F32 `lm_head` (`R = 33..48`, `m_pad = 48` + `swz_log = 3`):
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t16x64,     16,  64, 2, float)

#define DEFINE_NAX_INPROJ_UNI_HALF_FP8(NAME, BM, BN, NSG)                                        \
kernel void NAME(device uchar*             W        [[buffer(0)]],                               \
                 device const float*       w_scales [[buffer(1)]],                               \
                 device half*              x_q      [[buffer(2)]],                               \
                 device half*              x_k      [[buffer(3)]],                               \
                 device half*              x_v      [[buffer(4)]],                               \
                 device const float*       s_q      [[buffer(5)]],                               \
                 device const float*       s_k      [[buffer(6)]],                               \
                 device const float*       s_v      [[buffer(7)]],                               \
                 device bfloat*            out_q    [[buffer(8)]],                               \
                 device bfloat*            out_r    [[buffer(9)]],                               \
                 device bfloat*            out_gate [[buffer(10)]],                              \
                 device bfloat*            out_sink [[buffer(11)]],                              \
                 device bfloat*            out_k    [[buffer(12)]],                              \
                 device bfloat*            out_v    [[buffer(13)]],                              \
                 device bfloat*            out_kt   [[buffer(14)]],                              \
                 device bfloat*            out_vt   [[buffer(15)]],                              \
                 constant NaxInProjParams& p        [[buffer(16)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    constexpr uint T_Q = 3072u / uint(BN);                                                       \
    constexpr uint T_R = T_Q + (384u + uint(BN) - 1u) / uint(BN);                                \
    constexpr uint T_G = T_R + 3072u / uint(BN);                                                 \
    constexpr uint T_S = T_G + 1u;                                                               \
    constexpr uint T_K = T_S + 1024u / uint(BN);                                                 \
    constexpr uint T_V = T_K + 1024u / uint(BN);                                                 \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? (T_V + 2u) : T_V;                                             \
    const uint swz_log = p.pad[1];                                                               \
    const uint2 stg    = nax_swizzle_tile(tg, p.m, max_tx * uint(BN), uint(BM), uint(BN), swz_log);\
    const int  m0      = int(stg.y) * (BM);                                                      \
    const int  M_pad   = int(p.pad[0] > p.m ? p.pad[0] : p.m);                                   \
    if (stg.x >= max_tx || m0 >= int(p.m)) return;                                               \
                                                                                                 \
    uint wrow_off;                                                                               \
    int seg_n, local_tx;                                                                         \
    device half*        A_sel;                                                                   \
    device const float* S_sel;                                                                   \
    device bfloat*      C_sel;                                                                   \
    if (stg.x < T_Q) {                                                                           \
        wrow_off = 0u;    seg_n = 3072; local_tx = int(stg.x);        A_sel = x_q; S_sel = s_q; C_sel = out_q;   \
    } else if (stg.x < T_R) {                                                                    \
        wrow_off = 3072u; seg_n = 384;  local_tx = int(stg.x - T_Q);  A_sel = x_q; S_sel = s_q; C_sel = out_r;   \
    } else if (stg.x < T_G) {                                                                    \
        wrow_off = 3456u; seg_n = 3072; local_tx = int(stg.x - T_R);  A_sel = x_q; S_sel = s_q; C_sel = out_gate;\
    } else if (stg.x < T_S) {                                                                    \
        wrow_off = 6528u; seg_n = 24;   local_tx = 0;                 A_sel = x_q; S_sel = s_q; C_sel = out_sink;\
    } else if (stg.x < T_K) {                                                                    \
        wrow_off = 6552u; seg_n = 1024; local_tx = int(stg.x - T_S);  A_sel = x_k; S_sel = s_k; C_sel = out_k;   \
    } else if (stg.x < T_V) {                                                                    \
        wrow_off = 7576u; seg_n = 1024; local_tx = int(stg.x - T_K);  A_sel = x_v; S_sel = s_v; C_sel = out_v;   \
    } else if (is_full && stg.x == T_V) {                                                        \
        wrow_off = 8600u; seg_n = 32;   local_tx = 0;                 A_sel = x_k; S_sel = s_k; C_sel = out_kt;  \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32;   local_tx = 0;                 A_sel = x_v; S_sel = s_v; C_sel = out_vt;  \
    }                                                                                            \
                                                                                                 \
    nax_half_fp8e4m3_tile<BM, BN, NSG, bfloat>(A_sel, W, S_sel, w_scales, C_sel, s_xs, s_ws,     \
                                               int(p.m), seg_n, int(p.k), m0, local_tx * (BN),   \
                                               wrow_off, (p.flags & 4u) == 0u, tid, M_pad);      \
}

DEFINE_NAX_INPROJ_UNI_HALF_FP8(nax_inproj_unified_half_fp8,         64,  64, 4)
DEFINE_NAX_INPROJ_UNI_HALF_FP8(nax_inproj_unified_half_fp8_128x128, 128, 128, 8)

#define DEFINE_NAX_INPROJ_MAIN_HALF_FP8(NAME, BM, BN, NSG)                                       \
kernel void NAME(device uchar*             W        [[buffer(0)]],                               \
                 device const float*       w_scales [[buffer(1)]],                               \
                 device half*              x_q      [[buffer(2)]],                               \
                 device half*              x_k      [[buffer(3)]],                               \
                 device half*              x_v      [[buffer(4)]],                               \
                 device const float*       s_q      [[buffer(5)]],                               \
                 device const float*       s_k      [[buffer(6)]],                               \
                 device const float*       s_v      [[buffer(7)]],                               \
                 device bfloat*            out_q    [[buffer(8)]],                               \
                 device bfloat*            out_gate [[buffer(9)]],                               \
                 device bfloat*            out_k    [[buffer(10)]],                              \
                 device bfloat*            out_v    [[buffer(11)]],                              \
                 constant NaxInProjParams& p        [[buffer(12)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    constexpr uint T_Q  = 3072u / uint(BN);                                                      \
    constexpr uint T_G  = 3072u / uint(BN);                                                      \
    constexpr uint T_K  = 1024u / uint(BN);                                                      \
    constexpr uint T_AL = 8192u / uint(BN);                                                      \
    const uint swz_log = p.pad[1];                                                               \
    const uint2 stg = nax_swizzle_tile(tg, p.m, 8192u, uint(BM), uint(BN), swz_log);             \
    const int m0    = int(stg.y) * (BM);                                                         \
    const int M_pad = int(p.pad[0] > p.m ? p.pad[0] : p.m);                                      \
    if (stg.x >= T_AL || m0 >= int(p.m)) return;                                                 \
                                                                                                 \
    uint wrow_off;                                                                               \
    int seg_n, local_tx;                                                                         \
    device half*        A_sel;                                                                   \
    device const float* S_sel;                                                                   \
    device bfloat*      C_sel;                                                                   \
    if (stg.x < T_Q) {                                                                           \
        wrow_off = 0u;    seg_n = 3072; local_tx = int(stg.x);                 A_sel = x_q; S_sel = s_q; C_sel = out_q;    \
    } else if (stg.x < T_Q + T_G) {                                                              \
        wrow_off = 3072u; seg_n = 3072; local_tx = int(stg.x - T_Q);           A_sel = x_q; S_sel = s_q; C_sel = out_gate; \
    } else if (stg.x < T_Q + T_G + T_K) {                                                        \
        wrow_off = 6144u; seg_n = 1024; local_tx = int(stg.x - (T_Q + T_G));   A_sel = x_k; S_sel = s_k; C_sel = out_k;    \
    } else {                                                                                     \
        wrow_off = 7168u; seg_n = 1024; local_tx = int(stg.x - (T_Q + T_G + T_K)); A_sel = x_v; S_sel = s_v; C_sel = out_v;\
    }                                                                                            \
    nax_half_fp8e4m3_tile<BM, BN, NSG, bfloat>(A_sel, W, S_sel, w_scales, C_sel, s_xs, s_ws,     \
                                               int(p.m), seg_n, int(p.k), m0, local_tx * (BN),   \
                                               wrow_off, true, tid, M_pad);                      \
}

DEFINE_NAX_INPROJ_MAIN_HALF_FP8(nax_inproj_main_half_fp8,         64,  64, 4)
DEFINE_NAX_INPROJ_MAIN_HALF_FP8(nax_inproj_main_half_fp8_64x32,   64,  32, 4)
DEFINE_NAX_INPROJ_MAIN_HALF_FP8(nax_inproj_main_half_fp8_128x64,  128, 64, 8)
DEFINE_NAX_INPROJ_MAIN_HALF_FP8(nax_inproj_main_half_fp8_128x128, 128, 128, 8)

// Hardware NAX `kv_taps` (`[64, K]` FP8_PerRow -> `out_k_taps [M, 32]` + `out_v_taps [M, 32]`):
// Replaces 2,048 SIMT TGs at T=2048 with 64/32 NAX TGs sharing `xk_h`/`xv_h`!
#define DEFINE_NAX_KV_TAPS_HALF_FP8(NAME, BM, NSG)                                               \
kernel void NAME(device uchar*             W        [[buffer(0)]],                               \
                 device const float*       w_scales [[buffer(1)]],                               \
                 device half*              x_k      [[buffer(2)]],                               \
                 device half*              x_v      [[buffer(3)]],                               \
                 device const float*       s_k      [[buffer(4)]],                               \
                 device const float*       s_v      [[buffer(5)]],                               \
                 device bfloat*            out_kt   [[buffer(6)]],                               \
                 device bfloat*            out_vt   [[buffer(7)]],                               \
                 constant NaxInProjParams& p        [[buffer(8)]],                               \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[32];                                                                  \
    const int m0    = int(tg.y) * (BM);                                                          \
    const int M_pad = int(p.pad[0] > p.m ? p.pad[0] : p.m);                                      \
    if (tg.x >= 2u || m0 >= int(p.m)) return;                                                    \
    const bool is_v = (tg.x != 0u);                                                              \
    nax_half_fp8e4m3_tile<BM, 32, NSG, bfloat>(is_v ? x_v : x_k, W, is_v ? s_v : s_k, w_scales,  \
                                               is_v ? out_vt : out_kt, s_xs, s_ws,               \
                                               int(p.m), 32, int(p.k), m0, 0, is_v ? 32u : 0u,   \
                                               true, tid, M_pad);                                \
}

DEFINE_NAX_KV_TAPS_HALF_FP8(nax_kv_taps_half_fp8_64, 64, 4)

// v0.12.0: 1-dispatch fused aux FP8 `half x fp8_e4m3` NAX (`w_r [384] + w_sink [24] [+ w_kv_taps [64]]`):
// Replaces 3 separate aux dispatches (`w_r`, `w_sink`, `w_kv_taps`) with 1 concurrent 64x64 dispatch alongside `main_half_fp8_128x{64,128}`!
kernel void nax_inproj_aux_half_fp8_64x64(device uchar*             W_r      [[buffer(0)]],
                                          device uchar*             W_sink   [[buffer(1)]],
                                          device uchar*             W_kvt    [[buffer(2)]],
                                          device const float*       s_r      [[buffer(3)]],
                                          device const float*       s_sink   [[buffer(4)]],
                                          device const float*       s_kvt    [[buffer(5)]],
                                          device half*              x_q      [[buffer(6)]],
                                          device half*              x_k      [[buffer(7)]],
                                          device half*              x_v      [[buffer(8)]],
                                          device const float*       sq       [[buffer(9)]],
                                          device const float*       sk       [[buffer(10)]],
                                          device const float*       sv       [[buffer(11)]],
                                          device bfloat*            out_r    [[buffer(12)]],
                                          device bfloat*            out_sink [[buffer(13)]],
                                          device bfloat*            out_kt   [[buffer(14)]],
                                          device bfloat*            out_vt   [[buffer(15)]],
                                          constant NaxInProjParams& p        [[buffer(16)]],
                                          uint2 tg  [[threadgroup_position_in_grid]],
                                          uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_xs[64];
    threadgroup float s_ws[64];
    const bool has_kvt  = (p.flags & 1u)  != 0u;
    const bool has_r    = (p.flags & 2u)  != 0u;
    const bool has_sink = (p.flags & 4u)  != 0u;
    const bool r_pr     = (p.flags & 8u)  != 0u;
    const bool s_pr     = (p.flags & 16u) != 0u;
    const bool kvt_pr   = (p.flags & 64u) != 0u;
    const int  m0       = int(tg.y) * 64;
    const int  M_pad    = int(p.pad[0] > p.m ? p.pad[0] : p.m);
    if (m0 >= int(p.m)) return;

    if (tg.x < 6u) {
        if (!has_r) return;
        nax_half_fp8e4m3_tile<64, 64, 4, bfloat>(x_q, W_r, sq, s_r, out_r, s_xs, s_ws,
                                                 int(p.m), 384, int(p.k), m0, int(tg.x) * 64, 0u, r_pr, tid, M_pad);
    } else if (tg.x == 6u) {
        if (!has_sink) return;
        nax_half_fp8e4m3_tile<64, 64, 4, bfloat>(x_q, W_sink, sq, s_sink, out_sink, s_xs, s_ws,
                                                 int(p.m), 24, int(p.k), m0, 0, 0u, s_pr, tid, M_pad);
    } else if (has_kvt && tg.x == 7u) {
        nax_half_fp8e4m3_tile<64, 64, 4, bfloat>(x_k, W_kvt, sk, s_kvt, out_kt, s_xs, s_ws,
                                                 int(p.m), 32, int(p.k), m0, 0, 0u, kvt_pr, tid, M_pad);
    } else if (has_kvt && tg.x == 8u) {
        nax_half_fp8e4m3_tile<64, 64, 4, bfloat>(x_v, W_kvt, sv, s_kvt, out_vt, s_xs, s_ws,
                                                 int(p.m), 32, int(p.k), m0, 0, 32u, kvt_pr, tid, M_pad);
    }
}

// ============================================================================
// 5. Fast-Math (`-ffast-math`) Grouped NAX MoE Prefill (`T >= 32` NVFP4 & `T >= 64` MXFP8):
//    - `nax_nv_moe_{gu,dn}_m{32,64}`: 54+ TF/s `uint2 raw_nxt` software-pipelined `bfloat x bfloat` NAX,
//      `stat_a` across 99.7% of tiles, hardware SFU `tanh`/`exp`, single `ct` (`0` spills), `cb.store`!
//    - `nax_mx_moe_{gu,dn}_f16_m{32,64}`: Native Metal 4 `device half x device metal_fp8_e4m3_format + ue8m0_block32`
//      cooperative `execution_simdgroups<NSG>` (`BM x 64`, `grid_x_gu = 18`), hardware SFU SiTU, coalesced `uint4` BF16 stores!
// ============================================================================
struct MoeNaxParams {
    uint  num_rows;
    uint  num_experts;
    uint  topk;
    uint  hidden_size;
    uint  inter_size;
    uint  flags;          // bit0: amax_pair
    float outer_denom;
    float gate_cap;
    float up_cap;
    uint  max_tiles;
    uint  pad[2];
};

struct MxMoeNaxParams {
    uint  num_rows;
    uint  num_experts;
    uint  topk;
    uint  hidden_size;
    uint  inter_size;
    uint  flags;          // bit1: scale_per_tok (`row_scales` indexed by `tok = pair_id / topk`)
    float gate_cap;
    float up_cap;
    uint  max_tiles;
    uint  pad[3];
};

inline bool nax_moe_resolve_tile(device const int* off, device const int* tiles, device const uint2* tile_map,
                                 uint E, uint BM, uint max_tiles, uint tile_idx, uint num_tiles,
                                 thread uint& out_e, thread uint& out_s0, thread uint& out_rows) {
    if (tile_idx >= num_tiles) return false;
    if (tile_idx < max_tiles) {
        const uint2 tm = tile_map[tile_idx];
        out_e    = tm.x & 0xFFFFu;
        out_rows = tm.x >> 16;
        out_s0   = tm.y;
        return true;
    }
    uint lo = 0u, hi = E;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (uint(tiles[mid]) <= tile_idx) lo = mid;
        else hi = mid;
    }
    out_e = lo;
    const uint local_t = tile_idx - uint(tiles[lo]);
    out_s0 = uint(off[lo]) + local_t * BM;
    const uint end_s = uint(off[lo + 1u]);
    out_rows = min(BM, end_s - out_s0);
    return true;
}

// <1.5 FP32 ULP (`<0.0001` BF16/FP16 ULP -> 0.000000 KL21 drift!) 1-cycle SFU `exp2` SiTU with NaN guard:
inline float nax_fast_exact_tanh(float z) {
    const float az = min(fabs(z), 10.0f);
    float m;
    if (az < 0.0625f) {
        m = fma(az * az, -0.33333334f * az, az);
    } else {
        const float em2 = exp2(-2.88539008f * az);
        m = precise::divide(1.0f - em2, 1.0f + em2);
    }
    return (as_type<uint>(z) & 0x80000000u) ? -m : m;
}

inline float nax_fast_exact_sigmoid(float g) {
    const float gc = clamp(g, -88.0f, 88.0f);
    return precise::divide(1.0f, 1.0f + exp2(-1.44269504f * gc));
}

inline bfloat nax_fast_situ_bf16(float g_scaled, float u_scaled, float weight_gamma,
                                 float inv_gate_cap, float gate_cap,
                                 float inv_up_cap, float up_cap) {
    if (ink_isnan(g_scaled) || ink_isnan(u_scaled) || ink_isnan(weight_gamma)) {
        return as_type<bfloat>(ushort(0x7FC0u));
    }
    const float g     = rA_f32(g_scaled);
    const float u     = rA_f32(u_scaled);
    const float sig_g = nax_fast_exact_sigmoid(g);
    const float g_cap = gate_cap * nax_fast_exact_tanh(g * inv_gate_cap);
    const float u_cap = up_cap   * nax_fast_exact_tanh(u * inv_up_cap);
    return as_type<bfloat>(f2bf(g_cap * sig_g * u_cap * weight_gamma));
}

inline half nax_fast_situ_half(float g_scaled, float u_scaled, float weight_gamma,
                               float inv_gate_cap, float gate_cap,
                               float inv_up_cap, float up_cap,
                               float mid_scale = 64.0f) {
    if (ink_isnan(g_scaled) || ink_isnan(u_scaled) || ink_isnan(weight_gamma)) {
        return as_type<half>(ushort(0x7E00u));
    }
    const float g     = rA_f32(g_scaled);
    const float u     = rA_f32(u_scaled);
    const float sig_g = nax_fast_exact_sigmoid(g);
    const float g_cap = gate_cap * nax_fast_exact_tanh(g * inv_gate_cap);
    const float u_cap = up_cap   * nax_fast_exact_tanh(u * inv_up_cap);
    const float v     = rA_f32(g_cap * sig_g * u_cap * weight_gamma) * mid_scale;
    return half(clamp(v, -65504.0f, 65504.0f));
}

template <uint BM>
inline void nax_nv_moe_gu_impl(device const ushort*   x_sorted,
                               device const int*      pairs,
                               device const int*      off,
                               device const int*      tiles,
                               device const uchar*    w13,
                               device const uchar*    s13,
                               device const float*    amax13,
                               device const float*    expert_wts,
                               device ushort*         mid_sorted,
                               device const uint2*    tile_map,
                               constant MoeNaxParams& p,
                               threadgroup bfloat*    Bs,
                               threadgroup float*     s_wt,
                               uint2 tg, uint tid, uint sg) {
    constexpr uint BN       = 64u, BK = 32u;
    constexpr uint SM       = BM / 2u; // 16 for BM=32, 32 for BM=64 (NSG = 4 = 128 threads!)
    constexpr uint SN       = 32u;
    constexpr uint LD       = BK + 8u; // 40 -> 10,240 B (bank-conflict-free homogeneous `bfloat x bfloat` NAX!)
    constexpr uint LC       = BN + 4u; // 68 -> 64 * 68 * 2B = 8,704 B <= 10,240 B (0-ULP BF16 gate+up!)
    constexpr uint B_STRIDE = BN * LD;

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * 32u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    if (tid < rows) {
        s_wt[tid] = expert_wts[uint(pairs[s0 + tid])];
    }

    const uint is_up = sg & 1u;
    const uint sr    = (sg >> 1) * SM;
    const uint sc    = is_up * SN;

    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all(
        (device bfloat*)x_sorted, dextents<int, 2>(int(H), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const uint  br    = tid >> 1; // 0..31 = gate cols, 32..63 = up cols
    const uint  bq    = tid & 1u;
    const uint  wcol  = n0 + (br & 31u);
    const bool  w_ok  = (wcol < I);
    const ulong wrow  = ulong(e) * 2ul * I + (br >= 32u ? I : 0ul) + min(wcol, I - 1u);
    device const uchar* wp_row = w13 + wrow * (H >> 1) + bq * 8u;
    device const uchar* sp_row = s13 + wrow * (H >> 4) + bq;
    const bool  w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
    const uint  b_off = br * LD + bq * 16u;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && gk < H) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st   = {1, int(LD)};
    const uint n_steps = (H + BK - 1u) / BK;
    const bool stat_a  = (rows == BM) && (s0 + BM <= vp_cap) && ((H & (BK - 1u)) == 0u);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
            (device bfloat*)(x_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            if (sr < rows) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sr < rows) {
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1-pass 0-ULP `bfloat` hardware NAX `cb.store(tC)` (`8,704 B <= 10,240 B`) + 128-thread `uint4` SFU `nax_fast_situ_bf16`!
    const bool  amax_pair = (p.flags & 1u) != 0u;
    const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
    const float sc_gu     = (is_up != 0u) ? gs_u : gs_g;
    const float inv_gc    = precise::divide(1.0f, p.gate_cap);
    const float inv_uc    = precise::divide(1.0f, p.up_cap);
    threadgroup bfloat* s_gu_bf = Bs;

    if (sr < rows) {
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * sc_gu);
        }
        array<int, 2> st_c = {1, int(LC)};
        tensor<threadgroup bfloat, extents<int, int(SN), int(SM)>, tensor_inline> tC(
            s_gu_bf + sr * LC + sc, extents<int, int(SN), int(SM)>(), st_c);
        cb.store(tC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const ushort* s_gu = (threadgroup const ushort*)s_gu_bf;
    const uint cols_out = min(32u, I - n0);
    if (cols_out == 32u && ((I & 7u) == 0u) && ((ulong(mid_sorted) & 15ul) == 0ul)) {
        const uint tot_u4 = rows * 4u;
        for (uint idx = tid; idx < tot_u4; idx += 128u) {
            const uint  r  = idx >> 2;
            const uint  c8 = (idx & 3u) << 3;
            const float wt = s_wt[r];
            threadgroup const ushort* gp = s_gu + r * LC + c8;
            threadgroup const ushort* up = gp + 32u;
            uint out_w[4];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                const ushort m0 = as_type<ushort>(nax_fast_situ_bf16(bf2f(gp[2u * j]),      bf2f(up[2u * j]),      wt, inv_gc, p.gate_cap, inv_uc, p.up_cap));
                const ushort m1 = as_type<ushort>(nax_fast_situ_bf16(bf2f(gp[2u * j + 1u]), bf2f(up[2u * j + 1u]), wt, inv_gc, p.gate_cap, inv_uc, p.up_cap));
                out_w[j] = uint(m0) | (uint(m1) << 16);
            }
            *(device uint4*)(mid_sorted + ulong(s0 + r) * I + n0 + c8) = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    } else {
        const uint tot = rows * cols_out;
        for (uint idx = tid; idx < tot; idx += 128u) {
            const uint r = idx / cols_out;
            const uint c = idx % cols_out;
            mid_sorted[ulong(s0 + r) * I + n0 + c] = as_type<ushort>(
                nax_fast_situ_bf16(bf2f(s_gu[r * LC + c]), bf2f(s_gu[r * LC + 32u + c]), s_wt[r], inv_gc, p.gate_cap, inv_uc, p.up_cap));
        }
    }
}

template <uint BM>
inline void nax_nv_moe_dn_impl(device const ushort*   mid_sorted,
                               device const int*      pairs,
                               device const int*      off,
                               device const int*      tiles,
                               device const uchar*    w2,
                               device const uchar*    s2,
                               device const float*    amax2,
                               device ushort*         y_sorted,
                               device const uint2*    tile_map,
                               constant MoeNaxParams& p,
                               threadgroup bfloat*    Bs,
                               uint2 tg, uint tid, uint sg) {
    (void)pairs;
    constexpr uint BN       = 64u, BK = 32u;
    constexpr uint SM       = BM / 2u; // 16 for BM=32, 32 for BM=64 (NSG = 4 = 128 threads!)
    constexpr uint SN       = 32u;
    constexpr uint LD       = BK + 8u;
    constexpr uint B_STRIDE = BN * LD;

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * SN;

    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all(
        (device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const uint  br    = tid >> 1;
    const uint  bq    = tid & 1u;
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < H);
    const ulong wrow  = ulong(e) * H + min(wcol, H - 1u);
    device const uchar* wp_row = w2 + wrow * (I >> 1) + bq * 8u;
    device const uchar* sp_row = s2 + wrow * (I >> 4) + bq;
    const bool  w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
    const uint  b_off = br * LD + bq * 16u;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && gk < I) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st   = {1, int(LD)};
    const uint n_steps = (I + BK - 1u) / BK;
    const bool stat_a  = (rows == BM) && (s0 + BM <= vp_cap) && ((I & (BK - 1u)) == 0u);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
            (device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            if (sr < rows) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sr < rows) {
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }

    if (sr < rows && n0 + sc < H) {
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * gs2);
        }
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile(
            (device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
        auto sC = tC_tile.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
}

kernel void nax_nv_moe_gu_m32(device const ushort*   x_sorted   [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w13        [[buffer(4)]],
                              device const uchar*    s13        [[buffer(5)]],
                              device const float*    amax13     [[buffer(6)]],
                              device const float*    expert_wts [[buffer(7)]],
                              device ushort*         mid_sorted [[buffer(8)]],
                              device const uint2*    tile_map   [[buffer(9)]],
                              constant MoeNaxParams& p          [[buffer(10)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Bs[2u * 64u * 40u];
    threadgroup float s_wt[32];
    nax_nv_moe_gu_impl<32u>(x_sorted, pairs, off, tiles, w13, s13, amax13, expert_wts, mid_sorted, tile_map, p, Bs, s_wt, tg, tid, sg);
}

// High-throughput `BM=64, BN=128, BK=32, LD=32, OP_FIRST=true` NVFP4 MoE NAX:
// Exact `16,384 B <= 16 KiB` double-buffered `Bs` (2 TGs/core = 8 SGs/core), `uint4` 16B coalesced weight loads,
// halved `x_sorted`/`mid_sorted` traffic (`grid_x = 18`), and register-fused zero-TG-epilogue SiTU (`+19-28%`!).
kernel void nax_nv_moe_gu_m64(device const ushort*   x_sorted   [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w13        [[buffer(4)]],
                              device const uchar*    s13        [[buffer(5)]],
                              device const float*    amax13     [[buffer(6)]],
                              device const float*    expert_wts [[buffer(7)]],
                              device ushort*         mid_sorted [[buffer(8)]],
                              device const uint2*    tile_map   [[buffer(9)]],
                              constant MoeNaxParams& p          [[buffer(10)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 128u, BK = 32u, SM = 32u, SN = 32u, LD = 32u, B_STRIDE = BN * LD;
    alignas(16) threadgroup bfloat Bs[2u * B_STRIDE]; // Exact 16,384 B (<= 16 KiB -> 2 TGs/core)

    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * 64u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM, sc = (sg & 1u) * SN;
    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)x_sorted, dextents<int, 2>(int(H), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct_g = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    auto ct_u = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }
    }

    const uint  br    = tid;
    const uint  wcol  = n0 + (br & 63u);
    const bool  w_ok  = (wcol < I);
    const ulong wrow  = ulong(e) * 2ul * I + (br >= 64u ? I : 0ul) + min(wcol, I - 1u);
    device const uchar* wp_row = w13 + wrow * (H >> 1);
    device const uchar* sp_row = s13 + wrow * (H >> 4);
    const bool  w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool  s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint  b_off = br * LD;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && k0 + 32u <= H) {
            device const uchar* wp = wp_row + (k0 >> 1);
            uint4 raw4;
            if (w_a16) {
                raw4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw4 = uint4(a.x, a.y, b.x, b.y);
            }
            const uint si  = k0 >> 4;
            const uint sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                                  : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
            nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
        } else if (w_ok && k0 < H) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
            threadgroup uint4* zp = (threadgroup uint4*)(dp + 16u);
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st = {1, int(LD)};
    const uint n_steps   = (H + BK - 1u) / BK;
    const bool active_sg = (sr < rows);
    const bool stat_sg   = active_sg && (s0 + sr + SM <= vp_cap) && ((H & (BK - 1u)) == 0u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
        (device bfloat*)(x_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));

    for (uint s = 0u; s + 1u < n_steps; ++s) {
        if (active_sg) {
            ten_b tBg(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            ten_b tBu(Bs + (s & 1u) * B_STRIDE + (64u + sc) * LD, ext_b(), st);
            if (stat_sg) {
                auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
                op.run(sA, tBg, ct_g);
                op.run(sA, tBu, ct_u);
            } else {
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tBg, ct_g);
                op.run(sA, tBu, ct_u);
            }
        }
        stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_sg) {
        const uint s_last = n_steps - 1u;
        ten_b tBg(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        ten_b tBu(Bs + (s_last & 1u) * B_STRIDE + (64u + sc) * LD, ext_b(), st);
        if (stat_sg) {
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
            op.run(sA, tBg, ct_g);
            op.run(sA, tBu, ct_u);
        } else {
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tBg, ct_g);
            op.run(sA, tBu, ct_u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Alias `s_wt[64]` onto `Bs` after K-loop (keeps total TG SRAM at exact 16,384 B).
    threadgroup float* s_wt = (threadgroup float*)Bs;
    if (tid < rows) s_wt[tid] = expert_wts[uint(pairs[s0 + tid])];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_sg && n0 + sc < I) {
        const bool  amax_pair = (p.flags & 1u) != 0u;
        const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
        const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
        const float inv_gc    = precise::divide(1.0f, p.gate_cap);
        const float inv_uc    = precise::divide(1.0f, p.up_cap);
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
            if (ct_g.is_valid_element(i)) {
                const auto coords = ct_g.get_multidimensional_index(i);
                const uint r_loc  = sr + uint(coords[1]);
                const float wt    = (r_loc < rows) ? s_wt[r_loc] : 0.0f;
                cb[i] = nax_fast_situ_bf16(ct_g[i] * gs_g, ct_u[i] * gs_u, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            }
        }
        if (sr + SM <= rows && n0 + sc + SN <= I) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tM_all((device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
            auto sC = tM_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
            cb.store(sC);
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tM_tile((device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));
            auto sC = tM_tile.slice(int(n0 + sc), int(sr));
            cb.store(sC);
        }
    }
}

kernel void nax_nv_moe_dn_m32(device const ushort*   mid_sorted [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w2         [[buffer(4)]],
                              device const uchar*    s2         [[buffer(5)]],
                              device const float*    amax2      [[buffer(6)]],
                              device ushort*         y_sorted   [[buffer(7)]],
                              device const uint2*    tile_map   [[buffer(8)]],
                              constant MoeNaxParams& p          [[buffer(9)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Bs[2u * 64u * 40u];
    nax_nv_moe_dn_impl<32u>(mid_sorted, pairs, off, tiles, w2, s2, amax2, y_sorted, tile_map, p, Bs, tg, tid, sg);
}

kernel void nax_nv_moe_dn_m64(device const ushort*   mid_sorted [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w2         [[buffer(4)]],
                              device const uchar*    s2         [[buffer(5)]],
                              device const float*    amax2      [[buffer(6)]],
                              device ushort*         y_sorted   [[buffer(7)]],
                              device const uint2*    tile_map   [[buffer(8)]],
                              constant MoeNaxParams& p          [[buffer(9)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    (void)pairs;
    constexpr uint BM = 64u, BN = 128u, BK = 32u, SM = 32u, SN = 32u, LD = 32u, B_STRIDE = BN * LD;
    alignas(16) threadgroup bfloat Bs[2u * B_STRIDE]; // Exact 16,384 B (<= 16 KiB -> 2 TGs/core)

    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM, sc = (sg & 1u) * 64u;
    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct0 = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    auto ct1 = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) { ct0[i] = 0.0f; ct1[i] = 0.0f; }
    }

    const uint  br    = tid;
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < H);
    const ulong wrow  = ulong(e) * H + min(wcol, H - 1u);
    device const uchar* wp_row = w2 + wrow * (I >> 1);
    device const uchar* sp_row = s2 + wrow * (I >> 4);
    const bool  w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool  s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint  b_off = br * LD;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && k0 + 32u <= I) {
            device const uchar* wp = wp_row + (k0 >> 1);
            uint4 raw4;
            if (w_a16) {
                raw4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw4 = uint4(a.x, a.y, b.x, b.y);
            }
            const uint si  = k0 >> 4;
            const uint sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                                  : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
            nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
        } else if (w_ok && k0 < I) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
            threadgroup uint4* zp = (threadgroup uint4*)(dp + 16u);
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st = {1, int(LD)};
    const uint n_steps   = (I + BK - 1u) / BK;
    const bool active_sg = (sr < rows);
    const bool stat_sg   = active_sg && (s0 + sr + SM <= vp_cap) && ((I & (BK - 1u)) == 0u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
        (device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));

    for (uint s = 0u; s + 1u < n_steps; ++s) {
        if (active_sg) {
            ten_b tB0(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            ten_b tB1(Bs + (s & 1u) * B_STRIDE + (sc + 32u) * LD, ext_b(), st);
            if (stat_sg) {
                auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
                op.run(sA, tB0, ct0);
                op.run(sA, tB1, ct1);
            } else {
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tB0, ct0);
                op.run(sA, tB1, ct1);
            }
        }
        stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_sg) {
        const uint s_last = n_steps - 1u;
        ten_b tB0(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        ten_b tB1(Bs + (s_last & 1u) * B_STRIDE + (sc + 32u) * LD, ext_b(), st);
        if (stat_sg) {
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
            op.run(sA, tB0, ct0);
            op.run(sA, tB1, ct1);
        } else {
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tB0, ct0);
            op.run(sA, tB1, ct1);
        }
    }

    if (active_sg) {
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        if (n0 + sc < H) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct0.get_capacity(); ++i) if (ct0.is_valid_element(i)) cb[i] = bfloat(ct0[i] * gs2);
            if (sr + SM <= rows && n0 + sc + SN <= H) {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)));
                auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
                cb.store(sC);
            } else {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
                auto sC = tC_tile.slice(int(n0 + sc), int(sr));
                cb.store(sC);
            }
        }
        if (n0 + sc + 32u < H) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct1.get_capacity(); ++i) if (ct1.is_valid_element(i)) cb[i] = bfloat(ct1[i] * gs2);
            if (sr + SM <= rows && n0 + sc + 32u + SN <= H) {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)));
                auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc + 32u), int(s0 + sr));
                cb.store(sC);
            } else {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
                auto sC = tC_tile.slice(int(n0 + sc + 32u), int(sr));
                cb.store(sC);
            }
        }
    }
}

template <uint BM>
inline void nax_mx_moe_gu_f16_impl(device half*             x_sorted,
                                   device const int*        pairs,
                                   device const int*        off,
                                   device const int*        tiles,
                                   device uchar*            w13,
                                   device uchar*            s13,
                                   device const float*      expert_wts,
                                   device half*             mid_sorted,
                                   device const uint2*      tile_map,
                                   device const float*      row_scales,
                                   constant MxMoeNaxParams& p,
                                   threadgroup ushort*      s_gate,
                                   threadgroup float*       s_rs,
                                   threadgroup float*       s_wt,
                                   uint2 tg, uint tid) {
    constexpr uint BN  = 64u;
    constexpr uint NSG = (BM == 32u) ? 2u : 4u;
    constexpr uint NT  = NSG * 32u;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const bool scale_per_tok = (p.flags & 2u) != 0u;
    if (tid < rows) {
        const uint gs_idx  = s0 + tid;
        const uint pair_id = uint(pairs[gs_idx]);
        s_rs[tid] = row_scales[scale_per_tok ? (pair_id / p.topk) : gs_idx];
        s_wt[tid] = expert_wts[pair_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (rows == BM) && (s0 + BM <= vp_cap);
    const uint cols_n = min(BN, I - n0);
    array<int, 2> stA   = {1, int(H)};
    array<int, 2> stMid = {1, int(I)};

    using blk_t      = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all  = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t    = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(x_sorted, dextents<int, 2>(int(H), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(BM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<int(NSG)>> op;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();

    _Pragma("clang loop unroll(disable)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) ct[i] = 0.0f;
        }
        const ulong wrow = ulong(e) * 2ul * I + ulong(pass) * I + n0;
        ten_b_t tB;
        nax_init_dev_block32<metal_fp8_e4m3_format>(
            tB, w13 + wrow * H, int(H), int(cols_n), 1, int(H), s13 + wrow * (H >> 5));
        if (stat_m) {
            auto sA = tA_all.template slice<dynamic_extent, int(BM)>(0, int(s0));
            op.run(sA, tB, ct);
        } else {
            ten_a_all tA_tail(x_sorted + ulong(s0) * H, dextents<int, 2>(int(H), int(rows)), stA);
            op.run(tA_tail, tB, ct);
        }

        if (pass == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    const auto coords = ct.get_multidimensional_index(i);
                    const uint r_loc  = uint(coords[1]);
                    const float rs    = (r_loc < rows) ? s_rs[r_loc] : 0.0f;
                    s_gate[uint(i) * NT + tid] = f2bf(ct[i] * rs);
                }
            }
        }
    }

    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, half>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            const auto coords = ct.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                const float rs   = s_rs[r_loc];
                const float wt   = s_wt[r_loc];
                const float g_bf = bf2f(s_gate[uint(i) * NT + tid]);
                cb[i] = nax_fast_situ_half(g_bf, ct[i] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            } else {
                cb[i] = half(0.0h);
            }
        }
    }

    ten_a_all tMid(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stMid);
    auto sC = tMid.slice(int(n0), 0);
    cb.store(sC);
}

template <uint BM>
inline void nax_mx_moe_dn_f16_impl(device half*             mid_sorted,
                                   device const int*        pairs,
                                   device const int*        off,
                                   device const int*        tiles,
                                   device uchar*            w2,
                                   device uchar*            s2,
                                   device ushort*           y_sorted,
                                   device const uint2*      tile_map,
                                   constant MxMoeNaxParams& p,
                                   uint2 tg) {
    (void)pairs;
    constexpr uint BN  = 64u;
    constexpr uint NSG = (BM == 32u) ? 2u : 4u;
    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    const uint col_tg = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (col_tg >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (rows == BM) && (s0 + BM <= vp_cap);
    const uint cols_n = min(BN, H - col_tg);
    array<int, 2> stA = {1, int(I)};
    array<int, 2> stY = {1, int(H)};

    using blk_t      = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all  = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t    = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(BM)>(0, 0));

    ten_b_t tB;
    const ulong wrow = ulong(e) * H + col_tg;
    nax_init_dev_block32<metal_fp8_e4m3_format>(
        tB, w2 + wrow * I, int(I), int(cols_n), 1, int(I), s2 + wrow * (I >> 5));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<int(NSG)>> op;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }
    if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(BM)>(0, int(s0));
        op.run(sA, tB, ct);
    } else {
        ten_a_all tA_tail(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stA);
        op.run(tA_tail, tB, ct);
    }

    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * 0.015625f);
    }
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tY(
        (device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
    auto sC = tY.slice(int(col_tg), 0);
    cb.store(sC);
}

kernel void nax_mx_moe_gu_f16_m32(device half*             x_sorted   [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w13        [[buffer(4)]],
                                  device uchar*            s13        [[buffer(5)]],
                                  device const float*      expert_wts [[buffer(6)]],
                                  device half*             mid_sorted [[buffer(7)]],
                                  device const uint2*      tile_map   [[buffer(8)]],
                                  device const float*      row_scales [[buffer(9)]],
                                  constant MxMoeNaxParams& p          [[buffer(10)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup ushort s_gate[32u * 64u];
    threadgroup float  s_rs[32];
    threadgroup float  s_wt[32];
    nax_mx_moe_gu_f16_impl<32u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts, mid_sorted, tile_map, row_scales, p, s_gate, s_rs, s_wt, tg, tid);
}

// High-throughput `execution_simdgroup` `BM=64, BN=128` MXFP8 MoE (0-512 B TG SRAM, static sB slices, register-fused SiTU!)
kernel void nax_mx_moe_gu_f16_m64(device half*             x_sorted   [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w13        [[buffer(4)]],
                                  device uchar*            s13        [[buffer(5)]],
                                  device const float*      expert_wts [[buffer(6)]],
                                  device half*             mid_sorted [[buffer(7)]],
                                  device const uint2*      tile_map   [[buffer(8)]],
                                  device const float*      row_scales [[buffer(9)]],
                                  constant MxMoeNaxParams& p          [[buffer(10)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  tid [[thread_index_in_threadgroup]],
                                  uint  sg  [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64u, SM = 32u, SN = 32u;
    threadgroup float s_rs[64];
    threadgroup float s_wt[64];

    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * 64u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const bool scale_per_tok = (p.flags & 2u) != 0u;
    if (tid < rows) {
        const uint gs_idx  = s0 + tid;
        const uint pair_id = uint(pairs[gs_idx]);
        s_rs[tid] = row_scales[scale_per_tok ? (pair_id / p.topk) : gs_idx];
        s_wt[tid] = expert_wts[pair_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * SN;
    if (sr >= rows || n0 + sc >= I) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const uint cols_n = min(SN, I - (n0 + sc));
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    const bool stat_n = (cols_n == SN);
    array<int, 2> stA   = {1, int(H)};
    array<int, 2> stMid = {1, int(I)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(x_sorted, dextents<int, 2>(int(H), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    ten_b_t tBg, tBu;
    const ulong wrow_g = ulong(e) * 2ul * I + (n0 + sc);
    const ulong wrow_u = wrow_g + I;
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBg, w13 + wrow_g * H, int(H), int(cols_n), 1, int(H), s13 + wrow_g * (H >> 5));
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBu, w13 + wrow_u * H, int(H), int(cols_n), 1, int(H), s13 + wrow_u * (H >> 5));

    auto ct_g = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct_u = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }
    }

    if (stat_m && stat_n) {
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sBg = tBg.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sBu = tBu.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sBg, ct_g);
        op.run(sA, sBu, ct_u);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tBg, ct_g);
        op.run(sA, tBu, ct_u);
    } else {
        ten_a_all tA_tail(x_sorted + ulong(s0 + sr) * H, dextents<int, 2>(int(H), int(rows - sr)), stA);
        op.run(tA_tail, tBg, ct_g);
        op.run(tA_tail, tBu, ct_u);
    }

    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, half>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) {
            const auto coords = ct_g.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = sr + uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                const float rs = s_rs[r_loc];
                const float wt = s_wt[r_loc];
                cb[i] = nax_fast_situ_half(ct_g[i] * rs, ct_u[i] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            } else {
                cb[i] = half(0.0h);
            }
        }
    }

    if (sr + SM <= rows && stat_n) {
        ten_a_all tM_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stMid);
        auto sC = tM_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC);
    } else {
        ten_a_all tMid(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stMid);
        auto sC = tMid.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
}

kernel void nax_mx_moe_dn_f16_m32(device half*             mid_sorted [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w2         [[buffer(4)]],
                                  device uchar*            s2         [[buffer(5)]],
                                  device ushort*           y_pair     [[buffer(6)]],
                                  device const uint2*      tile_map   [[buffer(7)]],
                                  constant MxMoeNaxParams& p          [[buffer(8)]],
                                  uint2 tg  [[threadgroup_position_in_grid]]) {
    nax_mx_moe_dn_f16_impl<32u>(mid_sorted, pairs, off, tiles, w2, s2, y_pair, tile_map, p, tg);
}

kernel void nax_mx_moe_dn_f16_m64(device half*             mid_sorted [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w2         [[buffer(4)]],
                                  device uchar*            s2         [[buffer(5)]],
                                  device ushort*           y_sorted   [[buffer(6)]],
                                  device const uint2*      tile_map   [[buffer(7)]],
                                  constant MxMoeNaxParams& p          [[buffer(8)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  sg  [[simdgroup_index_in_threadgroup]]) {
    (void)pairs;
    constexpr uint BM = 64u, BN = 128u, SM = 32u, SN = 32u;
    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * 64u;
    if (sr >= rows || n0 + sc >= H) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    array<int, 2> stA = {1, int(I)};
    array<int, 2> stY = {1, int(H)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto ct0 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct1 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) { ct0[i] = 0.0f; ct1[i] = 0.0f; }
    }

    const uint cols0 = min(SN, H - (n0 + sc));
    const bool has1  = (n0 + sc + 32u < H);
    const uint cols1 = has1 ? min(SN, H - (n0 + sc + 32u)) : 0u;

    ten_b_t tB0;
    const ulong wrow0 = ulong(e) * H + (n0 + sc);
    nax_init_dev_block32<metal_fp8_e4m3_format>(tB0, w2 + wrow0 * I, int(I), int(cols0), 1, int(I), s2 + wrow0 * (I >> 5));

    if (stat_m && cols0 == SN && has1 && cols1 == SN) {
        ten_b_t tB1;
        const ulong wrow1 = wrow0 + 32ul;
        nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(SN), 1, int(I), s2 + wrow1 * (I >> 5));
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sB0 = tB0.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sB1 = tB1.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sB0, ct0);
        op.run(sA, sB1, ct1);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(sA, tB1, ct1);
        }
    } else {
        ten_a_all tA_tail(mid_sorted + ulong(s0 + sr) * I, dextents<int, 2>(int(I), int(rows - sr)), stA);
        op.run(tA_tail, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(tA_tail, tB1, ct1);
        }
    }

    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) if (ct0.is_valid_element(i)) cb[i] = bfloat(ct0[i] * 0.015625f);
    if (sr + SM <= rows && cols0 == SN) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
        auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
        auto sC = tY.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
    if (has1) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct1.get_capacity(); ++i) if (ct1.is_valid_element(i)) cb[i] = bfloat(ct1[i] * 0.015625f);
        if (sr + SM <= rows && cols1 == SN) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
            auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc + 32u), int(s0 + sr));
            cb.store(sC);
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
            auto sC = tY.slice(int(n0 + sc + 32u), int(sr));
            cb.store(sC);
        }
    }
}

// ============================================================================
// 6. High-Throughput `BM ∈ {64, 96, 128}, BK=64, GX=32` Direct-Gather NVFP4 & MXFP8 MoE NAX:
//    - Direct `mlp_in` (BF16) / `x_half` (range-guarded `half` + `row_sc <= 65504`) gather via `pairs`
//      (ZERO `gather_x_sorted` 151 MB SLC thrash!).
//    - Exact `16 KiB` double-buffered `Ws[2 * 64 * 64]` (2 TGs/core!) with `fetch(kb+1) -> MMA -> decode`
//      software pipelining; `BM=128` (8 SGs = 256T) assigns 1 block16/thread with 0 idle decode threads!
//    - Unrolled `nv_decode_block16_to_half_v2` (zero-loop bitmasks + `half2` pack) matches BF16 decode speed.
//    - Paired `[gate_16 | up_16]` 16x32x16 NAX MMA fuses SiTU in registers with zero TG epilogue!
// ============================================================================
inline short2 nax_frag16_coord(uint lane) {
    const short qid = short(lane >> 2);
    return short2(((qid & 2) | (short(lane) & 1)) * 4,
                  (qid & 4) | ((short(lane) >> 1) & 3));
}

#define NV_E2M1_PAIR_ROW(S, HI) \
    half2(half( 0.0f*(S)), half((HI)*(S))), half2(half( 0.5f*(S)), half((HI)*(S))), \
    half2(half( 1.0f*(S)), half((HI)*(S))), half2(half( 1.5f*(S)), half((HI)*(S))), \
    half2(half( 2.0f*(S)), half((HI)*(S))), half2(half( 3.0f*(S)), half((HI)*(S))), \
    half2(half( 4.0f*(S)), half((HI)*(S))), half2(half( 6.0f*(S)), half((HI)*(S))), \
    half2(half(-0.0f*(S)), half((HI)*(S))), half2(half(-0.5f*(S)), half((HI)*(S))), \
    half2(half(-1.0f*(S)), half((HI)*(S))), half2(half(-1.5f*(S)), half((HI)*(S))), \
    half2(half(-2.0f*(S)), half((HI)*(S))), half2(half(-3.0f*(S)), half((HI)*(S))), \
    half2(half(-4.0f*(S)), half((HI)*(S))), half2(half(-6.0f*(S)), half((HI)*(S)))

#define NV_E2M1_PAIR_TABLE(NAME, S) \
constant half2 NAME[256] = {        \
    NV_E2M1_PAIR_ROW(S,  0.0f), NV_E2M1_PAIR_ROW(S,  0.5f), NV_E2M1_PAIR_ROW(S,  1.0f), NV_E2M1_PAIR_ROW(S,  1.5f), \
    NV_E2M1_PAIR_ROW(S,  2.0f), NV_E2M1_PAIR_ROW(S,  3.0f), NV_E2M1_PAIR_ROW(S,  4.0f), NV_E2M1_PAIR_ROW(S,  6.0f), \
    NV_E2M1_PAIR_ROW(S, -0.0f), NV_E2M1_PAIR_ROW(S, -0.5f), NV_E2M1_PAIR_ROW(S, -1.0f), NV_E2M1_PAIR_ROW(S, -1.5f), \
    NV_E2M1_PAIR_ROW(S, -2.0f), NV_E2M1_PAIR_ROW(S, -3.0f), NV_E2M1_PAIR_ROW(S, -4.0f), NV_E2M1_PAIR_ROW(S, -6.0f)  \
};

NV_E2M1_PAIR_TABLE(kNvE2m1PairLut,    1.0f)

#undef NV_E2M1_PAIR_TABLE
#undef NV_E2M1_PAIR_ROW

// Exact FP16 representation of `E4M3FN(b) * 2^-4` (max 28.0 * 6.0 = 168.0 << 65504; min non-zero 2^-13 * 0.5 = 2^-14 = exact min normal FP16 -> ZERO subnormal FTZ & 0-ULP exact across all 256 x 16 pairs!).
constant ushort kNvE4m3HalfM4[256] = {
    0x0000u, 0x0800u, 0x0C00u, 0x0E00u, 0x1000u, 0x1100u, 0x1200u, 0x1300u, 0x1400u, 0x1480u, 0x1500u, 0x1580u, 0x1600u, 0x1680u, 0x1700u, 0x1780u,
    0x1800u, 0x1880u, 0x1900u, 0x1980u, 0x1A00u, 0x1A80u, 0x1B00u, 0x1B80u, 0x1C00u, 0x1C80u, 0x1D00u, 0x1D80u, 0x1E00u, 0x1E80u, 0x1F00u, 0x1F80u,
    0x2000u, 0x2080u, 0x2100u, 0x2180u, 0x2200u, 0x2280u, 0x2300u, 0x2380u, 0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, 0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, 0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, 0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, 0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, 0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x7E00u,
    0x8000u, 0x8800u, 0x8C00u, 0x8E00u, 0x9000u, 0x9100u, 0x9200u, 0x9300u, 0x9400u, 0x9480u, 0x9500u, 0x9580u, 0x9600u, 0x9680u, 0x9700u, 0x9780u,
    0x9800u, 0x9880u, 0x9900u, 0x9980u, 0x9A00u, 0x9A80u, 0x9B00u, 0x9B80u, 0x9C00u, 0x9C80u, 0x9D00u, 0x9D80u, 0x9E00u, 0x9E80u, 0x9F00u, 0x9F80u,
    0xA000u, 0xA080u, 0xA100u, 0xA180u, 0xA200u, 0xA280u, 0xA300u, 0xA380u, 0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u,
    0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u, 0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u,
    0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u, 0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u,
    0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u, 0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u,
    0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0xC380u, 0xC400u, 0xC480u, 0xC500u, 0xC580u, 0xC600u, 0xC680u, 0xC700u, 0xC780u,
    0xC800u, 0xC880u, 0xC900u, 0xC980u, 0xCA00u, 0xCA80u, 0xCB00u, 0xCB80u, 0xCC00u, 0xCC80u, 0xCD00u, 0xCD80u, 0xCE00u, 0xCE80u, 0xCF00u, 0x7E00u,
};

inline void nv_decode_block16_to_half_lut(uint2 raw, uint s_byte, threadgroup half* dst) {
    threadgroup half2* dp = (threadgroup half2*)dst;
    if (__builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)) {
        threadgroup uint4* zp = (threadgroup uint4*)dst;
        zp[0] = uint4(0x7E007E00u);
        zp[1] = uint4(0x7E007E00u);
        return;
    }
    const half2 sf = half2(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8))));
    dp[0] = kNvE2m1PairLut[(raw.x      ) & 0xFFu] * sf;
    dp[1] = kNvE2m1PairLut[(raw.x >>  8) & 0xFFu] * sf;
    dp[2] = kNvE2m1PairLut[(raw.x >> 16) & 0xFFu] * sf;
    dp[3] = kNvE2m1PairLut[(raw.x >> 24)        ] * sf;
    dp[4] = kNvE2m1PairLut[(raw.y      ) & 0xFFu] * sf;
    dp[5] = kNvE2m1PairLut[(raw.y >>  8) & 0xFFu] * sf;
    dp[6] = kNvE2m1PairLut[(raw.y >> 16) & 0xFFu] * sf;
    dp[7] = kNvE2m1PairLut[(raw.y >> 24)        ] * sf;
}

// Zero-bank-conflict XOR-swizzled block16 decoders (LD=64: swz=(row&7)<<3; LD=32: swz=(row&7)<<2):
// Uses `kNvE4m3HalfM4` (`2^-4` shift) so every `(E4M3, E2M1)` product is an exact normal FP16 (zero FTZ)!
inline void nv_decode_block16_to_half_lut_swz64(uint2 raw, uint s_byte,
                                                threadgroup half* dp0, threadgroup half* dp1) {
    if (__builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)) {
        *(threadgroup uint4*)dp0 = uint4(0x7E007E00u);
        *(threadgroup uint4*)dp1 = uint4(0x7E007E00u);
        return;
    }
    const half2 sf = half2(as_type<half>(kNvE4m3HalfM4[s_byte & 0xFFu]));
    threadgroup half2* p0 = (threadgroup half2*)dp0;
    threadgroup half2* p1 = (threadgroup half2*)dp1;
    p0[0] = kNvE2m1PairLut[(raw.x      ) & 0xFFu] * sf;
    p0[1] = kNvE2m1PairLut[(raw.x >>  8) & 0xFFu] * sf;
    p0[2] = kNvE2m1PairLut[(raw.x >> 16) & 0xFFu] * sf;
    p0[3] = kNvE2m1PairLut[(raw.x >> 24)        ] * sf;
    p1[0] = kNvE2m1PairLut[(raw.y      ) & 0xFFu] * sf;
    p1[1] = kNvE2m1PairLut[(raw.y >>  8) & 0xFFu] * sf;
    p1[2] = kNvE2m1PairLut[(raw.y >> 16) & 0xFFu] * sf;
    p1[3] = kNvE2m1PairLut[(raw.y >> 24)        ] * sf;
}

inline void nv_decode_block16_to_bf16_lut_swz64(uint2 raw, uint s_byte,
                                                threadgroup bfloat* dp0, threadgroup bfloat* dp1) {
    if (__builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)) {
        *(threadgroup uint4*)dp0 = uint4(0x7FC07FC0u);
        *(threadgroup uint4*)dp1 = uint4(0x7FC07FC0u);
        return;
    }
    const float sf = float(as_type<half>(kNvE4m3HalfM4[s_byte & 0xFFu])) * 16.0f;
    const float2 p0 = float2(kNvE2m1PairLut[(raw.x      ) & 0xFFu]) * sf;
    const float2 p1 = float2(kNvE2m1PairLut[(raw.x >>  8) & 0xFFu]) * sf;
    const float2 p2 = float2(kNvE2m1PairLut[(raw.x >> 16) & 0xFFu]) * sf;
    const float2 p3 = float2(kNvE2m1PairLut[(raw.x >> 24)        ]) * sf;
    const float2 p4 = float2(kNvE2m1PairLut[(raw.y      ) & 0xFFu]) * sf;
    const float2 p5 = float2(kNvE2m1PairLut[(raw.y >>  8) & 0xFFu]) * sf;
    const float2 p6 = float2(kNvE2m1PairLut[(raw.y >> 16) & 0xFFu]) * sf;
    const float2 p7 = float2(kNvE2m1PairLut[(raw.y >> 24)        ]) * sf;
    *(threadgroup uint4*)dp0 = uint4(
        (as_type<uint>(p0.x) >> 16) | (as_type<uint>(p0.y) & 0xFFFF0000u),
        (as_type<uint>(p1.x) >> 16) | (as_type<uint>(p1.y) & 0xFFFF0000u),
        (as_type<uint>(p2.x) >> 16) | (as_type<uint>(p2.y) & 0xFFFF0000u),
        (as_type<uint>(p3.x) >> 16) | (as_type<uint>(p3.y) & 0xFFFF0000u));
    *(threadgroup uint4*)dp1 = uint4(
        (as_type<uint>(p4.x) >> 16) | (as_type<uint>(p4.y) & 0xFFFF0000u),
        (as_type<uint>(p5.x) >> 16) | (as_type<uint>(p5.y) & 0xFFFF0000u),
        (as_type<uint>(p6.x) >> 16) | (as_type<uint>(p6.y) & 0xFFFF0000u),
        (as_type<uint>(p7.x) >> 16) | (as_type<uint>(p7.y) & 0xFFFF0000u));
}

inline void nv_decode_block16_to_bf16_swz64(uint2 raw, uint s_byte,
                                            threadgroup bfloat* dp0, threadgroup bfloat* dp1) {
    if (__builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)) {
        *(threadgroup uint4*)dp0 = uint4(0x7FC07FC0u);
        *(threadgroup uint4*)dp1 = uint4(0x7FC07FC0u);
        return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * NV_FOLD;
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const uint v = w2[i];
        const float2 c0 = float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12))) * sf;
        const float2 c1 = float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8))) * sf;
        const float2 c2 = float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4))) * sf;
        const float2 c3 = float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)))       * sf;
        o[4 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
        o[4 * i + 1] = (as_type<uint>(c2.x) >> 16) | (as_type<uint>(c3.x) & 0xFFFF0000u);
        o[4 * i + 2] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
        o[4 * i + 3] = (as_type<uint>(c2.y) >> 16) | (as_type<uint>(c3.y) & 0xFFFF0000u);
    }
    *(threadgroup uint4*)dp0 = uint4(o[0], o[1], o[2], o[3]);
    *(threadgroup uint4*)dp1 = uint4(o[4], o[5], o[6], o[7]);
}

template <typename T>
inline void nax_load_b16x32_swz64_t(const threadgroup T* base,
                                    uint kk1,
                                    short2 sc,
                                    thread vec<T, 8> (&B0)[2],
                                    thread vec<T, 8> (&B1)[2]) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const uint swz = (r0 & 7u) << 3;
    const uint c0  = (kk1 + cx) ^ swz;
    const uint c1  = (kk1 + 16u + cx) ^ swz;
    const vec<T, 4> b00_0 = *(const threadgroup vec<T, 4>*)(base + r0 * 64u + c0);
    const vec<T, 4> b00_1 = *(const threadgroup vec<T, 4>*)(base + r1 * 64u + c0);
    const vec<T, 4> b01_0 = *(const threadgroup vec<T, 4>*)(base + r0 * 64u + c1);
    const vec<T, 4> b01_1 = *(const threadgroup vec<T, 4>*)(base + r1 * 64u + c1);
    const vec<T, 4> b10_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * 64u + c0);
    const vec<T, 4> b10_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * 64u + c0);
    const vec<T, 4> b11_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * 64u + c1);
    const vec<T, 4> b11_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * 64u + c1);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[0][j] = b00_0[j]; B0[0][4 + j] = b00_1[j];
        B0[1][j] = b01_0[j]; B0[1][4 + j] = b01_1[j];
        B1[0][j] = b10_0[j]; B1[0][4 + j] = b10_1[j];
        B1[1][j] = b11_0[j]; B1[1][4 + j] = b11_1[j];
    }
}

// Optimal 2-way (lower bound for 32 lanes x 8B) LD=32 half-swap swizzle: swz = ((row >> 1) & 1) << 4!
// Keeps every 16-element (32 B) block contiguous while spreading rows across all 32 banks uniformly.
template <typename T>
inline void nax_load_b16x32_swz32_t(const threadgroup T* base,
                                    short2 sc,
                                    thread vec<T, 8> (&B0)[2],
                                    thread vec<T, 8> (&B1)[2]) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const uint swz = ((r0 >> 1) & 1u) << 4;
    const uint c0  = cx ^ swz;
    const uint c1  = (16u + cx) ^ swz;
    const vec<T, 4> b00_0 = *(const threadgroup vec<T, 4>*)(base + r0 * 32u + c0);
    const vec<T, 4> b00_1 = *(const threadgroup vec<T, 4>*)(base + r1 * 32u + c0);
    const vec<T, 4> b01_0 = *(const threadgroup vec<T, 4>*)(base + r0 * 32u + c1);
    const vec<T, 4> b01_1 = *(const threadgroup vec<T, 4>*)(base + r1 * 32u + c1);
    const vec<T, 4> b10_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * 32u + c0);
    const vec<T, 4> b10_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * 32u + c0);
    const vec<T, 4> b11_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * 32u + c1);
    const vec<T, 4> b11_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * 32u + c1);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[0][j] = b00_0[j]; B0[0][4 + j] = b00_1[j];
        B0[1][j] = b01_0[j]; B0[1][4 + j] = b01_1[j];
        B1[0][j] = b10_0[j]; B1[0][4 + j] = b10_1[j];
        B1[1][j] = b11_0[j]; B1[1][4 + j] = b11_1[j];
    }
}

template <typename T>
inline void nax_load_b16x16_swz32_t(const threadgroup T* base,
                                    uint k_off16,
                                    short2 sc,
                                    thread vec<T, 8>& B0,
                                    thread vec<T, 8>& B1) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const uint swz = ((r0 >> 1) & 1u) << 4;
    const uint ck  = (k_off16 + cx) ^ swz;
    const vec<T, 4> b00 = *(const threadgroup vec<T, 4>*)(base + r0 * 32u + ck);
    const vec<T, 4> b01 = *(const threadgroup vec<T, 4>*)(base + r1 * 32u + ck);
    const vec<T, 4> b10 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * 32u + ck);
    const vec<T, 4> b11 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * 32u + ck);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[j] = b00[j]; B0[4 + j] = b01[j];
        B1[j] = b10[j]; B1[4 + j] = b11[j];
    }
}

inline void nv_decode_block16_to_half_v2(uint2 raw, uint s_byte, threadgroup half* dst) {
    threadgroup uint4* dp = (threadgroup uint4*)dst;
    if ((s_byte & 0x7Fu) == 0x7Fu) {
        dp[0] = uint4(0x7E007E00u);
        dp[1] = uint4(0x7E007E00u);
        return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * 16384.0f;
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const uint v = w2[i];
        const ushort2 c0 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12))) * sf));
        const ushort2 c1 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8))) * sf));
        const ushort2 c2 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4))) * sf));
        const ushort2 c3 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)))       * sf));
        o[4 * i + 0] = uint(c0.x) | (uint(c1.x) << 16);
        o[4 * i + 1] = uint(c2.x) | (uint(c3.x) << 16);
        o[4 * i + 2] = uint(c0.y) | (uint(c1.y) << 16);
        o[4 * i + 3] = uint(c2.y) | (uint(c3.y) << 16);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

template <typename T>
inline void nax_mma_16x32x16(thread vec<float, 8>& Cn0,
                             thread vec<float, 8>& Cn1,
                             const thread vec<T, 8>& A,
                             const thread vec<T, 8>& Bn0,
                             const thread vec<T, 8>& Bn1) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto c = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; ++i) {
        a[i]      = A[i];
        b[i]      = Bn0[i];
        b[8 + i]  = Bn1[i];
        c[i]      = Cn0[i];
        c[8 + i]  = Cn1[i];
    }
    op.run(a, b, c);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; ++i) {
        Cn0[i] = c[i];
        Cn1[i] = c[8 + i];
    }
}

inline void nax_mma_bf16_16x32x16(thread vec<float, 8>& Cn0,
                                  thread vec<float, 8>& Cn1,
                                  const thread vec<bfloat, 8>& A,
                                  const thread vec<bfloat, 8>& Bn0,
                                  const thread vec<bfloat, 8>& Bn1) {
    nax_mma_16x32x16<bfloat>(Cn0, Cn1, A, Bn0, Bn1);
}

template <typename T, uint LD>
inline void nax_load_b16x32_t(const threadgroup T* base,
                              short2 sc,
                              thread vec<T, 8> (&B0)[2],
                              thread vec<T, 8> (&B1)[2]) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const vec<T, 4> b00_0 = *(const threadgroup vec<T, 4>*)(base + r0 * LD + cx);
    const vec<T, 4> b00_1 = *(const threadgroup vec<T, 4>*)(base + r1 * LD + cx);
    const vec<T, 4> b01_0 = *(const threadgroup vec<T, 4>*)(base + r0 * LD + 16u + cx);
    const vec<T, 4> b01_1 = *(const threadgroup vec<T, 4>*)(base + r1 * LD + 16u + cx);
    const vec<T, 4> b10_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * LD + cx);
    const vec<T, 4> b10_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * LD + cx);
    const vec<T, 4> b11_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * LD + 16u + cx);
    const vec<T, 4> b11_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * LD + 16u + cx);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[0][j]     = b00_0[j]; B0[0][4 + j] = b00_1[j];
        B0[1][j]     = b01_0[j]; B0[1][4 + j] = b01_1[j];
        B1[0][j]     = b10_0[j]; B1[0][4 + j] = b10_1[j];
        B1[1][j]     = b11_0[j]; B1[1][4 + j] = b11_1[j];
    }
}

template <uint LD>
inline void nax_load_b16x32(const threadgroup bfloat* base,
                            short2 sc,
                            thread vec<bfloat, 8> (&B0)[2],
                            thread vec<bfloat, 8> (&B1)[2]) {
    nax_load_b16x32_t<bfloat, LD>(base, sc, B0, B1);
}

template <uint BM, bool USE_HALF, uint LD, bool USE_LUT = false>
inline void nax_nv_moe_gu_dg_impl(device const ushort*   mlp_in,
                                  device const int*      pairs,
                                  device const int*      off,
                                  device const int*      tiles,
                                  device const uchar*    w13,
                                  device const uchar*    s13,
                                  device const float*    amax13,
                                  device const float*    expert_wts,
                                  device ushort*         mid_sorted,
                                  device const uint2*    tile_map,
                                  device const float*    row_scales,
                                  constant MoeNaxParams& p,
                                  threadgroup ushort*    Ws_raw,
                                  uint2 tg,
                                  uint  tid,
                                  uint  sg,
                                  uint  lane) {
    using T = conditional_t<USE_HALF, half, bfloat>;
    constexpr uint BN = 64u, BK = 64u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (I + 31u) >> 5;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * 32u;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                const uint pid   = uint(pairs[s0 + r_loc]);
                const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
                x_off[i][h] = tok * H + uint(sc.x);
            }
        }
    }

    threadgroup T* Ws          = (threadgroup T*)Ws_raw;
    const threadgroup T* ws_sg = Ws + sg_n * 32u * LD;
    device const T* x_ptr      = (device const T*)mlp_in;
    const uint n_steps         = H / BK;

    vec<float, 8> Dg[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> Du[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    auto run_mma = [&](const threadgroup T* wb, uint k_step_base) {
        _Pragma("clang loop unroll(full)")
        for (uint kk1 = 0u; kk1 < BK; kk1 += 32u) {
            vec<T, 8> Bg[2], Bu[2];
            nax_load_b16x32_t<T, LD>(wb + kk1, sc, Bg, Bu);
            const uint k_base = k_step_base + kk1;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    vec<T, 8> A0, A1;
                    const device T* xp0 = x_ptr + x_off[i][0] + k_base;
                    const device T* xp1 = x_ptr + x_off[i][1] + k_base;
                    const vec<T, 4> a00 = *(const device vec<T, 4>*)(xp0);
                    const vec<T, 4> a01 = *(const device vec<T, 4>*)(xp0 + 16u);
                    const vec<T, 4> a10 = *(const device vec<T, 4>*)(xp1);
                    const vec<T, 4> a11 = *(const device vec<T, 4>*)(xp1 + 16u);
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        A0[c]     = a00[c]; A0[4 + c] = a10[c];
                        A1[c]     = a01[c]; A1[4 + c] = a11[c];
                    }
                    nax_mma_16x32x16<T>(Dg[i], Du[i], A0, Bg[0], Bu[0]);
                    nax_mma_16x32x16<T>(Dg[i], Du[i], A1, Bg[1], Bu[1]);
                }
            }
        }
    };

    if constexpr (BM == 128u) {
        const uint br    = tid >> 2;
        const uint qk    = tid & 3u;
        const uint sub_n = ((br >> 5) << 4) | (br & 15u);
        const bool is_up = ((br >> 4) & 1u) != 0u;
        const uint wcol  = n0 + sub_n;
        const bool w_ok  = (wcol < I);
        const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
        device const uchar* wp_row = w13 + wrow * (H >> 1) + qk * 8u;
        device const uchar* sp_row = s13 + wrow * (H >> 4) + qk;
        const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
        const uint b_off = br * LD + qk * 16u;

        auto fetch_b = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                sc1  = uint(sp_row[kb * 4u]);
            }
        };
        auto decode_b = [&](uint2 raw2, uint sc1, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) {
                    if constexpr (USE_LUT) nv_decode_block16_to_half_lut(raw2, sc1, dp);
                    else                   nv_decode_block16_to_half_v2(raw2, sc1, dp);
                } else {
                    nv_decode_block16_to_bf16(raw2, sc1, dp);
                }
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        };

        uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const bool loads = (tid < 128u);
        const uint br    = tid >> 1;
        const uint hk    = tid & 1u;
        const uint sub_n = ((br >> 5) << 4) | (br & 15u);
        const bool is_up = ((br >> 4) & 1u) != 0u;
        const uint wcol  = n0 + sub_n;
        const bool w_ok  = loads && (wcol < I);
        const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
        device const uchar* wp_row = w13 + wrow * (H >> 1) + hk * 16u;
        device const uchar* sp_row = s13 + wrow * (H >> 4) + hk * 2u;
        const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
        const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
        const uint b_off = br * LD + hk * 32u;

        auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw4 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw4 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            }
        };
        auto decode_b = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) {
                    if constexpr (USE_LUT) {
                        nv_decode_block16_to_half_lut(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                        nv_decode_block16_to_half_lut(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                    } else {
                        nv_decode_block16_to_half_v2(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                        nv_decode_block16_to_half_v2(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                    }
                } else {
                    nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                    nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                }
            } else if (loads) {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
            }
        };

        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        if (loads) {
            fetch_b(0u, raw_cur, sc_cur);
            decode_b(raw_cur, sc_cur, Ws);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more && loads) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more && loads) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 16u;
    if (m_frags > 0u && n0_sg < I) {
        const bool  amax_pair = (p.flags & 1u) != 0u;
        const float mul       = USE_HALF ? 256.0f : 1.0f;
        const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * mul;
        const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * mul;
        const float inv_gc    = precise::divide(1.0f, p.gate_cap);
        const float inv_uc    = precise::divide(1.0f, p.up_cap);
        device T* m_out       = (device T*)mid_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        const uint  pid = uint(pairs[s0 + r_loc]);
                        const float wt  = expert_wts[pid];
                        const float rs  = USE_HALF ? row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)] : 1.0f;
                        const float gg  = gs_g * rs;
                        const float gu  = gs_u * rs;
                        vec<T, 4> out4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            if constexpr (USE_HALF) {
                                out4[c] = nax_fast_situ_half(Dg[i][j] * gg, Du[i][j] * gu, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                            } else {
                                out4[c] = nax_fast_situ_bf16(Dg[i][j] * gg, Du[i][j] * gu, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
                            }
                        }
                        *(device vec<T, 4>*)(m_out + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                    }
                }
            }
        }
    }
}

template <uint BM, bool USE_HALF, uint LD, bool USE_LUT = false>
inline void nax_nv_moe_dn_dg_impl(device const ushort*   mid_sorted,
                                  device const int*      pairs,
                                  device const int*      off,
                                  device const int*      tiles,
                                  device const uchar*    w2,
                                  device const uchar*    s2,
                                  device const float*    amax2,
                                  device ushort*         y_sorted,
                                  device const uint2*    tile_map,
                                  constant MoeNaxParams& p,
                                  threadgroup ushort*    Ws_raw,
                                  uint2 tg,
                                  uint  tid,
                                  uint  sg,
                                  uint  lane) {
    (void)pairs;
    using T = conditional_t<USE_HALF, half, bfloat>;
    constexpr uint BN = 64u, BK = 64u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (H + 63u) >> 6;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * BN;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                x_off[i][h] = (s0 + r_loc) * I + uint(sc.x);
            }
        }
    }

    threadgroup T* Ws          = (threadgroup T*)Ws_raw;
    const threadgroup T* ws_sg = Ws + sg_n * 32u * LD;
    device const T* m_ptr      = (device const T*)mid_sorted;
    const uint n_steps         = I / BK;

    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    auto run_mma = [&](const threadgroup T* wb, uint k_step_base) {
        _Pragma("clang loop unroll(full)")
        for (uint kk1 = 0u; kk1 < BK; kk1 += 32u) {
            vec<T, 8> B0[2], B1[2];
            nax_load_b16x32_t<T, LD>(wb + kk1, sc, B0, B1);
            const uint k_base = k_step_base + kk1;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    vec<T, 8> A0, A1;
                    const device T* xp0 = m_ptr + x_off[i][0] + k_base;
                    const device T* xp1 = m_ptr + x_off[i][1] + k_base;
                    const vec<T, 4> a00 = *(const device vec<T, 4>*)(xp0);
                    const vec<T, 4> a01 = *(const device vec<T, 4>*)(xp0 + 16u);
                    const vec<T, 4> a10 = *(const device vec<T, 4>*)(xp1);
                    const vec<T, 4> a11 = *(const device vec<T, 4>*)(xp1 + 16u);
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        A0[c]     = a00[c]; A0[4 + c] = a10[c];
                        A1[c]     = a01[c]; A1[4 + c] = a11[c];
                    }
                    nax_mma_16x32x16<T>(D0[i], D1[i], A0, B0[0], B1[0]);
                    nax_mma_16x32x16<T>(D0[i], D1[i], A1, B0[1], B1[1]);
                }
            }
        }
    };

    if constexpr (BM == 128u) {
        const uint br    = tid >> 2;
        const uint qk    = tid & 3u;
        const uint wcol  = n0 + br;
        const bool w_ok  = (wcol < H);
        const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
        device const uchar* wp_row = w2 + wrow * (I >> 1) + qk * 8u;
        device const uchar* sp_row = s2 + wrow * (I >> 4) + qk;
        const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
        const uint b_off = br * LD + qk * 16u;

        auto fetch_b = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                sc1  = uint(sp_row[kb * 4u]);
            }
        };
        auto decode_b = [&](uint2 raw2, uint sc1, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) {
                    if constexpr (USE_LUT) nv_decode_block16_to_half_lut(raw2, sc1, dp);
                    else                   nv_decode_block16_to_half_v2(raw2, sc1, dp);
                } else {
                    nv_decode_block16_to_bf16(raw2, sc1, dp);
                }
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        };

        uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const bool loads = (tid < 128u);
        const uint br    = tid >> 1;
        const uint hk    = tid & 1u;
        const uint wcol  = n0 + br;
        const bool w_ok  = loads && (wcol < H);
        const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
        device const uchar* wp_row = w2 + wrow * (I >> 1) + hk * 16u;
        device const uchar* sp_row = s2 + wrow * (I >> 4) + hk * 2u;
        const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
        const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
        const uint b_off = br * LD + hk * 32u;

        auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw4 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw4 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            }
        };
        auto decode_b = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) {
                    if constexpr (USE_LUT) {
                        nv_decode_block16_to_half_lut(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                        nv_decode_block16_to_half_lut(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                    } else {
                        nv_decode_block16_to_half_v2(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                        nv_decode_block16_to_half_v2(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                    }
                } else {
                    nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                    nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                }
            } else if (loads) {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
            }
        };

        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        if (loads) {
            fetch_b(0u, raw_cur, sc_cur);
            decode_b(raw_cur, sc_cur, Ws);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more && loads) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more && loads) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 32u;
    if (m_frags > 0u && n0_sg < H) {
        // `USE_HALF`: `mid_sorted` is scaled by `8.0` (`2^3`, never clips even at `30*30*wt=8`) and `Ws` by `2^-8`, so `32.0f * gs2` restores exact scale!
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom) * (USE_HALF ? 32.0f : 1.0f);
        device bfloat* y_bf = (device bfloat*)y_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        vec<bfloat, 4> o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = bfloat(D0[i][j] * gs2);
                            o1[c] = bfloat(D1[i][j] * gs2);
                        }
                        device bfloat* yp = y_bf + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                        *(device vec<bfloat, 4>*)(yp)       = o0;
                        *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_NV_MOE_BF16_DG(GU_NAME, DN_NAME, BM)                                          \
kernel void GU_NAME(device const ushort*   mlp_in     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    constant MoeNaxParams& p          [[buffer(10)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_impl<BM, false, 64u>(mlp_in, pairs, off, tiles, w13, s13, amax13,           \
                                          expert_wts, mid_sorted, tile_map, nullptr, p,          \
                                          Ws, tg, tid, sg, lane);                                \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_impl<BM, false, 64u>(mid_sorted, pairs, off, tiles, w2, s2, amax2,          \
                                          y_sorted, tile_map, p, Ws, tg, tid, sg, lane);         \
}

#define DEFINE_NAX_NV_MOE_F16_DG(GU_NAME, DN_NAME, BM)                                           \
kernel void GU_NAME(device const ushort*   x_half     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    device const float*    row_scales [[buffer(10)]],                            \
                    constant MoeNaxParams& p          [[buffer(11)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_impl<BM, true, 64u>(x_half, pairs, off, tiles, w13, s13, amax13,            \
                                         expert_wts, mid_sorted, tile_map, row_scales, p,        \
                                         Ws, tg, tid, sg, lane);                                 \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_impl<BM, true, 64u>(mid_sorted, pairs, off, tiles, w2, s2, amax2,           \
                                         y_sorted, tile_map, p, Ws, tg, tid, sg, lane);          \
}

DEFINE_NAX_NV_MOE_BF16_DG(nax_nv_moe_gu_dg_m64,   nax_nv_moe_dn_dg_m64,   64u)
DEFINE_NAX_NV_MOE_BF16_DG(nax_nv_moe_gu_m96,      nax_nv_moe_dn_m96,      96u)
DEFINE_NAX_NV_MOE_BF16_DG(nax_nv_moe_gu_m128,     nax_nv_moe_dn_m128,     128u)
DEFINE_NAX_NV_MOE_F16_DG(nax_nv_moe_gu_f16_m64,   nax_nv_moe_dn_f16_m64,  64u)
DEFINE_NAX_NV_MOE_F16_DG(nax_nv_moe_gu_f16_m96,   nax_nv_moe_dn_f16_m96,  96u)
DEFINE_NAX_NV_MOE_F16_DG(nax_nv_moe_gu_f16_m128,  nax_nv_moe_dn_f16_m128, 128u)

// ============================================================================
// 6a. v0.11.0 Target 2A: Zero-Bank-Conflict XOR-Swizzled `BM=128` NVFP4 Prefill
//     1) `BN=64, BK=64` DB XOR-swizzled (`swz64`): eliminates 8-way TG bank conflicts!
//     2) `BN=128, BK=32` DB XOR-swizzled (`swz32`): halves `n_cols` (`36 -> 18`), 2x fewer `A` reads!
// ============================================================================
template <uint BM, bool USE_HALF, bool USE_LUT>
inline void nax_nv_moe_gu_dg_swz64_core(device const ushort*   mlp_in,
                                        device const int*      pairs,
                                        device const uchar*    w13,
                                        device const uchar*    s13,
                                        device const float*    amax13,
                                        device const float*    expert_wts,
                                        device ushort*         mid_sorted,
                                        device const float*    row_scales,
                                        constant MoeNaxParams& p,
                                        threadgroup ushort*    Ws_raw,
                                        uint e, uint s0, uint rows, uint n0,
                                        uint tid, uint sg, uint lane) {
    using T = conditional_t<USE_HALF, half, bfloat>;
    constexpr uint BN = 64u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                const uint pid   = uint(pairs[s0 + r_loc]);
                const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
                x_off[i][h] = tok * H + uint(sc.x);
            }
        }
    }

    threadgroup T* Ws          = (threadgroup T*)Ws_raw;
    const threadgroup T* ws_sg = Ws + sg_n * 32u * LD;
    device const T* x_ptr      = (device const T*)mlp_in;
    const uint n_steps         = H / BK;

    vec<float, 8> Dg[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> Du[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    auto run_mma_half = [&](const threadgroup T* wb, uint k_step_base, uint kk1) {
        vec<T, 8> Bg[2], Bu[2];
        nax_load_b16x32_swz64_t<T>(wb, kk1, sc, Bg, Bu);
        const uint k_base = k_step_base + kk1;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                vec<T, 8> A0, A1;
                const device T* xp0 = x_ptr + x_off[i][0] + k_base;
                const device T* xp1 = x_ptr + x_off[i][1] + k_base;
                const vec<T, 4> a00 = *(const device vec<T, 4>*)(xp0);
                const vec<T, 4> a01 = *(const device vec<T, 4>*)(xp0 + 16u);
                const vec<T, 4> a10 = *(const device vec<T, 4>*)(xp1);
                const vec<T, 4> a11 = *(const device vec<T, 4>*)(xp1 + 16u);
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_16x32x16<T>(Dg[i], Du[i], A0, Bg[0], Bu[0]);
                nax_mma_16x32x16<T>(Dg[i], Du[i], A1, Bg[1], Bu[1]);
            }
        }
    };
    auto run_mma = [&](const threadgroup T* wb, uint k_step_base) {
        run_mma_half(wb, k_step_base, 0u);
        run_mma_half(wb, k_step_base, 32u);
    };

    if constexpr (BM == 128u) {
        const uint br    = tid >> 2;
        const uint qk    = tid & 3u;
        const uint sub_n = ((br >> 5) << 4) | (br & 15u);
        const bool is_up = ((br >> 4) & 1u) != 0u;
        const uint wcol  = n0 + sub_n;
        const bool w_ok  = (wcol < I);
        const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
        device const uchar* wp_row = w13 + wrow * (H >> 1) + qk * 8u;
        device const uchar* sp_row = s13 + wrow * (H >> 4) + qk;
        const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
        const uint swz   = (br & 7u) << 3;
        const uint bo0   = br * LD + ((qk * 16u + 0u) ^ swz);
        const uint bo1   = br * LD + ((qk * 16u + 8u) ^ swz);

        auto fetch_b = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                sc1  = uint(sp_row[kb * 4u]);
            }
        };
        auto decode_b = [&](uint2 raw2, uint sc1, threadgroup T* Ws_buf) {
            threadgroup T* dp0 = Ws_buf + bo0;
            threadgroup T* dp1 = Ws_buf + bo1;
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_lut_swz64(raw2, sc1, dp0, dp1);
                else if constexpr (USE_LUT) nv_decode_block16_to_bf16_lut_swz64(raw2, sc1, dp0, dp1);
                else                    nv_decode_block16_to_bf16_swz64(raw2, sc1, dp0, dp1);
            } else {
                *(threadgroup uint4*)dp0 = uint4(0u);
                *(threadgroup uint4*)dp1 = uint4(0u);
            }
        };

        uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const uint br    = tid >> 1;
        const uint hk    = tid & 1u;
        const uint sub_n = ((br >> 5) << 4) | (br & 15u);
        const bool is_up = ((br >> 4) & 1u) != 0u;
        const uint wcol  = n0 + sub_n;
        const bool w_ok  = (wcol < I);
        const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
        device const uchar* wp_row = w13 + wrow * (H >> 1) + hk * 16u;
        device const uchar* sp_row = s13 + wrow * (H >> 4) + hk * 2u;
        const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
        const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
        const uint swz   = (br & 7u) << 3;
        const uint bo0   = br * LD + ((hk * 32u +  0u) ^ swz);
        const uint bo1   = br * LD + ((hk * 32u +  8u) ^ swz);
        const uint bo2   = br * LD + ((hk * 32u + 16u) ^ swz);
        const uint bo3   = br * LD + ((hk * 32u + 24u) ^ swz);

        auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw4 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw4 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            }
        };
        auto decode_b_lo = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_lut_swz64(uint2(raw4.x, raw4.y), sc2 & 0xFFu, Ws_buf + bo0, Ws_buf + bo1);
                else                    nv_decode_block16_to_bf16_swz64(uint2(raw4.x, raw4.y), sc2 & 0xFFu, Ws_buf + bo0, Ws_buf + bo1);
            } else {
                *(threadgroup uint4*)(Ws_buf + bo0) = uint4(0u);
                *(threadgroup uint4*)(Ws_buf + bo1) = uint4(0u);
            }
        };
        auto decode_b_hi = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_lut_swz64(uint2(raw4.z, raw4.w), sc2 >> 8, Ws_buf + bo2, Ws_buf + bo3);
                else                    nv_decode_block16_to_bf16_swz64(uint2(raw4.z, raw4.w), sc2 >> 8, Ws_buf + bo2, Ws_buf + bo3);
            } else {
                *(threadgroup uint4*)(Ws_buf + bo2) = uint4(0u);
                *(threadgroup uint4*)(Ws_buf + bo3) = uint4(0u);
            }
        };

        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b_lo(raw_cur, sc_cur, Ws);
        decode_b_hi(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b_lo(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                decode_b_hi(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint n0_sg = n0 + sg_n * 16u;
    if (m_frags > 0u && n0_sg < I) {
        const bool  amax_pair = (p.flags & 1u) != 0u;
        const float mul       = USE_HALF ? 16.0f : 1.0f;
        const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * mul;
        const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * mul;
        const float inv_gc    = precise::divide(1.0f, p.gate_cap);
        const float inv_uc    = precise::divide(1.0f, p.up_cap);
        device T* m_out       = (device T*)mid_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        const uint  pid = uint(pairs[s0 + r_loc]);
                        const float wt  = expert_wts[pid];
                        const float rs  = USE_HALF ? row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)] : 1.0f;
                        const float gg  = gs_g * rs;
                        const float gu  = gs_u * rs;
                        vec<T, 4> out4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            if constexpr (USE_HALF) {
                                out4[c] = nax_fast_situ_half(Dg[i][j] * gg, Du[i][j] * gu, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                            } else {
                                out4[c] = nax_fast_situ_bf16(Dg[i][j] * gg, Du[i][j] * gu, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
                            }
                        }
                        *(device vec<T, 4>*)(m_out + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                    }
                }
            }
        }
    }
}

template <uint BM, bool USE_HALF, bool USE_LUT>
inline void nax_nv_moe_dn_dg_swz64_core(device const ushort*   mid_sorted,
                                        device const uchar*    w2,
                                        device const uchar*    s2,
                                        device const float*    amax2,
                                        device ushort*         y_sorted,
                                        constant MoeNaxParams& p,
                                        threadgroup ushort*    Ws_raw,
                                        uint e, uint s0, uint rows, uint n0,
                                        uint tid, uint sg, uint lane) {
    using T = conditional_t<USE_HALF, half, bfloat>;
    constexpr uint BN = 64u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                x_off[i][h] = (s0 + r_loc) * I + uint(sc.x);
            }
        }
    }

    threadgroup T* Ws          = (threadgroup T*)Ws_raw;
    const threadgroup T* ws_sg = Ws + sg_n * 32u * LD;
    device const T* m_ptr      = (device const T*)mid_sorted;
    const uint n_steps         = I / BK;

    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    auto run_mma_half = [&](const threadgroup T* wb, uint k_step_base, uint kk1) {
        vec<T, 8> B0[2], B1[2];
        nax_load_b16x32_swz64_t<T>(wb, kk1, sc, B0, B1);
        const uint k_base = k_step_base + kk1;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                vec<T, 8> A0, A1;
                const device T* xp0 = m_ptr + x_off[i][0] + k_base;
                const device T* xp1 = m_ptr + x_off[i][1] + k_base;
                const vec<T, 4> a00 = *(const device vec<T, 4>*)(xp0);
                const vec<T, 4> a01 = *(const device vec<T, 4>*)(xp0 + 16u);
                const vec<T, 4> a10 = *(const device vec<T, 4>*)(xp1);
                const vec<T, 4> a11 = *(const device vec<T, 4>*)(xp1 + 16u);
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_16x32x16<T>(D0[i], D1[i], A0, B0[0], B1[0]);
                nax_mma_16x32x16<T>(D0[i], D1[i], A1, B0[1], B1[1]);
            }
        }
    };
    auto run_mma = [&](const threadgroup T* wb, uint k_step_base) {
        run_mma_half(wb, k_step_base, 0u);
        run_mma_half(wb, k_step_base, 32u);
    };

    if constexpr (BM == 128u) {
        const uint br    = tid >> 2;
        const uint qk    = tid & 3u;
        const uint wcol  = n0 + br;
        const bool w_ok  = (wcol < H);
        const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
        device const uchar* wp_row = w2 + wrow * (I >> 1) + qk * 8u;
        device const uchar* sp_row = s2 + wrow * (I >> 4) + qk;
        const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
        const uint swz   = (br & 7u) << 3;
        const uint bo0   = br * LD + ((qk * 16u + 0u) ^ swz);
        const uint bo1   = br * LD + ((qk * 16u + 8u) ^ swz);

        auto fetch_b = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                sc1  = uint(sp_row[kb * 4u]);
            }
        };
        auto decode_b = [&](uint2 raw2, uint sc1, threadgroup T* Ws_buf) {
            threadgroup T* dp0 = Ws_buf + bo0;
            threadgroup T* dp1 = Ws_buf + bo1;
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_lut_swz64(raw2, sc1, dp0, dp1);
                else if constexpr (USE_LUT) nv_decode_block16_to_bf16_lut_swz64(raw2, sc1, dp0, dp1);
                else                    nv_decode_block16_to_bf16_swz64(raw2, sc1, dp0, dp1);
            } else {
                *(threadgroup uint4*)dp0 = uint4(0u);
                *(threadgroup uint4*)dp1 = uint4(0u);
            }
        };

        uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const uint br    = tid >> 1;
        const uint hk    = tid & 1u;
        const uint wcol  = n0 + br;
        const bool w_ok  = (wcol < H);
        const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
        device const uchar* wp_row = w2 + wrow * (I >> 1) + hk * 16u;
        device const uchar* sp_row = s2 + wrow * (I >> 4) + hk * 2u;
        const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
        const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
        const uint swz   = (br & 7u) << 3;
        const uint bo0   = br * LD + ((hk * 32u +  0u) ^ swz);
        const uint bo1   = br * LD + ((hk * 32u +  8u) ^ swz);
        const uint bo2   = br * LD + ((hk * 32u + 16u) ^ swz);
        const uint bo3   = br * LD + ((hk * 32u + 24u) ^ swz);

        auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw4 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw4 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            }
        };
        auto decode_b_lo = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_lut_swz64(uint2(raw4.x, raw4.y), sc2 & 0xFFu, Ws_buf + bo0, Ws_buf + bo1);
                else                    nv_decode_block16_to_bf16_swz64(uint2(raw4.x, raw4.y), sc2 & 0xFFu, Ws_buf + bo0, Ws_buf + bo1);
            } else {
                *(threadgroup uint4*)(Ws_buf + bo0) = uint4(0u);
                *(threadgroup uint4*)(Ws_buf + bo1) = uint4(0u);
            }
        };
        auto decode_b_hi = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_lut_swz64(uint2(raw4.z, raw4.w), sc2 >> 8, Ws_buf + bo2, Ws_buf + bo3);
                else                    nv_decode_block16_to_bf16_swz64(uint2(raw4.z, raw4.w), sc2 >> 8, Ws_buf + bo2, Ws_buf + bo3);
            } else {
                *(threadgroup uint4*)(Ws_buf + bo2) = uint4(0u);
                *(threadgroup uint4*)(Ws_buf + bo3) = uint4(0u);
            }
        };

        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b_lo(raw_cur, sc_cur, Ws);
        decode_b_hi(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b_lo(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                decode_b_hi(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint n0_sg = n0 + sg_n * 32u;
    if (m_frags > 0u && n0_sg < H) {
        const float gs2     = nv_global_scale(amax2[e], p.outer_denom) * (USE_HALF ? 2.0f : 1.0f);
        device bfloat* y_bf = (device bfloat*)y_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        vec<bfloat, 4> o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = bfloat(D0[i][j] * gs2);
                            o1[c] = bfloat(D1[i][j] * gs2);
                        }
                        device bfloat* yp = y_bf + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                        *(device vec<bfloat, 4>*)(yp) = o0;
                        if (n0_sg + 16u < H) *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_NV_MOE_SWZ64(GU_NAME, DN_NAME, USE_HALF, USE_LUT)                             \
kernel void GU_NAME(device const ushort*   mlp_in     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    device const float*    row_scales [[buffer(10)]],                            \
                    constant MoeNaxParams& p          [[buffer(11)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint n_cols    = (p.inter_size + 31u) >> 5;                                            \
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                    \
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint n0        = col_idx * 32u;                                                        \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= p.inter_size || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 128u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_swz64_core<128u, USE_HALF, USE_LUT>(mlp_in, pairs, w13, s13, amax13,        \
                                                         expert_wts, mid_sorted, row_scales, p,  \
                                                         Ws, e, s0, rows, n0, tid, sg, lane);    \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    (void)pairs;                                                                                 \
    const uint n_cols    = (p.hidden_size + 63u) >> 6;                                           \
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                    \
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint n0        = col_idx * 64u;                                                        \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= p.hidden_size || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 128u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_swz64_core<128u, USE_HALF, USE_LUT>(mid_sorted, w2, s2, amax2, y_sorted,    \
                                                         p, Ws, e, s0, rows, n0, tid, sg, lane); \
}

DEFINE_NAX_NV_MOE_SWZ64(nax_nv_moe_gu_m128_swz, nax_nv_moe_dn_m128_swz, false, false)

// High-throughput `BM ∈ {96, 128}, BN=128, GX=32` MXFP8 MoE (`6 SGs` / `8 SGs`, per-SG early return on Zipf!)
template <uint BM>
inline void nax_mx_moe_gu_f16_sg_impl(device half*             x_sorted,
                                      device const int*        pairs,
                                      device const int*        off,
                                      device const int*        tiles,
                                      device uchar*            w13,
                                      device uchar*            s13,
                                      device const float*      expert_wts,
                                      device half*             mid_sorted,
                                      device const uint2*      tile_map,
                                      device const float*      row_scales,
                                      constant MxMoeNaxParams& p,
                                      threadgroup float*       s_rs,
                                      threadgroup float*       s_wt,
                                      uint2 tg, uint tid, uint sg) {
    constexpr uint SM = 32u, SN = 32u;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (I + 63u) >> 6;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * 64u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const bool scale_per_tok = (p.flags & 2u) != 0u;
    if (tid < rows) {
        const uint gs_idx  = s0 + tid;
        const uint pair_id = uint(pairs[gs_idx]);
        s_rs[tid] = row_scales[scale_per_tok ? (pair_id / p.topk) : gs_idx];
        s_wt[tid] = expert_wts[pair_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * SN;
    if (sr >= rows || n0 + sc >= I) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const uint cols_n = min(SN, I - (n0 + sc));
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    const bool stat_n = (cols_n == SN);
    array<int, 2> stA   = {1, int(H)};
    array<int, 2> stMid = {1, int(I)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(x_sorted, dextents<int, 2>(int(H), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    ten_b_t tBg, tBu;
    const ulong wrow_g = ulong(e) * 2ul * I + (n0 + sc);
    const ulong wrow_u = wrow_g + I;
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBg, w13 + wrow_g * H, int(H), int(cols_n), 1, int(H), s13 + wrow_g * (H >> 5));
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBu, w13 + wrow_u * H, int(H), int(cols_n), 1, int(H), s13 + wrow_u * (H >> 5));

    auto ct_g = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct_u = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }
    }

    if (stat_m && stat_n) {
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sBg = tBg.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sBu = tBu.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sBg, ct_g);
        op.run(sA, sBu, ct_u);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tBg, ct_g);
        op.run(sA, tBu, ct_u);
    } else {
        ten_a_all tA_tail(x_sorted + ulong(s0 + sr) * H, dextents<int, 2>(int(H), int(rows - sr)), stA);
        op.run(tA_tail, tBg, ct_g);
        op.run(tA_tail, tBu, ct_u);
    }

    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, half>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) {
            const auto coords = ct_g.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = sr + uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                const float rs = s_rs[r_loc];
                const float wt = s_wt[r_loc];
                cb[i] = nax_fast_situ_half(ct_g[i] * rs, ct_u[i] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            } else {
                cb[i] = half(0.0h);
            }
        }
    }

    if (sr + SM <= rows && stat_n) {
        ten_a_all tM_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stMid);
        auto sC = tM_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC);
    } else {
        ten_a_all tMid(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stMid);
        auto sC = tMid.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
}

template <uint BM>
inline void nax_mx_moe_dn_f16_sg_impl(device half*             mid_sorted,
                                      device const int*        pairs,
                                      device const int*        off,
                                      device const int*        tiles,
                                      device uchar*            w2,
                                      device uchar*            s2,
                                      device ushort*           y_sorted,
                                      device const uint2*      tile_map,
                                      constant MxMoeNaxParams& p,
                                      uint2 tg, uint sg) {
    (void)pairs;
    constexpr uint BN = 128u, SM = 32u, SN = 32u;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (H + BN - 1u) / BN;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * 64u;
    if (sr >= rows || n0 + sc >= H) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    array<int, 2> stA = {1, int(I)};
    array<int, 2> stY = {1, int(H)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto ct0 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct1 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) { ct0[i] = 0.0f; ct1[i] = 0.0f; }
    }

    const uint cols0 = min(SN, H - (n0 + sc));
    const bool has1  = (n0 + sc + 32u < H);
    const uint cols1 = has1 ? min(SN, H - (n0 + sc + 32u)) : 0u;

    ten_b_t tB0;
    const ulong wrow0 = ulong(e) * H + (n0 + sc);
    nax_init_dev_block32<metal_fp8_e4m3_format>(tB0, w2 + wrow0 * I, int(I), int(cols0), 1, int(I), s2 + wrow0 * (I >> 5));

    if (stat_m && cols0 == SN && has1 && cols1 == SN) {
        ten_b_t tB1;
        const ulong wrow1 = wrow0 + 32ul;
        nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(SN), 1, int(I), s2 + wrow1 * (I >> 5));
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sB0 = tB0.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sB1 = tB1.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sB0, ct0);
        op.run(sA, sB1, ct1);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(sA, tB1, ct1);
        }
    } else {
        ten_a_all tA_tail(mid_sorted + ulong(s0 + sr) * I, dextents<int, 2>(int(I), int(rows - sr)), stA);
        op.run(tA_tail, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(tA_tail, tB1, ct1);
        }
    }

    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) if (ct0.is_valid_element(i)) cb[i] = bfloat(ct0[i] * 0.015625f);
    if (sr + SM <= rows && cols0 == SN) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
        auto sC0 = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC0);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
        auto sC0 = tY_tile.slice(int(n0 + sc), int(sr));
        cb.store(sC0);
    }
    if (has1) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct1.get_capacity(); ++i) if (ct1.is_valid_element(i)) cb[i] = bfloat(ct1[i] * 0.015625f);
        if (sr + SM <= rows && cols1 == SN) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
            auto sC1 = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc + 32u), int(s0 + sr));
            cb.store(sC1);
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
            auto sC1 = tY_tile.slice(int(n0 + sc + 32u), int(sr));
            cb.store(sC1);
        }
    }
}

#define DEFINE_NAX_MX_MOE_F16_SG(GU_NAME, DN_NAME, BM)                                           \
kernel void GU_NAME(device half*             x_sorted   [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device uchar*            w13        [[buffer(4)]],                           \
                    device uchar*            s13        [[buffer(5)]],                           \
                    device const float*      expert_wts [[buffer(6)]],                           \
                    device half*             mid_sorted [[buffer(7)]],                           \
                    device const uint2*      tile_map   [[buffer(8)]],                           \
                    device const float*      row_scales [[buffer(9)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(10)]],                          \
                    uint2 tg  [[threadgroup_position_in_grid]],                                  \
                    uint  tid [[thread_index_in_threadgroup]],                                   \
                    uint  sg  [[simdgroup_index_in_threadgroup]]) {                              \
    threadgroup float s_rs[BM];                                                                  \
    threadgroup float s_wt[BM];                                                                  \
    nax_mx_moe_gu_f16_sg_impl<BM>(x_sorted, pairs, off, tiles, w13, s13, expert_wts,             \
                                  mid_sorted, tile_map, row_scales, p, s_rs, s_wt, tg, tid, sg); \
}                                                                                                \
kernel void DN_NAME(device half*             mid_sorted [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device uchar*            w2         [[buffer(4)]],                           \
                    device uchar*            s2         [[buffer(5)]],                           \
                    device ushort*           y_sorted   [[buffer(6)]],                           \
                    device const uint2*      tile_map   [[buffer(7)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(8)]],                           \
                    uint2 tg  [[threadgroup_position_in_grid]],                                  \
                    uint  sg  [[simdgroup_index_in_threadgroup]]) {                              \
    nax_mx_moe_dn_f16_sg_impl<BM>(mid_sorted, pairs, off, tiles, w2, s2, y_sorted,               \
                                  tile_map, p, tg, sg);                                          \
}

DEFINE_NAX_MX_MOE_F16_SG(nax_mx_moe_gu_f16_m96,  nax_mx_moe_dn_f16_m96,  96u)
DEFINE_NAX_MX_MOE_F16_SG(nax_mx_moe_gu_f16_m128, nax_mx_moe_dn_f16_m128, 128u)

// ============================================================================
// 6a3. v0.11.0 Target 2C Breakthrough: Direct-Gather `BM=128, BN=64, BK=64` MXFP8 MoE
//      - Eliminates `tensor_blockwise` (~40 TF/s hardware bottleneck) AND `gather_x_sorted`
//        (75.5 MB copy + 48 dispatches -> 192d total!) using exact 16 KiB DB XOR-swz64
//        half MMA (same 53+ TF/s geometry as `nax_nv_moe_{gu,dn}_f16_m128_lut`!).
// ============================================================================
constant ushort kMxE4m3HalfBits[256] = {
    0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u, 0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, 0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, 0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, 0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, 0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, 0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u,
    0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u, 0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u,
    0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u, 0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x7E00u,
    0x8000u, 0x9800u, 0x9C00u, 0x9E00u, 0xA000u, 0xA100u, 0xA200u, 0xA300u, 0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u,
    0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u, 0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u,
    0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u, 0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u,
    0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u, 0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u,
    0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0xC380u, 0xC400u, 0xC480u, 0xC500u, 0xC580u, 0xC600u, 0xC680u, 0xC700u, 0xC780u,
    0xC800u, 0xC880u, 0xC900u, 0xC980u, 0xCA00u, 0xCA80u, 0xCB00u, 0xCB80u, 0xCC00u, 0xCC80u, 0xCD00u, 0xCD80u, 0xCE00u, 0xCE80u, 0xCF00u, 0xCF80u,
    0xD000u, 0xD080u, 0xD100u, 0xD180u, 0xD200u, 0xD280u, 0xD300u, 0xD380u, 0xD400u, 0xD480u, 0xD500u, 0xD580u, 0xD600u, 0xD680u, 0xD700u, 0xD780u,
    0xD800u, 0xD880u, 0xD900u, 0xD980u, 0xDA00u, 0xDA80u, 0xDB00u, 0xDB80u, 0xDC00u, 0xDC80u, 0xDD00u, 0xDD80u, 0xDE00u, 0xDE80u, 0xDF00u, 0x7E00u,
};

inline void mx_decode_block16_to_half_lut_swz64(uint4 raw4, uint sc_u8,
                                                threadgroup half* dst0, threadgroup half* dst1) {
    if (sc_u8 >= 113u && sc_u8 <= 134u) {
        const half2 hsc = half2(as_type<half>(ushort((sc_u8 - 112u) << 10)));
        uint o0[4], o1[4];
        const uint w0 = raw4.x, w1 = raw4.y, w2 = raw4.z, w3 = raw4.w;
        o0[0] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[w0 & 0xFFu]),         as_type<half>(kMxE4m3HalfBits[(w0 >> 8) & 0xFFu])) * hsc);
        o0[1] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[(w0 >> 16) & 0xFFu]), as_type<half>(kMxE4m3HalfBits[w0 >> 24]))          * hsc);
        o0[2] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[w1 & 0xFFu]),         as_type<half>(kMxE4m3HalfBits[(w1 >> 8) & 0xFFu])) * hsc);
        o0[3] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[(w1 >> 16) & 0xFFu]), as_type<half>(kMxE4m3HalfBits[w1 >> 24]))          * hsc);
        o1[0] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[w2 & 0xFFu]),         as_type<half>(kMxE4m3HalfBits[(w2 >> 8) & 0xFFu])) * hsc);
        o1[1] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[(w2 >> 16) & 0xFFu]), as_type<half>(kMxE4m3HalfBits[w2 >> 24]))          * hsc);
        o1[2] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[w3 & 0xFFu]),         as_type<half>(kMxE4m3HalfBits[(w3 >> 8) & 0xFFu])) * hsc);
        o1[3] = as_type<uint>(half2(as_type<half>(kMxE4m3HalfBits[(w3 >> 16) & 0xFFu]), as_type<half>(kMxE4m3HalfBits[w3 >> 24]))          * hsc);
        *(threadgroup uint4*)dst0 = uint4(o0[0], o0[1], o0[2], o0[3]);
        *(threadgroup uint4*)dst1 = uint4(o1[0], o1[1], o1[2], o1[3]);
    } else {
        const float fsc = (sc_u8 == 255u) ? as_type<float>(0x7FC00000u) : as_type<float>(sc_u8 << 23);
        uint o[8];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) {
            const uint w = raw4[i];
            const float v0 = float(as_type<half>(kMxE4m3HalfBits[w & 0xFFu]))         * fsc;
            const float v1 = float(as_type<half>(kMxE4m3HalfBits[(w >> 8) & 0xFFu]))  * fsc;
            const float v2 = float(as_type<half>(kMxE4m3HalfBits[(w >> 16) & 0xFFu])) * fsc;
            const float v3 = float(as_type<half>(kMxE4m3HalfBits[w >> 24]))           * fsc;
            o[2 * i + 0] = as_type<uint>(half2(half(clamp(v0, -65504.0f, 65504.0f)), half(clamp(v1, -65504.0f, 65504.0f))));
            o[2 * i + 1] = as_type<uint>(half2(half(clamp(v2, -65504.0f, 65504.0f)), half(clamp(v3, -65504.0f, 65504.0f))));
        }
        *(threadgroup uint4*)dst0 = uint4(o[0], o[1], o[2], o[3]);
        *(threadgroup uint4*)dst1 = uint4(o[4], o[5], o[6], o[7]);
    }
}

inline void mx_decode_block16_to_half_alu_swz64(uint4 raw4, uint sc_u8,
                                                threadgroup half* dst0, threadgroup half* dst1) {
    const uint nm = fp8_word_nan_mask(raw4.x) | fp8_word_nan_mask(raw4.y)
                  | fp8_word_nan_mask(raw4.z) | fp8_word_nan_mask(raw4.w);
    if (__builtin_expect((nm & 0x80808080u) == 0u && sc_u8 >= 105u && sc_u8 <= 134u, 1)) {
        const half2 hsc = half2(as_type<half>(ushort((sc_u8 - 104u) << 10)));
        uint o[8];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) {
            const uint w   = raw4[i];
            const uint u02 = ((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7);
            const uint u13 = ((w & 0x80008000u)     ) | ((w & 0x7F007F00u) >> 1);
            const uint p02 = as_type<uint>(as_type<half2>(u02) * hsc);
            const uint p13 = as_type<uint>(as_type<half2>(u13) * hsc);
            o[2 * i + 0] = (p02 & 0xFFFFu) | (p13 << 16);
            o[2 * i + 1] = (p02 >> 16)     | (p13 & 0xFFFF0000u);
        }
        *(threadgroup uint4*)dst0 = uint4(o[0], o[1], o[2], o[3]);
        *(threadgroup uint4*)dst1 = uint4(o[4], o[5], o[6], o[7]);
        return;
    }
    mx_decode_block16_to_half_lut_swz64(raw4, sc_u8, dst0, dst1);
}

template <bool USE_ALU>
inline void nax_mx_moe_gu_dg_m128_impl(device const half*       x_half,
                                       device const int*        pairs,
                                       device const int*        off,
                                       device const int*        tiles,
                                       device const uchar*      w13,
                                       device const uchar*      s13,
                                       device const float*      expert_wts,
                                       device half*             mid_sorted,
                                       device const uint2*      tile_map,
                                       device const float*      row_scales,
                                       constant MxMoeNaxParams& p,
                                       threadgroup half*        Ws,
                                       uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint BM = 128u, BK = 64u, LD = 64u, B_STRIDE = 64u * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols    = (I + 31u) >> 5;
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0        = col_idx * 32u;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                const uint pid   = uint(pairs[s0 + r_loc]);
                const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
                x_off[i][h] = tok * H + uint(sc.x);
            }
        }
    }

    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    const uint n_steps = H / BK;

    vec<float, 8> Dg[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> Du[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    const uint br    = tid >> 2;
    const uint qk    = tid & 3u;
    const uint sub_n = ((br >> 5) << 4) | (br & 15u);
    const bool is_up = ((br >> 4) & 1u) != 0u;
    const uint wcol  = n0 + sub_n;
    const bool w_ok  = (wcol < I);
    const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
    device const uchar* wp_row = w13 + wrow * H + qk * 16u;
    device const uchar* sp_row = s13 + wrow * (H >> 5) + (qk >> 1);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const uint swz   = (br & 7u) << 3;
    const uint bo0   = br * LD + ((qk * 16u + 0u) ^ swz);
    const uint bo1   = br * LD + ((qk * 16u + 8u) ^ swz);

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc1) {
        if (w_ok) {
            device const uchar* wp = wp_row + kb * 64u;
            if (w_a16) {
                raw4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw4 = uint4(a.x, a.y, b.x, b.y);
            }
            sc1 = uint(sp_row[kb * 2u]);
        }
    };
    auto decode_b = [&](uint4 raw4, uint sc1, threadgroup half* Ws_buf) {
        threadgroup half* dp0 = Ws_buf + bo0;
        threadgroup half* dp1 = Ws_buf + bo1;
        if (w_ok) {
            if constexpr (USE_ALU) mx_decode_block16_to_half_alu_swz64(raw4, sc1, dp0, dp1);
            else                   mx_decode_block16_to_half_lut_swz64(raw4, sc1, dp0, dp1);
        } else {
            *(threadgroup uint4*)dp0 = uint4(0u);
            *(threadgroup uint4*)dp1 = uint4(0u);
        }
    };
    auto run_mma_half = [&](const threadgroup half* wb, uint k_step_base, uint kk1) {
        vec<half, 8> Bg[2], Bu[2];
        nax_load_b16x32_swz64_t<half>(wb, kk1, sc, Bg, Bu);
        const uint k_base = k_step_base + kk1;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                vec<half, 8> A0, A1;
                device const half* xp0 = x_half + x_off[i][0] + k_base;
                device const half* xp1 = x_half + x_off[i][1] + k_base;
                const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_16x32x16<half>(Dg[i], Du[i], A0, Bg[0], Bu[0]);
                nax_mma_16x32x16<half>(Dg[i], Du[i], A1, Bg[1], Bu[1]);
            }
        }
    };

    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
    uint  sc_cur  = 0u,        sc_nxt  = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    decode_b(raw_cur, sc_cur, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (m_frags > 0u) {
            run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 0u);
            run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 32u);
        }
        if (more) {
            decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 16u;
    if (m_frags > 0u && n0_sg < I) {
        const float inv_gc = precise::divide(1.0f, p.gate_cap);
        const float inv_uc = precise::divide(1.0f, p.up_cap);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        const uint  pid = uint(pairs[s0 + r_loc]);
                        const float wt  = expert_wts[pid];
                        const float rs  = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                        vec<half, 4> out4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            out4[c] = nax_fast_situ_half(Dg[i][j] * rs, Du[i][j] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                        }
                        *(device vec<half, 4>*)(mid_sorted + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                    }
                }
            }
        }
    }
}

template <bool USE_ALU>
inline void nax_mx_moe_dn_dg_m128_impl(device const half*       mid_sorted,
                                       device const int*        pairs,
                                       device const int*        off,
                                       device const int*        tiles,
                                       device const uchar*      w2,
                                       device const uchar*      s2,
                                       device ushort*           y_sorted,
                                       device const uint2*      tile_map,
                                       constant MxMoeNaxParams& p,
                                       threadgroup half*        Ws,
                                       uint2 tg, uint tid, uint sg, uint lane) {
    (void)pairs;
    constexpr uint BM = 128u, BN = 64u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols    = (H + 63u) >> 6;
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0        = col_idx * BN;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                x_off[i][h] = (s0 + r_loc) * I + uint(sc.x);
            }
        }
    }

    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    const uint n_steps = I / BK;

    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    const uint br    = tid >> 2;
    const uint qk    = tid & 3u;
    const uint wcol  = n0 + br;
    const bool w_ok  = (wcol < H);
    const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
    device const uchar* wp_row = w2 + wrow * I + qk * 16u;
    device const uchar* sp_row = s2 + wrow * (I >> 5) + (qk >> 1);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const uint swz   = (br & 7u) << 3;
    const uint bo0   = br * LD + ((qk * 16u + 0u) ^ swz);
    const uint bo1   = br * LD + ((qk * 16u + 8u) ^ swz);

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc1) {
        if (w_ok) {
            device const uchar* wp = wp_row + kb * 64u;
            if (w_a16) {
                raw4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw4 = uint4(a.x, a.y, b.x, b.y);
            }
            sc1 = uint(sp_row[kb * 2u]);
        }
    };
    auto decode_b = [&](uint4 raw4, uint sc1, threadgroup half* Ws_buf) {
        threadgroup half* dp0 = Ws_buf + bo0;
        threadgroup half* dp1 = Ws_buf + bo1;
        if (w_ok) {
            if constexpr (USE_ALU) mx_decode_block16_to_half_alu_swz64(raw4, sc1, dp0, dp1);
            else                   mx_decode_block16_to_half_lut_swz64(raw4, sc1, dp0, dp1);
        } else {
            *(threadgroup uint4*)dp0 = uint4(0u);
            *(threadgroup uint4*)dp1 = uint4(0u);
        }
    };
    auto run_mma_half = [&](const threadgroup half* wb, uint k_step_base, uint kk1) {
        vec<half, 8> B0[2], B1[2];
        nax_load_b16x32_swz64_t<half>(wb, kk1, sc, B0, B1);
        const uint k_base = k_step_base + kk1;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                vec<half, 8> A0, A1;
                device const half* xp0 = mid_sorted + x_off[i][0] + k_base;
                device const half* xp1 = mid_sorted + x_off[i][1] + k_base;
                const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
            }
        }
    };

    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
    uint  sc_cur  = 0u,        sc_nxt  = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    decode_b(raw_cur, sc_cur, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (m_frags > 0u) {
            run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 0u);
            run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 32u);
        }
        if (more) {
            decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 32u;
    if (m_frags > 0u && n0_sg < H) {
        device bfloat* y_bf = (device bfloat*)y_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        vec<bfloat, 4> o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = bfloat(D0[i][j] * 0.125f);
                            o1[c] = bfloat(D1[i][j] * 0.125f);
                        }
                        device bfloat* yp = y_bf + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                        *(device vec<bfloat, 4>*)(yp) = o0;
                        if (n0_sg + 16u < H) *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_MX_MOE_DG_M128(GU_NAME, DN_NAME, USE_ALU)                                     \
kernel void GU_NAME(device const half*       x_half     [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device const uchar*      w13        [[buffer(4)]],                           \
                    device const uchar*      s13        [[buffer(5)]],                           \
                    device const float*      expert_wts [[buffer(6)]],                           \
                    device half*             mid_sorted [[buffer(7)]],                           \
                    device const uint2*      tile_map   [[buffer(8)]],                           \
                    device const float*      row_scales [[buffer(9)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(10)]],                          \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup half Ws[2u * 64u * 64u];                                             \
    nax_mx_moe_gu_dg_m128_impl<USE_ALU>(x_half, pairs, off, tiles, w13, s13,                     \
                                        expert_wts, mid_sorted, tile_map, row_scales,            \
                                        p, Ws, tg, tid, sg, lane);                               \
}                                                                                                \
kernel void DN_NAME(device const half*       mid_sorted [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device const uchar*      w2         [[buffer(4)]],                           \
                    device const uchar*      s2         [[buffer(5)]],                           \
                    device ushort*           y_sorted   [[buffer(6)]],                           \
                    device const uint2*      tile_map   [[buffer(7)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(8)]],                           \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup half Ws[2u * 64u * 64u];                                             \
    nax_mx_moe_dn_dg_m128_impl<USE_ALU>(mid_sorted, pairs, off, tiles, w2, s2,                   \
                                        y_sorted, tile_map, p, Ws, tg, tid, sg, lane);           \
}

DEFINE_NAX_MX_MOE_DG_M128(nax_mx_moe_gu_dg_m128,     nax_mx_moe_dn_dg_m128,     false)
DEFINE_NAX_MX_MOE_DG_M128(nax_mx_moe_gu_dg_m128_alu, nax_mx_moe_dn_dg_m128_alu, true)

// ============================================================================
// 6b. v0.9.0 Goldmine 3: Single-Dispatch `BM=64` Hybrid MXFP8 MoE (`m64_hyb_r{4,6,8}`)
//     - Sparse tiles (`rows <= REG_CUT`): ZERO barriers, ZERO TG SRAM, Q-specialized
//       1-step-prefetched coalesced 256B/128B `uint4` exact-FP32 FMA + anti-FTZ UE8M0!
//     - Hot tiles (`rows > REG_CUT`): ZERO-TG hardware `half x fp8_e4m3 + ue8m0_block32` NAX!
// ============================================================================
static inline uint4 mx_nax_load_u4(device const uchar* p, bool a16) {
    if (a16) return *(device const uint4*)p;
    const uint2 a = uint2(*(device const packed_uint2*)p);
    const uint2 b = uint2(*(device const packed_uint2*)(p + 8u));
    return uint4(a.x, a.y, b.x, b.y);
}

template <uint Q>
static inline void mx_f32_dot32_pair_hq(device const half* x_base, ulong x_stride, uint k0, uint rows,
                                        uint4 wg0, uint4 wg1, uint sg_b, bool nan_g,
                                        uint4 wu0, uint4 wu1, uint su_b, bool nan_u,
                                        thread float (&ag)[Q], thread float (&au)[Q]) {
    float2 pg[Q], pu[Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < Q; ++r) { pg[r] = float2(0.0f); pu[r] = float2(0.0f); }
    const uint gw[8] = {wg0.x, wg0.y, wg0.z, wg0.w, wg1.x, wg1.y, wg1.z, wg1.w};
    const uint uw[8] = {wu0.x, wu0.y, wu0.z, wu0.w, wu1.x, wu1.y, wu1.z, wu1.w};
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint g0 = gw[2u * i], g1 = gw[2u * i + 1u];
        const float2 ga0 = mx_e4m3_x2(g0 & 0x00FF00FFu), gb0 = mx_e4m3_x2((g0 >> 8) & 0x00FF00FFu);
        const float2 ga1 = mx_e4m3_x2(g1 & 0x00FF00FFu), gb1 = mx_e4m3_x2((g1 >> 8) & 0x00FF00FFu);
        const float2 g_0 = float2(ga0.x, gb0.x), g_1 = float2(ga0.y, gb0.y);
        const float2 g_2 = float2(ga1.x, gb1.x), g_3 = float2(ga1.y, gb1.y);
        const uint u0 = uw[2u * i], u1 = uw[2u * i + 1u];
        const float2 ua0 = mx_e4m3_x2(u0 & 0x00FF00FFu), ub0 = mx_e4m3_x2((u0 >> 8) & 0x00FF00FFu);
        const float2 ua1 = mx_e4m3_x2(u1 & 0x00FF00FFu), ub1 = mx_e4m3_x2((u1 >> 8) & 0x00FF00FFu);
        const float2 u_0 = float2(ua0.x, ub0.x), u_1 = float2(ua0.y, ub0.y);
        const float2 u_2 = float2(ua1.x, ub1.x), u_3 = float2(ua1.y, ub1.y);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            const uint r_cl = (Q <= 4u) ? r : min(r, rows - 1u);
            const uint4 xv = *(device const uint4*)(x_base + ulong(r_cl) * x_stride + k0 + i * 8u);
            const float2 x0 = float2(as_type<half2>(xv.x));
            const float2 x1 = float2(as_type<half2>(xv.y));
            const float2 x2 = float2(as_type<half2>(xv.z));
            const float2 x3 = float2(as_type<half2>(xv.w));
            pg[r] = fma(g_0, x0, pg[r]); pg[r] = fma(g_1, x1, pg[r]);
            pg[r] = fma(g_2, x2, pg[r]); pg[r] = fma(g_3, x3, pg[r]);
            pu[r] = fma(u_0, x0, pu[r]); pu[r] = fma(u_1, x1, pu[r]);
            pu[r] = fma(u_2, x2, pu[r]); pu[r] = fma(u_3, x3, pu[r]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < Q; ++r) {
        ag[r] = mx_apply_ue8m0_fma(pg[r].x + pg[r].y, sg_b, nan_g, ag[r]);
        au[r] = mx_apply_ue8m0_fma(pu[r].x + pu[r].y, su_b, nan_u, au[r]);
    }
}

static inline bool mx_nax_has_nan32(uint4 w0, uint4 w1) {
    const uint m = fp8_word_nan_mask(w0.x) | fp8_word_nan_mask(w0.y)
                 | fp8_word_nan_mask(w0.z) | fp8_word_nan_mask(w0.w)
                 | fp8_word_nan_mask(w1.x) | fp8_word_nan_mask(w1.y)
                 | fp8_word_nan_mask(w1.z) | fp8_word_nan_mask(w1.w);
    return (m & 0x80808080u) != 0u;
}

template <uint MAX_Q>
inline void mx_moe_gu_f16_reg_gemv(device const half*       x_sorted,
                                   device const int*        pairs,
                                   device const uchar*      w13,
                                   device const uchar*      s13,
                                   device const float*      expert_wts,
                                   device half*             mid_sorted,
                                   device const float*      row_scales,
                                   constant MxMoeNaxParams& p,
                                   uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 3; // 0..15 (16 groups, 4 (gate,up) col pairs each = 64 cols!)
    const uint gl  = tid & 7u; // 0..7 (8 lanes x 32B = 256B coalesced!)
    const bool scale_per_tok = (p.flags & 2u) != 0u;
    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);

    float wt_arr[MAX_Q], rs_arr[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < MAX_Q; ++r) {
        const uint rcl = min(r, rows - 1u);
        const uint gs  = s0 + rcl;
        const uint pid = uint(pairs[gs]);
        wt_arr[r] = expert_wts[pid];
        rs_arr[r] = row_scales[scale_per_tok ? ((p.topk == 8u) ? (pid >> 3) : (pid / p.topk)) : gs];
    }
    device const half* x_base = x_sorted + ulong(s0) * H + gl * 32u;

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        half prev_out[Q];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) prev_out[r] = 0.0h;

        for (uint ci = 0u; ci < 4u; ++ci) {
            const uint col = n0 + grp * 4u + ci;
            if (col >= I) break;
            const ulong wg_row = ulong(e) * 2ul * I + ulong(col);
            const ulong wu_row = wg_row + ulong(I);
            device const uchar* wg_base = w13 + wg_row * H + gl * 32u;
            device const uchar* sg_base = s13 + wg_row * (H >> 5) + gl;
            device const uchar* wu_base = w13 + wu_row * H + gl * 32u;
            device const uchar* su_base = s13 + wu_row * (H >> 5) + gl;
            const bool g_a16 = ((ulong(wg_base) & 15ul) == 0ul);
            const bool u_a16 = ((ulong(wu_base) & 15ul) == 0ul);

            float ag[Q], au[Q];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < Q; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

            uint4 wg0 = mx_nax_load_u4(wg_base,       g_a16);
            uint4 wg1 = mx_nax_load_u4(wg_base + 16u, g_a16);
            uint4 wu0 = mx_nax_load_u4(wu_base,       u_a16);
            uint4 wu1 = mx_nax_load_u4(wu_base + 16u, u_a16);
            uint  sgb = uint(sg_base[0]);
            uint  sub = uint(su_base[0]);

            for (uint k0 = 0u; k0 < H; k0 += 256u) {
                uint4 wg0_n = uint4(0u), wg1_n = uint4(0u), wu0_n = uint4(0u), wu1_n = uint4(0u);
                uint  sgb_n = 0u, sub_n = 0u;
                const uint kn = k0 + 256u;
                if (kn < H) {
                    wg0_n = mx_nax_load_u4(wg_base + kn,       g_a16);
                    wg1_n = mx_nax_load_u4(wg_base + kn + 16u, g_a16);
                    wu0_n = mx_nax_load_u4(wu_base + kn,       u_a16);
                    wu1_n = mx_nax_load_u4(wu_base + kn + 16u, u_a16);
                    sgb_n = uint(sg_base[kn >> 5]);
                    sub_n = uint(su_base[kn >> 5]);
                }
                const bool nan_g = mx_nax_has_nan32(wg0, wg1);
                const bool nan_u = mx_nax_has_nan32(wu0, wu1);
                mx_f32_dot32_pair_hq<Q>(x_base, ulong(H), k0, rows,
                                        wg0, wg1, sgb, nan_g, wu0, wu1, sub, nan_u, ag, au);
                wg0 = wg0_n; wg1 = wg1_n; wu0 = wu0_n; wu1 = wu1_n; sgb = sgb_n; sub = sub_n;
            }

            const bool is_odd  = (ci & 1u) != 0u;
            const bool pair_ok = is_odd || (col + 1u < I);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < Q; ++r) {
                if (Q <= 4u || r < rows) {
                    float gv = ag[r], uv = au[r];
                    gv += simd_shuffle_xor(gv, 4u); gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
                    uv += simd_shuffle_xor(uv, 4u); uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
                    if (gl == 0u) {
                        const half out_h = nax_fast_situ_half(
                            gv * rs_arr[r], uv * rs_arr[r], wt_arr[r], inv_gc, p.gate_cap, inv_uc, p.up_cap);
                        if (!is_odd) {
                            if (pair_ok) prev_out[r] = out_h;
                            else         mid_sorted[ulong(s0 + r) * I + col] = out_h;
                        } else {
                            *(device half2*)(mid_sorted + ulong(s0 + r) * I + col - 1u) = half2(prev_out[r], out_h);
                        }
                    }
                }
            }
        }
    };

    if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
    else if constexpr (MAX_Q <= 3u) run_q(integral_constant<uint, 3u>{});
    else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u) run_q(integral_constant<uint, 5u>{});
    else if constexpr (MAX_Q <= 6u) run_q(integral_constant<uint, 6u>{});
    else {
        if (rows == 6u)  run_q(integral_constant<uint, 6u>{});
        else             run_q(integral_constant<uint, MAX_Q>{});
    }
}

template <uint MAX_Q>
inline void mx_moe_dn_f16_reg_gemv(device const half*       mid_sorted,
                                   device const uchar*      w2,
                                   device const uchar*      s2,
                                   device ushort*           y_sorted,
                                   constant MxMoeNaxParams& p,
                                   uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 2; // 0..31 (32 groups, 4 cols each = 128 cols!)
    const uint gl  = tid & 3u; // 0..3 (4 lanes x 32B = 128B coalesced!)
    device bfloat*     y_bf   = (device bfloat*)y_sorted;
    device const half* m_base = mid_sorted + ulong(s0) * I + gl * 32u;

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        for (uint ci = 0u; ci < 4u; ci += 2u) {
            const uint col0 = n0 + grp * 4u + ci;
            if (col0 >= H) break;
            const uint col1 = min(col0 + 1u, H - 1u);
            const bool ok1  = (col0 + 1u < H);
            const ulong r0  = ulong(e) * H + ulong(col0);
            const ulong r1  = ulong(e) * H + ulong(col1);
            device const uchar* w0_base = w2 + r0 * I + gl * 32u;
            device const uchar* s0_base = s2 + r0 * (I >> 5) + gl;
            device const uchar* w1_base = w2 + r1 * I + gl * 32u;
            device const uchar* s1_base = s2 + r1 * (I >> 5) + gl;
            const bool a0_16 = ((ulong(w0_base) & 15ul) == 0ul);
            const bool a1_16 = ((ulong(w1_base) & 15ul) == 0ul);

            float a0[Q], a1[Q];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < Q; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

            uint4 w0a = mx_nax_load_u4(w0_base,       a0_16);
            uint4 w0b = mx_nax_load_u4(w0_base + 16u, a0_16);
            uint4 w1a = mx_nax_load_u4(w1_base,       a1_16);
            uint4 w1b = mx_nax_load_u4(w1_base + 16u, a1_16);
            uint  sb0 = uint(s0_base[0]);
            uint  sb1 = uint(s1_base[0]);

            for (uint k0 = 0u; k0 < I; k0 += 128u) {
                uint4 w0a_n = uint4(0u), w0b_n = uint4(0u), w1a_n = uint4(0u), w1b_n = uint4(0u);
                uint  sb0_n = 0u, sb1_n = 0u;
                const uint kn = k0 + 128u;
                if (kn < I) {
                    w0a_n = mx_nax_load_u4(w0_base + kn,       a0_16);
                    w0b_n = mx_nax_load_u4(w0_base + kn + 16u, a0_16);
                    w1a_n = mx_nax_load_u4(w1_base + kn,       a1_16);
                    w1b_n = mx_nax_load_u4(w1_base + kn + 16u, a1_16);
                    sb0_n = uint(s0_base[kn >> 5]);
                    sb1_n = uint(s1_base[kn >> 5]);
                }
                const bool nan0 = mx_nax_has_nan32(w0a, w0b);
                const bool nan1 = mx_nax_has_nan32(w1a, w1b);
                mx_f32_dot32_pair_hq<Q>(m_base, ulong(I), k0, rows,
                                        w0a, w0b, sb0, nan0, w1a, w1b, sb1, nan1, a0, a1);
                w0a = w0a_n; w0b = w0b_n; w1a = w1a_n; w1b = w1b_n; sb0 = sb0_n; sb1 = sb1_n;
            }

            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < Q; ++r) {
                if (Q <= 4u || r < rows) {
                    float v0 = a0[r], v1 = a1[r];
                    v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
                    v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
                    if (gl == 0u) {
                        const ulong base = ulong(s0 + r) * H + col0;
                        if (ok1) *(device bfloat2*)(y_bf + base) = bfloat2(bfloat(v0 * 0.015625f), bfloat(v1 * 0.015625f));
                        else     y_bf[base] = bfloat(v0 * 0.015625f);
                    }
                }
            }
        }
    };

    if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
    else if constexpr (MAX_Q <= 3u) run_q(integral_constant<uint, 3u>{});
    else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u) run_q(integral_constant<uint, 5u>{});
    else if constexpr (MAX_Q <= 6u) run_q(integral_constant<uint, 6u>{});
    else {
        if (rows == 6u)  run_q(integral_constant<uint, 6u>{});
        else             run_q(integral_constant<uint, MAX_Q>{});
    }
}

#define DEFINE_NAX_MX_MOE_F16_M64_HYB(GU_NAME, DN_NAME, REG_CUT)                                 \
kernel void GU_NAME(device half*             x_sorted   [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device uchar*            w13        [[buffer(4)]],                           \
                    device uchar*            s13        [[buffer(5)]],                           \
                    device const float*      expert_wts [[buffer(6)]],                           \
                    device half*             mid_sorted [[buffer(7)]],                           \
                    device const uint2*      tile_map   [[buffer(8)]],                           \
                    device const float*      row_scales [[buffer(9)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(10)]],                          \
                    uint2 tg  [[threadgroup_position_in_grid]],                                  \
                    uint  tid [[thread_index_in_threadgroup]],                                   \
                    uint  sg  [[simdgroup_index_in_threadgroup]]) {                              \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    const uint n_cols   = (I + 63u) >> 6;                                                        \
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                     \
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                    \
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                      \
    const uint n0       = col_idx * 64u;                                                         \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    if (rows <= REG_CUT && (H & 255u) == 0u) {                                                   \
        mx_moe_gu_f16_reg_gemv<REG_CUT>(x_sorted, pairs, w13, s13, expert_wts, mid_sorted,       \
                                        row_scales, p, e, s0, rows, n0, tid);                    \
        return;                                                                                  \
    }                                                                                            \
    threadgroup float s_rs[64];                                                                  \
    threadgroup float s_wt[64];                                                                  \
    nax_mx_moe_gu_f16_sg_impl<64u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts,            \
                                   mid_sorted, tile_map, row_scales, p, s_rs, s_wt, tg, tid, sg);\
}                                                                                                \
kernel void DN_NAME(device half*             mid_sorted [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device uchar*            w2         [[buffer(4)]],                           \
                    device uchar*            s2         [[buffer(5)]],                           \
                    device ushort*           y_sorted   [[buffer(6)]],                           \
                    device const uint2*      tile_map   [[buffer(7)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(8)]],                           \
                    uint2 tg  [[threadgroup_position_in_grid]],                                  \
                    uint  tid [[thread_index_in_threadgroup]],                                   \
                    uint  sg  [[simdgroup_index_in_threadgroup]]) {                              \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    const uint n_cols   = (H + 127u) >> 7;                                                       \
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                     \
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                    \
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                      \
    const uint n0       = col_idx * 128u;                                                        \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    if (rows <= REG_CUT && (I & 127u) == 0u) {                                                   \
        mx_moe_dn_f16_reg_gemv<REG_CUT>(mid_sorted, w2, s2, y_sorted, p, e, s0, rows, n0, tid);  \
        return;                                                                                  \
    }                                                                                            \
    nax_mx_moe_dn_f16_sg_impl<64u>(mid_sorted, pairs, off, tiles, w2, s2, y_sorted,              \
                                   tile_map, p, tg, sg);                                         \
}

DEFINE_NAX_MX_MOE_F16_M64_HYB(nax_mx_moe_gu_f16_m64_hyb_r4, nax_mx_moe_dn_f16_m64_hyb_r4, 4u)

// ============================================================================
// 7. v0.3.0 40-Core Saturating `BM=16, BN=32, BK=64, LD=64` Dense NAX (2-SG K-Split)
//    - Exact `8 KiB` double-buffered `Ws` (4 TGs/core = 8 SGs/core)
//    - `wo_ud`: 72 TGs; `inproj_main`: 256 TGs — 0% idle SGs for `B=16` & `R=16` verify!
//    - `uint4` 16B coalesced weight loads + `fetch(kb+1) -> NAX MMA -> decode` software pipelining
// ============================================================================
template <uint WMODE>
inline void nax_dense_m16_bn32_tile(device const ushort* X,
                                    device const uchar*  W,
                                    device const uchar*  S_bytes,
                                    device const float*  amax_or_scales,
                                    device ushort*       Y,
                                    threadgroup bfloat*  Ws,
                                    uint M, uint seg_N, uint K,
                                    uint wrow_off, uint m0, uint n0,
                                    uint scale_mode, uint sub_idx, float outer_denom,
                                    uint tid, uint sg, uint lane) {
    constexpr uint BM = 16u, BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint rows = min(BM, M - m0);
    const short2 sc = nax_frag16_coord(lane);

    const uint r0_loc = min(uint(sc.y), rows - 1u);
    const uint r1_loc = min(8u + uint(sc.y), rows - 1u);
    const uint x_off0 = (m0 + r0_loc) * K + uint(sc.x);
    const uint x_off1 = (m0 + r1_loc) * K + uint(sc.x);

    const uint br    = tid >> 1;      // 0..31
    const uint hk    = tid & 1u;      // 0..1 (32 K-elements per half)
    const uint wcol  = n0 + br;
    const bool w_ok  = (wcol < seg_N);
    const ulong gr   = ulong(wrow_off) + ulong(min(wcol, seg_N - 1u));
    const uint b_off = br * LD + hk * 32u;

    device const uchar* wp_row = (WMODE == NAX_W_NVFP4) ? (W + gr * (K >> 1) + hk * 16u) : (W + gr * K + hk * 32u);
    device const uchar* sp_row = (WMODE == NAX_W_NVFP4) ? (S_bytes + gr * (K >> 4) + hk * 2u) : nullptr;
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool s_a2  = (WMODE == NAX_W_NVFP4) && ((ulong(sp_row) & 1ul) == 0ul);

    auto fetch_b = [&](uint kb, thread uint4& raw0, thread uint4& raw1, thread uint& sc2) {
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw0 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw0 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            } else {
                device const uchar* wp = wp_row + kb * 64u;
                if (w_a16) {
                    raw0 = *(device const uint4*)wp;
                    raw1 = *(device const uint4*)(wp + 16u);
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    const uint2 c = uint2(*(device const packed_uint2*)(wp + 16u));
                    const uint2 d = uint2(*(device const packed_uint2*)(wp + 24u));
                    raw0 = uint4(a.x, a.y, b.x, b.y);
                    raw1 = uint4(c.x, c.y, d.x, d.y);
                }
            }
        }
    };
    auto decode_b = [&](uint4 raw0, uint4 raw1, uint sc2, threadgroup bfloat* Ws_buf) {
        threadgroup bfloat* dp = Ws_buf + b_off;
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) {
                nv_decode_block16_to_bf16(uint2(raw0.x, raw0.y), sc2 & 0xFFu, dp);
                nv_decode_block16_to_bf16(uint2(raw0.z, raw0.w), sc2 >> 8,    dp + 16u);
            } else {
                fp8_decode_block16_to_bf16(raw0, dp);
                fp8_decode_block16_to_bf16(raw1, dp + 16u);
            }
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint4 raw0_cur = uint4(0u), raw1_cur = uint4(0u);
    uint4 raw0_nxt = uint4(0u), raw1_nxt = uint4(0u);
    uint  sc_cur   = 0u,        sc_nxt   = 0u;
    fetch_b(0u, raw0_cur, raw1_cur, sc_cur);
    decode_b(raw0_cur, raw1_cur, sc_cur, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;
    const uint sg_k_off = sg * 32u;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw0_nxt, raw1_nxt, sc_nxt);

        const threadgroup bfloat* wb = Ws + (kb & 1u) * B_STRIDE + sg_k_off;
        vec<bfloat, 8> B0[2], B1[2];
        nax_load_b16x32<LD>(wb, sc, B0, B1);
        const uint k_base = kb * BK + sg_k_off;
        const device bfloat* xp0 = x_bf + x_off0 + k_base;
        const device bfloat* xp1 = x_bf + x_off1 + k_base;
        const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
        const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
        const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
        const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
        vec<bfloat, 8> A0, A1;
        _Pragma("clang loop unroll(full)")
        for (short c = 0; c < 4; ++c) {
            A0[c] = a00[c]; A0[4 + c] = a10[c];
            A1[c] = a01[c]; A1[4 + c] = a11[c];
        }
        nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
        nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);

        if (more) {
            decode_b(raw0_nxt, raw1_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reduce sg 1's partial sum into sg 0 via reused Ws (2,048 B <= 8,192 B)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_buf = (threadgroup float*)Ws;
    if (sg == 1u) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            red_buf[lane * 16u + uint(j)]      = D0[j];
            red_buf[lane * 16u + 8u + uint(j)] = D1[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            D0[j] += red_buf[lane * 16u + uint(j)];
            D1[j] += red_buf[lane * 16u + 8u + uint(j)];
        }
        device bfloat* y_bf = (device bfloat*)Y;
        const float gs_scalar = (WMODE == NAX_W_NVFP4)
            ? ((scale_mode == 2u) ? 1.0f : nv_global_scale(amax_or_scales[(scale_mode == 1u) ? sub_idx : 0u], outer_denom))
            : ((scale_mode != 0u) ? 256.0f : (amax_or_scales[0] * 256.0f));
        const bool per_col_scale = (WMODE == NAX_W_NVFP4) ? (scale_mode == 2u) : (scale_mode != 0u);
        const vec<float, 8> Dpair[2] = {D0, D1};

        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < 2u; ++q) {
            const uint col_base = n0 + q * 16u + uint(sc.x);
            if (col_base >= seg_N) continue;
            float sc4[4];
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < 4u; ++c) {
                const uint cc = min(col_base + c, seg_N - 1u);
                if (per_col_scale) {
                    const uint gr_c = wrow_off + cc;
                    sc4[c] = (WMODE == NAX_W_NVFP4)
                        ? nv_global_scale(amax_or_scales[gr_c], outer_denom)
                        : (amax_or_scales[gr_c] * 256.0f);
                } else {
                    sc4[c] = gs_scalar;
                }
            }
            const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u);
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    device bfloat* yp = y_bf + ulong(m0 + r_loc) * seg_N + col_base;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c] * sc4[c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) {
                            if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)] * sc4[c]);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_DENSE_M16_BN32(NAME, WMODE)                                                   \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device ushort*          Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)G;                                                                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 16u, n0 = tg.x * 32u;                                                 \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    nax_dense_m16_bn32_tile<WMODE>(X, W, S_b, amax_s, Y, Ws,                                     \
                                   p.m, p.n, p.k, 0u, m0, n0,                                    \
                                   smode, 0u, p.outer_denom, tid, sg, lane);                     \
}

DEFINE_NAX_DENSE_M16_BN32(nax_gemm_nvfp4_bf16_m16, NAX_W_NVFP4)
DEFINE_NAX_DENSE_M16_BN32(nax_gemm_fp8_bf16_m16,   NAX_W_FP8_PERROW)

#define DEFINE_NAX_INPROJ_MAIN_M16_BN32(NAME, WMODE)                                             \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_gate [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 constant NaxInProjParams& p        [[buffer(10)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 16u;                                                                  \
    if (tg.x >= 256u || m0 >= p.m) return;                                                       \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 96u) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;       X_sel = x_q; Y_sel = out_q;    \
    } else if (tg.x < 192u) {                                                                    \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - 96u; X_sel = x_q; Y_sel = out_gate; \
    } else if (tg.x < 224u) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - 192u;X_sel = x_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - 224u;X_sel = x_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? 1u : ((p.flags >> 5) & 3u);               \
    nax_dense_m16_bn32_tile<WMODE>(X_sel, W, S_b, amax_s, Y_sel, Ws,                             \
                                   p.m, seg_n, p.k, wrow_off, m0, local_tx * 32u,                \
                                   smode, sub_idx, p.outer_denom, tid, sg, lane);                \
}

DEFINE_NAX_INPROJ_MAIN_M16_BN32(nax_inproj_main_nvfp4_m16, NAX_W_NVFP4)
DEFINE_NAX_INPROJ_MAIN_M16_BN32(nax_inproj_main_fp8_m16,   NAX_W_FP8_PERROW)

// ============================================================================
// 8. v0.5.0 40-Core Saturating `BM=32, BN=32, BK=64, LD=64` Dense NAX (2-SG M-Split, Zero TG Reduce!)
//    - Exact `8 KiB` double-buffered `Ws` (4 TGs/core = 8 SGs/core), 64 threads/TG
//    - `sg=0` computes rows `m0 + 0..15`, `sg=1` computes rows `m0 + 16..31` -> 100% SG utilization for `M=17..32`
//    - Streams weights ONCE across all `M=17..32` (`wo_ud`: 72 TGs; `inproj_main`: 256 TGs; `lm_head`: 6252 TGs)!
// ============================================================================
template <uint WMODE, typename OutT>
inline void nax_dense_m32_bn32_tile(device const ushort* X,
                                    device const uchar*  W,
                                    device const uchar*  S_bytes,
                                    device const float*  amax_or_scales,
                                    device OutT*         Y,
                                    threadgroup bfloat*  Ws,
                                    uint M, uint seg_N, uint K, uint total_W_rows,
                                    uint wrow_off, uint m0, uint n0,
                                    uint scale_mode, uint sub_idx, float outer_denom,
                                    uint tid, uint sg, uint lane) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    (void)BM;
    const uint sr        = sg * 16u;
    const bool active_sg = (m0 + sr < M);
    const uint sg_rows   = active_sg ? min(16u, M - (m0 + sr)) : 0u;
    const short2 sc      = nax_frag16_coord(lane);

    const uint  r0_loc = active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u;
    const uint  r1_loc = active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u;
    const ulong x_off0 = ulong(m0 + sr + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + sr + r1_loc) * K + uint(sc.x);

    const uint  br    = tid >> 1;      // 0..31
    const uint  hk    = tid & 1u;      // 0..1 (32 K-elements per half)
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < seg_N);
    const ulong gr    = ulong(wrow_off) + ulong(min(wcol, seg_N - 1u));
    const uint  b_off = br * LD + hk * 32u;

    P12Row p12_r{};
    if constexpr (WMODE == NAX_W_P12) {
        p12_r = p12_row(W, (device const uint*)S_bytes, total_W_rows, uint(gr), K >> 3);
    } else {
        (void)total_W_rows;
    }

    device const uchar* wp_row = (WMODE == NAX_W_NVFP4) ? (W + gr * (K >> 1) + hk * 16u)
                               : ((WMODE == NAX_W_FP8_PERROW) ? (W + gr * K + hk * 32u) : nullptr);
    device const uchar* sp_row = (WMODE == NAX_W_NVFP4) ? (S_bytes + gr * (K >> 4) + hk * 2u) : nullptr;
    const bool w_a16 = (wp_row != nullptr) && ((ulong(wp_row) & 15ul) == 0ul);
    const bool s_a2  = (WMODE == NAX_W_NVFP4) && ((ulong(sp_row) & 1ul) == 0ul);

    auto fetch_b = [&](uint kb, thread uint4& raw0, thread uint4& raw1, thread uint4& raw2, thread uint4& raw3, thread uint& sc2) {
        if (!w_ok) return;
        if constexpr (WMODE == NAX_W_NVFP4) {
            device const uchar* wp = wp_row + kb * 32u;
            if (w_a16) {
                raw0 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw0 = uint4(a.x, a.y, b.x, b.y);
            }
            const uint si = kb * 4u;
            sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                       : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
        } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
            device const uchar* wp = wp_row + kb * 64u;
            if (w_a16) {
                raw0 = *(device const uint4*)wp;
                raw1 = *(device const uint4*)(wp + 16u);
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                const uint2 c = uint2(*(device const packed_uint2*)(wp + 16u));
                const uint2 d = uint2(*(device const packed_uint2*)(wp + 24u));
                raw0 = uint4(a.x, a.y, b.x, b.y);
                raw1 = uint4(c.x, c.y, d.x, d.y);
            }
        } else if constexpr (WMODE == NAX_W_P12) {
            const uint c0 = kb * 8u + hk * 4u;
            raw0 = p12_load_chunk(p12_r, c0 + 0u);
            raw1 = p12_load_chunk(p12_r, c0 + 1u);
            raw2 = p12_load_chunk(p12_r, c0 + 2u);
            raw3 = p12_load_chunk(p12_r, c0 + 3u);
        }
    };
    auto decode_b = [&](uint4 raw0, uint4 raw1, uint4 raw2, uint4 raw3, uint sc2, threadgroup bfloat* Ws_buf) {
        threadgroup bfloat* dp = Ws_buf + b_off;
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) {
                nv_decode_block16_to_bf16(uint2(raw0.x, raw0.y), sc2 & 0xFFu, dp);
                nv_decode_block16_to_bf16(uint2(raw0.z, raw0.w), sc2 >> 8,    dp + 16u);
            } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
                fp8_decode_block16_to_bf16(raw0, dp);
                fp8_decode_block16_to_bf16(raw1, dp + 16u);
            } else if constexpr (WMODE == NAX_W_P12) {
                threadgroup uint4* dst = (threadgroup uint4*)dp;
                dst[0] = raw0;
                dst[1] = raw1;
                dst[2] = raw2;
                dst[3] = raw3;
            }
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint4 r0_c = uint4(0u), r1_c = uint4(0u), r2_c = uint4(0u), r3_c = uint4(0u);
    uint4 r0_n = uint4(0u), r1_n = uint4(0u), r2_n = uint4(0u), r3_n = uint4(0u);
    uint  sc_c = 0u, sc_n = 0u;
    fetch_b(0u, r0_c, r1_c, r2_c, r3_c, sc_c);
    decode_b(r0_c, r1_c, r2_c, r3_c, sc_c, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, r0_n, r1_n, r2_n, r3_n, sc_n);

        if (active_sg) {
            const threadgroup bfloat* wb_base = Ws + (kb & 1u) * B_STRIDE;
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint k_off = kh * 32u;
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32<LD>(wb_base + k_off, sc, B0, B1);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + k_off;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + k_off;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
        }

        if (more) {
            decode_b(r0_n, r1_n, r2_n, r3_n, sc_n, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!active_sg) return;

    float gs_scalar = 1.0f;
    bool  per_col_scale = false;
    if constexpr (WMODE == NAX_W_NVFP4) {
        gs_scalar     = (scale_mode == 2u) ? 1.0f : nv_global_scale(amax_or_scales[(scale_mode == 1u) ? sub_idx : 0u], outer_denom);
        per_col_scale = (scale_mode == 2u);
    } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
        gs_scalar     = (scale_mode != 0u) ? 256.0f : (amax_or_scales[0] * 256.0f);
        per_col_scale = (scale_mode != 0u);
    } else {
        (void)amax_or_scales; (void)scale_mode; (void)sub_idx; (void)outer_denom;
    }

    const vec<float, 8> Dpair[2] = {D0, D1};
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint col_base = n0 + q * 16u + uint(sc.x);
        if (col_base >= seg_N) continue;
        float sc4[4];
        if constexpr (WMODE != NAX_W_P12) {
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < 4u; ++c) {
                const uint cc = min(col_base + c, seg_N - 1u);
                if (per_col_scale) {
                    const uint gr_c = wrow_off + cc;
                    sc4[c] = (WMODE == NAX_W_NVFP4)
                        ? nv_global_scale(amax_or_scales[gr_c], outer_denom)
                        : (amax_or_scales[gr_c] * 256.0f);
                } else {
                    sc4[c] = gs_scalar;
                }
            }
        } else {
            sc4[0] = 1.0f; sc4[1] = 1.0f; sc4[2] = 1.0f; sc4[3] = 1.0f;
        }

        constexpr ulong kAlignMask = is_same_v<OutT, float> ? 15ul : 7ul;
        const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u) && ((ulong(Y) & kAlignMask) == 0ul);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = h * 8u + uint(sc.y);
            if (r_loc < sg_rows) {
                const ulong y_idx = ulong(m0 + sr + r_loc) * seg_N + col_base;
                if constexpr (is_same_v<OutT, float>) {
                    device float* yp = Y + y_idx;
                    if (full4) {
                        vec<float, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const float v = Dpair[q][short(h * 4u) + c];
                            o4[c] = (WMODE == NAX_W_P12) ? v : (v * sc4[c]);
                        }
                        *(device vec<float, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) {
                            if (col_base + c < seg_N) {
                                const float v = Dpair[q][short(h * 4u) + short(c)];
                                yp[c] = (WMODE == NAX_W_P12) ? v : (v * sc4[c]);
                            }
                        }
                    }
                } else {
                    device bfloat* yp = ((device bfloat*)Y) + y_idx;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const float v = Dpair[q][short(h * 4u) + c];
                            o4[c] = bfloat((WMODE == NAX_W_P12) ? v : (v * sc4[c]));
                        }
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) {
                            if (col_base + c < seg_N) {
                                const float v = Dpair[q][short(h * 4u) + short(c)];
                                yp[c] = bfloat((WMODE == NAX_W_P12) ? v : (v * sc4[c]));
                            }
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_DENSE_M32_BN32(NAME, WMODE, OUT_T)                                            \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)G;                                                                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 32u, n0 = tg.x * 32u;                                                 \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    nax_dense_m32_bn32_tile<WMODE, OUT_T>(X, W, S_b, amax_s, Y, Ws,                              \
                                          p.m, p.n, p.k, p.n, 0u, m0, n0,                        \
                                          smode, 0u, p.outer_denom, tid, sg, lane);              \
}

DEFINE_NAX_DENSE_M32_BN32(nax_gemm_nvfp4_bf16_m32, NAX_W_NVFP4,      ushort)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_fp8_bf16_m32,   NAX_W_FP8_PERROW, ushort)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_p12_bf16_m32,   NAX_W_P12,        ushort)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_nvfp4_f32_m32,  NAX_W_NVFP4,      float)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_fp8_f32_m32,    NAX_W_FP8_PERROW, float)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_p12_f32_m32,    NAX_W_P12,        float)

#define DEFINE_NAX_INPROJ_MAIN_M32_BN32(NAME, WMODE)                                             \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_gate [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 constant NaxInProjParams& p        [[buffer(10)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 32u;                                                                  \
    if (tg.x >= 256u || m0 >= p.m) return;                                                       \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 96u) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;       X_sel = x_q; Y_sel = out_q;    \
    } else if (tg.x < 192u) {                                                                    \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - 96u; X_sel = x_q; Y_sel = out_gate; \
    } else if (tg.x < 224u) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - 192u;X_sel = x_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - 224u;X_sel = x_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? 1u : ((p.flags >> 5) & 3u);               \
    nax_dense_m32_bn32_tile<WMODE, ushort>(X_sel, W, S_b, amax_s, Y_sel, Ws,                     \
                                           p.m, seg_n, p.k, 8192u, wrow_off, m0, local_tx * 32u, \
                                           smode, sub_idx, p.outer_denom, tid, sg, lane);        \
}

DEFINE_NAX_INPROJ_MAIN_M32_BN32(nax_inproj_main_nvfp4_m32, NAX_W_NVFP4)
DEFINE_NAX_INPROJ_MAIN_M32_BN32(nax_inproj_main_fp8_m32,   NAX_W_FP8_PERROW)

#define DEFINE_NAX_INPROJ_UNIFIED_M32_BN32(NAME, WMODE)                                          \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       scales   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_r    [[buffer(7)]],                               \
                 device ushort*            out_gate [[buffer(8)]],                               \
                 device ushort*            out_sink [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 device ushort*            out_kt   [[buffer(12)]],                              \
                 device ushort*            out_vt   [[buffer(13)]],                              \
                 constant NaxInProjParams& p        [[buffer(14)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? 271u : 269u;                                                  \
    const uint m0      = tg.y * 32u;                                                             \
    if (tg.x >= max_tx || m0 >= p.m) return;                                                     \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 96u) {                                                                            \
        wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;        X_sel = x_q; Y_sel = out_q;     \
    } else if (tg.x < 108u) {                                                                    \
        wrow_off = 3072u; seg_n = 384u;  local_tx = tg.x - 96u;  X_sel = x_q; Y_sel = out_r;     \
    } else if (tg.x < 204u) {                                                                    \
        wrow_off = 3456u; seg_n = 3072u; local_tx = tg.x - 108u; X_sel = x_q; Y_sel = out_gate;  \
    } else if (tg.x < 205u) {                                                                    \
        wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; Y_sel = out_sink;  \
    } else if (tg.x < 237u) {                                                                    \
        wrow_off = 6552u; seg_n = 1024u; local_tx = tg.x - 205u; X_sel = x_k; Y_sel = out_k;     \
    } else if (tg.x < 269u) {                                                                    \
        wrow_off = 7576u; seg_n = 1024u; local_tx = tg.x - 237u; X_sel = x_v; Y_sel = out_v;     \
    } else if (is_full && tg.x == 269u) {                                                        \
        wrow_off = 8600u; seg_n = 32u;   local_tx = 0u;          X_sel = x_k; Y_sel = out_kt;    \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; Y_sel = out_vt;    \
    }                                                                                            \
    nax_dense_m32_bn32_tile<WMODE, ushort>(X_sel, W, S_b, scales, Y_sel, Ws,                     \
                                           p.m, seg_n, p.k, p.total_out_rows, wrow_off, m0,      \
                                           local_tx * 32u, 1u, 0u, p.outer_denom, tid, sg, lane);\
}

DEFINE_NAX_INPROJ_UNIFIED_M32_BN32(nax_inproj_unified_p12_m32, NAX_W_P12)
DEFINE_NAX_INPROJ_UNIFIED_M32_BN32(nax_inproj_unified_fp8_m32, NAX_W_FP8_PERROW)

// ============================================================================
// 8b. v0.9.0 Goldmine 3: Coalesced 8-Lane/Row + Monotonic Escape Cursor Lossless P12 NAX
//     - 8 consecutive lanes read 8 consecutive chunks of the SAME row:
//       64B contiguous `planeA` + 32B contiguous `planeB` (100% coalesced!)
//     - Decoupled `fetch_b` (12 regs) -> NAX MMA -> `decode_b` (register bit-shuffle + O(ns) monotonic escape cursor)
//     - 100% BIT-EXACT lossless P12 weights across:
//       * `m16` (`BM=16, BN=32, BK=64`, 2-SG K-split, 8 KiB DB = 4 TGs/core, NEW for R=5..16!)
//       * `m32_v2` (`BM=32, BN=32, BK=64`, 2-SG M-split, 8 KiB DB = 4 TGs/core, for R=17..64!)
//       * `m64_v2` (`BM=64, BN=64, BK=64`, 4-SG, 16 KiB DB = 2 TGs/core, for R=33..256 & lm_head!)
// ============================================================================
struct P12FastRow {
    device const uint2* planeA;
    device const uint*  planeB;
    device const uint*  side;
    uint                bb;
    uint                ns;
    uint                esc_pos;
    bool                ok;
};

static inline void nax_p12_init4(device const uchar* W,
                                 device const uint*  aux,
                                 uint total_W_rows, uint seg_N, uint K,
                                 uint wrow_off, uint n0, uint rg,
                                 thread P12FastRow (&rows)[4]) {
    const uint k8 = K >> 3;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 4u; ++q) {
        const uint br = rg * 4u + q;
        const bool ok = (n0 + br) < seg_N;
        rows[q].ok = ok;
        rows[q].esc_pos = 0u;
        if (ok) {
            const uint gr = wrow_off + n0 + br;
            const P12Row pr = p12_row(W, aux, total_W_rows, gr, k8);
            rows[q].planeA = pr.planeA;
            rows[q].planeB = pr.planeB;
            rows[q].side   = pr.side;
            rows[q].bb     = pr.bb;
            rows[q].ns     = pr.ns;
        } else {
            rows[q].planeA = nullptr;
            rows[q].planeB = nullptr;
            rows[q].side   = nullptr;
            rows[q].bb     = 0u;
            rows[q].ns     = 0u;
        }
    }
}

static inline void nax_p12_fetch4(const thread P12FastRow (&rows)[4], uint kb, uint rl,
                                  thread uint2 (&a)[4], thread uint (&b)[4]) {
    const uint c = kb * 8u + rl;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 4u; ++q) {
        if (rows[q].ok) {
            a[q] = rows[q].planeA[c];
            b[q] = rows[q].planeB[c];
        }
    }
}

static inline void nax_p12_decode4(thread P12FastRow (&rows)[4], uint kb, uint rl, uint rg,
                                   const thread uint2 (&a)[4], const thread uint (&b)[4],
                                   threadgroup bfloat* Ws_buf, uint LD) {
    const uint my_c = kb * 8u + rl;
    const uint k_hi = (kb + 1u) * 64u;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 4u; ++q) {
        const uint br = rg * 4u + q;
        threadgroup uint4* dp = (threadgroup uint4*)(Ws_buf + br * LD + rl * 8u);
        if (rows[q].ok) {
            const uint2 av = a[q];
            const uint  bv = b[q];
            const uint  bb = rows[q].bb;
            const uint  q3 = ((av.x >> 11) & 0x000F000Fu)
                           | ((av.y >>  7) & 0x00F000F0u)
                           | ((bv   >>  3) & 0x07000700u)
                           | ((bv   <<  1) & 0x80008000u);
            uint4 v = uint4((av.x & 0x87FF87FFu) + bb,
                            (av.y & 0x87FF87FFu) + bb,
                            (bv   & 0x87FF87FFu) + bb,
                            q3 + bb);
            if (__builtin_expect(rows[q].esc_pos < rows[q].ns, 0)) {
                uint ep = rows[q].esc_pos;
                while (ep < rows[q].ns) {
                    const uint ent = rows[q].side[ep];
                    const uint col = ent >> 16;
                    if (col >= k_hi) break;
                    if ((col >> 3) == my_c) {
                        const uint j  = (col >> 1) & 3u;
                        const uint sh = (col & 1u) * 16u;
                        v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
                    }
                    ++ep;
                }
                rows[q].esc_pos = ep;
            }
            *dp = v;
        } else {
            *dp = uint4(0u);
        }
    }
}

inline void nax_dense_m16_bn32_p12_tile(device const ushort* X,
                                        device const uchar*  W,
                                        device const uint*   p12_aux,
                                        device ushort*       Y,
                                        threadgroup bfloat*  Ws,
                                        uint M, uint seg_N, uint K, uint total_W_rows,
                                        uint wrow_off, uint m0, uint n0,
                                        uint tid, uint sg, uint lane) {
    constexpr uint BM = 16u, BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint rows = min(BM, M - m0);
    const short2 sc = nax_frag16_coord(lane);

    const uint r0_loc = min(uint(sc.y), rows - 1u);
    const uint r1_loc = min(8u + uint(sc.y), rows - 1u);
    const ulong x_off0 = ulong(m0 + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + r1_loc) * K + uint(sc.x);

    const uint rl = tid & 7u;
    const uint rg = tid >> 3;
    P12FastRow p12r[4];
    nax_p12_init4(W, p12_aux, total_W_rows, seg_N, K, wrow_off, n0, rg, p12r);

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint2 a_c[4], a_n[4];
    uint  b_c[4], b_n[4];
    nax_p12_fetch4(p12r, 0u, rl, a_c, b_c);
    nax_p12_decode4(p12r, 0u, rl, rg, a_c, b_c, Ws, LD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;
    const uint sg_k_off = sg * 32u;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) nax_p12_fetch4(p12r, kb + 1u, rl, a_n, b_n);

        const threadgroup bfloat* wb = Ws + (kb & 1u) * B_STRIDE + sg_k_off;
        vec<bfloat, 8> B0[2], B1[2];
        nax_load_b16x32<LD>(wb, sc, B0, B1);
        const uint k_base = kb * BK + sg_k_off;
        const device bfloat* xp0 = x_bf + x_off0 + k_base;
        const device bfloat* xp1 = x_bf + x_off1 + k_base;
        const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
        const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
        const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
        const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
        vec<bfloat, 8> A0, A1;
        _Pragma("clang loop unroll(full)")
        for (short c = 0; c < 4; ++c) {
            A0[c] = a00[c]; A0[4 + c] = a10[c];
            A1[c] = a01[c]; A1[4 + c] = a11[c];
        }
        nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
        nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);

        if (more) {
            nax_p12_decode4(p12r, kb + 1u, rl, rg, a_n, b_n, Ws + ((kb + 1u) & 1u) * B_STRIDE, LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_buf = (threadgroup float*)Ws;
    if (sg == 1u) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            red_buf[lane * 16u + uint(j)]      = D0[j];
            red_buf[lane * 16u + 8u + uint(j)] = D1[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            D0[j] += red_buf[lane * 16u + uint(j)];
            D1[j] += red_buf[lane * 16u + 8u + uint(j)];
        }
        device bfloat* y_bf = (device bfloat*)Y;
        const vec<float, 8> Dpair[2] = {D0, D1};
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < 2u; ++q) {
            const uint col_base = n0 + q * 16u + uint(sc.x);
            if (col_base >= seg_N) continue;
            const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u) && ((ulong(Y) & 7ul) == 0ul);
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    device bfloat* yp = y_bf + ulong(m0 + r_loc) * seg_N + col_base;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) {
                            if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)]);
                        }
                    }
                }
            }
        }
    }
}

template <typename OutT>
inline void nax_dense_m32_bn32_p12_v2_tile(device const ushort* X,
                                           device const uchar*  W,
                                           device const uint*   p12_aux,
                                           device OutT*         Y,
                                           threadgroup bfloat*  Ws,
                                           uint M, uint seg_N, uint K, uint total_W_rows,
                                           uint wrow_off, uint m0, uint n0,
                                           uint tid, uint sg, uint lane) {
    constexpr uint BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint sr        = sg * 16u;
    const bool active_sg = (m0 + sr < M);
    const uint sg_rows   = active_sg ? min(16u, M - (m0 + sr)) : 0u;
    const short2 sc      = nax_frag16_coord(lane);

    const uint  r0_loc = active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u;
    const uint  r1_loc = active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u;
    const ulong x_off0 = ulong(m0 + sr + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + sr + r1_loc) * K + uint(sc.x);

    const uint rl = tid & 7u;
    const uint rg = tid >> 3;
    P12FastRow p12r[4];
    nax_p12_init4(W, p12_aux, total_W_rows, seg_N, K, wrow_off, n0, rg, p12r);

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint2 a_c[4], a_n[4];
    uint  b_c[4], b_n[4];
    nax_p12_fetch4(p12r, 0u, rl, a_c, b_c);
    nax_p12_decode4(p12r, 0u, rl, rg, a_c, b_c, Ws, LD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) nax_p12_fetch4(p12r, kb + 1u, rl, a_n, b_n);

        if (active_sg) {
            const threadgroup bfloat* wb_base = Ws + (kb & 1u) * B_STRIDE;
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint k_off = kh * 32u;
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32<LD>(wb_base + k_off, sc, B0, B1);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + k_off;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + k_off;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
        }

        if (more) {
            nax_p12_decode4(p12r, kb + 1u, rl, rg, a_n, b_n, Ws + ((kb + 1u) & 1u) * B_STRIDE, LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!active_sg) return;
    const vec<float, 8> Dpair[2] = {D0, D1};
    constexpr ulong kAlignMask = is_same_v<OutT, float> ? 15ul : 7ul;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint col_base = n0 + q * 16u + uint(sc.x);
        if (col_base >= seg_N) continue;
        const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u) && ((ulong(Y) & kAlignMask) == 0ul);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = h * 8u + uint(sc.y);
            if (r_loc < sg_rows) {
                const ulong y_idx = ulong(m0 + sr + r_loc) * seg_N + col_base;
                if constexpr (is_same_v<OutT, float>) {
                    device float* yp = Y + y_idx;
                    if (full4) {
                        vec<float, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = Dpair[q][short(h * 4u) + c];
                        *(device vec<float, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = Dpair[q][short(h * 4u) + short(c)];
                    }
                } else {
                    device bfloat* yp = ((device bfloat*)Y) + y_idx;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)]);
                    }
                }
            }
        }
    }
}

kernel void nax_gemm_p12_bf16_m16(device const uchar*     W      [[buffer(0)]],
                                  device const uchar*     S_b    [[buffer(1)]],
                                  device const float*     amax_s [[buffer(2)]],
                                  device const ushort*    X      [[buffer(3)]],
                                  device const ushort*    G      [[buffer(4)]],
                                  device ushort*          Y      [[buffer(5)]],
                                  constant NaxGemmParams& p      [[buffer(6)]],
                                  uint2 tg   [[threadgroup_position_in_grid]],
                                  uint  tid  [[thread_index_in_threadgroup]],
                                  uint  sg   [[simdgroup_index_in_threadgroup]],
                                  uint  lane [[thread_index_in_simdgroup]]) {
    (void)amax_s; (void)G;
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];
    const uint m0 = tg.y * 16u, n0 = tg.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;
    nax_dense_m16_bn32_p12_tile(X, W, (device const uint*)S_b, Y, Ws,
                                p.m, p.n, p.k, p.n, 0u, m0, n0, tid, sg, lane);
}

#define DEFINE_NAX_P12_DENSE_V2(NAME, TILE_FN, BM, BN, OUT_T)                                    \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)amax_s; (void)G;                                                                       \
    alignas(16) threadgroup bfloat Ws[2u * (BN) * 64u];                                          \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), uint(BN), p.swz_log);             \
    const uint m0 = stg.y * uint(BM), n0 = stg.x * uint(BN);                                     \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    TILE_FN<OUT_T>(X, W, (device const uint*)S_b, Y, Ws,                                         \
                   p.m, p.n, p.k, p.n, 0u, m0, n0, tid, sg, lane);                               \
}

DEFINE_NAX_P12_DENSE_V2(nax_gemm_p12_bf16_m32_v2, nax_dense_m32_bn32_p12_v2_tile, 32, 32, ushort)
DEFINE_NAX_P12_DENSE_V2(nax_gemm_p12_f32_m32_v2,  nax_dense_m32_bn32_p12_v2_tile, 32, 32, float)

#define DEFINE_NAX_INPROJ_UNI_P12_FAST(NAME, BM, BN, CALL_EXPR)                                  \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       scales   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_r    [[buffer(7)]],                               \
                 device ushort*            out_gate [[buffer(8)]],                               \
                 device ushort*            out_sink [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 device ushort*            out_kt   [[buffer(12)]],                              \
                 device ushort*            out_vt   [[buffer(13)]],                              \
                 constant NaxInProjParams& p        [[buffer(14)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)scales;                                                                                \
    alignas(16) threadgroup bfloat Ws[2u * (BN) * 64u];                                          \
    constexpr uint T_Q = 3072u / uint(BN);                                                       \
    constexpr uint T_R = T_Q + 384u / uint(BN);                                                  \
    constexpr uint T_G = T_R + 3072u / uint(BN);                                                 \
    constexpr uint T_S = T_G + 1u;                                                               \
    constexpr uint T_K = T_S + 1024u / uint(BN);                                                 \
    constexpr uint T_V = T_K + 1024u / uint(BN);                                                 \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? (T_V + 2u) : T_V;                                             \
    const uint2 stg = nax_swizzle_tile(tg, p.m, max_tx * uint(BN), uint(BM), uint(BN), p.pad[1]);\
    const uint m0      = stg.y * uint(BM);                                                       \
    if (stg.x >= max_tx || m0 >= p.m) return;                                                    \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (stg.x < T_Q) {                                                                           \
        wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; Y_sel = out_q;     \
    } else if (stg.x < T_R) {                                                                    \
        wrow_off = 3072u; seg_n = 384u;  local_tx = stg.x - T_Q; X_sel = x_q; Y_sel = out_r;     \
    } else if (stg.x < T_G) {                                                                    \
        wrow_off = 3456u; seg_n = 3072u; local_tx = stg.x - T_R; X_sel = x_q; Y_sel = out_gate;  \
    } else if (stg.x < T_S) {                                                                    \
        wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; Y_sel = out_sink;  \
    } else if (stg.x < T_K) {                                                                    \
        wrow_off = 6552u; seg_n = 1024u; local_tx = stg.x - T_S; X_sel = x_k; Y_sel = out_k;     \
    } else if (stg.x < T_V) {                                                                    \
        wrow_off = 7576u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; Y_sel = out_v;     \
    } else if (is_full && stg.x == T_V) {                                                        \
        wrow_off = 8600u; seg_n = 32u;   local_tx = 0u;          X_sel = x_k; Y_sel = out_kt;    \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; Y_sel = out_vt;    \
    }                                                                                            \
    CALL_EXPR;                                                                                   \
}

DEFINE_NAX_INPROJ_UNI_P12_FAST(nax_inproj_unified_p12_m16, 16, 32,
    nax_dense_m16_bn32_p12_tile(X_sel, W, (device const uint*)S_b, Y_sel, Ws, p.m, seg_n, p.k, p.total_out_rows, wrow_off, m0, local_tx * 32u, tid, sg, lane))
DEFINE_NAX_INPROJ_UNI_P12_FAST(nax_inproj_unified_p12_m32_v2, 32, 32,
    nax_dense_m32_bn32_p12_v2_tile<ushort>(X_sel, W, (device const uint*)S_b, Y_sel, Ws, p.m, seg_n, p.k, p.total_out_rows, wrow_off, m0, local_tx * 32u, tid, sg, lane))

// ============================================================================
// 8c. v0.10.0 Goldmine 1: 4-SG High-Occupancy (`16-24 SGs/core!`) Dense & `in_proj` NAX
//     1) NVFP4 & FP8_PerRow `BM=64, BN=32, BK=64` 4-SG M-split (`128T`, `8 KiB` DB `Ws` ->
//        4 TGs/core = 16 SGs/core, 1 blk16/thread, 1x weight read across R=33..64, 1 dispatch, 0 casts!)
//        + `BM=32, BN=32, BK=64` 4-SG 2M x 2K-split (`16 SGs/core` for R=17..32!).
//     2) Lossless `P12` 4-SG Redesign:
//        - `k32_4sg`: `BN=32, BK=32, LD=40` (`5 KiB` DB `Ws` -> 6 TGs/core = 24 SGs/core!),
//          EXACTLY 1 `P12FastRow`/thread (4x fewer VGPRs, zero spilling!).
//        - `k64_4sg`: `BN=32, BK=64, LD=64` (`8 KiB` DB `Ws` -> 4 TGs/core = 16 SGs/core!),
//          2 `P12FastRow`/thread (64B coalesced `planeA`, 4K/2M2K/4M split across R=5..64!).
// ============================================================================
template <uint WMODE, typename OutT>
inline void nax_dense_m64_bn32_tile(device const ushort* X,
                                    device const uchar*  W,
                                    device const uchar*  S_bytes,
                                    device const float*  amax_or_scales,
                                    device OutT*         Y,
                                    threadgroup bfloat*  Ws,
                                    uint M, uint seg_N, uint K,
                                    uint wrow_off, uint m0, uint n0,
                                    uint scale_mode, uint sub_idx, float outer_denom,
                                    uint tid, uint sg, uint lane) {
    constexpr uint BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint sr        = sg * 16u;
    const bool active_sg = (m0 + sr < M);
    const uint sg_rows   = active_sg ? min(16u, M - (m0 + sr)) : 0u;
    const short2 sc      = nax_frag16_coord(lane);

    const uint  r0_loc = active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u;
    const uint  r1_loc = active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u;
    const ulong x_off0 = ulong(m0 + sr + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + sr + r1_loc) * K + uint(sc.x);

    // 128 threads = 32 rows x 4 K-blocks of 16 elements (1 blk16 / thread, 32B/64B coalesced!)
    const uint  br    = tid >> 2;
    const uint  qk    = tid & 3u;
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < seg_N);
    const ulong gr    = ulong(wrow_off) + ulong(min(wcol, seg_N - 1u));
    const uint  b_off = br * LD + qk * 16u;

    device const uchar* wp_row = (WMODE == NAX_W_NVFP4) ? (W + gr * (K >> 1) + qk * 8u)
                                                        : (W + gr * K + qk * 16u);
    device const uchar* sp_row = (WMODE == NAX_W_NVFP4) ? (S_bytes + gr * (K >> 4) + qk) : nullptr;
    const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);

    auto fetch_b = [&](uint kb, thread uint4& raw_f, thread uint2& raw_n, thread uint& sc1) {
        if (!w_ok) return;
        if constexpr (WMODE == NAX_W_NVFP4) {
            device const uchar* wp = wp_row + kb * 32u;
            raw_n = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            sc1   = uint(sp_row[kb * 4u]);
        } else {
            device const uchar* wp = wp_row + kb * 64u;
            if (w_a16) {
                raw_f = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw_f = uint4(a.x, a.y, b.x, b.y);
            }
        }
    };
    auto decode_b = [&](uint4 raw_f, uint2 raw_n, uint sc1, threadgroup bfloat* Ws_buf) {
        threadgroup bfloat* dp = Ws_buf + b_off;
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) {
                nv_decode_block16_to_bf16(raw_n, sc1, dp);
            } else {
                fp8_decode_block16_to_bf16(raw_f, dp);
            }
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        }
    };

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint4 rf_c = uint4(0u), rf_n = uint4(0u);
    uint2 rn_c = uint2(0u), rn_n = uint2(0u);
    uint  sc_c = 0u,        sc_n = 0u;
    fetch_b(0u, rf_c, rn_c, sc_c);
    decode_b(rf_c, rn_c, sc_c, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, rf_n, rn_n, sc_n);

        if (active_sg) {
            const threadgroup bfloat* wb_base = Ws + (kb & 1u) * B_STRIDE;
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint k_off = kh * 32u;
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32<LD>(wb_base + k_off, sc, B0, B1);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + k_off;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + k_off;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
        }

        if (more) {
            decode_b(rf_n, rn_n, sc_n, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!active_sg) return;

    const float gs_scalar = (WMODE == NAX_W_NVFP4)
        ? ((scale_mode == 2u) ? 1.0f : nv_global_scale(amax_or_scales[(scale_mode == 1u) ? sub_idx : 0u], outer_denom))
        : ((scale_mode != 0u) ? 256.0f : (amax_or_scales[0] * 256.0f));
    const bool per_col_scale = (WMODE == NAX_W_NVFP4) ? (scale_mode == 2u) : (scale_mode != 0u);
    const vec<float, 8> Dpair[2] = {D0, D1};
    constexpr ulong kAlignMask = is_same_v<OutT, float> ? 15ul : 7ul;

    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint col_base = n0 + q * 16u + uint(sc.x);
        if (col_base >= seg_N) continue;
        float sc4[4];
        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < 4u; ++c) {
            const uint cc = min(col_base + c, seg_N - 1u);
            if (per_col_scale) {
                const uint gr_c = wrow_off + cc;
                sc4[c] = (WMODE == NAX_W_NVFP4)
                    ? nv_global_scale(amax_or_scales[gr_c], outer_denom)
                    : (amax_or_scales[gr_c] * 256.0f);
            } else {
                sc4[c] = gs_scalar;
            }
        }
        const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u) && ((ulong(Y) & kAlignMask) == 0ul);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = h * 8u + uint(sc.y);
            if (r_loc < sg_rows) {
                const ulong y_idx = ulong(m0 + sr + r_loc) * seg_N + col_base;
                if constexpr (is_same_v<OutT, float>) {
                    device float* yp = Y + y_idx;
                    if (full4) {
                        vec<float, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = Dpair[q][short(h * 4u) + c] * sc4[c];
                        *(device vec<float, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = Dpair[q][short(h * 4u) + short(c)] * sc4[c];
                    }
                } else {
                    device bfloat* yp = ((device bfloat*)Y) + y_idx;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c] * sc4[c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)] * sc4[c]);
                    }
                }
            }
        }
    }
}

template <uint WMODE, typename OutT>
inline void nax_dense_m32_bn32_4sg_tile(device const ushort* X,
                                        device const uchar*  W,
                                        device const uchar*  S_bytes,
                                        device const float*  amax_or_scales,
                                        device OutT*         Y,
                                        threadgroup bfloat*  Ws,
                                        uint M, uint seg_N, uint K,
                                        uint wrow_off, uint m0, uint n0,
                                        uint scale_mode, uint sub_idx, float outer_denom,
                                        uint tid, uint sg, uint lane) {
    constexpr uint BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint sg_m      = sg >> 1;
    const uint sg_k      = sg & 1u;
    const uint sr        = sg_m * 16u;
    const uint sg_k_off  = sg_k * 32u;
    const bool active_sg = (m0 + sr < M);
    const uint sg_rows   = active_sg ? min(16u, M - (m0 + sr)) : 0u;
    const short2 sc      = nax_frag16_coord(lane);

    const uint  r0_loc = active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u;
    const uint  r1_loc = active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u;
    const ulong x_off0 = ulong(m0 + sr + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + sr + r1_loc) * K + uint(sc.x);

    const uint  br    = tid >> 2;
    const uint  qk    = tid & 3u;
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < seg_N);
    const ulong gr    = ulong(wrow_off) + ulong(min(wcol, seg_N - 1u));
    const uint  b_off = br * LD + qk * 16u;

    device const uchar* wp_row = (WMODE == NAX_W_NVFP4) ? (W + gr * (K >> 1) + qk * 8u)
                                                        : (W + gr * K + qk * 16u);
    device const uchar* sp_row = (WMODE == NAX_W_NVFP4) ? (S_bytes + gr * (K >> 4) + qk) : nullptr;
    const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);

    auto fetch_b = [&](uint kb, thread uint4& raw_f, thread uint2& raw_n, thread uint& sc1) {
        if (!w_ok) return;
        if constexpr (WMODE == NAX_W_NVFP4) {
            device const uchar* wp = wp_row + kb * 32u;
            raw_n = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            sc1   = uint(sp_row[kb * 4u]);
        } else {
            device const uchar* wp = wp_row + kb * 64u;
            if (w_a16) {
                raw_f = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw_f = uint4(a.x, a.y, b.x, b.y);
            }
        }
    };
    auto decode_b = [&](uint4 raw_f, uint2 raw_n, uint sc1, threadgroup bfloat* Ws_buf) {
        threadgroup bfloat* dp = Ws_buf + b_off;
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) nv_decode_block16_to_bf16(raw_n, sc1, dp);
            else                                fp8_decode_block16_to_bf16(raw_f, dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        }
    };

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint4 rf_c = uint4(0u), rf_n = uint4(0u);
    uint2 rn_c = uint2(0u), rn_n = uint2(0u);
    uint  sc_c = 0u,        sc_n = 0u;
    fetch_b(0u, rf_c, rn_c, sc_c);
    decode_b(rf_c, rn_c, sc_c, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, rf_n, rn_n, sc_n);

        if (active_sg) {
            const threadgroup bfloat* wb = Ws + (kb & 1u) * B_STRIDE + sg_k_off;
            vec<bfloat, 8> B0[2], B1[2];
            nax_load_b16x32<LD>(wb, sc, B0, B1);
            const uint k_base = kb * BK + sg_k_off;
            const device bfloat* xp0 = x_bf + x_off0 + k_base;
            const device bfloat* xp1 = x_bf + x_off1 + k_base;
            const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
            const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
            const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
            const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
            vec<bfloat, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) {
                A0[c] = a00[c]; A0[4 + c] = a10[c];
                A1[c] = a01[c]; A1[4 + c] = a11[c];
            }
            nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
            nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
        }

        if (more) {
            decode_b(rf_n, rn_n, sc_n, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2-way K-reduce via reused Ws (4,096 B <= 8,192 B)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_buf = (threadgroup float*)Ws;
    if (sg_k == 1u && active_sg) {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            red_buf[roff + uint(j)]      = D0[j];
            red_buf[roff + 8u + uint(j)] = D1[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k != 0u || !active_sg) return;
    {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            D0[j] += red_buf[roff + uint(j)];
            D1[j] += red_buf[roff + 8u + uint(j)];
        }
    }

    const float gs_scalar = (WMODE == NAX_W_NVFP4)
        ? ((scale_mode == 2u) ? 1.0f : nv_global_scale(amax_or_scales[(scale_mode == 1u) ? sub_idx : 0u], outer_denom))
        : ((scale_mode != 0u) ? 256.0f : (amax_or_scales[0] * 256.0f));
    const bool per_col_scale = (WMODE == NAX_W_NVFP4) ? (scale_mode == 2u) : (scale_mode != 0u);
    const vec<float, 8> Dpair[2] = {D0, D1};
    constexpr ulong kAlignMask = is_same_v<OutT, float> ? 15ul : 7ul;

    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint col_base = n0 + q * 16u + uint(sc.x);
        if (col_base >= seg_N) continue;
        float sc4[4];
        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < 4u; ++c) {
            const uint cc = min(col_base + c, seg_N - 1u);
            if (per_col_scale) {
                const uint gr_c = wrow_off + cc;
                sc4[c] = (WMODE == NAX_W_NVFP4)
                    ? nv_global_scale(amax_or_scales[gr_c], outer_denom)
                    : (amax_or_scales[gr_c] * 256.0f);
            } else {
                sc4[c] = gs_scalar;
            }
        }
        const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u) && ((ulong(Y) & kAlignMask) == 0ul);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = h * 8u + uint(sc.y);
            if (r_loc < sg_rows) {
                const ulong y_idx = ulong(m0 + sr + r_loc) * seg_N + col_base;
                if constexpr (is_same_v<OutT, float>) {
                    device float* yp = Y + y_idx;
                    if (full4) {
                        vec<float, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = Dpair[q][short(h * 4u) + c] * sc4[c];
                        *(device vec<float, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = Dpair[q][short(h * 4u) + short(c)] * sc4[c];
                    }
                } else {
                    device bfloat* yp = ((device bfloat*)Y) + y_idx;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c] * sc4[c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)] * sc4[c]);
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_DENSE_BN32_4SG(NAME, TILE_FN, BM, WMODE, OUT_T)                               \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)G;                                                                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * uint(BM), n0 = tg.x * 32u;                                            \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    TILE_FN<WMODE, OUT_T>(X, W, S_b, amax_s, Y, Ws,                                              \
                          p.m, p.n, p.k, 0u, m0, n0,                                             \
                          smode, 0u, p.outer_denom, tid, sg, lane);                              \
}

DEFINE_NAX_DENSE_BN32_4SG(nax_gemm_nvfp4_bf16_m64_bn32, nax_dense_m64_bn32_tile,     64, NAX_W_NVFP4,      ushort)
DEFINE_NAX_DENSE_BN32_4SG(nax_gemm_nvfp4_f32_m64_bn32,  nax_dense_m64_bn32_tile,     64, NAX_W_NVFP4,      float)
DEFINE_NAX_DENSE_BN32_4SG(nax_gemm_fp8_bf16_m64_bn32,   nax_dense_m64_bn32_tile,     64, NAX_W_FP8_PERROW, ushort)
DEFINE_NAX_DENSE_BN32_4SG(nax_gemm_fp8_f32_m64_bn32,    nax_dense_m64_bn32_tile,     64, NAX_W_FP8_PERROW, float)
DEFINE_NAX_DENSE_BN32_4SG(nax_gemm_nvfp4_bf16_m32_4sg,  nax_dense_m32_bn32_4sg_tile, 32, NAX_W_NVFP4,      ushort)
DEFINE_NAX_DENSE_BN32_4SG(nax_gemm_fp8_bf16_m32_4sg,    nax_dense_m32_bn32_4sg_tile, 32, NAX_W_FP8_PERROW, ushort)

#define DEFINE_NAX_INPROJ_MAIN_BN32_4SG(NAME, TILE_FN, BM, WMODE)                                \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_gate [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 constant NaxInProjParams& p        [[buffer(10)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * uint(BM);                                                             \
    if (tg.x >= 256u || m0 >= p.m) return;                                                       \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 96u) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;        X_sel = x_q; Y_sel = out_q;    \
    } else if (tg.x < 192u) {                                                                    \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - 96u;  X_sel = x_q; Y_sel = out_gate; \
    } else if (tg.x < 224u) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - 192u; X_sel = x_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - 224u; X_sel = x_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? 1u : ((p.flags >> 5) & 3u);               \
    TILE_FN<WMODE, ushort>(X_sel, W, S_b, amax_s, Y_sel, Ws,                                     \
                           p.m, seg_n, p.k, wrow_off, m0, local_tx * 32u,                        \
                           smode, sub_idx, p.outer_denom, tid, sg, lane);                        \
}

DEFINE_NAX_INPROJ_MAIN_BN32_4SG(nax_inproj_main_nvfp4_m64_bn32, nax_dense_m64_bn32_tile,     64, NAX_W_NVFP4)
DEFINE_NAX_INPROJ_MAIN_BN32_4SG(nax_inproj_main_fp8_m64_bn32,   nax_dense_m64_bn32_tile,     64, NAX_W_FP8_PERROW)

// ---- Lossless P12 4-SG Lean Loaders (2 rows/thread BK=64 LD=64, 16 SGs/core!) ----

static inline void nax_p12_init2(device const uchar* W,
                                 device const uint*  aux,
                                 uint total_W_rows, uint seg_N, uint K,
                                 uint wrow_off, uint n0, uint rg,
                                 thread P12FastRow (&rows)[2]) {
    const uint k8 = K >> 3;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint br = rg * 2u + q;
        const bool ok = (n0 + br) < seg_N;
        rows[q].ok = ok;
        rows[q].esc_pos = 0u;
        if (ok) {
            const P12Row pr = p12_row(W, aux, total_W_rows, wrow_off + n0 + br, k8);
            rows[q].planeA = pr.planeA;
            rows[q].planeB = pr.planeB;
            rows[q].side   = pr.side;
            rows[q].bb     = pr.bb;
            rows[q].ns     = pr.ns;
        } else {
            rows[q].planeA = nullptr; rows[q].planeB = nullptr; rows[q].side = nullptr;
            rows[q].bb = 0u; rows[q].ns = 0u;
        }
    }
}

static inline void nax_p12_fetch2(const thread P12FastRow (&rows)[2], uint kb, uint rl,
                                  thread uint2 (&a)[2], thread uint (&b)[2]) {
    const uint c = kb * 8u + rl;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        if (rows[q].ok) {
            a[q] = rows[q].planeA[c];
            b[q] = rows[q].planeB[c];
        }
    }
}

static inline void nax_p12_decode2(thread P12FastRow (&rows)[2], uint kb, uint rl, uint rg,
                                   const thread uint2 (&a)[2], const thread uint (&b)[2],
                                   threadgroup bfloat* Ws_buf, uint LD) {
    const uint my_c = kb * 8u + rl;
    const uint k_hi = (kb + 1u) * 64u;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint br = rg * 2u + q;
        threadgroup uint4* dp = (threadgroup uint4*)(Ws_buf + br * LD + rl * 8u);
        if (rows[q].ok) {
            const uint2 av = a[q];
            const uint  bv = b[q];
            const uint  bb = rows[q].bb;
            const uint  q3 = ((av.x >> 11) & 0x000F000Fu)
                           | ((av.y >>  7) & 0x00F000F0u)
                           | ((bv   >>  3) & 0x07000700u)
                           | ((bv   <<  1) & 0x80008000u);
            uint4 v = uint4((av.x & 0x87FF87FFu) + bb,
                            (av.y & 0x87FF87FFu) + bb,
                            (bv   & 0x87FF87FFu) + bb,
                            q3 + bb);
            if (__builtin_expect(rows[q].esc_pos < rows[q].ns, 0)) {
                uint ep = rows[q].esc_pos;
                while (ep < rows[q].ns) {
                    const uint ent = rows[q].side[ep];
                    const uint col = ent >> 16;
                    if (col >= k_hi) break;
                    if ((col >> 3) == my_c) {
                        const uint j  = (col >> 1) & 3u;
                        const uint sh = (col & 1u) * 16u;
                        v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
                    }
                    ++ep;
                }
                rows[q].esc_pos = ep;
            }
            *dp = v;
        } else {
            *dp = uint4(0u);
        }
    }
}

template <typename OutT>
static inline void nax_p12_store_16x32(device OutT* Y, uint seg_N, uint m_base, uint n0,
                                       uint sg_rows, short2 sc,
                                       vec<float, 8> D0, vec<float, 8> D1) {
    const vec<float, 8> Dpair[2] = {D0, D1};
    constexpr ulong kAlignMask = is_same_v<OutT, float> ? 15ul : 7ul;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint col_base = n0 + q * 16u + uint(sc.x);
        if (col_base >= seg_N) continue;
        const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u) && ((ulong(Y) & kAlignMask) == 0ul);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = h * 8u + uint(sc.y);
            if (r_loc < sg_rows) {
                const ulong y_idx = ulong(m_base + r_loc) * seg_N + col_base;
                if constexpr (is_same_v<OutT, float>) {
                    device float* yp = Y + y_idx;
                    if (full4) {
                        vec<float, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = Dpair[q][short(h * 4u) + c];
                        *(device vec<float, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = Dpair[q][short(h * 4u) + short(c)];
                    }
                } else {
                    device bfloat* yp = ((device bfloat*)Y) + y_idx;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)]);
                    }
                }
            }
        }
    }
}

// 4-SG 2M x 2K-split `BM=32, BN=32, BK=64` (2 rows/thread, 16 SGs/core!)
template <typename OutT>
inline void nax_dense_p12_m32_k64_4sg_tile(device const ushort* X,
                                           device const uchar*  W,
                                           device const uint*   p12_aux,
                                           device OutT*         Y,
                                           threadgroup bfloat*  Ws,
                                           uint M, uint seg_N, uint K, uint total_W_rows,
                                           uint wrow_off, uint m0, uint n0,
                                           uint tid, uint sg, uint lane) {
    constexpr uint BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint sg_m      = sg >> 1;
    const uint sg_k      = sg & 1u;
    const uint sr        = sg_m * 16u;
    const uint sg_k_off  = sg_k * 32u;
    const bool active_sg = (m0 + sr < M);
    const uint sg_rows   = active_sg ? min(16u, M - (m0 + sr)) : 0u;
    const short2 sc      = nax_frag16_coord(lane);

    const uint  r0_loc = active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u;
    const uint  r1_loc = active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u;
    const ulong x_off0 = ulong(m0 + sr + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + sr + r1_loc) * K + uint(sc.x);

    const uint rl = tid & 7u;
    const uint rg = tid >> 3;
    P12FastRow p12r[2];
    nax_p12_init2(W, p12_aux, total_W_rows, seg_N, K, wrow_off, n0, rg, p12r);

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint2 a_c[2], a_n[2];
    uint  b_c[2], b_n[2];
    nax_p12_fetch2(p12r, 0u, rl, a_c, b_c);
    nax_p12_decode2(p12r, 0u, rl, rg, a_c, b_c, Ws, LD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) nax_p12_fetch2(p12r, kb + 1u, rl, a_n, b_n);

        if (active_sg) {
            vec<bfloat, 8> B0[2], B1[2];
            nax_load_b16x32<LD>(Ws + (kb & 1u) * B_STRIDE + sg_k_off, sc, B0, B1);
            const uint k_base = kb * BK + sg_k_off;
            const device bfloat* xp0 = x_bf + x_off0 + k_base;
            const device bfloat* xp1 = x_bf + x_off1 + k_base;
            const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
            const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
            const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
            const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
            vec<bfloat, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) {
                A0[c] = a00[c]; A0[4 + c] = a10[c];
                A1[c] = a01[c]; A1[4 + c] = a11[c];
            }
            nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
            nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
        }

        if (more) {
            nax_p12_decode2(p12r, kb + 1u, rl, rg, a_n, b_n, Ws + ((kb + 1u) & 1u) * B_STRIDE, LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_buf = (threadgroup float*)Ws;
    if (sg_k == 1u && active_sg) {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            red_buf[roff + uint(j)]      = D0[j];
            red_buf[roff + 8u + uint(j)] = D1[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k == 0u && active_sg) {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            D0[j] += red_buf[roff + uint(j)];
            D1[j] += red_buf[roff + 8u + uint(j)];
        }
        nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
    }
}

// 4-SG M-split `BM=64, BN=32, BK=64` (2 rows/thread, 0 K-reduce, 1x weight read across R=33..64!)
template <typename OutT>
inline void nax_dense_p12_m64_k64_4sg_tile(device const ushort* X,
                                           device const uchar*  W,
                                           device const uint*   p12_aux,
                                           device OutT*         Y,
                                           threadgroup bfloat*  Ws,
                                           uint M, uint seg_N, uint K, uint total_W_rows,
                                           uint wrow_off, uint m0, uint n0,
                                           uint tid, uint sg, uint lane) {
    constexpr uint BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint sr        = sg * 16u;
    const bool active_sg = (m0 + sr < M);
    const uint sg_rows   = active_sg ? min(16u, M - (m0 + sr)) : 0u;
    const short2 sc      = nax_frag16_coord(lane);

    const uint  r0_loc = active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u;
    const uint  r1_loc = active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u;
    const ulong x_off0 = ulong(m0 + sr + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + sr + r1_loc) * K + uint(sc.x);

    const uint rl = tid & 7u;
    const uint rg = tid >> 3;
    P12FastRow p12r[2];
    nax_p12_init2(W, p12_aux, total_W_rows, seg_N, K, wrow_off, n0, rg, p12r);

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint2 a_c[2], a_n[2];
    uint  b_c[2], b_n[2];
    nax_p12_fetch2(p12r, 0u, rl, a_c, b_c);
    nax_p12_decode2(p12r, 0u, rl, rg, a_c, b_c, Ws, LD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) nax_p12_fetch2(p12r, kb + 1u, rl, a_n, b_n);

        if (active_sg) {
            const threadgroup bfloat* wb_base = Ws + (kb & 1u) * B_STRIDE;
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint k_off = kh * 32u;
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32<LD>(wb_base + k_off, sc, B0, B1);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + k_off;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + k_off;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
        }

        if (more) {
            nax_p12_decode2(p12r, kb + 1u, rl, rg, a_n, b_n, Ws + ((kb + 1u) & 1u) * B_STRIDE, LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (active_sg) nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
}

#define DEFINE_NAX_P12_DENSE_4SG(NAME, TILE_FN, BM, LD_WS, OUT_T)                                \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)amax_s; (void)G;                                                                       \
    alignas(16) threadgroup bfloat Ws[2u * 32u * uint(LD_WS)];                                   \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), 32u, p.swz_log);                  \
    const uint m0 = stg.y * uint(BM), n0 = stg.x * 32u;                                          \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    TILE_FN(X, W, (device const uint*)S_b, Y, Ws,                                                \
            p.m, p.n, p.k, p.n, 0u, m0, n0, tid, sg, lane);                                      \
}

DEFINE_NAX_P12_DENSE_4SG(nax_gemm_p12_bf16_m32_4sg,     nax_dense_p12_m32_k64_4sg_tile<ushort>,  32, 64, ushort)
DEFINE_NAX_P12_DENSE_4SG(nax_gemm_p12_f32_m32_4sg,      nax_dense_p12_m32_k64_4sg_tile<float>,   32, 64, float)
DEFINE_NAX_P12_DENSE_4SG(nax_gemm_p12_bf16_m64_4sg,     nax_dense_p12_m64_k64_4sg_tile<ushort>,  64, 64, ushort)
DEFINE_NAX_P12_DENSE_4SG(nax_gemm_p12_f32_m64_4sg,      nax_dense_p12_m64_k64_4sg_tile<float>,   64, 64, float)

#define DEFINE_NAX_INPROJ_UNI_P12_4SG(NAME, BM, LD_WS, CALL_EXPR)                                \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       scales   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_r    [[buffer(7)]],                               \
                 device ushort*            out_gate [[buffer(8)]],                               \
                 device ushort*            out_sink [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 device ushort*            out_kt   [[buffer(12)]],                              \
                 device ushort*            out_vt   [[buffer(13)]],                              \
                 constant NaxInProjParams& p        [[buffer(14)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)scales;                                                                                \
    alignas(16) threadgroup bfloat Ws[2u * 32u * uint(LD_WS)];                                   \
    constexpr uint T_Q = 96u, T_R = 108u, T_G = 204u, T_S = 205u, T_K = 237u, T_V = 269u;        \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? 271u : 269u;                                                  \
    const uint2 stg = nax_swizzle_tile(tg, p.m, max_tx * 32u, uint(BM), 32u, p.pad[1]);          \
    const uint m0      = stg.y * uint(BM);                                                       \
    if (stg.x >= max_tx || m0 >= p.m) return;                                                    \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (stg.x < T_Q) {                                                                           \
        wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; Y_sel = out_q;     \
    } else if (stg.x < T_R) {                                                                    \
        wrow_off = 3072u; seg_n = 384u;  local_tx = stg.x - T_Q; X_sel = x_q; Y_sel = out_r;     \
    } else if (stg.x < T_G) {                                                                    \
        wrow_off = 3456u; seg_n = 3072u; local_tx = stg.x - T_R; X_sel = x_q; Y_sel = out_gate;  \
    } else if (stg.x < T_S) {                                                                    \
        wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; Y_sel = out_sink;  \
    } else if (stg.x < T_K) {                                                                    \
        wrow_off = 6552u; seg_n = 1024u; local_tx = stg.x - T_S; X_sel = x_k; Y_sel = out_k;     \
    } else if (stg.x < T_V) {                                                                    \
        wrow_off = 7576u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; Y_sel = out_v;     \
    } else if (is_full && stg.x == T_V) {                                                        \
        wrow_off = 8600u; seg_n = 32u;   local_tx = 0u;          X_sel = x_k; Y_sel = out_kt;    \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; Y_sel = out_vt;    \
    }                                                                                            \
    CALL_EXPR;                                                                                   \
}

DEFINE_NAX_INPROJ_UNI_P12_4SG(nax_inproj_unified_p12_m64_4sg, 64, 64,
    nax_dense_p12_m64_k64_4sg_tile<ushort>(X_sel, W, (device const uint*)S_b, Y_sel, Ws, p.m, seg_n, p.k, p.total_out_rows, wrow_off, m0, local_tx * 32u, tid, sg, lane))


// ============================================================================
// 9. v0.7.0 High-Throughput Bank-Conflict-Free (`LD = BK + 8`) NVFP4_G16 Dense NAX Kernels
//    - Zero TG bank conflicts (`LD = 40` BK=32 10.2 KiB DB, `LD = 56` BK=48 14.3 KiB DB, `LD = 72` BK=64 9.2 KiB SB / 18.4 KiB DB)
//    - Software-pipelined `fetch_b(kb+1) -> op.run -> decode_b` + L2 `nax_swizzle_tile`
// ============================================================================
template <int BM, int BN, int BK, int NSG, bool SINGLE_BUF, bool USE_HALF, typename OutT>
inline void nax_nvfp4_dense_bcf_tile(device const ushort* X_raw,
                                     device const float*  x_scales,
                                     device const uchar*  W,
                                     device const uchar*  S_bytes,
                                     device const float*  amax_s,
                                     device OutT*         Y,
                                     threadgroup ushort*  Ws_raw,
                                     uint M, uint seg_N, uint K,
                                     uint wrow_off, uint m0, uint n0,
                                     uint scale_mode, uint sub_idx, float outer_denom,
                                     uint tid, uint sg) {
    using InT = conditional_t<USE_HALF, half, bfloat>;
    constexpr uint LD       = uint(BK) + 8u; // 40 (BK=32, 10.2 KiB DB=3 TGs), 56 (BK=48, 14.3 KiB DB=2 TGs), 72 (BK=64, 9.2 KiB SB=3 TGs!)
    constexpr uint B_STRIDE = SINGLE_BUF ? 0u : (uint(BN) * LD);
    constexpr int  MAT_M    = 32;
    constexpr int  MAT_N    = 32;

    const uint rows_m = min(uint(BM), M - m0);
    const uint cols_n = min(uint(BN), seg_N - n0);
    if (rows_m == 0u || cols_n == 0u) return;

    const uint sr        = (sg >> 1) * 32u;
    const uint sc        = (sg & 1u) * 32u;
    const bool active_sg = (sr < rows_m) && (sc < cols_n);
    const bool stat_a    = active_sg && (m0 + sr + uint(MAT_M) <= M) && ((K % uint(BK)) == 0u);

    uint br, qk;
    if constexpr (BK == 64) {
        br = tid >> 2;
        qk = tid & 3u;
    } else if constexpr (BK == 48) {
        br = tid / 3u;
        qk = tid % 3u;
    } else {
        br = tid >> 1;
        qk = tid & 1u;
    }
    const uint  wcol   = n0 + br;
    const bool  w_ok   = (wcol < seg_N);
    const ulong gr     = ulong(wrow_off) + ulong(min(wcol, seg_N - 1u));
    device const uchar* wp_row = W       + gr * (K >> 1) + qk * 8u;
    device const uchar* sp_row = S_bytes + gr * (K >> 4) + qk;
    const bool  w_a8   = ((ulong(wp_row) & 7ul) == 0ul);
    const uint  b_off  = br * LD + qk * 16u;

    threadgroup InT* Ws = (threadgroup InT*)Ws_raw;

    auto fetch_b = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
        if (w_ok) {
            device const uchar* wp = wp_row + kb * (uint(BK) >> 1);
            raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            sc1  = uint(sp_row[kb * (uint(BK) >> 4)]);
        }
    };
    auto decode_b = [&](uint2 raw2, uint sc1, threadgroup InT* Ws_buf) {
        threadgroup InT* dp = Ws_buf + b_off;
        if (w_ok) {
            if constexpr (USE_HALF) nv_decode_block16_to_half_v2(raw2, sc1, dp);
            else                    nv_decode_block16_to_bf16(raw2, sc1, dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u);
            zp[1] = uint4(0u);
        }
    };

    array<int, 2> stA = {1, int(K)};
    array<int, 2> stB = {1, int(LD)};
    tensor<device InT, dextents<int, 2>, tensor_inline> tA_all(
        const_cast<device InT*>((device const InT*)X_raw), dextents<int, 2>(int(K), int(M)), stA);
    tensor<device InT, dextents<int, 2>, tensor_inline> tA_tile(
        const_cast<device InT*>((device const InT*)X_raw) + ulong(m0) * K, dextents<int, 2>(int(K), int(rows_m)), stA);

    constexpr auto desc = matmul2d_descriptor(MAT_M, MAT_N, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, BK, MAT_N>;
    using ten_b = tensor<threadgroup InT, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<BK, MAT_M>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
    uint  sc_cur  = 0u,        sc_nxt  = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    decode_b(raw_cur, sc_cur, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / uint(BK);
    if (stat_a) {
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            ten_b tB(Ws + (SINGLE_BUF ? 0u : ((kb & 1u) * B_STRIDE)) + sc * LD, ext_b(), stB);
            auto sA = tA_all.template slice<BK, MAT_M>(int(kb * uint(BK)), int(m0 + sr));
            op.run(sA, tB, ct);
            if (more) {
                if constexpr (SINGLE_BUF) threadgroup_barrier(mem_flags::mem_threadgroup);
                decode_b(raw_nxt, sc_nxt, Ws + (SINGLE_BUF ? 0u : (((kb + 1u) & 1u) * B_STRIDE)));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (active_sg) {
                ten_b tB(Ws + (SINGLE_BUF ? 0u : ((kb & 1u) * B_STRIDE)) + sc * LD, ext_b(), stB);
                auto sA = tA_tile.slice(int(kb * uint(BK)), int(sr));
                op.run(sA, tB, ct);
            }
            if (more) {
                if constexpr (SINGLE_BUF) threadgroup_barrier(mem_flags::mem_threadgroup);
                decode_b(raw_nxt, sc_nxt, Ws + (SINGLE_BUF ? 0u : (((kb + 1u) & 1u) * B_STRIDE)));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const bool  per_row_amax = (scale_mode == 2u);
    const float mul_half     = USE_HALF ? 256.0f : 1.0f;
    const float gs_uni       = (scale_mode == 3u) ? 1.0f
                             : (per_row_amax ? 1.0f : (nv_global_scale(amax_s[(scale_mode == 1u) ? sub_idx : 0u], outer_denom) * mul_half));
    threadgroup float* s_xs  = (threadgroup float*)Ws_raw;
    threadgroup float* s_ws  = s_xs + uint(BM);
    if constexpr (USE_HALF) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows_m) s_xs[tid] = (x_scales != nullptr) ? x_scales[m0 + tid] : 1.0f;
        if (per_row_amax && tid < cols_n) s_ws[tid] = nv_global_scale(amax_s[wrow_off + n0 + tid], outer_denom) * 256.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (per_row_amax) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < cols_n) s_ws[tid] = nv_global_scale(amax_s[wrow_off + n0 + tid], outer_denom);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;

    using OutMtl = conditional_t<is_same_v<OutT, ushort>, bfloat, float>;
    array<int, 2> stC = {1, int(seg_N)};
    const uint sg_rows = min(uint(MAT_M), rows_m - sr);
    const uint sg_cols = min(uint(MAT_N), cols_n - sc);
    const bool full_c  = (sg_rows == uint(MAT_M)) && (sg_cols == uint(MAT_N));
    tensor<device OutMtl, dextents<int, 2>, tensor_inline> tC(
        (device OutMtl*)Y + ulong(m0 + sr) * seg_N + (n0 + sc),
        dextents<int, 2>(int(sg_cols), int(sg_rows)), stC);

    if constexpr (is_same_v<OutT, float>) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                if constexpr (!USE_HALF) {
                    if (!per_row_amax) {
                        ct[i] *= gs_uni;
                        continue;
                    }
                }
                const auto coords = ct.get_multidimensional_index(i);
                const uint c_loc  = sc + uint(coords[0]);
                const uint r_loc  = sr + uint(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    const float ws = per_row_amax ? s_ws[c_loc] : gs_uni;
                    if constexpr (USE_HALF) ct[i] = (ct[i] * ws) * s_xs[r_loc];
                    else                    ct[i] = ct[i] * ws;
                }
            }
        }
        if (full_c) {
            auto sC = tC.template slice<MAT_N, MAT_M>(0, 0);
            ct.store(sC);
        } else {
            ct.store(tC);
        }
    } else {
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                if constexpr (!USE_HALF) {
                    if (!per_row_amax) {
                        cb[i] = bfloat(ct[i] * gs_uni);
                        continue;
                    }
                }
                const auto coords = ct.get_multidimensional_index(i);
                const uint c_loc  = sc + uint(coords[0]);
                const uint r_loc  = sr + uint(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    const float ws = per_row_amax ? s_ws[c_loc] : gs_uni;
                    if constexpr (USE_HALF) cb[i] = bfloat((ct[i] * ws) * s_xs[r_loc]);
                    else                    cb[i] = bfloat(ct[i] * ws);
                } else {
                    cb[i] = bfloat(0.0f);
                }
            }
        }
        if (full_c) {
            auto sC = tC.template slice<MAT_N, MAT_M>(0, 0);
            cb.store(sC);
        } else {
            cb.store(tC);
        }
    }
}

#define DEFINE_NAX_NVFP4_DENSE_BCF(NAME, BM, BN, BK, NSG, SINGLE_BUF, USE_HALF, OUT_T)           \
kernel void NAME(device const uchar*     W        [[buffer(0)]],                                 \
                 device const uchar*     S_b      [[buffer(1)]],                                 \
                 device const float*     amax_s   [[buffer(2)]],                                 \
                 device const ushort*    X        [[buffer(3)]],                                 \
                 device const float*     x_scales [[buffer(4)]],                                 \
                 device OUT_T*           Y        [[buffer(5)]],                                 \
                 constant NaxGemmParams& p        [[buffer(6)]],                                 \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    alignas(16) threadgroup ushort Ws[(SINGLE_BUF ? 1u : 2u) * uint(BN) * (uint(BK) + 8u)];      \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), uint(BN), p.swz_log);             \
    const uint m0 = stg.y * uint(BM), n0 = stg.x * uint(BN);                                     \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = (p.flags & 4u) ? 2u : 0u;                                                 \
    nax_nvfp4_dense_bcf_tile<BM, BN, BK, NSG, SINGLE_BUF, USE_HALF, OUT_T>(                      \
        X, x_scales, W, S_b, amax_s, Y, Ws, p.m, p.n, p.k, 0u, m0, n0,                           \
        smode, 0u, p.outer_denom, tid, sg);                                                      \
}

DEFINE_NAX_NVFP4_DENSE_BCF(nax_gemm_nvfp4_pipe_bf_64x64k32,      64, 64, 32, 4, false, false, ushort)
DEFINE_NAX_NVFP4_DENSE_BCF(nax_gemm_nvfp4_pipe_f32_64x64k32,     64, 64, 32, 4, false, false, float)

#define DEFINE_NAX_INPROJ_MAIN_NVFP4_BCF(NAME, BM, BN, BK, NSG, SINGLE_BUF, USE_HALF)            \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device const float*       s_q      [[buffer(6)]],                               \
                 device const float*       s_k      [[buffer(7)]],                               \
                 device const float*       s_v      [[buffer(8)]],                               \
                 device ushort*            out_q    [[buffer(9)]],                               \
                 device ushort*            out_gate [[buffer(10)]],                              \
                 device ushort*            out_k    [[buffer(11)]],                              \
                 device ushort*            out_v    [[buffer(12)]],                              \
                 constant NaxInProjParams& p        [[buffer(13)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    alignas(16) threadgroup ushort Ws[(SINGLE_BUF ? 1u : 2u) * uint(BN) * (uint(BK) + 8u)];      \
    constexpr uint T_Q = 3072u / uint(BN);                                                       \
    constexpr uint T_G = 2u * T_Q;                                                               \
    constexpr uint T_K = T_G + 1024u / uint(BN);                                                 \
    constexpr uint T_ALL = T_K + 1024u / uint(BN);                                               \
    const uint m0 = tg.y * uint(BM);                                                             \
    if (tg.x >= T_ALL || m0 >= p.m) return;                                                      \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device const float* S_sel; device ushort* Y_sel;                 \
    if (tg.x < T_Q) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;       X_sel = x_q; S_sel = s_q; Y_sel = out_q;    \
    } else if (tg.x < T_G) {                                                                     \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - T_Q; X_sel = x_q; S_sel = s_q; Y_sel = out_gate; \
    } else if (tg.x < T_K) {                                                                     \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - T_G; X_sel = x_k; S_sel = s_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - T_K; X_sel = x_v; S_sel = s_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = (p.flags >> 5) & 3u;                                                      \
    nax_nvfp4_dense_bcf_tile<BM, BN, BK, NSG, SINGLE_BUF, USE_HALF, ushort>(                     \
        X_sel, S_sel, W, S_b, amax_s, Y_sel, Ws, p.m, seg_n, p.k,                                \
        wrow_off, m0, local_tx * uint(BN), smode, sub_idx, p.outer_denom, tid, sg);              \
}

DEFINE_NAX_INPROJ_MAIN_NVFP4_BCF(nax_inproj_main_nvfp4_pipe_bf_64x64k32,     64, 64, 32, 4, false, false)

#define DEFINE_NAX_INPROJ_UNI_NVFP4_BCF(NAME, BM, BN, BK, NSG, SINGLE_BUF, USE_HALF)             \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device const float*       s_q      [[buffer(6)]],                               \
                 device const float*       s_k      [[buffer(7)]],                               \
                 device const float*       s_v      [[buffer(8)]],                               \
                 device ushort*            out_q    [[buffer(9)]],                               \
                 device ushort*            out_r    [[buffer(10)]],                              \
                 device ushort*            out_gate [[buffer(11)]],                              \
                 device ushort*            out_sink [[buffer(12)]],                              \
                 device ushort*            out_k    [[buffer(13)]],                              \
                 device ushort*            out_v    [[buffer(14)]],                              \
                 device ushort*            out_kt   [[buffer(15)]],                              \
                 device ushort*            out_vt   [[buffer(16)]],                              \
                 constant NaxInProjParams& p        [[buffer(17)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    alignas(16) threadgroup ushort Ws[(SINGLE_BUF ? 1u : 2u) * uint(BN) * (uint(BK) + 8u)];      \
    constexpr uint T_Q  = 3072u / uint(BN);                                                      \
    constexpr uint T_R  = T_Q + (384u + uint(BN) - 1u) / uint(BN);                               \
    constexpr uint T_G  = T_R + 3072u / uint(BN);                                                \
    constexpr uint T_S  = T_G + 1u;                                                              \
    constexpr uint T_K  = T_S + 1024u / uint(BN);                                                \
    constexpr uint T_V  = T_K + 1024u / uint(BN);                                                \
    const bool is_full  = (p.flags & 1u) != 0u;                                                  \
    const uint max_tx   = is_full ? (T_V + 2u) : T_V;                                            \
    const uint swz      = (p.pad[1] != 0u) ? (p.pad[1] & 7u) : ((p.m >= 256u) ? 3u : 0u);                                               \
    const uint2 stg     = nax_swizzle_tile(tg, p.m, max_tx * uint(BN), uint(BM), uint(BN), swz); \
    const uint m0       = stg.y * uint(BM);                                                      \
    if (stg.x >= max_tx || m0 >= p.m) return;                                                    \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device const float* S_sel; device ushort* Y_sel;                 \
    if (stg.x < T_Q) {                                                                           \
        wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; S_sel = s_q; Y_sel = out_q;    \
    } else if (stg.x < T_R) {                                                                    \
        wrow_off = 3072u; seg_n = 384u;  local_tx = stg.x - T_Q; X_sel = x_q; S_sel = s_q; Y_sel = out_r;    \
    } else if (stg.x < T_G) {                                                                    \
        wrow_off = 3456u; seg_n = 3072u; local_tx = stg.x - T_R; X_sel = x_q; S_sel = s_q; Y_sel = out_gate; \
    } else if (stg.x < T_S) {                                                                    \
        wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; S_sel = s_q; Y_sel = out_sink; \
    } else if (stg.x < T_K) {                                                                    \
        wrow_off = 6552u; seg_n = 1024u; local_tx = stg.x - T_S; X_sel = x_k; S_sel = s_k; Y_sel = out_k;    \
    } else if (stg.x < T_V) {                                                                    \
        wrow_off = 7576u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; S_sel = s_v; Y_sel = out_v;    \
    } else if (is_full && stg.x == T_V) {                                                        \
        wrow_off = 8600u; seg_n = 32u;   local_tx = 0u;          X_sel = x_k; S_sel = s_k; Y_sel = out_kt;   \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; S_sel = s_v; Y_sel = out_vt;   \
    }                                                                                            \
    const uint smode = (p.flags >> 5) & 3u;                                                      \
    nax_nvfp4_dense_bcf_tile<BM, BN, BK, NSG, SINGLE_BUF, USE_HALF, ushort>(                     \
        X_sel, S_sel, W, S_b, amax_s, Y_sel, Ws, p.m, seg_n, p.k,                                \
        wrow_off, m0, local_tx * uint(BN), smode, 0u, p.outer_denom, tid, sg);                   \
}

DEFINE_NAX_INPROJ_UNI_NVFP4_BCF(nax_inproj_uni_nvfp4_pipe_bf_64x64k32,     64, 64, 32, 4, false, false)

// 9c. v0.7.0 Zero-TG `Dequant + Native dynamic_extent NAX` for NVFP4_G16 Dense (`wo_ud`, `in_proj`):
//     Dequantizes W_nvfp4 ONCE (2 blk16s = 32 weights / thread, uint4 16B load, 0-ULP exact -> BF16)
//     into `nax_x_buf_`, then runs 0-barrier, 0-TG-SRAM `execution_simdgroups<NSG>` `dynamic_extent` NAX!
static inline void nv_dequant_blk16_store_bf16(uint2 raw, uint s_byte, device uint4* dp) {
    if (__builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)) {
        dp[0] = uint4(0x7FC07FC0u);
        dp[1] = uint4(0x7FC07FC0u);
        return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * NV_FOLD;
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const uint v = w2[i];
        const float2 c0 = float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12))) * sf;
        const float2 c1 = float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8))) * sf;
        const float2 c2 = float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4))) * sf;
        const float2 c3 = float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)))       * sf;
        o[4 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
        o[4 * i + 1] = (as_type<uint>(c2.x) >> 16) | (as_type<uint>(c3.x) & 0xFFFF0000u);
        o[4 * i + 2] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
        o[4 * i + 3] = (as_type<uint>(c2.y) >> 16) | (as_type<uint>(c3.y) & 0xFFFF0000u);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

kernel void nax_dequant_nvfp4_to_bf16(device const uchar* W     [[buffer(0)]],
                                      device const uchar* S     [[buffer(1)]],
                                      device uint4*       W_out [[buffer(2)]],
                                      constant uint2&     p     [[buffer(3)]], // .x = total_blk16, .y = w_a16 (bit0=a8, bit1=a16, bit2=s_a2)
                                      uint gid [[thread_position_in_grid]]) {
    const uint b0 = gid * 2u;
    if (b0 >= p.x) return;
    if (b0 + 1u < p.x) {
        device const uchar* wp = W + ulong(b0) * 8ul;
        uint4 raw4;
        if ((p.y & 2u) != 0u) {
            raw4 = *(device const uint4*)wp;
        } else if ((p.y & 1u) != 0u) {
            const uint2 a = *(device const uint2*)wp;
            const uint2 b = *(device const uint2*)(wp + 8u);
            raw4 = uint4(a.x, a.y, b.x, b.y);
        } else {
            const uint2 a = uint2(*(device const packed_uint2*)wp);
            const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
            raw4 = uint4(a.x, a.y, b.x, b.y);
        }
        const uint sc2 = ((p.y & 4u) != 0u) ? uint(*(device const ushort*)(S + b0))
                                            : (uint(S[b0]) | (uint(S[b0 + 1u]) << 8));
        device uint4* dp = W_out + ulong(b0) * 2ul;
        nv_dequant_blk16_store_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
        nv_dequant_blk16_store_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 2ul);
    } else {
        device const uchar* wp = W + ulong(b0) * 8ul;
        const uint2 raw = ((p.y & 1u) != 0u) ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
        nv_dequant_blk16_store_bf16(raw, uint(S[b0]), W_out + ulong(b0) * 2ul);
    }
}

// 100% Bit-Exact Lossless `P12 -> BF16` streaming dequant (4 SGs/TG, 1 SG = 32 lanes per row -> 256B/128B/512B coalesced!):
// Enables zero-TG `128x64`/`128x128` native BF16 NAX (`~65+ TF/s`) on `p12` prefill (`T >= 256`)!
kernel void nax_dequant_p12_to_bf16(device const uchar* codes [[buffer(0)]],
                                    device const uint*  aux   [[buffer(1)]],
                                    device uint4*       W_out [[buffer(2)]],
                                    constant uint2&     dims  [[buffer(3)]], // .x = nrows, .y = K (multiple of 8)
                                    uint tg   [[threadgroup_position_in_grid]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg * 4u + sg;
    const uint nrows = dims.x;
    if (r >= nrows) return;
    const uint K  = dims.y;
    const uint k8 = K >> 3;
    const P12Row pr = p12_row(codes, aux, nrows, r, k8);
    device uint4* dst_row = W_out + ulong(r) * k8;
    for (uint c = lane; c < k8; c += 32u) {
        dst_row[c] = p12_chunk(pr, c);
    }
    if (pr.ns != 0u) {
        simdgroup_barrier(mem_flags::mem_device);
        device ushort* dst_u16 = (device ushort*)dst_row;
        for (uint e = lane; e < pr.ns; e += 32u) {
            const uint ent = pr.side[e];
            dst_u16[ent >> 16] = ushort(ent & 0xFFFFu);
        }
    }
}

// v0.10.0 Goldmine 1: Coalesced 4-SG/TG 0-ULP exact FP8_PerRow -> BF16 dequant (d256; row scale applied in FP32 epilogue!)
kernel void nax_dequant_fp8_to_bf16(device const uchar* W        [[buffer(0)]],
                                    device const float* w_scales [[buffer(1)]],
                                    device uint4*       W_out    [[buffer(2)]],
                                    constant uint4&     dims     [[buffer(3)]], // (nrows, K, flags, pad)
                                    uint tg   [[threadgroup_position_in_grid]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    (void)w_scales;
    const uint r = tg * 4u + sg;
    if (r >= dims.x) return;
    const uint K   = dims.y;
    const uint k16 = K >> 4;
    device const uint4* src = (device const uint4*)(W + ulong(r) * K);
    device uint4*       dst = W_out + ulong(r) * (K >> 3);
    for (uint c = lane; c < k16; c += 32u) {
        const uint4 v = src[c];
        const uint nm = fp8_word_nan_mask(v.x) | fp8_word_nan_mask(v.y)
                      | fp8_word_nan_mask(v.z) | fp8_word_nan_mask(v.w);
        if ((nm & 0x80808080u) != 0u) {
            dst[2u * c + 0u] = uint4(0x7FC07FC0u);
            dst[2u * c + 1u] = uint4(0x7FC07FC0u);
            continue;
        }
        uint o[8];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) {
            const float2 c0 = mx_e4m3_x2(v[i] & 0x00FF00FFu);
            const float2 c1 = mx_e4m3_x2((v[i] >> 8) & 0x00FF00FFu);
            o[2 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
            o[2 * i + 1] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
        }
        dst[2u * c + 0u] = uint4(o[0], o[1], o[2], o[3]);
        dst[2u * c + 1u] = uint4(o[4], o[5], o[6], o[7]);
    }
}

template <bool USE_HALF, typename OutT, typename OpT, typename CtT, typename SA, typename SW, typename SC>
static inline void nax_dq_finish_store(thread OpT& op,
                                       thread CtT& ct,
                                       thread SC&  sC_dst,
                                       threadgroup const float* s_xs,
                                       threadgroup const float* s_ws,
                                       uint rows_m, uint cols_n,
                                       bool per_row_amax, float gs_uni) {
    if constexpr (is_same_v<OutT, float>) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                if constexpr (!USE_HALF) {
                    if (!per_row_amax) { ct[i] *= gs_uni; continue; }
                }
                const auto coords = ct.get_multidimensional_index(i);
                const uint c_loc  = uint(coords[0]);
                const uint r_loc  = uint(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    const float ws = per_row_amax ? s_ws[c_loc] : gs_uni;
                    if constexpr (USE_HALF) ct[i] = (ct[i] * ws) * s_xs[r_loc];
                    else                    ct[i] = ct[i] * ws;
                }
            }
        }
        ct.store(sC_dst);
    } else {
        auto cb = op.template get_destination_cooperative_tensor<SA, SW, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                if constexpr (!USE_HALF) {
                    if (!per_row_amax) { cb[i] = bfloat(ct[i] * gs_uni); continue; }
                }
                const auto coords = ct.get_multidimensional_index(i);
                const uint c_loc  = uint(coords[0]);
                const uint r_loc  = uint(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    const float ws = per_row_amax ? s_ws[c_loc] : gs_uni;
                    if constexpr (USE_HALF) cb[i] = bfloat((ct[i] * ws) * s_xs[r_loc]);
                    else                    cb[i] = bfloat(ct[i] * ws);
                } else {
                    cb[i] = bfloat(0.0f);
                }
            }
        }
        cb.store(sC_dst);
    }
}

template <int BM, int BN, int NSG, bool USE_HALF, typename OutT>
inline void nax_dq_tile_run(device const ushort* A_raw,
                            device const ushort* W_raw,
                            device const float*  x_scales,
                            device const float*  amax_s,
                            device OutT*         C_raw,
                            threadgroup float*   s_xs,
                            threadgroup float*   s_ws,
                            uint M, uint seg_N, uint K,
                            uint wrow_off, uint m0, uint n0,
                            uint scale_mode, uint sub_idx, float outer_denom,
                            uint tid) {
    using InT    = conditional_t<USE_HALF, half, bfloat>;
    using OutMtl = conditional_t<is_same_v<OutT, ushort>, bfloat, float>;

    const uint rows_m = min(uint(BM), M - m0);
    const uint cols_n = min(uint(BN), seg_N - n0);
    if (rows_m == 0u || cols_n == 0u) return;

    const bool  per_row_amax = (scale_mode == 2u);
    const bool  is_fp8_d256  = (outer_denom == 0.0f);
    const float mul_half     = USE_HALF ? 256.0f : 1.0f;
    const float gs_uni       = (scale_mode == 3u) ? 1.0f
                             : (per_row_amax ? 1.0f
                                : (is_fp8_d256 ? (amax_s[0] * 256.0f * mul_half)
                                               : (nv_global_scale(amax_s[(scale_mode == 1u) ? sub_idx : 0u], outer_denom) * mul_half)));
    if constexpr (USE_HALF) {
        if (tid < rows_m) s_xs[tid] = (x_scales != nullptr) ? x_scales[m0 + tid] : 1.0f;
        if (per_row_amax && tid < cols_n) {
            s_ws[tid] = is_fp8_d256 ? (amax_s[wrow_off + n0 + tid] * 65536.0f)
                                    : (nv_global_scale(amax_s[wrow_off + n0 + tid], outer_denom) * 256.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (per_row_amax) {
        if (tid < cols_n) {
            s_ws[tid] = is_fp8_d256 ? (amax_s[wrow_off + n0 + tid] * 256.0f)
                                    : nv_global_scale(amax_s[wrow_off + n0 + tid], outer_denom);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<device InT,    dextents<int, 2>, tensor_inline> tA(const_cast<device InT*>((device const InT*)A_raw), dextents<int, 2>(int(K), int(M)));
    tensor<device InT,    dextents<int, 2>, tensor_inline> tW(const_cast<device InT*>((device const InT*)W_raw) + ulong(wrow_off) * K, dextents<int, 2>(int(K), int(seg_N)));
    tensor<device OutMtl, dextents<int, 2>, tensor_inline> tC((device OutMtl*)C_raw, dextents<int, 2>(int(seg_N), int(M)));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    if (m0 + uint(BM) <= M && n0 + uint(BN) <= seg_N) {
        auto sA = tA.template slice<dynamic_extent, BM>(0, int(m0));
        auto sW = tW.template slice<dynamic_extent, BN>(0, int(n0));
        auto sC = tC.template slice<BN, BM>(int(n0), int(m0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        nax_dq_finish_store<USE_HALF, OutT, decltype(op), decltype(ct), decltype(sA), decltype(sW), decltype(sC)>(
            op, ct, sC, s_xs, s_ws, rows_m, cols_n, per_row_amax, gs_uni);
    } else {
        auto sA = tA.slice(0, int(m0));
        auto sW = tW.slice(0, int(n0));
        auto sC = tC.slice(int(n0), int(m0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        nax_dq_finish_store<USE_HALF, OutT, decltype(op), decltype(ct), decltype(sA), decltype(sW), decltype(sC)>(
            op, ct, sC, s_xs, s_ws, rows_m, cols_n, per_row_amax, gs_uni);
    }
}

#define DEFINE_NAX_DQ_GEMM(NAME, BM, BN, NSG, USE_HALF, OUT_T)                                   \
kernel void NAME(device const ushort*    W_dq     [[buffer(0)]],                                 \
                 device const float*     amax_s   [[buffer(1)]],                                 \
                 device const ushort*    X        [[buffer(2)]],                                 \
                 device const float*     x_scales [[buffer(3)]],                                 \
                 device OUT_T*           Y        [[buffer(4)]],                                 \
                 constant NaxGemmParams& p        [[buffer(5)]],                                 \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), uint(BN), p.swz_log);             \
    const uint m0 = stg.y * uint(BM), n0 = stg.x * uint(BN);                                     \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = (p.flags & 8u) ? 3u : ((p.flags & 4u) ? 2u : 0u);                         \
    nax_dq_tile_run<BM, BN, NSG, USE_HALF, OUT_T>(                                               \
        X, W_dq, x_scales, amax_s, Y, s_xs, s_ws,                                                \
        p.m, p.n, p.k, 0u, m0, n0, smode, 0u, p.outer_denom, tid);                               \
}

DEFINE_NAX_DQ_GEMM(nax_gemm_dq_bf_64x64,    64,  64,  4, false, ushort)
DEFINE_NAX_DQ_GEMM(nax_gemm_dq_f32_64x64,   64,  64,  4, false, float)
DEFINE_NAX_DQ_GEMM(nax_gemm_dq_bf_128x64,   128, 64,  8, false, ushort)
DEFINE_NAX_DQ_GEMM(nax_gemm_dq_f32_128x64,  128, 64,  8, false, float)
DEFINE_NAX_DQ_GEMM(nax_gemm_dq_bf_64x128,   64,  128, 8, false, ushort)
DEFINE_NAX_DQ_GEMM(nax_gemm_dq_f32_64x128,  64,  128, 8, false, float)
DEFINE_NAX_DQ_GEMM(nax_gemm_dq_bf_128x128,  128, 128, 8, false, ushort)
DEFINE_NAX_DQ_GEMM(nax_gemm_dq_f32_128x128, 128, 128, 8, false, float)

#define DEFINE_NAX_DQ_INPROJ_MAIN(NAME, BM, BN, NSG, USE_HALF)                                   \
kernel void NAME(device const ushort*      W_dq     [[buffer(0)]],                               \
                 device const float*       amax_s   [[buffer(1)]],                               \
                 device const ushort*      x_q      [[buffer(2)]],                               \
                 device const ushort*      x_k      [[buffer(3)]],                               \
                 device const ushort*      x_v      [[buffer(4)]],                               \
                 device const float*       s_q      [[buffer(5)]],                               \
                 device const float*       s_k      [[buffer(6)]],                               \
                 device const float*       s_v      [[buffer(7)]],                               \
                 device ushort*            out_q    [[buffer(8)]],                               \
                 device ushort*            out_gate [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 constant NaxInProjParams& p        [[buffer(12)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    const uint swz = (p.pad[1] != 0u) ? (p.pad[1] & 7u) : ((p.m >= 256u) ? 3u : 0u);                                                    \
    const uint2 stg = nax_swizzle_tile(tg, p.m, 8192u, uint(BM), uint(BN), swz);                 \
    constexpr uint T_Q   = 3072u / uint(BN);                                                     \
    constexpr uint T_G   = 2u * T_Q;                                                             \
    constexpr uint T_K   = T_G + 1024u / uint(BN);                                               \
    constexpr uint T_ALL = T_K + 1024u / uint(BN);                                               \
    const uint m0 = stg.y * uint(BM);                                                            \
    if (stg.x >= T_ALL || m0 >= p.m) return;                                                     \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device const float* S_sel; device ushort* Y_sel;                 \
    if (stg.x < T_Q) {                                                                           \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; S_sel = s_q; Y_sel = out_q;    \
    } else if (stg.x < T_G) {                                                                    \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = stg.x - T_Q; X_sel = x_q; S_sel = s_q; Y_sel = out_gate; \
    } else if (stg.x < T_K) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = stg.x - T_G; X_sel = x_k; S_sel = s_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; S_sel = s_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = (p.flags >> 5) & 3u;                                                      \
    nax_dq_tile_run<BM, BN, NSG, USE_HALF, ushort>(                                              \
        X_sel, W_dq, S_sel, amax_s, Y_sel, s_xs, s_ws,                                           \
        p.m, seg_n, p.k, wrow_off, m0, local_tx * uint(BN), smode, sub_idx, p.outer_denom, tid); \
}

DEFINE_NAX_DQ_INPROJ_MAIN(nax_inproj_main_dq_bf_64x64,   64,  64,  4, false)
DEFINE_NAX_DQ_INPROJ_MAIN(nax_inproj_main_dq_bf_128x64,  128, 64,  8, false)
DEFINE_NAX_DQ_INPROJ_MAIN(nax_inproj_main_dq_bf_64x128,  64,  128, 8, false)
// v0.11.0 Target 3: Fused FP8 aux / full-split -> BF16 dequant (1 dispatch for w_r+w_sink+w_kvt or w_main+aux!)
inline void nax_dequant_fp8_row_to_bf16(device const uchar* W_row, device uint4* dst, uint K, uint lane) {
    const uint k16 = K >> 4;
    device const uint4* src = (device const uint4*)W_row;
    for (uint c = lane; c < k16; c += 32u) {
        const uint4 v = src[c];
        const uint nm = fp8_word_nan_mask(v.x) | fp8_word_nan_mask(v.y)
                      | fp8_word_nan_mask(v.z) | fp8_word_nan_mask(v.w);
        if ((nm & 0x80808080u) != 0u) {
            dst[2u * c + 0u] = uint4(0x7FC07FC0u);
            dst[2u * c + 1u] = uint4(0x7FC07FC0u);
            continue;
        }
        uint o[8];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) {
            const float2 c0 = mx_e4m3_x2(v[i] & 0x00FF00FFu);
            const float2 c1 = mx_e4m3_x2((v[i] >> 8) & 0x00FF00FFu);
            o[2 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
            o[2 * i + 1] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
        }
        dst[2u * c + 0u] = uint4(o[0], o[1], o[2], o[3]);
        dst[2u * c + 1u] = uint4(o[4], o[5], o[6], o[7]);
    }
}

kernel void nax_dequant_fp8_split_to_bf16(device const uchar* W_main [[buffer(0)]],
                                          device const uchar* W_r    [[buffer(1)]],
                                          device const uchar* W_sink [[buffer(2)]],
                                          device const uchar* W_kvt  [[buffer(3)]],
                                          device uint4*       W_out  [[buffer(4)]],
                                          constant uint4&     dims   [[buffer(5)]], // (K, flags: b0=main b1=r b2=sink b3=kvt, aux_base_row, total_rows)
                                          uint tg   [[threadgroup_position_in_grid]],
                                          uint sg   [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg * 4u + sg;
    if (r >= dims.w) return;
    const uint K     = dims.x;
    const uint flags = dims.y;
    const uint base  = dims.z; // 0 if w_main included, 8192 if aux-only (runs concurrently w/ NVFP4 dequant!)
    const uint gr    = base + r;
    device const uchar* src_row = nullptr;
    if (gr < 8192u) {
        if ((flags & 1u) == 0u) return;
        src_row = W_main + ulong(gr) * K;
    } else if (gr < 8576u) {
        if ((flags & 2u) == 0u) return;
        src_row = W_r + ulong(gr - 8192u) * K;
    } else if (gr < 8600u) {
        if ((flags & 4u) == 0u) return;
        src_row = W_sink + ulong(gr - 8576u) * K;
    } else if (gr < 8664u) {
        if ((flags & 8u) == 0u) return;
        src_row = W_kvt + ulong(gr - 8600u) * K;
    } else {
        return;
    }
    nax_dequant_fp8_row_to_bf16(src_row, W_out + ulong(gr) * (K >> 3), K, lane);
}

// v0.13.0: Fused 1-dispatch NVFP4 main [0..8192) + FP8 aux [8192..total_rows) -> BF16 dequant!
// Collapses NVFP4 SplitDqBf128x128 from 3..4d/visit -> 2d/visit on ALL 31 NVFP4 layers (turbo-v5: 172d -> 96d!).
struct NaxDqNvFp8Params {
    uint nblk16_nv; // 8192 * (K / 16)
    uint wa_flags;  // bit0=a8, bit1=a16, bit2=s_a2
    uint nv_tgs;    // ceil_div(nblk16_nv, 512)
    uint K;         // 2304 (multiple of 16)
    uint aux_flags; // b1=r, b2=sink, b3=kvt
    uint aux_rows;  // total_rows - 8192
    uint pad[2];
};

kernel void nax_dequant_nv_fp8_split_to_bf16(device const uchar* W_main [[buffer(0)]],
                                             device const uchar* S_main [[buffer(1)]],
                                             device const uchar* W_r    [[buffer(2)]],
                                             device const uchar* W_sink [[buffer(3)]],
                                             device const uchar* W_kvt  [[buffer(4)]],
                                             device uint4*       W_out  [[buffer(5)]],
                                             constant NaxDqNvFp8Params& p [[buffer(6)]],
                                             uint tg   [[threadgroup_position_in_grid]],
                                             uint tid  [[thread_index_in_threadgroup]],
                                             uint sg   [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    if (tg < p.nv_tgs) {
        const uint gid = tg * 256u + tid;
        const uint b0  = gid * 2u;
        if (b0 >= p.nblk16_nv) return;
        if (b0 + 1u < p.nblk16_nv) {
            device const uchar* wp = W_main + ulong(b0) * 8ul;
            uint4 raw4;
            if ((p.wa_flags & 2u) != 0u) {
                raw4 = *(device const uint4*)wp;
            } else if ((p.wa_flags & 1u) != 0u) {
                const uint2 a = *(device const uint2*)wp;
                const uint2 b = *(device const uint2*)(wp + 8u);
                raw4 = uint4(a.x, a.y, b.x, b.y);
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw4 = uint4(a.x, a.y, b.x, b.y);
            }
            const uint sc2 = ((p.wa_flags & 4u) != 0u) ? uint(*(device const ushort*)(S_main + b0))
                                                       : (uint(S_main[b0]) | (uint(S_main[b0 + 1u]) << 8));
            device uint4* dp = W_out + ulong(b0) * 2ul;
            nv_dequant_blk16_store_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
            nv_dequant_blk16_store_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 2ul);
        } else {
            device const uchar* wp = W_main + ulong(b0) * 8ul;
            const uint2 raw = ((p.wa_flags & 1u) != 0u) ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            nv_dequant_blk16_store_bf16(raw, uint(S_main[b0]), W_out + ulong(b0) * 2ul);
        }
        return;
    }
    // Aux FP8 rows [8192 .. 8192 + aux_rows): 8 SGs/TG (256 threads) -> 8 rows/TG!
    const uint r = (tg - p.nv_tgs) * 8u + sg;
    if (r >= p.aux_rows) return;
    const uint gr = 8192u + r;
    const uint K  = p.K;
    device const uchar* src_row = nullptr;
    if (gr < 8576u) {
        if ((p.aux_flags & 2u) == 0u) return;
        src_row = W_r + ulong(gr - 8192u) * K;
    } else if (gr < 8600u) {
        if ((p.aux_flags & 4u) == 0u) return;
        src_row = W_sink + ulong(gr - 8576u) * K;
    } else if (gr < 8664u) {
        if ((p.aux_flags & 8u) == 0u) return;
        src_row = W_kvt + ulong(gr - 8600u) * K;
    } else {
        return;
    }
    nax_dequant_fp8_row_to_bf16(src_row, W_out + ulong(gr) * (K >> 3), K, lane);
}

// v0.11.0 Target 3: Single-dispatch Zero-TG `128x128` BF16 NAX for ALL 6/8 split `in_proj` outputs!
// Zero legacy staged `p_nax_fp8_bf16_`, zero SIMT `p_kv_taps_fp8_m8_`, 0-ULP exact FP32 per-row scales (17 buffers <= 31)!
kernel void nax_inproj_split_dq_bf_128x128(device const ushort*      W_dq     [[buffer(0)]],
                                           device const float*       amax_s   [[buffer(1)]],
                                           device const float*       s_r      [[buffer(2)]],
                                           device const float*       s_sink   [[buffer(3)]],
                                           device const float*       s_kvt    [[buffer(4)]],
                                           device const ushort*      x_q      [[buffer(5)]],
                                           device const ushort*      x_k      [[buffer(6)]],
                                           device const ushort*      x_v      [[buffer(7)]],
                                           device ushort*            out_q    [[buffer(8)]],
                                           device ushort*            out_r    [[buffer(9)]],
                                           device ushort*            out_gate [[buffer(10)]],
                                           device ushort*            out_sink [[buffer(11)]],
                                           device ushort*            out_k    [[buffer(12)]],
                                           device ushort*            out_v    [[buffer(13)]],
                                           device ushort*            out_kt   [[buffer(14)]],
                                           device ushort*            out_vt   [[buffer(15)]],
                                           constant NaxInProjParams& p        [[buffer(16)]],
                                           uint2 tg  [[threadgroup_position_in_grid]],
                                           uint  tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 128, BN = 128, NSG = 8;
    threadgroup float s_xs[BM];
    threadgroup float s_ws[BN];
    // Layout of tiles along X (BN=128): Q(24), Gate(24), K(8), V(8), R(3), Sink(1), [Kt(1), Vt(1)] -> 68 or 70 tiles!
    constexpr uint T_Q = 24u, T_G = 48u, T_K = 56u, T_V = 64u, T_R = 67u, T_S = 68u;
    const bool is_full  = (p.flags & 1u) != 0u;
    const bool has_r    = (p.flags & 2u) != 0u;
    const bool has_sink = (p.flags & 4u) != 0u;
    const uint max_tx   = is_full ? 70u : (has_sink ? 68u : (has_r ? 67u : 64u));
    const uint swz      = (p.pad[1] != 0u) ? (p.pad[1] & 7u) : ((p.m >= 256u) ? 3u : 0u);
    const uint2 stg     = nax_swizzle_tile(tg, p.m, max_tx * uint(BN), uint(BM), uint(BN), swz);
    const uint m0       = stg.y * uint(BM);
    if (stg.x >= max_tx || m0 >= p.m) return;

    uint sub_idx = 0u, wrow_off = 0u, seg_n = 0u, local_tx = 0u;
    uint smode = (p.flags >> 5) & 3u;
    float oden = p.outer_denom;
    device const float*  sc_sel = amax_s;
    device const ushort* X_sel  = x_q;
    device ushort*       Y_sel  = out_q;
    uint sc_wrow_off = 0u;

    if (stg.x < T_Q) {
        sub_idx = 0u; wrow_off = 0u;    sc_wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;
    } else if (stg.x < T_G) {
        sub_idx = 1u; wrow_off = 3072u; sc_wrow_off = 3072u; seg_n = 3072u; local_tx = stg.x - T_Q; Y_sel = out_gate;
    } else if (stg.x < T_K) {
        sub_idx = 2u; wrow_off = 6144u; sc_wrow_off = 6144u; seg_n = 1024u; local_tx = stg.x - T_G; X_sel = x_k; Y_sel = out_k;
    } else if (stg.x < T_V) {
        sub_idx = 3u; wrow_off = 7168u; sc_wrow_off = 7168u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; Y_sel = out_v;
    } else if (stg.x < T_R) {
        if (!has_r) return;
        wrow_off = 8192u; sc_wrow_off = 0u; seg_n = 384u; local_tx = stg.x - T_V;
        sc_sel = s_r; smode = ((p.flags & 8u) != 0u) ? 2u : 0u; oden = 0.0f; Y_sel = out_r;
    } else if (stg.x < T_S) {
        if (!has_sink) return;
        wrow_off = 8576u; sc_wrow_off = 0u; seg_n = 24u; local_tx = 0u;
        sc_sel = s_sink; smode = ((p.flags & 16u) != 0u) ? 2u : 0u; oden = 0.0f; Y_sel = out_sink;
    } else if (stg.x == T_S) {
        wrow_off = 8600u; sc_wrow_off = 0u; seg_n = 32u; local_tx = 0u;
        sc_sel = s_kvt; smode = 2u; oden = 0.0f; X_sel = x_k; Y_sel = out_kt;
    } else {
        wrow_off = 8632u; sc_wrow_off = 32u; seg_n = 32u; local_tx = 0u;
        sc_sel = s_kvt; smode = 2u; oden = 0.0f; X_sel = x_v; Y_sel = out_vt;
    }
    // Pass W_dq offset by wrow_off and sc_sel offset by sc_wrow_off (when per-row):
    device const ushort* W_sub = W_dq + ulong(wrow_off) * p.k;
    device const float*  S_sub = (smode == 2u) ? (sc_sel + sc_wrow_off) : sc_sel;
    nax_dq_tile_run<BM, BN, NSG, false, ushort>(
        X_sel, W_sub, nullptr, S_sub, Y_sel, s_xs, s_ws,
        p.m, seg_n, p.k, 0u, m0, local_tx * uint(BN), smode, sub_idx, oden, tid);
}

DEFINE_NAX_DQ_INPROJ_MAIN(nax_inproj_main_dq_bf_128x128, 128, 128, 8, false)

#define DEFINE_NAX_DQ_INPROJ_UNI(NAME, BM, BN, NSG, USE_HALF)                                    \
kernel void NAME(device const ushort*      W_dq     [[buffer(0)]],                               \
                 device const float*       amax_s   [[buffer(1)]],                               \
                 device const ushort*      x_q      [[buffer(2)]],                               \
                 device const ushort*      x_k      [[buffer(3)]],                               \
                 device const ushort*      x_v      [[buffer(4)]],                               \
                 device const float*       s_q      [[buffer(5)]],                               \
                 device const float*       s_k      [[buffer(6)]],                               \
                 device const float*       s_v      [[buffer(7)]],                               \
                 device ushort*            out_q    [[buffer(8)]],                               \
                 device ushort*            out_r    [[buffer(9)]],                               \
                 device ushort*            out_gate [[buffer(10)]],                              \
                 device ushort*            out_sink [[buffer(11)]],                              \
                 device ushort*            out_k    [[buffer(12)]],                              \
                 device ushort*            out_v    [[buffer(13)]],                              \
                 device ushort*            out_kt   [[buffer(14)]],                              \
                 device ushort*            out_vt   [[buffer(15)]],                              \
                 constant NaxInProjParams& p        [[buffer(16)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    constexpr uint T_Q  = 3072u / uint(BN);                                                      \
    constexpr uint T_R  = T_Q + (384u + uint(BN) - 1u) / uint(BN);                               \
    constexpr uint T_G  = T_R + 3072u / uint(BN);                                                \
    constexpr uint T_S  = T_G + 1u;                                                              \
    constexpr uint T_K  = T_S + 1024u / uint(BN);                                                \
    constexpr uint T_V  = T_K + 1024u / uint(BN);                                                \
    const bool is_full  = (p.flags & 1u) != 0u;                                                  \
    const uint max_tx   = is_full ? (T_V + 2u) : T_V;                                            \
    const uint swz      = (p.pad[1] != 0u) ? (p.pad[1] & 7u) : ((p.m >= 256u) ? 3u : 0u);                                               \
    const uint2 stg     = nax_swizzle_tile(tg, p.m, max_tx * uint(BN), uint(BM), uint(BN), swz); \
    const uint m0       = stg.y * uint(BM);                                                      \
    if (stg.x >= max_tx || m0 >= p.m) return;                                                    \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device const float* S_sel; device ushort* Y_sel;                 \
    if (stg.x < T_Q) {                                                                           \
        wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; S_sel = s_q; Y_sel = out_q;    \
    } else if (stg.x < T_R) {                                                                    \
        wrow_off = 3072u; seg_n = 384u;  local_tx = stg.x - T_Q; X_sel = x_q; S_sel = s_q; Y_sel = out_r;    \
    } else if (stg.x < T_G) {                                                                    \
        wrow_off = 3456u; seg_n = 3072u; local_tx = stg.x - T_R; X_sel = x_q; S_sel = s_q; Y_sel = out_gate; \
    } else if (stg.x < T_S) {                                                                    \
        wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; S_sel = s_q; Y_sel = out_sink; \
    } else if (stg.x < T_K) {                                                                    \
        wrow_off = 6552u; seg_n = 1024u; local_tx = stg.x - T_S; X_sel = x_k; S_sel = s_k; Y_sel = out_k;    \
    } else if (stg.x < T_V) {                                                                    \
        wrow_off = 7576u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; S_sel = s_v; Y_sel = out_v;    \
    } else if (is_full && stg.x == T_V) {                                                        \
        wrow_off = 8600u; seg_n = 32u;   local_tx = 0u;          X_sel = x_k; S_sel = s_k; Y_sel = out_kt;   \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; S_sel = s_v; Y_sel = out_vt;   \
    }                                                                                            \
    const uint smode = (p.flags >> 5) & 3u;                                                      \
    nax_dq_tile_run<BM, BN, NSG, USE_HALF, ushort>(                                              \
        X_sel, W_dq, S_sel, amax_s, Y_sel, s_xs, s_ws,                                           \
        p.m, seg_n, p.k, wrow_off, m0, local_tx * uint(BN), smode, 0u, p.outer_denom, tid);      \
}

DEFINE_NAX_DQ_INPROJ_UNI(nax_inproj_uni_dq_bf_64x64,   64,  64,  4, false)
DEFINE_NAX_DQ_INPROJ_UNI(nax_inproj_uni_dq_bf_128x64,  128, 64,  8, false)
DEFINE_NAX_DQ_INPROJ_UNI(nax_inproj_uni_dq_bf_64x128,  64,  128, 8, false)
DEFINE_NAX_DQ_INPROJ_UNI(nax_inproj_uni_dq_bf_128x128, 128, 128, 8, false)

// ============================================================================
// 10. v0.7.0 High-Occupancy `R=17..64` Direct-Gather `half` NVFP4 MoE (`f16_m16`, `f16_m32`, `f16_m64_hyb`)
//     - `rows <= 4` ZERO-BARRIER `LG=8` (128B coalesced) / `LG=4` (64B coalesced) register-GEMV fast path:
//       0 TG writes, 0 barriers, 0% idle SGs, 100% coalesced weight cache lines!
//     - `rows > 4` DB NAX path:
//       * `f16_m16`: 1 SG (32T), `4 KiB` DB `Ws[2 * 32 * 32]` (8 TGs/core!), 1 M-frag, 0 inter-SG sync!
//       * `f16_m32`: 2 SGs (64T), `8 KiB` DB `Ws[2 * 64 * 32]` (4 TGs/core!), N-split ONLY -> 0% idle SGs!
//       * `f16_m64_hyb`: 4 SGs (128T), `BK=64` NAX for hot experts (`rows=5..64`, 1x weight read!) + `LG=8/4` for sparse (`rows<=4`)!
// ============================================================================
static inline void nv_unpack_blk16_f32_raw(uint2 raw, uint s_byte,
                                           thread float4& w0, thread float4& w1,
                                           thread float4& w2, thread float4& w3,
                                           thread float& sf_out) {
    sf_out = __builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)
        ? NAN
        : (float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * 16384.0f);
    const uint v0 = raw.x;
    const float2 a0 = float2(as_type<half2>(((v0 & 0x00070007u) << 9) | ((v0 & 0x00080008u) << 12)));
    const float2 a1 = float2(as_type<half2>(((v0 & 0x00700070u) << 5) | ((v0 & 0x00800080u) <<  8)));
    const float2 a2 = float2(as_type<half2>(((v0 & 0x07000700u) << 1) | ((v0 & 0x08000800u) <<  4)));
    const float2 a3 = float2(as_type<half2>(((v0 & 0x70007000u) >> 3) |  (v0 & 0x80008000u)));
    w0 = float4(a0.x, a1.x, a2.x, a3.x);
    w1 = float4(a0.y, a1.y, a2.y, a3.y);
    const uint v1 = raw.y;
    const float2 b0 = float2(as_type<half2>(((v1 & 0x00070007u) << 9) | ((v1 & 0x00080008u) << 12)));
    const float2 b1 = float2(as_type<half2>(((v1 & 0x00700070u) << 5) | ((v1 & 0x00800080u) <<  8)));
    const float2 b2 = float2(as_type<half2>(((v1 & 0x07000700u) << 1) | ((v1 & 0x08000800u) <<  4)));
    const float2 b3 = float2(as_type<half2>(((v1 & 0x70007000u) >> 3) |  (v1 & 0x80008000u)));
    w2 = float4(b0.x, b1.x, b2.x, b3.x);
    w3 = float4(b0.y, b1.y, b2.y, b3.y);
}

static inline void nv_dot_pair_blk16_f16(device const half* xp,
                                         float4 g0, float4 g1, float4 g2, float4 g3, float sfg,
                                         float4 u0, float4 u1, float4 u2, float4 u3, float sfu,
                                         thread float& ag, thread float& au) {
    const uint4 xa = *(device const uint4*)(xp);
    const uint4 xb = *(device const uint4*)(xp + 8u);
    const float4 f0 = float4(float2(as_type<half2>(xa.x)), float2(as_type<half2>(xa.y)));
    const float4 f1 = float4(float2(as_type<half2>(xa.z)), float2(as_type<half2>(xa.w)));
    const float4 f2 = float4(float2(as_type<half2>(xb.x)), float2(as_type<half2>(xb.y)));
    const float4 f3 = float4(float2(as_type<half2>(xb.z)), float2(as_type<half2>(xb.w)));
    ag = fma(dot(g0, f0) + dot(g1, f1) + dot(g2, f2) + dot(g3, f3), sfg, ag);
    au = fma(dot(u0, f0) + dot(u1, f1) + dot(u2, f2) + dot(u3, f3), sfu, au);
}

static inline uint4 nv_load_u4_safe(device const uchar* wp, bool a16) {
    if (a16) return *(device const uint4*)wp;
    const uint2 a = uint2(*(device const packed_uint2*)wp);
    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
    return uint4(a.x, a.y, b.x, b.y);
}

template <uint OUT_N, uint NT>
static inline void nax_nv_moe_gu_f16_lg8_r4(device const half*     x_ptr,
                                            device const int*      pairs,
                                            device const uchar*    w13,
                                            device const uchar*    s13,
                                            device const float*    amax13,
                                            device const float*    expert_wts,
                                            device ushort*         mid_sorted,
                                            device const float*    row_scales,
                                            constant MoeNaxParams& p,
                                            uint e, uint s0, uint rows, uint n0,
                                            uint tid) {
    constexpr uint N_GRP        = NT >> 3;           // 4 (m16), 8 (m32), 16 (m64)
    constexpr uint COLS_PER_GRP = OUT_N / N_GRP;     // 4 (m16), 4 (m32), 2 (m64)
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 3;
    const uint gl  = tid & 7u;

    uint tok_off[4];
    float wt_arr[4], rs_arr[4];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 4u; ++r) {
        if (r < rows) {
            const uint pid = uint(pairs[s0 + r]);
            const uint tok = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
            tok_off[r] = tok * H + gl * 32u;
            wt_arr[r]  = expert_wts[pid];
            rs_arr[r]  = row_scales[tok];
        } else {
            tok_off[r] = 0u; wt_arr[r] = 0.0f; rs_arr[r] = 1.0f;
        }
    }
    const bool  amax_pair = (p.flags & 1u) != 0u;
    const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * 256.0f;
    const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * 256.0f;
    const float inv_gc    = precise::divide(1.0f, p.gate_cap);
    const float inv_uc    = precise::divide(1.0f, p.up_cap);
    device half* m_out    = (device half*)mid_sorted;

    for (uint ci = 0u; ci < COLS_PER_GRP; ++ci) {
        const uint col = n0 + grp * COLS_PER_GRP + ci;
        if (col >= I) break;
        const ulong wg_row = ulong(e) * 2ul * I + ulong(col);
        const ulong wu_row = wg_row + ulong(I);
        device const uchar* wg_base = w13 + wg_row * (H >> 1) + gl * 16u;
        device const uchar* sg_base = s13 + wg_row * (H >> 4) + gl * 2u;
        device const uchar* wu_base = w13 + wu_row * (H >> 1) + gl * 16u;
        device const uchar* su_base = s13 + wu_row * (H >> 4) + gl * 2u;
        const bool g_a16 = ((ulong(wg_base) & 15ul) == 0ul);
        const bool u_a16 = ((ulong(wu_base) & 15ul) == 0ul);
        const bool sg_a2 = ((ulong(sg_base) & 1ul) == 0ul);
        const bool su_a2 = ((ulong(su_base) & 1ul) == 0ul);

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0u; k0 < H; k0 += 256u) {
            const uint4 raw_g = nv_load_u4_safe(wg_base + (k0 >> 1), g_a16);
            const uint4 raw_u = nv_load_u4_safe(wu_base + (k0 >> 1), u_a16);
            const uint si     = k0 >> 4;
            const uint sc_g   = sg_a2 ? uint(*(device const ushort*)(sg_base + si))
                                      : (uint(sg_base[si]) | (uint(sg_base[si + 1u]) << 8));
            const uint sc_u   = su_a2 ? uint(*(device const ushort*)(su_base + si))
                                      : (uint(su_base[si]) | (uint(su_base[si + 1u]) << 8));
            float4 g0, g1, g2, g3, u0, u1, u2, u3; float sfg, sfu;
            nv_unpack_blk16_f32_raw(uint2(raw_g.x, raw_g.y), sc_g & 0xFFu, g0, g1, g2, g3, sfg);
            nv_unpack_blk16_f32_raw(uint2(raw_u.x, raw_u.y), sc_u & 0xFFu, u0, u1, u2, u3, sfu);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(x_ptr + tok_off[r] + k0, g0, g1, g2, g3, sfg, u0, u1, u2, u3, sfu, ag[r], au[r]);
            }
            nv_unpack_blk16_f32_raw(uint2(raw_g.z, raw_g.w), sc_g >> 8, g0, g1, g2, g3, sfg);
            nv_unpack_blk16_f32_raw(uint2(raw_u.z, raw_u.w), sc_u >> 8, u0, u1, u2, u3, sfu);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(x_ptr + tok_off[r] + k0 + 16u, g0, g1, g2, g3, sfg, u0, u1, u2, u3, sfu, ag[r], au[r]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 4u; ++r) {
            if (r < rows) {
                float gv = ag[r], uv = au[r];
                gv += simd_shuffle_xor(gv, 4u); gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
                uv += simd_shuffle_xor(uv, 4u); uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
                if (gl == 0u) {
                    m_out[ulong(s0 + r) * I + col] = nax_fast_situ_half(
                        gv * (gs_g * rs_arr[r]), uv * (gs_u * rs_arr[r]), wt_arr[r],
                        inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                }
            }
        }
    }
}

template <uint BN, uint NT>
static inline void nax_nv_moe_dn_f16_lg4_r4(device const half*     m_ptr,
                                            device const uchar*    w2,
                                            device const uchar*    s2,
                                            device const float*    amax2,
                                            device ushort*         y_sorted,
                                            constant MoeNaxParams& p,
                                            uint e, uint s0, uint rows, uint n0,
                                            uint tid) {
    constexpr uint N_GRP        = NT >> 2;           // 8 (m16), 16 (m32), 32 (m64)
    constexpr uint COLS_PER_GRP = BN / N_GRP;        // 4 (m16), 4 (m32), 2 (m64)
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 2;
    const uint gl  = tid & 3u;
    const float gs2 = nv_global_scale(amax2[e], p.outer_denom) * 32.0f;
    device bfloat* y_bf = (device bfloat*)y_sorted;

    for (uint ci = 0u; ci < COLS_PER_GRP; ci += 2u) {
        const uint col0 = n0 + grp * COLS_PER_GRP + ci;
        if (col0 >= H) break;
        const uint col1 = min(col0 + 1u, H - 1u);
        const bool ok1  = (col0 + 1u < H);
        const ulong r0  = ulong(e) * H + ulong(col0);
        const ulong r1  = ulong(e) * H + ulong(col1);
        device const uchar* w0_base = w2 + r0 * (I >> 1) + gl * 16u;
        device const uchar* s0_base = s2 + r0 * (I >> 4) + gl * 2u;
        device const uchar* w1_base = w2 + r1 * (I >> 1) + gl * 16u;
        device const uchar* s1_base = s2 + r1 * (I >> 4) + gl * 2u;
        const bool a0_16 = ((ulong(w0_base) & 15ul) == 0ul);
        const bool a1_16 = ((ulong(w1_base) & 15ul) == 0ul);
        const bool s0_a2 = ((ulong(s0_base) & 1ul) == 0ul);
        const bool s1_a2 = ((ulong(s1_base) & 1ul) == 0ul);

        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0u; k0 < I; k0 += 128u) {
            const uint4 raw0 = nv_load_u4_safe(w0_base + (k0 >> 1), a0_16);
            const uint4 raw1 = nv_load_u4_safe(w1_base + (k0 >> 1), a1_16);
            const uint si    = k0 >> 4;
            const uint sc0   = s0_a2 ? uint(*(device const ushort*)(s0_base + si))
                                     : (uint(s0_base[si]) | (uint(s0_base[si + 1u]) << 8));
            const uint sc1   = s1_a2 ? uint(*(device const ushort*)(s1_base + si))
                                     : (uint(s1_base[si]) | (uint(s1_base[si + 1u]) << 8));
            float4 g0, g1, g2, g3, u0, u1, u2, u3; float sf0, sf1;
            nv_unpack_blk16_f32_raw(uint2(raw0.x, raw0.y), sc0 & 0xFFu, g0, g1, g2, g3, sf0);
            nv_unpack_blk16_f32_raw(uint2(raw1.x, raw1.y), sc1 & 0xFFu, u0, u1, u2, u3, sf1);
            const uint km = k0 + gl * 32u;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(m_ptr + ulong(s0 + r) * I + km, g0, g1, g2, g3, sf0, u0, u1, u2, u3, sf1, a0[r], a1[r]);
            }
            nv_unpack_blk16_f32_raw(uint2(raw0.z, raw0.w), sc0 >> 8, g0, g1, g2, g3, sf0);
            nv_unpack_blk16_f32_raw(uint2(raw1.z, raw1.w), sc1 >> 8, u0, u1, u2, u3, sf1);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(m_ptr + ulong(s0 + r) * I + km + 16u, g0, g1, g2, g3, sf0, u0, u1, u2, u3, sf1, a0[r], a1[r]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 4u; ++r) {
            if (r < rows) {
                float v0 = a0[r], v1 = a1[r];
                v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
                v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
                if (gl == 0u) {
                    const ulong base = ulong(s0 + r) * H;
                    y_bf[base + col0] = bfloat(v0 * gs2);
                    if (ok1) y_bf[base + col1] = bfloat(v1 * gs2);
                }
            }
        }
    }
}

template <uint BM>
inline void nax_nv_moe_gu_f16_small_impl(device const ushort*   x_half,
                                         device const int*      pairs,
                                         device const int*      off,
                                         device const int*      tiles,
                                         device const uchar*    w13,
                                         device const uchar*    s13,
                                         device const float*    amax13,
                                         device const float*    expert_wts,
                                         device ushort*         mid_sorted,
                                         device const uint2*    tile_map,
                                         device const float*    row_scales,
                                         constant MoeNaxParams& p,
                                         threadgroup half*      Ws,
                                         uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint BN       = (BM == 32u) ? 64u : 32u; // 2*32 or 2*16 interleaved [gate_16 | up_16]
    constexpr uint OUT_N    = BN >> 1;                 // 32 for m32, 16 for m16
    constexpr uint NT       = (BM == 32u) ? 64u : 32u;
    constexpr uint BK       = 32u;
    constexpr uint LD       = 32u;                     // 4 KiB (m16, 8 TGs/core) / 8 KiB (m32, 4 TGs/core)
    constexpr uint B_STRIDE = BN * LD;
    constexpr uint N_MFRAGS = BM >> 4;                 // 2 for m32, 1 for m16

    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols    = (I + OUT_N - 1u) / OUT_N;
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0        = col_idx * OUT_N;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    device const half* x_ptr = (device const half*)x_half;
    if (rows <= 4u && (H & 255u) == 0u) {
        nax_nv_moe_gu_f16_lg8_r4<OUT_N, NT>(x_ptr, pairs, w13, s13, amax13, expert_wts,
                                            mid_sorted, row_scales, p, e, s0, rows, n0, tid);
        return;
    }

    const uint  br    = tid;
    const uint  sub_n = ((br >> 5) << 4) | (br & 15u);
    const bool  is_up = ((br >> 4) & 1u) != 0u;
    const uint  wcol  = n0 + sub_n;
    const bool  w_ok  = (wcol < I);
    const ulong wrow  = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
    device const uchar* wp_row = w13 + wrow * (H >> 1);
    device const uchar* sp_row = s13 + wrow * (H >> 4);
    const bool  w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool  s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint  b_off = br * LD;

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
        if (w_ok) {
            raw4 = nv_load_u4_safe(wp_row + kb * 16u, w_a16);
            const uint si = kb * 2u;
            sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                       : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
        }
    };

    const uint n_steps = H / BK;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = min(N_MFRAGS, (rows + 15u) >> 4);
    const uint n0_sg   = n0 + ((BM == 32u) ? (sg * 16u) : 0u);
    const bool sg_ok   = (n0_sg < I);

    uint x_off[N_MFRAGS][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < N_MFRAGS; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = min(i * 16u + h * 8u + uint(sc.y), rows - 1u);
            const uint pid   = uint(pairs[s0 + r_loc]);
            const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
            x_off[i][h] = tok * H + uint(sc.x);
        }
    }

    auto decode_b = [&](uint4 raw4, uint sc2, threadgroup half* Ws_buf) {
        threadgroup half* dp = Ws_buf + b_off;
        if (w_ok) {
            nv_decode_block16_to_half_v2(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
            nv_decode_block16_to_half_v2(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    vec<float, 8> Dg[N_MFRAGS], Du[N_MFRAGS];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < N_MFRAGS; ++i) {
        Dg[i] = vec<float, 8>(0.0f);
        Du[i] = vec<float, 8>(0.0f);
    }

    const threadgroup half* ws_sg = Ws + ((BM == 32u) ? (sg * 32u * LD) : 0u);

    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
    uint  sc_cur  = 0u,        sc_nxt  = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    decode_b(raw_cur, sc_cur, Ws);
    if constexpr (BM == 16u) simdgroup_barrier(mem_flags::mem_threadgroup);
    else                     threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (sg_ok) {
            const threadgroup half* wb = ws_sg + (kb & 1u) * B_STRIDE;
            vec<half, 8> Bg[2], Bu[2];
            nax_load_b16x32_t<half, LD>(wb, sc, Bg, Bu);
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < N_MFRAGS; ++i) {
                if (i < m_frags) {
                    vec<half, 8> A0, A1;
                    const device half* xp0 = x_ptr + x_off[i][0] + k_base;
                    const device half* xp1 = x_ptr + x_off[i][1] + k_base;
                    const vec<half, 4> a00 = *(const device vec<half, 4>*)(xp0);
                    const vec<half, 4> a01 = *(const device vec<half, 4>*)(xp0 + 16u);
                    const vec<half, 4> a10 = *(const device vec<half, 4>*)(xp1);
                    const vec<half, 4> a11 = *(const device vec<half, 4>*)(xp1 + 16u);
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        A0[c] = a00[c]; A0[4 + c] = a10[c];
                        A1[c] = a01[c]; A1[4 + c] = a11[c];
                    }
                    nax_mma_16x32x16<half>(Dg[i], Du[i], A0, Bg[0], Bu[0]);
                    nax_mma_16x32x16<half>(Dg[i], Du[i], A1, Bg[1], Bu[1]);
                }
            }
        }
        if (more) {
            decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if constexpr (BM == 16u) simdgroup_barrier(mem_flags::mem_threadgroup);
            else                     threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_ok) {
        const bool  amax_pair = (p.flags & 1u) != 0u;
        const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * 256.0f;
        const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * 256.0f;
        const float inv_gc    = precise::divide(1.0f, p.gate_cap);
        const float inv_uc    = precise::divide(1.0f, p.up_cap);
        device half* m_out    = (device half*)mid_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < N_MFRAGS; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        const uint  pid = uint(pairs[s0 + r_loc]);
                        const float wt  = expert_wts[pid];
                        const float rs  = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                        const float gg  = gs_g * rs;
                        const float gu  = gs_u * rs;
                        vec<half, 4> out4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            out4[c] = nax_fast_situ_half(Dg[i][j] * gg, Du[i][j] * gu, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                        }
                        *(device vec<half, 4>*)(m_out + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                    }
                }
            }
        }
    }
}

template <uint BM>
inline void nax_nv_moe_dn_f16_small_impl(device const ushort*   mid_sorted,
                                         device const int*      pairs,
                                         device const int*      off,
                                         device const int*      tiles,
                                         device const uchar*    w2,
                                         device const uchar*    s2,
                                         device const float*    amax2,
                                         device ushort*         y_sorted,
                                         device const uint2*    tile_map,
                                         constant MoeNaxParams& p,
                                         threadgroup half*      Ws,
                                         uint2 tg, uint tid, uint sg, uint lane) {
    (void)pairs;
    constexpr uint BN       = (BM == 32u) ? 64u : 32u;
    constexpr uint NT       = (BM == 32u) ? 64u : 32u;
    constexpr uint BK       = 32u;
    constexpr uint LD       = 32u;
    constexpr uint B_STRIDE = BN * LD;
    constexpr uint N_MFRAGS = BM >> 4;

    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols    = (H + BN - 1u) / BN;
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0        = col_idx * BN;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    device const half* m_ptr = (device const half*)mid_sorted;
    if (rows <= 4u && (I & 127u) == 0u) {
        nax_nv_moe_dn_f16_lg4_r4<BN, NT>(m_ptr, w2, s2, amax2, y_sorted, p, e, s0, rows, n0, tid);
        return;
    }

    const uint  br    = tid;
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < H);
    const ulong wrow  = ulong(e) * H + ulong(min(wcol, H - 1u));
    device const uchar* wp_row = w2 + wrow * (I >> 1);
    device const uchar* sp_row = s2 + wrow * (I >> 4);
    const bool  w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool  s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint  b_off = br * LD;

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
        if (w_ok) {
            raw4 = nv_load_u4_safe(wp_row + kb * 16u, w_a16);
            const uint si = kb * 2u;
            sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                       : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
        }
    };

    const uint n_steps = I / BK;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = min(N_MFRAGS, (rows + 15u) >> 4);
    const uint n0_sg   = n0 + ((BM == 32u) ? (sg * 32u) : 0u);
    const bool sg_ok   = (n0_sg < H);

    uint x_off[N_MFRAGS][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < N_MFRAGS; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = min(i * 16u + h * 8u + uint(sc.y), rows - 1u);
            x_off[i][h] = (s0 + r_loc) * I + uint(sc.x);
        }
    }

    auto decode_b = [&](uint4 raw4, uint sc2, threadgroup half* Ws_buf) {
        threadgroup half* dp = Ws_buf + b_off;
        if (w_ok) {
            nv_decode_block16_to_half_v2(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
            nv_decode_block16_to_half_v2(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    vec<float, 8> D0[N_MFRAGS], D1[N_MFRAGS];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < N_MFRAGS; ++i) {
        D0[i] = vec<float, 8>(0.0f);
        D1[i] = vec<float, 8>(0.0f);
    }

    const threadgroup half* ws_sg = Ws + ((BM == 32u) ? (sg * 32u * LD) : 0u);

    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
    uint  sc_cur  = 0u,        sc_nxt  = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    decode_b(raw_cur, sc_cur, Ws);
    if constexpr (BM == 16u) simdgroup_barrier(mem_flags::mem_threadgroup);
    else                     threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (sg_ok) {
            const threadgroup half* wb = ws_sg + (kb & 1u) * B_STRIDE;
            vec<half, 8> B0[2], B1[2];
            nax_load_b16x32_t<half, LD>(wb, sc, B0, B1);
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < N_MFRAGS; ++i) {
                if (i < m_frags) {
                    vec<half, 8> A0, A1;
                    const device half* xp0 = m_ptr + x_off[i][0] + k_base;
                    const device half* xp1 = m_ptr + x_off[i][1] + k_base;
                    const vec<half, 4> a00 = *(const device vec<half, 4>*)(xp0);
                    const vec<half, 4> a01 = *(const device vec<half, 4>*)(xp0 + 16u);
                    const vec<half, 4> a10 = *(const device vec<half, 4>*)(xp1);
                    const vec<half, 4> a11 = *(const device vec<half, 4>*)(xp1 + 16u);
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        A0[c] = a00[c]; A0[4 + c] = a10[c];
                        A1[c] = a01[c]; A1[4 + c] = a11[c];
                    }
                    nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                    nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                }
            }
        }
        if (more) {
            decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if constexpr (BM == 16u) simdgroup_barrier(mem_flags::mem_threadgroup);
            else                     threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_ok) {
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom) * 32.0f;
        device bfloat* y_bf = (device bfloat*)y_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < N_MFRAGS; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        vec<bfloat, 4> o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = bfloat(D0[i][j] * gs2);
                            o1[c] = bfloat(D1[i][j] * gs2);
                        }
                        device bfloat* yp = y_bf + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                        *(device vec<bfloat, 4>*)(yp)       = o0;
                        *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_NV_MOE_F16_SMALL(GU_NAME, DN_NAME, BM, BN)                                    \
kernel void GU_NAME(device const ushort*   x_half     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    device const float*    row_scales [[buffer(10)]],                            \
                    constant MoeNaxParams& p          [[buffer(11)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup half Ws[2u * uint(BN) * 32u];                                        \
    nax_nv_moe_gu_f16_small_impl<BM>(x_half, pairs, off, tiles, w13, s13, amax13,                \
                                     expert_wts, mid_sorted, tile_map, row_scales, p,            \
                                     Ws, tg, tid, sg, lane);                                     \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup half Ws[2u * uint(BN) * 32u];                                        \
    nax_nv_moe_dn_f16_small_impl<BM>(mid_sorted, pairs, off, tiles, w2, s2, amax2,               \
                                     y_sorted, tile_map, p, Ws, tg, tid, sg, lane);              \
}

DEFINE_NAX_NV_MOE_F16_SMALL(nax_nv_moe_gu_f16_m32, nax_nv_moe_dn_f16_m32, 32u, 64u)
DEFINE_NAX_NV_MOE_F16_SMALL(nax_nv_moe_gu_f16_m16, nax_nv_moe_dn_f16_m16, 16u, 32u)

kernel void nax_nv_moe_gu_f16_m64_hyb(device const ushort*   x_half     [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w13        [[buffer(4)]],
                                      device const uchar*    s13        [[buffer(5)]],
                                      device const float*    amax13     [[buffer(6)]],
                                      device const float*    expert_wts [[buffer(7)]],
                                      device ushort*         mid_sorted [[buffer(8)]],
                                      device const uint2*    tile_map   [[buffer(9)]],
                                      device const float*    row_scales [[buffer(10)]],
                                      constant MoeNaxParams& p          [[buffer(11)]],
                                      uint2 tg   [[threadgroup_position_in_grid]],
                                      uint  tid  [[thread_index_in_threadgroup]],
                                      uint  sg   [[simdgroup_index_in_threadgroup]],
                                      uint  lane [[thread_index_in_simdgroup]]) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols    = (I + 31u) >> 5;
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0        = col_idx * 32u;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;
    if (rows <= 4u && (H & 255u) == 0u) {
        nax_nv_moe_gu_f16_lg8_r4<32u, 128u>((device const half*)x_half, pairs, w13, s13, amax13, expert_wts,
                                            mid_sorted, row_scales, p, e, s0, rows, n0, tid);
        return;
    }
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];
    nax_nv_moe_gu_dg_impl<64u, true, 64u>(x_half, pairs, off, tiles, w13, s13, amax13,
                                          expert_wts, mid_sorted, tile_map, row_scales, p,
                                          Ws, tg, tid, sg, lane);
}

kernel void nax_nv_moe_dn_f16_m64_hyb(device const ushort*   mid_sorted [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w2         [[buffer(4)]],
                                      device const uchar*    s2         [[buffer(5)]],
                                      device const float*    amax2      [[buffer(6)]],
                                      device ushort*         y_sorted   [[buffer(7)]],
                                      device const uint2*    tile_map   [[buffer(8)]],
                                      constant MoeNaxParams& p          [[buffer(9)]],
                                      uint2 tg   [[threadgroup_position_in_grid]],
                                      uint  tid  [[thread_index_in_threadgroup]],
                                      uint  sg   [[simdgroup_index_in_threadgroup]],
                                      uint  lane [[thread_index_in_simdgroup]]) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols    = (H + 63u) >> 6;
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0        = col_idx * 64u;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;
    if (rows <= 4u && (I & 127u) == 0u) {
        nax_nv_moe_dn_f16_lg4_r4<64u, 128u>((device const half*)mid_sorted, w2, s2, amax2, y_sorted, p, e, s0, rows, n0, tid);
        return;
    }
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];
    nax_nv_moe_dn_dg_impl<64u, true, 64u>(mid_sorted, pairs, off, tiles, w2, s2, amax2,
                                          y_sorted, tile_map, p, Ws, tg, tid, sg, lane);
}

// ============================================================================
// 10b. v0.8.0 Goldmine 2: Lean Exact-FP32 `lg8_v2`/`lg4_v2` (`REG_CUT=4`,
//      0-barrier, coalesced `half2`/`bfloat2` stores, hoisted `m_base`, zero reg bloat)
//      + unified `BM=64` hybrid across `R=17..64` (eliminates `R=25..40` `m16` cliff!)
// ============================================================================
template <uint OUT_N, uint NT>
static inline void nax_nv_moe_gu_f16_lg8_v2(device const half*     x_ptr,
                                            device const int*      pairs,
                                            device const uchar*    w13,
                                            device const uchar*    s13,
                                            device const float*    amax13,
                                            device const float*    expert_wts,
                                            device ushort*         mid_sorted,
                                            device const float*    row_scales,
                                            constant MoeNaxParams& p,
                                            uint e, uint s0, uint rows, uint n0,
                                            uint tid) {
    constexpr uint N_GRP        = NT >> 3;           // 16 for m64
    constexpr uint COLS_PER_GRP = OUT_N / N_GRP;     // 2 for m64
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 3;
    const uint gl  = tid & 7u;

    uint  tok_off[4];
    float wt_arr[4], rs_arr[4];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 4u; ++r) {
        if (r < rows) {
            const uint pid = uint(pairs[s0 + r]);
            const uint tok = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
            tok_off[r] = tok * H + gl * 32u;
            wt_arr[r]  = expert_wts[pid];
            rs_arr[r]  = row_scales[tok];
        } else {
            tok_off[r] = 0u; wt_arr[r] = 0.0f; rs_arr[r] = 1.0f;
        }
    }
    const bool  amax_pair = (p.flags & 1u) != 0u;
    const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * 256.0f;
    const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * 256.0f;
    const float inv_gc    = precise::divide(1.0f, p.gate_cap);
    const float inv_uc    = precise::divide(1.0f, p.up_cap);
    device half* m_out    = (device half*)mid_sorted;

    half prev_out[4] = {0.0h, 0.0h, 0.0h, 0.0h};
    for (uint ci = 0u; ci < COLS_PER_GRP; ++ci) {
        const uint col = n0 + grp * COLS_PER_GRP + ci;
        if (col >= I) break;
        const ulong wg_row = ulong(e) * 2ul * I + ulong(col);
        const ulong wu_row = wg_row + ulong(I);
        device const uchar* wg_base = w13 + wg_row * (H >> 1) + gl * 16u;
        device const uchar* sg_base = s13 + wg_row * (H >> 4) + gl * 2u;
        device const uchar* wu_base = w13 + wu_row * (H >> 1) + gl * 16u;
        device const uchar* su_base = s13 + wu_row * (H >> 4) + gl * 2u;
        const bool g_a16 = ((ulong(wg_base) & 15ul) == 0ul);
        const bool u_a16 = ((ulong(wu_base) & 15ul) == 0ul);
        const bool sg_a2 = ((ulong(sg_base) & 1ul) == 0ul);
        const bool su_a2 = ((ulong(su_base) & 1ul) == 0ul);

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0u; k0 < H; k0 += 256u) {
            const uint4 raw_g = nv_load_u4_safe(wg_base + (k0 >> 1), g_a16);
            const uint4 raw_u = nv_load_u4_safe(wu_base + (k0 >> 1), u_a16);
            const uint si     = k0 >> 4;
            const uint sc_g   = sg_a2 ? uint(*(device const ushort*)(sg_base + si))
                                      : (uint(sg_base[si]) | (uint(sg_base[si + 1u]) << 8));
            const uint sc_u   = su_a2 ? uint(*(device const ushort*)(su_base + si))
                                      : (uint(su_base[si]) | (uint(su_base[si + 1u]) << 8));
            float4 g0, g1, g2, g3, u0, u1, u2, u3; float sfg, sfu;
            nv_unpack_blk16_f32_raw(uint2(raw_g.x, raw_g.y), sc_g & 0xFFu, g0, g1, g2, g3, sfg);
            nv_unpack_blk16_f32_raw(uint2(raw_u.x, raw_u.y), sc_u & 0xFFu, u0, u1, u2, u3, sfu);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(x_ptr + tok_off[r] + k0, g0, g1, g2, g3, sfg, u0, u1, u2, u3, sfu, ag[r], au[r]);
            }
            nv_unpack_blk16_f32_raw(uint2(raw_g.z, raw_g.w), sc_g >> 8, g0, g1, g2, g3, sfg);
            nv_unpack_blk16_f32_raw(uint2(raw_u.z, raw_u.w), sc_u >> 8, u0, u1, u2, u3, sfu);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(x_ptr + tok_off[r] + k0 + 16u, g0, g1, g2, g3, sfg, u0, u1, u2, u3, sfu, ag[r], au[r]);
            }
        }
        const bool is_odd  = ((ci & 1u) != 0u);
        const bool pair_ok = is_odd || (col + 1u < I);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 4u; ++r) {
            if (r < rows) {
                float gv = ag[r], uv = au[r];
                gv += simd_shuffle_xor(gv, 4u); gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
                uv += simd_shuffle_xor(uv, 4u); uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
                if (gl == 0u) {
                    const half out_h = nax_fast_situ_half(
                        gv * (gs_g * rs_arr[r]), uv * (gs_u * rs_arr[r]), wt_arr[r],
                        inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                    if (!is_odd) {
                        if (pair_ok) prev_out[r] = out_h;
                        else         m_out[ulong(s0 + r) * I + col] = out_h;
                    } else {
                        *(device half2*)(m_out + ulong(s0 + r) * I + col - 1u) = half2(prev_out[r], out_h);
                    }
                }
            }
        }
    }
}

template <uint BN, uint NT>
static inline void nax_nv_moe_dn_f16_lg4_v2(device const half*     m_ptr,
                                            device const uchar*    w2,
                                            device const uchar*    s2,
                                            device const float*    amax2,
                                            device ushort*         y_sorted,
                                            constant MoeNaxParams& p,
                                            uint e, uint s0, uint rows, uint n0,
                                            uint tid) {
    constexpr uint N_GRP        = NT >> 2;           // 32 for m64
    constexpr uint COLS_PER_GRP = BN / N_GRP;        // 2 for m64
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 2;
    const uint gl  = tid & 3u;
    const float gs2 = nv_global_scale(amax2[e], p.outer_denom) * 32.0f;
    device bfloat* y_bf = (device bfloat*)y_sorted;
    device const half* m_base = m_ptr + ulong(s0) * I + gl * 32u;

    for (uint ci = 0u; ci < COLS_PER_GRP; ci += 2u) {
        const uint col0 = n0 + grp * COLS_PER_GRP + ci;
        if (col0 >= H) break;
        const uint col1 = min(col0 + 1u, H - 1u);
        const bool ok1  = (col0 + 1u < H);
        const ulong r0  = ulong(e) * H + ulong(col0);
        const ulong r1  = ulong(e) * H + ulong(col1);
        device const uchar* w0_base = w2 + r0 * (I >> 1) + gl * 16u;
        device const uchar* s0_base = s2 + r0 * (I >> 4) + gl * 2u;
        device const uchar* w1_base = w2 + r1 * (I >> 1) + gl * 16u;
        device const uchar* s1_base = s2 + r1 * (I >> 4) + gl * 2u;
        const bool a0_16 = ((ulong(w0_base) & 15ul) == 0ul);
        const bool a1_16 = ((ulong(w1_base) & 15ul) == 0ul);
        const bool s0_a2 = ((ulong(s0_base) & 1ul) == 0ul);
        const bool s1_a2 = ((ulong(s1_base) & 1ul) == 0ul);

        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0u; k0 < I; k0 += 128u) {
            const uint4 raw0 = nv_load_u4_safe(w0_base + (k0 >> 1), a0_16);
            const uint4 raw1 = nv_load_u4_safe(w1_base + (k0 >> 1), a1_16);
            const uint si    = k0 >> 4;
            const uint sc0   = s0_a2 ? uint(*(device const ushort*)(s0_base + si))
                                     : (uint(s0_base[si]) | (uint(s0_base[si + 1u]) << 8));
            const uint sc1   = s1_a2 ? uint(*(device const ushort*)(s1_base + si))
                                     : (uint(s1_base[si]) | (uint(s1_base[si + 1u]) << 8));
            float4 g0, g1, g2, g3, u0, u1, u2, u3; float sf0, sf1;
            nv_unpack_blk16_f32_raw(uint2(raw0.x, raw0.y), sc0 & 0xFFu, g0, g1, g2, g3, sf0);
            nv_unpack_blk16_f32_raw(uint2(raw1.x, raw1.y), sc1 & 0xFFu, u0, u1, u2, u3, sf1);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(m_base + r * I + k0, g0, g1, g2, g3, sf0, u0, u1, u2, u3, sf1, a0[r], a1[r]);
            }
            nv_unpack_blk16_f32_raw(uint2(raw0.z, raw0.w), sc0 >> 8, g0, g1, g2, g3, sf0);
            nv_unpack_blk16_f32_raw(uint2(raw1.z, raw1.w), sc1 >> 8, u0, u1, u2, u3, sf1);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (r < rows) nv_dot_pair_blk16_f16(m_base + r * I + k0 + 16u, g0, g1, g2, g3, sf0, u0, u1, u2, u3, sf1, a0[r], a1[r]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 4u; ++r) {
            if (r < rows) {
                float v0 = a0[r], v1 = a1[r];
                v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
                v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
                if (gl == 0u) {
                    const ulong base = ulong(s0 + r) * H + col0;
                    if (ok1) *(device bfloat2*)(y_bf + base) = bfloat2(bfloat(v0 * gs2), bfloat(v1 * gs2));
                    else     y_bf[base] = bfloat(v0 * gs2);
                }
            }
        }
    }
}

#define DEFINE_NAX_NV_MOE_F16_M64_HYB_V2(GU_NAME, DN_NAME, REG_CUT)                              \
kernel void GU_NAME(device const ushort*   x_half     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    device const float*    row_scales [[buffer(10)]],                            \
                    constant MoeNaxParams& p          [[buffer(11)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    const uint n_cols    = (I + 31u) >> 5;                                                       \
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                    \
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint n0        = col_idx * 32u;                                                        \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    if (rows <= REG_CUT && (H & 255u) == 0u) {                                                   \
        nax_nv_moe_gu_f16_lg8_v2<32u, 128u>((device const half*)x_half, pairs, w13, s13, amax13, expert_wts,\
                                            mid_sorted, row_scales, p, e, s0, rows, n0, tid);    \
        return;                                                                                  \
    }                                                                                            \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_impl<64u, true, 64u>(x_half, pairs, off, tiles, w13, s13, amax13,           \
                                          expert_wts, mid_sorted, tile_map, row_scales, p,       \
                                          Ws, tg, tid, sg, lane);                                \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    const uint n_cols    = (H + 63u) >> 6;                                                       \
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                    \
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint n0        = col_idx * 64u;                                                        \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    if (rows <= REG_CUT && (I & 127u) == 0u) {                                                   \
        nax_nv_moe_dn_f16_lg4_v2<64u, 128u>((device const half*)mid_sorted, w2, s2, amax2, y_sorted, p, e, s0, rows, n0, tid);\
        return;                                                                                  \
    }                                                                                            \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_impl<64u, true, 64u>(mid_sorted, pairs, off, tiles, w2, s2, amax2,          \
                                          y_sorted, tile_map, p, Ws, tg, tid, sg, lane);         \
}

DEFINE_NAX_NV_MOE_F16_M64_HYB_V2(nax_nv_moe_gu_f16_m64_r4v2, nax_nv_moe_dn_f16_m64_r4v2, 4u)

// ============================================================================
// 10c. v0.9.0 Goldmine 1: Exact-FP32 LUT Reg-GEMV + LUT-Decode NAX (`M64R6v3`)
// ============================================================================
static inline void nv_unpack_blk16_h2_lut(uint2 raw, thread half2 (&w)[8]) {
    w[0] = kNvE2m1PairLut[(raw.x      ) & 0xFFu];
    w[1] = kNvE2m1PairLut[(raw.x >>  8) & 0xFFu];
    w[2] = kNvE2m1PairLut[(raw.x >> 16) & 0xFFu];
    w[3] = kNvE2m1PairLut[(raw.x >> 24)        ];
    w[4] = kNvE2m1PairLut[(raw.y      ) & 0xFFu];
    w[5] = kNvE2m1PairLut[(raw.y >>  8) & 0xFFu];
    w[6] = kNvE2m1PairLut[(raw.y >> 16) & 0xFFu];
    w[7] = kNvE2m1PairLut[(raw.y >> 24)        ];
}

static inline void nv_f32_dot16_pair_h2(device const half* xp,
                                        const thread half2 (&wg)[8], float sfg,
                                        const thread half2 (&wu)[8], float sfu,
                                        thread float& ag, thread float& au) {
    const uint4 xa = *(device const uint4*)(xp);
    const uint4 xb = *(device const uint4*)(xp + 8u);
    const float2 x0 = float2(as_type<half2>(xa.x)), x1 = float2(as_type<half2>(xa.y));
    const float2 x2 = float2(as_type<half2>(xa.z)), x3 = float2(as_type<half2>(xa.w));
    const float2 x4 = float2(as_type<half2>(xb.x)), x5 = float2(as_type<half2>(xb.y));
    const float2 x6 = float2(as_type<half2>(xb.z)), x7 = float2(as_type<half2>(xb.w));
    float2 pg = float2(wg[0]) * x0;
    pg = fma(float2(wg[1]), x1, pg); pg = fma(float2(wg[2]), x2, pg); pg = fma(float2(wg[3]), x3, pg);
    pg = fma(float2(wg[4]), x4, pg); pg = fma(float2(wg[5]), x5, pg); pg = fma(float2(wg[6]), x6, pg);
    pg = fma(float2(wg[7]), x7, pg);
    float2 pu = float2(wu[0]) * x0;
    pu = fma(float2(wu[1]), x1, pu); pu = fma(float2(wu[2]), x2, pu); pu = fma(float2(wu[3]), x3, pu);
    pu = fma(float2(wu[4]), x4, pu); pu = fma(float2(wu[5]), x5, pu); pu = fma(float2(wu[6]), x6, pu);
    pu = fma(float2(wu[7]), x7, pu);
    ag = fma(pg.x + pg.y, sfg, ag);
    au = fma(pu.x + pu.y, sfu, au);
}

// Exact-FP32 LUT Reg-GEMV GU core (`128T`, `OUT_N = 32`, 2 cols per LG=8 group -> 128B coalesced, half2 stores!)
template <uint MAX_Q, bool USE_LUT, bool ANTI_FTZ = false>
inline void nv_moe_gu_f16_lutf32_core(device const ushort*   x_half,
                                      device const int*      pairs,
                                      device const uchar*    w13,
                                      device const uchar*    s13,
                                      device const float*    amax13,
                                      device const float*    expert_wts,
                                      device ushort*         mid_sorted,
                                      device const float*    row_scales,
                                      constant MoeNaxParams& p,
                                      uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 3; // 0..15
    const uint gl  = tid & 7u; // 0..7

    uint  tok_off[MAX_Q];
    float wt_arr[MAX_Q], rs_arr[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < MAX_Q; ++r) {
        const uint rcl = min(r, rows - 1u);
        const uint pid = uint(pairs[s0 + rcl]);
        const uint tok = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
        tok_off[r] = tok * H + gl * 32u;
        wt_arr[r]  = expert_wts[pid];
        rs_arr[r]  = row_scales[tok];
    }

    const bool  amax_pair = (p.flags & 1u) != 0u;
    const float sc_mul    = ANTI_FTZ ? 16.0f : 256.0f;
    const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * sc_mul;
    const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * sc_mul;
    const float inv_gc    = precise::divide(1.0f, p.gate_cap);
    const float inv_uc    = precise::divide(1.0f, p.up_cap);
    device const half* x_ptr = (device const half*)x_half;
    device half*       m_out = (device half*)mid_sorted;

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        half prev_out[Q];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) prev_out[r] = 0.0h;

        for (uint ci = 0u; ci < 2u; ++ci) {
            const uint col = n0 + grp * 2u + ci;
            if (col >= I) break;
            const ulong wg_row = ulong(e) * 2ul * I + ulong(col);
            const ulong wu_row = wg_row + ulong(I);
            device const uchar* wg_base = w13 + wg_row * (H >> 1) + gl * 16u;
            device const uchar* sg_base = s13 + wg_row * (H >> 4) + gl * 2u;
            device const uchar* wu_base = w13 + wu_row * (H >> 1) + gl * 16u;
            device const uchar* su_base = s13 + wu_row * (H >> 4) + gl * 2u;
            const bool g_a16 = ((ulong(wg_base) & 15ul) == 0ul);
            const bool u_a16 = ((ulong(wu_base) & 15ul) == 0ul);
            const bool sg_a2 = ((ulong(sg_base) & 1ul) == 0ul);
            const bool su_a2 = ((ulong(su_base) & 1ul) == 0ul);

            float ag[Q], au[Q];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < Q; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

            uint4 raw_g = nv_load_u4_safe(wg_base, g_a16);
            uint4 raw_u = nv_load_u4_safe(wu_base, u_a16);
            uint  sc_g  = sg_a2 ? uint(*(device const ushort*)(sg_base))
                                : (uint(sg_base[0]) | (uint(sg_base[1]) << 8));
            uint  sc_u  = su_a2 ? uint(*(device const ushort*)(su_base))
                                : (uint(su_base[0]) | (uint(su_base[1]) << 8));

            for (uint k0 = 0u; k0 < H; k0 += 256u) {
                uint4 raw_gn = uint4(0u), raw_un = uint4(0u);
                uint  sc_gn  = 0u,        sc_un  = 0u;
                const uint k_nxt = k0 + 256u;
                if (k_nxt < H) {
                    raw_gn = nv_load_u4_safe(wg_base + (k_nxt >> 1), g_a16);
                    raw_un = nv_load_u4_safe(wu_base + (k_nxt >> 1), u_a16);
                    const uint sin = k_nxt >> 4;
                    sc_gn = sg_a2 ? uint(*(device const ushort*)(sg_base + sin))
                                  : (uint(sg_base[sin]) | (uint(sg_base[sin + 1u]) << 8));
                    sc_un = su_a2 ? uint(*(device const ushort*)(su_base + sin))
                                  : (uint(su_base[sin]) | (uint(su_base[sin + 1u]) << 8));
                }
                if constexpr (USE_LUT) {
                    half2 wg[8], wu[8];
                    const float sfg0 = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc_g & 0xFFu])) : nv_e4m3_scale(sc_g & 0xFFu);
                    const float sfu0 = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc_u & 0xFFu])) : nv_e4m3_scale(sc_u & 0xFFu);
                    nv_unpack_blk16_h2_lut(uint2(raw_g.x, raw_g.y), wg);
                    nv_unpack_blk16_h2_lut(uint2(raw_u.x, raw_u.y), wu);
                    _Pragma("clang loop unroll(full)")
                    for (uint r = 0u; r < Q; ++r) {
                        nv_f32_dot16_pair_h2(x_ptr + tok_off[r] + k0, wg, sfg0, wu, sfu0, ag[r], au[r]);
                    }
                    const float sfg1 = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc_g >> 8])) : nv_e4m3_scale(sc_g >> 8);
                    const float sfu1 = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc_u >> 8])) : nv_e4m3_scale(sc_u >> 8);
                    nv_unpack_blk16_h2_lut(uint2(raw_g.z, raw_g.w), wg);
                    nv_unpack_blk16_h2_lut(uint2(raw_u.z, raw_u.w), wu);
                    _Pragma("clang loop unroll(full)")
                    for (uint r = 0u; r < Q; ++r) {
                        nv_f32_dot16_pair_h2(x_ptr + tok_off[r] + k0 + 16u, wg, sfg1, wu, sfu1, ag[r], au[r]);
                    }
                } else {
                    float4 g0, g1, g2, g3, u0, u1, u2, u3; float sfg, sfu;
                    nv_unpack_blk16_f32_raw(uint2(raw_g.x, raw_g.y), sc_g & 0xFFu, g0, g1, g2, g3, sfg);
                    nv_unpack_blk16_f32_raw(uint2(raw_u.x, raw_u.y), sc_u & 0xFFu, u0, u1, u2, u3, sfu);
                    _Pragma("clang loop unroll(full)")
                    for (uint r = 0u; r < Q; ++r) {
                        nv_dot_pair_blk16_f16(x_ptr + tok_off[r] + k0, g0, g1, g2, g3, sfg, u0, u1, u2, u3, sfu, ag[r], au[r]);
                    }
                    nv_unpack_blk16_f32_raw(uint2(raw_g.z, raw_g.w), sc_g >> 8, g0, g1, g2, g3, sfg);
                    nv_unpack_blk16_f32_raw(uint2(raw_u.z, raw_u.w), sc_u >> 8, u0, u1, u2, u3, sfu);
                    _Pragma("clang loop unroll(full)")
                    for (uint r = 0u; r < Q; ++r) {
                        nv_dot_pair_blk16_f16(x_ptr + tok_off[r] + k0 + 16u, g0, g1, g2, g3, sfg, u0, u1, u2, u3, sfu, ag[r], au[r]);
                    }
                }
                raw_g = raw_gn; raw_u = raw_un; sc_g = sc_gn; sc_u = sc_un;
            }

            const bool is_odd  = (ci != 0u);
            const bool pair_ok = is_odd || (col + 1u < I);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < Q; ++r) {
                if (Q <= 4u || r < rows) {
                    float gv = ag[r], uv = au[r];
                    gv += simd_shuffle_xor(gv, 4u); gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
                    uv += simd_shuffle_xor(uv, 4u); uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
                    if (gl == 0u) {
                        const half out_h = nax_fast_situ_half(
                            gv * (gs_g * rs_arr[r]), uv * (gs_u * rs_arr[r]), wt_arr[r],
                            inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                        if (!is_odd) {
                            if (pair_ok) prev_out[r] = out_h;
                            else         m_out[ulong(s0 + r) * I + col] = out_h;
                        } else {
                            *(device half2*)(m_out + ulong(s0 + r) * I + col - 1u) = half2(prev_out[r], out_h);
                        }
                    }
                }
            }
        }
    };

    if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
    else if constexpr (MAX_Q <= 3u) run_q(integral_constant<uint, 3u>{});
    else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u) run_q(integral_constant<uint, 5u>{});
    else if constexpr (MAX_Q <= 6u) run_q(integral_constant<uint, 6u>{});
    else {
        if (rows == 6u)  run_q(integral_constant<uint, 6u>{});
        else             run_q(integral_constant<uint, MAX_Q>{});
    }
}

// Exact-FP32 LUT Reg-GEMV DN core (`128T`, `BN = 64`, 2 cols per LG=4 group -> exact on I=1152=9*128, bfloat2 stores!)
template <uint MAX_Q, bool USE_LUT, bool ANTI_FTZ = false>
inline void nv_moe_dn_f16_lutf32_core(device const ushort*   mid_sorted,
                                      device const uchar*    w2,
                                      device const uchar*    s2,
                                      device const float*    amax2,
                                      device ushort*         y_sorted,
                                      constant MoeNaxParams& p,
                                      uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp  = tid >> 2; // 0..31
    const uint gl   = tid & 3u; // 0..3
    const uint col0 = n0 + grp * 2u;
    if (col0 >= H) return;

    const uint col1 = min(col0 + 1u, H - 1u);
    const bool ok1  = (col0 + 1u < H);
    const ulong r0  = ulong(e) * H + ulong(col0);
    const ulong r1  = ulong(e) * H + ulong(col1);
    device const uchar* w0_base = w2 + r0 * (I >> 1) + gl * 16u;
    device const uchar* s0_base = s2 + r0 * (I >> 4) + gl * 2u;
    device const uchar* w1_base = w2 + r1 * (I >> 1) + gl * 16u;
    device const uchar* s1_base = s2 + r1 * (I >> 4) + gl * 2u;
    const bool a0_16 = ((ulong(w0_base) & 15ul) == 0ul);
    const bool a1_16 = ((ulong(w1_base) & 15ul) == 0ul);
    const bool s0_a2 = ((ulong(s0_base) & 1ul) == 0ul);
    const bool s1_a2 = ((ulong(s1_base) & 1ul) == 0ul);

    const float gs2 = nv_global_scale(amax2[e], p.outer_denom) * (ANTI_FTZ ? 2.0f : 32.0f);
    device const half* m_base = (device const half*)mid_sorted + ulong(s0) * I + gl * 32u;
    device bfloat*     y_bf   = (device bfloat*)y_sorted;

    uint m_off[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < MAX_Q; ++r) m_off[r] = min(r, rows - 1u) * I;

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        float a0[Q], a1[Q];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

        uint4 raw0 = nv_load_u4_safe(w0_base, a0_16);
        uint4 raw1 = nv_load_u4_safe(w1_base, a1_16);
        uint  sc0  = s0_a2 ? uint(*(device const ushort*)(s0_base))
                           : (uint(s0_base[0]) | (uint(s0_base[1]) << 8));
        uint  sc1  = s1_a2 ? uint(*(device const ushort*)(s1_base))
                           : (uint(s1_base[0]) | (uint(s1_base[1]) << 8));

        for (uint k0 = 0u; k0 < I; k0 += 128u) {
            uint4 raw0n = uint4(0u), raw1n = uint4(0u);
            uint  sc0n  = 0u,        sc1n  = 0u;
            const uint k_nxt = k0 + 128u;
            if (k_nxt < I) {
                raw0n = nv_load_u4_safe(w0_base + (k_nxt >> 1), a0_16);
                raw1n = nv_load_u4_safe(w1_base + (k_nxt >> 1), a1_16);
                const uint sin = k_nxt >> 4;
                sc0n = s0_a2 ? uint(*(device const ushort*)(s0_base + sin))
                             : (uint(s0_base[sin]) | (uint(s0_base[sin + 1u]) << 8));
                sc1n = s1_a2 ? uint(*(device const ushort*)(s1_base + sin))
                             : (uint(s1_base[sin]) | (uint(s1_base[sin + 1u]) << 8));
            }
            if constexpr (USE_LUT) {
                half2 w0h[8], w1h[8];
                const float sf0a = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc0 & 0xFFu])) : nv_e4m3_scale(sc0 & 0xFFu);
                const float sf1a = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc1 & 0xFFu])) : nv_e4m3_scale(sc1 & 0xFFu);
                nv_unpack_blk16_h2_lut(uint2(raw0.x, raw0.y), w0h);
                nv_unpack_blk16_h2_lut(uint2(raw1.x, raw1.y), w1h);
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < Q; ++r) {
                    nv_f32_dot16_pair_h2(m_base + m_off[r] + k0, w0h, sf0a, w1h, sf1a, a0[r], a1[r]);
                }
                const float sf0b = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc0 >> 8])) : nv_e4m3_scale(sc0 >> 8);
                const float sf1b = ANTI_FTZ ? float(as_type<half>(kNvE4m3HalfM4[sc1 >> 8])) : nv_e4m3_scale(sc1 >> 8);
                nv_unpack_blk16_h2_lut(uint2(raw0.z, raw0.w), w0h);
                nv_unpack_blk16_h2_lut(uint2(raw1.z, raw1.w), w1h);
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < Q; ++r) {
                    nv_f32_dot16_pair_h2(m_base + m_off[r] + k0 + 16u, w0h, sf0b, w1h, sf1b, a0[r], a1[r]);
                }
            } else {
                float4 g0, g1, g2, g3, u0, u1, u2, u3; float sf0, sf1;
                nv_unpack_blk16_f32_raw(uint2(raw0.x, raw0.y), sc0 & 0xFFu, g0, g1, g2, g3, sf0);
                nv_unpack_blk16_f32_raw(uint2(raw1.x, raw1.y), sc1 & 0xFFu, u0, u1, u2, u3, sf1);
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < Q; ++r) {
                    nv_dot_pair_blk16_f16(m_base + m_off[r] + k0, g0, g1, g2, g3, sf0, u0, u1, u2, u3, sf1, a0[r], a1[r]);
                }
                nv_unpack_blk16_f32_raw(uint2(raw0.z, raw0.w), sc0 >> 8, g0, g1, g2, g3, sf0);
                nv_unpack_blk16_f32_raw(uint2(raw1.z, raw1.w), sc1 >> 8, u0, u1, u2, u3, sf1);
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < Q; ++r) {
                    nv_dot_pair_blk16_f16(m_base + m_off[r] + k0 + 16u, g0, g1, g2, g3, sf0, u0, u1, u2, u3, sf1, a0[r], a1[r]);
                }
            }
            raw0 = raw0n; raw1 = raw1n; sc0 = sc0n; sc1 = sc1n;
        }

        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            if (Q <= 4u || r < rows) {
                float v0 = a0[r], v1 = a1[r];
                v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
                v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
                if (gl == 0u) {
                    const ulong base = ulong(s0 + r) * H + col0;
                    if (ok1) *(device bfloat2*)(y_bf + base) = bfloat2(bfloat(v0 * gs2), bfloat(v1 * gs2));
                    else     y_bf[base] = bfloat(v0 * gs2);
                }
            }
        }
    };

    if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
    else if constexpr (MAX_Q <= 3u) run_q(integral_constant<uint, 3u>{});
    else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u) run_q(integral_constant<uint, 5u>{});
    else if constexpr (MAX_Q <= 6u) run_q(integral_constant<uint, 6u>{});
    else {
        if (rows == 6u)  run_q(integral_constant<uint, 6u>{});
        else             run_q(integral_constant<uint, MAX_Q>{});
    }
}

// Single-dispatch monolithic `M64R6v3`: exact-FP32 LUT reg-GEMV (`rows <= 6`) + LUT-decode BK=64 NAX (`rows > 6`)
#define DEFINE_NAX_NV_MOE_F16_M64_V3(GU_NAME, DN_NAME, REG_CUT)                                  \
kernel void GU_NAME(device const ushort*   x_half     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    device const float*    row_scales [[buffer(10)]],                            \
                    constant MoeNaxParams& p          [[buffer(11)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    const uint n_cols    = (I + 31u) >> 5;                                                       \
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                    \
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint n0        = col_idx * 32u;                                                        \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    if (rows <= (REG_CUT) && (H & 255u) == 0u) {                                                 \
        nv_moe_gu_f16_lutf32_core<(REG_CUT), true>(x_half, pairs, w13, s13, amax13, expert_wts,  \
                                                   mid_sorted, row_scales, p, e, s0, rows, n0, tid);\
        return;                                                                                  \
    }                                                                                            \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_impl<64u, true, 64u, true>(x_half, pairs, off, tiles, w13, s13, amax13,     \
                                                expert_wts, mid_sorted, tile_map, row_scales, p, \
                                                Ws, tg, tid, sg, lane);                          \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    const uint n_cols    = (H + 63u) >> 6;                                                       \
    const uint gx        = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;                    \
    const uint col_idx   = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint tile_idx  = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint n0        = col_idx * 64u;                                                        \
    const uint num_tiles = uint(tiles[p.num_experts]);                                           \
    uint e, s0, rows;                                                                            \
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;\
    if (rows <= (REG_CUT) && (I & 127u) == 0u) {                                                 \
        nv_moe_dn_f16_lutf32_core<(REG_CUT), true>(mid_sorted, w2, s2, amax2, y_sorted, p,       \
                                                   e, s0, rows, n0, tid);                        \
        return;                                                                                  \
    }                                                                                            \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_impl<64u, true, 64u, true>(mid_sorted, pairs, off, tiles, w2, s2, amax2,    \
                                                y_sorted, tile_map, p, Ws, tg, tid, sg, lane);   \
}

DEFINE_NAX_NV_MOE_F16_M64_V3(nax_nv_moe_gu_f16_m64_r6v3, nax_nv_moe_dn_f16_m64_r6v3, 6u)

// ============================================================================
// 10d. v0.11.0 Target 1: R=8..64 Fused Prep + 2-Bucket Zero-Barrier Split
//      (`0 B` TG SRAM Sparse LUT Reg-GEMV -> 32/32 SGs/core + `8 KiB` DB BK=32
//       LUT NAX Hot -> 16 SGs/core!) & `8 KiB` Monolithic `M64R6k32`
// ============================================================================
struct MoeSplitPrepParams {
    uint num_rows;
    uint num_experts;
    uint topk;
    uint tile_m;
    uint grid_x_gu;
    uint grid_x_dn;
    uint max_tiles_each;
    uint gx_swizzle;
    uint reg_cut;
    uint hidden_size;
    uint rows_per_tg;
    uint flags; // bit0: cast_half
};

kernel void nax_moe_prep_split_f16(device const int*            expert_ids  [[buffer(0)]],
                                   device int*                  pairs       [[buffer(1)]],
                                   device int*                  off         [[buffer(2)]],
                                   device int*                  tiles       [[buffer(3)]],
                                   device uint2*                tile_map_lo [[buffer(4)]],
                                   device uint2*                tile_map_hi [[buffer(5)]],
                                   device IndirectGridArgs*     ind_args    [[buffer(6)]],
                                   device int*                  inv_perm    [[buffer(7)]],
                                   device const ushort*         mlp_in      [[buffer(8)]],
                                   device half*                 x_half      [[buffer(9)]],
                                   device float*                row_scales  [[buffer(10)]],
                                   constant MoeSplitPrepParams& p           [[buffer(11)]],
                                   uint tg   [[threadgroup_position_in_grid]],
                                   uint tid  [[thread_index_in_threadgroup]],
                                   uint nt   [[threads_per_threadgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (tg > 0u) {
        if ((p.flags & 1u) != 0u && sg < p.rows_per_tg) {
            const uint row = (tg - 1u) * p.rows_per_tg + sg;
            nax_cast_bf16_to_half_rowscale_impl(mlp_in, nullptr, x_half, row_scales,
                                                uint4(p.num_rows, p.hidden_size, 0u, p.num_rows),
                                                row, lane);
        }
        return;
    }

    threadgroup atomic_uint sg_cnt[8][128];
    threadgroup uint        sg_off[8][128];
    threadgroup uint        s_sg_o[4];
    threadgroup uint        s_sg_t[4];
    threadgroup uint        s_sg_lo[4];
    threadgroup uint        s_sg_hi[4];

    const uint E    = min(p.num_experts, 128u);
    const uint P    = p.num_rows * p.topk;
    const uint TM   = p.tile_m;
    const uint n_sg = min(max(nt >> 5, 1u), 8u);

    for (uint idx = tid; idx < n_sg * 128u; idx += nt) {
        atomic_store_explicit(&sg_cnt[idx >> 7][idx & 127u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint i_start = (sg < n_sg) ? uint((ulong(sg) * P) / n_sg) : P;
    const uint i_end   = (sg < n_sg) ? uint((ulong(sg + 1u) * P) / n_sg) : P;
    for (uint i = i_start + lane; i < i_end; i += 32u) {
        const int id = expert_ids[i];
        if (id >= 0 && uint(id) < E) {
            atomic_fetch_add_explicit(&sg_cnt[sg][uint(id)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = 0u, nt_e = 0u, n_lo_e = 0u, n_hi_e = 0u;
    uint pre_o = 0u, pre_t = 0u, pre_lo = 0u, pre_hi = 0u;
    uint sg_pre[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const bool lpt_sort = ((p.flags & 8u) != 0u) && (p.reg_cut == 0u);
    const uint lpt_b0   = (TM >= 128u) ? 64u : 16u;
    const uint lpt_b1   = (TM >= 128u) ? 32u : 6u;
    if (tid < 128u) {
        if (tid < E) {
            uint run = 0u;
            for (uint s = 0u; s < n_sg; ++s) {
                sg_pre[s] = run;
                run += atomic_load_explicit(&sg_cnt[s][tid], memory_order_relaxed);
            }
            c = run;
        }
        nt_e = (c + TM - 1u) / TM;
        if (nt_e > 0u) {
            const uint full_t = c / TM;
            const uint rem_r  = c - full_t * TM;
            if (lpt_sort) {
                n_hi_e = full_t + ((rem_r > lpt_b0) ? 1u : 0u);
                n_lo_e = (rem_r > lpt_b1 && rem_r <= lpt_b0) ? 1u : 0u;
            } else if (p.reg_cut == 0u) {
                n_hi_e = nt_e;
            } else {
                if (TM <= p.reg_cut) {
                    n_lo_e = nt_e;
                } else {
                    n_hi_e = full_t;
                    if (rem_r > 0u) {
                        if (rem_r <= p.reg_cut) n_lo_e = 1u;
                        else                    n_hi_e += 1u;
                    }
                }
            }
        }
        pre_o  = simd_prefix_exclusive_sum(c);
        const uint tot_o  = simd_sum(c);
        pre_t  = simd_prefix_exclusive_sum(nt_e);
        const uint tot_t  = simd_sum(nt_e);
        pre_lo = simd_prefix_exclusive_sum(n_lo_e);
        const uint tot_lo = simd_sum(n_lo_e);
        pre_hi = simd_prefix_exclusive_sum(n_hi_e);
        const uint tot_hi = simd_sum(n_hi_e);
        if (lane == 0u) {
            s_sg_o[sg]  = tot_o;
            s_sg_t[sg]  = tot_t;
            s_sg_lo[sg] = tot_lo;
            s_sg_hi[sg] = tot_hi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        uint base_o = 0u, all_o = 0u, base_t = 0u, all_t = 0u;
        uint base_lo = 0u, all_lo = 0u, base_hi = 0u, all_hi = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
            if (s < sg) {
                base_o  += s_sg_o[s];
                base_t  += s_sg_t[s];
                base_lo += s_sg_lo[s];
                base_hi += s_sg_hi[s];
            }
            all_o  += s_sg_o[s];
            all_t  += s_sg_t[s];
            all_lo += s_sg_lo[s];
            all_hi += s_sg_hi[s];
        }
        const uint o_e  = base_o  + pre_o;
        const uint t_e  = base_t  + pre_t;
        uint lo_cur     = base_lo + pre_lo;
        uint hi_cur     = base_hi + pre_hi;
        uint b2_cur     = (t_e - hi_cur - lo_cur) + all_hi + all_lo;
        if (tid < E) {
            off[tid]   = int(o_e);
            tiles[tid] = int(t_e);
            for (uint s = 0u; s < n_sg; ++s) {
                sg_off[s][tid] = o_e + sg_pre[s];
            }
            for (uint lt = 0u; lt < nt_e; ++lt) {
                const uint s0_lt   = o_e + lt * TM;
                const uint rows_lt = min(TM, (o_e + c) - s0_lt);
                const uint2 ent    = uint2(tid | (rows_lt << 16), s0_lt);
                if ((p.flags & 2u) != 0u) {
                    uint ti = t_e + lt;
                    if (lpt_sort && all_t <= p.max_tiles_each) {
                        if (rows_lt > lpt_b0)      ti = hi_cur++;
                        else if (rows_lt > lpt_b1) ti = all_hi + lo_cur++;
                        else                       ti = b2_cur++;
                    }
                    if (ti < p.max_tiles_each) tile_map_hi[ti] = ent;
                } else if (lpt_sort) {
                    uint dst_i;
                    if (rows_lt > lpt_b0)      { dst_i = hi_cur++; }
                    else if (rows_lt > lpt_b1) { dst_i = all_hi + lo_cur++; }
                    else                       { dst_i = b2_cur++; }
                    if (dst_i < p.max_tiles_each) tile_map_hi[1u + dst_i] = ent;
                } else if (p.reg_cut > 0u && rows_lt <= p.reg_cut) {
                    if (lo_cur < p.max_tiles_each) tile_map_lo[1u + lo_cur] = ent;
                    ++lo_cur;
                } else {
                    if (hi_cur < p.max_tiles_each) tile_map_hi[1u + hi_cur] = ent;
                    ++hi_cur;
                }
            }
        }
        if (tid == 0u) {
            off[E]   = int(all_o);
            tiles[E] = int(all_t);
            if ((p.flags & 2u) != 0u) {
                const uint gy = max(all_t, 1u);
                if (p.gx_swizzle > 0u) {
                    const uint gx = p.gx_swizzle;
                    const uint tg_groups = (gy + gx - 1u) / gx;
                    ind_args[0] = IndirectGridArgs{gx, tg_groups * p.grid_x_gu, 1u, 0u};
                    ind_args[1] = IndirectGridArgs{gx, tg_groups * p.grid_x_dn, 1u, 0u};
                } else {
                    ind_args[0] = IndirectGridArgs{p.grid_x_gu, gy, 1u, 0u};
                    ind_args[1] = IndirectGridArgs{p.grid_x_dn, gy, 1u, 0u};
                }
            } else {
                const uint eff_lo = lpt_sort ? 0u : min(all_lo, p.max_tiles_each);
                const uint eff_hi = min(lpt_sort ? all_t : all_hi, p.max_tiles_each);
                const uint gx_req = ((p.flags & 16u) != 0u) ? ((eff_hi <= 56u) ? 0u : p.gx_swizzle) : p.gx_swizzle;
                const uint gx_lo  = (eff_lo == 0u || p.gx_swizzle == 0u) ? 0u : min(p.gx_swizzle, eff_lo);
                const uint gx_hi  = (eff_hi == 0u || gx_req == 0u)       ? 0u : min(gx_req, eff_hi);
                const uint tot_t  = eff_lo + eff_hi;
                const uint tot_pk = ((p.flags & 4u) != 0u) ? (tot_t << 16) : 0u;
                if (p.reg_cut > 0u) tile_map_lo[0] = uint2(eff_lo, gx_lo | tot_pk);
                tile_map_hi[0] = uint2(eff_hi, gx_hi | tot_pk);

                if (eff_lo == 0u) {
                    ind_args[0] = IndirectGridArgs{0u, 0u, 0u, 0u};
                    ind_args[1] = IndirectGridArgs{0u, 0u, 0u, 0u};
                } else if (gx_lo > 0u) {
                    const uint g_lo = (eff_lo + gx_lo - 1u) / gx_lo;
                    ind_args[0] = IndirectGridArgs{gx_lo, g_lo * p.grid_x_gu, 1u, 0u};
                    ind_args[1] = IndirectGridArgs{gx_lo, g_lo * p.grid_x_dn, 1u, 0u};
                } else {
                    ind_args[0] = IndirectGridArgs{p.grid_x_gu, eff_lo, 1u, 0u};
                    ind_args[1] = IndirectGridArgs{p.grid_x_dn, eff_lo, 1u, 0u};
                }
                if (eff_hi == 0u) {
                    ind_args[2] = IndirectGridArgs{0u, 0u, 0u, 0u};
                    ind_args[3] = (((p.flags & 4u) != 0u) && (tot_t == 0u))
                                ? IndirectGridArgs{p.grid_x_dn, 1u, 1u, 0u}
                                : IndirectGridArgs{0u, 0u, 0u, 0u};
                } else if (gx_hi > 0u) {
                    const uint g_hi = (eff_hi + gx_hi - 1u) / gx_hi;
                    ind_args[2] = IndirectGridArgs{gx_hi, g_hi * p.grid_x_gu, 1u, 0u};
                    ind_args[3] = IndirectGridArgs{gx_hi, g_hi * p.grid_x_dn, 1u, 0u};
                } else {
                    ind_args[2] = IndirectGridArgs{p.grid_x_gu, eff_hi, 1u, 0u};
                    ind_args[3] = IndirectGridArgs{p.grid_x_dn, eff_hi, 1u, 0u};
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < n_sg) {
        for (uint base = i_start; base < i_end; base += 32u) {
            const uint i      = base + lane;
            const int  id_raw = (i < i_end) ? expert_ids[i] : -1;
            const int  id     = (id_raw >= 0 && uint(id_raw) < E) ? id_raw : -1;
            uint my_rank = 0u, tot = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 32u; ++j) {
                const int  other = simd_shuffle(id, j);
                const bool eq    = (id >= 0) && (other == id);
                my_rank += uint(eq && (j < lane));
                tot     += uint(eq);
            }
            const uint dst_base = (id >= 0) ? sg_off[sg][uint(id)] : 0u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (id >= 0) {
                const uint dst = dst_base + my_rank;
                pairs[dst]  = int(i);
                inv_perm[i] = int(dst);
                if (my_rank + 1u == tot) {
                    sg_off[sg][uint(id)] = dst_base + tot;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// v0.11.0 Target 1: Monolithic `M64R*v4` — Fused Prep (`tile_map_hi` w/ exact `gx_hi`, 4 disp/layer!) +
// Exact-FP32 LUT Reg-GEMV (`rows <= REG_CUT`) + Zero-Bank-Conflict XOR-Swizzled `BK=64` DB LUT NAX!
#define DEFINE_NAX_NV_MOE_F16_M64_V4(GU_NAME, DN_NAME, REG_CUT)                                  \
kernel void GU_NAME(device const ushort*   x_half     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const uchar*    w13        [[buffer(2)]],                             \
                    device const uchar*    s13        [[buffer(3)]],                             \
                    device const float*    amax13     [[buffer(4)]],                             \
                    device const float*    expert_wts [[buffer(5)]],                             \
                    device ushort*         mid_sorted [[buffer(6)]],                             \
                    device const uint2*    tile_map   [[buffer(7)]],                             \
                    device const float*    row_scales [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint2 hdr      = tile_map[0];                                                          \
    const uint  num_t    = hdr.x;                                                                \
    const uint  gx       = hdr.y & 0xFFFFu;                                                      \
    const uint  n_cols   = (p.inter_size + 31u) >> 5;                                            \
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint  n0       = col_idx * 32u;                                                        \
    if (n0 >= p.inter_size || tile_idx >= num_t) return;                                         \
    const uint2 tm   = tile_map[1u + tile_idx];                                                  \
    const uint  e    = tm.x & 0xFFFFu;                                                           \
    const uint  rows = tm.x >> 16;                                                               \
    const uint  s0   = tm.y;                                                                     \
    if (rows <= (REG_CUT) && (p.hidden_size & 255u) == 0u) {                                     \
        nv_moe_gu_f16_lutf32_core<(REG_CUT), true, true>(x_half, pairs, w13, s13, amax13, expert_wts,\
                                                         mid_sorted, row_scales, p, e, s0, rows, n0, tid);\
        return;                                                                                  \
    }                                                                                            \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_swz64_core<64u, true, true>(x_half, pairs, w13, s13, amax13, expert_wts,    \
                                                 mid_sorted, row_scales, p, Ws, e, s0, rows, n0, \
                                                 tid, sg, lane);                                 \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const uchar*    w2         [[buffer(1)]],                             \
                    device const uchar*    s2         [[buffer(2)]],                             \
                    device const float*    amax2      [[buffer(3)]],                             \
                    device ushort*         y_sorted   [[buffer(4)]],                             \
                    device const uint2*    tile_map   [[buffer(5)]],                             \
                    constant MoeNaxParams& p          [[buffer(6)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint2 hdr      = tile_map[0];                                                          \
    const uint  num_t    = hdr.x;                                                                \
    const uint  gx       = hdr.y;                                                                \
    const uint  n_cols   = (p.hidden_size + 63u) >> 6;                                           \
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint  n0       = col_idx * 64u;                                                        \
    if (n0 >= p.hidden_size || tile_idx >= num_t) return;                                        \
    const uint2 tm   = tile_map[1u + tile_idx];                                                  \
    const uint  e    = tm.x & 0xFFFFu;                                                           \
    const uint  rows = tm.x >> 16;                                                               \
    const uint  s0   = tm.y;                                                                     \
    if (rows <= (REG_CUT) && (p.inter_size & 127u) == 0u) {                                      \
        nv_moe_dn_f16_lutf32_core<(REG_CUT), true, true>(mid_sorted, w2, s2, amax2, y_sorted, p, \
                                                         e, s0, rows, n0, tid);                  \
        return;                                                                                  \
    }                                                                                            \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_swz64_core<64u, true, true>(mid_sorted, w2, s2, amax2, y_sorted, p,         \
                                                 Ws, e, s0, rows, n0, tid, sg, lane);            \
}

DEFINE_NAX_NV_MOE_F16_M64_V4(nax_nv_moe_gu_f16_m64_r6v4, nax_nv_moe_dn_f16_m64_r6v4, 6u)

// ============================================================================
// 10e. v0.13.0 Lane 1: High-Occupancy B=4 / B=16 Batch MoE (NVFP4 & MXFP8)
//      - Fused self-resetting last-TG combine inside `dn` (`192d -> 144d`, -48 barriers!)
//      - 2-Bucket Zero-Barrier Split (`0B/16B` TG SRAM sparse `lo` -> 32/32 SGs/core +
//        `8 KiB` DB XOR-swz32 `BM=32` 4-SG hot `hi` -> 16 SGs/core, 16 accs/thread!)
//      - 2x-rate overflow-free `half2` FMA (`kNvE2m1PairLut` on `|x_half|<=128` in `gu`,
//        `kNvE2m1PairLutD64` `2^-6` in `dn`) + single-pass `LG=4` `gu` (`1x` `x` read!)
//      - Direct-gather `144d` MXFP8 batch MoE (`288d -> 144d`, -144 dispatches!)
// ============================================================================
static inline void nax_moe_dn_fused_combine_bn64(coherent(device) device const ushort* y_sorted,
                                                 device const int*                     expert_ids,
                                                 device const int*                     inv_perm,
                                                 device ushort*                        out_moe,
                                                 device atomic_uint*                   tile_ctr,
                                                 uint                                  col_idx,
                                                 uint                                  total_tiles,
                                                 uint                                  R, uint E, uint K, uint H,
                                                 uint                                  tid,
                                                 threadgroup uint*                     s_last) {
    if (!ink_moe_rt_last(tile_ctr + col_idx, max(total_tiles, 1u), tid, s_last)) return;
    const uint c4    = tid & 15u;
    const uint r_grp = tid >> 4; // 0..7 for 128T
    const uint col   = col_idx * 64u + c4 * 4u;
    if (col >= H) return;
    const bool ok4   = (col + 3u < H);
    for (uint r_i = r_grp; r_i < R; r_i += 8u) {
        if (ok4) {
            float4 acc = float4(0.0f);
            for (uint k = 0u; k < K; ++k) {
                const uint pid = r_i * K + k;
                const int  id  = expert_ids[pid];
                if (id < 0 || uint(id) >= E) continue;
                const uint dst = uint(inv_perm[pid]);
                const ushort4 v = *(coherent(device) device const ushort4*)(y_sorted + ulong(dst) * H + col);
                acc += float4(bf2f(v.x), bf2f(v.y), bf2f(v.z), bf2f(v.w));
            }
            *(device ushort4*)(out_moe + ulong(r_i) * H + col) =
                ushort4(as_type<ushort>(bfloat(acc.x)), as_type<ushort>(bfloat(acc.y)),
                        as_type<ushort>(bfloat(acc.z)), as_type<ushort>(bfloat(acc.w)));
        } else {
            for (uint j = 0u; j < 4u && (col + j < H); ++j) {
                float acc = 0.0f;
                for (uint k = 0u; k < K; ++k) {
                    const uint pid = r_i * K + k;
                    const int  id  = expert_ids[pid];
                    if (id < 0 || uint(id) >= E) continue;
                    const uint dst = uint(inv_perm[pid]);
                    acc += bf2f(y_sorted[ulong(dst) * H + col + j]);
                }
                out_moe[ulong(r_i) * H + col + j] = as_type<ushort>(bfloat(acc));
            }
        }
    }
}

// Single-Buffered `8 KiB` `BK=64` XOR-swz64 NAX core (`4 TGs/core = 16 SGs/core` = 2x occupancy of DB 16KiB!)
inline void nax_nv_moe_gu_dg_sb64_core(device const ushort*   x_half,
                                       device const int*      pairs,
                                       device const uchar*    w13,
                                       device const uchar*    s13,
                                       device const float*    amax13,
                                       device const float*    expert_wts,
                                       device ushort*         mid_sorted,
                                       device const float*    row_scales,
                                       constant MoeNaxParams& p,
                                       threadgroup half*      Ws, // 64 * 64 halfs = 8 KiB!
                                       uint e, uint s0, uint rows, uint n0,
                                       uint tid, uint sg, uint lane) {
    constexpr uint BK = 64u, LD = 64u;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint br    = tid >> 1;
    const uint hk    = tid & 1u;
    const uint sub_n = ((br >> 5) << 4) | (br & 15u);
    const bool is_up = ((br >> 4) & 1u) != 0u;
    const uint wcol  = n0 + sub_n;
    const bool w_ok  = (wcol < I);
    const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
    device const uchar* wp_row = w13 + wrow * (H >> 1) + hk * 16u;
    device const uchar* sp_row = s13 + wrow * (H >> 4) + hk * 2u;
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint swz   = (br & 7u) << 3;
    const uint bo0   = br * LD + ((hk * 32u)        ^ swz);
    const uint bo1   = br * LD + ((hk * 32u + 8u)   ^ swz);
    const uint bo2   = br * LD + ((hk * 32u + 16u)  ^ swz);
    const uint bo3   = br * LD + ((hk * 32u + 24u)  ^ swz);
    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
        if (w_ok) {
            raw4 = nv_load_u4_safe(wp_row + kb * 32u, w_a16);
            const uint si = kb * 4u;
            sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si)) : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
        }
    };
    auto decode_b = [&](uint4 raw4, uint sc2) {
        if (w_ok) {
            nv_decode_block16_to_half_lut_swz64(uint2(raw4.x, raw4.y), sc2 & 0xFFu, Ws + bo0, Ws + bo1);
            nv_decode_block16_to_half_lut_swz64(uint2(raw4.z, raw4.w), sc2 >> 8,    Ws + bo2, Ws + bo3);
        } else {
            *(threadgroup uint4*)(Ws + bo0) = uint4(0u); *(threadgroup uint4*)(Ws + bo1) = uint4(0u);
            *(threadgroup uint4*)(Ws + bo2) = uint4(0u); *(threadgroup uint4*)(Ws + bo3) = uint4(0u);
        }
    };
    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sm_step = (rows <= 32u) ? 16u : 32u;
    const uint sr      = sg_m * sm_step;
    const uint m_frags = (sr < rows) ? min(sm_step >> 4, (rows - sr + 15u) >> 4) : 0u;
    const short2 sc    = nax_frag16_coord(lane);
    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    device const half* x_ptr      = (device const half*)x_half;
    const uint n_steps            = H / BK;
    const bool  amax_pair         = (p.flags & 1u) != 0u;
    const float gs_g              = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * 16.0f;
    const float gs_u              = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * 16.0f;
    const float inv_gc            = precise::divide(1.0f, p.gate_cap);
    const float inv_uc            = precise::divide(1.0f, p.up_cap);
    device half* m_out            = (device half*)mid_sorted;
    const uint n0_sg              = n0 + sg_n * 16u;

    if (rows <= 32u) {
        const bool m_ok = (m_frags > 0u);
        uint x_off0 = 0u, x_off1 = 0u;
        if (m_ok) {
            const uint p0 = uint(pairs[s0 + min(sr + uint(sc.y), rows - 1u)]);
            const uint p1 = uint(pairs[s0 + min(sr + 8u + uint(sc.y), rows - 1u)]);
            x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x);
            x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x);
        }
        vec<float, 8> Dg = vec<float, 8>(0.0f), Du = vec<float, 8>(0.0f);
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            decode_b(raw_cur, sc_cur);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_ok) {
                const uint k_base = kb * BK;
                _Pragma("clang loop unroll(full)")
                for (uint ks = 0u; ks < 64u; ks += 32u) {
                    vec<half, 8> Bg[2], Bu[2];
                    nax_load_b16x32_swz64_t<half>(ws_sg, ks, sc, Bg, Bu);
                    device const half* xp0 = x_ptr + x_off0 + k_base + ks;
                    device const half* xp1 = x_ptr + x_off1 + k_base + ks;
                    const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                    const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                    const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                    const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                    vec<half, 8> A0, A1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                    nax_mma_16x32x16<half>(Dg, Du, A0, Bg[0], Bu[0]);
                    nax_mma_16x32x16<half>(Dg, Du, A1, Bg[1], Bu[1]);
                }
            }
            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; }
        }
        if (m_ok && n0_sg < I) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = sr + h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    const uint pid = uint(pairs[s0 + r_loc]);
                    const float wt = expert_wts[pid];
                    const float rs = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                    vec<half, 4> out4;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        out4[c] = nax_fast_situ_half(Dg[j] * (gs_g * rs), Du[j] * (gs_u * rs),
                                                     wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                    }
                    *(device vec<half, 4>*)(m_out + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                }
            }
        }
        return;
    }

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint pid = uint(pairs[s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)]);
                x_off[i][h] = ((p.topk == 8u) ? (pid >> 3) : (pid / p.topk)) * H + uint(sc.x);
            }
        }
    }
    vec<float, 8> Dg[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> Du[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    for (uint kb = 0u; kb < n_steps; ++kb) {
        decode_b(raw_cur, sc_cur);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (m_frags > 0u) {
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint ks = 0u; ks < 64u; ks += 32u) {
                vec<half, 8> Bg[2], Bu[2];
                nax_load_b16x32_swz64_t<half>(ws_sg, ks, sc, Bg, Bu);
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = x_ptr + x_off[i][0] + k_base + ks;
                        device const half* xp1 = x_ptr + x_off[i][1] + k_base + ks;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                        vec<half, 8> A0, A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(Dg[i], Du[i], A0, Bg[0], Bu[0]);
                        nax_mma_16x32x16<half>(Dg[i], Du[i], A1, Bg[1], Bu[1]);
                    }
                }
            }
        }
        if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; }
    }
    if (m_frags > 0u && n0_sg < I) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        const uint pid = uint(pairs[s0 + r_loc]);
                        const float wt = expert_wts[pid];
                        const float rs = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                        vec<half, 4> out4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            out4[c] = nax_fast_situ_half(Dg[i][j] * (gs_g * rs), Du[i][j] * (gs_u * rs),
                                                         wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                        }
                        *(device vec<half, 4>*)(m_out + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                    }
                }
            }
        }
    }
}

inline void nax_nv_moe_dn_dg_sb64_core(device const ushort*   mid_sorted,
                                       device const uchar*    w2,
                                       device const uchar*    s2,
                                       device const float*    amax2,
                                       device ushort*         y_sorted,
                                       constant MoeNaxParams& p,
                                       threadgroup half*      Ws, // 64 * 64 halfs = 8 KiB!
                                       uint e, uint s0, uint rows, uint n0,
                                       uint tid, uint sg, uint lane) {
    constexpr uint BK = 64u, LD = 64u;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint br    = tid >> 1;
    const uint hk    = tid & 1u;
    const uint wcol  = n0 + br;
    const bool w_ok  = (wcol < H);
    const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
    device const uchar* wp_row = w2 + wrow * (I >> 1) + hk * 16u;
    device const uchar* sp_row = s2 + wrow * (I >> 4) + hk * 2u;
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint swz   = (br & 7u) << 3;
    const uint bo0   = br * LD + ((hk * 32u)        ^ swz);
    const uint bo1   = br * LD + ((hk * 32u + 8u)   ^ swz);
    const uint bo2   = br * LD + ((hk * 32u + 16u)  ^ swz);
    const uint bo3   = br * LD + ((hk * 32u + 24u)  ^ swz);
    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
        if (w_ok) {
            raw4 = nv_load_u4_safe(wp_row + kb * 32u, w_a16);
            const uint si = kb * 4u;
            sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si)) : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
        }
    };
    auto decode_b = [&](uint4 raw4, uint sc2) {
        if (w_ok) {
            nv_decode_block16_to_half_lut_swz64(uint2(raw4.x, raw4.y), sc2 & 0xFFu, Ws + bo0, Ws + bo1);
            nv_decode_block16_to_half_lut_swz64(uint2(raw4.z, raw4.w), sc2 >> 8,    Ws + bo2, Ws + bo3);
        } else {
            *(threadgroup uint4*)(Ws + bo0) = uint4(0u); *(threadgroup uint4*)(Ws + bo1) = uint4(0u);
            *(threadgroup uint4*)(Ws + bo2) = uint4(0u); *(threadgroup uint4*)(Ws + bo3) = uint4(0u);
        }
    };
    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sm_step = (rows <= 32u) ? 16u : 32u;
    const uint sr      = sg_m * sm_step;
    const uint m_frags = (sr < rows) ? min(sm_step >> 4, (rows - sr + 15u) >> 4) : 0u;
    const short2 sc    = nax_frag16_coord(lane);
    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    device const half* m_ptr      = (device const half*)mid_sorted;
    const uint n_steps            = I / BK;
    const float gs2               = nv_global_scale(amax2[e], p.outer_denom) * 2.0f;
    device bfloat* y_bf           = (device bfloat*)y_sorted;
    const uint n0_sg              = n0 + sg_n * 32u;

    if (rows <= 32u) {
        const bool m_ok = (m_frags > 0u);
        uint x_off0 = 0u, x_off1 = 0u;
        if (m_ok) {
            x_off0 = (s0 + min(sr + uint(sc.y), rows - 1u)) * I + uint(sc.x);
            x_off1 = (s0 + min(sr + 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
        }
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            decode_b(raw_cur, sc_cur);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_ok) {
                const uint k_base = kb * BK;
                _Pragma("clang loop unroll(full)")
                for (uint ks = 0u; ks < 64u; ks += 32u) {
                    vec<half, 8> B0[2], B1[2];
                    nax_load_b16x32_swz64_t<half>(ws_sg, ks, sc, B0, B1);
                    device const half* xp0 = m_ptr + x_off0 + k_base + ks;
                    device const half* xp1 = m_ptr + x_off1 + k_base + ks;
                    const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                    const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                    const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                    const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                    vec<half, 8> A0, A1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                    nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
                    nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
                }
            }
            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; }
        }
        if (m_ok && n0_sg < H) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = sr + h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    vec<bfloat, 4> o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = bfloat(D0[j] * gs2); o1[c] = bfloat(D1[j] * gs2);
                    }
                    device bfloat* yp = y_bf + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                    *(device vec<bfloat, 4>*)(yp) = o0; *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                }
            }
        }
        return;
    }

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                x_off[i][h] = (s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
            }
        }
    }
    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    for (uint kb = 0u; kb < n_steps; ++kb) {
        decode_b(raw_cur, sc_cur);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (m_frags > 0u) {
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint ks = 0u; ks < 64u; ks += 32u) {
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<half>(ws_sg, ks, sc, B0, B1);
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = m_ptr + x_off[i][0] + k_base + ks;
                        device const half* xp1 = m_ptr + x_off[i][1] + k_base + ks;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                        vec<half, 8> A0, A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
        }
        if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; }
    }
    if (m_frags > 0u && n0_sg < H) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        vec<bfloat, 4> o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = bfloat(D0[i][j] * gs2); o1[c] = bfloat(D1[i][j] * gs2);
                        }
                        device bfloat* yp = y_bf + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                        *(device vec<bfloat, 4>*)(yp) = o0; *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_NV_MOE_SB8(GU_NAME, DN_NAME, REG_CUT)                                         \
kernel void GU_NAME(device const ushort*   x_half     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const uchar*    w13        [[buffer(2)]],                             \
                    device const uchar*    s13        [[buffer(3)]],                             \
                    device const float*    amax13     [[buffer(4)]],                             \
                    device const float*    expert_wts [[buffer(5)]],                             \
                    device ushort*         mid_sorted [[buffer(6)]],                             \
                    device const uint2*    tile_map   [[buffer(7)]],                             \
                    device const float*    row_scales [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint2 hdr      = tile_map[0];                                                          \
    const uint  num_t    = hdr.x;                                                                \
    const uint  gx       = hdr.y & 0xFFFFu;                                                      \
    const uint  n_cols   = (p.inter_size + 31u) >> 5;                                            \
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint  n0       = col_idx * 32u;                                                        \
    if (n0 >= p.inter_size || tile_idx >= num_t) return;                                         \
    const uint2 tm   = tile_map[1u + tile_idx];                                                  \
    const uint  e    = tm.x & 0xFFFFu;                                                           \
    const uint  rows = tm.x >> 16;                                                               \
    const uint  s0   = tm.y;                                                                     \
    if constexpr ((REG_CUT) > 0u) {                                                              \
        if (rows <= (REG_CUT) && (p.hidden_size & 255u) == 0u) {                                 \
            nv_moe_gu_f16_lutf32_core<(REG_CUT), true, true>(x_half, pairs, w13, s13, amax13,    \
                                                             expert_wts, mid_sorted, row_scales, \
                                                             p, e, s0, rows, n0, tid);           \
            return;                                                                              \
        }                                                                                        \
    }                                                                                            \
    alignas(16) threadgroup half Ws[64u * 64u];                                                  \
    nax_nv_moe_gu_dg_sb64_core(x_half, pairs, w13, s13, amax13, expert_wts, mid_sorted,          \
                               row_scales, p, Ws, e, s0, rows, n0, tid, sg, lane);               \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const uchar*    w2         [[buffer(1)]],                             \
                    device const uchar*    s2         [[buffer(2)]],                             \
                    device const float*    amax2      [[buffer(3)]],                             \
                    device ushort*         y_sorted   [[buffer(4)]],                             \
                    device const uint2*    tile_map   [[buffer(5)]],                             \
                    constant MoeNaxParams& p          [[buffer(6)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    const uint2 hdr      = tile_map[0];                                                          \
    const uint  num_t    = hdr.x;                                                                \
    const uint  gx       = hdr.y & 0xFFFFu;                                                      \
    const uint  n_cols   = (p.hidden_size + 63u) >> 6;                                           \
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                   \
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                     \
    const uint  n0       = col_idx * 64u;                                                        \
    if (n0 >= p.hidden_size || tile_idx >= num_t) return;                                        \
    const uint2 tm   = tile_map[1u + tile_idx];                                                  \
    const uint  e    = tm.x & 0xFFFFu;                                                           \
    const uint  rows = tm.x >> 16;                                                               \
    const uint  s0   = tm.y;                                                                     \
    if constexpr ((REG_CUT) > 0u) {                                                              \
        if (rows <= (REG_CUT) && (p.inter_size & 127u) == 0u) {                                  \
            nv_moe_dn_f16_lutf32_core<(REG_CUT), true, true>(mid_sorted, w2, s2, amax2, y_sorted,\
                                                             p, e, s0, rows, n0, tid);           \
            return;                                                                              \
        }                                                                                        \
    }                                                                                            \
    alignas(16) threadgroup half Ws[64u * 64u];                                                  \
    nax_nv_moe_dn_dg_sb64_core(mid_sorted, w2, s2, amax2, y_sorted, p, Ws,                       \
                               e, s0, rows, n0, tid, sg, lane);                                  \
}

DEFINE_NAX_NV_MOE_SB8(nax_nv_moe_gu_f16_r6_sb8, nax_nv_moe_dn_f16_r6_sb8, 6u)

// ============================================================================
// 10f. v0.13.0 Direct-Gather `144d` MXFP8 Batch MoE (`288d -> 144d`!)
//      Eliminates separate `cast_half`, `gather_x_sorted`, AND `combine_prefill`!
// ============================================================================
template <uint Q>
static inline void mx_f32_dot32_pair_dg(device const half* x_half, const thread uint (&tok_off)[Q], uint k0,
                                        uint4 wg0, uint4 wg1, uint sg_b, bool nan_g,
                                        uint4 wu0, uint4 wu1, uint su_b, bool nan_u,
                                        thread float (&ag)[Q], thread float (&au)[Q]) {
    float2 pg[Q], pu[Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < Q; ++r) { pg[r] = float2(0.0f); pu[r] = float2(0.0f); }
    const uint gw[8] = {wg0.x, wg0.y, wg0.z, wg0.w, wg1.x, wg1.y, wg1.z, wg1.w};
    const uint uw[8] = {wu0.x, wu0.y, wu0.z, wu0.w, wu1.x, wu1.y, wu1.z, wu1.w};
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint g0 = gw[2u * i], g1 = gw[2u * i + 1u];
        const float2 ga0 = mx_e4m3_x2(g0 & 0x00FF00FFu), gb0 = mx_e4m3_x2((g0 >> 8) & 0x00FF00FFu);
        const float2 ga1 = mx_e4m3_x2(g1 & 0x00FF00FFu), gb1 = mx_e4m3_x2((g1 >> 8) & 0x00FF00FFu);
        const float2 g_0 = float2(ga0.x, gb0.x), g_1 = float2(ga0.y, gb0.y);
        const float2 g_2 = float2(ga1.x, gb1.x), g_3 = float2(ga1.y, gb1.y);
        const uint u0 = uw[2u * i], u1 = uw[2u * i + 1u];
        const float2 ua0 = mx_e4m3_x2(u0 & 0x00FF00FFu), ub0 = mx_e4m3_x2((u0 >> 8) & 0x00FF00FFu);
        const float2 ua1 = mx_e4m3_x2(u1 & 0x00FF00FFu), ub1 = mx_e4m3_x2((u1 >> 8) & 0x00FF00FFu);
        const float2 u_0 = float2(ua0.x, ub0.x), u_1 = float2(ua0.y, ub0.y);
        const float2 u_2 = float2(ua1.x, ub1.x), u_3 = float2(ua1.y, ub1.y);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            const uint4 xv = *(device const uint4*)(x_half + tok_off[r] + k0 + i * 8u);
            const float2 x0 = float2(as_type<half2>(xv.x));
            const float2 x1 = float2(as_type<half2>(xv.y));
            const float2 x2 = float2(as_type<half2>(xv.z));
            const float2 x3 = float2(as_type<half2>(xv.w));
            pg[r] = fma(g_0, x0, pg[r]); pg[r] = fma(g_1, x1, pg[r]);
            pg[r] = fma(g_2, x2, pg[r]); pg[r] = fma(g_3, x3, pg[r]);
            pu[r] = fma(u_0, x0, pu[r]); pu[r] = fma(u_1, x1, pu[r]);
            pu[r] = fma(u_2, x2, pu[r]); pu[r] = fma(u_3, x3, pu[r]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < Q; ++r) {
        ag[r] = mx_apply_ue8m0_fma(pg[r].x + pg[r].y, sg_b, nan_g, ag[r]);
        au[r] = mx_apply_ue8m0_fma(pu[r].x + pu[r].y, su_b, nan_u, au[r]);
    }
}

template <uint MAX_Q>
inline void mx_moe_gu_f16_dg_lo_core(device const half*       x_half,
                                     device const int*        pairs,
                                     device const uchar*      w13,
                                     device const uchar*      s13,
                                     device const float*      expert_wts,
                                     device half*             mid_sorted,
                                     device const float*      row_scales,
                                     constant MxMoeNaxParams& p,
                                     uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 2; // 0..31 -> 1 col/grp = 32 cols in ONE pass!
    const uint gl  = tid & 3u; // 0..3 -> 4 lanes x 32B = 128B coalesced!
    const uint col = n0 + grp;
    if (col >= I) return;

    uint  tok_off_all[MAX_Q];
    float wt_arr[MAX_Q], rs_arr[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < MAX_Q; ++r) {
        const uint rcl = min(r, rows - 1u);
        const uint pid = uint(pairs[s0 + rcl]);
        const uint tok = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
        tok_off_all[r] = tok * H + gl * 32u;
        wt_arr[r]      = expert_wts[pid];
        rs_arr[r]      = row_scales[tok];
    }

    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    const ulong wg_row = ulong(e) * 2ul * I + ulong(col);
    const ulong wu_row = wg_row + ulong(I);
    device const uchar* wg_base = w13 + wg_row * H + gl * 32u;
    device const uchar* sg_base = s13 + wg_row * (H >> 5) + gl;
    device const uchar* wu_base = w13 + wu_row * H + gl * 32u;
    device const uchar* su_base = s13 + wu_row * (H >> 5) + gl;
    const bool g_a16 = ((ulong(wg_base) & 15ul) == 0ul);
    const bool u_a16 = ((ulong(wu_base) & 15ul) == 0ul);

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        uint tok_off[Q];
        float ag[Q], au[Q];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) { tok_off[r] = tok_off_all[r]; ag[r] = 0.0f; au[r] = 0.0f; }

        uint4 wg0 = mx_nax_load_u4(wg_base,       g_a16);
        uint4 wg1 = mx_nax_load_u4(wg_base + 16u, g_a16);
        uint4 wu0 = mx_nax_load_u4(wu_base,       u_a16);
        uint4 wu1 = mx_nax_load_u4(wu_base + 16u, u_a16);
        uint  sgb = uint(sg_base[0]);
        uint  sub = uint(su_base[0]);

        for (uint k0 = 0u; k0 < H; k0 += 128u) {
            uint4 wg0_n = uint4(0u), wg1_n = uint4(0u), wu0_n = uint4(0u), wu1_n = uint4(0u);
            uint  sgb_n = 0u, sub_n = 0u;
            const uint kn = k0 + 128u;
            if (kn < H) {
                wg0_n = mx_nax_load_u4(wg_base + kn,       g_a16);
                wg1_n = mx_nax_load_u4(wg_base + kn + 16u, g_a16);
                wu0_n = mx_nax_load_u4(wu_base + kn,       u_a16);
                wu1_n = mx_nax_load_u4(wu_base + kn + 16u, u_a16);
                sgb_n = uint(sg_base[kn >> 5]);
                sub_n = uint(su_base[kn >> 5]);
            }
            const bool nan_g = mx_nax_has_nan32(wg0, wg1);
            const bool nan_u = mx_nax_has_nan32(wu0, wu1);
            mx_f32_dot32_pair_dg<Q>(x_half, tok_off, k0, wg0, wg1, sgb, nan_g, wu0, wu1, sub, nan_u, ag, au);
            wg0 = wg0_n; wg1 = wg1_n; wu0 = wu0_n; wu1 = wu1_n; sgb = sgb_n; sub = sub_n;
        }

        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            if (Q <= 6u || r < rows) {
                float gv = ag[r], uv = au[r];
                gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
                uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
                if (gl == 0u) {
                    mid_sorted[ulong(s0 + r) * I + col] = nax_fast_situ_half(
                        gv * rs_arr[r], uv * rs_arr[r], wt_arr[r], inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                }
            }
        }
    };

    if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
    else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
    else if (rows == 4u) run_q(integral_constant<uint, 4u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u) run_q(integral_constant<uint, 5u>{});
    else if (rows == 6u) run_q(integral_constant<uint, 6u>{});
    else                 run_q(integral_constant<uint, MAX_Q>{});
}

template <uint MAX_Q>
inline void mx_moe_dn_f16_dg_lo_core(device const half*              mid_sorted,
                                     device const uchar*             w2,
                                     device const uchar*             s2,
                                     coherent(device) device ushort* y_sorted,
                                     constant MxMoeNaxParams&        p,
                                     uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp  = tid >> 2; // 0..31 -> 2 cols/grp = 64 cols!
    const uint gl   = tid & 3u;
    const uint col0 = n0 + grp * 2u;
    if (col0 >= H) return;
    const uint col1 = min(col0 + 1u, H - 1u);
    const bool ok1  = (col0 + 1u < H);
    const ulong r0  = ulong(e) * H + ulong(col0);
    const ulong r1  = ulong(e) * H + ulong(col1);
    device const uchar* w0_base = w2 + r0 * I + gl * 32u;
    device const uchar* s0_base = s2 + r0 * (I >> 5) + gl;
    device const uchar* w1_base = w2 + r1 * I + gl * 32u;
    device const uchar* s1_base = s2 + r1 * (I >> 5) + gl;
    const bool a0_16 = ((ulong(w0_base) & 15ul) == 0ul);
    const bool a1_16 = ((ulong(w1_base) & 15ul) == 0ul);
    device const half* m_base = mid_sorted + ulong(s0) * I + gl * 32u;

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        float a0[Q], a1[Q];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

        uint4 w0a = mx_nax_load_u4(w0_base,       a0_16);
        uint4 w0b = mx_nax_load_u4(w0_base + 16u, a0_16);
        uint4 w1a = mx_nax_load_u4(w1_base,       a1_16);
        uint4 w1b = mx_nax_load_u4(w1_base + 16u, a1_16);
        uint  sb0 = uint(s0_base[0]);
        uint  sb1 = uint(s1_base[0]);

        for (uint k0 = 0u; k0 < I; k0 += 128u) {
            uint4 w0a_n = uint4(0u), w0b_n = uint4(0u), w1a_n = uint4(0u), w1b_n = uint4(0u);
            uint  sb0_n = 0u, sb1_n = 0u;
            const uint kn = k0 + 128u;
            if (kn < I) {
                w0a_n = mx_nax_load_u4(w0_base + kn,       a0_16);
                w0b_n = mx_nax_load_u4(w0_base + kn + 16u, a0_16);
                w1a_n = mx_nax_load_u4(w1_base + kn,       a1_16);
                w1b_n = mx_nax_load_u4(w1_base + kn + 16u, a1_16);
                sb0_n = uint(s0_base[kn >> 5]);
                sb1_n = uint(s1_base[kn >> 5]);
            }
            const bool nan0 = mx_nax_has_nan32(w0a, w0b);
            const bool nan1 = mx_nax_has_nan32(w1a, w1b);
            mx_f32_dot32_pair_hq<Q>(m_base, ulong(I), k0, rows,
                                    w0a, w0b, sb0, nan0, w1a, w1b, sb1, nan1, a0, a1);
            w0a = w0a_n; w0b = w0b_n; w1a = w1a_n; w1b = w1b_n; sb0 = sb0_n; sb1 = sb1_n;
        }

        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            if (Q <= 6u || r < rows) {
                float v0 = a0[r], v1 = a1[r];
                v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
                v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
                if (gl == 0u) {
                    const ulong base = ulong(s0 + r) * H + col0;
                    const ushort u0  = as_type<ushort>(bfloat(v0 * 0.125f));
                    const ushort u1  = as_type<ushort>(bfloat(v1 * 0.125f));
                    if (ok1) *(coherent(device) device ushort2*)(y_sorted + base) = ushort2(u0, u1);
                    else     y_sorted[base] = u0;
                }
            }
        }
    };

    if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
    else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
    else if (rows == 4u) run_q(integral_constant<uint, 4u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u) run_q(integral_constant<uint, 5u>{});
    else if (rows == 6u) run_q(integral_constant<uint, 6u>{});
    else                 run_q(integral_constant<uint, MAX_Q>{});
}

inline void nax_mx_moe_gu_dg_bm32_swz32_core(device const half*       x_half,
                                             device const int*        pairs,
                                             device const uchar*      w13,
                                             device const uchar*      s13,
                                             device const float*      expert_wts,
                                             device half*             mid_sorted,
                                             device const float*      row_scales,
                                             constant MxMoeNaxParams& p,
                                             threadgroup half*        Ws,
                                             uint e, uint s0, uint rows, uint n0,
                                             uint tid, uint sg, uint lane) {
    constexpr uint BN = 64u, BK = 32u, LD = 32u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint sg_m  = sg >> 1;
    const uint sg_n  = sg & 1u;
    const uint sr    = sg_m * 16u;
    const short2 sc  = nax_frag16_coord(lane);
    const bool m_ok  = (sr < rows);

    uint x_off0 = 0u, x_off1 = 0u;
    if (m_ok) {
        const uint r0 = min(sr + uint(sc.y), rows - 1u);
        const uint r1 = min(sr + 8u + uint(sc.y), rows - 1u);
        const uint p0 = uint(pairs[s0 + r0]);
        const uint p1 = uint(pairs[s0 + r1]);
        const uint t0 = (p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk);
        const uint t1 = (p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk);
        x_off0 = t0 * H + uint(sc.x);
        x_off1 = t1 * H + uint(sc.x);
    }

    const uint br    = tid >> 1;
    const uint hk    = tid & 1u;
    const uint sub_n = ((br >> 5) << 4) | (br & 15u);
    const bool is_up = ((br >> 4) & 1u) != 0u;
    const uint wcol  = n0 + sub_n;
    const bool w_ok  = (wcol < I);
    const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
    device const uchar* wp_row = w13 + wrow * H + hk * 16u;
    device const uchar* sp_row = s13 + wrow * (H >> 5);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const uint swz   = ((br >> 1) & 1u) << 4;
    const uint bo    = br * LD + ((hk * 16u) ^ swz);

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc1) {
        if (w_ok) {
            raw4 = mx_nax_load_u4(wp_row + kb * 32u, w_a16);
            sc1  = uint(sp_row[kb]);
        }
    };
    auto decode_b = [&](uint4 raw4, uint sc1, threadgroup half* Ws_buf) {
        threadgroup half* dp = Ws_buf + bo;
        if (w_ok) {
            mx_decode_block16_to_half_lut_swz64(raw4, sc1, dp, dp + 8u);
        } else {
            *(threadgroup uint4*)(dp)      = uint4(0u);
            *(threadgroup uint4*)(dp + 8u) = uint4(0u);
        }
    };

    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    const uint n_steps            = H / BK;
    vec<float, 8> Dg = vec<float, 8>(0.0f);
    vec<float, 8> Du = vec<float, 8>(0.0f);

    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
    uint  sc_cur  = 0u,        sc_nxt  = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    decode_b(raw_cur, sc_cur, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (m_ok) {
            vec<half, 8> Bg[2], Bu[2];
            nax_load_b16x32_swz32_t<half>(ws_sg + (kb & 1u) * B_STRIDE, sc, Bg, Bu);
            const uint k_base = kb * BK;
            device const half* xp0 = x_half + x_off0 + k_base;
            device const half* xp1 = x_half + x_off1 + k_base;
            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
            vec<half, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) {
                A0[c] = a00[c]; A0[4 + c] = a10[c];
                A1[c] = a01[c]; A1[4 + c] = a11[c];
            }
            nax_mma_16x32x16<half>(Dg, Du, A0, Bg[0], Bu[0]);
            nax_mma_16x32x16<half>(Dg, Du, A1, Bg[1], Bu[1]);
        }
        if (more) {
            decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 16u;
    if (m_ok && n0_sg < I) {
        const float inv_gc = precise::divide(1.0f, p.gate_cap);
        const float inv_uc = precise::divide(1.0f, p.up_cap);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = sr + h * 8u + uint(sc.y);
            if (r_loc < rows) {
                const uint  pid = uint(pairs[s0 + r_loc]);
                const float wt  = expert_wts[pid];
                const float rs  = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                vec<half, 4> out4;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    const short j = short(h * 4u) + c;
                    out4[c] = nax_fast_situ_half(Dg[j] * rs, Du[j] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                }
                *(device vec<half, 4>*)(mid_sorted + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
            }
        }
    }
}

inline void nax_mx_moe_dn_dg_bm32_swz32_core(device const half*              mid_sorted,
                                             device const uchar*             w2,
                                             device const uchar*             s2,
                                             coherent(device) device ushort* y_sorted,
                                             constant MxMoeNaxParams&        p,
                                             threadgroup half*               Ws,
                                             uint e, uint s0, uint rows, uint n0,
                                             uint tid, uint sg, uint lane) {
    constexpr uint BN = 64u, BK = 32u, LD = 32u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint sg_m  = sg >> 1;
    const uint sg_n  = sg & 1u;
    const uint sr    = sg_m * 16u;
    const short2 sc  = nax_frag16_coord(lane);
    const bool m_ok  = (sr < rows);

    uint x_off0 = 0u, x_off1 = 0u;
    if (m_ok) {
        const uint r0 = min(sr + uint(sc.y), rows - 1u);
        const uint r1 = min(sr + 8u + uint(sc.y), rows - 1u);
        x_off0 = (s0 + r0) * I + uint(sc.x);
        x_off1 = (s0 + r1) * I + uint(sc.x);
    }

    const uint br    = tid >> 1;
    const uint hk    = tid & 1u;
    const uint wcol  = n0 + br;
    const bool w_ok  = (wcol < H);
    const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
    device const uchar* wp_row = w2 + wrow * I + hk * 16u;
    device const uchar* sp_row = s2 + wrow * (I >> 5);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const uint swz   = ((br >> 1) & 1u) << 4;
    const uint bo    = br * LD + ((hk * 16u) ^ swz);

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc1) {
        if (w_ok) {
            raw4 = mx_nax_load_u4(wp_row + kb * 32u, w_a16);
            sc1  = uint(sp_row[kb]);
        }
    };
    auto decode_b = [&](uint4 raw4, uint sc1, threadgroup half* Ws_buf) {
        threadgroup half* dp = Ws_buf + bo;
        if (w_ok) {
            mx_decode_block16_to_half_lut_swz64(raw4, sc1, dp, dp + 8u);
        } else {
            *(threadgroup uint4*)(dp)      = uint4(0u);
            *(threadgroup uint4*)(dp + 8u) = uint4(0u);
        }
    };

    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    const uint n_steps            = I / BK;
    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
    uint  sc_cur  = 0u,        sc_nxt  = 0u;
    fetch_b(0u, raw_cur, sc_cur);
    decode_b(raw_cur, sc_cur, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
        if (m_ok) {
            vec<half, 8> B0[2], B1[2];
            nax_load_b16x32_swz32_t<half>(ws_sg + (kb & 1u) * B_STRIDE, sc, B0, B1);
            const uint k_base = kb * BK;
            device const half* xp0 = mid_sorted + x_off0 + k_base;
            device const half* xp1 = mid_sorted + x_off1 + k_base;
            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
            vec<half, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) {
                A0[c] = a00[c]; A0[4 + c] = a10[c];
                A1[c] = a01[c]; A1[4 + c] = a11[c];
            }
            nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
            nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
        }
        if (more) {
            decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 32u;
    if (m_ok && n0_sg < H) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = sr + h * 8u + uint(sc.y);
            if (r_loc < rows) {
                ushort4 o0, o1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    const short j = short(h * 4u) + c;
                    o0[c] = as_type<ushort>(bfloat(D0[j] * 0.125f));
                    o1[c] = as_type<ushort>(bfloat(D1[j] * 0.125f));
                }
                coherent(device) device ushort* yp = y_sorted + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                *(coherent(device) device ushort4*)(yp)       = o0;
                *(coherent(device) device ushort4*)(yp + 16u) = o1;
            }
        }
    }
}

kernel void nax_mx_moe_gu_f16_dg_m32_fc(device const half*       x_half     [[buffer(0)]],
                                        device const int*        pairs      [[buffer(1)]],
                                        device const uchar*      w13        [[buffer(2)]],
                                        device const uchar*      s13        [[buffer(3)]],
                                        device const float*      expert_wts [[buffer(4)]],
                                        device half*             mid_sorted [[buffer(5)]],
                                        device const uint2*      tile_map   [[buffer(6)]],
                                        device const float*      row_scales [[buffer(7)]],
                                        constant MxMoeNaxParams& p          [[buffer(8)]],
                                        uint2 tg   [[threadgroup_position_in_grid]],
                                        uint  tid  [[thread_index_in_threadgroup]],
                                        uint  sg   [[simdgroup_index_in_threadgroup]],
                                        uint  lane [[thread_index_in_simdgroup]]) {
    const uint2 hdr      = tile_map[0];
    const uint  num_t    = hdr.x;
    const uint  gx       = hdr.y & 0xFFFFu;
    const uint  n_cols   = (p.inter_size + 31u) >> 5;
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint  n0       = col_idx * 32u;
    if (n0 >= p.inter_size || tile_idx >= num_t) return;
    const uint2 tm   = tile_map[1u + tile_idx];
    const uint  e    = tm.x & 0xFFFFu;
    const uint  rows = tm.x >> 16;
    const uint  s0   = tm.y;
    if (rows <= 6u && (p.hidden_size & 127u) == 0u) {
        mx_moe_gu_f16_dg_lo_core<6u>(x_half, pairs, w13, s13, expert_wts, mid_sorted, row_scales, p, e, s0, rows, n0, tid);
        return;
    }
    alignas(16) threadgroup half Ws[2u * 64u * 32u];
    nax_mx_moe_gu_dg_bm32_swz32_core(x_half, pairs, w13, s13, expert_wts, mid_sorted, row_scales,
                                     p, Ws, e, s0, rows, n0, tid, sg, lane);
}

kernel void nax_mx_moe_dn_f16_dg_m32_fc(device const half*              mid_sorted [[buffer(0)]],
                                        device const uchar*             w2         [[buffer(1)]],
                                        device const uchar*             s2         [[buffer(2)]],
                                        coherent(device) device ushort* y_sorted   [[buffer(3)]],
                                        device const uint2*             tile_map   [[buffer(4)]],
                                        device const int*               expert_ids [[buffer(5)]],
                                        device const int*               inv_perm   [[buffer(6)]],
                                        device ushort*                  out_moe    [[buffer(7)]],
                                        device atomic_uint*             tile_ctr   [[buffer(8)]],
                                        constant MxMoeNaxParams&        p          [[buffer(9)]],
                                        uint2 tg   [[threadgroup_position_in_grid]],
                                        uint  tid  [[thread_index_in_threadgroup]],
                                        uint  sg   [[simdgroup_index_in_threadgroup]],
                                        uint  lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half Ws[2u * 64u * 32u];
    threadgroup uint* s_last = (threadgroup uint*)Ws;
    const uint2 hdr      = tile_map[0];
    const uint  num_t    = hdr.x;
    const uint  gx       = hdr.y & 0xFFFFu;
    const uint  tot_t    = hdr.y >> 16;
    const uint  n_cols   = (p.hidden_size + 63u) >> 6;
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint  n0       = col_idx * 64u;
    if (n0 >= p.hidden_size) return;
    if (tot_t == 0u) {
        if (tile_idx == 0u) {
            nax_moe_dn_fused_combine_bn64(y_sorted, expert_ids, inv_perm, out_moe, tile_ctr,
                                          col_idx, 1u, p.num_rows, p.num_experts, p.topk,
                                          p.hidden_size, tid, s_last);
        }
        return;
    }
    if (tile_idx >= num_t) return;
    const uint2 tm   = tile_map[1u + tile_idx];
    const uint  e    = tm.x & 0xFFFFu;
    const uint  rows = tm.x >> 16;
    const uint  s0   = tm.y;
    if (rows <= 6u && (p.inter_size & 127u) == 0u) {
        mx_moe_dn_f16_dg_lo_core<6u>(mid_sorted, w2, s2, y_sorted, p, e, s0, rows, n0, tid);
    } else {
        nax_mx_moe_dn_dg_bm32_swz32_core(mid_sorted, w2, s2, y_sorted, p, Ws,
                                         e, s0, rows, n0, tid, sg, lane);
    }
    nax_moe_dn_fused_combine_bn64(y_sorted, expert_ids, inv_perm, out_moe, tile_ctr,
                                  col_idx, tot_t, p.num_rows, p.num_experts, p.topk,
                                  p.hidden_size, tid, s_last);
}

// ============================================================================
// 11. v0.7.0 Win 4: Fast-Math EXL3 Prefill MoE NAX (`BM = 64`, DB `s_B`,
//     Zero `s_A` Direct-Gather `nax_mma_16x32x16<half>`, 2-Pass Epilogue) +
//     Fused Single-Read Vectorized `exl3_had128_in_dual_fast`
//     Lives in `nax_gemm.metal` (`-ffast-math`) so EXL3 prefill gets fast SFU
//     `exp`/`tanh` + FMA fusion without weakening IEEE-strict `exl3_moe.metal`!
// ============================================================================
constant float EXL3F_R_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

struct Exl3FastHadInParams {
    uint num_rows;
    uint hidden_size;
    uint pad[2];
};

struct Exl3FastNaxParams {
    uint  num_rows;
    uint  num_experts;
    uint  topk;
    uint  hidden_size;
    uint  inter_size;
    uint  max_tiles;
    float gate_cap;
    float up_cap;
    uint  gx_swz;
    uint  pad[3];
};

struct Exl3FastLaneMap {
    uint idx0;
    uint idx1;
    uint s2;
    uint s3;
};

template <uint K_BITS>
inline Exl3FastLaneMap exl3f_make_lane_map(uint lane) {
    Exl3FastLaneMap m;
    if constexpr (K_BITS == 2u) {
        const uint i1 = lane >> 1;
        m.idx0 = (i1 + 15u) & 15u;
        m.idx1 = i1;
        m.s2   = lane & 1u;
        m.s3   = 0u;
    } else {
        const uint b1 = (lane * 8u + 257u) * 3u;
        const uint b0 = b1 - 16u;
        const uint b2 = b1 + 21u;
        const uint i0 = b0 >> 5;
        const uint i2 = (b2 - 1u) >> 5;
        m.idx0 = i0 % 24u;
        m.idx1 = i2 % 24u;
        m.s2   = ((i2 + 1u) << 5) - b2;
        m.s3   = m.s2 + 12u;
    }
    return m;
}

inline half exl3f_decode_mcg(uint w16) {
    uint x = uint(ushort(w16)) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 p = as_type<half2>(x);
    return p.x + p.y;
}

// Exact `2^-8`-scaled EXL3 `mcg` decode (0 extra ops, 0 precision loss since min ULP 2^-21 >> FP16 subnormal 2^-24!):
// Allows 2x-rate FP16 `half2` FMA over 4 `kt`s with ZERO overflow even on full `+-65504` (`1e10` outlier) rows!
inline half exl3f_decode_mcg_d256(uint w16) {
    uint x = uint(ushort(w16)) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x1B601B60u;
    const half2 p = as_type<half2>(x);
    return p.x + p.y;
}

template <bool DIV256 = false>
inline half4 exl3f_decode_mcg4(uint w0, uint w1, uint w2, uint w3) {
    constexpr uint kXor = DIV256 ? 0x1B601B60u : 0x3B603B60u;
    const uint x0 = ((uint(ushort(w0)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ kXor;
    const uint x1 = ((uint(ushort(w1)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ kXor;
    const uint x2 = ((uint(ushort(w2)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ kXor;
    const uint x3 = ((uint(ushort(w3)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ kXor;
    const half2 p0 = as_type<half2>(x0), p1 = as_type<half2>(x1);
    const half2 p2 = as_type<half2>(x2), p3 = as_type<half2>(x3);
    return half4(p0.x, p1.x, p2.x, p3.x) + half4(p0.y, p1.y, p2.y, p3.y);
}

template <uint K_BITS, bool DIV256 = false>
inline void exl3f_decode_words(uint a, uint b, Exl3FastLaneMap lm,
                               thread half4& c0_w, thread half4& c1_w) {
    uint w0, w1, w2, w3, w4, w5, w6, w7;
    const ulong ab = (ulong(a) << 32) | ulong(b);
    if constexpr (K_BITS == 2u) {
        const uint v32 = uint(ab >> ((1u - lm.s2) << 4));
        w7 = v32;        w6 = v32 >> 2;  w5 = v32 >> 4;  w4 = v32 >> 6;
        w3 = v32 >> 8;   w2 = v32 >> 10; w1 = v32 >> 12; w0 = v32 >> 14;
    } else {
        const uint lo = uint(ab >> lm.s2);
        const uint hi = uint(ab >> lm.s3);
        w7 = lo;       w6 = lo >> 3; w5 = lo >> 6; w4 = lo >> 9;
        w3 = hi;       w2 = hi >> 3; w1 = hi >> 6; w0 = hi >> 9;
    }
    c0_w = exl3f_decode_mcg4<DIV256>(w0, w1, w2, w3);
    c1_w = exl3f_decode_mcg4<DIV256>(w4, w5, w6, w7);
}

inline float4 exl3f_had128_sg(float4 v, uint lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y;
    const float s1 = v.z + v.w, d1 = v.z - v.w;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    _Pragma("clang loop unroll(full)")
    for (uint i = 1u; i < 32u; i <<= 1) {
        const float sn = ((lane & i) != 0u) ? -1.0f : 1.0f;
        const float p0 = simd_shuffle_xor(h0, ushort(i));
        const float p1 = simd_shuffle_xor(h1, ushort(i));
        const float p2 = simd_shuffle_xor(h2, ushort(i));
        const float p3 = simd_shuffle_xor(h3, ushort(i));
        h0 = fma(h0, sn, p0);
        h1 = fma(h1, sn, p1);
        h2 = fma(h2, sn, p2);
        h3 = fma(h3, sn, p3);
    }
    return float4(h0, h1, h2, h3) * EXL3F_R_SCALE;
}

inline half exl3f_f32_to_half_safe(float v) {
    // Bitwise NaN check cannot be elided under -ffast-math!
    if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) return as_type<half>(ushort(0x7E00u));
    return half(clamp(v, -65504.0f, 65504.0f));
}

// Fused Single-Read Dual Input Pre-Rotation (`x [R, H] BF16 -> x_rot [2, R, H] half`):
// Grid = (H/128, ceil_div(R, 8), 1), TG = (256, 1, 1) -> 16x fewer TGs, 50% fewer `x` reads, vectorized!
kernel void exl3_had128_in_dual_fast(device const ushort*          x      [[buffer(0)]],
                                     device const half*            suh_13 [[buffer(1)]],
                                     device half*                  x_rot  [[buffer(2)]],
                                     constant Exl3FastHadInParams& p      [[buffer(3)]],
                                     uint2 tg   [[threadgroup_position_in_grid]],
                                     uint  sg   [[simdgroup_index_in_threadgroup]],
                                     uint  lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.y * 8u + sg;
    const uint H   = p.hidden_size;
    const uint col = tg.x * 128u + lane * 4u;
    if (row >= p.num_rows || col + 3u >= H) return;

    device const ushort* xr = x + ulong(row) * H + col;
    float4 vx;
    if ((ulong(xr) & 7ul) == 0ul) {
        const uint2 raw = *(device const uint2*)xr;
        vx = float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
    } else {
        vx = float4(bf2f(xr[0]), bf2f(xr[1]), bf2f(xr[2]), bf2f(xr[3]));
    }
    const float4 sg0 = float4(*(device const half4*)(suh_13 + col));
    const float4 sg1 = float4(*(device const half4*)(suh_13 + ulong(H) + col));
    const float4 h0  = exl3f_had128_sg(vx * sg0, lane);
    const float4 h1  = exl3f_had128_sg(vx * sg1, lane);

    *(device half4*)(x_rot + ulong(row) * H + col) =
        half4(exl3f_f32_to_half_safe(h0.x), exl3f_f32_to_half_safe(h0.y),
              exl3f_f32_to_half_safe(h0.z), exl3f_f32_to_half_safe(h0.w));
    *(device half4*)(x_rot + (ulong(p.num_rows) + row) * H + col) =
        half4(exl3f_f32_to_half_safe(h1.x), exl3f_f32_to_half_safe(h1.y),
              exl3f_f32_to_half_safe(h1.z), exl3f_f32_to_half_safe(h1.w));
}

// v0.12.0 Fused EXL3 Prep (`ink_moe_group_pairs` on tg=0 + `exl3_had128_in_dual_fast` on tg>=1):
// Cuts EXL3 fast-batch `240 -> 192` disp and EXL3 prefill `288 -> 240` (with M128Fused: `192` disp)!
// Bitwise identical to separate `ink_moe_group_pairs` + `exl3_had128_in_dual_fast`.
struct Exl3PrepGroupHadParams {
    uint num_rows;
    uint num_experts;
    uint topk;
    uint tile_m;
    uint grid_x_gu;
    uint grid_x_dn;
    uint max_tiles;
    uint gx_swizzle;
    uint hidden_size;
    uint pad[3];
};

kernel void exl3_prep_group_had128_fast(device const int*               expert_ids [[buffer(0)]],
                                        device int*                     pairs      [[buffer(1)]],
                                        device int*                     off        [[buffer(2)]],
                                        device int*                     tiles      [[buffer(3)]],
                                        device uint2*                   tile_map   [[buffer(4)]],
                                        device IndirectGridArgs*        ind_args   [[buffer(5)]],
                                        device int*                     inv_perm   [[buffer(6)]],
                                        device const ushort*            x          [[buffer(7)]],
                                        device const half*              suh_13     [[buffer(8)]],
                                        device half*                    x_rot      [[buffer(9)]],
                                        constant Exl3PrepGroupHadParams& p         [[buffer(10)]],
                                        uint tg   [[threadgroup_position_in_grid]],
                                        uint tid  [[thread_index_in_threadgroup]],
                                        uint nt   [[threads_per_threadgroup]],
                                        uint sg   [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    if (tg > 0u) {
        const uint h_id = tg - 1u;
        const uint H    = p.hidden_size;
        const uint nb_h = H >> 7;
        const uint tx   = h_id % nb_h;
        const uint ty   = h_id / nb_h;
        const uint row  = ty * 8u + sg;
        const uint col  = tx * 128u + lane * 4u;
        if (row >= p.num_rows || col + 3u >= H) return;

        device const ushort* xr = x + ulong(row) * H + col;
        float4 vx;
        if ((ulong(xr) & 7ul) == 0ul) {
            const uint2 raw = *(device const uint2*)xr;
            vx = float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
        } else {
            vx = float4(bf2f(xr[0]), bf2f(xr[1]), bf2f(xr[2]), bf2f(xr[3]));
        }
        const float4 sg0 = float4(*(device const half4*)(suh_13 + col));
        const float4 sg1 = float4(*(device const half4*)(suh_13 + ulong(H) + col));
        const float4 h0  = exl3f_had128_sg(vx * sg0, lane);
        const float4 h1  = exl3f_had128_sg(vx * sg1, lane);

        *(device half4*)(x_rot + ulong(row) * H + col) =
            half4(exl3f_f32_to_half_safe(h0.x), exl3f_f32_to_half_safe(h0.y),
                  exl3f_f32_to_half_safe(h0.z), exl3f_f32_to_half_safe(h0.w));
        *(device half4*)(x_rot + (ulong(p.num_rows) + row) * H + col) =
            half4(exl3f_f32_to_half_safe(h1.x), exl3f_f32_to_half_safe(h1.y),
                  exl3f_f32_to_half_safe(h1.z), exl3f_f32_to_half_safe(h1.w));
        return;
    }

    threadgroup atomic_uint sg_cnt[8][128];
    threadgroup uint        sg_off[8][128];
    threadgroup uint        s_sg_o[4];
    threadgroup uint        s_sg_t[4];
    threadgroup uint        s_sg_b0[4];
    threadgroup uint        s_sg_b1[4];

    const uint E    = min(p.num_experts, 128u);
    const uint P    = p.num_rows * p.topk;
    const uint TM   = p.tile_m;
    const uint n_sg = min(max(nt >> 5, 1u), 8u);
    const bool lpt_sort = (p.pad[0] & 1u) != 0u;
    const uint rc_lpt   = (p.pad[1] > 0u) ? p.pad[1] : 4u;
    const uint b0_cut   = (TM >= 128u) ? 64u : 16u;
    const uint b1_cut   = (TM >= 128u) ? 32u : rc_lpt;

    for (uint idx = tid; idx < n_sg * 128u; idx += nt) {
        atomic_store_explicit(&sg_cnt[idx >> 7][idx & 127u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint i_start = (sg < n_sg) ? uint((ulong(sg) * P) / n_sg) : P;
    const uint i_end   = (sg < n_sg) ? uint((ulong(sg + 1u) * P) / n_sg) : P;
    for (uint i = i_start + lane; i < i_end; i += 32u) {
        const int id = expert_ids[i];
        if (id >= 0 && uint(id) < E) {
            atomic_fetch_add_explicit(&sg_cnt[sg][uint(id)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = 0u, nt_e = 0u, pre_o = 0u, pre_t = 0u;
    uint nb0_e = 0u, nb1_e = 0u, pre_b0 = 0u, pre_b1 = 0u;
    uint sg_pre[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (tid < 128u) {
        if (tid < E) {
            uint run = 0u;
            for (uint s = 0u; s < n_sg; ++s) {
                sg_pre[s] = run;
                run += atomic_load_explicit(&sg_cnt[s][tid], memory_order_relaxed);
            }
            c = run;
        }
        nt_e  = (c + TM - 1u) / TM;
        if (lpt_sort && nt_e > 0u) {
            const uint full_t = c / TM;
            const uint rem_r  = c - full_t * TM;
            nb0_e = full_t + ((rem_r > b0_cut) ? 1u : 0u);
            nb1_e = (rem_r > b1_cut && rem_r <= b0_cut) ? 1u : 0u;
        }
        pre_o = simd_prefix_exclusive_sum(c);
        const uint tot_o = simd_sum(c);
        pre_t = simd_prefix_exclusive_sum(nt_e);
        const uint tot_t = simd_sum(nt_e);
        pre_b0 = simd_prefix_exclusive_sum(nb0_e);
        const uint tot_b0 = simd_sum(nb0_e);
        pre_b1 = simd_prefix_exclusive_sum(nb1_e);
        const uint tot_b1 = simd_sum(nb1_e);
        if (lane == 0u) {
            s_sg_o[sg]  = tot_o;
            s_sg_t[sg]  = tot_t;
            s_sg_b0[sg] = tot_b0;
            s_sg_b1[sg] = tot_b1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        uint base_o = 0u, all_o = 0u, base_t = 0u, all_t = 0u;
        uint base_b0 = 0u, all_b0 = 0u, base_b1 = 0u, all_b1 = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
            if (s < sg) { base_o += s_sg_o[s]; base_t += s_sg_t[s]; base_b0 += s_sg_b0[s]; base_b1 += s_sg_b1[s]; }
            all_o  += s_sg_o[s];
            all_t  += s_sg_t[s];
            all_b0 += s_sg_b0[s];
            all_b1 += s_sg_b1[s];
        }
        const uint o_e = base_o + pre_o;
        const uint t_e = base_t + pre_t;
        uint b0_cur = base_b0 + pre_b0;
        uint b1_cur = base_b1 + pre_b1;
        uint b2_cur = (t_e - b0_cur - b1_cur) + all_b0 + all_b1;
        if (tid < E) {
            off[tid]   = int(o_e);
            tiles[tid] = int(t_e);
            for (uint s = 0u; s < n_sg; ++s) {
                sg_off[s][tid] = o_e + sg_pre[s];
            }
            for (uint lt = 0u; lt < nt_e; ++lt) {
                const uint s0_lt   = o_e + lt * TM;
                const uint rows_lt = min(TM, (o_e + c) - s0_lt);
                const uint2 ent    = uint2(tid | (rows_lt << 16), s0_lt);
                uint ti;
                if (lpt_sort) {
                    if (rows_lt > b0_cut)       ti = b0_cur++;
                    else if (rows_lt > b1_cut)  ti = all_b0 + b1_cur++;
                    else                        ti = b2_cur++;
                } else {
                    ti = t_e + lt;
                }
                if (ti < p.max_tiles) tile_map[ti] = ent;
            }
        }
        if (tid == 0u) {
            off[E]   = int(all_o);
            tiles[E] = int(all_t);
            const uint gy = max(all_t, 1u);
            if (p.gx_swizzle > 0u) {
                const uint gx = p.gx_swizzle;
                const uint tg_groups = (gy + gx - 1u) / gx;
                ind_args[0] = IndirectGridArgs{gx, tg_groups * p.grid_x_gu, 1u, 0u};
                ind_args[1] = IndirectGridArgs{gx, tg_groups * p.grid_x_dn, 1u, 0u};
            } else {
                ind_args[0] = IndirectGridArgs{p.grid_x_gu, gy, 1u, 0u};
                ind_args[1] = IndirectGridArgs{p.grid_x_dn, gy, 1u, 0u};
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < n_sg) {
        for (uint base = i_start; base < i_end; base += 32u) {
            const uint i      = base + lane;
            const int  id_raw = (i < i_end) ? expert_ids[i] : -1;
            const int  id     = (id_raw >= 0 && uint(id_raw) < E) ? id_raw : -1;
            uint my_rank = 0u, tot = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 32u; ++j) {
                const int  other = simd_shuffle(id, j);
                const bool eq    = (id >= 0) && (other == id);
                my_rank += uint(eq && (j < lane));
                tot     += uint(eq);
            }
            const uint dst_base = (id >= 0) ? sg_off[sg][uint(id)] : 0u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (id >= 0) {
                const uint dst = dst_base + my_rank;
                pairs[dst]  = int(i);
                inv_perm[i] = int(dst);
                if (my_rank + 1u == tot) {
                    sg_off[sg][uint(id)] = dst_base + tot;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint K_BITS, uint BM = 64u, bool SWZ32 = false>
inline void exl3_moe_nax_gu_m64f_impl(device const half*          x_rot,
                                      device const int*           pairs,
                                      device const int*           off,
                                      device const int*           tiles,
                                      device const uint*          w13,
                                      device const half*          svh_13,
                                      device const half*          suh_dn,
                                      device const float*         expert_wts,
                                      device half*                mid_rot,
                                      device const uint2*         tile_map,
                                      constant Exl3FastNaxParams& p,
                                      threadgroup uchar*          s_work, // exact 16,384 B (DB `s_B`, 2 TGs/core!)
                                      uint2 tg, uint sg, uint lane) {
    constexpr uint BN       = 128u;
    constexpr uint SM       = BM >> 1;      // 32 (BM=64), 48 (BM=96), 64 (BM=128)
    constexpr uint M_FRAGS  = SM >> 4;      // 2  (BM=64), 3  (BM=96), 4  (BM=128)
    constexpr uint SN       = 32u;
    constexpr uint LD_B     = 32u;
    constexpr uint LD_C     = 128u;
    constexpr uint B_STRIDE = BN * LD_B;    // 4096 halfs = 8,192 B (DB = exact 16,384 B -> 2 TGs/core!)
    constexpr uint WPT      = 8u * K_BITS;

    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint T     = p.num_rows;
    const uint nb_gu = I >> 7;
    const uint gx    = p.gx_swz;
    const uint nb       = (gx > 0u) ? (tg.y % nb_gu) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / nb_gu) * gx + tg.x) : tg.y;
    if (nb * BN >= I) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    threadgroup half* s_B     = (threadgroup half*)s_work;
    threadgroup half* s_u_out = (threadgroup half*)s_work;

    const uint sg_m      = sg >> 2;
    const uint sr        = sg_m * SM;
    const uint sc_n      = (sg & 3u) * SN;
    const uint m_rows_sg = (rows > sr) ? min(SM, rows - sr) : 0u;
    const uint m_frags   = (m_rows_sg + 15u) >> 4;
    const short2 sc      = nax_frag16_coord(lane);

    uint x_off[M_FRAGS][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < M_FRAGS; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
            const uint pr    = uint(pairs[s0 + r_loc]);
            const uint tok   = (p.topk == 8u) ? (pr >> 3) : (pr / p.topk);
            x_off[i][h] = tok * H + uint(sc.x);
        }
    }

    const uint kt_gu        = H >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r2 = r0 + 8u;
    const uint n0_b = sg * 16u + (lane >> 2);
    const uint n1_b = n0_b + 8u;
    const uint swz_b = SWZ32 ? (((n0_b >> 1) & 1u) << 4) : 0u;
    const uint kb0_b = swz_b;
    const uint kb1_b = 16u ^ swz_b;

    vec<float, 8> D0[M_FRAGS], D1[M_FRAGS];

    _Pragma("clang loop unroll(full)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < M_FRAGS; ++i) {
            D0[i] = vec<float, 8>(0.0f);
            D1[i] = vec<float, 8>(0.0f);
        }

        device const half* x_stream = x_rot + ulong(pass) * T * H;
        device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg) * WPT;

        {
            device const uint* pw1 = pw + tile_stride;
            half4 w0a, w1a, w0b, w1b;
            exl3f_decode_words<K_BITS>(pw[lm.idx0],  pw[lm.idx1],  lm, w0a, w1a);
            exl3f_decode_words<K_BITS>(pw1[lm.idx0], pw1[lm.idx1], lm, w0b, w1b);
            *(threadgroup half2*)(s_B + n0_b * LD_B + kb0_b + r0) = w0a.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + kb0_b + r2) = w0a.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + kb0_b + r0) = w1a.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + kb0_b + r2) = w1a.zw;
            *(threadgroup half2*)(s_B + n0_b * LD_B + kb1_b + r0) = w0b.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + kb1_b + r2) = w0b.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + kb1_b + r0) = w1b.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + kb1_b + r2) = w1b.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
            const bool more = (k2 + 2u < kt_gu);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }
            if (m_frags > 0u) {
                const uint cur = (k2 >> 1) & 1u;
                vec<half, 8> B0[2], B1[2];
                if constexpr (SWZ32) nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
                else                 nax_load_b16x32_t<half, LD_B>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < M_FRAGS; ++i) {
                    if (i < m_frags) {
                        vec<half, 8> A0, A1;
                        device const half* xp0 = x_stream + x_off[i][0] + k_base;
                        device const half* xp1 = x_stream + x_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            A0[c] = a00[c]; A0[4 + c] = a10[c];
                            A1[c] = a01[c]; A1[4 + c] = a11[c];
                        }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) {
                half4 w0a, w1a, w0b, w1b;
                exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                const uint nxt = ((k2 >> 1) + 1u) & 1u;
                threadgroup half* sb_n = s_B + nxt * B_STRIDE;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + kb0_b + r0) = w0a.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + kb0_b + r2) = w0a.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + kb0_b + r0) = w1a.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + kb0_b + r2) = w1a.zw;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + kb1_b + r0) = w0b.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + kb1_b + r2) = w0b.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + kb1_b + r0) = w1b.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + kb1_b + r2) = w1b.zw;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (pass == 0u) {
            if (m_frags > 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < M_FRAGS; ++i) {
                    if (i < m_frags) {
                        _Pragma("clang loop unroll(full)")
                        for (uint h = 0u; h < 2u; ++h) {
                            const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                            if (r_loc < rows) {
                                half4 o0, o1;
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    const short j = short(h * 4u) + c;
                                    o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                    o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                                }
                                device half* mp = mid_rot + ulong(s0 + r_loc) * I + nb * BN + sc_n + uint(sc.x);
                                *(device half4*)(mp)       = o0;
                                *(device half4*)(mp + 16u) = o1;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else if constexpr (BM <= 64u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (m_frags > 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < M_FRAGS; ++i) {
                    if (i < m_frags) {
                        _Pragma("clang loop unroll(full)")
                        for (uint h = 0u; h < 2u; ++h) {
                            const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                            if (r_loc < rows) {
                                half4 o0, o1;
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    const short j = short(h * 4u) + c;
                                    o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                    o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                                }
                                threadgroup half* sp = s_u_out + r_loc * LD_C + sc_n + uint(sc.x);
                                *(threadgroup half4*)(sp)       = o0;
                                *(threadgroup half4*)(sp + 16u) = o1;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col = lane * 4u;
    const float4 vg_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * BN + col));
    const float4 vu_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * BN + col));
    const float4 sd_sc = float4(*(device const half4*)(suh_dn + ulong(e) * I + nb * BN + col));
    if constexpr (BM <= 64u) {
        for (uint r = sg; r < rows; r += 8u) {
            device half* dst = mid_rot + ulong(s0 + r) * I + nb * BN + col;
            const half4 gp4  = *(device const half4*)dst;
            const half4 up4  = *(threadgroup const half4*)(s_u_out + r * LD_C + col);
            const float4 hg  = exl3f_had128_sg(float4(gp4), lane) * vg_sc;
            const float4 hu  = exl3f_had128_sg(float4(up4), lane) * vu_sc;
            const float  wt  = expert_wts[uint(pairs[s0 + r])];
            const float4 act = float4(
                ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
                ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
                ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
                ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
            ) * sd_sc;
            const float4 rot = exl3f_had128_sg(act, lane);
            *(device half4*)dst = half4(exl3f_f32_to_half_safe(rot.x),
                                        exl3f_f32_to_half_safe(rot.y),
                                        exl3f_f32_to_half_safe(rot.z),
                                        exl3f_f32_to_half_safe(rot.w));
        }
    } else {
        // 2-chunk SM-row epilogue (SM <= 64 -> fits inside exact 16,384 B `s_work`, 2 TGs/core!)
        _Pragma("clang loop unroll(full)")
        for (uint ch = 0u; ch < 2u; ++ch) {
            const uint r_base = ch * SM;
            if (r_base >= rows) break;
            const uint ch_rows = min(SM, rows - r_base);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == ch && m_frags > 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < M_FRAGS; ++i) {
                    if (i < m_frags) {
                        _Pragma("clang loop unroll(full)")
                        for (uint h = 0u; h < 2u; ++h) {
                            const uint lr = i * 16u + h * 8u + uint(sc.y);
                            if (lr < ch_rows) {
                                half4 o0, o1;
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    const short j = short(h * 4u) + c;
                                    o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                    o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                                }
                                threadgroup half* sp = s_u_out + lr * LD_C + sc_n + uint(sc.x);
                                *(threadgroup half4*)(sp)       = o0;
                                *(threadgroup half4*)(sp + 16u) = o1;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint lr = sg; lr < ch_rows; lr += 8u) {
                const uint r = r_base + lr;
                device half* dst = mid_rot + ulong(s0 + r) * I + nb * BN + col;
                const half4 gp4  = *(device const half4*)dst;
                const half4 up4  = *(threadgroup const half4*)(s_u_out + lr * LD_C + col);
                const float4 hg  = exl3f_had128_sg(float4(gp4), lane) * vg_sc;
                const float4 hu  = exl3f_had128_sg(float4(up4), lane) * vu_sc;
                const float  wt  = expert_wts[uint(pairs[s0 + r])];
                const float4 act = float4(
                    ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
                    ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
                    ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
                    ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
                ) * sd_sc;
                const float4 rot = exl3f_had128_sg(act, lane);
                *(device half4*)dst = half4(exl3f_f32_to_half_safe(rot.x),
                                            exl3f_f32_to_half_safe(rot.y),
                                            exl3f_f32_to_half_safe(rot.z),
                                            exl3f_f32_to_half_safe(rot.w));
            }
        }
    }
}

template <uint K_BITS, uint BM = 64u, bool SWZ32 = false>
inline void exl3_moe_nax_dn_m64f_impl(device const half*          mid_rot,
                                      device const int*           off,
                                      device const int*           tiles,
                                      device const uint*          w2,
                                      device const half*          svh_dn,
                                      device ushort*              y_sorted,
                                      device const uint2*         tile_map,
                                      constant Exl3FastNaxParams& p,
                                      threadgroup uchar*          s_work, // exact 16,384 B (DB `s_B`, 2 TGs/core!)
                                      uint2 tg, uint sg, uint lane) {
    constexpr uint BN       = 128u;
    constexpr uint SM       = BM >> 1;      // 32 (BM=64), 48 (BM=96), 64 (BM=128)
    constexpr uint M_FRAGS  = SM >> 4;      // 2  (BM=64), 3  (BM=96), 4  (BM=128)
    constexpr uint SN       = 32u;
    constexpr uint LD_B     = 32u;
    constexpr uint LD_C     = 128u;
    constexpr uint B_STRIDE = BN * LD_B;    // 4096 halfs = 8,192 B (DB = exact 16,384 B -> 2 TGs/core!)
    constexpr uint WPT      = 8u * K_BITS;

    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint nb_dn = H >> 7;
    const uint gx    = p.gx_swz;
    const uint nb       = (gx > 0u) ? (tg.y % nb_dn) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / nb_dn) * gx + tg.x) : tg.y;
    if (nb * BN >= H) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    threadgroup half* s_B   = (threadgroup half*)s_work;
    threadgroup half* s_out = (threadgroup half*)s_work;

    const uint sg_m      = sg >> 2;
    const uint sr        = sg_m * SM;
    const uint sc_n      = (sg & 3u) * SN;
    const uint m_rows_sg = (rows > sr) ? min(SM, rows - sr) : 0u;
    const uint m_frags   = (m_rows_sg + 15u) >> 4;
    const short2 sc      = nax_frag16_coord(lane);

    uint a_off[M_FRAGS][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < M_FRAGS; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
            a_off[i][h] = (s0 + r_loc) * I + uint(sc.x);
        }
    }

    const uint kt_dn        = I >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r2 = r0 + 8u;
    const uint n0_b = sg * 16u + (lane >> 2);
    const uint n1_b = n0_b + 8u;
    const uint swz_b = SWZ32 ? (((n0_b >> 1) & 1u) << 4) : 0u;
    const uint kb0_b = swz_b;
    const uint kb1_b = 16u ^ swz_b;

    vec<float, 8> D0[M_FRAGS], D1[M_FRAGS];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < M_FRAGS; ++i) {
        D0[i] = vec<float, 8>(0.0f);
        D1[i] = vec<float, 8>(0.0f);
    }

    device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg) * WPT;
    {
        device const uint* pd1 = pd + tile_stride;
        half4 w0a, w1a, w0b, w1b;
        exl3f_decode_words<K_BITS>(pd[lm.idx0],  pd[lm.idx1],  lm, w0a, w1a);
        exl3f_decode_words<K_BITS>(pd1[lm.idx0], pd1[lm.idx1], lm, w0b, w1b);
        *(threadgroup half2*)(s_B + n0_b * LD_B + kb0_b + r0) = w0a.xy;
        *(threadgroup half2*)(s_B + n0_b * LD_B + kb0_b + r2) = w0a.zw;
        *(threadgroup half2*)(s_B + n1_b * LD_B + kb0_b + r0) = w1a.xy;
        *(threadgroup half2*)(s_B + n1_b * LD_B + kb0_b + r2) = w1a.zw;
        *(threadgroup half2*)(s_B + n0_b * LD_B + kb1_b + r0) = w0b.xy;
        *(threadgroup half2*)(s_B + n0_b * LD_B + kb1_b + r2) = w0b.zw;
        *(threadgroup half2*)(s_B + n1_b * LD_B + kb1_b + r0) = w1b.xy;
        *(threadgroup half2*)(s_B + n1_b * LD_B + kb1_b + r2) = w1b.zw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
        const bool more = (k2 + 2u < kt_dn);
        uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
        if (more) {
            device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
            device const uint* pd1 = pd0 + tile_stride;
            wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
            wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
        }
        if (m_frags > 0u) {
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0[2], B1[2];
            if constexpr (SWZ32) nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
            else                 nax_load_b16x32_t<half, LD_B>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
            const uint k_base = k2 << 4;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < M_FRAGS; ++i) {
                if (i < m_frags) {
                    vec<half, 8> A0, A1;
                    device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                    device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                    const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                    const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                    const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                    const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        A0[c] = a00[c]; A0[4 + c] = a10[c];
                        A1[c] = a01[c]; A1[4 + c] = a11[c];
                    }
                    nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                    nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                }
            }
        }
        if (more) {
            half4 w0a, w1a, w0b, w1b;
            exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
            exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
            const uint nxt = ((k2 >> 1) + 1u) & 1u;
            threadgroup half* sb_n = s_B + nxt * B_STRIDE;
            *(threadgroup half2*)(sb_n + n0_b * LD_B + kb0_b + r0) = w0a.xy;
            *(threadgroup half2*)(sb_n + n0_b * LD_B + kb0_b + r2) = w0a.zw;
            *(threadgroup half2*)(sb_n + n1_b * LD_B + kb0_b + r0) = w1a.xy;
            *(threadgroup half2*)(sb_n + n1_b * LD_B + kb0_b + r2) = w1a.zw;
            *(threadgroup half2*)(sb_n + n0_b * LD_B + kb1_b + r0) = w0b.xy;
            *(threadgroup half2*)(sb_n + n0_b * LD_B + kb1_b + r2) = w0b.zw;
            *(threadgroup half2*)(sb_n + n1_b * LD_B + kb1_b + r0) = w1b.xy;
            *(threadgroup half2*)(sb_n + n1_b * LD_B + kb1_b + r2) = w1b.zw;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col = lane * 4u;
    const float4 sv_sc = float4(*(device const half4*)(svh_dn + ulong(e) * H + nb * BN + col));
    if constexpr (BM <= 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_frags > 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < M_FRAGS; ++i) {
                if (i < m_frags) {
                    _Pragma("clang loop unroll(full)")
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                        if (r_loc < rows) {
                            half4 o0, o1;
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                const short j = short(h * 4u) + c;
                                o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                            }
                            threadgroup half* sp = s_out + r_loc * LD_C + sc_n + uint(sc.x);
                            *(threadgroup half4*)(sp)       = o0;
                            *(threadgroup half4*)(sp + 16u) = o1;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < rows; r += 8u) {
            const half4 op4 = *(threadgroup const half4*)(s_out + r * LD_C + col);
            const float4 h  = exl3f_had128_sg(float4(op4), lane) * sv_sc;
            *(device ushort4*)(y_sorted + ulong(s0 + r) * H + nb * BN + col) =
                ushort4(f2bf(h.x), f2bf(h.y), f2bf(h.z), f2bf(h.w));
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint ch = 0u; ch < 2u; ++ch) {
            const uint r_base = ch * SM;
            if (r_base >= rows) break;
            const uint ch_rows = min(SM, rows - r_base);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == ch && m_frags > 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < M_FRAGS; ++i) {
                    if (i < m_frags) {
                        _Pragma("clang loop unroll(full)")
                        for (uint h = 0u; h < 2u; ++h) {
                            const uint lr = i * 16u + h * 8u + uint(sc.y);
                            if (lr < ch_rows) {
                                half4 o0, o1;
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    const short j = short(h * 4u) + c;
                                    o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                    o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                                }
                                threadgroup half* sp = s_out + lr * LD_C + sc_n + uint(sc.x);
                                *(threadgroup half4*)(sp)       = o0;
                                *(threadgroup half4*)(sp + 16u) = o1;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint lr = sg; lr < ch_rows; lr += 8u) {
                const uint r = r_base + lr;
                const half4 op4 = *(threadgroup const half4*)(s_out + lr * LD_C + col);
                const float4 h  = exl3f_had128_sg(float4(op4), lane) * sv_sc;
                *(device ushort4*)(y_sorted + ulong(s0 + r) * H + nb * BN + col) =
                    ushort4(f2bf(h.x), f2bf(h.y), f2bf(h.z), f2bf(h.w));
            }
        }
    }
}

#define DEFINE_EXL3_NAX_MF(GU_NAME, DN_NAME, K_BITS, BM, SWZ)                                    \
kernel void GU_NAME(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],\
                    device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],  \
                    device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],\
                    device const half* suh_dn [[buffer(6)]], device const float* expert_wts [[buffer(7)]],\
                    device half* mid_rot [[buffer(8)]], device const uint2* tile_map [[buffer(9)]],\
                    constant Exl3FastNaxParams& p [[buffer(10)]],                                \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup uchar s_work[16384];                                                 \
    exl3_moe_nax_gu_m64f_impl<K_BITS, BM, SWZ>(x_rot, pairs, off, tiles, w13, svh_13, suh_dn,    \
                                               expert_wts, mid_rot, tile_map, p, s_work, tg, sg, lane);\
}                                                                                                \
kernel void DN_NAME(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],\
                    device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],  \
                    device const half* svh_dn [[buffer(4)]], device ushort* y_sorted [[buffer(5)]],\
                    device const uint2* tile_map [[buffer(6)]],                                  \
                    constant Exl3FastNaxParams& p [[buffer(7)]],                                 \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup uchar s_work[16384];                                                 \
    exl3_moe_nax_dn_m64f_impl<K_BITS, BM, SWZ>(mid_rot, off, tiles, w2, svh_dn, y_sorted, tile_map,\
                                               p, s_work, tg, sg, lane);                         \
}

DEFINE_EXL3_NAX_MF(exl3_moe_nax_gu_k2_m64f, exl3_moe_nax_dn_k2_m64f, 2u, 64u, false)
DEFINE_EXL3_NAX_MF(exl3_moe_nax_gu_k3_m64f, exl3_moe_nax_dn_k3_m64f, 3u, 64u, false)
// ============================================================================
// 11b. v0.8.0 Goldmine 1: Fast-Math Hybrid EXL3 MoE (`m64f_hyb_r4`)
//      - Sparse tiles (`rows <= 4`): ZERO K-loop barriers, ZERO TG-SRAM weight
//        writes, `0x1B60` (`2^-8`-scaled) 2x-rate `half2` FMA (0 overflow on `1e10`
//        outliers!), software-pipelined `uint` prefetch, 1 barrier total!
//      - Hot tiles (`rows > 4`): fast-math `BM=64` DB NAX!
// ============================================================================
template <uint K_BITS, uint NSG, uint MAX_Q>
inline void exl3f_moe_gu_reg_gemv(device const half*          x_rot,
                                  device const int*           pairs,
                                  device const uint*          w13,
                                  device const half*          svh_13,
                                  device const half*          suh_dn,
                                  device const float*         expert_wts,
                                  device half*                mid_rot,
                                  constant Exl3FastNaxParams& p,
                                  threadgroup uchar*          s_work, // >= MAX_Q * 128 * 8 B
                                  uint e, uint s0, uint rows, uint nb,
                                  uint sg, uint lane) {
    constexpr uint WPT      = 8u * K_BITS;
    constexpr uint SUBS     = 8u / NSG; // 1 for NSG=8, 2 for NSG=4
    const uint H            = p.hidden_size;
    const uint I            = p.inter_size;
    const uint T            = p.num_rows;
    const uint kt_gu        = H >> 4;
    const uint nb_gu        = I >> 7;
    const ulong tile_stride = 8ul * WPT;

    uint tok_off[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_Q; ++q) {
        const uint r_cl = min(q, rows - 1u);
        const uint pr   = uint(pairs[s0 + r_cl]);
        const uint tok  = (p.topk == 8u) ? (pr >> 3) : (pr / p.topk);
        tok_off[q] = tok * H;
    }

    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r2 = r0 + 8u;
    const uint c0 = lane >> 2, c1 = c0 + 8u;

    threadgroup float* s_g = (threadgroup float*)s_work;
    threadgroup float* s_u = s_g + MAX_Q * 128u;

    auto run_stream_q = [&](auto q_tag, uint pass, threadgroup float* s_dst) {
        constexpr uint Q = decltype(q_tag)::value;
        device const half* x_stream = x_rot + ulong(pass) * T * H;
        _Pragma("clang loop unroll(full)")
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const uint sg_c = sg * SUBS + sub;
            device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg_c) * WPT;
            float a0[Q], a1[Q];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }

            uint wa = pw[lm.idx0];
            uint wb = pw[lm.idx1];
            pw += tile_stride;
            for (uint kt = 0u; kt < kt_gu; kt += 4u) {
                half2 h0[Q], h1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    const uint k_idx = kt + u;
                    uint wa_n = 0u, wb_n = 0u;
                    if (u < 3u || (kt + 4u < kt_gu)) {
                        wa_n = pw[lm.idx0];
                        wb_n = pw[lm.idx1];
                        pw += tile_stride;
                    }
                    half4 w0, w1;
                    exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                    const uint k0 = k_idx << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        device const half* xr = x_stream + tok_off[q] + k0;
                        const half2 xlo = *(device const half2*)(xr + r0);
                        const half2 xhi = *(device const half2*)(xr + r2);
                        h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                        h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                    }
                    wa = wa_n; wb = wb_n;
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += float(h0[q].x) + float(h0[q].y);
                    a1[q] += float(h1[q].x) + float(h1[q].y);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) {
                if (Q <= 4u || q < rows) {
                    a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                    a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                    if ((lane & 3u) == 0u) {
                        s_dst[q * 128u + sg_c * 16u + c0] = a0[q] * 256.0f;
                        s_dst[q * 128u + sg_c * 16u + c1] = a1[q] * 256.0f;
                    }
                }
            }
        }
    };

    if (rows == 1u) {
        run_stream_q(integral_constant<uint, 1u>{}, 0u, s_g);
        run_stream_q(integral_constant<uint, 1u>{}, 1u, s_u);
    } else if constexpr (MAX_Q == 2u) {
        run_stream_q(integral_constant<uint, 2u>{}, 0u, s_g);
        run_stream_q(integral_constant<uint, 2u>{}, 1u, s_u);
    } else if (rows == 2u) {
        run_stream_q(integral_constant<uint, 2u>{}, 0u, s_g);
        run_stream_q(integral_constant<uint, 2u>{}, 1u, s_u);
    } else if constexpr (MAX_Q == 3u) {
        run_stream_q(integral_constant<uint, 3u>{}, 0u, s_g);
        run_stream_q(integral_constant<uint, 3u>{}, 1u, s_u);
    } else if (rows == 3u) {
        run_stream_q(integral_constant<uint, 3u>{}, 0u, s_g);
        run_stream_q(integral_constant<uint, 3u>{}, 1u, s_u);
    } else if constexpr (MAX_Q == 4u) {
        run_stream_q(integral_constant<uint, 4u>{}, 0u, s_g);
        run_stream_q(integral_constant<uint, 4u>{}, 1u, s_u);
    } else if constexpr (MAX_Q == 6u) {
        if (rows == 4u) {
            run_stream_q(integral_constant<uint, 4u>{}, 0u, s_g);
            run_stream_q(integral_constant<uint, 4u>{}, 1u, s_u);
        } else if (rows == 5u) {
            run_stream_q(integral_constant<uint, 5u>{}, 0u, s_g);
            run_stream_q(integral_constant<uint, 5u>{}, 1u, s_u);
        } else {
            run_stream_q(integral_constant<uint, 6u>{}, 0u, s_g);
            run_stream_q(integral_constant<uint, 6u>{}, 1u, s_u);
        }
    } else {
        if (rows == 4u) {
            run_stream_q(integral_constant<uint, 4u>{}, 0u, s_g);
            run_stream_q(integral_constant<uint, 4u>{}, 1u, s_u);
        } else if (rows <= 6u) {
            run_stream_q(integral_constant<uint, 6u>{}, 0u, s_g);
            run_stream_q(integral_constant<uint, 6u>{}, 1u, s_u);
        } else {
            run_stream_q(integral_constant<uint, MAX_Q>{}, 0u, s_g);
            run_stream_q(integral_constant<uint, MAX_Q>{}, 1u, s_u);
        }
    }

    // Single barrier for the entire GU kernel!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = lane * 4u;
    const float4 vg_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * 128u + col));
    const float4 vu_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * 128u + col));
    const float4 sd_sc = float4(*(device const half4*)(suh_dn + ulong(e) * I + nb * 128u + col));
    for (uint r = sg; r < rows; r += NSG) {
        const float4 g4  = *(threadgroup const float4*)(s_g + r * 128u + col);
        const float4 u4  = *(threadgroup const float4*)(s_u + r * 128u + col);
        const float4 hg  = exl3f_had128_sg(g4, lane) * vg_sc;
        const float4 hu  = exl3f_had128_sg(u4, lane) * vu_sc;
        const float  wt  = expert_wts[uint(pairs[s0 + r])];
        const float4 act = float4(
            ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
        ) * sd_sc;
        const float4 rot = exl3f_had128_sg(act, lane);
        *(device half4*)(mid_rot + ulong(s0 + r) * I + nb * 128u + col) =
            half4(exl3f_f32_to_half_safe(rot.x), exl3f_f32_to_half_safe(rot.y),
                  exl3f_f32_to_half_safe(rot.z), exl3f_f32_to_half_safe(rot.w));
    }
}

template <uint K_BITS, uint NSG, uint MAX_Q, bool COHERENT_Y = false>
inline void exl3f_moe_dn_reg_gemv(device const half*          mid_rot,
                                  device const uint*          w2,
                                  device const half*          svh_dn,
                                  device ushort*              y_sorted,
                                  constant Exl3FastNaxParams& p,
                                  threadgroup uchar*          s_work, // >= MAX_Q * 128 * 4 B
                                  uint e, uint s0, uint rows, uint nb,
                                  uint sg, uint lane) {
    constexpr uint WPT      = 8u * K_BITS;
    constexpr uint SUBS     = 8u / NSG;
    const uint H            = p.hidden_size;
    const uint I            = p.inter_size;
    const uint kt_dn        = I >> 4;
    const uint nb_dn        = H >> 7;
    const ulong tile_stride = 8ul * WPT;

    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r2 = r0 + 8u;
    const uint c0 = lane >> 2, c1 = c0 + 8u;

    threadgroup float* s_out = (threadgroup float*)s_work;
    device const half* m_base = mid_rot + ulong(s0) * I;
    uint m_off[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_Q; ++q) {
        m_off[q] = min(q, rows - 1u) * I;
    }

    auto run_dn_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        _Pragma("clang loop unroll(full)")
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const uint sg_c = sg * SUBS + sub;
            device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg_c) * WPT;
            float a0[Q], a1[Q];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }

            uint wa = pd[lm.idx0];
            uint wb = pd[lm.idx1];
            pd += tile_stride;
            for (uint kt = 0u; kt < kt_dn; kt += 4u) {
                half2 h0[Q], h1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    const uint k_idx = kt + u;
                    uint wa_n = 0u, wb_n = 0u;
                    if (u < 3u || (kt + 4u < kt_dn)) {
                        wa_n = pd[lm.idx0];
                        wb_n = pd[lm.idx1];
                        pd += tile_stride;
                    }
                    half4 w0, w1;
                    exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                    const uint k0 = k_idx << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        device const half* mr = m_base + m_off[q] + k0;
                        const half2 xlo = *(device const half2*)(mr + r0);
                        const half2 xhi = *(device const half2*)(mr + r2);
                        h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                        h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                    }
                    wa = wa_n; wb = wb_n;
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += float(h0[q].x) + float(h0[q].y);
                    a1[q] += float(h1[q].x) + float(h1[q].y);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) {
                if (Q <= 4u || q < rows) {
                    a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                    a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                    if ((lane & 3u) == 0u) {
                        s_out[q * 128u + sg_c * 16u + c0] = a0[q] * 256.0f;
                        s_out[q * 128u + sg_c * 16u + c1] = a1[q] * 256.0f;
                    }
                }
            }
        }
    };

    if (rows == 1u) {
        run_dn_q(integral_constant<uint, 1u>{});
    } else if constexpr (MAX_Q == 2u) {
        run_dn_q(integral_constant<uint, 2u>{});
    } else if (rows == 2u) {
        run_dn_q(integral_constant<uint, 2u>{});
    } else if constexpr (MAX_Q == 3u) {
        run_dn_q(integral_constant<uint, 3u>{});
    } else if (rows == 3u) {
        run_dn_q(integral_constant<uint, 3u>{});
    } else if constexpr (MAX_Q == 4u) {
        run_dn_q(integral_constant<uint, 4u>{});
    } else if constexpr (MAX_Q == 6u) {
        if (rows == 4u)      run_dn_q(integral_constant<uint, 4u>{});
        else if (rows == 5u) run_dn_q(integral_constant<uint, 5u>{});
        else                 run_dn_q(integral_constant<uint, 6u>{});
    } else {
        if (rows == 4u)      run_dn_q(integral_constant<uint, 4u>{});
        else if (rows <= 6u) run_dn_q(integral_constant<uint, 6u>{});
        else                 run_dn_q(integral_constant<uint, MAX_Q>{});
    }

    // Single barrier for the entire DN kernel!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = lane * 4u;
    const float4 sv_sc = float4(*(device const half4*)(svh_dn + ulong(e) * H + nb * 128u + col));
    for (uint r = sg; r < rows; r += NSG) {
        const float4 op4 = *(threadgroup const float4*)(s_out + r * 128u + col);
        const float4 h   = exl3f_had128_sg(op4, lane) * sv_sc;
        const ushort4 v4 = ushort4(f2bf(h.x), f2bf(h.y), f2bf(h.z), f2bf(h.w));
        const ulong idx  = ulong(s0 + r) * H + nb * 128u + col;
        if constexpr (COHERENT_Y) {
            *(coherent(device) device ushort4*)((coherent(device) device ushort*)y_sorted + idx) = v4;
        } else {
            *(device ushort4*)(y_sorted + idx) = v4;
        }
    }
}

template <uint K_BITS, uint REG_CUT, bool SWZ32 = false>
inline void exl3_moe_nax_gu_m64f_hyb_impl(device const half*          x_rot,
                                          device const int*           pairs,
                                          device const int*           off,
                                          device const int*           tiles,
                                          device const uint*          w13,
                                          device const half*          svh_13,
                                          device const half*          suh_dn,
                                          device const float*         expert_wts,
                                          device half*                mid_rot,
                                          device const uint2*         tile_map,
                                          constant Exl3FastNaxParams& p,
                                          threadgroup uchar*          s_work,
                                          uint2 tg, uint sg, uint lane) {
    const uint I     = p.inter_size;
    const uint nb_gu = I >> 7;
    const uint gx    = p.gx_swz;
    const uint nb       = (gx > 0u) ? (tg.y % nb_gu) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / nb_gu) * gx + tg.x) : tg.y;
    if (nb * 128u >= I) return;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;
    if (rows <= REG_CUT) {
        exl3f_moe_gu_reg_gemv<K_BITS, 8u, REG_CUT>(x_rot, pairs, w13, svh_13, suh_dn, expert_wts,
                                                   mid_rot, p, s_work, e, s0, rows, nb, sg, lane);
        return;
    }
    exl3_moe_nax_gu_m64f_impl<K_BITS, 64u, SWZ32>(x_rot, pairs, off, tiles, w13, svh_13, suh_dn,
                                                  expert_wts, mid_rot, tile_map, p, s_work, tg, sg, lane);
}

template <uint K_BITS, uint REG_CUT, bool SWZ32 = false>
inline void exl3_moe_nax_dn_m64f_hyb_impl(device const half*          mid_rot,
                                          device const int*           off,
                                          device const int*           tiles,
                                          device const uint*          w2,
                                          device const half*          svh_dn,
                                          device ushort*              y_sorted,
                                          device const uint2*         tile_map,
                                          constant Exl3FastNaxParams& p,
                                          threadgroup uchar*          s_work,
                                          uint2 tg, uint sg, uint lane) {
    const uint H     = p.hidden_size;
    const uint nb_dn = H >> 7;
    const uint gx    = p.gx_swz;
    const uint nb       = (gx > 0u) ? (tg.y % nb_dn) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / nb_dn) * gx + tg.x) : tg.y;
    if (nb * 128u >= H) return;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, 64u, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;
    if (rows <= REG_CUT) {
        exl3f_moe_dn_reg_gemv<K_BITS, 8u, REG_CUT>(mid_rot, w2, svh_dn, y_sorted,
                                                   p, s_work, e, s0, rows, nb, sg, lane);
        return;
    }
    exl3_moe_nax_dn_m64f_impl<K_BITS, 64u, SWZ32>(mid_rot, off, tiles, w2, svh_dn, y_sorted, tile_map,
                                                  p, s_work, tg, sg, lane);
}

#define DEFINE_EXL3_NAX_M64F_HYB(GU_NAME, DN_NAME, K_BITS, REG_CUT, SWZ)                         \
kernel void GU_NAME(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],\
                    device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],  \
                    device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],\
                    device const half* suh_dn [[buffer(6)]], device const float* expert_wts [[buffer(7)]],\
                    device half* mid_rot [[buffer(8)]], device const uint2* tile_map [[buffer(9)]],\
                    constant Exl3FastNaxParams& p [[buffer(10)]],                                \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup uchar s_work[16384];                                                 \
    exl3_moe_nax_gu_m64f_hyb_impl<K_BITS, REG_CUT, SWZ>(                                         \
        x_rot, pairs, off, tiles, w13, svh_13, suh_dn, expert_wts, mid_rot, tile_map,            \
        p, s_work, tg, sg, lane);                                                                \
}                                                                                                \
kernel void DN_NAME(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],\
                    device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],  \
                    device const half* svh_dn [[buffer(4)]], device ushort* y_sorted [[buffer(5)]],\
                    device const uint2* tile_map [[buffer(6)]],                                  \
                    constant Exl3FastNaxParams& p [[buffer(7)]],                                 \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup uchar s_work[16384];                                                 \
    exl3_moe_nax_dn_m64f_hyb_impl<K_BITS, REG_CUT, SWZ>(                                         \
        mid_rot, off, tiles, w2, svh_dn, y_sorted, tile_map, p, s_work, tg, sg, lane);           \
}

DEFINE_EXL3_NAX_M64F_HYB(exl3_moe_nax_gu_k2_m64f_hyb_r4, exl3_moe_nax_dn_k2_m64f_hyb_r4, 2u, 4u, false)
DEFINE_EXL3_NAX_M64F_HYB(exl3_moe_nax_gu_k3_m64f_hyb_r4, exl3_moe_nax_dn_k3_m64f_hyb_r4, 3u, 4u, false)
DEFINE_EXL3_NAX_M64F_HYB(exl3_moe_nax_gu_k2_m64f_hyb_r3, exl3_moe_nax_dn_k2_m64f_hyb_r3, 2u, 3u, false)
DEFINE_EXL3_NAX_M64F_HYB(exl3_moe_nax_gu_k3_m64f_hyb_r3, exl3_moe_nax_dn_k3_m64f_hyb_r3, 3u, 3u, false)

// ============================================================================
// 11c. v0.11.0 Target 2B Breakthrough: `BM=128, BN=64, BK=64` 8-SG EXL3 Prefill MoE
//      - `4M x 2N` (`SM=32, SN=32`): exact 32 float accumulators/thread + exact 16 KiB DB
//        XOR-swz64 `s_B` -> 2 TGs/core (16 SGs/core!), 2x fewer EXL3 decodes/FLOP, 2x fewer
//        barriers than `M64f`!
//      - `gu` writes raw pre-Had gate/up to `mid_g` (ypair) / `mid_u` (mid_rot);
//        `exl3_gu_had128_situ` applies Had128+SiTU+Had128 in-place into `mid_rot`.
//      - `dn` writes raw pre-Had `y_raw`; `exl3_combine_had128_prefill` fuses Had128*svh_dn
//        directly into the K=8 combine pass (0 extra DRAM bytes, 0 extra dispatches!).
// ============================================================================
template <uint K_BITS, bool OVERLAP = false>
inline void exl3_moe_nax_gu_m128_n64k64_impl(device const half*          x_rot,
                                             device const int*           pairs,
                                             device const int*           off,
                                             device const int*           tiles,
                                             device const uint*          w13,
                                             device half*                mid_g,
                                             device half*                mid_u,
                                             device const uint2*         tile_map,
                                             constant Exl3FastNaxParams& p,
                                             threadgroup half*           s_B,
                                             uint2 tg, uint sg, uint lane) {
    constexpr uint BM       = 128u;
    constexpr uint BN       = 64u;
    constexpr uint BK       = 64u;
    constexpr uint LD_B     = 64u;
    constexpr uint B_STRIDE = BN * LD_B;
    constexpr uint WPT      = 8u * K_BITS;

    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    const uint T      = p.num_rows;
    const uint n_cols = I >> 6;
    const uint gx     = p.gx_swz;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    if (col_idx >= n_cols) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint nb      = col_idx >> 1;
    const uint half_nb = col_idx & 1u;
    const uint nb_gu   = I >> 7;
    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const uint sc_n    = sg_n * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                const uint pid   = uint(pairs[s0 + r_loc]);
                const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
                x_off[i][h] = tok * H + uint(sc.x);
            }
        }
    }

    const uint kt_gu        = H >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_k  = sg >> 2;
    const uint sg_b  = sg & 3u;
    const uint r0    = (lane & 3u) * 2u;
    const uint n0_b  = sg_b * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz   = (n0_b & 7u) << 3;
    const uint kb0   = sg_k * 32u;
    const uint kb1   = kb0 + 16u;
    const uint o00   = ((kb0 +  0u) ^ swz) + r0;
    const uint o01   = ((kb0 +  8u) ^ swz) + r0;
    const uint o10   = ((kb1 +  0u) ^ swz) + r0;
    const uint o11   = ((kb1 +  8u) ^ swz) + r0;
    const threadgroup half* sb_sg_base = s_B + sc_n * LD_B;

    vec<float, 8> D0[2], D1[2];

    _Pragma("clang loop unroll(full)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        D0[0] = vec<float, 8>(0.0f); D0[1] = vec<float, 8>(0.0f);
        D1[0] = vec<float, 8>(0.0f); D1[1] = vec<float, 8>(0.0f);

        device const half* x_stream = x_rot + ulong(pass) * T * H;
        device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu + sg_k * 2u) * 8ul + (half_nb * 4u + sg_b)) * WPT;

        {
            device const uint* pw1 = pw + tile_stride;
            half4 w0a, w1a, w0b, w1b;
            exl3f_decode_words<K_BITS>(pw[lm.idx0],  pw[lm.idx1],  lm, w0a, w1a);
            exl3f_decode_words<K_BITS>(pw1[lm.idx0], pw1[lm.idx1], lm, w0b, w1b);
            *(threadgroup half2*)(s_B + n0_b * LD_B + o00) = w0a.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o01) = w0a.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o00) = w1a.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o01) = w1a.zw;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o10) = w0b.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o11) = w0b.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o10) = w1b.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o11) = w1b.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k4 = 0u; k4 < kt_gu; k4 += 4u) {
            const bool more = (k4 + 4u < kt_gu);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pw0 = pw + ulong(k4 + 4u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }
            const uint cur = (k4 >> 2) & 1u;
            const uint nxt = cur ^ 1u;
            const threadgroup half* wb = sb_sg_base + cur * B_STRIDE;
            threadgroup half* sb_n = s_B + nxt * B_STRIDE;
            if constexpr (OVERLAP) {
                if (m_frags > 0u) {
                    vec<half, 8> B0[2], B1[2];
                    nax_load_b16x32_swz64_t<half>(wb, 0u, sc, B0, B1);
                    const uint k_base = k4 << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0u; i < 2u; ++i) {
                        if (i < m_frags) {
                            vec<half, 8> A0, A1;
                            device const half* xp0 = x_stream + x_off[i][0] + k_base;
                            device const half* xp1 = x_stream + x_off[i][1] + k_base;
                            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                A0[c] = a00[c]; A0[4 + c] = a10[c];
                                A1[c] = a01[c]; A1[4 + c] = a11[c];
                            }
                            nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                            nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                        }
                    }
                }
                if (more) {
                    half4 w0a, w1a;
                    exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o00) = w0a.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o01) = w0a.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o00) = w1a.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o01) = w1a.zw;
                }
                if (m_frags > 0u) {
                    vec<half, 8> B0[2], B1[2];
                    nax_load_b16x32_swz64_t<half>(wb, 32u, sc, B0, B1);
                    const uint k_base = (k4 << 4) + 32u;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0u; i < 2u; ++i) {
                        if (i < m_frags) {
                            vec<half, 8> A0, A1;
                            device const half* xp0 = x_stream + x_off[i][0] + k_base;
                            device const half* xp1 = x_stream + x_off[i][1] + k_base;
                            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                A0[c] = a00[c]; A0[4 + c] = a10[c];
                                A1[c] = a01[c]; A1[4 + c] = a11[c];
                            }
                            nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                            nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                        }
                    }
                }
                if (more) {
                    half4 w0b, w1b;
                    exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o10) = w0b.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o11) = w0b.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o10) = w1b.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o11) = w1b.zw;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                if (m_frags > 0u) {
                    _Pragma("clang loop unroll(full)")
                    for (uint kk1 = 0u; kk1 < BK; kk1 += 32u) {
                        vec<half, 8> B0[2], B1[2];
                        nax_load_b16x32_swz64_t<half>(wb, kk1, sc, B0, B1);
                        const uint k_base = (k4 << 4) + kk1;
                        _Pragma("clang loop unroll(full)")
                        for (uint i = 0u; i < 2u; ++i) {
                            if (i < m_frags) {
                                vec<half, 8> A0, A1;
                                device const half* xp0 = x_stream + x_off[i][0] + k_base;
                                device const half* xp1 = x_stream + x_off[i][1] + k_base;
                                const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                                const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                                const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                                const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                                }
                                nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                                nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                            }
                        }
                    }
                }
                if (more) {
                    half4 w0a, w1a, w0b, w1b;
                    exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                    exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o00) = w0a.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o01) = w0a.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o00) = w1a.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o01) = w1a.zw;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o10) = w0b.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o11) = w0b.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o10) = w1b.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o11) = w1b.zw;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (m_frags > 0u) {
            device half* dst_buf = (pass == 0u) ? mid_g : mid_u;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    _Pragma("clang loop unroll(full)")
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                        if (r_loc < rows) {
                            half4 o0, o1;
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                const short j = short(h * 4u) + c;
                                o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                            }
                            device half* mp = dst_buf + ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                            *(device half4*)(mp)       = o0;
                            *(device half4*)(mp + 16u) = o1;
                        }
                    }
                }
            }
        }
        if (pass == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint K_BITS, bool OVERLAP = false>
inline void exl3_moe_nax_dn_m128_n64k64_impl(device const half*          mid_rot,
                                             device const int*           off,
                                             device const int*           tiles,
                                             device const uint*          w2,
                                             device half*                y_raw,
                                             device const uint2*         tile_map,
                                             constant Exl3FastNaxParams& p,
                                             threadgroup half*           s_B,
                                             uint2 tg, uint sg, uint lane) {
    constexpr uint BM       = 128u;
    constexpr uint BN       = 64u;
    constexpr uint BK       = 64u;
    constexpr uint LD_B     = 64u;
    constexpr uint B_STRIDE = BN * LD_B;
    constexpr uint WPT      = 8u * K_BITS;

    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    const uint n_cols = H >> 6;
    const uint gx     = p.gx_swz;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    if (col_idx >= n_cols) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint nb      = col_idx >> 1;
    const uint half_nb = col_idx & 1u;
    const uint nb_dn   = H >> 7;
    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const uint sc_n    = sg_n * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint a_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                a_off[i][h] = (s0 + r_loc) * I + uint(sc.x);
            }
        }
    }

    const uint kt_dn        = I >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_k  = sg >> 2;
    const uint sg_b  = sg & 3u;
    const uint r0    = (lane & 3u) * 2u;
    const uint n0_b  = sg_b * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz   = (n0_b & 7u) << 3;
    const uint kb0   = sg_k * 32u;
    const uint kb1   = kb0 + 16u;
    const uint o00   = ((kb0 +  0u) ^ swz) + r0;
    const uint o01   = ((kb0 +  8u) ^ swz) + r0;
    const uint o10   = ((kb1 +  0u) ^ swz) + r0;
    const uint o11   = ((kb1 +  8u) ^ swz) + r0;
    const threadgroup half* sb_sg_base = s_B + sc_n * LD_B;

    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn + sg_k * 2u) * 8ul + (half_nb * 4u + sg_b)) * WPT;
    {
        device const uint* pd1 = pd + tile_stride;
        half4 w0a, w1a, w0b, w1b;
        exl3f_decode_words<K_BITS>(pd[lm.idx0],  pd[lm.idx1],  lm, w0a, w1a);
        exl3f_decode_words<K_BITS>(pd1[lm.idx0], pd1[lm.idx1], lm, w0b, w1b);
        *(threadgroup half2*)(s_B + n0_b * LD_B + o00) = w0a.xy;
        *(threadgroup half2*)(s_B + n0_b * LD_B + o01) = w0a.zw;
        *(threadgroup half2*)(s_B + n1_b * LD_B + o00) = w1a.xy;
        *(threadgroup half2*)(s_B + n1_b * LD_B + o01) = w1a.zw;
        *(threadgroup half2*)(s_B + n0_b * LD_B + o10) = w0b.xy;
        *(threadgroup half2*)(s_B + n0_b * LD_B + o11) = w0b.zw;
        *(threadgroup half2*)(s_B + n1_b * LD_B + o10) = w1b.xy;
        *(threadgroup half2*)(s_B + n1_b * LD_B + o11) = w1b.zw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k4 = 0u; k4 < kt_dn; k4 += 4u) {
        const bool more = (k4 + 4u < kt_dn);
        uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
        if (more) {
            device const uint* pd0 = pd + ulong(k4 + 4u) * tile_stride;
            device const uint* pd1 = pd0 + tile_stride;
            wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
            wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
        }
        const uint cur = (k4 >> 2) & 1u;
        const uint nxt = cur ^ 1u;
        const threadgroup half* wb = sb_sg_base + cur * B_STRIDE;
        threadgroup half* sb_n = s_B + nxt * B_STRIDE;
        if constexpr (OVERLAP) {
            if (m_frags > 0u) {
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<half>(wb, 0u, sc, B0, B1);
                const uint k_base = k4 << 4;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        vec<half, 8> A0, A1;
                        device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                        device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            A0[c] = a00[c]; A0[4 + c] = a10[c];
                            A1[c] = a01[c]; A1[4 + c] = a11[c];
                        }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) {
                half4 w0a, w1a;
                exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o00) = w0a.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o01) = w0a.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o00) = w1a.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o01) = w1a.zw;
            }
            if (m_frags > 0u) {
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<half>(wb, 32u, sc, B0, B1);
                const uint k_base = (k4 << 4) + 32u;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        vec<half, 8> A0, A1;
                        device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                        device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            A0[c] = a00[c]; A0[4 + c] = a10[c];
                            A1[c] = a01[c]; A1[4 + c] = a11[c];
                        }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) {
                half4 w0b, w1b;
                exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o10) = w0b.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o11) = w0b.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o10) = w1b.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o11) = w1b.zw;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            if (m_frags > 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint kk1 = 0u; kk1 < BK; kk1 += 32u) {
                    vec<half, 8> B0[2], B1[2];
                    nax_load_b16x32_swz64_t<half>(wb, kk1, sc, B0, B1);
                    const uint k_base = (k4 << 4) + kk1;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0u; i < 2u; ++i) {
                        if (i < m_frags) {
                            vec<half, 8> A0, A1;
                            device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                            device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                            const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                            const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                            const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                            const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                A0[c] = a00[c]; A0[4 + c] = a10[c];
                                A1[c] = a01[c]; A1[4 + c] = a11[c];
                            }
                            nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                            nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                        }
                    }
                }
            }
            if (more) {
                half4 w0a, w1a, w0b, w1b;
                exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o00) = w0a.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o01) = w0a.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o00) = w1a.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o01) = w1a.zw;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o10) = w0b.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o11) = w0b.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o10) = w1b.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o11) = w1b.zw;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        half4 o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                            o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                        }
                        device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                        *(device half4*)(yp)       = o0;
                        *(device half4*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_EXL3_NAX_M128_N64K64(GU_NAME, DN_NAME, K_BITS, OVL)                               \
kernel void GU_NAME(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],\
                    device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],  \
                    device const uint* w13 [[buffer(4)]], device half* mid_g [[buffer(5)]],      \
                    device half* mid_u [[buffer(6)]], device const uint2* tile_map [[buffer(7)]],\
                    constant Exl3FastNaxParams& p [[buffer(8)]],                                 \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup half s_B[2u * 64u * 64u];                                            \
    exl3_moe_nax_gu_m128_n64k64_impl<K_BITS, OVL>(x_rot, pairs, off, tiles, w13, mid_g, mid_u,   \
                                                  tile_map, p, s_B, tg, sg, lane);               \
}                                                                                                \
kernel void DN_NAME(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],\
                    device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],  \
                    device half* y_raw [[buffer(4)]], device const uint2* tile_map [[buffer(5)]],\
                    constant Exl3FastNaxParams& p [[buffer(6)]],                                 \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup half s_B[2u * 64u * 64u];                                            \
    exl3_moe_nax_dn_m128_n64k64_impl<K_BITS, OVL>(mid_rot, off, tiles, w2, y_raw, tile_map,      \
                                                  p, s_B, tg, sg, lane);                         \
}

DEFINE_EXL3_NAX_M128_N64K64(exl3_moe_nax_gu_k2_m128_n64k64,     exl3_moe_nax_dn_k2_m128_n64k64,     2u, false)
DEFINE_EXL3_NAX_M128_N64K64(exl3_moe_nax_gu_k3_m128_n64k64,     exl3_moe_nax_dn_k3_m128_n64k64,     3u, false)
DEFINE_EXL3_NAX_M128_N64K64(exl3_moe_nax_gu_k2_m128_n64k64_ovl, exl3_moe_nax_dn_k2_m128_n64k64_ovl, 2u, true)
DEFINE_EXL3_NAX_M128_N64K64(exl3_moe_nax_gu_k3_m128_n64k64_ovl, exl3_moe_nax_dn_k3_m128_n64k64_ovl, 3u, true)

// ============================================================================
// 11d. v0.12.0 Target 1B: Fused `BM=128, BN=128 (2x64), BK=64` EXL3 `gu` + Had128 + SiTU + Had128
//      - Keeps EXACT `32` FP32 accumulators/thread + EXACT `16 KiB` DB XOR-swz64 `s_B` (2 TGs/core!)
//      - Loops `sub = 0..3` (`pass = sub>>1`, `half_nb = sub&1`) over ONE 128-col Had128 block `nb`:
//        * `sub=0,1` (`pass=0`): writes `mid_g` (32 KiB/TG, L2-hot!)
//        * `sub=2`   (`pass=1, half_nb=0`): writes `mid_rot[0..63]` (16 KiB/TG, L2-hot, overwritten in-place!)
//        * `sub=3`   (`pass=1, half_nb=1`): writes `s_B` directly (`128x64` halfs = EXACT 16,384 B, 0 device write!)
//      - Eliminates `exl3_gu_had128_situ` dispatch + barrier (`240 -> 192` total disp!) AND eliminates
//        216 MiB/visit of DRAM roundtrip at T=4096. Strictly 0-bit-diff vs `M128N64K64`!
// ============================================================================
template <uint K_BITS, bool OVERLAP = false>
inline void exl3_moe_nax_gu_m128_fused_impl(device const half*          x_rot,
                                            device const int*           pairs,
                                            device const int*           off,
                                            device const int*           tiles,
                                            device const uint*          w13,
                                            device const half*          svh_13,
                                            device const half*          suh_dn,
                                            device const float*         expert_wts,
                                            device half*                mid_g,
                                            device half*                mid_rot,
                                            device const uint2*         tile_map,
                                            constant Exl3FastNaxParams& p,
                                            threadgroup half*           s_B,
                                            uint2 tg, uint sg, uint lane) {
    constexpr uint BM       = 128u;
    constexpr uint BN       = 64u;
    constexpr uint BK       = 64u;
    constexpr uint LD_B     = 64u;
    constexpr uint B_STRIDE = BN * LD_B; // 4096 halfs = 8192 B (DB = 16384 B = exact 128x64 half epilogue!)
    constexpr uint WPT      = 8u * K_BITS;

    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint T     = p.num_rows;
    const uint nb_gu = I >> 7;
    const uint gx    = p.gx_swz;
    const uint nb       = (gx > 0u) ? (tg.y % nb_gu) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / nb_gu) * gx + tg.x) : tg.y;
    if (nb >= nb_gu) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const uint sc_n    = sg_n * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                const uint pid   = uint(pairs[s0 + r_loc]);
                const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
                x_off[i][h] = tok * H + uint(sc.x);
            }
        }
    }

    const uint kt_gu        = H >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_k  = sg >> 2;
    const uint sg_b  = sg & 3u;
    const uint r0    = (lane & 3u) * 2u;
    const uint n0_b  = sg_b * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz   = (n0_b & 7u) << 3;
    const uint kb0   = sg_k * 32u;
    const uint kb1   = kb0 + 16u;
    const uint o00   = ((kb0 +  0u) ^ swz) + r0;
    const uint o01   = ((kb0 +  8u) ^ swz) + r0;
    const uint o10   = ((kb1 +  0u) ^ swz) + r0;
    const uint o11   = ((kb1 +  8u) ^ swz) + r0;
    const threadgroup half* sb_sg_base = s_B + sc_n * LD_B;

    vec<float, 8> D0[2], D1[2];

    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint pass    = sub >> 1;
        const uint half_nb = sub & 1u;
        if (sub > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        D0[0] = vec<float, 8>(0.0f); D0[1] = vec<float, 8>(0.0f);
        D1[0] = vec<float, 8>(0.0f); D1[1] = vec<float, 8>(0.0f);

        device const half* x_stream = x_rot + ulong(pass) * T * H;
        device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu + sg_k * 2u) * 8ul + (half_nb * 4u + sg_b)) * WPT;

        {
            device const uint* pw1 = pw + tile_stride;
            half4 w0a, w1a, w0b, w1b;
            exl3f_decode_words<K_BITS>(pw[lm.idx0],  pw[lm.idx1],  lm, w0a, w1a);
            exl3f_decode_words<K_BITS>(pw1[lm.idx0], pw1[lm.idx1], lm, w0b, w1b);
            *(threadgroup half2*)(s_B + n0_b * LD_B + o00) = w0a.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o01) = w0a.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o00) = w1a.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o01) = w1a.zw;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o10) = w0b.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o11) = w0b.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o10) = w1b.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o11) = w1b.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k4 = 0u; k4 < kt_gu; k4 += 4u) {
            const bool more = (k4 + 4u < kt_gu);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pw0 = pw + ulong(k4 + 4u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }
            const uint cur = (k4 >> 2) & 1u;
            const uint nxt = cur ^ 1u;
            const threadgroup half* wb = sb_sg_base + cur * B_STRIDE;
            threadgroup half* sb_n = s_B + nxt * B_STRIDE;
            if constexpr (OVERLAP) {
                if (m_frags > 0u) {
                    vec<half, 8> B0[2], B1[2];
                    nax_load_b16x32_swz64_t<half>(wb, 0u, sc, B0, B1);
                    const uint k_base = k4 << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0u; i < 2u; ++i) {
                        if (i < m_frags) {
                            vec<half, 8> A0, A1;
                            device const half* xp0 = x_stream + x_off[i][0] + k_base;
                            device const half* xp1 = x_stream + x_off[i][1] + k_base;
                            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                A0[c] = a00[c]; A0[4 + c] = a10[c];
                                A1[c] = a01[c]; A1[4 + c] = a11[c];
                            }
                            nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                            nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                        }
                    }
                }
                if (more) {
                    half4 w0a, w1a;
                    exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o00) = w0a.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o01) = w0a.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o00) = w1a.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o01) = w1a.zw;
                }
                if (m_frags > 0u) {
                    vec<half, 8> B0[2], B1[2];
                    nax_load_b16x32_swz64_t<half>(wb, 32u, sc, B0, B1);
                    const uint k_base = (k4 << 4) + 32u;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0u; i < 2u; ++i) {
                        if (i < m_frags) {
                            vec<half, 8> A0, A1;
                            device const half* xp0 = x_stream + x_off[i][0] + k_base;
                            device const half* xp1 = x_stream + x_off[i][1] + k_base;
                            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                A0[c] = a00[c]; A0[4 + c] = a10[c];
                                A1[c] = a01[c]; A1[4 + c] = a11[c];
                            }
                            nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                            nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                        }
                    }
                }
                if (more) {
                    half4 w0b, w1b;
                    exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o10) = w0b.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o11) = w0b.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o10) = w1b.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o11) = w1b.zw;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                if (m_frags > 0u) {
                    _Pragma("clang loop unroll(full)")
                    for (uint kk1 = 0u; kk1 < BK; kk1 += 32u) {
                        vec<half, 8> B0[2], B1[2];
                        nax_load_b16x32_swz64_t<half>(wb, kk1, sc, B0, B1);
                        const uint k_base = (k4 << 4) + kk1;
                        _Pragma("clang loop unroll(full)")
                        for (uint i = 0u; i < 2u; ++i) {
                            if (i < m_frags) {
                                vec<half, 8> A0, A1;
                                device const half* xp0 = x_stream + x_off[i][0] + k_base;
                                device const half* xp1 = x_stream + x_off[i][1] + k_base;
                                const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                                const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                                const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                                const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                                }
                                nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                                nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                            }
                        }
                    }
                }
                if (more) {
                    half4 w0a, w1a, w0b, w1b;
                    exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                    exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o00) = w0a.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o01) = w0a.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o00) = w1a.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o01) = w1a.zw;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o10) = w0b.xy;
                    *(threadgroup half2*)(sb_n + n0_b * LD_B + o11) = w0b.zw;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o10) = w1b.xy;
                    *(threadgroup half2*)(sb_n + n1_b * LD_B + o11) = w1b.zw;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (sub < 3u) {
            if (m_frags > 0u) {
                device half* dst_base = (pass == 0u)
                                      ? (mid_g + nb * 128u + half_nb * 64u)
                                      : (mid_rot + nb * 128u);
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        _Pragma("clang loop unroll(full)")
                        for (uint h = 0u; h < 2u; ++h) {
                            const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                            if (r_loc < rows) {
                                half4 o0, o1;
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    const short j = short(h * 4u) + c;
                                    o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                    o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                                }
                                device half* mp = dst_base + ulong(s0 + r_loc) * I + sc_n + uint(sc.x);
                                *(device half4*)(mp)       = o0;
                                *(device half4*)(mp + 16u) = o1;
                            }
                        }
                    }
                }
            }
        } else {
            // `sub == 3` (`pass=1, half_nb=1`): stage `128x64` halfs directly in `s_B` (0 device write!)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (m_frags > 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        _Pragma("clang loop unroll(full)")
                        for (uint h = 0u; h < 2u; ++h) {
                            const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                            if (r_loc < rows) {
                                half4 o0, o1;
                                _Pragma("clang loop unroll(full)")
                                for (short c = 0; c < 4; ++c) {
                                    const short j = short(h * 4u) + c;
                                    o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                    o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                                }
                                threadgroup half* sp = s_B + r_loc * 64u + sc_n + uint(sc.x);
                                *(threadgroup half4*)(sp)       = o0;
                                *(threadgroup half4*)(sp + 16u) = o1;
                            }
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint col = lane * 4u;
    const float4 vg_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * 128u + col));
    const float4 vu_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * 128u + col));
    const float4 sd_sc = float4(*(device const half4*)(suh_dn + ulong(e) * I + nb * 128u + col));
    for (uint r = sg; r < rows; r += 8u) {
        const ulong off_r = ulong(s0 + r) * I + nb * 128u + col;
        const half4 gp4 = *(device const half4*)(mid_g + off_r);
        const half4 up4 = (lane < 16u)
                        ? *(device const half4*)(mid_rot + off_r)
                        : *(threadgroup const half4*)(s_B + r * 64u + (col - 64u));
        const float4 hg = exl3f_had128_sg(float4(gp4), lane) * vg_sc;
        const float4 hu = exl3f_had128_sg(float4(up4), lane) * vu_sc;
        const float  wt = expert_wts[uint(pairs[s0 + r])];
        const float4 act = float4(
            ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
        ) * sd_sc;
        const float4 rot = exl3f_had128_sg(act, lane);
        *(device half4*)(mid_rot + off_r) = half4(exl3f_f32_to_half_safe(rot.x),
                                                  exl3f_f32_to_half_safe(rot.y),
                                                  exl3f_f32_to_half_safe(rot.z),
                                                  exl3f_f32_to_half_safe(rot.w));
    }
}

#define DEFINE_EXL3_NAX_GU_M128_FUSED(GU_NAME, K_BITS, OVL)                                      \
kernel void GU_NAME(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],\
                    device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],  \
                    device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],\
                    device const half* suh_dn [[buffer(6)]], device const float* expert_wts [[buffer(7)]],\
                    device half* mid_g [[buffer(8)]], device half* mid_rot [[buffer(9)]],        \
                    device const uint2* tile_map [[buffer(10)]],                                 \
                    constant Exl3FastNaxParams& p [[buffer(11)]],                                \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup half s_B[2u * 64u * 64u];                                            \
    exl3_moe_nax_gu_m128_fused_impl<K_BITS, OVL>(x_rot, pairs, off, tiles, w13, svh_13, suh_dn,  \
                                                 expert_wts, mid_g, mid_rot, tile_map,           \
                                                 p, s_B, tg, sg, lane);                          \
}

DEFINE_EXL3_NAX_GU_M128_FUSED(exl3_moe_nax_gu_k2_m128_fused, 2u, true)
DEFINE_EXL3_NAX_GU_M128_FUSED(exl3_moe_nax_gu_k3_m128_fused, 3u, true)

// Zero-TG coalesced Had128 + SiTU + Had128 epilogue for `gu_m128_n64k64` (`mid_g + mid_u -> mid_u` in-place!)
kernel void exl3_gu_had128_situ(device const half*          mid_g      [[buffer(0)]],
                                device half*                mid_u      [[buffer(1)]],
                                device const int*           pairs      [[buffer(2)]],
                                device const int*           off        [[buffer(3)]],
                                device const int*           expert_ids [[buffer(4)]],
                                device const float*         expert_wts [[buffer(5)]],
                                device const half*          svh_13     [[buffer(6)]],
                                device const half*          suh_dn     [[buffer(7)]],
                                constant Exl3FastNaxParams& p          [[buffer(8)]],
                                uint2 tg   [[threadgroup_position_in_grid]],
                                uint  sg   [[simdgroup_index_in_threadgroup]],
                                uint  lane [[thread_index_in_simdgroup]]) {
    const uint s = tg.y * 8u + sg;
    const uint valid_pairs = uint(off[p.num_experts]);
    if (s >= valid_pairs) return;
    const uint I   = p.inter_size;
    const uint nb  = tg.x;
    const uint col = nb * 128u + lane * 4u;
    if (col + 3u >= I) return;

    const uint  pid = uint(pairs[s]);
    const uint  e   = uint(expert_ids[pid]);
    const float wt  = expert_wts[pid];
    const ulong off_s = ulong(s) * I + col;
    const half4 gp4 = *(device const half4*)(mid_g + off_s);
    const half4 up4 = *(device const half4*)(mid_u + off_s);
    const float4 vg_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 0ul) * I + col));
    const float4 vu_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 1ul) * I + col));
    const float4 sd_sc = float4(*(device const half4*)(suh_dn + ulong(e) * I + col));
    const float4 hg = exl3f_had128_sg(float4(gp4), lane) * vg_sc;
    const float4 hu = exl3f_had128_sg(float4(up4), lane) * vu_sc;
    const float4 act = float4(
        ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
        ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
        ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
        ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
    ) * sd_sc;
    const float4 rot = exl3f_had128_sg(act, lane);
    *(device half4*)(mid_u + off_s) = half4(exl3f_f32_to_half_safe(rot.x),
                                            exl3f_f32_to_half_safe(rot.y),
                                            exl3f_f32_to_half_safe(rot.z),
                                            exl3f_f32_to_half_safe(rot.w));
}

// Fused Had128 * svh_dn + deterministic ascending K=8 combine (`y_raw -> out_moe`, 1-step prefetched!)
kernel void exl3_combine_had128_prefill(device const half*          y_raw      [[buffer(0)]],
                                        device const int*           expert_ids [[buffer(1)]],
                                        device const int*           inv_perm   [[buffer(2)]],
                                        device const half*          svh_dn     [[buffer(3)]],
                                        device ushort*              out_moe    [[buffer(4)]],
                                        constant Exl3FastNaxParams& p          [[buffer(5)]],
                                        uint2 tg   [[threadgroup_position_in_grid]],
                                        uint  sg   [[simdgroup_index_in_threadgroup]],
                                        uint  lane [[thread_index_in_simdgroup]]) {
    const uint tok = tg.y * 8u + sg;
    if (tok >= p.num_rows) return;
    const uint H   = p.hidden_size;
    const uint K   = p.topk;
    const uint col = tg.x * 128u + lane * 4u;
    if (col + 3u >= H) return;

    float4 acc = float4(0.0f);
    int   e_cur  = (K > 0u) ? expert_ids[tok * K] : -1;
    bool  ok_cur = (e_cur >= 0 && uint(e_cur) < p.num_experts);
    half4 op_cur = ok_cur ? *(device const half4*)(y_raw + ulong(uint(inv_perm[tok * K])) * H + col) : half4(0.0h);
    half4 sv_cur = ok_cur ? *(device const half4*)(svh_dn + ulong(uint(e_cur)) * H + col) : half4(0.0h);

    for (uint k = 0u; k < K; ++k) {
        int   e_nxt  = -1;
        bool  ok_nxt = false;
        half4 op_nxt = half4(0.0h), sv_nxt = half4(0.0h);
        if (k + 1u < K) {
            const uint pid_n = tok * K + k + 1u;
            e_nxt  = expert_ids[pid_n];
            ok_nxt = (e_nxt >= 0 && uint(e_nxt) < p.num_experts);
            if (ok_nxt) {
                op_nxt = *(device const half4*)(y_raw + ulong(uint(inv_perm[pid_n])) * H + col);
                sv_nxt = *(device const half4*)(svh_dn + ulong(uint(e_nxt)) * H + col);
            }
        }
        if (ok_cur) {
            const float4 h = exl3f_had128_sg(float4(op_cur), lane) * float4(sv_cur);
            acc += float4(rA_f32(h.x), rA_f32(h.y), rA_f32(h.z), rA_f32(h.w));
        }
        ok_cur = ok_nxt; op_cur = op_nxt; sv_cur = sv_nxt;
    }
    *(device ushort4*)(out_moe + ulong(tok) * H + col) =
        ushort4(f2bf(acc.x), f2bf(acc.y), f2bf(acc.z), f2bf(acc.w));
}

// ============================================================================
// 11d. v0.13.0 BREAKTHROUGH: High-Occupancy EXL3 Batch MoE (`SB8` 8 KiB = 32/32 SGs/core!
//      + `DB16` 16 KiB) with `SWZ32=true`, `2K x 4N` (`rows<=16`), `2M x 4N SM=16` (`17..32`),
//      ZERO global `mid_rot` spill & ZERO `mem_device` barrier for `rows <= 32`,
//      + optional `144d` Fused Last-TG Combine (`FUSED_COMB=true`, `nb_dn=18`, `ushort4`!)
// ============================================================================
inline void exl3_load_b16x16_swz32_half(const threadgroup half* base,
                                        uint k_off16,
                                        short2 sc,
                                        thread vec<half, 8>& B0,
                                        thread vec<half, 8>& B1) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const uint swz = ((r0 >> 1) & 1u) << 4;
    const uint ck  = (k_off16 + cx) ^ swz;
    const vec<half, 4> b00 = *(const threadgroup vec<half, 4>*)(base + r0 * 32u + ck);
    const vec<half, 4> b01 = *(const threadgroup vec<half, 4>*)(base + r1 * 32u + ck);
    const vec<half, 4> b10 = *(const threadgroup vec<half, 4>*)(base + (16u + r0) * 32u + ck);
    const vec<half, 4> b11 = *(const threadgroup vec<half, 4>*)(base + (16u + r1) * 32u + ck);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[j] = b00[j]; B0[4 + j] = b01[j];
        B1[j] = b10[j]; B1[4 + j] = b11[j];
    }
}

// ============================================================================
// 11g. v0.13.0 BREAKTHROUGH: 36-TG/Expert (`4-SG 128T`, `BN=64`, `BK=32` DB = `8 KiB` `SWZ32`)
//      Split-Pass `gu` (gate/up parallel -> 4x MORE TGs: 36 vs 9/expert!) + `dn` (36 vs 18/expert!)
//      - ZERO TG & ZERO BARRIERS for `rows <= REG_CUT`
//      - `2K x 2N` (`rows <= 16`), `2M x 2N SM=16` (`17..32`), `2M x 2N SM=32` (`33..64`) -> 100% active SGs!
//      - ZERO `Had128`, ZERO `s_out`, ZERO `mem_device` barrier inside GEMMs!
// ============================================================================
template <uint K_BITS, uint REG_CUT>
inline void exl3_moe_nax_gu_v013_bn64p_impl(device const half*          x_rot,
                                            device const int*           pairs,
                                            device const int*           off,
                                            device const int*           tiles,
                                            device const uint*          w13,
                                            device half*                mid_g,
                                            device half*                mid_u,
                                            device const uint2*         tile_map,
                                            constant Exl3FastNaxParams& p,
                                            threadgroup uchar*          s_work,
                                            uint2 tg, uint sg, uint lane) {
    constexpr uint BM = 64u, BN = 64u, SN = 32u, LD_B = 32u, B_STRIDE = BN * LD_B, WPT = 8u * K_BITS;
    const uint H       = p.hidden_size;
    const uint I       = p.inter_size;
    const uint T       = p.num_rows;
    const uint nb_gu   = I >> 7;
    const uint n_cols2 = (I >> 6) * 2u; // 36 TGs/expert!
    const uint gx      = p.gx_swz;
    const uint idx2     = (gx > 0u) ? (tg.y % n_cols2) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols2) * gx + tg.x) : tg.y;
    if (idx2 >= n_cols2) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint pass     = idx2 & 1u;
    const uint col_idx  = idx2 >> 1;
    const uint nb       = col_idx >> 1;
    const uint half_nb  = col_idx & 1u;
    const uint kt_gu    = H >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_w     = half_nb * 4u + sg;
    const uint r0       = (lane & 3u) * 2u;
    const uint r2       = r0 + 8u;
    device const half* x_stream = x_rot + ulong(pass) * T * H;
    device half* dst_buf        = (pass == 0u) ? mid_g : mid_u;
    device const uint* pw       = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg_w) * WPT;

    if constexpr (REG_CUT > 0u) {
        if (rows <= REG_CUT) {
            const uint c0 = lane >> 2, c1 = c0 + 8u;
            uint tok_off[REG_CUT];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < REG_CUT; ++q) {
                const uint pr = uint(pairs[s0 + min(q, rows - 1u)]);
                tok_off[q] = ((p.topk == 8u) ? (pr >> 3) : (pr / p.topk)) * H;
            }
            auto run_q = [&](auto q_tag) {
                constexpr uint Q = decltype(q_tag)::value;
                float a0[Q], a1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
                device const uint* pcur = pw;
                uint wa = pcur[lm.idx0], wb = pcur[lm.idx1];
                pcur += tile_stride;
                for (uint kt = 0u; kt < kt_gu; kt += 4u) {
                    half2 h0[Q], h1[Q];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < 4u; ++u) {
                        uint wa_n = 0u, wb_n = 0u;
                        if (u < 3u || (kt + 4u < kt_gu)) { wa_n = pcur[lm.idx0]; wb_n = pcur[lm.idx1]; pcur += tile_stride; }
                        half4 w0, w1;
                        exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                        const uint k0 = (kt + u) << 4;
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) {
                            device const half* xr = x_stream + tok_off[q] + k0;
                            const half2 xlo = *(device const half2*)(xr + r0);
                            const half2 xhi = *(device const half2*)(xr + r2);
                            h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                            h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                        }
                        wa = wa_n; wb = wb_n;
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        a0[q] += float(h0[q].x) + float(h0[q].y);
                        a1[q] += float(h1[q].x) + float(h1[q].y);
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                    a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                    const half v0 = exl3f_f32_to_half_safe(a0[q] * 256.0f);
                    const half v1 = exl3f_f32_to_half_safe(a1[q] * 256.0f);
                    const half n0 = simd_shuffle_down(v0, ushort(4));
                    const half n1 = simd_shuffle_down(v1, ushort(4));
                    if ((lane & 7u) == 0u) {
                        device half* dp = dst_buf + ulong(s0 + q) * I + col_idx * BN + sg * 16u;
                        *(device half2*)(dp + c0) = half2(v0, n0);
                        *(device half2*)(dp + c1) = half2(v1, n1);
                    }
                }
            };
            if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
            else if constexpr (REG_CUT == 2u) run_q(integral_constant<uint, 2u>{});
            else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
            else if constexpr (REG_CUT == 3u) run_q(integral_constant<uint, 3u>{});
            else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
            else                 run_q(integral_constant<uint, 4u>{});
            return;
        }
    }

    threadgroup half* s_B = (threadgroup half*)s_work; // 2 * 64 * 32 * 2 B = exact 8 KiB!
    const uint n0_b  = sg * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz_b = ((n0_b >> 1) & 1u) << 4;
    const uint kb0_b = swz_b;
    const uint kb1_b = 16u ^ swz_b;
    const uint sc_n  = (sg & 1u) * SN;
    const short2 sc  = nax_frag16_coord(lane);

    auto store_b0 = [&](uint wa0, uint wb0, threadgroup half* sb_dst) {
        half4 w0a, w1a;
        exl3f_decode_words<K_BITS>(wa0, wb0, lm, w0a, w1a);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r0) = w0a.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r2) = w0a.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r0) = w1a.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r2) = w1a.zw;
    };
    auto store_b1 = [&](uint wa1, uint wb1, threadgroup half* sb_dst) {
        half4 w0b, w1b;
        exl3f_decode_words<K_BITS>(wa1, wb1, lm, w0b, w1b);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r0) = w0b.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r2) = w0b.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r0) = w1b.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r2) = w1b.zw;
    };
    auto store_b = [&](uint wa0, uint wb0, uint wa1, uint wb1, threadgroup half* sb_dst) {
        store_b0(wa0, wb0, sb_dst);
        store_b1(wa1, wb1, sb_dst);
    };

    if (rows <= 16u) {
        const uint sg_k  = sg >> 1;
        const uint k_off = sg_k * 16u;
        const uint p0    = uint(pairs[s0 + min(uint(sc.y), rows - 1u)]);
        const uint p1    = uint(pairs[s0 + min(8u + uint(sc.y), rows - 1u)]);
        const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x) + k_off;
        const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        store_b(pw[lm.idx0], pw[lm.idx1], pw[tile_stride + lm.idx0], pw[tile_stride + lm.idx1], s_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
            const bool more = (k2 + 2u < kt_gu);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0, B1;
            exl3_load_b16x16_swz32_half(s_B + cur * B_STRIDE + sc_n * LD_B, k_off, sc, B0, B1);
            const uint k_base = k2 << 4;
            const vec<half, 4> a0 = *(device const vec<half, 4>*)(x_stream + x_off0 + k_base);
            const vec<half, 4> a1 = *(device const vec<half, 4>*)(x_stream + x_off1 + k_base);
            vec<half, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
            nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
            if (more) {
                const uint nxt = ((k2 >> 1) + 1u) & 1u;
                store_b(wa0_n, wb0_n, wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_red = (threadgroup float*)s_work; // 2 * 32 * 16 * 4 B = 4 KiB!
        const uint ro = ((sg & 1u) * 32u + lane) * 16u;
        if (sg_k == 1u) {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = D0[j]; s_red[ro + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    half4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = exl3f_f32_to_half_safe(D0[j] + s_red[ro + uint(j)]);
                        o1[c] = exl3f_f32_to_half_safe(D1[j] + s_red[ro + 8u + uint(j)]);
                    }
                    device half* dp = dst_buf + ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                    *(device half4*)(dp) = o0; *(device half4*)(dp + 16u) = o1;
                }
            }
        }
        return;
    }

    if (rows <= 32u) {
        const uint sg_m  = sg >> 1;
        const uint sr    = sg_m * 16u;
        const uint p0    = uint(pairs[s0 + min(sr + uint(sc.y), rows - 1u)]);
        const uint p1    = uint(pairs[s0 + min(sr + 8u + uint(sc.y), rows - 1u)]);
        const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x);
        const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x);
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        store_b(pw[lm.idx0], pw[lm.idx1], pw[tile_stride + lm.idx0], pw[tile_stride + lm.idx1], s_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
            const bool more = (k2 + 2u < kt_gu);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0[2], B1[2];
            nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
            const uint k_base = k2 << 4;
            device const half* xp0 = x_stream + x_off0 + k_base;
            device const half* xp1 = x_stream + x_off1 + k_base;
            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
            vec<half, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
            nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
            if (more) store_b0(wa0_n, wb0_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
            nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
            if (more) {
                store_b1(wa1_n, wb1_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = sr + h * 8u + uint(sc.y);
            if (r_loc < rows) {
                half4 o0, o1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[j]); o1[c] = exl3f_f32_to_half_safe(D1[j]); }
                device half* dp = dst_buf + ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                *(device half4*)(dp) = o0; *(device half4*)(dp + 16u) = o1;
            }
        }
        return;
    }

    const uint sg_m      = sg >> 1;
    const uint sr        = sg_m * 32u;
    const uint m_rows_sg = (rows > sr) ? min(32u, rows - sr) : 0u;
    const uint m_frags   = (m_rows_sg + 15u) >> 4;
    uint x_off[2][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 2u; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint pr = uint(pairs[s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)]);
            x_off[i][h] = ((p.topk == 8u) ? (pr >> 3) : (pr / p.topk)) * H + uint(sc.x);
        }
    }
    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    store_b(pw[lm.idx0], pw[lm.idx1], pw[tile_stride + lm.idx0], pw[tile_stride + lm.idx1], s_B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
        const bool more = (k2 + 2u < kt_gu);
        uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
        if (more) {
            device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
            device const uint* pw1 = pw0 + tile_stride;
            wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
            wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
        }
        if (m_frags > 0u) {
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0[2], B1[2];
            nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
            const uint k_base = k2 << 4;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    device const half* xp0 = x_stream + x_off[i][0] + k_base;
                    device const half* xp1 = x_stream + x_off[i][1] + k_base;
                    const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                    const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                    const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                    const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                    vec<half, 8> A0, A1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                    nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                    nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                }
            }
        }
        if (more) {
            const uint nxt = ((k2 >> 1) + 1u) & 1u;
            store_b(wa0_n, wb0_n, wa1_n, wb1_n, s_B + nxt * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        half4 o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[i][j]); o1[c] = exl3f_f32_to_half_safe(D1[i][j]); }
                        device half* dp = dst_buf + ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                        *(device half4*)(dp) = o0; *(device half4*)(dp + 16u) = o1;
                    }
                }
            }
        }
    }
}

template <uint K_BITS, uint REG_CUT>
inline void exl3_moe_nax_dn_v013_bn64m64_impl(device const half*          mid_rot,
                                              device const int*           off,
                                              device const int*           tiles,
                                              device const uint*          w2,
                                              device half*                y_raw,
                                              device const uint2*         tile_map,
                                              constant Exl3FastNaxParams& p,
                                              threadgroup uchar*          s_work,
                                              uint2 tg, uint sg, uint lane) {
    constexpr uint BM = 64u, BN = 64u, SN = 32u, LD_B = 32u, B_STRIDE = BN * LD_B, WPT = 8u * K_BITS;
    const uint H       = p.hidden_size;
    const uint I       = p.inter_size;
    const uint n_cols  = H >> 6;
    const uint nb_dn   = H >> 7;
    const uint gx      = p.gx_swz;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    if (col_idx >= n_cols) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint nb      = col_idx >> 1;
    const uint half_nb = col_idx & 1u;
    const uint kt_dn   = I >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_w    = half_nb * 4u + sg;
    const uint r0      = (lane & 3u) * 2u;
    const uint r2      = r0 + 8u;
    device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg_w) * WPT;

    if constexpr (REG_CUT > 0u) {
        if (rows <= REG_CUT) {
            const uint c0 = lane >> 2, c1 = c0 + 8u;
            device const half* m_base = mid_rot + ulong(s0) * I;
            uint m_off[REG_CUT];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < REG_CUT; ++q) m_off[q] = min(q, rows - 1u) * I;
            auto run_q = [&](auto q_tag) {
                constexpr uint Q = decltype(q_tag)::value;
                float a0[Q], a1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
                device const uint* pcur = pd;
                uint wa = pcur[lm.idx0], wb = pcur[lm.idx1];
                pcur += tile_stride;
                for (uint kt = 0u; kt < kt_dn; kt += 4u) {
                    half2 h0[Q], h1[Q];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < 4u; ++u) {
                        uint wa_n = 0u, wb_n = 0u;
                        if (u < 3u || (kt + 4u < kt_dn)) { wa_n = pcur[lm.idx0]; wb_n = pcur[lm.idx1]; pcur += tile_stride; }
                        half4 w0, w1;
                        exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                        const uint k0 = (kt + u) << 4;
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) {
                            device const half* mr = m_base + m_off[q] + k0;
                            const half2 xlo = *(device const half2*)(mr + r0);
                            const half2 xhi = *(device const half2*)(mr + r2);
                            h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                            h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                        }
                        wa = wa_n; wb = wb_n;
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        a0[q] += float(h0[q].x) + float(h0[q].y);
                        a1[q] += float(h1[q].x) + float(h1[q].y);
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                    a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                    const half v0 = exl3f_f32_to_half_safe(a0[q] * 256.0f);
                    const half v1 = exl3f_f32_to_half_safe(a1[q] * 256.0f);
                    const half n0 = simd_shuffle_down(v0, ushort(4));
                    const half n1 = simd_shuffle_down(v1, ushort(4));
                    if ((lane & 7u) == 0u) {
                        device half* yp = y_raw + ulong(s0 + q) * H + col_idx * BN + sg * 16u;
                        *(device half2*)(yp + c0) = half2(v0, n0);
                        *(device half2*)(yp + c1) = half2(v1, n1);
                    }
                }
            };
            if (rows == 1u)      run_q(integral_constant<uint, 1u>{});
            else if constexpr (REG_CUT == 2u) run_q(integral_constant<uint, 2u>{});
            else if (rows == 2u) run_q(integral_constant<uint, 2u>{});
            else if constexpr (REG_CUT == 3u) run_q(integral_constant<uint, 3u>{});
            else if (rows == 3u) run_q(integral_constant<uint, 3u>{});
            else                 run_q(integral_constant<uint, 4u>{});
            return;
        }
    }

    threadgroup half* s_B = (threadgroup half*)s_work;
    const uint n0_b  = sg * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz_b = ((n0_b >> 1) & 1u) << 4;
    const uint kb0_b = swz_b;
    const uint kb1_b = 16u ^ swz_b;
    const uint sc_n  = (sg & 1u) * SN;
    const short2 sc  = nax_frag16_coord(lane);

    auto store_b0 = [&](uint wa0, uint wb0, threadgroup half* sb_dst) {
        half4 w0a, w1a;
        exl3f_decode_words<K_BITS>(wa0, wb0, lm, w0a, w1a);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r0) = w0a.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r2) = w0a.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r0) = w1a.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r2) = w1a.zw;
    };
    auto store_b1 = [&](uint wa1, uint wb1, threadgroup half* sb_dst) {
        half4 w0b, w1b;
        exl3f_decode_words<K_BITS>(wa1, wb1, lm, w0b, w1b);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r0) = w0b.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r2) = w0b.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r0) = w1b.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r2) = w1b.zw;
    };
    auto store_b = [&](uint wa0, uint wb0, uint wa1, uint wb1, threadgroup half* sb_dst) {
        store_b0(wa0, wb0, sb_dst);
        store_b1(wa1, wb1, sb_dst);
    };

    if (rows <= 16u) {
        const uint sg_k   = sg >> 1;
        const uint k_off  = sg_k * 16u;
        const uint a_off0 = (s0 + min(uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        const uint a_off1 = (s0 + min(8u + uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        store_b(pd[lm.idx0], pd[lm.idx1], pd[tile_stride + lm.idx0], pd[tile_stride + lm.idx1], s_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
            const bool more = (k2 + 2u < kt_dn);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                device const uint* pd1 = pd0 + tile_stride;
                wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0, B1;
            exl3_load_b16x16_swz32_half(s_B + cur * B_STRIDE + sc_n * LD_B, k_off, sc, B0, B1);
            const uint k_base = k2 << 4;
            const vec<half, 4> a0 = *(device const vec<half, 4>*)(mid_rot + a_off0 + k_base);
            const vec<half, 4> a1 = *(device const vec<half, 4>*)(mid_rot + a_off1 + k_base);
            vec<half, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
            nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
            if (more) {
                const uint nxt = ((k2 >> 1) + 1u) & 1u;
                store_b(wa0_n, wb0_n, wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_red = (threadgroup float*)s_work;
        const uint ro = ((sg & 1u) * 32u + lane) * 16u;
        if (sg_k == 1u) {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = D0[j]; s_red[ro + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    half4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = exl3f_f32_to_half_safe(D0[j] + s_red[ro + uint(j)]);
                        o1[c] = exl3f_f32_to_half_safe(D1[j] + s_red[ro + 8u + uint(j)]);
                    }
                    device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                    *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
                }
            }
        }
        return;
    }

    if (rows <= 32u) {
        const uint sg_m   = sg >> 1;
        const uint sr     = sg_m * 16u;
        const uint a_off0 = (s0 + min(sr + uint(sc.y), rows - 1u)) * I + uint(sc.x);
        const uint a_off1 = (s0 + min(sr + 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        store_b(pd[lm.idx0], pd[lm.idx1], pd[tile_stride + lm.idx0], pd[tile_stride + lm.idx1], s_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
            const bool more = (k2 + 2u < kt_dn);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                device const uint* pd1 = pd0 + tile_stride;
                wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0[2], B1[2];
            nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
            const uint k_base = k2 << 4;
            device const half* ap0 = mid_rot + a_off0 + k_base;
            device const half* ap1 = mid_rot + a_off1 + k_base;
            const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
            const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
            const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
            const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
            vec<half, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
            nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
            if (more) store_b0(wa0_n, wb0_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
            nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
            if (more) {
                store_b1(wa1_n, wb1_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = sr + h * 8u + uint(sc.y);
            if (r_loc < rows) {
                half4 o0, o1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[j]); o1[c] = exl3f_f32_to_half_safe(D1[j]); }
                device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
            }
        }
        return;
    }

    const uint sg_m      = sg >> 1;
    const uint sr        = sg_m * 32u;
    const uint m_rows_sg = (rows > sr) ? min(32u, rows - sr) : 0u;
    const uint m_frags   = (m_rows_sg + 15u) >> 4;
    uint a_off[2][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 2u; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) a_off[i][h] = (s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
    }
    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    store_b(pd[lm.idx0], pd[lm.idx1], pd[tile_stride + lm.idx0], pd[tile_stride + lm.idx1], s_B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
        const bool more = (k2 + 2u < kt_dn);
        uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
        if (more) {
            device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
            device const uint* pd1 = pd0 + tile_stride;
            wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
            wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
        }
        if (m_frags > 0u) {
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0[2], B1[2];
            nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
            const uint k_base = k2 << 4;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                    device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                    const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                    const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                    const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                    const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                    vec<half, 8> A0, A1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                    nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                    nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                }
            }
        }
        if (more) {
            const uint nxt = ((k2 >> 1) + 1u) & 1u;
            store_b(wa0_n, wb0_n, wa1_n, wb1_n, s_B + nxt * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        half4 o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[i][j]); o1[c] = exl3f_f32_to_half_safe(D1[i][j]); }
                        device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                        *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_EXL3_V013_BN64X2(GU_NAME, DN_NAME, K_BITS, REG_CUT)                               \
kernel void GU_NAME(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],\
                    device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],  \
                    device const uint* w13 [[buffer(4)]], device half* mid_g [[buffer(5)]],      \
                    device half* mid_u [[buffer(6)]], device const uint2* tile_map [[buffer(7)]],\
                    constant Exl3FastNaxParams& p [[buffer(8)]],                                 \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup uchar s_work[8192];                                                  \
    exl3_moe_nax_gu_v013_bn64p_impl<K_BITS, REG_CUT>(                                            \
        x_rot, pairs, off, tiles, w13, mid_g, mid_u, tile_map, p, s_work, tg, sg, lane);         \
}                                                                                                \
kernel void DN_NAME(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],\
                    device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],  \
                    device half* y_raw [[buffer(4)]], device const uint2* tile_map [[buffer(5)]],\
                    constant Exl3FastNaxParams& p [[buffer(6)]],                                 \
                    uint2 tg [[threadgroup_position_in_grid]],                                   \
                    uint sg [[simdgroup_index_in_threadgroup]],                                  \
                    uint lane [[thread_index_in_simdgroup]]) {                                   \
    alignas(16) threadgroup uchar s_work[8192];                                                  \
    exl3_moe_nax_dn_v013_bn64m64_impl<K_BITS, REG_CUT>(                                          \
        mid_rot, off, tiles, w2, y_raw, tile_map, p, s_work, tg, sg, lane);                      \
}

DEFINE_EXL3_V013_BN64X2(exl3_moe_nax_gu_k2_v013_bn64p_r3, exl3_moe_nax_dn_k2_v013_bn64m64_r3, 2u, 3u)
DEFINE_EXL3_V013_BN64X2(exl3_moe_nax_gu_k3_v013_bn64p_r3, exl3_moe_nax_dn_k3_v013_bn64m64_r3, 3u, 3u)

// ============================================================================
// 11h. v0.14.0 EXL3 Prefill (`240d -> 192d`) & Lean-VGPR `BM=32` Batch (`R=10..34`)
//      - Prefill `V014M128N64Fc` (`18 TGs/tile`, `gx=8`, `OVERLAP`, `16 KiB` DB swz64):
//        2-TG self-resetting `gu_ctr[tile_idx * nb_gu + nb]` fuses `Had128 + SiTU + Had128`
//        directly in L2-coherent `mid_g`/`mid_u` -> eliminates `exl3_gu_had128_situ` (-48d, 0-bit-diff!).
//      - Batch `V014Bn64M32`: 16-acc lean-VGPR `BM=32, BN=64, BK=32` DB `8 KiB` `SWZ32` (`4 TGs/core`)!
// ============================================================================
template <uint K_BITS>
inline void exl3_moe_nax_gu_v014_m128_n64_fc_impl(device const half*            x_rot,
                                                  device const int*             pairs,
                                                  device const int*             off,
                                                  device const int*             tiles,
                                                  device const uint*            w13,
                                                  device const half*            svh_13,
                                                  device const half*            suh_dn,
                                                  device const float*           expert_wts,
                                                  coherent(device) device half* mid_g,
                                                  coherent(device) device half* mid_u,
                                                  device const uint2*           tile_map,
                                                  device atomic_uint*           gu_ctr,
                                                  constant Exl3FastNaxParams&   p,
                                                  threadgroup half*             s_B,
                                                  uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint BM       = 128u;
    constexpr uint BN       = 64u;
    constexpr uint LD_B     = 64u;
    constexpr uint B_STRIDE = BN * LD_B;
    constexpr uint WPT      = 8u * K_BITS;

    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    const uint T      = p.num_rows;
    const uint n_cols = I >> 6;
    const uint gx     = p.gx_swz;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    if (col_idx >= n_cols) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint nb      = col_idx >> 1;
    const uint half_nb = col_idx & 1u;
    const uint nb_gu   = I >> 7;
    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const uint sc_n    = sg_n * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                const uint pid   = uint(pairs[s0 + r_loc]);
                const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
                x_off[i][h] = tok * H + uint(sc.x);
            }
        }
    }

    const uint kt_gu        = H >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_k  = sg >> 2;
    const uint sg_b  = sg & 3u;
    const uint r0    = (lane & 3u) * 2u;
    const uint n0_b  = sg_b * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz   = (n0_b & 7u) << 3;
    const uint kb0   = sg_k * 32u;
    const uint kb1   = kb0 + 16u;
    const uint o00   = ((kb0 +  0u) ^ swz) + r0;
    const uint o01   = ((kb0 +  8u) ^ swz) + r0;
    const uint o10   = ((kb1 +  0u) ^ swz) + r0;
    const uint o11   = ((kb1 +  8u) ^ swz) + r0;
    const threadgroup half* sb_sg_base = s_B + sc_n * LD_B;

    vec<float, 8> D0[2], D1[2];

    _Pragma("clang loop unroll(full)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        D0[0] = vec<float, 8>(0.0f); D0[1] = vec<float, 8>(0.0f);
        D1[0] = vec<float, 8>(0.0f); D1[1] = vec<float, 8>(0.0f);

        device const half* x_stream = x_rot + ulong(pass) * T * H;
        device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu + sg_k * 2u) * 8ul + (half_nb * 4u + sg_b)) * WPT;

        {
            device const uint* pw1 = pw + tile_stride;
            half4 w0a, w1a, w0b, w1b;
            exl3f_decode_words<K_BITS>(pw[lm.idx0],  pw[lm.idx1],  lm, w0a, w1a);
            exl3f_decode_words<K_BITS>(pw1[lm.idx0], pw1[lm.idx1], lm, w0b, w1b);
            *(threadgroup half2*)(s_B + n0_b * LD_B + o00) = w0a.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o01) = w0a.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o00) = w1a.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o01) = w1a.zw;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o10) = w0b.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + o11) = w0b.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o10) = w1b.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + o11) = w1b.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k4 = 0u; k4 < kt_gu; k4 += 4u) {
            const bool more = (k4 + 4u < kt_gu);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pw0 = pw + ulong(k4 + 4u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }
            const uint cur = (k4 >> 2) & 1u;
            const uint nxt = cur ^ 1u;
            const threadgroup half* wb = sb_sg_base + cur * B_STRIDE;
            threadgroup half* sb_n = s_B + nxt * B_STRIDE;

            if (m_frags > 0u) {
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<half>(wb, 0u, sc, B0, B1);
                const uint k_base = k4 << 4;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        vec<half, 8> A0, A1;
                        device const half* xp0 = x_stream + x_off[i][0] + k_base;
                        device const half* xp1 = x_stream + x_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            A0[c] = a00[c]; A0[4 + c] = a10[c];
                            A1[c] = a01[c]; A1[4 + c] = a11[c];
                        }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) {
                half4 w0a, w1a;
                exl3f_decode_words<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o00) = w0a.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o01) = w0a.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o00) = w1a.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o01) = w1a.zw;
            }
            if (m_frags > 0u) {
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<half>(wb, 32u, sc, B0, B1);
                const uint k_base = (k4 << 4) + 32u;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        vec<half, 8> A0, A1;
                        device const half* xp0 = x_stream + x_off[i][0] + k_base;
                        device const half* xp1 = x_stream + x_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            A0[c] = a00[c]; A0[4 + c] = a10[c];
                            A1[c] = a01[c]; A1[4 + c] = a11[c];
                        }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) {
                half4 w0b, w1b;
                exl3f_decode_words<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o10) = w0b.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + o11) = w0b.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o10) = w1b.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + o11) = w1b.zw;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (m_frags > 0u) {
            coherent(device) device half* dst_buf = (pass == 0u) ? mid_g : mid_u;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    _Pragma("clang loop unroll(full)")
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                        if (r_loc < rows) {
                            half4 o0, o1;
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                const short j = short(h * 4u) + c;
                                o0[c] = exl3f_f32_to_half_safe(D0[i][j]);
                                o1[c] = exl3f_f32_to_half_safe(D1[i][j]);
                            }
                            coherent(device) device half* mp = dst_buf + ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                            *(coherent(device) device half4*)(mp)       = o0;
                            *(coherent(device) device half4*)(mp + 16u) = o1;
                        }
                    }
                }
            }
        }
        if (pass == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2-TG self-resetting last-TG handoff -> L2-hot Had128 + SiTU + Had128 (0 extra dispatch/barrier!)
    threadgroup uint* s_last = (threadgroup uint*)s_B;
    if (!ink_moe_rt_last(gu_ctr + tile_idx * nb_gu + nb, 2u, tid, s_last)) return;

    const uint col = lane * 4u;
    const float4 vg_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * 128u + col));
    const float4 vu_sc = float4(*(device const half4*)(svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * 128u + col));
    const float4 sd_sc = float4(*(device const half4*)(suh_dn + ulong(e) * I + nb * 128u + col));
    for (uint r = sg; r < rows; r += 8u) {
        const ulong off_r = ulong(s0 + r) * I + nb * 128u + col;
        const half4 gp4 = *(coherent(device) device const half4*)(mid_g + off_r);
        const half4 up4 = *(coherent(device) device const half4*)(mid_u + off_r);
        const float4 hg = exl3f_had128_sg(float4(gp4), lane) * vg_sc;
        const float4 hu = exl3f_had128_sg(float4(up4), lane) * vu_sc;
        const float  wt = expert_wts[uint(pairs[s0 + r])];
        const float4 act = float4(
            ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
        ) * sd_sc;
        const float4 rot = exl3f_had128_sg(act, lane);
        *(coherent(device) device half4*)(mid_u + off_r) = half4(
            exl3f_f32_to_half_safe(rot.x), exl3f_f32_to_half_safe(rot.y),
            exl3f_f32_to_half_safe(rot.z), exl3f_f32_to_half_safe(rot.w));
    }
}

#define DEFINE_EXL3_V014_M128_FC(GU_NAME, K_BITS)                                                \
kernel void GU_NAME(device const half*            x_rot      [[buffer(0)]],                      \
                    device const int*             pairs      [[buffer(1)]],                      \
                    device const int*             off        [[buffer(2)]],                      \
                    device const int*             tiles      [[buffer(3)]],                      \
                    device const uint*            w13        [[buffer(4)]],                      \
                    device const half*            svh_13     [[buffer(5)]],                      \
                    device const half*            suh_dn     [[buffer(6)]],                      \
                    device const float*           expert_wts [[buffer(7)]],                      \
                    coherent(device) device half* mid_g      [[buffer(8)]],                      \
                    coherent(device) device half* mid_u      [[buffer(9)]],                      \
                    device const uint2*           tile_map   [[buffer(10)]],                     \
                    device atomic_uint*           gu_ctr     [[buffer(11)]],                     \
                    constant Exl3FastNaxParams&   p          [[buffer(12)]],                     \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup half s_B[2u * 64u * 64u];                                            \
    exl3_moe_nax_gu_v014_m128_n64_fc_impl<K_BITS>(                                               \
        x_rot, pairs, off, tiles, w13, svh_13, suh_dn, expert_wts, mid_g, mid_u,                 \
        tile_map, gu_ctr, p, s_B, tg, tid, sg, lane);                                            \
}

DEFINE_EXL3_V014_M128_FC(exl3_moe_nax_gu_k2_v014_m128_fc, 2u)
DEFINE_EXL3_V014_M128_FC(exl3_moe_nax_gu_k3_v014_m128_fc, 3u)

// v0.14.0 16-Acc Lean-VGPR `BM=32, BN=64, BK=32` DB `8 KiB` `SWZ32` EXL3 Batch (`4 TGs/core = 16 SGs/core`!)
// Non-coherent `mid_g`/`mid_u` (`9/9` ABBA wins across `R=10..34`, 0-bit-diff `R<=32`!).
template <uint K_BITS, uint REG_CUT>
inline void exl3_moe_nax_gu_v014_bn64_m32_impl(device const half*          x_rot,
                                               device const int*           pairs,
                                               device const int*           off,
                                               device const int*           tiles,
                                               device const uint*          w13,
                                               device half*                mid_g,
                                               device half*                mid_u,
                                               device const uint2*         tile_map,
                                               constant Exl3FastNaxParams& p,
                                               threadgroup uchar*          s_work,
                                               uint2 tg, uint sg, uint lane) {
    constexpr uint BM = 32u, BN = 64u, SN = 32u, LD_B = 32u, B_STRIDE = BN * LD_B, WPT = 8u * K_BITS;
    const uint H       = p.hidden_size;
    const uint I       = p.inter_size;
    const uint T       = p.num_rows;
    const uint nb_gu   = I >> 7;
    const uint n_cols2 = (I >> 6) * 2u;
    const uint gx      = p.gx_swz;
    const uint idx2     = (gx > 0u) ? (tg.y % n_cols2) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols2) * gx + tg.x) : tg.y;
    if (idx2 >= n_cols2) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint pass     = idx2 & 1u;
    const uint col_idx  = idx2 >> 1;
    const uint nb       = col_idx >> 1;
    const uint half_nb  = col_idx & 1u;
    const uint kt_gu    = H >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_w     = half_nb * 4u + sg;
    const uint r0       = (lane & 3u) * 2u;
    const uint r2       = r0 + 8u;
    device const half* x_stream = x_rot + ulong(pass) * T * H;
    device half* dst_nc = (pass == 0u) ? mid_g : mid_u;
    device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg_w) * WPT;

    if (REG_CUT > 0u && rows <= REG_CUT) {
        const uint c0 = lane >> 2, c1 = c0 + 8u;
        uint tok_off[REG_CUT > 0u ? REG_CUT : 1u];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < (REG_CUT > 0u ? REG_CUT : 1u); ++q) {
            const uint pr = uint(pairs[s0 + min(q, rows - 1u)]);
            tok_off[q] = ((p.topk == 8u) ? (pr >> 3) : (pr / p.topk)) * H;
        }
        auto run_q = [&](auto q_tag) {
            constexpr uint Q = decltype(q_tag)::value;
            float a0[Q], a1[Q];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
            device const uint* pcur = pw;
            uint wa = pcur[lm.idx0], wb = pcur[lm.idx1];
            pcur += tile_stride;
            for (uint kt = 0u; kt < kt_gu; kt += 4u) {
                half2 h0[Q], h1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    uint wa_n = 0u, wb_n = 0u;
                    if (u < 3u || (kt + 4u < kt_gu)) { wa_n = pcur[lm.idx0]; wb_n = pcur[lm.idx1]; pcur += tile_stride; }
                    half4 w0, w1;
                    exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                    const uint k0 = (kt + u) << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        device const half* xr = x_stream + tok_off[q] + k0;
                        const half2 xlo = *(device const half2*)(xr + r0);
                        const half2 xhi = *(device const half2*)(xr + r2);
                        h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                        h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                    }
                    wa = wa_n; wb = wb_n;
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += float(h0[q].x) + float(h0[q].y);
                    a1[q] += float(h1[q].x) + float(h1[q].y);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) {
                a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                const half v0 = exl3f_f32_to_half_safe(a0[q] * 256.0f);
                const half v1 = exl3f_f32_to_half_safe(a1[q] * 256.0f);
                const half n0 = simd_shuffle_down(v0, ushort(4));
                const half n1 = simd_shuffle_down(v1, ushort(4));
                if ((lane & 7u) == 0u) {
                    const ulong off_d = ulong(s0 + q) * I + col_idx * BN + sg * 16u;
                    *(device half2*)(dst_nc + off_d + c0) = half2(v0, n0);
                    *(device half2*)(dst_nc + off_d + c1) = half2(v1, n1);
                }
            }
        };
        if (rows == 1u)                   run_q(integral_constant<uint, 1u>{});
        else if constexpr (REG_CUT <= 2u) run_q(integral_constant<uint, 2u>{});
        else if (rows == 2u)              run_q(integral_constant<uint, 2u>{});
        else if constexpr (REG_CUT == 3u) run_q(integral_constant<uint, 3u>{});
        else if (rows == 3u)              run_q(integral_constant<uint, 3u>{});
        else                              run_q(integral_constant<uint, 4u>{});
    } else {
        threadgroup half* s_B = (threadgroup half*)s_work;
        const uint n0_b  = sg * 16u + (lane >> 2);
        const uint n1_b  = n0_b + 8u;
        const uint swz_b = ((n0_b >> 1) & 1u) << 4;
        const uint kb0_b = swz_b;
        const uint kb1_b = 16u ^ swz_b;
        const uint sc_n  = (sg & 1u) * SN;
        const short2 sc  = nax_frag16_coord(lane);

        auto store_b0 = [&](uint wa0, uint wb0, threadgroup half* sb_dst) {
            half4 w0a, w1a;
            exl3f_decode_words<K_BITS>(wa0, wb0, lm, w0a, w1a);
            *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r0) = w0a.xy;
            *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r2) = w0a.zw;
            *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r0) = w1a.xy;
            *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r2) = w1a.zw;
        };
        auto store_b1 = [&](uint wa1, uint wb1, threadgroup half* sb_dst) {
            half4 w0b, w1b;
            exl3f_decode_words<K_BITS>(wa1, wb1, lm, w0b, w1b);
            *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r0) = w0b.xy;
            *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r2) = w0b.zw;
            *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r0) = w1b.xy;
            *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r2) = w1b.zw;
        };
        auto store_b = [&](uint wa0, uint wb0, uint wa1, uint wb1, threadgroup half* sb_dst) {
            store_b0(wa0, wb0, sb_dst);
            store_b1(wa1, wb1, sb_dst);
        };

        if (rows <= 16u) {
            const uint sg_k  = sg >> 1;
            const uint k_off = sg_k * 16u;
            const uint p0    = uint(pairs[s0 + min(uint(sc.y), rows - 1u)]);
            const uint p1    = uint(pairs[s0 + min(8u + uint(sc.y), rows - 1u)]);
            const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x) + k_off;
            const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x) + k_off;
            vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
            store_b(pw[lm.idx0], pw[lm.idx1], pw[tile_stride + lm.idx0], pw[tile_stride + lm.idx1], s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
                const bool more = (k2 + 2u < kt_gu);
                uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
                if (more) {
                    device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                    device const uint* pw1 = pw0 + tile_stride;
                    wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                    wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
                }
                const uint cur = (k2 >> 1) & 1u;
                vec<half, 8> B0, B1;
                exl3_load_b16x16_swz32_half(s_B + cur * B_STRIDE + sc_n * LD_B, k_off, sc, B0, B1);
                const uint k_base = k2 << 4;
                const vec<half, 4> a0 = *(device const vec<half, 4>*)(x_stream + x_off0 + k_base);
                const vec<half, 4> a1 = *(device const vec<half, 4>*)(x_stream + x_off1 + k_base);
                vec<half, 8> A;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
                nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
                if (more) {
                    const uint nxt = ((k2 >> 1) + 1u) & 1u;
                    store_b(wa0_n, wb0_n, wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float* s_red = (threadgroup float*)s_work;
            const uint ro = ((sg & 1u) * 32u + lane) * 16u;
            if (sg_k == 1u) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = D0[j]; s_red[ro + 8u + uint(j)] = D1[j]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_k == 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        half4 o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = exl3f_f32_to_half_safe(D0[j] + s_red[ro + uint(j)]);
                            o1[c] = exl3f_f32_to_half_safe(D1[j] + s_red[ro + 8u + uint(j)]);
                        }
                        const ulong off_d = ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                        *(device half4*)(dst_nc + off_d) = o0;
                        *(device half4*)(dst_nc + off_d + 16u) = o1;
                    }
                }
            }
        } else {
            const uint sg_m  = sg >> 1;
            const uint sr    = sg_m * 16u;
            const uint p0    = uint(pairs[s0 + min(sr + uint(sc.y), rows - 1u)]);
            const uint p1    = uint(pairs[s0 + min(sr + 8u + uint(sc.y), rows - 1u)]);
            const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x);
            const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x);
            vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
            store_b(pw[lm.idx0], pw[lm.idx1], pw[tile_stride + lm.idx0], pw[tile_stride + lm.idx1], s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
                const bool more = (k2 + 2u < kt_gu);
                uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
                if (more) {
                    device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                    device const uint* pw1 = pw0 + tile_stride;
                    wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                    wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
                }
                const uint cur = (k2 >> 1) & 1u;
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                device const half* xp0 = x_stream + x_off0 + k_base;
                device const half* xp1 = x_stream + x_off1 + k_base;
                const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                vec<half, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
                if (more) store_b0(wa0_n, wb0_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
                nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
                if (more) {
                    store_b1(wa1_n, wb1_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = sr + h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    half4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[j]); o1[c] = exl3f_f32_to_half_safe(D1[j]); }
                    const ulong off_d = ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                    *(device half4*)(dst_nc + off_d) = o0;
                    *(device half4*)(dst_nc + off_d + 16u) = o1;
                }
            }
        }
    }
}

template <uint K_BITS, uint REG_CUT>
inline void exl3_moe_nax_dn_v014_bn64_m32_impl(device const half*          mid_rot,
                                               device const int*           off,
                                               device const int*           tiles,
                                               device const uint*          w2,
                                               device half*                y_raw,
                                               device const uint2*         tile_map,
                                               constant Exl3FastNaxParams& p,
                                               threadgroup uchar*          s_work,
                                               uint2 tg, uint sg, uint lane) {
    constexpr uint BM = 32u, BN = 64u, SN = 32u, LD_B = 32u, B_STRIDE = BN * LD_B, WPT = 8u * K_BITS;
    const uint H       = p.hidden_size;
    const uint I       = p.inter_size;
    const uint n_cols  = H >> 6;
    const uint nb_dn   = H >> 7;
    const uint gx      = p.gx_swz;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    if (col_idx >= n_cols) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint nb      = col_idx >> 1;
    const uint half_nb = col_idx & 1u;
    const uint kt_dn   = I >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_w    = half_nb * 4u + sg;
    const uint r0      = (lane & 3u) * 2u;
    const uint r2      = r0 + 8u;
    device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg_w) * WPT;

    if (REG_CUT > 0u && rows <= REG_CUT) {
        const uint c0 = lane >> 2, c1 = c0 + 8u;
        device const half* m_base = mid_rot + ulong(s0) * I;
        uint m_off[REG_CUT > 0u ? REG_CUT : 1u];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < (REG_CUT > 0u ? REG_CUT : 1u); ++q) m_off[q] = min(q, rows - 1u) * I;
        auto run_q = [&](auto q_tag) {
            constexpr uint Q = decltype(q_tag)::value;
            float a0[Q], a1[Q];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
            device const uint* pcur = pd;
            uint wa = pcur[lm.idx0], wb = pcur[lm.idx1];
            pcur += tile_stride;
            for (uint kt = 0u; kt < kt_dn; kt += 4u) {
                half2 h0[Q], h1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    uint wa_n = 0u, wb_n = 0u;
                    if (u < 3u || (kt + 4u < kt_dn)) { wa_n = pcur[lm.idx0]; wb_n = pcur[lm.idx1]; pcur += tile_stride; }
                    half4 w0, w1;
                    exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                    const uint k0 = (kt + u) << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        device const half* mr = m_base + m_off[q] + k0;
                        const half2 xlo = *(device const half2*)(mr + r0);
                        const half2 xhi = *(device const half2*)(mr + r2);
                        h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                        h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                    }
                    wa = wa_n; wb = wb_n;
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += float(h0[q].x) + float(h0[q].y);
                    a1[q] += float(h1[q].x) + float(h1[q].y);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) {
                a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                const half v0 = exl3f_f32_to_half_safe(a0[q] * 256.0f);
                const half v1 = exl3f_f32_to_half_safe(a1[q] * 256.0f);
                const half n0 = simd_shuffle_down(v0, ushort(4));
                const half n1 = simd_shuffle_down(v1, ushort(4));
                if ((lane & 7u) == 0u) {
                    device half* yp = y_raw + ulong(s0 + q) * H + col_idx * BN + sg * 16u;
                    *(device half2*)(yp + c0) = half2(v0, n0);
                    *(device half2*)(yp + c1) = half2(v1, n1);
                }
            }
        };
        if (rows == 1u)                   run_q(integral_constant<uint, 1u>{});
        else if constexpr (REG_CUT <= 2u) run_q(integral_constant<uint, 2u>{});
        else if (rows == 2u)              run_q(integral_constant<uint, 2u>{});
        else if constexpr (REG_CUT == 3u) run_q(integral_constant<uint, 3u>{});
        else if (rows == 3u)              run_q(integral_constant<uint, 3u>{});
        else                              run_q(integral_constant<uint, 4u>{});
        return;
    }

    threadgroup half* s_B = (threadgroup half*)s_work;
    const uint n0_b  = sg * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz_b = ((n0_b >> 1) & 1u) << 4;
    const uint kb0_b = swz_b;
    const uint kb1_b = 16u ^ swz_b;
    const uint sc_n  = (sg & 1u) * SN;
    const short2 sc  = nax_frag16_coord(lane);

    auto store_b0 = [&](uint wa0, uint wb0, threadgroup half* sb_dst) {
        half4 w0a, w1a;
        exl3f_decode_words<K_BITS>(wa0, wb0, lm, w0a, w1a);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r0) = w0a.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r2) = w0a.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r0) = w1a.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r2) = w1a.zw;
    };
    auto store_b1 = [&](uint wa1, uint wb1, threadgroup half* sb_dst) {
        half4 w0b, w1b;
        exl3f_decode_words<K_BITS>(wa1, wb1, lm, w0b, w1b);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r0) = w0b.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r2) = w0b.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r0) = w1b.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r2) = w1b.zw;
    };
    auto store_b = [&](uint wa0, uint wb0, uint wa1, uint wb1, threadgroup half* sb_dst) {
        store_b0(wa0, wb0, sb_dst);
        store_b1(wa1, wb1, sb_dst);
    };

    if (rows <= 16u) {
        const uint sg_k   = sg >> 1;
        const uint k_off  = sg_k * 16u;
        const uint a_off0 = (s0 + min(uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        const uint a_off1 = (s0 + min(8u + uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        store_b(pd[lm.idx0], pd[lm.idx1], pd[tile_stride + lm.idx0], pd[tile_stride + lm.idx1], s_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
            const bool more = (k2 + 2u < kt_dn);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                device const uint* pd1 = pd0 + tile_stride;
                wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            vec<half, 8> B0, B1;
            exl3_load_b16x16_swz32_half(s_B + cur * B_STRIDE + sc_n * LD_B, k_off, sc, B0, B1);
            const uint k_base = k2 << 4;
            const vec<half, 4> a0 = *(device const vec<half, 4>*)(mid_rot + a_off0 + k_base);
            const vec<half, 4> a1 = *(device const vec<half, 4>*)(mid_rot + a_off1 + k_base);
            vec<half, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
            nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
            if (more) {
                const uint nxt = ((k2 >> 1) + 1u) & 1u;
                store_b(wa0_n, wb0_n, wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_red = (threadgroup float*)s_work;
        const uint ro = ((sg & 1u) * 32u + lane) * 16u;
        if (sg_k == 1u) {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = D0[j]; s_red[ro + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    half4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = exl3f_f32_to_half_safe(D0[j] + s_red[ro + uint(j)]);
                        o1[c] = exl3f_f32_to_half_safe(D1[j] + s_red[ro + 8u + uint(j)]);
                    }
                    device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                    *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
                }
            }
        }
        return;
    }

    const uint sg_m   = sg >> 1;
    const uint sr     = sg_m * 16u;
    const uint a_off0 = (s0 + min(sr + uint(sc.y), rows - 1u)) * I + uint(sc.x);
    const uint a_off1 = (s0 + min(sr + 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
    vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
    store_b(pd[lm.idx0], pd[lm.idx1], pd[tile_stride + lm.idx0], pd[tile_stride + lm.idx1], s_B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
        const bool more = (k2 + 2u < kt_dn);
        uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
        if (more) {
            device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
            device const uint* pd1 = pd0 + tile_stride;
            wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
            wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
        }
        const uint cur = (k2 >> 1) & 1u;
        vec<half, 8> B0[2], B1[2];
        nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
        const uint k_base = k2 << 4;
        device const half* ap0 = mid_rot + a_off0 + k_base;
        device const half* ap1 = mid_rot + a_off1 + k_base;
        const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
        const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
        const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
        const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
        vec<half, 8> A0, A1;
        _Pragma("clang loop unroll(full)")
        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
        nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
        if (more) store_b0(wa0_n, wb0_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
        nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
        if (more) {
            store_b1(wa1_n, wb1_n, s_B + (((k2 >> 1) + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint h = 0u; h < 2u; ++h) {
        const uint r_loc = sr + h * 8u + uint(sc.y);
        if (r_loc < rows) {
            half4 o0, o1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[j]); o1[c] = exl3f_f32_to_half_safe(D1[j]); }
            device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
            *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
        }
    }
}

#define DEFINE_EXL3_V014_M32(GU_NF, DN_NF, K_BITS, REG_CUT)                                      \
kernel void GU_NF(device const half*          x_rot    [[buffer(0)]],                            \
                  device const int*           pairs    [[buffer(1)]],                            \
                  device const int*           off      [[buffer(2)]],                            \
                  device const int*           tiles    [[buffer(3)]],                            \
                  device const uint*          w13      [[buffer(4)]],                            \
                  device half*                mid_g    [[buffer(5)]],                            \
                  device half*                mid_u    [[buffer(6)]],                            \
                  device const uint2*         tile_map [[buffer(7)]],                            \
                  constant Exl3FastNaxParams& p        [[buffer(8)]],                            \
                  uint2 tg   [[threadgroup_position_in_grid]],                                   \
                  uint  sg   [[simdgroup_index_in_threadgroup]],                                 \
                  uint  lane [[thread_index_in_simdgroup]]) {                                    \
    alignas(16) threadgroup uchar s_work[8192];                                                  \
    exl3_moe_nax_gu_v014_bn64_m32_impl<K_BITS, REG_CUT>(                                         \
        x_rot, pairs, off, tiles, w13, mid_g, mid_u, tile_map, p, s_work, tg, sg, lane);         \
}                                                                                                \
kernel void DN_NF(device const half*          mid_rot  [[buffer(0)]],                            \
                  device const int*           off      [[buffer(1)]],                            \
                  device const int*           tiles    [[buffer(2)]],                            \
                  device const uint*          w2       [[buffer(3)]],                            \
                  device half*                y_raw    [[buffer(4)]],                            \
                  device const uint2*         tile_map [[buffer(5)]],                            \
                  constant Exl3FastNaxParams& p        [[buffer(6)]],                            \
                  uint2 tg   [[threadgroup_position_in_grid]],                                   \
                  uint  sg   [[simdgroup_index_in_threadgroup]],                                 \
                  uint  lane [[thread_index_in_simdgroup]]) {                                    \
    alignas(16) threadgroup uchar s_work[8192];                                                  \
    exl3_moe_nax_dn_v014_bn64_m32_impl<K_BITS, REG_CUT>(                                         \
        mid_rot, off, tiles, w2, y_raw, tile_map, p, s_work, tg, sg, lane);                      \
}

DEFINE_EXL3_V014_M32(exl3_moe_nax_gu_k2_v014_m32_r3, exl3_moe_nax_dn_k2_v014_m32_r3, 2u, 3u)
DEFINE_EXL3_V014_M32(exl3_moe_nax_gu_k3_v014_m32_r3, exl3_moe_nax_dn_k3_v014_m32_r3, 3u, 3u)

// ============================================================================
// 12. v0.14.0 Direct On-The-Fly Dequant NVFP4 `BM=128, BN=64, BK=64` 8-SG DB `swz64` NAX
//     - Eliminates intermediate `W_dq` BF16 DRAM write+read (`40 MB` on in_proj, `14 MB` on wo_proj!)
//     - Eliminates `apply_gate` dispatch + `x_tmp` DRAM write+read on `fuse_gate=true` `wo_proj` (`96d -> 48d`!)
//     - `nax_inproj_split_nv_direct_bf_128x64k64`: 1-dispatch (`1d/visit`!) NVFP4 `w_main` + FP8 `w_r/w_sink/w_kvt`!
//     - Exact `16 KiB` DB XOR-swz64 `Ws` (`2 TGs/core = 16 SGs/core`), `32` FP32 accs/thread, `OVERLAP=true`!
// ============================================================================
inline void fp8_decode_block16_to_bf16_swz64(uint4 raw4,
                                             threadgroup bfloat* dp0,
                                             threadgroup bfloat* dp1) {
    const uint nm = fp8_word_nan_mask(raw4.x) | fp8_word_nan_mask(raw4.y)
                  | fp8_word_nan_mask(raw4.z) | fp8_word_nan_mask(raw4.w);
    if (__builtin_expect((nm & 0x80808080u) != 0u, 0)) {
        *(threadgroup uint4*)dp0 = uint4(0x7FC07FC0u);
        *(threadgroup uint4*)dp1 = uint4(0x7FC07FC0u);
        return;
    }
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const float2 c0 = mx_e4m3_x2(raw4[i] & 0x00FF00FFu);
        const float2 c1 = mx_e4m3_x2((raw4[i] >> 8) & 0x00FF00FFu);
        o[2 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
        o[2 * i + 1] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
    }
    *(threadgroup uint4*)dp0 = uint4(o[0], o[1], o[2], o[3]);
    *(threadgroup uint4*)dp1 = uint4(o[4], o[5], o[6], o[7]);
}

inline vec<bfloat, 4> nax_apply_gate_bf4(vec<bfloat, 4> a, vec<bfloat, 4> g) {
    vec<bfloat, 4> out;
    _Pragma("clang loop unroll(full)")
    for (short c = 0; c < 4; ++c) {
        const float gf = float(g[c]);
        const float s  = ink_isnan(gf) ? gf : precise::divide(1.0f, 1.0f + exp2(-1.44269504f * clamp(gf, -88.0f, 88.0f)));
        out[c] = bfloat(float(a[c]) * s);
    }
    return out;
}

template <bool FUSE_GATE, bool IS_FP8>
inline void nax_direct_bf_128x64k64_tile(device const uchar*  W_data,
                                         device const uchar*  W_scales,
                                         device const float*  amax_s,
                                         device const bfloat* X,
                                         device const bfloat* G,
                                         device bfloat*       Y,
                                         threadgroup bfloat*  Ws, // exact 2 * 64 * 64 bfloats = 16,384 B!
                                         uint M, uint seg_N, uint K,
                                         uint wrow_off, uint m0, uint n0,
                                         uint smode, uint sub_idx, float outer_denom,
                                         uint tid, uint sg, uint lane) {
    constexpr uint BM = 128u, BN = 64u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint rows    = min(BM, M - m0);
    const uint cols    = min(BN, seg_N - n0);
    if (rows == 0u || cols == 0u) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const uint sc_n    = sg_n * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                x_off[i][h] = (m0 + r_loc) * K + uint(sc.x);
            }
        }
    }

    const uint br    = tid >> 2; // 0..63
    const uint qk    = tid & 3u; // 0..3 -> 4 blocks of 16 along K = 64!
    const bool w_ok  = (br < cols);
    const ulong wrow = ulong(wrow_off) + ulong(n0 + min(br, cols - 1u));
    const uint swz   = (br & 7u) << 3;
    const uint bo0   = br * LD + ((qk * 16u + 0u) ^ swz);
    const uint bo1   = br * LD + ((qk * 16u + 8u) ^ swz);

    const threadgroup bfloat* ws_sg = Ws + sc_n * LD;
    const uint n_steps              = K / BK;

    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    auto run_mma_half = [&](const threadgroup bfloat* wb, uint k_step_base, uint kk1) {
        vec<bfloat, 8> B0[2], B1[2];
        nax_load_b16x32_swz64_t<bfloat>(wb, kk1, sc, B0, B1);
        const uint k_base = k_step_base + kk1;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                device const bfloat* xp0 = X + x_off[i][0] + k_base;
                device const bfloat* xp1 = X + x_off[i][1] + k_base;
                vec<bfloat, 4> a00 = *(device const vec<bfloat, 4>*)(xp0);
                vec<bfloat, 4> a01 = *(device const vec<bfloat, 4>*)(xp0 + 16u);
                vec<bfloat, 4> a10 = *(device const vec<bfloat, 4>*)(xp1);
                vec<bfloat, 4> a11 = *(device const vec<bfloat, 4>*)(xp1 + 16u);
                if constexpr (FUSE_GATE) {
                    device const bfloat* gp0 = G + x_off[i][0] + k_base;
                    device const bfloat* gp1 = G + x_off[i][1] + k_base;
                    a00 = nax_apply_gate_bf4(a00, *(device const vec<bfloat, 4>*)(gp0));
                    a01 = nax_apply_gate_bf4(a01, *(device const vec<bfloat, 4>*)(gp0 + 16u));
                    a10 = nax_apply_gate_bf4(a10, *(device const vec<bfloat, 4>*)(gp1));
                    a11 = nax_apply_gate_bf4(a11, *(device const vec<bfloat, 4>*)(gp1 + 16u));
                }
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_16x32x16<bfloat>(D0[i], D1[i], A0, B0[0], B1[0]);
                nax_mma_16x32x16<bfloat>(D0[i], D1[i], A1, B0[1], B1[1]);
            }
        }
    };

    if constexpr (IS_FP8) {
        device const uchar* wp_row = W_data + wrow * K + qk * 16u;
        const bool w_a16           = ((ulong(wp_row) & 15ul) == 0ul);
        auto fetch_fp8 = [&](uint kb, thread uint4& raw4) {
            if (w_ok) raw4 = mx_nax_load_u4(wp_row + kb * 64u, w_a16);
        };
        auto decode_fp8 = [&](uint4 raw4, threadgroup bfloat* Ws_buf) {
            if (w_ok) fp8_decode_block16_to_bf16_swz64(raw4, Ws_buf + bo0, Ws_buf + bo1);
            else {
                *(threadgroup uint4*)(Ws_buf + bo0) = uint4(0u);
                *(threadgroup uint4*)(Ws_buf + bo1) = uint4(0u);
            }
        };
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
        fetch_fp8(0u, raw_cur);
        decode_fp8(raw_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_fp8(kb + 1u, raw_nxt);
            if (m_frags > 0u) run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 0u);
            if (more) decode_fp8(raw_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if (m_frags > 0u) run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 32u);
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const uchar* wp_row = W_data + wrow * (K >> 1) + qk * 8u;
        device const uchar* sp_row = W_scales + wrow * (K >> 4) + qk;
        const bool w_a8            = ((ulong(wp_row) & 7ul) == 0ul);
        auto fetch_nv = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                sc1  = uint(sp_row[kb * 4u]);
            }
        };
        auto decode_nv = [&](uint2 raw2, uint sc1, threadgroup bfloat* Ws_buf) {
            if (w_ok) nv_decode_block16_to_bf16_lut_swz64(raw2, sc1, Ws_buf + bo0, Ws_buf + bo1);
            else {
                *(threadgroup uint4*)(Ws_buf + bo0) = uint4(0u);
                *(threadgroup uint4*)(Ws_buf + bo1) = uint4(0u);
            }
        };
        uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_nv(0u, raw_cur, sc_cur);
        decode_nv(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_nv(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 0u);
            if (more) decode_nv(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if (m_frags > 0u) run_mma_half(ws_sg + (kb & 1u) * B_STRIDE, kb * BK, 32u);
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool per_row = (smode == 2u);
    const float gs_uni = per_row ? 1.0f
                       : (IS_FP8 ? (amax_s[0] * 256.0f)
                                 : nv_global_scale(amax_s[(smode == 1u) ? sub_idx : 0u], outer_denom));
    threadgroup float* s_ws = (threadgroup float*)Ws;
    if (per_row) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < cols) {
            s_ws[tid] = IS_FP8 ? (amax_s[wrow_off + n0 + tid] * 256.0f)
                               : nv_global_scale(amax_s[wrow_off + n0 + tid], outer_denom);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint n0_sg = n0 + sc_n;
    if (m_frags > 0u && n0_sg < seg_N) {
        const uint cx   = uint(sc.x);
        const bool ok_a = (n0_sg + cx + 3u < seg_N);
        const bool ok_b = (n0_sg + cx + 19u < seg_N);
        float4 ws0 = float4(gs_uni), ws1 = float4(gs_uni);
        if (per_row) {
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) {
                const uint c0 = sc_n + cx + uint(c);
                const uint c1 = c0 + 16u;
                ws0[c] = (c0 < cols) ? s_ws[c0] : 0.0f;
                ws1[c] = (c1 < cols) ? s_ws[c1] : 0.0f;
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        device bfloat* yp = Y + ulong(m0 + r_loc) * seg_N + n0_sg + cx;
                        if (ok_a) {
                            vec<bfloat, 4> o0;
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) o0[c] = bfloat(D0[i][short(h * 4u) + c] * ws0[c]);
                            *(device vec<bfloat, 4>*)(yp) = o0;
                        } else {
                            for (short c = 0; c < 4; ++c) {
                                if (n0_sg + cx + uint(c) < seg_N) yp[c] = bfloat(D0[i][short(h * 4u) + c] * ws0[c]);
                            }
                        }
                        if (ok_b) {
                            vec<bfloat, 4> o1;
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) o1[c] = bfloat(D1[i][short(h * 4u) + c] * ws1[c]);
                            *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                        } else if (n0_sg + cx + 16u < seg_N) {
                            for (short c = 0; c < 4; ++c) {
                                if (n0_sg + cx + 16u + uint(c) < seg_N) yp[16u + uint(c)] = bfloat(D1[i][short(h * 4u) + c] * ws1[c]);
                            }
                        }
                    }
                }
            }
        }
    }
}

// 1-dispatch (`1d/visit`!) NVFP4 `w_main` + FP8 `w_r/w_sink/w_kvt` split `in_proj` (`137` BN=64 tiles!)
kernel void nax_inproj_split_nv_direct_bf_128x64k64(device const uchar*       W_main   [[buffer(0)]],
                                                    device const uchar*       S_main   [[buffer(1)]],
                                                    device const float*       A_main   [[buffer(2)]],
                                                    device const uchar*       W_r      [[buffer(3)]],
                                                    device const float*       s_r      [[buffer(4)]],
                                                    device const uchar*       W_sink   [[buffer(5)]],
                                                    device const float*       s_sink   [[buffer(6)]],
                                                    device const uchar*       W_kvt    [[buffer(7)]],
                                                    device const float*       s_kvt    [[buffer(8)]],
                                                    device const bfloat*      x_q      [[buffer(9)]],
                                                    device const bfloat*      x_k      [[buffer(10)]],
                                                    device const bfloat*      x_v      [[buffer(11)]],
                                                    device bfloat*            out_q    [[buffer(12)]],
                                                    device bfloat*            out_r    [[buffer(13)]],
                                                    device bfloat*            out_gate [[buffer(14)]],
                                                    device bfloat*            out_sink [[buffer(15)]],
                                                    device bfloat*            out_k    [[buffer(16)]],
                                                    device bfloat*            out_v    [[buffer(17)]],
                                                    device bfloat*            out_kt   [[buffer(18)]],
                                                    device bfloat*            out_vt   [[buffer(19)]],
                                                    constant NaxInProjParams& p        [[buffer(20)]],
                                                    uint2 tg   [[threadgroup_position_in_grid]],
                                                    uint  tid  [[thread_index_in_threadgroup]],
                                                    uint  sg   [[simdgroup_index_in_threadgroup]],
                                                    uint  lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat Ws[2u * 64u * 64u];
    constexpr uint T_Q = 48u, T_G = 96u, T_K = 112u, T_V = 128u, T_R = 134u, T_S = 135u;
    const bool is_full  = (p.flags & 1u) != 0u;
    const bool has_r    = (p.flags & 2u) != 0u;
    const bool has_sink = (p.flags & 4u) != 0u;
    const uint max_tx   = is_full ? 137u : (has_sink ? 135u : (has_r ? 134u : 128u));
    const uint swz      = (p.pad[1] != 0u) ? (p.pad[1] & 7u) : ((p.m >= 256u) ? 3u : 0u);
    const uint2 stg     = nax_swizzle_tile(tg, p.m, max_tx * 64u, 128u, 64u, swz);
    const uint m0       = stg.y * 128u;
    if (stg.x >= max_tx || m0 >= p.m) return;

    if (stg.x < T_V) {
        uint sub_idx, wrow_off, seg_n, local_tx;
        device const bfloat* X_sel;
        device bfloat*       Y_sel;
        if (stg.x < T_Q) {
            sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; Y_sel = out_q;
        } else if (stg.x < T_G) {
            sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = stg.x - T_Q; X_sel = x_q; Y_sel = out_gate;
        } else if (stg.x < T_K) {
            sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = stg.x - T_G; X_sel = x_k; Y_sel = out_k;
        } else {
            sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; Y_sel = out_v;
        }
        const uint smode = (p.flags >> 5) & 3u;
        nax_direct_bf_128x64k64_tile<false, false>(
            W_main, S_main, A_main, X_sel, nullptr, Y_sel, Ws,
            p.m, seg_n, p.k, wrow_off, m0, local_tx * 64u, smode, sub_idx, p.outer_denom, tid, sg, lane);
    } else if (stg.x < T_R) {
        if (!has_r) return;
        const uint smode = ((p.flags & 8u) != 0u) ? 2u : 0u;
        nax_direct_bf_128x64k64_tile<false, true>(
            W_r, nullptr, s_r, x_q, nullptr, out_r, Ws,
            p.m, 384u, p.k, 0u, m0, (stg.x - T_V) * 64u, smode, 0u, 0.0f, tid, sg, lane);
    } else if (stg.x < T_S) {
        if (!has_sink) return;
        const uint smode = ((p.flags & 16u) != 0u) ? 2u : 0u;
        nax_direct_bf_128x64k64_tile<false, true>(
            W_sink, nullptr, s_sink, x_q, nullptr, out_sink, Ws,
            p.m, 24u, p.k, 0u, m0, 0u, smode, 0u, 0.0f, tid, sg, lane);
    } else if (stg.x == T_S) {
        nax_direct_bf_128x64k64_tile<false, true>(
            W_kvt, nullptr, s_kvt, x_k, nullptr, out_kt, Ws,
            p.m, 32u, p.k, 0u, m0, 0u, 2u, 0u, 0.0f, tid, sg, lane);
    } else {
        nax_direct_bf_128x64k64_tile<false, true>(
            W_kvt, nullptr, s_kvt, x_v, nullptr, out_vt, Ws,
            p.m, 32u, p.k, 32u, m0, 0u, 2u, 0u, 0.0f, tid, sg, lane);
    }
}

// ============================================================================
// 11j. v0.15.0 High-Occupancy `4 KiB` Single-Buffered (`8 TGs/core = 32/32 SGs/core`!)
//      & Overlapped-DB `BM=64`/`BM=32` EXL3 Batch MoE (`REG_CUT=2/3`, non-coherent)
// ============================================================================
template <uint K_BITS, uint BM, uint REG_CUT, bool SB4>
inline void exl3_moe_nax_gu_v015_opt_impl(device const half*          x_rot,
                                          device const int*           pairs,
                                          device const int*           off,
                                          device const int*           tiles,
                                          device const uint*          w13,
                                          device half*                mid_g,
                                          device half*                mid_u,
                                          device const uint2*         tile_map,
                                          constant Exl3FastNaxParams& p,
                                          threadgroup uchar*          s_work,
                                          uint2 tg, uint sg, uint lane) {
    constexpr uint BN = 64u, SN = 32u, LD_B = 32u, B_STRIDE = SB4 ? 0u : (BN * LD_B), WPT = 8u * K_BITS;
    const uint H        = p.hidden_size;
    const uint I        = p.inter_size;
    const uint T        = p.num_rows;
    const uint nb_gu    = I >> 7;
    const uint n_cols2  = (I >> 6) * 2u;
    const uint gx       = p.gx_swz;
    const uint idx2     = (gx > 0u) ? (tg.y % n_cols2) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols2) * gx + tg.x) : tg.y;
    if (idx2 >= n_cols2) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint pass     = idx2 & 1u;
    const uint col_idx  = idx2 >> 1;
    const uint nb       = col_idx >> 1;
    const uint half_nb  = col_idx & 1u;
    const uint kt_gu    = H >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_w     = half_nb * 4u + sg;
    const uint r0       = (lane & 3u) * 2u;
    const uint r2       = r0 + 8u;
    device const half* x_stream = x_rot + ulong(pass) * T * H;
    device half* dst_nc         = (pass == 0u) ? mid_g : mid_u;
    device const uint* pw       = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg_w) * WPT;

    if constexpr (REG_CUT > 0u) {
        if (rows <= REG_CUT) {
            const uint c0 = lane >> 2, c1 = c0 + 8u;
            uint tok_off[REG_CUT];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < REG_CUT; ++q) {
                const uint pr = uint(pairs[s0 + min(q, rows - 1u)]);
                tok_off[q] = ((p.topk == 8u) ? (pr >> 3) : (pr / p.topk)) * H;
            }
            auto run_q = [&](auto q_tag) {
                constexpr uint Q = decltype(q_tag)::value;
                float a0[Q], a1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
                device const uint* pcur = pw;
                uint wa = pcur[lm.idx0], wb = pcur[lm.idx1];
                pcur += tile_stride;
                for (uint kt = 0u; kt < kt_gu; kt += 4u) {
                    half2 h0[Q], h1[Q];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < 4u; ++u) {
                        uint wa_n = 0u, wb_n = 0u;
                        if (u < 3u || (kt + 4u < kt_gu)) { wa_n = pcur[lm.idx0]; wb_n = pcur[lm.idx1]; pcur += tile_stride; }
                        half4 w0, w1;
                        exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                        const uint k0 = (kt + u) << 4;
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) {
                            device const half* xr = x_stream + tok_off[q] + k0;
                            const half2 xlo = *(device const half2*)(xr + r0);
                            const half2 xhi = *(device const half2*)(xr + r2);
                            h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                            h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                        }
                        wa = wa_n; wb = wb_n;
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        a0[q] += float(h0[q].x) + float(h0[q].y);
                        a1[q] += float(h1[q].x) + float(h1[q].y);
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                    a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                    const half v0 = exl3f_f32_to_half_safe(a0[q] * 256.0f);
                    const half v1 = exl3f_f32_to_half_safe(a1[q] * 256.0f);
                    const half n0 = simd_shuffle_down(v0, ushort(4));
                    const half n1 = simd_shuffle_down(v1, ushort(4));
                    if ((lane & 7u) == 0u) {
                        const ulong off_d = ulong(s0 + q) * I + col_idx * BN + sg * 16u;
                        *(device half2*)(dst_nc + off_d + c0) = half2(v0, n0);
                        *(device half2*)(dst_nc + off_d + c1) = half2(v1, n1);
                    }
                }
            };
            if (rows == 1u)                   run_q(integral_constant<uint, 1u>{});
            else if constexpr (REG_CUT <= 2u) run_q(integral_constant<uint, 2u>{});
            else if (rows == 2u)              run_q(integral_constant<uint, 2u>{});
            else                              run_q(integral_constant<uint, 3u>{});
            return;
        }
    }

    threadgroup half* s_B = (threadgroup half*)s_work;
    const uint n0_b  = sg * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz_b = ((n0_b >> 1) & 1u) << 4;
    const uint kb0_b = swz_b;
    const uint kb1_b = 16u ^ swz_b;
    const uint sc_n  = (sg & 1u) * SN;
    const short2 sc  = nax_frag16_coord(lane);

    auto store_b0 = [&](uint wa0, uint wb0, threadgroup half* sb_dst) {
        half4 w0a, w1a;
        exl3f_decode_words<K_BITS>(wa0, wb0, lm, w0a, w1a);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r0) = w0a.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r2) = w0a.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r0) = w1a.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r2) = w1a.zw;
    };
    auto store_b1 = [&](uint wa1, uint wb1, threadgroup half* sb_dst) {
        half4 w0b, w1b;
        exl3f_decode_words<K_BITS>(wa1, wb1, lm, w0b, w1b);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r0) = w0b.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r2) = w0b.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r0) = w1b.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r2) = w1b.zw;
    };
    auto store_b = [&](uint wa0, uint wb0, uint wa1, uint wb1, threadgroup half* sb_dst) {
        store_b0(wa0, wb0, sb_dst);
        store_b1(wa1, wb1, sb_dst);
    };

    if (rows <= 16u) {
        const uint sg_k   = sg >> 1;
        const uint k_off  = sg_k * 16u;
        const uint p0     = uint(pairs[s0 + min(uint(sc.y), rows - 1u)]);
        const uint p1     = uint(pairs[s0 + min(8u + uint(sc.y), rows - 1u)]);
        const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x) + k_off;
        const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        uint wa0 = pw[lm.idx0], wb0 = pw[lm.idx1];
        uint wa1 = pw[tile_stride + lm.idx0], wb1 = pw[tile_stride + lm.idx1];
        if constexpr (!SB4) {
            store_b(wa0, wb0, wa1, wb1, s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
            const bool more = (k2 + 2u < kt_gu);
            if constexpr (SB4) {
                store_b(wa0, wb0, wa1, wb1, s_B);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (more) {
                    device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                    device const uint* pw1 = pw0 + tile_stride;
                    wa0 = pw0[lm.idx0]; wb0 = pw0[lm.idx1];
                    wa1 = pw1[lm.idx0]; wb1 = pw1[lm.idx1];
                }
                vec<half, 8> B0, B1;
                exl3_load_b16x16_swz32_half(s_B + sc_n * LD_B, k_off, sc, B0, B1);
                const uint k_base = k2 << 4;
                const vec<half, 4> a0 = *(device const vec<half, 4>*)(x_stream + x_off0 + k_base);
                const vec<half, 4> a1 = *(device const vec<half, 4>*)(x_stream + x_off1 + k_base);
                vec<half, 8> A;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
                nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
                if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
                if (more) {
                    device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                    device const uint* pw1 = pw0 + tile_stride;
                    wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                    wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
                }
                const uint cur = (k2 >> 1) & 1u;
                const uint nxt = cur ^ 1u;
                vec<half, 8> B0, B1;
                exl3_load_b16x16_swz32_half(s_B + cur * B_STRIDE + sc_n * LD_B, k_off, sc, B0, B1);
                const uint k_base = k2 << 4;
                const vec<half, 4> a0 = *(device const vec<half, 4>*)(x_stream + x_off0 + k_base);
                const vec<half, 4> a1 = *(device const vec<half, 4>*)(x_stream + x_off1 + k_base);
                vec<half, 8> A;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
                if (more) store_b0(wa0_n, wb0_n, s_B + nxt * B_STRIDE);
                nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
                if (more) {
                    store_b1(wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_red = (threadgroup float*)s_work; // exact 4 KiB!
        const uint ro = ((sg & 1u) * 32u + lane) * 16u;
        if (sg_k == 1u) {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = D0[j]; s_red[ro + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    half4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = exl3f_f32_to_half_safe(D0[j] + s_red[ro + uint(j)]);
                        o1[c] = exl3f_f32_to_half_safe(D1[j] + s_red[ro + 8u + uint(j)]);
                    }
                    const ulong off_d = ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                    *(device half4*)(dst_nc + off_d) = o0;
                    *(device half4*)(dst_nc + off_d + 16u) = o1;
                }
            }
        }
        return;
    }

    if (BM <= 32u || rows <= 32u) {
        const uint sg_m   = sg >> 1;
        const uint sr     = sg_m * 16u;
        const uint p0     = uint(pairs[s0 + min(sr + uint(sc.y), rows - 1u)]);
        const uint p1     = uint(pairs[s0 + min(sr + 8u + uint(sc.y), rows - 1u)]);
        const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x);
        const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x);
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        uint wa0 = pw[lm.idx0], wb0 = pw[lm.idx1];
        uint wa1 = pw[tile_stride + lm.idx0], wb1 = pw[tile_stride + lm.idx1];
        if constexpr (!SB4) {
            store_b(wa0, wb0, wa1, wb1, s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
            const bool more = (k2 + 2u < kt_gu);
            if constexpr (SB4) {
                store_b(wa0, wb0, wa1, wb1, s_B);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (more) {
                    device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                    device const uint* pw1 = pw0 + tile_stride;
                    wa0 = pw0[lm.idx0]; wb0 = pw0[lm.idx1];
                    wa1 = pw1[lm.idx0]; wb1 = pw1[lm.idx1];
                }
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz32_t<half>(s_B + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                device const half* xp0 = x_stream + x_off0 + k_base;
                device const half* xp1 = x_stream + x_off1 + k_base;
                const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                vec<half, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
                nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
                if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
                if (more) {
                    device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                    device const uint* pw1 = pw0 + tile_stride;
                    wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                    wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
                }
                const uint cur = (k2 >> 1) & 1u;
                const uint nxt = cur ^ 1u;
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                device const half* xp0 = x_stream + x_off0 + k_base;
                device const half* xp1 = x_stream + x_off1 + k_base;
                const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                vec<half, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
                if (more) store_b0(wa0_n, wb0_n, s_B + nxt * B_STRIDE);
                nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
                if (more) {
                    store_b1(wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = sr + h * 8u + uint(sc.y);
            if (r_loc < rows) {
                half4 o0, o1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[j]); o1[c] = exl3f_f32_to_half_safe(D1[j]); }
                const ulong off_d = ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                *(device half4*)(dst_nc + off_d) = o0; *(device half4*)(dst_nc + off_d + 16u) = o1;
            }
        }
        return;
    }

    const uint sg_m      = sg >> 1;
    const uint sr        = sg_m * 32u;
    const uint m_rows_sg = (rows > sr) ? min(32u, rows - sr) : 0u;
    const uint m_frags   = (m_rows_sg + 15u) >> 4;
    uint x_off[2][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 2u; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint pr = uint(pairs[s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)]);
            x_off[i][h] = ((p.topk == 8u) ? (pr >> 3) : (pr / p.topk)) * H + uint(sc.x);
        }
    }
    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    uint wa0 = pw[lm.idx0], wb0 = pw[lm.idx1];
    uint wa1 = pw[tile_stride + lm.idx0], wb1 = pw[tile_stride + lm.idx1];
    if constexpr (!SB4) {
        store_b(wa0, wb0, wa1, wb1, s_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
        const bool more = (k2 + 2u < kt_gu);
        if constexpr (SB4) {
            store_b(wa0, wb0, wa1, wb1, s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (more) {
                device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0 = pw0[lm.idx0]; wb0 = pw0[lm.idx1];
                wa1 = pw1[lm.idx0]; wb1 = pw1[lm.idx1];
            }
            if (m_frags > 0u) {
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz32_t<half>(s_B + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = x_stream + x_off[i][0] + k_base;
                        device const half* xp1 = x_stream + x_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
                        vec<half, 8> A0, A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            const uint nxt = cur ^ 1u;
            vec<half, 8> B0[2], B1[2];
            if (m_frags > 0u) {
                nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = x_stream + x_off[i][0] + k_base;
                        device const half* xp1 = x_stream + x_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        vec<half, 8> A0;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                    }
                }
            }
            if (more) store_b0(wa0_n, wb0_n, s_B + nxt * B_STRIDE);
            if (m_frags > 0u) {
                const uint k_base = (k2 << 4) + 16u;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = x_stream + x_off[i][0] + k_base;
                        device const half* xp1 = x_stream + x_off[i][1] + k_base;
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1);
                        vec<half, 8> A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) {
                store_b1(wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        half4 o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[i][j]); o1[c] = exl3f_f32_to_half_safe(D1[i][j]); }
                        const ulong off_d = ulong(s0 + r_loc) * I + col_idx * BN + sc_n + uint(sc.x);
                        *(device half4*)(dst_nc + off_d) = o0; *(device half4*)(dst_nc + off_d + 16u) = o1;
                    }
                }
            }
        }
    }
}

template <uint K_BITS, uint BM, uint REG_CUT, bool SB4>
inline void exl3_moe_nax_dn_v015_opt_impl(device const half*          mid_rot,
                                          device const int*           off,
                                          device const int*           tiles,
                                          device const uint*          w2,
                                          device half*                y_raw,
                                          device const uint2*         tile_map,
                                          constant Exl3FastNaxParams& p,
                                          threadgroup uchar*          s_work,
                                          uint2 tg, uint sg, uint lane) {
    constexpr uint BN = 64u, SN = 32u, LD_B = 32u, B_STRIDE = SB4 ? 0u : (BN * LD_B), WPT = 8u * K_BITS;
    const uint H        = p.hidden_size;
    const uint I        = p.inter_size;
    const uint n_cols   = H >> 6;
    const uint nb_dn    = H >> 7;
    const uint gx       = p.gx_swz;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    if (col_idx >= n_cols) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint nb      = col_idx >> 1;
    const uint half_nb = col_idx & 1u;
    const uint kt_dn   = I >> 4;
    const ulong tile_stride = 8ul * WPT;
    const Exl3FastLaneMap lm = exl3f_make_lane_map<K_BITS>(lane);
    const uint sg_w    = half_nb * 4u + sg;
    const uint r0      = (lane & 3u) * 2u;
    const uint r2      = r0 + 8u;
    device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg_w) * WPT;

    if constexpr (REG_CUT > 0u) {
        if (rows <= REG_CUT) {
            const uint c0 = lane >> 2, c1 = c0 + 8u;
            device const half* m_base = mid_rot + ulong(s0) * I;
            uint m_off[REG_CUT];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < REG_CUT; ++q) m_off[q] = min(q, rows - 1u) * I;
            auto run_q = [&](auto q_tag) {
                constexpr uint Q = decltype(q_tag)::value;
                float a0[Q], a1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
                device const uint* pcur = pd;
                uint wa = pcur[lm.idx0], wb = pcur[lm.idx1];
                pcur += tile_stride;
                for (uint kt = 0u; kt < kt_dn; kt += 4u) {
                    half2 h0[Q], h1[Q];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < 4u; ++u) {
                        uint wa_n = 0u, wb_n = 0u;
                        if (u < 3u || (kt + 4u < kt_dn)) { wa_n = pcur[lm.idx0]; wb_n = pcur[lm.idx1]; pcur += tile_stride; }
                        half4 w0, w1;
                        exl3f_decode_words<K_BITS, true>(wa, wb, lm, w0, w1);
                        const uint k0 = (kt + u) << 4;
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) {
                            device const half* mr = m_base + m_off[q] + k0;
                            const half2 xlo = *(device const half2*)(mr + r0);
                            const half2 xhi = *(device const half2*)(mr + r2);
                            h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                            h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                        }
                        wa = wa_n; wb = wb_n;
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        a0[q] += float(h0[q].x) + float(h0[q].y);
                        a1[q] += float(h1[q].x) + float(h1[q].y);
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += simd_shuffle_xor(a0[q], ushort(1));
                    a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(1));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                    const half v0 = exl3f_f32_to_half_safe(a0[q] * 256.0f);
                    const half v1 = exl3f_f32_to_half_safe(a1[q] * 256.0f);
                    const half n0 = simd_shuffle_down(v0, ushort(4));
                    const half n1 = simd_shuffle_down(v1, ushort(4));
                    if ((lane & 7u) == 0u) {
                        device half* yp = y_raw + ulong(s0 + q) * H + col_idx * BN + sg * 16u;
                        *(device half2*)(yp + c0) = half2(v0, n0);
                        *(device half2*)(yp + c1) = half2(v1, n1);
                    }
                }
            };
            if (rows == 1u)                   run_q(integral_constant<uint, 1u>{});
            else if constexpr (REG_CUT <= 2u) run_q(integral_constant<uint, 2u>{});
            else if (rows == 2u)              run_q(integral_constant<uint, 2u>{});
            else                              run_q(integral_constant<uint, 3u>{});
            return;
        }
    }

    threadgroup half* s_B = (threadgroup half*)s_work;
    const uint n0_b  = sg * 16u + (lane >> 2);
    const uint n1_b  = n0_b + 8u;
    const uint swz_b = ((n0_b >> 1) & 1u) << 4;
    const uint kb0_b = swz_b;
    const uint kb1_b = 16u ^ swz_b;
    const uint sc_n  = (sg & 1u) * SN;
    const short2 sc  = nax_frag16_coord(lane);

    auto store_b0 = [&](uint wa0, uint wb0, threadgroup half* sb_dst) {
        half4 w0a, w1a;
        exl3f_decode_words<K_BITS>(wa0, wb0, lm, w0a, w1a);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r0) = w0a.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb0_b + r2) = w0a.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r0) = w1a.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb0_b + r2) = w1a.zw;
    };
    auto store_b1 = [&](uint wa1, uint wb1, threadgroup half* sb_dst) {
        half4 w0b, w1b;
        exl3f_decode_words<K_BITS>(wa1, wb1, lm, w0b, w1b);
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r0) = w0b.xy;
        *(threadgroup half2*)(sb_dst + n0_b * LD_B + kb1_b + r2) = w0b.zw;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r0) = w1b.xy;
        *(threadgroup half2*)(sb_dst + n1_b * LD_B + kb1_b + r2) = w1b.zw;
    };
    auto store_b = [&](uint wa0, uint wb0, uint wa1, uint wb1, threadgroup half* sb_dst) {
        store_b0(wa0, wb0, sb_dst);
        store_b1(wa1, wb1, sb_dst);
    };

    if (rows <= 16u) {
        const uint sg_k   = sg >> 1;
        const uint k_off  = sg_k * 16u;
        const uint a_off0 = (s0 + min(uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        const uint a_off1 = (s0 + min(8u + uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        uint wa0 = pd[lm.idx0], wb0 = pd[lm.idx1];
        uint wa1 = pd[tile_stride + lm.idx0], wb1 = pd[tile_stride + lm.idx1];
        if constexpr (!SB4) {
            store_b(wa0, wb0, wa1, wb1, s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
            const bool more = (k2 + 2u < kt_dn);
            if constexpr (SB4) {
                store_b(wa0, wb0, wa1, wb1, s_B);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (more) {
                    device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                    device const uint* pd1 = pd0 + tile_stride;
                    wa0 = pd0[lm.idx0]; wb0 = pd0[lm.idx1];
                    wa1 = pd1[lm.idx0]; wb1 = pd1[lm.idx1];
                }
                vec<half, 8> B0, B1;
                exl3_load_b16x16_swz32_half(s_B + sc_n * LD_B, k_off, sc, B0, B1);
                const uint k_base = k2 << 4;
                const vec<half, 4> a0 = *(device const vec<half, 4>*)(mid_rot + a_off0 + k_base);
                const vec<half, 4> a1 = *(device const vec<half, 4>*)(mid_rot + a_off1 + k_base);
                vec<half, 8> A;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
                nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
                if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
                if (more) {
                    device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                    device const uint* pd1 = pd0 + tile_stride;
                    wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                    wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
                }
                const uint cur = (k2 >> 1) & 1u;
                const uint nxt = cur ^ 1u;
                vec<half, 8> B0, B1;
                exl3_load_b16x16_swz32_half(s_B + cur * B_STRIDE + sc_n * LD_B, k_off, sc, B0, B1);
                const uint k_base = k2 << 4;
                const vec<half, 4> a0 = *(device const vec<half, 4>*)(mid_rot + a_off0 + k_base);
                const vec<half, 4> a1 = *(device const vec<half, 4>*)(mid_rot + a_off1 + k_base);
                vec<half, 8> A;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
                if (more) store_b0(wa0_n, wb0_n, s_B + nxt * B_STRIDE);
                nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
                if (more) {
                    store_b1(wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_red = (threadgroup float*)s_work;
        const uint ro = ((sg & 1u) * 32u + lane) * 16u;
        if (sg_k == 1u) {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = D0[j]; s_red[ro + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    half4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = exl3f_f32_to_half_safe(D0[j] + s_red[ro + uint(j)]);
                        o1[c] = exl3f_f32_to_half_safe(D1[j] + s_red[ro + 8u + uint(j)]);
                    }
                    device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                    *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
                }
            }
        }
        return;
    }

    if (BM <= 32u || rows <= 32u) {
        const uint sg_m   = sg >> 1;
        const uint sr     = sg_m * 16u;
        const uint a_off0 = (s0 + min(sr + uint(sc.y), rows - 1u)) * I + uint(sc.x);
        const uint a_off1 = (s0 + min(sr + 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        uint wa0 = pd[lm.idx0], wb0 = pd[lm.idx1];
        uint wa1 = pd[tile_stride + lm.idx0], wb1 = pd[tile_stride + lm.idx1];
        if constexpr (!SB4) {
            store_b(wa0, wb0, wa1, wb1, s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
            const bool more = (k2 + 2u < kt_dn);
            if constexpr (SB4) {
                store_b(wa0, wb0, wa1, wb1, s_B);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (more) {
                    device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                    device const uint* pd1 = pd0 + tile_stride;
                    wa0 = pd0[lm.idx0]; wb0 = pd0[lm.idx1];
                    wa1 = pd1[lm.idx0]; wb1 = pd1[lm.idx1];
                }
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz32_t<half>(s_B + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                device const half* ap0 = mid_rot + a_off0 + k_base;
                device const half* ap1 = mid_rot + a_off1 + k_base;
                const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                vec<half, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
                nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
                if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
                if (more) {
                    device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                    device const uint* pd1 = pd0 + tile_stride;
                    wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                    wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
                }
                const uint cur = (k2 >> 1) & 1u;
                const uint nxt = cur ^ 1u;
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                device const half* ap0 = mid_rot + a_off0 + k_base;
                device const half* ap1 = mid_rot + a_off1 + k_base;
                const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                vec<half, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
                if (more) store_b0(wa0_n, wb0_n, s_B + nxt * B_STRIDE);
                nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
                if (more) {
                    store_b1(wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = sr + h * 8u + uint(sc.y);
            if (r_loc < rows) {
                half4 o0, o1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[j]); o1[c] = exl3f_f32_to_half_safe(D1[j]); }
                device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
            }
        }
        return;
    }

    const uint sg_m      = sg >> 1;
    const uint sr        = sg_m * 32u;
    const uint m_rows_sg = (rows > sr) ? min(32u, rows - sr) : 0u;
    const uint m_frags   = (m_rows_sg + 15u) >> 4;
    uint a_off[2][2];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 2u; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) a_off[i][h] = (s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
    }
    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    uint wa0 = pd[lm.idx0], wb0 = pd[lm.idx1];
    uint wa1 = pd[tile_stride + lm.idx0], wb1 = pd[tile_stride + lm.idx1];
    if constexpr (!SB4) {
        store_b(wa0, wb0, wa1, wb1, s_B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
        const bool more = (k2 + 2u < kt_dn);
        if constexpr (SB4) {
            store_b(wa0, wb0, wa1, wb1, s_B);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (more) {
                device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                device const uint* pd1 = pd0 + tile_stride;
                wa0 = pd0[lm.idx0]; wb0 = pd0[lm.idx1];
                wa1 = pd1[lm.idx0]; wb1 = pd1[lm.idx1];
            }
            if (m_frags > 0u) {
                vec<half, 8> B0[2], B1[2];
                nax_load_b16x32_swz32_t<half>(s_B + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                        device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0 + 16u);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1 + 16u);
                        vec<half, 8> A0, A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                device const uint* pd1 = pd0 + tile_stride;
                wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            const uint nxt = cur ^ 1u;
            vec<half, 8> B0[2], B1[2];
            if (m_frags > 0u) {
                nax_load_b16x32_swz32_t<half>(s_B + cur * B_STRIDE + sc_n * LD_B, sc, B0, B1);
                const uint k_base = k2 << 4;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                        device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(ap0);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(ap1);
                        vec<half, 8> A0;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                    }
                }
            }
            if (more) store_b0(wa0_n, wb0_n, s_B + nxt * B_STRIDE);
            if (m_frags > 0u) {
                const uint k_base = (k2 << 4) + 16u;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* ap0 = mid_rot + a_off[i][0] + k_base;
                        device const half* ap1 = mid_rot + a_off[i][1] + k_base;
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(ap0);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(ap1);
                        vec<half, 8> A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if (more) {
                store_b1(wa1_n, wb1_n, s_B + nxt * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        half4 o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { const short j = short(h * 4u) + c; o0[c] = exl3f_f32_to_half_safe(D0[i][j]); o1[c] = exl3f_f32_to_half_safe(D1[i][j]); }
                        device half* yp = y_raw + ulong(s0 + r_loc) * H + col_idx * BN + sc_n + uint(sc.x);
                        *(device half4*)(yp) = o0; *(device half4*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_EXL3_V015_OPT(GU_N, DN_N, K_BITS, BM, REG_CUT, SB4)                                \
kernel void GU_N(device const half*          x_rot    [[buffer(0)]],                              \
                 device const int*           pairs    [[buffer(1)]],                              \
                 device const int*           off      [[buffer(2)]],                              \
                 device const int*           tiles    [[buffer(3)]],                              \
                 device const uint*          w13      [[buffer(4)]],                              \
                 device half*                mid_g    [[buffer(5)]],                              \
                 device half*                mid_u    [[buffer(6)]],                              \
                 device const uint2*         tile_map [[buffer(7)]],                              \
                 constant Exl3FastNaxParams& p        [[buffer(8)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                   \
                 uint  lane [[thread_index_in_simdgroup]]) {                                      \
    alignas(16) threadgroup uchar s_work[(SB4) ? 4096u : 8192u];                                  \
    exl3_moe_nax_gu_v015_opt_impl<K_BITS, BM, REG_CUT, SB4>(                                      \
        x_rot, pairs, off, tiles, w13, mid_g, mid_u, tile_map, p, s_work, tg, sg, lane);          \
}                                                                                                 \
kernel void DN_N(device const half*          mid_rot  [[buffer(0)]],                              \
                 device const int*           off      [[buffer(1)]],                              \
                 device const int*           tiles    [[buffer(2)]],                              \
                 device const uint*          w2       [[buffer(3)]],                              \
                 device half*                y_raw    [[buffer(4)]],                              \
                 device const uint2*         tile_map [[buffer(5)]],                              \
                 constant Exl3FastNaxParams& p        [[buffer(6)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                   \
                 uint  lane [[thread_index_in_simdgroup]]) {                                      \
    alignas(16) threadgroup uchar s_work[(SB4) ? 4096u : 8192u];                                  \
    exl3_moe_nax_dn_v015_opt_impl<K_BITS, BM, REG_CUT, SB4>(                                      \
        mid_rot, off, tiles, w2, y_raw, tile_map, p, s_work, tg, sg, lane);                       \
}

DEFINE_EXL3_V015_OPT(exl3_moe_nax_gu_k2_v015_sb4_m64_r2, exl3_moe_nax_dn_k2_v015_sb4_m64_r2, 2u, 64u, 2u, true)
DEFINE_EXL3_V015_OPT(exl3_moe_nax_gu_k3_v015_sb4_m64_r2, exl3_moe_nax_dn_k3_v015_sb4_m64_r2, 3u, 64u, 2u, true)

// ============================================================================
// 13. v0.15.0 Target 2: MXFP8 `V015MxSb4Opt` (`4 KiB` SB `32/32 SGs/core` + ALU `float2` REG_CUT=4)
// ============================================================================
template <uint Q, bool SCALE_DN>
static inline void mx_h2_alu_dot32_pair_dg(device const half* x_half, const thread uint (&tok_off)[Q], uint k0,
                                           uint4 wg0, uint4 wg1, uint sg_b, bool nan_g,
                                           uint4 wu0, uint4 wu1, uint su_b, bool nan_u,
                                           thread float (&ag)[Q], thread float (&au)[Q]) {
    float2 pg[Q], pu[Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < Q; ++r) { pg[r] = float2(0.0f); pu[r] = float2(0.0f); }
    const uint gw[8] = {wg0.x, wg0.y, wg0.z, wg0.w, wg1.x, wg1.y, wg1.z, wg1.w};
    const uint uw[8] = {wu0.x, wu0.y, wu0.z, wu0.w, wu1.x, wu1.y, wu1.z, wu1.w};
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint g0 = gw[2u * i], g1 = gw[2u * i + 1u];
        const float2 ga0 = float2(as_type<half2>(((g0 & 0x00800080u) << 8) | ((g0 & 0x007F007Fu) << 7)));
        const float2 gb0 = float2(as_type<half2>(((g0 & 0x80008000u)     ) | ((g0 & 0x7F007F00u) >> 1)));
        const float2 ga1 = float2(as_type<half2>(((g1 & 0x00800080u) << 8) | ((g1 & 0x007F007Fu) << 7)));
        const float2 gb1 = float2(as_type<half2>(((g1 & 0x80008000u)     ) | ((g1 & 0x7F007F00u) >> 1)));
        const float2 g_0 = float2(ga0.x, gb0.x), g_1 = float2(ga0.y, gb0.y);
        const float2 g_2 = float2(ga1.x, gb1.x), g_3 = float2(ga1.y, gb1.y);
        const uint u0 = uw[2u * i], u1 = uw[2u * i + 1u];
        const float2 ua0 = float2(as_type<half2>(((u0 & 0x00800080u) << 8) | ((u0 & 0x007F007Fu) << 7)));
        const float2 ub0 = float2(as_type<half2>(((u0 & 0x80008000u)     ) | ((u0 & 0x7F007F00u) >> 1)));
        const float2 ua1 = float2(as_type<half2>(((u1 & 0x00800080u) << 8) | ((u1 & 0x007F007Fu) << 7)));
        const float2 ub1 = float2(as_type<half2>(((u1 & 0x80008000u)     ) | ((u1 & 0x7F007F00u) >> 1)));
        const float2 u_0 = float2(ua0.x, ub0.x), u_1 = float2(ua0.y, ub0.y);
        const float2 u_2 = float2(ua1.x, ub1.x), u_3 = float2(ua1.y, ub1.y);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            const uint4 xv = *(device const uint4*)(x_half + tok_off[r] + k0 + i * 8u);
            const float2 x0 = float2(as_type<half2>(xv.x)), x1 = float2(as_type<half2>(xv.y));
            const float2 x2 = float2(as_type<half2>(xv.z)), x3 = float2(as_type<half2>(xv.w));
            pg[r] = fma(g_0, x0, pg[r]); pg[r] = fma(g_1, x1, pg[r]);
            pg[r] = fma(g_2, x2, pg[r]); pg[r] = fma(g_3, x3, pg[r]);
            pu[r] = fma(u_0, x0, pu[r]); pu[r] = fma(u_1, x1, pu[r]);
            pu[r] = fma(u_2, x2, pu[r]); pu[r] = fma(u_3, x3, pu[r]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < Q; ++r) {
        ag[r] = mx_apply_ue8m0_fma(pg[r].x + pg[r].y, sg_b, nan_g, ag[r]);
        au[r] = mx_apply_ue8m0_fma(pu[r].x + pu[r].y, su_b, nan_u, au[r]);
    }
}

template <uint MAX_Q>
inline void mx_moe_gu_f16_v015_h2_core(device const half*       x_half,
                                       device const int*        pairs,
                                       device const uchar*      w13,
                                       device const uchar*      s13,
                                       device const float*      expert_wts,
                                       device half*             mid_sorted,
                                       device const float*      row_scales,
                                       constant MxMoeNaxParams& p,
                                       uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp = tid >> 2;
    const uint gl  = tid & 3u;
    const uint col = n0 + grp;
    if (col >= I) return;

    uint  tok_off_all[MAX_Q];
    float wt_arr[MAX_Q], rs_arr[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < MAX_Q; ++r) {
        const uint rcl = min(r, rows - 1u);
        const uint pid = uint(pairs[s0 + rcl]);
        const uint tok = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
        tok_off_all[r] = tok * H + gl * 32u;
        wt_arr[r]      = expert_wts[pid];
        rs_arr[r]      = row_scales[tok];
    }
    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    const ulong wg_row = ulong(e) * 2ul * I + ulong(col);
    const ulong wu_row = wg_row + ulong(I);
    device const uchar* wg_base = w13 + wg_row * H + gl * 32u;
    device const uchar* sg_base = s13 + wg_row * (H >> 5) + gl;
    device const uchar* wu_base = w13 + wu_row * H + gl * 32u;
    device const uchar* su_base = s13 + wu_row * (H >> 5) + gl;
    const bool g_a16 = ((ulong(wg_base) & 15ul) == 0ul);
    const bool u_a16 = ((ulong(wu_base) & 15ul) == 0ul);

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        uint tok_off[Q];
        float ag[Q], au[Q];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) { tok_off[r] = tok_off_all[r]; ag[r] = 0.0f; au[r] = 0.0f; }

        uint4 wg0 = mx_nax_load_u4(wg_base,       g_a16);
        uint4 wg1 = mx_nax_load_u4(wg_base + 16u, g_a16);
        uint4 wu0 = mx_nax_load_u4(wu_base,       u_a16);
        uint4 wu1 = mx_nax_load_u4(wu_base + 16u, u_a16);
        uint  sgb = uint(sg_base[0]);
        uint  sub = uint(su_base[0]);

        for (uint k0 = 0u; k0 < H; k0 += 128u) {
            uint4 wg0_n = uint4(0u), wg1_n = uint4(0u), wu0_n = uint4(0u), wu1_n = uint4(0u);
            uint  sgb_n = 0u, sub_n = 0u;
            const uint kn = k0 + 128u;
            if (kn < H) {
                wg0_n = mx_nax_load_u4(wg_base + kn,       g_a16);
                wg1_n = mx_nax_load_u4(wg_base + kn + 16u, g_a16);
                wu0_n = mx_nax_load_u4(wu_base + kn,       u_a16);
                wu1_n = mx_nax_load_u4(wu_base + kn + 16u, u_a16);
                sgb_n = uint(sg_base[kn >> 5]);
                sub_n = uint(su_base[kn >> 5]);
            }
            const bool nan_g = mx_nax_has_nan32(wg0, wg1);
            const bool nan_u = mx_nax_has_nan32(wu0, wu1);
            mx_h2_alu_dot32_pair_dg<Q, false>(x_half, tok_off, k0, wg0, wg1, sgb, nan_g, wu0, wu1, sub, nan_u, ag, au);
            wg0 = wg0_n; wg1 = wg1_n; wu0 = wu0_n; wu1 = wu1_n; sgb = sgb_n; sub = sub_n;
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            if (Q <= 4u || r < rows) {
                float gv = ag[r], uv = au[r];
                gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
                uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
                if (gl == 0u) {
                    mid_sorted[ulong(s0 + r) * I + col] = nax_fast_situ_half(
                        gv * rs_arr[r], uv * rs_arr[r], wt_arr[r], inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                }
            }
        }
    };
    if (rows == 1u)                 run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u)            run_q(integral_constant<uint, 2u>{});
    else if (rows == 3u)            run_q(integral_constant<uint, 3u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 4u)            run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u)            run_q(integral_constant<uint, 5u>{});
    else if constexpr (MAX_Q <= 6u) run_q(integral_constant<uint, 6u>{});
    else if (rows == 6u)            run_q(integral_constant<uint, 6u>{});
    else if (rows == 7u)            run_q(integral_constant<uint, 7u>{});
    else                            run_q(integral_constant<uint, MAX_Q>{});
}

template <uint MAX_Q, bool FUSED_COMBINE>
inline void mx_moe_dn_f16_v015_h2_core(device const half*              mid_sorted,
                                       device const uchar*             w2,
                                       device const uchar*             s2,
                                       coherent(device) device ushort* y_coh,
                                       device ushort*                  y_noncoh,
                                       constant MxMoeNaxParams&        p,
                                       uint e, uint s0, uint rows, uint n0, uint tid) {
    const uint H = p.hidden_size, I = p.inter_size;
    const uint grp  = tid >> 2;
    const uint gl   = tid & 3u;
    const uint col0 = n0 + grp * 2u;
    if (col0 >= H) return;
    const uint col1 = min(col0 + 1u, H - 1u);
    const bool ok1  = (col0 + 1u < H);
    const ulong r0  = ulong(e) * H + ulong(col0);
    const ulong r1  = ulong(e) * H + ulong(col1);
    device const uchar* w0_base = w2 + r0 * I + gl * 32u;
    device const uchar* s0_base = s2 + r0 * (I >> 5) + gl;
    device const uchar* w1_base = w2 + r1 * I + gl * 32u;
    device const uchar* s1_base = s2 + r1 * (I >> 5) + gl;
    const bool a0_16 = ((ulong(w0_base) & 15ul) == 0ul);
    const bool a1_16 = ((ulong(w1_base) & 15ul) == 0ul);
    device const half* m_base = mid_sorted + ulong(s0) * I + gl * 32u;

    uint m_off_all[MAX_Q];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < MAX_Q; ++r) m_off_all[r] = min(r, rows - 1u) * I;

    auto run_q = [&](auto q_tag) {
        constexpr uint Q = decltype(q_tag)::value;
        uint m_off[Q];
        float a0[Q], a1[Q];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) { m_off[r] = m_off_all[r]; a0[r] = 0.0f; a1[r] = 0.0f; }

        uint4 w0a = mx_nax_load_u4(w0_base,       a0_16);
        uint4 w0b = mx_nax_load_u4(w0_base + 16u, a0_16);
        uint4 w1a = mx_nax_load_u4(w1_base,       a1_16);
        uint4 w1b = mx_nax_load_u4(w1_base + 16u, a1_16);
        uint  sb0 = uint(s0_base[0]);
        uint  sb1 = uint(s1_base[0]);

        for (uint k0 = 0u; k0 < I; k0 += 128u) {
            uint4 w0a_n = uint4(0u), w0b_n = uint4(0u), w1a_n = uint4(0u), w1b_n = uint4(0u);
            uint  sb0_n = 0u, sb1_n = 0u;
            const uint kn = k0 + 128u;
            if (kn < I) {
                w0a_n = mx_nax_load_u4(w0_base + kn,       a0_16);
                w0b_n = mx_nax_load_u4(w0_base + kn + 16u, a0_16);
                w1a_n = mx_nax_load_u4(w1_base + kn,       a1_16);
                w1b_n = mx_nax_load_u4(w1_base + kn + 16u, a1_16);
                sb0_n = uint(s0_base[kn >> 5]);
                sb1_n = uint(s1_base[kn >> 5]);
            }
            const bool nan0 = mx_nax_has_nan32(w0a, w0b);
            const bool nan1 = mx_nax_has_nan32(w1a, w1b);
            mx_h2_alu_dot32_pair_dg<Q, true>(m_base, m_off, k0, w0a, w0b, sb0, nan0, w1a, w1b, sb1, nan1, a0, a1);
            w0a = w0a_n; w0b = w0b_n; w1a = w1a_n; w1b = w1b_n; sb0 = sb0_n; sb1 = sb1_n;
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < Q; ++r) {
            if (Q <= 4u || r < rows) {
                float v0 = a0[r], v1 = a1[r];
                v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
                v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
                if (gl == 0u) {
                    const ulong base = ulong(s0 + r) * H + col0;
                    const ushort u0  = as_type<ushort>(bfloat(v0 * 0.125f));
                    const ushort u1  = as_type<ushort>(bfloat(v1 * 0.125f));
                    if constexpr (FUSED_COMBINE) {
                        if (ok1) *(coherent(device) device ushort2*)(y_coh + base) = ushort2(u0, u1);
                        else     y_coh[base] = u0;
                    } else {
                        if (ok1) *(device ushort2*)(y_noncoh + base) = ushort2(u0, u1);
                        else     y_noncoh[base] = u0;
                    }
                }
            }
        }
    };
    if (rows == 1u)                 run_q(integral_constant<uint, 1u>{});
    else if (rows == 2u)            run_q(integral_constant<uint, 2u>{});
    else if (rows == 3u)            run_q(integral_constant<uint, 3u>{});
    else if constexpr (MAX_Q <= 4u) run_q(integral_constant<uint, 4u>{});
    else if (rows == 4u)            run_q(integral_constant<uint, 4u>{});
    else if (rows == 5u)            run_q(integral_constant<uint, 5u>{});
    else if constexpr (MAX_Q <= 6u) run_q(integral_constant<uint, 6u>{});
    else if (rows == 6u)            run_q(integral_constant<uint, 6u>{});
    else if (rows == 7u)            run_q(integral_constant<uint, 7u>{});
    else                            run_q(integral_constant<uint, MAX_Q>{});
}

template <uint BM, bool DB>
inline void nax_mx_moe_gu_dg_v015_core(device const half*       x_half,
                                       device const int*        pairs,
                                       device const uchar*      w13,
                                       device const uchar*      s13,
                                       device const float*      expert_wts,
                                       device half*             mid_sorted,
                                       device const float*      row_scales,
                                       constant MxMoeNaxParams& p,
                                       threadgroup half*        Ws,
                                       uint e, uint s0, uint rows, uint n0,
                                       uint tid, uint sg, uint lane) {
    constexpr uint BN = 64u, BK = 32u, LD = 32u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint br    = tid >> 1;
    const uint hk    = tid & 1u;
    const uint sub_n = ((br >> 5) << 4) | (br & 15u);
    const bool is_up = ((br >> 4) & 1u) != 0u;
    const uint wcol  = n0 + sub_n;
    const bool w_ok  = (wcol < I);
    const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
    device const uchar* wp_row = w13 + wrow * H + hk * 16u;
    device const uchar* sp_row = s13 + wrow * (H >> 5);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const uint swz   = ((br >> 1) & 1u) << 4;
    const uint bo    = br * LD + ((hk * 16u) ^ swz);

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc1) {
        if (w_ok) { raw4 = mx_nax_load_u4(wp_row + kb * 32u, w_a16); sc1 = uint(sp_row[kb]); }
    };
    auto decode_b = [&](uint4 raw4, uint sc1, threadgroup half* dst) {
        threadgroup half* dp = dst + bo;
        if (w_ok) mx_decode_block16_to_half_alu_swz64(raw4, sc1, dp, dp + 8u);
        else { *(threadgroup uint4*)(dp) = uint4(0u); *(threadgroup uint4*)(dp + 8u) = uint4(0u); }
    };

    const uint sg_n   = sg & 1u;
    const short2 sc   = nax_frag16_coord(lane);
    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    const uint n_steps            = H / BK;
    const float inv_gc            = precise::divide(1.0f, p.gate_cap);
    const float inv_uc            = precise::divide(1.0f, p.up_cap);
    const uint n0_sg              = n0 + sg_n * 16u;

    if (rows <= 16u) {
        const uint sg_k  = sg >> 1;
        const uint k_off = sg_k * 16u;
        const uint p0 = uint(pairs[s0 + min(uint(sc.y), rows - 1u)]);
        const uint p1 = uint(pairs[s0 + min(8u + uint(sc.y), rows - 1u)]);
        const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x) + k_off;
        const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x) + k_off;
        vec<float, 8> Dg = vec<float, 8>(0.0f), Du = vec<float, 8>(0.0f);
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        if constexpr (DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if constexpr (!DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            vec<half, 8> Bg, Bu;
            nax_load_b16x16_swz32_t<half>(ws_sg + (DB ? ((kb & 1u) * B_STRIDE) : 0u), k_off, sc, Bg, Bu);
            const uint k_base = kb * BK;
            const vec<half, 4> a0 = *(device const vec<half, 4>*)(x_half + x_off0 + k_base);
            const vec<half, 4> a1 = *(device const vec<half, 4>*)(x_half + x_off1 + k_base);
            vec<half, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4+c] = a1[c]; }
            nax_mma_16x32x16<half>(Dg, Du, A, Bg, Bu);
            if constexpr (DB) {
                if (more) { decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE); threadgroup_barrier(mem_flags::mem_threadgroup); }
            } else {
                if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_red = (threadgroup float*)Ws;
        const uint ro = (sg_n * 32u + lane) * 16u;
        if (sg_k == 1u) {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = Dg[j]; s_red[ro + 8u + uint(j)] = Du[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u && n0_sg < I) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    const uint pid = uint(pairs[s0 + r_loc]);
                    const float wt = expert_wts[pid];
                    const float rs = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                    vec<half, 4> out4;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        out4[c] = nax_fast_situ_half((Dg[j] + s_red[ro + uint(j)]) * rs,
                                                     (Du[j] + s_red[ro + 8u + uint(j)]) * rs,
                                                     wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                    }
                    *(device vec<half, 4>*)(mid_sorted + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                }
            }
        }
        return;
    }

    const uint sg_m = sg >> 1;
    if (BM <= 32u || rows <= 32u) {
        const uint sr = sg_m * 16u;
        const uint p0 = uint(pairs[s0 + min(sr + uint(sc.y), rows - 1u)]);
        const uint p1 = uint(pairs[s0 + min(sr + 8u + uint(sc.y), rows - 1u)]);
        const uint x_off0 = ((p.topk == 8u) ? (p0 >> 3) : (p0 / p.topk)) * H + uint(sc.x);
        const uint x_off1 = ((p.topk == 8u) ? (p1 >> 3) : (p1 / p.topk)) * H + uint(sc.x);
        vec<float, 8> Dg = vec<float, 8>(0.0f), Du = vec<float, 8>(0.0f);
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        if constexpr (DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if constexpr (!DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            vec<half, 8> Bg[2], Bu[2];
            nax_load_b16x32_swz32_t<half>(ws_sg + (DB ? ((kb & 1u) * B_STRIDE) : 0u), sc, Bg, Bu);
            const uint k_base = kb * BK;
            device const half* xp0 = x_half + x_off0 + k_base;
            device const half* xp1 = x_half + x_off1 + k_base;
            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
            vec<half, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
            nax_mma_16x32x16<half>(Dg, Du, A0, Bg[0], Bu[0]);
            if constexpr (DB) { if (more) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE); }
            nax_mma_16x32x16<half>(Dg, Du, A1, Bg[1], Bu[1]);
            if constexpr (DB) { if (more) threadgroup_barrier(mem_flags::mem_threadgroup); }
            else { if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; } }
        }
        if (n0_sg < I) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = sr + h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    const uint pid = uint(pairs[s0 + r_loc]);
                    const float wt = expert_wts[pid];
                    const float rs = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                    vec<half, 4> out4;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        out4[c] = nax_fast_situ_half(Dg[j] * rs, Du[j] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                    }
                    *(device vec<half, 4>*)(mid_sorted + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                }
            }
        }
        return;
    }

    if constexpr (BM > 32u) {
        const uint sr      = sg_m * 32u;
        const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;
        uint x_off[2][2];
        if (m_frags > 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint pid = uint(pairs[s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)]);
                    x_off[i][h] = ((p.topk == 8u) ? (pid >> 3) : (pid / p.topk)) * H + uint(sc.x);
                }
            }
        }
        vec<float, 8> Dg[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
        vec<float, 8> Du[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        if constexpr (DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if constexpr (!DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            vec<half, 8> Bg[2], Bu[2];
            if (m_frags > 0u) {
                nax_load_b16x32_swz32_t<half>(ws_sg + (DB ? ((kb & 1u) * B_STRIDE) : 0u), sc, Bg, Bu);
                const uint k_base = kb * BK;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = x_half + x_off[i][0] + k_base;
                        device const half* xp1 = x_half + x_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        vec<half, 8> A0;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; }
                        nax_mma_16x32x16<half>(Dg[i], Du[i], A0, Bg[0], Bu[0]);
                    }
                }
            }
            if constexpr (DB) { if (more) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE); }
            if (m_frags > 0u) {
                const uint k_base = kb * BK + 16u;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = x_half + x_off[i][0] + k_base;
                        device const half* xp1 = x_half + x_off[i][1] + k_base;
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1);
                        vec<half, 8> A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(Dg[i], Du[i], A1, Bg[1], Bu[1]);
                    }
                }
            }
            if constexpr (DB) { if (more) threadgroup_barrier(mem_flags::mem_threadgroup); }
            else { if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; } }
        }
        if (m_frags > 0u && n0_sg < I) {
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    _Pragma("clang loop unroll(full)")
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                        if (r_loc < rows) {
                            const uint pid = uint(pairs[s0 + r_loc]);
                            const float wt = expert_wts[pid];
                            const float rs = row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)];
                            vec<half, 4> out4;
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                const short j = short(h * 4u) + c;
                                out4[c] = nax_fast_situ_half(Dg[i][j] * rs, Du[i][j] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                            }
                            *(device vec<half, 4>*)(mid_sorted + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                        }
                    }
                }
            }
        }
    }
}

template <uint BM, bool DB, bool FUSED_COMBINE>
inline void nax_mx_moe_dn_dg_v015_core(device const half*              mid_sorted,
                                       device const uchar*             w2,
                                       device const uchar*             s2,
                                       coherent(device) device ushort* y_coh,
                                       device ushort*                  y_noncoh,
                                       constant MxMoeNaxParams&        p,
                                       threadgroup half*               Ws,
                                       uint e, uint s0, uint rows, uint n0,
                                       uint tid, uint sg, uint lane) {
    constexpr uint BN = 64u, BK = 32u, LD = 32u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint br    = tid >> 1;
    const uint hk    = tid & 1u;
    const uint wcol  = n0 + br;
    const bool w_ok  = (wcol < H);
    const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
    device const uchar* wp_row = w2 + wrow * I + hk * 16u;
    device const uchar* sp_row = s2 + wrow * (I >> 5);
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const uint swz   = ((br >> 1) & 1u) << 4;
    const uint bo    = br * LD + ((hk * 16u) ^ swz);

    auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc1) {
        if (w_ok) { raw4 = mx_nax_load_u4(wp_row + kb * 32u, w_a16); sc1 = uint(sp_row[kb]); }
    };
    auto decode_b = [&](uint4 raw4, uint sc1, threadgroup half* dst) {
        threadgroup half* dp = dst + bo;
        if (w_ok) mx_decode_block16_to_half_alu_swz64(raw4, sc1, dp, dp + 8u);
        else { *(threadgroup uint4*)(dp) = uint4(0u); *(threadgroup uint4*)(dp + 8u) = uint4(0u); }
    };
    auto store_y4 = [&](ulong base, ushort4 o0, ushort4 o1) {
        if constexpr (FUSED_COMBINE) {
            *(coherent(device) device ushort4*)(y_coh + base)       = o0;
            *(coherent(device) device ushort4*)(y_coh + base + 16u) = o1;
        } else {
            *(device ushort4*)(y_noncoh + base)       = o0;
            *(device ushort4*)(y_noncoh + base + 16u) = o1;
        }
    };

    const uint sg_n   = sg & 1u;
    const short2 sc   = nax_frag16_coord(lane);
    const threadgroup half* ws_sg = Ws + sg_n * 32u * LD;
    const uint n_steps            = I / BK;
    const uint n0_sg              = n0 + sg_n * 32u;

    if (rows <= 16u) {
        const uint sg_k  = sg >> 1;
        const uint k_off = sg_k * 16u;
        const uint x_off0 = (s0 + min(uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        const uint x_off1 = (s0 + min(8u + uint(sc.y), rows - 1u)) * I + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        if constexpr (DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if constexpr (!DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            vec<half, 8> B0, B1;
            nax_load_b16x16_swz32_t<half>(ws_sg + (DB ? ((kb & 1u) * B_STRIDE) : 0u), k_off, sc, B0, B1);
            const uint k_base = kb * BK;
            const vec<half, 4> a0 = *(device const vec<half, 4>*)(mid_sorted + x_off0 + k_base);
            const vec<half, 4> a1 = *(device const vec<half, 4>*)(mid_sorted + x_off1 + k_base);
            vec<half, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4+c] = a1[c]; }
            nax_mma_16x32x16<half>(D0, D1, A, B0, B1);
            if constexpr (DB) {
                if (more) { decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE); threadgroup_barrier(mem_flags::mem_threadgroup); }
            } else {
                if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_red = (threadgroup float*)Ws;
        const uint ro = (sg_n * 32u + lane) * 16u;
        if (sg_k == 1u) {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { s_red[ro + uint(j)] = D0[j]; s_red[ro + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u && n0_sg < H) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    ushort4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = as_type<ushort>(bfloat((D0[j] + s_red[ro + uint(j)]) * 0.125f));
                        o1[c] = as_type<ushort>(bfloat((D1[j] + s_red[ro + 8u + uint(j)]) * 0.125f));
                    }
                    store_y4(ulong(s0 + r_loc) * H + n0_sg + uint(sc.x), o0, o1);
                }
            }
        }
        return;
    }

    const uint sg_m = sg >> 1;
    if (BM <= 32u || rows <= 32u) {
        const uint sr = sg_m * 16u;
        const uint x_off0 = (s0 + min(sr + uint(sc.y), rows - 1u)) * I + uint(sc.x);
        const uint x_off1 = (s0 + min(sr + 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        if constexpr (DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if constexpr (!DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            vec<half, 8> B0[2], B1[2];
            nax_load_b16x32_swz32_t<half>(ws_sg + (DB ? ((kb & 1u) * B_STRIDE) : 0u), sc, B0, B1);
            const uint k_base = kb * BK;
            device const half* xp0 = mid_sorted + x_off0 + k_base;
            device const half* xp1 = mid_sorted + x_off1 + k_base;
            const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
            const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0 + 16u);
            const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
            const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1 + 16u);
            vec<half, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; A1[c] = a01[c]; A1[4+c] = a11[c]; }
            nax_mma_16x32x16<half>(D0, D1, A0, B0[0], B1[0]);
            if constexpr (DB) { if (more) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE); }
            nax_mma_16x32x16<half>(D0, D1, A1, B0[1], B1[1]);
            if constexpr (DB) { if (more) threadgroup_barrier(mem_flags::mem_threadgroup); }
            else { if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; } }
        }
        if (n0_sg < H) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = sr + h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    ushort4 o0, o1;
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        const short j = short(h * 4u) + c;
                        o0[c] = as_type<ushort>(bfloat(D0[j] * 0.125f));
                        o1[c] = as_type<ushort>(bfloat(D1[j] * 0.125f));
                    }
                    store_y4(ulong(s0 + r_loc) * H + n0_sg + uint(sc.x), o0, o1);
                }
            }
        }
        return;
    }

    if constexpr (BM > 32u) {
        const uint sr      = sg_m * 32u;
        const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;
        uint x_off[2][2];
        if (m_frags > 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) x_off[i][h] = (s0 + min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u)) * I + uint(sc.x);
            }
        }
        vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
        vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u); uint sc_cur = 0u, sc_nxt = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        if constexpr (DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if constexpr (!DB) { decode_b(raw_cur, sc_cur, Ws); threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            vec<half, 8> B0[2], B1[2];
            if (m_frags > 0u) {
                nax_load_b16x32_swz32_t<half>(ws_sg + (DB ? ((kb & 1u) * B_STRIDE) : 0u), sc, B0, B1);
                const uint k_base = kb * BK;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = mid_sorted + x_off[i][0] + k_base;
                        device const half* xp1 = mid_sorted + x_off[i][1] + k_base;
                        const vec<half, 4> a00 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a10 = *(device const vec<half, 4>*)(xp1);
                        vec<half, 8> A0;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4+c] = a10[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A0, B0[0], B1[0]);
                    }
                }
            }
            if constexpr (DB) { if (more) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE); }
            if (m_frags > 0u) {
                const uint k_base = kb * BK + 16u;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; ++i) {
                    if (i < m_frags) {
                        device const half* xp0 = mid_sorted + x_off[i][0] + k_base;
                        device const half* xp1 = mid_sorted + x_off[i][1] + k_base;
                        const vec<half, 4> a01 = *(device const vec<half, 4>*)(xp0);
                        const vec<half, 4> a11 = *(device const vec<half, 4>*)(xp1);
                        vec<half, 8> A1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) { A1[c] = a01[c]; A1[4+c] = a11[c]; }
                        nax_mma_16x32x16<half>(D0[i], D1[i], A1, B0[1], B1[1]);
                    }
                }
            }
            if constexpr (DB) { if (more) threadgroup_barrier(mem_flags::mem_threadgroup); }
            else { if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); raw_cur = raw_nxt; sc_cur = sc_nxt; } }
        }
        if (m_frags > 0u && n0_sg < H) {
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    _Pragma("clang loop unroll(full)")
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                        if (r_loc < rows) {
                            ushort4 o0, o1;
                            _Pragma("clang loop unroll(full)")
                            for (short c = 0; c < 4; ++c) {
                                const short j = short(h * 4u) + c;
                                o0[c] = as_type<ushort>(bfloat(D0[i][j] * 0.125f));
                                o1[c] = as_type<ushort>(bfloat(D1[i][j] * 0.125f));
                            }
                            store_y4(ulong(s0 + r_loc) * H + n0_sg + uint(sc.x), o0, o1);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_MX_MOE_V015_GU(GU_NAME, BM, DB, REG_CUT)                                       \
kernel void GU_NAME(device const half*       x_half     [[buffer(0)]],                            \
                    device const int*        pairs      [[buffer(1)]],                            \
                    device const uchar*      w13        [[buffer(2)]],                            \
                    device const uchar*      s13        [[buffer(3)]],                            \
                    device const float*      expert_wts [[buffer(4)]],                            \
                    device half*             mid_sorted [[buffer(5)]],                            \
                    device const uint2*      tile_map   [[buffer(6)]],                            \
                    device const float*      row_scales [[buffer(7)]],                            \
                    constant MxMoeNaxParams& p          [[buffer(8)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                  \
                    uint  tid  [[thread_index_in_threadgroup]],                                   \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
                    uint  lane [[thread_index_in_simdgroup]]) {                                   \
    const uint2 hdr      = tile_map[0];                                                           \
    const uint  num_t    = hdr.x;                                                                 \
    const uint  gx       = hdr.y & 0xFFFFu;                                                       \
    const uint  n_cols   = (p.inter_size + 31u) >> 5;                                             \
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                    \
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                      \
    const uint  n0       = col_idx * 32u;                                                         \
    if (n0 >= p.inter_size || tile_idx >= num_t) return;                                          \
    const uint2 tm   = tile_map[1u + tile_idx];                                                   \
    const uint  e    = tm.x & 0xFFFFu;                                                            \
    const uint  rows = tm.x >> 16;                                                                \
    const uint  s0   = tm.y;                                                                      \
    if constexpr ((REG_CUT) > 0u) {                                                               \
        if (rows <= (REG_CUT) && (p.hidden_size & 127u) == 0u) {                                  \
            mx_moe_gu_f16_v015_h2_core<(REG_CUT)>(x_half, pairs, w13, s13, expert_wts,            \
                                                  mid_sorted, row_scales, p, e, s0, rows, n0, tid);\
            return;                                                                               \
        }                                                                                         \
    }                                                                                             \
    alignas(16) threadgroup half Ws[((DB) ? 2u : 1u) * 64u * 32u];                                \
    nax_mx_moe_gu_dg_v015_core<BM, DB>(x_half, pairs, w13, s13, expert_wts, mid_sorted,           \
                                       row_scales, p, Ws, e, s0, rows, n0, tid, sg, lane);        \
}

#define DEFINE_NAX_MX_MOE_V015_DN_OPT(DN_NAME, BM, DB, REG_CUT)                                   \
kernel void DN_NAME(device const half*       mid_sorted [[buffer(0)]],                            \
                    device const uchar*      w2         [[buffer(1)]],                            \
                    device const uchar*      s2         [[buffer(2)]],                            \
                    device ushort*           y_sorted   [[buffer(3)]],                            \
                    device const uint2*      tile_map   [[buffer(4)]],                            \
                    constant MxMoeNaxParams& p          [[buffer(5)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                  \
                    uint  tid  [[thread_index_in_threadgroup]],                                   \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
                    uint  lane [[thread_index_in_simdgroup]]) {                                   \
    const uint2 hdr      = tile_map[0];                                                           \
    const uint  num_t    = hdr.x;                                                                 \
    const uint  gx       = hdr.y & 0xFFFFu;                                                       \
    const uint  n_cols   = (p.hidden_size + 63u) >> 6;                                            \
    const uint  col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;                                    \
    const uint  tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;                      \
    const uint  n0       = col_idx * 64u;                                                         \
    if (n0 >= p.hidden_size || tile_idx >= num_t) return;                                         \
    const uint2 tm   = tile_map[1u + tile_idx];                                                   \
    const uint  e    = tm.x & 0xFFFFu;                                                            \
    const uint  rows = tm.x >> 16;                                                                \
    const uint  s0   = tm.y;                                                                      \
    if constexpr ((REG_CUT) > 0u) {                                                               \
        if (rows <= (REG_CUT) && (p.inter_size & 127u) == 0u) {                                   \
            mx_moe_dn_f16_v015_h2_core<(REG_CUT), false>(                                         \
                mid_sorted, w2, s2, nullptr, y_sorted, p, e, s0, rows, n0, tid);                  \
            return;                                                                               \
        }                                                                                         \
    }                                                                                             \
    alignas(16) threadgroup half Ws[((DB) ? 2u : 1u) * 64u * 32u];                                \
    nax_mx_moe_dn_dg_v015_core<BM, DB, false>(                                                    \
        mid_sorted, w2, s2, nullptr, y_sorted, p, Ws, e, s0, rows, n0, tid, sg, lane);            \
}

DEFINE_NAX_MX_MOE_V015_GU(nax_mx_moe_gu_v015_sb4_r4,           64u, false, 4u)
DEFINE_NAX_MX_MOE_V015_DN_OPT(nax_mx_moe_dn_v015_sb4_opt_r4,   64u, false, 4u)

// ============================================================================
// 14. v0.15.0 Targets 2/3: 4-SG `64x128` Pre-Scaled BF16 NAX (`V015DqBf64x128Ps`)
//     and NVFP4 Batch `V015Sb8L4` (`REG_CUT=4`)
// ============================================================================
static inline uint pack_bf16_rhu2(float a, float b) {
    const uint ua = as_type<uint>(a) + 0x8000u;
    const uint ub = as_type<uint>(b) + 0x8000u;
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

static inline void nv_dequant_blk16_ps_store_bf16(uint2 raw, uint s_byte, float gs, device uint4* dp) {
    if (__builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)) {
        dp[0] = uint4(0x7FC07FC0u); dp[1] = uint4(0x7FC07FC0u); return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * (NV_FOLD * gs);
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const uint v = w2[i];
        const float2 c0 = float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12))) * sf;
        const float2 c1 = float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8))) * sf;
        const float2 c2 = float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4))) * sf;
        const float2 c3 = float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)))       * sf;
        o[4 * i + 0] = pack_bf16_rhu2(c0.x, c1.x);
        o[4 * i + 1] = pack_bf16_rhu2(c2.x, c3.x);
        o[4 * i + 2] = pack_bf16_rhu2(c0.y, c1.y);
        o[4 * i + 3] = pack_bf16_rhu2(c2.y, c3.y);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

struct NaxDqNvPsParams {
    uint  nrows;
    uint  K;
    uint  flags; // bit0=per_row_amax, bit1=a8, bit2=a16, bit3=s_a2
    float outer_denom;
};

// Flat-GID 1-thread-per-2-blk16 (matches `nax_dequant_nvfp4_to_bf16` 864/2442 TGs, full DRAM saturation!)
kernel void nax_dequant_nvfp4_ps_to_bf16(device const uchar*      W     [[buffer(0)]],
                                         device const uchar*      S     [[buffer(1)]],
                                         device const float*      amax  [[buffer(2)]],
                                         device uint4*            W_out [[buffer(3)]],
                                         constant NaxDqNvPsParams& p    [[buffer(4)]],
                                         uint gid [[thread_position_in_grid]]) {
    const uint k_b16 = p.K >> 4;
    const uint nblk16 = p.nrows * k_b16;
    const uint b0 = gid * 2u;
    if (b0 >= nblk16) return;
    const uint r0 = ((p.flags & 1u) != 0u) ? (b0 / k_b16) : 0u;
    const float gs0 = nv_global_scale(amax[r0], p.outer_denom);
    if (b0 + 1u < nblk16) {
        device const uchar* wp = W + ulong(b0) * 8ul;
        uint4 raw4;
        if ((p.flags & 4u) != 0u) raw4 = *(device const uint4*)wp;
        else if ((p.flags & 2u) != 0u) { const uint2 a = *(device const uint2*)wp, b = *(device const uint2*)(wp + 8u); raw4 = uint4(a.x, a.y, b.x, b.y); }
        else { const uint2 a = uint2(*(device const packed_uint2*)wp), b = uint2(*(device const packed_uint2*)(wp + 8u)); raw4 = uint4(a.x, a.y, b.x, b.y); }
        const uint sc2 = ((p.flags & 8u) != 0u) ? uint(*(device const ushort*)(S + b0)) : (uint(S[b0]) | (uint(S[b0 + 1u]) << 8));
        const float gs1 = ((p.flags & 1u) != 0u && (k_b16 & 1u) != 0u) ? nv_global_scale(amax[(b0 + 1u) / k_b16], p.outer_denom) : gs0;
        device uint4* dp = W_out + ulong(b0) * 2ul;
        nv_dequant_blk16_ps_store_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, gs0, dp);
        nv_dequant_blk16_ps_store_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    gs1, dp + 2ul);
    } else {
        device const uchar* wp = W + ulong(b0) * 8ul;
        const uint2 raw = ((p.flags & 2u) != 0u) ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
        nv_dequant_blk16_ps_store_bf16(raw, uint(S[b0]), gs0, W_out + ulong(b0) * 2ul);
    }
}

// 0-B TG-SRAM, 0-barrier pure `cb[i] = bfloat(ct[i])` `128x128` & `64x128` BF16 NAX!
template <int BM, int BN, int NSG>
static inline void nax_dq_tile_run_ps(device const ushort* A_raw,
                                      device const ushort* W_raw,
                                      device ushort*       C_raw,
                                      uint M, uint seg_N, uint K,
                                      uint wrow_off, uint m0, uint n0) {
    if (m0 >= M || n0 >= seg_N) return;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(const_cast<device bfloat*>((device const bfloat*)A_raw), dextents<int, 2>(int(K), int(M)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(const_cast<device bfloat*>((device const bfloat*)W_raw) + ulong(wrow_off) * K, dextents<int, 2>(int(K), int(seg_N)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tC((device bfloat*)C_raw, dextents<int, 2>(int(seg_N), int(M)));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    if (m0 + uint(BM) <= M && n0 + uint(BN) <= seg_N) {
        auto sA = tA.template slice<dynamic_extent, BM>(0, int(m0));
        auto sW = tW.template slice<dynamic_extent, BN>(0, int(n0));
        auto sC = tC.template slice<BN, BM>(int(n0), int(m0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        auto cb = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i]);
        cb.store(sC);
    } else {
        auto sA = tA.slice(0, int(m0));
        auto sW = tW.slice(0, int(n0));
        auto sC = tC.slice(int(n0), int(m0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        auto cb = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i]);
        cb.store(sC);
    }
}

kernel void nax_gemm_dq_bf_64x128_ps(device const ushort*    W_dq [[buffer(0)]],
                                     device const ushort*    X    [[buffer(1)]],
                                     device ushort*          Y    [[buffer(2)]],
                                     constant NaxGemmParams& p    [[buffer(3)]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, 64u, 128u, p.swz_log);
    nax_dq_tile_run_ps<64, 128, 4>(X, W_dq, Y, p.m, p.n, p.k, 0u, stg.y * 64u, stg.x * 128u);
}

#define DEFINE_NAX_INPROJ_UNI_DQ_PS(NAME, BM, BN, NSG)                                           \
kernel void NAME(device const ushort*      W_dq     [[buffer(0)]],                               \
                 device const ushort*      x_q      [[buffer(1)]],                               \
                 device const ushort*      x_k      [[buffer(2)]],                               \
                 device const ushort*      x_v      [[buffer(3)]],                               \
                 device ushort*            out_q    [[buffer(4)]],                               \
                 device ushort*            out_r    [[buffer(5)]],                               \
                 device ushort*            out_gate [[buffer(6)]],                               \
                 device ushort*            out_sink [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 device ushort*            out_kt   [[buffer(10)]],                              \
                 device ushort*            out_vt   [[buffer(11)]],                              \
                 constant NaxInProjParams& p        [[buffer(12)]],                              \
                 uint2 tg [[threadgroup_position_in_grid]]) {                                    \
    constexpr uint T_Q = 3072u / uint(BN);                                                       \
    constexpr uint T_R = T_Q + (384u + uint(BN) - 1u) / uint(BN);                                \
    constexpr uint T_G = T_R + 3072u / uint(BN);                                                 \
    constexpr uint T_S = T_G + 1u;                                                               \
    constexpr uint T_K = T_S + 1024u / uint(BN);                                                 \
    constexpr uint T_V = T_K + 1024u / uint(BN);                                                 \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? (T_V + 2u) : T_V;                                             \
    const uint swz     = (p.pad[1] != 0u) ? (p.pad[1] & 7u) : ((p.m >= 256u) ? 3u : 0u);         \
    const uint2 stg    = nax_swizzle_tile(tg, p.m, max_tx * uint(BN), uint(BM), uint(BN), swz);  \
    const uint m0      = stg.y * uint(BM);                                                       \
    if (stg.x >= max_tx || m0 >= p.m) return;                                                    \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (stg.x < T_Q)      { wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; Y_sel = out_q; }    \
    else if (stg.x < T_R) { wrow_off = 3072u; seg_n = 384u;  local_tx = stg.x - T_Q; X_sel = x_q; Y_sel = out_r; }    \
    else if (stg.x < T_G) { wrow_off = 3456u; seg_n = 3072u; local_tx = stg.x - T_R; X_sel = x_q; Y_sel = out_gate; } \
    else if (stg.x < T_S) { wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; Y_sel = out_sink; } \
    else if (stg.x < T_K) { wrow_off = 6552u; seg_n = 1024u; local_tx = stg.x - T_S; X_sel = x_k; Y_sel = out_k; }    \
    else if (stg.x < T_V) { wrow_off = 7576u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; Y_sel = out_v; }    \
    else if (is_full && stg.x == T_V) { wrow_off = 8600u; seg_n = 32u; local_tx = 0u; X_sel = x_k; Y_sel = out_kt; }  \
    else                  { wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; Y_sel = out_vt; }   \
    nax_dq_tile_run_ps<BM, BN, NSG>(X_sel, W_dq + ulong(wrow_off) * p.k, Y_sel, p.m, seg_n, p.k, 0u, m0, local_tx * uint(BN));\
}

DEFINE_NAX_INPROJ_UNI_DQ_PS(nax_inproj_uni_dq_bf_64x128_ps, 64, 128, 4)

// v0.15.0 Target 2: NVFP4 Batch `V015Sb8L4` (`V013R6Sb8Adp` w/ `REG_CUT=4`)
DEFINE_NAX_NV_MOE_SB8(nax_nv_moe_gu_v015_sb8_l4, nax_nv_moe_dn_v015_sb8_l4, 4u)

// ============================================================================
// 15. v0.16.0 Wave 1: Lossless P12 B=16 (`32/32 SGs/core` SB4 Swz + Hoisted Escape),
//     Fused Split B=16 NVFP4/FP8 `in_proj` (`106d -> 48d`), & Prefill Dense Ps / Half
// ============================================================================
template <typename T>
inline void nax_load_b16x16_swz64_t(const threadgroup T* base,
                                    uint k_off,
                                    short2 sc,
                                    thread vec<T, 8>& B0,
                                    thread vec<T, 8>& B1) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const uint swz = (r0 & 7u) << 3;
    const uint c0  = (k_off + cx) ^ swz;
    const vec<T, 4> b00 = *(const threadgroup vec<T, 4>*)(base + r0 * 64u + c0);
    const vec<T, 4> b01 = *(const threadgroup vec<T, 4>*)(base + r1 * 64u + c0);
    const vec<T, 4> b10 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * 64u + c0);
    const vec<T, 4> b11 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * 64u + c0);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[j] = b00[j]; B0[4 + j] = b01[j];
        B1[j] = b10[j]; B1[4 + j] = b11[j];
    }
}

// Single-row hoisted-escape P12 decoder for 2 contiguous chunks (16 BF16 elements per thread)
struct P12SingleRow {
    device const uint2* planeA;
    device const uint*  planeB;
    device const uint*  side;
    uint                bb;
    uint                ns;
    uint                esc_pos;
    uint                next_esc;
    bool                ok;
    bool                a16;
};

static inline P12SingleRow nax_p12_init1(device const uchar* W,
                                         device const uint*  aux,
                                         uint total_W_rows, uint seg_N, uint K,
                                         uint wrow_off, uint n0, uint br) {
    P12SingleRow r;
    const uint k8 = K >> 3;
    r.ok = (n0 + br) < seg_N;
    r.esc_pos = 0u;
    r.next_esc = 0xFFFFFFFFu;
    r.a16 = false;
    if (r.ok) {
        const P12Row pr = p12_row(W, aux, total_W_rows, wrow_off + n0 + br, k8);
        r.planeA = pr.planeA;
        r.planeB = pr.planeB;
        r.side   = pr.side;
        r.bb     = pr.bb;
        r.ns     = pr.ns;
        r.a16    = ((ulong(pr.planeA) & 15ul) == 0ul) && ((ulong(pr.planeB) & 7ul) == 0ul);
        if (r.ns != 0u) r.next_esc = r.side[0];
    } else {
        r.planeA = nullptr; r.planeB = nullptr; r.side = nullptr;
        r.bb = 0u; r.ns = 0u;
    }
    return r;
}

static inline void nax_p12_fetch_2chk(const thread P12SingleRow& r, uint c0,
                                      thread uint4& a4, thread uint2& b2) {
    if (!r.ok) return;
    if (r.a16) {
        a4 = ((device const uint4*)r.planeA)[c0 >> 1];
        b2 = ((device const uint2*)r.planeB)[c0 >> 1];
    } else {
        const uint2 a0 = r.planeA[c0];
        const uint2 a1 = r.planeA[c0 + 1u];
        a4 = uint4(a0.x, a0.y, a1.x, a1.y);
        b2 = uint2(r.planeB[c0], r.planeB[c0 + 1u]);
    }
}

static inline void nax_p12_decode_2chk(thread P12SingleRow& r, uint c0, uint k_hi,
                                       uint4 a4, uint2 b2,
                                       threadgroup bfloat* dp0, threadgroup bfloat* dp1) {
    if (!r.ok) {
        *(threadgroup uint4*)dp0 = uint4(0u);
        *(threadgroup uint4*)dp1 = uint4(0u);
        return;
    }
    const uint bb = r.bb;
    const uint q3_0 = ((a4.x >> 11) & 0x000F000Fu)
                    | ((a4.y >>  7) & 0x00F000F0u)
                    | ((b2.x >>  3) & 0x07000700u)
                    | ((b2.x <<  1) & 0x80008000u);
    uint4 v0 = uint4((a4.x & 0x87FF87FFu) + bb,
                     (a4.y & 0x87FF87FFu) + bb,
                     (b2.x & 0x87FF87FFu) + bb,
                     q3_0 + bb);
    const uint q3_1 = ((a4.z >> 11) & 0x000F000Fu)
                    | ((a4.w >>  7) & 0x00F000F0u)
                    | ((b2.y >>  3) & 0x07000700u)
                    | ((b2.y <<  1) & 0x80008000u);
    uint4 v1 = uint4((a4.z & 0x87FF87FFu) + bb,
                     (a4.w & 0x87FF87FFu) + bb,
                     (b2.y & 0x87FF87FFu) + bb,
                     q3_1 + bb);
    if (__builtin_expect((r.next_esc >> 16) < k_hi, 0)) {
        uint ep = r.esc_pos;
        uint ne = r.next_esc;
        while ((ne >> 16) < k_hi) {
            const uint col = ne >> 16;
            const uint chk = col >> 3;
            if (chk == c0) {
                const uint j  = (col >> 1) & 3u;
                const uint sh = (col & 1u) * 16u;
                v0[j] = (v0[j] & ~(0xFFFFu << sh)) | ((ne & 0xFFFFu) << sh);
            } else if (chk == c0 + 1u) {
                const uint j  = (col >> 1) & 3u;
                const uint sh = (col & 1u) * 16u;
                v1[j] = (v1[j] & ~(0xFFFFu << sh)) | ((ne & 0xFFFFu) << sh);
            }
            ++ep;
            ne = (ep < r.ns) ? r.side[ep] : 0xFFFFFFFFu;
        }
        r.esc_pos  = ep;
        r.next_esc = ne;
    }
    *(threadgroup uint4*)dp0 = v0;
    *(threadgroup uint4*)dp1 = v1;
}

// 15a. Lossless P12 4-SG `BN=32, BK=64` 4 KiB SB XOR-swizzled (`32/32 SGs/core`!)
//      Adaptive 4K (<=16), 2M x 2K (17..32), 4M (33..64) -> zero idle SGs & zero bank conflicts!
template <typename OutT>
inline void nax_dense_p12_v016_sb4_k64_tile(device const ushort* X,
                                            device const uchar*  W,
                                            device const uint*   p12_aux,
                                            device OutT*         Y,
                                            threadgroup bfloat*  Ws, // exact 4,096 B (`32 * 64` bf16)
                                            uint M, uint seg_N, uint K, uint total_W_rows,
                                            uint wrow_off, uint m0, uint n0,
                                            uint tid, uint sg, uint lane) {
    constexpr uint BK = 64u, LD = 64u;
    const uint tile_rows = min(64u, M - m0);
    const short2 sc      = nax_frag16_coord(lane);
    const uint br        = tid >> 2;
    const uint qk        = tid & 3u;
    const uint swz       = (br & 7u) << 3;
    const uint bo0       = br * LD + ((qk * 16u + 0u) ^ swz);
    const uint bo1       = br * LD + ((qk * 16u + 8u) ^ swz);
    P12SingleRow p12r    = nax_p12_init1(W, p12_aux, total_W_rows, seg_N, K, wrow_off, n0, br);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    uint4 a_c = uint4(0u), a_n = uint4(0u);
    uint2 b_c = uint2(0u), b_n = uint2(0u);
    nax_p12_fetch_2chk(p12r, qk * 2u, a_c, b_c);

    if (tile_rows <= 16u) {
        const uint k_off  = sg * 16u;
        const ulong x_off0 = ulong(m0 + min(uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        const ulong x_off1 = ulong(m0 + min(8u + uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f);
        vec<float, 8> D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const uint c0 = kb * 8u + qk * 2u;
            nax_p12_decode_2chk(p12r, c0, (kb + 1u) * BK, a_c, b_c, Ws + bo0, Ws + bo1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 8u + qk * 2u, a_n, b_n);

            vec<bfloat, 8> B0, B1;
            nax_load_b16x16_swz64_t<bfloat>(Ws, k_off, sc, B0, B1);
            const uint k_base = kb * BK;
            const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(x_bf + x_off0 + k_base);
            const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(x_bf + x_off1 + k_base);
            vec<bfloat, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
            nax_mma_bf16_16x32x16(D0, D1, A, B0, B1);

            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); a_c = a_n; b_c = b_n; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if (sg >= 2u) {
            const uint roff = ((sg - 2u) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u) {
            const uint roff = (sg * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_p12_store_16x32<OutT>(Y, seg_N, m0, n0, tile_rows, sc, D0, D1);
        }
        return;
    }

    if (tile_rows <= 32u) {
        const uint sg_m      = sg >> 1;
        const uint sg_k      = sg & 1u;
        const uint sr        = sg_m * 16u;
        const uint k_off     = sg_k * 32u;
        const bool active_sg = (sr < tile_rows);
        const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
        const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f);
        vec<float, 8> D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const uint c0 = kb * 8u + qk * 2u;
            nax_p12_decode_2chk(p12r, c0, (kb + 1u) * BK, a_c, b_c, Ws + bo0, Ws + bo1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 8u + qk * 2u, a_n, b_n);

            if (active_sg) {
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<bfloat>(Ws, k_off, sc, B0, B1);
                const uint k_base = kb * BK;
                const device bfloat* xp0 = x_bf + x_off0 + k_base;
                const device bfloat* xp1 = x_bf + x_off1 + k_base;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); a_c = a_n; b_c = b_n; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if (sg_k == 1u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
        }
        return;
    }

    const uint sr        = sg * 16u;
    const bool active_sg = (sr < tile_rows);
    const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
    const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x);
    const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x);
    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);
    for (uint kb = 0u; kb < n_steps; ++kb) {
        const uint c0 = kb * 8u + qk * 2u;
        nax_p12_decode_2chk(p12r, c0, (kb + 1u) * BK, a_c, b_c, Ws + bo0, Ws + bo1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool more = (kb + 1u < n_steps);
        if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 8u + qk * 2u, a_n, b_n);

        if (active_sg) {
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint k_off = kh * 32u;
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<bfloat>(Ws, k_off, sc, B0, B1);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + k_off;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + k_off;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
        }
        if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); a_c = a_n; b_c = b_n; }
    }
    if (active_sg) nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
}

// 15b. Lossless P12 4-SG `BN=32, BK=64` 8 KiB DB XOR-swz64 (1 barrier/step + ALU/NAX overlap!)
template <typename OutT>
inline void nax_dense_p12_v016_db8_k64_tile(device const ushort* X,
                                            device const uchar*  W,
                                            device const uint*   p12_aux,
                                            device OutT*         Y,
                                            threadgroup bfloat*  Ws, // exact 8,192 B (`2 * 32 * 64` bf16)
                                            uint M, uint seg_N, uint K, uint total_W_rows,
                                            uint wrow_off, uint m0, uint n0,
                                            uint tid, uint sg, uint lane) {
    constexpr uint BK = 64u, LD = 64u, B_STRIDE = 32u * LD;
    const uint tile_rows = min(64u, M - m0);
    const short2 sc      = nax_frag16_coord(lane);
    const uint br        = tid >> 2;
    const uint qk        = tid & 3u;
    const uint swz       = (br & 7u) << 3;
    const uint bo0       = br * LD + ((qk * 16u + 0u) ^ swz);
    const uint bo1       = br * LD + ((qk * 16u + 8u) ^ swz);
    P12SingleRow p12r    = nax_p12_init1(W, p12_aux, total_W_rows, seg_N, K, wrow_off, n0, br);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    uint4 a_c = uint4(0u), a_n = uint4(0u);
    uint2 b_c = uint2(0u), b_n = uint2(0u);
    nax_p12_fetch_2chk(p12r, qk * 2u, a_c, b_c);
    nax_p12_decode_2chk(p12r, qk * 2u, BK, a_c, b_c, Ws + bo0, Ws + bo1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_rows <= 16u) {
        const uint k_off  = sg * 16u;
        const ulong x_off0 = ulong(m0 + min(uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        const ulong x_off1 = ulong(m0 + min(8u + uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f);
        vec<float, 8> D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 8u + qk * 2u, a_n, b_n);
            vec<bfloat, 8> B0, B1;
            nax_load_b16x16_swz64_t<bfloat>(Ws + (kb & 1u) * B_STRIDE, k_off, sc, B0, B1);
            const uint k_base = kb * BK;
            const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(x_bf + x_off0 + k_base);
            const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(x_bf + x_off1 + k_base);
            vec<bfloat, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
            nax_mma_bf16_16x32x16(D0, D1, A, B0, B1);
            if (more) {
                threadgroup bfloat* wn = Ws + ((kb + 1u) & 1u) * B_STRIDE;
                nax_p12_decode_2chk(p12r, (kb + 1u) * 8u + qk * 2u, (kb + 2u) * BK, a_n, b_n, wn + bo0, wn + bo1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if (sg >= 2u) {
            const uint roff = ((sg - 2u) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u) {
            const uint roff = (sg * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_p12_store_16x32<OutT>(Y, seg_N, m0, n0, tile_rows, sc, D0, D1);
        }
        return;
    }

    if (tile_rows <= 32u) {
        const uint sg_m      = sg >> 1;
        const uint sg_k      = sg & 1u;
        const uint sr        = sg_m * 16u;
        const uint k_off     = sg_k * 32u;
        const bool active_sg = (sr < tile_rows);
        const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
        const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f);
        vec<float, 8> D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 8u + qk * 2u, a_n, b_n);
            if (active_sg) {
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32_swz64_t<bfloat>(Ws + (kb & 1u) * B_STRIDE, k_off, sc, B0, B1);
                const uint k_base = kb * BK;
                const device bfloat* xp0 = x_bf + x_off0 + k_base;
                const device bfloat* xp1 = x_bf + x_off1 + k_base;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
            if (more) {
                threadgroup bfloat* wn = Ws + ((kb + 1u) & 1u) * B_STRIDE;
                nax_p12_decode_2chk(p12r, (kb + 1u) * 8u + qk * 2u, (kb + 2u) * BK, a_n, b_n, wn + bo0, wn + bo1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if (sg_k == 1u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
        }
        return;
    }

    const uint sr        = sg * 16u;
    const bool active_sg = (sr < tile_rows);
    const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
    const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x);
    const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x);
    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);
    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 8u + qk * 2u, a_n, b_n);
        const threadgroup bfloat* wb = Ws + (kb & 1u) * B_STRIDE;
        const uint k_base = kb * BK;
        if (active_sg) {
            vec<bfloat, 8> B0[2], B1[2];
            nax_load_b16x32_swz64_t<bfloat>(wb, 0u, sc, B0, B1);
            const device bfloat* xp0 = x_bf + x_off0 + k_base;
            const device bfloat* xp1 = x_bf + x_off1 + k_base;
            const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
            const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
            const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
            const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
            vec<bfloat, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
            nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
            nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
        }
        if (more) {
            threadgroup bfloat* wn = Ws + ((kb + 1u) & 1u) * B_STRIDE;
            nax_p12_decode_2chk(p12r, (kb + 1u) * 8u + qk * 2u, (kb + 2u) * BK, a_n, b_n, wn + bo0, wn + bo1);
        }
        if (active_sg) {
            vec<bfloat, 8> B0[2], B1[2];
            nax_load_b16x32_swz64_t<bfloat>(wb, 32u, sc, B0, B1);
            const device bfloat* xp0 = x_bf + x_off0 + k_base + 32u;
            const device bfloat* xp1 = x_bf + x_off1 + k_base + 32u;
            const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
            const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
            const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
            const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
            vec<bfloat, 8> A0, A1;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
            nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
            nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
        }
        if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_sg) nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
}

// 15b2. Lossless P12 8-SG `BN=32, BK=128` 8 KiB SB XOR-swz128 (`32/32 SGs/core`, 128 B full cache lines!)
template <typename T>
inline void nax_load_b16x16_swz128_t(const threadgroup T* base,
                                     uint k_off,
                                     short2 sc,
                                     thread vec<T, 8>& B0,
                                     thread vec<T, 8>& B1) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const uint swz = (r0 & 7u) << 3;
    const uint c0  = (k_off + cx) ^ swz;
    const vec<T, 4> b00 = *(const threadgroup vec<T, 4>*)(base + r0 * 128u + c0);
    const vec<T, 4> b01 = *(const threadgroup vec<T, 4>*)(base + r1 * 128u + c0);
    const vec<T, 4> b10 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * 128u + c0);
    const vec<T, 4> b11 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * 128u + c0);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[j] = b00[j]; B0[4 + j] = b01[j];
        B1[j] = b10[j]; B1[4 + j] = b11[j];
    }
}

template <typename OutT>
inline void nax_dense_p12_v016_sb8_k128_tile(device const ushort* X,
                                             device const uchar*  W,
                                             device const uint*   p12_aux,
                                             device OutT*         Y,
                                             threadgroup bfloat*  Ws, // exact 8,192 B (`32 * 128` bf16)
                                             uint M, uint seg_N, uint K, uint total_W_rows,
                                             uint wrow_off, uint m0, uint n0,
                                             uint tid, uint sg, uint lane) {
    constexpr uint BK = 128u, LD = 128u;
    const uint tile_rows = min(64u, M - m0);
    const short2 sc      = nax_frag16_coord(lane);
    const uint br        = tid >> 3;
    const uint qk        = tid & 7u;
    const uint swz       = (br & 7u) << 3;
    const uint bo0       = br * LD + ((qk * 16u + 0u) ^ swz);
    const uint bo1       = br * LD + ((qk * 16u + 8u) ^ swz);
    P12SingleRow p12r    = nax_p12_init1(W, p12_aux, total_W_rows, seg_N, K, wrow_off, n0, br);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    uint4 a_c = uint4(0u), a_n = uint4(0u);
    uint2 b_c = uint2(0u), b_n = uint2(0u);
    nax_p12_fetch_2chk(p12r, qk * 2u, a_c, b_c);

    if (tile_rows <= 16u) {
        const uint k_off   = sg * 16u;
        const ulong x_off0 = ulong(m0 + min(uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        const ulong x_off1 = ulong(m0 + min(8u + uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f);
        vec<float, 8> D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            nax_p12_decode_2chk(p12r, kb * 16u + qk * 2u, (kb + 1u) * BK, a_c, b_c, Ws + bo0, Ws + bo1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 16u + qk * 2u, a_n, b_n);
            vec<bfloat, 8> B0, B1;
            nax_load_b16x16_swz128_t<bfloat>(Ws, k_off, sc, B0, B1);
            const uint k_base = kb * BK;
            const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(x_bf + x_off0 + k_base);
            const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(x_bf + x_off1 + k_base);
            vec<bfloat, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
            nax_mma_bf16_16x32x16(D0, D1, A, B0, B1);
            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); a_c = a_n; b_c = b_n; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if (sg >= 4u) {
            const uint roff = ((sg - 4u) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4u) {
            const uint roff = (sg * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2u && sg < 4u) {
            const uint roff = ((sg - 2u) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u) {
            const uint roff = (sg * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_p12_store_16x32<OutT>(Y, seg_N, m0, n0, tile_rows, sc, D0, D1);
        }
        return;
    }

    if (tile_rows <= 32u) {
        const uint sg_m      = sg >> 2;
        const uint sg_k      = sg & 3u;
        const uint sr        = sg_m * 16u;
        const uint k_off     = sg_k * 32u;
        const bool active_sg = (sr < tile_rows);
        const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
        const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f);
        vec<float, 8> D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            nax_p12_decode_2chk(p12r, kb * 16u + qk * 2u, (kb + 1u) * BK, a_c, b_c, Ws + bo0, Ws + bo1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 16u + qk * 2u, a_n, b_n);
            if (active_sg) {
                vec<bfloat, 8> B00, B10, B01, B11;
                nax_load_b16x16_swz128_t<bfloat>(Ws, k_off,       sc, B00, B10);
                nax_load_b16x16_swz128_t<bfloat>(Ws, k_off + 16u, sc, B01, B11);
                const uint k_base = kb * BK;
                const device bfloat* xp0 = x_bf + x_off0 + k_base;
                const device bfloat* xp1 = x_bf + x_off1 + k_base;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
                nax_mma_bf16_16x32x16(D0, D1, A0, B00, B10);
                nax_mma_bf16_16x32x16(D0, D1, A1, B01, B11);
            }
            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); a_c = a_n; b_c = b_n; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if (sg_k >= 2u && active_sg) {
            const uint roff = ((sg_m * 2u + (sg_k - 2u)) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k < 2u && active_sg) {
            const uint roff = ((sg_m * 2u + sg_k) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 1u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
        }
        return;
    }

    const uint sg_m      = sg >> 1;
    const uint sg_k      = sg & 1u;
    const uint sr        = sg_m * 16u;
    const uint k_off     = sg_k * 64u;
    const bool active_sg = (sr < tile_rows);
    const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
    const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
    const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);
    for (uint kb = 0u; kb < n_steps; ++kb) {
        nax_p12_decode_2chk(p12r, kb * 16u + qk * 2u, (kb + 1u) * BK, a_c, b_c, Ws + bo0, Ws + bo1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool more = (kb + 1u < n_steps);
        if (more) nax_p12_fetch_2chk(p12r, (kb + 1u) * 16u + qk * 2u, a_n, b_n);
        if (active_sg) {
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint ko = k_off + kh * 32u;
                vec<bfloat, 8> B00, B10, B01, B11;
                nax_load_b16x16_swz128_t<bfloat>(Ws, ko,       sc, B00, B10);
                nax_load_b16x16_swz128_t<bfloat>(Ws, ko + 16u, sc, B01, B11);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + kh * 32u;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + kh * 32u;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
                nax_mma_bf16_16x32x16(D0, D1, A0, B00, B10);
                nax_mma_bf16_16x32x16(D0, D1, A1, B01, B11);
            }
        }
        if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); a_c = a_n; b_c = b_n; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = (threadgroup float*)Ws;
    if (sg_k == 1u && active_sg) {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k == 0u && active_sg) {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        nax_p12_store_16x32<OutT>(Y, seg_N, m0 + sr, n0, sg_rows, sc, D0, D1);
    }
}

#define DEFINE_NAX_P12_V016(NAME, TILE_FN, WS_LEN, OUT_T)                                        \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)amax_s; (void)G;                                                                       \
    alignas(16) threadgroup bfloat Ws[WS_LEN];                                                   \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, 64u, 32u, p.swz_log);                       \
    const uint m0 = stg.y * 64u, n0 = stg.x * 32u;                                               \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    TILE_FN<OUT_T>(X, W, (device const uint*)S_b, Y, Ws,                                         \
                   p.m, p.n, p.k, p.n, 0u, m0, n0, tid, sg, lane);                               \
}

DEFINE_NAX_P12_V016(nax_gemm_p12_bf16_v016_sb4_k64,  nax_dense_p12_v016_sb4_k64_tile,  2048u, ushort)
DEFINE_NAX_P12_V016(nax_gemm_p12_f32_v016_sb4_k64,   nax_dense_p12_v016_sb4_k64_tile,  2048u, float)
DEFINE_NAX_P12_V016(nax_gemm_p12_bf16_v016_db8_k64,  nax_dense_p12_v016_db8_k64_tile,  4096u, ushort)
DEFINE_NAX_P12_V016(nax_gemm_p12_bf16_v016_sb8_k128, nax_dense_p12_v016_sb8_k128_tile, 4096u, ushort)
DEFINE_NAX_P12_V016(nax_gemm_p12_f32_v016_sb8_k128,  nax_dense_p12_v016_sb8_k128_tile, 4096u, float)

#define DEFINE_NAX_INPROJ_UNI_P12_V016(NAME, TILE_FN, WS_LEN)                                    \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       scales   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_r    [[buffer(7)]],                               \
                 device ushort*            out_gate [[buffer(8)]],                               \
                 device ushort*            out_sink [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 device ushort*            out_kt   [[buffer(12)]],                              \
                 device ushort*            out_vt   [[buffer(13)]],                              \
                 constant NaxInProjParams& p        [[buffer(14)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)scales;                                                                                \
    alignas(16) threadgroup bfloat Ws[WS_LEN];                                                   \
    constexpr uint T_Q = 96u, T_R = 108u, T_G = 204u, T_S = 205u, T_K = 237u, T_V = 269u;        \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? 271u : 269u;                                                  \
    const uint2 stg = nax_swizzle_tile(tg, p.m, max_tx * 32u, 64u, 32u, p.pad[1]);               \
    const uint m0   = stg.y * 64u;                                                               \
    if (stg.x >= max_tx || m0 >= p.m) return;                                                    \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (stg.x < T_Q) {                                                                           \
        wrow_off = 0u;    seg_n = 3072u; local_tx = stg.x;       X_sel = x_q; Y_sel = out_q;     \
    } else if (stg.x < T_R) {                                                                    \
        wrow_off = 3072u; seg_n = 384u;  local_tx = stg.x - T_Q; X_sel = x_q; Y_sel = out_r;     \
    } else if (stg.x < T_G) {                                                                    \
        wrow_off = 3456u; seg_n = 3072u; local_tx = stg.x - T_R; X_sel = x_q; Y_sel = out_gate;  \
    } else if (stg.x < T_S) {                                                                    \
        wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; Y_sel = out_sink;  \
    } else if (stg.x < T_K) {                                                                    \
        wrow_off = 6552u; seg_n = 1024u; local_tx = stg.x - T_S; X_sel = x_k; Y_sel = out_k;     \
    } else if (stg.x < T_V) {                                                                    \
        wrow_off = 7576u; seg_n = 1024u; local_tx = stg.x - T_K; X_sel = x_v; Y_sel = out_v;     \
    } else if (is_full && stg.x == T_V) {                                                        \
        wrow_off = 8600u; seg_n = 32u;   local_tx = 0u;          X_sel = x_k; Y_sel = out_kt;    \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; Y_sel = out_vt;    \
    }                                                                                            \
    TILE_FN<ushort>(X_sel, W, (device const uint*)S_b, Y_sel, Ws,                                \
                    p.m, seg_n, p.k, p.total_out_rows, wrow_off, m0, local_tx * 32u,             \
                    tid, sg, lane);                                                              \
}

DEFINE_NAX_INPROJ_UNI_P12_V016(nax_inproj_uni_p12_v016_sb4_k64,  nax_dense_p12_v016_sb4_k64_tile,  2048u)
DEFINE_NAX_INPROJ_UNI_P12_V016(nax_inproj_uni_p12_v016_db8_k64,  nax_dense_p12_v016_db8_k64_tile,  4096u)
DEFINE_NAX_INPROJ_UNI_P12_V016(nax_inproj_uni_p12_v016_sb8_k128, nax_dense_p12_v016_sb8_k128_tile, 4096u)

// ============================================================================
// 16. v0.17.0 Lane 1 Cold-Layer Winners:
//     - 8-SG `8 KiB SB` (`32/32 SGs/core`) XOR-swz128 FP8 & NVFP4 `B=16` Dense
//     - Single-Pass `grid_y=1` Hardware `half x fp8_e4m3` (`32x32` / `48x32w3`)
// ============================================================================
// 16a. High-Occupancy `32/32 SGs/core` XOR-Swizzled FP8 & NVFP4 `B=16` Dense `SB8K128`
static inline void fp8_decode_block16_to_bf16_split(uint4 v, threadgroup bfloat* dp0, threadgroup bfloat* dp1) {
    const uint nm = fp8_word_nan_mask(v.x) | fp8_word_nan_mask(v.y)
                  | fp8_word_nan_mask(v.z) | fp8_word_nan_mask(v.w);
    if (__builtin_expect((nm & 0x80808080u) != 0u, 0)) {
        *(threadgroup uint4*)dp0 = uint4(0x7FC07FC0u);
        *(threadgroup uint4*)dp1 = uint4(0x7FC07FC0u);
        return;
    }
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const float2 c0 = mx_e4m3_x2(v[i] & 0x00FF00FFu);
        const float2 c1 = mx_e4m3_x2((v[i] >> 8) & 0x00FF00FFu);
        o[2 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
        o[2 * i + 1] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
    }
    *(threadgroup uint4*)dp0 = uint4(o[0], o[1], o[2], o[3]);
    *(threadgroup uint4*)dp1 = uint4(o[4], o[5], o[6], o[7]);
}

static inline void nv_decode_block16_to_bf16_split(uint2 raw, uint s_byte, threadgroup bfloat* dp0, threadgroup bfloat* dp1) {
    if (__builtin_expect((s_byte & 0x7Fu) == 0x7Fu, 0)) {
        *(threadgroup uint4*)dp0 = uint4(0x7FC07FC0u);
        *(threadgroup uint4*)dp1 = uint4(0x7FC07FC0u);
        return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * NV_FOLD;
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const uint v = w2[i];
        const float2 c0 = float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12))) * sf;
        const float2 c1 = float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8))) * sf;
        const float2 c2 = float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4))) * sf;
        const float2 c3 = float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)))       * sf;
        o[4 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
        o[4 * i + 1] = (as_type<uint>(c2.x) >> 16) | (as_type<uint>(c3.x) & 0xFFFF0000u);
        o[4 * i + 2] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
        o[4 * i + 3] = (as_type<uint>(c2.y) >> 16) | (as_type<uint>(c3.y) & 0xFFFF0000u);
    }
    *(threadgroup uint4*)dp0 = uint4(o[0], o[1], o[2], o[3]);
    *(threadgroup uint4*)dp1 = uint4(o[4], o[5], o[6], o[7]);
}

template <uint WMODE, typename OutT>
static inline void nax_q_store_16x32(device OutT* Y, device const float* amax_s,
                                     uint seg_N, uint wrow_off, uint m0, uint n0, uint sg_rows,
                                     uint smode, uint sub_idx, float outer_denom,
                                     short2 sc, vec<float, 8> D0, vec<float, 8> D1) {
    float4 sc4[2];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint col_base = n0 + q * 16u + uint(sc.x);
        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < 4u; ++c) {
            const uint col = min(col_base + c, seg_N - 1u);
            if constexpr (WMODE == NAX_W_FP8_PERROW) {
                sc4[q][c] = amax_s[(smode != 0u) ? (wrow_off + col) : 0u] * 256.0f;
            } else {
                const uint idx = (smode == 2u) ? (wrow_off + col) : ((smode == 1u) ? sub_idx : 0u);
                sc4[q][c] = nv_global_scale(amax_s[idx], outer_denom);
            }
        }
    }
    const vec<float, 8> Dpair[2] = {D0, D1};
    _Pragma("clang loop unroll(full)")
    for (uint h = 0u; h < 2u; ++h) {
        const uint r_loc = h * 8u + uint(sc.y);
        if (r_loc < sg_rows) {
            const ulong row_base = ulong(m0 + r_loc) * seg_N;
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < 2u; ++q) {
                const uint col_base = n0 + q * 16u + uint(sc.x);
                if (col_base >= seg_N) continue;
                const ulong y_idx = row_base + col_base;
                const bool full4  = (col_base + 4u <= seg_N);
                if constexpr (is_same_v<OutT, float>) {
                    device float* yp = Y + y_idx;
                    if (full4) {
                        *(device float4*)yp = float4(
                            Dpair[q][short(h * 4u) + 0] * sc4[q].x,
                            Dpair[q][short(h * 4u) + 1] * sc4[q].y,
                            Dpair[q][short(h * 4u) + 2] * sc4[q].z,
                            Dpair[q][short(h * 4u) + 3] * sc4[q].w);
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c)
                            if (col_base + c < seg_N) yp[c] = Dpair[q][short(h * 4u) + short(c)] * sc4[q][c];
                    }
                } else {
                    device bfloat* yp = ((device bfloat*)Y) + y_idx;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c] * sc4[q][c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c)
                            if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)] * sc4[q][c]);
                    }
                }
            }
        }
    }
}

template <uint WMODE, typename OutT>
inline void nax_dense_q_v017_sb8_k128_tile(device const ushort* X,
                                           device const uchar*  W,
                                           device const uchar*  S_b,
                                           device const float*  amax_s,
                                           device OutT*         Y,
                                           threadgroup bfloat*  Ws, // 8,192 B (`32 * 128` bf16)
                                           uint M, uint seg_N, uint K,
                                           uint wrow_off, uint m0, uint n0,
                                           uint smode, uint sub_idx, float outer_denom,
                                           uint tid, uint sg, uint lane) {
    constexpr uint BK = 128u, LD = 128u;
    const uint tile_rows = min(64u, M - m0);
    const short2 sc      = nax_frag16_coord(lane);
    const uint br        = tid >> 3;
    const uint qk        = tid & 7u;
    const bool row_ok    = (n0 + br) < seg_N;
    const uint swz       = (br & 7u) << 3;
    const uint bo0       = br * LD + ((qk * 16u + 0u) ^ swz);
    const uint bo1       = br * LD + ((qk * 16u + 8u) ^ swz);
    const ulong w_row    = ulong(wrow_off + n0 + br);
    const uint n_steps   = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    device const uchar* wp_base = (WMODE == NAX_W_FP8_PERROW) ? (W + w_row * K) : (W + w_row * (K >> 1));
    device const uchar* sp_base = (WMODE == NAX_W_NVFP4) ? (S_b + w_row * (K >> 4)) : nullptr;

    auto fetch_blk = [&](uint kb, thread uint4& fp8_v, thread uint2& nv_v, thread uint& nv_s) {
        if (!row_ok) return;
        const uint col16 = kb * 8u + qk;
        if constexpr (WMODE == NAX_W_FP8_PERROW) {
            fp8_v = *(device const uint4*)(wp_base + col16 * 16u);
        } else {
            nv_v = *(device const uint2*)(wp_base + col16 * 8u);
            nv_s = uint(sp_base[col16]);
        }
    };
    auto decode_blk = [&](uint4 fp8_v, uint2 nv_v, uint nv_s) {
        if (!row_ok) {
            *(threadgroup uint4*)(Ws + bo0) = uint4(0u);
            *(threadgroup uint4*)(Ws + bo1) = uint4(0u);
            return;
        }
        if constexpr (WMODE == NAX_W_FP8_PERROW) {
            fp8_decode_block16_to_bf16_split(fp8_v, Ws + bo0, Ws + bo1);
        } else {
            nv_decode_block16_to_bf16_split(nv_v, nv_s, Ws + bo0, Ws + bo1);
        }
    };

    uint4 f_c = uint4(0u), f_n = uint4(0u);
    uint2 n_c = uint2(0u), n_n = uint2(0u);
    uint  s_c = 0u,        s_n = 0u;
    fetch_blk(0u, f_c, n_c, s_c);

    if (tile_rows <= 16u) {
        const uint k_off   = sg * 16u;
        const ulong x_off0 = ulong(m0 + min(uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        const ulong x_off1 = ulong(m0 + min(8u + uint(sc.y), tile_rows - 1u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            decode_blk(f_c, n_c, s_c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_blk(kb + 1u, f_n, n_n, s_n);
            vec<bfloat, 8> B0, B1;
            nax_load_b16x16_swz128_t<bfloat>(Ws, k_off, sc, B0, B1);
            const uint k_base = kb * BK;
            const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(x_bf + x_off0 + k_base);
            const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(x_bf + x_off1 + k_base);
            vec<bfloat, 8> A;
            _Pragma("clang loop unroll(full)")
            for (short c = 0; c < 4; ++c) { A[c] = a0[c]; A[4 + c] = a1[c]; }
            nax_mma_bf16_16x32x16(D0, D1, A, B0, B1);
            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); f_c = f_n; n_c = n_n; s_c = s_n; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if (sg >= 4u) {
            const uint roff = ((sg - 4u) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4u) {
            const uint roff = (sg * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2u && sg < 4u) {
            const uint roff = ((sg - 2u) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u) {
            const uint roff = (sg * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint roff = lane * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_q_store_16x32<WMODE, OutT>(Y, amax_s, seg_N, wrow_off, m0, n0, tile_rows, smode, sub_idx, outer_denom, sc, D0, D1);
        }
        return;
    }

    if (tile_rows <= 32u) {
        const uint sg_m      = sg >> 2;
        const uint sg_k      = sg & 3u;
        const uint sr        = sg_m * 16u;
        const uint k_off     = sg_k * 16u;
        const bool active_sg = (sr < tile_rows);
        const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
        const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
        vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
        for (uint kb = 0u; kb < n_steps; ++kb) {
            decode_blk(f_c, n_c, s_c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_blk(kb + 1u, f_n, n_n, s_n);
            if (active_sg) {
                vec<bfloat, 8> B00, B10, B01, B11;
                nax_load_b16x16_swz128_t<bfloat>(Ws, k_off,       sc, B00, B10);
                nax_load_b16x16_swz128_t<bfloat>(Ws, k_off + 64u, sc, B01, B11);
                const uint k_base = kb * BK;
                const device bfloat* xp0 = x_bf + x_off0 + k_base;
                const device bfloat* xp1 = x_bf + x_off1 + k_base;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 64u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 64u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
                nax_mma_bf16_16x32x16(D0, D1, A0, B00, B10);
                nax_mma_bf16_16x32x16(D0, D1, A1, B01, B11);
            }
            if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); f_c = f_n; n_c = n_n; s_c = s_n; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = (threadgroup float*)Ws;
        if ((sg_k & 1u) != 0u && active_sg) {
            const uint roff = ((sg_m * 2u + (sg_k >> 1)) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg_k & 1u) == 0u && active_sg) {
            const uint roff = ((sg_m * 2u + (sg_k >> 1)) * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 2u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u && active_sg) {
            const uint roff = (sg_m * 32u + lane) * 16u;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
            nax_q_store_16x32<WMODE, OutT>(Y, amax_s, seg_N, wrow_off, m0 + sr, n0, sg_rows, smode, sub_idx, outer_denom, sc, D0, D1);
        }
        return;
    }

    const uint sg_m      = sg >> 1;
    const uint sg_k      = sg & 1u;
    const uint sr        = sg_m * 16u;
    const uint k_off     = sg_k * 64u;
    const bool active_sg = (sr < tile_rows);
    const uint sg_rows   = active_sg ? min(16u, tile_rows - sr) : 0u;
    const ulong x_off0   = ulong(m0 + sr + (active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
    const ulong x_off1   = ulong(m0 + sr + (active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u)) * K + uint(sc.x) + k_off;
    vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
    for (uint kb = 0u; kb < n_steps; ++kb) {
        decode_blk(f_c, n_c, s_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_blk(kb + 1u, f_n, n_n, s_n);
        if (active_sg) {
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint ko = k_off + kh * 32u;
                vec<bfloat, 8> B00, B10, B01, B11;
                nax_load_b16x16_swz128_t<bfloat>(Ws, ko,       sc, B00, B10);
                nax_load_b16x16_swz128_t<bfloat>(Ws, ko + 16u, sc, B01, B11);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + kh * 32u;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + kh * 32u;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) { A0[c] = a00[c]; A0[4 + c] = a10[c]; A1[c] = a01[c]; A1[4 + c] = a11[c]; }
                nax_mma_bf16_16x32x16(D0, D1, A0, B00, B10);
                nax_mma_bf16_16x32x16(D0, D1, A1, B01, B11);
            }
        }
        if (more) { threadgroup_barrier(mem_flags::mem_threadgroup); f_c = f_n; n_c = n_n; s_c = s_n; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = (threadgroup float*)Ws;
    if (sg_k == 1u && active_sg) {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) { red[roff + uint(j)] = D0[j]; red[roff + 8u + uint(j)] = D1[j]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k == 0u && active_sg) {
        const uint roff = (sg_m * 32u + lane) * 16u;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) { D0[j] += red[roff + uint(j)]; D1[j] += red[roff + 8u + uint(j)]; }
        nax_q_store_16x32<WMODE, OutT>(Y, amax_s, seg_N, wrow_off, m0 + sr, n0, sg_rows, smode, sub_idx, outer_denom, sc, D0, D1);
    }
}


#define DEFINE_NAX_Q_V017(NAME, TILE_FN, BN_W, WS_LEN, WMODE, OUT_T)                             \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)G;                                                                                     \
    alignas(16) threadgroup bfloat Ws[WS_LEN];                                                   \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, 64u, uint(BN_W), p.swz_log);                \
    const uint m0 = stg.y * 64u, n0 = stg.x * uint(BN_W);                                        \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    TILE_FN<WMODE, OUT_T>(X, W, S_b, amax_s, Y, Ws,                                              \
                          p.m, p.n, p.k, 0u, m0, n0, smode, 0u, p.outer_denom, tid, sg, lane);   \
}

DEFINE_NAX_Q_V017(nax_gemm_fp8_bf16_v017_sb8_k128,      nax_dense_q_v017_sb8_k128_tile,    32, 4096u, NAX_W_FP8_PERROW, ushort)
DEFINE_NAX_Q_V017(nax_gemm_nvfp4_bf16_v017_sb8_k128,    nax_dense_q_v017_sb8_k128_tile,    32, 4096u, NAX_W_NVFP4,      ushort)

// 16b. Single-pass `grid_y=1` hardware `half x fp8_e4m3` F32 `lm_head` (`R = 33..48`, `1.21-1.25x` vs `16x64`)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t48x32w3, 48, 32, 3, float)


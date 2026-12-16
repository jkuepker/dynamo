// shaders/common/dyn_dq_gemm_nax_a8.metal — FAST (-ffast-math: "nax"/"prefill" in the names), metal4.0. Opt-in A8
// prefill route (DYNAMO_P6_A8_PREFILL=1; spec §1.6, §3.2, §3.4). Lossy (activation quantization) => FAST-only, never
// under strict_rows_exact; salted "P6A8". Prefill rows M >= 64, plus (P6R, !strict_rows_exact, DqKernels::bm16_plan;
// rollback DYNAMO_NO_P6R_BM16_OPT=1) the measured small-M verify / batched-decode cells R = 4..16 on the BM16 tiles.
//
//   dyn_dq_wht128_i8s_prefill : x~ = H_128(σ ⊙ x) (register WHT, unnormalized) per 128-block b of row m:
//                               s_x[m, b] = max|x~| / 127 (FP32; 0 => q = 0),
//                               q[m, k]   = clamp(rne(x~ / s_x), -127, 127) (int8, -128 never produced)
//   dyn_dq_gemm_nax_a8_{i8,i4}: int8_t x {int8_t, int4b_format} -> int32 per K-chunk (tilek = G <= 128 => one s_x and
//                               one s[n, g] per chunk; |acc32| <= 127 * 128 * 128 < 2^22, exact), FP32 epilogue
//                               y += (s_x[m, ⌊g·G/128⌋] · s[n, g]) · float(acc32_g), g ascending. 64 x 64 tile.
//   dyn_dq_gemm_nax_a8_bm16_{i8,i4}: P6Q 16 x 64 tile (M <= 16), same numerics (rows bitwise == the 64 x 64 rows);
//                               P6R: register-hoisted 16 x 64 epilogue (bitwise == scalar).
//   dyn_dq_gemm_nax_a8_bm16_sk_{i8,i4}: P6R split-K 16 x 64 tile (FP32 partials [S, M, N] + dyn_dq_gemv_reduce).
//   (dyn_dq_gemm_nax_a8{,_bm16,_bm16_sk}_i2 live in dyn_dq_gemm_nax_i2.metal, metal4.1. The P6Q STRICT quantizer twin
//   of the prefill kernel, dyn_dq_wht128_q8_rows, lives in dyn_dq_rot.metal.)
//
// Buffers (prefill): 0 x (BF16 | FP32 via DQ_ROT_IN_F32) | 1 sign bits | 2 q (char [rows, out_stride])
//                    3 s_x (FP32 [rows, cols/128]) | 4 DqRotParams.  Grid ceil(rows * cols / 128 / 8) x 256.
// Buffers (gemm):    0 w | 1 s | 2 q (int8 [M, x_stride]) | 3 s_x | 4 y | 5 hc_x | 6 hc_inj | 7 DqNaxParams
//                    threadgroup(0) (dq_nax_a8_tg_bytes). Grid (ceil(N/64), ceil(M/BM)) x 128.

#define DYN_DQ_NAX_CORE 1
#include "dyn_dq.h"

kernel void dyn_dq_wht128_i8s_prefill(device const void* x [[buffer(0)]], device const uint* sign_bits [[buffer(1)]],
                                      device char* q [[buffer(2)]], device float* s_x [[buffer(3)]],
                                      constant DqRotParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint nblk = p.cols / 128u;
    const uint idx = tg * 8u + sg;
    if (idx >= p.rows * nblk) {
        return;  // simdgroup-uniform
    }
    const uint r = idx / nblk;
    const uint b = idx % nblk;
    float v[4];
    dq_wht_load_rotate<128u>(v, x, (p.flags & DQ_ROT_IN_F32) != 0u, ulong(r) * ulong(p.x_stride), b * 128u,
                             p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), lane);
    const float amax = simd_max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
    const float s = amax / 127.0f;
    char o[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        o[i] = s > 0.0f ? char(clamp(rint(v[i] / s), -127.0f, 127.0f)) : char(0);
    }
    *reinterpret_cast<device char4*>(q + ulong(r) * ulong(p.out_stride) + b * 128u + 4u * lane) =
        char4(o[0], o[1], o[2], o[3]);
    if (lane == 0u) {
        s_x[ulong(r) * ulong(nblk) + b] = s;
    }
}

// P6Q (dyn_dq.h dq_nax_gemm_a8_p6q_dispatch): hoisted branch-free epilogue + 16-bit s TG table (+ s_x from device on
// 64 x 64) + compile-time KG + L2 swizzle + cooperative BF16 store; bitwise == the legacy tile. DQ_MODE_NO_P6Q_A8
// (DYNAMO_NO_P6Q_A8_NAX=1) runs the legacy tile. threadgroup(0) >= dq_nax_a8_tg_bytes(BM, KG, G).
#define DQ_NAX_A8_KERNEL(SUF, TB, BMT, VAR)                                                                         \
    kernel void dyn_dq_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],              \
                             device const char* q [[buffer(2)]], device const float* s_x [[buffer(3)]],              \
                             device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],                        \
                             device const ushort* hc_inj [[buffer(6)]], constant DqNaxParams& p [[buffer(7)]],        \
                             threadgroup float* stage [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], \
                             uint tid [[thread_index_in_threadgroup]]) {                                             \
        dq_nax_gemm_a8_p6q_dispatch<TB, BMT, VAR>(w, s, q, s_x, y, hc_x, hc_inj, p, tg, tid, stage);                \
    }

// 64 x 64: s_x read from device per chunk (issued ahead of op.run) + s table in 16-group windows (<= 2 KiB TG).
DQ_NAX_A8_KERNEL(gemm_nax_a8_i8, int8_t, 64u, DQ_A8V_W16 | DQ_A8V_SXD)
DQ_NAX_A8_KERNEL(gemm_nax_a8_i4, int4b_format, 64u, DQ_A8V_W16 | DQ_A8V_SXD)
// P6Q BM = 16 x BN = 64 small-M tile (Fast-Verify / batched decode M = 6..16; never the legacy tile): s + s_x TG tables.
// P6R: the 16 x 64 int32 layout takes the register-hoisted epilogue (dq_a8_check_hoist16; bitwise == scalar).
DQ_NAX_A8_KERNEL(gemm_nax_a8_bm16_i8, int8_t, 16u, 0u)
DQ_NAX_A8_KERNEL(gemm_nax_a8_bm16_i4, int4b_format, 16u, 0u)

// P6R split-K BM = 16 A8 tile: DqNaxParams::pad0 = S K-splits (grid.y = ceil(M/16) * S); each split writes its FP32
// partial tile to y + ks * M * y_stride (host: y = part [S, M, N], y_stride = N, DQ_MODE_OUT_F32), then
// dyn_dq_gemv_reduce (ascending splits) applies the epilogue. (K / 128) % S == 0.
#define DQ_NAX_A8_SK_KERNEL(SUF, TB)                                                                                \
    kernel void dyn_dq_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],              \
                             device const char* q [[buffer(2)]], device const float* s_x [[buffer(3)]],              \
                             device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],                        \
                             device const ushort* hc_inj [[buffer(6)]], constant DqNaxParams& p [[buffer(7)]],        \
                             threadgroup float* stage [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], \
                             uint tid [[thread_index_in_threadgroup]]) {                                             \
        dq_nax_gemm_a8_p6q_dispatch<TB, 16u, 0u, true>(w, s, q, s_x, y, hc_x, hc_inj, p, tg, tid, stage);           \
    }

DQ_NAX_A8_SK_KERNEL(gemm_nax_a8_bm16_sk_i8, int8_t)
DQ_NAX_A8_SK_KERNEL(gemm_nax_a8_bm16_sk_i4, int4b_format)

// P6R test probe (dq_a8_hoist_probe in dyn_dq.h): hoist decisions of the 64 x 64 / 16 x 64 A8 epilogues for int8 x TB.
DQ_A8_HOIST_PROBE(i8, int8_t)
DQ_A8_HOIST_PROBE(i4, int4b_format)

// P6Q test probe: the int32 destination cooperative-tensor layout of the int8 x int8 64 x 64 (BMT = 64) and 16 x 64
// (BMT = 16) tiles, 128 threads, one threadgroup. out[tid * 40 + {0..39}] for 64 x 64 =
// {dq_a8_check_hoist (0 | 1), c_lo, c_hi, rows.x..w, capacity, (row << 16 | col) of elements 0..31}; then
// out[128 * 40 + tid * 10 + {0..9}] for 16 x 64 = {capacity, valid mask, (row << 16 | col) of elements 0..7}.
[[max_total_threads_per_threadgroup(128)]]
kernel void dyn_dq_nax_a8_layout_probe(device const char* q [[buffer(0)]], device const uchar* w [[buffer(1)]],
                                       device uint* out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    using TAT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device int8_t*>(const_cast<device char*>(q)), dextents<int, 2>(128, 64),
           array<int, 2>{1, 128});
    TAT tB(reinterpret_cast<device int8_t*>(const_cast<device uchar*>(w)), dextents<int, 2>(128, 64),
           array<int, 2>{1, 128});
    {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto sA = tA.template slice<128, 64>(0, 0);
        auto sB = tB.template slice<128, 64>(0, 0);
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
        uint c_lo = 0u, c_hi = 0u;
        uint4 rows = uint4(0u);
        const bool h = dq_a8_check_hoist(ct, c_lo, c_hi, rows);
        device uint* o = out + tid * 40u;
        o[0] = h ? 1u : 0u;
        o[1] = c_lo;
        o[2] = c_hi;
        o[3] = rows.x;
        o[4] = rows.y;
        o[5] = rows.z;
        o[6] = rows.w;
        o[7] = uint(ct.get_capacity());
        for (uint16_t i = 0; i < 32u && i < ct.get_capacity(); ++i) {
            const auto c = ct.get_multidimensional_index(i);
            o[8u + i] = (uint(c[1]) << 16) | uint(c[0]);
        }
    }
    {
        constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto sA = tA.template slice<128, 16>(0, 0);
        auto sB = tB.template slice<128, 64>(0, 0);
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
        device uint* o = out + 128u * 40u + tid * 10u;
        o[0] = uint(ct.get_capacity());
        uint vm = 0u;
        for (uint16_t i = 0; i < 8u && i < ct.get_capacity(); ++i) {
            const auto c = ct.get_multidimensional_index(i);
            vm |= (ct.is_valid_element(i) ? 1u : 0u) << i;
            o[2u + i] = (uint(c[1]) << 16) | uint(c[0]);
        }
        o[1] = vm;
    }
}

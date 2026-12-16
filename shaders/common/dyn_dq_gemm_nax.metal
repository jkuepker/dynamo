// shaders/common/dyn_dq_gemm_nax.metal — FAST (-ffast-math: "nax" in the file name), metal4.0. DynamoQ prefill
// GEMM on the native NAX operands (spec §1.1 N-OP-2/4, §1.5 C1, §3.2, §3.4):
//
//   y[m, n] = Σ_{g ascending} s[n, g] · Σ_{k∈g} rA(x~[m, k]) · q[n, k]      (bfloat x {int8_t, int4b_format} -> float)
//
// Kernels: dyn_dq_gemm_nax_i8, dyn_dq_gemm_nax_i4 (int2b lives in dyn_dq_gemm_nax_i2.metal, metal4.1);
// P6P dyn_dq_gemm_nax_bm128_{i8,i4} (BM = 128 x BN = 64, 256 threads, DQ_A_BF16 only).
// B = the DynamoQ weight [N, K] consumed IN PLACE from device memory (kLayoutNaxNativePacked, NT, tilek = G) — zero
// weight threadgroup staging, zero dequant. Every bfloat x int product is exact in FP32; only the per-chunk
// K-reduction order is implementation-defined => FAST tier (prefill / batched M > 8 only, never rows-exact).
// A operand (params.amode):
//   DQ_A_BF16  : pre-rotated BF16 x~ straight from device (dyn_dq_wht128_rows with DQ_ROT_OUT_BF16) — no staging
//   DQ_A_F32   : pre-rotated FP32 x~ (dyn_dq_wht{128,256}_rows), staged as rA(x~) into threadgroup memory
//   DQ_A_FUSED : unrotated BF16 x; register WHT-128 (+σ: SIGN_BITS | seeded) fused into the A-tile staging
//                (rollback: DYNAMO_NO_P6C_DQ_FUSED_WHT=1 => standalone pre-pass + DQ_A_BF16)
// Accumulate FP32, store BF16 (default) | FP32 (DQ_MODE_OUT_F32) | Residual. No `half` anywhere => no 65504 hazard.
//
// Buffers: 0 w (uchar) | 1 s (ushort [N, K/G]) | 2 x (A source) | 3 sign bits (u32; fused + sign_mode 1)
//          4 y | 5 DqNaxParams. threadgroup(0): 64 x 128 bfloat staging (16 KiB) for DQ_A_F32 / DQ_A_FUSED.
// Grid (ceil(N/128), ceil(M/64)) x 128 threads. K % G == 0 (and K % 128 == 0 for staged A modes).

#define DYN_DQ_NAX_CORE 1
#include "dyn_dq.h"

#define DQ_NAX_BF_KERNEL(SUF, TB)                                                                                   \
    kernel void dyn_dq_gemm_nax_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],  \
                                      device const void* x [[buffer(2)]], device const uint* sign_bits [[buffer(3)]], \
                                      device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],             \
                                      device const ushort* hc_inj [[buffer(6)]],                                   \
                                      constant DqNaxParams& p [[buffer(7)]],                                       \
                                      threadgroup bfloat* stage [[threadgroup(0)]],                                \
                                      uint2 tg [[threadgroup_position_in_grid]],                                   \
                                      uint sg [[simdgroup_index_in_threadgroup]],                                  \
                                      uint lane [[thread_index_in_simdgroup]]) {                                   \
        /* no static threadgroup arrays: tg_s0 / tg_s1 are carved from `stage` (nullptr => carve) */                \
        dq_nax_gemm_bf_dispatch<TB>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane, stage, nullptr, nullptr); \
    }

DQ_NAX_BF_KERNEL(i8, int8_t)
DQ_NAX_BF_KERNEL(i4, int4b_format)

// P6F small-M tile (BM = 16 x BN = 64) for batched decode M <= 16 (DYNAMO_NO_P6F_DQ_NAX_BM16=1 rolls back to 64 x 64).
// Same buffers / epilogue / numerics as above; only the output tile (and the A staging rows per simdgroup) shrink.
#define DQ_NAX_BM16_KERNEL(SUF, TB)                                                                                 \
    kernel void dyn_dq_gemm_nax_bm16_##SUF(                                                                         \
        device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],                                  \
        device const void* x [[buffer(2)]], device const uint* sign_bits [[buffer(3)]],                             \
        device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]], device const ushort* hc_inj [[buffer(6)]], \
        constant DqNaxParams& p [[buffer(7)]], threadgroup bfloat* stage [[threadgroup(0)]],                        \
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                      \
        uint lane [[thread_index_in_simdgroup]]) {                                                                  \
        dq_nax_gemm_bf_dispatch<TB, 16u>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane, stage, nullptr,      \
                                         nullptr);                                                                  \
    }

DQ_NAX_BM16_KERNEL(i8, int8_t)
DQ_NAX_BM16_KERNEL(i4, int4b_format)

// P6R split-K BM = 16 tile (verify / batched decode M <= 16 on narrow N: N = 2048 => 32 x 1 tiles under-fill the 40-core
// M5 Max). Same buffers / A modes as dyn_dq_gemm_nax_bm16_*, but DqNaxParams::pad0 = S K-splits (grid.y = ceil(M/16) * S),
// each writing its FP32 partial tile to y + ks * M * y_stride (host: y = part [S, M, N], y_stride = N, DQ_MODE_OUT_F32);
// dyn_dq_gemv_reduce sums the S partials in ascending order and applies the epilogue. (K / 128) % S == 0.
#define DQ_NAX_BM16_SK_KERNEL(SUF, TB)                                                                              \
    kernel void dyn_dq_gemm_nax_bm16_sk_##SUF(                                                                      \
        device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],                                  \
        device const void* x [[buffer(2)]], device const uint* sign_bits [[buffer(3)]],                             \
        device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]], device const ushort* hc_inj [[buffer(6)]], \
        constant DqNaxParams& p [[buffer(7)]], threadgroup bfloat* stage [[threadgroup(0)]],                        \
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                      \
        uint lane [[thread_index_in_simdgroup]]) {                                                                  \
        dq_nax_gemm_bf_dispatch<TB, 16u, false, true>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane, stage, \
                                                      nullptr, nullptr);                                            \
    }

DQ_NAX_BM16_SK_KERNEL(i8, int8_t)
DQ_NAX_BM16_SK_KERNEL(i4, int4b_format)

// P6P BM = 128 x BN = 64 tile, 8 simdgroups (256 threads), DQ_A_BF16 only (DYNAMO_NO_P6P_DQ_NAX_BM128=1 rolls back to
// the 64 x 64 tile). Same buffers / epilogues as dyn_dq_gemm_nax_{i8,i4}; p.amode is ignored (always device-direct
// BF16 x~). Grid (ceil(N/64), ceil(M/128)) x 256 threads; threadgroup(0) >= KG * 128 B (16-bit scale table, KG <= 32).
#define DQ_NAX_BM128_KERNEL(SUF, TB)                                                                                \
    [[max_total_threads_per_threadgroup(256)]]                                                                      \
    kernel void dyn_dq_gemm_nax_bm128_##SUF(                                                                        \
        device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],                                  \
        device const void* x [[buffer(2)]], device const uint* sign_bits [[buffer(3)]],                             \
        device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]], device const ushort* hc_inj [[buffer(6)]], \
        constant DqNaxParams& p [[buffer(7)]], threadgroup bfloat* stage [[threadgroup(0)]],                        \
        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {                      \
        (void)sign_bits;                                                                                            \
        dq_nax_gemm_bm128_dispatch<TB>(w, s, x, y, hc_x, hc_inj, p, tg, tid, stage);                                \
    }

DQ_NAX_BM128_KERNEL(i8, int8_t)
DQ_NAX_BM128_KERNEL(i4, int4b_format)

// P6P test probe: the 128 x 64 / NSG = 8 destination cooperative-tensor layout per thread (256 threads, one threadgroup):
// out[4 * tid + {0, 1, 2, 3}] = {dq_nax_check_hoist4 (0 | 1), col_lo, col_hi, capacity}. Verifies that the hoist4
// register path is the one dyn_dq_gemm_nax_bm128_* actually takes (G = 128; the layout depends only on the tile/NSG).
[[max_total_threads_per_threadgroup(256)]]
kernel void dyn_dq_nax_bm128_layout_probe(device const uchar* w [[buffer(0)]], device const void* x [[buffer(1)]],
                                          device uint* out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(x)), dextents<int, 2>(128, 128),
           array<int, 2>{1, 128});
    TBT tB(reinterpret_cast<device int8_t*>(const_cast<device uchar*>(w)), dextents<int, 2>(128, 64),
           array<int, 2>{1, 128});
    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto sA0 = tA.template slice<128, 128>(0, 0);
    auto sB0 = tB.template slice<128, 64>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = dq_nax_check_hoist4(acc, col_lo, col_hi);
    out[4u * tid + 0u] = hoist4 ? 1u : 0u;
    out[4u * tid + 1u] = col_lo;
    out[4u * tid + 2u] = col_hi;
    out[4u * tid + 3u] = uint(acc.get_capacity());
}

// P6J fused BM=16 INT8 LM-head argmax, stage 1: the dyn_dq_gemm_nax_bm16_i8 tile, but the epilogue reduces every row of the
// 16 x 64 FP32 tile to (max, lowest id of max) and writes ONE partial per (row, N tile) instead of the [R, N] logits:
//   y = scratch: FP32 vals [M, T] then u32 ids [M, T] (T = ceil(N / 64)). hc_x / hc_inj are unused.
// Same buffers / A modes / FP32 accumulation as dyn_dq_gemm_nax_bm16_i8 (=> the same winner as argmax(OUT_F32 logits)).
// threadgroup(0) must hold >= 4 KiB (16 x 64 FP32 reduction tile aliasing the scale / A staging).
kernel void dyn_dq_gemm_nax_bm16_argmax_i8(
    device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]], device const void* x [[buffer(2)]],
    device const uint* sign_bits [[buffer(3)]], device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],
    device const ushort* hc_inj [[buffer(6)]], constant DqNaxParams& p [[buffer(7)]],
    threadgroup bfloat* stage [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    dq_nax_gemm_bf_dispatch<int8_t, 16u, true>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane, stage, nullptr,
                                               nullptr);
}

// Stage 2: one threadgroup (1024 threads) per row reduces `blocks` (max, id) candidates with the exact greedy order
// `val > best || (val == best && id < best_id)` (a total order => the result is independent of the reduction tree).
// DQ_ARGMAX_IMPLICIT_IDS: candidates are raw FP32 logits (id = index) — the baseline argmax over materialized logits.
kernel void dyn_dq_argmax_blocks(device const float* vals [[buffer(0)]], device const uint* ids [[buffer(1)]],
                                 device uint* out_id [[buffer(2)]], device float* out_val [[buffer(3)]],
                                 constant DqArgmaxParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) {
        return;
    }
    threadgroup float tv[32];
    threadgroup uint ti[32];
    const bool implicit_ids = (p.flags & DQ_ARGMAX_IMPLICIT_IDS) != 0u;
    const ulong base = ulong(row) * ulong(p.row_stride);
    float best = -FLT_MAX;
    uint best_i = 0xFFFFFFFFu;
    for (uint b = tid; b < p.blocks; b += 1024u) {
        const float v = vals[base + b];
        const uint i = implicit_ids ? b : ids[base + b];
        if (dq_argmax_better(v, i, best, best_i)) {
            best = v;
            best_i = i;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(best, ushort(off));
        const uint oi = simd_shuffle_xor(best_i, ushort(off));
        if (dq_argmax_better(ov, oi, best, best_i)) {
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
            if (dq_argmax_better(ov, oi, best, best_i)) {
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

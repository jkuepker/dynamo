#pragma once

// src/kernels/dq_kernels.hpp — explicit Metal 4 dispatch wrapper for the shared DynamoQ (Phase C) kernels
// (`shaders/common/dyn_dq*.metal`), lane `p6c-kernels`.
//
// Spec: docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §1.1–§1.2, §1.6, §3.2, §3.4–§3.6. G0 tests:
// tests/test_kernels_dq.mm (G0 + P2a / P3b / P3c / P3d + microbenchmarks).
//
// Family-agnostic (AGENTS.md §2.3): geometry flows in through the argument PODs only; no format-lane dependency
// (DynamoQMeta fields are passed in explicitly: bits, group_size, scale_dtype, sign_mode / sign_seed).
//
// Hot path (AGENTS.md §2.1): `DqKernels` is `final`, no virtuals / std::function / per-dispatch heap allocation;
// pipelines are resolved lazily ONCE per kernel (enum-indexed cache, no string lookups after first use).
// Encoding: methods encode into the caller's open frame; composite ops (`gemv` with split-K, `linear`) insert their
// own `stage_barrier()`s between dependent dispatches; the CALLER inserts a barrier between two ops when the second
// consumes a buffer written by the first. Strides are in ELEMENTS (0 = dense). BF16 = raw uint16 bits.
//
// Layout (kLayoutNaxNativePacked, DynamoQMeta::pack_order == 0): weights row-major [N, K] packed along K,
// LSB-first two's complement (int8 | int4 = 2/byte | int2 = 4/byte); scales [N, K/G] fp16 (default) or bf16.
// Scale dtype: a params bit (`kDqScaleBf16`) rather than a [[function_constant]] — MetalDevice::get_pipeline(name)
// has no specialization API, and an unspecialized function constant would fail pipeline creation.
//
// Rollback / opt-in flags (AGENTS.md §7; parsed by `dq_opts_from_env()` in `init()`):
//   DYNAMO_NO_P6C_DQ_NAX=1        : `linear()` with M > 8 rows runs the STRICT rotate + rows-exact GEMV in
//                                   max_gemv_rows() row chunks (16, or 8 under DYNAMO_NO_P6G_GEMV_R16=1) instead of the
//                                   FAST NAX GEMM (salt "P6QN"). route() itself keeps rows <= 8 on the STRICT GEMV
//                                   whenever nax is on.
//   DYNAMO_NO_P6C_DQ_FUSED_WHT=1  : NAX prefill uses the standalone dyn_dq_wht{128,256}_rows pre-pass (BF16 x~) +
//                                   device-direct A instead of the WHT-128 fused into A-tile staging (salt "P6QW").
//   DYNAMO_NO_P6G_GEMV_R16=1      : STRICT GEMV capped back to R <= 8 (linear()'s strict loop chunks by 8).
//   DYNAMO_NO_P6C_DQ_I2_NAX=1     : INT2 prefill routes through the STRICT GEMV path (toolchains without metal4.1;
//                                   also automatic when dyn_dq_gemm_nax_i2 is absent from the metallib) ("P6QN").
//   DYNAMO_NO_P6O_DQ_GEMV_TGX=1   : gemv() rows 3..8 always run the baseline dyn_dq_gemv_{i8,i4} (no P6O exact-R TGX / XR
//                                   kernels; all are 0-bit identical, so this is a pure speed rollback).
//   DYNAMO_NO_P6P_DQ_NAX_BM128=1  : gemm_nax() with DqAMode::Bf16 always uses the 64 x 64 tile (no P6P BM = 128 x BN = 64,
//                                   256-thread dyn_dq_gemm_nax_bm128_{i8,i4} for rows >= DYNAMO_P6P_DQ_NAX_BM128_MIN_M).
//                                   The BM = 128 tile also requires P6H + P6K on (their rollbacks win).
//   DYNAMO_P6P_DQ_NAX_BM128_MIN_M=<m> : opt in to bm128 for rows >= m (default: never — measured 0.985x-0.994x, #18402).
//   DYNAMO_NO_P6P_GDN_OUT=1       : disable P6P dyn_dq_gemv optimizations (R=1..2 exact-R kernels, routing/unroll/split).
//   DYNAMO_P6_A8_PREFILL=1        : opt-in A8 prefill (spec §1.6): WHT-128 -> int8 + s_x, `int8 x int{8,4,2} ->
//                                   int32` for M >= 64 rows (salt "P6A8"). Lossy; FAST benchmark option.
//   DYNAMO_NO_P6Q_A8_NAX=1        : A8 path (a8_prefill route, gemm_nax_a8(), gemm_nax() with DqAMode::Int8) rolls back
//                                   to the pre-P6Q kernels: the FAST dyn_dq_wht128_i8s_prefill quantizer and the legacy
//                                   64 x 64 A8 tile (DQ_MODE_NO_P6Q_A8), no BM = 16 A8 tile. P6Q (default) = STRICT
//                                   bit-exact dyn_dq_wht128_q8_rows + the TG-scale-table / hoisted-epilogue / swizzled
//                                   dyn_dq_gemm_nax_a8_{i8,i4} (bitwise == legacy) + dyn_dq_gemm_nax_a8_bm16_{i8,i4}.

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace dynamo {

// =====================================================================================================================
// Options / rollback flags
// =====================================================================================================================
// Default DqOpts::p6p_dq_nax_bm128_min_m = never: bm128 measured 0.985x-0.994x geomean vs 64x64 (fleetq #18402,
// hot + cold, fp16 + bf16 scales, i8 + i4, M = 128..2048), so it is opt-in (DYNAMO_P6P_DQ_NAX_BM128_MIN_M=128).
inline constexpr uint32_t kDqNaxBm128MinM   = 0xFFFFFFFFu;
inline constexpr uint32_t kDqNaxBm128OptInM = 128;  // the spec'd threshold when opted in (tests / benchmarks)

struct DqOpts {
    bool nax        = true;   // !DYNAMO_NO_P6C_DQ_NAX
    bool fused_wht  = true;   // !DYNAMO_NO_P6C_DQ_FUSED_WHT
    bool i2_nax     = true;   // !DYNAMO_NO_P6C_DQ_I2_NAX
    bool a8_prefill = false;  // DYNAMO_P6_A8_PREFILL
    bool p6f_dq_nax_bm16 = true;   // !DYNAMO_NO_P6F_DQ_NAX_BM16: BM=16 NAX tile for M <= 16 (else the 64 x 64 tile)
    // true (default): route() keeps rows <= 8 (kMaxTokensPerStep) on the rows-exact STRICT GEMV (G0: bitwise R-row ==
    // 1-row decode); rows 9..16 reach it only via linear()'s strict path (nax off / i2 fallback) or direct gemv(). A
    // caller that does not need the exactness contract (e.g. T > 0 batched decode) clears it to let the BM=16 NAX
    // tile serve rows >= dq_nax_bm16_min_rows(bits, n).
    bool strict_rows_exact = true;
    bool p6g_gemv_r16 = true;  // !DYNAMO_NO_P6G_GEMV_R16: rows-exact STRICT GEMV up to R = 16 (else 8)
    // !DYNAMO_NO_P6H_DQ_NAX_OPT: dense NAX GEMM schedule (bitwise-identical results; false = exact pre-P6H schedule):
    //   * threadgroup(0) sized by dq_nax_tg_bytes: Bf16 A = KG * 256 B for KG <= 32 (else 512 B), no static TG memory;
    //   * Bf16 A: row-coalesced scale preload; hardware fp16 scale decode;
    //   * staged A: no leading barrier at kb == 0, paired op.run for G == 64;
    //   * L2 M-tile swizzle swz_log = 3 / 4 on large grids.
    bool p6h_dq_nax_opt = true;
    // !DYNAMO_NO_P6K_DQ_NAX: Phase K Bf16-A p0-only + half scale preload + float4 scale hoist (bitwise 0-bit).
    bool p6k_dq_nax_opt = true;
    // !DYNAMO_NO_P6O_DQ_GEMV_TGX: gemv() routes the measured-winner (bits, R = 3..8, sg_split) cells of
    // dq_gemv_p6o_route() to the P6O exact-R kernels (TG-staged TGX | direct XR / XRN; all 0-bit identical to the baseline).
    bool p6o_dq_gemv_tgx = true;
    // !DYNAMO_NO_P6P_DQ_NAX_BM128: gemm_nax() DqAMode::Bf16, bits 8 | 4, K / G <= 32, rows >= p6p_dq_nax_bm128_min_m
    // => BM = 128 x BN = 64, 8-simdgroup tile. min_m = DYNAMO_P6P_DQ_NAX_BM128_MIN_M (default kDqNaxBm128MinM = never,
    // a measured loser; 0 / unparsable -> default), so the tile is opt-in, e.g. DYNAMO_P6P_DQ_NAX_BM128_MIN_M=128.
    bool     p6p_dq_nax_bm128 = true;
    uint32_t p6p_dq_nax_bm128_min_m = kDqNaxBm128MinM;
    // !DYNAMO_NO_P6P_GDN_OUT: P6P dyn_dq_gemv optimizations (exact-R R=1..2, routing/unroll/split refinements).
    bool     p6p_gdn_out = true;
    // !DYNAMO_NO_P6Q_A8_NAX: P6Q A8 kernels whenever the A8 path is requested (a8_prefill route / gemm_nax_a8 /
    // DqAMode::Int8). Does NOT enable A8 by itself: a8_prefill stays opt-in (DYNAMO_P6_A8_PREFILL=1).
    // Measured (M5 Max, within-process paired ABBA x7, `test_kernels_dq bench_p6q`, Qwen4 dense + vocab shapes, M = 16..4096;
    // fleetq #18906 / #18918 / #18926 / #18931 experiments, #18944 / final job in the commit message):
    //   kept   : P6Q GEMM vs legacy A8 tile 3.2-3.9x (geomean); vs BF16 NAX 1.26x hot i8 / 1.18x hot i4 (1.13x / 1.09x
    //            cold); hoisted epilogue (no-hoist 2.06-2.21x slower); 64x64 TG <= 2 KiB (s_x from device, s table in
    //            16-group windows: both TG tables / WKG 32 were 1.00-1.075x slower (#18931) and only 0.70-0.77x BF16 at
    //            [4096->2048] M=512 (#18906 / #18918 / #18926));
    //            BM16 A8 tile (64x64 at M=16 1.26-1.66x slower; ~parity with the BF16 BM16 tile, weight-bound).
    //   neutral: compile-time KG (runtime KG 0.99-1.02x), L2 swizzle (no swizzle 0.99-1.02x) — kept (no measured loss).
    //   losers (reverted): p0/p1 dual-issue 1.28-1.41x slower (#18906); BM=128 x BN=64 8-simdgroup A8 tile 0.996-1.041x
    //            (#18931; its NAX-only roofline == 64x64 => NAX-throughput-bound, int8 NAX ~83 TOPS vs BF16 ~48 TOPS);
    //            max_total_threads(128) ~1.00x (#18931); all-device scales (no TG) 1.00-1.04x slower than the kept 2 KiB
    //            layout (#18926); q8 quantizer: NB = 2 items per simdgroup 1.02-1.15x slower than NB = 1 (#18918), NB = 4
    //            1.18-1.38x slower than NB = 2 (#18906), per-element IEEE division 1.08-1.16x slower than the (1-step)
    //            division-free quotient (#18918; the kept quantizer uses the 2-step form).
    //   note   : the STRICT bit-exact q8 quantizer takes 1.13-1.17x the time of the legacy FAST i8s quantizer it replaces
    //            (#18949; kept for exactness: q / s_x == the CPU reference, 0 tie flips).
    bool     p6q_a8_nax = true;
};

DqOpts dq_opts_from_env() noexcept;

inline constexpr uint32_t kDqGemvMaxRows = 16;                    // dyn_dq_gemv max rows (Phase G; RMAX = 16)
inline constexpr uint32_t kDqNaxMinRows = kMaxTokensPerStep + 1;  // M > 8 => NAX (unless rolled back)
inline constexpr uint32_t kDqNaxBm16MaxRows = 16;                 // BM=16 NAX tile serves rows <= 16
// !strict_rows_exact: first R at which the BM=16 NAX tile beats the <= 8-row GEMV (cold + hot, M5 Max, K = 2048,
// fleetq #16773 / #16780): i4 from R >= 6 (both N = 2048 / 8192); i8 from R >= 6 for wide N (>= 4096), R >= 14 for
// N = 2048 (hot 11..12, cold 14..15; the 8-row-chunk GEMV is bandwidth-optimal there). n == 0 (unknown) takes the
// conservative narrow-N value.
constexpr uint32_t dq_nax_bm16_min_rows(uint32_t bits, uint32_t n) noexcept {
    return bits == 4 ? 6u : (n >= 4096 ? 6u : 14u);
}
inline constexpr uint32_t kDqA8MinRows  = 64;                     // spec §1.6 rule 2
inline constexpr uint32_t kDqA8Block    = 128;                    // activation-scale block b_x (DynamoQ)

// =====================================================================================================================
// Kernel table
// =====================================================================================================================
enum class DqKernel : uint32_t {
    Wht128Rows, Wht256Rows,                 // dyn_dq_rot.metal (STRICT)
    GemvI8, GemvI4, GemvI2, GemvReduce,     // dyn_dq_gemv.metal (STRICT)
    NaxI8, NaxI4,                           // dyn_dq_gemm_nax.metal (FAST, metal4.0)
    NaxI2, NaxA8I2,                         // dyn_dq_gemm_nax_i2.metal (FAST, metal4.1; absent from a 4.0 build)
    Wht128I8sPrefill, NaxA8I8, NaxA8I4,     // dyn_dq_gemm_nax_a8.metal (FAST, metal4.0)
    RowI4Gather,                            // dyn_dq_row_gather.metal (STRICT)
    NaxBm16I8, NaxBm16I4,                   // dyn_dq_gemm_nax.metal: BM=16 x BN=64 small-M tile (FAST)
    GemvR6I8, GemvR6I4, GemvR6I2,           // dyn_dq_gemv.metal: monomorphic RMAX = 6 (no row ladder)
    GemvR8I8, GemvR8I4, GemvR8I2,           //                            RMAX = 8
    GemvR10I8, GemvR10I4, GemvR10I2,        //                            RMAX = 10
    GemvR12I8, GemvR12I4, GemvR12I2,        //                            RMAX = 12
    GemvR16I8, GemvR16I4, GemvR16I2,        //                            RMAX = 16
    NaxBm16ArgmaxI8,                        // dyn_dq_gemm_nax.metal: fused BM=16 INT8 LM-head argmax, stage 1 (FAST)
    ArgmaxBlocks,                           // dyn_dq_gemm_nax.metal: stage 2 / FP32 row argmax (lowest-id tie-break)
    GemvTgxR3I8, GemvTgxR4I8, GemvTgxR5I8,  // dyn_dq_gemv.metal: P6O TG-staged x~, monomorphic R = 3..8 (FULL_R)
    GemvTgxR6I8, GemvTgxR7I8, GemvTgxR8I8,
    GemvTgxR3I4, GemvTgxR4I4, GemvTgxR5I4,
    GemvTgxR6I4, GemvTgxR7I4, GemvTgxR8I4,
    GemvXrR3I8, GemvXrR4I8, GemvXrR5I8,     // dyn_dq_gemv.metal: P6O direct-x~ exact R = 3..8 (FULL_R), native NR
    GemvXrR6I8, GemvXrR7I8, GemvXrR8I8,
    GemvXrR3I4, GemvXrR4I4, GemvXrR5I4,
    GemvXrR6I4, GemvXrR7I4, GemvXrR8I4,
    GemvXrnR3I8, GemvXrnR4I8, GemvXrnR5I8,  //                    ... alternate NR (i8: 2, i4: 1)
    GemvXrnR6I8, GemvXrnR7I8, GemvXrnR8I8,
    GemvXrnR3I4, GemvXrnR4I4, GemvXrnR5I4,
    GemvXrnR6I4, GemvXrnR7I4, GemvXrnR8I4,
    NaxBm128I8, NaxBm128I4,                 // dyn_dq_gemm_nax.metal: P6P BM=128 x BN=64, 256 threads, Bf16 A (FAST)
    GemvXrR1I8, GemvXrR2I8,                 // dyn_dq_gemv.metal: P6P exact R = 1..2 (FULL_R), native NR = 1
    GemvXrnR1I4, GemvXrnR2I4,               //                    ... i4 NR = 1
    GemvXru2R1I8, GemvXru2R2I8, GemvXru2R3I8,  //                 ... 2x-chunk unroll, i8 NR = 1
    GemvXrnu2R2I8,                             //                 ... 2x-chunk unroll, i8 NR = 2
    NaxA8Bm16I8, NaxA8Bm16I4,               // dyn_dq_gemm_nax_a8.metal: P6Q BM=16 x BN=64 A8 tile (FAST)
    Wht128Q8Rows,                           // dyn_dq_rot.metal: P6Q STRICT WHT-128 -> int8 q + FP32 s_x
    Count
};
inline constexpr size_t kDqKernelCount = static_cast<size_t>(DqKernel::Count);

const char* dq_kernel_name(DqKernel k) noexcept;
DqKernel    dq_gemv_kernel(uint32_t bits) noexcept;     // 8 | 4 | 2 (R <= 8)
DqKernel    dq_gemv_mono_kernel(uint32_t bits, uint32_t rmax) noexcept;  // monomorphic RMAX 6 | 8 | 10 | 12 | 16
DqKernel    dq_nax_kernel(uint32_t bits) noexcept;
DqKernel    dq_nax_a8_kernel(uint32_t bits) noexcept;
DqKernel    dq_nax_a8_bm16_kernel(uint32_t bits) noexcept;  // 8 | 4 (no 2-bit variant => NaxA8I2)
DqKernel    dq_nax_bm16_kernel(uint32_t bits) noexcept;   // 8 | 4 (no 2-bit variant => NaxI2)
DqKernel    dq_nax_bm128_kernel(uint32_t bits) noexcept;  // 8 | 4 (no 2-bit variant => NaxI2)
// P6O exact-R kernels (bits 8 | 4, rows 3..8); variant kDqGemvP6oTgx | kDqGemvP6oXr | kDqGemvP6oXrn.
DqKernel    dq_gemv_p6o_kernel(uint32_t variant, uint32_t bits, uint32_t rows) noexcept;

// =====================================================================================================================
// Shader parameter PODs (byte-identical to the `constant` structs in shaders/common/dyn_dq.h)
// =====================================================================================================================
struct DqRotParams {  // DqRotParams
    uint32_t rows = 0, cols = 0, x_stride = 0, out_stride = 0, sign_mode = 0, flags = 0, seed_lo = 0, seed_hi = 0;
};
inline constexpr uint32_t kDqRotInF32   = 1u;  // DQ_ROT_IN_F32
inline constexpr uint32_t kDqRotOutBf16 = 2u;  // DQ_ROT_OUT_BF16

struct DqGemvParams {  // DqGemvParams (spec §3.4 + P6E hc_fuse)
    uint32_t N = 0, K = 0, G = 0, R = 0, x_stride = 0, y_stride = 0, split_k = 1, mode = 0;
    // pad0: 0 | (R_total << 16) | r_off — multi-wave R > 8 plans with split_k > 1 (shared part [S, R_total, N]).
    uint32_t hc_count = 0, hc_row_stride = 0, inj_stride = 0, pad0 = 0;
};

struct DqNaxParams {  // DqNaxParams
    uint32_t M = 0, N = 0, K = 0, G = 0, x_stride = 0, y_stride = 0, mode = 0, amode = 0;
    uint32_t sign_mode = 0, seed_lo = 0, seed_hi = 0, pad0 = 0;
    uint32_t hc_count = 0, hc_row_stride = 0, inj_stride = 0, pad1 = 0;
};

struct DqArgmaxParams {  // DqArgmaxParams
    uint32_t rows = 0, blocks = 0, row_stride = 0, flags = 0;
};
inline constexpr uint32_t kDqArgmaxImplicitIds = 1u;  // DQ_ARGMAX_IMPLICIT_IDS

struct DqGatherParams {  // DqGatherParams
    uint32_t tokens = 0, dim = 0, table_rows = 0, heads = 1, copies = 1, out_stride = 0, mode = 0, pad0 = 0;
};

inline constexpr uint32_t kDqModeOutF32   = 1u;  // DQ_MODE_OUT_F32
inline constexpr uint32_t kDqModeResidual = 2u;  // DQ_MODE_RESIDUAL
inline constexpr uint32_t kDqScaleBf16    = 4u;  // kDqScaleBf16 (shader `constant uint`)
inline constexpr uint32_t kDqModeHcFuse   = 8u;  // DQ_MODE_HC_FUSE

// NAX A-operand source (DqNaxParams::amode).
enum class DqAMode : uint32_t {
    Bf16  = 0,  // pre-rotated BF16 x~, device-direct (no staging)
    F32   = 1,  // pre-rotated FP32 x~, staged rA(x~)
    Fused = 2,  // unrotated BF16 x, register WHT-128 (+σ) fused into the A staging
    Int8  = 3,  // A8 (lossy, explicit opt-in): x = int8 q [rows, x_stride] + DqGemmNaxArgs::s_x (wht_i8s_prefill)
                // => gemm_nax_a8() (int8 x int{8,4,2} -> int32, FP32 epilogue)
};

// =====================================================================================================================
// Geometry (mirrors shaders/common/dyn_dq_gemv.metal / dyn_dq.h — keep in lock-step)
// =====================================================================================================================
inline constexpr uint32_t kDqGemvSimdgroups  = 4;    // DQ_GEMV_SG
inline constexpr uint32_t kDqGemvLanesMax    = 8;    // DQ_GEMV_LG_MAX: 8 x 16 B = one 128-B line per row per step
inline constexpr uint32_t kDqGemvSgSplitShift = 8;   // DQ_GEMV_SG_SPLIT_SHIFT (DqGemvParams.mode bits [9:8])
inline constexpr uint32_t kDqGemvThreads     = 32 * kDqGemvSimdgroups;
inline constexpr uint32_t kDqNaxBM           = 64;   // DQ_NAX_BM
inline constexpr uint32_t kDqNaxBN           = 64;   // DQ_NAX_BN
inline constexpr uint32_t kDqNaxBm16         = 16;   // small-M tile rows (dyn_dq_gemm_nax_bm16_*)
inline constexpr uint32_t kDqNaxThreads      = 128;  // 4 simdgroups
inline constexpr uint32_t kDqNaxBm128        = 128;  // P6P tile rows (dyn_dq_gemm_nax_bm128_*, DQ_NAX_BM128)
inline constexpr uint32_t kDqNaxBm128Threads = 256;  // 8 simdgroups (DQ_NAX_BM128_THREADS)
inline constexpr uint32_t kDqNaxStageBytes   = kDqNaxBM * 128 * 2;  // 64 x 128 bfloat A staging tile
inline constexpr uint32_t kDqModeNoP6hOpt    = 16u;       // DQ_MODE_NO_P6H_OPT
inline constexpr uint32_t kDqModeNoP6kOpt    = 1u << 8;   // DQ_MODE_NO_P6K_OPT
inline constexpr uint32_t kDqModeP6pBm128NoSwz = 1u << 9;  // DQ_MODE_P6P_BM128_NO_SWZ (benchmarks only; never routed)
inline constexpr uint32_t kDqModeP6pNoBf16Fast = 1u << 10; // DQ_MODE_P6P_NO_BF16_FAST (benchmarks only; never routed)
// Bf16 A scale-preload capacity (mirrors DQ_NAX_PRELOAD_KG in dyn_dq.h).
inline constexpr uint32_t kDqNaxPreloadKg = 32;
// P6Q A8 (dyn_dq.h): mode bits (11 = rollback; 12, 13, [18:16] = benchmark / test only, never set by DqKernels).
inline constexpr uint32_t kDqModeNoP6qA8      = 1u << 11;  // DQ_MODE_NO_P6Q_A8 (legacy A8 tile)
inline constexpr uint32_t kDqModeP6qA8NoHoist = 1u << 12;  // DQ_MODE_P6Q_A8_NO_HOIST (scalar TG-table epilogue)
inline constexpr uint32_t kDqModeP6qA8RtKg    = 1u << 13;  // DQ_MODE_P6Q_A8_RT_KG (runtime-KG K loop)
inline constexpr uint32_t kDqModeP6qA8SwzShift = 16;       // DQ_MODE_P6Q_A8_SWZ_SHIFT: 0 auto | 1 + forced swz_log
inline constexpr uint32_t kDqNaxA8Wkg = 32;                // DQ_NAX_A8_WKG: scale-table window (groups)
inline constexpr uint32_t kDqQ8Nb     = 1;                 // DQ_Q8_NB: (row, block) items per simdgroup
// P6Q A8 threadgroup(0):
//   64 x 64 (bm >= 64): s table only, min(KG, 16) x 64 x 2 B (s_x is read from device; <= 2 KiB);
//   BM = 16          : s table min(KG, WKG) x 64 x 2 B + s_x table ceil(min(KG, WKG) * G / 128) x 16 x 4 B.
inline constexpr uint32_t kDqNaxA8Wkg64 = 16;  // 64 x 64 s-table window (DQ_A8V_W16)
constexpr uint32_t dq_nax_a8_tg_bytes(uint32_t bm, uint32_t kg, uint32_t g) noexcept {
    if (bm >= kDqNaxBM) {
        const uint32_t wkg = kg < kDqNaxA8Wkg64 ? kg : kDqNaxA8Wkg64;
        return wkg * kDqNaxBN * 2u < 16u ? 16u : wkg * kDqNaxBN * 2u;
    }
    const uint32_t wkg = kg < kDqNaxA8Wkg ? kg : kDqNaxA8Wkg;
    const uint32_t b = wkg * kDqNaxBN * 2u + ((wkg * g + 127u) / 128u) * bm * 4u;
    return b < 16u ? 16u : (b + 15u) & ~15u;
}
// gemm_nax threadgroup(0) bytes (single source for host + tests); the kernels declare no static threadgroup memory.
//   staged: BM x 128 bfloat A tile + 512 B tg_s0/1 (carved behind it)
//   Bf16  : P6H KG * 256 B when KG <= 32 (else 512 B for tg_s0/1); legacy 8 KiB
constexpr uint32_t dq_nax_tg_bytes(bool staged, uint32_t bm, uint32_t kg, bool p6h) noexcept {
    if (staged) return bm * 128u * 2u + 512u;
    if (!p6h) return 8192u;
    return kg <= kDqNaxPreloadKg ? (kg * 256u > 512u ? kg * 256u : 512u) : 512u;
}

// P6P bm128 threadgroup(0): the 16-bit scale table KG x 64 x 2 B (KG <= 32 => <= 4 KiB). KG > 32 is never routed to
// bm128 (the kernel would read device-direct scales) and binds the 16-B floor.
constexpr uint32_t dq_nax_bm128_tg_bytes(uint32_t kg) noexcept {
    return (kg <= kDqNaxPreloadKg && kg * kDqNaxBN * 2u > 16u) ? kg * kDqNaxBN * 2u : 16u;
}

// Scratch of DqKernels::gemm_nax_bm16_argmax: FP32 vals [rows, T] + u32 ids [rows, T], T = ceil(n / kDqNaxBN) (256-B aligned).
constexpr uint64_t dq_nax_bm16_argmax_scratch_bytes(uint32_t rows, uint32_t n) noexcept {
    const uint64_t bytes = uint64_t(rows) * ((uint64_t(n) + kDqNaxBN - 1) / kDqNaxBN) * 8;
    return (bytes + 255) & ~uint64_t(255);
}
// Threadgroup(0) floor of the argmax kernel: the 16 x 64 FP32 reduction tile.
inline constexpr uint32_t kDqNaxArgmaxTgBytes = kDqNaxBm16 * kDqNaxBN * 4;

// 16-byte weight chunks per row.
constexpr uint32_t dq_gemv_chunks_per_row(uint32_t k, uint32_t bits) noexcept { return k * bits / 8 / 16; }
// Lanes per output-row slot: LG = min(8, pow2floor(chunks per simdgroup slice)).
constexpr uint32_t dq_gemv_lanes_per_row(uint32_t chunks_per_slice) noexcept {
    uint32_t l = kDqGemvLanesMax;
    while (l > chunks_per_slice && l > 1) l >>= 1;
    return l;
}
// Output rows per lane slot (share every x~ load): i8 1, i4 / i2 2 (DqGemvTraits<BITS>::NR).
constexpr uint32_t dq_gemv_rows_per_slot(uint32_t bits) noexcept { return bits == 8 ? 1 : 2; }
// Rows per threadgroup = (4 / Q) row-groups x (32 / LG) slots x NR rows.
constexpr uint32_t dq_gemv_rows_per_tg(uint32_t k, uint32_t bits, uint32_t split_k, uint32_t sg_split) noexcept {
    const uint32_t s = split_k == 0 ? 1 : split_k;
    const uint32_t q = sg_split == 0 ? 1 : sg_split;
    return (kDqGemvSimdgroups / q) * (32 / dq_gemv_lanes_per_row(dq_gemv_chunks_per_row(k, bits) / s / q)) *
           dq_gemv_rows_per_slot(bits);
}
// Threadgroup memory of the in-threadgroup K-split combine (Q > 1) of the R <= 8 kernels: Q x rows_per_tg x 8 FP32.
constexpr uint32_t dq_gemv_tg_bytes(uint32_t k, uint32_t bits, uint32_t split_k, uint32_t sg_split) noexcept {
    return sg_split > 1 ? sg_split * dq_gemv_rows_per_tg(k, bits, split_k, sg_split) * 8 * 4 : 16;
}
// R = 9..16 kernels share NR / rows_per_tg / grid with the R <= 8 kernel (rows-exact). DqGemvArgs::r16_variant: 1 = single
// pass with the smallest monomorphic RMAX >= rows; 6 | 8 | 10 | 12 | 16 = single pass with that RMAX forced (rows <= rmax).
constexpr uint32_t dq_gemv_mono_rmax(uint32_t rows) noexcept {
    return rows <= 6 ? 6u : rows <= 8 ? 8u : rows <= 10 ? 10u : rows <= 12 ? 12u : 16u;
}
// Production plan for rows > 8 (r16_variant == 0), from the paired ABBA results (M5 Max):
//   rows <= 10  : 1 wave  r10 ({10, rows})
//   rows 11..12 : 2 waves r6 (6) + r6 (rows - 6)
//   rows 13..16 : 2 waves r8 (8) + (rows - 8 <= 6 ? r6 : r8) (rows - 8)
// (bits and n are kept in the signature for future per-shape tuning; the current plan does not depend on them.)
// DqKernels::gemv() additionally maps an `r8` wave of int4 / int2 with split_k == 1 to the plain dyn_dq_gemv_{i4,i2}
// kernel (same arithmetic, smaller static VGPR footprint than the dual-FULL_R r8 instantiation).
struct DqGemvWave {
    uint32_t rmax = 0, rows = 0;
};
struct DqGemvPlan {
    DqGemvWave wave[2];
    uint32_t   count = 0;
};
constexpr DqGemvPlan dq_gemv_plan([[maybe_unused]] uint32_t bits, uint32_t rows, [[maybe_unused]] uint32_t n) noexcept {
    DqGemvPlan p;
    if (rows <= 10) {
        p.wave[0] = {10u, rows};
        p.count = 1;
    } else if (rows <= 12) {
        p.wave[0] = {6u, 6u};
        p.wave[1] = {6u, rows - 6u};
        p.count = 2;
    } else {
        p.wave[0] = {8u, 8u};
        p.wave[1] = {rows - 8u <= 6u ? 6u : 8u, rows - 8u};
        p.count = 2;
    }
    return p;
}
// Threadgroup memory of the monomorphic kernels: only the Q > 1 combine (Q x rows_per_tg x rmax FP32).
constexpr uint32_t dq_gemv_r16_tg_bytes(uint32_t rows_per_tg, uint32_t sg_split, uint32_t rmax) noexcept {
    return sg_split > 1 ? sg_split * rows_per_tg * rmax * 4 : 16;
}
// P6O exact-R GEMV variants (rows 3..8, bits 8 | 4; DqGemvArgs::p6o forces one, 0 = production routing):
//   kDqGemvP6oBase : baseline dyn_dq_gemv_{i8,i4} (RMAX ladder 1 | 2 | 4 | 8 with runtime row predicates)
//   kDqGemvP6oTgx  : dyn_dq_gemv_tgx_r<R>_*  threadgroup-staged x~ (<= 4 KiB), monomorphic FULL_R, native NR
//   kDqGemvP6oXr   : dyn_dq_gemv_xr_r<R>_*   direct x~, one FULL_R RMAX = R instantiation, native NR (i8 1 | i4 2)
//   kDqGemvP6oXrn  : dyn_dq_gemv_xrn_r<R>_*  as Xr with the alternate NR (i8 2 | i4 1) => rows_per_tg x2 | /2
// All share the baseline's S / Q / LG (fixed per (N, K, bits)), hence the per-(row, n) chunk schedule, fma chain, xor tree
// and Q / S combine order => row t of every variant == the 1-row baseline decode at t, 0-bit.
inline constexpr uint32_t kDqGemvP6oAuto = 0, kDqGemvP6oBase = 1, kDqGemvP6oTgx = 2, kDqGemvP6oXr = 3, kDqGemvP6oXrn = 4;
inline constexpr uint32_t kDqGemvTgxStageFloats = 1024;  // DQ_GEMV_TGX_STAGE_FLOATS (4 KiB)
inline constexpr uint32_t kDqGemvP6oMinRows = 3, kDqGemvP6oMaxRows = 8;
// NR of a P6O variant (grid-only; see dq_gemv_run's NRX).
constexpr uint32_t dq_gemv_p6o_nr(uint32_t variant, uint32_t bits) noexcept {
    const uint32_t nr = dq_gemv_rows_per_slot(bits);
    return variant == kDqGemvP6oXrn ? (nr == 1 ? 2u : 1u) : nr;
}
constexpr uint32_t dq_gemv_p6o_rows_per_tg(uint32_t variant, uint32_t k, uint32_t bits, uint32_t split_k,
                                           uint32_t sg_split) noexcept {
    return dq_gemv_rows_per_tg(k, bits, split_k, sg_split) / dq_gemv_rows_per_slot(bits) * dq_gemv_p6o_nr(variant, bits);
}
// TGX threadgroup(0) = max(x~ staging, Q > 1 combine) FP32 (the combine aliases the staging buffer). Staging = RB rows x
// Q slices x LG x EPC floats, RB = min(rows, 1024 / (Q * LG * EPC)).
constexpr uint32_t dq_gemv_tgx_tg_bytes(uint32_t k, uint32_t bits, uint32_t split_k, uint32_t sg_split,
                                        uint32_t rows) noexcept {
    const uint32_t s = split_k == 0 ? 1 : split_k;
    const uint32_t q = sg_split == 0 ? 1 : sg_split;
    const uint32_t qwf = q * dq_gemv_lanes_per_row(dq_gemv_chunks_per_row(k, bits) / s / q) * (128 / bits);
    const uint32_t rb_max = kDqGemvTgxStageFloats / qwf;
    const uint32_t rb = rows < rb_max ? rows : (rb_max == 0 ? 1 : rb_max);
    const uint32_t stage = rb * qwf * 4;
    const uint32_t red = q > 1 ? q * dq_gemv_rows_per_tg(k, bits, split_k, sg_split) * rows * 4 : 0;
    const uint32_t b = stage > red ? stage : red;
    return b < 16 ? 16 : (b + 15) & ~15u;
}
// Production routing (DqOpts::p6o_dq_gemv_tgx, DqGemvArgs::p6o == 0): variant per [bits == 8 ? 0 : 1][log2 Q][rows]
// (0 / 1 = baseline). Rule (fixed before measuring): a (bits, Q, R) cell routes to the fastest P6O variant only if it is
// >= 1.03x the baseline in the within-process paired ABBA (`test_kernels_dq bench_tgx`, cycle 0 dropped) on EVERY measured
// Qwen4 shape with that (bits, Q) — [N, K] = [8192, 2048], [4096, 2048], [2048, 4096], [2048, 2048].
// Per cell the variant with the best worst-shape speedup, required to hold in BOTH runs (fleetq #18187 x8 cycles, #18190
// x12 cycles). TGX (staged) never qualified (0.58..1.02x). i4 XRN (NR 1): 1.27..1.79x everywhere. i8 XR: 1.06..1.32x at
// R >= 4 (R = 4 at Q = 1: XRN 1.10..1.14x). i8 R = 3 stays baseline (Q = 1: XR 1.014x on [4096, 2048] in #18190; Q = 2:
// XR 0.956..0.960x on [2048, 4096]). i8 Q = 4 has no measured shape => baseline.
inline constexpr uint8_t kDqGemvP6oRoute[2][3][9] = {
    // R:  0  1  2  3  4  5  6  7  8
    {{0, 0, 0, 0, 4, 3, 3, 3, 3},   // i8 Q = 1: R4 XRN, R5..8 XR
     {0, 0, 0, 0, 3, 3, 3, 3, 3},   // i8 Q = 2: R4..8 XR
     {0, 0, 0, 0, 0, 0, 0, 0, 0}},  // i8 Q = 4: not measured
    {{0, 0, 0, 4, 4, 4, 4, 4, 4},   // i4 Q = 1: XRN
     {0, 0, 0, 4, 4, 4, 4, 4, 4},   // i4 Q = 2: XRN
     {0, 0, 0, 4, 4, 4, 4, 4, 4}},  // i4 Q = 4: XRN
};
// Routed variant (kDqGemvP6oBase when not routed).
constexpr uint32_t dq_gemv_p6o_route(uint32_t bits, uint32_t rows, uint32_t sg_split) noexcept {
    if ((bits != 8 && bits != 4) || rows < kDqGemvP6oMinRows || rows > kDqGemvP6oMaxRows) return kDqGemvP6oBase;
    const uint32_t qi = sg_split >= 4 ? 2u : sg_split == 2 ? 1u : 0u;
    const uint32_t v = kDqGemvP6oRoute[bits == 8 ? 0 : 1][qi][rows];
    return v >= kDqGemvP6oTgx ? v : kDqGemvP6oBase;
}
// STRICT GEMV K-splits, fixed per (N, K, bits) — NEVER a function of R (rows-exact contract):
//   dq_gemv_sg_split(n, k, bits, S): Q in {1, 2, 4} simdgroups of one threadgroup split each row's K slice (combined
//     in threadgroup memory, ascending). Doubles Q while the grid has < 160 threadgroups (~4 per M5 Max core) and
//     every simdgroup slice keeps >= 8 chunks (one full 8-lane line per row).
//   dq_gemv_split_k(n, k, bits): S in {1, 2, 4, 8} threadgroup splits (+ dyn_dq_gemv_reduce), only once Q is
//     exhausted: doubles S while the grid is < 160 threadgroups, S | chunks and each split keeps >= 32 chunks.
uint32_t dq_gemv_sg_split(uint32_t n, uint32_t k, uint32_t bits, uint32_t split_k) noexcept;
uint32_t dq_gemv_split_k(uint32_t n, uint32_t k, uint32_t bits) noexcept;

// Bytes of a DynamoQ weight [n, k] at `bits` and of its group scales [n, k/G] (2 B each).
constexpr uint64_t dq_weight_bytes(uint32_t n, uint32_t k, uint32_t bits) noexcept {
    return uint64_t(n) * k * bits / 8;
}
constexpr uint64_t dq_scale_bytes(uint32_t n, uint32_t k, uint32_t group_size) noexcept {
    return group_size == 0 ? 0 : uint64_t(n) * (k / group_size) * 2;
}

// =====================================================================================================================
// Host reference helpers (bit-exact twins of dyn_dq.h)
// =====================================================================================================================
uint64_t dq_splitmix64(uint64_t x) noexcept;
// true <=> σ_i = -1 (sign_mode 2).
inline bool dq_seed_sign(uint64_t seed, uint32_t i) noexcept { return (dq_splitmix64(seed + i) >> 63) != 0; }
// Expands a seeded sign vector into SIGN_BITS words (ceil(k/32), unused high bits 0) — lets a loader materialize the
// seeded σ once and run the hot kernels with sign_mode 1 (identical numerics, cheaper than per-element splitmix64).
void dq_expand_sign_seed(uint64_t seed, uint32_t k, uint32_t* bits) noexcept;

// =====================================================================================================================
// Argument PODs
// =====================================================================================================================
struct DqSigns {
    uint32_t   mode = 0;  // 0 none | 1 SIGN_BITS | 2 seeded (DynamoQMeta::sign_mode)
    BufferView bits;      // u32 [ceil(K/32)] (mode 1)
    uint64_t   seed = 0;  // DynamoQMeta::sign_seed (mode 2)
};

struct DqWeight {
    BufferView q;                  // I8 [n, k] | I4_PACKED [n, k/2] | I2_PACKED [n, k/4]
    BufferView scales;             // fp16 | bf16 [n, k/G]
    uint32_t   n = 0, k = 0;
    uint32_t   bits = 4;           // 8 | 4 | 2
    uint32_t   group_size = 128;   // 64 | 128
    bool       scale_bf16 = false;
};

// x~ = H_block(σ ⊙ x), unnormalized (STRICT, 0 ULP vs the CPU butterfly).
struct DqWhtArgs {
    BufferView x;        // BF16 | FP32 [rows, x_stride]
    BufferView xt;       // FP32 | BF16 [rows, out_stride]
    DqSigns    signs;
    uint32_t   rows = 0, cols = 0, block = 128;  // block 128 | 256
    uint32_t   x_stride = 0, out_stride = 0;
    bool       x_f32 = false, out_bf16 = false;
};

// STRICT GEMV, rows = 1..DqKernels::max_gemv_rows() (16, or 8 under DYNAMO_NO_P6G_GEMV_R16).
struct DqGemvArgs {
    DqWeight   w;
    BufferView xt;     // FP32 [rows, x_stride] (x_stride % 4 == 0)
    BufferView y;      // BF16 | FP32 [rows, y_stride]
    BufferView part;   // FP32 [split_k, rows, n] (split_k > 1)
    BufferView hc_x, hc_inj;  // Optional HcWrite buffers (when hc_fuse)
    uint32_t   rows = 0, x_stride = 0, y_stride = 0;
    uint32_t   split_k = 0;  // 0 = dq_gemv_split_k(n, k, bits) (the production value); 1|2|4|8 forced (tests)
    bool       out_f32 = false, residual = false, hc_fuse = false;
    uint32_t   hc_count = 0, hc_row_stride = 0, inj_stride = 0;
    // 0 = auto (R <= 8: dyn_dq_gemv_{i8,i4,i2}; R > 8: dq_gemv_plan); 1 | 6 | 8 | 10 | 12 | 16: single pass, see
    // dq_gemv_mono_rmax (tests / benchmarks; valid for any R <= the kernel's RMAX).
    uint32_t   r16_variant = 0;
    // P6O (rows <= 8, r16_variant == 0): kDqGemvP6oAuto (DqKernels::gemv_p6o: p6o_dq_gemv_tgx && dq_gemv_p6o_route) |
    // kDqGemvP6oBase forces dyn_dq_gemv_{i8,i4,i2} | kDqGemvP6oTgx / Xr / Xrn force that kernel (bits 8 | 4, rows 3..8).
    uint32_t   p6o = kDqGemvP6oAuto;
};

// FAST NAX GEMM (bfloat x int{8,4,2}).
struct DqGemmNaxArgs {
    DqWeight   w;
    BufferView x;      // Bf16: BF16 x~ | F32: FP32 x~ | Fused: BF16 x (unrotated) | Int8: int8 q
    BufferView s_x;    // Int8 only: FP32 [rows, k/128] activation scales
    DqSigns    signs;  // Fused only
    BufferView y;
    BufferView hc_x, hc_inj;
    uint32_t   rows = 0, x_stride = 0, y_stride = 0;
    DqAMode    amode = DqAMode::Fused;
    bool       out_f32 = false, residual = false, hc_fuse = false;
    uint32_t   hc_count = 0, hc_row_stride = 0, inj_stride = 0;
};

// Fused BM=16 INT8 LM-head argmax (P6J): out_id[r] / out_val[r] = lowest-id argmax_n of y[r, n] = Σ_g s[n,g] · Σ_k rA(x~[r,k]) · q[n,k]
// (the FP32 logits of dyn_dq_gemm_nax_bm16_i8 with out_f32) WITHOUT materializing the [rows, n] logits. FAST (NAX).
struct DqGemmNaxArgmaxArgs {
    DqWeight   w;          // bits == 8
    BufferView x;          // as DqGemmNaxArgs::x
    DqSigns    signs;      // Fused only
    BufferView scratch;    // >= dq_nax_bm16_argmax_scratch_bytes(rows, w.n): per-(row, 64-column tile) (max, id) partials
    BufferView out_id;     // u32 [rows]
    BufferView out_val;    // FP32 [rows]
    uint32_t   rows = 0, x_stride = 0;
    DqAMode    amode = DqAMode::Fused;
};

// A8 activations: q int8 [rows, x_stride], s_x FP32 [rows, k/128].
struct DqA8Act {
    BufferView q, s_x;
    uint32_t   x_stride = 0;
};

struct DqI8sArgs {
    BufferView x;      // BF16 | FP32 [rows, x_stride] (unrotated)
    DqSigns    signs;
    DqA8Act    act;
    uint32_t   rows = 0, cols = 0, x_stride = 0;
    bool       x_f32 = false;
};

struct DqGemmNaxA8Args {
    DqWeight   w;
    DqA8Act    act;
    BufferView y;
    BufferView hc_x, hc_inj;
    uint32_t   rows = 0, y_stride = 0;
    bool       out_f32 = false, residual = false, hc_fuse = false;
    uint32_t   hc_count = 0, hc_row_stride = 0, inj_stride = 0;
};

// y[rows, n] = W'' · H_rot(σ ⊙ x) for BF16 x — the routed entry point (see DqKernels::route()).
struct DqLinearArgs {
    DqWeight   w;
    BufferView x;          // BF16 [rows, x_stride] (unrotated)
    DqSigns    signs;
    uint32_t   rot = 128;  // input rotation block (DynamoQMeta::rot_in_log2: 7 | 8)
    BufferView y;          // BF16 | FP32 [rows, y_stride]
    BufferView workspace;  // >= DqKernels::workspace_bytes(rows, k, n, bits)
    BufferView hc_x, hc_inj;
    uint32_t   rows = 0, x_stride = 0, y_stride = 0;
    uint32_t   split_k = 0;  // STRICT GEMV split (0 = dq_gemv_split_k)
    bool       out_f32 = false, residual = false, hc_fuse = false;
    uint32_t   hc_count = 0, hc_row_stride = 0, inj_stride = 0;
};

// DynamoQ_Row_Int4 gather (PLE / embeddings): out[t, c*heads*dim + h*dim + d] = rA(q[id,d] * s_r[id]).
struct DqRowGatherArgs {
    BufferView table;    // I4_PACKED [table_rows, dim/2]
    BufferView scales;   // fp16 | bf16 [table_rows]
    BufferView ids;      // int32 [tokens, heads]
    BufferView out;      // BF16 [tokens, out_stride]
    uint32_t   tokens = 0, dim = 0, table_rows = 0, heads = 1, copies = 1, out_stride = 0;
    bool       scale_bf16 = false;
};

enum class DqRoute : uint32_t {
    StrictGemv = 0,  // STRICT rotate (FP32) + rows-exact GEMV in max_gemv_rows()-row chunks (16; 8 under NO_P6G_GEMV_R16)
    NaxFused   = 1,  // FAST NAX, WHT-128 fused into A staging
    NaxPrerot  = 2,  // FAST standalone rotate (BF16 x~) + device-direct NAX
    NaxA8      = 3,  // FAST opt-in A8: WHT-128 -> int8 + s_x, int8 x int{8,4,2} -> int32
};
const char* dq_route_name(DqRoute r) noexcept;

// =====================================================================================================================
// DqKernels
// =====================================================================================================================
class DqKernels final {
public:
    // Parses the env flags (dq_opts_from_env). No pipeline is built here (lazy, once per kernel).
    Status init(MetalDevice& dev);
    Status init(MetalDevice& dev, const DqOpts& opts);

    const DqOpts& opts() const noexcept { return opts_; }
    void          set_opts(const DqOpts& o) noexcept { opts_ = o; }
    // Max rows per STRICT GEMV dispatch: 16 (p6g_gemv_r16) else kMaxTokensPerStep (8).
    uint32_t      max_gemv_rows() const noexcept { return opts_.p6g_gemv_r16 ? kDqGemvMaxRows : kMaxTokensPerStep; }

    Status pipeline(DqKernel k, MetalPipeline* out);
    bool   has_kernel(DqKernel k);  // false when absent from the loaded metallib (e.g. metal4.1 i2 kernels)

    // ---------------- STRICT ----------------
    Status wht_rows(MetalCommandStream& s, const DqWhtArgs& a);
    Status gemv(MetalCommandStream& s, const DqGemvArgs& a);  // split_k > 1 => + reduce (own barrier)
    // The variant gemv() dispatches for `rows` rows (r16_variant == 0, the given DqGemvArgs::p6o / split_k):
    // kDqGemvP6oBase (baseline kernel) | kDqGemvP6oTgx | kDqGemvP6oXr | kDqGemvP6oXrn. In auto mode the rollback flag
    // DYNAMO_NO_P6O_DQ_GEMV_TGX (p6o_dq_gemv_tgx = false) always yields kDqGemvP6oBase.
    uint32_t gemv_p6o(uint32_t bits, uint32_t rows, uint32_t n, uint32_t k, uint32_t split_k = 0,
                      uint32_t p6o = kDqGemvP6oAuto) const;
    // P6P GEMV selection for `rows` <= 8 (r16_variant == 0, p6o == kDqGemvP6oAuto): returns the routed exact-R kernel
    // and NR (or {GemvI{8,4,2}, native NR} when baseline). Honors both opts_.p6p_gdn_out and opts_.p6o_dq_gemv_tgx.
    struct GemvRoute {
        DqKernel kernel = DqKernel::GemvI8;
        uint32_t nr = 1;
        bool     exact_r = false;
    };
    GemvRoute gemv_p6p_route(uint32_t bits, uint32_t rows, uint32_t n, uint32_t k, uint32_t split_k = 0) const;
    Status row_i4_gather(MetalCommandStream& s, const DqRowGatherArgs& a);

    // ---------------- FAST ----------------
    // gemm_nax picks the tile from `rows`: BM=16 for rows <= 16 (bits 8 | 4, p6f_dq_nax_bm16), else 64 x 64, except
    // the P6P BM=128 x BN=64 tile for DqAMode::Bf16 (nax_tile(rows, bits, amode, kg)).
    // `nax_tile(rows, bits)` reports the small-M choice only (Bm16 | T64x64, unchanged since P6F).
    enum class NaxTile : uint32_t { T64x64 = 0, Bm16 = 1, Bm128 = 2 };
    NaxTile nax_tile(uint32_t rows, uint32_t bits);
    // The tile gemm_nax() dispatches: Bm16 (as above) | Bm128 (p6p_dq_nax_bm128 && p6h_dq_nax_opt && p6k_dq_nax_opt &&
    // amode == Bf16 && bits 8 | 4 && kg = K / G <= 32 && rows >= p6p_dq_nax_bm128_min_m && kernel present) | T64x64.
    NaxTile nax_tile(uint32_t rows, uint32_t bits, DqAMode amode, uint32_t kg);
    Status gemm_nax(MetalCommandStream& s, const DqGemmNaxArgs& a);
    // Fused BM=16 INT8 LM-head argmax (rows <= 16): stage 1 (dyn_dq_gemm_nax_bm16_argmax_i8) + its own stage_barrier +
    // stage 2 (dyn_dq_argmax_blocks). Ties resolve to the lowest id. Unavailable (Unsupported) when absent from the metallib.
    Status gemm_nax_bm16_argmax(MetalCommandStream& s, const DqGemmNaxArgmaxArgs& a);
    // Baseline: lowest-id argmax of FP32 logits [rows, row_stride] (n columns) -> u32 id [rows] + FP32 value [rows].
    Status argmax_f32_rows(MetalCommandStream& s, const BufferView& logits, uint32_t rows, uint32_t n, uint32_t row_stride,
                           const BufferView& out_id, const BufferView& out_val);
    // A8 activation quantizer: P6Q STRICT dyn_dq_wht128_q8_rows (bit-exact vs CPU) when p6q_a8_nax and present, else the
    // legacy FAST dyn_dq_wht128_i8s_prefill (same buffers / outputs up to RNE tie flips).
    Status wht_i8s_prefill(MetalCommandStream& s, const DqI8sArgs& a);
    // A8 GEMM: tile = nax_a8_tile(rows, bits); 64 x 64 runs the P6Q tile, or the legacy tile when !p6q_a8_nax.
    Status gemm_nax_a8(MetalCommandStream& s, const DqGemmNaxA8Args& a);
    // Bm16 (p6q_a8_nax && bits 8 | 4 && rows <= 16 && dyn_dq_gemm_nax_a8_bm16_* present) | T64x64.
    NaxTile nax_a8_tile(uint32_t rows, uint32_t bits);

    // ---------------- Routed composite (honors DqOpts) ----------------
    // `n` (output width) refines the !strict_rows_exact BM=16 crossover (dq_nax_bm16_min_rows); 0 = unknown.
    DqRoute route(uint32_t rows, uint32_t bits, uint32_t rot, uint32_t n = 0);
    Status  linear(MetalCommandStream& s, const DqLinearArgs& a);

    // Scratch for linear(): x~ FP32 + x~ BF16 + split-K partials + A8 q / s_x (each 256-B aligned).
    static uint64_t workspace_bytes(uint32_t rows, uint32_t k, uint32_t n, uint32_t bits,
                                    uint32_t split_k = 0) noexcept;

private:
    Status dispatch(MetalCommandStream& s, DqKernel k, uint32_t gx, uint32_t gy, uint32_t threads,
                    const BufferView* bufs, uint32_t nbufs, const void* params, uint32_t param_bytes,
                    uint32_t tg_mem = 0);

    MetalDevice*                              dev_ = nullptr;
    DqOpts                                    opts_{};
    std::array<MetalPipeline, kDqKernelCount> pipes_{};
    std::array<uint8_t, kDqKernelCount>       state_{};  // 0 = unresolved, 1 = ok, 2 = missing
};

}  // namespace dynamo

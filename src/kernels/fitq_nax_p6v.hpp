#pragma once

// src/kernels/fitq_nax_p6v.hpp — Phase V FITQ dense NAX (lane p6v-fitq-dense-nax): host wrapper for
// shaders/common/dyn_fitq_gemm_nax_p6v.metal + the empirically measured full-dispatch-chain plan kFitqNaxP6vPlan.
//
// Goal (#20162): cut the FITQ dense 2K prefill (194.3 ms) and enable Fast-Verify (R = 4..16) for FITQ dense projections
// (rot_out = 128 trunk projections incl. the fused HcWrite residual writers) and the plain8 lm_head greedy argmax.
//
// Routes (FitqNaxP6vRoute) are FULL dispatch chains (rotation + barrier [+ weight decode] + GEMM [+ HcWrite]):
//   Base  : the pre-P6V FitqKernels::linear() chain (rows <= 8 STRICT GEMV; else rot_in_prefill + gemm_nax |
//           gemm_nax_bm16 | plain8_u8direct) + standalone HcWrite
//   Gemv  : STRICT rows-exact rot_in + dyn_fitq_gemv (<= 8-row chunks, fixed per-shape split-K) + standalone HcWrite
//   Stg64 : rot_in_prefill + dyn_fitq_p6v_bf_stg_<code> BM=64 (in-kernel staged decode, BK = 64) [+ fused HcWrite]
//   Stg16 : rot_in_prefill + dyn_fitq_p6v_bf_stg_<code> BM=16 [+ fused HcWrite]
//   Dev64 : rot_in_prefill (+ decode-once -> int8 scratch; plain8: u8 direct) + dyn_fitq_p6v_bf_{i8,u8} BM=64
//   Dev16 : same, BM=16 tile
//   A8    : dyn_fitq_p6v_rot_a8 (int8 per 128-block) + decode-once (plain8: XOR) + dyn_fitq_p6v_a8_i8 BM=64.
//           OPT-IN ONLY: int8 activations measure rel_l2 6.3e-3 .. 6.9e-3 vs the STRICT GEMV (> the 5e-3 gate; the
//           symmetric-int8 128-block floor amax / (127 sqrt 12) for Gaussian-like x'), so no plan cell selects it.
// rot_out = 128 always uses BN = 128 tiles (one Ĥ_128 block per N tile); rot_out = 1 uses BN = 64.
//
// Workspace hazard: every linear() call rewrites the rotated activations / decode scratch inside `workspace`. Two
// consecutive calls on the same workspace need a stage_barrier() in between (the caller's job, as for FitqKernels).
//
// Family-agnostic (AGENTS.md §2.3): only geometry flows in. Hot path (§2.1): `final`, enum-indexed lazy pipelines, no
// per-dispatch heap allocation, no virtuals / std::function.
//
// Rollback flags (AGENTS.md §7, parsed by fitq_nax_p6v_opts_from_env()):
//   DYNAMO_NO_P6V_FITQ_NAX=1  : linear() always takes the Base route (pre-P6V behaviour).
//   DYNAMO_NO_P6V_A8=1        : A8 plan cells fall back to Dev64.
//   DYNAMO_NO_P6V_HC_FUSE=1   : P6V GEMMs store y, then a standalone HcWrite (bitwise identical result).
//   DYNAMO_NO_P6V_LM_ARGMAX=1 : lm_head_argmax() always materialises STRICT FP32 logits + argmax.

#include "kernels/fitq_kernels.hpp"

#include <array>
#include <cstdint>

namespace dynamo {

// =====================================================================================================================
// Kernel table
// =====================================================================================================================
enum class FitqNaxP6vKernel : uint32_t {
    DecodeT2, DecodeT2p5, DecodeT3, DecodeT3p5, DecodeT4, DecodeT5, DecodeT6, DecodePlain8,
    RotA8_128, RotA8_256, RotA8_2048,
    BfI8Bm64n128, BfI8Bm64n64, BfI8Bm16n128, BfI8Bm16n64,
    BfU8Bm64n128, BfU8Bm64n64, BfU8Bm16n128, BfU8Bm16n64,
    // bf_stg_<code>_<tile>: 8 codes x 4 tiles (tile order = FitqNaxP6vTile)
    BfStgT2Bm64n128, BfStgT2Bm64n64, BfStgT2Bm16n128, BfStgT2Bm16n64,
    BfStgT2p5Bm64n128, BfStgT2p5Bm64n64, BfStgT2p5Bm16n128, BfStgT2p5Bm16n64,
    BfStgT3Bm64n128, BfStgT3Bm64n64, BfStgT3Bm16n128, BfStgT3Bm16n64,
    BfStgT3p5Bm64n128, BfStgT3p5Bm64n64, BfStgT3p5Bm16n128, BfStgT3p5Bm16n64,
    BfStgT4Bm64n128, BfStgT4Bm64n64, BfStgT4Bm16n128, BfStgT4Bm16n64,
    BfStgT5Bm64n128, BfStgT5Bm64n64, BfStgT5Bm16n128, BfStgT5Bm16n64,
    BfStgT6Bm64n128, BfStgT6Bm64n64, BfStgT6Bm16n128, BfStgT6Bm16n64,
    BfStgPlain8Bm64n128, BfStgPlain8Bm64n64, BfStgPlain8Bm16n128, BfStgPlain8Bm16n64,
    A8Bm64n128, A8Bm64n64, A8Bm16n128,
    ArgmaxU8Bm16n64, ArgmaxBlocks, HcWrite,
    Count
};
inline constexpr size_t kFitqNaxP6vKernelCount = static_cast<size_t>(FitqNaxP6vKernel::Count);
const char* fitq_nax_p6v_kernel_name(FitqNaxP6vKernel k) noexcept;

enum class FitqNaxP6vTile : uint8_t { Bm64n128 = 0, Bm64n64 = 1, Bm16n128 = 2, Bm16n64 = 3 };
constexpr uint32_t fitq_nax_p6v_tile_bm(FitqNaxP6vTile t) noexcept {
    return (t == FitqNaxP6vTile::Bm64n128 || t == FitqNaxP6vTile::Bm64n64) ? 64u : 16u;
}
constexpr uint32_t fitq_nax_p6v_tile_bn(FitqNaxP6vTile t) noexcept {
    return (t == FitqNaxP6vTile::Bm64n128 || t == FitqNaxP6vTile::Bm16n128) ? 128u : 64u;
}
constexpr uint32_t fitq_nax_p6v_tile_threads(FitqNaxP6vTile t) noexcept { return t == FitqNaxP6vTile::Bm64n128 ? 256u : 128u; }

// GEMM operand family of one dispatch.
enum class FitqNaxP6vOp : uint8_t {
    BfI8 = 0,  // bfloat x' x int8 device (decoded scratch, Δc of the code)
    BfU8 = 1,  // bfloat x' x uint8 device (plain8 u8 direct, Δc = 128)
    BfStg = 2, // bfloat x' x in-kernel staged decode of the packed streams (Δc of the code)
    A8 = 3,    // int8 q x int8 device (decoded scratch), per-128-block s_x fold
};

inline constexpr uint32_t kFitqNaxP6vA8Block = 128;  // A8 activation block (= NAX K step)
inline constexpr uint32_t kFitqNaxP6vA8MaxK = 4096;  // threadgroup s_x table: K / 128 <= 32 blocks

// =====================================================================================================================
// Routes + the measured plan
// =====================================================================================================================
enum class FitqNaxP6vRoute : uint8_t { Base = 0, Gemv, Stg64, Stg16, Dev64, Dev16, A8, Count };
const char* fitq_nax_p6v_route_name(FitqNaxP6vRoute r) noexcept;

// Code classes (the measured codes): plain8 | t6 | t5 | t4 (+ t3p5) | t3 (+ t2, t2p5).
constexpr uint32_t fitq_nax_p6v_code_class(FitqCode c) noexcept {
    switch (c) {
        case FitqCode::Plain8: return 0u;
        case FitqCode::T6: return 1u;
        case FitqCode::T5: return 2u;
        case FitqCode::T4:
        case FitqCode::T3p5: return 3u;
        default: return 4u;
    }
}
inline constexpr uint32_t kFitqNaxP6vCodeClasses = 5;
// Shape classes (Qwen4 FITQ dense [N <- K]): 0 wide N [8192 <- 2048] (GDN qkv, attn q+gate) | 1 [4096 <- 2048] (GDN z;
// also the narrow [512 <- 2048]) | 2 long K [2048 <- 4096] (GDN out / attn o: the HcWrite residual writers) |
// 3 vocab [248320 <- 2048] (lm_head logits).
constexpr uint32_t fitq_nax_p6v_shape_class(uint32_t n, uint32_t k) noexcept {
    if (n >= 65536u) return 3u;
    if (k >= 3072u) return 2u;
    if (n >= 6144u) return 0u;
    return 1u;
}
inline constexpr uint32_t kFitqNaxP6vShapeClasses = 4;
// Row classes = the measured M {4, 6, 8, 12, 16, 128, 1024, 2048}; rows in between take the next measured class up to
// 16 (Fast-Verify) and the nearest power class above.
constexpr uint32_t fitq_nax_p6v_row_class(uint32_t rows) noexcept {
    return rows <= 4u ? 0u : rows <= 6u ? 1u : rows <= 8u ? 2u : rows <= 12u ? 3u : rows <= 16u ? 4u
         : rows <= 128u ? 5u : rows <= 1024u ? 6u : 7u;
}
inline constexpr uint32_t kFitqNaxP6vRowClasses = 8;
inline constexpr uint32_t kFitqNaxP6vRowsMeasured[kFitqNaxP6vRowClasses] = {4, 6, 8, 12, 16, 128, 1024, 2048};

// kFitqNaxP6vPlan[code class][shape class][row class] = FitqNaxP6vRoute
//   (0 base, 1 gemv, 2 stg64, 3 stg16, 4 dev64, 5 dev16; 6 a8 is never selected).
// Provenance: tests/test_fitq_p6v_dense_nax.mm `bench`, full-dispatch-chain paired ABBA (7 rounds, round 0 dropped,
// alternating order, median), M5 Max, rot_out 128 / rot_in 2048 / BF16 out, HcWrite fused on [2048 <- 4096].
// fleetq #20180 and #20199 produced this IDENTICAL table (0 run-disagreement cells). Rule: a P6V route wins a cell only
// when >= 3% faster than the reference (Gemv for R <= 8, the pre-P6V Base chain above; R = 9..16 keeps Gemv when it beats
// Base). Representative medians (GPU us per chain, #20199):
//   plain8 [8192 <- 2048] M=2048 base 1867.9 dev64 1282.3 (1.457x) | R=8 base 156.2 dev16 50.1 (3.117x)
//   t6     [8192 <- 2048] M=2048 base 3354.2 dev64 1450.2 (2.313x) | R=8 base 204.2 stg16 119.3 (1.711x)
//   t5     [4096 <- 2048] M=2048 base 2134.5 dev64  698.2 (3.057x) | R=12 base 207.8 gemv 167.2 stg16 139.0
//   t6     [2048 <- 4096]+hc M=128 base 378.1 dev16 90.0 (4.199x) | R=12 gemv 150.1 < stg16 176.3 (rows-exact GEMV kept)
//   A8 (info only): plain8 [8192 <- 2048] M=2048 2133.1 vs dev64 1282.3 — int8 x int8 is slower AND misses the gate.
// 2K FITQ dense prefill estimate (40 [8192 <- 2048] + 30 [4096 <- 2048] + 40 [2048 <- 4096]+hc; plain8 70 / t6 34 / t5 6):
//   base 190.5 ms (#20199; 186.4 ms #20180; reported in-model 194.3 ms) -> plan 105.0 ms (1.81x; #20180: 102.8 ms).
//   The <= 70 ms target is NOT met by BF16-activation NAX (~54 TFLOPS on the decode-once bm64n128 tile).
// Vocab class: plain8 measured (Dev16 FP32 logits 1.44x..6.89x vs STRICT GEMV at R = 4..16); packed codes UNMEASURED
// there (no packed lm_head in Qwen4 FITQ) => conservative Gemv / Base.
using FitqNaxP6vPlanTable = std::array<std::array<std::array<uint8_t, kFitqNaxP6vRowClasses>, kFitqNaxP6vShapeClasses>,
                                    kFitqNaxP6vCodeClasses>;
// clang-format off
inline constexpr FitqNaxP6vPlanTable kFitqNaxP6vPlan = {{
    //   R:  4  6  8  12 16 128 1K 2K
    {{{5, 5, 5, 5, 5, 4, 4, 4},    // plain8 [8192 <- 2048]
      {5, 5, 5, 5, 5, 4, 4, 4},    // plain8 [4096 <- 2048]
      {1, 5, 5, 5, 5, 5, 4, 4},    // plain8 [2048 <- 4096] (HcWrite)
      {5, 5, 5, 5, 5, 0, 0, 0}}},  // plain8 [248320 <- 2048] (FP32 logits)
    {{{3, 3, 3, 3, 3, 4, 4, 4},    // t6 [8192 <- 2048]
      {1, 1, 3, 3, 3, 4, 4, 4},    // t6 [4096 <- 2048]
      {1, 1, 1, 1, 3, 5, 4, 4},    // t6 [2048 <- 4096] (HcWrite)
      {1, 1, 1, 1, 1, 0, 0, 0}}},  // t6 vocab (unmeasured)
    {{{1, 1, 3, 3, 3, 4, 4, 4},    // t5 [8192 <- 2048]
      {1, 1, 1, 3, 3, 4, 4, 4},    // t5 [4096 <- 2048]
      {1, 1, 1, 1, 1, 5, 4, 4},    // t5 [2048 <- 4096] (HcWrite)
      {1, 1, 1, 1, 1, 0, 0, 0}}},  // t5 vocab (unmeasured)
    {{{1, 3, 3, 3, 3, 4, 4, 4},    // t4 (+ t3p5) [8192 <- 2048]
      {1, 1, 1, 3, 3, 4, 4, 4},    // t4 (+ t3p5) [4096 <- 2048]
      {1, 1, 1, 1, 1, 5, 4, 4},    // t4 (+ t3p5) [2048 <- 4096] (HcWrite)
      {1, 1, 1, 1, 1, 0, 0, 0}}},  // t4 vocab (unmeasured)
    {{{3, 3, 3, 3, 3, 4, 4, 4},    // t3 (+ t2, t2p5) [8192 <- 2048]
      {1, 1, 3, 3, 3, 4, 4, 4},    // t3 (+ t2, t2p5) [4096 <- 2048]
      {1, 1, 1, 1, 3, 5, 4, 4},    // t3 (+ t2, t2p5) [2048 <- 4096] (HcWrite)
      {1, 1, 1, 1, 1, 0, 0, 0}}},  // t3 vocab (unmeasured)
}};
// Greedy lm_head argmax (plain8, rot_out = 1) per row class: 1 = Gemv (STRICT FP32 logits + argmax), 5 = Dev16 (fused
// BM = 16 NAX argmax tile + stage-2 reduce). Measured R = 4..16 (#20199): gemv 1772.0 / 2887.8 / 4776.8 / 7945.6 /
// 8642.2 us vs dev16 1169.2 / 1192.3 / 1240.1 / 1224.5 / 1228.1 us (1.52x .. 7.04x); rows >= 17 unmeasured => Gemv.
inline constexpr std::array<uint8_t, kFitqNaxP6vRowClasses> kFitqNaxP6vLmPlan = {5, 5, 5, 5, 5, 1, 1, 1};
// clang-format on

// The plan route for a (code, rows, n, k) projection (rows 1..3 => Gemv; the caller still applies opts / strict).
constexpr FitqNaxP6vRoute fitq_nax_p6v_plan_route(FitqCode code, uint32_t rows, uint32_t n, uint32_t k) noexcept {
    if (rows < 4u) return FitqNaxP6vRoute::Gemv;
    return static_cast<FitqNaxP6vRoute>(
        kFitqNaxP6vPlan[fitq_nax_p6v_code_class(code)][fitq_nax_p6v_shape_class(n, k)][fitq_nax_p6v_row_class(rows)]);
}
constexpr bool fitq_nax_p6v_plan_valid() noexcept {
    for (const auto& c : kFitqNaxP6vPlan)
        for (const auto& s : c)
            for (uint8_t r : s)
                if (r >= static_cast<uint8_t>(FitqNaxP6vRoute::Count)) return false;
    for (uint8_t r : kFitqNaxP6vLmPlan)
        if (r != static_cast<uint8_t>(FitqNaxP6vRoute::Gemv) && r != static_cast<uint8_t>(FitqNaxP6vRoute::Dev16)) return false;
    // A8 misses the 5e-3 accuracy gate (opt-in only): no plan cell may select it.
    for (const auto& c : kFitqNaxP6vPlan)
        for (const auto& s : c)
            for (uint8_t r : s)
                if (r == static_cast<uint8_t>(FitqNaxP6vRoute::A8)) return false;
    return true;
}
static_assert(fitq_nax_p6v_plan_valid(), "kFitqNaxP6vPlan / kFitqNaxP6vLmPlan hold valid routes only");

// =====================================================================================================================
// Options / rollback flags
// =====================================================================================================================
struct FitqNaxP6vOpts {
    bool enable    = true;  // !DYNAMO_NO_P6V_FITQ_NAX
    bool a8        = true;  // !DYNAMO_NO_P6V_A8
    bool hc_fuse   = true;  // !DYNAMO_NO_P6V_HC_FUSE
    bool lm_argmax = true;  // !DYNAMO_NO_P6V_LM_ARGMAX
};
FitqNaxP6vOpts fitq_nax_p6v_opts_from_env() noexcept;

// STRICT GEMV split-K used by the Gemv / Base chains (fixed per (n, k), never from rows; == the Qwen4 graph policy).
constexpr uint32_t fitq_nax_p6v_gemv_split(uint32_t n, uint32_t k) noexcept {
    if (k % 16u != 0u) return 1u;
    const uint32_t kt = k / 16u;
    if (n <= 1024u && kt % 8u == 0u) return 8u;
    if (n <= 2048u && kt % 4u == 0u) return 4u;
    if (n <= 4096u && kt % 2u == 0u) return 2u;
    return 1u;
}

// =====================================================================================================================
// Shader parameter PODs (byte-identical to the Metal structs)
// =====================================================================================================================
struct FitqNaxP6vParams {  // DynFitqP6vParams
    uint32_t M = 0, N = 0, K = 0, x_stride = 0;
    uint32_t y_stride = 0, rot_out = 1, flags = 0, nb = 0;
    float    unit = 1.0f, dc = 0.0f;
    uint32_t swz = 0, pad0 = 0;
    uint32_t hc_count = 0, hc_row_stride = 0, inj_stride = 0, pad1 = 0;
};
static_assert(sizeof(FitqNaxP6vParams) == 64, "FitqNaxP6vParams must match DynFitqP6vParams (64 B)");
inline constexpr uint32_t kFitqNaxP6vOutF32 = 1u;
inline constexpr uint32_t kFitqNaxP6vHc     = 2u;
inline constexpr uint32_t kFitqNaxP6vRs     = 4u;

struct FitqNaxP6vArgmaxParams {  // DynFitqP6vArgmaxParams
    uint32_t rows = 0, blocks = 0, row_stride = 0, flags = 0;
};

// =====================================================================================================================
// Argument PODs
// =====================================================================================================================
// Fused Qwen4 HcWrite: X[m, s*n + c] <- rA(X + rA(y_bf16[m, c] * inj[m, s])), s < hc_count (BF16 output only).
struct FitqNaxP6vHc {
    BufferView x, inj;
    uint32_t   hc_count = 0, hc_row_stride = 0, inj_stride = 0;
    bool       enabled() const noexcept { return hc_count != 0; }
};

// A8 activations (P6V layout): q int8 [rows, x_stride], s_x F32 [rows, k / 128], rsq F32 [rows].
struct FitqNaxP6vA8Act {
    BufferView q, s_x, rsq;
    uint32_t   x_stride = 0;
};

// One GEMM dispatch.
struct FitqNaxP6vGemmArgs {
    FitqNaxP6vOp   op = FitqNaxP6vOp::BfStg;
    FitqNaxP6vTile tile = FitqNaxP6vTile::Bm64n128;
    FitqCode    code = FitqCode::Unknown;  // the weight's code (Δc, staged decode)
    BufferView  w;          // BfStg: packed streams | plain8 u8; BfI8 / A8: int8 scratch [n, k]; BfU8: plain8 u8 [n, k]
    BufferView  s_row, out_signs;
    BufferView  a;          // BF16 x' [rows, x_stride] | A8: int8 q
    BufferView  rs;         // BF16 row sums Σ rA(x') | A8: rsq
    BufferView  s_x;        // A8 only
    BufferView  y;          // BF16 | FP32 [rows, y_stride]
    FitqNaxP6vHc   hc;
    uint32_t    rows = 0, n = 0, k = 0, x_stride = 0, y_stride = 0, rot_out = 128;
    uint32_t    swz = 0xFFFFFFFFu;  // 0xFFFFFFFF = auto (fitq_nax_p6v_auto_swz)
    float       unit = 1.0f;
    bool        out_f32 = false;
};
uint32_t fitq_nax_p6v_auto_swz(uint32_t tiles_m, uint32_t tiles_n, uint32_t k) noexcept;

// Full projection chain: y[rows, n] = W x (+ HcWrite). `route` Count = plan (kFitqNaxP6vPlan + opts + strict).
struct FitqNaxP6vLinearArgs {
    FitqWeight   w;
    BufferView   x;          // BF16 [rows, x_stride] (unrotated)
    BufferView   sign_in;    // u32 [ceil(k / 32)]
    BufferView   y;          // BF16 | FP32 [rows, y_stride]
    BufferView   workspace;  // >= fitq_nax_p6v_workspace_bytes(rows, k, n, split_k)
    FitqNaxP6vHc    hc;
    uint32_t     rows = 0, x_stride = 0, y_stride = 0;
    uint32_t     rot_in = 2048;
    uint32_t     split_k = 0;  // STRICT GEMV split (0 = fitq_nax_p6v_gemv_split(n, k))
    bool         out_f32 = false;
    bool         strict = false;  // rows-exact required => Gemv
    FitqNaxP6vRoute route = FitqNaxP6vRoute::Count;
    uint32_t     swz = 0xFFFFFFFFu;  // GEMM L2 M-tile swizzle override (tests / tuning; default auto)
};
// `decode_scratch` = false sizes the workspace without the n x k decode-once scratch (plain8 never needs it for the
// BF16 routes); routes that need it then fall back (Dev* -> Stg* of the same BM, A8 -> Dev64 / Stg64).
uint64_t fitq_nax_p6v_workspace_bytes(uint32_t rows, uint32_t k, uint32_t n, uint32_t split_k,
                                  bool decode_scratch = true) noexcept;

// Greedy plain8 lm_head (rot_out = 1): out_id[r] = argmax_n logits[r, n] (lowest id on exact ties), out_val = max.
struct FitqNaxP6vArgmaxArgs {
    FitqWeight   w;          // plain8 [vocab, k], rot_out 1
    BufferView   x, sign_in; // BF16 [rows, x_stride]
    BufferView   out_id, out_val;  // u32 [rows], F32 [rows]
    BufferView   workspace;  // >= fitq_nax_p6v_argmax_workspace_bytes(rows, k, n)
    uint32_t     rows = 0, x_stride = 0, rot_in = 2048;
    FitqNaxP6vRoute route = FitqNaxP6vRoute::Count;  // Gemv | Dev16 | Count = kFitqNaxP6vLmPlan + opts
};
uint64_t fitq_nax_p6v_argmax_workspace_bytes(uint32_t rows, uint32_t k, uint32_t n) noexcept;

// =====================================================================================================================
// FitqNaxP6vKernels
// =====================================================================================================================
class FitqNaxP6vKernels final {
public:
    // `base` supplies the shared STRICT / FAST rotations, GEMV and the pre-P6V NAX chain (Base route).
    Status init(MetalDevice& dev, FitqKernels* base);
    Status init(MetalDevice& dev, FitqKernels* base, const FitqNaxP6vOpts& opts);

    const FitqNaxP6vOpts& opts() const noexcept { return opts_; }
    void               set_opts(const FitqNaxP6vOpts& o) noexcept { opts_ = o; }

    Status pipeline(FitqNaxP6vKernel k, MetalPipeline* out);

    // The route linear() takes for these arguments (plan + opts + strict + validity fallbacks).
    FitqNaxP6vRoute resolve_route(const FitqNaxP6vLinearArgs& a) const noexcept;

    // ---------------- pieces ----------------
    Status decode_i8(MetalCommandStream& s, const FitqWeight& w, const BufferView& out);  // int8 `q - z` [n, k]
    Status rot_in_a8(MetalCommandStream& s, const FitqRotInArgs& r, const FitqNaxP6vA8Act& act);
    Status gemm(MetalCommandStream& s, const FitqNaxP6vGemmArgs& g);
    Status hc_write(MetalCommandStream& s, const FitqNaxP6vHc& hc, const BufferView& y, uint32_t rows, uint32_t n,
                    uint32_t y_stride);
    Status argmax_blocks(MetalCommandStream& s, const BufferView& vals, const BufferView& ids, const BufferView& out_id,
                         const BufferView& out_val, uint32_t rows, uint32_t blocks, uint32_t row_stride,
                         bool implicit_ids);

    // ---------------- full chains ----------------
    Status linear(MetalCommandStream& s, const FitqNaxP6vLinearArgs& a);
    Status lm_head_argmax(MetalCommandStream& s, const FitqNaxP6vArgmaxArgs& a);

private:
    Status dispatch(MetalCommandStream& s, FitqNaxP6vKernel k, uint32_t gx, uint32_t gy, uint32_t threads,
                    const BufferView* bufs, uint32_t nbufs, const void* params, uint32_t param_bytes);

    MetalDevice*                                  dev_ = nullptr;
    FitqKernels*                                  base_ = nullptr;
    FitqNaxP6vOpts                                   opts_{};
    std::array<MetalPipeline, kFitqNaxP6vKernelCount> pipes_{};
    std::array<uint8_t, kFitqNaxP6vKernelCount>       state_{};  // 0 = unresolved, 1 = ok, 2 = missing
};

}  // namespace dynamo

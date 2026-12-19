#pragma once

// src/kernels/fitq_kernels.hpp — explicit Metal 4 dispatch wrapper for every shared FITQ / WHT / NAX-probe kernel
// (`shaders/common/dyn_fitq*.metal`, `dyn_nax_probe*.metal`), lane `p6b-kernels`.
//
// Spec: docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §1.2, §1.3, §1.6, §2.2.1, §2.3. G0 tests:
// tests/test_kernels_fitq.mm (P2a, P3a–P3d) and tests/test_kernels_common.mm (NAX probe, pipelines).
//
// Family-agnostic (AGENTS.md §2.3): geometry flows in through the argument PODs only. Self-contained: no dependency
// on `src/format/fitq_*` (parallel lane `p6b-format`); the per-code constants below are the host twin of
// `shaders/common/dyn_fitq.h` (FitqTraits) and are static_assert-checked against the spec §2.3.3 table.
//
// Hot path (AGENTS.md §2.1): `FitqKernels` is `final`, no virtuals / std::function / per-dispatch heap allocation;
// pipelines are resolved lazily ONCE per kernel (enum-indexed cache, no string lookups after first use).
// Encoding (same rules as the family kernel wrappers): methods encode into the caller's open frame; composite ops
// insert their own `stage_barrier()`s between dependent dispatches; the CALLER inserts a barrier between two ops when
// the second consumes a buffer written by the first. Strides are in ELEMENTS (0 = dense). BF16 = raw uint16 bits.
//
// Rollback / opt-in flags (AGENTS.md §7; parsed by `fitq_opts_from_env()` in `init()`):
//   DYNAMO_NO_P6B_FITQ_NAX=1      : `linear()` / `moe()` with M > 8 rows run the STRICT GEMV / routed-MoE kernels in
//                                   R <= 8 row chunks (rows-exact) instead of the FAST NAX prefill GEMMs.
//   DYNAMO_NO_P6B_FITQ_U8DIRECT=1 : plain8 NAX uses XOR-0x80 staged int8 (`bfloat x int8`) instead of
//                                   `plain8_u8direct` (`bfloat x uint8` + `-128 * row_sum` epilogue).
//   DYNAMO_NO_P6B_FITQ_OPT=1      : disables Phase B opt pack (GPU NAX MoE prefill, coalesced plain8 GEMV split-K,
//                                   and indirect/split-K/prerot fast MoE decode).
//   DYNAMO_P6_A8_PREFILL=1        : opt-in A8 prefill (spec §1.6): `int8 x int8 -> int32` for M >= 64 rows.
//
// Phase V (P6V) integration switches (parsed here so every consumer — the Qwen4 graph wiring of FitqGemvP6v /
// FitqMoeP6v / FitqMoePrefillP6v / FitqNaxP6vKernels — reads ONE place; the lane-native names of the kernel headers are
// honoured as aliases):
//   DYNAMO_NO_P6V_FITQ_DENSE_DEC=1 (alias DYNAMO_NO_P6V_FITQ_DENSE)  : STRICT dense GEMV + plain8 lm_head stay on gemv()
//   DYNAMO_NO_P6V_FITQ_MOE_DEC=1                                       : routed-MoE decode/verify stays on moe_decode_fast
//   DYNAMO_NO_P6V_FITQ_MOE_PF=1    (alias DYNAMO_NO_P6V_MOE_PREFILL)  : routed-MoE prefill stays on moe_nax_gpu
//   DYNAMO_NO_P6V_FITQ_DENSE_NAX=1 (alias DYNAMO_NO_P6V_FITQ_NAX)     : dense NAX prefill / verify stays on gemm_nax
//   DYNAMO_NO_P6V_FITQ_FV=1                                            : no FITQ Fast-Verify (verify frames rows-exact)

#include "dynamo/format.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace dynamo {

// =====================================================================================================================
// Per-code constants (host twin of shaders/common/dyn_fitq.h `FitqTraits<CT>`)
// =====================================================================================================================
struct FitqCodeInfo {
    const char* suffix;  // kernel-name suffix: "t2" .. "t6", "plain8"
    uint32_t    ct;      // shader code-type index (DYN_FITQ_CT_*) == uint8_t(FitqCode) - 1
    uint32_t    L, ks, wc, wf, f, sc, delta;
    int32_t     c256;    // centre * 256
    int32_t     z;       // NAX int8 zero point z_ct
    int32_t     q_max;   // largest decodable q (byte-lane bound)
    bool        split, q2, plain;
    uint32_t    words_per_tile() const noexcept { return wc + wf; }
    double      centre() const noexcept { return double(c256) / 256.0; }
    double      delta_c() const noexcept { return double(c256 - 256 * z) / 256.0; }
};

inline constexpr std::array<FitqCodeInfo, 8> kFitqCodeInfo = {{
    //  suffix    ct  L   ks  wc  wf  f  sc delta c256   z    qmax split  q2     plain
    {"t2",      0, 32, 8,  16, 0,  0, 0, 0,    32347, 128, 255, false, false, false},
    {"t2p5",    1, 32, 10, 20, 0,  0, 0, 0,    32347, 128, 255, false, false, false},
    {"t3",      2, 32, 12, 24, 0,  0, 0, 0,    32347, 128, 255, false, false, false},
    {"t3p5",    3, 24, 6,  12, 16, 2, 1, 4,    5376,  21,  42,  true,  true,  false},
    {"t4",      4, 32, 8,  16, 16, 2, 1, 4,    7296,  28,  57,  true,  false, false},
    {"t5",      5, 32, 8,  16, 24, 3, 4, 7,    29312, 114, 229, true,  false, false},
    {"t6",      6, 32, 8,  16, 32, 4, 4, 3,    28800, 112, 225, true,  false, false},
    {"plain8",  7, 0,  0,  0,  0,  0, 0, 0,    32768, 128, 255, false, false, true},
}};

// Spec §2.3.3 z_ct table: q - z_ct must stay inside int8 for every decodable q.
static_assert(kFitqCodeInfo[3].q_max == 1 * 30 + 4 * 3, "t3p5 q range 0..42 (q2 coarse <= 30, fine <= 3)");
static_assert(kFitqCodeInfo[4].q_max == 1 * 45 + 4 * 3, "t4 q range 0..57 (q3 coarse <= 45)");
static_assert(kFitqCodeInfo[5].q_max == 4 * 45 + 7 * 7, "t5 q range 0..229");
static_assert(kFitqCodeInfo[6].q_max == 4 * 45 + 3 * 15, "t6 q range 0..225");
static_assert(kFitqCodeInfo[3].z - 0 <= 128 && kFitqCodeInfo[3].q_max - kFitqCodeInfo[3].z <= 127, "t3p5 z_ct");
static_assert(kFitqCodeInfo[4].q_max - kFitqCodeInfo[4].z <= 127 && kFitqCodeInfo[4].z <= 128, "t4 z_ct");
static_assert(kFitqCodeInfo[5].q_max - kFitqCodeInfo[5].z <= 127 && kFitqCodeInfo[5].z <= 128, "t5 z_ct");
static_assert(kFitqCodeInfo[6].q_max - kFitqCodeInfo[6].z <= 127 && kFitqCodeInfo[6].z <= 128, "t6 z_ct");
static_assert(32 * 16 == 64 * 8 && 32 * 12 == 64 * 6 && 32 * 20 == 64 * 10 && 32 * 24 == 64 * 12,
              "B_c = 32 * WC = 64 * KS (one 256-value ring per tile)");

// Packed trellis codes + plain8 (GEMV / NAX kernels). Int8Row / others => nullptr.
const FitqCodeInfo* fitq_code_info(FitqCode code) noexcept;

// Streams bytes of an [n, k] FITQ matrix (packed: (n/16)*(k/16)*W*4; plain8: n*k).
uint64_t fitq_weight_bytes(FitqCode code, uint32_t n, uint32_t k) noexcept;

// =====================================================================================================================
// Options / rollback flags
// =====================================================================================================================
struct FitqOpts {
    bool nax        = true;   // !DYNAMO_NO_P6B_FITQ_NAX
    bool u8direct   = true;   // !DYNAMO_NO_P6B_FITQ_U8DIRECT
    bool opt        = true;   // !DYNAMO_NO_P6B_FITQ_OPT
    bool a8_prefill = false;  // DYNAMO_P6_A8_PREFILL
    bool gemv_ro1   = true;   // !DYNAMO_NO_P6H_GEMV_RO1: rot_out == 1 packed GEMV via the barrier-free dyn_fitq_gemv_ro1_* (0-bit)
    bool bm16       = true;   // !DYNAMO_NO_P6H_NAX_BM16: linear() uses the BM=16 tile for rot_out == 1 when M <= 64
    // P6V integration switches (consumed by the model graph; FitqKernels' own dispatch never reads them).
    bool p6v_dense_dec = true;  // !DYNAMO_NO_P6V_FITQ_DENSE_DEC (| _FITQ_DENSE)
    bool p6v_moe_dec   = true;  // !DYNAMO_NO_P6V_FITQ_MOE_DEC
    bool p6v_moe_pf    = true;  // !DYNAMO_NO_P6V_FITQ_MOE_PF (| DYNAMO_NO_P6V_MOE_PREFILL)
    bool p6v_dense_nax = true;  // !DYNAMO_NO_P6V_FITQ_DENSE_NAX (| _FITQ_NAX)
    bool p6v_fv        = true;  // !DYNAMO_NO_P6V_FITQ_FV
};

FitqOpts fitq_opts_from_env() noexcept;

inline constexpr uint32_t kFitqNaxMinRows = kMaxTokensPerStep + 1;  // M > 8 => NAX (unless rolled back)
inline constexpr uint32_t kFitqA8MinRows  = 64;                     // spec §1.6 rule 2
inline constexpr uint32_t kFitqA8Block    = 256;                    // activation-scale block b_x (FITQ)

// =====================================================================================================================
// Kernel table
// =====================================================================================================================
enum class FitqKernel : uint32_t {
    // dyn_fitq_rot.metal (STRICT)
    RotIn32, RotIn64, RotIn128, RotIn256, RotIn2048,
    RotOut32, RotOut64, RotOut128, RotOut256, RotOut2048,
    // dyn_fitq_gemv.metal (STRICT)
    GemvT2, GemvT2p5, GemvT3, GemvT3p5, GemvT4, GemvT5, GemvT6, GemvPlain8,
    GemvCombine,
    DecodeT2, DecodeT2p5, DecodeT3, DecodeT3p5, DecodeT4, DecodeT5, DecodeT6,
    // dyn_fitq_moe.metal (STRICT)
    MoeGateUpT2, MoeGateUpT2p5, MoeGateUpT3, MoeGateUpT3p5, MoeGateUpT4, MoeGateUpT5, MoeGateUpT6, MoeGateUpPlain8,
    MoeDownT2, MoeDownT2p5, MoeDownT3, MoeDownT3p5, MoeDownT4, MoeDownT5, MoeDownT6, MoeDownPlain8,
    MoeCombine,
    MoeDecodePlan,
    MoeGateUpSkT2, MoeGateUpSkT2p5, MoeGateUpSkT3, MoeGateUpSkT3p5, MoeGateUpSkT4, MoeGateUpSkT5, MoeGateUpSkT6,
    MoeGateUpSkPlain8,
    MoeGateUpCombine,
    MoeRotDown,
    MoeDownPrerotT2, MoeDownPrerotT2p5, MoeDownPrerotT3, MoeDownPrerotT3p5, MoeDownPrerotT4, MoeDownPrerotT5,
    MoeDownPrerotT6, MoeDownPrerotPlain8,
    // dyn_fitq_gather.metal (STRICT)
    Int8RowGather, Int8RowPleGather,
    // dyn_fitq_rot_prefill.metal (FAST)
    RotInPrefill32, RotInPrefill64, RotInPrefill128, RotInPrefill256, RotInPrefill2048,
    RotInPrefillA8_256, RotInPrefillA8_2048,
    // dyn_fitq_gemm_nax.metal (FAST)
    GemmNaxT2, GemmNaxT2p5, GemmNaxT3, GemmNaxT3p5, GemmNaxT4, GemmNaxT5, GemmNaxT6, GemmNaxPlain8,
    GemmNaxPlain8U8Direct,
    GemmNaxA8T2, GemmNaxA8T2p5, GemmNaxA8T3, GemmNaxA8T3p5, GemmNaxA8T4, GemmNaxA8T5, GemmNaxA8T6, GemmNaxA8Plain8,
    // dyn_fitq_moe_prefill_nax.metal (FAST)
    MoePrefillScan, MoePrefillBucket, MoePrefillGather, MoePrefillRotDown, MoePrefillCombine,
    MoePrefillGateUpT2, MoePrefillGateUpT2p5, MoePrefillGateUpT3, MoePrefillGateUpT3p5, MoePrefillGateUpT4,
    MoePrefillGateUpT5, MoePrefillGateUpT6, MoePrefillGateUpPlain8,
    MoePrefillDownT2, MoePrefillDownT2p5, MoePrefillDownT3, MoePrefillDownT3p5, MoePrefillDownT4,
    MoePrefillDownT5, MoePrefillDownT6, MoePrefillDownPlain8,
    // dyn_nax_probe.metal (FAST, metal4.0) + dyn_nax_probe_i2.metal (metal4.1 opt-in; absent from a 4.0 build)
    ProbeBfI8, ProbeBfU8, ProbeBfI4, ProbeBfU4, ProbeI8I8, ProbeI8I4,
    ProbeBfI2, ProbeBfU2, ProbeI8I2,
    // Phase H: dyn_fitq_gemv.metal rot_out == 1 GEMV (STRICT) + dyn_fitq_gemm_nax.metal BM=16 x BN=64 tile (FAST)
    GemvRo1T2, GemvRo1T2p5, GemvRo1T3, GemvRo1T3p5, GemvRo1T4, GemvRo1T5, GemvRo1T6,
    GemmNaxBm16T2, GemmNaxBm16T2p5, GemmNaxBm16T3, GemmNaxBm16T3p5, GemmNaxBm16T4, GemmNaxBm16T5, GemmNaxBm16T6,
    GemmNaxBm16Plain8,
    Count
};

inline constexpr size_t kFitqKernelCount = static_cast<size_t>(FitqKernel::Count);

const char* fitq_kernel_name(FitqKernel k) noexcept;

// Kernel for a given code within a per-code family (base = the T2 member, e.g. FitqKernel::GemvT2).
FitqKernel fitq_code_kernel(FitqKernel t2_member, FitqCode code) noexcept;

// =====================================================================================================================
// Shader parameter PODs (byte-identical to the `constant` structs in shaders/common/dyn_fitq*.metal)
// =====================================================================================================================
struct FitqRotParams {  // DynFitqRotParams
    uint32_t rows = 0, cols = 0, x_stride = 0, out_stride = 0, flags = 0, pad0 = 0, pad1 = 0, pad2 = 0;
};
inline constexpr uint32_t kFitqRotSigns  = 1u;  // apply sign bits
inline constexpr uint32_t kFitqRotOutF32 = 2u;  // rot_out: FP32 output

struct FitqGemvParams {  // DynFitqGemvParams
    uint32_t N = 0, K = 0, R = 0, x_stride = 0, y_stride = 0, rot_out = 128, split_k = 1, flags = 0;
    float    unit = 1.0f;
    uint32_t pad0 = 0, pad1 = 0, pad2 = 0;
};
inline constexpr uint32_t kFitqGemvOutF32   = 1u;
inline constexpr uint32_t kFitqGemvResidual = 2u;

struct FitqDecodeParams {  // DynFitqDecodeParams
    uint32_t N = 0, K = 0, pad0 = 0, pad1 = 0;
};

struct FitqMoeParams {  // DynFitqMoeParams
    uint32_t R = 0, top_k = 0, N = 0, K = 0, x_stride = 0, act = 1, ct = 0, out_stride = 0;
};

struct FitqGatherParams {  // DynFitqGatherParams
    uint32_t tokens = 0, dim = 0, table_rows = 0, copies = 1, out_stride = 0, pad0 = 0, pad1 = 0, pad2 = 0;
};

struct FitqNaxParams {  // DynFitqNaxParams
    uint32_t M = 0, N = 0, K = 0, x_stride = 0, y_stride = 0, rot_out = 128, flags = 0, pad0 = 0;
    float    unit = 1.0f;
    uint32_t pad1 = 0, pad2 = 0, pad3 = 0;
};

struct FitqMoeNaxParams {  // DynFitqMoeNaxParams
    uint32_t n_assign = 0, top_k = 0, N = 0, K = 0, x_stride = 0, act = 1, ct = 0, out_stride = 0;
    uint32_t tokens = 0, n_experts = 0, max_tiles = 0, grid_y_gu = 0;
    uint32_t grid_y_dn = 0, pad0 = 0, pad1 = 0, pad2 = 0;
};

struct FitqProbeParams {  // DynNaxProbeParams
    uint32_t M = 0, N = 0, K = 0, pad0 = 0;
};

// Routed-expert weight reference (host twin of `DynFitqExpertRef`): raw GPU addresses (BufferView::gpu_addr).
struct FitqExpertRef {
    uint64_t streams   = 0;  // packed streams (or plain8 u8) of this expert matrix
    uint64_t s_row     = 0;  // fp16 [N]
    uint64_t out_signs = 0;  // u32 [ceil(N/32)] (rot_out = 128)
    uint64_t sign_in   = 0;  // down: per-expert σ_down bits (block 256); gate_up: unused (0)
    float    unit      = 1.0f;
    uint32_t ct        = 0;  // code-type index (FitqCodeInfo::ct); dispatches of other codes skip this expert
};
static_assert(sizeof(FitqExpertRef) == 40, "FitqExpertRef must match DynFitqExpertRef (40 B)");
static_assert(offsetof(FitqExpertRef, unit) == 32 && offsetof(FitqExpertRef, ct) == 36, "DynFitqExpertRef layout");

// Adapters from the public per-expert-matrix PODs (include/dynamo/kernels.hpp `FitqMoeArgs` / `FitqMoeNaxArgs`
// describe ONE expert matrix: code + streams + s_row + out_signs + unit) to a routed-expert table entry.
// `sign_in` (down: σ_down,e bits) is not part of the public PODs and is passed separately.
FitqExpertRef fitq_expert_ref(const FitqMoeArgs& a, const BufferView& sign_in = BufferView{}) noexcept;
FitqExpertRef fitq_expert_ref(const FitqMoeNaxArgs& a, const BufferView& sign_in = BufferView{}) noexcept;

// NAX MoE tile (one grouped-GEMM M tile of one expert over the sorted assignment list).
struct FitqMoeTile {
    uint32_t expert = 0, row0 = 0, nrows = 0, pad = 0;
};
inline constexpr uint32_t kFitqNaxBM = 64;   // NAX M tile
inline constexpr uint32_t kFitqNaxBN = 128;  // NAX N tile (= rot_out block)
inline constexpr uint32_t kFitqNaxBM16 = 16;  // small-M tile (gemm_nax_bm16)
inline constexpr uint32_t kFitqNaxBN64 = 64;
inline constexpr uint32_t kFitqGemvRo1Rows = 64;  // output rows per dyn_fitq_gemv_ro1 threadgroup

// =====================================================================================================================
// Composite argument PODs (internal extensions of include/dynamo/kernels.hpp FitqRotInArgs / FitqGemvArgs /
// FitqGatherArgs / FitqGemmNaxArgs where the public PODs lack fields)
// =====================================================================================================================
struct FitqWeight {
    FitqCode   code = FitqCode::Unknown;
    BufferView streams;    // packed streams | plain8 u8 [n, k]
    BufferView s_row;      // fp16 [n]
    BufferView out_signs;  // u32 [ceil(n/32)] (rot_out == 128)
    uint32_t   n = 0, k = 0;
    uint32_t   rot_out = 128;
    float      unit = 1.0f;
};

// A8 activation tensors (spec §1.6): q int8 [M, x_stride], s_x FP32 [M, K/256], qsum int32 [M, K/256].
struct FitqA8Act {
    BufferView q, s_x, qsum;
    uint32_t   x_stride = 0;
};

struct FitqGemmNaxA8Args {
    FitqWeight w;
    FitqA8Act  act;
    BufferView y;
    uint32_t   rows = 0, y_stride = 0;
    bool       out_f32 = false;
};

// y[M, n] = W (σ_out Ĥ_rot_out) applied to x' = Ĥ_rot_in(σ_in ⊙ x) for BF16 x — the routed entry point.
//   M <= 8 or !opts.nax : STRICT rot_in -> rows-exact GEMV in <= 8-row chunks (bitwise == 1-row decode)
//   M >= 64 && a8       : FAST rot_in_prefill_a8 -> gemm_nax_a8
//   else                : FAST rot_in_prefill -> gemm_nax (plain8: u8direct when opts.u8direct && k % 128 == 0)
struct FitqLinearArgs {
    FitqWeight w;
    BufferView x;          // BF16 [rows, x_stride] (unrotated)
    BufferView sign_in;    // u32 sign bits [ceil(k/32)] (rot_in > 1)
    BufferView y;          // BF16 | FP32 [rows, y_stride]
    BufferView workspace;  // >= fitq_linear_workspace_bytes(rows, k, n, split_k)
    uint32_t   rows = 0, x_stride = 0, y_stride = 0;
    uint32_t   rot_in = 2048;  // 32 | 64 | 128 | 256 | 2048
    uint32_t   split_k = 1;    // STRICT GEMV split (fixed per shape at load, never from rows)
    bool       out_f32 = false;
};

uint64_t fitq_linear_workspace_bytes(uint32_t rows, uint32_t k, uint32_t n, uint32_t split_k) noexcept;

// Routed MoE (decode or prefill), one code bucket per dispatch family:
//   gate_up: fused [2I, D] (gate rows 0..I-1, up rows I..2I-1), rot_out 128, input x' = Ĥ_2048(σ_gu ⊙ x)
//   h      = rA(rA(act(g)) * u),  g = rA(gate), u = rA(up)       act = SiLU | GELU-tanh   (FP32 math)
//   down   : [D, I], input h' = Ĥ_256(σ_down,e ⊙ h) (per-expert signs), y_e = rA(rA(W_d h') * w_e)
//   out[t] = rA(Σ_{slot j ascending} y_e(t, j))
struct FitqMoeRoutedArgs {
    BufferView        x;           // BF16 [tokens, x_stride] (unrotated MoE input)
    BufferView        sign_gu;      // u32 sign bits for the gate_up input rotation (rot_in = rot_gu)
    BufferView        ids;          // I32 [tokens, top_k] expert ids
    BufferView        weights;      // BF16 [tokens, top_k] routing weights
    BufferView        gate_up_refs; // FitqExpertRef [n_experts] (gate_up matrices)
    BufferView        down_refs;    // FitqExpertRef [n_experts] (down matrices, sign_in = σ_down,e)
    BufferView        out;          // BF16 [tokens, out_stride]
    BufferView        workspace;    // >= fitq_moe_workspace_bytes(...)
    const FitqExpertRef* host_gate_up = nullptr;  // host copies (code buckets / tile building), [n_experts]
    const FitqExpertRef* host_down    = nullptr;
    const int32_t*       host_ids     = nullptr;  // [tokens, top_k] (NAX path tile building)
    uint32_t          tokens = 0, top_k = 8, n_experts = 0;
    uint32_t          d_model = 0, d_ff = 0;
    uint32_t          x_stride = 0, out_stride = 0;
    uint32_t          rot_gu = 2048;
    FitqMoeActivation act = FitqMoeActivation::SiluSwiglu;
};

uint64_t fitq_moe_workspace_bytes(uint32_t tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff,
                                  uint32_t n_experts = 256) noexcept;

// GPU-driven NAX MoE prefill (zero host sync / CPU tile planning). If `skip_combine`, caller consumes
// `out_y_sorted` + `out_inv` via a model-specific combiner (e.g., adding shared expert + HcWrite).
struct FitqMoeNaxGpuArgs {
    BufferView        x;             // BF16 [tokens, x_stride]
    BufferView        sign_gu;       // u32 sign bits
    BufferView        ids;           // I32 [tokens, top_k]
    BufferView        weights;       // BF16 [tokens, top_k]
    BufferView        gate_up_refs;  // FitqExpertRef [n_experts]
    BufferView        down_refs;     // FitqExpertRef [n_experts]
    BufferView        out;           // BF16 [tokens, out_stride] (unused if skip_combine)
    BufferView        workspace;     // >= fitq_moe_workspace_bytes(tokens, top_k, d_model, d_ff, n_experts)
    uint32_t          tokens = 0, top_k = 8, n_experts = 256;
    uint32_t          d_model = 0, d_ff = 0;
    uint32_t          x_stride = 0, out_stride = 0;
    uint32_t          rot_gu = 2048;
    uint32_t          ct_mask_gu = 0xFFu, ct_mask_dn = 0xFFu;
    FitqMoeActivation act = FitqMoeActivation::SiluSwiglu;
    bool              skip_combine = false;
};

uint64_t fitq_moe_decode_ws_bytes(uint32_t max_rows, uint32_t top_k, uint32_t d_ff, uint32_t split_k) noexcept;

// Fast STRICT rows-exact MoE decode (P = rows * top_k <= 128, P6b optimization):
// Expert-grouped GPU plan + indirect CT dispatches + gate_up split-K + single rot_down + low-TG-mem down_prerot.
struct FitqMoeDecodeFastArgs {
    BufferView        x_rot;         // FP32 [rows, x_stride]
    BufferView        ids;           // I32 [rows, top_k]
    BufferView        weights;       // BF16 [rows, top_k]
    BufferView        gate_up_refs;  // FitqExpertRef [n_experts]
    BufferView        down_refs;     // FitqExpertRef [n_experts]
    BufferView        h;             // BF16 [rows * top_k, d_ff]
    BufferView        y;             // BF16 [rows * top_k, d_model]
    BufferView        workspace;     // >= fitq_moe_decode_ws_bytes(rows, top_k, d_ff, split_k)
    uint32_t          rows = 0, top_k = 8, d_model = 0, d_ff = 0, x_stride = 0;
    uint32_t          split_k = 1;
    uint32_t          ct_mask_gu = 0xFFu, ct_mask_dn = 0xFFu;
    FitqMoeActivation act = FitqMoeActivation::SiluSwiglu;
};

// Decode-path routed MoE pieces (R <= 8 rows, x' already rotated FP32).
struct FitqMoeDecodeArgs {
    BufferView        refs;       // FitqExpertRef table (gate_up or down)
    BufferView        x_rot;      // gate_up: FP32 x' [R, x_stride]
    BufferView        h;          // BF16 [R * top_k, d_ff]
    BufferView        ids;        // I32 [R, top_k]
    BufferView        weights;    // BF16 [R, top_k]
    BufferView        y;          // BF16 [R * top_k, d_model]
    BufferView        out;        // BF16 [R, out_stride]
    uint32_t          rows = 0, top_k = 8, d_model = 0, d_ff = 0, x_stride = 0, out_stride = 0;
    FitqMoeActivation act = FitqMoeActivation::SiluSwiglu;
};

// Grouped NAX prefill MoE pieces (sorted assignments; host-built tiles per code, see fitq_build_moe_plan()).
struct FitqMoePlan {
    uint32_t n_assign = 0;     // valid assignments (ids outside [0, n_experts) are dropped: inv = 0xFFFFFFFF)
    uint32_t n_tiles_gu[8] = {};  // gate_up tiles per code-type index (grouped by the expert's gate_up code)
    uint32_t off_gu[8] = {};      // first gate_up tile of each code
    uint32_t n_tiles_dn[8] = {};  // down tiles per code-type index (grouped by the expert's down code)
    uint32_t off_dn[8] = {};
};
// Deterministic expert bucketing: assignment a = t*top_k + j, sorted by (expert, a) (counting sort); tiles of
// <= kFitqNaxBM rows never straddle experts. `sorted`, `row_expert`, `inv`, `tiles_gu`, `tiles_dn` must each hold
// tokens*top_k entries. Production callers may build the same plan on the GPU (code key = FitqExpertRef::ct).
void fitq_build_moe_plan(const int32_t* ids, uint32_t tokens, uint32_t top_k, const FitqExpertRef* gu_refs,
                         const FitqExpertRef* dn_refs, uint32_t n_experts, uint32_t* sorted, uint32_t* row_expert,
                         uint32_t* inv, FitqMoeTile* tiles_gu, FitqMoeTile* tiles_dn, FitqMoePlan* plan);

// =====================================================================================================================
// NAX silicon probe families (port of the #105 harness)
// =====================================================================================================================
enum class FitqProbeFamily : uint32_t { BfI8 = 0, BfU8, BfI4, BfU4, I8I8, I8I4, BfI2, BfU2, I8I2 };

// =====================================================================================================================
// FitqKernels
// =====================================================================================================================
class FitqKernels final {
public:
    // Parses the env flags (fitq_opts_from_env). No pipeline is built here (lazy, once per kernel).
    Status init(MetalDevice& dev);
    Status init(MetalDevice& dev, const FitqOpts& opts);

    const FitqOpts& opts() const noexcept { return opts_; }
    void            set_opts(const FitqOpts& o) noexcept { opts_ = o; }

    Status pipeline(FitqKernel k, MetalPipeline* out);
    bool   has_kernel(FitqKernel k);  // false when absent from the loaded metallib (e.g. metal4.1-only probes)

    // ---------------- STRICT (dyn_fitq_rot / gemv / moe / gather) ----------------
    Status rot_in(MetalCommandStream& s, const FitqRotInArgs& a);  // x BF16 -> x_rot FP32
    Status rot_out(MetalCommandStream& s, const FitqRotOutArgs& a, bool out_f32 = false);  // FP32 -> BF16 | FP32
    Status gemv(MetalCommandStream& s, const FitqGemvArgs& a);   // R <= 8; split_k > 1 => + combine (own barrier)
    Status decode_tiles(MetalCommandStream& s, FitqCode code, const BufferView& streams, const BufferView& out_u8,
                        uint32_t n, uint32_t k);
    Status moe_gate_up(MetalCommandStream& s, const FitqMoeDecodeArgs& a, FitqCode code);
    Status moe_down(MetalCommandStream& s, const FitqMoeDecodeArgs& a, FitqCode code);
    Status moe_combine(MetalCommandStream& s, const FitqMoeDecodeArgs& a);
    Status moe_decode_fast(MetalCommandStream& s, const FitqMoeDecodeFastArgs& a);
    Status gather(MetalCommandStream& s, const FitqGatherArgs& a);  // ids I32 [rows]; hc_streams copies
    Status ple_gather(MetalCommandStream& s, const FitqGatherArgs& a, uint32_t heads);  // ids I32 [rows, heads]

    // ---------------- FAST (dyn_fitq_rot_prefill / gemm_nax / moe_prefill_nax) ----------------
    Status rot_in_prefill(MetalCommandStream& s, const FitqRotInArgs& a);  // -> x_bf16 = rA(x') + row_sums
    Status rot_in_prefill_a8(MetalCommandStream& s, const FitqRotInArgs& a, const FitqA8Act& act);
    Status gemm_nax(MetalCommandStream& s, const FitqGemmNaxArgs& a, bool out_f32 = false, uint32_t x_stride = 0,
                    uint32_t y_stride = 0);
    Status gemm_nax_a8(MetalCommandStream& s, const FitqGemmNaxA8Args& a);
    // BM=16 x BN=64 small-M tile (rot_out == 1 only; same operands / epilogue as gemm_nax, never the u8direct form).
    Status gemm_nax_bm16(MetalCommandStream& s, const FitqGemmNaxArgs& a, bool out_f32 = false, uint32_t x_stride = 0,
                         uint32_t y_stride = 0);
    Status moe_nax_gpu(MetalCommandStream& s, const FitqMoeNaxGpuArgs& a, BufferView* out_y_sorted = nullptr,
                       BufferView* out_inv = nullptr);

    // ---------------- Routed composites (honor FitqOpts) ----------------
    Status linear(MetalCommandStream& s, const FitqLinearArgs& a);
    Status moe(MetalCommandStream& s, const FitqMoeRoutedArgs& a);

    // ---------------- NAX silicon probe: C[M,N] = A[M,K] . B[N,K]^T (64x64x4 NT tiles) ----------------
    Status nax_probe(MetalCommandStream& s, FitqProbeFamily fam, const BufferView& a, const BufferView& b,
                     const BufferView& c, uint32_t m, uint32_t n, uint32_t k);

private:
    Status moe_decode_chunk(MetalCommandStream& s, const FitqMoeRoutedArgs& a, uint32_t t0, uint32_t rows,
                            uint32_t ct_mask_gu, uint32_t ct_mask_dn);
    Status moe_nax(MetalCommandStream& s, const FitqMoeRoutedArgs& a);
    Status dispatch(MetalCommandStream& s, FitqKernel k, uint32_t gx, uint32_t gy, uint32_t threads,
                    const BufferView* bufs, uint32_t nbufs, const void* params, uint32_t param_bytes);

    MetalDevice*                                dev_ = nullptr;
    FitqOpts                                    opts_{};
    std::array<MetalPipeline, kFitqKernelCount> pipes_{};
    std::array<uint8_t, kFitqKernelCount>       state_{};  // 0 = unresolved, 1 = ok, 2 = missing
};

}  // namespace dynamo

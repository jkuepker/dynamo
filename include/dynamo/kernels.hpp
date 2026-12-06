#pragma once

// include/dynamo/kernels.hpp — Frozen v2 family-agnostic Metal 4 kernel dispatch contracts.
//
// Implemented in `src/kernels/` (`dynamo_kernels_common`): per-family `.metallib` resolution + pipeline
// cache (`kernel_library.mm`) and shared `dyn_*` kernels from `shaders/common/` (M2: sampler, dense, norm).
//
// Family-specific dispatch structs live with their family, never here:
//   - Inkling2: `src/models/inkling2/kernels/inkling2_kernels.hpp` (`namespace dynamo::inkling2`)
//   - Qwen4:    `src/models/qwen4/kernels/`                        (`namespace dynamo::qwen4`)
//
// CRITICAL HARDWARE & NUMERICS RULES (AGENTS.md §1.4, §4):
//   1. Metal 4 NAX (`mpp::tensor_ops::matmul2d`): `bfloat` pairs only with `bfloat`/`int8`/`int4`/`int2`;
//      `fp4_e2m1`/`fp8_e4m3` pair ONLY with `half`/`fp4`/`fp8`. Activations cast to `half` for FP4/FP8
//      NAX carry a range guard (|x| <= 65504). Accumulate in `float`, store `bfloat`. Never TF32.
//   2. `exact_rows = true` (G0 invariant) guarantees row `t` of an `R`-row verify pass
//      (`R = 1..kMaxTokensPerStep`) is bit-identical to a 1-row decode step at `pos0 + t`.
//   3. NVFP4 global scale MUST preserve exact converter ULP order: `(amax * 2688.0f / denom) / 2688.0f`.
//   4. Greedy tie-break is the lowest token id; sampled (`T > 0`) paths apply the family softcap (if any)
//      BEFORE temperature / top-p.

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace dynamo {

// Quantized weight handle passed into dispatchers (wraps any tier: BF16, P12, FP8, NVFP4, MXFP8,
// EXL3, FP8_Block128).
struct QuantWeightView {
    BufferView data;         // Main weight payload (BF16, P12_CODES, FP8_E4M3, or FP4_E2M1_PACKED)
    BufferView scales;       // Block scales (FP8_E4M3 g16, UE8M0 g32, F32 per-row, F32 block-128 scale_inv, or P12_AUX)
    BufferView amax;         // Per-expert / per-subtensor F32 amax (NVFP4 only)
    QuantKind  quant_kind    = QuantKind::None;
    uint32_t   rows          = 0;
    uint32_t   cols          = 0;
    uint16_t   group_size    = 0;
    float      outer_denom   = 2688.0f; // NVFP4 outer scale denominator: 6 (E2M1 max) * 448 (E4M3 max)
};

// ============================================================================
// Common (`dyn_*`) kernel library plumbing
// ============================================================================
// Environment variable naming the directory that holds `<family>.metallib` (also exported to every
// ctest by CMake). Precedence used by `resolve_metallib_path`:
//   1. EngineConfig::metallib_path (explicit `--metallib <file>`)
//   2. EngineConfig::metallib_dir / metallib_name (`--metallib-dir`)
//   3. $DYNAMO_METALLIB_DIR / metallib_name
//   4. DYNAMO_DEFAULT_METALLIB_DIR (compile-time build dir) / metallib_name
inline constexpr const char* kMetallibDirEnv = "DYNAMO_METALLIB_DIR";

// Resolve the `.metallib` a family engine loads. `metallib_name` is ModelDefaults::metallib_name
// (e.g. "inkling2.metallib" | "qwen4.metallib"). Implemented in `src/kernels/kernel_library.mm`.
Status resolve_metallib_path(const EngineConfig& cfg,
                             std::string_view metallib_name,
                             std::string* out_path);

// Shared `dyn_*` dispatch structs (dense BF16 GEMV, norms, sampler with softcap function constant)
// are added here in M2 together with their G0 tests (`tests/test_kernels_common.mm`).

// ============================================================================
// Shared FITQ / WHT / DynamoQ Kernel POD Arguments (Phase B/C)
// ============================================================================
enum class FitqMoeActivation : uint8_t {
    GeluTanh   = 0,
    SiluSwiglu = 1,
};

enum class FitqEpilogueMode : uint8_t {
    Store    = 0,
    Residual = 1,
    HcWrite  = 2,
};

struct FitqRotInArgs {
    BufferView x;          // BF16 [R, K]
    BufferView sign_bits;  // u32 bit-packed +/-1 signs [ceil(K/32)]
    BufferView x_rot;      // FP32 [R, K]
    BufferView x_bf16;     // Optional BF16 [R, K] staged for NAX
    BufferView row_sums;   // Optional FP32 [R] sum_k rA(x'_k) for NAX zero-point correction
    uint32_t   rows        = 0;
    uint32_t   cols        = 0;
    uint32_t   rot_in      = 2048;
    uint32_t   x_stride    = 0;
    uint32_t   out_stride  = 0;
};

struct FitqRotOutArgs {
    BufferView y_rot;      // FP32 or BF16 [R, N]
    BufferView out_signs;  // u32 bit-packed +/-1 signs
    BufferView out;        // BF16 [R, N]
    uint32_t   rows        = 0;
    uint32_t   cols        = 0;
    uint32_t   rot_out     = 128;
};

struct FitqGemvArgs {
    FitqCode         code          = FitqCode::Unknown;
    FitqEpilogueMode epilogue      = FitqEpilogueMode::Store;
    BufferView       streams;      // Packed trellis streams or Plain8 u8 bytes
    BufferView       s_row;        // FP16 [N]
    BufferView       out_signs;    // Optional u32 [ceil(N/32)] when rot_out > 1
    BufferView       x_rot;        // FP32 [R, x_stride]
    BufferView       y;            // BF16 [R, y_stride] or FP32 logits when out_f32 == true
    BufferView       part;         // Split-K partials [split_k, R, N] FP32
    BufferView       hc_beta;      // Optional [R, streams] for HcWrite
    uint32_t         rows          = 0; // 1..kMaxTokensPerStep
    uint32_t         n             = 0;
    uint32_t         k             = 0;
    uint32_t         rot_out       = 128;
    uint32_t         split_k       = 1;
    uint32_t         x_stride      = 0;
    uint32_t         y_stride      = 0;
    float            unit          = 1.0f;
    bool             out_f32       = false;
};

struct FitqMoeArgs {
    FitqCode          code         = FitqCode::Unknown;
    FitqMoeActivation activation   = FitqMoeActivation::SiluSwiglu;
    BufferView        streams;
    BufferView        s_row;
    BufferView        out_signs;
    BufferView        x_rot;
    BufferView        out;
    BufferView        expert_ids;
    uint32_t          rows         = 0;
    uint32_t          n            = 0;
    uint32_t          k            = 0;
    uint32_t          rot_out      = 128;
    float             unit         = 1.0f;
};

struct FitqGatherArgs {
    BufferView u8_table;   // INT8Row u8 payload
    BufferView scales;     // INT8Row FP16 scales
    BufferView ids;        // int32 token/ngram ids
    BufferView out;        // BF16 output
    uint32_t   rows        = 0;
    uint32_t   dim         = 0;
    uint32_t   hc_streams  = 1;
};

struct FitqGemmNaxArgs {
    FitqCode   code        = FitqCode::Unknown;
    BufferView streams;
    BufferView s_row;
    BufferView out_signs;
    BufferView x_bf16;     // BF16 [R, K] rotated activations
    BufferView row_sums;   // FP32 [R] sum_k rA(x'_k)
    BufferView y;          // BF16 [R, N]
    uint32_t   rows        = 0;
    uint32_t   n           = 0;
    uint32_t   k           = 0;
    uint32_t   rot_out     = 128;
    float      unit        = 1.0f;
    bool       u8_direct   = false;
};

struct FitqMoeNaxArgs {
    FitqCode          code         = FitqCode::Unknown;
    FitqMoeActivation activation   = FitqMoeActivation::SiluSwiglu;
    BufferView        streams;
    BufferView        s_row;
    BufferView        out_signs;
    BufferView        x_bf16;
    BufferView        row_sums;
    BufferView        out;
    BufferView        bucket_offsets;
    BufferView        bucket_experts;
    BufferView        bucket_rows;
    uint32_t          total_assign = 0;
    uint32_t          num_buckets  = 0;
    uint32_t          n            = 0;
    uint32_t          k            = 0;
    uint32_t          rot_out      = 128;
    float             unit         = 1.0f;
};

} // namespace dynamo

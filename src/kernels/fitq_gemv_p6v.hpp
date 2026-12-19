#pragma once

// src/kernels/fitq_gemv_p6v.hpp — Phase V FITQ dense-decode GEMV (lane p6v-fitq-dense-dec): host wrapper for
// shaders/common/dyn_fitq_gemv_p6v.metal (STRICT, rows-exact R = 1..8). G0 + ABBA: tests/test_fitq_p6v_dense_dec.mm.
//
//   gemv()            rot_out = 128 GEMV for every FITQ code (t2 .. t6, plain8), Store | Residual | FP32 | fused HcWrite
//                     (gdn_out / attn_o: replaces `FitqKernels::gemv` + barrier + `qw4_hc_write`).
//   lm_head_logits()  plain8 rot_out = 1 FP32 logits [R, N] (same logit expression as lm_head_argmax()).
//   lm_head_argmax()  fused plain8 lm_head + greedy argmax (lowest id on ties, NaN never wins; == logits + argmax 0-bit),
//                     no [R, N] FP32 logits round trip.
//
// Kernel routing is monomorphic per row bound: R = 1 -> *_r1, 2 -> *_r2, 3..4 -> *_r4, 5..8 -> *_r8.
// The K partition (plan: split S across threadgroups x KI simdgroups per row tile) is a function of (code, N, K) and
// the loaded pipelines ONLY — never of R — so row r of an R-row dispatch is 0-bit identical to the 1-row dispatch.
// S > 1 is combined inside the same dispatch by the last-arriving threadgroup of each 128-row block (no combine
// dispatch / barrier). Workspace (`fitq_p6v_*_workspace_bytes`) holds the self-resetting arrival counters (MUST be
// zeroed once after allocation: `clear_workspace()` or a host memset) + split partials. Two dispatches that may run
// concurrently (no stage barrier between them) must use DISJOINT workspaces.
//
// Numerics vs FitqKernels::gemv (dyn_fitq_gemv.metal): identical decoded codes, centre, unit / s_row / σ_out / WHT /
// BF16 epilogue rounding; the FP32 dot-product association differs (K partition; plain8 float4 chunk order), so outputs
// match the strict GEMV to FP32 rounding (rel_l2 ~1e-7 on FP32 outputs), not bitwise.
//
// Family-agnostic (AGENTS.md §2.3): no model constants; HcWrite geometry (hc_count, strides) flows in via the args.
// Rollback flag (AGENTS.md §7): DYNAMO_NO_P6V_FITQ_DENSE=1 => `fitq_p6v_enabled_from_env()` returns false (callers
// keep FitqKernels::gemv + hc_write / logits + argmax).

#include "kernels/fitq_kernels.hpp"

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace dynamo {

// Host twin of `DynFitqP6vParams` (64 B).
struct FitqP6vParams {
    uint32_t N = 0, K = 0, R = 0, x_stride = 0, y_stride = 0, flags = 0, split_k = 1, ksplit = 1;
    float    unit = 1.0f;
    uint32_t hc_count = 0, hc_x_stride = 0, inj_stride = 0, n_blocks = 0, pad0 = 0, pad1 = 0, pad2 = 0;
};
static_assert(sizeof(FitqP6vParams) == 64, "FitqP6vParams must match DynFitqP6vParams (64 B)");

inline constexpr uint32_t kFitqP6vOutF32   = 1u;
inline constexpr uint32_t kFitqP6vResidual = 2u;
inline constexpr uint32_t kFitqP6vHcWrite  = 4u;
inline constexpr uint32_t kFitqP6vBlock    = 128u;  // rot_out block = rows per threadgroup (GEMV and head)

// K partition: S threadgroups (grid.y, last-arriver combine) x KI simdgroups per 16-row tile (threadgroup combine).
struct FitqP6vPlan {
    uint32_t split_k = 1;  // S  in {1, 2, 4}
    uint32_t ksplit  = 1;  // KI in {1, 2, 4} (threadgroup = 256 * KI threads)
};

// Default plan for a dense rot_out = 128 shape (fixed per (code, n, k); never depends on R).
FitqP6vPlan fitq_p6v_default_plan(FitqCode code, uint32_t n, uint32_t k) noexcept;
// True when `plan` is a valid K partition of (code, n, k) (S, KI in {1, 2, 4}; (k / 16) % (S * KI) == 0).
bool fitq_p6v_plan_ok(uint32_t k, const FitqP6vPlan& plan) noexcept;

// Workspace bytes: GEMV = counters [n / 128] + partials [n / 128, S, 8, 128] FP32 (S > 1);
// head argmax = counter + blk_val / blk_id [8, ceil(n / 128)].
uint64_t fitq_p6v_gemv_workspace_bytes(uint32_t n, uint32_t split_k) noexcept;
uint64_t fitq_p6v_head_workspace_bytes(uint32_t n) noexcept;

// !DYNAMO_NO_P6V_FITQ_DENSE.
bool fitq_p6v_enabled_from_env() noexcept;

struct FitqP6vGemvArgs {
    FitqCode         code     = FitqCode::Unknown;
    FitqEpilogueMode epilogue = FitqEpilogueMode::Store;  // Store | Residual | HcWrite
    BufferView       streams;    // packed streams | plain8 u8 [n, k]
    BufferView       s_row;      // fp16 [n]
    BufferView       out_signs;  // u32 [n / 32]
    BufferView       x_rot;      // FP32 [rows, x_stride] (x' = Ĥ_rot_in(σ_in ⊙ x))
    BufferView       y;          // BF16 | FP32 (out_f32) [rows, y_stride]
    BufferView       hc_x;       // HcWrite: BF16 X [rows, hc_x_stride] (in/out), stream s at column offset s * n
    BufferView       hc_inj;     // HcWrite: BF16 inj [rows, inj_stride]
    BufferView       workspace;  // >= fitq_p6v_gemv_workspace_bytes(n, plan.split_k); counters zeroed once
    uint32_t         rows = 0, n = 0, k = 0, x_stride = 0, y_stride = 0;
    uint32_t         hc_count = 4, hc_x_stride = 0, inj_stride = 0;  // 0 strides => hc_count * n | hc_count
    float            unit    = 1.0f;
    bool             out_f32 = false;  // Store only (FP32 y)
    FitqP6vPlan      plan{0, 0};       // {0, 0} => FitqGemvP6v::plan(code, n, k)
};

struct FitqP6vHeadArgs {
    BufferView streams;    // plain8 u8 [n, k]
    BufferView s_row;      // fp16 [n]
    BufferView x_rot;      // FP32 [rows, x_stride]
    BufferView logits;     // lm_head_logits(): FP32 [rows, y_stride]
    BufferView workspace;  // lm_head_argmax(): >= fitq_p6v_head_workspace_bytes(n); counter zeroed once
    BufferView out_id;     // lm_head_argmax(): I32 [rows]
    BufferView out_val;    // lm_head_argmax(): FP32 [rows] (winning logit)
    uint32_t   rows = 0, n = 0, k = 0, x_stride = 0, y_stride = 0;
    float      unit = 1.0f;
};

enum class FitqP6vKernel : uint32_t {
    // dyn_fitq_gemv_p6v_<code>_r{1,2,4,8}: index = ct * 4 + ri
    Gemv0 = 0,
    HeadLogitsR1 = 32, HeadLogitsR2, HeadLogitsR4, HeadLogitsR8,
    HeadArgmaxR1, HeadArgmaxR2, HeadArgmaxR4, HeadArgmaxR8,
    Count
};
inline constexpr size_t kFitqP6vKernelCount = static_cast<size_t>(FitqP6vKernel::Count);

const char* fitq_p6v_kernel_name(FitqP6vKernel k) noexcept;
uint32_t    fitq_p6v_row_index(uint32_t rows) noexcept;  // 1 -> 0, 2 -> 1, 3..4 -> 2, 5..8 -> 3

class FitqGemvP6v final {
public:
    Status init(MetalDevice& dev);

    Status pipeline(FitqP6vKernel k, MetalPipeline* out);
    bool   has_kernel(FitqP6vKernel k);

    // Effective plan for (code, n, k): the default plan with KI clamped so 256 * KI fits every R-variant pipeline of
    // the code (the same plan for every R => rows-exact). Returns {0, 0} if the code is not a FITQ GEMV code.
    FitqP6vPlan plan(FitqCode code, uint32_t n, uint32_t k);

    Status gemv(MetalCommandStream& s, const FitqP6vGemvArgs& a);
    Status lm_head_logits(MetalCommandStream& s, const FitqP6vHeadArgs& a);
    Status lm_head_argmax(MetalCommandStream& s, const FitqP6vHeadArgs& a);

    // Zero `bytes` of a workspace (arrival counters) in-stream; caller barriers before first use.
    static void clear_workspace(MetalCommandStream& s, const BufferView& ws, uint64_t bytes);

private:
    Status head(MetalCommandStream& s, const FitqP6vHeadArgs& a, bool argmax);
    uint32_t max_ksplit(uint32_t ct);

    MetalDevice*                                   dev_ = nullptr;
    std::array<MetalPipeline, kFitqP6vKernelCount> pipes_{};
    std::array<uint8_t, kFitqP6vKernelCount>       state_{};  // 0 unresolved, 1 ok, 2 missing
    std::array<uint8_t, 8>                         max_ki_{};  // per code-type: 0 unresolved, else 1 | 2 | 4
};

}  // namespace dynamo

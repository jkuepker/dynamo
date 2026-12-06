#pragma once

// src/models/qwen4/kernels/qwen4_kernels.hpp — Qwen4 Metal 4 kernel pipeline cache + dispatch wrappers.
//
// INTERNAL to `src/models/qwen4/` (+ `tests/qwen4/`). Nothing outside the family may include it.
// Shaders: `shaders/qwen4/qw4_*.metal` -> `qwen4.metallib` (all IEEE-strict `-fno-fast-math`).
// Math contract: docs/plans/2026-12-04-qwen4-math-contracts.md §0–§7 (G0 tests: tests/qwen4/test_qwen4_kernels.mm).
//
// Hot-path rules (AGENTS.md §2.1): `Qwen4Kernels` is `final`, no virtuals, no std::function, no per-dispatch
// heap allocation (buffer lists are stack arrays, params are inline bytes copied into the stream's constant
// slab). Pipelines are resolved once in `init()`, which fails if ANY kernel is missing.
//
// Encoding rules: each method encodes one or more dispatches into the caller's open frame
// (`MetalCommandStream::begin_frame()` .. `commit()`). Composite ops (HcRead, MoE, GDN chunk scan) insert
// `stage_barrier()` between their internal dependent dispatches. Callers insert a barrier between two ops
// whenever the second consumes (or overwrites) a buffer touched by the first — Metal 4 does not track
// hazards. Optional buffers are only ever written when their enabling flag is set.

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include "../../../../shaders/qwen4/qw4_common.h"

#include <array>
#include <cstdint>
#include <string>

namespace dynamo::qwen4 {

inline constexpr const char* kQwen4MetallibName = "qwen4.metallib";

// Resolve `qwen4.metallib` (EngineConfig overrides -> $DYNAMO_METALLIB_DIR -> DYNAMO_DEFAULT_METALLIB_DIR)
// and load it into `dev`. `out_path` (optional) receives the resolved file.
Status load_qwen4_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path = nullptr);

// ---------------------------------------------------------------------------------------------------------
// Kernel table
// ---------------------------------------------------------------------------------------------------------
enum class Kernel : uint32_t {
    Bf16Gemv = 0,
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(Kernel::Count)> kKernelNames = {
    "qw4_bf16_gemv",
};

// ---------------------------------------------------------------------------------------------------------
// Dispatch argument structs (POD views; all BF16 tensors are raw uint16 bit patterns)
// ---------------------------------------------------------------------------------------------------------

// y[r, n] = rA(W[n, :] . x[r, :]) (or FP32 when out_f32). Any row count; split into <= 8-row dispatches.
struct Bf16GemvArgs {
    BufferView x;              // BF16 [rows, x_stride]
    BufferView w;              // BF16 [n, k]
    BufferView y;              // BF16 | F32 [rows, y_stride]
    BufferView hc_x;           // BF16 [rows, hc_row_stride] (hc_fuse only)
    BufferView hc_inj;         // BF16 [rows, inj_stride]    (hc_fuse only)
    uint32_t   rows          = 1;
    uint32_t   n             = 0;
    uint32_t   k             = 0;
    uint32_t   x_stride      = 0; // 0 => k
    uint32_t   y_stride      = 0; // 0 => n
    bool       out_f32       = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0; // 0 => hc_count * n
    uint32_t   inj_stride    = 0; // 0 => hc_count
};

// ---------------------------------------------------------------------------------------------------------
// Pipeline cache + dispatchers
// ---------------------------------------------------------------------------------------------------------
class Qwen4Kernels final {
public:
    Status init(MetalDevice& dev);
    bool   ready() const noexcept { return ready_; }
    const MetalPipeline& pipeline(Kernel k) const noexcept { return pipes_[static_cast<size_t>(k)]; }

    Status bf16_gemv(MetalCommandStream& s, const Bf16GemvArgs& a) const;

private:
    std::array<MetalPipeline, static_cast<size_t>(Kernel::Count)> pipes_{};
    bool ready_ = false;
};

} // namespace dynamo::qwen4

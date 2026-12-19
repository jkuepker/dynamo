#pragma once

// src/kernels/fitq_moe_prefill_p6v.hpp — Phase V FITQ routed-MoE prefill (GPU-planned, unified mixed-code NAX GEMMs).
//
// Kernels: shaders/common/dyn_fitq_moe_prefill_nax_p6v.metal (FAST). Drop-in alternative to
// FitqKernels::moe_nax_gpu (same inputs; same math contract as STRICT dyn_fitq_moe up to FP32 reduction order and
// the NAX activation operand; G0 + paired ABBA in tests/test_fitq_p6v_moe_prefill.mm). Differences:
//   * parallel GPU scan (no serial tid == 0 loop) producing ONE unified mixed-code tile list per stage with adaptive
//     tiles (BM main 32 | 64, tails BM 16 / 32);
//   * ONE gate_up and ONE down dispatch for every code present (`switch (ref.ct)` in the B staging only), indirect;
//   * BK = 64 (8 KiB threadgroup memory), 3-op SWAR `q - z_ct` staging, register prefetch of the next K chunk;
//   * split BF16 activations (hi = rA(x'), lo = rA(x' - hi), two bfloat x int8 NAX ops) on gate_up by default:
//     rel_l2 vs STRICT <= 3.5e-3 (Phase B single-BF16 operands: 5.3e-3 .. 5.8e-3); split_dn as well: <= 8.8e-4;
//   * GLU fused into the down-input rotation.
// Encoded into the caller's open frame with its own stage barriers. Family-agnostic (AGENTS.md §2.3).
//
// Rollback (AGENTS.md §7): `fitq_moe_prefill_p6v_enabled()` is false when DYNAMO_NO_P6V_MOE_PREFILL=1 — callers then keep
// FitqKernels::moe_nax_gpu.

#include "kernels/fitq_kernels.hpp"

#include <array>
#include <cstdint>

namespace dynamo {

bool fitq_moe_prefill_p6v_enabled() noexcept;  // !DYNAMO_NO_P6V_MOE_PREFILL

// Tile policy (per stage): BM = bm_main rows (16 | 32 | 64); an expert's tail of r rows uses a BM = 16 tile when
// r <= bm16_tail, else a BM = 32 tile when r <= bm32_tail, else BM = bm_main.
struct FitqMoePrefillP6vPolicy {
    uint32_t bm_main = 32;
    uint32_t bm16_tail = 16;
    uint32_t bm32_tail = 32;
    uint32_t packed() const noexcept {
        return (bm_main & 0xFFu) | ((bm16_tail & 0xFFu) << 8) | ((bm32_tail & 0xFFu) << 16);
    }
};

// GEMM form (one unified gate_up + one unified down kernel each, 8 KiB threadgroup memory):
//   M32 : 4 simdgroups (128 threads), BM <= 32
//   W8  : 8 simdgroups (256 threads), BM <= 64 (required for policy bm_main = 64)
//   Auto: chosen per call from the average rows per expert (tokens * top_k / n_experts):
//         < 48 -> M32 with policy {32, 16, 32}; >= 48 -> W8 with policy {64, 16, 32} (policy fields ignored).
enum class FitqMoePrefillP6vForm : uint32_t { M32 = 0, W8 = 1, Auto = 255 };
inline constexpr uint32_t kFitqMoePrefillP6vW8MinRowsPerExpert = 48;

struct FitqMoePrefillP6vArgs {
    BufferView        x;             // BF16 [tokens, x_stride] (unrotated MoE input)
    BufferView        sign_gu;       // u32 sign bits for the gate_up input rotation
    BufferView        ids;           // I32 [tokens, top_k] (ids outside [0, n_experts) are dropped)
    BufferView        weights;       // BF16 [tokens, top_k]
    BufferView        gate_up_refs;  // FitqExpertRef [n_experts] (fused [2I, D] gate_up matrices, rot_out 128)
    BufferView        down_refs;     // FitqExpertRef [n_experts] (down [D, I], sign_in = σ_down,e)
    BufferView        out;           // BF16 [tokens, out_stride] (unused if skip_combine)
    BufferView        workspace;     // >= fitq_moe_prefill_p6v_workspace_bytes(tokens, top_k, d_model, d_ff, n_experts)
    uint32_t          tokens = 0, top_k = 8, n_experts = 256;
    uint32_t          d_model = 0, d_ff = 0;
    uint32_t          x_stride = 0, out_stride = 0;
    uint32_t          rot_gu = 2048;
    FitqMoeActivation act = FitqMoeActivation::SiluSwiglu;
    FitqMoePrefillP6vForm    form_gu = FitqMoePrefillP6vForm::Auto, form_dn = FitqMoePrefillP6vForm::Auto;
    FitqMoePrefillP6vPolicy  policy_gu{}, policy_dn{};  // explicit forms only
    bool              split_gu = true;   // gate_up A = rA(x') + rA(x' - rA(x')) (two bfloat x int8 NAX ops)
    bool              split_dn = false;  // same for the down input h' = Ĥ_256(σ_down,e ⊙ h)
    bool              skip_combine = false;
    // Profiling only (tests / benches; results are garbage when set): bit0 skip the NAX ops, bit1 skip the B decode,
    // bits 8..11 stop after stage n (1 rot_in+scan, 2 bucket, 3 gather, 4 gate_up, 5 rot_down, 6 down).
    uint32_t          debug = 0;
};

uint64_t fitq_moe_prefill_p6v_workspace_bytes(uint32_t tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff,
                                      uint32_t n_experts = 256) noexcept;

// Views into the workspace after run() (valid until the next run on the same workspace; tests / model combiners).
struct FitqMoePrefillP6vViews {
    BufferView sorted, row_expert, inv, offsets, counts, tiles_gu, tiles_dn, indirect, y_sorted;
};

class FitqMoePrefillP6v final {
public:
    enum Kernel : uint32_t {
        Scan = 0, Gather, RotDown, Bucket, Combine,
        GateUpM32, GateUpW8,  // indexed by FitqMoePrefillP6vForm
        DownM32, DownW8,
        Count
    };

    // `fk` provides the STRICT input rotation (rot_in); pipelines resolve lazily once.
    Status init(MetalDevice& dev, FitqKernels* fk);

    Status run(MetalCommandStream& s, const FitqMoePrefillP6vArgs& a, FitqMoePrefillP6vViews* views = nullptr);

private:
    Status pipe(Kernel k, MetalPipeline* out);

    MetalDevice*                       dev_ = nullptr;
    FitqKernels*                       fk_ = nullptr;
    std::array<MetalPipeline, Count>   pipes_{};
    std::array<uint8_t, Count>         state_{};
};

}  // namespace dynamo

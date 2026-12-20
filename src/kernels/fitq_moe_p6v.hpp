#pragma once

// src/kernels/fitq_moe_p6v.hpp — Phase V FITQ routed-MoE decode / verify in three direct dispatches
// (lane p6v-fitq-moe-dec). Kernels: shaders/common/dyn_fitq_moe_p6v.metal (STRICT, rows-exact). G0 + paired ABBA:
// tests/test_fitq_p6v_moe_dec.mm.
//
// Replaces FitqKernels::moe_decode_fast (plan + 8 indirect gate_up_sk + gate_up_combine + rot_down + 8 indirect
// down_prerot) + the combine (dyn_fitq_moe_combine | qw4_moe_combine):
//   gate_up  dyn_fitq_moe_gu_p6v_*  grid (2 d_ff / 128, P) : g | u BF16 [P, 2 d_ff]   (P = rows * top_k)
//   down     dyn_fitq_moe_dn_p6v_*  grid (d_model / 128, P): y BF16 [P, d_model]  (GLU + Ĥ_256 input rotation fused)
//   combine  dyn_fitq_moe_cb_p6v    grid (d_model / 256, rows): out (+ shared expert, + HcWrite into hc_x)
// No decode_plan, no indirect dispatch, no per-code dispatch loop (mixed-code layers are one launch per stage), no
// part_gu / h_rot DRAM round trips. Input x' = Ĥ_rot_gu(σ_gu ⊙ x) FP32 (FitqKernels::rot_in), as for moe_decode_fast.
//
// Numerics (0-bit, G0-tested): gu_k4 + dn + cb == moe_decode_fast(split_k = 4) + dyn_fitq_moe_combine (slot order) /
// qw4_moe_combine (expert order + shared + HcWrite) — today's production chain (default); gu_k1 + dn + cb == the
// per-code strict dyn_fitq_moe_gate_up / down / combine. Row r of an R-row call == the 1-row call, 0-bit, both variants.
//
// Limits: top_k <= 8, d_ff % 256 == 0 && d_ff <= 512, d_model % 128 == 0, (d_model / 16) % (split * 8) == 0,
// x_stride % 4 == 0, any rows.
//
// Flags (AGENTS.md §7; fitq_moe_p6v_opts_from_env(), consumed by the integrating caller):
//   DYNAMO_NO_P6V_FITQ_MOE_DEC=1 : `enable = false` -> keep FitqKernels::moe_decode_fast + combine (rollback).
//   DYNAMO_P6V_FITQ_MOE_STRICT=1 : gate_up K split 1 (bits of the per-code strict chain instead of split_k = 4).
//   DYNAMO_NO_P6V_FITQ_MOE_GRP=1 : `grouped = false` -> run() never takes the expert-grouped verify path (rollback).
//
// Expert-grouped verify (run(), rows >= 2, opts().grouped, group_ws + n_experts supplied): a 1-threadgroup GPU pass
// (dyn_fitq_moe_group_p6v) buckets the P pairs by expert into chunks of 2..4 pairs + a list of single pairs and writes
// indirect dispatch args (zero CPU sync); dyn_fitq_moe_gu_grp_p6v_* / dyn_fitq_moe_dn_grp_p6v decode every weight tile
// of a chunk's expert ONCE and apply it to all of the chunk's rows in the ungrouped per-pair FP32 order, and the single
// pairs run the ungrouped kernel bodies (dyn_fitq_moe_{gu,dn}_one_p6v*: no 4-row register / threadgroup-memory cost
// when U ~ P) => gu, y, out, hc_x are 0-bit identical to the ungrouped chain (and so rows-exact). Weight decode scales
// with the distinct experts U instead of P (correlated verify blocks: P / U ~ 2-2.5).
// Hot path (AGENTS.md §2.1): `final`, no virtuals / std::function / heap allocation; pipelines resolved once (lazy).

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace dynamo {

// Kernel variants (index into the pipeline cache). kN = gate_up threadgroup-internal K split, pN = tile loads in flight.
enum class FitqMoeP6vKernel : uint32_t {
    GuK4,  // dyn_fitq_moe_gu_p6v_k4  K split 4 (1024 threads)  == moe_decode_fast split_k = 4 chain (default)
    GuK1,  // dyn_fitq_moe_gu_p6v_k1  K split 1 (256 threads)   == strict per-code dyn_fitq_moe chain
    Dn,    // dyn_fitq_moe_dn_p6v
    Cb,    // dyn_fitq_moe_cb_p6v
    Group,     // dyn_fitq_moe_group_p6v      expert bucketing + indirect args (1 threadgroup)
    GuGrpK4,   // dyn_fitq_moe_gu_grp_p6v_k4  grouped twin of GuK4 (0-bit)
    GuGrpK1,   // dyn_fitq_moe_gu_grp_p6v_k1  grouped twin of GuK1 (0-bit)
    DnGrp,     // dyn_fitq_moe_dn_grp_p6v     grouped twin of Dn   (0-bit)
    GuOneK4,   // dyn_fitq_moe_gu_one_p6v_k4  GuK4 body on the grouped single-pair list
    GuOneK1,   // dyn_fitq_moe_gu_one_p6v_k1  GuK1 body on the grouped single-pair list
    DnOne,     // dyn_fitq_moe_dn_one_p6v     Dn body on the grouped single-pair list
    Count
};
inline constexpr size_t kFitqMoeP6vKernelCount = static_cast<size_t>(FitqMoeP6vKernel::Count);
const char* fitq_moe_p6v_kernel_name(FitqMoeP6vKernel k) noexcept;

struct FitqMoeP6vOpts {
    bool enable = true;   // !DYNAMO_NO_P6V_FITQ_MOE_DEC
    bool strict = false;  // DYNAMO_P6V_FITQ_MOE_STRICT=1: gu_k1 (0-bit == per-code strict chain; 5-12% slower at R=1)
    bool grouped = true;  // !DYNAMO_NO_P6V_FITQ_MOE_GRP: run() groups pairs by expert at rows >= 2 (0-bit)
};

FitqMoeP6vOpts fitq_moe_p6v_opts_from_env() noexcept;

// Host twin of DynFitqMoeP6vParams (64 B).
struct FitqMoeP6vParams {
    uint32_t R = 0, top_k = 0, I = 0, D = 0, x_stride = 0, act = 1, flags = 0, out_stride = 0;
    uint32_t shared_stride = 0, gate_stride = 0, hc_count = 0, hc_row_stride = 0, inj_stride = 0;
    uint32_t gx_gu = 0, gx_dn = 0, n_experts = 0;  // group pass only
};
static_assert(sizeof(FitqMoeP6vParams) == 64, "FitqMoeP6vParams must match DynFitqMoeP6vParams");

inline constexpr uint32_t kFitqMoeP6vFlagExpertOrder = 1u;  // combine in ascending expert id (== qw4_moe_combine)
inline constexpr uint32_t kFitqMoeP6vFlagShared      = 2u;
inline constexpr uint32_t kFitqMoeP6vFlagHc          = 4u;

struct FitqMoeP6vArgs {
    BufferView x_rot;         // FP32 [rows, x_stride] = Ĥ_rot_gu(σ_gu ⊙ x)
    BufferView ids;           // I32 [rows, top_k]
    BufferView weights;       // BF16 [rows, top_k]
    BufferView gate_up_refs;  // FitqExpertRef [n_experts] (gate_up)
    BufferView down_refs;     // FitqExpertRef [n_experts] (down, sign_in = σ_down,e)
    BufferView gu;            // scratch BF16 [P, 2 d_ff]    (>= fitq_moe_p6v_gu_bytes)
    BufferView y;             // scratch BF16 [P, d_model]   (>= fitq_moe_p6v_y_bytes)
    BufferView out;           // BF16 [rows, out_stride]
    BufferView shared;        // BF16 [rows, shared_stride]  (has_shared)
    BufferView shared_gate;   // BF16 [rows, gate_stride]    (has_shared) shared-gate logit
    BufferView hc_x;          // BF16 [rows, hc_row_stride]  (hc_fuse, read-modify-write)
    BufferView hc_inj;        // BF16 [rows, inj_stride]     (hc_fuse)
    BufferView group_ws;      // scratch (>= fitq_moe_p6v_group_ws_bytes(rows * top_k, n_experts)) -> grouped verify
    uint32_t   rows = 0, top_k = 8, d_model = 0, d_ff = 0, x_stride = 0, out_stride = 0;
    uint32_t   shared_stride = 0, gate_stride = 1, hc_count = 4, hc_row_stride = 0, inj_stride = 0;
    uint32_t   n_experts = 0;     // routed experts (refs entries); 0 disables the grouped path
    bool       expert_order = true;   // true: qw4_moe_combine order; false: dyn_fitq_moe_combine slot order
    bool       has_shared   = false;
    bool       hc_fuse      = false;
    FitqMoeActivation act = FitqMoeActivation::SiluSwiglu;
};

uint64_t fitq_moe_p6v_gu_bytes(uint32_t rows, uint32_t top_k, uint32_t d_ff) noexcept;
uint64_t fitq_moe_p6v_y_bytes(uint32_t rows, uint32_t top_k, uint32_t d_model) noexcept;
// Group workspace: fixed 4160 B for max_pairs <= 128 (64 B indirect args + per stage 64 chunk descriptors of 24 B and
// 128 single-pair indices); UINT64_MAX (unsupported) above. n_experts only bounds the ids.
uint64_t fitq_moe_p6v_group_ws_bytes(uint32_t max_pairs, uint32_t n_experts) noexcept;

inline constexpr uint32_t kFitqMoeP6vGroupMaxPairs   = 128;   // rows * top_k
inline constexpr uint32_t kFitqMoeP6vGroupMaxExperts = 1024;

class FitqMoeP6v final {
public:
    Status init(MetalDevice& dev);
    Status init(MetalDevice& dev, const FitqMoeP6vOpts& opts);

    const FitqMoeP6vOpts& opts() const noexcept { return opts_; }
    void                  set_opts(const FitqMoeP6vOpts& o) noexcept { opts_ = o; }

    Status pipeline(FitqMoeP6vKernel k, MetalPipeline* out);

    // gate_up (gu_k4, or gu_k1 when opts().strict) -> barrier -> down -> barrier -> combine. The caller adds the
    // barrier before consumers of out / hc_x. When grouped_ok(a): group -> barrier -> gu_grp (indirect) -> barrier ->
    // dn_grp (indirect) -> barrier -> combine (same bits).
    Status run(MetalCommandStream& s, const FitqMoeP6vArgs& a);

    // opts().grouped && rows >= 2 && rows * top_k <= 128 && 0 < n_experts <= 1024 && group_ws large enough.
    bool grouped_ok(const FitqMoeP6vArgs& a) const noexcept;

    // Single stages (tests / ABBA benches; the caller inserts barriers between dependent stages).
    Status gate_up(MetalCommandStream& s, const FitqMoeP6vArgs& a, FitqMoeP6vKernel k);  // Gu*
    Status down(MetalCommandStream& s, const FitqMoeP6vArgs& a, FitqMoeP6vKernel k);     // Dn*
    Status combine(MetalCommandStream& s, const FitqMoeP6vArgs& a);                   // Cb
    // Grouped stages (any rows >= 1 with rows * top_k <= 128; group_ws + n_experts required, opts().grouped ignored).
    Status group(MetalCommandStream& s, const FitqMoeP6vArgs& a);                               // Group
    // gate_up_grouped: GuGrpK4 (+ GuOneK4) or GuGrpK1 (+ GuOneK1); down_grouped: DnGrp + DnOne. Each issues the
    // chunk and the single-pair dispatch back to back (disjoint outputs, no barrier between them).
    Status gate_up_grouped(MetalCommandStream& s, const FitqMoeP6vArgs& a, FitqMoeP6vKernel k);
    Status down_grouped(MetalCommandStream& s, const FitqMoeP6vArgs& a);

private:
    Status check(const FitqMoeP6vArgs& a) const;
    Status check_group(const FitqMoeP6vArgs& a) const;

    MetalDevice*                                   dev_ = nullptr;
    FitqMoeP6vOpts                                 opts_{};
    std::array<MetalPipeline, kFitqMoeP6vKernelCount> pipes_{};
    std::array<uint8_t, kFitqMoeP6vKernelCount>       state_{};  // 0 unresolved, 1 ok, 2 missing
};

}  // namespace dynamo

// src/kernels/fitq_moe_prefill_p6v.mm — Phase V FITQ routed-MoE prefill dispatch (see fitq_moe_prefill_p6v.hpp).

#include "kernels/fitq_moe_prefill_p6v.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace dynamo {

namespace {

constexpr std::array<const char*, FitqMoePrefillP6v::Count> kP6vNames = {{
    "dyn_fitq_moe_prefill_nax_scan_p6v",
    "dyn_fitq_moe_prefill_nax_gather_p6v",
    "dyn_fitq_moe_prefill_nax_rot_down_p6v",
    "dyn_fitq_moe_prefill_nax_bucket",   // Phase B (reused by name)
    "dyn_fitq_moe_prefill_nax_combine",  // Phase B (reused by name)
    "dyn_fitq_moe_prefill_nax_gu_m32_p6v",
    "dyn_fitq_moe_prefill_nax_gu_w8_p6v",
    "dyn_fitq_moe_prefill_nax_dn_m32_p6v",
    "dyn_fitq_moe_prefill_nax_dn_w8_p6v",
}};

constexpr uint32_t kFormThreads[2] = {128, 256};  // M32, W8
constexpr uint32_t kP6vBN = 128;                  // N tile (= rot_out block); K chunk BK = 64 (d % 256 == 0 covers it)
constexpr uint32_t kP6vRowPad = 64;               // tile reads always cover BM <= 64 rows past row0 (never stored)

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "fitq_p6v: " + m); }

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
uint64_t align256(uint64_t v) { return (v + 255) & ~uint64_t(255); }

bool rot_ok(uint32_t b) { return b == 32 || b == 64 || b == 128 || b == 256 || b == 2048; }

struct P6vWs {
    BufferView x_rot, offsets, counts, sorted, row_expert, inv, tiles_gu, tiles_dn, indirect;
    BufferView xs_hi, xs_lo, xs_sum, gu, hs_hi, hs_lo, hs_sum, y;
    uint64_t   bytes = 0;
};

// Single source of truth for the layout: `ws` may be an empty view (size query).
P6vWs carve(const BufferView& ws, uint32_t T, uint32_t top_k, uint32_t D, uint32_t I, uint32_t E) {
    const uint64_t A = uint64_t(T) * top_k, Ap = A + kP6vRowPad;
    P6vWs w;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        bytes = std::max<uint64_t>(bytes, 16);
        BufferView v;
        if (ws.valid() && off + bytes <= ws.size) v = ws.slice(off, bytes);
        off += align256(bytes);
        return v;
    };
    w.x_rot = take(uint64_t(T) * D * 4);
    w.offsets = take(uint64_t(E + 1) * 4);
    w.counts = take(uint64_t(E) * 4);
    w.sorted = take(A * 4);
    w.row_expert = take(A * 4);
    w.inv = take(A * 4);
    w.tiles_gu = take(A * 16);
    w.tiles_dn = take(A * 16);
    w.indirect = take(6 * 4);
    w.xs_hi = take(Ap * D * 2);
    w.xs_lo = take(Ap * D * 2);
    w.xs_sum = take(Ap * 4);
    w.gu = take(Ap * 2 * I * 2);
    w.hs_hi = take(Ap * I * 2);
    w.hs_lo = take(Ap * I * 2);
    w.hs_sum = take(Ap * 4);
    w.y = take(A * D * 2);
    w.bytes = off;
    return w;
}

}  // namespace

bool fitq_moe_prefill_p6v_enabled() noexcept {
    const char* v = std::getenv("DYNAMO_NO_P6V_MOE_PREFILL");
    return !(v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0'));
}

uint64_t fitq_moe_prefill_p6v_workspace_bytes(uint32_t tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff,
                                      uint32_t n_experts) noexcept {
    return carve(BufferView{}, tokens, top_k, d_model, d_ff, n_experts).bytes;
}

Status FitqMoePrefillP6v::init(MetalDevice& dev, FitqKernels* fk) {
    if (fk == nullptr) return bad("init: FitqKernels required");
    dev_ = &dev;
    fk_ = fk;
    pipes_ = {};
    state_.fill(0);
    return Status::Ok();
}

Status FitqMoePrefillP6v::pipe(Kernel k, MetalPipeline* out) {
    if (dev_ == nullptr || k >= Count) return bad("pipeline: not initialized");
    if (state_[k] == 0) {
        const Status st = dev_->get_pipeline(kP6vNames[k], &pipes_[k]);
        state_[k] = st.ok() ? 1 : 2;
        if (!st.ok()) return Status::Err(ErrorCode::Unsupported, std::string("fitq_p6v: kernel ") + kP6vNames[k] +
                                                                     " unavailable: " + st.message);
    }
    if (state_[k] == 2) return Status::Err(ErrorCode::Unsupported, std::string("fitq_p6v: kernel ") + kP6vNames[k] + " unavailable");
    *out = pipes_[k];
    return Status::Ok();
}

Status FitqMoePrefillP6v::run(MetalCommandStream& s, const FitqMoePrefillP6vArgs& a, FitqMoePrefillP6vViews* views) {
    if (a.tokens == 0 || a.top_k == 0 || a.n_experts == 0 || a.n_experts > 1024u) {
        return bad("tokens / top_k / n_experts (1..1024) out of range");
    }
    if (a.d_model == 0 || a.d_ff == 0 || a.d_model % 256u || a.d_ff % 256u || !rot_ok(a.rot_gu) ||
        a.d_model % a.rot_gu) {
        return bad("geometry: d_model, d_ff multiples of 256; rot_gu 32|64|128|256|2048 dividing d_model");
    }
    // Auto: W8 / BM 64 once the average expert holds >= 48 rows (one B decode feeds 64 rows), else M32 / BM 32
    // (paired ABBA crossover between T = 1024 and T = 2048 at E = 256, top_k = 8; fleetq #20205 / #20215).
    const bool big = uint64_t(a.tokens) * a.top_k >= uint64_t(kFitqMoePrefillP6vW8MinRowsPerExpert) * a.n_experts;
    const FitqMoePrefillP6vForm auto_form = big ? FitqMoePrefillP6vForm::W8 : FitqMoePrefillP6vForm::M32;
    const FitqMoePrefillP6vPolicy auto_pol = big ? FitqMoePrefillP6vPolicy{64, 16, 32} : FitqMoePrefillP6vPolicy{32, 16, 32};
    const bool agu = a.form_gu == FitqMoePrefillP6vForm::Auto, adn = a.form_dn == FitqMoePrefillP6vForm::Auto;
    const uint32_t fgu = static_cast<uint32_t>(agu ? auto_form : a.form_gu);
    const uint32_t fdn = static_cast<uint32_t>(adn ? auto_form : a.form_dn);
    const FitqMoePrefillP6vPolicy pol_gu = agu ? auto_pol : a.policy_gu;
    const FitqMoePrefillP6vPolicy pol_dn = adn ? auto_pol : a.policy_dn;
    if (fgu > 1 || fdn > 1) return bad("form: M32 | W8 | Auto");
    for (int i = 0; i < 2; ++i) {
        const FitqMoePrefillP6vPolicy& pol = i == 0 ? pol_gu : pol_dn;
        const uint32_t f = i == 0 ? fgu : fdn;
        if ((pol.bm_main != 16 && pol.bm_main != 32 && pol.bm_main != 64) || pol.bm16_tail > 16 ||
            pol.bm32_tail > 32 || (pol.bm_main == 64 && f != uint32_t(FitqMoePrefillP6vForm::W8))) {
            return bad("policy: bm_main 16|32|64 (64 needs form W8), bm16_tail <= 16, bm32_tail <= 32");
        }
    }
    const P6vWs w = carve(a.workspace, a.tokens, a.top_k, a.d_model, a.d_ff, a.n_experts);
    if (a.workspace.size < w.bytes || !w.y.valid()) return bad("workspace too small");
    const uint32_t A = a.tokens * a.top_k;

    auto check = [&](Kernel k, const BufferView* b, uint32_t nb, MetalPipeline* mp) -> Status {
        const Status st = pipe(k, mp);
        if (!st.ok()) return st;
        for (uint32_t i = 0; i < nb; ++i) {
            if (!b[i].valid()) return bad(std::string(kP6vNames[k]) + ": buffer " + std::to_string(i) + " invalid");
        }
        return Status::Ok();
    };
    auto disp = [&](Kernel k, uint32_t gx, uint32_t gy, uint32_t threads, const BufferView* b, uint32_t nb,
                    const void* prm, uint32_t prm_bytes) -> Status {
        MetalPipeline mp;
        const Status st = check(k, b, nb, &mp);
        if (!st.ok()) return st;
        s.dispatch_threadgroups(mp, gx, gy, 1, threads, 1, 1, b, nb, prm, prm_bytes, 0);
        return Status::Ok();
    };
    auto disp_ind = [&](Kernel k, uint64_t ind, uint32_t threads, const BufferView* b, uint32_t nb, const void* prm,
                        uint32_t prm_bytes) -> Status {
        MetalPipeline mp;
        const Status st = check(k, b, nb, &mp);
        if (!st.ok()) return st;
        s.dispatch_threadgroups_indirect(mp, ind, threads, 1, 1, b, nb, prm, prm_bytes, 0);
        return Status::Ok();
    };

    // Byte-identical to DynFitqMoePrefillP6vParams (shader) / DynFitqMoeNaxParams (reused Phase B bucket / combine).
    FitqMoeNaxParams p;
    p.n_assign = A;
    p.top_k = a.top_k;
    p.N = 2 * a.d_ff;
    p.K = a.d_model;
    p.x_stride = a.d_ff;                                                             // shader: d_ff
    p.act = static_cast<uint32_t>(a.act);
    p.ct = (a.split_gu ? 1u : 0u) | (a.split_dn ? 2u : 0u) | ((a.debug & 3u) << 4);  // shader: flags
    p.out_stride = a.out_stride ? a.out_stride : a.d_model;
    p.tokens = a.tokens;
    p.n_experts = a.n_experts;
    p.max_tiles = A;
    p.grid_y_gu = 2 * a.d_ff / kP6vBN;  // shader: grid_x_gu
    p.grid_y_dn = a.d_model / kP6vBN;   // shader: grid_x_dn
    p.pad0 = pol_gu.packed();           // shader: policy_gu
    p.pad1 = pol_dn.packed();           // shader: policy_dn
    static_assert(sizeof(FitqMoeNaxParams) == 64, "DynFitqMoePrefillP6vParams is 64 bytes");
    const uint32_t stop = (a.debug >> 8) & 15u;

    // 1. STRICT input rotation x' = Ĥ_rot(σ_gu ⊙ x) in FP32 (the exact operand of the rows-exact path). The scan
    //    does not depend on it: no barrier in between.
    FitqRotInArgs r;
    r.x = a.x;
    r.sign_bits = a.sign_gu;
    r.x_rot = w.x_rot;
    r.rows = a.tokens;
    r.cols = a.d_model;
    r.rot_in = a.rot_gu;
    r.x_stride = a.x_stride ? a.x_stride : a.d_model;
    r.out_stride = a.d_model;
    Status st = fk_->rot_in(s, r);
    if (!st.ok()) return st;
    // 2. Parallel scan: offsets / counts + unified adaptive tile lists + indirect args.
    {
        const BufferView b[9] = {a.ids, w.offsets, w.counts, w.tiles_gu, w.tiles_dn, w.indirect, w.inv, w.sorted,
                                 w.row_expert};
        st = disp(Scan, 1, 1, 1024, b, 9, &p, sizeof p);
        if (!st.ok()) return st;
    }
    if (stop == 1) return Status::Ok();
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    // 3. Deterministic bucketing (sorted by (expert, a)), one threadgroup per expert.
    {
        const BufferView b[6] = {a.ids, w.offsets, w.counts, w.sorted, w.row_expert, w.inv};
        st = disp(Bucket, a.n_experts, 1, 256, b, 6, &p, sizeof p);
        if (!st.ok()) return st;
    }
    if (stop == 2) return Status::Ok();
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    // 4. Gather x' rows into sorted order as BF16 hi (+ lo) + row sums.
    {
        const BufferView b[6] = {w.x_rot, w.sorted, w.offsets, w.xs_hi, w.xs_lo, w.xs_sum};
        st = disp(Gather, div_up(A, 8), 1, 256, b, 6, &p, sizeof p);
        if (!st.ok()) return st;
    }
    if (stop == 3) return Status::Ok();
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    // 5. gate_up over the fused [2I, D] matrix: ONE dispatch for every code.
    {
        const BufferView b[6] = {a.gate_up_refs, w.xs_hi, w.xs_lo, w.xs_sum, w.tiles_gu, w.gu};
        st = disp_ind(static_cast<Kernel>(GateUpM32 + fgu), w.indirect.gpu_addr, kFormThreads[fgu], b, 6, &p, sizeof p);
        if (!st.ok()) return st;
    }
    if (stop == 4) return Status::Ok();
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    // 6. Fused GLU + per-row down-input rotation (row's expert signs) -> hs hi (+ lo) + row sums.
    {
        const BufferView b[7] = {a.down_refs, w.gu, w.row_expert, w.offsets, w.hs_hi, w.hs_lo, w.hs_sum};
        st = disp(RotDown, div_up(A, 8), 1, 256, b, 7, &p, sizeof p);
        if (!st.ok()) return st;
    }
    if (stop == 5) return Status::Ok();
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    // 7. down: ONE dispatch for every code.
    p.N = a.d_model;
    p.K = a.d_ff;
    {
        const BufferView b[8] = {a.down_refs, w.hs_hi, w.hs_lo, w.hs_sum, w.tiles_dn, w.sorted, a.weights, w.y};
        st = disp_ind(static_cast<Kernel>(DownM32 + fdn), w.indirect.gpu_addr + 12u, kFormThreads[fdn], b, 8, &p,
                      sizeof p);
        if (!st.ok()) return st;
    }
    if (views != nullptr) {
        views->sorted = w.sorted;
        views->row_expert = w.row_expert;
        views->inv = w.inv;
        views->offsets = w.offsets;
        views->counts = w.counts;
        views->tiles_gu = w.tiles_gu;
        views->tiles_dn = w.tiles_dn;
        views->indirect = w.indirect;
        views->y_sorted = w.y;
    }
    if (stop == 6 || a.skip_combine) return Status::Ok();
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    // 8. out[t] = rA(Σ_{j ascending} y_sorted[inv[t*top_k + j]]).
    const BufferView b[3] = {w.y, w.inv, a.out};
    return disp(Combine, div_up(a.d_model, 256), a.tokens, 256, b, 3, &p, sizeof p);
}

}  // namespace dynamo

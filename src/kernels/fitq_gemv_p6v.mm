// src/kernels/fitq_gemv_p6v.mm — Phase V FITQ dense-decode GEMV host wrapper (see fitq_gemv_p6v.hpp).

#include "kernels/fitq_gemv_p6v.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace dynamo {

namespace {

constexpr std::array<const char*, kFitqP6vKernelCount> kP6vNames = {{
    "dyn_fitq_gemv_p6v_t2_r1",     "dyn_fitq_gemv_p6v_t2_r2",     "dyn_fitq_gemv_p6v_t2_r4",
    "dyn_fitq_gemv_p6v_t2_r8",     "dyn_fitq_gemv_p6v_t2p5_r1",   "dyn_fitq_gemv_p6v_t2p5_r2",
    "dyn_fitq_gemv_p6v_t2p5_r4",   "dyn_fitq_gemv_p6v_t2p5_r8",   "dyn_fitq_gemv_p6v_t3_r1",
    "dyn_fitq_gemv_p6v_t3_r2",     "dyn_fitq_gemv_p6v_t3_r4",     "dyn_fitq_gemv_p6v_t3_r8",
    "dyn_fitq_gemv_p6v_t3p5_r1",   "dyn_fitq_gemv_p6v_t3p5_r2",   "dyn_fitq_gemv_p6v_t3p5_r4",
    "dyn_fitq_gemv_p6v_t3p5_r8",   "dyn_fitq_gemv_p6v_t4_r1",     "dyn_fitq_gemv_p6v_t4_r2",
    "dyn_fitq_gemv_p6v_t4_r4",     "dyn_fitq_gemv_p6v_t4_r8",     "dyn_fitq_gemv_p6v_t5_r1",
    "dyn_fitq_gemv_p6v_t5_r2",     "dyn_fitq_gemv_p6v_t5_r4",     "dyn_fitq_gemv_p6v_t5_r8",
    "dyn_fitq_gemv_p6v_t6_r1",     "dyn_fitq_gemv_p6v_t6_r2",     "dyn_fitq_gemv_p6v_t6_r4",
    "dyn_fitq_gemv_p6v_t6_r8",     "dyn_fitq_gemv_p6v_plain8_r1", "dyn_fitq_gemv_p6v_plain8_r2",
    "dyn_fitq_gemv_p6v_plain8_r4", "dyn_fitq_gemv_p6v_plain8_r8",
    "dyn_fitq_gemv_ro1_plain8_p6v_r1", "dyn_fitq_gemv_ro1_plain8_p6v_r2",
    "dyn_fitq_gemv_ro1_plain8_p6v_r4", "dyn_fitq_gemv_ro1_plain8_p6v_r8",
    "dyn_fitq_lm_head_argmax_plain8_p6v_r1", "dyn_fitq_lm_head_argmax_plain8_p6v_r2",
    "dyn_fitq_lm_head_argmax_plain8_p6v_r4", "dyn_fitq_lm_head_argmax_plain8_p6v_r8",
}};
static_assert(kP6vNames[kFitqP6vKernelCount - 1] != nullptr, "kernel name table must cover every FitqP6vKernel");

constexpr uint32_t kRowBound[4] = {1, 2, 4, 8};

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "fitq_p6v: " + m); }

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

uint64_t align256(uint64_t v) { return (v + 255) & ~uint64_t(255); }

const BufferView& pick(const BufferView& v, const BufferView& fallback) { return v.valid() ? v : fallback; }

bool pow2_le4(uint32_t v) { return v == 1 || v == 2 || v == 4; }

FitqP6vKernel gemv_kernel(uint32_t ct, uint32_t ri) { return static_cast<FitqP6vKernel>(ct * 4u + ri); }

// Threads of a GEMV threadgroup: packed R >= 3 kernels (ri >= 2) put NT = 2 row tiles on each simdgroup.
uint32_t gemv_threads(uint32_t ct, uint32_t ri, uint32_t ksplit) {
    const uint32_t nt = (ct != 7u && ri >= 2u) ? 2u : 1u;
    return (256u / nt) * ksplit;
}

}  // namespace

// =====================================================================================================================
// Free helpers
// =====================================================================================================================
const char* fitq_p6v_kernel_name(FitqP6vKernel k) noexcept {
    const size_t i = static_cast<size_t>(k);
    return i < kFitqP6vKernelCount ? kP6vNames[i] : "";
}

uint32_t fitq_p6v_row_index(uint32_t rows) noexcept { return rows <= 1 ? 0u : rows == 2 ? 1u : rows <= 4 ? 2u : 3u; }

bool fitq_p6v_plan_ok(uint32_t k, const FitqP6vPlan& plan) noexcept {
    return pow2_le4(plan.split_k) && pow2_le4(plan.ksplit) && k % 16 == 0 &&
           (k / 16) % (plan.split_k * plan.ksplit) == 0;
}

// Silicon-tuned on M5 Max (tests/test_fitq_p6v_dense_dec.mm `tune`, fleetq #20176, R = 1 and R = 8 us / op):
//   packed (decode-bound, wants many simdgroups): N <= 2048 S2 x KI4 | N <= 4096 S1 x KI4 | else S4 x KI1
//   plain8 (DRAM-bound, wants few fat lanes)   : N <= 2048 S2 x KI2 | N <= 4096 S1 x KI2 | else S2 x KI1
// Fixed per (code, n, k) — never from R.
FitqP6vPlan fitq_p6v_default_plan(FitqCode code, uint32_t n, uint32_t k) noexcept {
    const FitqCodeInfo* ci = fitq_code_info(code);
    FitqP6vPlan p;
    if (ci == nullptr) return FitqP6vPlan{0, 0};
    const uint32_t blocks = n / kFitqP6vBlock;
    if (ci->plain) {
        p.split_k = blocks <= 16 ? 2 : blocks <= 32 ? 1 : 2;
        p.ksplit = blocks <= 32 ? 2 : 1;
    } else {
        p.split_k = blocks <= 16 ? 2 : blocks <= 32 ? 1 : 4;
        p.ksplit = blocks <= 32 ? 4 : 1;
    }
    while (!fitq_p6v_plan_ok(k, p) && p.split_k > 1) p.split_k >>= 1;
    while (!fitq_p6v_plan_ok(k, p) && p.ksplit > 1) p.ksplit >>= 1;
    return p;
}

uint64_t fitq_p6v_gemv_workspace_bytes(uint32_t n, uint32_t split_k) noexcept {
    const uint64_t blocks = div_up(n, kFitqP6vBlock);
    return align256(blocks * 4) + (split_k > 1 ? blocks * split_k * 8 * kFitqP6vBlock * 4 : 0);
}

uint64_t fitq_p6v_head_workspace_bytes(uint32_t n) noexcept {
    const uint64_t blocks = div_up(n, kFitqP6vBlock);
    return 256 + 2 * align256(8 * blocks * 4);
}

bool fitq_p6v_enabled_from_env() noexcept {
    const char* v = std::getenv("DYNAMO_NO_P6V_FITQ_DENSE");
    return !(v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0'));
}

// =====================================================================================================================
// FitqGemvP6v
// =====================================================================================================================
Status FitqGemvP6v::init(MetalDevice& dev) {
    dev_ = &dev;
    pipes_ = {};
    state_.fill(0);
    max_ki_.fill(0);
    return Status::Ok();
}

Status FitqGemvP6v::pipeline(FitqP6vKernel k, MetalPipeline* out) {
    const size_t i = static_cast<size_t>(k);
    if (dev_ == nullptr || i >= kFitqP6vKernelCount) return bad("pipeline: not initialized / bad kernel");
    if (state_[i] == 0) {
        const Status st = dev_->get_pipeline(kP6vNames[i], &pipes_[i]);
        state_[i] = st.ok() ? 1 : 2;
        if (!st.ok()) {
            return Status::Err(ErrorCode::Unsupported,
                               std::string("fitq_p6v: kernel ") + kP6vNames[i] + " unavailable: " + st.message);
        }
    }
    if (state_[i] == 2) return Status::Err(ErrorCode::Unsupported, std::string("fitq_p6v: kernel ") + kP6vNames[i] + " unavailable");
    *out = pipes_[i];
    return Status::Ok();
}

bool FitqGemvP6v::has_kernel(FitqP6vKernel k) {
    MetalPipeline p;
    return pipeline(k, &p).ok();
}

uint32_t FitqGemvP6v::max_ksplit(uint32_t ct) {
    if (ct >= 8) return 1;
    if (max_ki_[ct] == 0) {
        uint32_t ki = 4;
        for (uint32_t ri = 0; ri < 4; ++ri) {
            MetalPipeline p;
            if (pipeline(gemv_kernel(ct, ri), &p).ok() && p.max_threads_per_threadgroup != 0) {
                while (ki > 1 && gemv_threads(ct, ri, ki) > p.max_threads_per_threadgroup) ki >>= 1;
            }
        }
        max_ki_[ct] = uint8_t(ki);
    }
    return max_ki_[ct];
}

FitqP6vPlan FitqGemvP6v::plan(FitqCode code, uint32_t n, uint32_t k) {
    const FitqCodeInfo* ci = fitq_code_info(code);
    if (ci == nullptr) return FitqP6vPlan{0, 0};
    FitqP6vPlan p = fitq_p6v_default_plan(code, n, k);
    const uint32_t mk = max_ksplit(ci->ct);
    while (p.ksplit > mk) p.ksplit >>= 1;
    return p;
}

void FitqGemvP6v::clear_workspace(MetalCommandStream& s, const BufferView& ws, uint64_t bytes) {
    if (ws.valid() && bytes > 0) s.fill_buffer(ws, std::min<uint64_t>(bytes, ws.size), 0);
}

Status FitqGemvP6v::gemv(MetalCommandStream& s, const FitqP6vGemvArgs& a) {
    const FitqCodeInfo* ci = fitq_code_info(a.code);
    if (ci == nullptr) return bad("gemv: code must be t2..t6 | plain8");
    if (a.rows < 1 || a.rows > kMaxTokensPerStep) return bad("gemv: rows must be 1..8");
    if (a.n == 0 || a.k == 0 || a.n % kFitqP6vBlock || a.k % 16) return bad("gemv: n % 128 == 0 and k % 16 == 0 required");
    FitqP6vPlan pl = a.plan;
    if (pl.split_k == 0 || pl.ksplit == 0) pl = plan(a.code, a.n, a.k);
    if (!fitq_p6v_plan_ok(a.k, pl)) return bad("gemv: plan (S, KI in {1,2,4}, (k/16) % (S*KI) == 0)");
    if (pl.ksplit > max_ksplit(ci->ct)) return bad("gemv: ksplit exceeds the pipeline thread limit");
    const bool hc = a.epilogue == FitqEpilogueMode::HcWrite;
    if (a.out_f32 && a.epilogue != FitqEpilogueMode::Store) return bad("gemv: out_f32 requires the Store epilogue");
    if (hc && (!a.hc_x.valid() || !a.hc_inj.valid() || a.hc_count == 0)) return bad("gemv: HcWrite needs hc_x, hc_inj");
    if (!a.out_signs.valid() || !a.s_row.valid() || !a.streams.valid() || !a.x_rot.valid() || !a.y.valid()) {
        return bad("gemv: streams / s_row / out_signs / x_rot / y required");
    }
    if (!a.workspace.valid() || a.workspace.size < fitq_p6v_gemv_workspace_bytes(a.n, pl.split_k)) {
        return bad("gemv: workspace too small");
    }
    FitqP6vParams p;
    p.N = a.n;
    p.K = a.k;
    p.R = a.rows;
    p.x_stride = a.x_stride ? a.x_stride : a.k;
    p.y_stride = a.y_stride ? a.y_stride : a.n;
    if (p.x_stride % 4 || p.y_stride % 4) return bad("gemv: x_stride, y_stride must be multiples of 4");
    p.flags = (a.out_f32 ? kFitqP6vOutF32 : 0u) | (a.epilogue == FitqEpilogueMode::Residual ? kFitqP6vResidual : 0u) |
              (hc ? kFitqP6vHcWrite : 0u);
    p.split_k = pl.split_k;
    p.ksplit = pl.ksplit;
    p.unit = ci->plain ? 1.0f : a.unit;
    p.hc_count = hc ? a.hc_count : 0u;
    p.hc_x_stride = a.hc_x_stride ? a.hc_x_stride : a.hc_count * a.n;
    p.inj_stride = a.inj_stride ? a.inj_stride : a.hc_count;
    const uint32_t ri = fitq_p6v_row_index(a.rows);
    MetalPipeline pipe;
    const Status st = pipeline(gemv_kernel(ci->ct, ri), &pipe);
    if (!st.ok()) return st;
    const uint64_t ctr_bytes = align256(uint64_t(div_up(a.n, kFitqP6vBlock)) * 4);
    const BufferView ctr = a.workspace.slice(0, ctr_bytes);
    const BufferView part = pl.split_k > 1 ? a.workspace.slice(ctr_bytes, a.workspace.size - ctr_bytes) : ctr;
    const BufferView b[9] = {a.streams, a.s_row,  a.out_signs, a.x_rot, a.y, pick(a.hc_x, a.y), pick(a.hc_inj, a.s_row),
                             part,      ctr};
    const uint32_t tg_mem = pl.ksplit * kRowBound[ri] * kFitqP6vBlock * 4;
    s.dispatch_threadgroups(pipe, a.n / kFitqP6vBlock, pl.split_k, 1, gemv_threads(ci->ct, ri, pl.ksplit), 1, 1, b, 9,
                            &p, sizeof p, tg_mem);
    return Status::Ok();
}

Status FitqGemvP6v::head(MetalCommandStream& s, const FitqP6vHeadArgs& a, bool argmax) {
    if (a.rows < 1 || a.rows > kMaxTokensPerStep) return bad("head: rows must be 1..8");
    if (a.n == 0 || a.k == 0 || a.n % 16 || a.k % 16) return bad("head: n, k multiples of 16");
    if (!a.streams.valid() || !a.s_row.valid() || !a.x_rot.valid()) return bad("head: streams / s_row / x_rot required");
    FitqP6vParams p;
    p.N = a.n;
    p.K = a.k;
    p.R = a.rows;
    p.x_stride = a.x_stride ? a.x_stride : a.k;
    p.y_stride = a.y_stride ? a.y_stride : a.n;
    if (p.x_stride % 4) return bad("head: x_stride must be a multiple of 4");
    p.unit = a.unit;  // plain8 => 1.0 (FitqWeight::unit of a plain8 projection)
    p.n_blocks = div_up(a.n, kFitqP6vBlock);
    const uint32_t ri = fitq_p6v_row_index(a.rows);
    const FitqP6vKernel k = static_cast<FitqP6vKernel>(
        uint32_t(argmax ? FitqP6vKernel::HeadArgmaxR1 : FitqP6vKernel::HeadLogitsR1) + ri);
    MetalPipeline pipe;
    const Status st = pipeline(k, &pipe);
    if (!st.ok()) return st;
    if (argmax) {
        if (!a.out_id.valid() || !a.out_val.valid()) return bad("head: out_id / out_val required");
        if (!a.workspace.valid() || a.workspace.size < fitq_p6v_head_workspace_bytes(a.n)) {
            return bad("head: workspace too small");
        }
        const uint64_t blk = align256(uint64_t(8) * p.n_blocks * 4);
        const BufferView ctr = a.workspace.slice(0, 256);
        const BufferView bv = a.workspace.slice(256, blk);
        const BufferView bi = a.workspace.slice(256 + blk, blk);
        const BufferView b[9] = {a.streams, a.s_row, a.x_rot, pick(a.logits, a.x_rot), bv, bi, ctr, a.out_id, a.out_val};
        s.dispatch_threadgroups(pipe, p.n_blocks, 1, 1, 256, 1, 1, b, 9, &p, sizeof p, 0);
        return Status::Ok();
    }
    if (!a.logits.valid()) return bad("head: logits required");
    const BufferView b[9] = {a.streams, a.s_row, a.x_rot, a.logits, a.x_rot, a.x_rot, a.x_rot, a.x_rot, a.x_rot};
    s.dispatch_threadgroups(pipe, p.n_blocks, 1, 1, 256, 1, 1, b, 9, &p, sizeof p, 0);
    return Status::Ok();
}

Status FitqGemvP6v::lm_head_logits(MetalCommandStream& s, const FitqP6vHeadArgs& a) { return head(s, a, false); }

Status FitqGemvP6v::lm_head_argmax(MetalCommandStream& s, const FitqP6vHeadArgs& a) { return head(s, a, true); }

}  // namespace dynamo

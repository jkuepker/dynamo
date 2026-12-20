// src/kernels/fitq_moe_p6v.mm — Phase V FITQ routed-MoE decode / verify (see fitq_moe_p6v.hpp).

#include "kernels/fitq_moe_p6v.hpp"

#include <cstdlib>
#include <string>

namespace dynamo {

namespace {

enum Kind : uint8_t { kGu = 0, kDn = 1, kCb = 2, kGroup = 3, kGuGrp = 4, kDnGrp = 5, kGuOne = 6, kDnOne = 7 };

struct KInfo {
    const char* name;
    Kind        kind;
    uint32_t    threads;
    uint32_t    ks;  // gate_up threadgroup-internal K split
    uint32_t    pf;  // tile loads in flight per simdgroup (max over codes; plain8 may differ)
};

constexpr std::array<KInfo, kFitqMoeP6vKernelCount> kInfo = {{
    {"dyn_fitq_moe_gu_p6v_k4", kGu, 1024, 4, 8},
    {"dyn_fitq_moe_gu_p6v_k1", kGu, 256, 1, 8},
    {"dyn_fitq_moe_dn_p6v", kDn, 256, 1, 8},
    {"dyn_fitq_moe_cb_p6v", kCb, 256, 1, 1},
    {"dyn_fitq_moe_group_p6v", kGroup, 256, 1, 1},
    {"dyn_fitq_moe_gu_grp_p6v_k4", kGuGrp, 1024, 4, 8},
    {"dyn_fitq_moe_gu_grp_p6v_k1", kGuGrp, 256, 1, 8},
    {"dyn_fitq_moe_dn_grp_p6v", kDnGrp, 256, 1, 8},
    {"dyn_fitq_moe_gu_one_p6v_k4", kGuOne, 1024, 4, 8},
    {"dyn_fitq_moe_gu_one_p6v_k1", kGuOne, 256, 1, 8},
    {"dyn_fitq_moe_dn_one_p6v", kDnOne, 256, 1, 8},
}};
static_assert(kInfo[kFitqMoeP6vKernelCount - 1].name != nullptr, "kernel table must cover every FitqMoeP6vKernel");

constexpr uint32_t kMaxTopK = 8;    // DYN_P6V_MAX_K
constexpr uint32_t kMaxDff  = 512;  // DYN_P6V_MAX_I
// Group workspace (DYN_P6V_GRP_*): indirect args gu_grp @ 0, dn_grp @ 12, gu_one @ 24, dn_one @ 36; chunks gu @ 64,
// dn @ 1600 (<= 128 / 2, 24 B each); single-pair lists gu @ 3136, dn @ 3648 (<= 128, 4 B each).
constexpr uint64_t kGrpArgsGu = 0, kGrpArgsDn = 12, kGrpArgsGuOne = 24, kGrpArgsDnOne = 36;
constexpr uint64_t kGrpBytes = 64 + 2 * 24 * (kFitqMoeP6vGroupMaxPairs / 2) + 2 * 4 * kFitqMoeP6vGroupMaxPairs;
static_assert(kGrpBytes == 4160, "DYN_P6V_GRP_ONE_DN + 4 * DYN_P6V_GRP_MAX_P");

const KInfo& info(FitqMoeP6vKernel k) { return kInfo[static_cast<size_t>(k)]; }

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "fitq_p6v: " + m); }

const BufferView& pick(const BufferView& v, const BufferView& fallback) { return v.valid() ? v : fallback; }

uint64_t span_bytes(uint32_t rows, uint32_t stride, uint32_t cols, uint32_t esz) {
    return (uint64_t(rows - 1) * stride + cols) * esz;
}

}  // namespace

FitqMoeP6vOpts fitq_moe_p6v_opts_from_env() noexcept {
    FitqMoeP6vOpts o;
    o.enable = !env_on("DYNAMO_NO_P6V_FITQ_MOE_DEC");
    o.strict = env_on("DYNAMO_P6V_FITQ_MOE_STRICT");
    o.grouped = !env_on("DYNAMO_NO_P6V_FITQ_MOE_GRP");
    return o;
}

const char* fitq_moe_p6v_kernel_name(FitqMoeP6vKernel k) noexcept {
    const size_t i = static_cast<size_t>(k);
    return i < kFitqMoeP6vKernelCount ? kInfo[i].name : "";
}

uint64_t fitq_moe_p6v_gu_bytes(uint32_t rows, uint32_t top_k, uint32_t d_ff) noexcept {
    return uint64_t(rows) * top_k * d_ff * 2u * 2u;
}

uint64_t fitq_moe_p6v_y_bytes(uint32_t rows, uint32_t top_k, uint32_t d_model) noexcept {
    return uint64_t(rows) * top_k * d_model * 2u;
}

uint64_t fitq_moe_p6v_group_ws_bytes(uint32_t max_pairs, uint32_t n_experts) noexcept {
    // Fixed layout (capacity kFitqMoeP6vGroupMaxPairs); n_experts only bounds the ids in the group pass.
    (void)n_experts;
    return max_pairs <= kFitqMoeP6vGroupMaxPairs ? kGrpBytes : UINT64_MAX;
}

Status FitqMoeP6v::init(MetalDevice& dev) { return init(dev, fitq_moe_p6v_opts_from_env()); }

Status FitqMoeP6v::init(MetalDevice& dev, const FitqMoeP6vOpts& opts) {
    dev_ = &dev;
    opts_ = opts;
    pipes_ = {};
    state_.fill(0);
    return Status::Ok();
}

Status FitqMoeP6v::pipeline(FitqMoeP6vKernel k, MetalPipeline* out) {
    const size_t i = static_cast<size_t>(k);
    if (dev_ == nullptr || i >= kFitqMoeP6vKernelCount) return bad("pipeline: not initialized / bad kernel");
    if (state_[i] == 0) {
        Status st = dev_->get_pipeline(kInfo[i].name, &pipes_[i]);
        if (st.ok() && pipes_[i].max_threads_per_threadgroup != 0 &&
            pipes_[i].max_threads_per_threadgroup < kInfo[i].threads) {
            st = Status::Err(ErrorCode::Unsupported,
                             "max_threads_per_threadgroup " + std::to_string(pipes_[i].max_threads_per_threadgroup) +
                                 " < " + std::to_string(kInfo[i].threads));
        }
        state_[i] = st.ok() ? 1 : 2;
        if (!st.ok()) {
            return Status::Err(ErrorCode::Unsupported,
                               std::string("fitq_p6v: kernel ") + kInfo[i].name + " unavailable: " + st.message);
        }
    }
    if (state_[i] == 2) {
        return Status::Err(ErrorCode::Unsupported, std::string("fitq_p6v: kernel ") + kInfo[i].name + " unavailable");
    }
    *out = pipes_[i];
    return Status::Ok();
}

Status FitqMoeP6v::check(const FitqMoeP6vArgs& a) const {
    if (a.rows == 0 || a.top_k == 0 || a.top_k > kMaxTopK) return bad("rows >= 1 and 1 <= top_k <= 8 required");
    if (a.d_ff == 0 || a.d_ff % 256u || a.d_ff > kMaxDff) return bad("d_ff must be a multiple of 256, <= 512");
    if (a.d_model == 0 || a.d_model % 128u) return bad("d_model must be a multiple of 128");
    const uint32_t xs = a.x_stride ? a.x_stride : a.d_model;
    if (xs % 4u || xs < a.d_model) return bad("x_stride must be a multiple of 4, >= d_model");
    const uint64_t P = uint64_t(a.rows) * a.top_k;
    if (!a.ids.valid() || a.ids.size < P * 4u) return bad("ids view too small");
    return Status::Ok();
}

Status FitqMoeP6v::check_group(const FitqMoeP6vArgs& a) const {
    Status st = check(a);
    if (!st.ok()) return st;
    const uint64_t P = uint64_t(a.rows) * a.top_k;
    if (P > kFitqMoeP6vGroupMaxPairs) return bad("grouped: rows * top_k must be <= 128");
    if (a.n_experts == 0 || a.n_experts > kFitqMoeP6vGroupMaxExperts) return bad("grouped: 1 <= n_experts <= 1024");
    if (!a.group_ws.valid() || a.group_ws.gpu_addr == 0 ||
        a.group_ws.size < fitq_moe_p6v_group_ws_bytes(uint32_t(P), a.n_experts)) {
        return bad("grouped: group_ws view too small");
    }
    return Status::Ok();
}

bool FitqMoeP6v::grouped_ok(const FitqMoeP6vArgs& a) const noexcept {
    return opts_.grouped && a.rows >= 2 && a.top_k > 0 && a.group_ws.valid() && a.group_ws.gpu_addr != 0 &&
           a.n_experts > 0 && a.n_experts <= kFitqMoeP6vGroupMaxExperts &&
           uint64_t(a.rows) * a.top_k <= kFitqMoeP6vGroupMaxPairs &&
           a.group_ws.size >= fitq_moe_p6v_group_ws_bytes(a.rows * a.top_k, a.n_experts);
}

Status FitqMoeP6v::group(MetalCommandStream& s, const FitqMoeP6vArgs& a) {
    Status st = check_group(a);
    if (!st.ok()) return st;
    MetalPipeline pl;
    st = pipeline(FitqMoeP6vKernel::Group, &pl);
    if (!st.ok()) return st;
    FitqMoeP6vParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.I = a.d_ff;
    p.D = a.d_model;
    p.gx_gu = 2u * a.d_ff / 128u;
    p.gx_dn = a.d_model / 128u;
    p.n_experts = a.n_experts;
    if (!a.gate_up_refs.valid() || !a.down_refs.valid()) return bad("group: gate_up / down refs views");
    const BufferView b[4] = {a.ids, a.group_ws, a.gate_up_refs, a.down_refs};
    s.dispatch_threadgroups(pl, 1, 1, 1, info(FitqMoeP6vKernel::Group).threads, 1, 1, b, 4, &p, sizeof p, 0);
    return Status::Ok();
}

Status FitqMoeP6v::gate_up_grouped(MetalCommandStream& s, const FitqMoeP6vArgs& a, FitqMoeP6vKernel k) {
    const KInfo& ki = info(k);
    if (ki.kind != kGuGrp) return bad("gate_up_grouped: not a grouped gate_up kernel");
    const FitqMoeP6vKernel k1 = k == FitqMoeP6vKernel::GuGrpK4 ? FitqMoeP6vKernel::GuOneK4 : FitqMoeP6vKernel::GuOneK1;
    const KInfo& ki1 = info(k1);
    Status st = check_group(a);
    if (!st.ok()) return st;
    if ((a.d_model / 16u) % (ki.ks * ki.pf)) return bad("gate_up_grouped: (d_model / 16) % (split * pf) != 0");
    if (!a.x_rot.valid() || !a.gate_up_refs.valid() || !a.gu.valid() ||
        a.gu.size < fitq_moe_p6v_gu_bytes(a.rows, a.top_k, a.d_ff)) {
        return bad("gate_up_grouped: x_rot / refs / gu views");
    }
    MetalPipeline pl, pl1;
    st = pipeline(k, &pl);
    if (st.ok()) st = pipeline(k1, &pl1);
    if (!st.ok()) return st;
    FitqMoeP6vParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.I = a.d_ff;
    p.D = a.d_model;
    p.x_stride = a.x_stride ? a.x_stride : a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    const BufferView b[4] = {a.gate_up_refs, a.x_rot, a.group_ws, a.gu};
    s.dispatch_threadgroups_indirect(pl, a.group_ws.gpu_addr + kGrpArgsGu, ki.threads, 1, 1, b, 4, &p, sizeof p, 0);
    const BufferView b1[5] = {a.gate_up_refs, a.x_rot, a.ids, a.gu, a.group_ws};
    s.dispatch_threadgroups_indirect(pl1, a.group_ws.gpu_addr + kGrpArgsGuOne, ki1.threads, 1, 1, b1, 5, &p, sizeof p,
                                     0);
    return Status::Ok();
}

Status FitqMoeP6v::down_grouped(MetalCommandStream& s, const FitqMoeP6vArgs& a) {
    const KInfo& ki = info(FitqMoeP6vKernel::DnGrp);
    Status st = check_group(a);
    if (!st.ok()) return st;
    if ((a.d_ff / 16u) % ki.pf) return bad("down_grouped: (d_ff / 16) % pf != 0");
    const uint64_t P = uint64_t(a.rows) * a.top_k;
    if (!a.gu.valid() || !a.weights.valid() || !a.down_refs.valid() || !a.y.valid() ||
        a.gu.size < fitq_moe_p6v_gu_bytes(a.rows, a.top_k, a.d_ff) || a.weights.size < P * 2u ||
        a.y.size < fitq_moe_p6v_y_bytes(a.rows, a.top_k, a.d_model)) {
        return bad("down_grouped: gu / weights / refs / y views");
    }
    MetalPipeline pl, pl1;
    st = pipeline(FitqMoeP6vKernel::DnGrp, &pl);
    if (st.ok()) st = pipeline(FitqMoeP6vKernel::DnOne, &pl1);
    if (!st.ok()) return st;
    FitqMoeP6vParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.I = a.d_ff;
    p.D = a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    const BufferView b[5] = {a.down_refs, a.gu, a.group_ws, a.weights, a.y};
    s.dispatch_threadgroups_indirect(pl, a.group_ws.gpu_addr + kGrpArgsDn, ki.threads, 1, 1, b, 5, &p, sizeof p, 0);
    const BufferView b1[6] = {a.down_refs, a.gu, a.ids, a.weights, a.y, a.group_ws};
    s.dispatch_threadgroups_indirect(pl1, a.group_ws.gpu_addr + kGrpArgsDnOne, ki.threads, 1, 1, b1, 6, &p, sizeof p,
                                     0);
    return Status::Ok();
}

Status FitqMoeP6v::gate_up(MetalCommandStream& s, const FitqMoeP6vArgs& a, FitqMoeP6vKernel k) {
    const KInfo& ki = info(k);
    if (ki.kind != kGu) return bad("gate_up: not a gate_up kernel");
    Status st = check(a);
    if (!st.ok()) return st;
    if ((a.d_model / 16u) % (ki.ks * ki.pf)) return bad("gate_up: (d_model / 16) % (split * pf) != 0");
    const uint64_t P = uint64_t(a.rows) * a.top_k;
    if (!a.x_rot.valid() || !a.gate_up_refs.valid() || !a.gu.valid() ||
        a.gu.size < fitq_moe_p6v_gu_bytes(a.rows, a.top_k, a.d_ff)) {
        return bad("gate_up: x_rot / refs / gu views");
    }
    MetalPipeline pl;
    st = pipeline(k, &pl);
    if (!st.ok()) return st;
    FitqMoeP6vParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.I = a.d_ff;
    p.D = a.d_model;
    p.x_stride = a.x_stride ? a.x_stride : a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    const BufferView b[4] = {a.gate_up_refs, a.x_rot, a.ids, a.gu};
    s.dispatch_threadgroups(pl, 2u * a.d_ff / 128u, uint32_t(P), 1, ki.threads, 1, 1, b, 4, &p, sizeof p, 0);
    return Status::Ok();
}

Status FitqMoeP6v::down(MetalCommandStream& s, const FitqMoeP6vArgs& a, FitqMoeP6vKernel k) {
    const KInfo& ki = info(k);
    if (ki.kind != kDn) return bad("down: not a down kernel");
    Status st = check(a);
    if (!st.ok()) return st;
    if ((a.d_ff / 16u) % ki.pf) return bad("down: (d_ff / 16) % pf != 0");
    const uint64_t P = uint64_t(a.rows) * a.top_k;
    if (!a.gu.valid() || !a.weights.valid() || !a.down_refs.valid() || !a.y.valid() ||
        a.gu.size < fitq_moe_p6v_gu_bytes(a.rows, a.top_k, a.d_ff) || a.weights.size < P * 2u ||
        a.y.size < fitq_moe_p6v_y_bytes(a.rows, a.top_k, a.d_model)) {
        return bad("down: gu / weights / refs / y views");
    }
    MetalPipeline pl;
    st = pipeline(k, &pl);
    if (!st.ok()) return st;
    FitqMoeP6vParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.I = a.d_ff;
    p.D = a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    const BufferView b[5] = {a.down_refs, a.gu, a.ids, a.weights, a.y};
    s.dispatch_threadgroups(pl, a.d_model / 128u, uint32_t(P), 1, ki.threads, 1, 1, b, 5, &p, sizeof p, 0);
    return Status::Ok();
}

Status FitqMoeP6v::combine(MetalCommandStream& s, const FitqMoeP6vArgs& a) {
    Status st = check(a);
    if (!st.ok()) return st;
    if (!a.y.valid() || a.y.size < fitq_moe_p6v_y_bytes(a.rows, a.top_k, a.d_model)) return bad("combine: y view");
    FitqMoeP6vParams p;
    const uint32_t os = a.out_stride ? a.out_stride : a.d_model;
    if (!a.out.valid() || a.out.size < span_bytes(a.rows, os, a.d_model, 2)) return bad("combine: out view too small");
    p.R = a.rows;
    p.top_k = a.top_k;
    p.I = a.d_ff;
    p.D = a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    p.out_stride = os;
    p.flags = a.expert_order ? kFitqMoeP6vFlagExpertOrder : 0u;
    if (a.has_shared) {
        p.shared_stride = a.shared_stride ? a.shared_stride : a.d_model;
        p.gate_stride = a.gate_stride ? a.gate_stride : 1u;
        if (!a.shared.valid() || !a.shared_gate.valid() ||
            a.shared.size < span_bytes(a.rows, p.shared_stride, a.d_model, 2) ||
            a.shared_gate.size < span_bytes(a.rows, p.gate_stride, 1, 2)) {
            return bad("combine: shared / shared_gate views too small");
        }
        p.flags |= kFitqMoeP6vFlagShared;
    }
    if (a.hc_fuse) {
        p.hc_count = a.hc_count;
        p.hc_row_stride = a.hc_row_stride ? a.hc_row_stride : a.hc_count * a.d_model;
        p.inj_stride = a.inj_stride ? a.inj_stride : a.hc_count;
        if (a.hc_count == 0 || p.hc_row_stride < a.hc_count * a.d_model || !a.hc_x.valid() || !a.hc_inj.valid() ||
            a.hc_x.size < span_bytes(a.rows, p.hc_row_stride, a.hc_count * a.d_model, 2) ||
            a.hc_inj.size < span_bytes(a.rows, p.inj_stride, a.hc_count, 2)) {
            return bad("combine: hc_x / hc_inj views too small");
        }
        p.flags |= kFitqMoeP6vFlagHc;
    }
    MetalPipeline pl;
    st = pipeline(FitqMoeP6vKernel::Cb, &pl);
    if (!st.ok()) return st;
    const BufferView b[7] = {a.y,
                             a.ids,
                             a.out,
                             pick(a.shared, a.out),
                             pick(a.shared_gate, a.out),
                             pick(a.hc_x, a.out),
                             pick(a.hc_inj, a.out)};
    s.dispatch_threadgroups(pl, (a.d_model + 255u) / 256u, a.rows, 1, 256, 1, 1, b, 7, &p, sizeof p, 0);
    return Status::Ok();
}

Status FitqMoeP6v::run(MetalCommandStream& s, const FitqMoeP6vArgs& a) {
    if (grouped_ok(a)) {
        const FitqMoeP6vKernel gk = opts_.strict ? FitqMoeP6vKernel::GuGrpK1 : FitqMoeP6vKernel::GuGrpK4;
        MetalPipeline pl;
        // Missing grouped pipelines (state cached) fall back to the direct chain below.
        const FitqMoeP6vKernel ok1 = opts_.strict ? FitqMoeP6vKernel::GuOneK1 : FitqMoeP6vKernel::GuOneK4;
        if (pipeline(FitqMoeP6vKernel::Group, &pl).ok() && pipeline(gk, &pl).ok() && pipeline(ok1, &pl).ok() &&
            pipeline(FitqMoeP6vKernel::DnGrp, &pl).ok() && pipeline(FitqMoeP6vKernel::DnOne, &pl).ok()) {
            Status st = group(s, a);
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            st = gate_up_grouped(s, a, gk);
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            st = down_grouped(s, a);
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            return combine(s, a);
        }
    }
    Status st = gate_up(s, a, opts_.strict ? FitqMoeP6vKernel::GuK1 : FitqMoeP6vKernel::GuK4);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    st = down(s, a, FitqMoeP6vKernel::Dn);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    return combine(s, a);
}

}  // namespace dynamo

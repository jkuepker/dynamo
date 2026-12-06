// src/models/qwen4/kernels/qwen4_kernels.mm — Qwen4 Metal 4 pipeline cache + monomorphic dispatchers.
//
// See qwen4_kernels.hpp for the encoding / hazard rules. Every dispatcher validates its arguments (cheap
// integer checks, no allocation on success) and encodes with stack-resident buffer arrays + inline params.

#include "qwen4_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dynamo::qwen4 {

namespace {

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.gpu_addr != 0 && v.size >= bytes;
}

// [a, a + na) and [b, b + nb) overlap in GPU VA space.
inline bool overlaps(const BufferView& a, const BufferView& b) noexcept {
    return a.gpu_addr < b.gpu_addr + b.size && b.gpu_addr < a.gpu_addr + a.size;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

// Bytes needed by a strided row-major tensor: (rows - 1) * stride + width elements.
inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0 ? 0 : (uint64_t(rows - 1) * stride + width) * elem;
}

inline void barrier(MetalCommandStream& s) {
    s.stage_barrier(StageBarrier::DispatchToDispatch);
}

template <size_t N, typename P>
inline void encode(MetalCommandStream& s, const MetalPipeline& pso,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx,
                   const std::array<BufferView, N>& bufs, const P& params) {
    s.dispatch_threadgroups(pso, gx, gy, gz, tx, 1, 1, bufs.data(), static_cast<uint32_t>(N),
                            &params, static_cast<uint32_t>(sizeof(P)), 0);
}

#define QW4_REQUIRE(cond, msg) \
    do {                       \
        if (!(cond)) {         \
            return bad(msg);   \
        }                      \
    } while (0)

#define QW4_TRY(expr)                 \
    do {                              \
        const Status _st = (expr);    \
        if (!_st.ok()) {              \
            return _st;               \
        }                             \
    } while (0)

} // namespace

// =========================================================================================================
// Host helpers
// =========================================================================================================
void rope_inv_freq_fp32(float theta, float* out32) {
    for (uint32_t i = 0; i < QW4_ROT_PAIRS; ++i) {
        const float e = static_cast<float>(2u * i) / static_cast<float>(QW4_ROT_DIM);
        out32[i] = 1.0f / std::pow(theta, e);
    }
}

void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const Qw4PleHashConsts& hc, uint32_t* out) {
    auto hist = [&](int64_t t) -> int32_t { return t == 0 ? ctx[0] : (t == 1 ? ctx[1] : ids[t - 2]); };
    for (uint32_t r = 0; r < rows; ++r) {
        const int64_t t = int64_t(r) + 2;
        const int32_t s0 = hist(t);
        const int32_t s1 = hist(t - 1);
        const int32_t s2 = (s1 == eos) ? eos : hist(t - 2);
        const uint64_t m2 = (uint64_t(uint32_t(s0)) * hc.mult[0]) ^ (uint64_t(uint32_t(s1)) * hc.mult[1]);
        const uint64_t m3 = m2 ^ (uint64_t(uint32_t(s2)) * hc.mult[2]);
        for (uint32_t h = 0; h < QW4_PLE_HEADS; ++h) {
            const uint64_t mixed = h < 8 ? m2 : m3;
            out[size_t(r) * QW4_PLE_HEADS + h] = uint32_t(mixed % hc.prime[h]) + hc.off[h];
        }
    }
}

Status load_qwen4_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path) {
    std::string path;
    QW4_TRY(resolve_metallib_path(cfg, kQwen4MetallibName, &path));
    QW4_TRY(dev.load_metallib(path));
    if (out_path != nullptr) *out_path = path;
    return Status::Ok();
}

Status Qwen4Kernels::init(MetalDevice& dev) {
    ready_ = false;
    for (size_t i = 0; i < kKernelNames.size(); ++i) {
        Status st = dev.get_pipeline(kKernelNames[i], &pipes_[i]);
        if (!st.ok()) {
            return Status::Err(st.code, std::string("Qwen4Kernels::init: ") + st.message);
        }
        if (!pipes_[i].valid()) {
            return Status::Err(ErrorCode::MetalError,
                               std::string("Qwen4Kernels::init: invalid pipeline ") + kKernelNames[i]);
        }
    }
    ready_ = true;
    return Status::Ok();
}

// =========================================================================================================
// Dense BF16 GEMV / FP8_Block128 GEMV
// =========================================================================================================
Status Qwen4Kernels::bf16_gemv(MetalCommandStream& s, const Bf16GemvArgs& a) const {
    QW4_REQUIRE(ready_, "bf16_gemv: kernels not initialised");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.n > 0 && a.k > 0, "bf16_gemv: empty shape");
    QW4_REQUIRE((a.k % 8u) == 0 && (xs % 8u) == 0, "bf16_gemv: k and x_stride must be multiples of 8");
    QW4_REQUIRE(xs >= a.k && ys >= a.n, "bf16_gemv: stride smaller than row");
    QW4_REQUIRE(!(a.hc_fuse && a.out_f32), "bf16_gemv: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4_REQUIRE(has(a.w, uint64_t(a.n) * a.k * 2u), "bf16_gemv: weight view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2)), "bf16_gemv: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "bf16_gemv: y view too small");
    if (a.hc_fuse) {
        QW4_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "bf16_gemv: hc_count out of range");
        QW4_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2)), "bf16_gemv: hc_x view too small");
        QW4_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2)), "bf16_gemv: hc_inj view too small");
    }
    const MetalPipeline& pso = pipeline(Kernel::Bf16Gemv);
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - r0);
        Qw4GemvParams p{};
        p.n = a.n;
        p.k = a.k;
        p.rows = rr;
        p.x_stride = xs;
        p.y_stride = ys;
        p.out_f32 = a.out_f32 ? 1u : 0u;
        p.hc_fuse = a.hc_fuse ? 1u : 0u;
        p.hc_count = a.hc_count;
        p.hc_row_stride = hs;
        p.inj_stride = is;
        const std::array<BufferView, 5> bufs = {
            a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2)),
            a.w,
            a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb)),
            a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.hc_count * a.n, 2)) : BufferView{},
            a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, span(rr, is, a.hc_count, 2)) : BufferView{},
        };
        encode(s, pso, ceil_div(a.n, 8u), 1, 1, 256, bufs, p);
    }
    return Status::Ok();
}

Status Qwen4Kernels::fp8b128_gemv(MetalCommandStream& s, const Fp8GemvArgs& a) const {
    QW4_REQUIRE(ready_, "fp8b128_gemv: kernels not initialised");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    QW4_REQUIRE(a.rows > 0 && a.n > 0 && a.k > 0, "fp8b128_gemv: empty shape");
    QW4_REQUIRE((a.n % 128u) == 0 && (a.k % 128u) == 0, "fp8b128_gemv: n and k must be multiples of 128");
    QW4_REQUIRE((xs % 4u) == 0 && xs >= a.k && ys >= a.n, "fp8b128_gemv: bad strides");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4_REQUIRE(has(a.w, uint64_t(a.n) * a.k), "fp8b128_gemv: weight view too small");
    QW4_REQUIRE(has(a.scale, uint64_t(a.n / 128u) * (a.k / 128u) * 4u), "fp8b128_gemv: scale view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2)), "fp8b128_gemv: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "fp8b128_gemv: y view too small");
    const MetalPipeline& pso = pipeline(Kernel::Fp8b128Gemv);
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - r0);
        Qw4GemvParams p{};
        p.n = a.n;
        p.k = a.k;
        p.rows = rr;
        p.x_stride = xs;
        p.y_stride = ys;
        p.out_f32 = a.out_f32 ? 1u : 0u;
        const std::array<BufferView, 4> bufs = {
            a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2)),
            a.w,
            a.scale,
            a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb)),
        };
        encode(s, pso, ceil_div(a.n, 8u), 1, 1, 256, bufs, p);
    }
    return Status::Ok();
}

// =========================================================================================================
// MoE
// =========================================================================================================
Status Qwen4Kernels::moe_route(MetalCommandStream& s, const MoeRouteArgs& a) const {
    QW4_REQUIRE(ready_, "moe_route: kernels not initialised");
    const uint32_t ls = or_default(a.logit_stride, a.n_experts);
    QW4_REQUIRE(a.rows > 0 && a.n_experts > 0 && a.n_experts <= 1024, "moe_route: n_experts must be 1..1024");
    QW4_REQUIRE(a.top_k > 0 && a.top_k <= 16 && a.top_k <= a.n_experts, "moe_route: top_k must be 1..16");
    QW4_REQUIRE(has(a.logits, span(a.rows, ls, a.n_experts, 2)), "moe_route: logits view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_route: ids view too small");
    QW4_REQUIRE(has(a.weights, uint64_t(a.rows) * a.top_k * 2u), "moe_route: weights view too small");
    QW4_REQUIRE(has(a.probs, uint64_t(a.rows) * a.n_experts * 4u), "moe_route: probs view too small");
    Qw4RouteParams p{a.rows, a.n_experts, a.top_k, ls};
    const std::array<BufferView, 4> bufs = {a.logits, a.ids, a.weights, a.probs};
    encode(s, pipeline(Kernel::MoeRoute), a.rows, 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_union(MetalCommandStream& s, const MoeUnionArgs& a) const {
    QW4_REQUIRE(ready_, "moe_union: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "moe_union: rows must be 1..8");
    QW4_REQUIRE(a.top_k > 0 && a.top_k <= 16 && a.n_experts <= 1024, "moe_union: bad top_k / n_experts");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_union: ids view too small");
    QW4_REQUIRE(has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u), "moe_union: union_ids view too small");
    QW4_REQUIRE(has(a.union_count, 4u), "moe_union: union_count view too small");
    Qw4MoeUnionParams p{a.rows, a.top_k, a.n_experts, 0};
    const std::array<BufferView, 3> bufs = {a.ids, a.union_ids, a.union_count};
    encode(s, pipeline(Kernel::MoeUnion), 1, 1, 1, 32, bufs, p);
    return Status::Ok();
}

namespace {

Status check_experts(const MoeExpertWeights& ew) {
    QW4_REQUIRE(ew.n_experts > 0 && ew.d_model > 0 && ew.d_ff > 0, "moe: empty expert shape");
    QW4_REQUIRE((ew.d_model % 128u) == 0 && (ew.d_ff % 128u) == 0, "moe: d_model / d_ff must be multiples of 128");
    const uint64_t wb = uint64_t(ew.n_experts) * ew.d_ff * ew.d_model;
    const uint64_t sb = uint64_t(ew.n_experts) * (ew.d_ff / 128u) * (ew.d_model / 128u) * 4u;
    QW4_REQUIRE(has(ew.w_gate, wb) && has(ew.w_up, wb) && has(ew.w_down, wb), "moe: expert weight view too small");
    QW4_REQUIRE(has(ew.s_gate, sb) && has(ew.s_up, sb) && has(ew.s_down, sb), "moe: expert scale view too small");
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::moe_gate_up(MetalCommandStream& s, const MoeGateUpArgs& a) const {
    QW4_REQUIRE(ready_, "moe_gate_up: kernels not initialised");
    QW4_TRY(check_experts(a.ew));
    const uint32_t xs = or_default(a.x_stride, a.ew.d_model);
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS && a.top_k > 0 && a.top_k <= 16, "moe_gate_up: bad rows/top_k");
    QW4_REQUIRE((xs % 4u) == 0, "moe_gate_up: x_stride must be a multiple of 4");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.ew.d_model, 2)), "moe_gate_up: x view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) &&
                    has(a.union_count, 4u),
                "moe_gate_up: routing views too small");
    QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_gate_up: h view too small");
    Qw4MoeExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, xs, a.ew.n_experts, 0, 0};
    const std::array<BufferView, 9> bufs = {a.x,          a.ids,       a.union_ids, a.union_count, a.ew.w_gate,
                                            a.ew.s_gate,  a.ew.w_up,   a.ew.s_up,   a.h};
    encode(s, pipeline(Kernel::MoeGateUp), ceil_div(a.ew.d_ff, 8u), a.rows * a.top_k, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_down(MetalCommandStream& s, const MoeDownArgs& a) const {
    QW4_REQUIRE(ready_, "moe_down: kernels not initialised");
    QW4_TRY(check_experts(a.ew));
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS && a.top_k > 0 && a.top_k <= 16, "moe_down: bad rows/top_k");
    QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_down: h view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.weights, uint64_t(a.rows) * a.top_k * 2u) &&
                    has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_count, 4u),
                "moe_down: routing views too small");
    QW4_REQUIRE(has(a.y, uint64_t(a.rows) * a.top_k * a.ew.d_model * 2u), "moe_down: y view too small");
    Qw4MoeExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, a.ew.d_ff, a.ew.n_experts, 0, 0};
    const std::array<BufferView, 8> bufs = {a.h,         a.ids,         a.weights,   a.union_ids,
                                            a.union_count, a.ew.w_down, a.ew.s_down, a.y};
    encode(s, pipeline(Kernel::MoeDown), ceil_div(a.ew.d_model, 8u), a.rows * a.top_k, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::swiglu(MetalCommandStream& s, const SwigluArgs& a) const {
    QW4_REQUIRE(ready_, "swiglu: kernels not initialised");
    const uint32_t gs = or_default(a.g_stride, a.n), us = or_default(a.u_stride, a.n), hs = or_default(a.h_stride, a.n);
    QW4_REQUIRE(a.rows > 0 && a.n > 0, "swiglu: empty shape");
    QW4_REQUIRE(has(a.g, span(a.rows, gs, a.n, 2)) && has(a.u, span(a.rows, us, a.n, 2)) &&
                    has(a.h, span(a.rows, hs, a.n, 2)),
                "swiglu: view too small");
    Qw4SwigluParams p{a.rows, a.n, gs, us, hs, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.g, a.u, a.h};
    encode(s, pipeline(Kernel::Swiglu), ceil_div(a.n, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_combine(MetalCommandStream& s, const MoeCombineArgs& a) const {
    QW4_REQUIRE(ready_, "moe_combine: kernels not initialised");
    const uint32_t ss = or_default(a.shared_stride, a.d_model);
    const uint32_t gs = or_default(a.gate_stride, 1);
    const uint32_t os = or_default(a.out_stride, a.d_model);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.d_model);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.top_k > 0 && a.top_k <= 16 && a.d_model > 0, "moe_combine: bad shape");
    QW4_REQUIRE(has(a.y_experts, uint64_t(a.rows) * a.top_k * a.d_model * 2u), "moe_combine: y view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_combine: ids view too small");
    QW4_REQUIRE(has(a.out, span(a.rows, os, a.d_model, 2)), "moe_combine: out view too small");
    if (a.has_shared) {
        QW4_REQUIRE(has(a.shared, span(a.rows, ss, a.d_model, 2)) && has(a.shared_gate, span(a.rows, gs, 1, 2)),
                    "moe_combine: shared views too small");
    }
    if (a.hc_fuse) {
        QW4_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.d_model, 2)) &&
                        has(a.hc_inj, span(a.rows, is, a.hc_count, 2)),
                    "moe_combine: hc views too small");
    }
    Qw4MoeCombineParams p{};
    p.rows = a.rows;
    p.top_k = a.top_k;
    p.d_model = a.d_model;
    p.hf_bitwise = a.hf_bitwise ? 1u : 0u;
    p.has_shared = a.has_shared ? 1u : 0u;
    p.shared_stride = ss;
    p.gate_stride = gs;
    p.out_stride = os;
    p.hc_fuse = a.hc_fuse ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride = is;
    const std::array<BufferView, 7> bufs = {
        a.y_experts, a.ids,
        a.has_shared ? a.shared : BufferView{}, a.has_shared ? a.shared_gate : BufferView{},
        a.out,
        a.hc_fuse ? a.hc_x : BufferView{}, a.hc_fuse ? a.hc_inj : BufferView{},
    };
    encode(s, pipeline(Kernel::MoeCombine), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_layer(MetalCommandStream& s, const MoeLayerArgs& a) const {
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "moe_layer: rows must be 1..8");
    const MoeExpertWeights& ew = a.experts;
    const uint32_t D = ew.d_model, E = ew.n_experts, Is = a.shared_ff;

    Bf16GemvArgs g{};
    g.x = a.x; g.w = a.w_router; g.y = a.logits; g.rows = a.rows; g.n = E; g.k = D;
    QW4_TRY(bf16_gemv(s, g));
    // Shared expert gate/up and scalar gate are independent of routing.
    g.w = a.w_sh_gate; g.y = a.sh_g; g.n = Is;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_sh_up; g.y = a.sh_u;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_sh_gate_scalar; g.y = a.sh_gate; g.n = 1;
    QW4_TRY(bf16_gemv(s, g));
    barrier(s);

    MoeRouteArgs ra{a.logits, a.ids, a.weights, a.probs, a.rows, E, a.top_k, E};
    QW4_TRY(moe_route(s, ra));
    SwigluArgs sw{a.sh_g, a.sh_u, a.sh_h, a.rows, Is, 0, 0, 0};
    QW4_TRY(swiglu(s, sw));
    barrier(s);

    MoeUnionArgs ua{a.ids, a.union_ids, a.union_count, a.rows, a.top_k, E};
    QW4_TRY(moe_union(s, ua));
    Bf16GemvArgs gd{};
    gd.x = a.sh_h; gd.w = a.w_sh_down; gd.y = a.sh_out; gd.rows = a.rows; gd.n = D; gd.k = Is;
    QW4_TRY(bf16_gemv(s, gd));
    barrier(s);

    MoeGateUpArgs gu{};
    gu.x = a.x; gu.ids = a.ids; gu.union_ids = a.union_ids; gu.union_count = a.union_count; gu.h = a.h;
    gu.ew = ew; gu.rows = a.rows; gu.top_k = a.top_k;
    QW4_TRY(moe_gate_up(s, gu));
    barrier(s);

    MoeDownArgs dn{};
    dn.h = a.h; dn.ids = a.ids; dn.weights = a.weights; dn.union_ids = a.union_ids; dn.union_count = a.union_count;
    dn.y = a.y_experts; dn.ew = ew; dn.rows = a.rows; dn.top_k = a.top_k;
    QW4_TRY(moe_down(s, dn));
    barrier(s);

    MoeCombineArgs cb{};
    cb.y_experts = a.y_experts; cb.ids = a.ids; cb.shared = a.sh_out; cb.shared_gate = a.sh_gate; cb.out = a.out;
    cb.hc_x = a.hc_x; cb.hc_inj = a.hc_inj; cb.rows = a.rows; cb.top_k = a.top_k; cb.d_model = D;
    cb.gate_stride = 1; cb.has_shared = true; cb.hf_bitwise = a.hf_bitwise; cb.hc_fuse = a.hc_fuse;
    cb.hc_count = a.hc_count;
    return moe_combine(s, cb);
}

// =========================================================================================================
// Norms / HC / RoPE
// =========================================================================================================
Status Qwen4Kernels::rmsnorm(MetalCommandStream& s, const RmsNormArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.n_seg > 0 && a.seg_len > 0, "rmsnorm: empty shape");
    const uint32_t xss = or_default(a.x_seg_stride, a.seg_len);
    const uint32_t yss = or_default(a.y_seg_stride, a.seg_len);
    const uint32_t xrs = or_default(a.x_row_stride, a.n_seg * xss);
    const uint32_t yrs = or_default(a.y_row_stride, a.n_seg * yss);
    const uint32_t wl = or_default(a.w_len, a.seg_len);
    QW4_REQUIRE((wl % a.seg_len) == 0, "rmsnorm: w_len must be a multiple of seg_len");
    QW4_REQUIRE(has(a.w, uint64_t(wl) * 2u), "rmsnorm: w view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, 0, 2) + span(a.n_seg, xss, a.seg_len, 2)), "rmsnorm: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, yrs, 0, 2) + span(a.n_seg, yss, a.seg_len, 2)), "rmsnorm: y view too small");
    Qw4RmsNormParams p{a.rows, a.n_seg, a.seg_len, xrs, xss, yrs, yss, wl, a.add_one ? 1u : 0u, a.eps, 0, 0};
    const std::array<BufferView, 3> bufs = {a.x, a.w, a.y};
    encode(s, pipeline(Kernel::RmsNorm), a.n_seg, a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::rmsnorm_gated(MetalCommandStream& s, const GatedNormArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm_gated: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.dim > 0 && (a.dim % 32u) == 0, "rmsnorm_gated: bad shape");
    const uint32_t xs = or_default(a.x_row_stride, a.heads * a.dim);
    const uint32_t zs = or_default(a.z_row_stride, a.heads * a.dim);
    const uint32_t ys = or_default(a.y_row_stride, a.heads * a.dim);
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.heads * a.dim, 2)) && has(a.z, span(a.rows, zs, a.heads * a.dim, 2)) &&
                    has(a.y, span(a.rows, ys, a.heads * a.dim, 2)) && has(a.w, uint64_t(a.dim) * 2u),
                "rmsnorm_gated: view too small");
    Qw4GatedNormParams p{a.rows, a.heads, a.dim, xs, zs, ys, a.eps, 0};
    const std::array<BufferView, 4> bufs = {a.x, a.z, a.w, a.y};
    encode(s, pipeline(Kernel::RmsNormGated), a.heads, a.rows, 1, 32, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::hc_read(MetalCommandStream& s, const HcReadArgs& a) const {
    QW4_REQUIRE(ready_, "hc_read: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0 && a.hc_count <= 8 && a.rank > 0, "hc_read: bad shape");
    const uint32_t W = a.hc_count * a.d_model;
    QW4_REQUIRE(has(a.x_in, uint64_t(a.rows) * a.d_model * 2u), "hc_read: x_in view too small");
    QW4_REQUIRE(has(a.a, uint64_t(a.rows) * a.rank * 2u) && has(a.d, uint64_t(a.rows) * a.rank * 2u) &&
                    has(a.u, uint64_t(a.rows) * W * 2u),
                "hc_read: scratch views too small");
    if (a.has_inj) {
        QW4_REQUIRE(has(a.inj, uint64_t(a.rows) * a.hc_count * 2u) &&
                        has(a.inj_raw, uint64_t(a.rows) * a.hc_count * 2u),
                    "hc_read: inj views too small");
    }

    RmsNormArgs n{};
    n.x = a.x; n.w = a.w_norm; n.y = a.normed; n.rows = a.rows; n.n_seg = a.hc_count; n.seg_len = a.d_model;
    n.w_len = W; n.add_one = true; n.eps = a.eps;
    QW4_TRY(rmsnorm(s, n));
    barrier(s);

    Bf16GemvArgs g{};
    g.x = a.normed; g.w = a.w_down; g.y = a.d; g.rows = a.rows; g.n = a.rank; g.k = W;
    QW4_TRY(bf16_gemv(s, g));
    if (a.has_inj) {
        g.w = a.w_inj; g.y = a.inj_raw; g.n = a.hc_count;
        QW4_TRY(bf16_gemv(s, g));
    }
    barrier(s);

    Qw4HcActParams p{a.rows, a.rank, a.hc_count, a.rank, a.rank, a.hc_count, a.hc_count, a.has_inj ? 1u : 0u};
    const std::array<BufferView, 4> bufs = {a.d, a.a, a.has_inj ? a.inj_raw : BufferView{},
                                            a.has_inj ? a.inj : BufferView{}};
    encode(s, pipeline(Kernel::HcLowrankAct), ceil_div(std::max(a.rank, a.hc_count), 256u), a.rows, 1, 256, bufs, p);
    barrier(s);

    Bf16GemvArgs gu{};
    gu.x = a.a; gu.w = a.w_up; gu.y = a.u; gu.rows = a.rows; gu.n = W; gu.k = a.rank;
    QW4_TRY(bf16_gemv(s, gu));
    barrier(s);

    Qw4HcMixParams mp{a.rows, a.d_model, a.hc_count, W, W, a.d_model, 0, 0};
    const std::array<BufferView, 3> mb = {a.normed, a.u, a.x_in};
    encode(s, pipeline(Kernel::HcMix), ceil_div(a.d_model, 256u), a.rows, 1, 256, mb, mp);
    return Status::Ok();
}

Status Qwen4Kernels::hc_write(MetalCommandStream& s, const HcWriteArgs& a) const {
    QW4_REQUIRE(ready_, "hc_write: kernels not initialised");
    const uint32_t xs = or_default(a.x_row_stride, a.hc_count * a.d_model);
    const uint32_t ys = or_default(a.y_stride, a.d_model);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0, "hc_write: bad shape");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.hc_count * a.d_model, 2)) && has(a.y, span(a.rows, ys, a.d_model, 2)) &&
                    has(a.inj, span(a.rows, is, a.hc_count, 2)),
                "hc_write: view too small");
    Qw4HcWriteParams p{a.rows, a.d_model, a.hc_count, xs, ys, is, 0, 0};
    const std::array<BufferView, 3> bufs = {a.x, a.y, a.inj};
    encode(s, pipeline(Kernel::HcWrite), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::embed_hc_init(MetalCommandStream& s, const EmbedArgs& a) const {
    QW4_REQUIRE(ready_, "embed_hc_init: kernels not initialised");
    const uint32_t xs = or_default(a.x_row_stride, a.hc_count * a.d_model);
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.vocab > 0, "embed_hc_init: bad shape");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * 4u) && has(a.embed, uint64_t(a.vocab) * a.d_model * 2u) &&
                    has(a.x, span(a.rows, xs, a.hc_count * a.d_model, 2)),
                "embed_hc_init: view too small");
    Qw4EmbedParams p{a.rows, a.d_model, a.hc_count, a.vocab, xs, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.ids, a.embed, a.x};
    encode(s, pipeline(Kernel::EmbedHcInit), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::rope64(MetalCommandStream& s, const RopeArgs& a) const {
    QW4_REQUIRE(ready_, "rope64: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.head_dim >= QW4_ROT_DIM, "rope64: bad shape");
    const uint32_t xhs = or_default(a.x_head_stride, a.head_dim);
    const uint32_t yhs = or_default(a.y_head_stride, a.head_dim);
    const uint32_t xrs = or_default(a.x_row_stride, a.heads * xhs);
    const uint32_t yrs = or_default(a.y_row_stride, a.heads * yhs);
    const uint32_t ps = or_default(a.pos_stride, a.rows);
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, 0, 2) + span(a.heads, xhs, a.head_dim, 2)), "rope64: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, yrs, 0, 2) + span(a.heads, yhs, a.head_dim, 2)), "rope64: y view too small");
    QW4_REQUIRE(has(a.positions, uint64_t(2u * ps + a.rows) * 4u), "rope64: positions view too small");
    QW4_REQUIRE(has(a.inv_freq, QW4_ROT_PAIRS * 4u), "rope64: inv_freq view too small");
    Qw4RopeParams p{a.rows, a.heads, a.head_dim, xrs, xhs, yrs, yhs, ps, a.sec_h, a.sec_w, 0, 0};
    const std::array<BufferView, 4> bufs = {a.x, a.positions, a.inv_freq, a.y};
    encode(s, pipeline(Kernel::Rope64), a.heads, a.rows, 1, 64, bufs, p);
    return Status::Ok();
}

// =========================================================================================================
// Gated DeltaNet
// =========================================================================================================
Status Qwen4Kernels::gdn_conv(MetalCommandStream& s, const GdnConvArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_conv: kernels not initialised");
    const uint32_t C = a.channels;
    const uint32_t xs = or_default(a.x_stride, C), ys = or_default(a.y_stride, C);
    QW4_REQUIRE(a.rows > 0 && C > 0, "gdn_conv: empty shape");
    QW4_REQUIRE(has(a.mixed, span(a.rows, xs, C, 2)) && has(a.y, span(a.rows, ys, C, 2)), "gdn_conv: x/y too small");
    QW4_REQUIRE(has(a.state_in, uint64_t(3) * C * 2u) && has(a.state_out, uint64_t(3) * C * 2u) &&
                    has(a.w, uint64_t(C) * 8u),
                "gdn_conv: state / weight view too small");
    QW4_REQUIRE(!overlaps(a.state_in, a.state_out), "gdn_conv: state_out must not alias state_in");
    if (a.write_tape) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "gdn_conv: tape requires rows <= 8");
        QW4_REQUIRE(a.tape_row_bytes >= a.tape_mixed_off + C * 2u, "gdn_conv: tape row too small");
        QW4_REQUIRE(a.rows < 2 || has(a.tape, uint64_t(a.rows - 1) * a.tape_row_bytes), "gdn_conv: tape too small");
    }
    Qw4GdnConvParams p{a.rows, C, xs, ys, a.write_tape ? 1u : 0u, a.tape_row_bytes, a.tape_mixed_off, 0};
    const std::array<BufferView, 6> bufs = {a.mixed, a.state_in, a.w, a.y, a.state_out,
                                            (a.write_tape && a.rows > 1) ? a.tape : BufferView{}};
    encode(s, pipeline(Kernel::GdnConv), ceil_div(C, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ring_commit(MetalCommandStream& s, const RingCommitArgs& a) const {
    QW4_REQUIRE(ready_, "ring_commit: kernels not initialised");
    QW4_REQUIRE(a.lags > 0 && a.channels > 0 && a.accepted > 0, "ring_commit: bad shape");
    QW4_REQUIRE(has(a.old_state, uint64_t(a.lags) * a.channels * 2u) &&
                    has(a.new_state, uint64_t(a.lags) * a.channels * 2u),
                "ring_commit: state view too small");
    QW4_REQUIRE(!overlaps(a.old_state, a.new_state), "ring_commit: new_state must not alias old_state");
    QW4_REQUIRE(has(a.rows, uint64_t(a.accepted - 1) * a.src_row_bytes + a.src_off_bytes + uint64_t(a.channels) * 2u),
                "ring_commit: rows view too small");
    Qw4RingCommitParams p{a.lags, a.channels, a.accepted, a.src_row_bytes, a.src_off_bytes, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.old_state, a.rows, a.new_state};
    encode(s, pipeline(Kernel::RingCommit), ceil_div(a.channels, 256u), a.lags, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_gates(MetalCommandStream& s, const GdnGatesArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_gates: kernels not initialised");
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(a.rows > 0 && a.hv > 0, "gdn_gates: empty shape");
    QW4_REQUIRE(has(a.a, span(a.rows, as, a.hv, 2)) && has(a.b, span(a.rows, bs, a.hv, 2)) &&
                    has(a.a_log, uint64_t(a.hv) * 2u) && has(a.dt_bias, uint64_t(a.hv) * 2u) &&
                    has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_gates: view too small");
    Qw4GdnGatesParams p{a.rows, a.hv, as, bs};
    const std::array<BufferView, 6> bufs = {a.a, a.b, a.a_log, a.dt_bias, a.beta, a.g};
    s.dispatch_threadgroups(pipeline(Kernel::GdnGates), ceil_div(a.hv, 32u), a.rows, 1, 32, 1, 1, bufs.data(), 6, &p,
                            sizeof(p), 0);
    return Status::Ok();
}

namespace {

Status check_gdn_heads(uint32_t hv, uint32_t hk) {
    QW4_REQUIRE(hv > 0 && hk > 0 && hv >= hk && (hv % hk) == 0, "gdn: hv must be a positive multiple of hk");
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::gdn_recurrent(MetalCommandStream& s, const GdnRecurrentArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_recurrent: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.rows > 0, "gdn_recurrent: rows must be > 0");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.qkv, span(a.rows, qs, width, 2)), "gdn_recurrent: qkv view too small");
    QW4_REQUIRE(has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_recurrent: gate views too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_recurrent: state views too small");
    if (a.write_out) {
        QW4_REQUIRE(has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u), "gdn_recurrent: out view too small");
    }
    if (a.write_tape) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "gdn_recurrent: tape requires rows <= 8");
        QW4_REQUIRE(trb >= gdn_tape_mixed_off(a.hk, a.hv), "gdn_recurrent: tape row too small");
        QW4_REQUIRE(a.rows < 2 || has(a.tape, uint64_t(a.rows - 1) * trb), "gdn_recurrent: tape view too small");
    }
    Qw4GdnParams p{a.rows, a.hv, a.hk, qs, a.write_out ? 1u : 0u, (a.write_tape && a.rows > 1) ? 1u : 0u, trb, 0};
    const std::array<BufferView, 7> bufs = {a.qkv, a.beta, a.g, a.state_in, a.state_out,
                                            a.write_out ? a.out : BufferView{},
                                            p.write_tape ? a.tape : BufferView{}};
    encode(s, pipeline(Kernel::GdnRecurrent), 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_replay(MetalCommandStream& s, const GdnReplayArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_replay: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.accepted > 0, "gdn_replay: accepted must be > 0");
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.tape, uint64_t(a.accepted) * trb), "gdn_replay: tape view too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_replay: state views too small");
    Qw4GdnParams p{a.accepted, a.hv, a.hk, 0, 0, 0, trb, 0};
    const std::array<BufferView, 3> bufs = {a.tape, a.state_in, a.state_out};
    encode(s, pipeline(Kernel::GdnReplay), 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_chunk(MetalCommandStream& s, const GdnChunkArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_chunk: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.tokens > 0, "gdn_chunk: tokens must be > 0");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    const uint32_t nch = ceil_div(a.tokens, QW4_GDN_CHUNK);
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.qkv, span(a.tokens, qs, width, 2)), "gdn_chunk: qkv view too small");
    QW4_REQUIRE(has(a.beta, uint64_t(a.tokens) * a.hv * 4u) && has(a.g, uint64_t(a.tokens) * a.hv * 4u),
                "gdn_chunk: gate views too small");
    QW4_REQUIRE(has(a.work, gdn_chunk_work_bytes(a.tokens, a.hv)), "gdn_chunk: work view too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_chunk: state views too small");
    QW4_REQUIRE(has(a.out, uint64_t(a.tokens) * a.hv * QW4_GDN_DV * 2u), "gdn_chunk: out view too small");
    Qw4GdnChunkParams p{a.tokens, nch, a.hv, a.hk, qs, 0, 0, 0};
    const std::array<BufferView, 4> pb = {a.qkv, a.beta, a.g, a.work};
    encode(s, pipeline(Kernel::GdnChunkPrep), nch, a.hv, 1, 128, pb, p);
    barrier(s);
    const std::array<BufferView, 4> sb = {a.work, a.state_in, a.state_out, a.out};
    encode(s, pipeline(Kernel::GdnChunkScan), 4, a.hv, 1, 128, sb, p);
    return Status::Ok();
}

// =========================================================================================================
// QSA + attention
// =========================================================================================================
Status Qwen4Kernels::qsa_compress(MetalCommandStream& s, const QsaCompressArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_compress: kernels not initialised");
    QW4_REQUIRE(a.rows > 0, "qsa_compress: rows must be > 0");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    const uint32_t g_lo = a.pos0 / QW4_QSA_RATIO;
    const uint32_t g_hi = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    if (g_hi <= g_lo) {
        return Status::Ok(); // no group completes in this step
    }
    QW4_REQUIRE(has(a.k_rows, span(a.rows, ks, QW4_QSA_DIM, 2)), "qsa_compress: k_rows view too small");
    QW4_REQUIRE(has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u) && has(a.w_norm, QW4_QSA_DIM * 2u) &&
                    has(a.inv_freq, QW4_ROT_PAIRS * 4u),
                "qsa_compress: tail / weight view too small");
    QW4_REQUIRE(has(a.pool, uint64_t(g_hi) * QW4_QSA_DIM * 2u), "qsa_compress: pool view too small");
    Qw4QsaCompressParams p{a.pos0, a.rows, g_lo, ks, a.eps, 0, 0, 0};
    const std::array<BufferView, 5> bufs = {a.k_rows, a.tail, a.w_norm, a.inv_freq, a.pool};
    encode(s, pipeline(Kernel::QsaCompress), g_hi - g_lo, 1, 1, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_tail_commit(MetalCommandStream& s, const QsaTailCommitArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_tail_commit: kernels not initialised");
    QW4_REQUIRE(a.accepted > 0, "qsa_tail_commit: accepted must be > 0");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    QW4_REQUIRE(has(a.k_rows, span(a.accepted, ks, QW4_QSA_DIM, 2)) &&
                    has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u),
                "qsa_tail_commit: view too small");
    Qw4QsaTailParams p{a.pos0, a.accepted, ks, 0};
    const std::array<BufferView, 2> bufs = {a.k_rows, a.tail};
    encode(s, pipeline(Kernel::QsaTailCommit), 1, 1, 1, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_score(MetalCommandStream& s, const QsaScoreArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_score: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.n_heads > 0, "qsa_score: bad shape");
    const uint32_t ng = (a.pos0 + a.rows) / QW4_QSA_RATIO; // cg of the last row
    if (ng == 0) {
        return Status::Ok();
    }
    const uint32_t qrs = or_default(a.q_row_stride, a.n_heads * a.q_head_stride);
    const uint32_t ss = or_default(a.score_stride, ng);
    QW4_REQUIRE(ss >= ng, "qsa_score: score_stride smaller than cg");
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.n_heads, a.q_head_stride, QW4_QSA_DIM, 2)),
                "qsa_score: q view too small");
    QW4_REQUIRE(has(a.pool, uint64_t(ng) * QW4_QSA_DIM * 2u), "qsa_score: pool view too small");
    QW4_REQUIRE(has(a.scores, span(a.rows, ss, ng, 4)), "qsa_score: scores view too small");
    Qw4QsaScoreParams p{a.rows, a.pos0, a.n_heads, qrs, a.q_head_stride, ss, ng, 0};
    const std::array<BufferView, 3> bufs = {a.q, a.pool, a.scores};
    encode(s, pipeline(Kernel::QsaScore), ceil_div(ng, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_topk(MetalCommandStream& s, const QsaTopkArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_topk: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.budget_groups > 0, "qsa_topk: bad shape");
    const uint32_t ng = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    const uint32_t ss = or_default(a.score_stride, std::max(ng, 1u));
    const uint32_t sls = or_default(a.sel_stride, a.budget_groups);
    QW4_REQUIRE(sls >= std::min(a.budget_groups, std::max(ng, 1u)), "qsa_topk: sel_stride too small");
    QW4_REQUIRE(ng == 0 || has(a.scores, span(a.rows, ss, ng, 4)), "qsa_topk: scores view too small");
    QW4_REQUIRE(has(a.sel, uint64_t(a.rows) * sls * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                "qsa_topk: sel views too small");
    Qw4QsaTopkParams p{a.rows, a.pos0, a.budget_groups, ss, sls, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {ng == 0 ? BufferView{} : a.scores, a.sel, a.sel_count};
    encode(s, pipeline(Kernel::QsaTopk), a.rows, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::kv_append(MetalCommandStream& s, const KvAppendArgs& a) const {
    QW4_REQUIRE(ready_, "kv_append: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.hk > 0 && a.head_dim > 0 && a.page_tokens > 0, "kv_append: bad shape");
    const uint32_t w = a.hk * a.head_dim;
    const uint32_t ks = or_default(a.k_row_stride, w), vs = or_default(a.v_row_stride, w);
    const uint32_t last_page = (a.pos0 + a.rows - 1) / a.page_tokens;
    QW4_REQUIRE(has(a.k, span(a.rows, ks, w, 2)) && has(a.v, span(a.rows, vs, w, 2)), "kv_append: k/v too small");
    QW4_REQUIRE(has(a.page_table, uint64_t(last_page + 1) * 4u), "kv_append: page_table too small");
    QW4_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "kv_append: pools required");
    Qw4KvAppendParams p{a.rows, a.pos0, a.hk, a.head_dim, a.page_tokens, ks, vs, 0};
    const std::array<BufferView, 5> bufs = {a.k, a.v, a.page_table, a.k_pool, a.v_pool};
    encode(s, pipeline(Kernel::KvAppend), ceil_div(w, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::attn_common(MetalCommandStream& s, const AttnArgs& a, Kernel k) const {
    QW4_REQUIRE(ready_, "attn: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.hk > 0 && (a.heads % a.hk) == 0, "attn: bad head geometry");
    QW4_REQUIRE(a.head_dim >= 32 && a.head_dim <= QW4_ATTN_MAX_HEAD_DIM && (a.head_dim % 32u) == 0,
                "attn: head_dim must be a multiple of 32 in [32, 256]");
    QW4_REQUIRE(a.page_tokens > 0, "attn: page_tokens must be > 0");
    if (k == Kernel::AttnDecode) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "attn_decode: rows must be 1..8 (use attn_ref for prefill)");
    }
    const uint32_t qhs = or_default(a.q_head_stride, a.head_dim);
    const uint32_t ghs = or_default(a.g_head_stride, a.head_dim);
    const uint32_t ohs = or_default(a.o_head_stride, a.head_dim);
    const uint32_t qrs = or_default(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = or_default(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_default(a.o_row_stride, a.heads * ohs);
    const uint32_t last_page = (a.pos0 + a.rows - 1) / a.page_tokens;
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.heads, qhs, a.head_dim, 2)), "attn: q view too small");
    QW4_REQUIRE(has(a.gate, span(a.rows, grs, 0, 2) + span(a.heads, ghs, a.head_dim, 2)), "attn: gate too small");
    QW4_REQUIRE(has(a.out, span(a.rows, ors, 0, 2) + span(a.heads, ohs, a.head_dim, 2)), "attn: out too small");
    QW4_REQUIRE(has(a.page_table, uint64_t(last_page + 1) * 4u), "attn: page_table too small");
    QW4_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "attn: pools required");
    if (a.sparse) {
        QW4_REQUIRE(has(a.sel, uint64_t(a.rows) * a.sel_stride * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                    "attn: sparse selection views too small");
    }
    Qw4AttnParams p{};
    p.rows = a.rows;
    p.pos0 = a.pos0;
    p.heads = a.heads;
    p.hk = a.hk;
    p.head_dim = a.head_dim;
    p.page_tokens = a.page_tokens;
    p.q_row_stride = qrs;
    p.q_head_stride = qhs;
    p.g_row_stride = grs;
    p.g_head_stride = ghs;
    p.o_row_stride = ors;
    p.o_head_stride = ohs;
    p.sparse = a.sparse ? 1u : 0u;
    p.sel_stride = a.sel_stride;
    p.scale = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    const std::array<BufferView, 8> bufs = {a.q,          a.gate, a.k_pool, a.v_pool, a.page_table,
                                            a.sparse ? a.sel : BufferView{},
                                            a.sparse ? a.sel_count : BufferView{}, a.out};
    encode(s, pipeline(k), a.heads, a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::attn_decode(MetalCommandStream& s, const AttnArgs& a) const {
    return attn_common(s, a, Kernel::AttnDecode);
}

Status Qwen4Kernels::attn_ref(MetalCommandStream& s, const AttnArgs& a) const {
    return attn_common(s, a, Kernel::AttnRef);
}

// =========================================================================================================
// PLE
// =========================================================================================================
Status Qwen4Kernels::ple_ngram_ids(MetalCommandStream& s, const PleIdsArgs& a) const {
    QW4_REQUIRE(ready_, "ple_ngram_ids: kernels not initialised");
    QW4_REQUIRE(a.rows > 0, "ple_ngram_ids: rows must be > 0");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * 4u) && has(a.consts, sizeof(Qw4PleHashConsts)) &&
                    has(a.row_ids, uint64_t(a.rows) * QW4_PLE_HEADS * 4u),
                "ple_ngram_ids: view too small");
    Qw4PleIdsParams p{a.rows, a.eos, a.ctx0, a.ctx1};
    const std::array<BufferView, 3> bufs = {a.ids, a.consts, a.row_ids};
    encode(s, pipeline(Kernel::PleNgramIds), ceil_div(a.rows, 64u), 1, 1, 64, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_gather(MetalCommandStream& s, const PleGatherArgs& a) const {
    QW4_REQUIRE(ready_, "ple_gather: kernels not initialised");
    const uint32_t w = a.n_heads * a.head_dim;
    const uint32_t os = or_default(a.out_stride, w);
    QW4_REQUIRE(a.rows > 0 && w > 0, "ple_gather: bad shape");
    QW4_REQUIRE(a.table.valid() && has(a.row_ids, uint64_t(a.rows) * a.n_heads * 4u) &&
                    has(a.e, span(a.rows, os, w, 2)),
                "ple_gather: view too small");
    Qw4PleGatherParams p{a.rows, a.n_heads, a.head_dim, os, a.scale, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.table, a.row_ids, a.e};
    encode(s, pipeline(Kernel::PleGather), ceil_div(w, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_gate(MetalCommandStream& s, const PleGateArgs& a) const {
    QW4_REQUIRE(ready_, "ple_gate: kernels not initialised");
    const uint32_t W = a.hc_count * a.d_model;
    const uint32_t ks = or_default(a.k_stride, W), qs = or_default(a.q_stride, W);
    const uint32_t vs = or_default(a.v_stride, a.d_model), gs = or_default(a.g_stride, W);
    QW4_REQUIRE(a.rows > 0 && W > 0, "ple_gate: bad shape");
    QW4_REQUIRE(has(a.k, span(a.rows, ks, W, 2)) && has(a.q, span(a.rows, qs, W, 2)) &&
                    has(a.v, span(a.rows, vs, a.d_model, 2)) && has(a.g, span(a.rows, gs, W, 2)),
                "ple_gate: view too small");
    Qw4PleGateParams p{a.rows, a.hc_count, a.d_model, ks, qs, vs, gs, std::sqrt(static_cast<float>(a.d_model))};
    const std::array<BufferView, 4> bufs = {a.k, a.q, a.v, a.g};
    encode(s, pipeline(Kernel::PleGate), a.hc_count, a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_conv(MetalCommandStream& s, const PleConvArgs& a) const {
    QW4_REQUIRE(ready_, "ple_conv: kernels not initialised");
    const uint32_t C = a.channels;
    const uint32_t gns = or_default(a.gn_stride, C), gs = or_default(a.g_stride, C);
    const uint32_t xs = or_default(a.x_stride, C), ps = or_default(a.ple_stride, C);
    QW4_REQUIRE(a.rows > 0 && C > 0, "ple_conv: bad shape");
    QW4_REQUIRE(has(a.gn, span(a.rows, gns, C, 2)) && has(a.g, span(a.rows, gs, C, 2)) &&
                    has(a.x, span(a.rows, xs, C, 2)) && has(a.w, uint64_t(C) * 8u),
                "ple_conv: view too small");
    QW4_REQUIRE(has(a.ring_in, uint64_t(QW4_PLE_CONV_LAGS) * C * 2u) &&
                    has(a.ring_out, uint64_t(QW4_PLE_CONV_LAGS) * C * 2u),
                "ple_conv: ring view too small");
    QW4_REQUIRE(!overlaps(a.ring_in, a.ring_out), "ple_conv: ring_out must not alias ring_in");
    if (a.write_ple) {
        QW4_REQUIRE(has(a.ple_out, span(a.rows, ps, C, 2)), "ple_conv: ple_out view too small");
    }
    Qw4PleConvParams p{a.rows, C, gns, gs, xs, a.write_ple ? 1u : 0u, ps, 0};
    const std::array<BufferView, 7> bufs = {a.gn, a.ring_in, a.w, a.g, a.x,
                                            a.write_ple ? a.ple_out : BufferView{}, a.ring_out};
    encode(s, pipeline(Kernel::PleConv), ceil_div(C, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_layer(MetalCommandStream& s, const PleLayerArgs& a) const {
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "ple_layer: rows must be 1..8");
    const uint32_t D = a.d_model, W = a.hc_count * a.d_model;

    Bf16GemvArgs g{};
    g.x = a.e; g.w = a.w_key; g.y = a.kp; g.rows = a.rows; g.n = W; g.k = D;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_value; g.y = a.v; g.n = D;
    QW4_TRY(bf16_gemv(s, g));
    RmsNormArgs nq{};
    nq.x = a.x; nq.w = a.w_norm_query; nq.y = a.qn; nq.rows = a.rows; nq.n_seg = a.hc_count; nq.seg_len = D;
    nq.w_len = W; nq.eps = a.eps;
    QW4_TRY(rmsnorm(s, nq));
    barrier(s);

    RmsNormArgs nk = nq;
    nk.x = a.kp; nk.w = a.w_norm_key; nk.y = a.kn;
    QW4_TRY(rmsnorm(s, nk));
    barrier(s);

    PleGateArgs ga{a.kn, a.qn, a.v, a.g, a.rows, a.hc_count, D, 0, 0, 0, 0};
    QW4_TRY(ple_gate(s, ga));
    barrier(s);

    RmsNormArgs nc = nq;
    nc.x = a.g; nc.w = a.w_norm_conv; nc.y = a.gn;
    QW4_TRY(rmsnorm(s, nc));
    barrier(s);

    PleConvArgs ca{};
    ca.gn = a.gn; ca.ring_in = a.ring_in; ca.w = a.w_conv; ca.g = a.g; ca.x = a.x; ca.ple_out = a.ple_out;
    ca.ring_out = a.ring_out; ca.rows = a.rows; ca.channels = W; ca.write_ple = a.ple_out.valid();
    return ple_conv(s, ca);
}

// =========================================================================================================
// Sampling
// =========================================================================================================
Status Qwen4Kernels::argmax(MetalCommandStream& s, const ArgmaxArgs& a) const {
    QW4_REQUIRE(ready_, "argmax: kernels not initialised");
    const uint32_t st = or_default(a.stride, a.vocab);
    QW4_REQUIRE(a.rows > 0 && a.vocab > 0, "argmax: bad shape");
    QW4_REQUIRE(has(a.logits, span(a.rows, st, a.vocab, 4)) && has(a.ids, uint64_t(a.rows) * 4u) &&
                    has(a.vals, uint64_t(a.rows) * 4u),
                "argmax: view too small");
    Qw4ArgmaxParams p{a.rows, a.vocab, st, 0};
    const std::array<BufferView, 3> bufs = {a.logits, a.ids, a.vals};
    encode(s, pipeline(Kernel::Argmax), a.rows, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::sample(MetalCommandStream& s, const SampleArgs& a) const {
    QW4_REQUIRE(ready_, "sample: kernels not initialised");
    const uint32_t st = or_default(a.stride, a.vocab);
    QW4_REQUIRE(a.rows > 0 && a.vocab > 0 && a.temperature > 0.0f, "sample: bad shape / temperature");
    QW4_REQUIRE(has(a.logits, span(a.rows, st, a.vocab, 4)) && has(a.ids, uint64_t(a.rows) * 4u),
                "sample: view too small");
    Qw4SampleParams p{a.rows, a.vocab, st, uint32_t(a.seed), uint32_t(a.seed >> 32), a.pos0,
                      1.0f / a.temperature, a.softcap};
    const std::array<BufferView, 2> bufs = {a.logits, a.ids};
    encode(s, pipeline(Kernel::Sample), a.rows, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::spec_verify_mode_b(MetalCommandStream& s, const ModeBArgs& a) const {
    QW4_REQUIRE(ready_, "spec_verify_mode_b: kernels not initialised");
    const uint32_t ls = or_default(a.logit_stride, a.vocab), qs = or_default(a.q_stride, a.vocab);
    QW4_REQUIRE(a.rows >= 1 && a.rows <= QW4_MAX_ROWS && a.vocab > 0 && a.n_seq > 0 && a.temperature > 0.0f,
                "spec_verify_mode_b: bad shape / temperature");
    const uint32_t K = a.rows - 1;
    QW4_REQUIRE(has(a.logits, uint64_t(a.n_seq) * a.rows * ls * 4u), "spec_verify_mode_b: logits too small");
    if (K > 0) {
        QW4_REQUIRE(has(a.q_probs, uint64_t(a.n_seq) * K * qs * 4u) && has(a.drafts, uint64_t(a.n_seq) * K * 4u),
                    "spec_verify_mode_b: draft views too small");
    }
    QW4_REQUIRE(has(a.tokens, uint64_t(a.n_seq) * a.rows * 4u) && has(a.count, uint64_t(a.n_seq) * 4u),
                "spec_verify_mode_b: output views too small");
    Qw4ModeBParams p{a.rows, a.vocab, ls, qs, uint32_t(a.seed), uint32_t(a.seed >> 32), a.pos0,
                     1.0f / a.temperature, a.softcap, a.n_seq, 0, 0};
    const std::array<BufferView, 5> bufs = {a.logits, K > 0 ? a.q_probs : BufferView{},
                                            K > 0 ? a.drafts : BufferView{}, a.tokens, a.count};
    encode(s, pipeline(Kernel::SpecVerifyModeB), a.n_seq, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::philox_fill(MetalCommandStream& s, const PhiloxArgs& a) const {
    QW4_REQUIRE(ready_, "philox_fill: kernels not initialised");
    QW4_REQUIRE(a.count > 0 && has(a.out, uint64_t(a.count) * 16u), "philox_fill: view too small");
    Qw4PhiloxParams p{a.count, uint32_t(a.key), uint32_t(a.key >> 32), a.ctr_x0, a.ctr_y, a.ctr_z, a.ctr_w, 0};
    const std::array<BufferView, 1> bufs = {a.out};
    encode(s, pipeline(Kernel::PhiloxFill), ceil_div(a.count, 256u), 1, 1, 256, bufs, p);
    return Status::Ok();
}

} // namespace dynamo::qwen4

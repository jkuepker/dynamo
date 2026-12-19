// src/kernels/fitq_nax_p6v.mm — Phase V FITQ dense NAX dispatch wrapper (see fitq_nax_p6v.hpp).

#include "kernels/fitq_nax_p6v.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace dynamo {

namespace {

constexpr std::array<const char*, kFitqNaxP6vKernelCount> kP6vNames = {{
    "dyn_fitq_p6v_decode_t2", "dyn_fitq_p6v_decode_t2p5", "dyn_fitq_p6v_decode_t3", "dyn_fitq_p6v_decode_t3p5",
    "dyn_fitq_p6v_decode_t4", "dyn_fitq_p6v_decode_t5", "dyn_fitq_p6v_decode_t6", "dyn_fitq_p6v_decode_plain8",
    "dyn_fitq_p6v_rot_a8_b128", "dyn_fitq_p6v_rot_a8_b256", "dyn_fitq_p6v_rot_a8_b2048",
    "dyn_fitq_p6v_bf_i8_bm64n128", "dyn_fitq_p6v_bf_i8_bm64n64", "dyn_fitq_p6v_bf_i8_bm16n128",
    "dyn_fitq_p6v_bf_i8_bm16n64",
    "dyn_fitq_p6v_bf_u8_bm64n128", "dyn_fitq_p6v_bf_u8_bm64n64", "dyn_fitq_p6v_bf_u8_bm16n128",
    "dyn_fitq_p6v_bf_u8_bm16n64",
    "dyn_fitq_p6v_bf_stg_t2_bm64n128", "dyn_fitq_p6v_bf_stg_t2_bm64n64", "dyn_fitq_p6v_bf_stg_t2_bm16n128",
    "dyn_fitq_p6v_bf_stg_t2_bm16n64",
    "dyn_fitq_p6v_bf_stg_t2p5_bm64n128", "dyn_fitq_p6v_bf_stg_t2p5_bm64n64", "dyn_fitq_p6v_bf_stg_t2p5_bm16n128",
    "dyn_fitq_p6v_bf_stg_t2p5_bm16n64",
    "dyn_fitq_p6v_bf_stg_t3_bm64n128", "dyn_fitq_p6v_bf_stg_t3_bm64n64", "dyn_fitq_p6v_bf_stg_t3_bm16n128",
    "dyn_fitq_p6v_bf_stg_t3_bm16n64",
    "dyn_fitq_p6v_bf_stg_t3p5_bm64n128", "dyn_fitq_p6v_bf_stg_t3p5_bm64n64", "dyn_fitq_p6v_bf_stg_t3p5_bm16n128",
    "dyn_fitq_p6v_bf_stg_t3p5_bm16n64",
    "dyn_fitq_p6v_bf_stg_t4_bm64n128", "dyn_fitq_p6v_bf_stg_t4_bm64n64", "dyn_fitq_p6v_bf_stg_t4_bm16n128",
    "dyn_fitq_p6v_bf_stg_t4_bm16n64",
    "dyn_fitq_p6v_bf_stg_t5_bm64n128", "dyn_fitq_p6v_bf_stg_t5_bm64n64", "dyn_fitq_p6v_bf_stg_t5_bm16n128",
    "dyn_fitq_p6v_bf_stg_t5_bm16n64",
    "dyn_fitq_p6v_bf_stg_t6_bm64n128", "dyn_fitq_p6v_bf_stg_t6_bm64n64", "dyn_fitq_p6v_bf_stg_t6_bm16n128",
    "dyn_fitq_p6v_bf_stg_t6_bm16n64",
    "dyn_fitq_p6v_bf_stg_plain8_bm64n128", "dyn_fitq_p6v_bf_stg_plain8_bm64n64",
    "dyn_fitq_p6v_bf_stg_plain8_bm16n128", "dyn_fitq_p6v_bf_stg_plain8_bm16n64",
    "dyn_fitq_p6v_a8_i8_bm64n128", "dyn_fitq_p6v_a8_i8_bm64n64", "dyn_fitq_p6v_a8_i8_bm16n128",
    "dyn_fitq_p6v_bf_u8_bm16n64_argmax", "dyn_fitq_p6v_argmax_blocks", "dyn_fitq_p6v_hc_write",
}};
static_assert(kP6vNames[kFitqNaxP6vKernelCount - 1] != nullptr, "kernel name table must cover every FitqNaxP6vKernel");
static_assert(sizeof(FitqNaxP6vArgmaxParams) == 16, "DynFitqP6vArgmaxParams");
static_assert(static_cast<uint32_t>(FitqNaxP6vKernel::BfStgPlain8Bm16n64) ==
                  static_cast<uint32_t>(FitqNaxP6vKernel::BfStgT2Bm64n128) + 8u * 4u - 1u,
              "bf_stg block = 8 codes x 4 tiles");

constexpr std::array<const char*, static_cast<size_t>(FitqNaxP6vRoute::Count)> kRouteNames = {
    {"base", "gemv", "stg64", "stg16", "dev64", "dev16", "a8"}};

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "fitq_p6v: " + m); }

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
uint64_t align256(uint64_t v) { return (v + 255) & ~uint64_t(255); }
const BufferView& pick(const BufferView& v, const BufferView& fallback) { return v.valid() ? v : fallback; }

bool rot_block_ok(uint32_t b) { return b == 32 || b == 64 || b == 128 || b == 256 || b == 2048; }

uint32_t gemv_split(const FitqNaxP6vLinearArgs& a) {
    return a.split_k != 0 ? a.split_k : fitq_nax_p6v_gemv_split(a.w.n, a.w.k);
}

// Workspace carve (fitq_nax_p6v_workspace_bytes): base | x_rot | part | x_bf16 | row_sums | q | s_x | rsq | wdec.
struct P6vWs {
    BufferView base, x_rot, part, x_bf16, row_sums, q, s_x, rsq, wdec;
};
// `wdec` = false (lm_head argmax): no decode-once scratch region (the vocab N x K scratch would be 508 MB).
uint64_t p6v_ws_bytes(uint32_t rows, uint32_t k, uint32_t n, uint32_t split, bool wdec = true) {
    const uint64_t M = rows, K = k, N = n, S = std::max(split, 1u);
    return align256(fitq_linear_workspace_bytes(rows, k, n, uint32_t(S))) + align256(M * K * 4) +
           align256(S * 8 * N * 4) + align256(M * K * 2) + align256(M * 4) + align256(M * K) +
           align256(M * (K / kFitqNaxP6vA8Block + 1) * 4) + align256(M * 4) + (wdec ? align256(N * K) : 0) + 256;
}
P6vWs carve(const BufferView& ws, uint32_t rows, uint32_t k, uint32_t n, uint32_t split, bool wdec = true) {
    const uint64_t M = rows, K = k, N = n, S = std::max(split, 1u);
    P6vWs w;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const BufferView v = ws.slice(off, std::max<uint64_t>(bytes, 16));
        off += align256(std::max<uint64_t>(bytes, 16));
        return v;
    };
    w.base = take(fitq_linear_workspace_bytes(rows, k, n, uint32_t(S)));
    w.x_rot = take(M * K * 4);
    w.part = take(S * 8 * N * 4);
    w.x_bf16 = take(M * K * 2);
    w.row_sums = take(M * 4);
    w.q = take(M * K);
    w.s_x = take(M * (K / kFitqNaxP6vA8Block + 1) * 4);
    w.rsq = take(M * 4);
    if (wdec) w.wdec = take(N * K);  // int8 [n, k] decode-once scratch
    return w;
}

FitqNaxP6vTile tile_for(FitqNaxP6vRoute r, uint32_t rot_out) {
    const bool bm16 = r == FitqNaxP6vRoute::Stg16 || r == FitqNaxP6vRoute::Dev16;
    if (rot_out == 128u) return bm16 ? FitqNaxP6vTile::Bm16n128 : FitqNaxP6vTile::Bm64n128;
    return bm16 ? FitqNaxP6vTile::Bm16n64 : FitqNaxP6vTile::Bm64n64;
}

}  // namespace

// =====================================================================================================================
// Free helpers
// =====================================================================================================================
const char* fitq_nax_p6v_kernel_name(FitqNaxP6vKernel k) noexcept {
    const size_t i = static_cast<size_t>(k);
    return i < kFitqNaxP6vKernelCount ? kP6vNames[i] : "";
}

const char* fitq_nax_p6v_route_name(FitqNaxP6vRoute r) noexcept {
    const size_t i = static_cast<size_t>(r);
    return i < kRouteNames.size() ? kRouteNames[i] : "?";
}

FitqNaxP6vOpts fitq_nax_p6v_opts_from_env() noexcept {
    FitqNaxP6vOpts o;
    o.enable = !env_on("DYNAMO_NO_P6V_FITQ_NAX");
    o.a8 = !env_on("DYNAMO_NO_P6V_A8");
    o.hc_fuse = !env_on("DYNAMO_NO_P6V_HC_FUSE");
    o.lm_argmax = !env_on("DYNAMO_NO_P6V_LM_ARGMAX");
    return o;
}

uint32_t fitq_nax_p6v_auto_swz(uint32_t tiles_m, uint32_t tiles_n, uint32_t k) noexcept {
    if (tiles_m >= 16u && tiles_n >= 8u && k > 2048u) return 3u;
    if (tiles_m >= 8u && tiles_n >= 4u) return 2u;
    if (tiles_m >= 2u && tiles_n >= 4u) return 1u;
    return 0u;
}

uint64_t fitq_nax_p6v_workspace_bytes(uint32_t rows, uint32_t k, uint32_t n, uint32_t split_k,
                                  bool decode_scratch) noexcept {
    return p6v_ws_bytes(rows, k, n, split_k != 0 ? split_k : fitq_nax_p6v_gemv_split(n, k), decode_scratch);
}

uint64_t fitq_nax_p6v_argmax_workspace_bytes(uint32_t rows, uint32_t k, uint32_t n) noexcept {
    const uint64_t T = div_up(n, 64u);
    return p6v_ws_bytes(rows, k, n, fitq_nax_p6v_gemv_split(n, k), false) + align256(uint64_t(rows) * n * 4) +
           2 * align256(uint64_t(rows) * T * 4) + 256;
}

// =====================================================================================================================
// FitqNaxP6vKernels
// =====================================================================================================================
Status FitqNaxP6vKernels::init(MetalDevice& dev, FitqKernels* base) { return init(dev, base, fitq_nax_p6v_opts_from_env()); }

Status FitqNaxP6vKernels::init(MetalDevice& dev, FitqKernels* base, const FitqNaxP6vOpts& opts) {
    if (base == nullptr) return bad("init: base FitqKernels required");
    dev_ = &dev;
    base_ = base;
    opts_ = opts;
    pipes_ = {};
    state_.fill(0);
    return Status::Ok();
}

Status FitqNaxP6vKernels::pipeline(FitqNaxP6vKernel k, MetalPipeline* out) {
    const size_t i = static_cast<size_t>(k);
    if (dev_ == nullptr || i >= kFitqNaxP6vKernelCount) return bad("pipeline: not initialized / bad kernel");
    if (state_[i] == 0) {
        const Status st = dev_->get_pipeline(kP6vNames[i], &pipes_[i]);
        state_[i] = st.ok() ? 1 : 2;
        if (!st.ok()) {
            return Status::Err(ErrorCode::Unsupported,
                               std::string("fitq_p6v: kernel ") + kP6vNames[i] + " unavailable: " + st.message);
        }
    }
    if (state_[i] == 2) {
        return Status::Err(ErrorCode::Unsupported, std::string("fitq_p6v: kernel ") + kP6vNames[i] + " unavailable");
    }
    *out = pipes_[i];
    return Status::Ok();
}

Status FitqNaxP6vKernels::dispatch(MetalCommandStream& s, FitqNaxP6vKernel k, uint32_t gx, uint32_t gy, uint32_t threads,
                                const BufferView* bufs, uint32_t nbufs, const void* params, uint32_t param_bytes) {
    MetalPipeline p;
    const Status st = pipeline(k, &p);
    if (!st.ok()) return st;
    for (uint32_t i = 0; i < nbufs; ++i) {
        if (!bufs[i].valid()) {
            return bad(std::string(kP6vNames[size_t(k)]) + ": buffer " + std::to_string(i) + " invalid");
        }
    }
    if (gx == 0 || gy == 0) return Status::Ok();
    s.dispatch_threadgroups(p, gx, gy, 1, threads, 1, 1, bufs, nbufs, params, param_bytes, 0);
    return Status::Ok();
}

// ---------------------------------------------------------------- pieces
Status FitqNaxP6vKernels::decode_i8(MetalCommandStream& s, const FitqWeight& w, const BufferView& out) {
    const FitqCodeInfo* ci = fitq_code_info(w.code);
    if (ci == nullptr) return bad("decode_i8: code must be t2..t6 | plain8");
    if (w.n == 0 || w.k == 0 || w.n % 16 || w.k % 16) return bad("decode_i8: n, k multiples of 16");
    if (out.size < uint64_t(w.n) * w.k) return bad("decode_i8: out too small");
    FitqNaxP6vParams p;
    p.N = w.n;
    p.K = w.k;
    const BufferView b[2] = {w.streams, out};
    return dispatch(s, static_cast<FitqNaxP6vKernel>(uint32_t(FitqNaxP6vKernel::DecodeT2) + ci->ct), div_up(w.k, 64),
                    w.n / 16, 128, b, 2, &p, sizeof p);
}

Status FitqNaxP6vKernels::rot_in_a8(MetalCommandStream& s, const FitqRotInArgs& r, const FitqNaxP6vA8Act& act) {
    if ((r.rot_in != 128 && r.rot_in != 256 && r.rot_in != 2048) || r.cols == 0 || r.cols % r.rot_in || r.rows == 0) {
        return bad("rot_in_a8: rot_in must be 128 | 256 | 2048 dividing cols");
    }
    FitqRotParams p;
    p.rows = r.rows;
    p.cols = r.cols;
    p.x_stride = r.x_stride ? r.x_stride : r.cols;
    p.out_stride = act.x_stride ? act.x_stride : r.cols;
    p.flags = r.sign_bits.valid() ? kFitqRotSigns : 0;
    if (p.out_stride % 4) return bad("rot_in_a8: q row stride must be a multiple of 4");
    const BufferView b[5] = {r.x, pick(r.sign_bits, r.x), act.q, act.s_x, act.rsq};
    const FitqNaxP6vKernel k = r.rot_in == 128   ? FitqNaxP6vKernel::RotA8_128
                            : r.rot_in == 256 ? FitqNaxP6vKernel::RotA8_256
                                              : FitqNaxP6vKernel::RotA8_2048;
    return dispatch(s, k, div_up(r.rows, 8), 1, 256, b, 5, &p, sizeof p);
}

Status FitqNaxP6vKernels::gemm(MetalCommandStream& s, const FitqNaxP6vGemmArgs& g) {
    const FitqCodeInfo* ci = fitq_code_info(g.code);
    if (ci == nullptr) return bad("gemm: code must be t2..t6 | plain8");
    if (g.rows == 0 || g.n == 0 || g.k == 0 || g.n % 16 || g.k % 16) return bad("gemm: geometry");
    const uint32_t BM = fitq_nax_p6v_tile_bm(g.tile), BN = fitq_nax_p6v_tile_bn(g.tile);
    if (g.rot_out != 1 && g.rot_out != 128) return bad("gemm: rot_out must be 1 | 128");
    if (g.rot_out == 128 && (BN != 128 || g.n % 128 || !g.out_signs.valid())) {
        return bad("gemm: rot_out 128 needs a BN = 128 tile, n % 128 == 0 and out_signs");
    }
    const uint32_t xs = g.x_stride ? g.x_stride : g.k;
    const uint32_t ys = g.y_stride ? g.y_stride : g.n;
    if (g.rot_out == 128 && ys % 4) return bad("gemm: rot_out 128 needs y_stride % 4 == 0");
    if (g.hc.enabled()) {
        if (g.out_f32 || !g.hc.x.valid() || !g.hc.inj.valid()) return bad("gemm: HcWrite needs BF16 y + X + inj");
        if (g.hc.hc_row_stride < g.hc.hc_count * g.n || g.hc.hc_row_stride % 4) return bad("gemm: hc_row_stride");
    }
    FitqNaxP6vKernel k;
    float dc = 0.0f;
    switch (g.op) {
        case FitqNaxP6vOp::BfI8:
            if (g.k % 128) return bad("gemm: bf_i8 needs k % 128 == 0");
            k = static_cast<FitqNaxP6vKernel>(uint32_t(FitqNaxP6vKernel::BfI8Bm64n128) + uint32_t(g.tile));
            dc = float(ci->delta_c());
            break;
        case FitqNaxP6vOp::BfU8:
            if (!ci->plain || g.k % 128) return bad("gemm: bf_u8 needs plain8 and k % 128 == 0");
            k = static_cast<FitqNaxP6vKernel>(uint32_t(FitqNaxP6vKernel::BfU8Bm64n128) + uint32_t(g.tile));
            dc = 128.0f;
            break;
        case FitqNaxP6vOp::BfStg:
            if (g.k % 64) return bad("gemm: bf_stg needs k % 64 == 0");
            k = static_cast<FitqNaxP6vKernel>(uint32_t(FitqNaxP6vKernel::BfStgT2Bm64n128) + 4u * ci->ct + uint32_t(g.tile));
            dc = float(ci->delta_c());
            break;
        case FitqNaxP6vOp::A8:
            if (g.k % kFitqNaxP6vA8Block || g.k > kFitqNaxP6vA8MaxK) return bad("gemm: a8 needs k % 128 == 0, k <= 4096");
            if (g.tile == FitqNaxP6vTile::Bm16n64) return bad("gemm: a8 has no bm16n64 tile");
            if (!g.s_x.valid() || !g.rs.valid()) return bad("gemm: a8 needs s_x + rsq");
            k = static_cast<FitqNaxP6vKernel>(uint32_t(FitqNaxP6vKernel::A8Bm64n128) + uint32_t(g.tile));
            dc = float(ci->delta_c());
            break;
        default: return bad("gemm: op");
    }
    if (dc != 0.0f && !g.rs.valid()) return bad("gemm: row sums required (Δc != 0)");
    FitqNaxP6vParams p;
    p.M = g.rows;
    p.N = g.n;
    p.K = g.k;
    p.x_stride = xs;
    p.y_stride = ys;
    p.rot_out = g.rot_out;
    p.flags = (g.out_f32 ? kFitqNaxP6vOutF32 : 0u) | (g.hc.enabled() ? kFitqNaxP6vHc : 0u) | (dc != 0.0f ? kFitqNaxP6vRs : 0u);
    p.nb = g.k / kFitqNaxP6vA8Block;
    p.unit = ci->plain ? 1.0f : g.unit;
    p.dc = dc;
    const uint32_t tiles_m = div_up(g.rows, BM), tiles_n = div_up(g.n, BN);
    p.swz = g.swz != 0xFFFFFFFFu ? std::min(g.swz, 4u) : fitq_nax_p6v_auto_swz(tiles_m, tiles_n, g.k);
    p.hc_count = g.hc.hc_count;
    p.hc_row_stride = g.hc.hc_row_stride;
    p.inj_stride = g.hc.inj_stride;
    const BufferView b[9] = {g.w,
                             g.s_row,
                             pick(g.out_signs, g.s_row),
                             g.a,
                             pick(g.rs, g.s_row),
                             pick(g.s_x, g.s_row),
                             g.y,
                             pick(g.hc.x, g.y),
                             pick(g.hc.inj, g.y)};
    return dispatch(s, k, tiles_n, tiles_m, fitq_nax_p6v_tile_threads(g.tile), b, 9, &p, sizeof p);
}

Status FitqNaxP6vKernels::hc_write(MetalCommandStream& s, const FitqNaxP6vHc& hc, const BufferView& y, uint32_t rows,
                                uint32_t n, uint32_t y_stride) {
    if (!hc.enabled() || !hc.x.valid() || !hc.inj.valid() || rows == 0 || n == 0) return bad("hc_write: arguments");
    FitqNaxP6vParams p;
    p.M = rows;
    p.N = n;
    p.y_stride = y_stride ? y_stride : n;
    p.hc_count = hc.hc_count;
    p.hc_row_stride = hc.hc_row_stride ? hc.hc_row_stride : hc.hc_count * n;
    p.inj_stride = hc.inj_stride ? hc.inj_stride : hc.hc_count;
    const BufferView b[3] = {hc.x, y, hc.inj};
    return dispatch(s, FitqNaxP6vKernel::HcWrite, div_up(n, 256), rows, 256, b, 3, &p, sizeof p);
}

Status FitqNaxP6vKernels::argmax_blocks(MetalCommandStream& s, const BufferView& vals, const BufferView& ids,
                                     const BufferView& out_id, const BufferView& out_val, uint32_t rows,
                                     uint32_t blocks, uint32_t row_stride, bool implicit_ids) {
    if (rows == 0 || blocks == 0) return bad("argmax_blocks: geometry");
    FitqNaxP6vArgmaxParams p;
    p.rows = rows;
    p.blocks = blocks;
    p.row_stride = row_stride ? row_stride : blocks;
    p.flags = implicit_ids ? 1u : 0u;
    const BufferView b[4] = {vals, pick(ids, vals), out_id, out_val};
    return dispatch(s, FitqNaxP6vKernel::ArgmaxBlocks, rows, 1, 1024, b, 4, &p, sizeof p);
}

// ---------------------------------------------------------------- routing
FitqNaxP6vRoute FitqNaxP6vKernels::resolve_route(const FitqNaxP6vLinearArgs& a) const noexcept {
    const FitqCodeInfo* ci = fitq_code_info(a.w.code);
    if (ci == nullptr) return FitqNaxP6vRoute::Base;
    if (a.route != FitqNaxP6vRoute::Count) return a.route;
    if (!opts_.enable) return FitqNaxP6vRoute::Base;
    if (a.strict) return FitqNaxP6vRoute::Gemv;
    FitqNaxP6vRoute r = fitq_nax_p6v_plan_route(a.w.code, a.rows, a.w.n, a.w.k);
    const bool rot_ok = a.w.rot_out == 1 || (a.w.rot_out == 128 && a.w.n % 128 == 0);
    const bool nax_route = r == FitqNaxP6vRoute::Stg64 || r == FitqNaxP6vRoute::Stg16 || r == FitqNaxP6vRoute::Dev64 ||
                           r == FitqNaxP6vRoute::Dev16 || r == FitqNaxP6vRoute::A8;
    if (nax_route && (!rot_ok || a.w.k % 128 != 0 || !rot_block_ok(a.rot_in) || (a.hc.enabled() && a.out_f32))) {
        return a.rows <= kMaxTokensPerStep ? FitqNaxP6vRoute::Gemv : FitqNaxP6vRoute::Base;
    }
    if (r == FitqNaxP6vRoute::A8 &&
        (!opts_.a8 || a.w.k > kFitqNaxP6vA8MaxK || (a.rot_in != 128 && a.rot_in != 256 && a.rot_in != 2048))) {
        r = FitqNaxP6vRoute::Dev64;
    }
    return r;
}

// ---------------------------------------------------------------- full chains
Status FitqNaxP6vKernels::linear(MetalCommandStream& s, const FitqNaxP6vLinearArgs& a) {
    const FitqCodeInfo* ci = fitq_code_info(a.w.code);
    if (ci == nullptr || a.rows == 0) return bad("linear: code / rows");
    const uint32_t M = a.rows, K = a.w.k, N = a.w.n;
    const uint32_t S = gemv_split(a);
    if (a.workspace.size < p6v_ws_bytes(M, K, N, S, false)) return bad("linear: workspace too small");
    if (a.hc.enabled() && a.out_f32) return bad("linear: HcWrite needs a BF16 output");
    const bool have_wdec = a.workspace.size >= p6v_ws_bytes(M, K, N, S, true);
    FitqNaxP6vRoute route = resolve_route(a);
    if (!have_wdec) {  // no decode-once scratch: packed Dev* -> Stg* (same BM), A8 -> Dev64 (plain8) | Stg64
        if (!ci->plain && route == FitqNaxP6vRoute::Dev64) route = FitqNaxP6vRoute::Stg64;
        if (!ci->plain && route == FitqNaxP6vRoute::Dev16) route = FitqNaxP6vRoute::Stg16;
        if (route == FitqNaxP6vRoute::A8) route = ci->plain ? FitqNaxP6vRoute::Dev64 : FitqNaxP6vRoute::Stg64;
    }
    const P6vWs w = carve(a.workspace, M, K, N, S, have_wdec);
    const uint32_t xs = a.x_stride ? a.x_stride : K;
    const uint32_t ys = a.y_stride ? a.y_stride : N;
    const uint32_t esz = a.out_f32 ? 4u : 2u;
    FitqRotInArgs r;
    r.x = a.x;
    r.sign_bits = a.sign_in;
    r.rows = M;
    r.cols = K;
    r.rot_in = a.rot_in;
    r.x_stride = xs;
    r.out_stride = K;
    Status st = Status::Ok();
    bool hc_done = false;
    switch (route) {
        case FitqNaxP6vRoute::Base: {
            FitqLinearArgs la;
            la.w = a.w;
            la.x = a.x;
            la.sign_in = a.sign_in;
            la.y = a.y;
            la.workspace = w.base;
            la.rows = M;
            la.x_stride = xs;
            la.y_stride = ys;
            la.rot_in = a.rot_in;
            la.split_k = S;
            la.out_f32 = a.out_f32;
            st = base_->linear(s, la);
            break;
        }
        case FitqNaxP6vRoute::Gemv: {
            r.x_rot = w.x_rot;
            st = base_->rot_in(s, r);
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            for (uint32_t t0 = 0; t0 < M; t0 += kMaxTokensPerStep) {
                const uint32_t R = std::min(kMaxTokensPerStep, M - t0);
                if (t0 > 0 && S > 1) s.stage_barrier(StageBarrier::DispatchToDispatch);  // `part` reuse
                FitqGemvArgs g;
                g.code = a.w.code;
                g.streams = a.w.streams;
                g.s_row = a.w.s_row;
                g.out_signs = a.w.out_signs;
                g.x_rot = w.x_rot.slice(uint64_t(t0) * K * 4, uint64_t(R) * K * 4);
                g.y = a.y.slice(uint64_t(t0) * ys * esz, a.y.size - uint64_t(t0) * ys * esz);
                g.part = w.part;
                g.rows = R;
                g.n = N;
                g.k = K;
                g.rot_out = a.w.rot_out;
                g.split_k = S;
                g.x_stride = K;
                g.y_stride = ys;
                g.unit = a.w.unit;
                g.out_f32 = a.out_f32;
                st = base_->gemv(s, g);
                if (!st.ok()) return st;
            }
            break;
        }
        case FitqNaxP6vRoute::Stg64:
        case FitqNaxP6vRoute::Stg16:
        case FitqNaxP6vRoute::Dev64:
        case FitqNaxP6vRoute::Dev16: {
            r.x_bf16 = w.x_bf16;
            r.row_sums = w.row_sums;
            st = base_->rot_in_prefill(s, r);
            if (!st.ok()) return st;
            const bool dev = route == FitqNaxP6vRoute::Dev64 || route == FitqNaxP6vRoute::Dev16;
            FitqNaxP6vGemmArgs g;
            g.swz = a.swz;
            g.code = a.w.code;
            g.w = a.w.streams;
            if (dev && !ci->plain) {
                st = decode_i8(s, a.w, w.wdec);  // independent of the rotation: no barrier in between
                if (!st.ok()) return st;
                g.w = w.wdec;
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            g.op = !dev ? FitqNaxP6vOp::BfStg : (ci->plain ? FitqNaxP6vOp::BfU8 : FitqNaxP6vOp::BfI8);
            g.tile = tile_for(route, a.w.rot_out);
            g.s_row = a.w.s_row;
            g.out_signs = a.w.out_signs;
            g.a = w.x_bf16;
            g.rs = w.row_sums;
            g.y = a.y;
            if (a.hc.enabled() && opts_.hc_fuse) {
                g.hc = a.hc;
                hc_done = true;
            }
            g.rows = M;
            g.n = N;
            g.k = K;
            g.x_stride = K;
            g.y_stride = ys;
            g.rot_out = a.w.rot_out;
            g.unit = a.w.unit;
            g.out_f32 = a.out_f32;
            st = gemm(s, g);
            break;
        }
        case FitqNaxP6vRoute::A8: {
            const FitqNaxP6vA8Act act{w.q, w.s_x, w.rsq, K};
            st = rot_in_a8(s, r, act);
            if (!st.ok()) return st;
            st = decode_i8(s, a.w, w.wdec);
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            FitqNaxP6vGemmArgs g;
            g.swz = a.swz;
            g.op = FitqNaxP6vOp::A8;
            g.tile = a.w.rot_out == 128 ? FitqNaxP6vTile::Bm64n128 : FitqNaxP6vTile::Bm64n64;
            g.code = a.w.code;
            g.w = w.wdec;
            g.s_row = a.w.s_row;
            g.out_signs = a.w.out_signs;
            g.a = w.q;
            g.rs = w.rsq;
            g.s_x = w.s_x;
            g.y = a.y;
            if (a.hc.enabled() && opts_.hc_fuse) {
                g.hc = a.hc;
                hc_done = true;
            }
            g.rows = M;
            g.n = N;
            g.k = K;
            g.x_stride = K;
            g.y_stride = ys;
            g.rot_out = a.w.rot_out;
            g.unit = a.w.unit;
            g.out_f32 = a.out_f32;
            st = gemm(s, g);
            break;
        }
        default: return bad("linear: route");
    }
    if (!st.ok()) return st;
    if (a.hc.enabled() && !hc_done) {
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        st = hc_write(s, a.hc, a.y, M, N, ys);
    }
    return st;
}

Status FitqNaxP6vKernels::lm_head_argmax(MetalCommandStream& s, const FitqNaxP6vArgmaxArgs& a) {
    const FitqCodeInfo* ci = fitq_code_info(a.w.code);
    if (ci == nullptr || a.rows == 0) return bad("lm_head_argmax: code / rows");
    if (a.w.rot_out != 1) return bad("lm_head_argmax: rot_out must be 1");
    const uint32_t M = a.rows, K = a.w.k, N = a.w.n;
    if (a.workspace.size < fitq_nax_p6v_argmax_workspace_bytes(M, K, N)) return bad("lm_head_argmax: workspace too small");
    FitqNaxP6vRoute route = a.route;
    if (route == FitqNaxP6vRoute::Count) {
        route = (opts_.enable && opts_.lm_argmax && M >= 4u && M <= 16u)
                    ? static_cast<FitqNaxP6vRoute>(kFitqNaxP6vLmPlan[fitq_nax_p6v_row_class(M)])
                    : FitqNaxP6vRoute::Gemv;
    }
    if (route == FitqNaxP6vRoute::Dev16 && (!ci->plain || K % 128 != 0)) route = FitqNaxP6vRoute::Gemv;
    const uint32_t S = fitq_nax_p6v_gemv_split(N, K);
    const P6vWs w = carve(a.workspace, M, K, N, S, false);
    uint64_t off = p6v_ws_bytes(M, K, N, S, false);
    const BufferView logits = a.workspace.slice(off, uint64_t(M) * N * 4);
    off += align256(uint64_t(M) * N * 4);
    const uint32_t T = div_up(N, 64u);
    const BufferView pv = a.workspace.slice(off, 2 * align256(uint64_t(M) * T * 4));
    FitqRotInArgs r;
    r.x = a.x;
    r.sign_bits = a.sign_in;
    r.rows = M;
    r.cols = K;
    r.rot_in = a.rot_in;
    r.x_stride = a.x_stride ? a.x_stride : K;
    r.out_stride = K;
    Status st = Status::Ok();
    if (route == FitqNaxP6vRoute::Dev16) {
        r.x_bf16 = w.x_bf16;
        r.row_sums = w.row_sums;
        st = base_->rot_in_prefill(s, r);
        if (!st.ok()) return st;
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        FitqNaxP6vParams p;
        p.M = M;
        p.N = N;
        p.K = K;
        p.x_stride = K;
        p.y_stride = N;
        p.rot_out = 1;
        p.flags = kFitqNaxP6vRs;
        p.unit = 1.0f;
        p.dc = 128.0f;
        p.swz = 0;
        const BufferView b[9] = {a.w.streams, a.w.s_row, a.w.s_row, w.x_bf16, w.row_sums, a.w.s_row, pv, pv, pv};
        st = dispatch(s, FitqNaxP6vKernel::ArgmaxU8Bm16n64, T, div_up(M, 16u), 128, b, 9, &p, sizeof p);
        if (!st.ok()) return st;
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        const BufferView ids = pv.slice(uint64_t(M) * T * 4, uint64_t(M) * T * 4);
        return argmax_blocks(s, pv, ids, a.out_id, a.out_val, M, T, T, false);
    }
    r.x_rot = w.x_rot;
    st = base_->rot_in(s, r);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    for (uint32_t t0 = 0; t0 < M; t0 += kMaxTokensPerStep) {
        const uint32_t R = std::min(kMaxTokensPerStep, M - t0);
        if (t0 > 0 && S > 1) s.stage_barrier(StageBarrier::DispatchToDispatch);
        FitqGemvArgs g;
        g.code = a.w.code;
        g.streams = a.w.streams;
        g.s_row = a.w.s_row;
        g.out_signs = a.w.out_signs;
        g.x_rot = w.x_rot.slice(uint64_t(t0) * K * 4, uint64_t(R) * K * 4);
        g.y = logits.slice(uint64_t(t0) * N * 4, uint64_t(R) * N * 4);
        g.part = w.part;
        g.rows = R;
        g.n = N;
        g.k = K;
        g.rot_out = 1;
        g.split_k = S;
        g.x_stride = K;
        g.y_stride = N;
        g.unit = a.w.unit;
        g.out_f32 = true;
        st = base_->gemv(s, g);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    return argmax_blocks(s, logits, BufferView{}, a.out_id, a.out_val, M, N, N, true);
}

}  // namespace dynamo

// src/models/muse_glimmer/kernels/mg_kernels.mm — Muse-Glimmer-1.5 pipeline cache + monomorphic dispatchers.
//
// See mg_kernels.hpp for the encoding / hazard rules. Every dispatcher validates its arguments with cheap integer
// checks (no allocation on success) and encodes with stack-resident buffer arrays + inline params.

#include "mg_kernels.hpp"

#include "../mg_constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace dynamo::muse_glimmer {
namespace {

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.gpu_addr != 0 && v.size >= bytes;
}

inline bool aligned16(const BufferView& v) noexcept {
    return (v.gpu_addr & 15u) == 0;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0 ? 0 : (uint64_t(rows - 1u) * stride + width) * elem;
}

template <size_t N, typename P>
inline void encode(MetalCommandStream& s, const MetalPipeline& pso, uint32_t gx, uint32_t gy, uint32_t gz,
                   uint32_t tx, const std::array<BufferView, N>& bufs, const P& params) {
    s.dispatch_threadgroups(pso, gx, gy, gz, tx, 1, 1, bufs.data(), static_cast<uint32_t>(N), &params,
                            static_cast<uint32_t>(sizeof(P)), 0);
}

#define MG_REQUIRE(cond, msg) \
    do {                      \
        if (!(cond)) {        \
            return bad(msg);  \
        }                     \
    } while (0)

#define MG_TRY(expr)               \
    do {                           \
        const Status _st = (expr); \
        if (!_st.ok()) {           \
            return _st;            \
        }                          \
    } while (0)

bool valid_nvfp4(const NvFp4Weight& w) noexcept {
    return w.n > 0 && w.k > 0 && (w.k % 16u) == 0 && has(w.w, uint64_t(w.n) * (w.k / 2u)) &&
           has(w.s, uint64_t(w.n) * (w.k / 16u)) && (w.w.gpu_addr & 7u) == 0;
}

MgKernel nax_kernel(NaxPath path, bool bm16) noexcept {
    switch (path) {
        case NaxPath::F4G16: return bm16 ? MgKernel::NaxF4G16Bm16 : MgKernel::NaxF4G16Bm64;
        case NaxPath::F4M32: return bm16 ? MgKernel::NaxF4M32Bm16 : MgKernel::NaxF4M32Bm64;
        case NaxPath::H16:   return bm16 ? MgKernel::NaxH16Bm16 : MgKernel::NaxH16Bm64;
        case NaxPath::Bf16:  break;
    }
    return bm16 ? MgKernel::NaxBf16Bm16 : MgKernel::NaxBf16Bm64;
}

} // namespace

void mg_rope_inv_freq_fp32(float theta, float* out64) {
    for (int i = 0; i < 64; ++i) {
        out64[i] = 1.0f / std::pow(theta, float(2 * i) / 128.0f);
    }
}

Status load_muse_glimmer_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path) {
    std::string path;
    MG_TRY(resolve_metallib_path(cfg, kMgMetallibName, &path));
    MG_TRY(dev.load_metallib(path));
    if (out_path != nullptr) {
        *out_path = path;
    }
    return Status::Ok();
}

Status MgKernels::init(MetalDevice& dev) {
    ready_ = false;
    for (size_t i = 0; i < kMgKernelNames.size(); ++i) {
        Status st = dev.get_pipeline(kMgKernelNames[i], &pipes_[i]);
        if (!st.ok()) {
            return Status::Err(st.code, std::string("MgKernels::init: ") + st.message);
        }
        if (!pipes_[i].valid()) {
            return Status::Err(ErrorCode::BackendError, std::string("MgKernels::init: invalid pipeline ") +
                                                          kMgKernelNames[i]);
        }
    }
    const auto need = [&](MgKernel k, uint32_t threads) -> Status {
        const MetalPipeline& p = pipes_[static_cast<size_t>(k)];
        if (p.max_threads_per_threadgroup != 0 && p.max_threads_per_threadgroup < threads) {
            return Status::Err(ErrorCode::BackendError, std::string("MgKernels::init: ") +
                                                          kMgKernelNames[static_cast<size_t>(k)] +
                                                          " cannot run " + std::to_string(threads) + " threads");
        }
        return Status::Ok();
    };
    MG_TRY(need(MgKernel::Argmax, 1024));
    MG_TRY(need(MgKernel::DfTop16, 1024));
    MG_TRY(need(MgKernel::DfCandidateSelector, 512));
    MG_TRY(need(MgKernel::AttnDecode, 256));
    MG_TRY(need(MgKernel::DfAttnBlock, 256));
    for (MgKernel k : {MgKernel::AttnDecodeGqa2, MgKernel::AttnDecodeGqa4, MgKernel::AttnDecodeGqa8,
                       MgKernel::AttnDecodeGqa16, MgKernel::AttnDecodeTr2}) {
        MG_TRY(need(k, 256));
    }
    MG_TRY(need(MgKernel::NaxBf16LutReuseBm256, 256));
    MG_TRY(need(MgKernel::NaxSwigluReuseBm128, 256));
    MG_TRY(need(MgKernel::NaxQkvgBm128, 256));
    MG_TRY(dev.alloc_shared(4096, 256, &dummy_));
    std::memset(dummy_.host_ptr, 0, 4096);
    const char* slow = std::getenv("DYNAMO_NO_MG_FAST_GEMV");
    fast_gemv_ = slow == nullptr || slow[0] == '\0' || std::string_view(slow) == "0";
    const char* no_reuse = std::getenv("DYNAMO_NO_MG_W7_TILE_REUSE");
    tile_reuse_ = no_reuse == nullptr || no_reuse[0] == '\0' || std::string_view(no_reuse) == "0";
    const auto env_opt_in = [](const char* on_name, const char* off_name) noexcept {
        const char* on     = std::getenv(on_name);
        const char* off    = std::getenv(off_name);
        const bool  is_on  = on != nullptr && on[0] != '\0' && std::string_view(on) != "0";
        const bool  is_off = off != nullptr && off[0] != '\0' && std::string_view(off) != "0";
        return is_on && !is_off;
    };
    bm256_      = env_opt_in("DYNAMO_MG_W9_BM256", "DYNAMO_NO_MG_W9_BM256");
    swiglu_nax_ = env_opt_in("DYNAMO_MG_W9_SWIGLU_NAX", "DYNAMO_NO_MG_W9_SWIGLU_NAX");
    const auto env_set = [](const char* name) noexcept {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0' && std::string_view(v) != "0";
    };
    alu_db_  = env_opt_in("DYNAMO_MG_W10_NAX_ALU_DB", "DYNAMO_NO_MG_W10_NAX_ALU_DB");
    attn_pf_ = !env_set("DYNAMO_NO_MG_W10_ATTN_PF");
    gqa_attn_ = !env_set("DYNAMO_NO_MG_C2R1_GQA_ATTN");
    gqa_tr2_  = mg_rollback_set(kEnvGqaTr2) && !mg_rollback_set(kEnvNoGqaTr2);
    alu_gemv_ = !env_set("DYNAMO_NO_MG_C2R1_ALU_GEMV");
    gqa_ht_cap_ = 0;
    if (const char* v = std::getenv("DYNAMO_MG_C2R1_GQA_HT"); v != nullptr && v[0] != '\0') {
        gqa_ht_cap_ = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    }
    ready_ = true;
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// NVFP4
// ---------------------------------------------------------------------------------------------------------
Status MgKernels::embed_nvfp4(MetalCommandStream& s, const BufferView& ids, const NvFp4Weight& table,
                              uint32_t vocab, const BufferView& out, uint32_t rows, bool normed, float eps,
                              uint32_t out_stride) {
    MG_REQUIRE(ready_, "MgKernels::embed_nvfp4: not initialised");
    MG_REQUIRE(rows > 0 && valid_nvfp4(table) && vocab > 0 && vocab <= table.n, "embed_nvfp4: bad table");
    const uint32_t os = or_default(out_stride, table.k);
    MG_REQUIRE(has(ids, uint64_t(rows) * 4u) && has(out, span(rows, os, table.k, 2)), "embed_nvfp4: buffers");
    MgEmbedParams p{};
    p.rows = rows;
    p.dim = table.k;
    p.normed = normed ? 1u : 0u;
    p.out_stride = os;
    p.vocab = vocab;
    p.eps = eps;
    p.gscale = table.gscale;
    encode(s, pipeline(MgKernel::EmbedNvfp4), rows, 1, 1, 256, std::array<BufferView, 4>{ids, table.w, table.s, out},
           p);
    return Status::Ok();
}

Status MgKernels::nvfp4_gemv(MetalCommandStream& s, const BufferView& x, uint32_t rows, uint32_t x_stride,
                             const NvFp4Weight* mats, const BufferView* ys, uint32_t n_mats, bool out_f32,
                             const uint32_t* y_strides) {
    MG_REQUIRE(ready_, "MgKernels::nvfp4_gemv: not initialised");
    MG_REQUIRE(rows >= 1 && rows <= MG_MAX_ROWS, "nvfp4_gemv: rows must be 1..32");
    MG_REQUIRE(n_mats >= 1 && n_mats <= MG_GEMV_MAX_MATS && mats != nullptr && ys != nullptr,
               "nvfp4_gemv: n_mats must be 1..4");
    const uint32_t k = mats[0].k;
    const uint32_t xs = or_default(x_stride, k);
    MG_REQUIRE((xs % 8u) == 0 && aligned16(x) && has(x, span(rows, xs, k, 2)), "nvfp4_gemv: x");
    MgGemvParams p{};
    p.rows = rows;
    p.k = k;
    p.x_stride = xs;
    p.n_mats = n_mats;
    p.out_f32 = out_f32 ? 1u : 0u;
    std::array<BufferView, 13> b{};
    b[0] = x;
    for (uint32_t i = 0; i < MG_GEMV_MAX_MATS; ++i) {
        if (i < n_mats) {
            const NvFp4Weight& w = mats[i];
            MG_REQUIRE(valid_nvfp4(w) && w.k == k, "nvfp4_gemv: weight shape");
            const uint32_t ysd = or_default(y_strides != nullptr ? y_strides[i] : 0u, w.n);
            MG_REQUIRE(has(ys[i], span(rows, ysd, w.n, out_f32 ? 4u : 2u)), "nvfp4_gemv: y");
            p.n[i] = w.n;
            p.y_stride[i] = ysd;
            p.gscale[i] = w.gscale;
            p.n_max = std::max(p.n_max, w.n);
            b[1 + i] = w.w;
            b[5 + i] = w.s;
            b[9 + i] = ys[i];
        } else {
            b[1 + i] = dummy_.view();
            b[5 + i] = dummy_.view();
            b[9 + i] = dummy_.view();
        }
    }
    MgKernel kernel = fast_gemv_ ? MgKernel::Nvfp4GemvLut : MgKernel::Nvfp4Gemv;
    if (fast_gemv_ && alu_gemv_) {
        kernel = rows == 1u ? MgKernel::Nvfp4GemvAluRb1
                            : (rows <= 4u ? MgKernel::Nvfp4GemvAluRb4 : MgKernel::Nvfp4GemvAluRb8);
    }
    encode(s, pipeline(kernel), ceil_div(p.n_max, 8u), n_mats, 1, 128, b, p);
    return Status::Ok();
}

Status MgKernels::nax_act_half(MetalCommandStream& s, const BufferView& x, uint32_t m, uint32_t k,
                               uint32_t x_stride, const BufferView& xh, uint32_t h_stride, const BufferView& rscale,
                               int32_t force_exp) {
    MG_REQUIRE(ready_, "MgKernels::nax_act_half: not initialised");
    const uint32_t xs = or_default(x_stride, k);
    const uint32_t hs = or_default(h_stride, k);
    MG_REQUIRE(m > 0 && k > 0 && has(x, span(m, xs, k, 2)) && has(xh, span(m, hs, k, 2)) &&
                   has(rscale, uint64_t(m) * 4u),
               "nax_act_half: buffers");
    MgNaxActParams p{};
    p.m = m;
    p.k = k;
    p.x_stride = xs;
    p.h_stride = hs;
    p.force_exp = force_exp;
    encode(s, pipeline(MgKernel::NaxActHalf), m, 1, 1, 256, std::array<BufferView, 3>{x, xh, rscale}, p);
    return Status::Ok();
}

Status MgKernels::nax_gemm(MetalCommandStream& s, NaxPath path, const BufferView& x, uint32_t x_stride,
                           const BufferView& rscale, const NvFp4Weight& w, const BufferView& y, uint32_t m,
                           uint32_t y_stride, bool out_f32) {
    MG_REQUIRE(ready_, "MgKernels::nax_gemm: not initialised");
    MG_REQUIRE(m > 0 && valid_nvfp4(w) && (w.k % MG_NAX_BK) == 0, "nax_gemm: weight (K % 64 == 0)");
    const uint32_t xs = or_default(x_stride, w.k);
    const uint32_t ysd = or_default(y_stride, w.n);
    MG_REQUIRE((xs % 8u) == 0 && aligned16(x) && has(x, span(m, xs, w.k, 2)), "nax_gemm: x");
    MG_REQUIRE(has(y, span(m, ysd, w.n, out_f32 ? 4u : 2u)), "nax_gemm: y");
    const bool half_path = nax_path_uses_half(path);
    MG_REQUIRE(!half_path || has(rscale, uint64_t(m) * 4u), "nax_gemm: rscale");
    MgNaxGemmParams p{};
    p.m = m;
    p.n = w.n;
    p.k = w.k;
    p.x_stride = xs;
    p.y_stride = ysd;
    p.out_f32 = out_f32 ? 1u : 0u;
    p.use_rscale = half_path ? 1u : 0u;
    p.gscale = w.gscale;
    const bool bm16 = m <= 32u;
    const uint32_t bm = bm16 ? 16u : 64u;
    MgKernel kern = nax_kernel(path, bm16);
    if (fast_gemv_ && path == NaxPath::Bf16) {
        kern = bm16 ? MgKernel::NaxBf16LutBm16 : MgKernel::NaxBf16LutBm64;
    }
    uint32_t rows_per_group = bm;
    uint32_t tx = 128u;
    if (fast_gemv_ && tile_reuse_ && path == NaxPath::Bf16 && m >= 128u) {
        if (bm256_ && m >= 256u) {
            kern = MgKernel::NaxBf16LutReuseBm256;
            rows_per_group = 256u;
            tx = 256u;
        } else {
            kern = alu_db_ ? MgKernel::NaxBf16AluDbBm128 : MgKernel::NaxBf16LutReuseBm128;
            rows_per_group = 128u;
            tx = 128u;
        }
    }
    encode(s, pipeline(kern), ceil_div(w.n, MG_NAX_BN), ceil_div(m, rows_per_group), 1, tx,
           std::array<BufferView, 5>{x, w.w, w.s, y, opt(rscale)}, p);
    return Status::Ok();
}

bool MgKernels::can_nax_qkvg(uint32_t m, const NvFp4Weight (&mats)[4]) const noexcept {
    if (!ready_ || !fast_gemv_ || !tile_reuse_ || bm256_ || alu_db_ || m < 128u) return false;
    for (const NvFp4Weight& w : mats) {
        if (!valid_nvfp4(w) || w.k != mats[0].k || (w.k % MG_NAX_BK) != 0) return false;
    }
    return true;
}

Status MgKernels::nax_qkvg(MetalCommandStream& s, const BufferView& x, uint32_t m, uint32_t x_stride,
                           const NvFp4Weight (&mats)[4], const BufferView (&ys)[4]) {
    MG_REQUIRE(can_nax_qkvg(m, mats), "nax_qkvg: not eligible");
    const uint32_t K = mats[0].k;
    const uint32_t xs = or_default(x_stride, K);
    MG_REQUIRE((xs % 8u) == 0 && aligned16(x) && has(x, span(m, xs, K, 2)), "nax_qkvg: x");
    std::array<MgNaxGemmParams, 4> p{};
    uint32_t n_max = 0;
    for (uint32_t i = 0; i < 4u; ++i) {
        MG_REQUIRE(has(ys[i], span(m, mats[i].n, mats[i].n, 2)), "nax_qkvg: y");
        p[i].m = m;
        p[i].n = mats[i].n;
        p[i].k = K;
        p[i].x_stride = xs;
        p[i].y_stride = mats[i].n;
        p[i].gscale = mats[i].gscale;
        n_max = std::max(n_max, mats[i].n);
    }
    encode(s, pipeline(MgKernel::NaxQkvgBm128), ceil_div(n_max, MG_NAX_BN), ceil_div(m, 128u), 1, 256,
           std::array<BufferView, 13>{x, mats[0].w, mats[0].s, mats[1].w, mats[1].s, mats[2].w, mats[2].s, mats[3].w,
                                      mats[3].s, ys[0], ys[1], ys[2], ys[3]},
           p);
    return Status::Ok();
}

Status MgKernels::nax_swiglu(MetalCommandStream& s, const BufferView& x, uint32_t m, uint32_t x_stride,
                             const NvFp4Weight& gate, const NvFp4Weight& up, const BufferView& y, uint32_t y_stride) {
    MG_REQUIRE(ready_, "MgKernels::nax_swiglu: not initialised");
    MG_REQUIRE(m > 0 && valid_nvfp4(gate) && valid_nvfp4(up) && gate.n == up.n && gate.k == up.k &&
                   (gate.k % 32u) == 0,
               "nax_swiglu: weight shape (K % 32 == 0)");
    const uint32_t xs  = or_default(x_stride, gate.k);
    const uint32_t ysd = or_default(y_stride, gate.n);
    MG_REQUIRE((xs % 8u) == 0 && aligned16(x) && has(x, span(m, xs, gate.k, 2)), "nax_swiglu: x");
    MG_REQUIRE(has(y, span(m, ysd, gate.n, 2)), "nax_swiglu: y");
    MgNaxSwigluParams p{};
    p.m           = m;
    p.n           = gate.n;
    p.k           = gate.k;
    p.x_stride    = xs;
    p.y_stride    = ysd;
    p.gscale_gate = gate.gscale;
    p.gscale_up   = up.gscale;
    encode(s, pipeline(MgKernel::NaxSwigluReuseBm128), ceil_div(gate.n, MG_NAX_BN), ceil_div(m, 128u), 1, 256,
           std::array<BufferView, 6>{x, gate.w, gate.s, up.w, up.s, y}, p);
    return Status::Ok();
}

Status MgKernels::nvfp4_prefill(MetalCommandStream& s, NaxPath path, const BufferView& x, uint32_t m,
                                uint32_t x_stride, const NvFp4Weight& w, const BufferView& y, const BufferView& xh,
                                const BufferView& rscale, uint32_t y_stride, bool out_f32) {
    if (!nax_path_uses_half(path)) {
        return nax_gemm(s, path, x, x_stride, BufferView{}, w, y, m, y_stride, out_f32);
    }
    MG_TRY(nax_act_half(s, x, m, w.k, x_stride, xh, w.k, rscale));
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    return nax_gemm(s, path, xh, w.k, rscale, w, y, m, y_stride, out_f32);
}

// ---------------------------------------------------------------------------------------------------------
// Norms / activations
// ---------------------------------------------------------------------------------------------------------
Status MgKernels::rmsnorm(MetalCommandStream& s, NormMode mode, const BufferView& x, const BufferView& w,
                          const BufferView& y, uint32_t rows, uint32_t dim, float eps, uint32_t x_stride,
                          uint32_t y_stride) {
    MG_REQUIRE(ready_, "MgKernels::rmsnorm: not initialised");
    const uint32_t xs = or_default(x_stride, dim);
    const uint32_t ysd = or_default(y_stride, dim);
    MG_REQUIRE(rows > 0 && dim > 0 && has(x, span(rows, xs, dim, 2)) && has(y, span(rows, ysd, dim, 2)),
               "rmsnorm: buffers");
    MG_REQUIRE(mode == NormMode::NoScale || has(w, uint64_t(dim) * 2u), "rmsnorm: weight");
    MgNormParams p{};
    p.rows = rows;
    p.dim = dim;
    p.mode = static_cast<uint32_t>(mode);
    p.x_stride = xs;
    p.y_stride = ysd;
    p.eps = eps;
    encode(s, pipeline(MgKernel::RmsNorm), rows, 1, 1, 256, std::array<BufferView, 3>{x, opt(w), y}, p);
    return Status::Ok();
}

Status MgKernels::add_rmsnorm(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& h,
                              uint32_t rows, uint32_t dim, float eps, const BufferView& w_next, const BufferView& xn,
                              float eps_next, uint32_t x_stride, uint32_t h_stride, uint32_t xn_stride) {
    MG_REQUIRE(ready_, "MgKernels::add_rmsnorm: not initialised");
    const uint32_t xs = or_default(x_stride, dim);
    const uint32_t hs = or_default(h_stride, dim);
    const uint32_t ns = or_default(xn_stride, dim);
    const bool next = w_next.valid();
    MG_REQUIRE(rows > 0 && dim > 0 && has(x, span(rows, xs, dim, 2)) && has(h, span(rows, hs, dim, 2)) &&
                   has(w, uint64_t(dim) * 2u),
               "add_rmsnorm: buffers");
    MG_REQUIRE(!next || (has(w_next, uint64_t(dim) * 2u) && has(xn, span(rows, ns, dim, 2))), "add_rmsnorm: next");
    MgAddNormParams p{};
    p.rows = rows;
    p.dim = dim;
    p.x_stride = xs;
    p.h_stride = hs;
    p.xn_stride = ns;
    p.has_next = next ? 1u : 0u;
    p.eps = eps;
    p.eps_next = eps_next;
    encode(s, pipeline(MgKernel::AddRmsNorm), rows, 1, 1, 256,
           std::array<BufferView, 5>{x, w, h, opt(w_next), next ? xn : dummy_.view()}, p);
    return Status::Ok();
}

Status MgKernels::act(MetalCommandStream& s, ActOp op, const BufferView& a, const BufferView& b, const BufferView& y,
                      uint32_t rows, uint32_t n, uint32_t a_stride, uint32_t b_stride, uint32_t y_stride) {
    MG_REQUIRE(ready_, "MgKernels::act: not initialised");
    MgActParams p{};
    p.rows = rows;
    p.n = n;
    p.a_stride = or_default(a_stride, n);
    p.b_stride = or_default(b_stride, n);
    p.y_stride = or_default(y_stride, n);
    p.op = static_cast<uint32_t>(op);
    MG_REQUIRE(rows > 0 && n > 0 && has(a, span(rows, p.a_stride, n, 2)) && has(b, span(rows, p.b_stride, n, 2)) &&
                   has(y, span(rows, p.y_stride, n, 2)),
               "act: buffers");
    encode(s, pipeline(MgKernel::Act), ceil_div(n, 256u), rows, 1, 256, std::array<BufferView, 3>{a, b, y}, p);
    return Status::Ok();
}

Status MgKernels::qk_norm_rope(MetalCommandStream& s, const BufferView& x, const BufferView& y,
                               const BufferView& positions, uint32_t rows, uint32_t heads, QkNorm norm, float scale,
                               bool rope, const BufferView& inv_freq, const BufferView& w, float eps,
                               uint32_t x_stride, uint32_t y_stride) {
    MG_REQUIRE(ready_, "MgKernels::qk_norm_rope: not initialised");
    const uint32_t width = heads * MG_HEAD_DIM;
    MgQkNormRopeParams p{};
    p.rows = rows;
    p.heads = heads;
    p.x_stride = or_default(x_stride, width);
    p.y_stride = or_default(y_stride, width);
    p.norm_mode = static_cast<uint32_t>(norm);
    p.rope = rope ? 1u : 0u;
    p.eps = eps;
    p.scale = scale;
    MG_REQUIRE(rows > 0 && heads > 0 && has(x, span(rows, p.x_stride, width, 2)) &&
                   has(y, span(rows, p.y_stride, width, 2)),
               "qk_norm_rope: buffers");
    MG_REQUIRE(!rope || (has(positions, uint64_t(rows) * 4u) && has(inv_freq, 64u * 4u)),
               "qk_norm_rope: positions / inv_freq");
    MG_REQUIRE(norm != QkNorm::Weighted || has(w, MG_HEAD_DIM * 2u), "qk_norm_rope: weight");
    encode(s, pipeline(MgKernel::QkNormRope), rows, heads, 1, 32,
           std::array<BufferView, 5>{x, y, opt(positions), opt(w), opt(inv_freq)}, p);
    return Status::Ok();
}

Status MgKernels::softcap(MetalCommandStream& s, const BufferView& x, const BufferView& y, uint32_t rows, uint32_t n,
                          float mult, float cap, uint32_t x_stride, uint32_t y_stride) {
    MG_REQUIRE(ready_, "MgKernels::softcap: not initialised");
    MgSoftcapParams p{};
    p.rows = rows;
    p.n = n;
    p.x_stride = or_default(x_stride, n);
    p.y_stride = or_default(y_stride, n);
    p.mult = mult;
    p.cap = cap;
    MG_REQUIRE(rows > 0 && n > 0 && has(x, span(rows, p.x_stride, n, 4)) && has(y, span(rows, p.y_stride, n, 4)),
               "softcap: buffers");
    encode(s, pipeline(MgKernel::Softcap), ceil_div(n, 256u), rows, 1, 256, std::array<BufferView, 2>{x, y}, p);
    return Status::Ok();
}

Status MgKernels::argmax(MetalCommandStream& s, const BufferView& logits, uint32_t rows, uint32_t n,
                         const BufferView& out_ids, const BufferView& out_vals, uint32_t x_stride) {
    MG_REQUIRE(ready_, "MgKernels::argmax: not initialised");
    MgArgmaxParams p{};
    p.rows = rows;
    p.n = n;
    p.x_stride = or_default(x_stride, n);
    MG_REQUIRE(rows > 0 && n > 0 && has(logits, span(rows, p.x_stride, n, 4)) && has(out_ids, uint64_t(rows) * 4u) &&
                   has(out_vals, uint64_t(rows) * 4u),
               "argmax: buffers");
    encode(s, pipeline(MgKernel::Argmax), rows, 1, 1, 1024, std::array<BufferView, 3>{logits, out_ids, out_vals}, p);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------------------------------------
Status MgKernels::kv_append(MetalCommandStream& s, const BufferView& k_src, const BufferView& v_src,
                            const BufferView& k_pool, const BufferView& v_pool, const BufferView& page_table,
                            const BufferView& positions, uint32_t rows, uint32_t hkv, uint32_t page_tokens,
                            uint32_t src_stride) {
    MG_REQUIRE(ready_, "MgKernels::kv_append: not initialised");
    MgKvAppendParams p{};
    p.rows = rows;
    p.hkv = hkv;
    p.page_tokens = page_tokens;
    p.src_stride = or_default(src_stride, hkv * MG_HEAD_DIM);
    MG_REQUIRE(rows > 0 && hkv > 0 && page_tokens > 0 && (p.src_stride % 2u) == 0, "kv_append: geometry");
    MG_REQUIRE(has(k_src, span(rows, p.src_stride, hkv * MG_HEAD_DIM, 2)) &&
                   has(v_src, span(rows, p.src_stride, hkv * MG_HEAD_DIM, 2)) && k_pool.valid() && v_pool.valid() &&
                   page_table.valid() && has(positions, uint64_t(rows) * 4u),
               "kv_append: buffers");
    encode(s, pipeline(MgKernel::KvAppend), rows, hkv, 1, 64,
           std::array<BufferView, 6>{k_src, v_src, k_pool, v_pool, page_table, positions}, p);
    return Status::Ok();
}

namespace {
Status attn_params(const AttnArgs& a, MgAttnParams* p) {
    MG_REQUIRE(a.rows >= 1 && a.rows <= MG_MAX_ROWS, "attn: rows must be 1..32");
    MG_REQUIRE(a.hq > 0 && a.hkv > 0 && (a.hq % a.hkv) == 0 && a.page_tokens > 0, "attn: geometry");
    const uint32_t qs = or_default(a.q_stride, a.hq * MG_HEAD_DIM);
    const uint32_t os = or_default(a.o_stride, a.hq * MG_HEAD_DIM);
    MG_REQUIRE((qs % 4u) == 0 && aligned16(a.q) && has(a.q, span(a.rows, qs, a.hq * MG_HEAD_DIM, 2)), "attn: q");
    MG_REQUIRE(has(a.out, span(a.rows, os, a.hq * MG_HEAD_DIM, 2)), "attn: out");
    MG_REQUIRE(a.k_pool.valid() && a.v_pool.valid() && a.page_table.valid() &&
                   has(a.positions, uint64_t(a.rows) * 4u),
               "attn: kv / positions");
    MG_REQUIRE(!a.use_mask || has(a.masks, uint64_t(a.rows) * 4u), "attn: masks");
    *p = MgAttnParams{};
    p->rows = a.rows;
    p->hq = a.hq;
    p->hkv = a.hkv;
    p->pos0 = a.pos0;
    p->window = a.window;
    p->page_tokens = a.page_tokens;
    p->q_stride = qs;
    p->o_stride = os;
    p->use_mask = a.use_mask ? 1u : 0u;
    p->lo_mode = a.window_from_pos0 ? 1u : 0u;
    p->lo_min = a.lo_min;
    p->scale = a.scale;
    return Status::Ok();
}
} // namespace

Status MgKernels::attn_decode(MetalCommandStream& s, const AttnArgs& a) {
    MG_REQUIRE(ready_, "MgKernels::attn_decode: not initialised");
    MgAttnParams p{};
    MG_TRY(attn_params(a, &p));
    const std::array<BufferView, 7> bufs{a.q, a.k_pool, a.v_pool, a.page_table, a.positions, opt(a.masks), a.out};
    if (attn_uses_tr2(a.rows, a.hq, a.hkv)) {
        encode(s, pipeline(MgKernel::AttnDecodeTr2), ceil_div(a.rows, 2u), a.hq / 4u, 1, 32u * MG_ATTN_SPLITS, bufs, p);
        return Status::Ok();
    }
    const uint32_t ht = attn_heads_per_tg(a.rows, a.hq, a.hkv);
    MgKernel kernel = MgKernel::AttnDecode;
    switch (ht) {
        case 2u:  kernel = MgKernel::AttnDecodeGqa2; break;
        case 4u:  kernel = MgKernel::AttnDecodeGqa4; break;
        case 8u:  kernel = MgKernel::AttnDecodeGqa8; break;
        case 16u: kernel = MgKernel::AttnDecodeGqa16; break;
        default:  break;
    }
    encode(s, pipeline(kernel), a.rows, a.hq / ht, 1, 32u * MG_ATTN_SPLITS, bufs, p);
    return Status::Ok();
}

bool MgKernels::attn_uses_tr2(uint32_t rows, uint32_t hq, uint32_t hkv) const noexcept {
    return gqa_tr2_ && gqa_attn_ && gqa_ht_cap_ == 0u && rows >= 2u && hkv != 0u && (hq % hkv) == 0u &&
           ((hq / hkv) % 4u) == 0u;
}

// A threadgroup holds 8 simdgroups whatever HT is, so a larger HT reads less KV but runs fewer threadgroups per row
// and holds more partials in registers. Few rows therefore take a smaller HT to keep enough threadgroups in flight.
uint32_t MgKernels::attn_heads_per_tg(uint32_t rows, uint32_t hq, uint32_t hkv) const noexcept {
    if (!gqa_attn_ || hkv == 0u || (hq % hkv) != 0u) {
        return 1u;
    }
    const uint32_t group = hq / hkv;
    // Silicon-tuned on M5 Max (#21622): HT=8 beats HT=16 on 4K verify (55.1 vs 50.0-53.5 tok/s, +11.8% vs R0)
    // by avoiding 128-reg/thread pressure while still cutting KV reads 8x; DYNAMO_MG_C2R1_GQA_HT=16 overrides.
    const uint32_t cap = gqa_ht_cap_ != 0u ? gqa_ht_cap_ : (rows <= 1u ? 4u : 8u);
    for (uint32_t ht : {16u, 8u, 4u, 2u}) {
        if (ht <= cap && group != 0u && (group % ht) == 0u) {
            return ht;
        }
    }
    return 1u;
}

Status MgKernels::df_attn_block(MetalCommandStream& s, const AttnArgs& a) {
    MG_REQUIRE(ready_, "MgKernels::df_attn_block: not initialised");
    MG_REQUIRE(a.use_mask && a.window_from_pos0, "df_attn_block: needs use_mask + window_from_pos0");
    MgAttnParams p{};
    MG_TRY(attn_params(a, &p));
    encode(s, pipeline(MgKernel::DfAttnBlock), a.rows, a.hq, 1, 32u * MG_ATTN_SPLITS,
           std::array<BufferView, 7>{a.q, a.k_pool, a.v_pool, a.page_table, a.positions, a.masks, a.out}, p);
    return Status::Ok();
}

Status MgKernels::attn_prefill_nax(MetalCommandStream& s, const AttnPrefillArgs& a) {
    MG_REQUIRE(ready_, "MgKernels::attn_prefill_nax: not initialised");
    MG_REQUIRE(a.rows > 0 && a.hq > 0 && a.hkv > 0 && (a.hq % a.hkv) == 0, "attn_prefill_nax: geometry");
    MG_REQUIRE(a.page_tokens > 0 && (a.page_tokens % MG_NAX_ATTN_BK) == 0, "attn_prefill_nax: page_tokens % 32");
    MG_REQUIRE(a.causal || a.kv_end > 0, "attn_prefill_nax: non-causal needs kv_end");
    const uint32_t qs = or_default(a.q_stride, a.hq * MG_HEAD_DIM);
    const uint32_t os = or_default(a.o_stride, a.hq * MG_HEAD_DIM);
    MG_REQUIRE((qs % 8u) == 0 && aligned16(a.q) && has(a.q, span(a.rows, qs, a.hq * MG_HEAD_DIM, 2)),
               "attn_prefill_nax: q");
    MG_REQUIRE(has(a.out, span(a.rows, os, a.hq * MG_HEAD_DIM, 2)) && a.k_pool.valid() && a.v_pool.valid() &&
                   a.page_table.valid(),
               "attn_prefill_nax: buffers");
    MgAttnPrefillParams p{};
    p.rows = a.rows;
    p.pos0 = a.pos0;
    p.hq = a.hq;
    p.hkv = a.hkv;
    p.page_tokens = a.page_tokens;
    p.window = a.window;
    p.causal = a.causal ? 1u : 0u;
    p.kv_end = a.kv_end;
    p.lo_min = a.lo_min;
    p.anchor = a.anchor;
    p.q_stride = qs;
    p.o_stride = os;
    p.scale = a.scale;
    p.elide_pv_barrier = attn_pf_ ? 1u : 0u;
    encode(s, pipeline(MgKernel::AttnPrefillNax), ceil_div(a.rows, MG_NAX_ATTN_BQ), a.hq, 1, 128,
           std::array<BufferView, 5>{a.q, a.k_pool, a.v_pool, a.page_table, a.out}, p);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// DFlash-2
// ---------------------------------------------------------------------------------------------------------
Status MgKernels::df_dyn_conv(MetalCommandStream& s, const DynConvArgs& a) {
    MG_REQUIRE(ready_, "MgKernels::df_dyn_conv: not initialised");
    MG_REQUIRE(a.rows > 0 && a.dim > 0 && (a.dim % 16u) == 0 && (a.ktaps == 1u || a.ktaps == 2u) && a.branch < 2u,
               "df_dyn_conv: geometry");
    MgDynConvParams p{};
    p.rows = a.rows;
    p.dim = a.dim;
    p.ktaps = a.ktaps;
    p.branch = a.branch;
    p.x_stride = or_default(a.x_stride, a.dim);
    p.dk_stride = or_default(a.dk_stride, 2u * a.ktaps * (a.dim / 16u));
    p.y_stride = or_default(a.y_stride, a.dim);
    p.r_stride = or_default(a.r_stride, a.dim);
    p.n_stride = or_default(a.n_stride, a.dim);
    p.mode = a.res_norm ? 1u : 0u;
    p.eps = a.eps;
    MG_REQUIRE(has(a.x, span(a.rows, p.x_stride, a.dim, 2)) &&
                   has(a.dkp, span(a.rows, p.dk_stride, 2u * a.ktaps * (a.dim / 16u), 2)) &&
                   has(a.base, uint64_t(2u) * a.ktaps * a.dim * 2u) && has(a.y, span(a.rows, p.y_stride, a.dim, 2)),
               "df_dyn_conv: buffers");
    MG_REQUIRE(!a.res_norm || (has(a.resid, span(a.rows, p.r_stride, a.dim, 2)) &&
                               has(a.norm_w, uint64_t(a.dim) * 2u) && has(a.n_out, span(a.rows, p.n_stride, a.dim, 2))),
               "df_dyn_conv: residual / norm buffers");
    encode(s, pipeline(MgKernel::DfDynConv), a.rows, 1, 1, 256,
           std::array<BufferView, 7>{a.x, a.dkp, a.base, opt(a.resid), opt(a.norm_w), a.y,
                                     a.res_norm ? a.n_out : dummy_.view()},
           p);
    return Status::Ok();
}

Status MgKernels::bf16_gemv(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& y,
                            uint32_t rows, uint32_t n, uint32_t k, bool out_f32, uint32_t x_stride,
                            uint32_t y_stride) {
    MG_REQUIRE(ready_, "MgKernels::bf16_gemv: not initialised");
    MG_REQUIRE(rows >= 1 && rows <= MG_MAX_ROWS && n > 0 && k > 0 && (k % 8u) == 0, "bf16_gemv: geometry");
    MgBf16GemvParams p{};
    p.rows = rows;
    p.n = n;
    p.k = k;
    p.x_stride = or_default(x_stride, k);
    p.y_stride = or_default(y_stride, n);
    p.out_f32 = out_f32 ? 1u : 0u;
    MG_REQUIRE((p.x_stride % 8u) == 0 && aligned16(x) && aligned16(w) && has(x, span(rows, p.x_stride, k, 2)) &&
                   has(w, uint64_t(n) * k * 2u) && has(y, span(rows, p.y_stride, n, out_f32 ? 4u : 2u)),
               "bf16_gemv: buffers");
    encode(s, pipeline(MgKernel::Bf16Gemv), ceil_div(n, 8u), 1, 1, 128, std::array<BufferView, 3>{x, w, y}, p);
    return Status::Ok();
}

Status MgKernels::df_tap_concat(MetalCommandStream& s, const BufferView& taps, const BufferView& dst, uint32_t rows,
                                uint32_t dim, uint32_t n_taps, uint32_t src_stride, uint32_t tap_stride,
                                uint32_t dst_stride) {
    MG_REQUIRE(ready_, "MgKernels::df_tap_concat: not initialised");
    MgTapConcatParams p{};
    p.rows = rows;
    p.dim = dim;
    p.n_taps = n_taps;
    p.src_stride = or_default(src_stride, dim);
    p.tap_stride = or_default(tap_stride, rows * p.src_stride);
    p.dst_stride = or_default(dst_stride, n_taps * dim);
    MG_REQUIRE(rows > 0 && dim > 0 && n_taps > 0 && has(dst, span(rows, p.dst_stride, n_taps * dim, 2)) &&
                   has(taps, (uint64_t(n_taps - 1u) * p.tap_stride + span(rows, p.src_stride, dim, 1)) * 2u),
               "df_tap_concat: buffers");
    encode(s, pipeline(MgKernel::DfTapConcat), ceil_div(n_taps * dim, 256u), rows, 1, 256,
           std::array<BufferView, 2>{taps, dst}, p);
    return Status::Ok();
}

Status MgKernels::df_top16(MetalCommandStream& s, const BufferView& logits, uint32_t rows, uint32_t n,
                           const BufferView& out_ids, const BufferView& out_vals, float mult, uint32_t x_stride) {
    MG_REQUIRE(ready_, "MgKernels::df_top16: not initialised");
    MgTop16Params p{};
    p.rows = rows;
    p.n = n;
    p.x_stride = or_default(x_stride, n);
    p.mult = mult;
    MG_REQUIRE(rows > 0 && n > 0 && has(logits, span(rows, p.x_stride, n, 4)) &&
                   has(out_ids, uint64_t(rows) * MG_TOPK * 4u) && has(out_vals, uint64_t(rows) * MG_TOPK * 4u),
               "df_top16: buffers");
    encode(s, pipeline(MgKernel::DfTop16), rows, 1, 1, 1024, std::array<BufferView, 3>{logits, out_ids, out_vals}, p);
    return Status::Ok();
}

Status MgKernels::df_candidate_selector(MetalCommandStream& s, const SelectorArgs& a) {
    MG_REQUIRE(ready_, "MgKernels::df_candidate_selector: not initialised");
    MG_REQUIRE(a.k_rows > 0 && a.rank > 0 && a.rank <= MG_SEL_MAX_RANK && a.vocab > 0, "selector: geometry");
    MgSelectorParams p{};
    p.k_rows = a.k_rows;
    p.rank = a.rank;
    p.vocab = a.vocab;
    p.anchor = a.anchor;
    p.hproj_stride = or_default(a.hproj_stride, a.rank);
    p.softcap = a.softcap;
    MG_REQUIRE(has(a.cand_ids, uint64_t(a.k_rows) * MG_TOPK * 4u) && has(a.cand_vals, uint64_t(a.k_rows) * MG_TOPK * 4u) &&
                   has(a.hproj, span(a.k_rows, p.hproj_stride, a.rank, 4)) &&
                   has(a.pred, uint64_t(a.vocab) * a.rank * 2u) && has(a.succ, uint64_t(a.vocab) * a.rank * 2u) &&
                   has(a.picks, uint64_t(a.k_rows) * 4u) && has(a.sel, uint64_t(a.k_rows) * MG_TOPK * 4u),
               "selector: buffers");
    encode(s, pipeline(MgKernel::DfCandidateSelector), 1, 1, 1, 512,
           std::array<BufferView, 7>{a.cand_ids, a.cand_vals, a.hproj, a.pred, a.succ, a.picks, a.sel}, p);
    return Status::Ok();
}

} // namespace dynamo::muse_glimmer

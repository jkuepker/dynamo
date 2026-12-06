// src/models/qwen4/kernels/qwen4_kernels.mm — Qwen4 Metal 4 pipeline cache + monomorphic dispatchers.
//
// See qwen4_kernels.hpp for the encoding / hazard rules. Every dispatcher validates its arguments (cheap
// integer checks, no allocation on success) and encodes with stack-resident buffer arrays + inline params.

#include "qwen4_kernels.hpp"

#include <algorithm>
#include <cstring>

namespace dynamo::qwen4 {

namespace {

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.gpu_addr != 0 && v.size >= bytes;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

template <size_t N, typename P>
inline void encode(MetalCommandStream& s, const MetalPipeline& pso,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx,
                   const std::array<BufferView, N>& bufs, const P& params,
                   uint32_t tg_mem = 0) {
    s.dispatch_threadgroups(pso, gx, gy, gz, tx, 1, 1, bufs.data(), static_cast<uint32_t>(N),
                            &params, static_cast<uint32_t>(sizeof(P)), tg_mem);
}

} // namespace

Status load_qwen4_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path) {
    std::string path;
    Status st = resolve_metallib_path(cfg, kQwen4MetallibName, &path);
    if (!st.ok()) return st;
    st = dev.load_metallib(path);
    if (!st.ok()) return st;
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
// Dense BF16 GEMV
// =========================================================================================================
Status Qwen4Kernels::bf16_gemv(MetalCommandStream& s, const Bf16GemvArgs& a) const {
    if (!ready_) return bad("bf16_gemv: kernels not initialised");
    const uint32_t xs = a.x_stride ? a.x_stride : a.k;
    const uint32_t ys = a.y_stride ? a.y_stride : a.n;
    const uint32_t hs = a.hc_row_stride ? a.hc_row_stride : a.hc_count * a.n;
    const uint32_t is = a.inj_stride ? a.inj_stride : a.hc_count;
    if (a.rows == 0 || a.n == 0 || a.k == 0) return bad("bf16_gemv: empty shape");
    if ((a.k % 8u) != 0 || (xs % 8u) != 0) return bad("bf16_gemv: k and x_stride must be multiples of 8");
    if (xs < a.k || ys < a.n) return bad("bf16_gemv: stride smaller than row");
    if (a.hc_fuse && a.out_f32) return bad("bf16_gemv: hc_fuse requires BF16 output");
    const uint64_t ybytes = a.out_f32 ? 4u : 2u;
    if (!has(a.w, uint64_t(a.n) * a.k * 2u)) return bad("bf16_gemv: weight view too small");
    if (!has(a.x, (uint64_t(a.rows - 1) * xs + a.k) * 2u)) return bad("bf16_gemv: x view too small");
    if (!has(a.y, (uint64_t(a.rows - 1) * ys + a.n) * ybytes)) return bad("bf16_gemv: y view too small");
    if (a.hc_fuse) {
        if (a.hc_count == 0 || a.hc_count > 8) return bad("bf16_gemv: hc_count out of range");
        if (!has(a.hc_x, (uint64_t(a.rows - 1) * hs + uint64_t(a.hc_count) * a.n) * 2u))
            return bad("bf16_gemv: hc_x view too small");
        if (!has(a.hc_inj, (uint64_t(a.rows - 1) * is + a.hc_count) * 2u))
            return bad("bf16_gemv: hc_inj view too small");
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
            a.x.slice(uint64_t(r0) * xs * 2u, uint64_t(rr - 1) * xs * 2u + uint64_t(a.k) * 2u),
            a.w,
            a.y.slice(uint64_t(r0) * ys * ybytes, uint64_t(rr - 1) * ys * ybytes + uint64_t(a.n) * ybytes),
            a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, uint64_t(rr) * hs * 2u) : BufferView{},
            a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, uint64_t(rr) * is * 2u) : BufferView{},
        };
        encode(s, pso, ceil_div(a.n, 8u), 1, 1, 256, bufs, p);
    }
    return Status::Ok();
}

} // namespace dynamo::qwen4

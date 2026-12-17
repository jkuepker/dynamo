// src/kernels/dq_kernels.mm — DynamoQ (Phase C) dispatch wrapper (see dq_kernels.hpp).

#include "kernels/dq_kernels.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

namespace dynamo {

namespace {

constexpr std::array<const char*, kDqKernelCount> kNames = {{
    "dyn_dq_wht128_rows", "dyn_dq_wht256_rows",
    "dyn_dq_gemv_i8", "dyn_dq_gemv_i4", "dyn_dq_gemv_i2", "dyn_dq_gemv_reduce",
    "dyn_dq_gemm_nax_i8", "dyn_dq_gemm_nax_i4",
    "dyn_dq_gemm_nax_i2", "dyn_dq_gemm_nax_a8_i2",
    "dyn_dq_wht128_i8s_prefill", "dyn_dq_gemm_nax_a8_i8", "dyn_dq_gemm_nax_a8_i4",
    "dyn_dq_row_i4_gather",
    "dyn_dq_gemm_nax_bm16_i8", "dyn_dq_gemm_nax_bm16_i4",
    "dyn_dq_gemv_r6_i8", "dyn_dq_gemv_r6_i4", "dyn_dq_gemv_r6_i2",
    "dyn_dq_gemv_r8_i8", "dyn_dq_gemv_r8_i4", "dyn_dq_gemv_r8_i2",
    "dyn_dq_gemv_r10_i8", "dyn_dq_gemv_r10_i4", "dyn_dq_gemv_r10_i2",
    "dyn_dq_gemv_r12_i8", "dyn_dq_gemv_r12_i4", "dyn_dq_gemv_r12_i2",
    "dyn_dq_gemv_r16_i8", "dyn_dq_gemv_r16_i4", "dyn_dq_gemv_r16_i2",
    "dyn_dq_gemm_nax_bm16_argmax_i8", "dyn_dq_argmax_blocks",
    "dyn_dq_gemv_tgx_r3_i8", "dyn_dq_gemv_tgx_r4_i8", "dyn_dq_gemv_tgx_r5_i8",
    "dyn_dq_gemv_tgx_r6_i8", "dyn_dq_gemv_tgx_r7_i8", "dyn_dq_gemv_tgx_r8_i8",
    "dyn_dq_gemv_tgx_r3_i4", "dyn_dq_gemv_tgx_r4_i4", "dyn_dq_gemv_tgx_r5_i4",
    "dyn_dq_gemv_tgx_r6_i4", "dyn_dq_gemv_tgx_r7_i4", "dyn_dq_gemv_tgx_r8_i4",
    "dyn_dq_gemv_xr_r3_i8", "dyn_dq_gemv_xr_r4_i8", "dyn_dq_gemv_xr_r5_i8",
    "dyn_dq_gemv_xr_r6_i8", "dyn_dq_gemv_xr_r7_i8", "dyn_dq_gemv_xr_r8_i8",
    "dyn_dq_gemv_xr_r3_i4", "dyn_dq_gemv_xr_r4_i4", "dyn_dq_gemv_xr_r5_i4",
    "dyn_dq_gemv_xr_r6_i4", "dyn_dq_gemv_xr_r7_i4", "dyn_dq_gemv_xr_r8_i4",
    "dyn_dq_gemv_xrn_r3_i8", "dyn_dq_gemv_xrn_r4_i8", "dyn_dq_gemv_xrn_r5_i8",
    "dyn_dq_gemv_xrn_r6_i8", "dyn_dq_gemv_xrn_r7_i8", "dyn_dq_gemv_xrn_r8_i8",
    "dyn_dq_gemv_xrn_r3_i4", "dyn_dq_gemv_xrn_r4_i4", "dyn_dq_gemv_xrn_r5_i4",
    "dyn_dq_gemv_xrn_r6_i4", "dyn_dq_gemv_xrn_r7_i4", "dyn_dq_gemv_xrn_r8_i4",
    "dyn_dq_gemm_nax_bm128_i8", "dyn_dq_gemm_nax_bm128_i4",
    "dyn_dq_gemv_xr_r1_i8", "dyn_dq_gemv_xr_r2_i8",
    "dyn_dq_gemv_xrn_r1_i4", "dyn_dq_gemv_xrn_r2_i4",
    "dyn_dq_gemv_xru2_r1_i8", "dyn_dq_gemv_xru2_r2_i8", "dyn_dq_gemv_xru2_r3_i8",
    "dyn_dq_gemv_xrnu2_r2_i8",
    "dyn_dq_gemm_nax_a8_bm16_i8", "dyn_dq_gemm_nax_a8_bm16_i4",
    "dyn_dq_wht128_q8_rows",
    "dyn_dq_gemm_nax_bm16_sk_i8", "dyn_dq_gemm_nax_bm16_sk_i4",
    "dyn_dq_gemm_nax_a8_bm16_sk_i8", "dyn_dq_gemm_nax_a8_bm16_sk_i4",
    "dyn_dq_gemm_nax_a8_bm16_i2", "dyn_dq_gemm_nax_a8_bm16_sk_i2",
}};
static_assert(kNames[kDqKernelCount - 1] != nullptr, "kernel name table must cover every DqKernel");
static_assert(static_cast<size_t>(DqKernel::GemvTgxR3I8) == 33 && static_cast<size_t>(DqKernel::GemvXrR3I8) == 45 &&
                  static_cast<size_t>(DqKernel::GemvXrnR3I8) == 57 && static_cast<size_t>(DqKernel::NaxBm128I8) == 69 &&
                  static_cast<size_t>(DqKernel::GemvXrR1I8) == 71 && static_cast<size_t>(DqKernel::NaxA8Bm16I8) == 79 &&
                  static_cast<size_t>(DqKernel::NaxBm16SkI8) == 82 && static_cast<size_t>(DqKernel::NaxA8Bm16I2) == 86 &&
                  kDqKernelCount == 88,
              "P6O TGX / XR / XRN kernels follow ArgmaxBlocks, then the P6P bm128 pair and P6P GEMV winners, then the P6Q "
              "A8 bm16 pair and q8 quantizer, then the P6R split-K / int2 BM16 kernels, in kNames order");
static_assert(dq_p6r_shape_class(2048, 2048) == 0 && dq_p6r_shape_class(2048, 4096) == 1 &&
                  dq_p6r_shape_class(4096, 2048) == 2 && dq_p6r_shape_class(6144, 2048) == 3 &&
                  dq_p6r_shape_class(8192, 2048) == 4 && dq_p6r_shape_class(12288, 2048) == 5 &&
                  dq_p6r_shape_class(248320, 2048) == 6 && dq_p6r_row_class(4) == 0 && dq_p6r_row_class(7) == 2 &&
                  dq_p6r_row_class(8) == 3 && dq_p6r_row_class(12) == 4 && dq_p6r_row_class(16) == 5,
              "P6R plan cells: the measured Qwen4 dense shapes x R = 4, 5, 6, 8, 12, 16");
static_assert(dq_p6r_split_ok(2, 2048) == 2 && dq_p6r_split_ok(4, 2048) == 4 && dq_p6r_split_ok(4, 384) == 1 &&
                  dq_p6r_split_ok(2, 200) == 1 && dq_p6r_bm16_plan(8, 3, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6r_bm16_plan(2, 16, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6r_max_split(8, 2048, 2048) <= kDqNaxBm16MaxSplit && dq_p6r_max_split(2, 248320, 2048) == 1 &&
                  dq_p6r_bm16_plan(8, 8, 2048, 2048).kind == DqBm16Kind::A8 &&
                  dq_p6r_bm16_plan(8, 8, 2048, 2048).split_k == 4 &&
                  dq_p6r_bm16_plan(8, 5, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6r_bm16_plan(8, 16, 4096, 2048).kind == DqBm16Kind::Bf16 &&
                  dq_p6r_bm16_split(true, 2, 16, 2048, 2048) == 2 && dq_p6r_bm16_split(true, 2, 16, 8192, 2048) == 1,
              "P6R splits divide the 128-column blocks; rows < 4 / int2 never leave the plan's GEMV");
static_assert(dq_p6u_row_class(1) == 0 && dq_p6u_row_class(4) == 0 && dq_p6u_row_class(5) == 1 &&
                  dq_p6u_row_class(6) == 2 && dq_p6u_row_class(7) == 3 && dq_p6u_row_class(8) == 4 &&
                  dq_p6u_row_class(11) == 4 && dq_p6u_row_class(12) == 5 && dq_p6u_row_class(15) == 5 &&
                  dq_p6u_row_class(16) == kDqP6uRowClasses - 1,
              "P6U row classes: the measured R = 4, 5, 6, 7, 8, 12, 16 (rows in between take the next lower R)");
static_assert(dq_p6u_shape_class(512, 2048) == 7 && dq_p6u_shape_class(2048, 512) == 8 &&
                  dq_p6u_shape_class(2048, 2048) == 0 && dq_p6u_shape_class(2048, 4096) == 1 &&
                  dq_p6u_shape_class(8192, 2048) == 4 && dq_p6u_shape_class(248320, 2048) == 6 &&
                  dq_p6r_shape_class(512, 2048) == 0 && dq_p6r_shape_class(2048, 512) == 0,
              "P6U shape classes: P6R's 7 + narrow-N / short-K (both folded into P6R class 0)");
static_assert(dq_p6u_splits_fit(), "P6U splits must fit the part scratch sized by dq_p6r_max_split (graph / linear())");
static_assert(dq_p6u_bm16_plan(8, 3, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_bm16_plan(4, 3, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_bm16_plan(2, 16, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_bm16_plan(8, 17, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_bm16_split(true, 2, 16, 2048, 2048) == dq_p6r_bm16_split(true, 2, 16, 2048, 2048),
              "P6U: rows < 4 / rows > 16 / int2 never leave the GEMV; int2 splits unchanged");
constexpr bool dq_p6u_is(DqBm16Plan p, DqBm16Kind kind, uint32_t split_k) noexcept {
    return p.kind == kind && p.split_k == split_k;
}
static_assert(dq_p6u_is(dq_p6u_bm16_plan(8, 7, 2048, 2048), DqBm16Kind::A8, 4) &&
                  dq_p6u_is(dq_p6u_bm16_plan(8, 7, 2048, 4096), DqBm16Kind::A8, 4) &&
                  dq_p6u_is(dq_p6u_bm16_plan(4, 4, 2048, 4096), DqBm16Kind::A8, 4) &&
                  dq_p6r_bm16_plan(8, 7, 2048, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6r_bm16_plan(8, 7, 2048, 4096).kind == DqBm16Kind::Gemv &&
                  dq_p6r_bm16_plan(4, 4, 2048, 4096).kind == DqBm16Kind::Gemv,
              "P6U #19616 promotions (>= 3% over the fused-GEMV chain in both runs): i8 [2048 <- 2048] / [2048 <- 4096] R7, "
              "i4 [2048 <- 4096] R4 -> A8 S4; kDqP6rPlan untouched there (GEMV)");
static_assert(dq_p6u_bm16_plan(8, 6, 248320, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6r_bm16_plan(8, 6, 248320, 2048).kind == DqBm16Kind::A8 &&
                  dq_p6u_bm16_plan(8, 8, 512, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_bm16_plan(8, 12, 512, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_is(dq_p6u_bm16_plan(8, 16, 512, 2048), DqBm16Kind::A8, 4) &&
                  dq_p6u_bm16_plan(8, 11, 2048, 512).kind == DqBm16Kind::Gemv &&
                  dq_p6u_is(dq_p6u_bm16_plan(8, 12, 2048, 512), DqBm16Kind::A8, 4) &&
                  dq_p6u_bm16_plan(4, 4, 512, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_bm16_plan(4, 11, 512, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_is(dq_p6u_bm16_plan(4, 12, 512, 2048), DqBm16Kind::A8, 4) &&
                  dq_p6u_bm16_plan(4, 7, 2048, 512).kind == DqBm16Kind::Gemv &&
                  dq_p6u_is(dq_p6u_bm16_plan(4, 8, 2048, 512), DqBm16Kind::A8, 4) &&
                  dq_p6u_is(dq_p6r_bm16_plan(8, 8, 512, 2048), DqBm16Kind::A8, 4) &&
                  dq_p6u_is(dq_p6r_bm16_plan(4, 4, 2048, 512), DqBm16Kind::A8, 4),
              "P6U #19616 demotions to the exact GEMV: i8 vocab R6, i8 [512 <- 2048] R8..15, i8 [2048 <- 512] R8..11, "
              "i4 [512 <- 2048] R4..11, i4 [2048 <- 512] R4..7 (P6R: A8 S4 / A8 S1 there)");
static_assert(dq_p6u_is(dq_p6u_bm16_plan(4, 5, 8192, 2048), DqBm16Kind::A8, 4) &&
                  dq_p6u_is(dq_p6u_bm16_plan(4, 6, 8192, 2048), DqBm16Kind::A8, 2) &&
                  dq_p6u_is(dq_p6u_bm16_plan(4, 5, 12288, 2048), DqBm16Kind::Bf16, 1) &&
                  dq_p6u_is(dq_p6u_bm16_plan(4, 6, 12288, 2048), DqBm16Kind::Bf16, 1) &&
                  dq_p6u_is(dq_p6u_bm16_plan(4, 7, 12288, 2048), DqBm16Kind::A8, 1) &&
                  dq_p6u_bm16_plan(8, 7, 4096, 2048).kind == DqBm16Kind::Gemv &&
                  dq_p6u_bm16_plan(8, 7, 6144, 2048).kind == DqBm16Kind::Gemv,
              "P6U #19616 NAX -> NAX (i4 [8192] R5 A2 -> A4, i4 [12288] R5 / R6 A1 -> B1) and the run-disagreement cells "
              "that keep the P6R cell (i8 [4096] / [6144] R7 GEMV, i4 [8192] R6 A2)");
static_assert(dq_p6u_diff_count().total == 31 && dq_p6u_diff_count().demoted == 25 && dq_p6u_diff_count().promoted == 3,
              "kDqP6uPlan differs from kDqP6rPlan in exactly the 31 documented #19616 cells (25 demoted, 3 promoted, 3 NAX)");
static_assert(dq_nax_a8_tg_bytes(64, 16, 128) == 2048 && dq_nax_a8_tg_bytes(64, 32, 128) == 2048 &&
                  dq_nax_a8_tg_bytes(16, 16, 128) == 3072 && dq_nax_a8_tg_bytes(16, 32, 128) == 6144 &&
                  dq_nax_a8_tg_bytes(64, 64, 64) == 2048,
              "P6Q A8 threadgroup(0): 64x64 = the 16-group s window (2 KiB); BM16 = s + s_x tables (<= 6 KiB)");
static_assert(dq_nax_bm128_tg_bytes(16) == 2048 && dq_nax_bm128_tg_bytes(32) == 4096 && dq_nax_bm128_tg_bytes(33) == 16,
              "P6P bm128 threadgroup(0) = the 16-bit KG x 64 scale table (<= 4 KiB)");
static_assert(dq_gemv_p6o_rows_per_tg(kDqGemvP6oXrn, 2048, 4, 1, 1) == 16 &&
                  dq_gemv_p6o_rows_per_tg(kDqGemvP6oXrn, 2048, 8, 1, 2) == 16 &&
                  dq_gemv_p6o_rows_per_tg(kDqGemvP6oXr, 2048, 4, 1, 4) == 8,
              "P6O variant rows per threadgroup = (4 / Q) x (32 / LG) x variant NR");
static_assert(dq_gemv_tgx_tg_bytes(2048, 8, 1, 1, 8) == 4096 && dq_gemv_tgx_tg_bytes(2048, 8, 1, 1, 3) == 1536 &&
                  dq_gemv_tgx_tg_bytes(2048, 4, 1, 1, 8) == 4096 && dq_gemv_tgx_tg_bytes(2048, 4, 1, 4, 8) == 4096 &&
                  dq_gemv_tgx_tg_bytes(2048, 8, 1, 2, 8) == 4096,
              "TGX staging <= 4 KiB on the Qwen4 shapes");

static_assert(sizeof(DqRotParams) == 32 && sizeof(DqGemvParams) == 48 && sizeof(DqNaxParams) == 64 &&
                  sizeof(DqGatherParams) == 32 && sizeof(DqArgmaxParams) == 16,
              "shader parameter PODs must match the Metal structs in shaders/common/dyn_dq.h");
static_assert(dq_gemv_lanes_per_row(64) == 8 && dq_gemv_lanes_per_row(8) == 8 && dq_gemv_lanes_per_row(7) == 4 &&
                  dq_gemv_lanes_per_row(2) == 2 && dq_gemv_lanes_per_row(1) == 1,
              "LG = min(8, pow2floor(chunks per simdgroup slice))");
static_assert(dq_gemv_rows_per_tg(2048, 4, 1, 1) == 32 && dq_gemv_rows_per_tg(2048, 8, 1, 2) == 8 &&
                  dq_gemv_rows_per_tg(2048, 2, 1, 4) == 8 && dq_gemv_rows_per_tg(128, 2, 1, 1) == 128,
              "rows per threadgroup = (4 / Q) row-groups x (32 / LG) slots x NR rows");

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "dq: " + m); }

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

uint64_t align256(uint64_t v) { return (v + 255) & ~uint64_t(255); }

// A valid placeholder view for optional buffers (keeps the [[buffer(n)]] -> params slot fixed).
const BufferView& pick(const BufferView& v, const BufferView& fallback) { return v.valid() ? v : fallback; }

bool bits_ok(uint32_t b) { return b == 8 || b == 4 || b == 2; }

Status check_weight(const DqWeight& w, const char* who) {
    if (!bits_ok(w.bits)) return bad(std::string(who) + ": bits must be 8 | 4 | 2");
    if (w.group_size != 64 && w.group_size != 128) return bad(std::string(who) + ": group_size must be 64 | 128");
    if (w.n == 0 || w.k == 0 || w.k % w.group_size != 0) return bad(std::string(who) + ": k % group_size == 0 required");
    if (!w.q.valid() || w.q.size < dq_weight_bytes(w.n, w.k, w.bits)) return bad(std::string(who) + ": weight buffer too small");
    if (!w.scales.valid() || w.scales.size < dq_scale_bytes(w.n, w.k, w.group_size)) {
        return bad(std::string(who) + ": scale buffer too small");
    }
    return Status::Ok();
}

Status check_signs(const DqSigns& sg, uint32_t cols, const char* who) {
    if (sg.mode > 2) return bad(std::string(who) + ": sign_mode must be 0 | 1 | 2");
    if (sg.mode == 1 && (!sg.bits.valid() || sg.bits.size < uint64_t(div_up(cols, 32)) * 4)) {
        return bad(std::string(who) + ": sign_mode 1 needs SIGN_BITS [ceil(K/32)] u32");
    }
    return Status::Ok();
}

uint32_t out_mode(bool out_f32, bool residual, bool scale_bf16, bool hc_fuse = false) {
    return (out_f32 ? kDqModeOutF32 : 0u) | (residual && !out_f32 ? kDqModeResidual : 0u) |
           (scale_bf16 ? kDqScaleBf16 : 0u) | (hc_fuse && !out_f32 && !residual ? kDqModeHcFuse : 0u);
}

template <typename Args, typename Params>
Status fill_hc(const Args& a, Params* p, const char* who) {
    if (!a.hc_fuse) return Status::Ok();
    if (a.out_f32 || a.residual) return bad(std::string(who) + ": hc_fuse incompatible with out_f32 / residual");
    if (a.hc_count == 0 || !a.hc_x.valid() || !a.hc_inj.valid()) {
        return bad(std::string(who) + ": hc_fuse requires hc_count > 0, hc_x and hc_inj");
    }
    p->hc_count = a.hc_count;
    p->hc_row_stride = a.hc_row_stride ? a.hc_row_stride : a.hc_count * a.w.n;
    p->inj_stride = a.inj_stride ? a.inj_stride : a.hc_count;
    return Status::Ok();
}

struct LinearWs {
    BufferView xt, xb, part, q, s_x;
};

LinearWs carve_linear(const BufferView& ws, uint32_t rows, uint32_t k, uint32_t n, uint32_t split_k) {
    const uint64_t M = rows, K = k;
    LinearWs w;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const BufferView v = ws.slice(off, std::max<uint64_t>(bytes, 16));
        off += align256(std::max<uint64_t>(bytes, 16));
        return v;
    };
    w.xt = take(M * K * 4);
    w.xb = take(M * K * 2);
    w.part = take(uint64_t(std::max(split_k, 1u)) * std::min<uint64_t>(std::max<uint64_t>(M, 1), kDqGemvMaxRows) * n * 4);
    w.q = take(M * K);
    w.s_x = take(M * (K / kDqA8Block + 1) * 4);
    return w;
}

// Splits the `part` scratch of linear() holds: the STRICT GEMV split and every P6R BM = 16 split share it.
uint32_t linear_part_splits(uint32_t gemv_s, uint32_t bits, uint32_t n, uint32_t k) {
    return std::max({gemv_s, dq_p6r_max_split(bits, n, k), 1u});
}

}  // namespace

// =====================================================================================================================
// Free helpers
// =====================================================================================================================
DqOpts dq_opts_from_env() noexcept {
    DqOpts o;
    o.nax = !env_on("DYNAMO_NO_P6C_DQ_NAX");
    o.fused_wht = !env_on("DYNAMO_NO_P6C_DQ_FUSED_WHT");
    o.i2_nax = !env_on("DYNAMO_NO_P6C_DQ_I2_NAX");
    o.a8_prefill = env_on("DYNAMO_P6_A8_PREFILL");
    o.p6f_dq_nax_bm16 = !env_on("DYNAMO_NO_P6F_DQ_NAX_BM16");
    o.p6g_gemv_r16 = !env_on("DYNAMO_NO_P6G_GEMV_R16");
    o.p6h_dq_nax_opt = !env_on("DYNAMO_NO_P6H_DQ_NAX_OPT");
    o.p6k_dq_nax_opt = !env_on("DYNAMO_NO_P6K_DQ_NAX");
    o.p6o_dq_gemv_tgx = !env_on("DYNAMO_NO_P6O_DQ_GEMV_TGX");
    o.p6p_dq_nax_bm128 = !env_on("DYNAMO_NO_P6P_DQ_NAX_BM128");
    o.p6p_gdn_out = !env_on("DYNAMO_NO_P6P_GDN_OUT");
    o.p6q_a8_nax = !env_on("DYNAMO_NO_P6Q_A8_NAX");
    o.p6r_bm16_opt = !env_on("DYNAMO_NO_P6R_BM16_OPT");
    o.p6r_i2_a8 = !env_on("DYNAMO_NO_P6R_I2_A8");
    o.p6u_bm16_fix = !env_on("DYNAMO_NO_P6U_BM16_FIX");
    o.p6p_dq_nax_bm128_min_m = kDqNaxBm128MinM;
    if (const char* v = std::getenv("DYNAMO_P6P_DQ_NAX_BM128_MIN_M"); v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long m = std::strtoul(v, &end, 10);
        if (end != nullptr && *end == '\0' && m > 0 && m <= 0xFFFFFFFFul) o.p6p_dq_nax_bm128_min_m = uint32_t(m);
    }
    return o;
}

const char* dq_kernel_name(DqKernel k) noexcept {
    const size_t i = static_cast<size_t>(k);
    return i < kDqKernelCount ? kNames[i] : "";
}

DqKernel dq_gemv_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::GemvI8 : bits == 4 ? DqKernel::GemvI4 : DqKernel::GemvI2;
}
DqKernel dq_gemv_mono_kernel(uint32_t bits, uint32_t rmax) noexcept {
    if (rmax <= 6) return bits == 8 ? DqKernel::GemvR6I8 : bits == 4 ? DqKernel::GemvR6I4 : DqKernel::GemvR6I2;
    if (rmax <= 8) return bits == 8 ? DqKernel::GemvR8I8 : bits == 4 ? DqKernel::GemvR8I4 : DqKernel::GemvR8I2;
    if (rmax <= 10) return bits == 8 ? DqKernel::GemvR10I8 : bits == 4 ? DqKernel::GemvR10I4 : DqKernel::GemvR10I2;
    if (rmax <= 12) return bits == 8 ? DqKernel::GemvR12I8 : bits == 4 ? DqKernel::GemvR12I4 : DqKernel::GemvR12I2;
    return bits == 8 ? DqKernel::GemvR16I8 : bits == 4 ? DqKernel::GemvR16I4 : DqKernel::GemvR16I2;
}
DqKernel dq_gemv_p6o_kernel(uint32_t variant, uint32_t bits, uint32_t rows) noexcept {
    const uint32_t r = std::clamp(rows, kDqGemvP6oMinRows, kDqGemvP6oMaxRows) - kDqGemvP6oMinRows;
    const DqKernel b8 = variant == kDqGemvP6oXr ? DqKernel::GemvXrR3I8 : variant == kDqGemvP6oXrn ? DqKernel::GemvXrnR3I8
                                                                                                  : DqKernel::GemvTgxR3I8;
    return static_cast<DqKernel>(static_cast<uint32_t>(b8) + (bits == 8 ? 0u : 6u) + r);
}
DqKernel dq_nax_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::NaxI8 : bits == 4 ? DqKernel::NaxI4 : DqKernel::NaxI2;
}
DqKernel dq_nax_a8_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::NaxA8I8 : bits == 4 ? DqKernel::NaxA8I4 : DqKernel::NaxA8I2;
}
DqKernel dq_nax_a8_bm16_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::NaxA8Bm16I8 : bits == 4 ? DqKernel::NaxA8Bm16I4 : DqKernel::NaxA8Bm16I2;
}
DqKernel dq_nax_a8_bm16_sk_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::NaxA8Bm16SkI8 : bits == 4 ? DqKernel::NaxA8Bm16SkI4 : DqKernel::NaxA8Bm16SkI2;
}
DqKernel dq_nax_bm16_sk_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::NaxBm16SkI8 : bits == 4 ? DqKernel::NaxBm16SkI4 : DqKernel::NaxI2;
}

DqKernel dq_nax_bm16_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::NaxBm16I8 : bits == 4 ? DqKernel::NaxBm16I4 : DqKernel::NaxI2;
}

DqKernel dq_nax_bm128_kernel(uint32_t bits) noexcept {
    return bits == 8 ? DqKernel::NaxBm128I8 : bits == 4 ? DqKernel::NaxBm128I4 : DqKernel::NaxI2;
}

const char* dq_route_name(DqRoute r) noexcept {
    switch (r) {
        case DqRoute::StrictGemv: return "strict_gemv";
        case DqRoute::NaxFused: return "nax_fused";
        case DqRoute::NaxPrerot: return "nax_prerot";
        case DqRoute::NaxA8: return "nax_a8";
    }
    return "?";
}

namespace {
constexpr uint64_t kDqGemvMinTgs = 160;  // ~4 threadgroups per M5 Max core
uint64_t gemv_tgs(uint32_t n, uint32_t k, uint32_t bits, uint32_t s, uint32_t q) {
    return uint64_t(div_up(n, dq_gemv_rows_per_tg(k, bits, s, q))) * s;
}
}  // namespace

uint32_t dq_gemv_sg_split(uint32_t n, uint32_t k, uint32_t bits, uint32_t split_k) noexcept {
    const uint32_t cpr = dq_gemv_chunks_per_row(k, bits);
    const uint32_t s = std::max(split_k, 1u);
    uint32_t q = 1;
    while (q < kDqGemvSimdgroups && cpr % (s * q * 2) == 0 && cpr / (s * q * 2) >= kDqGemvLanesMax &&
           gemv_tgs(n, k, bits, s, q) < kDqGemvMinTgs) {
        q *= 2;
    }
    return q;
}

uint32_t dq_gemv_split_k(uint32_t n, uint32_t k, uint32_t bits) noexcept {
    const uint32_t cpr = dq_gemv_chunks_per_row(k, bits);
    uint32_t s = 1;
    while (s < 8 && cpr % (2 * s) == 0 && cpr / (2 * s) >= 32 &&
           gemv_tgs(n, k, bits, s, dq_gemv_sg_split(n, k, bits, s)) < kDqGemvMinTgs) {
        s *= 2;
    }
    return s;
}

uint64_t dq_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void dq_expand_sign_seed(uint64_t seed, uint32_t k, uint32_t* bits) noexcept {
    const uint32_t nw = (k + 31) / 32;
    std::memset(bits, 0, size_t(nw) * 4);
    for (uint32_t i = 0; i < k; ++i) {
        if (dq_seed_sign(seed, i)) bits[i >> 5] |= 1u << (i & 31);
    }
}

uint64_t DqKernels::workspace_bytes(uint32_t rows, uint32_t k, uint32_t n, uint32_t bits, uint32_t split_k) noexcept {
    const uint64_t M = rows, K = k;
    const uint32_t S = linear_part_splits(split_k == 0 ? dq_gemv_split_k(n, k, bits) : split_k, bits, n, k);
    auto a = [](uint64_t b) { return align256(std::max<uint64_t>(b, 16)); };
    return a(M * K * 4) + a(M * K * 2) + a(uint64_t(S) * std::min<uint64_t>(std::max<uint64_t>(M, 1), kDqGemvMaxRows) * n * 4) + a(M * K) +
           a(M * (K / kDqA8Block + 1) * 4);
}

// =====================================================================================================================
// DqKernels
// =====================================================================================================================
Status DqKernels::init(MetalDevice& dev) { return init(dev, dq_opts_from_env()); }

Status DqKernels::init(MetalDevice& dev, const DqOpts& opts) {
    dev_ = &dev;
    opts_ = opts;
    pipes_ = {};
    state_.fill(0);
    return Status::Ok();
}

Status DqKernels::pipeline(DqKernel k, MetalPipeline* out) {
    const size_t i = static_cast<size_t>(k);
    if (dev_ == nullptr || i >= kDqKernelCount) return bad("pipeline: not initialized / bad kernel");
    if (state_[i] == 0) {
        const Status st = dev_->get_pipeline(kNames[i], &pipes_[i]);
        state_[i] = st.ok() ? 1 : 2;
        if (!st.ok()) {
            return Status::Err(ErrorCode::Unsupported,
                               std::string("dq: kernel ") + kNames[i] + " unavailable: " + st.message);
        }
    }
    if (state_[i] == 2) return Status::Err(ErrorCode::Unsupported, std::string("dq: kernel ") + kNames[i] + " unavailable");
    *out = pipes_[i];
    return Status::Ok();
}

bool DqKernels::has_kernel(DqKernel k) {
    MetalPipeline p;
    return pipeline(k, &p).ok();
}

Status DqKernels::dispatch(MetalCommandStream& s, DqKernel k, uint32_t gx, uint32_t gy, uint32_t threads,
                           const BufferView* bufs, uint32_t nbufs, const void* params, uint32_t param_bytes,
                           uint32_t tg_mem) {
    MetalPipeline p;
    const Status st = pipeline(k, &p);
    if (!st.ok()) return st;
    for (uint32_t i = 0; i < nbufs; ++i) {
        if (!bufs[i].valid()) return bad(std::string(kNames[size_t(k)]) + ": buffer " + std::to_string(i) + " invalid");
    }
    if (gx == 0 || gy == 0) return Status::Ok();
    s.dispatch_threadgroups(p, gx, gy, 1, threads, 1, 1, bufs, nbufs, params, param_bytes, tg_mem);
    return Status::Ok();
}

// ---------------------------------------------------------------- STRICT rotation
Status DqKernels::wht_rows(MetalCommandStream& s, const DqWhtArgs& a) {
    if (a.block != 128 && a.block != 256) return bad("wht_rows: block must be 128 | 256");
    if (a.rows == 0 || a.cols == 0 || a.cols % a.block != 0) return bad("wht_rows: cols % block == 0 required");
    const Status sst = check_signs(a.signs, a.cols, "wht_rows");
    if (!sst.ok()) return sst;
    DqRotParams p;
    p.rows = a.rows;
    p.cols = a.cols;
    p.x_stride = a.x_stride ? a.x_stride : a.cols;
    p.out_stride = a.out_stride ? a.out_stride : a.cols;
    if (p.x_stride % 4 || p.out_stride % 4) return bad("wht_rows: strides must be multiples of 4");
    p.sign_mode = a.signs.mode;
    p.flags = (a.x_f32 ? kDqRotInF32 : 0u) | (a.out_bf16 ? kDqRotOutBf16 : 0u);
    p.seed_lo = uint32_t(a.signs.seed);
    p.seed_hi = uint32_t(a.signs.seed >> 32);
    const BufferView b[3] = {a.x, pick(a.signs.bits, a.x), a.xt};
    const uint32_t blocks = a.rows * (a.cols / a.block);
    return dispatch(s, a.block == 128 ? DqKernel::Wht128Rows : DqKernel::Wht256Rows, div_up(blocks, 8), 1, 256, b, 3,
                    &p, sizeof p);
}

// ---------------------------------------------------------------- STRICT GEMV
Status DqKernels::gemv(MetalCommandStream& s, const DqGemvArgs& a) {
    Status st = check_weight(a.w, "gemv");
    if (!st.ok()) return st;
    if (a.rows < 1 || a.rows > max_gemv_rows()) {
        return bad("gemv: rows must be 1.." + std::to_string(max_gemv_rows()));
    }
    const uint32_t cpr = dq_gemv_chunks_per_row(a.w.k, a.w.bits);
    const uint32_t S = a.split_k == 0 ? dq_gemv_split_k(a.w.n, a.w.k, a.w.bits) : a.split_k;
    if ((S & (S - 1)) != 0 || S > 8 || cpr % S != 0) return bad("gemv: split_k must be 1|2|4|8 dividing the 16-B chunks");
    DqGemvParams p;
    p.N = a.w.n;
    p.K = a.w.k;
    p.G = a.w.group_size;
    p.R = a.rows;
    p.x_stride = a.x_stride ? a.x_stride : a.w.k;
    p.y_stride = a.y_stride ? a.y_stride : a.w.n;
    if (p.x_stride % 4) return bad("gemv: x_stride must be a multiple of 4");
    p.split_k = S;
    const uint32_t Q = dq_gemv_sg_split(a.w.n, a.w.k, a.w.bits, S);
    const uint32_t log2q = Q == 4 ? 2u : Q == 2 ? 1u : 0u;
    p.mode = out_mode(a.out_f32, a.residual, a.w.scale_bf16, a.hc_fuse) | (log2q << kDqGemvSgSplitShift);
    st = fill_hc(a, &p, "gemv");
    if (!st.ok()) return st;
    if (S > 1 && (!a.part.valid() || a.part.size < uint64_t(S) * a.rows * a.w.n * 4)) {
        return bad("gemv: split_k > 1 needs part [split_k, rows, n] FP32");
    }
    // Buffer extents (strided last row: (rows - 1) strides + the row width). Checked once for the whole dispatch, so every
    // per-wave slice below stays inside its buffer (no unsigned wrap in `size - offset`).
    {
        const uint64_t xrow = uint64_t(p.x_stride) * 4, yesz = a.out_f32 ? 4 : 2, yrow = uint64_t(p.y_stride) * yesz;
        if (!a.xt.valid() || a.xt.size < uint64_t(a.rows - 1) * xrow + uint64_t(a.w.k) * 4) {
            return bad("gemv: xt buffer too small");
        }
        if (!a.y.valid() || a.y.size < uint64_t(a.rows - 1) * yrow + uint64_t(a.w.n) * yesz) {
            return bad("gemv: y buffer too small");
        }
        if (a.hc_fuse) {
            if (a.hc_x.size < (uint64_t(a.rows - 1) * p.hc_row_stride + uint64_t(p.hc_count) * a.w.n) * 2) {
                return bad("gemv: hc_x buffer too small");
            }
            if (a.hc_inj.size < (uint64_t(a.rows - 1) * p.inj_stride + p.hc_count) * 2) {
                return bad("gemv: hc_inj buffer too small");
            }
        }
    }
    const BufferView hc_x = a.hc_fuse ? a.hc_x : a.y;
    const BufferView hc_inj = a.hc_fuse ? a.hc_inj : a.y;
    const BufferView b[7] = {a.w.q, a.w.scales, a.xt, a.y, pick(a.part, a.y), hc_x, hc_inj};
    // Same NR / rows_per_tg / grid as the R <= 8 kernel for every variant (rows-exact: S, Q, LG never depend on R).
    const uint32_t rpt = dq_gemv_rows_per_tg(a.w.k, a.w.bits, S, Q);
    DqGemvPlan plan;
    bool legacy = false;  // R <= 8: dyn_dq_gemv_{i8,i4,i2}
    if (a.r16_variant == 0) {
        if (a.rows <= kMaxTokensPerStep) {
            legacy = true;
        } else {
            plan = dq_gemv_plan(a.w.bits, a.rows, a.w.n);
        }
    } else {
        const uint32_t rmax = a.r16_variant == 1 ? dq_gemv_mono_rmax(a.rows) : a.r16_variant;
        if ((rmax != 6 && rmax != 8 && rmax != 10 && rmax != 12 && rmax != 16) || a.rows > rmax) {
            return bad("gemv: bad r16_variant / rows");
        }
        plan.wave[0] = {rmax, a.rows};
        plan.count = 1;
    }
    if (a.p6o > kDqGemvP6oXrn) return bad("gemv: p6o must be 0 (auto) | 1 (baseline) | 2 (TGX) | 3 (XR) | 4 (XRN)");
    if (a.p6o >= kDqGemvP6oTgx && (!legacy || (a.w.bits != 8 && a.w.bits != 4) || a.rows < kDqGemvP6oMinRows ||
                                   a.rows > kDqGemvP6oMaxRows)) {
        return bad("gemv: forced P6O variant needs r16_variant == 0, bits 8 | 4 and rows 3..8");
    }
    const uint32_t v6o = legacy ? gemv_p6o(a.w.bits, a.rows, a.w.n, a.w.k, S, a.p6o) : kDqGemvP6oBase;
    if (legacy && a.p6o == kDqGemvP6oAuto && opts_.p6p_gdn_out && (a.w.bits == 8 || a.w.bits == 4)) {
        const GemvRoute rt = gemv_p6p_route(a.w.bits, a.rows, a.w.n, a.w.k, S);
        if (rt.exact_r) {
            const uint32_t rpv = rpt / dq_gemv_rows_per_slot(a.w.bits) * rt.nr;
            st = dispatch(s, rt.kernel, div_up(a.w.n, rpv), S, kDqGemvThreads, b, 7, &p, sizeof p,
                          dq_gemv_r16_tg_bytes(rpv, Q, a.rows));
        } else {
            st = dispatch(s, rt.kernel, div_up(a.w.n, rpt), S, kDqGemvThreads, b, 7, &p, sizeof p,
                          dq_gemv_tg_bytes(a.w.k, a.w.bits, S, Q));
        }
        if (!st.ok()) return st;
    } else if (v6o != kDqGemvP6oBase) {
        // P6O exact-R kernel: same S / Q / LG as the baseline (=> 0-bit identical rows), grid from the variant's NR.
        const uint32_t rpv = dq_gemv_p6o_rows_per_tg(v6o, a.w.k, a.w.bits, S, Q);
        const uint32_t tgb = v6o == kDqGemvP6oTgx ? dq_gemv_tgx_tg_bytes(a.w.k, a.w.bits, S, Q, a.rows)
                                                  : dq_gemv_r16_tg_bytes(rpv, Q, a.rows);
        st = dispatch(s, dq_gemv_p6o_kernel(v6o, a.w.bits, a.rows), div_up(a.w.n, rpv), S, kDqGemvThreads, b, 7, &p,
                      sizeof p, tgb);
        if (!st.ok()) return st;
    } else if (legacy) {
        st = dispatch(s, dq_gemv_kernel(a.w.bits), div_up(a.w.n, rpt), S, kDqGemvThreads, b, 7, &p, sizeof p,
                      dq_gemv_tg_bytes(a.w.k, a.w.bits, S, Q));
        if (!st.ok()) return st;
    } else {
        // Sequential waves over disjoint row ranges: S == 1 slices x / y / hc_* per wave; S > 1 slices x only and the
        // waves share `part` via DqGemvParams::pad0 (one barrier + one reduce afterwards). No barrier between waves.
        const uint64_t xrow = uint64_t(p.x_stride) * 4, yrow = uint64_t(p.y_stride) * (a.out_f32 ? 4 : 2);
        uint32_t r_off = 0;
        for (uint32_t wi = 0; wi < plan.count; ++wi) {
            const DqGemvWave& wv = plan.wave[wi];
            DqGemvParams pw = p;
            pw.R = wv.rows;
            // Offsets are < the buffer size: r_off + wv.rows <= rows and the extents were validated above.
            BufferView bw[7] = {b[0], b[1], a.xt.slice(uint64_t(r_off) * xrow, a.xt.size - uint64_t(r_off) * xrow),
                                b[3], b[4], b[5], b[6]};
            if (S > 1) {
                if (plan.count > 1) pw.pad0 = (a.rows << 16) | r_off;
            } else if (r_off != 0) {
                bw[3] = a.y.slice(uint64_t(r_off) * yrow, a.y.size - uint64_t(r_off) * yrow);
                bw[5] = bw[3];
                bw[6] = bw[3];
                if (a.hc_fuse) {
                    const uint64_t hx = uint64_t(p.hc_row_stride) * 2 * r_off, hi = uint64_t(p.inj_stride) * 2 * r_off;
                    bw[5] = a.hc_x.slice(hx, a.hc_x.size - hx);
                    bw[6] = a.hc_inj.slice(hi, a.hc_inj.size - hi);
                }
            }
            // Auto plan, int4 / int2, S == 1 (pad0 == 0, rows <= 8): the plain R <= 8 kernel computes the identical RMAX = 8
            // branch without the dual-FULL_R r8 instantiation's larger static VGPR allocation.
            if (a.r16_variant == 0 && a.w.bits != 8 && S == 1 && wv.rmax == 8) {
                st = dispatch(s, dq_gemv_kernel(a.w.bits), div_up(a.w.n, rpt), S, kDqGemvThreads, bw, 7, &pw, sizeof pw,
                              dq_gemv_tg_bytes(a.w.k, a.w.bits, S, Q));
            } else {
                st = dispatch(s, dq_gemv_mono_kernel(a.w.bits, wv.rmax), div_up(a.w.n, rpt), S, kDqGemvThreads, bw, 7,
                              &pw, sizeof pw, dq_gemv_r16_tg_bytes(rpt, Q, wv.rmax));
            }
            if (!st.ok()) return st;
            r_off += wv.rows;
        }
    }
    if (S == 1) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    const BufferView c[4] = {a.part, a.y, hc_x, hc_inj};
    return dispatch(s, DqKernel::GemvReduce, div_up(a.w.n, 256), a.rows, 256, c, 4, &p, sizeof p);
}

uint32_t DqKernels::gemv_p6o(uint32_t bits, uint32_t rows, uint32_t n, uint32_t k, uint32_t split_k, uint32_t p6o) const {
    if ((bits != 8 && bits != 4) || rows < kDqGemvP6oMinRows || rows > kDqGemvP6oMaxRows) return kDqGemvP6oBase;
    if (p6o >= kDqGemvP6oBase && p6o <= kDqGemvP6oXrn) return p6o;
    if (!opts_.p6o_dq_gemv_tgx) return kDqGemvP6oBase;
    const uint32_t S = split_k == 0 ? dq_gemv_split_k(n, k, bits) : split_k;
    return dq_gemv_p6o_route(bits, rows, dq_gemv_sg_split(n, k, bits, S));
}

DqKernels::GemvRoute DqKernels::gemv_p6p_route(uint32_t bits, uint32_t rows, uint32_t n, uint32_t k,
                                               uint32_t split_k) const {
    const uint32_t nat_nr = dq_gemv_rows_per_slot(bits);
    if ((bits != 8 && bits != 4) || rows < 1 || rows > kMaxTokensPerStep) {
        return {dq_gemv_kernel(bits), nat_nr, false};
    }
    const uint32_t S = split_k == 0 ? dq_gemv_split_k(n, k, bits) : split_k;
    const uint32_t Q = dq_gemv_sg_split(n, k, bits, S);
    if (opts_.p6p_gdn_out) {
        if (bits == 4) {
            if (rows == 1) return {DqKernel::GemvXrnR1I4, 1u, true};
            if (rows == 2) return {DqKernel::GemvXrnR2I4, 1u, true};
        } else {
            if (rows == 1) {
                if (n >= 4096u || k >= 4096u) return {DqKernel::GemvXru2R1I8, 1u, true};
                return {DqKernel::GemvXrR1I8, 1u, true};
            }
            if (rows == 2) {
                if ((Q == 1u && n >= 8192u) || (Q >= 2u && k < 4096u) || n < 2048u) {
                    return {DqKernel::GemvXrR2I8, 1u, true};
                }
                if (Q == 1u && n >= 6144u) return {DqKernel::GemvXru2R2I8, 1u, true};
                return {DqKernel::GemvXrnu2R2I8, 2u, true};
            }
            if (opts_.p6o_dq_gemv_tgx) {
                if (rows == 3) {
                    if (Q == 1u && n >= 8192u) return {DqKernel::GemvXrnR3I8, 2u, true};
                    if (Q == 1u && n >= 6144u) return {DqKernel::GemvXru2R3I8, 1u, true};
                    if (Q >= 2u && k < 4096u) return {DqKernel::GemvXrR3I8, 1u, true};
                    return {DqKernel::GemvI8, 1u, false};
                }
                if (rows == 4) {
                    const uint32_t rpv2 = dq_gemv_p6o_rows_per_tg(kDqGemvP6oXrn, k, 8u, S, Q);
                    const uint64_t tgs_xrn = uint64_t(div_up(n, rpv2)) * S;
                    if (Q == 1u && tgs_xrn >= kDqGemvMinTgs) return {DqKernel::GemvXrnR4I8, 2u, true};
                    return {DqKernel::GemvXrR4I8, 1u, true};
                }
            }
        }
    }
    if (rows < kDqGemvP6oMinRows || !opts_.p6o_dq_gemv_tgx) {
        return {dq_gemv_kernel(bits), nat_nr, false};
    }
    const uint32_t v = dq_gemv_p6o_route(bits, rows, Q);
    if (v == kDqGemvP6oBase) return {dq_gemv_kernel(bits), nat_nr, false};
    return {dq_gemv_p6o_kernel(v, bits, rows), dq_gemv_p6o_nr(v, bits), true};
}

// ---------------------------------------------------------------- STRICT row gather
Status DqKernels::row_i4_gather(MetalCommandStream& s, const DqRowGatherArgs& a) {
    if (a.tokens == 0 || a.dim == 0 || a.dim % 8 != 0 || a.heads == 0) return bad("row_i4_gather: dim % 8 == 0 required");
    if (a.table.size < uint64_t(a.table_rows) * (a.dim / 2) || a.scales.size < uint64_t(a.table_rows) * 2) {
        return bad("row_i4_gather: table / scales too small");
    }
    DqGatherParams p;
    p.tokens = a.tokens;
    p.dim = a.dim;
    p.table_rows = a.table_rows;
    p.heads = a.heads;
    p.copies = std::max(a.copies, 1u);
    p.out_stride = a.out_stride ? a.out_stride : p.copies * a.heads * a.dim;
    if (p.out_stride % 4) return bad("row_i4_gather: out_stride must be a multiple of 4");
    p.mode = a.scale_bf16 ? kDqScaleBf16 : 0u;
    const BufferView b[4] = {a.table, a.scales, a.ids, a.out};
    return dispatch(s, DqKernel::RowI4Gather, a.tokens, a.heads, 64, b, 4, &p, sizeof p);
}

// ---------------------------------------------------------------- FAST NAX
Status DqKernels::gemm_nax(MetalCommandStream& s, const DqGemmNaxArgs& a) {
    Status st = check_weight(a.w, "gemm_nax");
    if (!st.ok()) return st;
    if (a.rows == 0) return bad("gemm_nax: rows == 0");
    if (a.amode == DqAMode::Int8) {  // explicit A8 opt-in: int8 q + s_x => gemm_nax_a8 (P6Q unless rolled back)
        if (!a.s_x.valid()) return bad("gemm_nax: DqAMode::Int8 needs s_x");
        DqGemmNaxA8Args g;
        g.w = a.w;
        g.act.q = a.x;
        g.act.s_x = a.s_x;
        g.act.x_stride = a.x_stride;
        g.y = a.y;
        g.hc_x = a.hc_x;
        g.hc_inj = a.hc_inj;
        g.rows = a.rows;
        g.y_stride = a.y_stride;
        g.out_f32 = a.out_f32;
        g.residual = a.residual;
        g.hc_fuse = a.hc_fuse;
        g.hc_count = a.hc_count;
        g.hc_row_stride = a.hc_row_stride;
        g.inj_stride = a.inj_stride;
        g.part = a.part;
        g.split_k = a.split_k;
        return gemm_nax_a8(s, g);
    }
    const bool staged = a.amode != DqAMode::Bf16;
    if (staged && a.w.k % 128 != 0) return bad("gemm_nax: staged A modes need k % 128 == 0");
    if (a.amode == DqAMode::Fused) {
        st = check_signs(a.signs, a.w.k, "gemm_nax");
        if (!st.ok()) return st;
    }
    DqNaxParams p;
    p.M = a.rows;
    p.N = a.w.n;
    p.K = a.w.k;
    p.G = a.w.group_size;
    p.x_stride = a.x_stride ? a.x_stride : a.w.k;
    p.y_stride = a.y_stride ? a.y_stride : a.w.n;
    if (staged && p.x_stride % 4) return bad("gemm_nax: x_stride must be a multiple of 4 for staged A");
    p.mode = out_mode(a.out_f32, a.residual, a.w.scale_bf16, a.hc_fuse);
    st = fill_hc(a, &p, "gemm_nax");
    if (!st.ok()) return st;
    p.amode = static_cast<uint32_t>(a.amode);
    p.sign_mode = a.amode == DqAMode::Fused ? a.signs.mode : 0u;
    p.seed_lo = uint32_t(a.signs.seed);
    p.seed_hi = uint32_t(a.signs.seed >> 32);
    const BufferView b[7] = {a.w.q, a.w.scales, a.x, pick(a.signs.bits, a.x), a.y,
                             a.hc_fuse ? a.hc_x : a.y, a.hc_fuse ? a.hc_inj : a.y};
    // [[threadgroup(0)]] is always bound (>= 16 B) so the encoder never carries a stale length into this kernel.
    const uint32_t kg = a.w.group_size ? a.w.k / a.w.group_size : 1u;
    const NaxTile tile = nax_tile(a.rows, a.w.bits, a.amode, kg);
    if (!opts_.p6h_dq_nax_opt) p.mode |= kDqModeNoP6hOpt;
    if (!opts_.p6k_dq_nax_opt) p.mode |= kDqModeNoP6kOpt;
    if (tile == NaxTile::Bm128) {
        // P6P: BM = 128 x BN = 64, 8 simdgroups; threadgroup(0) = the 16-bit KG x 64 scale table.
        return dispatch(s, dq_nax_bm128_kernel(a.w.bits), div_up(a.w.n, kDqNaxBN), div_up(a.rows, kDqNaxBm128),
                        kDqNaxBm128Threads, b, 7, &p, sizeof p, dq_nax_bm128_tg_bytes(kg));
    }
    const bool bm16 = tile == NaxTile::Bm16;
    uint32_t S = 1;
    st = resolve_split(false, a.split_k, bm16, a.w.bits, a.rows, a.w.n, a.w.k, a.part, &S);
    if (!st.ok()) return st;
    if (S > 1) {
        // P6R split-K BM = 16: S FP32 partial tiles [S, rows, n] (pad0 = S), then dyn_dq_gemv_reduce applies the epilogue.
        DqNaxParams ps = p;
        ps.mode = kDqModeOutF32 | (a.w.scale_bf16 ? kDqScaleBf16 : 0u) | (p.mode & (kDqModeNoP6hOpt | kDqModeNoP6kOpt));
        ps.y_stride = a.w.n;
        ps.hc_count = ps.hc_row_stride = ps.inj_stride = 0;
        ps.pad0 = S;
        const BufferView bs[7] = {a.w.q, a.w.scales, a.x, pick(a.signs.bits, a.x), a.part, a.part, a.part};
        st = dispatch(s, dq_nax_bm16_sk_kernel(a.w.bits), div_up(a.w.n, kDqNaxBN), div_up(a.rows, kDqNaxBm16) * S,
                      kDqNaxThreads, bs, 7, &ps, sizeof ps, dq_nax_tg_bytes(staged, kDqNaxBm16, kg / S, opts_.p6h_dq_nax_opt));
        if (!st.ok()) return st;
        return reduce_split(s, a, S);
    }
    const uint32_t bm = bm16 ? kDqNaxBm16 : kDqNaxBM;
    // staged: BM x 128 bfloat A tile + 512 B tg_s0 / tg_s1; Bf16: KG * 256 B for KG <= 32, else 512 B; legacy 8 KiB.
    const uint32_t tg_bytes = dq_nax_tg_bytes(staged, bm, kg, opts_.p6h_dq_nax_opt);
    return dispatch(s, bm16 ? dq_nax_bm16_kernel(a.w.bits) : dq_nax_kernel(a.w.bits), div_up(a.w.n, kDqNaxBN),
                    div_up(a.rows, bm), kDqNaxThreads, b, 7, &p, sizeof p, tg_bytes);
}

DqKernels::NaxTile DqKernels::nax_tile(uint32_t rows, uint32_t bits) {
    if ((bits == 8 || bits == 4) && opts_.p6f_dq_nax_bm16 && rows <= kDqNaxBm16MaxRows &&
        has_kernel(dq_nax_bm16_kernel(bits))) {
        return NaxTile::Bm16;
    }
    return NaxTile::T64x64;
}

DqKernels::NaxTile DqKernels::nax_tile(uint32_t rows, uint32_t bits, DqAMode amode, uint32_t kg) {
    const NaxTile small = nax_tile(rows, bits);
    if (small == NaxTile::Bm16) return small;
    if ((bits == 8 || bits == 4) && amode == DqAMode::Bf16 && opts_.p6p_dq_nax_bm128 && opts_.p6h_dq_nax_opt &&
        opts_.p6k_dq_nax_opt && kg <= kDqNaxPreloadKg && opts_.p6p_dq_nax_bm128_min_m != kDqNaxBm128MinM &&
        rows >= std::max(opts_.p6p_dq_nax_bm128_min_m, 1u) &&
        has_kernel(dq_nax_bm128_kernel(bits))) {
        return NaxTile::Bm128;
    }
    return NaxTile::T64x64;
}

Status DqKernels::argmax_f32_rows(MetalCommandStream& s, const BufferView& logits, uint32_t rows, uint32_t n,
                                  uint32_t row_stride, const BufferView& out_id, const BufferView& out_val) {
    if (rows == 0 || n == 0) return bad("argmax_f32_rows: rows / n == 0");
    DqArgmaxParams p;
    p.rows = rows;
    p.blocks = n;
    p.row_stride = row_stride ? row_stride : n;
    p.flags = kDqArgmaxImplicitIds;
    if (!logits.valid() || logits.size < (uint64_t(rows - 1) * p.row_stride + n) * 4) {
        return bad("argmax_f32_rows: logits buffer too small");
    }
    if (!out_id.valid() || out_id.size < uint64_t(rows) * 4 || !out_val.valid() || out_val.size < uint64_t(rows) * 4) {
        return bad("argmax_f32_rows: out_id / out_val too small");
    }
    const BufferView b[4] = {logits, logits, out_id, out_val};
    return dispatch(s, DqKernel::ArgmaxBlocks, rows, 1, 1024, b, 4, &p, sizeof p);
}

Status DqKernels::gemm_nax_bm16_argmax(MetalCommandStream& s, const DqGemmNaxArgmaxArgs& a) {
    Status st = check_weight(a.w, "gemm_nax_bm16_argmax");
    if (!st.ok()) return st;
    if (a.w.bits != 8) return bad("gemm_nax_bm16_argmax: INT8 weights only");
    if (a.rows == 0 || a.rows > kDqNaxBm16MaxRows) return bad("gemm_nax_bm16_argmax: rows must be 1..16");
    if (a.amode == DqAMode::Int8) return bad("gemm_nax_bm16_argmax: DqAMode::Int8 unsupported (bfloat A only)");
    const bool staged = a.amode != DqAMode::Bf16;
    if (staged && a.w.k % 128 != 0) return bad("gemm_nax_bm16_argmax: staged A modes need k % 128 == 0");
    if (a.amode == DqAMode::Fused) {
        st = check_signs(a.signs, a.w.k, "gemm_nax_bm16_argmax");
        if (!st.ok()) return st;
    }
    const uint32_t tiles = div_up(a.w.n, kDqNaxBN);
    if (!a.scratch.valid() || a.scratch.size < dq_nax_bm16_argmax_scratch_bytes(a.rows, a.w.n)) {
        return bad("gemm_nax_bm16_argmax: scratch too small (dq_nax_bm16_argmax_scratch_bytes)");
    }
    if (!a.out_id.valid() || a.out_id.size < uint64_t(a.rows) * 4 || !a.out_val.valid() ||
        a.out_val.size < uint64_t(a.rows) * 4) {
        return bad("gemm_nax_bm16_argmax: out_id / out_val too small");
    }
    DqNaxParams p;
    p.M = a.rows;
    p.N = a.w.n;
    p.K = a.w.k;
    p.G = a.w.group_size;
    p.x_stride = a.x_stride ? a.x_stride : a.w.k;
    p.y_stride = a.w.n;  // unused by the argmax epilogue
    if (staged && p.x_stride % 4) return bad("gemm_nax_bm16_argmax: x_stride must be a multiple of 4 for staged A");
    p.mode = (a.w.scale_bf16 ? kDqScaleBf16 : 0u) | (opts_.p6h_dq_nax_opt ? 0u : kDqModeNoP6hOpt) |
             (opts_.p6k_dq_nax_opt ? 0u : kDqModeNoP6kOpt);
    p.amode = static_cast<uint32_t>(a.amode);
    p.sign_mode = a.amode == DqAMode::Fused ? a.signs.mode : 0u;
    p.seed_lo = uint32_t(a.signs.seed);
    p.seed_hi = uint32_t(a.signs.seed >> 32);
    const BufferView b[7] = {a.w.q, a.w.scales, a.x, pick(a.signs.bits, a.x), a.scratch, a.scratch, a.scratch};
    const uint32_t kg = a.w.k / a.w.group_size;
    const uint32_t tg_bytes = std::max(dq_nax_tg_bytes(staged, kDqNaxBm16, kg, opts_.p6h_dq_nax_opt), kDqNaxArgmaxTgBytes);
    st = dispatch(s, DqKernel::NaxBm16ArgmaxI8, tiles, 1, kDqNaxThreads, b, 7, &p, sizeof p, tg_bytes);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    DqArgmaxParams q;
    q.rows = a.rows;
    q.blocks = tiles;
    q.row_stride = tiles;
    const uint64_t half = uint64_t(a.rows) * tiles * 4;
    const BufferView r[4] = {a.scratch.slice(0, half), a.scratch.slice(half, half), a.out_id, a.out_val};
    return dispatch(s, DqKernel::ArgmaxBlocks, a.rows, 1, 1024, r, 4, &q, sizeof q);
}

Status DqKernels::wht_i8s_prefill(MetalCommandStream& s, const DqI8sArgs& a) {
    if (a.rows == 0 || a.cols == 0 || a.cols % 128 != 0) return bad("wht_i8s_prefill: cols % 128 == 0 required");
    const Status sst = check_signs(a.signs, a.cols, "wht_i8s_prefill");
    if (!sst.ok()) return sst;
    DqRotParams p;
    p.rows = a.rows;
    p.cols = a.cols;
    p.x_stride = a.x_stride ? a.x_stride : a.cols;
    p.out_stride = a.act.x_stride ? a.act.x_stride : a.cols;
    if (p.x_stride % 4 || p.out_stride % 4) return bad("wht_i8s_prefill: strides must be multiples of 4");
    p.sign_mode = a.signs.mode;
    p.flags = a.x_f32 ? kDqRotInF32 : 0u;
    p.seed_lo = uint32_t(a.signs.seed);
    p.seed_hi = uint32_t(a.signs.seed >> 32);
    if (!a.act.q.valid() || a.act.q.size < uint64_t(a.rows - 1) * p.out_stride + a.cols) {
        return bad("wht_i8s_prefill: q buffer too small");
    }
    if (!a.act.s_x.valid() || a.act.s_x.size < uint64_t(a.rows) * (a.cols / 128) * 4) {
        return bad("wht_i8s_prefill: s_x buffer too small");
    }
    const BufferView b[4] = {a.x, pick(a.signs.bits, a.x), a.act.q, a.act.s_x};
    const uint32_t items = a.rows * (a.cols / 128);
    if (opts_.p6q_a8_nax && has_kernel(DqKernel::Wht128Q8Rows)) {
        return dispatch(s, DqKernel::Wht128Q8Rows, div_up(items, 8 * kDqQ8Nb), 1, 256, b, 4, &p, sizeof p);
    }
    return dispatch(s, DqKernel::Wht128I8sPrefill, div_up(items, 8), 1, 256, b, 4, &p, sizeof p);
}

DqKernels::NaxTile DqKernels::nax_a8_tile(uint32_t rows, uint32_t bits) {
    const bool fmt_ok = bits == 8 || bits == 4 || (bits == 2 && opts_.p6r_i2_a8);
    if (opts_.p6q_a8_nax && fmt_ok && rows <= kDqNaxBm16MaxRows && has_kernel(dq_nax_a8_bm16_kernel(bits))) {
        return NaxTile::Bm16;
    }
    return NaxTile::T64x64;
}

Status DqKernels::gemm_nax_a8(MetalCommandStream& s, const DqGemmNaxA8Args& a) {
    Status st = check_weight(a.w, "gemm_nax_a8");
    if (!st.ok()) return st;
    if (a.rows == 0 || a.w.k % 128 != 0) return bad("gemm_nax_a8: k % 128 == 0 required");
    if (!a.act.q.valid() || !a.act.s_x.valid() || a.act.s_x.size < uint64_t(a.rows) * (a.w.k / 128) * 4) {
        return bad("gemm_nax_a8: q / s_x [rows, k/128] required");
    }
    DqNaxParams p;
    p.M = a.rows;
    p.N = a.w.n;
    p.K = a.w.k;
    p.G = a.w.group_size;
    p.x_stride = a.act.x_stride ? a.act.x_stride : a.w.k;
    p.y_stride = a.y_stride ? a.y_stride : a.w.n;
    p.mode = out_mode(a.out_f32, a.residual, a.w.scale_bf16, a.hc_fuse);
    const Status hst = fill_hc(a, &p, "gemm_nax_a8");
    if (!hst.ok()) return hst;
    const BufferView b[7] = {a.w.q, a.w.scales, a.act.q, a.act.s_x, a.y,
                             a.hc_fuse ? a.hc_x : a.y, a.hc_fuse ? a.hc_inj : a.y};
    const uint32_t kg = a.w.k / a.w.group_size;
    const uint32_t tg_bytes = dq_nax_a8_tg_bytes(kDqNaxBM, kg, a.w.group_size);  // >= the bm16 table; legacy: unused
    const bool bm16 = nax_a8_tile(a.rows, a.w.bits) == NaxTile::Bm16;
    uint32_t S = 1;
    st = resolve_split(true, a.split_k, bm16, a.w.bits, a.rows, a.w.n, a.w.k, a.part, &S);
    if (!st.ok()) return st;
    if (S > 1) {
        // P6R split-K BM = 16 A8: S FP32 partial tiles [S, rows, n] (pad0 = S), then dyn_dq_gemv_reduce (epilogue).
        DqNaxParams ps = p;
        ps.mode = kDqModeOutF32 | (a.w.scale_bf16 ? kDqScaleBf16 : 0u);
        ps.y_stride = a.w.n;
        ps.hc_count = ps.hc_row_stride = ps.inj_stride = 0;
        ps.pad0 = S;
        const BufferView bs[7] = {a.w.q, a.w.scales, a.act.q, a.act.s_x, a.part, a.part, a.part};
        st = dispatch(s, dq_nax_a8_bm16_sk_kernel(a.w.bits), div_up(a.w.n, kDqNaxBN), div_up(a.rows, kDqNaxBm16) * S,
                      kDqNaxThreads, bs, 7, &ps, sizeof ps, dq_nax_a8_tg_bytes(kDqNaxBm16, kg / S, a.w.group_size));
        if (!st.ok()) return st;
        return reduce_split(s, a, S);
    }
    if (bm16) {
        return dispatch(s, dq_nax_a8_bm16_kernel(a.w.bits), div_up(a.w.n, kDqNaxBN), div_up(a.rows, kDqNaxBm16),
                        kDqNaxThreads, b, 7, &p, sizeof p, dq_nax_a8_tg_bytes(kDqNaxBm16, kg, a.w.group_size));
    }
    // 64 x 64: the P6Q tile, or the legacy tile (same kernel, DQ_MODE_NO_P6Q_A8) when P6Q is rolled back — for INT2
    // (dyn_dq_gemm_nax_a8_i2, metal4.1 TU) also under DYNAMO_NO_P6R_I2_A8.
    if (!opts_.p6q_a8_nax || (a.w.bits == 2 && !opts_.p6r_i2_a8)) p.mode |= kDqModeNoP6qA8;
    return dispatch(s, dq_nax_a8_kernel(a.w.bits), div_up(a.w.n, kDqNaxBN), div_up(a.rows, kDqNaxBM), kDqNaxThreads, b,
                    7, &p, sizeof p, tg_bytes);
}

// ---------------------------------------------------------------- routed linear
// ---------------------------------------------------------------- P6R small-M plan
bool DqKernels::p6r_bm16_active() const noexcept {
    return opts_.p6r_bm16_opt && !opts_.strict_rows_exact && opts_.nax && opts_.p6f_dq_nax_bm16;
}

DqBm16Plan DqKernels::bm16_plan(uint32_t bits, uint32_t rows, uint32_t n, uint32_t k) {
    const uint32_t kk = k == 0 ? 2048u : k;
    if (rows == 0 || rows > kDqNaxBm16MaxRows) return {};
    if (p6r_bm16_active() && (bits == 8 || bits == 4) && nax_tile(rows, bits) == NaxTile::Bm16) {
        const bool p6u = opts_.p6u_bm16_fix;
        DqBm16Plan pl = p6u ? dq_p6u_bm16_plan(bits, rows, n, kk) : dq_p6r_bm16_plan(bits, rows, n, kk);
        if (pl.kind == DqBm16Kind::A8) {
            const bool a8_ok = opts_.p6q_a8_nax && kk % 128u == 0 && has_kernel(DqKernel::Wht128Q8Rows) &&
                               nax_a8_tile(rows, bits) == NaxTile::Bm16;
            if (!a8_ok) {
                // P6R and P6U: the BF16 BM16 tile at its own split (== route()'s rot != 128 NaxPrerot). Not the GEMV: on
                // the P6U A8 cells (#19616) the BF16 chain costs at worst 1.10x the GEMV (i8 [12288 <- 2048] R6: GEMV 67.0
                // / BF16 S2 73.9 us) but saves up to 4.4x (i4 [8192 <- 2048] R16: GEMV 151.9 / BF16 S1 34.7 us).
                pl = {DqBm16Kind::Bf16, dq_p6r_bm16_split(false, bits, rows, n, kk)};
            }
        }
        if (pl.split_k > 1 && !has_kernel(pl.kind == DqBm16Kind::A8 ? dq_nax_a8_bm16_sk_kernel(bits)
                                                                    : dq_nax_bm16_sk_kernel(bits))) {
            pl.split_k = 1;
        }
        return pl;
    }
    // Pre-P6R choice (rollback / strict_rows_exact / BM16 off / int2): route()'s NAX-vs-GEMV decision, never split.
    if (!opts_.nax) return {};
    if (rows < kDqNaxMinRows) {
        const bool bm16 = !opts_.strict_rows_exact && rows >= dq_nax_bm16_min_rows(bits, n) &&
                          nax_tile(rows, bits) == NaxTile::Bm16;
        if (!bm16) return {};
    }
    if (bits == 2 && (!opts_.i2_nax || !has_kernel(DqKernel::NaxI2))) return {};
    return {DqBm16Kind::Bf16, 1u};
}

uint32_t DqKernels::bm16_min_rows(uint32_t bits, uint32_t n, uint32_t k) {
    for (uint32_t r = 1; r <= kDqNaxBm16MaxRows; ++r) {
        if (bm16_plan(bits, r, n, k).kind != DqBm16Kind::Gemv) return r;
    }
    return kDqNaxBm16MaxRows + 1;
}

bool DqKernels::nax_a8_bm16_beneficial(uint32_t bits, uint32_t rows, uint32_t n, uint32_t k) {
    return bm16_plan(bits, rows, n, k).kind == DqBm16Kind::A8;
}

uint32_t DqKernels::nax_bm16_split(bool a8, uint32_t bits, uint32_t rows, uint32_t n, uint32_t k) {
    const bool fmt_ok = bits == 8 || bits == 4 || (bits == 2 && a8 && opts_.p6r_i2_a8);
    if (!p6r_bm16_active() || !fmt_ok || rows == 0 || rows > kDqNaxBm16MaxRows) return 1u;
    const uint32_t sk = opts_.p6u_bm16_fix ? dq_p6u_bm16_split(a8, bits, rows, n, k) : dq_p6r_bm16_split(a8, bits, rows, n, k);
    if (sk <= 1) return 1u;
    return has_kernel(a8 ? dq_nax_a8_bm16_sk_kernel(bits) : dq_nax_bm16_sk_kernel(bits)) ? sk : 1u;
}

Status DqKernels::resolve_split(bool a8, uint32_t req, bool bm16, uint32_t bits, uint32_t rows, uint32_t n, uint32_t k,
                                const BufferView& part, uint32_t* S) {
    *S = 1;
    if (req == 1) return Status::Ok();
    if (req == 0) {  // auto: only with a large-enough scratch on the BM = 16 tile
        if (!bm16 || !part.valid()) return Status::Ok();
        const uint32_t s = nax_bm16_split(a8, bits, rows, n, k);
        if (s > 1 && part.size >= uint64_t(s) * rows * n * 4) *S = s;
        return Status::Ok();
    }
    if (req != 2 && req != 4) return bad("split_k must be 0 (auto) | 1 | 2 | 4");
    if (!bm16) return bad("split_k > 1 needs the BM = 16 tile (rows <= 16, bits 8 | 4" + std::string(a8 ? " | 2)" : ")"));
    if (k % 128 != 0 || (k / 128) % req != 0) return bad("split_k must divide the 128-column K blocks");
    if (!part.valid() || part.size < uint64_t(req) * rows * n * 4) return bad("split_k > 1 needs part [split_k, rows, n] FP32");
    const DqKernel kern = a8 ? dq_nax_a8_bm16_sk_kernel(bits) : dq_nax_bm16_sk_kernel(bits);
    if (!has_kernel(kern)) return Status::Err(ErrorCode::Unsupported, std::string("dq: ") + dq_kernel_name(kern) + " unavailable");
    *S = req;
    return Status::Ok();
}

template <typename Args>
Status DqKernels::reduce_split(MetalCommandStream& s, const Args& a, uint32_t S) {
    DqGemvParams q;
    q.N = a.w.n;
    q.K = a.w.k;
    q.G = a.w.group_size;
    q.R = a.rows;
    q.y_stride = a.y_stride ? a.y_stride : a.w.n;
    q.split_k = S;
    q.mode = out_mode(a.out_f32, a.residual, a.w.scale_bf16, a.hc_fuse);
    const Status st = fill_hc(a, &q, "nax split-K reduce");
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    const BufferView c[4] = {a.part, a.y, a.hc_fuse ? a.hc_x : a.y, a.hc_fuse ? a.hc_inj : a.y};
    return dispatch(s, DqKernel::GemvReduce, div_up(a.w.n, 256), a.rows, 256, c, 4, &q, sizeof q);
}

DqRoute DqKernels::route(uint32_t rows, uint32_t bits, uint32_t rot, uint32_t n, uint32_t k) {
    if (!opts_.nax) return DqRoute::StrictGemv;
    if (rows <= kDqNaxBm16MaxRows && (bits == 8 || bits == 4) && p6r_bm16_active() &&
        nax_tile(rows, bits) == NaxTile::Bm16) {
        // P6R plan (measured GEMV | BF16 BM16 | A8 BM16 per shape and R); strict_rows_exact never gets here. BF16 cells
        // take the standalone BF16 rotation + device-direct BM16 tile: at M <= 16 the fused-WHT staging is the slower A
        // path (bench_p6r #19104, i8 [2048 -> 2048] R = 4: Fused S1 50.9 / S2 30.1 us vs rotation 1.5 + Bf16-A S1 31.9 /
        // S4 17.6 us).
        const DqBm16Plan pl = bm16_plan(bits, rows, n, k);
        if (pl.kind == DqBm16Kind::Gemv) return DqRoute::StrictGemv;
        if (pl.kind == DqBm16Kind::A8 && rot == 128) return DqRoute::NaxA8;
        return DqRoute::NaxPrerot;
    }
    if (rows < kDqNaxMinRows) {
        // rows <= 8 stay on the rows-exact GEMV unless the caller waived G0 (!strict_rows_exact) and the BM=16 tile
        // is on / present for this width and past its measured crossover vs the GEMV.
        const bool bm16 = !opts_.strict_rows_exact && rows >= dq_nax_bm16_min_rows(bits, n) &&
                          nax_tile(rows, bits) == NaxTile::Bm16;
        if (!bm16) return DqRoute::StrictGemv;
    }
    if (bits == 2 && (!opts_.i2_nax || !has_kernel(DqKernel::NaxI2))) return DqRoute::StrictGemv;
    if (opts_.a8_prefill && rows >= kDqA8MinRows && rot == 128 && has_kernel(dq_nax_a8_kernel(bits)) &&
        has_kernel(DqKernel::Wht128I8sPrefill)) {
        return DqRoute::NaxA8;
    }
    if (opts_.fused_wht && rot == 128) return DqRoute::NaxFused;
    return DqRoute::NaxPrerot;
}

Status DqKernels::linear(MetalCommandStream& s, const DqLinearArgs& a) {
    Status st = check_weight(a.w, "linear");
    if (!st.ok()) return st;
    if (a.rows == 0) return bad("linear: rows == 0");
    if (a.rot != 128 && a.rot != 256) return bad("linear: rot must be 128 | 256");
    const uint32_t M = a.rows, K = a.w.k, N = a.w.n;
    const uint32_t S = a.split_k == 0 ? dq_gemv_split_k(N, K, a.w.bits) : a.split_k;
    if (a.workspace.size < workspace_bytes(M, K, N, a.w.bits, S)) return bad("linear: workspace too small");
    const LinearWs ws = carve_linear(a.workspace, M, K, N, linear_part_splits(S, a.w.bits, N, K));
    const uint32_t xs = a.x_stride ? a.x_stride : K;
    const uint32_t ys = a.y_stride ? a.y_stride : N;
    const uint64_t esz = a.out_f32 ? 4 : 2;
    const DqRoute r = route(M, a.w.bits, a.rot, N, K);

    DqWhtArgs wa;
    wa.x = a.x;
    wa.signs = a.signs;
    wa.rows = M;
    wa.cols = K;
    wa.block = a.rot;
    wa.x_stride = xs;
    wa.out_stride = K;

    if (r == DqRoute::StrictGemv) {
        wa.xt = ws.xt;
        st = wht_rows(s, wa);
        if (!st.ok()) return st;
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        const uint32_t rmax = max_gemv_rows();
        for (uint32_t t0 = 0; t0 < M; t0 += rmax) {
            const uint32_t R = std::min(rmax, M - t0);
            DqGemvArgs g;
            g.w = a.w;
            g.xt = ws.xt.slice(uint64_t(t0) * K * 4, uint64_t(R) * K * 4);
            g.y = a.y.slice(uint64_t(t0) * ys * esz, a.y.size - uint64_t(t0) * ys * esz);
            g.part = ws.part;
            g.rows = R;
            g.x_stride = K;
            g.y_stride = ys;
            g.split_k = S;
            g.out_f32 = a.out_f32;
            g.residual = a.residual;
            g.hc_fuse = a.hc_fuse;
            if (a.hc_fuse) {
                const uint32_t hcrs = a.hc_row_stride ? a.hc_row_stride : a.hc_count * N;
                const uint32_t injs = a.inj_stride ? a.inj_stride : a.hc_count;
                g.hc_x = a.hc_x.slice(uint64_t(t0) * hcrs * 2u, a.hc_x.size - uint64_t(t0) * hcrs * 2u);
                g.hc_inj = a.hc_inj.slice(uint64_t(t0) * injs * 2u, a.hc_inj.size - uint64_t(t0) * injs * 2u);
                g.hc_count = a.hc_count;
                g.hc_row_stride = hcrs;
                g.inj_stride = injs;
            }
            st = gemv(s, g);
            if (!st.ok()) return st;
            if (S > 1 && t0 + R < M) s.stage_barrier(StageBarrier::DispatchToDispatch);  // `part` is reused
        }
        return Status::Ok();
    }
    if (r == DqRoute::NaxA8) {
        DqI8sArgs ia;
        ia.x = a.x;
        ia.signs = a.signs;
        ia.act.q = ws.q;
        ia.act.s_x = ws.s_x;
        ia.act.x_stride = K;
        ia.rows = M;
        ia.cols = K;
        ia.x_stride = xs;
        st = wht_i8s_prefill(s, ia);
        if (!st.ok()) return st;
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        DqGemmNaxA8Args g;
        g.w = a.w;
        g.act = ia.act;
        g.y = a.y;
        g.rows = M;
        g.y_stride = ys;
        g.out_f32 = a.out_f32;
        g.residual = a.residual;
        g.hc_fuse = a.hc_fuse;
        g.hc_x = a.hc_x;
        g.hc_inj = a.hc_inj;
        g.hc_count = a.hc_count;
        g.hc_row_stride = a.hc_row_stride;
        g.inj_stride = a.inj_stride;
        g.part = ws.part;  // P6R: auto split-K of the BM = 16 A8 tile (rows <= 16, p6r_bm16_active)
        return gemm_nax_a8(s, g);
    }
    DqGemmNaxArgs g;
    g.w = a.w;
    g.y = a.y;
    g.rows = M;
    g.y_stride = ys;
    g.out_f32 = a.out_f32;
    g.residual = a.residual;
    g.hc_fuse = a.hc_fuse;
    g.hc_x = a.hc_x;
    g.hc_inj = a.hc_inj;
    g.hc_count = a.hc_count;
    g.hc_row_stride = a.hc_row_stride;
    g.inj_stride = a.inj_stride;
    g.part = ws.part;  // P6R: auto split-K of the BM = 16 BF16 tile (rows <= 16, p6r_bm16_active; else never split)
    if (r == DqRoute::NaxFused) {
        g.x = a.x;
        g.signs = a.signs;
        g.x_stride = xs;
        g.amode = DqAMode::Fused;
        return gemm_nax(s, g);
    }
    wa.xt = ws.xb;
    wa.out_bf16 = true;
    st = wht_rows(s, wa);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    g.x = ws.xb;
    g.x_stride = K;
    g.amode = DqAMode::Bf16;
    return gemm_nax(s, g);
}

}  // namespace dynamo

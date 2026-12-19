// src/kernels/fitq_kernels.mm — FITQ / WHT / NAX-probe dispatch wrapper (see fitq_kernels.hpp).

#include "kernels/fitq_kernels.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dynamo {

namespace {

constexpr std::array<const char*, kFitqKernelCount> kNames = {{
    "dyn_fitq_rot_in_b32", "dyn_fitq_rot_in_b64", "dyn_fitq_rot_in_b128", "dyn_fitq_rot_in_b256",
    "dyn_fitq_rot_in_b2048",
    "dyn_fitq_rot_out_b32", "dyn_fitq_rot_out_b64", "dyn_fitq_rot_out_b128", "dyn_fitq_rot_out_b256",
    "dyn_fitq_rot_out_b2048",
    "dyn_fitq_gemv_t2", "dyn_fitq_gemv_t2p5", "dyn_fitq_gemv_t3", "dyn_fitq_gemv_t3p5", "dyn_fitq_gemv_t4",
    "dyn_fitq_gemv_t5", "dyn_fitq_gemv_t6", "dyn_fitq_gemv_plain8",
    "dyn_fitq_gemv_combine",
    "dyn_fitq_decode_t2", "dyn_fitq_decode_t2p5", "dyn_fitq_decode_t3", "dyn_fitq_decode_t3p5",
    "dyn_fitq_decode_t4", "dyn_fitq_decode_t5", "dyn_fitq_decode_t6",
    "dyn_fitq_moe_gate_up_t2", "dyn_fitq_moe_gate_up_t2p5", "dyn_fitq_moe_gate_up_t3", "dyn_fitq_moe_gate_up_t3p5",
    "dyn_fitq_moe_gate_up_t4", "dyn_fitq_moe_gate_up_t5", "dyn_fitq_moe_gate_up_t6", "dyn_fitq_moe_gate_up_plain8",
    "dyn_fitq_moe_down_t2", "dyn_fitq_moe_down_t2p5", "dyn_fitq_moe_down_t3", "dyn_fitq_moe_down_t3p5",
    "dyn_fitq_moe_down_t4", "dyn_fitq_moe_down_t5", "dyn_fitq_moe_down_t6", "dyn_fitq_moe_down_plain8",
    "dyn_fitq_moe_combine",
    "dyn_fitq_moe_decode_plan",
    "dyn_fitq_moe_gate_up_sk_t2", "dyn_fitq_moe_gate_up_sk_t2p5", "dyn_fitq_moe_gate_up_sk_t3",
    "dyn_fitq_moe_gate_up_sk_t3p5", "dyn_fitq_moe_gate_up_sk_t4", "dyn_fitq_moe_gate_up_sk_t5",
    "dyn_fitq_moe_gate_up_sk_t6", "dyn_fitq_moe_gate_up_sk_plain8",
    "dyn_fitq_moe_gate_up_combine",
    "dyn_fitq_moe_rot_down",
    "dyn_fitq_moe_down_prerot_t2", "dyn_fitq_moe_down_prerot_t2p5", "dyn_fitq_moe_down_prerot_t3",
    "dyn_fitq_moe_down_prerot_t3p5", "dyn_fitq_moe_down_prerot_t4", "dyn_fitq_moe_down_prerot_t5",
    "dyn_fitq_moe_down_prerot_t6", "dyn_fitq_moe_down_prerot_plain8",
    "dyn_fitq_int8row_gather", "dyn_fitq_int8row_ple_gather",
    "dyn_fitq_rot_in_prefill_b32", "dyn_fitq_rot_in_prefill_b64", "dyn_fitq_rot_in_prefill_b128",
    "dyn_fitq_rot_in_prefill_b256", "dyn_fitq_rot_in_prefill_b2048",
    "dyn_fitq_rot_in_prefill_a8_b256", "dyn_fitq_rot_in_prefill_a8_b2048",
    "dyn_fitq_gemm_nax_t2", "dyn_fitq_gemm_nax_t2p5", "dyn_fitq_gemm_nax_t3", "dyn_fitq_gemm_nax_t3p5",
    "dyn_fitq_gemm_nax_t4", "dyn_fitq_gemm_nax_t5", "dyn_fitq_gemm_nax_t6", "dyn_fitq_gemm_nax_plain8",
    "dyn_fitq_gemm_nax_plain8_u8direct",
    "dyn_fitq_gemm_nax_a8_t2", "dyn_fitq_gemm_nax_a8_t2p5", "dyn_fitq_gemm_nax_a8_t3", "dyn_fitq_gemm_nax_a8_t3p5",
    "dyn_fitq_gemm_nax_a8_t4", "dyn_fitq_gemm_nax_a8_t5", "dyn_fitq_gemm_nax_a8_t6", "dyn_fitq_gemm_nax_a8_plain8",
    "dyn_fitq_moe_prefill_nax_scan", "dyn_fitq_moe_prefill_nax_bucket",
    "dyn_fitq_moe_prefill_nax_gather", "dyn_fitq_moe_prefill_nax_rot_down", "dyn_fitq_moe_prefill_nax_combine",
    "dyn_fitq_moe_prefill_nax_gate_up_t2", "dyn_fitq_moe_prefill_nax_gate_up_t2p5",
    "dyn_fitq_moe_prefill_nax_gate_up_t3", "dyn_fitq_moe_prefill_nax_gate_up_t3p5",
    "dyn_fitq_moe_prefill_nax_gate_up_t4", "dyn_fitq_moe_prefill_nax_gate_up_t5",
    "dyn_fitq_moe_prefill_nax_gate_up_t6", "dyn_fitq_moe_prefill_nax_gate_up_plain8",
    "dyn_fitq_moe_prefill_nax_down_t2", "dyn_fitq_moe_prefill_nax_down_t2p5", "dyn_fitq_moe_prefill_nax_down_t3",
    "dyn_fitq_moe_prefill_nax_down_t3p5", "dyn_fitq_moe_prefill_nax_down_t4", "dyn_fitq_moe_prefill_nax_down_t5",
    "dyn_fitq_moe_prefill_nax_down_t6", "dyn_fitq_moe_prefill_nax_down_plain8",
    "dyn_nax_probe_bf_i8", "dyn_nax_probe_bf_u8", "dyn_nax_probe_bf_i4", "dyn_nax_probe_bf_u4",
    "dyn_nax_probe_i8_i8", "dyn_nax_probe_i8_i4",
    "dyn_nax_probe_bf_i2", "dyn_nax_probe_bf_u2", "dyn_nax_probe_i8_i2",
    "dyn_fitq_gemv_ro1_t2", "dyn_fitq_gemv_ro1_t2p5", "dyn_fitq_gemv_ro1_t3", "dyn_fitq_gemv_ro1_t3p5",
    "dyn_fitq_gemv_ro1_t4", "dyn_fitq_gemv_ro1_t5", "dyn_fitq_gemv_ro1_t6",
    "dyn_fitq_gemm_nax_bm16_t2", "dyn_fitq_gemm_nax_bm16_t2p5", "dyn_fitq_gemm_nax_bm16_t3",
    "dyn_fitq_gemm_nax_bm16_t3p5", "dyn_fitq_gemm_nax_bm16_t4", "dyn_fitq_gemm_nax_bm16_t5",
    "dyn_fitq_gemm_nax_bm16_t6", "dyn_fitq_gemm_nax_bm16_plain8",
}};

static_assert(kNames[kFitqKernelCount - 1] != nullptr, "kernel name table must cover every FitqKernel");

static_assert(sizeof(FitqRotParams) == 32 && sizeof(FitqGemvParams) == 48 && sizeof(FitqDecodeParams) == 16 &&
                  sizeof(FitqMoeParams) == 32 && sizeof(FitqGatherParams) == 32 && sizeof(FitqNaxParams) == 48 &&
                  sizeof(FitqMoeNaxParams) == 64 && sizeof(FitqProbeParams) == 16,
              "shader parameter PODs must match the Metal structs");
static_assert(sizeof(FitqMoeTile) == 16, "uint4 tile");

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "fitq: " + m); }

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

uint64_t align256(uint64_t v) { return (v + 255) & ~uint64_t(255); }

// A valid placeholder view for optional buffers (keeps the [[buffer(n)]] -> params slot fixed).
const BufferView& pick(const BufferView& v, const BufferView& fallback) { return v.valid() ? v : fallback; }

bool rot_block_ok(uint32_t b) { return b == 32 || b == 64 || b == 128 || b == 256 || b == 2048; }

uint32_t rot_index(uint32_t b) {
    switch (b) {
        case 32: return 0;
        case 64: return 1;
        case 128: return 2;
        case 256: return 3;
        default: return 4;
    }
}

uint32_t code_ct(FitqCode c) {
    const FitqCodeInfo* i = fitq_code_info(c);
    return i ? i->ct : 0xFFFFFFFFu;
}

FitqCode ct_code(uint32_t ct) { return static_cast<FitqCode>(ct + 1); }

}  // namespace

// =====================================================================================================================
// Free helpers
// =====================================================================================================================
const FitqCodeInfo* fitq_code_info(FitqCode code) noexcept {
    const uint32_t c = static_cast<uint32_t>(code);
    if (c < static_cast<uint32_t>(FitqCode::T2) || c > static_cast<uint32_t>(FitqCode::Plain8)) return nullptr;
    return &kFitqCodeInfo[c - 1];
}

uint64_t fitq_weight_bytes(FitqCode code, uint32_t n, uint32_t k) noexcept {
    const FitqCodeInfo* i = fitq_code_info(code);
    if (i == nullptr) return 0;
    if (i->plain) return uint64_t(n) * k;
    return uint64_t(n / 16) * (k / 16) * i->words_per_tile() * 4;
}

FitqOpts fitq_opts_from_env() noexcept {
    FitqOpts o;
    o.nax = !env_on("DYNAMO_NO_P6B_FITQ_NAX");
    o.u8direct = !env_on("DYNAMO_NO_P6B_FITQ_U8DIRECT");
    o.opt = !env_on("DYNAMO_NO_P6B_FITQ_OPT");
    o.a8_prefill = env_on("DYNAMO_P6_A8_PREFILL");
    o.gemv_ro1 = !env_on("DYNAMO_NO_P6H_GEMV_RO1");
    o.bm16 = !env_on("DYNAMO_NO_P6H_NAX_BM16");
    // P6V: the integration names, OR'd with the lane-native names read by the P6V kernel headers.
    o.p6v_dense_dec = !env_on("DYNAMO_NO_P6V_FITQ_DENSE_DEC") && !env_on("DYNAMO_NO_P6V_FITQ_DENSE");
    o.p6v_moe_dec = !env_on("DYNAMO_NO_P6V_FITQ_MOE_DEC");
    o.p6v_moe_pf = !env_on("DYNAMO_NO_P6V_FITQ_MOE_PF") && !env_on("DYNAMO_NO_P6V_MOE_PREFILL");
    o.p6v_dense_nax = !env_on("DYNAMO_NO_P6V_FITQ_DENSE_NAX") && !env_on("DYNAMO_NO_P6V_FITQ_NAX");
    o.p6v_fv = !env_on("DYNAMO_NO_P6V_FITQ_FV");
    return o;
}

const char* fitq_kernel_name(FitqKernel k) noexcept {
    const size_t i = static_cast<size_t>(k);
    return i < kFitqKernelCount ? kNames[i] : "";
}

FitqKernel fitq_code_kernel(FitqKernel t2_member, FitqCode code) noexcept {
    return static_cast<FitqKernel>(static_cast<uint32_t>(t2_member) + code_ct(code));
}

FitqExpertRef fitq_expert_ref(const FitqMoeArgs& a, const BufferView& sign_in) noexcept {
    FitqExpertRef r;
    r.streams = a.streams.gpu_addr;
    r.s_row = a.s_row.gpu_addr;
    r.out_signs = a.out_signs.gpu_addr;
    r.sign_in = sign_in.gpu_addr;
    r.unit = a.unit;
    r.ct = code_ct(a.code);
    return r;
}

FitqExpertRef fitq_expert_ref(const FitqMoeNaxArgs& a, const BufferView& sign_in) noexcept {
    FitqExpertRef r;
    r.streams = a.streams.gpu_addr;
    r.s_row = a.s_row.gpu_addr;
    r.out_signs = a.out_signs.gpu_addr;
    r.sign_in = sign_in.gpu_addr;
    r.unit = a.unit;
    r.ct = code_ct(a.code);
    return r;
}

uint64_t fitq_linear_workspace_bytes(uint32_t rows, uint32_t k, uint32_t n, uint32_t split_k) noexcept {
    const uint64_t M = rows, K = k;
    uint64_t b = 0;
    b += align256(M * K * 4);                        // x_rot FP32
    b += align256(M * K * 2);                        // x_bf16
    b += align256(M * 4);                            // row_sums
    b += align256(M * K);                            // A8 q
    b += align256(M * (K / 256 + 1) * 4) * 2;        // s_x, qsum
    b += align256(uint64_t(std::max(split_k, 1u)) * 8 * n * 4);  // split-K partials
    return b;
}

namespace {
struct LinearWs {
    BufferView x_rot, x_bf16, row_sums, q, s_x, qsum, part;
};
LinearWs carve_linear(const BufferView& ws, uint32_t rows, uint32_t k, uint32_t n, uint32_t split_k) {
    const uint64_t M = rows, K = k;
    LinearWs w;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const BufferView v = ws.slice(off, std::max<uint64_t>(bytes, 16));
        off += align256(bytes);
        return v;
    };
    w.x_rot = take(M * K * 4);
    w.x_bf16 = take(M * K * 2);
    w.row_sums = take(M * 4);
    w.q = take(M * K);
    w.s_x = take(M * (K / 256 + 1) * 4);
    w.qsum = take(M * (K / 256 + 1) * 4);
    w.part = take(uint64_t(std::max(split_k, 1u)) * 8 * n * 4);
    return w;
}

struct MoeWs {
    BufferView x_rot, x_bf16, row_sums, h, y, sorted, row_expert, inv, tiles_gu, tiles_dn, xs, xs_sum, hs, hs_sum;
    BufferView offsets, counts, tiles_gu_gpu, tiles_dn_gpu, indirect_gu, indirect_dn;
};
MoeWs carve_moe(const BufferView& ws, uint32_t T, uint32_t top_k, uint32_t D, uint32_t I, uint32_t E = 256) {
    const uint64_t A = uint64_t(T) * top_k;
    MoeWs w;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const BufferView v = ws.slice(off, std::max<uint64_t>(bytes, 16));
        off += align256(bytes);
        return v;
    };
    w.x_rot = take(uint64_t(T) * D * 4);
    w.x_bf16 = take(uint64_t(T) * D * 2);
    w.row_sums = take(uint64_t(T) * 4);
    w.h = take(A * I * 2);
    w.y = take(A * D * 2);
    w.sorted = take(A * 4);
    w.row_expert = take(A * 4);
    w.inv = take(A * 4);
    w.tiles_gu = take(A * sizeof(FitqMoeTile));
    w.tiles_dn = take(A * sizeof(FitqMoeTile));
    w.xs = take(A * D * 2);
    w.xs_sum = take(A * 4);
    w.hs = take(A * I * 2);
    w.hs_sum = take(A * 4);
    w.offsets = take(uint64_t(E + 1) * 4);
    w.counts = take(uint64_t(E) * 4);
    w.tiles_gu_gpu = take(8u * A * sizeof(FitqMoeTile));
    w.tiles_dn_gpu = take(8u * A * sizeof(FitqMoeTile));
    w.indirect_gu = take(8u * 12u);
    w.indirect_dn = take(8u * 12u);
    return w;
}

struct MoeDecodeFastWs {
    BufferView pairs, groups_gu, groups_dn, indirect_gu, indirect_dn, h_rot, part_gu;
};
MoeDecodeFastWs carve_moe_decode_fast(const BufferView& ws, uint32_t max_rows, uint32_t top_k, uint32_t I,
                                      uint32_t split_k) {
    const uint64_t P = std::max<uint64_t>(uint64_t(max_rows) * top_k, 1ULL);
    const uint64_t S = std::max<uint64_t>(split_k, 1ULL);
    MoeDecodeFastWs w;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const BufferView v = ws.slice(off, std::max<uint64_t>(bytes, 16));
        off += align256(bytes);
        return v;
    };
    w.pairs = take(128u * 4u);
    w.groups_gu = take(8u * 128u * 16u);
    w.groups_dn = take(8u * 128u * 16u);
    w.indirect_gu = take(8u * 12u);
    w.indirect_dn = take(8u * 12u);
    w.h_rot = take(P * I * 4u);
    w.part_gu = take(S * 2u * P * I * 4u);
    return w;
}
}  // namespace

uint64_t fitq_moe_workspace_bytes(uint32_t tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff,
                                  uint32_t n_experts) noexcept {
    const uint64_t T = tokens, A = uint64_t(tokens) * top_k;
    return align256(T * d_model * 4) + align256(T * d_model * 2) + align256(T * 4) + align256(A * d_ff * 2) +
           align256(A * d_model * 2) + 3 * align256(A * 4) + 2 * align256(A * sizeof(FitqMoeTile)) +
           align256(A * d_model * 2) + align256(A * 4) + align256(A * d_ff * 2) + align256(A * 4) +
           align256(uint64_t(n_experts + 1) * 4) + align256(uint64_t(n_experts) * 4) +
           2 * align256(8u * A * sizeof(FitqMoeTile)) + 2 * align256(8u * 12u) + 256;
}

uint64_t fitq_moe_decode_ws_bytes(uint32_t max_rows, uint32_t top_k, uint32_t d_ff, uint32_t split_k) noexcept {
    const uint64_t P = std::max<uint64_t>(uint64_t(max_rows) * top_k, 1ULL);
    const uint64_t S = std::max<uint64_t>(split_k, 1ULL);
    return align256(128u * 4u) + 2 * align256(8u * 128u * 16u) + 2 * align256(8u * 12u) +
           align256(P * d_ff * 4u) + align256(S * 2u * P * d_ff * 4u) + 256u;
}

void fitq_build_moe_plan(const int32_t* ids, uint32_t tokens, uint32_t top_k, const FitqExpertRef* gu_refs,
                         const FitqExpertRef* dn_refs, uint32_t n_experts, uint32_t* sorted, uint32_t* row_expert,
                         uint32_t* inv, FitqMoeTile* tiles_gu, FitqMoeTile* tiles_dn, FitqMoePlan* plan) {
    *plan = FitqMoePlan{};
    const uint32_t A = tokens * top_k;
    std::vector<uint32_t> count(n_experts + 1, 0), start(n_experts + 1, 0);
    for (uint32_t a = 0; a < A; ++a) {
        const int32_t e = ids[a];
        if (e >= 0 && uint32_t(e) < n_experts) ++count[uint32_t(e)];
    }
    for (uint32_t e = 0; e < n_experts; ++e) start[e + 1] = start[e] + count[e];
    plan->n_assign = start[n_experts];
    std::vector<uint32_t> fill(start.begin(), start.end());
    for (uint32_t a = 0; a < A; ++a) {
        const int32_t e = ids[a];
        if (e >= 0 && uint32_t(e) < n_experts) {
            const uint32_t pos = fill[uint32_t(e)]++;
            sorted[pos] = a;
            row_expert[pos] = uint32_t(e);
            inv[a] = pos;
        } else {
            inv[a] = 0xFFFFFFFFu;
        }
    }
    auto build = [&](const FitqExpertRef* refs, FitqMoeTile* tiles, uint32_t* n_tiles, uint32_t* off) {
        uint32_t nt = 0;
        for (uint32_t ct = 0; ct < 8; ++ct) {
            off[ct] = nt;
            for (uint32_t e = 0; e < n_experts; ++e) {
                if (refs[e].ct != ct || count[e] == 0) continue;
                for (uint32_t m0 = 0; m0 < count[e]; m0 += kFitqNaxBM) {
                    FitqMoeTile t;
                    t.expert = e;
                    t.row0 = start[e] + m0;
                    t.nrows = std::min(kFitqNaxBM, count[e] - m0);
                    tiles[nt++] = t;
                }
            }
            n_tiles[ct] = nt - off[ct];
        }
    };
    build(gu_refs, tiles_gu, plan->n_tiles_gu, plan->off_gu);
    build(dn_refs, tiles_dn, plan->n_tiles_dn, plan->off_dn);
}

// =====================================================================================================================
// FitqKernels
// =====================================================================================================================
Status FitqKernels::init(MetalDevice& dev) { return init(dev, fitq_opts_from_env()); }

Status FitqKernels::init(MetalDevice& dev, const FitqOpts& opts) {
    dev_ = &dev;
    opts_ = opts;
    pipes_ = {};
    state_.fill(0);
    return Status::Ok();
}

Status FitqKernels::pipeline(FitqKernel k, MetalPipeline* out) {
    const size_t i = static_cast<size_t>(k);
    if (dev_ == nullptr || i >= kFitqKernelCount) return bad("pipeline: not initialized / bad kernel");
    if (state_[i] == 0) {
        const Status st = dev_->get_pipeline(kNames[i], &pipes_[i]);
        state_[i] = st.ok() ? 1 : 2;
        if (!st.ok()) return Status::Err(ErrorCode::Unsupported, std::string("fitq: kernel ") + kNames[i] +
                                                                     " unavailable: " + st.message);
    }
    if (state_[i] == 2) return Status::Err(ErrorCode::Unsupported, std::string("fitq: kernel ") + kNames[i] + " unavailable");
    *out = pipes_[i];
    return Status::Ok();
}

bool FitqKernels::has_kernel(FitqKernel k) {
    MetalPipeline p;
    return pipeline(k, &p).ok();
}

Status FitqKernels::dispatch(MetalCommandStream& s, FitqKernel k, uint32_t gx, uint32_t gy, uint32_t threads,
                             const BufferView* bufs, uint32_t nbufs, const void* params, uint32_t param_bytes) {
    MetalPipeline p;
    const Status st = pipeline(k, &p);
    if (!st.ok()) return st;
    for (uint32_t i = 0; i < nbufs; ++i) {
        if (!bufs[i].valid()) return bad(std::string(kNames[size_t(k)]) + ": buffer " + std::to_string(i) + " invalid");
    }
    if (gx == 0 || gy == 0) return Status::Ok();
    s.dispatch_threadgroups(p, gx, gy, 1, threads, 1, 1, bufs, nbufs, params, param_bytes, 0);
    return Status::Ok();
}

Status FitqKernels::moe_decode_fast(MetalCommandStream& s, const FitqMoeDecodeFastArgs& a) {
    const uint32_t P = a.rows * a.top_k;
    const uint32_t S = std::max(a.split_k, 1u);
    if (a.rows == 0 || a.top_k == 0 || P > 128u) {
        return bad("moe_decode_fast: rows >= 1 and rows*top_k <= 128 required");
    }
    if (a.d_ff == 0 || a.d_model == 0 || a.d_ff % 128u || a.d_model % 128u || a.d_ff > 2048u) {
        return bad("moe_decode_fast: d_ff/d_model multiples of 128 (d_ff <= 2048) required");
    }
    if ((S & (S - 1u)) != 0u || S > 8u || (a.d_model / 16u) % S != 0u) {
        return bad("moe_decode_fast: split_k must be 1|2|4|8 dividing d_model/16");
    }
    if (a.workspace.size < fitq_moe_decode_ws_bytes(a.rows, a.top_k, a.d_ff, S)) {
        return bad("moe_decode_fast: workspace too small");
    }
    const MoeDecodeFastWs w = carve_moe_decode_fast(a.workspace, a.rows, a.top_k, a.d_ff, S);
    auto disp_ind = [&](FitqKernel k, uint64_t ind_addr, uint32_t threads, const BufferView* bufs, uint32_t nbufs,
                        const void* params, uint32_t param_bytes) -> Status {
        MetalPipeline p;
        const Status st = pipeline(k, &p);
        if (!st.ok()) return st;
        for (uint32_t i = 0; i < nbufs; ++i) {
            if (!bufs[i].valid()) return bad(std::string(fitq_kernel_name(k)) + ": buffer " + std::to_string(i) + " invalid");
        }
        s.dispatch_threadgroups_indirect(p, ind_addr, threads, 1, 1, bufs, nbufs, params, param_bytes, 0);
        return Status::Ok();
    };

    FitqMoeParams plan_p;
    plan_p.R = a.rows;
    plan_p.top_k = a.top_k;
    plan_p.N = a.d_ff;
    plan_p.K = a.d_model;
    plan_p.ct = S;
    {
        const BufferView b[8] = {a.ids, a.gate_up_refs, a.down_refs, w.pairs, w.groups_gu, w.groups_dn,
                                 w.indirect_gu, w.indirect_dn};
        const Status st = dispatch(s, FitqKernel::MoeDecodePlan, 1, 1, 64, b, 8, &plan_p, sizeof plan_p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    FitqMoeParams gu_p;
    gu_p.R = a.rows;
    gu_p.top_k = a.top_k;
    gu_p.N = a.d_ff;
    gu_p.K = a.d_model;
    gu_p.x_stride = a.x_stride ? a.x_stride : a.d_model;
    gu_p.act = static_cast<uint32_t>(a.act);
    gu_p.ct = S;
    gu_p.out_stride = P;
    {
        const BufferView b[5] = {a.gate_up_refs, a.x_rot, w.pairs, w.groups_gu, w.part_gu};
        for (uint32_t ct = 0; ct < 8; ++ct) {
            if (!(a.ct_mask_gu & (1u << ct))) continue;
            const Status st = disp_ind(static_cast<FitqKernel>(uint32_t(FitqKernel::MoeGateUpSkT2) + ct),
                                       w.indirect_gu.gpu_addr + uint64_t(ct) * 12u, 256, b, 5, &gu_p, sizeof gu_p);
            if (!st.ok()) return st;
        }
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    {
        const BufferView b[4] = {a.gate_up_refs, a.ids, w.part_gu, a.h};
        const Status st = dispatch(s, FitqKernel::MoeGateUpCombine, a.d_ff / 128u, P, 256, b, 4, &gu_p, sizeof gu_p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    FitqMoeParams dn_p;
    dn_p.R = a.rows;
    dn_p.top_k = a.top_k;
    dn_p.N = a.d_model;
    dn_p.K = a.d_ff;
    dn_p.out_stride = P;
    {
        const BufferView b[4] = {a.down_refs, a.h, a.ids, w.h_rot};
        const Status st = dispatch(s, FitqKernel::MoeRotDown, div_up(P, 8u), 1, 256, b, 4, &dn_p, sizeof dn_p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    {
        const BufferView b[6] = {a.down_refs, w.h_rot, w.pairs, w.groups_dn, a.weights, a.y};
        for (uint32_t ct = 0; ct < 8; ++ct) {
            if (!(a.ct_mask_dn & (1u << ct))) continue;
            const Status st = disp_ind(static_cast<FitqKernel>(uint32_t(FitqKernel::MoeDownPrerotT2) + ct),
                                       w.indirect_dn.gpu_addr + uint64_t(ct) * 12u, 256, b, 6, &dn_p, sizeof dn_p);
            if (!st.ok()) return st;
        }
    }
    return Status::Ok();
}

// ---------------------------------------------------------------- STRICT rotations
Status FitqKernels::rot_in(MetalCommandStream& s, const FitqRotInArgs& a) {
    if (!rot_block_ok(a.rot_in) || a.cols == 0 || a.cols % a.rot_in != 0 || a.rows == 0) {
        return bad("rot_in: rot_in must be 32|64|128|256|2048 dividing cols");
    }
    FitqRotParams p;
    p.rows = a.rows;
    p.cols = a.cols;
    p.x_stride = a.x_stride ? a.x_stride : a.cols;
    p.out_stride = a.out_stride ? a.out_stride : a.cols;
    p.flags = a.sign_bits.valid() ? kFitqRotSigns : 0;
    const BufferView b[3] = {a.x, pick(a.sign_bits, a.x), a.x_rot};
    const FitqKernel k = static_cast<FitqKernel>(uint32_t(FitqKernel::RotIn32) + rot_index(a.rot_in));
    return dispatch(s, k, div_up(a.rows, 8), 1, 256, b, 3, &p, sizeof p);
}

Status FitqKernels::rot_out(MetalCommandStream& s, const FitqRotOutArgs& a, bool out_f32) {
    if (!rot_block_ok(a.rot_out) || a.cols == 0 || a.cols % a.rot_out != 0 || a.rows == 0) {
        return bad("rot_out: rot_out must be 32|64|128|256|2048 dividing cols");
    }
    FitqRotParams p;
    p.rows = a.rows;
    p.cols = a.cols;
    p.x_stride = a.cols;
    p.out_stride = a.cols;
    p.flags = (a.out_signs.valid() ? kFitqRotSigns : 0) | (out_f32 ? kFitqRotOutF32 : 0);
    const BufferView b[3] = {a.y_rot, pick(a.out_signs, a.y_rot), a.out};
    const FitqKernel k = static_cast<FitqKernel>(uint32_t(FitqKernel::RotOut32) + rot_index(a.rot_out));
    return dispatch(s, k, div_up(a.rows, 8), 1, 256, b, 3, &p, sizeof p);
}

// ---------------------------------------------------------------- STRICT GEMV
Status FitqKernels::gemv(MetalCommandStream& s, const FitqGemvArgs& a) {
    const FitqCodeInfo* ci = fitq_code_info(a.code);
    if (ci == nullptr) return bad("gemv: code must be t2..t6 | plain8");
    if (a.rows < 1 || a.rows > kMaxTokensPerStep) return bad("gemv: rows must be 1..8");
    if (a.n == 0 || a.k == 0 || a.n % 16 || a.k % 16) return bad("gemv: n, k must be multiples of 16");
    if (a.rot_out != 1 && a.rot_out != 128) return bad("gemv: rot_out must be 1 or 128");
    if (a.rot_out == 128 && (a.n % 128 || !a.out_signs.valid())) return bad("gemv: rot_out 128 needs n % 128 == 0 + out_signs");
    const uint32_t S = std::max(a.split_k, 1u);
    if ((S & (S - 1)) || S > 8 || (a.k / 16) % S) return bad("gemv: split_k must be 1|2|4|8 dividing k/16");
    if (a.epilogue == FitqEpilogueMode::HcWrite) return Status::Err(ErrorCode::Unsupported, "fitq: gemv HcWrite epilogue");
    FitqGemvParams p;
    p.N = a.n;
    p.K = a.k;
    p.R = a.rows;
    p.x_stride = a.x_stride ? a.x_stride : a.k;
    p.y_stride = a.y_stride ? a.y_stride : a.n;
    if (p.x_stride % 4) return bad("gemv: x_stride must be a multiple of 4");
    p.rot_out = a.rot_out;
    p.split_k = S;
    p.flags = (a.out_f32 ? kFitqGemvOutF32 : 0) | (a.epilogue == FitqEpilogueMode::Residual ? kFitqGemvResidual : 0);
    p.unit = ci->plain ? 1.0f : a.unit;
    if (S > 1 && (!a.part.valid() || a.part.size < uint64_t(S) * a.rows * a.n * 4)) return bad("gemv: split_k needs part");
    const BufferView b[6] = {a.streams, a.s_row, pick(a.out_signs, a.s_row), a.x_rot, a.y, pick(a.part, a.y)};
    const bool ro1 = opts_.gemv_ro1 && a.rot_out == 1 && !ci->plain;
    Status st = ro1 ? dispatch(s, fitq_code_kernel(FitqKernel::GemvRo1T2, a.code), div_up(a.n, kFitqGemvRo1Rows), S, 128,
                               b, 6, &p, sizeof p)
                    : dispatch(s, fitq_code_kernel(FitqKernel::GemvT2, a.code), div_up(a.n, 128), S, 256, b, 6, &p,
                               sizeof p);
    if (!st.ok() || S == 1) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    const BufferView c[4] = {a.part, a.s_row, pick(a.out_signs, a.s_row), a.y};
    return dispatch(s, FitqKernel::GemvCombine, div_up(a.n, 128), 1, 256, c, 4, &p, sizeof p);
}

Status FitqKernels::decode_tiles(MetalCommandStream& s, FitqCode code, const BufferView& streams,
                                 const BufferView& out_u8, uint32_t n, uint32_t k) {
    const FitqCodeInfo* ci = fitq_code_info(code);
    if (ci == nullptr || ci->plain) return bad("decode_tiles: packed code required");
    if (n % 16 || k % 16 || n == 0 || k == 0) return bad("decode_tiles: n, k multiples of 16");
    FitqDecodeParams p;
    p.N = n;
    p.K = k;
    const BufferView b[2] = {streams, out_u8};
    return dispatch(s, fitq_code_kernel(FitqKernel::DecodeT2, code), (n / 16) * (k / 16), 1, 32, b, 2, &p, sizeof p);
}

// ---------------------------------------------------------------- STRICT routed MoE
Status FitqKernels::moe_gate_up(MetalCommandStream& s, const FitqMoeDecodeArgs& a, FitqCode code) {
    if (fitq_code_info(code) == nullptr) return bad("moe_gate_up: bad code");
    if (a.rows < 1 || a.rows > kMaxTokensPerStep || a.d_ff % 128 || a.d_model % 16) return bad("moe_gate_up: geometry");
    FitqMoeParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.N = a.d_ff;
    p.K = a.d_model;
    p.x_stride = a.x_stride ? a.x_stride : a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    p.ct = code_ct(code);
    const BufferView b[4] = {a.refs, a.x_rot, a.ids, a.h};
    return dispatch(s, fitq_code_kernel(FitqKernel::MoeGateUpT2, code), a.d_ff / 128, a.rows * a.top_k, 256, b, 4,
                    &p, sizeof p);
}

Status FitqKernels::moe_down(MetalCommandStream& s, const FitqMoeDecodeArgs& a, FitqCode code) {
    if (fitq_code_info(code) == nullptr) return bad("moe_down: bad code");
    if (a.rows < 1 || a.rows > kMaxTokensPerStep || a.d_model % 128 || a.d_ff % 256 || a.d_ff > 2048) {
        return bad("moe_down: geometry (d_model % 128, d_ff % 256, d_ff <= 2048)");
    }
    FitqMoeParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.N = a.d_model;
    p.K = a.d_ff;
    p.ct = code_ct(code);
    const BufferView b[5] = {a.refs, a.h, a.ids, a.weights, a.y};
    return dispatch(s, fitq_code_kernel(FitqKernel::MoeDownT2, code), a.d_model / 128, a.rows * a.top_k, 256, b, 5,
                    &p, sizeof p);
}

Status FitqKernels::moe_combine(MetalCommandStream& s, const FitqMoeDecodeArgs& a) {
    FitqMoeParams p;
    p.R = a.rows;
    p.top_k = a.top_k;
    p.N = a.d_model;
    p.out_stride = a.out_stride ? a.out_stride : a.d_model;
    const BufferView b[3] = {a.y, a.ids, a.out};
    return dispatch(s, FitqKernel::MoeCombine, div_up(a.d_model, 256), a.rows, 256, b, 3, &p, sizeof p);
}

// ---------------------------------------------------------------- STRICT gathers
Status FitqKernels::gather(MetalCommandStream& s, const FitqGatherArgs& a) {
    if (a.dim == 0 || a.rows == 0) return bad("gather: geometry");
    FitqGatherParams p;
    p.tokens = a.rows;
    p.dim = a.dim;
    p.table_rows = uint32_t(a.u8_table.size / a.dim);
    p.copies = std::max(a.hc_streams, 1u);
    p.out_stride = p.copies * a.dim;
    const BufferView b[4] = {a.u8_table, a.scales, a.ids, a.out};
    return dispatch(s, FitqKernel::Int8RowGather, a.rows, 1, 256, b, 4, &p, sizeof p);
}

Status FitqKernels::ple_gather(MetalCommandStream& s, const FitqGatherArgs& a, uint32_t heads) {
    if (a.dim == 0 || a.rows == 0 || heads == 0) return bad("ple_gather: geometry");
    FitqGatherParams p;
    p.tokens = a.rows;
    p.dim = a.dim;
    p.table_rows = uint32_t(a.u8_table.size / a.dim);
    p.copies = heads;
    p.out_stride = heads * a.dim;
    const BufferView b[4] = {a.u8_table, a.scales, a.ids, a.out};
    return dispatch(s, FitqKernel::Int8RowPleGather, a.rows, heads, 128, b, 4, &p, sizeof p);
}

// ---------------------------------------------------------------- FAST rotations
Status FitqKernels::rot_in_prefill(MetalCommandStream& s, const FitqRotInArgs& a) {
    if (!rot_block_ok(a.rot_in) || a.cols == 0 || a.cols % a.rot_in || a.rows == 0) return bad("rot_in_prefill: geometry");
    FitqRotParams p;
    p.rows = a.rows;
    p.cols = a.cols;
    p.x_stride = a.x_stride ? a.x_stride : a.cols;
    p.out_stride = a.out_stride ? a.out_stride : a.cols;
    p.flags = a.sign_bits.valid() ? kFitqRotSigns : 0;
    const BufferView b[4] = {a.x, pick(a.sign_bits, a.x), a.x_bf16, a.row_sums};
    const FitqKernel k = static_cast<FitqKernel>(uint32_t(FitqKernel::RotInPrefill32) + rot_index(a.rot_in));
    return dispatch(s, k, div_up(a.rows, 8), 1, 256, b, 4, &p, sizeof p);
}

Status FitqKernels::rot_in_prefill_a8(MetalCommandStream& s, const FitqRotInArgs& a, const FitqA8Act& act) {
    if ((a.rot_in != 256 && a.rot_in != 2048) || a.cols % a.rot_in || a.rows == 0) {
        return bad("rot_in_prefill_a8: rot_in must be 256 | 2048");
    }
    FitqRotParams p;
    p.rows = a.rows;
    p.cols = a.cols;
    p.x_stride = a.x_stride ? a.x_stride : a.cols;
    p.out_stride = act.x_stride ? act.x_stride : a.cols;
    p.flags = a.sign_bits.valid() ? kFitqRotSigns : 0;
    const BufferView b[5] = {a.x, pick(a.sign_bits, a.x), act.q, act.s_x, act.qsum};
    return dispatch(s, a.rot_in == 256 ? FitqKernel::RotInPrefillA8_256 : FitqKernel::RotInPrefillA8_2048,
                    div_up(a.rows, 8), 1, 256, b, 5, &p, sizeof p);
}

// ---------------------------------------------------------------- FAST NAX GEMM
Status FitqKernels::gemm_nax(MetalCommandStream& s, const FitqGemmNaxArgs& a, bool out_f32, uint32_t x_stride,
                             uint32_t y_stride) {
    const FitqCodeInfo* ci = fitq_code_info(a.code);
    if (ci == nullptr) return bad("gemm_nax: code must be t2..t6 | plain8");
    if (a.rows == 0 || a.n == 0 || a.k == 0 || a.n % 16 || a.k % 16) return bad("gemm_nax: geometry");
    if (a.rot_out != 1 && a.rot_out != 128) return bad("gemm_nax: rot_out must be 1 | 128");
    if (a.rot_out == 128 && (a.n % 128 || !a.out_signs.valid())) return bad("gemm_nax: rot_out 128 geometry");
    const bool u8 = a.u8_direct && ci->plain && a.k % 128 == 0;
    if (a.u8_direct && !u8) return bad("gemm_nax: u8_direct needs plain8 and k % 128 == 0");
    if ((u8 || ci->delta_c() != 0.0) && !a.row_sums.valid()) return bad("gemm_nax: row_sums required");
    FitqNaxParams p;
    p.M = a.rows;
    p.N = a.n;
    p.K = a.k;
    p.x_stride = x_stride ? x_stride : a.k;
    p.y_stride = y_stride ? y_stride : a.n;
    p.rot_out = a.rot_out;
    p.flags = out_f32 ? 1u : 0u;
    p.unit = ci->plain ? 1.0f : a.unit;
    const BufferView b[6] = {a.streams, a.s_row, pick(a.out_signs, a.s_row), a.x_bf16, pick(a.row_sums, a.s_row), a.y};
    const FitqKernel k = u8 ? FitqKernel::GemmNaxPlain8U8Direct : fitq_code_kernel(FitqKernel::GemmNaxT2, a.code);
    return dispatch(s, k, div_up(a.n, kFitqNaxBN), div_up(a.rows, kFitqNaxBM), 128, b, 6, &p, sizeof p);
}

Status FitqKernels::gemm_nax_bm16(MetalCommandStream& s, const FitqGemmNaxArgs& a, bool out_f32, uint32_t x_stride,
                                  uint32_t y_stride) {
    const FitqCodeInfo* ci = fitq_code_info(a.code);
    if (ci == nullptr) return bad("gemm_nax_bm16: code must be t2..t6 | plain8");
    if (a.rows == 0 || a.n == 0 || a.k == 0 || a.n % 16 || a.k % 16) return bad("gemm_nax_bm16: geometry");
    if (a.rot_out != 1) return bad("gemm_nax_bm16: rot_out must be 1");
    if (ci->delta_c() != 0.0 && !a.row_sums.valid()) return bad("gemm_nax_bm16: row_sums required");
    FitqNaxParams p;
    p.M = a.rows;
    p.N = a.n;
    p.K = a.k;
    p.x_stride = x_stride ? x_stride : a.k;
    p.y_stride = y_stride ? y_stride : a.n;
    p.rot_out = a.rot_out;
    p.flags = out_f32 ? 1u : 0u;
    p.unit = ci->plain ? 1.0f : a.unit;
    const BufferView b[6] = {a.streams, a.s_row, pick(a.out_signs, a.s_row), a.x_bf16, pick(a.row_sums, a.s_row), a.y};
    const FitqKernel k = ci->plain ? FitqKernel::GemmNaxBm16Plain8 : fitq_code_kernel(FitqKernel::GemmNaxBm16T2, a.code);
    return dispatch(s, k, div_up(a.n, kFitqNaxBN64), div_up(a.rows, kFitqNaxBM16), 128, b, 6, &p, sizeof p);
}

Status FitqKernels::gemm_nax_a8(MetalCommandStream& s, const FitqGemmNaxA8Args& a) {
    const FitqCodeInfo* ci = fitq_code_info(a.w.code);
    if (ci == nullptr) return bad("gemm_nax_a8: code");
    if (a.rows == 0 || a.w.n % 16 || a.w.k % 256 || a.w.k == 0) return bad("gemm_nax_a8: k % 256 == 0 required");
    if (a.w.rot_out != 1 && a.w.rot_out != 128) return bad("gemm_nax_a8: rot_out");
    if (a.w.rot_out == 128 && (a.w.n % 128 || !a.w.out_signs.valid())) return bad("gemm_nax_a8: rot_out 128 geometry");
    FitqNaxParams p;
    p.M = a.rows;
    p.N = a.w.n;
    p.K = a.w.k;
    p.x_stride = a.act.x_stride ? a.act.x_stride : a.w.k;
    p.y_stride = a.y_stride ? a.y_stride : a.w.n;
    p.rot_out = a.w.rot_out;
    p.flags = a.out_f32 ? 1u : 0u;
    p.unit = ci->plain ? 1.0f : a.w.unit;
    const BufferView b[7] = {a.w.streams, a.w.s_row, pick(a.w.out_signs, a.w.s_row), a.act.q, a.act.s_x, a.act.qsum, a.y};
    return dispatch(s, fitq_code_kernel(FitqKernel::GemmNaxA8T2, a.w.code), div_up(a.w.n, kFitqNaxBN),
                    div_up(a.rows, kFitqNaxBM), 128, b, 7, &p, sizeof p);
}

// ---------------------------------------------------------------- routed linear
Status FitqKernels::linear(MetalCommandStream& s, const FitqLinearArgs& a) {
    const FitqCodeInfo* ci = fitq_code_info(a.w.code);
    if (ci == nullptr || a.rows == 0) return bad("linear: code / rows");
    const uint32_t M = a.rows, K = a.w.k, N = a.w.n;
    if (a.workspace.size < fitq_linear_workspace_bytes(M, K, N, a.split_k)) return bad("linear: workspace too small");
    const LinearWs w = carve_linear(a.workspace, M, K, N, a.split_k);
    const uint32_t xs = a.x_stride ? a.x_stride : K;
    const uint32_t ys = a.y_stride ? a.y_stride : N;
    const uint32_t esz = a.out_f32 ? 4 : 2;
    FitqRotInArgs r;
    r.x = a.x;
    r.sign_bits = a.sign_in;
    r.rows = M;
    r.cols = K;
    r.rot_in = a.rot_in;
    r.x_stride = xs;
    r.out_stride = K;
    if (M < kFitqNaxMinRows || !opts_.nax) {
        r.x_rot = w.x_rot;
        Status st = rot_in(s, r);
        if (!st.ok()) return st;
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        for (uint32_t t0 = 0; t0 < M; t0 += kMaxTokensPerStep) {
            const uint32_t R = std::min(kMaxTokensPerStep, M - t0);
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
            g.split_k = a.split_k;
            g.x_stride = K;
            g.y_stride = ys;
            g.unit = a.w.unit;
            g.out_f32 = a.out_f32;
            st = gemv(s, g);
            if (!st.ok()) return st;
            if (a.split_k > 1) s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        return Status::Ok();
    }
    if (opts_.a8_prefill && M >= kFitqA8MinRows && K % kFitqA8Block == 0 && (a.rot_in == 256 || a.rot_in == 2048)) {
        FitqA8Act act;
        act.q = w.q;
        act.s_x = w.s_x;
        act.qsum = w.qsum;
        act.x_stride = K;
        Status st = rot_in_prefill_a8(s, r, act);
        if (!st.ok()) return st;
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        FitqGemmNaxA8Args g;
        g.w = a.w;
        g.act = act;
        g.y = a.y;
        g.rows = M;
        g.y_stride = ys;
        g.out_f32 = a.out_f32;
        return gemm_nax_a8(s, g);
    }
    r.x_bf16 = w.x_bf16;
    r.row_sums = w.row_sums;
    Status st = rot_in_prefill(s, r);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    FitqGemmNaxArgs g;
    g.code = a.w.code;
    g.streams = a.w.streams;
    g.s_row = a.w.s_row;
    g.out_signs = a.w.out_signs;
    g.x_bf16 = w.x_bf16;
    g.row_sums = w.row_sums;
    g.y = a.y;
    g.rows = M;
    g.n = N;
    g.k = K;
    g.rot_out = a.w.rot_out;
    g.unit = a.w.unit;
    g.u8_direct = ci->plain && opts_.u8direct && K % 128 == 0;
    // Silicon-measured (Phase H, barriered single-dispatch ABBA): the BM=16 x BN=64 tile beats the BM=64 tile on
    // every measured shape up to M = 64 (1.3x - 2.9x at M = 64, incl. [10240->2048] and [2048->6144]).
    if (opts_.opt && opts_.bm16 && a.w.rot_out == 1 && !ci->plain && M <= 64) {
        g.u8_direct = false;
        return gemm_nax_bm16(s, g, a.out_f32, K, ys);
    }
    return gemm_nax(s, g, a.out_f32, K, ys);
}

// ---------------------------------------------------------------- routed MoE
Status FitqKernels::moe_decode_chunk(MetalCommandStream& s, const FitqMoeRoutedArgs& a, uint32_t t0, uint32_t rows,
                                     uint32_t ct_mask_gu, uint32_t ct_mask_dn) {
    const MoeWs w = carve_moe(a.workspace, a.tokens, a.top_k, a.d_model, a.d_ff, a.n_experts);
    const uint64_t pr0 = uint64_t(t0) * a.top_k;
    const uint64_t P = uint64_t(rows) * a.top_k;
    FitqMoeDecodeArgs d;
    d.x_rot = w.x_rot.slice(uint64_t(t0) * a.d_model * 4, uint64_t(rows) * a.d_model * 4);
    d.h = w.h.slice(pr0 * a.d_ff * 2, P * a.d_ff * 2);
    d.ids = a.ids.slice(pr0 * 4, P * 4);
    d.weights = a.weights.slice(pr0 * 2, P * 2);
    d.y = w.y.slice(pr0 * a.d_model * 2, P * a.d_model * 2);
    const uint32_t os = a.out_stride ? a.out_stride : a.d_model;
    d.out = a.out.slice(uint64_t(t0) * os * 2, uint64_t(rows) * os * 2);
    d.rows = rows;
    d.top_k = a.top_k;
    d.d_model = a.d_model;
    d.d_ff = a.d_ff;
    d.x_stride = a.d_model;
    d.out_stride = os;
    d.act = a.act;
    d.refs = a.gate_up_refs;
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (!(ct_mask_gu & (1u << ct))) continue;
        const Status st = moe_gate_up(s, d, ct_code(ct));
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    d.refs = a.down_refs;
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (!(ct_mask_dn & (1u << ct))) continue;
        const Status st = moe_down(s, d, ct_code(ct));
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    return moe_combine(s, d);
}

Status FitqKernels::moe(MetalCommandStream& s, const FitqMoeRoutedArgs& a) {
    if (a.tokens == 0 || a.top_k == 0 || a.n_experts == 0) return bad("moe: geometry");
    if (a.workspace.size < fitq_moe_workspace_bytes(a.tokens, a.top_k, a.d_model, a.d_ff, a.n_experts)) {
        return bad("moe: workspace");
    }
    const bool have_host = a.host_gate_up != nullptr && a.host_down != nullptr;
    if (a.tokens >= kFitqNaxMinRows && opts_.nax && have_host && a.host_ids != nullptr) return moe_nax(s, a);
    uint32_t mgu = 0xFFu, mdn = 0xFFu;
    if (have_host) {
        mgu = mdn = 0;
        for (uint32_t e = 0; e < a.n_experts; ++e) {
            mgu |= 1u << (a.host_gate_up[e].ct & 7u);
            mdn |= 1u << (a.host_down[e].ct & 7u);
        }
    }
    const MoeWs w = carve_moe(a.workspace, a.tokens, a.top_k, a.d_model, a.d_ff, a.n_experts);
    FitqRotInArgs r;
    r.x = a.x;
    r.sign_bits = a.sign_gu;
    r.x_rot = w.x_rot;
    r.rows = a.tokens;
    r.cols = a.d_model;
    r.rot_in = a.rot_gu;
    r.x_stride = a.x_stride ? a.x_stride : a.d_model;
    r.out_stride = a.d_model;
    Status st = rot_in(s, r);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    for (uint32_t t0 = 0; t0 < a.tokens; t0 += kMaxTokensPerStep) {
        st = moe_decode_chunk(s, a, t0, std::min(kMaxTokensPerStep, a.tokens - t0), mgu, mdn);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

Status FitqKernels::moe_nax(MetalCommandStream& s, const FitqMoeRoutedArgs& a) {
    const MoeWs w = carve_moe(a.workspace, a.tokens, a.top_k, a.d_model, a.d_ff, a.n_experts);
    if (w.sorted.host_ptr == nullptr || w.tiles_gu.host_ptr == nullptr) return bad("moe_nax: workspace must be host-visible");
    if (a.d_ff % 256 || a.d_model % 128) return bad("moe_nax: geometry");
    FitqMoePlan plan;
    fitq_build_moe_plan(a.host_ids, a.tokens, a.top_k, a.host_gate_up, a.host_down, a.n_experts,
                        static_cast<uint32_t*>(w.sorted.host_ptr), static_cast<uint32_t*>(w.row_expert.host_ptr),
                        static_cast<uint32_t*>(w.inv.host_ptr), static_cast<FitqMoeTile*>(w.tiles_gu.host_ptr),
                        static_cast<FitqMoeTile*>(w.tiles_dn.host_ptr), &plan);
    FitqRotInArgs r;
    r.x = a.x;
    r.sign_bits = a.sign_gu;
    r.x_bf16 = w.x_bf16;
    r.row_sums = w.row_sums;
    r.rows = a.tokens;
    r.cols = a.d_model;
    r.rot_in = a.rot_gu;
    r.x_stride = a.x_stride ? a.x_stride : a.d_model;
    r.out_stride = a.d_model;
    Status st = rot_in_prefill(s, r);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    FitqMoeNaxParams p;
    p.n_assign = plan.n_assign;
    p.top_k = a.top_k;
    p.K = a.d_model;
    p.N = a.d_ff;
    p.x_stride = a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    p.tokens = a.tokens;
    p.out_stride = a.out_stride ? a.out_stride : a.d_model;
    {
        const BufferView b[5] = {w.x_bf16, w.row_sums, w.sorted, w.xs, w.xs_sum};
        st = dispatch(s, FitqKernel::MoePrefillGather, plan.n_assign, 1, 128, b, 5, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (plan.n_tiles_gu[ct] == 0) continue;
        p.ct = ct;
        const BufferView b[5] = {a.gate_up_refs, w.xs, w.xs_sum,
                                 w.tiles_gu.slice(uint64_t(plan.off_gu[ct]) * sizeof(FitqMoeTile),
                                                  uint64_t(plan.n_tiles_gu[ct]) * sizeof(FitqMoeTile)),
                                 w.h};
        st = dispatch(s, static_cast<FitqKernel>(uint32_t(FitqKernel::MoePrefillGateUpT2) + ct), plan.n_tiles_gu[ct],
                      a.d_ff / kFitqNaxBN, 128, b, 5, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    p.K = a.d_ff;
    p.N = a.d_model;
    {
        const BufferView b[5] = {a.down_refs, w.h, w.row_expert, w.hs, w.hs_sum};
        st = dispatch(s, FitqKernel::MoePrefillRotDown, div_up(plan.n_assign, 8), 1, 256, b, 5, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (plan.n_tiles_dn[ct] == 0) continue;
        p.ct = ct;
        const BufferView b[7] = {a.down_refs, w.hs, w.hs_sum,
                                 w.tiles_dn.slice(uint64_t(plan.off_dn[ct]) * sizeof(FitqMoeTile),
                                                  uint64_t(plan.n_tiles_dn[ct]) * sizeof(FitqMoeTile)),
                                 w.sorted, a.weights, w.y};
        st = dispatch(s, static_cast<FitqKernel>(uint32_t(FitqKernel::MoePrefillDownT2) + ct), plan.n_tiles_dn[ct],
                      a.d_model / kFitqNaxBN, 128, b, 7, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    const BufferView b[3] = {w.y, w.inv, a.out};
    return dispatch(s, FitqKernel::MoePrefillCombine, div_up(a.d_model, 256), a.tokens, 256, b, 3, &p, sizeof p);
}

Status FitqKernels::moe_nax_gpu(MetalCommandStream& s, const FitqMoeNaxGpuArgs& a, BufferView* out_y_sorted,
                                BufferView* out_inv) {
    if (a.tokens == 0 || a.top_k == 0 || a.n_experts == 0 || a.n_experts > 1024u) {
        return bad("moe_nax_gpu: tokens/top_k/n_experts out of range");
    }
    if (a.d_ff == 0 || a.d_model == 0 || a.d_ff % 256u || a.d_model % 128u || !rot_block_ok(a.rot_gu) ||
        a.d_model % a.rot_gu) {
        return bad("moe_nax_gpu: geometry");
    }
    if (a.workspace.size < fitq_moe_workspace_bytes(a.tokens, a.top_k, a.d_model, a.d_ff, a.n_experts)) {
        return bad("moe_nax_gpu: workspace too small");
    }
    const MoeWs w = carve_moe(a.workspace, a.tokens, a.top_k, a.d_model, a.d_ff, a.n_experts);
    const uint32_t A = a.tokens * a.top_k;
    auto disp_ind = [&](FitqKernel k, uint64_t ind_addr, uint32_t threads, const BufferView* bufs, uint32_t nbufs,
                        const void* params, uint32_t param_bytes) -> Status {
        MetalPipeline mp;
        const Status st = pipeline(k, &mp);
        if (!st.ok()) return st;
        for (uint32_t i = 0; i < nbufs; ++i) {
            if (!bufs[i].valid()) return bad(std::string(fitq_kernel_name(k)) + ": buffer " + std::to_string(i) + " invalid");
        }
        s.dispatch_threadgroups_indirect(mp, ind_addr, threads, 1, 1, bufs, nbufs, params, param_bytes, 0);
        return Status::Ok();
    };

    FitqMoeNaxParams p;
    p.n_assign = A;
    p.top_k = a.top_k;
    p.N = a.d_ff;
    p.K = a.d_model;
    p.x_stride = a.d_model;
    p.act = static_cast<uint32_t>(a.act);
    p.tokens = a.tokens;
    p.out_stride = a.out_stride ? a.out_stride : a.d_model;
    p.n_experts = a.n_experts;
    p.max_tiles = A;
    p.grid_y_gu = a.d_ff / kFitqNaxBN;
    p.grid_y_dn = a.d_model / kFitqNaxBN;

    FitqRotInArgs r;
    r.x = a.x;
    r.sign_bits = a.sign_gu;
    r.x_bf16 = w.x_bf16;
    r.row_sums = w.row_sums;
    r.rows = a.tokens;
    r.cols = a.d_model;
    r.rot_in = a.rot_gu;
    r.x_stride = a.x_stride ? a.x_stride : a.d_model;
    r.out_stride = a.d_model;
    Status st = rot_in_prefill(s, r);
    if (!st.ok()) return st;
    {
        const BufferView sb[12] = {a.ids,         a.gate_up_refs, a.down_refs, w.offsets, w.counts, w.tiles_gu_gpu,
                                   w.tiles_dn_gpu, w.indirect_gu, w.indirect_dn, w.inv,     w.sorted, w.row_expert};
        st = dispatch(s, FitqKernel::MoePrefillScan, 1, 1, 1024, sb, 12, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    {
        const BufferView bb[6] = {a.ids, w.offsets, w.counts, w.sorted, w.row_expert, w.inv};
        st = dispatch(s, FitqKernel::MoePrefillBucket, a.n_experts, 1, 256, bb, 6, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    {
        const BufferView gb[5] = {w.x_bf16, w.row_sums, w.sorted, w.xs, w.xs_sum};
        st = dispatch(s, FitqKernel::MoePrefillGather, A, 1, 128, gb, 5, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (!(a.ct_mask_gu & (1u << ct))) continue;
        p.ct = ct;
        const BufferView tb[5] = {
            a.gate_up_refs, w.xs, w.xs_sum,
            w.tiles_gu_gpu.slice(uint64_t(ct) * A * sizeof(FitqMoeTile), uint64_t(A) * sizeof(FitqMoeTile)), w.h};
        st = disp_ind(static_cast<FitqKernel>(uint32_t(FitqKernel::MoePrefillGateUpT2) + ct),
                      w.indirect_gu.gpu_addr + uint64_t(ct) * 12u, 128, tb, 5, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    p.K = a.d_ff;
    p.N = a.d_model;
    {
        const BufferView rb[5] = {a.down_refs, w.h, w.row_expert, w.hs, w.hs_sum};
        st = dispatch(s, FitqKernel::MoePrefillRotDown, div_up(A, 8), 1, 256, rb, 5, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    for (uint32_t ct = 0; ct < 8; ++ct) {
        if (!(a.ct_mask_dn & (1u << ct))) continue;
        p.ct = ct;
        const BufferView db[7] = {
            a.down_refs, w.hs, w.hs_sum,
            w.tiles_dn_gpu.slice(uint64_t(ct) * A * sizeof(FitqMoeTile), uint64_t(A) * sizeof(FitqMoeTile)),
            w.sorted,    a.weights, w.y};
        st = disp_ind(static_cast<FitqKernel>(uint32_t(FitqKernel::MoePrefillDownT2) + ct),
                      w.indirect_dn.gpu_addr + uint64_t(ct) * 12u, 128, db, 7, &p, sizeof p);
        if (!st.ok()) return st;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    if (out_y_sorted != nullptr) *out_y_sorted = w.y;
    if (out_inv != nullptr) *out_inv = w.inv;
    if (a.skip_combine) return Status::Ok();
    const BufferView cb[3] = {w.y, w.inv, a.out};
    return dispatch(s, FitqKernel::MoePrefillCombine, div_up(a.d_model, 256), a.tokens, 256, cb, 3, &p, sizeof p);
}

// ---------------------------------------------------------------- NAX probe
Status FitqKernels::nax_probe(MetalCommandStream& s, FitqProbeFamily fam, const BufferView& a, const BufferView& b,
                              const BufferView& c, uint32_t m, uint32_t n, uint32_t k) {
    if (m == 0 || n == 0 || k == 0) return bad("nax_probe: geometry");
    FitqProbeParams p;
    p.M = m;
    p.N = n;
    p.K = k;
    const BufferView bufs[3] = {a, b, c};
    const FitqKernel kk = static_cast<FitqKernel>(uint32_t(FitqKernel::ProbeBfI8) + static_cast<uint32_t>(fam));
    return dispatch(s, kk, div_up(n, 64), div_up(m, 64), 128, bufs, 3, &p, sizeof p);
}

}  // namespace dynamo

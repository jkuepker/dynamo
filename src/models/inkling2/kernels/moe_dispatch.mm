// src/kernels/moe_dispatch.mm — Module 2 (`kernels-moe-gemm`) Metal 4 Kernel Dispatcher
//
// Wires all MoE, Dense GEMV/NAX GEMM, P12, Per-Row FP8, NVFP4, and exact FP8 HeadScreen
// pipelines declared in `src/kernels/moe_dispatch.hpp` against `include/dynamo/metal_ctx.hpp`.

#include "moe_dispatch.hpp"

#include <algorithm>
#include <cstring>

namespace dynamo::inkling2 {

namespace {

// Host-side mirrors of shader parameter structs (exact byte-for-byte ABI match).
struct MoeBuildUnionParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t grid_y_w13;
    uint32_t grid_y_w2;
    uint32_t pad[3];
};

struct MoeGroupParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t tile_m;
    uint32_t grid_x_gu;
    uint32_t grid_x_dn;
    uint32_t max_tiles;
    uint32_t gx_swizzle;
};

struct MoeSplitPrepParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t tile_m;
    uint32_t grid_x_gu;
    uint32_t grid_x_dn;
    uint32_t max_tiles_each;
    uint32_t gx_swizzle;
    uint32_t reg_cut;
    uint32_t hidden_size;
    uint32_t rows_per_tg;
    uint32_t flags;
};
static_assert(sizeof(MoeSplitPrepParams) == 48);

struct MoeSimtParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t pos0;
    uint32_t ring_rows;
    uint32_t num_blocks;
    uint32_t flags;
    float    outer_denom;
    float    gate_cap;
    float    up_cap;
    uint32_t tree_parent[4];
};
static_assert(sizeof(MoeSimtParams) == 64);

struct MoeNaxParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t flags;
    float    outer_denom;
    float    gate_cap;
    float    up_cap;
    uint32_t max_tiles;
    uint32_t pad[2];
};

struct MxMoeSimtParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t pos0;
    uint32_t ring_rows;
    uint32_t num_blocks;
    uint32_t flags;
    float    gate_cap;
    float    up_cap;
    uint32_t pad;
    uint32_t tree_parent[4];
};
static_assert(sizeof(MxMoeSimtParams) == 64);

struct MxMoeNaxParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t flags;
    float    gate_cap;
    float    up_cap;
    uint32_t max_tiles;
    uint32_t pad[3];
};

struct Exl3HadInParams {
    uint32_t num_rows;
    uint32_t hidden_size;
    uint32_t pad[2];
};
static_assert(sizeof(Exl3HadInParams) == 16);

struct Exl3PrepGroupHadParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t tile_m;
    uint32_t grid_x_gu;
    uint32_t grid_x_dn;
    uint32_t max_tiles;
    uint32_t gx_swizzle;
    uint32_t hidden_size;
    uint32_t pad[3];
};
static_assert(sizeof(Exl3PrepGroupHadParams) == 48);

struct Exl3SimtParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t pos0;
    uint32_t ring_rows;
    uint32_t num_blocks;
    uint32_t flags;
    float    outer_denom;
    float    gate_cap;
    float    up_cap;
    uint32_t tree_parent[4];
};
static_assert(sizeof(Exl3SimtParams) == 64);

struct Exl3NaxParams {
    uint32_t num_rows;
    uint32_t num_experts;
    uint32_t topk;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t max_tiles;
    float    gate_cap;
    float    up_cap;
    uint32_t gx_swz;
    uint32_t pad[3];
};
static_assert(sizeof(Exl3NaxParams) == 48);

struct DenseGemvParams {
    uint32_t num_rows;
    uint32_t out_rows;
    uint32_t in_cols;
    uint32_t flags;
    uint32_t cand_cap;
    float    outer_denom;
    uint32_t pad[2];
};

struct InProjParams {
    uint32_t num_rows;
    uint32_t in_cols;
    uint32_t total_out_rows;
    uint32_t flags;
    float    outer_denom;
    uint32_t pad[3];
};

struct NaxGemmParams {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t swz_log;
    uint32_t flags;
    float    outer_denom;
    uint32_t pad[2];
};

struct NaxInProjParams {
    uint32_t m;
    uint32_t k;
    uint32_t total_out_rows;
    uint32_t flags;
    float    outer_denom;
    uint32_t pad[3];
};

struct ScreenGemvParams {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t flags;
    uint32_t pad;
};

struct HeadScreenParams {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t cand_cap;
    uint32_t flags;
};

inline bool is_aligned16(const BufferView& v) noexcept {
    if (!v.valid()) return true;
    if (v.gpu_addr != 0) return (v.gpu_addr & 15ULL) == 0ULL;
    return (v.offset & 15ULL) == 0ULL;
}

inline BufferView or_dummy(const BufferView& v, const BufferView& dummy) noexcept {
    return v.valid() ? v : dummy;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline bool is_nvfp4(QuantKind q) noexcept {
    return q == QuantKind::NVFP4_G16 || q == QuantKind::NVFP4_AWQ_GPTQ;
}

inline bool is_exl3(QuantKind q) noexcept {
    return q == QuantKind::EXL3_MCG_K2 || q == QuantKind::EXL3_MCG_K3;
}

} // namespace

Status MoeDispatcher::init(MetalDevice& device) {
    auto req = [&](std::string_view name, MetalPipeline* out) -> Status {
        return device.get_pipeline(name, out);
    };

#define TRY_PIPE(fn, member) do { Status st = req((fn), &(member)); if (!st.ok()) return st; } while (0)

    TRY_PIPE("ink_moe_build_union",           p_moe_build_union_);
    TRY_PIPE("ink_moe_build_union32",         p_moe_build_union32_);
    TRY_PIPE("ink_moe_build_union64",         p_moe_build_union64_);
    TRY_PIPE("ink_moe_split_union_w4",        p_moe_split_union_w4_);
    TRY_PIPE("ink_moe_group_pairs",           p_moe_group_pairs_);
    TRY_PIPE("ink_moe_gather_x_sorted",       p_moe_gather_x_sorted_);
    TRY_PIPE("ink_moe_gather_x_sorted_f16",   p_moe_gather_x_sorted_f16_);
    TRY_PIPE("ink_moe_gather_tail",           p_moe_gather_tail_);
    TRY_PIPE("ink_moe_combine_prefill",       p_moe_combine_prefill_);
    TRY_PIPE("ink_moe_combine_prefill_v015",  p_moe_combine_prefill_v015_);

    TRY_PIPE("nv_moe_w13_situ_r1",            p_nv_w13_r1_);
    TRY_PIPE("nv_moe_w13_situ_r1_ztg128",     p_nv_w13_r1_ztg128_);
    TRY_PIPE("nv_moe_w2_r1",                  p_nv_w2_r1_);
    TRY_PIPE("nv_moe_w2_r1_ztg",              p_nv_w2_r1_ztg_);
    TRY_PIPE("nv_moe_w13_situ_r1_v013_p1",    p_nv_w13_r1_v013_p1_);
    TRY_PIPE("nv_moe_w2_r1_v013",             p_nv_w2_r1_v013_);
    TRY_PIPE("nv_moe_w13_situ_union_v013_r4", p_nv_w13_union_v013_r4_);
    TRY_PIPE("nv_moe_w2_union_v013_r4",       p_nv_w2_union_v013_r4_);
    TRY_PIPE("nv_moe_w13_r1_v014_h4lut",        p_nv_w13_r1_v014_h4lut_);
    TRY_PIPE("nv_moe_w2_r1_v014_h4lut",         p_nv_w2_r1_v014_h4lut_);
    TRY_PIPE("nv_moe_w13_union_v014_h4lut_r4",  p_nv_w13_union_v014_h4lut_r4_);
    TRY_PIPE("nv_moe_w2_union_v014_h4lut_r4",   p_nv_w2_union_v014_h4lut_r4_);
    TRY_PIPE("nv_moe_w13_union_v015_h4lut_r6",  p_nv_w13_union_v015_h4lut_r6_);
    TRY_PIPE("nv_moe_w2_union_v015_h4lut_r6",   p_nv_w2_union_v015_h4lut_r6_);
    TRY_PIPE("nv_moe_w13_situ_union_r4",         p_nv_w13_union_r4_);
    TRY_PIPE("nv_moe_w13_situ_union_r8",         p_nv_w13_union_r8_);
    TRY_PIPE("nv_moe_w13_situ_union",            p_nv_w13_union_);
    TRY_PIPE("nv_moe_w2_union_r4",               p_nv_w2_union_r4_);
    TRY_PIPE("nv_moe_w2_union_r8",               p_nv_w2_union_r8_);
    TRY_PIPE("nv_moe_w2_union",                  p_nv_w2_union_);
    TRY_PIPE("nv_moe_w13_situ_union_ztg_r4",     p_nv_w13_union_ztg_r4_);
    TRY_PIPE("nv_moe_w13_situ_union_ztg_r8",     p_nv_w13_union_ztg_r8_);
    TRY_PIPE("nv_moe_w2_union_ztg_r4",           p_nv_w2_union_ztg_r4_);
    TRY_PIPE("nv_moe_w2_union_ztg_r8",           p_nv_w2_union_ztg_r8_);
    TRY_PIPE("nv_moe_w13_situ_union_v012_r4",    p_nv_w13_union_v012_r4_);
    TRY_PIPE("nv_moe_w13_situ_union_v012_r8",    p_nv_w13_union_v012_r8_);
    TRY_PIPE("nv_moe_w2_union_v012_r4",          p_nv_w2_union_v012_r4_);
    TRY_PIPE("nv_moe_w2_union_v012_r8",          p_nv_w2_union_v012_r8_);
    TRY_PIPE("nv_moe_w13_situ_union32_r4",    p_nv_w13_union32_r4_);
    TRY_PIPE("nv_moe_w13_situ_union32_r8",    p_nv_w13_union32_r8_);
    TRY_PIPE("nv_moe_w2_union32_r4",          p_nv_w2_union32_r4_);
    TRY_PIPE("nv_moe_w2_union32_r8",          p_nv_w2_union32_r8_);
    TRY_PIPE("nv_moe_w13_situ_union64_r4",    p_nv_w13_union64_r4_);
    TRY_PIPE("nv_moe_w13_situ_union64_r8",    p_nv_w13_union64_r8_);
    TRY_PIPE("nv_moe_w2_union64_r4",          p_nv_w2_union64_r4_);
    TRY_PIPE("nv_moe_w2_union64_r8",          p_nv_w2_union64_r8_);
    TRY_PIPE("nv_moe_w2_tail_mr",             p_nv_w2_tail_mr_);
    TRY_PIPE("nv_moe_nax_gu_m16_n64_k32",     p_nv_nax_gu_16_);
    TRY_PIPE("nv_moe_nax_dn_m16_n64_k32",     p_nv_nax_dn_16_);
    TRY_PIPE("nv_moe_nax_gu_m32_n64_k32",     p_nv_nax_gu_);
    TRY_PIPE("nv_moe_nax_dn_m32_n64_k32",     p_nv_nax_dn_);
    TRY_PIPE("nv_moe_nax_gu_m64_n64_k32",     p_nv_nax_gu_64_);
    TRY_PIPE("nv_moe_nax_dn_m64_n64_k32",     p_nv_nax_dn_64_);

    TRY_PIPE("mx_moe_w13_situ_r1",            p_mx_w13_r1_);
    TRY_PIPE("mx_moe_w2_r1",                  p_mx_w2_r1_);
    TRY_PIPE("mx_moe_w13_situ_union_r4",      p_mx_w13_union_r4_);
    TRY_PIPE("mx_moe_w13_situ_union_r8",      p_mx_w13_union_r8_);
    TRY_PIPE("mx_moe_w13_situ_union",         p_mx_w13_union_);
    TRY_PIPE("mx_moe_w2_union_r4",            p_mx_w2_union_r4_);
    TRY_PIPE("mx_moe_w2_union_r8",            p_mx_w2_union_r8_);
    TRY_PIPE("mx_moe_w2_union",               p_mx_w2_union_);
    TRY_PIPE("mx_moe_w13_situ_union32_r4",    p_mx_w13_union32_r4_);
    TRY_PIPE("mx_moe_w13_situ_union32_r8",    p_mx_w13_union32_r8_);
    TRY_PIPE("mx_moe_w2_union32_r4",          p_mx_w2_union32_r4_);
    TRY_PIPE("mx_moe_w2_union32_r8",          p_mx_w2_union32_r8_);
    TRY_PIPE("mx_moe_w13_situ_union_opt_r4",   p_mx_w13_union_opt_r4_);
    TRY_PIPE("mx_moe_w2_union_opt_r4",         p_mx_w2_union_opt_r4_);
    TRY_PIPE("mx_moe_w13_situ_union32_opt_r4", p_mx_w13_union32_opt_r4_);
    TRY_PIPE("mx_moe_w2_union32_opt_r4",       p_mx_w2_union32_opt_r4_);
    TRY_PIPE("mx_moe_w13_situ_union64_r4",    p_mx_w13_union64_r4_);
    TRY_PIPE("mx_moe_w13_situ_union64_r8",    p_mx_w13_union64_r8_);
    TRY_PIPE("mx_moe_w2_union64_r4",          p_mx_w2_union64_r4_);
    TRY_PIPE("mx_moe_w2_union64_r8",          p_mx_w2_union64_r8_);
    TRY_PIPE("mx_moe_w2_tail_mr",             p_mx_w2_tail_mr_);
    TRY_PIPE("mx_moe_nax_gu_m16_n64_k32",     p_mx_nax_gu_16_);
    TRY_PIPE("mx_moe_nax_dn_m16_n64_k32",     p_mx_nax_dn_16_);
    TRY_PIPE("mx_moe_nax_gu_m32_n64_k32",     p_mx_nax_gu_);
    TRY_PIPE("mx_moe_nax_dn_m32_n64_k32",     p_mx_nax_dn_);
    TRY_PIPE("mx_moe_nax_gu_m64_n64_k32",     p_mx_nax_gu_64_);
    TRY_PIPE("mx_moe_nax_dn_m64_n64_k32",     p_mx_nax_dn_64_);
    TRY_PIPE("mx_moe_nax_gu_f16_m32",         p_mx_nax_gu_f16_32_);
    TRY_PIPE("mx_moe_nax_gu_f16_m64",         p_mx_nax_gu_f16_64_);
    TRY_PIPE("mx_moe_nax_dn_f16_m32",         p_mx_nax_dn_f16_32_);
    TRY_PIPE("mx_moe_nax_dn_f16_m64",         p_mx_nax_dn_f16_64_);

    TRY_PIPE("exl3_had128_in_dual",           p_exl3_had128_in_dual_);
    TRY_PIPE("exl3_had128_in_dual_vec",       p_exl3_had128_in_dual_vec_);
    TRY_PIPE("exl3_had128_in_dual_fast",      p_exl3_had128_in_dual_fast_);
    TRY_PIPE("exl3_prep_had128_union",        p_exl3_prep_had128_union_);
    TRY_PIPE("exl3_prep_group_had128_fast",   p_exl3_prep_group_had128_fast_);
    TRY_PIPE("exl3_moe_w13_r1_k2",            p_exl3_w13_r1_k2_);
    TRY_PIPE("exl3_moe_w13_r1_k3",            p_exl3_w13_r1_k3_);
    TRY_PIPE("exl3_moe_w13_r1_k2_fhad",       p_exl3_w13_r1_k2_fhad_);
    TRY_PIPE("exl3_moe_w13_r1_k3_fhad",       p_exl3_w13_r1_k3_fhad_);
    TRY_PIPE("exl3_moe_w2_r1_k2",             p_exl3_w2_r1_k2_);
    TRY_PIPE("exl3_moe_w2_r1_k3",             p_exl3_w2_r1_k3_);
    TRY_PIPE("exl3_moe_w13_union_ind_k2",     p_exl3_w13_union_ind_k2_);
    TRY_PIPE("exl3_moe_w13_union_ind_k3",     p_exl3_w13_union_ind_k3_);
    TRY_PIPE("exl3_moe_w2_union_ind_k2",      p_exl3_w2_union_ind_k2_);
    TRY_PIPE("exl3_moe_w2_union_ind_k3",      p_exl3_w2_union_ind_k3_);
    TRY_PIPE("exl3_moe_w13_union_k2_r4",      p_exl3_w13_union_k2_r4_);
    TRY_PIPE("exl3_moe_w13_union_k2_r8",      p_exl3_w13_union_k2_r8_);
    TRY_PIPE("exl3_moe_w13_union_k3_r4",      p_exl3_w13_union_k3_r4_);
    TRY_PIPE("exl3_moe_w13_union_k3_r8",      p_exl3_w13_union_k3_r8_);
    TRY_PIPE("exl3_moe_w2_union_k2_r4",       p_exl3_w2_union_k2_r4_);
    TRY_PIPE("exl3_moe_w2_union_k2_r8",       p_exl3_w2_union_k2_r8_);
    TRY_PIPE("exl3_moe_w2_union_k3_r4",       p_exl3_w2_union_k3_r4_);
    TRY_PIPE("exl3_moe_w2_union_k3_r8",       p_exl3_w2_union_k3_r8_);
    TRY_PIPE("exl3_moe_w13_union_8sg_k2_r4",   p_exl3_w13_union_8sg_k2_r4_);
    TRY_PIPE("exl3_moe_w13_union_8sg_k3_r4",   p_exl3_w13_union_8sg_k3_r4_);
    TRY_PIPE("exl3_moe_w13_union32_8sg_k2_r4", p_exl3_w13_union32_8sg_k2_r4_);
    TRY_PIPE("exl3_moe_w13_union32_8sg_k3_r4", p_exl3_w13_union32_8sg_k3_r4_);
    TRY_PIPE("exl3_moe_w13_union64_8sg_k2_r4", p_exl3_w13_union64_8sg_k2_r4_);
    TRY_PIPE("exl3_moe_w13_union64_8sg_k3_r4", p_exl3_w13_union64_8sg_k3_r4_);
    TRY_PIPE("exl3_moe_w2_union_opt_k2_r4",    p_exl3_w2_union_opt_k2_r4_);
    TRY_PIPE("exl3_moe_w2_union_opt_k3_r4",    p_exl3_w2_union_opt_k3_r4_);
    TRY_PIPE("exl3_moe_w2_union32_opt_k2_r4",  p_exl3_w2_union32_opt_k2_r4_);
    TRY_PIPE("exl3_moe_w2_union32_opt_k3_r4",  p_exl3_w2_union32_opt_k3_r4_);
    TRY_PIPE("exl3_moe_w2_union64_opt_k2_r4",  p_exl3_w2_union64_opt_k2_r4_);
    TRY_PIPE("exl3_moe_w2_union64_opt_k3_r4",  p_exl3_w2_union64_opt_k3_r4_);
    TRY_PIPE("exl3_moe_w13_union32_k2_r4",    p_exl3_w13_union32_k2_r4_);
    TRY_PIPE("exl3_moe_w13_union32_k2_r8",    p_exl3_w13_union32_k2_r8_);
    TRY_PIPE("exl3_moe_w13_union32_k3_r4",    p_exl3_w13_union32_k3_r4_);
    TRY_PIPE("exl3_moe_w13_union32_k3_r8",    p_exl3_w13_union32_k3_r8_);
    TRY_PIPE("exl3_moe_w2_union32_k2_r4",     p_exl3_w2_union32_k2_r4_);
    TRY_PIPE("exl3_moe_w2_union32_k2_r8",     p_exl3_w2_union32_k2_r8_);
    TRY_PIPE("exl3_moe_w2_union32_k3_r4",     p_exl3_w2_union32_k3_r4_);
    TRY_PIPE("exl3_moe_w2_union32_k3_r8",     p_exl3_w2_union32_k3_r8_);
    TRY_PIPE("exl3_moe_w13_union64_k2_r4",    p_exl3_w13_union64_k2_r4_);
    TRY_PIPE("exl3_moe_w13_union64_k2_r8",    p_exl3_w13_union64_k2_r8_);
    TRY_PIPE("exl3_moe_w13_union64_k3_r4",    p_exl3_w13_union64_k3_r4_);
    TRY_PIPE("exl3_moe_w13_union64_k3_r8",    p_exl3_w13_union64_k3_r8_);
    TRY_PIPE("exl3_moe_w2_union64_k2_r4",     p_exl3_w2_union64_k2_r4_);
    TRY_PIPE("exl3_moe_w2_union64_k2_r8",     p_exl3_w2_union64_k2_r8_);
    TRY_PIPE("exl3_moe_w2_union64_k3_r4",     p_exl3_w2_union64_k3_r4_);
    TRY_PIPE("exl3_moe_w2_union64_k3_r8",     p_exl3_w2_union64_k3_r8_);
    TRY_PIPE("exl3_moe_nax_gu_k2",            p_exl3_nax_gu_k2_);
    TRY_PIPE("exl3_moe_nax_gu_k3",            p_exl3_nax_gu_k3_);
    TRY_PIPE("exl3_moe_nax_dn_k2",            p_exl3_nax_dn_k2_);
    TRY_PIPE("exl3_moe_nax_dn_k3",            p_exl3_nax_dn_k3_);
    TRY_PIPE("exl3_moe_nax_gu_k2_m64",        p_exl3_nax_gu_k2_m64_);
    TRY_PIPE("exl3_moe_nax_gu_k3_m64",        p_exl3_nax_gu_k3_m64_);
    TRY_PIPE("exl3_moe_nax_dn_k2_m64",        p_exl3_nax_dn_k2_m64_);
    TRY_PIPE("exl3_moe_nax_dn_k3_m64",        p_exl3_nax_dn_k3_m64_);
    TRY_PIPE("exl3_moe_nax_gu_k2_m64f",       p_exl3_nax_gu_k2_m64f_);
    TRY_PIPE("exl3_moe_nax_gu_k3_m64f",       p_exl3_nax_gu_k3_m64f_);
    TRY_PIPE("exl3_moe_nax_dn_k2_m64f",       p_exl3_nax_dn_k2_m64f_);
    TRY_PIPE("exl3_moe_nax_dn_k3_m64f",       p_exl3_nax_dn_k3_m64f_);
    TRY_PIPE("exl3_moe_nax_gu_k2_m128_n64k64",    p_exl3_nax_gu_k2_m128n64k64_);
    TRY_PIPE("exl3_moe_nax_gu_k3_m128_n64k64",    p_exl3_nax_gu_k3_m128n64k64_);
    TRY_PIPE("exl3_moe_nax_dn_k2_m128_n64k64",    p_exl3_nax_dn_k2_m128n64k64_);
    TRY_PIPE("exl3_moe_nax_dn_k3_m128_n64k64",    p_exl3_nax_dn_k3_m128n64k64_);
    TRY_PIPE("exl3_moe_nax_gu_k2_m128_n64k64_ovl",p_exl3_nax_gu_k2_m128n64_ovl_);
    TRY_PIPE("exl3_moe_nax_gu_k3_m128_n64k64_ovl",p_exl3_nax_gu_k3_m128n64_ovl_);
    TRY_PIPE("exl3_moe_nax_dn_k2_m128_n64k64_ovl",p_exl3_nax_dn_k2_m128n64_ovl_);
    TRY_PIPE("exl3_moe_nax_dn_k3_m128_n64k64_ovl",p_exl3_nax_dn_k3_m128n64_ovl_);
    TRY_PIPE("exl3_moe_nax_gu_k2_m128_fused", p_exl3_nax_gu_k2_m128_fused_);
    TRY_PIPE("exl3_moe_nax_gu_k3_m128_fused", p_exl3_nax_gu_k3_m128_fused_);
    TRY_PIPE("exl3_gu_had128_situ",            p_exl3_gu_had128_situ_);
    TRY_PIPE("exl3_combine_had128_prefill",    p_exl3_combine_had128_);
    TRY_PIPE("exl3_moe_nax_gu_k2_m64f_hyb_r4",p_exl3_nax_gu_k2_m64fhr4_);
    TRY_PIPE("exl3_moe_nax_gu_k3_m64f_hyb_r4",p_exl3_nax_gu_k3_m64fhr4_);
    TRY_PIPE("exl3_moe_nax_dn_k2_m64f_hyb_r4",p_exl3_nax_dn_k2_m64fhr4_);
    TRY_PIPE("exl3_moe_nax_dn_k3_m64f_hyb_r4",p_exl3_nax_dn_k3_m64fhr4_);
    TRY_PIPE("exl3_moe_nax_gu_k2_m64f_hyb_r3",p_exl3_nax_gu_k2_m64fhr3_);
    TRY_PIPE("exl3_moe_nax_gu_k3_m64f_hyb_r3",p_exl3_nax_gu_k3_m64fhr3_);
    TRY_PIPE("exl3_moe_nax_dn_k2_m64f_hyb_r3",p_exl3_nax_dn_k2_m64fhr3_);
    TRY_PIPE("exl3_moe_nax_dn_k3_m64f_hyb_r3",p_exl3_nax_dn_k3_m64fhr3_);
    TRY_PIPE("exl3_moe_nax_gu_k2_v013_bn64p_r3",   p_exl3_gu_k2_v013_bn64p_r3_);
    TRY_PIPE("exl3_moe_nax_gu_k3_v013_bn64p_r3",   p_exl3_gu_k3_v013_bn64p_r3_);
    TRY_PIPE("exl3_moe_nax_dn_k2_v013_bn64m64_r3", p_exl3_dn_k2_v013_bn64m64_r3_);
    TRY_PIPE("exl3_moe_nax_dn_k3_v013_bn64m64_r3", p_exl3_dn_k3_v013_bn64m64_r3_);

    TRY_PIPE("ink_dense_apply_gate_bf16_exact",    p_dense_apply_gate_exact_);
    TRY_PIPE("ink_dense_apply_gate_bf16_exact_2d", p_dense_apply_gate_exact_2d_);
    TRY_PIPE("dense_gemv_bf16_bf16_m1",       p_dense_bf16_bf16_m1_);
    TRY_PIPE("dense_gemv_bf16_bf16_m4",       p_dense_bf16_bf16_m4_);
    TRY_PIPE("dense_gemv_bf16_bf16_m8",       p_dense_bf16_bf16_m8_);
    TRY_PIPE("dense_gemv_bf16_f32_m1",        p_dense_bf16_f32_m1_);
    TRY_PIPE("dense_gemv_bf16_f32_m4",        p_dense_bf16_f32_m4_);
    TRY_PIPE("dense_gemv_bf16_f32_m8",        p_dense_bf16_f32_m8_);
    TRY_PIPE("dense_gemv_p12_bf16_m1",        p_dense_p12_bf16_m1_);
    TRY_PIPE("dense_gemv_p12_bf16_m4",        p_dense_p12_bf16_m4_);
    TRY_PIPE("dense_gemv_p12_bf16_m8",        p_dense_p12_bf16_m8_);
    TRY_PIPE("dense_gemv_p12_f32_m1",         p_dense_p12_f32_m1_);
    TRY_PIPE("dense_gemv_p12_f32_m4",         p_dense_p12_f32_m4_);
    TRY_PIPE("dense_gemv_p12_f32_m8",         p_dense_p12_f32_m8_);
    TRY_PIPE("dense_gemv_fp8_bf16_m1",        p_dense_fp8_bf16_m1_);
    TRY_PIPE("dense_gemv_fp8_bf16_m4",        p_dense_fp8_bf16_m4_);
    TRY_PIPE("dense_gemv_fp8_bf16_m8",        p_dense_fp8_bf16_m8_);
    TRY_PIPE("dense_gemv_fp8_bf16_m8_leg",    p_dense_fp8_bf16_m8_leg_);
    TRY_PIPE("dense_gemv_fp8_f32_m1",         p_dense_fp8_f32_m1_);
    TRY_PIPE("dense_gemv_fp8_f32_m4",         p_dense_fp8_f32_m4_);
    TRY_PIPE("dense_gemv_fp8_f32_m8",         p_dense_fp8_f32_m8_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_m1",      p_dense_nvfp4_bf16_m1_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_m4",      p_dense_nvfp4_bf16_m4_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_m8",      p_dense_nvfp4_bf16_m8_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_m8_leg",  p_dense_nvfp4_bf16_m8_leg_);
    TRY_PIPE("dense_gemv_nvfp4_f32_m1",       p_dense_nvfp4_f32_m1_);
    TRY_PIPE("dense_gemv_nvfp4_f32_m4",       p_dense_nvfp4_f32_m4_);
    TRY_PIPE("dense_gemv_nvfp4_f32_m8",       p_dense_nvfp4_f32_m8_);

    TRY_PIPE("ink_inproj_unified_bf16_m1",    p_inproj_uni_bf16_m1_);
    TRY_PIPE("ink_inproj_unified_bf16_m4",    p_inproj_uni_bf16_m4_);
    TRY_PIPE("ink_inproj_unified_bf16_m8",    p_inproj_uni_bf16_m8_);
    TRY_PIPE("ink_inproj_unified_p12_m1",     p_inproj_uni_p12_m1_);
    TRY_PIPE("ink_inproj_unified_p12_m4",     p_inproj_uni_p12_m4_);
    TRY_PIPE("ink_inproj_unified_p12_m8",     p_inproj_uni_p12_m8_);
    TRY_PIPE("ink_inproj_unified_fp8_m1",     p_inproj_uni_fp8_m1_);
    TRY_PIPE("ink_inproj_unified_fp8_m4",     p_inproj_uni_fp8_m4_);
    TRY_PIPE("ink_inproj_unified_fp8_m8",     p_inproj_uni_fp8_m8_);
    TRY_PIPE("ink_inproj_main_fp8_m1",        p_inproj_main_fp8_m1_);
    TRY_PIPE("ink_inproj_main_fp8_m4",        p_inproj_main_fp8_m4_);
    TRY_PIPE("ink_inproj_main_fp8_m8",        p_inproj_main_fp8_m8_);
    TRY_PIPE("ink_inproj_main_fp8_m8_leg",    p_inproj_main_fp8_m8_leg_);
    TRY_PIPE("ink_inproj_main_nvfp4_m1",      p_inproj_main_nv_m1_);
    TRY_PIPE("ink_inproj_main_nvfp4_m4",      p_inproj_main_nv_m4_);
    TRY_PIPE("ink_inproj_main_nvfp4_m8",      p_inproj_main_nv_m8_);
    TRY_PIPE("ink_inproj_main_nvfp4_m8_leg",  p_inproj_main_nv_m8_leg_);
    TRY_PIPE("ink_kv_taps_bf16_m1",           p_kv_taps_bf16_m1_);
    TRY_PIPE("ink_kv_taps_bf16_m8",           p_kv_taps_bf16_m8_);
    TRY_PIPE("ink_kv_taps_p12_m1",            p_kv_taps_p12_m1_);
    TRY_PIPE("ink_kv_taps_p12_m8",            p_kv_taps_p12_m8_);
    TRY_PIPE("ink_kv_taps_fp8_m1",            p_kv_taps_fp8_m1_);
    TRY_PIPE("ink_kv_taps_fp8_m8",            p_kv_taps_fp8_m8_);
    TRY_PIPE("dense_gemv_bf16_bf16_v012_m2",  p_dense_bf16_bf16_v012_m2_);
    TRY_PIPE("dense_gemv_bf16_bf16_v012_m4",  p_dense_bf16_bf16_v012_m4_);
    TRY_PIPE("dense_gemv_bf16_bf16_v012_m8",  p_dense_bf16_bf16_v012_m8_);
    TRY_PIPE("dense_gemv_bf16_f32_v012_m2",   p_dense_bf16_f32_v012_m2_);
    TRY_PIPE("dense_gemv_bf16_f32_v012_m4",   p_dense_bf16_f32_v012_m4_);
    TRY_PIPE("dense_gemv_bf16_f32_v012_m8",   p_dense_bf16_f32_v012_m8_);
    TRY_PIPE("dense_gemv_p12_bf16_v012_m2",   p_dense_p12_bf16_v012_m2_);
    TRY_PIPE("dense_gemv_p12_bf16_v012_m4",   p_dense_p12_bf16_v012_m4_);
    TRY_PIPE("dense_gemv_p12_bf16_v012_m8",   p_dense_p12_bf16_v012_m8_);
    TRY_PIPE("dense_gemv_p12_f32_v012_m2",    p_dense_p12_f32_v012_m2_);
    TRY_PIPE("dense_gemv_p12_f32_v012_m4",    p_dense_p12_f32_v012_m4_);
    TRY_PIPE("dense_gemv_p12_f32_v012_m8",    p_dense_p12_f32_v012_m8_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v012_m2", p_dense_nvfp4_bf16_v012_m2_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v012_m4", p_dense_nvfp4_bf16_v012_m4_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v012_m8", p_dense_nvfp4_bf16_v012_m8_);
    TRY_PIPE("dense_gemv_nvfp4_f32_v012_m2",  p_dense_nvfp4_f32_v012_m2_);
    TRY_PIPE("dense_gemv_nvfp4_f32_v012_m4",  p_dense_nvfp4_f32_v012_m4_);
    TRY_PIPE("dense_gemv_nvfp4_f32_v012_m8",  p_dense_nvfp4_f32_v012_m8_);
    TRY_PIPE("ink_inproj_unified_bf16_v012_m2", p_inproj_uni_bf16_v012_m2_);
    TRY_PIPE("ink_inproj_unified_bf16_v012_m4", p_inproj_uni_bf16_v012_m4_);
    TRY_PIPE("ink_inproj_unified_bf16_v012_m8", p_inproj_uni_bf16_v012_m8_);
    TRY_PIPE("ink_inproj_unified_p12_v012_m2",  p_inproj_uni_p12_v012_m2_);
    TRY_PIPE("ink_inproj_unified_p12_v012_m4",  p_inproj_uni_p12_v012_m4_);
    TRY_PIPE("ink_inproj_unified_p12_v012_m8",  p_inproj_uni_p12_v012_m8_);
    TRY_PIPE("ink_inproj_unified_fp8_v012_m2",  p_inproj_uni_fp8_v012_m2_);
    TRY_PIPE("ink_inproj_unified_fp8_v012_m4",  p_inproj_uni_fp8_v012_m4_);
    TRY_PIPE("ink_inproj_unified_fp8_v012_m8",  p_inproj_uni_fp8_v012_m8_);
    TRY_PIPE("ink_inproj_main_fp8_v012_m2",     p_inproj_main_fp8_v012_m2_);
    TRY_PIPE("ink_inproj_main_fp8_v012_m4",     p_inproj_main_fp8_v012_m4_);
    TRY_PIPE("ink_inproj_main_fp8_v012_m8",     p_inproj_main_fp8_v012_m8_);
    TRY_PIPE("ink_inproj_split_fp8_v012_m1",    p_inproj_split_fp8_v012_m1_);
    TRY_PIPE("ink_inproj_aux_fp8_v012_m1",      p_inproj_aux_fp8_v012_m1_);
    TRY_PIPE("ink_inproj_aux_fp8_v012_m2",      p_inproj_aux_fp8_v012_m2_);
    TRY_PIPE("ink_inproj_aux_fp8_v012_m4",      p_inproj_aux_fp8_v012_m4_);
    TRY_PIPE("ink_inproj_aux_fp8_v012_m8",      p_inproj_aux_fp8_v012_m8_);
    TRY_PIPE("dense_gemv_fp8_bf16_p2_v012_m2",  p_dense_fp8_bf16_p2_v012_m2_);
    TRY_PIPE("dense_gemv_fp8_bf16_p2_v012_m4",  p_dense_fp8_bf16_p2_v012_m4_);
    TRY_PIPE("dense_gemv_fp8_bf16_p2_v012_m8",  p_dense_fp8_bf16_p2_v012_m8_);
    TRY_PIPE("dense_gemv_fp8_f32_p2_v012_m2",   p_dense_fp8_f32_p2_v012_m2_);
    TRY_PIPE("dense_gemv_fp8_f32_p2_v012_m4",   p_dense_fp8_f32_p2_v012_m4_);
    TRY_PIPE("dense_gemv_fp8_f32_p2_v012_m8",   p_dense_fp8_f32_p2_v012_m8_);
    TRY_PIPE("ink_inproj_split_fp8_p2_v012_m2", p_inproj_split_fp8_p2_v012_m2_);
    TRY_PIPE("ink_inproj_split_fp8_p2_v012_m4", p_inproj_split_fp8_p2_v012_m4_);
    TRY_PIPE("ink_inproj_split_fp8_p2_v012_m8", p_inproj_split_fp8_p2_v012_m8_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v012_m2", p_dense_nvfp4_bf16_p2_v012_m2_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v012_m4", p_dense_nvfp4_bf16_p2_v012_m4_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v012_m8", p_dense_nvfp4_bf16_p2_v012_m8_);
    TRY_PIPE("dense_gemv_nvfp4_f32_p2_v012_m2",  p_dense_nvfp4_f32_p2_v012_m2_);
    TRY_PIPE("dense_gemv_nvfp4_f32_p2_v012_m4",  p_dense_nvfp4_f32_p2_v012_m4_);
    TRY_PIPE("dense_gemv_nvfp4_f32_p2_v012_m8",  p_dense_nvfp4_f32_p2_v012_m8_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v012_m2", p_inproj_main_nv_p2_v012_m2_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v012_m4", p_inproj_main_nv_p2_v012_m4_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v012_m8", p_inproj_main_nv_p2_v012_m8_);
    TRY_PIPE("dense_gemv_bf16_bf16_v012_m1",     p_dense_bf16_bf16_v012_m1_);
    TRY_PIPE("dense_gemv_bf16_f32_v012_m1",      p_dense_bf16_f32_v012_m1_);
    TRY_PIPE("dense_gemv_p12_bf16_v012_m1",      p_dense_p12_bf16_v012_m1_);
    TRY_PIPE("dense_gemv_p12_f32_v012_m1",       p_dense_p12_f32_v012_m1_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v012_m1",    p_dense_nvfp4_bf16_v012_m1_);
    TRY_PIPE("dense_gemv_nvfp4_f32_v012_m1",     p_dense_nvfp4_f32_v012_m1_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v012_m1", p_dense_nvfp4_bf16_p2_v012_m1_);
    TRY_PIPE("dense_gemv_nvfp4_f32_p2_v012_m1",  p_dense_nvfp4_f32_p2_v012_m1_);
    TRY_PIPE("dense_gemv_fp8_bf16_p2_v012_m1",   p_dense_fp8_bf16_p2_v012_m1_);
    TRY_PIPE("dense_gemv_fp8_f32_p2_v012_m1",    p_dense_fp8_f32_p2_v012_m1_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v012_m1", p_inproj_main_nv_p2_v012_m1_);
    TRY_PIPE("ink_inproj_split_fp8_p2_v012_m1",  p_inproj_split_fp8_p2_v012_m1_);
    TRY_PIPE("ink_inproj_unified_bf16_v012_m1",  p_inproj_uni_bf16_v012_m1_);
    TRY_PIPE("ink_inproj_unified_p12_v012_m1",   p_inproj_uni_p12_v012_m1_);
    TRY_PIPE("ink_inproj_unified_fp8_v012_m1",   p_inproj_uni_fp8_v012_m1_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_tggate_m1",      p_dense_nvfp4_tggate_m1_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v014_m1",        p_dense_nvfp4_bf16_v014_m1_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v014_m2",        p_dense_nvfp4_bf16_v014_m2_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v014_m4",        p_dense_nvfp4_bf16_v014_m4_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_v014_m8",        p_dense_nvfp4_bf16_v014_m8_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v014_m1",     p_dense_nvfp4_bf16_p2_v014_m1_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v014_m2",     p_dense_nvfp4_bf16_p2_v014_m2_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v014_m4",     p_dense_nvfp4_bf16_p2_v014_m4_);
    TRY_PIPE("dense_gemv_nvfp4_bf16_p2_v014_m8",     p_dense_nvfp4_bf16_p2_v014_m8_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v014_m1",     p_inproj_main_nv_p2_v014_m1_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v014_m2",     p_inproj_main_nv_p2_v014_m2_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v014_m4",     p_inproj_main_nv_p2_v014_m4_);
    TRY_PIPE("ink_inproj_main_nvfp4_p2_v014_m8",     p_inproj_main_nv_p2_v014_m8_);
    TRY_PIPE("dense_gemv_fp8_bf16_tggate_m1",    p_dense_fp8_tggate_m1_);
    TRY_PIPE("dense_gemv_bf16_bf16_tggate_m1",   p_dense_bf16_tggate_m1_);
    TRY_PIPE("dense_gemv_p12_bf16_tggate_m1",    p_dense_p12_tggate_m1_);

    TRY_PIPE("lm_head_bf16_m1",               p_lm_head_bf16_m1_);
    TRY_PIPE("lm_head_bf16_m8",               p_lm_head_bf16_m8_);
    TRY_PIPE("lm_head_bf16_m16",              p_lm_head_bf16_m16_);
    TRY_PIPE("lm_head_p12_m1",                p_lm_head_p12_m1_);
    TRY_PIPE("lm_head_p12_m8",                p_lm_head_p12_m8_);
    TRY_PIPE("lm_head_p12_m16",               p_lm_head_p12_m16_);
    TRY_PIPE("lm_head_fp8_m1",                p_lm_head_fp8_m1_);
    TRY_PIPE("lm_head_fp8_m8",                p_lm_head_fp8_m8_);
    TRY_PIPE("lm_head_fp8_m16",               p_lm_head_fp8_m16_);
    TRY_PIPE("lm_head_nvfp4_m1",              p_lm_head_nvfp4_m1_);
    TRY_PIPE("lm_head_nvfp4_m8",              p_lm_head_nvfp4_m8_);
    TRY_PIPE("lm_head_nvfp4_m16",             p_lm_head_nvfp4_m16_);

    TRY_PIPE("nax_gemm_bf16_bf16_t64x64w4",   p_nax_bf16_bf16_64_);
    TRY_PIPE("nax_gemm_bf16_bf16_t32x64w2",   p_nax_bf16_bf16_32_);
    TRY_PIPE("nax_gemm_bf16_f32_t64x64w4",    p_nax_bf16_f32_64_);
    TRY_PIPE("nax_gemm_bf16_f32_t32x64w2",    p_nax_bf16_f32_32_);
    TRY_PIPE("nax_gemm_bf16_gated_bf16",      p_nax_bf16_gated_);
    TRY_PIPE("nax_gemm_p12_gated_bf16",       p_nax_p12_gated_bf16_);
    TRY_PIPE("nax_gemm_fp8_gated_bf16",       p_nax_fp8_gated_bf16_);
    TRY_PIPE("nax_gemm_nvfp4_gated_bf16",     p_nax_nvfp4_gated_bf16_);
    TRY_PIPE("nax_gemm_p12_bf16",             p_nax_p12_bf16_);
    TRY_PIPE("nax_gemm_p12_f32",              p_nax_p12_f32_);
    TRY_PIPE("nax_gemm_fp8_bf16",             p_nax_fp8_bf16_);
    TRY_PIPE("nax_gemm_fp8_f32",              p_nax_fp8_f32_);
    TRY_PIPE("nax_gemm_nvfp4_bf16",           p_nax_nvfp4_bf16_);
    TRY_PIPE("nax_gemm_nvfp4_f32",            p_nax_nvfp4_f32_);
    TRY_PIPE("nax_gemm_nvfp4_bf16_m16",       p_nax_nvfp4_bf16_m16_);
    TRY_PIPE("nax_gemm_fp8_bf16_m16",         p_nax_fp8_bf16_m16_);
    TRY_PIPE("nax_gemm_p12_bf16_m16",         p_nax_p12_bf16_m16_);
    TRY_PIPE("nax_gemm_nvfp4_bf16_m32",       p_nax_nvfp4_bf16_m32_);
    TRY_PIPE("nax_gemm_fp8_bf16_m32",         p_nax_fp8_bf16_m32_);
    TRY_PIPE("nax_gemm_p12_bf16_m32",         p_nax_p12_bf16_m32_);
    TRY_PIPE("nax_gemm_p12_bf16_m32_v2",      p_nax_p12_bf16_m32_v2_);
    TRY_PIPE("nax_gemm_nvfp4_f32_m32",        p_nax_nvfp4_f32_m32_);
    TRY_PIPE("nax_gemm_fp8_f32_m32",          p_nax_fp8_f32_m32_);
    TRY_PIPE("nax_gemm_p12_f32_m32",          p_nax_p12_f32_m32_);
    TRY_PIPE("nax_gemm_p12_f32_m32_v2",       p_nax_p12_f32_m32_v2_);
    TRY_PIPE("nax_inproj_unified_bf16_t64x64w4", p_nax_inproj_uni_bf16_);
    TRY_PIPE("nax_inproj_unified_bf16_t32x64w2", p_nax_inproj_uni_bf16_32_);
    TRY_PIPE("nax_inproj_unified_p12",           p_nax_inproj_uni_p12_);
    TRY_PIPE("nax_inproj_unified_p12_m16",       p_nax_inproj_uni_p12_m16_);
    TRY_PIPE("nax_inproj_unified_p12_m32",       p_nax_inproj_uni_p12_m32_);
    TRY_PIPE("nax_inproj_unified_p12_m32_v2",    p_nax_inproj_uni_p12_m32_v2_);
    TRY_PIPE("nax_inproj_unified_fp8",        p_nax_inproj_uni_fp8_);
    TRY_PIPE("nax_inproj_unified_fp8_m32",    p_nax_inproj_uni_fp8_m32_);
    TRY_PIPE("nax_inproj_main_fp8",           p_nax_inproj_main_fp8_);
    TRY_PIPE("nax_inproj_main_nvfp4",         p_nax_inproj_main_nv_);
    TRY_PIPE("nax_inproj_main_nvfp4_m16",     p_nax_inproj_main_nv_m16_);
    TRY_PIPE("nax_inproj_main_fp8_m16",       p_nax_inproj_main_fp8_m16_);
    TRY_PIPE("nax_inproj_main_nvfp4_m32",     p_nax_inproj_main_nv_m32_);
    TRY_PIPE("nax_inproj_main_fp8_m32",       p_nax_inproj_main_fp8_m32_);
    TRY_PIPE("nax_cast_bf16_to_half",         p_nax_cast_bf16_half_);
    TRY_PIPE("nax_apply_gate_bf16",           p_nax_apply_gate_bf16_);
    TRY_PIPE("nax_apply_gate_bf16_2d",        p_nax_apply_gate_bf16_2d_);
    TRY_PIPE("nax_cast_bf16_to_half_rowscale",         p_nax_cast_half_rowscale_);
    TRY_PIPE("nax_cast_bf16_to_half_rowscale_1sg",     p_nax_cast_half_rowscale_1sg_);
    TRY_PIPE("nax_cast_bf16_to_half_rowscale_qkv",     p_nax_cast_half_rowscale_qkv_);
    TRY_PIPE("nax_cast_bf16_to_half_rowscale_qkv_1sg", p_nax_cast_half_rowscale_qkv_1sg_);
    TRY_PIPE("nax_gemm_half_fp8e4m3_bf16_t64x64w4", p_nax_half_fp8_bf16_);
    TRY_PIPE("nax_gemm_half_fp8e4m3_f32_t64x64w4",  p_nax_half_fp8_f32_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_bf16_t64",      p_nax_half_fp8_sc_bf16_64_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_bf16_t32",      p_nax_half_fp8_sc_bf16_32_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_f32_t64",       p_nax_half_fp8_sc_f32_64_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_f32_t32",       p_nax_half_fp8_sc_f32_32_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_bf16_t16x32",   p_nax_half_fp8_sc_bf16_16x32_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_bf16_t64x32",   p_nax_half_fp8_sc_bf16_64x32_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_bf16_t128x64",  p_nax_half_fp8_sc_bf16_128x64_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_bf16_t128x128", p_nax_half_fp8_sc_bf16_128x128_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_f32_t128x128",  p_nax_half_fp8_sc_f32_128x128_);
    TRY_PIPE("nax_inproj_unified_half_fp8",            p_nax_inproj_uni_half_fp8_);
    TRY_PIPE("nax_inproj_unified_half_fp8_128x128",    p_nax_inproj_uni_half_fp8_128x128_);
    TRY_PIPE("nax_inproj_main_half_fp8",               p_nax_inproj_main_half_fp8_);
    TRY_PIPE("nax_inproj_main_half_fp8_64x32",         p_nax_inproj_main_half_fp8_64x32_);
    TRY_PIPE("nax_inproj_main_half_fp8_128x64",        p_nax_inproj_main_half_fp8_128x64_);
    TRY_PIPE("nax_inproj_main_half_fp8_128x128",       p_nax_inproj_main_half_fp8_128x128_);
    TRY_PIPE("nax_inproj_aux_half_fp8_64x64",          p_nax_inproj_aux_half_fp8_64x64_);
    TRY_PIPE("nax_dequant_fp8_split_to_bf16",          p_nax_dequant_fp8_split_bf16_);
    TRY_PIPE("nax_inproj_split_dq_bf_128x128",         p_nax_inproj_split_dq_bf_128x128_);
    TRY_PIPE("nax_kv_taps_half_fp8_64",                p_nax_kv_taps_half_fp8_64_);
    TRY_PIPE("nax_gemm_nvfp4_bf16_m64_bn32",           p_nax_nvfp4_bf16_m64_bn32_);
    TRY_PIPE("nax_gemm_nvfp4_f32_m64_bn32",            p_nax_nvfp4_f32_m64_bn32_);
    TRY_PIPE("nax_gemm_fp8_bf16_m64_bn32",             p_nax_fp8_bf16_m64_bn32_);
    TRY_PIPE("nax_gemm_fp8_f32_m64_bn32",              p_nax_fp8_f32_m64_bn32_);
    TRY_PIPE("nax_gemm_nvfp4_bf16_m32_4sg",            p_nax_nvfp4_bf16_m32_4sg_);
    TRY_PIPE("nax_gemm_fp8_bf16_m32_4sg",              p_nax_fp8_bf16_m32_4sg_);
    TRY_PIPE("nax_inproj_main_nvfp4_m64_bn32",         p_nax_inproj_main_nv_m64_bn32_);
    TRY_PIPE("nax_inproj_main_fp8_m64_bn32",           p_nax_inproj_main_fp8_m64_bn32_);
    TRY_PIPE("nax_gemm_p12_bf16_m32_4sg",              p_nax_p12_bf16_m32_4sg_);
    TRY_PIPE("nax_gemm_p12_f32_m32_4sg",               p_nax_p12_f32_m32_4sg_);
    TRY_PIPE("nax_gemm_p12_bf16_m64_4sg",              p_nax_p12_bf16_m64_4sg_);
    TRY_PIPE("nax_gemm_p12_f32_m64_4sg",               p_nax_p12_f32_m64_4sg_);
    TRY_PIPE("nax_inproj_unified_p12_m64_4sg",         p_nax_inproj_uni_p12_m64_4sg_);
    TRY_PIPE("nax_gemm_nvfp4_pipe_bf_64x64k32",           p_nax_nv_pipe_bf_64x64k32_);
    TRY_PIPE("nax_gemm_nvfp4_pipe_f32_64x64k32",          p_nax_nv_pipe_f32_64x64k32_);
    TRY_PIPE("nax_inproj_main_nvfp4_pipe_bf_64x64k32",    p_nax_inproj_main_nv_pipe_bf_64x64k32_);
    TRY_PIPE("nax_inproj_uni_nvfp4_pipe_bf_64x64k32",     p_nax_inproj_uni_nv_pipe_bf_64x64k32_);
    TRY_PIPE("nax_dequant_nvfp4_to_bf16",                 p_nax_dequant_nv_bf16_);
    TRY_PIPE("nax_dequant_p12_to_bf16",                   p_nax_dequant_p12_bf16_);
    TRY_PIPE("nax_dequant_fp8_to_bf16",                   p_nax_dequant_fp8_bf16_);
    TRY_PIPE("nax_gemm_dq_bf_64x64",                      p_nax_dq_bf_64x64_);
    TRY_PIPE("nax_gemm_dq_f32_64x64",                     p_nax_dq_f32_64x64_);
    TRY_PIPE("nax_gemm_dq_bf_128x64",                     p_nax_dq_bf_128x64_);
    TRY_PIPE("nax_gemm_dq_f32_128x64",                    p_nax_dq_f32_128x64_);
    TRY_PIPE("nax_gemm_dq_bf_64x128",                     p_nax_dq_bf_64x128_);
    TRY_PIPE("nax_gemm_dq_f32_64x128",                    p_nax_dq_f32_64x128_);
    TRY_PIPE("nax_gemm_dq_bf_128x128",                    p_nax_dq_bf_128x128_);
    TRY_PIPE("nax_gemm_dq_f32_128x128",                   p_nax_dq_f32_128x128_);
    TRY_PIPE("nax_inproj_main_dq_bf_64x64",               p_nax_inproj_main_dq_bf_64x64_);
    TRY_PIPE("nax_inproj_main_dq_bf_128x64",              p_nax_inproj_main_dq_bf_128x64_);
    TRY_PIPE("nax_inproj_main_dq_bf_64x128",              p_nax_inproj_main_dq_bf_64x128_);
    TRY_PIPE("nax_inproj_main_dq_bf_128x128",             p_nax_inproj_main_dq_bf_128x128_);
    TRY_PIPE("nax_inproj_uni_dq_bf_64x64",                p_nax_inproj_uni_dq_bf_64x64_);
    TRY_PIPE("nax_inproj_uni_dq_bf_128x64",               p_nax_inproj_uni_dq_bf_128x64_);
    TRY_PIPE("nax_inproj_uni_dq_bf_64x128",               p_nax_inproj_uni_dq_bf_64x128_);
    TRY_PIPE("nax_inproj_uni_dq_bf_128x128",              p_nax_inproj_uni_dq_bf_128x128_);
    TRY_PIPE("nv_moe_nax_gu_m32_n64_k32",           p_nax_nv_moe_gu_32_);
    TRY_PIPE("nax_nv_moe_gu_m32",                   p_nax_nv_moe_gu_fast32_);
    TRY_PIPE("nax_nv_moe_gu_m64",                   p_nax_nv_moe_gu_64_);
    TRY_PIPE("nax_nv_moe_gu_dg_m64",                p_nax_nv_moe_gu_dg64_);
    TRY_PIPE("nax_nv_moe_gu_m96",                   p_nax_nv_moe_gu_96_);
    TRY_PIPE("nax_nv_moe_gu_m128",                  p_nax_nv_moe_gu_128_);
    TRY_PIPE("nax_nv_moe_gu_f16_m16",               p_nax_nv_moe_gu_f16_16_);
    TRY_PIPE("nax_nv_moe_gu_f16_m32",               p_nax_nv_moe_gu_f16_32_);
    TRY_PIPE("nax_nv_moe_gu_f16_m64",               p_nax_nv_moe_gu_f16_64_);
    TRY_PIPE("nax_nv_moe_gu_f16_m64_hyb",           p_nax_nv_moe_gu_f16_64h_);
    TRY_PIPE("nax_nv_moe_gu_f16_m96",               p_nax_nv_moe_gu_f16_96_);
    TRY_PIPE("nax_nv_moe_gu_f16_m128",              p_nax_nv_moe_gu_f16_128_);
    TRY_PIPE("nax_nv_moe_gu_f16_m64_r4v2",          p_nax_nv_moe_gu_f16_64r4v2_);
    TRY_PIPE("nax_nv_moe_gu_f16_m64_r6v3",          p_nax_nv_moe_gu_f16_64r6v3_);
    TRY_PIPE("nv_moe_nax_dn_m32_n64_k32",           p_nax_nv_moe_dn_32_);
    TRY_PIPE("nax_nv_moe_dn_m32",                   p_nax_nv_moe_dn_fast32_);
    TRY_PIPE("nax_nv_moe_dn_m64",                   p_nax_nv_moe_dn_64_);
    TRY_PIPE("nax_nv_moe_dn_dg_m64",                p_nax_nv_moe_dn_dg64_);
    TRY_PIPE("nax_nv_moe_dn_m96",                   p_nax_nv_moe_dn_96_);
    TRY_PIPE("nax_nv_moe_dn_m128",                  p_nax_nv_moe_dn_128_);
    TRY_PIPE("nax_nv_moe_dn_f16_m16",               p_nax_nv_moe_dn_f16_16_);
    TRY_PIPE("nax_nv_moe_dn_f16_m32",               p_nax_nv_moe_dn_f16_32_);
    TRY_PIPE("nax_nv_moe_dn_f16_m64",               p_nax_nv_moe_dn_f16_64_);
    TRY_PIPE("nax_nv_moe_dn_f16_m64_hyb",           p_nax_nv_moe_dn_f16_64h_);
    TRY_PIPE("nax_nv_moe_dn_f16_m96",               p_nax_nv_moe_dn_f16_96_);
    TRY_PIPE("nax_nv_moe_dn_f16_m128",              p_nax_nv_moe_dn_f16_128_);
    TRY_PIPE("nax_nv_moe_dn_f16_m64_r4v2",          p_nax_nv_moe_dn_f16_64r4v2_);
    TRY_PIPE("nax_nv_moe_dn_f16_m64_r6v3",          p_nax_nv_moe_dn_f16_64r6v3_);
    TRY_PIPE("nax_mx_moe_gu_f16_m32",               p_nax_mx_moe_gu_f16_32_);
    TRY_PIPE("nax_mx_moe_gu_f16_m64",               p_nax_mx_moe_gu_f16_64_);
    TRY_PIPE("nax_mx_moe_gu_f16_m96",               p_nax_mx_moe_gu_f16_96_);
    TRY_PIPE("nax_mx_moe_gu_f16_m128",              p_nax_mx_moe_gu_f16_128_);
    TRY_PIPE("nax_mx_moe_dn_f16_m32",               p_nax_mx_moe_dn_f16_32_);
    TRY_PIPE("nax_mx_moe_dn_f16_m64",               p_nax_mx_moe_dn_f16_64_);
    TRY_PIPE("nax_mx_moe_dn_f16_m96",               p_nax_mx_moe_dn_f16_96_);
    TRY_PIPE("nax_mx_moe_dn_f16_m128",              p_nax_mx_moe_dn_f16_128_);
    TRY_PIPE("nax_mx_moe_gu_f16_m64_hyb_r4",        p_nax_mx_moe_gu_f16_64hr4_);
    TRY_PIPE("nax_mx_moe_dn_f16_m64_hyb_r4",        p_nax_mx_moe_dn_f16_64hr4_);
    TRY_PIPE("nax_moe_prep_split_f16",              p_nax_moe_prep_split_f16_);
    TRY_PIPE("nax_nv_moe_gu_f16_m64_r6v4",          p_nax_nv_moe_gu_f16_64r6v4_);
    TRY_PIPE("nax_nv_moe_dn_f16_m64_r6v4",          p_nax_nv_moe_dn_f16_64r6v4_);
    TRY_PIPE("nax_nv_moe_gu_m128_swz",              p_nax_nv_moe_gu_128_swz_);
    TRY_PIPE("nax_nv_moe_dn_m128_swz",              p_nax_nv_moe_dn_128_swz_);
    TRY_PIPE("nax_mx_moe_gu_dg_m128",               p_nax_mx_moe_gu_dg_128_);
    TRY_PIPE("nax_mx_moe_dn_dg_m128",               p_nax_mx_moe_dn_dg_128_);
    TRY_PIPE("nax_mx_moe_gu_f16_dg_m32_fc",         p_nax_mx_moe_gu_dg_m32_fc_);
    TRY_PIPE("nax_mx_moe_dn_f16_dg_m32_fc",         p_nax_mx_moe_dn_dg_m32_fc_);
    TRY_PIPE("nax_nv_moe_gu_f16_r6_sb8",            p_nax_nv_moe_gu_r6_sb8_);
    TRY_PIPE("nax_nv_moe_dn_f16_r6_sb8",            p_nax_nv_moe_dn_r6_sb8_);
    TRY_PIPE("nax_dequant_nv_fp8_split_to_bf16",    p_nax_dequant_nv_fp8_split_bf16_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_f32_t16x32", p_nax_half_fp8_sc_f32_16x32_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_f32_t32x32", p_nax_half_fp8_sc_f32_32x32_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_f32_t16x64", p_nax_half_fp8_sc_f32_16x64_);
    TRY_PIPE("exl3_moe_nax_gu_k2_v014_m128_fc",     p_exl3_gu_k2_v014_m128_fc_);
    TRY_PIPE("exl3_moe_nax_gu_k3_v014_m128_fc",     p_exl3_gu_k3_v014_m128_fc_);
    TRY_PIPE("exl3_moe_nax_gu_k2_v014_m32_r3",      p_exl3_gu_k2_v014_m32_r3_);
    TRY_PIPE("exl3_moe_nax_gu_k3_v014_m32_r3",      p_exl3_gu_k3_v014_m32_r3_);
    TRY_PIPE("exl3_moe_nax_dn_k2_v014_m32_r3",      p_exl3_dn_k2_v014_m32_r3_);
    TRY_PIPE("exl3_moe_nax_dn_k3_v014_m32_r3",      p_exl3_dn_k3_v014_m32_r3_);
    TRY_PIPE("exl3_moe_nax_gu_k2_v015_sb4_m64_r2",  p_exl3_gu_k2_v015_sb4_m64_r2_);
    TRY_PIPE("exl3_moe_nax_gu_k3_v015_sb4_m64_r2",  p_exl3_gu_k3_v015_sb4_m64_r2_);
    TRY_PIPE("exl3_moe_nax_dn_k2_v015_sb4_m64_r2",  p_exl3_dn_k2_v015_sb4_m64_r2_);
    TRY_PIPE("exl3_moe_nax_dn_k3_v015_sb4_m64_r2",  p_exl3_dn_k3_v015_sb4_m64_r2_);
    TRY_PIPE("nax_mx_moe_gu_v015_sb4_r4",           p_nax_mx_gu_v015_sb4_r4_);
    TRY_PIPE("nax_mx_moe_dn_v015_sb4_opt_r4",       p_nax_mx_dn_v015_sb4_opt_r4_);
    TRY_PIPE("nax_nv_moe_gu_v015_sb8_l4",           p_nax_nv_gu_v015_sb8_l4_);
    TRY_PIPE("nax_nv_moe_dn_v015_sb8_l4",           p_nax_nv_dn_v015_sb8_l4_);
    TRY_PIPE("nax_dequant_nvfp4_ps_to_bf16",        p_nax_dequant_nv_ps_bf16_);
    TRY_PIPE("nax_gemm_dq_bf_64x128_ps",            p_nax_dq_bf_64x128_ps_);
    TRY_PIPE("nax_inproj_uni_dq_bf_64x128_ps",      p_nax_inproj_uni_dq_bf_64x128_ps_);
    TRY_PIPE("nax_gemm_p12_bf16_v016_sb4_k64",      p_nax_p12_bf16_v016_sb4_k64_);
    TRY_PIPE("nax_gemm_p12_f32_v016_sb4_k64",       p_nax_p12_f32_v016_sb4_k64_);
    TRY_PIPE("nax_gemm_p12_bf16_v016_db8_k64",      p_nax_p12_bf16_v016_db8_k64_);
    TRY_PIPE("nax_gemm_p12_bf16_v016_sb8_k128",     p_nax_p12_bf16_v016_sb8_k128_);
    TRY_PIPE("nax_gemm_p12_f32_v016_sb8_k128",      p_nax_p12_f32_v016_sb8_k128_);
    TRY_PIPE("nax_inproj_uni_p12_v016_sb4_k64",     p_nax_inproj_uni_p12_v016_sb4_k64_);
    TRY_PIPE("nax_inproj_uni_p12_v016_db8_k64",     p_nax_inproj_uni_p12_v016_db8_k64_);
    TRY_PIPE("nax_inproj_uni_p12_v016_sb8_k128",    p_nax_inproj_uni_p12_v016_sb8_k128_);
    TRY_PIPE("nv_moe_w13_union_v016_h4lut_r8",      p_nv_w13_union_v016_h4lut_r8_);
    TRY_PIPE("nv_moe_w2_union_v016_h4lut_r8",       p_nv_w2_union_v016_h4lut_r8_);
    TRY_PIPE("nax_inproj_split_nv_direct_bf_128x64k64",   p_nax_inproj_split_nv_direct_bf_128x64k64_);
    TRY_PIPE("nax_mx_moe_gu_dg_m128_alu",                 p_nax_mx_moe_gu_dg_128_alu_);
    TRY_PIPE("nax_mx_moe_dn_dg_m128_alu",                 p_nax_mx_moe_dn_dg_128_alu_);
    TRY_PIPE("nax_gemm_fp8_bf16_v017_sb8_k128",           p_nax_fp8_bf16_v017_sb8_k128_);
    TRY_PIPE("nax_gemm_nvfp4_bf16_v017_sb8_k128",         p_nax_nvfp4_bf16_v017_sb8_k128_);
    TRY_PIPE("nax_gemm_half_fp8_scaled_f32_t48x32w3",     p_nax_half_fp8_sc_f32_48x32w3_);

    TRY_PIPE("screen_fp8_gemv_f32",             p_screen_fp8_gemv_);
    TRY_PIPE("screen_fp8_gemv_pass1",           p_screen_fp8_gemv_p1_);
    TRY_PIPE("screen_fp8_gemv_pass1_v013",      p_screen_fp8_gemv_p1_v013_);
    TRY_PIPE("head_screen_hn_mr",               p_head_screen_hn_mr_);
    TRY_PIPE("screen_fp8_gemv_pass1_m4",        p_screen_fp8_gemv_p1_m4_);
    TRY_PIPE("screen_fp8_gemv_pass1_m8",        p_screen_fp8_gemv_p1_m8_);
    TRY_PIPE("screen_fp8_gemv_pass1_m16",       p_screen_fp8_gemv_p1_m16_);
    TRY_PIPE("head_screen_candidates",          p_head_screen_cands_);
    TRY_PIPE("head_screen_pass1",               p_head_screen_p1_);
    TRY_PIPE("head_screen_pass2",               p_head_screen_p2_);
    TRY_PIPE("head_screen_compact",             p_head_screen_compact_);
    TRY_PIPE("head_screen_pass2_compact",       p_head_screen_p2_compact_);
    TRY_PIPE("head_screen_pass2_compact_mr",    p_head_screen_p2_compact_mr_);
    TRY_PIPE("screen_argmax_f32",               p_screen_argmax_);
    TRY_PIPE("head_screen_gather_argmax_bf16",  p_hs_gather_argmax_bf16_);
    TRY_PIPE("head_screen_gather_argmax_p12",   p_hs_gather_argmax_p12_);
    TRY_PIPE("head_screen_gather_argmax_fp8",   p_hs_gather_argmax_fp8_);
    TRY_PIPE("head_screen_gather_argmax_nvfp4", p_hs_gather_argmax_nvfp4_);

#undef TRY_PIPE

    // Allocate persistent internal scratch buffers once (zero runtime malloc/Metal alloc):
    Status st = device.alloc_shared(16ULL * 204800ULL * sizeof(float), kDynamoTensorAlign, &screen_logits_buf_);
    if (!st.ok()) return st;
    st = device.alloc_shared(5ULL * 1024ULL * 1024ULL, kDynamoTensorAlign, &moe_aux_buf_);
    if (!st.ok()) return st;
    st = device.alloc_shared(64ULL * 1024ULL * 1024ULL, kDynamoTensorAlign, &nax_x_buf_);
    if (!st.ok()) return st;
    st = device.alloc_shared(1ULL * 1024ULL * 1024ULL, kDynamoTensorAlign, &nax_scale_buf_);
    if (!st.ok()) return st;
    st = device.alloc_shared(256ULL, kDynamoTensorAlign, &dummy_buf_);
    if (!st.ok()) return st;
    if (moe_aux_buf_.host_ptr) {
        std::memset(moe_aux_buf_.host_ptr, 0, 5ULL * 1024ULL * 1024ULL);
    }
    if (dummy_buf_.host_ptr) {
        std::memset(dummy_buf_.host_ptr, 0, 256);
    }
    (void)device.add_to_residency_shard(0, screen_logits_buf_);
    (void)device.add_to_residency_shard(0, moe_aux_buf_);
    (void)device.add_to_residency_shard(0, nax_x_buf_);
    (void)device.add_to_residency_shard(0, nax_scale_buf_);
    (void)device.add_to_residency_shard(0, dummy_buf_);

    const char* en_hf8   = std::getenv("DYNAMO_ENABLE_DENSE_HALF_FP8");
    const char* dis_hf8  = std::getenv("DYNAMO_DISABLE_DENSE_HALF_FP8");
    const char* en_p0h   = std::getenv("DYNAMO_ENABLE_FP8_PASS0_HALF");
    const char* dis_thf8 = std::getenv("DYNAMO_DISABLE_TURBO_HALF_FP8");
    const char* dis_mx8  = std::getenv("DYNAMO_DISABLE_MX_HALF_FP8");
    const char* dis_fnv  = std::getenv("DYNAMO_DISABLE_FAST_NV_NAX");
    const char* en_nv16  = std::getenv("DYNAMO_ENABLE_NV_F16_MOE");
    allow_dense_half_fp8_ = !(dis_hf8 && dis_hf8[0] != '\0' && dis_hf8[0] != '0');
    if (en_hf8 && en_hf8[0] != '\0') {
        allow_dense_half_fp8_ = (en_hf8[0] != '0');
    }
    allow_fp8_pass0_half_ = (en_p0h && en_p0h[0] != '\0' && en_p0h[0] != '0');
    allow_turbo_half_fp8_ = !(dis_thf8 && dis_thf8[0] != '\0' && dis_thf8[0] != '0');
    allow_mx_half_fp8_    = !(dis_mx8 && dis_mx8[0] != '\0' && dis_mx8[0] != '0');
    allow_fast_nv_nax_    = !(dis_fnv && dis_fnv[0] != '\0' && dis_fnv[0] != '0');
    allow_nv_f16_moe_     = (en_nv16 && en_nv16[0] != '\0' && en_nv16[0] != '0');
    initialized_ = true;
    return Status::Ok();
}

bool MoeDispatcher::alloc_nax_scratch(MetalCommandStream& s,
                                      uint64_t x_bytes,
                                      uint64_t sc_bytes,
                                      BufferView* out_x,
                                      BufferView* out_sc) {
    const uint64_t xb = (x_bytes  + 127ULL) & ~127ULL;
    const uint64_t sb = (sc_bytes + 127ULL) & ~127ULL;
    if (xb > nax_x_buf_.size || sb > nax_scale_buf_.size) return false;
    if ((xb > 0ULL && nax_x_off_ + xb > nax_x_buf_.size) ||
        (sb > 0ULL && nax_scale_off_ + sb > nax_scale_buf_.size)) {
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        nax_x_off_     = 0ULL;
        nax_scale_off_ = 0ULL;
    }
    if (out_x && xb > 0ULL) {
        *out_x = nax_x_buf_.view(nax_x_off_, x_bytes);
        nax_x_off_ += xb;
    }
    if (out_sc && sb > 0ULL) {
        *out_sc = nax_scale_buf_.view(nax_scale_off_, sc_bytes);
        nax_scale_off_ += sb;
    }
    return true;
}

// ============================================================================
// Reusable Single-Matrix Dense GEMV / NAX GEMM Dispatcher
// ============================================================================
void MoeDispatcher::encode_dense_linear(MetalCommandStream& s,
                                        const QuantWeightView& w,
                                        const BufferView& x,
                                        const BufferView& gate,
                                        const BufferView& y,
                                        uint32_t num_rows,
                                        bool f32_out,
                                        bool fuse_gate,
                                        bool exact_rows) {
    if (num_rows == 0 || w.rows == 0 || w.cols == 0) return;
    const BufferView dummy = dummy_buf_.view(0, 256);
    static const uint32_t kNaxMinM = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_NAX_MIN_M")) {
            const unsigned long v = std::strtoul(s, nullptr, 10);
            if (v >= 2ul && v <= 64ul) return static_cast<uint32_t>(v);
        }
        return 5u;
    }();
    const bool use_nax = !exact_rows && (num_rows >= kNaxMinM);

    if (use_nax) {
        static const bool kV010DenseLegacy = (std::getenv("DYNAMO_V010_DENSE_LEGACY") != nullptr);
        static const bool kV013DenseLegNax = (std::getenv("DYNAMO_V013_DENSE_LEGACY") != nullptr);
        static const bool kV017DenseLegacy = (std::getenv("DYNAMO_V017_DENSE_LEGACY") != nullptr);
        const bool v013_nax_auto = !kV013DenseLegNax && (v013_dense_mode_ != V013DenseMode::Legacy);
        const bool has_fg = (fuse_gate && gate.valid());
        const bool v017_sb8_auto_ok = !kV017DenseLegacy && !kV010DenseLegacy && !f32_out &&
            (r64_dense_mode_ == R64DenseMode::Auto) && (r32_dense_mode_ == R32DenseMode::Auto) &&
            (w.rows >= 256u && w.rows <= 3072u) && ((w.cols & 127u) == 0u) &&
            is_aligned16(w.data) && is_aligned16(y) && (has_fg || is_aligned16(x));
        const bool want_v017_q_dense =
            (w.quant_kind == QuantKind::FP8_PerRow &&
             (fp8_dense_mode_ == Fp8DenseMode::V017Sb8K128 ||
              (v017_sb8_auto_ok && fp8_dense_mode_ == Fp8DenseMode::Auto &&
               num_rows >= 5u && num_rows <= (has_fg ? 16u : 32u)))) ||
            (is_nvfp4(w.quant_kind) &&
             (nvfp4_dense_mode_ == Nvfp4DenseMode::V017Sb8K128 ||
              (v017_sb8_auto_ok && nvfp4_dense_mode_ == Nvfp4DenseMode::Auto && num_rows >= 5u && num_rows <= 32u)));
        const bool is_r64_range = (num_rows >= 33u && num_rows <= 64u);
        const bool is_r17_64    = (num_rows >= 17u && num_rows <= 64u);
        const bool is_r5_16     = (num_rows >= 5u  && num_rows <= 16u);
        const bool r64_auto     = is_r64_range && (r64_dense_mode_ == R64DenseMode::Auto);
        const bool dense_auto_ok = !kV010DenseLegacy && !want_v017_q_dense && (r64_dense_mode_ == R64DenseMode::Auto) &&
                                   (r32_dense_mode_ == R32DenseMode::Auto) && (fp8_dense_mode_ == Fp8DenseMode::Auto);
        const bool want_m32_4sg_auto  = dense_auto_ok && !f32_out && (w.rows < 4096u) &&
            ((is_r17_64 && (is_nvfp4(w.quant_kind) || (w.quant_kind == QuantKind::FP8_PerRow && !(fuse_gate && gate.valid())))) ||
             (v013_nax_auto && is_r5_16 && is_nvfp4(w.quant_kind)));
        const bool want_m64_bn32_auto = dense_auto_ok && !want_m32_4sg_auto && !f32_out &&
            (((is_r17_64 || (v013_nax_auto && is_r5_16)) && (w.rows >= 4096u) &&
              (is_nvfp4(w.quant_kind) || (w.quant_kind == QuantKind::FP8_PerRow && !(fuse_gate && gate.valid())))) ||
             (v013_nax_auto && is_r5_16 && (w.rows < 4096u) && w.quant_kind == QuantKind::FP8_PerRow && !(fuse_gate && gate.valid())));
        const bool force_m64_bn32 = (r64_dense_mode_ == R64DenseMode::M64Bn32) ||
                                    (w.quant_kind == QuantKind::FP8_PerRow && fp8_dense_mode_ == Fp8DenseMode::M64Bn32);
        const bool force_m32_4sg  = (r64_dense_mode_ == R64DenseMode::M32_4sg) ||
                                    (w.quant_kind == QuantKind::FP8_PerRow && fp8_dense_mode_ == Fp8DenseMode::M32_4sg);
        const bool r64_auto_32  = r64_auto && !want_m64_bn32_auto && !want_m32_4sg_auto && !want_v017_q_dense &&
            ((!f32_out && w.rows <= 4096u &&
              (is_nvfp4(w.quant_kind) || w.quant_kind == QuantKind::FP8_PerRow || w.quant_kind == QuantKind::P12_Lossless)) ||
             (f32_out && is_nvfp4(w.quant_kind) && num_rows <= 52u));
        const bool r64_force_32 = (is_r64_range && (r64_dense_mode_ == R64DenseMode::Bm32x2)) || r64_auto_32;
        const bool r64_force_64 = is_r64_range && (r64_dense_mode_ == R64DenseMode::Bm64);
        const bool r64_force_hf = is_r64_range && (r64_dense_mode_ == R64DenseMode::HalfFp8);

        // 1a-0) v0.13.0/v0.14.0/v0.15.0/v0.17.0 Zero-padded static-slice `half x fp8_e4m3` F32 NAX (`lm_head_full`, `R = 5..63`, `V=200058`!):
        //   ABBA verified: R=5..16 `16x32`, R=17..32 `32x32`, R=33..48 `48x32w3` (single-pass grid_y=1, +16..27%!), R=49..63 `64x64`.
        static const bool kV014DenseLegacy = (std::getenv("DYNAMO_V014_DENSE_LEGACY") != nullptr);
        static const bool kV015DenseLegacy = (std::getenv("DYNAMO_V015_DENSE_LEGACY") != nullptr);
        const bool is_v013_lmh_ov = f32_out && (w.quant_kind == QuantKind::FP8_PerRow) && ((w.cols & 7u) == 0u) &&
            (v013_dense_mode_ >= V013DenseMode::LmHead16x32 && v013_dense_mode_ <= V013DenseMode::LmHead48x32w3);
        const uint32_t lmh_max_r = kV014DenseLegacy ? 47u : 63u;
        const bool is_v013_lmh_auto = v013_nax_auto && (v013_dense_mode_ == V013DenseMode::Auto) &&
            dense_auto_ok && allow_dense_half_fp8_ && f32_out &&
            (w.quant_kind == QuantKind::FP8_PerRow) && ((w.cols & 7u) == 0u) &&
            (num_rows >= 5u && num_rows <= lmh_max_r);
        if (is_v013_lmh_ov || is_v013_lmh_auto) {
            V013DenseMode lmh_eff = v013_dense_mode_;
            if (is_v013_lmh_auto) {
                if (num_rows <= 16u)                           lmh_eff = V013DenseMode::LmHead16x32;
                else if (num_rows <= 32u)                      lmh_eff = V013DenseMode::LmHead32x32;
                else if (!kV017DenseLegacy && num_rows <= 48u) lmh_eff = V013DenseMode::LmHead48x32w3;
                else if (!kV015DenseLegacy && num_rows <= 48u) lmh_eff = V013DenseMode::LmHead16x64;
                else                                           lmh_eff = V013DenseMode::LmHead64x64;
            }
            uint32_t bm = 64u, bn = 64u, nsg = 4u;
            const MetalPipeline* lpipe = &p_nax_half_fp8_sc_f32_64_;
            switch (lmh_eff) {
                case V013DenseMode::LmHead16x32:   bm = 16u; bn = 32u; nsg = 2u; lpipe = &p_nax_half_fp8_sc_f32_16x32_;   break;
                case V013DenseMode::LmHead32x32:   bm = 32u; bn = 32u; nsg = 2u; lpipe = &p_nax_half_fp8_sc_f32_32x32_;   break;
                case V013DenseMode::LmHead64x64:   bm = 64u; bn = 64u; nsg = 4u; lpipe = &p_nax_half_fp8_sc_f32_64_;      break;
                case V013DenseMode::LmHead16x64:   bm = 16u; bn = 64u; nsg = 2u; lpipe = &p_nax_half_fp8_sc_f32_16x64_;   break;
                case V013DenseMode::LmHead48x32w3: bm = 48u; bn = 32u; nsg = 3u; lpipe = &p_nax_half_fp8_sc_f32_48x32w3_; break;
                default: break;
            }
            const uint32_t m_pad = ceil_div(num_rows, bm) * bm;
            BufferView x_h{}, x_sc{};
            if (alloc_nax_scratch(s, uint64_t(m_pad) * w.cols * 2ULL, uint64_t(m_pad) * 4ULL, &x_h, &x_sc)) {
                struct { uint32_t m, k, flags, m_pad; } cp{num_rows, w.cols, (fuse_gate && gate.valid()) ? 1u : 0u, m_pad};
                BufferView cbufs[4] = {x, or_dummy(gate, dummy), x_h, x_sc};
                if (m_pad <= 64u) {
                    s.dispatch_threadgroups(p_nax_cast_half_rowscale_1sg_, m_pad, 1u, 1u,
                                            32u, 1u, 1u, cbufs, 4u, &cp, sizeof(cp));
                } else {
                    s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(m_pad, 8u), 1u, 1u,
                                            256u, 1u, 1u, cbufs, 4u, &cp, sizeof(cp));
                }
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                NaxGemmParams np{};
                np.m       = num_rows;
                np.n       = w.rows;
                np.k       = w.cols;
                np.swz_log = (dense_swz_log_ != 0u) ? dense_swz_log_
                           : ((!kV015DenseLegacy && lmh_eff == V013DenseMode::LmHead16x64) ? 3u : 0u);
                np.flags   = (w.scales.size >= uint64_t(w.rows) * sizeof(float)) ? 2u : 0u;
                np.pad[0]  = m_pad;
                BufferView gbufs[5] = {x_h, w.data, x_sc, or_dummy(w.scales, dummy), y};
                s.dispatch_threadgroups(*lpipe, ceil_div(w.rows, bn), ceil_div(num_rows, bm), 1u,
                                        nsg * 32u, 1u, 1u, gbufs, 5u, &np, sizeof(np));
                return;
            }
        }

        // 1a) v0.9.0/v0.10.0/v0.15.0/v0.17.0 FP8_PerRow dense NAX (Zero-padded `half x fp8_e4m3` + `FP8 -> BF16` DqBf!):
        if (w.quant_kind == QuantKind::FP8_PerRow && (w.cols & 7u) == 0u && !want_v017_q_dense &&
            !force_m64_bn32 && !force_m32_4sg && !want_m64_bn32_auto && !want_m32_4sg_auto) {
            static const bool kLegacyFp8Dense = (std::getenv("DYNAMO_FP8_DENSE_LEGACY") != nullptr);
            Fp8DenseMode fp8_eff = fp8_dense_mode_;
            if (fp8_eff == Fp8DenseMode::Auto) {
                if (!kLegacyFp8Dense && allow_dense_half_fp8_ &&
                    r64_dense_mode_ == R64DenseMode::Auto && r32_dense_mode_ == R32DenseMode::Auto && !f32_out) {
                    if (fuse_gate && gate.valid() && num_rows >= 5u && num_rows <= 64u) {
                        fp8_eff = (num_rows <= 48u) ? Fp8DenseMode::Half16x32 : Fp8DenseMode::Half64x32;
                    } else if (!kV015DenseLegacy && fuse_gate && gate.valid() && num_rows >= 1024u) {
                        fp8_eff = Fp8DenseMode::Half64x64;
                    } else {
                        fp8_eff = Fp8DenseMode::Legacy;
                    }
                } else {
                    fp8_eff = Fp8DenseMode::Legacy;
                }
            }
            if (fp8_eff == Fp8DenseMode::DqBf128x64 || fp8_eff == Fp8DenseMode::DqBf128x128 || fp8_eff == Fp8DenseMode::SplitDqBf128x128) {
                if ((w.cols & 15u) == 0u && is_aligned16(w.data)) {
                    const uint64_t w_dq_b  = (uint64_t(w.rows) * w.cols * 2ULL + 127ULL) & ~127ULL;
                    const bool need_x_tmp  = (fuse_gate && gate.valid());
                    const uint64_t x_tmp_b = need_x_tmp ? ((uint64_t(num_rows) * w.cols * 2ULL + 127ULL) & ~127ULL) : 0ULL;
                    BufferView pool{};
                    if ((w_dq_b + x_tmp_b <= 48ULL * 1024ULL * 1024ULL) &&
                        (need_x_tmp || is_aligned16(x)) &&
                        alloc_nax_scratch(s, w_dq_b + x_tmp_b, 0ULL, &pool, nullptr)) {
                        BufferView w_dq = pool.slice(0, uint64_t(w.rows) * w.cols * 2ULL);
                        BufferView x_in = need_x_tmp ? pool.slice(w_dq_b, uint64_t(num_rows) * w.cols * 2ULL) : x;
                        const uint32_t dq_flags = (w.scales.size >= uint64_t(w.rows) * sizeof(float)) ? 2u : 0u;
                        struct { uint32_t nrows, k, flags, pad; } dqp{w.rows, w.cols, dq_flags, 0u};
                        BufferView dqbufs[3] = {w.data, or_dummy(w.scales, dummy), w_dq};
                        s.dispatch_threadgroups(p_nax_dequant_fp8_bf16_, ceil_div(w.rows, 4u), 1u, 1u,
                                                128u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                        if (need_x_tmp) {
                            struct { uint32_t m, k; } dims{num_rows, w.cols};
                            BufferView gbufs[3] = {x, gate, x_in};
                            if (num_rows <= 64u) {
                                s.dispatch_threadgroups(p_nax_apply_gate_bf16_2d_, ceil_div(w.cols >> 3, 32u), num_rows, 1u,
                                                        32u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                            } else {
                                s.dispatch_threadgroups(p_nax_apply_gate_bf16_,
                                                        ceil_div(num_rows, 8u), 1u, 1u,
                                                        256u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                            }
                        }
                        s.stage_barrier(StageBarrier::DispatchToDispatch);

                        const bool use_128n = (fp8_eff == Fp8DenseMode::DqBf128x128 || fp8_eff == Fp8DenseMode::SplitDqBf128x128);
                        const uint32_t bm = 128u, bn = use_128n ? 128u : 64u;
                        const MetalPipeline& dpipe = use_128n
                            ? (f32_out ? p_nax_dq_f32_128x128_ : p_nax_dq_bf_128x128_)
                            : (f32_out ? p_nax_dq_f32_128x64_  : p_nax_dq_bf_128x64_);
                        NaxGemmParams np{};
                        np.m           = num_rows;
                        np.n           = w.rows;
                        np.k           = w.cols;
                        np.swz_log     = (dense_swz_log_ != 0u) ? dense_swz_log_
                                       : ((num_rows >= 256u && w.rows >= 256u && !f32_out) ? 3u : 0u);
                        np.flags       = (dq_flags != 0u) ? 4u : 0u; // smode=2 (per-row) or 0 (scalar) w/ outer_denom=0 -> FP8*256!
                        np.outer_denom = 0.0f;
                        BufferView bufs[5] = {w_dq, or_dummy(w.scales, dummy), x_in, dummy, y};
                        s.dispatch_threadgroups(dpipe, ceil_div(w.rows, bn), ceil_div(num_rows, bm), 1u,
                                                256u, 1u, 1u, bufs, 5u, &np, sizeof(np));
                        return;
                    }
                }
            } else if (fp8_eff != Fp8DenseMode::Legacy) {
                uint32_t bm = 64u, bn = 64u, nsg = 4u;
                const MetalPipeline* pipe = f32_out ? &p_nax_half_fp8_sc_f32_64_ : &p_nax_half_fp8_sc_bf16_64_;
                switch (fp8_eff) {
                    case Fp8DenseMode::Half16x32:
                        if (!f32_out) { bm = 16u; bn = 32u; nsg = 2u; pipe = &p_nax_half_fp8_sc_bf16_16x32_; }
                        else          { bm = 32u; bn = 64u; nsg = 2u; pipe = &p_nax_half_fp8_sc_f32_32_; }
                        break;
                    case Fp8DenseMode::Half64x32:
                        if (!f32_out) { bm = 64u; bn = 32u; nsg = 4u; pipe = &p_nax_half_fp8_sc_bf16_64x32_; }
                        else          { bm = 64u; bn = 64u; nsg = 4u; pipe = &p_nax_half_fp8_sc_f32_64_; }
                        break;
                    case Fp8DenseMode::Half64x64:
                        bm = 64u; bn = 64u; nsg = 4u;
                        pipe = f32_out ? &p_nax_half_fp8_sc_f32_64_ : &p_nax_half_fp8_sc_bf16_64_;
                        break;
                    case Fp8DenseMode::Half128x64:
                        if (!f32_out) { bm = 128u; bn = 64u;  nsg = 8u; pipe = &p_nax_half_fp8_sc_bf16_128x64_; }
                        else          { bm = 64u;  bn = 64u;  nsg = 4u; pipe = &p_nax_half_fp8_sc_f32_64_; }
                        break;
                    case Fp8DenseMode::Half128x128:
                        bm = 128u; bn = 128u; nsg = 8u;
                        pipe = f32_out ? &p_nax_half_fp8_sc_f32_128x128_ : &p_nax_half_fp8_sc_bf16_128x128_;
                        break;
                    default: break;
                }
                const uint32_t m_pad = ceil_div(num_rows, bm) * bm;
                BufferView x_h{}, x_sc{};
                if (alloc_nax_scratch(s, uint64_t(m_pad) * w.cols * 2ULL, uint64_t(m_pad) * 4ULL, &x_h, &x_sc)) {
                    struct { uint32_t m, k, flags, m_pad; } cp{num_rows, w.cols, (fuse_gate && gate.valid()) ? 1u : 0u, m_pad};
                    BufferView cbufs[4] = {x, or_dummy(gate, dummy), x_h, x_sc};
                    if (m_pad <= 64u) {
                        s.dispatch_threadgroups(p_nax_cast_half_rowscale_1sg_, m_pad, 1u, 1u,
                                                32u, 1u, 1u, cbufs, 4u, &cp, sizeof(cp));
                    } else {
                        s.dispatch_threadgroups(p_nax_cast_half_rowscale_,
                                                ceil_div(m_pad, 8u), 1u, 1u,
                                                256u, 1u, 1u, cbufs, 4u, &cp, sizeof(cp));
                    }
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    NaxGemmParams np{};
                    np.m       = num_rows;
                    np.n       = w.rows;
                    np.k       = w.cols;
                    np.swz_log = (dense_swz_log_ != 0u) ? dense_swz_log_
                               : ((num_rows >= 256u && w.rows >= 256u && !f32_out) ? 3u : 0u);
                    np.flags   = (w.scales.size >= uint64_t(w.rows) * sizeof(float)) ? 2u : 0u;
                    np.pad[0]  = m_pad;
                    BufferView gbufs[5] = {x_h, w.data, x_sc, or_dummy(w.scales, dummy), y};
                    s.dispatch_threadgroups(*pipe, ceil_div(w.rows, bn), ceil_div(num_rows, bm), 1u,
                                            nsg * 32u, 1u, 1u, gbufs, 5u, &np, sizeof(np));
                    return;
                }
            }
        }

        // 1) Native zero-`s_bf` (`cb.store` + L2 swizzle, 53-55 TF/s, +8-23% vs staged FP8!) row-scaled `half x fp8_e4m3`:
        //    Handles both BF16 (`wo_proj` w/ fused gate, `in_proj` splits) and F32 (`lm_head_full`) with 0-ULP BF16 error!
        if ((r64_force_hf || (allow_dense_half_fp8_ && !want_v017_q_dense && !r64_force_32 && !r64_force_64 && !want_m64_bn32_auto && !want_m32_4sg_auto && !force_m64_bn32 && !force_m32_4sg)) &&
            w.quant_kind == QuantKind::FP8_PerRow && num_rows >= 48u && (w.cols & 7u) == 0u) {
            BufferView x_h{}, x_sc{};
            if (alloc_nax_scratch(s, uint64_t(num_rows) * w.cols * 2ULL, uint64_t(num_rows) * 4ULL, &x_h, &x_sc)) {
                struct { uint32_t m, k, flags, pad; } cp{num_rows, w.cols, (fuse_gate && gate.valid()) ? 1u : 0u, 0u};
                BufferView cbufs[4] = {x, or_dummy(gate, dummy), x_h, x_sc};
                s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(num_rows, 8u), 1u, 1u,
                                        256u, 1u, 1u, cbufs, 4u, &cp, sizeof(cp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                const bool use_64   = (num_rows >= 48u);
                const uint32_t bm   = use_64 ? 64u : 32u;
                const uint32_t nsg  = use_64 ? 4u  : 2u;
                const MetalPipeline& pipe = f32_out
                    ? (use_64 ? p_nax_half_fp8_sc_f32_64_  : p_nax_half_fp8_sc_f32_32_)
                    : (use_64 ? p_nax_half_fp8_sc_bf16_64_ : p_nax_half_fp8_sc_bf16_32_);
                NaxGemmParams np{};
                np.m       = num_rows;
                np.n       = w.rows;
                np.k       = w.cols;
                np.swz_log = (num_rows >= 256u && w.rows >= 256u && !f32_out) ? 3u : 0u;
                np.flags   = (w.scales.size >= uint64_t(w.rows) * sizeof(float)) ? 2u : 0u;
                BufferView gbufs[5] = {x_h, w.data, x_sc, or_dummy(w.scales, dummy), y};
                s.dispatch_threadgroups(pipe, ceil_div(w.rows, 64u), ceil_div(num_rows, bm), 1u,
                                        nsg * 32u, 1u, 1u, gbufs, 5u, &np, sizeof(np));
                return;
            }
        }

        // 1b) v0.7.0/v0.11.0/v0.15.0/v0.17.0 High-throughput NVFP4_G16 Dense NAX (`wo_proj`, `lm_head_full`, `in_proj` splits):
        static const bool kV011DenseLegacy = (std::getenv("DYNAMO_V011_DENSE_LEGACY") != nullptr);
        if (is_nvfp4(w.quant_kind) && !want_v017_q_dense &&
            ((nvfp4_dense_mode_ != Nvfp4DenseMode::Auto && nvfp4_dense_mode_ != Nvfp4DenseMode::Legacy64 && num_rows >= 32u) ||
             (nvfp4_dense_mode_ == Nvfp4DenseMode::Auto && num_rows >= 65u))) {
            const Nvfp4DenseMode dq_auto_mode = kV011DenseLegacy ? Nvfp4DenseMode::DqBf128x64
                : ((!kV015DenseLegacy && !f32_out && num_rows >= 1024u)
                   ? Nvfp4DenseMode::V015DqBf64x128Ps
                   : Nvfp4DenseMode::DqBf128x128);
            const Nvfp4DenseMode eff = (nvfp4_dense_mode_ == Nvfp4DenseMode::Auto)
                ? ((num_rows >= ((fuse_gate && gate.valid()) ? 1024u : 512u)) ? dq_auto_mode : Nvfp4DenseMode::Pipe64x64K32)
                : nvfp4_dense_mode_;
            const bool is_nv_ps = (eff == Nvfp4DenseMode::V015DqBf64x128Ps);
            if (is_nv_ps && !f32_out && (w.cols & 15u) == 0u) {
                const uint64_t w_dq_b  = (uint64_t(w.rows) * w.cols * 2ULL + 127ULL) & ~127ULL;
                const bool need_x_tmp  = (fuse_gate && gate.valid());
                const uint64_t x_tmp_b = need_x_tmp ? ((uint64_t(num_rows) * w.cols * 2ULL + 127ULL) & ~127ULL) : 0ULL;
                BufferView pool{};
                if ((need_x_tmp || is_aligned16(x)) &&
                    alloc_nax_scratch(s, w_dq_b + x_tmp_b, 0ULL, &pool, nullptr)) {
                    BufferView w_dq = pool.slice(0, uint64_t(w.rows) * w.cols * 2ULL);
                    BufferView x_in = need_x_tmp ? pool.slice(w_dq_b, uint64_t(num_rows) * w.cols * 2ULL) : x;
                    struct { uint32_t nrows, K, flags; float outer_denom; } dqp{
                        w.rows, w.cols,
                        ((w.amax.size >= uint64_t(w.rows) * sizeof(float)) ? 1u : 0u) |
                        (((w.data.gpu_addr & 7ULL) == 0ULL) ? 2u : 0u) |
                        (((w.data.gpu_addr & 15ULL) == 0ULL) ? 4u : 0u) |
                        (((w.scales.gpu_addr & 1ULL) == 0ULL) ? 8u : 0u),
                        (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom
                    };
                    const uint32_t nblk16 = uint32_t(uint64_t(w.rows) * (w.cols >> 4));
                    BufferView dqbufs[4] = {w.data, or_dummy(w.scales, dummy), or_dummy(w.amax, dummy), w_dq};
                    s.dispatch_threadgroups(p_nax_dequant_nv_ps_bf16_, ceil_div(nblk16, 512u), 1u, 1u,
                                            256u, 1u, 1u, dqbufs, 4u, &dqp, sizeof(dqp));
                    if (need_x_tmp) {
                        struct { uint32_t m, k; } dims{num_rows, w.cols};
                        BufferView gbufs[3] = {x, gate, x_in};
                        s.dispatch_threadgroups(p_nax_apply_gate_bf16_,
                                                ceil_div(num_rows, 8u), 1u, 1u,
                                                256u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                    }
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    NaxGemmParams np{};
                    np.m = num_rows; np.n = w.rows; np.k = w.cols;
                    np.swz_log = (dense_swz_log_ != 0u) ? dense_swz_log_ : ((num_rows >= 256u && w.rows >= 256u) ? 3u : 0u);
                    BufferView bufs[3] = {w_dq, x_in, y};
                    s.dispatch_threadgroups(p_nax_dq_bf_64x128_ps_,
                                            ceil_div(w.rows, 128u), ceil_div(num_rows, 64u), 1u,
                                            128u, 1u, 1u, bufs, 3u, &np, sizeof(np));
                    return;
                }
            }
            const bool is_dq = (eff == Nvfp4DenseMode::DqBf64x64 || eff == Nvfp4DenseMode::DqBf128x64 ||
                                eff == Nvfp4DenseMode::DqBf64x128 || eff == Nvfp4DenseMode::DqBf128x128 ||
                                eff == Nvfp4DenseMode::SplitDqBf128x128);
            if (is_dq && (w.cols & 15u) == 0u) {
                const uint64_t w_dq_b = (uint64_t(w.rows) * w.cols * 2ULL + 127ULL) & ~127ULL;
                const bool need_x_tmp = (fuse_gate && gate.valid());
                const uint64_t x_tmp_b = need_x_tmp ? ((uint64_t(num_rows) * w.cols * 2ULL + 127ULL) & ~127ULL) : 0ULL;
                BufferView pool{};
                if ((need_x_tmp || is_aligned16(x)) &&
                    alloc_nax_scratch(s, w_dq_b + x_tmp_b, 0ULL, &pool, nullptr)) {
                    BufferView w_dq = pool.slice(0, uint64_t(w.rows) * w.cols * 2ULL);
                    BufferView x_in = need_x_tmp ? pool.slice(w_dq_b, uint64_t(num_rows) * w.cols * 2ULL) : x;
                    struct { uint32_t nblk16, wa_flags; } dqp{
                        uint32_t(uint64_t(w.rows) * (w.cols >> 4)),
                        (((w.data.gpu_addr & 7ULL) == 0ULL) ? 1u : 0u) |
                        (((w.data.gpu_addr & 15ULL) == 0ULL) ? 2u : 0u) |
                        (((w.scales.gpu_addr & 1ULL) == 0ULL) ? 4u : 0u)
                    };
                    BufferView dqbufs[3] = {w.data, or_dummy(w.scales, dummy), w_dq};
                    s.dispatch_threadgroups(p_nax_dequant_nv_bf16_, ceil_div(dqp.nblk16, 512u), 1u, 1u,
                                            256u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                    if (need_x_tmp) {
                        struct { uint32_t m, k; } dims{num_rows, w.cols};
                        BufferView gbufs[3] = {x, gate, x_in};
                        s.dispatch_threadgroups(p_nax_apply_gate_bf16_, ceil_div(num_rows, 8u), 1u, 1u,
                                                256u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                    }
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    uint32_t bm = 64u, bn = 64u, tg_x = 128u;
                    const MetalPipeline* dpipe = f32_out ? &p_nax_dq_f32_64x64_ : &p_nax_dq_bf_64x64_;
                    if (eff == Nvfp4DenseMode::DqBf128x64) {
                        bm = 128u; bn = 64u; tg_x = 256u;
                        dpipe = f32_out ? &p_nax_dq_f32_128x64_ : &p_nax_dq_bf_128x64_;
                    } else if (eff == Nvfp4DenseMode::DqBf64x128) {
                        bm = 64u; bn = 128u; tg_x = 256u;
                        dpipe = f32_out ? &p_nax_dq_f32_64x128_ : &p_nax_dq_bf_64x128_;
                    } else if (eff == Nvfp4DenseMode::DqBf128x128 || eff == Nvfp4DenseMode::SplitDqBf128x128) {
                        bm = 128u; bn = 128u; tg_x = 256u;
                        dpipe = f32_out ? &p_nax_dq_f32_128x128_ : &p_nax_dq_bf_128x128_;
                    }
                    NaxGemmParams np{};
                    np.m           = num_rows;
                    np.n           = w.rows;
                    np.k           = w.cols;
                    np.swz_log     = (dense_swz_log_ != 0u) ? dense_swz_log_
                                   : ((num_rows >= 256u && w.rows >= 256u && !f32_out) ? 3u : 0u);
                    np.outer_denom = (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom;
                    np.flags       = (w.amax.size >= uint64_t(w.rows) * sizeof(float)) ? 4u : 0u;
                    BufferView bufs[5] = {w_dq, or_dummy(w.amax, dummy), x_in, dummy, y};
                    s.dispatch_threadgroups(*dpipe, ceil_div(w.rows, bn), ceil_div(num_rows, bm), 1u,
                                            tg_x, 1u, 1u, bufs, 5u, &np, sizeof(np));
                    return;
                }
            }
            if ((w.cols & 31u) == 0u) {
                BufferView x_in = x;
                bool ok = true;
                if (fuse_gate && gate.valid()) {
                    BufferView x_g{};
                    ok = alloc_nax_scratch(s, uint64_t(num_rows) * w.cols * 2ULL, 0ULL, &x_g, nullptr);
                    if (ok) {
                        struct { uint32_t m, k; } dims{num_rows, w.cols};
                        BufferView gbufs[3] = {x, gate, x_g};
                        s.dispatch_threadgroups(p_nax_apply_gate_bf16_, ceil_div(num_rows, 8u), 1u, 1u,
                                                256u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                        x_in = x_g;
                    }
                }
                if (ok && !is_aligned16(x_in)) ok = false;
                if (ok) {
                    NaxGemmParams np{};
                    np.m           = num_rows;
                    np.n           = w.rows;
                    np.k           = w.cols;
                    np.swz_log     = (dense_swz_log_ != 0u) ? dense_swz_log_
                                   : ((num_rows >= 256u && w.rows >= 256u && !f32_out) ? 3u : 0u);
                    np.outer_denom = (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom;
                    np.flags       = (w.amax.size >= uint64_t(w.rows) * sizeof(float)) ? 4u : 0u;
                    BufferView bufs[6] = {w.data, or_dummy(w.scales, dummy), or_dummy(w.amax, dummy), x_in, dummy, y};
                    const MetalPipeline& p64 = f32_out ? p_nax_nv_pipe_f32_64x64k32_ : p_nax_nv_pipe_bf_64x64k32_;
                    s.dispatch_threadgroups(p64, ceil_div(w.rows, 64u), ceil_div(num_rows, 64u), 1u,
                                            128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                    return;
                }
            }
        }

        // 1c) v0.9.0/v0.10.0 Lossless P12 NAX (4-SG high-occupancy `k32`/`k64` + `M16`/`M32v2`
        //     + `P12 -> BF16` Dequant Zero-TG `64x64`/`128x64` BF16 NAX!):
        if (w.quant_kind == QuantKind::P12_Lossless) {
            static const bool kLegacyP12Dense  = (std::getenv("DYNAMO_P12_LEGACY") != nullptr);
            static const bool kV016DenseLegacy = (std::getenv("DYNAMO_V016_DENSE_LEGACY") != nullptr);
            P12DenseMode p12_eff = p12_dense_mode_;
            if (p12_eff == P12DenseMode::Auto) {
                if (!kLegacyP12Dense && r64_dense_mode_ == R64DenseMode::Auto && r32_dense_mode_ == R32DenseMode::Auto) {
                    if (!kV016DenseLegacy && !kV010DenseLegacy && num_rows <= 64u) {
                        if (f32_out && ((w.cols & 127u) == 0u))  p12_eff = P12DenseMode::V016Sb8K128; // lm_head 1.03-1.20x!
                        else if (!kV017DenseLegacy && !f32_out && num_rows >= 13u && w.rows >= 256u && w.rows <= 3072u && ((w.cols & 127u) == 0u))
                                                                 p12_eff = P12DenseMode::V016Sb8K128; // v0.17: wo_proj 1.16x cold!
                        else if (!f32_out && num_rows <= 32u)    p12_eff = P12DenseMode::V016Db8K64;  // wo_proj 1.12-1.20x!
                        else if (!f32_out && num_rows <= 64u)    p12_eff = P12DenseMode::V016Sb4K64;  // wo_proj 1.04-1.08x!
                        else                                     p12_eff = P12DenseMode::M64_4sg;
                    } else if (!kV010DenseLegacy) {
                        if (num_rows <= 12u)        p12_eff = P12DenseMode::M64_4sg;
                        else if (num_rows <= 32u)   p12_eff = P12DenseMode::M32_4sg;
                        else if (num_rows <= 64u)   p12_eff = P12DenseMode::M64_4sg;
                        else if (num_rows <= 160u)  p12_eff = P12DenseMode::M32v2;
                        else if (num_rows <= 384u)  p12_eff = P12DenseMode::DqBf64x64;
                        else if (!kV015DenseLegacy && !kV014DenseLegacy && !f32_out && num_rows >= 1024u && !std::getenv("DYNAMO_V012_PREFILL_DENSE_LEGACY"))
                            p12_eff = P12DenseMode::V015DqBf64x128Ps;
                        else if ((num_rows <= 1536u || !kV014DenseLegacy) && !std::getenv("DYNAMO_V012_PREFILL_DENSE_LEGACY")) p12_eff = P12DenseMode::DqBf128x128;
                        else                        p12_eff = P12DenseMode::DqBf128x64;
                    } else {
                        if (num_rows <= 8u && !f32_out)  p12_eff = P12DenseMode::M16;
                        else if (num_rows <= 160u)       p12_eff = P12DenseMode::M32v2;
                        else if (num_rows <= 384u)       p12_eff = P12DenseMode::DqBf64x64;
                        else                             p12_eff = P12DenseMode::DqBf128x64;
                    }
                } else {
                    p12_eff = P12DenseMode::Legacy;
                }
            }
            if (p12_eff != P12DenseMode::Legacy) {
                const bool is_dq = (p12_eff == P12DenseMode::DqBf64x64 || p12_eff == P12DenseMode::DqBf128x64 ||
                                    p12_eff == P12DenseMode::DqBf64x128 || p12_eff == P12DenseMode::DqBf128x128 ||
                                    p12_eff == P12DenseMode::V015DqBf64x128Ps);
                if (is_dq && (w.cols & 7u) == 0u) {
                    const uint64_t w_dq_b = (uint64_t(w.rows) * w.cols * 2ULL + 127ULL) & ~127ULL;
                    const bool need_x_tmp = (fuse_gate && gate.valid());
                    const uint64_t x_tmp_b = need_x_tmp ? ((uint64_t(num_rows) * w.cols * 2ULL + 127ULL) & ~127ULL) : 0ULL;
                    BufferView pool{};
                    if ((w_dq_b + x_tmp_b <= 48ULL * 1024ULL * 1024ULL) &&
                        (need_x_tmp || is_aligned16(x)) &&
                        alloc_nax_scratch(s, w_dq_b + x_tmp_b, 0ULL, &pool, nullptr)) {
                        BufferView w_dq = pool.slice(0, uint64_t(w.rows) * w.cols * 2ULL);
                        BufferView x_in = need_x_tmp ? pool.slice(w_dq_b, uint64_t(num_rows) * w.cols * 2ULL) : x;
                        struct { uint32_t nrows, k; } dqp{w.rows, w.cols};
                        BufferView dqbufs[3] = {w.data, or_dummy(w.scales, dummy), w_dq};
                        s.dispatch_threadgroups(p_nax_dequant_p12_bf16_,
                                                ceil_div(w.rows, 4u), 1u, 1u,
                                                128u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                        if (need_x_tmp) {
                            struct { uint32_t m, k; } dims{num_rows, w.cols};
                            BufferView gbufs[3] = {x, gate, x_in};
                            if (num_rows <= 64u) {
                                s.dispatch_threadgroups(p_nax_apply_gate_bf16_2d_, ceil_div(w.cols >> 3, 32u), num_rows, 1u,
                                                        32u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                            } else {
                                s.dispatch_threadgroups(p_nax_apply_gate_bf16_,
                                                        ceil_div(num_rows, 8u), 1u, 1u,
                                                        256u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                            }
                        }
                        s.stage_barrier(StageBarrier::DispatchToDispatch);

                        NaxGemmParams np{};
                        np.m       = num_rows;
                        np.n       = w.rows;
                        np.k       = w.cols;
                        np.swz_log = (dense_swz_log_ != 0u) ? dense_swz_log_
                                   : ((num_rows >= 256u && w.rows >= 256u && !f32_out) ? 3u : 0u);
                        if (!f32_out && p12_eff == P12DenseMode::V015DqBf64x128Ps) {
                            BufferView pbufs[3] = {w_dq, x_in, y};
                            s.dispatch_threadgroups(p_nax_dq_bf_64x128_ps_,
                                                    ceil_div(w.rows, 128u), ceil_div(num_rows, 64u), 1u,
                                                    128u, 1u, 1u, pbufs, 3u, &np, sizeof(np));
                            return;
                        }
                        uint32_t bm = 64u, bn = 64u, tg_x = 128u;
                        const MetalPipeline* dpipe = f32_out ? &p_nax_dq_f32_64x64_ : &p_nax_dq_bf_64x64_;
                        if (p12_eff == P12DenseMode::DqBf128x64) {
                            bm = 128u; bn = 64u; tg_x = 256u;
                            dpipe = f32_out ? &p_nax_dq_f32_128x64_ : &p_nax_dq_bf_128x64_;
                        } else if (p12_eff == P12DenseMode::DqBf64x128) {
                            bm = 64u; bn = 128u; tg_x = 256u;
                            dpipe = f32_out ? &p_nax_dq_f32_64x128_ : &p_nax_dq_bf_64x128_;
                        } else if (p12_eff == P12DenseMode::DqBf128x128) {
                            bm = 128u; bn = 128u; tg_x = 256u;
                            dpipe = f32_out ? &p_nax_dq_f32_128x128_ : &p_nax_dq_bf_128x128_;
                        }
                        np.flags   = 8u; // smode=3 -> exact identity 1.0f!
                        BufferView bufs[5] = {w_dq, dummy, x_in, dummy, y};
                        s.dispatch_threadgroups(*dpipe, ceil_div(w.rows, bn), ceil_div(num_rows, bm), 1u,
                                                tg_x, 1u, 1u, bufs, 5u, &np, sizeof(np));
                        return;
                    }
                }
                if (!is_dq && ((w.cols & 63u) == 0u) && (f32_out || is_aligned16(y))) {
                    BufferView x_in = x;
                    bool ok = true;
                    if (fuse_gate && gate.valid()) {
                        BufferView x_g{};
                        ok = alloc_nax_scratch(s, uint64_t(num_rows) * w.cols * 2ULL, 0ULL, &x_g, nullptr);
                        if (ok) {
                            struct { uint32_t m, k; } dims{num_rows, w.cols};
                            BufferView gbufs[3] = {x, gate, x_g};
                            if (num_rows <= 64u) {
                                s.dispatch_threadgroups(p_nax_apply_gate_bf16_2d_, ceil_div(w.cols >> 3, 32u), num_rows, 1u,
                                                        32u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                            } else {
                                s.dispatch_threadgroups(p_nax_apply_gate_bf16_, ceil_div(num_rows, 8u), 1u, 1u,
                                                        256u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                            }
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                            x_in = x_g;
                        }
                    }
                    if (ok && is_aligned16(x_in)) {
                        NaxGemmParams np{};
                        np.m = num_rows; np.n = w.rows; np.k = w.cols;
                        BufferView bufs[6] = {w.data, or_dummy(w.scales, dummy), dummy, x_in, dummy, y};
                        if (p12_eff == P12DenseMode::M16 && !f32_out) {
                            s.dispatch_threadgroups(p_nax_p12_bf16_m16_, ceil_div(w.rows, 32u), ceil_div(num_rows, 16u), 1u,
                                                    64u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::M32v2 || (p12_eff == P12DenseMode::M16 && f32_out)) {
                            s.dispatch_threadgroups(f32_out ? p_nax_p12_f32_m32_v2_ : p_nax_p12_bf16_m32_v2_,
                                                    ceil_div(w.rows, 32u), ceil_div(num_rows, 32u), 1u,
                                                    64u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::M32_4sg) {
                            s.dispatch_threadgroups(f32_out ? p_nax_p12_f32_m32_4sg_ : p_nax_p12_bf16_m32_4sg_,
                                                    ceil_div(w.rows, 32u), ceil_div(num_rows, 32u), 1u,
                                                    128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::M64_4sg) {
                            s.dispatch_threadgroups(f32_out ? p_nax_p12_f32_m64_4sg_ : p_nax_p12_bf16_m64_4sg_,
                                                    ceil_div(w.rows, 32u), ceil_div(num_rows, 64u), 1u,
                                                    128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::V016Sb4K64) {
                            np.swz_log = dense_swz_log_;
                            s.dispatch_threadgroups(f32_out ? p_nax_p12_f32_v016_sb4_k64_ : p_nax_p12_bf16_v016_sb4_k64_,
                                                    ceil_div(w.rows, 32u), ceil_div(num_rows, 64u), 1u,
                                                    128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::V016Db8K64 && !f32_out) {
                            np.swz_log = dense_swz_log_;
                            s.dispatch_threadgroups(p_nax_p12_bf16_v016_db8_k64_,
                                                    ceil_div(w.rows, 32u), ceil_div(num_rows, 64u), 1u,
                                                    128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::V016Sb8K128 && ((w.cols & 127u) == 0u)) {
                            np.swz_log = dense_swz_log_;
                            s.dispatch_threadgroups(f32_out ? p_nax_p12_f32_v016_sb8_k128_ : p_nax_p12_bf16_v016_sb8_k128_,
                                                    ceil_div(w.rows, 32u), ceil_div(num_rows, 64u), 1u,
                                                    256u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                            return;
                        }
                    }
                }
            }
        }

        // 2) Pre-fuse `attn_out * sigmoid(gate)` ONCE for `M >= 17` (or `>= 32` in Legacy mode)
        //    so the GEMM runs zero-`As` double-buffered / software-pipelined NAX without 36x redundant `exp(-g)`!
        const bool use_m32_dense = (r32_dense_mode_ != R32DenseMode::Legacy);
        const uint32_t pregate_min_m = use_m32_dense ? 5u : 32u;
        BufferView x_eff = x;
        bool fg_eff      = fuse_gate && gate.valid();
        if (fg_eff && num_rows >= pregate_min_m && (w.cols & 7u) == 0u) {
            BufferView x_g{};
            if (alloc_nax_scratch(s, uint64_t(num_rows) * w.cols * 2ULL, 0ULL, &x_g, nullptr)) {
                struct { uint32_t m, k; } dims{num_rows, w.cols};
                BufferView gbufs[3] = {x, gate, x_g};
                if (num_rows <= 64u) {
                    s.dispatch_threadgroups(p_nax_apply_gate_bf16_2d_, ceil_div(w.cols >> 3, 32u), num_rows, 1u,
                                            32u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                } else {
                    s.dispatch_threadgroups(p_nax_apply_gate_bf16_, ceil_div(num_rows, 8u), 1u, 1u,
                                            256u, 1u, 1u, gbufs, 3u, &dims, sizeof(dims));
                }
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                x_eff  = x_g;
                fg_eff = false;
            }
        }

        if (w.quant_kind == QuantKind::None && !fg_eff && is_aligned16(x_eff) && is_aligned16(w.data) && is_aligned16(y)) {
            const bool use_64 = !r64_force_32 && (r64_force_64 || (num_rows >= 48u));
            const uint32_t bm = use_64 ? 64u : 32u;
            const uint32_t nsg = use_64 ? 4u : 2u;
            const MetalPipeline& pipe = f32_out ? (use_64 ? p_nax_bf16_f32_64_ : p_nax_bf16_f32_32_)
                                                : (use_64 ? p_nax_bf16_bf16_64_ : p_nax_bf16_bf16_32_);
            NaxGemmParams np{};
            np.m = num_rows;
            np.n = w.rows;
            np.k = w.cols;
            np.swz_log = 0u;
            BufferView bufs[3] = {x_eff, w.data, y};
            s.dispatch_threadgroups(pipe, ceil_div(w.rows, 64u), ceil_div(num_rows, bm), 1u,
                                    nsg * 32u, 1u, 1u, bufs, 3u, &np, sizeof(np));
            return;
        }

        // Staged NAX path (handles fuse_gate BF16, P12, FP8_PerRow, software-pipelined NVFP4!)
        NaxGemmParams np{};
        np.m = num_rows;
        np.n = w.rows;
        np.k = w.cols;
        np.outer_denom = (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom;
        np.flags = (fg_eff ? 1u : 0u)
                 | ((w.scales.size >= uint64_t(w.rows) * sizeof(float)) ? 2u : 0u)
                 | ((w.amax.size >= uint64_t(w.rows) * sizeof(float)) ? 4u : 0u);

        const bool need_as = fg_eff || !is_aligned16(x_eff);
        // v0.17.0 Wave 2: XOR-swizzled 8-SG `8 KiB SB` `BN=32 BK=128` (`wo_proj` +10..59% FP8, +2..51% NV!)
        if (!need_as && want_v017_q_dense && !f32_out && ((w.cols & 127u) == 0u) && is_aligned16(y)) {
            const bool is_nv = is_nvfp4(w.quant_kind);
            BufferView bufs[6] = {
                w.data,
                is_nv ? or_dummy(w.scales, dummy) : dummy,
                is_nv ? or_dummy(w.amax, dummy) : or_dummy(w.scales, dummy),
                x_eff, dummy, y
            };
            np.swz_log = dense_swz_log_;
            const MetalPipeline& pipe = is_nv ? p_nax_nvfp4_bf16_v017_sb8_k128_ : p_nax_fp8_bf16_v017_sb8_k128_;
            s.dispatch_threadgroups(pipe, ceil_div(w.rows, 32u), ceil_div(num_rows, 64u), 1u,
                                    256u, 1u, 1u, bufs, 6u, &np, sizeof(np));
            return;
        }
        // v0.10.0 Goldmine 1: 4-SG BM=64 BN=32 BK=64 M-split (16 SGs/core, 1x weight read across R=33..64, 1 disp, 0 casts!)
        //   + 4-SG BM=32 BN=32 BK=64 2M x 2K-split (16 SGs/core for R=17..32)!
        if (!need_as && ((w.cols & 63u) == 0u) && (f32_out || is_aligned16(y)) &&
            (is_nvfp4(w.quant_kind) || w.quant_kind == QuantKind::FP8_PerRow)) {
            const bool is_nv = is_nvfp4(w.quant_kind);
            if (force_m64_bn32 || want_m64_bn32_auto) {
                const MetalPipeline& pipe = is_nv
                    ? (f32_out ? p_nax_nvfp4_f32_m64_bn32_ : p_nax_nvfp4_bf16_m64_bn32_)
                    : (f32_out ? p_nax_fp8_f32_m64_bn32_   : p_nax_fp8_bf16_m64_bn32_);
                BufferView bufs[6] = {
                    w.data,
                    is_nv ? or_dummy(w.scales, dummy) : dummy,
                    is_nv ? or_dummy(w.amax, dummy) : or_dummy(w.scales, dummy),
                    x_eff, dummy, y
                };
                s.dispatch_threadgroups(pipe, ceil_div(w.rows, 32u), ceil_div(num_rows, 64u), 1u,
                                        128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                return;
            }
            if (force_m32_4sg || want_m32_4sg_auto) {
                if (!f32_out) {
                    BufferView bufs[6] = {
                        w.data,
                        is_nv ? or_dummy(w.scales, dummy) : dummy,
                        is_nv ? or_dummy(w.amax, dummy) : or_dummy(w.scales, dummy),
                        x_eff, dummy, y
                    };
                    s.dispatch_threadgroups(is_nv ? p_nax_nvfp4_bf16_m32_4sg_ : p_nax_fp8_bf16_m32_4sg_,
                                            ceil_div(w.rows, 32u), ceil_div(num_rows, 32u), 1u,
                                            128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
                    return;
                }
            }
        }
        // v0.5.0/v0.6.0: 2-SG M-split `BM=32, BN=32, BK=64` (zero TG reduce, 1x weight read across M=17..32; optional 2xBM=32 for M=33..64!)
        if (!need_as && ((use_m32_dense && num_rows >= 17u && num_rows <= 32u) || r64_force_32) &&
            ((w.cols & 63u) == 0u) && (f32_out || is_aligned16(y)) &&
            (is_nvfp4(w.quant_kind) || w.quant_kind == QuantKind::FP8_PerRow || w.quant_kind == QuantKind::P12_Lossless)) {
            const bool is_nv  = is_nvfp4(w.quant_kind);
            const bool is_p12 = (w.quant_kind == QuantKind::P12_Lossless);
            const MetalPipeline& pipe = is_nv
                ? (f32_out ? p_nax_nvfp4_f32_m32_ : p_nax_nvfp4_bf16_m32_)
                : (is_p12 ? (f32_out ? p_nax_p12_f32_m32_ : p_nax_p12_bf16_m32_)
                          : (f32_out ? p_nax_fp8_f32_m32_ : p_nax_fp8_bf16_m32_));
            BufferView bufs[6] = {
                w.data,
                (is_nv || is_p12) ? or_dummy(w.scales, dummy) : dummy,
                is_nv ? or_dummy(w.amax, dummy) : (is_p12 ? dummy : or_dummy(w.scales, dummy)),
                x_eff, dummy, y
            };
            s.dispatch_threadgroups(pipe, ceil_div(w.rows, 32u), ceil_div(num_rows, 32u), 1u,
                                    64u, 1u, 1u, bufs, 6u, &np, sizeof(np));
            return;
        }
        const uint32_t m16_max_m = use_m32_dense ? 16u : 24u;
        if (!f32_out && !need_as && is_aligned16(y) && num_rows <= m16_max_m && ((w.cols & 63u) == 0u) &&
            (is_nvfp4(w.quant_kind) || w.quant_kind == QuantKind::FP8_PerRow)) {
            const bool is_nv = is_nvfp4(w.quant_kind);
            BufferView bufs[6] = {
                w.data,
                is_nv ? or_dummy(w.scales, dummy) : dummy,
                is_nv ? or_dummy(w.amax, dummy) : or_dummy(w.scales, dummy),
                x_eff, dummy, y
            };
            s.dispatch_threadgroups(is_nv ? p_nax_nvfp4_bf16_m16_ : p_nax_fp8_bf16_m16_,
                                    ceil_div(w.rows, 32u), ceil_div(num_rows, 16u), 1u,
                                    64u, 1u, 1u, bufs, 6u, &np, sizeof(np));
            return;
        }
        const MetalPipeline* pipe = nullptr;
        BufferView s_buf = dummy;
        BufferView a_buf = dummy;
        if (w.quant_kind == QuantKind::None) {
            pipe = &p_nax_bf16_gated_;
        } else if (w.quant_kind == QuantKind::P12_Lossless) {
            pipe  = f32_out ? (need_as ? nullptr : &p_nax_p12_f32_)
                            : (need_as ? &p_nax_p12_gated_bf16_ : &p_nax_p12_bf16_);
            s_buf = or_dummy(w.scales, dummy);
        } else if (w.quant_kind == QuantKind::FP8_PerRow) {
            pipe  = f32_out ? (need_as ? nullptr : &p_nax_fp8_f32_)
                            : (need_as ? &p_nax_fp8_gated_bf16_ : &p_nax_fp8_bf16_);
            a_buf = or_dummy(w.scales, dummy);
        } else if (is_nvfp4(w.quant_kind)) {
            pipe  = f32_out ? (need_as ? nullptr : &p_nax_nvfp4_f32_)
                            : (need_as ? &p_nax_nvfp4_gated_bf16_ : &p_nax_nvfp4_bf16_);
            s_buf = or_dummy(w.scales, dummy);
            a_buf = or_dummy(w.amax, dummy);
        }
        if (pipe != nullptr && (!f32_out || w.quant_kind != QuantKind::None)) {
            BufferView bufs[6] = {w.data, s_buf, a_buf, x_eff, fg_eff ? or_dummy(gate, dummy) : dummy, y};
            s.dispatch_threadgroups(*pipe, ceil_div(w.rows, 64u), ceil_div(num_rows, 64u), 1u,
                                    128u, 1u, 1u, bufs, 6u, &np, sizeof(np));
            return;
        }
    }

    // Rows-exact SIMT GEMV (`R = 1` -> `m1`, `R = 2` -> `m2`, `R = 3..4` -> `m4`, `R >= 5` -> `m8`; 0 bit diffs vs R=1!)
    static const bool kV012ExactDenseLegacy = (std::getenv("DYNAMO_V012_DENSE_LEGACY") != nullptr);
    static const bool kV013DenseLegacy      = (std::getenv("DYNAMO_V013_DENSE_LEGACY") != nullptr);
    static const bool kV014DenseLegacyEd    = (std::getenv("DYNAMO_V014_DENSE_LEGACY") != nullptr);
    const bool leg_dense    = (exact_dense_mode_ == ExactDenseMode::Legacy);
    const bool v014_lut     = (exact_dense_mode_ == ExactDenseMode::V014Lut) ||
                              (exact_dense_mode_ == ExactDenseMode::Auto && !kV012ExactDenseLegacy && !kV013DenseLegacy && !kV014DenseLegacyEd);
    const bool v013_tggate  = (exact_dense_mode_ == ExactDenseMode::V013TgGate) || (exact_dense_mode_ == ExactDenseMode::V014Lut);
    const bool use_v013_ed  = v013_tggate;
    const bool v013_auto_m1 = (exact_dense_mode_ == ExactDenseMode::Auto) && !kV012ExactDenseLegacy && !kV013DenseLegacy;
    const bool use_v012     = use_v013_ed ||
                              (exact_dense_mode_ == ExactDenseMode::V012) ||
                              (exact_dense_mode_ == ExactDenseMode::V012Tg64) ||
                              (exact_dense_mode_ == ExactDenseMode::Auto && !kV012ExactDenseLegacy);
    const bool v012_alt     = (exact_dense_mode_ == ExactDenseMode::V012Tg64);
    const bool m1           = (num_rows == 1u);
    const bool m2           = (use_v012 && num_rows == 2u);
    const bool m4           = (!leg_dense && !m2 && num_rows >= 2u && num_rows <= 4u);
    const uint32_t mb       = m1 ? 1u : (m2 ? 2u : (m4 ? 4u : 8u));
    const bool use_tggate_now = m1 && (v013_tggate || v013_auto_m1);
    BufferView x_use        = x;
    bool fg_use             = fuse_gate && gate.valid();
    // IEEE-exact pre-gate (`-fno-fast-math`, 0 bit diffs vs `R=1`!) — skipped on R=1 (`tggate_m1`)!
    if (!leg_dense && fg_use && !m1 && (w.cols & 7u) == 0u) {
        BufferView x_g{};
        if (alloc_nax_scratch(s, uint64_t(num_rows) * w.cols * 2ULL, 0ULL, &x_g, nullptr)) {
            struct { uint32_t m, k, flags, pad; } gp_ex{
                num_rows, w.cols,
                (is_aligned16(x) ? 2u : 0u) | (is_aligned16(gate) ? 8u : 0u), 0u
            };
            BufferView gbufs[3] = {x, gate, x_g};
            s.dispatch_threadgroups(p_dense_apply_gate_exact_2d_, ceil_div(w.cols >> 3, 32u), num_rows, 1u,
                                    32u, 1u, 1u, gbufs, 3u, &gp_ex, sizeof(gp_ex));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            x_use  = x_g;
            fg_use = false;
        }
    }
    DenseGemvParams gp{};
    gp.num_rows    = num_rows;
    gp.out_rows    = w.rows;
    gp.in_cols     = w.cols;
    gp.outer_denom = (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom;
    gp.flags       = (fg_use ? 1u : 0u)
                   | (is_aligned16(x_use) ? 2u : 0u)
                   | (is_aligned16(w.data) ? 4u : 0u)
                   | (is_aligned16(gate) ? 8u : 0u)
                   | ((w.amax.size >= uint64_t(w.rows) * sizeof(float)) ? 16u : 0u)
                   | ((w.scales.size >= uint64_t(w.rows) * sizeof(float)) ? 32u : 0u);

    if (is_nvfp4(w.quant_kind)) {
        BufferView bufs[6] = {w.data, or_dummy(w.scales, dummy), or_dummy(w.amax, dummy),
                              x_use, fg_use ? or_dummy(gate, dummy) : dummy, y};
        if (use_tggate_now && fg_use && !f32_out) {
            s.dispatch_threadgroups(p_dense_nvfp4_tggate_m1_,
                                    ceil_div(w.rows, 16u), 1u, 1u,
                                    128u, 1u, 1u, bufs, 6u, &gp, sizeof(gp));
            return;
        }
        if (use_v012 && (!m1 || use_v013_ed || v013_auto_m1)) {
            const bool use_nv_p2 = v012_alt || (use_v013_ed && m1) || (!v012_alt && w.rows > 4096u);
            if (use_nv_p2) {
                const MetalPipeline& pipe = f32_out
                    ? (m1 ? p_dense_nvfp4_f32_p2_v012_m1_
                          : (m2 ? p_dense_nvfp4_f32_p2_v012_m2_  : (m4 ? p_dense_nvfp4_f32_p2_v012_m4_  : p_dense_nvfp4_f32_p2_v012_m8_)))
                    : (v014_lut
                          ? (m1 ? p_dense_nvfp4_bf16_p2_v014_m1_
                                : (m2 ? p_dense_nvfp4_bf16_p2_v014_m2_ : (m4 ? p_dense_nvfp4_bf16_p2_v014_m4_ : p_dense_nvfp4_bf16_p2_v014_m8_)))
                          : (m1 ? p_dense_nvfp4_bf16_p2_v012_m1_
                                : (m2 ? p_dense_nvfp4_bf16_p2_v012_m2_ : (m4 ? p_dense_nvfp4_bf16_p2_v012_m4_ : p_dense_nvfp4_bf16_p2_v012_m8_))));
                s.dispatch_threadgroups(pipe, ceil_div(w.rows, 16u), ceil_div(num_rows, mb), 1u,
                                        64u, 1u, 1u, bufs, 6u, &gp, sizeof(gp));
                return;
            }
            const MetalPipeline& pipe = f32_out
                ? (m1 ? p_dense_nvfp4_f32_v012_m1_
                      : (m2 ? p_dense_nvfp4_f32_v012_m2_  : (m4 ? p_dense_nvfp4_f32_v012_m4_  : p_dense_nvfp4_f32_v012_m8_)))
                : (v014_lut
                      ? (m1 ? p_dense_nvfp4_bf16_v014_m1_
                            : (m2 ? p_dense_nvfp4_bf16_v014_m2_ : (m4 ? p_dense_nvfp4_bf16_v014_m4_ : p_dense_nvfp4_bf16_v014_m8_)))
                      : (m1 ? p_dense_nvfp4_bf16_v012_m1_
                            : (m2 ? p_dense_nvfp4_bf16_v012_m2_ : (m4 ? p_dense_nvfp4_bf16_v012_m4_ : p_dense_nvfp4_bf16_v012_m8_))));
            s.dispatch_threadgroups(pipe, ceil_div(w.rows, 16u), ceil_div(num_rows, mb), 1u,
                                    128u, 1u, 1u, bufs, 6u, &gp, sizeof(gp));
            return;
        }
        const bool use_p2 = !m1 && (f32_out || !leg_dense);
        const MetalPipeline& pipe = f32_out
            ? (m1 ? p_dense_nvfp4_f32_m1_ : (m4 ? p_dense_nvfp4_f32_m4_ : p_dense_nvfp4_f32_m8_))
            : (m1 ? p_dense_nvfp4_bf16_m1_
                  : (leg_dense ? p_dense_nvfp4_bf16_m8_leg_ : (m4 ? p_dense_nvfp4_bf16_m4_ : p_dense_nvfp4_bf16_m8_)));
        s.dispatch_threadgroups(pipe, ceil_div(w.rows, use_p2 ? 32u : 16u), ceil_div(num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 6u, &gp, sizeof(gp));
    } else if (w.quant_kind == QuantKind::FP8_PerRow) {
        BufferView bufs[5] = {w.data, or_dummy(w.scales, dummy), x_use, fg_use ? or_dummy(gate, dummy) : dummy, y};
        if (use_tggate_now && fg_use && !f32_out) {
            s.dispatch_threadgroups(p_dense_fp8_tggate_m1_, ceil_div(w.rows, 16u), 1u, 1u,
                                    256u, 1u, 1u, bufs, 5u, &gp, sizeof(gp));
            return;
        }
        if (use_v012 && (!m1 || use_v013_ed || v013_auto_m1)) {
            // Paired ABBA winner: P=2 @ 64T (576 TGs on wo_proj, 1-step prefetch + shared BF16 unpack, 1.035x-1.27x!)
            const MetalPipeline& pipe = f32_out
                ? (m1 ? p_dense_fp8_f32_p2_v012_m1_
                      : (m2 ? p_dense_fp8_f32_p2_v012_m2_  : (m4 ? p_dense_fp8_f32_p2_v012_m4_  : p_dense_fp8_f32_p2_v012_m8_)))
                : (m1 ? p_dense_fp8_bf16_p2_v012_m1_
                      : (m2 ? p_dense_fp8_bf16_p2_v012_m2_ : (m4 ? p_dense_fp8_bf16_p2_v012_m4_ : p_dense_fp8_bf16_p2_v012_m8_)));
            s.dispatch_threadgroups(pipe, ceil_div(w.rows, 4u), ceil_div(num_rows, mb), 1u,
                                    64u, 1u, 1u, bufs, 5u, &gp, sizeof(gp));
            return;
        }
        const MetalPipeline& pipe = f32_out
            ? (m1 ? p_dense_fp8_f32_m1_ : (m4 ? p_dense_fp8_f32_m4_ : p_dense_fp8_f32_m8_))
            : (m1 ? p_dense_fp8_bf16_m1_
                  : (leg_dense ? p_dense_fp8_bf16_m8_leg_ : (m4 ? p_dense_fp8_bf16_m4_ : p_dense_fp8_bf16_m8_)));
        s.dispatch_threadgroups(pipe, ceil_div(w.rows, 8u), ceil_div(num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 5u, &gp, sizeof(gp));
    } else {
        const bool is_p12 = (w.quant_kind == QuantKind::P12_Lossless);
        BufferView bufs[5] = {w.data, or_dummy(w.scales, dummy), x_use, fg_use ? or_dummy(gate, dummy) : dummy, y};
        if (use_tggate_now && fg_use && !f32_out) {
            const MetalPipeline& pipe = is_p12 ? p_dense_p12_tggate_m1_ : p_dense_bf16_tggate_m1_;
            s.dispatch_threadgroups(pipe, ceil_div(w.rows, 8u), 1u, 1u,
                                    256u, 1u, 1u, bufs, 5u, &gp, sizeof(gp));
            return;
        }
        if (use_v012 && (!m1 || use_v013_ed)) {
            const uint32_t nsg = v012_alt ? 8u : 4u;
            const MetalPipeline& pipe = is_p12
                ? (f32_out ? (m1 ? p_dense_p12_f32_v012_m1_  : (m2 ? p_dense_p12_f32_v012_m2_  : (m4 ? p_dense_p12_f32_v012_m4_  : p_dense_p12_f32_v012_m8_)))
                           : (m1 ? p_dense_p12_bf16_v012_m1_ : (m2 ? p_dense_p12_bf16_v012_m2_ : (m4 ? p_dense_p12_bf16_v012_m4_ : p_dense_p12_bf16_v012_m8_))))
                : (f32_out ? (m1 ? p_dense_bf16_f32_v012_m1_  : (m2 ? p_dense_bf16_f32_v012_m2_  : (m4 ? p_dense_bf16_f32_v012_m4_  : p_dense_bf16_f32_v012_m8_)))
                           : (m1 ? p_dense_bf16_bf16_v012_m1_ : (m2 ? p_dense_bf16_bf16_v012_m2_ : (m4 ? p_dense_bf16_bf16_v012_m4_ : p_dense_bf16_bf16_v012_m8_))));
            s.dispatch_threadgroups(pipe, ceil_div(w.rows, nsg), ceil_div(num_rows, mb), 1u,
                                    nsg * 32u, 1u, 1u, bufs, 5u, &gp, sizeof(gp));
            return;
        }
        const MetalPipeline& pipe = is_p12
            ? (f32_out ? (m1 ? p_dense_p12_f32_m1_  : (m4 ? p_dense_p12_f32_m4_  : p_dense_p12_f32_m8_))
                       : (m1 ? p_dense_p12_bf16_m1_ : (m4 ? p_dense_p12_bf16_m4_ : p_dense_p12_bf16_m8_)))
            : (f32_out ? (m1 ? p_dense_bf16_f32_m1_  : (m4 ? p_dense_bf16_f32_m4_  : p_dense_bf16_f32_m8_))
                       : (m1 ? p_dense_bf16_bf16_m1_ : (m4 ? p_dense_bf16_bf16_m4_ : p_dense_bf16_bf16_m8_)));
        s.dispatch_threadgroups(pipe, ceil_div(w.rows, 8u), ceil_div(num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 5u, &gp, sizeof(gp));
    }
}

void MoeDispatcher::encode_half_fp8_nax(MetalCommandStream& s,
                                        const QuantWeightView& w_fp8,
                                        const BufferView& x_bf16,
                                        const BufferView& scratch_half_x,
                                        const BufferView& y,
                                        uint32_t num_rows,
                                        bool f32_out) {
    if (num_rows == 0 || w_fp8.rows == 0 || w_fp8.cols == 0) return;
    const uint32_t total_elems = num_rows * w_fp8.cols;
    BufferView cast_bufs[2] = {x_bf16, scratch_half_x};
    s.dispatch_threadgroups(p_nax_cast_bf16_half_, ceil_div(total_elems, 8u * 256u), 1u, 1u,
                            256u, 1u, 1u, cast_bufs, 2u, &total_elems, sizeof(total_elems));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    NaxGemmParams np{};
    np.m = num_rows;
    np.n = w_fp8.rows;
    np.k = w_fp8.cols;
    np.flags = (w_fp8.scales.size >= uint64_t(w_fp8.rows) * sizeof(float)) ? 2u : 0u;
    BufferView bufs[4] = {scratch_half_x, w_fp8.data, or_dummy(w_fp8.scales, dummy_buf_.view(0, 256)), y};
    const MetalPipeline& pipe = f32_out ? p_nax_half_fp8_f32_ : p_nax_half_fp8_bf16_;
    s.dispatch_threadgroups(pipe, ceil_div(w_fp8.rows, 64u), ceil_div(num_rows, 64u), 1u,
                            128u, 1u, 1u, bufs, 4u, &np, sizeof(np));
}

// ============================================================================
// 1. `encode_in_proj` (`InProjDispatch`)
// ============================================================================
void MoeDispatcher::encode_in_proj(MetalCommandStream& s, const InProjDispatch& p) {
    if (p.num_rows == 0) return;
    const BufferView dummy = dummy_buf_.view(0, 256);
    const BufferView xk = p.x_k.valid() ? p.x_k : p.x_q;
    const BufferView xv = p.x_v.valid() ? p.x_v : p.x_q;
    static const uint32_t kNaxMinM = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_NAX_MIN_M")) {
            const unsigned long v = std::strtoul(s, nullptr, 10);
            if (v >= 2ul && v <= 64ul) return static_cast<uint32_t>(v);
        }
        return 5u;
    }();
    const bool use_nax = !p.exact_rows && (p.num_rows >= kNaxMinM);

    if (!p.split_sensitive) {
        const uint32_t total_rows = p.is_full_layer ? kInProjGlobalRows : kInProjLocalRows;
        const uint32_t in_cols    = p.w_unified.cols ? p.w_unified.cols : kHiddenSize;

        if (use_nax) {
            NaxInProjParams np{};
            np.m = p.num_rows;
            np.k = in_cols;
            np.total_out_rows = total_rows;
            np.flags = p.is_full_layer ? 1u : 0u;
            np.outer_denom = (p.w_unified.outer_denom > 0.0f) ? p.w_unified.outer_denom : kNvfp4OuterDenom;
            const uint32_t grid_x = p.is_full_layer ? 137u : 135u;

            const bool is_r64_inp   = (p.num_rows >= 33u && p.num_rows <= 64u);
            const bool r64_force_32 = is_r64_inp && (r64_dense_mode_ == R64DenseMode::Bm32x2);
            const bool r64_force_64 = is_r64_inp && (r64_dense_mode_ == R64DenseMode::Bm64);
            const bool r64_force_hf = is_r64_inp && (r64_dense_mode_ == R64DenseMode::HalfFp8);

            if (p.w_unified.quant_kind == QuantKind::None) {
                BufferView bufs[12] = {
                    p.w_unified.data, p.x_q, xk, xv,
                    p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                    or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                };
                const bool use_bf32 = r64_force_32 ||
                    ((r32_dense_mode_ != R32DenseMode::Legacy) && (p.num_rows >= 17u) && (p.num_rows <= 32u));
                s.dispatch_threadgroups(use_bf32 ? p_nax_inproj_uni_bf16_32_ : p_nax_inproj_uni_bf16_,
                                        grid_x, ceil_div(p.num_rows, use_bf32 ? 32u : 64u), 1u,
                                        use_bf32 ? 64u : 128u, 1u, 1u, bufs, 12u, &np, sizeof(np));
                return;
            }
            if ((r64_force_hf || (allow_dense_half_fp8_ && !r64_force_32 && !r64_force_64)) &&
                p.w_unified.quant_kind == QuantKind::FP8_PerRow && p.num_rows >= 48u && (in_cols & 7u) == 0u) {
                static const bool kV012PreDenseLegU = (std::getenv("DYNAMO_V012_PREFILL_DENSE_LEGACY") != nullptr);
                const bool use_uni_128 = (fp8_dense_mode_ == Fp8DenseMode::Half128x128) ||
                                         (fp8_dense_mode_ == Fp8DenseMode::Auto && !kV012PreDenseLegU && p.num_rows >= 2560u);
                const uint32_t uni_bm  = use_uni_128 ? 128u : 64u;
                const uint32_t m_pad   = use_uni_128 ? (ceil_div(p.num_rows, 128u) * 128u) : p.num_rows;
                const bool same_k = (xk.gpu_addr == p.x_q.gpu_addr);
                const bool same_v = (xv.gpu_addr == p.x_q.gpu_addr) || (xv.gpu_addr == xk.gpu_addr);
                const uint32_t n_uniq = 1u + (same_k ? 0u : 1u) + (same_v ? 0u : 1u);
                const uint64_t one_x  = uint64_t(m_pad) * in_cols * 2ULL;
                const uint64_t one_s  = uint64_t(m_pad) * 4ULL;
                BufferView x_pool{}, s_pool{};
                if (alloc_nax_scratch(s, n_uniq * one_x, n_uniq * one_s, &x_pool, &s_pool)) {
                    BufferView xq_h = x_pool.slice(0, one_x);
                    BufferView sq_v = s_pool.slice(0, one_s);
                    uint32_t slot_i = 1u;
                    BufferView xk_h = xq_h, sk_v = sq_v;
                    if (!same_k) {
                        xk_h = x_pool.slice(slot_i * one_x, one_x);
                        sk_v = s_pool.slice(slot_i * one_s, one_s);
                        ++slot_i;
                    }
                    BufferView xv_h = (xv.gpu_addr == p.x_q.gpu_addr) ? xq_h : xk_h;
                    BufferView sv_v = (xv.gpu_addr == p.x_q.gpu_addr) ? sq_v : sk_v;
                    if (!same_v) {
                        xv_h = x_pool.slice(slot_i * one_x, one_x);
                        sv_v = s_pool.slice(slot_i * one_s, one_s);
                    }
                    if (use_uni_128 && n_uniq > 1u) {
                        BufferView src_v[3] = {p.x_q, p.x_q, p.x_q};
                        BufferView dst_v[3] = {xq_h,  xq_h,  xq_h};
                        BufferView sc_v[3]  = {sq_v,  sq_v,  sq_v};
                        uint32_t ci = 1u;
                        if (!same_k) { src_v[ci] = xk; dst_v[ci] = xk_h; sc_v[ci] = sk_v; ++ci; }
                        if (!same_v) { src_v[ci] = xv; dst_v[ci] = xv_h; sc_v[ci] = sv_v; ++ci; }
                        struct { uint32_t m, k, n_uniq, m_pad; } qcp{p.num_rows, in_cols, ci, m_pad};
                        BufferView qbufs[9] = {src_v[0], src_v[1], src_v[2], dst_v[0], dst_v[1], dst_v[2], sc_v[0], sc_v[1], sc_v[2]};
                        s.dispatch_threadgroups(p_nax_cast_half_rowscale_qkv_, ceil_div(m_pad, 8u), ci, 1u,
                                                256u, 1u, 1u, qbufs, 9u, &qcp, sizeof(qcp));
                    } else {
                        struct { uint32_t m, k, flags, m_pad; } cp{p.num_rows, in_cols, 0u, m_pad};
                        {
                            BufferView cb[4] = {p.x_q, dummy, xq_h, sq_v};
                            s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(m_pad, 8u), 1u, 1u,
                                                    256u, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                        }
                        if (!same_k) {
                            BufferView cb[4] = {xk, dummy, xk_h, sk_v};
                            s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(m_pad, 8u), 1u, 1u,
                                                    256u, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                        }
                        if (!same_v) {
                            BufferView cb[4] = {xv, dummy, xv_h, sv_v};
                            s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(m_pad, 8u), 1u, 1u,
                                                    256u, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                        }
                    }
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    NaxInProjParams np_hf = np;
                    if (p.w_unified.scales.size < uint64_t(total_rows) * sizeof(float)) np_hf.flags |= 4u;
                    np_hf.pad[0] = m_pad;
                    np_hf.pad[1] = (dense_swz_log_ != 0u) ? dense_swz_log_ : (use_uni_128 && p.num_rows >= 256u ? 3u : 0u);
                    BufferView bufs[16] = {
                        p.w_unified.data, or_dummy(p.w_unified.scales, dummy),
                        xq_h, xk_h, xv_h, sq_v, sk_v, sv_v,
                        p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                        or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                    };
                    if (use_uni_128) {
                        const uint32_t gx128 = p.is_full_layer ? 70u : 68u;
                        s.dispatch_threadgroups(p_nax_inproj_uni_half_fp8_128x128_, gx128, ceil_div(p.num_rows, uni_bm), 1u,
                                                256u, 1u, 1u, bufs, 16u, &np_hf, sizeof(np_hf));
                    } else {
                        s.dispatch_threadgroups(p_nax_inproj_uni_half_fp8_, grid_x, ceil_div(p.num_rows, 64u), 1u,
                                                128u, 1u, 1u, bufs, 16u, &np_hf, sizeof(np_hf));
                    }
                    return;
                }
            }
            if (is_nvfp4(p.w_unified.quant_kind) &&
                ((nvfp4_dense_mode_ != Nvfp4DenseMode::Auto && nvfp4_dense_mode_ != Nvfp4DenseMode::Legacy64 && p.num_rows >= 32u) ||
                 (nvfp4_dense_mode_ == Nvfp4DenseMode::Auto && p.num_rows >= 65u))) {
                const Nvfp4DenseMode eff = (nvfp4_dense_mode_ == Nvfp4DenseMode::Auto)
                    ? ((p.num_rows >= 768u) ? Nvfp4DenseMode::DqBf128x128 : Nvfp4DenseMode::Pipe64x64K32)
                    : nvfp4_dense_mode_;
            const bool is_dq = (eff == Nvfp4DenseMode::DqBf64x64 || eff == Nvfp4DenseMode::DqBf128x64 ||
                                    eff == Nvfp4DenseMode::DqBf64x128 || eff == Nvfp4DenseMode::DqBf128x128);
                if (is_dq && (in_cols & 15u) == 0u && is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                    const uint64_t w_dq_b = (uint64_t(total_rows) * in_cols * 2ULL + 127ULL) & ~127ULL;
                    BufferView pool{};
                    if (alloc_nax_scratch(s, w_dq_b, 0ULL, &pool, nullptr)) {
                        BufferView w_dq = pool.slice(0, uint64_t(total_rows) * in_cols * 2ULL);
                        struct { uint32_t nblk16, wa_flags; } dqp{
                            uint32_t(uint64_t(total_rows) * (in_cols >> 4)),
                            (((p.w_unified.data.gpu_addr & 7ULL) == 0ULL) ? 1u : 0u) |
                            (((p.w_unified.data.gpu_addr & 15ULL) == 0ULL) ? 2u : 0u) |
                            (((p.w_unified.scales.gpu_addr & 1ULL) == 0ULL) ? 4u : 0u)
                        };
                        BufferView dqbufs[3] = {p.w_unified.data, or_dummy(p.w_unified.scales, dummy), w_dq};
                        s.dispatch_threadgroups(p_nax_dequant_nv_bf16_, ceil_div(dqp.nblk16, 512u), 1u, 1u,
                                                256u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                        s.stage_barrier(StageBarrier::DispatchToDispatch);

                        uint32_t bm = 64u, bn = 64u, tg_x = 128u;
                        const MetalPipeline* dpipe = &p_nax_inproj_uni_dq_bf_64x64_;
                        if (eff == Nvfp4DenseMode::DqBf128x64)       { bm = 128u; bn = 64u;  tg_x = 256u; dpipe = &p_nax_inproj_uni_dq_bf_128x64_; }
                        else if (eff == Nvfp4DenseMode::DqBf64x128)  { bm = 64u;  bn = 128u; tg_x = 256u; dpipe = &p_nax_inproj_uni_dq_bf_64x128_; }
                        else if (eff == Nvfp4DenseMode::DqBf128x128) { bm = 128u; bn = 128u; tg_x = 256u; dpipe = &p_nax_inproj_uni_dq_bf_128x128_; }
                        const uint32_t uni_amax_mode = (p.w_unified.amax.size >= uint64_t(total_rows) * sizeof(float)) ? 2u : 0u;
                        np.flags = (p.is_full_layer ? 1u : 0u) | (uni_amax_mode << 5);
                        np.pad[1] = dense_swz_log_;
                        const uint32_t uni_gx = (bn == 128u) ? (p.is_full_layer ? 70u : 68u)
                                                             : (p.is_full_layer ? 137u : 135u);
                        BufferView bufs[16] = {
                            w_dq, or_dummy(p.w_unified.amax, dummy),
                            p.x_q, xk, xv, dummy, dummy, dummy,
                            p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                            or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                        };
                        s.dispatch_threadgroups(*dpipe, uni_gx, ceil_div(p.num_rows, bm), 1u,
                                                tg_x, 1u, 1u, bufs, 16u, &np, sizeof(np));
                        return;
                    }
                }
                if ((in_cols & 31u) == 0u && is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                    const uint32_t uni_amax_mode = (p.w_unified.amax.size >= uint64_t(total_rows) * sizeof(float)) ? 2u : 0u;
                    np.flags = (p.is_full_layer ? 1u : 0u) | (uni_amax_mode << 5);
                    const uint32_t uni_gx = p.is_full_layer ? 137u : 135u;
                    BufferView bufs[17] = {
                        p.w_unified.data, or_dummy(p.w_unified.scales, dummy), or_dummy(p.w_unified.amax, dummy),
                        p.x_q, xk, xv, dummy, dummy, dummy,
                        p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                        or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                    };
                    s.dispatch_threadgroups(p_nax_inproj_uni_nv_pipe_bf_64x64k32_, uni_gx, ceil_div(p.num_rows, 64u), 1u,
                                            128u, 1u, 1u, bufs, 17u, &np, sizeof(np));
                    return;
                }
            }
            if (p.w_unified.quant_kind == QuantKind::P12_Lossless) {
                static const bool kLegacyP12Inp    = (std::getenv("DYNAMO_P12_LEGACY") != nullptr);
                static const bool kV010DenseLegacy = (std::getenv("DYNAMO_V010_DENSE_LEGACY") != nullptr);
                static const bool kV015DenseLegInp = (std::getenv("DYNAMO_V015_DENSE_LEGACY") != nullptr);
                static const bool kV016DenseLegInp = (std::getenv("DYNAMO_V016_DENSE_LEGACY") != nullptr);
                P12DenseMode p12_eff = p12_dense_mode_;
                if (p12_eff == P12DenseMode::Auto) {
                    if (!kLegacyP12Inp && r64_dense_mode_ == R64DenseMode::Auto && r32_dense_mode_ == R32DenseMode::Auto) {
                        if (!kV010DenseLegacy) {
                            if (!kV016DenseLegInp && p.num_rows <= 8u && ((in_cols & 127u) == 0u))  p12_eff = P12DenseMode::V016Sb8K128; // 1.23x!
                            else if (!kV016DenseLegInp && p.num_rows <= 16u)                        p12_eff = P12DenseMode::V016Db8K64;  // 1.02-1.09x!
                            else if (p.num_rows <= 12u)                                             p12_eff = P12DenseMode::M16;
                            else if (p.num_rows <= 32u)                                             p12_eff = P12DenseMode::M32v2;
                            else if (!kV016DenseLegInp && p.num_rows <= 64u)                        p12_eff = P12DenseMode::V016Db8K64;  // 1.04-1.05x!
                            else if (p.num_rows <= 64u)                                             p12_eff = P12DenseMode::M64_4sg;
                            else if (p.num_rows <= 160u) p12_eff = P12DenseMode::M32v2;
                            else if (p.num_rows <= 384u) p12_eff = P12DenseMode::Legacy;
                            else if (p.num_rows <= 767u) p12_eff = P12DenseMode::DqBf64x64;
                            else if (!kV015DenseLegInp && p.num_rows >= 1024u && !std::getenv("DYNAMO_V012_PREFILL_DENSE_LEGACY"))
                                p12_eff = P12DenseMode::V015DqBf64x128Ps;
                            else if (p.num_rows >= 1536u && !std::getenv("DYNAMO_V012_PREFILL_DENSE_LEGACY")) p12_eff = P12DenseMode::DqBf128x128;
                            else                         p12_eff = P12DenseMode::DqBf128x64;
                        } else {
                            if (p.num_rows <= 12u)       p12_eff = P12DenseMode::M16;
                            else if (p.num_rows <= 160u) p12_eff = P12DenseMode::M32v2;
                            else if (p.num_rows <= 384u) p12_eff = P12DenseMode::Legacy; // Legacy M64 wins T=256!
                            else if (p.num_rows <= 767u) p12_eff = P12DenseMode::DqBf64x64;
                            else                         p12_eff = P12DenseMode::DqBf128x64;
                        }
                    } else {
                        p12_eff = P12DenseMode::Legacy;
                    }
                }
                if (p12_eff != P12DenseMode::Legacy) {
                    const bool is_dq = (p12_eff == P12DenseMode::DqBf64x64 || p12_eff == P12DenseMode::DqBf128x64 ||
                                        p12_eff == P12DenseMode::DqBf64x128 || p12_eff == P12DenseMode::DqBf128x128 ||
                                        p12_eff == P12DenseMode::V015DqBf64x128Ps);
                    const bool uni_a16 = is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv);
                    if (is_dq && uni_a16 && (in_cols & 7u) == 0u) {
                        const uint64_t w_dq_b = (uint64_t(total_rows) * in_cols * 2ULL + 127ULL) & ~127ULL;
                        BufferView pool{};
                        if (w_dq_b <= 48ULL * 1024ULL * 1024ULL &&
                            alloc_nax_scratch(s, w_dq_b, 0ULL, &pool, nullptr)) {
                            BufferView w_dq = pool.slice(0, uint64_t(total_rows) * in_cols * 2ULL);
                            struct { uint32_t nrows, k; } dqp{total_rows, in_cols};
                            BufferView dqbufs[3] = {p.w_unified.data, or_dummy(p.w_unified.scales, dummy), w_dq};
                            s.dispatch_threadgroups(p_nax_dequant_p12_bf16_,
                                                    ceil_div(total_rows, 4u), 1u, 1u,
                                                    128u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                            s.stage_barrier(StageBarrier::DispatchToDispatch);

                            if (p12_eff == P12DenseMode::V015DqBf64x128Ps) {
                                const uint32_t uni_gx = p.is_full_layer ? 70u : 68u;
                                NaxInProjParams np_dq = np;
                                np_dq.pad[1] = dense_swz_log_;
                                BufferView pbufs[12] = {
                                    w_dq, p.x_q, xk, xv,
                                    p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                                    or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                                };
                                s.dispatch_threadgroups(p_nax_inproj_uni_dq_bf_64x128_ps_,
                                                        uni_gx, ceil_div(p.num_rows, 64u), 1u,
                                                        128u, 1u, 1u, pbufs, 12u, &np_dq, sizeof(np_dq));
                                return;
                            }

                            uint32_t bm = 64u, bn = 64u, tg_x = 128u;
                            const MetalPipeline* dpipe = &p_nax_inproj_uni_dq_bf_64x64_;
                            if (p12_eff == P12DenseMode::DqBf128x64)       { bm = 128u; bn = 64u;  tg_x = 256u; dpipe = &p_nax_inproj_uni_dq_bf_128x64_; }
                            else if (p12_eff == P12DenseMode::DqBf64x128)  { bm = 64u;  bn = 128u; tg_x = 256u; dpipe = &p_nax_inproj_uni_dq_bf_64x128_; }
                            else if (p12_eff == P12DenseMode::DqBf128x128) { bm = 128u; bn = 128u; tg_x = 256u; dpipe = &p_nax_inproj_uni_dq_bf_128x128_; }
                            const uint32_t uni_gx = (bn == 128u) ? (p.is_full_layer ? 70u : 68u) : (p.is_full_layer ? 137u : 135u);
                            NaxInProjParams np_dq = np;
                            np_dq.flags |= (3u << 5); // smode=3 -> exact identity 1.0f!
                            np_dq.pad[1] = dense_swz_log_;
                            BufferView bufs[16] = {
                                w_dq, dummy, p.x_q, xk, xv, dummy, dummy, dummy,
                                p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                                or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                            };
                            s.dispatch_threadgroups(*dpipe, uni_gx, ceil_div(p.num_rows, bm), 1u,
                                                    tg_x, 1u, 1u, bufs, 16u, &np_dq, sizeof(np_dq));
                            return;
                        }
                    }
                    if (!is_dq && uni_a16 && ((in_cols & 63u) == 0u)) {
                        BufferView bufs[14] = {
                            p.w_unified.data, or_dummy(p.w_unified.scales, dummy), dummy,
                            p.x_q, xk, xv,
                            p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                            or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                        };
                        const uint32_t gx32 = p.is_full_layer ? 271u : 269u;
                        if (p12_eff == P12DenseMode::M16) {
                            s.dispatch_threadgroups(p_nax_inproj_uni_p12_m16_, gx32, ceil_div(p.num_rows, 16u), 1u,
                                                    64u, 1u, 1u, bufs, 14u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::M32v2 || p12_eff == P12DenseMode::M32_4sg) {
                            s.dispatch_threadgroups(p_nax_inproj_uni_p12_m32_v2_, gx32, ceil_div(p.num_rows, 32u), 1u,
                                                    64u, 1u, 1u, bufs, 14u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::M64_4sg) {
                            s.dispatch_threadgroups(p_nax_inproj_uni_p12_m64_4sg_, gx32, ceil_div(p.num_rows, 64u), 1u,
                                                    128u, 1u, 1u, bufs, 14u, &np, sizeof(np));
                            return;
                        }
                        if (p12_eff == P12DenseMode::V016Sb4K64) {
                            NaxInProjParams np_sb4 = np;
                            np_sb4.pad[1] = dense_swz_log_;
                            s.dispatch_threadgroups(p_nax_inproj_uni_p12_v016_sb4_k64_, gx32, ceil_div(p.num_rows, 64u), 1u,
                                                    128u, 1u, 1u, bufs, 14u, &np_sb4, sizeof(np_sb4));
                            return;
                        }
                        if (p12_eff == P12DenseMode::V016Db8K64) {
                            NaxInProjParams np_db8 = np;
                            np_db8.pad[1] = dense_swz_log_;
                            s.dispatch_threadgroups(p_nax_inproj_uni_p12_v016_db8_k64_, gx32, ceil_div(p.num_rows, 64u), 1u,
                                                    128u, 1u, 1u, bufs, 14u, &np_db8, sizeof(np_db8));
                            return;
                        }
                        if (p12_eff == P12DenseMode::V016Sb8K128 && ((in_cols & 127u) == 0u)) {
                            NaxInProjParams np_sb8 = np;
                            np_sb8.pad[1] = dense_swz_log_;
                            s.dispatch_threadgroups(p_nax_inproj_uni_p12_v016_sb8_k128_, gx32, ceil_div(p.num_rows, 64u), 1u,
                                                    256u, 1u, 1u, bufs, 14u, &np_sb8, sizeof(np_sb8));
                            return;
                        }
                    }
                }
            }
            if (p.w_unified.quant_kind == QuantKind::P12_Lossless || p.w_unified.quant_kind == QuantKind::FP8_PerRow) {
                const bool is_p12 = (p.w_unified.quant_kind == QuantKind::P12_Lossless);
                BufferView bufs[14] = {
                    p.w_unified.data,
                    is_p12 ? or_dummy(p.w_unified.scales, dummy) : dummy,
                    is_p12 ? dummy : or_dummy(p.w_unified.scales, dummy),
                    p.x_q, xk, xv,
                    p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
                    or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
                };
                const bool uni_a16 = is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv);
                if (uni_a16 && ((in_cols & 63u) == 0u) &&
                    ((r32_dense_mode_ != R32DenseMode::Legacy && p.num_rows >= 17u && p.num_rows <= 32u) || r64_force_32)) {
                    const uint32_t gx32 = p.is_full_layer ? 271u : 269u;
                    s.dispatch_threadgroups(is_p12 ? p_nax_inproj_uni_p12_m32_ : p_nax_inproj_uni_fp8_m32_,
                                            gx32, ceil_div(p.num_rows, 32u), 1u, 64u, 1u, 1u, bufs, 14u, &np, sizeof(np));
                } else {
                    s.dispatch_threadgroups(is_p12 ? p_nax_inproj_uni_p12_ : p_nax_inproj_uni_fp8_,
                                            grid_x, ceil_div(p.num_rows, 64u), 1u,
                                            128u, 1u, 1u, bufs, 14u, &np, sizeof(np));
                }
                return;
            }
        }

        static const bool kV012ExactDenseLegacy = (std::getenv("DYNAMO_V012_DENSE_LEGACY") != nullptr);
        const bool leg_dense  = (exact_dense_mode_ == ExactDenseMode::Legacy);
        const bool use_v013_ed = (exact_dense_mode_ == ExactDenseMode::V013TgGate);
        const bool use_v012   = use_v013_ed ||
                                (exact_dense_mode_ == ExactDenseMode::V012) ||
                                (exact_dense_mode_ == ExactDenseMode::V012Tg64) ||
                                (exact_dense_mode_ == ExactDenseMode::Auto && !kV012ExactDenseLegacy);
        const bool v012_alt   = (exact_dense_mode_ == ExactDenseMode::V012Tg64);
        const bool m1 = (p.num_rows == 1u);
        const bool m2 = (use_v012 && p.num_rows == 2u);
        const bool m4 = (!leg_dense && !m2 && p.num_rows >= 2u && p.num_rows <= 4u);
        const uint32_t mb = m1 ? 1u : (m2 ? 2u : (m4 ? 4u : 8u));
        InProjParams ip{};
        ip.num_rows       = p.num_rows;
        ip.in_cols        = in_cols;
        ip.total_out_rows = total_rows;
        ip.outer_denom    = (p.w_unified.outer_denom > 0.0f) ? p.w_unified.outer_denom : kNvfp4OuterDenom;
        ip.flags          = (p.is_full_layer ? 1u : 0u)
                          | (is_aligned16(p.x_q) ? 2u : 0u)
                          | (is_aligned16(xk) ? 4u : 0u)
                          | (is_aligned16(xv) ? 8u : 0u)
                          | (is_aligned16(p.w_unified.data) ? 16u : 0u);

        BufferView bufs[13] = {
            p.w_unified.data, or_dummy(p.w_unified.scales, dummy),
            p.x_q, xk, xv,
            p.out_q, p.out_r, p.out_gate, p.out_sink, p.out_k, p.out_v,
            or_dummy(p.out_k_taps, dummy), or_dummy(p.out_v_taps, dummy)
        };
        if (use_v012 && (!m1 || use_v013_ed)) {
            const uint32_t nsg = v012_alt ? 8u : 4u;
            const MetalPipeline* pipe = nullptr;
            if (p.w_unified.quant_kind == QuantKind::P12_Lossless) {
                pipe = m1 ? &p_inproj_uni_p12_v012_m1_ : (m2 ? &p_inproj_uni_p12_v012_m2_ : (m4 ? &p_inproj_uni_p12_v012_m4_ : &p_inproj_uni_p12_v012_m8_));
            } else if (p.w_unified.quant_kind == QuantKind::FP8_PerRow) {
                pipe = m1 ? &p_inproj_uni_fp8_v012_m1_ : (m2 ? &p_inproj_uni_fp8_v012_m2_ : (m4 ? &p_inproj_uni_fp8_v012_m4_ : &p_inproj_uni_fp8_v012_m8_));
            } else {
                pipe = m1 ? &p_inproj_uni_bf16_v012_m1_ : (m2 ? &p_inproj_uni_bf16_v012_m2_ : (m4 ? &p_inproj_uni_bf16_v012_m4_ : &p_inproj_uni_bf16_v012_m8_));
            }
            s.dispatch_threadgroups(*pipe, ceil_div(total_rows, nsg), ceil_div(p.num_rows, mb), 1u,
                                    nsg * 32u, 1u, 1u, bufs, 13u, &ip, sizeof(ip));
            return;
        }
        const MetalPipeline* pipe = nullptr;
        if (p.w_unified.quant_kind == QuantKind::P12_Lossless) {
            pipe = m1 ? &p_inproj_uni_p12_m1_ : (m4 ? &p_inproj_uni_p12_m4_ : &p_inproj_uni_p12_m8_);
        } else if (p.w_unified.quant_kind == QuantKind::FP8_PerRow) {
            pipe = m1 ? &p_inproj_uni_fp8_m1_ : (m4 ? &p_inproj_uni_fp8_m4_ : &p_inproj_uni_fp8_m8_);
        } else {
            pipe = m1 ? &p_inproj_uni_bf16_m1_ : (m4 ? &p_inproj_uni_bf16_m4_ : &p_inproj_uni_bf16_m8_);
        }
        s.dispatch_threadgroups(*pipe, ceil_div(total_rows, 8u), ceil_div(p.num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 13u, &ip, sizeof(ip));
        return;
    }

    // Tier 2a (`fp8attn`: `w_main == FP8_PerRow`) vs Tier 2b (`turbo-*`: `L0-19 w_main == NVFP4`):
    if (is_nvfp4(p.w_main.quant_kind)) {
        is_turbo_model_ = true;
    }
    // Independent dispatches inside the unified Metal 4 encoder run concurrently with zero barrier!
    const uint32_t in_cols = p.w_main.cols ? p.w_main.cols : kHiddenSize;
    uint32_t amax_mode = 0u;
    if (p.w_main.amax.size >= 8192ULL * sizeof(float)) amax_mode = 2u;
    else if (p.w_main.amax.size >= 4ULL * sizeof(float)) amax_mode = 1u;

    if (use_nax && (p.w_main.quant_kind == QuantKind::FP8_PerRow || is_nvfp4(p.w_main.quant_kind))) {
        NaxInProjParams np{};
        np.m = p.num_rows;
        np.k = in_cols;
        np.total_out_rows = kInProjMainRows;
        np.flags = (amax_mode << 5);
        np.outer_denom = (p.w_main.outer_denom > 0.0f) ? p.w_main.outer_denom : kNvfp4OuterDenom;
        const bool is_nv = is_nvfp4(p.w_main.quant_kind);

        static const bool kV010DenseLegacy = (std::getenv("DYNAMO_V010_DENSE_LEGACY") != nullptr);
        static const bool kV011DenseLegacy = (std::getenv("DYNAMO_V011_DENSE_LEGACY") != nullptr);
        static const bool kV013DenseLegInp = (std::getenv("DYNAMO_V013_DENSE_LEGACY") != nullptr);
        const bool v013_inp_auto = !kV013DenseLegInp && (v013_dense_mode_ != V013DenseMode::Legacy);
        const bool is_r64_inp   = (p.num_rows >= 33u && p.num_rows <= 64u);
        const bool is_r17_64_inp = (p.num_rows >= (v013_inp_auto ? 5u : 17u) && p.num_rows <= 64u);
        const bool r64_auto_inp = is_r64_inp && (r64_dense_mode_ == R64DenseMode::Auto);
        const bool want_m64_bn32_inp = !kV010DenseLegacy && is_r17_64_inp &&
                                       (r64_dense_mode_ == R64DenseMode::Auto) &&
                                       (r32_dense_mode_ == R32DenseMode::Auto) &&
                                       (fp8_dense_mode_ == Fp8DenseMode::Auto);
        const bool force_m64_bn32_inp = (r64_dense_mode_ == R64DenseMode::M64Bn32) ||
                                        (r64_dense_mode_ == R64DenseMode::M32_4sg) ||
                                        (!is_nv && (fp8_dense_mode_ == Fp8DenseMode::M64Bn32 || fp8_dense_mode_ == Fp8DenseMode::M32_4sg));
        const bool r64_auto_32  = r64_auto_inp && !want_m64_bn32_inp && (is_nv || (!is_nv && p.num_rows <= 56u));
        const bool r64_force_32 = (is_r64_inp && (r64_dense_mode_ == R64DenseMode::Bm32x2)) || r64_auto_32;
        const bool r64_force_64 = is_r64_inp && (r64_dense_mode_ == R64DenseMode::Bm64);
        const bool r64_force_hf = is_r64_inp && (r64_dense_mode_ == R64DenseMode::HalfFp8);

        // v0.9.0/v0.10.0/v0.11.0 FP8 split `in_proj`:
        const bool same_k = (xk.gpu_addr == p.x_q.gpu_addr);
        const bool same_v = (xv.gpu_addr == p.x_q.gpu_addr) || (xv.gpu_addr == xk.gpu_addr);
        if (!is_nv && (in_cols & 7u) == 0u && !force_m64_bn32_inp && !want_m64_bn32_inp) {
            static const bool kLegacyFp8Inp = (std::getenv("DYNAMO_FP8_DENSE_LEGACY") != nullptr);
            const bool allow_v090_fp8_inp = !kLegacyFp8Inp &&
                (r64_dense_mode_ == R64DenseMode::Auto) && (r32_dense_mode_ == R32DenseMode::Auto) &&
                (allow_dense_half_fp8_ || (allow_turbo_half_fp8_ && (is_turbo_model_ || is_exl3_model_ || allow_fp8_pass0_half_) && same_k && same_v));
            Fp8DenseMode fp8_eff = fp8_dense_mode_;
            if (fp8_eff == Fp8DenseMode::Auto) {
                if (allow_v090_fp8_inp && p.num_rows >= 33u) {
                    static const bool kV012PreDenseLeg = (std::getenv("DYNAMO_V012_PREFILL_DENSE_LEGACY") != nullptr);
                    if (p.num_rows <= 64u)        fp8_eff = kV010DenseLegacy ? Fp8DenseMode::Half64x32 : Fp8DenseMode::Legacy;
                    else if (p.num_rows <= 512u)  fp8_eff = Fp8DenseMode::Half64x64;
                    else if (p.num_rows <= 2559u) fp8_eff = Fp8DenseMode::Half128x64;
                    else {
                        if (!kV012PreDenseLeg && !kV010DenseLegacy && ((same_k && same_v) || p.is_full_layer)) {
                            fp8_eff = Fp8DenseMode::Half128x128;
                        } else {
                            fp8_eff = (kV010DenseLegacy || (same_k && same_v)) ? Fp8DenseMode::Half128x64
                                    : (kV011DenseLegacy ? Fp8DenseMode::DqBf128x128
                                                        : Fp8DenseMode::SplitDqBf128x128);
                        }
                    }
                } else {
                    fp8_eff = Fp8DenseMode::Legacy;
                }
            }
            if (fp8_eff == Fp8DenseMode::SplitDqBf128x128) {
                const bool has_r    = p.w_r.data.valid();
                const bool has_sink = p.w_sink.data.valid();
                const bool has_kvt  = p.is_full_layer && p.w_kv_taps.data.valid();
                const bool aux_fp8_ok =
                    (!has_r    || (p.w_r.quant_kind == QuantKind::FP8_PerRow && (p.w_r.rows == 0 || p.w_r.rows == kRDim) && (p.w_r.cols == 0 || p.w_r.cols == in_cols) && is_aligned16(p.w_r.data))) &&
                    (!has_sink || (p.w_sink.quant_kind == QuantKind::FP8_PerRow && (p.w_sink.rows == 0 || p.w_sink.rows == kNumQHeads) && (p.w_sink.cols == 0 || p.w_sink.cols == in_cols) && is_aligned16(p.w_sink.data))) &&
                    (!has_kvt  || (p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow && p.w_kv_taps.scales.size >= 64ULL * sizeof(float) && is_aligned16(p.w_kv_taps.data)));
                if (aux_fp8_ok && (in_cols & 15u) == 0u && is_aligned16(p.w_main.data) && is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                    const uint32_t total_rows = has_kvt ? 8664u : (has_sink ? 8600u : (has_r ? 8576u : kInProjMainRows));
                    const uint64_t w_dq_b = (uint64_t(total_rows) * in_cols * 2ULL + 127ULL) & ~127ULL;
                    BufferView pool{};
                    if (w_dq_b <= 48ULL * 1024ULL * 1024ULL && alloc_nax_scratch(s, w_dq_b, 0ULL, &pool, nullptr)) {
                        BufferView w_dq = pool.slice(0, uint64_t(total_rows) * in_cols * 2ULL);
                        const uint32_t dq_sel = 1u | (has_r ? 2u : 0u) | (has_sink ? 4u : 0u) | (has_kvt ? 8u : 0u);
                        struct { uint32_t k, flags, base, total; } dqp{in_cols, dq_sel, 0u, total_rows};
                        BufferView dqbufs[5] = {
                            p.w_main.data,
                            has_r ? p.w_r.data : dummy,
                            has_sink ? p.w_sink.data : dummy,
                            has_kvt ? p.w_kv_taps.data : dummy,
                            w_dq
                        };
                        s.dispatch_threadgroups(p_nax_dequant_fp8_split_bf16_, ceil_div(total_rows, 4u), 1u, 1u,
                                                128u, 1u, 1u, dqbufs, 5u, &dqp, sizeof(dqp));
                        s.stage_barrier(StageBarrier::DispatchToDispatch);

                        const bool main_pr = (p.w_main.scales.size >= uint64_t(kInProjMainRows) * sizeof(float));
                        const bool r_pr    = has_r && (p.w_r.scales.size >= uint64_t(kRDim) * sizeof(float));
                        const bool s_pr    = has_sink && (p.w_sink.scales.size >= uint64_t(kNumQHeads) * sizeof(float));
                        NaxInProjParams np_dq = np;
                        np_dq.total_out_rows  = total_rows;
                        np_dq.flags           = (has_kvt ? 1u : 0u) | (has_r ? 2u : 0u) | (has_sink ? 4u : 0u)
                                              | (r_pr ? 8u : 0u) | (s_pr ? 16u : 0u)
                                              | (main_pr ? (2u << 5) : 0u);
                        np_dq.outer_denom     = 0.0f;
                        np_dq.pad[1]          = dense_swz_log_;
                        const uint32_t max_tx = has_kvt ? 70u : (has_sink ? 68u : (has_r ? 67u : 64u));
                        BufferView mbufs[16] = {
                            w_dq, or_dummy(p.w_main.scales, dummy),
                            has_r ? or_dummy(p.w_r.scales, dummy) : dummy,
                            has_sink ? or_dummy(p.w_sink.scales, dummy) : dummy,
                            has_kvt ? or_dummy(p.w_kv_taps.scales, dummy) : dummy,
                            p.x_q, xk, xv,
                            p.out_q, has_r ? p.out_r : dummy, p.out_gate, has_sink ? p.out_sink : dummy,
                            p.out_k, p.out_v,
                            has_kvt ? p.out_k_taps : dummy, has_kvt ? p.out_v_taps : dummy
                        };
                        s.dispatch_threadgroups(p_nax_inproj_split_dq_bf_128x128_, max_tx, ceil_div(p.num_rows, 128u), 1u,
                                                256u, 1u, 1u, mbufs, 16u, &np_dq, sizeof(np_dq));
                        return;
                    }
                }
                // Non-FP8 aux weights: fall back gracefully to `DqBf128x128`!
                fp8_eff = Fp8DenseMode::DqBf128x128;
            }
            if (fp8_eff == Fp8DenseMode::DqBf128x64 || fp8_eff == Fp8DenseMode::DqBf128x128) {
                if ((in_cols & 15u) == 0u && is_aligned16(p.w_main.data) && is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                    const uint64_t w_dq_b = (uint64_t(kInProjMainRows) * in_cols * 2ULL + 127ULL) & ~127ULL;
                    BufferView pool{};
                    if (w_dq_b <= 48ULL * 1024ULL * 1024ULL && alloc_nax_scratch(s, w_dq_b, 0ULL, &pool, nullptr)) {
                        BufferView w_dq = pool.slice(0, uint64_t(kInProjMainRows) * in_cols * 2ULL);
                        const uint32_t dq_flags = (p.w_main.scales.size >= uint64_t(kInProjMainRows) * sizeof(float)) ? 2u : 0u;
                        struct { uint32_t nrows, k, flags, pad; } dqp{kInProjMainRows, in_cols, dq_flags, 0u};
                        BufferView dqbufs[3] = {p.w_main.data, or_dummy(p.w_main.scales, dummy), w_dq};
                        s.dispatch_threadgroups(p_nax_dequant_fp8_bf16_, ceil_div(kInProjMainRows, 4u), 1u, 1u,
                                                128u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                        s.stage_barrier(StageBarrier::DispatchToDispatch);

                        const bool use_128n = (fp8_eff == Fp8DenseMode::DqBf128x128);
                        const uint32_t bm = 128u, bn = use_128n ? 128u : 64u;
                        const MetalPipeline& dpipe = use_128n ? p_nax_inproj_main_dq_bf_128x128_ : p_nax_inproj_main_dq_bf_128x64_;
                        NaxInProjParams np_dq = np;
                        np_dq.flags       = (dq_flags != 0u) ? (2u << 5) : 0u; // smode=2 (per-row) w/ outer_denom=0 -> exact FP8*256!
                        np_dq.outer_denom = 0.0f;
                        np_dq.pad[1]      = dense_swz_log_;
                        BufferView mbufs[12] = {
                            w_dq, or_dummy(p.w_main.scales, dummy), p.x_q, xk, xv, dummy, dummy, dummy,
                            p.out_q, p.out_gate, p.out_k, p.out_v
                        };
                        s.dispatch_threadgroups(dpipe, 8192u / bn, ceil_div(p.num_rows, bm), 1u,
                                                256u, 1u, 1u, mbufs, 12u, &np_dq, sizeof(np_dq));
                        if (p.w_r.data.valid()) {
                            QuantWeightView wr = p.w_r;
                            if (wr.rows == 0) wr.rows = kRDim;
                            if (wr.cols == 0) wr.cols = in_cols;
                            if (wr.quant_kind == QuantKind::FP8_PerRow && is_aligned16(p.x_q)) {
                                NaxGemmParams rp{p.num_rows, wr.rows, wr.cols, 0u,
                                                 (wr.scales.size >= uint64_t(wr.rows) * 4ULL) ? 2u : 0u, 1.0f, {0, 0}};
                                BufferView rbufs[6] = {wr.data, dummy, or_dummy(wr.scales, dummy), p.x_q, dummy, p.out_r};
                                s.dispatch_threadgroups(p_nax_fp8_bf16_, ceil_div(wr.rows, 64u), ceil_div(p.num_rows, 64u), 1u,
                                                        128u, 1u, 1u, rbufs, 6u, &rp, sizeof(rp));
                            } else {
                                encode_dense_linear(s, wr, p.x_q, BufferView{}, p.out_r, p.num_rows, false, false, p.exact_rows);
                            }
                        }
                        if (p.w_sink.data.valid()) {
                            QuantWeightView ws = p.w_sink;
                            if (ws.rows == 0) ws.rows = kNumQHeads;
                            if (ws.cols == 0) ws.cols = in_cols;
                            if (ws.quant_kind == QuantKind::FP8_PerRow && is_aligned16(p.x_q)) {
                                NaxGemmParams sp_n{p.num_rows, ws.rows, ws.cols, 0u,
                                                   (ws.scales.size >= uint64_t(ws.rows) * 4ULL) ? 2u : 0u, 1.0f, {0, 0}};
                                BufferView sbufs[6] = {ws.data, dummy, or_dummy(ws.scales, dummy), p.x_q, dummy, p.out_sink};
                                s.dispatch_threadgroups(p_nax_fp8_bf16_, ceil_div(ws.rows, 64u), ceil_div(p.num_rows, 64u), 1u,
                                                        128u, 1u, 1u, sbufs, 6u, &sp_n, sizeof(sp_n));
                            } else {
                                encode_dense_linear(s, ws, p.x_q, BufferView{}, p.out_sink, p.num_rows, false, false, p.exact_rows);
                            }
                        }
                        if (p.is_full_layer && p.w_kv_taps.data.valid()) {
                            InProjParams tp{};
                            tp.num_rows = p.num_rows; tp.in_cols = in_cols; tp.total_out_rows = 64u;
                            tp.flags = (is_aligned16(xk) ? 4u : 0u) | (is_aligned16(xv) ? 8u : 0u) | (is_aligned16(p.w_kv_taps.data) ? 16u : 0u);
                            BufferView bufs[6] = {p.w_kv_taps.data, or_dummy(p.w_kv_taps.scales, dummy), xk, xv, p.out_k_taps, p.out_v_taps};
                            const MetalPipeline* tpipe = (p.w_kv_taps.quant_kind == QuantKind::P12_Lossless) ? &p_kv_taps_p12_m8_
                                                       : ((p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow) ? &p_kv_taps_fp8_m8_ : &p_kv_taps_bf16_m8_);
                            s.dispatch_threadgroups(*tpipe, 8u, ceil_div(p.num_rows, 8u), 1u, 128u, 1u, 1u, bufs, 6u, &tp, sizeof(tp));
                        }
                        return;
                    }
                }
            } else if (fp8_eff != Fp8DenseMode::Legacy) {
                uint32_t bm = 64u, bn = 64u, nsg = 4u;
                const MetalPipeline* main_pipe = &p_nax_inproj_main_half_fp8_;
                switch (fp8_eff) {
                    case Fp8DenseMode::Half16x32:
                    case Fp8DenseMode::Half64x32:  bm = 64u;  bn = 32u;  nsg = 4u; main_pipe = &p_nax_inproj_main_half_fp8_64x32_;   break;
                    case Fp8DenseMode::Half64x64:  bm = 64u;  bn = 64u;  nsg = 4u; main_pipe = &p_nax_inproj_main_half_fp8_;         break;
                    case Fp8DenseMode::Half128x64: bm = 128u; bn = 64u;  nsg = 8u; main_pipe = &p_nax_inproj_main_half_fp8_128x64_;  break;
                    case Fp8DenseMode::Half128x128:        bm = 128u; bn = 128u; nsg = 8u; main_pipe = &p_nax_inproj_main_half_fp8_128x128_; break;
                    default: break;
                }
                const bool has_aux64  = p.w_r.data.valid() || p.w_sink.data.valid() || (p.is_full_layer && p.w_kv_taps.data.valid());
                const uint32_t pad_bm = (has_aux64 && bm < 64u) ? 64u : bm;
                const uint32_t m_pad  = ceil_div(p.num_rows, pad_bm) * pad_bm;
                const uint32_t n_uniq = 1u + (same_k ? 0u : 1u) + (same_v ? 0u : 1u);
                const uint64_t one_x  = uint64_t(m_pad) * in_cols * 2ULL;
                const uint64_t one_s  = uint64_t(m_pad) * 4ULL;
                BufferView x_pool{}, s_pool{};
                if (alloc_nax_scratch(s, n_uniq * one_x, n_uniq * one_s, &x_pool, &s_pool)) {
                    const bool use_1sg = (m_pad <= 64u);
                    const uint32_t cgx = use_1sg ? m_pad : ceil_div(m_pad, 8u);
                    const uint32_t ctg = use_1sg ? 32u : 256u;

                    BufferView xq_h = x_pool.slice(0, one_x);
                    BufferView sq_v = s_pool.slice(0, one_s);
                    uint32_t slot_i = 1u;
                    BufferView xk_h = xq_h, sk_v = sq_v;
                    if (!same_k) {
                        xk_h = x_pool.slice(slot_i * one_x, one_x);
                        sk_v = s_pool.slice(slot_i * one_s, one_s);
                        ++slot_i;
                    }
                    BufferView xv_h = (xv.gpu_addr == p.x_q.gpu_addr) ? xq_h : xk_h;
                    BufferView sv_v = (xv.gpu_addr == p.x_q.gpu_addr) ? sq_v : sk_v;
                    if (!same_v) {
                        xv_h = x_pool.slice(slot_i * one_x, one_x);
                        sv_v = s_pool.slice(slot_i * one_s, one_s);
                    }

                    if (!kV010DenseLegacy && n_uniq > 1u) {
                        // Batched 1-dispatch QKV cast (cuts 3 dispatches -> 1 dispatch per full/looped visit!)
                        BufferView src_v[3] = {p.x_q, p.x_q, p.x_q};
                        BufferView dst_v[3] = {xq_h,  xq_h,  xq_h};
                        BufferView sc_v[3]  = {sq_v,  sq_v,  sq_v};
                        uint32_t ci = 1u;
                        if (!same_k) { src_v[ci] = xk; dst_v[ci] = xk_h; sc_v[ci] = sk_v; ++ci; }
                        if (!same_v) { src_v[ci] = xv; dst_v[ci] = xv_h; sc_v[ci] = sv_v; ++ci; }
                        struct { uint32_t m, k, n_uniq, m_pad; } qcp{p.num_rows, in_cols, ci, m_pad};
                        BufferView qbufs[9] = {
                            src_v[0], src_v[1], src_v[2],
                            dst_v[0], dst_v[1], dst_v[2],
                            sc_v[0],  sc_v[1],  sc_v[2]
                        };
                        const MetalPipeline& qpipe = use_1sg ? p_nax_cast_half_rowscale_qkv_1sg_ : p_nax_cast_half_rowscale_qkv_;
                        s.dispatch_threadgroups(qpipe, cgx, ci, 1u, ctg, 1u, 1u, qbufs, 9u, &qcp, sizeof(qcp));
                    } else {
                        struct { uint32_t m, k, flags, m_pad; } cp{p.num_rows, in_cols, 0u, m_pad};
                        const MetalPipeline& cpipe = use_1sg ? p_nax_cast_half_rowscale_1sg_ : p_nax_cast_half_rowscale_;
                        {
                            BufferView cb[4] = {p.x_q, dummy, xq_h, sq_v};
                            s.dispatch_threadgroups(cpipe, cgx, 1u, 1u, ctg, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                        }
                        if (!same_k) {
                            BufferView cb[4] = {xk, dummy, xk_h, sk_v};
                            s.dispatch_threadgroups(cpipe, cgx, 1u, 1u, ctg, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                        }
                        if (!same_v) {
                            BufferView cb[4] = {xv, dummy, xv_h, sv_v};
                            s.dispatch_threadgroups(cpipe, cgx, 1u, 1u, ctg, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                        }
                    }
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    NaxInProjParams np_hf = np;
                    np_hf.pad[0] = m_pad;
                    np_hf.pad[1] = (dense_swz_log_ != 0u) ? dense_swz_log_ : ((p.num_rows >= 256u) ? 3u : 0u);
                    BufferView mbufs[12] = {
                        p.w_main.data, or_dummy(p.w_main.scales, dummy),
                        xq_h, xk_h, xv_h, sq_v, sk_v, sv_v,
                        p.out_q, p.out_gate, p.out_k, p.out_v
                    };
                    s.dispatch_threadgroups(*main_pipe, 8192u / bn, ceil_div(p.num_rows, bm), 1u,
                                            nsg * 32u, 1u, 1u, mbufs, 12u, &np_hf, sizeof(np_hf));

                    // Aux projections (`w_r`, `w_sink`, `w_kv_taps`) reuse zero-padded `xq_h/xk_h/xv_h` (`m_pad % 64 == 0`)!
                    // v0.12.0: When all present aux weights are FP8_PerRow and `T > 64`, fuse all 3 into 1 concurrent dispatch (`5 -> 3` disp)!
                    static const bool kV012PrefillDenseLegacy = (std::getenv("DYNAMO_V012_PREFILL_DENSE_LEGACY") != nullptr);
                    const bool has_r_a    = p.w_r.data.valid();
                    const bool has_sink_a = p.w_sink.data.valid();
                    const bool has_kvt_a  = p.is_full_layer && p.w_kv_taps.data.valid();
                    const bool aux_fp8_1d = (has_r_a || has_sink_a || has_kvt_a) &&
                        (!has_r_a    || (p.w_r.quant_kind == QuantKind::FP8_PerRow && (p.w_r.rows == 0 || p.w_r.rows == kRDim) && (p.w_r.cols == 0 || p.w_r.cols == in_cols))) &&
                        (!has_sink_a || (p.w_sink.quant_kind == QuantKind::FP8_PerRow && (p.w_sink.rows == 0 || p.w_sink.rows == kNumQHeads) && (p.w_sink.cols == 0 || p.w_sink.cols == in_cols))) &&
                        (!has_kvt_a  || (p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow));
                    const bool fuse_aux_fp8 = !kV012PrefillDenseLegacy && (p.num_rows > 64u) && aux_fp8_1d;
                    if (fuse_aux_fp8) {
                        const bool r_pr   = has_r_a && (p.w_r.scales.size >= uint64_t(kRDim) * sizeof(float));
                        const bool s_pr   = has_sink_a && (p.w_sink.scales.size >= uint64_t(kNumQHeads) * sizeof(float));
                        const bool kvt_pr = has_kvt_a && (p.w_kv_taps.scales.size >= 64ULL * sizeof(float));
                        NaxInProjParams ap{};
                        ap.m = p.num_rows; ap.k = in_cols; ap.total_out_rows = 472u;
                        ap.flags = (has_kvt_a ? 1u : 0u) | (has_r_a ? 2u : 0u) | (has_sink_a ? 4u : 0u)
                                 | (r_pr ? 8u : 0u) | (s_pr ? 16u : 0u) | (kvt_pr ? 64u : 0u);
                        ap.pad[0] = m_pad;
                        const uint32_t aux_gx = has_kvt_a ? 9u : (has_sink_a ? 7u : 6u);
                        BufferView abufs[16] = {
                            has_r_a ? p.w_r.data : dummy,
                            has_sink_a ? p.w_sink.data : dummy,
                            has_kvt_a ? p.w_kv_taps.data : dummy,
                            has_r_a ? or_dummy(p.w_r.scales, dummy) : dummy,
                            has_sink_a ? or_dummy(p.w_sink.scales, dummy) : dummy,
                            has_kvt_a ? or_dummy(p.w_kv_taps.scales, dummy) : dummy,
                            xq_h, xk_h, xv_h, sq_v, sk_v, sv_v,
                            has_r_a ? p.out_r : dummy,
                            has_sink_a ? p.out_sink : dummy,
                            has_kvt_a ? p.out_k_taps : dummy,
                            has_kvt_a ? p.out_v_taps : dummy
                        };
                        s.dispatch_threadgroups(p_nax_inproj_aux_half_fp8_64x64_, aux_gx, ceil_div(p.num_rows, 64u), 1u,
                                                128u, 1u, 1u, abufs, 16u, &ap, sizeof(ap));
                        return;
                    }
                    const bool r_use_64n = (p.num_rows > 64u);
                    const uint32_t r_bn  = r_use_64n ? 64u : 32u;
                    const MetalPipeline& r_pipe = r_use_64n ? p_nax_half_fp8_sc_bf16_64_ : p_nax_half_fp8_sc_bf16_64x32_;
                    if (p.w_r.data.valid()) {
                        QuantWeightView wr = p.w_r;
                        if (wr.rows == 0) wr.rows = kRDim;
                        if (wr.cols == 0) wr.cols = in_cols;
                        if (wr.quant_kind == QuantKind::FP8_PerRow && wr.cols == in_cols) {
                            NaxGemmParams rp{p.num_rows, wr.rows, wr.cols, 0u,
                                             (wr.scales.size >= uint64_t(wr.rows) * 4ULL) ? 2u : 0u, 1.0f, {m_pad, 0u}};
                            BufferView rbufs[5] = {xq_h, wr.data, sq_v, or_dummy(wr.scales, dummy), p.out_r};
                            s.dispatch_threadgroups(r_pipe, ceil_div(wr.rows, r_bn), ceil_div(p.num_rows, 64u), 1u,
                                                    128u, 1u, 1u, rbufs, 5u, &rp, sizeof(rp));
                        } else {
                            encode_dense_linear(s, wr, p.x_q, BufferView{}, p.out_r, p.num_rows, false, false, p.exact_rows);
                        }
                    }
                    if (p.w_sink.data.valid()) {
                        QuantWeightView ws = p.w_sink;
                        if (ws.rows == 0) ws.rows = kNumQHeads;
                        if (ws.cols == 0) ws.cols = in_cols;
                        if (ws.quant_kind == QuantKind::FP8_PerRow && ws.cols == in_cols) {
                            NaxGemmParams sp_n{p.num_rows, ws.rows, ws.cols, 0u,
                                               (ws.scales.size >= uint64_t(ws.rows) * 4ULL) ? 2u : 0u, 1.0f, {m_pad, 0u}};
                            BufferView sbufs[5] = {xq_h, ws.data, sq_v, or_dummy(ws.scales, dummy), p.out_sink};
                            s.dispatch_threadgroups(p_nax_half_fp8_sc_bf16_64x32_, ceil_div(ws.rows, 32u), ceil_div(p.num_rows, 64u), 1u,
                                                    128u, 1u, 1u, sbufs, 5u, &sp_n, sizeof(sp_n));
                        } else {
                            encode_dense_linear(s, ws, p.x_q, BufferView{}, p.out_sink, p.num_rows, false, false, p.exact_rows);
                        }
                    }
                    if (p.is_full_layer && p.w_kv_taps.data.valid()) {
                        if (p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow) {
                            NaxInProjParams ktp{};
                            ktp.m              = p.num_rows;
                            ktp.k              = in_cols;
                            ktp.total_out_rows = 64u;
                            ktp.pad[0]         = m_pad;
                            BufferView ktbufs[8] = {
                                p.w_kv_taps.data, or_dummy(p.w_kv_taps.scales, dummy),
                                xk_h, xv_h, sk_v, sv_v, p.out_k_taps, p.out_v_taps
                            };
                            s.dispatch_threadgroups(p_nax_kv_taps_half_fp8_64_, 2u, ceil_div(p.num_rows, 64u), 1u,
                                                    128u, 1u, 1u, ktbufs, 8u, &ktp, sizeof(ktp));
                        } else {
                            InProjParams tp{};
                            tp.num_rows       = p.num_rows;
                            tp.in_cols        = in_cols;
                            tp.total_out_rows = 64u;
                            tp.flags          = (is_aligned16(xk) ? 4u : 0u)
                                              | (is_aligned16(xv) ? 8u : 0u)
                                              | (is_aligned16(p.w_kv_taps.data) ? 16u : 0u);
                            BufferView bufs[6] = {
                                p.w_kv_taps.data, or_dummy(p.w_kv_taps.scales, dummy),
                                xk, xv, p.out_k_taps, p.out_v_taps
                            };
                            const MetalPipeline* tpipe = (p.w_kv_taps.quant_kind == QuantKind::P12_Lossless) ? &p_kv_taps_p12_m8_ : &p_kv_taps_bf16_m8_;
                            s.dispatch_threadgroups(*tpipe, 8u, ceil_div(p.num_rows, 8u), 1u,
                                                    128u, 1u, 1u, bufs, 6u, &tp, sizeof(tp));
                        }
                    }
                    return;
                }
            }
        }

        // Native zero-`s_bf` (`cb.store`) `half x metal_fp8_e4m3_format` for FP8 split `in_proj` (`T >= 48`):
        const bool want_half_fp8_main = r64_force_hf ||
            (!r64_force_32 && !r64_force_64 && !want_m64_bn32_inp && !force_m64_bn32_inp &&
             (allow_dense_half_fp8_ || (allow_turbo_half_fp8_ && (is_turbo_model_ || is_exl3_model_ || allow_fp8_pass0_half_) && same_k && same_v)));
        if (want_half_fp8_main && !is_nv && p.num_rows >= 48u && (in_cols & 7u) == 0u) {
            const uint32_t n_uniq = 1u + (same_k ? 0u : 1u) + (same_v ? 0u : 1u);
            const uint64_t one_x  = uint64_t(p.num_rows) * in_cols * 2ULL;
            const uint64_t one_s  = uint64_t(p.num_rows) * 4ULL;
            BufferView x_pool{}, s_pool{};
            if (alloc_nax_scratch(s, n_uniq * one_x, n_uniq * one_s, &x_pool, &s_pool)) {
                struct { uint32_t m, k, flags, pad; } cp{p.num_rows, in_cols, 0u, 0u};
                BufferView xq_h = x_pool.slice(0, one_x);
                BufferView sq_v = s_pool.slice(0, one_s);
                {
                    BufferView cb[4] = {p.x_q, dummy, xq_h, sq_v};
                    s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(p.num_rows, 8u), 1u, 1u,
                                            256u, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                }
                uint32_t slot_i = 1u;
                BufferView xk_h = xq_h, sk_v = sq_v;
                if (!same_k) {
                    xk_h = x_pool.slice(slot_i * one_x, one_x);
                    sk_v = s_pool.slice(slot_i * one_s, one_s);
                    ++slot_i;
                    BufferView cb[4] = {xk, dummy, xk_h, sk_v};
                    s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(p.num_rows, 8u), 1u, 1u,
                                            256u, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                }
                BufferView xv_h = (xv.gpu_addr == p.x_q.gpu_addr) ? xq_h : xk_h;
                BufferView sv_v = (xv.gpu_addr == p.x_q.gpu_addr) ? sq_v : sk_v;
                if (!same_v) {
                    xv_h = x_pool.slice(slot_i * one_x, one_x);
                    sv_v = s_pool.slice(slot_i * one_s, one_s);
                    BufferView cb[4] = {xv, dummy, xv_h, sv_v};
                    s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(p.num_rows, 8u), 1u, 1u,
                                            256u, 1u, 1u, cb, 4u, &cp, sizeof(cp));
                }
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                BufferView mbufs[12] = {
                    p.w_main.data, or_dummy(p.w_main.scales, dummy),
                    xq_h, xk_h, xv_h, sq_v, sk_v, sv_v,
                    p.out_q, p.out_gate, p.out_k, p.out_v
                };
                s.dispatch_threadgroups(p_nax_inproj_main_half_fp8_, 128u, ceil_div(p.num_rows, 64u), 1u,
                                        128u, 1u, 1u, mbufs, 12u, &np, sizeof(np));

                const bool use_64   = (p.num_rows >= 48u);
                const uint32_t bm   = use_64 ? 64u : 32u;
                const uint32_t nsg  = use_64 ? 4u  : 2u;
                const MetalPipeline& sc_pipe = use_64 ? p_nax_half_fp8_sc_bf16_64_ : p_nax_half_fp8_sc_bf16_32_;

                if (p.w_r.data.valid()) {
                    QuantWeightView wr = p.w_r;
                    if (wr.rows == 0) wr.rows = kRDim;
                    if (wr.cols == 0) wr.cols = in_cols;
                    if (wr.quant_kind == QuantKind::FP8_PerRow && wr.cols == in_cols) {
                        NaxGemmParams rp{p.num_rows, wr.rows, wr.cols, 0u,
                                         (wr.scales.size >= uint64_t(wr.rows) * 4ULL) ? 2u : 0u, 1.0f, {0, 0}};
                        BufferView rbufs[5] = {xq_h, wr.data, sq_v, or_dummy(wr.scales, dummy), p.out_r};
                        s.dispatch_threadgroups(sc_pipe, ceil_div(wr.rows, 64u), ceil_div(p.num_rows, bm), 1u,
                                                nsg * 32u, 1u, 1u, rbufs, 5u, &rp, sizeof(rp));
                    } else {
                        encode_dense_linear(s, wr, p.x_q, BufferView{}, p.out_r, p.num_rows, false, false, p.exact_rows);
                    }
                }
                if (p.w_sink.data.valid()) {
                    QuantWeightView ws = p.w_sink;
                    if (ws.rows == 0) ws.rows = kNumQHeads;
                    if (ws.cols == 0) ws.cols = in_cols;
                    if (ws.quant_kind == QuantKind::FP8_PerRow && ws.cols == in_cols) {
                        NaxGemmParams sp_n{p.num_rows, ws.rows, ws.cols, 0u,
                                           (ws.scales.size >= uint64_t(ws.rows) * 4ULL) ? 2u : 0u, 1.0f, {0, 0}};
                        BufferView sbufs[5] = {xq_h, ws.data, sq_v, or_dummy(ws.scales, dummy), p.out_sink};
                        s.dispatch_threadgroups(sc_pipe, ceil_div(ws.rows, 64u), ceil_div(p.num_rows, bm), 1u,
                                                nsg * 32u, 1u, 1u, sbufs, 5u, &sp_n, sizeof(sp_n));
                    } else {
                        encode_dense_linear(s, ws, p.x_q, BufferView{}, p.out_sink, p.num_rows, false, false, p.exact_rows);
                    }
                }
                if (p.is_full_layer && p.w_kv_taps.data.valid()) {
                    InProjParams tp{};
                    tp.num_rows       = p.num_rows;
                    tp.in_cols        = in_cols;
                    tp.total_out_rows = 64u;
                    tp.flags          = (is_aligned16(xk) ? 4u : 0u)
                                      | (is_aligned16(xv) ? 8u : 0u)
                                      | (is_aligned16(p.w_kv_taps.data) ? 16u : 0u);
                    BufferView bufs[6] = {
                        p.w_kv_taps.data, or_dummy(p.w_kv_taps.scales, dummy),
                        xk, xv, p.out_k_taps, p.out_v_taps
                    };
                    const MetalPipeline* tpipe = (p.w_kv_taps.quant_kind == QuantKind::P12_Lossless) ? &p_kv_taps_p12_m8_
                                               : ((p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow) ? &p_kv_taps_fp8_m8_ : &p_kv_taps_bf16_m8_);
                    s.dispatch_threadgroups(*tpipe, 8u, ceil_div(p.num_rows, 8u), 1u,
                                            128u, 1u, 1u, bufs, 6u, &tp, sizeof(tp));
                }
                return;
            }
        }

        // v0.7.0/v0.11.0 High-throughput NVFP4_G16 split `in_proj` NAX (`turbo-v5` / `turbo-v4` 31/48 layers!):
        //   - `T >= 768`: Full layers w/ `kv_taps` -> `SplitDqBf128x128` (eliminates 2048-TG scalar `kv_taps` + cuts 5->3 disp/layer!);
        //                 SWA layers -> `DqBf128x128` (concurrent `w_r`/`w_sink`).
        //   - `65 <= T < 768`: `Pipe64x64K32` (`1.096x–1.271x` vs Legacy64!) + zero-barrier concurrent `w_r`/`w_sink`/`w_kv_taps`.
        if (is_nv &&
            ((nvfp4_dense_mode_ != Nvfp4DenseMode::Auto && nvfp4_dense_mode_ != Nvfp4DenseMode::Legacy64 && p.num_rows >= 32u) ||
             (nvfp4_dense_mode_ == Nvfp4DenseMode::Auto && p.num_rows >= 65u))) {
            static const bool kV014DenseLegInp = (std::getenv("DYNAMO_V014_DENSE_LEGACY") != nullptr);
            const bool v013_nv_split2d = (v013_dense_mode_ == V013DenseMode::V013Prefill2d) ||
                                         (v013_dense_mode_ == V013DenseMode::Auto && !kV013DenseLegInp);
            const Nvfp4DenseMode dq_inp_auto = (!kV011DenseLegacy && (v013_nv_split2d || (p.is_full_layer && p.w_kv_taps.data.valid())))
                ? Nvfp4DenseMode::SplitDqBf128x128
                : Nvfp4DenseMode::DqBf128x128;
            const bool want_v014_dir_inp = !kV014DenseLegInp && v013_nv_split2d &&
                                           (p.num_rows >= 512u && p.num_rows <= 1024u);
            const Nvfp4DenseMode eff = (nvfp4_dense_mode_ == Nvfp4DenseMode::Auto)
                ? (want_v014_dir_inp ? Nvfp4DenseMode::V014Direct128x64
                                     : ((p.num_rows >= 768u) ? dq_inp_auto : Nvfp4DenseMode::Pipe64x64K32))
                : nvfp4_dense_mode_;
            if (eff == Nvfp4DenseMode::V014Direct128x64 && (in_cols & 63u) == 0u &&
                is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                const bool has_r    = p.w_r.data.valid();
                const bool has_sink = p.w_sink.data.valid();
                const bool has_kvt  = p.is_full_layer && p.w_kv_taps.data.valid();
                const bool aux_fp8_ok =
                    (!has_r    || (p.w_r.quant_kind == QuantKind::FP8_PerRow && (p.w_r.rows == 0 || p.w_r.rows == kRDim) && (p.w_r.cols == 0 || p.w_r.cols == in_cols) && is_aligned16(p.w_r.data))) &&
                    (!has_sink || (p.w_sink.quant_kind == QuantKind::FP8_PerRow && (p.w_sink.rows == 0 || p.w_sink.rows == kNumQHeads) && (p.w_sink.cols == 0 || p.w_sink.cols == in_cols) && is_aligned16(p.w_sink.data))) &&
                    (!has_kvt  || (p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow && p.w_kv_taps.scales.size >= 64ULL * sizeof(float) && is_aligned16(p.w_kv_taps.data)));
                if (aux_fp8_ok) {
                    const bool r_pr = has_r && (p.w_r.scales.size >= uint64_t(kRDim) * sizeof(float));
                    const bool s_pr = has_sink && (p.w_sink.scales.size >= uint64_t(kNumQHeads) * sizeof(float));
                    NaxInProjParams np_dir = np;
                    np_dir.total_out_rows  = has_kvt ? 8664u : (has_sink ? 8600u : (has_r ? 8576u : kInProjMainRows));
                    np_dir.flags           = (has_kvt ? 1u : 0u) | (has_r ? 2u : 0u) | (has_sink ? 4u : 0u)
                                           | (r_pr ? 8u : 0u) | (s_pr ? 16u : 0u)
                                           | (amax_mode << 5);
                    np_dir.pad[1]          = dense_swz_log_;
                    const uint32_t max_tx  = has_kvt ? 137u : (has_sink ? 135u : (has_r ? 134u : 128u));
                    BufferView dbufs[20] = {
                        p.w_main.data, or_dummy(p.w_main.scales, dummy), or_dummy(p.w_main.amax, dummy),
                        has_r ? p.w_r.data : dummy, has_r ? or_dummy(p.w_r.scales, dummy) : dummy,
                        has_sink ? p.w_sink.data : dummy, has_sink ? or_dummy(p.w_sink.scales, dummy) : dummy,
                        has_kvt ? p.w_kv_taps.data : dummy, has_kvt ? or_dummy(p.w_kv_taps.scales, dummy) : dummy,
                        p.x_q, xk, xv,
                        p.out_q, has_r ? p.out_r : dummy, p.out_gate, has_sink ? p.out_sink : dummy,
                        p.out_k, p.out_v,
                        has_kvt ? p.out_k_taps : dummy, has_kvt ? p.out_v_taps : dummy
                    };
                    s.dispatch_threadgroups(p_nax_inproj_split_nv_direct_bf_128x64k64_, max_tx, ceil_div(p.num_rows, 128u), 1u,
                                            256u, 1u, 1u, dbufs, 20u, &np_dir, sizeof(np_dir));
                    return;
                }
            }
            const bool is_dq = (eff == Nvfp4DenseMode::DqBf64x64 || eff == Nvfp4DenseMode::DqBf128x64 ||
                                eff == Nvfp4DenseMode::DqBf64x128 || eff == Nvfp4DenseMode::DqBf128x128 ||
                                eff == Nvfp4DenseMode::SplitDqBf128x128);
            auto dispatch_split_aux_bf = [&]() {
                if (p.w_r.data.valid()) {
                    QuantWeightView wr = p.w_r;
                    if (wr.rows == 0) wr.rows = kRDim;
                    if (wr.cols == 0) wr.cols = in_cols;
                    if (wr.quant_kind == QuantKind::FP8_PerRow && is_aligned16(p.x_q)) {
                        NaxGemmParams rp{p.num_rows, wr.rows, wr.cols, 0u,
                                         (wr.scales.size >= uint64_t(wr.rows) * 4ULL) ? 2u : 0u, 1.0f, {0, 0}};
                        BufferView rbufs[6] = {wr.data, dummy, or_dummy(wr.scales, dummy), p.x_q, dummy, p.out_r};
                        s.dispatch_threadgroups(p_nax_fp8_bf16_, ceil_div(wr.rows, 64u), ceil_div(p.num_rows, 64u), 1u,
                                                128u, 1u, 1u, rbufs, 6u, &rp, sizeof(rp));
                    } else {
                        encode_dense_linear(s, wr, p.x_q, BufferView{}, p.out_r, p.num_rows, false, false, p.exact_rows);
                    }
                }
                if (p.w_sink.data.valid()) {
                    QuantWeightView ws = p.w_sink;
                    if (ws.rows == 0) ws.rows = kNumQHeads;
                    if (ws.cols == 0) ws.cols = in_cols;
                    if (ws.quant_kind == QuantKind::FP8_PerRow && is_aligned16(p.x_q)) {
                        NaxGemmParams sp_n{p.num_rows, ws.rows, ws.cols, 0u,
                                           (ws.scales.size >= uint64_t(ws.rows) * 4ULL) ? 2u : 0u, 1.0f, {0, 0}};
                        BufferView sbufs[6] = {ws.data, dummy, or_dummy(ws.scales, dummy), p.x_q, dummy, p.out_sink};
                        s.dispatch_threadgroups(p_nax_fp8_bf16_, ceil_div(ws.rows, 64u), ceil_div(p.num_rows, 64u), 1u,
                                                128u, 1u, 1u, sbufs, 6u, &sp_n, sizeof(sp_n));
                    } else {
                        encode_dense_linear(s, ws, p.x_q, BufferView{}, p.out_sink, p.num_rows, false, false, p.exact_rows);
                    }
                }
                if (p.is_full_layer && p.w_kv_taps.data.valid()) {
                    InProjParams tp{};
                    tp.num_rows = p.num_rows; tp.in_cols = in_cols; tp.total_out_rows = 64u;
                    tp.flags = (is_aligned16(xk) ? 4u : 0u) | (is_aligned16(xv) ? 8u : 0u) | (is_aligned16(p.w_kv_taps.data) ? 16u : 0u);
                    BufferView bufs[6] = {p.w_kv_taps.data, or_dummy(p.w_kv_taps.scales, dummy), xk, xv, p.out_k_taps, p.out_v_taps};
                    const MetalPipeline* tpipe = (p.w_kv_taps.quant_kind == QuantKind::P12_Lossless) ? &p_kv_taps_p12_m8_
                                               : ((p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow) ? &p_kv_taps_fp8_m8_ : &p_kv_taps_bf16_m8_);
                    s.dispatch_threadgroups(*tpipe, 8u, ceil_div(p.num_rows, 8u), 1u, 128u, 1u, 1u, bufs, 6u, &tp, sizeof(tp));
                }
            };
            if (eff == Nvfp4DenseMode::SplitDqBf128x128 && (in_cols & 15u) == 0u &&
                is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                const bool has_r    = p.w_r.data.valid();
                const bool has_sink = p.w_sink.data.valid();
                const bool has_kvt  = p.is_full_layer && p.w_kv_taps.data.valid();
                const bool aux_fp8_ok =
                    (!has_r    || (p.w_r.quant_kind == QuantKind::FP8_PerRow && (p.w_r.rows == 0 || p.w_r.rows == kRDim) && (p.w_r.cols == 0 || p.w_r.cols == in_cols) && is_aligned16(p.w_r.data))) &&
                    (!has_sink || (p.w_sink.quant_kind == QuantKind::FP8_PerRow && (p.w_sink.rows == 0 || p.w_sink.rows == kNumQHeads) && (p.w_sink.cols == 0 || p.w_sink.cols == in_cols) && is_aligned16(p.w_sink.data))) &&
                    (!has_kvt  || (p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow && p.w_kv_taps.scales.size >= 64ULL * sizeof(float) && is_aligned16(p.w_kv_taps.data)));
                const uint32_t total_rows = has_kvt ? 8664u : (has_sink ? 8600u : (has_r ? 8576u : kInProjMainRows));
                const uint64_t w_dq_b = (uint64_t(total_rows) * in_cols * 2ULL + 127ULL) & ~127ULL;
                BufferView pool{};
                if (aux_fp8_ok && w_dq_b <= 48ULL * 1024ULL * 1024ULL && alloc_nax_scratch(s, w_dq_b, 0ULL, &pool, nullptr)) {
                    BufferView w_dq = pool.slice(0, uint64_t(total_rows) * in_cols * 2ULL);
                    if (v013_nv_split2d) {
                        const uint32_t nblk16_nv = uint32_t(uint64_t(kInProjMainRows) * (in_cols >> 4));
                        const uint32_t nv_tgs    = ceil_div(nblk16_nv, 512u);
                        const uint32_t aux_rows  = (total_rows > kInProjMainRows) ? (total_rows - kInProjMainRows) : 0u;
                        const uint32_t aux_tgs   = ceil_div(aux_rows, 8u);
                        const uint32_t dq_sel    = (has_r ? 2u : 0u) | (has_sink ? 4u : 0u) | (has_kvt ? 8u : 0u);
                        struct { uint32_t nblk16_nv, wa_flags, nv_tgs, K, aux_flags, aux_rows, pad[2]; } fdp{
                            nblk16_nv,
                            (((p.w_main.data.gpu_addr & 7ULL) == 0ULL) ? 1u : 0u) |
                            (((p.w_main.data.gpu_addr & 15ULL) == 0ULL) ? 2u : 0u) |
                            (((p.w_main.scales.gpu_addr & 1ULL) == 0ULL) ? 4u : 0u),
                            nv_tgs, in_cols, dq_sel, aux_rows, {0u, 0u}
                        };
                        BufferView fbufs[6] = {
                            p.w_main.data, or_dummy(p.w_main.scales, dummy),
                            has_r ? p.w_r.data : dummy,
                            has_sink ? p.w_sink.data : dummy,
                            has_kvt ? p.w_kv_taps.data : dummy,
                            w_dq
                        };
                        s.dispatch_threadgroups(p_nax_dequant_nv_fp8_split_bf16_, nv_tgs + aux_tgs, 1u, 1u,
                                                256u, 1u, 1u, fbufs, 6u, &fdp, sizeof(fdp));
                    } else {
                        struct { uint32_t nblk16, wa_flags; } dqp{
                            uint32_t(uint64_t(kInProjMainRows) * (in_cols >> 4)),
                            (((p.w_main.data.gpu_addr & 7ULL) == 0ULL) ? 1u : 0u) |
                            (((p.w_main.data.gpu_addr & 15ULL) == 0ULL) ? 2u : 0u) |
                            (((p.w_main.scales.gpu_addr & 1ULL) == 0ULL) ? 4u : 0u)
                        };
                        BufferView dqbufs[3] = {p.w_main.data, or_dummy(p.w_main.scales, dummy), w_dq};
                        s.dispatch_threadgroups(p_nax_dequant_nv_bf16_, ceil_div(dqp.nblk16, 512u), 1u, 1u,
                                                256u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                        if (total_rows > kInProjMainRows) {
                            const uint32_t aux_rows = total_rows - kInProjMainRows;
                            const uint32_t dq_sel   = (has_r ? 2u : 0u) | (has_sink ? 4u : 0u) | (has_kvt ? 8u : 0u);
                            struct { uint32_t k, flags, base, total; } adqp{in_cols, dq_sel, kInProjMainRows, aux_rows};
                            BufferView abufs[5] = {
                                dummy,
                                has_r ? p.w_r.data : dummy,
                                has_sink ? p.w_sink.data : dummy,
                                has_kvt ? p.w_kv_taps.data : dummy,
                                w_dq
                            };
                            // Disjoint rows [8192..total_rows) -> runs concurrently with NVFP4 w_main dequant!
                            s.dispatch_threadgroups(p_nax_dequant_fp8_split_bf16_, ceil_div(aux_rows, 4u), 1u, 1u,
                                                    128u, 1u, 1u, abufs, 5u, &adqp, sizeof(adqp));
                        }
                    }
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    const bool r_pr = has_r && (p.w_r.scales.size >= uint64_t(kRDim) * sizeof(float));
                    const bool s_pr = has_sink && (p.w_sink.scales.size >= uint64_t(kNumQHeads) * sizeof(float));
                    NaxInProjParams np_dq = np;
                    np_dq.total_out_rows  = total_rows;
                    np_dq.flags           = (has_kvt ? 1u : 0u) | (has_r ? 2u : 0u) | (has_sink ? 4u : 0u)
                                          | (r_pr ? 8u : 0u) | (s_pr ? 16u : 0u)
                                          | (amax_mode << 5);
                    np_dq.pad[1]          = dense_swz_log_;
                    const uint32_t max_tx = has_kvt ? 70u : (has_sink ? 68u : (has_r ? 67u : 64u));
                    BufferView mbufs[16] = {
                        w_dq, or_dummy(p.w_main.amax, dummy),
                        has_r ? or_dummy(p.w_r.scales, dummy) : dummy,
                        has_sink ? or_dummy(p.w_sink.scales, dummy) : dummy,
                        has_kvt ? or_dummy(p.w_kv_taps.scales, dummy) : dummy,
                        p.x_q, xk, xv,
                        p.out_q, has_r ? p.out_r : dummy, p.out_gate, has_sink ? p.out_sink : dummy,
                        p.out_k, p.out_v,
                        has_kvt ? p.out_k_taps : dummy, has_kvt ? p.out_v_taps : dummy
                    };
                    s.dispatch_threadgroups(p_nax_inproj_split_dq_bf_128x128_, max_tx, ceil_div(p.num_rows, 128u), 1u,
                                            256u, 1u, 1u, mbufs, 16u, &np_dq, sizeof(np_dq));
                    return;
                }
            }
            if (is_dq && (in_cols & 15u) == 0u && is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                const uint64_t w_dq_b = (uint64_t(kInProjMainRows) * in_cols * 2ULL + 127ULL) & ~127ULL;
                BufferView pool{};
                if (alloc_nax_scratch(s, w_dq_b, 0ULL, &pool, nullptr)) {
                    BufferView w_dq = pool.slice(0, uint64_t(kInProjMainRows) * in_cols * 2ULL);
                    struct { uint32_t nblk16, wa_flags; } dqp{
                        uint32_t(uint64_t(kInProjMainRows) * (in_cols >> 4)),
                        (((p.w_main.data.gpu_addr & 7ULL) == 0ULL) ? 1u : 0u) |
                        (((p.w_main.data.gpu_addr & 15ULL) == 0ULL) ? 2u : 0u) |
                        (((p.w_main.scales.gpu_addr & 1ULL) == 0ULL) ? 4u : 0u)
                    };
                    BufferView dqbufs[3] = {p.w_main.data, or_dummy(p.w_main.scales, dummy), w_dq};
                    s.dispatch_threadgroups(p_nax_dequant_nv_bf16_, ceil_div(dqp.nblk16, 512u), 1u, 1u,
                                            256u, 1u, 1u, dqbufs, 3u, &dqp, sizeof(dqp));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    uint32_t bm = 64u, bn = 64u, tg_x = 128u;
                    const MetalPipeline* dpipe = &p_nax_inproj_main_dq_bf_64x64_;
                    if (eff == Nvfp4DenseMode::DqBf128x64)       { bm = 128u; bn = 64u;  tg_x = 256u; dpipe = &p_nax_inproj_main_dq_bf_128x64_; }
                    else if (eff == Nvfp4DenseMode::DqBf64x128)  { bm = 64u;  bn = 128u; tg_x = 256u; dpipe = &p_nax_inproj_main_dq_bf_64x128_; }
                    else if (eff == Nvfp4DenseMode::DqBf128x128 || eff == Nvfp4DenseMode::SplitDqBf128x128) { bm = 128u; bn = 128u; tg_x = 256u; dpipe = &p_nax_inproj_main_dq_bf_128x128_; }
                    BufferView mbufs[12] = {
                        w_dq, or_dummy(p.w_main.amax, dummy),
                        p.x_q, xk, xv, dummy, dummy, dummy,
                        p.out_q, p.out_gate, p.out_k, p.out_v
                    };
                    NaxInProjParams np_dq_nv = np;
                    np_dq_nv.pad[1] = dense_swz_log_;
                    s.dispatch_threadgroups(*dpipe, 8192u / bn, ceil_div(p.num_rows, bm), 1u,
                                            tg_x, 1u, 1u, mbufs, 12u, &np_dq_nv, sizeof(np_dq_nv));
                    dispatch_split_aux_bf();
                    return;
                }
            }
            if ((in_cols & 31u) == 0u && is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv)) {
                BufferView mbufs[13] = {
                    p.w_main.data, or_dummy(p.w_main.scales, dummy), or_dummy(p.w_main.amax, dummy),
                    p.x_q, xk, xv, dummy, dummy, dummy,
                    p.out_q, p.out_gate, p.out_k, p.out_v
                };
                s.dispatch_threadgroups(p_nax_inproj_main_nv_pipe_bf_64x64k32_, 128u, ceil_div(p.num_rows, 64u), 1u,
                                        128u, 1u, 1u, mbufs, 13u, &np, sizeof(np));
                dispatch_split_aux_bf();
                return;
            }
        }

        BufferView bufs[10] = {
            p.w_main.data,
            is_nv ? or_dummy(p.w_main.scales, dummy) : dummy,
            is_nv ? or_dummy(p.w_main.amax, dummy) : or_dummy(p.w_main.scales, dummy),
            p.x_q, xk, xv, p.out_q, p.out_gate, p.out_k, p.out_v
        };
        const bool inp_a16 = is_aligned16(p.x_q) && is_aligned16(xk) && is_aligned16(xv) &&
                             is_aligned16(p.out_q) && is_aligned16(p.out_gate) && is_aligned16(p.out_k) && is_aligned16(p.out_v);
        const bool use_m32_inp = (r32_dense_mode_ != R32DenseMode::Legacy);
        if (inp_a16 && ((in_cols & 63u) == 0u) && (force_m64_bn32_inp || want_m64_bn32_inp)) {
            s.dispatch_threadgroups(is_nv ? p_nax_inproj_main_nv_m64_bn32_ : p_nax_inproj_main_fp8_m64_bn32_,
                                    256u, ceil_div(p.num_rows, 64u), 1u, 128u, 1u, 1u, bufs, 10u, &np, sizeof(np));
        } else if (inp_a16 && ((in_cols & 63u) == 0u) &&
            ((use_m32_inp && p.num_rows >= 17u && p.num_rows <= 32u) || r64_force_32)) {
            s.dispatch_threadgroups(is_nv ? p_nax_inproj_main_nv_m32_ : p_nax_inproj_main_fp8_m32_,
                                    256u, ceil_div(p.num_rows, 32u), 1u, 64u, 1u, 1u, bufs, 10u, &np, sizeof(np));
        } else if (inp_a16 && ((in_cols & 63u) == 0u) && p.num_rows <= (use_m32_inp ? 16u : 24u)) {
            s.dispatch_threadgroups(is_nv ? p_nax_inproj_main_nv_m16_ : p_nax_inproj_main_fp8_m16_,
                                    256u, ceil_div(p.num_rows, 16u), 1u,
                                    64u, 1u, 1u, bufs, 10u, &np, sizeof(np));
        } else {
            s.dispatch_threadgroups(is_nv ? p_nax_inproj_main_nv_ : p_nax_inproj_main_fp8_,
                                    128u, ceil_div(p.num_rows, 64u), 1u,
                                    128u, 1u, 1u, bufs, 10u, &np, sizeof(np));
        }
    } else {
        static const bool kV012ExactDenseLegacy = (std::getenv("DYNAMO_V012_DENSE_LEGACY") != nullptr);
        static const bool kV013DenseLegacy      = (std::getenv("DYNAMO_V013_DENSE_LEGACY") != nullptr);
        static const bool kV014DenseLegacyIp    = (std::getenv("DYNAMO_V014_DENSE_LEGACY") != nullptr);
        const bool leg_dense    = (exact_dense_mode_ == ExactDenseMode::Legacy);
        const bool v014_lut     = (exact_dense_mode_ == ExactDenseMode::V014Lut) ||
                                  (exact_dense_mode_ == ExactDenseMode::Auto && !kV012ExactDenseLegacy && !kV013DenseLegacy && !kV014DenseLegacyIp);
        const bool use_v013_ed  = (exact_dense_mode_ == ExactDenseMode::V013TgGate) || (exact_dense_mode_ == ExactDenseMode::V014Lut);
        const bool v013_auto_m1 = (exact_dense_mode_ == ExactDenseMode::Auto) && !kV012ExactDenseLegacy && !kV013DenseLegacy;
        const bool use_v012     = use_v013_ed ||
                                  (exact_dense_mode_ == ExactDenseMode::V012) ||
                                  (exact_dense_mode_ == ExactDenseMode::V012Tg64) ||
                                  (exact_dense_mode_ == ExactDenseMode::Auto && !kV012ExactDenseLegacy);
        const bool v012_alt    = (exact_dense_mode_ == ExactDenseMode::V012Tg64);
        const bool m1 = (p.num_rows == 1u);
        const bool m2 = (use_v012 && p.num_rows == 2u);
        const bool m4 = (!leg_dense && !m2 && p.num_rows >= 2u && p.num_rows <= 4u);
        const uint32_t mb = m1 ? 1u : (m2 ? 2u : (m4 ? 4u : 8u));

        const bool has_r    = p.w_r.data.valid();
        const bool has_sink = p.w_sink.data.valid();
        const bool has_kvt  = p.is_full_layer && p.w_kv_taps.data.valid();
        const bool aux_all_fp8 =
            (!has_r    || (p.w_r.quant_kind == QuantKind::FP8_PerRow && (p.w_r.rows == 0 || p.w_r.rows == kRDim) && (p.w_r.cols == 0 || p.w_r.cols == in_cols))) &&
            (!has_sink || (p.w_sink.quant_kind == QuantKind::FP8_PerRow && (p.w_sink.rows == 0 || p.w_sink.rows == kNumQHeads) && (p.w_sink.cols == 0 || p.w_sink.cols == in_cols))) &&
            (!has_kvt  || (p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow && (p.w_kv_taps.cols == 0 || p.w_kv_taps.cols == in_cols)));

        // v0.12.0: 1-dispatch fused split FP8 (`w_main + w_r + w_sink [+ w_kvt]`, 0-bit-diff vs R=1!)
        if (use_v012 && p.w_main.quant_kind == QuantKind::FP8_PerRow && aux_all_fp8 && (has_r || has_sink || has_kvt)) {
            struct { uint32_t num_rows, in_cols, total_out_rows, flags; } sp{};
            sp.num_rows       = p.num_rows;
            sp.in_cols        = in_cols;
            sp.total_out_rows = has_kvt ? 8664u : (has_sink ? 8600u : (has_r ? 8576u : kInProjMainRows));
            sp.flags          = (has_r ? 1u : 0u) | (has_sink ? 2u : 0u) | (has_kvt ? 4u : 0u)
                              | (is_aligned16(p.x_q) ? 8u : 0u) | (is_aligned16(xk) ? 16u : 0u) | (is_aligned16(xv) ? 32u : 0u)
                              | (is_aligned16(p.w_main.data) ? 64u : 0u)
                              | ((has_r && is_aligned16(p.w_r.data)) ? 128u : 0u)
                              | ((has_sink && is_aligned16(p.w_sink.data)) ? 256u : 0u)
                              | ((has_kvt && is_aligned16(p.w_kv_taps.data)) ? 512u : 0u)
                              | ((has_r && p.w_r.scales.size >= uint64_t(kRDim) * sizeof(float)) ? 1024u : 0u)
                              | ((has_sink && p.w_sink.scales.size >= uint64_t(kNumQHeads) * sizeof(float)) ? 2048u : 0u)
                              | ((has_kvt && p.w_kv_taps.scales.size >= 64ULL * sizeof(float)) ? 4096u : 0u)
                              | 8192u; // main_spr = true (matching legacy ink_inproj_main_fp8)
            BufferView bufs[19] = {
                p.w_main.data, or_dummy(p.w_main.scales, dummy),
                has_r ? p.w_r.data : dummy, has_r ? or_dummy(p.w_r.scales, dummy) : dummy,
                has_sink ? p.w_sink.data : dummy, has_sink ? or_dummy(p.w_sink.scales, dummy) : dummy,
                has_kvt ? p.w_kv_taps.data : dummy, has_kvt ? or_dummy(p.w_kv_taps.scales, dummy) : dummy,
                p.x_q, xk, xv,
                p.out_q, has_r ? p.out_r : dummy, p.out_gate, has_sink ? p.out_sink : dummy,
                p.out_k, p.out_v,
                has_kvt ? p.out_k_taps : dummy, has_kvt ? p.out_v_taps : dummy
            };
            if (!m1 || use_v013_ed) {
                // Paired ABBA winner: 1-dispatch P=2 @ 128T fused split FP8 (`w_main+w_r+w_sink[+w_kvt]`)!
                const MetalPipeline& pipe = m1 ? p_inproj_split_fp8_p2_v012_m1_
                                               : (m2 ? p_inproj_split_fp8_p2_v012_m2_
                                                     : (m4 ? p_inproj_split_fp8_p2_v012_m4_ : p_inproj_split_fp8_p2_v012_m8_));
                s.dispatch_threadgroups(pipe, ceil_div(sp.total_out_rows, 8u), ceil_div(p.num_rows, mb), 1u,
                                        128u, 1u, 1u, bufs, 19u, &sp, sizeof(sp));
                return;
            }
            s.dispatch_threadgroups(p_inproj_split_fp8_v012_m1_, ceil_div(sp.total_out_rows, 8u), ceil_div(p.num_rows, mb), 1u,
                                    128u, 1u, 1u, bufs, 19u, &sp, sizeof(sp));
            return;
        }

        InProjParams ip{};
        ip.num_rows       = p.num_rows;
        ip.in_cols        = in_cols;
        ip.total_out_rows = kInProjMainRows;
        ip.outer_denom    = (p.w_main.outer_denom > 0.0f) ? p.w_main.outer_denom : kNvfp4OuterDenom;
        ip.flags          = (is_aligned16(p.x_q) ? 2u : 0u)
                          | (is_aligned16(xk) ? 4u : 0u)
                          | (is_aligned16(xv) ? 8u : 0u)
                          | (is_aligned16(p.w_main.data) ? 16u : 0u)
                          | (amax_mode << 5);
        if (is_nvfp4(p.w_main.quant_kind)) {
            BufferView bufs[10] = {
                p.w_main.data, or_dummy(p.w_main.scales, dummy), or_dummy(p.w_main.amax, dummy),
                p.x_q, xk, xv, p.out_q, p.out_gate, p.out_k, p.out_v
            };
            if (use_v012 && (!m1 || use_v013_ed || v013_auto_m1)) {
                // Paired ABBA winner: P=2 @ 64T zero-barrier 1-step-prefetch (`1.048x-1.060x` at R=1, `1.08x-1.23x` at R=2..8!)
                const MetalPipeline& mp = v014_lut
                    ? (m1 ? p_inproj_main_nv_p2_v014_m1_
                          : (m2 ? p_inproj_main_nv_p2_v014_m2_
                                : (m4 ? p_inproj_main_nv_p2_v014_m4_ : p_inproj_main_nv_p2_v014_m8_)))
                    : (m1 ? p_inproj_main_nv_p2_v012_m1_
                          : (m2 ? p_inproj_main_nv_p2_v012_m2_
                                : (m4 ? p_inproj_main_nv_p2_v012_m4_ : p_inproj_main_nv_p2_v012_m8_)));
                s.dispatch_threadgroups(mp, ceil_div(kInProjMainRows, 16u), ceil_div(p.num_rows, mb), 1u,
                                        64u, 1u, 1u, bufs, 10u, &ip, sizeof(ip));
            } else {
                const bool use_p2 = (!m1 && !leg_dense);
                const MetalPipeline& mp = m1 ? p_inproj_main_nv_m1_
                                             : (leg_dense ? p_inproj_main_nv_m8_leg_ : (m4 ? p_inproj_main_nv_m4_ : p_inproj_main_nv_m8_));
                s.dispatch_threadgroups(mp, ceil_div(kInProjMainRows, use_p2 ? 32u : 16u), ceil_div(p.num_rows, mb), 1u,
                                        128u, 1u, 1u, bufs, 10u, &ip, sizeof(ip));
            }
        } else {
            BufferView bufs[9] = {
                p.w_main.data, or_dummy(p.w_main.scales, dummy),
                p.x_q, xk, xv, p.out_q, p.out_gate, p.out_k, p.out_v
            };
            if (use_v012 && !m1) {
                const uint32_t nsg = v012_alt ? 8u : 4u;
                const MetalPipeline& mp = m2 ? p_inproj_main_fp8_v012_m2_
                                             : (m4 ? p_inproj_main_fp8_v012_m4_ : p_inproj_main_fp8_v012_m8_);
                s.dispatch_threadgroups(mp, ceil_div(kInProjMainRows, nsg), ceil_div(p.num_rows, mb), 1u,
                                        nsg * 32u, 1u, 1u, bufs, 9u, &ip, sizeof(ip));
            } else {
                const MetalPipeline& mp = m1 ? p_inproj_main_fp8_m1_
                                             : (leg_dense ? p_inproj_main_fp8_m8_leg_
                                                          : (m4 ? p_inproj_main_fp8_m4_ : p_inproj_main_fp8_m8_));
                s.dispatch_threadgroups(mp, ceil_div(kInProjMainRows, 8u), ceil_div(p.num_rows, mb), 1u,
                                        128u, 1u, 1u, bufs, 9u, &ip, sizeof(ip));
            }
        }

        // v0.12.0: 1-dispatch fused aux FP8 (`w_r + w_sink [+ w_kvt]`, concurrent with NVFP4 `w_main`, 0-bit-diff!)
        const uint32_t n_aux = (has_r ? 1u : 0u) + (has_sink ? 1u : 0u) + (has_kvt ? 1u : 0u);
        if (use_v012 && aux_all_fp8 && n_aux >= 2u) {
            struct { uint32_t num_rows, in_cols, total_out_rows, flags; } ap{};
            ap.num_rows       = p.num_rows;
            ap.in_cols        = in_cols;
            ap.total_out_rows = has_kvt ? 472u : (has_sink ? 408u : 384u);
            ap.flags          = (has_r ? 1u : 0u) | (has_sink ? 2u : 0u) | (has_kvt ? 4u : 0u)
                              | (is_aligned16(p.x_q) ? 8u : 0u) | (is_aligned16(xk) ? 16u : 0u) | (is_aligned16(xv) ? 32u : 0u)
                              | ((has_r && is_aligned16(p.w_r.data)) ? 128u : 0u)
                              | ((has_sink && is_aligned16(p.w_sink.data)) ? 256u : 0u)
                              | ((has_kvt && is_aligned16(p.w_kv_taps.data)) ? 512u : 0u)
                              | ((has_r && p.w_r.scales.size >= uint64_t(kRDim) * sizeof(float)) ? 1024u : 0u)
                              | ((has_sink && p.w_sink.scales.size >= uint64_t(kNumQHeads) * sizeof(float)) ? 2048u : 0u)
                              | ((has_kvt && p.w_kv_taps.scales.size >= 64ULL * sizeof(float)) ? 4096u : 0u);
            BufferView abufs[13] = {
                has_r ? p.w_r.data : dummy, has_r ? or_dummy(p.w_r.scales, dummy) : dummy,
                has_sink ? p.w_sink.data : dummy, has_sink ? or_dummy(p.w_sink.scales, dummy) : dummy,
                has_kvt ? p.w_kv_taps.data : dummy, has_kvt ? or_dummy(p.w_kv_taps.scales, dummy) : dummy,
                p.x_q, xk, xv,
                has_r ? p.out_r : dummy, has_sink ? p.out_sink : dummy,
                has_kvt ? p.out_k_taps : dummy, has_kvt ? p.out_v_taps : dummy
            };
            const uint32_t nsg = m1 ? 4u : (v012_alt ? 8u : 4u);
            const uint32_t rows_tg = m1 ? (nsg * 2u) : nsg;
            const MetalPipeline& apipe = m1 ? p_inproj_aux_fp8_v012_m1_
                                            : (m2 ? p_inproj_aux_fp8_v012_m2_
                                                  : (m4 ? p_inproj_aux_fp8_v012_m4_ : p_inproj_aux_fp8_v012_m8_));
            s.dispatch_threadgroups(apipe, ceil_div(ap.total_out_rows, rows_tg), ceil_div(p.num_rows, mb), 1u,
                                    nsg * 32u, 1u, 1u, abufs, 13u, &ap, sizeof(ap));
            return;
        }
    }

    // `wr_du` [384, 2304] & `sink_proj` [24, 2304]
    if (p.w_r.data.valid()) {
        QuantWeightView wr = p.w_r;
        if (wr.rows == 0) wr.rows = kRDim;
        if (wr.cols == 0) wr.cols = in_cols;
        encode_dense_linear(s, wr, p.x_q, BufferView{}, p.out_r, p.num_rows, false, false, p.exact_rows);
    }
    if (p.w_sink.data.valid()) {
        QuantWeightView ws = p.w_sink;
        if (ws.rows == 0) ws.rows = kNumQHeads;
        if (ws.cols == 0) ws.cols = in_cols;
        encode_dense_linear(s, ws, p.x_q, BufferView{}, p.out_sink, p.num_rows, false, false, p.exact_rows);
    }
    if (p.is_full_layer && p.w_kv_taps.data.valid()) {
        const bool m1 = (p.num_rows == 1u);
        const uint32_t mb = m1 ? 1u : 8u;
        InProjParams tp{};
        tp.num_rows       = p.num_rows;
        tp.in_cols        = in_cols;
        tp.total_out_rows = 64u;
        tp.flags          = (is_aligned16(xk) ? 4u : 0u)
                          | (is_aligned16(xv) ? 8u : 0u)
                          | (is_aligned16(p.w_kv_taps.data) ? 16u : 0u);
        BufferView bufs[6] = {
            p.w_kv_taps.data, or_dummy(p.w_kv_taps.scales, dummy),
            xk, xv, p.out_k_taps, p.out_v_taps
        };
        const MetalPipeline* pipe = nullptr;
        if (p.w_kv_taps.quant_kind == QuantKind::P12_Lossless) {
            pipe = m1 ? &p_kv_taps_p12_m1_ : &p_kv_taps_p12_m8_;
        } else if (p.w_kv_taps.quant_kind == QuantKind::FP8_PerRow) {
            pipe = m1 ? &p_kv_taps_fp8_m1_ : &p_kv_taps_fp8_m8_;
        } else {
            pipe = m1 ? &p_kv_taps_bf16_m1_ : &p_kv_taps_bf16_m8_;
        }
        s.dispatch_threadgroups(*pipe, 8u, ceil_div(p.num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 6u, &tp, sizeof(tp));
    }
}

// ============================================================================
// 2. `encode_wo_proj` (`WoProjDispatch`)
// ============================================================================
void MoeDispatcher::encode_wo_proj(MetalCommandStream& s, const WoProjDispatch& p) {
    if (p.num_rows == 0) return;
    QuantWeightView wo = p.w_o;
    if (wo.rows == 0) wo.rows = kHiddenSize;
    if (wo.cols == 0) wo.cols = kQDim;
    encode_dense_linear(s, wo, p.attn_out, p.gate, p.out_proj,
                        p.num_rows, /*f32_out=*/false, p.fuse_gate, p.exact_rows);
}

// ============================================================================
// 3. `encode_moe` (`MoeExpertDispatch`: R=1 SIMT, R=2..16 Union, T>=16 NAX)
// ============================================================================
void MoeDispatcher::encode_moe(MetalCommandStream& s, const MoeExpertDispatch& p) {
    if (p.num_rows == 0) return;
    const BufferView dummy = dummy_buf_.view(0, 256);
    const bool is_mx = (p.w13.quant_kind == QuantKind::MXFP8_G32);
    const uint32_t H = kHiddenSize;
    const uint32_t I = kIntermediateSize;
    const uint32_t E = kNumExperts;
    const uint32_t K = kTopKExperts;
    static const bool kV015MoeLegacyCombine = (std::getenv("DYNAMO_V015_MOE_LEGACY") != nullptr);
    auto dispatch_combine = [&](const BufferView& ypair_v, const BufferView& inv_v) {
        const bool vec8 = ((H & 7u) == 0u) && is_aligned16(ypair_v) && is_aligned16(p.out_moe);
        MoeNaxParams cp{};
        cp.num_rows    = p.num_rows;
        cp.num_experts = E;
        cp.topk        = K;
        cp.hidden_size = H;
        cp.flags       = vec8 ? 4u : 0u;
        BufferView cb_bufs[4] = {ypair_v, p.expert_ids, p.out_moe, inv_v};
        const bool use_v015_cb = vec8 && (K == 8u) &&
                                 ((v015_combine_ov_ == 1) ||
                                  (v015_combine_ov_ < 0 && !kV015MoeLegacyCombine && p.num_rows >= 256u));
        if (use_v015_cb) {
            s.dispatch_threadgroups(p_moe_combine_prefill_v015_, p.num_rows, 1u, 1u,
                                    96u, 1u, 1u, cb_bufs, 4u, &cp, sizeof(cp));
        } else {
            const uint32_t cb_elems = vec8 ? (p.num_rows * (H >> 3)) : (p.num_rows * H);
            s.dispatch_threadgroups(p_moe_combine_prefill_, ceil_div(cb_elems, 256u), 1u, 1u,
                                    256u, 1u, 1u, cb_bufs, 4u, &cp, sizeof(cp));
        }
    };

    const uint64_t mid_bytes   = uint64_t(p.num_rows) * K * I * sizeof(uint16_t);
    const uint64_t ypair_bytes = uint64_t(p.num_rows) * K * H * sizeof(uint16_t);
    const bool has_ypair_space = (p.scratch_mid.size >= mid_bytes + ypair_bytes);
    const BufferView mid_view  = p.scratch_mid.slice(0, std::min(p.scratch_mid.size, mid_bytes));

    // EXL3 2.5 bpw single-codebook `mcg` MoE path (independent w13 / w2 bitwidths for L06 K2/K3!)
    if (is_exl3(p.w13.quant_kind)) {
        is_exl3_model_ = true;
        const bool w13_k3 = (p.w13.quant_kind == QuantKind::EXL3_MCG_K3);
        const bool w2_k3  = (p.w2.quant_kind  == QuantKind::EXL3_MCG_K3);

        // A. v0.8.0 Goldmine 1 Auto Schedule (M5 Max paired ABBA):
        //    - `exact_rows` or `R <= 9`: 8-SG `UnionOpt` (`0`-bit-diff vs `R=1`, `1.38x–1.56x` vs v0.7.0!).
        //    - `!exact_rows && R >= kExl3NaxMinR` (default `10`): `M64fHybR4` (`0x1B60` half2 FMA `REG_CUT=4`
        //      + fast-math DB NAX `BM=64` + `exl3_had128_in_dual_fast`, `1.50x–1.80x` vs v0.7.0!).
        static const bool kLegacyExl3Hyb = (std::getenv("DYNAMO_EXL3_LEGACY_HYB") != nullptr);
        static const uint32_t kExl3NaxMinR = []() -> uint32_t {
            if (const char* s = std::getenv("DYNAMO_EXL3_NAX_MIN_R")) return uint32_t(std::strtoul(s, nullptr, 10));
            return kLegacyExl3Hyb ? 25u : 10u;
        }();
        static const bool kV013Exl3Legacy = (std::getenv("DYNAMO_V013_EXL3_LEGACY") != nullptr);
        static const bool kV014Exl3Legacy = (std::getenv("DYNAMO_V014_EXL3_LEGACY") != nullptr);
        static const bool kV015Exl3Legacy = (std::getenv("DYNAMO_V015_EXL3_LEGACY") != nullptr);
        static const bool kV016Exl3Legacy = (std::getenv("DYNAMO_V016_EXL3_LEGACY") != nullptr);
        const bool is_exl3_v015_force = (exl3_batch_mode_ == Exl3BatchMode::V015Sb4M64R2);
        const bool is_exl3_v014_force = (exl3_batch_mode_ == Exl3BatchMode::V014Bn64M32);
        const bool is_exl3_v013_force = (exl3_batch_mode_ == Exl3BatchMode::V013Bn64x2R3G8);
        const bool exl3_legacy_req   = kLegacyExl3Hyb || (exl3_batch_mode_ == Exl3BatchMode::Legacy);
        const bool is_exl3_hyb_force =
            (is_exl3_v015_force ||
             is_exl3_v014_force ||
             is_exl3_v013_force ||
             exl3_batch_mode_ == Exl3BatchMode::M64fHybR4 ||
             exl3_batch_mode_ == Exl3BatchMode::M64fPure ||
             exl3_batch_mode_ == Exl3BatchMode::M64fHybFusedR4 ||
             exl3_batch_mode_ == Exl3BatchMode::M64fHybFusedR3 ||
             exl3_batch_mode_ == Exl3BatchMode::M64fPureFused);
        const bool is_r64_exl3       = (p.num_rows >= 33u && p.num_rows <= 64u);
        const bool exl3_r64_union64  = is_r64_exl3 && !is_exl3_hyb_force &&
            ((r64_moe_mode_ == R64MoeMode::Auto && p.num_rows < kExl3NaxMinR) ||
             r64_moe_mode_ == R64MoeMode::Union64R4 ||
             r64_moe_mode_ == R64MoeMode::Union64R8 ||
             r64_moe_mode_ == R64MoeMode::Union64W4 ||
             r64_moe_mode_ == R64MoeMode::Union64W8);
        const bool is_exl3_union_force =
            (exl3_batch_mode_ == Exl3BatchMode::UnionOpt ||
             exl3_batch_mode_ == Exl3BatchMode::UnionPrep145 ||
             exl3_batch_mode_ == Exl3BatchMode::UnionFhadOff ||
             exl3_batch_mode_ == Exl3BatchMode::V013UnionInd98);
        const bool exl3_r_auto_nax   = (p.num_rows >= kExl3NaxMinR && p.num_rows <= 32u &&
                                        r32_moe_mode_ == R32MoeMode::Auto &&
                                        !is_exl3_union_force &&
                                        !(exl3_batch_mode_ == Exl3BatchMode::Legacy && p.num_rows < 25u));
        const bool exl3_use_nax = !p.exact_rows &&
            (is_exl3_hyb_force ||
             (!is_exl3_union_force &&
              ((p.num_rows >= 33u && !exl3_r64_union64) ||
               exl3_r_auto_nax ||
               (r32_moe_mode_ == R32MoeMode::NaxM32 && p.num_rows >= 17u))));
        if (exl3_use_nax && has_ypair_space && is_aligned16(mid_view)) {
            const uint32_t P = p.num_rows * K;
            const uint64_t pairs_bytes = ((uint64_t(P) * sizeof(int32_t)) + 15ULL) & ~15ULL;
            const uint64_t meta_bytes  = uint64_t(E + 1u) * sizeof(int32_t) * 2ULL;
            const uint64_t need_grp    = 2ULL * pairs_bytes + meta_bytes;
            const BufferView grp_pool  = (p.scratch_union.size >= need_grp)
                                       ? p.scratch_union
                                       : moe_aux_buf_.view(655360ULL, 1441792ULL);
            BufferView ypair_v = p.scratch_mid.slice(mid_bytes, ypair_bytes);
            BufferView x_rot_v{};
            if (grp_pool.size >= need_grp && is_aligned16(ypair_v) &&
                alloc_nax_scratch(s, 2ULL * uint64_t(p.num_rows) * H * sizeof(uint16_t), 0ULL, &x_rot_v, nullptr)) {
                BufferView pairs_v = grp_pool.slice(0, uint64_t(P) * sizeof(int32_t));
                BufferView inv_v   = grp_pool.slice(pairs_bytes, uint64_t(P) * sizeof(int32_t));
                BufferView off_v   = grp_pool.slice(2ULL * pairs_bytes, uint64_t(E + 1u) * sizeof(int32_t));
                BufferView tiles_v = grp_pool.slice(2ULL * pairs_bytes + uint64_t(E + 1u) * sizeof(int32_t),
                                                    uint64_t(E + 1u) * sizeof(int32_t));

                static const int kExl3M64 = []() {
                    if (const char* s = std::getenv("DYNAMO_EXL3_M64")) return std::atoi(s);
                    return 1; // 1=BM64/128 fast NAX, 0=BM32
                }();
                static const bool kV011Exl3PrefillLegacy = (std::getenv("DYNAMO_V011_EXL3_PREFILL_LEGACY") != nullptr);
                static const bool kV012Exl3Legacy        = (std::getenv("DYNAMO_V012_EXL3_LEGACY") != nullptr);
                static const uint32_t kExl3M128MinT = []() -> uint32_t {
                    if (const char* s = std::getenv("DYNAMO_EXL3_M128_MIN_T")) return uint32_t(std::strtoul(s, nullptr, 10));
                    return kV012Exl3Legacy ? 1024u : 256u;
                }();
                static const uint32_t kExl3GxSwz = []() -> uint32_t {
                    if (const char* s = std::getenv("DYNAMO_EXL3_GX")) return uint32_t(std::strtoul(s, nullptr, 10));
                    return 32u;
                }();
                const bool can_fast_exl3 = ((H & 31u) == 0u) && ((I & 31u) == 0u) && is_aligned16(x_rot_v);
                const bool can_m128_exl3 = can_fast_exl3 && ((H & 127u) == 0u) && ((I & 127u) == 0u) && (H >= I);
                Exl3PrefillMode em = exl3_prefill_mode_;
                if (em == Exl3PrefillMode::Auto && !is_exl3_hyb_force) {
                    if (is_r64_exl3 && r64_moe_mode_ == R64MoeMode::NaxM64) {
                        em = Exl3PrefillMode::M64Fast;
                    } else if (!(is_r64_exl3 && r64_moe_mode_ == R64MoeMode::NaxM32) &&
                               (kExl3M64 != 0) && !kV011Exl3PrefillLegacy &&
                               (p.num_rows >= kExl3M128MinT) && can_m128_exl3) {
                        if (!kV012Exl3Legacy) {
                            if (!kV013Exl3Legacy && p.num_rows >= 2000u)
                                em = !kV014Exl3Legacy ? Exl3PrefillMode::V014M128N64Fc : Exl3PrefillMode::M128N64OvlGx8;
                            else if (p.num_rows >= 3072u) em = Exl3PrefillMode::M128Fused;
                            else if (p.num_rows >= 2000u) em = Exl3PrefillMode::M128N64Ovl;
                            else                          em = Exl3PrefillMode::M128N64FusedP;
                        } else {
                            em = Exl3PrefillMode::M128N64K64;
                        }
                    } else if (!(is_r64_exl3 && r64_moe_mode_ == R64MoeMode::NaxM32) &&
                               (kExl3M64 != 0) && (p.num_rows >= 256u) && can_fast_exl3) {
                        em = Exl3PrefillMode::M64Fast;
                    }
                }
                const bool exl3_auto_hyb = can_fast_exl3 && !exl3_legacy_req &&
                    exl3_batch_mode_ == Exl3BatchMode::Auto &&
                    exl3_prefill_mode_ == Exl3PrefillMode::Auto &&
                    !(is_r64_exl3 && r64_moe_mode_ == R64MoeMode::NaxM32) &&
                    !(p.num_rows <= 32u && r32_moe_mode_ == R32MoeMode::NaxM32) &&
                    p.num_rows < 256u;
                // v0.16.0: extend 4 KiB SB `V015Sb4M64R2` to `R=45..64` on K2/K2 (+2.7-4.8% paired ABBA vs v0.13 DB8!)
                const uint32_t v015_sb4_max_r = (!kV016Exl3Legacy && !w13_k3 && !w2_k3) ? 64u : 44u;
                const bool use_v015_sb4 = can_fast_exl3 && ((H & 127u) == 0u) && ((I & 127u) == 0u) &&
                    (is_exl3_v015_force ||
                     (exl3_auto_hyb && !kV012Exl3Legacy && !kV013Exl3Legacy && !kV014Exl3Legacy && !kV015Exl3Legacy &&
                      p.num_rows >= 10u && p.num_rows <= v015_sb4_max_r));
                const bool use_v014_m32 = can_fast_exl3 && ((H & 127u) == 0u) && ((I & 127u) == 0u) &&
                    !use_v015_sb4 &&
                    (is_exl3_v014_force ||
                     (exl3_auto_hyb && !kV012Exl3Legacy && !kV013Exl3Legacy && !kV014Exl3Legacy &&
                      p.num_rows >= 10u && p.num_rows <= 34u));
                const bool use_v013_batch = can_fast_exl3 && ((H & 127u) == 0u) && ((I & 127u) == 0u) &&
                    !use_v015_sb4 && !use_v014_m32 &&
                    (is_exl3_v013_force ||
                     (exl3_auto_hyb && !kV012Exl3Legacy && !kV013Exl3Legacy));
                const bool use_m64fhyb_f_r3 = can_fast_exl3 && !use_v015_sb4 && !use_v014_m32 && !use_v013_batch &&
                    (exl3_batch_mode_ == Exl3BatchMode::M64fHybFusedR3 ||
                     (exl3_auto_hyb && !kV012Exl3Legacy && ((H & 127u) == 0u) && p.num_rows <= 24u));
                const bool use_m64fhyb_f_r4 = can_fast_exl3 && !use_v015_sb4 && !use_v014_m32 && !use_v013_batch && !use_m64fhyb_f_r3 &&
                    (exl3_batch_mode_ == Exl3BatchMode::M64fHybFusedR4 ||
                     (exl3_auto_hyb && !kV012Exl3Legacy && ((H & 127u) == 0u) && p.num_rows >= 25u));
                const bool use_m64f_pure_f  = can_fast_exl3 && !use_v015_sb4 && !use_v014_m32 && !use_v013_batch && (exl3_batch_mode_ == Exl3BatchMode::M64fPureFused);
                const bool use_m64f_f_any   = use_v015_sb4 || use_v014_m32 || use_v013_batch || use_m64fhyb_f_r4 || use_m64fhyb_f_r3 || use_m64f_pure_f;
                const bool use_m64fhyb = can_fast_exl3 && !use_m64f_f_any &&
                    ((exl3_batch_mode_ == Exl3BatchMode::M64fHybR4) || exl3_auto_hyb);
                const bool v014_m128_ctr_fit = (uint64_t(std::min(P, ceil_div(P, 128u) + E)) * (I / 128u) <= 24576ULL);
                const bool use_v014_m128_fc = !use_m64fhyb && !use_m64f_f_any && can_m128_exl3 && v014_m128_ctr_fit &&
                                              (em == Exl3PrefillMode::V014M128N64Fc);
                const bool use_m128_fused = !use_m64fhyb && !use_m64f_f_any && !use_v014_m128_fc && can_m128_exl3 &&
                                            (em == Exl3PrefillMode::M128Fused);
                const bool use_m128n64_ovl = !use_m64fhyb && !use_m64f_f_any && !use_v014_m128_fc && !use_m128_fused && can_m128_exl3 &&
                                             (em == Exl3PrefillMode::M128N64Ovl || em == Exl3PrefillMode::M128N64OvlGx8 ||
                                              em == Exl3PrefillMode::V014M128N64Fc);
                const bool use_m128n64_fp  = !use_m64fhyb && !use_m64f_f_any && !use_v014_m128_fc && !use_m128_fused && !use_m128n64_ovl &&
                                             can_m128_exl3 && (em == Exl3PrefillMode::M128N64FusedP);
                const bool use_m128n64k64  = !use_m64fhyb && !use_m64f_f_any && !use_v014_m128_fc && !use_m128_fused && can_m128_exl3 &&
                                             (em == Exl3PrefillMode::M128N64K64 || use_m128n64_fp || use_m128n64_ovl);
                const bool use_m64f    = !use_m64fhyb && !use_m64f_f_any && !use_v014_m128_fc && !use_m128_fused && !use_m128n64k64 &&
                                         can_fast_exl3 &&
                                         (em == Exl3PrefillMode::M64Fast || exl3_batch_mode_ == Exl3BatchMode::M64fPure);
                const bool use_m64     = !use_m64fhyb && !use_m64f_f_any && !use_v014_m128_fc && !use_m128_fused && !use_m128n64k64 &&
                                         !use_m64f && can_fast_exl3 &&
                                         (em == Exl3PrefillMode::M64);
                const bool use_m128_any = use_v014_m128_fc || use_m128_fused || use_m128n64k64;
                const uint32_t tile_m  = use_m128_any ? 128u
                                       : (use_v014_m32 ? 32u
                                          : ((use_m64fhyb || use_m64f_f_any || use_m64f || use_m64) ? 64u : 32u));
                const uint32_t gx_swz_def = (use_v015_sb4 || use_v014_m32 || use_v013_batch || use_v014_m128_fc ||
                                             em == Exl3PrefillMode::M128N64OvlGx8 ||
                                             em == Exl3PrefillMode::V014M128N64Fc) ? 8u
                                          : ((use_m128_any || use_m64fhyb || use_m64f_f_any || use_m64f || use_m64) ? kExl3GxSwz : 0u);
                const uint32_t gx_swz     = (exl3_gx_ov_ != 0xFFFFFFFFu) ? exl3_gx_ov_ : gx_swz_def;
                const uint32_t ex_gx_gu = (use_v015_sb4 || use_v014_m32 || use_v013_batch) ? ((I / 64u) * 2u)
                                        : ((use_m128n64k64 || use_v014_m128_fc) ? (I / 64u) : (I / 128u));
                const uint32_t ex_gx_dn = (use_m128_any || use_v015_sb4 || use_v014_m32 || use_v013_batch) ? (H / 64u) : (H / 128u);
                const uint32_t max_tiles = std::min(P, ceil_div(P, tile_m) + E);
                const bool ring_fit      = (max_tiles <= 508u);
                const uint32_t nslot     = ring_fit ? ((aux_ring_idx_++) & 3u) : 0u;
                const uint64_t tbase     = 49152ULL + uint64_t(nslot) * 4096ULL;
                const uint32_t tcap      = ring_fit ? 508u : 2044u;
                BufferView nax_ind       = moe_aux_buf_.view(tbase, 32ULL);
                BufferView tile_map      = moe_aux_buf_.view(tbase + 32ULL, uint64_t(tcap) * 8ULL);

                const bool exl3_lpt = (moe_lpt_ov_ >= 0) ? (moe_lpt_ov_ != 0)
                                    : (use_v015_sb4 || use_v014_m32 || use_v013_batch || use_v014_m128_fc);
                const uint32_t exl3_rc_lpt = use_v015_sb4 ? 2u : (use_v014_m32 ? 3u : 4u);
                const bool use_fused_prep = (use_v014_m128_fc || use_m128_fused || use_m128n64_fp || use_m128n64_ovl || use_m64f_f_any) && ((H & 127u) == 0u);
                if (use_fused_prep) {
                    Exl3PrepGroupHadParams pgp{p.num_rows, E, K, tile_m, ex_gx_gu, ex_gx_dn, tcap, gx_swz, H,
                                               {exl3_lpt ? 1u : 0u, exl3_rc_lpt, 0u}};
                    BufferView pbufs[10] = {p.expert_ids, pairs_v, off_v, tiles_v, tile_map, nax_ind, inv_v,
                                            p.mlp_in, p.w13.amax, x_rot_v};
                    const uint32_t prep_tgs = 1u + (H / 128u) * ceil_div(p.num_rows, 8u);
                    s.dispatch_threadgroups(p_exl3_prep_group_had128_fast_, prep_tgs, 1u, 1u,
                                            256u, 1u, 1u, pbufs, 10u, &pgp, sizeof(pgp));
                } else {
                    MoeGroupParams gp{p.num_rows, E, K, tile_m, ex_gx_gu, ex_gx_dn, tcap, gx_swz};
                    BufferView gbufs[7] = {p.expert_ids, pairs_v, off_v, tiles_v, tile_map, nax_ind, inv_v};
                    s.dispatch_threadgroups(p_moe_group_pairs_, 1u, 1u, 1u, 256u, 1u, 1u, gbufs, 7u, &gp, sizeof(gp));

                    Exl3HadInParams hp{p.num_rows, H, {0u, 0u}};
                    BufferView hbufs[3] = {p.mlp_in, p.w13.amax, x_rot_v};
                    if (use_m64fhyb || (em != Exl3PrefillMode::M64 && p.num_rows >= 8u)) {
                        s.dispatch_threadgroups(p_exl3_had128_in_dual_fast_, H / 128u, ceil_div(p.num_rows, 8u), 1u,
                                                256u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
                    } else {
                        s.dispatch_threadgroups(p_exl3_had128_in_dual_, H / 128u, p.num_rows, 2u,
                                                32u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
                    }
                }
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                Exl3NaxParams np{p.num_rows, E, K, H, I, tcap, kMlpGateSoftcap, kMlpUpSoftcap, gx_swz, {0u, 0u, 0u}};
                if (use_v014_m128_fc) {
                    const uint32_t cslot = (aux_ring_idx_++) & 3u;
                    BufferView gu_ctr    = moe_aux_buf_.view(4718592ULL + uint64_t(cslot) * 98304ULL, 98304ULL);
                    BufferView gu_bufs[12] = {
                        x_rot_v, pairs_v, off_v, tiles_v,
                        p.w13.data, p.w13.scales, p.w2.amax,
                        p.expert_wts, ypair_v, mid_view, tile_map, gu_ctr
                    };
                    s.dispatch_threadgroups_indirect(w13_k3 ? p_exl3_gu_k3_v014_m128_fc_ : p_exl3_gu_k2_v014_m128_fc_,
                                                     nax_ind.gpu_addr, 256u, 1u, 1u, gu_bufs, 12u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView dn_bufs[6] = {
                        mid_view, off_v, tiles_v, p.w2.data, ypair_v, tile_map
                    };
                    s.dispatch_threadgroups_indirect(w2_k3 ? p_exl3_nax_dn_k3_m128n64_ovl_ : p_exl3_nax_dn_k2_m128n64_ovl_,
                                                     nax_ind.gpu_addr + 16ULL, 256u, 1u, 1u, dn_bufs, 6u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView cb_bufs[5] = {
                        ypair_v, p.expert_ids, inv_v, p.w2.scales, p.out_moe
                    };
                    s.dispatch_threadgroups(p_exl3_combine_had128_, H / 128u, ceil_div(p.num_rows, 8u), 1u,
                                            256u, 1u, 1u, cb_bufs, 5u, &np, sizeof(np));
                    return;
                }
                if (use_m128_fused) {
                    BufferView gu_bufs[11] = {
                        x_rot_v, pairs_v, off_v, tiles_v,
                        p.w13.data, p.w13.scales, p.w2.amax,
                        p.expert_wts, ypair_v, mid_view, tile_map
                    };
                    s.dispatch_threadgroups_indirect(w13_k3 ? p_exl3_nax_gu_k3_m128_fused_ : p_exl3_nax_gu_k2_m128_fused_,
                                                     nax_ind.gpu_addr, 256u, 1u, 1u, gu_bufs, 11u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView dn_bufs[6] = {
                        mid_view, off_v, tiles_v, p.w2.data, ypair_v, tile_map
                    };
                    s.dispatch_threadgroups_indirect(w2_k3 ? p_exl3_nax_dn_k3_m128n64_ovl_ : p_exl3_nax_dn_k2_m128n64_ovl_,
                                                     nax_ind.gpu_addr + 16ULL, 256u, 1u, 1u, dn_bufs, 6u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView cb_bufs[5] = {
                        ypair_v, p.expert_ids, inv_v, p.w2.scales, p.out_moe
                    };
                    s.dispatch_threadgroups(p_exl3_combine_had128_, H / 128u, ceil_div(p.num_rows, 8u), 1u,
                                            256u, 1u, 1u, cb_bufs, 5u, &np, sizeof(np));
                    return;
                }
                if (use_m128n64k64) {
                    BufferView gu_bufs[8] = {
                        x_rot_v, pairs_v, off_v, tiles_v,
                        p.w13.data, ypair_v, mid_view, tile_map
                    };
                    const MetalPipeline& gu128 = use_m128n64_ovl
                        ? (w13_k3 ? p_exl3_nax_gu_k3_m128n64_ovl_ : p_exl3_nax_gu_k2_m128n64_ovl_)
                        : (w13_k3 ? p_exl3_nax_gu_k3_m128n64k64_  : p_exl3_nax_gu_k2_m128n64k64_);
                    s.dispatch_threadgroups_indirect(gu128,
                                                     nax_ind.gpu_addr, 256u, 1u, 1u, gu_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView ep_bufs[8] = {
                        ypair_v, mid_view, pairs_v, off_v,
                        p.expert_ids, p.expert_wts, p.w13.scales, p.w2.amax
                    };
                    s.dispatch_threadgroups(p_exl3_gu_had128_situ_, I / 128u, ceil_div(P, 8u), 1u,
                                            256u, 1u, 1u, ep_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView dn_bufs[6] = {
                        mid_view, off_v, tiles_v, p.w2.data, ypair_v, tile_map
                    };
                    const MetalPipeline& dn128 = use_m128n64_ovl
                        ? (w2_k3 ? p_exl3_nax_dn_k3_m128n64_ovl_ : p_exl3_nax_dn_k2_m128n64_ovl_)
                        : (w2_k3 ? p_exl3_nax_dn_k3_m128n64k64_  : p_exl3_nax_dn_k2_m128n64k64_);
                    s.dispatch_threadgroups_indirect(dn128,
                                                     nax_ind.gpu_addr + 16ULL, 256u, 1u, 1u, dn_bufs, 6u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView cb_bufs[5] = {
                        ypair_v, p.expert_ids, inv_v, p.w2.scales, p.out_moe
                    };
                    s.dispatch_threadgroups(p_exl3_combine_had128_, H / 128u, ceil_div(p.num_rows, 8u), 1u,
                                            256u, 1u, 1u, cb_bufs, 5u, &np, sizeof(np));
                    return;
                }
                if (use_v015_sb4) {
                    const MetalPipeline& gu_p = w13_k3 ? p_exl3_gu_k3_v015_sb4_m64_r2_ : p_exl3_gu_k2_v015_sb4_m64_r2_;
                    BufferView gu_bufs[8] = {x_rot_v, pairs_v, off_v, tiles_v, p.w13.data, ypair_v, mid_view, tile_map};
                    s.dispatch_threadgroups_indirect(gu_p, nax_ind.gpu_addr, 128u, 1u, 1u, gu_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView ep_bufs[8] = {ypair_v, mid_view, pairs_v, off_v, p.expert_ids, p.expert_wts, p.w13.scales, p.w2.amax};
                    s.dispatch_threadgroups(p_exl3_gu_had128_situ_, I / 128u, ceil_div(P, 8u), 1u, 256u, 1u, 1u, ep_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    const MetalPipeline& dn_p = w2_k3 ? p_exl3_dn_k3_v015_sb4_m64_r2_ : p_exl3_dn_k2_v015_sb4_m64_r2_;
                    BufferView dn_bufs[6] = {mid_view, off_v, tiles_v, p.w2.data, ypair_v, tile_map};
                    s.dispatch_threadgroups_indirect(dn_p, nax_ind.gpu_addr + 16ULL, 128u, 1u, 1u, dn_bufs, 6u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView cb_bufs[5] = {ypair_v, p.expert_ids, inv_v, p.w2.scales, p.out_moe};
                    s.dispatch_threadgroups(p_exl3_combine_had128_, H / 128u, ceil_div(p.num_rows, 8u), 1u, 256u, 1u, 1u, cb_bufs, 5u, &np, sizeof(np));
                    return;
                }
                if (use_v014_m32) {
                    const MetalPipeline& gu_p = w13_k3 ? p_exl3_gu_k3_v014_m32_r3_ : p_exl3_gu_k2_v014_m32_r3_;
                    BufferView gu_bufs[8] = {
                        x_rot_v, pairs_v, off_v, tiles_v,
                        p.w13.data, ypair_v, mid_view, tile_map
                    };
                    s.dispatch_threadgroups_indirect(gu_p, nax_ind.gpu_addr, 128u, 1u, 1u,
                                                     gu_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView ep_bufs[8] = {
                        ypair_v, mid_view, pairs_v, off_v,
                        p.expert_ids, p.expert_wts, p.w13.scales, p.w2.amax
                    };
                    s.dispatch_threadgroups(p_exl3_gu_had128_situ_, I / 128u, ceil_div(P, 8u), 1u,
                                            256u, 1u, 1u, ep_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    const MetalPipeline& dn_p = w2_k3 ? p_exl3_dn_k3_v014_m32_r3_ : p_exl3_dn_k2_v014_m32_r3_;
                    BufferView dn_bufs[6] = {
                        mid_view, off_v, tiles_v, p.w2.data, ypair_v, tile_map
                    };
                    s.dispatch_threadgroups_indirect(dn_p, nax_ind.gpu_addr + 16ULL, 128u, 1u, 1u,
                                                     dn_bufs, 6u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView cb_bufs[5] = {
                        ypair_v, p.expert_ids, inv_v, p.w2.scales, p.out_moe
                    };
                    s.dispatch_threadgroups(p_exl3_combine_had128_, H / 128u, ceil_div(p.num_rows, 8u), 1u,
                                            256u, 1u, 1u, cb_bufs, 5u, &np, sizeof(np));
                    return;
                }
                if (use_v013_batch) {
                    const MetalPipeline& gu_p = w13_k3 ? p_exl3_gu_k3_v013_bn64p_r3_ : p_exl3_gu_k2_v013_bn64p_r3_;
                    BufferView gu_bufs[8] = {
                        x_rot_v, pairs_v, off_v, tiles_v,
                        p.w13.data, ypair_v, mid_view, tile_map
                    };
                    s.dispatch_threadgroups_indirect(gu_p, nax_ind.gpu_addr, 128u, 1u, 1u,
                                                     gu_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView ep_bufs[8] = {
                        ypair_v, mid_view, pairs_v, off_v,
                        p.expert_ids, p.expert_wts, p.w13.scales, p.w2.amax
                    };
                    s.dispatch_threadgroups(p_exl3_gu_had128_situ_, I / 128u, ceil_div(P, 8u), 1u,
                                            256u, 1u, 1u, ep_bufs, 8u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    const MetalPipeline& dn_p = w2_k3 ? p_exl3_dn_k3_v013_bn64m64_r3_ : p_exl3_dn_k2_v013_bn64m64_r3_;
                    BufferView dn_bufs[6] = {
                        mid_view, off_v, tiles_v, p.w2.data, ypair_v, tile_map
                    };
                    s.dispatch_threadgroups_indirect(dn_p, nax_ind.gpu_addr + 16ULL, 128u, 1u, 1u,
                                                     dn_bufs, 6u, &np, sizeof(np));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    BufferView cb_bufs[5] = {
                        ypair_v, p.expert_ids, inv_v, p.w2.scales, p.out_moe
                    };
                    s.dispatch_threadgroups(p_exl3_combine_had128_, H / 128u, ceil_div(p.num_rows, 8u), 1u,
                                            256u, 1u, 1u, cb_bufs, 5u, &np, sizeof(np));
                    return;
                }
                BufferView gu_bufs[10] = {
                    x_rot_v, pairs_v, off_v, tiles_v,
                    p.w13.data, p.w13.scales, p.w2.amax,
                    p.expert_wts, mid_view, tile_map
                };
                const MetalPipeline& gu_p = (use_m64fhyb || use_m64fhyb_f_r4) ? (w13_k3 ? p_exl3_nax_gu_k3_m64fhr4_ : p_exl3_nax_gu_k2_m64fhr4_)
                                          : use_m64fhyb_f_r3                  ? (w13_k3 ? p_exl3_nax_gu_k3_m64fhr3_ : p_exl3_nax_gu_k2_m64fhr3_)
                                          : (use_m64f || use_m64f_pure_f)     ? (w13_k3 ? p_exl3_nax_gu_k3_m64f_    : p_exl3_nax_gu_k2_m64f_)
                                          : use_m64                           ? (w13_k3 ? p_exl3_nax_gu_k3_m64_     : p_exl3_nax_gu_k2_m64_)
                                                                              : (w13_k3 ? p_exl3_nax_gu_k3_         : p_exl3_nax_gu_k2_);
                s.dispatch_threadgroups_indirect(gu_p,
                                                 nax_ind.gpu_addr, 256u, 1u, 1u,
                                                 gu_bufs, 10u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                const MetalPipeline& dn_p = (use_m64fhyb || use_m64fhyb_f_r4) ? (w2_k3  ? p_exl3_nax_dn_k3_m64fhr4_ : p_exl3_nax_dn_k2_m64fhr4_)
                                          : use_m64fhyb_f_r3                  ? (w2_k3  ? p_exl3_nax_dn_k3_m64fhr3_ : p_exl3_nax_dn_k2_m64fhr3_)
                                          : (use_m64f || use_m64f_pure_f)     ? (w2_k3  ? p_exl3_nax_dn_k3_m64f_    : p_exl3_nax_dn_k2_m64f_)
                                          : use_m64                           ? (w2_k3  ? p_exl3_nax_dn_k3_m64_     : p_exl3_nax_dn_k2_m64_)
                                                                              : (w2_k3  ? p_exl3_nax_dn_k3_         : p_exl3_nax_dn_k2_);
                BufferView dn_bufs[7] = {
                    mid_view, off_v, tiles_v,
                    p.w2.data, p.w2.scales, ypair_v, tile_map
                };
                s.dispatch_threadgroups_indirect(dn_p,
                                                 nax_ind.gpu_addr + 16ULL, 256u, 1u, 1u,
                                                 dn_bufs, 7u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                dispatch_combine(ypair_v, inv_v);
                return;
            }
        }

        // B. 1-Row Plain Decode (`R == 1`, fused last-TG combine, 0-bit-diff!):
        static const bool kExl3FusedHadEnv = []() -> bool {
            if (std::getenv("DYNAMO_V010_EXL3_HAD_LEGACY") != nullptr) return false;
            if (const char* s = std::getenv("DYNAMO_EXL3_FUSED_HAD")) return std::atoi(s) != 0;
            return true;
        }();
        const bool exl3_v010_en =
            ((H & 127u) == 0u) &&
            ((exl3_batch_mode_ == Exl3BatchMode::UnionPrep145) ||
             (kExl3FusedHadEnv &&
              exl3_batch_mode_ != Exl3BatchMode::UnionFhadOff &&
              exl3_batch_mode_ != Exl3BatchMode::Legacy));
        if (p.num_rows == 1u) {
            Exl3SimtParams ep{};
            ep.num_rows    = 1u;
            ep.num_experts = E;
            ep.topk        = K;
            ep.hidden_size = H;
            ep.inter_size  = I;
            ep.gate_cap    = kMlpGateSoftcap;
            ep.up_cap      = kMlpUpSoftcap;
            if (exl3_v010_en && H <= 2304u) {
                BufferView gu_bufs[8] = {
                    p.mlp_in, p.w13.amax, p.expert_ids, p.expert_wts,
                    p.w13.data, p.w13.scales, p.w2.amax, mid_view
                };
                s.dispatch_threadgroups(w13_k3 ? p_exl3_w13_r1_k3_fhad_ : p_exl3_w13_r1_k2_fhad_,
                                        K, I / 128u, 1u, 512u, 1u, 1u, gu_bufs, 8u, &ep, sizeof(ep));
            } else {
                BufferView x_rot_v{};
                if (!alloc_nax_scratch(s, 2ULL * H * sizeof(uint16_t), 0ULL, &x_rot_v, nullptr)) return;
                Exl3HadInParams hp{1u, H, {0u, 0u}};
                BufferView hbufs[3] = {p.mlp_in, p.w13.amax, x_rot_v};
                s.dispatch_threadgroups(p_exl3_had128_in_dual_, H / 128u, 1u, 2u,
                                        32u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                BufferView gu_bufs[7] = {
                    x_rot_v, p.expert_ids, p.expert_wts,
                    p.w13.data, p.w13.scales, p.w2.amax, mid_view
                };
                s.dispatch_threadgroups(w13_k3 ? p_exl3_w13_r1_k3_ : p_exl3_w13_r1_k2_,
                                        K, I / 128u, 1u, 512u, 1u, 1u, gu_bufs, 7u, &ep, sizeof(ep));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const uint32_t r1_slot = (aux_ring_idx_++) & 7u;
            BufferView yp_r1  = moe_aux_buf_.view(65536ULL + uint64_t(r1_slot) * 40960ULL,
                                                  uint64_t(K) * H * sizeof(uint16_t));
            BufferView ctr_r1 = moe_aux_buf_.view(32768ULL + uint64_t(r1_slot) * 1024ULL, 1024ULL);
            BufferView dn_bufs[12] = {
                mid_view, p.expert_ids, p.w2.data, p.w2.scales,
                yp_r1, ctr_r1, p.out_moe, dummy, dummy, dummy, dummy, dummy
            };
            s.dispatch_threadgroups(w2_k3 ? p_exl3_w2_r1_k3_ : p_exl3_w2_r1_k2_,
                                    K, H / 128u, 1u, 256u, 1u, 1u, dn_bufs, 12u, &ep, sizeof(ep));
            return;
        }

        // C. Multi-Row Rows-Exact Union Decode/Verify/Batch (`R = 2..16`, `R = 17..32` Union32, `R = 33..64` Union64!):
        const uint32_t step_r = (p.num_rows <= 16u) ? 16u : ((p.num_rows <= 32u) ? 32u : 64u);
        for (uint32_t r0 = 0u; r0 < p.num_rows; r0 += step_r) {
            const uint32_t r_chunk  = std::min(step_r, p.num_rows - r0);
            const bool use_u64      = (r_chunk > 32u);
            const bool use_u32      = (r_chunk > 16u && r_chunk <= 32u);
            const uint32_t u_slot   = (aux_ring_idx_++) & 7u;
            BufferView union_tbl{};
            BufferView ind_args{};
            if (use_u64) {
                const uint64_t u64_off = 4194304ULL + uint64_t(u_slot) * 49152ULL;
                union_tbl = moe_aux_buf_.view(u64_off, 40976ULL);
                ind_args  = moe_aux_buf_.view(u64_off + 40976ULL, 32ULL);
            } else if (use_u32) {
                const uint64_t u32_off = 425984ULL + uint64_t(u_slot) * 12288ULL;
                union_tbl = moe_aux_buf_.view(u32_off, 10256ULL);
                ind_args  = moe_aux_buf_.view(u32_off + 10256ULL, 32ULL);
            } else {
                const uint64_t ring_off = uint64_t(u_slot) * 4096ULL;
                const BufferView u_pool = moe_aux_buf_.view(ring_off, 4096ULL);
                union_tbl = u_pool.slice(0, 3088ULL);
                ind_args  = u_pool.slice(3104ULL, 32ULL);
            }
            BufferView ctr_u = moe_aux_buf_.view(40960ULL + uint64_t(u_slot) * 1024ULL, 1024ULL);

            BufferView x_sub   = p.mlp_in.slice(uint64_t(r0) * H * sizeof(uint16_t), uint64_t(r_chunk) * H * sizeof(uint16_t));
            BufferView ids_sub = p.expert_ids.slice(uint64_t(r0) * K * sizeof(int32_t), uint64_t(r_chunk) * K * sizeof(int32_t));
            BufferView wts_sub = p.expert_wts.slice(uint64_t(r0) * K * sizeof(float), uint64_t(r_chunk) * K * sizeof(float));
            BufferView mid_sub = p.scratch_mid.slice(uint64_t(r0) * K * I * sizeof(uint16_t), uint64_t(r_chunk) * K * I * sizeof(uint16_t));
            BufferView out_sub = p.out_moe.slice(uint64_t(r0) * H * sizeof(uint16_t), uint64_t(r_chunk) * H * sizeof(uint16_t));

            static const bool kLegacyExl3Union = (std::getenv("DYNAMO_LEGACY_EXL3_UNION") != nullptr);
            if (!use_u64 && !use_u32 &&
                (exl3_batch_mode_ == Exl3BatchMode::V013UnionInd98) &&
                ((H & 127u) == 0u) && ((I & 127u) == 0u)) {
                MoeBuildUnionParams bp{r_chunk, E, K, I / 16u, H / 16u, {16u, 0u, 0u}};
                BufferView ubufs[3] = {ids_sub, union_tbl, ind_args};
                s.dispatch_threadgroups(p_moe_build_union_, 1u, 1u, 1u, 128u, 1u, 1u, ubufs, 3u, &bp, sizeof(bp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                Exl3SimtParams ep{};
                ep.num_rows    = r_chunk;
                ep.num_experts = E;
                ep.topk        = K;
                ep.hidden_size = H;
                ep.inter_size  = I;
                ep.gate_cap    = kMlpGateSoftcap;
                ep.up_cap      = kMlpUpSoftcap;
                BufferView gu_bufs[8] = {
                    x_sub, p.w13.amax, wts_sub, union_tbl,
                    p.w13.data, p.w13.scales, p.w2.amax, mid_sub
                };
                s.dispatch_threadgroups_indirect(w13_k3 ? p_exl3_w13_union_ind_k3_ : p_exl3_w13_union_ind_k2_,
                                                 ind_args.gpu_addr, 512u, 1u, 1u,
                                                 gu_bufs, 8u, &ep, sizeof(ep));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                BufferView yp_sub{};
                const uint64_t yp_chunk_bytes = uint64_t(r_chunk) * K * H * sizeof(uint16_t);
                if (has_ypair_space) {
                    yp_sub = p.scratch_mid.slice(mid_bytes + uint64_t(r0) * K * H * sizeof(uint16_t), yp_chunk_bytes);
                } else if (!alloc_nax_scratch(s, yp_chunk_bytes, 0ULL, &yp_sub, nullptr)) {
                    return;
                }
                BufferView dn_bufs[13] = {
                    mid_sub, union_tbl, p.w2.data, p.w2.scales,
                    yp_sub, ctr_u, ids_sub, out_sub, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups_indirect(w2_k3 ? p_exl3_w2_union_ind_k3_ : p_exl3_w2_union_ind_k2_,
                                                 ind_args.gpu_addr + 16ULL, 256u, 1u, 1u, dn_bufs, 13u, &ep, sizeof(ep));
                if (r0 + step_r < p.num_rows) s.stage_barrier(StageBarrier::DispatchToDispatch);
                continue;
            }
            const bool use_u_opt  = is_exl3_union_force ||
                                    (!kLegacyExl3Union && exl3_batch_mode_ == Exl3BatchMode::Auto &&
                                     !(use_u64 && (r64_moe_mode_ == R64MoeMode::Union64R4 || r64_moe_mode_ == R64MoeMode::Union64R8 || r64_moe_mode_ == R64MoeMode::Union64W8)) &&
                                     !(use_u32 && (r32_moe_mode_ == R32MoeMode::Union32R4 || r32_moe_mode_ == R32MoeMode::Union32R8)));
            const bool use_prep1  = use_u_opt && !use_u64 && !use_u32 && exl3_v010_en;

            BufferView x_rot_v{};
            if (!alloc_nax_scratch(s, 2ULL * uint64_t(r_chunk) * H * sizeof(uint16_t), 0ULL, &x_rot_v, nullptr)) return;
            if (use_prep1) {
                struct { uint32_t r, e, k, h, gy13, gy2, mw, pad; } pp{r_chunk, E, K, H, I / 128u, H / 128u, 4u, 0u};
                BufferView pbufs[6] = {x_sub, p.w13.amax, x_rot_v, ids_sub, union_tbl, ind_args};
                s.dispatch_threadgroups(p_exl3_prep_had128_union_, 1u + (H / 128u) * ceil_div(r_chunk, 8u), 1u, 1u,
                                        256u, 1u, 1u, pbufs, 6u, &pp, sizeof(pp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
                Exl3HadInParams hp{r_chunk, H, {0u, 0u}};
                BufferView hbufs[3] = {x_sub, p.w13.amax, x_rot_v};
                if (use_u_opt) {
                    s.dispatch_threadgroups(p_exl3_had128_in_dual_vec_, H / 128u, ceil_div(r_chunk, 8u), 1u,
                                            256u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
                } else {
                    s.dispatch_threadgroups(p_exl3_had128_in_dual_, H / 128u, r_chunk, 2u,
                                            32u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
                }

                uint32_t max_w_ov = 0u;
                if (use_u_opt) {
                    max_w_ov = 4u;
                } else if (use_u64) {
                    if (r64_moe_mode_ == R64MoeMode::Union64W4 || r64_moe_mode_ == R64MoeMode::Auto) max_w_ov = 4u;
                    else if (r64_moe_mode_ == R64MoeMode::Union64W8) max_w_ov = 8u;
                } else if (use_u32 && (r32_moe_mode_ == R32MoeMode::Auto || r32_moe_mode_ == R32MoeMode::Union32W4)) {
                    max_w_ov = 4u;
                }
                MoeBuildUnionParams bp{r_chunk, E, K, I / 128u, H / 128u, {max_w_ov, 0u, 0u}};
                BufferView ubufs[3] = {ids_sub, union_tbl, ind_args};
                s.dispatch_threadgroups(use_u64 ? p_moe_build_union64_ : (use_u32 ? p_moe_build_union32_ : p_moe_build_union_),
                                        1u, 1u, 1u, 128u, 1u, 1u, ubufs, 3u, &bp, sizeof(bp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            static const bool kNoExl3UnionR8 = (std::getenv("DYNAMO_NO_EXL3_UNION_R8") != nullptr);
            const bool use_r8 = !use_u_opt && (use_u64
                ? (r64_moe_mode_ == R64MoeMode::Union64R8 || r64_moe_mode_ == R64MoeMode::Union64W8)
                : (use_u32 ? (r32_moe_mode_ == R32MoeMode::Union32R8) : (!kNoExl3UnionR8 && (r_chunk >= 5u))));
            const MetalPipeline& w13_p = use_u_opt
                ? (use_u64 ? (w13_k3 ? p_exl3_w13_union64_8sg_k3_r4_ : p_exl3_w13_union64_8sg_k2_r4_)
                           : (use_u32 ? (w13_k3 ? p_exl3_w13_union32_8sg_k3_r4_ : p_exl3_w13_union32_8sg_k2_r4_)
                                      : (w13_k3 ? p_exl3_w13_union_8sg_k3_r4_   : p_exl3_w13_union_8sg_k2_r4_)))
                : (use_u64
                    ? (use_r8 ? (w13_k3 ? p_exl3_w13_union64_k3_r8_ : p_exl3_w13_union64_k2_r8_)
                              : (w13_k3 ? p_exl3_w13_union64_k3_r4_ : p_exl3_w13_union64_k2_r4_))
                    : (use_u32
                        ? (use_r8 ? (w13_k3 ? p_exl3_w13_union32_k3_r8_ : p_exl3_w13_union32_k2_r8_)
                                  : (w13_k3 ? p_exl3_w13_union32_k3_r4_ : p_exl3_w13_union32_k2_r4_))
                        : (use_r8 ? (w13_k3 ? p_exl3_w13_union_k3_r8_   : p_exl3_w13_union_k2_r8_)
                                  : (w13_k3 ? p_exl3_w13_union_k3_r4_   : p_exl3_w13_union_k2_r4_))));
            const MetalPipeline& w2_p  = use_u_opt
                ? (use_u64 ? (w2_k3  ? p_exl3_w2_union64_opt_k3_r4_  : p_exl3_w2_union64_opt_k2_r4_)
                           : (use_u32 ? (w2_k3  ? p_exl3_w2_union32_opt_k3_r4_  : p_exl3_w2_union32_opt_k2_r4_)
                                      : (w2_k3  ? p_exl3_w2_union_opt_k3_r4_    : p_exl3_w2_union_opt_k2_r4_)))
                : (use_u64
                    ? (use_r8 ? (w2_k3  ? p_exl3_w2_union64_k3_r8_  : p_exl3_w2_union64_k2_r8_)
                              : (w2_k3  ? p_exl3_w2_union64_k3_r4_  : p_exl3_w2_union64_k2_r4_))
                    : (use_u32
                        ? (use_r8 ? (w2_k3  ? p_exl3_w2_union32_k3_r8_  : p_exl3_w2_union32_k2_r8_)
                                  : (w2_k3  ? p_exl3_w2_union32_k3_r4_  : p_exl3_w2_union32_k2_r4_))
                        : (use_r8 ? (w2_k3  ? p_exl3_w2_union_k3_r8_    : p_exl3_w2_union_k2_r8_)
                                  : (w2_k3  ? p_exl3_w2_union_k3_r4_    : p_exl3_w2_union_k2_r4_))));

            Exl3SimtParams ep{};
            ep.num_rows    = r_chunk;
            ep.num_experts = E;
            ep.topk        = K;
            ep.hidden_size = H;
            ep.inter_size  = I;
            ep.gate_cap    = kMlpGateSoftcap;
            ep.up_cap      = kMlpUpSoftcap;
            BufferView gu_bufs[7] = {x_rot_v, wts_sub, union_tbl, p.w13.data, p.w13.scales, p.w2.amax, mid_sub};
            s.dispatch_threadgroups_indirect(w13_p, ind_args.gpu_addr, use_u_opt ? 256u : 512u, 1u, 1u, gu_bufs, 7u, &ep, sizeof(ep));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            BufferView yp_sub{};
            const uint64_t yp_chunk_bytes = uint64_t(r_chunk) * K * H * sizeof(uint16_t);
            if (has_ypair_space) {
                yp_sub = p.scratch_mid.slice(mid_bytes + uint64_t(r0) * K * H * sizeof(uint16_t), yp_chunk_bytes);
            } else if (!alloc_nax_scratch(s, yp_chunk_bytes, 0ULL, &yp_sub, nullptr)) {
                return;
            }
            BufferView dn_bufs[13] = {
                mid_sub, union_tbl, p.w2.data, p.w2.scales,
                yp_sub, ctr_u, ids_sub, out_sub, dummy, dummy, dummy, dummy, dummy
            };
            s.dispatch_threadgroups_indirect(w2_p, ind_args.gpu_addr + 16ULL, 256u, 1u, 1u, dn_bufs, 13u, &ep, sizeof(ep));
            if (r0 + step_r < p.num_rows) {
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }
        return;
    }

    // A. Large-batch / Prefill (`T >= 33` unless Union64 selected for R=33..64, or `R >= kNvF16MinR` Auto NVFP4 NAX):
    //    Empirical M5 Max real-traffic profiling:
    //      - NVFP4: direct-gather `BM=64, BN=64` half NAX (`NaxF16M64`, `rel_l2 ~ 2e-8`) beats `Union32` by ~2.9x
    //        at `R=17..32` (`17 ms` vs `49 ms`) and wins ALL `R=33..64` cases! Keep `R <= 16` & `exact_rows` on Union.
    //      - MXFP8: `R <= 52` -> `Union64W4` (0-bit-diff, wins B16K2 & Unif by up to 1.18x); `R = 53..64` -> `NaxM32` (`1.22x` vs Union64)!
    static const bool kV011NvMoeLegacy = (std::getenv("DYNAMO_V011_NV_MOE_LEGACY") != nullptr);
    static const uint32_t kNvF16MinR = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_NV_F16_MIN_R")) return uint32_t(std::strtoul(s, nullptr, 10));
        return kV011NvMoeLegacy ? 17u : 10u;
    }();
    static const bool kLegacyMxHyb = (std::getenv("DYNAMO_MX_HYB_LEGACY") != nullptr);
    static const bool kV010MoeR64Legacy = (std::getenv("DYNAMO_V010_MOE_R64_LEGACY") != nullptr);
    static const bool kV013MoeLegacy = (std::getenv("DYNAMO_V013_MOE_LEGACY") != nullptr);
    static const bool kV015MoeLegacy = (std::getenv("DYNAMO_V015_MOE_LEGACY") != nullptr);
    static const uint32_t kMxHybMinR = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_MX_HYB_MIN_R")) return uint32_t(std::strtoul(s, nullptr, 10));
        if (kV010MoeR64Legacy) return 33u;
        return (kV013MoeLegacy || kV015MoeLegacy) ? 24u : 10u;
    }();
    const bool is_r64_range = (p.num_rows >= 33u && p.num_rows <= 64u);
    const bool mx_v015_force = is_mx && (mx_batch_mode_ == MxBatchMode::V015MxSb4Opt);
    const bool mx_v013_force = is_mx && (mx_batch_mode_ == MxBatchMode::V013DgM32Fc || mx_v015_force);
    const bool mx_hyb_force = is_mx && (mx_batch_mode_ == MxBatchMode::HybR4 || mx_v013_force);
    const bool mx_hyb_auto  = is_mx && !kLegacyMxHyb &&
                              (p.num_rows >= kMxHybMinR && p.num_rows <= 64u) &&
                              (mx_batch_mode_ == MxBatchMode::Auto) &&
                              (r64_moe_mode_ == R64MoeMode::Auto) &&
                              (r32_moe_mode_ == R32MoeMode::Auto) &&
                              allow_mx_half_fp8_ && ((H & 7u) == 0u) && ((I & 127u) == 0u);
    const bool mx_v013_auto = mx_hyb_auto && !kV013MoeLegacy && ((H & 127u) == 0u);
    const bool want_mx_hyb  = mx_hyb_force || mx_hyb_auto;
    const bool nv_force_union = (!is_mx && nv_f16_batch_mode_ == NvF16BatchMode::UnionForce);
    const bool r64_wants_union64 = is_r64_range && !want_mx_hyb &&
        (nv_force_union ||
         (is_mx && r64_moe_mode_ == R64MoeMode::Auto && p.num_rows <= 52u) ||
         r64_moe_mode_ == R64MoeMode::Union64R4 ||
         r64_moe_mode_ == R64MoeMode::Union64R8 ||
         r64_moe_mode_ == R64MoeMode::Union64W4 ||
         r64_moe_mode_ == R64MoeMode::Union64W8);
    const bool nv_f16_ov_req = (!is_mx && !nv_force_union && allow_fast_nv_nax_ &&
                                (H & 63u) == 0u && (I & 63u) == 0u && is_aligned16(p.mlp_in) &&
                                nv_f16_batch_mode_ != NvF16BatchMode::Auto &&
                                p.num_rows >= 2u && p.num_rows <= 64u);
    const bool nv_auto_f16_r = (!is_mx && !nv_force_union && allow_fast_nv_nax_ &&
                                (H & 63u) == 0u && (I & 63u) == 0u && is_aligned16(p.mlp_in) &&
                                p.num_rows >= kNvF16MinR && p.num_rows <= 32u &&
                                r32_moe_mode_ == R32MoeMode::Auto);
    const bool r32_force_f16 = (!is_mx && !nv_force_union && p.num_rows >= 17u && p.num_rows <= 32u &&
                                (r32_moe_mode_ == R32MoeMode::NaxF16M16 ||
                                 r32_moe_mode_ == R32MoeMode::NaxF16M32 ||
                                 r32_moe_mode_ == R32MoeMode::NaxF16M64 ||
                                 r32_moe_mode_ == R32MoeMode::NaxF16M64H));
    const bool r32_wants_nax = ((p.num_rows >= 17u && p.num_rows <= 32u) &&
        (r32_moe_mode_ == R32MoeMode::NaxM16 ||
         r32_moe_mode_ == R32MoeMode::NaxM32 ||
         r32_moe_mode_ == R32MoeMode::NaxFastM32 ||
         r32_force_f16 ||
         (is_mx && r32_moe_mode_ == R32MoeMode::MxF16M32))) ||
        (want_mx_hyb && p.num_rows >= 8u);
    if (!p.exact_rows && ((p.num_rows >= 33u && !r64_wants_union64) || r32_wants_nax || nv_auto_f16_r || nv_f16_ov_req) && has_ypair_space && is_aligned16(mid_view)) {
        const uint32_t P = p.num_rows * K;
        const uint64_t pairs_bytes = ((uint64_t(P) * sizeof(int32_t)) + 15ULL) & ~15ULL;
        const uint64_t meta_bytes  = uint64_t(E + 1u) * sizeof(int32_t) * 2ULL;
        const uint64_t need_grp    = 2ULL * pairs_bytes + meta_bytes;
        const BufferView grp_pool  = (p.scratch_union.size >= need_grp)
                                   ? p.scratch_union
                                   : moe_aux_buf_.view(655360ULL, 1441792ULL);
        BufferView ypair_v = p.scratch_mid.slice(mid_bytes, ypair_bytes);
        if (grp_pool.size >= need_grp && is_aligned16(ypair_v)) {
            BufferView pairs_v = grp_pool.slice(0, uint64_t(P) * sizeof(int32_t));
            BufferView inv_v   = grp_pool.slice(pairs_bytes, uint64_t(P) * sizeof(int32_t));
            BufferView off_v   = grp_pool.slice(2ULL * pairs_bytes, uint64_t(E + 1u) * sizeof(int32_t));
            BufferView tiles_v = grp_pool.slice(2ULL * pairs_bytes + uint64_t(E + 1u) * sizeof(int32_t),
                                                uint64_t(E + 1u) * sizeof(int32_t));

            const bool use_bm16      = (p.num_rows <= 32u && r32_moe_mode_ == R32MoeMode::NaxM16);
            const bool r64_force_m64 = is_r64_range &&
                (r64_moe_mode_ == R64MoeMode::NaxM64 || r64_moe_mode_ == R64MoeMode::MxF16M64);
            const bool r64_force_m32 = is_r64_range &&
                (r64_moe_mode_ == R64MoeMode::NaxM32 || r64_moe_mode_ == R64MoeMode::NaxFastM32 || r64_moe_mode_ == R64MoeMode::MxF16M32);
            const bool use_bm64      = r64_force_m64 || (!r64_force_m32 && p.num_rows >= 256u);
            const bool dg_nv_ok      = (!is_mx && allow_fast_nv_nax_ && (H & 63u) == 0u && (I & 63u) == 0u &&
                                        is_aligned16(p.mlp_in));
            static const int kMoeM96Mode = []() {
                if (const char* s = std::getenv("DYNAMO_MOE_M96")) return std::atoi(s);
                return 1; // 1=BM96 LD64 (16 KiB, 2 TGs/core), 0=disable
            }();
            static const int kMoeM128Mode = []() {
                if (const char* s = std::getenv("DYNAMO_MOE_M128")) return std::atoi(s);
                return 1; // 1=BM128 LD64 (16 KiB DB, 8 SGs = 256T, 1 blk16/thread), 0=disable
            }();
            static const uint32_t kMoeM96MinT = []() -> uint32_t {
                if (const char* s = std::getenv("DYNAMO_MOE_M96_MIN_T")) return uint32_t(std::strtoul(s, nullptr, 10));
                return 768u;
            }();
            static const uint32_t kMoeM128MinT = []() -> uint32_t {
                if (const char* s = std::getenv("DYNAMO_MOE_M128_MIN_T")) return uint32_t(std::strtoul(s, nullptr, 10));
                return 1024u;
            }();
            static const uint32_t kMoeGxEnv = []() -> uint32_t {
                if (const char* s = std::getenv("DYNAMO_MOE_GX")) return uint32_t(std::strtoul(s, nullptr, 10));
                return 0xFFFFFFFFu;
            }();

            static const bool kV011PrefillMoeLegacy = (std::getenv("DYNAMO_V011_PREFILL_MOE_LEGACY") != nullptr);
            static const bool kV014MoeLegacy        = (std::getenv("DYNAMO_V014_MOE_LEGACY") != nullptr);
            const bool nv_f16_bm_ov = (!is_mx && dg_nv_ok && nv_f16_batch_mode_ != NvF16BatchMode::Auto &&
                                       nv_f16_batch_mode_ != NvF16BatchMode::UnionForce &&
                                       p.num_rows >= 2u && p.num_rows <= 64u);
            const bool force_nv_f16 = (!is_mx && dg_nv_ok &&
                                       (nv_auto_f16_r || r32_force_f16 || nv_f16_bm_ov ||
                                        (is_r64_range && (r64_moe_mode_ == R64MoeMode::NaxF16M16 ||
                                                          r64_moe_mode_ == R64MoeMode::NaxF16M32 ||
                                                          r64_moe_mode_ == R64MoeMode::NaxF16M64 ||
                                                          r64_moe_mode_ == R64MoeMode::NaxF16M64H ||
                                                          r64_moe_mode_ == R64MoeMode::Auto)) ||
                                        prefill_moe_mode_ == PrefillMoeMode::F16M64 ||
                                        prefill_moe_mode_ == PrefillMoeMode::F16M96 ||
                                        prefill_moe_mode_ == PrefillMoeMode::F16M128));
            const bool force_nv_bf  = (!is_mx && dg_nv_ok &&
                                       (r64_force_m32 || r64_force_m64 ||
                                        (is_r64_range && r64_moe_mode_ == R64MoeMode::NaxDgM64) ||
                                        prefill_moe_mode_ == PrefillMoeMode::Bf16M96 ||
                                        prefill_moe_mode_ == PrefillMoeMode::Bf16M128 ||
                                        prefill_moe_mode_ == PrefillMoeMode::Bf16M128Swz));
            const bool want_nv_f16  = force_nv_f16 ||
                                      (!force_nv_bf && dg_nv_ok && allow_nv_f16_moe_ && p.num_rows >= 64u);

            BufferView x_half_v{}, row_sc_v{};
            bool f16_per_tok = false;
            bool use_mx_f16  = false;
            bool use_nv_f16  = false;
            const bool r64_mx_no_f16 = is_mx && is_r64_range && !want_mx_hyb &&
                (r64_moe_mode_ == R64MoeMode::Auto ||
                 r64_moe_mode_ == R64MoeMode::NaxM32 ||
                 r64_moe_mode_ == R64MoeMode::NaxM64);
            const bool mx_f16_ok = allow_mx_half_fp8_ && is_mx && !r64_mx_no_f16 &&
                                   (want_mx_hyb || p.num_rows >= 64u ||
                                    (is_r64_range && (r64_moe_mode_ == R64MoeMode::MxF16M32 || r64_moe_mode_ == R64MoeMode::MxF16M64)) ||
                                    (p.num_rows >= 17u && p.num_rows <= 32u && r32_moe_mode_ == R32MoeMode::MxF16M32));
            if (mx_f16_ok || want_nv_f16) {
                if ((H & 7u) == 0u &&
                    alloc_nax_scratch(s, uint64_t(p.num_rows) * H * sizeof(uint16_t),
                                      uint64_t(p.num_rows) * sizeof(float), &x_half_v, &row_sc_v)) {
                    use_mx_f16  = is_mx;
                    use_nv_f16  = !is_mx;
                    f16_per_tok = true;
                } else if (mx_f16_ok && alloc_nax_scratch(s, 0ULL, uint64_t(P) * sizeof(float), nullptr, &row_sc_v)) {
                    use_mx_f16 = true;
                }
            }

            static const bool kLegacyNvF16Hyb = (std::getenv("DYNAMO_NV_F16_LEGACY_HYB") != nullptr);
            static const bool kNvF16UseV2     = (std::getenv("DYNAMO_NV_F16_V2") != nullptr);
            uint32_t nv_f16_bm = 0u;
            bool nv_f16_m64_hyb = false;
            NvF16BatchMode nv_f16_v2 = NvF16BatchMode::Auto;
            if (use_nv_f16) {
                if (nv_f16_bm_ov) {
                    if (nv_f16_batch_mode_ == NvF16BatchMode::LegacyAuto) {
                        if (p.num_rows >= 25u && p.num_rows <= 40u) nv_f16_bm = 16u;
                        else { nv_f16_bm = 64u; nv_f16_m64_hyb = true; }
                    } else if (nv_f16_batch_mode_ == NvF16BatchMode::LegacyM16) {
                        nv_f16_bm = 16u;
                    } else if (nv_f16_batch_mode_ == NvF16BatchMode::LegacyM32) {
                        nv_f16_bm = 32u;
                    } else if (nv_f16_batch_mode_ == NvF16BatchMode::LegacyM64H) {
                        nv_f16_bm = 64u; nv_f16_m64_hyb = true;
                    } else {
                        nv_f16_v2 = nv_f16_batch_mode_;
                        nv_f16_bm = 64u;
                    }
                } else if (r32_force_f16) {
                    nv_f16_bm = (r32_moe_mode_ == R32MoeMode::NaxF16M16) ? 16u
                              : ((r32_moe_mode_ == R32MoeMode::NaxF16M32) ? 32u : 64u);
                    nv_f16_m64_hyb = (r32_moe_mode_ == R32MoeMode::NaxF16M64H);
                } else if (is_r64_range && r64_moe_mode_ == R64MoeMode::NaxF16M16)  nv_f16_bm = 16u;
                else if (is_r64_range && r64_moe_mode_ == R64MoeMode::NaxF16M32)    nv_f16_bm = 32u;
                else if (is_r64_range && r64_moe_mode_ == R64MoeMode::NaxF16M64)    nv_f16_bm = 64u;
                else if (is_r64_range && r64_moe_mode_ == R64MoeMode::NaxF16M64H) { nv_f16_bm = 64u; nv_f16_m64_hyb = true; }
                else if (prefill_moe_mode_ == PrefillMoeMode::F16M64)              nv_f16_bm = 64u;
                else if (prefill_moe_mode_ == PrefillMoeMode::F16M96)              nv_f16_bm = 96u;
                else if (prefill_moe_mode_ == PrefillMoeMode::F16M128)             nv_f16_bm = 128u;
                else if (kMoeM128Mode != 0 && p.num_rows >= kMoeM128MinT)          nv_f16_bm = 128u;
                else if (kMoeM96Mode != 0 && p.num_rows >= kMoeM96MinT)            nv_f16_bm = 96u;
                else if (!kLegacyNvF16Hyb && p.num_rows <= 64u) {
                    nv_f16_bm = 64u;
                    static const bool kV015NvSb8L4 = (std::getenv("DYNAMO_V015_NV_SB8L4") != nullptr &&
                                                      std::strcmp(std::getenv("DYNAMO_V015_NV_SB8L4"), "0") != 0);
                    nv_f16_v2 = kNvF16UseV2 ? NvF16BatchMode::M64R4v2
                              : ((!kV011NvMoeLegacy && (H & 255u) == 0u && (I & 127u) == 0u)
                                 ? (kV013MoeLegacy ? NvF16BatchMode::M64R6v4
                                                   : ((!kV015MoeLegacy && kV015NvSb8L4) ? NvF16BatchMode::V015Sb8L4 : NvF16BatchMode::V013R6Sb8Adp))
                                 : NvF16BatchMode::M64R6v3);
                }
                else if (p.num_rows >= 25u && p.num_rows <= 40u)                   nv_f16_bm = 16u;
                else { nv_f16_bm = 64u; nv_f16_m64_hyb = true; }
            }
            const bool use_bm128_nv = (dg_nv_ok && !use_nv_f16 &&
                                       (prefill_moe_mode_ == PrefillMoeMode::Bf16M128 ||
                                        prefill_moe_mode_ == PrefillMoeMode::Bf16M128Swz ||
                                        (prefill_moe_mode_ != PrefillMoeMode::Bf16M96 && kMoeM128Mode != 0 && p.num_rows >= kMoeM128MinT)));
            const bool use_bm96_nv  = (dg_nv_ok && !use_nv_f16 && !use_bm128_nv &&
                                       (prefill_moe_mode_ == PrefillMoeMode::Bf16M96 ||
                                        (kMoeM96Mode != 0 && p.num_rows >= kMoeM96MinT)));
            const bool use_dg64_nv  = (dg_nv_ok && !use_nv_f16 && !use_bm128_nv && !use_bm96_nv &&
                                       ((is_r64_range && (r64_moe_mode_ == R64MoeMode::NaxDgM64 || r64_moe_mode_ == R64MoeMode::Auto)) ||
                                        (!is_r64_range && p.num_rows >= 65u)));
            const bool use_dg_nv    = (use_bm128_nv || use_bm96_nv || use_dg64_nv || use_nv_f16);

            const bool use_mx_hyb   = (use_mx_f16 && want_mx_hyb);
            const bool use_bm128_mx = (use_mx_f16 && !use_mx_hyb &&
                                       (prefill_moe_mode_ == PrefillMoeMode::MxF16M128 ||
                                        prefill_moe_mode_ == PrefillMoeMode::MxDgM128 ||
                                        prefill_moe_mode_ == PrefillMoeMode::MxDgM128Alu ||
                                        (prefill_moe_mode_ != PrefillMoeMode::MxF16M96 && kMoeM128Mode != 0 && p.num_rows >= kMoeM128MinT)));
            const bool use_mx_dg128 = (use_bm128_mx && f16_per_tok && ((H & 63u) == 0u) && ((I & 63u) == 0u) &&
                                       (prefill_moe_mode_ == PrefillMoeMode::MxDgM128 ||
                                        prefill_moe_mode_ == PrefillMoeMode::MxDgM128Alu ||
                                        (prefill_moe_mode_ == PrefillMoeMode::Auto && !kV011PrefillMoeLegacy)));
            const bool use_bm96_mx  = (use_mx_f16 && !use_mx_hyb && !use_bm128_mx &&
                                       (prefill_moe_mode_ == PrefillMoeMode::MxF16M96 ||
                                        (kMoeM96Mode != 0 && p.num_rows >= kMoeM96MinT)));

            const bool mx_v013_batch = use_mx_f16 && f16_per_tok && ((H & 127u) == 0u) && ((I & 127u) == 0u) &&
                                       (mx_v013_force || mx_v013_auto) && (p.num_rows <= 64u);
            const bool nv_v013_sb8   = use_nv_f16 && f16_per_tok && ((H & 255u) == 0u) && ((I & 127u) == 0u) &&
                                       (nv_f16_v2 == NvF16BatchMode::V013R6Sb8Adp ||
                                        nv_f16_v2 == NvF16BatchMode::V015Sb8L4);
            const bool nv_v011_r6v4 = use_nv_f16 && f16_per_tok && ((H & 255u) == 0u) && ((I & 127u) == 0u) &&
                                      (nv_f16_v2 == NvF16BatchMode::M64R6v4);
            const uint32_t tile_m   = use_nv_f16 ? nv_f16_bm
                                    : (use_mx_hyb ? 64u
                                       : ((use_bm128_nv || use_bm128_mx) ? 128u
                                          : ((use_bm96_nv || use_bm96_mx) ? 96u
                                             : ((use_dg64_nv || use_bm64) ? 64u : (use_bm16 ? 16u : 32u)))));
            const uint32_t auto_gx     = (!kV014MoeLegacy && use_mx_dg128)
                                         ? ((p.num_rows >= 2048u) ? 128u : 64u)
                                         : ((!kV014MoeLegacy && use_bm128_nv && p.num_rows >= 2048u) ? 64u : 32u);
            const uint32_t eff_gx_base = (moe_gx_ov_ != 0xFFFFFFFFu) ? moe_gx_ov_
                                       : ((kMoeGxEnv != 0xFFFFFFFFu) ? kMoeGxEnv : auto_gx);
            const uint32_t gx_swz   = (use_dg_nv || use_mx_hyb || use_bm128_mx || use_bm96_mx) ? eff_gx_base : 0u;
            const uint32_t max_tiles = std::min(P, ceil_div(P, tile_m) + E);
            const bool nv_bn128      = (!is_mx && allow_fast_nv_nax_ && !use_dg_nv && use_bm64);
            const bool mx_bn128_dn   = (use_mx_f16 && !use_mx_dg128 && (use_mx_hyb || use_bm64 || use_bm96_mx || use_bm128_mx));
            const uint32_t grid_x_gu = (use_nv_f16 && !nv_v011_r6v4 && !nv_v013_sb8 && nv_f16_bm == 16u) ? ceil_div(I, 16u)
                                     : ceil_div(I, ((use_mx_f16 && !use_mx_dg128) || nv_bn128) ? 64u : 32u);
            const uint32_t grid_x_dn = (use_nv_f16 && !nv_v011_r6v4 && !nv_v013_sb8 && nv_f16_bm == 16u) ? ceil_div(H, 32u)
                                     : ceil_div(H, (nv_bn128 || mx_bn128_dn) ? 128u : 64u);

            if (mx_v013_batch && ceil_div(H, 64u) <= 1024u) {
                const bool     use_mx_v015 = mx_v015_force || (mx_v013_auto && !kV015MoeLegacy);
                const uint32_t mx_tm       = use_mx_v015 ? 64u : 32u;
                const bool     mx_fc       = !use_mx_v015;
                const uint32_t v_max_t     = std::min(P, ceil_div(P, mx_tm) + E);
                if (v_max_t <= 500u) {
                    const uint32_t vslot = (aux_ring_idx_++) & 7u;
                    const uint64_t vbase = 4587520ULL + uint64_t(vslot) * 16384ULL;
                    BufferView sp_ind    = moe_aux_buf_.view(vbase, 64ULL);
                    BufferView tmap_lo   = moe_aux_buf_.view(vbase + 64ULL, 4096ULL);
                    BufferView tmap_hi   = moe_aux_buf_.view(vbase + 4160ULL, 4096ULL);
                    BufferView batch_ctr = moe_aux_buf_.view(vbase + 8256ULL, 4096ULL);

                    const uint32_t rpt   = (p.num_rows <= 16u) ? 1u : ((p.num_rows <= 32u) ? 2u : 4u);
                    const uint32_t mx_gx = use_mx_v015
                        ? ((moe_gx_ov_ != 0xFFFFFFFFu) ? moe_gx_ov_ : 12u)
                        : gx_swz;
                    const bool mx_lpt = use_mx_v015 && (moe_lpt_ov_ != 0);
                    MoeSplitPrepParams spp{};
                    spp.num_rows       = p.num_rows;
                    spp.num_experts    = E;
                    spp.topk           = K;
                    spp.tile_m         = mx_tm;
                    spp.grid_x_gu      = ceil_div(I, 32u);
                    spp.grid_x_dn      = ceil_div(H, 64u);
                    spp.max_tiles_each = 500u;
                    spp.gx_swizzle     = mx_gx;
                    spp.reg_cut        = 0u;
                    spp.hidden_size    = H;
                    spp.rows_per_tg    = rpt;
                    spp.flags          = 1u | (mx_fc ? 4u : 0u) | (mx_lpt ? 8u : 0u);
                    BufferView pbufs[11] = {
                        p.expert_ids, pairs_v, off_v, tiles_v,
                        tmap_lo, tmap_hi, sp_ind, inv_v,
                        p.mlp_in, x_half_v, row_sc_v
                    };
                    s.dispatch_threadgroups(p_nax_moe_prep_split_f16_, 1u + ceil_div(p.num_rows, rpt), 1u, 1u,
                                            256u, 1u, 1u, pbufs, 11u, &spp, sizeof(spp));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    MxMoeNaxParams mp{p.num_rows, E, K, H, I, 2u,
                                      kMlpGateSoftcap, kMlpUpSoftcap, spp.max_tiles_each, {0, 0, 0}};
                    const MetalPipeline& mx_gu_p = use_mx_v015
                        ? p_nax_mx_gu_v015_sb4_r4_ : p_nax_mx_moe_gu_dg_m32_fc_;
                    BufferView gu_bufs[8] = {
                        x_half_v, pairs_v, p.w13.data, p.w13.scales,
                        p.expert_wts, mid_view, tmap_hi, row_sc_v
                    };
                    s.dispatch_threadgroups_indirect(mx_gu_p,
                                                     sp_ind.gpu_addr + 32ULL, 128u, 1u, 1u,
                                                     gu_bufs, 8u, &mp, sizeof(mp));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);

                    if (mx_fc) {
                        BufferView dn_bufs[9] = {
                            mid_view, p.w2.data, p.w2.scales, ypair_v, tmap_hi,
                            p.expert_ids, inv_v, p.out_moe, batch_ctr
                        };
                        s.dispatch_threadgroups_indirect(p_nax_mx_moe_dn_dg_m32_fc_,
                                                         sp_ind.gpu_addr + 48ULL, 128u, 1u, 1u,
                                                         dn_bufs, 9u, &mp, sizeof(mp));
                    } else {
                        BufferView dn_bufs[5] = {mid_view, p.w2.data, p.w2.scales, ypair_v, tmap_hi};
                        s.dispatch_threadgroups_indirect(p_nax_mx_dn_v015_sb4_opt_r4_,
                                                         sp_ind.gpu_addr + 48ULL, 128u, 1u, 1u,
                                                         dn_bufs, 5u, &mp, sizeof(mp));
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                        dispatch_combine(ypair_v, inv_v);
                    }
                    return;
                }
            }

            if ((nv_v011_r6v4 || nv_v013_sb8) && max_tiles <= 500u) {
                const bool nv_v014_gx12 = nv_v013_sb8 && !kV014MoeLegacy && (p.num_rows >= 40u) && (moe_gx_ov_ == 0xFFFFFFFFu);
                const uint32_t m_gx_swz = nv_v013_sb8
                    ? ((moe_gx_ov_ != 0xFFFFFFFFu) ? moe_gx_ov_ : (nv_v014_gx12 ? 12u : 8u))
                    : gx_swz;
                const uint32_t nslot = (aux_ring_idx_++) & 3u;
                const uint64_t tbase = 49152ULL + uint64_t(nslot) * 4096ULL;
                BufferView sp_ind    = moe_aux_buf_.view(tbase, 64ULL);
                BufferView tmap_hi   = moe_aux_buf_.view(tbase + 64ULL, 4032ULL);

                const uint32_t rpt   = (p.num_rows <= 16u) ? 1u : ((p.num_rows <= 32u) ? 2u : 4u);
                MoeSplitPrepParams spp{};
                spp.num_rows       = p.num_rows;
                spp.num_experts    = E;
                spp.topk           = K;
                spp.tile_m         = tile_m;
                spp.grid_x_gu      = grid_x_gu;
                spp.grid_x_dn      = grid_x_dn;
                spp.max_tiles_each = 500u;
                spp.gx_swizzle     = m_gx_swz;
                spp.reg_cut        = 0u;
                spp.hidden_size    = H;
                spp.rows_per_tg    = rpt;
                const bool use_lpt = (moe_lpt_ov_ != 0);
                const bool use_adp = (moe_gx_ov_ == 0xFFFFFFFFu) && !nv_v014_gx12;
                spp.flags          = nv_v013_sb8 ? (1u | (use_lpt ? 8u : 0u) | (use_adp ? 16u : 0u)) : 1u;
                BufferView pbufs[11] = {
                    p.expert_ids, pairs_v, off_v, tiles_v,
                    dummy, tmap_hi, sp_ind, inv_v,
                    p.mlp_in, x_half_v, row_sc_v
                };
                s.dispatch_threadgroups(p_nax_moe_prep_split_f16_, 1u + ceil_div(p.num_rows, rpt), 1u, 1u,
                                        256u, 1u, 1u, pbufs, 11u, &spp, sizeof(spp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                MoeNaxParams np{};
                np.num_rows    = p.num_rows;
                np.num_experts = E;
                np.topk        = K;
                np.hidden_size = H;
                np.inter_size  = I;
                np.flags       = ((p.w13.amax.size >= uint64_t(E) * 2ULL * sizeof(float)) ? 1u : 0u) | 2u;
                np.outer_denom = (p.w13.outer_denom > 0.0f) ? p.w13.outer_denom : kNvfp4OuterDenom;
                np.gate_cap    = kMlpGateSoftcap;
                np.up_cap      = kMlpUpSoftcap;
                np.max_tiles   = spp.max_tiles_each;

                const MetalPipeline& gu_p = !nv_v013_sb8 ? p_nax_nv_moe_gu_f16_64r6v4_
                    : (nv_f16_v2 == NvF16BatchMode::V015Sb8L4 ? p_nax_nv_gu_v015_sb8_l4_ : p_nax_nv_moe_gu_r6_sb8_);
                const MetalPipeline& dn_p = !nv_v013_sb8 ? p_nax_nv_moe_dn_f16_64r6v4_
                    : (nv_f16_v2 == NvF16BatchMode::V015Sb8L4 ? p_nax_nv_dn_v015_sb8_l4_ : p_nax_nv_moe_dn_r6_sb8_);

                BufferView gu_bufs[9] = {
                    x_half_v, pairs_v, p.w13.data, p.w13.scales, or_dummy(p.w13.amax, dummy),
                    p.expert_wts, mid_view, tmap_hi, row_sc_v
                };
                s.dispatch_threadgroups_indirect(gu_p,
                                                 sp_ind.gpu_addr + 32ULL, 128u, 1u, 1u,
                                                 gu_bufs, 9u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                np.outer_denom = (p.w2.outer_denom > 0.0f) ? p.w2.outer_denom : kNvfp4OuterDenom;
                BufferView dn_bufs[6] = {
                    mid_view, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy), ypair_v, tmap_hi
                };
                s.dispatch_threadgroups_indirect(dn_p,
                                                 sp_ind.gpu_addr + 48ULL, 128u, 1u, 1u,
                                                 dn_bufs, 6u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                dispatch_combine(ypair_v, inv_v);
                return;
            }

            const bool ring_fit  = (max_tiles <= 508u);
            const uint32_t nslot = ring_fit ? ((aux_ring_idx_++) & 3u) : 0u;
            const uint64_t tbase = 49152ULL + uint64_t(nslot) * 4096ULL;
            const uint32_t tcap  = ring_fit ? 508u : 2044u;
            BufferView nax_ind   = moe_aux_buf_.view(tbase, 32ULL);
            BufferView tile_map  = moe_aux_buf_.view(tbase + 32ULL, uint64_t(tcap) * 8ULL);

            const bool want_prefill_lpt    = (moe_lpt_ov_ == 1);
            const bool use_v011_fused_prep = (f16_per_tok && use_mx_dg128) ||
                                             (!f16_per_tok && use_bm128_nv && want_prefill_lpt);
            if (use_v011_fused_prep) {
                const uint32_t rpt = (p.num_rows >= 64u) ? 8u : ((p.num_rows <= 16u) ? 1u : 4u);
                const bool do_cast = f16_per_tok;
                MoeSplitPrepParams spp{};
                spp.num_rows       = p.num_rows;
                spp.num_experts    = E;
                spp.topk           = K;
                spp.tile_m         = tile_m;
                spp.grid_x_gu      = grid_x_gu;
                spp.grid_x_dn      = grid_x_dn;
                spp.max_tiles_each = tcap;
                spp.gx_swizzle     = gx_swz;
                spp.reg_cut        = 0u;
                spp.hidden_size    = H;
                spp.rows_per_tg    = rpt;
                spp.flags          = (do_cast ? 1u : 0u) | 2u | (want_prefill_lpt ? 8u : 0u);
                BufferView pbufs[11] = {
                    p.expert_ids, pairs_v, off_v, tiles_v,
                    dummy, tile_map, nax_ind, inv_v,
                    p.mlp_in, do_cast ? x_half_v : dummy, do_cast ? row_sc_v : dummy
                };
                s.dispatch_threadgroups(p_nax_moe_prep_split_f16_,
                                        1u + (do_cast ? ceil_div(p.num_rows, rpt) : 0u), 1u, 1u,
                                        256u, 1u, 1u, pbufs, 11u, &spp, sizeof(spp));
            } else {
                MoeGroupParams gp{p.num_rows, E, K, tile_m, grid_x_gu, grid_x_dn, tcap, gx_swz};
                BufferView gbufs[7] = {p.expert_ids, pairs_v, off_v, tiles_v, tile_map, nax_ind, inv_v};
                s.dispatch_threadgroups(p_moe_group_pairs_, 1u, 1u, 1u, 256u, 1u, 1u, gbufs, 7u, &gp, sizeof(gp));
                if (f16_per_tok) {
                    struct { uint32_t m, k, flags, pad; } cp{p.num_rows, H, 0u, 0u};
                    BufferView cbufs[4] = {p.mlp_in, dummy, x_half_v, row_sc_v};
                    if (p.num_rows <= 64u) {
                        s.dispatch_threadgroups(p_nax_cast_half_rowscale_1sg_, p.num_rows, 1u, 1u,
                                                32u, 1u, 1u, cbufs, 4u, &cp, sizeof(cp));
                    } else {
                        s.dispatch_threadgroups(p_nax_cast_half_rowscale_, ceil_div(p.num_rows, 8u), 1u, 1u,
                                                256u, 1u, 1u, cbufs, 4u, &cp, sizeof(cp));
                    }
                }
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            if (use_mx_f16) {
                if (!use_mx_dg128) {
                    MoeNaxParams xgp{};
                    xgp.num_rows    = p.num_rows;
                    xgp.num_experts = E;
                    xgp.topk        = K;
                    xgp.hidden_size = H;
                    if (f16_per_tok) {
                        BufferView xbufs[4] = {x_half_v, pairs_v, off_v, ypair_v};
                        s.dispatch_threadgroups(p_moe_gather_x_sorted_, ceil_div(P, 8u), 1u, 1u,
                                                256u, 1u, 1u, xbufs, 4u, &xgp, sizeof(xgp));
                    } else {
                        BufferView xbufs[5] = {p.mlp_in, pairs_v, off_v, ypair_v, row_sc_v};
                        s.dispatch_threadgroups(p_moe_gather_x_sorted_f16_, ceil_div(P, 8u), 1u, 1u,
                                                256u, 1u, 1u, xbufs, 5u, &xgp, sizeof(xgp));
                    }
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }

                const uint32_t mx_tg = use_mx_hyb ? 128u : (use_bm128_mx ? 256u : (use_bm96_mx ? 192u : (use_bm64 ? 128u : 64u)));
                const bool use_mx_dg128_alu = use_mx_dg128 &&
                                              (prefill_moe_mode_ == PrefillMoeMode::MxDgM128Alu ||
                                               (prefill_moe_mode_ == PrefillMoeMode::Auto && !kV014MoeLegacy));
                const MetalPipeline& mx_gu_p =
                    use_mx_hyb     ? p_nax_mx_moe_gu_f16_64hr4_
                  : use_mx_dg128   ? (use_mx_dg128_alu ? p_nax_mx_moe_gu_dg_128_alu_ : p_nax_mx_moe_gu_dg_128_)
                  : use_bm128_mx   ? p_nax_mx_moe_gu_f16_128_
                  : use_bm96_mx    ? p_nax_mx_moe_gu_f16_96_
                  : use_bm64       ? p_nax_mx_moe_gu_f16_64_ : p_nax_mx_moe_gu_f16_32_;
                MxMoeNaxParams mp{p.num_rows, E, K, H, I,
                                  (f16_per_tok ? 2u : 0u) | ((gx_swz > 0u) ? 8u : 0u),
                                  kMlpGateSoftcap, kMlpUpSoftcap, tcap, {gx_swz, 0, 0}};
                BufferView gu_bufs[10] = {
                    use_mx_dg128 ? x_half_v : ypair_v, pairs_v, off_v, tiles_v,
                    p.w13.data, p.w13.scales, p.expert_wts, mid_view, tile_map, row_sc_v
                };
                s.dispatch_threadgroups_indirect(mx_gu_p,
                                                 nax_ind.gpu_addr, mx_tg, 1u, 1u,
                                                 gu_bufs, 10u, &mp, sizeof(mp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                const MetalPipeline& mx_dn_p =
                    use_mx_hyb   ? p_nax_mx_moe_dn_f16_64hr4_
                  : use_mx_dg128 ? (use_mx_dg128_alu ? p_nax_mx_moe_dn_dg_128_alu_ : p_nax_mx_moe_dn_dg_128_)
                  : use_bm128_mx ? p_nax_mx_moe_dn_f16_128_
                  : use_bm96_mx  ? p_nax_mx_moe_dn_f16_96_
                  : use_bm64     ? p_nax_mx_moe_dn_f16_64_ : p_nax_mx_moe_dn_f16_32_;
                BufferView dn_bufs[8] = {
                    mid_view, pairs_v, off_v, tiles_v,
                    p.w2.data, p.w2.scales, ypair_v, tile_map
                };
                s.dispatch_threadgroups_indirect(mx_dn_p,
                                                 nax_ind.gpu_addr + 16ULL, mx_tg, 1u, 1u,
                                                 dn_bufs, 8u, &mp, sizeof(mp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                dispatch_combine(ypair_v, inv_v);
                return;
            }

            if (use_nv_f16) {
                MoeNaxParams np{};
                np.num_rows    = p.num_rows;
                np.num_experts = E;
                np.topk        = K;
                np.hidden_size = H;
                np.inter_size  = I;
                np.flags       = ((p.w13.amax.size >= uint64_t(E) * 2ULL * sizeof(float)) ? 1u : 0u)
                               | 2u
                               | ((gx_swz > 0u) ? 8u : 0u);
                np.outer_denom = (p.w13.outer_denom > 0.0f) ? p.w13.outer_denom : kNvfp4OuterDenom;
                np.gate_cap    = kMlpGateSoftcap;
                np.up_cap      = kMlpUpSoftcap;
                np.max_tiles   = tcap;
                np.pad[0]      = gx_swz;

                const uint32_t nv_tg = (nv_f16_bm == 128u) ? 256u
                                     : ((nv_f16_bm == 96u) ? 192u
                                        : ((nv_f16_bm == 64u) ? 128u
                                           : ((nv_f16_bm == 32u) ? 64u : 32u)));
                const MetalPipeline& nv_gu_p =
                    (nv_f16_v2 == NvF16BatchMode::M64R6v3) ? p_nax_nv_moe_gu_f16_64r6v3_
                  : (nv_f16_v2 == NvF16BatchMode::M64R4v2) ? p_nax_nv_moe_gu_f16_64r4v2_
                  : ((nv_f16_bm == 128u) ? p_nax_nv_moe_gu_f16_128_
                     : ((nv_f16_bm == 96u) ? p_nax_nv_moe_gu_f16_96_
                        : ((nv_f16_bm == 64u) ? (nv_f16_m64_hyb ? p_nax_nv_moe_gu_f16_64h_ : p_nax_nv_moe_gu_f16_64_)
                           : ((nv_f16_bm == 32u) ? p_nax_nv_moe_gu_f16_32_ : p_nax_nv_moe_gu_f16_16_))));
                BufferView gu_bufs[11] = {
                    x_half_v, pairs_v, off_v, tiles_v,
                    p.w13.data, p.w13.scales, or_dummy(p.w13.amax, dummy),
                    p.expert_wts, mid_view, tile_map, row_sc_v
                };
                s.dispatch_threadgroups_indirect(nv_gu_p,
                                                 nax_ind.gpu_addr, nv_tg, 1u, 1u,
                                                 gu_bufs, 11u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                np.outer_denom = (p.w2.outer_denom > 0.0f) ? p.w2.outer_denom : kNvfp4OuterDenom;
                const MetalPipeline& nv_dn_p =
                    (nv_f16_v2 == NvF16BatchMode::M64R6v3) ? p_nax_nv_moe_dn_f16_64r6v3_
                  : (nv_f16_v2 == NvF16BatchMode::M64R4v2) ? p_nax_nv_moe_dn_f16_64r4v2_
                  : ((nv_f16_bm == 128u) ? p_nax_nv_moe_dn_f16_128_
                        : ((nv_f16_bm == 96u) ? p_nax_nv_moe_dn_f16_96_
                           : ((nv_f16_bm == 64u) ? (nv_f16_m64_hyb ? p_nax_nv_moe_dn_f16_64h_ : p_nax_nv_moe_dn_f16_64_)
                              : ((nv_f16_bm == 32u) ? p_nax_nv_moe_dn_f16_32_ : p_nax_nv_moe_dn_f16_16_))));
                BufferView dn_bufs[9] = {
                    mid_view, pairs_v, off_v, tiles_v,
                    p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy), ypair_v, tile_map
                };
                s.dispatch_threadgroups_indirect(nv_dn_p,
                                                 nax_ind.gpu_addr + 16ULL, nv_tg, 1u, 1u,
                                                 dn_bufs, 9u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                dispatch_combine(ypair_v, inv_v);
                return;
            }

            // Gather `x [T, H]` -> `x_sorted [valid_pairs, H]` (SKIPPED for direct-gather `use_dg_nv`!)
            if (!use_dg_nv) {
                MoeNaxParams xgp{};
                xgp.num_rows    = p.num_rows;
                xgp.num_experts = E;
                xgp.topk        = K;
                xgp.hidden_size = H;
                BufferView xbufs[4] = {p.mlp_in, pairs_v, off_v, ypair_v};
                s.dispatch_threadgroups(p_moe_gather_x_sorted_, ceil_div(P, 8u), 1u, 1u,
                                        256u, 1u, 1u, xbufs, 4u, &xgp, sizeof(xgp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            if (!is_mx) {
                MoeNaxParams np{};
                np.num_rows    = p.num_rows;
                np.num_experts = E;
                np.topk        = K;
                np.hidden_size = H;
                np.inter_size  = I;
                np.flags       = ((p.w13.amax.size >= uint64_t(E) * 2ULL * sizeof(float)) ? 1u : 0u)
                               | ((gx_swz > 0u) ? 8u : 0u);
                np.outer_denom = (p.w13.outer_denom > 0.0f) ? p.w13.outer_denom : kNvfp4OuterDenom;
                np.gate_cap    = kMlpGateSoftcap;
                np.up_cap      = kMlpUpSoftcap;
                np.max_tiles   = tcap;
                np.pad[0]      = gx_swz;

                const bool use_nv_fast32 = (!use_dg_nv && !use_bm64 && !use_bm16 &&
                                            ((p.num_rows <= 32u && r32_moe_mode_ == R32MoeMode::NaxFastM32) ||
                                             (is_r64_range && r64_moe_mode_ == R64MoeMode::NaxFastM32)));
                const bool bf_128_swz    = use_bm128_nv &&
                                           (prefill_moe_mode_ == PrefillMoeMode::Bf16M128Swz ||
                                            (prefill_moe_mode_ == PrefillMoeMode::Auto && !kV011PrefillMoeLegacy));
                const uint32_t nv_tg = use_bm128_nv ? 256u : (use_bm96_nv ? 192u : (use_bm16 ? 64u : 128u));
                const MetalPipeline& nv_gu_p =
                    (bf_128_swz ? p_nax_nv_moe_gu_128_swz_
                     : (use_bm128_nv ? p_nax_nv_moe_gu_128_
                     : (use_bm96_nv ? p_nax_nv_moe_gu_96_
                        : (use_dg64_nv ? p_nax_nv_moe_gu_dg64_
                           : (use_bm16 ? p_nv_nax_gu_16_
                              : (use_nv_fast32 ? p_nax_nv_moe_gu_fast32_
                                 : (!allow_fast_nv_nax_
                                    ? (use_bm64 ? p_nv_nax_gu_64_ : p_nv_nax_gu_)
                                    : (use_bm64 ? p_nax_nv_moe_gu_64_ : p_nax_nv_moe_gu_32_))))))));
                const MetalPipeline& nv_dn_p =
                    (bf_128_swz ? p_nax_nv_moe_dn_128_swz_
                     : (use_bm128_nv ? p_nax_nv_moe_dn_128_
                     : (use_bm96_nv ? p_nax_nv_moe_dn_96_
                        : (use_dg64_nv ? p_nax_nv_moe_dn_dg64_
                           : (use_bm16 ? p_nv_nax_dn_16_
                              : (use_nv_fast32 ? p_nax_nv_moe_dn_fast32_
                                 : (!allow_fast_nv_nax_
                                    ? (use_bm64 ? p_nv_nax_dn_64_ : p_nv_nax_dn_)
                                    : (use_bm64 ? p_nax_nv_moe_dn_64_ : p_nax_nv_moe_dn_32_))))))));

                BufferView gu_bufs[11] = {
                    use_dg_nv ? p.mlp_in : ypair_v, pairs_v, off_v, tiles_v,
                    p.w13.data, p.w13.scales, or_dummy(p.w13.amax, dummy),
                    p.expert_wts, mid_view, tile_map, dummy
                };
                s.dispatch_threadgroups_indirect(nv_gu_p,
                                                 nax_ind.gpu_addr, nv_tg, 1u, 1u,
                                                 gu_bufs, bf_128_swz ? 11u : 10u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                np.outer_denom = (p.w2.outer_denom > 0.0f) ? p.w2.outer_denom : kNvfp4OuterDenom;
                BufferView dn_bufs[9] = {
                    mid_view, pairs_v, off_v, tiles_v,
                    p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy), ypair_v, tile_map
                };
                s.dispatch_threadgroups_indirect(nv_dn_p,
                                                 nax_ind.gpu_addr + 16ULL, nv_tg, 1u, 1u,
                                                 dn_bufs, 9u, &np, sizeof(np));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                dispatch_combine(ypair_v, inv_v);
                return;
            } else {
                MxMoeNaxParams mp{p.num_rows, E, K, H, I, 0u, kMlpGateSoftcap, kMlpUpSoftcap, tcap, {0, 0, 0}};
                BufferView gu_bufs[9] = {
                    ypair_v, pairs_v, off_v, tiles_v,
                    p.w13.data, p.w13.scales, p.expert_wts, mid_view, tile_map
                };
                const uint32_t mx_tg = use_bm16 ? 64u : 128u;
                s.dispatch_threadgroups_indirect(use_bm64 ? p_mx_nax_gu_64_ : (use_bm16 ? p_mx_nax_gu_16_ : p_mx_nax_gu_),
                                                 nax_ind.gpu_addr, mx_tg, 1u, 1u,
                                                 gu_bufs, 9u, &mp, sizeof(mp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                BufferView dn_bufs[8] = {
                    mid_view, pairs_v, off_v, tiles_v,
                    p.w2.data, p.w2.scales, ypair_v, tile_map
                };
                s.dispatch_threadgroups_indirect(use_bm64 ? p_mx_nax_dn_64_ : (use_bm16 ? p_mx_nax_dn_16_ : p_mx_nax_dn_),
                                                 nax_ind.gpu_addr + 16ULL, mx_tg, 1u, 1u,
                                                 dn_bufs, 8u, &mp, sizeof(mp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                dispatch_combine(ypair_v, inv_v);
                return;
            }
        }
    }

    // B. 1-Row Plain Decode (`R == 1`): 4-SG Split-K NAX `w13_situ_r1` + `w2_r1` (NVFP4) / 100%-Occ SIMT (MXFP8)
    if (p.num_rows == 1u) {
        const uint32_t r1_slot = (aux_ring_idx_++) & 7u;
        const uint64_t yp_r1_bytes = uint64_t(K) * H * sizeof(uint16_t);
        const bool use_w2_r1 = (yp_r1_bytes <= 40960ULL) && (ceil_div(H, 16u) <= 256u);
        BufferView yp_r1 = use_w2_r1
                         ? moe_aux_buf_.view(65536ULL + uint64_t(r1_slot) * 40960ULL, yp_r1_bytes)
                         : dummy;
        BufferView ctr_r1 = use_w2_r1
                          ? moe_aux_buf_.view(32768ULL + uint64_t(r1_slot) * 1024ULL, 1024ULL)
                          : dummy;

        if (!is_mx) {
            MoeSimtParams sp{};
            sp.num_rows    = 1u;
            sp.num_experts = E;
            sp.topk        = K;
            sp.hidden_size = H;
            sp.inter_size  = I;
            sp.flags       = (is_aligned16(p.mlp_in) ? 4u : 0u)
                           | (is_aligned16(p.w13.data) ? 8u : 0u)
                           | ((p.w13.amax.size >= uint64_t(E) * 2ULL * sizeof(float)) ? 16u : 0u);
            sp.outer_denom = (p.w13.outer_denom > 0.0f) ? p.w13.outer_denom : kNvfp4OuterDenom;
            sp.gate_cap    = kMlpGateSoftcap;
            sp.up_cap      = kMlpUpSoftcap;

            BufferView gu_bufs[7] = {
                p.mlp_in, p.expert_ids, p.expert_wts,
                p.w13.data, p.w13.scales, or_dummy(p.w13.amax, dummy), mid_view
            };
            static const bool kLegacyNvR1     = (std::getenv("DYNAMO_NV_R1_LEGACY") != nullptr);
            static const bool kV013MoeLegR1   = (std::getenv("DYNAMO_V013_MOE_LEGACY") != nullptr);
            static const bool kV014MoeLegR1   = (std::getenv("DYNAMO_V014_MOE_LEGACY") != nullptr);
            const bool nv_r1_v014 = (r1_moe_mode_ == R1MoeMode::NvV014H4Lut) ||
                                    (r1_moe_mode_ == R1MoeMode::Auto && !kLegacyNvR1 && !kV013MoeLegR1 && !kV014MoeLegR1);
            const bool nv_r1_p1    = (r1_moe_mode_ == R1MoeMode::NvV013P1) ||
                                     (r1_moe_mode_ == R1MoeMode::Auto && !kLegacyNvR1 && !kV013MoeLegR1);
            const bool nv_r1_ztg128 = (r1_moe_mode_ == R1MoeMode::NvZtg128) ||
                                      (r1_moe_mode_ == R1MoeMode::Auto && !kLegacyNvR1);
            if (nv_r1_v014) {
                s.dispatch_threadgroups(p_nv_w13_r1_v014_h4lut_, K, ceil_div(I, 16u), 1u,
                                        128u, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
            } else if (nv_r1_p1) {
                s.dispatch_threadgroups(p_nv_w13_r1_v013_p1_, K, ceil_div(I, 16u), 1u,
                                        128u, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
            } else {
                s.dispatch_threadgroups(nv_r1_ztg128 ? p_nv_w13_r1_ztg128_ : p_nv_w13_r1_,
                                        K, nv_r1_ztg128 ? ceil_div(I, 16u) : ceil_div(I, 32u), 1u,
                                        nv_r1_ztg128 ? 128u : 256u, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            sp.flags       = (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
            sp.outer_denom = (p.w2.outer_denom > 0.0f) ? p.w2.outer_denom : kNvfp4OuterDenom;
            if (use_w2_r1) {
                BufferView w2_bufs[13] = {
                    mid_view, p.expert_ids, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy),
                    yp_r1, ctr_r1, p.out_moe, dummy, dummy, dummy, dummy, dummy
                };
                const MetalPipeline& w2_p_r1 = nv_r1_v014 ? p_nv_w2_r1_v014_h4lut_
                                                          : (nv_r1_p1 ? p_nv_w2_r1_v013_
                                                                      : (nv_r1_ztg128 ? p_nv_w2_r1_ztg_ : p_nv_w2_r1_));
                s.dispatch_threadgroups(w2_p_r1, K, ceil_div(H, 32u), 1u,
                                        128u, 1u, 1u, w2_bufs, 13u, &sp, sizeof(sp));
            } else {
                BufferView dn_bufs[11] = {
                    mid_view, p.expert_ids, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy),
                    p.out_moe, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups(p_nv_w2_tail_mr_, 1u, ceil_div(H, 16u), 1u,
                                        128u, 1u, 1u, dn_bufs, 11u, &sp, sizeof(sp));
            }
        } else {
            MxMoeSimtParams mp{};
            mp.num_rows    = 1u;
            mp.num_experts = E;
            mp.topk        = K;
            mp.hidden_size = H;
            mp.inter_size  = I;
            mp.flags       = (is_aligned16(p.mlp_in) ? 4u : 0u) | (is_aligned16(p.w13.data) ? 8u : 0u);
            mp.gate_cap    = kMlpGateSoftcap;
            mp.up_cap      = kMlpUpSoftcap;

            BufferView gu_bufs[6] = {
                p.mlp_in, p.expert_ids, p.expert_wts, p.w13.data, p.w13.scales, mid_view
            };
            s.dispatch_threadgroups(p_mx_w13_r1_, K, ceil_div(I, 32u), 1u,
                                    256u, 1u, 1u, gu_bufs, 6u, &mp, sizeof(mp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            mp.flags = (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
            if (use_w2_r1) {
                BufferView w2_bufs[12] = {
                    mid_view, p.expert_ids, p.w2.data, p.w2.scales,
                    yp_r1, ctr_r1, p.out_moe, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups(p_mx_w2_r1_, K, ceil_div(H, 64u), 1u,
                                        128u, 1u, 1u, w2_bufs, 12u, &mp, sizeof(mp));
            } else {
                BufferView dn_bufs[10] = {
                    mid_view, p.expert_ids, p.w2.data, p.w2.scales,
                    p.out_moe, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups(p_mx_w2_tail_mr_, 1u, ceil_div(H, 8u), 1u,
                                        128u, 1u, 1u, dn_bufs, 10u, &mp, sizeof(mp));
            }
        }
        return;
    }

    // C. Multi-Row Rows-Exact Verify (`R = 2..16`) & Continuous Batched Decode / Verify (`R = 17..32` Union32, `R = 33..64` Union64!):
    const uint32_t step_r = (p.num_rows <= 16u) ? 16u : ((p.num_rows <= 32u) ? 32u : 64u);
    for (uint32_t r0 = 0u; r0 < p.num_rows; r0 += step_r) {
        const uint32_t r_chunk = std::min(step_r, p.num_rows - r0);
        const bool use_u64     = (r_chunk > 32u);
        const bool use_u32     = (r_chunk > 16u && r_chunk <= 32u);
        const uint32_t u_slot  = (aux_ring_idx_++) & 7u;
        BufferView union_tbl{};
        BufferView ind_args{};
        if (use_u64) {
            const uint64_t u64_off = 4194304ULL + uint64_t(u_slot) * 49152ULL;
            union_tbl = moe_aux_buf_.view(u64_off, 40976ULL);
            ind_args  = moe_aux_buf_.view(u64_off + 40976ULL, 32ULL); // 16-byte aligned!
        } else if (use_u32) {
            const uint64_t u32_off = 425984ULL + uint64_t(u_slot) * 12288ULL;
            union_tbl = moe_aux_buf_.view(u32_off, 10256ULL);
            ind_args  = moe_aux_buf_.view(u32_off + 10256ULL, 32ULL); // 16-byte aligned!
        } else {
            const uint64_t ring_off = uint64_t(u_slot) * 4096ULL;
            const BufferView u_pool = moe_aux_buf_.view(ring_off, 4096ULL);
            union_tbl = u_pool.slice(0, 3088ULL);
            ind_args  = u_pool.slice(3104ULL, 32ULL); // 16-byte aligned!
        }
        BufferView ctr_u = moe_aux_buf_.view(40960ULL + uint64_t(u_slot) * 1024ULL, 1024ULL);

        BufferView x_sub   = p.mlp_in.slice(uint64_t(r0) * H * sizeof(uint16_t), uint64_t(r_chunk) * H * sizeof(uint16_t));
        BufferView ids_sub = p.expert_ids.slice(uint64_t(r0) * K * sizeof(int32_t), uint64_t(r_chunk) * K * sizeof(int32_t));
        BufferView wts_sub = p.expert_wts.slice(uint64_t(r0) * K * sizeof(float), uint64_t(r_chunk) * K * sizeof(float));
        BufferView mid_sub = p.scratch_mid.slice(uint64_t(r0) * K * I * sizeof(uint16_t), uint64_t(r_chunk) * K * I * sizeof(uint16_t));
        BufferView out_sub = p.out_moe.slice(uint64_t(r0) * H * sizeof(uint16_t), uint64_t(r_chunk) * H * sizeof(uint16_t));

        // v0.7.0 Win 3B: `Hyb4K` (`4.0 KiB` TG SRAM -> 8 TGs/core = 32/32 SGs/core, `half4` weights, zero-barrier `win_cnt==1`,
        // forced `w4` split for `R<=8` -> wins 9/9 `(R, Dist)` cells up to `1.113x` with STRICT 0 bit diffs vs R=1!).
        static const bool kV012R8MoeLegacy = (std::getenv("DYNAMO_V012_R8_MOE_LEGACY") != nullptr);
        static const bool kV013MoeLegR8    = (std::getenv("DYNAMO_V013_MOE_LEGACY") != nullptr);
        static const bool kV014MoeLegR8    = (std::getenv("DYNAMO_V014_MOE_LEGACY") != nullptr);
        static const bool kV016MoeLegR8    = (std::getenv("DYNAMO_V016_MOE_LEGACY") != nullptr);
        const R8MoeMode r8m = (!is_mx && !use_u64 && !use_u32)
            ? ((r8_moe_mode_ == R8MoeMode::Auto)
                   ? (kV012R8MoeLegacy ? ((r_chunk <= 8u) ? R8MoeMode::ZtgForceW4 : R8MoeMode::ZtgAutoSplit)
                                       : ((r_chunk <= 8u) ? (kV013MoeLegR8 ? R8MoeMode::V012W4
                                                                           : (kV014MoeLegR8 ? R8MoeMode::V013NoSplitR4
                                                                                            : ((!kV016MoeLegR8 && r_chunk >= 7u)
                                                                                               ? R8MoeMode::V016H4LutR8
                                                                                               : ((!kV015MoeLegacy && r_chunk >= 4u && r_chunk <= 6u)
                                                                                                  ? R8MoeMode::V015H4LutR6 : R8MoeMode::V014H4LutR4))))
                                                          : R8MoeMode::V012Auto))
                   : r8_moe_mode_)
            : R8MoeMode::Legacy;
        const bool is_v014_r8 = (!is_mx && !use_u64 && !use_u32 &&
                                 (r8m == R8MoeMode::V014H4LutR4 || r8m == R8MoeMode::V015H4LutR6 ||
                                  r8m == R8MoeMode::V016H4LutR8));
        const bool use_v012_r8 = (!is_mx && !use_u64 && !use_u32 &&
                                  (r8m == R8MoeMode::V012NoSplit || r8m == R8MoeMode::V012W4 || r8m == R8MoeMode::V012Auto ||
                                   r8m == R8MoeMode::V013NoSplitR4 || is_v014_r8));
        const bool use_ztg_r8  = (!is_mx && !use_u64 && !use_u32 && r8m != R8MoeMode::Legacy);

        static const bool kLegacyMxUnion = (std::getenv("DYNAMO_MX_UNION_LEGACY") != nullptr);
        const bool mx_uopt_auto = is_mx && !use_u64 && !kLegacyMxUnion &&
                                  (mx_batch_mode_ == MxBatchMode::Auto) &&
                                  !(use_u32 && (r32_moe_mode_ == R32MoeMode::Union32R4 ||
                                                r32_moe_mode_ == R32MoeMode::Union32R8 ||
                                                r32_moe_mode_ == R32MoeMode::Union32W4));
        const bool use_mx_uopt    = is_mx && !use_u64 &&
                                    (mx_batch_mode_ == MxBatchMode::UnionOpt ||
                                     mx_batch_mode_ == MxBatchMode::UnionOptW4 ||
                                     mx_uopt_auto);
        const bool use_mx_uopt_w4 = use_mx_uopt &&
                                    ((mx_batch_mode_ == MxBatchMode::UnionOptW4) ||
                                     (mx_uopt_auto && r_chunk <= 8u));
        uint32_t max_w_ov = 0u;
        if (use_u64) {
            if (r64_moe_mode_ == R64MoeMode::Union64W4 || (is_mx && r64_moe_mode_ == R64MoeMode::Auto)) max_w_ov = 4u;
            else if (r64_moe_mode_ == R64MoeMode::Union64W8) max_w_ov = 8u;
        } else if (use_mx_uopt) {
            if (use_mx_uopt_w4) max_w_ov = 4u;
            else if (!use_u32)  max_w_ov = 16u;
        } else if (use_u32 && r32_moe_mode_ == R32MoeMode::Union32W4) {
            max_w_ov = 4u;
        } else if (use_ztg_r8) {
            if (r8m == R8MoeMode::ZtgNoSplit || r8m == R8MoeMode::V012NoSplit ||
                r8m == R8MoeMode::V013NoSplitR4 || is_v014_r8)                 max_w_ov = 16u;
            else if (r8m == R8MoeMode::ZtgForceW4 || r8m == R8MoeMode::V012W4) max_w_ov = 4u;
        }
        MoeBuildUnionParams bp{r_chunk, E, K, ceil_div(I, 16u), ceil_div(H, 16u), {max_w_ov, 0, 0}};
        BufferView ubufs[3] = {ids_sub, union_tbl, ind_args};
        s.dispatch_threadgroups(use_u64 ? p_moe_build_union64_ : (use_u32 ? p_moe_build_union32_ : p_moe_build_union_),
                                1u, 1u, 1u, 128u, 1u, 1u, ubufs, 3u, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        if (!use_u64 && !use_u32 && !use_ztg_r8 && !use_mx_uopt && r_chunk >= 5u) {
            const uint64_t split_off = 393216ULL + uint64_t((aux_ring_idx_++) & 7u) * 4096ULL;
            BufferView split_tbl = moe_aux_buf_.view(split_off, 3088ULL);
            BufferView split_ind = moe_aux_buf_.view(split_off + 3104ULL, 32ULL);
            BufferView sbufs[3] = {union_tbl, split_tbl, split_ind};
            s.dispatch_threadgroups(p_moe_split_union_w4_, 1u, 1u, 1u, 128u, 1u, 1u, sbufs, 3u, &bp, sizeof(bp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            union_tbl = split_tbl;
            ind_args  = split_ind;
        }

        // Empirical M5 Max ABBA winner for NVFP4 & MXFP8 R=17..32: `union32_r4` (`s_buf[384]`, 6 KiB -> 5 TGs/core,
        // 1.13x-1.35x faster than BM=16/32 NAX, 5.4% faster than `union32_r8`, AND 0-bit-diff rows-exact!).
        const bool u64_r8 = use_u64 && (r64_moe_mode_ == R64MoeMode::Union64R8 || r64_moe_mode_ == R64MoeMode::Union64W8);
        const bool u32_r8 = use_u32 && (r32_moe_mode_ == R32MoeMode::Union32R8);
        if (!is_mx) {
            const MetalPipeline* w13_ptr = nullptr;
            const MetalPipeline* w2_ptr  = nullptr;
            uint32_t u_tg_x = 128u;
            if (use_u64) {
                w13_ptr = u64_r8 ? &p_nv_w13_union64_r8_ : &p_nv_w13_union64_r4_;
                w2_ptr  = u64_r8 ? &p_nv_w2_union64_r8_  : &p_nv_w2_union64_r4_;
            } else if (use_u32) {
                w13_ptr = u32_r8 ? &p_nv_w13_union32_r8_ : &p_nv_w13_union32_r4_;
                w2_ptr  = u32_r8 ? &p_nv_w2_union32_r8_  : &p_nv_w2_union32_r4_;
            } else if (use_v012_r8) {
                if (r8m == R8MoeMode::V016H4LutR8) {
                    w13_ptr = &p_nv_w13_union_v016_h4lut_r8_;
                    w2_ptr  = &p_nv_w2_union_v016_h4lut_r8_;
                } else if (r8m == R8MoeMode::V015H4LutR6) {
                    w13_ptr = &p_nv_w13_union_v015_h4lut_r6_;
                    w2_ptr  = &p_nv_w2_union_v015_h4lut_r6_;
                } else if (r8m == R8MoeMode::V014H4LutR4) {
                    w13_ptr = &p_nv_w13_union_v014_h4lut_r4_;
                    w2_ptr  = &p_nv_w2_union_v014_h4lut_r4_;
                } else if (r8m == R8MoeMode::V013NoSplitR4) {
                    w13_ptr = &p_nv_w13_union_v013_r4_;
                    w2_ptr  = &p_nv_w2_union_v013_r4_;
                } else if (r_chunk <= 4u || r8m == R8MoeMode::V012W4) {
                    w13_ptr = &p_nv_w13_union_v012_r4_;
                    w2_ptr  = &p_nv_w2_union_v012_r4_;
                } else {
                    w13_ptr = &p_nv_w13_union_v012_r8_;
                    w2_ptr  = &p_nv_w2_union_v012_r8_;
                }
            } else if (use_ztg_r8) {
                if (r_chunk <= 4u || r8m == R8MoeMode::ZtgForceW4) {
                    w13_ptr = &p_nv_w13_union_ztg_r4_;
                    w2_ptr  = &p_nv_w2_union_ztg_r4_;
                } else {
                    w13_ptr = &p_nv_w13_union_ztg_r8_;
                    w2_ptr  = &p_nv_w2_union_ztg_r8_;
                }
            } else {
                w13_ptr = (r_chunk <= 4u) ? &p_nv_w13_union_r4_ : ((r_chunk <= 8u) ? &p_nv_w13_union_r8_ : &p_nv_w13_union_);
                w2_ptr  = (r_chunk <= 4u) ? &p_nv_w2_union_r4_  : ((r_chunk <= 8u) ? &p_nv_w2_union_r8_  : &p_nv_w2_union_);
            }
            const MetalPipeline& w13_p = *w13_ptr;
            const MetalPipeline& w2_p  = *w2_ptr;
            MoeSimtParams sp{};
            sp.num_rows    = r_chunk;
            sp.num_experts = E;
            sp.topk        = K;
            sp.hidden_size = H;
            sp.inter_size  = I;
            sp.flags       = (is_aligned16(x_sub) ? 4u : 0u)
                           | (is_aligned16(p.w13.data) ? 8u : 0u)
                           | ((p.w13.amax.size >= uint64_t(E) * 2ULL * sizeof(float)) ? 16u : 0u);
            sp.outer_denom = (p.w13.outer_denom > 0.0f) ? p.w13.outer_denom : kNvfp4OuterDenom;
            sp.gate_cap    = kMlpGateSoftcap;
            sp.up_cap      = kMlpUpSoftcap;

            BufferView gu_bufs[7] = {
                x_sub, wts_sub, union_tbl, p.w13.data, p.w13.scales, or_dummy(p.w13.amax, dummy), mid_sub
            };
            s.dispatch_threadgroups_indirect(w13_p, ind_args.gpu_addr,
                                             u_tg_x, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            sp.flags       = (is_aligned16(mid_sub) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
            sp.outer_denom = (p.w2.outer_denom > 0.0f) ? p.w2.outer_denom : kNvfp4OuterDenom;

            if (has_ypair_space) {
                BufferView yp_sub = p.scratch_mid.slice(mid_bytes + uint64_t(r0) * K * H * sizeof(uint16_t),
                                                        uint64_t(r_chunk) * K * H * sizeof(uint16_t));
                BufferView w2_bufs[14] = {
                    mid_sub, union_tbl, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy),
                    yp_sub, ctr_u, ids_sub, out_sub, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups_indirect(w2_p, ind_args.gpu_addr + 16ULL,
                                                 u_tg_x, 1u, 1u, w2_bufs, 14u, &sp, sizeof(sp));
            } else {
                BufferView dn_bufs[11] = {
                    mid_sub, ids_sub, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy),
                    out_sub, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups(p_nv_w2_tail_mr_, r_chunk, ceil_div(H, 16u), 1u,
                                        128u, 1u, 1u, dn_bufs, 11u, &sp, sizeof(sp));
            }
        } else {
            const MetalPipeline& w13_p = use_u64
                ? (u64_r8 ? p_mx_w13_union64_r8_ : p_mx_w13_union64_r4_)
                : (use_mx_uopt
                    ? (use_u32 ? p_mx_w13_union32_opt_r4_ : p_mx_w13_union_opt_r4_)
                    : (use_u32
                        ? (u32_r8 ? p_mx_w13_union32_r8_ : p_mx_w13_union32_r4_)
                        : ((r_chunk <= 4u) ? p_mx_w13_union_r4_ : ((r_chunk <= 8u) ? p_mx_w13_union_r8_ : p_mx_w13_union_))));
            const MetalPipeline& w2_p  = use_u64
                ? (u64_r8 ? p_mx_w2_union64_r8_  : p_mx_w2_union64_r4_)
                : (use_mx_uopt
                    ? (use_u32 ? p_mx_w2_union32_opt_r4_ : p_mx_w2_union_opt_r4_)
                    : (use_u32
                        ? (u32_r8 ? p_mx_w2_union32_r8_  : p_mx_w2_union32_r4_)
                        : ((r_chunk <= 4u) ? p_mx_w2_union_r4_  : ((r_chunk <= 8u) ? p_mx_w2_union_r8_  : p_mx_w2_union_))));
            MxMoeSimtParams mp{};
            mp.num_rows    = r_chunk;
            mp.num_experts = E;
            mp.topk        = K;
            mp.hidden_size = H;
            mp.inter_size  = I;
            mp.flags       = (is_aligned16(x_sub) ? 4u : 0u) | (is_aligned16(p.w13.data) ? 8u : 0u);
            mp.gate_cap    = kMlpGateSoftcap;
            mp.up_cap      = kMlpUpSoftcap;

            BufferView gu_bufs[6] = {x_sub, wts_sub, union_tbl, p.w13.data, p.w13.scales, mid_sub};
            s.dispatch_threadgroups_indirect(w13_p, ind_args.gpu_addr,
                                             128u, 1u, 1u, gu_bufs, 6u, &mp, sizeof(mp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            mp.flags = (is_aligned16(mid_sub) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
            if (has_ypair_space) {
                BufferView yp_sub = p.scratch_mid.slice(mid_bytes + uint64_t(r0) * K * H * sizeof(uint16_t),
                                                        uint64_t(r_chunk) * K * H * sizeof(uint16_t));
                BufferView w2_bufs[13] = {
                    mid_sub, union_tbl, p.w2.data, p.w2.scales,
                    yp_sub, ctr_u, ids_sub, out_sub, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups_indirect(w2_p, ind_args.gpu_addr + 16ULL,
                                                 64u, 1u, 1u, w2_bufs, 13u, &mp, sizeof(mp));
            } else {
                BufferView dn_bufs[10] = {
                    mid_sub, ids_sub, p.w2.data, p.w2.scales,
                    out_sub, dummy, dummy, dummy, dummy, dummy
                };
                s.dispatch_threadgroups(p_mx_w2_tail_mr_, r_chunk, ceil_div(H, 8u), 1u,
                                        128u, 1u, 1u, dn_bufs, 10u, &mp, sizeof(mp));
            }
        }
        if (r0 + step_r < p.num_rows) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }
}

void MoeDispatcher::set_tree_topology(const int8_t parent[16],
                                      const uint32_t pos_lane[16],
                                      const uint32_t ancestor_mask[16],
                                      uint32_t R) {
    clear_tree_topology();
    if (!parent || !pos_lane || !ancestor_mask || R < 2u || R > 16u) {
        return;
    }
    bool non_linear = false;
    for (uint32_t r = 0; r < R; ++r) {
        const int8_t pr = (parent[r] < 0) ? int8_t(-1) : parent[r];
        const uint32_t pb = static_cast<uint32_t>(static_cast<uint8_t>(pr));
        tree_parent_pk_[r >> 2u] |= (pb << ((r & 3u) * 8u));
        const int8_t lin_pr = (r == 0u) ? int8_t(-1) : static_cast<int8_t>(r - 1u);
        const uint32_t lin_pos = pos_lane[0] + r;
        const uint32_t lin_mask = (1u << (r + 1u)) - 1u;
        if (pr != lin_pr || pos_lane[r] != lin_pos || (ancestor_mask[r] | (1u << r)) != lin_mask) {
            non_linear = true;
        }
    }
    tree_R_ = R;
    tree_active_ = non_linear;
}

void MoeDispatcher::clear_tree_topology() {
    tree_active_ = false;
    tree_R_ = 0u;
    for (uint32_t i = 0; i < 4u; ++i) tree_parent_pk_[i] = 0u;
}

// ============================================================================
// 4. `encode_moe_fused_tail` (`MoeFusedTailDispatch`: Launch 4 w/ Indirect Grid & TAIL=1!)
// ============================================================================
void MoeDispatcher::encode_moe_fused_tail(MetalCommandStream& s, const MoeFusedTailDispatch& p) {
    if (p.num_rows == 0) return;
    const BufferView dummy = dummy_buf_.view(0, 256);
    const bool is_mx = (p.w13.quant_kind == QuantKind::MXFP8_G32);
    const uint32_t H = kHiddenSize;
    const uint32_t I = kIntermediateSize;
    const uint32_t E = kNumExperts;
    const uint32_t K = kTopKExperts;
    const uint32_t R = std::min(p.num_rows, 64u);
    const bool use_u64 = (R > 32u);
    const bool use_u32 = (R > 16u && R <= 32u);

    const uint32_t ring_rows = (p.mlp_conv_ring.size >= 3ULL * H * sizeof(uint16_t))
                             ? uint32_t(p.mlp_conv_ring.size / (H * sizeof(uint16_t)))
                             : std::max(19u, R + 3u);

    const uint64_t mid_bytes   = uint64_t(R) * K * I * sizeof(uint16_t);
    const uint64_t ypair_bytes = uint64_t(R) * K * H * sizeof(uint16_t);
    const bool has_ypair_space = (R > 1u) && (p.scratch_mid.size >= mid_bytes + ypair_bytes);
    const BufferView mid_view  = p.scratch_mid.slice(0, std::min(p.scratch_mid.size, mid_bytes));

    const bool has_tree_conv = tree_active_ && (R == tree_R_) && (R >= 2u) && (R <= 16u);
    const uint32_t tail_flags = (p.fuse_tail ? 1u : 0u) |
                                (p.is_block_first ? 2u : 0u) |
                                ((p.fuse_tail && has_tree_conv) ? 32u : 0u);

    // EXL3 2.5 bpw single-codebook `mcg` fused-tail decode/verify path (16 SGs + fused last-TG TAIL=1!)
    if (is_exl3(p.w13.quant_kind)) {
        is_exl3_model_ = true;
        const bool w13_k3 = (p.w13.quant_kind == QuantKind::EXL3_MCG_K3);
        const bool w2_k3  = (p.w2.quant_kind  == QuantKind::EXL3_MCG_K3);

        static const bool kLegacyExl3UnionTail = (std::getenv("DYNAMO_LEGACY_EXL3_UNION") != nullptr);
        static const bool kExl3FusedHadTailEnv = []() -> bool {
            if (std::getenv("DYNAMO_V010_EXL3_HAD_LEGACY") != nullptr) return false;
            if (const char* s = std::getenv("DYNAMO_EXL3_FUSED_HAD")) return std::atoi(s) != 0;
            return true;
        }();
        const bool is_exl3_u_force =
            (exl3_batch_mode_ == Exl3BatchMode::UnionOpt ||
             exl3_batch_mode_ == Exl3BatchMode::UnionPrep145 ||
             exl3_batch_mode_ == Exl3BatchMode::UnionFhadOff);
        const bool use_u_opt = (R > 1u) &&
                               (is_exl3_u_force ||
                                (!kLegacyExl3UnionTail && exl3_batch_mode_ == Exl3BatchMode::Auto));
        const bool exl3_v010_en =
            ((H & 127u) == 0u) &&
            ((exl3_batch_mode_ == Exl3BatchMode::UnionPrep145) ||
             (kExl3FusedHadTailEnv &&
              exl3_batch_mode_ != Exl3BatchMode::UnionFhadOff &&
              exl3_batch_mode_ != Exl3BatchMode::Legacy));
        const bool use_r1_fhad = (R == 1u) && exl3_v010_en && (H <= 2304u);
        const bool use_prep1   = (R > 1u) && use_u_opt && !use_u64 && !use_u32 && exl3_v010_en;

        Exl3SimtParams ep{};
        ep.num_rows    = R;
        ep.num_experts = E;
        ep.topk        = K;
        ep.hidden_size = H;
        ep.inter_size  = I;
        ep.pos0        = p.pos0;
        ep.ring_rows   = ring_rows;
        ep.num_blocks  = p.num_blocks;
        ep.flags       = tail_flags;
        ep.gate_cap    = kMlpGateSoftcap;
        ep.up_cap      = kMlpUpSoftcap;
        if (has_tree_conv) {
            for (uint32_t i = 0; i < 4u; ++i) ep.tree_parent[i] = tree_parent_pk_[i];
        }

        if (R == 1u) {
            if (use_r1_fhad) {
                BufferView gu_bufs[8] = {
                    p.mlp_in, p.w13.amax, p.expert_ids, p.expert_wts,
                    p.w13.data, p.w13.scales, p.w2.amax, mid_view
                };
                s.dispatch_threadgroups(w13_k3 ? p_exl3_w13_r1_k3_fhad_ : p_exl3_w13_r1_k2_fhad_,
                                        K, I / 128u, 1u, 512u, 1u, 1u, gu_bufs, 8u, &ep, sizeof(ep));
            } else {
                BufferView x_rot_v{};
                if (!alloc_nax_scratch(s, 2ULL * H * sizeof(uint16_t), 0ULL, &x_rot_v, nullptr)) return;
                Exl3HadInParams hp{1u, H, {0u, 0u}};
                BufferView hbufs[3] = {p.mlp_in, p.w13.amax, x_rot_v};
                s.dispatch_threadgroups(p_exl3_had128_in_dual_, H / 128u, 1u, 2u,
                                        32u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                BufferView gu_bufs[7] = {
                    x_rot_v, p.expert_ids, p.expert_wts,
                    p.w13.data, p.w13.scales, p.w2.amax, mid_view
                };
                s.dispatch_threadgroups(w13_k3 ? p_exl3_w13_r1_k3_ : p_exl3_w13_r1_k2_,
                                        K, I / 128u, 1u, 512u, 1u, 1u, gu_bufs, 7u, &ep, sizeof(ep));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const uint32_t r1_slot = (aux_ring_idx_++) & 7u;
            BufferView yp_r1  = moe_aux_buf_.view(65536ULL + uint64_t(r1_slot) * 40960ULL,
                                                  uint64_t(K) * H * sizeof(uint16_t));
            BufferView ctr_r1 = moe_aux_buf_.view(32768ULL + uint64_t(r1_slot) * 1024ULL, 1024ULL);
            BufferView dn_bufs[12] = {
                mid_view, p.expert_ids, p.w2.data, p.w2.scales,
                yp_r1, ctr_r1, or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            s.dispatch_threadgroups(w2_k3 ? p_exl3_w2_r1_k3_ : p_exl3_w2_r1_k2_,
                                    K, H / 128u, 1u, 256u, 1u, 1u, dn_bufs, 12u, &ep, sizeof(ep));
            return;
        }

        // v0.13.0 / v0.16.0 98d Pre-Built Indirect Union EXL3 (`R=4..8` in v0.16, ZERO `prep_had128_union` dispatch, STRICT 0-bit-diff vs R=1!)
        static const bool kV013Exl3TailLeg = (std::getenv("DYNAMO_V013_EXL3_LEGACY") != nullptr);
        static const bool kV016Exl3TailLeg = (std::getenv("DYNAMO_V016_EXL3_LEGACY") != nullptr);
        const uint32_t exl3_ind98_min_r    = kV016Exl3TailLeg ? 5u : 4u;
        const bool exl3_ind98_auto = (exl3_batch_mode_ == Exl3BatchMode::Auto) && !kV013Exl3TailLeg &&
                                     !kLegacyExl3UnionTail && exl3_v010_en && (R >= exl3_ind98_min_r && R <= 8u);
        if ((exl3_batch_mode_ == Exl3BatchMode::V013UnionInd98 || exl3_ind98_auto) &&
            R >= 2u && R <= 16u && ((H & 127u) == 0u) && ((I & 127u) == 0u) &&
            p.union_table.valid() && p.indirect_grid_gpu_addr != 0ULL) {
            const uint32_t u_slot = (aux_ring_idx_++) & 7u;
            BufferView ctr_u = moe_aux_buf_.view(40960ULL + uint64_t(u_slot) * 1024ULL, 1024ULL);
            BufferView gu_bufs[8] = {
                p.mlp_in, p.w13.amax, p.expert_wts, p.union_table,
                p.w13.data, p.w13.scales, p.w2.amax, mid_view
            };
            s.dispatch_threadgroups_indirect(w13_k3 ? p_exl3_w13_union_ind_k3_ : p_exl3_w13_union_ind_k2_,
                                             p.indirect_grid_gpu_addr, 512u, 1u, 1u,
                                             gu_bufs, 8u, &ep, sizeof(ep));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            BufferView yp_view{};
            if (has_ypair_space) {
                yp_view = p.scratch_mid.slice(mid_bytes, ypair_bytes);
            } else if (!alloc_nax_scratch(s, ypair_bytes, 0ULL, &yp_view, nullptr)) {
                return;
            }
            BufferView dn_bufs[13] = {
                mid_view, p.union_table, p.w2.data, p.w2.scales,
                yp_view, ctr_u, p.expert_ids, or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            s.dispatch_threadgroups_indirect(w2_k3 ? p_exl3_w2_union_ind_k3_ : p_exl3_w2_union_ind_k2_,
                                             p.indirect_grid_gpu_addr + 16ULL, 256u, 1u, 1u, dn_bufs, 13u, &ep, sizeof(ep));
            return;
        }

        const uint32_t u_slot = (aux_ring_idx_++) & 7u;
        BufferView ctr_u = moe_aux_buf_.view(40960ULL + uint64_t(u_slot) * 1024ULL, 1024ULL);
        BufferView exl_union{};
        BufferView x_rot_v{};
        uint64_t   exl_ind_addr = 0ULL;
        if (!alloc_nax_scratch(s, 2ULL * uint64_t(R) * H * sizeof(uint16_t), 0ULL, &x_rot_v, nullptr)) return;

        if (use_prep1) {
            const uint64_t ring_off = uint64_t(u_slot) * 4096ULL;
            BufferView u_pool = moe_aux_buf_.view(ring_off, 4096ULL);
            exl_union = u_pool.slice(0, 3088ULL);
            BufferView exl_ind = u_pool.slice(3104ULL, 32ULL);
            struct { uint32_t r, e, k, h, gy13, gy2, mw, pad; } pp{R, E, K, H, I / 128u, H / 128u, 4u, 0u};
            BufferView pbufs[6] = {p.mlp_in, p.w13.amax, x_rot_v, p.expert_ids, exl_union, exl_ind};
            s.dispatch_threadgroups(p_exl3_prep_had128_union_, 1u + (H / 128u) * ceil_div(R, 8u), 1u, 1u,
                                    256u, 1u, 1u, pbufs, 6u, &pp, sizeof(pp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            exl_ind_addr = exl_ind.gpu_addr;
        } else {
            Exl3HadInParams hp{R, H, {0u, 0u}};
            BufferView hbufs[3] = {p.mlp_in, p.w13.amax, x_rot_v};
            if (use_u_opt) {
                s.dispatch_threadgroups(p_exl3_had128_in_dual_vec_, H / 128u, ceil_div(R, 8u), 1u,
                                        256u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
            } else {
                s.dispatch_threadgroups(p_exl3_had128_in_dual_, H / 128u, R, 2u,
                                        32u, 1u, 1u, hbufs, 3u, &hp, sizeof(hp));
            }
            BufferView exl_ind{};
            if (use_u64) {
                const uint64_t u64_off = 4194304ULL + uint64_t(u_slot) * 49152ULL;
                exl_union = moe_aux_buf_.view(u64_off, 40976ULL);
                exl_ind   = moe_aux_buf_.view(u64_off + 40976ULL, 32ULL);
            } else if (use_u32) {
                const uint64_t u32_off = 425984ULL + uint64_t(u_slot) * 12288ULL;
                exl_union = moe_aux_buf_.view(u32_off, 10256ULL);
                exl_ind   = moe_aux_buf_.view(u32_off + 10256ULL, 32ULL);
            } else {
                const uint64_t ring_off = uint64_t(u_slot) * 4096ULL;
                BufferView u_pool       = moe_aux_buf_.view(ring_off, 4096ULL);
                exl_union = u_pool.slice(0, 3088ULL);
                exl_ind   = u_pool.slice(3104ULL, 32ULL);
            }
            MoeBuildUnionParams bp{R, E, K, I / 128u, H / 128u, {(use_u64 || use_u32 || use_u_opt) ? 4u : 0u, 0u, 0u}};
            BufferView ubufs[3] = {p.expert_ids, exl_union, exl_ind};
            s.dispatch_threadgroups(use_u64 ? p_moe_build_union64_ : (use_u32 ? p_moe_build_union32_ : p_moe_build_union_),
                                    1u, 1u, 1u, 128u, 1u, 1u, ubufs, 3u, &bp, sizeof(bp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            exl_ind_addr = exl_ind.gpu_addr;
        }

        const MetalPipeline& w13_p = use_u_opt
            ? (use_u64 ? (w13_k3 ? p_exl3_w13_union64_8sg_k3_r4_ : p_exl3_w13_union64_8sg_k2_r4_)
                       : (use_u32 ? (w13_k3 ? p_exl3_w13_union32_8sg_k3_r4_ : p_exl3_w13_union32_8sg_k2_r4_)
                                  : (w13_k3 ? p_exl3_w13_union_8sg_k3_r4_   : p_exl3_w13_union_8sg_k2_r4_)))
            : (use_u64
                ? (w13_k3 ? p_exl3_w13_union64_k3_r4_ : p_exl3_w13_union64_k2_r4_)
                : (use_u32
                    ? (w13_k3 ? p_exl3_w13_union32_k3_r4_ : p_exl3_w13_union32_k2_r4_)
                    : (w13_k3 ? p_exl3_w13_union_k3_r4_   : p_exl3_w13_union_k2_r4_)));
        const MetalPipeline& w2_p  = use_u_opt
            ? (use_u64 ? (w2_k3  ? p_exl3_w2_union64_opt_k3_r4_  : p_exl3_w2_union64_opt_k2_r4_)
                       : (use_u32 ? (w2_k3  ? p_exl3_w2_union32_opt_k3_r4_  : p_exl3_w2_union32_opt_k2_r4_)
                                  : (w2_k3  ? p_exl3_w2_union_opt_k3_r4_    : p_exl3_w2_union_opt_k2_r4_)))
            : (use_u64
                ? (w2_k3  ? p_exl3_w2_union64_k3_r4_  : p_exl3_w2_union64_k2_r4_)
                : (use_u32
                    ? (w2_k3  ? p_exl3_w2_union32_k3_r4_  : p_exl3_w2_union32_k2_r4_)
                    : (w2_k3  ? p_exl3_w2_union_k3_r4_    : p_exl3_w2_union_k2_r4_)));

        BufferView gu_bufs[7] = {x_rot_v, p.expert_wts, exl_union, p.w13.data, p.w13.scales, p.w2.amax, mid_view};
        s.dispatch_threadgroups_indirect(w13_p, exl_ind_addr, use_u_opt ? 256u : 512u, 1u, 1u, gu_bufs, 7u, &ep, sizeof(ep));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        BufferView yp_view{};
        if (has_ypair_space) {
            yp_view = p.scratch_mid.slice(mid_bytes, ypair_bytes);
        } else if (!alloc_nax_scratch(s, ypair_bytes, 0ULL, &yp_view, nullptr)) {
            return;
        }
        BufferView dn_bufs[13] = {
            mid_view, exl_union, p.w2.data, p.w2.scales,
            yp_view, ctr_u, p.expert_ids, or_dummy(p.partial, dummy),
            or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
            or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
        };
        s.dispatch_threadgroups_indirect(w2_p, exl_ind_addr + 16ULL, 256u, 1u, 1u, dn_bufs, 13u, &ep, sizeof(ep));
        return;
    }

    BufferView union_tbl = p.union_table;
    uint64_t   ind_addr  = p.indirect_grid_gpu_addr;

    // For R > 32 (UnionEntry64) / R = 17..32 (UnionEntry32) build into internal aux ring;
    // for R = 2..16 keep caller's pre-built `union_table` (with fallback if omitted) + Hyb4K w4 split!
    static const bool kV012R8MoeLegacy = (std::getenv("DYNAMO_V012_R8_MOE_LEGACY") != nullptr);
    static const bool kV013MoeLegTail  = (std::getenv("DYNAMO_V013_MOE_LEGACY") != nullptr);
    static const bool kV014MoeLegTail  = (std::getenv("DYNAMO_V014_MOE_LEGACY") != nullptr);
    static const bool kV015MoeLegTail  = (std::getenv("DYNAMO_V015_MOE_LEGACY") != nullptr);
    static const bool kV016MoeLegTail  = (std::getenv("DYNAMO_V016_MOE_LEGACY") != nullptr);
    const R8MoeMode r8m = (!is_mx && !use_u64 && !use_u32 && R > 1u)
        ? ((r8_moe_mode_ == R8MoeMode::Auto)
               ? (kV012R8MoeLegacy ? ((R <= 8u) ? R8MoeMode::ZtgForceW4 : R8MoeMode::ZtgAutoSplit)
                                   : ((R <= 8u) ? (kV013MoeLegTail ? R8MoeMode::V012W4
                                                                   : (kV014MoeLegTail ? R8MoeMode::V013NoSplitR4
                                                                                      : ((!kV016MoeLegTail && R >= 7u)
                                                                                         ? R8MoeMode::V016H4LutR8
                                                                                         : ((!kV015MoeLegTail && R >= 4u && R <= 6u)
                                                                                            ? R8MoeMode::V015H4LutR6 : R8MoeMode::V014H4LutR4))))
                                                : R8MoeMode::V012Auto))
               : r8_moe_mode_)
        : R8MoeMode::Legacy;
    const bool is_v014_r8_tail = (!is_mx && !use_u64 && !use_u32 && R > 1u &&
                                  (r8m == R8MoeMode::V014H4LutR4 || r8m == R8MoeMode::V015H4LutR6 ||
                                   r8m == R8MoeMode::V016H4LutR8));
    const bool use_v012_r8 = (!is_mx && !use_u64 && !use_u32 && R > 1u &&
                              (r8m == R8MoeMode::V012NoSplit || r8m == R8MoeMode::V012W4 || r8m == R8MoeMode::V012Auto ||
                               r8m == R8MoeMode::V013NoSplitR4 || is_v014_r8_tail));
    const bool use_ztg_r8  = (!is_mx && !use_u64 && !use_u32 && R > 1u && r8m != R8MoeMode::Legacy);
    static const bool kLegacyMxUnionTail = (std::getenv("DYNAMO_MX_UNION_LEGACY") != nullptr);
    const bool use_mx_uopt_tail = is_mx && !use_u64 && R > 1u &&
        (mx_batch_mode_ == MxBatchMode::UnionOpt ||
         mx_batch_mode_ == MxBatchMode::UnionOptW4 ||
         (!kLegacyMxUnionTail && mx_batch_mode_ == MxBatchMode::Auto));
    const bool use_mx_uopt_w4_tail = use_mx_uopt_tail &&
        ((mx_batch_mode_ == MxBatchMode::UnionOptW4) ||
         (mx_batch_mode_ == MxBatchMode::Auto && R <= 8u));
    const uint32_t gy_w13 = ceil_div(I, 16u);
    const uint32_t gy_w2  = ceil_div(H, 16u);
    uint32_t u16_max_w_ov = 0u;
    if (use_ztg_r8) {
        if (r8m == R8MoeMode::ZtgNoSplit || r8m == R8MoeMode::V012NoSplit ||
            r8m == R8MoeMode::V013NoSplitR4 || is_v014_r8_tail)             u16_max_w_ov = 16u;
        else if (r8m == R8MoeMode::ZtgForceW4 || r8m == R8MoeMode::V012W4)  u16_max_w_ov = 4u;
    } else if (use_mx_uopt_tail) {
        u16_max_w_ov = use_mx_uopt_w4_tail ? 4u : 16u;
    }

    bool built_local_u16 = false;
    if (use_u64) {
        const uint32_t u_slot  = (aux_ring_idx_++) & 7u;
        const uint64_t u64_off = 4194304ULL + uint64_t(u_slot) * 49152ULL;
        union_tbl = moe_aux_buf_.view(u64_off, 40976ULL);
        BufferView ind_v = moe_aux_buf_.view(u64_off + 40976ULL, 32ULL);
        ind_addr = ind_v.gpu_addr;
        MoeBuildUnionParams bp{R, E, K, ceil_div(I, 16u), ceil_div(H, 16u), {0, 0, 0}};
        BufferView ubufs[3] = {p.expert_ids, union_tbl, ind_v};
        s.dispatch_threadgroups(p_moe_build_union64_, 1u, 1u, 1u, 128u, 1u, 1u, ubufs, 3u, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (use_u32) {
        const uint32_t u_slot  = (aux_ring_idx_++) & 7u;
        const uint64_t u32_off = 425984ULL + uint64_t(u_slot) * 12288ULL;
        union_tbl = moe_aux_buf_.view(u32_off, 10256ULL);
        BufferView ind_v = moe_aux_buf_.view(u32_off + 10256ULL, 32ULL);
        ind_addr = ind_v.gpu_addr;
        const uint32_t u32_max_w_ov = use_mx_uopt_w4_tail ? 4u : 0u;
        MoeBuildUnionParams bp{R, E, K, ceil_div(I, 16u), ceil_div(H, 16u), {u32_max_w_ov, 0, 0}};
        BufferView ubufs[3] = {p.expert_ids, union_tbl, ind_v};
        s.dispatch_threadgroups(p_moe_build_union32_, 1u, 1u, 1u, 128u, 1u, 1u, ubufs, 3u, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (R > 1u && (!union_tbl.valid() || ind_addr == 0ULL)) {
        const uint64_t ring_off = uint64_t((aux_ring_idx_++) & 7u) * 4096ULL;
        union_tbl = moe_aux_buf_.view(ring_off, 3088ULL);
        BufferView ind_v = moe_aux_buf_.view(ring_off + 3104ULL, 32ULL);
        ind_addr = ind_v.gpu_addr;
        MoeBuildUnionParams bp{R, E, K, gy_w13, gy_w2, {u16_max_w_ov, 0, 0}};
        BufferView ubufs[3] = {p.expert_ids, union_tbl, ind_v};
        s.dispatch_threadgroups(p_moe_build_union_, 1u, 1u, 1u, 128u, 1u, 1u, ubufs, 3u, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        built_local_u16 = true;
    }
    const bool need_split_prebuilt = (!use_u64 && !use_u32 && union_tbl.valid() && ind_addr != 0ULL) &&
        ((!use_ztg_r8 && !use_mx_uopt_tail && R >= 5u) ||
         (use_ztg_r8 && !built_local_u16 && R >= 5u &&
          r8m != R8MoeMode::ZtgNoSplit && r8m != R8MoeMode::V012NoSplit &&
          r8m != R8MoeMode::V013NoSplitR4 && !is_v014_r8_tail) ||
         (use_mx_uopt_tail && !built_local_u16 && R >= 5u && use_mx_uopt_w4_tail));
    if (need_split_prebuilt) {
        // Split UnionTable entries with >4 rows (`U <= 24`) / >8 rows (`U <= 44`) into parallel chunks (< 1.5 us)!
        const uint64_t split_off = 393216ULL + uint64_t((aux_ring_idx_++) & 7u) * 4096ULL;
        BufferView split_tbl = moe_aux_buf_.view(split_off, 3088ULL);
        BufferView split_ind = moe_aux_buf_.view(split_off + 3104ULL, 32ULL);
        MoeBuildUnionParams bp{R, E, K, gy_w13, gy_w2, {u16_max_w_ov, 0, 0}};
        BufferView sbufs[3] = {union_tbl, split_tbl, split_ind};
        s.dispatch_threadgroups(p_moe_split_union_w4_, 1u, 1u, 1u, 128u, 1u, 1u, sbufs, 3u, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        union_tbl = split_tbl;
        ind_addr  = split_ind.gpu_addr;
    }

    if (!is_mx) {
        MoeSimtParams sp{};
        sp.num_rows    = R;
        sp.num_experts = E;
        sp.topk        = K;
        sp.hidden_size = H;
        sp.inter_size  = I;
        sp.pos0        = p.pos0;
        sp.ring_rows   = ring_rows;
        sp.num_blocks  = p.num_blocks;
        sp.flags       = tail_flags
                       | (is_aligned16(p.mlp_in) ? 4u : 0u)
                       | (is_aligned16(p.w13.data) ? 8u : 0u)
                       | ((p.w13.amax.size >= uint64_t(E) * 2ULL * sizeof(float)) ? 16u : 0u);
        sp.outer_denom = (p.w13.outer_denom > 0.0f) ? p.w13.outer_denom : kNvfp4OuterDenom;
        sp.gate_cap    = kMlpGateSoftcap;
        sp.up_cap      = kMlpUpSoftcap;
        if (has_tree_conv) {
            for (uint32_t i = 0; i < 4u; ++i) sp.tree_parent[i] = tree_parent_pk_[i];
        }

        if (R == 1u) {
            const uint32_t r1_slot  = (aux_ring_idx_++) & 7u;
            static const bool kLegacyNvR1Tail = (std::getenv("DYNAMO_NV_R1_LEGACY") != nullptr);
            static const bool kV013MoeLegR1T  = (std::getenv("DYNAMO_V013_MOE_LEGACY") != nullptr);
            static const bool kV014MoeLegR1T  = (std::getenv("DYNAMO_V014_MOE_LEGACY") != nullptr);
            const bool nv_r1_v014  = (r1_moe_mode_ == R1MoeMode::NvV014H4Lut) ||
                                     (r1_moe_mode_ == R1MoeMode::Auto && !kLegacyNvR1Tail && !kV013MoeLegR1T && !kV014MoeLegR1T);
            const bool nv_r1_p1    = (r1_moe_mode_ == R1MoeMode::NvV013P1) ||
                                     (r1_moe_mode_ == R1MoeMode::Auto && !kLegacyNvR1Tail && !kV013MoeLegR1T);
            const bool nv_r1_ztg128 = (r1_moe_mode_ == R1MoeMode::NvZtg128) ||
                                      (r1_moe_mode_ == R1MoeMode::Auto && !kLegacyNvR1Tail);
            BufferView gu_bufs[7] = {
                p.mlp_in, p.expert_ids, p.expert_wts,
                p.w13.data, p.w13.scales, or_dummy(p.w13.amax, dummy), mid_view
            };
            if (nv_r1_v014) {
                s.dispatch_threadgroups(p_nv_w13_r1_v014_h4lut_, K, ceil_div(I, 16u), 1u,
                                        128u, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
            } else if (nv_r1_p1) {
                s.dispatch_threadgroups(p_nv_w13_r1_v013_p1_, K, ceil_div(I, 16u), 1u,
                                        128u, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
            } else {
                s.dispatch_threadgroups(nv_r1_ztg128 ? p_nv_w13_r1_ztg128_ : p_nv_w13_r1_,
                                        K, nv_r1_ztg128 ? ceil_div(I, 16u) : ceil_div(I, 32u), 1u,
                                        nv_r1_ztg128 ? 128u : 256u, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            BufferView yp_r1  = moe_aux_buf_.view(65536ULL + uint64_t(r1_slot) * 40960ULL,
                                                  uint64_t(K) * H * sizeof(uint16_t));
            BufferView ctr_r1 = moe_aux_buf_.view(32768ULL + uint64_t(r1_slot) * 1024ULL, 1024ULL);
            sp.flags       = tail_flags | (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
            sp.outer_denom = (p.w2.outer_denom > 0.0f) ? p.w2.outer_denom : kNvfp4OuterDenom;
            BufferView w2_bufs[13] = {
                mid_view, p.expert_ids, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy),
                yp_r1, ctr_r1, or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            const MetalPipeline& w2_p_r1 = nv_r1_v014 ? p_nv_w2_r1_v014_h4lut_
                                                      : (nv_r1_p1 ? p_nv_w2_r1_v013_
                                                                  : (nv_r1_ztg128 ? p_nv_w2_r1_ztg_ : p_nv_w2_r1_));
            s.dispatch_threadgroups(w2_p_r1, K, ceil_div(H, 32u), 1u,
                                    128u, 1u, 1u, w2_bufs, 13u, &sp, sizeof(sp));
            return;
        }

        const MetalPipeline* w13_ptr = nullptr;
        const MetalPipeline* w2_ptr  = nullptr;
        uint32_t u_tg_x = 128u;
        if (use_u64) {
            w13_ptr = &p_nv_w13_union64_r4_;
            w2_ptr  = &p_nv_w2_union64_r4_;
        } else if (use_u32) {
            w13_ptr = &p_nv_w13_union32_r4_;
            w2_ptr  = &p_nv_w2_union32_r4_;
        } else if (use_v012_r8) {
            if (r8m == R8MoeMode::V016H4LutR8) {
                w13_ptr = &p_nv_w13_union_v016_h4lut_r8_;
                w2_ptr  = &p_nv_w2_union_v016_h4lut_r8_;
            } else if (r8m == R8MoeMode::V015H4LutR6) {
                w13_ptr = &p_nv_w13_union_v015_h4lut_r6_;
                w2_ptr  = &p_nv_w2_union_v015_h4lut_r6_;
            } else if (r8m == R8MoeMode::V014H4LutR4) {
                w13_ptr = &p_nv_w13_union_v014_h4lut_r4_;
                w2_ptr  = &p_nv_w2_union_v014_h4lut_r4_;
            } else if (r8m == R8MoeMode::V013NoSplitR4) {
                w13_ptr = &p_nv_w13_union_v013_r4_;
                w2_ptr  = &p_nv_w2_union_v013_r4_;
            } else if (R <= 4u || r8m == R8MoeMode::V012W4) {
                w13_ptr = &p_nv_w13_union_v012_r4_;
                w2_ptr  = &p_nv_w2_union_v012_r4_;
            } else {
                w13_ptr = &p_nv_w13_union_v012_r8_;
                w2_ptr  = &p_nv_w2_union_v012_r8_;
            }
        } else if (use_ztg_r8) {
            if (R <= 4u || r8m == R8MoeMode::ZtgForceW4) {
                w13_ptr = &p_nv_w13_union_ztg_r4_;
                w2_ptr  = &p_nv_w2_union_ztg_r4_;
            } else {
                w13_ptr = &p_nv_w13_union_ztg_r8_;
                w2_ptr  = &p_nv_w2_union_ztg_r8_;
            }
        } else {
            w13_ptr = (R <= 4u) ? &p_nv_w13_union_r4_ : ((R <= 8u) ? &p_nv_w13_union_r8_ : &p_nv_w13_union_);
            w2_ptr  = (R <= 4u) ? &p_nv_w2_union_r4_  : ((R <= 8u) ? &p_nv_w2_union_r8_  : &p_nv_w2_union_);
        }
        const MetalPipeline& w13_p = *w13_ptr;
        const MetalPipeline& w2_p  = *w2_ptr;
        BufferView gu_bufs[7] = {
            p.mlp_in, p.expert_wts, union_tbl,
            p.w13.data, p.w13.scales, or_dummy(p.w13.amax, dummy), mid_view
        };
        s.dispatch_threadgroups_indirect(w13_p, ind_addr,
                                         u_tg_x, 1u, 1u, gu_bufs, 7u, &sp, sizeof(sp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        sp.flags       = tail_flags | (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
        sp.outer_denom = (p.w2.outer_denom > 0.0f) ? p.w2.outer_denom : kNvfp4OuterDenom;

        if (has_ypair_space) {
            const uint32_t u_slot = (aux_ring_idx_++) & 7u;
            BufferView ctr_u   = moe_aux_buf_.view(40960ULL + uint64_t(u_slot) * 1024ULL, 1024ULL);
            BufferView yp_view = p.scratch_mid.slice(mid_bytes, ypair_bytes);
            BufferView w2_bufs[14] = {
                mid_view, union_tbl, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy),
                yp_view, ctr_u, p.expert_ids, or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            s.dispatch_threadgroups_indirect(w2_p, ind_addr + 16ULL,
                                             u_tg_x, 1u, 1u, w2_bufs, 14u, &sp, sizeof(sp));
        } else {
            BufferView dn_bufs[11] = {
                mid_view, p.expert_ids, p.w2.data, p.w2.scales, or_dummy(p.w2.amax, dummy),
                or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            s.dispatch_threadgroups(p_nv_w2_tail_mr_, p.fuse_tail ? 1u : R, ceil_div(H, 16u), 1u,
                                    128u, 1u, 1u, dn_bufs, 11u, &sp, sizeof(sp));
        }
    } else {
        MxMoeSimtParams mp{};
        mp.num_rows    = R;
        mp.num_experts = E;
        mp.topk        = K;
        mp.hidden_size = H;
        mp.inter_size  = I;
        mp.pos0        = p.pos0;
        mp.ring_rows   = ring_rows;
        mp.num_blocks  = p.num_blocks;
        mp.flags       = tail_flags | (is_aligned16(p.mlp_in) ? 4u : 0u) | (is_aligned16(p.w13.data) ? 8u : 0u);
        mp.gate_cap    = kMlpGateSoftcap;
        mp.up_cap      = kMlpUpSoftcap;
        if (has_tree_conv) {
            for (uint32_t i = 0; i < 4u; ++i) mp.tree_parent[i] = tree_parent_pk_[i];
        }

        if (R == 1u) {
            const uint32_t r1_slot = (aux_ring_idx_++) & 7u;
            BufferView gu_bufs[6] = {
                p.mlp_in, p.expert_ids, p.expert_wts, p.w13.data, p.w13.scales, mid_view
            };
            s.dispatch_threadgroups(p_mx_w13_r1_, K, ceil_div(I, 32u), 1u,
                                    256u, 1u, 1u, gu_bufs, 6u, &mp, sizeof(mp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            BufferView yp_r1  = moe_aux_buf_.view(65536ULL + uint64_t(r1_slot) * 40960ULL,
                                                  uint64_t(K) * H * sizeof(uint16_t));
            BufferView ctr_r1 = moe_aux_buf_.view(32768ULL + uint64_t(r1_slot) * 1024ULL, 1024ULL);
            mp.flags = tail_flags | (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
            BufferView w2_bufs[12] = {
                mid_view, p.expert_ids, p.w2.data, p.w2.scales,
                yp_r1, ctr_r1, or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            s.dispatch_threadgroups(p_mx_w2_r1_, K, ceil_div(H, 64u), 1u,
                                    128u, 1u, 1u, w2_bufs, 12u, &mp, sizeof(mp));
            return;
        }

        const MetalPipeline& w13_p = use_u64
            ? p_mx_w13_union64_r4_
            : (use_mx_uopt_tail
                ? (use_u32 ? p_mx_w13_union32_opt_r4_ : p_mx_w13_union_opt_r4_)
                : (use_u32
                    ? p_mx_w13_union32_r4_
                    : ((R <= 4u) ? p_mx_w13_union_r4_ : ((R <= 8u) ? p_mx_w13_union_r8_ : p_mx_w13_union_))));
        const MetalPipeline& w2_p  = use_u64
            ? p_mx_w2_union64_r4_
            : (use_mx_uopt_tail
                ? (use_u32 ? p_mx_w2_union32_opt_r4_ : p_mx_w2_union_opt_r4_)
                : (use_u32
                    ? p_mx_w2_union32_r4_
                    : ((R <= 4u) ? p_mx_w2_union_r4_  : ((R <= 8u) ? p_mx_w2_union_r8_  : p_mx_w2_union_))));
        BufferView gu_bufs[6] = {p.mlp_in, p.expert_wts, union_tbl, p.w13.data, p.w13.scales, mid_view};
        s.dispatch_threadgroups_indirect(w13_p, ind_addr,
                                         128u, 1u, 1u, gu_bufs, 6u, &mp, sizeof(mp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        mp.flags = tail_flags | (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
        if (has_ypair_space) {
            const uint32_t u_slot = (aux_ring_idx_++) & 7u;
            BufferView ctr_u   = moe_aux_buf_.view(40960ULL + uint64_t(u_slot) * 1024ULL, 1024ULL);
            BufferView yp_view = p.scratch_mid.slice(mid_bytes, ypair_bytes);
            BufferView w2_bufs[13] = {
                mid_view, union_tbl, p.w2.data, p.w2.scales,
                yp_view, ctr_u, p.expert_ids, or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            s.dispatch_threadgroups_indirect(w2_p, ind_addr + 16ULL,
                                             64u, 1u, 1u, w2_bufs, 13u, &mp, sizeof(mp));
        } else {
            BufferView dn_bufs[10] = {
                mid_view, p.expert_ids, p.w2.data, p.w2.scales,
                or_dummy(p.partial, dummy),
                or_dummy(p.mlp_sconv_w, dummy), or_dummy(p.mlp_conv_ring, dummy),
                or_dummy(p.attn_out, dummy), or_dummy(p.blocks, dummy), or_dummy(p.partial, dummy)
            };
            s.dispatch_threadgroups(p_mx_w2_tail_mr_, p.fuse_tail ? 1u : R, ceil_div(H, 8u), 1u,
                                    128u, 1u, 1u, dn_bufs, 10u, &mp, sizeof(mp));
        }
    }
}

// ============================================================================
// 5. `encode_head_screen_greedy` (`HeadScreenDispatch`: Zero-Host-Sync 3-Launch Exact Screen!)
// ============================================================================
void MoeDispatcher::encode_head_screen_greedy(MetalCommandStream& s, const HeadScreenDispatch& p) {
    const BufferView dummy = dummy_buf_.view(0, 256);
    const uint32_t V = p.unembed_exact.rows ? p.unembed_exact.rows : kVocabSizeReal;
    const uint32_t D = p.unembed_exact.cols ? p.unembed_exact.cols : kHiddenSize;
    const uint32_t C = p.max_candidates ? p.max_candidates : 64u;

    // Strictly require exact byte-sized slices (`R = 2..16`) across `hidden`, `out_token_id`, and
    // `out_max_logit` (`r_h == r_t == r_m` in `[2, 16]`) so unsliced arena/scratch buffers (e.g.
    // `h_final_buf_` `r_h = 2048` or 128B-aligned `head_screen_out_id_` `r_t = 32`) stay at `R_hs = 1u`!
    uint32_t R_hs = 1u;
    const uint64_t row_h_bytes = uint64_t(D) * 2ULL;
    if (D > 0u &&
        p.hidden.size >= 2ULL * row_h_bytes && p.hidden.size <= 16ULL * row_h_bytes &&
        (p.hidden.size % row_h_bytes) == 0ULL &&
        p.out_token_id.size >= 8ULL && p.out_token_id.size <= 64ULL &&
        (p.out_token_id.size % 4ULL) == 0ULL) {
        const uint64_t r_h = p.hidden.size / row_h_bytes;
        const uint64_t r_t = p.out_token_id.size / 4ULL;
        const bool maxl_ok = !p.out_max_logit.valid() ||
                             (p.out_max_logit.size == r_t * 4ULL);
        if (r_h == r_t && maxl_ok) {
            R_hs = static_cast<uint32_t>(r_h);
        }
    }

    // Multi-Row (`R = 2..16`) Exact FP8 HeadScreen sharing ONE `screen_fp8` (`200 MB`) DRAM pass!
    if (R_hs >= 2u && C <= 64u && uint64_t(R_hs) * V * sizeof(float) <= screen_logits_buf_.size) {
        const uint64_t mr_base = 2ULL * 1024ULL * 1024ULL + uint64_t((aux_ring_idx_++) & 3u) * 524288ULL;
        BufferView ws_all     = moe_aux_buf_.view(mr_base, 278528ULL);
        BufferView ind_all    = moe_aux_buf_.view(mr_base + 278528ULL, 256ULL);
        BufferView ctr_all    = moe_aux_buf_.view(mr_base + 278784ULL, 1024ULL);
        BufferView lm_ctr_all = moe_aux_buf_.view(mr_base + 279808ULL, 1024ULL);
        BufferView cand_extra = moe_aux_buf_.view(mr_base + 280832ULL, 4096ULL);
        BufferView cnt_extra  = moe_aux_buf_.view(mr_base + 284928ULL, 64ULL);
        BufferView logits_all = screen_logits_buf_.view(0, uint64_t(R_hs) * V * sizeof(float));

        const uint64_t stride_cands = uint64_t(C + 1u) * sizeof(int32_t);
        const bool separate_row0 = (p.scratch_cands.size < uint64_t(R_hs) * stride_cands);

        ScreenGemvParams sgp{};
        sgp.vocab_size  = V;
        sgp.hidden_size = D;
        sgp.flags       = (is_aligned16(p.hidden) ? 1u : 0u)
                        | ((p.screen_scale.size >= uint64_t(V) * sizeof(float)) ? 2u : 0u)
                        | (is_aligned16(p.screen_fp8) ? 4u : 0u);
        sgp.pad         = R_hs;

        BufferView hn_bufs[2] = {p.hidden, ws_all};
        s.dispatch_threadgroups(p_head_screen_hn_mr_, R_hs, 1u, 1u,
                                32u, 1u, 1u, hn_bufs, 2u, &sgp, sizeof(sgp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        BufferView s1_bufs[6] = {p.hidden, p.screen_fp8, p.screen_scale, p.screen_err_l2, logits_all, ws_all};
        const MetalPipeline& s1_pipe = (R_hs <= 4u) ? p_screen_fp8_gemv_p1_m4_
                                     : ((R_hs <= 8u) ? p_screen_fp8_gemv_p1_m8_ : p_screen_fp8_gemv_p1_m16_);
        s.dispatch_threadgroups(s1_pipe,
                                ceil_div(V, 32u), 1u, 1u,
                                256u, 1u, 1u, s1_bufs, 6u, &sgp, sizeof(sgp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        HeadScreenParams hsp{};
        hsp.vocab_size  = V;
        hsp.hidden_size = D;
        hsp.cand_cap    = C;
        hsp.flags       = (p.out_max_logit.valid() ? 1u : 0u) | (separate_row0 ? 2u : 0u);

        BufferView cand0 = p.scratch_cands.slice(0, uint64_t(C) * sizeof(int32_t));
        BufferView cnt0  = p.scratch_cands.slice(uint64_t(C) * sizeof(int32_t), sizeof(int32_t));
        BufferView p2_bufs[9] = {
            logits_all, p.screen_err_l2, ws_all, ctr_all,
             separate_row0 ? cand0 : p.scratch_cands,
             separate_row0 ? cnt0  : p.scratch_cands.slice(uint64_t(C) * sizeof(int32_t), p.scratch_cands.size - uint64_t(C) * sizeof(int32_t)),
            cand_extra, cnt_extra, ind_all
        };
        s.dispatch_threadgroups(p_head_screen_p2_compact_mr_, 64u, R_hs, 1u,
                                256u, 1u, 1u, p2_bufs, 9u, &hsp, sizeof(hsp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        for (uint32_t m = 0u; m < R_hs; ++m) {
            BufferView x_m   = p.hidden.slice(uint64_t(m) * D * sizeof(uint16_t), uint64_t(D) * sizeof(uint16_t));
            BufferView log_m = logits_all.slice(uint64_t(m) * V * sizeof(float), uint64_t(V) * sizeof(float));
            BufferView cnd_m = (m == 0u || !separate_row0)
                             ? p.scratch_cands.slice(uint64_t(m) * stride_cands, uint64_t(C) * sizeof(int32_t))
                             : cand_extra.slice(uint64_t(m) * C * sizeof(int32_t), uint64_t(C) * sizeof(int32_t));
            BufferView cnt_m = (m == 0u || !separate_row0)
                             ? p.scratch_cands.slice(uint64_t(m) * stride_cands + uint64_t(C) * sizeof(int32_t), sizeof(int32_t))
                             : cnt_extra.slice(uint64_t(m) * sizeof(int32_t), sizeof(int32_t));
            BufferView ctr_m = lm_ctr_all.slice(uint64_t(m) * 64ULL, 64ULL);
            BufferView tok_m = p.out_token_id.slice(uint64_t(m) * sizeof(int32_t), sizeof(int32_t));
            BufferView mxl_m = p.out_max_logit.valid()
                             ? p.out_max_logit.slice(uint64_t(m) * sizeof(float), sizeof(float))
                             : dummy;

            DenseGemvParams gp{};
            gp.num_rows    = 1u;
            gp.out_rows    = V;
            gp.in_cols     = D;
            gp.cand_cap    = C;
            gp.outer_denom = (p.unembed_exact.outer_denom > 0.0f) ? p.unembed_exact.outer_denom : kNvfp4OuterDenom;
            gp.flags       = (is_aligned16(x_m) ? 2u : 0u)
                           | (is_aligned16(p.unembed_exact.data) ? 4u : 0u)
                           | ((p.unembed_exact.amax.size >= uint64_t(V) * sizeof(float)) ? 16u : 0u)
                           | ((p.unembed_exact.scales.size >= uint64_t(V) * sizeof(float)) ? 32u : 0u)
                           | (p.out_max_logit.valid() ? 64u : 0u);

            const uint64_t ind_m_addr = ind_all.gpu_addr + uint64_t(m) * 16ULL;
            if (is_nvfp4(p.unembed_exact.quant_kind)) {
                BufferView g_bufs[10] = {
                    p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
                    or_dummy(p.unembed_exact.amax, dummy), x_m, log_m, cnd_m, cnt_m,
                    ctr_m, tok_m, mxl_m
                };
                s.dispatch_threadgroups_indirect(p_hs_gather_argmax_nvfp4_, ind_m_addr,
                                                 128u, 1u, 1u, g_bufs, 10u, &gp, sizeof(gp));
            } else if (p.unembed_exact.quant_kind == QuantKind::FP8_PerRow) {
                BufferView g_bufs[9] = {
                    p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
                    x_m, log_m, cnd_m, cnt_m, ctr_m, tok_m, mxl_m
                };
                s.dispatch_threadgroups_indirect(p_hs_gather_argmax_fp8_, ind_m_addr,
                                                 128u, 1u, 1u, g_bufs, 9u, &gp, sizeof(gp));
            } else {
                const bool is_p12 = (p.unembed_exact.quant_kind == QuantKind::P12_Lossless);
                BufferView g_bufs[9] = {
                    p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
                    x_m, log_m, cnd_m, cnt_m, ctr_m, tok_m, mxl_m
                };
                s.dispatch_threadgroups_indirect(is_p12 ? p_hs_gather_argmax_p12_ : p_hs_gather_argmax_bf16_,
                                                 ind_m_addr, 128u, 1u, 1u, g_bufs, 9u, &gp, sizeof(gp));
            }
        }
        return;
    }

    BufferView cand_view = p.scratch_cands.slice(0, uint64_t(C) * sizeof(int32_t));
    BufferView cnt_view  = p.scratch_cands.slice(uint64_t(C) * sizeof(int32_t), sizeof(int32_t));
    BufferView logits_v  = screen_logits_buf_.view(0, uint64_t(V) * sizeof(float));

    // Carve workspace at high half of `moe_aux_buf_` (disjoint from low MoE rings!)
    const uint64_t hs_ring = 512ULL * 1024ULL + uint64_t((aux_ring_idx_++) & 3u) * 32768ULL;
    BufferView hs_ws     = moe_aux_buf_.view(hs_ring, 20480ULL);
    BufferView hs_ind    = moe_aux_buf_.view(hs_ring + 20480ULL, 32ULL); // 16B aligned IndirectGridArgs!
    BufferView hs_ctr    = moe_aux_buf_.view(hs_ring + 20544ULL, 64ULL); // 64B aligned Pass-2 self-resetting counter!
    BufferView hs_lm_ctr = moe_aux_buf_.view(hs_ring + 20608ULL, 64ULL); // 64B aligned Gather+Argmax self-resetting counter!

    ScreenGemvParams sgp{};
    sgp.vocab_size  = V;
    sgp.hidden_size = D;
    sgp.flags       = (is_aligned16(p.hidden) ? 1u : 0u)
                    | ((p.screen_scale.size >= uint64_t(V) * sizeof(float)) ? 2u : 0u)
                    | (is_aligned16(p.screen_fp8) ? 4u : 0u);

    HeadScreenParams hsp{};
    hsp.vocab_size  = V;
    hsp.hidden_size = D;
    hsp.cand_cap    = C;
    hsp.flags       = p.out_max_logit.valid() ? 1u : 0u;

    if (C <= 64u) {
        // Launch 1: Fused SG-32 FP8 Screen GEMV + Exact `hn` + Pass-1 `lmax_key` / `bad` into `hs_ws[0..128]`!
        static const bool kV013DenseLegHs = (std::getenv("DYNAMO_V013_DENSE_LEGACY") != nullptr);
        BufferView s1_bufs[6] = {p.hidden, p.screen_fp8, p.screen_scale, p.screen_err_l2, logits_v, hs_ws};
        const HeadScreenMode hs_eff = (head_screen_mode_ == HeadScreenMode::Auto)
            ? (kV013DenseLegHs ? HeadScreenMode::Legacy : HeadScreenMode::V013Sh)
            : head_screen_mode_;
        if (hs_eff == HeadScreenMode::V013Sh) {
            s.dispatch_threadgroups(p_screen_fp8_gemv_p1_v013_, ceil_div(V, 32u), 1u, 1u,
                                    256u, 1u, 1u, s1_bufs, 6u, &sgp, sizeof(sgp));
        } else {
            s.dispatch_threadgroups(p_screen_fp8_gemv_p1_, ceil_div(V, 32u), 1u, 1u,
                                    256u, 1u, 1u, s1_bufs, 6u, &sgp, sizeof(sgp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        // Launch 2: Multi-core Pass-2 + Last-TG Compact + Self-Reset `hs_ws[0..127]`!
        BufferView p2_bufs[7] = {logits_v, p.screen_err_l2, hs_ws, hs_ctr, cand_view, cnt_view, hs_ind};
        s.dispatch_threadgroups(p_head_screen_p2_compact_, 64u, 1u, 1u,
                                256u, 1u, 1u, p2_bufs, 7u, &hsp, sizeof(hsp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        // Launch 3: Fused IEEE-Strict Indirect `LogitsGather` + `Argmax` (`1..8` TGs on fast path, `25,008` on fallback)!
        DenseGemvParams gp{};
        gp.num_rows    = 1u;
        gp.out_rows    = V;
        gp.in_cols     = D;
        gp.cand_cap    = C;
        gp.outer_denom = (p.unembed_exact.outer_denom > 0.0f) ? p.unembed_exact.outer_denom : kNvfp4OuterDenom;
        gp.flags       = (is_aligned16(p.hidden) ? 2u : 0u)
                       | (is_aligned16(p.unembed_exact.data) ? 4u : 0u)
                       | ((p.unembed_exact.amax.size >= uint64_t(V) * sizeof(float)) ? 16u : 0u)
                       | ((p.unembed_exact.scales.size >= uint64_t(V) * sizeof(float)) ? 32u : 0u)
                       | (p.out_max_logit.valid() ? 64u : 0u);

        if (is_nvfp4(p.unembed_exact.quant_kind)) {
            BufferView g_bufs[10] = {
                p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
                or_dummy(p.unembed_exact.amax, dummy), p.hidden, logits_v, cand_view, cnt_view,
                hs_lm_ctr, p.out_token_id, or_dummy(p.out_max_logit, dummy)
            };
            s.dispatch_threadgroups_indirect(p_hs_gather_argmax_nvfp4_, hs_ind.gpu_addr,
                                             128u, 1u, 1u, g_bufs, 10u, &gp, sizeof(gp));
        } else if (p.unembed_exact.quant_kind == QuantKind::FP8_PerRow) {
            BufferView g_bufs[9] = {
                p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
                p.hidden, logits_v, cand_view, cnt_view,
                hs_lm_ctr, p.out_token_id, or_dummy(p.out_max_logit, dummy)
            };
            s.dispatch_threadgroups_indirect(p_hs_gather_argmax_fp8_, hs_ind.gpu_addr,
                                             128u, 1u, 1u, g_bufs, 9u, &gp, sizeof(gp));
        } else {
            const bool is_p12 = (p.unembed_exact.quant_kind == QuantKind::P12_Lossless);
            BufferView g_bufs[9] = {
                p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
                p.hidden, logits_v, cand_view, cnt_view,
                hs_lm_ctr, p.out_token_id, or_dummy(p.out_max_logit, dummy)
            };
            s.dispatch_threadgroups_indirect(is_p12 ? p_hs_gather_argmax_p12_ : p_hs_gather_argmax_bf16_,
                                             hs_ind.gpu_addr, 128u, 1u, 1u, g_bufs, 9u, &gp, sizeof(gp));
        }
        return;
    }

    // Fallback path for `C > 64`:
    BufferView s1_bufs[4] = {p.hidden, p.screen_fp8, p.screen_scale, logits_v};
    s.dispatch_threadgroups(p_screen_fp8_gemv_, ceil_div(V, 32u), 1u, 1u,
                            256u, 1u, 1u, s1_bufs, 4u, &sgp, sizeof(sgp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    BufferView s2_bufs[5] = {logits_v, p.hidden, p.screen_err_l2, cand_view, cnt_view};
    s.dispatch_threadgroups(p_head_screen_cands_, 1u, 1u, 1u,
                            1024u, 1u, 1u, s2_bufs, 5u, &hsp, sizeof(hsp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    DenseGemvParams gp{};
    gp.num_rows    = 1u;
    gp.out_rows    = V;
    gp.in_cols     = D;
    gp.cand_cap    = C;
    gp.outer_denom = (p.unembed_exact.outer_denom > 0.0f) ? p.unembed_exact.outer_denom : kNvfp4OuterDenom;
    gp.flags       = (is_aligned16(p.hidden) ? 2u : 0u)
                   | (is_aligned16(p.unembed_exact.data) ? 4u : 0u)
                   | ((p.unembed_exact.amax.size >= uint64_t(V) * sizeof(float)) ? 16u : 0u)
                   | ((p.unembed_exact.scales.size >= uint64_t(V) * sizeof(float)) ? 32u : 0u);

    if (is_nvfp4(p.unembed_exact.quant_kind)) {
        BufferView g_bufs[7] = {
            p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
            or_dummy(p.unembed_exact.amax, dummy), p.hidden, logits_v, cand_view, cnt_view
        };
        s.dispatch_threadgroups(p_lm_head_nvfp4_m1_, ceil_div(V, 8u), 1u, 1u,
                                128u, 1u, 1u, g_bufs, 7u, &gp, sizeof(gp));
    } else if (p.unembed_exact.quant_kind == QuantKind::FP8_PerRow) {
        BufferView g_bufs[6] = {
            p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
            p.hidden, logits_v, cand_view, cnt_view
        };
        s.dispatch_threadgroups(p_lm_head_fp8_m1_, ceil_div(V, 8u), 1u, 1u,
                                128u, 1u, 1u, g_bufs, 6u, &gp, sizeof(gp));
    } else {
        const bool is_p12 = (p.unembed_exact.quant_kind == QuantKind::P12_Lossless);
        const MetalPipeline& lmp = is_p12 ? p_lm_head_p12_m1_ : p_lm_head_bf16_m1_;
        BufferView g_bufs[6] = {
            p.unembed_exact.data, or_dummy(p.unembed_exact.scales, dummy),
            p.hidden, logits_v, cand_view, cnt_view
        };
        s.dispatch_threadgroups(lmp, ceil_div(V, 8u), 1u, 1u,
                                128u, 1u, 1u, g_bufs, 6u, &gp, sizeof(gp));
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    BufferView s3_bufs[5] = {cand_view, cnt_view, logits_v, p.out_token_id, or_dummy(p.out_max_logit, dummy)};
    s.dispatch_threadgroups(p_screen_argmax_, 1u, 1u, 1u,
                            1024u, 1u, 1u, s3_bufs, 5u, &hsp, sizeof(hsp));
}

// ============================================================================
// 6. `encode_lm_head_full` (`LmHeadFullDispatch`: R=1..16 SIMT & R>=16 NAX -> F32 logits)
// ============================================================================
void MoeDispatcher::encode_lm_head_full(MetalCommandStream& s, const LmHeadFullDispatch& p) {
    if (p.num_rows == 0) return;
    const BufferView dummy = dummy_buf_.view(0, 256);
    QuantWeightView w = p.unembed;
    if (w.rows == 0) w.rows = kVocabSizeReal;
    if (w.cols == 0) w.cols = kHiddenSize;

    // Prefill / prompt_logprobs / batched decode (`R >= kNaxMinM`, `!exact_rows`): dispatch hardware NAX GEMM!
    static const uint32_t kLmHeadNaxMinM = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_NAX_MIN_M")) {
            const unsigned long v = std::strtoul(s, nullptr, 10);
            if (v >= 2ul && v <= 64ul) return static_cast<uint32_t>(v);
        }
        return 5u;
    }();
    if (!p.exact_rows && p.num_rows >= kLmHeadNaxMinM) {
        encode_dense_linear(s, w, p.hidden, BufferView{}, p.out_logits,
                            p.num_rows, /*f32_out=*/true, /*fuse_gate=*/false, /*exact_rows=*/false);
        return;
    }

    // Decode / Verify (`R = 1..16`, `exact_rows`): 4-SG/TG `lm_head_*` (`P=2` -> 8 rows/TG; `m16` streams unembed ONCE!)
    const uint32_t mb     = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 8u) ? 8u : 16u);
    const uint32_t rows_p = 8u;
    DenseGemvParams gp{};
    gp.num_rows    = p.num_rows;
    gp.out_rows    = w.rows;
    gp.in_cols     = w.cols;
    gp.cand_cap    = 0u;
    gp.outer_denom = (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom;
    gp.flags       = (is_aligned16(p.hidden) ? 2u : 0u)
                   | (is_aligned16(w.data) ? 4u : 0u)
                   | ((w.amax.size >= uint64_t(w.rows) * sizeof(float)) ? 16u : 0u)
                   | ((w.scales.size >= uint64_t(w.rows) * sizeof(float)) ? 32u : 0u);

    if (is_nvfp4(w.quant_kind)) {
        const MetalPipeline& pipe = (mb == 1u) ? p_lm_head_nvfp4_m1_
                                  : ((mb == 8u) ? p_lm_head_nvfp4_m8_ : p_lm_head_nvfp4_m16_);
        BufferView bufs[7] = {
            w.data, or_dummy(w.scales, dummy), or_dummy(w.amax, dummy),
            p.hidden, p.out_logits, dummy, dummy
        };
        s.dispatch_threadgroups(pipe, ceil_div(w.rows, rows_p), ceil_div(p.num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 7u, &gp, sizeof(gp));
    } else if (w.quant_kind == QuantKind::FP8_PerRow) {
        const MetalPipeline& pipe = (mb == 1u) ? p_lm_head_fp8_m1_
                                  : ((mb == 8u) ? p_lm_head_fp8_m8_ : p_lm_head_fp8_m16_);
        BufferView bufs[6] = {
            w.data, or_dummy(w.scales, dummy), p.hidden, p.out_logits, dummy, dummy
        };
        s.dispatch_threadgroups(pipe, ceil_div(w.rows, rows_p), ceil_div(p.num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 6u, &gp, sizeof(gp));
    } else {
        const bool is_p12 = (w.quant_kind == QuantKind::P12_Lossless);
        const MetalPipeline& pipe = is_p12
            ? ((mb == 1u) ? p_lm_head_p12_m1_ : ((mb == 8u) ? p_lm_head_p12_m8_ : p_lm_head_p12_m16_))
            : ((mb == 1u) ? p_lm_head_bf16_m1_ : ((mb == 8u) ? p_lm_head_bf16_m8_ : p_lm_head_bf16_m16_));
        BufferView bufs[6] = {
            w.data, or_dummy(w.scales, dummy), p.hidden, p.out_logits, dummy, dummy
        };
        s.dispatch_threadgroups(pipe, ceil_div(w.rows, rows_p), ceil_div(p.num_rows, mb), 1u,
                                128u, 1u, 1u, bufs, 6u, &gp, sizeof(gp));
    }
}

} // namespace dynamo::inkling2

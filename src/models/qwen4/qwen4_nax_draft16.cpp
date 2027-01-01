// src/models/qwen4/qwen4_nax_draft16.cpp — Phase D (spec §4.2-§4.5): Qwen4NaxDraft16 bundle loader,
// Metal pipeline driver (BM=16, BN=64, GK=128), and DFS-preorder tree builder.

#include "models/qwen4/qwen4_nax_draft16.hpp"

#include "format/hash.hpp"
#include "format/json_meta.hpp"
#include "../../../shaders/qwen4/qw4_nd16.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace dynamo::qwen4 {

namespace {

inline Status nd16_err(ErrorCode c, const std::string& m) { return Status::Err(c, "nax_draft16: " + m); }
inline Status nd16_bad(const std::string& m) { return nd16_err(ErrorCode::InvalidArgument, m); }
inline Status nd16_fmt(const std::string& m) { return nd16_err(ErrorCode::FormatError, m); }

#define ND16_TRY(expr)                   \
    do {                                 \
        Status _st = (expr);             \
        if (!_st.ok()) return _st;       \
    } while (0)

inline uint32_t div_up(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

bool is_hex64(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
}

std::string lower_str(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

constexpr const char* kNd16KernelNames[30] = {
    "qw4_nd16_group_rms",
    "qw4_nd16_rmsnorm",
    "qw4_nd16_qk_rope_kv",
    "qw4_nd16_attn",
    "qw4_nd16_swiglu",
    "qw4_nd16_add_res",
    "qw4_nd16_shortlist_top2",
    "qw4_nd16_gemm_nax_i4",
    "qw4_nd16_wht128_rows",
    "qw4_nd16_gemm_nax_i4_sg32",
    "qw4_nd16_gemm_nax_i4_sg128",
    "qw4_nd16_copy_strided",
    "qw4_nd16_dyn_conv",
    "qw4_nd16_shortlist_topk",
    "qw4_nd16_embed_carry",
    "qw4_nd16_embed_carry_fitq",  // shaders/qwen4/qw4_nax_draft16.metal (P6V Wave 3, FITQ int8row embed)
    "qw4_nd16_rmsnorm_wht128",
    "qw4_nd16_dyn_conv_wht128",
    "qw4_nd16_swiglu_wht128",
    "qw4_nd16_shortlist_nax_top2",
    "qw4_nd16_shortlist_top2_reduce",
    "qw4_nd16_wht128_q8_rows",
    "qw4_nd16_rmsnorm_wht128_q8",
    "qw4_nd16_dyn_conv_wht128_q8",
    "qw4_nd16_swiglu_wht128_q8",
    "qw4_nd16_sk_reduce",
    "qw4_nd16_gemm_nax_a8_i4_sg32",
    "qw4_nd16_gemm_nax_a8_i4_sg128",
    "qw4_nd16_gemm_nax_a8_i4_sk",
    "qw4_nd16_shortlist_nax_a8_top2",
};

bool env_flag(const char* name) noexcept {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] == '1';
}

// v2 dynamic-conv geometry gate (shared by the JSON parser and the synthetic bench constructor).
Status validate_nd16_dyn_conv(const NaxDraft16Config& c) {
    if (!c.has_dyn_conv) return Status::Ok();
    if (c.conv_group_size == 0u || c.hidden % c.conv_group_size != 0u) {
        return nd16_fmt("has_dyn_conv requires conv_group_size > 0 and hidden % conv_group_size == 0");
    }
    if (c.conv_kp_dim != 4u * (c.hidden / c.conv_group_size)) {
        return nd16_fmt("has_dyn_conv requires conv_kp_dim == 4 * (hidden / conv_group_size)");
    }
    if (c.conv_kp_dim % QW4_ND16_GK != 0u) {
        return nd16_fmt("conv_kp_dim must be a multiple of 128");
    }
    return Status::Ok();
}

Status parse_nd16_json(std::string_view json_str, NaxDraft16Config* out) {
    format::JsonMeta j;
    ND16_TRY(format::JsonMeta::parse(json_str, &j));
    if (!j.is_object("/drafter")) {
        return nd16_fmt("missing /drafter object in bundle JSON metadata");
    }
    std::string kind;
    ND16_TRY(j.get_string("/drafter/kind", &kind));
    if (kind != "nax-draft-16") {
        return nd16_fmt("unexpected /drafter/kind '" + kind + "' (expected 'nax-draft-16')");
    }

    NaxDraft16Config c{};
    uint64_t u = 0;
    double d = 0.0;
    bool b = false;

    ND16_TRY(j.get_u64("/drafter/layers", &u));         c.layers = static_cast<uint32_t>(u);
    ND16_TRY(j.get_u64("/drafter/hidden", &u));         c.hidden = static_cast<uint32_t>(u);
    ND16_TRY(j.get_u64("/drafter/heads", &u));          c.heads = static_cast<uint32_t>(u);
    ND16_TRY(j.get_u64("/drafter/kv_heads", &u));       c.kv_heads = static_cast<uint32_t>(u);
    ND16_TRY(j.get_u64("/drafter/head_dim", &u));       c.head_dim = static_cast<uint32_t>(u);
    ND16_TRY(j.get_u64("/drafter/inter", &u));          c.inter = static_cast<uint32_t>(u);
    ND16_TRY(j.get_u64("/drafter/block", &u));          c.block_size = static_cast<uint32_t>(u);
    ND16_TRY(j.get_u64("/drafter/shortlist", &u));      c.shortlist_size = static_cast<uint32_t>(u);
    ND16_TRY(j.get_bool("/drafter/pre_mixer", &b));     c.pre_mixer = b;

    if (j.has("/drafter/target_hidden")) {
        ND16_TRY(j.get_u64("/drafter/target_hidden", &u));
        c.target_hidden = static_cast<uint32_t>(u);
    } else {
        c.target_hidden = c.hidden;
    }
    if (j.has("/drafter/pre_mixer_streams")) {
        ND16_TRY(j.get_u64("/drafter/pre_mixer_streams", &u));
        c.pre_mixer_streams = static_cast<uint32_t>(u);
    }
    if (j.has("/drafter/sliding_window")) {
        ND16_TRY(j.get_u64("/drafter/sliding_window", &u));
        c.sliding_window = static_cast<uint32_t>(u);
    }
    if (j.has("/drafter/rope_theta")) {
        ND16_TRY(j.get_double("/drafter/rope_theta", &d));
        c.rope_theta = static_cast<float>(d);
    }
    if (j.has("/drafter/rms_eps")) {
        ND16_TRY(j.get_double("/drafter/rms_eps", &d));
        c.rms_eps = static_cast<float>(d);
    }
    if (j.has("/drafter/mask_token_id")) {
        int64_t mid = 0;
        ND16_TRY(j.get_i64("/drafter/mask_token_id", &mid));
        c.mask_token_id = static_cast<int32_t>(mid);
    }
    if (j.has("/drafter/target_config_sha256")) {
        std::string sha;
        ND16_TRY(j.get_string("/drafter/target_config_sha256", &sha));
        c.target_config_sha256 = lower_str(sha);
    }

    // v2 / DFlash2-NAX extensions (every key optional; absent == exact v1 behaviour).
    if (j.has("/drafter/direct_kv_ingest")) {
        ND16_TRY(j.get_bool("/drafter/direct_kv_ingest", &b));
        c.direct_kv_ingest = b;
    }
    c.use_group_rms = !c.direct_kv_ingest;
    if (j.has("/drafter/use_group_rms")) {
        ND16_TRY(j.get_bool("/drafter/use_group_rms", &b));
        c.use_group_rms = b;
    }
    if (j.has("/drafter/has_dyn_conv")) {
        ND16_TRY(j.get_bool("/drafter/has_dyn_conv", &b));
        c.has_dyn_conv = b;
    }
    if (j.has("/drafter/conv_group_size")) {
        ND16_TRY(j.get_u64("/drafter/conv_group_size", &u));
        c.conv_group_size = static_cast<uint32_t>(u);
    }
    if (j.has("/drafter/conv_kp_dim")) {
        ND16_TRY(j.get_u64("/drafter/conv_kp_dim", &u));
        c.conv_kp_dim = static_cast<uint32_t>(u);
    }
    if (j.has("/drafter/output_row_offset")) {
        ND16_TRY(j.get_u64("/drafter/output_row_offset", &u));
        c.output_row_offset = static_cast<uint32_t>(u);
    }

    // Phase T / SoloSpec Prediction Carry (optional; absent == off).
    if (j.has("/drafter/carry_topk")) {
        ND16_TRY(j.get_u64("/drafter/carry_topk", &u));
        if (u > QW4_ND16_CARRY_MAX) return nd16_fmt("/drafter/carry_topk must be in 0..8");
        c.carry_topk = static_cast<uint32_t>(u);
    }
    if (j.has("/drafter/carry_beta")) {
        ND16_TRY(j.get_double("/drafter/carry_beta", &d));
        if (!(d >= 0.0 && d <= 1.0)) return nd16_fmt("/drafter/carry_beta must be in [0, 1]");
        c.carry_beta = static_cast<float>(d);
    }

    // Phase T / SoloSpec LiteTree scorer metadata (optional top-level /litetree object).
    if (j.has("/litetree")) {
        if (!j.is_object("/litetree")) return nd16_fmt("/litetree must be an object");
        c.has_litetree = true;
        LiteTreeConfig& lt = c.litetree;
        auto opt_u32 = [&](const char* ptr, uint32_t* dst) -> Status {
            if (!j.has(ptr)) return Status::Ok();
            ND16_TRY(j.get_u64(ptr, &u));
            if (u > 0xFFFFFFFFull) return nd16_fmt(std::string(ptr) + " out of range");
            *dst = static_cast<uint32_t>(u);
            return Status::Ok();
        };
        auto opt_f32 = [&](const char* ptr, float* dst) -> Status {
            if (!j.has(ptr)) return Status::Ok();
            ND16_TRY(j.get_double(ptr, &d));
            *dst = static_cast<float>(d);
            return Status::Ok();
        };
        ND16_TRY(opt_u32("/litetree/d_embed", &lt.d_embed));
        ND16_TRY(opt_u32("/litetree/max_depth", &lt.max_depth));
        ND16_TRY(opt_u32("/litetree/K", &lt.K));
        ND16_TRY(opt_u32("/litetree/r", &lt.r));
        ND16_TRY(opt_u32("/litetree/m_h", &lt.m_h));
        ND16_TRY(opt_u32("/litetree/mlp_hid", &lt.mlp_hid));
        ND16_TRY(opt_f32("/litetree/rms_eps", &lt.rms_eps));
        ND16_TRY(opt_f32("/litetree/ln_eps", &lt.ln_eps));
        ND16_TRY(validate_litetree_config(lt));
        if (lt.K != QW4_ND16_TOPK) return nd16_fmt("/litetree/K must equal 16 (qw4_nd16_shortlist_topk)");
        if (lt.d_embed != c.hidden) return nd16_fmt("/litetree/d_embed must equal /drafter/hidden");
        LiteTreePlanPolicy& pol = c.litetree_policy;
        ND16_TRY(opt_u32("/litetree/min_R", &pol.min_R));
        ND16_TRY(opt_u32("/litetree/max_R", &pol.max_R));
        ND16_TRY(opt_u32("/litetree/fixed_R", &pol.fixed_R));
        ND16_TRY(opt_u32("/litetree/max_branch_points", &pol.max_branch_points));
        ND16_TRY(opt_f32("/litetree/fixed_ms", &pol.fixed_ms));
        for (uint32_t i = 0; i <= kMaxTreeRows; ++i) {
            const std::string ptr = "/litetree/ver_ms/" + std::to_string(i);
            if (!j.has(ptr)) break;
            ND16_TRY(j.get_double(ptr, &d));
            pol.ver_ms[i] = static_cast<float>(d);
        }
        if (pol.min_R == 0u || pol.min_R > kMaxTreeRows || pol.max_R == 0u || pol.max_R > kMaxTreeRows ||
            pol.fixed_R > kMaxTreeRows || pol.min_R > pol.max_R) {
            return nd16_fmt("/litetree plan policy out of range (min_R <= max_R in 1..16, fixed_R <= 16)");
        }
        if (!std::isfinite(pol.fixed_ms) || !(pol.fixed_ms > 0.0f)) {
            return nd16_fmt("/litetree/fixed_ms must be finite and > 0");
        }
        for (uint32_t i = 0; i <= kMaxTreeRows; ++i) {
            if (!std::isfinite(pol.ver_ms[i]) || pol.ver_ms[i] < 0.0f) {
                return nd16_fmt("/litetree/ver_ms entries must be finite and >= 0");
            }
        }
    }

    c.num_taps = 0;
    for (uint32_t i = 0; i < kDfMaxTaps; ++i) {
        std::string ptr = "/drafter/taps/" + std::to_string(i);
        if (!j.has(ptr)) break;
        ND16_TRY(j.get_u64(ptr, &u));
        c.tap_layers[i] = static_cast<uint32_t>(u);
        c.num_taps = i + 1u;
    }
    if (c.num_taps == 0u) return nd16_fmt("/drafter/taps empty");
    if (c.layers == 0u || c.hidden == 0u || c.heads == 0u || c.kv_heads == 0u || c.inter == 0u ||
        c.shortlist_size == 0u) {
        return nd16_fmt("zero dimension in /drafter config");
    }
    if (c.head_dim != kNd16HeadDim) return nd16_err(ErrorCode::Unsupported, "head_dim must be 128");
    if (c.heads % c.kv_heads != 0u) return nd16_fmt("heads % kv_heads != 0");
    if (c.hidden % QW4_ND16_GK != 0u || c.inter % QW4_ND16_GK != 0u || c.fusion_in() % QW4_ND16_GK != 0u) {
        return nd16_fmt("GEMM K dimensions must be multiples of 128");
    }
    if (c.block_size == 0u || c.block_size > kNd16BlockSize) {
        return nd16_err(ErrorCode::Unsupported, "block must be in 1..16");
    }
    if (c.output_row_offset > 1u || c.output_row_offset >= c.block_size) {
        return nd16_fmt("output_row_offset must be 0 or 1 and < block");
    }
    ND16_TRY(validate_nd16_dyn_conv(c));
    *out = c;
    return Status::Ok();
}

} // namespace

Status check_nd16_pairing(const NaxDraft16Options& opts, std::string* paired_sha) {
    if (opts.path.empty()) return nd16_bad("empty drafter bundle path");
    BundleInfo info{};
    ND16_TRY(peek_bundle_info(opts.path, &info));
    if (info.format_version != kDynamoFormatVersionV2) {
        return nd16_fmt("expected .dynamo v2 drafter bundle");
    }
    if (info.family != ModelFamily::Qwen4) {
        return nd16_fmt("unexpected bundle model_family for Qwen4 NAX-Draft-16");
    }
    NaxDraft16Config cfg{};
    ND16_TRY(parse_nd16_json(info.json_meta, &cfg));
    if (!opts.allow_unpaired_for_test) {
        if (!is_hex64(opts.expected_target_config_sha256)) {
            return nd16_bad("expected_target_config_sha256 (64-hex) is required");
        }
        if (cfg.target_config_sha256.empty()) {
            return nd16_fmt("drafter bundle missing /drafter/target_config_sha256");
        }
        const std::string exp = lower_str(opts.expected_target_config_sha256);
        if (cfg.target_config_sha256 != exp) {
            return nd16_bad("pairing mismatch: drafter targets " + cfg.target_config_sha256 + " but loaded target is " +
                            exp);
        }
    }
    if (paired_sha != nullptr) *paired_sha = cfg.target_config_sha256;
    return Status::Ok();
}

Qwen4NaxDraft16::~Qwen4NaxDraft16() = default;

uint64_t Qwen4NaxDraft16::ring_bytes_per_slot() const noexcept {
    const uint64_t per_half = uint64_t(cfg_.layers) * cfg_.ring_cap() * cfg_.kv_dim() * sizeof(uint16_t);
    return 2ULL * per_half;
}

uint32_t Qwen4NaxDraft16::slot_kv_len(uint32_t slot) const noexcept {
    return (slot < slots_.size()) ? slots_[slot].kv_len : 0u;
}

uint32_t Qwen4NaxDraft16::slot_valid_pos_lo(uint32_t slot) const noexcept {
    return (slot < slots_.size()) ? slots_[slot].valid_pos_lo : 0u;
}

void Qwen4NaxDraft16::reset_slot(uint32_t slot, uint32_t pos) noexcept {
    if (slot < slots_.size()) {
        slots_[slot].kv_len = pos;
        slots_[slot].valid_pos_lo = pos;
    }
}

void Qwen4NaxDraft16::for_each_buffer(void (*fn)(const MetalBuffer&, void*), void* ctx) const {
    if (fn == nullptr) return;
    for (const MetalBuffer& b : all_runtime_bufs_) {
        fn(b, ctx);
    }
    for (const MetalBuffer& b : synthetic_bufs_) {
        fn(b, ctx);
    }
}

Status Qwen4NaxDraft16::init_pipelines_and_scratch(MetalDevice& dev, uint32_t slots, uint32_t residency_shard,
                                                   bool wire_weights) {
    static_assert(sizeof(kNd16KernelNames) / sizeof(kNd16KernelNames[0]) == PipeCount,
                  "kNd16KernelNames must list one kernel per PipeIdx");
    if (slots == 0u || slots > kMaxDecodeBatch) {
        return nd16_bad("slots must be in 1..16");
    }
    if (wire_weights && residency_shard >= kMaxResidencyShards) {
        return nd16_bad("residency_shard out of bounds");
    }
    for (size_t i = 0; i < PipeCount; ++i) {
        ND16_TRY(dev.get_pipeline(kNd16KernelNames[i], &pipes_[i]));
        if (!pipes_[i].valid()) {
            return nd16_err(ErrorCode::BackendError, std::string("missing pipeline ") + kNd16KernelNames[i]);
        }
    }

    auto alloc_wired = [&](uint64_t bytes, MetalBuffer* out) -> Status {
        const uint64_t aligned = std::max<uint64_t>(bytes, 128ULL);
        ND16_TRY(dev.alloc_shared(aligned, 128ULL, out));
        if (wire_weights) {
            ND16_TRY(dev.add_to_residency_shard(residency_shard, *out));
        }
        all_runtime_bufs_.push_back(*out);
        scratch_bytes_ += out->size;
        return Status::Ok();
    };

    const uint32_t max_blk_rows = std::min(slots, kNd16MaxBatchSlots) * cfg_.block_size;
    max_blk_rows_ = max_blk_rows;
    const uint32_t max_rows = std::max(max_blk_rows, kNd16MaxIngestRows);
    const uint64_t half_ring = uint64_t(cfg_.layers) * cfg_.ring_cap() * cfg_.kv_dim() * sizeof(uint16_t);
    slots_.resize(slots);
    for (uint32_t s = 0; s < slots; ++s) {
        ND16_TRY(alloc_wired(half_ring, &slots_[s].ring_k));
        ND16_TRY(alloc_wired(half_ring, &slots_[s].ring_v));
    }

    const uint32_t half_hd = cfg_.head_dim / 2u;
    ND16_TRY(alloc_wired(uint64_t(half_hd) * sizeof(float), &inv_freq_));
    auto* invp = static_cast<float*>(inv_freq_.host_ptr);
    for (uint32_t i = 0; i < half_hd; ++i) {
        invp[i] = std::pow(cfg_.rope_theta, -2.0f * float(i) / float(cfg_.head_dim));
    }

    ND16_TRY(alloc_wired(uint64_t(max_blk_rows) * cfg_.hidden * 2ULL, &x0_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.fusion_in() * 2ULL, &fused_));
    {
        const uint32_t rot_cols = std::max({cfg_.fusion_in(), cfg_.hidden, cfg_.inter});
        ND16_TRY(alloc_wired(uint64_t(max_rows) * rot_cols * 2ULL, &rot_buf_));
        ND16_TRY(alloc_wired(uint64_t(max_rows) * div_up(rot_cols, QW4_ND16_GK) * sizeof(float), &rot_sx_));
        const uint32_t sk_n = std::max(cfg_.hidden, cfg_.has_dyn_conv ? cfg_.conv_kp_dim : 0u);
        ND16_TRY(alloc_wired(4ULL * uint64_t(cfg_.block_size) * uint64_t(sk_n) * sizeof(float), &sk_part_));
    }
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.hidden * 2ULL, &hfinal_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.hidden * 2ULL, &norm_buf_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.q_dim() * 2ULL, &q_buf_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.kv_dim() * 2ULL, &k_buf_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.kv_dim() * 2ULL, &v_buf_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.q_dim() * 2ULL, &attn_out_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.inter * 2ULL, &gate_buf_));
    ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.inter * 2ULL, &up_buf_));

    const uint64_t block_kv_bytes = uint64_t(cfg_.layers) * max_blk_rows * cfg_.kv_dim() * sizeof(uint16_t);
    ND16_TRY(alloc_wired(block_kv_bytes, &block_k_));
    ND16_TRY(alloc_wired(block_kv_bytes, &block_v_));
    const uint64_t logits_bytes = std::max(
        uint64_t(cfg_.block_size) * cfg_.shortlist_size * sizeof(float),
        uint64_t(max_blk_rows) * div_up(cfg_.shortlist_size, QW4_ND16_SG128_BN) * sizeof(Qw4Nd16ShortlistBlock));
    ND16_TRY(alloc_wired(logits_bytes, &logits_));
    ND16_TRY(alloc_wired(uint64_t(max_blk_rows) * 2ULL * sizeof(int32_t), &top_ids_));
    ND16_TRY(alloc_wired(uint64_t(max_blk_rows) * 2ULL * sizeof(float), &top_probs_));

    // v2 dynamic-conv scratch (allocated only when needed, after every v1 buffer: v1 scratch is unchanged).
    if (cfg_.has_dyn_conv) {
        ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.conv_kp_dim * 2ULL, &dyn_buf_));
        ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.hidden * 2ULL, &conv_buf_));
        ND16_TRY(alloc_wired(uint64_t(max_rows) * cfg_.hidden * 2ULL, &tmp_out_));
    }

    // Phase T / SoloSpec top-16 + Prediction Carry buffers: allocated only for SoloSpec bundles (/litetree or
    // carry_topk > 0), after every v1 / v2 buffer, so legacy bundles keep the exact same buffer set / scratch bytes.
    if (cfg_.has_litetree || cfg_.carry_topk > 0u) {
        const uint64_t B = cfg_.block_size;
        ND16_TRY(alloc_wired(B * QW4_ND16_TOPK * sizeof(int32_t), &top_k_ids_));
        ND16_TRY(alloc_wired(B * QW4_ND16_TOPK * sizeof(float), &top_k_lp_));
        ND16_TRY(alloc_wired(B * sizeof(float), &none_lp_));
        ND16_TRY(alloc_wired(B * QW4_ND16_CARRY_MAX * sizeof(int32_t), &carry_ids_));
        ND16_TRY(alloc_wired(B * QW4_ND16_CARRY_MAX * sizeof(float), &carry_w_));
        std::memset(carry_ids_.host_ptr, 0xFF, carry_ids_.size);  // -1 ids
        std::memset(carry_w_.host_ptr, 0, carry_w_.size);
    }

    if (wire_weights) {
        ND16_TRY(dev.commit_residency_shards());
    }
    return Status::Ok();
}

Status Qwen4NaxDraft16::load(MetalDevice& dev, const NaxDraft16Options& opts, std::unique_ptr<Qwen4NaxDraft16>* out) {
    if (out == nullptr) return nd16_bad("null out pointer");
    out->reset();
    std::string paired;
    ND16_TRY(check_nd16_pairing(opts, &paired));

    BundleLoadOptions lo{};
    lo.wire_weights_on_start = opts.wire_weights;
    std::unique_ptr<BundleMmap> bm;
    ND16_TRY(BundleMmap::load(opts.path, &dev, lo, &bm));

    if ((bm->header().flags & kQw4FlagDrafterBundle) == 0u) {
        return nd16_fmt("drafter bundle missing kQw4FlagDrafterBundle flag");
    }

    std::unique_ptr<Qwen4NaxDraft16> self(new Qwen4NaxDraft16());
    ND16_TRY(parse_nd16_json(bm->json_metadata(), &self->cfg_));
    self->paired_sha_ = paired;
    self->model_fp_ = bm->info().model_fp;
    self->weight_bytes_ = bm->wired_mapped_bytes();

    const uint32_t H = self->cfg_.hidden;
    const uint32_t I = self->cfg_.inter;
    const uint32_t q_dim = self->cfg_.q_dim();
    const uint32_t kv_dim = self->cfg_.kv_dim();
    const uint32_t Vs = self->cfg_.shortlist_size;

    auto need_bf16 = [&](const std::string& name, uint64_t n_elems, BufferView* dst) -> Status {
        const TensorEntry* t = bm->find_tensor(name);
        if (t == nullptr) return nd16_fmt("missing BF16 tensor " + name);
        if (t->desc.dtype != static_cast<uint16_t>(DType::BF16) ||
            t->desc.quant_kind != static_cast<uint16_t>(QuantKind::None)) {
            return nd16_fmt("expected dense BF16 for " + name);
        }
        if (t->data.size != n_elems * 2ULL) return nd16_fmt("unexpected size for " + name);
        *dst = t->data;
        return Status::Ok();
    };

    auto need_q4 = [&](const std::string& name, uint32_t n, uint32_t k, Nd16Linear* dst) -> Status {
        const TensorEntry* t = bm->find_tensor(name);
        if (t == nullptr) return nd16_fmt("missing WHT-INT4 tensor " + name);
        if (t->desc.quant_kind != static_cast<uint16_t>(QuantKind::DynamoQ_WHT_Int4)) {
            return nd16_fmt("expected DynamoQ_WHT_Int4 for " + name);
        }
        if (t->desc.group_size != kNd16GroupSize) {
            return nd16_fmt("expected group_size == 128 for " + name);
        }
        if (t->desc.ndim != 2u || t->desc.shape[0] != n || t->desc.shape[1] != k) {
            return nd16_fmt("unexpected shape for " + name);
        }
        const DynamoQMeta qm = dynamoq_meta(t->desc);
        if (qm.magic != kDynamoQMetaMagic || qm.bits != 4u || qm.pack_order != 0u) {
            return nd16_fmt("invalid DynamoQMeta in " + name);
        }
        if (qm.rot_in_log2 != 7u && qm.rot_in_log2 != 0u) {
            return nd16_fmt("expected rot_in_log2 in {7, 0} for " + name);
        }
        const uint64_t expect_w = uint64_t(n) * (k / 2u);
        const uint64_t expect_s = uint64_t(n) * (k / kNd16GroupSize) * 2ULL;
        if (t->data.size < expect_w || t->aux.size < expect_s) {
            return nd16_fmt("truncated payload/aux for " + name);
        }
        dst->w = t->data;
        dst->s = t->aux;
        dst->N = n;
        dst->K = k;
        dst->sign_mode = qm.sign_mode;
        dst->sign_seed = qm.sign_seed;
        dst->scale_bf16 = (qm.scale_dtype == static_cast<uint8_t>(DType::BF16));
        dst->identity_a = (qm.rot_in_log2 == 0u);
        if (qm.sign_mode == 1u) {
            if (qm.sign_tensor_index >= bm->tensors().size()) {
                return nd16_fmt("sign_tensor_index out of range for " + name);
            }
            dst->sign_bits = bm->tensors()[qm.sign_tensor_index].data;
            if (dst->sign_bits.size * 8ULL < k) {
                return nd16_fmt("sign_bits tensor too small for " + name);
            }
        }
        return Status::Ok();
    };

    ND16_TRY(need_q4("fc.weight", H, self->cfg_.fusion_in(), &self->fc_));
    ND16_TRY(need_bf16("hidden_norm.weight", H, &self->hidden_norm_));
    self->layers_.resize(self->cfg_.layers);
    for (uint32_t l = 0; l < self->cfg_.layers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        Layer& L = self->layers_[l];
        ND16_TRY(need_bf16(pfx + "input_layernorm.weight", H, &L.in_norm));
        ND16_TRY(need_q4(pfx + "self_attn.q_proj.weight", q_dim, H, &L.q_proj));
        ND16_TRY(need_q4(pfx + "self_attn.k_proj.weight", kv_dim, H, &L.k_proj));
        ND16_TRY(need_q4(pfx + "self_attn.v_proj.weight", kv_dim, H, &L.v_proj));
        ND16_TRY(need_q4(pfx + "self_attn.o_proj.weight", H, q_dim, &L.o_proj));
        ND16_TRY(need_bf16(pfx + "self_attn.q_norm.weight", self->cfg_.head_dim, &L.q_norm));
        ND16_TRY(need_bf16(pfx + "self_attn.k_norm.weight", self->cfg_.head_dim, &L.k_norm));
        ND16_TRY(need_bf16(pfx + "post_attention_layernorm.weight", H, &L.post_norm));
        ND16_TRY(need_q4(pfx + "mlp.gate_proj.weight", I, H, &L.gate_proj));
        ND16_TRY(need_q4(pfx + "mlp.up_proj.weight", I, H, &L.up_proj));
        ND16_TRY(need_q4(pfx + "mlp.down_proj.weight", H, I, &L.down_proj));
        auto same_rot = [](const Nd16Linear& a, const Nd16Linear& b) noexcept {
            return a.identity_a == b.identity_a && a.sign_mode == b.sign_mode && a.sign_seed == b.sign_seed &&
                   a.sign_bits.buffer == b.sign_bits.buffer && a.sign_bits.offset == b.sign_bits.offset;
        };
        L.qkv_shared_rot = same_rot(L.q_proj, L.k_proj) && same_rot(L.q_proj, L.v_proj);
        L.kv_shared_rot  = same_rot(L.k_proj, L.v_proj);
        L.gu_shared_rot  = same_rot(L.gate_proj, L.up_proj);
        if (self->cfg_.has_dyn_conv) {
            const uint32_t kp = self->cfg_.conv_kp_dim;
            ND16_TRY(need_bf16(pfx + "attention_conv.base_kernel", 4ULL * H, &L.a_base));
            ND16_TRY(need_q4(pfx + "attention_conv.kernel_projection.weight", kp, H, &L.a_kp));
            ND16_TRY(need_bf16(pfx + "mlp_conv.base_kernel", 4ULL * H, &L.m_base));
            ND16_TRY(need_q4(pfx + "mlp_conv.kernel_projection.weight", kp, H, &L.m_kp));
        }
    }
    ND16_TRY(need_bf16("norm.weight", H, &self->final_norm_));
    ND16_TRY(need_q4("shortlist_head.weight", Vs, H, &self->shortlist_head_));

    {
        const TensorEntry* lut = bm->find_tensor("shortlist_lut");
        if (lut == nullptr) return nd16_fmt("missing shortlist_lut");
        if (lut->desc.dtype != static_cast<uint16_t>(DType::U32) || lut->data.size != uint64_t(Vs) * sizeof(uint32_t)) {
            return nd16_fmt("shortlist_lut must be U32 [shortlist_size]");
        }
        self->shortlist_lut_ = lut->data;
    }

    // Phase T / SoloSpec LiteTree weights (only looked up when /litetree is present). Dense BF16 or F32 -> FP32 host.
    if (self->cfg_.has_litetree) {
        const LiteTreeConfig& lc = self->cfg_.litetree;
        LiteTreeWeights lw;
        for (uint32_t i = 0; i < kLiteTreeNumTensors; ++i) {
            const LiteTreeTensorInfo ti = litetree_tensor_info(lc, i);
            const std::string name = std::string("litetree.") + ti.name;
            const TensorEntry* t = bm->find_tensor(name);
            if (t == nullptr) return nd16_fmt("missing LiteTree tensor " + name);
            if (t->desc.quant_kind != static_cast<uint16_t>(QuantKind::None)) {
                return nd16_fmt("LiteTree tensor must be dense: " + name);
            }
            bool shape_ok = t->desc.ndim == ti.ndim;
            for (uint32_t s = 0; shape_ok && s < ti.ndim; ++s) shape_ok = t->desc.shape[s] == ti.shape[s];
            if (!shape_ok) return nd16_fmt("LiteTree tensor shape mismatch (exact ndim / dims required): " + name);
            const uint64_t n = ti.elems();
            std::vector<float>* dst = litetree_tensor_slot(lw, i);
            dst->resize(n);
            if (t->desc.dtype == static_cast<uint16_t>(DType::F32) && t->data.size == n * 4ULL) {
                std::memcpy(dst->data(), t->data.host_ptr, n * 4ULL);
            } else if (t->desc.dtype == static_cast<uint16_t>(DType::BF16) && t->data.size == n * 2ULL) {
                const auto* src = static_cast<const uint16_t*>(t->data.host_ptr);
                for (uint64_t e = 0; e < n; ++e) {
                    const uint32_t bits = uint32_t(src[e]) << 16;
                    std::memcpy(&(*dst)[e], &bits, 4);
                }
            } else {
                return nd16_fmt("LiteTree tensor must be F32 or BF16 with " + std::to_string(n) + " elements: " + name);
            }
        }
        ND16_TRY(Qwen4LiteTreeScorer::create(lc, std::move(lw), &self->litetree_));
    }

    self->bundle_ = std::move(bm);
    ND16_TRY(self->init_pipelines_and_scratch(dev, opts.slots, opts.residency_shard, opts.wire_weights));
    self->apply_p6t_flags();
    *out = std::move(self);
    return Status::Ok();
}

void Qwen4NaxDraft16::apply_p6t_flags() noexcept {
    const bool no_lt = env_flag("DYNAMO_NO_P6T_LITETREE");
    carry_env_off_ = env_flag("DYNAMO_NO_P6T_PRED_CARRY");
    litetree_enabled_ = (litetree_ != nullptr) && !no_lt;
    carry_enabled_ = cfg_.carry_topk > 0u && cfg_.carry_beta > 0.0f && !carry_env_off_;
    topk_enabled_ = (litetree_enabled_ || carry_enabled_) && top_k_ids_.valid();
}

Status Qwen4NaxDraft16::create_synthetic_for_bench(MetalDevice& dev, const NaxDraft16Config& cfg, bool wire_weights,
                                                  std::unique_ptr<Qwen4NaxDraft16>* out, uint32_t slots) {
    if (out == nullptr) return nd16_bad("null out pointer");
    out->reset();
    if (cfg.head_dim != kNd16HeadDim || (cfg.hidden % QW4_ND16_GK) != 0u || (cfg.inter % QW4_ND16_GK) != 0u ||
        (cfg.fusion_in() % QW4_ND16_GK) != 0u) {
        return nd16_bad("synthetic config dimensions invalid");
    }
    ND16_TRY(validate_nd16_dyn_conv(cfg));

    std::unique_ptr<Qwen4NaxDraft16> self(new Qwen4NaxDraft16());
    self->cfg_ = cfg;
    const uint32_t shard = kRuntimeShardFirst + kRuntimeShardCount - 1u;

    auto mk = [&](uint64_t bytes, BufferView* out_view) -> Status {
        MetalBuffer b;
        const uint64_t aligned = std::max<uint64_t>(bytes, 128ULL);
        ND16_TRY(dev.alloc_shared(aligned, 128ULL, &b));
        if (wire_weights) {
            ND16_TRY(dev.add_to_residency_shard(shard, b));
        }
        self->synthetic_bufs_.push_back(b);
        self->weight_bytes_ += b.size;
        *out_view = b.view(0, bytes);
        return Status::Ok();
    };

    auto mk_q4 = [&](uint32_t n, uint32_t k, Nd16Linear* lin, uint64_t seed) -> Status {
        ND16_TRY(mk(uint64_t(n) * (k / 2u), &lin->w));
        ND16_TRY(mk(uint64_t(n) * (k / kNd16GroupSize) * 2ULL, &lin->s));
        lin->N = n;
        lin->K = k;
        lin->sign_mode = 2u;
        lin->sign_seed = seed;
        lin->scale_bf16 = false;
        lin->identity_a = false;
        return Status::Ok();
    };

    auto mk_bf = [&](uint64_t elems, BufferView* v) -> Status { return mk(elems * 2ULL, v); };

    const uint32_t H = cfg.hidden, I = cfg.inter, qd = cfg.q_dim(), kvd = cfg.kv_dim();
    constexpr uint64_t kSeedBase = 0x123456789ABCDEF0ULL;
    ND16_TRY(mk_q4(H, cfg.fusion_in(), &self->fc_, kSeedBase));
    ND16_TRY(mk_bf(H, &self->hidden_norm_));
    self->layers_.resize(cfg.layers);
    for (uint32_t l = 0; l < cfg.layers; ++l) {
        Layer& L = self->layers_[l];
        const uint64_t qkv_s = kSeedBase + uint64_t(l) * 16ULL + 1ULL;
        const uint64_t gu_s  = kSeedBase + uint64_t(l) * 16ULL + 2ULL;
        ND16_TRY(mk_bf(H, &L.in_norm));
        ND16_TRY(mk_q4(qd, H, &L.q_proj, qkv_s));
        ND16_TRY(mk_q4(kvd, H, &L.k_proj, qkv_s));
        ND16_TRY(mk_q4(kvd, H, &L.v_proj, qkv_s));
        ND16_TRY(mk_q4(H, qd, &L.o_proj, kSeedBase + uint64_t(l) * 16ULL + 3ULL));
        ND16_TRY(mk_bf(cfg.head_dim, &L.q_norm));
        ND16_TRY(mk_bf(cfg.head_dim, &L.k_norm));
        ND16_TRY(mk_bf(H, &L.post_norm));
        ND16_TRY(mk_q4(I, H, &L.gate_proj, gu_s));
        ND16_TRY(mk_q4(I, H, &L.up_proj, gu_s));
        ND16_TRY(mk_q4(H, I, &L.down_proj, kSeedBase + uint64_t(l) * 16ULL + 4ULL));
        L.qkv_shared_rot = true;
        L.kv_shared_rot  = true;
        L.gu_shared_rot  = true;
        if (cfg.has_dyn_conv) {
            ND16_TRY(mk_bf(4ULL * H, &L.a_base));
            ND16_TRY(mk_q4(cfg.conv_kp_dim, H, &L.a_kp, kSeedBase + uint64_t(l) * 16ULL + 5ULL));
            ND16_TRY(mk_bf(4ULL * H, &L.m_base));
            ND16_TRY(mk_q4(cfg.conv_kp_dim, H, &L.m_kp, kSeedBase + uint64_t(l) * 16ULL + 6ULL));
        }
    }
    ND16_TRY(mk_bf(H, &self->final_norm_));
    ND16_TRY(mk_q4(cfg.shortlist_size, H, &self->shortlist_head_, kSeedBase + 999ULL));
    {
        ND16_TRY(mk(uint64_t(cfg.shortlist_size) * sizeof(uint32_t), &self->shortlist_lut_));
        auto* lp = static_cast<uint32_t*>(self->shortlist_lut_.host_ptr);
        for (uint32_t i = 0; i < cfg.shortlist_size; ++i) lp[i] = i;
    }

    ND16_TRY(self->init_pipelines_and_scratch(dev, slots, shard, wire_weights));
    self->apply_p6t_flags();
    *out = std::move(self);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_tap_copy(MetalCommandStream& s, const BufferView& src, uint32_t src_stride,
                                        const BufferView& dst, uint32_t dst_stride, uint32_t rows,
                                        uint32_t cols) const {
    if (rows == 0u || cols == 0u) return Status::Ok();
    Qw4Nd16CopyParams p{rows, cols, src_stride ? src_stride : cols, dst_stride ? dst_stride : cols};
    const std::array<BufferView, 2> bufs = {src, dst};
    s.dispatch_threadgroups(pipes_[PipeCopyStrided], div_up(cols, 256u), rows, 1u, 256u, 1u, 1u, bufs.data(), 2u, &p,
                            sizeof(p), 0u);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_gemm_nax_i4(MetalCommandStream& s, const BufferView& w, const BufferView& scales,
                                           const BufferView& x, const BufferView& sign_bits, const BufferView& y,
                                           uint32_t M, uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride,
                                           uint32_t mode, uint32_t amode, uint32_t sign_mode, uint64_t seed) const {
    if (M == 0u || N == 0u || K == 0u || (K % QW4_ND16_GK) != 0u) {
        return nd16_bad("encode_gemm_nax_i4: invalid dimensions");
    }
    Qw4Nd16NaxParams p{};
    p.M = M;
    p.N = N;
    p.K = K;
    p.x_stride = x_stride ? x_stride : K;
    p.y_stride = y_stride ? y_stride : N;
    p.mode = mode;
    p.amode = amode;
    p.sign_mode = sign_mode;
    p.seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    p.seed_hi = static_cast<uint32_t>(seed >> 32);

    const std::array<BufferView, 5> bufs = {w, scales, x, sign_bits, y};
    const uint32_t tg_mem = (amode == QW4_ND16_A_FUSED) ? (QW4_ND16_BM * QW4_ND16_GK * 2u) : 0u;
    s.dispatch_threadgroups(pipes_[PipeGemmNaxI4], div_up(N, QW4_ND16_BN), div_up(M, QW4_ND16_BM), 1u, 128u, 1u, 1u,
                            bufs.data(), 5u, &p, sizeof(p), tg_mem);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_wht128_rows(MetalCommandStream& s, const BufferView& x, const BufferView& sign_bits,
                                           const BufferView& out, uint32_t rows, uint32_t cols, uint32_t x_stride,
                                           uint32_t out_stride, uint32_t sign_mode, uint64_t seed) const {
    if (rows == 0u || cols == 0u || (cols % QW4_ND16_GK) != 0u) {
        return nd16_bad("encode_wht128_rows: invalid dimensions");
    }
    Qw4Nd16WhtParams p{};
    p.rows = rows;
    p.cols = cols;
    p.x_stride = x_stride ? x_stride : cols;
    p.out_stride = out_stride ? out_stride : cols;
    p.sign_mode = sign_mode;
    p.seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    p.seed_hi = static_cast<uint32_t>(seed >> 32);
    const std::array<BufferView, 3> bufs = {x, sign_bits, out};
    s.dispatch_threadgroups(pipes_[PipeWht128Rows], cols / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u, bufs.data(), 3u, &p,
                            sizeof(p), 0u);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_wht128_q8_rows(MetalCommandStream& s, const BufferView& x, const BufferView& sign_bits,
                                              const BufferView& q_out, const BufferView& sx_out, uint32_t rows,
                                              uint32_t cols, uint32_t x_stride, uint32_t out_stride,
                                              uint32_t sign_mode, uint64_t seed) const {
    if (rows == 0u || cols == 0u || (cols % QW4_ND16_GK) != 0u) {
        return nd16_bad("encode_wht128_q8_rows: invalid dimensions");
    }
    Qw4Nd16WhtParams p{};
    p.rows = rows;
    p.cols = cols;
    p.x_stride = x_stride ? x_stride : cols;
    p.out_stride = out_stride ? out_stride : cols;
    p.sign_mode = sign_mode;
    p.seed_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    p.seed_hi = static_cast<uint32_t>(seed >> 32);
    const std::array<BufferView, 4> bufs = {x, sign_bits, q_out, sx_out};
    s.dispatch_threadgroups(pipes_[PipeWht128Q8Rows], cols / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u, bufs.data(), 4u, &p,
                            sizeof(p), 0u);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_gemm_prerot(MetalCommandStream& s, const Nd16Linear& lin, const BufferView& x_rot,
                                           const BufferView& y, uint32_t M, uint32_t x_stride, uint32_t y_stride,
                                           uint32_t extra_mode) const {
    if (M == 0u || lin.N == 0u || lin.K == 0u || (lin.K % QW4_ND16_GK) != 0u) {
        return nd16_bad("encode_gemm_prerot: invalid dimensions");
    }
    Qw4Nd16NaxParams p{};
    p.M = M;
    p.N = lin.N;
    p.K = lin.K;
    p.x_stride = x_stride ? x_stride : lin.K;
    p.y_stride = y_stride ? y_stride : lin.N;
    p.mode = extra_mode | (lin.scale_bf16 ? QW4_ND16_MODE_SCALE_BF16 : 0u);
    p.amode = QW4_ND16_A_BF16;

    const std::array<BufferView, 4> bufs = {lin.w, lin.s, x_rot, y};
    if (lin.N > 2048u) {
        s.dispatch_threadgroups(pipes_[PipeGemmNaxI4Sg128], div_up(lin.N, QW4_ND16_SG128_BN),
                                div_up(M, QW4_ND16_BM), 1u, 128u, 1u, 1u, bufs.data(), 4u, &p, sizeof(p), 0u);
    } else {
        s.dispatch_threadgroups(pipes_[PipeGemmNaxI4Sg32], div_up(lin.N, QW4_ND16_SG_BN), div_up(M, QW4_ND16_BM),
                                1u, 32u, 1u, 1u, bufs.data(), 4u, &p, sizeof(p), 0u);
    }
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_gemm_a8_prerot(MetalCommandStream& s, const Nd16Linear& lin, const BufferView& x_q,
                                              const BufferView& x_sx, const BufferView& y, uint32_t M,
                                              uint32_t x_stride, uint32_t y_stride, uint32_t extra_mode,
                                              bool allow_sk) const {
    if (M == 0u || lin.N == 0u || lin.K == 0u || (lin.K % QW4_ND16_GK) != 0u) {
        return nd16_bad("encode_gemm_a8_prerot: invalid dimensions");
    }
    const uint32_t KG = lin.K / QW4_ND16_GK;
    const uint32_t ys = y_stride ? y_stride : lin.N;
    Qw4Nd16NaxParams p{};
    p.M = M;
    p.N = lin.N;
    p.K = lin.K;
    p.x_stride = x_stride ? x_stride : lin.K;
    p.y_stride = ys;
    p.mode = extra_mode | (lin.scale_bf16 ? QW4_ND16_MODE_SCALE_BF16 : 0u);
    p.amode = QW4_ND16_A_BF16;

    // Split-K S=4 for standalone small-N GEMMs (a_kp/m_kp 512x2048, o_proj 2048x2048, down_proj 2048x6144).
    // Never enabled on parallel groups (q/k/v) that share no barrier on sk_part_.
    constexpr uint32_t kSkSplits = 4u;
    const bool use_sk = allow_sk && !no_p6w_nd16_sk_ && M <= cfg_.block_size && lin.N <= 2048u && (KG >= 8u) &&
                        ((KG % kSkSplits) == 0u) &&
                        sk_part_.size >= uint64_t(kSkSplits) * uint64_t(M) * uint64_t(lin.N) * sizeof(float);
    if (use_sk) {
        p.seed_lo = kSkSplits;
        const std::array<BufferView, 5> bufs = {lin.w, lin.s, x_q, x_sx, sk_part_.view()};
        s.dispatch_threadgroups(pipes_[PipeGemmNaxA8I4Sk], div_up(lin.N, QW4_ND16_SG_BN), div_up(M, QW4_ND16_BM),
                                kSkSplits, 32u, 1u, 1u, bufs.data(), 5u, &p, sizeof(p), 0u);
        s.stage_barrier();
        Qw4Nd16SkReduceParams rp{M, lin.N, kSkSplits, ys, p.mode, 0u, 0u, 0u};
        const std::array<BufferView, 2> rbufs = {sk_part_.view(), y};
        s.dispatch_threadgroups(pipes_[PipeSkReduce], div_up(lin.N, 256u), M, 1u, 256u, 1u, 1u, rbufs.data(), 2u, &rp,
                                sizeof(rp), 0u);
        return Status::Ok();
    }

    const std::array<BufferView, 5> bufs = {lin.w, lin.s, x_q, x_sx, y};
    if (lin.N > 2048u) {
        s.dispatch_threadgroups(pipes_[PipeGemmNaxA8I4Sg128], div_up(lin.N, QW4_ND16_SG128_BN),
                                div_up(M, QW4_ND16_BM), 1u, 128u, 1u, 1u, bufs.data(), 5u, &p, sizeof(p), 0u);
    } else {
        s.dispatch_threadgroups(pipes_[PipeGemmNaxA8I4Sg32], div_up(lin.N, QW4_ND16_SG_BN), div_up(M, QW4_ND16_BM),
                                1u, 32u, 1u, 1u, bufs.data(), 5u, &p, sizeof(p), 0u);
    }
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_linear(MetalCommandStream& s, const Nd16Linear& lin, const BufferView& x,
                                      const BufferView& y, uint32_t M, uint32_t x_stride, uint32_t y_stride,
                                      uint32_t extra_mode) const {
    if (lin.identity_a) {
        return encode_gemm_prerot(s, lin, x, y, M, x_stride, y_stride, extra_mode);
    }
    uint32_t mode = extra_mode | (lin.scale_bf16 ? QW4_ND16_MODE_SCALE_BF16 : 0u);
    return encode_gemm_nax_i4(s, lin.w, lin.s, x, lin.sign_bits, y, M, lin.N, lin.K, x_stride, y_stride, mode,
                              QW4_ND16_A_FUSED, lin.sign_mode, lin.sign_seed);
}

Status Qwen4NaxDraft16::encode_rmsnorm(MetalCommandStream& s, const BufferView& x, const BufferView& w,
                                       const BufferView& y, uint32_t rows, uint32_t dim, uint32_t x_stride,
                                       uint32_t y_stride) const {
    Qw4Nd16RmsNormParams p{};
    p.rows = rows;
    p.dim = dim;
    p.x_stride = x_stride ? x_stride : dim;
    p.y_stride = y_stride ? y_stride : dim;
    p.eps = cfg_.rms_eps;
    p.add_one = 0u;
    const std::array<BufferView, 3> bufs = {x, w, y};
    s.dispatch_threadgroups(pipes_[PipeRmsNorm], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 3u, &p, sizeof(p), 0u);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_dyn_conv(MetalCommandStream& s, const BufferView& x, const BufferView& dyn,
                                        const BufferView& base, uint32_t branch, const BufferView* res,
                                        const BufferView& out, uint32_t rows, uint32_t block_rows) const {
    if (rows == 0u || branch > 1u) return nd16_bad("encode_dyn_conv: invalid rows/branch");
    Qw4Nd16DynConvParams p{};
    p.rows = rows;
    p.H = cfg_.hidden;
    p.group_size = cfg_.conv_group_size;
    p.G = cfg_.conv_groups();
    p.branch = branch;
    p.has_res = (res != nullptr) ? 1u : 0u;
    p.block_rows = block_rows;
    // `res` is never dereferenced when has_res == 0; bind `x` so the slot always holds a valid view.
    const std::array<BufferView, 5> bufs = {x, dyn, base, (res != nullptr) ? *res : x, out};
    s.dispatch_threadgroups(pipes_[PipeDynConv], div_up(cfg_.hidden, 256u), rows, 1u, 256u, 1u, 1u, bufs.data(), 5u,
                            &p, sizeof(p), 0u);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_layer_pass(MetalCommandStream& s, uint32_t l, Slot& sl, const BufferView& x_inout,
                                          uint32_t pos0, uint32_t rows, bool in_block, const uint32_t* anc_mask,
                                          const uint8_t* depths, bool use_a8) const {
    const uint32_t slot_id = static_cast<uint32_t>(&sl - slots_.data());
    return encode_layer_pass_multi(s, l, &slot_id, &pos0, 1u, x_inout, rows, in_block, anc_mask, depths, use_a8);
}

Status Qwen4NaxDraft16::encode_layer_pass_multi(MetalCommandStream& s, uint32_t l, const uint32_t* slot_ids,
                                                const uint32_t* pos0s, uint32_t n_slots, const BufferView& x_inout,
                                                uint32_t rows_per_slot, bool in_block, const uint32_t* anc_mask,
                                                const uint8_t* depths, bool use_a8) const {
    const Layer& L = layers_[l];
    const uint32_t H = cfg_.hidden;
    const uint32_t I = cfg_.inter;
    const uint32_t qd = cfg_.q_dim();
    const uint32_t kvd = cfg_.kv_dim();
    const uint32_t rows = n_slots * rows_per_slot;
    const uint32_t blk_rows_param = (n_slots > 1u) ? rows_per_slot : 0u;
    const uint64_t layer_ring_bytes = uint64_t(cfg_.ring_cap()) * kvd * sizeof(uint16_t);
    const uint64_t layer_blk_bytes  = uint64_t(max_blk_rows_) * kvd * sizeof(uint16_t);
    const BufferView blk_k  = block_k_.view(uint64_t(l) * layer_blk_bytes, layer_blk_bytes);
    const BufferView blk_v  = block_v_.view(uint64_t(l) * layer_blk_bytes, layer_blk_bytes);

    // v2 (DFlash2-NAX): dynamic grouped 2-tap conv around attention and MLP (block / tree pass only).
    const bool dyn = cfg_.has_dyn_conv && in_block;
    const uint32_t kp = cfg_.conv_kp_dim;
    const bool p6w = !no_p6w_nd16_opt_ && (H % QW4_ND16_GK == 0u);
    const bool a8 = use_a8 && p6w && !no_p6w_nd16_a8_;

    if (dyn && p6w && !L.a_kp.identity_a) {
        // P6W: fuse input RMSNorm + WHT-128 (+ optional Q8) for a_kp.
        Qw4Nd16RmsNormWhtParams rp{};
        rp.rows = rows; rp.dim = H; rp.x_stride = H; rp.y_stride = H; rp.rot_stride = H;
        rp.eps = cfg_.rms_eps; rp.add_one = 0u; rp.write_y = 1u;
        rp.sign_mode = L.a_kp.sign_mode;
        rp.seed_lo = static_cast<uint32_t>(L.a_kp.sign_seed & 0xFFFFFFFFull);
        rp.seed_hi = static_cast<uint32_t>(L.a_kp.sign_seed >> 32);
        if (a8) {
            const std::array<BufferView, 6> bufs = {x_inout, L.in_norm, L.a_kp.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view(), rot_sx_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128Q8], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 6u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_a8_prerot(s, L.a_kp, rot_buf_.view(), rot_sx_.view(), dyn_buf_.view(), rows, H, kp, 0u,
                                           /*allow_sk=*/true));
        } else {
            const std::array<BufferView, 5> bufs = {x_inout, L.in_norm, L.a_kp.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 5u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.a_kp, rot_buf_.view(), dyn_buf_.view(), rows, H, kp));
        }
        s.stage_barrier();
        if (L.qkv_shared_rot && !L.q_proj.identity_a) {
            Qw4Nd16DynConvWhtParams cp{};
            cp.rows = rows; cp.H = H; cp.group_size = cfg_.conv_group_size; cp.G = cfg_.conv_groups();
            cp.branch = 0u; cp.rot_stride = H; cp.sign_mode = L.q_proj.sign_mode;
            cp.seed_lo = static_cast<uint32_t>(L.q_proj.sign_seed & 0xFFFFFFFFull);
            cp.seed_hi = static_cast<uint32_t>(L.q_proj.sign_seed >> 32);
            cp.block_rows = blk_rows_param;
            if (a8) {
                const std::array<BufferView, 6> cbufs = {norm_buf_.view(), dyn_buf_.view(), L.a_base,
                                                         L.q_proj.sign_bits, rot_buf_.view(), rot_sx_.view()};
                s.dispatch_threadgroups(pipes_[PipeDynConvWht128Q8], H / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u,
                                        cbufs.data(), 6u, &cp, sizeof(cp), 0u);
                s.stage_barrier();
                ND16_TRY(encode_gemm_a8_prerot(s, L.q_proj, rot_buf_.view(), rot_sx_.view(), q_buf_.view(), rows, H, qd));
                ND16_TRY(encode_gemm_a8_prerot(s, L.k_proj, rot_buf_.view(), rot_sx_.view(), k_buf_.view(), rows, H, kvd));
                ND16_TRY(encode_gemm_a8_prerot(s, L.v_proj, rot_buf_.view(), rot_sx_.view(), v_buf_.view(), rows, H, kvd));
            } else {
                const std::array<BufferView, 5> cbufs = {norm_buf_.view(), dyn_buf_.view(), L.a_base,
                                                         L.q_proj.sign_bits, rot_buf_.view()};
                s.dispatch_threadgroups(pipes_[PipeDynConvWht128], H / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u, cbufs.data(),
                                        5u, &cp, sizeof(cp), 0u);
                s.stage_barrier();
                ND16_TRY(encode_gemm_prerot(s, L.q_proj, rot_buf_.view(), q_buf_.view(), rows, H, qd));
                ND16_TRY(encode_gemm_prerot(s, L.k_proj, rot_buf_.view(), k_buf_.view(), rows, H, kvd));
                ND16_TRY(encode_gemm_prerot(s, L.v_proj, rot_buf_.view(), v_buf_.view(), rows, H, kvd));
            }
        } else {
            ND16_TRY(encode_dyn_conv(s, norm_buf_.view(), dyn_buf_.view(), L.a_base, 0u, nullptr, conv_buf_.view(), rows,
                                     blk_rows_param));
            s.stage_barrier();
            if (L.q_proj.identity_a && L.k_proj.identity_a && L.v_proj.identity_a) {
                ND16_TRY(encode_gemm_prerot(s, L.q_proj, conv_buf_.view(), q_buf_.view(), rows, H, qd));
                ND16_TRY(encode_gemm_prerot(s, L.k_proj, conv_buf_.view(), k_buf_.view(), rows, H, kvd));
                ND16_TRY(encode_gemm_prerot(s, L.v_proj, conv_buf_.view(), v_buf_.view(), rows, H, kvd));
            } else {
                ND16_TRY(encode_linear(s, L.q_proj, conv_buf_.view(), q_buf_.view(), rows, H, qd));
                ND16_TRY(encode_linear(s, L.k_proj, conv_buf_.view(), k_buf_.view(), rows, H, kvd));
                ND16_TRY(encode_linear(s, L.v_proj, conv_buf_.view(), v_buf_.view(), rows, H, kvd));
            }
        }
    } else if (!dyn && p6w && L.qkv_shared_rot && !L.q_proj.identity_a) {
        Qw4Nd16RmsNormWhtParams rp{};
        rp.rows = rows; rp.dim = H; rp.x_stride = H; rp.y_stride = H; rp.rot_stride = H;
        rp.eps = cfg_.rms_eps; rp.add_one = 0u; rp.write_y = 0u;
        rp.sign_mode = L.q_proj.sign_mode;
        rp.seed_lo = static_cast<uint32_t>(L.q_proj.sign_seed & 0xFFFFFFFFull);
        rp.seed_hi = static_cast<uint32_t>(L.q_proj.sign_seed >> 32);
        if (a8) {
            const std::array<BufferView, 6> bufs = {x_inout, L.in_norm, L.q_proj.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view(), rot_sx_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128Q8], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 6u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_a8_prerot(s, L.q_proj, rot_buf_.view(), rot_sx_.view(), q_buf_.view(), rows, H, qd));
            ND16_TRY(encode_gemm_a8_prerot(s, L.k_proj, rot_buf_.view(), rot_sx_.view(), k_buf_.view(), rows, H, kvd));
            ND16_TRY(encode_gemm_a8_prerot(s, L.v_proj, rot_buf_.view(), rot_sx_.view(), v_buf_.view(), rows, H, kvd));
        } else {
            const std::array<BufferView, 5> bufs = {x_inout, L.in_norm, L.q_proj.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 5u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.q_proj, rot_buf_.view(), q_buf_.view(), rows, H, qd));
            ND16_TRY(encode_gemm_prerot(s, L.k_proj, rot_buf_.view(), k_buf_.view(), rows, H, kvd));
            ND16_TRY(encode_gemm_prerot(s, L.v_proj, rot_buf_.view(), v_buf_.view(), rows, H, kvd));
        }
    } else {
        ND16_TRY(encode_rmsnorm(s, x_inout, L.in_norm, norm_buf_.view(), rows, H, H, H));
        s.stage_barrier();

        BufferView qkv_src = norm_buf_.view();
        if (dyn) {
            ND16_TRY(encode_linear(s, L.a_kp, norm_buf_.view(), dyn_buf_.view(), rows, H, kp));
            s.stage_barrier();
            ND16_TRY(encode_dyn_conv(s, norm_buf_.view(), dyn_buf_.view(), L.a_base, 0u, nullptr, conv_buf_.view(), rows,
                                     blk_rows_param));
            s.stage_barrier();
            qkv_src = conv_buf_.view();
        }

        if (L.qkv_shared_rot && !L.q_proj.identity_a) {
            ND16_TRY(encode_wht128_rows(s, qkv_src, L.q_proj.sign_bits, rot_buf_.view(), rows, H, H, H,
                                        L.q_proj.sign_mode, L.q_proj.sign_seed));
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.q_proj, rot_buf_.view(), q_buf_.view(), rows, H, qd));
            ND16_TRY(encode_gemm_prerot(s, L.k_proj, rot_buf_.view(), k_buf_.view(), rows, H, kvd));
            ND16_TRY(encode_gemm_prerot(s, L.v_proj, rot_buf_.view(), v_buf_.view(), rows, H, kvd));
        } else if (L.q_proj.identity_a && L.k_proj.identity_a && L.v_proj.identity_a) {
            ND16_TRY(encode_gemm_prerot(s, L.q_proj, qkv_src, q_buf_.view(), rows, H, qd));
            ND16_TRY(encode_gemm_prerot(s, L.k_proj, qkv_src, k_buf_.view(), rows, H, kvd));
            ND16_TRY(encode_gemm_prerot(s, L.v_proj, qkv_src, v_buf_.view(), rows, H, kvd));
        } else {
            ND16_TRY(encode_linear(s, L.q_proj, qkv_src, q_buf_.view(), rows, H, qd));
            ND16_TRY(encode_linear(s, L.k_proj, qkv_src, k_buf_.view(), rows, H, kvd));
            ND16_TRY(encode_linear(s, L.v_proj, qkv_src, v_buf_.view(), rows, H, kvd));
        }
    }
    s.stage_barrier();

    // Per-slot QK-norm/RoPE/KV-append over disjoint projection slices (no barrier between slots -> concurrent GPU overlap).
    const uint64_t slot_q_bytes  = uint64_t(rows_per_slot) * qd * sizeof(uint16_t);
    const uint64_t slot_kv_bytes = uint64_t(rows_per_slot) * kvd * sizeof(uint16_t);
    for (uint32_t b = 0; b < n_slots; ++b) {
        const Slot& sl = slots_[slot_ids[b]];
        const uint32_t pos0 = pos0s[b];
        const BufferView ring_k = sl.ring_k.view(uint64_t(l) * layer_ring_bytes, layer_ring_bytes);
        const BufferView ring_v = sl.ring_v.view(uint64_t(l) * layer_ring_bytes, layer_ring_bytes);
        const BufferView q_b    = q_buf_.view(uint64_t(b) * slot_q_bytes, slot_q_bytes);
        const BufferView k_b    = k_buf_.view(uint64_t(b) * slot_kv_bytes, slot_kv_bytes);
        const BufferView v_b    = v_buf_.view(uint64_t(b) * slot_kv_bytes, slot_kv_bytes);
        const BufferView bk_b   = blk_k.slice(uint64_t(b) * slot_kv_bytes, slot_kv_bytes);
        const BufferView bv_b   = blk_v.slice(uint64_t(b) * slot_kv_bytes, slot_kv_bytes);

        Qw4Nd16QkRopeKvParams rp{};
        rp.rows = rows_per_slot;
        rp.nq = cfg_.heads;
        rp.nkv = cfg_.kv_heads;
        rp.hd = cfg_.head_dim;
        rp.pos0 = pos0;
        rp.ring_cap = cfg_.ring_cap();
        rp.store_mode = in_block ? 1u : 0u;
        rp.eps = cfg_.rms_eps;
        if (in_block) {
            for (uint32_t i = 0; i < rows_per_slot; ++i) {
                const uint8_t d = (depths != nullptr) ? depths[i] : static_cast<uint8_t>(i);
                rp.depth_packed[i >> 2u] |= uint32_t(d) << ((i & 3u) * 8u);
            }
        }
        const BufferView dst_k = in_block ? bk_b : ring_k;
        const BufferView dst_v = in_block ? bv_b : ring_v;
        const std::array<BufferView, 9> bufs = {q_b, k_b, v_b, L.q_norm, L.k_norm, q_b, dst_k, dst_v, inv_freq_.view()};
        s.dispatch_threadgroups(pipes_[PipeQkRopeKv], cfg_.heads + 2u * cfg_.kv_heads, rows_per_slot, 1u, cfg_.head_dim,
                                1u, 1u, bufs.data(), 9u, &rp, sizeof(rp), 0u);
    }
    s.stage_barrier();

    // Per-slot GQA attention over disjoint Q/block_kv/attn_out slices + each slot's ring_k/v (concurrent GPU overlap).
    for (uint32_t b = 0; b < n_slots; ++b) {
        const Slot& sl = slots_[slot_ids[b]];
        const uint32_t pos0 = pos0s[b];
        const BufferView ring_k = sl.ring_k.view(uint64_t(l) * layer_ring_bytes, layer_ring_bytes);
        const BufferView ring_v = sl.ring_v.view(uint64_t(l) * layer_ring_bytes, layer_ring_bytes);
        const BufferView q_b    = q_buf_.view(uint64_t(b) * slot_q_bytes, slot_q_bytes);
        const BufferView bk_b   = blk_k.slice(uint64_t(b) * slot_kv_bytes, slot_kv_bytes);
        const BufferView bv_b   = blk_v.slice(uint64_t(b) * slot_kv_bytes, slot_kv_bytes);
        const BufferView ao_b   = attn_out_.view(uint64_t(b) * slot_q_bytes, slot_q_bytes);

        Qw4Nd16AttnParams ap{};
        ap.rows = rows_per_slot;
        ap.pos0 = pos0;
        ap.nq = cfg_.heads;
        ap.nkv = cfg_.kv_heads;
        ap.hd = cfg_.head_dim;
        ap.ring_cap = cfg_.ring_cap();
        const uint32_t max_pos = pos0 + rows_per_slot - 1u;
        const uint32_t win_lo = (max_pos + 1u > cfg_.sliding_window) ? (max_pos + 1u - cfg_.sliding_window) : 0u;
        ap.ctx_lo = std::max(sl.valid_pos_lo, win_lo);
        ap.in_block = in_block ? 1u : 0u;
        ap.scale = 1.0f / std::sqrt(float(cfg_.head_dim));
        if (in_block) {
            for (uint32_t r = 0; r < rows_per_slot; ++r) {
                ap.anc_mask[r] = (anc_mask != nullptr) ? anc_mask[r] : ((1u << (r + 1u)) - 1u);
            }
        }
        const std::array<BufferView, 6> bufs = {q_b, ring_k, ring_v, bk_b, bv_b, ao_b};
        s.dispatch_threadgroups(pipes_[PipeAttn], cfg_.heads, rows_per_slot, 1u, 128u, 1u, 1u, bufs.data(), 6u, &ap,
                                sizeof(ap), 0u);
    }
    s.stage_barrier();

    // v1: o_proj accumulates the residual in place. v2 dyn-conv: o_proj -> tmp_out (no residual), then conv branch 1
    // with has_res writes x_inout = rA(conv(tmp_out) + x_inout) (out == res element-wise: race-free; x == tmp_out).
    const BufferView o_dst = dyn ? tmp_out_.view() : x_inout;
    const uint32_t   o_mode = dyn ? 0u : QW4_ND16_MODE_RESIDUAL;
    if (!L.o_proj.identity_a) {
        if (a8) {
            ND16_TRY(encode_wht128_q8_rows(s, attn_out_.view(), L.o_proj.sign_bits, rot_buf_.view(), rot_sx_.view(),
                                           rows, qd, qd, qd, L.o_proj.sign_mode, L.o_proj.sign_seed));
            s.stage_barrier();
            ND16_TRY(encode_gemm_a8_prerot(s, L.o_proj, rot_buf_.view(), rot_sx_.view(), o_dst, rows, qd, H, o_mode,
                                           /*allow_sk=*/true));
        } else {
            ND16_TRY(encode_wht128_rows(s, attn_out_.view(), L.o_proj.sign_bits, rot_buf_.view(), rows, qd, qd, qd,
                                        L.o_proj.sign_mode, L.o_proj.sign_seed));
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.o_proj, rot_buf_.view(), o_dst, rows, qd, H, o_mode));
        }
    } else {
        ND16_TRY(encode_gemm_prerot(s, L.o_proj, attn_out_.view(), o_dst, rows, qd, H, o_mode));
    }
    s.stage_barrier();
    if (dyn) {
        const BufferView xr = x_inout;
        ND16_TRY(encode_dyn_conv(s, tmp_out_.view(), dyn_buf_.view(), L.a_base, 1u, &xr, x_inout, rows,
                                 blk_rows_param));
        s.stage_barrier();
    }

    if (dyn && p6w && !L.m_kp.identity_a) {
        Qw4Nd16RmsNormWhtParams rp{};
        rp.rows = rows; rp.dim = H; rp.x_stride = H; rp.y_stride = H; rp.rot_stride = H;
        rp.eps = cfg_.rms_eps; rp.add_one = 0u; rp.write_y = 1u;
        rp.sign_mode = L.m_kp.sign_mode;
        rp.seed_lo = static_cast<uint32_t>(L.m_kp.sign_seed & 0xFFFFFFFFull);
        rp.seed_hi = static_cast<uint32_t>(L.m_kp.sign_seed >> 32);
        if (a8) {
            const std::array<BufferView, 6> bufs = {x_inout, L.post_norm, L.m_kp.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view(), rot_sx_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128Q8], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 6u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_a8_prerot(s, L.m_kp, rot_buf_.view(), rot_sx_.view(), dyn_buf_.view(), rows, H, kp, 0u,
                                           /*allow_sk=*/true));
        } else {
            const std::array<BufferView, 5> bufs = {x_inout, L.post_norm, L.m_kp.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 5u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.m_kp, rot_buf_.view(), dyn_buf_.view(), rows, H, kp));
        }
        s.stage_barrier();
        if (L.gu_shared_rot && !L.gate_proj.identity_a) {
            Qw4Nd16DynConvWhtParams cp{};
            cp.rows = rows; cp.H = H; cp.group_size = cfg_.conv_group_size; cp.G = cfg_.conv_groups();
            cp.branch = 0u; cp.rot_stride = H; cp.sign_mode = L.gate_proj.sign_mode;
            cp.seed_lo = static_cast<uint32_t>(L.gate_proj.sign_seed & 0xFFFFFFFFull);
            cp.seed_hi = static_cast<uint32_t>(L.gate_proj.sign_seed >> 32);
            cp.block_rows = blk_rows_param;
            if (a8) {
                const std::array<BufferView, 6> cbufs = {norm_buf_.view(), dyn_buf_.view(), L.m_base,
                                                         L.gate_proj.sign_bits, rot_buf_.view(), rot_sx_.view()};
                s.dispatch_threadgroups(pipes_[PipeDynConvWht128Q8], H / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u,
                                        cbufs.data(), 6u, &cp, sizeof(cp), 0u);
                s.stage_barrier();
                ND16_TRY(encode_gemm_a8_prerot(s, L.gate_proj, rot_buf_.view(), rot_sx_.view(), gate_buf_.view(), rows,
                                               H, I));
                ND16_TRY(encode_gemm_a8_prerot(s, L.up_proj, rot_buf_.view(), rot_sx_.view(), up_buf_.view(), rows, H,
                                               I));
            } else {
                const std::array<BufferView, 5> cbufs = {norm_buf_.view(), dyn_buf_.view(), L.m_base,
                                                         L.gate_proj.sign_bits, rot_buf_.view()};
                s.dispatch_threadgroups(pipes_[PipeDynConvWht128], H / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u, cbufs.data(),
                                        5u, &cp, sizeof(cp), 0u);
                s.stage_barrier();
                ND16_TRY(encode_gemm_prerot(s, L.gate_proj, rot_buf_.view(), gate_buf_.view(), rows, H, I));
                ND16_TRY(encode_gemm_prerot(s, L.up_proj, rot_buf_.view(), up_buf_.view(), rows, H, I));
            }
        } else {
            ND16_TRY(encode_dyn_conv(s, norm_buf_.view(), dyn_buf_.view(), L.m_base, 0u, nullptr, conv_buf_.view(), rows,
                                     blk_rows_param));
            s.stage_barrier();
            if (L.gate_proj.identity_a && L.up_proj.identity_a) {
                ND16_TRY(encode_gemm_prerot(s, L.gate_proj, conv_buf_.view(), gate_buf_.view(), rows, H, I));
                ND16_TRY(encode_gemm_prerot(s, L.up_proj, conv_buf_.view(), up_buf_.view(), rows, H, I));
            } else {
                ND16_TRY(encode_linear(s, L.gate_proj, conv_buf_.view(), gate_buf_.view(), rows, H, I));
                ND16_TRY(encode_linear(s, L.up_proj, conv_buf_.view(), up_buf_.view(), rows, H, I));
            }
        }
    } else if (!dyn && p6w && L.gu_shared_rot && !L.gate_proj.identity_a) {
        Qw4Nd16RmsNormWhtParams rp{};
        rp.rows = rows; rp.dim = H; rp.x_stride = H; rp.y_stride = H; rp.rot_stride = H;
        rp.eps = cfg_.rms_eps; rp.add_one = 0u; rp.write_y = 0u;
        rp.sign_mode = L.gate_proj.sign_mode;
        rp.seed_lo = static_cast<uint32_t>(L.gate_proj.sign_seed & 0xFFFFFFFFull);
        rp.seed_hi = static_cast<uint32_t>(L.gate_proj.sign_seed >> 32);
        if (a8) {
            const std::array<BufferView, 6> bufs = {x_inout, L.post_norm, L.gate_proj.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view(), rot_sx_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128Q8], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 6u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_a8_prerot(s, L.gate_proj, rot_buf_.view(), rot_sx_.view(), gate_buf_.view(), rows, H, I));
            ND16_TRY(encode_gemm_a8_prerot(s, L.up_proj, rot_buf_.view(), rot_sx_.view(), up_buf_.view(), rows, H, I));
        } else {
            const std::array<BufferView, 5> bufs = {x_inout, L.post_norm, L.gate_proj.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 5u, &rp,
                                    sizeof(rp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.gate_proj, rot_buf_.view(), gate_buf_.view(), rows, H, I));
            ND16_TRY(encode_gemm_prerot(s, L.up_proj, rot_buf_.view(), up_buf_.view(), rows, H, I));
        }
    } else {
        ND16_TRY(encode_rmsnorm(s, x_inout, L.post_norm, norm_buf_.view(), rows, H, H, H));
        s.stage_barrier();

        BufferView gu_src = norm_buf_.view();
        if (dyn) {
            ND16_TRY(encode_linear(s, L.m_kp, norm_buf_.view(), dyn_buf_.view(), rows, H, kp));
            s.stage_barrier();
            ND16_TRY(encode_dyn_conv(s, norm_buf_.view(), dyn_buf_.view(), L.m_base, 0u, nullptr, conv_buf_.view(), rows,
                                     blk_rows_param));
            s.stage_barrier();
            gu_src = conv_buf_.view();
        }

        if (L.gu_shared_rot && !L.gate_proj.identity_a) {
            ND16_TRY(encode_wht128_rows(s, gu_src, L.gate_proj.sign_bits, rot_buf_.view(), rows, H, H, H,
                                        L.gate_proj.sign_mode, L.gate_proj.sign_seed));
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.gate_proj, rot_buf_.view(), gate_buf_.view(), rows, H, I));
            ND16_TRY(encode_gemm_prerot(s, L.up_proj, rot_buf_.view(), up_buf_.view(), rows, H, I));
        } else if (L.gate_proj.identity_a && L.up_proj.identity_a) {
            ND16_TRY(encode_gemm_prerot(s, L.gate_proj, gu_src, gate_buf_.view(), rows, H, I));
            ND16_TRY(encode_gemm_prerot(s, L.up_proj, gu_src, up_buf_.view(), rows, H, I));
        } else {
            ND16_TRY(encode_linear(s, L.gate_proj, gu_src, gate_buf_.view(), rows, H, I));
            ND16_TRY(encode_linear(s, L.up_proj, gu_src, up_buf_.view(), rows, H, I));
        }
    }
    s.stage_barrier();

    if (p6w && !L.down_proj.identity_a && (I % QW4_ND16_GK == 0u)) {
        Qw4Nd16SwigluWhtParams sp{};
        sp.rows = rows; sp.dim = I; sp.rot_stride = I;
        sp.sign_mode = L.down_proj.sign_mode;
        sp.seed_lo = static_cast<uint32_t>(L.down_proj.sign_seed & 0xFFFFFFFFull);
        sp.seed_hi = static_cast<uint32_t>(L.down_proj.sign_seed >> 32);
        if (a8) {
            const std::array<BufferView, 5> bufs = {gate_buf_.view(), up_buf_.view(), L.down_proj.sign_bits,
                                                    rot_buf_.view(), rot_sx_.view()};
            s.dispatch_threadgroups(pipes_[PipeSwigluWht128Q8], I / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u, bufs.data(),
                                    5u, &sp, sizeof(sp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_a8_prerot(s, L.down_proj, rot_buf_.view(), rot_sx_.view(), o_dst, rows, I, H, o_mode,
                                           /*allow_sk=*/true));
        } else {
            const std::array<BufferView, 4> bufs = {gate_buf_.view(), up_buf_.view(), L.down_proj.sign_bits,
                                                    rot_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeSwigluWht128], I / QW4_ND16_GK, rows, 1u, 32u, 1u, 1u, bufs.data(), 4u,
                                    &sp, sizeof(sp), 0u);
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.down_proj, rot_buf_.view(), o_dst, rows, I, H, o_mode));
        }
    } else {
        {
            Qw4Nd16SwigluParams sp{rows, I, 0u, 0u};
            const std::array<BufferView, 3> bufs = {gate_buf_.view(), up_buf_.view(), gate_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeSwiglu], div_up(I, 256u), rows, 1u, 256u, 1u, 1u, bufs.data(), 3u, &sp,
                                    sizeof(sp), 0u);
        }
        s.stage_barrier();

        if (!L.down_proj.identity_a) {
            ND16_TRY(encode_wht128_rows(s, gate_buf_.view(), L.down_proj.sign_bits, rot_buf_.view(), rows, I, I, I,
                                        L.down_proj.sign_mode, L.down_proj.sign_seed));
            s.stage_barrier();
            ND16_TRY(encode_gemm_prerot(s, L.down_proj, rot_buf_.view(), o_dst, rows, I, H, o_mode));
        } else {
            ND16_TRY(encode_gemm_prerot(s, L.down_proj, gate_buf_.view(), o_dst, rows, I, H, o_mode));
        }
    }
    s.stage_barrier();
    if (dyn) {
        const BufferView xr = x_inout;
        ND16_TRY(encode_dyn_conv(s, tmp_out_.view(), dyn_buf_.view(), L.m_base, 1u, &xr, x_inout, rows,
                                 blk_rows_param));
        s.stage_barrier();
    }
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_ingest(MetalCommandStream& s, uint32_t slot, const BufferView& taps,
                                      uint32_t tap_row_stride_elems, uint32_t rows, uint32_t pos0) {
    if (slot >= slots_.size()) return nd16_bad("encode_ingest: slot out of range");
    if (rows == 0u || rows > kNd16MaxIngestRows) {
        return nd16_bad("encode_ingest: rows must be in 1.." + std::to_string(kNd16MaxIngestRows));
    }
    const uint32_t Fin = cfg_.fusion_in();
    const uint32_t H = cfg_.hidden;
    const uint32_t ts = tap_row_stride_elems ? tap_row_stride_elems : Fin;
    if (ts != Fin) return nd16_err(ErrorCode::Unsupported, "encode_ingest: packed dense taps expected");
    if (taps.size < uint64_t(rows) * Fin * 2ULL) return nd16_bad("encode_ingest: taps view too small");

    Slot& sl = slots_[slot];
    // Within one sequence ingest is always sequential (pos0 == kv_len). Any mismatch means a new request (cold
    // pos0 == 0, or prefix-cache resume at pos0 > 0) reuses this slot: drop stale ring K/V from the previous owner.
    // DYNAMO_NO_P6G_ND16_ALIGN=1 restores the legacy rule (only a forward jump invalidates).
    if (legacy_align_) {
        if (pos0 > sl.kv_len) sl.valid_pos_lo = pos0;
    } else if (pos0 == 0u) {
        sl.valid_pos_lo = 0u;
    } else if (pos0 != sl.kv_len) {
        sl.valid_pos_lo = pos0;
    }

    // v2: grouped tap RMSNorm is optional; without it `taps` feed fc directly (DFlash2 `ref_ingest_rows`).
    BufferView fc_src = taps;
    if (cfg_.use_group_rms) {
        Qw4Nd16GroupRmsParams gp{rows, cfg_.fusion_chunks(), cfg_.target_hidden, cfg_.rms_eps};
        const std::array<BufferView, 2> bufs = {taps, fused_.view()};
        s.dispatch_threadgroups(pipes_[PipeGroupRms], gp.n_chunks, rows, 1u, 256u, 1u, 1u, bufs.data(), 2u, &gp,
                                sizeof(gp), 0u);
        s.stage_barrier();
        fc_src = fused_.view();
    }

    if (!fc_.identity_a) {
        ND16_TRY(encode_wht128_rows(s, fc_src, fc_.sign_bits, rot_buf_.view(), rows, Fin, Fin, Fin, fc_.sign_mode,
                                    fc_.sign_seed));
        s.stage_barrier();
        ND16_TRY(encode_gemm_prerot(s, fc_, rot_buf_.view(), hfinal_.view(), rows, Fin, H));
    } else {
        ND16_TRY(encode_gemm_prerot(s, fc_, fc_src, hfinal_.view(), rows, Fin, H));
    }
    s.stage_barrier();
    ND16_TRY(encode_rmsnorm(s, hfinal_.view(), hidden_norm_, hfinal_.view(), rows, H, H, H));
    s.stage_barrier();

    if (cfg_.direct_kv_ingest) {
        // Direct cross-attention ingest: only k_proj / v_proj of hfinal -> k_norm + NeoX RoPE (K) / copy (V) into the
        // ring at pos0 + r. No q_proj / attention / o_proj / MLP, and block_k / block_v are untouched.
        const uint32_t kvd = cfg_.kv_dim();
        const uint64_t layer_ring_bytes = uint64_t(cfg_.ring_cap()) * kvd * sizeof(uint16_t);
        for (uint32_t l = 0; l < cfg_.layers; ++l) {
            const Layer& L = layers_[l];
            if (L.kv_shared_rot && !L.k_proj.identity_a) {
                ND16_TRY(encode_wht128_rows(s, hfinal_.view(), L.k_proj.sign_bits, rot_buf_.view(), rows, H, H, H,
                                            L.k_proj.sign_mode, L.k_proj.sign_seed));
                s.stage_barrier();
                ND16_TRY(encode_gemm_prerot(s, L.k_proj, rot_buf_.view(), k_buf_.view(), rows, H, kvd));
                ND16_TRY(encode_gemm_prerot(s, L.v_proj, rot_buf_.view(), v_buf_.view(), rows, H, kvd));
            } else if (L.k_proj.identity_a && L.v_proj.identity_a) {
                ND16_TRY(encode_gemm_prerot(s, L.k_proj, hfinal_.view(), k_buf_.view(), rows, H, kvd));
                ND16_TRY(encode_gemm_prerot(s, L.v_proj, hfinal_.view(), v_buf_.view(), rows, H, kvd));
            } else {
                ND16_TRY(encode_linear(s, L.k_proj, hfinal_.view(), k_buf_.view(), rows, H, kvd));
                ND16_TRY(encode_linear(s, L.v_proj, hfinal_.view(), v_buf_.view(), rows, H, kvd));
            }
            s.stage_barrier();

            Qw4Nd16QkRopeKvParams rp{};
            rp.rows = rows;
            rp.nq = 0u; // no query heads: q_in / q_norm / q_out are bound (valid views) but never used
            rp.nkv = cfg_.kv_heads;
            rp.hd = cfg_.head_dim;
            rp.pos0 = pos0;
            rp.ring_cap = cfg_.ring_cap();
            rp.store_mode = 0u;
            rp.eps = cfg_.rms_eps;
            const BufferView ring_k = sl.ring_k.view(uint64_t(l) * layer_ring_bytes, layer_ring_bytes);
            const BufferView ring_v = sl.ring_v.view(uint64_t(l) * layer_ring_bytes, layer_ring_bytes);
            const std::array<BufferView, 9> bufs = {q_buf_.view(), k_buf_.view(), v_buf_.view(), L.q_norm,
                                                    L.k_norm,      q_buf_.view(), ring_k,        ring_v,
                                                    inv_freq_.view()};
            s.dispatch_threadgroups(pipes_[PipeQkRopeKv], 2u * cfg_.kv_heads, rows, 1u, cfg_.head_dim, 1u, 1u,
                                    bufs.data(), 9u, &rp, sizeof(rp), 0u);
            s.stage_barrier();
        }
    } else {
        for (uint32_t l = 0; l < cfg_.layers; ++l) {
            ND16_TRY(encode_layer_pass(s, l, sl, hfinal_.view(), pos0, rows, /*in_block=*/false, nullptr, nullptr));
        }
    }
    sl.kv_len = pos0 + rows;
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_block(MetalCommandStream& s, uint32_t slot, const BufferView& x0, uint32_t pos0,
                                     uint32_t rows, const uint32_t* anc_mask, const uint8_t* depths,
                                     bool fused_shortlist_top2, bool use_a8) {
    if (slot >= slots_.size()) return nd16_bad("encode_block: slot out of range");
    if (rows == 0u || rows > cfg_.block_size) return nd16_bad("encode_block: rows must be in 1..block_size");
    if (rows <= cfg_.output_row_offset) {
        return nd16_bad("encode_block: rows must exceed output_row_offset");
    }
    Slot& sl = slots_[slot];
    if (pos0 < sl.valid_pos_lo || pos0 > sl.kv_len) {
        return nd16_bad("encode_block: anchor pos0 out of valid ring range [valid_pos_lo, kv_len]");
    }
    sl.kv_len = pos0;
    const uint32_t H = cfg_.hidden;
    if (x0.size < uint64_t(rows) * H * 2ULL) return nd16_bad("encode_block: x0 view too small");

    s.copy_buffer(x0, hfinal_.view(), uint64_t(rows) * H * 2ULL);
    s.stage_barrier(StageBarrier::BlitToDispatch);

    const bool p6w = !no_p6w_nd16_opt_ && (H % QW4_ND16_GK == 0u);
    const bool a8 = use_a8 && p6w && !no_p6w_nd16_a8_;

    for (uint32_t l = 0; l < cfg_.layers; ++l) {
        ND16_TRY(encode_layer_pass(s, l, sl, hfinal_.view(), pos0, rows, /*in_block=*/true, anc_mask, depths, a8));
    }
    const uint32_t out_off = cfg_.output_row_offset;
    const uint32_t out_rows = rows - out_off;
    const BufferView h_out = hfinal_.view(uint64_t(out_off) * H * 2ULL, uint64_t(out_rows) * H * 2ULL);
    BufferView head_in = norm_buf_.view();
    bool head_is_a8 = false;
    if (!shortlist_head_.identity_a && p6w) {
        Qw4Nd16RmsNormWhtParams rp{};
        rp.rows = out_rows; rp.dim = H; rp.x_stride = H; rp.y_stride = H; rp.rot_stride = H;
        rp.eps = cfg_.rms_eps; rp.add_one = 0u; rp.write_y = 0u;
        rp.sign_mode = shortlist_head_.sign_mode;
        rp.seed_lo = static_cast<uint32_t>(shortlist_head_.sign_seed & 0xFFFFFFFFull);
        rp.seed_hi = static_cast<uint32_t>(shortlist_head_.sign_seed >> 32);
        if (a8) {
            const std::array<BufferView, 6> bufs = {h_out, final_norm_, shortlist_head_.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view(), rot_sx_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128Q8], out_rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 6u, &rp,
                                    sizeof(rp), 0u);
            head_is_a8 = true;
        } else {
            const std::array<BufferView, 5> bufs = {h_out, final_norm_, shortlist_head_.sign_bits, norm_buf_.view(),
                                                    rot_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128], out_rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 5u, &rp,
                                    sizeof(rp), 0u);
        }
        s.stage_barrier();
        head_in = rot_buf_.view();
    } else {
        ND16_TRY(encode_rmsnorm(s, h_out, final_norm_, norm_buf_.view(), out_rows, H, H, H));
        s.stage_barrier();
        if (!shortlist_head_.identity_a) {
            ND16_TRY(encode_wht128_rows(s, norm_buf_.view(), shortlist_head_.sign_bits, rot_buf_.view(), out_rows, H, H,
                                        H, shortlist_head_.sign_mode, shortlist_head_.sign_seed));
            s.stage_barrier();
            head_in = rot_buf_.view();
        }
    }

    const uint32_t n_blocks = div_up(cfg_.shortlist_size, QW4_ND16_SG128_BN);
    const bool use_fused_top2 =
        fused_shortlist_top2 && !topk_enabled_ && !no_p6w_nd16_opt_ && out_rows <= QW4_ND16_BM &&
        logits_.size >= uint64_t(out_rows) * uint64_t(n_blocks) * sizeof(Qw4Nd16ShortlistBlock);
    if (use_fused_top2) {
        Qw4Nd16NaxParams np{};
        np.M = out_rows; np.N = cfg_.shortlist_size; np.K = H;
        np.x_stride = H; np.y_stride = cfg_.shortlist_size;
        np.mode = QW4_ND16_MODE_OUT_F32 | (shortlist_head_.scale_bf16 ? QW4_ND16_MODE_SCALE_BF16 : 0u);
        np.amode = QW4_ND16_A_BF16;
        if (head_is_a8) {
            const std::array<BufferView, 5> nbufs = {shortlist_head_.w, shortlist_head_.s, head_in, rot_sx_.view(),
                                                     logits_.view()};
            s.dispatch_threadgroups(pipes_[PipeShortlistNaxA8Top2], n_blocks, 1u, 1u, 128u, 1u, 1u, nbufs.data(), 5u,
                                    &np, sizeof(np), 0u);
        } else {
            const std::array<BufferView, 4> nbufs = {shortlist_head_.w, shortlist_head_.s, head_in, logits_.view()};
            s.dispatch_threadgroups(pipes_[PipeShortlistNaxTop2], n_blocks, 1u, 1u, 128u, 1u, 1u, nbufs.data(), 4u, &np,
                                    sizeof(np), 0u);
        }
        s.stage_barrier();
        Qw4Nd16ShortlistReduceParams rp{out_rows, cfg_.shortlist_size, n_blocks, 0u};
        const std::array<BufferView, 4> rbufs = {logits_.view(), shortlist_lut_, top_ids_.view(), top_probs_.view()};
        s.dispatch_threadgroups(pipes_[PipeShortlistTop2Reduce], out_rows, 1u, 1u, 256u, 1u, 1u, rbufs.data(), 4u, &rp,
                                sizeof(rp), 0u);
        return Status::Ok();
    }

    if (head_is_a8) {
        ND16_TRY(encode_gemm_a8_prerot(s, shortlist_head_, head_in, rot_sx_.view(), logits_.view(), out_rows, H,
                                       cfg_.shortlist_size, QW4_ND16_MODE_OUT_F32));
    } else {
        ND16_TRY(encode_gemm_prerot(s, shortlist_head_, head_in, logits_.view(), out_rows, H, cfg_.shortlist_size,
                                    QW4_ND16_MODE_OUT_F32));
    }
    s.stage_barrier();

    {
        Qw4Nd16ShortlistParams sp{out_rows, cfg_.shortlist_size, cfg_.shortlist_size, 0u};
        if (topk_enabled_) {
            // Phase T: top-16 + log-softmax + none mass; top_ids / top_probs bit-identical to the top2 kernel.
            const std::array<BufferView, 7> bufs = {logits_.view(),    shortlist_lut_,   top_ids_.view(),
                                                    top_probs_.view(), top_k_ids_.view(), top_k_lp_.view(),
                                                    none_lp_.view()};
            s.dispatch_threadgroups(pipes_[PipeShortlistTopK], out_rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 7u, &sp,
                                    sizeof(sp), 0u);
        } else {
            const std::array<BufferView, 4> bufs = {logits_.view(), shortlist_lut_, top_ids_.view(),
                                                    top_probs_.view()};
            s.dispatch_threadgroups(pipes_[PipeShortlistTop2], out_rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 4u, &sp,
                                    sizeof(sp), 0u);
        }
    }
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_block_batch(MetalCommandStream& s, const uint32_t* slot_ids, const uint32_t* pos0s,
                                           uint32_t n_slots, const BufferView& x0_batch, uint32_t rows,
                                           bool fused_shortlist_top2, bool use_a8) {
    if (slot_ids == nullptr || pos0s == nullptr) return nd16_bad("encode_block_batch: null slot_ids/pos0s");
    if (n_slots == 0u || n_slots > kNd16MaxBatchSlots) {
        return nd16_bad("encode_block_batch: n_slots must be in 1..4");
    }
    if (rows == 0u || rows > cfg_.block_size || rows <= cfg_.output_row_offset) {
        return nd16_bad("encode_block_batch: rows must be in (output_row_offset, block_size]");
    }
    const uint32_t total_rows = n_slots * rows;
    if (total_rows > max_blk_rows_) {
        return nd16_bad("encode_block_batch: total_rows exceeds allocated multi-slot scratch");
    }
    for (uint32_t b = 0; b < n_slots; ++b) {
        if (slot_ids[b] >= slots_.size()) return nd16_bad("encode_block_batch: slot out of range");
        const Slot& sl = slots_[slot_ids[b]];
        if (pos0s[b] < sl.valid_pos_lo || pos0s[b] > sl.kv_len) {
            return nd16_bad("encode_block_batch: anchor pos0 out of valid ring range [valid_pos_lo, kv_len]");
        }
    }
    const uint32_t H = cfg_.hidden;
    if (x0_batch.size < uint64_t(total_rows) * H * 2ULL) {
        return nd16_bad("encode_block_batch: x0_batch view too small");
    }
    for (uint32_t b = 0; b < n_slots; ++b) {
        slots_[slot_ids[b]].kv_len = pos0s[b];
    }

    s.copy_buffer(x0_batch, hfinal_.view(), uint64_t(total_rows) * H * 2ULL);
    s.stage_barrier(StageBarrier::BlitToDispatch);

    const bool p6w = !no_p6w_nd16_opt_ && (H % QW4_ND16_GK == 0u);
    const bool a8 = use_a8 && p6w && !no_p6w_nd16_a8_;

    for (uint32_t l = 0; l < cfg_.layers; ++l) {
        ND16_TRY(encode_layer_pass_multi(s, l, slot_ids, pos0s, n_slots, hfinal_.view(), rows, /*in_block=*/true,
                                         nullptr, nullptr, a8));
    }

    // Final norm + shortlist head over all `total_rows = n_slots * rows` rows so `BM=16` NAX tiles stay aligned.
    BufferView head_in = norm_buf_.view();
    bool head_is_a8 = false;
    if (!shortlist_head_.identity_a && p6w) {
        Qw4Nd16RmsNormWhtParams rp{};
        rp.rows = total_rows; rp.dim = H; rp.x_stride = H; rp.y_stride = H; rp.rot_stride = H;
        rp.eps = cfg_.rms_eps; rp.add_one = 0u; rp.write_y = 0u;
        rp.sign_mode = shortlist_head_.sign_mode;
        rp.seed_lo = static_cast<uint32_t>(shortlist_head_.sign_seed & 0xFFFFFFFFull);
        rp.seed_hi = static_cast<uint32_t>(shortlist_head_.sign_seed >> 32);
        if (a8) {
            const std::array<BufferView, 6> bufs = {hfinal_.view(), final_norm_, shortlist_head_.sign_bits,
                                                    norm_buf_.view(), rot_buf_.view(), rot_sx_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128Q8], total_rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 6u, &rp,
                                    sizeof(rp), 0u);
            head_is_a8 = true;
        } else {
            const std::array<BufferView, 5> bufs = {hfinal_.view(), final_norm_, shortlist_head_.sign_bits,
                                                    norm_buf_.view(), rot_buf_.view()};
            s.dispatch_threadgroups(pipes_[PipeRmsNormWht128], total_rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 5u, &rp,
                                    sizeof(rp), 0u);
        }
        s.stage_barrier();
        head_in = rot_buf_.view();
    } else {
        ND16_TRY(encode_rmsnorm(s, hfinal_.view(), final_norm_, norm_buf_.view(), total_rows, H, H, H));
        s.stage_barrier();
        if (!shortlist_head_.identity_a) {
            ND16_TRY(encode_wht128_rows(s, norm_buf_.view(), shortlist_head_.sign_bits, rot_buf_.view(), total_rows, H,
                                        H, H, shortlist_head_.sign_mode, shortlist_head_.sign_seed));
            s.stage_barrier();
            head_in = rot_buf_.view();
        }
    }

    const uint32_t n_blocks = div_up(cfg_.shortlist_size, QW4_ND16_SG128_BN);
    const bool use_fused_top2 =
        fused_shortlist_top2 && !no_p6w_nd16_opt_ &&
        logits_.size >= uint64_t(total_rows) * uint64_t(n_blocks) * sizeof(Qw4Nd16ShortlistBlock);
    if (use_fused_top2) {
        Qw4Nd16NaxParams np{};
        np.M = total_rows; np.N = cfg_.shortlist_size; np.K = H;
        np.x_stride = H; np.y_stride = cfg_.shortlist_size;
        np.mode = QW4_ND16_MODE_OUT_F32 | (shortlist_head_.scale_bf16 ? QW4_ND16_MODE_SCALE_BF16 : 0u);
        np.amode = QW4_ND16_A_BF16;
        const uint32_t m_tiles = div_up(total_rows, QW4_ND16_BM);
        if (head_is_a8) {
            const std::array<BufferView, 5> nbufs = {shortlist_head_.w, shortlist_head_.s, head_in, rot_sx_.view(),
                                                     logits_.view()};
            s.dispatch_threadgroups(pipes_[PipeShortlistNaxA8Top2], n_blocks, m_tiles, 1u, 128u, 1u, 1u, nbufs.data(),
                                    5u, &np, sizeof(np), 0u);
        } else {
            const std::array<BufferView, 4> nbufs = {shortlist_head_.w, shortlist_head_.s, head_in, logits_.view()};
            s.dispatch_threadgroups(pipes_[PipeShortlistNaxTop2], n_blocks, m_tiles, 1u, 128u, 1u, 1u, nbufs.data(),
                                    4u, &np, sizeof(np), 0u);
        }
        s.stage_barrier();
        Qw4Nd16ShortlistReduceParams rp{total_rows, cfg_.shortlist_size, n_blocks, 0u};
        const std::array<BufferView, 4> rbufs = {logits_.view(), shortlist_lut_, top_ids_.view(), top_probs_.view()};
        s.dispatch_threadgroups(pipes_[PipeShortlistTop2Reduce], total_rows, 1u, 1u, 256u, 1u, 1u, rbufs.data(), 4u,
                                &rp, sizeof(rp), 0u);
        return Status::Ok();
    }

    // Fallback (unfused shortlist logits): loop per slot so `logits_` stays [block_size, V_s].
    const uint64_t row_in_bytes = uint64_t(H) * (head_is_a8 ? 1ULL : 2ULL);
    const uint64_t row_sx_bytes = uint64_t(H / QW4_ND16_GK) * sizeof(float);
    for (uint32_t b = 0; b < n_slots; ++b) {
        const BufferView hi_b = head_in.slice(uint64_t(b) * rows * row_in_bytes, uint64_t(rows) * row_in_bytes);
        if (head_is_a8) {
            const BufferView sx_b = rot_sx_.view(uint64_t(b) * rows * row_sx_bytes);
            ND16_TRY(encode_gemm_a8_prerot(s, shortlist_head_, hi_b, sx_b, logits_.view(), rows, H, cfg_.shortlist_size,
                                           QW4_ND16_MODE_OUT_F32));
        } else {
            ND16_TRY(encode_gemm_prerot(s, shortlist_head_, hi_b, logits_.view(), rows, H, cfg_.shortlist_size,
                                        QW4_ND16_MODE_OUT_F32));
        }
        s.stage_barrier();
        Qw4Nd16ShortlistParams sp{rows, cfg_.shortlist_size, cfg_.shortlist_size, 0u};
        const uint64_t out_off = uint64_t(b) * rows * 2ULL * 4ULL;
        const std::array<BufferView, 4> bufs = {logits_.view(), shortlist_lut_, top_ids_.view(out_off),
                                                top_probs_.view(out_off)};
        s.dispatch_threadgroups(pipes_[PipeShortlistTop2], rows, 1u, 1u, 256u, 1u, 1u, bufs.data(), 4u, &sp, sizeof(sp),
                                0u);
        if (b + 1u < n_slots) s.stage_barrier();
    }
    return Status::Ok();
}

uint32_t Qwen4NaxDraft16::stage_carry_from_topk(uint32_t src_row0, uint32_t n, uint32_t k_carry) noexcept {
    const uint32_t B = cfg_.block_size;
    if (!top_k_ids_.valid() || !carry_ids_.valid()) return 0u;
    if (n == 0u || k_carry == 0u || k_carry > QW4_ND16_CARRY_MAX || n + 1u > B || src_row0 + n > B) return 0u;
    const int32_t* tk_ids = top_k_ids_host();
    const float*   tk_lp = top_k_lp_host();
    int32_t*       c_ids = carry_ids_host();
    float*         c_w = carry_weights_host();
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t src = src_row0 + j;
        const uint32_t dst = j + 1u;
        double sum = 0.0;
        float  w[QW4_ND16_CARRY_MAX] = {};
        for (uint32_t c = 0; c < QW4_ND16_CARRY_MAX; ++c) {
            c_ids[size_t(dst) * QW4_ND16_CARRY_MAX + c] = -1;
            c_w[size_t(dst) * QW4_ND16_CARRY_MAX + c] = 0.0f;
        }
        for (uint32_t c = 0; c < k_carry; ++c) {
            const int32_t id = tk_ids[size_t(src) * QW4_ND16_TOPK + c];
            const float   lp = tk_lp[size_t(src) * QW4_ND16_TOPK + c];
            if (id < 0 || !std::isfinite(lp)) continue;
            w[c] = std::exp(lp);
            sum += double(w[c]);
            c_ids[size_t(dst) * QW4_ND16_CARRY_MAX + c] = id;
        }
        if (!(sum > 0.0)) continue;
        for (uint32_t c = 0; c < k_carry; ++c) {
            c_w[size_t(dst) * QW4_ND16_CARRY_MAX + c] = float(double(w[c]) / sum);
        }
    }
    return n;
}

Status Qwen4NaxDraft16::encode_embed_carry(MetalCommandStream& s, const BufferView& embed, uint32_t vocab,
                                           int32_t anchor_tok, uint32_t rows, uint32_t carry_rows, uint32_t k_carry,
                                           float beta, const BufferView* x0_out) const {
    const uint32_t H = cfg_.hidden;
    if (!carry_ids_.valid()) {
        return nd16_err(ErrorCode::Unsupported, "encode_embed_carry: bundle has no Prediction Carry / LiteTree buffers");
    }
    if (rows == 0u || rows > cfg_.block_size) return nd16_bad("encode_embed_carry: rows must be in 1..block_size");
    if (vocab == 0u || embed.size < uint64_t(vocab) * H * 2ULL) {
        return nd16_bad("encode_embed_carry: embed view smaller than [vocab, hidden] BF16");
    }
    if (anchor_tok < 0 || uint32_t(anchor_tok) >= vocab) return nd16_bad("encode_embed_carry: anchor out of range");
    if (cfg_.mask_token_id < 0 || uint32_t(cfg_.mask_token_id) >= vocab) {
        return nd16_bad("encode_embed_carry: mask_token_id out of range");
    }
    if (carry_rows >= rows) return nd16_bad("encode_embed_carry: carry_rows must be <= rows - 1");
    if (k_carry > QW4_ND16_CARRY_MAX) return nd16_bad("encode_embed_carry: k_carry must be <= 8");
    if (!(beta >= 0.0f && beta <= 1.0f)) return nd16_bad("encode_embed_carry: beta must be in [0, 1]");
    const BufferView out = (x0_out != nullptr) ? *x0_out : x0_.view();
    if (out.size < uint64_t(rows) * H * 2ULL) return nd16_bad("encode_embed_carry: x0 view too small");

    Qw4Nd16EmbedCarryParams p{};
    p.rows = rows;
    p.H = H;
    p.V = vocab;
    p.anchor_tok = static_cast<uint32_t>(anchor_tok);
    p.mask_id = static_cast<uint32_t>(cfg_.mask_token_id);
    p.carry_rows = (carry_env_off_ || k_carry == 0u) ? 0u : carry_rows;
    p.k_carry = k_carry;
    p.carry_stride = QW4_ND16_CARRY_MAX;
    p.beta = beta;
    const std::array<BufferView, 4> bufs = {embed, carry_ids_.view(), carry_w_.view(), out};
    s.dispatch_threadgroups(pipes_[PipeEmbedCarry], div_up(H, 256u), rows, 1u, 256u, 1u, 1u, bufs.data(), 4u, &p,
                            sizeof(p), 0u);
    return Status::Ok();
}

Status Qwen4NaxDraft16::encode_embed_carry_fitq(MetalCommandStream& s, const BufferView& u8_table,
                                                const BufferView& scales_f16, uint32_t vocab, int32_t anchor_tok,
                                                uint32_t rows, uint32_t carry_rows, uint32_t k_carry, float beta,
                                                const BufferView* x0_out) const {
    const uint32_t H = cfg_.hidden;
    if (!carry_ids_.valid()) {
        return nd16_err(ErrorCode::Unsupported,
                        "encode_embed_carry_fitq: bundle has no Prediction Carry / LiteTree buffers");
    }
    if (rows == 0u || rows > cfg_.block_size) return nd16_bad("encode_embed_carry_fitq: rows must be in 1..block_size");
    if (vocab == 0u || !u8_table.valid() || u8_table.size < uint64_t(vocab) * H) {
        return nd16_bad("encode_embed_carry_fitq: u8 table smaller than [vocab, hidden] u8");
    }
    if (!scales_f16.valid() || scales_f16.size < uint64_t(vocab) * 2ULL) {
        return nd16_bad("encode_embed_carry_fitq: scale view smaller than [vocab] fp16");
    }
    if (anchor_tok < 0 || uint32_t(anchor_tok) >= vocab) {
        return nd16_bad("encode_embed_carry_fitq: anchor out of range");
    }
    if (cfg_.mask_token_id < 0 || uint32_t(cfg_.mask_token_id) >= vocab) {
        return nd16_bad("encode_embed_carry_fitq: mask_token_id out of range");
    }
    if (carry_rows >= rows) return nd16_bad("encode_embed_carry_fitq: carry_rows must be <= rows - 1");
    if (k_carry > QW4_ND16_CARRY_MAX) return nd16_bad("encode_embed_carry_fitq: k_carry must be <= 8");
    if (!(beta >= 0.0f && beta <= 1.0f)) return nd16_bad("encode_embed_carry_fitq: beta must be in [0, 1]");
    const BufferView out = (x0_out != nullptr) ? *x0_out : x0_.view();
    if (out.size < uint64_t(rows) * H * 2ULL) return nd16_bad("encode_embed_carry_fitq: x0 view too small");

    Qw4Nd16EmbedCarryParams p{};
    p.rows = rows;
    p.H = H;
    p.V = vocab;
    p.anchor_tok = static_cast<uint32_t>(anchor_tok);
    p.mask_id = static_cast<uint32_t>(cfg_.mask_token_id);
    p.carry_rows = (carry_env_off_ || k_carry == 0u) ? 0u : carry_rows;
    p.k_carry = k_carry;
    p.carry_stride = QW4_ND16_CARRY_MAX;
    p.beta = beta;
    const std::array<BufferView, 5> bufs = {u8_table, scales_f16, carry_ids_.view(), carry_w_.view(), out};
    s.dispatch_threadgroups(pipes_[PipeEmbedCarryFitq], div_up(H, 256u), rows, 1u, 256u, 1u, 1u, bufs.data(), 5u, &p,
                            sizeof(p), 0u);
    return Status::Ok();
}

Status Qwen4NaxDraft16::propose_tree(MetalCommandStream& s, uint32_t slot, const BufferView& x0, int32_t anchor_tok,
                                     uint32_t pos0, uint32_t max_branches, float branch_prob_thresh, TreePlan* out_plan,
                                     bool manage_frame) {
    if (out_plan == nullptr) return nd16_bad("propose_tree: null out_plan");
    const uint32_t B = cfg_.block_size;
    if (manage_frame) {
        ND16_TRY(s.begin_frame());
    }
    ND16_TRY(encode_block(s, slot, x0, pos0, B, nullptr, nullptr));
    uint64_t ev = 0u;
    ND16_TRY(s.commit(&ev));
    ND16_TRY(s.wait_event(ev));

    const auto* tids   = static_cast<const int32_t*>(top_ids_.host_ptr);
    const auto* tprobs = static_cast<const float*>(top_probs_.host_ptr);
    return build_plan_from_top2(anchor_tok, B, max_branches, branch_prob_thresh, tids, tprobs, out_plan);
}

Status Qwen4NaxDraft16::build_plan_from_top2(int32_t anchor_tok, uint32_t max_k, uint32_t max_branches,
                                             float branch_prob_thresh, const int32_t* tids, const float* tprobs,
                                             TreePlan* out_plan) const {
    if (out_plan == nullptr) return nd16_bad("build_plan_from_top2: null out_plan");
    if (max_k == 0u || max_k > cfg_.block_size || max_k > kMaxTreeRows) {
        return nd16_bad("build_plan_from_top2: max_k must be in 1..block_size");
    }
    if (max_k > 1u && (tids == nullptr || tprobs == nullptr)) {
        return nd16_bad("build_plan_from_top2: null top-2 arrays");
    }
    const uint32_t B = max_k;

    const uint32_t branch_cap = std::min(max_branches, kMaxTreeBranchPointsLegacy);
    if (branch_cap == 0u || B <= 2u) {
        int32_t linear_toks[kMaxTreeRows] = {};
        linear_toks[0] = anchor_tok;
        for (uint32_t r = 1u; r < B; ++r) {
            linear_toks[r] = tids[size_t(r - 1u) * 2u + 0u];
        }
        return build_tree_plan_linear(linear_toks, B, out_plan);
    }

    // Build candidate tree adjacency over B-sized capacity first, then serialize in DFS preorder via emit().
    struct TempNode {
        int32_t tok = 0;
        int32_t c0  = -1;
        int32_t c1  = -1;
    };
    std::array<TempNode, kMaxTreeRows> nodes{};
    nodes[0].tok = anchor_tok;
    uint32_t total = 1u;
    uint32_t branches_added = 0u;

    // Greedy reserve: count candidate branch opportunities in rows 0..B-2, keeping primary chain as deep as possible.
    std::vector<uint32_t> branch_rows;
    branch_rows.reserve(branch_cap);
    for (uint32_t r = 0u; r + 1u < B && branch_rows.size() < branch_cap; ++r) {
        const int32_t id0 = tids[size_t(r) * 2u + 0u];
        const int32_t id1 = tids[size_t(r) * 2u + 1u];
        const float   p1  = tprobs[size_t(r) * 2u + 1u];
        if (id1 != id0 && p1 >= branch_prob_thresh && (B - 1u - branch_rows.size()) > r) {
            branch_rows.push_back(r);
        }
    }

    const uint32_t trunk_drafts = B - 1u - static_cast<uint32_t>(branch_rows.size());
    int32_t trunk_node[kMaxTreeRows] = {};
    trunk_node[0] = 0;
    for (uint32_t d = 0u; d < trunk_drafts; ++d) {
        const int32_t child_id = static_cast<int32_t>(total++);
        nodes[child_id].tok = tids[size_t(d) * 2u + 0u];
        nodes[trunk_node[d]].c0 = child_id;
        trunk_node[d + 1u] = child_id;
    }
    for (uint32_t r : branch_rows) {
        if (r >= trunk_drafts || total >= B || branches_added >= branch_cap) continue;
        const int32_t alt_id = static_cast<int32_t>(total++);
        nodes[alt_id].tok = tids[size_t(r) * 2u + 1u];
        nodes[trunk_node[r]].c1 = alt_id;
        ++branches_added;
    }

    int32_t out_toks[kMaxTreeRows]    = {};
    int8_t  out_parents[kMaxTreeRows] = {};
    uint32_t out_idx = 0u;

    auto emit = [&](auto& self, int32_t u, int8_t p_out) -> void {
        const int32_t cur = static_cast<int32_t>(out_idx++);
        out_toks[cur] = nodes[u].tok;
        out_parents[cur] = p_out;
        if (nodes[u].c0 >= 0) self(self, nodes[u].c0, static_cast<int8_t>(cur));
        if (nodes[u].c1 >= 0) self(self, nodes[u].c1, static_cast<int8_t>(cur));
    };
    emit(emit, 0, int8_t(-1));

    return build_tree_plan_branched(out_toks, out_parents, out_idx, out_plan);
}

} // namespace dynamo::qwen4

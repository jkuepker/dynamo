// src/model/dspark_drafter.cpp — GPU-resident DSpark MTP7 Drafter & AdaptiveSpecState cut(r).

#include "dspark_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// M1: moved verbatim into `namespace dynamo::inkling2` (pure move; no numeric/dispatch-order changes).
// `AdaptiveSpecState` is a public `dynamo::` type (include/dynamo/engine.hpp) and stays in `namespace dynamo`.
namespace dynamo::inkling2 {

namespace {

// Must match shaders/dspark_ops.metal parameter structs byte-for-byte.
struct DSparkFuseParams {
    uint32_t num_commit;
    uint32_t pos0;
    uint32_t hidden_size;
    float    eps;
};

struct DSparkGemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_f32;
    uint32_t add_residual;
    uint32_t amax_stride;
    float    outer_denom;
    uint32_t pad;
};

struct DSparkCtxKvRopeParams {
    uint32_t num_commit;
    uint32_t pos0;
    uint32_t kv_cap;
    uint32_t is_ring;
    float    rope_theta;
    float    eps;
    uint32_t pad0;
    uint32_t pad1;
};

struct DSparkBlockInputParams {
    uint32_t hidden_size;
    uint32_t block_size;
    uint32_t pad0;
    uint32_t pad1;
};

struct DSparkRmsNormParams {
    uint32_t num_rows;
    uint32_t dim;
    float    eps;
    uint32_t pad;
};

struct DSparkBlockQkRopeParams {
    uint32_t anchor_pos;
    uint32_t block_size;
    uint32_t kv_cap;
    uint32_t is_ring;
    float    rope_theta;
    float    eps;
    uint32_t pad0;
    uint32_t pad1;
};

struct DSparkBlockAttnParams {
    uint32_t anchor_pos;
    uint32_t block_size;
    uint32_t kv_cap;
    uint32_t is_local;
    uint32_t is_ring;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DSparkSiluMulParams {
    uint32_t num_rows;
    uint32_t inter_size;
    uint32_t pad0;
    uint32_t pad1;
};

struct DSparkMarkovPreCtxParams {
    uint32_t max_k;
    uint32_t anchor_pos;
    uint32_t hidden_size;
    uint32_t rank3;
};

struct DSparkTop64Params {
    uint32_t vocab_size;
    uint32_t max_k;
    uint32_t num_chunks;
    uint32_t pad;
};

struct DSparkMarkovRnnParams {
    uint32_t step_idx;
    uint32_t rank;
    uint32_t rnn_cols;
    uint32_t pad;
};

struct DSparkMarkovFoldParams {
    uint32_t step_idx;
    uint32_t rank;
    float    softcap;
    uint32_t pad;
};

struct DSparkMarkovPickParams {
    uint32_t step_idx;
    uint32_t anchor_pos;
    float    cum_cut;
    float    step_tau;
    float    temperature;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t  eos_token_id;
};

struct DSparkBlockAttnSplitParams {
    uint32_t anchor_pos;
    uint32_t block_size;
    uint32_t kv_cap;
    uint32_t is_local;
    uint32_t is_ring;
    uint32_t num_splits;
    uint32_t pad0;
    uint32_t pad1;
};

struct DSparkMarkovFullQ8Params {
    uint32_t vocab_size;
    uint32_t step_idx;
    uint32_t rank;
    uint32_t num_chunks;
    float    softcap;
    float    cum_cut;
    float    step_tau;
    float    temperature;
    uint32_t anchor_pos;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t  eos_token_id;
};

struct DSparkUnembedFp8Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_f32;
    uint32_t scale_stride;
    uint32_t pad0;
    float    scalar_scale;
    uint32_t pad1;
};

struct DSparkMarkovRolloutParams {
    uint32_t vocab_size;
    uint32_t max_k;
    uint32_t rank;
    uint32_t rnn_cols;
    uint32_t stride_k;
    uint32_t out_stride;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t  eos_token_id;
    uint32_t anchor_pos0;
    uint32_t flags;
    float    softcap;
    float    cum_cut;
    float    step_tau;
    float    temperature;
    uint32_t pad0;
};

struct DSparkMarkovRnnBatchParams {
    uint32_t step_idx;
    uint32_t rank;
    uint32_t rnn_cols;
    uint32_t stride_k;
    uint32_t out_stride;
    uint32_t B;
    uint32_t pad0;
    uint32_t pad1;
};

struct DSparkMarkovFullQ8BatchParams {
    uint32_t vocab_size;
    uint32_t step_idx;
    uint32_t rank;
    uint32_t num_chunks;
    uint32_t stride_k;
    uint32_t out_stride;
    uint32_t B;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t  eos_token_id;
    float    softcap;
    float    cum_cut;
    float    step_tau;
    float    temperature;
    uint32_t pad0;
    uint32_t pad1;
};

struct DSparkMarkovFoldPickParams {
    uint32_t step_idx;
    uint32_t rank;
    uint32_t stride_k;
    uint32_t out_stride;
    uint32_t anchor_pos0;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t  eos_token_id;
    uint32_t flags;
    float    softcap;
    float    cum_cut;
    float    step_tau;
    float    temperature;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

} // namespace

} // namespace dynamo::inkling2

namespace dynamo {

// ============================================================================
// AdaptiveSpecState (`include/dynamo/engine.hpp`) — RowCost cut(r) = clamp(1.34*sqrt(r), 0.30, 0.80)
// ============================================================================
void AdaptiveSpecState::update(uint32_t verify_rows, double verify_ms) noexcept {
    if (verify_rows == 0 || !std::isfinite(verify_ms) || verify_ms <= 0.0) {
        return;
    }

    if (verify_rows == 1u) {
        if (t1_ms_ema <= 0.0) {
            t1_ms_ema = verify_ms;
        } else {
            const double alpha = (samples < 8) ? 0.30 : 0.15;
            t1_ms_ema = (1.0 - alpha) * t1_ms_ema + alpha * verify_ms;
        }
    } else if (t1_ms_ema <= 0.0) {
        // Bootstrap T1 for the current sequence length / thermal clock without propagating noisy spikes.
        const double k = static_cast<double>(verify_rows - 1u);
        if (samples == 0 || row_slope_r <= 0.0) {
            row_slope_r = 0.08;
        } else {
            row_slope_r = std::min(row_slope_r, 0.12);
        }
        t1_ms_ema = std::max(1.0, verify_ms / (1.0 + row_slope_r * k));
    } else {
        const double k = static_cast<double>(verify_rows - 1u);
        const double base_t1 = std::max(t1_ms_ema, 1e-3);
        const double r_obs = std::clamp(((verify_ms - base_t1) / k) / base_t1, 0.02, 1.00);
        const double base_alpha = (samples < 8) ? 0.30 : 0.12;
        const double k_wt = std::min(1.0, k / 4.0);
        const double alpha = base_alpha * k_wt;
        row_slope_r = (1.0 - alpha) * row_slope_r + alpha * r_obs;
    }

    ++samples;
    current_cut = std::clamp(
        static_cast<float>(1.34 * std::sqrt(std::max(row_slope_r, 0.0))),
        0.30f, 0.80f);
}

float AdaptiveSpecState::recommended_cut(const SpecConfig& cfg) const noexcept {
    if (!cfg.adaptive_cut) {
        return std::clamp(cfg.fixed_cut, 0.0f, 1.0f);
    }
    return std::clamp(
        static_cast<float>(1.34 * std::sqrt(std::max(row_slope_r, 0.0))),
        0.30f, 0.80f);
}

} // namespace dynamo

namespace dynamo::inkling2 {

// ============================================================================
// DSparkDrafter Implementation
// ============================================================================
Status DSparkDrafter::init(MetalDevice& device, uint32_t max_model_len) {
    device_      = &device;
    full_kv_cap_ = max_model_len + kDsparkBlockSize;

    auto load_pl = [&](const char* name, MetalPipeline* out) -> Status {
        return device.get_pipeline(name, out);
    };

    Status st;
    if (!(st = load_pl("dspark_fuse_taps_norm",       &pl_fuse_taps_norm_)).ok()) return st;
    if (!(st = load_pl("dspark_gemv_bf16",            &pl_gemv_bf16_)).ok()) return st;
    if (!(st = load_pl("dspark_gemv_fp8",             &pl_gemv_fp8_)).ok()) return st;
    if (!(st = load_pl("dspark_gemv_nvfp4",              &pl_gemv_nvfp4_)).ok()) return st;
    if (!(st = load_pl("dspark_gemv_nvfp4_fast",         &pl_gemv_nvfp4_fast_)).ok()) return st;
    if (!(st = load_pl("dspark_gemv_nvfp4_nax_m16_bn32", &pl_gemv_nvfp4_nax_m16_bn32_)).ok()) return st;
    if (!(st = load_pl("dspark_gemv_nvfp4_nax_m32",      &pl_gemv_nvfp4_nax_m32_)).ok()) return st;
    if (!(st = load_pl("dspark_gemv_p12",             &pl_gemv_p12_)).ok()) return st;
    if (!(st = load_pl("dspark_ctx_kv_norm_rope_write",&pl_ctx_kv_rope_)).ok()) return st;
    if (!(st = load_pl("dspark_build_block_input",    &pl_build_block_in_)).ok()) return st;
    if (!(st = load_pl("dspark_rmsnorm",              &pl_rmsnorm_)).ok()) return st;
    if (!(st = load_pl("dspark_qk_norm_rope_block_kv",&pl_qk_rope_block_)).ok()) return st;
    if (!(st = load_pl("dspark_block_attn",           &pl_block_attn_)).ok()) return st;
    if (!(st = load_pl("dspark_block_attn_kvshare_split",  &pl_block_attn_kvsplit_)).ok()) return st;
    if (!(st = load_pl("dspark_block_attn_kvshare_reduce", &pl_block_attn_kvred_)).ok()) return st;
    if (!(st = load_pl("dspark_silu_mul",             &pl_silu_mul_)).ok()) return st;
    if (!(st = load_pl("dspark_markov_pre_ctx",       &pl_markov_pre_ctx_)).ok()) return st;
    if (!(st = load_pl("dspark_base_top64_stage1",    &pl_top64_stage1_)).ok()) return st;
    if (!(st = load_pl("dspark_base_top64_stage2",    &pl_top64_stage2_)).ok()) return st;
    if (!(st = load_pl("dspark_markov_rnn",           &pl_markov_rnn_)).ok()) return st;
    if (!(st = load_pl("dspark_markov_rnn_par",       &pl_markov_rnn_par_)).ok()) return st;
    if (!(st = load_pl("dspark_markov_fold",          &pl_markov_fold_)).ok()) return st;
    if (!(st = load_pl("dspark_markov_pick",          &pl_markov_pick_)).ok()) return st;
    if (!(st = load_pl("dspark_markov_full_q8_stage1",&pl_markov_full_q8_s1_)).ok()) return st;
    if (!(st = load_pl("dspark_markov_full_q8_stage2",&pl_markov_full_q8_s2_)).ok()) return st;

    has_p6_pipelines_ =
        device.get_pipeline("dspark_gemv_nvfp4_v2_m8",     &pl_gemv_nvfp4_v2_m8_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_v2_m16",    &pl_gemv_nvfp4_v2_m16_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_swiglu_v2_m8",  &pl_gemv_nvfp4_swiglu_v2_m8_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_swiglu_v2_m16", &pl_gemv_nvfp4_swiglu_v2_m16_).ok() &&
        device.get_pipeline("dspark_unembed_fp8_simt",     &pl_unembed_fp8_simt_).ok() &&
        device.get_pipeline("dspark_base_top64_stage1_bf16",&pl_top64_stage1_bf16_).ok() &&
        device.get_pipeline("dspark_markov_rollout_fused", &pl_markov_rollout_fused_).ok();
    has_unembed_fp8_nax_ =
        has_p6_pipelines_ &&
        device.get_pipeline("dspark_unembed_fp8_nax", &pl_unembed_fp8_nax_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_k4", &pl_gemv_nvfp4_nax_k4_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_k4_swiglu", &pl_gemv_nvfp4_nax_k4_swiglu_).ok();
    has_k4_h2_ =
        has_unembed_fp8_nax_ &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_k4_h2", &pl_gemv_nvfp4_nax_k4_h2_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_bn64_h2", &pl_gemv_nvfp4_nax_bn64_h2_).ok() &&
        device.get_pipeline("dspark_markov_fold_pick", &pl_markov_fold_pick_).ok();
    has_bn16_h2_ =
        has_k4_h2_ &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_bn16", &pl_gemv_nvfp4_nax_k4_h2_bn16_).ok();
    has_k4_h2_pipe_ =
        has_k4_h2_ &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_pipe", &pl_gemv_nvfp4_nax_k4_h2_pipe_).ok();
    has_k4_h2_swiglu_ =
        has_k4_h2_ &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_swiglu", &pl_gemv_nvfp4_nax_k4_h2_swiglu_).ok();
    has_simt_nvfp4_ =
        has_k4_h2_ &&
        device.get_pipeline("dspark_gemv_nvfp4_simt_m4", &pl_gemv_nvfp4_simt_m4_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_simt_m7", &pl_gemv_nvfp4_simt_m7_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_simt_p2_m7", &pl_gemv_nvfp4_simt_p2_m7_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_simt_m8", &pl_gemv_nvfp4_simt_m8_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_simt_m16", &pl_gemv_nvfp4_simt_m16_).ok() &&
        device.get_pipeline("dspark_gemv_nvfp4_simt_swiglu_m8", &pl_gemv_nvfp4_simt_swiglu_m8_).ok();
    has_bk256_h2_ =
        has_k4_h2_ &&
        device.get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_bk256", &pl_gemv_nvfp4_nax_k4_h2_bk256_).ok();
    has_top64_s2_fast_ =
        has_p6_pipelines_ &&
        device.get_pipeline("dspark_base_top64_stage2_fast", &pl_top64_stage2_fast_).ok();
    has_batched_dspark_ =
        has_k4_h2_ &&
        device.get_pipeline("dspark_markov_rnn_par_batch", &pl_markov_rnn_par_batch_).ok();
    has_full_q8_batch_ =
        has_batched_dspark_ &&
        device.get_pipeline("dspark_markov_full_q8_batch_s1", &pl_markov_full_q8_batch_s1_).ok() &&
        device.get_pipeline("dspark_markov_full_q8_batch_s2", &pl_markov_full_q8_batch_s2_).ok();

    auto alloc = [&](uint64_t bytes, MetalBuffer* buf) -> Status {
        return device.alloc_shared(bytes, kDynamoTensorAlign, buf);
    };

    for (int i = 0; i < 3; ++i) {
        if (!(st = alloc(uint64_t(kIngestChunkRows) * kHiddenSize * 2ULL, &scratch_ctx_taps_[i])).ok()) return st;
    }
    if (!(st = alloc(3ULL * kIngestChunkRows * 2048ULL * 2ULL, &scratch_kv_tmp_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kHiddenSize * 2ULL, &scratch_x_block_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kHiddenSize * 2ULL, &scratch_norm_block_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * 5120ULL * 2ULL, &scratch_qkv_block_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kQDim * 2ULL, &scratch_q_rot_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kQDim * 2ULL, &scratch_attn_out_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kAttnMaxSplits * kDsparkBlockSize * kNumQHeads * sizeof(float) * 2ULL, &scratch_attn_split_ml_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kAttnMaxSplits * kDsparkBlockSize * kQDim * sizeof(float), &scratch_attn_split_acc_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * (2ULL * kDsparkIntermediate) * 2ULL, &scratch_mlp_gu_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kDsparkIntermediate * 2ULL, &scratch_mlp_mid_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * 768ULL * sizeof(float), &scratch_markov_ctx_)).ok()) return st;
    if (!(st = alloc(std::max(uint64_t(kDsparkMaxDraft) * sizeof(float), uint64_t(kMaxBatchBlockRows) * 2ULL) * kVocabSizeReal, &scratch_base_logits_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kTop64NumChunks * kDsparkMarkovTopK * sizeof(int32_t), &scratch_s1_ids_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kTop64NumChunks * kDsparkMarkovTopK * sizeof(float), &scratch_s1_vals_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kDsparkMarkovTopK * sizeof(int32_t), &scratch_cand_ids_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchBlockRows) * kDsparkMarkovTopK * sizeof(float), &scratch_cand_base_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kDsparkMarkovRank * 2ULL, &scratch_rnn_state_[0])).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kDsparkMarkovRank * 2ULL, &scratch_rnn_state_[1])).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kDsparkMarkovRank * 2ULL, &scratch_rnn_lat_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kDsparkMarkovTopK * sizeof(float), &scratch_folded_logits_)).ok()) return st;
    if (!(st = alloc(sizeof(float) * kMaxBatchStreams, &scratch_running_cum_)).ok()) return st;
    if (!(st = alloc(sizeof(int32_t) * 16ULL, &scratch_anchor_id_)).ok()) return st;
    if (!(st = alloc(sizeof(uint32_t) * 16ULL, &scratch_anchor_pos_buf_)).ok()) return st;
    if (!(st = alloc(sizeof(uint32_t) * 16ULL, &scratch_max_k_buf_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kFullQ8NumChunks * sizeof(float) * 4ULL, &scratch_q8_part_stats_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBatchStreams) * kFullQ8NumChunks * sizeof(int32_t), &scratch_q8_part_vid_)).ok()) return st;

    if (scratch_anchor_id_.host_ptr != nullptr) {
        std::memset(scratch_anchor_id_.host_ptr, 0, sizeof(int32_t));
    }
    initialized_ = true;
    if (weights_ != nullptr) {
        bind_weights(weights_);
    }
    return Status::Ok();
}

void DSparkDrafter::bind_weights(const DSparkWeights* weights) {
    weights_ = weights;
    has_q8_fold_ = false;
    q8_fold_src_gpu_addr_ = 0;
    q8_fold_b_gpu_addr_   = 0;
    q8_fold_vocab_        = 0;

    if (!initialized_ || device_ == nullptr || weights == nullptr || !weights->loaded) {
        return;
    }

    const BufferView& fw = weights->markov_fold_w;
    const BufferView& fb = weights->markov_fold_b;
    const uint32_t V = kVocabSizeReal;
    const uint32_t R = kDsparkMarkovRank;
    if (!fw.valid() || !fb.valid() ||
        fw.host_ptr == nullptr || fb.host_ptr == nullptr ||
        fw.size < static_cast<uint64_t>(V) * R * 2ULL ||
        fb.size < static_cast<uint64_t>(V) * sizeof(float)) {
        return;
    }

    const uint64_t q8_bytes   = static_cast<uint64_t>(V) * R;
    const uint64_t meta_bytes = static_cast<uint64_t>(V) * sizeof(float) * 2ULL;
    if (!device_->alloc_shared(q8_bytes, kDynamoTensorAlign, &fold_w_q8_).ok() ||
        !device_->alloc_shared(meta_bytes, kDynamoTensorAlign, &fold_meta_).ok() ||
        fold_w_q8_.host_ptr == nullptr || fold_meta_.host_ptr == nullptr) {
        return;
    }

    const auto* w_src = static_cast<const uint16_t*>(fw.host_ptr);
    const auto* b_src = static_cast<const float*>(fb.host_ptr);
    auto* w_dst = static_cast<int8_t*>(fold_w_q8_.host_ptr);
    auto* m_dst = static_cast<float*>(fold_meta_.host_ptr);

    float row_f[kDsparkMarkovRank];
    for (uint32_t v = 0u; v < V; ++v) {
        const uint16_t* row_u16 = w_src + static_cast<uint64_t>(v) * R;
        float max_abs = 0.0f;
        for (uint32_t r = 0u; r < R; ++r) {
            const float val = bf16_bits_to_f32(row_u16[r]);
            row_f[r] = val;
            const float av = std::fabs(val);
            if (av > max_abs) max_abs = av;
        }
        const float sc  = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int8_t* dst_row = w_dst + static_cast<uint64_t>(v) * R;
        for (uint32_t r = 0u; r < R; ++r) {
            const long q = std::lrintf(row_f[r] * inv);
            dst_row[r] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
        }
        m_dst[static_cast<uint64_t>(v) * 2ULL + 0ULL] = sc;
        m_dst[static_cast<uint64_t>(v) * 2ULL + 1ULL] = b_src[v];
    }

    q8_fold_src_gpu_addr_ = fw.gpu_addr;
    q8_fold_b_gpu_addr_   = fb.gpu_addr;
    q8_fold_vocab_        = V;
    has_q8_fold_          = true;
}

void DSparkDrafter::bind_target_fp8_unembed(const QuantWeightView& fp8_unembed) noexcept {
    target_fp8_unembed_ = fp8_unembed;
}

void DSparkDrafter::set_anchor_token_id(int32_t token_id) noexcept {
    if (scratch_anchor_id_.host_ptr != nullptr) {
        std::memcpy(scratch_anchor_id_.host_ptr, &token_id, sizeof(int32_t));
    }
}

void DSparkDrafter::encode_quant_gemv(MetalCommandStream& s,
                                      const BufferView& x,
                                      const QuantWeightView& w,
                                      const BufferView& residual,
                                      const BufferView& out,
                                      uint32_t M,
                                      bool out_f32,
                                      bool add_residual) {
    DSparkGemvParams gp{};
    gp.M            = M;
    gp.N            = w.rows;
    gp.K            = w.cols;
    gp.out_f32      = out_f32 ? 1u : 0u;
    gp.add_residual = add_residual ? 1u : 0u;
    gp.amax_stride  = (w.amax.size >= static_cast<uint64_t>(w.rows) * sizeof(float)) ? 1u : 0u;
    gp.outer_denom  = (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom;
    gp.pad          = 0u;

    const uint32_t grid_x = ceil_div(w.rows, 4u);
    const uint32_t grid_y = ceil_div(M, 8u);

    switch (w.quant_kind) {
        case QuantKind::FP8_PerRow: {
            const BufferView bufs[5] = {x, w.data, w.scales, residual, out};
            s.dispatch_threadgroups(pl_gemv_fp8_, grid_x, grid_y, 1, 128, 1, 1,
                                    bufs, 5, &gp, sizeof(gp));
            break;
        }
        case QuantKind::NVFP4_G16:
        case QuantKind::NVFP4_AWQ_GPTQ: {
            const BufferView bufs[6] = {x, w.data, w.scales, w.amax, residual, out};
            const bool can_fast = (w.cols % 32u == 0u) &&
                                  ((w.data.offset & 15ULL) == 0ULL) &&
                                  ((w.scales.offset & 1ULL) == 0ULL) &&
                                  ((x.offset & 7ULL) == 0ULL);
            const bool can_simt = has_simt_nvfp4_ && can_fast && ((x.offset & 15ULL) == 0ULL);
            static const bool kForceV1 = (std::getenv("DYNAMO_DSPARK_V1_LAYERS") != nullptr &&
                                          std::strcmp(std::getenv("DYNAMO_DSPARK_V1_LAYERS"), "1") == 0);
            static const char* kEnvLayers = std::getenv("DYNAMO_DSPARK_LAYERS");
            const bool force_simt_layers = (kEnvLayers != nullptr && std::strcmp(kEnvLayers, "simt") == 0);
            const bool force_bk256_layers = (kEnvLayers != nullptr && std::strcmp(kEnvLayers, "bk256") == 0);
            if (can_simt && !kForceV1 && (force_simt_layers || M <= 2u) && M <= 16u) {
                if (M <= 4u) {
                    s.dispatch_threadgroups(pl_gemv_nvfp4_simt_m4_,
                                            ceil_div(w.rows, 16u), 1, 1,
                                            128, 1, 1, bufs, 6, &gp, sizeof(gp));
                } else if (M == 7u && w.rows > 20000u) {
                    s.dispatch_threadgroups(pl_gemv_nvfp4_simt_p2_m7_,
                                            ceil_div(w.rows, 32u), 1, 1,
                                            128, 1, 1, bufs, 6, &gp, sizeof(gp));
                } else if (M <= 8u) {
                    s.dispatch_threadgroups(pl_gemv_nvfp4_simt_m8_,
                                            ceil_div(w.rows, 16u), 1, 1,
                                            128, 1, 1, bufs, 6, &gp, sizeof(gp));
                } else {
                    s.dispatch_threadgroups(pl_gemv_nvfp4_simt_m16_,
                                            ceil_div(w.rows, 16u), 1, 1,
                                            128, 1, 1, bufs, 6, &gp, sizeof(gp));
                }
            } else if (can_fast && !kForceV1 && has_bk256_h2_ && force_bk256_layers && M >= 2u && M <= 16u && ((w.cols % 256u) == 0u)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_bk256_,
                                        ceil_div(w.rows, 16u), ceil_div(M, 16u), 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && !kForceV1 && has_bn16_h2_ && M >= 2u && M <= 16u && ((w.cols % 128u) == 0u) && (w.rows <= 5120u)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_bn16_,
                                        ceil_div(w.rows, 16u), ceil_div(M, 16u), 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && !kForceV1 && has_k4_h2_ && M >= 2u && M <= 16u && ((w.cols % 128u) == 0u)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_,
                                        ceil_div(w.rows, 32u), ceil_div(M, 16u), 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && !kForceV1 && has_unembed_fp8_nax_ && M >= 2u && M <= 16u && ((w.cols % 128u) == 0u)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_,
                                        ceil_div(w.rows, 32u), ceil_div(M, 16u), 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && !kForceV1 && has_p6_pipelines_ && M >= 2u && M <= 8u) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_v2_m8_,
                                        ceil_div(w.rows, 8u), 1, 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && !kForceV1 && has_p6_pipelines_ && M > 8u && M <= 16u) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_v2_m16_,
                                        ceil_div(w.rows, 8u), 1, 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && M > 16u) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_m32_,
                                        ceil_div(w.rows, 64u), ceil_div(M, 32u), 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && M >= 3u && w.rows > 20000u) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_m16_bn32_,
                                        ceil_div(w.rows, 32u), ceil_div(M, 16u), 1,
                                        32, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else if (can_fast && M <= 8u) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_fast_,
                                        ceil_div(w.rows, 16u), grid_y, 1,
                                        128, 1, 1, bufs, 6, &gp, sizeof(gp));
            } else {
                s.dispatch_threadgroups(pl_gemv_nvfp4_, grid_x, grid_y, 1, 128, 1, 1,
                                        bufs, 6, &gp, sizeof(gp));
            }
            break;
        }
        case QuantKind::P12_Lossless: {
            const BufferView bufs[5] = {x, w.data, w.scales, residual, out};
            s.dispatch_threadgroups(pl_gemv_p12_, grid_x, grid_y, 1, 128, 1, 1,
                                    bufs, 5, &gp, sizeof(gp));
            break;
        }
        case QuantKind::None:
        default: {
            const BufferView bufs[4] = {x, w.data, residual, out};
            s.dispatch_threadgroups(pl_gemv_bf16_, grid_x, grid_y, 1, 128, 1, 1,
                                    bufs, 4, &gp, sizeof(gp));
            break;
        }
    }
}

void DSparkDrafter::encode_dspark_ingest(MetalCommandStream& s, const DSparkIngestDispatch& p) {
    if (!initialized_ || p.num_commit == 0) return;

    // Process in chunks of <= kIngestChunkRows (256) so static scratch stays small even after 2048-tok prefill!
    for (uint32_t off = 0; off < p.num_commit; off += kIngestChunkRows) {
        const uint32_t chunk = std::min(kIngestChunkRows, p.num_commit - off);
        const uint64_t tap_byte_off = static_cast<uint64_t>(off) * kHiddenSize * 2ULL;
        const uint64_t tap_byte_len = static_cast<uint64_t>(chunk) * kHiddenSize * 2ULL;

        // 1. Fuse 4 target taps [5, 23, 41, 48] via fuse_alpha[4,4] + dflare_norm -> ctx[0..2] & f_rnn_ring
        {
            DSparkFuseParams fp{};
            fp.num_commit  = chunk;
            fp.pos0        = p.pos0 + off;
            fp.hidden_size = kHiddenSize;
            fp.eps         = kRmsNormEps;

            const BufferView bufs[13] = {
                p.tap_bufs[0].slice(tap_byte_off, tap_byte_len),
                p.tap_bufs[1].slice(tap_byte_off, tap_byte_len),
                p.tap_bufs[2].slice(tap_byte_off, tap_byte_len),
                p.tap_bufs[3].slice(tap_byte_off, tap_byte_len),
                p.fuse_alpha,
                p.dflare_norms[0],
                p.dflare_norms[1],
                p.dflare_norms[2],
                p.dflare_norms[3],
                scratch_ctx_taps_[0].view(),
                scratch_ctx_taps_[1].view(),
                scratch_ctx_taps_[2].view(),
                p.f_rnn_ring,
            };
            s.dispatch_threadgroups(pl_fuse_taps_norm_, chunk, 4, 1, 256, 1, 1,
                                    bufs, 13, &fp, sizeof(fp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // 2. For each of the 3 DSpark layers: run independent ctx_kv projections concurrently, then 1 barrier, then RoPE+write!
        constexpr uint64_t kDsparkKvRowBytes = static_cast<uint64_t>(kNumKVHeads) * kHeadDim * 2ULL; // 2048 B
        const uint64_t kv_layer_stride = static_cast<uint64_t>(chunk) * 2048ULL * 2ULL;
        for (uint32_t i = 0; i < kDsparkNumLayers; ++i) {
            encode_quant_gemv(s,
                              scratch_ctx_taps_[i].view(),
                              p.ctx_kv_proj[i],
                              BufferView{},
                              scratch_kv_tmp_.view(static_cast<uint64_t>(i) * kv_layer_stride, kv_layer_stride),
                              chunk,
                              /*out_f32=*/false,
                              /*add_residual=*/false);
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        for (uint32_t i = 0; i < kDsparkNumLayers; ++i) {
            const bool is_local = ((kDsparkLocalMask >> i) & 1u) != 0u;
            const uint32_t derived_cap = static_cast<uint32_t>(p.draft_kv_k[i].size / kDsparkKvRowBytes);
            const uint32_t kv_cap = (derived_cap > 0u) ? derived_cap : (is_local ? local_kv_cap_ : full_kv_cap_);

            DSparkCtxKvRopeParams rp{};
            rp.num_commit = chunk;
            rp.pos0       = p.pos0 + off;
            rp.kv_cap     = kv_cap;
            rp.is_ring    = is_local ? 1u : 0u; // Layer 1 is UNBOUNDED linear!
            rp.rope_theta = kDsparkRopeTheta;
            rp.eps        = kRmsNormEps;

            const BufferView bufs[4] = {
                scratch_kv_tmp_.view(static_cast<uint64_t>(i) * kv_layer_stride, kv_layer_stride),
                p.k_norm_ctx[i],
                p.draft_kv_k[i],
                p.draft_kv_v[i],
            };
            s.dispatch_threadgroups(pl_ctx_kv_rope_, chunk, kNumKVHeads, 1, 32, 1, 1,
                                    bufs, 4, &rp, sizeof(rp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }
}

void DSparkDrafter::encode_dspark_unembed(MetalCommandStream& s,
                                          const BufferView& h_proposals,
                                          const QuantWeightView& draft_unembed,
                                          uint32_t M_rows,
                                          bool out_f32_logits) {
    static const char* kEnvUnembed = std::getenv("DYNAMO_DSPARK_UNEMBED");
    enum class UnembedMode { Default, Fp8Nax, Fp8Simt, Nvfp4V2, Nvfp4Nax, Nvfp4Pipe, Nvfp4SimtP1, Nvfp4SimtP2, Nvfp4K4H2, Nvfp4Bk256 };
    UnembedMode umode = UnembedMode::Default;
    if (kEnvUnembed != nullptr) {
        if (std::strcmp(kEnvUnembed, "fp8_nax") == 0) umode = UnembedMode::Fp8Nax;
        else if (std::strcmp(kEnvUnembed, "fp8_simt") == 0) umode = UnembedMode::Fp8Simt;
        else if (std::strcmp(kEnvUnembed, "nvfp4_v2") == 0) umode = UnembedMode::Nvfp4V2;
        else if (std::strcmp(kEnvUnembed, "nvfp4_nax") == 0) umode = UnembedMode::Nvfp4Nax;
        else if (std::strcmp(kEnvUnembed, "nvfp4_pipe") == 0) umode = UnembedMode::Nvfp4Pipe;
        else if (std::strcmp(kEnvUnembed, "nvfp4_simt_p1") == 0) umode = UnembedMode::Nvfp4SimtP1;
        else if (std::strcmp(kEnvUnembed, "nvfp4_simt_p2") == 0) umode = UnembedMode::Nvfp4SimtP2;
        else if (std::strcmp(kEnvUnembed, "k4_h2") == 0) umode = UnembedMode::Nvfp4K4H2;
        else if (std::strcmp(kEnvUnembed, "bk256") == 0) umode = UnembedMode::Nvfp4Bk256;
    }

    const bool has_target_fp8 = has_p6_pipelines_ && target_fp8_unembed_.data.valid() &&
                                (target_fp8_unembed_.rows == kVocabSizeReal) &&
                                (target_fp8_unembed_.cols == kHiddenSize) &&
                                ((target_fp8_unembed_.cols % 16u) == 0u);
    const bool want_fp8 = has_target_fp8 &&
                          (umode == UnembedMode::Fp8Nax || umode == UnembedMode::Fp8Simt ||
                           (umode == UnembedMode::Default &&
                            draft_unembed.quant_kind != QuantKind::NVFP4_G16 &&
                            draft_unembed.quant_kind != QuantKind::NVFP4_AWQ_GPTQ));

    if (want_fp8) {
        DSparkUnembedFp8Params up{};
        up.M            = M_rows;
        up.N            = target_fp8_unembed_.rows;
        up.K            = target_fp8_unembed_.cols;
        up.out_f32      = out_f32_logits ? 1u : 0u;
        up.scale_stride = target_fp8_unembed_.scales.valid()
                              ? ((target_fp8_unembed_.scales.size >= static_cast<uint64_t>(up.N) * sizeof(float)) ? 1u : 0u)
                              : 2u;
        up.scalar_scale = 1.0f;
        const BufferView bufs[4] = {
            h_proposals,
            target_fp8_unembed_.data,
            target_fp8_unembed_.scales,
            scratch_base_logits_.view(),
        };
        if ((umode != UnembedMode::Fp8Simt) && has_unembed_fp8_nax_ && ((up.K % 128u) == 0u)) {
            s.dispatch_threadgroups(pl_unembed_fp8_nax_,
                                    ceil_div(up.N, 32u), ceil_div(up.M, 16u), 1,
                                    128, 1, 1, bufs, 4, &up, sizeof(up));
        } else {
            s.dispatch_threadgroups(pl_unembed_fp8_simt_,
                                    ceil_div(up.N, 16u), ceil_div(up.M, 8u), 1,
                                    128, 1, 1, bufs, 4, &up, sizeof(up));
        }
    } else if ((umode == UnembedMode::Nvfp4SimtP1 || umode == UnembedMode::Nvfp4SimtP2) &&
               has_simt_nvfp4_ && (h_proposals.offset & 15ULL) == 0ULL &&
               (draft_unembed.quant_kind == QuantKind::NVFP4_G16 ||
                draft_unembed.quant_kind == QuantKind::NVFP4_AWQ_GPTQ) &&
               ((draft_unembed.cols % 32u) == 0u) && M_rows <= 16u) {
        DSparkGemvParams gp{};
        gp.M            = M_rows;
        gp.N            = draft_unembed.rows;
        gp.K            = draft_unembed.cols;
        gp.out_f32      = out_f32_logits ? 1u : 0u;
        gp.add_residual = 0u;
        gp.amax_stride  = (draft_unembed.amax.size >= static_cast<uint64_t>(gp.N) * sizeof(float)) ? 1u : 0u;
        gp.outer_denom  = (draft_unembed.outer_denom > 0.0f) ? draft_unembed.outer_denom : kNvfp4OuterDenom;
        const BufferView bufs[6] = {
            h_proposals, draft_unembed.data, draft_unembed.scales, draft_unembed.amax,
            BufferView{}, scratch_base_logits_.view()
        };
        if (umode == UnembedMode::Nvfp4SimtP2 && M_rows == 7u) {
            s.dispatch_threadgroups(pl_gemv_nvfp4_simt_p2_m7_,
                                    ceil_div(gp.N, 32u), 1, 1,
                                    128, 1, 1, bufs, 6, &gp, sizeof(gp));
        } else if (M_rows == 7u) {
            s.dispatch_threadgroups(pl_gemv_nvfp4_simt_m7_,
                                    ceil_div(gp.N, 16u), 1, 1,
                                    128, 1, 1, bufs, 6, &gp, sizeof(gp));
        } else if (M_rows <= 8u) {
            s.dispatch_threadgroups(pl_gemv_nvfp4_simt_m8_,
                                    ceil_div(gp.N, 16u), 1, 1,
                                    128, 1, 1, bufs, 6, &gp, sizeof(gp));
        } else {
            s.dispatch_threadgroups(pl_gemv_nvfp4_simt_m16_,
                                    ceil_div(gp.N, 16u), 1, 1,
                                    128, 1, 1, bufs, 6, &gp, sizeof(gp));
        }
    } else if (umode == UnembedMode::Nvfp4K4H2 && has_k4_h2_ && M_rows <= 16u &&
               (draft_unembed.quant_kind == QuantKind::NVFP4_G16 ||
                draft_unembed.quant_kind == QuantKind::NVFP4_AWQ_GPTQ) &&
               ((draft_unembed.cols % 128u) == 0u)) {
        DSparkGemvParams gp{};
        gp.M            = M_rows;
        gp.N            = draft_unembed.rows;
        gp.K            = draft_unembed.cols;
        gp.out_f32      = out_f32_logits ? 1u : 0u;
        gp.add_residual = 0u;
        gp.amax_stride  = (draft_unembed.amax.size >= static_cast<uint64_t>(gp.N) * sizeof(float)) ? 1u : 0u;
        gp.outer_denom  = (draft_unembed.outer_denom > 0.0f) ? draft_unembed.outer_denom : kNvfp4OuterDenom;
        const BufferView bufs[6] = {
            h_proposals, draft_unembed.data, draft_unembed.scales, draft_unembed.amax,
            BufferView{}, scratch_base_logits_.view()
        };
        s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_,
                                ceil_div(gp.N, 32u), ceil_div(gp.M, 16u), 1,
                                128, 1, 1, bufs, 6, &gp, sizeof(gp));
    } else if (umode == UnembedMode::Nvfp4Bk256 && has_bk256_h2_ && M_rows <= 16u &&
               (draft_unembed.quant_kind == QuantKind::NVFP4_G16 ||
                draft_unembed.quant_kind == QuantKind::NVFP4_AWQ_GPTQ) &&
               ((draft_unembed.cols % 256u) == 0u)) {
        DSparkGemvParams gp{};
        gp.M            = M_rows;
        gp.N            = draft_unembed.rows;
        gp.K            = draft_unembed.cols;
        gp.out_f32      = out_f32_logits ? 1u : 0u;
        gp.add_residual = 0u;
        gp.amax_stride  = (draft_unembed.amax.size >= static_cast<uint64_t>(gp.N) * sizeof(float)) ? 1u : 0u;
        gp.outer_denom  = (draft_unembed.outer_denom > 0.0f) ? draft_unembed.outer_denom : kNvfp4OuterDenom;
        const BufferView bufs[6] = {
            h_proposals, draft_unembed.data, draft_unembed.scales, draft_unembed.amax,
            BufferView{}, scratch_base_logits_.view()
        };
        s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_bk256_,
                                ceil_div(gp.N, 16u), ceil_div(gp.M, 16u), 1,
                                128, 1, 1, bufs, 6, &gp, sizeof(gp));
    } else if (umode == UnembedMode::Nvfp4Pipe && has_k4_h2_pipe_ && M_rows <= 16u &&
               (draft_unembed.quant_kind == QuantKind::NVFP4_G16 ||
                draft_unembed.quant_kind == QuantKind::NVFP4_AWQ_GPTQ) &&
               ((draft_unembed.cols % 128u) == 0u)) {
        DSparkGemvParams gp{};
        gp.M            = M_rows;
        gp.N            = draft_unembed.rows;
        gp.K            = draft_unembed.cols;
        gp.out_f32      = out_f32_logits ? 1u : 0u;
        gp.add_residual = 0u;
        gp.amax_stride  = (draft_unembed.amax.size >= static_cast<uint64_t>(gp.N) * sizeof(float)) ? 1u : 0u;
        gp.outer_denom  = (draft_unembed.outer_denom > 0.0f) ? draft_unembed.outer_denom : kNvfp4OuterDenom;
        const BufferView bufs[6] = {
            h_proposals, draft_unembed.data, draft_unembed.scales, draft_unembed.amax,
            BufferView{}, scratch_base_logits_.view()
        };
        s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_pipe_,
                                ceil_div(gp.N, 32u), ceil_div(gp.M, 16u), 1,
                                128, 1, 1, bufs, 6, &gp, sizeof(gp));
    } else if (umode == UnembedMode::Nvfp4Nax &&
               (draft_unembed.quant_kind == QuantKind::NVFP4_G16 ||
                draft_unembed.quant_kind == QuantKind::NVFP4_AWQ_GPTQ)) {
        DSparkGemvParams gp{};
        gp.M            = M_rows;
        gp.N            = draft_unembed.rows;
        gp.K            = draft_unembed.cols;
        gp.out_f32      = out_f32_logits ? 1u : 0u;
        gp.add_residual = 0u;
        gp.amax_stride  = (draft_unembed.amax.size >= static_cast<uint64_t>(gp.N) * sizeof(float)) ? 1u : 0u;
        gp.outer_denom  = (draft_unembed.outer_denom > 0.0f) ? draft_unembed.outer_denom : kNvfp4OuterDenom;
        const BufferView bufs[6] = {
            h_proposals, draft_unembed.data, draft_unembed.scales, draft_unembed.amax,
            BufferView{}, scratch_base_logits_.view()
        };
        s.dispatch_threadgroups(pl_gemv_nvfp4_nax_m16_bn32_,
                                ceil_div(gp.N, 32u), ceil_div(gp.M, 16u), 1,
                                32, 1, 1, bufs, 6, &gp, sizeof(gp));
    } else {
        encode_quant_gemv(s, h_proposals, draft_unembed, BufferView{},
                          scratch_base_logits_.view(), M_rows,
                          /*out_f32=*/out_f32_logits, /*add_residual=*/false);
    }
}

void DSparkDrafter::encode_dspark_draft(MetalCommandStream& s, const DSparkBlockAndMarkovDispatch& p) {
    if (!initialized_ || weights_ == nullptr || !weights_->loaded) return;
    const uint32_t max_k = std::min(p.max_k, kDsparkMaxDraft);
    if (max_k == 0) return;

    // 1. Build 8-row block input: x[0] = anchor_embed, x[1..7] = mask_embed
    {
        DSparkBlockInputParams bp{kHiddenSize, kDsparkBlockSize, 0, 0};
        const BufferView bufs[3] = {p.anchor_embed, p.mask_embed, scratch_x_block_.view()};
        s.dispatch_threadgroups(pl_build_block_in_, ceil_div(kHiddenSize, 256u), kDsparkBlockSize, 1,
                                256, 1, 1, bufs, 3, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // 2. Run 3 dense DSpark transformer layers (L0 & L2 window 1024+8; L1 UNBOUNDED!)
    constexpr uint64_t kDsparkKvRowBytes = static_cast<uint64_t>(kNumKVHeads) * kHeadDim * 2ULL; // 2048 B
    for (uint32_t i = 0; i < kDsparkNumLayers; ++i) {
        const auto& lw = weights_->layers[i];
        const bool is_local = ((kDsparkLocalMask >> i) & 1u) != 0u;
        const uint32_t derived_cap = static_cast<uint32_t>(p.draft_kv_k[i].size / kDsparkKvRowBytes);
        const uint32_t kv_cap = (derived_cap > 0u) ? derived_cap : (is_local ? local_kv_cap_ : full_kv_cap_);

        // 2a. Pre-attention RMSNorm
        {
            DSparkRmsNormParams np{kDsparkBlockSize, kHiddenSize, kRmsNormEps, 0};
            const BufferView bufs[3] = {scratch_x_block_.view(), lw.input_norm, scratch_norm_block_.view()};
            s.dispatch_threadgroups(pl_rmsnorm_, kDsparkBlockSize, 1, 1, 256, 1, 1,
                                    bufs, 3, &np, sizeof(np));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // 2b. QKV projection [8, 5120]
        encode_quant_gemv(s, scratch_norm_block_.view(), lw.qkv, BufferView{},
                          scratch_qkv_block_.view(), kDsparkBlockSize, false, false);
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        // 2c. Q/K head-RMSNorm + NeoX RoPE + temporary block KV write at [P .. P+7]
        {
            DSparkBlockQkRopeParams qp{};
            qp.anchor_pos = p.anchor_pos;
            qp.block_size = kDsparkBlockSize;
            qp.kv_cap     = kv_cap;
            qp.is_ring    = is_local ? 1u : 0u;
            qp.rope_theta = kDsparkRopeTheta;
            qp.eps        = kRmsNormEps;

            const BufferView bufs[6] = {
                scratch_qkv_block_.view(),
                lw.q_norm,
                lw.k_norm,
                scratch_q_rot_.view(),
                p.draft_kv_k[i],
                p.draft_kv_v[i],
            };
            s.dispatch_threadgroups(pl_qk_rope_block_, kDsparkBlockSize, kNumQHeads + kNumKVHeads, 1,
                                    32, 1, 1, bufs, 6, &qp, sizeof(qp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // 2d. Bidirectional Block Attention (L0/L2: [P-1024..P+7], L1: UNBOUNDED [0..P+7]!)
        //     Uses 24x KV-sharing Split-K (`8 block rows x 3 GQA heads` share TG-staged K/V tiles).
        {
            const uint32_t ctx_lo = (is_local && p.anchor_pos > kSlidingWindow)
                                      ? (p.anchor_pos - kSlidingWindow) : 0u;
            const uint32_t total_keys = (p.anchor_pos + kDsparkBlockSize) - ctx_lo;
            const uint32_t num_splits = (total_keys <= 256u)
                                          ? 1u
                                          : std::min<uint32_t>(kAttnMaxSplits, ceil_div(total_keys, 128u));

            DSparkBlockAttnSplitParams ap{};
            ap.anchor_pos = p.anchor_pos;
            ap.block_size = kDsparkBlockSize;
            ap.kv_cap     = kv_cap;
            ap.is_local   = is_local ? 1u : 0u;
            ap.is_ring    = is_local ? 1u : 0u;
            ap.num_splits = num_splits;

            const BufferView bufs[6] = {
                scratch_q_rot_.view(),
                p.draft_kv_k[i],
                p.draft_kv_v[i],
                scratch_attn_out_.view(),
                scratch_attn_split_ml_.view(),
                scratch_attn_split_acc_.view(),
            };
            s.dispatch_threadgroups(pl_block_attn_kvsplit_, num_splits, kNumKVHeads, 1,
                                    256, 1, 1, bufs, 6, &ap, sizeof(ap));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            if (num_splits > 1u) {
                const BufferView rbufs[3] = {
                    scratch_attn_split_ml_.view(),
                    scratch_attn_split_acc_.view(),
                    scratch_attn_out_.view(),
                };
                s.dispatch_threadgroups(pl_block_attn_kvred_, kDsparkBlockSize, kNumQHeads, 1,
                                        32, 1, 1, rbufs, 3, &ap, sizeof(ap));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }

        // 2e. o_proj + fused residual add into x_block
        encode_quant_gemv(s, scratch_attn_out_.view(), lw.o_proj, scratch_x_block_.view(),
                          scratch_x_block_.view(), kDsparkBlockSize, false, true);
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        // 2f. Post-attention RMSNorm
        {
            DSparkRmsNormParams np{kDsparkBlockSize, kHiddenSize, kRmsNormEps, 0};
            const BufferView bufs[3] = {scratch_x_block_.view(), lw.post_attn_norm, scratch_norm_block_.view()};
            s.dispatch_threadgroups(pl_rmsnorm_, kDsparkBlockSize, 1, 1, 256, 1, 1,
                                    bufs, 3, &np, sizeof(np));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // 2g. MLP gate_up [8, 18432] + SiLU*up -> [8, 9216] -> down [8, 2304] + residual
        static const bool kForceV1Mlp = (std::getenv("DYNAMO_DSPARK_V1_LAYERS") != nullptr &&
                                         std::strcmp(std::getenv("DYNAMO_DSPARK_V1_LAYERS"), "1") == 0);
        const bool gu_nvfp4 = (lw.gate_up.quant_kind == QuantKind::NVFP4_G16 ||
                               lw.gate_up.quant_kind == QuantKind::NVFP4_AWQ_GPTQ);
        const bool can_swiglu = has_p6_pipelines_ && !kForceV1Mlp && gu_nvfp4 &&
                                (lw.gate_up.rows == 2u * kDsparkIntermediate) &&
                                (lw.gate_up.cols % 32u == 0u) &&
                                ((lw.gate_up.data.offset & 15ULL) == 0ULL) &&
                                ((lw.gate_up.scales.offset & 1ULL) == 0ULL) &&
                                (has_k4_h2_swiglu_ || !has_k4_h2_);
        if (can_swiglu) {
            DSparkGemvParams gp{};
            gp.M            = kDsparkBlockSize;
            gp.N            = kDsparkIntermediate;
            gp.K            = lw.gate_up.cols;
            gp.out_f32      = 0u;
            gp.add_residual = 0u;
            gp.amax_stride  = (lw.gate_up.amax.size >= static_cast<uint64_t>(lw.gate_up.rows) * sizeof(float)) ? 1u : 0u;
            gp.outer_denom  = (lw.gate_up.outer_denom > 0.0f) ? lw.gate_up.outer_denom : kNvfp4OuterDenom;
            gp.pad          = 0u;
            const BufferView bufs[5] = {
                scratch_norm_block_.view(), lw.gate_up.data, lw.gate_up.scales, lw.gate_up.amax,
                scratch_mlp_mid_.view()
            };
            static const char* kEnvLayersSw = std::getenv("DYNAMO_DSPARK_LAYERS");
            const bool want_simt_sw = (kEnvLayersSw != nullptr && std::strcmp(kEnvLayersSw, "simt") == 0);
            if (want_simt_sw && has_simt_nvfp4_ && ((scratch_norm_block_.view().offset & 15ULL) == 0ULL)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_simt_swiglu_m8_,
                                        ceil_div(kDsparkIntermediate, 16u), 1, 1,
                                        128, 1, 1, bufs, 5, &gp, sizeof(gp));
            } else if (has_k4_h2_swiglu_ && ((lw.gate_up.cols % 128u) == 0u)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_swiglu_,
                                        ceil_div(kDsparkIntermediate, 32u), 1, 1,
                                        128, 1, 1, bufs, 5, &gp, sizeof(gp));
            } else if (has_unembed_fp8_nax_ && ((lw.gate_up.cols % 128u) == 0u)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_swiglu_,
                                        ceil_div(kDsparkIntermediate, 32u), 1, 1,
                                        128, 1, 1, bufs, 5, &gp, sizeof(gp));
            } else {
                s.dispatch_threadgroups(pl_gemv_nvfp4_swiglu_v2_m8_,
                                        ceil_div(kDsparkIntermediate, 8u), 1, 1,
                                        128, 1, 1, bufs, 5, &gp, sizeof(gp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            encode_quant_gemv(s, scratch_norm_block_.view(), lw.gate_up, BufferView{},
                              scratch_mlp_gu_.view(), kDsparkBlockSize, false, false);
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            {
                DSparkSiluMulParams sp{kDsparkBlockSize, kDsparkIntermediate, 0, 0};
                const BufferView bufs[2] = {scratch_mlp_gu_.view(), scratch_mlp_mid_.view()};
                s.dispatch_threadgroups(pl_silu_mul_, ceil_div(kDsparkIntermediate, 1024u), kDsparkBlockSize, 1,
                                        256, 1, 1, bufs, 2, &sp, sizeof(sp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }

        encode_quant_gemv(s, scratch_mlp_mid_.view(), lw.down, scratch_x_block_.view(),
                          scratch_x_block_.view(), kDsparkBlockSize, false, true);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // 3. Final DSpark RMSNorm: h = rms(x_block, norm) -> scratch_norm_block_ [8, 2304]
    {
        DSparkRmsNormParams np{kDsparkBlockSize, kHiddenSize, kRmsNormEps, 0};
        const BufferView bufs[3] = {scratch_x_block_.view(), weights_->norm, scratch_norm_block_.view()};
        s.dispatch_threadgroups(pl_rmsnorm_, kDsparkBlockSize, 1, 1, 256, 1, 1,
                                bufs, 3, &np, sizeof(np));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    static const char* kEnvMarkov = std::getenv("DYNAMO_DSPARK_MARKOV");
    const bool force_top64 = (kEnvMarkov != nullptr &&
                              (std::strcmp(kEnvMarkov, "top64") == 0 ||
                               std::strcmp(kEnvMarkov, "fused") == 0));
    const bool force_fused_mk = (kEnvMarkov != nullptr && std::strcmp(kEnvMarkov, "fused") == 0);
    const bool q8_ready = has_q8_fold_ &&
                          (p.fold_w.gpu_addr != 0ULL) &&
                          (p.fold_w.gpu_addr == q8_fold_src_gpu_addr_) &&
                          (p.fold_b.gpu_addr == q8_fold_b_gpu_addr_) &&
                          (q8_fold_vocab_ == kVocabSizeReal);
    // Prefer Full-Vocab Q8 Markov by default (eliminates Top-64 base truncation & probability over-estimation!);
    // fall back to BF16 Top-64 only when Q8 fold isn't bound or explicitly overridden via env.
    const bool use_full_q8 = q8_ready && !force_top64;
    const bool can_top64_p6 = has_p6_pipelines_ && !use_full_q8;
    const bool can_top64_fused = can_top64_p6 && force_fused_mk;

    // 4. Batched Markov Context Precompute + Draft LM Head (rows 1..max_k) — independent, run concurrently!
    {
        DSparkMarkovPreCtxParams cp{max_k, p.anchor_pos, kHiddenSize, 3u * kDsparkMarkovRank};
        const BufferView bufs[5] = {
            scratch_norm_block_.view(),
            p.f_rnn_ring,
            p.rnn_proj_w,
            p.rnn_proj_b,
            scratch_markov_ctx_.view(),
        };
        s.dispatch_threadgroups(pl_markov_pre_ctx_, ceil_div(3u * kDsparkMarkovRank, 4u), 1, 1,
                                128, 1, 1, bufs, 5, &cp, sizeof(cp));
    }

    // Draft lm_head on h[1 .. max_k] -> base_logits[max_k, 200058] (BF16 in Q8 & P6 Top-64 paths!)
    const BufferView h_proposals = scratch_norm_block_.view(
        static_cast<uint64_t>(kHiddenSize) * 2ULL,
        static_cast<uint64_t>(max_k) * kHiddenSize * 2ULL);
    const bool out_f32_logits = !(use_full_q8 || can_top64_p6);
    encode_dspark_unembed(s, h_proposals, p.draft_unembed, max_k, out_f32_logits);
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    if (use_full_q8) {
        // 5. Full-Vocab Q8 Folded Markov Chain (zero Top-64 truncation, multi-core RNN + early exit!)
        const uint32_t rnn_tgs = ceil_div(kDsparkMarkovRank, 4u); // 64 TGs across GPU cores
        for (uint32_t step = 0; step < max_k; ++step) {
            {
                DSparkMarkovRnnParams rp{step, kDsparkMarkovRank, 5120u, 0};
                const BufferView bufs[9] = {
                    scratch_markov_ctx_.view(),
                    p.rnn_proj_w,
                    p.markov_w1,
                    scratch_anchor_id_.view(),
                    p.out_draft_ids,
                    p.out_draft_k,
                    scratch_rnn_state_[step & 1u].view(),
                    scratch_rnn_state_[(step + 1u) & 1u].view(),
                    scratch_rnn_lat_.view(),
                };
                s.dispatch_threadgroups(pl_markov_rnn_par_, rnn_tgs, 1, 1, 128, 1, 1,
                                        bufs, 9, &rp, sizeof(rp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            DSparkMarkovFullQ8Params qp{};
            qp.vocab_size   = q8_fold_vocab_;
            qp.step_idx     = step;
            qp.rank         = kDsparkMarkovRank;
            qp.num_chunks   = kFullQ8NumChunks;
            qp.softcap      = kFinalLogitSoftcap;
            qp.cum_cut      = p.cum_cut;
            qp.step_tau     = p.step_tau;
            qp.temperature  = p.temperature;
            qp.anchor_pos   = p.anchor_pos;
            qp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
            qp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
            qp.eos_token_id = kTokEos;

            {
                const BufferView bufs1[7] = {
                    scratch_base_logits_.view(),
                    scratch_rnn_lat_.view(),
                    fold_w_q8_.view(),
                    fold_meta_.view(),
                    p.out_draft_k,
                    scratch_q8_part_stats_.view(),
                    scratch_q8_part_vid_.view(),
                };
                s.dispatch_threadgroups(pl_markov_full_q8_s1_, kFullQ8NumChunks, 1, 1, 256, 1, 1,
                                        bufs1, 7, &qp, sizeof(qp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            {
                const BufferView bufs2[6] = {
                    scratch_q8_part_stats_.view(),
                    scratch_q8_part_vid_.view(),
                    p.out_draft_ids,
                    p.out_draft_probs,
                    p.out_draft_k,
                    scratch_running_cum_.view(),
                };
                s.dispatch_threadgroups(pl_markov_full_q8_s2_, 1, 1, 1, 256, 1, 1,
                                        bufs2, 6, &qp, sizeof(qp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }
        return;
    }

    // 5b. Top-64 Extraction & Markov Chain (`pl_top64_stage1_bf16_` -> 64-TG parallel `rnn_par` + `fold` + `pick`!)
    {
        DSparkTop64Params tp{kVocabSizeReal, max_k, kTop64NumChunks, 0};
        const BufferView bufs1[3] = {
            scratch_base_logits_.view(),
            scratch_s1_ids_.view(),
            scratch_s1_vals_.view(),
        };
        s.dispatch_threadgroups(can_top64_p6 ? pl_top64_stage1_bf16_ : pl_top64_stage1_,
                                kTop64NumChunks, max_k, 1, can_top64_p6 ? 256u : 64u, 1, 1,
                                bufs1, 3, &tp, sizeof(tp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView bufs2[4] = {
            scratch_s1_ids_.view(),
            scratch_s1_vals_.view(),
            scratch_cand_ids_.view(),
            scratch_cand_base_.view(),
        };
        if (can_top64_p6 && has_top64_s2_fast_) {
            s.dispatch_threadgroups(pl_top64_stage2_fast_, max_k, 1, 1, 256, 1, 1,
                                    bufs2, 4, &tp, sizeof(tp));
        } else {
            s.dispatch_threadgroups(pl_top64_stage2_, max_k, 1, 1, 64, 1, 1,
                                    bufs2, 4, &tp, sizeof(tp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    if (can_top64_fused) {
        DSparkMarkovRolloutParams mp{};
        mp.vocab_size   = kVocabSizeReal;
        mp.max_k        = max_k;
        mp.rank         = kDsparkMarkovRank;
        mp.rnn_cols     = 5120u;
        mp.stride_k     = max_k;
        mp.out_stride   = max_k;
        mp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
        mp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
        mp.eos_token_id = kTokEos;
        mp.anchor_pos0  = p.anchor_pos;
        mp.flags        = 0u;
        mp.softcap      = kFinalLogitSoftcap;
        mp.cum_cut      = p.cum_cut;
        mp.step_tau     = p.step_tau;
        mp.temperature  = p.temperature;

        const BufferView bufs[13] = {
            scratch_markov_ctx_.view(),
            p.rnn_proj_w,
            p.markov_w1,
            scratch_anchor_id_.view(),
            scratch_anchor_pos_buf_.view(),
            scratch_max_k_buf_.view(),
            scratch_cand_ids_.view(),
            scratch_cand_base_.view(),
            p.fold_w,
            p.fold_b,
            p.out_draft_ids,
            p.out_draft_probs,
            p.out_draft_k,
        };
        s.dispatch_threadgroups(pl_markov_rollout_fused_, 1, 1, 1, 256, 1, 1,
                                bufs, 13, &mp, sizeof(mp));
        return;
    }

    const uint32_t rnn_tgs = ceil_div(kDsparkMarkovRank, 4u); // 64 TGs across GPU cores
    for (uint32_t step = 0; step < max_k; ++step) {
        {
            DSparkMarkovRnnParams rp{step, kDsparkMarkovRank, 5120u, 0};
            const BufferView bufs[9] = {
                scratch_markov_ctx_.view(),
                p.rnn_proj_w,
                p.markov_w1,
                scratch_anchor_id_.view(),
                p.out_draft_ids,
                p.out_draft_k,
                scratch_rnn_state_[step & 1u].view(),
                scratch_rnn_state_[(step + 1u) & 1u].view(),
                scratch_rnn_lat_.view(),
            };
            s.dispatch_threadgroups(pl_markov_rnn_par_, rnn_tgs, 1, 1, 128, 1, 1,
                                    bufs, 9, &rp, sizeof(rp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        {
            DSparkMarkovFoldParams fp{step, kDsparkMarkovRank, kFinalLogitSoftcap, 0};
            const BufferView bufs[6] = {
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
                scratch_rnn_lat_.view(),
                p.fold_w,
                p.fold_b,
                scratch_folded_logits_.view(),
            };
            s.dispatch_threadgroups(pl_markov_fold_, kDsparkMarkovTopK, 1, 1, 32, 1, 1,
                                    bufs, 6, &fp, sizeof(fp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        {
            DSparkMarkovPickParams pp{};
            pp.step_idx     = step;
            pp.anchor_pos   = p.anchor_pos;
            pp.cum_cut      = p.cum_cut;
            pp.step_tau     = p.step_tau;
            pp.temperature  = p.temperature;
            pp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
            pp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
            pp.eos_token_id = kTokEos;

            const BufferView bufs[6] = {
                scratch_cand_ids_.view(),
                scratch_folded_logits_.view(),
                p.out_draft_ids,
                p.out_draft_probs,
                p.out_draft_k,
                scratch_running_cum_.view(),
            };
            s.dispatch_threadgroups(pl_markov_pick_, 1, 1, 1, kDsparkMarkovTopK, 1, 1,
                                    bufs, 6, &pp, sizeof(pp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }
}

void DSparkDrafter::encode_dspark_draft_batched(MetalCommandStream& s, const DSparkBatchedDraftDispatch& p) {
    if (!initialized_ || !has_batched_dspark_ || weights_ == nullptr || !weights_->loaded) return;
    const uint32_t B = std::min<uint32_t>(p.B, kMaxBatchStreams);
    const uint32_t stride_k = std::min<uint32_t>(p.max_k_stride, kDsparkMaxDraft);
    const uint32_t blk = stride_k + 1u;
    const uint32_t M_blk = B * blk;
    if (B == 0u || stride_k == 0u || M_blk > kMaxBatchBlockRows) return;

    if (scratch_anchor_id_.host_ptr != nullptr) {
        std::memcpy(scratch_anchor_id_.host_ptr, p.anchor_tokens, B * sizeof(int32_t));
    }
    if (scratch_anchor_pos_buf_.host_ptr != nullptr) {
        std::memcpy(scratch_anchor_pos_buf_.host_ptr, p.anchor_pos, B * sizeof(uint32_t));
    }
    if (scratch_max_k_buf_.host_ptr != nullptr) {
        std::memcpy(scratch_max_k_buf_.host_ptr, p.max_k, B * sizeof(uint32_t));
    }

    const uint64_t blk_row_bytes = static_cast<uint64_t>(blk) * kHiddenSize * 2ULL;
    const uint64_t qkv_blk_bytes = static_cast<uint64_t>(blk) * 5120ULL * 2ULL;
    const uint64_t q_blk_bytes   = static_cast<uint64_t>(blk) * kQDim * 2ULL;
    const uint64_t ml_stream_bytes = static_cast<uint64_t>(kAttnMaxSplits) * kDsparkBlockSize * kNumQHeads * sizeof(float) * 2ULL;
    const uint64_t acc_stream_bytes = static_cast<uint64_t>(kAttnMaxSplits) * kDsparkBlockSize * kQDim * sizeof(float);

    // 1. Build compact [B * blk, 2304] block input concurrently
    for (uint32_t b = 0u; b < B; ++b) {
        DSparkBlockInputParams bp{kHiddenSize, blk, 0, 0};
        const BufferView bufs[3] = {
            p.anchor_embeds[b],
            p.mask_embed,
            scratch_x_block_.view(static_cast<uint64_t>(b) * blk_row_bytes, blk_row_bytes),
        };
        s.dispatch_threadgroups(pl_build_block_in_, ceil_div(kHiddenSize, 256u), blk, 1,
                                256, 1, 1, bufs, 3, &bp, sizeof(bp));
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    // 2. Run 3 shared dense DSpark layers over all M_blk = B * blk rows (`<= 16`, 1 NAX tile!)
    constexpr uint64_t kDsparkKvRowBytes = static_cast<uint64_t>(kNumKVHeads) * kHeadDim * 2ULL;
    for (uint32_t i = 0u; i < kDsparkNumLayers; ++i) {
        const auto& lw = weights_->layers[i];
        const bool is_local = ((kDsparkLocalMask >> i) & 1u) != 0u;

        // 2a. Batched pre-attn RMSNorm
        {
            DSparkRmsNormParams np{M_blk, kHiddenSize, kRmsNormEps, 0};
            const BufferView bufs[3] = {scratch_x_block_.view(), lw.input_norm, scratch_norm_block_.view()};
            s.dispatch_threadgroups(pl_rmsnorm_, M_blk, 1, 1, 256, 1, 1, bufs, 3, &np, sizeof(np));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // 2b. Batched QKV [M_blk, 5120]
        encode_quant_gemv(s, scratch_norm_block_.view(), lw.qkv, BufferView{},
                          scratch_qkv_block_.view(), M_blk, false, false);
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        // 2c. Per-stream Q/K RoPE + temporary block KV write (concurrent across B streams!)
        std::array<uint32_t, kMaxBatchStreams> kv_caps{};
        std::array<uint32_t, kMaxBatchStreams> num_splits_arr{};
        bool any_split = false;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t derived_cap = static_cast<uint32_t>(p.draft_kv_k[b][i].size / kDsparkKvRowBytes);
            const uint32_t kv_cap = (derived_cap > 0u) ? derived_cap : (is_local ? local_kv_cap_ : full_kv_cap_);
            kv_caps[b] = kv_cap;

            DSparkBlockQkRopeParams qp{};
            qp.anchor_pos = p.anchor_pos[b];
            qp.block_size = blk;
            qp.kv_cap     = kv_cap;
            qp.is_ring    = is_local ? 1u : 0u;
            qp.rope_theta = kDsparkRopeTheta;
            qp.eps        = kRmsNormEps;
            const BufferView bufs[6] = {
                scratch_qkv_block_.view(static_cast<uint64_t>(b) * qkv_blk_bytes, qkv_blk_bytes),
                lw.q_norm,
                lw.k_norm,
                scratch_q_rot_.view(static_cast<uint64_t>(b) * q_blk_bytes, q_blk_bytes),
                p.draft_kv_k[b][i],
                p.draft_kv_v[b][i],
            };
            s.dispatch_threadgroups(pl_qk_rope_block_, blk, kNumQHeads + kNumKVHeads, 1,
                                    32, 1, 1, bufs, 6, &qp, sizeof(qp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        // 2d. Concurrent per-stream bidirectional block attention (separate split scratch slices!)
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t ctx_lo = (is_local && p.anchor_pos[b] > kSlidingWindow)
                                      ? (p.anchor_pos[b] - kSlidingWindow) : 0u;
            const uint32_t total_keys = (p.anchor_pos[b] + blk) - ctx_lo;
            const uint32_t num_splits = (total_keys <= 256u)
                                          ? 1u
                                          : std::min<uint32_t>(kAttnMaxSplits, ceil_div(total_keys, 128u));
            num_splits_arr[b] = num_splits;
            if (num_splits > 1u) any_split = true;

            DSparkBlockAttnSplitParams ap{};
            ap.anchor_pos = p.anchor_pos[b];
            ap.block_size = blk;
            ap.kv_cap     = kv_caps[b];
            ap.is_local   = is_local ? 1u : 0u;
            ap.is_ring    = is_local ? 1u : 0u;
            ap.num_splits = num_splits;

            const BufferView bufs[6] = {
                scratch_q_rot_.view(static_cast<uint64_t>(b) * q_blk_bytes, q_blk_bytes),
                p.draft_kv_k[b][i],
                p.draft_kv_v[b][i],
                scratch_attn_out_.view(static_cast<uint64_t>(b) * q_blk_bytes, q_blk_bytes),
                scratch_attn_split_ml_.view(static_cast<uint64_t>(b) * ml_stream_bytes, ml_stream_bytes),
                scratch_attn_split_acc_.view(static_cast<uint64_t>(b) * acc_stream_bytes, acc_stream_bytes),
            };
            s.dispatch_threadgroups(pl_block_attn_kvsplit_, num_splits, kNumKVHeads, 1,
                                    256, 1, 1, bufs, 6, &ap, sizeof(ap));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        if (any_split) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (num_splits_arr[b] <= 1u) continue;
                DSparkBlockAttnSplitParams ap{};
                ap.anchor_pos = p.anchor_pos[b];
                ap.block_size = blk;
                ap.kv_cap     = kv_caps[b];
                ap.is_local   = is_local ? 1u : 0u;
                ap.is_ring    = is_local ? 1u : 0u;
                ap.num_splits = num_splits_arr[b];
                const BufferView rbufs[3] = {
                    scratch_attn_split_ml_.view(static_cast<uint64_t>(b) * ml_stream_bytes, ml_stream_bytes),
                    scratch_attn_split_acc_.view(static_cast<uint64_t>(b) * acc_stream_bytes, acc_stream_bytes),
                    scratch_attn_out_.view(static_cast<uint64_t>(b) * q_blk_bytes, q_blk_bytes),
                };
                s.dispatch_threadgroups(pl_block_attn_kvred_, blk, kNumQHeads, 1,
                                        32, 1, 1, rbufs, 3, &ap, sizeof(ap));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // 2e. Batched o_proj + residual
        encode_quant_gemv(s, scratch_attn_out_.view(), lw.o_proj, scratch_x_block_.view(),
                          scratch_x_block_.view(), M_blk, false, true);
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        // 2f. Batched post-attn RMSNorm
        {
            DSparkRmsNormParams np{M_blk, kHiddenSize, kRmsNormEps, 0};
            const BufferView bufs[3] = {scratch_x_block_.view(), lw.post_attn_norm, scratch_norm_block_.view()};
            s.dispatch_threadgroups(pl_rmsnorm_, M_blk, 1, 1, 256, 1, 1, bufs, 3, &np, sizeof(np));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // 2g. Batched MLP gate_up -> SiLU*up -> down + residual (fused half x half SwiGLU when M_blk <= 16!)
        const bool b_gu_nvfp4 = (lw.gate_up.quant_kind == QuantKind::NVFP4_G16 ||
                                 lw.gate_up.quant_kind == QuantKind::NVFP4_AWQ_GPTQ);
        if (has_k4_h2_swiglu_ && b_gu_nvfp4 && M_blk <= 16u &&
            (lw.gate_up.rows == 2u * kDsparkIntermediate) && ((lw.gate_up.cols % 128u) == 0u) &&
            ((lw.gate_up.data.offset & 15ULL) == 0ULL) && ((lw.gate_up.scales.offset & 1ULL) == 0ULL)) {
            DSparkGemvParams gp{};
            gp.M            = M_blk;
            gp.N            = kDsparkIntermediate;
            gp.K            = lw.gate_up.cols;
            gp.out_f32      = 0u;
            gp.add_residual = 0u;
            gp.amax_stride  = (lw.gate_up.amax.size >= static_cast<uint64_t>(lw.gate_up.rows) * sizeof(float)) ? 1u : 0u;
            gp.outer_denom  = (lw.gate_up.outer_denom > 0.0f) ? lw.gate_up.outer_denom : kNvfp4OuterDenom;
            const BufferView bufs[5] = {
                scratch_norm_block_.view(), lw.gate_up.data, lw.gate_up.scales, lw.gate_up.amax,
                scratch_mlp_mid_.view()
            };
            static const char* kEnvLayersB = std::getenv("DYNAMO_DSPARK_LAYERS");
            const bool want_simt_b = (kEnvLayersB != nullptr && std::strcmp(kEnvLayersB, "simt") == 0);
            if (want_simt_b && has_simt_nvfp4_ && M_blk <= 8u && ((scratch_norm_block_.view().offset & 15ULL) == 0ULL)) {
                s.dispatch_threadgroups(pl_gemv_nvfp4_simt_swiglu_m8_,
                                        ceil_div(kDsparkIntermediate, 16u), 1, 1,
                                        128, 1, 1, bufs, 5, &gp, sizeof(gp));
            } else {
                s.dispatch_threadgroups(pl_gemv_nvfp4_nax_k4_h2_swiglu_,
                                        ceil_div(kDsparkIntermediate, 32u), 1, 1,
                                        128, 1, 1, bufs, 5, &gp, sizeof(gp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            encode_quant_gemv(s, scratch_norm_block_.view(), lw.gate_up, BufferView{},
                              scratch_mlp_gu_.view(), M_blk, false, false);
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            {
                DSparkSiluMulParams sp{M_blk, kDsparkIntermediate, 0, 0};
                const BufferView bufs[2] = {scratch_mlp_gu_.view(), scratch_mlp_mid_.view()};
                s.dispatch_threadgroups(pl_silu_mul_, ceil_div(kDsparkIntermediate, 1024u), M_blk, 1,
                                        256, 1, 1, bufs, 2, &sp, sizeof(sp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }
        encode_quant_gemv(s, scratch_mlp_mid_.view(), lw.down, scratch_x_block_.view(),
                          scratch_x_block_.view(), M_blk, false, true);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // 3. Batched Final RMSNorm
    {
        DSparkRmsNormParams np{M_blk, kHiddenSize, kRmsNormEps, 0};
        const BufferView bufs[3] = {scratch_x_block_.view(), weights_->norm, scratch_norm_block_.view()};
        s.dispatch_threadgroups(pl_rmsnorm_, M_blk, 1, 1, 256, 1, 1, bufs, 3, &np, sizeof(np));
        s.stage_barrier(StageBarrier::AllToAll);
    }

    // 4. Batched Markov Context Precompute + Compact Proposal Unembed [B * stride_k, 2304]
    const uint32_t M_prop = B * stride_k;
    const uint64_t prop_bytes = static_cast<uint64_t>(stride_k) * kHiddenSize * 2ULL;
    const uint64_t ctx_bytes  = static_cast<uint64_t>(stride_k) * 3ULL * kDsparkMarkovRank * sizeof(float);
    for (uint32_t b = 0u; b < B; ++b) {
        DSparkMarkovPreCtxParams cp{stride_k, p.anchor_pos[b], kHiddenSize, 3u * kDsparkMarkovRank};
        const BufferView bufs[5] = {
            scratch_norm_block_.view(static_cast<uint64_t>(b) * blk_row_bytes, blk_row_bytes),
            p.f_rnn_ring[b],
            p.rnn_proj_w,
            p.rnn_proj_b,
            scratch_markov_ctx_.view(static_cast<uint64_t>(b) * ctx_bytes, ctx_bytes),
        };
        s.dispatch_threadgroups(pl_markov_pre_ctx_, ceil_div(3u * kDsparkMarkovRank, 4u), 1, 1,
                                128, 1, 1, bufs, 5, &cp, sizeof(cp));
        s.copy_buffer(
            scratch_norm_block_.view(static_cast<uint64_t>(b) * blk_row_bytes + static_cast<uint64_t>(kHiddenSize) * 2ULL, prop_bytes),
            scratch_x_block_.view(static_cast<uint64_t>(b) * prop_bytes, prop_bytes),
            prop_bytes);
    }
    s.stage_barrier(StageBarrier::AllToAll);

    encode_dspark_unembed(s, scratch_x_block_.view(0, static_cast<uint64_t>(M_prop) * kHiddenSize * 2ULL),
                          p.draft_unembed, M_prop, /*out_f32_logits=*/false);
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    static const char* kEnvMarkovB = std::getenv("DYNAMO_DSPARK_MARKOV");
    const bool force_top64_b = (kEnvMarkovB != nullptr &&
                                (std::strcmp(kEnvMarkovB, "top64") == 0 ||
                                 std::strcmp(kEnvMarkovB, "fused") == 0));
    const bool use_full_q8_b = has_full_q8_batch_ && !force_top64_b &&
                               has_q8_fold_ &&
                               (p.fold_w.gpu_addr != 0ULL) &&
                               (p.fold_w.gpu_addr == q8_fold_src_gpu_addr_) &&
                               (p.fold_b.gpu_addr == q8_fold_b_gpu_addr_) &&
                               (q8_fold_vocab_ == kVocabSizeReal);

    const uint32_t rnn_tgs = ceil_div(kDsparkMarkovRank, 4u);
    if (use_full_q8_b) {
        for (uint32_t step = 0u; step < stride_k; ++step) {
            {
                DSparkMarkovRnnBatchParams rp{step, kDsparkMarkovRank, 5120u, stride_k, stride_k, B, 0u, 0u};
                const BufferView bufs[9] = {
                    scratch_markov_ctx_.view(),
                    p.rnn_proj_w,
                    p.markov_w1,
                    scratch_anchor_id_.view(),
                    p.out_draft_ids,
                    p.out_draft_k,
                    scratch_rnn_state_[step & 1u].view(),
                    scratch_rnn_state_[(step + 1u) & 1u].view(),
                    scratch_rnn_lat_.view(),
                };
                s.dispatch_threadgroups(pl_markov_rnn_par_batch_, rnn_tgs, B, 1, 128, 1, 1,
                                        bufs, 9, &rp, sizeof(rp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            DSparkMarkovFullQ8BatchParams qp{};
            qp.vocab_size   = q8_fold_vocab_;
            qp.step_idx     = step;
            qp.rank         = kDsparkMarkovRank;
            qp.num_chunks   = kFullQ8NumChunks;
            qp.stride_k     = stride_k;
            qp.out_stride   = stride_k;
            qp.B            = B;
            qp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
            qp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
            qp.eos_token_id = kTokEos;
            qp.softcap      = kFinalLogitSoftcap;
            qp.cum_cut      = p.cum_cut;
            qp.step_tau     = p.step_tau;
            qp.temperature  = p.temperature;
            {
                const BufferView bufs1[9] = {
                    scratch_base_logits_.view(),
                    scratch_rnn_lat_.view(),
                    fold_w_q8_.view(),
                    fold_meta_.view(),
                    scratch_anchor_pos_buf_.view(),
                    scratch_max_k_buf_.view(),
                    p.out_draft_k,
                    scratch_q8_part_stats_.view(),
                    scratch_q8_part_vid_.view(),
                };
                s.dispatch_threadgroups(pl_markov_full_q8_batch_s1_, kFullQ8NumChunks, 1, 1, 256, 1, 1,
                                        bufs1, 9, &qp, sizeof(qp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            {
                const BufferView bufs2[7] = {
                    scratch_q8_part_stats_.view(),
                    scratch_q8_part_vid_.view(),
                    scratch_max_k_buf_.view(),
                    p.out_draft_ids,
                    p.out_draft_probs,
                    p.out_draft_k,
                    scratch_running_cum_.view(),
                };
                s.dispatch_threadgroups(pl_markov_full_q8_batch_s2_, B, 1, 1, 256, 1, 1,
                                        bufs2, 7, &qp, sizeof(qp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }
        return;
    }

    // Fallback: Batched BF16 Top-64 + Multi-Stream Parallel Markov (`rnn_par_batch` + `fold_pick`)
    {
        DSparkTop64Params tp{kVocabSizeReal, M_prop, kTop64NumChunks, 0};
        const BufferView bufs1[3] = {
            scratch_base_logits_.view(),
            scratch_s1_ids_.view(),
            scratch_s1_vals_.view(),
        };
        s.dispatch_threadgroups(pl_top64_stage1_bf16_, kTop64NumChunks, M_prop, 1, 256, 1, 1,
                                bufs1, 3, &tp, sizeof(tp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView bufs2[4] = {
            scratch_s1_ids_.view(),
            scratch_s1_vals_.view(),
            scratch_cand_ids_.view(),
            scratch_cand_base_.view(),
        };
        if (has_top64_s2_fast_) {
            s.dispatch_threadgroups(pl_top64_stage2_fast_, M_prop, 1, 1, 256, 1, 1,
                                    bufs2, 4, &tp, sizeof(tp));
        } else {
            s.dispatch_threadgroups(pl_top64_stage2_, M_prop, 1, 1, 64, 1, 1,
                                    bufs2, 4, &tp, sizeof(tp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    for (uint32_t step = 0u; step < stride_k; ++step) {
        {
            DSparkMarkovRnnBatchParams rp{step, kDsparkMarkovRank, 5120u, stride_k, stride_k, B, 0u, 0u};
            const BufferView bufs[9] = {
                scratch_markov_ctx_.view(),
                p.rnn_proj_w,
                p.markov_w1,
                scratch_anchor_id_.view(),
                p.out_draft_ids,
                p.out_draft_k,
                scratch_rnn_state_[step & 1u].view(),
                scratch_rnn_state_[(step + 1u) & 1u].view(),
                scratch_rnn_lat_.view(),
            };
            s.dispatch_threadgroups(pl_markov_rnn_par_batch_, rnn_tgs, B, 1, 128, 1, 1,
                                    bufs, 9, &rp, sizeof(rp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        {
            DSparkMarkovFoldPickParams fpp{};
            fpp.step_idx     = step;
            fpp.rank         = kDsparkMarkovRank;
            fpp.stride_k     = stride_k;
            fpp.out_stride   = stride_k;
            fpp.anchor_pos0  = 0u;
            fpp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
            fpp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
            fpp.eos_token_id = kTokEos;
            fpp.flags        = 1u; // batched
            fpp.softcap      = kFinalLogitSoftcap;
            fpp.cum_cut      = p.cum_cut;
            fpp.step_tau     = p.step_tau;
            fpp.temperature  = p.temperature;
            const BufferView bufs[11] = {
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
                scratch_rnn_lat_.view(),
                p.fold_w,
                p.fold_b,
                scratch_anchor_pos_buf_.view(),
                scratch_max_k_buf_.view(),
                p.out_draft_ids,
                p.out_draft_probs,
                p.out_draft_k,
                scratch_running_cum_.view(),
            };
            s.dispatch_threadgroups(pl_markov_fold_pick_, B, 1, 1, 256, 1, 1,
                                    bufs, 11, &fpp, sizeof(fpp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }
}

} // namespace dynamo::inkling2

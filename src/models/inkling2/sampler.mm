// src/model/sampler.mm — Deterministic GPU Sampler, Speculative Rejection Verify,
// Prompt Logprobs Extractor, and Self-Contained Metal 4 GPU Test Runner for Module 4 Shaders.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cache/serving_guards.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

namespace dynamo::inkling2 {

namespace {

// Must match shaders/sampler.metal parameter structs byte-for-byte.
struct SamplerPrepParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    float    softcap;
    uint32_t has_grammar_mask;
    uint32_t ignore_eos;
    int32_t  eos_token_id;
    uint32_t pad0;
    uint32_t pad1;
};

struct SamplerBiasParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    uint32_t bias_count;
    uint32_t pad;
};

struct SamplerStatsParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    uint32_t num_chunks;
    float    inv_temp;
};

struct SamplerFilterParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    float    inv_temp;
    float    min_p;
    float    top_p;
    int32_t  top_k;
    uint32_t pad0;
    uint32_t pad1;
};

struct SamplerPickParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    uint32_t num_chunks;
    uint32_t pos0;
    float    inv_temp;
    uint32_t is_sampled;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t stream_tag;
    uint32_t suppress_row;
    int32_t  suppress_id;
    float    softcap;
    uint32_t ignore_eos_mask;
    int32_t  eos_token_id;
    uint32_t pad0;
    uint32_t pad1;
};

struct SamplerVerifyParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    uint32_t pos0;
    float    inv_temp;
    uint32_t is_verify_step;
    uint32_t use_prob_reject;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t ignore_eos;
    int32_t  eos_token_id;
    uint32_t cand_stride;
    uint32_t row_offset;
};

struct SamplerTreeVerifyParams {
    uint32_t num_rows;
    uint32_t vocab_size;
    uint32_t pos0;
    float    inv_temp;
    uint32_t is_sampled;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t ignore_eos_mask;
    int32_t  eos_token_id;
    uint32_t cand_stride;
    uint32_t pad0;
    uint32_t pad1;
};

static_assert(sizeof(TreeVerifyMeta) == 1280u, "TreeVerifyMeta ABI mismatch");
static_assert(sizeof(TreeVerifyOutput) == 144u, "TreeVerifyOutput ABI mismatch");

struct SamplerVerifyBatchParams {
    uint32_t row_offset[16];
    uint32_t row_count[16];
    uint32_t pos0[16];
    uint32_t num_streams;
    uint32_t ignore_eos_mask;
    int32_t  eos_token_id;
    uint32_t pad0;
    uint32_t row_ignore_eos_mask_lo;
    uint32_t row_ignore_eos_mask_hi;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(SamplerVerifyBatchParams) == 224u, "SamplerVerifyBatchParams ABI mismatch");

struct SamplerBatchModeBParams {
    uint32_t num_rows;
    uint32_t num_streams;
    uint32_t vocab_size;
    uint32_t num_chunks;
    float    softcap;
    uint32_t cand_stride;
    int32_t  eos_token_id;
    uint32_t row_ignore_eos_mask_lo;
    uint32_t stream_ignore_eos_mask;
    uint32_t row_ignore_eos_mask_hi;
    uint32_t pad1;
    uint32_t pad2;

    uint32_t row_offset[16];
    uint32_t row_count[16];
    uint32_t pos0[16];
    uint32_t cand_row_off[16];
    float    inv_temp[16];
    uint32_t is_sampled[16];
    float    min_p[16];
    float    top_p[16];
    int32_t  top_k[16];
    uint32_t seed_lo[16];
    uint32_t seed_hi[16];

    uint32_t row_stream[64];
    uint32_t row_local_pos[64];
};
static_assert(sizeof(SamplerBatchModeBParams) == 1264u, "SamplerBatchModeBParams ABI mismatch");

struct PromptLogprobsParams {
    uint32_t num_tokens;
    uint32_t vocab_size;
    uint32_t top_k;
    uint32_t num_chunks;
    float    softcap;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace

// ============================================================================
// GpuSampler Implementation
// ============================================================================
Status GpuSampler::init(MetalDevice& device,
                        uint32_t max_verify_rows,
                        uint32_t max_prompt_logprobs_chunk) {
    max_verify_rows_ = std::max<uint32_t>(1, max_verify_rows);
    max_plp_chunk_   = std::max<uint32_t>(1, max_prompt_logprobs_chunk);

    auto load_pl = [&](const char* name, MetalPipeline* out) -> Status {
        return device.get_pipeline(name, out);
    };

    Status st;
    if (!(st = load_pl("dynamo_samp_prepare_logits",   &pl_prep_logits_)).ok()) return st;
    if (!(st = load_pl("dynamo_samp_apply_bias",       &pl_apply_bias_)).ok()) return st;
    if (!(st = load_pl("dynamo_samp_softmax_stats_s1", &pl_softmax_s1_)).ok()) return st;
    if (!(st = load_pl("dynamo_samp_softmax_stats_s2", &pl_softmax_s2_)).ok()) return st;
    if (!(st = load_pl("dynamo_samp_filter_logits",    &pl_filter_logits_)).ok()) return st;
    if (!(st = load_pl("dynamo_samp_pick_stage1",      &pl_pick_s1_)).ok()) return st;
    if (!(st = load_pl("dynamo_samp_pick_stage2",      &pl_pick_s2_)).ok()) return st;
    if (!(st = load_pl("dynamo_samp_verify_and_emit",  &pl_verify_emit_)).ok()) return st;
    if (!(st = load_pl("dynamo_prompt_logprobs_stage1",&pl_plp_s1_)).ok()) return st;
    if (!(st = load_pl("dynamo_prompt_logprobs_stage2",&pl_plp_s2_)).ok()) return st;
    has_verify_batch_  = load_pl("dynamo_samp_verify_and_emit_batch", &pl_verify_emit_batch_).ok();
    has_verify_ext_    = load_pl("dynamo_samp_verify_and_emit_ext",   &pl_verify_emit_ext_).ok();
    has_verify_mode_b_ = load_pl("dynamo_samp_verify_mode_b",         &pl_verify_mode_b_).ok();
    has_verify_tree_   = load_pl("dynamo_samp_verify_tree_mode_b",    &pl_verify_tree_mode_b_).ok();
    has_verify_mode_b_batch_ =
        load_pl("dynamo_samp_softmax_stats_batch_s1", &pl_softmax_batch_s1_).ok() &&
        load_pl("dynamo_samp_filter_logits_batch",    &pl_filter_batch_).ok() &&
        load_pl("dynamo_samp_pick_batch_s1",          &pl_pick_batch_s1_).ok() &&
        load_pl("dynamo_samp_verify_mode_b_batch",    &pl_verify_mode_b_batch_).ok();

    auto alloc = [&](uint64_t bytes, MetalBuffer* buf) -> Status {
        return device.alloc_shared(bytes, kDynamoTensorAlign, buf);
    };

    if (!(st = alloc(uint64_t(max_verify_rows_) * kVocabSizeReal * sizeof(float), &scratch_work_logits_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * kNumReduceChunks * sizeof(float), &scratch_part_max_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * kNumReduceChunks * sizeof(float), &scratch_part_sum_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * sizeof(float), &scratch_row_max_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * sizeof(float), &scratch_row_sum_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * kNumReduceChunks * sizeof(float), &scratch_part_vals_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * kNumReduceChunks * sizeof(int32_t), &scratch_part_ids_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * sizeof(int32_t), &scratch_sampled_ids_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_verify_rows_) * sizeof(int32_t), &scratch_verify_ext_tokens_)).ok()) return st;
    if (!(st = alloc(uint64_t(kTreeMetaSlots) * sizeof(TreeVerifyMeta), &scratch_tree_verify_meta_)).ok()) return st;
    if (!(st = alloc(sizeof(TreeVerifyOutput), &scratch_tree_verify_out_)).ok()) return st;

    if (!(st = alloc(uint64_t(max_plp_chunk_) * kNumReduceChunks * 64ULL * sizeof(int32_t), &scratch_plp_s1_ids_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_plp_chunk_) * kNumReduceChunks * 64ULL * sizeof(float), &scratch_plp_s1_vals_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_plp_chunk_) * kNumReduceChunks * sizeof(float), &scratch_plp_s1_max_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_plp_chunk_) * kNumReduceChunks * sizeof(float), &scratch_plp_s1_sum_)).ok()) return st;
    if (!(st = alloc(uint64_t(max_plp_chunk_) * kNumReduceChunks * sizeof(uint32_t), &scratch_plp_s1_better_)).ok()) return st;

    initialized_ = true;
    return Status::Ok();
}

void GpuSampler::encode_sample_or_verify(MetalCommandStream& s, const SamplerDispatch& p) {
    encode_sample_or_verify_masked(s, p, 0u);
}

void GpuSampler::encode_sample_or_verify_masked(MetalCommandStream& s,
                                                const SamplerDispatch& p,
                                                uint32_t row_ignore_eos_mask) {
    encode_sample_or_verify_mode_b(s, p, row_ignore_eos_mask, BufferView{}, BufferView{}, 0u, 0u);
}

void GpuSampler::encode_prepare_and_pick(MetalCommandStream& s,
                                         const SamplerDispatch& p,
                                         uint32_t R,
                                         uint32_t row_ignore_eos_mask,
                                         bool need_softmax_stats) {
    const bool is_sampled = (p.temperature > 0.0f);
    const float inv_temp  = is_sampled ? dynamo::cache::safe_inv_temperature(p.temperature) : 1.0f;
    // Enforce mandatory 30.0f softcap whenever temperature > 0 (or caller specified softcap > 0).
    const float softcap   = (p.softcap > 0.0f) ? p.softcap
                                               : (is_sampled ? kFinalLogitSoftcap : 0.0f);

    // 1. Prepare work_logits: mandatory 30*tanh(x/30) softcap + grammar bitset + ignore_eos
    {
        SamplerPrepParams pp{};
        pp.num_rows         = R;
        pp.vocab_size       = kVocabSizeReal;
        pp.softcap          = softcap;
        pp.has_grammar_mask = p.grammar_mask.valid() ? 1u : 0u;
        pp.ignore_eos       = p.ignore_eos ? 1u : 0u;
        pp.eos_token_id     = kTokEos;
        pp.pad0             = row_ignore_eos_mask;

        const BufferView bufs[3] = {p.logits, p.grammar_mask, scratch_work_logits_.view()};
        s.dispatch_threadgroups(pl_prep_logits_, ceil_div(kVocabSizeReal, 256u), R, 1,
                                256, 1, 1, bufs, 3, &pp, sizeof(pp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // 2. Sparse additive logit_bias (if any)
    if (p.bias_count > 0 && p.logit_bias_ids.valid() && p.logit_bias_vals.valid()) {
        SamplerBiasParams bp{R, kVocabSizeReal, p.bias_count, 0};
        const BufferView bufs[3] = {p.logit_bias_ids, p.logit_bias_vals, scratch_work_logits_.view()};
        s.dispatch_threadgroups(pl_apply_bias_, ceil_div(p.bias_count, 64u), R, 1,
                                64, 1, 1, bufs, 3, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    const bool need_filter = is_sampled && (p.min_p > 0.0f || p.top_k > 0 || (p.top_p > 0.0f && p.top_p < 1.0f));

    // 3. Softmax stats + optional min_p / top_k / top_p filtering
    if (need_filter || need_softmax_stats) {
        SamplerStatsParams sp{R, kVocabSizeReal, kNumReduceChunks, inv_temp};
        const BufferView bufs1[3] = {
            scratch_work_logits_.view(),
            scratch_part_max_.view(),
            scratch_part_sum_.view(),
        };
        s.dispatch_threadgroups(pl_softmax_s1_, kNumReduceChunks, R, 1, 256, 1, 1,
                                bufs1, 3, &sp, sizeof(sp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView bufs2[4] = {
            scratch_part_max_.view(),
            scratch_part_sum_.view(),
            scratch_row_max_.view(),
            scratch_row_sum_.view(),
        };
        s.dispatch_threadgroups(pl_softmax_s2_, R, 1, 1, kNumReduceChunks, 1, 1,
                                bufs2, 4, &sp, sizeof(sp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        if (need_filter) {
            SamplerFilterParams fp{};
            fp.num_rows   = R;
            fp.vocab_size = kVocabSizeReal;
            fp.inv_temp   = inv_temp;
            fp.min_p      = p.min_p;
            fp.top_p      = p.top_p;
            fp.top_k      = p.top_k;
            const BufferView fbufs[3] = {
                scratch_work_logits_.view(),
                scratch_row_max_.view(),
                scratch_row_sum_.view(),
            };
            s.dispatch_threadgroups(pl_filter_logits_, R, 1, 1, 256, 1, 1,
                                    fbufs, 3, &fp, sizeof(fp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            // Recompute exact normalized softmax stats over the filtered support if Mode B needs p_r(d).
            if (need_softmax_stats) {
                s.dispatch_threadgroups(pl_softmax_s1_, kNumReduceChunks, R, 1, 256, 1, 1,
                                        bufs1, 3, &sp, sizeof(sp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                s.dispatch_threadgroups(pl_softmax_s2_, R, 1, 1, kNumReduceChunks, 1, 1,
                                        bufs2, 4, &sp, sizeof(sp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }
    }

    // 4. Parallel Greedy Argmax or Keyed Philox4x32-10 Gumbel-Max
    {
        SamplerPickParams kp{};
        kp.num_rows        = R;
        kp.vocab_size      = kVocabSizeReal;
        kp.num_chunks      = kNumReduceChunks;
        kp.pos0            = p.pos0;
        kp.inv_temp        = inv_temp;
        kp.is_sampled      = is_sampled ? 1u : 0u;
        kp.seed_lo         = static_cast<uint32_t>(p.philox_seed & 0xFFFFFFFFULL);
        kp.seed_hi         = static_cast<uint32_t>(p.philox_seed >> 32);
        kp.stream_tag      = 0u;
        kp.suppress_row    = 0u;
        kp.suppress_id     = -1;
        kp.softcap         = 0.0f;
        kp.ignore_eos_mask = 0u;
        kp.eos_token_id    = kTokEos;
        kp.pad0            = 0u;
        kp.pad1            = 0u;

        const BufferView bufs1[3] = {
            scratch_work_logits_.view(),
            scratch_part_vals_.view(),
            scratch_part_ids_.view(),
        };
        s.dispatch_threadgroups(pl_pick_s1_, kNumReduceChunks, R, 1, 256, 1, 1,
                                bufs1, 3, &kp, sizeof(kp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView bufs2[3] = {
            scratch_part_vals_.view(),
            scratch_part_ids_.view(),
            scratch_sampled_ids_.view(),
        };
        s.dispatch_threadgroups(pl_pick_s2_, R, 1, 1, 1, 1, 1,
                                bufs2, 3, &kp, sizeof(kp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }
}

void GpuSampler::encode_sample_or_verify_mode_b(MetalCommandStream& s,
                                                const SamplerDispatch& p,
                                                uint32_t row_ignore_eos_mask,
                                                const BufferView& cand_ids,
                                                const BufferView& cand_probs,
                                                uint32_t cand_stride,
                                                uint32_t row_offset) {
    if (!initialized_ || p.num_rows == 0) return;

    const uint32_t R = std::min(p.num_rows, max_verify_rows_);
    const bool is_sampled = (p.temperature > 0.0f);
    const float inv_temp  = is_sampled ? dynamo::cache::safe_inv_temperature(p.temperature) : 1.0f;
    const bool use_prob_reject = is_sampled && p.is_verify_step && (R > 1u) && p.draft_probs.valid();

    encode_prepare_and_pick(s, p, R, row_ignore_eos_mask, use_prob_reject);

    // 5. Speculative Verify Acceptance & TokenFeedbackSlot Emit
    {
        SamplerVerifyParams vp{};
        vp.num_rows        = R;
        vp.vocab_size      = kVocabSizeReal;
        vp.pos0            = p.pos0;
        vp.inv_temp        = inv_temp;
        vp.is_verify_step  = p.is_verify_step ? 1u : 0u;
        vp.use_prob_reject = use_prob_reject ? 1u : 0u;
        vp.seed_lo         = static_cast<uint32_t>(p.philox_seed & 0xFFFFFFFFULL);
        vp.seed_hi         = static_cast<uint32_t>(p.philox_seed >> 32);
        vp.ignore_eos      = p.ignore_eos ? 1u : 0u;
        vp.eos_token_id    = kTokEos;
        vp.cand_stride     = cand_stride;
        vp.row_offset      = row_offset;

        if (use_prob_reject && has_verify_mode_b_ &&
            cand_stride > 0u && cand_ids.valid() && cand_probs.valid()) {
            const BufferView bufs[10] = {
                scratch_work_logits_.view(),
                scratch_row_max_.view(),
                scratch_row_sum_.view(),
                scratch_sampled_ids_.view(),
                p.draft_ids,
                p.draft_probs,
                cand_ids,
                cand_probs,
                p.out_feedback_slot,
                scratch_verify_ext_tokens_.view(),
            };
            s.dispatch_threadgroups(pl_verify_mode_b_, 1, 1, 1, 256, 1, 1,
                                    bufs, 10, &vp, sizeof(vp));
        } else if (R > 8u && has_verify_ext_) {
            const BufferView bufs[8] = {
                scratch_work_logits_.view(),
                scratch_row_max_.view(),
                scratch_row_sum_.view(),
                scratch_sampled_ids_.view(),
                p.draft_ids,
                p.draft_probs,
                p.out_feedback_slot,
                scratch_verify_ext_tokens_.view(),
            };
            s.dispatch_threadgroups(pl_verify_emit_ext_, 1, 1, 1, 256, 1, 1,
                                    bufs, 8, &vp, sizeof(vp));
        } else {
            const BufferView bufs[7] = {
                scratch_work_logits_.view(),
                scratch_row_max_.view(),
                scratch_row_sum_.view(),
                scratch_sampled_ids_.view(),
                p.draft_ids,
                p.draft_probs,
                p.out_feedback_slot,
            };
            s.dispatch_threadgroups(pl_verify_emit_, 1, 1, 1, 256, 1, 1,
                                    bufs, 7, &vp, sizeof(vp));
        }
    }
}

void GpuSampler::encode_verify_tree(MetalCommandStream& s,
                                    const SamplerDispatch& p,
                                    uint32_t row_ignore_eos_mask,
                                    const TreeVerifyMeta& meta,
                                    const BufferView& cand_ids,
                                    const BufferView& cand_probs,
                                    uint32_t cand_stride,
                                    const BufferView& out_tree_view) {
    if (!initialized_ || !has_verify_tree_ || p.num_rows == 0u) return;

    const uint32_t R = std::clamp<uint32_t>(p.num_rows, 1u, std::min<uint32_t>(max_verify_rows_, 16u));
    const bool is_sampled = (p.temperature > 0.0f);
    const float inv_temp  = is_sampled ? dynamo::cache::safe_inv_temperature(p.temperature) : 1.0f;

    encode_prepare_and_pick(s, p, R, row_ignore_eos_mask, is_sampled && (R > 1u));

    const uint32_t m_slot = (tree_meta_cursor_++) & (kTreeMetaSlots - 1u);
    const uint64_t m_off  = static_cast<uint64_t>(m_slot) * sizeof(TreeVerifyMeta);
    if (scratch_tree_verify_meta_.host_ptr) {
        std::memcpy(static_cast<uint8_t*>(scratch_tree_verify_meta_.host_ptr) + m_off,
                    &meta, sizeof(TreeVerifyMeta));
    }
    const BufferView meta_view = scratch_tree_verify_meta_.view(m_off, sizeof(TreeVerifyMeta));

    SamplerTreeVerifyParams tvp{};
    tvp.num_rows        = R;
    tvp.vocab_size      = kVocabSizeReal;
    tvp.pos0            = p.pos0;
    tvp.inv_temp        = inv_temp;
    tvp.is_sampled      = is_sampled ? 1u : 0u;
    tvp.seed_lo         = static_cast<uint32_t>(p.philox_seed & 0xFFFFFFFFULL);
    tvp.seed_hi         = static_cast<uint32_t>(p.philox_seed >> 32);
    tvp.ignore_eos_mask = p.ignore_eos ? 0xFFFFFFFFu : row_ignore_eos_mask;
    tvp.eos_token_id    = kTokEos;
    tvp.cand_stride     = (cand_stride > 0u && cand_ids.valid() && cand_probs.valid()) ? cand_stride : 0u;
    tvp.pad0            = 0u;
    tvp.pad1            = 0u;

    const BufferView cids_v = cand_ids.valid() ? cand_ids : scratch_sampled_ids_.view();
    const BufferView cprb_v = cand_probs.valid() ? cand_probs : scratch_row_sum_.view();
    const BufferView out_v  = out_tree_view.valid() ? out_tree_view : scratch_tree_verify_out_.view();
    const BufferView bufs[8] = {
        scratch_work_logits_.view(),
        scratch_row_max_.view(),
        scratch_row_sum_.view(),
        scratch_sampled_ids_.view(),
        meta_view,
        cids_v,
        cprb_v,
        out_v,
    };
    s.dispatch_threadgroups(pl_verify_tree_mode_b_, 1u, 1u, 1u, 256u, 1u, 1u,
                            bufs, 8u, &tvp, sizeof(tvp));
}

TreeVerifyOutput GpuSampler::read_tree_verify_output() const noexcept {
    TreeVerifyOutput out{};
    if (scratch_tree_verify_out_.host_ptr) {
        std::memcpy(&out, scratch_tree_verify_out_.host_ptr, sizeof(TreeVerifyOutput));
    }
    return out;
}

void GpuSampler::encode_batched_greedy(MetalCommandStream& s,
                                       const BufferView& logits,
                                       uint32_t batch_size,
                                       float softcap,
                                       uint64_t ignore_eos_mask,
                                       BufferView* out_sampled_ids) {
    if (!initialized_ || batch_size == 0u) return;

    const uint32_t R = std::min<uint32_t>({batch_size, max_verify_rows_, 64u});
    SamplerPickParams kp{};
    kp.num_rows        = R;
    kp.vocab_size      = kVocabSizeReal;
    kp.num_chunks      = kNumReduceChunks;
    kp.pos0            = 0u;
    kp.inv_temp        = 1.0f;
    kp.is_sampled      = 0u;
    kp.seed_lo         = 0u;
    kp.seed_hi         = 0u;
    kp.stream_tag      = 0u;
    kp.suppress_row    = 0u;
    kp.suppress_id     = -1;
    kp.softcap         = softcap;
    kp.ignore_eos_mask = static_cast<uint32_t>(ignore_eos_mask & 0xFFFFFFFFULL);
    kp.eos_token_id    = kTokEos;
    kp.pad0            = static_cast<uint32_t>(ignore_eos_mask >> 32);
    kp.pad1            = 0u;

    const BufferView bufs1[3] = {
        logits,
        scratch_part_vals_.view(),
        scratch_part_ids_.view(),
    };
    s.dispatch_threadgroups(pl_pick_s1_, kNumReduceChunks, R, 1, 256, 1, 1,
                            bufs1, 3, &kp, sizeof(kp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    const BufferView bufs2[3] = {
        scratch_part_vals_.view(),
        scratch_part_ids_.view(),
        scratch_sampled_ids_.view(),
    };
    s.dispatch_threadgroups(pl_pick_s2_, R, 1, 1, 1, 1, 1,
                            bufs2, 3, &kp, sizeof(kp));

    if (out_sampled_ids) {
        *out_sampled_ids = scratch_sampled_ids_.view();
    }
}

void GpuSampler::encode_batched_greedy_verify(MetalCommandStream& s,
                                              const BufferView& logits,
                                              uint32_t total_rows,
                                              uint32_t num_streams,
                                              const uint32_t* row_offsets,
                                              const uint32_t* row_counts,
                                              const uint32_t* pos0s,
                                              float softcap,
                                              uint64_t row_ignore_eos_mask,
                                              uint32_t stream_ignore_eos_mask,
                                              const BufferView& flat_draft_ids,
                                              const BufferView& out_feedback_slots) {
    if (!initialized_ || !has_verify_batch_ || total_rows == 0u || num_streams == 0u) return;

    const uint32_t B = std::min<uint32_t>(num_streams, 16u);
    uint64_t eff_row_ig_mask = row_ignore_eos_mask;
    SamplerVerifyBatchParams vbp{};
    for (uint32_t b = 0u; b < B; ++b) {
        vbp.row_offset[b] = row_offsets[b];
        vbp.row_count[b]  = row_counts[b];
        vbp.pos0[b]       = pos0s[b];
        if (((stream_ignore_eos_mask >> b) & 1u) != 0u) {
            for (uint32_t l = 0u; l < row_counts[b]; ++l) {
                const uint32_t gr = row_offsets[b] + l;
                if (gr < 64u) eff_row_ig_mask |= (1ULL << gr);
            }
        }
    }
    vbp.num_streams            = B;
    vbp.ignore_eos_mask        = stream_ignore_eos_mask;
    vbp.eos_token_id           = kTokEos;
    vbp.pad0                   = 0u;
    vbp.row_ignore_eos_mask_lo = static_cast<uint32_t>(eff_row_ig_mask & 0xFFFFFFFFULL);
    vbp.row_ignore_eos_mask_hi = static_cast<uint32_t>(eff_row_ig_mask >> 32);
    vbp.pad1                   = 0u;
    vbp.pad2                   = 0u;

    BufferView sampled_view{};
    encode_batched_greedy(s, logits, total_rows, softcap, eff_row_ig_mask, &sampled_view);
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    const BufferView bufs[3] = {
        sampled_view,
        flat_draft_ids,
        out_feedback_slots,
    };
    s.dispatch_threadgroups(pl_verify_emit_batch_, B, 1, 1, 64, 1, 1, bufs, 3, &vbp, sizeof(vbp));
}

void GpuSampler::encode_batched_mode_b_verify(MetalCommandStream& s,
                                              const BufferView& logits,
                                              uint32_t total_rows,
                                              uint32_t num_streams,
                                              const BatchedModeBStreamParams* streams,
                                              float softcap,
                                              uint64_t row_ignore_eos_mask,
                                              const BufferView& flat_draft_ids,
                                              const BufferView& flat_draft_probs,
                                              const BufferView& cand_ids,
                                              const BufferView& cand_probs,
                                              uint32_t cand_stride,
                                              const BufferView& out_feedback_slots) {
    if (!initialized_ || !has_verify_mode_b_batch_ || total_rows == 0u ||
        num_streams == 0u || !streams) {
        return;
    }

    const uint32_t R = std::min<uint32_t>({total_rows, max_verify_rows_, 64u});
    const uint32_t B = std::min<uint32_t>(num_streams, 16u);

    SamplerBatchModeBParams bp{};
    bp.num_rows               = R;
    bp.num_streams            = B;
    bp.vocab_size             = kVocabSizeReal;
    bp.num_chunks             = kNumReduceChunks;
    bp.softcap                = (softcap > 0.0f) ? softcap : kFinalLogitSoftcap;
    bp.cand_stride            = (cand_stride > 0u && cand_ids.valid() && cand_probs.valid()) ? cand_stride : 0u;
    bp.eos_token_id           = kTokEos;

    bool any_sampled = false;
    bool any_filter  = false;
    uint32_t stream_ig_mask  = 0u;
    uint64_t eff_row_ig_mask = row_ignore_eos_mask;
    for (uint32_t b = 0u; b < B; ++b) {
        const auto& st = streams[b];
        const bool is_samp = (st.temperature > 0.0f);
        bp.row_offset[b]   = st.row_offset;
        bp.row_count[b]    = st.row_count;
        bp.pos0[b]         = st.pos0;
        bp.cand_row_off[b] = st.cand_row_off;
        bp.inv_temp[b]     = is_samp ? dynamo::cache::safe_inv_temperature(st.temperature) : 1.0f;
        bp.is_sampled[b]   = is_samp ? 1u : 0u;
        bp.min_p[b]        = st.min_p;
        bp.top_p[b]        = st.top_p;
        bp.top_k[b]        = st.top_k;
        bp.seed_lo[b]      = static_cast<uint32_t>(st.philox_seed & 0xFFFFFFFFULL);
        bp.seed_hi[b]      = static_cast<uint32_t>(st.philox_seed >> 32);
        if (st.ignore_eos) stream_ig_mask |= (1u << b);
        if (is_samp) {
            any_sampled = true;
            if (st.min_p > 0.0f || st.top_k > 0 || (st.top_p > 0.0f && st.top_p < 1.0f)) {
                any_filter = true;
            }
        }
        for (uint32_t l = 0u; l < st.row_count; ++l) {
            const uint32_t gr = st.row_offset + l;
            if (gr < 64u) {
                bp.row_stream[gr]    = b;
                bp.row_local_pos[gr] = st.pos0 + l;
                if (st.ignore_eos) eff_row_ig_mask |= (1ULL << gr);
            }
        }
    }
    bp.stream_ignore_eos_mask = stream_ig_mask;
    bp.row_ignore_eos_mask_lo = static_cast<uint32_t>(eff_row_ig_mask & 0xFFFFFFFFULL);
    bp.row_ignore_eos_mask_hi = static_cast<uint32_t>(eff_row_ig_mask >> 32);

    // 1. Mandatory softcap-30 + per-row EOS mask -> scratch_work_logits_
    {
        SamplerPrepParams pp{};
        pp.num_rows         = R;
        pp.vocab_size       = kVocabSizeReal;
        pp.softcap          = bp.softcap;
        pp.has_grammar_mask = 0u;
        pp.ignore_eos       = 0u;
        pp.eos_token_id     = kTokEos;
        pp.pad0             = bp.row_ignore_eos_mask_lo;
        pp.pad1             = bp.row_ignore_eos_mask_hi;
        const BufferView pbufs[3] = {logits, scratch_sampled_ids_.view(), scratch_work_logits_.view()};
        s.dispatch_threadgroups(pl_prep_logits_, ceil_div(kVocabSizeReal, 256u), R, 1,
                                256, 1, 1, pbufs, 3, &pp, sizeof(pp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // 2. Per-stream softmax stats + optional per-stream min_p / top_k / top_p filtering
    if (any_sampled) {
        const BufferView s1bufs[3] = {
            scratch_work_logits_.view(),
            scratch_part_max_.view(),
            scratch_part_sum_.view(),
        };
        const BufferView s2bufs[4] = {
            scratch_part_max_.view(),
            scratch_part_sum_.view(),
            scratch_row_max_.view(),
            scratch_row_sum_.view(),
        };
        SamplerStatsParams sp{R, kVocabSizeReal, kNumReduceChunks, 1.0f};
        s.dispatch_threadgroups(pl_softmax_batch_s1_, kNumReduceChunks, R, 1, 256, 1, 1,
                                s1bufs, 3, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        s.dispatch_threadgroups(pl_softmax_s2_, R, 1, 1, kNumReduceChunks, 1, 1,
                                s2bufs, 4, &sp, sizeof(sp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        if (any_filter) {
            const BufferView fbufs[3] = {
                scratch_work_logits_.view(),
                scratch_row_max_.view(),
                scratch_row_sum_.view(),
            };
            s.dispatch_threadgroups(pl_filter_batch_, R, 1, 1, 256, 1, 1,
                                    fbufs, 3, &bp, sizeof(bp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            // Recompute exact normalized softmax stats over each filtered stream's support
            s.dispatch_threadgroups(pl_softmax_batch_s1_, kNumReduceChunks, R, 1, 256, 1, 1,
                                    s1bufs, 3, &bp, sizeof(bp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            s.dispatch_threadgroups(pl_softmax_s2_, R, 1, 1, kNumReduceChunks, 1, 1,
                                    s2bufs, 4, &sp, sizeof(sp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }

    // 3. Per-stream Greedy Argmax / Keyed Philox4x32-10 Gumbel-Max (for greedy verify & all-accepted bonus token)
    {
        const BufferView pk1bufs[3] = {
            scratch_work_logits_.view(),
            scratch_part_vals_.view(),
            scratch_part_ids_.view(),
        };
        s.dispatch_threadgroups(pl_pick_batch_s1_, kNumReduceChunks, R, 1, 256, 1, 1,
                                pk1bufs, 3, &bp, sizeof(bp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        SamplerPickParams kp{};
        kp.num_rows   = R;
        kp.vocab_size = kVocabSizeReal;
        kp.num_chunks = kNumReduceChunks;
        const BufferView pk2bufs[3] = {
            scratch_part_vals_.view(),
            scratch_part_ids_.view(),
            scratch_sampled_ids_.view(),
        };
        s.dispatch_threadgroups(pl_pick_s2_, R, 1, 1, 1, 1, 1,
                                pk2bufs, 3, &kp, sizeof(kp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // 4. Parallel B-stream Exact Mode B Rejection + norm(max(0, p - q)) Resample + Mixed Greedy Verify
    {
        const BufferView d_ids_v  = flat_draft_ids.valid() ? flat_draft_ids : scratch_sampled_ids_.view();
        const BufferView d_prb_v  = flat_draft_probs.valid() ? flat_draft_probs : scratch_row_sum_.view();
        const BufferView c_ids_v  = cand_ids.valid() ? cand_ids : scratch_sampled_ids_.view();
        const BufferView c_prb_v  = cand_probs.valid() ? cand_probs : scratch_row_sum_.view();
        const BufferView vbufs[9] = {
            scratch_work_logits_.view(),
            scratch_row_max_.view(),
            scratch_row_sum_.view(),
            scratch_sampled_ids_.view(),
            d_ids_v,
            d_prb_v,
            c_ids_v,
            c_prb_v,
            out_feedback_slots,
        };
        s.dispatch_threadgroups(pl_verify_mode_b_batch_, B, 1, 1, 256, 1, 1,
                                vbufs, 9, &bp, sizeof(bp));
    }
}

void GpuSampler::encode_prompt_logprobs(MetalCommandStream& s, const PromptLogprobsTopKDispatch& p) {
    if (!initialized_ || p.num_tokens == 0) return;

    const uint32_t K = std::min<uint32_t>(p.top_k, 64u);
    const uint64_t row_out_elems = static_cast<uint64_t>(K + 1u);

    for (uint32_t off = 0; off < p.num_tokens; off += max_plp_chunk_) {
        const uint32_t chunk = std::min(max_plp_chunk_, p.num_tokens - off);

        const BufferView logits_slice = p.logits.slice(
            static_cast<uint64_t>(off) * kVocabSizeReal * sizeof(float),
            static_cast<uint64_t>(chunk) * kVocabSizeReal * sizeof(float));
        const BufferView ids_slice = p.prompt_ids.slice(
            static_cast<uint64_t>(off) * sizeof(int32_t),
            static_cast<uint64_t>(chunk) * sizeof(int32_t));
        const BufferView out_ids_slice = p.out_topk_ids.slice(
            static_cast<uint64_t>(off) * row_out_elems * sizeof(int32_t),
            static_cast<uint64_t>(chunk) * row_out_elems * sizeof(int32_t));
        const BufferView out_lp_slice = p.out_topk_logprobs.slice(
            static_cast<uint64_t>(off) * row_out_elems * sizeof(float),
            static_cast<uint64_t>(chunk) * row_out_elems * sizeof(float));
        const BufferView out_rk_slice = p.out_topk_ranks.slice(
            static_cast<uint64_t>(off) * row_out_elems * sizeof(int32_t),
            static_cast<uint64_t>(chunk) * row_out_elems * sizeof(int32_t));

        PromptLogprobsParams pp{};
        pp.num_tokens = chunk;
        pp.vocab_size = kVocabSizeReal;
        pp.top_k      = K;
        pp.num_chunks = kNumReduceChunks;
        pp.softcap    = kFinalLogitSoftcap;

        const BufferView bufs1[7] = {
            logits_slice,
            ids_slice,
            scratch_plp_s1_ids_.view(),
            scratch_plp_s1_vals_.view(),
            scratch_plp_s1_max_.view(),
            scratch_plp_s1_sum_.view(),
            scratch_plp_s1_better_.view(),
        };
        s.dispatch_threadgroups(pl_plp_s1_, kNumReduceChunks, chunk, 1, 64, 1, 1,
                                bufs1, 7, &pp, sizeof(pp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView bufs2[10] = {
            logits_slice,
            ids_slice,
            scratch_plp_s1_ids_.view(),
            scratch_plp_s1_vals_.view(),
            scratch_plp_s1_max_.view(),
            scratch_plp_s1_sum_.view(),
            scratch_plp_s1_better_.view(),
            out_ids_slice,
            out_lp_slice,
            out_rk_slice,
        };
        s.dispatch_threadgroups(pl_plp_s2_, chunk, 1, 1, 64, 1, 1,
                                bufs2, 10, &pp, sizeof(pp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }
}

// ============================================================================
// CPU Exact Reference Math Helpers
// ============================================================================
namespace sampler_ref {

float softcap_30(float x, float cap) noexcept {
    if (cap <= 0.0f) return x;
    return cap * std::tanh(x / cap);
}

std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr,
                                      std::array<uint32_t, 2> key) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * ctr[0];
        const uint64_t p1 = static_cast<uint64_t>(kM1) * ctr[2];
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr = {hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0};
        key[0] += kW0;
        key[1] += kW1;
    }
    return ctr;
}

float philox_gumbel(uint32_t token_id, uint32_t pos, uint32_t stream_tag, uint64_t seed) noexcept {
    const std::array<uint32_t, 2> key = {
        static_cast<uint32_t>(seed & 0xFFFFFFFFULL),
        static_cast<uint32_t>(seed >> 32),
    };
    const uint32_t x = philox4x32_10({token_id, pos, stream_tag, 0u}, key)[0];
    const float w = std::min((static_cast<float>(x) + 0.5f) * (1.0f / 4294967296.0f),
                             1.0f - 1.0f / 16777216.0f);
    const float e = (w < 0.0625f)
                  ? w * (1.0f + w * (0.5f + w * (1.0f / 3.0f + w * (0.25f + 0.2f * w))))
                  : -std::log(1.0f - w);
    return -std::log(e);
}

float philox_uniform(uint32_t pos, uint32_t lane_idx, uint64_t seed) noexcept {
    const std::array<uint32_t, 2> key = {
        static_cast<uint32_t>(seed & 0xFFFFFFFFULL),
        static_cast<uint32_t>(seed >> 32),
    };
    const uint32_t x = philox4x32_10({0x52454A45u, pos, lane_idx, 0u}, key)[0];
    return (static_cast<float>(x) + 0.5f) * (1.0f / 4294967296.0f);
}

// ============================================================================
// Self-Contained Metal 4 GPU Kernel Verification Harness (Module 4 Tests Only)
// Runs directly on Apple Silicon Metal 4 GPU without defining any
// global `dynamo::MetalDevice::create` symbols (zero collision on Phase 2 merge!).
// ============================================================================
namespace {

struct LocalMetalRunner {
    id<MTLDevice>            dev   = nil;
    id<MTLLibrary>           lib   = nil;
    id<MTL4CommandQueue>     q4    = nil;
    id<MTL4CommandAllocator> alloc = nil;
    id<MTL4CommandBuffer>    cb4   = nil;
    id<MTL4ArgumentTable>    argt  = nil;
    id<MTLResidencySet>      res   = nil;
    id<MTLSharedEvent>       ev    = nil;
    id<MTLBuffer>            param_slab = nil;
    id<MTLBuffer>            dummy_buf  = nil;
    uint64_t                 param_off  = 0;
    uint64_t                 ev_val     = 0;

    Status init(const std::string& metallib_path) {
        @autoreleasepool {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) return Status::Err(ErrorCode::BackendError, "MTLCreateSystemDefaultDevice returned nil");

            NSError* err = nil;
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
            lib = [dev newLibraryWithURL:url error:&err];
            if (!lib) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown";
                return Status::Err(ErrorCode::BackendError, "Failed to load metallib " + metallib_path + ": " + msg);
            }

            q4 = [dev newMTL4CommandQueue];
            if (!q4) return Status::Err(ErrorCode::BackendError, "Failed to create MTL4CommandQueue");

            alloc = [dev newCommandAllocator];
            cb4   = [dev newCommandBuffer];
            MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
            atd.maxBufferBindCount = 31;
            atd.maxTextureBindCount = 0;
            atd.maxSamplerStateBindCount = 0;
            argt = [dev newArgumentTableWithDescriptor:atd error:&err];
            if (!argt) return Status::Err(ErrorCode::BackendError, "Failed to create MTL4ArgumentTable");

            MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 64;
            res = [dev newResidencySetWithDescriptor:rsd error:&err];
            if (!res) return Status::Err(ErrorCode::BackendError, "Failed to create MTLResidencySet");

            ev = [dev newSharedEvent];
            param_slab = [dev newBufferWithLength:256 * 1024 options:MTLResourceStorageModeShared];
            dummy_buf  = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            std::memset(dummy_buf.contents, 0, 256);
            [res addAllocation:param_slab];
            [res addAllocation:dummy_buf];
            [res commit];
            [res requestResidency];
            id<MTLResidencySet> sets[1] = {res};
            [q4 addResidencySets:sets count:1];
            return Status::Ok();
        }
    }

    id<MTLBuffer> alloc_buf(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 256)
                                           options:MTLResourceStorageModeShared];
        std::memset(b.contents, 0, b.length);
        [res addAllocation:b];
        [res commit];
        return b;
    }

    id<MTLComputePipelineState> pso(const char* name, Status* st) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            *st = Status::Err(ErrorCode::BackendError, std::string("Missing shader function: ") + name);
            return nil;
        }
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!ps) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown";
            *st = Status::Err(ErrorCode::BackendError, std::string("PSO compile failed for ") + name + ": " + msg);
            return nil;
        }
        return ps;
    }

    void encode_dispatch(id<MTL4ComputeCommandEncoder> enc,
                         id<MTLComputePipelineState> ps,
                         MTLSize grid,
                         MTLSize tg,
                         const std::vector<id<MTLBuffer>>& bufs,
                         const void* params,
                         size_t param_bytes) {
        [enc setComputePipelineState:ps];
        for (size_t i = 0; i < bufs.size(); ++i) {
            id<MTLBuffer> b = bufs[i] ? bufs[i] : dummy_buf;
            [argt setAddress:b.gpuAddress atIndex:i];
        }
        if (params != nullptr && param_bytes > 0) {
            const uint64_t off = (param_off + 15ULL) & ~15ULL;
            std::memcpy(static_cast<uint8_t*>(param_slab.contents) + off, params, param_bytes);
            [argt setAddress:(param_slab.gpuAddress + off) atIndex:bufs.size()];
            param_off = off + param_bytes;
        }
        [enc setArgumentTable:argt];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
    }

    void submit_and_wait(id<MTL4ComputeCommandEncoder> enc) {
        [enc endEncoding];
        [cb4 endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1];
        ++ev_val;
        [q4 signalEvent:ev value:ev_val];
        // Wait via MTLSharedEvent waitUntilSignaledValue
        [ev waitUntilSignaledValue:ev_val timeoutMS:10000];
        [alloc reset];
        param_off = 0;
    }
};

} // namespace

Status run_gpu_kernel_selftests(const std::string& metallib_path) {
    @autoreleasepool {
        LocalMetalRunner r;
        Status st = r.init(metallib_path);
        if (!st.ok()) return st;

        // --------------------------------------------------------------------
        // Test A: Sampler Softcap-30 + Greedy Tie-Break + Philox4x32-10 Match + Prob Reject
        // --------------------------------------------------------------------
        auto ps_prep   = r.pso("dynamo_samp_prepare_logits", &st); if (!st.ok()) return st;
        auto ps_bias   = r.pso("dynamo_samp_apply_bias", &st);     if (!st.ok()) return st;
        auto ps_sm1    = r.pso("dynamo_samp_softmax_stats_s1", &st); if (!st.ok()) return st;
        auto ps_sm2    = r.pso("dynamo_samp_softmax_stats_s2", &st); if (!st.ok()) return st;
        auto ps_pick1  = r.pso("dynamo_samp_pick_stage1", &st);    if (!st.ok()) return st;
        auto ps_pick2  = r.pso("dynamo_samp_pick_stage2", &st);    if (!st.ok()) return st;
        auto ps_verify = r.pso("dynamo_samp_verify_and_emit", &st);if (!st.ok()) return st;
        auto ps_plp1   = r.pso("dynamo_prompt_logprobs_stage1", &st); if (!st.ok()) return st;
        auto ps_plp2   = r.pso("dynamo_prompt_logprobs_stage2", &st); if (!st.ok()) return st;

        // 1. Greedy lowest-index tie-break (+0 vs -0 and equal peaks) + ignore_eos + logit_bias
        {
            const uint32_t V = kVocabSizeReal;
            auto b_raw   = r.alloc_buf(V * sizeof(float));
            auto b_work  = r.alloc_buf(V * sizeof(float));
            auto b_pv    = r.alloc_buf(64 * sizeof(float));
            auto b_pi    = r.alloc_buf(64 * sizeof(int32_t));
            auto b_sid   = r.alloc_buf(sizeof(int32_t));
            auto b_slot  = r.alloc_buf(sizeof(TokenFeedbackSlot));
            auto b_bids  = r.alloc_buf(sizeof(int32_t));
            auto b_bvals = r.alloc_buf(sizeof(float));

            auto* raw = static_cast<float*>(b_raw.contents);
            for (uint32_t i = 0; i < V; ++i) raw[i] = -10.0f;
            raw[kTokEos] = 1000.0f; // Must be masked by ignore_eos=1!
            raw[42]      = 12.5f;   // Ties with 777 -> lowest id (42) MUST win!
            raw[777]     = 12.5f;
            raw[999]     = std::numeric_limits<float>::quiet_NaN(); // NaN must lose!
            // Also verify logit_bias can boost token 123 to win in a second run.
            static_cast<int32_t*>(b_bids.contents)[0] = 123;
            static_cast<float*>(b_bvals.contents)[0]  = 50.0f;

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];

            SamplerPrepParams pp{1, V, kFinalLogitSoftcap, 0, 1, kTokEos, 0, 0};
            r.encode_dispatch(enc, ps_prep, MTLSizeMake(ceil_div(V, 256u), 1, 1), MTLSizeMake(256, 1, 1),
                              {b_raw, nil, b_work}, &pp, sizeof(pp));

            SamplerPickParams kp{1, V, 64, 17, 1.0f, 0, 0, 0, 0, 0, -1, 0.0f, 0u, kTokEos, 0u, 0u};
            r.encode_dispatch(enc, ps_pick1, MTLSizeMake(64, 1, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_pv, b_pi}, &kp, sizeof(kp));
            r.encode_dispatch(enc, ps_pick2, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1),
                              {b_pv, b_pi, b_sid}, &kp, sizeof(kp));
            SamplerVerifyParams vp{1, V, 17, 1.0f, 0, 0, 0, 0, 1, kTokEos, 0, 0};
            r.encode_dispatch(enc, ps_verify, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
                              {b_work, nil, nil, b_sid, nil, nil, b_slot}, &vp, sizeof(vp));
            r.submit_and_wait(enc);

            const auto* slot = static_cast<const TokenFeedbackSlot*>(b_slot.contents);
            if (slot->num_emitted != 1 || slot->token_ids[0] != 42 || (slot->flags & 2u) == 0u) {
                return Status::Err(ErrorCode::BackendError,
                                   "GPU greedy tie-break/ignore_eos failed: got id=" +
                                   std::to_string(slot->token_ids[0]));
            }

            // Now apply logit_bias (+50 to id 123) and verify softcap + bias
            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            enc = [r.cb4 computeCommandEncoder];
            SamplerBiasParams bp{1, V, 1, 0};
            r.encode_dispatch(enc, ps_bias, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_bids, b_bvals, b_work}, &bp, sizeof(bp));
            r.encode_dispatch(enc, ps_pick1, MTLSizeMake(64, 1, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_pv, b_pi}, &kp, sizeof(kp));
            r.encode_dispatch(enc, ps_pick2, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1),
                              {b_pv, b_pi, b_sid}, &kp, sizeof(kp));
            r.encode_dispatch(enc, ps_verify, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
                              {b_work, nil, nil, b_sid, nil, nil, b_slot}, &vp, sizeof(vp));
            r.submit_and_wait(enc);

            if (slot->token_ids[0] != 123) {
                return Status::Err(ErrorCode::BackendError, "GPU logit_bias failed: expected 123");
            }
        }

        // 2. Softcap-30 + Philox4x32-10 Gumbel-Max EXACT CPU vs GPU Parity (T=1.0, multi-row verify!)
        {
            const uint32_t V = kVocabSizeReal;
            const uint32_t R = 3;
            const uint32_t pos0 = 100;
            const uint64_t seed = 0x123456789ABCDEF0ULL;
            auto b_raw   = r.alloc_buf(R * V * sizeof(float));
            auto b_work  = r.alloc_buf(R * V * sizeof(float));
            auto b_pv    = r.alloc_buf(R * 64 * sizeof(float));
            auto b_pi    = r.alloc_buf(R * 64 * sizeof(int32_t));
            auto b_sid   = r.alloc_buf(R * sizeof(int32_t));
            auto b_draft = r.alloc_buf((R - 1) * sizeof(int32_t));
            auto b_slot  = r.alloc_buf(sizeof(TokenFeedbackSlot));

            auto* raw = static_cast<float*>(b_raw.contents);
            // Put massive raw logits (e.g. 90 vs 85) where WITHOUT softcap 90 dominates completely,
            // while WITH 30*tanh(x/30) softcap both compress near 29.85 so Gumbel noise decides!
            for (uint32_t row = 0; row < R; ++row) {
                for (uint32_t i = 0; i < V; ++i) raw[row * V + i] = -50.0f;
                for (uint32_t j = 0; j < 16; ++j) {
                    raw[row * V + 1000 + j] = 80.0f + float(j) * 0.5f;
                }
            }

            // Compute exact CPU reference tokens after softcap-30 + Philox4x32-10 Gumbel-max
            int32_t cpu_toks[3] = {0, 0, 0};
            for (uint32_t row = 0; row < R; ++row) {
                float best_s = -INFINITY;
                int32_t best_i = 0;
                for (uint32_t i = 0; i < V; ++i) {
                    float c = softcap_30(raw[row * V + i]);
                    float s = c + philox_gumbel(i, pos0 + row, 0u, seed);
                    if (s > best_s || (s == best_s && int32_t(i) < best_i)) {
                        best_s = s;
                        best_i = static_cast<int32_t>(i);
                    }
                }
                cpu_toks[row] = best_i;
            }
            // Draft row 0 matches, draft row 1 intentionally mismatches -> expect 1 accept + bonus cpu_toks[1]
            static_cast<int32_t*>(b_draft.contents)[0] = cpu_toks[0];
            static_cast<int32_t*>(b_draft.contents)[1] = cpu_toks[1] ^ 1;

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];

            SamplerPrepParams pp{R, V, kFinalLogitSoftcap, 0, 0, kTokEos, 0, 0};
            r.encode_dispatch(enc, ps_prep, MTLSizeMake(ceil_div(V, 256u), R, 1), MTLSizeMake(256, 1, 1),
                              {b_raw, nil, b_work}, &pp, sizeof(pp));
            SamplerPickParams kp{R, V, 64, pos0, 1.0f, 1,
                                 static_cast<uint32_t>(seed & 0xFFFFFFFFULL),
                                 static_cast<uint32_t>(seed >> 32),
                                 0, 0, -1, 0.0f, 0u, kTokEos, 0u, 0u};
            r.encode_dispatch(enc, ps_pick1, MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_pv, b_pi}, &kp, sizeof(kp));
            r.encode_dispatch(enc, ps_pick2, MTLSizeMake(R, 1, 1), MTLSizeMake(1, 1, 1),
                              {b_pv, b_pi, b_sid}, &kp, sizeof(kp));
            SamplerVerifyParams vp{R, V, pos0, 1.0f, 1, 0,
                                   static_cast<uint32_t>(seed & 0xFFFFFFFFULL),
                                   static_cast<uint32_t>(seed >> 32),
                                   0, kTokEos, 0, 0};
            r.encode_dispatch(enc, ps_verify, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
                              {b_work, nil, nil, b_sid, b_draft, nil, b_slot}, &vp, sizeof(vp));
            r.submit_and_wait(enc);

            const auto* gpu_sids = static_cast<const int32_t*>(b_sid.contents);
            for (uint32_t row = 0; row < R; ++row) {
                if (gpu_sids[row] != cpu_toks[row]) {
                    return Status::Err(ErrorCode::BackendError,
                                       "GPU Philox4x32-10 Gumbel-Max mismatch on row " + std::to_string(row));
                }
            }
            const auto* slot = static_cast<const TokenFeedbackSlot*>(b_slot.contents);
            if (slot->num_emitted != 2 || slot->token_ids[0] != cpu_toks[0] || slot->token_ids[1] != cpu_toks[1]) {
                return Status::Err(ErrorCode::BackendError, "GPU SampledSpec::Match verify emit mismatch");
            }
        }

        // 3. PromptLogprobs Top-20 + Actual Token Exactness (after softcap-30)
        {
            const uint32_t V = kVocabSizeReal;
            const uint32_t K = 20;
            auto b_raw  = r.alloc_buf(V * sizeof(float));
            auto b_pids = r.alloc_buf(sizeof(int32_t));
            auto b_s1i  = r.alloc_buf(64 * 64 * sizeof(int32_t));
            auto b_s1v  = r.alloc_buf(64 * 64 * sizeof(float));
            auto b_s1m  = r.alloc_buf(64 * sizeof(float));
            auto b_s1s  = r.alloc_buf(64 * sizeof(float));
            auto b_s1b  = r.alloc_buf(64 * sizeof(uint32_t));
            auto b_oi   = r.alloc_buf((K + 1) * sizeof(int32_t));
            auto b_olp  = r.alloc_buf((K + 1) * sizeof(float));
            auto b_ork  = r.alloc_buf((K + 1) * sizeof(int32_t));

            auto* raw = static_cast<float*>(b_raw.contents);
            for (uint32_t i = 0; i < V; ++i) raw[i] = -20.0f;
            for (uint32_t j = 0; j < 25; ++j) raw[5000 + j] = 2.0f + float(j) * 0.5f;
            const int32_t actual = 5002; // Rank should be 23 (outside top-20!)
            static_cast<int32_t*>(b_pids.contents)[0] = actual;

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];
            PromptLogprobsParams pp{1, V, K, 64, kFinalLogitSoftcap, 0, 0, 0};
            r.encode_dispatch(enc, ps_plp1, MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_raw, b_pids, b_s1i, b_s1v, b_s1m, b_s1s, b_s1b}, &pp, sizeof(pp));
            r.encode_dispatch(enc, ps_plp2, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_raw, b_pids, b_s1i, b_s1v, b_s1m, b_s1s, b_s1b, b_oi, b_olp, b_ork},
                              &pp, sizeof(pp));
            r.submit_and_wait(enc);

            const auto* oi  = static_cast<const int32_t*>(b_oi.contents);
            const auto* olp = static_cast<const float*>(b_olp.contents);
            const auto* ork = static_cast<const int32_t*>(b_ork.contents);

            // Top-1 MUST be 5024 (rank 1), actual=5002 MUST be at slot 20 with rank 23!
            if (oi[0] != 5024 || ork[0] != 1 || oi[K] != actual || ork[K] != 23) {
                return Status::Err(ErrorCode::BackendError,
                                   "GPU PromptLogprobs rank/top-1 mismatch: top1=" +
                                   std::to_string(oi[0]) + " actual_rank=" + std::to_string(ork[K]));
            }
            // Verify CPU FP64 log-softmax after softcap-30 matches within 1e-4
            double m_ref = -1e30;
            for (uint32_t i = 0; i < V; ++i) m_ref = std::max<double>(m_ref, softcap_30(raw[i]));
            double s_ref = 0.0;
            for (uint32_t i = 0; i < V; ++i) s_ref += std::exp(double(softcap_30(raw[i])) - m_ref);
            double lse_ref = m_ref + std::log(s_ref);
            double lp_actual_ref = double(softcap_30(raw[actual])) - lse_ref;
            if (std::abs(double(olp[K]) - lp_actual_ref) > 1e-4) {
                return Status::Err(ErrorCode::BackendError, "GPU PromptLogprobs logprob value mismatch");
            }
        }

        // --------------------------------------------------------------------
        // Test B: DSpark Layer 1 UNBOUNDED Attention vs Layer 0/2 1024+8 Window
        //         + Top-64 Markov Fold & Pick GPU Kernel Verification
        // --------------------------------------------------------------------
        auto ps_blk_attn = r.pso("dspark_block_attn", &st);       if (!st.ok()) return st;
        auto ps_mk_fold  = r.pso("dspark_markov_fold", &st);      if (!st.ok()) return st;
        auto ps_mk_pick  = r.pso("dspark_markov_pick", &st);      if (!st.ok()) return st;
        auto ps_sm_unused = ps_sm1; (void)ps_sm_unused; (void)ps_sm2;

        // Verify Layer 1 sees token at pos=0 when anchor_pos=1200 (>1024), while Layer 0/2 masks pos=0!
        {
            struct DSparkBlockAttnParamsLocal {
                uint32_t anchor_pos, block_size, kv_cap, is_local, is_ring, pad0, pad1, pad2;
            };
            const uint32_t P = 1200;
            const uint32_t cap_full = 1216;
            const uint32_t cap_loc  = 1056;

            auto b_q    = r.alloc_buf(8 * 24 * 128 * 2);
            auto b_k_l1 = r.alloc_buf(8 * cap_full * 128 * 2);
            auto b_v_l1 = r.alloc_buf(8 * cap_full * 128 * 2);
            auto b_k_l0 = r.alloc_buf(8 * cap_loc * 128 * 2);
            auto b_v_l0 = r.alloc_buf(8 * cap_loc * 128 * 2);
            auto b_o_l1 = r.alloc_buf(8 * 3072 * 2);
            auto b_o_l0 = r.alloc_buf(8 * 3072 * 2);

            auto* q_ptr  = static_cast<uint16_t*>(b_q.contents);
            auto* k1_ptr = static_cast<uint16_t*>(b_k_l1.contents);
            auto* v1_ptr = static_cast<uint16_t*>(b_v_l1.contents);
            auto* k0_ptr = static_cast<uint16_t*>(b_k_l0.contents);
            auto* v0_ptr = static_cast<uint16_t*>(b_v_l0.contents);

            // Token-major [kv_cap, 8, 128] DSpark KV layout (matches kv-ssd-cache 0cb1295!).
            // Test BOTH hk=0 (q head 0) AND hk=2 (q head 6) to verify non-zero KV head stride!
            q_ptr[(0 * 24 + 0) * 128] = f32_to_bf16_rne(10.0f);
            q_ptr[(0 * 24 + 6) * 128] = f32_to_bf16_rne(10.0f);
            for (uint32_t j = 0; j < cap_full; ++j) {
                v1_ptr[(j * 8 + 0) * 128] = f32_to_bf16_rne(1.0f);
                v1_ptr[(j * 8 + 2) * 128] = f32_to_bf16_rne(1.0f);
            }
            for (uint32_t j = 0; j < cap_loc; ++j) {
                v0_ptr[(j * 8 + 0) * 128] = f32_to_bf16_rne(1.0f);
                v0_ptr[(j * 8 + 2) * 128] = f32_to_bf16_rne(1.0f);
            }
            // Plant matching key/value at pos=0 ONLY for L1 (hk=0 and hk=2):
            k1_ptr[(0 * 8 + 0) * 128] = f32_to_bf16_rne(10.0f);
            v1_ptr[(0 * 8 + 0) * 128] = f32_to_bf16_rne(7.0f);
            k1_ptr[(0 * 8 + 2) * 128] = f32_to_bf16_rne(10.0f);
            v1_ptr[(0 * 8 + 2) * 128] = f32_to_bf16_rne(7.0f);
            // For L0 ring (cap=1056, P=1200), active window is [176..1207] -> ring slots [176..1055] U [0..151].
            // Position 175 (ring slot 175) is 1 token OUTSIDE the 1024+8 window -> L0 MUST ignore slot 175!
            k0_ptr[(175 * 8 + 0) * 128] = f32_to_bf16_rne(10.0f);
            v0_ptr[(175 * 8 + 0) * 128] = f32_to_bf16_rne(7.0f);
            k0_ptr[(175 * 8 + 2) * 128] = f32_to_bf16_rne(10.0f);
            v0_ptr[(175 * 8 + 2) * 128] = f32_to_bf16_rne(7.0f);

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];

            DSparkBlockAttnParamsLocal ap_l1{P, 8, cap_full, 0, 0, 0, 0, 0}; // L1 UNBOUNDED!
            r.encode_dispatch(enc, ps_blk_attn, MTLSizeMake(8, 24, 1), MTLSizeMake(128, 1, 1),
                              {b_q, b_k_l1, b_v_l1, b_o_l1}, &ap_l1, sizeof(ap_l1));

            DSparkBlockAttnParamsLocal ap_l0{P, 8, cap_loc, 1, 1, 0, 0, 0};  // L0/L2 1024+8 window!
            r.encode_dispatch(enc, ps_blk_attn, MTLSizeMake(8, 24, 1), MTLSizeMake(128, 1, 1),
                              {b_q, b_k_l0, b_v_l0, b_o_l0}, &ap_l0, sizeof(ap_l0));
            r.submit_and_wait(enc);

            const float out_l1_h0 = bf16_to_f32(static_cast<const uint16_t*>(b_o_l1.contents)[0]);
            const float out_l1_h6 = bf16_to_f32(static_cast<const uint16_t*>(b_o_l1.contents)[6 * 128]);
            const float out_l0_h0 = bf16_to_f32(static_cast<const uint16_t*>(b_o_l0.contents)[0]);
            const float out_l0_h6 = bf16_to_f32(static_cast<const uint16_t*>(b_o_l0.contents)[6 * 128]);
            const double e_hit = std::exp(100.0 / std::sqrt(128.0));
            const double expected_l1 = (e_hit * 7.0 + double(P + 8u - 1u) * 1.0) / (e_hit + double(P + 8u - 1u));
            if (std::abs(double(out_l1_h0) - expected_l1) > 0.04 ||
                std::abs(double(out_l1_h6) - expected_l1) > 0.04) {
                return Status::Err(ErrorCode::BackendError,
                                   "DSpark Layer 1 unbounded attention failed! Expected " +
                                   std::to_string(expected_l1) + ", got h0=" + std::to_string(out_l1_h0) +
                                   " h6=" + std::to_string(out_l1_h6));
            }
            if (std::abs(out_l0_h0 - 1.0f) > 0.02f || std::abs(out_l0_h6 - 1.0f) > 0.02f) {
                return Status::Err(ErrorCode::BackendError,
                                   "DSpark Layer 0/2 1024+8 window failed! Expected 1.0, got h0=" +
                                   std::to_string(out_l0_h0) + " h6=" + std::to_string(out_l0_h6));
            }
        }

        // Verify Top-64 Markov Fold + Pick + EOS stop + cum_cut truncation on GPU
        {
            struct DSparkMarkovFoldParamsLocal { uint32_t step_idx, rank; float softcap; uint32_t pad; };
            struct DSparkMarkovPickParamsLocal {
                uint32_t step_idx, anchor_pos; float cum_cut, step_tau, temperature;
                uint32_t seed_lo, seed_hi; int32_t eos_token_id;
            };
            auto b_cids   = r.alloc_buf(7 * 64 * sizeof(int32_t));
            auto b_cbase  = r.alloc_buf(7 * 64 * sizeof(float));
            auto b_lat    = r.alloc_buf(256 * 2);
            auto b_fw     = r.alloc_buf(1024 * 256 * 2); // small synthetic vocab slice 0..1023
            auto b_fb     = r.alloc_buf(1024 * sizeof(float));
            auto b_fl     = r.alloc_buf(64 * sizeof(float));
            auto b_dids   = r.alloc_buf(7 * sizeof(int32_t));
            auto b_dprobs = r.alloc_buf(7 * sizeof(float));
            auto b_dk     = r.alloc_buf(sizeof(uint32_t));
            auto b_rcum   = r.alloc_buf(sizeof(float));

            auto* cids  = static_cast<int32_t*>(b_cids.contents);
            auto* cbase = static_cast<float*>(b_cbase.contents);
            auto* lat   = static_cast<uint16_t*>(b_lat.contents);
            auto* fw    = static_cast<uint16_t*>(b_fw.contents);
            auto* fb    = static_cast<float*>(b_fb.contents);

            for (uint32_t i = 0; i < 64; ++i) {
                cids[i]  = static_cast<int32_t>(100 + i);
                cbase[i] = 0.0f;
            }
            // Give candidate 7 (vid = 107) a strong Markov fold boost (+20 via lat[0]*fw[107,0] + fb[107])
            lat[0] = f32_to_bf16_rne(2.0f);
            fw[107 * 256 + 0] = f32_to_bf16_rne(5.0f); // dot = 10.0
            fb[107] = 10.0f;                            // b_j = 20.0 -> softcap(20) = 30*tanh(20/30) = 17.508

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];
            DSparkMarkovFoldParamsLocal fp{0, 256, kFinalLogitSoftcap, 0};
            r.encode_dispatch(enc, ps_mk_fold, MTLSizeMake(64, 1, 1), MTLSizeMake(32, 1, 1),
                              {b_cids, b_cbase, b_lat, b_fw, b_fb, b_fl}, &fp, sizeof(fp));
            DSparkMarkovPickParamsLocal pp{0, 10, 0.50f, 0.0f, 0.0f, 0, 0, kTokEos};
            r.encode_dispatch(enc, ps_mk_pick, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_cids, b_fl, b_dids, b_dprobs, b_dk, b_rcum}, &pp, sizeof(pp));
            r.submit_and_wait(enc);

            const int32_t picked = static_cast<const int32_t*>(b_dids.contents)[0];
            const float   prob   = static_cast<const float*>(b_dprobs.contents)[0];
            const uint32_t dk    = static_cast<const uint32_t*>(b_dk.contents)[0];
            if (picked != 107 || dk != 1 || prob < 0.99f) {
                return Status::Err(ErrorCode::BackendError,
                                   "GPU Top-64 Markov fold/pick mismatch: picked=" + std::to_string(picked) +
                                   " dk=" + std::to_string(dk) + " prob=" + std::to_string(prob));
            }

            // Also verify T=1.0 Philox4x32-10 Gumbel coupling between dspark_markov_pick and sampler_ref::philox_gumbel(vid, anchor_pos+step_idx, 0, seed)!
            const uint32_t anchor_pos = 10;
            const uint64_t seed = 0xDEADBEEF12345678ULL;
            auto* fl_ptr = static_cast<float*>(b_fl.contents);
            for (uint32_t j = 0; j < 64; ++j) fl_ptr[j] = 1.0f; // All 64 equal -> Gumbel noise decides!
            int32_t expected_vid = 0;
            float best_g = -INFINITY;
            for (uint32_t j = 0; j < 64; ++j) {
                const int32_t vid = cids[j];
                const float g = 1.0f + philox_gumbel(static_cast<uint32_t>(vid), anchor_pos + 0u, 0u, seed);
                if (g > best_g || (g == best_g && vid < expected_vid)) {
                    best_g = g;
                    expected_vid = vid;
                }
            }
            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            enc = [r.cb4 computeCommandEncoder];
            DSparkMarkovPickParamsLocal pp_t1{0, anchor_pos, 0.0f, 0.0f, 1.0f,
                                              static_cast<uint32_t>(seed & 0xFFFFFFFFULL),
                                              static_cast<uint32_t>(seed >> 32), kTokEos};
            r.encode_dispatch(enc, ps_mk_pick, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_cids, b_fl, b_dids, b_dprobs, b_dk, b_rcum}, &pp_t1, sizeof(pp_t1));
            r.submit_and_wait(enc);
            const int32_t picked_t1 = static_cast<const int32_t*>(b_dids.contents)[0];
            if (picked_t1 != expected_vid) {
                return Status::Err(ErrorCode::BackendError,
                                   "DSpark T=1.0 Philox Gumbel coupling mismatch: expected " +
                                   std::to_string(expected_vid) + " got " + std::to_string(picked_t1));
            }
        }

        // --------------------------------------------------------------------
        // Test C: DSpark Multi-Tier GEMV (BF16, FP8_PerRow, NVFP4 g16 exact ULP)
        //         + NeoX RoPE (theta=1e6) + Adversarial GPU Top-64 + Sampler Mode B Prob Reject + top_k/top_p
        // --------------------------------------------------------------------
        auto ps_gemv_bf16  = r.pso("dspark_gemv_bf16", &st);             if (!st.ok()) return st;
        auto ps_gemv_fp8   = r.pso("dspark_gemv_fp8", &st);              if (!st.ok()) return st;
        auto ps_gemv_nvfp4 = r.pso("dspark_gemv_nvfp4", &st);            if (!st.ok()) return st;
        auto ps_ctx_rope   = r.pso("dspark_ctx_kv_norm_rope_write", &st);if (!st.ok()) return st;
        auto ps_top64_s1   = r.pso("dspark_base_top64_stage1", &st);     if (!st.ok()) return st;
        auto ps_top64_s2   = r.pso("dspark_base_top64_stage2", &st);     if (!st.ok()) return st;
        auto ps_filter     = r.pso("dynamo_samp_filter_logits", &st);    if (!st.ok()) return st;

        // C1. DSpark BF16 / FP8_PerRow / NVFP4 g16 GEMV exactness across M=3, N=8, K=128
        {
            struct GemvParamsLocal {
                uint32_t M, N, K, out_f32, add_residual, amax_stride;
                float outer_denom; uint32_t pad;
            };
            const uint32_t M = 3, N = 8, K = 128;
            auto b_x    = r.alloc_buf(M * K * 2);
            auto b_wbf  = r.alloc_buf(N * K * 2);
            auto b_wfp8 = r.alloc_buf(N * K);
            auto b_sfp8 = r.alloc_buf(N * sizeof(float));
            auto b_wfp4 = r.alloc_buf(N * (K / 2));
            auto b_sfp4 = r.alloc_buf(N * (K / 16));
            auto b_amax = r.alloc_buf(N * sizeof(float));
            auto b_obf  = r.alloc_buf(M * N * sizeof(float));
            auto b_ofp8 = r.alloc_buf(M * N * sizeof(float));
            auto b_ofp4 = r.alloc_buf(M * N * sizeof(float));

            auto* xptr = static_cast<uint16_t*>(b_x.contents);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < K; ++k) {
                    xptr[m * K + k] = f32_to_bf16_rne(0.25f * float((m + 1) * ((k % 5) - 2)));
                }
            }
            // BF16 weights = 1.5, FP8 byte 0x38 (=1.0 in E4M3FN) * scale 1.5 = 1.5,
            // NVFP4 nibble 0x3 (=1.5 in E2M1) * E4M3 scale 0x38 (=1.0) * amax=2688.0/2688.0 = 1.5!
            // All three tiers MUST produce IDENTICAL output matrix!
            auto* wbf = static_cast<uint16_t*>(b_wbf.contents);
            auto* wf8 = static_cast<uint8_t*>(b_wfp8.contents);
            auto* sf8 = static_cast<float*>(b_sfp8.contents);
            auto* wf4 = static_cast<uint8_t*>(b_wfp4.contents);
            auto* sf4 = static_cast<uint8_t*>(b_sfp4.contents);
            auto* am  = static_cast<float*>(b_amax.contents);
            for (uint32_t n = 0; n < N; ++n) {
                sf8[n] = 1.5f;
                am[n]  = 2688.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    wbf[n * K + k] = f32_to_bf16_rne(1.5f);
                    wf8[n * K + k] = 0x38u; // E4M3FN 1.0 (e=7, m=0 -> (7<<3)=0x38)
                }
                for (uint32_t k = 0; k < K / 2; ++k) wf4[n * (K / 2) + k] = 0x33u; // two E2M1 +1.5 nibbles
                for (uint32_t g = 0; g < K / 16; ++g) sf4[n * (K / 16) + g] = 0x38u; // E4M3FN 1.0
            }

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];
            GemvParamsLocal gp{M, N, K, 1, 0, 1, 2688.0f, 0};
            r.encode_dispatch(enc, ps_gemv_bf16, MTLSizeMake(ceil_div(N, 4u), 1, 1), MTLSizeMake(128, 1, 1),
                              {b_x, b_wbf, nil, b_obf}, &gp, sizeof(gp));
            r.encode_dispatch(enc, ps_gemv_fp8, MTLSizeMake(ceil_div(N, 4u), 1, 1), MTLSizeMake(128, 1, 1),
                              {b_x, b_wfp8, b_sfp8, nil, b_ofp8}, &gp, sizeof(gp));
            r.encode_dispatch(enc, ps_gemv_nvfp4, MTLSizeMake(ceil_div(N, 4u), 1, 1), MTLSizeMake(128, 1, 1),
                              {b_x, b_wfp4, b_sfp4, b_amax, nil, b_ofp4}, &gp, sizeof(gp));
            r.submit_and_wait(enc);

            const auto* obf = static_cast<const float*>(b_obf.contents);
            const auto* of8 = static_cast<const float*>(b_ofp8.contents);
            const auto* of4 = static_cast<const float*>(b_ofp4.contents);
            for (uint32_t i = 0; i < M * N; ++i) {
                if (std::abs(obf[i] - of8[i]) > 1e-4f || std::abs(obf[i] - of4[i]) > 1e-4f) {
                    return Status::Err(ErrorCode::BackendError,
                                       "DSpark BF16/FP8/NVFP4 GEMV parity mismatch at idx " + std::to_string(i));
                }
            }
        }

        // C2. NeoX Half-Split RoPE (theta=1e6) exactness check against FP64 CPU reference
        {
            struct CtxRopeParamsLocal {
                uint32_t num_commit, pos0, kv_cap, is_ring;
                float rope_theta, eps; uint32_t pad0, pad1;
            };
            const uint32_t pos = 37;
            auto b_raw = r.alloc_buf(2048 * 2);
            auto b_kn  = r.alloc_buf(128 * 2);
            auto b_kvk = r.alloc_buf(8 * 64 * 128 * 2);
            auto b_kvv = r.alloc_buf(8 * 64 * 128 * 2);

            auto* raw = static_cast<uint16_t*>(b_raw.contents);
            auto* kn  = static_cast<uint16_t*>(b_kn.contents);
            for (uint32_t d = 0; d < 128; ++d) {
                raw[d] = f32_to_bf16_rne(d < 64 ? 1.0f : 0.0f); // k head 0
                raw[1024 + d] = f32_to_bf16_rne(float(d) * 0.125f); // v head 0 (no norm, no RoPE!)
                kn[d] = f32_to_bf16_rne(1.0f);
            }

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];
            CtxRopeParamsLocal rp{1, pos, 64, 0, kDsparkRopeTheta, kRmsNormEps, 0, 0};
            r.encode_dispatch(enc, ps_ctx_rope, MTLSizeMake(1, 8, 1), MTLSizeMake(32, 1, 1),
                              {b_raw, b_kn, b_kvk, b_kvv}, &rp, sizeof(rp));
            r.submit_and_wait(enc);

            // Token-major [kv_cap, 8, 128] layout -> pos * 8 * 128 + hk * 128
            const auto* ok = static_cast<const uint16_t*>(b_kvk.contents) + (pos * 8u + 0u) * 128u;
            const auto* ov = static_cast<const uint16_t*>(b_kvv.contents) + (pos * 8u + 0u) * 128u;
            // For d=0: k_normed = sqrt(2), ang = 37 * 1.0 -> y[0] = sqrt(2)*cos(37), y[64] = sqrt(2)*sin(37)
            const float kn_bf = bf16_to_f32(f32_to_bf16_rne(std::sqrt(2.0f)));
            const float exp_y0  = kn_bf * std::cos(float(pos));
            const float exp_y64 = kn_bf * std::sin(float(pos));
            if (std::abs(bf16_to_f32(ok[0]) - exp_y0) > 2e-2f ||
                std::abs(bf16_to_f32(ok[64]) - exp_y64) > 2e-2f ||
                std::abs(bf16_to_f32(ov[7]) - 0.875f) > 1e-4f) {
                return Status::Err(ErrorCode::BackendError, "DSpark NeoX RoPE / raw-V write mismatch");
            }
        }

        // C3. Adversarial GPU Top-64 (all top-64 values concentrated at indices 0..63 in chunk 0)
        {
            struct Top64ParamsLocal { uint32_t vocab_size, max_k, num_chunks, pad; };
            const uint32_t V = kVocabSizeReal;
            auto b_bl   = r.alloc_buf(V * sizeof(float));
            auto b_s1i  = r.alloc_buf(64 * 64 * sizeof(int32_t));
            auto b_s1v  = r.alloc_buf(64 * 64 * sizeof(float));
            auto b_cids = r.alloc_buf(64 * sizeof(int32_t));
            auto b_cval = r.alloc_buf(64 * sizeof(float));

            auto* bl = static_cast<float*>(b_bl.contents);
            for (uint32_t i = 0; i < V; ++i) bl[i] = -5.0f;
            for (uint32_t j = 0; j < 64; ++j) bl[j] = 10.0f + float(j); // Highest is 63, ..., 0

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];
            Top64ParamsLocal tp{V, 1, 64, 0};
            r.encode_dispatch(enc, ps_top64_s1, MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_bl, b_s1i, b_s1v}, &tp, sizeof(tp));
            r.encode_dispatch(enc, ps_top64_s2, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_s1i, b_s1v, b_cids, b_cval}, &tp, sizeof(tp));
            r.submit_and_wait(enc);

            const auto* cids = static_cast<const int32_t*>(b_cids.contents);
            for (uint32_t j = 0; j < 64; ++j) {
                if (cids[j] != static_cast<int32_t>(63 - j)) {
                    return Status::Err(ErrorCode::BackendError,
                                       "Adversarial GPU Top-64 mismatch at rank " + std::to_string(j));
                }
            }
        }

        // C4. Sampler top_k=3 + Mode B Probabilistic Rejection Sampling (force reject -> parallel residual draw!)
        {
            const uint32_t V = kVocabSizeReal;
            const uint32_t R = 2;
            auto b_raw   = r.alloc_buf(R * V * sizeof(float));
            auto b_work  = r.alloc_buf(R * V * sizeof(float));
            auto b_pm    = r.alloc_buf(R * 64 * sizeof(float));
            auto b_ps    = r.alloc_buf(R * 64 * sizeof(float));
            auto b_rm    = r.alloc_buf(R * sizeof(float));
            auto b_rs    = r.alloc_buf(R * sizeof(float));
            auto b_pv    = r.alloc_buf(R * 64 * sizeof(float));
            auto b_pi    = r.alloc_buf(R * 64 * sizeof(int32_t));
            auto b_sid   = r.alloc_buf(R * sizeof(int32_t));
            auto b_did   = r.alloc_buf(sizeof(int32_t));
            auto b_dpr   = r.alloc_buf(sizeof(float));
            auto b_slot  = r.alloc_buf(sizeof(TokenFeedbackSlot));

            auto* raw = static_cast<float*>(b_raw.contents);
            for (uint32_t i = 0; i < R * V; ++i) raw[i] = -30.0f;
            // Row 0: top-3 tokens are {10, 11, 12}; draft proposes token 99 (p_99 ~ 0) with q=0.9 -> MUST reject & resample from {10,11,12}!
            raw[10] = 5.0f; raw[11] = 5.0f; raw[12] = 5.0f; raw[13] = 5.0f; // tie at 5.0 -> top_k=3 keeps {10,11,12}, masks 13!
            static_cast<int32_t*>(b_did.contents)[0] = 99;
            static_cast<float*>(b_dpr.contents)[0]   = 0.9f;

            [r.cb4 beginCommandBufferWithAllocator:r.alloc];
            id<MTL4ComputeCommandEncoder> enc = [r.cb4 computeCommandEncoder];
            SamplerPrepParams pp{R, V, kFinalLogitSoftcap, 0, 0, kTokEos, 0, 0};
            r.encode_dispatch(enc, ps_prep, MTLSizeMake(ceil_div(V, 256u), R, 1), MTLSizeMake(256, 1, 1),
                              {b_raw, nil, b_work}, &pp, sizeof(pp));
            SamplerStatsParams sp{R, V, 64, 1.0f};
            r.encode_dispatch(enc, ps_sm1, MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_pm, b_ps}, &sp, sizeof(sp));
            r.encode_dispatch(enc, ps_sm2, MTLSizeMake(R, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_pm, b_ps, b_rm, b_rs}, &sp, sizeof(sp));
            SamplerFilterParams fp{R, V, 1.0f, 0.0f, 1.0f, 3, 0, 0}; // top_k = 3
            r.encode_dispatch(enc, ps_filter, MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_rm, b_rs}, &fp, sizeof(fp));
            r.encode_dispatch(enc, ps_sm1, MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_pm, b_ps}, &sp, sizeof(sp));
            r.encode_dispatch(enc, ps_sm2, MTLSizeMake(R, 1, 1), MTLSizeMake(64, 1, 1),
                              {b_pm, b_ps, b_rm, b_rs}, &sp, sizeof(sp));
            SamplerPickParams kp{R, V, 64, 50, 1.0f, 1, 777, 0, 0, 0, -1, 0.0f, 0u, kTokEos, 0u, 0u};
            r.encode_dispatch(enc, ps_pick1, MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_pv, b_pi}, &kp, sizeof(kp));
            r.encode_dispatch(enc, ps_pick2, MTLSizeMake(R, 1, 1), MTLSizeMake(1, 1, 1),
                              {b_pv, b_pi, b_sid}, &kp, sizeof(kp));
            SamplerVerifyParams vp{R, V, 50, 1.0f, 1, 1, 777, 0, 0, kTokEos, 0, 0}; // Mode B prob reject!
            r.encode_dispatch(enc, ps_verify, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
                              {b_work, b_rm, b_rs, b_sid, b_did, b_dpr, b_slot}, &vp, sizeof(vp));
            r.submit_and_wait(enc);

            const auto* slot = static_cast<const TokenFeedbackSlot*>(b_slot.contents);
            if (slot->num_emitted != 1 || slot->token_ids[0] < 10 || slot->token_ids[0] > 12) {
                return Status::Err(ErrorCode::BackendError,
                                   "GPU Mode B Prob Reject + top_k=3 failed: emitted=" +
                                   std::to_string(slot->num_emitted) + " tok=" + std::to_string(slot->token_ids[0]));
            }
        }

        return Status::Ok();
    }
}

} // namespace sampler_ref

} // namespace dynamo::inkling2

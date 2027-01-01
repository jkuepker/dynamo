// src/models/nemochonk/kernels/nc_kernels.mm — NemoChonk Metal 4 / NAX kernel pipeline cache & dispatchers.

#include "nc_kernels.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>

namespace dynamo::nemochonk {
namespace {

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

} // namespace

uint32_t nc_build_early_reject_seeds(std::span<const int32_t> draft_ids,
                                     int32_t anchor,
                                     std::span<const int32_t> hint_ids,
                                     std::span<const int32_t> stop_ids,
                                     uint32_t vocab_size,
                                     std::span<int32_t> out_seeds) noexcept {
    if (vocab_size == 0u || out_seeds.empty()) return 0u;
    const uint32_t cap = std::min<uint32_t>({static_cast<uint32_t>(out_seeds.size()),
                                             kMaxLmEarlyRejectSeeds, vocab_size});
    uint32_t cnt = 0u;
    auto push_tok = [&](int32_t tok) noexcept {
        if (cnt >= cap || tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) return;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (out_seeds[i] == tok) return;
        }
        out_seeds[cnt++] = tok;
    };

    // 1. Draft candidates MUST come first so every d_m is evaluated.
    for (int32_t d : draft_ids) push_tok(d);
    // 2. Anchor + recent context / output hints (newest-first supplied by caller).
    push_tok(anchor);
    for (int32_t h : hint_ids) push_tok(h);
    // 3. Stop / EOS / Tekken control tokens.
    for (int32_t s : stop_ids) push_tok(s);
    static constexpr int32_t kTekkenControlAndHighFreq[] = {
        1, 2, 3, 4, 9, 14, 15, 16,
        // Tekken v15 byte-level whitespace / punctuation / digits (offset 1000) + top BPE merges (1256..)
        1010, 1032, 1046, 1044, 1058, 1059, 1034, 1039, 1040, 1041, 1123, 1125, 1091, 1093, 1045, 1095,
        1047, 1061, 1048, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057,
        1256, 1257, 1258, 1259, 1260, 1261, 1262, 1263, 1264, 1265, 1266, 1267, 1268, 1269, 1270, 1271,
        1272, 1273, 1274, 1275, 1276, 1277, 1278, 1279
    };
    for (int32_t c : kTekkenControlAndHighFreq) push_tok(c);
    // 4. Fill remaining capacity deterministically with low vocab ranks [0..cap).
    for (uint32_t v = 0u; cnt < cap && v < vocab_size; ++v) {
        push_tok(static_cast<int32_t>(v));
    }
    return cnt;
}

uint32_t nc_eval_early_reject_rows(const float* seed_logits,
                                   std::span<const int32_t> seed_ids,
                                   std::span<const int32_t> draft_ids,
                                   uint32_t total_rows) noexcept {
    const uint32_t K = static_cast<uint32_t>(draft_ids.size());
    const uint32_t S = static_cast<uint32_t>(seed_ids.size());
    if (seed_logits == nullptr || K == 0u || S == 0u || total_rows <= 1u) {
        return total_rows;
    }
    const uint32_t max_m = std::min(K, total_rows - 1u);
    for (uint32_t m = 0u; m < max_m; ++m) {
        const int32_t d_m = draft_ids[m];
        int32_t d_idx = -1;
        for (uint32_t s = 0u; s < S; ++s) {
            if (seed_ids[s] == d_m) {
                d_idx = static_cast<int32_t>(s);
                break;
            }
        }
        if (d_idx < 0) {
            // Draft token was outside seed_ids; cannot certify rows >= m without full vocab.
            return total_rows;
        }
        const float* row_lg  = seed_logits + static_cast<size_t>(m) * S;
        const float  score_d = row_lg[d_idx];
        for (uint32_t s = 0u; s < S; ++s) {
            const int32_t cid = seed_ids[s];
            if (cid != d_m && nc_logit_beats(row_lg[s], cid, score_d, d_m)) {
                return m + 1u;
            }
        }
    }
    return total_rows;
}

Status load_nemochonk_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path) {
    std::string path;
    Status st = resolve_metallib_path(cfg, kNcMetallibName, &path);
    if (!st.ok()) return st;
    st = dev.load_metallib(path);
    if (!st.ok()) return st;
    if (out_path != nullptr) *out_path = path;
    return Status::Ok();
}

Status NcKernels::init(MetalDevice& dev, const EngineConfig& cfg) {
    ready_ = false;
    Status st = load_nemochonk_metallib(dev, cfg, &metallib_path_);
    if (!st.ok()) return st;

    st = dev.alloc_shared(256u, 128u, &dummy_);
    if (!st.ok()) return st;

    for (size_t i = 0; i < kNcKernelNames.size(); ++i) {
        st = dev.get_pipeline(kNcKernelNames[i], &pipes_[i]);
        if (!st.ok()) {
            return Status::Err(st.code, std::string("NcKernels::init: failed to resolve ") + kNcKernelNames[i] +
                                            " from " + metallib_path_ + ": " + st.message);
        }
    }
    const NcW7Flags f = NcW7Flags::from_env();
    w9_fp8_r4_        = f.w9_fp8_r4;
    w9_gdp_nax_reuse_ = f.w9_gdp_nax_reuse;
    w9_moe_nax64_     = f.w9_moe_nax64;
    w10_moe_s2_bn128_ = f.w10_moe_s2_bn128;
    w10_moe_s1_bn128_ = f.w10_moe_s1_bn128;
    w10_bf16_reuse_   = f.w10_bf16_reuse;
    r1_moe_wreuse_    = f.r1_moe_wreuse;
    r2_moe_mloop_     = f.r2_moe_mloop;
    {
        const char* v = std::getenv("DYNAMO_NO_NC_C2R2_MQA4");  // strict: only "1" rolls back
        dsa_mqa4_ = !(v != nullptr && v[0] == '1' && v[1] == '\0');
    }
    ready_ = true;
    return Status::Ok();
}

void NcKernels::embed_gather(MetalCommandStream& st, BufferView tok_ids, BufferView embed, BufferView out,
                             uint32_t num_tokens, uint32_t dim, uint32_t vocab_size) const {
    if (num_tokens == 0) return;
    const BufferView bufs[3] = {tok_ids, embed, out};
    NcEmbedParams p{num_tokens, dim, vocab_size, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::EmbedGather), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
}

void NcKernels::wide_init(MetalCommandStream& st, BufferView embed, BufferView streams,
                          uint32_t num_tokens, uint32_t num_streams, uint32_t dim) const {
    if (num_tokens == 0) return;
    const BufferView bufs[2] = {embed, streams};
    NcWideParams p{num_tokens, num_streams, dim, 0u, 0.0f, 0.0f, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::WideInit), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 2u, &p, sizeof(p));
}

void NcKernels::wide_read_rmsnorm(MetalCommandStream& st, BufferView streams, BufferView read_logit, BufferView norm_w,
                                  BufferView out, uint32_t num_tokens, uint32_t num_streams, uint32_t dim,
                                  float eps) const {
    if (num_tokens == 0) return;
    const BufferView bufs[4] = {streams, read_logit, norm_w, out};
    NcWideParams p{num_tokens, num_streams, dim, 0u, eps, 0.0f, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::WideReadRmsNorm), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::wide_write(MetalCommandStream& st, BufferView streams, BufferView update, BufferView extra,
                           BufferView write_logit, BufferView retention_logit, float max_forget,
                           uint32_t num_tokens, uint32_t num_streams, uint32_t dim) const {
    if (num_tokens == 0) return;
    const bool has_extra = extra.valid();
    const BufferView bufs[5] = {streams, update, has_extra ? extra : dummy_.view(), write_logit, retention_logit};
    NcWideParams p{num_tokens, num_streams, dim, has_extra ? 1u : 0u, 0.0f, max_forget, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::WideWrite), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 5u, &p, sizeof(p));
}

void NcKernels::rmsnorm_bf16(MetalCommandStream& st, BufferView x, BufferView w, BufferView out,
                             uint32_t num_tokens, uint32_t dim, float eps) const {
    if (num_tokens == 0) return;
    const BufferView bufs[3] = {x, w, out};
    NcNormParams p{num_tokens, dim, eps, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::RmsNormBf16), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
}

void NcKernels::layernorm_bf16(MetalCommandStream& st, BufferView x, BufferView w, BufferView b, BufferView out,
                               uint32_t num_tokens, uint32_t dim, float eps) const {
    if (num_tokens == 0) return;
    const BufferView bufs[4] = {x, w, b, out};
    NcNormParams p{num_tokens, dim, eps, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::LayerNormBf16), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::pack_qkv_bf16(MetalCommandStream& st, BufferView q, BufferView k, BufferView v, BufferView out,
                              uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim) const {
    if (num_tokens == 0) return;
    const BufferView bufs[4] = {q, k, v, out};
    NcPackQkvParams p{num_tokens, q_dim, k_dim, v_dim};
    st.dispatch_threadgroups(pipe(NcKernel::PackQkvBf16), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::gdp_conv1d_silu_split(MetalCommandStream& st, BufferView in_qkv, BufferView w_q, BufferView w_k,
                                      BufferView w_v, BufferView out_q, BufferView out_k, BufferView out_v,
                                      BufferView conv_state, uint32_t state_stride_elems,
                                      BufferView cu_seqlens, BufferView seq_state_in, BufferView tok_state_out,
                                      uint32_t num_tokens, uint32_t num_seqs,
                                      uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t conv_k) const {
    if (num_tokens == 0 || num_seqs == 0) return;
    const uint32_t C = q_dim + k_dim + v_dim;
    const BufferView bufs[11] = {in_qkv, w_q, w_k, w_v, out_q, out_k, out_v, conv_state,
                                 cu_seqlens, seq_state_in, tok_state_out};
    NcGdpConvParams p{num_tokens, num_seqs, q_dim, k_dim, v_dim, conv_k, state_stride_elems, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::GdpConv1dSiluSplit), ceil_div(C, 256u), num_seqs, 1u,
                             256u, 1u, 1u, bufs, 11u, &p, sizeof(p));
}

void NcKernels::gdp_householder_step(MetalCommandStream& st, BufferView q, BufferView k, BufferView v,
                                     BufferView decay, BufferView beta, BufferView a_log, BufferView dt_bias,
                                     BufferView ssm_state, uint32_t state_stride_floats,
                                     BufferView cu_seqlens, BufferView seq_state_in, BufferView tok_state_out,
                                     BufferView out, uint32_t num_tokens, uint32_t num_seqs,
                                     uint32_t num_heads, uint32_t num_householder, float l2_eps) const {
    if (num_tokens == 0 || num_seqs == 0) return;
    const BufferView bufs[12] = {q, k, v, decay, beta, a_log, dt_bias, ssm_state,
                                 cu_seqlens, seq_state_in, tok_state_out, out};
    NcGdpStepParams p{num_tokens, num_seqs, num_heads, num_householder, state_stride_floats, l2_eps, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::GdpHouseholderStep), 8u, num_heads, num_seqs,
                             32u, 1u, 1u, bufs, 12u, &p, sizeof(p));
}

void NcKernels::gdp_householder_step_tape(MetalCommandStream& st, BufferView q, BufferView k, BufferView v,
                                          BufferView decay, BufferView beta, BufferView a_log, BufferView dt_bias,
                                          BufferView ssm_state, uint32_t state_stride_floats,
                                          BufferView cu_seqlens, BufferView seq_state_in, BufferView tok_state_out,
                                          BufferView out, BufferView tape, BufferView seq_replay, uint32_t tape_stride,
                                          uint32_t num_tokens, uint32_t num_seqs,
                                          uint32_t num_heads, uint32_t num_householder, float l2_eps) const {
    if (num_tokens == 0 || num_seqs == 0) return;
    const BufferView bufs[14] = {q, k, v, decay, beta, a_log, dt_bias, ssm_state, cu_seqlens, seq_state_in,
                                 tok_state_out, out, tape, seq_replay};
    NcGdpStepParams p{num_tokens, num_seqs, num_heads, num_householder, state_stride_floats, l2_eps, tape_stride, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::GdpHouseholderStepTape), 8u, num_heads, num_seqs,
                             32u, 1u, 1u, bufs, 14u, &p, sizeof(p));
}

void NcKernels::gdp_wy_prefill(MetalCommandStream& st, BufferView q, BufferView k, BufferView v,
                               BufferView decay, BufferView beta, BufferView a_log, BufferView dt_bias,
                               BufferView ssm_state, uint32_t state_stride_floats, BufferView chunks, BufferView seqs,
                               BufferView workspace, BufferView out, uint32_t num_chunks, uint32_t num_seqs,
                               uint32_t num_heads, float l2_eps,
                               uint32_t ckpt_chunk, int32_t ckpt_rec, uint32_t ckpt_seq) const {
    if (num_chunks == 0 || num_seqs == 0) return;
    const NcGdpWyParams p{num_chunks, num_seqs, num_heads, state_stride_floats, l2_eps,
                          ckpt_chunk, ckpt_rec, ckpt_seq};
    const BufferView prep_bufs[8] = {q, k, decay, beta, a_log, dt_bias, chunks, workspace};
    st.dispatch_threadgroups(pipe(NcKernel::GdpWyPrepNax), num_chunks, num_heads, 1u,
                             128u, 1u, 1u, prep_bufs, 8u, &p, sizeof(p));
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    const BufferView scan_bufs[8] = {q, k, v, workspace, ssm_state, chunks, seqs, out};
    st.dispatch_threadgroups(pipe(NcKernel::GdpWyScanNax), 4u, num_heads, num_seqs,
                             128u, 1u, 1u, scan_bufs, 8u, &p, sizeof(p));
}

void NcKernels::gdp_tape_write(MetalCommandStream& st, BufferView k, BufferView v, BufferView decay, BufferView beta,
                               BufferView tape, BufferView tok_tape, uint32_t tape_stride,
                               uint32_t num_tokens, uint32_t num_heads, uint32_t num_householder) const {
    if (num_tokens == 0) return;
    const BufferView bufs[6] = {k, v, decay, beta, tape, tok_tape};
    NcGdpStepParams p{num_tokens, 0u, num_heads, num_householder, 0u, 0.0f, tape_stride, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::GdpTapeWrite), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 6u, &p, sizeof(p));
}

void NcKernels::draft_head_quantize(MetalCommandStream& st, BufferView w, BufferView blocks, BufferView scales,
                                    uint32_t n, uint32_t k) const {
    const BufferView bufs[3] = {w, blocks, scales};
    NcGemvParams p{n, k, 0u, k, n, 0u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::DraftHeadQuantize), n, 1u, 1u, 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
}

void NcKernels::draft_head_quantize_fp8(MetalCommandStream& st, BufferView w_fp8, BufferView row_scale,
                                        BufferView blocks, BufferView scales, uint32_t n, uint32_t k) const {
    const BufferView bufs[4] = {w_fp8, row_scale, blocks, scales};
    NcGemvParams p{n, k, 0u, k, n, 0u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::DraftHeadQuantizeFp8), n, 1u, 1u, 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::draft_head_gemv(MetalCommandStream& st, BufferView x, BufferView blocks, BufferView scales,
                                BufferView y, uint32_t rows, uint32_t n, uint32_t k) const {
    if (rows == 0) return;
    const BufferView bufs[4] = {x, blocks, scales, y};
    NcGemvParams p{n, k, rows, k, n, 1u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::DraftHeadGemv), ceil_div(n, 32u), rows, 1u,
                             256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::gdp_gated_rmsnorm(MetalCommandStream& st, BufferView x, BufferView gate, BufferView weight,
                                  BufferView out, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                                  bool per_channel, float eps) const {
    if (num_tokens == 0) return;
    const BufferView bufs[4] = {x, gate, weight, out};
    NcGdpGateNormParams p{num_tokens, num_heads, head_dim, per_channel ? 1u : 0u, eps, 0u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::GdpGatedRmsNorm), num_heads, num_tokens, 1u,
                             32u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::bf16_linear(MetalCommandStream& st, BufferView x, BufferView w, BufferView y,
                            uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                            bool strict_rows_exact, bool use_nax,
                            uint32_t x_stride, uint32_t y_stride) const {
    if (rows == 0 || n == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const uint32_t ys = (y_stride != 0u) ? y_stride : n;
    const BufferView bufs[3] = {x, w, y};
    NcGemvParams p{n, k, rows, xs, ys, out_f32 ? 1u : 0u, 0u, 0u};

    const bool can_nax = !strict_rows_exact && use_nax && nc_prefill_nax_enabled() &&
                         rows > kExactMaxRows && (k % 8u == 0u) && (xs % 8u == 0u);
    if (can_nax) {
        if (w10_bf16_reuse_ && rows >= 128u && (k % 64u == 0u)) {
            st.dispatch_threadgroups(pipe(NcKernel::Bf16GemmNaxReuse128x64), ceil_div(n, 64u), ceil_div(rows, 128u), 1u,
                                     128u, 1u, 1u, bufs, 3u, &p, sizeof(p));
        } else if (rows >= 32u) {
            st.dispatch_threadgroups(pipe(NcKernel::Bf16GemmNax64x64), ceil_div(n, 64u), ceil_div(rows, 64u), 1u,
                                     128u, 1u, 1u, bufs, 3u, &p, sizeof(p));
        } else {
            st.dispatch_threadgroups(pipe(NcKernel::Bf16GemmNax16x64), ceil_div(n, 64u), ceil_div(rows, 16u), 1u,
                                     128u, 1u, 1u, bufs, 3u, &p, sizeof(p));
        }
        return;
    }

    if (rows == 1u) {
        st.dispatch_threadgroups(pipe(NcKernel::Bf16GemvR1), ceil_div(n, 32u), 1u, 1u,
                                 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
    } else {
        st.dispatch_threadgroups(pipe(NcKernel::Bf16GemvR4), ceil_div(n, 16u), ceil_div(rows, 4u), 1u,
                                 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
    }
}

void NcKernels::bf16_linear_relu2_sparse(MetalCommandStream& st, BufferView x, BufferView w, BufferView y,
                                         uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                                         bool strict_rows_exact, bool use_nax,
                                         uint32_t x_stride, uint32_t y_stride,
                                         int sparse_override) const {
    if (rows == 0 || n == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const uint32_t ys = (y_stride != 0u) ? y_stride : n;
    const bool can_nax = !strict_rows_exact && use_nax && nc_prefill_nax_enabled() &&
                         rows > kExactMaxRows && (k % 8u == 0u) && (xs % 8u == 0u);
    const bool want_sparse = (sparse_override >= 0) ? (sparse_override != 0) : nc_sparse_w2_enabled();
    if (can_nax || !want_sparse || (xs % 8u != 0u) || (k % 8u != 0u)) {
        bf16_linear(st, x, w, y, rows, n, k, out_f32, strict_rows_exact, use_nax, x_stride, y_stride);
        return;
    }

    const BufferView bufs[3] = {x, w, y};
    NcGemvParams p{n, k, rows, xs, ys, out_f32 ? 1u : 0u, 0u, 0u};
    if (rows == 1u) {
        st.dispatch_threadgroups(pipe(NcKernel::Bf16GemvSparseR1), ceil_div(n, 32u), 1u, 1u,
                                 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
    } else {
        st.dispatch_threadgroups(pipe(NcKernel::Bf16GemvSparseR4), ceil_div(n, 16u), ceil_div(rows, 4u), 1u,
                                 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
    }
}

void NcKernels::lm_head_seed_dots(MetalCommandStream& st, BufferView x, BufferView w,
                                  BufferView seed_ids, BufferView out_seed_logits,
                                  uint32_t rows, uint32_t vocab_size, uint32_t k, uint32_t num_seeds,
                                  uint32_t x_stride) const {
    if (rows == 0 || num_seeds == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const BufferView bufs[4] = {x, w, seed_ids, out_seed_logits};
    NcLmSeedParams p{vocab_size, k, rows, xs, num_seeds, 0u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::LmHeadSeedDots), num_seeds, 1u, 1u,
                             32u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::fp8_linear(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale, BufferView y,
                           uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                           bool strict_rows_exact, bool use_nax,
                           uint32_t x_stride, uint32_t y_stride) const {
    if (rows == 0 || n == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const uint32_t ys = (y_stride != 0u) ? y_stride : n;
    const BufferView bufs[4] = {x, w_fp8, row_scale, y};
    NcGemvParams p{n, k, rows, xs, ys, out_f32 ? 1u : 0u, 0u, 0u};

    const bool can_nax = !strict_rows_exact && use_nax && nc_prefill_nax_enabled() &&
                         rows > kExactMaxRows && (k % 8u == 0u) && (xs % 8u == 0u);
    if (can_nax) {
        if (rows >= 128u && (k % 64u == 0u)) {
            st.dispatch_threadgroups(pipe(NcKernel::Fp8GemmNaxReuse128x64), ceil_div(n, 64u), ceil_div(rows, 128u), 1u,
                                     128u, 1u, 1u, bufs, 4u, &p, sizeof(p));
        } else if (rows >= 32u) {
            st.dispatch_threadgroups(pipe(NcKernel::Fp8GemmNax64x64), ceil_div(n, 64u), ceil_div(rows, 64u), 1u,
                                     128u, 1u, 1u, bufs, 4u, &p, sizeof(p));
        } else {
            st.dispatch_threadgroups(pipe(NcKernel::Fp8GemmNax16x64), ceil_div(n, 64u), ceil_div(rows, 16u), 1u,
                                     128u, 1u, 1u, bufs, 4u, &p, sizeof(p));
        }
        return;
    }

    if (rows == 1u) {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GemvR1), ceil_div(n, 32u), 1u, 1u,
                                 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
    } else if (w9_fp8_r4_) {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GemvR4), ceil_div(n, 32u), ceil_div(rows, 4u), 1u,
                                 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
    } else {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GemvR4W8), ceil_div(n, 16u), ceil_div(rows, 4u), 1u,
                                 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
    }
}

void NcKernels::fp8_linear_relu2_sparse(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale,
                                        BufferView y, uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                                        bool strict_rows_exact, bool use_nax,
                                        uint32_t x_stride, uint32_t y_stride,
                                        int sparse_override) const {
    if (rows == 0 || n == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const uint32_t ys = (y_stride != 0u) ? y_stride : n;
    const bool can_nax = !strict_rows_exact && use_nax && nc_prefill_nax_enabled() &&
                         rows > kExactMaxRows && (k % 8u == 0u) && (xs % 8u == 0u);
    const bool want_sparse = (sparse_override >= 0) ? (sparse_override != 0) : nc_sparse_w2_enabled();
    if (can_nax || !want_sparse || (xs % 8u != 0u) || (k % 16u != 0u)) {
        fp8_linear(st, x, w_fp8, row_scale, y, rows, n, k, out_f32, strict_rows_exact, use_nax, x_stride, y_stride);
        return;
    }

    const BufferView bufs[4] = {x, w_fp8, row_scale, y};
    NcGemvParams p{n, k, rows, xs, ys, out_f32 ? 1u : 0u, 0u, 0u};
    if (rows == 1u) {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GemvSparseR1), ceil_div(n, 32u), 1u, 1u,
                                 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
    } else {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GemvSparseR4), ceil_div(n, 32u), ceil_div(rows, 4u), 1u,
                                 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
    }
}

void NcKernels::fp8_lm_head_seed_dots(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale,
                                      BufferView seed_ids, BufferView out_seed_logits,
                                      uint32_t rows, uint32_t vocab_size, uint32_t k, uint32_t num_seeds,
                                      uint32_t x_stride) const {
    if (rows == 0 || num_seeds == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const BufferView bufs[5] = {x, w_fp8, row_scale, seed_ids, out_seed_logits};
    NcLmSeedParams p{vocab_size, k, rows, xs, num_seeds, 0u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::Fp8LmHeadSeedDots), num_seeds, 1u, 1u,
                             32u, 1u, 1u, bufs, 5u, &p, sizeof(p));
}

void NcKernels::fp8_early_reject_eval(MetalCommandStream& st, BufferView seed_logits, BufferView seed_ids,
                                      BufferView out_active_rows, std::span<const int32_t> draft_ids,
                                      uint32_t num_seeds, uint32_t total_rows) const {
    NcEarlyRejectParams p{};
    p.num_drafts = std::min<uint32_t>(static_cast<uint32_t>(draft_ids.size()), 4u);
    p.num_seeds  = num_seeds;
    p.total_rows = total_rows;
    for (uint32_t i = 0u; i < p.num_drafts; ++i) p.draft_ids[i] = draft_ids[i];
    const BufferView bufs[3] = {seed_logits, seed_ids, out_active_rows};
    st.dispatch_threadgroups(pipe(NcKernel::Fp8EarlyRejectEval), 1u, 1u, 1u,
                             32u, 1u, 1u, bufs, 3u, &p, sizeof(p));
}

void NcKernels::fp8_lm_head_active(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale,
                                   BufferView y, BufferView d_active_rows,
                                   uint32_t max_rows, uint32_t n, uint32_t k,
                                   uint32_t x_stride, uint32_t y_stride) const {
    if (max_rows == 0 || n == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const uint32_t ys = (y_stride != 0u) ? y_stride : n;
    const BufferView bufs[5] = {x, w_fp8, row_scale, y, d_active_rows};
    NcGemvParams p{n, k, max_rows, xs, ys, 1u, 0u, 0u};
    if (w9_fp8_r4_) {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GemvLmHeadR4), ceil_div(n, 32u), ceil_div(max_rows, 4u), 1u,
                                 256u, 1u, 1u, bufs, 5u, &p, sizeof(p));
    } else {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GemvLmHeadR4W8), ceil_div(n, 16u), ceil_div(max_rows, 4u), 1u,
                                 256u, 1u, 1u, bufs, 5u, &p, sizeof(p));
    }
}

void NcKernels::bf16_lm_head_active(MetalCommandStream& st, BufferView x, BufferView w, BufferView y,
                                    BufferView d_active_rows, uint32_t max_rows, uint32_t n, uint32_t k,
                                    uint32_t x_stride, uint32_t y_stride) const {
    if (max_rows == 0 || n == 0) return;
    const uint32_t xs = (x_stride != 0u) ? x_stride : k;
    const uint32_t ys = (y_stride != 0u) ? y_stride : n;
    const BufferView bufs[4] = {x, w, y, d_active_rows};
    NcGemvParams p{n, k, max_rows, xs, ys, 1u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::Bf16GemvLmHeadR4), ceil_div(n, 16u), ceil_div(max_rows, 4u), 1u,
                             256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::argmax_f32_active(MetalCommandStream& st, BufferView logits, BufferView out_ids,
                                  BufferView d_active_rows, uint32_t max_rows, uint32_t vocab, uint32_t stride) const {
    if (max_rows == 0) return;
    const BufferView bufs[3] = {logits, out_ids, d_active_rows};
    NcArgmaxParams p{max_rows, vocab, (stride != 0u) ? stride : vocab, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::ArgmaxF32Active), max_rows, 1u, 1u, 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
}

void NcKernels::fp8_gdp_proj_fused(MetalCommandStream& st, BufferView x,
                                   const std::array<BufferView, 4>& w_fp8,
                                   const std::array<BufferView, 4>& row_scales,
                                   BufferView out_qkv, BufferView out_gate,
                                   const NcGdpProjParams& p) const {
    if (p.rows == 0) return;
    const BufferView bufs[11] = {x, w_fp8[0], w_fp8[1], w_fp8[2], w_fp8[3],
                                 row_scales[0], row_scales[1], row_scales[2], row_scales[3],
                                 out_qkv, out_gate};
    const uint32_t gx = ceil_div(p.n_q, 64u) + ceil_div(p.n_k, 64u) +
                        ceil_div(p.n_v, 64u) + ceil_div(p.n_gate, 64u);
    if (w9_gdp_nax_reuse_ && p.rows >= 128u && (p.k % 64u == 0u)) {
        st.dispatch_threadgroups(pipe(NcKernel::Fp8GdpProjFusedNaxReuse128x64),
                                 gx, ceil_div(p.rows, 128u), 1u, 128u, 1u, 1u, bufs, 11u, &p, sizeof(p));
        return;
    }
    const bool big = p.rows >= 32u;
    st.dispatch_threadgroups(pipe(big ? NcKernel::Fp8GdpProjFusedNax64x64 : NcKernel::Fp8GdpProjFusedNax16x64),
                             gx, ceil_div(p.rows, big ? 64u : 16u), 1u, 128u, 1u, 1u, bufs, 11u, &p, sizeof(p));
}

void NcKernels::argmax_f32(MetalCommandStream& st, BufferView logits, BufferView out_ids,
                           uint32_t rows, uint32_t vocab, uint32_t stride) const {
    if (rows == 0) return;
    const BufferView bufs[2] = {logits, out_ids};
    NcArgmaxParams p{rows, vocab, (stride != 0u) ? stride : vocab, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::ArgmaxF32), rows, 1u, 1u, 256u, 1u, 1u, bufs, 2u, &p, sizeof(p));
}

void NcKernels::clamped_relu2_bf16(MetalCommandStream& st, BufferView in_x, BufferView out_y,
                                   uint32_t num_elems, float clamp_scale) const {
    if (num_elems == 0) return;
    const BufferView bufs[2] = {in_x, out_y};
    NcActParams p{num_elems, clamp_scale, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::ClampedRelu2Bf16), ceil_div(num_elems, 256u), 1u, 1u,
                             256u, 1u, 1u, bufs, 2u, &p, sizeof(p));
}

void NcKernels::moe_router_topk(MetalCommandStream& st, BufferView logits_f32, BufferView biases_f32,
                                BufferView out_ids, BufferView out_w, uint32_t num_tokens, uint32_t num_experts,
                                uint32_t topk, float routed_scale, bool bias_on_logits) const {
    if (num_tokens == 0) return;
    const BufferView bufs[4] = {logits_f32, biases_f32, out_ids, out_w};
    NcRouterParams p{num_tokens, num_experts, topk, bias_on_logits ? 1u : 0u, routed_scale, 0u, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::MoeRouterTopk), num_tokens, 1u, 1u, 32u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::mxfp4_moe_forward(MetalCommandStream& st, BufferView x_bf16,
                                  const Mxfp4ExpertWeight& w1, const Mxfp4ExpertWeight& w2,
                                  BufferView topk_ids, BufferView topk_w, BufferView workspace, BufferView out_bf16,
                                  uint32_t num_tokens, uint32_t topk, float clamp_scale,
                                  bool strict_rows_exact, bool use_nax,
                                  int sparse_w2_override, uint32_t win_tiles, bool indirect,
                                  NcProfiler* prof, bool s2_single_pass) const {
    if (num_tokens == 0) return;
    const uint32_t E = w1.num_experts;
    const uint32_t n_inter = w1.n;
    const uint32_t k_in = w1.k;
    const uint32_t P = num_tokens * topk;
    const bool can_nax   = use_nax && moe_nax_eligible(num_tokens, k_in, n_inter, strict_rows_exact);
    const bool use_nax64 = can_nax && w9_moe_nax64_ && (k_in % 64u == 0u) && (n_inter % 64u == 0u);
    // Wave 10 opt-in split-plane path takes precedence when explicitly enabled (`DYNAMO_NC_W10_MOE_S2_BN128=1`).
    const bool use_split = use_nax64 && w10_moe_s2_bn128_ && (k_in % 128u == 0u);
    const bool s1_bn128  = use_split && w10_moe_s1_bn128_ && (n_inter % 128u == 0u);
    // Round 1 W-reuse path: BM=128 (2 x 64 M-tiles per decoded W tile) + packed pair windows (`win_tiles >= 4`).
    const bool use_wreuse = use_nax64 && !use_split && r1_moe_wreuse_ && (win_tiles == 0u || win_tiles >= 4u);

    // R2: 256-row tiles once the average expert has >= 32 rows (hot experts then exceed 128); short steps keep
    // the smaller threadgroup. A packed window must hold a whole tile with headroom (>= 8 x 64 rows).
    const bool use_mloop = use_wreuse && r2_moe_mloop_ && uint64_t(P) >= 32ull * E &&
                           (win_tiles == 0u || win_tiles >= 8u) &&
                           pipe(NcKernel::Mxfp4MoeNaxStage1Wreuse256).max_threads_per_threadgroup >= 256u &&
                           pipe(NcKernel::Mxfp4MoeNaxStage2Wreuse256).max_threads_per_threadgroup >= 256u;
    const uint32_t wreuse_m    = use_mloop ? NC_MOE_NAX_TILE_M_MLOOP : NC_MOE_NAX_TILE_M_WREUSE;
    const uint32_t tg_threads  = use_mloop ? 256u : 128u;

    const uint32_t tile_m      = use_wreuse ? wreuse_m
                                            : (use_nax64 ? NC_MOE_NAX_TILE_M : NC_MOE_NAX_TILE_M_W7);
    const uint32_t max_tiles   = nc_moe_max_tiles(num_tokens, topk, E, tile_m);
    const uint32_t max_tiles64 = nc_moe_max_tiles(num_tokens, topk, E, NC_MOE_NAX_TILE_M);
    const uint32_t max_tiles32 = nc_moe_max_tiles(num_tokens, topk, E, NC_MOE_NAX_TILE_M_W7);
    const uint32_t bn_mask     = use_wreuse ? 4u : ((s1_bn128 ? 1u : 0u) | (use_split ? 2u : 0u));
    if (!can_nax) win_tiles = 0u;  // the rows-exact path indexes `inter` by pair
    // For `use_wreuse`, `win_tiles` is in 64-row units (`R_win = win_tiles * 64` actual pairs/window) so it always
    // fits inside caller workspaces sized with `nc_moe_workspace_bytes(..., NC_MOE_NAX_TILE_M)`.
    const uint32_t win_unit    = use_wreuse ? NC_MOE_NAX_TILE_M : tile_m;
    const uint32_t win_cap_mt  = use_wreuse ? max_tiles64 : max_tiles;
    const uint32_t ind_stride  = use_wreuse ? 32u : 24u;
    const uint32_t nwin_alloc  = win_tiles == 0u ? 1u : ceil_div(std::max(max_tiles, max_tiles32), win_tiles);
    uint32_t       num_windows = win_tiles == 0u ? 1u : ceil_div(max_tiles, win_tiles);
    if (use_wreuse && win_tiles > 0u) {
        const uint32_t r_win = win_tiles * NC_MOE_NAX_TILE_M;
        const uint32_t step  = r_win - wreuse_m + 1u;
        num_windows = std::min(nwin_alloc, std::max(1u, ceil_div(P, step)));
    }
    const uint64_t inter_rows  = win_tiles == 0u
                                     ? uint64_t(P)
                                     : uint64_t(std::min(win_tiles, win_cap_mt)) * win_unit;

    const uint64_t inter_bytes  = nc_align256(inter_rows * n_inter * 4u);
    const uint64_t part_bytes   = nc_align256(uint64_t(P) * k_in * 4u);
    const uint64_t offs_bytes   = nc_align256((uint64_t(E) + 1u) * 4u);
    const uint64_t sorted_bytes = nc_align256(uint64_t(P) * 4u);
    const uint64_t tiles_bytes  = nc_align256(uint64_t(max_tiles) * 8u);

    uint64_t cur = 0u;
    const BufferView inter_v  = workspace.slice(cur, inter_bytes);  cur += inter_bytes;
    const BufferView part_v   = workspace.slice(cur, part_bytes);   cur += part_bytes;
    const BufferView offs_v   = workspace.slice(cur, offs_bytes);   cur += offs_bytes;
    const BufferView sorted_v = workspace.slice(cur, sorted_bytes); cur += sorted_bytes;
    const BufferView tiles_v  = workspace.slice(cur, tiles_bytes);  cur += tiles_bytes;
    const BufferView meta_v   = workspace.slice(cur, 16u);          cur += nc_align256(16u);
    const BufferView ind_v    = win_tiles == 0u ? meta_v
                                                : workspace.slice(cur, uint64_t(nwin_alloc) * ind_stride);

    NcMoeParams p{num_tokens, E, topk, k_in, n_inter, clamp_scale, max_tiles, win_tiles, 0u,
                  s2_single_pass ? 1u : 0u, tile_m, bn_mask};

    if (can_nax) {
        const BufferView b_bufs[6] = {topk_ids, offs_v, sorted_v, tiles_v, meta_v, ind_v};
        st.dispatch_threadgroups(pipe(NcKernel::Mxfp4MoeBucket), 1u, 1u, 1u,
                                 512u, 1u, 1u, b_bufs, 6u, &p, sizeof(p));
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        if (prof != nullptr) prof->mark(st, NcPhase::MoeRoute);

        const uint64_t plane_bytes = inter_rows * n_inter * 2u;
        const BufferView hi_v = workspace.slice(0u, plane_bytes);
        const BufferView lo_v = workspace.slice(plane_bytes, plane_bytes);
        const BufferView s1_old[8] = {x_bf16, w1.blocks, w1.scales, offs_v, sorted_v, tiles_v, meta_v, inter_v};
        const BufferView s2_old[8] = {inter_v, w2.blocks, w2.scales, offs_v, sorted_v, tiles_v, meta_v, part_v};
        const BufferView s1_new[9] = {x_bf16, w1.blocks, w1.scales, offs_v, sorted_v, tiles_v, meta_v, hi_v, lo_v};
        const BufferView s2_new[9] = {hi_v, w2.blocks, w2.scales, offs_v, sorted_v, tiles_v, meta_v, lo_v, part_v};
        const BufferView s1_wr[9]  = {x_bf16, w1.blocks, w1.scales, offs_v, sorted_v, tiles_v, meta_v, inter_v, ind_v};
        const BufferView s2_wr[9]  = {inter_v, w2.blocks, w2.scales, offs_v, sorted_v, tiles_v, meta_v, part_v, ind_v};
        const BufferView* s1_bufs = use_wreuse ? s1_wr : (use_split ? s1_new : s1_old);
        const BufferView* s2_bufs = use_wreuse ? s2_wr : (use_split ? s2_new : s2_old);
        const uint32_t    nbufs   = (use_wreuse || use_split) ? 9u : 8u;
        const NcKernel s1_k = use_wreuse
            ? (use_mloop ? NcKernel::Mxfp4MoeNaxStage1Wreuse256 : NcKernel::Mxfp4MoeNaxStage1Wreuse)
            : (use_split ? (s1_bn128 ? NcKernel::Mxfp4MoeNaxStage1Bn128 : NcKernel::Mxfp4MoeNaxStage1Split)
                         : (use_nax64 ? NcKernel::Mxfp4MoeNaxStage1 : NcKernel::Mxfp4MoeNaxStage1W7));
        const NcKernel s2_k = use_wreuse
            ? (use_mloop ? NcKernel::Mxfp4MoeNaxStage2Wreuse256 : NcKernel::Mxfp4MoeNaxStage2Wreuse)
            : (use_split ? NcKernel::Mxfp4MoeNaxStage2Bn128
                         : (use_nax64 ? NcKernel::Mxfp4MoeNaxStage2 : NcKernel::Mxfp4MoeNaxStage2W7));
        // `inter` is reused by every window, so stage 2 of window w must finish before stage 1 of w + 1.
        for (uint32_t w = 0; w < num_windows; ++w) {
            p.win_base = use_wreuse ? w : (w * win_tiles);
            const uint32_t ty = use_wreuse
                ? max_tiles
                : (win_tiles == 0u ? max_tiles : std::min(win_tiles, max_tiles - p.win_base));
            auto launch = [&](NcKernel k, const BufferView* bufs, uint32_t gx, uint64_t ind_off) {
                if (indirect && win_tiles != 0u) {
                    st.dispatch_threadgroups_indirect(pipe(k), ind_v.gpu_addr + uint64_t(w) * ind_stride + ind_off,
                                                      tg_threads, 1u, 1u, bufs, nbufs, &p, sizeof(p));
                } else {
                    st.dispatch_threadgroups(pipe(k), gx, ty, 1u, tg_threads, 1u, 1u, bufs, nbufs, &p, sizeof(p));
                }
                st.stage_barrier(StageBarrier::DispatchToDispatch);
            };
            launch(s1_k, s1_bufs, ceil_div(n_inter, s1_bn128 ? 128u : 64u), 0u);
            if (prof != nullptr) prof->mark(st, NcPhase::MoeS1);
            launch(s2_k, s2_bufs, ceil_div(k_in, use_split ? 128u : 64u), 12u);
            if (prof != nullptr) prof->mark(st, NcPhase::MoeS2);
        }
    } else {
        const BufferView s1_bufs[5] = {x_bf16, w1.blocks, w1.scales, topk_ids, inter_v};
        if (prof != nullptr) prof->mark(st, NcPhase::MoeRoute);
        st.dispatch_threadgroups(pipe(NcKernel::Mxfp4MoeStage1), ceil_div(n_inter, 8u), P, 1u,
                                 256u, 1u, 1u, s1_bufs, 5u, &p, sizeof(p));
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        if (prof != nullptr) prof->mark(st, NcPhase::MoeS1);

        const BufferView s2_bufs[5] = {inter_v, w2.blocks, w2.scales, topk_ids, part_v};
        const bool use_sparse_w2 = (sparse_w2_override >= 0) ? (sparse_w2_override != 0) : nc_sparse_w2_enabled();
        const NcKernel s2_k = use_sparse_w2 ? NcKernel::Mxfp4MoeStage2Sparse : NcKernel::Mxfp4MoeStage2;
        st.dispatch_threadgroups(pipe(s2_k), ceil_div(k_in, 8u), P, 1u,
                                 256u, 1u, 1u, s2_bufs, 5u, &p, sizeof(p));
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        if (prof != nullptr) prof->mark(st, NcPhase::MoeS2);
    }

    const BufferView r_bufs[3] = {part_v, topk_w, out_bf16};
    st.dispatch_threadgroups(pipe(NcKernel::Mxfp4MoeReduce), num_tokens, 1u, 1u,
                             256u, 1u, 1u, r_bufs, 3u, &p, sizeof(p));
}

void NcKernels::dsa_kv_write(MetalCommandStream& st, BufferView k, BufferView v, BufferView ik,
                             BufferView k_slab, BufferView v_slab, BufferView ik_slab,
                             BufferView page_table, BufferView tok_slot, BufferView tok_pos,
                             uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                             uint32_t kv_head_dim, uint32_t idx_head_dim, uint32_t num_pages, uint32_t num_slots) const {
    if (num_tokens == 0) return;
    const BufferView bufs[9] = {k, v, ik, k_slab, v_slab, ik_slab, page_table, tok_slot, tok_pos};
    NcDsaKvWriteParams p{num_tokens, max_pages_per_slot, page_tokens, kv_head_dim, idx_head_dim,
                         num_pages, num_slots, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::DsaKvWrite), num_tokens, 1u, 1u, 256u, 1u, 1u, bufs, 9u, &p, sizeof(p));
}

void NcKernels::dsa_indexer_topk(MetalCommandStream& st, BufferView q_idx, BufferView w_idx, BufferView ik_slab,
                                 BufferView page_table, BufferView tok_slot, BufferView tok_pos,
                                 BufferView scores_scratch, uint32_t scores_stride, BufferView out_topk,
                                 uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                 uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk,
                                 float weights_scale, uint32_t num_pages, uint32_t num_slots) const {
    if (num_tokens == 0) return;
    NcDsaIdxParams p{num_tokens, scores_stride, max_pages_per_slot, page_tokens, idx_n_heads, idx_head_dim,
                     topk, num_pages, num_slots, weights_scale, 0u, 0u};
    const BufferView s_bufs[7] = {q_idx, w_idx, ik_slab, page_table, tok_slot, tok_pos, scores_scratch};
    st.dispatch_threadgroups(pipe(NcKernel::DsaIdxScores), num_tokens, ceil_div(scores_stride, 256u), 1u,
                             256u, 1u, 1u, s_bufs, 7u, &p, sizeof(p));
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    const BufferView k_bufs[4] = {scores_scratch, tok_slot, tok_pos, out_topk};
    st.dispatch_threadgroups(pipe(NcKernel::DsaIdxSelect), num_tokens, 1u, 1u,
                             256u, 1u, 1u, k_bufs, 4u, &p, sizeof(p));
}

void NcKernels::dsa_sparse_mqa(MetalCommandStream& st, BufferView q, BufferView k_slab, BufferView v_slab,
                               BufferView page_table, BufferView tok_slot, BufferView tok_pos, BufferView topk_pos,
                               BufferView out_bf16, uint32_t num_tokens, uint32_t max_pages_per_slot,
                               uint32_t page_tokens, uint32_t num_q_heads, uint32_t kv_head_dim, uint32_t topk,
                               float attn_scale, uint32_t num_pages, uint32_t num_slots) const {
    if (num_tokens == 0) return;
    const bool use_tk = topk_pos.valid();
    const BufferView bufs[8] = {q, k_slab, v_slab, page_table, tok_slot, tok_pos,
                                use_tk ? topk_pos : dummy_.view(), out_bf16};
    NcDsaMqaParams p{num_tokens, max_pages_per_slot, page_tokens, num_q_heads, kv_head_dim, topk,
                     use_tk ? 1u : 0u, num_pages, num_slots, attn_scale, 0u, 0u};
    const bool grouped = dsa_mqa4_ && num_q_heads > 1u;
    st.dispatch_threadgroups(pipe(grouped ? NcKernel::DsaSparseMqa4 : NcKernel::DsaSparseMqa),
                             grouped ? ceil_div(num_q_heads, 4u) : num_q_heads, num_tokens, 1u,
                             256u, 1u, 1u, bufs, 8u, &p, sizeof(p));
}

void NcKernels::gdp_proj_fused(MetalCommandStream& st, BufferView x, const std::array<BufferView, 6>& w,
                               BufferView out_qkv, BufferView out_gate, BufferView out_decay, BufferView out_beta,
                               const NcGdpProjParams& p) const {
    if (p.rows == 0) return;
    const BufferView bufs[11] = {x, w[0], w[1], w[2], w[3], w[4], w[5], out_qkv, out_gate, out_decay, out_beta};
    const uint32_t gx = ceil_div(p.n_q, 64u) + ceil_div(p.n_k, 64u) + ceil_div(p.n_v, 64u) +
                        ceil_div(p.n_gate, 64u) + ceil_div(p.n_decay, 64u) + ceil_div(p.n_beta, 64u);
    // Same tile choice as `bf16_linear`, so results match the separate projections bit for bit.
    if (w10_bf16_reuse_ && p.rows >= 128u && (p.k % 64u == 0u)) {
        st.dispatch_threadgroups(pipe(NcKernel::GdpProjFusedNaxReuse128x64), gx, ceil_div(p.rows, 128u), 1u,
                                 128u, 1u, 1u, bufs, 11u, &p, sizeof(p));
        return;
    }
    const bool big = p.rows >= 32u;
    st.dispatch_threadgroups(pipe(big ? NcKernel::GdpProjFusedNax64x64 : NcKernel::GdpProjFusedNax16x64),
                             gx, ceil_div(p.rows, big ? 64u : 16u), 1u, 128u, 1u, 1u, bufs, 11u, &p, sizeof(p));
}

void NcKernels::dsa_indexer_topk_nax(MetalCommandStream& st, BufferView q_idx, BufferView w_idx, BufferView ik_slab,
                                     BufferView page_table, BufferView tok_slot, BufferView tok_pos,
                                     BufferView scores_scratch, uint32_t scores_stride, BufferView out_topk,
                                     uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                     uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk,
                                     float weights_scale, uint32_t num_pages, uint32_t num_slots,
                                     uint32_t slot, uint32_t pos0) const {
    if (num_tokens == 0) return;
    NcDsaIdxParams p{num_tokens, scores_stride, max_pages_per_slot, page_tokens, idx_n_heads, idx_head_dim,
                     topk, num_pages, num_slots, weights_scale, pos0, slot};
    const BufferView s_bufs[5] = {q_idx, w_idx, ik_slab, page_table, scores_scratch};
    st.dispatch_threadgroups(pipe(NcKernel::DsaScoreNax), ceil_div(pos0 + num_tokens, 64u), ceil_div(num_tokens, 64u),
                             1u, 128u, 1u, 1u, s_bufs, 5u, &p, sizeof(p));
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    const BufferView k_bufs[4] = {scores_scratch, tok_slot, tok_pos, out_topk};
    st.dispatch_threadgroups(pipe(NcKernel::DsaIdxSelect), num_tokens, 1u, 1u,
                             256u, 1u, 1u, k_bufs, 4u, &p, sizeof(p));
}

void NcKernels::mqa_prefill_nax(MetalCommandStream& st, BufferView q, BufferView k_slab, BufferView v_slab,
                                BufferView page_table, BufferView topk_pos, BufferView out_bf16,
                                uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                uint32_t num_q_heads, uint32_t kv_head_dim, uint32_t topk,
                                float attn_scale, uint32_t num_pages, uint32_t num_slots,
                                uint32_t slot, uint32_t pos0) const {
    if (num_tokens == 0) return;
    const bool sparse = topk_pos.valid();
    const bool hd256  = kv_head_dim == 256u;
    const BufferView bufs[6] = {q, k_slab, v_slab, page_table, sparse ? topk_pos : dummy_.view(), out_bf16};
    NcDsaMqaParams p{num_tokens, max_pages_per_slot, page_tokens, num_q_heads, kv_head_dim, topk,
                     sparse ? 1u : 0u, num_pages, num_slots, attn_scale, pos0, slot};
    if (sparse) {
        st.dispatch_threadgroups(
            pipe(hd256 ? NcKernel::MqaPrefillNaxSparseHd256 : NcKernel::MqaPrefillNaxSparseHd128),
            num_tokens, ceil_div(num_q_heads, 16u), 1u, 128u, 1u, 1u, bufs, 6u, &p, sizeof(p));
    } else {
        st.dispatch_threadgroups(
            pipe(hd256 ? NcKernel::MqaPrefillNaxDenseHd256 : NcKernel::MqaPrefillNaxDenseHd128),
            ceil_div(num_tokens, 32u), num_q_heads, 1u, 256u, 1u, 1u, bufs, 6u, &p, sizeof(p));
    }
}

void NcKernels::mtp_concat_bf16(MetalCommandStream& st, BufferView a, BufferView b, BufferView out,
                                uint32_t rows, uint32_t dim) const {
    if (rows == 0) return;
    const BufferView bufs[3] = {a, b, out};
    NcMtpUtilParams p{rows, dim, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::MtpConcatBf16), rows, 1u, 1u, 256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
}

void NcKernels::add_bf16(MetalCommandStream& st, BufferView a, BufferView b, BufferView out,
                         uint32_t rows, uint32_t dim) const {
    if (rows == 0 || dim == 0) return;
    const BufferView bufs[3] = {a, b, out};
    NcMtpUtilParams p{rows, dim, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::AddBf16), ceil_div(rows * dim, 256u), 1u, 1u,
                             256u, 1u, 1u, bufs, 3u, &p, sizeof(p));
}

void NcKernels::add3_bf16(MetalCommandStream& st, BufferView a, BufferView b, BufferView c, BufferView out,
                          uint32_t rows, uint32_t dim) const {
    if (rows == 0 || dim == 0) return;
    const BufferView bufs[4] = {a, b, c, out};
    NcMtpUtilParams p{rows, dim, 0u, 0u};
    st.dispatch_threadgroups(pipe(NcKernel::Add3Bf16), ceil_div(rows * dim, 256u), 1u, 1u,
                             256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

void NcKernels::gather_rows_bf16(MetalCommandStream& st, BufferView src0, uint32_t src0_rows,
                                 BufferView src1, uint32_t src1_rows, BufferView src_code, BufferView dst,
                                 uint32_t rows, uint32_t dim) const {
    if (rows == 0) return;
    const BufferView bufs[4] = {src0.valid() ? src0 : dummy_.view(),
                                src1.valid() ? src1 : dummy_.view(),
                                src_code, dst};
    NcMtpUtilParams p{rows, dim, src0_rows, src1_rows};
    st.dispatch_threadgroups(pipe(NcKernel::GatherRowsBf16), rows, 1u, 1u, 256u, 1u, 1u, bufs, 4u, &p, sizeof(p));
}

} // namespace dynamo::nemochonk

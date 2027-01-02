// shaders/sampler.metal — Self-contained Metal 4.0 IEEE-strict Deterministic GPU Sampler,
// Speculative Verification (Greedy / Philox4x32-10 Gumbel-Max / Probabilistic Rejection),
// and Teacher-Forced Prompt Logprobs Top-K Extractor.
//
// Zero external shader includes & uniquely prefixed helpers/kernels (zero symbol collisions in dynamo.metallib).
// CRITICAL RULE (§0, §5.4): ALWAYS apply `30.0f * precise::tanh(x / 30.0f)` softcap BEFORE any T>0
// temperature scaling, top_p/top_k/min_p filtering, speculative rejection, or prompt_logprobs log-softmax!

#include <metal_stdlib>
using namespace metal;

constant constexpr uint  DYN_SAMP_MAX_K   = 64u; // Max top-K for prompt_logprobs (20 default)

// Mirror include/dynamo/metal_ctx.hpp TokenFeedbackSlot (exact 64 B cacheline, matching alignas(64))
struct DynamoTokenFeedbackSlot {
    int   token_ids[8];
    uint  num_emitted;
    uint  seq_id;
    uint  step_index;
    uint  flags; // bit 0 = EOS hit, bit 1 = ready
    ulong gpu_timestamp_ns;
    ulong _pad;  // Pads 56 B -> 64 B to match C++ alignas(64) TokenFeedbackSlot
};

static inline bool dyn_samp_better(float va, int ia, float vb, int ib) {
    bool na = isnan(va);
    bool nb = isnan(vb);
    if (na != nb) return !na; // NaN never wins
    if (va != vb) return va > vb;
    return ia < ib; // Strict lowest-id tie-break (+0 == -0 -> lower id)
}

// Standard Philox4x32-10 PRNG (exact counter-based cross-batch/verify parity)
static inline uint4 dyn_samp_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint kM0 = 0xD2511F53u;
    constexpr uint kM1 = 0xCD9E8D57u;
    constexpr uint kW0 = 0x9E3779B9u;
    constexpr uint kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint hi0 = mulhi(kM0, ctr.x);
        uint lo0 = kM0 * ctr.x;
        uint hi1 = mulhi(kM1, ctr.z);
        uint lo1 = kM1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

// Exact §5.4 Gumbel-Max noise from Philox4x32-10 counter {token_id, pos, stream, 0}
static inline float dyn_samp_gumbel(uint token_id, uint pos, uint stream_tag, uint2 key) {
    uint x = dyn_samp_philox4x32_10(uint4(token_id, pos, stream_tag, 0u), key).x;
    float w = min((float(x) + 0.5f) * (1.0f / 4294967296.0f), 1.0f - 1.0f / 16777216.0f);
    float e = (w < 0.0625f)
            ? w * (1.0f + w * (0.5f + w * (1.0f / 3.0f + w * (0.25f + 0.2f * w))))
            : -precise::log(1.0f - w);
    return -precise::log(e);
}

static inline float dyn_samp_uniform(uint pos, uint lane_idx, uint2 key) {
    uint x = dyn_samp_philox4x32_10(uint4(0x52454A45u, pos, lane_idx, 0u), key).x;
    return (float(x) + 0.5f) * (1.0f / 4294967296.0f);
}

static inline float dyn_samp_softcap(float x, float cap) {
    if (cap <= 0.0f) return x;
    return cap * precise::tanh(x / cap);
}

// ============================================================================
// Parameter Structs (ABI #39: bound at [[buffer(num_buffers)]])
// ============================================================================
struct SamplerPrepParams {
    uint  num_rows;
    uint  vocab_size;
    float softcap;
    uint  has_grammar_mask;
    uint  ignore_eos;
    int   eos_token_id;
    uint  pad0;
    uint  pad1;
};

struct SamplerBiasParams {
    uint num_rows;
    uint vocab_size;
    uint bias_count;
    uint pad;
};

struct SamplerStatsParams {
    uint  num_rows;
    uint  vocab_size;
    uint  num_chunks;
    float inv_temp;
};

struct SamplerFilterParams {
    uint  num_rows;
    uint  vocab_size;
    float inv_temp;
    float min_p;
    float top_p;
    int   top_k;
    uint  pad0;
    uint  pad1;
};

struct SamplerPickParams {
    uint  num_rows;
    uint  vocab_size;
    uint  num_chunks;
    uint  pos0;
    float inv_temp;
    uint  is_sampled;  // 0 = greedy, 1 = Gumbel-max
    uint  seed_lo;
    uint  seed_hi;
    uint  stream_tag;  // 0 = primary draw, 2 = residual resample
    uint  suppress_row;
    int   suppress_id; // >=0 to exclude rejected draft token on residual draw
    float softcap;     // >0 applies 30*tanh(x/30) directly in pick_stage1 (batched greedy fast-path)
    uint  ignore_eos_mask; // bit r masks kTokEos for batch row r (0..31)
    int   eos_token_id;
    uint  pad0;        // bit (r-32) masks kTokEos for batch row r (32..63)
    uint  pad1;
};

struct SamplerVerifyParams {
    uint  num_rows;
    uint  vocab_size;
    uint  pos0;
    float inv_temp;
    uint  is_verify_step;
    uint  use_prob_reject; // 1 = Mode B (min(1, p/q)); 0 = Mode A / Greedy
    uint  seed_lo;
    uint  seed_hi;
    uint  ignore_eos;
    int   eos_token_id;
    uint  cand_stride;     // >0 = top-K candidate stride for exact norm(max(0, p - q)) Mode B
    uint  row_offset;      // row base offset into candidate buffers (default 0)
};

struct SamplerTreeVerifyParams {
    uint  num_rows;
    uint  vocab_size;
    uint  pos0;
    float inv_temp;
    uint  is_sampled;      // 0 = greedy tree walk, 1 = unbiased Mode B multi-sibling tree reject
    uint  seed_lo;
    uint  seed_hi;
    uint  ignore_eos_mask; // bit r = ignore EOS on node r
    int   eos_token_id;
    uint  cand_stride;     // 16 (0 => fallback to node_probs)
    uint  pad0;
    uint  pad1;
};

struct DynamoTreeVerifyMeta {
    int   token_ids[16];
    uint  depth[16];
    float node_probs[16];
    uint  child_count[16];
    int   children[16 * 16];
};

struct DynamoTreeVerifyOutput {
    int   emitted_tokens[16];
    uint  win_lanes[16];
    uint  num_emitted;
    uint  num_accepted;
    uint  win_len;
    uint  eos_hit;
};

struct SamplerVerifyBatchParams {
    uint  row_offset[16];
    uint  row_count[16];
    uint  pos0[16];
    uint  num_streams;
    uint  ignore_eos_mask;
    int   eos_token_id;
    uint  pad0;
    uint  row_ignore_eos_mask_lo; // bit r (0..31) skips EOS truncation on global row r
    uint  row_ignore_eos_mask_hi; // bit (r-32) (32..63) skips EOS truncation on global row r
    uint  pad1;
    uint  pad2;
};

// v0.6.0 Batched Heterogeneous Mode B + Greedy Verify Params (B <= 16 streams, R_total <= 64 rows).
struct SamplerBatchModeBParams {
    uint  num_rows;               // R_total <= 64
    uint  num_streams;            // B <= 16
    uint  vocab_size;             // 200058
    uint  num_chunks;             // 64
    float softcap;                // 30.0f
    uint  cand_stride;            // 16 (0 => 1-pt flat_draft_probs)
    int   eos_token_id;           // kTokEos (200006)
    uint  row_ignore_eos_mask_lo; // bit r (0..31) masks EOS on global row r
    uint  stream_ignore_eos_mask; // bit b (0..15) skips EOS truncation on stream b
    uint  row_ignore_eos_mask_hi; // bit (r-32) (32..63) masks EOS on global row r
    uint  pad1;
    uint  pad2;

    uint  row_offset[16];
    uint  row_count[16];
    uint  pos0[16];
    uint  cand_row_off[16];       // base row in cand_ids/cand_probs for stream b (0xFFFFFFFFu => 1-pt)
    float inv_temp[16];
    uint  is_sampled[16];         // 1 = Mode B (T > 0), 0 = greedy (T == 0)
    float min_p[16];
    float top_p[16];
    int   top_k[16];
    uint  seed_lo[16];
    uint  seed_hi[16];

    uint  row_stream[64];         // stream index b for global row r (0..63)
    uint  row_local_pos[64];      // pos0[b] + (r - row_offset[b])
};

struct PromptLogprobsParams {
    uint  num_tokens;
    uint  vocab_size;
    uint  top_k;
    uint  num_chunks;
    float softcap;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

// ============================================================================
// 1. Prepare Logits: Mandatory Softcap-30 + Grammar Bitset + ignore_eos
// ============================================================================
kernel void dynamo_samp_prepare_logits(
    device const float*         raw_logits   [[buffer(0)]],
    device const uint*          grammar_mask [[buffer(1)]],
    device float*               work_logits  [[buffer(2)]],
    constant SamplerPrepParams& p            [[buffer(3)]],
    uint2                       gid          [[thread_position_in_grid]]) {

    const uint i = gid.x;
    const uint r = gid.y;
    if (i >= p.vocab_size || r >= p.num_rows) return;

    const ulong idx = ulong(r) * p.vocab_size + i;
    bool masked = false;
    if (p.has_grammar_mask != 0u) {
        uint word = grammar_mask[i >> 5];
        if (((word >> (i & 31u)) & 1u) == 0u) {
            masked = true;
        }
    }
    const bool row_ig_eos = (r < 32u)
        ? (((p.pad0 >> r) & 1u) != 0u)
        : ((r < 64u) ? (((p.pad1 >> (r - 32u)) & 1u) != 0u) : false);
    if (int(i) == p.eos_token_id && (p.ignore_eos != 0u || row_ig_eos)) {
        masked = true;
    }

    if (masked) {
        work_logits[idx] = -INFINITY;
    } else {
        work_logits[idx] = dyn_samp_softcap(raw_logits[idx], p.softcap);
    }
}

// Sparse additive logit_bias application (after softcap, respects -INF masks)
kernel void dynamo_samp_apply_bias(
    device const int*           bias_ids    [[buffer(0)]],
    device const float*         bias_vals   [[buffer(1)]],
    device float*               work_logits [[buffer(2)]],
    constant SamplerBiasParams& p           [[buffer(3)]],
    uint2                       gid         [[thread_position_in_grid]]) {

    const uint m = gid.x;
    const uint r = gid.y;
    if (m >= p.bias_count || r >= p.num_rows) return;

    const int tid = bias_ids[m];
    if (tid < 0 || uint(tid) >= p.vocab_size) return;

    const ulong idx = ulong(r) * p.vocab_size + uint(tid);
    float cur = work_logits[idx];
    if (isfinite(cur)) {
        work_logits[idx] = cur + bias_vals[m];
    }
}

// ============================================================================
// 2. Softmax Stats (max_l, sum_exp) in 2 Parallel Stages
// ============================================================================
kernel void dynamo_samp_softmax_stats_s1(
    device const float*          work_logits [[buffer(0)]],
    device float*                part_max    [[buffer(1)]], // [R, num_chunks]
    device float*                part_sum    [[buffer(2)]], // [R, num_chunks]
    constant SamplerStatsParams& p           [[buffer(3)]],
    uint2                        tg_id       [[threadgroup_position_in_grid]],
    uint                         tid         [[thread_index_in_threadgroup]],
    uint                         sg_id       [[simdgroup_index_in_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]]) {

    const uint chunk = tg_id.x;
    const uint r     = tg_id.y;
    if (chunk >= p.num_chunks || r >= p.num_rows) return;

    const uint chunk_sz = (p.vocab_size + p.num_chunks - 1u) / p.num_chunks;
    const uint lo = chunk * chunk_sz;
    const uint hi = min(lo + chunk_sz, p.vocab_size);
    device const float* row = work_logits + ulong(r) * p.vocab_size;

    float local_m = -INFINITY;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float v = row[i];
        if (isfinite(v)) {
            local_m = max(local_m, v * p.inv_temp);
        }
    }
    local_m = simd_max(local_m);

    threadgroup float tg_buf[8];
    if (lane == 0u) tg_buf[sg_id] = local_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_chunk = (tid < 8u) ? tg_buf[tid] : -INFINITY;
    m_chunk = simd_max(m_chunk);
    if (tid == 0u) tg_buf[0] = m_chunk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m_chunk = tg_buf[0];

    float local_s = 0.0f;
    if (isfinite(m_chunk)) {
        for (uint i = lo + tid; i < hi; i += 256u) {
            float v = row[i];
            if (isfinite(v)) {
                local_s += precise::exp(v * p.inv_temp - m_chunk);
            }
        }
    }
    local_s = simd_sum(local_s);
    if (lane == 0u) tg_buf[sg_id] = local_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s_chunk = (tid < 8u) ? tg_buf[tid] : 0.0f;
    s_chunk = simd_sum(s_chunk);

    if (tid == 0u) {
        part_max[ulong(r) * p.num_chunks + chunk] = m_chunk;
        part_sum[ulong(r) * p.num_chunks + chunk] = s_chunk;
    }
}

kernel void dynamo_samp_softmax_stats_s2(
    device const float*          part_max [[buffer(0)]],
    device const float*          part_sum [[buffer(1)]],
    device float*                out_max  [[buffer(2)]], // [R] (scaled max = max_l * inv_temp)
    device float*                out_sum  [[buffer(3)]], // [R]
    constant SamplerStatsParams& p        [[buffer(4)]],
    uint                         r        [[threadgroup_position_in_grid]],
    uint                         tid      [[thread_index_in_threadgroup]]) {

    if (r >= p.num_rows) return;
    const ulong off = ulong(r) * p.num_chunks;
    float m = (tid < p.num_chunks) ? part_max[off + tid] : -INFINITY;
    float s = (tid < p.num_chunks) ? part_sum[off + tid] : 0.0f;

    threadgroup float tg_m[64];
    threadgroup float tg_s[64];
    tg_m[tid] = m;
    tg_s[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float m_tot = -INFINITY;
        for (uint c = 0u; c < p.num_chunks; ++c) {
            m_tot = max(m_tot, tg_m[c]);
        }
        float s_tot = 0.0f;
        if (isfinite(m_tot)) {
            for (uint c = 0u; c < p.num_chunks; ++c) {
                if (isfinite(tg_m[c]) && tg_s[c] > 0.0f) {
                    s_tot += tg_s[c] * precise::exp(tg_m[c] - m_tot);
                }
            }
        }
        out_max[r] = m_tot;
        out_sum[r] = s_tot;
    }
}

// ============================================================================
// 3. Exact GPU Filtering (top_k -> top_p -> min_p) via SLC-Resident Order-Key Bit Descent
//    Masks excluded tokens in `work_logits` to -INFINITY, preserving lowest-id tie order.
// ============================================================================
// IEEE-754 monotone order key: float order == unsigned key order (negatives reversed, positives above them).
static inline float dyn_samp_from_order_key(uint key) {
    return as_type<float>((key & 0x80000000u) != 0u ? (key & 0x7FFFFFFFu) : ~key);
}
constant constexpr uint kDynSampKeyNegInf = 0x007FFFFFu;  // order key of -inf; lower keys are NaNs
constant constexpr uint kDynSampKeyPosInf = 0xFF800000u;  // order key of +inf; higher keys are NaNs

// Threadgroup reductions over the 256-thread (8 x 32) filter group.
static inline float dyn_samp_tg_sum(float v, threadgroup float* tg, uint tid, uint sg_id, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) tg[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (tid < 8u) ? tg[tid] : 0.0f;
    t = simd_sum(t);
    if (tid == 0u) tg[0] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    t = tg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

static inline uint dyn_samp_tg_sum_u(uint v, threadgroup uint* tg, uint tid, uint sg_id, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) tg[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = (tid < 8u) ? tg[tid] : 0u;
    t = simd_sum(t);
    if (tid == 0u) tg[0] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    t = tg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// Mask everything strictly below `tau` (scaled), keeping of the exact ties at `tau` only the `allow_eq` lowest ids.
static inline void dyn_samp_cut_row(
    device float*      row,
    uint               vocab_size,
    float              inv_temp,
    float              tau,
    uint               allow_eq,
    threadgroup uint*  tg_u,
    threadgroup uint*  tg_eq_cutoff,
    uint               tid,
    uint               sg_id,
    uint               lane) {

    // Parallel 256-thread scan for the id bound of the `allow_eq`-th tie.
    if (tid == 0u) tg_eq_cutoff[0] = (allow_eq == 0u) ? 0u : vocab_size;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (allow_eq != 0u) {
        uint running = 0u;
        for (uint base = 0u; base < vocab_size; base += 256u) {
            const uint i = base + tid;
            const uint eq = (i < vocab_size && isfinite(row[i]) && (row[i] * inv_temp) == tau) ? 1u : 0u;
            const uint sg_inc = simd_prefix_inclusive_sum(eq);
            const uint sg_tot = simd_broadcast(sg_inc, 31u);
            if (lane == 0u) tg_u[sg_id] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_off = 0u;
            for (uint s = 0u; s < sg_id; ++s) sg_off += tg_u[s];
            uint blk_tot = 0u;
            for (uint s = 0u; s < 8u; ++s) blk_tot += tg_u[s];
            if (eq != 0u && (running + sg_off + sg_inc) == allow_eq) {
                tg_eq_cutoff[0] = i + 1u;
            }
            running += blk_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (running >= allow_eq) break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eq_cutoff = tg_eq_cutoff[0];
    for (uint i = tid; i < vocab_size; i += 256u) {
        float v = row[i];
        if (isfinite(v)) {
            float vs = v * inv_temp;
            if (vs < tau || (vs == tau && i >= eq_cutoff)) {
                row[i] = -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Stage order matches `armature::cache::build_target_dist`: top_k, then top_p against the mass that survives top_k,
// then min_p (clamped to [0, 1], so the maximum always survives).
static inline void dyn_samp_filter_row(
    device float*       row,
    uint                vocab_size,
    float               m_scaled,
    float               s_tot,
    float               inv_temp,
    float               min_p,
    float               top_p,
    int                 top_k,
    threadgroup float*  tg_f,
    threadgroup uint*   tg_u,
    threadgroup uint*   tg_eq_cutoff,
    uint                tid,
    uint                sg_id,
    uint                lane) {

    if (!isfinite(m_scaled) || s_tot <= 0.0f) return;

    // Step 1: exact top_k. tau_k = the largest value with at least top_k entries >= it (32-step order-key descent).
    if (top_k > 0 && uint(top_k) < vocab_size) {
        uint n_finite = 0u;
        for (uint i = tid; i < vocab_size; i += 256u) {
            if (isfinite(row[i])) ++n_finite;
        }
        n_finite = dyn_samp_tg_sum_u(n_finite, tg_u, tid, sg_id, lane);
        if (n_finite > uint(top_k)) {
            uint key = 0u;
            for (int bit = 31; bit >= 0; --bit) {
                const uint cand = key | (1u << uint(bit));
                if (cand > kDynSampKeyPosInf) continue;
                if (cand > kDynSampKeyNegInf) {
                    const float t = dyn_samp_from_order_key(cand);
                    uint cnt = 0u;
                    for (uint i = tid; i < vocab_size; i += 256u) {
                        float v = row[i];
                        if (isfinite(v) && (v * inv_temp) >= t) ++cnt;
                    }
                    if (dyn_samp_tg_sum_u(cnt, tg_u, tid, sg_id, lane) < uint(top_k)) continue;
                }
                key = cand;
            }
            const float tau_k = dyn_samp_from_order_key(key);
            uint gt_cnt = 0u;
            for (uint i = tid; i < vocab_size; i += 256u) {
                float v = row[i];
                if (isfinite(v) && (v * inv_temp) > tau_k) ++gt_cnt;
            }
            gt_cnt = dyn_samp_tg_sum_u(gt_cnt, tg_u, tid, sg_id, lane);
            const uint allow_eq = (uint(top_k) > gt_cnt) ? (uint(top_k) - gt_cnt) : 0u;
            dyn_samp_cut_row(row, vocab_size, inv_temp, tau_k, allow_eq, tg_u, tg_eq_cutoff, tid, sg_id, lane);
        }
    }

    // Step 2: exact top_p (nucleus) over the top_k survivors, before any min_p masking.
    if (top_p > 0.0f && top_p < 1.0f) {
        float z_part = 0.0f;
        for (uint i = tid; i < vocab_size; i += 256u) {
            float v = row[i];
            if (isfinite(v)) {
                const float vs = v * inv_temp;
                z_part += (vs >= m_scaled) ? 1.0f : precise::exp(vs - m_scaled);
            }
        }
        const float z_tot = dyn_samp_tg_sum(z_part, tg_f, tid, sg_id, lane);
        if (z_tot > 0.0f) {
            // Error-free product top_p * z_tot = tm_hi + tm_lo so tie counts match double-precision CPU.
            const float tm_hi = top_p * z_tot;
            const float tm_lo = fma(top_p, z_tot, -tm_hi);
            uint key = 0u;
            for (int bit = 31; bit >= 0; --bit) {
                const uint cand = key | (1u << uint(bit));
                if (cand > kDynSampKeyPosInf) continue;
                if (cand > kDynSampKeyNegInf) {
                    const float t = dyn_samp_from_order_key(cand);
                    float mass = 0.0f;
                    for (uint i = tid; i < vocab_size; i += 256u) {
                        float v = row[i];
                        if (isfinite(v)) {
                            const float vs = v * inv_temp;
                            if (vs >= t) mass += (vs >= m_scaled) ? 1.0f : precise::exp(vs - m_scaled);
                        }
                    }
                    const float m_sum = dyn_samp_tg_sum(mass, tg_f, tid, sg_id, lane);
                    if (!((m_sum > tm_hi) || (m_sum == tm_hi && tm_lo <= 0.0f))) continue;
                }
                key = cand;
            }
            // The nucleus ends inside the ties at tau_p: keep just enough of them (lowest ids) to reach the target.
            const float tau_p = min(dyn_samp_from_order_key(key), m_scaled);
            float above = 0.0f;
            uint  n_eq  = 0u;
            for (uint i = tid; i < vocab_size; i += 256u) {
                float v = row[i];
                if (isfinite(v)) {
                    const float vs = v * inv_temp;
                    if (vs > tau_p) above += (vs >= m_scaled) ? 1.0f : precise::exp(vs - m_scaled);
                    else if (vs == tau_p) ++n_eq;
                }
            }
            above = dyn_samp_tg_sum(above, tg_f, tid, sg_id, lane);
            n_eq  = dyn_samp_tg_sum_u(n_eq, tg_u, tid, sg_id, lane);
            const float w_tau = (tau_p >= m_scaled) ? 1.0f : precise::exp(tau_p - m_scaled);
            uint allow_eq = n_eq;
            if (w_tau > 0.0f) {
                const float diff_hi = tm_hi - above;
                if (diff_hi < 0.0f || (diff_hi == 0.0f && tm_lo <= 0.0f)) {
                    allow_eq = 1u;
                } else {
                    const float q = floor(diff_hi / w_tau);
                    const float r = fma(-q, w_tau, diff_hi) + tm_lo;
                    const float need = q + ((r > 0.0f) ? 1.0f : 0.0f);
                    allow_eq = (need >= float(n_eq)) ? n_eq : uint(max(need, 1.0f));
                }
            }
            dyn_samp_cut_row(row, vocab_size, inv_temp, tau_p, allow_eq, tg_u, tg_eq_cutoff, tid, sg_id, lane);
        }
    }

    // Step 3: min_p, relative to the maximum (which every earlier stage keeps).
    if (min_p > 0.0f) {
        const float min_p_cut = m_scaled + precise::log(min(min_p, 1.0f));
        for (uint i = tid; i < vocab_size; i += 256u) {
            float v = row[i];
            if (isfinite(v) && (v * inv_temp) < min_p_cut) row[i] = -INFINITY;
        }
    }
}

kernel void dynamo_samp_filter_logits(
    device float*                 work_logits [[buffer(0)]],
    device const float*           row_max     [[buffer(1)]], // scaled max_l * inv_temp
    device const float*           row_sum     [[buffer(2)]],
    constant SamplerFilterParams& p           [[buffer(3)]],
    uint                          r           [[threadgroup_position_in_grid]],
    uint                          tid         [[thread_index_in_threadgroup]],
    uint                          sg_id       [[simdgroup_index_in_threadgroup]],
    uint                          lane        [[thread_index_in_simdgroup]]) {

    if (r >= p.num_rows) return;
    threadgroup float tg_f[8];
    threadgroup uint  tg_u[8];
    threadgroup uint  tg_eq_cutoff[1];
    dyn_samp_filter_row(work_logits + ulong(r) * p.vocab_size, p.vocab_size,
                        row_max[r], row_sum[r], p.inv_temp, p.min_p, p.top_p, p.top_k,
                        tg_f, tg_u, tg_eq_cutoff, tid, sg_id, lane);
}

// ============================================================================
// 4. Parallel Greedy Argmax & Keyed Philox4x32-10 Gumbel-Max Reduction
// ============================================================================
kernel void dynamo_samp_pick_stage1(
    device const float*         work_logits [[buffer(0)]],
    device float*               part_vals   [[buffer(1)]], // [R, num_chunks]
    device int*                 part_ids    [[buffer(2)]], // [R, num_chunks]
    constant SamplerPickParams& p           [[buffer(3)]],
    uint2                       tg_id       [[threadgroup_position_in_grid]],
    uint                        tid         [[thread_index_in_threadgroup]],
    uint                        sg_id       [[simdgroup_index_in_threadgroup]],
    uint                        lane        [[thread_index_in_simdgroup]]) {

    const uint chunk = tg_id.x;
    const uint r     = tg_id.y;
    if (chunk >= p.num_chunks || r >= p.num_rows) return;

    const uint chunk_sz = (p.vocab_size + p.num_chunks - 1u) / p.num_chunks;
    const uint lo = chunk * chunk_sz;
    const uint hi = min(lo + chunk_sz, p.vocab_size);
    device const float* row = work_logits + ulong(r) * p.vocab_size;

    const uint  abs_pos = p.pos0 + r;
    const uint2 key     = uint2(p.seed_lo, p.seed_hi);

    float best_v = -INFINITY;
    int   best_i = 0x7FFFFFFF;

    const bool row_ig_eos = (r < 32u)
        ? (((p.ignore_eos_mask >> r) & 1u) != 0u)
        : ((r < 64u) ? (((p.pad0 >> (r - 32u)) & 1u) != 0u) : false);

    for (uint i = lo + tid; i < hi; i += 256u) {
        if (p.suppress_id >= 0 && r == p.suppress_row && int(i) == p.suppress_id) continue;
        if (row_ig_eos && int(i) == p.eos_token_id) continue;
        float v = row[i];
        if (!isfinite(v)) continue;
        if (p.softcap > 0.0f) {
            v = dyn_samp_softcap(v, p.softcap);
        }
        float score = v;
        if (p.is_sampled != 0u) {
            score = v * p.inv_temp + dyn_samp_gumbel(i, abs_pos, p.stream_tag, key);
        }
        if (dyn_samp_better(score, int(i), best_v, best_i)) {
            best_v = score;
            best_i = int(i);
        }
    }

    // Exact SIMD xor-shuffle reduction preserving lowest-id tie break
    for (uint off = 16u; off > 0u; off >>= 1) {
        float pv = simd_shuffle_xor(best_v, off);
        int   pi = simd_shuffle_xor(best_i, off);
        if (dyn_samp_better(pv, pi, best_v, best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }

    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];
    if (lane == 0u) {
        tg_v[sg_id] = best_v;
        tg_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = -INFINITY;
        int   bi = 0;
        bool  any = false;
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_i[s] != 0x7FFFFFFF && (!any || dyn_samp_better(tg_v[s], tg_i[s], bv, bi))) {
                bv = tg_v[s];
                bi = tg_i[s];
                any = true;
            }
        }
        const ulong out_off = ulong(r) * p.num_chunks + chunk;
        part_vals[out_off] = any ? bv : -INFINITY;
        part_ids[out_off]  = any ? bi : 0x7FFFFFFF;
    }
}

kernel void dynamo_samp_pick_stage2(
    device const float*         part_vals   [[buffer(0)]],
    device const int*           part_ids    [[buffer(1)]],
    device int*                 sampled_ids [[buffer(2)]], // [R]
    constant SamplerPickParams& p           [[buffer(3)]],
    uint                        r           [[threadgroup_position_in_grid]],
    uint                        tid         [[thread_index_in_threadgroup]]) {

    if (r >= p.num_rows) return;
    if (tid != 0u) return;

    const ulong off = ulong(r) * p.num_chunks;
    float bv = -INFINITY;
    int   bi = 0;
    bool  any = false;
    for (uint c = 0u; c < p.num_chunks; ++c) {
        int   ci = part_ids[off + c];
        float cv = part_vals[off + c];
        if (ci != 0x7FFFFFFF && (!any || dyn_samp_better(cv, ci, bv, bi))) {
            bv  = cv;
            bi  = ci;
            any = true;
        }
    }
    sampled_ids[r] = any ? bi : 0;
}

// ============================================================================
// 5. Speculative Verify & TokenFeedbackSlot Writer (Greedy / Match / Prob-Reject)
// ============================================================================
kernel void dynamo_samp_verify_and_emit(
    device const float*           work_logits  [[buffer(0)]], // [R, vocab_size] (post softcap+filter)
    device const float*           row_max      [[buffer(1)]], // [R] (for Mode B prob reject)
    device const float*           row_sum      [[buffer(2)]], // [R]
    device const int*             sampled_ids  [[buffer(3)]], // [R] (greedy or Gumbel-max draws)
    device const int*             draft_ids    [[buffer(4)]], // [R-1]
    device const float*           draft_probs  [[buffer(5)]], // [R-1]
    device DynamoTokenFeedbackSlot* out_slot   [[buffer(6)]],
    constant SamplerVerifyParams& p            [[buffer(7)]],
    uint                          tid          [[thread_index_in_threadgroup]],
    uint                          sg_id        [[simdgroup_index_in_threadgroup]],
    uint                          lane         [[thread_index_in_simdgroup]]) {

    threadgroup DynamoTokenFeedbackSlot tg_slot;
    threadgroup uint  tg_resamp_meta[2]; // [0]=need_resamp, [1]=resamp_row
    threadgroup int   tg_resamp_excl[1];
    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];

    if (tid == 0u) {
        for (uint i = 0u; i < 8u; ++i) tg_slot.token_ids[i] = 0;
        tg_slot.num_emitted      = 0u;
        tg_slot.seq_id           = 0u;
        tg_slot.step_index       = p.pos0;
        tg_slot.flags            = 0u;
        tg_slot.gpu_timestamp_ns = 0ul;
        tg_slot._pad             = 0ul;
        tg_resamp_meta[0]        = 0u;
        tg_resamp_meta[1]        = 0u;
        tg_resamp_excl[0]        = -1;

        const uint R = min(p.num_rows, 8u);
        if (p.is_verify_step == 0u || R <= 1u) {
            int tok = sampled_ids[0];
            tg_slot.token_ids[0] = tok;
            tg_slot.num_emitted  = 1u;
        } else {
            const uint K = R - 1u;
            uint accepted = 0u;
            if (p.use_prob_reject == 0u) {
                while (accepted < K && sampled_ids[accepted] == draft_ids[accepted]) {
                    tg_slot.token_ids[accepted] = draft_ids[accepted];
                    ++accepted;
                }
                tg_slot.token_ids[accepted] = sampled_ids[accepted];
                tg_slot.num_emitted = accepted + 1u;
            } else {
                const uint2 key = uint2(p.seed_lo, p.seed_hi);
                bool rejected = false;
                for (uint r = 0u; r < K; ++r) {
                    const int d = draft_ids[r];
                    float p_d = 0.0f;
                    if (d >= 0 && uint(d) < p.vocab_size && isfinite(row_max[r]) && row_sum[r] > 0.0f) {
                        float lv = work_logits[ulong(r) * p.vocab_size + uint(d)];
                        if (isfinite(lv)) {
                            p_d = precise::exp(lv * p.inv_temp - row_max[r]) / row_sum[r];
                        }
                    }
                    const float q_d = max(draft_probs[r], 1e-30f);
                    const float ratio = min(1.0f, p_d / q_d);
                    const float u = dyn_samp_uniform(p.pos0 + r, r, key);
                    if (u < ratio) {
                        tg_slot.token_ids[accepted] = d;
                        ++accepted;
                    } else {
                        int res_tok = sampled_ids[r];
                        if (res_tok == d) {
                            tg_resamp_meta[0] = 1u;
                            tg_resamp_meta[1] = r;
                            tg_resamp_excl[0] = d;
                        }
                        tg_slot.token_ids[accepted] = res_tok;
                        tg_slot.num_emitted = accepted + 1u;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    tg_slot.token_ids[accepted] = sampled_ids[K];
                    tg_slot.num_emitted = accepted + 1u;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread residual resample over all vocab tokens excluding rejected draft `d`
    if (tg_resamp_meta[0] != 0u) {
        const uint  r   = tg_resamp_meta[1];
        const int   d   = tg_resamp_excl[0];
        const uint2 key = uint2(p.seed_lo, p.seed_hi);
        device const float* row = work_logits + ulong(r) * p.vocab_size;

        float best_s = -INFINITY;
        int   best_i = 0x7FFFFFFF;
        for (uint i = tid; i < p.vocab_size; i += 256u) {
            if (int(i) == d) continue;
            float lv = row[i];
            if (!isfinite(lv)) continue;
            float sc = lv * p.inv_temp + dyn_samp_gumbel(i, p.pos0 + r, 2u, key);
            if (dyn_samp_better(sc, int(i), best_s, best_i)) {
                best_s = sc;
                best_i = int(i);
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float pv = simd_shuffle_xor(best_s, off);
            int   pi = simd_shuffle_xor(best_i, off);
            if (dyn_samp_better(pv, pi, best_s, best_i)) {
                best_s = pv;
                best_i = pi;
            }
        }
        if (lane == 0u) {
            tg_v[sg_id] = best_s;
            tg_i[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -INFINITY;
            int   bi = d;
            bool  any = false;
            for (uint s = 0u; s < 8u; ++s) {
                if (tg_i[s] != 0x7FFFFFFF && (!any || dyn_samp_better(tg_v[s], tg_i[s], bv, bi))) {
                    bv = tg_v[s];
                    bi = tg_i[s];
                    any = true;
                }
            }
            tg_slot.token_ids[r] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint emitted = tg_slot.num_emitted;
        if (p.ignore_eos == 0u) {
            for (uint i = 0u; i < emitted; ++i) {
                if (tg_slot.token_ids[i] == p.eos_token_id) {
                    emitted = i + 1u;
                    tg_slot.flags |= 1u;
                    break;
                }
            }
        }
        tg_slot.num_emitted = emitted;
        tg_slot.flags |= 2u; // ready
        *out_slot = tg_slot;
    }
}

// Extended Speculative Verify & TokenFeedbackSlot + ext_tokens[16] Writer (`R <= 16`)
// Used when K > 7 (DFlash2 K=8..15 -> R=9..16) without modifying frozen TokenFeedbackSlot!
kernel void dynamo_samp_verify_and_emit_ext(
    device const float*             work_logits  [[buffer(0)]], // [R, vocab_size]
    device const float*             row_max      [[buffer(1)]], // [R]
    device const float*             row_sum      [[buffer(2)]], // [R]
    device const int*               sampled_ids  [[buffer(3)]], // [R]
    device const int*               draft_ids    [[buffer(4)]], // [R-1]
    device const float*             draft_probs  [[buffer(5)]], // [R-1]
    device DynamoTokenFeedbackSlot* out_slot     [[buffer(6)]],
    device int*                     out_ext      [[buffer(7)]], // [16] I32
    constant SamplerVerifyParams&   p            [[buffer(8)]],
    uint                            tid          [[thread_index_in_threadgroup]],
    uint                            sg_id        [[simdgroup_index_in_threadgroup]],
    uint                            lane         [[thread_index_in_simdgroup]]) {

    threadgroup DynamoTokenFeedbackSlot tg_slot;
    threadgroup int   tg_tokens[16];
    threadgroup uint  tg_num_emitted;
    threadgroup uint  tg_resamp_meta[2];
    threadgroup int   tg_resamp_excl[1];
    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];

    if (tid == 0u) {
        for (uint i = 0u; i < 8u; ++i) tg_slot.token_ids[i] = 0;
        for (uint i = 0u; i < 16u; ++i) tg_tokens[i] = 0;
        tg_num_emitted           = 0u;
        tg_slot.num_emitted      = 0u;
        tg_slot.seq_id           = 0u;
        tg_slot.step_index       = p.pos0;
        tg_slot.flags            = 0u;
        tg_slot.gpu_timestamp_ns = 0ul;
        tg_slot._pad             = 0ul;
        tg_resamp_meta[0]        = 0u;
        tg_resamp_meta[1]        = 0u;
        tg_resamp_excl[0]        = -1;

        const uint R = min(p.num_rows, 16u);
        if (p.is_verify_step == 0u || R <= 1u) {
            tg_tokens[0]   = sampled_ids[0];
            tg_num_emitted = 1u;
        } else {
            const uint K = R - 1u;
            uint accepted = 0u;
            if (p.use_prob_reject == 0u) {
                while (accepted < K && sampled_ids[accepted] == draft_ids[accepted]) {
                    tg_tokens[accepted] = draft_ids[accepted];
                    ++accepted;
                }
                tg_tokens[accepted] = sampled_ids[accepted];
                tg_num_emitted = accepted + 1u;
            } else {
                const uint2 key = uint2(p.seed_lo, p.seed_hi);
                bool rejected = false;
                for (uint r = 0u; r < K; ++r) {
                    const int d = draft_ids[r];
                    float p_d = 0.0f;
                    if (d >= 0 && uint(d) < p.vocab_size && isfinite(row_max[r]) && row_sum[r] > 0.0f) {
                        float lv = work_logits[ulong(r) * p.vocab_size + uint(d)];
                        if (isfinite(lv)) {
                            p_d = precise::exp(lv * p.inv_temp - row_max[r]) / row_sum[r];
                        }
                    }
                    const float q_d = max(draft_probs[r], 1e-30f);
                    const float ratio = min(1.0f, p_d / q_d);
                    const float u = dyn_samp_uniform(p.pos0 + r, r, key);
                    if (u < ratio) {
                        tg_tokens[accepted] = d;
                        ++accepted;
                    } else {
                        int res_tok = sampled_ids[r];
                        if (res_tok == d) {
                            tg_resamp_meta[0] = 1u;
                            tg_resamp_meta[1] = r;
                            tg_resamp_excl[0] = d;
                        }
                        tg_tokens[accepted] = res_tok;
                        tg_num_emitted = accepted + 1u;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    tg_tokens[accepted] = sampled_ids[K];
                    tg_num_emitted = accepted + 1u;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_resamp_meta[0] != 0u) {
        const uint  r   = tg_resamp_meta[1];
        const int   d   = tg_resamp_excl[0];
        const uint2 key = uint2(p.seed_lo, p.seed_hi);
        device const float* row = work_logits + ulong(r) * p.vocab_size;

        float best_s = -INFINITY;
        int   best_i = 0x7FFFFFFF;
        for (uint i = tid; i < p.vocab_size; i += 256u) {
            if (int(i) == d) continue;
            float lv = row[i];
            if (!isfinite(lv)) continue;
            float sc = lv * p.inv_temp + dyn_samp_gumbel(i, p.pos0 + r, 2u, key);
            if (dyn_samp_better(sc, int(i), best_s, best_i)) {
                best_s = sc;
                best_i = int(i);
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float pv = simd_shuffle_xor(best_s, off);
            int   pi = simd_shuffle_xor(best_i, off);
            if (dyn_samp_better(pv, pi, best_s, best_i)) {
                best_s = pv;
                best_i = pi;
            }
        }
        if (lane == 0u) {
            tg_v[sg_id] = best_s;
            tg_i[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -INFINITY;
            int   bi = d;
            bool  any = false;
            for (uint s = 0u; s < 8u; ++s) {
                if (tg_i[s] != 0x7FFFFFFF && (!any || dyn_samp_better(tg_v[s], tg_i[s], bv, bi))) {
                    bv = tg_v[s];
                    bi = tg_i[s];
                    any = true;
                }
            }
            tg_tokens[r] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint emitted = tg_num_emitted;
        if (p.ignore_eos == 0u) {
            for (uint i = 0u; i < emitted; ++i) {
                if (tg_tokens[i] == p.eos_token_id) {
                    emitted = i + 1u;
                    tg_slot.flags |= 1u;
                    break;
                }
            }
        }
        for (uint i = 0u; i < 8u && i < emitted; ++i) {
            tg_slot.token_ids[i] = tg_tokens[i];
        }
        for (uint i = 0u; i < emitted; ++i) {
            out_ext[i] = tg_tokens[i];
        }
        tg_slot.num_emitted = emitted;
        tg_slot.flags |= 2u; // ready
        *out_slot = tg_slot;
    }
}

// Exact Lossless Mode B Verification (`min(1, p(d)/q(d))`, on reject exact `norm(max(0, p - q))`
// over full vocabulary minus the draft candidate distribution q!). Supports R = 2..16.
kernel void dynamo_samp_verify_mode_b(
    device const float*             work_logits    [[buffer(0)]],
    device const float*             row_max        [[buffer(1)]],
    device const float*             row_sum        [[buffer(2)]],
    device const int*               sampled_ids    [[buffer(3)]],
    device const int*               draft_ids      [[buffer(4)]],
    device const float*             draft_probs    [[buffer(5)]],
    device const int*               cand_ids       [[buffer(6)]], // [R-1, cand_stride]
    device const float*             cand_probs     [[buffer(7)]], // [R-1, cand_stride]
    device DynamoTokenFeedbackSlot* out_slot       [[buffer(8)]],
    device int*                     out_ext_tokens [[buffer(9)]],
    constant SamplerVerifyParams&   p              [[buffer(10)]],
    uint                            tid            [[thread_index_in_threadgroup]],
    uint                            lane           [[thread_index_in_simdgroup]],
    uint                            sg_id          [[simdgroup_index_in_threadgroup]]) {

    constexpr uint kBitWords = 6256u; // 6256 * 32 = 200,192 >= kVocabSizeReal (200,058)
    threadgroup int   tg_tokens[16];
    threadgroup uint  tg_num_emitted;
    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];
    threadgroup uint  tg_resamp_meta[2];
    threadgroup int   tg_cids[32];
    threadgroup float tg_cprobs[32];
    threadgroup uint  tg_mask[kBitWords];
    threadgroup uint  tg_any_oob;

    const uint R = min(p.num_rows, 16u);
    const uint S = min(p.cand_stride, 32u);

    if (tid == 0u) {
        for (uint i = 0u; i < 16u; ++i) tg_tokens[i] = -1;
        tg_num_emitted    = 0u;
        tg_resamp_meta[0] = 0u;
        tg_resamp_meta[1] = 0u;
        tg_any_oob        = 0u;

        if (p.is_verify_step == 0u || R <= 1u) {
            tg_tokens[0]   = sampled_ids[0];
            tg_num_emitted = 1u;
        } else {
            const uint K = R - 1u;
            uint accepted = 0u;
            const uint2 key = uint2(p.seed_lo, p.seed_hi);
            bool rejected = false;
            for (uint r = 0u; r < K; ++r) {
                const int d = draft_ids[r];
                float p_d = 0.0f;
                if (d >= 0 && uint(d) < p.vocab_size && isfinite(row_max[r]) && row_sum[r] > 0.0f) {
                    const float lv = work_logits[ulong(r) * p.vocab_size + uint(d)];
                    if (isfinite(lv)) {
                        p_d = precise::exp(lv * p.inv_temp - row_max[r]) / row_sum[r];
                    }
                }
                float q_d = 0.0f;
                if (S > 0u) {
                    const ulong base = ulong(p.row_offset + r) * p.cand_stride;
                    for (uint j = 0u; j < S; ++j) {
                        if (cand_ids[base + j] == d) {
                            q_d += max(0.0f, cand_probs[base + j]);
                        }
                    }
                } else {
                    q_d = max(0.0f, draft_probs[r]);
                }
                const float ratio = (q_d > 0.0f) ? min(1.0f, p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
                const float u = dyn_samp_uniform(p.pos0 + r, r, key);
                if (u < ratio) {
                    tg_tokens[accepted] = d;
                    ++accepted;
                } else {
                    tg_resamp_meta[0] = 1u;
                    tg_resamp_meta[1] = r;
                    tg_num_emitted = accepted + 1u;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                tg_tokens[accepted] = sampled_ids[K];
                tg_num_emitted = accepted + 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread exact residual sample from norm(max(0, p - q))
    if (tg_resamp_meta[0] != 0u) {
        const uint  r        = tg_resamp_meta[1];
        const float rmax     = row_max[r];
        const float rsum     = row_sum[r];
        const float inv_rsum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        const float log_rsum = (rsum > 0.0f) ? precise::log(rsum) : 0.0f;
        const uint2 key      = uint2(p.seed_lo, p.seed_hi);
        device const float* row = work_logits + ulong(r) * p.vocab_size;

        for (uint w = tid; w < kBitWords; w += 256u) {
            tg_mask[w] = 0u;
        }
        if (tid < S) {
            const ulong base = ulong(p.row_offset + r) * p.cand_stride;
            tg_cids[tid]   = cand_ids[base + tid];
            tg_cprobs[tid] = max(0.0f, cand_probs[base + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            if (S == 0u) {
                const int d = draft_ids[r];
                tg_cids[0]   = d;
                tg_cprobs[0] = max(0.0f, draft_probs[r]);
                if (d >= 0) {
                    if (uint(d) < kBitWords * 32u) {
                        tg_mask[uint(d) >> 5] |= (1u << (uint(d) & 31u));
                    } else {
                        tg_any_oob = 1u;
                    }
                }
            } else {
                for (uint j = 0u; j < S; ++j) {
                    const int cid = tg_cids[j];
                    if (cid >= 0) {
                        if (uint(cid) < kBitWords * 32u) {
                            tg_mask[uint(cid) >> 5] |= (1u << (uint(cid) & 31u));
                        } else {
                            tg_any_oob = 1u;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint S_eff = (S > 0u) ? S : 1u;
        float best_s = -INFINITY;
        int   best_i = 0x7FFFFFFF;
        for (uint i = tid; i < p.vocab_size; i += 256u) {
            const float lv = row[i];
            if (!isfinite(lv)) continue;

            const bool check_q = (i < kBitWords * 32u)
                                   ? ((tg_mask[i >> 5] & (1u << (i & 31u))) != 0u)
                                   : (tg_any_oob != 0u);
            float log_w = (lv * p.inv_temp - rmax) - log_rsum;
            if (check_q) {
                float q_i = 0.0f;
                for (uint j = 0u; j < S_eff; ++j) {
                    if (tg_cids[j] == int(i)) q_i += tg_cprobs[j];
                }
                if (q_i > 0.0f) {
                    const float p_i = precise::exp(lv * p.inv_temp - rmax) * inv_rsum;
                    const float w_i = p_i - q_i;
                    if (w_i <= 0.0f) continue;
                    log_w = precise::log(w_i);
                }
            }
            const float sc = log_w + dyn_samp_gumbel(i, p.pos0 + r, 3u, key);
            if (dyn_samp_better(sc, int(i), best_s, best_i)) {
                best_s = sc;
                best_i = int(i);
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float pv = simd_shuffle_xor(best_s, off);
            const int   pi = simd_shuffle_xor(best_i, off);
            if (dyn_samp_better(pv, pi, best_s, best_i)) {
                best_s = pv;
                best_i = pi;
            }
        }
        if (lane == 0u) {
            tg_v[sg_id] = best_s;
            tg_i[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv  = -INFINITY;
            int   bi  = 0x7FFFFFFF;
            bool  any = false;
            for (uint s = 0u; s < 8u; ++s) {
                if (tg_i[s] != 0x7FFFFFFF && (!any || dyn_samp_better(tg_v[s], tg_i[s], bv, bi))) {
                    bv  = tg_v[s];
                    bi  = tg_i[s];
                    any = true;
                }
            }
            tg_tokens[r] = any ? bi : sampled_ids[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint emitted = tg_num_emitted;
        bool eos_hit = false;
        if (p.ignore_eos == 0u) {
            for (uint i = 0u; i < emitted; ++i) {
                if (tg_tokens[i] == p.eos_token_id) {
                    emitted = i + 1u;
                    eos_hit = true;
                    break;
                }
            }
        }
        DynamoTokenFeedbackSlot s;
        for (uint i = 0u; i < 8u; ++i) {
            s.token_ids[i] = (i < emitted) ? tg_tokens[i] : -1;
        }
        s.num_emitted      = emitted;
        s.seq_id           = 0u;
        s.step_index       = p.pos0;
        s.flags            = (eos_hit ? 1u : 0u) | 2u;
        s.gpu_timestamp_ns = 0ul;
        s._pad             = 0ul;
        *out_slot          = s;
        if (R > 8u) {
            for (uint i = 0u; i < emitted; ++i) {
                out_ext_tokens[i] = tg_tokens[i];
            }
        }
    }
}

// Exact Lossless Multi-Branch Tree Speculative Verification (Greedy & Unbiased Mode B T>0).
// Grid: (1, 1, 1), TG: (256, 1, 1).
// At each node u with children c_0..c_{m-1} drawn without replacement from q(. | u) (Gumbel-Top-m):
//   - Tests each sibling c_j sequentially with exact residual target distribution p_res:
//     accept w.p. min(1, p_res(c_j) / q^(j)(c_j)), else update p_res <- norm(max(0, p_res - q^(j))).
//   - If all siblings rejected, draws bonus token from exact final p_res over full vocab!
kernel void dynamo_samp_verify_tree_mode_b(
    device const float*                 work_logits [[buffer(0)]],
    device const float*                 row_max     [[buffer(1)]],
    device const float*                 row_sum     [[buffer(2)]],
    device const int*                   sampled_ids [[buffer(3)]],
    device const DynamoTreeVerifyMeta*  meta        [[buffer(4)]],
    device const int*                   cand_ids    [[buffer(5)]], // [R, cand_stride]
    device const float*                 cand_probs  [[buffer(6)]], // [R, cand_stride]
    device DynamoTreeVerifyOutput*      out_tree    [[buffer(7)]],
    constant SamplerTreeVerifyParams&   p           [[buffer(8)]],
    uint                                tid         [[thread_index_in_threadgroup]],
    uint                                lane        [[thread_index_in_simdgroup]],
    uint                                sg_id       [[simdgroup_index_in_threadgroup]]) {

    constexpr uint kBitWords = 6256u; // 6256 * 32 = 200,192 >= kVocabSizeReal (200,058)
    threadgroup int   tg_tokens[16];
    threadgroup uint  tg_win_lanes[16];
    threadgroup uint  tg_acc;
    threadgroup uint  tg_num_emitted;
    threadgroup uint  tg_u;
    threadgroup uint  tg_done;
    threadgroup uint  tg_need_resamp;
    threadgroup uint  tg_resamp_u;
    threadgroup float tg_other_scale;
    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];
    threadgroup int   tg_cids[16];
    threadgroup float tg_q0[16];
    threadgroup float tg_cand_exp[16];
    threadgroup float tg_w_res[16];
    threadgroup uint  tg_mask[kBitWords];
    threadgroup uint  tg_any_oob;

    const uint R = clamp(p.num_rows, 1u, 16u);
    const uint S = min(p.cand_stride, 16u);

    if (tid == 0u) {
        for (uint i = 0u; i < 16u; ++i) {
            tg_tokens[i]    = -1;
            tg_win_lanes[i] = 0u;
        }
        tg_acc         = 0u;
        tg_num_emitted = 1u;
        tg_u           = 0u;
        tg_need_resamp = 0u;
        tg_resamp_u    = 0u;
        tg_other_scale = 1.0f;
        tg_any_oob     = 0u;

        if (p.is_sampled == 0u || R <= 1u) {
            uint u = 0u;
            uint acc = 0u;
            while (acc < 15u) {
                const int  t_star = sampled_ids[u];
                const uint m      = min(meta->child_count[u], 15u);
                int        hit_v  = -1;
                for (uint j = 0u; j < m; ++j) {
                    const int v = meta->children[u * 16u + j];
                    if (v > 0 && uint(v) < R && meta->token_ids[v] == t_star) {
                        hit_v = v;
                        break;
                    }
                }
                tg_tokens[acc] = t_star;
                if (hit_v < 0) {
                    break;
                }
                tg_win_lanes[acc + 1u] = uint(hit_v);
                ++acc;
                u = uint(hit_v);
            }
            if (acc == 15u) {
                tg_tokens[15] = sampled_ids[u];
            }
            tg_acc         = acc;
            tg_num_emitted = acc + 1u;
            tg_u           = u;
            tg_done        = 1u;
        } else {
            tg_done = 0u;
        }
    }

    for (uint iter = 0u; iter < 16u; ++iter) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) break;

        const uint u = tg_u;
        const uint m = min(meta->child_count[u], 15u);
        if (m == 0u) {
            if (tid == 0u) {
                tg_tokens[tg_acc] = sampled_ids[u];
                tg_num_emitted    = tg_acc + 1u;
                tg_done           = 1u;
            }
            continue;
        }

        for (uint w = tid; w < kBitWords; w += 256u) {
            tg_mask[w] = 0u;
        }
        if (tid < 16u) {
            if (S > 0u && tid < S) {
                const ulong base = ulong(u) * p.cand_stride;
                tg_cids[tid] = cand_ids[base + tid];
                tg_q0[tid]   = max(0.0f, cand_probs[base + tid]);
            } else {
                tg_cids[tid] = -1;
                tg_q0[tid]   = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            tg_any_oob = 0u;
            if (S == 0u) {
                for (uint j = 0u; j < m; ++j) {
                    const int v = meta->children[u * 16u + j];
                    if (v > 0 && uint(v) < R) {
                        tg_cids[j] = meta->token_ids[v];
                        tg_q0[j]   = max(0.0f, meta->node_probs[v]);
                    }
                }
            }
            for (uint j = 0u; j < 16u; ++j) {
                const int cid = tg_cids[j];
                if (cid >= 0) {
                    for (uint k = 0u; k < j; ++k) {
                        if (tg_cids[k] == cid) {
                            tg_q0[k]  += tg_q0[j];
                            tg_cids[j] = -1;
                            tg_q0[j]   = 0.0f;
                            break;
                        }
                    }
                }
            }
            for (uint j = 0u; j < 16u; ++j) {
                const int cid = tg_cids[j];
                if (cid >= 0) {
                    if (uint(cid) < kBitWords * 32u) {
                        tg_mask[uint(cid) >> 5] |= (1u << (uint(cid) & 31u));
                    } else {
                        tg_any_oob = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            const int   cid  = tg_cids[tid];
            const float rmax = row_max[u];
            const float rsum = row_sum[u];
            float ce = 0.0f;
            if (cid >= 0 && uint(cid) < p.vocab_size && isfinite(rmax) && rsum > 0.0f) {
                const float lv = work_logits[ulong(u) * p.vocab_size + uint(cid)];
                if (isfinite(lv)) {
                    ce = precise::exp(lv * p.inv_temp - rmax);
                }
            }
            tg_cand_exp[tid] = ce;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const float rmax     = row_max[u];
            const float rsum     = row_sum[u];
            const float inv_rsum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            float sum_cand_exp   = 0.0f;
            for (uint a = 0u; a < 16u; ++a) sum_cand_exp += tg_cand_exp[a];
            const float other_mass = (rsum > 0.0f) ? (max(0.0f, rsum - sum_cand_exp) * inv_rsum) : 0.0f;

            float w_res[16];
            bool  q_alive[16];
            float Q_rem = 0.0f;
            for (uint a = 0u; a < 16u; ++a) {
                w_res[a]   = tg_cand_exp[a] * inv_rsum;
                q_alive[a] = (tg_cids[a] >= 0) && (tg_q0[a] > 0.0f);
                if (q_alive[a]) Q_rem += tg_q0[a];
            }
            float other_scale = 1.0f;
            float Z_tot       = other_mass;
            for (uint a = 0u; a < 16u; ++a) Z_tot += w_res[a];

            bool accepted_child = false;
            uint next_u         = 0u;
            const uint2 key     = uint2(p.seed_lo, p.seed_hi);

            for (uint j = 0u; j < m; ++j) {
                const uint v = uint(meta->children[u * 16u + j]);
                if (v == 0u || v >= R) continue;
                const int  d = meta->token_ids[v];

                int a_d   = -1;
                int a_any = -1;
                for (uint a = 0u; a < 16u; ++a) {
                    if (tg_cids[a] == d) {
                        a_any = int(a);
                        if (q_alive[a]) {
                            a_d = int(a);
                            break;
                        }
                    }
                }

                float p_res_d = 0.0f;
                const float inv_Z = (Z_tot > 0.0f) ? (1.0f / Z_tot) : 0.0f;
                if (a_any >= 0) {
                    p_res_d = w_res[uint(a_any)] * inv_Z;
                } else if (d >= 0 && uint(d) < p.vocab_size && isfinite(rmax) && rsum > 0.0f) {
                    const float lv = work_logits[ulong(u) * p.vocab_size + uint(d)];
                    if (isfinite(lv)) {
                        p_res_d = (precise::exp(lv * p.inv_temp - rmax) * inv_rsum) * other_scale * inv_Z;
                    }
                }

                const float q_d = (a_d >= 0 && Q_rem > 0.0f)
                                    ? (tg_q0[uint(a_d)] / Q_rem)
                                    : max(meta->node_probs[v], 1e-30f);
                const float ratio = (q_d > 0.0f) ? min(1.0f, p_res_d / q_d) : ((p_res_d > 0.0f) ? 1.0f : 0.0f);
                const float unif  = dyn_samp_uniform(p.pos0 + meta->depth[u], v, key);
                if (unif < ratio) {
                    tg_tokens[tg_acc]             = d;
                    tg_win_lanes[tg_acc + 1u]     = v;
                    ++tg_acc;
                    next_u         = v;
                    accepted_child = true;
                    break;
                } else {
                    const float inv_Q = (Q_rem > 0.0f) ? (1.0f / Q_rem) : 0.0f;
                    other_scale *= inv_Z;
                    float new_Z = other_mass * other_scale;
                    for (uint a = 0u; a < 16u; ++a) {
                        const float q_a = q_alive[a] ? (tg_q0[a] * inv_Q) : 0.0f;
                        w_res[a] = max(0.0f, w_res[a] * inv_Z - q_a);
                        new_Z += w_res[a];
                    }
                    Z_tot = new_Z;
                    if (a_d >= 0) {
                        q_alive[uint(a_d)] = false;
                        Q_rem = 0.0f;
                        for (uint a = 0u; a < 16u; ++a) {
                            if (q_alive[a]) Q_rem += tg_q0[a];
                        }
                    }
                }
            }

            if (accepted_child) {
                tg_u           = next_u;
                tg_need_resamp = 0u;
                if (tg_acc >= 15u) {
                    tg_tokens[tg_acc] = sampled_ids[next_u];
                    tg_num_emitted    = tg_acc + 1u;
                    tg_done           = 1u;
                }
            } else {
                for (uint a = 0u; a < 16u; ++a) tg_w_res[a] = w_res[a];
                tg_other_scale = other_scale;
                tg_resamp_u    = u;
                tg_need_resamp = 1u;
                tg_done        = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_need_resamp != 0u) {
            const uint  ru       = tg_resamp_u;
            const float rmax     = row_max[ru];
            const float rsum     = row_sum[ru];
            const float log_rsum = (rsum > 0.0f) ? precise::log(rsum) : 0.0f;
            const bool  has_oth  = (tg_other_scale > 0.0f) && isfinite(rmax) && (rsum > 0.0f);
            const float log_oth  = has_oth ? precise::log(tg_other_scale) : -INFINITY;
            const uint2 key      = uint2(p.seed_lo, p.seed_hi);
            device const float* row = work_logits + ulong(ru) * p.vocab_size;

            float best_s = -INFINITY;
            int   best_i = 0x7FFFFFFF;
            for (uint i = tid; i < p.vocab_size; i += 256u) {
                const float lv = row[i];
                if (!isfinite(lv)) continue;

                const bool check_q = (i < kBitWords * 32u)
                                       ? ((tg_mask[i >> 5] & (1u << (i & 31u))) != 0u)
                                       : (tg_any_oob != 0u);
                float log_w = -INFINITY;
                bool  skip  = false;
                if (check_q) {
                    int a_hit = -1;
                    for (uint a = 0u; a < 16u; ++a) {
                        if (tg_cids[a] == int(i)) {
                            a_hit = int(a);
                            break;
                        }
                    }
                    if (a_hit >= 0) {
                        const float wr = tg_w_res[uint(a_hit)];
                        if (wr <= 0.0f) {
                            skip = true;
                        } else {
                            log_w = precise::log(wr);
                        }
                    } else if (!has_oth) {
                        skip = true;
                    } else {
                        log_w = ((lv * p.inv_temp - rmax) - log_rsum) + log_oth;
                    }
                } else {
                    if (!has_oth) {
                        skip = true;
                    } else {
                        log_w = ((lv * p.inv_temp - rmax) - log_rsum) + log_oth;
                    }
                }
                if (skip) continue;

                const float sc = log_w + dyn_samp_gumbel(i, p.pos0 + meta->depth[ru], 0x100u + ru, key);
                if (dyn_samp_better(sc, int(i), best_s, best_i)) {
                    best_s = sc;
                    best_i = int(i);
                }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float pv = simd_shuffle_xor(best_s, off);
                const int   pi = simd_shuffle_xor(best_i, off);
                if (dyn_samp_better(pv, pi, best_s, best_i)) {
                    best_s = pv;
                    best_i = pi;
                }
            }
            if (lane == 0u) {
                tg_v[sg_id] = best_s;
                tg_i[sg_id] = best_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv  = -INFINITY;
                int   bi  = 0x7FFFFFFF;
                bool  any = false;
                for (uint s = 0u; s < 8u; ++s) {
                    if (tg_i[s] != 0x7FFFFFFF && (!any || dyn_samp_better(tg_v[s], tg_i[s], bv, bi))) {
                        bv  = tg_v[s];
                        bi  = tg_i[s];
                        any = true;
                    }
                }
                tg_tokens[tg_acc] = any ? bi : sampled_ids[ru];
                tg_num_emitted    = tg_acc + 1u;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint emitted = min(tg_num_emitted, 16u);
        uint acc     = min(tg_acc, 15u);
        uint wlen    = acc + 1u;
        uint eos_hit = 0u;
        for (uint i = 0u; i < emitted; ++i) {
            const uint node_i = tg_win_lanes[i];
            const bool ig     = ((p.ignore_eos_mask >> min(node_i, 31u)) & 1u) != 0u;
            if (!ig && tg_tokens[i] == p.eos_token_id) {
                emitted = i + 1u;
                acc     = i;
                wlen    = i + 1u;
                eos_hit = 1u;
                break;
            }
        }
        for (uint i = 0u; i < 16u; ++i) {
            out_tree->emitted_tokens[i] = (i < emitted) ? tg_tokens[i] : -1;
            out_tree->win_lanes[i]      = (i < wlen) ? tg_win_lanes[i] : 0u;
        }
        out_tree->num_emitted  = emitted;
        out_tree->num_accepted = acc;
        out_tree->win_len      = wlen;
        out_tree->eos_hit      = eos_hit;
    }
}

// Batched Greedy Speculative Verify & TokenFeedbackSlot Writer (`grid = (B, 1, 1)`, 64T).
// Compares per-stream contiguous slices `[row_offset[b] .. row_offset[b] + row_count[b])` in ONE launch!
kernel void dynamo_samp_verify_and_emit_batch(
    device const int*               sampled_ids [[buffer(0)]], // [R_total]
    device const int*               draft_ids   [[buffer(1)]], // [R_total] (aligned to row_offset[b] + j)
    device DynamoTokenFeedbackSlot* out_slots   [[buffer(2)]], // [B]
    constant SamplerVerifyBatchParams& p        [[buffer(3)]],
    uint                            b           [[threadgroup_position_in_grid]],
    uint                            tid         [[thread_index_in_threadgroup]]) {

    if (b >= p.num_streams || tid != 0u) return;

    DynamoTokenFeedbackSlot slot;
    for (uint i = 0u; i < 8u; ++i) slot.token_ids[i] = 0;
    slot.num_emitted      = 0u;
    slot.seq_id           = b;
    slot.step_index       = p.pos0[b];
    slot.flags            = 0u;
    slot.gpu_timestamp_ns = 0ul;
    slot._pad             = 0ul;

    const uint off = p.row_offset[b];
    const uint r_b = min(max(p.row_count[b], 1u), 8u);
    const uint k_b = r_b - 1u;
    uint accepted = 0u;
    while (accepted < k_b && sampled_ids[off + accepted] == draft_ids[off + accepted]) {
        slot.token_ids[accepted] = draft_ids[off + accepted];
        ++accepted;
    }
    slot.token_ids[accepted] = sampled_ids[off + accepted];
    uint emitted = accepted + 1u;
    const bool ignore_eos = ((p.ignore_eos_mask >> min(b, 31u)) & 1u) != 0u;
    if (!ignore_eos) {
        for (uint i = 0u; i < emitted; ++i) {
            const uint gr = off + i;
            const bool row_ig = (gr < 32u)
                ? (((p.row_ignore_eos_mask_lo >> gr) & 1u) != 0u)
                : ((gr < 64u) ? (((p.row_ignore_eos_mask_hi >> (gr - 32u)) & 1u) != 0u) : false);
            if (!row_ig && slot.token_ids[i] == p.eos_token_id) {
                emitted = i + 1u;
                slot.flags |= 1u;
                break;
            }
        }
    }
    for (uint i = emitted; i < 8u; ++i) slot.token_ids[i] = 0;
    slot.num_emitted = emitted;
    slot.flags |= 2u;
    out_slots[b] = slot;
}

// ============================================================================
// 5b. v0.6.0 Batched Heterogeneous Zero-Bias Mode B + Greedy Verify (B<=16, R<=64)
// ============================================================================
kernel void dynamo_samp_softmax_stats_batch_s1(
    device const float*               work_logits [[buffer(0)]],
    device float*                     part_max    [[buffer(1)]], // [R, num_chunks]
    device float*                     part_sum    [[buffer(2)]], // [R, num_chunks]
    constant SamplerBatchModeBParams& p           [[buffer(3)]],
    uint2                             tg_id       [[threadgroup_position_in_grid]],
    uint                              tid         [[thread_index_in_threadgroup]],
    uint                              sg_id       [[simdgroup_index_in_threadgroup]],
    uint                              lane        [[thread_index_in_simdgroup]]) {

    const uint chunk = tg_id.x;
    const uint r     = tg_id.y;
    if (chunk >= p.num_chunks || r >= min(p.num_rows, 64u)) return;

    const uint b = min(p.row_stream[r], 15u);
    if (p.is_sampled[b] == 0u) {
        if (tid == 0u) {
            part_max[ulong(r) * p.num_chunks + chunk] = -INFINITY;
            part_sum[ulong(r) * p.num_chunks + chunk] = 0.0f;
        }
        return;
    }

    const float inv_temp = p.inv_temp[b];
    const uint  chunk_sz = (p.vocab_size + p.num_chunks - 1u) / p.num_chunks;
    const uint  lo = chunk * chunk_sz;
    const uint  hi = min(lo + chunk_sz, p.vocab_size);
    device const float* row = work_logits + ulong(r) * p.vocab_size;

    float local_m = -INFINITY;
    for (uint i = lo + tid; i < hi; i += 256u) {
        const float v = row[i];
        if (isfinite(v)) {
            local_m = max(local_m, v * inv_temp);
        }
    }
    local_m = simd_max(local_m);

    threadgroup float tg_buf[8];
    if (lane == 0u) tg_buf[sg_id] = local_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_chunk = (tid < 8u) ? tg_buf[tid] : -INFINITY;
    m_chunk = simd_max(m_chunk);
    if (tid == 0u) tg_buf[0] = m_chunk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m_chunk = tg_buf[0];

    float local_s = 0.0f;
    if (isfinite(m_chunk)) {
        for (uint i = lo + tid; i < hi; i += 256u) {
            const float v = row[i];
            if (isfinite(v)) {
                local_s += precise::exp(v * inv_temp - m_chunk);
            }
        }
    }
    local_s = simd_sum(local_s);
    if (lane == 0u) tg_buf[sg_id] = local_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s_chunk = (tid < 8u) ? tg_buf[tid] : 0.0f;
    s_chunk = simd_sum(s_chunk);

    if (tid == 0u) {
        part_max[ulong(r) * p.num_chunks + chunk] = m_chunk;
        part_sum[ulong(r) * p.num_chunks + chunk] = s_chunk;
    }
}

kernel void dynamo_samp_filter_logits_batch(
    device float*                     work_logits [[buffer(0)]],
    device const float*               row_max     [[buffer(1)]],
    device const float*               row_sum     [[buffer(2)]],
    constant SamplerBatchModeBParams& p           [[buffer(3)]],
    uint                              r           [[threadgroup_position_in_grid]],
    uint                              tid         [[thread_index_in_threadgroup]],
    uint                              sg_id       [[simdgroup_index_in_threadgroup]],
    uint                              lane        [[thread_index_in_simdgroup]]) {

    if (r >= min(p.num_rows, 64u)) return;
    const uint b = min(p.row_stream[r], 15u);
    if (p.is_sampled[b] == 0u) return;
    const float min_p = p.min_p[b];
    const float top_p = p.top_p[b];
    const int   top_k = p.top_k[b];
    if (!(min_p > 0.0f || top_k > 0 || (top_p > 0.0f && top_p < 1.0f))) return;

    threadgroup float tg_f[8];
    threadgroup uint  tg_u[8];
    threadgroup uint  tg_eq_cutoff[1];
    dyn_samp_filter_row(work_logits + ulong(r) * p.vocab_size, p.vocab_size,
                        row_max[r], row_sum[r], p.inv_temp[b], min_p, top_p, top_k,
                        tg_f, tg_u, tg_eq_cutoff, tid, sg_id, lane);
}

kernel void dynamo_samp_pick_batch_s1(
    device const float*               work_logits [[buffer(0)]],
    device float*                     part_vals   [[buffer(1)]], // [R, num_chunks]
    device int*                       part_ids    [[buffer(2)]], // [R, num_chunks]
    constant SamplerBatchModeBParams& p           [[buffer(3)]],
    uint2                             tg_id       [[threadgroup_position_in_grid]],
    uint                              tid         [[thread_index_in_threadgroup]],
    uint                              sg_id       [[simdgroup_index_in_threadgroup]],
    uint                              lane        [[thread_index_in_simdgroup]]) {

    const uint chunk = tg_id.x;
    const uint r     = tg_id.y;
    if (chunk >= p.num_chunks || r >= min(p.num_rows, 64u)) return;

    const uint  b          = min(p.row_stream[r], 15u);
    const bool  is_sampled = (p.is_sampled[b] != 0u);
    const float inv_temp   = p.inv_temp[b];
    const uint  abs_pos    = p.row_local_pos[r];
    const uint2 key        = uint2(p.seed_lo[b], p.seed_hi[b]);

    const uint chunk_sz = (p.vocab_size + p.num_chunks - 1u) / p.num_chunks;
    const uint lo = chunk * chunk_sz;
    const uint hi = min(lo + chunk_sz, p.vocab_size);
    device const float* row = work_logits + ulong(r) * p.vocab_size;

    float best_v = -INFINITY;
    int   best_i = 0x7FFFFFFF;

    for (uint i = lo + tid; i < hi; i += 256u) {
        const float v = row[i];
        if (!isfinite(v)) continue;
        const float score = is_sampled
            ? (v * inv_temp + dyn_samp_gumbel(i, abs_pos, 0u, key))
            : v;
        if (dyn_samp_better(score, int(i), best_v, best_i)) {
            best_v = score;
            best_i = int(i);
        }
    }

    for (uint off = 16u; off > 0u; off >>= 1) {
        const float pv = simd_shuffle_xor(best_v, off);
        const int   pi = simd_shuffle_xor(best_i, off);
        if (dyn_samp_better(pv, pi, best_v, best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }

    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];
    if (lane == 0u) {
        tg_v[sg_id] = best_v;
        tg_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv  = -INFINITY;
        int   bi  = 0;
        bool  any = false;
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_i[s] != 0x7FFFFFFF && (!any || dyn_samp_better(tg_v[s], tg_i[s], bv, bi))) {
                bv  = tg_v[s];
                bi  = tg_i[s];
                any = true;
            }
        }
        const ulong out_off = ulong(r) * p.num_chunks + chunk;
        part_vals[out_off] = any ? bv : -INFINITY;
        part_ids[out_off]  = any ? bi : 0x7FFFFFFF;
    }
}

// Parallel B-stream Exact Lossless Mode B + Mixed-Greedy Verify (`grid = (B, 1, 1)`, 256T).
// Uses a 1 KB exact sound Bloom filter (8192 bits) -> 100% bit-exact norm(max(0, p - q)) with high occupancy!
// Independent Philox4x32-10 streams per (seed_b, pos0_b + j):
//   - draft q draw (dflash_candidate_select_probs_batch): tag = 7
//   - accept/reject uniform u:                            ctr.x = 0x52454A45u, lane = j
//   - residual norm(max(0, p - q)) resample:              tag = 3
//   - bonus token at position k_b:                        tag = 0
kernel void dynamo_samp_verify_mode_b_batch(
    device const float*               work_logits      [[buffer(0)]], // [R_total, V]
    device const float*               row_max          [[buffer(1)]], // [R_total]
    device const float*               row_sum          [[buffer(2)]], // [R_total]
    device const int*                 sampled_ids      [[buffer(3)]], // [R_total]
    device const int*                 flat_draft_ids   [[buffer(4)]], // [R_total] (aligned to row_offset[b] + j)
    device const float*               flat_draft_probs [[buffer(5)]], // [R_total] (used when cand_row_off[b]==0xFFFFFFFFu)
    device const int*                 cand_ids         [[buffer(6)]], // [M_cand, cand_stride]
    device const float*               cand_probs       [[buffer(7)]], // [M_cand, cand_stride]
    device DynamoTokenFeedbackSlot*   out_slots        [[buffer(8)]], // [B]
    constant SamplerBatchModeBParams& p                [[buffer(9)]],
    uint                              b                [[threadgroup_position_in_grid]],
    uint                              tid              [[thread_index_in_threadgroup]],
    uint                              lane             [[thread_index_in_simdgroup]],
    uint                              sg_id            [[simdgroup_index_in_threadgroup]]) {

    if (b >= min(p.num_streams, 16u)) return;

    constexpr uint kBloomWords = 256u; // 8192 bits = 1024 B TG SRAM (cleared in 1 instruction by 256T!)
    threadgroup int   tg_tokens[16];
    threadgroup uint  tg_num_emitted;
    threadgroup uint  tg_resamp_meta[2];
    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];
    threadgroup int   tg_cids[32];
    threadgroup float tg_cprobs[32];
    threadgroup uint  tg_bloom[kBloomWords];

    const uint  off         = p.row_offset[b];
    const uint  r_b         = clamp(p.row_count[b], 1u, 16u);
    const uint  k_b         = r_b - 1u;
    const uint  pos0_b      = p.pos0[b];
    const bool  is_sampled  = (p.is_sampled[b] != 0u);
    const float inv_temp    = p.inv_temp[b];
    const uint2 key         = uint2(p.seed_lo[b], p.seed_hi[b]);
    const uint  cand_base_b = p.cand_row_off[b];
    const uint  S           = (cand_base_b != 0xFFFFFFFFu) ? min(p.cand_stride, 32u) : 0u;

    if (tid == 0u) {
        for (uint i = 0u; i < 16u; ++i) tg_tokens[i] = -1;
        tg_num_emitted    = 1u;
        tg_resamp_meta[0] = 0u;
        tg_resamp_meta[1] = 0u;

        if (!is_sampled) {
            uint accepted = 0u;
            while (accepted < k_b && sampled_ids[off + accepted] == flat_draft_ids[off + accepted]) {
                tg_tokens[accepted] = flat_draft_ids[off + accepted];
                ++accepted;
            }
            tg_tokens[accepted] = sampled_ids[off + accepted];
            tg_num_emitted      = accepted + 1u;
        } else if (k_b == 0u) {
            tg_tokens[0]   = sampled_ids[off];
            tg_num_emitted = 1u;
        } else {
            uint accepted = 0u;
            bool rejected = false;
            for (uint j = 0u; j < k_b; ++j) {
                const uint gr = off + j;
                const int  d  = flat_draft_ids[gr];
                float p_d = 0.0f;
                if (d >= 0 && uint(d) < p.vocab_size && isfinite(row_max[gr]) && row_sum[gr] > 0.0f) {
                    const float lv = work_logits[ulong(gr) * p.vocab_size + uint(d)];
                    if (isfinite(lv)) {
                        p_d = precise::exp(lv * inv_temp - row_max[gr]) / row_sum[gr];
                    }
                }
                float q_d = 0.0f;
                if (S > 0u) {
                    const ulong cb = ulong(cand_base_b + j) * p.cand_stride;
                    for (uint c = 0u; c < S; ++c) {
                        if (cand_ids[cb + c] == d) {
                            q_d += max(0.0f, cand_probs[cb + c]);
                        }
                    }
                } else {
                    q_d = max(0.0f, flat_draft_probs[gr]);
                }
                const float ratio = (q_d > 0.0f) ? min(1.0f, p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
                const float u     = dyn_samp_uniform(pos0_b + j, j, key);
                if (u < ratio) {
                    tg_tokens[accepted] = d;
                    ++accepted;
                } else {
                    tg_resamp_meta[0] = 1u;
                    tg_resamp_meta[1] = j;
                    tg_num_emitted    = accepted + 1u;
                    rejected          = true;
                    break;
                }
            }
            if (!rejected) {
                tg_tokens[accepted] = sampled_ids[off + k_b];
                tg_num_emitted      = accepted + 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread exact residual sample from norm(max(0, p - q)) on rejection
    if (tg_resamp_meta[0] != 0u) {
        const uint  j        = tg_resamp_meta[1];
        const uint  gr       = off + j;
        const float rmax     = row_max[gr];
        const float rsum     = row_sum[gr];
        const float inv_rsum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        const float log_rsum = (rsum > 0.0f) ? precise::log(rsum) : 0.0f;
        device const float* row = work_logits + ulong(gr) * p.vocab_size;

        tg_bloom[tid] = 0u;
        if (tid < S) {
            const ulong cb = ulong(cand_base_b + j) * p.cand_stride;
            tg_cids[tid]   = cand_ids[cb + tid];
            tg_cprobs[tid] = max(0.0f, cand_probs[cb + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            if (S == 0u) {
                const int d = flat_draft_ids[gr];
                tg_cids[0]   = d;
                tg_cprobs[0] = max(0.0f, flat_draft_probs[gr]);
                if (d >= 0) {
                    const uint h = uint(d) & 8191u;
                    tg_bloom[h >> 5] |= (1u << (h & 31u));
                }
            } else {
                for (uint c = 0u; c < S; ++c) {
                    const int cid = tg_cids[c];
                    if (cid >= 0) {
                        const uint h = uint(cid) & 8191u;
                        tg_bloom[h >> 5] |= (1u << (h & 31u));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint S_eff = (S > 0u) ? S : 1u;
        float best_s = -INFINITY;
        int   best_i = 0x7FFFFFFF;
        for (uint i = tid; i < p.vocab_size; i += 256u) {
            const float lv = row[i];
            if (!isfinite(lv)) continue;

            float log_w = (lv * inv_temp - rmax) - log_rsum;
            const uint h = i & 8191u;
            if (((tg_bloom[h >> 5] >> (h & 31u)) & 1u) != 0u) {
                float q_i = 0.0f;
                for (uint c = 0u; c < S_eff; ++c) {
                    if (tg_cids[c] == int(i)) q_i += tg_cprobs[c];
                }
                if (q_i > 0.0f) {
                    const float p_i = precise::exp(lv * inv_temp - rmax) * inv_rsum;
                    const float w_i = p_i - q_i;
                    if (w_i <= 0.0f) continue;
                    log_w = precise::log(w_i);
                }
            }
            const float sc = log_w + dyn_samp_gumbel(i, pos0_b + j, 3u, key);
            if (dyn_samp_better(sc, int(i), best_s, best_i)) {
                best_s = sc;
                best_i = int(i);
            }
        }

        for (uint sh = 16u; sh > 0u; sh >>= 1) {
            const float pv = simd_shuffle_xor(best_s, sh);
            const int   pi = simd_shuffle_xor(best_i, sh);
            if (dyn_samp_better(pv, pi, best_s, best_i)) {
                best_s = pv;
                best_i = pi;
            }
        }
        if (lane == 0u) {
            tg_v[sg_id] = best_s;
            tg_i[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv  = -INFINITY;
            int   bi  = 0x7FFFFFFF;
            bool  any = false;
            for (uint s = 0u; s < 8u; ++s) {
                if (tg_i[s] != 0x7FFFFFFF && (!any || dyn_samp_better(tg_v[s], tg_i[s], bv, bi))) {
                    bv  = tg_v[s];
                    bi  = tg_i[s];
                    any = true;
                }
            }
            tg_tokens[j] = any ? bi : sampled_ids[gr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint emitted = min(tg_num_emitted, 8u);
        bool eos_hit = false;
        const bool stream_ig = ((p.stream_ignore_eos_mask >> min(b, 31u)) & 1u) != 0u;
        if (!stream_ig) {
            for (uint i = 0u; i < emitted; ++i) {
                const uint gr = off + i;
                const bool row_ig = (gr < 32u)
                    ? (((p.row_ignore_eos_mask_lo >> gr) & 1u) != 0u)
                    : ((gr < 64u) ? (((p.row_ignore_eos_mask_hi >> (gr - 32u)) & 1u) != 0u) : false);
                if (!row_ig && tg_tokens[i] == p.eos_token_id) {
                    emitted = i + 1u;
                    eos_hit = true;
                    break;
                }
            }
        }
        DynamoTokenFeedbackSlot slot;
        for (uint i = 0u; i < 8u; ++i) {
            slot.token_ids[i] = (i < emitted) ? tg_tokens[i] : -1;
        }
        slot.num_emitted      = emitted;
        slot.seq_id           = b;
        slot.step_index       = pos0_b;
        slot.flags            = (eos_hit ? 1u : 0u) | 2u;
        slot.gpu_timestamp_ns = 0ul;
        slot._pad             = 0ul;
        out_slots[b]          = slot;
    }
}

// ============================================================================
// 6. Teacher-Forced Prompt Logprobs Top-K + Actual Token Extractor (KL21 Gate)
//    Applies mandatory softcap-30 before temperature-1.0 log-softmax!
// ============================================================================
static inline void dyn_plp_bitonic_128(threadgroup float* vals,
                                       threadgroup int*   ids,
                                       uint               tid) {
    for (uint k = 2u; k <= 128u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint idx = tid + pass * 64u;
                uint ixj = idx ^ j;
                if (ixj > idx) {
                    bool desc = ((idx & k) == 0u);
                    bool a_better = dyn_samp_better(vals[idx], ids[idx], vals[ixj], ids[ixj]);
                    if (desc ? (!a_better) : a_better) {
                        float tv = vals[idx]; int ti = ids[idx];
                        vals[idx] = vals[ixj]; ids[idx] = ids[ixj];
                        vals[ixj] = tv;        ids[ixj] = ti;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Stage 1: Per-chunk softcap-30 max, sum_exp, Top-64 candidates, and actual token rank count
kernel void dynamo_prompt_logprobs_stage1(
    device const float*           raw_logits   [[buffer(0)]], // [T, vocab_size] pre-softcap
    device const int*             prompt_ids   [[buffer(1)]], // [T] target token IDs
    device int*                   s1_ids       [[buffer(2)]], // [T, num_chunks * 64]
    device float*                 s1_vals      [[buffer(3)]], // [T, num_chunks * 64]
    device float*                 s1_max       [[buffer(4)]], // [T, num_chunks]
    device float*                 s1_sum       [[buffer(5)]], // [T, num_chunks]
    device uint*                  s1_better    [[buffer(6)]], // [T, num_chunks] count better than actual
    constant PromptLogprobsParams& p           [[buffer(7)]],
    uint2                         tg_id        [[threadgroup_position_in_grid]],
    uint                          tid          [[thread_index_in_threadgroup]],
    uint                          sg_id        [[simdgroup_index_in_threadgroup]],
    uint                          lane         [[thread_index_in_simdgroup]]) {

    const uint chunk = tg_id.x;
    const uint t     = tg_id.y;
    if (chunk >= p.num_chunks || t >= p.num_tokens) return;

    const uint chunk_sz = (p.vocab_size + p.num_chunks - 1u) / p.num_chunks;
    const uint lo = chunk * chunk_sz;
    const uint hi = min(lo + chunk_sz, p.vocab_size);
    device const float* row = raw_logits + ulong(t) * p.vocab_size;

    const int actual_id = prompt_ids[t];
    const float actual_c = (actual_id >= 0 && uint(actual_id) < p.vocab_size)
                               ? dyn_samp_softcap(row[actual_id], p.softcap)
                               : -INFINITY;

    threadgroup float tg_vals[128];
    threadgroup int   tg_ids[128];
    threadgroup uint  tg_any[2];
    threadgroup float tg_red[2];
    threadgroup float tg_sum[2];
    threadgroup uint  tg_cnt[2];

    tg_vals[tid]       = -INFINITY;
    tg_ids[tid]        = 0x7FFFFFFF;
    tg_vals[tid + 64u] = -INFINITY;
    tg_ids[tid + 64u]  = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max    = -INFINITY;
    uint  local_better = 0u;

    for (uint base = lo; base < hi; base += 64u) {
        uint idx = base + tid;
        bool in_range = (idx < hi);
        float c = in_range ? dyn_samp_softcap(row[idx], p.softcap) : -INFINITY;
        int   id = in_range ? int(idx) : 0x7FFFFFFF;

        if (in_range && isfinite(c)) {
            local_max = max(local_max, c);
            if (int(idx) != actual_id && dyn_samp_better(c, int(idx), actual_c, actual_id)) {
                ++local_better;
            }
        }

        bool beats = in_range && dyn_samp_better(c, id, tg_vals[63], tg_ids[63]);
        uint sg_hit = simd_any(beats) ? 1u : 0u;
        if (lane == 0u) tg_any[sg_id] = sg_hit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint any_hit = tg_any[0] | tg_any[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_hit != 0u) {
            tg_vals[tid + 64u] = c;
            tg_ids[tid + 64u]  = id;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_plp_bitonic_128(tg_vals, tg_ids, tid);
        }
    }

    // Reduce max & better count across 2 simdgroups (64 threads)
    local_max    = simd_max(local_max);
    local_better = simd_sum(local_better);
    if (lane == 0u) {
        tg_red[sg_id] = local_max;
        tg_cnt[sg_id] = local_better;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float chunk_max    = max(tg_red[0], tg_red[1]);
    const uint  chunk_better = tg_cnt[0] + tg_cnt[1];

    // Second pass over chunk for exact sum_exp(c - chunk_max)
    float local_sum = 0.0f;
    if (isfinite(chunk_max)) {
        for (uint idx = lo + tid; idx < hi; idx += 64u) {
            float c = dyn_samp_softcap(row[idx], p.softcap);
            if (isfinite(c)) {
                local_sum += precise::exp(c - chunk_max);
            }
        }
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) tg_sum[sg_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong c_off = ulong(t) * p.num_chunks + chunk;
    if (tid == 0u) {
        s1_max[c_off]    = chunk_max;
        s1_sum[c_off]    = tg_sum[0] + tg_sum[1];
        s1_better[c_off] = chunk_better;
    }

    const ulong out_off = c_off * DYN_SAMP_MAX_K + tid;
    s1_ids[out_off]  = tg_ids[tid];
    s1_vals[out_off] = tg_vals[tid];
}

// Stage 2: Merge global LSE, Top-K entries, and actual token entry at slot [K]
kernel void dynamo_prompt_logprobs_stage2(
    device const float*           raw_logits        [[buffer(0)]],
    device const int*             prompt_ids        [[buffer(1)]],
    device const int*             s1_ids            [[buffer(2)]],
    device const float*           s1_vals           [[buffer(3)]],
    device const float*           s1_max            [[buffer(4)]],
    device const float*           s1_sum            [[buffer(5)]],
    device const uint*            s1_better         [[buffer(6)]],
    device int*                   out_topk_ids      [[buffer(7)]], // [T, K+1]
    device float*                 out_topk_logprobs [[buffer(8)]], // [T, K+1]
    device int*                   out_topk_ranks    [[buffer(9)]], // [T, K+1]
    constant PromptLogprobsParams& p                [[buffer(10)]],
    uint                          t                 [[threadgroup_position_in_grid]],
    uint                          tid               [[thread_index_in_threadgroup]],
    uint                          sg_id             [[simdgroup_index_in_threadgroup]],
    uint                          lane              [[thread_index_in_simdgroup]]) {

    if (t >= p.num_tokens) return;
    const uint K = min(p.top_k, DYN_SAMP_MAX_K);
    const uint total_cands = p.num_chunks * DYN_SAMP_MAX_K;

    device const int*   in_ids  = s1_ids  + ulong(t) * total_cands;
    device const float* in_vals = s1_vals + ulong(t) * total_cands;

    threadgroup float tg_vals[128];
    threadgroup int   tg_ids[128];
    threadgroup uint  tg_any[2];
    threadgroup float tg_lse;
    threadgroup uint  tg_rank;

    tg_vals[tid]       = -INFINITY;
    tg_ids[tid]        = 0x7FFFFFFF;
    tg_vals[tid + 64u] = -INFINITY;
    tg_ids[tid + 64u]  = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < total_cands; base += 64u) {
        uint idx = base + tid;
        float v  = (idx < total_cands) ? in_vals[idx] : -INFINITY;
        int   id = (idx < total_cands) ? in_ids[idx]  : 0x7FFFFFFF;
        bool beats = (idx < total_cands) && dyn_samp_better(v, id, tg_vals[63], tg_ids[63]);

        uint sg_hit = simd_any(beats) ? 1u : 0u;
        if (lane == 0u) tg_any[sg_id] = sg_hit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint any_hit = tg_any[0] | tg_any[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_hit != 0u) {
            tg_vals[tid + 64u] = v;
            tg_ids[tid + 64u]  = id;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_plp_bitonic_128(tg_vals, tg_ids, tid);
        }
    }

    if (tid == 0u) {
        const ulong c0 = ulong(t) * p.num_chunks;
        float m_tot = -INFINITY;
        uint  b_tot = 0u;
        for (uint c = 0u; c < p.num_chunks; ++c) {
            m_tot = max(m_tot, s1_max[c0 + c]);
            b_tot += s1_better[c0 + c];
        }
        float s_tot = 0.0f;
        if (isfinite(m_tot)) {
            for (uint c = 0u; c < p.num_chunks; ++c) {
                float mc = s1_max[c0 + c];
                float sc = s1_sum[c0 + c];
                if (isfinite(mc) && sc > 0.0f) {
                    s_tot += sc * precise::exp(mc - m_tot);
                }
            }
        }
        tg_lse  = (s_tot > 0.0f) ? (m_tot + precise::log(s_tot)) : 0.0f;
        tg_rank = b_tot + 1u; // 1-based exact rank
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong row_out = ulong(t) * (K + 1u);
    if (tid < K) {
        out_topk_ids[row_out + tid]      = tg_ids[tid];
        out_topk_logprobs[row_out + tid] = tg_vals[tid] - tg_lse;
        out_topk_ranks[row_out + tid]    = int(tid + 1u);
    }
    if (tid == 0u) {
        const int actual_id = prompt_ids[t];
        float actual_c = (actual_id >= 0 && uint(actual_id) < p.vocab_size)
                             ? dyn_samp_softcap(raw_logits[ulong(t) * p.vocab_size + uint(actual_id)], p.softcap)
                             : -INFINITY;
        out_topk_ids[row_out + K]      = actual_id;
        out_topk_logprobs[row_out + K] = actual_c - tg_lse;
        out_topk_ranks[row_out + K]    = int(tg_rank);
    }
}

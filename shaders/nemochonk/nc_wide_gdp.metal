// shaders/nemochonk/nc_wide_gdp.metal — NemoChonk 3-stream wide residual, RMSNorm, LayerNorm,
// embedding gather, and GDP (Gated DeltaProduct rank-3 Householder) kernels.
// Compiled IEEE-strict (-fno-fast-math). Every kernel is rows-exact across any T.

#include "nc_common.h"

// ---------------------------------------------------------------------------------------------------------
// 1. Embedding gather: out[t, d] = embed[tok_ids[t], d]
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_embed_gather(
    device const int*       tok_ids [[buffer(0)]],
    device const ushort*    embed   [[buffer(1)]],
    device ushort*          out     [[buffer(2)]],
    constant NcEmbedParams& p       [[buffer(3)]],
    uint                    tg      [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]])
{
    if (tg >= p.num_tokens) return;
    const int id = tok_ids[tg];
    const ulong dst_base = ulong(tg) * p.dim;
    if (id < 0 || uint(id) >= p.vocab_size) {
        for (uint d = tid; d < p.dim; d += 256u) {
            out[dst_base + d] = 0u;
        }
        return;
    }
    const ulong src_base = ulong(uint(id)) * p.dim;
    for (uint d = tid; d < p.dim; d += 256u) {
        out[dst_base + d] = embed[src_base + d];
    }
}

// ---------------------------------------------------------------------------------------------------------
// 2. Wide residual init: streams[t, s, d] = embed[t, d]
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_wide_init(
    device const ushort*   embed   [[buffer(0)]],
    device ushort*         streams [[buffer(1)]],
    constant NcWideParams& p       [[buffer(2)]],
    uint                   tg      [[threadgroup_position_in_grid]],
    uint                   tid     [[thread_index_in_threadgroup]])
{
    if (tg >= p.num_tokens) return;
    const ulong src_base = ulong(tg) * p.dim;
    const ulong dst_base = ulong(tg) * ulong(p.num_streams) * p.dim;
    for (uint d = tid; d < p.dim; d += 256u) {
        const ushort v = embed[src_base + d];
        for (uint s = 0u; s < p.num_streams; ++s) {
            streams[dst_base + ulong(s) * p.dim + d] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 3. Wide residual read + RMSNorm (plain weight):
//    mix[t, d] = sum_s sigmoid(rl[s]) * streams[t, s, d]  (F32, s ascending)
//    out[t, d] = bf16(mix * rsqrt(mean(mix^2) + eps) * norm_w[d])
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_wide_read_rmsnorm(
    device const ushort*   streams    [[buffer(0)]],
    device const float*    read_logit [[buffer(1)]],
    device const ushort*   norm_w     [[buffer(2)]],
    device ushort*         out        [[buffer(3)]],
    constant NcWideParams& p          [[buffer(4)]],
    uint                   tg         [[threadgroup_position_in_grid]],
    uint                   tid        [[thread_index_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]])
{
    threadgroup float s_sum[8];
    if (tg >= p.num_tokens) return;

    float w[NC_MAX_RESIDUALS];
    const uint S = min(p.num_streams, NC_MAX_RESIDUALS);
    for (uint s = 0u; s < S; ++s) {
        w[s] = nc_sigmoid(read_logit[s]);
    }

    const ulong base = ulong(tg) * ulong(p.num_streams) * p.dim;
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float mix = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            mix = fma(w[s], nc_bf2f(streams[base + ulong(s) * p.dim + d]), mix);
        }
        sum_sq = fma(mix, mix, sum_sq);
    }
    const float sg_sum = nc_simd_sum(sum_sq);
    if (lane == 0u) s_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) tot += s_sum[i];
    const float inv = 1.0f / precise::sqrt(tot / float(p.dim) + p.eps);

    const ulong out_base = ulong(tg) * p.dim;
    for (uint d = tid; d < p.dim; d += 256u) {
        float mix = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            mix = fma(w[s], nc_bf2f(streams[base + ulong(s) * p.dim + d]), mix);
        }
        out[out_base + d] = nc_f2bf((mix * inv) * nc_bf2f(norm_w[d]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// 4. Wide residual write (in place):
//    w[s] = 2 * sigmoid(wl[s]), r[s] = 1 - max_forget * sigmoid(-kl[s])
//    streams[t, s, d] = bf16(streams[t, s, d] * r[s] + (u + extra) * w[s])
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_wide_write(
    device ushort*         streams         [[buffer(0)]],
    device const ushort*   update          [[buffer(1)]],
    device const ushort*   extra           [[buffer(2)]],
    device const float*    write_logit     [[buffer(3)]],
    device const float*    retention_logit [[buffer(4)]],
    constant NcWideParams& p               [[buffer(5)]],
    uint                   tg              [[threadgroup_position_in_grid]],
    uint                   tid             [[thread_index_in_threadgroup]])
{
    if (tg >= p.num_tokens) return;
    const uint S = min(p.num_streams, NC_MAX_RESIDUALS);
    float ws[NC_MAX_RESIDUALS];
    float rs[NC_MAX_RESIDUALS];
    for (uint s = 0u; s < S; ++s) {
        ws[s] = 2.0f * nc_sigmoid(write_logit[s]);
        rs[s] = 1.0f - p.max_forget * nc_sigmoid(-retention_logit[s]);
    }
    const ulong u_base = ulong(tg) * p.dim;
    const ulong s_base = ulong(tg) * ulong(p.num_streams) * p.dim;
    for (uint d = tid; d < p.dim; d += 256u) {
        float u = nc_bf2f(update[u_base + d]);
        if (p.has_extra != 0u) {
            u += nc_bf2f(extra[u_base + d]);
        }
        for (uint s = 0u; s < S; ++s) {
            const ulong idx = s_base + ulong(s) * p.dim + d;
            const float cur = nc_bf2f(streams[idx]);
            streams[idx] = nc_f2bf(cur * rs[s] + u * ws[s]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 5. Plain RMSNorm: out[t, d] = bf16((x * rsqrt(mean(x^2) + eps)) * weight[d])
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_rmsnorm_bf16(
    device const ushort*   x      [[buffer(0)]],
    device const ushort*   weight [[buffer(1)]],
    device ushort*         out    [[buffer(2)]],
    constant NcNormParams& p      [[buffer(3)]],
    uint                   tg     [[threadgroup_position_in_grid]],
    uint                   tid    [[thread_index_in_threadgroup]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]])
{
    threadgroup float s_sum[8];
    if (tg >= p.num_tokens) return;
    const ulong base = ulong(tg) * p.dim;
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        const float v = nc_bf2f(x[base + d]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float sg_sum = nc_simd_sum(sum_sq);
    if (lane == 0u) s_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) tot += s_sum[i];
    const float inv = 1.0f / precise::sqrt(tot / float(p.dim) + p.eps);
    for (uint d = tid; d < p.dim; d += 256u) {
        const float v = nc_bf2f(x[base + d]);
        out[base + d] = nc_f2bf((v * inv) * nc_bf2f(weight[d]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// 6. Full LayerNorm (two-pass biased variance, weight + bias):
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_layernorm_bf16(
    device const ushort*   x      [[buffer(0)]],
    device const ushort*   weight [[buffer(1)]],
    device const ushort*   bias   [[buffer(2)]],
    device ushort*         out    [[buffer(3)]],
    constant NcNormParams& p      [[buffer(4)]],
    uint                   tg     [[threadgroup_position_in_grid]],
    uint                   tid    [[thread_index_in_threadgroup]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]])
{
    threadgroup float s_sum[8];
    if (tg >= p.num_tokens) return;
    const ulong base = ulong(tg) * p.dim;

    float sum = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        sum += nc_bf2f(x[base + d]);
    }
    const float sg_m = nc_simd_sum(sum);
    if (lane == 0u) s_sum[sg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) tot += s_sum[i];
    const float mean = tot / float(p.dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        const float diff = nc_bf2f(x[base + d]) - mean;
        vsum = fma(diff, diff, vsum);
    }
    const float sg_v = nc_simd_sum(vsum);
    if (lane == 0u) s_sum[sg] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vtot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) vtot += s_sum[i];
    const float inv = 1.0f / precise::sqrt(vtot / float(p.dim) + p.eps);

    for (uint d = tid; d < p.dim; d += 256u) {
        const float diff = nc_bf2f(x[base + d]) - mean;
        out[base + d] = nc_f2bf((diff * inv) * nc_bf2f(weight[d]) + nc_bf2f(bias[d]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// 7. Pack dense q | k | v -> packed qkv [T, q_dim + k_dim + v_dim]
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_pack_qkv_bf16(
    device const ushort*      q   [[buffer(0)]],
    device const ushort*      k   [[buffer(1)]],
    device const ushort*      v   [[buffer(2)]],
    device ushort*            out [[buffer(3)]],
    constant NcPackQkvParams& p   [[buffer(4)]],
    uint                      tg  [[threadgroup_position_in_grid]],
    uint                      tid [[thread_index_in_threadgroup]])
{
    if (tg >= p.num_tokens) return;
    const uint C = p.q_dim + p.k_dim + p.v_dim;
    const ulong dst = ulong(tg) * C;
    const ulong qb = ulong(tg) * p.q_dim;
    const ulong kb = ulong(tg) * p.k_dim;
    const ulong vb = ulong(tg) * p.v_dim;
    for (uint c = tid; c < C; c += 256u) {
        ushort val;
        if (c < p.q_dim) {
            val = q[qb + c];
        } else if (c < p.q_dim + p.k_dim) {
            val = k[kb + (c - p.q_dim)];
        } else {
            val = v[vb + (c - p.q_dim - p.k_dim)];
        }
        out[dst + c] = val;
    }
}

// ---------------------------------------------------------------------------------------------------------
// 8. GDP causal depthwise Conv1D (K=4, no bias) + SiLU -> split q, k, v + conv_state update
//    in_qkv [T, C], state record [K-1=3, C] (oldest first).
//    Serial per (seq, channel): 100% bit-identical between prefill and 1-by-1 decode.
// Grid: (ceil(C / 256), num_seqs) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_gdp_conv1d_silu_split(
    device const ushort*      in_qkv        [[buffer(0)]],
    device const ushort*      w_q           [[buffer(1)]],
    device const ushort*      w_k           [[buffer(2)]],
    device const ushort*      w_v           [[buffer(3)]],
    device ushort*            out_q         [[buffer(4)]],
    device ushort*            out_k         [[buffer(5)]],
    device ushort*            out_v         [[buffer(6)]],
    device ushort*            conv_state    [[buffer(7)]],
    device const int*         cu_seqlens    [[buffer(8)]],
    device const int*         seq_state_in  [[buffer(9)]],
    device const int*         tok_state_out [[buffer(10)]],
    constant NcGdpConvParams& p             [[buffer(11)]],
    uint2                     tg            [[threadgroup_position_in_grid]],
    uint                      tid           [[thread_index_in_threadgroup]])
{
    const uint C = p.q_dim + p.k_dim + p.v_dim;
    const uint c = tg.x * 256u + tid;
    const uint s = tg.y;
    if (c >= C || s >= p.num_seqs) return;

    const uint t0 = uint(cu_seqlens[s]);
    const uint t1 = uint(cu_seqlens[s + 1u]);
    if (t0 >= t1) return;

    device const ushort* w_ptr;
    if (c < p.q_dim) {
        w_ptr = w_q + ulong(c) * p.conv_k;
    } else if (c < p.q_dim + p.k_dim) {
        w_ptr = w_k + ulong(c - p.q_dim) * p.conv_k;
    } else {
        w_ptr = w_v + ulong(c - p.q_dim - p.k_dim) * p.conv_k;
    }
    const float w0 = nc_bf2f(w_ptr[0]);
    const float w1 = nc_bf2f(w_ptr[1]);
    const float w2 = nc_bf2f(w_ptr[2]);
    const float w3 = nc_bf2f(w_ptr[3]);

    ushort h0 = 0u, h1 = 0u, h2 = 0u;
    const int rec_in = seq_state_in[s];
    if (rec_in >= 0) {
        const ulong sb = ulong(uint(rec_in)) * p.state_stride_elems;
        h0 = conv_state[sb + 0u * ulong(C) + c];
        h1 = conv_state[sb + 1u * ulong(C) + c];
        h2 = conv_state[sb + 2u * ulong(C) + c];
    }

    for (uint t = t0; t < t1; ++t) {
        const ushort x_cur = in_qkv[ulong(t) * C + c];
        float acc = w0 * nc_bf2f(h0);
        acc = fma(w1, nc_bf2f(h1), acc);
        acc = fma(w2, nc_bf2f(h2), acc);
        acc = fma(w3, nc_bf2f(x_cur), acc);
        const ushort y = nc_f2bf(nc_silu(acc));

        if (c < p.q_dim) {
            out_q[ulong(t) * p.q_dim + c] = y;
        } else if (c < p.q_dim + p.k_dim) {
            out_k[ulong(t) * p.k_dim + (c - p.q_dim)] = y;
        } else {
            out_v[ulong(t) * p.v_dim + (c - p.q_dim - p.k_dim)] = y;
        }

        h0 = h1;
        h1 = h2;
        h2 = x_cur;

        const int rec_out = tok_state_out[t];
        if (rec_out >= 0) {
            const ulong ob = ulong(uint(rec_out)) * p.state_stride_elems;
            conv_state[ob + 0u * ulong(C) + c] = h0;
            conv_state[ob + 1u * ulong(C) + c] = h1;
            conv_state[ob + 2u * ulong(C) + c] = h2;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 9. GDP rank-H_r Householder recurrence on FP32 state S[nh, dv=64, dk=128]
//    Grid: (8, num_heads, num_seqs) x 32 threads (1 simdgroup per TG):
//      * tg.x in 0..7 owns 8 rows of dv=64: rows [tg.x*8 .. tg.x*8 + 7]
//      * Each row of 128 cols is split across a 4-lane quad:
//          sub_row = lane / 4 (0..7), quad_lane = lane % 4 (0..3)
//          cols owned by lane: c = quad_lane * 32 .. quad_lane * 32 + 31 (32 floats in registers!)
//      * Zero threadgroup memory, zero threadgroup barriers, 192 TGs at B=1, 100% rows-exact!
// ---------------------------------------------------------------------------------------------------------
static inline float nc_quad_sum(float v) {
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

kernel void nc_gdp_householder_step(
    device const ushort*      q             [[buffer(0)]],
    device const ushort*      k             [[buffer(1)]],
    device const ushort*      v             [[buffer(2)]],
    device const ushort*      decay         [[buffer(3)]],
    device const ushort*      beta          [[buffer(4)]],
    device const float*       a_log         [[buffer(5)]],
    device const float*       dt_bias       [[buffer(6)]],
    device float*             ssm_state     [[buffer(7)]],
    device const int*         cu_seqlens    [[buffer(8)]],
    device const int*         seq_state_in  [[buffer(9)]],
    device const int*         tok_state_out [[buffer(10)]],
    device ushort*            out           [[buffer(11)]],
    constant NcGdpStepParams& p             [[buffer(12)]],
    uint3                     tg            [[threadgroup_position_in_grid]],
    uint                      lane          [[thread_index_in_simdgroup]])
{
    const uint dv_tile = tg.x;
    const uint h       = tg.y;
    const uint seq     = tg.z;
    if (dv_tile >= 8u || h >= p.num_heads || seq >= p.num_seqs) return;

    const uint t0 = uint(cu_seqlens[seq]);
    const uint t1 = uint(cu_seqlens[seq + 1u]);
    if (t0 >= t1) return;

    const uint row_in_head = dv_tile * 8u + (lane >> 2);
    const uint qlane       = lane & 3u;
    const uint c0          = qlane * 32u;

    const uint nh = p.num_heads;
    const uint hr = p.num_householder;
    const ulong head_off = ulong(h) * ulong(NC_GDP_DV) * ulong(NC_GDP_DK) + ulong(row_in_head) * ulong(NC_GDP_DK) + c0;

    float S[32];
    const int rec_in = seq_state_in[seq];
    if (rec_in >= 0) {
        const ulong sb = ulong(uint(rec_in)) * p.state_stride_floats + head_off;
        for (uint i = 0u; i < 32u; ++i) S[i] = ssm_state[sb + i];
    } else {
        for (uint i = 0u; i < 32u; ++i) S[i] = 0.0f;
    }

    const float exp_a = precise::exp(a_log[h]);
    const float bias  = dt_bias[h];
    const float inv_sqrt_dk = 0.08838834764831845f; // 1 / sqrt(128)

    for (uint t = t0; t < t1; ++t) {
        const float dec_raw = nc_bf2f(decay[ulong(t) * nh + h]);
        const float log_g   = -exp_a * nc_softplus(dec_raw + bias);
        const float g_mul   = precise::exp(log_g);

        // r = 0..hr-1 Householder updates
        for (uint r = 0u; r < hr; ++r) {
            if (r == 0u) {
                for (uint i = 0u; i < 32u; ++i) S[i] *= g_mul;
            }
            const ulong k_base = ((ulong(t) * nh + h) * hr + r) * ulong(NC_GDP_DK) + c0;
            float kv[32];
            float k_sq = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                const float x = nc_bf2f(k[k_base + i]);
                kv[i] = x;
                k_sq = fma(x, x, k_sq);
            }
            const float k_norm_sq = nc_quad_sum(k_sq);
            const float k_inv = 1.0f / precise::sqrt(k_norm_sq + p.l2_eps);
            float dot = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                kv[i] *= k_inv;
                dot = fma(S[i], kv[i], dot);
            }
            const float vp = nc_quad_sum(dot);
            const float vr = nc_bf2f(v[((ulong(t) * nh + h) * hr + r) * ulong(NC_GDP_DV) + row_in_head]);
            const float br = nc_sigmoid(nc_bf2f(beta[(ulong(t) * nh + h) * hr + r]));
            const float delta = br * (vr - vp);
            for (uint i = 0u; i < 32u; ++i) {
                S[i] = fma(delta, kv[i], S[i]);
            }
        }

        // Readout o = bf16(S @ (l2norm(q, eps) * rsqrt(128)))
        const ulong q_base = (ulong(t) * nh + h) * ulong(NC_GDP_DK) + c0;
        float qv[32];
        float q_sq = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            const float x = nc_bf2f(q[q_base + i]);
            qv[i] = x;
            q_sq = fma(x, x, q_sq);
        }
        const float q_norm_sq = nc_quad_sum(q_sq);
        const float q_scale = inv_sqrt_dk / precise::sqrt(q_norm_sq + p.l2_eps);
        float odot = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            odot = fma(S[i], qv[i] * q_scale, odot);
        }
        const float o_val = nc_quad_sum(odot);
        if (qlane == 0u) {
            out[(ulong(t) * nh + h) * ulong(NC_GDP_DV) + row_in_head] = nc_f2bf(o_val);
        }

        const int rec_out = tok_state_out[t];
        if (rec_out >= 0) {
            const ulong ob = ulong(uint(rec_out)) * p.state_stride_floats + head_off;
            for (uint i = 0u; i < 32u; ++i) ssm_state[ob + i] = S[i];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 10. GDP Gated RMSNorm (norm_before_gate = False, group = head_dim = 64):
//     g = x * silu(gate);  out = bf16((g * rsqrt(mean(g^2) + eps)) * weight)
// Grid: (num_heads, num_tokens) x 32 threads (1 simdgroup per (token, head))
// ---------------------------------------------------------------------------------------------------------
kernel void nc_gdp_gated_rmsnorm(
    device const ushort*          x      [[buffer(0)]],
    device const ushort*          gate   [[buffer(1)]],
    device const ushort*          weight [[buffer(2)]],
    device ushort*                out    [[buffer(3)]],
    constant NcGdpGateNormParams& p      [[buffer(4)]],
    uint2                         tg     [[threadgroup_position_in_grid]],
    uint                          lane   [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= p.num_heads || t >= p.num_tokens) return;

    const uint hd = p.head_dim;
    const ulong base = (ulong(t) * p.num_heads + h) * hd;
    const ulong wbase = (p.per_channel != 0u) ? ulong(h) * hd : 0ul;

    float sum_sq = 0.0f;
    for (uint d = lane; d < hd; d += 32u) {
        const float g = nc_bf2f(x[base + d]) * nc_silu(nc_bf2f(gate[base + d]));
        sum_sq = fma(g, g, sum_sq);
    }
    const float tot = nc_simd_sum(sum_sq);
    const float inv = 1.0f / precise::sqrt(tot / float(hd) + p.eps);

    for (uint d = lane; d < hd; d += 32u) {
        const float g = nc_bf2f(x[base + d]) * nc_silu(nc_bf2f(gate[base + d]));
        out[base + d] = nc_f2bf((g * inv) * nc_bf2f(weight[wbase + d]));
    }
}

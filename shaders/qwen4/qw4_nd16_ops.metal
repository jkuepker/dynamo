// shaders/qwen4/qw4_nd16_ops.metal — Qwen4 NAX-Draft-16 elementwise/norm/RoPE/GQA/shortlist/WHT kernels
// (spec §4.2-§4.5). Filename has no nax|prefill|screen => IEEE-strict `-fno-fast-math`.

#include "dyn_dq.h"
#include "qw4_nd16.h"

static inline float nd16_bf2f(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline ushort nd16_f2bf(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort(0x7FC0u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

static inline float nd16_rA(float x) {
    return nd16_bf2f(nd16_f2bf(x));
}

static inline float4 nd16_bf4(ushort4 v) {
    return float4(nd16_bf2f(v.x), nd16_bf2f(v.y), nd16_bf2f(v.z), nd16_bf2f(v.w));
}

static inline uint nd16_packed_u8(thread const uint* arr, uint idx) {
    return (arr[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_group_rms: f_hat[r, c*chunk_dim + d] = rA(f[r, c*chunk_dim + d] * rsqrt(mean(f_c^2) + eps)).
// Grid (n_chunks, rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_group_rms(
    device const ushort*             x   [[buffer(0)]],
    device ushort*                   y   [[buffer(1)]],
    constant Qw4Nd16GroupRmsParams&  p   [[buffer(2)]],
    uint2                            tg  [[threadgroup_position_in_grid]],
    uint                             tid [[thread_index_in_threadgroup]],
    uint                             sg  [[simdgroup_index_in_threadgroup]],
    uint                             lane[[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[8];
    const uint ch = tg.x;
    const uint r  = tg.y;
    if (ch >= p.n_chunks || r >= p.rows) {
        return;
    }
    const ulong off = (ulong(r) * p.n_chunks + ch) * p.chunk_dim;
    device const ushort* xr = x + off;
    device ushort*       yr = y + off;
    float ss = 0.0f;
    for (uint i = tid; i < p.chunk_dim; i += 256u) {
        const float v = nd16_bf2f(xr[i]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
        tg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        tot += tg_ss[s];
    }
    const float inv = precise::rsqrt(tot / float(p.chunk_dim) + p.eps);
    for (uint i = tid; i < p.chunk_dim; i += 256u) {
        yr[i] = nd16_f2bf(nd16_bf2f(xr[i]) * inv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_rmsnorm: y = rA(x * rsqrt(mean(x^2) + eps) * (add_one ? (1 + w) : w)). Grid (rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_rmsnorm(
    device const ushort*          x    [[buffer(0)]],
    device const ushort*          w    [[buffer(1)]],
    device ushort*                y    [[buffer(2)]],
    constant Qw4Nd16RmsNormParams& p   [[buffer(3)]],
    uint                          r    [[threadgroup_position_in_grid]],
    uint                          tid  [[thread_index_in_threadgroup]],
    uint                          sg   [[simdgroup_index_in_threadgroup]],
    uint                          lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[8];
    if (r >= p.rows) {
        return;
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device ushort*       yr = y + ulong(r) * p.y_stride;
    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float v = nd16_bf2f(xr[c]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
        tg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        tot += tg_ss[s];
    }
    const float inv = precise::rsqrt(tot / float(p.dim) + p.eps);
    for (uint c = tid; c < p.dim; c += 256u) {
        const float wt = (p.add_one != 0u) ? (1.0f + nd16_bf2f(w[c])) : nd16_bf2f(w[c]);
        yr[c] = nd16_f2bf(nd16_rA(nd16_bf2f(xr[c]) * inv) * wt);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_qk_rope_kv: per-head q_norm/k_norm (plain w) + NeoX RoPE (full head_dim = 128) + KV write.
// Grid (nq + 2 * nkv, rows) x hd threads (hd == 128).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_qk_rope_kv(
    device const ushort*            q_in     [[buffer(0)]],
    device const ushort*            k_in     [[buffer(1)]],
    device const ushort*            v_in     [[buffer(2)]],
    device const ushort*            q_norm   [[buffer(3)]],
    device const ushort*            k_norm   [[buffer(4)]],
    device ushort*                  q_out    [[buffer(5)]],
    device ushort*                  kv_k     [[buffer(6)]],
    device ushort*                  kv_v     [[buffer(7)]],
    device const float*             inv_freq [[buffer(8)]],
    constant Qw4Nd16QkRopeKvParams& p        [[buffer(9)]],
    uint2                           tg       [[threadgroup_position_in_grid]],
    uint                            d        [[thread_index_in_threadgroup]],
    uint                            sg       [[simdgroup_index_in_threadgroup]],
    uint                            lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[4];
    threadgroup float tg_xn[128];
    const uint hs  = tg.x;
    const uint row = tg.y;
    if (row >= p.rows || hs >= p.nq + 2u * p.nkv || d >= p.hd) {
        return;
    }
    const uint kv_dim = p.nkv * p.hd;
    const uint dp[4] = {p.depth_packed[0], p.depth_packed[1], p.depth_packed[2], p.depth_packed[3]};
    const uint pos = (p.store_mode != 0u) ? (p.pos0 + nd16_packed_u8(dp, row)) : (p.pos0 + row);
    const ulong slot = (p.store_mode != 0u) ? ulong(row) : ulong(pos % p.ring_cap);

    if (hs >= p.nq + p.nkv) {
        const uint hk = hs - p.nq - p.nkv;
        kv_v[slot * kv_dim + hk * p.hd + d] = v_in[ulong(row) * kv_dim + hk * p.hd + d];
        return;
    }
    const bool is_q = hs < p.nq;
    const uint hh   = is_q ? hs : (hs - p.nq);
    const float x = is_q ? nd16_bf2f(q_in[ulong(row) * (p.nq * p.hd) + hh * p.hd + d])
                         : nd16_bf2f(k_in[ulong(row) * kv_dim + hh * p.hd + d]);
    const float s = simd_sum(x * x);
    if (lane == 0u) {
        tg_ss[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((tg_ss[0] + tg_ss[1]) + tg_ss[2]) + tg_ss[3];
    const float inv = precise::rsqrt(tot / float(p.hd) + p.eps);
    const float w   = nd16_bf2f(is_q ? q_norm[d] : k_norm[d]);
    const float xn  = nd16_rA(nd16_rA(x * inv) * w);
    tg_xn[d] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_hd = p.hd >> 1u;
    const uint i       = (d < half_hd) ? d : (d - half_hd);
    const float other  = tg_xn[(d < half_hd) ? (d + half_hd) : (d - half_hd)];
    const float angle  = float(pos) * inv_freq[i];
    const float cs     = precise::cos(angle);
    const float sn     = precise::sin(angle);
    const float rot    = (d < half_hd) ? (xn * cs - other * sn) : (xn * cs + other * sn);
    if (is_q) {
        q_out[ulong(row) * (p.nq * p.hd) + hh * p.hd + d] = nd16_f2bf(rot);
    } else {
        kv_k[slot * kv_dim + hh * p.hd + d] = nd16_f2bf(rot);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_attn: online-softmax GQA over committed ring [ctx_lo, pos0) and optional block keys block_k/v.
// Grid (nq, rows) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_attn(
    device const ushort*       q       [[buffer(0)]],
    device const ushort*       ring_k  [[buffer(1)]],
    device const ushort*       ring_v  [[buffer(2)]],
    device const ushort*       block_k [[buffer(3)]],
    device const ushort*       block_v [[buffer(4)]],
    device ushort*             out     [[buffer(5)]],
    constant Qw4Nd16AttnParams& p      [[buffer(6)]],
    uint2                      tg      [[threadgroup_position_in_grid]],
    uint                       tid     [[thread_index_in_threadgroup]],
    uint                       sg      [[simdgroup_index_in_threadgroup]],
    uint                       lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4][128];
    const uint hq = tg.x;
    const uint t  = tg.y;
    if (hq >= p.nq || t >= p.rows) {
        return;
    }
    const uint q_dim  = p.nq * p.hd;
    const uint kv_dim = p.nkv * p.hd;
    const uint hk     = hq / (p.nq / p.nkv);
    const uint d0     = lane * 4u;
    const float4 q4 = nd16_bf4(*reinterpret_cast<device const ushort4*>(q + ulong(t) * q_dim + hq * p.hd + d0));

    float  m = -INFINITY;
    float  l = 0.0f;
    float4 o = float4(0.0f);

    const uint ring_hi = (p.in_block != 0u) ? p.pos0 : (p.pos0 + t + 1u);
    for (uint kp = p.ctx_lo + sg; kp < ring_hi; kp += 4u) {
        const ulong off = ulong(kp % p.ring_cap) * kv_dim + hk * p.hd + d0;
        const float4 k4 = nd16_bf4(*reinterpret_cast<device const ushort4*>(ring_k + off));
        const float4 v4 = nd16_bf4(*reinterpret_cast<device const ushort4*>(ring_v + off));
        const float  s  = simd_sum(dot(q4, k4)) * p.scale;
        const float  mn = max(m, s);
        const float  a  = (m == -INFINITY) ? 0.0f : precise::exp(m - mn);
        const float  e  = precise::exp(s - mn);
        l = l * a + e;
        o = o * a + e * v4;
        m = mn;
    }

    if (p.in_block != 0u) {
        const uint mask = p.anc_mask[t];
        for (uint b = sg; b < p.rows; b += 4u) {
            if (((mask >> b) & 1u) == 0u) {
                continue;
            }
            const ulong off = ulong(b) * kv_dim + hk * p.hd + d0;
            const float4 k4 = nd16_bf4(*reinterpret_cast<device const ushort4*>(block_k + off));
            const float4 v4 = nd16_bf4(*reinterpret_cast<device const ushort4*>(block_v + off));
            const float  s  = simd_sum(dot(q4, k4)) * p.scale;
            const float  mn = max(m, s);
            const float  a  = (m == -INFINITY) ? 0.0f : precise::exp(m - mn);
            const float  e  = precise::exp(s - mn);
            l = l * a + e;
            o = o * a + e * v4;
            m = mn;
        }
    }

    if (lane == 0u) {
        tg_m[sg] = m;
        tg_l[sg] = l;
    }
    tg_o[sg][d0 + 0u] = o.x;
    tg_o[sg][d0 + 1u] = o.y;
    tg_o[sg][d0 + 2u] = o.z;
    tg_o[sg][d0 + 3u] = o.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mm = -INFINITY;
    for (uint i = 0u; i < 4u; ++i) {
        mm = max(mm, tg_m[i]);
    }
    float ll = 0.0f;
    float oo = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        if (tg_m[i] != -INFINITY) {
            const float wgt = precise::exp(tg_m[i] - mm);
            ll = ll + tg_l[i] * wgt;
            oo = oo + tg_o[i][tid] * wgt;
        }
    }
    out[ulong(t) * q_dim + hq * p.hd + tid] = nd16_f2bf(ll > 0.0f ? oo / ll : 0.0f);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_swiglu: out[r, i] = rA(rA(silu(g[r, i])) * u[r, i]). Grid (ceil(dim / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_swiglu(
    device const ushort*         g   [[buffer(0)]],
    device const ushort*         u   [[buffer(1)]],
    device ushort*               out [[buffer(2)]],
    constant Qw4Nd16SwigluParams& p  [[buffer(3)]],
    uint2                        tg  [[threadgroup_position_in_grid]],
    uint                         tid [[thread_index_in_threadgroup]])
{
    const uint i = tg.x * 256u + tid;
    const uint r = tg.y;
    if (i >= p.dim || r >= p.rows) {
        return;
    }
    const ulong idx = ulong(r) * p.dim + i;
    const float gv  = nd16_bf2f(g[idx]);
    const float sg  = nd16_rA(gv / (1.0f + precise::exp(-gv)));
    out[idx]        = nd16_f2bf(sg * nd16_bf2f(u[idx]));
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_add_res: y[r, d] = rA(bf(y[r, d]) + bf(x[r, d])). Grid (ceil(dim / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_add_res(
    device const ushort*         x   [[buffer(0)]],
    device ushort*               y   [[buffer(1)]],
    constant Qw4Nd16AddResParams& p  [[buffer(2)]],
    uint2                        tg  [[threadgroup_position_in_grid]],
    uint                         tid [[thread_index_in_threadgroup]])
{
    const uint d = tg.x * 256u + tid;
    const uint r = tg.y;
    if (d >= p.dim || r >= p.rows) {
        return;
    }
    const ulong yi = ulong(r) * p.y_stride + d;
    const ulong xi = ulong(r) * p.x_stride + d;
    y[yi] = nd16_f2bf(nd16_bf2f(y[yi]) + nd16_bf2f(x[xi]));
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_shortlist_top2: exact top-2 shortlist logits per row + LUT map to full-vocab ids, plus softmax
// probabilities over shortlist V_s for branch / Mode B scoring. Lowest index wins logit ties.
// Buffers: 0 logits F32 [rows, logits_stride] | 1 shortlist_lut U32 [V_s] | 2 top_ids I32 [rows, 2]
//   3 top_probs F32 [rows, 2] | 4 params. Grid (rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_shortlist_top2(
    device const float*             logits    [[buffer(0)]],
    device const uint*              lut       [[buffer(1)]],
    device int*                     top_ids   [[buffer(2)]],
    device float*                   top_probs [[buffer(3)]],
    constant Qw4Nd16ShortlistParams& p        [[buffer(4)]],
    uint                            r         [[threadgroup_position_in_grid]],
    uint                            tid       [[thread_index_in_threadgroup]])
{
    threadgroup float tg_v0[256];
    threadgroup uint  tg_i0[256];
    threadgroup float tg_v1[256];
    threadgroup uint  tg_i1[256];
    threadgroup float tg_sum[256];

    if (r >= p.rows) {
        return;
    }
    device const float* row = logits + ulong(r) * p.logits_stride;

    float v0 = -INFINITY;
    uint  i0 = 0xFFFFFFFFu;
    float v1 = -INFINITY;
    uint  i1 = 0xFFFFFFFFu;

    auto push = [&](float v, uint idx) {
        if (v > v0 || (v == v0 && idx < i0)) {
            v1 = v0;
            i1 = i0;
            v0 = v;
            i0 = idx;
        } else if (v > v1 || (v == v1 && idx < i1)) {
            v1 = v;
            i1 = idx;
        }
    };

    for (uint c = tid; c < p.V_s; c += 256u) {
        const float lv = row[c];
        if (lv == lv) {
            push(lv, c);
        }
    }
    tg_v0[tid] = v0;
    tg_i0[tid] = i0;
    tg_v1[tid] = v1;
    tg_i1[tid] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            push(tg_v0[tid + stride], tg_i0[tid + stride]);
            push(tg_v1[tid + stride], tg_i1[tid + stride]);
            tg_v0[tid] = v0;
            tg_i0[tid] = i0;
            tg_v1[tid] = v1;
            tg_i1[tid] = i1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float mx = tg_v0[0];
    float local_sum = 0.0f;
    for (uint c = tid; c < p.V_s; c += 256u) {
        const float lv = row[c];
        if (lv == lv) {
            local_sum += precise::exp(lv - mx);
        }
    }
    tg_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_sum[tid] += tg_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float invZ = (tg_sum[0] > 0.0f) ? (1.0f / tg_sum[0]) : 0.0f;
        const uint si0 = tg_i0[0];
        const uint si1 = (tg_i1[0] < p.V_s) ? tg_i1[0] : si0;
        top_ids[ulong(r) * 2u + 0u] = int(lut[si0]);
        top_ids[ulong(r) * 2u + 1u] = int(lut[si1]);
        top_probs[ulong(r) * 2u + 0u] = precise::exp(tg_v0[0] - mx) * invZ;
        top_probs[ulong(r) * 2u + 1u] = (tg_i1[0] < p.V_s) ? (precise::exp(tg_v1[0] - mx) * invZ) : 0.0f;
    }
}

// =========================================================================================================
// P6W fused ND16 ops (IEEE-strict): rmsnorm_wht128, dyn_conv_wht128, swiglu_wht128, shortlist_top2_reduce
// =========================================================================================================
kernel void qw4_nd16_rmsnorm_wht128(
    device const ushort*             x         [[buffer(0)]],
    device const ushort*             w         [[buffer(1)]],
    device const uint*               sign_bits [[buffer(2)]],
    device ushort*                   y         [[buffer(3)]],
    device ushort*                   rot_out   [[buffer(4)]],
    constant Qw4Nd16RmsNormWhtParams& p        [[buffer(5)]],
    uint                             r         [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]],
    uint                             sg        [[simdgroup_index_in_threadgroup]],
    uint                             lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[8];
    if (r >= p.rows) {
        return;
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device ushort*       yr = y + ulong(r) * p.y_stride;
    device ushort*       rr = rot_out + ulong(r) * p.rot_stride;

    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float v = nd16_bf2f(xr[c]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
        tg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        tot += tg_ss[s];
    }
    const float inv = precise::rsqrt(tot / float(p.dim) + p.eps);
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint nblk = p.dim / 128u;
    for (uint b = sg; b < nblk; b += 8u) {
        const uint k0 = b * 128u + 4u * lane;
        const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, k0);
        const ushort4 x4 = *reinterpret_cast<device const ushort4*>(xr + k0);
        const ushort4 w4 = *reinterpret_cast<device const ushort4*>(w + k0);
        const ushort xv[4] = {x4.x, x4.y, x4.z, x4.w};
        const ushort wv[4] = {w4.x, w4.y, w4.z, w4.w};
        ushort yv[4];
        float  v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            const float wt = (p.add_one != 0u) ? (1.0f + nd16_bf2f(wv[i])) : nd16_bf2f(wv[i]);
            const ushort yb = nd16_f2bf(nd16_rA(nd16_bf2f(xv[i]) * inv) * wt);
            yv[i] = yb;
            v[i] = dq_sign_apply(nd16_bf2f(yb), (sb >> i) & 1u);
        }
        if (p.write_y != 0u) {
            *reinterpret_cast<device ushort4*>(yr + k0) = ushort4(yv[0], yv[1], yv[2], yv[3]);
        }
        dyn_wht128_sg<false>(v, lane);
        *reinterpret_cast<device ushort4*>(rr + k0) = ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    }
}

kernel void qw4_nd16_dyn_conv_wht128(
    device const ushort*             x         [[buffer(0)]],
    device const ushort*             dyn       [[buffer(1)]],
    device const ushort*             base      [[buffer(2)]],
    device const uint*               sign_bits [[buffer(3)]],
    device ushort*                   rot_out   [[buffer(4)]],
    constant Qw4Nd16DynConvWhtParams& p        [[buffer(5)]],
    uint2                            tg        [[threadgroup_position_in_grid]],
    uint                             lane      [[thread_index_in_simdgroup]])
{
    const uint k0 = tg.x * 128u + 4u * lane;
    const uint t  = tg.y;
    if (t >= p.rows || k0 >= p.H) {
        return;
    }
    const ulong drow = ulong(t) * 4u * p.G + ulong(2u * p.branch) * p.G;
    const ulong brow = ulong(2u * p.branch) * p.H;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint  sb   = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, k0);
    const uint  t_loc = (p.block_rows != 0u) ? (t % p.block_rows) : t;
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint ch = k0 + i;
        const uint g  = ch / p.group_size;
        const float k_0 = nd16_bf2f(base[brow + ch]) + nd16_bf2f(dyn[drow + g]);
        float acc = k_0 * nd16_bf2f(x[ulong(t) * p.H + ch]);
        if (t_loc > 0u) {
            const float k_1 = nd16_bf2f(base[brow + p.H + ch]) + nd16_bf2f(dyn[drow + p.G + g]);
            acc = acc + k_1 * nd16_bf2f(x[ulong(t - 1u) * p.H + ch]);
        }
        v[i] = dq_sign_apply(nd16_rA(acc), (sb >> i) & 1u);
    }
    dyn_wht128_sg<false>(v, lane);
    *reinterpret_cast<device ushort4*>(rot_out + ulong(t) * ulong(p.rot_stride) + k0) =
        ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
}

kernel void qw4_nd16_swiglu_wht128(
    device const ushort*            g         [[buffer(0)]],
    device const ushort*            u         [[buffer(1)]],
    device const uint*              sign_bits [[buffer(2)]],
    device ushort*                  rot_out   [[buffer(3)]],
    constant Qw4Nd16SwigluWhtParams& p        [[buffer(4)]],
    uint2                           tg        [[threadgroup_position_in_grid]],
    uint                            lane      [[thread_index_in_simdgroup]])
{
    const uint k0 = tg.x * 128u + 4u * lane;
    const uint r  = tg.y;
    if (r >= p.rows || k0 >= p.dim) {
        return;
    }
    const ulong idx  = ulong(r) * p.dim + k0;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint  sb   = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, k0);
    const ushort4 g4 = *reinterpret_cast<device const ushort4*>(g + idx);
    const ushort4 u4 = *reinterpret_cast<device const ushort4*>(u + idx);
    const ushort gv_arr[4] = {g4.x, g4.y, g4.z, g4.w};
    const ushort uv_arr[4] = {u4.x, u4.y, u4.z, u4.w};
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const float gv = nd16_bf2f(gv_arr[i]);
        const float sg = nd16_rA(gv / (1.0f + precise::exp(-gv)));
        const float h  = nd16_rA(sg * nd16_bf2f(uv_arr[i]));
        v[i] = dq_sign_apply(h, (sb >> i) & 1u);
    }
    dyn_wht128_sg<false>(v, lane);
    *reinterpret_cast<device ushort4*>(rot_out + ulong(r) * ulong(p.rot_stride) + k0) =
        ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
}

kernel void qw4_nd16_shortlist_top2_reduce(
    device const Qw4Nd16ShortlistBlock* blocks    [[buffer(0)]],
    device const uint*                  lut       [[buffer(1)]],
    device int*                         top_ids   [[buffer(2)]],
    device float*                       top_probs [[buffer(3)]],
    constant Qw4Nd16ShortlistReduceParams& p      [[buffer(4)]],
    uint                                r         [[threadgroup_position_in_grid]],
    uint                                tid       [[thread_index_in_threadgroup]])
{
    threadgroup float tg_v0[256];
    threadgroup uint  tg_i0[256];
    threadgroup float tg_v1[256];
    threadgroup uint  tg_i1[256];
    threadgroup float tg_sum[256];

    if (r >= p.rows) {
        return;
    }
    device const Qw4Nd16ShortlistBlock* row_blk = blocks + ulong(r) * ulong(p.n_blocks);

    float v0 = -INFINITY, v1 = -INFINITY;
    uint  i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;
    auto push = [&](float v, uint idx) {
        if (v > v0 || (v == v0 && idx < i0)) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = idx;
        } else if (v > v1 || (v == v1 && idx < i1)) {
            v1 = v;  i1 = idx;
        }
    };

    for (uint b = tid; b < p.n_blocks; b += 256u) {
        const Qw4Nd16ShortlistBlock blk = row_blk[b];
        if (blk.i0 < p.V_s) push(blk.v0, blk.i0);
        if (blk.i1 < p.V_s) push(blk.v1, blk.i1);
    }
    tg_v0[tid] = v0; tg_i0[tid] = i0;
    tg_v1[tid] = v1; tg_i1[tid] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            push(tg_v0[tid + stride], tg_i0[tid + stride]);
            push(tg_v1[tid + stride], tg_i1[tid + stride]);
            tg_v0[tid] = v0; tg_i0[tid] = i0;
            tg_v1[tid] = v1; tg_i1[tid] = i1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float mx = tg_v0[0];
    float local_sum = 0.0f;
    if (mx > -INFINITY) {
        for (uint b = tid; b < p.n_blocks; b += 256u) {
            const Qw4Nd16ShortlistBlock blk = row_blk[b];
            if (blk.sum_exp > 0.0f && blk.v0 > -INFINITY) {
                local_sum += blk.sum_exp * precise::exp(blk.v0 - mx);
            }
        }
    }
    tg_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_sum[tid] += tg_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float invZ = (tg_sum[0] > 0.0f) ? (1.0f / tg_sum[0]) : 0.0f;
        const uint si0 = tg_i0[0];
        const uint si1 = (tg_i1[0] < p.V_s) ? tg_i1[0] : si0;
        top_ids[ulong(r) * 2u + 0u] = (si0 < p.V_s) ? int(lut[si0]) : -1;
        top_ids[ulong(r) * 2u + 1u] = (si1 < p.V_s) ? int(lut[si1]) : -1;
        top_probs[ulong(r) * 2u + 0u] = (si0 < p.V_s) ? (precise::exp(tg_v0[0] - mx) * invZ) : 0.0f;
        top_probs[ulong(r) * 2u + 1u] = (tg_i1[0] < p.V_s) ? (precise::exp(tg_v1[0] - mx) * invZ) : 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_wht128_rows: pre-rotates [rows, cols] BF16 -> [rows, out_stride] rA(H_128(sigma * x)) BF16.
// Grid (cols / 128, rows) x 32 threads (1 simdgroup per 128-col chunk, zero threadgroup barriers).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_wht128_rows(
    device const ushort*      x         [[buffer(0)]],
    device const uint*        sign_bits [[buffer(1)]],
    device ushort*            out       [[buffer(2)]],
    constant Qw4Nd16WhtParams& p        [[buffer(3)]],
    uint2                     tg        [[threadgroup_position_in_grid]],
    uint                      lane      [[thread_index_in_simdgroup]])
{
    const uint kb = tg.x;
    const uint r  = tg.y;
    const uint k0 = kb * 128u;
    if (r >= p.rows || k0 >= p.cols) {
        return;
    }
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    dq_wht_load_rotate<128u>(v, x, false, ulong(r) * ulong(p.x_stride), k0, p.sign_mode, sign_bits, seed, lane);
    *reinterpret_cast<device ushort4*>(out + ulong(r) * ulong(p.out_stride) + k0 + 4u * lane) =
        ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_copy_strided: copies BF16 [rows, cols] into strided destination rows (used for X_39 pre-mixer taps).
// Grid (ceil(cols / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_copy_strided(
    device const ushort*      src [[buffer(0)]],
    device ushort*            dst [[buffer(1)]],
    constant Qw4Nd16CopyParams& p [[buffer(2)]],
    uint2                     tg  [[threadgroup_position_in_grid]],
    uint                      tid [[thread_index_in_threadgroup]])
{
    const uint c = tg.x * 256u + tid;
    const uint r = tg.y;
    if (c >= p.cols || r >= p.rows) {
        return;
    }
    dst[ulong(r) * p.dst_stride + c] = src[ulong(r) * p.src_stride + c];
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_dyn_conv (DFlash2-NAX): grouped dynamic causal 2-tap conv of one branch + optional residual.
//   acc = (base[2b, ch] + dyn[t, 2b, g]) * x[t, ch]
//   t > 0:      acc += (base[2b + 1, ch] + dyn[t, 2b + 1, g]) * x[t - 1, ch]
//   has_res:    acc += res[t, ch]
//   out[t, ch] = rA(acc);  g = ch / group_size. dyn row stride = 4 * G.
// Each thread reads res[t, ch] / x[t, ch] / x[t - 1, ch] and writes only out[t, ch]; out may alias res (same
// element, read-before-write in one thread) but must NOT alias x (x[t - 1, ch] belongs to another threadgroup).
// Grid (ceil(H / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_dyn_conv(
    device const ushort*           x    [[buffer(0)]],
    device const ushort*           dyn  [[buffer(1)]],
    device const ushort*           base [[buffer(2)]],
    device const ushort*           res  [[buffer(3)]],
    device ushort*                 out  [[buffer(4)]],
    constant Qw4Nd16DynConvParams& p    [[buffer(5)]],
    uint2                          tg   [[threadgroup_position_in_grid]],
    uint                           tid  [[thread_index_in_threadgroup]])
{
    const uint ch = tg.x * 256u + tid;
    const uint t  = tg.y;
    if (ch >= p.H || t >= p.rows) {
        return;
    }
    const uint  g    = ch / p.group_size;
    const ulong drow = ulong(t) * 4u * p.G + ulong(2u * p.branch) * p.G;
    const ulong brow = ulong(2u * p.branch) * p.H;
    const float k0   = nd16_bf2f(base[brow + ch]) + nd16_bf2f(dyn[drow + g]);
    float acc        = k0 * nd16_bf2f(x[ulong(t) * p.H + ch]);
    const uint  t_loc = (p.block_rows != 0u) ? (t % p.block_rows) : t;
    if (t_loc > 0u) {
        const float k1 = nd16_bf2f(base[brow + p.H + ch]) + nd16_bf2f(dyn[drow + p.G + g]);
        acc = acc + k1 * nd16_bf2f(x[ulong(t - 1u) * p.H + ch]);
    }
    if (p.has_res != 0u) {
        acc = acc + nd16_bf2f(res[ulong(t) * p.H + ch]);
    }
    out[ulong(t) * p.H + ch] = nd16_f2bf(acc);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_shortlist_topk (Phase T / SoloSpec LiteTree, K = 16): single-pass exact top-16 + full-shortlist
// log-softmax + none mass, plus the legacy top-2 outputs bit-identical to qw4_nd16_shortlist_top2.
// Thread tid owns shortlist indices c = tid + 256 * j and keeps a register-sorted local top-16 (logit desc, index asc;
// NaN skipped). 16 extraction rounds then pick the global winner (simd butterfly + 8-way threadgroup merge); the owner
// thread (winner index & 255) pops its head. The softmax denominator reuses top2's exact strided sum + 128 -> 1 tree.
// Buffers: 0 logits F32 [rows, logits_stride] | 1 lut U32 [V_s] | 2 top_ids I32 [rows, 2] | 3 top_probs F32 [rows, 2]
//   4 top_k_ids I32 [rows, 16] | 5 top_k_lp F32 [rows, 16] | 6 none_lp F32 [rows] | 7 params. Grid (rows) x 256.
// ---------------------------------------------------------------------------------------------------------
static inline bool nd16_topk_better(float va, uint ia, float vb, uint ib) {
    return va > vb || (va == vb && ia < ib);
}

kernel void qw4_nd16_shortlist_topk(
    device const float*             logits    [[buffer(0)]],
    device const uint*              lut       [[buffer(1)]],
    device int*                     top_ids   [[buffer(2)]],
    device float*                   top_probs [[buffer(3)]],
    device int*                     top_k_ids [[buffer(4)]],
    device float*                   top_k_lp  [[buffer(5)]],
    device float*                   none_lp   [[buffer(6)]],
    constant Qw4Nd16ShortlistParams& p        [[buffer(7)]],
    uint                            r         [[threadgroup_position_in_grid]],
    uint                            tid       [[thread_index_in_threadgroup]],
    uint                            sg        [[simdgroup_index_in_threadgroup]],
    uint                            lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_sum[256];
    threadgroup float tg_bv[8];
    threadgroup uint  tg_bi[8];
    threadgroup float tg_kv[QW4_ND16_TOPK];
    threadgroup uint  tg_ki[QW4_ND16_TOPK];

    if (r >= p.rows) {
        return;
    }
    device const float* row = logits + ulong(r) * p.logits_stride;

    float lv[QW4_ND16_TOPK];
    uint  li[QW4_ND16_TOPK];
    uint  n = 0u;
    for (uint c = tid; c < p.V_s; c += 256u) {
        const float v = row[c];
        if (!(v == v)) {
            continue;
        }
        // Indices arrive ascending per thread: an equal logit never displaces an earlier (lower-index) entry.
        if (n == QW4_ND16_TOPK && !(v > lv[QW4_ND16_TOPK - 1u])) {
            continue;
        }
        uint pos = (n < QW4_ND16_TOPK) ? n : (QW4_ND16_TOPK - 1u);
        while (pos > 0u && v > lv[pos - 1u]) {
            lv[pos] = lv[pos - 1u];
            li[pos] = li[pos - 1u];
            --pos;
        }
        lv[pos] = v;
        li[pos] = c;
        if (n < QW4_ND16_TOPK) {
            ++n;
        }
    }

    uint head = 0u;
    for (uint k = 0u; k < QW4_ND16_TOPK; ++k) {
        float hv = (head < n) ? lv[head] : -INFINITY;
        uint  hi = (head < n) ? li[head] : 0xFFFFFFFFu;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(hv, off);
            const uint  oi = simd_shuffle_xor(hi, off);
            if (nd16_topk_better(ov, oi, hv, hi)) {
                hv = ov;
                hi = oi;
            }
        }
        if (lane == 0u) {
            tg_bv[sg] = hv;
            tg_bi[sg] = hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = tg_bv[0];
        uint  wi = tg_bi[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (nd16_topk_better(tg_bv[s], tg_bi[s], wv, wi)) {
                wv = tg_bv[s];
                wi = tg_bi[s];
            }
        }
        if (tid == 0u) {
            tg_kv[k] = wv;
            tg_ki[k] = wi;
        }
        if (wi != 0xFFFFFFFFu && (wi & 255u) == tid) {
            ++head;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Softmax denominator: identical arithmetic + reduction order to qw4_nd16_shortlist_top2 whenever the row max is
    // finite. Degenerate rows (V_s == 0, all NaN, max == -inf or +inf) skip the sum (Z = 0) and emit clean outputs:
    // probabilities 0, top_k_lp -inf, none_lp 0 (all mass on `none`); ids still map every non-NaN candidate.
    const float mx  = tg_kv[0];
    const bool  fin = isfinite(mx);
    float local_sum = 0.0f;
    for (uint c = tid; fin && c < p.V_s; c += 256u) {
        const float lvv = row[c];
        if (lvv == lvv) {
            local_sum += precise::exp(lvv - mx);
        }
    }
    tg_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_sum[tid] += tg_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float Z    = tg_sum[0];
        const float invZ = (Z > 0.0f) ? (1.0f / Z) : 0.0f;
        const float logZ = precise::log(Z);
        const uint si0 = tg_ki[0];
        const uint si1 = (tg_ki[1] < p.V_s) ? tg_ki[1] : si0;
        top_ids[ulong(r) * 2u + 0u] = (si0 < p.V_s) ? int(lut[si0]) : -1;
        top_ids[ulong(r) * 2u + 1u] = (si1 < p.V_s) ? int(lut[si1]) : -1;
        top_probs[ulong(r) * 2u + 0u] = (fin && si0 < p.V_s) ? (precise::exp(tg_kv[0] - mx) * invZ) : 0.0f;
        top_probs[ulong(r) * 2u + 1u] =
            (fin && tg_ki[1] < p.V_s) ? (precise::exp(tg_kv[1] - mx) * invZ) : 0.0f;

        float mass = 0.0f;
        for (uint k = 0u; k < QW4_ND16_TOPK; ++k) {
            const ulong o = ulong(r) * QW4_ND16_TOPK + k;
            if (tg_ki[k] < p.V_s) {
                top_k_ids[o] = int(lut[tg_ki[k]]);
                if (fin) {
                    const float lp = (tg_kv[k] - mx) - logZ;
                    top_k_lp[o]    = lp;
                    mass += precise::exp(lp);
                } else {
                    top_k_lp[o] = -INFINITY;
                }
            } else {
                top_k_ids[o] = -1;
                top_k_lp[o]  = -INFINITY;
            }
        }
        none_lp[r] = precise::log(max(QW4_ND16_NONE_FLOOR, 1.0f - mass));
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_embed_carry (Phase T / SoloSpec Prediction Carry): x0 [rows, H] BF16 from embed [V, H] (see qw4_nd16.h).
// Buffers: 0 embed BF16 [V, H] | 1 carry_id I32 [rows, carry_stride] | 2 carry_w F32 [rows, carry_stride]
//   3 x0 BF16 [rows, H] | 4 params. Grid (ceil(H / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_embed_carry(
    device const ushort*             embed    [[buffer(0)]],
    device const int*                carry_id [[buffer(1)]],
    device const float*              carry_w  [[buffer(2)]],
    device ushort*                   x0       [[buffer(3)]],
    constant Qw4Nd16EmbedCarryParams& p       [[buffer(4)]],
    uint2                            tg       [[threadgroup_position_in_grid]],
    uint                             tid      [[thread_index_in_threadgroup]])
{
    const uint h = tg.x * 256u + tid;
    const uint r = tg.y;
    if (h >= p.H || r >= p.rows) {
        return;
    }
    device ushort* out = x0 + ulong(r) * p.H + h;
    if (r == 0u) {
        *out = embed[ulong(p.anchor_tok) * p.H + h];
        return;
    }
    const ushort em_bits = embed[ulong(p.mask_id) * p.H + h];
    if (r > p.carry_rows || p.beta == 0.0f) {
        *out = em_bits;
        return;
    }
    device const int*   ids = carry_id + ulong(r) * p.carry_stride;
    device const float* ws  = carry_w + ulong(r) * p.carry_stride;
    float wsum = 0.0f;
    for (uint c = 0u; c < p.k_carry; ++c) {
        const int id = ids[c];
        if (id >= 0 && uint(id) < p.V) {
            wsum += ws[c];
        }
    }
    if (wsum == 0.0f) {
        *out = em_bits;
        return;
    }
    float acc = 0.0f;
    for (uint c = 0u; c < p.k_carry; ++c) {
        const int id = ids[c];
        if (id >= 0 && uint(id) < p.V) {
            acc = fma(ws[c], nd16_bf2f(embed[ulong(id) * p.H + h]), acc);
        }
    }
    const float base = (1.0f - p.beta) * nd16_bf2f(em_bits);
    *out = nd16_f2bf(fma(p.beta, acc, base));
}

// =========================================================================================================
// Phase W (P6W): A8 (int8 x int4 -> int32) ND16 activation quantizers & split-K reduce (IEEE-strict).
// Exact same per-128-block symmetric int8 recipe as dyn_dq_wht128_i8s_prefill (s = max|v| / 127, [-127, 127]).
// =========================================================================================================
static inline void nd16_store_q8_block(thread const float* v, device char* q_out, device float* sx_out,
                                       ulong q_row_off, ulong sx_row_off, uint b, uint lane) {
    const float amax = simd_max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
    const float s = amax / 127.0f;
    char o[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        o[i] = (s > 0.0f) ? char(clamp(rint(v[i] / s), -127.0f, 127.0f)) : char(0);
    }
    *reinterpret_cast<device char4*>(q_out + q_row_off + ulong(b) * 128ul + 4ul * lane) =
        char4(o[0], o[1], o[2], o[3]);
    if (lane == 0u) {
        sx_out[sx_row_off + b] = s;
    }
}

kernel void qw4_nd16_wht128_q8_rows(
    device const ushort*       x         [[buffer(0)]],
    device const uint*         sign_bits [[buffer(1)]],
    device char*               q_out     [[buffer(2)]],
    device float*              sx_out    [[buffer(3)]],
    constant Qw4Nd16WhtParams& p         [[buffer(4)]],
    uint2                      tg        [[threadgroup_position_in_grid]],
    uint                       lane      [[thread_index_in_simdgroup]])
{
    const uint kb = tg.x;
    const uint r  = tg.y;
    const uint k0 = kb * 128u;
    if (r >= p.rows || k0 >= p.cols) {
        return;
    }
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    dq_wht_load_rotate<128u>(v, x, false, ulong(r) * ulong(p.x_stride), k0, p.sign_mode, sign_bits, seed, lane);
    const uint nblk = p.cols / 128u;
    nd16_store_q8_block(v, q_out, sx_out, ulong(r) * ulong(p.out_stride), ulong(r) * ulong(nblk), kb, lane);
}

kernel void qw4_nd16_rmsnorm_wht128_q8(
    device const ushort*             x         [[buffer(0)]],
    device const ushort*             w         [[buffer(1)]],
    device const uint*               sign_bits [[buffer(2)]],
    device ushort*                   y         [[buffer(3)]],
    device char*                     q_out     [[buffer(4)]],
    device float*                    sx_out    [[buffer(5)]],
    constant Qw4Nd16RmsNormWhtParams& p        [[buffer(6)]],
    uint                             r         [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]],
    uint                             sg        [[simdgroup_index_in_threadgroup]],
    uint                             lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[8];
    if (r >= p.rows) {
        return;
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device ushort*       yr = y + ulong(r) * p.y_stride;

    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float v = nd16_bf2f(xr[c]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
        tg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        tot += tg_ss[s];
    }
    const float inv = precise::rsqrt(tot / float(p.dim) + p.eps);
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint nblk = p.dim / 128u;
    const ulong q_off = ulong(r) * ulong(p.rot_stride);
    const ulong sx_off = ulong(r) * ulong(nblk);
    for (uint b = sg; b < nblk; b += 8u) {
        const uint k0 = b * 128u + 4u * lane;
        const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, k0);
        const ushort4 x4 = *reinterpret_cast<device const ushort4*>(xr + k0);
        const ushort4 w4 = *reinterpret_cast<device const ushort4*>(w + k0);
        const ushort xv[4] = {x4.x, x4.y, x4.z, x4.w};
        const ushort wv[4] = {w4.x, w4.y, w4.z, w4.w};
        ushort yv[4];
        float  v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            const float wt = (p.add_one != 0u) ? (1.0f + nd16_bf2f(wv[i])) : nd16_bf2f(wv[i]);
            const ushort yb = nd16_f2bf(nd16_rA(nd16_bf2f(xv[i]) * inv) * wt);
            yv[i] = yb;
            v[i] = dq_sign_apply(nd16_bf2f(yb), (sb >> i) & 1u);
        }
        if (p.write_y != 0u) {
            *reinterpret_cast<device ushort4*>(yr + k0) = ushort4(yv[0], yv[1], yv[2], yv[3]);
        }
        dyn_wht128_sg<false>(v, lane);
        nd16_store_q8_block(v, q_out, sx_out, q_off, sx_off, b, lane);
    }
}

kernel void qw4_nd16_dyn_conv_wht128_q8(
    device const ushort*             x         [[buffer(0)]],
    device const ushort*             dyn       [[buffer(1)]],
    device const ushort*             base      [[buffer(2)]],
    device const uint*               sign_bits [[buffer(3)]],
    device char*                     q_out     [[buffer(4)]],
    device float*                    sx_out    [[buffer(5)]],
    constant Qw4Nd16DynConvWhtParams& p        [[buffer(6)]],
    uint2                            tg        [[threadgroup_position_in_grid]],
    uint                             lane      [[thread_index_in_simdgroup]])
{
    const uint kb = tg.x;
    const uint k0 = kb * 128u + 4u * lane;
    const uint t  = tg.y;
    if (t >= p.rows || k0 >= p.H) {
        return;
    }
    const ulong drow = ulong(t) * 4u * p.G + ulong(2u * p.branch) * p.G;
    const ulong brow = ulong(2u * p.branch) * p.H;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint  sb   = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, k0);
    const uint  t_loc = (p.block_rows != 0u) ? (t % p.block_rows) : t;
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint ch = k0 + i;
        const uint g  = ch / p.group_size;
        const float k_0 = nd16_bf2f(base[brow + ch]) + nd16_bf2f(dyn[drow + g]);
        float acc = k_0 * nd16_bf2f(x[ulong(t) * p.H + ch]);
        if (t_loc > 0u) {
            const float k_1 = nd16_bf2f(base[brow + p.H + ch]) + nd16_bf2f(dyn[drow + p.G + g]);
            acc = acc + k_1 * nd16_bf2f(x[ulong(t - 1u) * p.H + ch]);
        }
        v[i] = dq_sign_apply(nd16_rA(acc), (sb >> i) & 1u);
    }
    dyn_wht128_sg<false>(v, lane);
    const uint nblk = p.H / 128u;
    nd16_store_q8_block(v, q_out, sx_out, ulong(t) * ulong(p.rot_stride), ulong(t) * ulong(nblk), kb, lane);
}

kernel void qw4_nd16_swiglu_wht128_q8(
    device const ushort*            g         [[buffer(0)]],
    device const ushort*            u         [[buffer(1)]],
    device const uint*              sign_bits [[buffer(2)]],
    device char*                    q_out     [[buffer(3)]],
    device float*                   sx_out    [[buffer(4)]],
    constant Qw4Nd16SwigluWhtParams& p        [[buffer(5)]],
    uint2                           tg        [[threadgroup_position_in_grid]],
    uint                            lane      [[thread_index_in_simdgroup]])
{
    const uint kb = tg.x;
    const uint k0 = kb * 128u + 4u * lane;
    const uint r  = tg.y;
    if (r >= p.rows || k0 >= p.dim) {
        return;
    }
    const ulong idx  = ulong(r) * p.dim + k0;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint  sb   = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, k0);
    const ushort4 g4 = *reinterpret_cast<device const ushort4*>(g + idx);
    const ushort4 u4 = *reinterpret_cast<device const ushort4*>(u + idx);
    const ushort gv_arr[4] = {g4.x, g4.y, g4.z, g4.w};
    const ushort uv_arr[4] = {u4.x, u4.y, u4.z, u4.w};
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const float gv = nd16_bf2f(gv_arr[i]);
        const float sg = nd16_rA(gv / (1.0f + precise::exp(-gv)));
        const float h  = nd16_rA(sg * nd16_bf2f(uv_arr[i]));
        v[i] = dq_sign_apply(h, (sb >> i) & 1u);
    }
    dyn_wht128_sg<false>(v, lane);
    const uint nblk = p.dim / 128u;
    nd16_store_q8_block(v, q_out, sx_out, ulong(r) * ulong(p.rot_stride), ulong(r) * ulong(nblk), kb, lane);
}

kernel void qw4_nd16_sk_reduce(
    device const float*            part [[buffer(0)]],
    device void*                   y    [[buffer(1)]],
    constant Qw4Nd16SkReduceParams& p   [[buffer(2)]],
    uint2                          tg   [[threadgroup_position_in_grid]],
    uint                           tid  [[thread_index_in_threadgroup]])
{
    const uint n = tg.x * 256u + tid;
    const uint m = tg.y;
    if (n >= p.N || m >= p.M) {
        return;
    }
    const ulong stride_s = ulong(p.M) * ulong(p.N);
    const ulong off = ulong(m) * ulong(p.N) + n;
    float acc = 0.0f;
    for (uint s = 0u; s < p.S; ++s) {
        acc += part[ulong(s) * stride_s + off];
    }
    const ulong yidx = ulong(m) * ulong(p.y_stride) + n;
    if ((p.mode & QW4_ND16_MODE_OUT_F32) != 0u) {
        reinterpret_cast<device float*>(y)[yidx] = acc;
    } else if ((p.mode & QW4_ND16_MODE_RESIDUAL) != 0u) {
        device ushort* yb = reinterpret_cast<device ushort*>(y);
        yb[yidx] = nd16_f2bf(nd16_bf2f(yb[yidx]) + nd16_rA(acc));
    } else {
        reinterpret_cast<device ushort*>(y)[yidx] = nd16_f2bf(acc);
    }
}

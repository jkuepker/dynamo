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
    if (t > 0u) {
        const float k1 = nd16_bf2f(base[brow + p.H + ch]) + nd16_bf2f(dyn[drow + p.G + g]);
        acc = acc + k1 * nd16_bf2f(x[ulong(t - 1u) * p.H + ch]);
    }
    if (p.has_res != 0u) {
        acc = acc + nd16_bf2f(res[ulong(t) * p.H + ch]);
    }
    out[ulong(t) * p.H + ch] = nd16_f2bf(acc);
}

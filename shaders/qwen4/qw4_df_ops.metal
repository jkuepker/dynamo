// shaders/qwen4/qw4_df_ops.metal — standalone Qwen4 DFlash2 drafter kernels (spec §2.4), IEEE-strict.
//
// File name carries no `nax|prefill|screen` token => compiled `-fno-fast-math` (AGENTS.md §1.5).
// Host twin + CPU FP32/FP64 oracle: src/models/qwen4/qwen4_dflash.cpp (G0: tests/qwen4/test_qwen4_dflash.cpp).
//
// Conventions: BF16 tensors are raw uint16 bit patterns; `rA(x)` = round-to-nearest-even to BF16. Every kernel
// is deterministic (fixed per-lane accumulation order, fixed simd/threadgroup reduction trees, no atomics), and
// row r of an R-row dispatch never depends on R or on the other rows (rows-exact), so a ring row ingested in a
// 1-row call is bit-identical to the same row ingested inside a 64-row call.
//
//   qw4_df_linear_bf16 : y[r, n] = rA(sum_k x[r, k] * W[n, k])  (FP32 accumulate)  or FP32 when out_f32
//   qw4_df_rmsnorm     : y = rA(x * (1 / sqrt(mean(x^2) + eps)) * w)                (plain `w`, no `1 + w`)
//   qw4_df_dyn_conv    : grouped dynamic causal conv (k = 2) of one branch + optional residual
//   qw4_df_qk_rope     : per-head RMSNorm (q_norm / k_norm) + NeoX RoPE; K/V written to the ring row pos % cap
//   qw4_df_attn        : causal GQA attention over ring keys [ctx_lo, pos0 + t] (online softmax, 4 key lanes)
//   qw4_df_swiglu      : m = rA(rA(silu(g)) * u)

#include <metal_stdlib>

using namespace metal;

// ---------------------------------------------------------------------------------------------------------
// Parameter blocks (byte-identical to the host structs in qwen4_dflash.cpp)
// ---------------------------------------------------------------------------------------------------------
struct Qw4DfLinParams {
    uint M, N, K, x_stride, y_stride, out_f32, pad0, pad1;
};

struct Qw4DfNormParams {
    uint  rows, dim, x_stride, y_stride;
    float eps;
    uint  pad0, pad1, pad2;
};

struct Qw4DfConvParams {
    uint T, H, group_size, G, branch, has_res, pad0, pad1;
};

struct Qw4DfRopeParams {
    uint  rows, nq, nkv, hd, pos0, ring_cap, pad0, pad1;
    float eps;
    uint  pad2, pad3, pad4;
};

struct Qw4DfAttnParams {
    uint  T, pos0, nq, nkv, hd, ring_cap, ctx_lo, pad0;
    float scale;
    uint  pad1, pad2, pad3;
};

struct Qw4DfSwigluParams {
    uint T, I, pad0, pad1;
};

// ---------------------------------------------------------------------------------------------------------
// BF16 helpers
// ---------------------------------------------------------------------------------------------------------
static inline float qw4_df_bf(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline ushort qw4_df_ra(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort(0x7FC0u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

static inline float4 qw4_df_bf4(ushort4 v) {
    return float4(qw4_df_bf(v.x), qw4_df_bf(v.y), qw4_df_bf(v.z), qw4_df_bf(v.w));
}

// ---------------------------------------------------------------------------------------------------------
// Dense BF16 linear. Grid (ceil(N / 8), ceil(M / 8)) x 256 threads: simdgroup sg owns output n = 8 * tg.x + sg
// for the 8 rows r0 = 8 * tg.y .. r0 + 7. Lane l accumulates k = 4l, 4l + 128, ... (4 sequential FMAs per step),
// then simd_sum. Requires K % 4 == 0 and x_stride % 4 == 0 (8 B aligned ushort4 loads).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_df_linear_bf16(
    device const ushort*         x    [[buffer(0)]],
    device const ushort*         w    [[buffer(1)]],
    device void*                 y    [[buffer(2)]],
    constant Qw4DfLinParams&     p    [[buffer(3)]],
    uint2                        tg   [[threadgroup_position_in_grid]],
    uint                         sg   [[simdgroup_index_in_threadgroup]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    const uint n = tg.x * 8u + sg;
    if (n >= p.N) {
        return;  // uniform per simdgroup
    }
    const uint r0 = tg.y * 8u;
    if (r0 >= p.M) {
        return;
    }
    const uint R = min(8u, p.M - r0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    device const ushort* wr = w + ulong(n) * p.K;
    for (uint k = lane * 4u; k < p.K; k += 128u) {
        const float4 wf = qw4_df_bf4(*reinterpret_cast<device const ushort4*>(wr + k));
        for (uint r = 0u; r < 8u; ++r) {
            if (r < R) {
                const float4 xf =
                    qw4_df_bf4(*reinterpret_cast<device const ushort4*>(x + ulong(r0 + r) * p.x_stride + k));
                float a = acc[r];
                a = fma(xf.x, wf.x, a);
                a = fma(xf.y, wf.y, a);
                a = fma(xf.z, wf.z, a);
                a = fma(xf.w, wf.w, a);
                acc[r] = a;
            }
        }
    }
    for (uint r = 0u; r < 8u; ++r) {
        if (r < R) {
            const float v = simd_sum(acc[r]);
            if (lane == 0u) {
                const ulong o = ulong(r0 + r) * p.y_stride + n;
                if (p.out_f32 != 0u) {
                    static_cast<device float*>(y)[o] = v;
                } else {
                    static_cast<device ushort*>(y)[o] = qw4_df_ra(v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// RMSNorm (plain weight). Grid = rows threadgroups x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_df_rmsnorm(
    device const ushort*         x    [[buffer(0)]],
    device const ushort*         w    [[buffer(1)]],
    device ushort*               y    [[buffer(2)]],
    constant Qw4DfNormParams&    p    [[buffer(3)]],
    uint                         r    [[threadgroup_position_in_grid]],
    uint                         tid  [[thread_index_in_threadgroup]],
    uint                         sg   [[simdgroup_index_in_threadgroup]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[8];
    if (r >= p.rows) {
        return;  // uniform per threadgroup
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device ushort*       yr = y + ulong(r) * p.y_stride;
    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float v = qw4_df_bf(xr[c]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
        tg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        tot += tg_ss[i];
    }
    const float inv = 1.0f / sqrt(tot / float(p.dim) + p.eps);
    for (uint c = tid; c < p.dim; c += 256u) {
        yr[c] = qw4_df_ra((qw4_df_bf(xr[c]) * inv) * qw4_df_bf(w[c]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Grouped dynamic causal conv, kernel size 2, one branch b (0 = pre-projection, 1 = post-projection):
//   y[t, c] = (base[b, 0, c] + dyn[t, b, 0, g]) * x[t, c] + (base[b, 1, c] + dyn[t, b, 1, g]) * x[t - 1, c]
//   (second term only for t > 0: the block is the conv history), g = c / group_size,
//   dyn row layout [2 (branch), 2 (tap), G] (kernel_projection rows in checkpoint order), then
//   out = rA(y + residual) when has_res. `out` may alias `res` (element-wise read-then-write).
// Grid (ceil(H / 256), T) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_df_dyn_conv(
    device const ushort*         x    [[buffer(0)]],
    device const ushort*         dyn  [[buffer(1)]],
    device const ushort*         base [[buffer(2)]],
    device const ushort*         res  [[buffer(3)]],
    device ushort*               out  [[buffer(4)]],
    constant Qw4DfConvParams&    p    [[buffer(5)]],
    uint2                        tg   [[threadgroup_position_in_grid]],
    uint                         tid  [[thread_index_in_threadgroup]])
{
    const uint c = tg.x * 256u + tid;
    const uint t = tg.y;
    if (c >= p.H || t >= p.T) {
        return;
    }
    const uint g = c / p.group_size;
    device const ushort* drow = dyn + ulong(t) * (4u * p.G) + (2u * p.branch) * p.G;
    device const ushort* brow = base + ulong(2u * p.branch) * p.H;
    const float k0 = qw4_df_bf(brow[c]) + qw4_df_bf(drow[g]);
    float acc = k0 * qw4_df_bf(x[ulong(t) * p.H + c]);
    if (t > 0u) {
        const float k1 = qw4_df_bf(brow[p.H + c]) + qw4_df_bf(drow[p.G + g]);
        acc = acc + k1 * qw4_df_bf(x[ulong(t - 1u) * p.H + c]);
    }
    if (p.has_res != 0u) {
        acc = acc + qw4_df_bf(res[ulong(t) * p.H + c]);
    }
    out[ulong(t) * p.H + c] = qw4_df_ra(acc);
}

// ---------------------------------------------------------------------------------------------------------
// Per-head RMSNorm + NeoX RoPE + ring write. Grid (nq + 2 * nkv, rows) x hd threads (hd == 128).
//   head slot hs < nq          : q head      -> q_out[row, hs * hd + d]
//   nq <= hs < nq + nkv        : k head      -> ring_k[(pos0 + row) % cap, (hs - nq) * hd + d]
//   hs >= nq + nkv             : v head copy -> ring_v[(pos0 + row) % cap, ...]
//   xn = rA(x * inv_rms * w);  out = rA(xn[d] * cos + sign * xn[partner] * sin),
//   angle = float(pos) * inv_freq[d % (hd / 2)] (FP32, host table), sign = -1 for d < hd / 2.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_df_qk_rope(
    device const ushort*         q_in     [[buffer(0)]],
    device const ushort*         k_in     [[buffer(1)]],
    device const ushort*         v_in     [[buffer(2)]],
    device const ushort*         q_norm   [[buffer(3)]],
    device const ushort*         k_norm   [[buffer(4)]],
    device ushort*               q_out    [[buffer(5)]],
    device ushort*               ring_k   [[buffer(6)]],
    device ushort*               ring_v   [[buffer(7)]],
    device const float*          inv_freq [[buffer(8)]],
    constant Qw4DfRopeParams&    p        [[buffer(9)]],
    uint2                        tg       [[threadgroup_position_in_grid]],
    uint                         d        [[thread_index_in_threadgroup]],
    uint                         sg       [[simdgroup_index_in_threadgroup]],
    uint                         lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[4];
    threadgroup float tg_xn[128];
    const uint hs  = tg.x;
    const uint row = tg.y;
    if (row >= p.rows || hs >= p.nq + 2u * p.nkv || d >= p.hd) {
        return;  // uniform per threadgroup
    }
    const uint  kv_dim = p.nkv * p.hd;
    const uint  pos    = p.pos0 + row;
    const ulong slot   = ulong(pos % p.ring_cap);
    if (hs >= p.nq + p.nkv) {
        const uint hk = hs - p.nq - p.nkv;
        ring_v[slot * kv_dim + hk * p.hd + d] = v_in[ulong(row) * kv_dim + hk * p.hd + d];
        return;
    }
    const bool is_q = hs < p.nq;
    const uint hh   = is_q ? hs : hs - p.nq;
    const float x = is_q ? qw4_df_bf(q_in[ulong(row) * (p.nq * p.hd) + hh * p.hd + d])
                         : qw4_df_bf(k_in[ulong(row) * kv_dim + hh * p.hd + d]);
    const float s = simd_sum(x * x);
    if (lane == 0u) {
        tg_ss[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((tg_ss[0] + tg_ss[1]) + tg_ss[2]) + tg_ss[3];
    const float inv = 1.0f / sqrt(tot / float(p.hd) + p.eps);
    const float w   = qw4_df_bf(is_q ? q_norm[d] : k_norm[d]);
    const float xn  = qw4_df_bf(qw4_df_ra((x * inv) * w));
    tg_xn[d] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint  half_hd = p.hd >> 1u;
    const uint  i       = (d < half_hd) ? d : d - half_hd;
    const float other   = tg_xn[(d < half_hd) ? d + half_hd : d - half_hd];
    const float angle   = float(pos) * inv_freq[i];
    const float cs      = precise::cos(angle);
    const float sn      = precise::sin(angle);
    const float rot     = (d < half_hd) ? (xn * cs - other * sn) : (xn * cs + other * sn);
    if (is_q) {
        q_out[ulong(row) * (p.nq * p.hd) + hh * p.hd + d] = qw4_df_ra(rot);
    } else {
        ring_k[slot * kv_dim + hh * p.hd + d] = qw4_df_ra(rot);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Causal GQA attention over the ring. Grid (nq, T) x 128 threads (4 simdgroups x 32 lanes, lane holds 4 dims).
// Query row t (position pos0 + t) sees ring keys at absolute positions [ctx_lo, pos0 + t]. Simdgroup s takes
// keys ctx_lo + s, + 4, ...; online softmax per simdgroup; the 4 partials merge in fixed order s = 0..3.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_df_attn(
    device const ushort*         q      [[buffer(0)]],
    device const ushort*         ring_k [[buffer(1)]],
    device const ushort*         ring_v [[buffer(2)]],
    device ushort*               out    [[buffer(3)]],
    constant Qw4DfAttnParams&    p      [[buffer(4)]],
    uint2                        tg     [[threadgroup_position_in_grid]],
    uint                         tid    [[thread_index_in_threadgroup]],
    uint                         sg     [[simdgroup_index_in_threadgroup]],
    uint                         lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4][128];
    const uint hq = tg.x;
    const uint t  = tg.y;
    if (hq >= p.nq || t >= p.T) {
        return;  // uniform per threadgroup
    }
    const uint  q_dim  = p.nq * p.hd;
    const uint  kv_dim = p.nkv * p.hd;
    const uint  hk     = hq / (p.nq / p.nkv);
    const uint  q_pos  = p.pos0 + t;
    const uint  d0     = lane * 4u;
    const float4 q4 = qw4_df_bf4(*reinterpret_cast<device const ushort4*>(q + ulong(t) * q_dim + hq * p.hd + d0));

    float  m = -INFINITY;
    float  l = 0.0f;
    float4 o = float4(0.0f);
    for (uint kp = p.ctx_lo + sg; kp <= q_pos; kp += 4u) {
        const ulong off = ulong(kp % p.ring_cap) * kv_dim + hk * p.hd + d0;
        const float4 k4 = qw4_df_bf4(*reinterpret_cast<device const ushort4*>(ring_k + off));
        const float4 v4 = qw4_df_bf4(*reinterpret_cast<device const ushort4*>(ring_v + off));
        const float  s  = simd_sum(dot(q4, k4)) * p.scale;
        const float  mn = max(m, s);
        const float  a  = (m == -INFINITY) ? 0.0f : precise::exp(m - mn);
        const float  e  = precise::exp(s - mn);
        l = l * a + e;
        o = o * a + e * v4;
        m = mn;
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
    out[ulong(t) * q_dim + hq * p.hd + tid] = qw4_df_ra(ll > 0.0f ? oo / ll : 0.0f);
}

// ---------------------------------------------------------------------------------------------------------
// SwiGLU: m = rA(rA(g / (1 + exp(-g))) * u). Grid (ceil(I / 256), T) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_df_swiglu(
    device const ushort*         g   [[buffer(0)]],
    device const ushort*         u   [[buffer(1)]],
    device ushort*               m   [[buffer(2)]],
    constant Qw4DfSwigluParams&  p   [[buffer(3)]],
    uint2                        tg  [[threadgroup_position_in_grid]],
    uint                         tid [[thread_index_in_threadgroup]])
{
    const uint i = tg.x * 256u + tid;
    const uint t = tg.y;
    if (i >= p.I || t >= p.T) {
        return;
    }
    const ulong o  = ulong(t) * p.I + i;
    const float gv = qw4_df_bf(g[o]);
    const float a  = qw4_df_bf(qw4_df_ra(gv / (1.0f + precise::exp(-gv))));
    m[o] = qw4_df_ra(a * qw4_df_bf(u[o]));
}

// ---------------------------------------------------------------------------------------------------------
// Unfused AttnNext tap store (DYNAMO_NO_P6B_TAP_FUSE=1): dst[r * dst_stride + c] = src[r * src_stride + c]
// (raw BF16 bits, identical to the fused qw4_hc_mix_tap / qw4_hc_up_mix_*_tap epilogue). Uses the
// Qw4DfSwigluParams block as {rows, cols, src_stride, dst_stride}. Grid (ceil(cols / 256), rows) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_df_tap_store(
    device const ushort*         src [[buffer(0)]],
    device ushort*               dst [[buffer(1)]],
    constant Qw4DfSwigluParams&  p   [[buffer(2)]],
    uint2                        tg  [[threadgroup_position_in_grid]],
    uint                         tid [[thread_index_in_threadgroup]])
{
    const uint c = tg.x * 256u + tid;
    const uint r = tg.y;
    if (c >= p.I || r >= p.T) {
        return;
    }
    dst[ulong(r) * p.pad1 + c] = src[ulong(r) * p.pad0 + c];
}

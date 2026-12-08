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
//   qw4_df_attn_split / _merge / _merge_rot2048 : Phase J Split-KV GQA attention (+ fused o_proj rotation); the
//                        split path's summation tree depends on (T, span), so row t is not T-invariant there.

#include <metal_stdlib>

#include "dyn_fitq.h"
#include "dyn_wht.h"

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

// =========================================================================================================
// Phase J (DYNAMO_NO_P6J_DF_SPLITKV=0) GQA Split-KV attention. Same math as qw4_df_attn (causal, online softmax,
// exact `precise::exp`), different summation tree: the span is cut into `n_splits` chunks of `chunk` keys, one
// threadgroup per (kv head, row t, split) with ONE simdgroup per query head of the GQA group (G = nq / nkv <= 8),
// so each K / V row is loaded from the ring once per (hk, kp) and shared by all G query heads through threadgroup
// memory. Partials (m, l, o) are merged in ascending split order by qw4_df_attn_merge[_rot2048] (deterministic: no
// atomics, fixed simd reduction trees => 0-bit run-to-run repeatable). The split plan (n_splits, chunk) depends on
// T and the span, so row t is NOT bit-identical across different T on this path (the drafter never needs that).
// =========================================================================================================
struct Qw4DfSplitParams {
    uint  T, pos0, nq, nkv, hd, ring_cap, ctx_lo, n_splits;
    uint  chunk, bf16, out_stride, nblk, grid_blk, out_f32, pad1, pad2;
    float scale;
    uint  pad3, pad4, pad5;
};

constant constexpr uint kQw4SplitKT = 32u;  // keys per tile (lane = key during scoring)

// 8 BF16 (one uint4 of ring / threadgroup memory) -> 2 x float4, exact.
static inline void qw4_df_unpack8(uint4 w, thread float4& lo, thread float4& hi) {
    lo = float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xFFFF0000u),
                as_type<float>(w.y << 16), as_type<float>(w.y & 0xFFFF0000u));
    hi = float4(as_type<float>(w.z << 16), as_type<float>(w.z & 0xFFFF0000u),
                as_type<float>(w.w << 16), as_type<float>(w.w & 0xFFFF0000u));
}

// Grid (nkv, T, n_splits) x (G * 32) threads. Split `z` covers absolute key positions
// [ctx_lo + z * chunk, min(pos0 + t, ctx_lo + (z + 1) * chunk - 1)] (empty => m = -inf, l = 0, o = 0).
// Partial layout: idx = (t * nq + hq) * n_splits + z; part_m / part_l [idx], part_o [idx * 128 + d] (FP32).
kernel void qw4_df_attn_split(
    device const ushort*         q      [[buffer(0)]],
    device const ushort*         ring_k [[buffer(1)]],
    device const ushort*         ring_v [[buffer(2)]],
    device float*                part_m [[buffer(3)]],
    device float*                part_l [[buffer(4)]],
    device float*                part_o [[buffer(5)]],
    constant Qw4DfSplitParams&   p      [[buffer(6)]],
    uint3                        tg     [[threadgroup_position_in_grid]],
    uint                         tid    [[thread_index_in_threadgroup]],
    uint                         sg     [[simdgroup_index_in_threadgroup]],
    uint                         lane   [[thread_index_in_simdgroup]])
{
    threadgroup uint4  tg_k[kQw4SplitKT * 17u];  // BF16 K tile, row stride 17 uint4 (136 ushort: conflict padding)
    threadgroup uint4  tg_v[kQw4SplitKT * 16u];  // BF16 V tile, row stride 16 uint4
    threadgroup float4 tg_q[8u * 32u];           // FP32 q of the (<= 8) query heads of this kv head
    const uint hk = tg.x;
    const uint t  = tg.y;
    const uint z  = tg.z;
    if (hk >= p.nkv || t >= p.T || z >= p.n_splits) {
        return;  // uniform per threadgroup
    }
    const uint G      = p.nq / p.nkv;
    const uint nthr   = G * 32u;  // threads per threadgroup (host dispatches exactly G simdgroups)
    const uint hq     = hk * G + sg;
    const uint q_dim  = p.nq * p.hd;
    const uint kv_dim = p.nkv * p.hd;
    const uint q_pos  = p.pos0 + t;
    const uint lo     = p.ctx_lo + z * p.chunk;
    const uint hi     = min(q_pos, lo + p.chunk - 1u);
    const uint pidx   = (t * p.nq + hq) * p.n_splits + z;
    const uint d0     = lane * 4u;

    float  m = -INFINITY;
    float  l = 0.0f;
    float4 o = float4(0.0f);
    if (lo <= hi) {  // uniform per threadgroup
        for (uint i = tid; i < G * 32u; i += nthr) {
            const ulong qo = ulong(t) * q_dim + ulong(hk * G) * p.hd + ulong(i) * 4u;
            tg_q[i] = qw4_df_bf4(*reinterpret_cast<device const ushort4*>(q + qo));
        }
        for (uint tile = lo; tile <= hi; tile += kQw4SplitKT) {
            const uint nvalid = min(kQw4SplitKT, hi - tile + 1u);
            for (uint i = tid; i < nvalid * 16u; i += nthr) {
                const uint  r   = i >> 4u;
                const uint  c   = i & 15u;
                const ulong off = ulong((tile + r) % p.ring_cap) * kv_dim + ulong(hk) * p.hd + c * 8u;
                tg_k[r * 17u + c] = *reinterpret_cast<device const uint4*>(ring_k + off);
                tg_v[r * 16u + c] = *reinterpret_cast<device const uint4*>(ring_v + off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Scores: lane = key. Fixed 4-accumulator FMA chain, fixed combine order.
            float s = -INFINITY;
            if (lane < nvalid) {
                float4 acc = float4(0.0f);
                for (uint c = 0u; c < 16u; ++c) {
                    float4 k0, k1;
                    qw4_df_unpack8(tg_k[lane * 17u + c], k0, k1);
                    acc = fma(tg_q[sg * 32u + 2u * c], k0, acc);
                    acc = fma(tg_q[sg * 32u + 2u * c + 1u], k1, acc);
                }
                s = ((acc.x + acc.y) + (acc.z + acc.w)) * p.scale;
            }
            const float mn = max(m, simd_max(s));
            const float a  = (m == -INFINITY) ? 0.0f : precise::exp(m - mn);
            const float pr = (lane < nvalid) ? precise::exp(s - mn) : 0.0f;
            l = l * a + simd_sum(pr);
            o = o * a;
            threadgroup const ushort* vt = reinterpret_cast<threadgroup const ushort*>(tg_v);
            for (uint k = 0u; k < nvalid; ++k) {
                const float  pk = simd_broadcast(pr, ushort(k));
                const float4 v4 = qw4_df_bf4(*reinterpret_cast<threadgroup const ushort4*>(vt + k * 128u + d0));
                o = fma(float4(pk), v4, o);
            }
            m = mn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane == 0u) {
        part_m[pidx] = m;
        part_l[pidx] = l;
    }
    *reinterpret_cast<device float4*>(part_o + ulong(pidx) * 128u + d0) = o;
}

// Ascending-order merge of the n_splits partials of (t, hq) for the 4 dims d0 .. d0 + 3 of one lane. Shared by the
// plain and the rot2048 merge so both produce the same BF16 bits. Returns the BF16-rounded output as 4 floats.
static inline float4 qw4_df_merge4(device const float* part_m, device const float* part_l, device const float* part_o,
                                   uint pbase, uint n_splits, uint d0) {
    float mm = -INFINITY;
    for (uint z = 0u; z < n_splits; ++z) {
        mm = max(mm, part_m[pbase + z]);
    }
    float  ll = 0.0f;
    float4 oo = float4(0.0f);
    for (uint z = 0u; z < n_splits; ++z) {
        const float mz = part_m[pbase + z];
        if (mz != -INFINITY) {
            const float wgt = precise::exp(mz - mm);
            ll = ll + part_l[pbase + z] * wgt;
            oo = oo + *reinterpret_cast<device const float4*>(part_o + ulong(pbase + z) * 128u + d0) * wgt;
        }
    }
    return (ll > 0.0f) ? oo / ll : float4(0.0f);
}

// Plain merge: grid (nq, T) x 32 threads (lane holds 4 dims). out[t, hq * 128 + d] = rA(merged) as BF16 bits, or the
// unrounded FP32 value when p.out_f32 (G0 oracle comparison).
kernel void qw4_df_attn_merge(
    device const float*          part_m [[buffer(0)]],
    device const float*          part_l [[buffer(1)]],
    device const float*          part_o [[buffer(2)]],
    device void*                 out    [[buffer(3)]],
    constant Qw4DfSplitParams&   p      [[buffer(4)]],
    uint2                        tg     [[threadgroup_position_in_grid]],
    uint                         lane   [[thread_index_in_simdgroup]])
{
    const uint hq = tg.x;
    const uint t  = tg.y;
    if (hq >= p.nq || t >= p.T) {
        return;  // uniform per threadgroup
    }
    const uint   d0 = lane * 4u;
    const float4 r  = qw4_df_merge4(part_m, part_l, part_o, (t * p.nq + hq) * p.n_splits, p.n_splits, d0);
    const ulong  oo = ulong(t) * (p.nq * p.hd) + ulong(hq) * p.hd + d0;
    if (p.out_f32 != 0u) {
        *reinterpret_cast<device float4*>(static_cast<device float*>(out) + oo) = r;
    } else {
        *reinterpret_cast<device ushort4*>(static_cast<device ushort*>(out) + oo) =
            ushort4(qw4_df_ra(r.x), qw4_df_ra(r.y), qw4_df_ra(r.z), qw4_df_ra(r.w));
    }
}

// Defined in the Phase H section below (shared rotated-block store).
static inline float qw4_df_store_blk(thread const float* v, device float* out_f, device ushort* out_b, ulong off,
                                     uint bf16, uint lane);

// Merge + o_proj input rotation: x' = H_2048(sigma (.) rA(merged)) per 2048-block (16 heads), exactly the math of
// qw4_df_rot2048_2d applied to the plain merge's BF16 output (lane layout 128 * ih + 4 * lane + j == head ih, dims
// 4 * lane + j of the block). Grid (grid_blk, T) x 32 threads; p.bf16 / out_stride / nblk / grid_blk as in
// Qw4DfFuseParams. `xrot` / `rs` are the slot-0 views (FP32 rotated row at row * out_stride, or BF16 bits + row sum).
kernel void qw4_df_attn_merge_rot2048(
    device const float*          part_m [[buffer(0)]],
    device const float*          part_l [[buffer(1)]],
    device const float*          part_o [[buffer(2)]],
    device const uint*           s0     [[buffer(3)]],
    device float*                xrot   [[buffer(4)]],
    device float*                rs     [[buffer(5)]],
    constant Qw4DfSplitParams&   p      [[buffer(6)]],
    uint2                        tg     [[threadgroup_position_in_grid]],
    uint                         lane   [[thread_index_in_simdgroup]])
{
    const uint t = tg.y;
    if (t >= p.T) {
        return;  // uniform per threadgroup
    }
    device float* orow = (p.bf16 != 0u)
        ? reinterpret_cast<device float*>(reinterpret_cast<device ushort*>(xrot) + ulong(t) * ulong(p.out_stride))
        : xrot + ulong(t) * ulong(p.out_stride);
    float rsum = 0.0f;
    for (uint blk = tg.x; blk < p.nblk; blk += p.grid_blk) {
        const uint base = blk * 2048u;
        float v[64];
        _Pragma("clang loop unroll(full)")
        for (uint ih = 0u; ih < 16u; ++ih) {
            const uint   nib = dyn_wht2048_sign_nib(s0, base, ih, lane);
            const uint   hq  = blk * 16u + ih;
            const float4 r   = qw4_df_merge4(part_m, part_l, part_o, (t * p.nq + hq) * p.n_splits, p.n_splits, lane * 4u);
            v[4u * ih + 0u] = dyn_sign_apply(qw4_df_bf(qw4_df_ra(r.x)), (nib >> 0u) & 1u);
            v[4u * ih + 1u] = dyn_sign_apply(qw4_df_bf(qw4_df_ra(r.y)), (nib >> 1u) & 1u);
            v[4u * ih + 2u] = dyn_sign_apply(qw4_df_bf(qw4_df_ra(r.z)), (nib >> 2u) & 1u);
            v[4u * ih + 3u] = dyn_sign_apply(qw4_df_bf(qw4_df_ra(r.w)), (nib >> 3u) & 1u);
        }
        dyn_wht2048_kron<true>(v, lane);
        const float part = qw4_df_store_blk(v, orow, reinterpret_cast<device ushort*>(orow), base, p.bf16, lane);
        if (p.bf16 != 0u) {
            rsum += simd_sum(part);
        }
    }
    if (p.bf16 != 0u && lane == 0u) {
        rs[t] = rsum;
    }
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

// =========================================================================================================
// Phase H (DYNAMO_NO_P6H_DF_OPT=0) fused DFlash2 ops. Every kernel reproduces the unfused sequence 0-bit:
// the same expressions (BF16 rounding at every unfused store point), the same per-thread accumulation order
// (`c = tid + 256 i`, i ascending, `fma(v, v, ss)`), and `dyn_fitq_rot_in_b2048` for the rotation (sign nibble,
// `dyn_wht2048_kron<true>`, FP32 store). Requires hidden == 2048 for the norm / conv kernels.
// =========================================================================================================
// bf16 == 1 (NAX operand mode): the rotation is stored as BF16 bits (rA(x')) at `xrot` viewed as ushort
// (slot stride 2 * slot_stride elements, row stride out_stride) and the row sum of the rounded values goes to
// rs[slot * rs_stride + row]. Multi-block kernels then run ALL blocks of a row on one simdgroup (grid_blk == 1).
struct Qw4DfFuseParams {
    uint  T, H, group_size, G, branch, has_res, nsign, slot_stride;
    uint  out_stride, x_stride, bf16, rs_stride;
    float eps;
    uint  nblk, grid_blk, pad4;
};

// Store one rotated 2048-block v[64] (lane layout 128*ih + 4*lane + j) at element offset `off` of the row.
// FP32 mode: out_f[off + ...]. BF16 mode: out_b[off + ...] = rA(v) and the lane's partial row sum is returned.
static inline float qw4_df_store_blk(thread const float* v, device float* out_f, device ushort* out_b, ulong off,
                                     uint bf16, uint lane) {
    float part = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint ih = 0u; ih < 16u; ++ih) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            const ulong idx = off + 128u * ih + 4u * lane + j;
            if (bf16 != 0u) {
                const ushort b = qw4_df_ra(v[4u * ih + j]);
                out_b[idx] = b;
                part += qw4_df_bf(b);
            } else {
                out_f[idx] = v[4u * ih + j];
            }
        }
    }
    return part;
}

// One simdgroup: x' = H_2048(sigma (.) src) for one 2048-block held in threadgroup memory (BF16-valued floats).
// `out` = row base (FP32) / `rs_out` = row-sum slot (BF16 mode), see Qw4DfFuseParams.
static inline void qw4_df_rot2048_tg(threadgroup const float* src, device const uint* signs, device float* out,
                                     device float* rs_out, uint bf16, uint lane) {
    float v[64];
    _Pragma("clang loop unroll(full)")
    for (uint ih = 0u; ih < 16u; ++ih) {
        const uint nib = dyn_wht2048_sign_nib(signs, 0u, ih, lane);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            v[4u * ih + j] = dyn_sign_apply(src[128u * ih + 4u * lane + j], (nib >> j) & 1u);
        }
    }
    dyn_wht2048_kron<true>(v, lane);
    const float part = qw4_df_store_blk(v, out, reinterpret_cast<device ushort*>(out), ulong(0), bf16, lane);
    if (bf16 != 0u) {
        const float tot = simd_sum(part);
        if (lane == 0u) {
            rs_out[0] = tot;
        }
    }
}

// Row base of rotated slot `slot`, row `row` (FP32 element units, or BF16 element units reinterpreted).
static inline device float* qw4_df_xrot_row(device float* xrot, uint slot, uint row, constant Qw4DfFuseParams& p) {
    if (p.bf16 != 0u) {
        return reinterpret_cast<device float*>(reinterpret_cast<device ushort*>(xrot) +
                                               ulong(slot) * ulong(p.slot_stride) * ulong(2) + ulong(row) * ulong(p.out_stride));
    }
    return xrot + ulong(slot) * ulong(p.slot_stride) + ulong(row) * ulong(p.out_stride);
}

// rmsnorm (-> BF16 y) + nsign (<= 10) rotations of the BF16-rounded result. Grid T x 256. Sign s runs on simdgroup
// s % 8 (s = sg, sg + 8).
kernel void qw4_df_rmsnorm_rot2048(
    device const ushort*         x    [[buffer(0)]],
    device const ushort*         w    [[buffer(1)]],
    device ushort*               y    [[buffer(2)]],
    device float*                xrot [[buffer(3)]],
    device const uint*           s0   [[buffer(4)]],
    device const uint*           s1   [[buffer(5)]],
    device const uint*           s2   [[buffer(6)]],
    device const uint*           s3   [[buffer(7)]],
    device const uint*           s4   [[buffer(8)]],
    device const uint*           s5   [[buffer(9)]],
    device const uint*           s6   [[buffer(10)]],
    device const uint*           s7   [[buffer(11)]],
    device const uint*           s8   [[buffer(12)]],
    device const uint*           s9   [[buffer(13)]],
    device float*                rs   [[buffer(14)]],
    constant Qw4DfFuseParams&    p    [[buffer(15)]],
    uint                         r    [[threadgroup_position_in_grid]],
    uint                         tid  [[thread_index_in_threadgroup]],
    uint                         sg   [[simdgroup_index_in_threadgroup]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[8];
    threadgroup float tg_n[2048];
    if (r >= p.T) {
        return;  // uniform per threadgroup
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device ushort*       yr = y + ulong(r) * p.H;
    float ss = 0.0f;
    for (uint c = tid; c < p.H; c += 256u) {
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
    const float inv = 1.0f / sqrt(tot / float(p.H) + p.eps);
    for (uint c = tid; c < p.H; c += 256u) {
        const ushort nb = qw4_df_ra((qw4_df_bf(xr[c]) * inv) * qw4_df_bf(w[c]));
        yr[c]   = nb;
        tg_n[c] = qw4_df_bf(nb);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint* sp[10] = {s0, s1, s2, s3, s4, s5, s6, s7, s8, s9};
    for (uint s = sg; s < p.nsign; s += 8u) {
        qw4_df_rot2048_tg(tg_n, sp[s], qw4_df_xrot_row(xrot, s, r, p), rs + ulong(s) * p.rs_stride + r, p.bf16, lane);
    }
}

// conv(branch, residual) -> x_out (BF16) + rmsnorm(x_out) -> n_out (BF16) + one rotation of n_out. Grid T x 256.
// `res` may alias `x_out` (each (t, c) is read then written by the same thread).
kernel void qw4_df_conv1_rmsnorm_rot2048(
    device const ushort*         x     [[buffer(0)]],
    device const ushort*         dyn   [[buffer(1)]],
    device const ushort*         base  [[buffer(2)]],
    device const ushort*         res   [[buffer(3)]],
    device const ushort*         w     [[buffer(4)]],
    device ushort*               x_out [[buffer(5)]],
    device ushort*               n_out [[buffer(6)]],
    device float*                xrot  [[buffer(7)]],
    device const uint*           s0    [[buffer(8)]],
    device float*                rs    [[buffer(9)]],
    constant Qw4DfFuseParams&    p     [[buffer(10)]],
    uint                         t     [[threadgroup_position_in_grid]],
    uint                         tid   [[thread_index_in_threadgroup]],
    uint                         sg    [[simdgroup_index_in_threadgroup]],
    uint                         lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_ss[8];
    threadgroup float tg_n[2048];
    if (t >= p.T) {
        return;  // uniform per threadgroup
    }
    device const ushort* drow = dyn + ulong(t) * (4u * p.G) + (2u * p.branch) * p.G;
    device const ushort* brow = base + ulong(2u * p.branch) * p.H;
    float ss = 0.0f;
    for (uint c = tid; c < p.H; c += 256u) {
        const uint  g  = c / p.group_size;
        const float k0 = qw4_df_bf(brow[c]) + qw4_df_bf(drow[g]);
        float acc = k0 * qw4_df_bf(x[ulong(t) * p.H + c]);
        if (t > 0u) {
            const float k1 = qw4_df_bf(brow[p.H + c]) + qw4_df_bf(drow[p.G + g]);
            acc = acc + k1 * qw4_df_bf(x[ulong(t - 1u) * p.H + c]);
        }
        if (p.has_res != 0u) {
            acc = acc + qw4_df_bf(res[ulong(t) * p.H + c]);
        }
        const ushort xb = qw4_df_ra(acc);
        x_out[ulong(t) * p.H + c] = xb;
        const float v = qw4_df_bf(xb);
        tg_n[c] = v;  // raw x row (BF16-valued), overwritten below by the normed row (same thread owns tg_n[c])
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
    const float inv = 1.0f / sqrt(tot / float(p.H) + p.eps);
    for (uint c = tid; c < p.H; c += 256u) {
        const ushort nb = qw4_df_ra((tg_n[c] * inv) * qw4_df_bf(w[c]));
        n_out[ulong(t) * p.H + c] = nb;
        tg_n[c] = qw4_df_bf(nb);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.nsign) {
        qw4_df_rot2048_tg(tg_n, s0, qw4_df_xrot_row(xrot, 0u, t, p), rs + t, p.bf16, lane);
    }
}

// conv(branch 0, no residual) + nsign (<= 3) rotations of the BF16 conv output (q, k, v | gate, up). Grid T x 256.
// The conv output itself is not stored (only the rotations are consumed downstream).
kernel void qw4_df_conv0_rot2048(
    device const ushort*         x    [[buffer(0)]],
    device const ushort*         dyn  [[buffer(1)]],
    device const ushort*         base [[buffer(2)]],
    device float*                xrot [[buffer(3)]],
    device const uint*           s0   [[buffer(4)]],
    device const uint*           s1   [[buffer(5)]],
    device const uint*           s2   [[buffer(6)]],
    device float*                rs   [[buffer(7)]],
    constant Qw4DfFuseParams&    p    [[buffer(8)]],
    uint                         t    [[threadgroup_position_in_grid]],
    uint                         tid  [[thread_index_in_threadgroup]],
    uint                         sg   [[simdgroup_index_in_threadgroup]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_c[2048];
    if (t >= p.T) {
        return;  // uniform per threadgroup
    }
    device const ushort* drow = dyn + ulong(t) * (4u * p.G) + (2u * p.branch) * p.G;
    device const ushort* brow = base + ulong(2u * p.branch) * p.H;
    for (uint c = tid; c < p.H; c += 256u) {
        const uint  g  = c / p.group_size;
        const float k0 = qw4_df_bf(brow[c]) + qw4_df_bf(drow[g]);
        float acc = k0 * qw4_df_bf(x[ulong(t) * p.H + c]);
        if (t > 0u) {
            const float k1 = qw4_df_bf(brow[p.H + c]) + qw4_df_bf(drow[p.G + g]);
            acc = acc + k1 * qw4_df_bf(x[ulong(t - 1u) * p.H + c]);
        }
        tg_c[c] = qw4_df_bf(qw4_df_ra(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.nsign) {
        device const uint* sp = (sg == 0u) ? s0 : ((sg == 1u) ? s1 : s2);
        qw4_df_rot2048_tg(tg_c, sp, qw4_df_xrot_row(xrot, sg, t, p), rs + ulong(sg) * p.rs_stride + t, p.bf16, lane);
    }
}

// swiglu + rotation of m (I = nb * 2048 = p.H). Grid (nb, T) x 32 threads: one simdgroup per (2048-block, row),
// registers only, no threadgroup memory.
kernel void qw4_df_swiglu_rot2048(
    device const ushort*         g    [[buffer(0)]],
    device const ushort*         u    [[buffer(1)]],
    device float*                xrot [[buffer(2)]],
    device const uint*           s0   [[buffer(3)]],
    device float*                rs   [[buffer(4)]],
    constant Qw4DfFuseParams&    p    [[buffer(5)]],
    uint2                        tg   [[threadgroup_position_in_grid]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    const uint t = tg.y;
    if (t >= p.T) {
        return;  // uniform per threadgroup
    }
    const ulong row = ulong(t) * p.H;
    device float* orow = qw4_df_xrot_row(xrot, 0u, t, p);
    float rsum = 0.0f;
    for (uint blk = tg.x; blk < p.nblk; blk += p.grid_blk) {
        const uint base = blk * 2048u;
        float v[64];
        _Pragma("clang loop unroll(full)")
        for (uint ih = 0u; ih < 16u; ++ih) {
            const uint nib = dyn_wht2048_sign_nib(s0, base, ih, lane);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                const ulong  o  = row + base + 128u * ih + 4u * lane + j;
                const float  gv = qw4_df_bf(g[o]);
                const float  a  = qw4_df_bf(qw4_df_ra(gv / (1.0f + precise::exp(-gv))));
                const ushort mb = qw4_df_ra(a * qw4_df_bf(u[o]));
                v[4u * ih + j]  = dyn_sign_apply(qw4_df_bf(mb), (nib >> j) & 1u);
            }
        }
        dyn_wht2048_kron<true>(v, lane);
        const float part = qw4_df_store_blk(v, orow, reinterpret_cast<device ushort*>(orow), base, p.bf16, lane);
        if (p.bf16 != 0u) {
            rsum += simd_sum(part);
        }
    }
    if (p.bf16 != 0u && lane == 0u) {
        rs[t] = rsum;
    }
}

// Parallel `dyn_fitq_rot_in_b2048`: grid (cols / 2048 blocks, T rows) x 32 threads (one simdgroup per block).
// Identical per-block math; the unfused kernel walks all blocks of a row on one simdgroup.
kernel void qw4_df_rot2048_2d(
    device const ushort*         x    [[buffer(0)]],
    device const uint*           s0   [[buffer(1)]],
    device float*                xrot [[buffer(2)]],
    device float*                rs   [[buffer(3)]],
    constant Qw4DfFuseParams&    p    [[buffer(4)]],
    uint2                        tg   [[threadgroup_position_in_grid]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    const uint t = tg.y;
    if (t >= p.T) {
        return;  // uniform per threadgroup
    }
    device const ushort* xr   = x + ulong(t) * p.x_stride;
    device float*        orow = qw4_df_xrot_row(xrot, 0u, t, p);
    float rsum = 0.0f;
    for (uint blk = tg.x; blk < p.nblk; blk += p.grid_blk) {
        const uint base = blk * 2048u;
        float v[64];
        _Pragma("clang loop unroll(full)")
        for (uint ih = 0u; ih < 16u; ++ih) {
            const uint nib = dyn_wht2048_sign_nib(s0, base, ih, lane);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                v[4u * ih + j] = dyn_sign_apply(dyn_bf2f(xr[base + 128u * ih + 4u * lane + j]), (nib >> j) & 1u);
            }
        }
        dyn_wht2048_kron<true>(v, lane);
        const float part = qw4_df_store_blk(v, orow, reinterpret_cast<device ushort*>(orow), base, p.bf16, lane);
        if (p.bf16 != 0u) {
            rsum += simd_sum(part);
        }
    }
    if (p.bf16 != 0u && lane == 0u) {
        rs[t] = rsum;
    }
}

// shaders/muse_glimmer/mg_attn_decode.metal — Muse-Glimmer attention decode + flat32 tree verify (IEEE-strict).
//
// Generic GQA (Hq, Hkv) with Dh = 128: target (Hq = 32, Hkv = 2) and DFlash-2 (Hq = 32, Hkv = 8) share the core.
//   SWA layers (l % 4 != 3): window = 2048 -> keys [max(0, p - 2047), p]
//   Full NoPE layers (l % 4 == 3): window = 0 -> keys [0, p] over the paged KV pool
//   flat32 tree verify (R <= 32): row r sees the committed keys [lo_r, pos0) and the tree rows whose bits are set in
//   mask[r] (tree row j lives in KV slot pos0 + j). With a chain mask (bits 0..t) row t has exactly the key list of
//   an R = 1 decode at pos0 + t, so it is bit-identical (see mg_attn_row_head in mg_common.h).
// KV: BF16 pool, element (page, slot, kvh, d) = ((page * page_tokens + slot) * Hkv + kvh) * 128 + d.
//
// mg_kv_append : grid (rows, Hkv) x 64 threads. Buffers: 0 k_src | 1 v_src | 2 k_pool | 3 v_pool | 4 page_table
//                | 5 positions I32 [rows] | 6 params (MgKvAppendParams)
// mg_attn_decode: grid (rows, Hq) x 256 threads. Buffers: 0 q | 1 k_pool | 2 v_pool | 3 page_table
//                | 4 positions I32 [rows] | 5 masks U32 [rows] | 6 out | 7 params (MgAttnParams)
// mg_attn_decode_gqa{2,4,8,16}: same buffers and bit-identical output as mg_attn_decode; grid (rows, Hq / HT) x 256
//                threads. One threadgroup serves HT query heads of one KV head (HT must divide G = Hq / Hkv), so each
//                K / V word is read once per HT heads (rollback: DYNAMO_NO_MG_C2R1_GQA_ATTN=1).

#include "mg_common.h"

kernel void mg_kv_append(
    device const ushort*       k_src      [[buffer(0)]],
    device const ushort*       v_src      [[buffer(1)]],
    device ushort*             k_pool     [[buffer(2)]],
    device ushort*             v_pool     [[buffer(3)]],
    device const int*          page_table [[buffer(4)]],
    device const int*          positions  [[buffer(5)]],
    constant MgKvAppendParams& p          [[buffer(6)]],
    uint2                      tg         [[threadgroup_position_in_grid]],
    uint                       tid        [[thread_index_in_threadgroup]])
{
    const uint r = tg.x;
    const uint kvh = tg.y;
    if (r >= p.rows || kvh >= p.hkv) {
        return;
    }
    const ulong dst = mg_kv_addr(page_table, uint(positions[r]), p.page_tokens, p.hkv, kvh) + tid * 2u;
    const ulong src = ulong(r) * p.src_stride + ulong(kvh) * MG_HEAD_DIM + tid * 2u;
    *reinterpret_cast<device uint*>(k_pool + dst) = *reinterpret_cast<device const uint*>(k_src + src);
    *reinterpret_cast<device uint*>(v_pool + dst) = *reinterpret_cast<device const uint*>(v_src + src);
}

kernel void mg_attn_decode(
    device const ushort*   q          [[buffer(0)]],
    device const ushort*   k_pool     [[buffer(1)]],
    device const ushort*   v_pool     [[buffer(2)]],
    device const int*      page_table [[buffer(3)]],
    device const int*      positions  [[buffer(4)]],
    device const uint*     masks      [[buffer(5)]],
    device ushort*         out        [[buffer(6)]],
    constant MgAttnParams& p          [[buffer(7)]],
    uint2                  tg         [[threadgroup_position_in_grid]],
    uint                   tid        [[thread_index_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]])
{
    threadgroup uint  t_slots[MG_MAX_TREE_ROWS];
    threadgroup float t_m[MG_ATTN_SPLITS];
    threadgroup float t_l[MG_ATTN_SPLITS];
    threadgroup float t_acc[MG_ATTN_SPLITS * MG_HEAD_DIM];
    if (tg.x >= p.rows || tg.y >= p.hq) {
        return;
    }
    mg_attn_row_head(q, k_pool, v_pool, page_table, positions, masks, out, p, tg.x, tg.y, tid, sg, lane, t_slots,
                     t_m, t_l, t_acc);
}

// mg_attn_decode_tr2: same buffers and bit-identical output as mg_attn_decode; grid (ceil(rows / 2), Hq / 4) x 256
//                threads. One threadgroup serves 2 consecutive rows x 4 query heads of one KV head, so each committed
//                K / V word is read once per 8 query vectors (rollback: DYNAMO_NO_MG_C2R2_GQA_TR2=1).
// ---------------------------------------------------------------------------------------------------------
// GQA-grouped decode / tree verify. Same per-(row, head) arithmetic as mg_attn_row_head: lane l owns head dims
// 4l .. 4l + 3, simdgroup s runs keys i = s, s + 8, ... ascending with an online FP32 softmax, the 8 partials merge
// in order 0..7. The HT heads share the key list and the K / V loads. Partials stay in registers until the key loop
// ends, then merge MG_GQA_MERGE heads at a time, which bounds threadgroup memory (< 10 KiB at HT = 16).
// ---------------------------------------------------------------------------------------------------------
#define MG_GQA_MERGE 2u

template <uint HT>
static inline void mg_attn_gqa(device const ushort* q, device const ushort* k_pool, device const ushort* v_pool,
                               device const int* page_table, device const int* positions, device const uint* masks,
                               device ushort* out, constant MgAttnParams& p, uint2 tg, uint tid, uint sg, uint lane,
                               threadgroup uint* t_slots, threadgroup float* t_m, threadgroup float* t_l,
                               threadgroup float* t_acc) {
    const uint r  = tg.x;
    const uint h0 = tg.y * HT;
    if (r >= p.rows || h0 >= p.hq) {
        return;
    }
    const uint G    = max(p.hq / max(p.hkv, 1u), 1u);
    const uint kvh  = h0 / G;
    const uint pr   = positions[r] > 0 ? uint(positions[r]) : 0u;
    const uint base = (p.lo_mode == 0u) ? pr : p.pos0;
    uint lo = p.lo_min;
    if (p.window > 0u && base + 1u > p.window) {
        lo = max(lo, base - (p.window - 1u));
    }
    uint n_ctx = 0u;
    uint n_tree = 0u;
    if (p.use_mask != 0u) {
        const uint mask = masks[r];
        n_ctx  = (p.pos0 > lo) ? (p.pos0 - lo) : 0u;
        n_tree = popcount(mask);
        if (tid < 32u && ((mask >> tid) & 1u) != 0u) {
            const uint below = (tid == 0u) ? 0u : (mask & ((1u << tid) - 1u));
            t_slots[popcount(below)] = p.pos0 + tid;
        }
    } else {
        n_ctx = (pr >= lo) ? (pr + 1u - lo) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_keys = n_ctx + n_tree;

    uint2  qw[HT];
    float4 acc[HT];
    float  m[HT];
    float  l[HT];
    device const ushort* qr = q + ulong(r) * p.q_stride + ulong(h0) * MG_HEAD_DIM + lane * 4u;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < HT; ++j) {
        qw[j]  = (h0 + j < p.hq) ? *reinterpret_cast<device const uint2*>(qr + ulong(j) * MG_HEAD_DIM) : uint2(0u);
        acc[j] = float4(0.0f);
        m[j]   = -INFINITY;
        l[j]   = 0.0f;
    }
    for (uint i = sg; i < n_keys; i += MG_ATTN_SPLITS) {
        const uint  slot = (i < n_ctx) ? (lo + i) : t_slots[i - n_ctx];
        const ulong ad   = mg_kv_addr(page_table, slot, p.page_tokens, p.hkv, kvh) + lane * 4u;
        const uint2 kb   = *reinterpret_cast<device const uint2*>(k_pool + ad);
        const uint2 vb   = *reinterpret_cast<device const uint2*>(v_pool + ad);
        const float k0 = as_type<float>(kb.x << 16), k1 = as_type<float>(kb.x & 0xFFFF0000u);
        const float k2 = as_type<float>(kb.y << 16), k3 = as_type<float>(kb.y & 0xFFFF0000u);
        const float4 v = float4(as_type<float>(vb.x << 16), as_type<float>(vb.x & 0xFFFF0000u),
                                as_type<float>(vb.y << 16), as_type<float>(vb.y & 0xFFFF0000u));
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < HT; ++j) {
            float d = as_type<float>(qw[j].x << 16) * k0;
            d = fma(as_type<float>(qw[j].x & 0xFFFF0000u), k1, d);
            d = fma(as_type<float>(qw[j].y << 16), k2, d);
            d = fma(as_type<float>(qw[j].y & 0xFFFF0000u), k3, d);
            const float s     = simd_sum(d) * p.scale;
            const float m_new = max(m[j], s);
            const float corr  = precise::exp(m[j] - m_new);
            const float pe    = precise::exp(s - m_new);
            l[j]   = fma(l[j], corr, pe);
            acc[j] = fma(acc[j], float4(corr), pe * v);
            m[j]   = m_new;
        }
    }
    if (lane == 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < HT; ++j) {
            t_m[sg * HT + j] = m[j];
            t_l[sg * HT + j] = l[j];
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < HT; c += MG_GQA_MERGE) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < MG_GQA_MERGE; ++j) {
            const uint at = (sg * MG_GQA_MERGE + j) * MG_HEAD_DIM + lane * 4u;
            t_acc[at + 0u] = acc[c + j].x;
            t_acc[at + 1u] = acc[c + j].y;
            t_acc[at + 2u] = acc[c + j].z;
            t_acc[at + 3u] = acc[c + j].w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MG_GQA_MERGE * MG_HEAD_DIM && h0 + c + tid / MG_HEAD_DIM < p.hq) {
            const uint j = tid / MG_HEAD_DIM;
            const uint d = tid % MG_HEAD_DIM;
            const uint h = c + j;
            float M = t_m[h];
            for (uint s = 1u; s < MG_ATTN_SPLITS; ++s) {
                M = max(M, t_m[s * HT + h]);
            }
            float L = 0.0f;
            float O = 0.0f;
            for (uint s = 0u; s < MG_ATTN_SPLITS; ++s) {
                const float ls = t_l[s * HT + h];
                const float f  = (ls > 0.0f) ? precise::exp(t_m[s * HT + h] - M) : 0.0f;
                L = fma(ls, f, L);
                O = fma(t_acc[(s * MG_GQA_MERGE + j) * MG_HEAD_DIM + d], f, O);
            }
            out[ulong(r) * p.o_stride + ulong(h0 + h) * MG_HEAD_DIM + d] = mg_f2bf((L > 0.0f) ? (O / L) : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MG_ATTN_GQA_KERNEL(HT)                                                                                    \
    kernel void mg_attn_decode_gqa##HT(                                                                           \
        device const ushort*   q          [[buffer(0)]],                                                          \
        device const ushort*   k_pool     [[buffer(1)]],                                                          \
        device const ushort*   v_pool     [[buffer(2)]],                                                          \
        device const int*      page_table [[buffer(3)]],                                                          \
        device const int*      positions  [[buffer(4)]],                                                          \
        device const uint*     masks      [[buffer(5)]],                                                          \
        device ushort*         out        [[buffer(6)]],                                                          \
        constant MgAttnParams& p          [[buffer(7)]],                                                          \
        uint2                  tg         [[threadgroup_position_in_grid]],                                       \
        uint                   tid        [[thread_index_in_threadgroup]],                                        \
        uint                   sg         [[simdgroup_index_in_threadgroup]],                                     \
        uint                   lane       [[thread_index_in_simdgroup]])                                          \
    {                                                                                                             \
        threadgroup uint  t_slots[MG_MAX_TREE_ROWS];                                                              \
        threadgroup float t_m[MG_ATTN_SPLITS * HT##u];                                                            \
        threadgroup float t_l[MG_ATTN_SPLITS * HT##u];                                                            \
        threadgroup float t_acc[MG_ATTN_SPLITS * MG_GQA_MERGE * MG_HEAD_DIM];                                     \
        mg_attn_gqa<HT##u>(q, k_pool, v_pool, page_table, positions, masks, out, p, tg, tid, sg, lane, t_slots,   \
                           t_m, t_l, t_acc);                                                                      \
    }

MG_ATTN_GQA_KERNEL(2)
MG_ATTN_GQA_KERNEL(4)
MG_ATTN_GQA_KERNEL(8)
MG_ATTN_GQA_KERNEL(16)
#undef MG_ATTN_GQA_KERNEL

// ---------------------------------------------------------------------------------------------------------
// Two-row grouped attention: rows r0 = 2t and r0 + 1 x 4 heads = 8 query vectors per threadgroup.
//
// Row j's key list is the committed keys [lo_j, end_j) followed by its tree keys, and the per-head kernel gives key
// i of that list to partial i % 8. The two rows' windows may start at different keys (lo differs along a chain on the
// SWA layers), so the shared walk covers the union [L, E): simdgroup s visits keys u = L + s, L + s + 8, ...
// ascending, and for row j that simdgroup is partial (s - (lo_j - L)) % 8. Every partial therefore sees exactly its
// own keys in the same order; the merge reads row j's partial q from simdgroup (q + lo_j - L) % 8.
// ---------------------------------------------------------------------------------------------------------
#define MG_TR2_ROWS 2u
#define MG_TR2_HT 4u
#define MG_TR2_VECS (MG_TR2_ROWS * MG_TR2_HT)

// One online-softmax key for the 4 heads of one row.
static inline void mg_tr2_step(float4 kv_d0, float4 k, float4 v, float scale, thread float& m, thread float& l,
                               thread float4& acc) {
    float d = kv_d0.x * k.x;
    d = fma(kv_d0.y, k.y, d);
    d = fma(kv_d0.z, k.z, d);
    d = fma(kv_d0.w, k.w, d);
    const float s     = simd_sum(d) * scale;
    const float m_new = max(m, s);
    const float corr  = precise::exp(m - m_new);
    const float pe    = precise::exp(s - m_new);
    l   = fma(l, corr, pe);
    acc = fma(acc, float4(corr), pe * v);
    m   = m_new;
}

static inline float4 mg_tr2_bf4(uint2 w) {
    return float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xFFFF0000u), as_type<float>(w.y << 16),
                  as_type<float>(w.y & 0xFFFF0000u));
}

kernel void mg_attn_decode_tr2(
    device const ushort*   q          [[buffer(0)]],
    device const ushort*   k_pool     [[buffer(1)]],
    device const ushort*   v_pool     [[buffer(2)]],
    device const int*      page_table [[buffer(3)]],
    device const int*      positions  [[buffer(4)]],
    device const uint*     masks      [[buffer(5)]],
    device ushort*         out        [[buffer(6)]],
    constant MgAttnParams& p          [[buffer(7)]],
    uint2                  tg         [[threadgroup_position_in_grid]],
    uint                   tid        [[thread_index_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]])
{
    threadgroup uint  t_slots[MG_TR2_ROWS * MG_MAX_TREE_ROWS];
    threadgroup float t_m[MG_ATTN_SPLITS * MG_TR2_VECS];
    threadgroup float t_l[MG_ATTN_SPLITS * MG_TR2_VECS];
    threadgroup float t_acc[MG_ATTN_SPLITS * MG_GQA_MERGE * MG_HEAD_DIM];

    const uint r0 = tg.x * MG_TR2_ROWS;
    const uint h0 = tg.y * MG_TR2_HT;
    if (r0 >= p.rows || h0 >= p.hq) {
        return;
    }
    const uint nr  = min(MG_TR2_ROWS, p.rows - r0);
    const uint G   = max(p.hq / max(p.hkv, 1u), 1u);
    const uint kvh = h0 / G;

    uint lo[MG_TR2_ROWS] = {0u, 0u};
    uint end[MG_TR2_ROWS] = {0u, 0u};  // committed keys [lo, end)
    uint n_tree[MG_TR2_ROWS] = {0u, 0u};
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < MG_TR2_ROWS; ++j) {
        if (j >= nr) {
            continue;
        }
        const uint r    = r0 + j;
        const uint pr   = positions[r] > 0 ? uint(positions[r]) : 0u;
        const uint base = (p.lo_mode == 0u) ? pr : p.pos0;
        uint l0 = p.lo_min;
        if (p.window > 0u && base + 1u > p.window) {
            l0 = max(l0, base - (p.window - 1u));
        }
        lo[j] = l0;
        if (p.use_mask != 0u) {
            const uint mask = masks[r];
            end[j]    = max(p.pos0, l0);
            n_tree[j] = popcount(mask);
            if (tid < 32u && ((mask >> tid) & 1u) != 0u) {
                const uint below = (tid == 0u) ? 0u : (mask & ((1u << tid) - 1u));
                t_slots[j * MG_MAX_TREE_ROWS + popcount(below)] = p.pos0 + tid;
            }
        } else {
            end[j] = max(pr + 1u, l0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint L = (nr > 1u) ? min(lo[0], lo[1]) : lo[0];
    const uint E = (nr > 1u) ? max(end[0], end[1]) : end[0];

    float4 qv[MG_TR2_VECS];
    float4 acc[MG_TR2_VECS];
    float  m[MG_TR2_VECS];
    float  l[MG_TR2_VECS];
    _Pragma("clang loop unroll(full)")
    for (uint n = 0u; n < MG_TR2_VECS; ++n) {
        const uint j = n / MG_TR2_HT;
        const uint h = h0 + n % MG_TR2_HT;
        uint2 w = uint2(0u);
        if (j < nr && h < p.hq) {
            w = *reinterpret_cast<device const uint2*>(q + ulong(r0 + j) * p.q_stride + ulong(h) * MG_HEAD_DIM +
                                                       lane * 4u);
        }
        qv[n]  = mg_tr2_bf4(w);
        acc[n] = float4(0.0f);
        m[n]   = -INFINITY;
        l[n]   = 0.0f;
    }

    // committed keys: one K / V read for all 8 query vectors
    for (uint u = L + sg; u < E; u += MG_ATTN_SPLITS) {
        const ulong  ad = mg_kv_addr(page_table, u, p.page_tokens, p.hkv, kvh) + lane * 4u;
        const float4 k  = mg_tr2_bf4(*reinterpret_cast<device const uint2*>(k_pool + ad));
        const float4 v  = mg_tr2_bf4(*reinterpret_cast<device const uint2*>(v_pool + ad));
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < MG_TR2_ROWS; ++j) {
            if (j < nr && u >= lo[j] && u < end[j]) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < MG_TR2_HT; ++h) {
                    const uint n = j * MG_TR2_HT + h;
                    mg_tr2_step(qv[n], k, v, p.scale, m[n], l[n], acc[n]);
                }
            }
        }
    }
    // tree keys (at most 31 per row), per row: key rank i continues row j's list after its committed keys
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < MG_TR2_ROWS; ++j) {
        if (j >= nr) {
            continue;
        }
        const uint n_ctx = end[j] - lo[j];
        const uint own   = (sg + MG_ATTN_SPLITS - (lo[j] - L) % MG_ATTN_SPLITS) % MG_ATTN_SPLITS;  // partial index
        for (uint i = (own + MG_ATTN_SPLITS - n_ctx % MG_ATTN_SPLITS) % MG_ATTN_SPLITS; i < n_tree[j];
             i += MG_ATTN_SPLITS) {
            const uint   slot = t_slots[j * MG_MAX_TREE_ROWS + i];
            const ulong  ad   = mg_kv_addr(page_table, slot, p.page_tokens, p.hkv, kvh) + lane * 4u;
            const float4 k    = mg_tr2_bf4(*reinterpret_cast<device const uint2*>(k_pool + ad));
            const float4 v    = mg_tr2_bf4(*reinterpret_cast<device const uint2*>(v_pool + ad));
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < MG_TR2_HT; ++h) {
                const uint n = j * MG_TR2_HT + h;
                mg_tr2_step(qv[n], k, v, p.scale, m[n], l[n], acc[n]);
            }
        }
    }

    if (lane == 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint n = 0u; n < MG_TR2_VECS; ++n) {
            t_m[sg * MG_TR2_VECS + n] = m[n];
            t_l[sg * MG_TR2_VECS + n] = l[n];
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < MG_TR2_VECS; c += MG_GQA_MERGE) {
        const uint j = c / MG_TR2_HT;  // MG_GQA_MERGE divides MG_TR2_HT: both vectors of a chunk are one row's
        _Pragma("clang loop unroll(full)")
        for (uint a = 0u; a < MG_GQA_MERGE; ++a) {
            const uint at = (sg * MG_GQA_MERGE + a) * MG_HEAD_DIM + lane * 4u;
            t_acc[at + 0u] = acc[c + a].x;
            t_acc[at + 1u] = acc[c + a].y;
            t_acc[at + 2u] = acc[c + a].z;
            t_acc[at + 3u] = acc[c + a].w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint a = tid / MG_HEAD_DIM;
        const uint d = tid % MG_HEAD_DIM;
        const uint h = h0 + c % MG_TR2_HT + a;
        if (tid < MG_GQA_MERGE * MG_HEAD_DIM && j < nr && h < p.hq) {
            const uint n     = c + a;
            const uint shift = lo[j] - L;
            float M = t_m[(shift % MG_ATTN_SPLITS) * MG_TR2_VECS + n];
            for (uint qi = 1u; qi < MG_ATTN_SPLITS; ++qi) {
                M = max(M, t_m[((qi + shift) % MG_ATTN_SPLITS) * MG_TR2_VECS + n]);
            }
            float Ls = 0.0f;
            float O  = 0.0f;
            for (uint qi = 0u; qi < MG_ATTN_SPLITS; ++qi) {
                const uint  s  = (qi + shift) % MG_ATTN_SPLITS;
                const float ls = t_l[s * MG_TR2_VECS + n];
                const float f  = (ls > 0.0f) ? precise::exp(t_m[s * MG_TR2_VECS + n] - M) : 0.0f;
                Ls = fma(ls, f, Ls);
                O  = fma(t_acc[(s * MG_GQA_MERGE + a) * MG_HEAD_DIM + d], f, O);
            }
            out[ulong(r0 + j) * p.o_stride + ulong(h) * MG_HEAD_DIM + d] = mg_f2bf((Ls > 0.0f) ? (O / Ls) : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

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

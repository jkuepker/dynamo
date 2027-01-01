// shaders/nemochonk/nc_dsa_moe.metal — NemoChonk Clamped ReLU^2, Sigmoid Top-K Router,
// rows-exact OCP MXFP4 (E2M1 + UE8M0 block-32) Shortcut Latent MoE, DSA KV/IK write,
// Lightning Indexer + exact radix Top-K, exact BF16 dense/sparse MQA, and MTP helpers.
// Compiled IEEE-strict (-fno-fast-math). Every kernel is rows-exact across any T.

#include "nc_common.h"

// ---------------------------------------------------------------------------------------------------------
// 1. Clamped ReLU^2: out[i] = bf16(max(0, c * tanh(x / c))^2)
// Grid: (ceil(num_elems / 256)) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_clamped_relu2_bf16(
    device const ushort*  in_x  [[buffer(0)]],
    device ushort*        out_y [[buffer(1)]],
    constant NcActParams& p     [[buffer(2)]],
    uint                  gid   [[thread_position_in_grid]])
{
    if (gid >= p.num_elems) return;
    out_y[gid] = nc_f2bf(nc_clamped_relu2_f32(nc_bf2f(in_x[gid]), p.clamp_scale));
}

// ---------------------------------------------------------------------------------------------------------
// 2. Sigmoid Top-K Router (E <= 512, topk <= 32):
//    scores = sigmoid(logits_f32); key = (bias_on_logits ? logits : scores) + bias;
//    top-K by (key desc, id asc), NaN -> -inf; weights = scores[id] / sum(scores[top]) * routed_scale.
// Grid: (num_tokens) x 32 threads (1 simdgroup per token)
// ---------------------------------------------------------------------------------------------------------
kernel void nc_moe_router_topk(
    device const float*      logits  [[buffer(0)]],
    device const float*      biases  [[buffer(1)]],
    device int*              out_ids [[buffer(2)]],
    device float*            out_w   [[buffer(3)]],
    constant NcRouterParams& p       [[buffer(4)]],
    uint                     tg      [[threadgroup_position_in_grid]],
    uint                     lane    [[thread_index_in_simdgroup]])
{
    if (tg >= p.num_tokens) return;
    const uint E = p.num_experts;
    const uint K = p.topk;
    device const float* lg = logits + ulong(tg) * E;

    // Each lane holds up to 16 experts (E <= 512)
    float my_key[16];
    float my_score[16];
    int   my_id[16];
    uint  cnt = 0u;
    for (uint e = lane; e < E; e += 32u) {
        const float l = lg[e];
        const float s = nc_sigmoid(l);
        float key = (p.bias_on_logits != 0u ? l : s) + biases[e];
        if (isnan(key)) key = -INFINITY;
        my_key[cnt]   = key;
        my_score[cnt] = s;
        my_id[cnt]    = int(e);
        ++cnt;
    }

    int   sel_id    = -1;
    float sel_score = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        float best_k = -INFINITY;
        float best_s = 0.0f;
        int   best_i = 0x7FFFFFFF;
        uint  best_slot = 0xFFFFFFFFu;
        for (uint i = 0u; i < cnt; ++i) {
            if (my_key[i] > best_k || (my_key[i] == best_k && my_id[i] < best_i)) {
                best_k    = my_key[i];
                best_s    = my_score[i];
                best_i    = my_id[i];
                best_slot = i;
            }
        }
        // Reduce across 32 lanes: key desc, id asc
        float gk = best_k;
        float gs = best_s;
        int   gi = best_i;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ok = simd_shuffle_xor(gk, off);
            const float os = simd_shuffle_xor(gs, off);
            const int   oi = simd_shuffle_xor(gi, off);
            if (ok > gk || (ok == gk && oi < gi)) {
                gk = ok;
                gs = os;
                gi = oi;
            }
        }
        if (best_slot != 0xFFFFFFFFu && my_id[best_slot] == gi) {
            my_key[best_slot] = -INFINITY;
            my_id[best_slot]  = 0x7FFFFFFF;
        }
        if (lane == k) {
            sel_id    = gi;
            sel_score = gs;
        }
    }

    // Sequential sum in ascending k order (matching magneto contract exactly)
    float sum_s = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        sum_s += simd_broadcast(sel_score, ushort(k));
    }
    const float inv = (sum_s > 0.0f) ? (p.routed_scale / sum_s) : 0.0f;
    if (lane < K) {
        out_ids[ulong(tg) * K + lane] = sel_id;
        out_w[ulong(tg) * K + lane]   = sel_score * inv;
    }
}

// ---------------------------------------------------------------------------------------------------------
// 3. Rows-exact SIMT OCP MXFP4 (E2M1 + UE8M0 block-32) MoE Stage 1:
//    inter_f32[pair, n] = clamped_relu2(x[t] @ W1[eid, n]^T, clamp_scale)   (kept in F32!)
//    Grid: (ceil(n_inter / 8), num_tokens * topk) x 256 threads (8 simdgroups, 1 output row/SG)
// ---------------------------------------------------------------------------------------------------------
static inline float nc_mxfp4_block_dot_bf16(device const ushort* x_row,
                                            device const uchar* w_blk16,
                                            uchar scale_u8) {
    const float sc = nc_ue8m0_to_f32(scale_u8);
    float acc = 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        const float2 wp = kNcE2m1PairLut[w_blk16[j]];
        acc = fma(nc_bf2f(x_row[j * 2u]), wp.x, acc);
        acc = fma(nc_bf2f(x_row[j * 2u + 1u]), wp.y, acc);
    }
    return acc * sc;
}

static inline float nc_mxfp4_block_dot_f32(device const float* x_row,
                                           device const uchar* w_blk16,
                                           uchar scale_u8) {
    const float sc = nc_ue8m0_to_f32(scale_u8);
    float acc = 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        const float2 wp = kNcE2m1PairLut[w_blk16[j]];
        acc = fma(x_row[j * 2u], wp.x, acc);
        acc = fma(x_row[j * 2u + 1u], wp.y, acc);
    }
    return acc * sc;
}

static inline float nc_mxfp4_block_dot_f32_sparse(threadgroup const float* x_row,
                                                  device const uchar* w_blk16,
                                                  uchar scale_u8) {
    const float sc = nc_ue8m0_to_f32(scale_u8);
    float acc = 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        const float x0 = x_row[j * 2u];
        const float x1 = x_row[j * 2u + 1u];
        if (((as_type<uint>(x0) | as_type<uint>(x1)) != 0u) || (as_type<uint>(acc) == 0x80000000u)) {
            const float2 wp = kNcE2m1PairLut[w_blk16[j]];
            acc = fma(x0, wp.x, acc);
            acc = fma(x1, wp.y, acc);
        }
    }
    return acc * sc;
}

kernel void nc_mxfp4_moe_stage1(
    device const ushort*  x_bf16   [[buffer(0)]],
    device const uchar*   w1_blk   [[buffer(1)]],
    device const uchar*   w1_scl   [[buffer(2)]],
    device const int*     topk_ids [[buffer(3)]],
    device float*         inter    [[buffer(4)]],
    constant NcMoeParams& p        [[buffer(5)]],
    uint2                 tg       [[threadgroup_position_in_grid]],
    uint                  sg       [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]])
{
    const uint n    = tg.x * 8u + sg;
    const uint pair = tg.y;
    const uint P    = p.num_tokens * p.topk;
    if (n >= p.n_inter || pair >= P) return;

    const int eid = topk_ids[pair];
    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (lane == 0u) inter[ulong(pair) * p.n_inter + n] = 0.0f;
        return;
    }
    const uint t = pair / p.topk;
    const uint nb = p.k_in >> 5;  // K / 32 blocks
    device const ushort* x_row = x_bf16 + ulong(t) * p.k_in;
    const ulong row_id = ulong(uint(eid)) * p.n_inter + n;
    device const uchar* wb = w1_blk + row_id * ulong(nb * 16u);
    device const uchar* sb = w1_scl + row_id * ulong(nb);

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        sum += nc_mxfp4_block_dot_bf16(x_row + b * 32u, wb + b * 16u, sb[b]);
    }
    const float dot = nc_simd_sum(sum);
    if (lane == 0u) {
        inter[ulong(pair) * p.n_inter + n] = nc_clamped_relu2_f32(dot, p.clamp_scale);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 4. Rows-exact SIMT OCP MXFP4 MoE Stage 2:
//    part_f32[pair, n] = inter_f32[pair] @ W2[eid, n]^T
//    Grid: (ceil(k_in / 8), num_tokens * topk) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_stage2(
    device const float*   inter    [[buffer(0)]],
    device const uchar*   w2_blk   [[buffer(1)]],
    device const uchar*   w2_scl   [[buffer(2)]],
    device const int*     topk_ids [[buffer(3)]],
    device float*         part     [[buffer(4)]],
    constant NcMoeParams& p        [[buffer(5)]],
    uint2                 tg       [[threadgroup_position_in_grid]],
    uint                  sg       [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]])
{
    const uint n    = tg.x * 8u + sg;
    const uint pair = tg.y;
    const uint P    = p.num_tokens * p.topk;
    if (n >= p.k_in || pair >= P) return;

    const int eid = topk_ids[pair];
    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (lane == 0u) part[ulong(pair) * p.k_in + n] = 0.0f;
        return;
    }
    const uint nb = p.n_inter >> 5;
    device const float* i_row = inter + ulong(pair) * p.n_inter;
    const ulong row_id = ulong(uint(eid)) * p.k_in + n;
    device const uchar* wb = w2_blk + row_id * ulong(nb * 16u);
    device const uchar* sb = w2_scl + row_id * ulong(nb);

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        sum += nc_mxfp4_block_dot_f32(i_row + b * 32u, wb + b * 16u, sb[b]);
    }
    const float dot = nc_simd_sum(sum);
    if (lane == 0u) {
        part[ulong(pair) * p.k_in + n] = dot;
    }
}

// ---------------------------------------------------------------------------------------------------------
// 4b. Rows-exact Activation-Sparse SIMT OCP MXFP4 MoE Stage 2 (`spark.cu` v8/v11 + `fitq #111`):
//     Builds compact threadgroup active-block list `tg_active_blks[128]` + bitmask over 32-element blocks
//     where ANY `inter` element has `as_type<uint>(v) != 0u`, stages `inter_row` once in threadgroup SRAM
//     for all 8 simdgroups, skips zero blocks & zero byte-pairs while guarding `scale_u8 == 255` (+Inf*0=NaN)
//     and preserving exact `lane = b & 31` accumulation order -> 100% 0-bit identical to `nc_mxfp4_moe_stage2`!
//     Grid: (ceil(k_in / 8), num_tokens * topk) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_stage2_sparse(
    device const float*   inter    [[buffer(0)]],
    device const uchar*   w2_blk   [[buffer(1)]],
    device const uchar*   w2_scl   [[buffer(2)]],
    device const int*     topk_ids [[buffer(3)]],
    device float*         part     [[buffer(4)]],
    constant NcMoeParams& p        [[buffer(5)]],
    uint2                 tg       [[threadgroup_position_in_grid]],
    uint                  tid      [[thread_index_in_threadgroup]],
    uint                  sg       [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_inter[4096];
    threadgroup uchar tg_active_blks[128];
    threadgroup uint  tg_active_mask[4];
    threadgroup uint  tg_sg_cnt[4];
    threadgroup uint  tg_num_active;

    const uint n    = tg.x * 8u + sg;
    const uint pair = tg.y;
    const uint P    = p.num_tokens * p.topk;
    if (pair >= P) return;

    const int eid = topk_ids[pair];
    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (n < p.k_in && lane == 0u) part[ulong(pair) * p.k_in + n] = 0.0f;
        return;
    }

    const uint nb = p.n_inter >> 5;
    device const float* i_row = inter + ulong(pair) * p.n_inter;

    if (nb > 128u) {
        if (n >= p.k_in) return;
        const ulong row_id = ulong(uint(eid)) * p.k_in + n;
        device const uchar* wb = w2_blk + row_id * ulong(nb * 16u);
        device const uchar* sb = w2_scl + row_id * ulong(nb);
        float sum = 0.0f;
        for (uint b = lane; b < nb; b += 32u) {
            sum += nc_mxfp4_block_dot_f32(i_row + b * 32u, wb + b * 16u, sb[b]);
        }
        const float dot = nc_simd_sum(sum);
        if (lane == 0u) part[ulong(pair) * p.k_in + n] = dot;
        return;
    }

    for (uint i = tid; i < p.n_inter; i += 256u) {
        tg_inter[i] = i_row[i];
    }
    if (tid < 4u) {
        tg_active_mask[tid] = 0u;
        tg_sg_cnt[tid]      = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint active = 0u;
    if (sg < 4u) {
        if (tid < nb) {
            uint or_bits = 0u;
            threadgroup const float* bp = tg_inter + tid * 32u;
            for (uint k = 0u; k < 32u; ++k) {
                or_bits |= as_type<uint>(bp[k]);
            }
            active = (or_bits != 0u) ? 1u : 0u;
        }
        const uint m32  = nc_simd_or_u32(active << lane);
        const uint incl = simd_prefix_inclusive_sum(active);
        if (lane == 0u)  tg_active_mask[sg] = m32;
        if (lane == 31u) tg_sg_cnt[sg]      = incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        const uint incl = simd_prefix_inclusive_sum(active);
        uint base = 0u;
        for (uint w = 0u; w < sg; ++w) base += tg_sg_cnt[w];
        if (active != 0u) {
            tg_active_blks[base + incl - 1u] = uchar(tid);
        }
        if (tid == 0u) {
            tg_num_active = tg_sg_cnt[0] + tg_sg_cnt[1] + tg_sg_cnt[2] + tg_sg_cnt[3];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n >= p.k_in) return;

    const ulong row_id = ulong(uint(eid)) * p.k_in + n;
    device const uchar* wb = w2_blk + row_id * ulong(nb * 16u);
    device const uchar* sb = w2_scl + row_id * ulong(nb);

    float sum = 0.0f;
    const uint num_act = tg_num_active;
    const uint lane_bit = 1u << lane;
    const uint my_mask  = (tg_active_mask[0] | tg_active_mask[1] |
                           tg_active_mask[2] | tg_active_mask[3]) & lane_bit;

    if (num_act == 0u || my_mask == 0u) {
        for (uint b = lane; b < nb; b += 32u) {
            const uchar s = sb[b];
            if (s == 255u) {
                sum += 0.0f * nc_ue8m0_to_f32(s);
            }
        }
    } else if (num_act == 1u) {
        const uint b_only = uint(tg_active_blks[0]);
        for (uint b = lane; b < nb; b += 32u) {
            const uchar s = sb[b];
            if (b == b_only) {
                sum += nc_mxfp4_block_dot_f32_sparse(tg_inter + b * 32u, wb + b * 16u, s);
            } else {
                sum += (s == 255u) ? (0.0f * nc_ue8m0_to_f32(s)) : 0.0f;
            }
        }
    } else {
        for (uint b = lane; b < nb; b += 32u) {
            const uchar s = sb[b];
            if ((tg_active_mask[b >> 5] & lane_bit) == 0u) {
                sum += (s == 255u) ? (0.0f * nc_ue8m0_to_f32(s)) : 0.0f;
            } else {
                sum += nc_mxfp4_block_dot_f32_sparse(tg_inter + b * 32u, wb + b * 16u, s);
            }
        }
    }

    const float dot = nc_simd_sum(sum);
    if (lane == 0u) {
        part[ulong(pair) * p.k_in + n] = dot;
    }
}

// ---------------------------------------------------------------------------------------------------------
// 5. MoE weighted reduce in ascending k order -> BF16 [T, k_in]
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_reduce(
    device const float*   part     [[buffer(0)]],
    device const float*   topk_w   [[buffer(1)]],
    device ushort*        out_bf16 [[buffer(2)]],
    constant NcMoeParams& p        [[buffer(3)]],
    uint                  tg       [[threadgroup_position_in_grid]],
    uint                  tid      [[thread_index_in_threadgroup]])
{
    if (tg >= p.num_tokens) return;
    const uint K = p.topk;
    const uint D = p.k_in;
    const ulong out_base = ulong(tg) * D;
    for (uint d = tid; d < D; d += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            const ulong pair = ulong(tg) * K + k;
            acc = fma(topk_w[pair], part[pair * D + d], acc);
        }
        out_bf16[out_base + d] = nc_f2bf(acc);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 6. DSA paged KV + indexer K write (BF16)
//    k_slab / v_slab: [num_pages, page_tokens, kv_head_dim]
//    ik_slab:         [num_pages, page_tokens, idx_head_dim]
// Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_dsa_kv_write(
    device const ushort*        k_in       [[buffer(0)]],
    device const ushort*        v_in       [[buffer(1)]],
    device const ushort*        ik_in      [[buffer(2)]],
    device ushort*              k_slab     [[buffer(3)]],
    device ushort*              v_slab     [[buffer(4)]],
    device ushort*              ik_slab    [[buffer(5)]],
    device const int*           page_table [[buffer(6)]],
    device const int*           tok_slot   [[buffer(7)]],
    device const int*           tok_pos    [[buffer(8)]],
    constant NcDsaKvWriteParams& p         [[buffer(9)]],
    uint                        tg         [[threadgroup_position_in_grid]],
    uint                        tid        [[thread_index_in_threadgroup]])
{
    if (tg >= p.num_tokens) return;
    const int slot = tok_slot[tg];
    const int pos  = tok_pos[tg];
    if (slot < 0 || uint(slot) >= p.num_slots || pos < 0) return;

    const uint page_idx = uint(pos) / p.page_tokens;
    const uint page_off = uint(pos) % p.page_tokens;
    if (page_idx >= p.max_pages_per_slot) return;

    const int pid = page_table[ulong(uint(slot)) * p.max_pages_per_slot + page_idx];
    if (pid < 0 || uint(pid) >= p.num_pages) return;

    const ulong row = ulong(uint(pid)) * p.page_tokens + page_off;
    const ulong kv_dst = row * p.kv_head_dim;
    const ulong kv_src = ulong(tg) * p.kv_head_dim;
    for (uint d = tid; d < p.kv_head_dim; d += 256u) {
        k_slab[kv_dst + d] = k_in[kv_src + d];
        v_slab[kv_dst + d] = v_in[kv_src + d];
    }
    const ulong ik_dst = row * p.idx_head_dim;
    const ulong ik_src = ulong(tg) * p.idx_head_dim;
    for (uint d = tid; d < p.idx_head_dim; d += 256u) {
        ik_slab[ik_dst + d] = ik_in[ik_src + d];
    }
}

// ---------------------------------------------------------------------------------------------------------
// 7. DSA Lightning Indexer score pass:
//    score(t, j) = sum_{h=0..ih-1} (w_idx[t, h] * weights_scale) * max(0, dot(q_idx[t, h], k_cache[slot, j]))
// Grid: (num_tokens, ceil(scores_stride / 256)) x 256 threads (1 thread per cached position j)
// ---------------------------------------------------------------------------------------------------------
kernel void nc_dsa_idx_scores(
    device const ushort*   q_idx      [[buffer(0)]],
    device const ushort*   w_idx      [[buffer(1)]],
    device const ushort*   ik_slab    [[buffer(2)]],
    device const int*      page_table [[buffer(3)]],
    device const int*      tok_slot   [[buffer(4)]],
    device const int*      tok_pos    [[buffer(5)]],
    device float*          scores     [[buffer(6)]],
    constant NcDsaIdxParams& p        [[buffer(7)]],
    uint2                  tg         [[threadgroup_position_in_grid]],
    uint                   tid        [[thread_index_in_threadgroup]])
{
    const uint t = tg.x;
    const uint j = tg.y * 256u + tid;
    if (t >= p.num_tokens || j >= p.scores_stride) return;

    const int slot = tok_slot[t];
    const int pos  = tok_pos[t];
    if (slot < 0 || uint(slot) >= p.num_slots || pos < 0) return;

    const uint L = min(uint(pos) + 1u, p.scores_stride);
    if (L <= p.topk || j >= L) return;

    const uint page_idx = j / p.page_tokens;
    const uint page_off = j % p.page_tokens;
    if (page_idx >= p.max_pages_per_slot) {
        scores[ulong(t) * p.scores_stride + j] = -INFINITY;
        return;
    }
    const int pid = page_table[ulong(uint(slot)) * p.max_pages_per_slot + page_idx];
    if (pid < 0 || uint(pid) >= p.num_pages) {
        scores[ulong(t) * p.scores_stride + j] = -INFINITY;
        return;
    }

    const ulong k_base = (ulong(uint(pid)) * p.page_tokens + page_off) * p.idx_head_dim;
    float total = 0.0f;
    for (uint h = 0u; h < p.idx_n_heads; ++h) {
        const ulong q_base = (ulong(t) * p.idx_n_heads + h) * p.idx_head_dim;
        float dot = 0.0f;
        for (uint d = 0u; d < p.idx_head_dim; ++d) {
            dot = fma(nc_bf2f(q_idx[q_base + d]), nc_bf2f(ik_slab[k_base + d]), dot);
        }
        const float rel = dot > 0.0f ? dot : 0.0f;
        const float w   = nc_bf2f(w_idx[ulong(t) * p.idx_n_heads + h]) * p.weights_scale;
        total = fma(w, rel, total);
    }
    scores[ulong(t) * p.scores_stride + j] = total;
}

// ---------------------------------------------------------------------------------------------------------
// 8. DSA Lightning Indexer exact 4-pass 8-bit MSB-first radix top-K + ascending compaction
//    Grid: (num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_dsa_idx_select(
    device const float*    scores     [[buffer(0)]],
    device const int*      tok_slot   [[buffer(1)]],
    device const int*      tok_pos    [[buffer(2)]],
    device int*            out_topk   [[buffer(3)]],
    constant NcDsaIdxParams& p        [[buffer(4)]],
    uint                   tg         [[threadgroup_position_in_grid]],
    uint                   tid        [[thread_index_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint s_hist[256];
    threadgroup uint        s_sel[2];
    threadgroup uint        s_wsum[2][8];

    const uint t = tg;
    if (t >= p.num_tokens) return;
    const int slot = tok_slot[t];
    const int pos  = tok_pos[t];
    device int* o  = out_topk + ulong(t) * p.topk;
    const uint L   = (slot < 0 || uint(slot) >= p.num_slots || pos < 0)
                         ? 0u
                         : min(uint(pos) + 1u, p.scores_stride);

    if (L <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) {
            o[i] = (i < L) ? int(i) : -1;
        }
        return;
    }

    device const float* sc = scores + ulong(t) * p.scores_stride;
    uint prefix = 0u, mask = 0u, rem = p.topk;

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - 8u * pass;
        atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = tid; j < L; j += 256u) {
            const uint key = nc_float_okey(sc[j]);
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&s_hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint c[8];
            uint tot = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                c[i] = atomic_load_explicit(&s_hist[255u - (lane * 8u + i)], memory_order_relaxed);
                tot += c[i];
            }
            const uint incl = simd_prefix_inclusive_sum(tot);
            const uint excl = incl - tot;
            if (excl < rem && rem <= incl) {
                uint cum = excl;
                bool found = false;
                for (uint i = 0u; i < 8u; ++i) {
                    if (!found) {
                        if (cum + c[i] >= rem) {
                            s_sel[0] = 255u - (lane * 8u + i);
                            s_sel[1] = rem - cum;
                            found = true;
                        } else {
                            cum += c[i];
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= (s_sel[0] << shift);
        mask   |= (255u << shift);
        rem     = s_sel[1];
    }

    const uint thr    = prefix;
    const uint rem_eq = rem;

    uint G = 0u, Q = 0u, tile = 0u;
    for (uint base = 0u; base < L; base += 256u, ++tile) {
        const uint j = base + tid;
        const bool in = j < L;
        const uint key = in ? nc_float_okey(sc[j]) : 0u;
        const uint gt = (in && key > thr) ? 1u : 0u;
        const uint eq = (in && key == thr) ? 1u : 0u;
        const uint packed = gt | (eq << 16);
        const uint incl = simd_prefix_inclusive_sum(packed);
        threadgroup uint* wsum = s_wsum[tile & 1u];
        if (lane == 31u) wsum[sg] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint before = 0u, total = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            const uint v = wsum[w];
            if (w < sg) before += v;
            total += v;
        }
        const uint excl     = before + incl - packed;
        const uint g_before = G + (excl & 0xFFFFu);
        const uint e_before = Q + (excl >> 16);
        if (gt != 0u) {
            o[g_before + (e_before < rem_eq ? e_before : rem_eq)] = int(j);
        } else if (eq != 0u && e_before < rem_eq) {
            o[g_before + e_before] = int(j);
        }
        G += (total & 0xFFFFu);
        Q += (total >> 16);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 9. Exact BF16 dense / sparse MQA (NoPE, hd in {128, 256}, 8 simdgroups split-KV per (token, head))
//    Grid: (num_q_heads, num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_dsa_sparse_mqa(
    device const ushort*    q          [[buffer(0)]],
    device const ushort*    k_slab     [[buffer(1)]],
    device const ushort*    v_slab     [[buffer(2)]],
    device const int*       page_table [[buffer(3)]],
    device const int*       tok_slot   [[buffer(4)]],
    device const int*       tok_pos    [[buffer(5)]],
    device const int*       topk_pos   [[buffer(6)]],
    device ushort*          out_bf16   [[buffer(7)]],
    constant NcDsaMqaParams& p         [[buffer(8)]],
    uint2                   tg         [[threadgroup_position_in_grid]],
    uint                    sg         [[simdgroup_index_in_threadgroup]],
    uint                    lane       [[thread_index_in_simdgroup]])
{
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8][256];

    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= p.num_q_heads || t >= p.num_tokens) return;

    const uint hd = p.kv_head_dim;
    const ulong q_off = (ulong(t) * p.num_q_heads + h) * hd;
    const int slot = tok_slot[t];
    const int pos  = tok_pos[t];
    if (slot < 0 || uint(slot) >= p.num_slots || pos < 0) {
        if (sg == 0u) {
            for (uint d = lane; d < hd; d += 32u) out_bf16[q_off + d] = 0u;
        }
        return;
    }

    const uint L = uint(pos) + 1u;
    const bool sparse = (p.use_topk != 0u) && (L > p.topk);
    const uint n_items = sparse ? p.topk : L;
    device const int* tk_row = sparse ? (topk_pos + ulong(t) * p.topk) : nullptr;
    device const int* pt_row = page_table + ulong(uint(slot)) * p.max_pages_per_slot;

    // Load Q[t, h, :] into registers (hd <= 256 => <= 8 floats/lane)
    float qv[8];
    float ov[8];
    const uint elems = hd >> 5;  // 4 for hd=128, 8 for hd=256
    for (uint e = 0u; e < elems; ++e) {
        qv[e] = nc_bf2f(q[q_off + e * 32u + lane]);
        ov[e] = 0.0f;
    }

    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    for (uint idx = sg; idx < n_items; idx += 8u) {
        const int j = sparse ? tk_row[idx] : int(idx);
        if (j < 0 || uint(j) >= L) continue;
        const uint p_idx = uint(j) / p.page_tokens;
        const uint p_off = uint(j) % p.page_tokens;
        if (p_idx >= p.max_pages_per_slot) continue;
        const int pid = pt_row[p_idx];
        if (pid < 0 || uint(pid) >= p.num_pages) continue;

        const ulong kv_base = (ulong(uint(pid)) * p.page_tokens + p_off) * hd;
        float dot = 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            dot = fma(qv[e], nc_bf2f(k_slab[kv_base + e * 32u + lane]), dot);
        }
        const float score = nc_simd_sum(dot) * p.attn_scale;
        const float m_new = max(m_cur, score);
        const float alpha = (m_cur == -INFINITY) ? 0.0f : precise::exp(m_cur - m_new);
        const float beta  = precise::exp(score - m_new);
        l_cur = fma(l_cur, alpha, beta);
        for (uint e = 0u; e < elems; ++e) {
            ov[e] = fma(ov[e], alpha, beta * nc_bf2f(v_slab[kv_base + e * 32u + lane]));
        }
        m_cur = m_new;
    }

    if (lane == 0u) {
        s_m[sg] = m_cur;
        s_l[sg] = l_cur;
    }
    for (uint e = 0u; e < elems; ++e) {
        s_o[sg][e * 32u + lane] = ov[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint w = 0u; w < 8u; ++w) gm = max(gm, s_m[w]);
        if (gm == -INFINITY) {
            for (uint e = 0u; e < elems; ++e) out_bf16[q_off + e * 32u + lane] = 0u;
            return;
        }
        float gl = 0.0f;
        float w_scale[8];
        for (uint w = 0u; w < 8u; ++w) {
            const float sc = (s_m[w] == -INFINITY) ? 0.0f : precise::exp(s_m[w] - gm);
            w_scale[w] = sc;
            gl = fma(s_l[w], sc, gl);
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            const uint d = e * 32u + lane;
            float acc = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                acc = fma(s_o[w][d], w_scale[w], acc);
            }
            out_bf16[q_off + d] = nc_f2bf(acc * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 9b. 4-head grouped MQA (DYNAMO_NO_NC_C2R2_MQA4=1 rolls back to 9). Same per-head arithmetic and bits as
//     nc_dsa_sparse_mqa; one threadgroup serves 4 query heads, so each scattered K / V word is read once per 4 heads.
//     Heads merge one at a time through s_o, keeping threadgroup memory below 9 KiB.
//     Grid: (ceil(num_q_heads / 4), num_tokens) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_dsa_sparse_mqa4(
    device const ushort*    q          [[buffer(0)]],
    device const ushort*    k_slab     [[buffer(1)]],
    device const ushort*    v_slab     [[buffer(2)]],
    device const int*       page_table [[buffer(3)]],
    device const int*       tok_slot   [[buffer(4)]],
    device const int*       tok_pos    [[buffer(5)]],
    device const int*       topk_pos   [[buffer(6)]],
    device ushort*          out_bf16   [[buffer(7)]],
    constant NcDsaMqaParams& p         [[buffer(8)]],
    uint2                   tg         [[threadgroup_position_in_grid]],
    uint                    sg         [[simdgroup_index_in_threadgroup]],
    uint                    lane       [[thread_index_in_simdgroup]])
{
    threadgroup float s_m[8][4];
    threadgroup float s_l[8][4];
    threadgroup float s_o[8][256];

    const uint h0 = tg.x * 4u;
    const uint t  = tg.y;
    if (h0 >= p.num_q_heads || t >= p.num_tokens) return;

    const uint hd = p.kv_head_dim;
    const ulong q_off = (ulong(t) * p.num_q_heads + h0) * hd;
    const int slot = tok_slot[t];
    const int pos  = tok_pos[t];
    if (slot < 0 || uint(slot) >= p.num_slots || pos < 0) {
        if (sg == 0u) {
            for (uint j = 0u; j < 4u && h0 + j < p.num_q_heads; ++j) {
                for (uint d = lane; d < hd; d += 32u) out_bf16[q_off + ulong(j) * hd + d] = 0u;
            }
        }
        return;
    }

    const uint L = uint(pos) + 1u;
    const bool sparse = (p.use_topk != 0u) && (L > p.topk);
    const uint n_items = sparse ? p.topk : L;
    device const int* tk_row = sparse ? (topk_pos + ulong(t) * p.topk) : nullptr;
    device const int* pt_row = page_table + ulong(uint(slot)) * p.max_pages_per_slot;

    float qv[4][8];
    float ov[4][8];
    const uint elems = hd >> 5;  // 4 for hd=128, 8 for hd=256
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 4u; ++j) {
        const bool live = h0 + j < p.num_q_heads;
        for (uint e = 0u; e < elems; ++e) {
            qv[j][e] = live ? nc_bf2f(q[q_off + ulong(j) * hd + e * 32u + lane]) : 0.0f;
            ov[j][e] = 0.0f;
        }
    }

    float m_cur[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_cur[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint idx = sg; idx < n_items; idx += 8u) {
        const int jk = sparse ? tk_row[idx] : int(idx);
        if (jk < 0 || uint(jk) >= L) continue;
        const uint p_idx = uint(jk) / p.page_tokens;
        const uint p_off = uint(jk) % p.page_tokens;
        if (p_idx >= p.max_pages_per_slot) continue;
        const int pid = pt_row[p_idx];
        if (pid < 0 || uint(pid) >= p.num_pages) continue;

        const ulong kv_base = (ulong(uint(pid)) * p.page_tokens + p_off) * hd;
        float kw[8];
        float vw[8];
        for (uint e = 0u; e < elems; ++e) {
            kw[e] = nc_bf2f(k_slab[kv_base + e * 32u + lane]);
            vw[e] = nc_bf2f(v_slab[kv_base + e * 32u + lane]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            float dot = 0.0f;
            for (uint e = 0u; e < elems; ++e) {
                dot = fma(qv[j][e], kw[e], dot);
            }
            const float score = nc_simd_sum(dot) * p.attn_scale;
            const float m_new = max(m_cur[j], score);
            const float alpha = (m_cur[j] == -INFINITY) ? 0.0f : precise::exp(m_cur[j] - m_new);
            const float beta  = precise::exp(score - m_new);
            l_cur[j] = fma(l_cur[j], alpha, beta);
            for (uint e = 0u; e < elems; ++e) {
                ov[j][e] = fma(ov[j][e], alpha, beta * vw[e]);
            }
            m_cur[j] = m_new;
        }
    }

    if (lane == 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            s_m[sg][j] = m_cur[j];
            s_l[sg][j] = l_cur[j];
        }
    }
    for (uint j = 0u; j < 4u && h0 + j < p.num_q_heads; ++j) {
        for (uint e = 0u; e < elems; ++e) {
            s_o[sg][e * 32u + lane] = ov[j][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const ulong o_off = q_off + ulong(j) * hd;
            float gm = -INFINITY;
            for (uint w = 0u; w < 8u; ++w) gm = max(gm, s_m[w][j]);
            if (gm == -INFINITY) {
                for (uint e = 0u; e < elems; ++e) out_bf16[o_off + e * 32u + lane] = 0u;
            } else {
                float gl = 0.0f;
                float w_scale[8];
                for (uint w = 0u; w < 8u; ++w) {
                    const float sc = (s_m[w][j] == -INFINITY) ? 0.0f : precise::exp(s_m[w][j] - gm);
                    w_scale[w] = sc;
                    gl = fma(s_l[w][j], sc, gl);
                }
                const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                for (uint e = 0u; e < elems; ++e) {
                    const uint d = e * 32u + lane;
                    float acc = 0.0f;
                    for (uint w = 0u; w < 8u; ++w) {
                        acc = fma(s_o[w][d], w_scale[w], acc);
                    }
                    out_bf16[o_off + d] = nc_f2bf(acc * inv_l);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 10. MTP utility kernels (concat [en | hn], 2-way & 3-way BF16 residual add, row gather)
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mtp_concat_bf16(
    device const ushort*     a   [[buffer(0)]],
    device const ushort*     b   [[buffer(1)]],
    device ushort*           out [[buffer(2)]],
    constant NcMtpUtilParams& p  [[buffer(3)]],
    uint                     tg  [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]])
{
    if (tg >= p.rows) return;
    const ulong dst = ulong(tg) * (2ul * p.dim);
    const ulong src = ulong(tg) * p.dim;
    for (uint d = tid; d < p.dim; d += 256u) {
        out[dst + d]         = a[src + d];
        out[dst + p.dim + d] = b[src + d];
    }
}

kernel void nc_add_bf16(
    device const ushort*     a   [[buffer(0)]],
    device const ushort*     b   [[buffer(1)]],
    device ushort*           out [[buffer(2)]],
    constant NcMtpUtilParams& p  [[buffer(3)]],
    uint                     gid [[thread_position_in_grid]])
{
    const ulong n = ulong(p.rows) * p.dim;
    if (ulong(gid) >= n) return;
    out[gid] = nc_f2bf(nc_bf2f(a[gid]) + nc_bf2f(b[gid]));
}

kernel void nc_add3_bf16(
    device const ushort*     a   [[buffer(0)]],
    device const ushort*     b   [[buffer(1)]],
    device const ushort*     c   [[buffer(2)]],
    device ushort*           out [[buffer(3)]],
    constant NcMtpUtilParams& p  [[buffer(4)]],
    uint                     gid [[thread_position_in_grid]])
{
    const ulong n = ulong(p.rows) * p.dim;
    if (ulong(gid) >= n) return;
    out[gid] = nc_f2bf(nc_bf2f(a[gid]) + nc_bf2f(b[gid]) + nc_bf2f(c[gid]));
}

kernel void nc_gather_rows_bf16(
    device const ushort*     src0     [[buffer(0)]],
    device const ushort*     src1     [[buffer(1)]],
    device const int*        src_code [[buffer(2)]],
    device ushort*           dst      [[buffer(3)]],
    constant NcMtpUtilParams& p       [[buffer(4)]],
    uint                     tg       [[threadgroup_position_in_grid]],
    uint                     tid      [[thread_index_in_threadgroup]])
{
    if (tg >= p.rows) return;
    const int code = src_code[tg];
    const ulong dst_base = ulong(tg) * p.dim;
    if (code >= 0) {
        const uint r = uint(code);
        if (r >= p.src0_rows) {
            for (uint d = tid; d < p.dim; d += 256u) dst[dst_base + d] = 0u;
            return;
        }
        const ulong sb = ulong(r) * p.dim;
        for (uint d = tid; d < p.dim; d += 256u) dst[dst_base + d] = src0[sb + d];
    } else {
        const uint r = uint(-code - 1);
        if (r >= p.src1_rows) {
            for (uint d = tid; d < p.dim; d += 256u) dst[dst_base + d] = 0u;
            return;
        }
        const ulong sb = ulong(r) * p.dim;
        for (uint d = tid; d < p.dim; d += 256u) dst[dst_base + d] = src1[sb + d];
    }
}

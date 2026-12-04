// shaders/nvfp4_moe.metal — Inkling-2-Mini NVFP4 (L0..19, + opt Coda L20..23) MoE Kernels
//
// Implements:
//   1. `ink_moe_build_union`     : On-device unique expert union table + indirect dispatch args (R=1..16)
//   2. `ink_moe_group_pairs`     : Expert histogram/prefix/scatter into BM-row tiles for NAX prefill (T>=16)
//   3. `nv_moe_w13_situ_r1`      : Barrier-free 1-row SIMT uint4 bit-trick decode GEMV + exact SiTU
//   4. `nv_moe_w13_situ_union`   : Indirect union-grouped R=1..16 GEMV streaming each active expert ONCE
//   5. `nv_moe_w2_union`         : Indirect union-grouped R=1..16 w2 GEMV (4 lanes/row, BN=16, tg=64)
//   6. `nv_moe_w2_tail_mr`       : Zero-extra-scratch R=1..16 w2 + ascending k=0..7 combine + optional TAIL=1
//   7. `ink_moe_gather_tail`     : Ascending k=0..7 combine + optional TAIL=1 (FP32 mlp_sconv + block/partial)
//   8. `nv_moe_nax_gu` / `dn`    : Metal 4 mpp::tensor_ops::matmul2d grouped prefill MoE (TG bfloat + half*fp4)
//   9. `nv_moe_w4a4_quant_test`  : Optional W4A4 fouroversix_mae activation quantizer parity kernel (§1.2.C)

#include "ink_common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// Parameter Structs (bound at [[buffer(num_buffers)]] per #39 ABI)
// ============================================================================
struct MoeBuildUnionParams {
    uint num_rows;
    uint num_experts;
    uint topk;
    uint grid_y_w13; // 72 (BN=16 for I=1152)
    uint grid_y_w2;  // 144 (BN=16 for D=2304)
    uint pad[3];
};

struct MoeGroupParams {
    uint num_rows;
    uint num_experts;
    uint topk;
    uint tile_m;
    uint grid_x_gu;
    uint grid_x_dn;
    uint max_tiles;
    uint gx_swizzle;
};

struct MoeSimtParams {
    uint  num_rows;       // R (1..16)
    uint  num_experts;    // 128
    uint  topk;           // 8
    uint  hidden_size;    // 2304
    uint  inter_size;     // 1152
    uint  pos0;           // Base token position for TAIL=1 mlp_sconv
    uint  ring_rows;      // Conv ring capacity (19 standard)
    uint  num_blocks;     // Current AttnRes block count (for is_block_first push)
    uint  flags;          // bit0: fuse_tail (TAIL=1), bit1: is_block_first, bit2: x_aligned16,
                          // bit3: w_aligned16, bit4: amax_pair, bit5: has_tree_conv
    float outer_denom;    // 2688.0f
    float gate_cap;       // 4.0f
    float up_cap;         // 25.0f
    uint  tree_parent[4];
};

struct MoeNaxParams {
    uint  num_rows;       // T
    uint  num_experts;    // 128
    uint  topk;           // 8
    uint  hidden_size;    // 2304
    uint  inter_size;     // 1152
    uint  flags;          // bit0: amax_pair, bit1: use_half_fp4, bit2: vec8_combine
    float outer_denom;    // 2688.0f
    float gate_cap;       // 4.0f
    float up_cap;         // 25.0f
    uint  max_tiles;      // capacity of tile_map
    uint  pad[2];
};

// Local 32-row union entry (keeps shared `common.metal::UnionEntry` ABI untouched for R <= 16).
// 40 bytes/entry -> 16 + 256 * 40 = 10,256 B (16B aligned for trailing IndirectGridArgs[2]).
struct UnionEntry32 {
    uint  expert_id;
    uint  row_mask;         // Full 32-bit mask for R = 1..32
    uchar slot_for_row[32]; // k in 0..topk-1 for each active row bit
};

// ============================================================================
// 1. On-Device Union Builder (`ink_moe_build_union`, 1 TG of 128 threads)
//    Handles standard distinct top-8 AND intra-row duplicate/invalid IDs!
// ============================================================================
kernel void ink_moe_build_union(device const int*          expert_ids    [[buffer(0)]],
                                device uchar*              union_buf     [[buffer(1)]],
                                device IndirectGridArgs*   indirect_args [[buffer(2)]],
                                constant MoeBuildUnionParams& p          [[buffer(3)]],
                                uint tid  [[thread_index_in_threadgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_sg_sum[4];

    const uint R = min(p.num_rows, 16u);
    const uint E = min(p.num_experts, 128u);
    const uint K = p.topk;

    // Count raw active `(expert, occ)` entries first:
    // - On correlated draft trees (`u_raw <= 20`, e.g. `R=8 Tree` where `60 MB` fits inside M5 Max's `48 MB` SLC),
    //   splitting `>4`-row hot experts into `<=4`-row chunks eliminates GPU tail-wave stragglers (`19.24 -> 13.71 ms`!).
    // - On wider unions (`u_raw > 20`, e.g. `R=8/12/16` & `B=16` where `90-366 MB >> 48 MB` SLC),
    //   keep 1 `UnionEntry` per `(expert, occ)` so every `4.48 MB` expert streams from DRAM AT MOST ONCE!
    uint max_dup_in_row = 0u;
    if (tid < E) {
        for (uint r = 0u; r < R; ++r) {
            uint dup = 0u;
            for (uint k = 0u; k < K; ++k) {
                if (expert_ids[r * K + k] == int(tid)) ++dup;
            }
            max_dup_in_row = max(max_dup_in_row, dup);
        }
    }
    const uint raw_sg_tot = simd_sum(max_dup_in_row);
    if (lane == 0u) s_sg_sum[sg] = raw_sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint u_raw = s_sg_sum[0] + s_sg_sum[1] + s_sg_sum[2] + s_sg_sum[3];
    const uint auto_w = (R >= 5u && u_raw <= 20u) ? 4u : ((R >= 9u && u_raw <= 44u) ? 8u : 16u);
    const uint max_w  = (p.pad[0] != 0u) ? p.pad[0] : auto_w;

    uint total_chunks = 0u;
    if (tid < E) {
        if (max_w >= 16u) {
            total_chunks = max_dup_in_row;
        } else {
            for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
                uint cnt_occ = 0u;
                for (uint r = 0u; r < R; ++r) {
                    uint seen = 0u;
                    for (uint k = 0u; k < K; ++k) {
                        if (expert_ids[r * K + k] == int(tid)) {
                            if (seen == occ) { ++cnt_occ; break; }
                            ++seen;
                        }
                    }
                }
                total_chunks += (cnt_occ + max_w - 1u) / max_w;
            }
        }
    }

    const uint sg_pre = simd_prefix_exclusive_sum(total_chunks);
    const uint sg_tot = simd_sum(total_chunks);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) s_sg_sum[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u, acc = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) sg_base += s_sg_sum[s];
        acc += s_sg_sum[s];
    }
    uint out_idx = sg_base + sg_pre;

    if (tid == 0u) {
        device UnionTableHeader* hdr = (device UnionTableHeader*)union_buf;
        hdr->u_count  = acc;
        hdr->num_rows = R;
        hdr->pad[0]   = 0u;
        hdr->pad[1]   = 0u;

        const uint gx = max(acc, 1u);
        indirect_args[0] = IndirectGridArgs{gx, p.grid_y_w13, 1u, 0u};
        indirect_args[1] = IndirectGridArgs{gx, p.grid_y_w2,  1u, 0u};
    }

    if (tid < E && total_chunks > 0u) {
        device UnionEntry* entries = (device UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
            UnionEntry full_ent;
            full_ent.expert_id = tid;
            full_ent.row_mask  = 0u;
            for (uint i = 0u; i < 16u; ++i) full_ent.slot_for_row[i] = 0xFFu;

            for (uint r = 0u; r < R; ++r) {
                uint seen = 0u;
                for (uint k = 0u; k < K; ++k) {
                    if (expert_ids[r * K + k] == int(tid)) {
                        if (seen == occ) {
                            full_ent.row_mask |= (1u << r);
                            full_ent.slot_for_row[r] = uchar(k);
                            break;
                        }
                        ++seen;
                    }
                }
            }
            if (max_w >= 16u) {
                if (out_idx < 128u) entries[out_idx] = full_ent;
                ++out_idx;
            } else {
                uint rem = full_ent.row_mask;
                while (rem != 0u) {
                    UnionEntry sub = full_ent;
                    uint sub_mask = 0u;
                    for (uint q = 0u; q < max_w && rem != 0u; ++q) {
                        const uint b = rem & (~rem + 1u);
                        sub_mask |= b;
                        rem ^= b;
                    }
                    sub.row_mask = sub_mask;
                    if (out_idx < 128u) {
                        entries[out_idx] = sub;
                    }
                    ++out_idx;
                }
            }
        }
    }
}

// Fast 1-TG (< 1.5 us) pre-built UnionTable splitter for correlated R=5..16 speculative verify trees (`u_in <= 20`):
// Splits hot experts (`popcount(row_mask) > 4`) ONLY when `u_in <= 20` (SLC-resident); passes through untouched when `u_in > 20`!
kernel void ink_moe_split_union_w4(device const uchar*          src_union     [[buffer(0)]],
                                   device uchar*                dst_union     [[buffer(1)]],
                                   device IndirectGridArgs*     indirect_args [[buffer(2)]],
                                   constant MoeBuildUnionParams& p            [[buffer(3)]],
                                   uint tid  [[thread_index_in_threadgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_sg_sum[4];
    device const UnionTableHeader* shdr = (device const UnionTableHeader*)src_union;
    device const UnionEntry* sentries   = (device const UnionEntry*)(src_union + sizeof(UnionTableHeader));
    const uint u_in     = min(shdr->u_count, 128u);
    const uint R        = min(p.num_rows, 16u);
    const uint rmask    = (R >= 16u) ? 0xFFFFu : ((1u << R) - 1u);
    const uint auto_w   = (R >= 5u && u_in <= 24u) ? 4u : ((R >= 9u && u_in <= 44u) ? 8u : 16u);
    const uint split_w  = (p.pad[0] != 0u) ? p.pad[0] : auto_w;
    const bool do_split = (split_w < 16u);

    uint mask = 0u;
    uint chunks = 0u;
    if (tid < u_in) {
        mask = sentries[tid].row_mask & rmask;
        const uint c = uint(popcount(mask));
        chunks = (c == 0u) ? 0u : (do_split ? ((c + split_w - 1u) / split_w) : 1u);
    }

    const uint sg_pre = simd_prefix_exclusive_sum(chunks);
    const uint sg_tot = simd_sum(chunks);
    if (lane == 0u) s_sg_sum[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u, acc = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) sg_base += s_sg_sum[s];
        acc += s_sg_sum[s];
    }
    uint out_idx = sg_base + sg_pre;

    if (tid == 0u) {
        device UnionTableHeader* dhdr = (device UnionTableHeader*)dst_union;
        dhdr->u_count  = acc;
        dhdr->num_rows = R;
        dhdr->pad[0]   = 0u;
        dhdr->pad[1]   = 0u;
        const uint gx = max(acc, 1u);
        indirect_args[0] = IndirectGridArgs{gx, p.grid_y_w13, 1u, 0u};
        indirect_args[1] = IndirectGridArgs{gx, p.grid_y_w2,  1u, 0u};
    }

    if (tid < u_in && chunks > 0u) {
        device UnionEntry* dentries = (device UnionEntry*)(dst_union + sizeof(UnionTableHeader));
        UnionEntry base_ent = sentries[tid];
        if (!do_split) {
            base_ent.row_mask = mask;
            if (out_idx < 128u) dentries[out_idx] = base_ent;
        } else {
            uint rem = mask;
            while (rem != 0u) {
                UnionEntry sub = base_ent;
                uint sub_mask = 0u;
                for (uint q = 0u; q < split_w && rem != 0u; ++q) {
                    const uint b = rem & (~rem + 1u);
                    sub_mask |= b;
                    rem ^= b;
                }
                sub.row_mask = sub_mask;
                if (out_idx < 128u) dentries[out_idx] = sub;
                ++out_idx;
            }
        }
    }
}

// 1b. On-Device 32-Row Union Builder (`ink_moe_build_union32`, 1 TG of 128 threads, R = 1..32):
//     Emits up to 256 `UnionEntry32` entries (40 B each, `<= 10,256 B`) + 32 B `IndirectGridArgs`.
//     Supports intra-row duplicate/invalid IDs and optional `max_w` splitting via `p.pad[0]` (0 = auto).
kernel void ink_moe_build_union32(device const int*          expert_ids    [[buffer(0)]],
                                  device uchar*              union_buf     [[buffer(1)]],
                                  device IndirectGridArgs*   indirect_args [[buffer(2)]],
                                  constant MoeBuildUnionParams& p          [[buffer(3)]],
                                  uint tid  [[thread_index_in_threadgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_sg_sum[4];

    const uint R = min(p.num_rows, 32u);
    const uint E = min(p.num_experts, 128u);
    const uint K = p.topk;

    uint max_dup_in_row = 0u;
    if (tid < E) {
        for (uint r = 0u; r < R; ++r) {
            uint dup = 0u;
            for (uint k = 0u; k < K; ++k) {
                if (expert_ids[r * K + k] == int(tid)) ++dup;
            }
            max_dup_in_row = max(max_dup_in_row, dup);
        }
    }
    const uint raw_sg_tot = simd_sum(max_dup_in_row);
    if (lane == 0u) s_sg_sum[sg] = raw_sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint u_raw  = s_sg_sum[0] + s_sg_sum[1] + s_sg_sum[2] + s_sg_sum[3];
    const uint auto_w = (R >= 5u && u_raw <= 20u) ? 4u : ((R >= 9u && u_raw <= 44u) ? 8u : 32u);
    const uint max_w  = (p.pad[0] != 0u) ? p.pad[0] : auto_w;

    uint total_chunks = 0u;
    if (tid < E) {
        if (max_w >= 32u) {
            total_chunks = max_dup_in_row;
        } else {
            for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
                uint cnt_occ = 0u;
                for (uint r = 0u; r < R; ++r) {
                    uint seen = 0u;
                    for (uint k = 0u; k < K; ++k) {
                        if (expert_ids[r * K + k] == int(tid)) {
                            if (seen == occ) { ++cnt_occ; break; }
                            ++seen;
                        }
                    }
                }
                total_chunks += (cnt_occ + max_w - 1u) / max_w;
            }
        }
    }

    const uint sg_pre = simd_prefix_exclusive_sum(total_chunks);
    const uint sg_tot = simd_sum(total_chunks);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) s_sg_sum[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u, acc = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) sg_base += s_sg_sum[s];
        acc += s_sg_sum[s];
    }
    uint out_idx = sg_base + sg_pre;

    if (tid == 0u) {
        device UnionTableHeader* hdr = (device UnionTableHeader*)union_buf;
        const uint u_cap = min(acc, 256u);
        hdr->u_count  = u_cap;
        hdr->num_rows = R;
        hdr->pad[0]   = 0u;
        hdr->pad[1]   = 0u;

        const uint gx = max(u_cap, 1u);
        indirect_args[0] = IndirectGridArgs{gx, p.grid_y_w13, 1u, 0u};
        indirect_args[1] = IndirectGridArgs{gx, p.grid_y_w2,  1u, 0u};
    }

    if (tid < E && total_chunks > 0u) {
        device UnionEntry32* entries = (device UnionEntry32*)(union_buf + sizeof(UnionTableHeader));
        for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
            UnionEntry32 full_ent;
            full_ent.expert_id = tid;
            full_ent.row_mask  = 0u;
            for (uint i = 0u; i < 32u; ++i) full_ent.slot_for_row[i] = 0xFFu;

            for (uint r = 0u; r < R; ++r) {
                uint seen = 0u;
                for (uint k = 0u; k < K; ++k) {
                    if (expert_ids[r * K + k] == int(tid)) {
                        if (seen == occ) {
                            full_ent.row_mask |= (1u << r);
                            full_ent.slot_for_row[r] = uchar(k);
                            break;
                        }
                        ++seen;
                    }
                }
            }
            if (max_w >= 32u) {
                if (out_idx < 256u) entries[out_idx] = full_ent;
                ++out_idx;
            } else {
                uint rem = full_ent.row_mask;
                while (rem != 0u) {
                    UnionEntry32 sub = full_ent;
                    uint sub_mask = 0u;
                    for (uint q = 0u; q < max_w && rem != 0u; ++q) {
                        const uint b = rem & (~rem + 1u);
                        sub_mask |= b;
                        rem ^= b;
                    }
                    sub.row_mask = sub_mask;
                    if (out_idx < 256u) {
                        entries[out_idx] = sub;
                    }
                    ++out_idx;
                }
            }
        }
    }
}

// 1c. On-Device 64-Row Union Builder (`ink_moe_build_union64`, 1 TG of 128 threads, R = 1..64):
//     Emits up to 512 `UnionEntry64` entries (80 B each, `<= 40,976 B`) + 32 B `IndirectGridArgs`.
//     Zero truncation mathematically guaranteed for `R <= 64, K <= 8` even with 8x intra-row duplicates!
struct UnionEntry64 {
    uint  expert_id;
    uint  pad;
    uint  row_mask_lo;
    uint  row_mask_hi;
    uchar slot_for_row[64];
}; // exact 80 bytes (16-byte aligned)

kernel void ink_moe_build_union64(device const int*             expert_ids    [[buffer(0)]],
                                  device uchar*                 union_buf     [[buffer(1)]],
                                  device IndirectGridArgs*      indirect_args [[buffer(2)]],
                                  constant MoeBuildUnionParams& p             [[buffer(3)]],
                                  uint tid  [[thread_index_in_threadgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_sg_sum[4];

    const uint R = min(p.num_rows, 64u);
    const uint E = min(p.num_experts, 128u);
    const uint K = p.topk;

    uint max_dup_in_row = 0u;
    if (tid < E) {
        for (uint r = 0u; r < R; ++r) {
            uint dup = 0u;
            for (uint k = 0u; k < K; ++k) {
                if (expert_ids[r * K + k] == int(tid)) ++dup;
            }
            max_dup_in_row = max(max_dup_in_row, dup);
        }
    }
    const uint raw_sg_tot = simd_sum(max_dup_in_row);
    if (lane == 0u) s_sg_sum[sg] = raw_sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint u_raw  = s_sg_sum[0] + s_sg_sum[1] + s_sg_sum[2] + s_sg_sum[3];
    const uint auto_w = (R >= 5u && u_raw <= 20u) ? 4u : ((R >= 9u && u_raw <= 44u) ? 8u : 64u);
    const uint max_w  = (p.pad[0] != 0u) ? p.pad[0] : auto_w;

    uint total_chunks = 0u;
    if (tid < E) {
        if (max_w >= 64u) {
            total_chunks = max_dup_in_row;
        } else {
            for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
                uint cnt_occ = 0u;
                for (uint r = 0u; r < R; ++r) {
                    uint seen = 0u;
                    for (uint k = 0u; k < K; ++k) {
                        if (expert_ids[r * K + k] == int(tid)) {
                            if (seen == occ) { ++cnt_occ; break; }
                            ++seen;
                        }
                    }
                }
                total_chunks += (cnt_occ + max_w - 1u) / max_w;
            }
        }
    }

    const uint sg_pre = simd_prefix_exclusive_sum(total_chunks);
    const uint sg_tot = simd_sum(total_chunks);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) s_sg_sum[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u, acc = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) sg_base += s_sg_sum[s];
        acc += s_sg_sum[s];
    }
    uint out_idx = sg_base + sg_pre;

    if (tid == 0u) {
        device UnionTableHeader* hdr = (device UnionTableHeader*)union_buf;
        const uint u_cap = min(acc, 512u);
        hdr->u_count  = u_cap;
        hdr->num_rows = R;
        hdr->pad[0]   = 0u;
        hdr->pad[1]   = 0u;

        const uint gx = max(u_cap, 1u);
        indirect_args[0] = IndirectGridArgs{gx, p.grid_y_w13, 1u, 0u};
        indirect_args[1] = IndirectGridArgs{gx, p.grid_y_w2,  1u, 0u};
    }

    if (tid < E && total_chunks > 0u) {
        device UnionEntry64* entries = (device UnionEntry64*)(union_buf + sizeof(UnionTableHeader));
        for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
            UnionEntry64 full_ent;
            full_ent.expert_id   = tid;
            full_ent.pad         = 0u;
            full_ent.row_mask_lo = 0u;
            full_ent.row_mask_hi = 0u;
            for (uint i = 0u; i < 64u; ++i) full_ent.slot_for_row[i] = 0xFFu;

            for (uint r = 0u; r < R; ++r) {
                uint seen = 0u;
                for (uint k = 0u; k < K; ++k) {
                    if (expert_ids[r * K + k] == int(tid)) {
                        if (seen == occ) {
                            if (r < 32u) full_ent.row_mask_lo |= (1u << r);
                            else         full_ent.row_mask_hi |= (1u << (r - 32u));
                            full_ent.slot_for_row[r] = uchar(k);
                            break;
                        }
                        ++seen;
                    }
                }
            }
            if (max_w >= 64u) {
                if (out_idx < 512u) entries[out_idx] = full_ent;
                ++out_idx;
            } else {
                uint rem_lo = full_ent.row_mask_lo;
                uint rem_hi = full_ent.row_mask_hi;
                while ((rem_lo | rem_hi) != 0u) {
                    UnionEntry64 sub = full_ent;
                    uint sub_lo = 0u, sub_hi = 0u;
                    for (uint q = 0u; q < max_w && ((rem_lo | rem_hi) != 0u); ++q) {
                        if (rem_lo != 0u) {
                            const uint b = rem_lo & (~rem_lo + 1u);
                            sub_lo |= b;
                            rem_lo ^= b;
                        } else {
                            const uint b = rem_hi & (~rem_hi + 1u);
                            sub_hi |= b;
                            rem_hi ^= b;
                        }
                    }
                    sub.row_mask_lo = sub_lo;
                    sub.row_mask_hi = sub_hi;
                    if (out_idx < 512u) entries[out_idx] = sub;
                    ++out_idx;
                }
            }
        }
    }
}

// ============================================================================
// 2. Grouped Prefill Pair Sorter + Inverse Perm + O(1) Tile Map + Indirect Grid (`ink_moe_group_pairs`)
// ============================================================================
kernel void ink_moe_group_pairs(device const int*        expert_ids [[buffer(0)]],
                                device int*              pairs      [[buffer(1)]],
                                device int*              off        [[buffer(2)]],
                                device int*              tiles      [[buffer(3)]],
                                device uint2*            tile_map   [[buffer(4)]],
                                device IndirectGridArgs* ind_args   [[buffer(5)]],
                                device int*              inv_perm   [[buffer(6)]],
                                constant MoeGroupParams& p          [[buffer(7)]],
                                uint tid  [[thread_index_in_threadgroup]],
                                uint nt   [[threads_per_threadgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint sg_cnt[8][128];
    threadgroup uint        sg_off[8][128];
    threadgroup uint        s_sg_o[4];
    threadgroup uint        s_sg_t[4];

    const uint E    = min(p.num_experts, 128u);
    const uint P    = p.num_rows * p.topk;
    const uint TM   = p.tile_m;
    const uint n_sg = min(max(nt >> 5, 1u), 8u);

    for (uint idx = tid; idx < n_sg * 128u; idx += nt) {
        atomic_store_explicit(&sg_cnt[idx >> 7][idx & 127u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Contiguous per-simdgroup slices [i_start, i_end): histogram counts are commutative (deterministic),
    // and wave-ordered scatter below preserves strictly-increasing pair index `i` per expert (bit-exact!).
    const uint i_start = (sg < n_sg) ? uint((ulong(sg) * P) / n_sg) : P;
    const uint i_end   = (sg < n_sg) ? uint((ulong(sg + 1u) * P) / n_sg) : P;
    for (uint i = i_start + lane; i < i_end; i += 32u) {
        const int id = expert_ids[i];
        if (id >= 0 && uint(id) < E) {
            atomic_fetch_add_explicit(&sg_cnt[sg][uint(id)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = 0u, nt_e = 0u, pre_o = 0u, pre_t = 0u;
    uint sg_pre[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (tid < 128u) {
        if (tid < E) {
            uint run = 0u;
            for (uint s = 0u; s < n_sg; ++s) {
                sg_pre[s] = run;
                run += atomic_load_explicit(&sg_cnt[s][tid], memory_order_relaxed);
            }
            c = run;
        }
        nt_e  = (c + TM - 1u) / TM;
        pre_o = simd_prefix_exclusive_sum(c);
        const uint tot_o = simd_sum(c);
        pre_t = simd_prefix_exclusive_sum(nt_e);
        const uint tot_t = simd_sum(nt_e);
        if (lane == 0u) {
            s_sg_o[sg] = tot_o;
            s_sg_t[sg] = tot_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        uint base_o = 0u, all_o = 0u, base_t = 0u, all_t = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
            if (s < sg) { base_o += s_sg_o[s]; base_t += s_sg_t[s]; }
            all_o += s_sg_o[s];
            all_t += s_sg_t[s];
        }
        const uint o_e = base_o + pre_o;
        const uint t_e = base_t + pre_t;
        if (tid < E) {
            off[tid]   = int(o_e);
            tiles[tid] = int(t_e);
            for (uint s = 0u; s < n_sg; ++s) {
                sg_off[s][tid] = o_e + sg_pre[s];
            }
            for (uint lt = 0u; lt < nt_e; ++lt) {
                const uint ti = t_e + lt;
                if (ti < p.max_tiles) {
                    const uint s0_lt   = o_e + lt * TM;
                    const uint rows_lt = min(TM, (o_e + c) - s0_lt);
                    tile_map[ti] = uint2(tid | (rows_lt << 16), s0_lt);
                }
            }
        }
        if (tid == 0u) {
            off[E]   = int(all_o);
            tiles[E] = int(all_t);
            const uint gy = max(all_t, 1u);
            if (p.gx_swizzle > 0u) {
                const uint gx = p.gx_swizzle;
                const uint tg_groups = (gy + gx - 1u) / gx;
                ind_args[0] = IndirectGridArgs{gx, tg_groups * p.grid_x_gu, 1u, 0u};
                ind_args[1] = IndirectGridArgs{gx, tg_groups * p.grid_x_dn, 1u, 0u};
            } else {
                ind_args[0] = IndirectGridArgs{p.grid_x_gu, gy, 1u, 0u};
                ind_args[1] = IndirectGridArgs{p.grid_x_dn, gy, 1u, 0u};
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < n_sg) {
        for (uint base = i_start; base < i_end; base += 32u) {
            const uint i      = base + lane;
            const int  id_raw = (i < i_end) ? expert_ids[i] : -1;
            const int  id     = (id_raw >= 0 && uint(id_raw) < E) ? id_raw : -1;
            uint my_rank = 0u, tot = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 32u; ++j) {
                const int  other = simd_shuffle(id, j);
                const bool eq    = (id >= 0) && (other == id);
                my_rank += uint(eq && (j < lane));
                tot     += uint(eq);
            }
            const uint dst_base = (id >= 0) ? sg_off[sg][uint(id)] : 0u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (id >= 0) {
                const uint dst = dst_base + my_rank;
                pairs[dst]  = int(i);
                inv_perm[i] = int(dst);
                if (my_rank + 1u == tot) {
                    sg_off[sg][uint(id)] = dst_base + tot;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 3. Zero-Spill NVFP4 32-Element Chunk Load & Bit-Exact Dot Helpers
// ============================================================================
inline uint4 nv_load_w16(device const uchar* wp, bool w_aligned16) {
    if (w_aligned16) {
        return *(device const uint4*)wp;
    }
    const uint2 a = uint2(*(device const packed_uint2*)wp);
    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
    return uint4(a.x, a.y, b.x, b.y);
}

inline void nv_load_x32_u4(device const ushort* xr, uint c, bool aligned16,
                           thread uint4& x0, thread uint4& x1, thread uint4& x2, thread uint4& x3) {
    device const ushort* p = xr + c * 32u;
    if (aligned16) {
        device const uint4* q = (device const uint4*)p;
        x0 = q[0];
        x1 = q[1];
        x2 = q[2];
        x3 = q[3];
    } else {
        x0 = bf_load8(p +  0u, false);
        x1 = bf_load8(p +  8u, false);
        x2 = bf_load8(p + 16u, false);
        x3 = bf_load8(p + 24u, false);
    }
}

inline uint2 nv_load_w8(device const uchar* wp, bool w_aligned8) {
    return w_aligned8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
}

// Shift-free 8-nibble E2M1 unpack + 4-way parallel `float4` FMA (16 weight floats -> max occupancy, 0-bit-diff R=1..16!).
inline void nv_unpack8_f4(uint v, thread float4& w0, thread float4& w1) {
    const float2 c0 = float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12)));
    const float2 c1 = float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8)));
    const float2 c2 = float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4)));
    const float2 c3 = float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)));
    w0 = float4(c0.x, c1.x, c2.x, c3.x);
    w1 = float4(c0.y, c1.y, c2.y, c3.y);
}

inline void bf_unpack8_f4(uint4 xq, thread float4& a0, thread float4& a1) {
    const float2 p0 = float2(as_type<bfloat2>(xq.x));
    const float2 p1 = float2(as_type<bfloat2>(xq.y));
    const float2 p2 = float2(as_type<bfloat2>(xq.z));
    const float2 p3 = float2(as_type<bfloat2>(xq.w));
    a0 = float4(p0.x, p0.y, p1.x, p1.y);
    a1 = float4(p2.x, p2.y, p3.x, p3.y);
}

inline float nv_dot16_decoded(float4 w0, float4 w1, float4 w2, float4 w3, float sc,
                              float4 xa0, float4 xa1, float4 xb0, float4 xb1, float acc) {
    float4 p = w0 * xa0;
    p = fma(w1, xa1, p);
    p = fma(w2, xb0, p);
    p = fma(w3, xb1, p);
    return fma((p.x + p.y) + (p.z + p.w), sc, acc);
}

inline float nv_dot16_xptr(float4 w0, float4 w1, float4 w2, float4 w3, float sc,
                           device const ushort* xp, bool x_a16, float acc) {
    float4 xa0, xa1;
    bf_unpack8_f4(bf_load8(xp,      x_a16), xa0, xa1);
    float4 p = w0 * xa0;
    p = fma(w1, xa1, p);
    bf_unpack8_f4(bf_load8(xp + 8u, x_a16), xa0, xa1);
    p = fma(w2, xa0, p);
    p = fma(w3, xa1, p);
    return fma((p.x + p.y) + (p.z + p.w), sc, acc);
}

inline float nv_dot16_u2(uint2 wv, float sc, uint4 x0, uint4 x1, float acc) {
    float4 w0, w1, w2, w3, xa0, xa1;
    nv_unpack8_f4(wv.x, w0, w1); nv_unpack8_f4(wv.y, w2, w3);
    bf_unpack8_f4(x0, xa0, xa1);
    float4 p = w0 * xa0;
    p = fma(w1, xa1, p);
    bf_unpack8_f4(x1, xa0, xa1);
    p = fma(w2, xa0, p);
    p = fma(w3, xa1, p);
    return fma((p.x + p.y) + (p.z + p.w), sc, acc);
}

// ============================================================================
// 4. Single-Wave 100%-Occupancy (`32/32` SGs/core!) `LG = 8` `128B uint4` NVFP4 MoE (`R = 1..16`, `0` Bit Diffs!)
//    - `LG = 8` lanes/row * `16 B` `uint4` = `128 B` full M5 Max cacheline per subgroup (`9` exact steps on `H=2304`!)
//    - `nv_moe_w13_situ_r1`: `grid = (8, 36, 1) = 288` TGs <= `320` Wave-0 capacity (`s_x[256] = 4.0 KiB -> 8 TGs/core * 4 SGs = 32/32 SGs/core!`), `NR = 2`!
//    - `nv_moe_w2_r1`:       `grid = (8, 72, 1) = 576` TGs (`1.80` waves, `s_mid[144] = 2.25 KiB -> 8 TGs/core * 4 SGs = 32/32 SGs/core!`), `NR = 2` (`<= 42` VGPRs)!
//    - `nv_moe_w13_situ_union*` & `nv_moe_w2_union*`: `tg = 128`, `NR = 1` (`16` rows/cols per TG -> exact `72` / `144` ABI!),
//      `s_buf[256] = 4.0 KiB` (`32/32` SGs/core!) + `FULL_ROW` 0-K-barrier fast path on `win_cnt == 1` + single-pass `Q <= 8`!
// ============================================================================
constant constexpr uint NV_LG8 = 8u;

inline ushort nv_load_s2(device const uchar* p, bool s_even) {
    return s_even ? *(device const ushort*)p : ushort(uint(p[0]) | (uint(p[1]) << 8));
}

inline float nv_reduce8(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}

inline int nv_moe_tree_step_prev(constant const uint* tp, int cur) {
    if (cur < 0) return cur - 1;
    const int p = int(char((tp[uint(cur) >> 2u] >> ((uint(cur) & 3u) * 8u)) & 0xFFu));
    return (p < 0) ? -1 : p;
}

// Shared TAIL=1 helper: causal K=4 static mlp_sconv (FP32 sum * 5^-0.5 -> single BF16 round!) + exact residual update.
inline void ink_apply_moe_tail_channel(uint R, uint H, uint pos0, uint Rr, uint num_blocks,
                                       bool is_block_first, bool has_tree_conv,
                                       constant const uint* tree_parent, uint c,
                                       thread const ushort* moe_col,
                                       device const ushort* sconv_w,
                                       device ushort*       conv_ring,
                                       device const ushort* attn_out,
                                       device ushort*       blocks,
                                       device ushort*       partial) {
    float pre_ring[3];
    for (uint l = 1u; l <= 3u; ++l) {
        const int q = int(pos0) - int(l);
        pre_ring[l - 1u] = (q >= 0) ? bf2f(conv_ring[(uint(q) % Rr) * H + c]) : 0.0f;
    }

    const float tap0 = bf2f(sconv_w[0u * H + c]);
    const float tap1 = bf2f(sconv_w[1u * H + c]);
    const float tap2 = bf2f(sconv_w[2u * H + c]);
    const float tap3 = bf2f(sconv_w[3u * H + c]);
    const float inv_sqrt5 = precise::rsqrt(5.0f);

    for (uint r = 0u; r < R; ++r) {
        const float x0 = bf2f(moe_col[r]);
        float x1, x2, x3;
        if (has_tree_conv) {
            const int p1 = nv_moe_tree_step_prev(tree_parent, int(r));
            const int p2 = nv_moe_tree_step_prev(tree_parent, p1);
            const int p3 = nv_moe_tree_step_prev(tree_parent, p2);
            x1 = (p1 >= 0) ? bf2f(moe_col[uint(p1)]) : pre_ring[uint(-1 - p1)];
            x2 = (p2 >= 0) ? bf2f(moe_col[uint(p2)]) : pre_ring[uint(-1 - p2)];
            x3 = (p3 >= 0) ? bf2f(moe_col[uint(p3)]) : pre_ring[uint(-1 - p3)];
        } else {
            x1 = (r >= 1u) ? bf2f(moe_col[r - 1u]) : pre_ring[0];
            x2 = (r >= 2u) ? bf2f(moe_col[r - 2u]) : ((r == 1u) ? pre_ring[0] : pre_ring[1]);
            x3 = (r >= 3u) ? bf2f(moe_col[r - 3u]) : ((r == 2u) ? pre_ring[0] : ((r == 1u) ? pre_ring[1] : pre_ring[2]));
        }

        float conv_sum = fma(tap0, x0, x0);
        conv_sum = fma(tap1, x1, conv_sum);
        conv_sum = fma(tap2, x2, conv_sum);
        conv_sum = fma(tap3, x3, conv_sum);
        const ushort mc_bf = f2bf(conv_sum * inv_sqrt5);
        const float  mc_f  = bf2f(mc_bf);

        conv_ring[((pos0 + r) % Rr) * H + c] = moe_col[r];

        const ulong idx = ulong(r) * H + c;
        const float a_f = bf2f(attn_out[idx]);
        const ushort p_old = partial[idx];
        if (is_block_first) {
            blocks[(ulong(num_blocks) * R + r) * H + c] = p_old;
            partial[idx] = f2bf(a_f + mc_f);
        } else {
            partial[idx] = f2bf((bf2f(p_old) + a_f) + mc_f);
        }
    }
}

// `tg = 256` (`8` SGs = `32` `LG=8` subgroups -> `grid = (8, 36, 1) = 288` TGs, `NR = 1`):
//   `s_x[288]` = 4.5 KiB (100% of `H = 2304` cached!) -> 4 TGs/core * 8 SGs = 32/32 SGs/core (100% occupancy!),
//   two-half `x` unpack (`<= 38` VGPRs -> TRUE `32/32` SG hardware residency!), 128B `uint4` full-cacheline loads!
kernel void nv_moe_w13_situ_r1(device const ushort*   x          [[buffer(0)]],
                               device const int*      expert_ids [[buffer(1)]],
                               device const float*    expert_wts [[buffer(2)]],
                               device const uchar*    w13        [[buffer(3)]],
                               device const uchar*    s13        [[buffer(4)]],
                               device const float*    amax13     [[buffer(5)]],
                               device ushort*         mid_out    [[buffer(6)]],
                               constant MoeSimtParams& p         [[buffer(7)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint  tid  [[thread_index_in_threadgroup]],
                               uint  sg   [[simdgroup_index_in_threadgroup]],
                               uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_x[288]; // 4.5 KiB -> 4 TGs/core * 8 SGs = 32/32 SGs/core, 100% of H=2304 cached!

    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid = expert_ids[slot];
    const uint H   = p.hidden_size;
    const uint I   = p.inter_size;
    const uint g   = sg * 4u + (lane >> 3); // 0..31
    const uint li  = lane & 7u;             // 0..7
    const uint r   = tg.y * 32u + g;

    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (li == 0u && r < I) mid_out[ulong(slot) * I + r] = 0u;
        return;
    }

    const bool x_a16     = (p.flags & 4u) != 0u;
    const bool amax_pair = (p.flags & 16u) != 0u;
    if (H <= 2304u) {
        const uint k8 = H >> 3;
        for (uint i = tid; i < k8; i += 256u) {
            s_x[i] = bf_load8(x + i * 8u, x_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r >= I) return;
    const uint  e      = uint(eid);
    const uint  nc32   = H >> 5;
    const uint  nb16   = H >> 4;
    const ulong roww   = ulong(nb16) * 8ul;
    const bool  w_a16  = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const ulong rg     = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;

    float ag = 0.0f, au = 0.0f;
    for (uint c = li; c < nc32; c += NV_LG8) {
        const uint   bo  = c * 16u;
        const uint   so  = c * 2u;
        const uint4  wg4 = nv_load_w16(wg + bo, w_a16);
        const uint4  wu4 = nv_load_w16(wu + bo, w_a16);
        const ushort sg2 = nv_load_s2(sgp + so, s_even);
        const ushort su2 = nv_load_s2(sup + so, s_even);

        float4 xa0, xa1, xb0, xb1, w0, w1, w2v, w3v;
        {
            const uint4 x0 = (H <= 2304u) ? s_x[4u * c + 0u] : bf_load8(x + (4u * c + 0u) * 8u, x_a16);
            const uint4 x1 = (H <= 2304u) ? s_x[4u * c + 1u] : bf_load8(x + (4u * c + 1u) * 8u, x_a16);
            bf_unpack8_f4(x0, xa0, xa1);
            bf_unpack8_f4(x1, xb0, xb1);
            nv_unpack8_f4(wg4.x, w0, w1); nv_unpack8_f4(wg4.y, w2v, w3v);
            ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 & 0xFFu), xa0, xa1, xb0, xb1, ag);
            nv_unpack8_f4(wu4.x, w0, w1); nv_unpack8_f4(wu4.y, w2v, w3v);
            au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 & 0xFFu), xa0, xa1, xb0, xb1, au);
        }
        {
            const uint4 x2 = (H <= 2304u) ? s_x[4u * c + 2u] : bf_load8(x + (4u * c + 2u) * 8u, x_a16);
            const uint4 x3 = (H <= 2304u) ? s_x[4u * c + 3u] : bf_load8(x + (4u * c + 3u) * 8u, x_a16);
            bf_unpack8_f4(x2, xa0, xa1);
            bf_unpack8_f4(x3, xb0, xb1);
            nv_unpack8_f4(wg4.z, w0, w1); nv_unpack8_f4(wg4.w, w2v, w3v);
            ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 >> 8), xa0, xa1, xb0, xb1, ag);
            nv_unpack8_f4(wu4.z, w0, w1); nv_unpack8_f4(wu4.w, w2v, w3v);
            au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 >> 8), xa0, xa1, xb0, xb1, au);
        }
    }

    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint4 x0 = bf_load8(x + u * 16u,      x_a16);
        const uint4 x1 = bf_load8(x + u * 16u + 8u, x_a16);
        ag = nv_dot16_u2(nv_load_w8(wg + u * 8u, false), nv_e4m3_scale_folded(sgp[u]), x0, x1, ag);
        au = nv_dot16_u2(nv_load_w8(wu + u * 8u, false), nv_e4m3_scale_folded(sup[u]), x0, x1, au);
    }

    ag = nv_reduce8(ag);
    au = nv_reduce8(au);

    if (li == 0u) {
        const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
        const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
        mid_out[ulong(slot) * I + r] = ink_situ_bf16(ag * gs_g, au * gs_u, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

// 100%-Occupancy (`grid = (8, 72, 1) = 576` TGs = `1.80` waves) `LG = 8, NR = 2` `w2`:
//   `s_mid[144]` = 2.25 KiB -> 8 TGs/core * 4 SGs = 32/32 SGs/core (100% occupancy!), two-half `h` unpack (`<= 42` VGPRs)!
kernel void nv_moe_w2_r1(device const ushort*            mid_in     [[buffer(0)]],
                         device const int*               expert_ids [[buffer(1)]],
                         device const uchar*             w2         [[buffer(2)]],
                         device const uchar*             s2         [[buffer(3)]],
                         device const float*             amax2      [[buffer(4)]],
                         coherent(device) device ushort* y_pair     [[buffer(5)]],
                         device atomic_uint*             tile_ctr   [[buffer(6)]],
                         device ushort*                  out_moe    [[buffer(7)]],
                         device const ushort*            sconv_w    [[buffer(8)]],
                         device ushort*                  conv_ring  [[buffer(9)]],
                         device const ushort*            attn_out   [[buffer(10)]],
                         device ushort*                  blocks     [[buffer(11)]],
                         device ushort*                  partial    [[buffer(12)]],
                         constant MoeSimtParams&         p          [[buffer(13)]],
                         uint2 tg   [[threadgroup_position_in_grid]],
                         uint  tid  [[thread_index_in_threadgroup]],
                         uint  sg   [[simdgroup_index_in_threadgroup]],
                         uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_mid[144]; // 2.25 KiB -> 8 TGs/core * 4 SGs = 32/32 SGs/core!
    threadgroup uint  s_last;

    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid = expert_ids[slot];
    const uint H   = p.hidden_size;
    const uint I   = p.inter_size;
    const uint g   = sg * 4u + (lane >> 3); // 0..15
    const uint li  = lane & 7u;             // 0..7
    const uint n0  = tg.y * 32u + g * 2u;
    const uint n1  = n0 + 1u;

    if (eid >= 0 && uint(eid) < p.num_experts) {
        const bool m_a16 = (p.flags & 4u) != 0u;
        device const ushort* mr = mid_in + ulong(slot) * I;
        if (I <= 1152u) {
            const uint i8 = I >> 3;
            for (uint i = tid; i < i8; i += 128u) {
                s_mid[i] = bf_load8(mr + i * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < H) {
            const bool  has1   = (n1 < H);
            const uint  e      = uint(eid);
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn0    = ulong(e) * H + n0;
            device const uchar* wr0 = w2 + rn0 * roww;
            device const uchar* sr0 = s2 + rn0 * nb16;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint   bo   = c * 16u;
                const uint   so   = c * 2u;
                const uint4  w4_0 = nv_load_w16(wr0 + bo, w_a16);
                const ushort s2_0 = nv_load_s2(sr0 + so, s_even);
                const uint4  w4_1 = has1 ? nv_load_w16(wr0 + roww + bo, w_a16) : uint4(0u);
                const ushort s2_1 = has1 ? nv_load_s2(sr0 + nb16 + so, s_even) : 0u;

                float4 ha0, ha1, hb0, hb1, w0, w1, w2v, w3v;
                {
                    const uint4 h0 = (I <= 1152u) ? s_mid[4u * c + 0u] : bf_load8(mr + (4u * c + 0u) * 8u, m_a16);
                    const uint4 h1 = (I <= 1152u) ? s_mid[4u * c + 1u] : bf_load8(mr + (4u * c + 1u) * 8u, m_a16);
                    bf_unpack8_f4(h0, ha0, ha1);
                    bf_unpack8_f4(h1, hb0, hb1);
                    nv_unpack8_f4(w4_0.x, w0, w1); nv_unpack8_f4(w4_0.y, w2v, w3v);
                    acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_0 & 0xFFu), ha0, ha1, hb0, hb1, acc0);
                    if (has1) {
                        nv_unpack8_f4(w4_1.x, w0, w1); nv_unpack8_f4(w4_1.y, w2v, w3v);
                        acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_1 & 0xFFu), ha0, ha1, hb0, hb1, acc1);
                    }
                }
                {
                    const uint4 h2 = (I <= 1152u) ? s_mid[4u * c + 2u] : bf_load8(mr + (4u * c + 2u) * 8u, m_a16);
                    const uint4 h3 = (I <= 1152u) ? s_mid[4u * c + 3u] : bf_load8(mr + (4u * c + 3u) * 8u, m_a16);
                    bf_unpack8_f4(h2, ha0, ha1);
                    bf_unpack8_f4(h3, hb0, hb1);
                    nv_unpack8_f4(w4_0.z, w0, w1); nv_unpack8_f4(w4_0.w, w2v, w3v);
                    acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_0 >> 8), ha0, ha1, hb0, hb1, acc0);
                    if (has1) {
                        nv_unpack8_f4(w4_1.z, w0, w1); nv_unpack8_f4(w4_1.w, w2v, w3v);
                        acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_1 >> 8), ha0, ha1, hb0, hb1, acc1);
                    }
                }
            }

            if (((I & 16u) != 0u) && (li == 0u)) {
                const uint u = nc32 * 2u;
                const uint4 h0 = bf_load8(mr + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mr + u * 16u + 8u, m_a16);
                acc0 = nv_dot16_u2(nv_load_w8(wr0 + u * 8u, false), nv_e4m3_scale_folded(sr0[u]), h0, h1, acc0);
                if (has1) {
                    acc1 = nv_dot16_u2(nv_load_w8(wr0 + roww + u * 8u, false), nv_e4m3_scale_folded(sr0[nb16 + u]), h0, h1, acc1);
                }
            }

            acc0 = nv_reduce8(acc0);
            acc1 = nv_reduce8(acc1);

            if (li == 0u) {
                const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
                y_pair[ulong(slot) * H + n0] = f2bf(acc0 * gs2);
                if (has1) y_pair[ulong(slot) * H + n1] = f2bf(acc1 * gs2);
            }
        }
    } else if (li == 0u) {
        if (n0 < H) y_pair[ulong(slot) * H + n0] = 0u;
        if (n1 < H) y_pair[ulong(slot) * H + n1] = 0u;
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, p.topk, tid, &s_last)) return;
    const uint c = tg.y * 32u + tid;
    if (tid < 32u && c < H) {
        float sum_c = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            const int id = expert_ids[k];
            if (id < 0 || uint(id) >= p.num_experts) continue;
            sum_c += bf2f(y_pair[ulong(k) * H + c]);
        }
        const ushort m_bf = f2bf(sum_c);
        if ((p.flags & 1u) == 0u) {
            out_moe[c] = m_bf;
        } else {
            ushort moe_col[1] = {m_bf};
            ink_apply_moe_tail_channel(1u, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, false, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

// ============================================================================
// 4a-opt. v0.8.0 Goldmine 4: Zero-TG-SRAM + 1-Step Weight-Prefetched R=1 Decode (0-bit-diff!)
//         - Drops `s_x[288]` / `s_mid[144]` staging barriers (4.5 / 2.25 KiB fit 100% in L1!)
//         - Software-pipelines next `uint4` weight + `ushort` scale loads across `nv_dot16_decoded`!
// ============================================================================
template <uint NSG>
inline void nv_moe_w13_situ_r1_ztg_impl(device const ushort*   x,
                                        device const int*      expert_ids,
                                        device const float*    expert_wts,
                                        device const uchar*    w13,
                                        device const uchar*    s13,
                                        device const float*    amax13,
                                        device ushort*         mid_out,
                                        constant MoeSimtParams& p,
                                        uint2 tg, uint sg, uint lane) {
    constexpr uint ROWS_PER_TG = NSG * 4u; // 32 (NSG=8) or 16 (NSG=4)
    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid = expert_ids[slot];
    const uint H   = p.hidden_size;
    const uint I   = p.inter_size;
    const uint g   = sg * 4u + (lane >> 3);
    const uint li  = lane & 7u;
    const uint r   = tg.y * ROWS_PER_TG + g;

    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (li == 0u && r < I) mid_out[ulong(slot) * I + r] = 0u;
        return;
    }
    if (r >= I) return;

    const bool  x_a16     = (p.flags & 4u) != 0u;
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const uint  e         = uint(eid);
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const ulong rg        = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;

    float ag = 0.0f, au = 0.0f;
    if (li < nc32) {
        uint4  wg4 = nv_load_w16(wg + li * 16u, w_a16);
        uint4  wu4 = nv_load_w16(wu + li * 16u, w_a16);
        ushort sg2 = nv_load_s2(sgp + li * 2u, s_even);
        ushort su2 = nv_load_s2(sup + li * 2u, s_even);
        for (uint c = li; c < nc32; c += NV_LG8) {
            const uint cn = c + NV_LG8;
            uint4  wg4_n = uint4(0u), wu4_n = uint4(0u);
            ushort sg2_n = 0u,        su2_n = 0u;
            if (cn < nc32) {
                wg4_n = nv_load_w16(wg + cn * 16u, w_a16);
                wu4_n = nv_load_w16(wu + cn * 16u, w_a16);
                sg2_n = nv_load_s2(sgp + cn * 2u, s_even);
                su2_n = nv_load_s2(sup + cn * 2u, s_even);
            }
            float4 xa0, xa1, xb0, xb1, w0, w1, w2v, w3v;
            {
                const uint4 x0 = bf_load8(x + (4u * c + 0u) * 8u, x_a16);
                const uint4 x1 = bf_load8(x + (4u * c + 1u) * 8u, x_a16);
                bf_unpack8_f4(x0, xa0, xa1);
                bf_unpack8_f4(x1, xb0, xb1);
                nv_unpack8_f4(wg4.x, w0, w1); nv_unpack8_f4(wg4.y, w2v, w3v);
                ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 & 0xFFu), xa0, xa1, xb0, xb1, ag);
                nv_unpack8_f4(wu4.x, w0, w1); nv_unpack8_f4(wu4.y, w2v, w3v);
                au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 & 0xFFu), xa0, xa1, xb0, xb1, au);
            }
            {
                const uint4 x2 = bf_load8(x + (4u * c + 2u) * 8u, x_a16);
                const uint4 x3 = bf_load8(x + (4u * c + 3u) * 8u, x_a16);
                bf_unpack8_f4(x2, xa0, xa1);
                bf_unpack8_f4(x3, xb0, xb1);
                nv_unpack8_f4(wg4.z, w0, w1); nv_unpack8_f4(wg4.w, w2v, w3v);
                ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 >> 8), xa0, xa1, xb0, xb1, ag);
                nv_unpack8_f4(wu4.z, w0, w1); nv_unpack8_f4(wu4.w, w2v, w3v);
                au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 >> 8), xa0, xa1, xb0, xb1, au);
            }
            wg4 = wg4_n; wu4 = wu4_n; sg2 = sg2_n; su2 = su2_n;
        }
    }

    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint4 x0 = bf_load8(x + u * 16u,      x_a16);
        const uint4 x1 = bf_load8(x + u * 16u + 8u, x_a16);
        ag = nv_dot16_u2(nv_load_w8(wg + u * 8u, false), nv_e4m3_scale_folded(sgp[u]), x0, x1, ag);
        au = nv_dot16_u2(nv_load_w8(wu + u * 8u, false), nv_e4m3_scale_folded(sup[u]), x0, x1, au);
    }

    ag = nv_reduce8(ag);
    au = nv_reduce8(au);

    if (li == 0u) {
        const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
        const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
        mid_out[ulong(slot) * I + r] = ink_situ_bf16(ag * gs_g, au * gs_u, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

kernel void nv_moe_w13_situ_r1_ztg128(device const ushort*    x          [[buffer(0)]],
                                      device const int*       expert_ids [[buffer(1)]],
                                      device const float*     expert_wts [[buffer(2)]],
                                      device const uchar*     w13        [[buffer(3)]],
                                      device const uchar*     s13        [[buffer(4)]],
                                      device const float*     amax13     [[buffer(5)]],
                                      device ushort*          mid_out    [[buffer(6)]],
                                      constant MoeSimtParams& p          [[buffer(7)]],
                                      uint2 tg   [[threadgroup_position_in_grid]],
                                      uint  sg   [[simdgroup_index_in_threadgroup]],
                                      uint  lane [[thread_index_in_simdgroup]]) {
    nv_moe_w13_situ_r1_ztg_impl<4u>(x, expert_ids, expert_wts, w13, s13, amax13, mid_out, p, tg, sg, lane);
}

kernel void nv_moe_w2_r1_ztg(device const ushort*            mid_in     [[buffer(0)]],
                             device const int*               expert_ids [[buffer(1)]],
                             device const uchar*             w2         [[buffer(2)]],
                             device const uchar*             s2         [[buffer(3)]],
                             device const float*             amax2      [[buffer(4)]],
                             coherent(device) device ushort* y_pair     [[buffer(5)]],
                             device atomic_uint*             tile_ctr   [[buffer(6)]],
                             device ushort*                  out_moe    [[buffer(7)]],
                             device const ushort*            sconv_w    [[buffer(8)]],
                             device ushort*                  conv_ring  [[buffer(9)]],
                             device const ushort*            attn_out   [[buffer(10)]],
                             device ushort*                  blocks     [[buffer(11)]],
                             device ushort*                  partial    [[buffer(12)]],
                             constant MoeSimtParams&         p          [[buffer(13)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint  tid  [[thread_index_in_threadgroup]],
                             uint  sg   [[simdgroup_index_in_threadgroup]],
                             uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_last;

    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid = expert_ids[slot];
    const uint H   = p.hidden_size;
    const uint I   = p.inter_size;
    const uint g   = sg * 4u + (lane >> 3); // 0..15
    const uint li  = lane & 7u;             // 0..7
    const uint n0  = tg.y * 32u + g * 2u;
    const uint n1  = n0 + 1u;

    if (eid >= 0 && uint(eid) < p.num_experts) {
        if (n0 < H) {
            const bool  m_a16  = (p.flags & 4u) != 0u;
            const bool  has1   = (n1 < H);
            const uint  e      = uint(eid);
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn0    = ulong(e) * H + n0;
            device const ushort* mr  = mid_in + ulong(slot) * I;
            device const uchar*  wr0 = w2 + rn0 * roww;
            device const uchar*  sr0 = s2 + rn0 * nb16;

            float acc0 = 0.0f, acc1 = 0.0f;
            if (li < nc32) {
                uint4  w4_0 = nv_load_w16(wr0 + li * 16u, w_a16);
                ushort s2_0 = nv_load_s2(sr0 + li * 2u, s_even);
                uint4  w4_1 = has1 ? nv_load_w16(wr0 + roww + li * 16u, w_a16) : uint4(0u);
                ushort s2_1 = has1 ? nv_load_s2(sr0 + nb16 + li * 2u, s_even) : 0u;
                for (uint c = li; c < nc32; c += NV_LG8) {
                    const uint cn = c + NV_LG8;
                    uint4  w4_0_n = uint4(0u), w4_1_n = uint4(0u);
                    ushort s2_0_n = 0u,        s2_1_n = 0u;
                    if (cn < nc32) {
                        w4_0_n = nv_load_w16(wr0 + cn * 16u, w_a16);
                        s2_0_n = nv_load_s2(sr0 + cn * 2u, s_even);
                        if (has1) {
                            w4_1_n = nv_load_w16(wr0 + roww + cn * 16u, w_a16);
                            s2_1_n = nv_load_s2(sr0 + nb16 + cn * 2u, s_even);
                        }
                    }
                    float4 ha0, ha1, hb0, hb1, w0, w1, w2v, w3v;
                    {
                        const uint4 h0 = bf_load8(mr + (4u * c + 0u) * 8u, m_a16);
                        const uint4 h1 = bf_load8(mr + (4u * c + 1u) * 8u, m_a16);
                        bf_unpack8_f4(h0, ha0, ha1);
                        bf_unpack8_f4(h1, hb0, hb1);
                        nv_unpack8_f4(w4_0.x, w0, w1); nv_unpack8_f4(w4_0.y, w2v, w3v);
                        acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_0 & 0xFFu), ha0, ha1, hb0, hb1, acc0);
                        if (has1) {
                            nv_unpack8_f4(w4_1.x, w0, w1); nv_unpack8_f4(w4_1.y, w2v, w3v);
                            acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_1 & 0xFFu), ha0, ha1, hb0, hb1, acc1);
                        }
                    }
                    {
                        const uint4 h2 = bf_load8(mr + (4u * c + 2u) * 8u, m_a16);
                        const uint4 h3 = bf_load8(mr + (4u * c + 3u) * 8u, m_a16);
                        bf_unpack8_f4(h2, ha0, ha1);
                        bf_unpack8_f4(h3, hb0, hb1);
                        nv_unpack8_f4(w4_0.z, w0, w1); nv_unpack8_f4(w4_0.w, w2v, w3v);
                        acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_0 >> 8), ha0, ha1, hb0, hb1, acc0);
                        if (has1) {
                            nv_unpack8_f4(w4_1.z, w0, w1); nv_unpack8_f4(w4_1.w, w2v, w3v);
                            acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_1 >> 8), ha0, ha1, hb0, hb1, acc1);
                        }
                    }
                    w4_0 = w4_0_n; s2_0 = s2_0_n; w4_1 = w4_1_n; s2_1 = s2_1_n;
                }
            }

            if (((I & 16u) != 0u) && (li == 0u)) {
                const uint u = nc32 * 2u;
                const uint4 h0 = bf_load8(mr + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mr + u * 16u + 8u, m_a16);
                acc0 = nv_dot16_u2(nv_load_w8(wr0 + u * 8u, false), nv_e4m3_scale_folded(sr0[u]), h0, h1, acc0);
                if (has1) {
                    acc1 = nv_dot16_u2(nv_load_w8(wr0 + roww + u * 8u, false), nv_e4m3_scale_folded(sr0[nb16 + u]), h0, h1, acc1);
                }
            }

            acc0 = nv_reduce8(acc0);
            acc1 = nv_reduce8(acc1);

            if (li == 0u) {
                const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
                y_pair[ulong(slot) * H + n0] = f2bf(acc0 * gs2);
                if (has1) y_pair[ulong(slot) * H + n1] = f2bf(acc1 * gs2);
            }
        }
    } else if (li == 0u) {
        if (n0 < H) y_pair[ulong(slot) * H + n0] = 0u;
        if (n1 < H) y_pair[ulong(slot) * H + n1] = 0u;
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, p.topk, tid, &s_last)) return;
    const uint c = tg.y * 32u + tid;
    if (tid < 32u && c < H) {
        float sum_c = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            const int id = expert_ids[k];
            if (id < 0 || uint(id) >= p.num_experts) continue;
            sum_c += bf2f(y_pair[ulong(k) * H + c]);
        }
        const ushort m_bf = f2bf(sum_c);
        if ((p.flags & 1u) == 0u) {
            out_moe[c] = m_bf;
        } else {
            ushort moe_col[1] = {m_bf};
            ink_apply_moe_tail_channel(1u, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, false, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

// ============================================================================
// 4b. Single-Pass (`MAX_W <= 16`!) `LG = 8, NR = 1` Union `w13 + SiTU` & `w2` (`R = 2..16`, `tg = 128`):
//     - `win_cnt == 1`: 0-K-loop-barrier `FULL_ROW` (`s_buf[288]` caches 100% of `H = 2304`)!
//     - `r4` (`s_buf[288] = 4.5 KiB`): `Q=2` `STEP_C=36` (2 tiles!), `Q=4` `STEP_C=18` (4 tiles!)
//     - `r8` (`s_buf[384] = 6.0 KiB`): `Q=2` `STEP_C=36` (2 tiles!), `Q=4` `STEP_C=24` (3 tiles!), `Q=8` `STEP_C=12` (6 tiles!)
//     - `r16` (`s_buf[512] = 8.0 KiB`): adds `Q=16, STEP_C=8` SINGLE-PASS (`1.0x` weight reads on `R = 12..16` DFlash2!)
// ============================================================================
inline uint nv_unpack_m16(ulong pk, int q) { return uint((pk >> (4 * q)) & 0xFul); }
inline uint nv_unpack_p16(uint4 pk, int q) { return (pk[q >> 2] >> (8 * (q & 3))) & 0xFFu; }

template <uint MAX_W>
inline void nv_pop_union_window16(device const UnionEntry& ent, thread uint& m_rem, uint topk,
                                  thread ulong& packed_m, thread uint4& packed_p, thread uint& win_cnt) {
    packed_m = 0ul;
    packed_p = uint4(0u);
    win_cnt  = 0u;
    const uint m0  = uint(ctz(m_rem));
    const uint pr0 = m0 * topk + uint(ent.slot_for_row[m0]);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_W; ++q) {
        uint m  = m0;
        uint pr = pr0;
        if (m_rem != 0u) {
            m = uint(ctz(m_rem));
            m_rem &= (m_rem - 1u);
            pr = m * topk + uint(ent.slot_for_row[m]);
            ++win_cnt;
        }
        packed_m |= ulong(m & 0xFu) << (4u * q);
        packed_p[q >> 2] |= (pr & 0xFFu) << (8u * (q & 3u));
    }
}

template <int Q, uint STEP_C, bool FULL_ROW, bool CLAMPED>
inline void nv_w13_union_lg8(device const ushort* x,
                             device const float*  expert_wts,
                             float gs_g, float gs_u,
                             ulong packed_m, uint4 packed_p, uint win_cnt,
                             device const uchar*  wg,
                             device const uchar*  wu,
                             device const uchar*  sgp,
                             device const uchar*  sup,
                             device ushort*       mid_out,
                             threadgroup uint4*   s_buf,
                             uint H, uint I, uint nc32, uint r, uint tid, uint li,
                             bool r_ok, bool x_a16, bool w_a16, bool s_even,
                             float gate_cap, float up_cap) {
    float ag[Q], au[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = 0.0f;
        au[q] = 0.0f;
    }

    if constexpr (FULL_ROW) {
        const uint m0 = nv_unpack_m16(packed_m, 0);
        device const ushort* xm0 = x + ulong(m0) * H;
        if (H <= 2304u) {
            const uint k8 = H >> 3;
            for (uint i = tid; i < k8; i += 128u) {
                s_buf[i] = bf_load8(xm0 + i * 8u, x_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (r_ok) {
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint   bo  = c * 16u;
                const uint   so  = c * 2u;
                const uint4  wg4 = nv_load_w16(wg + bo, w_a16);
                const uint4  wu4 = nv_load_w16(wu + bo, w_a16);
                const ushort sg2 = nv_load_s2(sgp + so, s_even);
                const ushort su2 = nv_load_s2(sup + so, s_even);

                float4 xa0, xa1, xb0, xb1, w0, w1, w2v, w3v;
                {
                    const uint4 x0 = (H <= 2304u) ? s_buf[4u * c + 0u] : bf_load8(xm0 + (4u * c + 0u) * 8u, x_a16);
                    const uint4 x1 = (H <= 2304u) ? s_buf[4u * c + 1u] : bf_load8(xm0 + (4u * c + 1u) * 8u, x_a16);
                    bf_unpack8_f4(x0, xa0, xa1); bf_unpack8_f4(x1, xb0, xb1);
                    nv_unpack8_f4(wg4.x, w0, w1); nv_unpack8_f4(wg4.y, w2v, w3v);
                    ag[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 & 0xFFu), xa0, xa1, xb0, xb1, ag[0]);
                    nv_unpack8_f4(wu4.x, w0, w1); nv_unpack8_f4(wu4.y, w2v, w3v);
                    au[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 & 0xFFu), xa0, xa1, xb0, xb1, au[0]);
                }
                {
                    const uint4 x2 = (H <= 2304u) ? s_buf[4u * c + 2u] : bf_load8(xm0 + (4u * c + 2u) * 8u, x_a16);
                    const uint4 x3 = (H <= 2304u) ? s_buf[4u * c + 3u] : bf_load8(xm0 + (4u * c + 3u) * 8u, x_a16);
                    bf_unpack8_f4(x2, xa0, xa1); bf_unpack8_f4(x3, xb0, xb1);
                    nv_unpack8_f4(wg4.z, w0, w1); nv_unpack8_f4(wg4.w, w2v, w3v);
                    ag[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 >> 8), xa0, xa1, xb0, xb1, ag[0]);
                    nv_unpack8_f4(wu4.z, w0, w1); nv_unpack8_f4(wu4.w, w2v, w3v);
                    au[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 >> 8), xa0, xa1, xb0, xb1, au[0]);
                }
            }
        }
    } else {
        constexpr uint ROW_STRIDE = STEP_C * 4u;
        for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
            const uint blk_c  = min(STEP_C, nc32 - c0);
            const uint blk_u4 = blk_c * 4u;
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 128u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint m   = nv_unpack_m16(packed_m, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(x + ulong(m) * H + (c0 * 4u + u4i) * 8u, x_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (r_ok) {
                for (uint c_loc = li; c_loc < blk_c; c_loc += NV_LG8) {
                    const uint   c   = c0 + c_loc;
                    const uint   bo  = c * 16u;
                    const uint   so  = c * 2u;
                    const uint4  wg4 = nv_load_w16(wg + bo, w_a16);
                    const uint4  wu4 = nv_load_w16(wu + bo, w_a16);
                    const ushort sg2 = nv_load_s2(sgp + so, s_even);
                    const ushort su2 = nv_load_s2(sup + so, s_even);
                    const float  scg0 = nv_e4m3_scale_folded(sg2 & 0xFFu);
                    const float  scg1 = nv_e4m3_scale_folded(sg2 >> 8);
                    const float  scu0 = nv_e4m3_scale_folded(su2 & 0xFFu);
                    const float  scu1 = nv_e4m3_scale_folded(su2 >> 8);
                    float4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, xa0, xa1, xb0, xb1;

                    // Half 0 (`0..15`): unpack `s_buf` ONCE per `q` across BOTH `wg` and `wu` (-50% TG SRAM reads & BF16 unpack ALU!)
                    nv_unpack8_f4(wg4.x, wg0, wg1); nv_unpack8_f4(wg4.y, wg2, wg3);
                    nv_unpack8_f4(wu4.x, wu0, wu1); nv_unpack8_f4(wu4.y, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* xp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(xp[0], xa0, xa1); bf_unpack8_f4(xp[1], xb0, xb1);
                        ag[q] = nv_dot16_decoded(wg0, wg1, wg2, wg3, scg0, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv_dot16_decoded(wu0, wu1, wu2, wu3, scu0, xa0, xa1, xb0, xb1, au[q]);
                    }
                    // Half 1 (`16..31`): unpack `s_buf` ONCE per `q` across BOTH `wg` and `wu`!
                    nv_unpack8_f4(wg4.z, wg0, wg1); nv_unpack8_f4(wg4.w, wg2, wg3);
                    nv_unpack8_f4(wu4.z, wu0, wu1); nv_unpack8_f4(wu4.w, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* xp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(xp[2], xa0, xa1); bf_unpack8_f4(xp[3], xb0, xb1);
                        ag[q] = nv_dot16_decoded(wg0, wg1, wg2, wg3, scg1, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv_dot16_decoded(wu0, wu1, wu2, wu3, scu1, xa0, xa1, xb0, xb1, au[q]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!r_ok) return;
    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 w_g = nv_load_w8(wg + u * 8u, false);
        const uint2 w_u = nv_load_w8(wu + u * 8u, false);
        const float sc_g = nv_e4m3_scale_folded(sgp[u]);
        const float sc_u = nv_e4m3_scale_folded(sup[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const uint m = nv_unpack_m16(packed_m, q);
                const uint4 x0 = bf_load8(x + ulong(m) * H + u * 16u,      x_a16);
                const uint4 x1 = bf_load8(x + ulong(m) * H + u * 16u + 8u, x_a16);
                ag[q] = nv_dot16_u2(w_g, sc_g, x0, x1, ag[q]);
                au[q] = nv_dot16_u2(w_u, sc_u, x0, x1, au[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = nv_reduce8(ag[q]);
        au[q] = nv_reduce8(au[q]);
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                mid_out[pi * I + r] = ink_situ_bf16(ag[q] * gs_g, au[q] * gs_u, expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w13_situ_union_impl(device const ushort*   x,
                                       device const float*    expert_wts,
                                       device const uchar*    union_buf,
                                       device const uchar*    w13,
                                       device const uchar*    s13,
                                       device const float*    amax13,
                                       device ushort*         mid_out,
                                       threadgroup uint4*     s_buf,
                                       constant MoeSimtParams& p,
                                       uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint  r         = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint  li        = lane & 7u;
    const bool  r_ok      = (r < I);
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);

    while (m_rem != 0u) {
        ulong packed_m;
        uint4 packed_p;
        uint  win_cnt;
        nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);

        // NOTE: Every `STEP_C` MUST be a multiple of `NV_LG8 = 8` (`{72, 40, 32, 24, 16}`) so lane `li`
        // sums the exact same `c ≡ li (mod 8)` columns in ascending order as `R = 1` (0-bit-diff rows-exact!).
        if (win_cnt == 1u) {
            nv_w13_union_lg8<1, 72u, true, false>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (win_cnt <= 2u) {
            nv_w13_union_lg8<2, 40u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if constexpr (MAX_W <= 4u) {
            nv_w13_union_lg8<4, 24u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else {
            if (win_cnt <= 4u) {
                nv_w13_union_lg8<4, 32u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            } else {
                nv_w13_union_lg8<8, 16u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            }
        }
    }
}

kernel void nv_moe_w13_situ_union_r4(device const ushort*   x          [[buffer(0)]],
                                     device const float*    expert_wts [[buffer(1)]],
                                     device const uchar*    union_buf  [[buffer(2)]],
                                     device const uchar*    w13        [[buffer(3)]],
                                     device const uchar*    s13        [[buffer(4)]],
                                     device const float*    amax13     [[buffer(5)]],
                                     device ushort*         mid_out    [[buffer(6)]],
                                     constant MoeSimtParams& p         [[buffer(7)]],
                                     uint2 tg   [[threadgroup_position_in_grid]],
                                     uint  tid  [[thread_index_in_threadgroup]],
                                     uint  sg   [[simdgroup_index_in_threadgroup]],
                                     uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[384]; // 6.0 KiB -> 20/32 SGs/core, mod-8 STEP_C in {72, 40, 24} (0 bit diffs)!
    nv_moe_w13_situ_union_impl<4u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void nv_moe_w13_situ_union_r8(device const ushort*   x          [[buffer(0)]],
                                     device const float*    expert_wts [[buffer(1)]],
                                     device const uchar*    union_buf  [[buffer(2)]],
                                     device const uchar*    w13        [[buffer(3)]],
                                     device const uchar*    s13        [[buffer(4)]],
                                     device const float*    amax13     [[buffer(5)]],
                                     device ushort*         mid_out    [[buffer(6)]],
                                     constant MoeSimtParams& p         [[buffer(7)]],
                                     uint2 tg   [[threadgroup_position_in_grid]],
                                     uint  tid  [[thread_index_in_threadgroup]],
                                     uint  sg   [[simdgroup_index_in_threadgroup]],
                                     uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512]; // 8.0 KiB -> mod-8 STEP_C in {72, 40, 32, 16}, Q<=8 (0 bit diffs)!
    nv_moe_w13_situ_union_impl<8u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void nv_moe_w13_situ_union(device const ushort*   x          [[buffer(0)]],
                                  device const float*    expert_wts [[buffer(1)]],
                                  device const uchar*    union_buf  [[buffer(2)]],
                                  device const uchar*    w13        [[buffer(3)]],
                                  device const uchar*    s13        [[buffer(4)]],
                                  device const float*    amax13     [[buffer(5)]],
                                  device ushort*         mid_out    [[buffer(6)]],
                                  constant MoeSimtParams& p         [[buffer(7)]],
                                  uint2 tg   [[threadgroup_position_in_grid]],
                                  uint  tid  [[thread_index_in_threadgroup]],
                                  uint  sg   [[simdgroup_index_in_threadgroup]],
                                  uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512]; // 8.0 KiB -> mod-8 STEP_C in {72, 40, 32, 16}, Q<=8 (506+ GB/s on B=16)!
    nv_moe_w13_situ_union_impl<8u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);
}

// ============================================================================
// 4c. 32-Row Single-Pass (`MAX_W <= 8`, 8-bit `m` + 16-bit `pr`) Union `w13 + SiTU` (`R = 1..32`):
//     Zero truncation on rows 16..31; bit-exact mod-8 `STEP_C` matching `R = 1`!
// ============================================================================
inline uint nv_unpack_m32(uint2 pk, int q) { return (pk[q >> 2] >> (8 * (q & 3))) & 0xFFu; }
inline uint nv_unpack_p32(uint4 pk, int q) { return (pk[q >> 1] >> (16 * (q & 1))) & 0xFFFFu; }

template <uint MAX_W>
inline void nv_pop_union_window32(device const UnionEntry32& ent, thread uint& m_rem, uint topk,
                                  thread uint2& packed_m, thread uint4& packed_p, thread uint& win_cnt) {
    packed_m = uint2(0u);
    packed_p = uint4(0u);
    win_cnt  = 0u;
    const uint m0  = uint(ctz(m_rem));
    const uint pr0 = m0 * topk + uint(ent.slot_for_row[m0]);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_W; ++q) {
        uint m  = m0;
        uint pr = pr0;
        if (m_rem != 0u) {
            m = uint(ctz(m_rem));
            m_rem &= (m_rem - 1u);
            pr = m * topk + uint(ent.slot_for_row[m]);
            ++win_cnt;
        }
        packed_m[q >> 2] |= (m  & 0xFFu)   << (8u  * (q & 3u));
        packed_p[q >> 1] |= (pr & 0xFFFFu) << (16u * (q & 1u));
    }
}

template <int Q, uint STEP_C, bool FULL_ROW, bool CLAMPED>
inline void nv_w13_union32_lg8(device const ushort* x,
                               device const float*  expert_wts,
                               float gs_g, float gs_u,
                               uint2 packed_m, uint4 packed_p, uint win_cnt,
                               device const uchar*  wg,
                               device const uchar*  wu,
                               device const uchar*  sgp,
                               device const uchar*  sup,
                               device ushort*       mid_out,
                               threadgroup uint4*   s_buf,
                               uint H, uint I, uint nc32, uint r, uint tid, uint li,
                               bool r_ok, bool x_a16, bool w_a16, bool s_even,
                               float gate_cap, float up_cap) {
    float ag[Q], au[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = 0.0f;
        au[q] = 0.0f;
    }

    if constexpr (FULL_ROW) {
        const uint m0 = nv_unpack_m32(packed_m, 0);
        device const ushort* xm0 = x + ulong(m0) * H;
        if (H <= 2304u) {
            const uint k8 = H >> 3;
            for (uint i = tid; i < k8; i += 128u) {
                s_buf[i] = bf_load8(xm0 + i * 8u, x_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (r_ok) {
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint   bo  = c * 16u;
                const uint   so  = c * 2u;
                const uint4  wg4 = nv_load_w16(wg + bo, w_a16);
                const uint4  wu4 = nv_load_w16(wu + bo, w_a16);
                const ushort sg2 = nv_load_s2(sgp + so, s_even);
                const ushort su2 = nv_load_s2(sup + so, s_even);

                float4 xa0, xa1, xb0, xb1, w0, w1, w2v, w3v;
                {
                    const uint4 x0 = (H <= 2304u) ? s_buf[4u * c + 0u] : bf_load8(xm0 + (4u * c + 0u) * 8u, x_a16);
                    const uint4 x1 = (H <= 2304u) ? s_buf[4u * c + 1u] : bf_load8(xm0 + (4u * c + 1u) * 8u, x_a16);
                    bf_unpack8_f4(x0, xa0, xa1); bf_unpack8_f4(x1, xb0, xb1);
                    nv_unpack8_f4(wg4.x, w0, w1); nv_unpack8_f4(wg4.y, w2v, w3v);
                    ag[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 & 0xFFu), xa0, xa1, xb0, xb1, ag[0]);
                    nv_unpack8_f4(wu4.x, w0, w1); nv_unpack8_f4(wu4.y, w2v, w3v);
                    au[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 & 0xFFu), xa0, xa1, xb0, xb1, au[0]);
                }
                {
                    const uint4 x2 = (H <= 2304u) ? s_buf[4u * c + 2u] : bf_load8(xm0 + (4u * c + 2u) * 8u, x_a16);
                    const uint4 x3 = (H <= 2304u) ? s_buf[4u * c + 3u] : bf_load8(xm0 + (4u * c + 3u) * 8u, x_a16);
                    bf_unpack8_f4(x2, xa0, xa1); bf_unpack8_f4(x3, xb0, xb1);
                    nv_unpack8_f4(wg4.z, w0, w1); nv_unpack8_f4(wg4.w, w2v, w3v);
                    ag[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 >> 8), xa0, xa1, xb0, xb1, ag[0]);
                    nv_unpack8_f4(wu4.z, w0, w1); nv_unpack8_f4(wu4.w, w2v, w3v);
                    au[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 >> 8), xa0, xa1, xb0, xb1, au[0]);
                }
            }
        }
    } else {
        constexpr uint ROW_STRIDE = STEP_C * 4u;
        for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
            const uint blk_c  = min(STEP_C, nc32 - c0);
            const uint blk_u4 = blk_c * 4u;
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 128u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint m   = nv_unpack_m32(packed_m, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(x + ulong(m) * H + (c0 * 4u + u4i) * 8u, x_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (r_ok) {
                for (uint c_loc = li; c_loc < blk_c; c_loc += NV_LG8) {
                    const uint   c   = c0 + c_loc;
                    const uint   bo  = c * 16u;
                    const uint   so  = c * 2u;
                    const uint4  wg4 = nv_load_w16(wg + bo, w_a16);
                    const uint4  wu4 = nv_load_w16(wu + bo, w_a16);
                    const ushort sg2 = nv_load_s2(sgp + so, s_even);
                    const ushort su2 = nv_load_s2(sup + so, s_even);
                    const float  scg0 = nv_e4m3_scale_folded(sg2 & 0xFFu);
                    const float  scg1 = nv_e4m3_scale_folded(sg2 >> 8);
                    const float  scu0 = nv_e4m3_scale_folded(su2 & 0xFFu);
                    const float  scu1 = nv_e4m3_scale_folded(su2 >> 8);
                    float4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, xa0, xa1, xb0, xb1;

                    nv_unpack8_f4(wg4.x, wg0, wg1); nv_unpack8_f4(wg4.y, wg2, wg3);
                    nv_unpack8_f4(wu4.x, wu0, wu1); nv_unpack8_f4(wu4.y, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* xp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(xp[0], xa0, xa1); bf_unpack8_f4(xp[1], xb0, xb1);
                        ag[q] = nv_dot16_decoded(wg0, wg1, wg2, wg3, scg0, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv_dot16_decoded(wu0, wu1, wu2, wu3, scu0, xa0, xa1, xb0, xb1, au[q]);
                    }
                    nv_unpack8_f4(wg4.z, wg0, wg1); nv_unpack8_f4(wg4.w, wg2, wg3);
                    nv_unpack8_f4(wu4.z, wu0, wu1); nv_unpack8_f4(wu4.w, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* xp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(xp[2], xa0, xa1); bf_unpack8_f4(xp[3], xb0, xb1);
                        ag[q] = nv_dot16_decoded(wg0, wg1, wg2, wg3, scg1, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv_dot16_decoded(wu0, wu1, wu2, wu3, scu1, xa0, xa1, xb0, xb1, au[q]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!r_ok) return;
    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 w_g = nv_load_w8(wg + u * 8u, false);
        const uint2 w_u = nv_load_w8(wu + u * 8u, false);
        const float sc_g = nv_e4m3_scale_folded(sgp[u]);
        const float sc_u = nv_e4m3_scale_folded(sup[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const uint m = nv_unpack_m32(packed_m, q);
                const uint4 x0 = bf_load8(x + ulong(m) * H + u * 16u,      x_a16);
                const uint4 x1 = bf_load8(x + ulong(m) * H + u * 16u + 8u, x_a16);
                ag[q] = nv_dot16_u2(w_g, sc_g, x0, x1, ag[q]);
                au[q] = nv_dot16_u2(w_u, sc_u, x0, x1, au[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = nv_reduce8(ag[q]);
        au[q] = nv_reduce8(au[q]);
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p32(packed_p, q));
                mid_out[pi * I + r] = ink_situ_bf16(ag[q] * gs_g, au[q] * gs_u, expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w13_situ_union32_impl(device const ushort*   x,
                                         device const float*    expert_wts,
                                         device const uchar*    union_buf,
                                         device const uchar*    w13,
                                         device const uchar*    s13,
                                         device const float*    amax13,
                                         device ushort*         mid_out,
                                         threadgroup uint4*     s_buf,
                                         constant MoeSimtParams& p,
                                         uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry32* entries = (device const UnionEntry32*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry32& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 32u) ? 0xFFFFFFFFu : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint  r         = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint  li        = lane & 7u;
    const bool  r_ok      = (r < I);
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);

    while (m_rem != 0u) {
        uint2 packed_m;
        uint4 packed_p;
        uint  win_cnt;
        nv_pop_union_window32<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);

        if (win_cnt == 1u) {
            nv_w13_union32_lg8<1, 72u, true, false>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (win_cnt <= 2u) {
            nv_w13_union32_lg8<2, 40u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if constexpr (MAX_W <= 4u) {
            nv_w13_union32_lg8<4, 24u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else {
            if (win_cnt <= 4u) {
                nv_w13_union32_lg8<4, 32u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            } else {
                nv_w13_union32_lg8<8, 16u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            }
        }
    }
}

kernel void nv_moe_w13_situ_union32_r4(device const ushort*   x          [[buffer(0)]],
                                       device const float*    expert_wts [[buffer(1)]],
                                       device const uchar*    union_buf  [[buffer(2)]],
                                       device const uchar*    w13        [[buffer(3)]],
                                       device const uchar*    s13        [[buffer(4)]],
                                       device const float*    amax13     [[buffer(5)]],
                                       device ushort*         mid_out    [[buffer(6)]],
                                       constant MoeSimtParams& p         [[buffer(7)]],
                                       uint2 tg   [[threadgroup_position_in_grid]],
                                       uint  tid  [[thread_index_in_threadgroup]],
                                       uint  sg   [[simdgroup_index_in_threadgroup]],
                                       uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[384];
    nv_moe_w13_situ_union32_impl<4u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void nv_moe_w13_situ_union32_r8(device const ushort*   x          [[buffer(0)]],
                                       device const float*    expert_wts [[buffer(1)]],
                                       device const uchar*    union_buf  [[buffer(2)]],
                                       device const uchar*    w13        [[buffer(3)]],
                                       device const uchar*    s13        [[buffer(4)]],
                                       device const float*    amax13     [[buffer(5)]],
                                       device ushort*         mid_out    [[buffer(6)]],
                                       constant MoeSimtParams& p         [[buffer(7)]],
                                       uint2 tg   [[threadgroup_position_in_grid]],
                                       uint  tid  [[thread_index_in_threadgroup]],
                                       uint  sg   [[simdgroup_index_in_threadgroup]],
                                       uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    nv_moe_w13_situ_union32_impl<8u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);
}

// 4d. 64-Row Single-Pass (`MAX_W <= 8`, 8-bit `m` + 16-bit `pr`) Union `w13 + SiTU` (`R = 1..64`):
template <uint MAX_W>
inline void nv_pop_union_window64(device const UnionEntry64& ent, thread uint& m_lo, thread uint& m_hi, uint topk,
                                  thread uint2& packed_m, thread uint4& packed_p, thread uint& win_cnt) {
    packed_m = uint2(0u);
    packed_p = uint4(0u);
    win_cnt  = 0u;
    const uint m0  = (m_lo != 0u) ? uint(ctz(m_lo)) : (32u + uint(ctz(m_hi)));
    const uint pr0 = m0 * topk + uint(ent.slot_for_row[m0]);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_W; ++q) {
        uint m  = m0;
        uint pr = pr0;
        if ((m_lo | m_hi) != 0u) {
            if (m_lo != 0u) { m = uint(ctz(m_lo));        m_lo &= (m_lo - 1u); }
            else            { m = 32u + uint(ctz(m_hi));  m_hi &= (m_hi - 1u); }
            pr = m * topk + uint(ent.slot_for_row[m]);
            ++win_cnt;
        }
        packed_m[q >> 2] |= (m  & 0xFFu)   << (8u  * (q & 3u));
        packed_p[q >> 1] |= (pr & 0xFFFFu) << (16u * (q & 1u));
    }
}

template <uint MAX_W>
inline void nv_moe_w13_situ_union64_impl(device const ushort*   x,
                                         device const float*    expert_wts,
                                         device const uchar*    union_buf,
                                         device const uchar*    w13,
                                         device const uchar*    s13,
                                         device const float*    amax13,
                                         device ushort*         mid_out,
                                         threadgroup uint4*     s_buf,
                                         constant MoeSimtParams& p,
                                         uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry64* entries = (device const UnionEntry64*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry64& ent = entries[tg.x];
    const uint e  = ent.expert_id;
    const uint R  = min(p.num_rows, 64u);
    const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
    const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
    uint m_lo = ent.row_mask_lo & rmask_lo;
    uint m_hi = ent.row_mask_hi & rmask_hi;
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if ((m_lo | m_hi) == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint  r         = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint  li        = lane & 7u;
    const bool  r_ok      = (r < I);
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);

    while ((m_lo | m_hi) != 0u) {
        uint2 packed_m;
        uint4 packed_p;
        uint  win_cnt;
        nv_pop_union_window64<MAX_W>(ent, m_lo, m_hi, p.topk, packed_m, packed_p, win_cnt);

        if (win_cnt == 1u) {
            nv_w13_union32_lg8<1, 72u, true, false>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            if ((m_lo | m_hi) != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (win_cnt <= 2u) {
            nv_w13_union32_lg8<2, 40u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if constexpr (MAX_W <= 4u) {
            nv_w13_union32_lg8<4, 24u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else {
            if (win_cnt <= 4u) {
                nv_w13_union32_lg8<4, 32u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            } else {
                nv_w13_union32_lg8<8, 16u, false, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            }
        }
    }
}

kernel void nv_moe_w13_situ_union64_r4(device const ushort*   x          [[buffer(0)]],
                                       device const float*    expert_wts [[buffer(1)]],
                                       device const uchar*    union_buf  [[buffer(2)]],
                                       device const uchar*    w13        [[buffer(3)]],
                                       device const uchar*    s13        [[buffer(4)]],
                                       device const float*    amax13     [[buffer(5)]],
                                       device ushort*         mid_out    [[buffer(6)]],
                                       constant MoeSimtParams& p         [[buffer(7)]],
                                       uint2 tg   [[threadgroup_position_in_grid]],
                                       uint  tid  [[thread_index_in_threadgroup]],
                                       uint  sg   [[simdgroup_index_in_threadgroup]],
                                       uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[384];
    nv_moe_w13_situ_union64_impl<4u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void nv_moe_w13_situ_union64_r8(device const ushort*   x          [[buffer(0)]],
                                       device const float*    expert_wts [[buffer(1)]],
                                       device const uchar*    union_buf  [[buffer(2)]],
                                       device const uchar*    w13        [[buffer(3)]],
                                       device const uchar*    s13        [[buffer(4)]],
                                       device const float*    amax13     [[buffer(5)]],
                                       device ushort*         mid_out    [[buffer(6)]],
                                       constant MoeSimtParams& p         [[buffer(7)]],
                                       uint2 tg   [[threadgroup_position_in_grid]],
                                       uint  tid  [[thread_index_in_threadgroup]],
                                       uint  sg   [[simdgroup_index_in_threadgroup]],
                                       uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    nv_moe_w13_situ_union64_impl<8u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);
}

// ============================================================================
// 5. Single-Pass (`MAX_W <= 16`!) `LG = 8, NR = 1` Union `w2` (`R = 2..16`, `grid_y = 144` ABI, `tg = 128`)!
// ============================================================================
template <int Q, uint STEP_C, bool FULL_ROW, bool CLAMPED>
inline void nv_w2_union_lg8(device const ushort*            mid_in,
                            uint4                           packed_p,
                            uint                            win_cnt,
                            device const uchar*             wr,
                            device const uchar*             sr,
                            float                           gs2,
                            coherent(device) device ushort* y_pair,
                            threadgroup uint4*              s_buf,
                            uint H, uint I, uint nc32, uint n, uint tid, uint li,
                            bool n_ok, bool m_a16, bool w_a16, bool s_even) {
    float acc[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    if constexpr (FULL_ROW) {
        const uint pr0 = nv_unpack_p16(packed_p, 0);
        device const ushort* mr0 = mid_in + ulong(pr0) * I;
        if (I <= 1152u) {
            const uint i8 = I >> 3;
            for (uint i = tid; i < i8; i += 128u) {
                s_buf[i] = bf_load8(mr0 + i * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n_ok) {
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  w4  = nv_load_w16(wr + c * 16u, w_a16);
                const ushort s16 = nv_load_s2(sr + c * 2u, s_even);
                float4 ha0, ha1, hb0, hb1, w0, w1, w2v, w3v;
                {
                    const uint4 h0 = (I <= 1152u) ? s_buf[4u * c + 0u] : bf_load8(mr0 + (4u * c + 0u) * 8u, m_a16);
                    const uint4 h1 = (I <= 1152u) ? s_buf[4u * c + 1u] : bf_load8(mr0 + (4u * c + 1u) * 8u, m_a16);
                    bf_unpack8_f4(h0, ha0, ha1); bf_unpack8_f4(h1, hb0, hb1);
                    nv_unpack8_f4(w4.x, w0, w1); nv_unpack8_f4(w4.y, w2v, w3v);
                    acc[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s16 & 0xFFu), ha0, ha1, hb0, hb1, acc[0]);
                }
                {
                    const uint4 h2 = (I <= 1152u) ? s_buf[4u * c + 2u] : bf_load8(mr0 + (4u * c + 2u) * 8u, m_a16);
                    const uint4 h3 = (I <= 1152u) ? s_buf[4u * c + 3u] : bf_load8(mr0 + (4u * c + 3u) * 8u, m_a16);
                    bf_unpack8_f4(h2, ha0, ha1); bf_unpack8_f4(h3, hb0, hb1);
                    nv_unpack8_f4(w4.z, w0, w1); nv_unpack8_f4(w4.w, w2v, w3v);
                    acc[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s16 >> 8), ha0, ha1, hb0, hb1, acc[0]);
                }
            }
        }
    } else {
        constexpr uint ROW_STRIDE = STEP_C * 4u;
        for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
            const uint blk_c  = min(STEP_C, nc32 - c0);
            const uint blk_u4 = blk_c * 4u;
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 128u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint pr  = nv_unpack_p16(packed_p, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(mid_in + ulong(pr) * I + (c0 * 4u + u4i) * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (n_ok) {
                for (uint c_loc = li; c_loc < blk_c; c_loc += NV_LG8) {
                    const uint   c   = c0 + c_loc;
                    const uint4  w4  = nv_load_w16(wr + c * 16u, w_a16);
                    const ushort s16 = nv_load_s2(sr + c * 2u, s_even);
                    const float  sc0 = nv_e4m3_scale_folded(s16 & 0xFFu);
                    const float  sc1 = nv_e4m3_scale_folded(s16 >> 8);
                    float4 w0, w1, w2v, w3v, ha0, ha1, hb0, hb1;

                    nv_unpack8_f4(w4.x, w0, w1); nv_unpack8_f4(w4.y, w2v, w3v);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* hp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(hp[0], ha0, ha1); bf_unpack8_f4(hp[1], hb0, hb1);
                        acc[q] = nv_dot16_decoded(w0, w1, w2v, w3v, sc0, ha0, ha1, hb0, hb1, acc[q]);
                    }
                    nv_unpack8_f4(w4.z, w0, w1); nv_unpack8_f4(w4.w, w2v, w3v);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* hp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(hp[2], ha0, ha1); bf_unpack8_f4(hp[3], hb0, hb1);
                        acc[q] = nv_dot16_decoded(w0, w1, w2v, w3v, sc1, ha0, ha1, hb0, hb1, acc[q]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!n_ok) return;
    if (((I & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 wv = nv_load_w8(wr + u * 8u, false);
        const float sc = nv_e4m3_scale_folded(sr[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const uint pr = nv_unpack_p16(packed_p, q);
                const uint4 h0 = bf_load8(mid_in + ulong(pr) * I + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mid_in + ulong(pr) * I + u * 16u + 8u, m_a16);
                acc[q] = nv_dot16_u2(wv, sc, h0, h1, acc[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        acc[q] = nv_reduce8(acc[q]);
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                y_pair[pi * H + n] = f2bf(acc[q] * gs2);
            }
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w2_union_impl(device const ushort*            mid_in,
                                 device const uchar*             union_buf,
                                 device const uchar*             w2,
                                 device const uchar*             s2,
                                 device const float*             amax2,
                                 coherent(device) device ushort* y_pair,
                                 device atomic_uint*             tile_ctr,
                                 device const int*               expert_ids,
                                 device ushort*                  out_moe,
                                 device const ushort*            sconv_w,
                                 device ushort*                  conv_ring,
                                 device const ushort*            attn_out,
                                 device ushort*                  blocks,
                                 device ushort*                  partial,
                                 constant MoeSimtParams&         p,
                                 threadgroup uint*               s_last,
                                 threadgroup uint4*              s_buf,
                                 uint2 tg, uint tid, uint sg, uint lane) {
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (tg.y * 16u >= H) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n     = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;

    if (tg.x < u_cnt) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));

        if (m_rem != 0u && e < p.num_experts) {
            const bool  n_ok   = (n < H);
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + min(n, H - 1u);
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);

            while (m_rem != 0u) {
                ulong packed_m;
                uint4 packed_p;
                uint  win_cnt;
                nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u) {
                    nv_w2_union_lg8<1, 36u, true, false>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    if (m_rem != 0u) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else if (win_cnt <= 2u) {
                    nv_w2_union_lg8<2, 40u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                } else if constexpr (MAX_W <= 4u) {
                    nv_w2_union_lg8<4, 24u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                } else {
                    if (win_cnt <= 4u) {
                        nv_w2_union_lg8<4, 32u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    } else {
                        nv_w2_union_lg8<8, 16u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    }
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf; // 512 B <= `s_buf`!
    const uint R     = min(p.num_rows, 16u);
    const uint K     = p.topk;
    const uint E     = p.num_experts;
    const uint c_loc = tid & 15u;
    const uint r_grp = tid >> 4;
    const uint c     = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[16];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void nv_moe_w2_union_r4(device const ushort*            mid_in     [[buffer(0)]],
                               device const uchar*             union_buf  [[buffer(1)]],
                               device const uchar*             w2         [[buffer(2)]],
                               device const uchar*             s2         [[buffer(3)]],
                               device const float*             amax2      [[buffer(4)]],
                               coherent(device) device ushort* y_pair     [[buffer(5)]],
                               device atomic_uint*             tile_ctr   [[buffer(6)]],
                               device const int*               expert_ids [[buffer(7)]],
                               device ushort*                  out_moe    [[buffer(8)]],
                               device const ushort*            sconv_w    [[buffer(9)]],
                               device ushort*                  conv_ring  [[buffer(10)]],
                               device const ushort*            attn_out   [[buffer(11)]],
                               device ushort*                  blocks     [[buffer(12)]],
                               device ushort*                  partial    [[buffer(13)]],
                               constant MoeSimtParams&         p          [[buffer(14)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint  tid  [[thread_index_in_threadgroup]],
                               uint  sg   [[simdgroup_index_in_threadgroup]],
                               uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup uint4 s_buf[384]; // 6.0 KiB -> STEP_C in {36, 40, 24}!
    nv_moe_w2_union_impl<4u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids,
                             out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                             &s_last, s_buf, tg, tid, sg, lane);
}

kernel void nv_moe_w2_union_r8(device const ushort*            mid_in     [[buffer(0)]],
                               device const uchar*             union_buf  [[buffer(1)]],
                               device const uchar*             w2         [[buffer(2)]],
                               device const uchar*             s2         [[buffer(3)]],
                               device const float*             amax2      [[buffer(4)]],
                               coherent(device) device ushort* y_pair     [[buffer(5)]],
                               device atomic_uint*             tile_ctr   [[buffer(6)]],
                               device const int*               expert_ids [[buffer(7)]],
                               device ushort*                  out_moe    [[buffer(8)]],
                               device const ushort*            sconv_w    [[buffer(9)]],
                               device ushort*                  conv_ring  [[buffer(10)]],
                               device const ushort*            attn_out   [[buffer(11)]],
                               device ushort*                  blocks     [[buffer(12)]],
                               device ushort*                  partial    [[buffer(13)]],
                               constant MoeSimtParams&         p          [[buffer(14)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint  tid  [[thread_index_in_threadgroup]],
                               uint  sg   [[simdgroup_index_in_threadgroup]],
                               uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512]; // Exact 8.0 KiB -> STEP_C in {36, 40, 32, 16}, Q<=8!
    nv_moe_w2_union_impl<8u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids,
                             out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                             ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

kernel void nv_moe_w2_union(device const ushort*            mid_in     [[buffer(0)]],
                            device const uchar*             union_buf  [[buffer(1)]],
                            device const uchar*             w2         [[buffer(2)]],
                            device const uchar*             s2         [[buffer(3)]],
                            device const float*             amax2      [[buffer(4)]],
                            coherent(device) device ushort* y_pair     [[buffer(5)]],
                            device atomic_uint*             tile_ctr   [[buffer(6)]],
                            device const int*               expert_ids [[buffer(7)]],
                            device ushort*                  out_moe    [[buffer(8)]],
                            device const ushort*            sconv_w    [[buffer(9)]],
                            device ushort*                  conv_ring  [[buffer(10)]],
                            device const ushort*            attn_out   [[buffer(11)]],
                            device ushort*                  blocks     [[buffer(12)]],
                            device ushort*                  partial    [[buffer(13)]],
                            constant MoeSimtParams&         p          [[buffer(14)]],
                            uint2 tg   [[threadgroup_position_in_grid]],
                            uint  tid  [[thread_index_in_threadgroup]],
                            uint  sg   [[simdgroup_index_in_threadgroup]],
                            uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512]; // Exact 8.0 KiB -> STEP_C in {36, 40, 32, 16}, Q<=8!
    nv_moe_w2_union_impl<8u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids,
                             out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                             ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

// ============================================================================
// 5b. 32-Row Union `w2` + Self-Resetting Last-TG Combine & Optional TAIL=1 (`R = 1..32`):
// ============================================================================
template <int Q, uint STEP_C, bool FULL_ROW, bool CLAMPED>
inline void nv_w2_union32_lg8(device const ushort*            mid_in,
                              uint4                           packed_p,
                              uint                            win_cnt,
                              device const uchar*             wr,
                              device const uchar*             sr,
                              float                           gs2,
                              coherent(device) device ushort* y_pair,
                              threadgroup uint4*              s_buf,
                              uint H, uint I, uint nc32, uint n, uint tid, uint li,
                              bool n_ok, bool m_a16, bool w_a16, bool s_even) {
    float acc[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    if constexpr (FULL_ROW) {
        const uint pr0 = nv_unpack_p32(packed_p, 0);
        device const ushort* mr0 = mid_in + ulong(pr0) * I;
        if (I <= 1152u) {
            const uint i8 = I >> 3;
            for (uint i = tid; i < i8; i += 128u) {
                s_buf[i] = bf_load8(mr0 + i * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n_ok) {
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  w4  = nv_load_w16(wr + c * 16u, w_a16);
                const ushort s16 = nv_load_s2(sr + c * 2u, s_even);
                float4 ha0, ha1, hb0, hb1, w0, w1, w2v, w3v;
                {
                    const uint4 h0 = (I <= 1152u) ? s_buf[4u * c + 0u] : bf_load8(mr0 + (4u * c + 0u) * 8u, m_a16);
                    const uint4 h1 = (I <= 1152u) ? s_buf[4u * c + 1u] : bf_load8(mr0 + (4u * c + 1u) * 8u, m_a16);
                    bf_unpack8_f4(h0, ha0, ha1); bf_unpack8_f4(h1, hb0, hb1);
                    nv_unpack8_f4(w4.x, w0, w1); nv_unpack8_f4(w4.y, w2v, w3v);
                    acc[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s16 & 0xFFu), ha0, ha1, hb0, hb1, acc[0]);
                }
                {
                    const uint4 h2 = (I <= 1152u) ? s_buf[4u * c + 2u] : bf_load8(mr0 + (4u * c + 2u) * 8u, m_a16);
                    const uint4 h3 = (I <= 1152u) ? s_buf[4u * c + 3u] : bf_load8(mr0 + (4u * c + 3u) * 8u, m_a16);
                    bf_unpack8_f4(h2, ha0, ha1); bf_unpack8_f4(h3, hb0, hb1);
                    nv_unpack8_f4(w4.z, w0, w1); nv_unpack8_f4(w4.w, w2v, w3v);
                    acc[0] = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s16 >> 8), ha0, ha1, hb0, hb1, acc[0]);
                }
            }
        }
    } else {
        constexpr uint ROW_STRIDE = STEP_C * 4u;
        for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
            const uint blk_c  = min(STEP_C, nc32 - c0);
            const uint blk_u4 = blk_c * 4u;
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 128u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint pr  = nv_unpack_p32(packed_p, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(mid_in + ulong(pr) * I + (c0 * 4u + u4i) * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (n_ok) {
                for (uint c_loc = li; c_loc < blk_c; c_loc += NV_LG8) {
                    const uint   c   = c0 + c_loc;
                    const uint4  w4  = nv_load_w16(wr + c * 16u, w_a16);
                    const ushort s16 = nv_load_s2(sr + c * 2u, s_even);
                    const float  sc0 = nv_e4m3_scale_folded(s16 & 0xFFu);
                    const float  sc1 = nv_e4m3_scale_folded(s16 >> 8);
                    float4 w0, w1, w2v, w3v, ha0, ha1, hb0, hb1;

                    nv_unpack8_f4(w4.x, w0, w1); nv_unpack8_f4(w4.y, w2v, w3v);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* hp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(hp[0], ha0, ha1); bf_unpack8_f4(hp[1], hb0, hb1);
                        acc[q] = nv_dot16_decoded(w0, w1, w2v, w3v, sc0, ha0, ha1, hb0, hb1, acc[q]);
                    }
                    nv_unpack8_f4(w4.z, w0, w1); nv_unpack8_f4(w4.w, w2v, w3v);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* hp = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(hp[2], ha0, ha1); bf_unpack8_f4(hp[3], hb0, hb1);
                        acc[q] = nv_dot16_decoded(w0, w1, w2v, w3v, sc1, ha0, ha1, hb0, hb1, acc[q]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!n_ok) return;
    if (((I & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 wv = nv_load_w8(wr + u * 8u, false);
        const float sc = nv_e4m3_scale_folded(sr[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const uint pr = nv_unpack_p32(packed_p, q);
                const uint4 h0 = bf_load8(mid_in + ulong(pr) * I + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mid_in + ulong(pr) * I + u * 16u + 8u, m_a16);
                acc[q] = nv_dot16_u2(wv, sc, h0, h1, acc[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        acc[q] = nv_reduce8(acc[q]);
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p32(packed_p, q));
                y_pair[pi * H + n] = f2bf(acc[q] * gs2);
            }
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w2_union32_impl(device const ushort*            mid_in,
                                   device const uchar*             union_buf,
                                   device const uchar*             w2,
                                   device const uchar*             s2,
                                   device const float*             amax2,
                                   coherent(device) device ushort* y_pair,
                                   device atomic_uint*             tile_ctr,
                                   device const int*               expert_ids,
                                   device ushort*                  out_moe,
                                   device const ushort*            sconv_w,
                                   device ushort*                  conv_ring,
                                   device const ushort*            attn_out,
                                   device ushort*                  blocks,
                                   device ushort*                  partial,
                                   constant MoeSimtParams&         p,
                                   threadgroup uint*               s_last,
                                   threadgroup uint4*              s_buf,
                                   uint2 tg, uint tid, uint sg, uint lane) {
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (tg.y * 16u >= H) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n     = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;

    if (tg.x < u_cnt) {
        device const UnionEntry32* entries = (device const UnionEntry32*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry32& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 32u) ? 0xFFFFFFFFu : ((1u << p.num_rows) - 1u));

        if (m_rem != 0u && e < p.num_experts) {
            const bool  n_ok   = (n < H);
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + min(n, H - 1u);
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);

            while (m_rem != 0u) {
                uint2 packed_m;
                uint4 packed_p;
                uint  win_cnt;
                nv_pop_union_window32<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u) {
                    nv_w2_union32_lg8<1, 36u, true, false>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    if (m_rem != 0u) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else if (win_cnt <= 2u) {
                    nv_w2_union32_lg8<2, 40u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                } else if constexpr (MAX_W <= 4u) {
                    nv_w2_union32_lg8<4, 24u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                } else {
                    if (win_cnt <= 4u) {
                        nv_w2_union32_lg8<4, 32u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    } else {
                        nv_w2_union32_lg8<8, 16u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    }
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf; // 1,024 B (R<=32) << s_buf (disjoint from s_last at end!)
    const uint R     = min(p.num_rows, 32u);
    const uint K     = p.topk;
    const uint E     = p.num_experts;
    const uint c_loc = tid & 15u;
    const uint r_grp = tid >> 4;
    const uint c     = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[32];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void nv_moe_w2_union32_r4(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 device const float*             amax2      [[buffer(4)]],
                                 coherent(device) device ushort* y_pair     [[buffer(5)]],
                                 device atomic_uint*             tile_ctr   [[buffer(6)]],
                                 device const int*               expert_ids [[buffer(7)]],
                                 device ushort*                  out_moe    [[buffer(8)]],
                                 device const ushort*            sconv_w    [[buffer(9)]],
                                 device ushort*                  conv_ring  [[buffer(10)]],
                                 device const ushort*            attn_out   [[buffer(11)]],
                                 device ushort*                  blocks     [[buffer(12)]],
                                 device ushort*                  partial    [[buffer(13)]],
                                 constant MoeSimtParams&         p          [[buffer(14)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup uint4 s_buf[384];
    nv_moe_w2_union32_impl<4u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               &s_last, s_buf, tg, tid, sg, lane);
}

kernel void nv_moe_w2_union32_r8(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 device const float*             amax2      [[buffer(4)]],
                                 coherent(device) device ushort* y_pair     [[buffer(5)]],
                                 device atomic_uint*             tile_ctr   [[buffer(6)]],
                                 device const int*               expert_ids [[buffer(7)]],
                                 device ushort*                  out_moe    [[buffer(8)]],
                                 device const ushort*            sconv_w    [[buffer(9)]],
                                 device ushort*                  conv_ring  [[buffer(10)]],
                                 device const ushort*            attn_out   [[buffer(11)]],
                                 device ushort*                  blocks     [[buffer(12)]],
                                 device ushort*                  partial    [[buffer(13)]],
                                 constant MoeSimtParams&         p          [[buffer(14)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    nv_moe_w2_union32_impl<8u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

// 5c. 64-Row Union `w2` + Self-Resetting Last-TG Combine & Optional TAIL=1 (`R = 1..64`):
template <uint MAX_W>
inline void nv_moe_w2_union64_impl(device const ushort*            mid_in,
                                   device const uchar*             union_buf,
                                   device const uchar*             w2,
                                   device const uchar*             s2,
                                   device const float*             amax2,
                                   coherent(device) device ushort* y_pair,
                                   device atomic_uint*             tile_ctr,
                                   device const int*               expert_ids,
                                   device ushort*                  out_moe,
                                   device const ushort*            sconv_w,
                                   device ushort*                  conv_ring,
                                   device const ushort*            attn_out,
                                   device ushort*                  blocks,
                                   device ushort*                  partial,
                                   constant MoeSimtParams&         p,
                                   threadgroup uint*               s_last,
                                   threadgroup uint4*              s_buf,
                                   uint2 tg, uint tid, uint sg, uint lane) {
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (tg.y * 16u >= H) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n     = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;
    const uint R     = min(p.num_rows, 64u);

    if (tg.x < u_cnt) {
        device const UnionEntry64* entries = (device const UnionEntry64*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry64& ent = entries[tg.x];
        const uint e = ent.expert_id;
        const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
        const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
        uint m_lo = ent.row_mask_lo & rmask_lo;
        uint m_hi = ent.row_mask_hi & rmask_hi;

        if ((m_lo | m_hi) != 0u && e < p.num_experts) {
            const bool  n_ok   = (n < H);
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + min(n, H - 1u);
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);

            while ((m_lo | m_hi) != 0u) {
                uint2 packed_m;
                uint4 packed_p;
                uint  win_cnt;
                nv_pop_union_window64<MAX_W>(ent, m_lo, m_hi, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u) {
                    nv_w2_union32_lg8<1, 36u, true, false>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    if ((m_lo | m_hi) != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                } else if (win_cnt <= 2u) {
                    nv_w2_union32_lg8<2, 40u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                } else if constexpr (MAX_W <= 4u) {
                    nv_w2_union32_lg8<4, 24u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                } else {
                    if (win_cnt <= 4u) {
                        nv_w2_union32_lg8<4, 32u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    } else {
                        nv_w2_union32_lg8<8, 16u, false, true>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n, tid, li, n_ok, m_a16, w_a16, s_even);
                    }
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf; // 2,048 B (R<=64) << s_buf (disjoint from s_last!)
    const uint K     = p.topk;
    const uint E     = p.num_experts;
    const uint c_loc = tid & 15u;
    const uint r_grp = tid >> 4;
    const uint c     = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[64];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void nv_moe_w2_union64_r4(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 device const float*             amax2      [[buffer(4)]],
                                 coherent(device) device ushort* y_pair     [[buffer(5)]],
                                 device atomic_uint*             tile_ctr   [[buffer(6)]],
                                 device const int*               expert_ids [[buffer(7)]],
                                 device ushort*                  out_moe    [[buffer(8)]],
                                 device const ushort*            sconv_w    [[buffer(9)]],
                                 device ushort*                  conv_ring  [[buffer(10)]],
                                 device const ushort*            attn_out   [[buffer(11)]],
                                 device ushort*                  blocks     [[buffer(12)]],
                                 device ushort*                  partial    [[buffer(13)]],
                                 constant MoeSimtParams&         p          [[buffer(14)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup uint4 s_buf[384];
    nv_moe_w2_union64_impl<4u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               &s_last, s_buf, tg, tid, sg, lane);
}

kernel void nv_moe_w2_union64_r8(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 device const float*             amax2      [[buffer(4)]],
                                 coherent(device) device ushort* y_pair     [[buffer(5)]],
                                 device atomic_uint*             tile_ctr   [[buffer(6)]],
                                 device const int*               expert_ids [[buffer(7)]],
                                 device ushort*                  out_moe    [[buffer(8)]],
                                 device const ushort*            sconv_w    [[buffer(9)]],
                                 device ushort*                  conv_ring  [[buffer(10)]],
                                 device const ushort*            attn_out   [[buffer(11)]],
                                 device ushort*                  blocks     [[buffer(12)]],
                                 device ushort*                  partial    [[buffer(13)]],
                                 constant MoeSimtParams&         p          [[buffer(14)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    nv_moe_w2_union64_impl<8u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

// ============================================================================
// Tail Gather after `nv_moe_w2_union` / `mx_moe_w2_union` (1 thread per output channel c in 0..2303: grid=(72,1,1), tg=(32,1,1)).
kernel void ink_moe_gather_tail(device const ushort*   y_pair     [[buffer(0)]],
                                device const int*      expert_ids [[buffer(1)]],
                                device ushort*         out_moe    [[buffer(2)]],
                                device const ushort*   sconv_w    [[buffer(3)]],
                                device ushort*         conv_ring  [[buffer(4)]],
                                device const ushort*   attn_out   [[buffer(5)]],
                                device ushort*         blocks     [[buffer(6)]],
                                device ushort*         partial    [[buffer(7)]],
                                constant MoeSimtParams& p         [[buffer(8)]],
                                uint c [[thread_position_in_grid]]) {
    const uint H = p.hidden_size;
    if (c >= H) return;
    const uint R = p.num_rows;
    const uint K = p.topk;
    const uint E = p.num_experts;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (!fuse_tail) {
        for (uint r = 0u; r < R; ++r) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r) * K + k) * H + c]);
            }
            out_moe[ulong(r) * H + c] = f2bf(sum_c);
        }
        return;
    }

    ushort moe_col[64];
    const uint R_cap = min(R, 64u);
    for (uint r = 0u; r < R_cap; ++r) {
        float sum_c = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            const int id = expert_ids[r * K + k];
            if (id < 0 || uint(id) >= E) continue;
            sum_c += bf2f(y_pair[(ulong(r) * K + k) * H + c]);
        }
        moe_col[r] = f2bf(sum_c);
    }

    ink_apply_moe_tail_channel(R_cap, H, p.pos0, p.ring_rows, p.num_blocks,
                               (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                               sconv_w, conv_ring, attn_out, blocks, partial);
}

// Fused `w2 + combine + optional TAIL=1` requiring ZERO `y_pair` scratch (R = 1..64 fallback):
// Grid = (R or 1, ceil(H / 16) = 144, 1), TG = (128, 1, 1) (`LG = 8` -> 0 bit diffs vs `w2_r1` & `w2_union`!).
kernel void nv_moe_w2_tail_mr(device const ushort*   mid_in     [[buffer(0)]],
                              device const int*      expert_ids [[buffer(1)]],
                              device const uchar*    w2         [[buffer(2)]],
                              device const uchar*    s2         [[buffer(3)]],
                              device const float*    amax2      [[buffer(4)]],
                              device ushort*         out_moe    [[buffer(5)]],
                              device const ushort*   sconv_w    [[buffer(6)]],
                              device ushort*         conv_ring  [[buffer(7)]],
                              device const ushort*   attn_out   [[buffer(8)]],
                              device ushort*         blocks     [[buffer(9)]],
                              device ushort*         partial    [[buffer(10)]],
                              constant MoeSimtParams& p         [[buffer(11)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint  tid  [[thread_index_in_threadgroup]],
                              uint  sg   [[simdgroup_index_in_threadgroup]],
                              uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort s_moe[64][16];

    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    const uint K = p.topk;
    const uint E = p.num_experts;
    const uint R = min(p.num_rows, 64u);
    if (tg.y * 16u >= H) return;

    const uint  col_loc   = sg * 4u + (lane >> 3);
    const uint  li        = lane & 7u;
    const uint  n         = tg.y * 16u + col_loc;
    const uint  nn        = min(n, H - 1u);
    const uint  nc32      = I >> 5;
    const uint  nb16      = I >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  m_a16     = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
    const bool  s_even    = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  fuse_tail = (p.flags & 1u) != 0u;
    const uint  r_begin   = fuse_tail ? 0u : tg.x;
    const uint  r_end     = fuse_tail ? R  : min(tg.x + 1u, p.num_rows);

    for (uint r = r_begin; r < r_end; ++r) {
        float sum_col = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            const ulong pr  = ulong(r) * K + k;
            const int   eid = expert_ids[pr];
            if (eid < 0 || uint(eid) >= E) continue;
            const uint  e  = uint(eid);
            const ulong rn = ulong(e) * H + nn;
            device const uchar*  wr = w2 + rn * roww;
            device const uchar*  sr = s2 + rn * nb16;
            device const ushort* mr = mid_in + pr * I;

            float acc = 0.0f;
            for (uint c = li; c < nc32; c += NV_LG8) {
                uint4 h0, h1, h2, h3;
                nv_load_x32_u4(mr, c, m_a16, h0, h1, h2, h3);
                const uint4  w4  = nv_load_w16(wr + c * 16u, w_a16);
                const ushort s16 = nv_load_s2(sr + c * 2u, s_even);
                acc = nv_dot16_u2(w4.xy, nv_e4m3_scale_folded(s16 & 0xFFu), h0, h1, acc);
                acc = nv_dot16_u2(w4.zw, nv_e4m3_scale_folded(s16 >> 8),    h2, h3, acc);
            }
            if (((I & 16u) != 0u) && (li == 0u)) {
                const uint u = nc32 * 2u;
                acc = nv_dot16_u2(nv_load_w8(wr + u * 8u, false), nv_e4m3_scale_folded(sr[u]),
                                  bf_load8(mr + u * 16u, m_a16), bf_load8(mr + u * 16u + 8u, m_a16), acc);
            }
            acc = nv_reduce8(acc);
            if (li == 0u) {
                sum_col += rA_f32(acc * nv_global_scale(amax2[e], p.outer_denom));
            }
        }

        if (li == 0u && n < H) {
            const ushort m_bf = f2bf(sum_col);
            if (!fuse_tail) {
                out_moe[ulong(r) * H + n] = m_bf;
            } else {
                s_moe[r][col_loc] = m_bf;
            }
        }
    }

    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && (tg.y * 16u + tid) < H) {
            ushort moe_col[64];
            for (uint r = 0u; r < R; ++r) moe_col[r] = s_moe[r][tid];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, tg.y * 16u + tid, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

// ============================================================================
// 6. Zero-`As` Direct-DMA Double-Buffered Grouped NAX `matmul2d` NVFP4 Experts (`T >= 16`):
//    `ink_moe_gather_x_sorted` stages `x_sorted [P, H]` into free `y_pair` scratch once (`< 0.14 ms`),
//    so BOTH `gu` and `dn` run Zero-`As` Direct-Device DMA + Double-Buffered `Bs[2]` (`8 KiB` -> 4 TGs/core!)!
// ============================================================================
kernel void ink_moe_gather_x_sorted(device const ushort*   x        [[buffer(0)]],
                                    device const int*      pairs    [[buffer(1)]],
                                    device const int*      off      [[buffer(2)]],
                                    device ushort*         x_sorted [[buffer(3)]],
                                    constant MoeNaxParams& p        [[buffer(4)]],
                                    uint tg   [[threadgroup_position_in_grid]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg * 8u + sg;
    const uint valid_pairs = uint(off[p.num_experts]);
    if (s >= valid_pairs) return;
    const uint H     = p.hidden_size;
    const uint k8    = H >> 3;
    const uint tok   = uint(pairs[s]) / p.topk;
    const bool x_a16 = ((ulong(x) & 15ul) == 0ul) && ((H & 7u) == 0u);
    device const ushort* src = x + ulong(tok) * H;
    device uint4*        dst = (device uint4*)(x_sorted + ulong(s) * H);
    for (uint c = lane; c < k8; c += 32u) {
        dst[c] = bf_load8(src + (c << 3), x_a16);
    }
}

inline bool moe_resolve_tile(device const int* off, device const int* tiles, device const uint2* tile_map,
                             uint E, uint BM, uint max_tiles, uint tile_idx, uint num_tiles,
                             thread uint& out_e, thread uint& out_s0, thread uint& out_rows) {
    if (tile_idx >= num_tiles) return false;
    if (tile_idx < max_tiles) {
        const uint2 tm = tile_map[tile_idx];
        out_e    = tm.x & 0xFFFFu;
        out_rows = tm.x >> 16;
        out_s0   = tm.y;
        return true;
    }
    uint lo = 0u, hi = E;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (uint(tiles[mid]) <= tile_idx) lo = mid;
        else hi = mid;
    }
    out_e = lo;
    const uint local_t = tile_idx - uint(tiles[lo]);
    out_s0 = uint(off[lo]) + local_t * BM;
    const uint end_s = uint(off[lo + 1u]);
    out_rows = min(BM, end_s - out_s0);
    return true;
}

template <uint BM>
inline void nv_moe_nax_gu_impl(device const ushort*   x_sorted,
                               device const int*      pairs,
                               device const int*      off,
                               device const int*      tiles,
                               device const uchar*    w13,
                               device const uchar*    s13,
                               device const float*    amax13,
                               device const float*    expert_wts,
                               device ushort*         mid_sorted,
                               device const uint2*    tile_map,
                               constant MoeNaxParams& p,
                               threadgroup uchar*     smem,
                               uint2 tg, uint tid, uint sg) {
    constexpr uint BN       = 64u, BK = 32u;
    constexpr uint NSG      = (BM == 16u) ? 2u : 4u;
    constexpr uint NT       = NSG * 32u;
    constexpr uint SM       = (BM <= 32u) ? 16u : 32u;
    constexpr uint SN       = 32u;
    constexpr uint LD       = BK + 8u; // 2 * 64 * 40 * 2B = 10,240 B -> bank-conflict-free homogeneous `bfloat x bfloat` NAX!
    constexpr uint LC       = BN + 4u; // 68 -> <= 8,704 B <= 10,240 B (0-ULP BF16 gate+up!)
    constexpr uint B_STRIDE = BN * LD;
    constexpr uint STEPS_B  = 128u / NT;

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * 32u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint vp_cap   = max(valid_pairs, 1u);
    threadgroup bfloat* Bs = (threadgroup bfloat*)smem;
    const uint slice_id = sg >> 1;
    const uint is_up    = sg & 1u;
    const uint sr       = slice_id * SM;
    const uint sc       = is_up * SN;

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)x_sorted, dextents<int, 2>(int(H), int(vp_cap)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tail((device bfloat*)(x_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const bool stat_a  = (rows == BM) && (s0 + BM <= vp_cap) && ((H & (BK - 1u)) == 0u);
    array<int, 2> st   = {1, int(LD)};
    const uint n_steps = (H + BK - 1u) / BK;

    device const uchar* wp_row[STEPS_B];
    device const uchar* sp_row[STEPS_B];
    uint                b_off[STEPS_B];
    bool                w_ok[STEPS_B];
    bool                w_a8[STEPS_B];
    const uint bq = tid & 1u;
    _Pragma("clang loop unroll(full)")
    for (uint step = 0u; step < STEPS_B; ++step) {
        const uint idx   = tid + step * NT;
        const uint br    = idx >> 1;
        const uint wcol  = n0 + (br & 31u);
        const ulong wrow = ulong(e) * 2ul * I + (br >= 32u ? I : 0ul) + min(wcol, I - 1u);
        wp_row[step] = w13 + wrow * (H >> 1) + bq * 8u;
        sp_row[step] = s13 + wrow * (H >> 4) + bq;
        b_off[step]  = br * LD + bq * 16u;
        w_ok[step]   = (wcol < I);
        w_a8[step]   = ((ulong(wp_row[step]) & 7ul) == 0ul);
    }

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < STEPS_B; ++step) {
            threadgroup bfloat* dp = Bs_buf + b_off[step];
            if (w_ok[step] && gk < H) {
                device const uchar* wp = wp_row[step] + (k0 >> 1);
                const uint2 raw = w_a8[step] ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                nv_decode_block16_to_bf16(raw, uint(sp_row[step][k0 >> 4]), dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            if (sr < rows) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_tail.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sr < rows) {
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_tail.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1-pass 0-ULP `bfloat` hardware NAX `cb.store(tC)` (`<= 8,704 B`) + `NT`-thread `uint4` `ink_situ_bf16`!
    const bool  amax_pair = (p.flags & 1u) != 0u;
    const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
    const float sc_gu     = (is_up != 0u) ? gs_u : gs_g;
    threadgroup bfloat* s_gu_bf = Bs;
    threadgroup float*  s_wt    = (threadgroup float*)(smem + 8704);
    if (tid < rows) {
        s_wt[tid] = expert_wts[uint(pairs[s0 + tid])];
    }

    if (sr < rows) {
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * sc_gu);
        }
        array<int, 2> st_c = {1, int(LC)};
        tensor<threadgroup bfloat, extents<int, int(SN), int(SM)>, tensor_inline> tC(
            s_gu_bf + sr * LC + sc, extents<int, int(SN), int(SM)>(), st_c);
        cb.store(tC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const ushort* s_gu = (threadgroup const ushort*)s_gu_bf;
    const uint cols_out = min(32u, I - n0);
    if (cols_out == 32u && ((I & 7u) == 0u) && ((ulong(mid_sorted) & 15ul) == 0ul)) {
        const uint tot_u4 = rows * 4u;
        for (uint idx = tid; idx < tot_u4; idx += NT) {
            const uint  r  = idx >> 2;
            const uint  c8 = (idx & 3u) << 3;
            const float wt = s_wt[r];
            threadgroup const ushort* gp = s_gu + r * LC + c8;
            threadgroup const ushort* up = gp + 32u;
            uint out_w[4];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                const ushort m0 = ink_situ_bf16(bf2f(gp[2u * j]),      bf2f(up[2u * j]),      wt, p.gate_cap, p.up_cap);
                const ushort m1 = ink_situ_bf16(bf2f(gp[2u * j + 1u]), bf2f(up[2u * j + 1u]), wt, p.gate_cap, p.up_cap);
                out_w[j] = uint(m0) | (uint(m1) << 16);
            }
            *(device uint4*)(mid_sorted + ulong(s0 + r) * I + n0 + c8) = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    } else {
        const uint tot = rows * cols_out;
        for (uint idx = tid; idx < tot; idx += NT) {
            const uint r = idx / cols_out;
            const uint c = idx % cols_out;
            mid_sorted[ulong(s0 + r) * I + n0 + c] =
                ink_situ_bf16(bf2f(s_gu[r * LC + c]), bf2f(s_gu[r * LC + 32u + c]), s_wt[r], p.gate_cap, p.up_cap);
        }
    }
}

template <uint BM>
inline void nv_moe_nax_dn_impl(device const ushort*   mid_sorted,
                               device const int*      pairs,
                               device const int*      off,
                               device const int*      tiles,
                               device const uchar*    w2,
                               device const uchar*    s2,
                               device const float*    amax2,
                               device ushort*         y_sorted,
                               device const uint2*    tile_map,
                               constant MoeNaxParams& p,
                               threadgroup uchar*     smem,
                               uint2 tg, uint tid, uint sg) {
    (void)pairs;
    constexpr uint BN       = 64u, BK = 32u;
    constexpr uint NSG      = (BM == 16u) ? 2u : 4u;
    constexpr uint NT       = NSG * 32u;
    constexpr uint SM       = (BM <= 32u) ? 16u : 32u;
    constexpr uint SN       = 32u;
    constexpr uint LD       = BK + 8u;
    constexpr uint B_STRIDE = BN * LD;
    constexpr uint STEPS_B  = 128u / NT;

    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint vp_cap = max(valid_pairs, 1u);
    threadgroup bfloat* Bs = (threadgroup bfloat*)smem;
    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * SN;

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tail((device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const bool stat_a  = (rows == BM) && (s0 + BM <= vp_cap) && ((I & (BK - 1u)) == 0u);
    array<int, 2> st   = {1, int(LD)};
    const uint n_steps = (I + BK - 1u) / BK;

    device const uchar* wp_row[STEPS_B];
    device const uchar* sp_row[STEPS_B];
    uint                b_off[STEPS_B];
    bool                w_ok[STEPS_B];
    bool                w_a8[STEPS_B];
    const uint bq = tid & 1u;
    _Pragma("clang loop unroll(full)")
    for (uint step = 0u; step < STEPS_B; ++step) {
        const uint idx   = tid + step * NT;
        const uint br    = idx >> 1;
        const uint wcol  = tg.x * BN + br;
        const ulong wrow = ulong(e) * H + min(wcol, H - 1u);
        wp_row[step] = w2 + wrow * (I >> 1) + bq * 8u;
        sp_row[step] = s2 + wrow * (I >> 4) + bq;
        b_off[step]  = br * LD + bq * 16u;
        w_ok[step]   = (wcol < H);
        w_a8[step]   = ((ulong(wp_row[step]) & 7ul) == 0ul);
    }

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < STEPS_B; ++step) {
            threadgroup bfloat* dp = Bs_buf + b_off[step];
            if (w_ok[step] && gk < I) {
                device const uchar* wp = wp_row[step] + (k0 >> 1);
                const uint2 raw = w_a8[step] ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                nv_decode_block16_to_bf16(raw, uint(sp_row[step][k0 >> 4]), dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            if (sr < rows) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_tail.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sr < rows) {
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_tail.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }

    // Zero-`Cs` Direct Hardware NAX `cb.store(sC)` to Contiguous `y_sorted [(s0 + r) * H + n0 + c]`!
    const uint n0 = tg.x * BN;
    if (sr < rows && n0 + sc < H) {
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * gs2);
        }
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile(
            (device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
        auto sC = tC_tile.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
}

kernel void nv_moe_nax_gu_m16_n64_k32(device const ushort*   x_sorted   [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w13        [[buffer(4)]],
                                      device const uchar*    s13        [[buffer(5)]],
                                      device const float*    amax13     [[buffer(6)]],
                                      device const float*    expert_wts [[buffer(7)]],
                                      device ushort*         mid_sorted [[buffer(8)]],
                                      device const uint2*    tile_map   [[buffer(9)]],
                                      constant MoeNaxParams& p          [[buffer(10)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    nv_moe_nax_gu_impl<16u>(x_sorted, pairs, off, tiles, w13, s13, amax13, expert_wts, mid_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void nv_moe_nax_gu_m32_n64_k32(device const ushort*   x_sorted   [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w13        [[buffer(4)]],
                                      device const uchar*    s13        [[buffer(5)]],
                                      device const float*    amax13     [[buffer(6)]],
                                      device const float*    expert_wts [[buffer(7)]],
                                      device ushort*         mid_sorted [[buffer(8)]],
                                      device const uint2*    tile_map   [[buffer(9)]],
                                      constant MoeNaxParams& p          [[buffer(10)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    nv_moe_nax_gu_impl<32u>(x_sorted, pairs, off, tiles, w13, s13, amax13, expert_wts, mid_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void nv_moe_nax_gu_m64_n64_k32(device const ushort*   x_sorted   [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w13        [[buffer(4)]],
                                      device const uchar*    s13        [[buffer(5)]],
                                      device const float*    amax13     [[buffer(6)]],
                                      device const float*    expert_wts [[buffer(7)]],
                                      device ushort*         mid_sorted [[buffer(8)]],
                                      device const uint2*    tile_map   [[buffer(9)]],
                                      constant MoeNaxParams& p          [[buffer(10)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    nv_moe_nax_gu_impl<64u>(x_sorted, pairs, off, tiles, w13, s13, amax13, expert_wts, mid_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void nv_moe_nax_dn_m16_n64_k32(device const ushort*   mid_sorted [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w2         [[buffer(4)]],
                                      device const uchar*    s2         [[buffer(5)]],
                                      device const float*    amax2      [[buffer(6)]],
                                      device ushort*         y_sorted   [[buffer(7)]],
                                      device const uint2*    tile_map   [[buffer(8)]],
                                      constant MoeNaxParams& p          [[buffer(9)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    nv_moe_nax_dn_impl<16u>(mid_sorted, pairs, off, tiles, w2, s2, amax2, y_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void nv_moe_nax_dn_m32_n64_k32(device const ushort*   mid_sorted [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w2         [[buffer(4)]],
                                      device const uchar*    s2         [[buffer(5)]],
                                      device const float*    amax2      [[buffer(6)]],
                                      device ushort*         y_sorted   [[buffer(7)]],
                                      device const uint2*    tile_map   [[buffer(8)]],
                                      constant MoeNaxParams& p          [[buffer(9)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    nv_moe_nax_dn_impl<32u>(mid_sorted, pairs, off, tiles, w2, s2, amax2, y_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void nv_moe_nax_dn_m64_n64_k32(device const ushort*   mid_sorted [[buffer(0)]],
                                      device const int*      pairs      [[buffer(1)]],
                                      device const int*      off        [[buffer(2)]],
                                      device const int*      tiles      [[buffer(3)]],
                                      device const uchar*    w2         [[buffer(4)]],
                                      device const uchar*    s2         [[buffer(5)]],
                                      device const float*    amax2      [[buffer(6)]],
                                      device ushort*         y_sorted   [[buffer(7)]],
                                      device const uint2*    tile_map   [[buffer(8)]],
                                      constant MoeNaxParams& p          [[buffer(9)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    nv_moe_nax_dn_impl<64u>(mid_sorted, pairs, off, tiles, w2, s2, amax2, y_sorted, tile_map, p, smem, tg, tid, sg);
}

// Fast 128-bit `uint4` parallel k=0..7 combine from contiguous `y_sorted` via `inv_perm [T * K]`!
kernel void ink_moe_combine_prefill(device const ushort*  y_sorted   [[buffer(0)]],
                                    device const int*     expert_ids [[buffer(1)]],
                                    device ushort*        out_moe    [[buffer(2)]],
                                    device const int*     inv_perm   [[buffer(3)]],
                                    constant MoeNaxParams& p         [[buffer(4)]],
                                    uint gid [[thread_position_in_grid]]) {
    const uint H = p.hidden_size;
    const uint K = p.topk;
    const uint E = p.num_experts;
    if ((p.flags & 4u) != 0u) {
        const uint vec_w = H >> 3;
        const uint total_vec = p.num_rows * vec_w;
        if (gid >= total_vec) return;
        const uint t  = gid / vec_w;
        const uint c8 = (gid % vec_w) << 3;
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        if (K == 8u) {
            _Pragma("clang loop unroll(full)")
            for (uint k = 0u; k < 8u; ++k) {
                const uint i   = t * 8u + k;
                const int  eid = expert_ids[i];
                if (eid >= 0 && uint(eid) < E) {
                    const uint4 yv = *(device const uint4*)(y_sorted + ulong(uint(inv_perm[i])) * H + c8);
                    float4 a0, a1;
                    bf_unpack8_f4(yv, a0, a1);
                    s0 += a0;
                    s1 += a1;
                }
            }
        } else {
            for (uint k = 0u; k < K; ++k) {
                const uint i = t * K + k;
                const int eid = expert_ids[i];
                if (eid < 0 || uint(eid) >= E) continue;
                const uint dst = uint(inv_perm[i]);
                const uint4 yv = *(device const uint4*)(y_sorted + ulong(dst) * H + c8);
                float4 a0, a1;
                bf_unpack8_f4(yv, a0, a1);
                s0 += a0;
                s1 += a1;
            }
        }
        *(device uint4*)(out_moe + ulong(t) * H + c8) = uint4(
            bf_pack2(s0.x, s0.y), bf_pack2(s0.z, s0.w),
            bf_pack2(s1.x, s1.y), bf_pack2(s1.z, s1.w));
        return;
    }

    const ulong total = ulong(p.num_rows) * H;
    if (ulong(gid) >= total) return;
    const uint t = gid / H;
    const uint c = gid % H;
    float sum_c = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        const uint i = t * K + k;
        const int eid = expert_ids[i];
        if (eid < 0 || uint(eid) >= E) continue;
        sum_c += bf2f(y_sorted[ulong(uint(inv_perm[i])) * H + c]);
    }
    out_moe[gid] = f2bf(sum_c);
}

// v0.15.0 Target 3: 0-bit-diff 96T (3-SG) 1-TG-per-token coalesced `combine_prefill` (K=8, H%8==0)
//   - Eliminates `gid / 288` div/mod + 288x redundant `expert_ids`/`inv_perm` reads per token
//   - Exact 3 full iterations on H=2304 (`vec_w=288 = 3*96`), 100% lane utilization, hoisted `s_row[8]`!
kernel void ink_moe_combine_prefill_v015(device const ushort*  y_sorted   [[buffer(0)]],
                                         device const int*     expert_ids [[buffer(1)]],
                                         device ushort*        out_moe    [[buffer(2)]],
                                         device const int*     inv_perm   [[buffer(3)]],
                                         constant MoeNaxParams& p         [[buffer(4)]],
                                         uint tg  [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= p.num_rows) return;
    const uint H = p.hidden_size;
    const uint E = p.num_experts;
    const uint vec_w = H >> 3;
    threadgroup int s_row[8];
    if (tid < 8u) {
        const uint i = t * 8u + tid;
        const int eid = expert_ids[i];
        s_row[tid] = (eid >= 0 && uint(eid) < E) ? inv_perm[i] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const ushort* rp[8];
    _Pragma("clang loop unroll(full)")
    for (uint k = 0u; k < 8u; ++k) {
        const int rk = s_row[k];
        rp[k] = (rk >= 0) ? (y_sorted + ulong(uint(rk)) * H) : nullptr;
    }
    device ushort* out_row = out_moe + ulong(t) * H;
    for (uint c = tid; c < vec_w; c += 96u) {
        const uint c8 = c << 3;
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < 8u; ++k) {
            if (rp[k] != nullptr) {
                const uint4 yv = *(device const uint4*)(rp[k] + c8);
                float4 a0, a1;
                bf_unpack8_f4(yv, a0, a1);
                s0 += a0;
                s1 += a1;
            }
        }
        *(device uint4*)(out_row + c8) = uint4(
            bf_pack2(s0.x, s0.y), bf_pack2(s0.z, s0.w),
            bf_pack2(s1.x, s1.y), bf_pack2(s1.z, s1.w));
    }
}

// ============================================================================
// 6b. Lossless `2^k` Range-Guarded `half` NAX Grouped NVFP4 Prefill (`T >= 64`):
//     - `ink_moe_gather_x_sorted_f16`: single-pass register-buffered BF16 -> `half` + `row_scales`
//     - `nv_moe_nax_gu_f16_m{32,64}`: `BN = 64` inter cols (`grid_x_gu = 18` -> halves `x_sorted` reads!),
//       software-pipelined `raw_u` / `raw_g_nxt` prefetch across `op.run`, pure-`half2` `nv_decode_block16_to_half`,
//       `2x` `sA` reuse across `ct_g` & `ct_u`, ZERO epilogue barriers & ZERO `C_f32` TG SRAM!
//     - `nv_moe_nax_dn_f16_m{32,64}`: software-pipelined `device half x threadgroup half -> float` + `cb.store`!
//     - `ink_moe_combine_prefill_f16`: 128-bit `uint4` `half` combine (`* 16.0f` -> `bfloat` `out_moe`)!
// ============================================================================
inline uint4 ink_pack8_bf16_to_half(uint4 bv, float inv_s, bool safe_finite) {
    if (safe_finite) {
        const half2 h0 = half2(float2(as_type<bfloat2>(bv.x)) * inv_s);
        const half2 h1 = half2(float2(as_type<bfloat2>(bv.y)) * inv_s);
        const half2 h2 = half2(float2(as_type<bfloat2>(bv.z)) * inv_s);
        const half2 h3 = half2(float2(as_type<bfloat2>(bv.w)) * inv_s);
        return uint4(as_type<uint>(h0), as_type<uint>(h1), as_type<uint>(h2), as_type<uint>(h3));
    }
    uint out[4];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        const float a0 = bf_lo(bv[j]) * inv_s;
        const float a1 = bf_hi(bv[j]) * inv_s;
        const half  h0 = ink_isnan(a0) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a0, -65504.0f, 65504.0f));
        const half  h1 = ink_isnan(a1) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a1, -65504.0f, 65504.0f));
        out[j] = uint(as_type<ushort>(h0)) | (uint(as_type<ushort>(h1)) << 16);
    }
    return uint4(out[0], out[1], out[2], out[3]);
}

kernel void ink_moe_gather_x_sorted_f16(device const ushort*   x          [[buffer(0)]],
                                        device const int*      pairs      [[buffer(1)]],
                                        device const int*      off        [[buffer(2)]],
                                        device half*           x_sorted   [[buffer(3)]],
                                        device float*          row_scales [[buffer(4)]],
                                        constant MoeNaxParams& p          [[buffer(5)]],
                                        uint tg   [[threadgroup_position_in_grid]],
                                        uint sg   [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg * 8u + sg;
    const uint valid_pairs = uint(off[p.num_experts]);
    if (s >= valid_pairs) return;
    const uint H     = p.hidden_size;
    const uint k8    = H >> 3;
    const uint tok   = uint(pairs[s]) / p.topk;
    const bool x_a16 = ((ulong(x) & 15ul) == 0ul) && ((H & 7u) == 0u);
    device const ushort* src = x + ulong(tok) * H;
    device uint4*        dst = (device uint4*)(x_sorted + ulong(s) * H);

    float lmax = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        const uint4 v = bf_load8(src + (c << 3), x_a16);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            lmax = max(lmax, max(fabs(bf_lo(v[j])), fabs(bf_hi(v[j]))));
        }
    }
    const float  amax   = simd_max(lmax);
    const float2 sc     = ink_bf16_half_row_scale(amax);
    const bool   finite = ink_isfinite(amax);
    if (lane == 0u) row_scales[s] = sc.x;
    for (uint c = lane; c < k8; c += 32u) {
        dst[c] = ink_pack8_bf16_to_half(bf_load8(src + (c << 3), x_a16), sc.y, finite);
    }
}

// ============================================================================
// 7. W4A4 `fouroversix_mae` Activation Quantizer Kernel (§1.2.C G0 Parity Test)
// ============================================================================
kernel void nv_w4a4_fouroversix_quant(device const ushort* x_bf16  [[buffer(0)]],
                                      device float*        xq_out  [[buffer(1)]],
                                      device float*        outer_o [[buffer(2)]],
                                      constant uint2&      dims    [[buffer(3)]], // .x = R, .y = K (multiple of 16)
                                      uint tg   [[threadgroup_position_in_grid]],
                                      uint tid  [[thread_index_in_threadgroup]],
                                      uint tgs  [[threads_per_threadgroup]],
                                      uint sg   [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup float s_max[32];
    const uint r = tg;
    const uint K = dims.y;
    if (r >= dims.x) return;

    device const ushort* xr = x_bf16 + ulong(r) * K;
    float lmax = 0.0f;
    for (uint c = tid; c < K; c += tgs) {
        lmax = max(lmax, fabs(bf2f(xr[c])));
    }
    lmax = simd_max(lmax);
    if (lane == 0u) s_max[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    for (uint j = 0u; j < nsg; ++j) amax = max(amax, s_max[j]);

    const uint nblk = K / 16u;
    for (uint b = tid; b < nblk; b += tgs) {
        float v[16], xq[16];
        for (uint j = 0u; j < 16u; ++j) v[j] = bf2f(xr[b * 16u + j]);
        float outer = 0.0f;
        nvfp4_fouroversix_block16(v, amax, xq, outer);
        for (uint j = 0u; j < 16u; ++j) xq_out[ulong(r) * K + b * 16u + j] = xq[j];
        if (b == 0u) outer_o[r] = outer;
    }
}

// ============================================================================
// 8. v0.7.0 Hybrid 4KiB/6KiB-SRAM + Zero-Barrier `win_cnt<=2` + `half4` Weights
//    Exact (`0`-Bit-Diff vs `R=1`) `R=2..16` Union NVFP4 MoE (`w13 + SiTU` & `w2 + TAIL=1`)
//    - `half4` unpacked FP4 E2M1 weights: lossless (all 16 E2M1 values exact in FP16), halves
//      weight VGPRs (`32 -> 16`) with 0 bit diffs vs `R=1`!
//    - `win_cnt == 1` (and optionally `2`): ZERO TG SRAM staging & ZERO barriers (beats Legacy
//      by +4.6% on sparse `Unif` unions!).
//    - `win_cnt >= 3`: `s_buf[256]` (4.0 KiB -> 8 TGs/core = 32/32 SGs/core!) or `s_buf[384]`
//      (6.0 KiB -> fewer barriers), with `s_moe_flat` ALIASED inside `s_buf` in `w2` (`4.0 KiB` total!),
//      power-of-2 shift/mask staging (0 integer divides!), and uniform `q < win_cnt` skip!
// ============================================================================
inline void nv_unpack8_h4(uint v, thread half4& w0, thread half4& w1) {
    const half2 c0 = as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12));
    const half2 c1 = as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8));
    const half2 c2 = as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4));
    const half2 c3 = as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u));
    w0 = half4(c0.x, c1.x, c2.x, c3.x);
    w1 = half4(c0.y, c1.y, c2.y, c3.y);
}

inline float nv_dot16_h4(half4 w0, half4 w1, half4 w2, half4 w3, float sc,
                         float4 xa0, float4 xa1, float4 xb0, float4 xb1, float acc) {
    float4 p = float4(w0) * xa0;
    p = fma(float4(w1), xa1, p);
    p = fma(float4(w2), xb0, p);
    p = fma(float4(w3), xb1, p);
    return fma((p.x + p.y) + (p.z + p.w), sc, acc);
}

template <int Q>
inline void nv_w13_union_lg8_direct(device const ushort* x,
                                    device const float*  expert_wts,
                                    float gs_g, float gs_u,
                                    ulong packed_m, uint4 packed_p, uint win_cnt,
                                    device const uchar*  wg,
                                    device const uchar*  wu,
                                    device const uchar*  sgp,
                                    device const uchar*  sup,
                                    device ushort*       mid_out,
                                    uint H, uint I, uint nc32, uint r, uint li, bool r_ok,
                                    bool x_a16, bool w_a16, bool s_even,
                                    float gate_cap, float up_cap) {
    if (!r_ok) return;
    float ag[Q], au[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    for (uint c = li; c < nc32; c += NV_LG8) {
        const uint   bo   = c * 16u;
        const uint   so   = c * 2u;
        const uint4  wg4  = nv_load_w16(wg + bo, w_a16);
        const uint4  wu4  = nv_load_w16(wu + bo, w_a16);
        const ushort sg2  = nv_load_s2(sgp + so, s_even);
        const ushort su2  = nv_load_s2(sup + so, s_even);
        const float  scg0 = nv_e4m3_scale_folded(sg2 & 0xFFu);
        const float  scg1 = nv_e4m3_scale_folded(sg2 >> 8);
        const float  scu0 = nv_e4m3_scale_folded(su2 & 0xFFu);
        const float  scu1 = nv_e4m3_scale_folded(su2 >> 8);
        const uint   k32  = c * 32u;

        half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
        float4 xa0, xa1, xb0, xb1;
        nv_unpack8_h4(wg4.x, wg0, wg1); nv_unpack8_h4(wg4.y, wg2, wg3);
        nv_unpack8_h4(wu4.x, wu0, wu1); nv_unpack8_h4(wu4.y, wu2, wu3);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                device const ushort* xm = x + ulong(nv_unpack_m16(packed_m, q)) * H + k32;
                bf_unpack8_f4(bf_load8(xm + 0u, x_a16), xa0, xa1);
                bf_unpack8_f4(bf_load8(xm + 8u, x_a16), xb0, xb1);
                ag[q] = nv_dot16_h4(wg0, wg1, wg2, wg3, scg0, xa0, xa1, xb0, xb1, ag[q]);
                au[q] = nv_dot16_h4(wu0, wu1, wu2, wu3, scu0, xa0, xa1, xb0, xb1, au[q]);
            }
        }
        nv_unpack8_h4(wg4.z, wg0, wg1); nv_unpack8_h4(wg4.w, wg2, wg3);
        nv_unpack8_h4(wu4.z, wu0, wu1); nv_unpack8_h4(wu4.w, wu2, wu3);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                device const ushort* xm = x + ulong(nv_unpack_m16(packed_m, q)) * H + k32;
                bf_unpack8_f4(bf_load8(xm + 16u, x_a16), xa0, xa1);
                bf_unpack8_f4(bf_load8(xm + 24u, x_a16), xb0, xb1);
                ag[q] = nv_dot16_h4(wg0, wg1, wg2, wg3, scg1, xa0, xa1, xb0, xb1, ag[q]);
                au[q] = nv_dot16_h4(wu0, wu1, wu2, wu3, scu1, xa0, xa1, xb0, xb1, au[q]);
            }
        }
    }

    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint  u    = nc32 * 2u;
        const uint2 w_g  = nv_load_w8(wg + u * 8u, false);
        const uint2 w_u  = nv_load_w8(wu + u * 8u, false);
        const float sc_g = nv_e4m3_scale_folded(sgp[u]);
        const float sc_u = nv_e4m3_scale_folded(sup[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const uint  m  = nv_unpack_m16(packed_m, q);
                const uint4 x0 = bf_load8(x + ulong(m) * H + u * 16u,      x_a16);
                const uint4 x1 = bf_load8(x + ulong(m) * H + u * 16u + 8u, x_a16);
                ag[q] = nv_dot16_u2(w_g, sc_g, x0, x1, ag[q]);
                au[q] = nv_dot16_u2(w_u, sc_u, x0, x1, au[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        if (uint(q) < win_cnt) {
            ag[q] = nv_reduce8(ag[q]);
            au[q] = nv_reduce8(au[q]);
        }
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                mid_out[pi * I + r] = ink_situ_bf16(ag[q] * gs_g, au[q] * gs_u, expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <int Q, uint STEP_C>
inline void nv_w13_union_lg8_hyb(device const ushort* x,
                                 device const float*  expert_wts,
                                 float gs_g, float gs_u,
                                 ulong packed_m, uint4 packed_p, uint win_cnt,
                                 device const uchar*  wg,
                                 device const uchar*  wu,
                                 device const uchar*  sgp,
                                 device const uchar*  sup,
                                 device ushort*       mid_out,
                                 threadgroup uint4*   s_buf,
                                 uint H, uint I, uint nc32, uint r, uint tid, uint li, bool r_ok,
                                 bool x_a16, bool w_a16, bool s_even,
                                 float gate_cap, float up_cap) {
    float ag[Q], au[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    constexpr uint ROW_STRIDE = STEP_C * 4u;
    constexpr bool POW2_ST    = ((ROW_STRIDE & (ROW_STRIDE - 1u)) == 0u);
    constexpr uint SHIFT_ST   = (ROW_STRIDE == 32u) ? 5u : ((ROW_STRIDE == 64u) ? 6u : ((ROW_STRIDE == 128u) ? 7u : ((ROW_STRIDE == 256u) ? 8u : 0u)));
    constexpr uint MASK_ST    = POW2_ST ? (ROW_STRIDE - 1u) : 0u;

    for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
        const uint blk_c  = min(STEP_C, nc32 - c0);
        const uint blk_u4 = blk_c * 4u;
        if constexpr (POW2_ST) {
            const uint tot_s = win_cnt * ROW_STRIDE;
            for (uint idx = tid; idx < tot_s; idx += 128u) {
                const uint q   = idx >> SHIFT_ST;
                const uint u4i = idx & MASK_ST;
                if (u4i < blk_u4) {
                    const uint m = nv_unpack_m16(packed_m, int(q));
                    s_buf[idx] = bf_load8(x + ulong(m) * H + (c0 * 4u + u4i) * 8u, x_a16);
                }
            }
        } else {
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 128u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint m   = nv_unpack_m16(packed_m, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(x + ulong(m) * H + (c0 * 4u + u4i) * 8u, x_a16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_ok) {
            for (uint c_loc = li; c_loc < blk_c; c_loc += NV_LG8) {
                const uint   c    = c0 + c_loc;
                const uint   bo   = c * 16u;
                const uint   so   = c * 2u;
                const uint4  wg4  = nv_load_w16(wg + bo, w_a16);
                const uint4  wu4  = nv_load_w16(wu + bo, w_a16);
                const ushort sg2  = nv_load_s2(sgp + so, s_even);
                const ushort su2  = nv_load_s2(sup + so, s_even);
                const float  scg0 = nv_e4m3_scale_folded(sg2 & 0xFFu);
                const float  scg1 = nv_e4m3_scale_folded(sg2 >> 8);
                const float  scu0 = nv_e4m3_scale_folded(su2 & 0xFFu);
                const float  scu1 = nv_e4m3_scale_folded(su2 >> 8);
                half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
                float4 xa0, xa1, xb0, xb1;

                nv_unpack8_h4(wg4.x, wg0, wg1); nv_unpack8_h4(wg4.y, wg2, wg3);
                nv_unpack8_h4(wu4.x, wu0, wu1); nv_unpack8_h4(wu4.y, wu2, wu3);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    if (uint(q) < win_cnt) {
                        threadgroup const uint4* xp = s_buf + uint(q) * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(xp[0], xa0, xa1); bf_unpack8_f4(xp[1], xb0, xb1);
                        ag[q] = nv_dot16_h4(wg0, wg1, wg2, wg3, scg0, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv_dot16_h4(wu0, wu1, wu2, wu3, scu0, xa0, xa1, xb0, xb1, au[q]);
                    }
                }
                nv_unpack8_h4(wg4.z, wg0, wg1); nv_unpack8_h4(wg4.w, wg2, wg3);
                nv_unpack8_h4(wu4.z, wu0, wu1); nv_unpack8_h4(wu4.w, wu2, wu3);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    if (uint(q) < win_cnt) {
                        threadgroup const uint4* xp = s_buf + uint(q) * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(xp[2], xa0, xa1); bf_unpack8_f4(xp[3], xb0, xb1);
                        ag[q] = nv_dot16_h4(wg0, wg1, wg2, wg3, scg1, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv_dot16_h4(wu0, wu1, wu2, wu3, scu1, xa0, xa1, xb0, xb1, au[q]);
                    }
                }
            }
        }
        if (c0 + STEP_C < nc32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r_ok) return;
    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint  u    = nc32 * 2u;
        const uint2 w_g  = nv_load_w8(wg + u * 8u, false);
        const uint2 w_u  = nv_load_w8(wu + u * 8u, false);
        const float sc_g = nv_e4m3_scale_folded(sgp[u]);
        const float sc_u = nv_e4m3_scale_folded(sup[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const uint  m  = nv_unpack_m16(packed_m, q);
                const uint4 x0 = bf_load8(x + ulong(m) * H + u * 16u,      x_a16);
                const uint4 x1 = bf_load8(x + ulong(m) * H + u * 16u + 8u, x_a16);
                ag[q] = nv_dot16_u2(w_g, sc_g, x0, x1, ag[q]);
                au[q] = nv_dot16_u2(w_u, sc_u, x0, x1, au[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        if (uint(q) < win_cnt) {
            ag[q] = nv_reduce8(ag[q]);
            au[q] = nv_reduce8(au[q]);
        }
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                mid_out[pi * I + r] = ink_situ_bf16(ag[q] * gs_g, au[q] * gs_u, expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <uint MAX_W, uint SBUF_U4, bool DIRECT_Q2>
inline void nv_moe_w13_situ_union_hyb_impl(device const ushort*   x,
                                           device const float*    expert_wts,
                                           device const uchar*    union_buf,
                                           device const uchar*    w13,
                                           device const uchar*    s13,
                                           device const float*    amax13,
                                           device ushort*         mid_out,
                                           threadgroup uint4*     s_buf,
                                           constant MoeSimtParams& p,
                                           uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint  r         = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint  li        = lane & 7u;
    const bool  r_ok      = (r < I);
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);

    constexpr uint STEP_Q2 = (SBUF_U4 >= 512u) ? 64u : 32u;
    constexpr uint STEP_Q3 = (SBUF_U4 >= 512u) ? 32u : 16u;
    constexpr uint STEP_Q4 = (SBUF_U4 >= 512u) ? 32u : 16u;
    constexpr uint STEP_Q8 = (SBUF_U4 >= 512u) ? 16u : 8u;

    while (m_rem != 0u) {
        ulong packed_m;
        uint4 packed_p;
        uint  win_cnt;
        nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
        if (win_cnt == 1u) {
            nv_w13_union_lg8_direct<1>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if (win_cnt == 2u) {
            if constexpr (DIRECT_Q2) {
                nv_w13_union_lg8_direct<2>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            } else {
                nv_w13_union_lg8_hyb<2, STEP_Q2>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
            }
        } else if (win_cnt == 3u) {
            nv_w13_union_lg8_hyb<3, STEP_Q3>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if (win_cnt <= 4u || MAX_W <= 4u) {
            nv_w13_union_lg8_hyb<4, STEP_Q4>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else {
            nv_w13_union_lg8_hyb<8, STEP_Q8>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc32, r, tid, li, r_ok, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        }
        if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_NV_W13_HYB(NAME, MAX_W, SBUF_U4, DIRECT_Q2)                                       \
kernel void NAME(device const ushort*   x          [[buffer(0)]],                                \
                 device const float*    expert_wts [[buffer(1)]],                                \
                 device const uchar*    union_buf  [[buffer(2)]],                                \
                 device const uchar*    w13        [[buffer(3)]],                                \
                 device const uchar*    s13        [[buffer(4)]],                                \
                 device const float*    amax13     [[buffer(5)]],                                \
                 device ushort*         mid_out    [[buffer(6)]],                                \
                 constant MoeSimtParams& p         [[buffer(7)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_buf[SBUF_U4];                                                            \
    nv_moe_w13_situ_union_hyb_impl<MAX_W, SBUF_U4, DIRECT_Q2>(                                   \
        x, expert_wts, union_buf, w13, s13, amax13, mid_out, s_buf, p, tg, tid, sg, lane);       \
}

DEFINE_NV_W13_HYB(nv_moe_w13_situ_union_ztg_r4, 4u, 256u, false)
DEFINE_NV_W13_HYB(nv_moe_w13_situ_union_ztg_r8, 8u, 256u, false)

template <int Q>
inline void nv_w2_union_lg8_direct(device const ushort*            mid_in,
                                   uint4                           packed_p,
                                   uint                            win_cnt,
                                   device const uchar*             wr,
                                   device const uchar*             sr,
                                   float                           gs2,
                                   coherent(device) device ushort* y_pair,
                                   uint H, uint I, uint nc32, uint n, uint li, bool n_ok,
                                   bool m_a16, bool w_a16, bool s_even) {
    if (!n_ok) return;
    float acc[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    for (uint c = li; c < nc32; c += NV_LG8) {
        const uint4  w4  = nv_load_w16(wr + c * 16u, w_a16);
        const ushort s16 = nv_load_s2(sr + c * 2u, s_even);
        const float  sc0 = nv_e4m3_scale_folded(s16 & 0xFFu);
        const float  sc1 = nv_e4m3_scale_folded(s16 >> 8);
        const uint   k32 = c * 32u;
        half4 w0, w1, w2v, w3v;
        float4 ha0, ha1, hb0, hb1;

        nv_unpack8_h4(w4.x, w0, w1); nv_unpack8_h4(w4.y, w2v, w3v);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                device const ushort* mr = mid_in + ulong(nv_unpack_p16(packed_p, q)) * I + k32;
                bf_unpack8_f4(bf_load8(mr + 0u, m_a16), ha0, ha1);
                bf_unpack8_f4(bf_load8(mr + 8u, m_a16), hb0, hb1);
                acc[q] = nv_dot16_h4(w0, w1, w2v, w3v, sc0, ha0, ha1, hb0, hb1, acc[q]);
            }
        }
        nv_unpack8_h4(w4.z, w0, w1); nv_unpack8_h4(w4.w, w2v, w3v);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                device const ushort* mr = mid_in + ulong(nv_unpack_p16(packed_p, q)) * I + k32;
                bf_unpack8_f4(bf_load8(mr + 16u, m_a16), ha0, ha1);
                bf_unpack8_f4(bf_load8(mr + 24u, m_a16), hb0, hb1);
                acc[q] = nv_dot16_h4(w0, w1, w2v, w3v, sc1, ha0, ha1, hb0, hb1, acc[q]);
            }
        }
    }

    if (((I & 16u) != 0u) && (li == 0u)) {
        const uint  u  = nc32 * 2u;
        const uint2 wv = nv_load_w8(wr + u * 8u, false);
        const float sc = nv_e4m3_scale_folded(sr[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const uint  pr = nv_unpack_p16(packed_p, q);
                const uint4 h0 = bf_load8(mid_in + ulong(pr) * I + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mid_in + ulong(pr) * I + u * 16u + 8u, m_a16);
                acc[q] = nv_dot16_u2(wv, sc, h0, h1, acc[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        if (uint(q) < win_cnt) acc[q] = nv_reduce8(acc[q]);
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                y_pair[pi * H + n] = f2bf(acc[q] * gs2);
            }
        }
    }
}

template <int Q, uint STEP_C>
inline void nv_w2_union_lg8_hyb(device const ushort*            mid_in,
                                uint4                           packed_p,
                                uint                            win_cnt,
                                device const uchar*             wr,
                                device const uchar*             sr,
                                float                           gs2,
                                coherent(device) device ushort* y_pair,
                                threadgroup uint4*              s_buf,
                                uint H, uint I, uint nc32, uint n, uint tid, uint li, bool n_ok,
                                bool m_a16, bool w_a16, bool s_even) {
    float acc[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    constexpr uint ROW_STRIDE = STEP_C * 4u;
    constexpr bool POW2_ST    = ((ROW_STRIDE & (ROW_STRIDE - 1u)) == 0u);
    constexpr uint SHIFT_ST   = (ROW_STRIDE == 32u) ? 5u : ((ROW_STRIDE == 64u) ? 6u : ((ROW_STRIDE == 128u) ? 7u : ((ROW_STRIDE == 256u) ? 8u : 0u)));
    constexpr uint MASK_ST    = POW2_ST ? (ROW_STRIDE - 1u) : 0u;

    for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
        const uint blk_c  = min(STEP_C, nc32 - c0);
        const uint blk_u4 = blk_c * 4u;
        if constexpr (POW2_ST) {
            const uint tot_s = win_cnt * ROW_STRIDE;
            for (uint idx = tid; idx < tot_s; idx += 128u) {
                const uint q   = idx >> SHIFT_ST;
                const uint u4i = idx & MASK_ST;
                if (u4i < blk_u4) {
                    const uint pr = nv_unpack_p16(packed_p, int(q));
                    s_buf[idx] = bf_load8(mid_in + ulong(pr) * I + (c0 * 4u + u4i) * 8u, m_a16);
                }
            }
        } else {
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 128u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint pr  = nv_unpack_p16(packed_p, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(mid_in + ulong(pr) * I + (c0 * 4u + u4i) * 8u, m_a16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_ok) {
            for (uint c_loc = li; c_loc < blk_c; c_loc += NV_LG8) {
                const uint   c   = c0 + c_loc;
                const uint4  w4  = nv_load_w16(wr + c * 16u, w_a16);
                const ushort s16 = nv_load_s2(sr + c * 2u, s_even);
                const float  sc0 = nv_e4m3_scale_folded(s16 & 0xFFu);
                const float  sc1 = nv_e4m3_scale_folded(s16 >> 8);
                half4 w0, w1, w2v, w3v;
                float4 ha0, ha1, hb0, hb1;

                nv_unpack8_h4(w4.x, w0, w1); nv_unpack8_h4(w4.y, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    if (uint(q) < win_cnt) {
                        threadgroup const uint4* hp = s_buf + uint(q) * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(hp[0], ha0, ha1); bf_unpack8_f4(hp[1], hb0, hb1);
                        acc[q] = nv_dot16_h4(w0, w1, w2v, w3v, sc0, ha0, ha1, hb0, hb1, acc[q]);
                    }
                }
                nv_unpack8_h4(w4.z, w0, w1); nv_unpack8_h4(w4.w, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    if (uint(q) < win_cnt) {
                        threadgroup const uint4* hp = s_buf + uint(q) * ROW_STRIDE + 4u * c_loc;
                        bf_unpack8_f4(hp[2], ha0, ha1); bf_unpack8_f4(hp[3], hb0, hb1);
                        acc[q] = nv_dot16_h4(w0, w1, w2v, w3v, sc1, ha0, ha1, hb0, hb1, acc[q]);
                    }
                }
            }
        }
        if (c0 + STEP_C < nc32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!n_ok) return;
    if (((I & 16u) != 0u) && (li == 0u)) {
        const uint  u  = nc32 * 2u;
        const uint2 wv = nv_load_w8(wr + u * 8u, false);
        const float sc = nv_e4m3_scale_folded(sr[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const uint  pr = nv_unpack_p16(packed_p, q);
                const uint4 h0 = bf_load8(mid_in + ulong(pr) * I + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mid_in + ulong(pr) * I + u * 16u + 8u, m_a16);
                acc[q] = nv_dot16_u2(wv, sc, h0, h1, acc[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        if (uint(q) < win_cnt) acc[q] = nv_reduce8(acc[q]);
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                y_pair[pi * H + n] = f2bf(acc[q] * gs2);
            }
        }
    }
}

template <uint MAX_W, uint SBUF_U4, bool DIRECT_Q2>
inline void nv_moe_w2_union_hyb_impl(device const ushort*            mid_in,
                                     device const uchar*             union_buf,
                                     device const uchar*             w2,
                                     device const uchar*             s2,
                                     device const float*             amax2,
                                     coherent(device) device ushort* y_pair,
                                     device atomic_uint*             tile_ctr,
                                     device const int*               expert_ids,
                                     device ushort*                  out_moe,
                                     device const ushort*            sconv_w,
                                     device ushort*                  conv_ring,
                                     device const ushort*            attn_out,
                                     device ushort*                  blocks,
                                     device ushort*                  partial,
                                     constant MoeSimtParams&         p,
                                     threadgroup uint*               s_last,
                                     threadgroup uint4*              s_buf,
                                     uint2 tg, uint tid, uint sg, uint lane) {
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (tg.y * 16u >= H) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n0    = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;
    const bool n_ok  = (n0 < H);

    constexpr uint STEP_Q2 = (SBUF_U4 >= 512u) ? 64u : 32u;
    constexpr uint STEP_Q3 = (SBUF_U4 >= 512u) ? 32u : 16u;
    constexpr uint STEP_Q4 = (SBUF_U4 >= 512u) ? 32u : 16u;
    constexpr uint STEP_Q8 = (SBUF_U4 >= 512u) ? 16u : 8u;

    if (tg.x < u_cnt) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
        if (m_rem != 0u && e < p.num_experts) {
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + min(n0, H - 1u);
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);

            while (m_rem != 0u) {
                ulong packed_m;
                uint4 packed_p;
                uint  win_cnt;
                nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u) {
                    nv_w2_union_lg8_direct<1>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, H, I, nc32, n0, li, n_ok, m_a16, w_a16, s_even);
                } else if (win_cnt == 2u) {
                    if constexpr (DIRECT_Q2) {
                        nv_w2_union_lg8_direct<2>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, H, I, nc32, n0, li, n_ok, m_a16, w_a16, s_even);
                    } else {
                        nv_w2_union_lg8_hyb<2, STEP_Q2>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n0, tid, li, n_ok, m_a16, w_a16, s_even);
                    }
                } else if (win_cnt == 3u) {
                    nv_w2_union_lg8_hyb<3, STEP_Q3>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n0, tid, li, n_ok, m_a16, w_a16, s_even);
                } else if (win_cnt <= 4u || MAX_W <= 4u) {
                    nv_w2_union_lg8_hyb<4, STEP_Q4>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n0, tid, li, n_ok, m_a16, w_a16, s_even);
                } else {
                    nv_w2_union_lg8_hyb<8, STEP_Q8>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, s_buf, H, I, nc32, n0, tid, li, n_ok, m_a16, w_a16, s_even);
                }
                if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    // Alias `s_moe_flat[256]` (512 B) inside `s_buf` (`4.0 KiB` total TG SRAM -> 8 TGs/core = 100% occupancy!)
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf;
    const uint R         = min(p.num_rows, 16u);
    const uint K         = p.topk;
    const uint E         = p.num_experts;
    const uint c_loc     = tid & 15u;
    const uint r_grp     = tid >> 4;
    const uint c         = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[16];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

#define DEFINE_NV_W2_HYB(NAME, MAX_W, SBUF_U4, DIRECT_Q2)                                        \
kernel void NAME(device const ushort*            mid_in     [[buffer(0)]],                       \
                 device const uchar*             union_buf  [[buffer(1)]],                       \
                 device const uchar*             w2         [[buffer(2)]],                       \
                 device const uchar*             s2         [[buffer(3)]],                       \
                 device const float*             amax2      [[buffer(4)]],                       \
                 coherent(device) device ushort* y_pair     [[buffer(5)]],                       \
                 device atomic_uint*             tile_ctr   [[buffer(6)]],                       \
                 device const int*               expert_ids [[buffer(7)]],                       \
                 device ushort*                  out_moe    [[buffer(8)]],                       \
                 device const ushort*            sconv_w    [[buffer(9)]],                       \
                 device ushort*                  conv_ring  [[buffer(10)]],                      \
                 device const ushort*            attn_out   [[buffer(11)]],                      \
                 device ushort*                  blocks     [[buffer(12)]],                      \
                 device ushort*                  partial    [[buffer(13)]],                      \
                 constant MoeSimtParams&         p          [[buffer(14)]],                      \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint  s_last;                                                                    \
    threadgroup uint4 s_buf[SBUF_U4];                                                            \
    nv_moe_w2_union_hyb_impl<MAX_W, SBUF_U4, DIRECT_Q2>(                                         \
        mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr,                                      \
        expert_ids, out_moe, sconv_w, conv_ring, attn_out,                                       \
        blocks, partial, p, &s_last, s_buf, tg, tid, sg, lane);                                  \
}

DEFINE_NV_W2_HYB(nv_moe_w2_union_ztg_r4, 4u, 256u, false)
DEFINE_NV_W2_HYB(nv_moe_w2_union_ztg_r8, 8u, 256u, false)

// ============================================================================
// 9. v0.12.0 Zero-TG Zero-Barrier 1-Step-Prefetch Hoisted-float4 Exact Union MoE
//    STRICT 0-BIT-DIFF vs `R=1`:
//      - ZERO TG SRAM in `w13` (32/32 SGs/core!), ONLY 512 B `s_moe_flat` in `w2` (for TAIL=1)
//      - ZERO `threadgroup_barrier`s in the entire K-loop (eliminates 10–18 barriers/TG!)
//      - 1-step weight & scale prefetch + hoisted `float4` weights (0 `half->float` casts in `Q<=4` w13 & ALL `Q<=8` w2!)
//      - Hoisted aligned fast-path + precomputed `uint x_off[Q]`
// ============================================================================
inline float nv_dot16_f4(float4 w0, float4 w1, float4 w2, float4 w3, float sc,
                         float4 xa0, float4 xa1, float4 xb0, float4 xb1, float acc) {
    float4 p = w0 * xa0;
    p = fma(w1, xa1, p);
    p = fma(w2, xb0, p);
    p = fma(w3, xb1, p);
    return fma((p.x + p.y) + (p.z + p.w), sc, acc);
}

template <int Q, bool USE_F4 = true>
inline void nv_w13_union_v012_q(device const ushort* x,
                                device const float*  expert_wts,
                                float gs_g, float gs_u,
                                ulong packed_m, uint4 packed_p, uint win_cnt,
                                device const uchar*  wg,
                                device const uchar*  wu,
                                device const uchar*  sgp,
                                device const uchar*  sup,
                                device ushort*       mid_out,
                                uint H, uint I, uint nc32, uint r, uint li,
                                bool x_a16, bool w_a16, bool s_even,
                                float gate_cap, float up_cap) {
    float ag[Q], au[Q];
    uint  xm_u4[Q];
    const uint h_u4 = H >> 3;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = 0.0f; au[q] = 0.0f;
        xm_u4[q] = (uint(q) < win_cnt) ? (nv_unpack_m16(packed_m, q) * h_u4) : 0u;
    }

    if (x_a16 && w_a16 && s_even) {
        if (li < nc32) {
            uint4  wg4_cur = *(device const uint4*)(wg + li * 16u);
            uint4  wu4_cur = *(device const uint4*)(wu + li * 16u);
            ushort sg2_cur = *(device const ushort*)(sgp + li * 2u);
            ushort su2_cur = *(device const ushort*)(sup + li * 2u);
            device const uint4* x4 = (device const uint4*)x;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  wg4 = wg4_cur; const uint4  wu4 = wu4_cur;
                const ushort sg2 = sg2_cur; const ushort su2 = su2_cur;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    wg4_cur = *(device const uint4*)(wg + cn * 16u);
                    wu4_cur = *(device const uint4*)(wu + cn * 16u);
                    sg2_cur = *(device const ushort*)(sgp + cn * 2u);
                    su2_cur = *(device const ushort*)(sup + cn * 2u);
                }
                const float scg0 = nv_e4m3_scale_folded(sg2 & 0xFFu);
                const float scg1 = nv_e4m3_scale_folded(sg2 >> 8);
                const float scu0 = nv_e4m3_scale_folded(su2 & 0xFFu);
                const float scu1 = nv_e4m3_scale_folded(su2 >> 8);
                const uint c4 = c * 4u;
                float4 xa0, xa1, xb0, xb1;
                if constexpr (USE_F4) {
                    float4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
                    nv_unpack8_f4(wg4.x, wg0, wg1); nv_unpack8_f4(wg4.y, wg2, wg3);
                    nv_unpack8_f4(wu4.x, wu0, wu1); nv_unpack8_f4(wu4.y, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        if (Q <= 4 || uint(q) < win_cnt) {
                            const uint off = xm_u4[q] + c4;
                            bf_unpack8_f4(x4[off + 0u], xa0, xa1);
                            bf_unpack8_f4(x4[off + 1u], xb0, xb1);
                            ag[q] = nv_dot16_f4(wg0, wg1, wg2, wg3, scg0, xa0, xa1, xb0, xb1, ag[q]);
                            au[q] = nv_dot16_f4(wu0, wu1, wu2, wu3, scu0, xa0, xa1, xb0, xb1, au[q]);
                        }
                    }
                    nv_unpack8_f4(wg4.z, wg0, wg1); nv_unpack8_f4(wg4.w, wg2, wg3);
                    nv_unpack8_f4(wu4.z, wu0, wu1); nv_unpack8_f4(wu4.w, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        if (Q <= 4 || uint(q) < win_cnt) {
                            const uint off = xm_u4[q] + c4;
                            bf_unpack8_f4(x4[off + 2u], xa0, xa1);
                            bf_unpack8_f4(x4[off + 3u], xb0, xb1);
                            ag[q] = nv_dot16_f4(wg0, wg1, wg2, wg3, scg1, xa0, xa1, xb0, xb1, ag[q]);
                            au[q] = nv_dot16_f4(wu0, wu1, wu2, wu3, scu1, xa0, xa1, xb0, xb1, au[q]);
                        }
                    }
                } else {
                    half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
                    nv_unpack8_h4(wg4.x, wg0, wg1); nv_unpack8_h4(wg4.y, wg2, wg3);
                    nv_unpack8_h4(wu4.x, wu0, wu1); nv_unpack8_h4(wu4.y, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        if (uint(q) < win_cnt) {
                            const uint off = xm_u4[q] + c4;
                            bf_unpack8_f4(x4[off + 0u], xa0, xa1);
                            bf_unpack8_f4(x4[off + 1u], xb0, xb1);
                            ag[q] = nv_dot16_h4(wg0, wg1, wg2, wg3, scg0, xa0, xa1, xb0, xb1, ag[q]);
                            au[q] = nv_dot16_h4(wu0, wu1, wu2, wu3, scu0, xa0, xa1, xb0, xb1, au[q]);
                        }
                    }
                    nv_unpack8_h4(wg4.z, wg0, wg1); nv_unpack8_h4(wg4.w, wg2, wg3);
                    nv_unpack8_h4(wu4.z, wu0, wu1); nv_unpack8_h4(wu4.w, wu2, wu3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        if (uint(q) < win_cnt) {
                            const uint off = xm_u4[q] + c4;
                            bf_unpack8_f4(x4[off + 2u], xa0, xa1);
                            bf_unpack8_f4(x4[off + 3u], xb0, xb1);
                            ag[q] = nv_dot16_h4(wg0, wg1, wg2, wg3, scg1, xa0, xa1, xb0, xb1, ag[q]);
                            au[q] = nv_dot16_h4(wu0, wu1, wu2, wu3, scu1, xa0, xa1, xb0, xb1, au[q]);
                        }
                    }
                }
            }
        }
    } else {
        nv_w13_union_lg8_direct<Q>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt,
                                   wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, true,
                                   x_a16, w_a16, s_even, gate_cap, up_cap);
        return;
    }

    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint  u    = nc32 * 2u;
        const uint2 w_g  = nv_load_w8(wg + u * 8u, false);
        const uint2 w_u  = nv_load_w8(wu + u * 8u, false);
        const float sc_g = nv_e4m3_scale_folded(sgp[u]);
        const float sc_u = nv_e4m3_scale_folded(sup[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (Q <= 4 || uint(q) < win_cnt) {
                const uint  m  = nv_unpack_m16(packed_m, q);
                const uint4 x0 = bf_load8(x + ulong(m) * H + u * 16u,      x_a16);
                const uint4 x1 = bf_load8(x + ulong(m) * H + u * 16u + 8u, x_a16);
                ag[q] = nv_dot16_u2(w_g, sc_g, x0, x1, ag[q]);
                au[q] = nv_dot16_u2(w_u, sc_u, x0, x1, au[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        if (Q <= 4 || uint(q) < win_cnt) {
            ag[q] = nv_reduce8(ag[q]);
            au[q] = nv_reduce8(au[q]);
        }
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (Q <= 4 || uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                mid_out[pi * I + r] = ink_situ_bf16(ag[q] * gs_g, au[q] * gs_u, expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w13_situ_union_v012_impl(device const ushort*   x,
                                            device const float*    expert_wts,
                                            device const uchar*    union_buf,
                                            device const uchar*    w13,
                                            device const uchar*    s13,
                                            device const float*    amax13,
                                            device ushort*         mid_out,
                                            constant MoeSimtParams& p,
                                            uint2 tg, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    const uint r = tg.y * 16u + sg * 4u + (lane >> 3);
    if (m_rem == 0u || e >= p.num_experts || r >= I) return;

    const uint  li        = lane & 7u;
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);

    while (m_rem != 0u) {
        ulong packed_m;
        uint4 packed_p;
        uint  win_cnt;
        nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
        if (win_cnt == 1u) {
            nv_w13_union_v012_q<1, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, 1u, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if (win_cnt == 2u) {
            nv_w13_union_v012_q<2, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, 2u, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if (win_cnt == 3u) {
            nv_w13_union_v012_q<3, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, 3u, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else if (win_cnt == 4u || MAX_W <= 4u) {
            nv_w13_union_v012_q<4, true>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        } else {
            nv_w13_union_v012_q<8, false>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap);
        }
    }
}

#define DEFINE_NV_W13_V012(NAME, MAX_W)                                                          \
kernel void NAME(device const ushort*   x          [[buffer(0)]],                                \
                 device const float*    expert_wts [[buffer(1)]],                                \
                 device const uchar*    union_buf  [[buffer(2)]],                                \
                 device const uchar*    w13        [[buffer(3)]],                                \
                 device const uchar*    s13        [[buffer(4)]],                                \
                 device const float*    amax13     [[buffer(5)]],                                \
                 device ushort*         mid_out    [[buffer(6)]],                                \
                 constant MoeSimtParams& p         [[buffer(7)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    nv_moe_w13_situ_union_v012_impl<MAX_W>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, p, tg, sg, lane); \
}

DEFINE_NV_W13_V012(nv_moe_w13_situ_union_v012_r4, 4u)
DEFINE_NV_W13_V012(nv_moe_w13_situ_union_v012_r8, 8u)

template <int Q>
inline void nv_w2_union_v012_q(device const ushort*            mid_in,
                               uint4                           packed_p,
                               uint                            win_cnt,
                               device const uchar*             wr,
                               device const uchar*             sr,
                               float                           gs2,
                               coherent(device) device ushort* y_pair,
                               uint H, uint I, uint nc32, uint n, uint li,
                               bool m_a16, bool w_a16, bool s_even) {
    float acc[Q];
    uint  mp_u4[Q];
    const uint i_u4 = I >> 3;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        acc[q] = 0.0f;
        mp_u4[q] = (uint(q) < win_cnt) ? (nv_unpack_p16(packed_p, q) * i_u4) : 0u;
    }

    if (m_a16 && w_a16 && s_even) {
        if (li < nc32) {
            uint4  w4_cur  = *(device const uint4*)(wr + li * 16u);
            ushort s16_cur = *(device const ushort*)(sr + li * 2u);
            device const uint4* m4 = (device const uint4*)mid_in;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  w4  = w4_cur;
                const ushort s16 = s16_cur;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    w4_cur  = *(device const uint4*)(wr + cn * 16u);
                    s16_cur = *(device const ushort*)(sr + cn * 2u);
                }
                const float sc0 = nv_e4m3_scale_folded(s16 & 0xFFu);
                const float sc1 = nv_e4m3_scale_folded(s16 >> 8);
                const uint  c4  = c * 4u;
                float4 w0, w1, w2v, w3v, ha0, ha1, hb0, hb1;
                nv_unpack8_f4(w4.x, w0, w1); nv_unpack8_f4(w4.y, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    if (Q <= 4 || uint(q) < win_cnt) {
                        const uint off = mp_u4[q] + c4;
                        bf_unpack8_f4(m4[off + 0u], ha0, ha1);
                        bf_unpack8_f4(m4[off + 1u], hb0, hb1);
                        acc[q] = nv_dot16_f4(w0, w1, w2v, w3v, sc0, ha0, ha1, hb0, hb1, acc[q]);
                    }
                }
                nv_unpack8_f4(w4.z, w0, w1); nv_unpack8_f4(w4.w, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    if (Q <= 4 || uint(q) < win_cnt) {
                        const uint off = mp_u4[q] + c4;
                        bf_unpack8_f4(m4[off + 2u], ha0, ha1);
                        bf_unpack8_f4(m4[off + 3u], hb0, hb1);
                        acc[q] = nv_dot16_f4(w0, w1, w2v, w3v, sc1, ha0, ha1, hb0, hb1, acc[q]);
                    }
                }
            }
        }
    } else {
        nv_w2_union_lg8_direct<Q>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair,
                                  H, I, nc32, n, li, true, m_a16, w_a16, s_even);
        return;
    }

    if (((I & 16u) != 0u) && (li == 0u)) {
        const uint  u  = nc32 * 2u;
        const uint2 wv = nv_load_w8(wr + u * 8u, false);
        const float sc = nv_e4m3_scale_folded(sr[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (Q <= 4 || uint(q) < win_cnt) {
                const uint  pr = nv_unpack_p16(packed_p, q);
                const uint4 h0 = bf_load8(mid_in + ulong(pr) * I + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mid_in + ulong(pr) * I + u * 16u + 8u, m_a16);
                acc[q] = nv_dot16_u2(wv, sc, h0, h1, acc[q]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        if (Q <= 4 || uint(q) < win_cnt) acc[q] = nv_reduce8(acc[q]);
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (Q <= 4 || uint(q) < win_cnt) {
                const ulong pi = ulong(nv_unpack_p16(packed_p, q));
                y_pair[pi * H + n] = f2bf(acc[q] * gs2);
            }
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w2_union_v012_impl(device const ushort*            mid_in,
                                      device const uchar*             union_buf,
                                      device const uchar*             w2,
                                      device const uchar*             s2,
                                      device const float*             amax2,
                                      coherent(device) device ushort* y_pair,
                                      device atomic_uint*             tile_ctr,
                                      device const int*               expert_ids,
                                      device ushort*                  out_moe,
                                      device const ushort*            sconv_w,
                                      device ushort*                  conv_ring,
                                      device const ushort*            attn_out,
                                      device ushort*                  blocks,
                                      device ushort*                  partial,
                                      constant MoeSimtParams&         p,
                                      threadgroup uint*               s_last,
                                      threadgroup ushort*             s_moe_flat,
                                      uint2 tg, uint tid, uint sg, uint lane) {
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (tg.y * 16u >= H) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n0    = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;

    if (tg.x < u_cnt && n0 < H) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
        if (m_rem != 0u && e < p.num_experts) {
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + n0;
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);

            while (m_rem != 0u) {
                ulong packed_m;
                uint4 packed_p;
                uint  win_cnt;
                nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u) {
                    nv_w2_union_v012_q<1>(mid_in, packed_p, 1u, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even);
                } else if (win_cnt == 2u) {
                    nv_w2_union_v012_q<2>(mid_in, packed_p, 2u, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even);
                } else if (win_cnt == 3u) {
                    nv_w2_union_v012_q<3>(mid_in, packed_p, 3u, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even);
                } else if (win_cnt == 4u || MAX_W <= 4u) {
                    nv_w2_union_v012_q<4>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even);
                } else {
                    nv_w2_union_v012_q<8>(mid_in, packed_p, win_cnt, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even);
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    const uint R         = min(p.num_rows, 16u);
    const uint K         = p.topk;
    const uint E         = p.num_experts;
    const uint c_loc     = tid & 15u;
    const uint r_grp     = tid >> 4;
    const uint c         = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[16];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

#define DEFINE_NV_W2_V012(NAME, MAX_W)                                                           \
kernel void NAME(device const ushort*            mid_in     [[buffer(0)]],                       \
                 device const uchar*             union_buf  [[buffer(1)]],                       \
                 device const uchar*             w2         [[buffer(2)]],                       \
                 device const uchar*             s2         [[buffer(3)]],                       \
                 device const float*             amax2      [[buffer(4)]],                       \
                 coherent(device) device ushort* y_pair     [[buffer(5)]],                       \
                 device atomic_uint*             tile_ctr   [[buffer(6)]],                       \
                 device const int*               expert_ids [[buffer(7)]],                       \
                 device ushort*                  out_moe    [[buffer(8)]],                       \
                 device const ushort*            sconv_w    [[buffer(9)]],                       \
                 device ushort*                  conv_ring  [[buffer(10)]],                      \
                 device const ushort*            attn_out   [[buffer(11)]],                      \
                 device ushort*                  blocks     [[buffer(12)]],                      \
                 device ushort*                  partial    [[buffer(13)]],                      \
                 constant MoeSimtParams&         p          [[buffer(14)]],                      \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint   s_last;                                                                   \
    threadgroup ushort s_moe_flat[256];                                                          \
    nv_moe_w2_union_v012_impl<MAX_W>(                                                            \
        mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr,                                      \
        expert_ids, out_moe, sconv_w, conv_ring, attn_out,                                       \
        blocks, partial, p, &s_last, s_moe_flat, tg, tid, sg, lane);                             \
}

DEFINE_NV_W2_V012(nv_moe_w2_union_v012_r4, 4u)
DEFINE_NV_W2_V012(nv_moe_w2_union_v012_r8, 8u)

// ============================================================================
// 10. v0.13.0 c=1 NVFP4 R=1 (hoisted aligned P=1 & P=2) & R=5..8 98d Exact Union (Q=1..8 branchless!)
//     STRICT 0-BIT-DIFF vs `nv_moe_w13_situ_r1` / `nv_moe_w2_r1`!
// ============================================================================
kernel void nv_moe_w13_situ_r1_v013_p1(device const ushort*    x          [[buffer(0)]],
                                       device const int*       expert_ids [[buffer(1)]],
                                       device const float*     expert_wts [[buffer(2)]],
                                       device const uchar*     w13        [[buffer(3)]],
                                       device const uchar*     s13        [[buffer(4)]],
                                       device const float*     amax13     [[buffer(5)]],
                                       device ushort*          mid_out    [[buffer(6)]],
                                       constant MoeSimtParams& p          [[buffer(7)]],
                                       uint2 tg   [[threadgroup_position_in_grid]],
                                       uint  sg   [[simdgroup_index_in_threadgroup]],
                                       uint  nsg  [[simdgroups_per_threadgroup]],
                                       uint  lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid = expert_ids[slot];
    const uint H   = p.hidden_size;
    const uint I   = p.inter_size;
    const uint r   = tg.y * (nsg * 4u) + sg * 4u + (lane >> 3);
    const uint li  = lane & 7u;
    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (li == 0u && r < I) mid_out[ulong(slot) * I + r] = 0u;
        return;
    }
    if (r >= I) return;

    const bool  x_a16     = (p.flags & 4u) != 0u;
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const uint  e         = uint(eid);
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const ulong rg        = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;

    float ag = 0.0f, au = 0.0f;
    if (x_a16 && w_a16 && s_even) {
        if (li < nc32) {
            uint4  wg4 = *(device const uint4*)(wg + li * 16u);
            uint4  wu4 = *(device const uint4*)(wu + li * 16u);
            ushort sg2 = *(device const ushort*)(sgp + li * 2u);
            ushort su2 = *(device const ushort*)(sup + li * 2u);
            device const uint4* x4 = (device const uint4*)x;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  wg_c = wg4; const uint4  wu_c = wu4;
                const ushort sg_c = sg2; const ushort su_c = su2;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    wg4 = *(device const uint4*)(wg + cn * 16u);
                    wu4 = *(device const uint4*)(wu + cn * 16u);
                    sg2 = *(device const ushort*)(sgp + cn * 2u);
                    su2 = *(device const ushort*)(sup + cn * 2u);
                }
                const uint c4 = c * 4u;
                float4 xa0, xa1, xb0, xb1, w0, w1, w2v, w3v;
                bf_unpack8_f4(x4[c4 + 0u], xa0, xa1);
                bf_unpack8_f4(x4[c4 + 1u], xb0, xb1);
                nv_unpack8_f4(wg_c.x, w0, w1); nv_unpack8_f4(wg_c.y, w2v, w3v);
                ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg_c & 0xFFu), xa0, xa1, xb0, xb1, ag);
                nv_unpack8_f4(wu_c.x, w0, w1); nv_unpack8_f4(wu_c.y, w2v, w3v);
                au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su_c & 0xFFu), xa0, xa1, xb0, xb1, au);

                bf_unpack8_f4(x4[c4 + 2u], xa0, xa1);
                bf_unpack8_f4(x4[c4 + 3u], xb0, xb1);
                nv_unpack8_f4(wg_c.z, w0, w1); nv_unpack8_f4(wg_c.w, w2v, w3v);
                ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg_c >> 8), xa0, xa1, xb0, xb1, ag);
                nv_unpack8_f4(wu_c.z, w0, w1); nv_unpack8_f4(wu_c.w, w2v, w3v);
                au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su_c >> 8), xa0, xa1, xb0, xb1, au);
            }
        }
    } else {
        for (uint c = li; c < nc32; c += NV_LG8) {
            const uint4  wg4 = nv_load_w16(wg + c * 16u, w_a16);
            const uint4  wu4 = nv_load_w16(wu + c * 16u, w_a16);
            const ushort sg2 = nv_load_s2(sgp + c * 2u, s_even);
            const ushort su2 = nv_load_s2(sup + c * 2u, s_even);
            float4 xa0, xa1, xb0, xb1, w0, w1, w2v, w3v;
            bf_unpack8_f4(bf_load8(x + (4u * c + 0u) * 8u, x_a16), xa0, xa1);
            bf_unpack8_f4(bf_load8(x + (4u * c + 1u) * 8u, x_a16), xb0, xb1);
            nv_unpack8_f4(wg4.x, w0, w1); nv_unpack8_f4(wg4.y, w2v, w3v);
            ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 & 0xFFu), xa0, xa1, xb0, xb1, ag);
            nv_unpack8_f4(wu4.x, w0, w1); nv_unpack8_f4(wu4.y, w2v, w3v);
            au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 & 0xFFu), xa0, xa1, xb0, xb1, au);

            bf_unpack8_f4(bf_load8(x + (4u * c + 2u) * 8u, x_a16), xa0, xa1);
            bf_unpack8_f4(bf_load8(x + (4u * c + 3u) * 8u, x_a16), xb0, xb1);
            nv_unpack8_f4(wg4.z, w0, w1); nv_unpack8_f4(wg4.w, w2v, w3v);
            ag = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(sg2 >> 8), xa0, xa1, xb0, xb1, ag);
            nv_unpack8_f4(wu4.z, w0, w1); nv_unpack8_f4(wu4.w, w2v, w3v);
            au = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(su2 >> 8), xa0, xa1, xb0, xb1, au);
        }
    }
    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint4 x0 = bf_load8(x + u * 16u,      x_a16);
        const uint4 x1 = bf_load8(x + u * 16u + 8u, x_a16);
        ag = nv_dot16_u2(nv_load_w8(wg + u * 8u, false), nv_e4m3_scale_folded(sgp[u]), x0, x1, ag);
        au = nv_dot16_u2(nv_load_w8(wu + u * 8u, false), nv_e4m3_scale_folded(sup[u]), x0, x1, au);
    }
    ag = nv_reduce8(ag);
    au = nv_reduce8(au);
    if (li == 0u) {
        const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
        const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
        mid_out[ulong(slot) * I + r] = ink_situ_bf16(ag * gs_g, au * gs_u, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

kernel void nv_moe_w2_r1_v013(device const ushort*            mid_in     [[buffer(0)]],
                              device const int*               expert_ids [[buffer(1)]],
                              device const uchar*             w2         [[buffer(2)]],
                              device const uchar*             s2         [[buffer(3)]],
                              device const float*             amax2      [[buffer(4)]],
                              coherent(device) device ushort* y_pair     [[buffer(5)]],
                              device atomic_uint*             tile_ctr   [[buffer(6)]],
                              device ushort*                  out_moe    [[buffer(7)]],
                              device const ushort*            sconv_w    [[buffer(8)]],
                              device ushort*                  conv_ring  [[buffer(9)]],
                              device const ushort*            attn_out   [[buffer(10)]],
                              device ushort*                  blocks     [[buffer(11)]],
                              device ushort*                  partial    [[buffer(12)]],
                              constant MoeSimtParams&         p          [[buffer(13)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint  tid  [[thread_index_in_threadgroup]],
                              uint  sg   [[simdgroup_index_in_threadgroup]],
                              uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_last;
    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid = expert_ids[slot];
    const uint H   = p.hidden_size;
    const uint I   = p.inter_size;
    const uint g   = sg * 4u + (lane >> 3);
    const uint li  = lane & 7u;
    const uint n0  = tg.y * 32u + g * 2u;
    const uint n1  = n0 + 1u;

    if (eid >= 0 && uint(eid) < p.num_experts) {
        if (n0 < H) {
            const bool  m_a16  = (p.flags & 4u) != 0u;
            const bool  has1   = (n1 < H);
            const uint  e      = uint(eid);
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn0    = ulong(e) * H + n0;
            device const ushort* mr  = mid_in + ulong(slot) * I;
            device const uchar*  wr0 = w2 + rn0 * roww;
            device const uchar*  sr0 = s2 + rn0 * nb16;

            float acc0 = 0.0f, acc1 = 0.0f;
            if (m_a16 && w_a16 && s_even && has1) {
                if (li < nc32) {
                    device const uchar* wr1 = wr0 + roww;
                    device const uchar* sr1 = sr0 + nb16;
                    uint4  w0c = *(device const uint4*)(wr0 + li * 16u);
                    ushort s0c = *(device const ushort*)(sr0 + li * 2u);
                    uint4  w1c = *(device const uint4*)(wr1 + li * 16u);
                    ushort s1c = *(device const ushort*)(sr1 + li * 2u);
                    device const uint4* m4 = (device const uint4*)mr;
                    for (uint c = li; c < nc32; c += NV_LG8) {
                        const uint4  a_w0 = w0c, a_w1 = w1c;
                        const ushort a_s0 = s0c, a_s1 = s1c;
                        const uint cn = c + NV_LG8;
                        if (cn < nc32) {
                            w0c = *(device const uint4*)(wr0 + cn * 16u);
                            s0c = *(device const ushort*)(sr0 + cn * 2u);
                            w1c = *(device const uint4*)(wr1 + cn * 16u);
                            s1c = *(device const ushort*)(sr1 + cn * 2u);
                        }
                        const uint c4 = c * 4u;
                        float4 ha0, ha1, hb0, hb1, w0, w1, w2v, w3v;
                        bf_unpack8_f4(m4[c4 + 0u], ha0, ha1);
                        bf_unpack8_f4(m4[c4 + 1u], hb0, hb1);
                        nv_unpack8_f4(a_w0.x, w0, w1); nv_unpack8_f4(a_w0.y, w2v, w3v);
                        acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(a_s0 & 0xFFu), ha0, ha1, hb0, hb1, acc0);
                        nv_unpack8_f4(a_w1.x, w0, w1); nv_unpack8_f4(a_w1.y, w2v, w3v);
                        acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(a_s1 & 0xFFu), ha0, ha1, hb0, hb1, acc1);

                        bf_unpack8_f4(m4[c4 + 2u], ha0, ha1);
                        bf_unpack8_f4(m4[c4 + 3u], hb0, hb1);
                        nv_unpack8_f4(a_w0.z, w0, w1); nv_unpack8_f4(a_w0.w, w2v, w3v);
                        acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(a_s0 >> 8), ha0, ha1, hb0, hb1, acc0);
                        nv_unpack8_f4(a_w1.z, w0, w1); nv_unpack8_f4(a_w1.w, w2v, w3v);
                        acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(a_s1 >> 8), ha0, ha1, hb0, hb1, acc1);
                    }
                }
            } else {
                for (uint c = li; c < nc32; c += NV_LG8) {
                    const uint4  w4_0 = nv_load_w16(wr0 + c * 16u, w_a16);
                    const ushort s2_0 = nv_load_s2(sr0 + c * 2u, s_even);
                    const uint4  w4_1 = has1 ? nv_load_w16(wr0 + roww + c * 16u, w_a16) : uint4(0u);
                    const ushort s2_1 = has1 ? nv_load_s2(sr0 + nb16 + c * 2u, s_even) : 0u;
                    float4 ha0, ha1, hb0, hb1, w0, w1, w2v, w3v;
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 0u) * 8u, m_a16), ha0, ha1);
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 1u) * 8u, m_a16), hb0, hb1);
                    nv_unpack8_f4(w4_0.x, w0, w1); nv_unpack8_f4(w4_0.y, w2v, w3v);
                    acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_0 & 0xFFu), ha0, ha1, hb0, hb1, acc0);
                    if (has1) {
                        nv_unpack8_f4(w4_1.x, w0, w1); nv_unpack8_f4(w4_1.y, w2v, w3v);
                        acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_1 & 0xFFu), ha0, ha1, hb0, hb1, acc1);
                    }
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 2u) * 8u, m_a16), ha0, ha1);
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 3u) * 8u, m_a16), hb0, hb1);
                    nv_unpack8_f4(w4_0.z, w0, w1); nv_unpack8_f4(w4_0.w, w2v, w3v);
                    acc0 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_0 >> 8), ha0, ha1, hb0, hb1, acc0);
                    if (has1) {
                        nv_unpack8_f4(w4_1.z, w0, w1); nv_unpack8_f4(w4_1.w, w2v, w3v);
                        acc1 = nv_dot16_decoded(w0, w1, w2v, w3v, nv_e4m3_scale_folded(s2_1 >> 8), ha0, ha1, hb0, hb1, acc1);
                    }
                }
            }
            if (((I & 16u) != 0u) && (li == 0u)) {
                const uint u = nc32 * 2u;
                const uint4 h0 = bf_load8(mr + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mr + u * 16u + 8u, m_a16);
                acc0 = nv_dot16_u2(nv_load_w8(wr0 + u * 8u, false), nv_e4m3_scale_folded(sr0[u]), h0, h1, acc0);
                if (has1) acc1 = nv_dot16_u2(nv_load_w8(wr0 + roww + u * 8u, false), nv_e4m3_scale_folded(sr0[nb16 + u]), h0, h1, acc1);
            }
            acc0 = nv_reduce8(acc0);
            acc1 = nv_reduce8(acc1);
            if (li == 0u) {
                const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
                y_pair[ulong(slot) * H + n0] = f2bf(acc0 * gs2);
                if (has1) y_pair[ulong(slot) * H + n1] = f2bf(acc1 * gs2);
            }
        }
    } else if (li == 0u) {
        if (n0 < H) y_pair[ulong(slot) * H + n0] = 0u;
        if (n1 < H) y_pair[ulong(slot) * H + n1] = 0u;
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, p.topk, tid, &s_last)) return;
    const uint c = tg.y * 32u + tid;
    if (tid < 32u && c < H) {
        float sum_c = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            const int id = expert_ids[k];
            if (id < 0 || uint(id) >= p.num_experts) continue;
            sum_c += bf2f(y_pair[ulong(k) * H + c]);
        }
        const ushort m_bf = f2bf(sum_c);
        if ((p.flags & 1u) == 0u) {
            out_moe[c] = m_bf;
        } else {
            ushort moe_col[1] = {m_bf};
            ink_apply_moe_tail_channel(1u, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, false, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

// Branchless exact-Q (Q = 1..8, 0 `if (q < win_cnt)` inside K-loop!) 98d Union `w13` & `w2` (`R = 2..16`)!
// Lean register footprint: decodes `wg` then `wu` sequentially (-16 live regs) + on-the-fly `nv_unpack_m16` (-Q regs),
// keeping pure `float4` `nv_dot16_f4` + 1-step weight prefetch at full occupancy (0-bit-diff vs R=1!).
template <int Q>
inline void nv_w13_union_v013_exactq(device const ushort* x,
                                     device const float*  expert_wts,
                                     float gs_g, float gs_u,
                                     ulong packed_m, uint4 packed_p,
                                     device const uchar*  wg,
                                     device const uchar*  wu,
                                     device const uchar*  sgp,
                                     device const uchar*  sup,
                                     device ushort*       mid_out,
                                     uint H, uint I, uint nc32, uint r, uint li,
                                     bool x_a16, bool w_a16, bool s_even,
                                     float gate_cap, float up_cap) {
    float ag[Q], au[Q];
    const uint h_u4 = H >> 3;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    if (x_a16 && w_a16 && s_even) {
        if (li < nc32) {
            uint4  wg4_cur = *(device const uint4*)(wg + li * 16u);
            uint4  wu4_cur = *(device const uint4*)(wu + li * 16u);
            ushort sg2_cur = *(device const ushort*)(sgp + li * 2u);
            ushort su2_cur = *(device const ushort*)(sup + li * 2u);
            device const uint4* x4 = (device const uint4*)x;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  wg4 = wg4_cur; const uint4  wu4 = wu4_cur;
                const ushort sg2 = sg2_cur; const ushort su2 = su2_cur;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    wg4_cur = *(device const uint4*)(wg + cn * 16u);
                    wu4_cur = *(device const uint4*)(wu + cn * 16u);
                    sg2_cur = *(device const ushort*)(sgp + cn * 2u);
                    su2_cur = *(device const ushort*)(sup + cn * 2u);
                }
                const float scg0 = nv_e4m3_scale_folded(sg2 & 0xFFu);
                const float scg1 = nv_e4m3_scale_folded(sg2 >> 8);
                const float scu0 = nv_e4m3_scale_folded(su2 & 0xFFu);
                const float scu1 = nv_e4m3_scale_folded(su2 >> 8);
                const uint c4 = c * 4u;
                float4 w0, w1, w2v, w3v, xa0, xa1, xb0, xb1;
                // Gate then Up sequentially (-16 live regs -> 32/32 SGs/core occupancy; ABBA +5.1%..+5.5% on R=4 & +2.8% on R=5..8!)
                nv_unpack8_f4(wg4.x, w0, w1); nv_unpack8_f4(wg4.y, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = nv_unpack_m16(packed_m, q) * h_u4 + c4;
                    bf_unpack8_f4(x4[off + 0u], xa0, xa1);
                    bf_unpack8_f4(x4[off + 1u], xb0, xb1);
                    ag[q] = nv_dot16_f4(w0, w1, w2v, w3v, scg0, xa0, xa1, xb0, xb1, ag[q]);
                }
                nv_unpack8_f4(wu4.x, w0, w1); nv_unpack8_f4(wu4.y, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = nv_unpack_m16(packed_m, q) * h_u4 + c4;
                    bf_unpack8_f4(x4[off + 0u], xa0, xa1);
                    bf_unpack8_f4(x4[off + 1u], xb0, xb1);
                    au[q] = nv_dot16_f4(w0, w1, w2v, w3v, scu0, xa0, xa1, xb0, xb1, au[q]);
                }
                nv_unpack8_f4(wg4.z, w0, w1); nv_unpack8_f4(wg4.w, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = nv_unpack_m16(packed_m, q) * h_u4 + c4;
                    bf_unpack8_f4(x4[off + 2u], xa0, xa1);
                    bf_unpack8_f4(x4[off + 3u], xb0, xb1);
                    ag[q] = nv_dot16_f4(w0, w1, w2v, w3v, scg1, xa0, xa1, xb0, xb1, ag[q]);
                }
                nv_unpack8_f4(wu4.z, w0, w1); nv_unpack8_f4(wu4.w, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = nv_unpack_m16(packed_m, q) * h_u4 + c4;
                    bf_unpack8_f4(x4[off + 2u], xa0, xa1);
                    bf_unpack8_f4(x4[off + 3u], xb0, xb1);
                    au[q] = nv_dot16_f4(w0, w1, w2v, w3v, scu1, xa0, xa1, xb0, xb1, au[q]);
                }
            }
        }
    } else {
        nv_w13_union_lg8_direct<Q>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, uint(Q),
                                   wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, true,
                                   x_a16, w_a16, s_even, gate_cap, up_cap);
        return;
    }

    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint  u    = nc32 * 2u;
        const uint2 w_g  = nv_load_w8(wg + u * 8u, false);
        const uint2 w_u  = nv_load_w8(wu + u * 8u, false);
        const float sc_g = nv_e4m3_scale_folded(sgp[u]);
        const float sc_u = nv_e4m3_scale_folded(sup[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const uint  m  = nv_unpack_m16(packed_m, q);
            const uint4 x0 = bf_load8(x + ulong(m) * H + u * 16u,      x_a16);
            const uint4 x1 = bf_load8(x + ulong(m) * H + u * 16u + 8u, x_a16);
            ag[q] = nv_dot16_u2(w_g, sc_g, x0, x1, ag[q]);
            au[q] = nv_dot16_u2(w_u, sc_u, x0, x1, au[q]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) { ag[q] = nv_reduce8(ag[q]); au[q] = nv_reduce8(au[q]); }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const ulong pi = ulong(nv_unpack_p16(packed_p, q));
            mid_out[pi * I + r] = ink_situ_bf16(ag[q] * gs_g, au[q] * gs_u, expert_wts[pi], gate_cap, up_cap);
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w13_situ_union_v013_impl(device const ushort*   x,
                                            device const float*    expert_wts,
                                            device const uchar*    union_buf,
                                            device const uchar*    w13,
                                            device const uchar*    s13,
                                            device const float*    amax13,
                                            device ushort*         mid_out,
                                            constant MoeSimtParams& p,
                                            uint2 tg, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    const uint r = tg.y * 16u + sg * 4u + (lane >> 3);
    if (m_rem == 0u || e >= p.num_experts || r >= I) return;

    const uint  li        = lane & 7u;
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);

    while (m_rem != 0u) {
        ulong packed_m;
        uint4 packed_p;
        uint  win_cnt;
        nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
        if constexpr (MAX_W <= 4u) {
            switch (win_cnt) {
                case 1u: nv_w13_union_v013_exactq<1>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 2u: nv_w13_union_v013_exactq<2>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 3u: nv_w13_union_v013_exactq<3>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                default: nv_w13_union_v013_exactq<4>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            }
        } else {
            switch (win_cnt) {
                case 1u: nv_w13_union_v013_exactq<1>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 2u: nv_w13_union_v013_exactq<2>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 3u: nv_w13_union_v013_exactq<3>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 4u: nv_w13_union_v013_exactq<4>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 5u: nv_w13_union_v013_exactq<5>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 6u: nv_w13_union_v013_exactq<6>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                case 7u: nv_w13_union_v013_exactq<7>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
                default: nv_w13_union_v013_exactq<8>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            }
        }
    }
}

kernel void nv_moe_w13_situ_union_v013_r4(device const ushort*   x          [[buffer(0)]],
                                          device const float*    expert_wts [[buffer(1)]],
                                          device const uchar*    union_buf  [[buffer(2)]],
                                          device const uchar*    w13        [[buffer(3)]],
                                          device const uchar*    s13        [[buffer(4)]],
                                          device const float*    amax13     [[buffer(5)]],
                                          device ushort*         mid_out    [[buffer(6)]],
                                          constant MoeSimtParams& p         [[buffer(7)]],
                                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    nv_moe_w13_situ_union_v013_impl<4u>(x, expert_wts, union_buf, w13, s13, amax13, mid_out, p, tg, sg, lane);
}

template <int Q>
inline void nv_w2_union_v013_exactq(device const ushort*            mid_in,
                                    uint4                           packed_p,
                                    device const uchar*             wr,
                                    device const uchar*             sr,
                                    float                           gs2,
                                    coherent(device) device ushort* y_pair,
                                    uint H, uint I, uint nc32, uint n, uint li,
                                    bool m_a16, bool w_a16, bool s_even) {
    float acc[Q];
    const uint i_u4 = I >> 3;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    if (m_a16 && w_a16 && s_even) {
        if (li < nc32) {
            uint4  w4_cur  = *(device const uint4*)(wr + li * 16u);
            ushort s16_cur = *(device const ushort*)(sr + li * 2u);
            device const uint4* m4 = (device const uint4*)mid_in;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  w4  = w4_cur;
                const ushort s16 = s16_cur;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    w4_cur  = *(device const uint4*)(wr + cn * 16u);
                    s16_cur = *(device const ushort*)(sr + cn * 2u);
                }
                const float sc0 = nv_e4m3_scale_folded(s16 & 0xFFu);
                const float sc1 = nv_e4m3_scale_folded(s16 >> 8);
                const uint  c4  = c * 4u;
                float4 w0, w1, w2v, w3v, ha0, ha1, hb0, hb1;
                nv_unpack8_f4(w4.x, w0, w1); nv_unpack8_f4(w4.y, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = nv_unpack_p16(packed_p, q) * i_u4 + c4;
                    bf_unpack8_f4(m4[off + 0u], ha0, ha1);
                    bf_unpack8_f4(m4[off + 1u], hb0, hb1);
                    acc[q] = nv_dot16_f4(w0, w1, w2v, w3v, sc0, ha0, ha1, hb0, hb1, acc[q]);
                }
                nv_unpack8_f4(w4.z, w0, w1); nv_unpack8_f4(w4.w, w2v, w3v);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = nv_unpack_p16(packed_p, q) * i_u4 + c4;
                    bf_unpack8_f4(m4[off + 2u], ha0, ha1);
                    bf_unpack8_f4(m4[off + 3u], hb0, hb1);
                    acc[q] = nv_dot16_f4(w0, w1, w2v, w3v, sc1, ha0, ha1, hb0, hb1, acc[q]);
                }
            }
        }
    } else {
        nv_w2_union_lg8_direct<Q>(mid_in, packed_p, uint(Q), wr, sr, gs2, y_pair,
                                  H, I, nc32, n, li, true, m_a16, w_a16, s_even);
        return;
    }

    if (((I & 16u) != 0u) && (li == 0u)) {
        const uint  u  = nc32 * 2u;
        const uint2 wv = nv_load_w8(wr + u * 8u, false);
        const float sc = nv_e4m3_scale_folded(sr[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const uint  pr = nv_unpack_p16(packed_p, q);
            const uint4 h0 = bf_load8(mid_in + ulong(pr) * I + u * 16u,      m_a16);
            const uint4 h1 = bf_load8(mid_in + ulong(pr) * I + u * 16u + 8u, m_a16);
            acc[q] = nv_dot16_u2(wv, sc, h0, h1, acc[q]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = nv_reduce8(acc[q]);
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const ulong pi = ulong(nv_unpack_p16(packed_p, q));
            y_pair[pi * H + n] = f2bf(acc[q] * gs2);
        }
    }
}

template <uint MAX_W>
inline void nv_moe_w2_union_v013_impl(device const ushort*            mid_in,
                                      device const uchar*             union_buf,
                                      device const uchar*             w2,
                                      device const uchar*             s2,
                                      device const float*             amax2,
                                      coherent(device) device ushort* y_pair,
                                      device atomic_uint*             tile_ctr,
                                      device const int*               expert_ids,
                                      device ushort*                  out_moe,
                                      device const ushort*            sconv_w,
                                      device ushort*                  conv_ring,
                                      device const ushort*            attn_out,
                                      device ushort*                  blocks,
                                      device ushort*                  partial,
                                      constant MoeSimtParams&         p,
                                      threadgroup uint*               s_last,
                                      threadgroup ushort*             s_moe_flat,
                                      uint2 tg, uint tid, uint sg, uint lane) {
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (tg.y * 16u >= H) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n0    = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;

    if (tg.x < u_cnt && n0 < H) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
        if (m_rem != 0u && e < p.num_experts) {
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + n0;
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);

            while (m_rem != 0u) {
                ulong packed_m;
                uint4 packed_p;
                uint  win_cnt;
                nv_pop_union_window16<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;
                if constexpr (MAX_W <= 4u) {
                    switch (win_cnt) {
                        case 1u: nv_w2_union_v013_exactq<1>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 2u: nv_w2_union_v013_exactq<2>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 3u: nv_w2_union_v013_exactq<3>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        default: nv_w2_union_v013_exactq<4>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    }
                } else {
                    switch (win_cnt) {
                        case 1u: nv_w2_union_v013_exactq<1>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 2u: nv_w2_union_v013_exactq<2>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 3u: nv_w2_union_v013_exactq<3>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 4u: nv_w2_union_v013_exactq<4>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 5u: nv_w2_union_v013_exactq<5>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 6u: nv_w2_union_v013_exactq<6>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        case 7u: nv_w2_union_v013_exactq<7>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                        default: nv_w2_union_v013_exactq<8>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    }
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    const uint R         = min(p.num_rows, 16u);
    const uint K         = p.topk;
    const uint E         = p.num_experts;
    const uint c_loc     = tid & 15u;
    const uint r_grp     = tid >> 4;
    const uint c         = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[16];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void nv_moe_w2_union_v013_r4(device const ushort*            mid_in     [[buffer(0)]],
                                    device const uchar*             union_buf  [[buffer(1)]],
                                    device const uchar*             w2         [[buffer(2)]],
                                    device const uchar*             s2         [[buffer(3)]],
                                    device const float*             amax2      [[buffer(4)]],
                                    coherent(device) device ushort* y_pair     [[buffer(5)]],
                                    device atomic_uint*             tile_ctr   [[buffer(6)]],
                                    device const int*               expert_ids [[buffer(7)]],
                                    device ushort*                  out_moe    [[buffer(8)]],
                                    device const ushort*            sconv_w    [[buffer(9)]],
                                    device ushort*                  conv_ring  [[buffer(10)]],
                                    device const ushort*            attn_out   [[buffer(11)]],
                                    device ushort*                  blocks     [[buffer(12)]],
                                    device ushort*                  partial    [[buffer(13)]],
                                    constant MoeSimtParams&         p          [[buffer(14)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint   s_last;
    threadgroup ushort s_moe_flat[256];
    nv_moe_w2_union_v013_impl<4u>(mid_in, union_buf, w2, s2, amax2, y_pair, tile_ctr, expert_ids, out_moe,
                                  sconv_w, conv_ring, attn_out, blocks, partial, p, &s_last, s_moe_flat, tg, tid, sg, lane);
}

// ============================================================================
// 11. v0.14.0 c=1 NVFP4 Exact `R=1..8` MoE (STRICT 0-BIT-DIFF vs Legacy `R=1`!)
//     - Bit-exact 1 KiB `half2` LUT (`kNvE2m1Pair2m14Lut`) + 1 KiB folded E4M3 scale LUT (`kNvE4m3FoldedBits`)
//     - `R=1` (`nv_moe_{w13,w2}_r1_v014_h4lut`, `128T`): `1.033x-1.034x` (`-0.13 ms` 48v)
//     - `R=2..8` (`nv_moe_{w13,w2}_union_v014_h4lut_r4`, `128T`): simultaneous `half4` `wg+wu` (`1x x4` for ALL `Q`!)
//       + precomputed `xm_u4/mp_u4` -> 12/12 wins (`1.022x-1.081x`, `-0.17..-1.21 ms` 48v)!
// ============================================================================
#define NV14_E2M1_H(n) (((uint(n) & 7u) << 9) | ((uint(n) & 8u) << 12))
#define NV14_PAIR(lo, hi) (NV14_E2M1_H(lo) | (NV14_E2M1_H(hi) << 16))
#define NV14_PAIR_ROW(hi) \
    NV14_PAIR(0,hi),  NV14_PAIR(1,hi),  NV14_PAIR(2,hi),  NV14_PAIR(3,hi),  \
    NV14_PAIR(4,hi),  NV14_PAIR(5,hi),  NV14_PAIR(6,hi),  NV14_PAIR(7,hi),  \
    NV14_PAIR(8,hi),  NV14_PAIR(9,hi),  NV14_PAIR(10,hi), NV14_PAIR(11,hi), \
    NV14_PAIR(12,hi), NV14_PAIR(13,hi), NV14_PAIR(14,hi), NV14_PAIR(15,hi)

constant uint kNvE2m1Pair2m14Lut[256] = {
    NV14_PAIR_ROW(0),  NV14_PAIR_ROW(1),  NV14_PAIR_ROW(2),  NV14_PAIR_ROW(3),
    NV14_PAIR_ROW(4),  NV14_PAIR_ROW(5),  NV14_PAIR_ROW(6),  NV14_PAIR_ROW(7),
    NV14_PAIR_ROW(8),  NV14_PAIR_ROW(9),  NV14_PAIR_ROW(10), NV14_PAIR_ROW(11),
    NV14_PAIR_ROW(12), NV14_PAIR_ROW(13), NV14_PAIR_ROW(14), NV14_PAIR_ROW(15)
};

#define NV14_E4M3_B(b) \
    (((b) & 0x7Fu) == 0x7Fu ? 0x7FC00000u : \
     (((b) & 0x78u) != 0u ? ((((b) & 0x80u) << 24) | (((((b) >> 3) & 0xFu) + 134u) << 23) | (((b) & 7u) << 20)) : \
      (((b) & 7u) == 0u ? (((b) & 0x80u) << 24) : \
       (((b) & 7u) == 1u ? ((((b) & 0x80u) << 24) | (132u << 23)) : \
        (((b) & 7u) == 2u ? ((((b) & 0x80u) << 24) | (133u << 23)) : \
         (((b) & 7u) == 3u ? ((((b) & 0x80u) << 24) | (133u << 23) | (4u << 20)) : \
          (((b) & 7u) == 4u ? ((((b) & 0x80u) << 24) | (134u << 23)) : \
           (((b) & 7u) == 5u ? ((((b) & 0x80u) << 24) | (134u << 23) | (2u << 20)) : \
            (((b) & 7u) == 6u ? ((((b) & 0x80u) << 24) | (134u << 23) | (4u << 20)) : \
                                ((((b) & 0x80u) << 24) | (134u << 23) | (6u << 20)))))))))))
#define NV14_E4M3_ROW(r) \
    NV14_E4M3_B((r)*8+0), NV14_E4M3_B((r)*8+1), NV14_E4M3_B((r)*8+2), NV14_E4M3_B((r)*8+3), \
    NV14_E4M3_B((r)*8+4), NV14_E4M3_B((r)*8+5), NV14_E4M3_B((r)*8+6), NV14_E4M3_B((r)*8+7)

constant uint kNvE4m3FoldedBits[256] = {
    NV14_E4M3_ROW(0),  NV14_E4M3_ROW(1),  NV14_E4M3_ROW(2),  NV14_E4M3_ROW(3),
    NV14_E4M3_ROW(4),  NV14_E4M3_ROW(5),  NV14_E4M3_ROW(6),  NV14_E4M3_ROW(7),
    NV14_E4M3_ROW(8),  NV14_E4M3_ROW(9),  NV14_E4M3_ROW(10), NV14_E4M3_ROW(11),
    NV14_E4M3_ROW(12), NV14_E4M3_ROW(13), NV14_E4M3_ROW(14), NV14_E4M3_ROW(15),
    NV14_E4M3_ROW(16), NV14_E4M3_ROW(17), NV14_E4M3_ROW(18), NV14_E4M3_ROW(19),
    NV14_E4M3_ROW(20), NV14_E4M3_ROW(21), NV14_E4M3_ROW(22), NV14_E4M3_ROW(23),
    NV14_E4M3_ROW(24), NV14_E4M3_ROW(25), NV14_E4M3_ROW(26), NV14_E4M3_ROW(27),
    NV14_E4M3_ROW(28), NV14_E4M3_ROW(29), NV14_E4M3_ROW(30), NV14_E4M3_ROW(31)
};

inline void nv14_unpack8_h4_lut(uint v, thread half4& w0, thread half4& w1) {
    const half2 p0 = as_type<half2>(kNvE2m1Pair2m14Lut[v & 0xFFu]);
    const half2 p1 = as_type<half2>(kNvE2m1Pair2m14Lut[(v >> 8) & 0xFFu]);
    const half2 p2 = as_type<half2>(kNvE2m1Pair2m14Lut[(v >> 16) & 0xFFu]);
    const half2 p3 = as_type<half2>(kNvE2m1Pair2m14Lut[v >> 24]);
    w0 = half4(p0, p1);
    w1 = half4(p2, p3);
}

inline float nv14_scale_lut(uint b) {
    return as_type<float>(kNvE4m3FoldedBits[b & 0xFFu]);
}

inline float nv14_dot16_h4(half4 w0, half4 w1, half4 w2, half4 w3, float sc,
                           float4 xa0, float4 xa1, float4 xb0, float4 xb1, float acc) {
    float4 p = float4(w0) * xa0;
    p = fma(float4(w1), xa1, p);
    p = fma(float4(w2), xb0, p);
    p = fma(float4(w3), xb1, p);
    return fma((p.x + p.y) + (p.z + p.w), sc, acc);
}

// --- 11a. R=1 `w13` + `w2` (`H4Lut`, `128T`: `w13 P=1` + `w2 P=2`, 0-bit-diff!) ---
kernel void nv_moe_w13_r1_v014_h4lut(device const ushort* x [[buffer(0)]], device const int* expert_ids [[buffer(1)]],
                                     device const float* expert_wts [[buffer(2)]], device const uchar* w13 [[buffer(3)]],
                                     device const uchar* s13 [[buffer(4)]], device const float* amax13 [[buffer(5)]],
                                     device ushort* mid_out [[buffer(6)]], constant MoeSimtParams& p [[buffer(7)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid = expert_ids[slot];
    const uint H = p.hidden_size, I = p.inter_size;
    const uint r  = tg.y * (nsg * 4u) + sg * 4u + (lane >> 3);
    const uint li = lane & 7u;
    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (li == 0u && r < I) mid_out[ulong(slot) * I + r] = 0u;
        return;
    }
    if (r >= I) return;
    const bool  x_a16     = (p.flags & 4u) != 0u;
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const uint  e         = uint(eid);
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const ulong rg        = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;

    float ag = 0.0f, au = 0.0f;
    if (x_a16 && w_a16 && s_even) {
        if (li < nc32) {
            device const uint4* x4 = (device const uint4*)x;
            uint4  wg0 = *(device const uint4*)(wg + li * 16u);
            uint4  wu0 = *(device const uint4*)(wu + li * 16u);
            ushort sg0 = *(device const ushort*)(sgp + li * 2u);
            ushort su0 = *(device const ushort*)(sup + li * 2u);
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  wg_c = wg0, wu_c = wu0;
                const ushort sg_c = sg0, su_c = su0;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    wg0 = *(device const uint4*)(wg + cn * 16u);
                    wu0 = *(device const uint4*)(wu + cn * 16u);
                    sg0 = *(device const ushort*)(sgp + cn * 2u);
                    su0 = *(device const ushort*)(sup + cn * 2u);
                }
                const uint c4 = c * 4u;
                float4 xa0, xa1, xb0, xb1;
                half4 h0, h1, h2, h3;
                bf_unpack8_f4(x4[c4 + 0u], xa0, xa1);
                bf_unpack8_f4(x4[c4 + 1u], xb0, xb1);
                nv14_unpack8_h4_lut(wg_c.x, h0, h1); nv14_unpack8_h4_lut(wg_c.y, h2, h3);
                ag = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(sg_c & 0xFFu), xa0, xa1, xb0, xb1, ag);
                nv14_unpack8_h4_lut(wu_c.x, h0, h1); nv14_unpack8_h4_lut(wu_c.y, h2, h3);
                au = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(su_c & 0xFFu), xa0, xa1, xb0, xb1, au);

                bf_unpack8_f4(x4[c4 + 2u], xa0, xa1);
                bf_unpack8_f4(x4[c4 + 3u], xb0, xb1);
                nv14_unpack8_h4_lut(wg_c.z, h0, h1); nv14_unpack8_h4_lut(wg_c.w, h2, h3);
                ag = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(sg_c >> 8), xa0, xa1, xb0, xb1, ag);
                nv14_unpack8_h4_lut(wu_c.z, h0, h1); nv14_unpack8_h4_lut(wu_c.w, h2, h3);
                au = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(su_c >> 8), xa0, xa1, xb0, xb1, au);
            }
        }
    } else {
        for (uint c = li; c < nc32; c += NV_LG8) {
            const uint4  wg4 = nv_load_w16(wg + c * 16u, w_a16);
            const uint4  wu4 = nv_load_w16(wu + c * 16u, w_a16);
            const ushort sg2 = nv_load_s2(sgp + c * 2u, s_even);
            const ushort su2 = nv_load_s2(sup + c * 2u, s_even);
            float4 xa0, xa1, xb0, xb1; half4 h0, h1, h2, h3;
            bf_unpack8_f4(bf_load8(x + (4u * c + 0u) * 8u, x_a16), xa0, xa1);
            bf_unpack8_f4(bf_load8(x + (4u * c + 1u) * 8u, x_a16), xb0, xb1);
            nv14_unpack8_h4_lut(wg4.x, h0, h1); nv14_unpack8_h4_lut(wg4.y, h2, h3);
            ag = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(sg2 & 0xFFu), xa0, xa1, xb0, xb1, ag);
            nv14_unpack8_h4_lut(wu4.x, h0, h1); nv14_unpack8_h4_lut(wu4.y, h2, h3);
            au = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(su2 & 0xFFu), xa0, xa1, xb0, xb1, au);
            bf_unpack8_f4(bf_load8(x + (4u * c + 2u) * 8u, x_a16), xa0, xa1);
            bf_unpack8_f4(bf_load8(x + (4u * c + 3u) * 8u, x_a16), xb0, xb1);
            nv14_unpack8_h4_lut(wg4.z, h0, h1); nv14_unpack8_h4_lut(wg4.w, h2, h3);
            ag = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(sg2 >> 8), xa0, xa1, xb0, xb1, ag);
            nv14_unpack8_h4_lut(wu4.z, h0, h1); nv14_unpack8_h4_lut(wu4.w, h2, h3);
            au = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(su2 >> 8), xa0, xa1, xb0, xb1, au);
        }
    }
    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint4 x0 = bf_load8(x + u * 16u,      x_a16);
        const uint4 x1 = bf_load8(x + u * 16u + 8u, x_a16);
        ag = nv_dot16_u2(nv_load_w8(wg + u * 8u, false), nv_e4m3_scale_folded(sgp[u]), x0, x1, ag);
        au = nv_dot16_u2(nv_load_w8(wu + u * 8u, false), nv_e4m3_scale_folded(sup[u]), x0, x1, au);
    }
    ag = nv_reduce8(ag); au = nv_reduce8(au);
    if (li == 0u) {
        const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
        const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
        mid_out[ulong(slot) * I + r] = ink_situ_bf16(ag * gs_g, au * gs_u, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

kernel void nv_moe_w2_r1_v014_h4lut(device const ushort* mid_in [[buffer(0)]], device const int* expert_ids [[buffer(1)]],
                                    device const uchar* w2 [[buffer(2)]], device const uchar* s2 [[buffer(3)]],
                                    device const float* amax2 [[buffer(4)]], coherent(device) device ushort* y_pair [[buffer(5)]],
                                    device atomic_uint* tile_ctr [[buffer(6)]], device ushort* out_moe [[buffer(7)]],
                                    device const ushort* sconv_w [[buffer(8)]], device ushort* conv_ring [[buffer(9)]],
                                    device const ushort* attn_out [[buffer(10)]], device ushort* blocks [[buffer(11)]],
                                    device ushort* partial [[buffer(12)]], constant MoeSimtParams& p [[buffer(13)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_last;
    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int  eid      = expert_ids[slot];
    const uint H = p.hidden_size, I = p.inter_size;
    const uint cols_tg  = nsg * 8u;
    const uint g        = sg * 4u + (lane >> 3);
    const uint li       = lane & 7u;
    const uint n0       = tg.y * cols_tg + g * 2u;
    const bool has1     = (n0 + 1u < H);

    if (eid >= 0 && uint(eid) < p.num_experts) {
        if (n0 < H) {
            const bool  m_a16  = (p.flags & 4u) != 0u;
            const uint  e      = uint(eid);
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn0    = ulong(e) * H + n0;
            device const ushort* mr = mid_in + ulong(slot) * I;
            device const uchar* wr0 = w2 + rn0 * roww;
            device const uchar* sr0 = s2 + rn0 * nb16;

            float acc0 = 0.0f, acc1 = 0.0f;
            if (m_a16 && w_a16 && s_even && has1) {
                if (li < nc32) {
                    device const uint4* m4  = (device const uint4*)mr;
                    device const uchar* wr1 = wr0 + roww;
                    device const uchar* sr1 = sr0 + nb16;
                    uint4  w0_0 = *(device const uint4*)(wr0 + li * 16u), w1_0 = *(device const uint4*)(wr1 + li * 16u);
                    ushort s0_0 = *(device const ushort*)(sr0 + li * 2u), s1_0 = *(device const ushort*)(sr1 + li * 2u);
                    for (uint c = li; c < nc32; c += NV_LG8) {
                        const uint4  a_w0 = w0_0, a_w1 = w1_0;
                        const ushort a_s0 = s0_0, a_s1 = s1_0;
                        const uint cn = c + NV_LG8;
                        if (cn < nc32) {
                            w0_0 = *(device const uint4*)(wr0 + cn * 16u);
                            w1_0 = *(device const uint4*)(wr1 + cn * 16u);
                            s0_0 = *(device const ushort*)(sr0 + cn * 2u);
                            s1_0 = *(device const ushort*)(sr1 + cn * 2u);
                        }
                        const uint c4 = c * 4u;
                        float4 ha0, ha1, hb0, hb1; half4 h0, h1, h2, h3;
                        bf_unpack8_f4(m4[c4 + 0u], ha0, ha1); bf_unpack8_f4(m4[c4 + 1u], hb0, hb1);
                        nv14_unpack8_h4_lut(a_w0.x, h0, h1); nv14_unpack8_h4_lut(a_w0.y, h2, h3);
                        acc0 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(a_s0 & 0xFFu), ha0, ha1, hb0, hb1, acc0);
                        nv14_unpack8_h4_lut(a_w1.x, h0, h1); nv14_unpack8_h4_lut(a_w1.y, h2, h3);
                        acc1 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(a_s1 & 0xFFu), ha0, ha1, hb0, hb1, acc1);

                        bf_unpack8_f4(m4[c4 + 2u], ha0, ha1); bf_unpack8_f4(m4[c4 + 3u], hb0, hb1);
                        nv14_unpack8_h4_lut(a_w0.z, h0, h1); nv14_unpack8_h4_lut(a_w0.w, h2, h3);
                        acc0 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(a_s0 >> 8), ha0, ha1, hb0, hb1, acc0);
                        nv14_unpack8_h4_lut(a_w1.z, h0, h1); nv14_unpack8_h4_lut(a_w1.w, h2, h3);
                        acc1 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(a_s1 >> 8), ha0, ha1, hb0, hb1, acc1);
                    }
                }
            } else {
                for (uint c = li; c < nc32; c += NV_LG8) {
                    const uint4  w4_0 = nv_load_w16(wr0 + c * 16u, w_a16);
                    const ushort s2_0 = nv_load_s2(sr0 + c * 2u, s_even);
                    const uint4  w4_1 = has1 ? nv_load_w16(wr0 + roww + c * 16u, w_a16) : uint4(0u);
                    const ushort s2_1 = has1 ? nv_load_s2(sr0 + nb16 + c * 2u, s_even) : 0u;
                    float4 ha0, ha1, hb0, hb1; half4 h0, h1, h2, h3;
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 0u) * 8u, m_a16), ha0, ha1);
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 1u) * 8u, m_a16), hb0, hb1);
                    nv14_unpack8_h4_lut(w4_0.x, h0, h1); nv14_unpack8_h4_lut(w4_0.y, h2, h3);
                    acc0 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(s2_0 & 0xFFu), ha0, ha1, hb0, hb1, acc0);
                    if (has1) {
                        nv14_unpack8_h4_lut(w4_1.x, h0, h1); nv14_unpack8_h4_lut(w4_1.y, h2, h3);
                        acc1 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(s2_1 & 0xFFu), ha0, ha1, hb0, hb1, acc1);
                    }
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 2u) * 8u, m_a16), ha0, ha1);
                    bf_unpack8_f4(bf_load8(mr + (4u * c + 3u) * 8u, m_a16), hb0, hb1);
                    nv14_unpack8_h4_lut(w4_0.z, h0, h1); nv14_unpack8_h4_lut(w4_0.w, h2, h3);
                    acc0 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(s2_0 >> 8), ha0, ha1, hb0, hb1, acc0);
                    if (has1) {
                        nv14_unpack8_h4_lut(w4_1.z, h0, h1); nv14_unpack8_h4_lut(w4_1.w, h2, h3);
                        acc1 = nv14_dot16_h4(h0, h1, h2, h3, nv14_scale_lut(s2_1 >> 8), ha0, ha1, hb0, hb1, acc1);
                    }
                }
            }
            if (((I & 16u) != 0u) && (li == 0u)) {
                const uint u = nc32 * 2u;
                const uint4 h0 = bf_load8(mr + u * 16u,      m_a16);
                const uint4 h1 = bf_load8(mr + u * 16u + 8u, m_a16);
                acc0 = nv_dot16_u2(nv_load_w8(wr0 + u * 8u, false), nv_e4m3_scale_folded(sr0[u]), h0, h1, acc0);
                if (has1) acc1 = nv_dot16_u2(nv_load_w8(wr0 + roww + u * 8u, false), nv_e4m3_scale_folded(sr0[nb16 + u]), h0, h1, acc1);
            }
            acc0 = nv_reduce8(acc0); acc1 = nv_reduce8(acc1);
            if (li == 0u) {
                const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
                y_pair[ulong(slot) * H + n0] = f2bf(acc0 * gs2);
                if (has1) y_pair[ulong(slot) * H + n0 + 1u] = f2bf(acc1 * gs2);
            }
        }
    } else if (li == 0u) {
        if (n0 < H) y_pair[ulong(slot) * H + n0] = 0u;
        if (has1)   y_pair[ulong(slot) * H + n0 + 1u] = 0u;
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, p.topk, tid, &s_last)) return;
    const uint c = tg.y * cols_tg + tid;
    if (tid < cols_tg && c < H) {
        float sum_c = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            const int id = expert_ids[k];
            if (id < 0 || uint(id) >= p.num_experts) continue;
            sum_c += bf2f(y_pair[ulong(k) * H + c]);
        }
        const ushort m_bf = f2bf(sum_c);
        if ((p.flags & 1u) == 0u) {
            out_moe[c] = m_bf;
        } else {
            ushort moe_col[1] = {m_bf};
            ink_apply_moe_tail_channel(1u, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, false, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

// --- 11b. R=2..8 Exact Union: simultaneous `half4` LUT `wg+wu` (`1x x4` for ALL `Q`!) + precomputed `xm_u4/mp_u4` ---
template <int Q>
inline void nv_w13_union_v014_h4lut_q(device const ushort* x, device const float* expert_wts,
                                      float gs_g, float gs_u, ulong packed_m, uint4 packed_p,
                                      device const uchar* wg, device const uchar* wu,
                                      device const uchar* sgp, device const uchar* sup,
                                      device ushort* mid_out, uint H, uint I, uint nc32, uint r, uint li,
                                      bool x_a16, bool w_a16, bool s_even, float gate_cap, float up_cap) {
    float ag[Q], au[Q];
    uint  xm_u4[Q];
    const uint h_u4 = H >> 3;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = 0.0f; au[q] = 0.0f;
        xm_u4[q] = nv_unpack_m16(packed_m, q) * h_u4;
    }

    if (x_a16 && w_a16 && s_even) {
        if (li < nc32) {
            uint4  wg4_cur = *(device const uint4*)(wg + li * 16u);
            uint4  wu4_cur = *(device const uint4*)(wu + li * 16u);
            ushort sg2_cur = *(device const ushort*)(sgp + li * 2u);
            ushort su2_cur = *(device const ushort*)(sup + li * 2u);
            device const uint4* x4 = (device const uint4*)x;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  wg4 = wg4_cur, wu4 = wu4_cur;
                const ushort sg2 = sg2_cur, su2 = su2_cur;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    wg4_cur = *(device const uint4*)(wg + cn * 16u);
                    wu4_cur = *(device const uint4*)(wu + cn * 16u);
                    sg2_cur = *(device const ushort*)(sgp + cn * 2u);
                    su2_cur = *(device const ushort*)(sup + cn * 2u);
                }
                const float scg0 = nv14_scale_lut(sg2 & 0xFFu);
                const float scg1 = nv14_scale_lut(sg2 >> 8);
                const float scu0 = nv14_scale_lut(su2 & 0xFFu);
                const float scu1 = nv14_scale_lut(su2 >> 8);
                const uint c4 = c * 4u;
                float4 xa0, xa1, xb0, xb1;
                if constexpr (Q == 1) {
                    const uint off = xm_u4[0] + c4;
                    half4 w0, w1, w2, w3;
                    bf_unpack8_f4(x4[off + 0u], xa0, xa1); bf_unpack8_f4(x4[off + 1u], xb0, xb1);
                    nv14_unpack8_h4_lut(wg4.x, w0, w1); nv14_unpack8_h4_lut(wg4.y, w2, w3);
                    ag[0] = nv14_dot16_h4(w0, w1, w2, w3, scg0, xa0, xa1, xb0, xb1, ag[0]);
                    nv14_unpack8_h4_lut(wu4.x, w0, w1); nv14_unpack8_h4_lut(wu4.y, w2, w3);
                    au[0] = nv14_dot16_h4(w0, w1, w2, w3, scu0, xa0, xa1, xb0, xb1, au[0]);
                    bf_unpack8_f4(x4[off + 2u], xa0, xa1); bf_unpack8_f4(x4[off + 3u], xb0, xb1);
                    nv14_unpack8_h4_lut(wg4.z, w0, w1); nv14_unpack8_h4_lut(wg4.w, w2, w3);
                    ag[0] = nv14_dot16_h4(w0, w1, w2, w3, scg1, xa0, xa1, xb0, xb1, ag[0]);
                    nv14_unpack8_h4_lut(wu4.z, w0, w1); nv14_unpack8_h4_lut(wu4.w, w2, w3);
                    au[0] = nv14_dot16_h4(w0, w1, w2, w3, scu1, xa0, xa1, xb0, xb1, au[0]);
                } else {
                    half4 g0, g1, g2, g3, u0, u1, u2, u3;
                    nv14_unpack8_h4_lut(wg4.x, g0, g1); nv14_unpack8_h4_lut(wg4.y, g2, g3);
                    nv14_unpack8_h4_lut(wu4.x, u0, u1); nv14_unpack8_h4_lut(wu4.y, u2, u3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint off = xm_u4[q] + c4;
                        bf_unpack8_f4(x4[off + 0u], xa0, xa1); bf_unpack8_f4(x4[off + 1u], xb0, xb1);
                        ag[q] = nv14_dot16_h4(g0, g1, g2, g3, scg0, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv14_dot16_h4(u0, u1, u2, u3, scu0, xa0, xa1, xb0, xb1, au[q]);
                    }
                    nv14_unpack8_h4_lut(wg4.z, g0, g1); nv14_unpack8_h4_lut(wg4.w, g2, g3);
                    nv14_unpack8_h4_lut(wu4.z, u0, u1); nv14_unpack8_h4_lut(wu4.w, u2, u3);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint off = xm_u4[q] + c4;
                        bf_unpack8_f4(x4[off + 2u], xa0, xa1); bf_unpack8_f4(x4[off + 3u], xb0, xb1);
                        ag[q] = nv14_dot16_h4(g0, g1, g2, g3, scg1, xa0, xa1, xb0, xb1, ag[q]);
                        au[q] = nv14_dot16_h4(u0, u1, u2, u3, scu1, xa0, xa1, xb0, xb1, au[q]);
                    }
                }
            }
        }
    } else {
        nv_w13_union_lg8_direct<Q>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, uint(Q),
                                   wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, true,
                                   x_a16, w_a16, s_even, gate_cap, up_cap);
        return;
    }
    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 w_g = nv_load_w8(wg + u * 8u, false), w_u = nv_load_w8(wu + u * 8u, false);
        const float sc_g = nv_e4m3_scale_folded(sgp[u]), sc_u = nv_e4m3_scale_folded(sup[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const uint m = nv_unpack_m16(packed_m, q);
            const uint4 x0 = bf_load8(x + ulong(m) * H + u * 16u,      x_a16);
            const uint4 x1 = bf_load8(x + ulong(m) * H + u * 16u + 8u, x_a16);
            ag[q] = nv_dot16_u2(w_g, sc_g, x0, x1, ag[q]);
            au[q] = nv_dot16_u2(w_u, sc_u, x0, x1, au[q]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) { ag[q] = nv_reduce8(ag[q]); au[q] = nv_reduce8(au[q]); }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const ulong pi = ulong(nv_unpack_p16(packed_p, q));
            mid_out[pi * I + r] = ink_situ_bf16(ag[q] * gs_g, au[q] * gs_u, expert_wts[pi], gate_cap, up_cap);
        }
    }
}

template <int Q>
inline void nv_w2_union_v014_h4lut_q(device const ushort* mid_in, uint4 packed_p,
                                     device const uchar* wr, device const uchar* sr, float gs2,
                                     coherent(device) device ushort* y_pair, uint H, uint I, uint nc32, uint n, uint li,
                                     bool m_a16, bool w_a16, bool s_even) {
    float acc[Q];
    uint  mp_u4[Q];
    const uint i_u4 = I >> 3;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        acc[q]   = 0.0f;
        mp_u4[q] = nv_unpack_p16(packed_p, q) * i_u4;
    }
    if (m_a16 && w_a16 && s_even) {
        if (li < nc32) {
            uint4  w4_cur  = *(device const uint4*)(wr + li * 16u);
            ushort s16_cur = *(device const ushort*)(sr + li * 2u);
            device const uint4* m4 = (device const uint4*)mid_in;
            for (uint c = li; c < nc32; c += NV_LG8) {
                const uint4  w4  = w4_cur;
                const ushort s16 = s16_cur;
                const uint cn = c + NV_LG8;
                if (cn < nc32) {
                    w4_cur  = *(device const uint4*)(wr + cn * 16u);
                    s16_cur = *(device const ushort*)(sr + cn * 2u);
                }
                const float sc0 = nv14_scale_lut(s16 & 0xFFu);
                const float sc1 = nv14_scale_lut(s16 >> 8);
                const uint  c4  = c * 4u;
                half4 h0, h1, h2, h3; float4 ha0, ha1, hb0, hb1;
                nv14_unpack8_h4_lut(w4.x, h0, h1); nv14_unpack8_h4_lut(w4.y, h2, h3);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = mp_u4[q] + c4;
                    bf_unpack8_f4(m4[off + 0u], ha0, ha1); bf_unpack8_f4(m4[off + 1u], hb0, hb1);
                    acc[q] = nv14_dot16_h4(h0, h1, h2, h3, sc0, ha0, ha1, hb0, hb1, acc[q]);
                }
                nv14_unpack8_h4_lut(w4.z, h0, h1); nv14_unpack8_h4_lut(w4.w, h2, h3);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint off = mp_u4[q] + c4;
                    bf_unpack8_f4(m4[off + 2u], ha0, ha1); bf_unpack8_f4(m4[off + 3u], hb0, hb1);
                    acc[q] = nv14_dot16_h4(h0, h1, h2, h3, sc1, ha0, ha1, hb0, hb1, acc[q]);
                }
            }
        }
    } else {
        nv_w2_union_lg8_direct<Q>(mid_in, packed_p, uint(Q), wr, sr, gs2, y_pair, H, I, nc32, n, li, true, m_a16, w_a16, s_even);
        return;
    }
    if (((I & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 wv = nv_load_w8(wr + u * 8u, false);
        const float sc = nv_e4m3_scale_folded(sr[u]);
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const uint pr = nv_unpack_p16(packed_p, q);
            acc[q] = nv_dot16_u2(wv, sc, bf_load8(mid_in + ulong(pr) * I + u * 16u, m_a16),
                                 bf_load8(mid_in + ulong(pr) * I + u * 16u + 8u, m_a16), acc[q]);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = nv_reduce8(acc[q]);
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) y_pair[ulong(nv_unpack_p16(packed_p, q)) * H + n] = f2bf(acc[q] * gs2);
    }
}

kernel void nv_moe_w13_union_v014_h4lut_r4(device const ushort* x [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                           device const uchar* union_buf [[buffer(2)]], device const uchar* w13 [[buffer(3)]],
                                           device const uchar* s13 [[buffer(4)]], device const float* amax13 [[buffer(5)]],
                                           device ushort* mid_out [[buffer(6)]], constant MoeSimtParams& p [[buffer(7)]],
                                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size, I = p.inter_size;
    const uint r = tg.y * 16u + sg * 4u + (lane >> 3);
    if (m_rem == 0u || e >= p.num_experts || r >= I) return;
    const uint  li        = lane & 7u;
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
    while (m_rem != 0u) {
        ulong packed_m; uint4 packed_p; uint win_cnt;
        nv_pop_union_window16<4u>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
        switch (win_cnt) {
            case 1u: nv_w13_union_v014_h4lut_q<1>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 2u: nv_w13_union_v014_h4lut_q<2>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 3u: nv_w13_union_v014_h4lut_q<3>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            default: nv_w13_union_v014_h4lut_q<4>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
        }
    }
}

kernel void nv_moe_w2_union_v014_h4lut_r4(device const ushort* mid_in [[buffer(0)]], device const uchar* union_buf [[buffer(1)]],
                                          device const uchar* w2 [[buffer(2)]], device const uchar* s2 [[buffer(3)]],
                                          device const float* amax2 [[buffer(4)]], coherent(device) device ushort* y_pair [[buffer(5)]],
                                          device atomic_uint* tile_ctr [[buffer(6)]], device const int* expert_ids [[buffer(7)]],
                                          device ushort* out_moe [[buffer(8)]], device const ushort* sconv_w [[buffer(9)]],
                                          device ushort* conv_ring [[buffer(10)]], device const ushort* attn_out [[buffer(11)]],
                                          device ushort* blocks [[buffer(12)]], device ushort* partial [[buffer(13)]],
                                          constant MoeSimtParams& p [[buffer(14)]],
                                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint   s_last;
    threadgroup ushort s_moe_flat[256];
    const uint H = p.hidden_size, I = p.inter_size;
    if (tg.y * 16u >= H) return;
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n0    = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;
    if (tg.x < u_cnt && n0 < H) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
        if (m_rem != 0u && e < p.num_experts) {
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + n0;
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
            while (m_rem != 0u) {
                ulong packed_m; uint4 packed_p; uint win_cnt;
                nv_pop_union_window16<4u>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;
                switch (win_cnt) {
                    case 1u: nv_w2_union_v014_h4lut_q<1>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 2u: nv_w2_union_v014_h4lut_q<2>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 3u: nv_w2_union_v014_h4lut_q<3>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    default: nv_w2_union_v014_h4lut_q<4>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                }
            }
        }
    }
    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, &s_last)) return;
    const uint R         = min(p.num_rows, 16u);
    const uint K         = p.topk;
    const uint E         = p.num_experts;
    const uint c_loc     = tid & 15u;
    const uint r_grp     = tid >> 4;
    const uint c         = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;
    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) out_moe[ulong(r_i) * H + c] = m_bf;
            else            s_moe_flat[r_i * 16u + c_loc] = m_bf;
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[16];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

// v0.15.0 Target 4: MAX_W=6 Exact `h4lut` Union (`R=4..6`, 98d, STRICT 0-BIT-DIFF vs R=1!)
// Eliminates 2x DRAM weight reads on 5..6-hit hot experts WITHOUT Q=7/8 register spill!
#define DEFINE_NV_MOE_UNION_V015_H4LUT(W13_N, W2_N, MAX_W)                                       \
kernel void W13_N(device const ushort* x [[buffer(0)]], device const float* expert_wts [[buffer(1)]],\
                  device const uchar* union_buf [[buffer(2)]], device const uchar* w13 [[buffer(3)]],\
                  device const uchar* s13 [[buffer(4)]], device const float* amax13 [[buffer(5)]],\
                  device ushort* mid_out [[buffer(6)]], constant MoeSimtParams& p [[buffer(7)]], \
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\
                  uint lane [[thread_index_in_simdgroup]]) {                                     \
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;              \
    if (tg.x >= hdr->u_count) return;                                                            \
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));\
    device const UnionEntry& ent = entries[tg.x];                                                \
    const uint e = ent.expert_id;                                                                \
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));     \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    const uint r = tg.y * 16u + sg * 4u + (lane >> 3);                                           \
    if (m_rem == 0u || e >= p.num_experts || r >= I) return;                                     \
    const uint  li        = lane & 7u;                                                           \
    const uint  nc32      = H >> 5;                                                              \
    const uint  nb16      = H >> 4;                                                              \
    const ulong roww      = ulong(nb16) * 8ul;                                                   \
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);                          \
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);                         \
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);                  \
    const bool  amax_pair = (p.flags & 16u) != 0u;                                               \
    const ulong rg        = ulong(e) * 2ul * I + r;                                              \
    device const uchar* wg  = w13 + rg * roww;                                                   \
    device const uchar* wu  = w13 + (rg + I) * roww;                                             \
    device const uchar* sgp = s13 + rg * nb16;                                                   \
    device const uchar* sup = s13 + (rg + I) * nb16;                                             \
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);         \
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);    \
    while (m_rem != 0u) {                                                                        \
        ulong packed_m; uint4 packed_p; uint win_cnt;                                            \
        nv_pop_union_window16<(MAX_W)>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);         \
        switch (win_cnt) {                                                                       \
            case 1u: nv_w13_union_v014_h4lut_q<1>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;\
            case 2u: nv_w13_union_v014_h4lut_q<2>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;\
            case 3u: nv_w13_union_v014_h4lut_q<3>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;\
            case 4u: nv_w13_union_v014_h4lut_q<4>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;\
            case 5u: nv_w13_union_v014_h4lut_q<5>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;\
            case 6u: nv_w13_union_v014_h4lut_q<6>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;\
            default: nv_w13_union_v014_h4lut_q<(MAX_W)>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;\
        }                                                                                        \
    }                                                                                            \
}                                                                                                \
kernel void W2_N(device const ushort* mid_in [[buffer(0)]], device const uchar* union_buf [[buffer(1)]],\
                 device const uchar* w2 [[buffer(2)]], device const uchar* s2 [[buffer(3)]],     \
                 device const float* amax2 [[buffer(4)]], coherent(device) device ushort* y_pair [[buffer(5)]],\
                 device atomic_uint* tile_ctr [[buffer(6)]], device const int* expert_ids [[buffer(7)]],\
                 device ushort* out_moe [[buffer(8)]], device const ushort* sconv_w [[buffer(9)]],\
                 device ushort* conv_ring [[buffer(10)]], device const ushort* attn_out [[buffer(11)]],\
                 device ushort* blocks [[buffer(12)]], device ushort* partial [[buffer(13)]],    \
                 constant MoeSimtParams& p [[buffer(14)]],                                       \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\
    threadgroup uint   s_last;                                                                   \
    threadgroup ushort s_moe_flat[256];                                                          \
    const uint H = p.hidden_size, I = p.inter_size;                                              \
    if (tg.y * 16u >= H) return;                                                                 \
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;              \
    const uint u_cnt = hdr->u_count;                                                             \
    const uint n0    = tg.y * 16u + sg * 4u + (lane >> 3);                                       \
    const uint li    = lane & 7u;                                                                \
    if (tg.x < u_cnt && n0 < H) {                                                                \
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));\
        device const UnionEntry& ent = entries[tg.x];                                            \
        const uint e = ent.expert_id;                                                            \
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u)); \
        if (m_rem != 0u && e < p.num_experts) {                                                  \
            const uint  nc32   = I >> 5;                                                         \
            const uint  nb16   = I >> 4;                                                         \
            const ulong roww   = ulong(nb16) * 8ul;                                              \
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);                     \
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);                    \
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);              \
            const ulong rn     = ulong(e) * H + n0;                                              \
            device const uchar* wr = w2 + rn * roww;                                             \
            device const uchar* sr = s2 + rn * nb16;                                             \
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);                          \
            while (m_rem != 0u) {                                                                \
                ulong packed_m; uint4 packed_p; uint win_cnt;                                    \
                nv_pop_union_window16<(MAX_W)>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt); \
                (void)packed_m;                                                                  \
                switch (win_cnt) {                                                               \
                    case 1u: nv_w2_union_v014_h4lut_q<1>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;\
                    case 2u: nv_w2_union_v014_h4lut_q<2>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;\
                    case 3u: nv_w2_union_v014_h4lut_q<3>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;\
                    case 4u: nv_w2_union_v014_h4lut_q<4>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;\
                    case 5u: nv_w2_union_v014_h4lut_q<5>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;\
                    case 6u: nv_w2_union_v014_h4lut_q<6>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;\
                    default: nv_w2_union_v014_h4lut_q<(MAX_W)>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;\
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, &s_last)) return;                 \
    const uint R         = min(p.num_rows, 16u);                                                 \
    const uint K         = p.topk;                                                               \
    const uint E         = p.num_experts;                                                        \
    const uint c_loc     = tid & 15u;                                                            \
    const uint r_grp     = tid >> 4;                                                             \
    const uint c         = tg.y * 16u + c_loc;                                                   \
    const bool fuse_tail = (p.flags & 1u) != 0u;                                                 \
    if (c < H) {                                                                                 \
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {                                             \
            float sum_c = 0.0f;                                                                  \
            for (uint k = 0u; k < K; ++k) {                                                      \
                const int id = expert_ids[r_i * K + k];                                          \
                if (id < 0 || uint(id) >= E) continue;                                           \
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);                             \
            }                                                                                    \
            const ushort m_bf = f2bf(sum_c);                                                     \
            if (!fuse_tail) out_moe[ulong(r_i) * H + c] = m_bf;                                  \
            else            s_moe_flat[r_i * 16u + c_loc] = m_bf;                                \
        }                                                                                        \
    }                                                                                            \
    if (fuse_tail) {                                                                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
        if (tid < 16u && c < H) {                                                                \
            ushort moe_col[16];                                                                  \
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];    \
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,                  \
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,\
                                       sconv_w, conv_ring, attn_out, blocks, partial);           \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_NV_MOE_UNION_V015_H4LUT(nv_moe_w13_union_v015_h4lut_r6, nv_moe_w2_union_v015_h4lut_r6, 6u)


// v0.16.0 Wave 4c: MAX_W=8 Exact `h4lut` Union (`R=7..8`, 98d, STRICT 0-BIT-DIFF vs R=1!)
kernel void nv_moe_w13_union_v016_h4lut_r8(device const ushort* x [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                           device const uchar* union_buf [[buffer(2)]], device const uchar* w13 [[buffer(3)]],
                                           device const uchar* s13 [[buffer(4)]], device const float* amax13 [[buffer(5)]],
                                           device ushort* mid_out [[buffer(6)]], constant MoeSimtParams& p [[buffer(7)]],
                                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size, I = p.inter_size;
    const uint r = tg.y * 16u + sg * 4u + (lane >> 3);
    if (m_rem == 0u || e >= p.num_experts || r >= I) return;
    const uint  li        = lane & 7u;
    const uint  nc32      = H >> 5;
    const uint  nb16      = H >> 4;
    const ulong roww      = ulong(nb16) * 8ul;
    const bool  x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool  w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
    const bool  s_even    = ((ulong(s13) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
    const bool  amax_pair = (p.flags & 16u) != 0u;
    const ulong rg        = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nb16;
    device const uchar* sup = s13 + (rg + I) * nb16;
    const float gs_g = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
    while (m_rem != 0u) {
        ulong packed_m; uint4 packed_p; uint win_cnt;
        nv_pop_union_window16<8u>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
        switch (win_cnt) {
            case 1u: nv_w13_union_v014_h4lut_q<1>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 2u: nv_w13_union_v014_h4lut_q<2>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 3u: nv_w13_union_v014_h4lut_q<3>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 4u: nv_w13_union_v014_h4lut_q<4>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 5u: nv_w13_union_v014_h4lut_q<5>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 6u: nv_w13_union_v014_h4lut_q<6>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            case 7u: nv_w13_union_v014_h4lut_q<7>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
            default: nv_w13_union_v014_h4lut_q<8>(x, expert_wts, gs_g, gs_u, packed_m, packed_p, wg, wu, sgp, sup, mid_out, H, I, nc32, r, li, x_a16, w_a16, s_even, p.gate_cap, p.up_cap); break;
        }
    }
}
kernel void nv_moe_w2_union_v016_h4lut_r8(device const ushort* mid_in [[buffer(0)]], device const uchar* union_buf [[buffer(1)]],
                                          device const uchar* w2 [[buffer(2)]], device const uchar* s2 [[buffer(3)]],
                                          device const float* amax2 [[buffer(4)]], coherent(device) device ushort* y_pair [[buffer(5)]],
                                          device atomic_uint* tile_ctr [[buffer(6)]], device const int* expert_ids [[buffer(7)]],
                                          device ushort* out_moe [[buffer(8)]], device const ushort* sconv_w [[buffer(9)]],
                                          device ushort* conv_ring [[buffer(10)]], device const ushort* attn_out [[buffer(11)]],
                                          device ushort* blocks [[buffer(12)]], device ushort* partial [[buffer(13)]],
                                          constant MoeSimtParams& p [[buffer(14)]],
                                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint   s_last;
    threadgroup ushort s_moe_flat[256];
    const uint H = p.hidden_size, I = p.inter_size;
    if (tg.y * 16u >= H) return;
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint n0    = tg.y * 16u + sg * 4u + (lane >> 3);
    const uint li    = lane & 7u;
    if (tg.x < u_cnt && n0 < H) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
        if (m_rem != 0u && e < p.num_experts) {
            const uint  nc32   = I >> 5;
            const uint  nb16   = I >> 4;
            const ulong roww   = ulong(nb16) * 8ul;
            const bool  m_a16  = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool  w_a16  = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
            const bool  s_even = ((ulong(s2) & 1ul) == 0ul) && ((nb16 & 1u) == 0u);
            const ulong rn     = ulong(e) * H + n0;
            device const uchar* wr = w2 + rn * roww;
            device const uchar* sr = s2 + rn * nb16;
            const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
            while (m_rem != 0u) {
                ulong packed_m; uint4 packed_p; uint win_cnt;
                nv_pop_union_window16<8u>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;
                switch (win_cnt) {
                    case 1u: nv_w2_union_v014_h4lut_q<1>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 2u: nv_w2_union_v014_h4lut_q<2>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 3u: nv_w2_union_v014_h4lut_q<3>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 4u: nv_w2_union_v014_h4lut_q<4>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 5u: nv_w2_union_v014_h4lut_q<5>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 6u: nv_w2_union_v014_h4lut_q<6>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    case 7u: nv_w2_union_v014_h4lut_q<7>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                    default: nv_w2_union_v014_h4lut_q<8>(mid_in, packed_p, wr, sr, gs2, y_pair, H, I, nc32, n0, li, m_a16, w_a16, s_even); break;
                }
            }
        }
    }
    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, &s_last)) return;
    const uint R         = min(p.num_rows, 16u);
    const uint K         = p.topk;
    const uint E         = p.num_experts;
    const uint c_loc     = tid & 15u;
    const uint r_grp     = tid >> 4;
    const uint c         = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;
    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 8u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) out_moe[ulong(r_i) * H + c] = m_bf;
            else            s_moe_flat[r_i * 16u + c_loc] = m_bf;
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[16];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            ink_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

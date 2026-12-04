// src/cache/ring_snapshot.cpp — Canonicalized Prompt-Boundary Leaf Ring Snapshots
// (40 SWA-1024 rings + 48x4 Short-Conv rings + DSpark ctx_kv/f_rnn + full_hot_bf16)
// and Mandatory `min_pass_rows >= 17` Bitwise Prefix Alignment Guard.

#include "cache_internal.hpp"
#include "kv_pool_views.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace dynamo::cache {

namespace {

// Helper to unroll a 2D ring `[ring_cap, row_bytes]` at `prompt_len` (taking `active_rows <= ring_cap`
// ending at `prompt_len - 1`) into a canonical chronological array `[active_rows, row_bytes]`
// where row `r` corresponds to absolute token position `(prompt_len - active_rows) + r`.
void unroll_ring_2d(const uint8_t* src_ring,
                    uint32_t ring_cap,
                    uint32_t prompt_len,
                    uint32_t active_rows,
                    uint64_t row_bytes,
                    uint8_t* dst_canonical) noexcept {
    if (active_rows == 0 || row_bytes == 0 || ring_cap == 0) return;
    uint32_t start_pos  = prompt_len - active_rows;
    uint32_t src_idx    = start_pos % ring_cap;
    uint32_t first_rows = std::min(active_rows, ring_cap - src_idx);
    std::memcpy(dst_canonical,
                src_ring + static_cast<uint64_t>(src_idx) * row_bytes,
                static_cast<size_t>(static_cast<uint64_t>(first_rows) * row_bytes));
    uint32_t rem_rows = active_rows - first_rows;
    if (rem_rows > 0) {
        std::memcpy(dst_canonical + static_cast<uint64_t>(first_rows) * row_bytes,
                    src_ring,
                    static_cast<size_t>(static_cast<uint64_t>(rem_rows) * row_bytes));
    }
}

// Inverse of `unroll_ring_2d`: writes canonical chronological rows `[0 .. rows_to_restore - 1]`
// (starting at `start_pos = prompt_len - active_rows`) back into `[ring_cap, row_bytes]` at `pos % ring_cap`.
void reroll_ring_2d(const uint8_t* src_canonical,
                    uint32_t ring_cap,
                    uint32_t prompt_len,
                    uint32_t active_rows,
                    uint32_t rows_to_restore,
                    uint64_t row_bytes,
                    uint8_t* dst_ring) noexcept {
    if (active_rows == 0 || rows_to_restore == 0 || row_bytes == 0 || ring_cap == 0) return;
    uint32_t start_pos  = prompt_len - active_rows;
    uint32_t limit      = std::min(active_rows, rows_to_restore);
    uint32_t dst_idx    = start_pos % ring_cap;
    uint32_t first_rows = std::min(limit, ring_cap - dst_idx);
    std::memcpy(dst_ring + static_cast<uint64_t>(dst_idx) * row_bytes,
                src_canonical,
                static_cast<size_t>(static_cast<uint64_t>(first_rows) * row_bytes));
    uint32_t rem_rows = limit - first_rows;
    if (rem_rows > 0) {
        std::memcpy(dst_ring,
                    src_canonical + static_cast<uint64_t>(first_rows) * row_bytes,
                    static_cast<size_t>(static_cast<uint64_t>(rem_rows) * row_bytes));
    }
}

} // namespace

uint64_t compute_leaf_ring_snapshot_bytes(const SequenceKVState& slot,
                                          const KVPoolGeometry& geom,
                                          uint32_t prompt_len) noexcept {
    if (prompt_len == 0) return 0ULL;
    const uint32_t swa_rows          = std::min<uint32_t>(prompt_len, geom.swa_ring_cap);
    const DSparkKVViews dv           = get_dspark_kv_views(slot);
    const bool     has_dspark        = slot.dspark_kv_rings.valid() && slot.dspark_f_rnn_ring.valid() && dv.dspark_l1_cap > 0;
    const uint32_t dspark_local_rows = has_dspark ? std::min<uint32_t>(prompt_len, dv.dspark_ring_cap) : 0u;
    const uint32_t dspark_l1_rows    = has_dspark ? std::min<uint32_t>(prompt_len, dv.dspark_l1_cap) : 0u;

    const uint64_t swa_bytes    = static_cast<uint64_t>(kNumLocalVisits) * swa_rows * geom.visit_token_bytes;
    const uint64_t conv_bytes   = slot.conv_rings.valid() ? geom.conv_rings_bytes : 0ULL;
    const uint64_t dspark_bytes = has_dspark
        ? ((2ULL * dspark_local_rows + dspark_l1_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
           geom.dspark_f_rnn_bytes)
        : 0ULL;
    const uint64_t hot_bytes    = slot.full_hot_bf16.valid() ? geom.full_hot_bf16_bytes : 0ULL;
    return swa_bytes + conv_bytes + dspark_bytes + hot_bytes;
}

Status capture_leaf_ring_snapshot(const SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  MetalCommandStream& stream,
                                  const int32_t* token_ids,
                                  uint32_t prompt_len,
                                  const Hash256& build_fp,
                                  LeafRingSnapshotData* out_snap) {
    if (out_snap == nullptr || token_ids == nullptr || prompt_len == 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "capture_leaf_ring_snapshot: invalid arguments");
    }

    const uint32_t swa_rows   = std::min<uint32_t>(prompt_len, geom.swa_ring_cap);
    const DSparkKVViews dv    = get_dspark_kv_views(slot);
    const bool     has_dspark = slot.dspark_kv_rings.valid() && slot.dspark_f_rnn_ring.valid() && dv.dspark_l1_cap > 0;
    const uint32_t dspark_local_rows = has_dspark ? std::min<uint32_t>(prompt_len, dv.dspark_ring_cap) : 0u;
    const uint32_t dspark_l1_rows    = has_dspark ? std::min<uint32_t>(prompt_len, dv.dspark_l1_cap) : 0u;

    const uint64_t swa_bytes    = static_cast<uint64_t>(kNumLocalVisits) * swa_rows * geom.visit_token_bytes;
    const uint64_t conv_bytes   = slot.conv_rings.valid() ? geom.conv_rings_bytes : 0ULL;
    const uint64_t dspark_bytes = has_dspark
        ? ((2ULL * dspark_local_rows + dspark_l1_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
           geom.dspark_f_rnn_bytes)
        : 0ULL;
    const uint64_t hot_bytes    = slot.full_hot_bf16.valid() ? geom.full_hot_bf16_bytes : 0ULL;
    const uint64_t total_bytes  = swa_bytes + conv_bytes + dspark_bytes + hot_bytes;

    out_snap->entry_hash       = compute_leaf_tail_hash(token_ids, prompt_len, build_fp);
    out_snap->build_fp         = build_fp;
    out_snap->prompt_len       = prompt_len;
    out_snap->swa_rows         = swa_rows;
    out_snap->dspark_ctx_rows  = dspark_l1_rows;
    out_snap->kv_dtype         = geom.kv_dtype;
    out_snap->has_dspark_state = has_dspark;
    out_snap->swa_bytes        = swa_bytes;
    out_snap->conv_bytes       = conv_bytes;
    out_snap->dspark_bytes     = dspark_bytes;
    out_snap->hot_bf16_bytes   = hot_bytes;

    Status st = AlignedBuffer::allocate(total_bytes, &out_snap->payload);
    if (!st.ok()) return st;

    uint8_t* dst_base = out_snap->payload.ptr;

    const uint64_t plane_tok_bytes[4] = {
        geom.k_data_tok_bytes,
        geom.v_data_tok_bytes,
        geom.k_scale_tok_bytes,
        geom.v_scale_tok_bytes,
    };
    const uint64_t src_visit_bytes  = static_cast<uint64_t>(geom.swa_ring_cap) * geom.visit_token_bytes;
    const uint64_t dst_visit_bytes  = static_cast<uint64_t>(swa_rows) * geom.visit_token_bytes;
    const uint32_t swa_start_idx    = (prompt_len - swa_rows) % geom.swa_ring_cap;
    const bool     contiguous_plane = (swa_start_idx == 0 && swa_rows == geom.swa_ring_cap);

    auto copy_swa_range = [&](uint32_t lv_begin, uint32_t lv_end) noexcept {
        if (swa_bytes == 0 || slot.swa_kv_rings.host_ptr == nullptr) return;
        const auto* src_swa = static_cast<const uint8_t*>(slot.swa_kv_rings.host_ptr);
        uint8_t*    dst_swa = dst_base;
        for (uint32_t lv = lv_begin; lv < lv_end; ++lv) {
            const uint8_t* s_v = src_swa + static_cast<uint64_t>(lv) * src_visit_bytes;
            uint8_t*       d_v = dst_swa + static_cast<uint64_t>(lv) * dst_visit_bytes;
            if (contiguous_plane) {
                std::memcpy(d_v, s_v, static_cast<size_t>(dst_visit_bytes));
                continue;
            }
            for (int p = 0; p < 4; ++p) {
                if (plane_tok_bytes[p] == 0) continue;
                const uint64_t head_row_bytes = plane_tok_bytes[p] / kNumKVHeads;
                for (uint32_t kvh = 0; kvh < kNumKVHeads; ++kvh) {
                    unroll_ring_2d(s_v + static_cast<uint64_t>(kvh) * geom.swa_ring_cap * head_row_bytes,
                                   geom.swa_ring_cap,
                                   prompt_len,
                                   swa_rows,
                                   head_row_bytes,
                                   d_v + static_cast<uint64_t>(kvh) * swa_rows * head_row_bytes);
                }
                s_v += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
                d_v += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
            }
        }
    };

    const uint32_t rr          = geom.conv_ring_rows; // 19
    const uint32_t active_conv = std::min<uint32_t>(prompt_len, rr);
    const uint64_t stream_row_bytes[4] = {
        kKVDim * sizeof(uint16_t),      // k: 2048 B
        kKVDim * sizeof(uint16_t),      // v: 2048 B
        kHiddenSize * sizeof(uint16_t), // attn: 4608 B
        kHiddenSize * sizeof(uint16_t), // mlp: 4608 B
    };
    const uint64_t conv_visit_bytes = static_cast<uint64_t>(rr) *
        (stream_row_bytes[0] + stream_row_bytes[1] + stream_row_bytes[2] + stream_row_bytes[3]);

    auto copy_conv_range = [&](uint32_t v_begin, uint32_t v_end) noexcept {
        if (conv_bytes == 0 || slot.conv_rings.host_ptr == nullptr) return;
        const auto* src_conv = static_cast<const uint8_t*>(slot.conv_rings.host_ptr);
        uint8_t*    dst_conv = dst_base + swa_bytes;
        uint64_t off = static_cast<uint64_t>(v_begin) * conv_visit_bytes;
        const uint32_t pad_rows = rr - active_conv;
        for (uint32_t v = v_begin; v < v_end; ++v) {
            for (int s = 0; s < 4; ++s) {
                const uint64_t rbytes = stream_row_bytes[s];
                const uint64_t sbytes = static_cast<uint64_t>(rr) * rbytes;
                if (pad_rows > 0) {
                    std::memset(dst_conv + off, 0, static_cast<size_t>(pad_rows * rbytes));
                }
                unroll_ring_2d(src_conv + off,
                               rr,
                               prompt_len,
                               active_conv,
                               rbytes,
                               dst_conv + off + static_cast<uint64_t>(pad_rows) * rbytes);
                off += sbytes;
            }
        }
    };

    auto copy_dspark_part = [&](uint32_t part_id) noexcept {
        if (dspark_bytes == 0 || slot.dspark_kv_rings.host_ptr == nullptr ||
            slot.dspark_f_rnn_ring.host_ptr == nullptr) {
            return;
        }
        const auto* src_frnn = static_cast<const uint8_t*>(slot.dspark_f_rnn_ring.host_ptr);
        uint8_t*    dst_dsp  = dst_base + swa_bytes + conv_bytes;
        constexpr uint64_t kDsparkRowBytes = kKVDim * sizeof(uint16_t); // 2048 B
        const BufferView local_planes[4] = {dv.kv_k[0], dv.kv_v[0], dv.kv_k[2], dv.kv_v[2]};
        if (part_id < 4u) {
            const auto* s_p = static_cast<const uint8_t*>(local_planes[part_id].host_ptr);
            uint8_t*    d_p = dst_dsp + static_cast<uint64_t>(part_id) * dspark_local_rows * kDsparkRowBytes;
            unroll_ring_2d(s_p, dv.dspark_ring_cap, prompt_len, dspark_local_rows, kDsparkRowBytes, d_p);
        } else if (part_id == 4u) {
            if (dspark_l1_rows > 0) {
                uint8_t* dst_l1_k = dst_dsp + 4ULL * dspark_local_rows * kDsparkRowBytes;
                std::memcpy(dst_l1_k, dv.kv_k[1].host_ptr, static_cast<size_t>(dspark_l1_rows * kDsparkRowBytes));
            }
        } else if (part_id == 5u) {
            if (dspark_l1_rows > 0) {
                uint8_t* dst_l1_v = dst_dsp + (4ULL * dspark_local_rows + dspark_l1_rows) * kDsparkRowBytes;
                std::memcpy(dst_l1_v, dv.kv_v[1].host_ptr, static_cast<size_t>(dspark_l1_rows * kDsparkRowBytes));
            }
        } else if (part_id == 6u) {
            uint8_t* dst_frnn = dst_dsp + (4ULL * dspark_local_rows + 2ULL * dspark_l1_rows) * kDsparkRowBytes;
            const uint32_t frnn_cap    = kDsparkFRnnRingLen; // 64
            const uint32_t active_frnn = std::min<uint32_t>(prompt_len, frnn_cap);
            const uint64_t frnn_rbytes = kHiddenSize * sizeof(uint16_t);
            const uint32_t pad_frnn    = frnn_cap - active_frnn;
            if (pad_frnn > 0) {
                std::memset(dst_frnn, 0, static_cast<size_t>(pad_frnn * frnn_rbytes));
            }
            unroll_ring_2d(src_frnn,
                           frnn_cap,
                           prompt_len,
                           active_frnn,
                           frnn_rbytes,
                           dst_frnn + static_cast<uint64_t>(pad_frnn) * frnn_rbytes);
        }
    };

    auto copy_hot_slice = [&](size_t w, size_t n_workers) noexcept {
        if (hot_bytes == 0 || slot.full_hot_bf16.host_ptr == nullptr) return;
        const uint64_t chunk = hot_bytes / n_workers;
        const uint64_t beg   = static_cast<uint64_t>(w) * chunk;
        const uint64_t end   = (w + 1u == n_workers) ? hot_bytes : (beg + chunk);
        if (end > beg) {
            std::memcpy(dst_base + swa_bytes + conv_bytes + dspark_bytes + beg,
                        static_cast<const uint8_t*>(slot.full_hot_bf16.host_ptr) + beg,
                        static_cast<size_t>(end - beg));
        }
    };

#if defined(__APPLE__)
    const char* no_v017_http_env = std::getenv("DYNAMO_NO_V017_HTTP_OPT");
    const bool  use_v017_snap    = v010_snap_opt_enabled() &&
                                   !(no_v017_http_env != nullptr && no_v017_http_env[0] != '\0' &&
                                     std::strcmp(no_v017_http_env, "0") != 0);
    if (use_v017_snap && total_bytes >= (4ULL * 1024 * 1024)) {
        // v0.17.0: Balanced 16-worker USER_INTERACTIVE fan-out across 80 (visit, half-plane) SWA slices,
        // 48 conv visits (3/worker), evenly split DSpark L1/local planes, and full_hot_bf16 slices.
        constexpr size_t kWorkers = 16u;
        auto copy_swa_chunk = [&](size_t w) noexcept {
            if (swa_bytes == 0 || slot.swa_kv_rings.host_ptr == nullptr) return;
            const auto* src_swa = static_cast<const uint8_t*>(slot.swa_kv_rings.host_ptr);
            uint8_t*    dst_swa = dst_base;
            // Split 40 local visits x 2 halves (4 heads each) = 80 balanced chunks -> exact 5 chunks/worker!
            const uint32_t c_beg = static_cast<uint32_t>(w) * 5u;
            const uint32_t c_end = c_beg + 5u;
            for (uint32_t cid = c_beg; cid < c_end; ++cid) {
                const uint32_t lv    = cid >> 1u;
                const uint32_t h_beg = (cid & 1u) * (kNumKVHeads / 2u);
                const uint32_t h_end = h_beg + (kNumKVHeads / 2u);
                const uint8_t* s_v   = src_swa + static_cast<uint64_t>(lv) * src_visit_bytes;
                uint8_t*       d_v   = dst_swa + static_cast<uint64_t>(lv) * dst_visit_bytes;
                if (contiguous_plane) {
                    const uint64_t half_b = dst_visit_bytes >> 1u;
                    const uint64_t off_b  = (cid & 1u) ? half_b : 0ULL;
                    const uint64_t len_b  = (cid & 1u) ? (dst_visit_bytes - half_b) : half_b;
                    std::memcpy(d_v + off_b, s_v + off_b, static_cast<size_t>(len_b));
                    continue;
                }
                for (int p = 0; p < 4; ++p) {
                    if (plane_tok_bytes[p] == 0) continue;
                    const uint64_t head_row_bytes = plane_tok_bytes[p] / kNumKVHeads;
                    for (uint32_t kvh = h_beg; kvh < h_end; ++kvh) {
                        unroll_ring_2d(s_v + static_cast<uint64_t>(kvh) * geom.swa_ring_cap * head_row_bytes,
                                       geom.swa_ring_cap,
                                       prompt_len,
                                       swa_rows,
                                       head_row_bytes,
                                       d_v + static_cast<uint64_t>(kvh) * swa_rows * head_row_bytes);
                    }
                    s_v += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
                    d_v += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
                }
            }
        };
        auto copy_dspark_chunk = [&](size_t w) noexcept {
            if (dspark_bytes == 0 || slot.dspark_kv_rings.host_ptr == nullptr ||
                slot.dspark_f_rnn_ring.host_ptr == nullptr) {
                return;
            }
            if (w < 4u) {
                copy_dspark_part(static_cast<uint32_t>(w));
            } else if (w == 4u) {
                copy_dspark_part(6u);
            }
            if (dspark_l1_rows > 0u) {
                constexpr uint64_t kDsparkRowBytes = kKVDim * sizeof(uint16_t);
                uint8_t* dst_dsp = dst_base + swa_bytes + conv_bytes;
                const uint64_t l1_bytes = static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
                const uint64_t chunk    = l1_bytes / kWorkers;
                const uint64_t beg      = static_cast<uint64_t>(w) * chunk;
                const uint64_t end      = (w + 1u == kWorkers) ? l1_bytes : (beg + chunk);
                if (end > beg) {
                    uint8_t* dst_l1_k = dst_dsp + 4ULL * dspark_local_rows * kDsparkRowBytes;
                    uint8_t* dst_l1_v = dst_dsp + (4ULL * dspark_local_rows + dspark_l1_rows) * kDsparkRowBytes;
                    std::memcpy(dst_l1_k + beg, static_cast<const uint8_t*>(dv.kv_k[1].host_ptr) + beg, static_cast<size_t>(end - beg));
                    std::memcpy(dst_l1_v + beg, static_cast<const uint8_t*>(dv.kv_v[1].host_ptr) + beg, static_cast<size_t>(end - beg));
                }
            }
        };
        struct ParallelCtx17 {
            decltype(copy_swa_chunk)*    swa_fn;
            decltype(copy_conv_range)*   conv_fn;
            decltype(copy_dspark_chunk)* dsp_fn;
            decltype(copy_hot_slice)*    hot_fn;
        } pctx{&copy_swa_chunk, &copy_conv_range, &copy_dspark_chunk, &copy_hot_slice};
        dispatch_apply_f(kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &pctx,
                         [](void* raw, size_t w) {
                             auto* c = static_cast<ParallelCtx17*>(raw);
                             (*c->swa_fn)(w);
                             const uint32_t cb = static_cast<uint32_t>(w) * 3u;
                             const uint32_t ce = std::min<uint32_t>(kNumVisits, cb + 3u);
                             (*c->conv_fn)(cb, ce);
                             (*c->dsp_fn)(w);
                             (*c->hot_fn)(w, kWorkers);
                         });
    } else if (v010_snap_opt_enabled() && total_bytes >= (4ULL * 1024 * 1024)) {
        // Single 10-worker GCD parallel fan-out across SWA (4 visits/w), Conv (4-5 visits/w),
        // DSpark planes (w=0..6), and full_hot_bf16 (1/10 slice/w) to saturate M5 Max P-core UMEM BW.
        constexpr size_t kWorkers = 10u;
        struct ParallelCtx {
            decltype(copy_swa_range)*   swa_fn;
            decltype(copy_conv_range)*  conv_fn;
            decltype(copy_dspark_part)* dsp_fn;
            decltype(copy_hot_slice)*   hot_fn;
        } pctx{&copy_swa_range, &copy_conv_range, &copy_dspark_part, &copy_hot_slice};
        dispatch_apply_f(kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &pctx,
                         [](void* raw, size_t w) {
                             auto* c = static_cast<ParallelCtx*>(raw);
                             const uint32_t sb = static_cast<uint32_t>(w) * 4u;
                             const uint32_t se = std::min<uint32_t>(kNumLocalVisits, sb + 4u);
                             (*c->swa_fn)(sb, se);
                             const uint32_t cb = static_cast<uint32_t>((w * kNumVisits) / kWorkers);
                             const uint32_t ce = static_cast<uint32_t>(((w + 1u) * kNumVisits) / kWorkers);
                             (*c->conv_fn)(cb, ce);
                             if (w < 7u) (*c->dsp_fn)(static_cast<uint32_t>(w));
                             (*c->hot_fn)(w, kWorkers);
                         });
    } else if (swa_bytes >= (16ULL * 1024 * 1024)) {
        struct Ctx { decltype(copy_swa_range)* fn; } ctx{&copy_swa_range};
        dispatch_apply_f(4, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                         [](void* raw, size_t chunk_idx) {
                             auto* c = static_cast<Ctx*>(raw);
                             uint32_t b = static_cast<uint32_t>(chunk_idx) * 10u;
                             uint32_t e = std::min<uint32_t>(kNumLocalVisits, b + 10u);
                             (*c->fn)(b, e);
                         });
        copy_conv_range(0, kNumVisits);
        for (uint32_t pid = 0; pid < 7u; ++pid) copy_dspark_part(pid);
        copy_hot_slice(0, 1);
    } else {
        copy_swa_range(0, kNumLocalVisits);
        copy_conv_range(0, kNumVisits);
        for (uint32_t pid = 0; pid < 7u; ++pid) copy_dspark_part(pid);
        copy_hot_slice(0, 1);
    }
#else
    copy_swa_range(0, kNumLocalVisits);
    copy_conv_range(0, kNumVisits);
    for (uint32_t pid = 0; pid < 7u; ++pid) copy_dspark_part(pid);
    copy_hot_slice(0, 1);
#endif

    (void)stream;
    return Status::Ok();
}

Status restore_leaf_ring_snapshot(SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  MetalCommandStream& stream,
                                  const LeafRingSnapshotData& snap,
                                  uint32_t resume_len) {
    (void)stream;
    if (!snap.payload.valid() || snap.prompt_len == 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "restore_leaf_ring_snapshot: invalid snapshot");
    }
    if (resume_len == 0 || resume_len > snap.prompt_len ||
        (snap.prompt_len - resume_len) > kRingMargin) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "restore_leaf_ring_snapshot: resume_len outside [prompt_len - kRingMargin, prompt_len]");
    }

    const uint8_t* src_base = snap.payload.ptr;
    const uint32_t backoff  = snap.prompt_len - resume_len;
    const uint32_t swa_rows = snap.swa_rows;
    const uint32_t swa_restore_rows = (swa_rows > backoff) ? (swa_rows - backoff) : 0u;

    // 1. Restore 40 SWA-1024 visits into slot.swa_kv_rings at exact (pos % 1040) ring slots
    const uint64_t plane_tok_bytes[4] = {
        geom.k_data_tok_bytes,
        geom.v_data_tok_bytes,
        geom.k_scale_tok_bytes,
        geom.v_scale_tok_bytes,
    };
    const uint64_t src_visit_bytes = static_cast<uint64_t>(swa_rows) * geom.visit_token_bytes;
    const uint64_t dst_visit_bytes = static_cast<uint64_t>(geom.swa_ring_cap) * geom.visit_token_bytes;

    auto restore_swa_range = [&](uint32_t lv_begin, uint32_t lv_end) noexcept {
        if (snap.swa_bytes == 0 || slot.swa_kv_rings.host_ptr == nullptr) return;
        const uint8_t* src_swa = src_base;
        auto*          dst_swa = static_cast<uint8_t*>(slot.swa_kv_rings.host_ptr);
        for (uint32_t lv = lv_begin; lv < lv_end; ++lv) {
            const uint8_t* s_v = src_swa + static_cast<uint64_t>(lv) * src_visit_bytes;
            uint8_t*       d_v = dst_swa + static_cast<uint64_t>(lv) * dst_visit_bytes;
            for (int p = 0; p < 4; ++p) {
                if (plane_tok_bytes[p] == 0) continue;
                const uint64_t head_row_bytes = plane_tok_bytes[p] / kNumKVHeads;
                for (uint32_t kvh = 0; kvh < kNumKVHeads; ++kvh) {
                    reroll_ring_2d(s_v + static_cast<uint64_t>(kvh) * swa_rows * head_row_bytes,
                                   geom.swa_ring_cap,
                                   snap.prompt_len,
                                   swa_rows,
                                   swa_restore_rows,
                                   head_row_bytes,
                                   d_v + static_cast<uint64_t>(kvh) * geom.swa_ring_cap * head_row_bytes);
                }
                s_v += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
                d_v += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
            }
        }
    };

#if defined(__APPLE__)
    if (v010_snap_opt_enabled() && snap.swa_bytes >= (4ULL * 1024 * 1024)) {
        struct RestoreCtx { decltype(restore_swa_range)* fn; } rctx{&restore_swa_range};
        dispatch_apply_f(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &rctx,
                         [](void* raw, size_t w) {
                             auto* c = static_cast<RestoreCtx*>(raw);
                             const uint32_t b = static_cast<uint32_t>(w) * 5u;
                             const uint32_t e = std::min<uint32_t>(kNumLocalVisits, b + 5u);
                             (*c->fn)(b, e);
                         });
    } else {
        restore_swa_range(0, kNumLocalVisits);
    }
#else
    restore_swa_range(0, kNumLocalVisits);
#endif

    // 2. Restore 48x4 Short-Conv causal rings into slot.conv_rings at exact (pos % 19) ring slots
    if (snap.conv_bytes > 0 && slot.conv_rings.host_ptr != nullptr) {
        const uint8_t* src_conv = src_base + snap.swa_bytes;
        auto*          dst_conv = static_cast<uint8_t*>(slot.conv_rings.host_ptr);

        const uint32_t rr = geom.conv_ring_rows; // 19
        const uint32_t active_conv = std::min<uint32_t>(snap.prompt_len, rr);
        const uint32_t restore_conv = (active_conv > backoff) ? (active_conv - backoff) : 0u;
        const uint32_t pad_rows = rr - active_conv;
        const uint64_t stream_row_bytes[4] = {
            kKVDim * sizeof(uint16_t),
            kKVDim * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
        };

        uint64_t off = 0;
        for (uint32_t v = 0; v < kNumVisits; ++v) {
            for (int s = 0; s < 4; ++s) {
                uint64_t rbytes = stream_row_bytes[s];
                uint64_t sbytes = static_cast<uint64_t>(rr) * rbytes;
                reroll_ring_2d(src_conv + off + static_cast<uint64_t>(pad_rows) * rbytes,
                               rr,
                               snap.prompt_len,
                               active_conv,
                               restore_conv,
                               rbytes,
                               dst_conv + off);
                off += sbytes;
            }
        }
    }

    // 3. Restore DSpark persistent state (L0 & L2 1040-row rings + L1 UNBOUNDED linear + 64-row f_rnn ring)
    if (snap.dspark_bytes > 0 && snap.has_dspark_state &&
        slot.dspark_kv_rings.host_ptr != nullptr &&
        slot.dspark_f_rnn_ring.host_ptr != nullptr) {
        const DSparkKVViews dv   = get_dspark_kv_views(slot);
        const uint8_t* src_dsp   = src_base + snap.swa_bytes + snap.conv_bytes;
        auto*          dst_frnn  = static_cast<uint8_t*>(slot.dspark_f_rnn_ring.host_ptr);

        const uint32_t dspark_local_rows    = std::min<uint32_t>(snap.prompt_len, dv.dspark_ring_cap);
        const uint32_t dspark_local_restore = (dspark_local_rows > backoff) ? (dspark_local_rows - backoff) : 0u;
        const uint32_t dspark_l1_rows       = snap.dspark_ctx_rows;
        const uint32_t dspark_l1_restore    = std::min({dspark_l1_rows, resume_len, dv.dspark_l1_cap});
        constexpr uint64_t kDsparkRowBytes  = kKVDim * sizeof(uint16_t);

        const BufferView local_planes[4] = {dv.kv_k[0], dv.kv_v[0], dv.kv_k[2], dv.kv_v[2]};
        for (uint64_t p = 0; p < 4; ++p) {
            const uint8_t* s_p = src_dsp + p * dspark_local_rows * kDsparkRowBytes;
            auto*          d_p = static_cast<uint8_t*>(local_planes[p].host_ptr);
            reroll_ring_2d(s_p, dv.dspark_ring_cap, snap.prompt_len,
                           dspark_local_rows, dspark_local_restore, kDsparkRowBytes, d_p);
        }

        const uint8_t* src_l1_k = src_dsp + 4ULL * dspark_local_rows * kDsparkRowBytes;
        const uint8_t* src_l1_v = src_l1_k + static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
        if (dspark_l1_restore > 0 && dv.kv_k[1].host_ptr != nullptr && dv.kv_v[1].host_ptr != nullptr) {
            std::memcpy(dv.kv_k[1].host_ptr, src_l1_k, static_cast<size_t>(dspark_l1_restore * kDsparkRowBytes));
            std::memcpy(dv.kv_v[1].host_ptr, src_l1_v, static_cast<size_t>(dspark_l1_restore * kDsparkRowBytes));
        }

        const uint8_t* src_frnn = src_l1_v + static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
        const uint32_t frnn_cap     = kDsparkFRnnRingLen; // 64
        const uint32_t active_frnn  = std::min<uint32_t>(snap.prompt_len, frnn_cap);
        const uint32_t restore_frnn = (active_frnn > backoff) ? (active_frnn - backoff) : 0u;
        const uint32_t pad_frnn     = frnn_cap - active_frnn;
        const uint64_t frnn_rbytes  = kHiddenSize * sizeof(uint16_t);
        reroll_ring_2d(src_frnn + static_cast<uint64_t>(pad_frnn) * frnn_rbytes,
                       frnn_cap,
                       snap.prompt_len,
                       active_frnn,
                       restore_frnn,
                       frnn_rbytes,
                       dst_frnn);
    }

    // 4. Restore full_hot_bf16
    if (snap.hot_bf16_bytes > 0 && slot.full_hot_bf16.host_ptr != nullptr &&
        slot.full_hot_bf16.size >= snap.hot_bf16_bytes) {
        std::memcpy(slot.full_hot_bf16.host_ptr,
                    src_base + snap.swa_bytes + snap.conv_bytes + snap.dspark_bytes,
                    static_cast<size_t>(snap.hot_bf16_bytes));
    }

    return Status::Ok();
}

std::vector<uint32_t> find_inkling_turn_boundaries(const int32_t* token_ids, uint32_t num_tokens) {
    std::vector<uint32_t> boundaries;
    if (token_ids == nullptr || num_tokens == 0) return boundaries;
    for (uint32_t i = 0; i < num_tokens; ++i) {
        if (token_ids[i] == kTokEndMessage || token_ids[i] == kTokEos) {
            boundaries.push_back(i + 1u);
        }
    }
    return boundaries;
}

} // namespace dynamo::cache

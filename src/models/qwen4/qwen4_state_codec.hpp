#pragma once

// src/models/qwen4/qwen4_state_codec.hpp — Qwen4 per-slot recurrent state + `cache::RecurrentStateCodec`.
//
// Qwen4SlotState (roadmap §6.2), one per KV-manager slot, bound through `SequenceKVState::family`:
//   gdn_state[2]  F32  [L_gdn, Hv, 128, 128]  (index `gdn_cur` = committed; the other half is the M3 verify buffer)
//   gdn_conv[2]   BF16 [L_gdn, 3, C_gdn]      (ping-pong: gdn_conv requires state_out != state_in)
//   gdn_tape      U8   [7, L_gdn, tape_row]   (M3 commit-by-replay; reserved so the wired budget matches §8.1;
//                                              16 rows whenever the engine's R <= 16 tree / P6R linear infra is on)
//   ple_ring[2]   BF16 [9, hc * D]            (ping-pong: ple_conv requires ring_out != ring_in)
//   ple_ctx       I32  [2]                    (last two ids; [EOS, EOS] at sequence start)
//   qsa_tail      BF16 [L_full, 4, 128]       (raw indexer k of the incomplete group, slot = pos % 4)
//   qsa_keys[l]   BF16 [ceil(max_len/4), 128] per full layer (contiguous QSA pool read by the kernels; full pages are
//                 mirrored into the paged KV pool's index plane before radix insertion, see mirror_qsa_keys_to_pool)
//   mtp_last_x    BF16 [1, hc * D]            (with_mtp: trunk streams X[N - 1] of the last committed row; the MTP
//                                              row N - 1 pairs it with the NEXT token, which is not known yet)
// Wired state = everything except qsa_keys (unwired, demand-paged): ~129 MiB on 35B.
//
// MTP (with_mtp, M3): the MTP layer is one more paged full-attention layer f_mtp = num_full(); qsa_tail / qsa_keys
// cover num_full() + 1 layers. MTP KV row c holds (X[c], token[c + 1]) at RoPE position c + 1, QSA grouped by c.
//
// Snapshot sections (layout v1 / v2 = with_mtp, offsets 16 KiB aligned; captured exactly at a 64-token grid point N):
//   GDNS gdn_state[cur] | GDNC gdn_conv[cur] | QSAT qsa_tail | PLEC ple_ring[cur] ++ ple_ctx |
//   PKVS for each paged layer: K rows [floor256(N), N) | V rows [floor256(N), N) | QSA keys of groups [floor256(N)/4, N/4)
//   | MTPX (v2 only) mtp_last_x ++ U32 {mtp_ready, 0, 0, 0}
// Capture/restore are CPU memcpys on shared buffers; callers guarantee the GPU is idle for the slot.

#include "qwen4_config.hpp"
#include "qwen4_constants.hpp"

#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace dynamo::qwen4 {

// R2 single-pass prefix snapshot: the recurrent sections of a snapshot at `prompt_len`, written by the GPU in the
// prompt pass that crosses it, so capture() can run later (after the request finished) although the live state has
// moved on. Unwired and demand-paged: a slot that never captures costs no RAM. Paged K / V rows and QSA keys below
// prompt_len are immutable once written and are read from their live buffers.
struct StagedSnapshot {
    MetalBuffer gdn_state, gdn_conv, ple_ring, qsa_tail, mtp_last_x;
    int32_t     ple_ctx[2] = {0, 0};
    uint32_t    prompt_len = 0;
    bool        mtp_ready  = false;
    bool        valid      = false;
    bool        allocated() const noexcept { return gdn_state.valid(); }
};

struct Qwen4SlotState final : FamilySlotState {
    StagedSnapshot             staged;
    std::array<MetalBuffer, 2> gdn_state;
    std::array<MetalBuffer, 2> gdn_conv;
    MetalBuffer                gdn_tape;
    std::array<MetalBuffer, 2> ple_ring;
    MetalBuffer                qsa_tail;
    std::vector<MetalBuffer>   qsa_keys;      // [L_full (+ 1 MTP)]
    MetalBuffer                mtp_last_x;    // with_mtp: BF16 [1, hc * D]
    uint32_t gdn_cur  = 0;
    uint32_t conv_cur = 0;
    uint32_t ple_cur  = 0;
    int32_t  ple_ctx[2] = {0, 0};
    uint32_t qsa_groups_cap = 0;
    bool     with_mtp  = false;
    // MTP KV rows [0, seq_len - 1) are committed and mtp_last_x = X[seq_len - 1]. Cleared (sticky until the slot is
    // reset) whenever the trunk advances without the MTP layer (batched decode B > 1, spec bypassed).
    bool     mtp_ready = false;
    // M4 fused Commit + Next-Draft (greedy MTP): drafts for the NEXT spec step, computed in the previous step's
    // commit frame. Valid only for the exact (seq_len, last token, k) they were drafted for. Host-only (not wired,
    // never snapshotted); consumed / cleared by every spec step, plain decode, prompt pass, reset and restore.
    // P6R: sized for the linear R <= 16 chain (k <= kMaxSpecKLinearR16); T > 0 fusion (cached_sampled) additionally
    // keys the cache on the exact temperature + request seed the chain was sampled with (the engine-side qprobs cache
    // carries the matching draft distributions). Every field below cached_mtp_valid is meaningful only while it is
    // true (Qwen4SlotState::reset / Qwen4StateCodec::restore clear cached_mtp_valid).
    bool                                    cached_mtp_valid = false;
    uint32_t                                cached_S         = 0;
    int32_t                                 cached_t0        = -1;
    uint32_t                                cached_k         = 0;
    std::array<int32_t, kMaxSpecKLinearR16> cached_drafts{};
    bool                                    cached_sampled   = false; // P6R: drafts sampled at T > 0 (else greedy)
    float                                   cached_temp      = 0.0f;  // P6R: temperature of the sampled chain
    uint64_t                                cached_seed      = 0;     // P6R: request seed (Philox key ^ draft salt)
    // P6i fused Commit + Next-DFlash2-Draft (greedy): the drafter's block pass + target top-16 for the NEXT DFlash2
    // step, computed in the previous verify step's commit frame (rows 1..k of the block: k * kDfTopK candidates).
    // Valid only for the exact (seq_len, last token, k) they were drafted for. Host-only (not wired, never
    // snapshotted / serialized); consumed or cleared by every DFlash2 step, any other step that mutates the slot
    // (plain decode, verify, tree verify, MTP spec step, prompt pass) and by the engine on reset / restore.
    // (Qwen4StateCodec::reset / restore do not know these fields: the engine clears them at its call sites.)
    bool                                         cached_df_valid = false;
    uint32_t                                     cached_df_S     = 0;
    int32_t                                      cached_df_t0    = -1;
    uint32_t                                     cached_df_k     = 0;
    std::array<float, kMaxSpecK * kDfTopK>       cached_df_val{};
    std::array<int32_t, kMaxSpecK * kDfTopK>     cached_df_id{};

    static Status create(MetalDevice& device, const Qwen4Config& cfg, uint32_t max_model_len,
                         std::unique_ptr<Qwen4SlotState>* out, bool with_mtp = false,
                         uint32_t gdn_tape_rows = kGdnTapeRows);
    // Allocate the staging buffers on first use (idempotent).
    Status   ensure_staged(MetalDevice& device, const Qwen4Config& cfg);
    // Zero every recurrent buffer and reset cursors / n-gram context (cold admission).
    void     reset(int32_t eos) noexcept;
    uint64_t wired_bytes() const noexcept;
    void     for_each_wired(void (*fn)(void*, const MetalBuffer&), void* ctx) const;
};

class Qwen4StateCodec final : public RecurrentStateCodec {
public:
    explicit Qwen4StateCodec(const Qwen4Config& cfg, bool with_mtp = false);
    bool with_mtp() const noexcept { return with_mtp_; }
    // Paged full-attention layers handled by the codec: num_full() (+ 1 MTP layer when with_mtp).
    uint32_t paged_layers() const noexcept { return cfg_.num_full() + (with_mtp_ ? 1u : 0u); }

    // The manager is created with this codec, so the back-pointer is bound right after KVCacheManager::create.
    void set_manager(const KVCacheManager* mgr) noexcept { mgr_ = mgr; }

    ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
    uint16_t layout_version() const noexcept override;
    uint32_t resume_granularity() const noexcept override;
    uint32_t max_resume_backoff() const noexcept override { return 0; }
    uint32_t min_pass_rows() const noexcept override { return 0; }
    bool     is_snapshot_boundary(int32_t token_id) const noexcept override;
    uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept override;
    Status   capture(const SequenceKVState& slot, MetalCommandStream& stream, uint32_t prompt_len,
                     RecurrentStateSnapshot* out) override;
    Status   restore(SequenceKVState& slot, MetalCommandStream& stream, const RecurrentStateSnapshot& snap,
                     uint32_t resume_len) override;

    // Copy the QSA keys of the FULL pages [first_token / pt, n_tokens / pt) into the pool's index plane (before
    // radix insertion). `first_token` is the resume cursor of this sequence: every full page below
    // first_token / pt was restored from the radix tree and is SHARED (pinned, readable concurrently by the SSD
    // writers and other slots' restores), so it is never written. The page holding first_token (when it is not
    // page-aligned) is exclusively owned: the engine's lookup re-queries with a truncated prompt whenever that page
    // could have been restored from the radix tree (ensure_capacity does not copy-on-write a radix page held by a
    // single slot), so it is always freshly allocated.
    // `written` (optional) receives the physical page ids written.
    Status mirror_qsa_keys_to_pool(const SequenceKVState& slot, uint32_t first_token, uint32_t n_tokens,
                                   std::vector<int32_t>* written = nullptr) const;

    // MTP only: copy the MTP layer's (f_mtp = num_full) QSA keys of the single full page `page_index` into the pool
    // index plane of slot.full_page_ids[page_index]. Used for the page below the resume cursor that the engine
    // copy-on-wrote to rewrite MTP row resume - 1 (a page-aligned resume): that page is private to the slot (never
    // a shared radix page), and its trunk planes are untouched. `written` (optional) receives the page id.
    Status mirror_mtp_qsa_keys_page(const SequenceKVState& slot, uint32_t page_index,
                                    std::vector<int32_t>* written = nullptr) const;

private:
    static constexpr uint32_t kMaxSections = 6;
    struct Layout {
        uint32_t n = 5;                                  // section count (6 with MTPX)
        uint32_t tag[kMaxSections]{};
        uint64_t size[kMaxSections]{};
        uint64_t off[kMaxSections]{};
        uint64_t total = 0;
        uint32_t partial_rows = 0, partial_groups = 0, base = 0;
    };
    Layout   layout_for(uint32_t prompt_len) const noexcept;
    uint32_t page_tokens() const noexcept;

    Qwen4Config            cfg_;
    bool                   with_mtp_ = false;
    const KVCacheManager*  mgr_ = nullptr;
};

} // namespace dynamo::qwen4

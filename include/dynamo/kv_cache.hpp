#pragma once

// include/dynamo/kv_cache.hpp — Frozen v2 family-agnostic paged KV pool, opaque recurrent/ring state
// snapshots, and F_NOCACHE SSD radix cache contract (roadmap §6).
//
// Implemented in `src/cache/` (`dynamo_cache`):
//   - Full-attention KV planes are paged in `page_tokens`-token Global Pages (1:1 with SSD `.ips`), sized by a
//     backend-supplied `KVGeometrySpec` (Inkling2 8 full visits x 8 x 128; Qwen4 10 (+1 MTP) layers x 2 x 256
//     + QSA compressed keys). The pool is UNWIRED and demand-paged (`alloc_unwired_shared`).
//   - All other per-sequence state (Inkling SWA/conv/DSpark rings, Qwen4 DeltaNet/conv/PLE/QSA tails) lives in a
//     family-owned `FamilySlotState` and is captured/restored ONLY through the family's `RecurrentStateCodec`
//     as an opaque, sectioned `RecurrentStateSnapshot` (RAM L1 and SSD `.idt` payload).
//   - Prefix resume alignment is codec-parameterized (`resume_granularity`, `max_resume_backoff`,
//     `min_pass_rows`); Inkling2 reproduces v0.18.0 exactly (17-row backoff within kRingMargin = 16).
//   - NVMe SSD tier uses `fcntl(fd, F_NOCACHE, 1)` + `F_RDAHEAD = 0`; every I/O is 16 KiB aligned.
//
// FAMILY ISOLATION: no family constant (vocab, head_dim, layer counts, token ids) appears here.

#include "armature/cache.hpp"
#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace dynamo {

// Shared logical KV geometry, SSD header layouts and 16 KiB-aligned host buffers come from `armature`
// (third_party/armature `armature_cache`): constants, `snapshot_tag`, `KVGeometrySpec`, `KVPoolGeometry`
// (+ `compute`), `SnapshotSectionDesc`, `SsdGlobalPageHeader`, `SsdLeafTailHeaderV2`, `cache::AlignedBuffer`.
using armature::kDefaultGlobalPageTokens;
using armature::kRingMargin;
using armature::kSsdFileAlign;           // 16 KiB Apple Silicon PAGE_SIZE (XNU F_NOCACHE + F_RDAHEAD=0)
using armature::kSsdFormatVersionV2;
using armature::kMaxSnapshotSections;
using armature::kSsdGlobalPageMagic;     // "IDKP" (.ips)
using armature::kSsdLeafTailMagic;       // "IDKT" (.idt)
using armature::snapshot_tag;            // Little-endian FourCC, e.g. snapshot_tag('G','D','N','S')

// ============================================================================
// 6.1 Geometry
// ============================================================================
using KVGeometrySpec = armature::KVGeometrySpec;  // supplied by ModelBackend::kv_geometry_spec
using KVPoolGeometry = armature::KVPoolGeometry;  // `compute()` validates spec and fills every byte count

namespace cache {
using AlignedBuffer = armature::cache::AlignedBuffer;  // pooled, pre-faulted (rollback `DYNAMO_NO_V010_SNAP_OPT=1`)
} // namespace cache

// ============================================================================
// 6.2 Generic slot vs family slot state
// ============================================================================
// Family-owned per-slot state (InklingSlotState / Qwen4SlotState, both `final`). The cache never looks
// inside; the owning engine `static_cast`s to its concrete type. Destructor only — never called per step.
struct FamilySlotState {
    virtual ~FamilySlotState() = default;
};

// Generic per-sequence state bound to one scheduler slot, owned by KVCacheManager.
struct SequenceKVState {
    uint32_t seq_id       = 0;
    uint32_t seq_len      = 0;           // Committed tokens in cache
    uint32_t snapshot_len = 0;           // Prompt-boundary snapshot length (0 if none)
    KVDtype  kv_dtype     = KVDtype::BF16;
    std::vector<int32_t> full_page_ids;  // Physical page ids (each holds page_tokens tokens of every full layer)
    BufferView full_page_table_gpu;      // I32[max_pages] mirrored to GPU
    BufferView full_hot_bf16;            // sink anchor + hot tail BF16 (quantized KV with sink/hot spec only)
    FamilySlotState* family = nullptr;   // owned by the family engine; static_cast to the concrete type
};

// ============================================================================
// 6.3 Opaque sectioned snapshots
// ============================================================================
// tag: snapshot_tag(...) FourCC (family-defined); flags: family-defined; offset: 16 KiB-aligned payload offset.
using SnapshotSectionDesc = armature::SnapshotSectionDesc;
static_assert(sizeof(SnapshotSectionDesc) == 24, "SnapshotSectionDesc frozen at 24 B");

struct RecurrentStateSnapshot {            // RAM form (L1); also the .idt payload
    Hash256       entry_hash{}, build_fp{};
    uint32_t      prompt_len     = 0;      // exact captured position
    ModelFamily   family         = ModelFamily::Unknown;
    uint16_t      layout_version = 0;      // family codec layout version
    uint32_t      num_sections   = 0;
    std::array<SnapshotSectionDesc, kMaxSnapshotSections> sections{};  // offsets 16 KiB-aligned
    cache::AlignedBuffer payload;          // posix_memalign(16384), pooled & pre-faulted (v0.10 opt)
    uint64_t payload_bytes() const noexcept;
};

// One per family engine; boundary-only calls (admission / step boundary), never inside layer loops.
class RecurrentStateCodec {
public:
    virtual ~RecurrentStateCodec() = default;
    virtual ModelFamily family() const noexcept = 0;
    virtual uint16_t layout_version() const noexcept = 0;
    virtual uint32_t resume_granularity() const noexcept = 0;   // Inkling2 1    | Qwen4 64
    virtual uint32_t max_resume_backoff() const noexcept = 0;   // Inkling2 16   | Qwen4 0
    virtual uint32_t min_pass_rows() const noexcept = 0;        // Inkling2 17   | Qwen4 0 (grid rule instead)
    virtual bool     is_snapshot_boundary(int32_t token_id) const noexcept = 0;  // turn delimiters
    virtual uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept = 0;
    virtual Status   capture(const SequenceKVState& slot, MetalCommandStream& stream, uint32_t prompt_len,
                             RecurrentStateSnapshot* out) = 0;
    virtual Status   restore(SequenceKVState& slot, MetalCommandStream& stream, const RecurrentStateSnapshot& snap,
                             uint32_t resume_len) = 0;
};

// ============================================================================
// 6.4 SSD headers v2 (16 KiB, F_NOCACHE + F_RDAHEAD=0, all I/O 16 KiB-aligned)
// Readers reject format_version != 2 or a model_family / layout_version mismatch as a cache MISS.
// ============================================================================
// Layouts are defined by `armature` (byte-identical to the frozen v1/v2 headers; proven below).
// Shared content-addressed global page (<dir>/<fp>/pages/<hex>.ips). Same byte layout as v1.
using SsdGlobalPageHeader = armature::SsdGlobalPageHeader;
static_assert(sizeof(SsdGlobalPageHeader) == 16384,                "SsdGlobalPageHeader frozen at 16 KiB");
static_assert(sizeof(SsdGlobalPageHeader) == kSsdFileAlign,        "SsdGlobalPageHeader frozen at 16 KiB");
static_assert(offsetof(SsdGlobalPageHeader, kv_dtype)       == 12, "v1 layout");
static_assert(offsetof(SsdGlobalPageHeader, num_full_layers) == 13, "v1 num_full_visits slot");
static_assert(offsetof(SsdGlobalPageHeader, model_family)   == 14, "v1 reserved_u16 slot");
static_assert(offsetof(SsdGlobalPageHeader, payload_bytes)  == 24, "v1 layout");
static_assert(offsetof(SsdGlobalPageHeader, build_fp)       == 32, "v1 layout");
static_assert(offsetof(SsdGlobalPageHeader, prefix_hash)    == 64, "v1 layout");
static_assert(offsetof(SsdGlobalPageHeader, padding)        == 96, "v1 layout");

// Prompt-boundary leaf tail snapshot (<dir>/<fp>/tails/<hex>.idt), format_version 2. Payload is the
// RecurrentStateSnapshot sections (stored UNROLLED, never raw ring cursors).
using SsdLeafTailHeaderV2 = armature::SsdLeafTailHeaderV2;
static_assert(sizeof(SsdLeafTailHeaderV2) == 16384,               "SsdLeafTailHeaderV2 frozen at 16 KiB");
static_assert(sizeof(SsdLeafTailHeaderV2) == kSsdFileAlign,       "SsdLeafTailHeaderV2 frozen at 16 KiB");
static_assert(offsetof(SsdLeafTailHeaderV2, model_family)   == 12, "v2 layout");
static_assert(offsetof(SsdLeafTailHeaderV2, payload_bytes)  == 24, "v2 layout");
static_assert(offsetof(SsdLeafTailHeaderV2, entry_hash)     == 64, "v2 layout");
static_assert(offsetof(SsdLeafTailHeaderV2, sections)       == 96, "v2 layout");
static_assert(offsetof(SsdLeafTailHeaderV2, padding)        == 480, "v2 layout");

// ============================================================================
// Prefix lookup result & bitwise resume alignment
// ============================================================================
struct PrefixMatch {
    uint32_t matched_tokens    = 0; // Effective resume cursor AFTER codec-parameterized alignment/backoff
    uint32_t raw_matched       = 0; // Longest cached prefix before alignment
    uint32_t snapshot_len      = 0; // Prompt length of the restored leaf snapshot (0 if none)
    bool     from_ram          = false;
    bool     from_ssd          = false;
    bool     has_leaf_snapshot = false;
    double   ssd_load_ms       = 0.0;
    uint64_t ssd_read_bytes    = 0;
    std::vector<int32_t> matched_full_page_ids;
};

// Exact bitwise-safe resume length, parameterized by the family codec:
//   - If the uncached suffix `rem = prompt_len - candidate_resume` is shorter than `min_pass_rows`, back off by
//     `min_pass_rows - rem` so the suffix runs through the same prefill kernels as a cold pass.
//   - The (backed-off) resume must stay inside `[snapshot_len - max_backoff, snapshot_len]`, else 0 (cold).
// Inkling2 (`min_pass_rows = 17`, `max_backoff = kRingMargin = 16`) is identical to v0.18.0.
// Qwen4 (`0`, `0`) resumes only exactly at the snapshot (callers pass grid-floored candidates, §6.6).
constexpr uint32_t align_resume_len_bitwise(uint32_t prompt_len,
                                            uint32_t candidate_resume,
                                            uint32_t snapshot_len,
                                            uint32_t max_backoff,
                                            uint32_t min_pass_rows) noexcept {
    if (candidate_resume == 0 || prompt_len == 0 || prompt_len <= min_pass_rows) return 0;
    uint32_t resume = candidate_resume;
    if (resume >= prompt_len) {
        resume = prompt_len - 1;
    }
    const uint32_t rem = prompt_len - resume;
    if (rem < min_pass_rows) {
        const uint32_t needed_backoff = min_pass_rows - rem;
        if (resume <= needed_backoff) return 0;
        resume -= needed_backoff;
    }
    // Verify the backed-off resume remains inside [snapshot_len - max_backoff, snapshot_len].
    if (snapshot_len > 0) {
        if (resume > snapshot_len || (snapshot_len - resume) > max_backoff) {
            return 0; // Outside ring margin: fall back cleanly to cold prefill
        }
    }
    return resume;
}

// ============================================================================
// KV cache manager (pool + RAM radix tree + SSD tier)
// ============================================================================
class KVCacheManager {
public:
    virtual ~KVCacheManager() = default;

    // `geom` comes from KVPoolGeometry::compute(backend->kv_geometry_spec(...)); `codec` (owned by the family
    // engine, must outlive the manager) captures/restores the family's recurrent/ring state; `build_fp`
    // salts model_family, bundle format_version, weight tier, KV dtype, chunk size and codec layout_version.
    static Status create(MetalDevice& device,
                         const EngineConfig& cfg,
                         const KVPoolGeometry& geom,
                         RecurrentStateCodec* codec,
                         const Hash256& build_fp,
                         std::unique_ptr<KVCacheManager>* out);

    // Allocate / release one of `max_num_seqs` sequence slots.
    virtual Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) = 0;
    virtual void   release_slot(uint32_t seq_id) = 0;

    // Lookup longest cached prefix across RAM radix tree + NVMe SSD (`F_NOCACHE` pread), materialize matched
    // Global Pages, restore the leaf snapshot through the codec, and apply codec resume alignment.
    virtual Status lookup_and_restore(SequenceKVState& slot,
                                      MetalCommandStream& stream,
                                      const int32_t* token_ids,
                                      uint32_t num_tokens,
                                      PrefixMatch* out_match) = 0;

    // Ensure `slot` has enough allocated physical full-attention pages for `target_len` tokens.
    virtual Status ensure_capacity(SequenceKVState& slot, uint32_t target_len) = 0;

    // Capture a prompt-boundary snapshot via the codec (async GPU blit + async background SSD writeback).
    virtual Status capture_prompt_snapshot(SequenceKVState& slot,
                                           MetalCommandStream& stream,
                                           const int32_t* token_ids,
                                           uint32_t prompt_len) = 0;

    // Non-mutating open-verify cursor (MLX-Serve commitOpen pattern):
    //   open_verify() reserves transient [seq_len .. seq_len + candidate_rows) within kRingMargin
    //   without advancing committed cursors; commit_open(accepted_plus_bonus) advances the cursor in O(1).
    virtual Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) = 0;
    virtual void   commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept = 0;

    // O(1) speculative rollback by length truncation (zero copies within kRingMargin).
    virtual void truncate(SequenceKVState& slot, uint32_t new_len) noexcept = 0;

    // Pool & SSD telemetry for Prometheus /metrics.
    virtual uint32_t pages_used() const noexcept = 0;
    virtual uint32_t pages_total() const noexcept = 0;
    virtual uint64_t ssd_hits_total() const noexcept = 0;
    virtual uint64_t ssd_read_bytes_total() const noexcept = 0;
    virtual double   ssd_read_seconds_total() const noexcept = 0;
};

} // namespace dynamo

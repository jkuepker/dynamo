// src/cache/ssd_store.cpp — Dynamo adapter over `armature::cache::SsdStore` (16 KiB-aligned direct I/O:
// macOS `F_NOCACHE` + `F_RDAHEAD=0`, parallel pread/pwrite workers, BLAKE3 payload checksums, LRU quota,
// bounded async writeback).
//
// `.ips` = SsdGlobalPageHeader (format_version 2, generic geometry + model_family) + contiguous page payload.
// `.idt` = SsdLeafTailHeaderV2 (model_family, codec layout_version, section table) + opaque snapshot payload.
// Dynamo keeps `ModelFamily` / `RecurrentStateSnapshot` / per-call page geometry checks here; the file format,
// worker pools and quota live in armature. Readers treat any model_family / layout_version / geometry mismatch
// as a cache MISS.

#include "cache_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace dynamo::cache {

namespace {

inline bool is_16k_aligned_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (kSsdFileAlign - 1ULL)) == 0;
}

inline double elapsed_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

Status SsdStore::init(const std::string& cache_dir,
                      const Hash256& build_fp,
                      uint64_t max_bytes,
                      uint32_t io_threads,
                      const SsdStoreIdentity& identity) {
    shutdown();
    if (cache_dir.empty() || max_bytes == 0) {
        return Status::Ok();
    }
    if (identity.page_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::init: identity.page_tokens == 0");
    }

    identity_  = identity;
    max_bytes_ = max_bytes;
    fp_dir_    = cache_dir + "/" + hash_to_hex(build_fp).substr(0, 16);

    KVPoolGeometry geom{};
    geom.spec        = identity.spec;
    geom.kv_dtype    = identity.kv_dtype;
    geom.page_tokens = identity.page_tokens;

    ::armature::cache::SsdStoreIdentity aid{};
    aid.model_family   = std::string(family_string(identity.family));
    aid.layout_version = identity.layout_version;

    // Read worker pool sized like the pre-armature store (8 workers default for Apple NVMe, clamp [1, 16]).
    const uint32_t n_threads = std::clamp<uint32_t>(io_threads > 0 ? std::max<uint32_t>(io_threads, 8u) : 8u, 1u, 16u);
    Status st = store_.open(fp_dir_, max_bytes, build_fp, geom, aid, n_threads);
    if (!st.ok()) return st;
    enabled_.store(true, std::memory_order_release);
    return Status::Ok();
}

void SsdStore::shutdown() {
    // close() drains queued async writes / priority reads and joins the workers; queued jobs still see an
    // enabled store while they drain.
    store_.close();
    enabled_.store(false, std::memory_order_release);
}

// ----------------------------------------------------------------------------------------------------
// Global pages (.ips)
// ----------------------------------------------------------------------------------------------------
bool SsdStore::has_global_page(const Hash256& page_hash) const {
    return is_enabled() && store_.has_page(page_hash);
}

Status SsdStore::write_global_page(const Hash256& page_hash,
                                   uint32_t page_tokens,
                                   KVDtype kv_dtype,
                                   const void* payload,
                                   uint64_t payload_bytes) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (payload == nullptr || payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "write_global_page: empty payload");
    }
    if (page_tokens != identity_.page_tokens || kv_dtype != identity_.kv_dtype) {
        return Status::Err(ErrorCode::InvalidArgument, "write_global_page: geometry differs from store identity");
    }
    const uint64_t aligned = align_up(payload_bytes, kSsdFileAlign);
    if (aligned == payload_bytes && is_16k_aligned_ptr(payload)) {
        return store_.write_page(page_hash, payload, payload_bytes);
    }
    // Unaligned size / pointer: zero-padded aligned bounce copy (the header stores the aligned payload size).
    AlignedBuffer bounce;
    Status st = AlignedBuffer::allocate(aligned, &bounce);
    if (!st.ok()) return st;
    std::memcpy(bounce.ptr, payload, static_cast<size_t>(payload_bytes));
    std::memset(bounce.ptr + payload_bytes, 0, static_cast<size_t>(aligned - payload_bytes));
    return store_.write_page(page_hash, bounce.ptr, aligned);
}

Status SsdStore::read_global_page(const Hash256& page_hash,
                                  uint32_t expected_page_tokens,
                                  KVDtype expected_dtype,
                                  void* dst,
                                  uint64_t expected_payload_bytes,
                                  uint64_t* out_bytes_read,
                                  double* out_elapsed_ms) {
    if (out_bytes_read != nullptr) *out_bytes_read = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (dst == nullptr || expected_payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_page: invalid destination");
    }
    if (expected_page_tokens != identity_.page_tokens || expected_dtype != identity_.kv_dtype) {
        return Status::Err(ErrorCode::FormatError, "SsdGlobalPageHeader validation failed (geometry mismatch)");
    }

    const auto     t0      = std::chrono::steady_clock::now();
    const uint64_t aligned = align_up(expected_payload_bytes, kSsdFileAlign);
    Status st = Status::Ok();
    if (aligned == expected_payload_bytes && is_16k_aligned_ptr(dst)) {
        st = store_.read_page(page_hash, dst, aligned);
    } else {
        AlignedBuffer bounce;
        st = AlignedBuffer::allocate(aligned, &bounce);
        if (!st.ok()) return st;
        st = store_.read_page(page_hash, bounce.ptr, aligned);
        if (st.ok()) std::memcpy(dst, bounce.ptr, static_cast<size_t>(expected_payload_bytes));
    }
    if (!st.ok()) return st;
    if (out_bytes_read != nullptr) *out_bytes_read = kSsdFileAlign + aligned;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = elapsed_ms_since(t0);
    return Status::Ok();
}

Status SsdStore::read_global_pages_batch(const std::vector<Hash256>& page_hashes,
                                         uint32_t expected_page_tokens,
                                         KVDtype expected_dtype,
                                         const std::vector<void*>& dst_ptrs,
                                         uint64_t expected_page_bytes,
                                         uint64_t* out_total_bytes_read,
                                         double* out_elapsed_ms) {
    if (out_total_bytes_read != nullptr) *out_total_bytes_read = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (page_hashes.size() != dst_ptrs.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_pages_batch: size mismatch");
    }
    if (page_hashes.empty()) return Status::Ok();
    if (expected_page_tokens != identity_.page_tokens || expected_dtype != identity_.kv_dtype) {
        return Status::Err(ErrorCode::FormatError, "SsdGlobalPageHeader validation failed (geometry mismatch)");
    }

    const bool all_direct =
        expected_page_bytes != 0 && (expected_page_bytes % kSsdFileAlign) == 0 &&
        std::all_of(dst_ptrs.begin(), dst_ptrs.end(),
                    [](void* p) noexcept { return p != nullptr && is_16k_aligned_ptr(p); });
    if (all_direct) {
        return store_.read_pages_batch(page_hashes, dst_ptrs, expected_page_bytes, out_total_bytes_read, out_elapsed_ms);
    }

    // Unaligned destinations / sizes: per-page path with bounce buffers (first error wins).
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total = 0;
    Status first_err = Status::Ok();
    for (size_t i = 0; i < page_hashes.size(); ++i) {
        uint64_t b = 0;
        Status st = read_global_page(page_hashes[i], expected_page_tokens, expected_dtype, dst_ptrs[i],
                                     expected_page_bytes, &b, nullptr);
        if (st.ok()) {
            total += b;
        } else if (first_err.ok()) {
            first_err = std::move(st);
        }
    }
    if (out_total_bytes_read != nullptr) *out_total_bytes_read = total;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = elapsed_ms_since(t0);
    return first_err;
}

// ----------------------------------------------------------------------------------------------------
// Leaf tails (.idt)
// ----------------------------------------------------------------------------------------------------
bool SsdStore::has_leaf_tail(const Hash256& entry_hash) const {
    return is_enabled() && store_.has_leaf_snapshot(entry_hash);
}

std::vector<uint32_t> SsdStore::tail_prompt_lengths() const {
    if (!is_enabled()) return {};
    return store_.tail_prompt_lengths();
}

bool SsdStore::try_claim_async_write(const Hash256& key) {
    return is_enabled() && store_.try_claim_async_write(key);
}

void SsdStore::release_async_write_claim(const Hash256& key) {
    store_.release_async_write_claim(key);
}

Status SsdStore::write_leaf_tail(const RecurrentStateSnapshot& snap) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (snap.prompt_len == 0 || !snap.payload.valid() || snap.num_sections > kMaxSnapshotSections) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: invalid snapshot");
    }
    // The header stores align_up(logical payload extent, 16 KiB); the buffer must cover it.
    const uint64_t aligned_payload = align_up(snap.payload_bytes(), kSsdFileAlign);
    if (aligned_payload == 0 || snap.payload.size < aligned_payload) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: payload buffer smaller than aligned size");
    }

    ::armature::cache::RecurrentStateSnapshot out{};
    out.entry_hash     = snap.entry_hash;
    out.build_fp       = snap.build_fp;
    out.prompt_len     = snap.prompt_len;
    out.model_family   = std::string(family_string(snap.family));
    out.layout_version = snap.layout_version;
    out.num_sections   = snap.num_sections;
    out.sections       = snap.sections;

    // Zero-copy, non-owning view of the caller's payload. `ViewGuard` (destroyed before `out`) clears the
    // aliasing fields on EVERY exit path so `AlignedBuffer::reset()` never frees / pools the caller's memory.
    struct ViewGuard {
        AlignedBuffer& buf;
        ~ViewGuard() {
            buf.ptr      = nullptr;
            buf.size     = 0;
            buf.capacity = 0;
        }
    } view_guard{out.payload};
    out.payload.ptr      = snap.payload.ptr;
    out.payload.size     = aligned_payload;
    out.payload.capacity = aligned_payload;
    return store_.write_leaf_snapshot(out);
}

Status SsdStore::read_leaf_tail(const Hash256& entry_hash,
                                RecurrentStateSnapshot* out_snap,
                                uint64_t* out_bytes_read,
                                double* out_elapsed_ms) {
    if (out_bytes_read != nullptr) *out_bytes_read = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    if (!is_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (out_snap == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "read_leaf_tail: out_snap is null");
    }

    const auto t0 = std::chrono::steady_clock::now();
    ::armature::cache::RecurrentStateSnapshot in{};
    Status st = store_.read_leaf_snapshot(entry_hash, &in);
    if (!st.ok()) return st;

    out_snap->entry_hash     = in.entry_hash;
    out_snap->build_fp       = in.build_fp;
    out_snap->prompt_len     = in.prompt_len;
    out_snap->family         = identity_.family;   // the header's family was validated against the identity
    out_snap->layout_version = in.layout_version;
    out_snap->num_sections   = in.num_sections;
    out_snap->sections       = in.sections;
    out_snap->payload        = std::move(in.payload);

    if (out_bytes_read != nullptr) *out_bytes_read = kSsdFileAlign + out_snap->payload.size;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = elapsed_ms_since(t0);
    return Status::Ok();
}

// ----------------------------------------------------------------------------------------------------
// Async writeback / worker pools
// ----------------------------------------------------------------------------------------------------
bool SsdStore::try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job) {
    if (!is_enabled() || !job) return false;
    return store_.try_enqueue_async_write(payload_bytes, std::move(job));
}

void SsdStore::enqueue_async_write(std::function<void()> job) {
    (void)try_enqueue_async_write(0, std::move(job));
}

void SsdStore::set_max_pending_write_bytes(uint64_t max_bytes) noexcept {
    store_.set_max_pending_write_bytes(max_bytes);
}

uint64_t SsdStore::max_pending_write_bytes() const noexcept { return store_.max_pending_write_bytes(); }
uint64_t SsdStore::pending_write_bytes() const noexcept { return store_.pending_write_bytes(); }
uint64_t SsdStore::dropped_writes_total() const noexcept { return store_.dropped_writes_total(); }

void SsdStore::enqueue_priority_read(std::function<void()> job) {
    store_.enqueue_priority_read(std::move(job));
}

void SsdStore::flush_pending() {
    if (is_enabled()) store_.flush_pending();
}

// ----------------------------------------------------------------------------------------------------
// Telemetry
// ----------------------------------------------------------------------------------------------------
uint64_t SsdStore::current_disk_bytes() const noexcept { return store_.stats().disk_bytes; }
uint64_t SsdStore::hits_total() const noexcept { return store_.stats().hits; }
uint64_t SsdStore::read_bytes_total() const noexcept { return store_.stats().read_bytes; }
double   SsdStore::read_seconds_total() const noexcept { return store_.stats().read_secs; }
uint64_t SsdStore::writes_total() const noexcept { return store_.stats().writes_total; }
uint64_t SsdStore::evictions_total() const noexcept { return store_.stats().evictions_total; }

std::string SsdStore::page_path(const Hash256& page_hash) const {
    return fp_dir_ + "/" + hash_to_hex(page_hash) + ".ips";
}

std::string SsdStore::tail_path(const Hash256& entry_hash) const {
    return fp_dir_ + "/" + hash_to_hex(entry_hash) + ".idt";
}

} // namespace dynamo::cache

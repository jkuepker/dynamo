#pragma once

// src/cache/cache_internal.hpp — Internal structures & interfaces connecting
// kv_pool.cpp, ring_snapshot.cpp, radix_tree.cpp, and ssd_store.cpp.

#include "blake3.hpp"
#include "dynamo/kv_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dynamo::cache {

// Round `n` up to a multiple of `align` (power of 2).
constexpr uint64_t align_up(uint64_t n, uint64_t align) noexcept {
    return (n + align - 1ULL) & ~(align - 1ULL);
}

// Hash functor for Hash256 in std::unordered_map.
struct Hash256Hasher {
    size_t operator()(const Hash256& h) const noexcept {
        size_t out = 0;
        std::memcpy(&out, h.data(), sizeof(out));
        return out;
    }
};

// v0.10.0 rollback flag for snapshot pre-faulted slab pool & parallel copy optimization.
inline bool v010_snap_opt_enabled() noexcept {
    static const bool kDisabled = []() -> bool {
        const char* e = std::getenv("DYNAMO_NO_V010_SNAP_OPT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return !kDisabled;
}

// RAII 16 KiB-aligned unwired memory buffer (`posix_memalign(16384, ...)`).
// Mandatory for macOS XNU F_NOCACHE + F_RDAHEAD=0 and to avoid IOGPUMemory wired panics.
// Pools pre-faulted large buffers (>= 1 MiB) so F_NOCACHE pread & ring snapshots never trigger
// XNU vm_map_lock page-fault storms.
struct AlignedBuffer {
    uint8_t* ptr      = nullptr;
    uint64_t size     = 0; // Logical aligned size for current request (multiple of kSsdFileAlign = 16384)
    uint64_t capacity = 0; // Actual posix_memalign allocated capacity (>= size)

    AlignedBuffer() noexcept = default;

    static constexpr uint64_t kPoolMinBytes   = 1ULL * 1024 * 1024;
    static constexpr uint64_t kPoolMaxTotal   = 3072ULL * 1024 * 1024;
    static constexpr size_t   kPoolMaxEntries = 128;

    struct PoolState {
        std::mutex mu;
        std::vector<std::pair<uint8_t*, uint64_t>> free_bufs;
        uint64_t total_bytes = 0;

        ~PoolState() {
            for (auto& kv : free_bufs) {
                std::free(kv.first);
            }
            free_bufs.clear();
            total_bytes = 0;
        }
    };

    static PoolState& pool() noexcept {
        static PoolState s_pool;
        return s_pool;
    }

    // Canonical slab capacity bucket for a logical byte size so pooled buffers reuse cleanly
    // across short prompts (<= 64 MiB), full 1040-row SWA rings (<= 192 MiB), and DSpark (> 192 MiB).
    static uint64_t bucket_capacity(uint64_t bytes) noexcept {
        if (bytes == 0) return 0;
        const uint64_t aligned = align_up(bytes, kSsdFileAlign);
        if (!v010_snap_opt_enabled()) {
            if (aligned > (16ULL * 1024 * 1024)) {
                return std::max<uint64_t>(align_up(aligned, 64ULL * 1024 * 1024),
                                          256ULL * 1024 * 1024);
            }
            return aligned;
        }
        // Keep <= 8 MiB exact (2 MiB / 3.54 MiB / 8 MiB SSD global pages).
        if (aligned <= (8ULL * 1024 * 1024)) return aligned;
        if (aligned <= (64ULL * 1024 * 1024)) return 64ULL * 1024 * 1024;
        if (aligned <= (192ULL * 1024 * 1024)) return 192ULL * 1024 * 1024;
        return align_up(aligned, 64ULL * 1024 * 1024);
    }

    static Status allocate(uint64_t bytes, AlignedBuffer* out) noexcept {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "AlignedBuffer::allocate null out");
        }
        out->reset();
        if (bytes == 0) return Status::Ok();
        const uint64_t aligned   = align_up(bytes, kSsdFileAlign);
        const uint64_t alloc_cap = bucket_capacity(bytes);
        const bool     snap_opt  = v010_snap_opt_enabled();

        if (aligned >= kPoolMinBytes) {
            PoolState& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            size_t   best_idx = SIZE_MAX;
            uint64_t best_sz  = UINT64_MAX;
            // Scan LIFO (MRU first) so recycled slabs stay hottest in CPU TLB & SLC!
            for (size_t ri = p.free_bufs.size(); ri > 0; --ri) {
                const size_t   i  = ri - 1u;
                const uint64_t sz = p.free_bufs[i].second;
                if (sz >= aligned && sz <= alloc_cap + (64ULL * 1024 * 1024) && sz < best_sz) {
                    best_sz  = sz;
                    best_idx = i;
                    if (sz == alloc_cap || sz == aligned) break;
                }
            }
            // Fallback for snapshots (> 8 MiB): reuse any larger idle pre-faulted slab rather
            // than calling posix_memalign and incurring a multi-millisecond kernel page-fault storm.
            if (best_idx == SIZE_MAX && snap_opt && aligned > (8ULL * 1024 * 1024)) {
                for (size_t ri = p.free_bufs.size(); ri > 0; --ri) {
                    const size_t   i  = ri - 1u;
                    const uint64_t sz = p.free_bufs[i].second;
                    if (sz >= aligned && sz < best_sz) {
                        best_sz  = sz;
                        best_idx = i;
                    }
                }
            }
            if (best_idx != SIZE_MAX) {
                uint8_t* reused = p.free_bufs[best_idx].first;
                p.total_bytes -= best_sz;
                p.free_bufs[best_idx] = p.free_bufs.back();
                p.free_bufs.pop_back();
                if (aligned > bytes) {
                    std::memset(reused + bytes, 0, static_cast<size_t>(aligned - bytes));
                }
                out->ptr      = reused;
                out->size     = aligned;
                out->capacity = best_sz;
                return Status::Ok();
            }
        }

        void* raw = nullptr;
        int rc = ::posix_memalign(&raw, static_cast<size_t>(kSsdFileAlign), static_cast<size_t>(alloc_cap));
        if (rc != 0 || raw == nullptr) {
            return Status::Err(ErrorCode::OutOfMemory, "posix_memalign(16384) failed");
        }
        if (aligned > bytes) {
            std::memset(static_cast<uint8_t*>(raw) + bytes, 0, static_cast<size_t>(aligned - bytes));
        }
        out->ptr      = static_cast<uint8_t*>(raw);
        out->size     = aligned;
        out->capacity = alloc_cap;
        return Status::Ok();
    }

    static void prewarm(uint64_t bytes, uint32_t count) noexcept {
        if (bytes == 0 || count == 0) return;
        const bool snap_opt = v010_snap_opt_enabled();
        std::vector<AlignedBuffer> tmp(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (allocate(bytes, &tmp[i]).ok() && tmp[i].ptr != nullptr) {
                // Touch the FULL slab capacity (1 non-zero byte per 16 KiB hardware page) so XNU
                // maps real physical pages (never zero-compressed) and recycling triggers 0 faults.
                const uint64_t touch_bytes = snap_opt ? tmp[i].capacity : tmp[i].size;
                auto* vp = reinterpret_cast<volatile uint8_t*>(tmp[i].ptr);
                const uint8_t mark = snap_opt ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
                for (uint64_t off = 0; off < touch_bytes; off += kSsdFileAlign) {
                    vp[off] = mark;
                }
            }
        }
    }

    static size_t pooled_entry_count() noexcept {
        PoolState& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.free_bufs.size();
    }

    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr(other.ptr), size(other.size), capacity(other.capacity) {
        other.ptr      = nullptr;
        other.size     = 0;
        other.capacity = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr            = other.ptr;
            size           = other.size;
            capacity       = other.capacity;
            other.ptr      = nullptr;
            other.size     = 0;
            other.capacity = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            uint64_t cap = (capacity >= size) ? capacity : size;
            if (cap >= kPoolMinBytes) {
                PoolState& p = pool();
                std::lock_guard<std::mutex> lk(p.mu);
                if (p.free_bufs.size() < kPoolMaxEntries && (p.total_bytes + cap) <= kPoolMaxTotal) {
                    p.free_bufs.emplace_back(ptr, cap);
                    p.total_bytes += cap;
                    ptr      = nullptr;
                    size     = 0;
                    capacity = 0;
                    return;
                }
            }
            std::free(ptr);
            ptr      = nullptr;
            size     = 0;
            capacity = 0;
        }
    }

    bool valid() const noexcept { return ptr != nullptr && size > 0; }
};

// ============================================================================
// Exact KV Geometry & Byte Sizing Across All 4 KVDtypes
// ============================================================================
struct KVPoolGeometry {
    KVDtype  kv_dtype         = KVDtype::BF16;
    uint32_t page_tokens      = kDefaultGlobalPageTokens; // 64 or 256
    uint32_t swa_ring_cap     = kSlidingWindow + kRingMargin; // 1040
    uint32_t conv_ring_rows   = kSConvHistory + kRingMargin;  // 19
    uint32_t conv_row_elems   = kKVDim + kKVDim + kHiddenSize + kHiddenSize; // 6656

    // Per-token per-visit plane sizes (8 KV heads x 128 head_dim = 1024 elems)
    uint64_t k_data_tok_bytes       = 0;
    uint64_t v_data_tok_bytes       = 0;
    uint64_t k_scale_tok_bytes      = 0;
    uint64_t v_scale_tok_bytes      = 0;

    // Per-token per-visit K+V bytes (including scales when quantized)
    uint64_t visit_token_bytes      = 0;
    // Per-token bytes across all 8 full-attention visits
    uint64_t full_token_bytes       = 0;
    // Exact byte size of one Global Page (8 full visits x page_tokens)
    uint64_t global_page_bytes      = 0;
    uint64_t global_page_disk_bytes = 0; // Padded to kSsdFileAlign (16384)

    // Per-sequence-slot ring sizes
    uint32_t dspark_l1_init_cap     = 4096 + kRingMargin; // Growable up to max_model_len + kRingMargin for linear L1!
    uint64_t swa_rings_bytes        = 0; // 40 visits x 1040 rows (162.5 MiB BF16)
    uint64_t conv_rings_bytes       = 0; // 48 visits x 19 rows x 6656 x 2 B (11.58 MiB)
    uint64_t dspark_kv_rings_bytes  = 0; // L0,L2 (2 x 1040 rows) + L1 (linear dspark_l1_init_cap rows) x 4096 B
    uint64_t dspark_f_rnn_bytes     = 0; // 64 rows x 2304 x 2 B
    uint64_t full_hot_bf16_bytes    = 0; // 8 visits x (4 + 64) rows x 4096 B
    uint64_t max_snapshot_bytes     = 0; // Total prompt-boundary Leaf Ring Snapshot capacity

    static KVPoolGeometry compute(KVDtype dtype, uint32_t page_toks) noexcept;
};

// ============================================================================
// Asymmetric WHT-128 & Block-Quantized KV Codec (CPU / Unified-Memory Reference)
// ============================================================================
namespace quant {

// Fast in-place normalized 128-point Walsh-Hadamard Transform: y = (1/sqrt(128)) * H_128 * x.
// Self-inverse orthogonal transform: wht128_inplace(wht128_inplace(x)) == x, and
// dot(wht128(q), wht128(k)) == dot(q, k).
void wht128_inplace(float x[128]) noexcept;

// BF16 <-> FP32 conversion helpers (round-to-nearest-even).
uint16_t fp32_to_bf16(float f) noexcept;
float    bf16_to_fp32(uint16_t b) noexcept;

// FP16 <-> FP32 conversion helpers for block scales.
uint16_t fp32_to_fp16(float f) noexcept;
float    fp16_to_fp32(uint16_t h) noexcept;

// Quantize / dequantize one 1024-dim (8 heads x 128 dim) K or V vector according to KVDtype.
// `is_key == true` applies WHT-128 before Q8_b16 quantization when dtype is WHT_KQ8B16_*.
void quantize_kv_row(const float in_f32[kKVDim],
                     KVDtype dtype,
                     bool is_key,
                     uint8_t* out_packed) noexcept;

void dequantize_kv_row(const uint8_t* in_packed,
                       KVDtype dtype,
                       bool is_key,
                       float out_f32[kKVDim]) noexcept;

} // namespace quant

// ============================================================================
// Canonicalized Prompt-Boundary Leaf Ring Snapshot (src/cache/ring_snapshot.cpp)
// ============================================================================
struct LeafRingSnapshotData {
    Hash256       entry_hash{};
    Hash256       build_fp{};
    uint32_t      prompt_len       = 0;
    uint32_t      swa_rows         = 0; // min(prompt_len, 1040) unrolled rows
    uint32_t      dspark_ctx_rows  = 0; // min(prompt_len, 1040) unrolled rows
    KVDtype       kv_dtype         = KVDtype::BF16;
    bool          has_dspark_state = true;
    uint64_t      swa_bytes        = 0;
    uint64_t      conv_bytes       = 0;
    uint64_t      dspark_bytes     = 0;
    uint64_t      hot_bf16_bytes   = 0;
    AlignedBuffer payload;              // 16 KiB-aligned contiguous payload for RAM & F_NOCACHE SSD

    uint64_t total_payload_bytes() const noexcept {
        return swa_bytes + conv_bytes + dspark_bytes + hot_bf16_bytes;
    }
};

// Compute exact unaligned payload bytes required for `capture_leaf_ring_snapshot` at `prompt_len`.
uint64_t compute_leaf_ring_snapshot_bytes(const SequenceKVState& slot,
                                          const KVPoolGeometry& geom,
                                          uint32_t prompt_len) noexcept;

// Capture canonical unrolled state from `slot` at `prompt_len` into `out_snap` (and `slot.swa_ring_snapshot`).
Status capture_leaf_ring_snapshot(const SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  MetalCommandStream& stream,
                                  const int32_t* token_ids,
                                  uint32_t prompt_len,
                                  const Hash256& build_fp,
                                  LeafRingSnapshotData* out_snap);

// Restore canonical unrolled state from `snap` into `slot` at `resume_len` (after min_pass_rows>=17 backoff).
Status restore_leaf_ring_snapshot(SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  MetalCommandStream& stream,
                                  const LeafRingSnapshotData& snap,
                                  uint32_t resume_len);

// Returns true if `token_id` is an Inkling turn/message boundary delimiter where an intermediate
// checkpoint snapshot is advantageous (`<|end_message|>` 200010, `<|message_user|>` 200000, etc.).
constexpr bool is_inkling_turn_boundary_token(int32_t token_id) noexcept {
    return token_id == kTokEndMessage || token_id == kTokEos ||
           token_id == kTokMsgUser || token_id == kTokMsgModel ||
           token_id == kTokMsgSystem || token_id == kTokMsgTool;
}

// Find all turn-aligned prefix lengths in `token_ids[0..num_tokens)`.
std::vector<uint32_t> find_inkling_turn_boundaries(const int32_t* token_ids, uint32_t num_tokens);

// ============================================================================
// Persistent NVMe SSD F_NOCACHE + F_RDAHEAD=0 Store (src/cache/ssd_store.cpp)
// ============================================================================
class SsdStore {
public:
    SsdStore() = default;
    ~SsdStore();

    SsdStore(const SsdStore&) = delete;
    SsdStore& operator=(const SsdStore&) = delete;

    Status init(const std::string& cache_dir,
                const Hash256& build_fp,
                uint64_t max_bytes,
                uint32_t io_threads);

    void shutdown();

    bool is_enabled() const noexcept { return enabled_; }

    // Synchronous or thread-pool batched 16 KiB-aligned F_NOCACHE pread of Global Pages (.ips).
    bool has_global_page(const Hash256& page_hash) const;
    Status write_global_page(const Hash256& page_hash,
                             uint32_t page_tokens,
                             KVDtype kv_dtype,
                             const void* payload_16k_aligned,
                             uint64_t payload_bytes);
    Status read_global_page(const Hash256& page_hash,
                            uint32_t expected_page_tokens,
                            KVDtype expected_dtype,
                            void* dst_16k_aligned,
                            uint64_t expected_payload_bytes,
                            uint64_t* out_bytes_read = nullptr,
                            double* out_elapsed_ms = nullptr);

    // Parallel multi-threaded batch load of multiple Global Pages using the worker pool.
    Status read_global_pages_batch(const std::vector<Hash256>& page_hashes,
                                   uint32_t expected_page_tokens,
                                   KVDtype expected_dtype,
                                   const std::vector<void*>& dst_ptrs_16k_aligned,
                                   uint64_t expected_page_bytes,
                                   uint64_t* out_total_bytes_read,
                                   double* out_elapsed_ms);

    // 16 KiB-aligned F_NOCACHE read/write of canonicalized Leaf Tail Snapshots (.idt).
    bool has_leaf_tail(const Hash256& entry_hash) const;
    std::vector<uint32_t> tail_prompt_lengths() const;
    bool try_claim_async_write(const Hash256& key);
    void release_async_write_claim(const Hash256& key);
    Status write_leaf_tail(const LeafRingSnapshotData& snap);
    Status read_leaf_tail(const Hash256& entry_hash,
                          KVDtype expected_dtype,
                          LeafRingSnapshotData* out_snap,
                          uint64_t* out_bytes_read = nullptr,
                          double* out_elapsed_ms = nullptr);

    // Enqueue asynchronous background writeback job on the bounded writer pool (2 GiB memory cap).
    static constexpr uint64_t kDefaultMaxPendingWriteBytes = 2ULL * 1024 * 1024 * 1024;
    bool try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job);
    void enqueue_async_write(std::function<void()> job);
    void set_max_pending_write_bytes(uint64_t max_bytes) noexcept;
    uint64_t max_pending_write_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(write_mu_);
        return max_pending_write_bytes_;
    }
    uint64_t pending_write_bytes() const noexcept;
    uint64_t dropped_writes_total() const noexcept {
        return dropped_writes_total_.load(std::memory_order_relaxed);
    }

    // Enqueue high-priority read helper job at the front of the read I/O worker queue.
    void enqueue_priority_read(std::function<void()> job);
    // Drain and wait for all pending background writes to complete (called on shutdown and barriers).
    void flush_pending();
    void flush_async_writes() { flush_pending(); }

    // Quota & Telemetry
    uint64_t current_disk_bytes() const noexcept { return current_bytes_.load(std::memory_order_relaxed); }
    uint64_t max_disk_bytes() const noexcept { return max_bytes_; }
    uint64_t hits_total() const noexcept { return hits_total_.load(std::memory_order_relaxed); }
    uint64_t read_bytes_total() const noexcept { return read_bytes_total_.load(std::memory_order_relaxed); }
    double   read_seconds_total() const noexcept {
        return static_cast<double>(read_ns_total_.load(std::memory_order_relaxed)) * 1e-9;
    }
    uint64_t writes_total() const noexcept { return writes_total_.load(std::memory_order_relaxed); }
    uint64_t evictions_total() const noexcept { return evictions_total_.load(std::memory_order_relaxed); }

    std::string page_path(const Hash256& page_hash) const;
    std::string tail_path(const Hash256& entry_hash) const;

private:
    struct DiskEntry {
        Hash256     hash{};
        bool        is_tail    = false;
        uint32_t    prompt_len = 0;
        uint64_t    file_bytes = 0;
        std::string path;
    };

    struct WriteJob {
        uint64_t              bytes = 0;
        std::function<void()> fn;
    };

    void touch_lru_locked(const Hash256& key);
    void record_file_locked(const Hash256& key, bool is_tail, uint64_t file_bytes,
                            const std::string& path, uint32_t prompt_len = 0);
    void evict_to_quota_locked(uint64_t incoming_bytes);
    Status pread_striped_aligned(int fd, void* dst, uint64_t aligned_bytes, uint64_t file_offset);
    Status pwrite_striped_aligned(int fd, const void* src, uint64_t aligned_bytes, uint64_t file_offset);

    bool        enabled_ = false;
    std::string base_dir_;
    std::string fp_dir_;
    std::string pages_dir_;
    std::string tails_dir_;
    Hash256     build_fp_{};
    uint64_t    max_bytes_ = 0;

    mutable std::mutex                                                  mu_;
    std::list<Hash256>                                                  lru_list_; // front = most recent, back = oldest
    std::unordered_map<Hash256, std::pair<DiskEntry, std::list<Hash256>::iterator>, Hash256Hasher> entries_;
    std::unordered_set<Hash256, Hash256Hasher>                          pending_writes_;
    std::atomic<uint64_t>                                               current_bytes_{0};

    // High-priority multi-threaded worker pool for parallel F_NOCACHE pread
    std::vector<std::thread>          workers_;
    std::mutex                        queue_mu_;
    std::condition_variable           queue_cv_;
    std::condition_variable           idle_cv_;
    std::deque<std::function<void()>> task_queue_;
    uint32_t                          active_tasks_ = 0;
    bool                              stop_workers_ = false;

    // Bounded background async writer thread pool (2-4 threads, 2 GiB memory cap)
    std::vector<std::thread>          write_workers_;
    mutable std::mutex                write_mu_;
    std::condition_variable           write_cv_;
    std::condition_variable           write_idle_cv_;
    std::deque<WriteJob>              write_queue_;
    uint64_t                          pending_write_bytes_     = 0;
    uint64_t                          max_pending_write_bytes_ = kDefaultMaxPendingWriteBytes;
    uint32_t                          active_writes_           = 0;
    bool                              stop_write_workers_      = false;
    std::atomic<uint64_t>             dropped_writes_total_{0};

    // Live Prometheus counters
    std::atomic<uint64_t> hits_total_{0};
    std::atomic<uint64_t> read_bytes_total_{0};
    std::atomic<uint64_t> read_ns_total_{0};
    std::atomic<uint64_t> writes_total_{0};
    std::atomic<uint64_t> evictions_total_{0};
    std::atomic<uint64_t> tmp_seq_{0};
};

// ============================================================================
// Content-Addressed BLAKE3 Radix Prefix Tree (src/cache/radix_tree.cpp)
// ============================================================================
struct RadixLookupResult {
    uint32_t             matched_full_pages = 0;     // Number of full pages matched from start
    uint32_t             raw_matched_tokens = 0;     // Raw matched token length before bitwise backoff
    uint32_t             effective_resume   = 0;     // Resume cursor AFTER align_resume_len_bitwise()
    uint32_t             snapshot_len       = 0;     // Snapshot prompt_len if leaf snapshot matched
    bool                 all_pages_in_ram   = false;
    bool                 any_from_ram       = false;
    bool                 any_from_ssd       = false;
    bool                 has_leaf_snapshot  = false;
    bool                 leaf_in_ram        = false;
    bool                 leaf_on_ssd        = false;
    Hash256              leaf_entry_hash{};
    std::vector<Hash256> page_hashes;                // Chained page hashes [0 .. matched_full_pages-1]
    std::vector<int32_t> ram_page_ids;               // Physical page IDs (-1 if page must load from SSD)
};

class RadixPrefixTree {
public:
    RadixPrefixTree(const Hash256& build_fp, uint32_t page_tokens, uint64_t max_ram_snapshot_bytes);

    // Insert or update a sequence of full pages for `token_ids[0 .. num_pages * page_tokens)`.
    void insert_pages(const int32_t* token_ids,
                      uint32_t num_pages,
                      const int32_t* physical_page_ids,
                      bool on_ssd,
                      std::vector<Hash256>* out_page_hashes = nullptr);

    // Register a prompt-boundary Leaf Ring Snapshot at `prompt_len` in L1 RAM (and optionally L2 SSD).
    void insert_leaf_snapshot(const int32_t* token_ids,
                              uint32_t prompt_len,
                              std::shared_ptr<LeafRingSnapshotData> ram_snap,
                              bool on_ssd);

    // Pre-evict LRU RAM snapshots to make room for an incoming snapshot BEFORE allocating its buffer,
    // returning evicted pre-faulted AlignedBuffers directly to the pool for zero-page-fault reuse.
    void evict_ram_snapshots_for_incoming(uint64_t incoming_bytes);

    // Retrieve an L1 RAM leaf snapshot by its entry_hash (nullptr if evicted or SSD-only).
    std::shared_ptr<LeafRingSnapshotData> get_ram_leaf_snapshot(const Hash256& entry_hash);

    // Mark a page as evicted from RAM (ram_page_id -> -1) or present on SSD.
    void mark_page_evicted_from_ram(const Hash256& page_hash);
    void mark_page_in_ram(const Hash256& page_hash, int32_t physical_page_id);
    void mark_page_on_ssd(const Hash256& page_hash);
    void mark_leaf_on_ssd(const Hash256& entry_hash);

    // Increment / decrement pin ref_count on cached full pages.
    void add_page_ref(const Hash256& page_hash);
    void release_page_ref(const Hash256& page_hash);

    // Pick lowest-LRU unreferenced (ref_count == 0) RAM page to evict when pool is full.
    // Returns true and outputs (page_hash, physical_page_id) if an evictable page was found.
    bool select_evictable_ram_page(Hash256* out_page_hash, int32_t* out_physical_page_id);

    // Lookup longest usable prefix across L1 RAM and L2 SSD, enforcing `align_resume_len_bitwise`.
    RadixLookupResult lookup(const int32_t* token_ids,
                             uint32_t num_tokens,
                             const SsdStore* ssd,
                             bool require_ring_snapshot) const;

    uint64_t ram_snapshot_bytes_used() const noexcept;
    uint32_t cached_ram_pages_count() const noexcept;
    uint64_t hits_total() const noexcept { return hits_total_.load(std::memory_order_relaxed); }
    uint64_t queries_total() const noexcept { return queries_total_.load(std::memory_order_relaxed); }

private:
    struct PageNode {
        Hash256              page_hash{};
        Hash256              parent_hash{};
        std::vector<int32_t> tokens;
        int32_t              ram_page_id      = -1;
        bool                 on_ssd           = false;
        uint32_t             ref_count        = 0;
        mutable uint64_t     last_access_tick = 0;
        std::unordered_map<int32_t, Hash256> children_by_first_tok;
    };

    struct LeafEntry {
        Hash256                               entry_hash{};
        uint32_t                              prompt_len = 0;
        std::vector<int32_t>                  prefix_tokens;
        std::shared_ptr<LeafRingSnapshotData> ram_snap;
        bool                                  on_ssd = false;
        mutable uint64_t                      last_access_tick = 0;
    };

    void evict_ram_snapshots_to_budget_locked(uint64_t incoming_bytes);

    Hash256  build_fp_{};
    uint32_t page_tokens_ = kDefaultGlobalPageTokens;
    uint64_t max_ram_snapshot_bytes_ = 0;
    uint64_t current_ram_snapshot_bytes_ = 0;

    mutable std::mutex                                              mu_;
    mutable uint64_t                                                tick_{0};
    std::unordered_map<Hash256, PageNode, Hash256Hasher>            page_nodes_;
    std::unordered_map<int32_t, Hash256>                            root_children_;
    std::unordered_map<Hash256, LeafEntry, Hash256Hasher>           leaf_snapshots_;
    // Map prompt_len -> list of entry_hashes at that length for fast prefix boundary scan
    std::unordered_map<uint32_t, std::vector<Hash256>>              leaves_by_len_;

    mutable std::atomic<uint64_t> hits_total_{0};
    mutable std::atomic<uint64_t> queries_total_{0};
};

// Flush any pending async background SSD writeback jobs queued by KVCacheManager.
void flush_kv_cache_async_writes(KVCacheManager& mgr);

} // namespace dynamo::cache

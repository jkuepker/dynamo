// src/format/bundle_mmap.mm — Generic zero-copy `.dynamo` v1/v2 bundle loader: F_NOCACHE wired slab split into
// <= 20 MTLResidencySet shards + separate page-cached (no F_NOCACHE) unwired slab that is never wired.

#include "format/bundle_mmap.hpp"

#include "format/hash.hpp"
#include "format/json_meta.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dynamo {

namespace {

inline constexpr uint64_t kDefaultTargetShardBytes = 1024ULL * 1024ULL * 1024ULL;  // ~1 GiB per wired shard

volatile uint8_t g_prefault_sink = 0;

inline uint64_t align_down_u64(uint64_t v, uint64_t align) noexcept {
    return v & ~(align - 1ULL);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

// Overflow-safe `offset + bytes <= limit` (shared with armature::format's validators).
using armature::format::range_within;

Status fmt_err(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, msg + " (" + path + ")");
}

Status io_err(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::IoError, msg + " (" + path + ": " + std::strerror(errno) + ")");
}

bool read_exact_pread(int fd, void* dst, size_t len, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool is_all_zero(const uint8_t* b, size_t n) noexcept {
    uint8_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc |= b[i];
    return acc == 0;
}

// Header + JSON metadata stage shared by BundleMmap::load and peek_bundle_info.
Status read_header_and_json(int fd, const std::string& path, DynamoHeader* hdr, BundleInfo* info) {
    struct stat sb{};
    if (::fstat(fd, &sb) != 0) {
        return io_err(path, "fstat failed on .dynamo bundle");
    }
    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
    if (file_size < kDynamoHeaderBytes) {
        return fmt_err(path, "file smaller than the 4096 B DynamoHeader");
    }
    if (!read_exact_pread(fd, hdr, sizeof(DynamoHeader), 0)) {
        return io_err(path, "failed to read DynamoHeader");
    }

    BundleInfo bi{};
    bi.path = path;
    Status st = decode_bundle_header(*hdr, &bi);
    if (!st.ok()) {
        st.message += " (" + path + ")";
        return st;
    }
    st = armature::format::validate_bundle_layout(*hdr);
    if (!st.ok()) {
        return fmt_err(path, "validate_bundle_layout: " + st.message);
    }
    if (hdr->total_file_bytes > file_size) {
        return fmt_err(path, "truncated .dynamo bundle (total_file_bytes > file size)");
    }

    if (hdr->json_meta_bytes > 0) {
        if (hdr->json_meta_bytes > armature::format::kMaxJsonMetaBytes ||
            hdr->json_meta_offset < kDynamoHeaderBytes ||
            !range_within(hdr->json_meta_offset, hdr->json_meta_bytes, hdr->data_offset)) {
            return fmt_err(path, "JSON metadata out of bounds (must lie in [4096, data_offset) and <= 64 MiB)");
        }
        bi.json_meta.resize(static_cast<size_t>(hdr->json_meta_bytes));
        if (!read_exact_pread(fd, bi.json_meta.data(), bi.json_meta.size(), hdr->json_meta_offset)) {
            return io_err(path, "failed to read JSON metadata");
        }
    }
    st = format::validate_bundle_json_meta(bi.json_meta, bi);
    if (!st.ok()) {
        st.message += " (" + path + ")";
        return st;
    }

    *info = std::move(bi);
    return Status::Ok();
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------------------------------------
BundleMmap::~BundleMmap() {
    release();
}

void BundleMmap::release() noexcept {
    // CRITICAL: drop every no-copy MetalBuffer wrapper BEFORE munmap, then close the fds.
    tensors_.clear();
    index_.clear();
    wired_.spans.clear();
    unwired_.spans.clear();
    wired_buffers_.clear();
    unwired_buffers_.clear();

    for (Slab* s : {&wired_, &unwired_}) {
        if (s->ptr != nullptr && s->ptr != MAP_FAILED && s->len > 0) {
            ::munmap(s->ptr, static_cast<size_t>(s->len));
        }
        s->ptr = nullptr;
        s->len = 0;
        if (s->fd >= 0) {
            ::close(s->fd);
            s->fd = -1;
        }
    }
}

const TensorEntry* BundleMmap::find_tensor(std::string_view name) const noexcept {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

// ---------------------------------------------------------------------------------------------
// Sharding
// ---------------------------------------------------------------------------------------------
Status BundleMmap::build_spans(Slab& slab, bool unwired, MetalDevice* device, uint32_t max_spans) {
    slab.spans.clear();
    if (slab.len == 0) return Status::Ok();

    // Every payload / aux extent of this slab, so NO tensor ever straddles a span boundary.
    struct Range {
        uint64_t start;
        uint64_t end;
    };
    std::vector<Range> ranges;
    ranges.reserve(tensors_.size() * 2);
    for (const auto& t : tensors_) {
        if (t.unwired != unwired) continue;
        if (t.desc.byte_length > 0) ranges.push_back({t.desc.data_offset, t.desc.data_offset + t.desc.byte_length});
        if (t.desc.aux_bytes > 0) ranges.push_back({t.desc.aux_offset, t.desc.aux_offset + t.desc.aux_bytes});
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.start < b.start || (a.start == b.start && a.end < b.end);
    });

    uint64_t max_buf_len = (device != nullptr) ? device->caps().max_buffer_length : (64ULL << 30);
    if (max_buf_len == 0) max_buf_len = 4ULL << 30;
    max_buf_len = align_down_u64(max_buf_len, kDynamoPageAlign);
    if (max_buf_len == 0) max_buf_len = kDynamoPageAlign;

    uint64_t target = max_buf_len;
    if (!unwired) {
        target = std::max<uint64_t>(kDefaultTargetShardBytes,
                                    align_up_u64((slab.len + max_spans - 1) / max_spans, kDynamoPageAlign));
        target = std::min(target, max_buf_len);
    }

    if (ranges.empty() || slab.len <= target) {
        Span sp{};
        sp.start = 0;
        sp.end   = slab.len;
        slab.spans.push_back(std::move(sp));
    } else {
        uint64_t cur_start = align_down_u64(ranges[0].start, kDynamoPageAlign);
        uint64_t cur_end   = std::min(align_up_u64(ranges[0].end, kDynamoPageAlign), slab.len);
        for (size_t i = 1; i < ranges.size(); ++i) {
            const uint64_t r_start      = ranges[i].start;
            const uint64_t r_end        = std::min(align_up_u64(ranges[i].end, kDynamoPageAlign), slab.len);
            const uint64_t proposed_end = std::max(cur_end, r_end);
            const bool would_exceed     = (proposed_end - cur_start) > target;
            const bool can_split        = (slab.spans.size() + 1 < max_spans) &&
                                          (align_down_u64(r_start, kDynamoPageAlign) >= cur_end);
            if (would_exceed && can_split) {
                Span sp{};
                sp.start = cur_start;
                sp.end   = cur_end;
                slab.spans.push_back(std::move(sp));
                cur_start = align_down_u64(r_start, kDynamoPageAlign);
                cur_end   = r_end;
            } else {
                cur_end = proposed_end;
            }
        }
        Span last{};
        last.start = cur_start;
        last.end   = cur_end;
        slab.spans.push_back(std::move(last));
    }

    if (slab.spans.size() > max_spans) {
        return Status::Err(ErrorCode::OutOfMemory, "weight shard count exceeded kMaxWeightResidencyShards");
    }

    if (device != nullptr) {
        for (auto& sp : slab.spans) {
            const uint64_t len = sp.end - sp.start;
            if ((sp.start % kDynamoPageAlign) != 0 || (len % kDynamoPageAlign) != 0 || len == 0) {
                return Status::Err(ErrorCode::FormatError, "unaligned bundle shard span");
            }
            void* p = static_cast<uint8_t*>(slab.ptr) + sp.start;
            Status st = device->wrap_mmap_readonly(p, len, &sp.buffer);
            if (!st.ok()) return st;
            (unwired ? unwired_buffers_ : wired_buffers_).push_back(sp.buffer);
        }
    }
    return Status::Ok();
}

BufferView BundleMmap::slice(const Slab& slab, uint64_t rel_offset, uint64_t byte_len) const noexcept {
    if (byte_len == 0 || !range_within(rel_offset, byte_len, slab.len)) return {};
    const uint64_t req_end = rel_offset + byte_len;
    for (const auto& sp : slab.spans) {
        if (rel_offset >= sp.start && req_end <= sp.end) {
            if (sp.buffer.valid()) {
                return sp.buffer.view(rel_offset - sp.start, byte_len);
            }
            BufferView v{};  // CPU-only (device == nullptr): host_ptr straight into the mapping
            v.buffer   = nullptr;
            v.offset   = rel_offset;
            v.size     = byte_len;
            v.host_ptr = static_cast<uint8_t*>(slab.ptr) + rel_offset;
            v.gpu_addr = 0;
            return v;
        }
    }
    return {};
}

// ---------------------------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------------------------
Status BundleMmap::load(const std::string& path,
                        MetalDevice* device,
                        const BundleLoadOptions& opts,
                        std::unique_ptr<BundleMmap>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "BundleMmap::load: null out");
    }
    std::unique_ptr<BundleMmap> b(new BundleMmap());

    // 1. Wired fd: F_NOCACHE + F_RDAHEAD=0 (wired pages are pinned; the page cache must not double-buffer).
    b->wired_.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (b->wired_.fd < 0) {
        return io_err(path, "failed to open .dynamo bundle");
    }
    (void)::fcntl(b->wired_.fd, F_NOCACHE, 1);
    (void)::fcntl(b->wired_.fd, F_RDAHEAD, 0);

    Status st = read_header_and_json(b->wired_.fd, path, &b->header_, &b->info_);
    if (!st.ok()) return st;
    const DynamoHeader& h = b->header_;
    const bool is_v2 = (h.format_version == kDynamoFormatVersionV2);

    // 2. Table / slab checks (v0.18.0 loader semantics for v1).
    if ((h.data_bytes % kDynamoPageAlign) != 0) {
        return fmt_err(path, "DynamoHeader::data_bytes must be 16 KiB-aligned");
    }
    if (h.table_bytes != static_cast<uint64_t>(h.num_tensors) * sizeof(DynamoTensorDesc)) {
        return fmt_err(path, "DynamoHeader::table_bytes != num_tensors * 256");
    }
    if (h.table_offset < kDynamoHeaderBytes || !range_within(h.table_offset, h.table_bytes, h.data_offset)) {
        return fmt_err(path, "tensor table overlaps the header or the data slab");
    }
    if (opts.require_nonzero_blake3 && is_all_zero(h.model_fp_blake3, sizeof(h.model_fp_blake3))) {
        return fmt_err(path, "DynamoHeader::model_fp_blake3 is all zeros");
    }

    std::vector<DynamoTensorDesc> descs(h.num_tensors);
    if (h.table_bytes > 0 &&
        !read_exact_pread(b->wired_.fd, descs.data(), static_cast<size_t>(h.table_bytes), h.table_offset)) {
        return io_err(path, "failed to read DynamoTensorDesc table");
    }

    // 3. Per-tensor validation (before any mmap).
    const uint64_t wired_bytes   = b->info_.wired_data_bytes;
    const uint64_t unwired_bytes = b->info_.unwired_data_bytes;
    constexpr uint32_t kKnownTensorFlags = kTensorUnwired | kTensorMtpModule;
    b->tensors_.reserve(descs.size());
    b->index_.reserve(descs.size() * 2 + 1);
    for (auto td : descs) {
        if (::strnlen(td.name, kDynamoNameMax) == kDynamoNameMax || td.name[0] == '\0') {
            return fmt_err(path, "malformed or empty tensor name in table");
        }
        const std::string name(td.name);
        if (!is_v2) {
            td.tensor_flags = kTensorNone;  // v1: bytes 204..207 are reserved_u32 and IGNORED
        } else if ((td.tensor_flags & ~kKnownTensorFlags) != 0) {
            return fmt_err(path, "reserved tensor_flags bits set on tensor: " + name);
        }
        const bool unwired = (td.tensor_flags & kTensorUnwired) != 0;
        if (unwired && unwired_bytes == 0) {
            return fmt_err(path, "kTensorUnwired tensor in a bundle without an unwired slab: " + name);
        }
        const uint64_t slab_bytes = unwired ? unwired_bytes : wired_bytes;
        if (td.byte_length > 0) {
            if ((td.data_offset % kDynamoTensorAlign) != 0) {
                return fmt_err(path, "tensor data_offset not 128 B aligned: " + name);
            }
            if (!range_within(td.data_offset, td.byte_length, slab_bytes)) {
                return fmt_err(path, "tensor payload exceeds its slab: " + name);
            }
        }
        if (td.aux_bytes > 0) {
            if (is_v2 && (td.aux_offset % kDynamoTensorAlign) != 0) {
                return fmt_err(path, "tensor aux_offset not 128 B aligned: " + name);
            }
            if (!range_within(td.aux_offset, td.aux_bytes, slab_bytes)) {
                return fmt_err(path, "tensor aux exceeds its slab: " + name);
            }
        }
        auto [it, inserted] = b->index_.emplace(name, b->tensors_.size());
        (void)it;
        if (!inserted) {
            return fmt_err(path, "duplicate tensor name: " + name);
        }
        TensorEntry e{};
        e.desc    = td;
        e.unwired = unwired;
        b->tensors_.push_back(e);
    }

    // 4. Wired mapping [data_offset, +data_bytes) on the F_NOCACHE fd.
    if (wired_bytes > 0) {
        void* p = ::mmap(nullptr, static_cast<size_t>(wired_bytes), PROT_READ, MAP_PRIVATE, b->wired_.fd,
                         static_cast<off_t>(b->info_.wired_data_offset));
        if (p == MAP_FAILED) {
            return io_err(path, "mmap failed for the wired slab");
        }
        b->wired_.ptr = p;
        b->wired_.len = wired_bytes;
    }

    // 5. Unwired mapping on a SECOND fd WITHOUT F_NOCACHE (page cache keeps hot pages; reclaimable).
    if (unwired_bytes > 0) {
        b->unwired_.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (b->unwired_.fd < 0) {
            return io_err(path, "failed to open the unwired-slab fd");
        }
        void* p = ::mmap(nullptr, static_cast<size_t>(unwired_bytes), PROT_READ, MAP_PRIVATE, b->unwired_.fd,
                         static_cast<off_t>(b->info_.unwired_data_offset));
        if (p == MAP_FAILED) {
            return io_err(path, "mmap failed for the unwired slab");
        }
        b->unwired_.ptr = p;
        b->unwired_.len = unwired_bytes;
        if (opts.prefault_unwired) {
            (void)::madvise(p, static_cast<size_t>(unwired_bytes), MADV_WILLNEED);
            const auto* bytes = static_cast<const volatile uint8_t*>(p);
            uint8_t acc = 0;
            for (uint64_t off = 0; off < unwired_bytes; off += kDynamoPageAlign) {
                acc = static_cast<uint8_t>(acc ^ bytes[off]);
            }
            g_prefault_sink = acc;
        } else {
            (void)::madvise(p, static_cast<size_t>(unwired_bytes), MADV_RANDOM);
        }
    }

    // 6. Optional per-tensor XXH64 payload integrity verification.
    if (opts.verify_xxh64_checksums) {
        for (const auto& t : b->tensors_) {
            if (t.desc.checksum_xxh64 == 0 || t.desc.byte_length == 0) continue;
            const auto* base = static_cast<const uint8_t*>(t.unwired ? b->unwired_.ptr : b->wired_.ptr);
            const uint64_t got = format::xxh64_hash(base + t.desc.data_offset,
                                                    static_cast<size_t>(t.desc.byte_length), 0);
            if (got != t.desc.checksum_xxh64) {
                return fmt_err(path, std::string("XXH64 checksum mismatch on tensor: ") + t.desc.name);
            }
        }
    }

    // 7. Shards: wired (<= 20, residency-eligible) and unwired (wrapped only, never wired).
    if (!(st = b->build_spans(b->wired_, /*unwired=*/false, device, kMaxWeightResidencyShards)).ok()) return st;
    if (!(st = b->build_spans(b->unwired_, /*unwired=*/true, device, UINT32_MAX)).ok()) return st;

    if (device != nullptr && opts.wire_weights_on_start && !b->wired_buffers_.empty()) {
        for (size_t i = 0; i < b->wired_buffers_.size(); ++i) {
            st = device->add_to_residency_shard(static_cast<uint32_t>(i), b->wired_buffers_[i]);
            if (!st.ok()) return st;
        }
        st = device->commit_residency_shards();
        if (!st.ok()) return st;
        // Absorb the macOS 160-220 ms first-use GPU page-wiring stall at load time (wired slab only).
        for (const auto& buf : b->wired_buffers_) {
            st = device->warmup_wire_buffer(buf.view());
            if (!st.ok()) return st;
        }
    }

    // 8. Bind every tensor's data / aux views into its containing span.
    for (auto& t : b->tensors_) {
        const Slab& slab = t.unwired ? b->unwired_ : b->wired_;
        if (t.desc.byte_length > 0) {
            t.data = b->slice(slab, t.desc.data_offset, t.desc.byte_length);
            if (t.data.size != t.desc.byte_length || t.data.host_ptr == nullptr ||
                (device != nullptr && !t.data.valid())) {
                return fmt_err(path, std::string("failed to map tensor payload: ") + t.desc.name);
            }
        }
        if (t.desc.aux_bytes > 0) {
            t.aux = b->slice(slab, t.desc.aux_offset, t.desc.aux_bytes);
            if (t.aux.size != t.desc.aux_bytes || t.aux.host_ptr == nullptr ||
                (device != nullptr && !t.aux.valid())) {
                return fmt_err(path, std::string("failed to map tensor aux: ") + t.desc.name);
            }
        }
    }

    *out = std::move(b);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------
// Peek (header + JSON only)
// ---------------------------------------------------------------------------------------------
Status peek_bundle_info(const std::string& path, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "peek_bundle_info: null out");
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return io_err(path, "failed to open .dynamo bundle");
    }
    DynamoHeader hdr{};
    BundleInfo info{};
    Status st = read_header_and_json(fd, path, &hdr, &info);
    ::close(fd);
    if (!st.ok()) return st;
    *out = std::move(info);
    return Status::Ok();
}

} // namespace dynamo

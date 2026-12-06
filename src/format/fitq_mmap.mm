// src/format/fitq_mmap.mm — `FitqMmap`: zero-copy FITQ v1.0 loader with the dual-fd residency policy (spec §2.2.3).
//
//   fd_w  open + fcntl(F_NOCACHE, 1) + fcntl(F_RDAHEAD, 0): one read-only MAP_PRIVATE mmap per wired span
//         (<= kMaxWeightResidencyShards, 16 KiB outward-rounded), optionally wrapped with wrap_mmap_readonly.
//   fd_u  open WITHOUT any fcntl (page cache keeps hot pages): one mmap per contiguous host-only run
//         (<= 8), madvise(MADV_RANDOM) or prefault. Exposed ONLY as CPU `host_ptr`; never wrapped, never in a
//         residency set, never warmed => unwired_buffer_count() == 0 always.
//
// Residency comes from the caller's classify callback > FITQ `role` tag > Wired (see fitq_classify_record).
// No family tensor names live in this file (AGENTS.md §2.3).

#include "format/fitq_container.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dynamo {

namespace {

volatile uint8_t g_fitq_prefault_sink = 0;

Status io_err(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::IoError, msg + " (" + path + ": " + std::strerror(errno) + ")");
}

Status fmt_err(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, msg + " (" + path + ")");
}

// fcntl wrapper that records every (cmd, arg) it issues on `fd`.
bool traced_fcntl(int fd, int cmd, int arg, std::vector<std::pair<int, int>>* log) {
    log->emplace_back(cmd, arg);
    return ::fcntl(fd, cmd, arg) != -1;
}

DType exact_dtype_to_dtype(const std::string& dt) {
    if (dt == "BF16") return DType::BF16;
    if (dt == "F16") return DType::F16;
    if (dt == "F32") return DType::F32;
    if (dt == "I8") return DType::I8;
    if (dt == "I32") return DType::I32;
    if (dt == "U32") return DType::U32;
    if (dt == "U64" || dt == "I64") return DType::U64;
    if (dt == "F8_E4M3") return DType::FP8_E4M3;
    if (dt == "F8_E5M2") return DType::FP8_E5M2;
    return DType::U8;  // BOOL / U8 / (U16, I16, F64 as raw bytes)
}

DType record_dtype(const FitqRecord& r) {
    switch (r.kind) {
        case FitqRecordKind::Packed: return DType::U32;
        case FitqRecordKind::Signs: return DType::SIGN_BITS;
        case FitqRecordKind::Exact: return exact_dtype_to_dtype(r.exact_dtype);
        default: return DType::U8;
    }
}

}  // namespace

FitqMmap::~FitqMmap() {
    release();
}

void FitqMmap::release() noexcept {
    // Drop every no-copy MetalBuffer wrapper BEFORE munmap, then close the fds.
    tensors_.clear();
    infos_.clear();
    index_.clear();
    wired_buffers_.clear();
    for (auto* v : {&wired_, &unwired_}) {
        for (auto& s : *v) {
            if (s.host_ptr != nullptr && s.host_ptr != MAP_FAILED && s.length > 0) ::munmap(s.host_ptr, static_cast<size_t>(s.length));
            s.host_ptr = nullptr;
        }
        v->clear();
    }
    for (int* fd : {&fd_w_, &fd_u_}) {
        if (*fd >= 0) {
            ::close(*fd);
            *fd = -1;
        }
    }
}

const TensorEntry* FitqMmap::find_tensor(std::string_view name) const noexcept {
    auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const FitqTensorInfo* FitqMmap::find_fitq_tensor(std::string_view name) const noexcept {
    auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &infos_[it->second];
}

bool FitqMmap::residency_of(std::string_view name, FitqResidency* out) const noexcept {
    auto it = all_residency_.find(std::string(name));
    if (it == all_residency_.end()) return false;
    if (out != nullptr) *out = it->second;
    return true;
}

Status FitqMmap::load(const std::string& path,
                      MetalDevice* device,
                      const FitqLoadOptions& opts,
                      std::unique_ptr<FitqMmap>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FitqMmap::load: null out");
    std::unique_ptr<FitqMmap> m(new FitqMmap());

    // 1. Header-only parse + integrity (+ optional payload verification). Overlap policy is the planner's job.
    FitqContainerOptions co;
    co.allow_overlap  = true;
    co.verify_payload = opts.verify_payload;
    Status st = FitqContainer::open(path, co, &m->container_);
    if (!st.ok()) return st;
    const FitqContainer& c = m->container_;

    // 2. Residency classes, byte-disjointness, spans.
    const uint64_t max_buf = (device != nullptr) ? device->caps().max_buffer_length : 0;
    st = plan_fitq_residency(c, opts, max_buf, &m->plan_);
    if (!st.ok()) return st;
    const FitqResidencyPlan& plan = m->plan_;
    FitqFdPolicyDebug&       dbg  = m->fd_debug_;

    // 3. Wired fd: F_NOCACHE + F_RDAHEAD=0.
    if (!plan.wired_spans.empty()) {
        m->fd_w_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (m->fd_w_ < 0) return io_err(path, "failed to open the wired .fitq fd");
        dbg.wired_fd_opened          = true;
        dbg.wired_fd                 = m->fd_w_;
        dbg.wired_f_nocache_set      = traced_fcntl(m->fd_w_, F_NOCACHE, 1, &dbg.wired_fcntl_calls);
        dbg.wired_f_rdahead_zero_set = traced_fcntl(m->fd_w_, F_RDAHEAD, 0, &dbg.wired_fcntl_calls);
        struct stat sb{};
        if (::fstat(m->fd_w_, &sb) == 0) {
            dbg.wired_dev = sb.st_dev;
            dbg.wired_ino = sb.st_ino;
        }
        for (const FitqSpanRange& r : plan.wired_spans) {
            void* p = ::mmap(nullptr, static_cast<size_t>(r.length), PROT_READ, MAP_PRIVATE, m->fd_w_, static_cast<off_t>(r.file_offset));
            if (p == MAP_FAILED) return io_err(path, "mmap failed for a wired span");
            m->wired_.push_back({r.file_offset, r.length, p});
            m->wired_bytes_ += r.length;
        }
    }

    // 4. Unwired fd: NO fcntl at all (no F_NOCACHE, no F_RDAHEAD). Host-only views, never wrapped.
    if (!plan.unwired_spans.empty()) {
        m->fd_u_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (m->fd_u_ < 0) return io_err(path, "failed to open the unwired .fitq fd");
        dbg.unwired_fd_opened = true;
        dbg.unwired_fd        = m->fd_u_;
        struct stat sb{};
        if (::fstat(m->fd_u_, &sb) == 0) {
            dbg.unwired_dev = sb.st_dev;
            dbg.unwired_ino = sb.st_ino;
        }
        for (const FitqSpanRange& r : plan.unwired_spans) {
            void* p = ::mmap(nullptr, static_cast<size_t>(r.length), PROT_READ, MAP_PRIVATE, m->fd_u_, static_cast<off_t>(r.file_offset));
            if (p == MAP_FAILED) return io_err(path, "mmap failed for an unwired span");
            m->unwired_.push_back({r.file_offset, r.length, p});
            m->unwired_bytes_ += r.length;
            if (opts.prefault_unwired) {
                (void)::madvise(p, static_cast<size_t>(r.length), MADV_WILLNEED);
                const auto* bytes = static_cast<const volatile uint8_t*>(p);
                uint8_t     acc   = 0;
                for (uint64_t off = 0; off < r.length; off += kDynamoPageAlign) acc = static_cast<uint8_t>(acc ^ bytes[off]);
                g_fitq_prefault_sink = acc;
            } else {
                (void)::madvise(p, static_cast<size_t>(r.length), MADV_RANDOM);
            }
        }
    }
    dbg.distinct_open_fds = dbg.wired_fd_opened && dbg.unwired_fd_opened && dbg.wired_fd != dbg.unwired_fd &&
                            dbg.wired_dev == dbg.unwired_dev && dbg.wired_ino == dbg.unwired_ino;

    // 5. Optional Metal wrap of the WIRED spans only (and wiring/warm-up, as BundleMmap does).
    if (device != nullptr) {
        for (const auto& s : m->wired_) {
            MetalBuffer buf;
            st = device->wrap_mmap_readonly(s.host_ptr, s.length, &buf);
            if (!st.ok()) return st;
            m->wired_buffers_.push_back(std::move(buf));
        }
        if (opts.wire_weights_on_start && !m->wired_buffers_.empty()) {
            for (size_t i = 0; i < m->wired_buffers_.size(); ++i) {
                st = device->add_to_residency_shard(static_cast<uint32_t>(i), m->wired_buffers_[i]);
                if (!st.ok()) return st;
            }
            st = device->commit_residency_shards();
            if (!st.ok()) return st;
            for (const auto& buf : m->wired_buffers_) {
                st = device->warmup_wire_buffer(buf.view());
                if (!st.ok()) return st;
            }
        }
    }

    // 6. Per-record views.
    auto make_view = [&](uint64_t abs_off, uint64_t len, bool unwired, BufferView* out_view) -> bool {
        const auto& spans = unwired ? m->unwired_ : m->wired_;
        auto it = std::upper_bound(spans.begin(), spans.end(), abs_off, [](uint64_t v, const FitqMappedSpan& s) { return v < s.file_offset; });
        if (it == spans.begin()) return false;
        --it;
        if (abs_off < it->file_offset || abs_off + len > it->file_offset + it->length) return false;
        const uint64_t in_span = abs_off - it->file_offset;
        if (!unwired && device != nullptr) {
            *out_view = m->wired_buffers_[static_cast<size_t>(it - spans.begin())].view(in_span, len);
        } else {
            BufferView v{};
            v.buffer   = nullptr;  // host-only: unwired spans are NEVER wrapped
            v.offset   = in_span;
            v.size     = len;
            v.host_ptr = static_cast<uint8_t*>(it->host_ptr) + in_span;
            *out_view  = v;
        }
        return true;
    };

    const uint64_t ds   = c.data_start();
    const auto&    recs = c.records();
    m->tensors_.reserve(recs.size());
    m->infos_.reserve(recs.size());
    m->index_.reserve(recs.size() * 2 + 1);
    m->all_residency_.reserve(recs.size() * 2 + 1);
    for (size_t i = 0; i < recs.size(); ++i) {
        const FitqRecord&   r   = recs[i];
        const FitqResidency cls = plan.residency[i];
        m->all_residency_.emplace(r.name, cls);
        if (cls == FitqResidency::Skip) {
            ++m->skipped_records_;
            continue;
        }
        const bool unwired = (cls == FitqResidency::UnwiredHostOnly);

        FitqTensorInfo info = fitq_tensor_info(r);
        TensorEntry    e{};
        auto bind = [&](FitqPartSlice* slice, BufferView* view) -> Status {
            if (slice->byte_length == 0) return Status::Ok();
            BufferView v{};
            if (!make_view(ds + slice->rel_offset, slice->byte_length, unwired, &v) || v.host_ptr == nullptr ||
                (!unwired && device != nullptr && !v.valid())) {
                return fmt_err(path, "failed to map a FITQ part of: " + r.name);
            }
            slice->host_ptr = v.host_ptr;
            if (view != nullptr) *view = v;
            return Status::Ok();
        };
        st = bind(&info.primary, &e.data);
        if (!st.ok()) return st;
        st = bind(&info.s_row, &e.aux);
        if (!st.ok()) return st;
        st = bind(&info.out_signs, nullptr);
        if (!st.ok()) return st;

        DynamoTensorDesc& d = e.desc;
        std::strncpy(d.name, r.name.c_str(), kDynamoNameMax - 1);  // full name resolves via find_tensor()
        d.dtype        = static_cast<uint16_t>(record_dtype(r));
        d.quant_kind   = static_cast<uint16_t>(QuantKind::None);
        d.layout_flags = kLayoutRowMajor;
        d.ndim         = static_cast<uint8_t>(std::min<size_t>(std::max<size_t>(r.shape.size(), 1), 4));
        for (size_t k = 0; k < r.shape.size(); ++k) {
            const size_t slot = std::min<size_t>(k, 3);  // rank > 4: fold the trailing dims into shape[3]
            d.shape[slot] = (k < 4) ? r.shape[k] : d.shape[slot] * r.shape[k];
        }
        d.data_offset  = info.primary.rel_offset;
        d.byte_length  = info.primary.byte_length;
        d.aux_offset   = info.s_row.rel_offset;
        d.aux_bytes    = info.s_row.byte_length;
        d.scalar_scale = info.unit;
        d.tensor_flags = unwired ? kTensorUnwired : kTensorNone;
        e.unwired      = unwired;

        m->index_.emplace(r.name, m->tensors_.size());
        m->tensors_.push_back(e);
        m->infos_.push_back(info);
        m->tensor_residency_.push_back(cls);
    }

    fitq_fill_bundle_info(c, &plan, &m->info_);
    *out = std::move(m);
    return Status::Ok();
}

}  // namespace dynamo

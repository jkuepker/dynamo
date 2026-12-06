#pragma once

// src/format/fitq_container.hpp — FITQ v1.0 container reader, residency planner, dual-fd `FitqMmap`, and the
// load-time `WeightSource` / `open_any_bundle` abstraction (spec §2.2).
//
//   fitq_container.cpp   strict header-only parse (`pread`), record validation (FORMAT.md §3-§5, §11.1),
//                        signature + weights_sha256 integrity (always on), optional payload verification,
//                        byte-disjoint residency planner (§2.2.4), `BundleInfo` synthesis.
//   fitq_mmap.mm         `FitqMmap`: wired fd (F_NOCACHE + F_RDAHEAD=0) spans + host-only unwired fd spans.
//   bundle_open.cpp      `open_any_bundle` / `peek_any_bundle_info` magic sniffing.
//
// Family isolation (AGENTS.md §2.3): nothing here names a model family or a family tensor. Residency comes from a
// caller-supplied classify callback, else the generic FITQ `role` tag ("table" / "vision"), else Wired.
// `model_type` is exposed as a string only; the registry maps it to `ModelFamily`.

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "format/bundle_mmap.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <unordered_map>
#include <utility>
#include <vector>

// Repack hint carried by every residency-layout rejection (spec §2.2.4).
#define DYNAMO_FITQ_REPACK_HINT "fitq: interleaved residency classes; repack with tools/packers/qwen4/fitq_to_dynamo.py"

namespace dynamo {

inline constexpr uint64_t kFitqMaxHeaderBytes   = 128ULL << 20;
inline constexpr uint64_t kFitqPartAlign        = 64;
inline constexpr uint32_t kFitqMaxUnwiredSpans  = 8;
inline constexpr uint64_t kFitqMaxWiredWasteBytes = 1ULL << 20;  // Skip bytes tolerated inside wired spans

// ----------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4) — integrity of signature / weights_sha256 / tensor_sha256.
// ----------------------------------------------------------------------------------------------
namespace format {

class Sha256 {
public:
    Sha256() noexcept { reset(); }
    void        reset() noexcept;
    void        update(const void* data, size_t len) noexcept;
    std::string final_hex() noexcept;  // lowercase 64 chars; the hasher must be reset() before reuse

private:
    void     compress(const uint8_t blk[64]) noexcept;
    uint32_t state_[8]{};
    uint8_t  buf_[64]{};
    uint64_t total_bytes_ = 0;
    size_t   buf_len_     = 0;
};

std::string sha256_hex(const void* data, size_t len);

}  // namespace format

// ----------------------------------------------------------------------------------------------
// Parsed container
// ----------------------------------------------------------------------------------------------
struct FitqPartRec {
    std::string name;
    uint64_t    offset = 0;  // relative to data_start
    uint64_t    nbytes = 0;
};

struct FitqRecord {
    std::string    name;
    FitqRecordKind kind = FitqRecordKind::Unknown;
    FitqCode       code = FitqCode::Unknown;
    int32_t        layer = -1;
    std::string    role;
    std::string    kind_raw;
    std::string    code_raw;
    std::vector<uint64_t> shape;
    float          unit = 1.0f;
    uint32_t       rot_in = 1, rot_out = 1;
    std::string    sign_in;                  // empty iff null
    uint64_t       signs_n = 0;              // signs
    uint32_t       signs_block = 0;          // signs
    std::string    exact_dtype;              // exact (FITQ dtype spelling, e.g. "BF16")
    uint32_t       exact_elem_bytes = 0;
    std::string    tensor_sha256;            // 64 hex
    std::vector<FitqPartRec> parts;          // code-point order of part names
    int32_t        primary = -1, s_row = -1, out_signs = -1;  // indices into `parts`
    bool           is_unknown = false;       // forward-compat record (unknown kind / key / part / code)
    std::string    unknown_reason;
};

// Generic metadata strings lifted from the header (never interpreted here).
struct FitqMetaSummary {
    std::string snapshot, activation_route;
    std::string signature, weights_sha256;
    std::string model_type;                  // meta.model.model_type, else meta.model.config.model_type
    std::string model_config_sha256;
    std::string names_layers, names_experts, names_embedding, names_head;  // meta.names (non-empty strings)
    std::vector<std::string> source_files;   // meta.source_files keys
    bool        partial = false;
    bool        has_drafter = false;
    std::string drafter_target_model_type, drafter_target_config_sha256, drafter_target_weights_sha256;
    std::string drafter_linear;
};

struct FitqContainerOptions {
    bool verify_payload = false;  // full payload checks (zero gaps, tensor_sha256, scales, pad bits)
    bool allow_overlap  = false;  // let the residency planner report overlaps (FitqMmap sets this)
    bool allow_partial  = false;  // meta.partial != null
};

class FitqContainer {
public:
    // Header-only: pread(prefix) + pread(header). Never maps the payload (except `verify_payload`, via pread).
    static Status open(const std::string& path, const FitqContainerOptions& opts, FitqContainer* out);

    const std::string&              path() const noexcept { return path_; }
    uint64_t                        file_bytes() const noexcept { return file_bytes_; }
    uint64_t                        header_bytes() const noexcept { return header_bytes_; }
    uint64_t                        data_start() const noexcept { return 16 + header_bytes_; }
    const std::string&              header_json() const noexcept { return header_json_; }  // trimmed canonical JSON
    const FitqMetaSummary&          meta() const noexcept { return meta_; }
    const std::vector<FitqRecord>&  records() const noexcept { return records_; }  // sorted by name
    const FitqRecord*               find(std::string_view name) const noexcept;
    uint64_t                        payload_end() const noexcept { return payload_end_; }  // relative to data_start

private:
    std::string                 path_;
    uint64_t                    file_bytes_   = 0;
    uint64_t                    header_bytes_ = 0;
    uint64_t                    payload_end_  = 0;
    std::string                 header_json_;
    FitqMetaSummary             meta_;
    std::vector<FitqRecord>     records_;
    std::unordered_map<std::string_view, size_t> index_;  // keys view `records_[i].name` (stable: records_ is final)

    void rebuild_index();
public:
    FitqContainer() = default;
    FitqContainer(FitqContainer&& o) noexcept { *this = std::move(o); }
    FitqContainer& operator=(FitqContainer&& o) noexcept;
    FitqContainer(const FitqContainer&) = delete;
    FitqContainer& operator=(const FitqContainer&) = delete;
};

// Generic descriptor view of a record (no host pointers yet; `rel_offset` relative to data_start).
FitqTensorInfo fitq_tensor_info(const FitqRecord& rec);

// ----------------------------------------------------------------------------------------------
// Residency planner (§2.2.3 / §2.2.4) — pure computation, no syscalls
// ----------------------------------------------------------------------------------------------
struct FitqSpanRange {
    uint64_t file_offset = 0;  // absolute, 16 KiB aligned
    uint64_t length      = 0;  // 16 KiB multiple (clamped to the rounded file size)
};

struct FitqResidencyPlan {
    std::vector<FitqResidency> residency;       // per container record (same order as records())
    std::vector<FitqSpanRange> wired_spans;     // <= kMaxWeightResidencyShards
    std::vector<FitqSpanRange> unwired_spans;   // 0..kFitqMaxUnwiredSpans (one per contiguous host-only run)
    uint32_t skip_span_count       = 0;         // contiguous Skip runs
    uint64_t boundary_pinned_bytes = 0;         // 16 KiB pages shared by Wired and (UnwiredHostOnly | Skip) bytes
    uint64_t wired_waste_bytes     = 0;         // Skip bytes inside wired spans
    uint64_t wired_part_bytes = 0, unwired_part_bytes = 0, skip_part_bytes = 0;
};

// `max_buffer_bytes`: upper bound for one wired span (device max buffer length), 0 = no device (64 GiB).
Status plan_fitq_residency(const FitqContainer& c,
                           const FitqLoadOptions& opts,
                           uint64_t max_buffer_bytes,
                           FitqResidencyPlan* out);

// Resolve one record's class: classify callback > role tag > Wired (unknown records are Skip).
FitqResidency fitq_classify_record(const FitqRecord& rec, const FitqLoadOptions& opts);

// Fills a `BundleInfo` for a FITQ container (family stays Unknown; the registry maps `meta().model_type`).
void fitq_fill_bundle_info(const FitqContainer& c, const FitqResidencyPlan* plan, BundleInfo* out);

// Header-only peek: parse + integrity + default (role-based) plan; no mmap, no Metal.
Status peek_fitq_info(const std::string& path, BundleInfo* out);

// ----------------------------------------------------------------------------------------------
// FitqMmap
// ----------------------------------------------------------------------------------------------
struct FitqMappedSpan {
    uint64_t file_offset = 0;
    uint64_t length      = 0;
    void*    host_ptr    = nullptr;  // read-only mapping of [file_offset, +length)
};

// Test hook: per-fd policy telemetry (spec §5.3 P5a).
struct FitqFdPolicyDebug {
    bool   wired_fd_opened = false;
    int    wired_fd        = -1;
    dev_t  wired_dev       = 0;
    ino_t  wired_ino       = 0;
    bool   wired_f_nocache_set      = false;   // fcntl(F_NOCACHE, 1) succeeded
    bool   wired_f_rdahead_zero_set = false;   // fcntl(F_RDAHEAD, 0) succeeded
    std::vector<std::pair<int, int>> wired_fcntl_calls;  // (cmd, arg) issued on the wired fd

    bool   unwired_fd_opened = false;
    int    unwired_fd        = -1;
    dev_t  unwired_dev       = 0;
    ino_t  unwired_ino       = 0;
    bool   unwired_f_nocache_set      = false;
    bool   unwired_f_rdahead_zero_set = false;
    std::vector<std::pair<int, int>> unwired_fcntl_calls;  // always empty (policy: no fcntl on the unwired fd)

    bool   distinct_open_fds = false;  // both fds open at once, different numbers, same (dev, ino)
};

class FitqMmap {
public:
    ~FitqMmap();
    FitqMmap(const FitqMmap&) = delete;
    FitqMmap& operator=(const FitqMmap&) = delete;
    FitqMmap(FitqMmap&&) = delete;
    FitqMmap& operator=(FitqMmap&&) = delete;

    // `device` may be nullptr (host views only; the family loader wraps `wired_spans()` itself).
    static Status load(const std::string& path,
                       MetalDevice* device,
                       const FitqLoadOptions& opts,
                       std::unique_ptr<FitqMmap>* out);

    const BundleInfo&               info() const noexcept { return info_; }
    std::string_view                json_metadata() const noexcept { return info_.json_meta; }
    const FitqContainer&            container() const noexcept { return container_; }
    const FitqMetaSummary&          meta() const noexcept { return container_.meta(); }

    // Non-Skip records only (`find_tensor` of a Skip record returns nullptr; see `residency_of`).
    const TensorEntry*              find_tensor(std::string_view name) const noexcept;
    const FitqTensorInfo*           find_fitq_tensor(std::string_view name) const noexcept;
    bool                            residency_of(std::string_view name, FitqResidency* out) const noexcept;
    const std::vector<TensorEntry>&    tensors() const noexcept { return tensors_; }
    const std::vector<FitqTensorInfo>& fitq_tensors() const noexcept { return infos_; }  // parallel to tensors()
    uint32_t                        skipped_record_count() const noexcept { return skipped_records_; }

    uint32_t residency_shard_count() const noexcept { return static_cast<uint32_t>(wired_buffers_.size()); }
    uint32_t unwired_buffer_count() const noexcept { return 0; }  // contract: unwired spans are NEVER wrapped
    uint32_t wired_span_count() const noexcept { return static_cast<uint32_t>(wired_.size()); }
    uint32_t unwired_span_count() const noexcept { return static_cast<uint32_t>(unwired_.size()); }
    uint64_t wired_mapped_bytes() const noexcept { return wired_bytes_; }
    uint64_t unwired_mapped_bytes() const noexcept { return unwired_bytes_; }
    uint64_t boundary_pinned_bytes() const noexcept { return plan_.boundary_pinned_bytes; }
    uint64_t wired_waste_bytes() const noexcept { return plan_.wired_waste_bytes; }
    const std::vector<FitqMappedSpan>& wired_spans() const noexcept { return wired_; }
    const std::vector<FitqMappedSpan>& unwired_spans() const noexcept { return unwired_; }
    const FitqResidencyPlan&        plan() const noexcept { return plan_; }
    const FitqFdPolicyDebug&        debug_fd_policy() const noexcept { return fd_debug_; }

private:
    FitqMmap() = default;
    void release() noexcept;

    FitqContainer              container_;
    FitqResidencyPlan          plan_;
    BundleInfo                 info_;
    int                        fd_w_ = -1;
    int                        fd_u_ = -1;
    std::vector<FitqMappedSpan> wired_, unwired_;
    std::vector<MetalBuffer>   wired_buffers_;  // parallel to wired_ when a device was given
    uint64_t                   wired_bytes_ = 0, unwired_bytes_ = 0;
    uint32_t                   skipped_records_ = 0;
    std::vector<TensorEntry>   tensors_;
    std::vector<FitqTensorInfo> infos_;
    std::vector<FitqResidency> tensor_residency_;  // parallel to tensors_
    std::unordered_map<std::string, size_t> index_;
    std::unordered_map<std::string, FitqResidency> all_residency_;
    FitqFdPolicyDebug          fd_debug_;
};

// ----------------------------------------------------------------------------------------------
// WeightSource / open_any_bundle (load-time only; virtual dispatch allowed at startup, AGENTS.md §2.1)
// ----------------------------------------------------------------------------------------------
struct AnyBundleLoadOptions {
    BundleLoadOptions dynamo;  // used for `DYNAMO01` bundles
    FitqLoadOptions   fitq;    // used for `FITQ` containers
};

class WeightSource {
public:
    virtual ~WeightSource() = default;
    virtual BundleContainer       container() const noexcept = 0;
    virtual const BundleInfo&     info() const noexcept = 0;
    virtual std::string_view      json_metadata() const noexcept = 0;
    virtual const TensorEntry*    find_tensor(std::string_view name) const noexcept = 0;
    virtual const FitqTensorInfo* find_fitq_tensor(std::string_view name) const noexcept = 0;  // nullptr for `.dynamo`
    virtual uint32_t              residency_shard_count() const noexcept = 0;
    virtual uint32_t              unwired_buffer_count() const noexcept = 0;
    virtual uint64_t              wired_mapped_bytes() const noexcept = 0;
    virtual uint64_t              unwired_mapped_bytes() const noexcept = 0;
    virtual BundleMmap*           dynamo_bundle() noexcept { return nullptr; }
    virtual FitqMmap*             fitq_bundle() noexcept { return nullptr; }
};

// Sniffs the first bytes: "DYNAMO01" -> BundleMmap::load, "FITQ" -> FitqMmap::load, else FormatError.
Status open_any_bundle(const std::string& path,
                       MetalDevice* device,
                       const AnyBundleLoadOptions& opts,
                       std::unique_ptr<WeightSource>* out);
Status open_any_bundle(const std::string& path, std::unique_ptr<WeightSource>* out);  // CPU-only, defaults

// Header-only: `.dynamo` -> peek_bundle_info, `.fitq` -> peek_fitq_info. No mmap, no Metal.
Status peek_any_bundle_info(const std::string& path, BundleInfo* out);

}  // namespace dynamo

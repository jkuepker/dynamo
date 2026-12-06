// src/format/bundle_open.cpp — container-agnostic bundle opening: sniff "DYNAMO01" vs "FITQ", return a
// load-time `WeightSource` (virtual dispatch at startup only, AGENTS.md §2.1) or a header-only `BundleInfo`.

#include "format/fitq_container.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace dynamo {

namespace {

enum class Sniff { Dynamo, Fitq };

Status sniff_container(const std::string& path, Sniff* out) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "failed to open bundle (" + path + "): " + std::strerror(errno));
    }
    char    magic[8] = {};
    ssize_t n        = 0;
    do {
        n = ::pread(fd, magic, sizeof(magic), 0);
    } while (n < 0 && errno == EINTR);
    ::close(fd);
    if (n >= static_cast<ssize_t>(sizeof(kDynamoMagic)) && std::memcmp(magic, kDynamoMagic, sizeof(kDynamoMagic)) == 0) {
        *out = Sniff::Dynamo;
        return Status::Ok();
    }
    if (n >= 4 && std::memcmp(magic, "FITQ", 4) == 0) {
        *out = Sniff::Fitq;
        return Status::Ok();
    }
    return Status::Err(ErrorCode::FormatError, "unrecognized bundle magic (expected \"DYNAMO01\" or \"FITQ\") (" + path + ")");
}

class DynamoSource final : public WeightSource {
public:
    explicit DynamoSource(std::unique_ptr<BundleMmap> b) : b_(std::move(b)) {}
    BundleContainer       container() const noexcept override { return BundleContainer::Dynamo; }
    const BundleInfo&     info() const noexcept override { return b_->info(); }
    std::string_view      json_metadata() const noexcept override { return b_->json_metadata(); }
    const TensorEntry*    find_tensor(std::string_view n) const noexcept override { return b_->find_tensor(n); }
    const FitqTensorInfo* find_fitq_tensor(std::string_view) const noexcept override { return nullptr; }
    uint32_t              residency_shard_count() const noexcept override { return b_->residency_shard_count(); }
    uint32_t              unwired_buffer_count() const noexcept override { return b_->unwired_buffer_count(); }
    uint64_t              wired_mapped_bytes() const noexcept override { return b_->wired_mapped_bytes(); }
    uint64_t              unwired_mapped_bytes() const noexcept override { return b_->unwired_mapped_bytes(); }
    BundleMmap*           dynamo_bundle() noexcept override { return b_.get(); }

private:
    std::unique_ptr<BundleMmap> b_;
};

class FitqSource final : public WeightSource {
public:
    explicit FitqSource(std::unique_ptr<FitqMmap> f) : f_(std::move(f)) {}
    BundleContainer       container() const noexcept override { return BundleContainer::Fitq; }
    const BundleInfo&     info() const noexcept override { return f_->info(); }
    std::string_view      json_metadata() const noexcept override { return f_->json_metadata(); }
    const TensorEntry*    find_tensor(std::string_view n) const noexcept override { return f_->find_tensor(n); }
    const FitqTensorInfo* find_fitq_tensor(std::string_view n) const noexcept override { return f_->find_fitq_tensor(n); }
    uint32_t              residency_shard_count() const noexcept override { return f_->residency_shard_count(); }
    uint32_t              unwired_buffer_count() const noexcept override { return f_->unwired_buffer_count(); }
    uint64_t              wired_mapped_bytes() const noexcept override { return f_->wired_mapped_bytes(); }
    uint64_t              unwired_mapped_bytes() const noexcept override { return f_->unwired_mapped_bytes(); }
    FitqMmap*             fitq_bundle() noexcept override { return f_.get(); }

private:
    std::unique_ptr<FitqMmap> f_;
};

}  // namespace

Status open_any_bundle(const std::string& path,
                       MetalDevice* device,
                       const AnyBundleLoadOptions& opts,
                       std::unique_ptr<WeightSource>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "open_any_bundle: null out");
    Sniff  kind{};
    Status st = sniff_container(path, &kind);
    if (!st.ok()) return st;
    if (kind == Sniff::Dynamo) {
        std::unique_ptr<BundleMmap> b;
        st = BundleMmap::load(path, device, opts.dynamo, &b);
        if (!st.ok()) return st;
        *out = std::make_unique<DynamoSource>(std::move(b));
    } else {
        std::unique_ptr<FitqMmap> f;
        st = FitqMmap::load(path, device, opts.fitq, &f);
        if (!st.ok()) return st;
        *out = std::make_unique<FitqSource>(std::move(f));
    }
    return Status::Ok();
}

Status open_any_bundle(const std::string& path, std::unique_ptr<WeightSource>* out) {
    AnyBundleLoadOptions opts;
    opts.dynamo.wire_weights_on_start = false;
    opts.fitq.wire_weights_on_start   = false;
    return open_any_bundle(path, nullptr, opts, out);
}

Status peek_any_bundle_info(const std::string& path, BundleInfo* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "peek_any_bundle_info: null out");
    Sniff  kind{};
    Status st = sniff_container(path, &kind);
    if (!st.ok()) return st;
    return kind == Sniff::Dynamo ? peek_bundle_info(path, out) : peek_fitq_info(path, out);
}

}  // namespace dynamo

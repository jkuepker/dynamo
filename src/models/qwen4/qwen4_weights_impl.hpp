#pragma once

// src/models/qwen4/qwen4_weights_impl.hpp — private state of `Qwen4Weights` shared by the `.dynamo` v2 loader
// (qwen4_weights.mm) and the FITQ v1.0 loader (qwen4_weights_fitq.mm). Load-time only; never on the hot path.

#include "qwen4_weights.hpp"

#include "qwen4_tensor_names.hpp"

#include "format/bundle_mmap.hpp"
#include "format/fitq_container.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dynamo::qwen4 {

#define QW4W_TRY(expr)                    \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

namespace wdetail {

inline Status werr(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "qwen4 weights: " + msg); }

inline constexpr uint64_t kPage           = kDynamoPageAlign;
inline constexpr uint64_t kIslandMergeGap = 1ULL << 20;  // merge dense ranges closer than 1 MiB

inline uint64_t align_down(uint64_t v, uint64_t a) { return v - (v % a); }
inline uint64_t align_up(uint64_t v, uint64_t a) { return ((v + a - 1u) / a) * a; }

inline bool is_expert_tensor(const std::string& name) { return name.find(".mlp.experts.") != std::string::npos; }

} // namespace wdetail

struct Qwen4Weights::Impl {
    std::unique_ptr<BundleMmap> bundle;
    std::unique_ptr<FitqMmap>   fitq;         // FITQ container (mutually exclusive with `bundle`)
    std::vector<MetalBuffer>    spans;        // wrapped wired dense spans
    std::vector<uint64_t>       span_start;   // relative to the wired slab (.dynamo) | host address (FITQ)
    std::vector<MetalBuffer>    experts;      // restacked per-layer expert buffers (.dynamo) | ref tables (FITQ)
    std::unordered_map<std::string, BufferView> views;
    std::vector<std::pair<uintptr_t, uint64_t>> tracked; // host ranges of every engine-created Metal buffer
    std::vector<std::pair<uintptr_t, uint64_t>> unwired; // host-only unwired ranges (audit)
    std::unique_ptr<Qwen4Weights> sidecar;    // FITQ + --mtp-sidecar: FP8 bundle holding only the MTP module
    uint64_t wired_bytes = 0;
    uint32_t weight_shards_used = 0;          // residency shards holding weights (DynamoQ loader; <= 20)
    Hash256  model_fp{};

    void track(const MetalBuffer& b) {
        if (b.host_ptr != nullptr && b.size > 0) tracked.emplace_back(reinterpret_cast<uintptr_t>(b.host_ptr), b.size);
    }

    // Name lookup shared by both containers (FITQ quantized records drop the HF `.weight` suffix).
    const TensorEntry* find_tensor(const std::string& name) const {
        if (bundle) return bundle->find_tensor(name);
        if (!fitq) return nullptr;
        if (const TensorEntry* e = fitq->find_tensor(name)) return e;
        static constexpr const char kW[] = ".weight";
        if (name.size() > sizeof(kW) - 1 && name.compare(name.size() - (sizeof(kW) - 1), sizeof(kW) - 1, kW) == 0) {
            return fitq->find_tensor(std::string_view(name).substr(0, name.size() - (sizeof(kW) - 1)));
        }
        return nullptr;
    }

    Status view(const std::string& name, uint64_t expect_bytes, DType dtype, BufferView* out) const {
        const TensorEntry* e = find_tensor(name);
        if (e == nullptr) return wdetail::werr("missing tensor " + name);
        auto it = views.find(std::string(e->desc.name));
        if (it == views.end()) return wdetail::werr("missing tensor view " + name);
        if (e->desc.dtype != static_cast<uint16_t>(dtype)) return wdetail::werr(name + ": unexpected dtype");
        if (expect_bytes != 0 && e->desc.byte_length != expect_bytes) {
            return wdetail::werr(name + ": byte length " + std::to_string(e->desc.byte_length) + " != expected " +
                                 std::to_string(expect_bytes));
        }
        *out = it->second;
        return Status::Ok();
    }

    Status bf16(const std::string& name, uint64_t elems, BufferView* out) const {
        return view(name, elems * 2u, DType::BF16, out);
    }

    Status hc(const std::string& prefix, const Qwen4Config& c, bool inject, HcWeights* out) const {
        const uint64_t W = c.hc_width();
        QW4W_TRY(bf16(prefix + names::kHcNorm, W, &out->norm));
        QW4W_TRY(bf16(prefix + names::kHcDown, uint64_t(c.hc_lowrank) * W, &out->down));
        QW4W_TRY(bf16(prefix + names::kHcUp, W * c.hc_lowrank, &out->up));
        if (inject) QW4W_TRY(bf16(prefix + names::kHcInject, uint64_t(c.hc_count) * W, &out->inject));
        return Status::Ok();
    }
};

} // namespace dynamo::qwen4

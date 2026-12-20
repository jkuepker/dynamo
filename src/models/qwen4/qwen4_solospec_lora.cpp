// src/models/qwen4/qwen4_solospec_lora.cpp — Phase T: SoloSpec LoRA adapter bundle loader + two-stage encode.

#include "models/qwen4/qwen4_solospec_lora.hpp"

#include "format/hash.hpp"
#include "format/json_meta.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dynamo::qwen4 {

namespace {

inline Status ss_err(ErrorCode c, const std::string& m) { return Status::Err(c, "solospec_lora: " + m); }
inline Status ss_bad(const std::string& m) { return ss_err(ErrorCode::InvalidArgument, m); }
inline Status ss_fmt(const std::string& m) { return ss_err(ErrorCode::FormatError, m); }

#define SS_TRY(expr)                     \
    do {                                 \
        Status _st = (expr);             \
        if (!_st.ok()) return _st;       \
    } while (0)

inline uint32_t div_up(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

bool is_hex64(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
}

std::string lower_str(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

// Mirrors Qw4LoraDownParams / Qw4LoraUpParams in shaders/qwen4/qw4_solospec_lora.metal (32 B each).
struct LoraDownParams {
    uint32_t rows, row_start, k, rank, x_stride, pad0, pad1, pad2;
};
struct LoraUpParams {
    uint32_t rows, row_start, n, rank, y_stride;
    float    scale;
    uint32_t pad0, pad1;
};
static_assert(sizeof(LoraDownParams) == 32 && sizeof(LoraUpParams) == 32, "LoRA params must match the shader");

constexpr uint32_t kMaxFeatures = 65536u; // sanity cap on K / N read from tensor shapes

constexpr const char* kTargetNames[kSoloSpecNumTargets] = {"q", "k", "v", "o", "gdn_qkv", "gdn_z", "gdn_out"};

} // namespace

const char* solospec_target_name(SoloSpecTarget t) noexcept {
    const uint32_t i = static_cast<uint32_t>(t);
    return i < kSoloSpecNumTargets ? kTargetNames[i] : "?";
}

Status parse_solospec_json(std::string_view json_str, Qwen4SoloSpecConfig* out) {
    if (out == nullptr) return ss_bad("null out pointer");
    format::JsonMeta j;
    SS_TRY(format::JsonMeta::parse(json_str, &j));
    if (!j.is_object("/solospec")) return ss_fmt("missing /solospec object in bundle JSON metadata");
    std::string kind;
    SS_TRY(j.get_string("/solospec/kind", &kind));
    if (kind != "solospec-lora") {
        return ss_fmt("unexpected /solospec/kind '" + kind + "' (expected 'solospec-lora')");
    }

    Qwen4SoloSpecConfig c{};
    uint64_t u = 0;
    int64_t i64 = 0;
    double d = 0.0;

    SS_TRY(j.get_u64("/solospec/rank", &u));
    if (u < 4u || u > kSoloSpecMaxRank || (u % 4u) != 0u) return ss_fmt("rank must be in 4..128 and a multiple of 4");
    c.rank = static_cast<uint32_t>(u);

    SS_TRY(j.get_double("/solospec/alpha", &d));
    if (!(d > 0.0) || !std::isfinite(d)) return ss_fmt("alpha must be finite and > 0");
    c.alpha = static_cast<float>(d);

    SS_TRY(j.get_u64("/solospec/block_size", &u));
    if (u == 0u || u > kSoloSpecMaxRows) return ss_fmt("block_size must be in 1..16");
    c.block_size = static_cast<uint32_t>(u);

    SS_TRY(j.get_i64("/solospec/mask_token_id", &i64));
    if (i64 < 0 || i64 > 0x7FFFFFFFll) return ss_fmt("mask_token_id out of range");
    c.mask_token_id = static_cast<int32_t>(i64);

    if (j.has("/solospec/carry_topk")) {
        SS_TRY(j.get_u64("/solospec/carry_topk", &u));
        if (u > 8u) return ss_fmt("carry_topk must be <= 8");
        c.carry_topk = static_cast<uint32_t>(u);
    }
    if (j.has("/solospec/carry_beta")) {
        SS_TRY(j.get_double("/solospec/carry_beta", &d));
        if (!(d >= 0.0 && d <= 1.0)) return ss_fmt("carry_beta must be in [0, 1]");
        c.carry_beta = static_cast<float>(d);
    }
    if (j.has("/solospec/moe_routing")) {
        std::string m;
        SS_TRY(j.get_string("/solospec/moe_routing", &m));
        if (m == "shared_only") c.moe_routing = SoloSpecMoeRouting::SharedOnly;
        else if (m == "full")   c.moe_routing = SoloSpecMoeRouting::Full;
        else return ss_fmt("moe_routing must be 'shared_only' or 'full', got '" + m + "'");
    }
    if (j.has("/solospec/skip_layers")) {
        if (j.get_u64("/solospec/skip_layers", &u).ok()) {
            c.skip_layers = u; // bitmask form (bit l == layer l)
        } else {
            c.skip_layers = 0;
            for (uint32_t i = 0; i < kSoloSpecMaxLayers; ++i) { // array-of-layer-ids form
                const std::string ptr = "/solospec/skip_layers/" + std::to_string(i);
                if (!j.has(ptr)) break;
                SS_TRY(j.get_u64(ptr, &u));
                if (u >= kSoloSpecMaxLayers) return ss_fmt("skip_layers entry out of range (>= 64)");
                c.skip_layers |= (1ull << u);
            }
            if (j.has("/solospec/skip_layers/" + std::to_string(kSoloSpecMaxLayers))) {
                return ss_fmt("skip_layers array too long");
            }
        }
    }
    if (j.has("/solospec/target_config_sha256")) {
        std::string sha;
        SS_TRY(j.get_string("/solospec/target_config_sha256", &sha));
        c.target_config_sha256 = lower_str(sha);
    }
    *out = std::move(c);
    return Status::Ok();
}

Status check_solospec_pairing(const SoloSpecLoraOptions& opts, std::string* paired_sha) {
    if (opts.path.empty()) return ss_bad("empty adapter bundle path");
    BundleInfo info{};
    SS_TRY(peek_bundle_info(opts.path, &info));
    if (info.format_version != kDynamoFormatVersionV2) return ss_fmt("expected .dynamo v2 adapter bundle");
    if (info.family != ModelFamily::Qwen4) return ss_fmt("unexpected bundle model_family for Qwen4 SoloSpec");
    Qwen4SoloSpecConfig cfg{};
    SS_TRY(parse_solospec_json(info.json_meta, &cfg));
    if (!opts.allow_unpaired_for_test) {
        if (!is_hex64(opts.expected_target_config_sha256)) {
            return ss_bad("expected_target_config_sha256 (64-hex) is required");
        }
        if (cfg.target_config_sha256.empty()) return ss_fmt("adapter bundle missing /solospec/target_config_sha256");
        const std::string exp = lower_str(opts.expected_target_config_sha256);
        if (cfg.target_config_sha256 != exp) {
            return ss_bad("pairing mismatch: adapter targets " + cfg.target_config_sha256 +
                          " but loaded target is " + exp);
        }
    }
    if (paired_sha != nullptr) *paired_sha = cfg.target_config_sha256;
    return Status::Ok();
}

Qwen4SoloSpecLora::~Qwen4SoloSpecLora() = default;

const Qwen4SoloSpecLora::Lora* Qwen4SoloSpecLora::find(uint32_t layer, SoloSpecTarget t) const noexcept {
    const uint32_t ti = static_cast<uint32_t>(t);
    if (layer >= num_layers_ || ti >= kSoloSpecNumTargets) return nullptr;
    const Lora& l = loras_[size_t(layer) * kSoloSpecNumTargets + ti];
    return l.present() ? &l : nullptr;
}

bool Qwen4SoloSpecLora::has_lora(uint32_t layer, SoloSpecTarget t) const noexcept { return find(layer, t) != nullptr; }

uint32_t Qwen4SoloSpecLora::lora_in_features(uint32_t layer, SoloSpecTarget t) const noexcept {
    const Lora* l = find(layer, t);
    return l ? l->K : 0u;
}

uint32_t Qwen4SoloSpecLora::lora_out_features(uint32_t layer, SoloSpecTarget t) const noexcept {
    const Lora* l = find(layer, t);
    return l ? l->N : 0u;
}

BufferView Qwen4SoloSpecLora::lora_a(uint32_t layer, SoloSpecTarget t) const noexcept {
    const Lora* l = find(layer, t);
    return l ? l->a : BufferView{};
}

BufferView Qwen4SoloSpecLora::lora_b(uint32_t layer, SoloSpecTarget t) const noexcept {
    const Lora* l = find(layer, t);
    return l ? l->b : BufferView{};
}

Status Qwen4SoloSpecLora::load(MetalDevice& dev, const SoloSpecLoraOptions& opts,
                               std::unique_ptr<Qwen4SoloSpecLora>* out) {
    if (out == nullptr) return ss_bad("null out pointer");
    out->reset();
    if (opts.num_layers == 0u || opts.num_layers > kSoloSpecMaxLayers) return ss_bad("num_layers must be in 1..64");
    if (opts.wire_weights && opts.residency_shard >= kMaxResidencyShards) {
        return ss_bad("residency_shard out of bounds");
    }
    std::string paired;
    SS_TRY(check_solospec_pairing(opts, &paired));

    BundleLoadOptions lo{};
    lo.wire_weights_on_start = opts.wire_weights;
    std::unique_ptr<BundleMmap> bm;
    SS_TRY(BundleMmap::load(opts.path, &dev, lo, &bm));
    if ((bm->header().flags & kQw4FlagDrafterBundle) == 0u) {
        return ss_fmt("adapter bundle missing kQw4FlagDrafterBundle flag");
    }

    std::unique_ptr<Qwen4SoloSpecLora> self(new Qwen4SoloSpecLora());
    SS_TRY(parse_solospec_json(bm->json_metadata(), &self->cfg_));
    self->model_fp_ = bm->info().model_fp;
    self->weight_bytes_ = bm->wired_mapped_bytes();
    self->num_layers_ = opts.num_layers;
    const uint32_t rank = self->cfg_.rank;
    if (opts.num_layers < 64u && (self->cfg_.skip_layers >> opts.num_layers) != 0ull) {
        return ss_fmt("skip_layers references a layer >= num_layers");
    }

    // Resolves one BF16 2-D tensor and checks dtype / shape / payload size.
    auto need_2d = [&](const std::string& name, uint64_t d0, uint64_t d1, bool d0_free, bool d1_free,
                       const TensorEntry** te) -> Status {
        const TensorEntry* t = bm->find_tensor(name);
        if (t == nullptr) return ss_fmt("missing tensor " + name);
        if (t->desc.dtype != static_cast<uint16_t>(DType::BF16) ||
            t->desc.quant_kind != static_cast<uint16_t>(QuantKind::None)) {
            return ss_fmt("expected dense BF16 for " + name);
        }
        if (t->desc.ndim != 2u) return ss_fmt("expected 2-D shape for " + name);
        const uint64_t s0 = t->desc.shape[0], s1 = t->desc.shape[1];
        if ((!d0_free && s0 != d0) || (!d1_free && s1 != d1)) return ss_fmt("unexpected shape for " + name);
        if (s0 == 0u || s1 == 0u || s0 > kMaxFeatures || s1 > kMaxFeatures) {
            return ss_fmt("shape out of range for " + name);
        }
        if (t->data.size != s0 * s1 * 2ULL) return ss_fmt("unexpected payload size for " + name);
        *te = t;
        return Status::Ok();
    };

    self->loras_.assign(size_t(opts.num_layers) * kSoloSpecNumTargets, Lora{});
    for (uint32_t l = 0; l < opts.num_layers; ++l) {
        for (uint32_t ti = 0; ti < kSoloSpecNumTargets; ++ti) {
            const std::string base = "layers." + std::to_string(l) + "." + kTargetNames[ti] + ".lora_";
            const bool has_a = bm->find_tensor(base + "A") != nullptr;
            const bool has_b = bm->find_tensor(base + "B") != nullptr;
            if (!has_a && !has_b) continue;
            if (has_a != has_b) return ss_fmt("lora_A / lora_B pair incomplete for " + base);
            const TensorEntry* ta = nullptr;
            const TensorEntry* tb = nullptr;
            SS_TRY(need_2d(base + "A", rank, 0, false, true, &ta)); // [rank, K]
            const uint32_t K = static_cast<uint32_t>(ta->desc.shape[1]);
            SS_TRY(need_2d(base + "B", 0, rank, true, false, &tb)); // [N, rank]
            const uint32_t N = static_cast<uint32_t>(tb->desc.shape[0]);
            if ((K % 4u) != 0u) return ss_fmt("lora_A K must be a multiple of 4 for " + base);
            Lora& dst = self->loras_[size_t(l) * kSoloSpecNumTargets + ti];
            dst.a = ta->data;
            dst.b = tb->data;
            dst.K = K;
            dst.N = N;
        }
    }

    SS_TRY(dev.get_pipeline("qw4_lora_down_bf16", &self->pipe_down_));
    SS_TRY(dev.get_pipeline("qw4_lora_up_add_bf16", &self->pipe_up_));
    if (!self->pipe_down_.valid() || !self->pipe_up_.valid()) {
        return ss_err(ErrorCode::BackendError, "missing qw4_lora_* pipelines");
    }
    const uint64_t scratch_bytes =
        uint64_t(kSoloSpecScratchSlots) * kSoloSpecMaxRows * kSoloSpecMaxRank * sizeof(float);
    SS_TRY(dev.alloc_shared(scratch_bytes, 128ULL, &self->scratch_));
    if (opts.wire_weights) {
        SS_TRY(dev.add_to_residency_shard(opts.residency_shard, self->scratch_));
        SS_TRY(dev.commit_residency_shards());
    }

    self->bundle_ = std::move(bm);
    *out = std::move(self);
    return Status::Ok();
}

Status Qwen4SoloSpecLora::encode_lora_add(MetalCommandStream& s, uint32_t layer, SoloSpecTarget t, const BufferView& x,
                                          uint32_t x_stride, const BufferView& y, uint32_t y_stride, uint32_t rows,
                                          uint32_t row_start, uint32_t scratch_slot) const {
    if (layer >= num_layers_) return ss_bad("layer out of range");
    if (static_cast<uint32_t>(t) >= kSoloSpecNumTargets) return ss_bad("invalid target");
    if (cfg_.layer_skipped(layer)) return Status::Ok();
    const Lora* l = find(layer, t);
    if (l == nullptr) return Status::Ok();
    return encode_lora_add_views(s, l->a, l->b, l->K, l->N, cfg_.scale(), x, x_stride, y, y_stride, rows, row_start,
                                 scratch_slot);
}

Status Qwen4SoloSpecLora::encode_lora_add_views(MetalCommandStream& s, const BufferView& A, const BufferView& B,
                                                uint32_t K, uint32_t N, float scale, const BufferView& x,
                                                uint32_t x_stride, const BufferView& y, uint32_t y_stride,
                                                uint32_t rows, uint32_t row_start, uint32_t scratch_slot) const {
    const uint32_t rank = cfg_.rank;
    if (rows == 0u || rows > kSoloSpecMaxRows) return ss_bad("rows must be in 1..16");
    if (scratch_slot >= kSoloSpecScratchSlots) return ss_bad("scratch_slot out of range");
    if (rank == 0u || rank > kSoloSpecMaxRank || (rank % 4u) != 0u) return ss_bad("invalid rank");
    if (K == 0u || N == 0u || (K % 4u) != 0u) return ss_bad("K must be a positive multiple of 4, N > 0");
    if (x_stride < K || (x_stride % 4u) != 0u) return ss_bad("x_stride must be >= K and a multiple of 4");
    if (y_stride < N) return ss_bad("y_stride must be >= N");
    if (!std::isfinite(scale)) return ss_bad("non-finite scale");
    if (A.size < uint64_t(rank) * K * 2ULL || B.size < uint64_t(N) * rank * 2ULL) return ss_bad("adapter view too small");
    if (((A.offset | B.offset | x.offset) & 7u) != 0u) return ss_bad("A/B/x views must be 8-byte aligned");
    const uint64_t last = uint64_t(row_start) + rows - 1u;
    if (x.size < (last * x_stride + K) * 2ULL) return ss_bad("x view too small for row_start + rows");
    if (y.size < (last * y_stride + N) * 2ULL) return ss_bad("y view too small for row_start + rows");

    const BufferView z = scratch_.view(uint64_t(scratch_slot) * kSoloSpecMaxRows * kSoloSpecMaxRank * sizeof(float),
                                       uint64_t(rows) * rank * sizeof(float));
    const LoraDownParams dp{rows, row_start, K, rank, x_stride, 0u, 0u, 0u};
    const std::array<BufferView, 3> db = {x, A, z};
    s.dispatch_threadgroups(pipe_down_, div_up(rank, 8u), 1u, 1u, 256u, 1u, 1u, db.data(), 3u, &dp, sizeof(dp), 0u);
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    const LoraUpParams up{rows, row_start, N, rank, y_stride, scale, 0u, 0u};
    const std::array<BufferView, 3> ub = {z, B, y};
    s.dispatch_threadgroups(pipe_up_, div_up(N, 256u), 1u, 1u, 256u, 1u, 1u, ub.data(), 3u, &up, sizeof(up), 0u);
    return Status::Ok();
}

} // namespace dynamo::qwen4

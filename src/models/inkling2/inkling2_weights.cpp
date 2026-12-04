// src/models/inkling2/inkling2_weights.cpp — Inkling2 tensor resolution over `BundleMmap`.
//
// Migrated from v0.18.0 `src/model/weights_mmap.mm`. The generic mmap/shard/wire/validate logic moved to
// `src/format/bundle_mmap` (byte-identical shard policy, <=20 weight shards); every Inkling-specific lookup
// below (`resolve_quant_weight`, `resolve_all_tensors`, loop-msg packing, DSpark/draft lm_head binding) is
// unchanged. The 4096 B header is pre-read with pread so Inkling config/dims errors are reported before any
// mapping or wiring, exactly as in v0.18.0.

#include "inkling2_weights.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace dynamo::inkling2 {

namespace {

bool read_exact_pread(int fd, void* dst, size_t len, off_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, p + done, len - done, offset + static_cast<off_t>(done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

std::string layer_prefix(uint32_t l) {
    return "layers." + std::to_string(l) + ".";
}

} // namespace

Inkling2Weights::~Inkling2Weights() {
    release();
}

Inkling2Weights::Inkling2Weights(Inkling2Weights&& other) noexcept
    : config_(std::move(other.config_)),
      bundle_(std::move(other.bundle_)),
      loop_msg_packed_buf_(std::move(other.loop_msg_packed_buf_)),
      loop_msg_packed_cpu_(std::move(other.loop_msg_packed_cpu_)),
      globals_(std::move(other.globals_)),
      layers_(std::move(other.layers_)),
      dspark_(std::move(other.dspark_)) {}

Inkling2Weights& Inkling2Weights::operator=(Inkling2Weights&& other) noexcept {
    if (this == &other) return *this;
    release();
    config_              = std::move(other.config_);
    bundle_              = std::move(other.bundle_);
    loop_msg_packed_buf_ = std::move(other.loop_msg_packed_buf_);
    loop_msg_packed_cpu_ = std::move(other.loop_msg_packed_cpu_);
    globals_             = std::move(other.globals_);
    layers_              = std::move(other.layers_);
    dspark_              = std::move(other.dspark_);
    return *this;
}

void Inkling2Weights::release() noexcept {
    // Drop every view into the mapped slab BEFORE the BundleMmap (and its no-copy MetalBuffers) goes away.
    globals_ = {};
    layers_.clear();
    dspark_ = {};
    loop_msg_packed_buf_ = {};
    loop_msg_packed_cpu_.clear();
    bundle_.reset();
}

const TensorEntry* Inkling2Weights::find_tensor(std::string_view name) const noexcept {
    if (!bundle_) return nullptr;
    return bundle_->find_tensor(name);
}

bool Inkling2Weights::resolve_quant_weight(const std::string& stem, QuantWeightView* out) const {
    const TensorEntry* w = find_tensor(stem + ".weight");
    if (!w) {
        w = find_tensor(stem);
    }
    if (!w) return false;

    QuantWeightView q{};
    q.data        = w->data;
    q.scales      = w->aux; // Populated for P12_AUX or inline aux FP8 scales
    q.quant_kind  = static_cast<QuantKind>(w->desc.quant_kind);
    q.group_size  = w->desc.group_size;
    q.outer_denom = (w->desc.scalar_scale > 0.0f) ? w->desc.scalar_scale : kNvfp4OuterDenom;

    if (w->desc.ndim >= 2) {
        // For 2D [N, K]: rows=shape[0], cols=shape[1]; for 3D [E, N, K]: rows=shape[1], cols=shape[2].
        const uint32_t r_dim = (w->desc.ndim == 3) ? 1u : 0u;
        const uint32_t c_dim = r_dim + 1u;
        q.rows = static_cast<uint32_t>(w->desc.shape[r_dim]);
        q.cols = static_cast<uint32_t>(w->desc.shape[c_dim]);
        const DType dt = static_cast<DType>(w->desc.dtype);
        if (dt == DType::FP4_E2M1_PACKED) {
            q.cols *= 2u; // Storage packs 2 nibbles per U8
        } else if (dt == DType::P12_CODES) {
            q.cols = (q.cols * 2u) / 3u; // Storage packs 3*K/2 bytes per row
        }
    }

    // Companion `.scale` / `.amax` tensors take precedence if present separately.
    if (const TensorEntry* s = find_tensor(stem + ".scale")) {
        q.scales = s->data;
    }
    if (const TensorEntry* a = find_tensor(stem + ".amax")) {
        q.amax = a->data;
        if (a->desc.scalar_scale > 0.0f) {
            q.outer_denom = a->desc.scalar_scale;
        }
    }

    *out = q;
    return true;
}

Status Inkling2Weights::resolve_all_tensors(MetalDevice* device, const WeightLoadOptions& opts) {
    const DynamoModelDims& d = config_.dims;

    auto req_buf = [&](const std::string& name, BufferView* dst) -> Status {
        const TensorEntry* e = find_tensor(name);
        if (!e) {
            if (!opts.require_complete_graph) return Status::Ok();
            return Status::Err(ErrorCode::FormatError, "Missing mandatory tensor: " + name);
        }
        *dst = e->data;
        return Status::Ok();
    };

    auto req_qw = [&](const std::string& stem, QuantWeightView* dst) -> Status {
        if (!resolve_quant_weight(stem, dst)) {
            if (!opts.require_complete_graph) return Status::Ok();
            return Status::Err(ErrorCode::FormatError, "Missing mandatory quantized weight: " + stem);
        }
        return Status::Ok();
    };

    // 1. Global tensors
    Status st;
    if (!(st = req_buf("embed.weight", &globals_.embed)).ok()) return st;
    if (!(st = req_buf("embed_norm.weight", &globals_.embed_norm)).ok()) return st;
    if (!(st = req_buf("norm.weight", &globals_.norm)).ok()) return st;
    if (!(st = req_qw("unembed", &globals_.unembed)).ok()) return st;

    // Optional exact FP8 HeadScreen
    if (config_.has_head_screen()) {
        const TensorEntry* sf = find_tensor("unembed.screen_fp8");
        const TensorEntry* ss = find_tensor("unembed.screen_scale");
        const TensorEntry* se = find_tensor("unembed.screen_err_l2");
        if (sf && ss && se) {
            globals_.has_head_screen = true;
            globals_.screen_fp8      = sf->data;
            globals_.screen_scale    = ss->data;
            globals_.screen_err_l2   = se->data;
        } else if (opts.require_complete_graph) {
            return Status::Err(ErrorCode::FormatError,
                               "kFlagHasHeadScreen set but unembed.screen_{fp8,scale,err_l2} missing");
        }
    }

    // AttnRes queries
    globals_.attn_queries.resize(d.num_layers > 0 ? d.num_layers - 1 : 0);
    for (uint32_t i = 0; i + 1 < d.num_layers; ++i) {
        if (!(st = req_buf("attn_res.attn_queries." + std::to_string(i),
                           &globals_.attn_queries[i])).ok()) {
            return st;
        }
    }
    globals_.mlp_queries.resize(d.num_layers);
    for (uint32_t i = 0; i < d.num_layers; ++i) {
        if (!(st = req_buf("attn_res.mlp_queries." + std::to_string(i),
                           &globals_.mlp_queries[i])).ok()) {
            return st;
        }
    }
    if (!(st = req_buf("attn_res.output_query", &globals_.output_query)).ok()) return st;

    // 2. Per-layer tensors (0..num_layers-1)
    layers_.clear();
    layers_.resize(d.num_layers);
    const bool split_attn = config_.split_sensitive_attn();

    for (uint32_t l = 0; l < d.num_layers; ++l) {
        LayerWeights& lw = layers_[l];
        lw.layer_idx       = l;
        lw.is_full_layer   = (((d.local_layer_mask >> l) & 1u) == 0u);
        lw.is_core_layer   = (l >= d.core_start && l < d.core_end);
        lw.split_sensitive = split_attn;

        const std::string p = layer_prefix(l);

        if (split_attn) {
            if (!(st = req_qw(p + "attn.in_proj_main", &lw.in_proj_main)).ok()) return st;
            if (!(st = req_qw(p + "attn.wr_du", &lw.wr_du)).ok()) return st;
            if (!(st = req_qw(p + "attn.sink_proj", &lw.sink_proj)).ok()) return st;
            if (lw.is_full_layer) {
                if (!(st = req_qw(p + "attn.kv_taps", &lw.kv_taps)).ok()) return st;
            }
        } else {
            if (!(st = req_qw(p + "attn.in_proj", &lw.in_proj)).ok()) return st;
        }

        if (!(st = req_qw(p + "attn.wo_ud", &lw.wo_ud)).ok()) return st;
        if (!(st = req_buf(p + "attn.q_l2_clip", &lw.q_l2_clip)).ok()) return st;
        if (!(st = req_buf(p + "attn.rel_l2_clip", &lw.rel_l2_clip)).ok()) return st;
        if (!(st = req_buf(p + "attn.rel_proj_t", &lw.rel_proj_t)).ok()) return st;

        if (lw.is_full_layer) {
            if (!(st = req_buf(p + "attn.q_norm", &lw.q_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.k_norm", &lw.k_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.v_norm", &lw.v_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.k_sconv_static", &lw.k_sconv)).ok()) return st;
            if (!(st = req_buf(p + "attn.v_sconv_static", &lw.v_sconv)).ok()) return st;
        } else {
            if (!(st = req_buf(p + "attn.norm", &lw.attn_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.k_sconv", &lw.k_sconv)).ok()) return st;
            if (!(st = req_buf(p + "attn.v_sconv", &lw.v_sconv)).ok()) return st;
        }

        if (!(st = req_buf(p + "attn_sconv", &lw.attn_sconv)).ok()) return st;
        if (!(st = req_buf(p + "mlp_sconv", &lw.mlp_sconv)).ok()) return st;
        if (!(st = req_buf(p + "mlp_norm", &lw.mlp_norm)).ok()) return st;

        if (lw.is_core_layer) {
            if (!(st = req_buf(p + "loop_msg_queries", &lw.loop_msg_queries)).ok()) return st;
            static constexpr const char* kCtrlNames[4] = {"attn", "k", "v", "mlp"};
            for (int c = 0; c < 4; ++c) {
                const std::string cp = p + "ctrl." + kCtrlNames[c] + ".";
                if (!(st = req_qw(cp + "down", &lw.ctrl[c].down)).ok()) return st;
                if (!(st = req_qw(cp + "gain", &lw.ctrl[c].gain)).ok()) return st;
                if (!(st = req_qw(cp + "forget", &lw.ctrl[c].forget)).ok()) return st;
            }
        }

        if (!(st = req_buf(p + "mlp.router.weight", &lw.router_w)).ok()) return st;
        if (!(st = req_buf(p + "mlp.router.bias", &lw.router_bias)).ok()) return st;
        if (const TensorEntry* perm = find_tensor(p + "mlp.expert_perm")) {
            lw.expert_perm = perm->data;
        }
        if (!(st = req_qw(p + "mlp.w13", &lw.w13)).ok()) return st;
        if (!(st = req_qw(p + "mlp.w2", &lw.w2)).ok()) return st;
    }

    // Build contiguous [core_len, 4, hidden_size] F32 view for single-launch LoopMsgPreDispatch.
    const uint32_t core_len = d.core_end - d.core_start;
    const uint64_t single_msg_bytes = 4ULL * d.hidden_size * sizeof(float);
    bool all_core_msgs_present = (core_len > 0);
    for (uint32_t i = 0; i < core_len; ++i) {
        const auto& v = layers_[d.core_start + i].loop_msg_queries;
        if (v.size < single_msg_bytes || v.host_ptr == nullptr) {
            all_core_msgs_present = false;
            break;
        }
    }
    if (all_core_msgs_present) {
        bool already_contiguous = true;
        const auto& first_v = layers_[d.core_start].loop_msg_queries;
        for (uint32_t i = 1; i < core_len; ++i) {
            const auto& v = layers_[d.core_start + i].loop_msg_queries;
            if (v.buffer != first_v.buffer ||
                v.offset != first_v.offset + static_cast<uint64_t>(i) * single_msg_bytes) {
                already_contiguous = false;
                break;
            }
        }
        const uint64_t total_msg_bytes = static_cast<uint64_t>(core_len) * single_msg_bytes;
        if (already_contiguous) {
            globals_.all_loop_msg_queries = first_v.slice(0, total_msg_bytes);
        } else if (device != nullptr) {
            st = device->alloc_shared(total_msg_bytes, kDynamoTensorAlign, &loop_msg_packed_buf_);
            if (!st.ok()) return st;
            auto* dst = static_cast<uint8_t*>(loop_msg_packed_buf_.host_ptr);
            for (uint32_t i = 0; i < core_len; ++i) {
                std::memcpy(dst + static_cast<uint64_t>(i) * single_msg_bytes,
                            layers_[d.core_start + i].loop_msg_queries.host_ptr,
                            static_cast<size_t>(single_msg_bytes));
            }
            globals_.all_loop_msg_queries = loop_msg_packed_buf_.view();
        } else {
            loop_msg_packed_cpu_.resize(static_cast<size_t>(total_msg_bytes));
            for (uint32_t i = 0; i < core_len; ++i) {
                std::memcpy(loop_msg_packed_cpu_.data() + static_cast<uint64_t>(i) * single_msg_bytes,
                            layers_[d.core_start + i].loop_msg_queries.host_ptr,
                            static_cast<size_t>(single_msg_bytes));
            }
            BufferView v{};
            v.host_ptr = loop_msg_packed_cpu_.data();
            v.size     = total_msg_bytes;
            globals_.all_loop_msg_queries = v;
        }
    }

    // 3. DSpark MTP7 Drafter weights (when kFlagHasDSpark)
    if (config_.has_dspark()) {
        dspark_.tier = config_.draft_tier;
        if (!(st = req_buf("mtp.fuse_alpha", &dspark_.fuse_alpha)).ok()) return st;
        if (!(st = req_buf("mtp.mask_embed", &dspark_.mask_embed)).ok()) return st;
        if (!(st = req_buf("mtp.norm", &dspark_.norm)).ok()) return st;

        for (uint32_t i = 0; i < kDsparkNumLayers; ++i) {
            const std::string mp = "mtp.layers." + std::to_string(i) + ".";
            auto& dl = dspark_.layers[i];
            if (!(st = req_buf(mp + "input_norm", &dl.input_norm)).ok()) return st;
            if (!(st = req_buf(mp + "post_attn_norm", &dl.post_attn_norm)).ok()) return st;
            if (!(st = req_buf(mp + "dflare_norm", &dl.dflare_norm)).ok()) return st;
            if (!(st = req_buf(mp + "attn.q_norm", &dl.q_norm)).ok()) return st;
            if (!(st = req_buf(mp + "attn.k_norm", &dl.k_norm)).ok()) return st;
            if (!(st = req_buf(mp + "attn.k_norm_ctx", &dl.k_norm_ctx)).ok()) return st;
            if (!(st = req_qw(mp + "attn.qkv", &dl.qkv)).ok()) return st;
            if (!(st = req_qw(mp + "attn.ctx_kv", &dl.ctx_kv)).ok()) return st;
            if (!(st = req_qw(mp + "attn.o_proj", &dl.o_proj)).ok()) return st;
            if (!(st = req_qw(mp + "mlp.gate_up", &dl.gate_up)).ok()) return st;
            if (!(st = req_qw(mp + "mlp.down", &dl.down)).ok()) return st;
        }

        if (!(st = req_buf("mtp.markov.dflare_norm", &dspark_.markov_dflare_norm)).ok()) return st;
        if (!(st = req_buf("mtp.markov.w1", &dspark_.markov_w1)).ok()) return st;
        if (!(st = req_buf("mtp.markov.rnn_proj.weight", &dspark_.markov_rnn_proj_w)).ok()) return st;
        if (!(st = req_buf("mtp.markov.rnn_proj.bias", &dspark_.markov_rnn_proj_b)).ok()) return st;
        if (config_.has_folded_markov()) {
            if (!(st = req_buf("mtp.markov.fold_w", &dspark_.markov_fold_w)).ok()) return st;
            if (!(st = req_buf("mtp.markov.fold_b", &dspark_.markov_fold_b)).ok()) return st;
        }

        // Draft lm_head: use NVFP4 sidecar when present, else share target unembed!
        if (dspark_.tier == DraftWeightTier::NVFP4_Sidecar) {
            if (!resolve_quant_weight("mtp.draft_unembed", &dspark_.draft_unembed)) {
                if (opts.require_complete_graph) {
                    return Status::Err(ErrorCode::FormatError,
                                       "DraftWeightTier::NVFP4_Sidecar requires mtp.draft_unembed.*");
                }
                dspark_.draft_unembed = globals_.unembed;
            }
        } else {
            if (!resolve_quant_weight("mtp.draft_unembed", &dspark_.draft_unembed)) {
                dspark_.draft_unembed = globals_.unembed;
            }
        }
        dspark_.loaded = true;
    }

    return Status::Ok();
}

Status Inkling2Weights::load(const std::string& path,
                             MetalDevice* device,
                             const WeightLoadOptions& opts,
                             std::unique_ptr<Inkling2Weights>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "DynamoWeights::load: null out pointer");
    }

    auto w = std::make_unique<Inkling2Weights>();

    // Pre-read and validate the 4096 B header + Inkling2 dims BEFORE any mmap / residency wiring.
    {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return Status::Err(ErrorCode::IoError,
                               "Failed to open .dynamo bundle: " + path + " (" + std::strerror(errno) + ")");
        }
        DynamoHeader hdr{};
        const bool ok = read_exact_pread(fd, &hdr, sizeof(DynamoHeader), 0);
        ::close(fd);
        if (!ok) {
            return Status::Err(ErrorCode::FormatError, "File smaller than 4096 B DynamoHeader: " + path);
        }
        Status st = ModelConfig::from_header(hdr, opts.require_exact_inkling2_dims, &w->config_);
        if (!st.ok()) return st;
    }

    BundleLoadOptions bopts{};
    bopts.verify_xxh64_checksums = opts.verify_xxh64_checksums;
    bopts.require_nonzero_blake3 = opts.require_nonzero_blake3;
    bopts.wire_weights_on_start  = opts.wire_weights_on_start;
    bopts.prefault_unwired       = false;
    Status st = BundleMmap::load(path, device, bopts, &w->bundle_);
    if (!st.ok()) return st;
    if (w->bundle_->info().family != ModelFamily::Inkling2) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Bundle is not an Inkling2 bundle: " + path);
    }

    if (!(st = w->resolve_all_tensors(device, opts)).ok()) return st;

    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo::inkling2

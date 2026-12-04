// src/model/weights_mmap.mm — Zero-copy F_NOCACHE mmap `.dynamo` v1 weight bundle loader
// with 16 KiB slab alignment, <=20 sharded MTLResidencySet weight wiring, and startup warmup touch.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "weights_mmap.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dynamo {

namespace {

inline constexpr uint32_t kMaxWeightResidencyShards = 20; // Reserve 4 of 24 shards for arena/runtime
inline constexpr uint64_t kDefaultTargetShardBytes  = 1024ULL * 1024ULL * 1024ULL; // ~1 GiB/shard

inline uint64_t align_down_u64(uint64_t v, uint64_t align) noexcept {
    return v & ~(align - 1ULL);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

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

bool is_all_zero_32(const uint8_t b[32]) noexcept {
    uint8_t acc = 0;
    for (int i = 0; i < 32; ++i) acc |= b[i];
    return acc == 0;
}

std::string layer_prefix(uint32_t l) {
    return "layers." + std::to_string(l) + ".";
}

} // namespace

DynamoWeights::~DynamoWeights() {
    release();
}

DynamoWeights::DynamoWeights(DynamoWeights&& other) noexcept
    : header_(other.header_),
      config_(std::move(other.config_)),
      json_meta_(std::move(other.json_meta_)),
      fd_(other.fd_),
      mmap_ptr_(other.mmap_ptr_),
      mmap_len_(other.mmap_len_),
      shards_(std::move(other.shards_)),
      slab_buffers_(std::move(other.slab_buffers_)),
      loop_msg_packed_buf_(std::move(other.loop_msg_packed_buf_)),
      loop_msg_packed_cpu_(std::move(other.loop_msg_packed_cpu_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)),
      globals_(std::move(other.globals_)),
      layers_(std::move(other.layers_)),
      dspark_(std::move(other.dspark_)) {
    other.fd_       = -1;
    other.mmap_ptr_ = nullptr;
    other.mmap_len_ = 0;
}

DynamoWeights& DynamoWeights::operator=(DynamoWeights&& other) noexcept {
    if (this == &other) return *this;
    release();
    header_              = other.header_;
    config_              = std::move(other.config_);
    json_meta_           = std::move(other.json_meta_);
    fd_                  = other.fd_;
    mmap_ptr_            = other.mmap_ptr_;
    mmap_len_            = other.mmap_len_;
    shards_              = std::move(other.shards_);
    slab_buffers_        = std::move(other.slab_buffers_);
    loop_msg_packed_buf_ = std::move(other.loop_msg_packed_buf_);
    loop_msg_packed_cpu_ = std::move(other.loop_msg_packed_cpu_);
    tensors_             = std::move(other.tensors_);
    tensor_index_        = std::move(other.tensor_index_);
    globals_             = std::move(other.globals_);
    layers_              = std::move(other.layers_);
    dspark_              = std::move(other.dspark_);
    other.fd_            = -1;
    other.mmap_ptr_      = nullptr;
    other.mmap_len_      = 0;
    return *this;
}

void DynamoWeights::release() noexcept {
    // CRITICAL: Release all MetalBuffer no-copy wrappers BEFORE munmap!
    tensors_.clear();
    tensor_index_.clear();
    shards_.clear();
    slab_buffers_.clear();
    loop_msg_packed_buf_ = {};
    loop_msg_packed_cpu_.clear();
    globals_ = {};
    layers_.clear();
    dspark_ = {};

    if (mmap_ptr_ != nullptr && mmap_ptr_ != MAP_FAILED && mmap_len_ > 0) {
        ::munmap(mmap_ptr_, static_cast<size_t>(mmap_len_));
    }
    mmap_ptr_ = nullptr;
    mmap_len_ = 0;

    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

const TensorEntry* DynamoWeights::find_tensor(std::string_view name) const noexcept {
    auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

BufferView DynamoWeights::slice_data_range(uint64_t rel_offset, uint64_t byte_len) const noexcept {
    if (byte_len == 0) return {};
    const uint64_t req_end = rel_offset + byte_len;
    if (req_end > mmap_len_) return {};

    // Locate the shard containing [rel_offset, req_end).
    for (const auto& sh : shards_) {
        if (rel_offset >= sh.start && req_end <= sh.end) {
            const uint64_t local_off = rel_offset - sh.start;
            if (sh.buffer.valid()) {
                return sh.buffer.view(local_off, byte_len);
            }
            // CPU-only mode (device == nullptr): populate host_ptr directly into mmap slab.
            BufferView v{};
            v.buffer   = nullptr;
            v.offset   = rel_offset;
            v.size     = byte_len;
            v.host_ptr = static_cast<uint8_t*>(mmap_ptr_) + rel_offset;
            v.gpu_addr = 0;
            return v;
        }
    }
    return {};
}

Status DynamoWeights::build_buffer_shards(MetalDevice* device, const WeightLoadOptions& opts) {
    shards_.clear();
    slab_buffers_.clear();

    if (mmap_len_ == 0) {
        return Status::Ok();
    }

    // Collect every tensor payload and aux extent so NO tensor ever straddles a shard boundary.
    struct Range {
        uint64_t start;
        uint64_t end;
    };
    std::vector<Range> ranges;
    ranges.reserve(tensors_.size() * 2);
    for (const auto& t : tensors_) {
        if (t.desc.byte_length > 0) {
            ranges.push_back({t.desc.data_offset, t.desc.data_offset + t.desc.byte_length});
        }
        if (t.desc.aux_bytes > 0) {
            ranges.push_back({t.desc.aux_offset, t.desc.aux_offset + t.desc.aux_bytes});
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.start < b.start || (a.start == b.start && a.end < b.end);
    });

    uint64_t max_buf_len = device ? device->caps().max_buffer_length : (64ULL << 30);
    if (max_buf_len == 0) max_buf_len = 4ULL << 30;
    max_buf_len = align_down_u64(max_buf_len, kDynamoPageAlign);

    uint64_t target_shard = std::max<uint64_t>(
        kDefaultTargetShardBytes,
        align_up_u64((mmap_len_ + kMaxWeightResidencyShards - 1) / kMaxWeightResidencyShards,
                     kDynamoPageAlign));
    target_shard = std::min(target_shard, max_buf_len);

    if (ranges.empty() || mmap_len_ <= target_shard) {
        ShardSpan sp{};
        sp.start = 0;
        sp.end   = mmap_len_;
        shards_.push_back(std::move(sp));
    } else {
        uint64_t cur_start = align_down_u64(ranges[0].start, kDynamoPageAlign);
        uint64_t cur_end   = align_up_u64(ranges[0].end, kDynamoPageAlign);
        for (size_t i = 1; i < ranges.size(); ++i) {
            const uint64_t r_start = ranges[i].start;
            const uint64_t r_end   = std::min(align_up_u64(ranges[i].end, kDynamoPageAlign), mmap_len_);
            const uint64_t proposed_end = std::max(cur_end, r_end);
            const bool would_exceed = (proposed_end - cur_start) > target_shard;
            const bool can_split = (shards_.size() + 1 < kMaxWeightResidencyShards) &&
                                   (align_down_u64(r_start, kDynamoPageAlign) >= cur_start + kDynamoPageAlign);
            if (would_exceed && can_split) {
                ShardSpan sp{};
                sp.start = cur_start;
                sp.end   = std::min(cur_end, mmap_len_);
                shards_.push_back(std::move(sp));

                cur_start = align_down_u64(r_start, kDynamoPageAlign);
                cur_end   = r_end;
            } else {
                cur_end = proposed_end;
            }
        }
        ShardSpan last{};
        last.start = cur_start;
        last.end   = std::min(cur_end, mmap_len_);
        shards_.push_back(std::move(last));
    }

    if (shards_.size() > kMaxWeightResidencyShards) {
        return Status::Err(ErrorCode::OutOfMemory,
                           "Weight shard count exceeded kMaxWeightResidencyShards (20)");
    }

    if (device != nullptr) {
        for (size_t i = 0; i < shards_.size(); ++i) {
            auto& sp = shards_[i];
            const uint64_t len = sp.end - sp.start;
            if ((sp.start % kDynamoPageAlign) != 0 || (len % kDynamoPageAlign) != 0 || len == 0) {
                return Status::Err(ErrorCode::FormatError, "Unaligned weight shard span");
            }
            void* ptr = static_cast<uint8_t*>(mmap_ptr_) + sp.start;
            Status st = device->wrap_mmap_readonly(ptr, len, &sp.buffer);
            if (!st.ok()) return st;
            slab_buffers_.push_back(sp.buffer);

            if (opts.wire_weights_on_start) {
                st = device->add_to_residency_shard(static_cast<uint32_t>(i), sp.buffer);
                if (!st.ok()) return st;
            }
        }
        if (opts.wire_weights_on_start) {
            Status st = device->commit_residency_shards();
            if (!st.ok()) return st;
            // Absorb macOS 160-220 ms first-use mmap GPU page-wiring stall at load time.
            for (const auto& buf : slab_buffers_) {
                st = device->warmup_wire_buffer(buf.view());
                if (!st.ok()) return st;
            }
        }
    }

    // Bind every tensor's data & aux BufferViews into its containing shard.
    for (auto& t : tensors_) {
        if (t.desc.byte_length > 0) {
            t.data = slice_data_range(t.desc.data_offset, t.desc.byte_length);
            if (t.data.size != t.desc.byte_length || (device != nullptr && !t.data.valid())) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Failed to map tensor payload: ") + t.desc.name);
            }
        }
        if (t.desc.aux_bytes > 0) {
            t.aux = slice_data_range(t.desc.aux_offset, t.desc.aux_bytes);
            if (t.aux.size != t.desc.aux_bytes || (device != nullptr && !t.aux.valid())) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Failed to map tensor aux: ") + t.desc.name);
            }
        }
    }

    return Status::Ok();
}

bool DynamoWeights::resolve_quant_weight(const std::string& stem, QuantWeightView* out) const {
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

Status DynamoWeights::resolve_all_tensors(MetalDevice* device, const WeightLoadOptions& opts) {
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

Status DynamoWeights::load(const std::string& path,
                           MetalDevice* device,
                           const WeightLoadOptions& opts,
                           std::unique_ptr<DynamoWeights>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "DynamoWeights::load: null out pointer");
    }

    auto w = std::make_unique<DynamoWeights>();
    w->fd_ = ::open(path.c_str(), O_RDONLY);
    if (w->fd_ < 0) {
        return Status::Err(ErrorCode::IoError,
                           "Failed to open .dynamo bundle: " + path + " (" + std::strerror(errno) + ")");
    }

    // Mandatory macOS unified-memory hygiene: disable kernel page-cache double-buffering & readahead.
    (void)::fcntl(w->fd_, F_NOCACHE, 1);
    (void)::fcntl(w->fd_, F_RDAHEAD, 0);

    struct stat sb{};
    if (::fstat(w->fd_, &sb) != 0) {
        return Status::Err(ErrorCode::IoError, "fstat failed on .dynamo bundle: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
    if (file_size < kDynamoHeaderBytes) {
        return Status::Err(ErrorCode::FormatError, "File smaller than 4096 B DynamoHeader: " + path);
    }

    if (!read_exact_pread(w->fd_, &w->header_, sizeof(DynamoHeader), 0)) {
        return Status::Err(ErrorCode::IoError, "Failed to read DynamoHeader from: " + path);
    }

    Status st = ModelConfig::from_header(w->header_, opts.require_exact_inkling2_dims, &w->config_);
    if (!st.ok()) return st;

    if (w->header_.total_file_bytes > file_size) {
        return Status::Err(ErrorCode::FormatError, "Truncated .dynamo bundle (total_file_bytes > file_size)");
    }
    if ((w->header_.data_bytes % kDynamoPageAlign) != 0) {
        return Status::Err(ErrorCode::FormatError, "DynamoHeader::data_bytes must be 16 KiB-aligned");
    }
    if (w->header_.table_bytes != static_cast<uint64_t>(w->header_.num_tensors) * sizeof(DynamoTensorDesc)) {
        return Status::Err(ErrorCode::FormatError, "DynamoHeader::table_bytes mismatch");
    }
    if (w->header_.table_offset < kDynamoHeaderBytes ||
        w->header_.table_offset + w->header_.table_bytes > w->header_.data_offset) {
        return Status::Err(ErrorCode::FormatError, "Tensor table overlaps header or data slab");
    }
    if (opts.require_nonzero_blake3 && is_all_zero_32(w->header_.model_fp_blake3)) {
        return Status::Err(ErrorCode::FormatError, "DynamoHeader::model_fp_blake3 is all zeros");
    }

    // Read tensor descriptor table
    std::vector<DynamoTensorDesc> descs(w->header_.num_tensors);
    if (w->header_.table_bytes > 0) {
        if (!read_exact_pread(w->fd_, descs.data(), static_cast<size_t>(w->header_.table_bytes),
                              static_cast<off_t>(w->header_.table_offset))) {
            return Status::Err(ErrorCode::IoError, "Failed to read DynamoTensorDesc table");
        }
    }

    // Read optional JSON metadata
    if (w->header_.json_meta_bytes > 0) {
        if (w->header_.json_meta_offset < kDynamoHeaderBytes ||
            w->header_.json_meta_offset + w->header_.json_meta_bytes > w->header_.data_offset) {
            return Status::Err(ErrorCode::FormatError, "JSON metadata out of bounds");
        }
        w->json_meta_.resize(static_cast<size_t>(w->header_.json_meta_bytes));
        if (!read_exact_pread(w->fd_, w->json_meta_.data(), w->json_meta_.size(),
                              static_cast<off_t>(w->header_.json_meta_offset))) {
            return Status::Err(ErrorCode::IoError, "Failed to read JSON metadata");
        }
    }

    // Validate every tensor descriptor before mmap
    w->tensors_.reserve(descs.size());
    w->tensor_index_.reserve(descs.size() * 2 + 1);
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& td = descs[i];
        // Ensure NUL-terminated name
        if (::strnlen(td.name, kDynamoNameMax) == kDynamoNameMax || td.name[0] == '\0') {
            return Status::Err(ErrorCode::FormatError, "Malformed or empty tensor name in table");
        }
        if (td.byte_length > 0) {
            if ((td.data_offset % kDynamoTensorAlign) != 0) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Tensor data_offset not 128 B aligned: ") + td.name);
            }
            if (td.data_offset > w->header_.data_bytes ||
                td.byte_length > w->header_.data_bytes - td.data_offset) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Tensor payload exceeds data_bytes: ") + td.name);
            }
        }
        if (td.aux_bytes > 0) {
            if (td.aux_offset > w->header_.data_bytes ||
                td.aux_bytes > w->header_.data_bytes - td.aux_offset) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Tensor aux exceeds data_bytes: ") + td.name);
            }
        }
        TensorEntry entry{};
        entry.desc = td;
        auto [it, inserted] = w->tensor_index_.emplace(std::string(td.name), w->tensors_.size());
        if (!inserted) {
            return Status::Err(ErrorCode::FormatError,
                               std::string("Duplicate tensor name in .dynamo bundle: ") + td.name);
        }
        w->tensors_.push_back(std::move(entry));
    }

    // Zero-copy mmap the 16 KiB-aligned payload section [data_offset .. data_offset + data_bytes)
    if (w->header_.data_bytes > 0) {
        void* mapped = ::mmap(nullptr,
                              static_cast<size_t>(w->header_.data_bytes),
                              PROT_READ,
                              MAP_PRIVATE,
                              w->fd_,
                              static_cast<off_t>(w->header_.data_offset));
        if (mapped == MAP_FAILED) {
            return Status::Err(ErrorCode::IoError,
                               std::string("mmap failed for .dynamo payload: ") + std::strerror(errno));
        }
        w->mmap_ptr_ = mapped;
        w->mmap_len_ = w->header_.data_bytes;
    }

    // Optional per-tensor XXH64 payload integrity verification
    if (opts.verify_xxh64_checksums && w->mmap_ptr_ != nullptr) {
        const auto* base = static_cast<const uint8_t*>(w->mmap_ptr_);
        for (const auto& t : w->tensors_) {
            if (t.desc.checksum_xxh64 != 0 && t.desc.byte_length > 0) {
                const uint64_t got = model_detail::xxh64_hash(
                    base + t.desc.data_offset, static_cast<size_t>(t.desc.byte_length), 0);
                if (got != t.desc.checksum_xxh64) {
                    return Status::Err(ErrorCode::FormatError,
                                       std::string("XXH64 checksum mismatch on tensor: ") + t.desc.name);
                }
            }
        }
    }

    if (!(st = w->build_buffer_shards(device, opts)).ok()) return st;
    if (!(st = w->resolve_all_tensors(device, opts)).ok()) return st;

    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo

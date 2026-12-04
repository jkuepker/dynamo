#pragma once

// src/models/inkling2/inkling2_weights.hpp — Inkling2 weight resolution over the generic `.dynamo` loader.
//
// Migrated from v0.18.0 `src/model/weights_mmap.{hpp,mm}` (roadmap Appendix B): the generic F_NOCACHE mmap,
// <=20 residency shards, warmup touch, descriptor validation and XXH64 verification now live in
// `src/format/bundle_mmap` (`BundleMmap`); this file keeps every Inkling tensor lookup, tier detection,
// scale/aux binding, loop-msg packing and DSpark weight view byte-for-byte, resolving them ONCE at load into
// POD structs (never looked up in the hot path). Every existing v1 bundle loads with zero repacking.
//
// INTERNAL to `src/models/inkling2/` (+ `tests/inkling2/`).

#include "inkling2_config.hpp"
#include "inkling2_constants.hpp"

#include "format/bundle_mmap.hpp"

#include "dynamo/format.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo::inkling2 {

struct LoopControllerWeights {
    QuantWeightView down;   // [64, 4608]
    QuantWeightView gain;   // [2304, 64]
    QuantWeightView forget; // [2304, 64]
};

struct LayerWeights {
    uint32_t layer_idx       = 0;
    bool     is_full_layer   = false;
    bool     is_core_layer   = false;
    bool     split_sensitive = false;

    // Attention projections (Native/P12 use unified in_proj; FP8Attn/Turbo use split sensitive)
    QuantWeightView in_proj;      // [8600|8664, 2304]
    QuantWeightView in_proj_main; // [8192, 2304]
    QuantWeightView wr_du;        // [384, 2304]
    QuantWeightView sink_proj;    // [24, 2304]
    QuantWeightView kv_taps;      // [64, 2304] (full layers only)
    QuantWeightView wo_ud;        // [2304, 3072]

    // Attention clips, rel-pos basis, norms, and lag-major short convs
    BufferView q_l2_clip;         // [24, 128] BF16
    BufferView rel_l2_clip;       // [24, 16] BF16
    BufferView rel_proj_t;        // [1024, 16] BF16
    BufferView attn_norm;         // [2304] BF16 (SWA layers)
    BufferView q_norm;            // [2304] BF16 (full layers)
    BufferView k_norm;            // [2304] BF16 (full layers)
    BufferView v_norm;            // [2304] BF16 (full layers)
    BufferView k_sconv;           // [4, 1024] BF16 lag-major (static on SWA, static_w on full)
    BufferView v_sconv;           // [4, 1024] BF16 lag-major
    BufferView attn_sconv;        // [4, 2304] BF16 lag-major
    BufferView mlp_sconv;         // [4, 2304] BF16 lag-major
    BufferView mlp_norm;          // [2304] BF16

    // Loop core cross-pass queries & rank-64 controllers (layers core_start..core_end-1)
    BufferView loop_msg_queries;  // [4, 2304] F32 (order: attn/q, k, v, mlp)
    std::array<LoopControllerWeights, 4> ctrl; // 0=attn, 1=k, 2=v, 3=mlp

    // MoE router & experts
    BufferView      router_w;     // [128, 2304] BF16
    BufferView      router_bias;  // [128] F32
    BufferView      expert_perm;  // Optional [128] U32
    QuantWeightView w13;          // [128, 2304, ...] pre-deinterleaved gate|up
    QuantWeightView w2;           // [128, 2304, ...]
};

struct DSparkLayerWeights {
    BufferView      input_norm;     // [2304] BF16
    BufferView      post_attn_norm; // [2304] BF16
    BufferView      dflare_norm;    // [2304] BF16
    BufferView      q_norm;         // [128] BF16
    BufferView      k_norm;         // [128] BF16
    BufferView      k_norm_ctx;     // [128] BF16
    QuantWeightView qkv;            // [5120, 2304] (q:3072 | k:1024 | v:1024)
    QuantWeightView ctx_kv;         // [2048, 2304] (k_ctx:1024 | v_ctx:1024)
    QuantWeightView o_proj;         // [2304, 3072]
    QuantWeightView gate_up;        // [18432, 2304] (gate:9216 | up:9216)
    QuantWeightView down;           // [2304, 9216]
};

struct DSparkWeights {
    bool            loaded = false;
    DraftWeightTier tier   = DraftWeightTier::BF16;

    BufferView fuse_alpha;         // [4, 4] F32 (softmaxed fuse_weight)
    BufferView mask_embed;         // [2304] BF16
    BufferView norm;               // [2304] BF16
    std::array<DSparkLayerWeights, kDsparkNumLayers> layers;

    // Markov RNN head (rank 256)
    BufferView markov_dflare_norm; // [2304] BF16
    BufferView markov_w1;          // [200058, 256] BF16
    BufferView markov_rnn_proj_w;  // [768, 5120] BF16 ([state:256|w1:256|h:2304|f_rnn:2304])
    BufferView markov_rnn_proj_b;  // [768] BF16
    BufferView markov_fold_w;      // [200058, 256] BF16
    BufferView markov_fold_b;      // [200058] F32

    // Draft lm_head: mtp.draft_unembed (NVFP4_Sidecar) or shared target unembed
    QuantWeightView draft_unembed;
};

struct GlobalWeights {
    BufferView      embed;           // [200058, 2304] BF16
    BufferView      embed_norm;      // [2304] BF16
    BufferView      norm;            // [2304] BF16
    QuantWeightView unembed;         // [200058, 2304] BF16 | P12 | FP8_PerRow | NVFP4

    // Optional exact FP8 HeadScreen (greedy 1-row)
    bool       has_head_screen = false;
    BufferView screen_fp8;           // [200058, 2304] FP8_E4M3
    BufferView screen_scale;         // [200058] F32
    BufferView screen_err_l2;        // [200058] F32

    // AttnRes queries (pre-scaled by D^-0.5 when kFlagPreScaledQueries)
    std::vector<BufferView> attn_queries; // [num_layers - 1], idx i-1 for layer i >= 1
    std::vector<BufferView> mlp_queries;  // [num_layers]
    BufferView              output_query; // [2304] F32

    // Contiguous [num_core_layers, 4, hidden_size] F32 view for single-launch LoopMsgPreDispatch
    BufferView all_loop_msg_queries;
};

struct WeightLoadOptions {
    bool require_exact_inkling2_dims = true;
    bool verify_xxh64_checksums      = false; // True verifies non-zero per-tensor checksums
    bool require_nonzero_blake3      = false; // True rejects all-zero model_fp_blake3
    bool wire_weights_on_start       = true;  // Sharded <=20 MTLResidencySets + warmup touch
    bool require_complete_graph      = true;  // True requires all mandatory tensors to exist
};

// Owns the generic `BundleMmap` (wired slab shards) plus Inkling2's resolved POD weight views.
class Inkling2Weights {
public:
    Inkling2Weights() = default;
    ~Inkling2Weights();

    Inkling2Weights(const Inkling2Weights&) = delete;
    Inkling2Weights& operator=(const Inkling2Weights&) = delete;
    Inkling2Weights(Inkling2Weights&&) noexcept;
    Inkling2Weights& operator=(Inkling2Weights&&) noexcept;

    // Load a `.dynamo` v1 (or Inkling2-family v2) bundle. `device` may be nullptr for CPU-only inspection.
    static Status load(const std::string& path,
                       MetalDevice* device,
                       const WeightLoadOptions& opts,
                       std::unique_ptr<Inkling2Weights>* out);

    const DynamoHeader&              header() const noexcept { return bundle_->header(); }
    const BundleInfo&                info() const noexcept { return bundle_->info(); }
    const BundleMmap&                bundle() const noexcept { return *bundle_; }
    const ModelConfig&               config() const noexcept { return config_; }
    const GlobalWeights&             globals() const noexcept { return globals_; }
    const std::vector<LayerWeights>& layers() const noexcept { return layers_; }
    const DSparkWeights&             dspark() const noexcept { return dspark_; }
    std::string_view                 json_metadata() const noexcept { return bundle_->json_metadata(); }
    uint32_t                         residency_shard_count() const noexcept {
        return static_cast<uint32_t>(bundle_->residency_shard_count());
    }
    uint64_t                         wired_mapped_bytes() const noexcept { return bundle_->wired_mapped_bytes(); }
    uint64_t                         unwired_mapped_bytes() const noexcept { return bundle_->unwired_mapped_bytes(); }

    const TensorEntry* find_tensor(std::string_view name) const noexcept;

private:
    void release() noexcept;
    Status resolve_all_tensors(MetalDevice* device, const WeightLoadOptions& opts);
    bool resolve_quant_weight(const std::string& stem, QuantWeightView* out) const;

    ModelConfig                 config_ = {};
    std::unique_ptr<BundleMmap> bundle_;

    MetalBuffer                 loop_msg_packed_buf_; // Owned if loop_msg_queries needed packing
    std::vector<uint8_t>        loop_msg_packed_cpu_; // CPU backing when device == nullptr

    GlobalWeights             globals_ = {};
    std::vector<LayerWeights> layers_;
    DSparkWeights             dspark_  = {};
};

// v0.18.0 name kept so every graph/drafter/test call site is unchanged.
using DynamoWeights = Inkling2Weights;

} // namespace dynamo::inkling2

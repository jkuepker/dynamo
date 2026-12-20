#pragma once
// src/models/muse_glimmer/mg_weights.hpp — zero-copy weight views for the Muse-Glimmer target and DFlash-2 assistant.
//
// Both bundles are `.dynamo` v2 (pack_muse_glimmer.py): NVFP4_G16 linears (data = packed E2M1 [N, K/2], aux = E4M3
// [N, K/16], scalar_scale = weight_scale_2) and BF16 norms / conv / selector tensors, all in the WIRED slab (one
// queue-bound residency shard set per bundle, warmed at load). Every tensor is resolved by name ONCE at load into the
// POD structs below and shape-checked against the parsed config; the hot path never looks a tensor up by name.
// json_meta "input_scales" are ignored (activations are never quantized; the FP64 oracle does not use them).

#include "mg_config.hpp"
#include "kernels/mg_kernels.hpp"

#include "format/bundle_mmap.hpp"

#include "dynamo/metal_ctx.hpp"

#include <array>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace dynamo::muse_glimmer {

struct MgLayerWeights {
    BufferView  in_norm, post_attn_norm, pre_ff_norm, post_ff_norm;  // BF16 [H] centered (1 + w)
    NvFp4Weight q, k, v, g, o;                                         // g = self_attn.gate_proj
    NvFp4Weight gate, up, down;                                        // SwiGLU MLP
};

struct MgDraftLayerWeights {
    BufferView  in_norm, post_attn_norm;  // BF16 [H] standard (x * w)
    BufferView  q_norm, k_norm;           // BF16 [128] standard
    NvFp4Weight q, k, v, o, gate, up, down;
    BufferView  attn_conv_base, attn_conv_kp;  // BF16 [2, K, H], [2 K H / 16, H]
    BufferView  mlp_conv_base, mlp_conv_kp;
};

class MgWeights final {
public:
    static Status load(const std::string& path, MetalDevice* dev, const BundleLoadOptions& opts,
                       const MgConfig& cfg, std::unique_ptr<MgWeights>* out);

    const BundleMmap& bundle() const noexcept { return *bm_; }

    NvFp4Weight                 embed, lm_head;
    BufferView                  final_norm;  // BF16 [H] standard (x * w)
    std::vector<MgLayerWeights> layers;

private:
    std::unique_ptr<BundleMmap> bm_;
};

class MgDraftWeights final {
public:
    static Status load(const std::string& path, MetalDevice* dev, const BundleLoadOptions& opts,
                       const MgDraftConfig& cfg, std::unique_ptr<MgDraftWeights>* out);

    const BundleMmap& bundle() const noexcept { return *bm_; }

    NvFp4Weight                      fc;           // [H, T * H]
    BufferView                       hidden_norm;  // BF16 [H]
    BufferView                       norm;         // BF16 [H]
    BufferView                       sel_hproj;    // BF16 [rank, H]
    BufferView                       sel_pred;     // BF16 [V, rank]
    BufferView                       sel_succ;     // BF16 [V, rank]
    std::vector<MgDraftLayerWeights> layers;

private:
    std::unique_ptr<BundleMmap> bm_;
};

// Shape-checked view lookups (shared by both loaders; exposed for tests).
Status mg_find_nvfp4(const BundleMmap& bm, const std::string& name, uint32_t n, uint32_t k, NvFp4Weight* out);
Status mg_find_bf16(const BundleMmap& bm, const std::string& name, std::initializer_list<uint64_t> shape,
                    BufferView* out);

} // namespace dynamo::muse_glimmer

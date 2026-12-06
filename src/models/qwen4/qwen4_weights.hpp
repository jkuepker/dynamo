#pragma once

// src/models/qwen4/qwen4_weights.hpp — Qwen4 `.dynamo` v2 weight resolution into POD layer structs.
//
// Residency model (contract §5.6, roadmap §5.6):
//   * The bundle is mmapped by `BundleMmap::load(path, /*device=*/nullptr, ...)`: the wired fd keeps F_NOCACHE +
//     F_RDAHEAD = 0, the unwired PLE slab gets its own fd with MADV_RANDOM (or a prefault when
//     `prefault_unwired`). Because no device is passed, BundleMmap never wraps the UNWIRED slab in a MTLBuffer.
//   * This loader wraps only the WIRED byte ranges that hold dense (BF16 / I64-as-U64) tensors, at most
//     `kWeightShardCount` (20) residency shards, then commits + warms them.
//   * Routed experts are packed one tensor per expert (+ its F32 `weight_scale_inv` aux) by the packer, but the
//     M2.2 MoE kernels index stacked `[E, I, D]` / `[E, I/128, D/128]` arrays. They are restacked at load into one
//     wired `alloc_shared` buffer per layer (expert mmap pages are read once and never wired).
//   * The unwired PLE `FP8_Embedding` table is read ONLY through its host pointer by the CPU gather; it is never
//     wrapped, never added to an MTLResidencySet (`unwired_ple_bytes_in_residency_sets() == 0`).
// Pure C++ header (implementation in qwen4_weights.mm, ObjC++ with -fobjc-arc).

#include "qwen4_config.hpp"
#include "kernels/qwen4_kernels.hpp"

#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dynamo {
class BundleMmap;
}

namespace dynamo::qwen4 {

struct HcWeights {
    BufferView norm;   // BF16 [hc * D] raw w (1 + w applied in-kernel)
    BufferView down;   // BF16 [rank, hc * D]
    BufferView up;     // BF16 [hc * D, rank]
    BufferView inject; // BF16 [hc, hc * D] (invalid for the final mixer)
};

struct GdnWeights {
    BufferView qkv, z, b, a;       // BF16 projections
    BufferView conv;               // BF16 [C, 4]
    BufferView a_log, dt_bias;     // BF16 [Hv]
    BufferView norm;               // BF16 [128] (plain w, gated)
    BufferView out;                // BF16 [D, Hv * 128]
};

struct AttnWeights {
    BufferView q, k, v, o;         // BF16
    BufferView q_norm, k_norm;     // BF16 [head_dim]
    BufferView idx_qk;             // BF16 [(ih + 1) * 128, D]
    BufferView idx_q_norm, idx_k_norm; // BF16 [128]
};

struct MoeWeights {
    BufferView       router;       // BF16 [E, D]
    MoeExpertWeights experts;      // stacked (restacked at load)
    BufferView       sh_gate, sh_up, sh_down, sh_gate_scalar;
};

struct LayerWeights {
    bool        full = false;
    uint32_t    sub  = 0;          // index among full or GDN layers
    HcWeights   attn_hc, mlp_hc;
    GdnWeights  gdn;
    AttnWeights attn;
    MoeWeights  moe;
};

struct PleWeights {
    bool             present = false;
    BufferView       key, value, norm_key, norm_query, norm_conv, conv;
    const uint8_t*   table      = nullptr; // UNWIRED host pointer (E4M3 [rows, head_dim])
    uint64_t         table_rows = 0;
    uint32_t         head_dim   = 0;
    float            scale      = 0.0f;
    Qw4PleHashConsts consts{};
};

// MTP module (contract §8.3): fusion (pre-fc norms + fc projections), one full-attention decoder layer and its own
// final hyper-connection mixer (the head reuses the trunk lm_head).
struct MtpWeights {
    bool         present = false;
    BufferView   pre_fc_norm_embedding;  // BF16 [D]
    BufferView   fc_embedding;           // BF16 [D, D]
    BufferView   pre_fc_norm_hidden;     // BF16 [hc * D] (global RMS over hc * D)
    BufferView   fc_hidden;              // BF16 [D, D] (applied per stream)
    LayerWeights layer;                  // full = true, sub = num_full() (paged KV plane f_mtp)
    HcWeights    mixer;                  // mtp.hyper_connection_mixer (no inject)
};

struct ResidencyAudit {
    uint64_t unwired_bytes_in_residency_sets = 0; // MUST be 0
    uint32_t audited_buffers                 = 0; // engine-created Metal buffers checked for overlap
    uint32_t bundle_unwired_buffers          = 0; // BundleMmap unwired wrappers (MUST be 0)
    uint64_t unwired_slab_bytes              = 0;
    uint64_t wired_weight_bytes              = 0; // bytes added to weight residency shards
    uint32_t weight_spans                    = 0;
};

struct WeightLoadOptions {
    bool wire_weights_on_start = true;
    bool prefault_unwired      = false;
    bool verify_checksums      = false;
    bool load_mtp              = false;   // resolve + wire the MTP module (needs mtp_included && mtp_layers == 1)
    uint32_t restack_jobs      = 0;       // expert restack threads (0 => hardware concurrency); capped at 8
};

class Qwen4Weights final {
public:
    Qwen4Weights();
    ~Qwen4Weights();
    Qwen4Weights(const Qwen4Weights&) = delete;
    Qwen4Weights& operator=(const Qwen4Weights&) = delete;

    static Status load(MetalDevice& device, const std::string& bundle_path, const Qwen4Config& cfg,
                       const WeightLoadOptions& opts, std::unique_ptr<Qwen4Weights>* out);

    // Resolved views (load-time POD; the hot path indexes `layers[l]` directly).
    BufferView                embed;
    BufferView                lm_head;
    HcWeights                 mixer;
    std::vector<LayerWeights> layers;
    PleWeights                ple;
    MtpWeights                mtp;

    // Register an engine-created Metal buffer for the residency audit (host-address overlap check).
    void track_buffer(const MetalBuffer& buf);
    // Bytes of the unwired PLE slab reachable from any engine Metal buffer / residency set (MUST be 0).
    uint64_t       unwired_ple_bytes_in_residency_sets() const noexcept;
    ResidencyAudit audit() const noexcept;

    const void* unwired_base() const noexcept;
    uint64_t    unwired_bytes() const noexcept;
    const Hash256& model_fp() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dynamo::qwen4

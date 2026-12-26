#pragma once

// src/models/nemochonk/nc_weights.hpp — NemoChonk `.dynamo` v2 zero-copy weight views (single-GPU Metal 4).

#include "nc_config.hpp"

#include "format/bundle_mmap.hpp"
#include "dynamo/metal_ctx.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dynamo::nemochonk {

struct Mxfp4ExpertWeight {
    BufferView blocks;     // U8 [E, N, K/2]
    BufferView scales;     // U8 [E, N, K/32] (UE8M0)
    uint32_t   num_experts = 0;
    uint32_t   n           = 0;
    uint32_t   k           = 0;
    bool valid() const noexcept { return blocks.valid() && scales.valid(); }
};

struct NcWideConnViews {
    BufferView read_logit;       // F32 [num_residuals]
    BufferView write_logit;      // F32 [num_residuals]
    BufferView retention_logit;  // F32 [num_residuals]
};

struct NcBlockWeights {
    NcBlockSpec     spec{};
    NcWideConnViews attn_wr{};
    BufferView      att_norm;        // BF16 [dim]

    // GDP
    BufferView gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate;        // BF16
    BufferView gdp_w_decay, gdp_w_beta;                    // BF16
    BufferView gdp_q_conv, gdp_k_conv, gdp_v_conv;         // BF16 [*, K=4]
    BufferView gdp_a_log, gdp_dt_bias;                     // F32 [n_v_heads]
    BufferView gdp_o_norm;                                 // BF16 [n_v_heads * 64] or [64]
    bool       gdp_o_norm_per_channel = true;
    BufferView gdp_wo;                                     // BF16 [dim, n_v_heads * 64]

    // DSA + Lightning Indexer
    BufferView dsa_wq, dsa_wk, dsa_wv, dsa_wo;             // BF16
    BufferView idx_q_norm_w, idx_q_norm_b;                 // BF16 [dim]
    BufferView idx_wq_b;                                   // BF16 [ih * ihd, dim]
    BufferView idx_wk;                                     // BF16 [ihd, dim]
    BufferView idx_k_norm_w, idx_k_norm_b;                 // BF16 [ihd]
    BufferView idx_weights_proj;                           // BF16 [ih, dim]

    // FFN common
    NcWideConnViews ffn_wr{};
    BufferView      ffn_norm;                              // BF16 [dim]

    // Dense FFN
    BufferView dense_w1, dense_w2;                         // BF16

    // Shortcut Latent MoE
    BufferView        shortcut_read_logit;                 // F32 [num_residuals]
    BufferView        shortcut_pre_norm;                   // BF16 [dim]
    BufferView        moe_gate;                            // BF16 [E, dim]
    BufferView        moe_router_bias;                     // F32 [E]
    BufferView        moe_down_proj;                       // BF16 [latent, dim]
    BufferView        moe_expert_norm;                     // BF16 [latent]
    BufferView        moe_up_proj;                         // BF16 [dim, latent]
    Mxfp4ExpertWeight experts_w1;                          // [E, expert_hidden, latent]
    Mxfp4ExpertWeight experts_w2;                          // [E, latent, expert_hidden]
    BufferView        shared_w1, shared_w2;                // BF16
};

struct NcMtpWeights {
    bool           valid = false;
    BufferView     norm_e, norm_h, norm;  // BF16 [dim]
    BufferView     linear;                // BF16 [dim, 2 * dim]
    NcBlockWeights blk{};                 // single-stream DSA + Shortcut Latent MoE (no wide-residual logits)
};

class NcWeights {
public:
    static Status load(const std::string& path,
                       MetalDevice* dev,
                       const BundleLoadOptions& opts,
                       const NcConfig& cfg,
                       std::unique_ptr<NcWeights>* out);

    const BundleInfo& info() const noexcept { return bm_->info(); }
    const BundleMmap& bundle() const noexcept { return *bm_; }

    BufferView embed;               // BF16 [vocab, dim]
    BufferView output;              // BF16 [vocab, dim]
    BufferView final_norm;          // BF16 [dim]
    BufferView readout_logit;       // F32 [num_residuals]

    std::vector<NcBlockWeights> blocks;
    NcMtpWeights                mtp;

private:
    NcWeights() = default;
    std::unique_ptr<BundleMmap> bm_;
};

} // namespace dynamo::nemochonk

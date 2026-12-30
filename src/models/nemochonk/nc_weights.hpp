#pragma once

// src/models/nemochonk/nc_weights.hpp — NemoChonk `.dynamo` v2 zero-copy weight views (single-GPU Metal 4)
// and Wave 8 load-time streaming per-row FP8 E4M3 trunk + `lm_head` quantization (`DYNAMO_NC_W8_TRUNK_FP8=1`).

#include "nc_config.hpp"

#include "format/bundle_mmap.hpp"
#include "dynamo/metal_ctx.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dynamo::nemochonk {

struct NcLinearWeight {
    BufferView data;            // BF16 [N, K] when !is_fp8; OCP FP8 E4M3 U8 [N, K] when is_fp8
    BufferView scales;          // empty when !is_fp8; F32 [N] row_scale when is_fp8
    bool       is_fp8 = false;

    bool valid() const noexcept { return data.valid() && (!is_fp8 || scales.valid()); }
};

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
    NcLinearWeight gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate;    // BF16 or FP8 E4M3
    BufferView     gdp_w_decay, gdp_w_beta;                // BF16 (always native)
    BufferView     gdp_q_conv, gdp_k_conv, gdp_v_conv;     // BF16 [*, K=4]
    BufferView     gdp_a_log, gdp_dt_bias;                 // F32 [n_v_heads]
    BufferView     gdp_o_norm;                             // BF16 [n_v_heads * 64] or [64]
    bool           gdp_o_norm_per_channel = true;
    NcLinearWeight gdp_wo;                                 // BF16 or FP8 E4M3 [dim, n_v_heads * 64]

    // DSA + Lightning Indexer
    NcLinearWeight dsa_wq, dsa_wk, dsa_wv, dsa_wo;         // BF16 or FP8 E4M3
    BufferView     idx_q_norm_w, idx_q_norm_b;             // BF16 [dim]
    NcLinearWeight idx_wq_b;                               // BF16 or FP8 E4M3 [ih * ihd, dim]
    NcLinearWeight idx_wk;                                 // BF16 or FP8 E4M3 [ihd, dim]
    BufferView     idx_k_norm_w, idx_k_norm_b;             // BF16 [ihd]
    BufferView     idx_weights_proj;                       // BF16 [ih, dim] (always native)

    // FFN common
    NcWideConnViews ffn_wr{};
    BufferView      ffn_norm;                              // BF16 [dim]

    // Dense FFN
    NcLinearWeight dense_w1, dense_w2;                     // BF16 or FP8 E4M3

    // Shortcut Latent MoE
    BufferView        shortcut_read_logit;                 // F32 [num_residuals]
    BufferView        shortcut_pre_norm;                   // BF16 [dim]
    BufferView        moe_gate;                            // BF16 [E, dim] (router: always native)
    BufferView        moe_router_bias;                     // F32 [E]
    NcLinearWeight    moe_down_proj;                       // BF16 or FP8 E4M3 [latent, dim]
    BufferView        moe_expert_norm;                     // BF16 [latent]
    NcLinearWeight    moe_up_proj;                         // BF16 or FP8 E4M3 [dim, latent]
    Mxfp4ExpertWeight experts_w1;                          // [E, expert_hidden, latent]
    Mxfp4ExpertWeight experts_w2;                          // [E, latent, expert_hidden]
    NcLinearWeight    shared_w1, shared_w2;                // BF16 or FP8 E4M3
};

struct NcMtpWeights {
    bool           valid = false;
    BufferView     norm_e, norm_h, norm;  // BF16 [dim]
    NcLinearWeight linear;                // BF16 or FP8 E4M3 [dim, 2 * dim]
    NcBlockWeights blk{};                 // single-stream DSA + Shortcut Latent MoE (no wide-residual logits)
};

class NcWeights {
public:
    ~NcWeights();

    static Status load(const std::string& path,
                       MetalDevice* dev,
                       const BundleLoadOptions& opts,
                       const NcConfig& cfg,
                       std::unique_ptr<NcWeights>* out,
                       bool trunk_fp8 = false);

    const BundleInfo& info() const noexcept { return info_; }
    bool     trunk_fp8_enabled() const noexcept { return trunk_fp8_; }
    uint64_t quantized_bf16_bytes() const noexcept { return quantized_bf16_bytes_; }
    uint64_t fp8_allocated_bytes() const noexcept { return fp8_allocated_bytes_; }
    uint64_t wired_mmap_bytes() const noexcept { return wired_mmap_bytes_; }
    uint64_t native_copy_bytes() const noexcept { return native_copy_bytes_; }

    BufferView     embed;           // BF16 [vocab, dim] (always native)
    NcLinearWeight output;          // BF16 or FP8 E4M3 [vocab, dim] (`lm_head`)
    BufferView     final_norm;      // BF16 [dim]
    BufferView     readout_logit;   // F32 [num_residuals]

    std::vector<NcBlockWeights> blocks;
    NcMtpWeights                mtp;

private:
    NcWeights() = default;

    BundleInfo info_{};
    bool       trunk_fp8_            = false;
    uint64_t   quantized_bf16_bytes_ = 0;
    uint64_t   fp8_allocated_bytes_  = 0;
    uint64_t   wired_mmap_bytes_     = 0;
    uint64_t   native_copy_bytes_    = 0;

    // Declaration order matters: `mmap_wrapped_buffers_` MUST be destroyed before `bm_` (munmap).
    std::unique_ptr<BundleMmap>       bm_;
    std::vector<MetalBuffer>          mmap_wrapped_buffers_;
    std::vector<MetalBuffer>          fp8_buffers_;
    std::vector<MetalBuffer>          native_copy_buffers_;
    std::vector<std::vector<uint8_t>> cpu_slabs_;
};

} // namespace dynamo::nemochonk

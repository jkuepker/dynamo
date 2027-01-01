#pragma once

// src/models/nemochonk/nc_config.hpp — NemoChonk geometry & hybrid_layer_pattern parser from `.dynamo` v2
// json_meta ("dynamo.bundle/v2", written by tools/packers/nemochonk/pack_nemochonk.py). Pure C++20.

#include "nc_constants.hpp"

#include "dynamo/format.hpp"
#include "dynamo/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo::nemochonk {

enum class NcMixerKind : uint8_t { Gdp = 0, Dsa = 1 };
enum class NcFfnKind : uint8_t { None = 0, Dense = 1, Moe = 2 };

struct NcBlockSpec {
    uint32_t    block_idx      = 0;
    uint32_t    mixer_sublayer = 0;     // sublayer index of 'M' or '*'
    int32_t     ffn_sublayer   = -1;    // sublayer index of '-' or 'E' (-1 if no FFN)
    NcMixerKind mixer          = NcMixerKind::Gdp;
    NcFfnKind   ffn            = NcFfnKind::None;
    uint32_t    mixer_ordinal  = 0;     // 0..num_gdp-1 or 0..num_dsa-1
    uint32_t    ffn_ordinal    = 0;     // 0..num_dense-1 or 0..num_moe-1

    constexpr bool is_gdp() const noexcept { return mixer == NcMixerKind::Gdp; }
    constexpr bool is_dsa() const noexcept { return mixer == NcMixerKind::Dsa; }
    constexpr bool has_ffn() const noexcept { return ffn != NcFfnKind::None; }
    constexpr bool is_dense() const noexcept { return ffn == NcFfnKind::Dense; }
    constexpr bool is_moe() const noexcept { return ffn == NcFfnKind::Moe; }

    // Weight prefix sublayer for FFN tensors: dense FFN uses its own sublayer; MoE uses mixer's sublayer.
    constexpr uint32_t ffn_weight_sublayer() const noexcept {
        return is_dense() ? static_cast<uint32_t>(ffn_sublayer) : mixer_sublayer;
    }
};

struct NcConfig {
    uint32_t    dim        = 0;
    uint32_t    vocab_size = 0;
    uint32_t    n_layers   = 0;
    std::string hybrid_layer_pattern;
    uint32_t    hidden_dim = 0;  // dense FFN hidden
    uint32_t    max_position_embeddings = 1048576;

    float       rms_norm_eps     = kCanonRmsEps;
    float       l2_eps           = kCanonL2Eps;
    float       indexer_norm_eps = kCanonIndexerLnEps;
    float       tanh_clamp_scale = kCanonTanhClamp;

    // 3-stream wide residual
    uint32_t    num_residuals = kCanonNumResiduals;
    float       max_forget    = kCanonMaxForget;

    // GDP
    uint32_t    gdp_qk_heads      = 0;
    uint32_t    gdp_v_heads       = 0;
    uint32_t    gdp_qk_head_dim   = kGdpDk;
    uint32_t    gdp_v_head_dim    = kGdpDv;
    uint32_t    gdp_conv_kernel   = kGdpConvKernel;
    uint32_t    gdp_householder   = kGdpMaxHouseholder;

    // DSA + Lightning Indexer
    uint32_t    dsa_heads        = 0;
    uint32_t    dsa_kv_heads     = 1;
    uint32_t    dsa_head_dim     = 256;
    uint32_t    index_heads      = 4;
    uint32_t    index_head_dim   = 128;
    uint32_t    index_topk       = 2048;

    // Shortcut Latent MoE
    uint32_t    num_experts          = 0;
    uint32_t    moe_topk             = 0;
    float       routed_scale         = kCanonRoutedScale;
    uint32_t    expert_hidden_dim    = 0;
    uint32_t    expert_latent_dim    = 0;
    uint32_t    shared_hidden_dim    = 0;
    bool        router_bias_on_logits = false;

    // Built-in MTP
    bool        has_mtp   = false;
    uint32_t    mtp_depth = 0;

    // Tokenizer metadata
    int32_t              eos_id = kTokEos;
    std::vector<int32_t> stop_ids;

    // Derived block layout
    std::vector<NcBlockSpec> blocks;
    uint32_t num_gdp   = 0;
    uint32_t num_dsa   = 0;
    uint32_t num_dense = 0;
    uint32_t num_moe   = 0;

    // Derived helper dims
    uint32_t gdp_q_dim() const noexcept { return gdp_qk_heads * gdp_qk_head_dim; }
    uint32_t gdp_k_dim() const noexcept { return gdp_householder * gdp_qk_heads * gdp_qk_head_dim; }
    uint32_t gdp_v_dim() const noexcept { return gdp_householder * gdp_v_heads * gdp_v_head_dim; }
    uint32_t gdp_o_dim() const noexcept { return gdp_v_heads * gdp_v_head_dim; }
    uint32_t gdp_conv_channels() const noexcept { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }
    uint32_t dsa_q_dim() const noexcept { return dsa_heads * dsa_head_dim; }
    uint32_t dsa_kv_dim() const noexcept { return dsa_kv_heads * dsa_head_dim; }
    uint32_t total_dsa_kv_layers() const noexcept { return num_dsa + (has_mtp ? 1u : 0u); }

    bool is_canonical() const noexcept {
        return dim == kCanonDim && vocab_size == kCanonVocab && blocks.size() == kCanonBlocks &&
               num_gdp == kCanonGdpBlocks && num_dsa == kCanonDsaBlocks && num_moe == kCanonMoeBlocks;
    }

    Status validate() const;
};

// Parse `hybrid_layer_pattern` ('M' GDP, '*' DSA, '-' dense FFN, 'E' MoE) into block specs.
Status parse_nc_pattern(std::string_view pattern,
                        std::vector<NcBlockSpec>* out_blocks,
                        uint32_t* out_gdp = nullptr,
                        uint32_t* out_dsa = nullptr,
                        uint32_t* out_dense = nullptr,
                        uint32_t* out_moe = nullptr);

// Parse & validate NemoChonk `.dynamo` v2 json_meta into `NcConfig`.
Status parse_nc_config(std::string_view json_meta, NcConfig* out);

// Canonical NemoChonk-Nano-95B-A7B geometry (fallback when json_meta is absent).
NcConfig nc_canonical_config(bool has_mtp = false);

// Overflow-safe estimate of fixed wired activation/scratch workspace bytes allocated by NemoChonkGraph.
uint64_t nc_estimate_workspace_bytes(const NcConfig& cfg,
                                     uint32_t max_tokens = kNcPrefillChunkDefault + kNcPrefillTailRows) noexcept;

// Overflow-safe estimate of per-slot GDP recurrent + conv state bytes (~49.1 MiB on canonical 95B).
uint64_t nc_estimate_per_slot_state_bytes(const NcConfig& cfg,
                                          uint32_t spec_records = kMaxTrainFreeDepth,
                                          uint32_t max_model_len = 65536u,
                                          uint32_t page_tokens = 256u) noexcept;

} // namespace dynamo::nemochonk

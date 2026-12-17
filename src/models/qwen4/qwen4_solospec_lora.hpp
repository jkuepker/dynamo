// src/models/qwen4/qwen4_solospec_lora.hpp — Phase T: SoloSpec self-speculative row-selective LoRA adapter
// (`Qwen4SoloSpecLora`). Loads a `.dynamo` v2 adapter bundle (`kQw4FlagDrafterBundle`, JSON `/solospec/`,
// `kind = "solospec-lora"`) and encodes the two-stage IEEE-strict BF16/FP32 LoRA delta kernels
// (`qw4_lora_down_bf16` + `qw4_lora_up_add_bf16`, shaders/qwen4/qw4_solospec_lora.metal) onto a MetalCommandStream.
//
// Numerics: delta = scale * (x A^T) B^T with scale = alpha / rank; y[row_start + r] = rA(y + delta) for the draft
// rows only. Rows [0, row_start) (verified context rows) and rows past the draft block are never touched, so a
// SoloSpec draft pass cannot perturb the T=0 verify numerics. LiteTree wiring is Stage 2 (not in this lane).

#pragma once

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "format/bundle_mmap.hpp"
#include "qwen4_constants.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo::qwen4 {

inline constexpr uint32_t kSoloSpecMaxRank        = 128;  // shader limit (z scratch row = 128 floats)
inline constexpr uint32_t kSoloSpecMaxRows        = 16;   // == kMaxTreeRows
inline constexpr uint32_t kSoloSpecScratchSlots   = 8;    // independent z scratch slots (see encode_lora_add)
inline constexpr uint32_t kSoloSpecMaxLayers      = 64;   // skip_layers is a uint64 bitmask

enum class SoloSpecMoeRouting : uint8_t {
    SharedOnly = 0, // draft passes skip the routed experts (shared expert only; lossy drafting)
    Full       = 1, // draft passes run the full routed MoE
};

// Projection that carries a LoRA: tensor names `layers.{l}.<name>.lora_{A,B}`.
enum class SoloSpecTarget : uint8_t {
    Q = 0, K, V, O, GdnQkv, GdnZ, GdnOut,
    Count
};
inline constexpr uint32_t kSoloSpecNumTargets = static_cast<uint32_t>(SoloSpecTarget::Count);
const char* solospec_target_name(SoloSpecTarget t) noexcept; // "q","k","v","o","gdn_qkv","gdn_z","gdn_out"

struct Qwen4SoloSpecConfig {
    uint32_t           rank          = 0;       // 4..128, % 4 == 0
    float              alpha         = 0.0f;    // LoRA alpha; scale() == alpha / rank
    uint32_t           block_size    = 0;       // 1..16 draft block (== max draft rows)
    int32_t            mask_token_id = 0;
    uint32_t           carry_topk    = 0;       // Prediction Carry top-k (0 = off, <= 8)
    float              carry_beta    = 0.0f;    // Prediction Carry blend in [0, 1]
    SoloSpecMoeRouting moe_routing   = SoloSpecMoeRouting::Full;
    uint64_t           skip_layers   = 0;       // bit l set: layer l is skipped on draft passes (LoRA never applied)
    std::string        target_config_sha256;    // lowercase 64-hex of the paired target config.json

    float scale() const noexcept { return alpha / static_cast<float>(rank); }
    bool  layer_skipped(uint32_t l) const noexcept { return l < 64u && ((skip_layers >> l) & 1ull) != 0ull; }
};

struct SoloSpecLoraOptions {
    std::string path;
    std::string expected_target_config_sha256; // required unless allow_unpaired_for_test
    bool        allow_unpaired_for_test = false;
    uint32_t    num_layers      = 40;          // target decoder layers (bounds skip_layers and tensor names)
    uint32_t    residency_shard = kRuntimeShardFirst + kRuntimeShardCount - 1u;
    bool        wire_weights    = true;
};

// Pure JSON parse + validation of the `/solospec/` object (exposed for tests).
Status parse_solospec_json(std::string_view json_meta, Qwen4SoloSpecConfig* out);

// Bundle header / JSON pairing validation (mirrors check_nd16_pairing).
Status check_solospec_pairing(const SoloSpecLoraOptions& opts, std::string* paired_sha = nullptr);

class Qwen4SoloSpecLora final {
public:
    ~Qwen4SoloSpecLora();
    Qwen4SoloSpecLora(const Qwen4SoloSpecLora&) = delete;
    Qwen4SoloSpecLora& operator=(const Qwen4SoloSpecLora&) = delete;

    static Status load(MetalDevice& dev, const SoloSpecLoraOptions& opts, std::unique_ptr<Qwen4SoloSpecLora>* out);

    const Qwen4SoloSpecConfig& config() const noexcept { return cfg_; }
    const Hash256&             model_fp() const noexcept { return model_fp_; }
    uint32_t                   num_layers() const noexcept { return num_layers_; }
    uint64_t                   weight_bytes() const noexcept { return weight_bytes_; }
    uint64_t                   scratch_bytes() const noexcept { return scratch_.size; }

    // True when layer `l` has a LoRA for `t` (never true for skipped layers' draft usage — see encode_lora_add).
    bool     has_lora(uint32_t layer, SoloSpecTarget t) const noexcept;
    uint32_t lora_in_features(uint32_t layer, SoloSpecTarget t) const noexcept;  // K (0 when absent)
    uint32_t lora_out_features(uint32_t layer, SoloSpecTarget t) const noexcept; // N (0 when absent)
    BufferView lora_a(uint32_t layer, SoloSpecTarget t) const noexcept;          // BF16 [rank, K]
    BufferView lora_b(uint32_t layer, SoloSpecTarget t) const noexcept;          // BF16 [N, rank]

    // FP32 [16, rank] stage-1 scratch of `scratch_slot` (host-visible; for G0 tests / debugging).
    BufferView z_scratch(uint32_t scratch_slot) const noexcept {
        return scratch_.view(uint64_t(scratch_slot % kSoloSpecScratchSlots) * kSoloSpecMaxRows * kSoloSpecMaxRank *
                                 sizeof(float),
                             uint64_t(kSoloSpecMaxRows) * kSoloSpecMaxRank * sizeof(float));
    }

    // Encodes y[row_start + r, :] += scale * B (A x[row_start + r, :]) for r in [0, rows), BF16 in / BF16 out
    // (one RNE rounding), onto `s`. x: BF16 [>= row_start + rows, x_stride >= K]; y: BF16 [.., y_stride >= N].
    //   * No-op (Status::Ok, zero dispatches) when the layer is skipped or has no LoRA for `t`.
    //   * 1 <= rows <= 16; rows [0, row_start) of y are never touched.
    //   * Emits down -> stage_barrier -> up. The CALLER must barrier before this call (x and the base-projection
    //     y complete) and after it (before y is consumed).
    //   * Two adds encoded in one frame without an intervening barrier must use distinct `scratch_slot`s
    //     (< kSoloSpecScratchSlots), otherwise the second down-projection races the first up-projection's z reads.
    Status encode_lora_add(MetalCommandStream& s, uint32_t layer, SoloSpecTarget t, const BufferView& x,
                           uint32_t x_stride, const BufferView& y, uint32_t y_stride, uint32_t rows,
                           uint32_t row_start, uint32_t scratch_slot = 0) const;

    // Same as above with explicit adapter views (A [rank, K], B [N, rank]) and a caller scale — used by G0 tests.
    Status encode_lora_add_views(MetalCommandStream& s, const BufferView& A, const BufferView& B, uint32_t K,
                                 uint32_t N, float scale, const BufferView& x, uint32_t x_stride,
                                 const BufferView& y, uint32_t y_stride, uint32_t rows, uint32_t row_start,
                                 uint32_t scratch_slot = 0) const;

private:
    Qwen4SoloSpecLora() = default;

    struct Lora {
        BufferView a;
        BufferView b;
        uint32_t   K = 0;
        uint32_t   N = 0;
        bool       present() const noexcept { return K != 0u; }
    };

    const Lora* find(uint32_t layer, SoloSpecTarget t) const noexcept;

    Qwen4SoloSpecConfig             cfg_{};
    Hash256                         model_fp_{};
    uint32_t                        num_layers_   = 0;
    uint64_t                        weight_bytes_ = 0;
    std::unique_ptr<BundleMmap>     bundle_;
    std::vector<Lora>               loras_;   // [num_layers * kSoloSpecNumTargets]
    MetalPipeline                   pipe_down_;
    MetalPipeline                   pipe_up_;
    MetalBuffer                     scratch_; // FP32 [kSoloSpecScratchSlots, 16, 128]
};

} // namespace dynamo::qwen4

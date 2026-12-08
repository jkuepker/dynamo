#pragma once

// src/models/qwen4/qwen4_dflash.hpp — standalone Qwen4 DFlash2 speculative drafter (spec §2.4, lane model-qwen4).
//
// Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` (`DFlash2DraftModel`, 5 causal qwen3-style sliding-window layers,
// dynamic grouped convs k = 2 / group 16, candidate selector rank 256 / top-16). Two weight containers:
//   * BF16 safetensors (`model.safetensors` + `config.json`; `path` = the directory or the .safetensors file)
//   * FITQ v1.0 `.fitq` (47 packed t6 linears rot_in 2048 / rot_out 1 + 47 sign records + 34 exact BF16;
//     `path` = the .fitq file or a directory holding exactly one .fitq). The config comes from the embedded
//     `meta.drafter.source.config`.
//
// Model math (ported op-for-op from the Inkling2 DFlash2 drafter `src/models/inkling2/dflash_drafter.cpp`, the
// same `DFlash2DraftModel` architecture; NOT verified against an HF / SGLang reference forward of the Qwen4 drafter):
//   ingest(pos):  h = fc(taps[5 x target_hidden]) -> hn = RMSNorm(h, hidden_norm)
//                 per layer: K = RoPE(k_norm(k_proj(hn))), V = v_proj(hn) -> ring[pos % kKvRingCap]
//   block(a, P):  x0 = engine-supplied target embeddings of [a, MASK x k] at P .. P + k; per layer:
//                   n1 = RMSNorm(x, ln1); dA = attention_conv.kernel_projection(n1)
//                   c  = conv_branch0(n1; dA); q/k/v = proj(c); q,k = RoPE(norm(.)); k,v -> ring[P + t]
//                   a  = causal attention over ring keys [ctx_lo, P + t], ctx_lo = max(valid_pos_lo, P - 2047)
//                   x  = rA(conv_branch1(o_proj(a); dA) + x)
//                   n2 = RMSNorm(x, ln2); dM = mlp_conv.kernel_projection(n2); c2 = conv_branch0(n2; dM)
//                   x  = rA(conv_branch1(down(rA(rA(silu(gate(c2))) * up(c2))); dM) + x)
//                 hfinal = RMSNorm(x, norm); selproj = hidden_projection(hfinal) (FP32)
//   select:       per drafted position s (hfinal row s + 1): top-16 of the target logits (lowest id on ties),
//                 l_j = logit_j + <succ_cb[c_j], pred_cb[prev] (.) selproj_s>, prev chained from the anchor.
//                 T = 0: argmax l_j (lowest id on ties). T > 0: q = softmax(l / T) in FP32; the draw is an
//                 inverse-CDF over exactly those 16 FP32 probabilities with a Philox4x32-10 53-bit uniform
//                 (key = seed, counter = (anchor_pos + 1 + s, kDf2DrawPurpose, 0, 0)); all 16 (id, q) pairs are
//                 retained (sparse-q contract, spec §2.4.5).
//   Window: the spec's block-level window — every block row sees context keys >= P - 2047 (and >= valid_pos_lo)
//   plus the block rows 0..t (causal). Conv history = the block only (row 0 has no predecessor).
//   RMSNorm uses plain `w` (`use_gemma_norm = false`).
//
// Ring: kKvRingCap = 2112 rows per (slot, layer, K|V), BF16 [layers][2][2112][kv_heads * 128] per slot, rows keyed by
// absolute position (pos % 2112). Rows < valid_pos_lo are masked; kv_len is the committed context length. The block
// pass writes its own K/V rows at P .. P + k (>= kv_len); those rows are scratch until ingest overwrites them.
//
// Hot path (AGENTS.md §2.1): `Qwen4DFlash2` is `final`, no virtuals / std::function; encode_* and select() do no
// heap allocation and no env/string lookups (pipelines, weight views and scratch are resolved in load()). Every
// encode_* call starts AND ends with a DispatchToDispatch stage barrier (scratch WAR safety + output visibility).
// Nothing is allocated unless load() is called (zero cost when no drafter is configured).

#include "models/qwen4/qwen4_constants.hpp"

#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "kernels/fitq_kernels.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dynamo {
class FitqMmap;
}

namespace dynamo::qwen4 {

// SHA-256 of the 35B target `config.json` (== `meta.drafter.target.config_sha256` of the staged FITQ drafter).
inline constexpr const char* k35bTargetConfigSha256 =
    "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba";
// SHA-256 of the RadixArk drafter `config.json` (identical for the BF16 and FITQ drafters; FITQ
// `meta.drafter.source.config_sha256`). A BF16 drafter directory with exactly this config.json and no explicit
// pairing key is known to be paired with k35bTargetConfigSha256.
inline constexpr const char* k35bDrafterConfigSha256 =
    "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f";

// SHA-256 of the official FP8 checkpoint's `config.json` (Qwen/Qwen4-35B-A3B-FP8: the base config re-serialised with
// 4-space indentation + `quantization_config`). Same model identity as k35bTargetConfigSha256 (the base / BF16
// config.json, also shipped next to the FITQ target), so it canonicalises to it for drafter pairing.
inline constexpr const char* k35bFp8TargetConfigSha256 =
    "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f";

// Target pairing key: SHA-256 of the target config.json, with known quantized re-serialisations of the same
// checkpoint mapped to their base config hash (spec §2.4.2 pairs a drafter with the target MODEL, not its weight
// format). Unknown hashes pass through unchanged (strict).
inline std::string canonical_target_config_sha256(const std::string& sha) {
    return sha == k35bFp8TargetConfigSha256 ? std::string(k35bTargetConfigSha256) : sha;
}

inline constexpr uint32_t kDf2DrawPurpose = 0x44463244u;  // "DF2D": Philox counter word 1 of the T > 0 draft draw

// ---------------------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------------------
struct DFlash2Config {
    uint32_t hidden         = 0;     // hidden_size
    uint32_t layers         = 0;     // num_hidden_layers
    uint32_t heads          = 0;     // num_attention_heads
    uint32_t kv_heads       = 0;     // num_key_value_heads
    uint32_t head_dim       = 0;     // must be kDfHeadDim (128)
    uint32_t inter          = 0;     // intermediate_size
    uint32_t vocab          = 0;     // vocab_size (codebook rows)
    float    rope_theta     = 1.0e7f;
    float    rms_eps        = 1.0e-6f;
    uint32_t sliding_window = kDfSlidingWindow;
    uint32_t block_size     = kDfMaxBlock;
    uint32_t conv_kernel    = 2;     // dflash_config.conv_kernel_size (only 2 is supported)
    uint32_t conv_groups    = kDfConvGroup;  // CHANNELS per group (dflash_config.conv_group_size); G = hidden / this
    uint32_t sel_rank       = 256;   // dflash_config.selector_rank
    uint32_t sel_top_k      = kDfTopK;  // dflash_config.selector_top_k (must be 16)
    uint32_t target_layer_ids[kDfMaxTaps] = {};
    uint32_t num_taps       = 0;
    uint32_t target_hidden  = 0;     // per-tap width; config has none => hidden (re-derived from fc at load)
    int32_t  mask_token_id  = -1;
    bool     use_gemma_norm = false; // must be false
    bool     is_causal      = true;  // must be true
    std::string target_config_sha256;  // optional explicit pairing key (top-level or dflash_config), "" if absent

    uint32_t q_dim() const noexcept { return heads * head_dim; }
    uint32_t kv_dim() const noexcept { return kv_heads * head_dim; }
    uint32_t num_groups() const noexcept { return conv_groups ? hidden / conv_groups : 0; }
    uint32_t kp_dim() const noexcept { return 2u * conv_kernel * num_groups(); }  // kernel_projection rows
    uint32_t fc_in() const noexcept { return num_taps * target_hidden; }
};

// Parses (and validates) a drafter config.json. Unknown keys are ignored; missing required keys fail by name.
Status parse_dflash2_config(const std::string& json, DFlash2Config* out);

enum class DFlash2WeightFormat : uint8_t { Bf16, Fitq };

// ---------------------------------------------------------------------------------------------------------
// Draft output (select)
// ---------------------------------------------------------------------------------------------------------
struct DFlash2Draft {
    uint32_t k = 0;                 // drafted tokens (0..7)
    int32_t  ids[7]{};
    int32_t  cand_ids[7][16]{};     // top-16 candidates of each drafted position (distinct, < vocab)
    float    cand_probs[7][16]{};   // T > 0: the exact FP32 q used for the draw (sum ~= 1); T = 0: one-hot
    bool     has_cand_probs = false;  // true iff temperature > 0 (sparse-q DraftQ ready)
    float    draw_probs[7]{};       // q of the drafted id (T > 0) / softmax(l) confidence (T = 0)
};

struct DFlash2Options {
    std::string path;                          // drafter dir / .safetensors / .fitq
    uint32_t    slots = 1;                     // ring slots (each kv ring = ring_bytes_per_slot())
    uint32_t    target_hidden = 0;             // 0 = do not check; else must equal config/fc per-tap width
    uint32_t    target_vocab  = 0;             // 0 = config vocab; row stride of the logits passed to select()
    uint32_t    target_tap_layers_allowed_max = 0;  // 0 = do not check; else every target_layer_id <= this
    std::string expected_target_config_sha256; // REQUIRED: SHA-256 hex of the target's config.json bytes
    bool        verify_fitq_payload = false;   // full FITQ payload SHA-256 (slow)
    // --- additions ---
    std::string bf16_paired_target_config_sha256;  // BF16 drafters without pairing info (see check_dflash2_pairing)
    uint32_t    residency_shard = kRuntimeShardFirst + kRuntimeShardCount - 1;  // weights + rings + scratch
    bool        wire_weights = true;           // add buffers to the residency shard + commit + warm up
};

// Pairing check, device-free and header-only (never maps or wires the payload):
//   FITQ : FitqContainer header; meta.drafter.target.config_sha256 must equal expected.
//   BF16 : the drafter's paired target sha comes from (1) config key `target_config_sha256` (top level or inside
//          dflash_config), else (2) the known RadixArk drafter (config.json SHA-256 == k35bDrafterConfigSha256 ->
//          k35bTargetConfigSha256), else (3) opts.bf16_paired_target_config_sha256; none => FormatError.
//   Mismatch => InvalidArgument("dflash2 pairing: ..."), empty expected => InvalidArgument. On success fills
//   the paired sha, the detected format and the resolved weight file path.
Status check_dflash2_pairing(const DFlash2Options& opts, std::string* paired_sha, DFlash2WeightFormat* fmt,
                             std::string* weight_file = nullptr);

// ---------------------------------------------------------------------------------------------------------
// Selector core (device-free; Qwen4DFlash2::select() forwards here)
// ---------------------------------------------------------------------------------------------------------
struct DFlash2SelectArgs {
    const float*    target_logits = nullptr;  // [k, vocab_stride] FP32, row s = drafted position s
    uint32_t        vocab_stride  = 0;        // logits row stride (target vocab)
    const float*    selproj       = nullptr;  // [k, rank] FP32, row s = hidden_projection(hfinal row s + 1)
    const uint16_t* pred_cb       = nullptr;  // BF16 [cb_rows, rank]
    const uint16_t* succ_cb       = nullptr;  // BF16 [cb_rows, rank]
    uint32_t        cb_rows       = 0;
    uint32_t        rank          = 0;
    uint32_t        k             = 0;        // 1..7 positions to draft
    int32_t         anchor_tok    = 0;
    uint32_t        anchor_pos    = 0;
    float           temperature   = 0.0f;
    uint64_t        seed          = 0;
    float           cum_cut       = 0.0f;     // 0 = off; stop before s >= min_k when running confidence < cum_cut
    uint32_t        min_k         = 1;
    int32_t         eos_id        = -1;       // < 0 = none; a drafted EOS ends the draft (EOS itself is kept)
};
Status dflash2_select(const DFlash2SelectArgs& a, DFlash2Draft* out);

struct DFlash2SelectTop16Args {
    const float*    cand_vals   = nullptr;  // [k, 16] FP32 descending per row
    const int32_t*  cand_ids    = nullptr;  // [k, 16] I32 (< 0 => missing)
    const float*    selproj     = nullptr;  // [k, rank] FP32
    const uint16_t* pred_cb     = nullptr;  // BF16 [cb_rows, rank]
    const uint16_t* succ_cb     = nullptr;  // BF16 [cb_rows, rank]
    uint32_t        cb_rows     = 0;
    uint32_t        rank        = 0;
    uint32_t        k           = 0;
    int32_t         anchor_tok  = 0;
    uint32_t        anchor_pos  = 0;
    float           temperature = 0.0f;
    uint64_t        seed        = 0;
    float           cum_cut     = 0.0f;
    uint32_t        min_k       = 1;
    int32_t         eos_id      = -1;
};
Status dflash2_select_top16(const DFlash2SelectTop16Args& a, DFlash2Draft* out);

// ---------------------------------------------------------------------------------------------------------
// CPU reference state (G0 oracle, small fixtures only)
// ---------------------------------------------------------------------------------------------------------
struct DFlash2RefSlot {
    std::vector<uint16_t> ring;   // BF16 [layers][2][kDfKvRingCap][kv_dim] (same layout as the GPU ring)
    uint32_t kv_len = 0;
    uint32_t valid_pos_lo = 0;
};

// ---------------------------------------------------------------------------------------------------------
// Drafter
// ---------------------------------------------------------------------------------------------------------
class Qwen4DFlash2 final {
public:
    ~Qwen4DFlash2();
    Qwen4DFlash2(const Qwen4DFlash2&) = delete;
    Qwen4DFlash2& operator=(const Qwen4DFlash2&) = delete;

    // Requires `qwen4.metallib` already loaded into `dev` (qw4_df_* + dyn_fitq_* kernels).
    static Status load(MetalDevice& dev, const DFlash2Options& opts, std::unique_ptr<Qwen4DFlash2>* out);

    const DFlash2Config& config() const noexcept { return cfg_; }
    DFlash2WeightFormat  format() const noexcept { return fmt_; }
    // BLAKE3("dynamo.dflash2.model_fp\0" || format || identity): FITQ identity = the container model_fp
    // (BLAKE3 of signature || weights_sha256); BF16 identity = safetensors header bytes || file size || config.json.
    const Hash256&       model_fp() const noexcept { return model_fp_; }
    const std::string&   paired_target_config_sha256() const noexcept { return paired_sha_; }
    uint32_t             slots() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    uint64_t             weight_bytes() const noexcept { return weight_bytes_; }
    uint64_t             ring_bytes_per_slot() const noexcept;
    uint64_t             scratch_bytes() const noexcept { return scratch_bytes_; }
    void for_each_buffer(void (*fn)(const MetalBuffer&, void*), void* ctx) const;  // residency audit

    // ---- GPU (encode into the caller's open frame) ----
    // taps: BF16 [rows, num_taps * target_hidden] (tap-major within a row), row stride tap_row_stride_elems
    // (0 = dense). Ring rows pos0 .. pos0 + rows - 1. pos0 <= kv_len re-ingests (kv_len := pos0 + rows);
    // pos0 > kv_len leaves a hole => valid_pos_lo := pos0. Rows older than the last window are skipped.
    Status encode_ingest(MetalCommandStream& s, uint32_t slot, const BufferView& taps, uint32_t tap_row_stride_elems,
                         uint32_t rows, uint32_t pos0);
    // Unfused AttnNext tap store (DYNAMO_NO_P6B_TAP_FUSE=1): dst[r * dst_stride + c] = src[r * src_stride + c],
    // BF16 [rows, cols] (bit copy; same bits as the fused qw4_hc_*_tap epilogue). No barriers (caller's frame).
    Status encode_tap_store(MetalCommandStream& s, const BufferView& src, uint32_t src_stride, const BufferView& dst,
                            uint32_t dst_stride, uint32_t rows, uint32_t cols) const;
    BufferView x0_scratch() const noexcept { return x0_.view(); }  // BF16 [block_size, hidden], engine-filled
    // Block of k + 1 rows (anchor + k masks, 1 <= k <= block_size - 1) at anchor_pos.. ; anchor_pos must be in
    // [valid_pos_lo, kv_len] (anchor_pos < kv_len clamps kv_len := anchor_pos).
    Status encode_block(MetalCommandStream& s, uint32_t slot, uint32_t anchor_pos, uint32_t k);
    // Phase H fused FITQ block / ingest path (DYNAMO_NO_P6H_DF_OPT=1 => off). Bit-identical to the unfused path;
    // active only when the shape gate holds (FITQ, P6B opt on, hidden == 2048, every linear rot_in == 2048, ...).
    // set_p6h_opt() is the in-process A/B hook (tests / benches); it can never enable an ungated shape.
    // Also switches the drafter's FitqKernels Phase H routing (gemv_ro1, BM=16 linear) so "off" is the exact
    // pre-Phase-H kernel set.
    void set_p6h_opt(bool on) noexcept;
    // Wide ingest (n > 8) BM=16 tile (default on; tolerance-equal to the BM=64 path, 6.5x faster at 64 / 128 rows).
    void set_p6h_wide_bm16(bool on) noexcept {
        p6h_wide_bm16_ = on && p6h_nax16_ok_ && p6h_bm16_;
        apply_fitq_p6h();
    }
    bool p6h_wide_bm16() const noexcept { return p6h_wide_bm16_; }
    bool p6h_opt() const noexcept { return p6h_opt_on_; }
    // Defaults (all on while the fused path is on): ro1 (gemv_ro1), wide BM=16 ingest. Rollbacks at load:
    //   DYNAMO_NO_P6H_DF_OPT=1 (everything), DYNAMO_NO_P6H_GEMV_RO1=1, DYNAMO_NO_P6H_NAX_BM16=1 (also disables the
    //   wide BM=16 ingest), DYNAMO_NO_P6H_WIDE_BM16=1. Experimental, default off: DYNAMO_P6H_DF_NAX16=1 (block nax16).
    //   nax16  : fused block / ingest(n <= 8) projections run rotation -> BF16 + row sums -> gemm_nax_bm16 (FAST,
    //            tolerance-equal, NOT bit-equal to the STRICT GEMV); also routes ingest(n > 8) through BM=16.
    //   ro1    : rot_out == 1 packed GEMVs use dyn_fitq_gemv_ro1_* (STRICT, bit-identical to dyn_fitq_gemv_*; default on).
    void set_p6h_nax16(bool on) noexcept { p6h_nax16_ = on && p6h_opt_on_ && p6h_nax16_ok_; }
    bool p6h_nax16() const noexcept { return p6h_nax16_; }
    void set_p6h_gemv_ro1(bool on) noexcept;
    // Phase J Split-KV attention (default on; rollback DYNAMO_NO_P6J_DF_SPLITKV=1 read once at load, sticky). Engages
    // per block when span = anchor_pos + T - ctx_lo >= kP6jSplitMinSpan and the shape gate holds (head_dim == 128,
    // heads / kv_heads <= 8): GQA-shared K/V tiles, n_splits in [2, 16], ascending deterministic merge; on the
    // fused (FITQ) path the merge also applies the o_proj rotation. Below the threshold the exact pre-Phase-J
    // qw4_df_attn path runs (0-bit equal to the rollback). set_p6j_splitkv() is the in-process A/B hook; it can never
    // override the env rollback or enable an ungated shape.
    static constexpr uint32_t kP6jSplitMinSpan = 256;
    static constexpr uint32_t kP6jMaxSplits    = 16;
    void set_p6j_splitkv(bool on) noexcept { p6j_on_ = on && p6j_gate_ && !p6j_env_off_; }
    bool p6j_splitkv() const noexcept { return p6j_on_; }
    // Split plan for a span of `span` keys and T rows: returns n_splits (0 = use qw4_df_attn) and the chunk.
    uint32_t p6j_plan(uint32_t span, uint32_t T, uint32_t* chunk) const noexcept {
        return p6j_on_ ? p6j_plan_for(span, T, cfg_.kv_heads, chunk) : 0u;
    }
    // Device-free planner (tests / benches): ~4 CTAs per core on 40 cores, chunks >= 64 keys (multiple of 32),
    // n_splits in [2, 16], ns * chunk >= span > (ns - 1) * chunk; 0 when span < kP6jSplitMinSpan or T > 16.
    static uint32_t p6j_plan_for(uint32_t span, uint32_t T, uint32_t nkv, uint32_t* chunk) noexcept;
    bool p6h_wide_ingest_ = true;  // concurrent 10-way k/v for ingest(n > 8) (bit-identical); test knob
    BufferView hfinal() const noexcept { return hfinal_.view(); }    // BF16 [block_size, hidden]
    BufferView selproj() const noexcept { return selproj_.view(); }  // FP32 [block_size, rank]

    // ---- CPU after the engine downloads target logits [k, target_vocab] F32 computed on hfinal rows 1..k ----
    // Reads selproj() rows 1..k through the shared host pointer (the frame holding encode_block must be complete).
    // NOTE: `cum_cut` is a float confidence threshold (0 = off), not uint32_t.
    Status select(const float* target_logits, uint32_t k, int32_t anchor_tok, uint32_t anchor_pos, float temperature,
                  uint64_t seed, float cum_cut, int32_t eos_id, DFlash2Draft* out) const;
    // Same, with explicit selproj rows [k, rank] (row s = drafted position s).
    Status select_rows(const float* target_logits, const float* selproj_rows, uint32_t k, int32_t anchor_tok,
                       uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut, int32_t eos_id,
                       DFlash2Draft* out) const;
    // Fast selector consuming GPU top-16 candidates [k, 16] (skips full CPU vocab scan).
    Status select_top16(const float* cand_vals, const int32_t* cand_ids, uint32_t k, int32_t anchor_tok,
                        uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut, int32_t eos_id,
                        DFlash2Draft* out) const;

    uint32_t kv_len(uint32_t slot) const noexcept;
    uint32_t valid_pos_lo(uint32_t slot) const noexcept;
    void     rollback(uint32_t slot, uint32_t new_len) noexcept;  // kv_len := min(kv_len, new_len)
    void     reset_slot(uint32_t slot, uint32_t valid_pos_lo = 0) noexcept;  // kv_len := valid_pos_lo
    const uint16_t* ring_host(uint32_t slot) const noexcept;  // BF16 [layers][2][kDfKvRingCap][kv_dim] (tests)

    // ---- CPU FP32/FP64 references (BF16 drafters only; small fixtures) ----
    DFlash2RefSlot new_ref_slot() const;
    Status reference_ingest(DFlash2RefSlot* st, const uint16_t* taps, uint32_t tap_row_stride_elems, uint32_t rows,
                            uint32_t pos0) const;
    // x0: BF16 [k + 1, hidden]; outputs hfinal BF16 [k + 1, hidden], selproj FP32 [k + 1, rank].
    Status reference_block(DFlash2RefSlot* st, const uint16_t* x0, uint32_t anchor_pos, uint32_t k,
                           std::vector<uint16_t>* hfinal, std::vector<float>* selproj) const;

    // Load-time-resolved weight views (public POD so the .cpp helpers can use it; not part of the engine API).
    struct Lin {
        uint32_t        n = 0, k = 0;
        BufferView      bf16;            // BF16 [n, k]
        const uint16_t* host = nullptr;  // BF16 host view (reference)
        FitqWeight      fq;              // FITQ packed record (fmt == Fitq)
        BufferView      sign_in;         // u32 sign bits [ceil(k / 32)]
        uint32_t        rot_in = 1;
    };
    struct Vec {
        uint32_t        n = 0;
        BufferView      buf;             // BF16 [n]
        const uint16_t* host = nullptr;
    };
    struct Layer {
        Vec ln1, ln2, q_norm, k_norm, a_base, m_base;  // a_base / m_base: BF16 [2, 2, hidden]
        Lin q, k, v, o, gate, up, down, a_kp, m_kp;
    };

private:
    Qwen4DFlash2() = default;
    struct Pipes {
        MetalPipeline linear, rmsnorm, conv, rope, attn, swiglu, tap_store;
        MetalPipeline rn_rot, conv1_rn_rot, conv0_rot, swiglu_rot, rot2d;  // Phase H fused ops (FITQ only)
        MetalPipeline attn_split, attn_merge, attn_merge_rot;              // Phase J Split-KV attention
    };
    struct Slot {
        MetalBuffer ring;
        uint32_t    kv_len = 0;
        uint32_t    valid_lo = 0;
    };

    Status init_common(MetalDevice& dev, const DFlash2Options& opts);
    Status load_bf16(MetalDevice& dev, const std::string& file);
    Status load_fitq(MetalDevice& dev, const std::string& file, const DFlash2Options& opts);
    Status encode_linear(MetalCommandStream& s, const Lin& w, const BufferView& x, uint32_t x_stride, uint32_t rows,
                         const BufferView& y, uint32_t y_stride, bool out_f32, bool allow_split_k = true);
    void   encode_rmsnorm(MetalCommandStream& s, const Vec& w, const BufferView& x, uint32_t x_stride,
                          const BufferView& y, uint32_t rows);
    void   encode_conv(MetalCommandStream& s, const BufferView& x, const BufferView& dyn, const Vec& base,
                       uint32_t branch, const BufferView& res, const BufferView& out, uint32_t rows);
    // Phase H helpers (FITQ, p6h_opt_on_): GEMV on an already-rotated FP32 x_rot view (shared split-K policy).
    Status encode_gemv_rot(MetalCommandStream& s, const Lin& w, const BufferView& x_rot, uint32_t rows,
                           const BufferView& y, uint32_t y_stride, bool out_f32, bool allow_split_k);
    BufferView xrot_slot(uint32_t slot, uint32_t rows, uint32_t k) const;
    void     fused_rmsnorm_rot(MetalCommandStream& s, const Vec& w, const BufferView& x, uint32_t x_stride,
                               const BufferView& y, uint32_t rows, const BufferView* signs, uint32_t nsign);
    void     fused_conv1_rmsnorm_rot(MetalCommandStream& s, const BufferView& x, const Vec& base, uint32_t branch,
                                     const BufferView& res, const Vec& w, const BufferView& x_out,
                                     const BufferView& n_out, const BufferView& sign, uint32_t rows);
    void     fused_conv0_rot(MetalCommandStream& s, const BufferView& x, const Vec& base, const BufferView* signs,
                             uint32_t nsign, uint32_t rows);
    void     encode_ingest_ropes(MetalCommandStream& s, Slot& S, uint32_t n, uint32_t r0);
    bool     wide_ingest_ok(uint32_t n) const;
    void     dispatch_rot2d(MetalCommandStream& s, const BufferView& x, uint32_t x_stride, const BufferView& sign,
                            uint32_t slot, uint32_t rows, uint32_t cols);
    Status   encode_ingest_wide(MetalCommandStream& s, uint32_t slot, const BufferView& x, uint32_t stride, uint32_t n,
                                uint32_t r0);
    Status   encode_block_fused(MetalCommandStream& s, uint32_t slot, uint32_t anchor_pos, uint32_t T, uint32_t ctx_lo);
    Status   encode_ingest_fused(MetalCommandStream& s, uint32_t slot, const BufferView& x, uint32_t stride,
                                 uint32_t n, uint32_t r0);
    uint64_t ring_layer_off(uint32_t layer, uint32_t kv) const noexcept;
    void     ref_ingest_rows(DFlash2RefSlot* st, const uint16_t* taps, uint32_t stride, uint32_t rows,
                             uint32_t pos0) const;

    MetalDevice*        dev_ = nullptr;
    DFlash2Config       cfg_{};
    DFlash2WeightFormat fmt_ = DFlash2WeightFormat::Bf16;
    Hash256             model_fp_{};
    std::string         paired_sha_;
    uint32_t            target_vocab_ = 0;
    uint64_t            weight_bytes_ = 0;
    uint64_t            scratch_bytes_ = 0;
    uint32_t            residency_shard_ = 0;
    uint32_t            fitq_kmax_ = 0, fitq_nmax_ = 0;
    bool                opt_on_ = true;
    bool                p6h_gate_ = false;    // shape gate for the Phase H fused path (resolved once at load)
    bool                p6h_opt_on_ = false;  // gate && !DYNAMO_NO_P6H_DF_OPT (resolved once at load; no hot-path getenv)
    uint64_t            xrm_slot_bytes_ = 0;  // bytes per rotated-activation slot of xrm_
    bool                p6h_nax16_ = false;   // see set_p6h_nax16()
    bool                p6h_nax16_ok_ = false;  // every linear has rot_out == 1
    bool                p6h_env_off_ = false;   // DYNAMO_NO_P6H_DF_OPT was set at load
    bool                p6h_bm16_ = true;       // FitqKernels bm16 as resolved at load (!DYNAMO_NO_P6H_NAX_BM16)
    bool                p6h_ro1_ = true;      // desired gemv_ro1 while p6h is on (default !DYNAMO_NO_P6H_GEMV_RO1)
    bool                p6h_wide_bm16_ = false; // BM=16 in encode_ingest_wide (default !DYNAMO_NO_P6H_WIDE_BM16)
    void                apply_fitq_p6h() noexcept;
    struct FqRot {
        bool     valid = false;
        uint64_t x_addr = 0, sign_addr = 0;
        uint32_t rot_in = 0, k = 0, rows = 0;
    } fq_rot_;
    void rot_reset() noexcept { fq_rot_.valid = false; }
    bool p6j_gate_    = false;  // shape gate for Split-KV (head_dim == 128, G <= 8, scratch allocated)
    bool p6j_env_off_ = false;  // DYNAMO_NO_P6J_DF_SPLITKV was set at load
    bool p6j_on_      = false;  // gate && !env (resolved once at load; no hot-path getenv)
    // Split-KV attention for one layer into att_ (plain merge, `rot_sign` invalid) or straight into the rotated
    // o_proj input slot 0 (merge_rot2048, fused path). Returns false (nothing encoded) when the plan says "no split".
    bool encode_attn_split(MetalCommandStream& s, const BufferView& rk, const BufferView& rv, uint32_t anchor_pos,
                           uint32_t T, uint32_t ctx_lo, const BufferView* rot_sign);

    // weights
    Lin                fc_, selproj_w_;
    Vec                hidden_norm_, final_norm_;
    std::vector<Layer> layers_;
    const uint16_t*    pred_cb_ = nullptr;  // host BF16 [vocab, rank]
    const uint16_t*    succ_cb_ = nullptr;
    std::vector<MetalBuffer> weight_bufs_;   // wrapped mmap spans

    // BF16 file mapping / FITQ container
    int                       fd_ = -1;
    void*                     map_base_ = nullptr;
    uint64_t                  map_len_  = 0;
    std::unique_ptr<FitqMmap> fitq_map_;
    std::unique_ptr<FitqKernels> fitq_k_;

    Pipes pipes_{};
    std::vector<Slot> slots_;
    std::vector<float> inv_freq_host_;

    // scratch (shared, static)
    MetalBuffer inv_freq_, x0_, x_, n_, dyn_, c_, q_, kb_, vb_, qr_, att_, o_, g_, u_, m_, hfinal_, selproj_;
    MetalBuffer ih_, ihn_, ik_, iv_;  // ingest: [kDfMaxIngestRows, hidden] x2, [layers, rows, kv_dim] x2
    MetalBuffer fitq_ws_;
    MetalBuffer df_split_m_, df_split_l_, df_split_o_;  // Phase J: Split-KV partials [T][nq][<= 16 splits] (+ x 128)
    MetalBuffer rsm_;  // Phase H: row sums of the BF16 rotated slots (10 x 16 FP32)
    MetalBuffer xrm_;  // Phase H: 10 rotated FP32 activation slots [8 rows, fitq_kmax_] (concurrent projections)
    std::vector<MetalBuffer> scratch_list_;
};

}  // namespace dynamo::qwen4

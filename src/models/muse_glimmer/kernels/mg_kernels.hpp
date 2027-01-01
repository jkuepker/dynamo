#pragma once
// src/models/muse_glimmer/kernels/mg_kernels.hpp — Muse-Glimmer-1.5 Metal 4 kernel pipeline cache + dispatchers.
//
// INTERNAL to `src/models/muse_glimmer/` (+ `tests/muse_glimmer/`). Shaders: `shaders/muse_glimmer/mg_*.metal` ->
// `muse_glimmer.metallib` (IEEE-strict: mg_ops_strict / mg_nvfp4_gemv / mg_attn_decode / mg_dflash_ops;
// -ffast-math by file name: mg_nvfp4_nax / mg_attn_prefill_nax).
// Math contract: docs/plans/2026-12-19-muse-glimmer-15-dynamo.md. G0: tests/muse_glimmer/test_mg_kernels.mm.
//
// Hot-path rules (AGENTS.md §2.1): `MgKernels` is `final`, no virtuals, no std::function, no heap allocation per
// dispatch (stack buffer arrays + inline params). Pipelines are resolved once in `init()`, which fails if ANY
// kernel is missing.
//
// Encoding rules:
//   * Each method encodes into the caller's open frame (`begin_frame()` .. `commit()`).
//   * Composite ops (nvfp4_prefill) insert their own `stage_barrier()` between dependent dispatches. Between two
//     ops the CALLER inserts a barrier whenever the second consumes or overwrites a buffer touched by the first.
//   * BF16 tensors are raw uint16 bit patterns. Strides are in ELEMENTS; 0 means "dense".
//   * Unused optional buffers bind a shared zeroed dummy buffer that is never written.

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include "../../../../shaders/muse_glimmer/mg_common.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace dynamo::muse_glimmer {

inline constexpr const char* kMgMetallibName = "muse_glimmer.metallib";

// Contract §1 constants (dispatcher defaults; G0 passes them explicitly).
inline constexpr float kMgRmsEps        = 1e-5f;   // embed_norm, input / pre_ff, QK norm, final norm, DFlash-2
inline constexpr float kMgPostNormEps   = 1e-8f;   // post_attention_layernorm / post_feedforward_layernorm
inline constexpr float kMgQkScale       = 3.87f;   // qk_scale_factor (Q only, after the weightless QK norm)
inline constexpr float kMgRopeTheta     = 500000.0f;
inline constexpr float kMgOutputMult    = 0.19611613513818404f;  // 1 / sqrt(6656 / 256)
inline constexpr float kMgSoftcap       = 20.0f;
inline constexpr uint32_t kMgSlidingWindow = 2048;
inline constexpr float kMgAttnScale     = 0.08838834764831845f;  // 1 / sqrt(128)

// inv_freq[i] = 1 / theta^(2i / 128) in FP32 (same expression as HF's default rope init), i < 64. Computed ONCE at
// load into a caller-owned F32 [64] buffer consumed by qk_norm_rope.
void mg_rope_inv_freq_fp32(float theta, float* out64);

// Resolve `muse_glimmer.metallib` (EngineConfig overrides -> $DYNAMO_METALLIB_DIR -> build dir) and load it.
Status load_muse_glimmer_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path = nullptr);

// ---------------------------------------------------------------------------------------------------------
// Kernel table
// ---------------------------------------------------------------------------------------------------------
enum class MgKernel : uint32_t {
    EmbedNvfp4 = 0,
    RmsNorm,
    AddRmsNorm,
    Act,
    QkNormRope,
    Softcap,
    Argmax,
    Nvfp4Gemv,
    NaxActHalf,
    NaxF4G16Bm16,
    NaxF4G16Bm64,
    NaxF4M32Bm16,
    NaxF4M32Bm64,
    NaxH16Bm16,
    NaxH16Bm64,
    NaxBf16Bm16,
    NaxBf16Bm64,
    KvAppend,
    AttnDecode,
    AttnPrefillNax,
    DfDynConv,
    Bf16Gemv,
    DfTapConcat,
    DfTop16,
    DfCandidateSelector,
    DfAttnBlock,
    Nvfp4GemvLut,
    NaxBf16LutBm16,
    NaxBf16LutBm64,
    NaxBf16LutReuseBm128,
    NaxBf16LutReuseBm256,
    NaxSwigluReuseBm128,
    NaxBf16AluDbBm128,
    NaxQkvgBm128,
    AttnDecodeGqa2,
    AttnDecodeGqa4,
    AttnDecodeGqa8,
    AttnDecodeGqa16,
    Nvfp4GemvAluRb1,
    Nvfp4GemvAluRb4,
    Nvfp4GemvAluRb8,
    AttnDecodeTr2,
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(MgKernel::Count)> kMgKernelNames = {
    "mg_embed_nvfp4",
    "mg_rmsnorm",
    "mg_add_rmsnorm",
    "mg_act",
    "mg_qk_norm_rope",
    "mg_softcap",
    "mg_argmax",
    "mg_nvfp4_gemv",
    "mg_nvfp4_nax_act_half",
    "mg_nvfp4_nax_f4g16_bm16",
    "mg_nvfp4_nax_f4g16_bm64",
    "mg_nvfp4_nax_f4m32_bm16",
    "mg_nvfp4_nax_f4m32_bm64",
    "mg_nvfp4_nax_h16_bm16",
    "mg_nvfp4_nax_h16_bm64",
    "mg_nvfp4_nax_bf16_bm16",
    "mg_nvfp4_nax_bf16_bm64",
    "mg_kv_append",
    "mg_attn_decode",
    "mg_attn_prefill_nax",
    "mg_df_dyn_conv",
    "mg_bf16_gemv",
    "mg_df_tap_concat",
    "mg_df_top16",
    "mg_df_candidate_selector",
    "mg_df_attn_block",
    "mg_nvfp4_gemv_lut",
    "mg_nvfp4_nax_bf16_lut_bm16",
    "mg_nvfp4_nax_bf16_lut_bm64",
    "mg_nvfp4_nax_bf16_lut_reuse_bm128",
    "mg_nvfp4_nax_bf16_lut_reuse_bm256",
    "mg_nvfp4_nax_swiglu_reuse_bm128",
    "mg_nvfp4_nax_bf16_alu_db_bm128",
    "mg_nvfp4_nax_qkvg_bm128",
    "mg_attn_decode_gqa2",
    "mg_attn_decode_gqa4",
    "mg_attn_decode_gqa8",
    "mg_attn_decode_gqa16",
    "mg_nvfp4_gemv_alu_rb1",
    "mg_nvfp4_gemv_alu_rb4",
    "mg_nvfp4_gemv_alu_rb8",
    "mg_attn_decode_tr2",
};

// ---------------------------------------------------------------------------------------------------------
// Argument structs
// ---------------------------------------------------------------------------------------------------------

// One ModelOpt NVFP4_G16 matrix [n, k]: packed u8 [n, k/2], E4M3 scales u8 [n, k/16], weight_scale_2.
struct NvFp4Weight {
    BufferView w;
    BufferView s;
    float      gscale = 1.0f;
    uint32_t   n = 0;
    uint32_t   k = 0;
};

enum class NormMode : uint32_t {
    Centered = 0,  // x * (1 + w)
    Standard = 1,  // x * w
    NoScale  = 2,  // x
};

enum class ActOp : uint32_t {
    SwiGlu   = 0,  // rb(silu(a) * b)
    AttnGate = 1,  // rb(a * sigmoid(b))
};

enum class QkNorm : uint32_t {
    None     = 0,
    NoScale  = 1,  // target QK norm (weightless)
    Weighted = 2,  // DFlash-2 q_norm / k_norm (x * w)
};

// NVFP4 NAX prefill/verify GEMM paths (mg_nvfp4_nax.metal).
enum class NaxPath : uint32_t {
    F4G16 = 0,  // native half x fp4_e2m1, one NVFP4 group per NAX run (dynamic K = 16)
    F4M32,      // native half x fp4_e2m1, K = 32 runs over a zero-masked threadgroup X copy (2x MACs)
    H16,        // exact decode W -> threadgroup half, half x half
    Bf16,       // exact decode W -> threadgroup bfloat, bfloat x bfloat (dequant-to-bfloat fallback)
};

inline constexpr bool nax_path_uses_half(NaxPath p) noexcept {
    return p != NaxPath::Bf16;
}

struct AttnArgs {
    BufferView q;           // BF16 [rows, q_stride], head h at + h * 128
    BufferView k_pool;      // BF16 paged pool
    BufferView v_pool;
    BufferView page_table;  // I32
    BufferView positions;   // I32 [rows] logical positions
    BufferView masks;       // U32 [rows] (use_mask only)
    BufferView out;         // BF16 [rows, o_stride]
    uint32_t rows = 0;
    uint32_t hq = 32;
    uint32_t hkv = 2;
    uint32_t pos0 = 0;
    uint32_t window = 0;    // 0 = full causal, 2048 = SWA
    uint32_t page_tokens = 0;
    uint32_t q_stride = 0;  // 0 = hq * 128
    uint32_t o_stride = 0;  // 0 = hq * 128
    bool     use_mask = false;
    bool     window_from_pos0 = false;  // DFlash-2 anchor window
    uint32_t lo_min = 0;
    float    scale = kMgAttnScale;
};

struct AttnPrefillArgs {
    BufferView q;
    BufferView k_pool;
    BufferView v_pool;
    BufferView page_table;
    BufferView out;
    uint32_t rows = 0;
    uint32_t pos0 = 0;
    uint32_t hq = 32;
    uint32_t hkv = 2;
    uint32_t page_tokens = 0;  // % 32 == 0
    uint32_t window = 0;
    bool     causal = true;
    uint32_t kv_end = 0;       // non-causal: one past the last visible key slot
    uint32_t anchor = 0;       // non-causal: window anchor position
    uint32_t lo_min = 0;
    uint32_t q_stride = 0;
    uint32_t o_stride = 0;
    float    scale = kMgAttnScale;
};

struct DynConvArgs {
    BufferView x;        // BF16 [rows, x_stride]
    BufferView dkp;      // BF16 [rows, dk_stride] kernel_projection output
    BufferView base;     // BF16 [2, ktaps, dim]
    BufferView resid;    // mode 1
    BufferView norm_w;   // mode 1
    BufferView y;
    BufferView n_out;    // mode 1
    uint32_t rows = 0;
    uint32_t dim = 0;
    uint32_t ktaps = 2;
    uint32_t branch = 0;
    uint32_t x_stride = 0, dk_stride = 0, y_stride = 0, r_stride = 0, n_stride = 0;
    bool     res_norm = false;
    float    eps = kMgRmsEps;
};

struct SelectorArgs {
    BufferView cand_ids;   // I32 [k, 16]
    BufferView cand_vals;  // F32 [k, 16]
    BufferView hproj;      // F32 [k, hproj_stride]
    BufferView pred;       // BF16 [vocab, rank]
    BufferView succ;       // BF16 [vocab, rank]
    BufferView picks;      // I32 [k]
    BufferView sel;        // F32 [k, 16]
    uint32_t k_rows = 0;
    uint32_t rank = 256;
    uint32_t vocab = 0;
    int32_t  anchor = 0;
    uint32_t hproj_stride = 0;
    float    softcap = 0.0f;
};

// ---------------------------------------------------------------------------------------------------------
// MgKernels
// ---------------------------------------------------------------------------------------------------------
class MgKernels final {
public:
    Status init(MetalDevice& dev);
    bool ready() const noexcept { return ready_; }
    // Byte-pair-LUT NVFP4 decode (strict GEMV + the bf16 NAX path). Bit-identical to the per-nibble kernels; init()
    // turns it off when DYNAMO_NO_MG_FAST_GEMV is set.
    bool fast_gemv() const noexcept { return fast_gemv_; }
    void set_fast_gemv(bool on) noexcept { fast_gemv_ = on; }
    // Wave 7: single-decode tile-reuse NAX kernel for bf16 GEMMs with m >= kMgTileReuseMinM (bit-identical to the
    // bm64 kernel). init() turns it off when DYNAMO_NO_MG_W7_TILE_REUSE is set.
    bool tile_reuse() const noexcept { return tile_reuse_; }
    void set_tile_reuse(bool on) noexcept { tile_reuse_ = on; }
    // Wave 9 (opt-in default OFF: 256T/TG cuts M5 Max occupancy vs W7 BM=128):
    //   enabled via DYNAMO_MG_W9_BM256=1 / DYNAMO_MG_W9_SWIGLU_NAX=1 (NO_ overrides).
    bool bm256() const noexcept { return bm256_; }
    void set_bm256(bool on) noexcept { bm256_ = on; }
    bool swiglu_nax() const noexcept { return swiglu_nax_; }
    void set_swiglu_nax(bool on) noexcept { swiglu_nax_ = on; }
    // Wave 10 (default ON; 0-bit, schedule / decode only):
    //   alu_db : the m >= 128 tile-reuse GEMM decodes NVFP4 by ALU (DYNAMO_NO_MG_W10_NAX_ALU_DB=1 -> byte-pair LUT).
    //   attn_pf: NAX attention prefill drops the trailing per-key-block barrier where no hazard needs it
    //            (DYNAMO_NO_MG_W10_ATTN_PF=1).
    bool alu_db() const noexcept { return alu_db_; }
    void set_alu_db(bool on) noexcept { alu_db_ = on; }
    bool attn_pf() const noexcept { return attn_pf_; }
    void set_attn_pf(bool on) noexcept { attn_pf_ = on; }
    // Campaign 2 R1 (default ON; bit-identical to the paths they replace, latched at init):
    //   gqa_attn : attn_decode shares each K / V read across HT query heads (DYNAMO_NO_MG_C2R1_GQA_ATTN=1).
    //              DYNAMO_MG_C2R1_GQA_HT=2|4|8|16 overrides the row-count policy's HT cap (tuning).
    //   alu_gemv : the fast strict GEMV decodes NVFP4 in registers (DYNAMO_NO_MG_C2R1_ALU_GEMV=1).
    bool gqa_attn() const noexcept { return gqa_attn_; }
    void set_gqa_attn(bool on) noexcept { gqa_attn_ = on; }
    void set_gqa_ht_cap(uint32_t cap) noexcept { gqa_ht_cap_ = cap; }  // 0 = row-count policy
    bool alu_gemv() const noexcept { return alu_gemv_; }
    void set_alu_gemv(bool on) noexcept { alu_gemv_ = on; }
    // C2R2 (opt-in OFF after M5 Max A/B: DYNAMO_MG_C2R2_GQA_TR2=1): multi-row attn_decode shares each K / V read
    // across 2 rows x 4 heads. Bit-identical; off while a HT cap override is set.
    bool gqa_tr2() const noexcept { return gqa_tr2_; }
    void set_gqa_tr2(bool on) noexcept { gqa_tr2_ = on; }
    bool attn_uses_tr2(uint32_t rows, uint32_t hq, uint32_t hkv) const noexcept;
    // Query heads per threadgroup that attn_decode will use; 1 = the per-head kernel.
    uint32_t attn_heads_per_tg(uint32_t rows, uint32_t hq, uint32_t hkv) const noexcept;
    const MetalPipeline& pipeline(MgKernel k) const noexcept { return pipes_[static_cast<size_t>(k)]; }

    // ---- NVFP4 embed / GEMV / NAX GEMM ----------------------------------------------------------------------
    // ids I32 [rows] -> out BF16 [rows, out_stride]; normed = RMSNorm_noscale(eps) (target), raw for DFlash-2.
    Status embed_nvfp4(MetalCommandStream& s, const BufferView& ids, const NvFp4Weight& table, uint32_t vocab,
                       const BufferView& out, uint32_t rows, bool normed, float eps = kMgRmsEps,
                       uint32_t out_stride = 0);

    // Fused GEMV over n_mats (1..4) matrices sharing X [rows, x_stride] (rows 1..32, rows-exact). All matrices
    // share k. y_strides[i] = 0 -> dense n_i.
    Status nvfp4_gemv(MetalCommandStream& s, const BufferView& x, uint32_t rows, uint32_t x_stride,
                      const NvFp4Weight* mats, const BufferView* ys, uint32_t n_mats, bool out_f32 = false,
                      const uint32_t* y_strides = nullptr);
    Status nvfp4_gemv(MetalCommandStream& s, const BufferView& x, uint32_t rows, const NvFp4Weight& w,
                      const BufferView& y, bool out_f32 = false) {
        return nvfp4_gemv(s, x, rows, 0, &w, &y, 1, out_f32, nullptr);
    }

    // Range guard: BF16 [m, x_stride] -> half [m, h_stride] with exact per-row 2^-e prescale, rscale F32 [m] = 2^e.
    Status nax_act_half(MetalCommandStream& s, const BufferView& x, uint32_t m, uint32_t k, uint32_t x_stride,
                        const BufferView& xh, uint32_t h_stride, const BufferView& rscale, int32_t force_exp = -1);
    // One NAX GEMM. x is half (paths F4G16 / F4M32 / H16, with rscale) or BF16 (path Bf16). K % 64 == 0.
    Status nax_gemm(MetalCommandStream& s, NaxPath path, const BufferView& x, uint32_t x_stride,
                    const BufferView& rscale, const NvFp4Weight& w, const BufferView& y, uint32_t m,
                    uint32_t y_stride = 0, bool out_f32 = false);
    // Composite prefill: (half paths) act_half -> barrier -> GEMM; (Bf16) GEMM straight from x.
    // `xh` / `rscale` are caller workspaces ([m, k] half, [m] F32) for the half paths.
    // Fused q | k | v | g prompt pass: four NVFP4 matrices over the same BF16 x (dense outputs [m, n_i]).
    // Eligible only where `nax_gemm` would take the BM128 tile-reuse kernel (m >= 128, equal K % 64 == 0).
    bool   can_nax_qkvg(uint32_t m, const NvFp4Weight (&mats)[4]) const noexcept;
    Status nax_qkvg(MetalCommandStream& s, const BufferView& x, uint32_t m, uint32_t x_stride,
                    const NvFp4Weight (&mats)[4], const BufferView (&ys)[4]);
    Status nvfp4_prefill(MetalCommandStream& s, NaxPath path, const BufferView& x, uint32_t m, uint32_t x_stride,
                         const NvFp4Weight& w, const BufferView& y, const BufferView& xh, const BufferView& rscale,
                         uint32_t y_stride = 0, bool out_f32 = false);
    // Wave 9 fused gate + up + SwiGLU NAX prefill GEMM: y[m, n] = rb(silu(x @ gate^T * gs_g) * (x @ up^T * gs_u)).
    Status nax_swiglu(MetalCommandStream& s, const BufferView& x, uint32_t m, uint32_t x_stride,
                      const NvFp4Weight& gate, const NvFp4Weight& up, const BufferView& y, uint32_t y_stride = 0);

    // ---- norms / activations ----------------------------------------------------------------------------------
    Status rmsnorm(MetalCommandStream& s, NormMode mode, const BufferView& x, const BufferView& w,
                   const BufferView& y, uint32_t rows, uint32_t dim, float eps, uint32_t x_stride = 0,
                   uint32_t y_stride = 0);
    Status centered_rmsnorm(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& y,
                            uint32_t rows, uint32_t dim, float eps) {
        return rmsnorm(s, NormMode::Centered, x, w, y, rows, dim, eps);
    }
    Status standard_rmsnorm(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& y,
                            uint32_t rows, uint32_t dim, float eps = kMgRmsEps) {
        return rmsnorm(s, NormMode::Standard, x, w, y, rows, dim, eps);
    }
    Status rmsnorm_noscale(MetalCommandStream& s, const BufferView& x, const BufferView& y, uint32_t rows,
                           uint32_t dim, float eps = kMgRmsEps) {
        return rmsnorm(s, NormMode::NoScale, x, BufferView{}, y, rows, dim, eps);
    }
    // h <- rb(h + rb(centered(x, w, eps))); w_next valid -> xn <- rb(centered(h, w_next, eps_next)).
    Status add_rmsnorm(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& h,
                       uint32_t rows, uint32_t dim, float eps = kMgPostNormEps,
                       const BufferView& w_next = BufferView{}, const BufferView& xn = BufferView{},
                       float eps_next = kMgRmsEps, uint32_t x_stride = 0, uint32_t h_stride = 0,
                       uint32_t xn_stride = 0);
    Status act(MetalCommandStream& s, ActOp op, const BufferView& a, const BufferView& b, const BufferView& y,
               uint32_t rows, uint32_t n, uint32_t a_stride = 0, uint32_t b_stride = 0, uint32_t y_stride = 0);
    Status swiglu(MetalCommandStream& s, const BufferView& gate, const BufferView& up, const BufferView& y,
                  uint32_t rows, uint32_t n) {
        return act(s, ActOp::SwiGlu, gate, up, y, rows, n);
    }
    Status attn_gate(MetalCommandStream& s, const BufferView& attn, const BufferView& g, const BufferView& y,
                     uint32_t rows, uint32_t n) {
        return act(s, ActOp::AttnGate, attn, g, y, rows, n);
    }
    // Per-head norm * scale -> optional NeoX RoPE (positions I32 [rows], inv_freq F32 [64] from
    // mg_rope_inv_freq_fp32). x / y may alias (in place).
    Status qk_norm_rope(MetalCommandStream& s, const BufferView& x, const BufferView& y, const BufferView& positions,
                        uint32_t rows, uint32_t heads, QkNorm norm, float scale, bool rope,
                        const BufferView& inv_freq, const BufferView& w = BufferView{}, float eps = kMgRmsEps,
                        uint32_t x_stride = 0, uint32_t y_stride = 0);
    // y = cap * tanh(x * mult / cap) (FP32; x / y may alias).
    Status softcap(MetalCommandStream& s, const BufferView& x, const BufferView& y, uint32_t rows, uint32_t n,
                   float mult = kMgOutputMult, float cap = kMgSoftcap, uint32_t x_stride = 0, uint32_t y_stride = 0);
    Status argmax(MetalCommandStream& s, const BufferView& logits, uint32_t rows, uint32_t n,
                  const BufferView& out_ids, const BufferView& out_vals, uint32_t x_stride = 0);

    // ---- attention ------------------------------------------------------------------------------------------
    // K / V BF16 [rows, src_stride] (kvh at + kvh * 128) -> pool slots positions[r].
    Status kv_append(MetalCommandStream& s, const BufferView& k_src, const BufferView& v_src,
                     const BufferView& k_pool, const BufferView& v_pool, const BufferView& page_table,
                     const BufferView& positions, uint32_t rows, uint32_t hkv, uint32_t page_tokens,
                     uint32_t src_stride = 0);
    Status attn_decode(MetalCommandStream& s, const AttnArgs& a);
    Status attn_prefill_nax(MetalCommandStream& s, const AttnPrefillArgs& a);

    // ---- DFlash-2 -------------------------------------------------------------------------------------------
    Status df_dyn_conv(MetalCommandStream& s, const DynConvArgs& a);
    Status bf16_gemv(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& y,
                     uint32_t rows, uint32_t n, uint32_t k, bool out_f32 = false, uint32_t x_stride = 0,
                     uint32_t y_stride = 0);
    Status df_tap_concat(MetalCommandStream& s, const BufferView& taps, const BufferView& dst, uint32_t rows,
                         uint32_t dim, uint32_t n_taps, uint32_t src_stride = 0, uint32_t tap_stride = 0,
                         uint32_t dst_stride = 0);
    Status df_top16(MetalCommandStream& s, const BufferView& logits, uint32_t rows, uint32_t n,
                    const BufferView& out_ids, const BufferView& out_vals, float mult = 1.0f, uint32_t x_stride = 0);
    Status df_candidate_selector(MetalCommandStream& s, const SelectorArgs& a);
    // Non-causal SWA block attention (DFlash-2): rows = block rows at positions pos0 .. pos0 + rows - 1 whose K / V
    // already sit in slots pos0 + j; every row sees [max(lo_min, pos0 - (window - 1)), pos0) + all block rows.
    // `masks` must hold rows copies of (1 << rows) - 1 (caller-owned, U32).
    Status df_attn_block(MetalCommandStream& s, const AttnArgs& a);

private:
    BufferView opt(const BufferView& v) const noexcept { return v.valid() ? v : dummy_.view(); }

    std::array<MetalPipeline, static_cast<size_t>(MgKernel::Count)> pipes_{};
    MetalBuffer dummy_{};
    bool ready_ = false;
    bool fast_gemv_ = true;
    bool tile_reuse_ = true;
    bool bm256_ = false;
    bool swiglu_nax_ = false;
    bool alu_db_     = true;
    bool attn_pf_    = true;
    bool gqa_attn_   = true;
    bool gqa_tr2_    = false;
    bool alu_gemv_   = true;
    uint32_t gqa_ht_cap_ = 0;
};

} // namespace dynamo::muse_glimmer

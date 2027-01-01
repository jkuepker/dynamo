#pragma once
// src/models/muse_glimmer/mg_dflash.hpp — DFlash-2 drafter (Muse-Glimmer-1.5-30B-NVFP4-assistant) on Metal 4.
//
// Math = tools/eval/mg15_tiny.py `dflash_forward_fp64` (contract §6), op for op:
//   ingest (per committed target position c, from the captured post-layer target taps):
//     fc_out = Standard(taps_flat @ fc^T, hidden_norm);  K_ctx = RoPE(Standard_qk(fc_out @ k^T, k_norm));
//     V_ctx = fc_out @ v^T  -> drafter context ring slot c (per drafter layer)
//   block (anchor token at position a, then mask_token_id x (B - 1)):
//     x = RAW target embed_tokens (NO embed norm);  n = Standard(x, layers.0.input_layernorm)
//     per layer: kp = n @ attention_conv.kernel_projection^T; c = dyn_conv(n, kp, branch 0)
//                q / k / v = c @ W; q, k = RoPE(Standard_qk(., q_norm / k_norm)) at a + r; V raw
//                attention: row r sees context keys [max(df_lo, a + r - (W - 1)), a) + ALL block rows (non-causal,
//                           per-row SWA window = oracle `kp >= a || kp + W > a + r`) — mg_attn_decode with an
//                           all-ones block mask (NOT mg_df_attn_block, whose anchor window differs for r >= 1)
//                x' = x + dyn_conv(o, kp, branch 1) and n = Standard(x', post_attention_layernorm) from the
//                     UNROUNDED sum (mg_df_dyn_conv mode 1; y never aliases x or resid: ping-pong residual buffers)
//                MLP branch likewise with mlp_conv; the last layer's mode-1 norm is the drafter `norm` (= hidden)
//   candidates: logits = hidden[1:] @ target lm_head^T (raw); top-16 by raw value (ties -> lowest id);
//               cand = softcap(raw * output_multiplier) on the 16 values (mg_softcap); selector with softcap = 0:
//               pick_s = argmax_j cand_j + succ[id_j] . (pred[prev] * hproj_s)  (sequential, prev = previous pick)
// Every op encodes into the caller's open frame; the caller commits and reads the host-visible outputs.

#include "mg_config.hpp"
#include "mg_kv_state.hpp"
#include "mg_weights.hpp"
#include "kernels/mg_kernels.hpp"

#include "dynamo/metal_ctx.hpp"

#include <array>
#include <cstdint>
#include <memory>

namespace dynamo::muse_glimmer {

// NVFP4 linear y = x @ W^T: NAX bf16 GEMM (dequant-to-bfloat, any m) or rows-exact GEMV in <= 32-row chunks.
Status mg_linear(MgKernels& k, MetalCommandStream& s, bool nax, const BufferView& x, uint32_t rows, uint32_t x_stride,
                 const NvFp4Weight& w, const BufferView& y, uint32_t y_stride = 0, bool out_f32 = false);

// One slot's group of ingest rows: tap rows [row0, row0 + rows) at positions pos0 .. pos0 + rows - 1.
struct MgIngestGroup {
    MgSlotState* st   = nullptr;
    uint32_t     row0 = 0;
    uint32_t     rows = 0;
    uint32_t     pos0 = 0;
};

class MgDrafter final {
public:
    // `max_rows`: the most tap rows one ingest may carry (prompt pass grid / verify rows / decode batch).
    static Status create(MetalDevice& dev, MgKernels& kern, const MgConfig& tcfg, const MgWeights& tw,
                         std::unique_ptr<MgDraftWeights> dw, const MgDraftConfig& cfg, uint32_t max_rows,
                         std::unique_ptr<MgDrafter>* out);

    const MgDraftConfig&  config() const noexcept { return cfg_; }
    const MgDraftWeights& weights() const noexcept { return *dw_; }
    uint32_t              block() const noexcept { return cfg_.block_size; }
    uint32_t              k_rows() const noexcept { return cfg_.block_size - 1u; }

    // Ingest groups of tap rows (taps = BF16 [num_taps][tap_rows_stride][H]) into each group's drafter ring.
    // `nax` selects the NAX GEMM for the fc / k / v projections (groups' total rows >= 32). Updates df_lo / df_len.
    Status encode_ingest(MetalCommandStream& s, const BufferView& taps, uint32_t tap_rows_stride,
                         const MgIngestGroup* groups, uint32_t n_groups, bool nax, uint32_t io_slot = 0);

    // Block projections (q / k / v / o / gate / up / down / lm_head) on the NAX bf16 GEMM instead of the SIMT GEMV.
    // Drafter only: it changes proposals (acceptance), never what the target verifies.
    void set_nax_block(bool on) noexcept { nax_block_ = on; }
    bool nax_block() const noexcept { return nax_block_; }

    // Draft one block anchored at (anchor_tok, anchor_pos). Requires st.df_len == anchor_pos (context complete).
    // `collect` copies per-layer x / hidden / fc rows into the debug buffers.
    // `io_slot` (< kMaxSpecBatch) selects the host-written inputs and the outputs, so several slots' ingests + blocks
    // can share one command buffer. The GPU-only scratch is shared: the caller separates blocks with a barrier.
    Status encode_block(MetalCommandStream& s, MgSlotState& st, int32_t anchor_tok, uint32_t anchor_pos,
                        bool collect = false, uint32_t io_slot = 0);

    // Host-visible results of the last committed block (valid after the caller's wait).
    const int32_t* picks(uint32_t slot = 0) const noexcept {  // [k_rows]
        return static_cast<const int32_t*>(picks_.host_ptr) + size_t(slot) * k_rows();
    }
    const float* sel(uint32_t slot = 0) const noexcept {  // [k_rows, 16]
        return static_cast<const float*>(sel_.host_ptr) + size_t(slot) * k_rows() * kTopK;
    }
    const int32_t* cand_ids(uint32_t slot = 0) const noexcept {  // [k_rows, 16]
        return static_cast<const int32_t*>(top_ids_.host_ptr) + size_t(slot) * k_rows() * kTopK;
    }
    const float* cand_vals(uint32_t slot = 0) const noexcept {  // [k_rows, 16]
        return static_cast<const float*>(top_vals_.host_ptr) + size_t(slot) * k_rows() * kTopK;
    }
    // Runner-up (#2) selector candidate of draft row s (-1 if none), and the selector probabilities of pick / alt.
    int32_t alt(uint32_t s, uint32_t slot = 0) const noexcept;
    float   pick_prob(uint32_t s, uint32_t slot = 0) const noexcept;
    float   alt_prob(uint32_t s, uint32_t slot = 0) const noexcept;

    // Debug buffers (encode_block(collect = true) / last ingest).
    const uint16_t* debug_layer_x() const noexcept { return static_cast<const uint16_t*>(dbg_x_.host_ptr); }  // [L][B][H]
    const uint16_t* debug_hidden() const noexcept { return static_cast<const uint16_t*>(hidden_.host_ptr); }  // [B][H]
    const float*    debug_logits() const noexcept { return static_cast<const float*>(logits_.host_ptr); }    // [B-1][V]
    const uint16_t* debug_fc_out() const noexcept { return static_cast<const uint16_t*>(fcn_.host_ptr); }     // [rows][H]

private:
    MgDrafter() = default;
    Status alloc(MetalDevice& dev, uint32_t max_rows);

    MgKernels*                      k_ = nullptr;
    const MgWeights*                tw_ = nullptr;
    MgConfig                        tcfg_{};
    MgDraftConfig                   cfg_{};
    std::unique_ptr<MgDraftWeights> dw_;
    uint32_t                        max_rows_ = 0;
    bool                            nax_block_ = false;

    // y_i = x @ W_i^T over `rows` block rows (x dense [rows, W.k]); NAX when enabled and K allows it.
    Status block_linear(MetalCommandStream& s, const BufferView& x, uint32_t rows, const NvFp4Weight* mats,
                        const BufferView* ys, uint32_t n_mats, bool out_f32 = false);

    // ingest scratch
    MetalBuffer tapcat_, fco_, fcn_, ik_, iv_, ipos_;
    // block scratch
    MetalBuffer bids_, bpos_, bmask_, x_[2], n_, kpa_, kpm_, c_, q_, kk_, vv_, ao_, o_, mg_, mu_, act_, md_, hidden_;
    MetalBuffer logits_, top_ids_, top_vals_, hp_, picks_, sel_, inv_freq_, dbg_x_;
};

} // namespace dynamo::muse_glimmer

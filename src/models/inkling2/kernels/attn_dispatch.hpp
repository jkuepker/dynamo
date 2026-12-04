#pragma once

// src/models/inkling2/kernels/attn_dispatch.hpp — Internal Worker 3 Dispatcher & Shared Kernel ABI
//
// Exposes `dynamo::inkling2::AttnDispatcher` for composition inside the Inkling2 `KernelRegistry`.
// M1: moved verbatim into `namespace dynamo::inkling2` (pure move; no numeric/dispatch-order changes).

#include "inkling2_kernels.hpp"

#include "dynamo/kernels.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"

#include <cstdint>
#include <vector>

namespace dynamo::inkling2 {

namespace attn_abi {

// Exact 16-byte-aligned POD parameter blocks shared with shaders/*.metal.

struct alignas(16) ShortConvParams {
    uint32_t T;
    uint32_t C;
    uint32_t Hk;
    uint32_t K;
    uint32_t Rr;
    uint32_t pos0;
    uint32_t flags;     // bit0: write ring in-kernel, bit1: dyn conv, bit2: res first, bit3: res non-first, bit4: has_tree_conv
    float    cscale;    // 5^-0.5 static, 9^-0.5 dynamic
    uint32_t num_blocks;
    uint32_t row_offset;
    uint32_t pad[2];
    uint32_t tree_parent[4];
};
static_assert(sizeof(ShortConvParams) == 64);

struct alignas(16) AttnResParams {
    uint32_t T;
    uint32_t D;
    uint32_t N_blocks;
    uint32_t Q;
    uint32_t S;
    uint32_t Sd;
    uint32_t G;
    uint32_t flags;     // bit0: has_addend, bit1: has_norm, bit2: is_block_first, bit3: is_layer0,
                        // bit4: export_tap, bit5: write_pair, bit6: write_x_qkv, bit7: looped_pass,
                        // bit8: norm_Broadcast0, bit9: is_final_visit
    uint32_t q_down;    // QuantKind for ctrl_down
    uint32_t q_gain;    // QuantKind for ctrl_gain
    uint32_t q_forget;  // QuantKind for ctrl_forget
    uint32_t row_offset;
    uint32_t n_rows_chunk;
    uint32_t stream_idx;
    float    eps;
    float    src_eps;
};
static_assert(sizeof(AttnResParams) == 64);

struct alignas(16) VisitInProjParams {
    uint32_t T;
    uint32_t D;
    uint32_t N_blocks;
    uint32_t S;
    uint32_t flags;     // bit0: is_layer0, bit1: export_tap, bit2: is_full_layer, bit3: split_sensitive,
                        // bit4: write_x_qkv, bit5: group_sums, bit6: amax_4seg
    uint32_t n_q;
    uint32_t n_r;
    uint32_t n_gate;
    uint32_t n_sink;
    uint32_t n_k;
    uint32_t n_v;
    uint32_t n_kt;
    uint32_t n_vt;
    uint32_t quant_main; // QuantKind
    uint32_t quant_r;
    uint32_t quant_sink;
    uint32_t quant_taps;
    uint32_t g_main;
    uint32_t g_r;
    uint32_t g_sink;
    uint32_t g_taps;
    uint32_t gtot;
    float    outer_denom;
    float    eps;
    float    src_eps;
    uint32_t pad[3];
};
static_assert(sizeof(VisitInProjParams) == 112);

struct alignas(16) RouterNormParams {
    uint32_t T;
    uint32_t D;
    uint32_t E;
    uint32_t K_top;
    uint32_t N_blocks;
    uint32_t Rr;
    uint32_t pos0;
    uint32_t n_wo_tgs;
    uint32_t flags;     // bit0: fuse_gate, bit1: is_block_first, bit2: looped_pass, bit3: open_verify,
                        // bit4: write_ring_in_kernel, bit5: write_wo_raw, bit6: is_router_only
    uint32_t wo_quant;
    uint32_t ctrl_down_quant;
    uint32_t ctrl_gain_quant;
    uint32_t ctrl_forget_quant;
    uint32_t grid_y_w13;
    uint32_t grid_y_w2;
    uint32_t row_offset;
    float    route_scale;
    float    cscale;
    float    eps;
    float    src_eps;
    float    wo_outer_denom;
    uint32_t pad[3];
    uint32_t tree_parent[4];
};
static_assert(sizeof(RouterNormParams) == 112);

struct alignas(16) AttnDecodeParams {
    uint32_t R;
    uint32_t H;
    uint32_t Hk;
    uint32_t Dh;
    uint32_t d_rel;
    uint32_t E_rel;
    uint32_t window;
    uint32_t ring_cap;
    uint32_t page_tokens;
    uint32_t conv_rr;
    uint32_t pos0;
    uint32_t flags;     // bit0: is_full_visit, bit1: open_verify, bit2: exact_rows, bit3: has_tree_mask,
                        // bit4: kv_is_ring, bit5: conv_ring_stride_6656
    uint32_t kv_dtype;  // KVDtype
    uint32_t nq_stride;
    uint32_t pkv_stride;
    uint32_t num_splits;
    uint32_t max_vis;
    uint32_t tau_floor;
    float    qk_clip;
    float    rel_clip;
    float    eps;
    float    src_eps;
    float    scale;
    float    cscale;
    float    tau_alpha;
    uint32_t split_keys;
    uint32_t pad[2];
    uint32_t ancestor_mask[16];
    uint32_t pos_lane[16];
    uint32_t tree_parent[4];
};
static_assert(sizeof(AttnDecodeParams) == 256);

struct alignas(16) AttnPrefillParams {
    uint32_t T;
    uint32_t H;
    uint32_t Hk;
    uint32_t Dh;
    uint32_t d_rel;
    uint32_t E_rel;
    uint32_t window;
    uint32_t ring_cap;
    uint32_t page_tokens;
    uint32_t conv_rr;
    uint32_t pos0;
    uint32_t flags;     // bit0: is_full_visit, bit1: int8_qk, bit2: rel_on_the_fly, bit3: kv_is_ring,
                        // bit4: stage_kv
    uint32_t kv_dtype;  // KVDtype
    uint32_t n_kv_stage;
    uint32_t kbase;
    uint32_t lo_vis;
    uint32_t num_kt;
    uint32_t tau_floor;
    float    qk_clip;
    float    rel_clip;
    float    eps;
    float    src_eps;
    float    scale;
    float    cscale;
    float    tau_alpha;
    uint32_t nq_stride;
    uint32_t pkv_stride;
    uint32_t n_red_splits;
};
static_assert(sizeof(AttnPrefillParams) == 112);

struct alignas(16) ConvNextParams {
    ShortConvParams cp;
    AttnResParams   ap;
};
static_assert(sizeof(ConvNextParams) == 128);

static constexpr uint32_t kMaxTreeCompactBatch = 64u;

struct alignas(16) TreeCompactVisitGpu {
    uint64_t kv_cache_k;
    uint64_t kv_cache_v;
    uint64_t kv_scales_k;
    uint64_t kv_scales_v;
    uint64_t kv_hot_bf16;
    uint64_t page_table;
    uint64_t conv_ring_k;
    uint64_t conv_ring_v;
    uint64_t conv_ring_attn;
    uint64_t conv_ring_mlp;
    uint32_t flags;        // bit0: is_full_visit, bit1: has_hot_bf16, bit2: has_kv,
                           // bit3: has_conv_k, bit4: has_conv_v, bit5: has_conv_attn, bit6: has_conv_mlp
    uint32_t conv_rr_kv;
    uint32_t conv_rr_attn;
    uint32_t conv_rr_mlp;
};
static_assert(sizeof(TreeCompactVisitGpu) == 96);

struct alignas(16) TreeCompactParams {
    uint32_t num_visits;
    uint32_t pos0;
    uint32_t ring_cap;
    uint32_t page_tokens;
    uint32_t kv_dtype;
    uint32_t i0;
    uint32_t win_len;
    uint32_t pad0;
    uint32_t win_lanes[16];
    TreeCompactVisitGpu visits[kMaxTreeCompactBatch];
};
static_assert(sizeof(TreeCompactParams) == 96 + 96 * kMaxTreeCompactBatch);

// Shared union table layout locked across Workers 2, 3, and 4 (#41-#44).
struct alignas(16) UnionTableHeader {
    uint32_t u_count;
    uint32_t num_rows;
    uint32_t pad[2];
};
static_assert(sizeof(UnionTableHeader) == 16);

struct alignas(4) UnionEntry {
    uint32_t expert_id;
    uint32_t row_mask;
    uint8_t  slot_for_row[16];
};
static_assert(sizeof(UnionEntry) == 24);

// Exact GPU stream descriptor layouts for 1-dispatch batched decode/verify attention:
// - `BatchAttnStreamDesc` (64 B): BF16 KV (`ink_attn_decode_{m1,mr2,mr3,mr4,mr6}_g3_batch`)
// - `BatchAttnWhtStreamDesc` (96 B): Quantized KV (`ink_attn_decode_{m1,mr2,mr3,mr4,mr6}_wht_g3_batch`)
struct alignas(16) BatchAttnStreamDesc {
    uint64_t conv_ring_k; // 0
    uint64_t conv_ring_v; // 8
    uint64_t kv_cache_k;  // 16
    uint64_t kv_cache_v;  // 24
    uint64_t page_table;  // 32
    uint32_t pos0;        // 40
    uint32_t row_off;     // 44
    uint32_t rcnt;        // 48
    uint32_t pad[3];      // 52..63
};
static_assert(sizeof(BatchAttnStreamDesc) == 64);

struct alignas(16) BatchAttnWhtStreamDesc {
    uint64_t conv_ring_k; // 0
    uint64_t conv_ring_v; // 8
    uint64_t kv_cache_k;  // 16
    uint64_t kv_cache_v;  // 24
    uint64_t kv_scales_k; // 32
    uint64_t kv_scales_v; // 40
    uint64_t kv_hot_bf16; // 48
    uint64_t page_table;  // 56
    uint32_t pos0;        // 64
    uint32_t row_off;     // 68
    uint32_t rcnt;        // 72
    uint32_t pad[5];      // 76..95
};
static_assert(sizeof(BatchAttnWhtStreamDesc) == 96);

// v0.12.0 Packed Multi-Stream Prefill Attention GPU stream descriptor (128 B, 16-byte aligned).
struct alignas(16) BatchPrefillStreamDesc {
    uint64_t conv_ring_k; // 0
    uint64_t conv_ring_v; // 8
    uint64_t kv_cache_k;  // 16
    uint64_t kv_cache_v;  // 24
    uint64_t kv_scales_k; // 32
    uint64_t kv_scales_v; // 40
    uint64_t kv_hot_bf16; // 48
    uint64_t page_table;  // 56
    uint32_t pos0;        // 64
    uint32_t row_off;     // 68
    uint32_t num_tokens;  // 72
    uint32_t t_pad;       // 76: (num_tokens + 31) & ~31
    uint32_t q_off_tok;   // 80: cumulative token offset into packed q_proc/r_proc
    uint32_t kv_off_tok;  // 84: cumulative token offset into packed k_proc/v_proc
    uint32_t n_kv_stage;  // 88: (pos0 - kbase) + t_pad
    uint32_t kbase;       // 92: lo_vis & ~31
    uint32_t lo_vis;      // 96
    uint32_t flags;       // 100: bit0=fuse_kv_pro (pos0==0), bit1=has_hot_bf16
    uint32_t pad[6];      // 104..127
};
static_assert(sizeof(BatchPrefillStreamDesc) == 128);

} // namespace attn_abi

struct BatchPrefillStreamInput {
    BufferView conv_ring_k;
    BufferView conv_ring_v;
    BufferView kv_cache_k;
    BufferView kv_cache_v;
    BufferView kv_scales_k;
    BufferView kv_scales_v;
    BufferView kv_hot_bf16;
    BufferView page_table;
    uint32_t   pos0       = 0;
    uint32_t   row_off    = 0;
    uint32_t   num_tokens = 0;
};

struct BatchAttnPrefillDispatch {
    BufferView q_raw, r_raw, gate, sink, k_raw, v_raw;
    BufferView k_taps, v_taps;           // Full visits only
    BufferView q_l2_scale, rel_l2_scale; // [24,128], [24,16] BF16
    BufferView rel_proj_t;               // [1024, 16] BF16
    BufferView k_sconv_w, v_sconv_w;     // [4, 1024] BF16
    BufferView out_gated;                // [total_rows, 3072] BF16
    BufferView scratch;                  // Optional caller workspace (falls back to internal ring)
    const BatchPrefillStreamInput* streams = nullptr;
    uint32_t   num_streams    = 0;
    uint32_t   visit_idx      = 0;
    uint32_t   ring_capacity  = kSlidingWindow + kRingMargin; // 1040
    uint32_t   page_tokens    = kDefaultGlobalPageTokens;     // 256
    KVDtype    kv_dtype       = KVDtype::BF16;
    bool       is_full_visit  = false;
    bool       int8_qk        = false;
    bool       rel_on_the_fly = true;
};

struct BatchAttnDecodeDispatch {
    BufferView q_raw, r_raw, gate, sink, k_raw, v_raw;
    BufferView k_taps, v_taps;           // Full visits only
    BufferView q_l2_scale, rel_l2_scale; // [24,128], [24,16] BF16
    BufferView rel_proj_t;               // [1024, 16] BF16
    BufferView k_sconv_w, v_sconv_w;     // [4, 1024] BF16
    BufferView stream_descs;             // BatchAttnStreamDesc[B] (BF16) or BatchAttnWhtStreamDesc[B] (quantized)
    BufferView out_gated;                // [total_rows, 3072] BF16
    uint32_t   num_streams   = 1;        // B in 1..16
    uint32_t   max_rcnt      = 1;        // max(rcnt[b]) in 1..6 (selects m1/mr2/mr3/mr4/mr6)
    uint32_t   ring_capacity = kSlidingWindow + kRingMargin; // 1040
    uint32_t   page_tokens   = kDefaultGlobalPageTokens;     // 256
    KVDtype    kv_dtype      = KVDtype::BF16;
    bool       is_full_visit = false;
    bool       open_verify   = false;
    bool       has_hot_bf16  = false;    // Enables hot-64 + [0..4) BF16 slab (`flags & 64u`) when kv_dtype != BF16
};

struct TreeCompactVisit {
    BufferView kv_cache_k, kv_cache_v;
    BufferView kv_scales_k, kv_scales_v;
    BufferView kv_hot_bf16, page_table;
    BufferView conv_ring_k, conv_ring_v;
    BufferView conv_ring_attn, conv_ring_mlp;
    uint32_t   visit_idx     = 0;
    bool       is_full_visit = false;
};

struct TreeCommitCompactDispatch {
    const TreeCompactVisit* visits        = nullptr; // 48 visits (or >=1 in tests)
    uint32_t                num_visits    = 0;
    uint32_t                pos0          = 0;
    uint32_t                ring_capacity = kSlidingWindow + kRingMargin; // 1040
    uint32_t                page_tokens   = kDefaultGlobalPageTokens;    // 256
    KVDtype                 kv_dtype      = KVDtype::BF16;
    uint32_t                win_lanes[16] = {}; // strictly increasing, win_lanes[0] == 0
    uint32_t                win_len       = 0;  // L in [1..R]
    uint32_t                num_cand_rows = 0;  // R
};

class AttnDispatcher {
public:
    Status init(MetalDevice& device);

    // Phase 10 zero-frozen-edit tree topology & winning-path compaction ABI (R=2..16):
    void set_tree_topology(const int8_t parent[16],
                           const uint32_t pos_lane[16],
                           const uint32_t ancestor_mask[16],
                           uint32_t R);
    void clear_tree_topology();
    void encode_tree_commit_compact(MetalCommandStream& s, const TreeCommitCompactDispatch& p);

    void encode_visit_prep_inproj(MetalCommandStream& s, const VisitPrepInProjDispatch& p);
    void encode_attn_decode_fused(MetalCommandStream& s, const AttnDecodeFusedDispatch& p);
    void encode_attn_decode_batch(MetalCommandStream& s, const BatchAttnDecodeDispatch& p);
    bool supports_batch_attn_decode(KVDtype kv_dtype, uint32_t max_rcnt) const noexcept;
    void encode_attn_prefill_nax(MetalCommandStream& s, const AttnPrefillNaxDispatch& p);
    bool supports_batch_attn_prefill(const BatchAttnPrefillDispatch& p) const noexcept;
    void encode_attn_prefill_nax_batch(MetalCommandStream& s, const BatchAttnPrefillDispatch& p);
    void encode_wo_postnorm_route(MetalCommandStream& s, const WoPostNormRouteDispatch& p);
    void encode_loop_msg_pre(MetalCommandStream& s, const LoopMsgPreDispatch& p);
    void encode_mix_route_fused(MetalCommandStream& s, const MixRouteFusedDispatch& p);
    void encode_conv_next_mix_fused(MetalCommandStream& s, const ConvNextMixFusedDispatch& p);

    // Exposes pre-allocated dummy/scratch views for testing and diagnostics.
    BufferView dummy_view() const noexcept { return dummy_buf_.view(); }

    // v0.6.0 optimization toggle (default true; allows exact within-process paired ABBA tests vs v0.5.0).
    void set_v060_opt_enabled(bool en) noexcept { v060_opt_ = en; }
    bool v060_opt_enabled() const noexcept { return v060_opt_; }

    // v0.7.0 prefill optimization toggles (default enabled; allows exact within-process paired ABBA vs v0.6.0).
    void set_v070_prefill_opt_enabled(bool en) noexcept { v070_prefill_opt_ = en; }
    bool v070_prefill_opt_enabled() const noexcept { return v070_prefill_opt_; }
    void set_v070_swa_mode(int m) noexcept { v070_swa_mode_ = m; }
    void set_v070_int8_mode(int m) noexcept { v070_int8_mode_ = m; }

    // v0.8.0 prefill loop / convmix / visit-prep + R=1..8 loop optimization toggles (default enabled; allows paired ABBA vs v0.7.0).
    void set_v080_prefill_loop_opt_enabled(bool en) noexcept { v080_prefill_loop_opt_ = en; }
    bool v080_prefill_loop_opt_enabled() const noexcept { return v080_prefill_loop_opt_; }
    void set_v080_r8_loop_opt_enabled(bool en) noexcept { v080_r8_loop_opt_ = en; }
    bool v080_r8_loop_opt_enabled() const noexcept { return v080_r8_loop_opt_; }
    void set_v080_wht_batch_opt_enabled(bool en) noexcept { v080_wht_batch_opt_ = en; }
    bool v080_wht_batch_opt_enabled() const noexcept { return v080_wht_batch_opt_; }
    void set_v080_loop_msg_cfg(uint32_t gx, uint32_t rows_tg) noexcept {
        v080_loop_msg_gx_ = gx;
        v080_loop_msg_rows_ = rows_tg;
    }
    void set_v080_chunk_cfg(uint32_t s3_sd1, uint32_t s3_sd3, uint32_t s1, bool chunk_pre, bool fuse_norm_route) noexcept {
        v080_chunk_s3_sd1_ = s3_sd1;
        v080_chunk_s3_sd3_ = s3_sd3;
        v080_chunk_s1_ = s1;
        v080_chunk_pre_ = chunk_pre;
        v080_fuse_norm_route_ = fuse_norm_route;
    }
    void set_v090_prefill_opt_enabled(bool en) noexcept { v090_prefill_opt_ = en; }
    bool v090_prefill_opt_enabled() const noexcept { return v090_prefill_opt_; }
    void set_v090_prefill_cfg(int down_mode) noexcept {
        v090_down_mode_ = down_mode;
    }
    void set_v090_r4_loop_opt_enabled(bool en) noexcept { v090_r4_loop_opt_ = en; }
    bool v090_r4_loop_opt_enabled() const noexcept { return v090_r4_loop_opt_; }
    void set_v090_attn_opt_enabled(bool en) noexcept { v090_attn_opt_ = en; }
    bool v090_attn_opt_enabled() const noexcept { return v090_attn_opt_; }
    void set_v010_wht_nax_opt_enabled(bool en) noexcept { v010_wht_nax_opt_ = en; }
    bool v010_wht_nax_opt_enabled() const noexcept { return v010_wht_nax_opt_; }
    void set_v010_bf16_nax_opt_enabled(bool en) noexcept { v010_bf16_nax_opt_ = en; }
    bool v010_bf16_nax_opt_enabled() const noexcept { return v010_bf16_nax_opt_; }
    void set_v010_bf16_batch_opt_enabled(bool en) noexcept { v010_bf16_batch_opt_ = en; }
    bool v010_bf16_batch_opt_enabled() const noexcept { return v010_bf16_batch_opt_; }
    void set_v010_prefill_opt_enabled(bool en) noexcept { v010_prefill_opt_ = en; }
    bool v010_prefill_opt_enabled() const noexcept { return v010_prefill_opt_; }

    // v0.11.0 optimization toggles (default enabled; paired ABBA vs v0.10.0 + env rollback).
    void set_v011_bf16_swa_nax_opt_enabled(bool en) noexcept { v011_bf16_swa_nax_opt_ = en; }
    bool v011_bf16_swa_nax_opt_enabled() const noexcept { return v011_bf16_swa_nax_opt_; }
    void set_v011_bf16_nax_thresholds(uint32_t swa_min_pos, uint32_t full_w8_min_pos, uint32_t full_w4_min_pos) noexcept {
        v011_bf16_swa_min_pos_     = swa_min_pos;
        v011_bf16_full_w8_min_pos_ = full_w8_min_pos;
        v011_bf16_full_w4_min_pos_ = full_w4_min_pos;
    }
    void set_v011_batch_splitk_opt_enabled(bool en) noexcept { v011_batch_splitk_opt_ = en; }
    bool v011_batch_splitk_opt_enabled() const noexcept { return v011_batch_splitk_opt_; }
    void set_v011_batch_splitk_cfg(uint32_t swa_splits, uint32_t full_splits, uint32_t min_tiles32) noexcept {
        v011_batch_swa_splits_  = swa_splits;
        v011_batch_full_splits_ = full_splits;
        v011_batch_min_tiles32_ = min_tiles32;
    }
    void set_v011_wht_nax_opt_enabled(bool en) noexcept { v011_wht_nax_opt_ = en; }
    bool v011_wht_nax_opt_enabled() const noexcept { return v011_wht_nax_opt_; }
    void set_v011_wht_nax_modes(uint32_t swa_mode, uint32_t full_mode) noexcept {
        v011_wht_swa_mode_  = swa_mode;
        v011_wht_full_mode_ = full_mode;
    }
    void set_v011_prefill_opt_enabled(bool en) noexcept { v011_prefill_opt_ = en; }
    bool v011_prefill_opt_enabled() const noexcept { return v011_prefill_opt_; }

    // v0.12.0 optimization toggles (default enabled; paired ABBA vs v0.11.0 + env rollback).
    void set_v012_batch_attn_opt_enabled(bool en) noexcept { v012_batch_attn_opt_ = en; }
    bool v012_batch_attn_opt_enabled() const noexcept { return v012_batch_attn_opt_; }
    void set_v012_batch_cfg(uint32_t bf16_mode, uint32_t wht_mode) noexcept {
        v012_batch_bf16_mode_ = bf16_mode;
        v012_batch_wht_mode_  = wht_mode;
    }
    void set_v012_packed_prefill_opt_enabled(bool en) noexcept { v012_packed_prefill_opt_ = en; }
    bool v012_packed_prefill_opt_enabled() const noexcept { return v012_packed_prefill_opt_; }
    void set_v012_wht_single_opt_enabled(bool en) noexcept { v012_wht_single_opt_ = en; }
    bool v012_wht_single_opt_enabled() const noexcept { return v012_wht_single_opt_; }
    void set_v012_prefill_chunk_opt_enabled(bool en) noexcept { v012_prefill_chunk_opt_ = en; }
    bool v012_prefill_chunk_opt_enabled() const noexcept { return v012_prefill_chunk_opt_; }
    void set_v012_r8_loop_opt_enabled(bool en) noexcept { v012_r8_loop_opt_ = en; }
    bool v012_r8_loop_opt_enabled() const noexcept { return v012_r8_loop_opt_; }

    // v0.13.0 optimization toggles (default enabled; paired ABBA vs v0.12.0 + env rollback).
    void set_v013_batch_attn_opt_enabled(bool en) noexcept { v013_batch_attn_opt_ = en; }
    bool v013_batch_attn_opt_enabled() const noexcept { return v013_batch_attn_opt_; }
    void set_v013_wht_opt_enabled(bool en) noexcept { v013_wht_opt_ = en; }
    bool v013_wht_opt_enabled() const noexcept { return v013_wht_opt_; }
    void set_v013_prefill_attn_opt_enabled(bool en) noexcept { v013_prefill_attn_opt_ = en; }
    bool v013_prefill_attn_opt_enabled() const noexcept { return v013_prefill_attn_opt_; }
    void set_v013_batch_bf16_cfg(uint32_t variant, uint32_t swa_splits = 0u, uint32_t full_splits = 0u) noexcept {
        v013_bf16_variant_     = variant;
        v013_batch_swa_splits_ = swa_splits;
        v013_batch_full_splits_= full_splits;
    }
    void set_v013_batch_wht_cfg(uint32_t variant, uint32_t swa_splits = 0u, uint32_t full_splits = 0u) noexcept {
        v013_wht_variant_    = variant;
        v013_wht_swa_splits_ = swa_splits;
        v013_wht_full_splits_= full_splits;
    }

    // v0.14.0 optimization toggles (default enabled; paired ABBA vs v0.13.0 + env rollback).
    void set_v014_loop_collapse_opt_enabled(bool en) noexcept { v014_loop_collapse_opt_ = en; }
    bool v014_loop_collapse_opt_enabled() const noexcept { return v014_loop_collapse_opt_; }
    void set_v014_wht_opt_enabled(bool en) noexcept { v014_wht_opt_ = en; }
    bool v014_wht_opt_enabled() const noexcept { return v014_wht_opt_; }
    void set_v014_prefill_opt_enabled(bool en) noexcept { v014_prefill_opt_ = en; }
    bool v014_prefill_opt_enabled() const noexcept { return v014_prefill_opt_; }

    // v0.15.0 optimization toggles (default enabled; paired ABBA vs v0.14.0 + env rollback).
    void set_v015_loop_collapse_opt_enabled(bool en) noexcept { v015_loop_collapse_opt_ = en; }
    bool v015_loop_collapse_opt_enabled() const noexcept { return v015_loop_collapse_opt_; }
    void set_v015_attn_batch_opt_enabled(bool en) noexcept { v015_attn_batch_opt_ = en; }
    bool v015_attn_batch_opt_enabled() const noexcept { return v015_attn_batch_opt_; }
    void set_v015_wht_opt_enabled(bool en) noexcept { v015_wht_opt_ = en; }
    bool v015_wht_opt_enabled() const noexcept { return v015_wht_opt_; }
    void set_v015_prefill_opt_enabled(bool en) noexcept { v015_prefill_opt_ = en; }
    bool v015_prefill_opt_enabled() const noexcept { return v015_prefill_opt_; }

    // v0.16.0 optimization toggles (default enabled; paired ABBA vs v0.15.0 + env rollback).
    void set_v016_loop_collapse_opt_enabled(bool en) noexcept { v016_loop_collapse_opt_ = en; }
    bool v016_loop_collapse_opt_enabled() const noexcept { return v016_loop_collapse_opt_; }
    void set_v016_attn_batch_opt_enabled(bool en) noexcept { v016_attn_batch_opt_ = en; }
    bool v016_attn_batch_opt_enabled() const noexcept { return v016_attn_batch_opt_; }
    void set_v016_wht_opt_enabled(bool en) noexcept { v016_wht_opt_ = en; }
    bool v016_wht_opt_enabled() const noexcept { return v016_wht_opt_; }
    void set_v016_prefill_opt_enabled(bool en) noexcept { v016_prefill_opt_ = en; }
    bool v016_prefill_opt_enabled() const noexcept { return v016_prefill_opt_; }

    // v0.17.0 optimization toggles (default enabled; paired ABBA vs v0.16.0 + env rollback).
    void set_v017_wht32k_opt_enabled(bool en) noexcept { v017_wht32k_opt_ = en; }
    bool v017_wht32k_opt_enabled() const noexcept { return v017_wht32k_opt_; }
    void set_v017_attn_batch_opt_enabled(bool en) noexcept { v017_attn_batch_opt_ = en; }
    bool v017_attn_batch_opt_enabled() const noexcept { return v017_attn_batch_opt_; }
    void set_v017_loop_collapse_opt_enabled(bool en) noexcept { v017_loop_collapse_opt_ = en; }
    bool v017_loop_collapse_opt_enabled() const noexcept { return v017_loop_collapse_opt_; }
    void set_v017_prefill_opt_enabled(bool en) noexcept { v017_prefill_opt_ = en; }
    bool v017_prefill_opt_enabled() const noexcept { return v017_prefill_opt_; }
    void set_v018_prefill_opt_enabled(bool en) noexcept { v018_prefill_opt_ = en; }
    bool v018_prefill_opt_enabled() const noexcept { return v018_prefill_opt_; }

private:
    BufferView safe_view(const BufferView& v) const noexcept {
        return v.valid() ? v : dummy_buf_.view();
    }
    BufferView scratch_slice(uint64_t offset, uint64_t size) const noexcept {
        return scratch_buf_.view().slice(offset, size);
    }
    void ensure_scratch(uint64_t need_bytes);
    uint32_t next_ring_slot() noexcept { return (ring_cursor_++) & 63u; }
    uint32_t next_ring_slot(MetalCommandStream& s) {
        if (ring_unbarriered_ >= 64u) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            ring_unbarriered_ = 0;
            scratch_aliased_ = false;
        }
        ++ring_unbarriered_;
        return (ring_cursor_++) & 63u;
    }
    uint64_t alloc_ws_base(MetalCommandStream& s, uint64_t need_bytes, uint32_t slot);
    BufferView alloc_split_kv_ring(MetalCommandStream& s, uint64_t need_bytes);
    BufferView ctr_slot_view(uint32_t slot, uint64_t sub_off, uint64_t size) const noexcept {
        return attn_ctr_buf_.view(uint64_t(slot) * 4096ull + sub_off, size);
    }
    BufferView route_logits_slot_view(uint32_t slot) const noexcept {
        return route_logits_buf_.view(uint64_t(slot) * (16ull * 128ull * sizeof(float)),
                                      16ull * 128ull * sizeof(float));
    }

    MetalDevice* device_ = nullptr;
    uint32_t     ring_cursor_ = 0;
    uint32_t     ring_unbarriered_ = 0;
    bool         scratch_aliased_ = false;
    uint32_t     split_kv_cursor_ = 0;
    uint32_t     split_kv_unbarriered_ = 0;
    uint32_t     split_kv_num_slots_ = 0;
    uint64_t     split_kv_slot_bytes_ = 0;
    MetalBuffer  dummy_buf_;
    MetalBuffer  ctr_buf_;
    MetalBuffer  attn_ctr_buf_;     // [64 slots, 4096 B] self-resetting atomic counters
    MetalBuffer  route_logits_buf_; // [64 slots, 16, 128] f32 router logits for ink_route_par
    MetalBuffer  split_kv_buf_;     // Lazy multi-slot ring for 32K-64K split_ml/split_acc (zero scratch_buf_ aliasing!)
    MetalBuffer  batch_pf_meta_buf_; // [512 slots, 24 KiB] GPU descriptors + q_tile_map for packed multi-stream prefill
    uint32_t     batch_pf_meta_cursor_ = 0;
    static uint64_t loop_par_need(uint32_t S, uint32_t R);
    static uint64_t loop_nax_need(uint32_t S, uint32_t T);
    bool loop_par_ok(uint32_t S, uint32_t R, const QuantWeightView* down, const QuantWeightView* gain,
                     const QuantWeightView* forget) const;
    bool loop_nax_ok(uint32_t S, uint32_t T, bool exact_rows, const QuantWeightView* down,
                     const QuantWeightView* gain, const QuantWeightView* forget) const;
    void encode_loop_gf_only(MetalCommandStream& s, uint64_t& off, uint32_t slot, uint32_t S, uint32_t Sd, uint32_t R,
                             const BufferView& dest_f32, const BufferView& msgs, const BufferView& h_buf,
                             const QuantWeightView* gain, const QuantWeightView* forget,
                             const BufferView* norm_w, const BufferView* out_x,
                             bool skip_norm_tail = false,
                             BufferView* out_y_view = nullptr,
                             BufferView* out_ss_view = nullptr);
    void encode_loop_blend_par(MetalCommandStream& s, uint64_t& off, uint32_t slot, uint32_t S, uint32_t Sd, uint32_t R,
                               const BufferView& dest_f32, const BufferView& msgs,
                               const QuantWeightView* down, const QuantWeightView* gain,
                               const QuantWeightView* forget, const BufferView* norm_w, const BufferView* out_x);
    void encode_loop_blend_nax(MetalCommandStream& s, uint64_t& off, uint32_t S, uint32_t Sd, uint32_t T,
                               const BufferView& dest_f32, const BufferView& msgs,
                               const QuantWeightView* down, const QuantWeightView* gain,
                               const QuantWeightView* forget, const BufferView* norm_w, const BufferView* out_x,
                               bool pair_already_built = false, const BufferView& pre_pair_buf = BufferView{});
    void encode_loop_blend_nax_direct(MetalCommandStream& s, uint64_t& off, uint32_t S, uint32_t Sd, uint32_t T,
                                      const BufferView& dest_f32, const BufferView& msgs, const BufferView& wd_buf,
                                      const QuantWeightView* down, const QuantWeightView* gain,
                                      const QuantWeightView* forget, const BufferView* norm_w,
                                      const BufferView* out_x,
                                      bool route_after = false,
                                      const attn_abi::RouterNormParams* rp_rt_base = nullptr,
                                      const BufferView& router_w = BufferView{},
                                      const BufferView& router_bias = BufferView{},
                                      const BufferView& out_ids = BufferView{},
                                      const BufferView& out_wts = BufferView{});
    void encode_ctrl_down_dequant(MetalCommandStream& s, uint32_t S, const QuantWeightView* down,
                                  const BufferView& w_l_half, const BufferView& w_r_bf);
    void encode_loop_blend_nax_v4_chunk(MetalCommandStream& s,
                                        uint32_t S, uint32_t Sd, uint32_t r0, uint32_t bt, uint32_t T_tot,
                                        bool dest_local,
                                        const BufferView& dest_uh, const BufferView& inv_wd, const BufferView& msgs,
                                        const BufferView& w_l_half, const BufferView& w_r_bf,
                                        const BufferView& h_buf, const BufferView& y_scale_buf,
                                        const BufferView& y_half_buf, const BufferView& ss_part_buf,
                                        const QuantWeightView* down, const QuantWeightView* gain,
                                        const QuantWeightView* forget, const BufferView* norm_w,
                                        const BufferView* out_x,
                                        bool route_after = false,
                                        const attn_abi::RouterNormParams* rp_rt_base = nullptr,
                                        const BufferView& router_w = BufferView{},
                                        const BufferView& router_bias = BufferView{},
                                        const BufferView& out_ids = BufferView{},
                                        const BufferView& out_wts = BufferView{});
    uint64_t loop_nax_v4_ws_need(uint32_t S, uint32_t Sd, uint32_t T, uint32_t bt, bool chunk_pre) const noexcept;
    void encode_route_par(MetalCommandStream& s, uint32_t slot, const attn_abi::RouterNormParams& rp, uint32_t rows,
                          const BufferView& mlp_in, const BufferView& router_w, const BufferView& router_bias,
                          const BufferView& ids, const BufferView& wts, const BufferView& union_table,
                          const BufferView& indirect_grid, bool build_union);
    MetalBuffer  scratch_buf_;
    std::vector<MetalBuffer> retired_scratch_;
    std::vector<MetalBuffer> retired_split_kv_;

    // short_conv.metal
    MetalPipeline pso_sconv_static_;
    MetalPipeline pso_sconv_dyn_;
    MetalPipeline pso_sconv_ring_write_;
    MetalPipeline pso_sconv_ring_write_vec_;

    // attnres_blend.metal
    MetalPipeline pso_attnres_mix_;
    MetalPipeline pso_visit_prep_norm_;
    MetalPipeline pso_loop_msg_pre_;
    MetalPipeline pso_loop_msg_pre_vec_;
    MetalPipeline pso_loop_msg_pre_fast_;
    MetalPipeline pso_loop_blend_pair_;
    MetalPipeline pso_loop_blend_down_;
    MetalPipeline pso_loop_blend_gate_norm_;
    MetalPipeline pso_loop_blend_gf_nax_;
    MetalPipeline pso_loop_blend_yn_;
    MetalPipeline pso_loop_prep_down_fused_;
    MetalPipeline pso_loop_prep_all_m1_;
    MetalPipeline pso_loop_attnres_pair_;
    MetalPipeline pso_loop_attnres_pair_vec_;
    MetalPipeline pso_loop_down_par_;
    MetalPipeline pso_loop_gf_par_;
    MetalPipeline pso_loop_gf_par_l2_;
    MetalPipeline pso_loop_norm_from_y_ss_;
    MetalPipeline pso_loop_down_nax_;
    MetalPipeline pso_loop_down_nax_bm16_;
    MetalPipeline pso_loop_down_nax_direct_;
    MetalPipeline pso_loop_down_nax_direct_bm16_;
    MetalPipeline pso_loop_gf_y_nax_;
    MetalPipeline pso_loop_gf_y_nax_bm16_;
    MetalPipeline pso_loop_gf_y_nax_v3_;
    MetalPipeline pso_loop_norm_y_;
    MetalPipeline pso_loop_norm_y_vec_;
    MetalPipeline pso_visit_prep_inproj_fused_;
    MetalPipeline pso_visit_prep_inproj_split_fused_;
    MetalPipeline pso_visit_inproj_m1_[4];
    MetalPipeline pso_visit_inproj_split_m1_[4];
    MetalPipeline pso_visit_inproj_m2_[4];
    MetalPipeline pso_visit_inproj_split_m2_[4];
    MetalPipeline pso_in_proj_simt_;
    MetalPipeline pso_in_proj_split_simt_;
    MetalPipeline pso_in_proj_m1_[4];
    MetalPipeline pso_in_proj_m4_[4];
    MetalPipeline pso_in_proj_m8_[4];
    MetalPipeline pso_in_proj_m8_v12_[4];
    MetalPipeline pso_in_proj_split_m1_[4];
    MetalPipeline pso_in_proj_split_m4_[4];
    MetalPipeline pso_in_proj_split_m8_[4];
    MetalPipeline pso_in_proj_split_m8_v12_[4];
    // v0.14.0 Target 1: Loop-collapse & K-tiled TG-SRAM InProj/Loop kernels (strict 0-bit-diff)
    MetalPipeline pso_loop_prep_down_v14_bf16_;
    MetalPipeline pso_loop_gf_v14_bf16_;
    MetalPipeline pso_loop_gf_v14_gen_;
    MetalPipeline pso_in_proj_split_v14_nvfp4_m4_h4_;
    MetalPipeline pso_in_proj_split_v14_m8_[4];
    // v0.15.0 Target 1 proven winners: float4-hoisted NVFP4 `InProjSplit` (`m2_h4` + `w8_m8`, 0-bit-diff!)
    MetalPipeline pso_in_proj_split_v15_nvfp4_m2_h4_;
    MetalPipeline pso_in_proj_split_v15_nvfp4_w8_m8_;
    // v0.16.0 Target 1 proven winners: Unified K-tiled from_y (`P12` R=5..16 98d->74d!) & P12/FP8 R_WARP=2 LoopPrepDown
    MetalPipeline pso_in_proj_unified_v16_m8_[4]; // 0=bf16, 1=p12, 2=fp8, 3=nvfp4
    MetalPipeline pso_loop_prep_down_v16_p12_r2_;
    MetalPipeline pso_loop_prep_down_v16_fp8_r2_;
    MetalPipeline pso_cast_bf16_to_half_guarded_;
    MetalPipeline pso_in_proj_nax_;
    MetalPipeline pso_in_proj_nax_bm16_;
    MetalPipeline pso_in_proj_split_nax_;
    MetalPipeline pso_in_proj_split_nax_half_;
    MetalPipeline pso_in_proj_split_nax_half_bm16_;
    MetalPipeline pso_conv_next_mix_fused_;
    MetalPipeline pso_conv_next_mix_vec_;

    // router_norm.metal
    MetalPipeline pso_wo_postnorm_route_fused_;
    MetalPipeline pso_wo_postnorm_m1_[4];
    MetalPipeline pso_wo_postnorm_m1_gated_;
    MetalPipeline pso_wo_postnorm_m4_[4];
    MetalPipeline pso_wo_postnorm_m8_[4];
    MetalPipeline pso_wo_postnorm_m4_nogate_[4];
    MetalPipeline pso_wo_postnorm_m8_nogate_[4];
    MetalPipeline pso_wo_route_base_m1_[4];
    MetalPipeline pso_wo_route_base_m4_[4];
    MetalPipeline pso_wo_route_base_m8_[4];
    MetalPipeline pso_wo_loop_down_m1_[4];
    MetalPipeline pso_wo_loop_down_m4_[4];
    MetalPipeline pso_wo_loop_down_m8_[4];
    MetalPipeline pso_wo_loop_all_m1_[4];
    MetalPipeline pso_loop_gf_norm_route_;
    MetalPipeline pso_mlp_norm_route_m1_;
    MetalPipeline pso_norm_route_from_y_m1_;
    MetalPipeline pso_norm_route_from_y_mr_;
    MetalPipeline pso_norm_route_from_h_m1_;
    MetalPipeline pso_mlp_loop_norm_route_m1_;
    MetalPipeline pso_mlp_attnres_norm_par_;
    MetalPipeline pso_wo_sconv_;
    MetalPipeline pso_wo_cast_half_guarded_;
    MetalPipeline pso_wo_nax_half_bm64_;
    MetalPipeline pso_wo_nax_half_bm16_;
    MetalPipeline pso_mix_route_part_;
    MetalPipeline pso_mix_route_part_vec_;
    MetalPipeline pso_route_f32_;
    MetalPipeline pso_route_union_from_ids_;
    MetalPipeline pso_route_nax_logits_;
    MetalPipeline pso_route_nax_logits_bm16_;
    MetalPipeline pso_route_topk_from_logits_;
    MetalPipeline pso_route_nax_topk_fused_;
    MetalPipeline pso_route_par_;
    // v0.14.0 Target 1: 100%-active NormRoute, K-tiled RoutePar, & 768-tiled WoPostNorm
    MetalPipeline pso_norm_route_from_y_v14_m1_;
    MetalPipeline pso_norm_route_from_y_v14_mr_;
    MetalPipeline pso_route_par_v14_;
    MetalPipeline pso_wo_postnorm_v14_m4_[3]; // 0=bf16, 1=p12, 2=fp8
    MetalPipeline pso_wo_postnorm_v14_m8_[3]; // 0=bf16, 1=p12, 2=fp8
    // v0.15.0 Target 1 proven winners: 144-TG 4-warp (`w4`) bfloat x_tg + float4-hoisted NVFP4 `WoPostNorm` (0-bit-diff!)
    MetalPipeline pso_wo_postnorm_v15_nvfp4_w4_m4_;
    MetalPipeline pso_wo_postnorm_v15_nvfp4_w4_m8_;

    // attn_decode.metal
    MetalPipeline pso_decode_prologue_;
    MetalPipeline pso_decode_exact_s1_;
    MetalPipeline pso_decode_exact_comb_;
    MetalPipeline pso_decode_gqa_splitk_;
    MetalPipeline pso_decode_gqa_nax_;
    MetalPipeline pso_decode_r1_fused_;
    MetalPipeline pso_decode_chunked_;
    MetalPipeline pso_decode_chunked_tree_;
    MetalPipeline pso_decode_chunked_4x32_;
    MetalPipeline pso_decode_m1_h24_;
    MetalPipeline pso_decode_m1_4x32_;
    MetalPipeline pso_decode_chunked_quant_;
    MetalPipeline pso_decode_chunked_quant_tree_;
    MetalPipeline pso_decode_m1_quant_;
    MetalPipeline pso_decode_mr2_quant_;
    MetalPipeline pso_decode_mr2g_quant_;
    MetalPipeline pso_decode_mr2_;
    MetalPipeline pso_decode_mr_;
    MetalPipeline pso_decode_mr_tree_;
    MetalPipeline pso_decode_mr8_;
    MetalPipeline pso_decode_mr8_tree_;
    MetalPipeline pso_decode_mr_nax_;
    // [mode: 0=w4c512 (Full>=3072), 1=w8c256 (SWA>=min, Full 1024..3071)][slot: 0=mr1, 1=mr2, 2=mr4, 3=mr8, 4=mr16, 5=tree]
    MetalPipeline pso_decode_bf16_nax_[2][6];
    // v0.13.0 Target 2: Lean verified BF16 c=1 NAX winners (14 kernels)
    MetalPipeline pso_decode_bf16_nax_v13_w4c512_[6];  // 0=mr1, 1=mr2, 2=mr2g(R=3..4), 3=mr8, 4=mr16, 5=tree
    MetalPipeline pso_decode_bf16_nax_v13_w8c256_mr2g_;// SWA + Full 1K-3K R=3..8 (HAS_R1=false -> 1.14x-1.49x)
    MetalPipeline pso_decode_bf16_nax_v13_w4c1024_[7]; // 0=mr1, 1=mr2, 2=mr4, 3=mr8, 4=mr16, 5=tree, 6=mr5(>=24K)
    // v0.14.0 Target 2: BF16 c=1 SWA w4c128 (uniform PAR_S2=true) & Full 3K-8K w4c512 (uniform PAR_S2=false + pv128 mr1 -> 0-bit-diff!)
    MetalPipeline pso_decode_bf16_nax_v14_w4c128_[5];  // 0=mr1, 1=mr1g(R=2..6), 2=mr2g(R=7..8), 3=mr16, 4=tree
    MetalPipeline pso_decode_bf16_nax_v14p_w4c512_mr1_;
    MetalPipeline pso_decode_bf16_nax_v14_w4c512_mr2g_;
    MetalPipeline pso_decode_mr4_quant_;
    MetalPipeline pso_decode_mr4_quant_tree_;
    MetalPipeline pso_decode_mr8_quant_;
    MetalPipeline pso_decode_mr8_quant_tree_;
    MetalPipeline pso_decode_m1_g3_batch_;
    MetalPipeline pso_decode_mr2_g3_batch_;
    MetalPipeline pso_decode_mr3_g3_batch_;
    MetalPipeline pso_decode_mr4_g3_batch_;
    MetalPipeline pso_decode_mr6_g3_batch_;
    MetalPipeline pso_decode_m1_g3_batch_sk_;
    MetalPipeline pso_decode_mr2_g3_batch_sk_;
    MetalPipeline pso_decode_mr3_g3_batch_sk_;
    MetalPipeline pso_decode_mr4_g3_batch_sk_;
    MetalPipeline pso_decode_mr6_g3_batch_sk_;
    MetalPipeline pso_decode_mr2_g3_batch_simt_;
    MetalPipeline pso_decode_m1_wht_g3_batch_;
    MetalPipeline pso_decode_mr2_wht_g3_batch_;
    MetalPipeline pso_decode_mr3_wht_g3_batch_;
    MetalPipeline pso_decode_mr4_wht_g3_batch_;
    MetalPipeline pso_decode_mr6_wht_g3_batch_;
    MetalPipeline pso_decode_m1_wht_g3_batch_sk_;
    MetalPipeline pso_decode_mr2_wht_g3_batch_sk_;
    MetalPipeline pso_decode_mr3_wht_g3_batch_sk_;
    MetalPipeline pso_decode_mr4_wht_g3_batch_sk_;
    MetalPipeline pso_decode_mr6_wht_g3_batch_sk_;
    MetalPipeline pso_decode_mr1_whtq4_g3_batch_sk_;
    MetalPipeline pso_decode_mr2_whtq4_g3_batch_sk_;
    MetalPipeline pso_decode_mr3_whtq4_g3_batch_sk_;
    MetalPipeline pso_decode_mr4_whtq4_g3_batch_sk_;
    MetalPipeline pso_decode_mr6_whtq4_g3_batch_sk_;
    // v0.12.0 Target 1: 4-warp / 2-warp PV128 & PV64 BF16 + Direct-Strided Hot-NAX WHT-Q4 Batch NAX
    // slot: 0=mr1, 1=mr2, 2=mr3, 3=mr4, 4=mr6
    MetalPipeline pso_decode_bf16_batch_v12_[5];
    MetalPipeline pso_decode_bf16_batch_v12_w8_[5]; // w4 PV64 + skip_plo
    MetalPipeline pso_decode_bf16_batch_v12_w2_[5]; // w2 (64T) PV64 + skip_plo
    MetalPipeline pso_decode_whtq4_batch_v12_[5];
    MetalPipeline pso_decode_whtq4_batch_v12_w8_[5];
    // v0.13.0 Target 1A: Lean verified BF16 Batch NAX winners
    MetalPipeline pso_decode_bf16_batch_v13_mr1_w4_;
    MetalPipeline pso_decode_bf16_batch_v13_mr5_w2_;
    MetalPipeline pso_decode_bf16_batch_v13_mr5_w4_;
    MetalPipeline pso_decode_bf16_batch_v13_mr5_w8_;
    MetalPipeline pso_decode_bf16_batch_v13_mr5_w8sk_;
    MetalPipeline pso_decode_bf16_batch_v13_mr6_w4_;
    // v0.13.0 Target 1B: VGPR-Diet High-Occupancy WHT-Q4 Batch NAX
    MetalPipeline pso_decode_whtq4_batch_v13_w4_[5];   // mr1..mr5 (B>=9)
    MetalPipeline pso_decode_whtq4_batch_v13_w8_[6];   // mr1..mr6 (B<=8 and B>=9 mr6)
    MetalPipeline pso_decode_whtq4_batch_v13_w2rg_;    // mr6 RG-split (uniform B>=9 R=6)
    // v0.14.0 Target 2: Writer Split-K Load-Balanced + HAS_R1-fixed WHT-Q4 Batch NAX
    MetalPipeline pso_decode_whtq4_batch_v14_w4_[5];   // mr1..mr5 (B<=4 mr2..4 + B>=9 mr1..5)
    MetalPipeline pso_decode_whtq4_batch_v14_w8_[2];   // 0=mr5, 1=mr6
    MetalPipeline pso_decode_mr2_wht_g3_batch_simt_;
    MetalPipeline pso_decode_mr3_wht_g3_batch_simt_;
    MetalPipeline pso_decode_mr4_wht_g3_batch_simt_;
    MetalPipeline pso_decode_mr6_wht_g3_batch_simt_;
    MetalPipeline pso_decode_mr2_wht_g3_batch_v090_;
    MetalPipeline pso_decode_mr3_wht_g3_batch_v090_;
    MetalPipeline pso_decode_mr4_wht_g3_batch_v090_;
    MetalPipeline pso_decode_mr6_wht_g3_batch_v090_;
    MetalPipeline pso_decode_mr_wht_nax_;
    MetalPipeline pso_decode_mr_wht_nax_tree_;
    // [mode: 0=w4c128, 1=w8c256, 2=w4c512, 3=w4c1024][slot: 0=mr1, 1=mr2, 2=mr4, 3=mr8, 4=mr16, 5=tree, 6=mr5, 7=mr1g]
    MetalPipeline pso_decode_whtq4_nax_[4][8];
    // v0.13.0 Target 1B-2: [mode: 0=w4c128, 1=w8c256, 2=w4c512, 3=w4c1024][slot: 0..7]
    MetalPipeline pso_decode_whtq4_nax_v13_[4][8];
    // v0.14.0 Target 2: Deferred b_bias + EP_B=3 + 1-barrier Scope 2 WHT-Q4 c=1 NAX (strict 0-bit-diff!)
    MetalPipeline pso_decode_whtq4_nax_v14_w4c128_[4];  // 0=mr1, 1=mr1g(R=2..8), 2=mr16, 3=tree
    MetalPipeline pso_decode_whtq4_nax_v14_w8c256_[4];  // 0=mr1, 1=mr2g(R=2..8), 2=mr16, 3=tree
    MetalPipeline pso_decode_whtq4_nax_v14_w4c512_[4];  // 0=mr1, 1=mr2g(R=2..8), 2=mr16, 3=tree
    MetalPipeline pso_decode_whtq4_nax_v14_w4c1024_[7]; // 0=mr1, 1=mr2g, 2=mr4, 3=mr5, 4=mr8, 5=mr16, 6=tree
    // v0.15.0 Target 2: Proven BF16 & WHT-Q4 Batch NAX + c=1 32K WHT-Q4 & 4K/16K BF16 NAX winners ONLY
    MetalPipeline pso_decode_bf16_batch_v15_w2_[3];   // mr2..mr4 (B>=10, half-P 2xPV64, sp=1)
    MetalPipeline pso_decode_bf16_batch_v15p_w2_mr5_; // mr5 (B>=10, half-P 1xPV128, sp=1)
    MetalPipeline pso_decode_bf16_batch_v15p_w4_mr1_; // mr1 (B<=9,  half-P 1xPV128, sp=2..8)
    MetalPipeline pso_decode_bf16_batch_v15p_w4_mr5_; // mr5 (B<=9,  half-P 1xPV128, sp=2..8)
    MetalPipeline pso_decode_bf16_batch_v15p_w4_mr6_; // mr6 (B>=10, half-P 1xPV128, sp=1)
    MetalPipeline pso_decode_whtq4_batch_v15_w8_mr6_; // mr6 (B>=9,  outer nr_sub<=2 fast loop)
    MetalPipeline pso_decode_whtq4_nax_v15_w4c2048_[7]; // 0=mr1, 1=mr2, 2=mr4, 3=mr5, 4=mr8, 5=mr16, 6=tree (pos0>=24K)
    MetalPipeline pso_decode_bf16_nax_v15_w4c128_[5];   // 0=mr1, 1=mr1g, 2=mr2g, 3=mr16, 4=tree
    MetalPipeline pso_decode_bf16_nax_v15_w4c512_[5];   // 0=mr1, 1=mr2g, 2=mr8, 3=mr16, 4=tree
    MetalPipeline pso_decode_bf16_nax_v15_w4c1024_[6];  // 0=mr1, 1=mr2g(R=2..4), 2=mr5, 3=mr8, 4=mr16, 5=tree
    // v0.16.0 Target 2: Proven BF16 Batch mr6 + 40-Core Wave-Aligned c=1 16K/32K NAX winners
    MetalPipeline pso_decode_bf16_batch_v16p_w4_mr6_;     // B>=10 mr6 (EP_B=3, PV128, RAGGED_HR1)
    MetalPipeline pso_decode_whtq4_nax_v16_w4c1664_[7];   // 24K..33263 (<=160 TGs = 4*40 cores @ 32K)
    MetalPipeline pso_decode_whtq4_nax_v16_w4c1152_[7];   // 8K..24K   (120 TGs = 3*40 cores @ 16K)
    MetalPipeline pso_decode_bf16_nax_v16_w4c1792_[6];    // pos0>=8K  (40/80 TGs @ 8K, 80/160 TGs @ 16K)
    MetalPipeline pso_tree_commit_compact_;

    bool     tree_active_       = false;
    uint32_t tree_R_            = 0;
    uint32_t tree_parent_pk_[4] = {};
    uint32_t tree_pos_lane_[16] = {};
    uint32_t tree_anc_mask_[16] = {};

    // attn_prefill_nax.metal
    MetalPipeline pso_prefill_prologue_;
    MetalPipeline pso_prefill_prologue_v2_;
    MetalPipeline pso_prefill_kv_stage_;
    MetalPipeline pso_prefill_kv_write_;
    MetalPipeline pso_prefill_nax_s6_;
    MetalPipeline pso_prefill_nax_s12_;
    MetalPipeline pso_prefill_nax_s6_direct_;
    MetalPipeline pso_prefill_nax_s12_direct_;
    MetalPipeline pso_prefill_splitk_comb_;
    MetalPipeline pso_prefill_int8_prep_k_;
    MetalPipeline pso_prefill_int8_prep_q_;
    MetalPipeline pso_prefill_int8_nax_;
    MetalPipeline pso_prefill_int8_nax_direct_;
    MetalPipeline pso_prefill_int8_nax_s6_direct_;
    MetalPipeline pso_prefill_prologue_swa_fp16_;
    MetalPipeline pso_prefill_prologue_swa_bf16_;
    MetalPipeline pso_prefill_swa_fp16_s6_;
    MetalPipeline pso_prefill_full_fp16_s6_;
    MetalPipeline pso_prefill_swa_fp16_f32_s6_;
    MetalPipeline pso_prefill_swa_bf16_s6_;
    MetalPipeline pso_prefill_int8_nax_hist_;
    MetalPipeline pso_prefill_int8_nax_local_;
    MetalPipeline pso_prefill_int8_nax_s6_v2_;
    // v0.8.0 prefill loop blend & fast split VisitPrepInProj (attn_prefill_nax.metal)
    MetalPipeline pso_ctrl_down_dequant_;
    MetalPipeline pso_loop_down_nax_direct_v2_;
    MetalPipeline pso_loop_down_nax_direct_v2_bm16_;
    MetalPipeline pso_loop_down_nax_direct_v3_;
    MetalPipeline pso_loop_gf_y_nax_v4_;
    MetalPipeline pso_loop_norm_y_half_;
    MetalPipeline pso_loop_norm_route_nax_topk_;
    MetalPipeline pso_vp_dequant_nvfp4_to_bf16_;
    MetalPipeline pso_vp_inproj_main_dq_bf_128x128_;
    MetalPipeline pso_vp_inproj_aux_nax_;
    // v0.9.0 Goldmine 1 & 3 prefill fusion / quantized prefill attention (attn_prefill_nax.metal)
    MetalPipeline pso_loop_down_nax_direct_v4_;
    MetalPipeline pso_loop_down_nax_direct_v4_s2_;
    MetalPipeline pso_vp_dequant_fp8_to_bf16_;
    MetalPipeline pso_vp_dequant_p12_to_bf16_;
    MetalPipeline pso_vp_inproj_unified_dq_bf_128x128_;
    MetalPipeline pso_prefill_prologue_swa_bf16_quant_;
    MetalPipeline pso_prefill_v_hist_stage_;
    // v0.10.0 Goldmine 3A prefill W_o 128x128 (lossless FP8 raw + BF16 NAX)
    MetalPipeline pso_wo_dequant_fp8_raw_to_bf16_;
    MetalPipeline pso_wo_dq_bf_128x128_;
    // v0.11.0 Target 4 prefill attention, lossless flat dequant, zero-cb ct.store GEMMs, direct-aux & 2-warp split-N LoopDown v5
    MetalPipeline pso_prefill_swa_fp16_f32_s6_v11_;
    MetalPipeline pso_prefill_full_fp16_s6_v11_;
    MetalPipeline pso_prefill_int8_nax_hist_pv128_;
    MetalPipeline pso_prefill_int8_nax_s6_v2_pv128_;
    MetalPipeline pso_wo_dequant_fp8_raw_flat_to_bf16_;
    MetalPipeline pso_vp_dequant_fp8_flat_to_bf16_;
    MetalPipeline pso_wo_dq_bf_64x128_;
    MetalPipeline pso_vp_inproj_main_dq_bf_128x128_v11_;
    MetalPipeline pso_vp_inproj_aux_dq_bf_;
    MetalPipeline pso_loop_down_nax_direct_v5_;
    // v0.12.0 Target 2: Packed Multi-Stream Prefill Attention (384 -> 96 dispatches)
    MetalPipeline pso_prefill_prologue_batch_v12_;
    MetalPipeline pso_prefill_swa_batch_v12_;
    MetalPipeline pso_prefill_full_batch_v12_;
    MetalPipeline pso_prefill_kv_write_batch_v12_;
    // v0.13.0 Target 3: Full pos0>0 FP32 Single-Stream & Packed Prefill NAX
    MetalPipeline pso_prefill_full_batch_v13_f32_;
    MetalPipeline pso_prefill_full_f32_s6_v13_;
    // v0.14.0 Target 3: Prefill Attention (`6.1KB str32` SWA + `0B shuf` Full, single & packed),
    //                   Specialized `ConvNextMix Base`, Scaled NVFP4 + Direct-Store `64x128` InProj
    MetalPipeline pso_prefill_swa_v14_str32_;
    MetalPipeline pso_prefill_full_v14_shuf_;
    MetalPipeline pso_prefill_full_v14_f32_;
    MetalPipeline pso_prefill_swa_batch_v14_str32_;
    MetalPipeline pso_prefill_full_batch_v14_shuf_;
    MetalPipeline pso_prefill_full_batch_v14_f32_;
    MetalPipeline pso_conv_next_mix_v14_base_q1_;
    MetalPipeline pso_conv_next_mix_v14_base_q3_;
    MetalPipeline pso_vp_dequant_nvfp4_scaled_to_bf16_;
    MetalPipeline pso_vp_inproj_main_dq_bf_64x128_v14_;
    // v0.15.0 Target 3: Proven INT8-QK Full Prefill (`half-P/0B-shuf/1x-PV128`) & Scalar-Register Block-Cached `ConvNextMix`/`MixRoute`
    MetalPipeline pso_prefill_int8_nax_hist_v15_;
    MetalPipeline pso_prefill_int8_nax_local_v15_;
    MetalPipeline pso_prefill_int8_nax_s6_v2_v15_;
    MetalPipeline pso_conv_next_mix_v15_base_q1_;
    MetalPipeline pso_mix_route_part_v15_base_;
    MetalPipeline pso_mix_route_part_v15_loop_;
    // v0.16.0 Target 3: Zero-SRAM BQ=64 INT8-QK Hist NAX + Loop ConvNextMix Specialization (strict 0-bit-diff!)
    MetalPipeline pso_prefill_int8_nax_hist_v16_bq64_;
    MetalPipeline pso_conv_next_mix_v16_loop_q1_;
    MetalPipeline pso_conv_next_mix_v16_loop_q3_;

    bool v060_opt_ = true;
    bool v070_prefill_opt_ = true;
    int  v070_swa_mode_ = 0;   // 0=bf16+f16o (default: 1.65-1.75x, 1.2e-3 FP32-GT!), 1=fp16, 2=bf16+f32o
    int  v070_int8_mode_ = 0;  // 0=auto (2-stage pos0>=4096 else 1-stage v2), 1=1-stage v2, 2=2-stage
    bool     v080_prefill_loop_opt_ = true;
    bool     v080_r8_loop_opt_      = true;
    bool     v080_wht_batch_opt_    = true;
    bool     v080_down_v3_          = true;
    uint32_t v080_loop_msg_gx_      = 2u;
    uint32_t v080_loop_msg_rows_    = 1u;
    uint32_t v080_chunk_s3_sd1_     = 2048u;
    uint32_t v080_chunk_s3_sd3_     = 2048u;
    uint32_t v080_chunk_s1_         = 4096u;
    bool     v080_chunk_pre_        = true;
    bool     v080_fuse_norm_route_  = true;
    bool     v090_prefill_opt_      = true;
    int      v090_down_mode_        = -1;    // -1=auto (v4_s2 for S=1, v4 for S>1), 0=v3, 1=v4, 2=v4_s2
    bool     v090_r4_loop_opt_      = true;
    bool     v090_attn_opt_         = true;
    bool     v010_wht_nax_opt_      = true;
    bool     v010_bf16_nax_opt_      = true;
    bool     v010_bf16_batch_opt_    = true;
    bool     v010_prefill_opt_       = true;
    bool     v011_bf16_swa_nax_opt_     = true;
    uint32_t v011_bf16_swa_min_pos_     = 1024u;
    uint32_t v011_bf16_full_w8_min_pos_ = 1024u;
    uint32_t v011_bf16_full_w4_min_pos_ = 3072u;
    bool     v011_batch_splitk_opt_     = true;
    uint32_t v011_batch_swa_splits_     = 0u;
    uint32_t v011_batch_full_splits_    = 0u;
    uint32_t v011_batch_min_tiles32_    = 0u;
    bool     v011_wht_nax_opt_          = true;
    uint32_t v011_wht_swa_mode_         = 0u;    // 0=w4c128 (auto default), 1=w8c256, 4=auto
    uint32_t v011_wht_full_mode_        = 4u;    // 4=auto (<2048 w8c256, [2048,8192) w4c512, >=8192 w4c1024)
    bool     v011_prefill_opt_          = true;
    bool     v012_batch_attn_opt_       = true;
    uint32_t v012_batch_bf16_mode_      = 0u;    // 0=auto, 1=w4_pv128, 2=w4_pv64, 3=w2_pv64
    uint32_t v012_batch_wht_mode_       = 0u;    // 0=auto, 1=force w4 (128T), 2=force w8 (256T)
    bool     v012_packed_prefill_opt_   = true;
    bool     v012_wht_single_opt_       = true;
    bool     v012_prefill_chunk_opt_    = true;
    bool     v012_r8_loop_opt_          = true;
    bool     v013_batch_attn_opt_       = true;
    bool     v013_wht_opt_              = true;
    bool     v013_prefill_attn_opt_     = true;
    uint32_t v013_bf16_variant_         = 0u; // 0=auto, 1=w4, 2=w2, 5=w8
    uint32_t v013_batch_swa_splits_     = 0u;
    uint32_t v013_batch_full_splits_    = 0u;
    uint32_t v013_wht_variant_          = 0u; // 0=auto, 1=w4, 2=w2, 3=w8, 4=w4rg, 5=w2rg
    uint32_t v013_wht_swa_splits_       = 0u;
    uint32_t v013_wht_full_splits_      = 0u;
    bool     v014_loop_collapse_opt_    = true;
    bool     v014_wht_opt_              = true;
    bool     v014_prefill_opt_          = true;
    bool     v015_loop_collapse_opt_    = true;
    bool     v015_attn_batch_opt_       = true;
    bool     v015_wht_opt_              = true;
    bool     v015_prefill_opt_          = true;
    bool     v016_loop_collapse_opt_    = true;
    bool     v016_attn_batch_opt_       = true;
    bool     v016_wht_opt_              = true;
    bool     v016_prefill_opt_          = true;
    // v0.17.0 Target 1: Proven WHT-Q4 c=1 Zero-Shuffle Bank-Free TGDeq32 K+V + SWA Tree2/Short Winners
    // [reg: 0=w4c1152(8K..17.9K), 1=w4c1280(17.9K..24K), 2=w4c2304(24K..34.5K), 3=w4c1920(>=34.5K)][slot: 0..6]
    MetalPipeline pso_decode_whtq4_nax_v17_full_[4][7];
    MetalPipeline pso_decode_whtq4_nax_v17_swa_short_[3]; // 0=mr1, 1=mr1g, 2=mr16 (w4c128, pos0 < 128)
    MetalPipeline pso_decode_whtq4_nax_v17_swa_tree2_;    // w4c128 CPG=2 (Tree R=12)
    // v0.17.0 Target 2: Proven BF16 & WHT-Q4 Batch NAX Winners (FULL F32-O!)
    MetalPipeline pso_decode_bf16_batch_v17s_w2_il_mr5_; // B>=10 mr5 (2-warp 2xPV64 INTERL F32-O)
    MetalPipeline pso_decode_bf16_batch_v17p_w4_il_[3];  // mr3..mr5 (4-warp PV128 INTERL F32-O)
    MetalPipeline pso_decode_bf16_batch_v17p_w4_mr6_il_; // B>=10 mr6 (4-warp PV128 INTERL F32-O)
    MetalPipeline pso_decode_whtq4_batch_v17_w4_mr6_;    // B>=9 mr6 (4-warp TGDeq32: -0.50ms 1K, -1.28ms 4K!)
    // v0.17.0 Target 3: R=2 4-warp (128-thr) fused-norm Unified P12 InProj (`inproj_loop 96d -> 72d`, 0-bit-diff!)
    MetalPipeline pso_in_proj_unified_v17_p12_m2_;
    // v0.17.0 Target 4: Prefill Attention Proven 0-bit-exact Winners
    MetalPipeline pso_prefill_v_hist_stage_v17_;
    MetalPipeline pso_prefill_swa_v17_str32_;
    MetalPipeline pso_prefill_swa_batch_v17_str32_;
    MetalPipeline pso_prefill_full_v17_shuf_;
    MetalPipeline pso_prefill_full_batch_v17_shuf_;
    bool     v017_wht32k_opt_           = true;
    bool     v017_attn_batch_opt_       = true;
    bool     v017_loop_collapse_opt_    = true;
    bool     v017_prefill_opt_          = true;
    bool     v018_prefill_opt_          = true;
};

} // namespace dynamo::inkling2

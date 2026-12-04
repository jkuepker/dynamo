// src/kernels/attn_dispatch.mm
// Pure Metal 4 dispatcher implementation for Module 3 (Attention, Conv, AttnRes, Loop Controllers, Router).
// Uses ONLY frozen pure-C++20 MetalDevice / MetalCommandStream interfaces from metal_ctx.hpp.

#include "attn_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace dynamo::inkling2 {
#define ATTN_TRY(expr) do { Status _st = (expr); if (!_st.ok()) return _st; } while (0)
namespace {

constexpr uint64_t kAlignBytes        = 128;
constexpr uint64_t kRingSlots         = 64;
constexpr uint64_t kRingSlotBytes     = 1536ull * 1024ull; // 1.5 MiB x 64 = 96 MiB
constexpr uint64_t kScratchTotalBytes = kRingSlots * kRingSlotBytes;
constexpr uint64_t kBatchPfMetaSlots     = 512ull;
constexpr uint64_t kBatchPfMetaDescBytes = 64ull * sizeof(attn_abi::BatchPrefillStreamDesc); // 8192 B (up to 64 streams)
constexpr uint64_t kBatchPfMetaMaxQTile  = 2048ull;                                          // up to 65,536 packed tokens
constexpr uint64_t kBatchPfMetaSlotBytes = kBatchPfMetaDescBytes + kBatchPfMetaMaxQTile * 8ull; // 24 KiB x 512 = 12 MiB
constexpr uint32_t kLoopBlendChunkRows = 128;
constexpr uint32_t kLoopNaxChunkRows   = 4224;
constexpr uint32_t kConvRingRows       = kSConvHistory + 16; // 19
constexpr float    kAttnScale          = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float    kConvScaleStatic    = 0.4472135955f;        // 1 / sqrt(5)
constexpr float    kConvScaleDyn       = 1.0f / 3.0f;          // 1 / sqrt(9)

inline uint64_t align_up(uint64_t v, uint64_t a = kAlignBytes) noexcept {
    return (v + a - 1) & ~(a - 1);
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1) / b;
}

inline uint32_t qk_u32(QuantKind q) noexcept {
    return static_cast<uint32_t>(q);
}

inline bool supports_inproj_nax_unified(QuantKind q) noexcept {
    return q == QuantKind::None || q == QuantKind::P12_Lossless;
}

inline bool supports_inproj_nax_split(QuantKind q) noexcept {
    return q == QuantKind::None || q == QuantKind::P12_Lossless ||
           q == QuantKind::FP8_PerRow || q == QuantKind::NVFP4_G16 ||
           q == QuantKind::NVFP4_AWQ_GPTQ;
}

inline bool supports_fast_gemv_quant(uint32_t q) noexcept {
    return q == 0u || q == 1u || q == 3u || q == 4u || q == 6u;
}

inline bool supports_aux_gemv_quant(uint32_t q) noexcept {
    return q == 0u || q == 3u || q == 4u;
}

inline uint32_t env_u32(const char* name, uint32_t def) noexcept {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    const long v = std::strtol(s, nullptr, 10);
    return (v >= 32 && v <= 4224) ? static_cast<uint32_t>(v) : def;
}

inline uint32_t slc_gf_chunk_rows(uint32_t S) noexcept {
    static const uint32_t kS3 = env_u32("DYNAMO_GF_CHUNK_S3", 512u);
    static const uint32_t kS1 = env_u32("DYNAMO_GF_CHUNK_S1", 4096u);
    return (S <= 1u) ? kS1 : kS3;
}

inline uint64_t loop_nax_direct_need(uint32_t S, uint32_t Sd, uint32_t T) noexcept {
    const uint32_t D = kHiddenSize;
    const uint32_t y_bt = std::min<uint32_t>(T, slc_gf_chunk_rows(S));
    return align_up(uint64_t(Sd) * T * sizeof(float)) +                // wd_buf
           align_up(uint64_t(S) * T * 64u * sizeof(uint16_t)) +        // h_buf
           align_up(uint64_t(S) * y_bt * D * sizeof(float));           // y_buf (SLC-sized!)
}

} // namespace

void AttnDispatcher::ensure_scratch(uint64_t need_bytes) {
    if (need_bytes <= scratch_buf_.size || !device_) return;
    const uint64_t target = std::max(align_up(need_bytes, 16384), scratch_buf_.size * 2u);
    MetalBuffer next;
    if (device_->alloc_private(target, 16384, &next).ok()) {
        if (scratch_buf_.valid()) retired_scratch_.push_back(std::move(scratch_buf_));
        scratch_buf_ = std::move(next);
    }
}

uint64_t AttnDispatcher::alloc_ws_base(MetalCommandStream& s, uint64_t need_bytes, uint32_t slot) {
    if (need_bytes <= kRingSlotBytes && scratch_buf_.size >= kRingSlots * kRingSlotBytes) {
        if (scratch_aliased_) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            scratch_aliased_ = false;
            ring_unbarriered_ = 1u;
        }
        return uint64_t(slot & 63u) * kRingSlotBytes;
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    ensure_scratch(need_bytes);
    scratch_aliased_ = true;
    ring_unbarriered_ = 0u;
    split_kv_unbarriered_ = 0u;
    return 0ull;
}

BufferView AttnDispatcher::alloc_split_kv_ring(MetalCommandStream& s, uint64_t need_bytes) {
    if (need_bytes > split_kv_slot_bytes_ || !split_kv_buf_.valid()) {
        if (split_kv_buf_.valid() && split_kv_unbarriered_ > 0u) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            split_kv_unbarriered_ = 0u;
        }
        uint64_t new_slot = std::max<uint64_t>(4ull * 1024ull * 1024ull, split_kv_slot_bytes_ * 2ull);
        while (new_slot < need_bytes) new_slot *= 2ull;
        const uint32_t nslots = (new_slot <= 8ull * 1024ull * 1024ull) ? 8u
                                                                       : ((new_slot <= 32ull * 1024ull * 1024ull) ? 4u : 2u);
        MetalBuffer next;
        if (device_ && device_->alloc_private(uint64_t(nslots) * new_slot, 16384, &next).ok()) {
            if (split_kv_buf_.valid()) retired_split_kv_.push_back(std::move(split_kv_buf_));
            split_kv_buf_ = std::move(next);
            split_kv_slot_bytes_ = new_slot;
            split_kv_num_slots_ = nslots;
            split_kv_cursor_ = 0u;
            split_kv_unbarriered_ = 0u;
        } else {
            const uint64_t ws = alloc_ws_base(s, need_bytes, 0u);
            return scratch_slice(ws, need_bytes);
        }
    }
    if (split_kv_unbarriered_ >= split_kv_num_slots_) {
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        split_kv_unbarriered_ = 0u;
    }
    const uint32_t sk_slot = (split_kv_cursor_++) % split_kv_num_slots_;
    ++split_kv_unbarriered_;
    return split_kv_buf_.view(uint64_t(sk_slot) * split_kv_slot_bytes_, need_bytes);
}

Status AttnDispatcher::init(MetalDevice& device) {
    device_ = &device;
    ring_cursor_ = 0;
    ring_unbarriered_ = 0;
    scratch_aliased_ = false;
    split_kv_cursor_ = 0;
    split_kv_unbarriered_ = 0;
    split_kv_num_slots_ = 0;
    split_kv_slot_bytes_ = 0;
    batch_pf_meta_cursor_ = 0;

    ATTN_TRY(device.alloc_shared(4096, 128, &dummy_buf_));
    if (dummy_buf_.host_ptr) {
        std::memset(dummy_buf_.host_ptr, 0, dummy_buf_.size);
    }
    ATTN_TRY(device.alloc_shared(256, 128, &ctr_buf_));
    if (ctr_buf_.host_ptr) {
        std::memset(ctr_buf_.host_ptr, 0, ctr_buf_.size);
    }
    ATTN_TRY(device.alloc_shared(kRingSlots * 4096ull, 128, &attn_ctr_buf_));
    if (attn_ctr_buf_.host_ptr) {
        std::memset(attn_ctr_buf_.host_ptr, 0, attn_ctr_buf_.size);
    }
    ATTN_TRY(device.alloc_shared(kBatchPfMetaSlots * kBatchPfMetaSlotBytes, 128, &batch_pf_meta_buf_));
    if (batch_pf_meta_buf_.host_ptr) {
        std::memset(batch_pf_meta_buf_.host_ptr, 0, batch_pf_meta_buf_.size);
    }
    ATTN_TRY(device.alloc_private(kRingSlots * 16ull * 128ull * sizeof(float), 16384, &route_logits_buf_));
    ATTN_TRY(device.alloc_private(kScratchTotalBytes, 16384, &scratch_buf_));

    // short_conv.metal
    ATTN_TRY(device.get_pipeline("ink_sconv_static_bf16", &pso_sconv_static_));
    ATTN_TRY(device.get_pipeline("ink_sconv_dyn_bf16", &pso_sconv_dyn_));
    ATTN_TRY(device.get_pipeline("ink_sconv_ring_write", &pso_sconv_ring_write_));
    ATTN_TRY(device.get_pipeline("ink_sconv_ring_write_vec", &pso_sconv_ring_write_vec_));

    // attnres_blend.metal
    ATTN_TRY(device.get_pipeline("ink_attnres_mix", &pso_attnres_mix_));
    ATTN_TRY(device.get_pipeline("ink_visit_prep_norm", &pso_visit_prep_norm_));
    ATTN_TRY(device.get_pipeline("ink_loop_msg_pre", &pso_loop_msg_pre_));
    ATTN_TRY(device.get_pipeline("ink_loop_msg_pre_vec", &pso_loop_msg_pre_vec_));
    ATTN_TRY(device.get_pipeline("ink_loop_msg_pre_fast", &pso_loop_msg_pre_fast_));
    ATTN_TRY(device.get_pipeline("ink_loop_blend_pair", &pso_loop_blend_pair_));
    ATTN_TRY(device.get_pipeline("ink_loop_blend_down", &pso_loop_blend_down_));
    ATTN_TRY(device.get_pipeline("ink_loop_blend_gate_norm", &pso_loop_blend_gate_norm_));
    ATTN_TRY(device.get_pipeline("ink_loop_blend_gf_nax", &pso_loop_blend_gf_nax_));
    ATTN_TRY(device.get_pipeline("ink_loop_blend_yn", &pso_loop_blend_yn_));
    ATTN_TRY(device.get_pipeline("ink_loop_prep_down_fused", &pso_loop_prep_down_fused_));
    ATTN_TRY(device.get_pipeline("ink_loop_prep_all_m1", &pso_loop_prep_all_m1_));
    ATTN_TRY(device.get_pipeline("ink_loop_attnres_pair", &pso_loop_attnres_pair_));
    ATTN_TRY(device.get_pipeline("ink_loop_attnres_pair_vec", &pso_loop_attnres_pair_vec_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_par", &pso_loop_down_par_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_par", &pso_loop_gf_par_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_par_l2", &pso_loop_gf_par_l2_));
    ATTN_TRY(device.get_pipeline("ink_loop_norm_from_y_ss", &pso_loop_norm_from_y_ss_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax", &pso_loop_down_nax_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_bm16", &pso_loop_down_nax_bm16_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct", &pso_loop_down_nax_direct_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct_bm16", &pso_loop_down_nax_direct_bm16_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_y_nax", &pso_loop_gf_y_nax_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_y_nax_bm16", &pso_loop_gf_y_nax_bm16_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_y_nax_v3", &pso_loop_gf_y_nax_v3_));
    ATTN_TRY(device.get_pipeline("ink_loop_norm_y", &pso_loop_norm_y_));
    ATTN_TRY(device.get_pipeline("ink_loop_norm_y_vec", &pso_loop_norm_y_vec_));
    ATTN_TRY(device.get_pipeline("ink_visit_prep_inproj_fused", &pso_visit_prep_inproj_fused_));
    ATTN_TRY(device.get_pipeline("ink_visit_prep_inproj_split_fused", &pso_visit_prep_inproj_split_fused_));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_bf16_m1",        &pso_visit_inproj_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_p12_m1",         &pso_visit_inproj_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_fp8_m1",         &pso_visit_inproj_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_nvfp4_m1",       &pso_visit_inproj_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_bf16_m1",  &pso_visit_inproj_split_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_p12_m1",   &pso_visit_inproj_split_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_fp8_m1",   &pso_visit_inproj_split_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_nvfp4_m1", &pso_visit_inproj_split_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_bf16_m2",        &pso_visit_inproj_m2_[0]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_p12_m2",         &pso_visit_inproj_m2_[1]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_fp8_m2",         &pso_visit_inproj_m2_[2]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_nvfp4_m2",       &pso_visit_inproj_m2_[3]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_bf16_m2",  &pso_visit_inproj_split_m2_[0]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_p12_m2",   &pso_visit_inproj_split_m2_[1]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_fp8_m2",   &pso_visit_inproj_split_m2_[2]));
    ATTN_TRY(device.get_pipeline("ink_visit_inproj_split_nvfp4_m2", &pso_visit_inproj_split_m2_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_simt", &pso_in_proj_simt_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_simt", &pso_in_proj_split_simt_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_bf16_m1",  &pso_in_proj_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_p12_m1",   &pso_in_proj_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_fp8_m1",   &pso_in_proj_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_nvfp4_m1", &pso_in_proj_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_bf16_m4",  &pso_in_proj_m4_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_p12_m4",   &pso_in_proj_m4_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_fp8_m4",   &pso_in_proj_m4_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_nvfp4_m4", &pso_in_proj_m4_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_bf16_m8",  &pso_in_proj_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_p12_m8",   &pso_in_proj_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_fp8_m8",   &pso_in_proj_m8_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_nvfp4_m8", &pso_in_proj_m8_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_bf16_m8_v12",  &pso_in_proj_m8_v12_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_p12_m8_v12",   &pso_in_proj_m8_v12_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_fp8_m8_v12",   &pso_in_proj_m8_v12_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_nvfp4_m8_v12", &pso_in_proj_m8_v12_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_bf16_m1",  &pso_in_proj_split_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_p12_m1",   &pso_in_proj_split_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_fp8_m1",   &pso_in_proj_split_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_nvfp4_m1", &pso_in_proj_split_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_bf16_m4",  &pso_in_proj_split_m4_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_p12_m4",   &pso_in_proj_split_m4_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_fp8_m4",   &pso_in_proj_split_m4_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_nvfp4_m4", &pso_in_proj_split_m4_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_bf16_m8",  &pso_in_proj_split_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_p12_m8",   &pso_in_proj_split_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_fp8_m8",   &pso_in_proj_split_m8_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_nvfp4_m8", &pso_in_proj_split_m8_[3]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_bf16_m8_v12",  &pso_in_proj_split_m8_v12_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_p12_m8_v12",   &pso_in_proj_split_m8_v12_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_fp8_m8_v12",   &pso_in_proj_split_m8_v12_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_nvfp4_m8_v12", &pso_in_proj_split_m8_v12_[3]));
    // v0.14.0 Target 1: Loop-collapse & K-tiled TG-SRAM InProj/Loop kernels
    ATTN_TRY(device.get_pipeline("ink_loop_prep_down_v14_bf16",       &pso_loop_prep_down_v14_bf16_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_v14_bf16",              &pso_loop_gf_v14_bf16_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_v14_gen",               &pso_loop_gf_v14_gen_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_v14_nvfp4_m4_h4", &pso_in_proj_split_v14_nvfp4_m4_h4_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_v14_bf16_m8",     &pso_in_proj_split_v14_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_v14_p12_m8",      &pso_in_proj_split_v14_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_v14_fp8_m8",      &pso_in_proj_split_v14_m8_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_v14_nvfp4_w8_m8", &pso_in_proj_split_v14_m8_[3]));
    // v0.15.0 Target 1 proven winners: float4-hoisted NVFP4 `InProjSplit` (`m2_h4` + `w8_m8`, 0-bit-diff!)
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_v15_nvfp4_m2_h4", &pso_in_proj_split_v15_nvfp4_m2_h4_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_v15_nvfp4_w8_m8", &pso_in_proj_split_v15_nvfp4_w8_m8_));
    // v0.16.0 Target 1 proven winners: Unified K-tiled from_y (`P12` R=5..16 98d->74d!) & P12/FP8 R_WARP=2 LoopPrepDown
    ATTN_TRY(device.get_pipeline("ink_in_proj_unified_v16_bf16_m8",      &pso_in_proj_unified_v16_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_unified_v16_p12_m8",       &pso_in_proj_unified_v16_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_unified_v16_fp8_m8",       &pso_in_proj_unified_v16_m8_[2]));
    ATTN_TRY(device.get_pipeline("ink_in_proj_unified_v16_nvfp4_m8",     &pso_in_proj_unified_v16_m8_[3]));
    ATTN_TRY(device.get_pipeline("ink_loop_prep_down_v16_p12_r2",        &pso_loop_prep_down_v16_p12_r2_));
    ATTN_TRY(device.get_pipeline("ink_loop_prep_down_v16_fp8_r2",        &pso_loop_prep_down_v16_fp8_r2_));
    ATTN_TRY(device.get_pipeline("ink_cast_bf16_to_half_guarded", &pso_cast_bf16_to_half_guarded_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_nax", &pso_in_proj_nax_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_nax_bm16", &pso_in_proj_nax_bm16_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_nax", &pso_in_proj_split_nax_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_nax_half", &pso_in_proj_split_nax_half_));
    ATTN_TRY(device.get_pipeline("ink_in_proj_split_nax_half_bm16", &pso_in_proj_split_nax_half_bm16_));
    ATTN_TRY(device.get_pipeline("ink_conv_next_mix_fused", &pso_conv_next_mix_fused_));
    ATTN_TRY(device.get_pipeline("ink_conv_next_mix_vec", &pso_conv_next_mix_vec_));

    // router_norm.metal
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_route_fused", &pso_wo_postnorm_route_fused_));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_bf16_m1",  &pso_wo_postnorm_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_p12_m1",   &pso_wo_postnorm_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_fp8_m1",   &pso_wo_postnorm_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_nvfp4_m1", &pso_wo_postnorm_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_m1_gated", &pso_wo_postnorm_m1_gated_));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_bf16_m4",  &pso_wo_postnorm_m4_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_p12_m4",   &pso_wo_postnorm_m4_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_fp8_m4",   &pso_wo_postnorm_m4_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_nvfp4_m4", &pso_wo_postnorm_m4_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_bf16_m8",  &pso_wo_postnorm_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_p12_m8",   &pso_wo_postnorm_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_fp8_m8",   &pso_wo_postnorm_m8_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_nvfp4_m8", &pso_wo_postnorm_m8_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_bf16_m4_nogate",  &pso_wo_postnorm_m4_nogate_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_p12_m4_nogate",   &pso_wo_postnorm_m4_nogate_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_fp8_m4_nogate",   &pso_wo_postnorm_m4_nogate_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_nvfp4_m4_nogate", &pso_wo_postnorm_m4_nogate_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_bf16_m8_nogate",  &pso_wo_postnorm_m8_nogate_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_p12_m8_nogate",   &pso_wo_postnorm_m8_nogate_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_fp8_m8_nogate",   &pso_wo_postnorm_m8_nogate_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_nvfp4_m8_nogate", &pso_wo_postnorm_m8_nogate_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_bf16_m1",  &pso_wo_route_base_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_p12_m1",   &pso_wo_route_base_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_fp8_m1",   &pso_wo_route_base_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_nvfp4_m1", &pso_wo_route_base_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_bf16_m4",  &pso_wo_route_base_m4_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_p12_m4",   &pso_wo_route_base_m4_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_fp8_m4",   &pso_wo_route_base_m4_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_nvfp4_m4", &pso_wo_route_base_m4_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_bf16_m8",  &pso_wo_route_base_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_p12_m8",   &pso_wo_route_base_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_fp8_m8",   &pso_wo_route_base_m8_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_route_base_nvfp4_m8", &pso_wo_route_base_m8_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_bf16_m1",   &pso_wo_loop_down_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_p12_m1",    &pso_wo_loop_down_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_fp8_m1",    &pso_wo_loop_down_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_nvfp4_m1",  &pso_wo_loop_down_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_bf16_m4",   &pso_wo_loop_down_m4_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_p12_m4",    &pso_wo_loop_down_m4_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_fp8_m4",    &pso_wo_loop_down_m4_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_nvfp4_m4",  &pso_wo_loop_down_m4_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_bf16_m8",   &pso_wo_loop_down_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_p12_m8",    &pso_wo_loop_down_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_fp8_m8",    &pso_wo_loop_down_m8_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_down_nvfp4_m8",  &pso_wo_loop_down_m8_[3]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_all_bf16_m1",    &pso_wo_loop_all_m1_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_all_p12_m1",     &pso_wo_loop_all_m1_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_all_fp8_m1",     &pso_wo_loop_all_m1_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_loop_all_nvfp4_m1",   &pso_wo_loop_all_m1_[3]));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_norm_route",     &pso_loop_gf_norm_route_));
    ATTN_TRY(device.get_pipeline("ink_mlp_norm_route_m1", &pso_mlp_norm_route_m1_));
    ATTN_TRY(device.get_pipeline("ink_norm_route_from_y_m1", &pso_norm_route_from_y_m1_));
    ATTN_TRY(device.get_pipeline("ink_norm_route_from_y_mr", &pso_norm_route_from_y_mr_));
    ATTN_TRY(device.get_pipeline("ink_norm_route_from_h_m1", &pso_norm_route_from_h_m1_));
    ATTN_TRY(device.get_pipeline("ink_mlp_loop_norm_route_m1", &pso_mlp_loop_norm_route_m1_));
    ATTN_TRY(device.get_pipeline("ink_mlp_attnres_norm_par", &pso_mlp_attnres_norm_par_));
    ATTN_TRY(device.get_pipeline("ink_wo_sconv", &pso_wo_sconv_));
    ATTN_TRY(device.get_pipeline("ink_wo_cast_half_guarded", &pso_wo_cast_half_guarded_));
    ATTN_TRY(device.get_pipeline("ink_wo_nax_half_bm64", &pso_wo_nax_half_bm64_));
    ATTN_TRY(device.get_pipeline("ink_wo_nax_half_bm16", &pso_wo_nax_half_bm16_));
    ATTN_TRY(device.get_pipeline("ink_mix_route_part", &pso_mix_route_part_));
    ATTN_TRY(device.get_pipeline("ink_mix_route_part_vec", &pso_mix_route_part_vec_));
    ATTN_TRY(device.get_pipeline("ink_route_f32", &pso_route_f32_));
    ATTN_TRY(device.get_pipeline("ink_route_union_from_ids", &pso_route_union_from_ids_));
    ATTN_TRY(device.get_pipeline("ink_route_nax_logits", &pso_route_nax_logits_));
    ATTN_TRY(device.get_pipeline("ink_route_nax_logits_bm16", &pso_route_nax_logits_bm16_));
    ATTN_TRY(device.get_pipeline("ink_route_topk_from_logits", &pso_route_topk_from_logits_));
    ATTN_TRY(device.get_pipeline("ink_route_nax_topk_fused", &pso_route_nax_topk_fused_));
    ATTN_TRY(device.get_pipeline("ink_route_par", &pso_route_par_));
    // v0.14.0 Target 1: 100%-active NormRoute, K-tiled RoutePar, & 768-tiled WoPostNorm
    ATTN_TRY(device.get_pipeline("ink_norm_route_from_y_v14_m1", &pso_norm_route_from_y_v14_m1_));
    ATTN_TRY(device.get_pipeline("ink_norm_route_from_y_v14_mr", &pso_norm_route_from_y_v14_mr_));
    ATTN_TRY(device.get_pipeline("ink_route_par_v14",            &pso_route_par_v14_));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v14_bf16_m4",  &pso_wo_postnorm_v14_m4_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v14_p12_m4",   &pso_wo_postnorm_v14_m4_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v14_fp8_m4",   &pso_wo_postnorm_v14_m4_[2]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v14_bf16_m8",  &pso_wo_postnorm_v14_m8_[0]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v14_p12_m8",   &pso_wo_postnorm_v14_m8_[1]));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v14_fp8_m8",   &pso_wo_postnorm_v14_m8_[2]));
    // v0.15.0 Target 1 proven winners: 144-TG 4-warp (`w4`) bfloat x_tg + float4-hoisted NVFP4 `WoPostNorm` (0-bit-diff!)
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v15_nvfp4_w4_m4", &pso_wo_postnorm_v15_nvfp4_w4_m4_));
    ATTN_TRY(device.get_pipeline("ink_wo_postnorm_v15_nvfp4_w4_m8", &pso_wo_postnorm_v15_nvfp4_w4_m8_));

    // attn_decode.metal
    ATTN_TRY(device.get_pipeline("ink_decode_prologue", &pso_decode_prologue_));
    ATTN_TRY(device.get_pipeline("ink_attn_exact_s1", &pso_decode_exact_s1_));
    ATTN_TRY(device.get_pipeline("ink_attn_exact_comb", &pso_decode_exact_comb_));
    ATTN_TRY(device.get_pipeline("ink_attn_gqa_splitk", &pso_decode_gqa_splitk_));
    ATTN_TRY(device.get_pipeline("ink_attn_gqa_nax", &pso_decode_gqa_nax_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_r1_fused", &pso_decode_r1_fused_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_chunked", &pso_decode_chunked_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_chunked_tree", &pso_decode_chunked_tree_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_chunked_4x32", &pso_decode_chunked_4x32_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_m1_h24", &pso_decode_m1_h24_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_m1_4x32", &pso_decode_m1_4x32_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_chunked_quant", &pso_decode_chunked_quant_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_chunked_quant_tree", &pso_decode_chunked_quant_tree_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_m1_quant", &pso_decode_m1_quant_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_quant", &pso_decode_mr2_quant_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2g_quant", &pso_decode_mr2g_quant_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2", &pso_decode_mr2_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr", &pso_decode_mr_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr_tree", &pso_decode_mr_tree_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr8", &pso_decode_mr8_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr8_tree", &pso_decode_mr8_tree_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr_nax", &pso_decode_mr_nax_));
    {
        static const char* const kBf16NaxNames[2][6] = {
            {"ink_attn_decode_mr1_bf16_nax", "ink_attn_decode_mr2_bf16_nax", "ink_attn_decode_mr4_bf16_nax",
             "ink_attn_decode_mr8_bf16_nax", "ink_attn_decode_mr16_bf16_nax", "ink_attn_decode_mr16_bf16_nax_tree"},
            {"ink_attn_decode_mr1_bf16_nax_w8c256", "ink_attn_decode_mr2_bf16_nax_w8c256", "ink_attn_decode_mr4_bf16_nax_w8c256",
             "ink_attn_decode_mr8_bf16_nax_w8c256", "ink_attn_decode_mr16_bf16_nax_w8c256", "ink_attn_decode_mr16_bf16_nax_tree_w8c256"},
        };
        for (uint32_t m = 0; m < 2u; ++m) {
            for (uint32_t s_i = 0; s_i < 6u; ++s_i) {
                ATTN_TRY(device.get_pipeline(kBf16NaxNames[m][s_i], &pso_decode_bf16_nax_[m][s_i]));
            }
        }
        static const char* const kBf16NaxV13W4c512[6] = {
            "ink_attn_decode_mr1_bf16_nax_v13_w4c512", "ink_attn_decode_mr2_bf16_nax_v13_w4c512",
            "ink_attn_decode_mr2g_bf16_nax_v13_w4c512", "ink_attn_decode_mr8_bf16_nax_v13_w4c512",
            "ink_attn_decode_mr16_bf16_nax_v13_w4c512", "ink_attn_decode_mr16_bf16_nax_tree_v13_w4c512",
        };
        static const char* const kBf16NaxV13W4c1024[7] = {
            "ink_attn_decode_mr1_bf16_nax_v13_w4c1024", "ink_attn_decode_mr2_bf16_nax_v13_w4c1024",
            "ink_attn_decode_mr4_bf16_nax_v13_w4c1024", "ink_attn_decode_mr8_bf16_nax_v13_w4c1024",
            "ink_attn_decode_mr16_bf16_nax_v13_w4c1024", "ink_attn_decode_mr16_bf16_nax_tree_v13_w4c1024",
            "ink_attn_decode_mr5_bf16_nax_v13_w4c1024",
        };
        for (uint32_t s_i = 0; s_i < 6u; ++s_i) {
            ATTN_TRY(device.get_pipeline(kBf16NaxV13W4c512[s_i], &pso_decode_bf16_nax_v13_w4c512_[s_i]));
        }
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2g_bf16_nax_v13_w8c256", &pso_decode_bf16_nax_v13_w8c256_mr2g_));
        for (uint32_t s_i = 0; s_i < 7u; ++s_i) {
            ATTN_TRY(device.get_pipeline(kBf16NaxV13W4c1024[s_i], &pso_decode_bf16_nax_v13_w4c1024_[s_i]));
        }
        // v0.14.0 Target 2: BF16 c=1 SWA w4c128 + Full w4c512/w4c1024 winners (strict 0-bit-diff R=1..16!)
        static const char* const kBf16NaxV14W4c128[5] = {
            "ink_attn_decode_mr1_bf16_nax_v14_w4c128", "ink_attn_decode_mr1g_bf16_nax_v14_w4c128",
            "ink_attn_decode_mr2g_bf16_nax_v14_w4c128",
            "ink_attn_decode_mr16_bf16_nax_v14_w4c128", "ink_attn_decode_mr16_bf16_nax_tree_v14_w4c128",
        };
        for (uint32_t s_i = 0; s_i < 5u; ++s_i) {
            ATTN_TRY(device.get_pipeline(kBf16NaxV14W4c128[s_i], &pso_decode_bf16_nax_v14_w4c128_[s_i]));
        }
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_bf16_nax_v14p_w4c512", &pso_decode_bf16_nax_v14p_w4c512_mr1_));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2g_bf16_nax_v14_w4c512", &pso_decode_bf16_nax_v14_w4c512_mr2g_));
    }
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_quant", &pso_decode_mr4_quant_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_quant_tree", &pso_decode_mr4_quant_tree_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr8_quant", &pso_decode_mr8_quant_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr8_quant_tree", &pso_decode_mr8_quant_tree_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_m1_g3_batch", &pso_decode_m1_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_g3_batch", &pso_decode_mr2_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_g3_batch", &pso_decode_mr3_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_g3_batch", &pso_decode_mr4_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch", &pso_decode_mr6_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_m1_g3_batch_sk", &pso_decode_m1_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_g3_batch_sk", &pso_decode_mr2_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_g3_batch_sk", &pso_decode_mr3_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_g3_batch_sk", &pso_decode_mr4_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_sk", &pso_decode_mr6_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_g3_batch_simt", &pso_decode_mr2_g3_batch_simt_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_m1_wht_g3_batch", &pso_decode_m1_wht_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_wht_g3_batch", &pso_decode_mr2_wht_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_wht_g3_batch", &pso_decode_mr3_wht_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_wht_g3_batch", &pso_decode_mr4_wht_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_wht_g3_batch", &pso_decode_mr6_wht_g3_batch_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_m1_wht_g3_batch_sk", &pso_decode_m1_wht_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_wht_g3_batch_sk", &pso_decode_mr2_wht_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_wht_g3_batch_sk", &pso_decode_mr3_wht_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_wht_g3_batch_sk", &pso_decode_mr4_wht_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_wht_g3_batch_sk", &pso_decode_mr6_wht_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_whtq4_g3_batch_sk", &pso_decode_mr1_whtq4_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_whtq4_g3_batch_sk", &pso_decode_mr2_whtq4_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_whtq4_g3_batch_sk", &pso_decode_mr3_whtq4_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_whtq4_g3_batch_sk", &pso_decode_mr4_whtq4_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_whtq4_g3_batch_sk", &pso_decode_mr6_whtq4_g3_batch_sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_g3_batch_v12",    &pso_decode_bf16_batch_v12_[0]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_g3_batch_v12",    &pso_decode_bf16_batch_v12_[1]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_g3_batch_v12",    &pso_decode_bf16_batch_v12_[2]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_g3_batch_v12",    &pso_decode_bf16_batch_v12_[3]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_v12",    &pso_decode_bf16_batch_v12_[4]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_g3_batch_v12_w8", &pso_decode_bf16_batch_v12_w8_[1]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_g3_batch_v12_w8", &pso_decode_bf16_batch_v12_w8_[2]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_g3_batch_v12_w8", &pso_decode_bf16_batch_v12_w8_[3]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_v12_w8", &pso_decode_bf16_batch_v12_w8_[4]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_g3_batch_v12_w2", &pso_decode_bf16_batch_v12_w2_[0]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_g3_batch_v12_w2", &pso_decode_bf16_batch_v12_w2_[1]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_g3_batch_v12_w2", &pso_decode_bf16_batch_v12_w2_[2]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_g3_batch_v12_w2", &pso_decode_bf16_batch_v12_w2_[3]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_v12_w2", &pso_decode_bf16_batch_v12_w2_[4]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_whtq4_g3_batch_v12",    &pso_decode_whtq4_batch_v12_[0]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_whtq4_g3_batch_v12",    &pso_decode_whtq4_batch_v12_[1]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_whtq4_g3_batch_v12",    &pso_decode_whtq4_batch_v12_[2]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_whtq4_g3_batch_v12",    &pso_decode_whtq4_batch_v12_[3]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_whtq4_g3_batch_v12",    &pso_decode_whtq4_batch_v12_[4]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_whtq4_g3_batch_v12_w8", &pso_decode_whtq4_batch_v12_w8_[0]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_whtq4_g3_batch_v12_w8", &pso_decode_whtq4_batch_v12_w8_[1]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_whtq4_g3_batch_v12_w8", &pso_decode_whtq4_batch_v12_w8_[2]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_whtq4_g3_batch_v12_w8", &pso_decode_whtq4_batch_v12_w8_[3]));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_whtq4_g3_batch_v12_w8", &pso_decode_whtq4_batch_v12_w8_[4]));
    // v0.13.0 Target 1A: Lean verified BF16 Batch NAX winners
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_g3_batch_v13_w4",   &pso_decode_bf16_batch_v13_mr1_w4_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_g3_batch_v13_w2",   &pso_decode_bf16_batch_v13_mr5_w2_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_g3_batch_v13_w4",   &pso_decode_bf16_batch_v13_mr5_w4_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_g3_batch_v13_w8",   &pso_decode_bf16_batch_v13_mr5_w8_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_g3_batch_v13_w8sk", &pso_decode_bf16_batch_v13_mr5_w8sk_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_v13_w4",   &pso_decode_bf16_batch_v13_mr6_w4_));
    // v0.13.0 Target 1B: VGPR-Diet High-Occupancy WHT-Q4 Batch NAX
    {
        static const char* const kV13WhtW4[5] = {
            "ink_attn_decode_mr1_whtq4_g3_batch_v13_w4", "ink_attn_decode_mr2_whtq4_g3_batch_v13_w4",
            "ink_attn_decode_mr3_whtq4_g3_batch_v13_w4", "ink_attn_decode_mr4_whtq4_g3_batch_v13_w4",
            "ink_attn_decode_mr5_whtq4_g3_batch_v13_w4",
        };
        static const char* const kV13WhtW8[6] = {
            "ink_attn_decode_mr1_whtq4_g3_batch_v13_w8", "ink_attn_decode_mr2_whtq4_g3_batch_v13_w8",
            "ink_attn_decode_mr3_whtq4_g3_batch_v13_w8", "ink_attn_decode_mr4_whtq4_g3_batch_v13_w8",
            "ink_attn_decode_mr5_whtq4_g3_batch_v13_w8", "ink_attn_decode_mr6_whtq4_g3_batch_v13_w8",
        };
        for (uint32_t i = 0; i < 5u; ++i) ATTN_TRY(device.get_pipeline(kV13WhtW4[i], &pso_decode_whtq4_batch_v13_w4_[i]));
        for (uint32_t i = 0; i < 6u; ++i) ATTN_TRY(device.get_pipeline(kV13WhtW8[i], &pso_decode_whtq4_batch_v13_w8_[i]));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_whtq4_g3_batch_v13_w2rg", &pso_decode_whtq4_batch_v13_w2rg_));
        // v0.14.0 Target 2: Writer Split-K Load-Balanced + HAS_R1-fixed WHT-Q4 Batch NAX
        static const char* const kV14WhtW4[5] = {
            "ink_attn_decode_mr1_whtq4_g3_batch_v14_w4", "ink_attn_decode_mr2_whtq4_g3_batch_v14_w4",
            "ink_attn_decode_mr3_whtq4_g3_batch_v14_w4", "ink_attn_decode_mr4_whtq4_g3_batch_v14_w4",
            "ink_attn_decode_mr5_whtq4_g3_batch_v14_w4",
        };
        for (uint32_t i = 0; i < 5u; ++i) ATTN_TRY(device.get_pipeline(kV14WhtW4[i], &pso_decode_whtq4_batch_v14_w4_[i]));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_whtq4_g3_batch_v14_w8", &pso_decode_whtq4_batch_v14_w8_[0]));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_whtq4_g3_batch_v14_w8", &pso_decode_whtq4_batch_v14_w8_[1]));
    }
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_wht_g3_batch_simt", &pso_decode_mr2_wht_g3_batch_simt_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_wht_g3_batch_simt", &pso_decode_mr3_wht_g3_batch_simt_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_wht_g3_batch_simt", &pso_decode_mr4_wht_g3_batch_simt_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_wht_g3_batch_simt", &pso_decode_mr6_wht_g3_batch_simt_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr2_wht_g3_batch_v090", &pso_decode_mr2_wht_g3_batch_v090_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr3_wht_g3_batch_v090", &pso_decode_mr3_wht_g3_batch_v090_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr4_wht_g3_batch_v090", &pso_decode_mr4_wht_g3_batch_v090_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_wht_g3_batch_v090", &pso_decode_mr6_wht_g3_batch_v090_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr_wht_nax", &pso_decode_mr_wht_nax_));
    ATTN_TRY(device.get_pipeline("ink_attn_decode_mr_wht_nax_tree", &pso_decode_mr_wht_nax_tree_));
    {
        static const char* const kWhtQ4NaxNames[4][8] = {
            {"ink_attn_decode_mr1_whtq4_nax_w4c128", "ink_attn_decode_mr2_whtq4_nax_w4c128", "ink_attn_decode_mr4_whtq4_nax_w4c128",
             "ink_attn_decode_mr8_whtq4_nax_w4c128", "ink_attn_decode_mr16_whtq4_nax_w4c128", "ink_attn_decode_mr16_whtq4_nax_tree_w4c128",
             "ink_attn_decode_mr5_whtq4_nax_w4c128", "ink_attn_decode_mr1g_whtq4_nax_w4c128"},
            {"ink_attn_decode_mr1_whtq4_nax_w8c256", "ink_attn_decode_mr2_whtq4_nax_w8c256", "ink_attn_decode_mr4_whtq4_nax_w8c256",
             "ink_attn_decode_mr8_whtq4_nax_w8c256", "ink_attn_decode_mr16_whtq4_nax_w8c256", "ink_attn_decode_mr16_whtq4_nax_tree_w8c256",
             "ink_attn_decode_mr5_whtq4_nax_w8c256", "ink_attn_decode_mr1g_whtq4_nax_w8c256"},
            {"ink_attn_decode_mr1_whtq4_nax_w4c512", "ink_attn_decode_mr2_whtq4_nax_w4c512", "ink_attn_decode_mr4_whtq4_nax_w4c512",
             "ink_attn_decode_mr8_whtq4_nax_w4c512", "ink_attn_decode_mr16_whtq4_nax_w4c512", "ink_attn_decode_mr16_whtq4_nax_tree_w4c512",
             "ink_attn_decode_mr5_whtq4_nax_w4c512", "ink_attn_decode_mr1g_whtq4_nax_w4c512"},
            {"ink_attn_decode_mr1_whtq4_nax_w4c1024", "ink_attn_decode_mr2_whtq4_nax_w4c1024", "ink_attn_decode_mr4_whtq4_nax_w4c1024",
             "ink_attn_decode_mr8_whtq4_nax_w4c1024", "ink_attn_decode_mr16_whtq4_nax_w4c1024", "ink_attn_decode_mr16_whtq4_nax_tree_w4c1024",
             "ink_attn_decode_mr5_whtq4_nax_w4c1024", "ink_attn_decode_mr1g_whtq4_nax_w4c1024"},
        };
        for (uint32_t m = 0; m < 4u; ++m) {
            for (uint32_t s_i = 0; s_i < 8u; ++s_i) {
                ATTN_TRY(device.get_pipeline(kWhtQ4NaxNames[m][s_i], &pso_decode_whtq4_nax_[m][s_i]));
            }
        }
        static const char* const kWhtQ4NaxV13Names[4][8] = {
            {"ink_attn_decode_mr1_whtq4_nax_v13_w4c128", "ink_attn_decode_mr2_whtq4_nax_v13_w4c128", "ink_attn_decode_mr4_whtq4_nax_v13_w4c128",
             "ink_attn_decode_mr8_whtq4_nax_v13_w4c128", "ink_attn_decode_mr16_whtq4_nax_v13_w4c128", "ink_attn_decode_mr16_whtq4_nax_tree_v13_w4c128",
             "ink_attn_decode_mr5_whtq4_nax_v13_w4c128", "ink_attn_decode_mr1g_whtq4_nax_v13_w4c128"},
            {"ink_attn_decode_mr1_whtq4_nax_v13_w8c256", "ink_attn_decode_mr2_whtq4_nax_v13_w8c256", "ink_attn_decode_mr4_whtq4_nax_v13_w8c256",
             "ink_attn_decode_mr8_whtq4_nax_v13_w8c256", "ink_attn_decode_mr16_whtq4_nax_v13_w8c256", "ink_attn_decode_mr16_whtq4_nax_tree_v13_w8c256",
             "ink_attn_decode_mr5_whtq4_nax_v13_w8c256", "ink_attn_decode_mr1g_whtq4_nax_v13_w8c256"},
            {"ink_attn_decode_mr1_whtq4_nax_v13_w4c512", "ink_attn_decode_mr2_whtq4_nax_v13_w4c512", "ink_attn_decode_mr4_whtq4_nax_v13_w4c512",
             "ink_attn_decode_mr8_whtq4_nax_v13_w4c512", "ink_attn_decode_mr16_whtq4_nax_v13_w4c512", "ink_attn_decode_mr16_whtq4_nax_tree_v13_w4c512",
             "ink_attn_decode_mr5_whtq4_nax_v13_w4c512", "ink_attn_decode_mr1g_whtq4_nax_v13_w4c512"},
            {"ink_attn_decode_mr1_whtq4_nax_v13_w4c1024", "ink_attn_decode_mr2_whtq4_nax_v13_w4c1024", "ink_attn_decode_mr4_whtq4_nax_v13_w4c1024",
             "ink_attn_decode_mr8_whtq4_nax_v13_w4c1024", "ink_attn_decode_mr16_whtq4_nax_v13_w4c1024", "ink_attn_decode_mr16_whtq4_nax_tree_v13_w4c1024",
             "ink_attn_decode_mr5_whtq4_nax_v13_w4c1024", "ink_attn_decode_mr1g_whtq4_nax_v13_w4c1024"},
        };
        for (uint32_t m = 0; m < 4u; ++m) {
            for (uint32_t s_i = 0; s_i < 8u; ++s_i) {
                ATTN_TRY(device.get_pipeline(kWhtQ4NaxV13Names[m][s_i], &pso_decode_whtq4_nax_v13_[m][s_i]));
            }
        }
        // v0.14.0 Target 2: Deferred b_bias + EP_B=3 + 1-barrier Scope 2 WHT-Q4 c=1 NAX
        static const char* const kWhtV14C128[4] = {
            "ink_attn_decode_mr1_whtq4_nax_v14_w4c128", "ink_attn_decode_mr1g_whtq4_nax_v14_w4c128",
            "ink_attn_decode_mr16_whtq4_nax_v14_w4c128", "ink_attn_decode_mr16_whtq4_nax_tree_v14_w4c128",
        };
        static const char* const kWhtV14C256[4] = {
            "ink_attn_decode_mr1_whtq4_nax_v14_w8c256", "ink_attn_decode_mr2g_whtq4_nax_v14_w8c256",
            "ink_attn_decode_mr16_whtq4_nax_v14_w8c256", "ink_attn_decode_mr16_whtq4_nax_tree_v14_w8c256",
        };
        static const char* const kWhtV14C512[4] = {
            "ink_attn_decode_mr1_whtq4_nax_v14_w4c512", "ink_attn_decode_mr2g_whtq4_nax_v14_w4c512",
            "ink_attn_decode_mr16_whtq4_nax_v14_w4c512", "ink_attn_decode_mr16_whtq4_nax_tree_v14_w4c512",
        };
        static const char* const kWhtV14C1024[7] = {
            "ink_attn_decode_mr1_whtq4_nax_v14_w4c1024", "ink_attn_decode_mr2g_whtq4_nax_v14_w4c1024",
            "ink_attn_decode_mr4_whtq4_nax_v14_w4c1024", "ink_attn_decode_mr5_whtq4_nax_v14_w4c1024",
            "ink_attn_decode_mr8_whtq4_nax_v14_w4c1024", "ink_attn_decode_mr16_whtq4_nax_v14_w4c1024",
            "ink_attn_decode_mr16_whtq4_nax_tree_v14_w4c1024",
        };
        for (uint32_t i = 0; i < 4u; ++i) {
            ATTN_TRY(device.get_pipeline(kWhtV14C128[i], &pso_decode_whtq4_nax_v14_w4c128_[i]));
            ATTN_TRY(device.get_pipeline(kWhtV14C256[i], &pso_decode_whtq4_nax_v14_w8c256_[i]));
            ATTN_TRY(device.get_pipeline(kWhtV14C512[i], &pso_decode_whtq4_nax_v14_w4c512_[i]));
        }
        for (uint32_t i = 0; i < 7u; ++i) {
            ATTN_TRY(device.get_pipeline(kWhtV14C1024[i], &pso_decode_whtq4_nax_v14_w4c1024_[i]));
        }
        // v0.15.0 Target 2: Proven BF16 & WHT-Q4 Batch NAX + c=1 32K WHT-Q4 & 4K/16K BF16 NAX winners ONLY
        static const char* const kBfBatchV15W2[3] = {
            "ink_attn_decode_mr2_g3_batch_v15_w2",
            "ink_attn_decode_mr3_g3_batch_v15_w2",
            "ink_attn_decode_mr4_g3_batch_v15_w2",
        };
        for (uint32_t i = 0; i < 3u; ++i) {
            ATTN_TRY(device.get_pipeline(kBfBatchV15W2[i], &pso_decode_bf16_batch_v15_w2_[i]));
        }
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_g3_batch_v15p_w2", &pso_decode_bf16_batch_v15p_w2_mr5_));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_g3_batch_v15p_w4", &pso_decode_bf16_batch_v15p_w4_mr1_));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_g3_batch_v15p_w4", &pso_decode_bf16_batch_v15p_w4_mr5_));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_v15p_w4", &pso_decode_bf16_batch_v15p_w4_mr6_));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_whtq4_g3_batch_v15_w8", &pso_decode_whtq4_batch_v15_w8_mr6_));

        static const char* const kWhtV15C2048[7] = {
            "ink_attn_decode_mr1_whtq4_nax_v15_w4c2048", "ink_attn_decode_mr2_whtq4_nax_v15_w4c2048",
            "ink_attn_decode_mr4_whtq4_nax_v15_w4c2048", "ink_attn_decode_mr5_whtq4_nax_v15_w4c2048",
            "ink_attn_decode_mr8_whtq4_nax_v15_w4c2048", "ink_attn_decode_mr16_whtq4_nax_v15_w4c2048",
            "ink_attn_decode_mr16_whtq4_nax_tree_v15_w4c2048",
        };
        for (uint32_t i = 0; i < 7u; ++i) {
            ATTN_TRY(device.get_pipeline(kWhtV15C2048[i], &pso_decode_whtq4_nax_v15_w4c2048_[i]));
        }
        static const char* const kBfV15C128[5] = {
            "ink_attn_decode_mr1_bf16_nax_v15_w4c128", "ink_attn_decode_mr1g_bf16_nax_v15_w4c128",
            "ink_attn_decode_mr2g_bf16_nax_v15_w4c128", "ink_attn_decode_mr16_bf16_nax_v15_w4c128",
            "ink_attn_decode_mr16_bf16_nax_tree_v15_w4c128",
        };
        static const char* const kBfV15C512[5] = {
            "ink_attn_decode_mr1_bf16_nax_v15_w4c512", "ink_attn_decode_mr2g_bf16_nax_v15_w4c512",
            "ink_attn_decode_mr8_bf16_nax_v15_w4c512", "ink_attn_decode_mr16_bf16_nax_v15_w4c512",
            "ink_attn_decode_mr16_bf16_nax_tree_v15_w4c512",
        };
        static const char* const kBfV15C1024[6] = {
            "ink_attn_decode_mr1_bf16_nax_v15_w4c1024", "ink_attn_decode_mr2g_bf16_nax_v15_w4c1024",
            "ink_attn_decode_mr5_bf16_nax_v15_w4c1024", "ink_attn_decode_mr8_bf16_nax_v15_w4c1024",
            "ink_attn_decode_mr16_bf16_nax_v15_w4c1024", "ink_attn_decode_mr16_bf16_nax_tree_v15_w4c1024",
        };
        for (uint32_t i = 0; i < 5u; ++i) {
            ATTN_TRY(device.get_pipeline(kBfV15C128[i], &pso_decode_bf16_nax_v15_w4c128_[i]));
            ATTN_TRY(device.get_pipeline(kBfV15C512[i], &pso_decode_bf16_nax_v15_w4c512_[i]));
        }
        for (uint32_t i = 0; i < 6u; ++i) ATTN_TRY(device.get_pipeline(kBfV15C1024[i], &pso_decode_bf16_nax_v15_w4c1024_[i]));
        // v0.16.0 Target 2: Proven BF16 Batch mr6 + 40-Core Wave-Aligned c=1 16K/32K NAX winners
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_v16p_w4",       &pso_decode_bf16_batch_v16p_w4_mr6_));
        static const char* const kWhtV16C1664[7] = {
            "ink_attn_decode_mr1_whtq4_nax_v16_w4c1664", "ink_attn_decode_mr2_whtq4_nax_v16_w4c1664",
            "ink_attn_decode_mr4_whtq4_nax_v16_w4c1664", "ink_attn_decode_mr5_whtq4_nax_v16_w4c1664",
            "ink_attn_decode_mr8_whtq4_nax_v16_w4c1664", "ink_attn_decode_mr16_whtq4_nax_v16_w4c1664",
            "ink_attn_decode_mr16_whtq4_nax_tree_v16_w4c1664",
        };
        static const char* const kWhtV16C1152[7] = {
            "ink_attn_decode_mr1_whtq4_nax_v16_w4c1152", "ink_attn_decode_mr2_whtq4_nax_v16_w4c1152",
            "ink_attn_decode_mr4_whtq4_nax_v16_w4c1152", "ink_attn_decode_mr5_whtq4_nax_v16_w4c1152",
            "ink_attn_decode_mr8_whtq4_nax_v16_w4c1152", "ink_attn_decode_mr16_whtq4_nax_v16_w4c1152",
            "ink_attn_decode_mr16_whtq4_nax_tree_v16_w4c1152",
        };
        for (uint32_t i = 0; i < 7u; ++i) {
            ATTN_TRY(device.get_pipeline(kWhtV16C1664[i], &pso_decode_whtq4_nax_v16_w4c1664_[i]));
            ATTN_TRY(device.get_pipeline(kWhtV16C1152[i], &pso_decode_whtq4_nax_v16_w4c1152_[i]));
        }
        static const char* const kBfV16C1792[6] = {
            "ink_attn_decode_mr1_bf16_nax_v16_w4c1792", "ink_attn_decode_mr2g_bf16_nax_v16_w4c1792",
            "ink_attn_decode_mr5_bf16_nax_v16_w4c1792", "ink_attn_decode_mr8_bf16_nax_v16_w4c1792",
            "ink_attn_decode_mr16_bf16_nax_v16_w4c1792", "ink_attn_decode_mr16_bf16_nax_tree_v16_w4c1792",
        };
        for (uint32_t i = 0; i < 6u; ++i) {
            ATTN_TRY(device.get_pipeline(kBfV16C1792[i], &pso_decode_bf16_nax_v16_w4c1792_[i]));
        }
    }
    ATTN_TRY(device.get_pipeline("ink_tree_commit_compact", &pso_tree_commit_compact_));

    // attn_prefill_nax.metal
    ATTN_TRY(device.get_pipeline("ink_prefill_prologue", &pso_prefill_prologue_));
    ATTN_TRY(device.get_pipeline("ink_prefill_prologue_v2", &pso_prefill_prologue_v2_));
    ATTN_TRY(device.get_pipeline("ink_prefill_kv_stage", &pso_prefill_kv_stage_));
    ATTN_TRY(device.get_pipeline("ink_prefill_kv_write", &pso_prefill_kv_write_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_nax_s6", &pso_prefill_nax_s6_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_nax_s12", &pso_prefill_nax_s12_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_nax_s6_direct", &pso_prefill_nax_s6_direct_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_nax_s12_direct", &pso_prefill_nax_s12_direct_));
    ATTN_TRY(device.get_pipeline("ink_prefill_splitk_comb", &pso_prefill_splitk_comb_));
    ATTN_TRY(device.get_pipeline("ink_prefill_int8_prep_k", &pso_prefill_int8_prep_k_));
    ATTN_TRY(device.get_pipeline("ink_prefill_int8_prep_q", &pso_prefill_int8_prep_q_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax", &pso_prefill_int8_nax_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_direct", &pso_prefill_int8_nax_direct_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_s6_direct", &pso_prefill_int8_nax_s6_direct_));
    ATTN_TRY(device.get_pipeline("ink_prefill_prologue_swa_fp16", &pso_prefill_prologue_swa_fp16_));
    ATTN_TRY(device.get_pipeline("ink_prefill_prologue_swa_bf16", &pso_prefill_prologue_swa_bf16_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_fp16_s6", &pso_prefill_swa_fp16_s6_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_fp16_s6", &pso_prefill_full_fp16_s6_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_fp16_f32_s6", &pso_prefill_swa_fp16_f32_s6_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_bf16_s6", &pso_prefill_swa_bf16_s6_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_hist", &pso_prefill_int8_nax_hist_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_local", &pso_prefill_int8_nax_local_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_s6_v2", &pso_prefill_int8_nax_s6_v2_));
    ATTN_TRY(device.get_pipeline("ink_ctrl_down_dequant", &pso_ctrl_down_dequant_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct_v2", &pso_loop_down_nax_direct_v2_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct_v2_bm16", &pso_loop_down_nax_direct_v2_bm16_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct_v3", &pso_loop_down_nax_direct_v3_));
    ATTN_TRY(device.get_pipeline("ink_loop_gf_y_nax_v4", &pso_loop_gf_y_nax_v4_));
    ATTN_TRY(device.get_pipeline("ink_loop_norm_y_half", &pso_loop_norm_y_half_));
    ATTN_TRY(device.get_pipeline("ink_loop_norm_route_nax_topk", &pso_loop_norm_route_nax_topk_));
    ATTN_TRY(device.get_pipeline("ink_vp_dequant_nvfp4_to_bf16", &pso_vp_dequant_nvfp4_to_bf16_));
    ATTN_TRY(device.get_pipeline("ink_vp_inproj_main_dq_bf_128x128", &pso_vp_inproj_main_dq_bf_128x128_));
    ATTN_TRY(device.get_pipeline("ink_vp_inproj_aux_nax", &pso_vp_inproj_aux_nax_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct_v4", &pso_loop_down_nax_direct_v4_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct_v4_s2", &pso_loop_down_nax_direct_v4_s2_));
    ATTN_TRY(device.get_pipeline("ink_vp_dequant_fp8_to_bf16", &pso_vp_dequant_fp8_to_bf16_));
    ATTN_TRY(device.get_pipeline("ink_vp_dequant_p12_to_bf16", &pso_vp_dequant_p12_to_bf16_));
    ATTN_TRY(device.get_pipeline("ink_vp_inproj_unified_dq_bf_128x128", &pso_vp_inproj_unified_dq_bf_128x128_));
    ATTN_TRY(device.get_pipeline("ink_prefill_prologue_swa_bf16_quant", &pso_prefill_prologue_swa_bf16_quant_));
    ATTN_TRY(device.get_pipeline("ink_prefill_v_hist_stage", &pso_prefill_v_hist_stage_));
    ATTN_TRY(device.get_pipeline("ink_wo_dequant_fp8_raw_to_bf16", &pso_wo_dequant_fp8_raw_to_bf16_));
    ATTN_TRY(device.get_pipeline("ink_wo_dq_bf_128x128", &pso_wo_dq_bf_128x128_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_fp16_f32_s6_v11", &pso_prefill_swa_fp16_f32_s6_v11_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_fp16_s6_v11", &pso_prefill_full_fp16_s6_v11_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_hist_pv128", &pso_prefill_int8_nax_hist_pv128_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_s6_v2_pv128", &pso_prefill_int8_nax_s6_v2_pv128_));
    ATTN_TRY(device.get_pipeline("ink_wo_dequant_fp8_raw_flat_to_bf16", &pso_wo_dequant_fp8_raw_flat_to_bf16_));
    ATTN_TRY(device.get_pipeline("ink_vp_dequant_fp8_flat_to_bf16", &pso_vp_dequant_fp8_flat_to_bf16_));
    ATTN_TRY(device.get_pipeline("ink_wo_dq_bf_64x128", &pso_wo_dq_bf_64x128_));
    ATTN_TRY(device.get_pipeline("ink_vp_inproj_main_dq_bf_128x128_v11", &pso_vp_inproj_main_dq_bf_128x128_v11_));
    ATTN_TRY(device.get_pipeline("ink_vp_inproj_aux_dq_bf", &pso_vp_inproj_aux_dq_bf_));
    ATTN_TRY(device.get_pipeline("ink_loop_down_nax_direct_v5", &pso_loop_down_nax_direct_v5_));
    ATTN_TRY(device.get_pipeline("ink_prefill_prologue_batch_v12", &pso_prefill_prologue_batch_v12_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_batch_v12", &pso_prefill_swa_batch_v12_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_batch_v12", &pso_prefill_full_batch_v12_));
    ATTN_TRY(device.get_pipeline("ink_prefill_kv_write_batch_v12", &pso_prefill_kv_write_batch_v12_));
    // v0.13.0 Target 3: Full pos0>0 FP32 Single-Stream & Packed Prefill NAX
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_batch_v13_f32", &pso_prefill_full_batch_v13_f32_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_f32_s6_v13",    &pso_prefill_full_f32_s6_v13_));
    // v0.14.0 Target 3: Prefill Attention (`6.1KB str32` SWA + `0B shuf` Full, single & packed),
    //                   Specialized `ConvNextMix Base`, Scaled NVFP4 + Direct-Store `64x128` InProj
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_v14_str32",       &pso_prefill_swa_v14_str32_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_v14_shuf",       &pso_prefill_full_v14_shuf_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_v14_f32",        &pso_prefill_full_v14_f32_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_batch_v14_str32", &pso_prefill_swa_batch_v14_str32_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_batch_v14_shuf", &pso_prefill_full_batch_v14_shuf_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_batch_v14_f32",  &pso_prefill_full_batch_v14_f32_));
    ATTN_TRY(device.get_pipeline("ink_conv_next_mix_v14_base_q1",        &pso_conv_next_mix_v14_base_q1_));
    ATTN_TRY(device.get_pipeline("ink_conv_next_mix_v14_base_q3",        &pso_conv_next_mix_v14_base_q3_));
    ATTN_TRY(device.get_pipeline("ink_vp_dequant_nvfp4_scaled_to_bf16",  &pso_vp_dequant_nvfp4_scaled_to_bf16_));
    ATTN_TRY(device.get_pipeline("ink_vp_inproj_main_dq_bf_64x128_v14",  &pso_vp_inproj_main_dq_bf_64x128_v14_));
    // v0.15.0 Target 3: Proven INT8-QK Full Prefill & Scalar-Register Block-Cached ConvNextMix / MixRoutePart
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_hist_v15",   &pso_prefill_int8_nax_hist_v15_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_local_v15",  &pso_prefill_int8_nax_local_v15_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_s6_v2_v15",  &pso_prefill_int8_nax_s6_v2_v15_));
    ATTN_TRY(device.get_pipeline("ink_conv_next_mix_v15_base_q1",        &pso_conv_next_mix_v15_base_q1_));
    ATTN_TRY(device.get_pipeline("ink_mix_route_part_v15_base",          &pso_mix_route_part_v15_base_));
    ATTN_TRY(device.get_pipeline("ink_mix_route_part_v15_loop",          &pso_mix_route_part_v15_loop_));
    // v0.16.0 Target 3: Zero-SRAM BQ=64 INT8-QK Hist NAX + Loop ConvNextMix Specialization (strict 0-bit-diff!)
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_int8_nax_hist_v16_bq64", &pso_prefill_int8_nax_hist_v16_bq64_));
    ATTN_TRY(device.get_pipeline("ink_conv_next_mix_v16_loop_q1",           &pso_conv_next_mix_v16_loop_q1_));
    ATTN_TRY(device.get_pipeline("ink_conv_next_mix_v16_loop_q3",           &pso_conv_next_mix_v16_loop_q3_));
    // v0.17.0 Target 1: Proven WHT-Q4 c=1 Zero-Shuffle Bank-Free TGDeq32 K+V + SWA Tree2/Short Winners
    {
        static constexpr const char* kRegTag[4] = {"w4c1152", "w4c1280", "w4c2304", "w4c1920"};
        static constexpr const char* kSlotPfx[7] = {
            "ink_attn_decode_mr1_whtq4_nax_v17_",
            "ink_attn_decode_mr2_whtq4_nax_v17_",
            "ink_attn_decode_mr4_whtq4_nax_v17_",
            "ink_attn_decode_mr5_whtq4_nax_v17_",
            "ink_attn_decode_mr8_whtq4_nax_v17_",
            "ink_attn_decode_mr16_whtq4_nax_v17_",
            "ink_attn_decode_mr16_whtq4_nax_tree_v17_",
        };
        for (int r = 0; r < 4; ++r) {
            for (int s_i = 0; s_i < 7; ++s_i) {
                std::string kname = std::string(kSlotPfx[s_i]) + kRegTag[r];
                ATTN_TRY(device.get_pipeline(kname.c_str(), &pso_decode_whtq4_nax_v17_full_[r][s_i]));
            }
        }
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1_whtq4_nax_v17_w4c128",   &pso_decode_whtq4_nax_v17_swa_short_[0]));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr1g_whtq4_nax_v17_w4c128",  &pso_decode_whtq4_nax_v17_swa_short_[1]));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr16_whtq4_nax_v17_w4c128",  &pso_decode_whtq4_nax_v17_swa_short_[2]));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_tree2_whtq4_nax_v17_w4c128", &pso_decode_whtq4_nax_v17_swa_tree2_));
    }
    // v0.17.0 Target 2: Proven BF16 & WHT-Q4 Batch NAX Winners (FULL F32-O!)
    {
        const char* bf_p4[3] = {
            "ink_attn_decode_mr3_g3_batch_v17p_w4_il",
            "ink_attn_decode_mr4_g3_batch_v17p_w4_il",
            "ink_attn_decode_mr5_g3_batch_v17p_w4_il",
        };
        for (int i = 0; i < 3; ++i) {
            ATTN_TRY(device.get_pipeline(bf_p4[i], &pso_decode_bf16_batch_v17p_w4_il_[i]));
        }
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr5_g3_batch_v17s_w2_il",    &pso_decode_bf16_batch_v17s_w2_il_mr5_));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_g3_batch_v17p_w4_il",    &pso_decode_bf16_batch_v17p_w4_mr6_il_));
        ATTN_TRY(device.get_pipeline("ink_attn_decode_mr6_whtq4_g3_batch_v17_w4",  &pso_decode_whtq4_batch_v17_w4_mr6_));
    }
    // v0.17.0 Target 3: R=2 4-warp (128-thr) fused-norm Unified P12 InProj (`inproj_loop 96d -> 72d`, 0-bit-diff!)
    ATTN_TRY(device.get_pipeline("ink_in_proj_unified_v17_p12_m2", &pso_in_proj_unified_v17_p12_m2_));
    // v0.17.0 Target 4: Prefill Attention Proven 0-bit-exact Winners
    ATTN_TRY(device.get_pipeline("ink_prefill_v_hist_stage_v17",         &pso_prefill_v_hist_stage_v17_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_v17_str32",       &pso_prefill_swa_v17_str32_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_swa_batch_v17_str32", &pso_prefill_swa_batch_v17_str32_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_v17_shuf",       &pso_prefill_full_v17_shuf_));
    ATTN_TRY(device.get_pipeline("ink_attn_prefill_full_batch_v17_shuf", &pso_prefill_full_batch_v17_shuf_));

    if (std::getenv("DYNAMO_NO_V070_PREFILL") != nullptr) v070_prefill_opt_ = false;
    if (const char* e = std::getenv("DYNAMO_PREFILL_SWA_MODE")) v070_swa_mode_ = std::atoi(e);
    if (const char* e = std::getenv("DYNAMO_PREFILL_INT8_MODE")) v070_int8_mode_ = std::atoi(e);
    if (std::getenv("DYNAMO_NO_V080_PREFILL_LOOP") != nullptr) v080_prefill_loop_opt_ = false;
    if (std::getenv("DYNAMO_NO_V080_R8_LOOP") != nullptr) v080_r8_loop_opt_ = false;
    if (std::getenv("DYNAMO_NO_V080_WHT_BATCH") != nullptr) v080_wht_batch_opt_ = false;
    if (std::getenv("DYNAMO_V080_DOWN_V2") != nullptr) v080_down_v3_ = false;
    if (const char* e = std::getenv("DYNAMO_V080_LOOP_MSG_GX")) {
        const uint32_t v = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
        if (v == 1u || v == 2u || v == 3u || v == 4u || v == 6u || v == 12u) v080_loop_msg_gx_ = v;
    }
    if (const char* e = std::getenv("DYNAMO_V080_LOOP_MSG_ROWS")) {
        const uint32_t v = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
        if (v >= 1u && v <= 32u) v080_loop_msg_rows_ = v;
    }
    v080_chunk_s3_sd1_ = env_u32("DYNAMO_V080_CHUNK_S3_SD1", v080_chunk_s3_sd1_);
    v080_chunk_s3_sd3_ = env_u32("DYNAMO_V080_CHUNK_S3_SD3", v080_chunk_s3_sd3_);
    v080_chunk_s1_     = env_u32("DYNAMO_V080_CHUNK_S1",     v080_chunk_s1_);
    if (const char* e = std::getenv("DYNAMO_V080_CHUNK_PRE"))       v080_chunk_pre_       = (std::atoi(e) != 0);
    if (const char* e = std::getenv("DYNAMO_V080_FUSE_NORM_ROUTE")) v080_fuse_norm_route_ = (std::atoi(e) != 0);
    if (std::getenv("DYNAMO_NO_V090_PREFILL_OPT") != nullptr) v090_prefill_opt_ = false;
    if (const char* e = std::getenv("DYNAMO_V090_DOWN_MODE")) v090_down_mode_ = std::atoi(e);
    if (std::getenv("DYNAMO_NO_V090_R4_LOOP") != nullptr) v090_r4_loop_opt_ = false;
    if (std::getenv("DYNAMO_NO_V090_ATTN_OPT") != nullptr) v090_attn_opt_ = false;
    if (std::getenv("DYNAMO_NO_V010_WHT_NAX") != nullptr) v010_wht_nax_opt_ = false;
    if (std::getenv("DYNAMO_NO_V010_BF16_NAX") != nullptr) v010_bf16_nax_opt_ = false;
    if (std::getenv("DYNAMO_NO_V010_BF16_BATCH") != nullptr) v010_bf16_batch_opt_ = false;
    if (std::getenv("DYNAMO_NO_V010_PREFILL_OPT") != nullptr) v010_prefill_opt_ = false;
    if (std::getenv("DYNAMO_NO_V011_BF16_SWA_NAX") != nullptr) v011_bf16_swa_nax_opt_ = false;
    if (std::getenv("DYNAMO_NO_V011_BATCH_SPLITK") != nullptr) v011_batch_splitk_opt_ = false;
    if (std::getenv("DYNAMO_NO_V011_WHT_NAX") != nullptr) v011_wht_nax_opt_ = false;
    if (std::getenv("DYNAMO_NO_V011_PREFILL_OPT") != nullptr) v011_prefill_opt_ = false;
    if (std::getenv("DYNAMO_NO_V012_BATCH_ATTN") != nullptr) v012_batch_attn_opt_ = false;
    if (std::getenv("DYNAMO_NO_V012_PACKED_PREFILL") != nullptr) v012_packed_prefill_opt_ = false;
    if (std::getenv("DYNAMO_NO_V012_WHT_SINGLE") != nullptr) v012_wht_single_opt_ = false;
    if (std::getenv("DYNAMO_NO_V012_PREFILL_CHUNK") != nullptr) v012_prefill_chunk_opt_ = false;
    if (std::getenv("DYNAMO_NO_V012_R8_LOOP") != nullptr) v012_r8_loop_opt_ = false;
    if (std::getenv("DYNAMO_NO_V013_BATCH_ATTN") != nullptr) v013_batch_attn_opt_ = false;
    if (std::getenv("DYNAMO_NO_V013_WHT_OPT") != nullptr) v013_wht_opt_ = false;
    if (std::getenv("DYNAMO_NO_V013_PREFILL_ATTN") != nullptr) v013_prefill_attn_opt_ = false;
    if (std::getenv("DYNAMO_NO_V014_LOOP_COLLAPSE") != nullptr) v014_loop_collapse_opt_ = false;
    if (std::getenv("DYNAMO_NO_V014_WHT_OPT") != nullptr) v014_wht_opt_ = false;
    if (std::getenv("DYNAMO_NO_V014_PREFILL_OPT") != nullptr) v014_prefill_opt_ = false;
    if (std::getenv("DYNAMO_NO_V015_LOOP_COLLAPSE") != nullptr) v015_loop_collapse_opt_ = false;
    if (std::getenv("DYNAMO_NO_V015_ATTN_BATCH") != nullptr) v015_attn_batch_opt_ = false;
    if (std::getenv("DYNAMO_NO_V015_WHT_OPT") != nullptr) v015_wht_opt_ = false;
    if (std::getenv("DYNAMO_NO_V015_PREFILL_OPT") != nullptr) v015_prefill_opt_ = false;
    if (std::getenv("DYNAMO_NO_V016_LOOP_COLLAPSE") != nullptr) v016_loop_collapse_opt_ = false;
    if (std::getenv("DYNAMO_NO_V016_ATTN_BATCH") != nullptr) v016_attn_batch_opt_ = false;
    if (std::getenv("DYNAMO_NO_V016_WHT_OPT") != nullptr) v016_wht_opt_ = false;
    if (std::getenv("DYNAMO_NO_V016_PREFILL_OPT") != nullptr) v016_prefill_opt_ = false;
    if (std::getenv("DYNAMO_NO_V017_WHT32K") != nullptr) v017_wht32k_opt_ = false;
    if (std::getenv("DYNAMO_NO_V017_ATTN_BATCH") != nullptr) v017_attn_batch_opt_ = false;
    if (std::getenv("DYNAMO_NO_V017_LOOP_COLLAPSE") != nullptr) v017_loop_collapse_opt_ = false;
    if (std::getenv("DYNAMO_NO_V017_PREFILL_OPT") != nullptr) v017_prefill_opt_ = false;
    if (std::getenv("DYNAMO_NO_V018_PREFILL_OPT") != nullptr) v018_prefill_opt_ = false;

    return Status::Ok();
}

void AttnDispatcher::set_tree_topology(const int8_t parent[16],
                                       const uint32_t pos_lane[16],
                                       const uint32_t ancestor_mask[16],
                                       uint32_t R) {
    clear_tree_topology();
    if (!parent || !pos_lane || !ancestor_mask || R < 2u || R > 16u) {
        return;
    }
    bool non_linear = false;
    for (uint32_t r = 0; r < R; ++r) {
        const int8_t pr = (parent[r] < 0) ? int8_t(-1) : parent[r];
        const uint32_t pb = static_cast<uint32_t>(static_cast<uint8_t>(pr));
        tree_parent_pk_[r >> 2u] |= (pb << ((r & 3u) * 8u));
        tree_pos_lane_[r] = pos_lane[r];
        tree_anc_mask_[r] = ancestor_mask[r] | (1u << r);
        const int8_t lin_pr = (r == 0u) ? int8_t(-1) : static_cast<int8_t>(r - 1u);
        const uint32_t lin_pos = pos_lane[0] + r;
        const uint32_t lin_mask = (1u << (r + 1u)) - 1u;
        if (pr != lin_pr || tree_pos_lane_[r] != lin_pos || tree_anc_mask_[r] != lin_mask) {
            non_linear = true;
        }
    }
    tree_R_ = R;
    tree_active_ = non_linear;
}

void AttnDispatcher::clear_tree_topology() {
    tree_active_ = false;
    tree_R_ = 0u;
    for (uint32_t i = 0; i < 4u; ++i) tree_parent_pk_[i] = 0u;
    for (uint32_t i = 0; i < 16u; ++i) {
        tree_pos_lane_[i] = 0u;
        tree_anc_mask_[i] = 0u;
    }
}

void AttnDispatcher::encode_tree_commit_compact(MetalCommandStream& s, const TreeCommitCompactDispatch& p) {
    if (!p.visits || p.num_visits == 0u || p.win_len == 0u) return;
    const uint32_t L = std::min(p.win_len, 16u);
    uint32_t i0 = L;
    for (uint32_t i = 0; i < L; ++i) {
        if (p.win_lanes[i] != i) {
            i0 = i;
            break;
        }
    }
    // Contiguous trunk win [0, 1, ..., L-1]: KV, scales, hot-64, and all 4 conv rings already hold lanes 0..L-1 in-place!
    if (i0 >= L) return;

    for (uint32_t v0 = 0; v0 < p.num_visits; v0 += attn_abi::kMaxTreeCompactBatch) {
        const uint32_t nb = std::min(attn_abi::kMaxTreeCompactBatch, p.num_visits - v0);
        attn_abi::TreeCompactParams cp{};
        cp.num_visits  = nb;
        cp.pos0        = p.pos0;
        cp.ring_cap    = p.ring_capacity ? p.ring_capacity : (kSlidingWindow + kRingMargin);
        cp.page_tokens = p.page_tokens ? p.page_tokens : kDefaultGlobalPageTokens;
        cp.kv_dtype    = static_cast<uint32_t>(p.kv_dtype);
        cp.i0          = i0;
        cp.win_len     = L;
        for (uint32_t i = 0; i < L; ++i) cp.win_lanes[i] = p.win_lanes[i];

        const uint64_t kv_row_b  = uint64_t(kNumKVHeads * kHeadDim) * sizeof(uint16_t);
        const uint64_t hid_row_b = uint64_t(kHiddenSize) * sizeof(uint16_t);
        for (uint32_t bi = 0; bi < nb; ++bi) {
            const TreeCompactVisit& src = p.visits[v0 + bi];
            attn_abi::TreeCompactVisitGpu& dst = cp.visits[bi];
            dst.kv_cache_k     = src.kv_cache_k.valid()     ? src.kv_cache_k.gpu_addr     : 0ull;
            dst.kv_cache_v     = src.kv_cache_v.valid()     ? src.kv_cache_v.gpu_addr     : 0ull;
            dst.kv_scales_k    = src.kv_scales_k.valid()    ? src.kv_scales_k.gpu_addr    : 0ull;
            dst.kv_scales_v    = src.kv_scales_v.valid()    ? src.kv_scales_v.gpu_addr    : 0ull;
            dst.kv_hot_bf16    = src.kv_hot_bf16.valid()    ? src.kv_hot_bf16.gpu_addr    : 0ull;
            dst.page_table     = src.page_table.valid()     ? src.page_table.gpu_addr     : 0ull;
            dst.conv_ring_k    = src.conv_ring_k.valid()    ? src.conv_ring_k.gpu_addr    : 0ull;
            dst.conv_ring_v    = src.conv_ring_v.valid()    ? src.conv_ring_v.gpu_addr    : 0ull;
            dst.conv_ring_attn = src.conv_ring_attn.valid() ? src.conv_ring_attn.gpu_addr : 0ull;
            dst.conv_ring_mlp  = src.conv_ring_mlp.valid()  ? src.conv_ring_mlp.gpu_addr  : 0ull;

            dst.conv_rr_kv   = (src.conv_ring_k.size >= 3ull * kv_row_b)
                                 ? uint32_t(src.conv_ring_k.size / kv_row_b) : kConvRingRows;
            dst.conv_rr_attn = (src.conv_ring_attn.size >= 3ull * hid_row_b)
                                 ? uint32_t(src.conv_ring_attn.size / hid_row_b) : kConvRingRows;
            dst.conv_rr_mlp  = (src.conv_ring_mlp.size >= 3ull * hid_row_b)
                                 ? uint32_t(src.conv_ring_mlp.size / hid_row_b) : kConvRingRows;

            const bool has_kv = src.kv_cache_k.valid() && src.kv_cache_v.valid() &&
                                (!src.is_full_visit || src.page_table.valid());
            dst.flags = (src.is_full_visit ? 1u : 0u) |
                        (src.kv_hot_bf16.valid() ? 2u : 0u) |
                        (has_kv ? 4u : 0u) |
                        (src.conv_ring_k.valid() ? 8u : 0u) |
                        (src.conv_ring_v.valid() ? 16u : 0u) |
                        (src.conv_ring_attn.valid() ? 32u : 0u) |
                        (src.conv_ring_mlp.valid() ? 64u : 0u);
        }
        s.dispatch_threadgroups(pso_tree_commit_compact_, 12u, nb, 1u,
                                256u, 1u, 1u, nullptr, 0u, &cp, sizeof(cp));
        if (v0 + nb < p.num_visits) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }
}

uint64_t AttnDispatcher::loop_par_need(uint32_t S, uint32_t R) {
    const uint32_t D = kHiddenSize;
    const uint32_t ntx = ceil_div(D, 32u); // 72 coalesced 256-thread TGs per stream (100% 32-warp occupancy!)
    return align_up(uint64_t(S) * R * (2u * D) * sizeof(uint16_t)) +   // pair
           align_up(uint64_t(S) * R * 64u * sizeof(uint16_t)) +         // h
           align_up(uint64_t(S) * R * D * sizeof(float)) +              // y
           align_up(uint64_t(S) * R * ntx * sizeof(float));             // ss partials
}

uint64_t AttnDispatcher::loop_nax_need(uint32_t S, uint32_t T) {
    const uint32_t D = kHiddenSize;
    const uint32_t bt = std::min<uint32_t>(T, kLoopNaxChunkRows);
    return align_up(uint64_t(S) * bt * (2u * D) * sizeof(uint16_t)) +  // pair
           align_up(uint64_t(S) * bt * 64u * sizeof(uint16_t)) +        // h
           align_up(uint64_t(S) * bt * D * sizeof(float));              // y
}

bool AttnDispatcher::loop_par_ok(uint32_t S, uint32_t R, const QuantWeightView* down, const QuantWeightView* gain,
                                 const QuantWeightView* forget) const {
    static const bool kLegacy = (std::getenv("DYNAMO_LOOP_LEGACY") != nullptr);
    if (kLegacy || R == 0u || R > 16u || S == 0u || S > 3u) return false;
    for (uint32_t st = 0; st < S; ++st) {
        if (down[st].quant_kind != down[0].quant_kind || gain[st].quant_kind != gain[0].quant_kind ||
            forget[st].quant_kind != forget[0].quant_kind) return false;
    }
    auto ctrl_ok = [](QuantKind q) {
        return q == QuantKind::None || q == QuantKind::P12_Lossless || q == QuantKind::FP8_PerRow;
    };
    return ctrl_ok(down[0].quant_kind) && ctrl_ok(gain[0].quant_kind) && ctrl_ok(forget[0].quant_kind);
}

bool AttnDispatcher::loop_nax_ok(uint32_t S, uint32_t T, bool exact_rows, const QuantWeightView* down,
                                 const QuantWeightView* gain, const QuantWeightView* forget) const {
    static const bool kLegacy = (std::getenv("DYNAMO_LOOP_LEGACY") != nullptr);
    if (kLegacy || exact_rows || T < 8u || S == 0u || S > 3u) return false;
    for (uint32_t st = 0; st < S; ++st) {
        if (down[st].quant_kind != down[0].quant_kind || gain[st].quant_kind != gain[0].quant_kind ||
            forget[st].quant_kind != forget[0].quant_kind) return false;
    }
    auto ctrl_ok = [](QuantKind q) {
        return q == QuantKind::None || q == QuantKind::P12_Lossless || q == QuantKind::FP8_PerRow;
    };
    return ctrl_ok(down[0].quant_kind) && ctrl_ok(gain[0].quant_kind) && ctrl_ok(forget[0].quant_kind);
}

void AttnDispatcher::encode_loop_gf_only(MetalCommandStream& s, uint64_t& off, uint32_t slot, uint32_t S, uint32_t Sd, uint32_t R,
                                         const BufferView& dest_f32, const BufferView& msgs, const BufferView& h_buf,
                                         const QuantWeightView* gain, const QuantWeightView* forget,
                                         const BufferView* norm_w, const BufferView* out_x,
                                         bool skip_norm_tail,
                                         BufferView* out_y_view,
                                         BufferView* out_ss_view) {
    const uint32_t D = kHiddenSize;
    const uint32_t n_ss = ceil_div(D, 32u); // 72 partial sums per stream
    const uint32_t ntx  = n_ss;
    const uint64_t y_bytes  = align_up(uint64_t(S) * R * D * sizeof(float));
    const uint64_t ss_bytes = align_up(uint64_t(S) * R * n_ss * sizeof(float));
    BufferView y_buf  = scratch_slice(off, y_bytes);  off += y_bytes;
    BufferView ss_buf = scratch_slice(off, ss_bytes); off += ss_bytes;
    if (out_y_view)  *out_y_view  = y_buf;
    if (out_ss_view) *out_ss_view = ss_buf;

    attn_abi::AttnResParams lp{};
    lp.T            = R;
    lp.D            = D;
    lp.S            = S;
    lp.Sd           = Sd;
    lp.G            = 64u;
    lp.flags        = skip_norm_tail ? 32u : 0u;
    lp.q_gain       = qk_u32(gain[0].quant_kind);
    lp.q_forget     = qk_u32(forget[0].quant_kind);
    lp.n_rows_chunk = R;
    lp.eps          = kRmsNormEps;
    lp.src_eps      = kSrcEps;

    auto qg = [&](uint32_t st) -> const QuantWeightView& { return gain[std::min(st, S - 1u)]; };
    auto qf = [&](uint32_t st) -> const QuantWeightView& { return forget[std::min(st, S - 1u)]; };
    auto nw = [&](uint32_t st) -> BufferView { return safe_view(norm_w[std::min(st, S - 1u)]); };
    auto ox = [&](uint32_t st) -> BufferView { return safe_view(out_x[std::min(st, S - 1u)]); };

    static const bool kForceCoherent = (std::getenv("DYNAMO_LOOP_GF_COHERENT") != nullptr);
    // v0.14.0 Target 1: 8-lane-parallel L2-cached LoopGF (fixes R=1 S=1 coherent(device) L2-bypass bug & wins 1.17x-1.94x!)
    if (v014_loop_collapse_opt_ && v060_opt_ && !kForceCoherent && R >= 1u && R <= 16u && ((D & 7u) == 0u)) {
        bool gf_align_ok = true;
        for (uint32_t st = 0u; st < S; ++st) {
            const uint64_t ga = qg(st).data.offset, fa = qf(st).data.offset;
            if ((lp.q_gain == 0u && (ga & 15ull) != 0ull) || (lp.q_gain == 4u && (ga & 7ull) != 0ull) ||
                (lp.q_forget == 0u && (fa & 15ull) != 0ull) || (lp.q_forget == 4u && (fa & 7ull) != 0ull)) {
                gf_align_ok = false;
                break;
            }
        }
        if (gf_align_ok) {
            const BufferView gbl2[17] = {
                dest_f32, safe_view(msgs), h_buf,
                safe_view(qg(0).data), safe_view(qg(0).scales), safe_view(qf(0).data), safe_view(qf(0).scales),
                safe_view(qg(1).data), safe_view(qg(1).scales), safe_view(qf(1).data), safe_view(qf(1).scales),
                safe_view(qg(2).data), safe_view(qg(2).scales), safe_view(qf(2).data), safe_view(qf(2).scales),
                y_buf, ss_buf,
            };
            const MetalPipeline& gf_pso = (lp.q_gain == 0u && lp.q_forget == 0u)
                ? pso_loop_gf_v14_bf16_ : pso_loop_gf_v14_gen_;
            s.dispatch_threadgroups(gf_pso, ntx, S, 1, 256, 1, 1, gbl2, 17, &lp, sizeof(lp));
            if (!skip_norm_tail) {
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView nb[8] = { y_buf, ss_buf, nw(0), nw(1), nw(2), ox(0), ox(1), ox(2) };
                s.dispatch_threadgroups(pso_loop_norm_from_y_ss_, R, S, 1, 192, 1, 1, nb, 8, &lp, sizeof(lp));
            }
            return;
        }
    }
    // Avoid coherent(device)+single-TG epilogue when `!skip_norm_tail && R >= 2`, `R >= 8`, `N_TGs >= 128`,
    // OR under `v080_r8_loop_opt_` for `R >= 2` (keeps `y_ws` L2-hot for 32-TG `ink_norm_route_from_y_m1`!).
    if (v060_opt_ && !kForceCoherent && ((v080_r8_loop_opt_ && R >= 2u) || (!skip_norm_tail && R >= 2u) || (R >= 8u) || (ntx * S >= 128u))) {
        const BufferView gbl2[17] = {
            dest_f32, safe_view(msgs), h_buf,
            safe_view(qg(0).data), safe_view(qg(0).scales), safe_view(qf(0).data), safe_view(qf(0).scales),
            safe_view(qg(1).data), safe_view(qg(1).scales), safe_view(qf(1).data), safe_view(qf(1).scales),
            safe_view(qg(2).data), safe_view(qg(2).scales), safe_view(qf(2).data), safe_view(qf(2).scales),
            y_buf, ss_buf,
        };
        s.dispatch_threadgroups(pso_loop_gf_par_l2_, ntx, S, 1, 256, 1, 1, gbl2, 17, &lp, sizeof(lp));
        if (!skip_norm_tail) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            const BufferView nb[8] = { y_buf, ss_buf, nw(0), nw(1), nw(2), ox(0), ox(1), ox(2) };
            s.dispatch_threadgroups(pso_loop_norm_from_y_ss_, R, S, 1, 192, 1, 1, nb, 8, &lp, sizeof(lp));
        }
        return;
    }

    const BufferView gb[24] = {
        dest_f32, safe_view(msgs), h_buf,
        safe_view(qg(0).data), safe_view(qg(0).scales), safe_view(qf(0).data), safe_view(qf(0).scales),
        safe_view(qg(1).data), safe_view(qg(1).scales), safe_view(qf(1).data), safe_view(qf(1).scales),
        safe_view(qg(2).data), safe_view(qg(2).scales), safe_view(qf(2).data), safe_view(qf(2).scales),
        nw(0), nw(1), nw(2),
        ox(0), ox(1), ox(2),
        y_buf, ss_buf,
        ctr_slot_view(slot, 1536, 64),
    };
    s.dispatch_threadgroups(pso_loop_gf_par_, ntx, S, 1, 256, 1, 1, gb, 24, &lp, sizeof(lp));
}

// Decode LoopBlend for all S streams in 3 parallel launches: pair -> down (48 TGs across all cores)
// -> coalesced gain/forget + blend + per-stream parallel RMSNorm.
void AttnDispatcher::encode_loop_blend_par(MetalCommandStream& s, uint64_t& off, uint32_t slot, uint32_t S, uint32_t Sd, uint32_t R,
                                           const BufferView& dest_f32, const BufferView& msgs,
                                           const QuantWeightView* down, const QuantWeightView* gain,
                                           const QuantWeightView* forget, const BufferView* norm_w,
                                           const BufferView* out_x) {
    const uint32_t D = kHiddenSize;
    const uint32_t G = 64u;
    const uint64_t pair_bytes = align_up(uint64_t(S) * R * (2u * D) * sizeof(uint16_t));
    const uint64_t h_bytes    = align_up(uint64_t(S) * R * G * sizeof(uint16_t));
    BufferView pair_buf = scratch_slice(off, pair_bytes); off += pair_bytes;
    BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;

    attn_abi::AttnResParams lp{};
    lp.T            = R;
    lp.D            = D;
    lp.S            = S;
    lp.Sd           = Sd;
    lp.G            = G;
    lp.q_down       = qk_u32(down[0].quant_kind);
    lp.q_gain       = qk_u32(gain[0].quant_kind);
    lp.q_forget     = qk_u32(forget[0].quant_kind);
    lp.row_offset   = 0u;
    lp.n_rows_chunk = R;
    lp.stream_idx   = 0u;
    lp.eps          = kRmsNormEps;
    lp.src_eps      = kSrcEps;

    const BufferView pb[3] = { dest_f32, safe_view(msgs), pair_buf };
    s.dispatch_threadgroups(pso_loop_blend_pair_, R, S, 1, 256, 1, 1, pb, 3, &lp, sizeof(lp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    auto qd = [&](uint32_t st) -> const QuantWeightView& { return down[std::min(st, S - 1u)]; };
    const BufferView db[8] = {
        pair_buf,
        safe_view(qd(0).data), safe_view(qd(0).scales),
        safe_view(qd(1).data), safe_view(qd(1).scales),
        safe_view(qd(2).data), safe_view(qd(2).scales),
        h_buf,
    };
    s.dispatch_threadgroups(pso_loop_down_par_, 16u, S, 1, 64, 1, 1, db, 8, &lp, sizeof(lp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    encode_loop_gf_only(s, off, slot, S, Sd, R, dest_f32, msgs, h_buf, gain, forget, norm_w, out_x);
}

// Prefill NAX LoopBlend for T > 16 across all S streams (kChunk = 2048, optional fused `pair`!).
void AttnDispatcher::encode_loop_blend_nax(MetalCommandStream& s, uint64_t& off, uint32_t S, uint32_t Sd, uint32_t T,
                                           const BufferView& dest_f32, const BufferView& msgs,
                                           const QuantWeightView* down, const QuantWeightView* gain,
                                           const QuantWeightView* forget, const BufferView* norm_w,
                                           const BufferView* out_x,
                                           bool pair_already_built, const BufferView& pre_pair_buf) {
    const uint32_t D = kHiddenSize;
    const uint32_t G = 64u;
    const uint32_t max_bt = std::min<uint32_t>(T, kLoopNaxChunkRows);
    const uint64_t pair_bytes = align_up(uint64_t(S) * max_bt * (2u * D) * sizeof(uint16_t));
    const uint64_t h_bytes    = align_up(uint64_t(S) * max_bt * G * sizeof(uint16_t));
    const uint64_t y_bytes    = align_up(uint64_t(S) * max_bt * D * sizeof(float));
    BufferView pair_buf = pair_already_built ? pre_pair_buf : scratch_slice(off, pair_bytes);
    if (!pair_already_built) off += pair_bytes;
    BufferView h_buf    = scratch_slice(off, h_bytes); off += h_bytes;
    BufferView y_buf    = scratch_slice(off, y_bytes); off += y_bytes;

    auto qd = [&](uint32_t st) -> const QuantWeightView& { return down[std::min(st, S - 1u)]; };
    auto qg = [&](uint32_t st) -> const QuantWeightView& { return gain[std::min(st, S - 1u)]; };
    auto qf = [&](uint32_t st) -> const QuantWeightView& { return forget[std::min(st, S - 1u)]; };
    auto nw = [&](uint32_t st) -> BufferView { return safe_view(norm_w[std::min(st, S - 1u)]); };
    auto ox = [&](uint32_t st) -> BufferView { return safe_view(out_x[std::min(st, S - 1u)]); };

    for (uint32_t r0 = 0; r0 < T; r0 += kLoopNaxChunkRows) {
        if (r0 > 0) s.stage_barrier(StageBarrier::DispatchToDispatch);
        const uint32_t bt = std::min<uint32_t>(kLoopNaxChunkRows, T - r0);
        attn_abi::AttnResParams lp{};
        lp.T            = bt;
        lp.D            = D;
        lp.S            = S;
        lp.Sd           = Sd;
        lp.G            = G;
        lp.q_down       = qk_u32(down[0].quant_kind);
        lp.q_gain       = qk_u32(gain[0].quant_kind);
        lp.q_forget     = qk_u32(forget[0].quant_kind);
        lp.row_offset   = r0;
        lp.n_rows_chunk = T;
        lp.stream_idx   = 0u;
        lp.eps          = kRmsNormEps;
        lp.src_eps      = kSrcEps;

        if (!pair_already_built) {
            const BufferView pb[3] = { dest_f32, safe_view(msgs), pair_buf };
            s.dispatch_threadgroups(pso_loop_blend_pair_, bt, S, 1, 256, 1, 1, pb, 3, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        const BufferView db[8] = {
            pair_buf,
            safe_view(qd(0).data), safe_view(qd(0).scales),
            safe_view(qd(1).data), safe_view(qd(1).scales),
            safe_view(qd(2).data), safe_view(qd(2).scales),
            h_buf,
        };
        const bool use_bm16 = (bt < 32u);
        s.dispatch_threadgroups(use_bm16 ? pso_loop_down_nax_bm16_ : pso_loop_down_nax_,
                                1, ceil_div(bt, use_bm16 ? 16u : 64u), S, 128, 1, 1, db, 8, &lp, sizeof(lp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView gb[16] = {
            dest_f32, safe_view(msgs), h_buf,
            safe_view(qg(0).data), safe_view(qg(0).scales), safe_view(qf(0).data), safe_view(qf(0).scales),
            safe_view(qg(1).data), safe_view(qg(1).scales), safe_view(qf(1).data), safe_view(qf(1).scales),
            safe_view(qg(2).data), safe_view(qg(2).scales), safe_view(qf(2).data), safe_view(qf(2).scales),
            y_buf,
        };
        s.dispatch_threadgroups(use_bm16 ? pso_loop_gf_y_nax_bm16_ : pso_loop_gf_y_nax_,
                                ceil_div(D, 64u), ceil_div(bt, use_bm16 ? 16u : 64u), S,
                                128, 1, 1, gb, 16, &lp, sizeof(lp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView nb[7] = { y_buf, nw(0), nw(1), nw(2), ox(0), ox(1), ox(2) };
        s.dispatch_threadgroups(pso_loop_norm_y_, bt, S, 1, 256, 1, 1, nb, 7, &lp, sizeof(lp));
    }
}

void AttnDispatcher::encode_loop_blend_nax_direct(
    MetalCommandStream& s, uint64_t& off, uint32_t S, uint32_t Sd, uint32_t T,
    const BufferView& dest_f32, const BufferView& msgs, const BufferView& wd_buf,
    const QuantWeightView* down, const QuantWeightView* gain,
    const QuantWeightView* forget, const BufferView* norm_w,
    const BufferView* out_x,
    bool route_after,
    const attn_abi::RouterNormParams* rp_rt_base,
    const BufferView& router_w,
    const BufferView& router_bias,
    const BufferView& out_ids,
    const BufferView& out_wts) {
    const uint32_t D = kHiddenSize;
    const uint32_t y_chunk_bt = std::min<uint32_t>(T, slc_gf_chunk_rows(S));
    const uint64_t h_bytes = align_up(uint64_t(S) * T * 64u * sizeof(uint16_t));
    const uint64_t y_bytes = align_up(uint64_t(S) * y_chunk_bt * D * sizeof(float));
    BufferView h_buf = scratch_slice(off, h_bytes); off += h_bytes;
    BufferView y_buf = scratch_slice(off, y_bytes); off += y_bytes;

    auto qd = [&](uint32_t st) -> const QuantWeightView& { return down[std::min(st, S - 1u)]; };
    auto qg = [&](uint32_t st) -> const QuantWeightView& { return gain[std::min(st, S - 1u)]; };
    auto qf = [&](uint32_t st) -> const QuantWeightView& { return forget[std::min(st, S - 1u)]; };
    auto nw = [&](uint32_t st) -> BufferView { return safe_view(norm_w[std::min(st, S - 1u)]); };
    auto ox = [&](uint32_t st) -> BufferView { return safe_view(out_x[std::min(st, S - 1u)]); };

    // Step 1: Zero-pair direct NAX ctrl_down over all T rows (BM=64 or 16, grid.x = S shares dest in L2!).
    attn_abi::AttnResParams dp{};
    dp.T            = T;
    dp.D            = D;
    dp.S            = S;
    dp.Sd           = Sd;
    dp.G            = 64u;
    dp.q_down       = qk_u32(down[0].quant_kind);
    dp.q_gain       = qk_u32(gain[0].quant_kind);
    dp.q_forget     = qk_u32(forget[0].quant_kind);
    dp.n_rows_chunk = T;
    dp.eps          = kRmsNormEps;
    dp.src_eps      = kSrcEps;
    const BufferView db[10] = {
        dest_f32, safe_view(msgs), wd_buf,
        safe_view(qd(0).data), safe_view(qd(0).scales),
        safe_view(qd(1).data), safe_view(qd(1).scales),
        safe_view(qd(2).data), safe_view(qd(2).scales),
        h_buf,
    };
    const bool use_bm16 = (T < 32u);
    s.dispatch_threadgroups(use_bm16 ? pso_loop_down_nax_direct_bm16_ : pso_loop_down_nax_direct_,
                            S, ceil_div(T, use_bm16 ? 16u : 64u), 1,
                            128, 1, 1, db, 10, &dp, sizeof(dp));

    // Step 2: SLC-tiled BM=64 LoopGF v3 + vectorized 192-thr RMSNorm (+ optional SLC-hot fused Router+Top8!).
    for (uint32_t r0 = 0u; r0 < T; r0 += y_chunk_bt) {
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        const uint32_t bt = std::min<uint32_t>(y_chunk_bt, T - r0);
        attn_abi::AttnResParams lp = dp;
        lp.T          = bt;
        lp.flags      = 128u; // h_global = true, dest_local = false
        lp.row_offset = r0;

        const BufferView gb[16] = {
            dest_f32, safe_view(msgs), h_buf,
            safe_view(qg(0).data), safe_view(qg(0).scales), safe_view(qf(0).data), safe_view(qf(0).scales),
            safe_view(qg(1).data), safe_view(qg(1).scales), safe_view(qf(1).data), safe_view(qf(1).scales),
            safe_view(qg(2).data), safe_view(qg(2).scales), safe_view(qf(2).data), safe_view(qf(2).scales),
            y_buf,
        };
        s.dispatch_threadgroups(pso_loop_gf_y_nax_v3_, S, ceil_div(D, 64u), ceil_div(bt, 64u),
                                128, 1, 1, gb, 16, &lp, sizeof(lp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView nb[7] = { y_buf, nw(0), nw(1), nw(2), ox(0), ox(1), ox(2) };
        s.dispatch_threadgroups(pso_loop_norm_y_vec_, bt, S, 1, 192, 1, 1, nb, 7, &lp, sizeof(lp));

        if (route_after && rp_rt_base) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            attn_abi::RouterNormParams rp_rt = *rp_rt_base;
            rp_rt.T = bt;
            rp_rt.row_offset = r0;
            const BufferView rtbufs[5] = {
                ox(0), safe_view(router_w), safe_view(router_bias),
                safe_view(out_ids), safe_view(out_wts),
            };
            s.dispatch_threadgroups(pso_route_nax_topk_fused_, 1, ceil_div(bt, 16u), 1,
                                    128, 1, 1, rtbufs, 5, &rp_rt, sizeof(rp_rt));
        }
    }
}

uint64_t AttnDispatcher::loop_nax_v4_ws_need(uint32_t S, uint32_t Sd, uint32_t T, uint32_t bt, bool chunk_pre) const noexcept {
    const uint32_t D = kHiddenSize;
    const uint32_t d_rows = chunk_pre ? bt : T;
    return align_up(uint64_t(Sd) * d_rows * D * sizeof(uint16_t)) +            // dest_uh (half)
           align_up(uint64_t(Sd) * d_rows * sizeof(float)) +                   // inv_wd (f32)
           align_up(uint64_t(S)  * 64u * D * sizeof(uint16_t)) +               // w_l_half (half)
           align_up(uint64_t(S)  * 64u * D * sizeof(uint16_t)) +               // w_r_bf (bf16)
           align_up(uint64_t(S)  * bt * 64u * sizeof(uint16_t)) +              // h_buf (bf16)
           align_up(uint64_t(S)  * bt * sizeof(float)) +                       // y_scale (f32)
           align_up(uint64_t(S)  * bt * D * sizeof(uint16_t)) +                // y_half (half)
           align_up(uint64_t(S)  * bt * ceil_div(D, 64u) * sizeof(float));     // ss_part (f32)
}

void AttnDispatcher::encode_ctrl_down_dequant(MetalCommandStream& s, uint32_t S, const QuantWeightView* down,
                                              const BufferView& w_l_half, const BufferView& w_r_bf) {
    if (!v080_down_v3_) return;
    auto qd = [&](uint32_t st) -> const QuantWeightView& { return down[std::min(st, S - 1u)]; };
    attn_abi::AttnResParams dp{};
    dp.D      = kHiddenSize;
    dp.S      = S;
    dp.q_down = qk_u32(down[0].quant_kind);
    const BufferView bufs[8] = {
        safe_view(qd(0).data), safe_view(qd(0).scales),
        safe_view(qd(1).data), safe_view(qd(1).scales),
        safe_view(qd(2).data), safe_view(qd(2).scales),
        w_l_half, w_r_bf,
    };
    s.dispatch_threadgroups(pso_ctrl_down_dequant_, S, 64u, 1, 256, 1, 1, bufs, 8, &dp, sizeof(dp));
}

void AttnDispatcher::encode_loop_blend_nax_v4_chunk(
    MetalCommandStream& s,
    uint32_t S, uint32_t Sd, uint32_t r0, uint32_t bt, uint32_t T_tot,
    bool dest_local,
    const BufferView& dest_uh, const BufferView& inv_wd, const BufferView& msgs,
    const BufferView& w_l_half, const BufferView& w_r_bf,
    const BufferView& h_buf, const BufferView& y_scale_buf,
    const BufferView& y_half_buf, const BufferView& ss_part_buf,
    const QuantWeightView* down, const QuantWeightView* gain,
    const QuantWeightView* forget, const BufferView* norm_w,
    const BufferView* out_x,
    bool route_after,
    const attn_abi::RouterNormParams* rp_rt_base,
    const BufferView& router_w,
    const BufferView& router_bias,
    const BufferView& out_ids,
    const BufferView& out_wts) {
    const uint32_t D = kHiddenSize;
    auto qd = [&](uint32_t st) -> const QuantWeightView& { return down[std::min(st, S - 1u)]; };
    auto qg = [&](uint32_t st) -> const QuantWeightView& { return gain[std::min(st, S - 1u)]; };
    auto qf = [&](uint32_t st) -> const QuantWeightView& { return forget[std::min(st, S - 1u)]; };
    auto nw = [&](uint32_t st) -> BufferView { return safe_view(norm_w[std::min(st, S - 1u)]); };
    auto ox = [&](uint32_t st) -> BufferView { return safe_view(out_x[std::min(st, S - 1u)]); };

    // Step 1..3: v0.9.0 SLC-Pipelined Stream-by-Stream S=3 OR all-streams Direct NAX v4!
    attn_abi::AttnResParams dp{};
    dp.T            = bt;
    dp.D            = D;
    dp.S            = S;
    dp.Sd           = Sd;
    dp.G            = 64u;
    dp.flags        = dest_local ? 64u : 0u;
    dp.q_down       = qk_u32(down[0].quant_kind);
    dp.q_gain       = qk_u32(gain[0].quant_kind);
    dp.q_forget     = qk_u32(forget[0].quant_kind);
    dp.row_offset   = r0;
    dp.n_rows_chunk = T_tot;
    dp.eps          = kRmsNormEps;
    dp.src_eps      = kSrcEps;

    const BufferView db3[10] = {
        dest_uh, inv_wd, safe_view(msgs), w_l_half, w_r_bf,
        safe_view(qd(0).scales), safe_view(qd(1).scales), safe_view(qd(2).scales),
        h_buf, y_scale_buf,
    };
    const BufferView gb[19] = {
        dest_uh, inv_wd, safe_view(msgs), y_scale_buf, h_buf,
        safe_view(qg(0).data), safe_view(qg(0).scales), safe_view(qf(0).data), safe_view(qf(0).scales),
        safe_view(qg(1).data), safe_view(qg(1).scales), safe_view(qf(1).data), safe_view(qf(1).scales),
        safe_view(qg(2).data), safe_view(qg(2).scales), safe_view(qf(2).data), safe_view(qf(2).scales),
        y_half_buf, ss_part_buf,
    };
    const BufferView nb[9] = {
        y_half_buf, ss_part_buf, y_scale_buf,
        nw(0), nw(1), nw(2),
        ox(0), ox(1), ox(2),
    };

    const int down_mode = (v090_prefill_opt_ && v080_down_v3_)
        ? ((v090_down_mode_ < 0)
               ? ((S == 1u) ? (v011_prefill_opt_ ? 3 : 2) : 1)
               : v090_down_mode_)
        : 0;
    if (down_mode == 3) {
        s.dispatch_threadgroups(pso_loop_down_nax_direct_v5_, S, ceil_div(bt, 16u), 1,
                                64, 1, 1, db3, 10, &dp, sizeof(dp));
    } else if (down_mode == 1) {
        s.dispatch_threadgroups(pso_loop_down_nax_direct_v4_, S, ceil_div(bt, 16u), 1,
                                32, 1, 1, db3, 10, &dp, sizeof(dp));
    } else if (down_mode == 2) {
        s.dispatch_threadgroups(pso_loop_down_nax_direct_v4_s2_, S, ceil_div(bt, 32u), 1,
                                64, 1, 1, db3, 10, &dp, sizeof(dp));
    } else if (v080_down_v3_) {
        s.dispatch_threadgroups(pso_loop_down_nax_direct_v3_, S, ceil_div(bt, 32u), 1,
                                64, 1, 1, db3, 10, &dp, sizeof(dp));
    } else {
        const BufferView db[11] = {
            dest_uh, inv_wd, safe_view(msgs),
            safe_view(qd(0).data), safe_view(qd(0).scales),
            safe_view(qd(1).data), safe_view(qd(1).scales),
            safe_view(qd(2).data), safe_view(qd(2).scales),
            h_buf, y_scale_buf,
        };
        const bool use_bm16 = (S * ceil_div(bt, 32u) < 32u);
        s.dispatch_threadgroups(use_bm16 ? pso_loop_down_nax_direct_v2_bm16_ : pso_loop_down_nax_direct_v2_,
                                S, ceil_div(bt, use_bm16 ? 16u : 32u), 1,
                                128, 1, 1, db, 11, &dp, sizeof(dp));
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    // Step 2: 1-Barrier NSG=8 0-Spill LoopGF v4 (`y_half` + `ss_part[S, bt, 36]`)
    const uint32_t m_per_tg = (v011_prefill_opt_ && S == 1u && bt >= 512u)
        ? 512u
        : ((bt >= 512u && S >= 3u) ? 256u : ((bt >= 256u) ? 256u : 128u));
    attn_abi::AttnResParams lp = dp;
    lp.G     = m_per_tg;
    lp.flags = dest_local ? 64u : 0u; // h_buf is chunk-local [S, bt, 64]
    s.dispatch_threadgroups(pso_loop_gf_y_nax_v4_, S, ceil_div(D, 64u), ceil_div(bt, m_per_tg),
                            256, 1, 1, gb, 19, &lp, sizeof(lp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    // Step 3: 1-Pass Streaming RMSNorm (or Fused Norm + 16x128 NAX Router + Top-8 for mix_route loop!)
    if (route_after && rp_rt_base && v080_fuse_norm_route_) {
        attn_abi::RouterNormParams rp_nr = *rp_rt_base;
        rp_nr.T = bt;
        rp_nr.row_offset = r0;
        const BufferView nrbufs[9] = {
            y_half_buf, ss_part_buf, y_scale_buf,
            nw(0), safe_view(router_w), safe_view(router_bias),
            ox(0), safe_view(out_ids), safe_view(out_wts),
        };
        s.dispatch_threadgroups(pso_loop_norm_route_nax_topk_, 1, ceil_div(bt, 16u), 1,
                                128, 1, 1, nrbufs, 9, &rp_nr, sizeof(rp_nr));
        return;
    }

    s.dispatch_threadgroups(pso_loop_norm_y_half_, bt, S, 1, 192, 1, 1, nb, 9, &lp, sizeof(lp));
    if (route_after && rp_rt_base) {
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        attn_abi::RouterNormParams rp_rt = *rp_rt_base;
        rp_rt.T = bt;
        rp_rt.row_offset = r0;
        const BufferView rtbufs[5] = {
            ox(0), safe_view(router_w), safe_view(router_bias),
            safe_view(out_ids), safe_view(out_wts),
        };
        s.dispatch_threadgroups(pso_route_nax_topk_fused_, 1, ceil_div(bt, 16u), 1,
                                128, 1, 1, rtbufs, 5, &rp_rt, sizeof(rp_rt));
    }
}

void AttnDispatcher::encode_visit_prep_inproj(MetalCommandStream& s, const VisitPrepInProjDispatch& p) {
    const uint32_t R = p.in_proj.num_rows;
    const uint32_t D = kHiddenSize; // 2304
    if (R == 0) return;

    const uint32_t slot = next_ring_slot(s);
    const bool is_full = p.in_proj.is_full_layer;
    const uint32_t S = (is_full || p.looped_pass) ? 3u : 1u;
    const uint32_t Q = is_full ? 3u : 1u;
    const bool split = p.in_proj.split_sensitive;

    const QuantWeightView& w_m = split ? p.in_proj.w_main : p.in_proj.w_unified;
    const uint32_t q_main = qk_u32(w_m.quant_kind);
    const uint32_t q_r    = split ? qk_u32(p.in_proj.w_r.quant_kind) : q_main;
    const uint32_t q_sink = split ? qk_u32(p.in_proj.w_sink.quant_kind) : q_main;
    const uint32_t q_taps = (split && is_full) ? qk_u32(p.in_proj.w_kv_taps.quant_kind) : q_main;

    attn_abi::VisitInProjParams vp{};
    vp.T          = R;
    vp.D          = D;
    vp.N_blocks   = p.num_blocks;
    vp.S          = S;
    vp.n_q        = kNumQHeads * kHeadDim;       // 3072
    vp.n_r        = kNumQHeads * kDRel;          // 384
    vp.n_gate     = kNumQHeads * kHeadDim;       // 3072
    vp.n_sink     = kNumQHeads;                  // 24
    vp.n_k        = kNumKVHeads * kHeadDim;      // 1024
    vp.n_v        = kNumKVHeads * kHeadDim;      // 1024
    vp.n_kt       = is_full ? (kNumKVHeads * kSConvKernel) : 0u; // 32
    vp.n_vt       = is_full ? (kNumKVHeads * kSConvKernel) : 0u; // 32
    vp.quant_main = q_main;
    vp.quant_r    = q_r;
    vp.quant_sink = q_sink;
    vp.quant_taps = q_taps;
    vp.g_main     = w_m.group_size ? w_m.group_size : 16u;
    vp.g_r        = p.in_proj.w_r.group_size ? p.in_proj.w_r.group_size : 16u;
    vp.g_sink     = p.in_proj.w_sink.group_size ? p.in_proj.w_sink.group_size : 16u;
    vp.g_taps     = p.in_proj.w_kv_taps.group_size ? p.in_proj.w_kv_taps.group_size : 16u;
    vp.gtot       = vp.g_main;
    vp.outer_denom = w_m.outer_denom;
    vp.eps        = kRmsNormEps;
    vp.src_eps    = kSrcEps;

    const uint32_t n_main_all = vp.n_q + vp.n_gate + vp.n_k + vp.n_v;
    const uint32_t n_uni_all  = n_main_all + vp.n_r + vp.n_sink + vp.n_kt + vp.n_vt;
    const bool amax_per_row = w_m.amax.valid() &&
                              (w_m.amax.size >= uint64_t(split ? n_main_all : n_uni_all) * sizeof(float));
    const bool amax_4seg = (!amax_per_row) && split && p.in_proj.w_main.amax.valid() &&
                           (p.in_proj.w_main.amax.size >= 4u * sizeof(float));
    vp.flags = (p.is_layer0 ? 1u : 0u) |
               (p.export_tap ? 2u : 0u) |
               (is_full ? 4u : 0u) |
               (split ? 8u : 0u) |
               (p.in_proj.x_q.valid() ? 16u : 0u) |
               (p.compute_group_sums ? 32u : 0u) |
               (amax_4seg ? 64u : 0u) |
               (amax_per_row ? 128u : 0u);

    const uint32_t q_slot = (q_main == 0u) ? 0u : ((q_main == 3u) ? 1u : ((q_main == 4u) ? 2u : 3u));
    const bool fast_unified_ok = supports_fast_gemv_quant(q_main);
    const bool fast_split_ok   = supports_fast_gemv_quant(q_main) &&
                                 supports_aux_gemv_quant(q_r) &&
                                 supports_aux_gemv_quant(q_sink) &&
                                 (!is_full || supports_aux_gemv_quant(q_taps));

    // 1-Launch Base `VisitPrep + InProj` (`R == 1` or v0.9.0 `R == 2`, `!looped_pass`):
    // - `R == 1`: 256 threads/TG (8 warps), 16/32 rows/TG, 4.6 KB SRAM
    // - `R == 2` (`v090_r4_loop_opt_`): 512 threads/TG (16 warps, 9.2 KB <= 10.6 KB -> 3 TGs/core!), 32/64 rows/TG, strict 0-bit-diff!
    static const bool kVisitBase2L = (std::getenv("DYNAMO_VISIT_INPROJ_2L") != nullptr);
    const bool main_nv_any = (q_main == 1u || q_main == 6u);
    const bool split_aligned_m1  = !split || (((vp.n_q | vp.n_gate | vp.n_k) & (main_nv_any ? 31u : 15u)) == 0u);
    const bool split_aligned_m2  = !split || (((vp.n_q | vp.n_gate | vp.n_k) & (main_nv_any ? 63u : 31u)) == 0u);
    const bool wx_safe_mr = (!p.in_proj.x_q.valid()) || (S == 1u) || (p.in_proj.x_k.valid() && p.in_proj.x_v.valid());
    const bool use_visit_1l_m2 = v090_r4_loop_opt_ && !kVisitBase2L && (R == 2u) && !p.looped_pass &&
                                 split_aligned_m2 && wx_safe_mr && (!split ? fast_unified_ok : fast_split_ok);
    if ((!kVisitBase2L && R == 1u && !p.looped_pass && split_aligned_m1 && (!split ? fast_unified_ok : fast_split_ok)) || use_visit_1l_m2) {
        const uint32_t thr_tg = use_visit_1l_m2 ? 512u : 256u;
        const uint32_t aux_rtg = use_visit_1l_m2 ? 32u : 16u;
        if (!split) {
            const uint32_t rows_tg = main_nv_any ? (aux_rtg * 2u) : aux_rtg;
            const uint32_t b_k     = vp.n_q + vp.n_r + vp.n_gate + vp.n_sink;
            const uint32_t n_tiles = ceil_div(b_k, rows_tg) + ceil_div(vp.n_k, rows_tg) + ceil_div(vp.n_v, rows_tg) +
                                     ceil_div(vp.n_kt, rows_tg) + ceil_div(vp.n_vt, rows_tg);
            const BufferView bufs[21] = {
                safe_view(p.blocks),
                safe_view(p.partial),
                safe_view(p.attn_q),
                safe_view(p.norm_w[0]),
                safe_view(p.norm_w[1]),
                safe_view(p.norm_w[2]),
                safe_view(p.in_proj.w_unified.data),
                safe_view(p.in_proj.w_unified.scales),
                safe_view(p.in_proj.w_unified.amax),
                safe_view(p.in_proj.out_q),
                safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate),
                safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k),
                safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps),
                safe_view(p.in_proj.out_v_taps),
                safe_view(p.out_tap),
                safe_view(p.in_proj.x_q),
                safe_view(p.in_proj.x_k),
                safe_view(p.in_proj.x_v),
            };
            s.dispatch_threadgroups(use_visit_1l_m2 ? pso_visit_inproj_m2_[q_slot] : pso_visit_inproj_m1_[q_slot],
                                    n_tiles, 1, 1, thr_tg, 1, 1, bufs, 21, &vp, sizeof(vp));
            return;
        }
        const uint32_t n_main   = vp.n_q + vp.n_gate + vp.n_k + vp.n_v;
        const uint32_t main_rtg = main_nv_any ? (aux_rtg * 2u) : aux_rtg;
        const uint32_t t_main   = ceil_div(n_main, main_rtg);
        const uint32_t t_r      = ceil_div(vp.n_r, aux_rtg);
        const uint32_t t_sink   = ceil_div(vp.n_sink, aux_rtg);
        const uint32_t t_kt     = is_full ? ceil_div(vp.n_kt, aux_rtg) : 0u;
        const uint32_t t_vt     = is_full ? ceil_div(vp.n_vt, aux_rtg) : 0u;
        const uint32_t n_tiles  = t_main + t_r + t_sink + t_kt + t_vt;
        const BufferView bufs[27] = {
            safe_view(p.blocks),
            safe_view(p.partial),
            safe_view(p.attn_q),
            safe_view(p.norm_w[0]),
            safe_view(p.norm_w[1]),
            safe_view(p.norm_w[2]),
            safe_view(p.in_proj.w_main.data),
            safe_view(p.in_proj.w_main.scales),
            safe_view(p.in_proj.w_main.amax),
            safe_view(p.in_proj.w_r.data),
            safe_view(p.in_proj.w_r.scales),
            safe_view(p.in_proj.w_sink.data),
            safe_view(p.in_proj.w_sink.scales),
            safe_view(p.in_proj.w_kv_taps.data),
            safe_view(p.in_proj.w_kv_taps.scales),
            safe_view(p.in_proj.out_q),
            safe_view(p.in_proj.out_r),
            safe_view(p.in_proj.out_gate),
            safe_view(p.in_proj.out_sink),
            safe_view(p.in_proj.out_k),
            safe_view(p.in_proj.out_v),
            safe_view(p.in_proj.out_k_taps),
            safe_view(p.in_proj.out_v_taps),
            safe_view(p.out_tap),
            safe_view(p.in_proj.x_q),
            safe_view(p.in_proj.x_k),
            safe_view(p.in_proj.x_v),
        };
        s.dispatch_threadgroups(use_visit_1l_m2 ? pso_visit_inproj_split_m2_[q_slot] : pso_visit_inproj_split_m1_[q_slot],
                                n_tiles, 1, 1, thr_tg, 1, 1, bufs, 27, &vp, sizeof(vp));
        return;
    }

    const bool use_nax = (!p.in_proj.exact_rows) && (R >= 8u) &&
                         (split
                              ? (supports_inproj_nax_split(w_m.quant_kind) &&
                                 supports_inproj_nax_split(p.in_proj.w_r.quant_kind) &&
                                 supports_inproj_nax_split(p.in_proj.w_sink.quant_kind) &&
                                 (!is_full || supports_inproj_nax_split(p.in_proj.w_kv_taps.quant_kind)))
                              : supports_inproj_nax_unified(w_m.quant_kind));

    static const bool kForceHalfNax   = (std::getenv("DYNAMO_FORCE_HALF_NAX") != nullptr);
    static const bool kDisableHalfNax = (std::getenv("DYNAMO_DISABLE_HALF_NAX") != nullptr);
    const bool use_half_nax = use_nax && split && !kDisableHalfNax && (R < 32u || kForceHalfNax);
    const uint64_t stream_bf16_bytes = align_up(uint64_t(R) * D * sizeof(uint16_t));
    const uint64_t nax_half_need = use_half_nax
        ? (S * stream_bf16_bytes + align_up(uint64_t(S) * R * sizeof(float)))
        : 0ull;
    const uint32_t Sd_loop = is_full ? 3u : 1u;
    const bool loop_nax = p.looped_pass && !p.is_layer0 &&
                          loop_nax_ok(S, R, p.in_proj.exact_rows, p.ctrl_down, p.ctrl_gain, p.ctrl_forget);
    const bool loop_par = p.looped_pass && !loop_nax &&
                          loop_par_ok(S, R, p.ctrl_down, p.ctrl_gain, p.ctrl_forget);
    const bool loop_nax_v2 = loop_nax && v060_opt_;
    const bool loop_nax_v4 = loop_nax_v2 && v080_prefill_loop_opt_ && ((D & 63u) == 0u);
    const uint32_t cfg_bt_vp = (Sd_loop > 1u) ? v080_chunk_s3_sd3_ : v080_chunk_s3_sd1_;
    const uint32_t v4_chunk_bt = (v012_prefill_chunk_opt_ && cfg_bt_vp == 2048u)
        ? ((R <= 2400u) ? R : std::min<uint32_t>(R, (ceil_div(R, ceil_div(R, 2400u)) + 63u) & ~63u))
        : std::min<uint32_t>(R, cfg_bt_vp);
    const bool use_v080_vp_inproj = v080_prefill_loop_opt_ && use_nax && split && !use_half_nax && (R >= 32u) &&
                                    (q_main == 0u || q_main == 1u || q_main == 6u ||
                                     (v090_prefill_opt_ && q_main == 4u)) &&
                                    supports_aux_gemv_quant(q_r) && supports_aux_gemv_quant(q_sink) &&
                                    (!is_full || supports_aux_gemv_quant(q_taps));
    const bool use_v090_vp_unified = v090_prefill_opt_ && use_nax && !split && (R >= 32u) &&
                                     (q_main == 0u || q_main == 3u);
    const bool use_v011_aux_dq = v011_prefill_opt_ && use_v080_vp_inproj && (R >= 128u);
    const uint64_t main_dq_bytes = (use_v080_vp_inproj && (q_main == 1u || q_main == 6u || q_main == 4u))
        ? align_up(uint64_t(n_main_all) * D * sizeof(uint16_t)) : 0ull;
    const uint64_t wr_dq_bytes = (use_v011_aux_dq && q_r != 0u)
        ? align_up(uint64_t(vp.n_r) * D * sizeof(uint16_t)) : 0ull;
    const uint64_t ws_dq_bytes = (use_v011_aux_dq && q_sink != 0u)
        ? align_up(uint64_t(vp.n_sink) * D * sizeof(uint16_t)) : 0ull;
    const uint64_t wt_dq_bytes = (use_v011_aux_dq && is_full && q_taps != 0u)
        ? align_up(uint64_t(vp.n_kt + vp.n_vt) * D * sizeof(uint16_t)) : 0ull;
    const uint64_t w_dq_need = use_v080_vp_inproj
        ? (main_dq_bytes + wr_dq_bytes + ws_dq_bytes + wt_dq_bytes)
        : ((use_v090_vp_unified && q_main == 3u)
            ? align_up(uint64_t(n_uni_all) * D * sizeof(uint16_t)) : 0ull);
    const uint64_t dest_need  = (p.looped_pass && !loop_nax_v4)
        ? align_up(uint64_t(Sd_loop) * R * D * sizeof(float)) : 0;
    const uint64_t ws_m1_need = (loop_par && R == 1u && !p.export_tap)
        ? align_up(3ull * D * sizeof(float) + 3ull * 64ull * sizeof(uint16_t)) : 0;
    const uint64_t loop_chunk_need = (p.looped_pass && !loop_par && !loop_nax)
        ? (align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t)) +
           align_up(uint64_t(kLoopBlendChunkRows) * 64u * sizeof(uint16_t)) +
           2u * align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float)))
        : 0;
    const uint64_t extra_loop = loop_par
        ? (loop_par_need(S, R) + align_up(uint64_t(S) * R * 64u * sizeof(uint16_t)))
        : (loop_nax
            ? (loop_nax_v4 ? loop_nax_v4_ws_need(S, Sd_loop, R, v4_chunk_bt, v080_chunk_pre_)
                           : (loop_nax_v2 ? loop_nax_direct_need(S, Sd_loop, R) : loop_nax_need(S, R)))
            : 0);
    const uint64_t stage_a_need = nax_half_need + std::max(dest_need, ws_m1_need) + loop_chunk_need + extra_loop;
    const bool use_v014_vp_inproj = v014_prefill_opt_ && use_v080_vp_inproj && (R >= 128u);
    const bool overlap_base_dq = use_v014_vp_inproj && (!p.looped_pass) && (w_dq_need > 0ull) && (stage_a_need == 0ull);
    const bool overlap_loop_dq = use_v014_vp_inproj && p.looped_pass && loop_nax_v4 && (w_dq_need > 0ull) &&
                                 (stage_a_need + w_dq_need <= 128ull * 1024ull * 1024ull);
    const uint64_t need_bytes = S * stream_bf16_bytes +
                                (overlap_loop_dq ? (stage_a_need + w_dq_need) : std::max(stage_a_need, w_dq_need));
    uint64_t off = alloc_ws_base(s, need_bytes, slot);

    BufferView xq_buf = p.in_proj.x_q.valid() ? p.in_proj.x_q : scratch_slice(off, stream_bf16_bytes);
    if (!p.in_proj.x_q.valid()) off += stream_bf16_bytes;
    BufferView xk_buf = xq_buf;
    BufferView xv_buf = xq_buf;
    if (S == 3u) {
        xk_buf = p.in_proj.x_k.valid() ? p.in_proj.x_k : scratch_slice(off, stream_bf16_bytes);
        if (!p.in_proj.x_k.valid()) off += stream_bf16_bytes;
        xv_buf = p.in_proj.x_v.valid() ? p.in_proj.x_v : scratch_slice(off, stream_bf16_bytes);
        if (!p.in_proj.x_v.valid()) off += stream_bf16_bytes;
    }
    const uint64_t off_after_x = off;

    // Shared Stage-B weight dequant helper (runs overlapped with visit_prep_norm / loop_norm_y_half when v014_prefill_opt_!)
    BufferView v080_w_dq_view = safe_view(p.in_proj.w_main.data);
    BufferView v080_wr_bf     = safe_view(p.in_proj.w_r.data);
    BufferView v080_ws_bf     = safe_view(p.in_proj.w_sink.data);
    BufferView v080_wt_bf     = safe_view(p.in_proj.w_kv_taps.data);
    bool v080_did_dq = false;
    auto dispatch_v080_vp_dequants = [&](uint64_t dq_off) -> bool {
        bool any_dq = false;
        auto dispatch_fp8_dq = [&](const QuantWeightView& qw, uint32_t nrows, const BufferView& dst) {
            if (v011_prefill_opt_ && ((qw.data.offset & 15ull) == 0ull) && ((D & 15u) == 0u)) {
                const uint32_t k16 = D >> 4u;
                const uint32_t tot = nrows * k16;
                const uint32_t dq_p[4] = { nrows, D, k16, tot };
                const BufferView dq_bufs[3] = { safe_view(qw.data), safe_view(qw.scales), dst };
                s.dispatch_threadgroups(pso_vp_dequant_fp8_flat_to_bf16_,
                                        ceil_div(tot, 256u), 1, 1, 256, 1, 1, dq_bufs, 3, dq_p, sizeof(dq_p));
            } else {
                const uint32_t dq_p[2] = { nrows, D };
                const BufferView dq_bufs[3] = { safe_view(qw.data), safe_view(qw.scales), dst };
                s.dispatch_threadgroups(pso_vp_dequant_fp8_to_bf16_, nrows, 1, 1,
                                        256, 1, 1, dq_bufs, 3, dq_p, sizeof(dq_p));
            }
        };
        if (q_main == 1u || q_main == 6u) {
            v080_w_dq_view = scratch_slice(dq_off, main_dq_bytes); dq_off += main_dq_bytes;
            const uint32_t total_blk16 = uint32_t((uint64_t(n_main_all) * D) / 16ull);
            const uint32_t aflags = ((w_m.data.offset & 7ull) == 0ull ? 1u : 0u) |
                                    ((w_m.data.offset & 15ull) == 0ull ? 2u : 0u) |
                                    ((w_m.scales.offset & 1ull) == 0ull ? 4u : 0u);
            if (use_v014_vp_inproj) {
                struct NvScP {
                    uint32_t total_blk16, aflags, blks_per_row, mode, n0, n1, n2;
                    float outer_denom;
                };
                const bool per_row = ((vp.flags & 128u) != 0u);
                const bool seg4    = !per_row && ((vp.flags & 64u) != 0u);
                const NvScP dq_p{
                    total_blk16, aflags, D >> 4u, per_row ? 2u : (seg4 ? 1u : 0u),
                    vp.n_q, vp.n_q + vp.n_gate, vp.n_q + vp.n_gate + vp.n_k, vp.outer_denom
                };
                const BufferView dq_bufs[4] = {
                    safe_view(p.in_proj.w_main.data),
                    safe_view(p.in_proj.w_main.scales),
                    safe_view(p.in_proj.w_main.amax),
                    v080_w_dq_view,
                };
                s.dispatch_threadgroups(pso_vp_dequant_nvfp4_scaled_to_bf16_,
                                        ceil_div(ceil_div(total_blk16, 2u), 256u), 1, 1,
                                        256, 1, 1, dq_bufs, 4, &dq_p, sizeof(dq_p));
            } else {
                const uint32_t dq_p[2] = { total_blk16, aflags };
                const BufferView dq_bufs[3] = {
                    safe_view(p.in_proj.w_main.data),
                    safe_view(p.in_proj.w_main.scales),
                    v080_w_dq_view,
                };
                s.dispatch_threadgroups(pso_vp_dequant_nvfp4_to_bf16_,
                                        ceil_div(ceil_div(total_blk16, 2u), 256u), 1, 1,
                                        256, 1, 1, dq_bufs, 3, dq_p, sizeof(dq_p));
            }
            any_dq = true;
        } else if (q_main == 4u) {
            v080_w_dq_view = scratch_slice(dq_off, main_dq_bytes); dq_off += main_dq_bytes;
            dispatch_fp8_dq(p.in_proj.w_main, n_main_all, v080_w_dq_view);
            any_dq = true;
        }
        if (use_v011_aux_dq) {
            auto dequant_aux = [&](const QuantWeightView& qw, uint32_t qk, uint32_t nrows,
                                   uint64_t bytes, BufferView& out_bf) {
                if (qk == 0u || bytes == 0ull) return;
                out_bf = scratch_slice(dq_off, bytes); dq_off += bytes;
                if (qk == 4u) {
                    dispatch_fp8_dq(qw, nrows, out_bf);
                } else {
                    const uint32_t dq_p[2] = { nrows, D };
                    const BufferView dq_bufs[3] = { safe_view(qw.data), safe_view(qw.scales), out_bf };
                    s.dispatch_threadgroups(pso_vp_dequant_p12_to_bf16_, nrows, 1, 1,
                                            256, 1, 1, dq_bufs, 3, dq_p, sizeof(dq_p));
                }
                any_dq = true;
            };
            dequant_aux(p.in_proj.w_r, q_r, vp.n_r, wr_dq_bytes, v080_wr_bf);
            dequant_aux(p.in_proj.w_sink, q_sink, vp.n_sink, ws_dq_bytes, v080_ws_bf);
            if (is_full) {
                dequant_aux(p.in_proj.w_kv_taps, q_taps, vp.n_kt + vp.n_vt, wt_dq_bytes, v080_wt_bf);
            }
        }
        v080_did_dq = true;
        return any_dq;
    };

    if (!p.looped_pass) {
        attn_abi::AttnResParams ap{};
        ap.T        = R;
        ap.D        = D;
        ap.N_blocks = p.num_blocks;
        ap.Q        = Q;
        ap.S        = S;
        ap.Sd       = Q;
        ap.flags    = (p.is_layer0 ? 8u : 2u) | (p.export_tap ? 16u : 0u);
        ap.eps      = kRmsNormEps;
        ap.src_eps  = kSrcEps;
        const BufferView bufs[10] = {
            safe_view(p.blocks),
            safe_view(p.partial),
            safe_view(p.attn_q),
            safe_view(p.norm_w[0]),
            safe_view(p.norm_w[1]),
            safe_view(p.norm_w[2]),
            xq_buf,
            xk_buf,
            xv_buf,
            safe_view(p.out_tap),
        };
        s.dispatch_threadgroups(pso_visit_prep_norm_, R, 1, 1, 256, 1, 1, bufs, 10, &ap, sizeof(ap));
        if (overlap_base_dq) (void)dispatch_v080_vp_dequants(off_after_x);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    BufferView loop_y_view = dummy_buf_.view();
    BufferView loop_ss_view = dummy_buf_.view();
    const bool main_nv_v14 = (q_main == 1u || q_main == 6u);
    const bool v16_lc      = v016_loop_collapse_opt_ && v015_loop_collapse_opt_ && v014_loop_collapse_opt_;
    const bool v17_lc      = v017_loop_collapse_opt_ && v16_lc;
    const bool v14_split_ok = v014_loop_collapse_opt_ && split && (!use_nax) && fast_split_ok &&
                              ((D & 31u) == 0u) &&
                              (((vp.n_q | vp.n_gate | vp.n_k | vp.n_v) & (main_nv_v14 ? 31u : 15u)) == 0u) &&
                              (S == 1u || ((vp.n_q + vp.n_r + vp.n_gate + vp.n_sink) > 0u && vp.n_k > 0u && vp.n_v > 0u));
    const bool use_v14_split_loop_m8 = v14_split_ok && loop_par && (R >= 5u) && (R <= 16u);
    const bool use_v14_split_base_m8 = v14_split_ok && (!p.looped_pass) && (R >= 5u) && (R <= 16u) &&
                                       (!main_nv_v14 || R >= 6u);
    const bool use_v17_unified_p12_m2 = v17_lc && (!split) && (!use_nax) && fast_unified_ok &&
                                        (q_main == 3u) && loop_par && ((D & 31u) == 0u) && (R == 2u) &&
                                        (S == 1u || ((vp.n_q + vp.n_r + vp.n_gate + vp.n_sink) > 0u && vp.n_k > 0u && vp.n_v > 0u));
    const bool use_v16_unified_m8    = v16_lc && (!split) && (!use_nax) && fast_unified_ok &&
                                       ((D & 31u) == 0u) && (R >= 5u) && (R <= 16u) &&
                                       (S == 1u || ((vp.n_q + vp.n_r + vp.n_gate + vp.n_sink) > 0u && vp.n_k > 0u && vp.n_v > 0u));
    const bool use_v14_split_nv_m4_h4 = v014_loop_collapse_opt_ && split && (!use_nax) && fast_split_ok &&
                                        main_nv_v14 &&
                                        ((R == 4u) || (v015_loop_collapse_opt_ && R >= 2u && R <= 3u));
    if (p.looped_pass) {
        const uint32_t Sd = is_full ? 3u : 1u;
        BufferView out_streams[3] = { xq_buf, xk_buf, xv_buf };
        static const bool kLoopPrep2L = (std::getenv("DYNAMO_LOOP_PREP_1L") == nullptr);
        static const bool kNoInprojFromY = (std::getenv("DYNAMO_NO_INPROJ_FROM_Y") != nullptr);
        const bool main_nv_f = (q_main == 1u || q_main == 6u);
        const bool m1_split_align = (((vp.n_q | vp.n_gate | vp.n_k) & (main_nv_f ? 31u : 15u)) == 0u);
        const bool fuse_inproj_from_y = (!kNoInprojFromY) && loop_par &&
                                        (((R == 1u) &&
                                          (!split ? fast_unified_ok : (fast_split_ok && m1_split_align)) &&
                                          (S == 1u || ((vp.n_q + vp.n_r + vp.n_gate + vp.n_sink) > 0u && vp.n_k > 0u && vp.n_v > 0u))) ||
                                         use_v17_unified_p12_m2 ||
                                         use_v14_split_loop_m8 || use_v16_unified_m8);

        if (loop_par && R == 1u && !p.export_tap && !kLoopPrep2L) {
            // Optional 1-Launch SLC-Prefetched LoopPrep (`ink_loop_prep_all_m1`)
            const uint64_t ws_bytes = align_up(3ull * D * sizeof(float) + 3ull * 64ull * sizeof(uint16_t));
            BufferView dest_h_ws = scratch_slice(off, ws_bytes);
            off += ws_bytes;

            attn_abi::AttnResParams ap{};
            ap.T        = 1u;
            ap.D        = D;
            ap.N_blocks = p.num_blocks;
            ap.Q        = Sd;
            ap.S        = S;
            ap.Sd       = Sd;
            ap.G        = 64u;
            ap.flags    = p.is_layer0 ? 8u : 0u;
            ap.q_down   = qk_u32(p.ctrl_down[0].quant_kind);
            ap.q_gain   = qk_u32(p.ctrl_gain[0].quant_kind);
            ap.q_forget = qk_u32(p.ctrl_forget[0].quant_kind);
            ap.eps      = kRmsNormEps;
            ap.src_eps  = kSrcEps;

            const BufferView bufs[30] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.attn_q), safe_view(p.msgs_qkv),
                safe_view(p.ctrl_down[0].data),   safe_view(p.ctrl_down[0].scales),
                safe_view(p.ctrl_down[1].data),   safe_view(p.ctrl_down[1].scales),
                safe_view(p.ctrl_down[2].data),   safe_view(p.ctrl_down[2].scales),
                safe_view(p.ctrl_gain[0].data),   safe_view(p.ctrl_gain[0].scales),
                safe_view(p.ctrl_forget[0].data), safe_view(p.ctrl_forget[0].scales),
                safe_view(p.ctrl_gain[1].data),   safe_view(p.ctrl_gain[1].scales),
                safe_view(p.ctrl_forget[1].data), safe_view(p.ctrl_forget[1].scales),
                safe_view(p.ctrl_gain[2].data),   safe_view(p.ctrl_gain[2].scales),
                safe_view(p.ctrl_forget[2].data), safe_view(p.ctrl_forget[2].scales),
                safe_view(p.norm_w[0]), safe_view(p.norm_w[1]), safe_view(p.norm_w[2]),
                xq_buf, xk_buf, xv_buf,
                dest_h_ws,
                ctr_slot_view(slot, 1792, 64),
            };
            s.dispatch_threadgroups(pso_loop_prep_all_m1_, 16u, S, 1, 256, 1, 1, bufs, 30, &ap, sizeof(ap));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (loop_par) {
            // Unified 2-launch zero-spill 40-core LoopPrep across ALL R = 1..16 (saves -24 dispatches on R=2..16 verify!):
            // `ink_loop_prep_down_fused` (16xS x 128 thr) -> `ink_loop_gf_par` (36xS x 128 thr)
            const uint64_t dest_bytes = align_up(uint64_t(Sd) * R * D * sizeof(float));
            const uint64_t h_bytes    = align_up(uint64_t(S) * R * 64u * sizeof(uint16_t));
            BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
            BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;

            attn_abi::AttnResParams ap{};
            ap.T        = R;
            ap.D        = D;
            ap.N_blocks = p.num_blocks;
            ap.Q        = Sd;
            ap.S        = S;
            ap.Sd       = Sd;
            ap.G        = 64u;
            ap.flags    = (p.is_layer0 ? 8u : 0u) | (p.export_tap ? 16u : 0u);
            ap.q_down   = qk_u32(p.ctrl_down[0].quant_kind);
            ap.eps      = kRmsNormEps;
            ap.src_eps  = kSrcEps;
            const BufferView fbufs[14] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.partial), safe_view(p.attn_q),
                safe_view(p.msgs_qkv),
                safe_view(p.ctrl_down[0].data), safe_view(p.ctrl_down[0].scales),
                safe_view(p.ctrl_down[1].data), safe_view(p.ctrl_down[1].scales),
                safe_view(p.ctrl_down[2].data), safe_view(p.ctrl_down[2].scales),
                dest_f32, h_buf, safe_view(p.out_tap),
            };
            static const bool kLoopDown32 = (std::getenv("DYNAMO_LOOP_DOWN_32") != nullptr);
            const bool v16_pd_q = v16_lc && (R >= 2u) && ((D & 7u) == 0u) && (ap.G == 64u) &&
                                  (ap.q_down == 3u || ap.q_down == 4u);
            if (v16_pd_q) {
                s.dispatch_threadgroups((ap.q_down == 3u) ? pso_loop_prep_down_v16_p12_r2_ : pso_loop_prep_down_v16_fp8_r2_,
                                        4u, S, R, 256u, 1, 1, fbufs, 14, &ap, sizeof(ap));
            } else {
                bool v14_pd_bf_ok = v014_loop_collapse_opt_ && (ap.q_down == 0u) && ((D & 7u) == 0u) && !(R == 1u && kLoopDown32);
                if (v14_pd_bf_ok) {
                    for (uint32_t st = 0u; st < S; ++st) {
                        if ((p.ctrl_down[st].data.offset & 15ull) != 0ull) { v14_pd_bf_ok = false; break; }
                    }
                }
                const uint32_t down_tgs = v14_pd_bf_ok
                    ? ((R >= 2u) ? 8u : 16u)
                    : ((R == 1u && kLoopDown32) ? 32u : ((v080_r8_loop_opt_ && R >= 3u) ? 8u : 16u));
                s.dispatch_threadgroups(v14_pd_bf_ok ? pso_loop_prep_down_v14_bf16_ : pso_loop_prep_down_fused_,
                                        down_tgs, S, R, 256, 1, 1, fbufs, 14, &ap, sizeof(ap));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            encode_loop_gf_only(s, off, slot, S, Sd, R, dest_f32, p.msgs_qkv, h_buf,
                                p.ctrl_gain, p.ctrl_forget, p.norm_w, out_streams,
                                /*skip_norm_tail=*/fuse_inproj_from_y, &loop_y_view, &loop_ss_view);
            if (fuse_inproj_from_y) vp.flags |= 256u;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (loop_nax_v4) {
            const uint32_t d_rows = v080_chunk_pre_ ? v4_chunk_bt : R;
            const uint64_t dest_uh_b = align_up(uint64_t(Sd) * d_rows * D * sizeof(uint16_t));
            const uint64_t inv_wd_b  = align_up(uint64_t(Sd) * d_rows * sizeof(float));
            const uint64_t wl_b      = align_up(uint64_t(S)  * 64u * D * sizeof(uint16_t));
            const uint64_t wr_b      = align_up(uint64_t(S)  * 64u * D * sizeof(uint16_t));
            const uint64_t h_b       = align_up(uint64_t(S)  * v4_chunk_bt * 64u * sizeof(uint16_t));
            const uint64_t ysc_b     = align_up(uint64_t(S)  * v4_chunk_bt * sizeof(float));
            const uint64_t yh_b      = align_up(uint64_t(S)  * v4_chunk_bt * D * sizeof(uint16_t));
            const uint64_t ssp_b     = align_up(uint64_t(S)  * v4_chunk_bt * ceil_div(D, 64u) * sizeof(float));
            BufferView dest_uh  = scratch_slice(off, dest_uh_b); off += dest_uh_b;
            BufferView inv_wd   = scratch_slice(off, inv_wd_b);  off += inv_wd_b;
            BufferView w_l_half = scratch_slice(off, wl_b);      off += wl_b;
            BufferView w_r_bf   = scratch_slice(off, wr_b);      off += wr_b;
            BufferView h_buf    = scratch_slice(off, h_b);       off += h_b;
            BufferView y_sc     = scratch_slice(off, ysc_b);     off += ysc_b;
            BufferView y_half   = scratch_slice(off, yh_b);      off += yh_b;
            BufferView ss_part  = scratch_slice(off, ssp_b);     off += ssp_b;

            auto dispatch_ap = [&](uint32_t r0, uint32_t bt, bool do_dq) {
                attn_abi::AttnResParams ap{};
                ap.T = bt; ap.D = D; ap.N_blocks = p.num_blocks; ap.Q = Sd; ap.S = S; ap.Sd = Sd;
                ap.flags = (p.export_tap ? 16u : 0u) | 1024u | 2048u; // compact dest_uh + inv_wd!
                ap.row_offset = r0; ap.n_rows_chunk = R;
                ap.eps = kRmsNormEps; ap.src_eps = kSrcEps;
                const BufferView apbufs[7] = {
                    safe_view(p.blocks), safe_view(p.partial), safe_view(p.attn_q), safe_view(p.msgs_qkv),
                    dest_uh, inv_wd, safe_view(p.out_tap),
                };
                s.dispatch_threadgroups(pso_loop_attnres_pair_vec_, bt, 1, 1, 192, 1, 1, apbufs, 7, &ap, sizeof(ap));
                if (do_dq) encode_ctrl_down_dequant(s, S, p.ctrl_down, w_l_half, w_r_bf);
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            };
            if (!v080_chunk_pre_) dispatch_ap(0u, R, true);
            for (uint32_t r0 = 0u; r0 < R; r0 += v4_chunk_bt) {
                if (r0 > 0u) s.stage_barrier(StageBarrier::DispatchToDispatch);
                const uint32_t bt = std::min<uint32_t>(v4_chunk_bt, R - r0);
                if (v080_chunk_pre_) dispatch_ap(r0, bt, r0 == 0u);
                encode_loop_blend_nax_v4_chunk(s, S, Sd, r0, bt, R, v080_chunk_pre_,
                                               dest_uh, inv_wd, p.msgs_qkv,
                                               w_l_half, w_r_bf,
                                               h_buf, y_sc, y_half, ss_part,
                                               p.ctrl_down, p.ctrl_gain, p.ctrl_forget,
                                               p.norm_w, out_streams);
            }
            if (overlap_loop_dq) (void)dispatch_v080_vp_dequants(off_after_x + stage_a_need);
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (loop_nax_v2) {
            const uint64_t dest_bytes = align_up(uint64_t(Sd) * R * D * sizeof(float));
            const uint64_t wd_bytes   = align_up(uint64_t(Sd) * R * sizeof(float));
            BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
            BufferView wd_buf   = scratch_slice(off, wd_bytes);   off += wd_bytes;

            attn_abi::AttnResParams ap{};
            ap.T            = R;
            ap.D            = D;
            ap.N_blocks     = p.num_blocks;
            ap.Q            = Sd;
            ap.S            = S;
            ap.Sd           = Sd;
            ap.flags        = (p.export_tap ? 16u : 0u) | 1024u; // write wd_buf, skip pair!
            ap.row_offset   = 0u;
            ap.n_rows_chunk = R;
            ap.eps          = kRmsNormEps;
            ap.src_eps      = kSrcEps;
            const BufferView apbufs[7] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.attn_q), safe_view(p.msgs_qkv),
                dest_f32, wd_buf, safe_view(p.out_tap),
            };
            s.dispatch_threadgroups(pso_loop_attnres_pair_vec_, R, 1, 1, 192, 1, 1, apbufs, 7, &ap, sizeof(ap));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            encode_loop_blend_nax_direct(s, off, S, Sd, R, dest_f32, p.msgs_qkv, wd_buf,
                                         p.ctrl_down, p.ctrl_gain, p.ctrl_forget,
                                         p.norm_w, out_streams);
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            const uint64_t dest_bytes = align_up(uint64_t(Sd) * R * D * sizeof(float));
            BufferView dest_f32 = scratch_slice(off, dest_bytes);
            off += dest_bytes;
            {
                attn_abi::AttnResParams ap{};
                ap.T        = R;
                ap.D        = D;
                ap.N_blocks = p.num_blocks;
                ap.Q        = Sd;
                ap.S        = S;
                ap.Sd       = Sd;
                ap.flags    = p.export_tap ? 16u : 0u;
                ap.eps      = kRmsNormEps;
                ap.src_eps  = kSrcEps;
                const BufferView bufs[8] = {
                    safe_view(p.blocks),
                    safe_view(p.partial),
                    safe_view(p.partial),
                    safe_view(p.attn_q),
                    dummy_buf_.view(),
                    dummy_buf_.view(),
                    dest_f32,
                    safe_view(p.out_tap),
                };
                s.dispatch_threadgroups(pso_attnres_mix_, R, 1, 1, 256, 1, 1, bufs, 8, &ap, sizeof(ap));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            if (loop_nax) {
                encode_loop_blend_nax(s, off, S, Sd, R, dest_f32, p.msgs_qkv, p.ctrl_down, p.ctrl_gain,
                                      p.ctrl_forget, p.norm_w, out_streams);
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
                const uint32_t G_ctrl = 64u;
                const uint64_t pair_bytes = align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t));
                const uint64_t h_bytes    = align_up(uint64_t(kLoopBlendChunkRows) * G_ctrl * sizeof(uint16_t));
                const uint64_t gf_bytes   = align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float));
                BufferView pair_buf = scratch_slice(off, pair_bytes); off += pair_bytes;
                BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;
                BufferView gn_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;
                BufferView fg_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;

                for (uint32_t r0 = 0; r0 < R; r0 += kLoopBlendChunkRows) {
                    const uint32_t bt = std::min(kLoopBlendChunkRows, R - r0);
                    for (uint32_t st = 0; st < S; ++st) {
                        const uint32_t ds = (Sd == 1u) ? 0u : st;
                        BufferView d_sub = dest_f32.slice((uint64_t(ds) * R + r0) * D * sizeof(float),
                                                          uint64_t(bt) * D * sizeof(float));
                        BufferView m_sub = safe_view(p.msgs_qkv).slice((uint64_t(st) * R + r0) * D * sizeof(float),
                                                                       uint64_t(bt) * D * sizeof(float));
                        BufferView x_sub = out_streams[st].slice(uint64_t(r0) * D * sizeof(uint16_t),
                                                                 uint64_t(bt) * D * sizeof(uint16_t));

                        attn_abi::AttnResParams lp{};
                        lp.T            = bt;
                        lp.D            = D;
                        lp.S            = 1u;
                        lp.Sd           = 1u;
                        lp.G            = G_ctrl;
                        lp.q_down       = qk_u32(p.ctrl_down[st].quant_kind);
                        lp.q_gain       = qk_u32(p.ctrl_gain[st].quant_kind);
                        lp.q_forget     = qk_u32(p.ctrl_forget[st].quant_kind);
                        lp.row_offset   = 0u;
                        lp.n_rows_chunk = bt;
                        lp.stream_idx   = 0u;
                        lp.eps          = kRmsNormEps;
                        lp.src_eps      = kSrcEps;

                        const BufferView pair_bufs[3] = { d_sub, m_sub, pair_buf };
                        s.dispatch_threadgroups(pso_loop_blend_pair_, bt, 1, 1, 256, 1, 1, pair_bufs, 3, &lp, sizeof(lp));
                        s.stage_barrier(StageBarrier::DispatchToDispatch);

                        const BufferView down_bufs[4] = {
                            pair_buf,
                            safe_view(p.ctrl_down[st].data),
                            safe_view(p.ctrl_down[st].scales),
                            h_buf,
                        };
                        s.dispatch_threadgroups(pso_loop_blend_down_, G_ctrl, bt, 1, 256, 1, 1, down_bufs, 4, &lp, sizeof(lp));
                        s.stage_barrier(StageBarrier::DispatchToDispatch);

                        const bool use_nax_gf = (!p.in_proj.exact_rows) && (bt >= 16u) && (lp.q_gain == 0u) && (lp.q_forget == 0u);
                        if (use_nax_gf) {
                            const BufferView gf_bufs[5] = {
                                h_buf,
                                safe_view(p.ctrl_gain[st].data),
                                safe_view(p.ctrl_forget[st].data),
                                gn_buf,
                                fg_buf,
                            };
                            s.dispatch_threadgroups(pso_loop_blend_gf_nax_,
                                                    ceil_div(D, 64u), ceil_div(bt, 64u), 1,
                                                    128, 1, 1, gf_bufs, 5, &lp, sizeof(lp));
                            s.stage_barrier(StageBarrier::DispatchToDispatch);

                            const BufferView yn_bufs[6] = {
                                d_sub, m_sub, gn_buf, fg_buf, safe_view(p.norm_w[st]), x_sub,
                            };
                            s.dispatch_threadgroups(pso_loop_blend_yn_, bt, 1, 1, 256, 1, 1, yn_bufs, 6, &lp, sizeof(lp));
                        } else {
                            const BufferView gn_bufs[9] = {
                                d_sub,
                                m_sub,
                                h_buf,
                                safe_view(p.ctrl_gain[st].data),
                                safe_view(p.ctrl_gain[st].scales),
                                safe_view(p.ctrl_forget[st].data),
                                safe_view(p.ctrl_forget[st].scales),
                                safe_view(p.norm_w[st]),
                                x_sub,
                            };
                            s.dispatch_threadgroups(pso_loop_blend_gate_norm_, bt, 1, 1, 256, 1, 1, gn_bufs, 9, &lp, sizeof(lp));
                        }
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                }
            }
        }
    }

    // Stage B: Upgraded InProj (`m1`/`m4`/`m8`) or NAX (`BM=16` for R=8..31, `BM=64` for R>=32, native `half x fp8_e4m3` + lossless `half` NVFP4!)
    if (!split) {
        if (use_v090_vp_unified) {
            BufferView w_dq_view = safe_view(p.in_proj.w_unified.data);
            if (q_main == 3u) {
                w_dq_view = scratch_slice(off_after_x, w_dq_need);
                const uint32_t dq_p[2] = { n_uni_all, D };
                const BufferView dq_bufs[3] = {
                    safe_view(p.in_proj.w_unified.data),
                    safe_view(p.in_proj.w_unified.scales),
                    w_dq_view,
                };
                s.dispatch_threadgroups(pso_vp_dequant_p12_to_bf16_, n_uni_all, 1, 1,
                                        256, 1, 1, dq_bufs, 3, dq_p, sizeof(dq_p));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            const uint32_t t_all = ceil_div(vp.n_q, 128u) + ceil_div(vp.n_r, 128u) +
                                   ceil_div(vp.n_gate, 128u) + ceil_div(vp.n_sink, 128u) +
                                   ceil_div(vp.n_k, 128u) + ceil_div(vp.n_v, 128u) +
                                   ceil_div(vp.n_kt, 128u) + ceil_div(vp.n_vt, 128u);
            const uint32_t tiles_m = ceil_div(R, 128u);
            const uint32_t swz_log = (R >= 256u) ? 3u : 0u;
            const BufferView ubufs[12] = {
                w_dq_view, xq_buf, xk_buf, xv_buf,
                safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate), safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
            };
            s.dispatch_threadgroups(pso_vp_inproj_unified_dq_bf_128x128_,
                                    t_all << swz_log, ceil_div(tiles_m, 1u << swz_log), 1,
                                    256, 1, 1, ubufs, 12, &vp, sizeof(vp));
        } else if (use_nax) {
            const BufferView bufs[13] = {
                xq_buf, xk_buf, xv_buf,
                safe_view(p.in_proj.w_unified.data),
                safe_view(p.in_proj.w_unified.scales),
                safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate), safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
            };
            const uint32_t tot_tiles = ceil_div(vp.n_q, 64u) + ceil_div(vp.n_r, 64u) +
                                       ceil_div(vp.n_gate, 64u) + ceil_div(vp.n_sink, 64u) +
                                       ceil_div(vp.n_k, 64u) + ceil_div(vp.n_v, 64u) +
                                       ceil_div(vp.n_kt, 64u) + ceil_div(vp.n_vt, 64u);
            const bool use_bm16 = (R < 32u);
            s.dispatch_threadgroups(use_bm16 ? pso_in_proj_nax_bm16_ : pso_in_proj_nax_,
                                    tot_tiles, ceil_div(R, use_bm16 ? 16u : 64u), 1,
                                    128, 1, 1, bufs, 13, &vp, sizeof(vp));
        } else if (fast_unified_ok) {
            const BufferView bufs[14] = {
                xq_buf, xk_buf, xv_buf,
                safe_view(p.in_proj.w_unified.data),
                safe_view(p.in_proj.w_unified.scales),
                safe_view(p.in_proj.w_unified.amax),
                safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate), safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
            };
            const uint32_t total_rows = vp.n_q + vp.n_r + vp.n_gate + vp.n_sink +
                                        vp.n_k + vp.n_v + vp.n_kt + vp.n_vt;
            const bool is_nv = (q_main == 1u || q_main == 6u);
            if (R == 1u) {
                const uint32_t rows_tg = is_nv ? 32u : 16u;
                const uint32_t b_k     = vp.n_q + vp.n_r + vp.n_gate + vp.n_sink;
                const uint32_t n_m1    = ceil_div(b_k, rows_tg) + ceil_div(vp.n_k, rows_tg) + ceil_div(vp.n_v, rows_tg) +
                                         ceil_div(vp.n_kt, rows_tg) + ceil_div(vp.n_vt, rows_tg);
                const BufferView m1_bufs[19] = {
                    bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
                    bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
                    loop_y_view, loop_ss_view,
                    safe_view(p.norm_w[0]), safe_view(p.norm_w[1]), safe_view(p.norm_w[2]),
                };
                s.dispatch_threadgroups(pso_in_proj_m1_[q_slot], n_m1, 1, 1,
                                        256, 1, 1, m1_bufs, 19, &vp, sizeof(vp));
            } else if (use_v17_unified_p12_m2 || use_v16_unified_m8) {
                const uint32_t rows_tg = use_v17_unified_p12_m2 ? 8u : (is_nv ? 32u : 16u);
                const uint32_t thr_u   = use_v17_unified_p12_m2 ? 128u : 256u;
                const uint32_t b_k     = vp.n_q + vp.n_r + vp.n_gate + vp.n_sink;
                const uint32_t n_tiles = ceil_div(b_k, rows_tg) + ceil_div(vp.n_k, rows_tg) + ceil_div(vp.n_v, rows_tg) +
                                         ceil_div(vp.n_kt, rows_tg) + ceil_div(vp.n_vt, rows_tg);
                const uint32_t gy      = use_v17_unified_p12_m2 ? 1u : ceil_div(R, 8u);
                const BufferView u16_bufs[19] = {
                    bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
                    bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
                    loop_y_view, loop_ss_view,
                    safe_view(p.norm_w[0]), safe_view(p.norm_w[1]), safe_view(p.norm_w[2]),
                };
                const MetalPipeline& u_pso = use_v17_unified_p12_m2 ? pso_in_proj_unified_v17_p12_m2_
                                                                    : pso_in_proj_unified_v16_m8_[q_slot];
                s.dispatch_threadgroups(u_pso, n_tiles, gy, 1, thr_u, 1, 1, u16_bufs, 19, &vp, sizeof(vp));
            } else {
                if (R <= 4u) {
                    const uint32_t n_tiles = is_nv ? ceil_div(total_rows, 16u) : ceil_div(total_rows, 8u);
                    s.dispatch_threadgroups(pso_in_proj_m4_[q_slot], n_tiles, ceil_div(R, 4u), 1,
                                            128, 1, 1, bufs, 14, &vp, sizeof(vp));
                } else if (v012_r8_loop_opt_) {
                    const uint32_t n_tiles = is_nv ? ceil_div(total_rows, 16u) : ceil_div(total_rows, 4u);
                    s.dispatch_threadgroups(pso_in_proj_m8_v12_[q_slot], n_tiles, ceil_div(R, 8u), 1,
                                            128, 1, 1, bufs, 14, &vp, sizeof(vp));
                } else {
                    const uint32_t n_tiles = is_nv ? ceil_div(total_rows, 16u) : ceil_div(total_rows, 8u);
                    s.dispatch_threadgroups(pso_in_proj_m8_[q_slot], n_tiles, ceil_div(R, 8u), 1,
                                            128, 1, 1, bufs, 14, &vp, sizeof(vp));
                }
            }
        } else {
            const BufferView bufs[13] = {
                xq_buf, xk_buf, xv_buf,
                safe_view(p.in_proj.w_unified.data),
                safe_view(p.in_proj.w_unified.scales),
                safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate), safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
            };
            const uint32_t total_rows = vp.n_q + vp.n_r + vp.n_gate + vp.n_sink +
                                        vp.n_k + vp.n_v + vp.n_kt + vp.n_vt;
            s.dispatch_threadgroups(pso_in_proj_simt_, ceil_div(total_rows, 8u), 1, 1,
                                    256, 1, 1, bufs, 13, &vp, sizeof(vp));
        }
    } else {
        if (use_half_nax) {
            BufferView hq_buf = scratch_slice(off, stream_bf16_bytes); off += stream_bf16_bytes;
            BufferView hk_buf = hq_buf;
            BufferView hv_buf = hq_buf;
            if (S == 3u) {
                hk_buf = scratch_slice(off, stream_bf16_bytes); off += stream_bf16_bytes;
                hv_buf = scratch_slice(off, stream_bf16_bytes); off += stream_bf16_bytes;
            }
            const uint64_t rsc_bytes = align_up(uint64_t(S) * R * sizeof(float));
            BufferView row_sc_buf = scratch_slice(off, rsc_bytes); off += rsc_bytes;

            const BufferView cbufs[7] = { xq_buf, xk_buf, xv_buf, hq_buf, hk_buf, hv_buf, row_sc_buf };
            s.dispatch_threadgroups(pso_cast_bf16_to_half_guarded_, R, S, 1, 256, 1, 1, cbufs, 7, &vp, sizeof(vp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView nbufs[24] = {
                xq_buf, xk_buf, xv_buf,
                hq_buf, hk_buf, hv_buf, row_sc_buf,
                safe_view(p.in_proj.w_main.data),
                safe_view(p.in_proj.w_main.scales),
                safe_view(p.in_proj.w_main.amax),
                safe_view(p.in_proj.w_r.data),
                safe_view(p.in_proj.w_r.scales),
                safe_view(p.in_proj.w_sink.data),
                safe_view(p.in_proj.w_sink.scales),
                safe_view(p.in_proj.w_kv_taps.data),
                safe_view(p.in_proj.w_kv_taps.scales),
                safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate), safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
            };
            const uint32_t tot_tiles = ceil_div(vp.n_q, 64u) + ceil_div(vp.n_gate, 64u) +
                                       ceil_div(vp.n_k, 64u) + ceil_div(vp.n_v, 64u) +
                                       ceil_div(vp.n_r, 64u) + ceil_div(vp.n_sink, 64u) +
                                       ceil_div(vp.n_kt, 64u) + ceil_div(vp.n_vt, 64u);
            const bool use_bm16 = (R < 32u);
            s.dispatch_threadgroups(use_bm16 ? pso_in_proj_split_nax_half_bm16_ : pso_in_proj_split_nax_half_,
                                    tot_tiles, ceil_div(R, use_bm16 ? 16u : 64u), 1,
                                    128, 1, 1, nbufs, 24, &vp, sizeof(vp));
        } else if (use_v080_vp_inproj) {
            if (!v080_did_dq) {
                if (dispatch_v080_vp_dequants(off_after_x)) {
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }
            const uint32_t t_main_128 = ceil_div(vp.n_q, 128u) + ceil_div(vp.n_gate, 128u) +
                                        ceil_div(vp.n_k, 128u) + ceil_div(vp.n_v, 128u);
            const uint32_t swz_log = (R >= 256u) ? 3u : 0u;
            if (use_v014_vp_inproj) {
                const uint32_t tiles_m = ceil_div(R, 64u);
                const BufferView mbufs[8] = {
                    v080_w_dq_view, xq_buf, xk_buf, xv_buf,
                    safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_gate),
                    safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                };
                s.dispatch_threadgroups(pso_vp_inproj_main_dq_bf_64x128_v14_,
                                        t_main_128 << swz_log, ceil_div(tiles_m, 1u << swz_log), 1,
                                        128, 1, 1, mbufs, 8, &vp, sizeof(vp));
            } else {
                const uint32_t tiles_m = ceil_div(R, 128u);
                const BufferView mbufs[9] = {
                    v080_w_dq_view, safe_view(p.in_proj.w_main.amax),
                    xq_buf, xk_buf, xv_buf,
                    safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_gate),
                    safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                };
                s.dispatch_threadgroups(v011_prefill_opt_ ? pso_vp_inproj_main_dq_bf_128x128_v11_ : pso_vp_inproj_main_dq_bf_128x128_,
                                        t_main_128 << swz_log, ceil_div(tiles_m, 1u << swz_log), 1,
                                        256, 1, 1, mbufs, 9, &vp, sizeof(vp));
            }
            const uint32_t t_aux = ceil_div(vp.n_r, 64u) + ceil_div(vp.n_sink, 64u) +
                                   ceil_div(vp.n_kt, 64u) + ceil_div(vp.n_vt, 64u);
            if (use_v011_aux_dq) {
                const BufferView abufs[10] = {
                    xq_buf, xk_buf, xv_buf,
                    v080_wr_bf, v080_ws_bf, v080_wt_bf,
                    safe_view(p.in_proj.out_r), safe_view(p.in_proj.out_sink),
                    safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
                };
                s.dispatch_threadgroups(pso_vp_inproj_aux_dq_bf_,
                                        t_aux, ceil_div(R, 64u), 1,
                                        128, 1, 1, abufs, 10, &vp, sizeof(vp));
            } else {
                const BufferView abufs[13] = {
                    xq_buf, xk_buf, xv_buf,
                    safe_view(p.in_proj.w_r.data), safe_view(p.in_proj.w_r.scales),
                    safe_view(p.in_proj.w_sink.data), safe_view(p.in_proj.w_sink.scales),
                    safe_view(p.in_proj.w_kv_taps.data), safe_view(p.in_proj.w_kv_taps.scales),
                    safe_view(p.in_proj.out_r), safe_view(p.in_proj.out_sink),
                    safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
                };
                s.dispatch_threadgroups(pso_vp_inproj_aux_nax_,
                                        t_aux, ceil_div(R, 64u), 1,
                                        128, 1, 1, abufs, 13, &vp, sizeof(vp));
            }
        } else if (use_nax) {
            const BufferView bufs[20] = {
                xq_buf, xk_buf, xv_buf,
                safe_view(p.in_proj.w_main.data),
                safe_view(p.in_proj.w_main.scales),
                safe_view(p.in_proj.w_main.amax),
                safe_view(p.in_proj.w_r.data),
                safe_view(p.in_proj.w_r.scales),
                safe_view(p.in_proj.w_sink.data),
                safe_view(p.in_proj.w_sink.scales),
                safe_view(p.in_proj.w_kv_taps.data),
                safe_view(p.in_proj.w_kv_taps.scales),
                safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate), safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
            };
            const uint32_t tot_tiles = ceil_div(vp.n_q, 64u) + ceil_div(vp.n_gate, 64u) +
                                       ceil_div(vp.n_k, 64u) + ceil_div(vp.n_v, 64u) +
                                       ceil_div(vp.n_r, 64u) + ceil_div(vp.n_sink, 64u) +
                                       ceil_div(vp.n_kt, 64u) + ceil_div(vp.n_vt, 64u);
            s.dispatch_threadgroups(pso_in_proj_split_nax_, tot_tiles, ceil_div(R, 64u), 1,
                                    128, 1, 1, bufs, 20, &vp, sizeof(vp));
        } else {
            const BufferView bufs[20] = {
                xq_buf, xk_buf, xv_buf,
                safe_view(p.in_proj.w_main.data),
                safe_view(p.in_proj.w_main.scales),
                safe_view(p.in_proj.w_main.amax),
                safe_view(p.in_proj.w_r.data),
                safe_view(p.in_proj.w_r.scales),
                safe_view(p.in_proj.w_sink.data),
                safe_view(p.in_proj.w_sink.scales),
                safe_view(p.in_proj.w_kv_taps.data),
                safe_view(p.in_proj.w_kv_taps.scales),
                safe_view(p.in_proj.out_q), safe_view(p.in_proj.out_r),
                safe_view(p.in_proj.out_gate), safe_view(p.in_proj.out_sink),
                safe_view(p.in_proj.out_k), safe_view(p.in_proj.out_v),
                safe_view(p.in_proj.out_k_taps), safe_view(p.in_proj.out_v_taps),
            };
            if (fast_split_ok) {
                const uint32_t n_main   = vp.n_q + vp.n_gate + vp.n_k + vp.n_v;
                const bool     main_nv  = (q_main == 1u || q_main == 6u);
                const bool     m1_tg_ok = (((vp.n_q | vp.n_gate | vp.n_k) & (main_nv ? 31u : 15u)) == 0u);
                if (R == 1u && m1_tg_ok) {
                    const uint32_t t_main = main_nv ? ceil_div(n_main, 32u) : ceil_div(n_main, 16u);
                    const uint32_t t_r    = ceil_div(vp.n_r, 16u);
                    const uint32_t t_sink = ceil_div(vp.n_sink, 16u);
                    const uint32_t t_kt   = is_full ? ceil_div(vp.n_kt, 16u) : 0u;
                    const uint32_t t_vt   = is_full ? ceil_div(vp.n_vt, 16u) : 0u;
                    const uint32_t n_m1   = t_main + t_r + t_sink + t_kt + t_vt;
                    const BufferView m1_bufs[25] = {
                        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
                        bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
                        bufs[14], bufs[15], bufs[16], bufs[17], bufs[18], bufs[19],
                        loop_y_view, loop_ss_view,
                        safe_view(p.norm_w[0]), safe_view(p.norm_w[1]), safe_view(p.norm_w[2]),
                    };
                    s.dispatch_threadgroups(pso_in_proj_split_m1_[q_slot], n_m1, 1, 1,
                                            256, 1, 1, m1_bufs, 25, &vp, sizeof(vp));
                } else if (use_v14_split_loop_m8 || use_v14_split_base_m8) {
                    const uint32_t t_main  = main_nv ? ceil_div(n_main, 32u) : ceil_div(n_main, 16u);
                    const uint32_t t_r     = ceil_div(vp.n_r, 16u);
                    const uint32_t t_sink  = ceil_div(vp.n_sink, 16u);
                    const uint32_t t_kt    = is_full ? ceil_div(vp.n_kt, 16u) : 0u;
                    const uint32_t t_vt    = is_full ? ceil_div(vp.n_vt, 16u) : 0u;
                    const uint32_t n_tiles = t_main + t_r + t_sink + t_kt + t_vt;
                    const BufferView v14_bufs[25] = {
                        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
                        bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
                        bufs[14], bufs[15], bufs[16], bufs[17], bufs[18], bufs[19],
                        loop_y_view, loop_ss_view,
                        safe_view(p.norm_w[0]), safe_view(p.norm_w[1]), safe_view(p.norm_w[2]),
                    };
                    const MetalPipeline& v14_pso = (main_nv && v015_loop_collapse_opt_)
                        ? pso_in_proj_split_v15_nvfp4_w8_m8_ : pso_in_proj_split_v14_m8_[q_slot];
                    s.dispatch_threadgroups(v14_pso, n_tiles, ceil_div(R, 8u), 1, 256, 1, 1, v14_bufs, 25, &vp, sizeof(vp));
                } else if (use_v14_split_nv_m4_h4) {
                    const uint32_t t_main  = ceil_div(n_main, 16u);
                    const uint32_t t_r     = ceil_div(vp.n_r, 4u);
                    const uint32_t t_sink  = ceil_div(vp.n_sink, 4u);
                    const uint32_t t_taps  = is_full ? ceil_div(vp.n_kt + vp.n_vt, 4u) : 0u;
                    const uint32_t n_tiles = t_main + t_r + t_sink + t_taps;
                    const MetalPipeline& h4_pso = (R <= 2u && v015_loop_collapse_opt_)
                        ? pso_in_proj_split_v15_nvfp4_m2_h4_ : pso_in_proj_split_v14_nvfp4_m4_h4_;
                    s.dispatch_threadgroups(h4_pso, n_tiles, (R <= 2u && v015_loop_collapse_opt_) ? 1u : ceil_div(R, 4u), 1,
                                            128, 1, 1, bufs, 20, &vp, sizeof(vp));
                } else {
                    if (R <= 4u) {
                        const uint32_t t_main  = main_nv ? ceil_div(n_main, 16u) : ceil_div(n_main, 8u);
                        const uint32_t t_r     = ceil_div(vp.n_r, 8u);
                        const uint32_t t_sink  = ceil_div(vp.n_sink, 8u);
                        const uint32_t t_taps  = is_full ? ceil_div(vp.n_kt + vp.n_vt, 8u) : 0u;
                        const uint32_t n_tiles = t_main + t_r + t_sink + t_taps;
                        s.dispatch_threadgroups(pso_in_proj_split_m4_[q_slot], n_tiles, ceil_div(R, 4u), 1,
                                                128, 1, 1, bufs, 20, &vp, sizeof(vp));
                    } else if (v012_r8_loop_opt_) {
                        const uint32_t t_main  = main_nv ? ceil_div(n_main, 16u) : ceil_div(n_main, 4u);
                        const uint32_t t_r     = ceil_div(vp.n_r, 4u);
                        const uint32_t t_sink  = ceil_div(vp.n_sink, 4u);
                        const uint32_t t_taps  = is_full ? ceil_div(vp.n_kt + vp.n_vt, 4u) : 0u;
                        const uint32_t n_tiles = t_main + t_r + t_sink + t_taps;
                        s.dispatch_threadgroups(pso_in_proj_split_m8_v12_[q_slot], n_tiles, ceil_div(R, 8u), 1,
                                                128, 1, 1, bufs, 20, &vp, sizeof(vp));
                    } else {
                        const uint32_t t_main  = main_nv ? ceil_div(n_main, 16u) : ceil_div(n_main, 8u);
                        const uint32_t t_r     = ceil_div(vp.n_r, 8u);
                        const uint32_t t_sink  = ceil_div(vp.n_sink, 8u);
                        const uint32_t t_taps  = is_full ? ceil_div(vp.n_kt + vp.n_vt, 8u) : 0u;
                        const uint32_t n_tiles = t_main + t_r + t_sink + t_taps;
                        s.dispatch_threadgroups(pso_in_proj_split_m8_[q_slot], n_tiles, ceil_div(R, 8u), 1,
                                                128, 1, 1, bufs, 20, &vp, sizeof(vp));
                    }
                }
            } else {
                const uint32_t total_rows = vp.n_q + vp.n_gate + vp.n_k + vp.n_v +
                                            vp.n_r + vp.n_sink + (is_full ? (vp.n_kt + vp.n_vt) : 0u);
                s.dispatch_threadgroups(pso_in_proj_split_simt_, ceil_div(total_rows, 8u), 1, 1,
                                        256, 1, 1, bufs, 20, &vp, sizeof(vp));
            }
        }
    }
}

void AttnDispatcher::encode_attn_decode_fused(MetalCommandStream& s, const AttnDecodeFusedDispatch& p) {
    const uint32_t R = std::clamp(p.num_rows, 1u, 16u);
    const uint32_t H = kNumQHeads;    // 24
    const uint32_t Hk = kNumKVHeads;  // 8
    const uint32_t Dh = kHeadDim;     // 128
    const uint32_t d_rel = kDRel;     // 16
    const uint32_t E_rel = kRelExtent;// 1024
    const uint32_t slot = next_ring_slot(s);

    attn_abi::AttnDecodeParams ap{};
    ap.R           = R;
    ap.H           = H;
    ap.Hk          = Hk;
    ap.Dh          = Dh;
    ap.d_rel       = d_rel;
    ap.E_rel       = E_rel;
    ap.window      = p.is_full_visit ? 0u : kSlidingWindow;
    ap.ring_cap    = p.ring_capacity;
    ap.page_tokens = p.page_tokens;
    ap.conv_rr     = kConvRingRows; // 19
    ap.pos0        = p.pos0;
    ap.kv_dtype    = static_cast<uint32_t>(p.kv_dtype);
    ap.tau_floor   = kLogScalingNFloor;
    ap.qk_clip     = kQkL2Clip;
    ap.rel_clip    = kRelL2Clip;
    ap.eps         = kRmsNormEps;
    ap.src_eps     = kSrcEps;
    ap.scale       = kAttnScale;
    ap.cscale      = p.is_full_visit ? kConvScaleDyn : kConvScaleStatic;
    ap.tau_alpha   = kLogScalingAlpha;

    bool any_pos = false;
    bool any_mask = false;
    for (uint32_t r = 0; r < R; ++r) {
        if (p.pos_lane[r] != 0u) any_pos = true;
        if (p.ancestor_mask[r] != 0u) any_mask = true;
    }
    const bool use_stored_tree = (!any_pos && !any_mask && tree_active_ && R == tree_R_);
    const uint32_t stored_base_off = use_stored_tree ? (p.pos0 - tree_pos_lane_[0]) : 0u;
    uint32_t max_vis = 1u;
    uint32_t max_pos_all = p.pos0;
    bool has_tree = false;
    for (uint32_t r = 0; r < R; ++r) {
        ap.pos_lane[r] = any_pos ? p.pos_lane[r]
                       : (use_stored_tree ? (tree_pos_lane_[r] + stored_base_off) : (p.pos0 + r));
        const uint32_t def_mask = (1u << (r + 1u)) - 1u;
        ap.ancestor_mask[r] = any_mask ? (p.ancestor_mask[r] | (1u << r))
                            : (use_stored_tree ? tree_anc_mask_[r] : def_mask);
        if (ap.pos_lane[r] != (p.pos0 + r) || ap.ancestor_mask[r] != def_mask) {
            has_tree = true;
        }
        const uint32_t pos = ap.pos_lane[r];
        max_pos_all = std::max(max_pos_all, pos);
        const uint32_t lo = (p.is_full_visit || pos + 1u <= ap.window) ? 0u : (pos + 1u - ap.window);
        max_vis = std::max(max_vis, pos - lo + 1u);
    }
    ap.max_vis = max_vis;
    if (has_tree) {
        if (use_stored_tree) {
            for (uint32_t i = 0; i < 4u; ++i) ap.tree_parent[i] = tree_parent_pk_[i];
        } else {
            const uint32_t rmask = (R >= 16u) ? 0xFFFFu : ((1u << R) - 1u);
            for (uint32_t r = 0; r < R; ++r) {
                uint32_t m = (ap.ancestor_mask[r] & ~(1u << r)) & rmask;
                int8_t pr = int8_t(-1);
                uint32_t best_pos = 0u;
                bool found = false;
                while (m != 0u) {
                    const uint32_t j = uint32_t(__builtin_ctz(m));
                    m &= (m - 1u);
                    if (!found || ap.pos_lane[j] >= best_pos) {
                        best_pos = ap.pos_lane[j];
                        pr = static_cast<int8_t>(j);
                        found = true;
                    }
                }
                const uint32_t pb = static_cast<uint32_t>(static_cast<uint8_t>(pr));
                ap.tree_parent[r >> 2u] |= (pb << ((r & 3u) * 8u));
            }
        }
    }

    const bool interleaved_pq = (R > 1u) && p.r_raw.buffer == p.q_raw.buffer &&
                                (p.r_raw.offset > p.q_raw.offset) &&
                                ((p.r_raw.offset - p.q_raw.offset) == uint64_t(H * Dh) * sizeof(uint16_t));
    ap.nq_stride = interleaved_pq
        ? uint32_t(p.q_raw.size / (uint64_t(R) * sizeof(uint16_t)))
        : (H * Dh);
    if (interleaved_pq && ap.nq_stride < H * Dh) ap.nq_stride = H * Dh;
    const bool interleaved_kv = (R > 1u) && interleaved_pq && p.k_raw.buffer == p.q_raw.buffer &&
                                p.k_raw.offset > p.q_raw.offset;
    ap.pkv_stride = interleaved_kv ? ap.nq_stride : (Hk * Dh);

    ap.flags = (p.is_full_visit ? 1u : 0u) |
               (p.open_verify ? 2u : 0u) |
               (p.exact_rows ? 4u : 0u) |
               (has_tree ? 8u : 0u) |
               (!p.is_full_visit ? 16u : 0u) |
               (p.kv_hot_bf16.valid() ? 64u : 0u) |
               (interleaved_pq ? 128u : 0u);

    static const bool kLegacyAttn    = (std::getenv("DYNAMO_ATTN_LEGACY") != nullptr);
    static const bool kAttnOld8x16   = (std::getenv("DYNAMO_ATTN_8X16") != nullptr);
    static const bool kNoNaxVerify   = (std::getenv("DYNAMO_NO_NAX_VERIFY_ATTN") != nullptr);
    static const uint32_t kMaxZNax = []() -> uint32_t {
        const char* e = std::getenv("DYNAMO_ATTN_NAX_MAX_Z");
        return e ? std::max<uint32_t>(2u, static_cast<uint32_t>(std::strtoul(e, nullptr, 10))) : 20u;
    }();

    // 1. Single-launch chunked / NAX path (BF16 KV, linear chain & tree verify, R <= 16):
    if (!kLegacyAttn && p.kv_dtype == KVDtype::BF16 && R <= 16u) {
        // 1a0. v0.10.0/v0.11.0 Exact-Chunk Direct-Device BF16 NAX (`Full` + `SWA-1024`, strict 0-bit-diff `R=1 == R=2..16` & `Tree R=12`!)
        //      Regime map (strictly a function of `pos`, split on linear straddle -> 100% 0-bit-diff `R=1 == R=2..16`!):
        //        - SWA  (v0.11.0): `pos >= swa_min_pos` -> `w8c256` (8-warp CH=256 N_TI=1, 40/80 TGs = 0 wave tail on M5 Max!)
        //        - Full (v0.11.0): `[full_w8_min_pos, full_w4_min_pos)` -> `w8c256`; `>= full_w4_min_pos` -> `w4c512`
        //        - Full (v0.10.0 rollback): `>= 2048` -> `w4c512`
        const bool bf16_exact_nax_ok = v010_bf16_nax_opt_ && (p.exact_rows || has_tree) &&
                                       (!kNoNaxVerify) && (!kAttnOld8x16) &&
                                       (p.is_full_visit
                                            ? ((ap.page_tokens & 31u) == 0u)
                                            : (v011_bf16_swa_nax_opt_ && (ap.ring_cap >= ap.window + 16u)));
        const bool use_bf16_v13 = v013_batch_attn_opt_ && v011_bf16_swa_nax_opt_;
        const bool use_bf16_v14 = use_bf16_v13 && v014_wht_opt_;
        auto bf16_nax_regime = [&](uint32_t pos) -> int {
            // Returns -1 = SIMT, 0 = w4c512, 1 = w8c256, 2 = w4c1024, 3 = w4c128 (v14 SWA!)
            if (!bf16_exact_nax_ok) return -1;
            if (!p.is_full_visit) {
                return (pos >= v011_bf16_swa_min_pos_) ? (use_bf16_v14 ? 3 : 1) : -1;
            }
            if (!v011_bf16_swa_nax_opt_) {
                return (pos >= 2048u) ? 0 : -1;
            }
            if (use_bf16_v13 && pos >= 8256u) return 2;
            if (pos >= v011_bf16_full_w4_min_pos_) return 0;
            if (pos >= v011_bf16_full_w8_min_pos_) return 1;
            return -1;
        };
        const int reg0 = bf16_nax_regime(p.pos0);
        if (bf16_exact_nax_ok && (!has_tree) && (R > 1u)) {
            uint32_t r_split = R;
            for (uint32_t r = 1u; r < R; ++r) {
                if (bf16_nax_regime(p.pos0 + r) != reg0) {
                    r_split = r;
                    break;
                }
            }
            if (r_split < R) {
                const uint32_t r_lo = r_split;
                const uint32_t r_hi = R - r_lo;
                auto slice_rows = [&](const BufferView& v, uint32_t row0, uint32_t cnt, uint32_t row_elems) -> BufferView {
                    if (!v.valid()) return v;
                    const uint64_t off = uint64_t(row0) * row_elems * sizeof(uint16_t);
                    const uint64_t sz  = std::min<uint64_t>(v.size > off ? (v.size - off) : 0ull,
                                                            uint64_t(cnt) * row_elems * sizeof(uint16_t));
                    return v.slice(off, sz);
                };
                const uint32_t r_el  = interleaved_pq ? ap.nq_stride : (H * d_rel);
                const uint32_t s_el  = interleaved_pq ? ap.nq_stride : H;
                const uint32_t kt_el = Hk * 4u;
                auto mk_sub = [&](uint32_t row0, uint32_t cnt) {
                    AttnDecodeFusedDispatch sub = p;
                    sub.pos0      = p.pos0 + row0;
                    sub.num_rows  = cnt;
                    sub.q_raw     = slice_rows(p.q_raw,     row0, cnt, ap.nq_stride);
                    sub.r_raw     = slice_rows(p.r_raw,     row0, cnt, r_el);
                    sub.gate      = slice_rows(p.gate,      row0, cnt, ap.nq_stride);
                    sub.sink      = slice_rows(p.sink,      row0, cnt, s_el);
                    sub.k_raw     = slice_rows(p.k_raw,     row0, cnt, ap.pkv_stride);
                    sub.v_raw     = slice_rows(p.v_raw,     row0, cnt, ap.pkv_stride);
                    sub.k_taps    = slice_rows(p.k_taps,    row0, cnt, kt_el);
                    sub.v_taps    = slice_rows(p.v_taps,    row0, cnt, kt_el);
                    sub.out_gated = slice_rows(p.out_gated, row0, cnt, H * Dh);
                    for (uint32_t k = 0; k < 16u; ++k) { sub.pos_lane[k] = 0u; sub.ancestor_mask[k] = 0u; }
                    return sub;
                };
                encode_attn_decode_fused(s, mk_sub(0u, r_lo));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                encode_attn_decode_fused(s, mk_sub(r_lo, r_hi));
                return;
            }
        }
        if (reg0 >= 0) {
            const uint32_t kBf16NaxMode = static_cast<uint32_t>(reg0);
            static constexpr uint32_t kModeCh[4]  = {512u, 256u, 1024u, 128u};
            static constexpr uint32_t kModeThr[4] = {128u, 256u,  128u, 128u};
            const bool use_bf16_v15 = v015_attn_batch_opt_ && use_bf16_v14;
            const bool use_bf16_v16_c1792 = v016_attn_batch_opt_ && use_bf16_v15 && (kBf16NaxMode == 2u);
            const uint32_t kChunk = use_bf16_v16_c1792 ? 1792u : kModeCh[kBf16NaxMode];
            const uint32_t kThr   = kModeThr[kBf16NaxMode];
            // v0.13.0 / v0.14.0 BF16 c=1 winners (strict 0-bit-diff R=1 == R=2..16 & Tree R=12):
            //   - mode 3 (v14 SWA w4c128):           R=1 mr1, R=2..6 mr1g (1.12x-1.20x), R=7..8 mr2g (2x less KV BW!), R>8/tree mr16
            //   - mode 1 (w8c256, Full 1K-3K):       R=3..8 uses `v13 mr2g`; R<=2/tree/>8 stays on v11
            //   - mode 0 (w4c512, Full 3K-8K):       v14 R=1 uses `v14p mr1` (pv128+1-bar S2, 1.13x!), R=2..4 uses `v14 mr2g`
            //   - mode 2 (w4c1024, Full >= 8K):      v14 R=1 uses `v14 mr1` (1-bar S2); R>=2 uses `v13 w4c1024`
            const bool bf16_v15_16k_mr2g = use_bf16_v15 && (kBf16NaxMode == 2u) &&
                                           !has_tree && (R >= 2u) && (R <= 4u);
            const bool use_bf16_v14_mr1g = (kBf16NaxMode == 3u) && !has_tree && (R >= 1u) && (R <= 6u);
            const bool use_bf16_mr2g = bf16_v15_16k_mr2g ||
                                       (kBf16NaxMode == 3u && !has_tree && R >= 7u && R <= 8u) ||
                                       (use_bf16_v13 && !has_tree &&
                                        ((kBf16NaxMode == 1u && R >= 3u && R <= 8u) ||
                                         (kBf16NaxMode == 0u && (use_bf16_v14 ? (R >= 2u && R <= 4u) : (R == 3u || R == 4u)))));
            const bool use_bf16_mr5  = use_bf16_v13 && !has_tree && !bf16_v15_16k_mr2g &&
                                       (kBf16NaxMode == 2u) && (R == 5u) && (p.pos0 >= 24576u);
            const uint32_t bf16_rg_sz = use_bf16_v14_mr1g ? 1u : (use_bf16_mr2g ? 2u : (use_bf16_mr5 ? 5u : 4u));
            const uint32_t n_rg = ceil_div(R, bf16_rg_sz);
            uint32_t max_ch = 1u;
            for (uint32_t rg = 0; rg < n_rg; ++rg) {
                const uint32_t r0 = rg * bf16_rg_sz;
                const uint32_t r1 = std::min(R - 1u, r0 + bf16_rg_sz - 1u);
                uint32_t mn = ap.pos_lane[r0];
                uint32_t mx = ap.pos_lane[r0];
                for (uint32_t r = r0 + 1u; r <= r1; ++r) {
                    mn = std::min(mn, ap.pos_lane[r]);
                    mx = std::max(mx, ap.pos_lane[r]);
                }
                const uint32_t lo_rg = (p.is_full_visit || mn + 1u <= ap.window) ? 0u : (mn + 1u - ap.window);
                max_ch = std::max(max_ch, mx / kChunk - lo_rg / kChunk + 1u);
            }
            ap.num_splits = max_ch;
            const uint64_t ml_bytes  = align_up(uint64_t(R) * H * max_ch * sizeof(float) * 2u);
            const uint64_t acc_bytes = align_up(uint64_t(R) * H * max_ch * Dh * sizeof(float));
            const uint64_t tot_bytes = ml_bytes + acc_bytes;
            BufferView base;
            if (p.scratch_split_kv.valid() && p.scratch_split_kv.size >= tot_bytes) {
                base = p.scratch_split_kv;
            } else if (tot_bytes <= kRingSlotBytes) {
                base = scratch_slice(alloc_ws_base(s, tot_bytes, slot), tot_bytes);
            } else {
                base = alloc_split_kv_ring(s, tot_bytes);
            }
            BufferView split_ml  = base.slice(0, ml_bytes);
            BufferView split_acc = base.slice(ml_bytes, acc_bytes);
            const BufferView bufs[22] = {
                safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
                safe_view(p.k_raw), safe_view(p.v_raw), safe_view(p.k_taps), safe_view(p.v_taps),
                safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
                safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
                safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
                safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                safe_view(p.page_table), safe_view(p.out_gated),
                split_ml, split_acc, ctr_slot_view(slot, 0, 512),
            };
            const uint32_t z_cap = (kBf16NaxMode == 3u) ? 64u : std::max<uint32_t>(8u, 64u / n_rg);
            const uint32_t pl_slot = has_tree      ? 5u
                                   : use_bf16_mr5  ? 6u
                                   : (R == 1u)     ? 0u
                                   : (R == 2u && v011_bf16_swa_nax_opt_) ? 1u
                                   : (R <= 4u)     ? 2u
                                   : (R <= 8u && v011_bf16_swa_nax_opt_) ? 3u
                                                   : 4u;
            const MetalPipeline* bf16_pso = nullptr;
            if (kBf16NaxMode == 3u) {
                const uint32_t s5 = has_tree ? 4u : ((R == 1u) ? 0u : ((R <= 6u) ? 1u : ((R <= 8u) ? 2u : 3u)));
                bf16_pso = use_bf16_v15 ? &pso_decode_bf16_nax_v15_w4c128_[s5]
                                        : &pso_decode_bf16_nax_v14_w4c128_[s5];
            } else if (use_bf16_v13) {
                if (kBf16NaxMode == 2u) {
                    if (use_bf16_v15) {
                        const uint32_t s6 = has_tree ? 5u
                                          : (R == 1u) ? 0u
                                          : (R <= 4u) ? 1u
                                          : use_bf16_mr5 ? 2u
                                          : (R <= 8u) ? 3u : 4u;
                        bf16_pso = use_bf16_v16_c1792 ? &pso_decode_bf16_nax_v16_w4c1792_[s6]
                                                      : &pso_decode_bf16_nax_v15_w4c1024_[s6];
                    } else {
                        bf16_pso = &pso_decode_bf16_nax_v13_w4c1024_[pl_slot];
                    }
                } else if (kBf16NaxMode == 0u) {
                    if (use_bf16_v15) {
                        const uint32_t s5 = has_tree ? 4u : ((R == 1u) ? 0u : ((R <= 4u) ? 1u : ((R <= 8u) ? 2u : 3u)));
                        bf16_pso = &pso_decode_bf16_nax_v15_w4c512_[s5];
                    } else {
                        bf16_pso = (use_bf16_v14 && !has_tree && R == 1u)
                            ? &pso_decode_bf16_nax_v14p_w4c512_mr1_
                            : ((use_bf16_v14 && use_bf16_mr2g)
                                   ? &pso_decode_bf16_nax_v14_w4c512_mr2g_
                                   : &pso_decode_bf16_nax_v13_w4c512_[pl_slot]);
                    }
                } else if (use_bf16_mr2g) {
                    bf16_pso = &pso_decode_bf16_nax_v13_w8c256_mr2g_;
                } else {
                    bf16_pso = &pso_decode_bf16_nax_[1u][pl_slot];
                }
            } else {
                bf16_pso = &pso_decode_bf16_nax_[kBf16NaxMode][pl_slot];
            }
            s.dispatch_threadgroups(*bf16_pso,
                                    Hk, n_rg, std::min(max_ch, z_cap), kThr, 1, 1, bufs, 22, &ap, sizeof(ap));
            return;
        }

        // 1a. v0.7.0 Win 2B: Direct-Device Split-K NAX verify (`!exact_rows && !has_tree`, R = 5..8 SWA+Full or R = 3..4 Full)
        const bool use_mr_nax = (!kNoNaxVerify) && (!kAttnOld8x16) && (!p.exact_rows) && (!has_tree) &&
                                ((R >= 5u && R <= 8u) || (R >= 3u && R <= 4u && p.is_full_visit)) && (p.pos0 >= 64u) &&
                                (p.is_full_visit ? ((ap.page_tokens & 31u) == 0u)
                                                 : (ap.ring_cap >= ap.window + R));
        if (use_mr_nax) {
            const uint32_t lo0 = (p.is_full_visit || p.pos0 + 1u <= ap.window) ? 0u : (p.pos0 + 1u - ap.window);
            const uint32_t n_tiles = (p.pos0 > lo0) ? ((p.pos0 - lo0) >> 5u) : 0u;
            const uint32_t grp_sz = (R >= 5u) ? 4u : 8u;
            // `n_p1` Phase-1 NAX splits + 1 dedicated `is_last_z` split for CONV_PRE + Phase-2 candidates:
            const uint32_t n_p1 = std::min(n_tiles / grp_sz, kMaxZNax - 1u);
            const uint32_t n_z = (n_tiles >= grp_sz * 2u) ? (n_p1 + 1u) : 1u;
            ap.num_splits = n_z;
            BufferView split_ml = dummy_buf_.view();
            BufferView split_acc = dummy_buf_.view();
            if (n_z > 1u) {
                const uint64_t ml_bytes  = align_up(uint64_t(R) * H * n_z * sizeof(float) * 2u);
                const uint64_t acc_bytes = align_up(uint64_t(R) * H * n_z * Dh * sizeof(float));
                const uint64_t tot_bytes = ml_bytes + acc_bytes;
                BufferView base;
                if (p.scratch_split_kv.valid() && p.scratch_split_kv.size >= tot_bytes) {
                    base = p.scratch_split_kv;
                } else if (tot_bytes <= kRingSlotBytes) {
                    base = scratch_slice(alloc_ws_base(s, tot_bytes, slot), tot_bytes);
                } else {
                    base = alloc_split_kv_ring(s, tot_bytes);
                }
                split_ml  = base.slice(0, ml_bytes);
                split_acc = base.slice(ml_bytes, acc_bytes);
            }
            const BufferView bufs[22] = {
                safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
                safe_view(p.k_raw), safe_view(p.v_raw), safe_view(p.k_taps), safe_view(p.v_taps),
                safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
                safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
                safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
                safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                safe_view(p.page_table), safe_view(p.out_gated),
                split_ml, split_acc, ctr_slot_view(slot, 0, 512),
            };
            s.dispatch_threadgroups(pso_decode_mr_nax_, Hk, 1u, n_z, 256, 1, 1, bufs, 22, &ap, sizeof(ap));
            return;
        }

        const uint32_t kChunk = 128u;
        // v0.10.0: 256-thr `mr4` (grid.y=2) beats spilling 512-thr `mr8` by 1.12x on SWA R=8 (0-bit-diff!).
        const bool use_mr8 = (!kAttnOld8x16) && (!v010_bf16_nax_opt_) && (R >= 5u) &&
                             (max_pos_all >= 512u) && (p.is_full_visit || ap.window >= 512u);
        const bool use_mr4 = (!kAttnOld8x16) && !use_mr8 && (R >= 2u);
        const bool use_m1_fast = (!kAttnOld8x16) && (R == 1u) && !has_tree && !interleaved_pq && !interleaved_kv;

        uint32_t max_ch = 1u;
        if (use_mr8) {
            for (uint32_t rg = 0; rg < ceil_div(R, 8u); ++rg) {
                const uint32_t r0 = rg * 8u;
                const uint32_t r1 = std::min(R - 1u, r0 + 7u);
                uint32_t mn = ap.pos_lane[r0], mx = mn;
                for (uint32_t r = r0 + 1u; r <= r1; ++r) {
                    mn = std::min(mn, ap.pos_lane[r]);
                    mx = std::max(mx, ap.pos_lane[r]);
                }
                const uint32_t lo = (p.is_full_visit || mn + 1u <= ap.window) ? 0u : (mn + 1u - ap.window);
                max_ch = std::max(max_ch, mx / kChunk - lo / kChunk + 1u);
            }
        } else if (use_mr4) {
            for (uint32_t rg = 0; rg < ceil_div(R, 4u); ++rg) {
                const uint32_t r0 = rg * 4u;
                const uint32_t r1 = std::min(R - 1u, r0 + 3u);
                uint32_t mn = ap.pos_lane[r0], mx = mn;
                for (uint32_t r = r0 + 1u; r <= r1; ++r) {
                    mn = std::min(mn, ap.pos_lane[r]);
                    mx = std::max(mx, ap.pos_lane[r]);
                }
                const uint32_t lo = (p.is_full_visit || mn + 1u <= ap.window) ? 0u : (mn + 1u - ap.window);
                max_ch = std::max(max_ch, mx / kChunk - lo / kChunk + 1u);
            }
        } else {
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t pos = ap.pos_lane[r];
                const uint32_t lo = (p.is_full_visit || pos + 1u <= ap.window) ? 0u : (pos + 1u - ap.window);
                max_ch = std::max(max_ch, pos / kChunk - lo / kChunk + 1u);
            }
        }
        const bool run_mr4 = use_mr4 && (Hk * ceil_div(R, 4u) * max_ch >= 32u);
        if (use_mr4 && !run_mr4) {
            max_ch = 1u;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t pos = ap.pos_lane[r];
                const uint32_t lo = (p.is_full_visit || pos + 1u <= ap.window) ? 0u : (pos + 1u - ap.window);
                max_ch = std::max(max_ch, pos / kChunk - lo / kChunk + 1u);
            }
        }
        ap.num_splits = max_ch;
        BufferView split_ml = dummy_buf_.view();
        BufferView split_acc = dummy_buf_.view();
        if (max_ch > 1u) {
            const uint64_t ml_bytes  = align_up(uint64_t(R) * H * max_ch * sizeof(float) * 2u);
            const uint64_t acc_bytes = align_up(uint64_t(R) * H * max_ch * Dh * sizeof(float));
            const uint64_t tot_bytes = ml_bytes + acc_bytes;
            BufferView base;
            if (p.scratch_split_kv.valid() && p.scratch_split_kv.size >= tot_bytes) {
                base = p.scratch_split_kv;
            } else if (tot_bytes <= kRingSlotBytes) {
                base = scratch_slice(alloc_ws_base(s, tot_bytes, slot), tot_bytes);
            } else {
                base = alloc_split_kv_ring(s, tot_bytes);
            }
            split_ml  = base.slice(0, ml_bytes);
            split_acc = base.slice(ml_bytes, acc_bytes);
        }
        const BufferView bufs[22] = {
            safe_view(p.q_raw),
            safe_view(p.r_raw),
            safe_view(p.gate),
            safe_view(p.sink),
            safe_view(p.k_raw),
            safe_view(p.v_raw),
            safe_view(p.k_taps),
            safe_view(p.v_taps),
            safe_view(p.q_l2_scale),
            safe_view(p.rel_l2_scale),
            safe_view(p.rel_proj_t),
            safe_view(p.k_sconv_w),
            safe_view(p.v_sconv_w),
            safe_view(p.conv_ring_k),
            safe_view(p.conv_ring_v),
            safe_view(p.kv_cache_k),
            safe_view(p.kv_cache_v),
            safe_view(p.page_table),
            safe_view(p.out_gated),
            split_ml,
            split_acc,
            ctr_slot_view(slot, 0, 512),
        };
        static const uint32_t kMaxZ = []() -> uint32_t {
            const char* e = std::getenv("DYNAMO_ATTN_MAX_Z");
            return e ? std::max<uint32_t>(4u, static_cast<uint32_t>(std::strtoul(e, nullptr, 10))) : 18u;
        }();
        static const bool kNoH24 = (std::getenv("DYNAMO_NO_M1_H24") != nullptr);
        if (use_mr8) {
            s.dispatch_threadgroups(has_tree ? pso_decode_mr8_tree_ : pso_decode_mr8_,
                                    Hk, ceil_div(R, 8u), max_ch, 512, 1, 1, bufs, 22, &ap, sizeof(ap));
        } else if (run_mr4) {
            const MetalPipeline& mr_pl = has_tree ? pso_decode_mr_tree_
                                                  : ((R == 2u) ? pso_decode_mr2_ : pso_decode_mr_);
            s.dispatch_threadgroups(mr_pl, Hk, ceil_div(R, 4u), max_ch,
                                    256, 1, 1, bufs, 22, &ap, sizeof(ap));
        } else if (use_m1_fast) {
            if (!kNoH24 && max_ch <= 2u) {
                s.dispatch_threadgroups(pso_decode_m1_h24_, H, 1u, 1u, 256u, 1, 1, bufs, 22, &ap, sizeof(ap));
            } else if (max_ch <= 2u || max_ch >= 9u) {
                s.dispatch_threadgroups(pso_decode_m1_4x32_, Hk, 1u, std::min(ceil_div(max_ch, 2u), kMaxZ), 512, 1, 1, bufs, 22, &ap, sizeof(ap));
            } else {
                s.dispatch_threadgroups(pso_decode_chunked_4x32_, Hk, 1u, max_ch, 256, 1, 1, bufs, 22, &ap, sizeof(ap));
            }
        } else {
            s.dispatch_threadgroups(has_tree ? pso_decode_chunked_tree_ : pso_decode_chunked_,
                                    Hk, R, max_ch, 256, 1, 1, bufs, 22, &ap, sizeof(ap));
        }
        return;
    }

    // 2. Single-launch chunked / Intra-TG NAX GQA path for Quantized & WHT-128 KV (`Q8_B32`, `WHT_KQ8B16_VQ8B32`, `WHT_KQ8B16_VQ4B32`)
    if (!kLegacyAttn && p.kv_dtype != KVDtype::BF16 && R <= 16u) {
        const bool use_whtq4_v11  = v010_wht_nax_opt_ && v011_wht_nax_opt_ && (!kAttnOld8x16) &&
                                    (p.kv_dtype == KVDtype::WHT_KQ8B16_VQ4B32);
        // Auto regime boundary splits for strict 0-bit-diff R=1 == R=2..16 across Full regimes:
        if (use_whtq4_v11 && p.is_full_visit && v011_wht_full_mode_ >= 4u && !has_tree && R > 1u) {
            static constexpr uint32_t kFullBnds[6] = {2048u, 8192u, 17920u, 24576u, 33264u, 34560u};
            for (uint32_t bnd : kFullBnds) {
                if (p.pos0 < bnd && p.pos0 + R > bnd) {
                    const uint32_t r_lo = bnd - p.pos0;
                    auto slice_rows = [&](const BufferView& v, uint32_t row0, uint32_t nr, uint32_t stride_el) -> BufferView {
                        if (!v.valid()) return BufferView{};
                        const uint64_t off = uint64_t(row0) * stride_el * sizeof(uint16_t);
                        const uint64_t sz  = std::min<uint64_t>(uint64_t(nr) * stride_el * sizeof(uint16_t),
                                                                (v.size > off) ? (v.size - off) : 0ull);
                        return v.slice(off, sz);
                    };
                    const uint32_t r_st   = interleaved_pq ? ap.nq_stride : (H * d_rel);
                    const uint32_t s_st   = interleaved_pq ? ap.nq_stride : H;
                    auto make_sub = [&](uint32_t row0, uint32_t nr) {
                        AttnDecodeFusedDispatch sub = p;
                        sub.pos0     = p.pos0 + row0;
                        sub.num_rows = nr;
                        sub.q_raw    = slice_rows(p.q_raw, row0, nr, ap.nq_stride);
                        sub.r_raw    = slice_rows(p.r_raw, row0, nr, r_st);
                        sub.gate     = slice_rows(p.gate,  row0, nr, ap.nq_stride);
                        sub.sink     = slice_rows(p.sink,  row0, nr, s_st);
                        sub.k_raw    = slice_rows(p.k_raw, row0, nr, ap.pkv_stride);
                        sub.v_raw    = slice_rows(p.v_raw, row0, nr, ap.pkv_stride);
                        sub.k_taps   = slice_rows(p.k_taps, row0, nr, Hk * 4u);
                        sub.v_taps   = slice_rows(p.v_taps, row0, nr, Hk * 4u);
                        sub.out_gated = slice_rows(p.out_gated, row0, nr, H * Dh);
                        for (uint32_t k = 0; k < 16u; ++k) { sub.pos_lane[k] = 0u; sub.ancestor_mask[k] = 0u; }
                        return sub;
                    };
                    encode_attn_decode_fused(s, make_sub(0u, r_lo));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    encode_attn_decode_fused(s, make_sub(r_lo, R - r_lo));
                    return;
                }
            }
        }
        const bool use_mr_wht_nax = use_whtq4_v11 ||
                                    (v010_wht_nax_opt_ && (!kAttnOld8x16) && (has_tree ? (R <= 16u) : (R <= 8u)));
        const bool use_whtq4_v13  = use_whtq4_v11 && v013_wht_opt_;
        const bool use_whtq4_v14  = use_whtq4_v13 && v014_wht_opt_;
        const bool use_whtq4_v15  = use_whtq4_v14 && v015_wht_opt_;
        const bool use_whtq4_v16  = use_whtq4_v15 && v016_wht_opt_;
        const bool use_whtq4_v17  = use_whtq4_v16 && v017_wht32k_opt_;
        static constexpr uint32_t kWhtQ4Chunks[4] = {128u, 256u, 512u, 1024u};
        static constexpr uint32_t kWhtQ4Thrs[4]   = {128u, 256u, 128u, 128u};
        const uint32_t whtq4_mode = p.is_full_visit
            ? ((v011_wht_full_mode_ < 4u) ? v011_wht_full_mode_
                                          : ((p.pos0 >= 8192u) ? 3u : ((p.pos0 >= 2048u) ? 2u : 1u)))
            : ((v011_wht_swa_mode_ < 4u) ? v011_wht_swa_mode_ : 0u);
        const bool v17_full_tgdeq = use_whtq4_v17 && p.is_full_visit && (whtq4_mode == 3u);
        const uint32_t v17_freg   = (p.pos0 >= 34560u) ? 3u : ((p.pos0 >= 24576u) ? 2u : ((p.pos0 >= 17920u) ? 1u : 0u));
        static constexpr uint32_t kV17FullCh[4] = {1152u, 1280u, 2304u, 1920u};
        const bool v17_swa_short  = use_whtq4_v17 && !p.is_full_visit && !has_tree && (whtq4_mode == 0u) && (p.pos0 < 128u);
        const bool v17_swa_tree2  = use_whtq4_v17 && !p.is_full_visit && has_tree  && (whtq4_mode == 0u);
        const bool v15_full_c2048 = (!v17_full_tgdeq) && use_whtq4_v15 && (whtq4_mode == 3u) && (p.pos0 >= 24576u);
        const bool v16_full_c1664 = (!v17_full_tgdeq) && use_whtq4_v16 && (whtq4_mode == 3u) && (p.pos0 >= 24576u) && (p.pos0 < 33264u);
        const bool v16_full_c1152 = (!v17_full_tgdeq) && use_whtq4_v16 && (whtq4_mode == 3u) && (p.pos0 < 24576u);
        const uint32_t kChunk = v17_full_tgdeq ? kV17FullCh[v17_freg]
                              : v16_full_c1664 ? 1664u
                              : v16_full_c1152 ? 1152u
                              : (v15_full_c2048 ? 2048u
                                                : (use_whtq4_v11 ? kWhtQ4Chunks[whtq4_mode]
                                                                 : ((use_mr_wht_nax && p.is_full_visit) ? 512u : 128u)));
        const bool use_mr2q = (!use_mr_wht_nax) && (!kAttnOld8x16) && (R >= 2u) && (R <= 8u) && !has_tree && !interleaved_pq && !interleaved_kv;
        const bool use_mr8 = (!use_mr_wht_nax) && (!kAttnOld8x16) && !use_mr2q && (R >= 3u) &&
                             (max_pos_all >= 512u) && (p.is_full_visit || ap.window >= 512u);
        const bool use_mr4 = (!use_mr_wht_nax) && (!kAttnOld8x16) && !use_mr2q && !use_mr8 && (R >= 2u);
        const bool use_m1_fast = (!use_mr_wht_nax) && (!kAttnOld8x16) && (R == 1u) && !has_tree && !interleaved_pq && !interleaved_kv;

        static const uint32_t kV012WhtMr1gMask = []() -> uint32_t {
            const char* e = std::getenv("DYNAMO_V012_WHT_MR1G_MASK");
            return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : 7u;
        }();
        const bool mr1g_mode_ok = (((kV012WhtMr1gMask >> whtq4_mode) & 1u) != 0u) &&
                                  ((whtq4_mode != 2u) || (R <= 5u));
        const bool use_wht_v14_mr2g = use_whtq4_v14 && !has_tree && (R >= 2u) && (R <= 8u) &&
                                      (whtq4_mode == 1u || whtq4_mode == 2u);
        const bool use_wht_mr1g = v012_wht_single_opt_ && use_whtq4_v11 && !has_tree && !use_wht_v14_mr2g &&
                                  (R >= 2u) && (R <= 8u) && mr1g_mode_ok;
        const bool use_wht_mr5  = v012_wht_single_opt_ && use_whtq4_v11 && !has_tree &&
                                  !use_wht_mr1g && !use_wht_v14_mr2g && (R == 5u) && (p.is_full_visit || use_whtq4_v13);
        uint32_t max_ch = 1u;
        const uint32_t wht_rg_sz = v17_swa_tree2 ? 2u
                                 : (use_wht_mr1g ? 1u : (use_wht_v14_mr2g ? 2u : (use_wht_mr5 ? 5u : 4u)));
        if (use_mr_wht_nax) {
            for (uint32_t rg = 0; rg < ceil_div(R, wht_rg_sz); ++rg) {
                const uint32_t r0 = rg * wht_rg_sz;
                const uint32_t r1 = std::min(R - 1u, r0 + wht_rg_sz - 1u);
                uint32_t mn = ap.pos_lane[r0], mx = mn;
                for (uint32_t r = r0 + 1u; r <= r1; ++r) {
                    mn = std::min(mn, ap.pos_lane[r]);
                    mx = std::max(mx, ap.pos_lane[r]);
                }
                const uint32_t lo = (p.is_full_visit || mn + 1u <= ap.window) ? 0u : (mn + 1u - ap.window);
                max_ch = std::max(max_ch, mx / kChunk - lo / kChunk + 1u);
            }
        } else if (use_mr2q) {
            for (uint32_t rg = 0; rg < ceil_div(R, 2u); ++rg) {
                const uint32_t r0 = rg * 2u;
                const uint32_t r1 = std::min(R - 1u, r0 + 1u);
                const uint32_t mn = std::min(ap.pos_lane[r0], ap.pos_lane[r1]);
                const uint32_t mx = std::max(ap.pos_lane[r0], ap.pos_lane[r1]);
                const uint32_t lo = (p.is_full_visit || mn + 1u <= ap.window) ? 0u : (mn + 1u - ap.window);
                max_ch = std::max(max_ch, mx / kChunk - lo / kChunk + 1u);
            }
        } else if (use_mr8) {
            for (uint32_t rg = 0; rg < ceil_div(R, 8u); ++rg) {
                const uint32_t r0 = rg * 8u;
                const uint32_t r1 = std::min(R - 1u, r0 + 7u);
                uint32_t mn = ap.pos_lane[r0], mx = mn;
                for (uint32_t r = r0 + 1u; r <= r1; ++r) {
                    mn = std::min(mn, ap.pos_lane[r]);
                    mx = std::max(mx, ap.pos_lane[r]);
                }
                const uint32_t lo = (p.is_full_visit || mn + 1u <= ap.window) ? 0u : (mn + 1u - ap.window);
                max_ch = std::max(max_ch, mx / kChunk - lo / kChunk + 1u);
            }
        } else if (use_mr4) {
            for (uint32_t rg = 0; rg < ceil_div(R, 4u); ++rg) {
                const uint32_t r0 = rg * 4u;
                const uint32_t r1 = std::min(R - 1u, r0 + 3u);
                uint32_t mn = ap.pos_lane[r0], mx = mn;
                for (uint32_t r = r0 + 1u; r <= r1; ++r) {
                    mn = std::min(mn, ap.pos_lane[r]);
                    mx = std::max(mx, ap.pos_lane[r]);
                }
                const uint32_t lo = (p.is_full_visit || mn + 1u <= ap.window) ? 0u : (mn + 1u - ap.window);
                max_ch = std::max(max_ch, mx / kChunk - lo / kChunk + 1u);
            }
        } else {
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t pos = ap.pos_lane[r];
                const uint32_t lo = (p.is_full_visit || pos + 1u <= ap.window) ? 0u : (pos + 1u - ap.window);
                max_ch = std::max(max_ch, pos / kChunk - lo / kChunk + 1u);
            }
        }
        const bool run_mr2q = use_mr2q && (max_ch >= 2u);
        const bool run_mr4 = use_mr4 && (Hk * ceil_div(R, 4u) * max_ch >= 32u);
        if ((use_mr4 && !run_mr4) || (use_mr2q && !run_mr2q)) {
            max_ch = 1u;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t pos = ap.pos_lane[r];
                const uint32_t lo = (p.is_full_visit || pos + 1u <= ap.window) ? 0u : (pos + 1u - ap.window);
                max_ch = std::max(max_ch, pos / kChunk - lo / kChunk + 1u);
            }
        }
        ap.num_splits = max_ch;
        BufferView split_ml = dummy_buf_.view();
        BufferView split_acc = dummy_buf_.view();
        if (max_ch > 1u || use_mr_wht_nax) {
            const uint64_t ml_bytes  = align_up(uint64_t(R) * H * max_ch * sizeof(float) * 2u);
            const uint64_t acc_bytes = align_up(uint64_t(R) * H * max_ch * Dh * sizeof(float));
            const uint64_t tot_bytes = ml_bytes + acc_bytes;
            BufferView base;
            if (p.scratch_split_kv.valid() && p.scratch_split_kv.size >= tot_bytes) {
                base = p.scratch_split_kv;
            } else if (tot_bytes <= kRingSlotBytes) {
                base = scratch_slice(alloc_ws_base(s, tot_bytes, slot), tot_bytes);
            } else {
                base = alloc_split_kv_ring(s, tot_bytes);
            }
            split_ml  = base.slice(0, ml_bytes);
            split_acc = base.slice(ml_bytes, acc_bytes);
        }
        const BufferView bufs[25] = {
            safe_view(p.q_raw),
            safe_view(p.r_raw),
            safe_view(p.gate),
            safe_view(p.sink),
            safe_view(p.k_raw),
            safe_view(p.v_raw),
            safe_view(p.k_taps),
            safe_view(p.v_taps),
            safe_view(p.q_l2_scale),
            safe_view(p.rel_l2_scale),
            safe_view(p.rel_proj_t),
            safe_view(p.k_sconv_w),
            safe_view(p.v_sconv_w),
            safe_view(p.conv_ring_k),
            safe_view(p.conv_ring_v),
            safe_view(p.kv_cache_k),
            safe_view(p.kv_cache_v),
            safe_view(p.kv_scales_k),
            safe_view(p.kv_scales_v),
            safe_view(p.kv_hot_bf16),
            safe_view(p.page_table),
            safe_view(p.out_gated),
            split_ml,
            split_acc,
            ctr_slot_view(slot, 0, 512),
        };
        static const uint32_t kMaxZq = []() -> uint32_t {
            const char* e = std::getenv("DYNAMO_ATTN_MAX_Z");
            return e ? std::max<uint32_t>(4u, static_cast<uint32_t>(std::strtoul(e, nullptr, 10))) : 64u;
        }();
        static const uint32_t kMaxZMrq = []() -> uint32_t {
            const char* e = std::getenv("DYNAMO_ATTN_MAX_Z_MRQ");
            return e ? std::max<uint32_t>(4u, static_cast<uint32_t>(std::strtoul(e, nullptr, 10))) : 80u;
        }();
        if (use_mr_wht_nax) {
            const uint32_t n_rg  = ceil_div(R, wht_rg_sz);
            const uint32_t z_cap = (use_whtq4_v11 && v012_wht_single_opt_) ? 64u : std::max<uint32_t>(8u, 64u / n_rg);
            if (use_whtq4_v11) {
                const MetalPipeline* wht_pso = nullptr;
                if (use_whtq4_v14) {
                    if (whtq4_mode == 0u) {
                        if (v17_swa_tree2) {
                            wht_pso = &pso_decode_whtq4_nax_v17_swa_tree2_;
                        } else if (v17_swa_short) {
                            const uint32_t s3 = (R == 1u) ? 0u : ((R <= 8u) ? 1u : 2u);
                            wht_pso = &pso_decode_whtq4_nax_v17_swa_short_[s3];
                        } else {
                            const uint32_t s4 = has_tree ? 3u : (R == 1u ? 0u : (R <= 8u ? 1u : 2u));
                            wht_pso = &pso_decode_whtq4_nax_v14_w4c128_[s4];
                        }
                    } else if (whtq4_mode == 1u) {
                        const uint32_t s4 = has_tree ? 3u : (R == 1u ? 0u : (R <= 8u ? 1u : 2u));
                        wht_pso = &pso_decode_whtq4_nax_v14_w8c256_[s4];
                    } else if (whtq4_mode == 2u) {
                        const uint32_t s4 = has_tree ? 3u : (R == 1u ? 0u : (R <= 8u ? 1u : 2u));
                        wht_pso = &pso_decode_whtq4_nax_v14_w4c512_[s4];
                    } else if (v17_full_tgdeq) {
                        const uint32_t s7 = has_tree ? 6u
                                          : (R == 1u) ? 0u
                                          : (R == 2u) ? 1u
                                          : (R <= 4u) ? 2u
                                          : use_wht_mr5 ? 3u
                                          : (R <= 8u) ? 4u : 5u;
                        wht_pso = &pso_decode_whtq4_nax_v17_full_[v17_freg][s7];
                    } else if (v16_full_c1664 || v16_full_c1152) {
                        const uint32_t s7 = has_tree ? 6u
                                          : (R == 1u) ? 0u
                                          : (R == 2u) ? 1u
                                          : (R <= 4u) ? 2u
                                          : use_wht_mr5 ? 3u
                                          : (R <= 8u) ? 4u : 5u;
                        wht_pso = v16_full_c1664 ? &pso_decode_whtq4_nax_v16_w4c1664_[s7]
                                                 : &pso_decode_whtq4_nax_v16_w4c1152_[s7];
                    } else if (v15_full_c2048) {
                        const uint32_t s7 = has_tree ? 6u
                                          : (R == 1u) ? 0u
                                          : (R == 2u) ? 1u
                                          : (R <= 4u) ? 2u
                                          : use_wht_mr5 ? 3u
                                          : (R <= 8u) ? 4u : 5u;
                        wht_pso = &pso_decode_whtq4_nax_v15_w4c2048_[s7];
                    } else {
                        if (!has_tree && ((R >= 3u && R <= 4u) || (R >= 6u && R <= 8u))) {
                            // DEFER_BIAS=false on w4c1024 -> 100% 0-bit-diff to v14, zero VGPR pressure on 4-row groups at 32K!
                            wht_pso = &pso_decode_whtq4_nax_v13_[3u][(R <= 4u) ? 2u : 3u];
                        } else {
                            const uint32_t s7 = has_tree ? 6u
                                              : (R == 1u) ? 0u
                                              : (R == 2u) ? 1u
                                              : (R <= 4u) ? 2u
                                              : use_wht_mr5 ? 3u
                                              : (R <= 8u) ? 4u
                                                          : 5u;
                            wht_pso = &pso_decode_whtq4_nax_v14_w4c1024_[s7];
                        }
                    }
                } else {
                    const uint32_t pl_slot = has_tree      ? 5u
                                           : use_wht_mr1g  ? 7u
                                           : use_wht_mr5   ? 6u
                                           : (R == 1u)     ? 0u
                                           : (R == 2u)     ? 1u
                                           : (R <= 4u)     ? 2u
                                           : (R <= 8u)     ? 3u
                                                           : 4u;
                    wht_pso = use_whtq4_v13 ? &pso_decode_whtq4_nax_v13_[whtq4_mode][pl_slot]
                                            : &pso_decode_whtq4_nax_[whtq4_mode][pl_slot];
                }
                s.dispatch_threadgroups(*wht_pso,
                                        Hk, n_rg, std::min(max_ch, z_cap), kWhtQ4Thrs[whtq4_mode], 1, 1, bufs, 25, &ap, sizeof(ap));
            } else {
                s.dispatch_threadgroups(has_tree ? pso_decode_mr_wht_nax_tree_ : pso_decode_mr_wht_nax_,
                                        Hk, n_rg, std::min(max_ch, z_cap), 128, 1, 1, bufs, 25, &ap, sizeof(ap));
            }
        } else if (run_mr2q) {
            if (R == 2u) {
                s.dispatch_threadgroups(pso_decode_mr2_quant_, Hk, 1u, std::min<uint32_t>(max_ch, 256u), 512, 1, 1, bufs, 25, &ap, sizeof(ap));
            } else {
                const uint32_t n_rg  = ceil_div(R, 2u);
                const uint32_t z_cap = std::max<uint32_t>(8u, kMaxZMrq / n_rg);
                s.dispatch_threadgroups(pso_decode_mr2g_quant_, Hk, n_rg, std::min(max_ch, z_cap), 512, 1, 1, bufs, 25, &ap, sizeof(ap));
            }
        } else if (use_mr8) {
            s.dispatch_threadgroups(has_tree ? pso_decode_mr8_quant_tree_ : pso_decode_mr8_quant_,
                                    Hk, ceil_div(R, 8u), std::min(max_ch, kMaxZMrq), 512, 1, 1, bufs, 25, &ap, sizeof(ap));
        } else if (run_mr4) {
            s.dispatch_threadgroups(has_tree ? pso_decode_mr4_quant_tree_ : pso_decode_mr4_quant_,
                                    Hk, ceil_div(R, 4u), std::min(max_ch, kMaxZMrq), 256, 1, 1, bufs, 25, &ap, sizeof(ap));
        } else if (use_m1_fast && (max_ch <= 2u || max_ch >= 9u)) {
            s.dispatch_threadgroups(pso_decode_m1_quant_, Hk, 1u, std::min(ceil_div(max_ch, 2u), kMaxZq), 512, 1, 1, bufs, 25, &ap, sizeof(ap));
        } else {
            s.dispatch_threadgroups(has_tree ? pso_decode_chunked_quant_tree_ : pso_decode_chunked_quant_,
                                    Hk, R, max_ch, 256, 1, 1, bufs, 25, &ap, sizeof(ap));
        }
        return;
    }

    // 3. Tree-mask / Legacy 3-launch fallback
    if (R == 1u && !p.exact_rows && !has_tree && max_vis <= 256u) {
        const BufferView bufs[22] = {
            safe_view(p.q_raw),
            safe_view(p.r_raw),
            safe_view(p.gate),
            safe_view(p.sink),
            safe_view(p.k_raw),
            safe_view(p.v_raw),
            safe_view(p.k_taps),
            safe_view(p.v_taps),
            safe_view(p.q_l2_scale),
            safe_view(p.rel_l2_scale),
            safe_view(p.rel_proj_t),
            safe_view(p.k_sconv_w),
            safe_view(p.v_sconv_w),
            safe_view(p.conv_ring_k),
            safe_view(p.conv_ring_v),
            safe_view(p.kv_cache_k),
            safe_view(p.kv_cache_v),
            safe_view(p.kv_scales_k),
            safe_view(p.kv_scales_v),
            safe_view(p.kv_hot_bf16),
            safe_view(p.page_table),
            safe_view(p.out_gated),
        };
        s.dispatch_threadgroups(pso_decode_r1_fused_, Hk, 1, 1, 128, 1, 1, bufs, 22, &ap, sizeof(ap));
        return;
    }

    if (p.exact_rows) {
        ap.num_splits = std::max(1u, ceil_div(max_vis, 256u));
    } else if (R >= 6u) {
        ap.num_splits = (p.pos0 == 0u) ? 1u : std::max(1u, std::min(16u, ceil_div(max_vis, 256u)));
    } else {
        ap.num_splits = std::max(1u, std::min(32u, ceil_div(max_vis, 256u)));
    }

    const bool uses_wht = (p.kv_dtype == KVDtype::WHT_KQ8B16_VQ8B32 ||
                           p.kv_dtype == KVDtype::WHT_KQ8B16_VQ4B32);
    const uint64_t q_bytes    = align_up(uint64_t(R) * H * Dh * sizeof(uint16_t));
    const uint64_t qw_bytes   = uses_wht ? align_up(uint64_t(R) * H * Dh * sizeof(float)) : kAlignBytes;
    const uint64_t kp_bytes   = align_up(uint64_t(R) * Hk * Dh * sizeof(uint16_t));
    const uint64_t rel_bytes  = align_up(uint64_t(R) * H * E_rel * sizeof(uint16_t));
    const uint64_t ml_bytes   = align_up(uint64_t(R) * H * ap.num_splits * sizeof(float) * 2u);
    const uint64_t acc_bytes  = align_up(uint64_t(R) * H * ap.num_splits * Dh * sizeof(float));
    const uint64_t need_bytes = q_bytes + qw_bytes + kp_bytes * 2u + rel_bytes + ml_bytes + acc_bytes;

    const bool use_caller_scratch = p.scratch_split_kv.valid() && (p.scratch_split_kv.size >= need_bytes);
    const uint64_t ws_base = use_caller_scratch ? 0ull : alloc_ws_base(s, need_bytes, slot);
    auto slice_ws = [&](uint64_t& off, uint64_t bytes) -> BufferView {
        BufferView v = use_caller_scratch ? p.scratch_split_kv.slice(off, bytes) : scratch_slice(ws_base + off, bytes);
        off += bytes;
        return v;
    };
    uint64_t ws_off = 0;
    BufferView q_proc    = slice_ws(ws_off, q_bytes);
    BufferView q_wht     = slice_ws(ws_off, qw_bytes);
    BufferView k_proc    = slice_ws(ws_off, kp_bytes);
    BufferView v_proc    = slice_ws(ws_off, kp_bytes);
    BufferView rel_buf   = slice_ws(ws_off, rel_bytes);
    BufferView split_ml  = slice_ws(ws_off, ml_bytes);
    BufferView split_acc = slice_ws(ws_off, acc_bytes);

    {
        const BufferView bufs[24] = {
            safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.k_raw), safe_view(p.v_raw),
            safe_view(p.k_taps), safe_view(p.v_taps), safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale),
            safe_view(p.rel_proj_t), safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
            safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
            safe_view(p.kv_cache_k), safe_view(p.kv_cache_v), safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
            safe_view(p.kv_hot_bf16), safe_view(p.page_table),
            q_proc, q_wht, k_proc, v_proc, rel_buf,
        };
        s.dispatch_threadgroups(pso_decode_prologue_, H, R, 1, 32, 1, 1, bufs, 24, &ap, sizeof(ap));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }
    {
        const BufferView bufs[13] = {
            q_proc, q_wht, rel_buf,
            safe_view(p.kv_cache_k), safe_view(p.kv_cache_v), safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
            safe_view(p.kv_hot_bf16), safe_view(p.page_table),
            k_proc, v_proc, split_ml, split_acc,
        };
        if (p.exact_rows) {
            s.dispatch_threadgroups(pso_decode_exact_s1_, H, ap.num_splits, R, 128, 1, 1, bufs, 13, &ap, sizeof(ap));
        } else if (R >= 6u) {
            s.dispatch_threadgroups(pso_decode_gqa_nax_, Hk, ap.num_splits, 1, 128, 1, 1, bufs, 13, &ap, sizeof(ap));
        } else {
            s.dispatch_threadgroups(pso_decode_gqa_splitk_, Hk, ap.num_splits, 1, 128, 1, 1, bufs, 13, &ap, sizeof(ap));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }
    {
        const BufferView bufs[5] = {
            split_ml, split_acc, safe_view(p.sink), safe_view(p.gate), safe_view(p.out_gated),
        };
        s.dispatch_threadgroups(pso_decode_exact_comb_, H, R, 1, 32, 1, 1, bufs, 5, &ap, sizeof(ap));
    }
}

bool AttnDispatcher::supports_batch_attn_decode(KVDtype kv_dtype, uint32_t max_rcnt) const noexcept {
    if (max_rcnt == 0u || max_rcnt > 6u) return false;
    if (kv_dtype != KVDtype::BF16 && max_rcnt >= 2u && !v080_wht_batch_opt_) return false;
    return true;
}

void AttnDispatcher::encode_attn_decode_batch(MetalCommandStream& s, const BatchAttnDecodeDispatch& p) {
    if (p.num_streams == 0u || p.max_rcnt == 0u || p.max_rcnt > 6u) return;

    const bool is_full  = p.is_full_visit;
    const bool is_quant = (p.kv_dtype != KVDtype::BF16);

    attn_abi::AttnDecodeParams ap{};
    ap.R           = p.num_streams;
    ap.H           = kNumQHeads;
    ap.Hk          = kNumKVHeads;
    ap.Dh          = kHeadDim;
    ap.d_rel       = kDRel;
    ap.E_rel       = kRelExtent;
    ap.window      = is_full ? 0u : kSlidingWindow;
    ap.ring_cap    = p.ring_capacity;
    ap.page_tokens = p.page_tokens;
    ap.conv_rr     = kSConvHistory + kRingMargin;
    ap.pos0        = 0u;
    ap.flags       = (is_full ? 1u : 16u) |
                     (p.open_verify ? 2u : 0u) |
                     ((is_quant && p.has_hot_bf16) ? 64u : 0u);
    ap.kv_dtype    = static_cast<uint32_t>(p.kv_dtype);
    ap.nq_stride   = kNumQHeads * kHeadDim;
    ap.pkv_stride  = kNumKVHeads * kHeadDim;
    ap.num_splits  = 1u;
    ap.tau_floor   = kLogScalingNFloor;
    ap.qk_clip     = kQkL2Clip;
    ap.rel_clip    = kRelL2Clip;
    ap.eps         = kRmsNormEps;
    ap.src_eps     = kSrcEps;
    ap.scale       = 0.08838834764831845f;
    ap.cscale      = is_full ? (1.0f / 3.0f) : kConvScaleStatic;
    ap.tau_alpha   = kLogScalingAlpha;

    const bool is_vq4_only = (p.kv_dtype == KVDtype::WHT_KQ8B16_VQ4B32);
    // v0.15.0 / v0.16.0 / v0.17.0 Target 2A: Proven BF16 Batch NAX winners (FULL F32-O, `HALF_PV=true` single-loop):
    //   - B>=10 mr2    -> `v15_w2`        (2x-PV64, sp=1)
    //   - B>=10 mr3..4 -> `v17p_w4_il`    (4-warp PV128 INTERL, sp=2 min_tiles32=24 Full -> 1.04x-1.07x!)
    //   - B>=10 mr5    -> `v17s_w2_il`    (2-warp 2xPV64 INTERL, sp=1 -> 1.04x @ 4K!)
    //   - B>=10 mr6    -> `v17p_w4_mr6_il`(4-warp PV128 INTERL, sp=2 min_tiles32=24 Full -> 1.04x @ 1K, 1.05x @ 4K!)
    //   - B<=9  mr1    -> `v15p_w4_mr1`, mr4..5 -> `v17p_w4_il` (sp=2..8 -> 1.02x!)
    //   All other BF16 Batch shapes fall through cleanly to v10/v11/v12/v13!
    const bool v17_bf16 = v017_attn_batch_opt_ && v016_attn_batch_opt_;
    const bool v15_bf16_eligible = v015_attn_batch_opt_ && v014_wht_opt_ && v013_batch_attn_opt_ &&
                                   v012_batch_attn_opt_ && v011_batch_splitk_opt_ && v010_bf16_batch_opt_ &&
                                   (!is_quant) && (p.num_streams <= 128u) &&
                                   ((p.num_streams >= 10u && p.max_rcnt >= 2u) ||
                                    (p.num_streams <= 9u  && (p.max_rcnt == 1u || p.max_rcnt == 5u || (v17_bf16 && p.max_rcnt == 4u))));
    if (v15_bf16_eligible) {
        const uint32_t B = p.num_streams;
        uint32_t thr_tg  = 128u;
        uint32_t n_splits_grid = 1u;
        uint32_t min_tiles32 = 4u;
        const MetalPipeline* pl = nullptr;
        if (B >= 10u) {
            if (p.max_rcnt == 2u) {
                pl = &pso_decode_bf16_batch_v15_w2_[0];
                thr_tg = 64u;
                min_tiles32 = 2u;
            } else if (p.max_rcnt <= 4u) {
                if (v17_bf16) {
                    pl = &pso_decode_bf16_batch_v17p_w4_il_[p.max_rcnt - 3u];
                    thr_tg = 128u;
                    if (is_full) { n_splits_grid = 2u; min_tiles32 = 24u; }
                } else {
                    pl = &pso_decode_bf16_batch_v15_w2_[p.max_rcnt - 2u];
                    thr_tg = 64u;
                    min_tiles32 = 2u;
                }
            } else if (p.max_rcnt == 5u) {
                pl = v17_bf16 ? &pso_decode_bf16_batch_v17s_w2_il_mr5_
                              : &pso_decode_bf16_batch_v15p_w2_mr5_;
                thr_tg = 64u;
                min_tiles32 = 2u;
            } else {
                if (v17_bf16) {
                    pl = &pso_decode_bf16_batch_v17p_w4_mr6_il_;
                    thr_tg = 128u;
                    if (is_full) { n_splits_grid = 2u; min_tiles32 = 24u; }
                } else {
                    pl = v016_attn_batch_opt_ ? &pso_decode_bf16_batch_v16p_w4_mr6_
                                              : &pso_decode_bf16_batch_v15p_w4_mr6_;
                    thr_tg = 128u;
                }
            }
        } else {
            if (p.max_rcnt == 1u) {
                pl = &pso_decode_bf16_batch_v15p_w4_mr1_;
            } else if (v17_bf16 && (p.max_rcnt == 4u || p.max_rcnt == 5u)) {
                pl = &pso_decode_bf16_batch_v17p_w4_il_[p.max_rcnt - 3u];
            } else {
                pl = &pso_decode_bf16_batch_v15p_w4_mr5_;
            }
            thr_tg = 128u;
            if (is_full && v013_batch_full_splits_ > 0u)      n_splits_grid = v013_batch_full_splits_;
            else if (is_full && v011_batch_full_splits_ > 0u) n_splits_grid = v011_batch_full_splits_;
            else if (!is_full && v013_batch_swa_splits_ > 0u) n_splits_grid = v013_batch_swa_splits_;
            else if (!is_full && v011_batch_swa_splits_ > 0u) n_splits_grid = v011_batch_swa_splits_;
            else                                              n_splits_grid = (B == 1u) ? 8u : ((B == 2u) ? 4u : 2u);
        }
        if (v011_batch_min_tiles32_ > 0u) min_tiles32 = v011_batch_min_tiles32_;
        ap.num_splits = n_splits_grid;
        ap.pos0       = min_tiles32;

        BufferView split_ml  = dummy_buf_.view();
        BufferView split_acc = dummy_buf_.view();
        BufferView ctr_view  = dummy_buf_.view();
        if (n_splits_grid > 1u) {
            const uint32_t alloc_nr  = p.max_rcnt;
            const uint64_t n_slots   = uint64_t(B) * alloc_nr * kNumQHeads * n_splits_grid;
            const uint64_t ml_bytes  = align_up(n_slots * sizeof(float) * 2u);
            const uint64_t acc_bytes = align_up(n_slots * kHeadDim * sizeof(float));
            const uint64_t tot_bytes = ml_bytes + acc_bytes;
            const uint32_t slot      = next_ring_slot(s);
            BufferView base;
            if (tot_bytes <= kRingSlotBytes) {
                const uint64_t ws = alloc_ws_base(s, tot_bytes, slot);
                base = scratch_slice(ws, tot_bytes);
            } else {
                base = alloc_split_kv_ring(s, tot_bytes);
            }
            split_ml  = base.slice(0, ml_bytes);
            split_acc = base.slice(ml_bytes, acc_bytes);
            const uint64_t ctr_bytes = std::max<uint64_t>(512ull, uint64_t(B) * kNumKVHeads * sizeof(uint32_t));
            ctr_view  = ctr_slot_view(slot, 0, ctr_bytes);
        }
        const BufferView sk_bufs[18] = {
            safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
            safe_view(p.k_raw), safe_view(p.v_raw),
            safe_view(p.k_taps), safe_view(p.v_taps),
            safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
            safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
            safe_view(p.stream_descs),
            safe_view(p.out_gated),
            split_ml, split_acc, ctr_view,
        };
        s.dispatch_threadgroups(*pl, kNumKVHeads, n_splits_grid, p.num_streams, thr_tg, 1u, 1u, sk_bufs, 18u, &ap, sizeof(ap));
        return;
    }

    // v0.13.0 Target 1A: Verified BF16 Batch NAX winners ONLY:
    //   - B<=4 R=1 (`mr1_w4` sp=4: 2.04 -> 1.70 ms, 1.20x vs SIMT m1!)
    //   - R=5 (`mr5_w2` B>=10: 8.50 -> 7.88 ms, 1.08x; `mr5_w4` B=5..9; `mr5_w8[sk]` B<=4!)
    //   - B>=10 R=6 (`mr6_w4` unified nr_sub<=5 fast shuffle!)
    //   All other BF16 shapes cleanly fall through to roofline-saturated v12_w2 (B>=10 mr2..4) / v10 (B<=4 mr2..4,6)!
    const bool v13_bf16_eligible =
        v013_batch_attn_opt_ && (!is_quant) && (p.num_streams <= 128u) &&
        ((p.max_rcnt == 1u && p.num_streams <= 4u) ||
         (p.max_rcnt == 5u) ||
         (p.max_rcnt == 6u && p.num_streams >= 10u));
    if (v13_bf16_eligible) {
        const uint32_t B = p.num_streams;
        uint32_t n_splits_grid = 1u;
        uint32_t thr_tg        = 128u;
        const MetalPipeline* pl = nullptr;
        if (p.max_rcnt == 1u) {
            pl = &pso_decode_bf16_batch_v13_mr1_w4_;
            thr_tg = 128u;
            if (is_full) {
                if (v013_batch_full_splits_ > 0u)      n_splits_grid = v013_batch_full_splits_;
                else if (v011_batch_full_splits_ > 0u) n_splits_grid = v011_batch_full_splits_;
                else if (B == 1u)                      n_splits_grid = 16u;
                else if (B == 2u)                      n_splits_grid = 8u;
                else                                   n_splits_grid = 4u;
            } else {
                if (v013_batch_swa_splits_ > 0u)       n_splits_grid = v013_batch_swa_splits_;
                else if (v011_batch_swa_splits_ > 0u)  n_splits_grid = v011_batch_swa_splits_;
                else                                   n_splits_grid = 4u;
            }
        } else if (p.max_rcnt == 5u) {
            if (v013_bf16_variant_ == 2u || (v013_bf16_variant_ == 0u && B >= 10u)) {
                pl = &pso_decode_bf16_batch_v13_mr5_w2_;
                thr_tg = 64u;
            } else if (v013_bf16_variant_ == 1u || (v013_bf16_variant_ == 0u && B >= 5u)) {
                pl = &pso_decode_bf16_batch_v13_mr5_w4_;
                thr_tg = 128u;
            } else {
                thr_tg = 256u;
                if (is_full) {
                    if (v013_batch_full_splits_ > 0u)      n_splits_grid = v013_batch_full_splits_;
                    else if (v011_batch_full_splits_ > 0u) n_splits_grid = v011_batch_full_splits_;
                    else if (B == 1u)                      n_splits_grid = 8u;
                    else if (B == 2u)                      n_splits_grid = 4u;
                    else                                   n_splits_grid = 1u;
                } else {
                    if (v013_batch_swa_splits_ > 0u)       n_splits_grid = v013_batch_swa_splits_;
                    else if (v011_batch_swa_splits_ > 0u)  n_splits_grid = v011_batch_swa_splits_;
                    else if (B == 1u)                      n_splits_grid = 4u;
                    else if (B == 2u)                      n_splits_grid = 2u;
                    else                                   n_splits_grid = 1u;
                }
                pl = (n_splits_grid > 1u) ? &pso_decode_bf16_batch_v13_mr5_w8sk_ : &pso_decode_bf16_batch_v13_mr5_w8_;
            }
        } else {
            pl = &pso_decode_bf16_batch_v13_mr6_w4_;
            thr_tg = 128u;
        }
        uint32_t min_tiles32 = (thr_tg == 64u) ? 2u : ((thr_tg == 256u) ? 8u : 4u);
        if (v011_batch_min_tiles32_ > 0u) min_tiles32 = v011_batch_min_tiles32_;

        ap.num_splits = n_splits_grid;
        ap.pos0       = min_tiles32;

        BufferView split_ml  = dummy_buf_.view();
        BufferView split_acc = dummy_buf_.view();
        BufferView ctr_view  = dummy_buf_.view();
        if (n_splits_grid > 1u) {
            const uint32_t alloc_nr  = p.max_rcnt;
            const uint64_t n_slots   = uint64_t(B) * alloc_nr * kNumQHeads * n_splits_grid;
            const uint64_t ml_bytes  = align_up(n_slots * sizeof(float) * 2u);
            const uint64_t acc_bytes = align_up(n_slots * kHeadDim * sizeof(float));
            const uint64_t tot_bytes = ml_bytes + acc_bytes;
            const uint32_t slot      = next_ring_slot(s);
            BufferView base;
            if (tot_bytes <= kRingSlotBytes) {
                const uint64_t ws = alloc_ws_base(s, tot_bytes, slot);
                base = scratch_slice(ws, tot_bytes);
            } else {
                base = alloc_split_kv_ring(s, tot_bytes);
            }
            split_ml  = base.slice(0, ml_bytes);
            split_acc = base.slice(ml_bytes, acc_bytes);
            const uint64_t ctr_bytes = std::max<uint64_t>(512ull, uint64_t(B) * kNumKVHeads * sizeof(uint32_t));
            ctr_view  = ctr_slot_view(slot, 0, ctr_bytes);
        }

        const BufferView sk_bufs[18] = {
            safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
            safe_view(p.k_raw), safe_view(p.v_raw),
            safe_view(p.k_taps), safe_view(p.v_taps),
            safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
            safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
            safe_view(p.stream_descs),
            safe_view(p.out_gated),
            split_ml, split_acc, ctr_view,
        };
        s.dispatch_threadgroups(*pl, kNumKVHeads, n_splits_grid, p.num_streams, thr_tg, 1u, 1u, sk_bufs, 18u, &ap, sizeof(ap));
        return;
    }

    // v0.13.0 / v0.14.0 WHT-Q4 Batch NAX:
    //   - v0.14.0 (`v014_wht_opt_`): Writer Split-K Load Balance + HAS_R1 fix + deferred b_bias + EP_B=3:
    //       B<=8 mr2..4 -> v14_w4 (sp=4 on B<=4, sp=2 on B=5..8 -> 1.14x-1.24x on B=4 R=8/R=12!)
    //       B<=8 mr5..6 -> v14_w8 (sp=2/4 Writer Split-K Load Balance)
    //       B>=9 mr1..5 -> v14_w4 (EP_B=3 + deferred b_bias), mr6 -> v14_w8
    const bool use_v14_wht_batch = v014_wht_opt_ && v013_wht_opt_ && is_vq4_only && v010_wht_nax_opt_ && v011_batch_splitk_opt_ &&
                                   (p.num_streams <= 128u) && (p.max_rcnt >= 1u) && (p.max_rcnt <= 6u) &&
                                   (p.num_streams >= 9u || p.max_rcnt >= 2u || v013_wht_variant_ != 0u);
    const bool use_v13_wht_batch = use_v14_wht_batch ||
                                   (v013_wht_opt_ && is_vq4_only && v010_wht_nax_opt_ && v011_batch_splitk_opt_ &&
                                    (p.num_streams <= 128u) && (p.max_rcnt >= 1u) && (p.max_rcnt <= 6u) &&
                                    (p.num_streams >= 9u || p.max_rcnt >= 3u || v013_wht_variant_ != 0u));
    if (use_v13_wht_batch) {
        const bool use_v15_wht_batch = use_v14_wht_batch && v015_wht_opt_;
        const uint32_t B       = p.num_streams;
        const uint32_t slot_mr = p.max_rcnt - 1u;
        const bool rg_ring_ok  = (p.max_rcnt == 6u) && (B <= 64u) && (is_full || ap.ring_cap >= ap.window + 6u);
        uint32_t var = v013_wht_variant_; // 0=auto, 1=w4, 3=w8, 5=w2rg
        if (var == 0u) {
            if (B >= 9u) {
                var = (p.max_rcnt <= 5u) ? 1u : 3u;
            } else if (use_v14_wht_batch && p.max_rcnt <= 4u) {
                var = 1u; // v14 w4 + Writer Split-K Load Balance (B=4 1K R=12: 1.20x-1.24x, 4K R=8: 1.14x!)
            } else {
                var = 3u; // w8 interleaved + Split-K for B<=8 mr5..6 (and v13 rollback)
            }
        }
        if (var == 5u && !rg_ring_ok) var = 3u;
        if (var == 1u && p.max_rcnt == 6u) var = 3u;

        const bool use_v17_wht_mr6 = v017_attn_batch_opt_ && v016_attn_batch_opt_ && v015_attn_batch_opt_ &&
                                     use_v15_wht_batch && (B >= 9u) && (p.max_rcnt == 6u) && (v013_wht_variant_ == 0u);
        const bool use_rg   = (!use_v17_wht_mr6) && (var == 5u);
        const bool use_w8   = (!use_v17_wht_mr6) && (var == 3u);
        const uint32_t thr_tg = use_rg ? 64u : (use_w8 ? 256u : 128u);

        uint32_t n_splits_grid = 1u;
        uint32_t min_tiles32   = use_rg ? 2u : (use_w8 ? 8u : ((use_v14_wht_batch && B <= 8u) ? 2u : 4u));
        if (is_full) {
            if (v013_wht_full_splits_ > 0u)        n_splits_grid = v013_wht_full_splits_;
            else if (v011_batch_full_splits_ > 0u) n_splits_grid = v011_batch_full_splits_;
            else if (B == 1u)                      n_splits_grid = use_w8 ? 8u : 16u;
            else if (B == 2u)                      n_splits_grid = use_w8 ? 4u : 8u;
            else if (B <= 4u)                      n_splits_grid = use_rg ? 2u : (use_w8 ? 2u : 4u);
            else if (B <= 8u && !use_rg && !use_w8) n_splits_grid = 2u;
            else                                   n_splits_grid = 1u;
        } else {
            if (v013_wht_swa_splits_ > 0u)         n_splits_grid = v013_wht_swa_splits_;
            else if (v011_batch_swa_splits_ > 0u)  n_splits_grid = v011_batch_swa_splits_;
            else if (B == 1u)                      n_splits_grid = use_w8 ? 4u : 8u;
            else if (B == 2u)                      n_splits_grid = 4u;
            else if (B <= 4u)                      n_splits_grid = use_rg ? 2u : (use_w8 ? 2u : 4u);
            else if (B <= 8u && use_v14_wht_batch && !use_rg && !use_w8) n_splits_grid = 2u;
            else                                   n_splits_grid = 1u;
        }
        if (v011_batch_min_tiles32_ > 0u) min_tiles32 = v011_batch_min_tiles32_;

        ap.num_splits = n_splits_grid;
        ap.pos0       = min_tiles32;

        BufferView split_ml  = dummy_buf_.view();
        BufferView split_acc = dummy_buf_.view();
        BufferView ctr_view  = dummy_buf_.view();
        if (n_splits_grid > 1u) {
            const uint32_t alloc_nr  = p.max_rcnt;
            const uint64_t n_slots   = uint64_t(B) * alloc_nr * kNumQHeads * n_splits_grid;
            const uint64_t ml_bytes  = align_up(n_slots * sizeof(float) * 2u);
            const uint64_t acc_bytes = align_up(n_slots * kHeadDim * sizeof(float));
            const uint64_t tot_bytes = ml_bytes + acc_bytes;
            const uint32_t slot      = next_ring_slot(s);
            BufferView base;
            if (tot_bytes <= kRingSlotBytes) {
                const uint64_t ws = alloc_ws_base(s, tot_bytes, slot);
                base = scratch_slice(ws, tot_bytes);
            } else {
                base = alloc_split_kv_ring(s, tot_bytes);
            }
            split_ml  = base.slice(0, ml_bytes);
            split_acc = base.slice(ml_bytes, acc_bytes);
            const uint64_t ctr_mult  = use_rg ? 2ull : 1ull;
            const uint64_t ctr_bytes = std::max<uint64_t>(512ull, uint64_t(B) * ctr_mult * kNumKVHeads * sizeof(uint32_t));
            ctr_view  = ctr_slot_view(slot, 0, ctr_bytes);
        }

        const BufferView sk_bufs[18] = {
            safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
            safe_view(p.k_raw), safe_view(p.v_raw),
            safe_view(p.k_taps), safe_view(p.v_taps),
            safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
            safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
            safe_view(p.stream_descs),
            safe_view(p.out_gated),
            split_ml, split_acc, ctr_view,
        };
        const MetalPipeline* pl = nullptr;
        if (use_v17_wht_mr6) {
            pl = &pso_decode_whtq4_batch_v17_w4_mr6_;
        } else if (use_rg) {
            pl = &pso_decode_whtq4_batch_v13_w2rg_;
        } else if (use_v15_wht_batch && use_w8 && (B >= 9u) && (p.max_rcnt == 6u)) {
            pl = &pso_decode_whtq4_batch_v15_w8_mr6_;
        } else if (use_v14_wht_batch && (B <= 8u || p.max_rcnt <= 4u) && (!use_w8 || p.max_rcnt >= 5u)) {
            pl = use_w8 ? &pso_decode_whtq4_batch_v14_w8_[p.max_rcnt - 5u]
                        : &pso_decode_whtq4_batch_v14_w4_[slot_mr];
        } else {
            pl = use_w8 ? &pso_decode_whtq4_batch_v13_w8_[slot_mr]
                        : &pso_decode_whtq4_batch_v13_w4_[slot_mr];
        }
        const uint32_t grid_y = use_rg ? (n_splits_grid * 2u) : n_splits_grid;
        s.dispatch_threadgroups(*pl, kNumKVHeads, grid_y, p.num_streams, thr_tg, 1u, 1u, sk_bufs, 18u, &ap, sizeof(ap));
        return;
    }

    const bool bf16_auto_v12 = (!is_quant) && (p.num_streams >= 10u) && (p.max_rcnt >= 2u);
    const bool use_v12_batch = v012_batch_attn_opt_ && v011_batch_splitk_opt_ && (p.num_streams <= 128u) &&
                               (is_vq4_only ? v010_wht_nax_opt_
                                            : (!is_quant && (v012_batch_bf16_mode_ != 0u || bf16_auto_v12) &&
                                               (p.max_rcnt != 2u || v010_bf16_batch_opt_)));
    if (use_v12_batch) {
        const uint32_t B       = p.num_streams;
        const uint32_t slot_mr = (p.max_rcnt <= 1u) ? 0u : ((p.max_rcnt <= 4u) ? (p.max_rcnt - 1u) : 4u);
        const bool use_w8      = is_vq4_only && ((v012_batch_wht_mode_ == 2u) || (v012_batch_wht_mode_ == 0u && B <= 8u));
        const bool bf_use_w2   = !is_vq4_only && ((v012_batch_bf16_mode_ == 3u) ||
                                                  (v012_batch_bf16_mode_ == 0u && p.max_rcnt >= 2u && p.max_rcnt <= 4u));
        const bool bf_use_pv64 = !is_vq4_only && ((v012_batch_bf16_mode_ == 2u && p.max_rcnt >= 2u) ||
                                                  (v012_batch_bf16_mode_ == 0u && p.max_rcnt >= 5u));
        const uint32_t thr_tg  = is_vq4_only ? (use_w8 ? 256u : 128u) : (bf_use_w2 ? 64u : 128u);
        uint32_t n_splits_grid = 1u;
        uint32_t min_tiles32   = (thr_tg == 256u) ? 8u : 4u;
        if (is_vq4_only) {
            if (is_full) {
                if (v011_batch_full_splits_ > 0u)      n_splits_grid = v011_batch_full_splits_;
                else if (B == 1u)                      n_splits_grid = use_w8 ? 8u : 16u;
                else if (B == 2u)                      n_splits_grid = use_w8 ? 4u : 8u;
                else if (B <= 4u)                      n_splits_grid = use_w8 ? 2u : 4u;
                else if (B <= 8u && !use_w8)           n_splits_grid = 2u;
                else                                   n_splits_grid = 1u;
            } else {
                if (v011_batch_swa_splits_ > 0u)       n_splits_grid = v011_batch_swa_splits_;
                else if (B == 1u)                      n_splits_grid = use_w8 ? 4u : 8u;
                else if (B == 2u)                      n_splits_grid = 4u;
                else if (B <= 4u)                      n_splits_grid = 2u;
                else                                   n_splits_grid = 1u;
            }
        } else {
            if (is_full) {
                if (v011_batch_full_splits_ > 0u)      n_splits_grid = v011_batch_full_splits_;
                else if (B == 1u)                      n_splits_grid = 16u;
                else if (B == 2u)                      n_splits_grid = 8u;
                else if (B <= 4u)                      n_splits_grid = 4u;
                else if (B <= 8u)                      n_splits_grid = 2u;
                else                                   n_splits_grid = 1u;
            } else {
                if (v011_batch_swa_splits_ > 0u)       n_splits_grid = v011_batch_swa_splits_;
                else if (B == 1u)                      n_splits_grid = 8u;
                else if (B == 2u)                      n_splits_grid = 4u;
                else if (B <= 4u)                      n_splits_grid = 2u;
                else                                   n_splits_grid = 1u;
            }
        }
        if (v011_batch_min_tiles32_ > 0u) min_tiles32 = v011_batch_min_tiles32_;

        ap.num_splits = n_splits_grid;
        ap.pos0       = min_tiles32;

        BufferView split_ml  = dummy_buf_.view();
        BufferView split_acc = dummy_buf_.view();
        BufferView ctr_view  = dummy_buf_.view();
        if (n_splits_grid > 1u) {
            const uint32_t alloc_nr  = (p.max_rcnt <= 4u) ? p.max_rcnt : 6u;
            const uint64_t n_slots   = uint64_t(B) * alloc_nr * kNumQHeads * n_splits_grid;
            const uint64_t ml_bytes  = align_up(n_slots * sizeof(float) * 2u);
            const uint64_t acc_bytes = align_up(n_slots * kHeadDim * sizeof(float));
            const uint64_t tot_bytes = ml_bytes + acc_bytes;
            const uint32_t slot      = next_ring_slot(s);
            BufferView base;
            if (tot_bytes <= kRingSlotBytes) {
                const uint64_t ws = alloc_ws_base(s, tot_bytes, slot);
                base = scratch_slice(ws, tot_bytes);
            } else {
                base = alloc_split_kv_ring(s, tot_bytes);
            }
            split_ml  = base.slice(0, ml_bytes);
            split_acc = base.slice(ml_bytes, acc_bytes);
            const uint64_t ctr_bytes = std::max<uint64_t>(512ull, uint64_t(B) * kNumKVHeads * sizeof(uint32_t));
            ctr_view  = ctr_slot_view(slot, 0, ctr_bytes);
        }

        const BufferView sk_bufs[18] = {
            safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
            safe_view(p.k_raw), safe_view(p.v_raw),
            safe_view(p.k_taps), safe_view(p.v_taps),
            safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
            safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
            safe_view(p.stream_descs),
            safe_view(p.out_gated),
            split_ml, split_acc, ctr_view,
        };
        const MetalPipeline& pl = is_vq4_only
            ? (use_w8 ? pso_decode_whtq4_batch_v12_w8_[slot_mr] : pso_decode_whtq4_batch_v12_[slot_mr])
            : (bf_use_w2 ? pso_decode_bf16_batch_v12_w2_[slot_mr]
                         : (bf_use_pv64 ? pso_decode_bf16_batch_v12_w8_[slot_mr] : pso_decode_bf16_batch_v12_[slot_mr]));
        s.dispatch_threadgroups(pl, kNumKVHeads, n_splits_grid, p.num_streams, thr_tg, 1u, 1u, sk_bufs, 18u, &ap, sizeof(ap));
        return;
    }

    const bool sk_eligible = v011_batch_splitk_opt_ && (p.num_streams <= 128u) &&
                             (is_quant ? (p.max_rcnt <= 1u || v010_wht_nax_opt_)
                                       : (p.max_rcnt != 2u || v010_bf16_batch_opt_));
    if (sk_eligible) {
        const uint32_t B = p.num_streams;
        // Use hardware NAX `mr1_whtq4_g3_batch_sk` on WHT-Q4 R=1 (1.36x-2.5x faster than SIMT m1 on Full; also test SWA!).
        const bool use_mr1_whtq4 = is_vq4_only && (p.max_rcnt <= 1u) && v010_wht_nax_opt_;
        uint32_t n_splits_grid = 1u;
        uint32_t min_tiles32   = 8u;
        if (is_quant) {
            if (p.max_rcnt <= 1u && !use_mr1_whtq4) {
                // SIMT m1_wht_g3_batch_sk (WHT-Q8 / Q8_B32): 4 TGs/core -> split deeper on long Full!
                if (is_full) {
                    if (v011_batch_full_splits_ > 0u)      n_splits_grid = v011_batch_full_splits_;
                    else if (B <= 2u)                      { n_splits_grid = 8u; min_tiles32 = 8u; }
                    else if (B <= 4u)                      { n_splits_grid = 8u; min_tiles32 = 24u; }
                    else                                   { n_splits_grid = 8u; min_tiles32 = 32u; }
                } else {
                    if (v011_batch_swa_splits_ > 0u)       n_splits_grid = v011_batch_swa_splits_;
                    else if (B <= 2u)                      n_splits_grid = 4u;
                    else if (B <= 4u)                      n_splits_grid = 2u;
                    else                                   n_splits_grid = 1u;
                }
            } else {
                // NAX mr{1,2,3,4,6}_wht[q4]_g3_batch_sk (2-3 TGs/core on 40-core M5 Max):
                // Wave-exact saturation = 64-80 TGs: B=1 -> sp=8(Full)/4(SWA), B=2 -> sp=4, B=3..4 -> sp=2 (64 TGs = 1 full wave!), B>=5 -> sp=1!
                if (is_full) {
                    if (v011_batch_full_splits_ > 0u)      n_splits_grid = v011_batch_full_splits_;
                    else if (B == 1u)                      n_splits_grid = 8u;
                    else if (B == 2u)                      n_splits_grid = 4u;
                    else if (B <= 4u)                      n_splits_grid = 2u;
                    else                                   n_splits_grid = 1u;
                } else {
                    if (v011_batch_swa_splits_ > 0u)       n_splits_grid = v011_batch_swa_splits_;
                    else if (B <= 2u)                      n_splits_grid = 4u;
                    else if (B <= 4u)                      n_splits_grid = 2u;
                    else                                   n_splits_grid = 1u;
                }
            }
        } else {
            // BF16 is DRAM-bandwidth bound at >= 32 TGs (B >= 4); Split-K fills cores strictly for B = 1..3!
            if (is_full) {
                if (v011_batch_full_splits_ > 0u)          n_splits_grid = v011_batch_full_splits_;
                else if (B == 1u)                          n_splits_grid = 8u;
                else if (B == 2u)                          n_splits_grid = 4u;
                else if (B == 3u)                          n_splits_grid = 2u;
                else                                       n_splits_grid = 1u;
            } else {
                if (v011_batch_swa_splits_ > 0u)           n_splits_grid = v011_batch_swa_splits_;
                else if (B == 1u)                          n_splits_grid = 4u;
                else if (B <= 3u)                          n_splits_grid = 2u;
                else                                       n_splits_grid = 1u;
            }
        }
        if (v011_batch_min_tiles32_ > 0u) min_tiles32 = v011_batch_min_tiles32_;

        // Always use `_sk` when n_splits_grid > 1 OR when `whtq4_g3_batch_sk` applies (2x/1.5x occupancy even at grid.y=1!).
        const bool use_sk_kernel = (n_splits_grid > 1u) || (is_vq4_only && (p.max_rcnt >= 2u || use_mr1_whtq4));
        if (use_sk_kernel) {
            ap.num_splits = n_splits_grid;
            ap.pos0       = min_tiles32; // Dynamic per-stream min 32-key tiles per split (`k_min_t8 = max(8, pos0*4)` on m1)

            BufferView split_ml  = dummy_buf_.view();
            BufferView split_acc = dummy_buf_.view();
            BufferView ctr_view  = dummy_buf_.view();
            if (n_splits_grid > 1u) {
                const uint32_t alloc_nr = (p.max_rcnt <= 4u) ? p.max_rcnt : 6u;
                const uint64_t n_slots  = uint64_t(B) * alloc_nr * kNumQHeads * n_splits_grid;
                const uint64_t ml_bytes = align_up(n_slots * sizeof(float) * 2u);
                const uint64_t acc_bytes = align_up(n_slots * kHeadDim * sizeof(float));
                const uint64_t tot_bytes = ml_bytes + acc_bytes;
                const uint32_t slot = next_ring_slot(s);
                BufferView base;
                if (tot_bytes <= kRingSlotBytes) {
                    const uint64_t ws = alloc_ws_base(s, tot_bytes, slot);
                    base = scratch_slice(ws, tot_bytes);
                } else {
                    base = alloc_split_kv_ring(s, tot_bytes);
                }
                split_ml  = base.slice(0, ml_bytes);
                split_acc = base.slice(ml_bytes, acc_bytes);
                const uint64_t ctr_bytes = std::max<uint64_t>(512ull, uint64_t(B) * kNumKVHeads * sizeof(uint32_t));
                ctr_view  = ctr_slot_view(slot, 0, ctr_bytes);
            }

            const BufferView sk_bufs[18] = {
                safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
                safe_view(p.k_raw), safe_view(p.v_raw),
                safe_view(p.k_taps), safe_view(p.v_taps),
                safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
                safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
                safe_view(p.stream_descs),
                safe_view(p.out_gated),
                split_ml, split_acc, ctr_view,
            };

            const MetalPipeline* pl = nullptr;
            if (is_quant) {
                if (p.max_rcnt <= 1u) {
                    pl = use_mr1_whtq4 ? &pso_decode_mr1_whtq4_g3_batch_sk_ : &pso_decode_m1_wht_g3_batch_sk_;
                } else if (is_vq4_only) {
                    if (p.max_rcnt == 2u)      pl = &pso_decode_mr2_whtq4_g3_batch_sk_;
                    else if (p.max_rcnt == 3u) pl = &pso_decode_mr3_whtq4_g3_batch_sk_;
                    else if (p.max_rcnt == 4u) pl = &pso_decode_mr4_whtq4_g3_batch_sk_;
                    else                       pl = &pso_decode_mr6_whtq4_g3_batch_sk_;
                } else {
                    if (p.max_rcnt == 2u)      pl = &pso_decode_mr2_wht_g3_batch_sk_;
                    else if (p.max_rcnt == 3u) pl = &pso_decode_mr3_wht_g3_batch_sk_;
                    else if (p.max_rcnt == 4u) pl = &pso_decode_mr4_wht_g3_batch_sk_;
                    else                       pl = &pso_decode_mr6_wht_g3_batch_sk_;
                }
            } else {
                if (p.max_rcnt <= 1u)      pl = &pso_decode_m1_g3_batch_sk_;
                else if (p.max_rcnt == 2u) pl = &pso_decode_mr2_g3_batch_sk_;
                else if (p.max_rcnt == 3u) pl = &pso_decode_mr3_g3_batch_sk_;
                else if (p.max_rcnt == 4u) pl = &pso_decode_mr4_g3_batch_sk_;
                else                       pl = &pso_decode_mr6_g3_batch_sk_;
            }
            s.dispatch_threadgroups(*pl, kNumKVHeads, n_splits_grid, p.num_streams, 256u, 1u, 1u, sk_bufs, 18u, &ap, sizeof(ap));
            return;
        }
    }

    const BufferView bufs[15] = {
        safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.gate), safe_view(p.sink),
        safe_view(p.k_raw), safe_view(p.v_raw),
        safe_view(p.k_taps), safe_view(p.v_taps),
        safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale), safe_view(p.rel_proj_t),
        safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
        safe_view(p.stream_descs),
        safe_view(p.out_gated),
    };

    const MetalPipeline* pl = nullptr;
    if (is_quant) {
        if (p.max_rcnt <= 1u) {
            pl = &pso_decode_m1_wht_g3_batch_;
        } else if (v010_wht_nax_opt_) {
            if (p.max_rcnt == 2u)      pl = &pso_decode_mr2_wht_g3_batch_;
            else if (p.max_rcnt == 3u) pl = &pso_decode_mr3_wht_g3_batch_;
            else if (p.max_rcnt == 4u) pl = &pso_decode_mr4_wht_g3_batch_;
            else                       pl = &pso_decode_mr6_wht_g3_batch_;
        } else {
            if (p.max_rcnt == 2u)      pl = (v090_attn_opt_ && is_full) ? &pso_decode_mr2_wht_g3_batch_v090_ : &pso_decode_mr2_wht_g3_batch_simt_;
            else if (p.max_rcnt == 3u) pl = v090_attn_opt_ ? &pso_decode_mr3_wht_g3_batch_v090_ : &pso_decode_mr3_wht_g3_batch_simt_;
            else if (p.max_rcnt == 4u) pl = v090_attn_opt_ ? &pso_decode_mr4_wht_g3_batch_v090_ : &pso_decode_mr4_wht_g3_batch_simt_;
            else                       pl = v090_attn_opt_ ? &pso_decode_mr6_wht_g3_batch_v090_ : &pso_decode_mr6_wht_g3_batch_simt_;
        }
    } else {
        if (p.max_rcnt <= 1u)      pl = &pso_decode_m1_g3_batch_;
        else if (p.max_rcnt == 2u) pl = v010_bf16_batch_opt_ ? &pso_decode_mr2_g3_batch_ : &pso_decode_mr2_g3_batch_simt_;
        else if (p.max_rcnt == 3u) pl = &pso_decode_mr3_g3_batch_;
        else if (p.max_rcnt == 4u) pl = &pso_decode_mr4_g3_batch_;
        else                       pl = &pso_decode_mr6_g3_batch_;
    }
    s.dispatch_threadgroups(*pl, kNumKVHeads, 1u, p.num_streams, 256u, 1u, 1u, bufs, 15u, &ap, sizeof(ap));
}

void AttnDispatcher::encode_attn_prefill_nax(MetalCommandStream& s, const AttnPrefillNaxDispatch& p) {
    const uint32_t T = p.num_tokens;
    if (T == 0u) return;

    const uint32_t H = kNumQHeads;     // 24
    const uint32_t Hk = kNumKVHeads;   // 8
    const uint32_t Dh = kHeadDim;      // 128
    const uint32_t d_rel = kDRel;      // 16
    const uint32_t E_rel = kRelExtent; // 1024

    const bool is_full = p.is_full_visit;
    const uint32_t window = is_full ? 0u : kSlidingWindow;
    const uint32_t lo_vis = (!is_full && window > 0u && p.pos0 + 1u > window)
                              ? (p.pos0 + 1u - window) : 0u;
    const uint32_t kbase = lo_vis & ~31u;
    const uint32_t n_kv_raw = (p.pos0 + T) - kbase;
    const uint32_t n_kv_stage_full = (n_kv_raw + 31u) & ~31u;
    const uint32_t num_qt      = ceil_div(T, 32u);
    const uint32_t T_pad       = num_qt * 32u;
    static const bool kForceSwaStage     = (std::getenv("DYNAMO_FORCE_SWA_STAGE") != nullptr);
    static const bool kDisableDirectAttn = (std::getenv("DYNAMO_DISABLE_DIRECT_ATTN") != nullptr);
    static const bool kForceS12Direct    = (std::getenv("DYNAMO_PREFILL_S12_DIRECT") != nullptr);
    static const bool kForceInt8S12      = (std::getenv("DYNAMO_PREFILL_INT8_S12") != nullptr);

    const bool interleaved_pq = (T > 1u) && p.r_raw.buffer == p.q_raw.buffer &&
                                (p.r_raw.offset > p.q_raw.offset) &&
                                ((p.r_raw.offset - p.q_raw.offset) == uint64_t(H * Dh) * sizeof(uint16_t));
    const uint32_t nq_stride = interleaved_pq
        ? std::max(H * Dh, uint32_t(p.q_raw.size / (uint64_t(T) * sizeof(uint16_t))))
        : (H * Dh);
    const bool interleaved_kv = (T > 1u) && interleaved_pq && p.k_raw.buffer == p.q_raw.buffer &&
                                p.k_raw.offset > p.q_raw.offset;
    const uint32_t pkv_stride = interleaved_kv ? nq_stride : (Hk * Dh);

    static const uint32_t kAutoInt8MinKv = []() -> uint32_t {
        const char* e = std::getenv("DYNAMO_AUTO_INT8_QK_MIN_KV");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 4096u;
    }();
    static const bool kForceBq64 = (std::getenv("DYNAMO_PREFILL_BQ64") != nullptr);

    const uint32_t total_keys = (p.pos0 + T) - lo_vis;
    const bool use_int8_qk = p.int8_qk || (is_full && kAutoInt8MinKv > 0u && total_keys >= kAutoInt8MinKv && T >= 320u);
    const uint32_t num_kt_total = n_kv_stage_full / 32u;

    uint32_t n_pf_splits = 1u;
    if (!use_int8_qk) {
        if (num_qt * Hk < 80u && num_kt_total >= 8u) {
            const uint32_t want = ceil_div(96u, num_qt * Hk);
            n_pf_splits = std::clamp(std::min(want, num_kt_total / 4u), 1u, 16u);
        }
    }

    const bool want_direct         = v060_opt_ && !kDisableDirectAttn;
    const bool alias_stage_to_proc = (p.pos0 == 0u);
    const bool v070_rel_ok         = p.rel_on_the_fly && (E_rel >= 48u) && (d_rel == 16u);
    // v0.7.0 Win 3 SWA & short pos0==0 Full fast path:
    //   mode 0 (default): 1-dispatch unified BF16 prologue (+ fused hist ring stage + pos0==0 kv_write) +
    //                     lean `bfloat` QK->F32 + `half` P x `bfloat` V -> `half` O (`1.65-1.75x`, 1.7x more accurate than v0.6!)
    //   mode 1:           all-FP16 QKV/P/O diagnostic mode (`bfloat` rel + `half` QKV/P/O)
    //   mode 2:           BF16 QK->F32 + `half` P x `bfloat` V -> `float` O diagnostic mode
    const bool v090_kv_ok          = (p.kv_dtype == KVDtype::BF16) || v090_attn_opt_;
    const bool use_v070_full_fp16  = v070_prefill_opt_ && (v070_swa_mode_ == 0) &&
                                     is_full && (p.pos0 == 0u) && (T <= 3072u) &&
                                     want_direct && !use_int8_qk && (n_pf_splits == 1u) &&
                                     v070_rel_ok && v090_kv_ok && !kForceSwaStage;
    const bool use_v013_full_f32   = v013_prefill_attn_opt_ && v070_prefill_opt_ &&
                                     (v070_swa_mode_ == 0) && is_full && (p.pos0 > 0u) && (total_keys < 4096u) &&
                                     want_direct && !use_int8_qk && (n_pf_splits == 1u) &&
                                     v070_rel_ok && v090_kv_ok && !kForceSwaStage;
    const bool use_v070_swa_fp16   = v070_prefill_opt_ && (v070_swa_mode_ == 1) &&
                                     (!is_full) && want_direct && !use_int8_qk && (n_pf_splits == 1u) &&
                                     v070_rel_ok && (p.kv_dtype == KVDtype::BF16) && (window <= 1024u) &&
                                     (p.ring_capacity >= 16u) && !kForceSwaStage;
    const bool use_v070_swa_bf16   = use_v070_full_fp16 || use_v013_full_f32 ||
                                     (v070_prefill_opt_ && (v070_swa_mode_ == 0 || v070_swa_mode_ == 2) &&
                                      (!is_full) && want_direct && !use_int8_qk && (n_pf_splits == 1u) &&
                                      v070_rel_ok && v090_kv_ok && (window <= 1024u) &&
                                      (p.ring_capacity >= 16u) && !kForceSwaStage);
    const bool use_v070_swa_uni    = use_v070_swa_fp16 || use_v070_swa_bf16;
    // v0.6.0 SWA pos0 > 0: stage ONLY <=1056 historical ring tokens (not all T+1056 -> 3.5x less
    // staging traffic + unlocks direct s6 NAX!).
    const bool staged_hist_only    = (!is_full) && !alias_stage_to_proc && !use_v070_swa_uni &&
                                     want_direct && !use_int8_qk && (n_pf_splits == 1u) &&
                                     ((p.pos0 & 31u) == 0u) && (p.pos0 > kbase) && !kForceSwaStage;
    // v0.9.0 Goldmine 3A: for quantized Full (`wht_q4`/`wht_q8`/`q8`) at `pos0 > 0`, stage ONLY historical `V[0..pos0-1]`
    // concurrently with `prep_k pass 1` + `prep_q` -> unlocks 2-stage 70 TFLOP/s v0.7.0 INT8-QK + overlapped `kv_write`!
    const bool staged_hist_v       = v090_attn_opt_ && v070_prefill_opt_ && is_full && use_int8_qk &&
                                     want_direct && v070_rel_ok && !kForceInt8S12 &&
                                     (p.kv_dtype != KVDtype::BF16) && (p.pos0 > 0u) && ((p.pos0 & 31u) == 0u);
    const bool need_swa_stage      = (!is_full) && !alias_stage_to_proc && !use_v070_swa_uni && !staged_hist_only &&
                                     (p.kv_dtype != KVDtype::BF16 || kForceSwaStage ||
                                      (want_direct && !use_int8_qk && n_pf_splits == 1u));
    const bool run_stage_kernel    = staged_hist_only || need_swa_stage;
    const bool stage_active        = alias_stage_to_proc || need_swa_stage || use_v070_swa_uni;
    const uint32_t n_hist_swa      = p.pos0 - kbase;
    const uint32_t n_kv_stage      = use_v070_swa_uni ? (((n_hist_swa + T) + 31u) & ~31u)
                                                      : (staged_hist_only ? n_hist_swa
                                                                          : (staged_hist_v ? p.pos0 : n_kv_stage_full));
    const uint32_t swa_kv_start    = (!is_full && T > p.ring_capacity) ? (T - p.ring_capacity) : 0u;
    const uint32_t swa_n_tail      = T - swa_kv_start;

    const bool direct_kv_ok_pre    = want_direct &&
                                     (stage_active || staged_hist_only || staged_hist_v ||
                                      (is_full && p.kv_dtype == KVDtype::BF16 &&
                                       (p.pos0 & 31u) == 0u && (p.page_tokens & 31u) == 0u));
    const bool use_v070_int8       = v070_prefill_opt_ && use_int8_qk && direct_kv_ok_pre && v070_rel_ok && !kForceInt8S12;
    const bool use_v070_int8_2stg  = use_v070_int8 && is_full &&
                                     (v070_int8_mode_ == 2 || (v070_int8_mode_ == 0 && p.pos0 >= 4096u));

    attn_abi::AttnPrefillParams ap{};
    ap.T           = T;
    ap.H           = H;
    ap.Hk          = Hk;
    ap.Dh          = Dh;
    ap.d_rel       = d_rel;
    ap.E_rel       = E_rel;
    ap.window      = window;
    ap.ring_cap    = p.ring_capacity;
    ap.page_tokens = p.page_tokens;
    ap.conv_rr     = kConvRingRows;
    ap.pos0        = p.pos0;
    ap.flags       = (is_full ? 1u : 0u) |
                     (use_int8_qk ? 2u : 0u) |
                     (p.rel_on_the_fly ? 4u : 0u) |
                     (!is_full ? 8u : 0u) |
                     (stage_active ? 16u : 0u) |
                     (p.kv_hot_bf16.valid() ? 64u : 0u) |
                     (interleaved_pq ? 128u : 0u) |
                     ((staged_hist_only || staged_hist_v) ? 512u : 0u);
    ap.kv_dtype    = static_cast<uint32_t>(p.kv_dtype);
    ap.n_kv_stage  = n_kv_stage;
    ap.kbase       = kbase;
    ap.lo_vis      = lo_vis;
    ap.num_kt      = num_kt_total;
    ap.tau_floor   = kLogScalingNFloor;
    ap.qk_clip     = kQkL2Clip;
    ap.rel_clip    = kRelL2Clip;
    ap.eps         = kRmsNormEps;
    ap.src_eps     = kSrcEps;
    ap.scale       = kAttnScale;
    ap.cscale      = is_full ? kConvScaleDyn : kConvScaleStatic;
    ap.tau_alpha   = kLogScalingAlpha;
    ap.nq_stride   = nq_stride;
    ap.pkv_stride  = pkv_stride;
    ap.n_red_splits = use_int8_qk ? std::max(1u, std::min(32u, ceil_div(total_keys, 256u))) : n_pf_splits;

    const uint64_t q_bytes     = align_up(uint64_t(H) * T_pad * Dh * sizeof(uint16_t));
    const uint64_t r_bytes     = align_up(uint64_t(H) * T_pad * d_rel * sizeof(uint16_t));
    const uint64_t kv_bytes    = use_v070_swa_uni
                                     ? align_up(uint64_t(Hk) * n_kv_stage * Dh * sizeof(uint16_t))
                                     : align_up(uint64_t(Hk) * T_pad * Dh * sizeof(uint16_t));
    const uint64_t rel_bytes   = (!p.rel_on_the_fly)
                                     ? align_up(uint64_t(T) * H * E_rel * sizeof(uint16_t))
                                     : 0ull;
    const uint64_t tail_bytes  = (use_v070_swa_fp16 && p.pos0 > 0u)
                                     ? align_up(uint64_t(Hk) * swa_n_tail * Dh * sizeof(uint16_t))
                                     : 0ull;
    const uint64_t stg_k_bytes = (!use_v070_swa_uni && !alias_stage_to_proc && run_stage_kernel)
                                     ? align_up(uint64_t(Hk) * n_kv_stage * Dh * sizeof(uint16_t))
                                     : 0ull;
    const uint64_t stg_v_bytes = (!use_v070_swa_uni && !alias_stage_to_proc && (run_stage_kernel || staged_hist_v))
                                     ? align_up(uint64_t(Hk) * n_kv_stage * Dh * sizeof(uint16_t))
                                     : 0ull;

    const uint64_t sp_ml_bytes  = (n_pf_splits > 1u) ? align_up(uint64_t(T) * H * n_pf_splits * sizeof(float) * 2u) : 0;
    const uint64_t sp_acc_bytes = (n_pf_splits > 1u) ? align_up(uint64_t(T) * H * n_pf_splits * Dh * sizeof(float)) : 0;

    const uint64_t pmu_bytes    = use_int8_qk ? align_up(uint64_t(Hk) * ap.n_red_splits * Dh * sizeof(float)) : 0;
    const uint64_t muk_bytes    = use_int8_qk ? align_up(uint64_t(Hk) * Dh * sizeof(float)) : 0;
    const uint64_t ki8_bytes    = use_int8_qk ? align_up(uint64_t(Hk) * ap.num_kt * 32u * Dh * sizeof(int8_t)) : 0;
    const uint64_t sk_bytes     = use_int8_qk ? align_up(uint64_t(Hk) * ap.num_kt * sizeof(float)) : 0;
    const uint64_t qi8_bytes    = use_int8_qk ? align_up(uint64_t(H) * T_pad * Dh * sizeof(int8_t)) : 0;
    const uint64_t sq_bytes     = use_int8_qk ? align_up(uint64_t(H) * num_qt * sizeof(float)) : 0;
    const uint64_t seff_bytes   = use_int8_qk ? align_up(uint64_t(T) * H * sizeof(float)) : 0;
    const uint64_t hml_bytes    = use_v070_int8_2stg ? align_up(uint64_t(T) * H * sizeof(float) * 2u) : 0;
    const uint64_t hacc_bytes   = use_v070_int8_2stg ? align_up(uint64_t(T) * H * Dh * sizeof(float)) : 0;

    const uint64_t need_bytes = q_bytes + r_bytes + kv_bytes * 2u + rel_bytes + tail_bytes * 2u + stg_k_bytes + stg_v_bytes +
                                sp_ml_bytes + sp_acc_bytes +
                                pmu_bytes + muk_bytes + ki8_bytes + sk_bytes + qi8_bytes + sq_bytes + seff_bytes +
                                hml_bytes + hacc_bytes;
    const bool use_caller_ws = p.scratch.valid() && (p.scratch.size >= need_bytes);
    const uint64_t ws_base = use_caller_ws ? 0ull : alloc_ws_base(s, need_bytes, next_ring_slot(s));
    auto slice_ws = [&](uint64_t& off, uint64_t bytes) -> BufferView {
        if (bytes == 0ull) return dummy_buf_.view();
        BufferView v = use_caller_ws ? p.scratch.slice(off, bytes) : scratch_slice(ws_base + off, bytes);
        off += bytes;
        return v;
    };
    uint64_t ws_off = 0;
    BufferView q_proc   = slice_ws(ws_off, q_bytes);
    BufferView r_proc   = slice_ws(ws_off, r_bytes);
    BufferView k_proc   = slice_ws(ws_off, kv_bytes);
    BufferView v_proc   = slice_ws(ws_off, kv_bytes);
    BufferView rel_buf  = (rel_bytes > 0ull) ? slice_ws(ws_off, rel_bytes) : dummy_buf_.view();
    BufferView k_tail   = (tail_bytes > 0ull) ? slice_ws(ws_off, tail_bytes) : k_proc;
    BufferView v_tail   = (tail_bytes > 0ull) ? slice_ws(ws_off, tail_bytes) : v_proc;
    BufferView k_stage  = (alias_stage_to_proc || use_v070_swa_uni) ? k_proc : ((stg_k_bytes > 0ull) ? slice_ws(ws_off, stg_k_bytes) : k_proc);
    BufferView v_stage  = (alias_stage_to_proc || use_v070_swa_uni) ? v_proc : ((stg_v_bytes > 0ull) ? slice_ws(ws_off, stg_v_bytes) : v_proc);

    // Step 1: Prologue (v0.7.0/v0.9.0 unified prologue fuses hist ring stage + pos0==0 kv_write into 1 dispatch;
    //                   v0.15.0 Target 3 launches 40-TG parallel hist staging on Single BF16 SWA pos0 > 0!)
    const bool use_v15_pf = v015_prefill_opt_ && v014_prefill_opt_;
    const bool v17_pf_en  = v017_prefill_opt_ && v016_prefill_opt_ && use_v15_pf;
    const bool fuse_kv_in_pro = v060_opt_ && (p.pos0 == 0u);
    {
        if (use_v070_swa_uni && p.kv_dtype == KVDtype::BF16) {
            attn_abi::AttnPrefillParams ap_pro = ap;
            if (fuse_kv_in_pro) ap_pro.flags |= 256u;
            const bool split_hist = use_v15_pf && (!is_full) && (n_hist_swa > 0u);
            if (split_hist) ap_pro.flags |= 8192u;
            const BufferView bufs[22] = {
                safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.k_raw), safe_view(p.v_raw),
                safe_view(p.k_taps), safe_view(p.v_taps), safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale),
                safe_view(p.rel_proj_t), safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
                safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
                q_proc, r_proc, k_proc, v_proc, safe_view(p.page_table),
                safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                k_tail, v_tail,
            };
            const uint32_t pro_rows = std::max(std::max(T_pad, n_hist_swa), n_kv_stage - n_hist_swa);
            const MetalPipeline& pl_pro = use_v070_swa_fp16 ? pso_prefill_prologue_swa_fp16_
                                                            : pso_prefill_prologue_swa_bf16_;
            s.dispatch_threadgroups(pl_pro, split_hist ? (H + 2u * Hk) : (H + Hk), ceil_div(pro_rows, 8u), 1,
                                    256, 1, 1, bufs, 22, &ap_pro, sizeof(ap_pro));
        } else if (use_v070_swa_uni && p.pos0 > 0u) {
            const BufferView bufs[23] = {
                safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.k_raw), safe_view(p.v_raw),
                safe_view(p.k_taps), safe_view(p.v_taps), safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale),
                safe_view(p.rel_proj_t), safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
                safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
                q_proc, r_proc, k_proc, v_proc, safe_view(p.page_table),
                safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
                safe_view(p.kv_hot_bf16),
            };
            const uint32_t pro_rows = std::max(std::max(T_pad, n_hist_swa), n_kv_stage - n_hist_swa);
            s.dispatch_threadgroups(pso_prefill_prologue_swa_bf16_quant_, H + Hk,
                                    ceil_div(pro_rows, 8u), 1, 256, 1, 1, bufs, 23, &ap, sizeof(ap));
        } else if (v060_opt_) {
            attn_abi::AttnPrefillParams ap_pro = ap;
            if (fuse_kv_in_pro) ap_pro.flags |= 256u;
            const BufferView bufs[24] = {
                safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.k_raw), safe_view(p.v_raw),
                safe_view(p.k_taps), safe_view(p.v_taps), safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale),
                safe_view(p.rel_proj_t), safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
                safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
                q_proc, r_proc, k_proc, v_proc, rel_buf,
                safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
                safe_view(p.kv_hot_bf16), safe_view(p.page_table),
            };
            s.dispatch_threadgroups(pso_prefill_prologue_v2_, H + Hk, ceil_div(T_pad, 8u), 1,
                                    256, 1, 1, bufs, 24, &ap_pro, sizeof(ap_pro));
        } else {
            const BufferView bufs[18] = {
                safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.k_raw), safe_view(p.v_raw),
                safe_view(p.k_taps), safe_view(p.v_taps), safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale),
                safe_view(p.rel_proj_t), safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
                safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
                q_proc, r_proc, k_proc, v_proc, rel_buf,
            };
            s.dispatch_threadgroups(pso_prefill_prologue_, H, ceil_div(T_pad, 8u), 1, 256, 1, 1, bufs, 18, &ap, sizeof(ap));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // Step 2: Stage contiguous SWA ring when `pos0 > 0` (eliminated when `use_v070_swa_uni`!)
    if (run_stage_kernel) {
        const BufferView bufs[10] = {
            safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
            safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
            safe_view(p.kv_hot_bf16), safe_view(p.page_table),
            k_proc, v_proc, k_stage, v_stage,
        };
        s.dispatch_threadgroups(pso_prefill_kv_stage_, ceil_div(n_kv_stage, 4u), Hk, 1,
                                128, 1, 1, bufs, 10, &ap, sizeof(ap));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    const bool direct_kv_ok = direct_kv_ok_pre;
    // Step 4 (`kv_write`) overlaps Step 3 whenever Step 3 never aliases `kv_write` destinations:
    //   - SWA when all history is staged (`stage_active || staged_hist_only`, including `use_v070_swa_uni`)
    //   - Full BF16 or `staged_hist_v` (Step 3 reads only `v_stage`/`v_proc`/`k_i8`, never `kv_cache`/`kv_hot_bf16`!)
    const bool overlap_kv_write = !fuse_kv_in_pro &&
                                  ((!use_int8_qk && (n_pf_splits == 1u) && (stage_active || staged_hist_only)) ||
                                   (is_full && (p.kv_dtype == KVDtype::BF16 || staged_hist_v) && (n_pf_splits == 1u)));

    // Step 3: Flash Prefill Attention
    if (use_int8_qk) {
        BufferView part_mu  = slice_ws(ws_off, pmu_bytes);
        BufferView mu_k     = slice_ws(ws_off, muk_bytes);
        BufferView k_i8     = slice_ws(ws_off, ki8_bytes);
        BufferView s_k      = slice_ws(ws_off, sk_bytes);
        BufferView q_i8     = slice_ws(ws_off, qi8_bytes);
        BufferView s_q      = slice_ws(ws_off, sq_bytes);
        BufferView sink_eff = slice_ws(ws_off, seff_bytes);
        BufferView hist_ml  = (hml_bytes > 0ull) ? slice_ws(ws_off, hml_bytes) : dummy_buf_.view();
        BufferView hist_acc = (hacc_bytes > 0ull) ? slice_ws(ws_off, hacc_bytes) : dummy_buf_.view();

        const BufferView pk_bufs[13] = {
            k_stage,
            safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
            safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
            safe_view(p.kv_hot_bf16), safe_view(p.page_table),
            k_proc, v_proc, part_mu, mu_k, k_i8, s_k,
        };
        // v0.17.0 Target 4 Proven 0-bit-exact Win: unlock `v16_bq64` hist NAX for WHT-Q4 at 8K..16K (-4.11 ms @ 16K!)
        // + 32-tok/TG page-aligned `v_hist_stage_v17` (8x fewer TGs, strict 0-bit-diff!)
        const bool use_v16_hist = v016_prefill_opt_ && use_v15_pf && (T >= 64u) && (p.pos0 <= 16384u) &&
                                  ((!staged_hist_v && (p.kv_dtype == KVDtype::BF16)) ||
                                   (v17_pf_en && (p.pos0 >= 8192u)));

        attn_abi::AttnPrefillParams ap_p0 = ap;
        if (use_v15_pf) ap_p0.flags |= 8192u;
        s.dispatch_threadgroups(pso_prefill_int8_prep_k_, Hk, ap.n_red_splits, 1,
                                128, 1, 1, pk_bufs, 13, &ap_p0, sizeof(ap_p0));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        attn_abi::AttnPrefillParams ap_p1 = ap;
        ap_p1.flags |= 32u;
        s.dispatch_threadgroups(pso_prefill_int8_prep_k_, Hk, ap.num_kt, 1,
                                128, 1, 1, pk_bufs, 13, &ap_p1, sizeof(ap_p1));

        if (use_v070_int8) {
            // v0.7.0/v0.9.0: `prep_q` (+ optional `v_hist_stage` for quantized KV!) runs concurrently with `prep_k pass 1`!
            attn_abi::AttnPrefillParams ap_pq = ap;
            ap_pq.flags |= 2048u;
            const BufferView pq_bufs[6] = {
                q_proc, safe_view(p.sink), part_mu, q_i8, s_q, sink_eff,
            };
            s.dispatch_threadgroups(pso_prefill_int8_prep_q_, num_qt, H, 1,
                                    128, 1, 1, pq_bufs, 6, &ap_pq, sizeof(ap_pq));
            if (staged_hist_v) {
                const BufferView vh_bufs[5] = {
                    safe_view(p.kv_cache_v), safe_view(p.kv_scales_v),
                    safe_view(p.kv_hot_bf16), safe_view(p.page_table), v_stage,
                };
                if (v17_pf_en) {
                    s.dispatch_threadgroups(pso_prefill_v_hist_stage_v17_, ceil_div(p.pos0, 32u), Hk, 1,
                                            128, 1, 1, vh_bufs, 5, &ap, sizeof(ap));
                } else {
                    s.dispatch_threadgroups(pso_prefill_v_hist_stage_, ceil_div(p.pos0, 4u), Hk, 1,
                                            128, 1, 1, vh_bufs, 5, &ap, sizeof(ap));
                }
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            if (use_v070_int8_2stg) {
                const BufferView h_bufs[11] = {
                    q_i8, s_q, k_i8, s_k, sink_eff, v_stage,
                    safe_view(p.kv_cache_v), safe_view(p.page_table), v_proc,
                    hist_ml, hist_acc,
                };
                if (use_v16_hist) {
                    s.dispatch_threadgroups(pso_prefill_int8_nax_hist_v16_bq64_, ceil_div(T, 64u), Hk, 1,
                                            384, 1, 1, h_bufs, 11, &ap, sizeof(ap));
                } else {
                    const MetalPipeline& pl_hist = use_v15_pf
                        ? pso_prefill_int8_nax_hist_v15_
                        : (v011_prefill_opt_ ? pso_prefill_int8_nax_hist_pv128_ : pso_prefill_int8_nax_hist_);
                    s.dispatch_threadgroups(pl_hist, num_qt, Hk, 1, 192, 1, 1, h_bufs, 11, &ap, sizeof(ap));
                }
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                const BufferView l_bufs[15] = {
                    q_i8, s_q, k_i8, s_k, sink_eff, r_proc,
                    safe_view(p.rel_proj_t), safe_view(p.gate), v_stage,
                    safe_view(p.kv_cache_v), safe_view(p.page_table), v_proc,
                    hist_ml, hist_acc, safe_view(p.out_gated),
                };
                const MetalPipeline& pl_loc = use_v15_pf
                    ? pso_prefill_int8_nax_local_v15_ : pso_prefill_int8_nax_local_;
                s.dispatch_threadgroups(pl_loc, num_qt, Hk, 1, 192, 1, 1, l_bufs, 15, &ap, sizeof(ap));
            } else {
                const BufferView v2_bufs[13] = {
                    q_i8, s_q, k_i8, s_k, sink_eff, r_proc,
                    safe_view(p.rel_proj_t), safe_view(p.gate), v_stage,
                    safe_view(p.kv_cache_v), safe_view(p.page_table), v_proc,
                    safe_view(p.out_gated),
                };
                const MetalPipeline& pl_v2 = use_v15_pf
                    ? pso_prefill_int8_nax_s6_v2_v15_
                    : (v011_prefill_opt_ ? pso_prefill_int8_nax_s6_v2_pv128_ : pso_prefill_int8_nax_s6_v2_);
                s.dispatch_threadgroups(pl_v2, num_qt, Hk, 1, 192, 1, 1, v2_bufs, 13, &ap, sizeof(ap));
            }
        } else {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            const BufferView pq_bufs[6] = {
                q_proc, safe_view(p.sink), mu_k, q_i8, s_q, sink_eff,
            };
            s.dispatch_threadgroups(pso_prefill_int8_prep_q_, num_qt, H, 1,
                                    128, 1, 1, pq_bufs, 6, &ap, sizeof(ap));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            if (direct_kv_ok) {
                const BufferView att_dir[14] = {
                    q_i8, s_q, k_i8, s_k, sink_eff, r_proc,
                    safe_view(p.rel_proj_t), rel_buf, safe_view(p.gate), v_stage,
                    safe_view(p.kv_cache_v), safe_view(p.page_table),
                    v_proc, safe_view(p.out_gated),
                };
                if (kForceInt8S12) {
                    s.dispatch_threadgroups(pso_prefill_int8_nax_direct_, ceil_div(T, 64u), Hk, 1,
                                            384, 1, 1, att_dir, 14, &ap, sizeof(ap));
                } else {
                    s.dispatch_threadgroups(pso_prefill_int8_nax_s6_direct_, num_qt, Hk, 1,
                                            192, 1, 1, att_dir, 14, &ap, sizeof(ap));
                }
            } else {
                const BufferView att_bufs[19] = {
                    q_i8, s_q, k_i8, s_k, sink_eff, r_proc,
                    safe_view(p.rel_proj_t), rel_buf, safe_view(p.gate), v_stage,
                    safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                    safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
                    safe_view(p.kv_hot_bf16), safe_view(p.page_table),
                    k_proc, v_proc, safe_view(p.out_gated),
                };
                s.dispatch_threadgroups(pso_prefill_int8_nax_, ceil_div(T, 64u), Hk, 1,
                                        384, 1, 1, att_bufs, 19, &ap, sizeof(ap));
            }
        }
        if (!fuse_kv_in_pro && !overlap_kv_write) s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (use_v070_swa_fp16) {
        const BufferView swa_bufs[8] = {
            q_proc, r_proc, safe_view(p.rel_proj_t), safe_view(p.sink), safe_view(p.gate),
            k_proc, v_proc, safe_view(p.out_gated),
        };
        s.dispatch_threadgroups(pso_prefill_swa_fp16_s6_, num_qt, Hk, 1, 192, 1, 1, swa_bufs, 8, &ap, sizeof(ap));
        if (!fuse_kv_in_pro && !overlap_kv_write) s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (use_v070_swa_bf16) {
        const BufferView swa_bufs[8] = {
            q_proc, r_proc, safe_view(p.rel_proj_t), safe_view(p.sink), safe_view(p.gate),
            k_proc, v_proc, safe_view(p.out_gated),
        };
        const bool use_v17_dir = v17_pf_en;
        const bool use_v17_swa = use_v17_dir && !v018_prefill_opt_;
        const MetalPipeline& pl = use_v013_full_f32
                                      ? (v014_prefill_opt_ ? pso_prefill_full_v14_f32_ : pso_prefill_full_f32_s6_v13_)
                                      : (use_v070_full_fp16
                                             ? (use_v17_dir ? pso_prefill_full_v17_shuf_
                                                            : (v014_prefill_opt_ ? pso_prefill_full_v14_shuf_
                                                                                 : (v011_prefill_opt_ ? pso_prefill_full_fp16_s6_v11_ : pso_prefill_full_fp16_s6_)))
                                             : ((v070_swa_mode_ == 0)
                                                    ? (use_v17_swa ? pso_prefill_swa_v17_str32_
                                                                   : (v014_prefill_opt_ ? pso_prefill_swa_v14_str32_
                                                                                        : (v011_prefill_opt_ ? pso_prefill_swa_fp16_f32_s6_v11_ : pso_prefill_swa_fp16_f32_s6_)))
                                                    : pso_prefill_swa_bf16_s6_));
        s.dispatch_threadgroups(pl, num_qt, Hk, 1, 192, 1, 1, swa_bufs, 8, &ap, sizeof(ap));
        if (!fuse_kv_in_pro && !overlap_kv_write) s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else {
        BufferView split_ml  = (n_pf_splits > 1u) ? slice_ws(ws_off, sp_ml_bytes)  : dummy_buf_.view();
        BufferView split_acc = (n_pf_splits > 1u) ? slice_ws(ws_off, sp_acc_bytes) : dummy_buf_.view();
        static const bool kForceSwaBq32 = (std::getenv("DYNAMO_SWA_BQ32") != nullptr);
        const bool use_bq64 = (is_full || !kForceSwaBq32 || kForceBq64) && (n_pf_splits == 1u) && (T >= 64u);
        if (direct_kv_ok && n_pf_splits == 1u) {
            const BufferView att_dir[14] = {
                q_proc, r_proc, safe_view(p.rel_proj_t), rel_buf,
                safe_view(p.sink), safe_view(p.gate), k_stage, v_stage,
                safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                safe_view(p.page_table), k_proc, v_proc, safe_view(p.out_gated),
            };
            if (kForceS12Direct && use_bq64) {
                s.dispatch_threadgroups(pso_prefill_nax_s12_direct_, ceil_div(T, 64u), Hk, 1,
                                        384, 1, 1, att_dir, 14, &ap, sizeof(ap));
            } else {
                s.dispatch_threadgroups(pso_prefill_nax_s6_direct_, num_qt, Hk, 1,
                                        192, 1, 1, att_dir, 14, &ap, sizeof(ap));
            }
        } else {
            const BufferView att_bufs[19] = {
                q_proc, r_proc, safe_view(p.rel_proj_t), rel_buf,
                safe_view(p.sink), safe_view(p.gate), k_stage, v_stage,
                safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
                safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
                safe_view(p.kv_hot_bf16), safe_view(p.page_table),
                k_proc, v_proc, safe_view(p.out_gated), split_ml, split_acc,
            };
            if (use_bq64) {
                s.dispatch_threadgroups(pso_prefill_nax_s12_, ceil_div(T, 64u), Hk, 1,
                                        384, 1, 1, att_bufs, 19, &ap, sizeof(ap));
            } else {
                s.dispatch_threadgroups(pso_prefill_nax_s6_, num_qt, Hk, n_pf_splits,
                                        192, 1, 1, att_bufs, 19, &ap, sizeof(ap));
            }
        }
        if (n_pf_splits > 1u || (!fuse_kv_in_pro && !overlap_kv_write)) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        if (n_pf_splits > 1u) {
            const BufferView cb_bufs[5] = {
                split_ml, split_acc, safe_view(p.sink), safe_view(p.gate), safe_view(p.out_gated),
            };
            s.dispatch_threadgroups(pso_prefill_splitk_comb_, H, T, 1,
                                    32, 1, 1, cb_bufs, 5, &ap, sizeof(ap));
            if (!fuse_kv_in_pro && !overlap_kv_write) s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }

    // Step 4: Deferred KV Cache + Conv Ring + Hot Slab Write (skipped when fused in prologue at pos0 == 0!)
    if (!fuse_kv_in_pro) {
        const bool is_ring = !is_full;
        const uint32_t kv_start = (is_ring && T > ap.ring_cap) ? (T - ap.ring_cap) : 0u;
        const uint32_t ring_start = (T > ap.conv_rr) ? (T - ap.conv_rr) : 0u;
        const bool hot_needs_head = p.kv_hot_bf16.valid() && (p.kv_dtype != KVDtype::BF16) && (p.pos0 < 4u);
        const uint32_t t_base = hot_needs_head ? 0u : std::min(kv_start, ring_start);
        const uint32_t n_write = T - t_base;
        attn_abi::AttnPrefillParams ap_kvw = ap;
        if (use_v070_swa_fp16) {
            ap_kvw.flags |= 2048u;
            ap_kvw.n_kv_stage = swa_n_tail;
        } else if (use_v070_swa_bf16) {
            ap_kvw.flags |= 4096u;
        }
        const BufferView w_bufs[12] = {
            use_v070_swa_fp16 ? k_tail : k_proc, use_v070_swa_fp16 ? v_tail : v_proc,
            safe_view(p.k_raw), safe_view(p.v_raw),
            safe_view(p.kv_cache_k), safe_view(p.kv_cache_v),
            safe_view(p.kv_scales_k), safe_view(p.kv_scales_v),
            safe_view(p.kv_hot_bf16), safe_view(p.page_table),
            safe_view(p.conv_ring_k), safe_view(p.conv_ring_v),
        };
        s.dispatch_threadgroups(pso_prefill_kv_write_, ceil_div(n_write, 4u), Hk, 1,
                                128, 1, 1, w_bufs, 12, &ap_kvw, sizeof(ap_kvw));
    }
}

bool AttnDispatcher::supports_batch_attn_prefill(const BatchAttnPrefillDispatch& p) const noexcept {
    return p.streams != nullptr && p.num_streams > 0u && p.rel_on_the_fly && (p.ring_capacity >= 16u);
}

void AttnDispatcher::encode_attn_prefill_nax_batch(MetalCommandStream& s, const BatchAttnPrefillDispatch& p) {
    if (!p.streams || p.num_streams == 0u) return;

    const uint32_t H     = kNumQHeads;     // 24
    const uint32_t Hk    = kNumKVHeads;    // 8
    const uint32_t Dh    = kHeadDim;       // 128
    const uint32_t d_rel = kDRel;          // 16
    const uint32_t E_rel = kRelExtent;     // 1024
    const bool     is_full = p.is_full_visit;
    const uint32_t window  = is_full ? 0u : kSlidingWindow;

    uint32_t total_rows = 0u;
    for (uint32_t b = 0u; b < p.num_streams; ++b) {
        if (p.streams[b].num_tokens > 0u) {
            total_rows = std::max(total_rows, p.streams[b].row_off + p.streams[b].num_tokens);
        }
    }
    if (total_rows == 0u) return;

    const bool interleaved_pq = (total_rows > 1u) && p.r_raw.buffer == p.q_raw.buffer &&
                                (p.r_raw.offset > p.q_raw.offset) &&
                                ((p.r_raw.offset - p.q_raw.offset) == uint64_t(H * Dh) * sizeof(uint16_t));
    const uint32_t nq_stride = interleaved_pq
        ? std::max(H * Dh, uint32_t(p.q_raw.size / (uint64_t(total_rows) * sizeof(uint16_t))))
        : (H * Dh);
    const bool interleaved_kv = (total_rows > 1u) && interleaved_pq && p.k_raw.buffer == p.q_raw.buffer &&
                                p.k_raw.offset > p.q_raw.offset;
    const uint32_t pkv_stride  = interleaved_kv ? nq_stride : (Hk * Dh);
    const uint32_t r_stride    = interleaved_pq ? nq_stride : (H * d_rel);
    const uint32_t sink_stride = interleaved_pq ? nq_stride : H;

    auto run_single_stream = [&](uint32_t b) {
        const BatchPrefillStreamInput& st = p.streams[b];
        if (st.num_tokens == 0u) return;
        const uint64_t roff = st.row_off;
        const uint64_t rcnt = st.num_tokens;
        AttnPrefillNaxDispatch ap{};
        ap.q_raw          = p.q_raw.slice(roff * nq_stride * sizeof(uint16_t), rcnt * nq_stride * sizeof(uint16_t));
        ap.r_raw          = p.r_raw.slice(roff * r_stride * sizeof(uint16_t), rcnt * r_stride * sizeof(uint16_t));
        ap.gate           = p.gate.slice(roff * nq_stride * sizeof(uint16_t), rcnt * nq_stride * sizeof(uint16_t));
        ap.sink           = p.sink.slice(roff * sink_stride * sizeof(uint16_t), rcnt * sink_stride * sizeof(uint16_t));
        ap.k_raw          = p.k_raw.slice(roff * pkv_stride * sizeof(uint16_t), rcnt * pkv_stride * sizeof(uint16_t));
        ap.v_raw          = p.v_raw.slice(roff * pkv_stride * sizeof(uint16_t), rcnt * pkv_stride * sizeof(uint16_t));
        ap.k_taps         = p.k_taps.valid()
                                ? p.k_taps.slice(roff * Hk * 4ull * sizeof(uint16_t), rcnt * Hk * 4ull * sizeof(uint16_t))
                                : BufferView{};
        ap.v_taps         = p.v_taps.valid()
                                ? p.v_taps.slice(roff * Hk * 4ull * sizeof(uint16_t), rcnt * Hk * 4ull * sizeof(uint16_t))
                                : BufferView{};
        ap.q_l2_scale     = p.q_l2_scale;
        ap.rel_l2_scale   = p.rel_l2_scale;
        ap.rel_proj_t     = p.rel_proj_t;
        ap.k_sconv_w      = p.k_sconv_w;
        ap.v_sconv_w      = p.v_sconv_w;
        ap.conv_ring_k    = st.conv_ring_k;
        ap.conv_ring_v    = st.conv_ring_v;
        ap.kv_cache_k     = st.kv_cache_k;
        ap.kv_cache_v     = st.kv_cache_v;
        ap.kv_scales_k    = st.kv_scales_k;
        ap.kv_scales_v    = st.kv_scales_v;
        ap.kv_hot_bf16    = st.kv_hot_bf16;
        ap.page_table     = st.page_table;
        ap.out_gated      = p.out_gated.slice(roff * H * Dh * sizeof(uint16_t), rcnt * H * Dh * sizeof(uint16_t));
        ap.scratch        = BufferView{};
        ap.visit_idx      = p.visit_idx;
        ap.pos0           = st.pos0;
        ap.num_tokens     = st.num_tokens;
        ap.ring_capacity  = p.ring_capacity;
        ap.page_tokens    = p.page_tokens;
        ap.kv_dtype       = p.kv_dtype;
        ap.is_full_visit  = is_full;
        ap.int8_qk        = p.int8_qk;
        ap.rel_on_the_fly = p.rel_on_the_fly;
        encode_attn_prefill_nax(s, ap);
    };

    static const uint32_t kAutoInt8MinKv = []() -> uint32_t {
        const char* e = std::getenv("DYNAMO_AUTO_INT8_QK_MIN_KV");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 4096u;
    }();
    static const bool kForceSwaStage     = (std::getenv("DYNAMO_FORCE_SWA_STAGE") != nullptr);
    static const bool kDisableDirectAttn = (std::getenv("DYNAMO_DISABLE_DIRECT_ATTN") != nullptr);

    const bool packed_global_ok = v012_packed_prefill_opt_ && v070_prefill_opt_ && v060_opt_ &&
                                  (v070_swa_mode_ == 0) && !kForceSwaStage && !kDisableDirectAttn &&
                                  p.rel_on_the_fly && (p.ring_capacity >= 16u) &&
                                  (p.kv_dtype == KVDtype::BF16 || v090_attn_opt_) &&
                                  batch_pf_meta_buf_.host_ptr != nullptr;

    const bool use_v13_packed = v013_prefill_attn_opt_ && (E_rel >= 48u);
    const uint32_t bq_b       = 32u;
    const uint32_t kv_align_b = 32u;

    std::vector<uint32_t> packed_idx;
    std::vector<uint32_t> fallback_idx;
    packed_idx.reserve(p.num_streams);
    fallback_idx.reserve(p.num_streams);

    uint32_t tot_qt_accum = 0u;
    for (uint32_t b = 0u; b < p.num_streams; ++b) {
        const BatchPrefillStreamInput& st = p.streams[b];
        if (st.num_tokens == 0u) continue;
        const uint32_t lo_vis_b = (!is_full && window > 0u && st.pos0 + 1u > window)
                                      ? (st.pos0 + 1u - window) : 0u;
        const uint32_t total_keys_b = (st.pos0 + st.num_tokens) - lo_vis_b;
        const bool use_int8_b = p.int8_qk || (is_full && kAutoInt8MinKv > 0u && total_keys_b >= kAutoInt8MinKv && st.num_tokens >= 320u);
        const uint32_t qt_b = ceil_div(st.num_tokens, bq_b);
        const bool full_stream_ok = use_v13_packed
                                        ? ((st.pos0 == 0u) ? (st.num_tokens <= 3072u) : (total_keys_b < 4096u))
                                        : (st.pos0 == 0u && st.num_tokens <= 3072u);
        const bool stream_ok = packed_global_ok && !use_int8_b &&
                               (!is_full || full_stream_ok) &&
                               (packed_idx.size() < 64u) &&
                               (tot_qt_accum + qt_b <= kBatchPfMetaMaxQTile);
        if (stream_ok) {
            packed_idx.push_back(b);
            tot_qt_accum += qt_b;
        } else {
            fallback_idx.push_back(b);
        }
    }

    if (packed_idx.size() < 2u) {
        for (uint32_t b = 0u; b < p.num_streams; ++b) {
            run_single_stream(b);
        }
        return;
    }

    const uint32_t B_p = static_cast<uint32_t>(packed_idx.size());
    const uint32_t meta_slot = (batch_pf_meta_cursor_++) & uint32_t(kBatchPfMetaSlots - 1ull);
    const uint64_t slot_off  = uint64_t(meta_slot) * kBatchPfMetaSlotBytes;
    auto* descs_ptr = reinterpret_cast<attn_abi::BatchPrefillStreamDesc*>(
        static_cast<uint8_t*>(batch_pf_meta_buf_.host_ptr) + slot_off);
    auto* qmap_ptr = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(batch_pf_meta_buf_.host_ptr) + slot_off + kBatchPfMetaDescBytes);

    struct QTileEntry {
        uint32_t pi;
        uint32_t qb;
        uint32_t work_keys;
        uint32_t end_row;
    };
    std::vector<QTileEntry> qtiles;
    qtiles.reserve(tot_qt_accum);

    uint32_t tot_tpad         = 0u;
    uint32_t tot_kv_stage     = 0u;
    uint32_t max_pro_rows     = 0u;
    uint32_t max_write_blocks = 0u;
    bool     any_pos0_gt_0    = false;
    bool     any_deferred_kv  = false;

    for (uint32_t pi = 0u; pi < B_p; ++pi) {
        const BatchPrefillStreamInput& st = p.streams[packed_idx[pi]];
        const uint32_t T_b        = st.num_tokens;
        const uint32_t qt_b       = ceil_div(T_b, bq_b);
        const uint32_t t_pad_b    = ceil_div(T_b, 32u) * 32u;
        const uint32_t lo_vis_b   = (!is_full && window > 0u && st.pos0 + 1u > window)
                                        ? (st.pos0 + 1u - window) : 0u;
        const uint32_t kbase_b    = lo_vis_b & ~31u;
        const uint32_t n_hist_b   = st.pos0 - kbase_b;
        const uint32_t n_kv_b     = ((n_hist_b + T_b) + (kv_align_b - 1u)) & ~(kv_align_b - 1u);
        const uint32_t kv_cur_pad = n_kv_b - n_hist_b;
        const bool     has_hot_b  = st.kv_hot_bf16.valid() && (p.kv_dtype != KVDtype::BF16);
        if (st.pos0 > 0u) any_pos0_gt_0 = true;
        const bool     fuse_kv_b  = (st.pos0 == 0u);

        attn_abi::BatchPrefillStreamDesc d{};
        d.conv_ring_k = safe_view(st.conv_ring_k).gpu_addr;
        d.conv_ring_v = safe_view(st.conv_ring_v).gpu_addr;
        d.kv_cache_k  = safe_view(st.kv_cache_k).gpu_addr;
        d.kv_cache_v  = safe_view(st.kv_cache_v).gpu_addr;
        d.kv_scales_k = safe_view(st.kv_scales_k).gpu_addr;
        d.kv_scales_v = safe_view(st.kv_scales_v).gpu_addr;
        d.kv_hot_bf16 = safe_view(st.kv_hot_bf16).gpu_addr;
        d.page_table  = safe_view(st.page_table).gpu_addr;
        d.pos0        = st.pos0;
        d.row_off     = st.row_off;
        d.num_tokens  = T_b;
        d.t_pad       = t_pad_b;
        d.q_off_tok   = tot_tpad;
        d.kv_off_tok  = tot_kv_stage;
        d.n_kv_stage  = n_kv_b;
        d.kbase       = kbase_b;
        d.lo_vis      = lo_vis_b;
        d.flags       = (fuse_kv_b ? 1u : 0u) | (has_hot_b ? 2u : 0u);
        descs_ptr[pi] = d;

        tot_tpad     += t_pad_b;
        tot_kv_stage += n_kv_b;
        max_pro_rows  = std::max(max_pro_rows, std::max(std::max(t_pad_b, n_hist_b), kv_cur_pad));

        if (!fuse_kv_b) {
            any_deferred_kv = true;
            const uint32_t kv_start   = (!is_full && T_b > p.ring_capacity) ? (T_b - p.ring_capacity) : 0u;
            const uint32_t ring_start = (T_b > kConvRingRows) ? (T_b - kConvRingRows) : 0u;
            const bool     hot_head   = has_hot_b && (st.pos0 < 4u);
            const uint32_t t_base     = hot_head ? 0u : std::min(kv_start, ring_start);
            max_write_blocks          = std::max(max_write_blocks, ceil_div(T_b - t_base, 4u));
        }

        for (uint32_t qb = 0u; qb < qt_b; ++qb) {
            const uint32_t end_row   = st.pos0 + std::min(T_b, (qb + 1u) * bq_b);
            const uint32_t work_keys = is_full ? end_row : std::min(window, end_row);
            qtiles.push_back(QTileEntry{pi, qb, work_keys, end_row});
        }
    }

    // Stream-grouped descending work buckets -> L2-shares K/V across adjacent Q-tiles of the same stream
    // while still launching heaviest causal buckets first across all packed streams!
    std::sort(qtiles.begin(), qtiles.end(), [](const QTileEntry& a, const QTileEntry& b) {
        const uint32_t ba = a.work_keys >> 8u;
        const uint32_t bb = b.work_keys >> 8u;
        if (ba != bb)                   return ba > bb;
        if (a.pi != b.pi)               return a.pi < b.pi;
        return a.qb > b.qb;
    });
    const uint32_t tot_qt = static_cast<uint32_t>(qtiles.size());
    for (uint32_t i = 0u; i < tot_qt; ++i) {
        qmap_ptr[i * 2u + 0u] = qtiles[i].pi;
        qmap_ptr[i * 2u + 1u] = qtiles[i].qb;
    }

    const BufferView descs_view = batch_pf_meta_buf_.view(slot_off, uint64_t(B_p) * sizeof(attn_abi::BatchPrefillStreamDesc));
    const BufferView qmap_view  = batch_pf_meta_buf_.view(slot_off + kBatchPfMetaDescBytes, uint64_t(tot_qt) * 8ull);

    const uint64_t q_bytes    = align_up(uint64_t(H)  * tot_tpad     * Dh    * sizeof(uint16_t));
    const uint64_t r_bytes    = align_up(uint64_t(H)  * tot_tpad     * d_rel * sizeof(uint16_t));
    const uint64_t kv_bytes   = align_up(uint64_t(Hk) * tot_kv_stage * Dh    * sizeof(uint16_t));
    const uint64_t need_bytes = q_bytes + r_bytes + kv_bytes * 2u;
    const bool     use_caller_ws = p.scratch.valid() && (p.scratch.size >= need_bytes);
    const uint64_t ws_base       = use_caller_ws ? 0ull : alloc_ws_base(s, need_bytes, next_ring_slot(s));
    auto slice_ws = [&](uint64_t& off, uint64_t bytes) -> BufferView {
        BufferView v = use_caller_ws ? p.scratch.slice(off, bytes) : scratch_slice(ws_base + off, bytes);
        off += bytes;
        return v;
    };
    uint64_t ws_off = 0ull;
    BufferView q_proc = slice_ws(ws_off, q_bytes);
    BufferView r_proc = slice_ws(ws_off, r_bytes);
    BufferView k_proc = slice_ws(ws_off, kv_bytes);
    BufferView v_proc = slice_ws(ws_off, kv_bytes);

    attn_abi::AttnPrefillParams ap{};
    ap.T           = tot_tpad;
    ap.H           = H;
    ap.Hk          = Hk;
    ap.Dh          = Dh;
    ap.d_rel       = d_rel;
    ap.E_rel       = E_rel;
    ap.window      = window;
    ap.ring_cap    = p.ring_capacity;
    ap.page_tokens = p.page_tokens;
    ap.conv_rr     = kConvRingRows;
    ap.pos0        = B_p;
    ap.flags       = (is_full ? 1u : 0u) |
                     4u |
                     (!is_full ? 8u : 0u) |
                     16u |
                     (interleaved_pq ? 128u : 0u);
    ap.kv_dtype    = static_cast<uint32_t>(p.kv_dtype);
    ap.n_kv_stage  = tot_kv_stage;
    ap.kbase       = 0u;
    ap.lo_vis      = 0u;
    ap.num_kt      = tot_qt;
    ap.tau_floor   = kLogScalingNFloor;
    ap.qk_clip     = kQkL2Clip;
    ap.rel_clip    = kRelL2Clip;
    ap.eps         = kRmsNormEps;
    ap.src_eps     = kSrcEps;
    ap.scale       = kAttnScale;
    ap.cscale      = is_full ? kConvScaleDyn : kConvScaleStatic;
    ap.tau_alpha   = kLogScalingAlpha;
    ap.nq_stride   = nq_stride;
    ap.pkv_stride  = pkv_stride;
    ap.n_red_splits = 1u;

    // Step 1: 1 Packed Prologue across ALL B_p streams (fuses pos0==0 kv_write & pos0>0 hist staging!)
    const bool v17_pk_en = v017_prefill_opt_ && v016_prefill_opt_ && v015_prefill_opt_ && v014_prefill_opt_;
    {
        const BufferView pro_bufs[15] = {
            safe_view(p.q_raw), safe_view(p.r_raw), safe_view(p.k_raw), safe_view(p.v_raw),
            safe_view(p.k_taps), safe_view(p.v_taps), safe_view(p.q_l2_scale), safe_view(p.rel_l2_scale),
            safe_view(p.k_sconv_w), safe_view(p.v_sconv_w),
            descs_view, q_proc, r_proc, k_proc, v_proc,
        };
        s.dispatch_threadgroups(pso_prefill_prologue_batch_v12_, H + Hk,
                                ceil_div(max_pro_rows, 8u), B_p, 256u, 1u, 1u, pro_bufs, 15u, &ap, sizeof(ap));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    // Step 2: 1 Packed FlashAttention across ALL B_p streams (descending causal Q-tile map!)
    {
        const BufferView att_bufs[10] = {
            q_proc, r_proc, safe_view(p.rel_proj_t), safe_view(p.sink), safe_view(p.gate),
            k_proc, v_proc, descs_view, qmap_view, safe_view(p.out_gated),
        };
        const bool use_v17_pk_dir = v17_pk_en;
        const bool use_v17_pk_swa = use_v17_pk_dir && !v018_prefill_opt_;
        const MetalPipeline& pl = (use_v13_packed && is_full && any_pos0_gt_0)
            ? (v014_prefill_opt_ ? pso_prefill_full_batch_v14_f32_ : pso_prefill_full_batch_v13_f32_)
            : (is_full ? (use_v17_pk_dir ? pso_prefill_full_batch_v17_shuf_
                                         : (v014_prefill_opt_ ? pso_prefill_full_batch_v14_shuf_ : pso_prefill_full_batch_v12_))
                       : (use_v17_pk_swa ? pso_prefill_swa_batch_v17_str32_
                                         : (v014_prefill_opt_ ? pso_prefill_swa_batch_v14_str32_ : pso_prefill_swa_batch_v12_)));
        s.dispatch_threadgroups(pl, tot_qt, Hk, 1u, 192u, 1u, 1u, att_bufs, 10u, &ap, sizeof(ap));
    }

    // Step 3: Overlapped Packed Deferred KV Write (ONLY when any stream has pos0 > 0; NO barrier vs Step 2!)
    if (any_deferred_kv && max_write_blocks > 0u) {
        const BufferView kvw_bufs[5] = {
            k_proc, v_proc, safe_view(p.k_raw), safe_view(p.v_raw), descs_view,
        };
        s.dispatch_threadgroups(pso_prefill_kv_write_batch_v12_, max_write_blocks, Hk, B_p,
                                128u, 1u, 1u, kvw_bufs, 5u, &ap, sizeof(ap));
    }

    // Run any ineligible streams (e.g., long Full INT8-QK > 3072) via single-stream fallback.
    if (!fallback_idx.empty()) {
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        for (uint32_t b : fallback_idx) {
            run_single_stream(b);
        }
    }
}

void AttnDispatcher::encode_route_par(MetalCommandStream& s, uint32_t slot, const attn_abi::RouterNormParams& rp_in,
                                      uint32_t rows, const BufferView& mlp_in, const BufferView& router_w,
                                      const BufferView& router_bias, const BufferView& ids, const BufferView& wts,
                                      const BufferView& union_table, const BufferView& indirect_grid, bool build_union) {
    attn_abi::RouterNormParams rp = rp_in;
    rp.T = rows;
    rp.flags = build_union ? 0u : 64u;
    const BufferView bufs[9] = {
        safe_view(mlp_in),
        safe_view(router_w),
        safe_view(router_bias),
        safe_view(ids),
        safe_view(wts),
        safe_view(union_table),
        safe_view(indirect_grid),
        route_logits_slot_view(slot),
        ctr_slot_view(slot, 1024, 64),
    };
    if (v014_loop_collapse_opt_ && rows >= 2u && rows <= 16u && ((rp.D & 7u) == 0u)) {
        s.dispatch_threadgroups(pso_route_par_v14_, ceil_div(kNumExperts, 8u), 1, 1, 256, 1, 1, bufs, 9, &rp, sizeof(rp));
        return;
    }
    s.dispatch_threadgroups(pso_route_par_, ceil_div(kNumExperts, 4u), 1, 1, 128, 1, 1, bufs, 9, &rp, sizeof(rp));
}

void AttnDispatcher::encode_wo_postnorm_route(MetalCommandStream& s, const WoPostNormRouteDispatch& p) {
    const uint32_t R = p.wo.num_rows;
    const uint32_t D = kHiddenSize; // 2304
    if (R == 0u) return;

    const uint32_t slot = next_ring_slot(s);
    const bool write_ring = (R <= 16u) || !p.open_verify;
    attn_abi::RouterNormParams rp{};
    rp.T                 = R;
    rp.D                 = D;
    rp.N_blocks          = p.num_blocks;
    rp.E                 = kNumExperts;           // 128
    rp.K_top             = kTopKExperts;          // 8
    rp.pos0              = p.pos0;
    rp.Rr                = kConvRingRows;         // 19
    rp.wo_quant          = qk_u32(p.wo.w_o.quant_kind);
    rp.ctrl_down_quant   = qk_u32(p.ctrl_down.quant_kind);
    rp.ctrl_gain_quant   = qk_u32(p.ctrl_gain.quant_kind);
    rp.ctrl_forget_quant = qk_u32(p.ctrl_forget.quant_kind);
    rp.wo_outer_denom    = p.wo.w_o.outer_denom;
    rp.grid_y_w13        = ceil_div(kW13Rows, 32u); // 72
    rp.grid_y_w2         = ceil_div(D, 16u);        // 144
    rp.eps               = kRmsNormEps;
    rp.src_eps           = kSrcEps;
    rp.cscale            = kConvScaleStatic;
    rp.route_scale       = kRouteScale;

    const bool loop_par = p.looped_pass && loop_par_ok(1u, R, &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget);
    const uint32_t wo_amax_flag = (p.wo.w_o.amax.valid() &&
                                   (p.wo.w_o.amax.size >= uint64_t(D) * sizeof(float))) ? 1024u : 0u;
    const bool has_tree_conv = tree_active_ && (R == tree_R_) && (R >= 2u);
    const uint32_t tree_conv_flag = has_tree_conv ? 2048u : 0u;
    if (has_tree_conv) {
        for (uint32_t i = 0; i < 4u; ++i) rp.tree_parent[i] = tree_parent_pk_[i];
    }

    // Macro-Fused 512-thread (`16`-warp, 100% SG occupancy!) Decode / Verify `wo_route` (`R = 1..16`, `!fuse_gate`):
    // - Base (`!looped_pass`): 1 SINGLE LAUNCH (`ink_wo_route_base_{m1,m4,m8}`)!
    // - Loop (`looped_pass`): 1 SINGLE LAUNCH (`ink_wo_loop_all_m1`) or 2-LAUNCH (`ink_wo_loop_down` + `ink_loop_gf_norm_route`)!
    static const bool kWoLegacy  = (std::getenv("DYNAMO_WO_LEGACY") != nullptr);
    static const int  kWoBaseMode = []() -> int {
        const char* e = std::getenv("DYNAMO_WO_BASE_MODE");
        if (e) return std::atoi(e);
        if (std::getenv("DYNAMO_WO_BASE_1L") != nullptr) return 2;
        return 0; // default mode=0: barrier-free 128-thr `wo_postnorm_m1` + 32x256 `mlp_norm_route_m1`
    }();
    static const int  kWoLoopMode = []() -> int {
        const char* e = std::getenv("DYNAMO_WO_LOOP_MODE");
        if (e) return std::atoi(e);
        return 1; // default mode=1: barrier-free `wo_postnorm_m1` + `loop_prep_down_fused` + 72-TG `loop_gf_par` + 32x256 `norm_route_from_y_m1`
    }();

    // Exact / Small Multi-Row (`R = 2..16`) Verify Fast Path (`p.wo.exact_rows || R < 8u`):
    // - Base (`!looped_pass`): 2 launches (`wo_postnorm_m4/m8` + `mlp_norm_route_m1`, saving -24 dispatches!)
    // - Looped (`looped_pass`): 4 launches (`wo_postnorm_m4/m8` + `loop_prep_down_fused` + `loop_gf_par` + `norm_route_from_y_m1`, saving -48 dispatches!)
    if (!kWoLegacy && R >= 2u && R <= 16u && (p.wo.exact_rows || R < 8u) &&
        supports_fast_gemv_quant(rp.wo_quant) && (!p.looped_pass || loop_par)) {
        const bool is_nv = (rp.wo_quant == 1u || rp.wo_quant == 6u);
        const bool v16_lc = v016_loop_collapse_opt_ && v015_loop_collapse_opt_ && v014_loop_collapse_opt_;
        const bool use_wo_v15_nv = v015_loop_collapse_opt_ && v014_loop_collapse_opt_ && is_nv &&
                                   (!p.wo.fuse_gate) && ((D & 7u) == 0u) && (R >= 3u);
        const bool use_wo_v14 = v014_loop_collapse_opt_ && (!is_nv) && (!p.wo.fuse_gate) && ((D & 7u) == 0u);
        const bool use_wo_v12 = v012_r8_loop_opt_ && (!p.wo.fuse_gate);
        rp.n_wo_tgs = use_wo_v15_nv
            ? ceil_div(D, 16u)
            : (use_wo_v14
                ? ((R <= 4u) ? ceil_div(D, 16u) : ceil_div(D, 8u))
                : (is_nv ? ceil_div(D, 16u) : ((use_wo_v12 && R > 4u) ? ceil_div(D, 4u) : ceil_div(D, 8u))));
        const bool want_union = p.out_union_table.valid() || p.out_indirect_grid.valid();
        rp.flags = (p.wo.fuse_gate ? 1u : 0u) |
                   (p.is_block_first ? 2u : 0u) |
                   (p.looped_pass ? 4u : 0u) |
                   (write_ring ? 16u : 0u) |
                   (p.wo.out_proj.valid() ? 32u : 0u) |
                   wo_amax_flag |
                   tree_conv_flag |
                   (v080_r8_loop_opt_ ? 0u : 8192u);
        const uint32_t w_slot = (rp.wo_quant == 0u) ? 0u : ((rp.wo_quant == 3u) ? 1u : ((rp.wo_quant == 4u) ? 2u : 3u));
        const BufferView wbufs[9] = {
            safe_view(p.wo.attn_out), safe_view(p.wo.gate),
            safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), safe_view(p.wo.w_o.amax),
            safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
            safe_view(p.wo.out_proj), safe_view(p.out_attn_conv),
        };
        if (use_wo_v15_nv) {
            const MetalPipeline& wo_v15_pso = (R <= 4u) ? pso_wo_postnorm_v15_nvfp4_w4_m4_ : pso_wo_postnorm_v15_nvfp4_w4_m8_;
            s.dispatch_threadgroups(wo_v15_pso, rp.n_wo_tgs, 1, 1, 128u, 1, 1, wbufs, 9, &rp, sizeof(rp));
        } else if (use_wo_v14) {
            const MetalPipeline& wo_v14_pso = (R <= 4u) ? pso_wo_postnorm_v14_m4_[w_slot] : pso_wo_postnorm_v14_m8_[w_slot];
            s.dispatch_threadgroups(wo_v14_pso, rp.n_wo_tgs, 1, 1, 256, 1, 1, wbufs, 9, &rp, sizeof(rp));
        } else {
            const MetalPipeline& wo_pso = (R <= 4u)
                ? (use_wo_v12 ? pso_wo_postnorm_m4_nogate_[w_slot] : pso_wo_postnorm_m4_[w_slot])
                : (use_wo_v12 ? pso_wo_postnorm_m8_nogate_[w_slot] : pso_wo_postnorm_m8_[w_slot]);
            s.dispatch_threadgroups(wo_pso, rp.n_wo_tgs, 1, 1, 128, 1, 1, wbufs, 9, &rp, sizeof(rp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        attn_abi::RouterNormParams rp1 = rp;
        if (!want_union) rp1.flags |= 64u;
        if (!p.looped_pass) {
            if (v090_r4_loop_opt_ && (v014_loop_collapse_opt_ ? (R >= 2u) : (R >= 3u))) {
                const BufferView abufs[6] = {
                    safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv),
                    safe_view(p.mlp_query), safe_view(p.mlp_norm_w), safe_view(p.out_mlp_in),
                };
                s.dispatch_threadgroups(pso_mlp_attnres_norm_par_, R, 1, 1, 256, 1, 1, abufs, 6, &rp1, sizeof(rp1));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                encode_route_par(s, slot, rp1, R, p.out_mlp_in, p.router_w, p.router_bias,
                                 p.out_expert_ids, p.out_expert_wts, p.out_union_table, p.out_indirect_grid, want_union);
                return;
            }
            const BufferView rbufs[14] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv),
                safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
                safe_view(p.router_w), safe_view(p.router_bias),
                safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
                safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
                route_logits_slot_view(slot), ctr_slot_view(slot, 1024, 64),
            };
            s.dispatch_threadgroups(pso_mlp_norm_route_m1_, 32u, 1, 1, 256, 1, 1, rbufs, 14, &rp1, sizeof(rp1));
            return;
        }

        const uint64_t dest_bytes = align_up(uint64_t(R) * D * sizeof(float));
        const uint64_t h_bytes    = align_up(uint64_t(R) * 64u * sizeof(uint16_t));
        uint64_t off = alloc_ws_base(s, dest_bytes + h_bytes + loop_par_need(1u, R), slot);
        BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
        BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;

        attn_abi::AttnResParams lp{};
        lp.T        = R;
        lp.D        = D;
        lp.N_blocks = p.num_blocks;
        lp.Q        = 1u;
        lp.S        = 1u;
        lp.Sd       = 1u;
        lp.G        = 64u;
        lp.flags    = 1u | (p.is_block_first ? 4u : 0u);
        lp.q_down   = rp.ctrl_down_quant;
        lp.eps      = kRmsNormEps;
        lp.src_eps  = kSrcEps;

        const BufferView fbufs[14] = {
            safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv), safe_view(p.mlp_query),
            safe_view(p.msg_mlp),
            safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
            safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
            safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
            dest_f32, h_buf, dummy_buf_.view(),
        };
        const bool v16_pd_wo = v16_lc && ((D & 7u) == 0u) && (lp.G == 64u) &&
                               (lp.q_down == 3u || lp.q_down == 4u);
        if (v16_pd_wo) {
            s.dispatch_threadgroups((lp.q_down == 3u) ? pso_loop_prep_down_v16_p12_r2_ : pso_loop_prep_down_v16_fp8_r2_,
                                    4u, 1u, R, 256u, 1, 1, fbufs, 14, &lp, sizeof(lp));
        } else {
            const bool v14_pd_bf_wo = v014_loop_collapse_opt_ && (lp.q_down == 0u) && ((D & 7u) == 0u) &&
                                      ((p.ctrl_down.data.offset & 15ull) == 0ull);
            const uint32_t down_tgs = v14_pd_bf_wo ? 8u : ((v080_r8_loop_opt_ && R >= 3u) ? 8u : 16u);
            s.dispatch_threadgroups(v14_pd_bf_wo ? pso_loop_prep_down_v14_bf16_ : pso_loop_prep_down_fused_,
                                    down_tgs, 1, R, 256, 1, 1, fbufs, 14, &lp, sizeof(lp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };
        BufferView y_view{}, ss_view{};
        encode_loop_gf_only(s, off, slot, 1u, 1u, R, dest_f32, p.msg_mlp, h_buf,
                            &p.ctrl_gain, &p.ctrl_forget, nw1, ox1,
                            /*skip_norm_tail=*/true, &y_view, &ss_view);
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView nrbufs[12] = {
            y_view, ss_view, safe_view(p.mlp_norm_w),
            safe_view(p.router_w), safe_view(p.router_bias),
            safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
            safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
            route_logits_slot_view(slot), ctr_slot_view(slot, 1024, 64),
        };
        const bool use_nr_v14 = v014_loop_collapse_opt_ && ((D & 7u) == 0u);
        const bool use_nr_mr = v012_r8_loop_opt_ && v080_r8_loop_opt_ && ((D & 7u) == 0u);
        if (use_nr_v14) {
            s.dispatch_threadgroups(pso_norm_route_from_y_v14_mr_,
                                    ceil_div(rp1.E, 8u), 1, 1, 256, 1, 1, nrbufs, 12, &rp1, sizeof(rp1));
        } else if (use_nr_mr) {
            s.dispatch_threadgroups(pso_norm_route_from_y_mr_,
                                    ceil_div(rp1.E, 8u), 1, 1, 256, 1, 1, nrbufs, 12, &rp1, sizeof(rp1));
        } else {
            s.dispatch_threadgroups(pso_norm_route_from_y_m1_,
                                    32u, 1, 1, v080_r8_loop_opt_ ? 128 : 256, 1, 1, nrbufs, 12, &rp1, sizeof(rp1));
        }
        return;
    }

    if (!kWoLegacy && R == 1u && !p.wo.fuse_gate && supports_fast_gemv_quant(rp.wo_quant) && (!p.looped_pass || loop_par)) {
        const bool is_nv = (rp.wo_quant == 1u || rp.wo_quant == 6u);
        const uint32_t n_wo_128 = is_nv ? ceil_div(D, 16u) : ceil_div(D, 8u);
        const uint32_t n_wo_256 = is_nv ? ceil_div(D, 32u) : ceil_div(D, 16u);
        const bool want_union = p.out_union_table.valid() || p.out_indirect_grid.valid();
        rp.flags = (p.is_block_first ? 2u : 0u) |
                   (p.looped_pass ? 4u : 0u) |
                   (write_ring ? 16u : 0u) |
                   (p.wo.out_proj.valid() ? 32u : 0u) |
                   (want_union ? 0u : 64u) |
                   wo_amax_flag;
        const uint32_t w_slot = (rp.wo_quant == 0u) ? 0u : ((rp.wo_quant == 3u) ? 1u : ((rp.wo_quant == 4u) ? 2u : 3u));

        if (!p.looped_pass) {
            if (kWoBaseMode == 0) {
                rp.n_wo_tgs = n_wo_128;
                const BufferView wbufs[9] = {
                    safe_view(p.wo.attn_out), safe_view(p.wo.gate),
                    safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), safe_view(p.wo.w_o.amax),
                    safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                    safe_view(p.wo.out_proj), safe_view(p.out_attn_conv),
                };
                s.dispatch_threadgroups(pso_wo_postnorm_m1_[w_slot], rp.n_wo_tgs, 1, 1, 128, 1, 1, wbufs, 9, &rp, sizeof(rp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView rbufs[14] = {
                    safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv),
                    safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
                    safe_view(p.router_w), safe_view(p.router_bias),
                    safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
                    safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
                    route_logits_slot_view(slot), ctr_slot_view(slot, 1024, 64),
                };
                s.dispatch_threadgroups(pso_mlp_norm_route_m1_, 32u, 1, 1, 256, 1, 1, rbufs, 14, &rp, sizeof(rp));
                return;
            }
            if (kWoBaseMode == 1) {
                rp.n_wo_tgs = n_wo_256;
                attn_abi::RouterNormParams rp_wo = rp;
                rp_wo.flags |= 512u;
                const BufferView bufs[20] = {
                    safe_view(p.wo.attn_out),
                    safe_view(p.wo.w_o.data),
                    safe_view(p.wo.w_o.scales),
                    safe_view(p.wo.w_o.amax),
                    safe_view(p.attn_sconv_w),
                    safe_view(p.attn_conv_ring),
                    safe_view(p.blocks),
                    safe_view(p.partial),
                    safe_view(p.mlp_query),
                    safe_view(p.mlp_norm_w),
                    safe_view(p.router_w),
                    safe_view(p.router_bias),
                    safe_view(p.wo.out_proj),
                    safe_view(p.out_attn_conv),
                    safe_view(p.out_mlp_in),
                    safe_view(p.out_expert_ids),
                    safe_view(p.out_expert_wts),
                    safe_view(p.out_union_table),
                    safe_view(p.out_indirect_grid),
                    ctr_slot_view(slot, 512, 64),
                };
                s.dispatch_threadgroups(pso_wo_route_base_m1_[w_slot], rp.n_wo_tgs, 1, 1, 256, 1, 1, bufs, 20, &rp_wo, sizeof(rp_wo));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                encode_route_par(s, slot, rp, 1u, p.out_mlp_in, p.router_w, p.router_bias, p.out_expert_ids,
                                 p.out_expert_wts, p.out_union_table, p.out_indirect_grid, want_union);
                return;
            }
            rp.n_wo_tgs = n_wo_256;
            const BufferView bufs[20] = {
                safe_view(p.wo.attn_out),
                safe_view(p.wo.w_o.data),
                safe_view(p.wo.w_o.scales),
                safe_view(p.wo.w_o.amax),
                safe_view(p.attn_sconv_w),
                safe_view(p.attn_conv_ring),
                safe_view(p.blocks),
                safe_view(p.partial),
                safe_view(p.mlp_query),
                safe_view(p.mlp_norm_w),
                safe_view(p.router_w),
                safe_view(p.router_bias),
                safe_view(p.wo.out_proj),
                safe_view(p.out_attn_conv),
                safe_view(p.out_mlp_in),
                safe_view(p.out_expert_ids),
                safe_view(p.out_expert_wts),
                safe_view(p.out_union_table),
                safe_view(p.out_indirect_grid),
                ctr_slot_view(slot, 512, 64),
            };
            s.dispatch_threadgroups(pso_wo_route_base_m1_[w_slot], rp.n_wo_tgs, 1, 1, 256, 1, 1, bufs, 20, &rp, sizeof(rp));
            return;
        }

        if (kWoLoopMode == 3) {
            // Mode 3: 1-Launch Loop `wo_route` (`256` threads/TG -> `72`/`144` TGs across all 40 cores + SLC prefetch, 24 dispatches!)
            rp.n_wo_tgs = n_wo_256;
            const uint64_t dest_bytes = align_up(uint64_t(D) * sizeof(float));
            const uint64_t ws_base    = alloc_ws_base(s, dest_bytes, slot);
            BufferView dest_ws        = scratch_slice(ws_base, dest_bytes);
            const BufferView bufs[28] = {
                safe_view(p.wo.attn_out),
                safe_view(p.wo.w_o.data),
                safe_view(p.wo.w_o.scales),
                safe_view(p.wo.w_o.amax),
                safe_view(p.attn_sconv_w),
                safe_view(p.attn_conv_ring),
                safe_view(p.blocks),
                safe_view(p.partial),
                safe_view(p.mlp_query),
                safe_view(p.msg_mlp),
                safe_view(p.ctrl_down.data),
                safe_view(p.ctrl_down.scales),
                safe_view(p.ctrl_gain.data),
                safe_view(p.ctrl_gain.scales),
                safe_view(p.ctrl_forget.data),
                safe_view(p.ctrl_forget.scales),
                safe_view(p.mlp_norm_w),
                safe_view(p.router_w),
                safe_view(p.router_bias),
                safe_view(p.wo.out_proj),
                safe_view(p.out_attn_conv),
                safe_view(p.out_mlp_in),
                safe_view(p.out_expert_ids),
                safe_view(p.out_expert_wts),
                safe_view(p.out_union_table),
                safe_view(p.out_indirect_grid),
                dest_ws,
                ctr_slot_view(slot, 3072, 64),
            };
            s.dispatch_threadgroups(pso_wo_loop_all_m1_[w_slot], rp.n_wo_tgs, 1, 1, 256, 1, 1, bufs, 28, &rp, sizeof(rp));
            return;
        }

        if (kWoLoopMode == 5) {
            // Mode 5 (2-launch = -48 barriers/step!): barrier-free `wo_postnorm_m1` + 32-core `ink_mlp_loop_norm_route_m1`!
            rp.n_wo_tgs = n_wo_128;
            const BufferView wbufs[9] = {
                safe_view(p.wo.attn_out), safe_view(p.wo.gate),
                safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), safe_view(p.wo.w_o.amax),
                safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                safe_view(p.wo.out_proj), safe_view(p.out_attn_conv),
            };
            s.dispatch_threadgroups(pso_wo_postnorm_m1_[w_slot], rp.n_wo_tgs, 1, 1, 128, 1, 1, wbufs, 9, &rp, sizeof(rp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView mbufs[21] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv),
                safe_view(p.mlp_query), safe_view(p.msg_mlp),
                safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
                safe_view(p.ctrl_gain.data), safe_view(p.ctrl_gain.scales),
                safe_view(p.ctrl_forget.data), safe_view(p.ctrl_forget.scales),
                safe_view(p.mlp_norm_w), safe_view(p.router_w), safe_view(p.router_bias),
                safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
                safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
                route_logits_slot_view(slot), ctr_slot_view(slot, 1024, 64),
            };
            s.dispatch_threadgroups(pso_mlp_loop_norm_route_m1_, 32u, 1, 1, 256, 1, 1, mbufs, 21, &rp, sizeof(rp));
            return;
        }

        if (kWoLoopMode == 6) {
            // Mode 6 (3-launch = -24 barriers/step!): barrier-free `wo_postnorm_m1` + 32-core `loop_prep_down_fused` + 32-core `ink_norm_route_from_h_m1`!
            rp.n_wo_tgs = n_wo_128;
            const BufferView wbufs[9] = {
                safe_view(p.wo.attn_out), safe_view(p.wo.gate),
                safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), safe_view(p.wo.w_o.amax),
                safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                safe_view(p.wo.out_proj), safe_view(p.out_attn_conv),
            };
            s.dispatch_threadgroups(pso_wo_postnorm_m1_[w_slot], rp.n_wo_tgs, 1, 1, 128, 1, 1, wbufs, 9, &rp, sizeof(rp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const uint64_t dest_bytes = align_up(uint64_t(D) * sizeof(float));
            const uint64_t h_bytes    = align_up(64u * sizeof(uint16_t));
            uint64_t off = alloc_ws_base(s, dest_bytes + h_bytes, slot);
            BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
            BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;
            attn_abi::AttnResParams lp{};
            lp.T = 1u; lp.D = D; lp.N_blocks = p.num_blocks; lp.Q = 1u; lp.S = 1u; lp.Sd = 1u; lp.G = 64u;
            lp.flags = 1u | (p.is_block_first ? 4u : 0u);
            lp.q_down = rp.ctrl_down_quant; lp.eps = kRmsNormEps; lp.src_eps = kSrcEps;
            const BufferView fbufs[14] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv), safe_view(p.mlp_query),
                safe_view(p.msg_mlp),
                safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
                safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
                safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
                dest_f32, h_buf, dummy_buf_.view(),
            };
            s.dispatch_threadgroups(pso_loop_prep_down_fused_, 32u, 1, 1, 256, 1, 1, fbufs, 14, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView hrbufs[17] = {
                dest_f32, safe_view(p.msg_mlp), h_buf,
                safe_view(p.ctrl_gain.data), safe_view(p.ctrl_gain.scales),
                safe_view(p.ctrl_forget.data), safe_view(p.ctrl_forget.scales),
                safe_view(p.mlp_norm_w), safe_view(p.router_w), safe_view(p.router_bias),
                safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
                safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
                route_logits_slot_view(slot), ctr_slot_view(slot, 1024, 64),
            };
            s.dispatch_threadgroups(pso_norm_route_from_h_m1_, 32u, 1, 1, 256, 1, 1, hrbufs, 17, &rp, sizeof(rp));
            return;
        }

        if (kWoLoopMode == 1 || kWoLoopMode == 2 || kWoLoopMode == 4) {
            rp.n_wo_tgs = n_wo_128;
            const BufferView wbufs[9] = {
                safe_view(p.wo.attn_out), safe_view(p.wo.gate),
                safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), safe_view(p.wo.w_o.amax),
                safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                safe_view(p.wo.out_proj), safe_view(p.out_attn_conv),
            };
            s.dispatch_threadgroups(pso_wo_postnorm_m1_[w_slot], rp.n_wo_tgs, 1, 1, 128, 1, 1, wbufs, 9, &rp, sizeof(rp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const uint64_t dest_bytes = align_up(uint64_t(D) * sizeof(float));
            const uint64_t h_bytes    = align_up(64u * sizeof(uint16_t));
            const uint64_t y_bytes    = align_up(uint64_t(D) * sizeof(float));
            const uint64_t ss_bytes   = align_up(72u * sizeof(float));
            uint64_t off = alloc_ws_base(s, dest_bytes + h_bytes + y_bytes + ss_bytes + loop_par_need(1u, 1u), slot);
            BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
            BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;
            attn_abi::AttnResParams lp{};
            lp.T = 1u; lp.D = D; lp.N_blocks = p.num_blocks; lp.Q = 1u; lp.S = 1u; lp.Sd = 1u; lp.G = 64u;
            lp.flags = 1u | (p.is_block_first ? 4u : 0u);
            lp.q_down = rp.ctrl_down_quant; lp.eps = kRmsNormEps; lp.src_eps = kSrcEps;
            const BufferView fbufs[14] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv), safe_view(p.mlp_query),
                safe_view(p.msg_mlp),
                safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
                safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
                safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
                dest_f32, h_buf, dummy_buf_.view(),
            };
            const bool v14_pd_bf_r1 = v014_loop_collapse_opt_ && (lp.q_down == 0u) && ((D & 7u) == 0u) &&
                                      ((p.ctrl_down.data.offset & 15ull) == 0ull);
            s.dispatch_threadgroups(v14_pd_bf_r1 ? pso_loop_prep_down_v14_bf16_ : pso_loop_prep_down_fused_,
                                    v14_pd_bf_r1 ? 16u : 32u, 1, 1, 256, 1, 1, fbufs, 14, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            if (kWoLoopMode == 2 || kWoLoopMode == 4) {
                BufferView y_ws  = scratch_slice(off, y_bytes);  off += y_bytes;
                BufferView ss_ws = scratch_slice(off, ss_bytes); off += ss_bytes;
                attn_abi::RouterNormParams rp_gf = rp;
                if (kWoLoopMode == 4) rp_gf.flags |= 512u; // skip 1-core router -> run 32-core `encode_route_par`!
                const BufferView gbufs[18] = {
                    dest_f32, safe_view(p.msg_mlp), h_buf,
                    safe_view(p.ctrl_gain.data), safe_view(p.ctrl_gain.scales),
                    safe_view(p.ctrl_forget.data), safe_view(p.ctrl_forget.scales),
                    safe_view(p.mlp_norm_w), safe_view(p.router_w), safe_view(p.router_bias),
                    safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
                    safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
                    y_ws, ss_ws, ctr_slot_view(slot, 640, 64),
                };
                s.dispatch_threadgroups(pso_loop_gf_norm_route_, 72u, 1, 1, 256, 1, 1, gbufs, 18, &rp_gf, sizeof(rp_gf));
                if (kWoLoopMode == 4) {
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    encode_route_par(s, slot, rp, 1u, p.out_mlp_in, p.router_w, p.router_bias, p.out_expert_ids,
                                     p.out_expert_wts, p.out_union_table, p.out_indirect_grid, want_union);
                }
                return;
            }

            const BufferView nw1[1] = { p.mlp_norm_w };
            const BufferView ox1[1] = { p.out_mlp_in };
            BufferView y_view{}, ss_view{};
            encode_loop_gf_only(s, off, slot, 1u, 1u, 1u, dest_f32, p.msg_mlp, h_buf,
                                &p.ctrl_gain, &p.ctrl_forget, nw1, ox1,
                                /*skip_norm_tail=*/true, &y_view, &ss_view);
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            const BufferView nrbufs[12] = {
                y_view, ss_view, safe_view(p.mlp_norm_w),
                safe_view(p.router_w), safe_view(p.router_bias),
                safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
                safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
                route_logits_slot_view(slot), ctr_slot_view(slot, 1024, 64),
            };
            if (v014_loop_collapse_opt_ && ((D & 7u) == 0u)) {
                s.dispatch_threadgroups(pso_norm_route_from_y_v14_m1_, ceil_div(rp.E, 8u), 1, 1, 256, 1, 1, nrbufs, 12, &rp, sizeof(rp));
            } else {
                s.dispatch_threadgroups(pso_norm_route_from_y_m1_, 32u, 1, 1, 256, 1, 1, nrbufs, 12, &rp, sizeof(rp));
            }
            return;
        }

        // Mode 0 (2-launch = 48d): 256-thr SLC-prefetched `ink_wo_loop_down_m1` + 72-TG x 256-thr SLC-prefetched `ink_loop_gf_norm_route`!
        rp.n_wo_tgs = n_wo_256;
        const uint64_t dest_bytes = align_up(uint64_t(D) * sizeof(float));
        const uint64_t pair_bytes = kAlignBytes;
        const uint64_t h_bytes    = align_up(64u * sizeof(uint16_t));
        const uint64_t y_bytes    = align_up(uint64_t(D) * sizeof(float));
        const uint64_t ss_bytes   = align_up(72u * sizeof(float));
        uint64_t off = alloc_ws_base(s, dest_bytes + pair_bytes + h_bytes + y_bytes + ss_bytes, slot);
        BufferView dest_ws = scratch_slice(off, dest_bytes); off += dest_bytes;
        BufferView pair_ws = scratch_slice(off, pair_bytes); off += pair_bytes;
        BufferView h_ws    = scratch_slice(off, h_bytes);    off += h_bytes;
        BufferView y_ws    = scratch_slice(off, y_bytes);    off += y_bytes;
        BufferView ss_ws   = scratch_slice(off, ss_bytes);   off += ss_bytes;

        const BufferView dbufs[18] = {
            safe_view(p.wo.attn_out),
            safe_view(p.wo.w_o.data),
            safe_view(p.wo.w_o.scales),
            safe_view(p.wo.w_o.amax),
            safe_view(p.attn_sconv_w),
            safe_view(p.attn_conv_ring),
            safe_view(p.blocks),
            safe_view(p.partial),
            safe_view(p.mlp_query),
            safe_view(p.msg_mlp),
            safe_view(p.ctrl_down.data),
            safe_view(p.ctrl_down.scales),
            safe_view(p.wo.out_proj),
            safe_view(p.out_attn_conv),
            dest_ws,
            pair_ws,
            h_ws,
            ctr_slot_view(slot, 3072, 64),
        };
        s.dispatch_threadgroups(pso_wo_loop_down_m1_[w_slot], rp.n_wo_tgs, 1, 1, 256, 1, 1, dbufs, 18, &rp, sizeof(rp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView gbufs[18] = {
            dest_ws,
            safe_view(p.msg_mlp),
            h_ws,
            safe_view(p.ctrl_gain.data),
            safe_view(p.ctrl_gain.scales),
            safe_view(p.ctrl_forget.data),
            safe_view(p.ctrl_forget.scales),
            safe_view(p.mlp_norm_w),
            safe_view(p.router_w),
            safe_view(p.router_bias),
            safe_view(p.out_mlp_in),
            safe_view(p.out_expert_ids),
            safe_view(p.out_expert_wts),
            safe_view(p.out_union_table),
            safe_view(p.out_indirect_grid),
            y_ws,
            ss_ws,
            ctr_slot_view(slot, 640, 64),
        };
        s.dispatch_threadgroups(pso_loop_gf_norm_route_, 72u, 1, 1, 256, 1, 1, gbufs, 18, &rp, sizeof(rp));
        return;
    }

    // Gated R == 1 fast path (`wo.fuse_gate == true`)
    if (R == 1u && p.wo.fuse_gate && supports_fast_gemv_quant(rp.wo_quant) && (!p.looped_pass || loop_par)) {
        const bool is_nv = (rp.wo_quant == 1u || rp.wo_quant == 6u);
        rp.n_wo_tgs = is_nv ? ceil_div(D, 16u) : ceil_div(D, 8u);
        rp.flags = 1u |
                   (p.is_block_first ? 2u : 0u) |
                   (p.looped_pass ? 4u : 0u) |
                   (write_ring ? 16u : 0u) |
                   (p.wo.out_proj.valid() ? 32u : 0u) |
                   wo_amax_flag;
        const BufferView wbufs[9] = {
            safe_view(p.wo.attn_out), safe_view(p.wo.gate),
            safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), safe_view(p.wo.w_o.amax),
            safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
            safe_view(p.wo.out_proj), safe_view(p.out_attn_conv),
        };
        s.dispatch_threadgroups(pso_wo_postnorm_m1_gated_, rp.n_wo_tgs, 1, 1, 128, 1, 1, wbufs, 9, &rp, sizeof(rp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const bool want_union = p.out_union_table.valid() || p.out_indirect_grid.valid();
        if (!p.looped_pass) {
            attn_abi::RouterNormParams rp1 = rp;
            if (!want_union) rp1.flags |= 64u;
            const BufferView rbufs[14] = {
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv),
                safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
                safe_view(p.router_w), safe_view(p.router_bias),
                safe_view(p.out_mlp_in), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
                safe_view(p.out_union_table), safe_view(p.out_indirect_grid),
                route_logits_slot_view(slot), ctr_slot_view(slot, 1024, 64),
            };
            s.dispatch_threadgroups(pso_mlp_norm_route_m1_, 32u, 1, 1, 256, 1, 1, rbufs, 14, &rp1, sizeof(rp1));
            return;
        }
        const uint64_t dest_bytes = align_up(uint64_t(D) * sizeof(float));
        const uint64_t h_bytes    = align_up(64u * sizeof(uint16_t));
        uint64_t off = alloc_ws_base(s, dest_bytes + h_bytes + loop_par_need(1u, 1u), slot);
        BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
        BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;
        attn_abi::AttnResParams lp{};
        lp.T = 1u; lp.D = D; lp.N_blocks = p.num_blocks; lp.Q = 1u; lp.S = 1u; lp.Sd = 1u; lp.G = 64u;
        lp.flags = 1u | (p.is_block_first ? 4u : 0u);
        lp.q_down = rp.ctrl_down_quant; lp.eps = kRmsNormEps; lp.src_eps = kSrcEps;
        const BufferView fbufs[14] = {
            safe_view(p.blocks), safe_view(p.partial), safe_view(p.out_attn_conv), safe_view(p.mlp_query),
            safe_view(p.msg_mlp),
            safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
            safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
            safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales),
            dest_f32, h_buf, dummy_buf_.view(),
        };
        s.dispatch_threadgroups(pso_loop_prep_down_fused_, 16u, 1, 1, 256, 1, 1, fbufs, 14, &lp, sizeof(lp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };
        encode_loop_gf_only(s, off, slot, 1u, 1u, 1u, dest_f32, p.msg_mlp, h_buf,
                            &p.ctrl_gain, &p.ctrl_forget, nw1, ox1);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        encode_route_par(s, slot, rp, 1u, p.out_mlp_in, p.router_w, p.router_bias, p.out_expert_ids,
                         p.out_expert_wts, p.out_union_table, p.out_indirect_grid, want_union);
        return;
    }

    // Batched B=8..16 (`!exact_rows`) & Prefill (`R > 16`) NAX / Modular path:
    // Paired ABBA verified crossover at R >= 512 (R=512: 1.06-1.13x, T=2048: 1.39-1.41x, T=4096: 1.43-1.45x; zero B=16 regression!).
    const bool use_wo_dq_128 = v010_prefill_opt_ && (!p.wo.exact_rows) && (!p.wo.fuse_gate) && (R >= 512u) &&
                               supports_fast_gemv_quant(rp.wo_quant);
    const bool use_wo_nax = (!use_wo_dq_128) && (!p.wo.exact_rows) && (R >= 8u) && supports_fast_gemv_quant(rp.wo_quant);
    const uint64_t wo_dq_bytes = (use_wo_dq_128 && rp.wo_quant != 0u)
        ? align_up(uint64_t(D) * kQDim * sizeof(uint16_t))
        : 0ull;
    const uint64_t wo_half_bytes = use_wo_nax
        ? (align_up(uint64_t(R) * kQDim * sizeof(uint16_t)) +
           (p.wo.fuse_gate ? align_up(uint64_t(R) * kQDim * sizeof(uint16_t)) : 0ull) +
           align_up(uint64_t(R) * sizeof(float)))
        : 0ull;
    const uint64_t proj_bytes = align_up(uint64_t(R) * D * sizeof(uint16_t));
    const bool loop_nax = p.looped_pass && loop_nax_ok(1u, R, p.wo.exact_rows, &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget);
    const bool use_loop_par = loop_par && !loop_nax;
    const bool use_v060 = v060_opt_ && (R > 16u) && (!p.wo.exact_rows) && ((!p.looped_pass) || loop_nax);
    const bool use_v080_loop = use_v060 && loop_nax && v080_prefill_loop_opt_ && ((D & 63u) == 0u);
    const uint32_t v080_wo_bt = use_v080_loop
        ? ((v012_prefill_chunk_opt_ && v080_chunk_s1_ == 4096u)
               ? ((R <= 6144u) ? R : std::min<uint32_t>(R, (ceil_div(R, ceil_div(R, 6144u)) + 63u) & ~63u))
               : std::min<uint32_t>(R, v080_chunk_s1_))
        : R;
    const uint64_t dest_need  = (p.looped_pass && !use_v080_loop) ? align_up(uint64_t(R) * D * sizeof(float)) : 0;
    const uint64_t rt_need    = (R > 16u && !use_v060) ? align_up(uint64_t(R) * kNumExperts * sizeof(float)) : 0;
    const bool fuse_pair_nax = loop_nax && !use_v060 && (R <= kLoopNaxChunkRows);
    const uint64_t pre_pair_bytes = fuse_pair_nax ? align_up(uint64_t(R) * (2u * D) * sizeof(uint16_t)) : 0;
    const uint64_t ctrl_need  = (p.looped_pass && !use_loop_par && !loop_nax)
        ? (align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t)) +
           align_up(uint64_t(kLoopBlendChunkRows) * 64u * sizeof(uint16_t)) +
           2u * align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float)))
        : 0;
    const uint64_t extra_loop = use_loop_par ? loop_par_need(1u, R)
                                             : (loop_nax ? (use_v080_loop ? loop_nax_v4_ws_need(1u, 1u, R, v080_wo_bt, v080_chunk_pre_)
                                                                          : (use_v060 ? loop_nax_direct_need(1u, 1u, R) : loop_nax_need(1u, R)))
                                                         : 0);
    uint64_t off = alloc_ws_base(s, (p.wo.out_proj.valid() ? 0 : proj_bytes) + wo_dq_bytes + wo_half_bytes + dest_need + pre_pair_bytes + ctrl_need + extra_loop + rt_need, slot);

    BufferView wo_proj = p.wo.out_proj.valid() ? p.wo.out_proj : scratch_slice(off, proj_bytes);
    if (!p.wo.out_proj.valid()) off += proj_bytes;

    if (use_wo_dq_128) {
        BufferView w_dq_view = safe_view(p.wo.w_o.data);
        if (rp.wo_quant == 1u || rp.wo_quant == 6u) {
            w_dq_view = scratch_slice(off, wo_dq_bytes); off += wo_dq_bytes;
            const uint32_t total_blk16 = uint32_t((uint64_t(D) * kQDim) / 16ull);
            const uint32_t aflags = ((p.wo.w_o.data.offset & 7ull) == 0ull ? 1u : 0u) |
                                    ((p.wo.w_o.data.offset & 15ull) == 0ull ? 2u : 0u) |
                                    ((p.wo.w_o.scales.offset & 1ull) == 0ull ? 4u : 0u);
            const uint32_t dq_p[2] = { total_blk16, aflags };
            const BufferView dq_bufs[3] = {
                safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), w_dq_view,
            };
            s.dispatch_threadgroups(pso_vp_dequant_nvfp4_to_bf16_,
                                    ceil_div(ceil_div(total_blk16, 2u), 256u), 1, 1,
                                    256, 1, 1, dq_bufs, 3, dq_p, sizeof(dq_p));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (rp.wo_quant == 4u) {
            w_dq_view = scratch_slice(off, wo_dq_bytes); off += wo_dq_bytes;
            const BufferView dq_bufs[2] = {
                safe_view(p.wo.w_o.data), w_dq_view,
            };
            if (v011_prefill_opt_ && ((p.wo.w_o.data.offset & 15ull) == 0ull) && ((kQDim & 15u) == 0u)) {
                const uint32_t k16 = kQDim >> 4u;
                const uint32_t tot = D * k16;
                const uint32_t dq_p[4] = { D, kQDim, k16, tot };
                s.dispatch_threadgroups(pso_wo_dequant_fp8_raw_flat_to_bf16_,
                                        ceil_div(tot, 256u), 1, 1, 256, 1, 1, dq_bufs, 2, dq_p, sizeof(dq_p));
            } else {
                const uint32_t dq_p[2] = { D, kQDim };
                s.dispatch_threadgroups(pso_wo_dequant_fp8_raw_to_bf16_, D, 1, 1,
                                        256, 1, 1, dq_bufs, 2, dq_p, sizeof(dq_p));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (rp.wo_quant == 3u) {
            w_dq_view = scratch_slice(off, wo_dq_bytes); off += wo_dq_bytes;
            const uint32_t dq_p[2] = { D, kQDim };
            const BufferView dq_bufs[3] = {
                safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), w_dq_view,
            };
            s.dispatch_threadgroups(pso_vp_dequant_p12_to_bf16_, D, 1, 1,
                                    256, 1, 1, dq_bufs, 3, dq_p, sizeof(dq_p));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        struct WoDqParamsHost {
            uint32_t T, N, K, wo_quant, flags;
            float outer_denom;
            uint32_t pad0, pad1;
        };
        WoDqParamsHost wp{};
        wp.T           = R;
        wp.N           = D;
        wp.K           = kQDim;
        wp.wo_quant    = rp.wo_quant;
        wp.flags       = (wo_amax_flag != 0u) ? 1u : 0u;
        wp.outer_denom = rp.wo_outer_denom;
        const BufferView mbufs[4] = {
            w_dq_view,
            (rp.wo_quant == 4u) ? safe_view(p.wo.w_o.scales) : safe_view(p.wo.w_o.amax),
            safe_view(p.wo.attn_out),
            wo_proj,
        };
        if (v011_prefill_opt_) {
            s.dispatch_threadgroups(pso_wo_dq_bf_64x128_,
                                    ceil_div(D, 128u), ceil_div(R, 64u), 1,
                                    128, 1, 1, mbufs, 4, &wp, sizeof(wp));
        } else {
            const uint32_t tiles_n = ceil_div(D, 128u);
            const uint32_t tiles_m = ceil_div(R, 128u);
            const uint32_t swz_log = (R >= 256u) ? 3u : 0u;
            s.dispatch_threadgroups(pso_wo_dq_bf_128x128_,
                                    tiles_n << swz_log, ceil_div(tiles_m, 1u << swz_log), 1,
                                    256, 1, 1, mbufs, 4, &wp, sizeof(wp));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (use_wo_nax) {
        const uint64_t h_bytes   = align_up(uint64_t(R) * kQDim * sizeof(uint16_t));
        const uint64_t rsc_bytes = align_up(uint64_t(R) * sizeof(float));
        BufferView x_half = scratch_slice(off, h_bytes); off += h_bytes;
        BufferView x_bf16 = safe_view(p.wo.attn_out);
        if (p.wo.fuse_gate) {
            x_bf16 = scratch_slice(off, h_bytes); off += h_bytes;
        }
        BufferView x_row_sc = scratch_slice(off, rsc_bytes); off += rsc_bytes;

        attn_abi::RouterNormParams rp_wo = rp;
        rp_wo.flags = (p.wo.fuse_gate ? 1u : 0u) | wo_amax_flag;
        const BufferView cbufs[5] = {
            safe_view(p.wo.attn_out), safe_view(p.wo.gate), x_half, x_bf16, x_row_sc,
        };
        s.dispatch_threadgroups(pso_wo_cast_half_guarded_, R, 1, 1, 256, 1, 1, cbufs, 5, &rp_wo, sizeof(rp_wo));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView nbufs[7] = {
            x_bf16, x_half, x_row_sc,
            safe_view(p.wo.w_o.data), safe_view(p.wo.w_o.scales), safe_view(p.wo.w_o.amax),
            wo_proj,
        };
        const bool use_bm16 = (R < 32u);
        s.dispatch_threadgroups(use_bm16 ? pso_wo_nax_half_bm16_ : pso_wo_nax_half_bm64_,
                                ceil_div(D, 64u), ceil_div(R, use_bm16 ? 16u : 64u), 1,
                                128, 1, 1, nbufs, 7, &rp_wo, sizeof(rp_wo));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else {
        attn_abi::RouterNormParams rp_wo = rp;
        rp_wo.flags = (p.wo.fuse_gate ? 1u : 0u) | 128u | wo_amax_flag; // proj_only
        const BufferView bufs[9] = {
            safe_view(p.wo.attn_out),
            safe_view(p.wo.gate),
            safe_view(p.wo.w_o.data),
            safe_view(p.wo.w_o.scales),
            safe_view(p.wo.w_o.amax),
            safe_view(p.attn_sconv_w),
            safe_view(p.attn_conv_ring),
            wo_proj,
            safe_view(p.out_attn_conv),
        };
        s.dispatch_threadgroups(pso_wo_sconv_, ceil_div(D, 8u), 1, 1,
                                256, 1, 1, bufs, 9, &rp_wo, sizeof(rp_wo));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    if (use_v060) {
        const bool ring_inline_v010 = v010_prefill_opt_ && write_ring && (p.pos0 == 0u) && (!has_tree_conv);
        const auto dispatch_ring_vec = [&]() {
            if (!write_ring || ring_inline_v010) return;
            attn_abi::ShortConvParams sp{};
            sp.T = R; sp.C = D; sp.K = kSConvKernel; sp.Rr = kConvRingRows;
            sp.pos0 = p.pos0; sp.cscale = kConvScaleStatic;
            const uint32_t nrows = R - (R > sp.Rr ? R - sp.Rr : 0u);
            const BufferView rw_bufs[2] = { wo_proj, safe_view(p.attn_conv_ring) };
            s.dispatch_threadgroups(pso_sconv_ring_write_vec_, ceil_div(nrows * (D >> 2u), 256u), 1, 1,
                                    256, 1, 1, rw_bufs, 2, &sp, sizeof(sp));
        };
        if (!loop_nax) {
            attn_abi::RouterNormParams rp_mr = rp;
            rp_mr.T = R; rp_mr.row_offset = 0u; rp_mr.pad[0] = R;
            rp_mr.flags = (p.is_block_first ? 2u : 0u) | (ring_inline_v010 ? 16u : 0u) | tree_conv_flag;
            const BufferView bufs[12] = {
                wo_proj, safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
                safe_view(p.out_attn_conv), safe_view(p.out_mlp_in),
                dummy_buf_.view(), safe_view(p.msg_mlp), dummy_buf_.view(),
            };
            const bool use_mr_v15 = v015_prefill_opt_ && v014_prefill_opt_ && (!has_tree_conv) &&
                                    (p.num_blocks >= 3u && p.num_blocks <= 4u) && (R >= 1024u);
            s.dispatch_threadgroups(use_mr_v15 ? pso_mix_route_part_v15_base_ : pso_mix_route_part_vec_, R, 1, 1, 192, 1, 1, bufs, 12, &rp_mr, sizeof(rp_mr));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            dispatch_ring_vec();
            attn_abi::RouterNormParams rp_rt = rp;
            rp_rt.T = R; rp_rt.row_offset = 0u;
            const BufferView rtbufs[5] = {
                safe_view(p.out_mlp_in), safe_view(p.router_w), safe_view(p.router_bias),
                safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
            };
            s.dispatch_threadgroups(pso_route_nax_topk_fused_, 1, ceil_div(R, 16u), 1,
                                    128, 1, 1, rtbufs, 5, &rp_rt, sizeof(rp_rt));
            return;
        }
        if (use_v080_loop) {
            const uint32_t v4_bt  = v080_wo_bt;
            const uint32_t d_rows = v080_chunk_pre_ ? v4_bt : R;
            const uint64_t dest_uh_b = align_up(uint64_t(d_rows) * D * sizeof(uint16_t));
            const uint64_t inv_wd_b  = align_up(uint64_t(d_rows) * sizeof(float));
            const uint64_t wl_b      = align_up(64u * uint64_t(D) * sizeof(uint16_t));
            const uint64_t wr_b      = align_up(64u * uint64_t(D) * sizeof(uint16_t));
            const uint64_t h_b       = align_up(uint64_t(v4_bt) * 64u * sizeof(uint16_t));
            const uint64_t ysc_b     = align_up(uint64_t(v4_bt) * sizeof(float));
            const uint64_t yh_b      = align_up(uint64_t(v4_bt) * D * sizeof(uint16_t));
            const uint64_t ssp_b     = align_up(uint64_t(v4_bt) * ceil_div(D, 64u) * sizeof(float));
            BufferView dest_uh  = scratch_slice(off, dest_uh_b); off += dest_uh_b;
            BufferView inv_wd   = scratch_slice(off, inv_wd_b);  off += inv_wd_b;
            BufferView w_l_half = scratch_slice(off, wl_b);      off += wl_b;
            BufferView w_r_bf   = scratch_slice(off, wr_b);      off += wr_b;
            BufferView h_buf    = scratch_slice(off, h_b);       off += h_b;
            BufferView y_sc     = scratch_slice(off, ysc_b);     off += ysc_b;
            BufferView y_half   = scratch_slice(off, yh_b);      off += yh_b;
            BufferView ss_part  = scratch_slice(off, ssp_b);     off += ssp_b;
            const BufferView nw1[1] = { p.mlp_norm_w };
            const BufferView ox1[1] = { p.out_mlp_in };
            auto dispatch_mr = [&](uint32_t r0, uint32_t bt, bool do_dq) {
                attn_abi::RouterNormParams rp_mr = rp;
                rp_mr.T = bt; rp_mr.row_offset = r0; rp_mr.pad[0] = R;
                rp_mr.flags = (p.is_block_first ? 2u : 0u) | 4u | (ring_inline_v010 ? 16u : 0u) |
                              1024u | 4096u | tree_conv_flag;
                const BufferView bufs[12] = {
                    wo_proj, safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                    safe_view(p.blocks), safe_view(p.partial), safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
                    safe_view(p.out_attn_conv), safe_view(p.out_mlp_in),
                    dest_uh, safe_view(p.msg_mlp), inv_wd,
                };
                const bool use_mr_v15 = v015_prefill_opt_ && v014_prefill_opt_ && (!has_tree_conv) && (p.num_blocks <= 4u);
                s.dispatch_threadgroups(use_mr_v15 ? pso_mix_route_part_v15_loop_ : pso_mix_route_part_vec_, bt, 1, 1, 192, 1, 1, bufs, 12, &rp_mr, sizeof(rp_mr));
                if (do_dq) encode_ctrl_down_dequant(s, 1u, &p.ctrl_down, w_l_half, w_r_bf);
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            };
            if (!v080_chunk_pre_) {
                dispatch_mr(0u, R, true);
                dispatch_ring_vec();
            }
            for (uint32_t r0 = 0u; r0 < R; r0 += v4_bt) {
                if (r0 > 0u) s.stage_barrier(StageBarrier::DispatchToDispatch);
                const uint32_t bt = std::min<uint32_t>(v4_bt, R - r0);
                if (v080_chunk_pre_) {
                    dispatch_mr(r0, bt, r0 == 0u);
                    if (r0 + bt >= R) dispatch_ring_vec();
                }
                encode_loop_blend_nax_v4_chunk(s, 1u, 1u, r0, bt, R, v080_chunk_pre_,
                                               dest_uh, inv_wd, p.msg_mlp,
                                               w_l_half, w_r_bf,
                                               h_buf, y_sc, y_half, ss_part,
                                               &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget, nw1, ox1,
                                               /*route_after=*/true, &rp, p.router_w, p.router_bias,
                                               p.out_expert_ids, p.out_expert_wts);
            }
            return;
        }
        const uint64_t dest_bytes = align_up(uint64_t(R) * D * sizeof(float));
        const uint64_t wd_bytes   = align_up(uint64_t(R) * sizeof(float));
        BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
        BufferView wd_buf   = scratch_slice(off, wd_bytes);   off += wd_bytes;
        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };

        attn_abi::RouterNormParams rp_mr = rp;
        rp_mr.T = R; rp_mr.row_offset = 0u; rp_mr.pad[0] = R;
        rp_mr.flags = (p.is_block_first ? 2u : 0u) | 4u | 1024u | tree_conv_flag;
        const BufferView bufs[12] = {
            wo_proj, safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
            safe_view(p.blocks), safe_view(p.partial), safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
            safe_view(p.out_attn_conv), safe_view(p.out_mlp_in),
            dest_f32, safe_view(p.msg_mlp), wd_buf,
        };
        s.dispatch_threadgroups(pso_mix_route_part_vec_, R, 1, 1, 192, 1, 1, bufs, 12, &rp_mr, sizeof(rp_mr));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        dispatch_ring_vec();
        encode_loop_blend_nax_direct(s, off, 1u, 1u, R, dest_f32, p.msg_mlp, wd_buf,
                                     &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget, nw1, ox1,
                                     /*route_after=*/true, &rp, p.router_w, p.router_bias,
                                     p.out_expert_ids, p.out_expert_wts);
        return;
    }

    const uint64_t dest_bytes = p.looped_pass ? align_up(uint64_t(R) * D * sizeof(float)) : 0;
    BufferView dest_f32 = p.looped_pass ? scratch_slice(off, dest_bytes) : dummy_buf_.view();
    if (p.looped_pass) off += dest_bytes;

    BufferView pre_pair_buf = fuse_pair_nax ? scratch_slice(off, pre_pair_bytes) : dummy_buf_.view();
    if (fuse_pair_nax) off += pre_pair_bytes;

    {
        attn_abi::RouterNormParams rp_mr = rp;
        const bool ring_in_part = write_ring && (R <= 16u);
        rp_mr.flags = (p.is_block_first ? 2u : 0u) |
                      (p.looped_pass ? 4u : 0u) |
                      (ring_in_part ? 16u : 0u) |
                      (fuse_pair_nax ? 256u : 0u) |
                      tree_conv_flag;
        const BufferView bufs[12] = {
            wo_proj,
            safe_view(p.attn_sconv_w),
            safe_view(p.attn_conv_ring),
            safe_view(p.blocks),
            safe_view(p.partial),
            safe_view(p.mlp_query),
            safe_view(p.mlp_norm_w),
            safe_view(p.out_attn_conv),
            safe_view(p.out_mlp_in),
            dest_f32,
            safe_view(p.msg_mlp),
            pre_pair_buf,
        };
        s.dispatch_threadgroups(pso_mix_route_part_, R, 1, 1, 256, 1, 1, bufs, 12, &rp_mr, sizeof(rp_mr));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        if (write_ring && (R > 16u)) {
            attn_abi::ShortConvParams sp{};
            sp.T      = R;
            sp.C      = D;
            sp.K      = kSConvKernel;
            sp.Rr     = kConvRingRows;
            sp.pos0   = p.pos0;
            sp.cscale = kConvScaleStatic;
            const uint32_t nrows = R - (R > sp.Rr ? R - sp.Rr : 0u);
            const BufferView rw_bufs[2] = { wo_proj, safe_view(p.attn_conv_ring) };
            s.dispatch_threadgroups(pso_sconv_ring_write_, ceil_div(nrows * D, 256u), 1, 1,
                                    256, 1, 1, rw_bufs, 2, &sp, sizeof(sp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }

    if (loop_nax) {
        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };
        encode_loop_blend_nax(s, off, 1u, 1u, R, dest_f32, p.msg_mlp, &p.ctrl_down, &p.ctrl_gain,
                              &p.ctrl_forget, nw1, ox1, fuse_pair_nax, pre_pair_buf);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (use_loop_par) {
        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };
        encode_loop_blend_par(s, off, slot, 1u, 1u, R, dest_f32, p.msg_mlp, &p.ctrl_down, &p.ctrl_gain,
                              &p.ctrl_forget, nw1, ox1);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (p.looped_pass) {
        const uint32_t G_ctrl = 64u;
        const uint64_t pair_bytes = align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t));
        const uint64_t h_bytes    = align_up(uint64_t(kLoopBlendChunkRows) * G_ctrl * sizeof(uint16_t));
        const uint64_t gf_bytes   = align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float));
        BufferView pair_buf = scratch_slice(off, pair_bytes); off += pair_bytes;
        BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;
        BufferView gn_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;
        BufferView fg_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;

        for (uint32_t r0 = 0; r0 < R; r0 += kLoopBlendChunkRows) {
            const uint32_t bt = std::min(kLoopBlendChunkRows, R - r0);
            BufferView d_sub = dest_f32.slice(uint64_t(r0) * D * sizeof(float), uint64_t(bt) * D * sizeof(float));
            BufferView m_sub = safe_view(p.msg_mlp).slice(uint64_t(r0) * D * sizeof(float), uint64_t(bt) * D * sizeof(float));
            BufferView y_sub = safe_view(p.out_mlp_in).slice(uint64_t(r0) * D * sizeof(uint16_t), uint64_t(bt) * D * sizeof(uint16_t));

            attn_abi::AttnResParams lp{};
            lp.T            = bt;
            lp.D            = D;
            lp.S            = 1u;
            lp.Sd           = 1u;
            lp.G            = G_ctrl;
            lp.q_down       = qk_u32(p.ctrl_down.quant_kind);
            lp.q_gain       = qk_u32(p.ctrl_gain.quant_kind);
            lp.q_forget     = qk_u32(p.ctrl_forget.quant_kind);
            lp.n_rows_chunk = bt;
            lp.eps          = kRmsNormEps;
            lp.src_eps      = kSrcEps;

            const BufferView pb[3] = { d_sub, m_sub, pair_buf };
            s.dispatch_threadgroups(pso_loop_blend_pair_, bt, 1, 1, 256, 1, 1, pb, 3, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView db[4] = { pair_buf, safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales), h_buf };
            s.dispatch_threadgroups(pso_loop_blend_down_, G_ctrl, bt, 1, 256, 1, 1, db, 4, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            if ((!p.wo.exact_rows) && (bt >= 16u) && (lp.q_gain == 0u) && (lp.q_forget == 0u)) {
                const BufferView gfb[5] = { h_buf, safe_view(p.ctrl_gain.data), safe_view(p.ctrl_forget.data), gn_buf, fg_buf };
                s.dispatch_threadgroups(pso_loop_blend_gf_nax_, ceil_div(D, 64u), ceil_div(bt, 64u), 1,
                                        128, 1, 1, gfb, 5, &lp, sizeof(lp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView ynb[6] = { d_sub, m_sub, gn_buf, fg_buf, safe_view(p.mlp_norm_w), y_sub };
                s.dispatch_threadgroups(pso_loop_blend_yn_, bt, 1, 1, 256, 1, 1, ynb, 6, &lp, sizeof(lp));
            } else {
                const BufferView gnb[9] = {
                    d_sub, m_sub, h_buf, safe_view(p.ctrl_gain.data), safe_view(p.ctrl_gain.scales),
                    safe_view(p.ctrl_forget.data), safe_view(p.ctrl_forget.scales), safe_view(p.mlp_norm_w), y_sub,
                };
                s.dispatch_threadgroups(pso_loop_blend_gate_norm_, bt, 1, 1, 256, 1, 1, gnb, 9, &lp, sizeof(lp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }

    if (R <= 16u) {
        const bool want_union = p.out_union_table.valid() || p.out_indirect_grid.valid();
        encode_route_par(s, slot, rp, R, p.out_mlp_in, p.router_w, p.router_bias, p.out_expert_ids,
                         p.out_expert_wts, p.out_union_table, p.out_indirect_grid, want_union);
    } else {
        BufferView logits = scratch_slice(off, align_up(uint64_t(R) * kNumExperts * sizeof(float)));
        const BufferView lb[3] = { safe_view(p.out_mlp_in), safe_view(p.router_w), logits };
        const bool use_bm16 = (R < 32u);
        s.dispatch_threadgroups(use_bm16 ? pso_route_nax_logits_bm16_ : pso_route_nax_logits_,
                                ceil_div(kNumExperts, 64u), ceil_div(R, use_bm16 ? 16u : 64u), 1,
                                128, 1, 1, lb, 3, &rp, sizeof(rp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView tb[4] = {
            logits, safe_view(p.router_bias), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
        };
        s.dispatch_threadgroups(pso_route_topk_from_logits_, R, 1, 1, 32, 1, 1, tb, 4, &rp, sizeof(rp));
    }
}

void AttnDispatcher::encode_loop_msg_pre(MetalCommandStream& s, const LoopMsgPreDispatch& p) {
    if (p.num_rows == 0u) return;
    attn_abi::AttnResParams ap{};
    ap.T       = p.num_rows;
    ap.D       = kHiddenSize;
    ap.src_eps = kSrcEps;
    ap.eps     = kRmsNormEps;
    const BufferView bufs[4] = {
        safe_view(p.bank0),
        safe_view(p.bank1),
        safe_view(p.loop_msg_q),
        safe_view(p.out_msgs),
    };
    if (v060_opt_) {
        if (v080_prefill_loop_opt_ && p.num_rows >= 32u) {
            ap.G = v080_loop_msg_gx_;
            ap.S = v080_loop_msg_rows_;
            s.dispatch_threadgroups(pso_loop_msg_pre_fast_, ap.G, ceil_div(p.num_rows, ap.S), 1,
                                    192, 1, 1, bufs, 4, &ap, sizeof(ap));
            return;
        }
        s.dispatch_threadgroups(pso_loop_msg_pre_vec_, 12u, ceil_div(p.num_rows, 8u), 1,
                                192, 1, 1, bufs, 4, &ap, sizeof(ap));
        return;
    }
    s.dispatch_threadgroups(pso_loop_msg_pre_, 12u, ceil_div(p.num_rows, 8u), 1,
                            256, 1, 1, bufs, 4, &ap, sizeof(ap));
}

void AttnDispatcher::encode_mix_route_fused(MetalCommandStream& s, const MixRouteFusedDispatch& p) {
    const uint32_t T = p.num_rows;
    const uint32_t D = kHiddenSize;
    if (T == 0u) return;

    const uint32_t slot = next_ring_slot(s);
    attn_abi::RouterNormParams rp{};
    rp.T           = T;
    rp.D           = D;
    rp.N_blocks    = p.num_blocks;
    rp.E           = kNumExperts;
    rp.K_top       = kTopKExperts;
    rp.pos0        = p.pos0;
    rp.Rr          = kConvRingRows;
    rp.grid_y_w13  = ceil_div(kW13Rows, 32u);
    rp.grid_y_w2   = ceil_div(D, 16u);
    rp.eps         = kRmsNormEps;
    rp.src_eps     = kSrcEps;
    rp.cscale      = kConvScaleStatic;
    rp.route_scale = kRouteScale;

    const bool ring_in_part = (T <= 16u);
    const bool loop_nax = p.looped_pass && loop_nax_ok(1u, T, p.exact_rows, &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget);
    const bool loop_par = p.looped_pass && !loop_nax && loop_par_ok(1u, T, &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget);
    const bool use_v060 = v060_opt_ && (T > 16u) && (!p.exact_rows) && ((!p.looped_pass) || loop_nax);

    const bool has_tree_conv = tree_active_ && (T == tree_R_) && (T >= 2u);
    if (has_tree_conv) {
        for (uint32_t i = 0; i < 4u; ++i) rp.tree_parent[i] = tree_parent_pk_[i];
    }

    if (use_v060) {
        const bool ring_inline_v090 = v090_prefill_opt_ && (p.pos0 == 0u) && (!has_tree_conv);
        const auto dispatch_ring_vec = [&]() {
            if (ring_inline_v090) return;
            attn_abi::ShortConvParams sp{};
            sp.T = T; sp.C = D; sp.K = kSConvKernel; sp.Rr = kConvRingRows; sp.pos0 = p.pos0;
            const uint32_t nrows = T - (T > sp.Rr ? T - sp.Rr : 0u);
            const BufferView rw_bufs[2] = { safe_view(p.attn_proj), safe_view(p.attn_conv_ring) };
            s.dispatch_threadgroups(pso_sconv_ring_write_vec_, ceil_div(nrows * (D >> 2u), 256u), 1, 1,
                                    256, 1, 1, rw_bufs, 2, &sp, sizeof(sp));
        };
        if (!loop_nax) {
            rp.T = T; rp.row_offset = 0u; rp.pad[0] = T;
            rp.flags = (p.is_block_first ? 2u : 0u) | (ring_inline_v090 ? 16u : 0u) | (has_tree_conv ? 2048u : 0u);
            const BufferView bufs[12] = {
                safe_view(p.attn_proj), safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                safe_view(p.blocks), safe_view(p.partial), safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
                safe_view(p.out_attn_conv), safe_view(p.out_mlp_in),
                dummy_buf_.view(), safe_view(p.msg_mlp), dummy_buf_.view(),
            };
            const bool use_mr_v15 = v015_prefill_opt_ && v014_prefill_opt_ && (!has_tree_conv) &&
                                    (p.num_blocks >= 3u && p.num_blocks <= 4u) && (T >= 1024u);
            s.dispatch_threadgroups(use_mr_v15 ? pso_mix_route_part_v15_base_ : pso_mix_route_part_vec_, T, 1, 1, 192, 1, 1, bufs, 12, &rp, sizeof(rp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            dispatch_ring_vec();
            attn_abi::RouterNormParams rp_rt = rp;
            rp_rt.T = T; rp_rt.row_offset = 0u;
            const BufferView rtbufs[5] = {
                safe_view(p.out_mlp_in), safe_view(p.router_w), safe_view(p.router_bias),
                safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
            };
            s.dispatch_threadgroups(pso_route_nax_topk_fused_, 1, ceil_div(T, 16u), 1,
                                    128, 1, 1, rtbufs, 5, &rp_rt, sizeof(rp_rt));
            return;
        }
        if (v080_prefill_loop_opt_ && ((D & 63u) == 0u)) {
            const uint32_t v4_bt  = (v012_prefill_chunk_opt_ && v080_chunk_s1_ == 4096u)
                ? ((T <= 6144u) ? T : std::min<uint32_t>(T, (ceil_div(T, ceil_div(T, 6144u)) + 63u) & ~63u))
                : std::min<uint32_t>(T, v080_chunk_s1_);
            const uint32_t d_rows = v080_chunk_pre_ ? v4_bt : T;
            const uint64_t dest_uh_b = align_up(uint64_t(d_rows) * D * sizeof(uint16_t));
            const uint64_t inv_wd_b  = align_up(uint64_t(d_rows) * sizeof(float));
            const uint64_t wl_b      = align_up(64u * uint64_t(D) * sizeof(uint16_t));
            const uint64_t wr_b      = align_up(64u * uint64_t(D) * sizeof(uint16_t));
            const uint64_t h_b       = align_up(uint64_t(v4_bt) * 64u * sizeof(uint16_t));
            const uint64_t ysc_b     = align_up(uint64_t(v4_bt) * sizeof(float));
            const uint64_t yh_b      = align_up(uint64_t(v4_bt) * D * sizeof(uint16_t));
            const uint64_t ssp_b     = align_up(uint64_t(v4_bt) * ceil_div(D, 64u) * sizeof(float));
            uint64_t off = alloc_ws_base(s, dest_uh_b + inv_wd_b + wl_b + wr_b + h_b + ysc_b + yh_b + ssp_b, slot);
            BufferView dest_uh  = scratch_slice(off, dest_uh_b); off += dest_uh_b;
            BufferView inv_wd   = scratch_slice(off, inv_wd_b);  off += inv_wd_b;
            BufferView w_l_half = scratch_slice(off, wl_b);      off += wl_b;
            BufferView w_r_bf   = scratch_slice(off, wr_b);      off += wr_b;
            BufferView h_buf    = scratch_slice(off, h_b);       off += h_b;
            BufferView y_sc     = scratch_slice(off, ysc_b);     off += ysc_b;
            BufferView y_half   = scratch_slice(off, yh_b);      off += yh_b;
            BufferView ss_part  = scratch_slice(off, ssp_b);     off += ssp_b;
            const BufferView nw1[1] = { p.mlp_norm_w };
            const BufferView ox1[1] = { p.out_mlp_in };
            auto dispatch_mr = [&](uint32_t r0, uint32_t bt, bool do_dq) {
                attn_abi::RouterNormParams rp_mr = rp;
                rp_mr.T = bt; rp_mr.row_offset = r0; rp_mr.pad[0] = T;
                rp_mr.flags = (p.is_block_first ? 2u : 0u) | 4u | (ring_inline_v090 ? 16u : 0u) |
                              1024u | 4096u | (has_tree_conv ? 2048u : 0u);
                const BufferView bufs[12] = {
                    safe_view(p.attn_proj), safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
                    safe_view(p.blocks), safe_view(p.partial), safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
                    safe_view(p.out_attn_conv), safe_view(p.out_mlp_in),
                    dest_uh, safe_view(p.msg_mlp), inv_wd,
                };
                const bool use_mr_v15 = v015_prefill_opt_ && v014_prefill_opt_ && (!has_tree_conv) && (p.num_blocks <= 4u);
                s.dispatch_threadgroups(use_mr_v15 ? pso_mix_route_part_v15_loop_ : pso_mix_route_part_vec_, bt, 1, 1, 192, 1, 1, bufs, 12, &rp_mr, sizeof(rp_mr));
                if (do_dq) encode_ctrl_down_dequant(s, 1u, &p.ctrl_down, w_l_half, w_r_bf);
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            };
            if (!v080_chunk_pre_) {
                dispatch_mr(0u, T, true);
                dispatch_ring_vec();
            }
            for (uint32_t r0 = 0u; r0 < T; r0 += v4_bt) {
                if (r0 > 0u) s.stage_barrier(StageBarrier::DispatchToDispatch);
                const uint32_t bt = std::min<uint32_t>(v4_bt, T - r0);
                if (v080_chunk_pre_) {
                    dispatch_mr(r0, bt, r0 == 0u);
                    if (r0 + bt >= T) dispatch_ring_vec();
                }
                encode_loop_blend_nax_v4_chunk(s, 1u, 1u, r0, bt, T, v080_chunk_pre_,
                                               dest_uh, inv_wd, p.msg_mlp,
                                               w_l_half, w_r_bf,
                                               h_buf, y_sc, y_half, ss_part,
                                               &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget, nw1, ox1,
                                               /*route_after=*/true, &rp, p.router_w, p.router_bias,
                                               p.out_expert_ids, p.out_expert_wts);
            }
            return;
        }
        const uint64_t dest_bytes = align_up(uint64_t(T) * D * sizeof(float));
        const uint64_t wd_bytes   = align_up(uint64_t(T) * sizeof(float));
        uint64_t off = alloc_ws_base(s, dest_bytes + loop_nax_direct_need(1u, 1u, T), slot);
        BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
        BufferView wd_buf   = scratch_slice(off, wd_bytes);   off += wd_bytes;
        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };

        attn_abi::RouterNormParams rp_mr = rp;
        rp_mr.T = T; rp_mr.row_offset = 0u; rp_mr.pad[0] = T;
        rp_mr.flags = (p.is_block_first ? 2u : 0u) | 4u | 1024u | (has_tree_conv ? 2048u : 0u);
        const BufferView bufs[12] = {
            safe_view(p.attn_proj), safe_view(p.attn_sconv_w), safe_view(p.attn_conv_ring),
            safe_view(p.blocks), safe_view(p.partial), safe_view(p.mlp_query), safe_view(p.mlp_norm_w),
            safe_view(p.out_attn_conv), safe_view(p.out_mlp_in),
            dest_f32, safe_view(p.msg_mlp), wd_buf,
        };
        s.dispatch_threadgroups(pso_mix_route_part_vec_, T, 1, 1, 192, 1, 1, bufs, 12, &rp_mr, sizeof(rp_mr));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        dispatch_ring_vec();
        encode_loop_blend_nax_direct(s, off, 1u, 1u, T, dest_f32, p.msg_mlp, wd_buf,
                                     &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget, nw1, ox1,
                                     /*route_after=*/true, &rp, p.router_w, p.router_bias,
                                     p.out_expert_ids, p.out_expert_wts);
        return;
    }

    const bool fuse_pair_nax = loop_nax && (T <= kLoopNaxChunkRows);
    rp.flags = (p.is_block_first ? 2u : 0u) |
               (p.looped_pass ? 4u : 0u) |
               (ring_in_part ? 16u : 0u) |
               (fuse_pair_nax ? 256u : 0u) |
               (has_tree_conv ? 2048u : 0u);

    const uint64_t dest_bytes = p.looped_pass ? align_up(uint64_t(T) * D * sizeof(float)) : 0;
    const uint64_t pre_pair_bytes = fuse_pair_nax ? align_up(uint64_t(T) * (2u * D) * sizeof(uint16_t)) : 0;
    const uint64_t loop_chunk_need = (p.looped_pass && !loop_par && !loop_nax)
        ? (align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t)) +
           align_up(uint64_t(kLoopBlendChunkRows) * 64u * sizeof(uint16_t)) +
           2u * align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float)))
        : 0;
    const uint64_t rt_need = (!p.exact_rows && T > 16u) ? align_up(uint64_t(T) * kNumExperts * sizeof(float)) : 0;
    const uint64_t extra_loop = loop_par ? loop_par_need(1u, T) : (loop_nax ? loop_nax_need(1u, T) : 0);
    uint64_t off = alloc_ws_base(s, dest_bytes + pre_pair_bytes + loop_chunk_need + extra_loop + rt_need, slot);

    BufferView dest_f32 = p.looped_pass ? scratch_slice(off, dest_bytes) : dummy_buf_.view();
    if (p.looped_pass) off += dest_bytes;

    BufferView pre_pair_buf = fuse_pair_nax ? scratch_slice(off, pre_pair_bytes) : dummy_buf_.view();
    if (fuse_pair_nax) off += pre_pair_bytes;

    const BufferView bufs[12] = {
        safe_view(p.attn_proj),
        safe_view(p.attn_sconv_w),
        safe_view(p.attn_conv_ring),
        safe_view(p.blocks),
        safe_view(p.partial),
        safe_view(p.mlp_query),
        safe_view(p.mlp_norm_w),
        safe_view(p.out_attn_conv),
        safe_view(p.out_mlp_in),
        dest_f32,
        safe_view(p.msg_mlp),
        pre_pair_buf,
    };
    s.dispatch_threadgroups(pso_mix_route_part_, T, 1, 1, 256, 1, 1, bufs, 12, &rp, sizeof(rp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    if (!ring_in_part) {
        attn_abi::ShortConvParams sp{};
        sp.T = T; sp.C = D; sp.K = kSConvKernel; sp.Rr = kConvRingRows; sp.pos0 = p.pos0;
        const uint32_t nrows = T - (T > sp.Rr ? T - sp.Rr : 0u);
        const BufferView rw_bufs[2] = { safe_view(p.attn_proj), safe_view(p.attn_conv_ring) };
        s.dispatch_threadgroups(pso_sconv_ring_write_, ceil_div(nrows * D, 256u), 1, 1,
                                256, 1, 1, rw_bufs, 2, &sp, sizeof(sp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    if (loop_nax) {
        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };
        encode_loop_blend_nax(s, off, 1u, 1u, T, dest_f32, p.msg_mlp, &p.ctrl_down, &p.ctrl_gain,
                              &p.ctrl_forget, nw1, ox1, fuse_pair_nax, pre_pair_buf);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (loop_par) {
        const BufferView nw1[1] = { p.mlp_norm_w };
        const BufferView ox1[1] = { p.out_mlp_in };
        encode_loop_blend_par(s, off, slot, 1u, 1u, T, dest_f32, p.msg_mlp, &p.ctrl_down, &p.ctrl_gain,
                              &p.ctrl_forget, nw1, ox1);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (p.looped_pass) {
        const uint32_t G_ctrl = 64u;
        const uint64_t pair_bytes = align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t));
        const uint64_t h_bytes    = align_up(uint64_t(kLoopBlendChunkRows) * G_ctrl * sizeof(uint16_t));
        const uint64_t gf_bytes   = align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float));
        BufferView pair_buf = scratch_slice(off, pair_bytes); off += pair_bytes;
        BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;
        BufferView gn_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;
        BufferView fg_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;

        for (uint32_t r0 = 0; r0 < T; r0 += kLoopBlendChunkRows) {
            const uint32_t bt = std::min(kLoopBlendChunkRows, T - r0);
            BufferView d_sub = dest_f32.slice(uint64_t(r0) * D * sizeof(float), uint64_t(bt) * D * sizeof(float));
            BufferView m_sub = safe_view(p.msg_mlp).slice(uint64_t(r0) * D * sizeof(float), uint64_t(bt) * D * sizeof(float));
            BufferView y_sub = safe_view(p.out_mlp_in).slice(uint64_t(r0) * D * sizeof(uint16_t), uint64_t(bt) * D * sizeof(uint16_t));

            attn_abi::AttnResParams lp{};
            lp.T = bt; lp.D = D; lp.S = 1u; lp.Sd = 1u; lp.G = G_ctrl;
            lp.q_down   = qk_u32(p.ctrl_down.quant_kind);
            lp.q_gain   = qk_u32(p.ctrl_gain.quant_kind);
            lp.q_forget = qk_u32(p.ctrl_forget.quant_kind);
            lp.n_rows_chunk = bt; lp.eps = kRmsNormEps; lp.src_eps = kSrcEps;

            const BufferView pb[3] = { d_sub, m_sub, pair_buf };
            s.dispatch_threadgroups(pso_loop_blend_pair_, bt, 1, 1, 256, 1, 1, pb, 3, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView db[4] = { pair_buf, safe_view(p.ctrl_down.data), safe_view(p.ctrl_down.scales), h_buf };
            s.dispatch_threadgroups(pso_loop_blend_down_, G_ctrl, bt, 1, 256, 1, 1, db, 4, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            if (!p.exact_rows && bt >= 16u && lp.q_gain == 0u && lp.q_forget == 0u) {
                const BufferView gfb[5] = { h_buf, safe_view(p.ctrl_gain.data), safe_view(p.ctrl_forget.data), gn_buf, fg_buf };
                s.dispatch_threadgroups(pso_loop_blend_gf_nax_, ceil_div(D, 64u), ceil_div(bt, 64u), 1,
                                        128, 1, 1, gfb, 5, &lp, sizeof(lp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView ynb[6] = { d_sub, m_sub, gn_buf, fg_buf, safe_view(p.mlp_norm_w), y_sub };
                s.dispatch_threadgroups(pso_loop_blend_yn_, bt, 1, 1, 256, 1, 1, ynb, 6, &lp, sizeof(lp));
            } else {
                const BufferView gnb[9] = {
                    d_sub, m_sub, h_buf, safe_view(p.ctrl_gain.data), safe_view(p.ctrl_gain.scales),
                    safe_view(p.ctrl_forget.data), safe_view(p.ctrl_forget.scales), safe_view(p.mlp_norm_w), y_sub,
                };
                s.dispatch_threadgroups(pso_loop_blend_gate_norm_, bt, 1, 1, 256, 1, 1, gnb, 9, &lp, sizeof(lp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }

    if (T <= 16u) {
        encode_route_par(s, slot, rp, T, p.out_mlp_in, p.router_w, p.router_bias, p.out_expert_ids,
                         p.out_expert_wts, BufferView{}, BufferView{}, false);
    } else if (p.exact_rows) {
        attn_abi::RouterNormParams rp_rt = rp;
        rp_rt.flags = 64u;
        const BufferView r_bufs[7] = {
            safe_view(p.out_mlp_in),
            safe_view(p.router_w),
            safe_view(p.router_bias),
            safe_view(p.out_expert_ids),
            safe_view(p.out_expert_wts),
            dummy_buf_.view(),
            dummy_buf_.view(),
        };
        s.dispatch_threadgroups(pso_route_f32_, T, 1, 1, 256, 1, 1, r_bufs, 7, &rp_rt, sizeof(rp_rt));
    } else {
        BufferView logits = scratch_slice(off, align_up(uint64_t(T) * kNumExperts * sizeof(float)));
        const BufferView lb[3] = { safe_view(p.out_mlp_in), safe_view(p.router_w), logits };
        const bool use_bm16 = (T < 32u);
        s.dispatch_threadgroups(use_bm16 ? pso_route_nax_logits_bm16_ : pso_route_nax_logits_,
                                ceil_div(kNumExperts, 64u), ceil_div(T, use_bm16 ? 16u : 64u), 1,
                                128, 1, 1, lb, 3, &rp, sizeof(rp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        const BufferView tb[4] = {
            logits, safe_view(p.router_bias), safe_view(p.out_expert_ids), safe_view(p.out_expert_wts),
        };
        s.dispatch_threadgroups(pso_route_topk_from_logits_, T, 1, 1, 32, 1, 1, tb, 4, &rp, sizeof(rp));
    }
}

void AttnDispatcher::encode_conv_next_mix_fused(MetalCommandStream& s, const ConvNextMixFusedDispatch& p) {
    const uint32_t T = p.num_rows;
    const uint32_t D = kHiddenSize;
    if (T == 0u) return;

    const uint32_t slot = next_ring_slot(s);
    const bool has_next_q = p.next_attn_q.valid();
    const uint32_t Q_next = !has_next_q ? 0u : ((p.next_is_full && !p.is_final_visit) ? 3u : 1u);
    const uint32_t S_next = (p.next_is_full || p.next_is_looped) && !p.is_final_visit ? 3u : 1u;
    const bool ring_in_part = (T <= 16u);

    const bool loop_nax = (p.next_is_looped && Q_next > 0u) &&
                          loop_nax_ok(S_next, T, p.exact_rows, p.ctrl_down, p.ctrl_gain, p.ctrl_forget);
    const bool loop_par = (p.next_is_looped && Q_next > 0u) && !loop_nax &&
                          loop_par_ok(S_next, T, p.ctrl_down, p.ctrl_gain, p.ctrl_forget);
    const bool use_v060 = v060_opt_ && (T > 16u) && (!p.exact_rows) &&
                          ((!p.next_is_looped) || (Q_next == 0u) || loop_nax);

    const bool has_tree_conv = tree_active_ && (T == tree_R_) && (T >= 2u);
    attn_abi::ConvNextParams cnp{};
    cnp.cp.T      = T;
    cnp.cp.C      = D;
    cnp.cp.K      = kSConvKernel;
    cnp.cp.Rr     = kConvRingRows;
    cnp.cp.pos0   = p.pos0;
    cnp.cp.flags  = (ring_in_part ? 1u : 0u) | (has_tree_conv ? 16u : 0u);
    cnp.cp.cscale = kConvScaleStatic;
    if (has_tree_conv) {
        for (uint32_t i = 0; i < 4u; ++i) cnp.cp.tree_parent[i] = tree_parent_pk_[i];
    }

    cnp.ap.T        = T;
    cnp.ap.D        = D;
    cnp.ap.N_blocks = p.num_blocks;
    cnp.ap.Q        = Q_next;
    cnp.ap.S        = S_next;
    cnp.ap.Sd       = Q_next;
    cnp.ap.eps      = kRmsNormEps;
    cnp.ap.src_eps  = kSrcEps;

    if (use_v060) {
        const bool ring_inline_v090 = v090_prefill_opt_ && (p.pos0 == 0u) && (!has_tree_conv);
        if (ring_inline_v090) cnp.cp.flags |= 1u;
        const auto dispatch_ring_vec = [&]() {
            if (ring_inline_v090) return;
            const uint32_t nrows = T - (T > cnp.cp.Rr ? T - cnp.cp.Rr : 0u);
            const BufferView rw_bufs[2] = { safe_view(p.moe_out), safe_view(p.mlp_conv_ring) };
            s.dispatch_threadgroups(pso_sconv_ring_write_vec_, ceil_div(nrows * (D >> 2u), 256u), 1, 1,
                                    256, 1, 1, rw_bufs, 2, &cnp.cp, sizeof(cnp.cp));
        };
        if (!loop_nax) {
            cnp.ap.T = T; cnp.ap.row_offset = 0u; cnp.ap.n_rows_chunk = T;
            cnp.ap.flags = (p.is_block_first ? 4u : 0u) |
                           (p.export_tap ? 16u : 0u) |
                           (p.is_final_visit ? 512u : 0u);
            const BufferView bufs[17] = {
                safe_view(p.moe_out), safe_view(p.mlp_sconv_w), safe_view(p.mlp_conv_ring),
                safe_view(p.attn_out), safe_view(p.blocks), safe_view(p.partial),
                safe_view(p.next_attn_q),
                safe_view(p.next_norm_w[0]), safe_view(p.next_norm_w[1]), safe_view(p.next_norm_w[2]),
                safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v),
                dummy_buf_.view(), safe_view(p.out_tap), safe_view(p.next_msgs_qkv), dummy_buf_.view(),
            };
            const uint32_t next_nb = p.num_blocks + (p.is_block_first ? 1u : 0u);
            const bool use_cm_v15 = v015_prefill_opt_ && v014_prefill_opt_ &&
                                    !has_tree_conv && (Q_next == 1u) &&
                                    (next_nb >= 3u && next_nb <= 4u) && (T >= 1024u);
            const MetalPipeline& pl_cm = use_cm_v15
                                             ? pso_conv_next_mix_v15_base_q1_
                                             : ((v014_prefill_opt_ && !has_tree_conv && (Q_next == 1u || Q_next == 3u))
                                                    ? ((Q_next == 1u) ? pso_conv_next_mix_v14_base_q1_
                                                                      : pso_conv_next_mix_v14_base_q3_)
                                                    : pso_conv_next_mix_vec_);
            s.dispatch_threadgroups(pl_cm, T, 1, 1, 192, 1, 1, bufs, 17, &cnp, sizeof(cnp));
            if (!ring_inline_v090) {
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                dispatch_ring_vec();
            }
            return;
        }
        if (v080_prefill_loop_opt_ && ((D & 63u) == 0u)) {
            const uint32_t cfg_bt = (Q_next > 1u) ? v080_chunk_s3_sd3_ : v080_chunk_s3_sd1_;
            const uint32_t v4_bt  = (v012_prefill_chunk_opt_ && cfg_bt == 2048u)
                ? ((T <= 2400u) ? T : std::min<uint32_t>(T, (ceil_div(T, ceil_div(T, 2400u)) + 63u) & ~63u))
                : std::min<uint32_t>(T, cfg_bt);
            const uint32_t d_rows = v080_chunk_pre_ ? v4_bt : T;
            const uint64_t dest_uh_b = align_up(uint64_t(Q_next) * d_rows * D * sizeof(uint16_t));
            const uint64_t inv_wd_b  = align_up(uint64_t(Q_next) * d_rows * sizeof(float));
            const uint64_t wl_b      = align_up(uint64_t(S_next) * 64u * D * sizeof(uint16_t));
            const uint64_t wr_b      = align_up(uint64_t(S_next) * 64u * D * sizeof(uint16_t));
            const uint64_t h_b       = align_up(uint64_t(S_next) * v4_bt * 64u * sizeof(uint16_t));
            const uint64_t ysc_b     = align_up(uint64_t(S_next) * v4_bt * sizeof(float));
            const uint64_t yh_b      = align_up(uint64_t(S_next) * v4_bt * D * sizeof(uint16_t));
            const uint64_t ssp_b     = align_up(uint64_t(S_next) * v4_bt * ceil_div(D, 64u) * sizeof(float));
            uint64_t off = alloc_ws_base(s, dest_uh_b + inv_wd_b + wl_b + wr_b + h_b + ysc_b + yh_b + ssp_b, slot);
            BufferView dest_uh  = scratch_slice(off, dest_uh_b); off += dest_uh_b;
            BufferView inv_wd   = scratch_slice(off, inv_wd_b);  off += inv_wd_b;
            BufferView w_l_half = scratch_slice(off, wl_b);      off += wl_b;
            BufferView w_r_bf   = scratch_slice(off, wr_b);      off += wr_b;
            BufferView h_buf    = scratch_slice(off, h_b);       off += h_b;
            BufferView y_sc     = scratch_slice(off, ysc_b);     off += ysc_b;
            BufferView y_half   = scratch_slice(off, yh_b);      off += yh_b;
            BufferView ss_part  = scratch_slice(off, ssp_b);     off += ssp_b;
            const BufferView out_streams[3] = { safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v) };
            auto dispatch_cm = [&](uint32_t r0, uint32_t bt, bool do_dq) {
                attn_abi::ConvNextParams cnp_c = cnp;
                cnp_c.ap.T = bt; cnp_c.ap.row_offset = r0; cnp_c.ap.n_rows_chunk = T;
                cnp_c.ap.flags = (p.is_block_first ? 4u : 0u) |
                                 (p.export_tap ? 16u : 0u) |
                                 128u | 1024u | 2048u |
                                 (p.is_final_visit ? 512u : 0u);
                const BufferView bufs[17] = {
                    safe_view(p.moe_out), safe_view(p.mlp_sconv_w), safe_view(p.mlp_conv_ring),
                    safe_view(p.attn_out), safe_view(p.blocks), safe_view(p.partial),
                    safe_view(p.next_attn_q),
                    safe_view(p.next_norm_w[0]), safe_view(p.next_norm_w[1]), safe_view(p.next_norm_w[2]),
                    safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v),
                    dest_uh, safe_view(p.out_tap), safe_view(p.next_msgs_qkv), inv_wd,
                };
                const uint32_t next_nb = p.num_blocks + (p.is_block_first ? 1u : 0u);
                const bool use_cm_loop_v16 = v016_prefill_opt_ && v015_prefill_opt_ && v014_prefill_opt_ && !has_tree_conv &&
                                             (Q_next == 1u || Q_next == 3u) && (next_nb <= 7u);
                const MetalPipeline& pl_cm_l = use_cm_loop_v16
                    ? ((Q_next == 1u) ? pso_conv_next_mix_v16_loop_q1_ : pso_conv_next_mix_v16_loop_q3_)
                    : pso_conv_next_mix_vec_;
                s.dispatch_threadgroups(pl_cm_l, bt, 1, 1, 192, 1, 1, bufs, 17, &cnp_c, sizeof(cnp_c));
                if (do_dq) encode_ctrl_down_dequant(s, S_next, p.ctrl_down, w_l_half, w_r_bf);
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            };
            if (!v080_chunk_pre_) {
                dispatch_cm(0u, T, true);
                dispatch_ring_vec();
            }
            for (uint32_t r0 = 0u; r0 < T; r0 += v4_bt) {
                if (r0 > 0u) s.stage_barrier(StageBarrier::DispatchToDispatch);
                const uint32_t bt = std::min<uint32_t>(v4_bt, T - r0);
                if (v080_chunk_pre_) {
                    dispatch_cm(r0, bt, r0 == 0u);
                    if (r0 + bt >= T) dispatch_ring_vec();
                }
                encode_loop_blend_nax_v4_chunk(s, S_next, Q_next, r0, bt, T, v080_chunk_pre_,
                                               dest_uh, inv_wd, p.next_msgs_qkv,
                                               w_l_half, w_r_bf,
                                               h_buf, y_sc, y_half, ss_part,
                                               p.ctrl_down, p.ctrl_gain, p.ctrl_forget,
                                               p.next_norm_w, out_streams);
            }
            return;
        }
        const uint64_t dest_bytes = align_up(uint64_t(Q_next) * T * D * sizeof(float));
        const uint64_t wd_bytes   = align_up(uint64_t(Q_next) * T * sizeof(float));
        uint64_t off = alloc_ws_base(s, dest_bytes + loop_nax_direct_need(S_next, Q_next, T), slot);
        BufferView dest_f32 = scratch_slice(off, dest_bytes); off += dest_bytes;
        BufferView wd_buf   = scratch_slice(off, wd_bytes);   off += wd_bytes;
        const BufferView out_streams[3] = { safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v) };

        attn_abi::ConvNextParams cnp_c = cnp;
        cnp_c.ap.T = T; cnp_c.ap.row_offset = 0u; cnp_c.ap.n_rows_chunk = T;
        cnp_c.ap.flags = (p.is_block_first ? 4u : 0u) |
                         (p.export_tap ? 16u : 0u) |
                         128u | 1024u |
                         (p.is_final_visit ? 512u : 0u);
        const BufferView bufs[17] = {
            safe_view(p.moe_out), safe_view(p.mlp_sconv_w), safe_view(p.mlp_conv_ring),
            safe_view(p.attn_out), safe_view(p.blocks), safe_view(p.partial),
            safe_view(p.next_attn_q),
            safe_view(p.next_norm_w[0]), safe_view(p.next_norm_w[1]), safe_view(p.next_norm_w[2]),
            safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v),
            dest_f32, safe_view(p.out_tap), safe_view(p.next_msgs_qkv), wd_buf,
        };
        s.dispatch_threadgroups(pso_conv_next_mix_vec_, T, 1, 1, 192, 1, 1, bufs, 17, &cnp_c, sizeof(cnp_c));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        dispatch_ring_vec();
        encode_loop_blend_nax_direct(s, off, S_next, Q_next, T, dest_f32, p.next_msgs_qkv, wd_buf,
                                     p.ctrl_down, p.ctrl_gain, p.ctrl_forget,
                                     p.next_norm_w, out_streams);
        return;
    }

    const bool fuse_pair_nax = loop_nax && (T <= kLoopNaxChunkRows);
    cnp.ap.flags    = (p.is_block_first ? 4u : 0u) |
                      (p.export_tap ? 16u : 0u) |
                      (fuse_pair_nax ? 32u : 0u) |
                      (p.next_is_looped ? 128u : 0u) |
                      (p.is_final_visit ? 512u : 0u);

    const uint64_t dest_bytes = (p.next_is_looped && Q_next > 0u)
        ? align_up(uint64_t(Q_next) * T * D * sizeof(float)) : 0;
    const uint64_t pre_pair_bytes = fuse_pair_nax ? align_up(uint64_t(S_next) * T * (2u * D) * sizeof(uint16_t)) : 0;
    const uint64_t loop_chunk_need = ((p.next_is_looped && Q_next > 0u) && !loop_par && !loop_nax)
        ? (align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t)) +
           align_up(uint64_t(kLoopBlendChunkRows) * 64u * sizeof(uint16_t)) +
           2u * align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float)))
        : 0;
    const uint64_t extra_loop = loop_par ? loop_par_need(S_next, T) : (loop_nax ? loop_nax_need(S_next, T) : 0);
    uint64_t off = alloc_ws_base(s, dest_bytes + pre_pair_bytes + loop_chunk_need + extra_loop, slot);
    BufferView dest_f32 = (dest_bytes > 0) ? scratch_slice(off, dest_bytes) : dummy_buf_.view();
    if (dest_bytes > 0) off += dest_bytes;

    BufferView pre_pair_buf = fuse_pair_nax ? scratch_slice(off, pre_pair_bytes) : dummy_buf_.view();
    if (fuse_pair_nax) off += pre_pair_bytes;

    const BufferView bufs[17] = {
        safe_view(p.moe_out),
        safe_view(p.mlp_sconv_w),
        safe_view(p.mlp_conv_ring),
        safe_view(p.attn_out),
        safe_view(p.blocks),
        safe_view(p.partial),
        safe_view(p.next_attn_q),
        safe_view(p.next_norm_w[0]),
        safe_view(p.next_norm_w[1]),
        safe_view(p.next_norm_w[2]),
        safe_view(p.out_x_q),
        safe_view(p.out_x_k),
        safe_view(p.out_x_v),
        dest_f32,
        safe_view(p.out_tap),
        safe_view(p.next_msgs_qkv),
        pre_pair_buf,
    };
    s.dispatch_threadgroups(pso_conv_next_mix_fused_, T, 1, 1, 256, 1, 1, bufs, 17, &cnp, sizeof(cnp));

    const bool has_followup = (!ring_in_part) || loop_par || loop_nax || (p.next_is_looped && Q_next > 0u);
    if (!has_followup) return;
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    if (!ring_in_part) {
        const uint32_t nrows = T - (T > cnp.cp.Rr ? T - cnp.cp.Rr : 0u);
        const BufferView rw_bufs[2] = { safe_view(p.moe_out), safe_view(p.mlp_conv_ring) };
        s.dispatch_threadgroups(pso_sconv_ring_write_, ceil_div(nrows * D, 256u), 1, 1,
                                256, 1, 1, rw_bufs, 2, &cnp.cp, sizeof(cnp.cp));
        if (loop_par || loop_nax || (p.next_is_looped && Q_next > 0u)) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }

    if (loop_par) {
        const BufferView out_streams[3] = { safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v) };
        encode_loop_blend_par(s, off, slot, S_next, Q_next, T, dest_f32, p.next_msgs_qkv, p.ctrl_down, p.ctrl_gain,
                              p.ctrl_forget, p.next_norm_w, out_streams);
    } else if (loop_nax) {
        const BufferView out_streams[3] = { safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v) };
        encode_loop_blend_nax(s, off, S_next, Q_next, T, dest_f32, p.next_msgs_qkv, p.ctrl_down, p.ctrl_gain,
                              p.ctrl_forget, p.next_norm_w, out_streams, fuse_pair_nax, pre_pair_buf);
    } else if (p.next_is_looped && Q_next > 0u) {
        BufferView out_streams[3] = { safe_view(p.out_x_q), safe_view(p.out_x_k), safe_view(p.out_x_v) };
        const uint32_t G_ctrl = 64u;
        const uint64_t pair_bytes = align_up(uint64_t(kLoopBlendChunkRows) * (2u * D) * sizeof(uint16_t));
        const uint64_t h_bytes    = align_up(uint64_t(kLoopBlendChunkRows) * G_ctrl * sizeof(uint16_t));
        const uint64_t gf_bytes   = align_up(uint64_t(kLoopBlendChunkRows) * D * sizeof(float));
        BufferView pair_buf = scratch_slice(off, pair_bytes); off += pair_bytes;
        BufferView h_buf    = scratch_slice(off, h_bytes);    off += h_bytes;
        BufferView gn_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;
        BufferView fg_buf   = scratch_slice(off, gf_bytes);   off += gf_bytes;

        for (uint32_t r0 = 0; r0 < T; r0 += kLoopBlendChunkRows) {
            const uint32_t bt = std::min(kLoopBlendChunkRows, T - r0);
            for (uint32_t st = 0; st < S_next; ++st) {
                if (r0 > 0 || st > 0) s.stage_barrier(StageBarrier::DispatchToDispatch);
                const uint32_t ds = (Q_next == 1u) ? 0u : st;
                BufferView d_sub = dest_f32.slice((uint64_t(ds) * T + r0) * D * sizeof(float),
                                                  uint64_t(bt) * D * sizeof(float));
                BufferView m_sub = safe_view(p.next_msgs_qkv).slice((uint64_t(st) * T + r0) * D * sizeof(float),
                                                                    uint64_t(bt) * D * sizeof(float));
                BufferView x_sub = out_streams[st].slice(uint64_t(r0) * D * sizeof(uint16_t),
                                                         uint64_t(bt) * D * sizeof(uint16_t));

                attn_abi::AttnResParams lp{};
                lp.T = bt; lp.D = D; lp.S = 1u; lp.Sd = 1u; lp.G = G_ctrl;
                lp.q_down   = qk_u32(p.ctrl_down[st].quant_kind);
                lp.q_gain   = qk_u32(p.ctrl_gain[st].quant_kind);
                lp.q_forget = qk_u32(p.ctrl_forget[st].quant_kind);
                lp.n_rows_chunk = bt; lp.eps = kRmsNormEps; lp.src_eps = kSrcEps;

                const BufferView pb[3] = { d_sub, m_sub, pair_buf };
                s.dispatch_threadgroups(pso_loop_blend_pair_, bt, 1, 1, 256, 1, 1, pb, 3, &lp, sizeof(lp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                const BufferView db[4] = {
                    pair_buf, safe_view(p.ctrl_down[st].data), safe_view(p.ctrl_down[st].scales), h_buf,
                };
                s.dispatch_threadgroups(pso_loop_blend_down_, G_ctrl, bt, 1, 256, 1, 1, db, 4, &lp, sizeof(lp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                if (!p.exact_rows && bt >= 16u && lp.q_gain == 0u && lp.q_forget == 0u) {
                    const BufferView gfb[5] = {
                        h_buf, safe_view(p.ctrl_gain[st].data), safe_view(p.ctrl_forget[st].data), gn_buf, fg_buf,
                    };
                    s.dispatch_threadgroups(pso_loop_blend_gf_nax_, ceil_div(D, 64u), ceil_div(bt, 64u), 1,
                                            128, 1, 1, gfb, 5, &lp, sizeof(lp));
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    const BufferView ynb[6] = {
                        d_sub, m_sub, gn_buf, fg_buf, safe_view(p.next_norm_w[st]), x_sub,
                    };
                    s.dispatch_threadgroups(pso_loop_blend_yn_, bt, 1, 1, 256, 1, 1, ynb, 6, &lp, sizeof(lp));
                } else {
                    const BufferView gnb[9] = {
                        d_sub, m_sub, h_buf, safe_view(p.ctrl_gain[st].data), safe_view(p.ctrl_gain[st].scales),
                        safe_view(p.ctrl_forget[st].data), safe_view(p.ctrl_forget[st].scales),
                        safe_view(p.next_norm_w[st]), x_sub,
                    };
                    s.dispatch_threadgroups(pso_loop_blend_gate_norm_, bt, 1, 1, 256, 1, 1, gnb, 9, &lp, sizeof(lp));
                }
            }
        }
    }
}

} // namespace dynamo::inkling2

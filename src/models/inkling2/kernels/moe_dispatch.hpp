#pragma once

// src/models/inkling2/kernels/moe_dispatch.hpp — Module 2 (`kernels-moe-gemm`) Pure-C++20 Dispatcher
// Composed into the concrete `KernelRegistry` by Worker 4 (`model-and-dspark`) per #37.
// Zero Objective-C leakage: safe to include from pure `.cpp` translation units.
// M1: moved verbatim into `namespace dynamo::inkling2` (pure move; no numeric/dispatch-order changes).

#include "inkling2_kernels.hpp"

#include "dynamo/kernels.hpp"

namespace dynamo::inkling2 {

class MoeDispatcher {
public:
    MoeDispatcher() = default;
    ~MoeDispatcher() = default;

    MoeDispatcher(const MoeDispatcher&) = delete;
    MoeDispatcher& operator=(const MoeDispatcher&) = delete;

    Status init(MetalDevice& device);

    // Phase 10 zero-frozen-edit tree topology ABI (R=2..16):
    void set_tree_topology(const int8_t parent[16],
                           const uint32_t pos_lane[16],
                           const uint32_t ancestor_mask[16],
                           uint32_t R);
    void clear_tree_topology();

    // Core 6 `KernelRegistry` methods owned by Module 2 (`kernels-moe-gemm`):
    void encode_in_proj(MetalCommandStream& s, const InProjDispatch& p);
    void encode_wo_proj(MetalCommandStream& s, const WoProjDispatch& p);
    void encode_moe(MetalCommandStream& s, const MoeExpertDispatch& p);
    void encode_moe_fused_tail(MetalCommandStream& s, const MoeFusedTailDispatch& p);
    void encode_head_screen_greedy(MetalCommandStream& s, const HeadScreenDispatch& p);
    void encode_lm_head_full(MetalCommandStream& s, const LmHeadFullDispatch& p);

    // Reusable single-matrix GEMV / NAX GEMM dispatcher (used for wo_ud, wr, sink, controllers):
    void encode_dense_linear(MetalCommandStream& s,
                             const QuantWeightView& w,
                             const BufferView& x,
                             const BufferView& gate,
                             const BufferView& y,
                             uint32_t num_rows,
                             bool f32_out,
                             bool fuse_gate,
                             bool exact_rows);

    // Opt-in range-guarded (`<= 65504`) `half` NAX FP8 GEMM path:
    void encode_half_fp8_nax(MetalCommandStream& s,
                             const QuantWeightView& w_fp8,
                             const BufferView& x_bf16,
                             const BufferView& scratch_half_x,
                             const BufferView& y,
                             uint32_t num_rows,
                             bool f32_out);

    // Optional R=17..32 routing override for paired within-process ABBA benchmarking (0 = Auto):
    enum class R32MoeMode : int {
        Auto       = 0,
        Union32R8  = 1,
        Union32R4  = 2,
        Union32W4  = 3,
        NaxM16     = 4,
        NaxM32     = 5,
        NaxFastM32 = 6,
        MxF16M32   = 7,
        NaxF16M16  = 8,
        NaxF16M32  = 9,
        NaxF16M64  = 10,
        NaxF16M64H = 11,
    };
    enum class R32DenseMode : int {
        Auto    = 0,
        Legacy  = 1,
        M32Bn32 = 2,
    };
    enum class R64MoeMode : int {
        Auto       = 0,
        Union64R4  = 1,
        Union64R8  = 2,
        Union64W4  = 3,
        Union64W8  = 4,
        NaxM32     = 5,
        NaxFastM32 = 6,
        NaxM64     = 7,
        NaxF16M64  = 8,
        MxF16M32   = 9,
        MxF16M64   = 10,
        NaxDgM64   = 11,
        NaxF16M16  = 12,
        NaxF16M32  = 13,
        NaxF16M64H = 14,
    };
    enum class R64DenseMode : int {
        Auto          = 0,
        Bm64          = 1,
        Bm32x2        = 2,
        HalfFp8       = 3,
        M64Bn32       = 4, // v0.10.0: 4-SG BM=64 BN=32 BK=64 M-split (16 SGs/core, 1x weight read, 1 disp!)
        M32_4sg       = 5, // v0.10.0: 4-SG BM=32 BN=32 BK=64 2M x 2K-split (16 SGs/core!)
    };
    enum class PrefillMoeMode : int {
        Auto          = 0,
        Bf16M96       = 1,
        Bf16M128      = 2,
        F16M64        = 3,
        F16M96        = 4,
        F16M128       = 5,
        MxF16M96      = 6,
        MxF16M128     = 7,
        Bf16M128Swz        = 8,  // v0.11.0: BF16 BM=128 BN=64 BK=64 DB XOR-swz64 (bit-exact vs Bf16M128!)
        MxDgM128           = 9,  // v0.11.0: Direct-gather BM=128 BN=64 BK=64 DB XOR-swz64 MXFP8 (0 gather_x, 192d!)
        MxDgM128Alu        = 10, // v0.14.0: MXFP8 BM=128 swz64 0-LUT half2 bit-math (0-bit-diff vs MxDgM128!)
    };
    enum class Nvfp4DenseMode : int {
        Auto             = 0,
        Legacy64         = 1,
        Pipe64x64K32     = 2,
        DqBf64x64        = 3,
        DqBf128x64       = 4,
        DqBf64x128       = 5,
        DqBf128x128      = 6,
        SplitDqBf128x128 = 7, // v0.11.0: fused w_main+w_r+w_sink+w_kvt concurrent dequant + 1-disp 128x128 BF16 NAX!
        V014Direct128x64 = 8, // v0.14.0: 1-disp direct on-the-fly dequant BM=128 BN=64 BK=64 DB swz64 (0 W_dq DRAM, T=512..1024!)
        V015DqBf64x128Ps = 9, // v0.15.0: flat-gid pre-scaled W_dq + 0-B TG 4-SG 64x128 BF16 NAX (`wo_proj`)
        V017Sb8K128      = 10,// v0.17.0: 8-SG 8 KiB SB XOR-swz128 BN=32 BK=128 (`wo_proj` 1.15-1.47x cold!)
    };
    enum class ExactDenseMode : int {
        Auto          = 0,
        Legacy        = 1,
        Fast          = 2,
        V012          = 3, // v0.12.0: P=1 zero-TG zero-barrier hoisted-f4 1-step-prefetch + fused split/aux FP8
        V012Tg64      = 4, // v0.12.0: 64T NVFP4 / 256T FP8-P12 variant for ABBA tuning
        V013TgGate    = 5, // v0.13.0: 1-disp 48d R=1 wo_proj (TG-shared gated X + prefetch) + v012_m1 on R=1!
        V014Lut       = 6, // v0.14.0: 1 KiB half2 E2M1 + 1 KiB E4M3 LUT exact NVFP4 dense (0-bit-diff!)
    };
    enum class R8MoeMode : int {
        Auto          = 0,
        Legacy        = 1,
        ZtgAutoSplit  = 2,
        ZtgNoSplit    = 3,
        ZtgForceW4    = 4,
        V012NoSplit   = 5, // v0.12.0: 0-TG 0-barrier 1-step-prefetch hoisted-f4 MAX_W=8 (98d, 0-bit-diff!)
        V012W4        = 6, // v0.12.0: 0-TG 0-barrier 1-step-prefetch hoisted-f4 MAX_W=4 (145d, 0-bit-diff!)
        V012Auto      = 7, // v0.12.0: 0-TG 0-barrier + auto u_raw<=20 split (0-bit-diff!)
        V013NoSplitR4 = 8, // v0.13.0: 98d lean-reg branchless exact-Q (Q=1..4) on prebuilt union (0 split disp, 0-bit-diff!)
        V014H4LutR4   = 9, // v0.14.0: 98d simultaneous half4 + 1 KiB LUT MAX_W=4 (0-bit-diff!)
        V015H4LutR6   = 10,// v0.15.0: 98d simultaneous half4 + 1 KiB LUT MAX_W=6 (`R=4..6`, 0-bit-diff!)
        V016H4LutR8   = 11,// v0.16.0: 98d simultaneous half4 + 1 KiB LUT MAX_W=8 (`R=7..8`, 0-bit-diff!)
    };
    enum class Exl3PrefillMode : int {
        Auto               = 0,
        M64                = 1,
        M64Fast            = 2,
        M128N64K64         = 3, // v0.11.0: 8-SG BM=128 BN=64 BK=64 (288d, 0-bit-diff vs M64Fast!)
        M128Fused          = 4, // v0.12.0: fused prep + 2x64 BN=128 gu+Had128+SiTU+Had128 (192d, 0-bit-diff vs M128N64K64!)
        M128N64FusedP      = 5, // v0.12.0: fused prep + M128N64K64 (240d, isolates fused prep!)
        M128N64Ovl         = 6, // v0.12.0: fused prep + ALU/NAX decode-overlap M128N64K64 (240d, 0-bit-diff!)
        M128N64OvlGx8      = 7, // v0.13.0: M128N64Ovl + LPT + gx_swz=8 (closes prefill gap to NVFP4!)
        V014M128N64Fc      = 8, // v0.14.0: 192d 2-TG self-resetting gu_fc + dn_ovl + LPT + gx=8 (0-bit-diff!)
    };
    enum class Exl3BatchMode : int {
        Auto            = 0,
        Legacy          = 1,
        UnionOpt        = 2, // 8-SG + opt w2 + had128_vec + w4 split (0-bit-diff R=2..64!)
        M64fHybR4       = 3, // BM=64, NSG=8, BK=32, REG_CUT=4 (240d — v0.8.0!)
        M64fPure        = 4, // BM=64, NSG=8, BK=32, REG_CUT=0 (240d pure DB NAX!)
        UnionPrep145    = 5, // v0.10.0: R=1 fused had128 (96d), R=2..16 fused prep_had128_union w4 (145d, 0-bit-diff!)
        UnionFhadOff    = 6, // v0.9.0 baseline: separate had128_vec + build_union (for ABBA!)
        M64fHybFusedR4  = 7, // v0.12.0: fused prep + BM=64 hyb REG_CUT=4 (192d, 0-bit-diff vs M64fHybR4!)
        M64fHybFusedR3  = 8, // v0.12.0: fused prep + BM=64 hyb REG_CUT=3 (192d, +2-6% on R=10..24 Zipf!)
        M64fPureFused   = 9, // v0.12.0: fused prep + BM=64 pure NAX REG_CUT=0 (192d!)
        V013Bn64x2R3G8  = 10,// v0.13.0: 36-TG/expert 4-SG BN=64 8KiB DB SWZ32 gu+dn + LPT + gx=8, RC=3 (+21-35%!)
        V013UnionInd98  = 11,// v0.13.0: 98d prebuilt indirect union EXL3 (`R=5..8`, 0 prep_had128, 0-bit-diff!)
        V014Bn64M32     = 12,// v0.14.0: 16-acc BM=32 BN=64 8KiB DB SWZ32 + LPT RC=3 + gx=8 (R=10..34, 4 TGs/core!)
        V015Sb4M64R2    = 13,// v0.15.0: 4 KiB SB (32/32 SGs/core!) BM=64 RC=2 + LPT + gx=8 (`R=10..64` in v0.16!)
    };
    enum class Fp8DenseMode : int {
        Auto        = 0,
        Legacy      = 1, // v0.8.0 schedule
        Half16x32   = 2, // v0.9.0: zero-padded static-slice half x fp8_e4m3 (BM=16, BN=32, 2 SG)
        Half64x32   = 3, // v0.9.0: zero-padded static-slice half x fp8_e4m3 (BM=64, BN=32, 4 SG)
        Half64x64   = 4, // v0.9.0: zero-padded static-slice half x fp8_e4m3 (BM=64, BN=64, 4 SG + swz)
        Half128x64  = 5, // v0.9.0: zero-padded static-slice half x fp8_e4m3 (BM=128, BN=64, 8 SG + swz)
        M64Bn32     = 6, // v0.10.0: 1-dispatch 4-SG BM=64 BN=32 BK=64 M-split (0 casts, 16 SGs/core!)
        M32_4sg     = 7, // v0.10.0: 4-SG BM=32 BN=32 BK=64 2M x 2K-split (0 casts, 16 SGs/core!)
        DqBf128x64       = 8,  // v0.10.0: FP8->BF16 dequant + zero-TG 128x64 BF16 NAX (exact smode=3!)
        DqBf128x128      = 9,  // v0.10.0: FP8->BF16 dequant + zero-TG 128x128 BF16 NAX (exact smode=3!)
        SplitDqBf128x128 = 10, // v0.11.0: 1-disp split FP8->BF16 dequant + 1-disp 128x128 BF16 NAX (2 disp/layer!)
        Half128x128      = 11, // v0.12.0: zero-TG, zero-dequant 128x128 `half x fp8_e4m3` NAX + fused aux (3 disp/layer!)
        V017Sb8K128      = 12, // v0.17.0: 8-SG 8 KiB SB XOR-swz128 BN=32 BK=128 (`wo_proj` R=5..16, `w_r` R=5..32)
    };
    enum class P12DenseMode : int {
        Auto        = 0,
        Legacy      = 1, // v0.8.0 schedule
        M16         = 2, // v0.9.0: coalesced 8-lane/row + monotonic escape BM=16 BN=32 P12 NAX
        M32v2       = 3, // v0.9.0: coalesced 8-lane/row + monotonic escape BM=32 BN=32 P12 NAX
        DqBf64x64   = 4, // v0.9.0: lossless P12->BF16 dequant + zero-TG 64x64 BF16 NAX
        DqBf128x64  = 5, // v0.9.0: lossless P12->BF16 dequant + zero-TG 128x64 BF16 NAX
        DqBf64x128  = 6, // v0.9.0: lossless P12->BF16 dequant + zero-TG 64x128 BF16 NAX
        DqBf128x128 = 7, // v0.9.0: lossless P12->BF16 dequant + zero-TG 128x128 BF16 NAX
        M32_4sg     = 8, // v0.10.0: 4-SG 2M x 2K-split BM=32 BN=32 BK=64 (16 SGs/core!)
        M64_4sg     = 9, // v0.10.0: 4-SG M-split BM=64 BN=32 BK=64 (1x weight read, 16 SGs/core!)
        V015DqBf64x128Ps = 10, // v0.15.0: lossless P12->BF16 + 0-B TG 4-SG 64x128 BF16 NAX!
        V016Sb4K64       = 11, // v0.16.0: 4-SG 4 KiB SB XOR-swz64 BN=32 BK=64 (32/32 SGs/core!) + hoisted escape
        V016Db8K64       = 12, // v0.16.0: 4-SG 8 KiB DB XOR-swz64 BN=32 BK=64 (1 barrier/step + ovl) + hoisted escape
        V016Sb8K128      = 13, // v0.16.0: 8-SG 8 KiB SB XOR-swz128 BN=32 BK=128 (32/32 SGs/core + 128B CL!)
    };
    enum class MxBatchMode : int {
        Auto              = 0,
        Legacy            = 1, // v0.8.0 schedule (Union32/64 <=52, NaxM32 53..64)
        HybR4             = 2, // v0.9.0/v0.10.0: single-dispatch BM=64 MXFP8 Hyb (Q-spec FP32 reg-GEMV RC=4 + HW FP8 NAX!)
        UnionOpt          = 3, // v0.9.0: 0-bit-diff 4 KiB hoisted-unpack + 1-step-prefetch Union/Union32 (R=2..32!)
        UnionOptW4        = 4, // v0.9.0: UnionOpt + w4 union split on R=2..32 (0-bit-diff!)
        V013DgM32Fc       = 5, // v0.13.0: 144d direct-gather BM=32 swz32 + fused last-TG combine!
        V015MxSb4Opt      = 6, // v0.15.0: 4 KiB SB (32/32 SGs/core!) non-coherent ALU + 2Kx2N + float2 RC=4 + LPT BM=64
    };
    enum class NvF16BatchMode : int {
        Auto       = 0,
        LegacyAuto = 1, // v0.7.0 schedule (`f16_m16` R=25..40, `f16_m64_hyb` else)
        LegacyM16  = 2,
        LegacyM32  = 3,
        LegacyM64H = 4,
        M64R4v2    = 5, // v0.8.0: BM=64, BN=64, 4 SG, lean exact-FP32 lg8/lg4 REG_CUT=4 + vec stores
        M64R6v3    = 6, // v0.9.0: single-dispatch exact-FP32 LUT reg-GEMV (RC=6) + LUT-decode BK=64 NAX!
        M64R6v4    = 7, // v0.11.0: fused prep (exact gx_hi) + RC=6 anti-FTZ LUT reg-GEMV + XOR-swz64 BK=64 DB LUT NAX (0-bit-diff vs M64R6v3)!
        UnionForce = 8, // Force Union path for paired ABBA comparison
        V013R6Sb8Adp = 9,  // v0.13.0: 8KiB SB64 (16 SGs/core!) + adaptive gx + 3-bucket LPT!
        V015Sb8L4    = 10, // v0.15.0: 8KiB SB64 + adaptive gx + LPT w/ REG_CUT=4 (`R=10..64`)
    };
    enum class R1MoeMode : int {
        Auto          = 0,
        Legacy        = 1,
        NvZtg128      = 2, // NVFP4 R=1: 0 TG-SRAM + 1-step prefetch (`w13_r1_ztg128` 128T + `w2_r1_ztg`), 0-bit-diff!
        NvV013P1      = 3, // v0.13.0 NVFP4 R=1: hoisted aligned P=1 128T + hoisted w2_r1_v013, 0-bit-diff!
        NvV014H4Lut   = 4, // v0.14.0 NVFP4 R=1: half4 1KiB LUT P=1/P=2 128T (0-bit-diff!)
    };
    enum class V013DenseMode : int {
        Auto             = 0,
        Legacy           = 1, // v0.12.0 baseline
        V013Prefill2d    = 2, // 2d/visit NVFP4 prefill in_proj (fused nv+fp8 dq + SplitDqBf128x128)
        LmHead16x32      = 3,
        LmHead32x32      = 4,
        LmHead64x64      = 5,
        LmHead16x64      = 6,  // v0.15.0: m_pad=48 + swz_log=3 (`R=33..48`)
        LmHead48x32w3    = 7,  // v0.17.0: single-pass grid_y=1 BM=48 BN=32 NSG=3 (1.16-1.27x at R=33..48!)
    };
    enum class HeadScreenMode : int {
        Auto    = 0,
        Legacy  = 1,
        V013Sh  = 2, // 256T RS=4 s_h + 1x bf_unpack + 1-step uint2 prefetch (0-bit-diff!)
    };
    void set_r32_moe_mode(R32MoeMode mode) { r32_moe_mode_ = mode; }
    void set_r32_dense_mode(R32DenseMode mode) { r32_dense_mode_ = mode; }
    void set_r64_moe_mode(R64MoeMode mode) { r64_moe_mode_ = mode; }
    void set_r64_dense_mode(R64DenseMode mode) { r64_dense_mode_ = mode; }
    void set_prefill_moe_mode(PrefillMoeMode mode) { prefill_moe_mode_ = mode; }
    void set_nvfp4_dense_mode(Nvfp4DenseMode mode) { nvfp4_dense_mode_ = mode; }
    void set_exact_dense_mode(ExactDenseMode mode) { exact_dense_mode_ = mode; }
    void set_r8_moe_mode(R8MoeMode mode) { r8_moe_mode_ = mode; }
    void set_exl3_prefill_mode(Exl3PrefillMode mode) { exl3_prefill_mode_ = mode; }
    void set_exl3_batch_mode(Exl3BatchMode mode) { exl3_batch_mode_ = mode; }
    void set_fp8_dense_mode(Fp8DenseMode mode) { fp8_dense_mode_ = mode; }
    void set_p12_dense_mode(P12DenseMode mode) { p12_dense_mode_ = mode; }
    void set_mx_batch_mode(MxBatchMode mode) { mx_batch_mode_ = mode; }
    void set_nv_f16_batch_mode(NvF16BatchMode mode) { nv_f16_batch_mode_ = mode; }
    void set_r1_moe_mode(R1MoeMode mode) { r1_moe_mode_ = mode; }
    void set_v013_dense_mode(V013DenseMode mode) { v013_dense_mode_ = mode; }
    void set_head_screen_mode(HeadScreenMode mode) { head_screen_mode_ = mode; }
    void set_dense_swz_log(uint32_t swz_log) { dense_swz_log_ = swz_log; }
    void set_exl3_gx_override(uint32_t gx) { exl3_gx_ov_ = gx; }
    void set_moe_gx_override(uint32_t gx) { moe_gx_ov_ = gx; }
    void set_moe_lpt_override(int lpt) { moe_lpt_ov_ = lpt; }
    void set_v015_combine_override(int v) { v015_combine_ov_ = v; }
    void set_allow_dense_half_fp8(bool allow) { allow_dense_half_fp8_ = allow; }
    bool allow_dense_half_fp8() const { return allow_dense_half_fp8_; }

private:
    bool alloc_nax_scratch(MetalCommandStream& s,
                           uint64_t x_bytes,
                           uint64_t sc_bytes,
                           BufferView* out_x,
                           BufferView* out_sc);

    bool initialized_ = false;
    uint32_t aux_ring_idx_ = 0;
    uint64_t nax_x_off_    = 0;
    uint64_t nax_scale_off_ = 0;

    // Persistent internal scratch buffers allocated once at `init()` (zero runtime allocs!):
    MetalBuffer screen_logits_buf_; // 12.5 MiB F32 scratch for HeadScreen Stage 1 (R <= 16) & fallback
    MetalBuffer moe_aux_buf_;       // 5 MiB internal union (R<=16/32/64)/grouping/HeadScreen ring workspace
    MetalBuffer nax_x_buf_;         // 64 MiB bumping ring for range-guarded `half` / pre-gated BF16 NAX inputs
    MetalBuffer nax_scale_buf_;     // 1 MiB bumping ring for lossless `2^k` per-row scales (up to T=32768)
    MetalBuffer dummy_buf_;         // 256 B resident zero buffer for optional bindings

    // MoE pipelines (`nvfp4_moe.metal` & `mxfp8_moe.metal`)
    MetalPipeline p_moe_build_union_;
    MetalPipeline p_moe_build_union32_;
    MetalPipeline p_moe_build_union64_;
    MetalPipeline p_moe_split_union_w4_;
    MetalPipeline p_moe_group_pairs_;
    MetalPipeline p_moe_gather_x_sorted_;
    MetalPipeline p_moe_gather_x_sorted_f16_;
    MetalPipeline p_moe_gather_tail_;
    MetalPipeline p_moe_combine_prefill_, p_moe_combine_prefill_v015_;

    MetalPipeline p_nv_w13_r1_, p_nv_w13_r1_ztg128_;
    MetalPipeline p_nv_w2_r1_,  p_nv_w2_r1_ztg_;
    MetalPipeline p_nv_w13_r1_v013_p1_, p_nv_w2_r1_v013_;
    MetalPipeline p_nv_w13_union_v013_r4_, p_nv_w2_union_v013_r4_;
    MetalPipeline p_nv_w13_r1_v014_h4lut_,        p_nv_w2_r1_v014_h4lut_;
    MetalPipeline p_nv_w13_union_v014_h4lut_r4_,  p_nv_w2_union_v014_h4lut_r4_;
    MetalPipeline p_nv_w13_union_v015_h4lut_r6_,  p_nv_w2_union_v015_h4lut_r6_;
    MetalPipeline p_nv_w13_union_r4_;
    MetalPipeline p_nv_w13_union_r8_;
    MetalPipeline p_nv_w13_union_;
    MetalPipeline p_nv_w2_union_r4_;
    MetalPipeline p_nv_w2_union_r8_;
    MetalPipeline p_nv_w2_union_;
    MetalPipeline p_nv_w13_union_ztg_r4_, p_nv_w13_union_ztg_r8_;
    MetalPipeline p_nv_w2_union_ztg_r4_,  p_nv_w2_union_ztg_r8_;
    MetalPipeline p_nv_w13_union_v012_r4_, p_nv_w13_union_v012_r8_;
    MetalPipeline p_nv_w2_union_v012_r4_,  p_nv_w2_union_v012_r8_;
    MetalPipeline p_nv_w13_union32_r4_, p_nv_w13_union32_r8_;
    MetalPipeline p_nv_w2_union32_r4_,  p_nv_w2_union32_r8_;
    MetalPipeline p_nv_w13_union64_r4_, p_nv_w13_union64_r8_;
    MetalPipeline p_nv_w2_union64_r4_,  p_nv_w2_union64_r8_;
    MetalPipeline p_nv_w2_tail_mr_;
    MetalPipeline p_nv_nax_gu_16_, p_nv_nax_gu_, p_nv_nax_gu_64_;
    MetalPipeline p_nv_nax_dn_16_, p_nv_nax_dn_, p_nv_nax_dn_64_;

    MetalPipeline p_mx_w13_r1_;
    MetalPipeline p_mx_w2_r1_;
    MetalPipeline p_mx_w13_union_r4_;
    MetalPipeline p_mx_w13_union_r8_;
    MetalPipeline p_mx_w13_union_;
    MetalPipeline p_mx_w2_union_r4_;
    MetalPipeline p_mx_w2_union_r8_;
    MetalPipeline p_mx_w2_union_;
    MetalPipeline p_mx_w13_union32_r4_, p_mx_w13_union32_r8_;
    MetalPipeline p_mx_w2_union32_r4_,  p_mx_w2_union32_r8_;
    MetalPipeline p_mx_w13_union_opt_r4_,   p_mx_w2_union_opt_r4_;
    MetalPipeline p_mx_w13_union32_opt_r4_, p_mx_w2_union32_opt_r4_;
    MetalPipeline p_mx_w13_union64_r4_, p_mx_w13_union64_r8_;
    MetalPipeline p_mx_w2_union64_r4_,  p_mx_w2_union64_r8_;
    MetalPipeline p_mx_w2_tail_mr_;
    MetalPipeline p_mx_nax_gu_16_, p_mx_nax_gu_, p_mx_nax_gu_64_;
    MetalPipeline p_mx_nax_dn_16_, p_mx_nax_dn_, p_mx_nax_dn_64_;
    MetalPipeline p_mx_nax_gu_f16_32_, p_mx_nax_gu_f16_64_;
    MetalPipeline p_mx_nax_dn_f16_32_, p_mx_nax_dn_f16_64_;

    // EXL3 2.5 bpw single-codebook `mcg` MoE pipelines (`exl3_moe.metal` + fast prefill/hybrid in `nax_gemm.metal`)
    MetalPipeline p_exl3_had128_in_dual_, p_exl3_had128_in_dual_vec_, p_exl3_had128_in_dual_fast_, p_exl3_prep_had128_union_;
    MetalPipeline p_exl3_prep_group_had128_fast_;
    MetalPipeline p_exl3_w13_r1_k2_,         p_exl3_w13_r1_k3_;
    MetalPipeline p_exl3_w13_r1_k2_fhad_,    p_exl3_w13_r1_k3_fhad_;
    MetalPipeline p_exl3_w2_r1_k2_,          p_exl3_w2_r1_k3_;
    MetalPipeline p_exl3_w13_union_ind_k2_,  p_exl3_w13_union_ind_k3_;
    MetalPipeline p_exl3_w2_union_ind_k2_,   p_exl3_w2_union_ind_k3_;
    MetalPipeline p_exl3_w13_union_k2_r4_,   p_exl3_w13_union_k2_r8_;
    MetalPipeline p_exl3_w13_union_k3_r4_,   p_exl3_w13_union_k3_r8_;
    MetalPipeline p_exl3_w2_union_k2_r4_,    p_exl3_w2_union_k2_r8_;
    MetalPipeline p_exl3_w2_union_k3_r4_,    p_exl3_w2_union_k3_r8_;
    MetalPipeline p_exl3_w13_union_8sg_k2_r4_,   p_exl3_w13_union_8sg_k3_r4_;
    MetalPipeline p_exl3_w13_union32_8sg_k2_r4_, p_exl3_w13_union32_8sg_k3_r4_;
    MetalPipeline p_exl3_w13_union64_8sg_k2_r4_, p_exl3_w13_union64_8sg_k3_r4_;
    MetalPipeline p_exl3_w2_union_opt_k2_r4_,    p_exl3_w2_union_opt_k3_r4_;
    MetalPipeline p_exl3_w2_union32_opt_k2_r4_,  p_exl3_w2_union32_opt_k3_r4_;
    MetalPipeline p_exl3_w2_union64_opt_k2_r4_,  p_exl3_w2_union64_opt_k3_r4_;
    MetalPipeline p_exl3_w13_union32_k2_r4_, p_exl3_w13_union32_k2_r8_;
    MetalPipeline p_exl3_w13_union32_k3_r4_, p_exl3_w13_union32_k3_r8_;
    MetalPipeline p_exl3_w2_union32_k2_r4_,  p_exl3_w2_union32_k2_r8_;
    MetalPipeline p_exl3_w2_union32_k3_r4_,  p_exl3_w2_union32_k3_r8_;
    MetalPipeline p_exl3_w13_union64_k2_r4_, p_exl3_w13_union64_k2_r8_;
    MetalPipeline p_exl3_w13_union64_k3_r4_, p_exl3_w13_union64_k3_r8_;
    MetalPipeline p_exl3_w2_union64_k2_r4_,  p_exl3_w2_union64_k2_r8_;
    MetalPipeline p_exl3_w2_union64_k3_r4_,  p_exl3_w2_union64_k3_r8_;
    MetalPipeline p_exl3_nax_gu_k2_,         p_exl3_nax_gu_k3_;
    MetalPipeline p_exl3_nax_dn_k2_,       p_exl3_nax_dn_k3_;
    MetalPipeline p_exl3_nax_gu_k2_m64_,   p_exl3_nax_gu_k3_m64_;
    MetalPipeline p_exl3_nax_dn_k2_m64_,   p_exl3_nax_dn_k3_m64_;
    MetalPipeline p_exl3_nax_gu_k2_m64f_,   p_exl3_nax_gu_k3_m64f_;
    MetalPipeline p_exl3_nax_dn_k2_m64f_,   p_exl3_nax_dn_k3_m64f_;
    MetalPipeline p_exl3_nax_gu_k2_m128n64k64_, p_exl3_nax_gu_k3_m128n64k64_;
    MetalPipeline p_exl3_nax_dn_k2_m128n64k64_, p_exl3_nax_dn_k3_m128n64k64_;
    MetalPipeline p_exl3_nax_gu_k2_m128n64_ovl_, p_exl3_nax_gu_k3_m128n64_ovl_;
    MetalPipeline p_exl3_nax_dn_k2_m128n64_ovl_, p_exl3_nax_dn_k3_m128n64_ovl_;
    MetalPipeline p_exl3_nax_gu_k2_m128_fused_, p_exl3_nax_gu_k3_m128_fused_;
    MetalPipeline p_exl3_gu_had128_situ_, p_exl3_combine_had128_;
    MetalPipeline p_exl3_nax_gu_k2_m64fhr4_, p_exl3_nax_gu_k3_m64fhr4_;
    MetalPipeline p_exl3_nax_dn_k2_m64fhr4_, p_exl3_nax_dn_k3_m64fhr4_;
    MetalPipeline p_exl3_nax_gu_k2_m64fhr3_, p_exl3_nax_gu_k3_m64fhr3_;
    MetalPipeline p_exl3_nax_dn_k2_m64fhr3_, p_exl3_nax_dn_k3_m64fhr3_;
    // v0.13.0 High-occupancy 36-TG/expert 4-SG BN=64 8KiB DB SWZ32 EXL3 batch MoE
    MetalPipeline p_exl3_gu_k2_v013_bn64p_r3_,   p_exl3_gu_k3_v013_bn64p_r3_;
    MetalPipeline p_exl3_dn_k2_v013_bn64m64_r3_, p_exl3_dn_k3_v013_bn64m64_r3_;

    // Dense GEMV pipelines (`dense_proj.metal`)
    MetalPipeline p_dense_apply_gate_exact_, p_dense_apply_gate_exact_2d_;
    MetalPipeline p_dense_bf16_bf16_m1_, p_dense_bf16_bf16_m4_, p_dense_bf16_bf16_m8_;
    MetalPipeline p_dense_bf16_f32_m1_,  p_dense_bf16_f32_m4_,  p_dense_bf16_f32_m8_;
    MetalPipeline p_dense_p12_bf16_m1_,  p_dense_p12_bf16_m4_,  p_dense_p12_bf16_m8_;
    MetalPipeline p_dense_p12_f32_m1_,   p_dense_p12_f32_m4_,   p_dense_p12_f32_m8_;
    MetalPipeline p_dense_fp8_bf16_m1_,  p_dense_fp8_bf16_m4_,  p_dense_fp8_bf16_m8_, p_dense_fp8_bf16_m8_leg_;
    MetalPipeline p_dense_fp8_f32_m1_,   p_dense_fp8_f32_m4_,   p_dense_fp8_f32_m8_;
    MetalPipeline p_dense_nvfp4_bf16_m1_,p_dense_nvfp4_bf16_m4_,p_dense_nvfp4_bf16_m8_, p_dense_nvfp4_bf16_m8_leg_;
    MetalPipeline p_dense_nvfp4_f32_m1_, p_dense_nvfp4_f32_m4_, p_dense_nvfp4_f32_m8_;

    MetalPipeline p_inproj_uni_bf16_m1_, p_inproj_uni_bf16_m4_, p_inproj_uni_bf16_m8_;
    MetalPipeline p_inproj_uni_p12_m1_,  p_inproj_uni_p12_m4_,  p_inproj_uni_p12_m8_;
    MetalPipeline p_inproj_uni_fp8_m1_,  p_inproj_uni_fp8_m4_,  p_inproj_uni_fp8_m8_;
    MetalPipeline p_inproj_main_fp8_m1_, p_inproj_main_fp8_m4_, p_inproj_main_fp8_m8_, p_inproj_main_fp8_m8_leg_;
    MetalPipeline p_inproj_main_nv_m1_,  p_inproj_main_nv_m4_,  p_inproj_main_nv_m8_,  p_inproj_main_nv_m8_leg_;
    MetalPipeline p_kv_taps_bf16_m1_,    p_kv_taps_bf16_m8_;
    MetalPipeline p_kv_taps_p12_m1_,     p_kv_taps_p12_m8_;
    MetalPipeline p_kv_taps_fp8_m1_,     p_kv_taps_fp8_m8_;
    // v0.12.0 Zero-barrier P=1 exact multi-row dense_proj pipelines (0-bit-diff vs R=1!)
    MetalPipeline p_dense_bf16_bf16_v012_m2_, p_dense_bf16_bf16_v012_m4_, p_dense_bf16_bf16_v012_m8_;
    MetalPipeline p_dense_bf16_f32_v012_m2_,  p_dense_bf16_f32_v012_m4_,  p_dense_bf16_f32_v012_m8_;
    MetalPipeline p_dense_p12_bf16_v012_m2_,  p_dense_p12_bf16_v012_m4_,  p_dense_p12_bf16_v012_m8_;
    MetalPipeline p_dense_p12_f32_v012_m2_,   p_dense_p12_f32_v012_m4_,   p_dense_p12_f32_v012_m8_;
    MetalPipeline p_dense_nvfp4_bf16_v012_m2_, p_dense_nvfp4_bf16_v012_m4_, p_dense_nvfp4_bf16_v012_m8_;
    MetalPipeline p_dense_nvfp4_f32_v012_m2_,  p_dense_nvfp4_f32_v012_m4_,  p_dense_nvfp4_f32_v012_m8_;
    MetalPipeline p_inproj_uni_bf16_v012_m2_, p_inproj_uni_bf16_v012_m4_, p_inproj_uni_bf16_v012_m8_;
    MetalPipeline p_inproj_uni_p12_v012_m2_,  p_inproj_uni_p12_v012_m4_,  p_inproj_uni_p12_v012_m8_;
    MetalPipeline p_inproj_uni_fp8_v012_m2_,  p_inproj_uni_fp8_v012_m4_,  p_inproj_uni_fp8_v012_m8_;
    MetalPipeline p_inproj_main_fp8_v012_m2_, p_inproj_main_fp8_v012_m4_, p_inproj_main_fp8_v012_m8_;
    MetalPipeline p_inproj_split_fp8_v012_m1_;
    MetalPipeline p_inproj_aux_fp8_v012_m1_,   p_inproj_aux_fp8_v012_m2_,   p_inproj_aux_fp8_v012_m4_,   p_inproj_aux_fp8_v012_m8_;
    MetalPipeline p_dense_fp8_bf16_p2_v012_m2_,   p_dense_fp8_bf16_p2_v012_m4_,   p_dense_fp8_bf16_p2_v012_m8_;
    MetalPipeline p_dense_fp8_f32_p2_v012_m2_,    p_dense_fp8_f32_p2_v012_m4_,    p_dense_fp8_f32_p2_v012_m8_;
    MetalPipeline p_inproj_split_fp8_p2_v012_m2_, p_inproj_split_fp8_p2_v012_m4_, p_inproj_split_fp8_p2_v012_m8_;
    MetalPipeline p_dense_nvfp4_bf16_p2_v012_m2_, p_dense_nvfp4_bf16_p2_v012_m4_, p_dense_nvfp4_bf16_p2_v012_m8_;
    MetalPipeline p_dense_nvfp4_f32_p2_v012_m2_,  p_dense_nvfp4_f32_p2_v012_m4_,  p_dense_nvfp4_f32_p2_v012_m8_;
    MetalPipeline p_inproj_main_nv_p2_v012_m2_,   p_inproj_main_nv_p2_v012_m4_,   p_inproj_main_nv_p2_v012_m8_;
    // v0.13.0 R=1 zero-TG 1-step-prefetch `m1` + 1-dispatch 48d `tggate` wo_proj pipelines (0-bit-diff!)
    MetalPipeline p_dense_bf16_bf16_v012_m1_,  p_dense_bf16_f32_v012_m1_;
    MetalPipeline p_dense_p12_bf16_v012_m1_,   p_dense_p12_f32_v012_m1_;
    MetalPipeline p_dense_nvfp4_bf16_v012_m1_, p_dense_nvfp4_f32_v012_m1_;
    MetalPipeline p_dense_nvfp4_bf16_p2_v012_m1_, p_dense_nvfp4_f32_p2_v012_m1_;
    MetalPipeline p_dense_fp8_bf16_p2_v012_m1_,   p_dense_fp8_f32_p2_v012_m1_;
    MetalPipeline p_inproj_main_nv_p2_v012_m1_,   p_inproj_split_fp8_p2_v012_m1_;
    MetalPipeline p_inproj_uni_bf16_v012_m1_,  p_inproj_uni_p12_v012_m1_,  p_inproj_uni_fp8_v012_m1_;
    MetalPipeline p_dense_nvfp4_tggate_m1_;
    MetalPipeline p_dense_nvfp4_bf16_v014_m1_,    p_dense_nvfp4_bf16_v014_m2_,    p_dense_nvfp4_bf16_v014_m4_,    p_dense_nvfp4_bf16_v014_m8_;
    MetalPipeline p_dense_nvfp4_bf16_p2_v014_m1_, p_dense_nvfp4_bf16_p2_v014_m2_, p_dense_nvfp4_bf16_p2_v014_m4_, p_dense_nvfp4_bf16_p2_v014_m8_;
    MetalPipeline p_inproj_main_nv_p2_v014_m1_,   p_inproj_main_nv_p2_v014_m2_,   p_inproj_main_nv_p2_v014_m4_,   p_inproj_main_nv_p2_v014_m8_;
    MetalPipeline p_dense_fp8_tggate_m1_;
    MetalPipeline p_dense_bf16_tggate_m1_;
    MetalPipeline p_dense_p12_tggate_m1_;

    MetalPipeline p_lm_head_bf16_m1_,    p_lm_head_bf16_m8_,  p_lm_head_bf16_m16_;
    MetalPipeline p_lm_head_p12_m1_,     p_lm_head_p12_m8_,   p_lm_head_p12_m16_;
    MetalPipeline p_lm_head_fp8_m1_,     p_lm_head_fp8_m8_,   p_lm_head_fp8_m16_;
    MetalPipeline p_lm_head_nvfp4_m1_,   p_lm_head_nvfp4_m8_, p_lm_head_nvfp4_m16_;

    // NAX GEMM pipelines (`nax_gemm.metal`)
    MetalPipeline p_nax_bf16_bf16_64_,   p_nax_bf16_bf16_32_;
    MetalPipeline p_nax_bf16_f32_64_,    p_nax_bf16_f32_32_;
    MetalPipeline p_nax_bf16_gated_;
    MetalPipeline p_nax_p12_gated_bf16_;
    MetalPipeline p_nax_fp8_gated_bf16_;
    MetalPipeline p_nax_nvfp4_gated_bf16_;
    MetalPipeline p_nax_p12_bf16_,       p_nax_p12_f32_;
    MetalPipeline p_nax_fp8_bf16_,       p_nax_fp8_f32_;
    MetalPipeline p_nax_nvfp4_bf16_,     p_nax_nvfp4_f32_;
    MetalPipeline p_nax_nvfp4_bf16_m16_, p_nax_fp8_bf16_m16_, p_nax_p12_bf16_m16_;
    MetalPipeline p_nax_nvfp4_bf16_m32_, p_nax_fp8_bf16_m32_, p_nax_p12_bf16_m32_, p_nax_p12_bf16_m32_v2_;
    MetalPipeline p_nax_nvfp4_f32_m32_,  p_nax_fp8_f32_m32_,  p_nax_p12_f32_m32_,  p_nax_p12_f32_m32_v2_;
    MetalPipeline p_nax_inproj_uni_bf16_, p_nax_inproj_uni_bf16_32_;
    MetalPipeline p_nax_inproj_uni_p12_,  p_nax_inproj_uni_p12_m16_, p_nax_inproj_uni_p12_m32_, p_nax_inproj_uni_p12_m32_v2_;
    MetalPipeline p_nax_inproj_uni_fp8_,  p_nax_inproj_uni_fp8_m32_;
    MetalPipeline p_nax_inproj_main_fp8_;
    MetalPipeline p_nax_inproj_main_nv_;
    MetalPipeline p_nax_inproj_main_nv_m16_, p_nax_inproj_main_fp8_m16_;
    MetalPipeline p_nax_inproj_main_nv_m32_, p_nax_inproj_main_fp8_m32_;
    MetalPipeline p_nax_cast_bf16_half_;
    MetalPipeline p_nax_apply_gate_bf16_, p_nax_apply_gate_bf16_2d_;
    MetalPipeline p_nax_cast_half_rowscale_, p_nax_cast_half_rowscale_1sg_;
    MetalPipeline p_nax_cast_half_rowscale_qkv_, p_nax_cast_half_rowscale_qkv_1sg_;
    MetalPipeline p_nax_half_fp8_bf16_,  p_nax_half_fp8_f32_;
    MetalPipeline p_nax_half_fp8_sc_bf16_64_, p_nax_half_fp8_sc_bf16_32_;
    MetalPipeline p_nax_half_fp8_sc_f32_64_,  p_nax_half_fp8_sc_f32_32_;
    MetalPipeline p_nax_half_fp8_sc_bf16_16x32_, p_nax_half_fp8_sc_bf16_64x32_;
    MetalPipeline p_nax_half_fp8_sc_bf16_128x64_;
    MetalPipeline p_nax_half_fp8_sc_bf16_128x128_, p_nax_half_fp8_sc_f32_128x128_;
    MetalPipeline p_nax_inproj_uni_half_fp8_, p_nax_inproj_uni_half_fp8_128x128_;
    MetalPipeline p_nax_inproj_main_half_fp8_;
    MetalPipeline p_nax_inproj_main_half_fp8_64x32_, p_nax_inproj_main_half_fp8_128x64_, p_nax_inproj_main_half_fp8_128x128_;
    MetalPipeline p_nax_inproj_aux_half_fp8_64x64_;
    MetalPipeline p_nax_dequant_fp8_split_bf16_, p_nax_inproj_split_dq_bf_128x128_;
    MetalPipeline p_nax_kv_taps_half_fp8_64_;
    // v0.10.0 Goldmine 1: 4-SG BM=64/32 BN=32 NVFP4/FP8 & 4-SG Lossless P12 NAX pipelines
    MetalPipeline p_nax_nvfp4_bf16_m64_bn32_, p_nax_nvfp4_f32_m64_bn32_;
    MetalPipeline p_nax_fp8_bf16_m64_bn32_,   p_nax_fp8_f32_m64_bn32_;
    MetalPipeline p_nax_nvfp4_bf16_m32_4sg_,  p_nax_fp8_bf16_m32_4sg_;
    MetalPipeline p_nax_inproj_main_nv_m64_bn32_, p_nax_inproj_main_fp8_m64_bn32_;
    MetalPipeline p_nax_p12_bf16_m32_4sg_,     p_nax_p12_f32_m32_4sg_;
    MetalPipeline p_nax_p12_bf16_m64_4sg_,     p_nax_p12_f32_m64_4sg_;
    MetalPipeline p_nax_inproj_uni_p12_m64_4sg_;
    // v0.7.0 High-throughput NVFP4_G16 dense NAX pipelines (`shaders/nax_gemm.metal` §9)
    MetalPipeline p_nax_nv_pipe_bf_64x64k32_, p_nax_nv_pipe_f32_64x64k32_;
    MetalPipeline p_nax_inproj_main_nv_pipe_bf_64x64k32_, p_nax_inproj_uni_nv_pipe_bf_64x64k32_;
    MetalPipeline p_nax_dequant_nv_bf16_, p_nax_dequant_p12_bf16_, p_nax_dequant_fp8_bf16_;
    MetalPipeline p_nax_dq_bf_64x64_, p_nax_dq_f32_64x64_, p_nax_dq_bf_128x64_, p_nax_dq_f32_128x64_;
    MetalPipeline p_nax_dq_bf_64x128_, p_nax_dq_f32_64x128_, p_nax_dq_bf_128x128_, p_nax_dq_f32_128x128_;
    MetalPipeline p_nax_inproj_main_dq_bf_64x64_, p_nax_inproj_main_dq_bf_128x64_, p_nax_inproj_main_dq_bf_64x128_, p_nax_inproj_main_dq_bf_128x128_;
    MetalPipeline p_nax_inproj_uni_dq_bf_64x64_, p_nax_inproj_uni_dq_bf_128x64_, p_nax_inproj_uni_dq_bf_64x128_, p_nax_inproj_uni_dq_bf_128x128_;
    MetalPipeline p_nax_nv_moe_gu_32_, p_nax_nv_moe_gu_fast32_, p_nax_nv_moe_gu_64_, p_nax_nv_moe_gu_dg64_, p_nax_nv_moe_gu_96_, p_nax_nv_moe_gu_128_;
    MetalPipeline p_nax_nv_moe_gu_f16_16_, p_nax_nv_moe_gu_f16_32_, p_nax_nv_moe_gu_f16_64_, p_nax_nv_moe_gu_f16_64h_, p_nax_nv_moe_gu_f16_96_, p_nax_nv_moe_gu_f16_128_;
    MetalPipeline p_nax_nv_moe_gu_f16_64r4v2_, p_nax_nv_moe_gu_f16_64r6v3_;
    MetalPipeline p_nax_nv_moe_dn_32_, p_nax_nv_moe_dn_fast32_, p_nax_nv_moe_dn_64_, p_nax_nv_moe_dn_dg64_, p_nax_nv_moe_dn_96_, p_nax_nv_moe_dn_128_;
    MetalPipeline p_nax_nv_moe_dn_f16_16_, p_nax_nv_moe_dn_f16_32_, p_nax_nv_moe_dn_f16_64_, p_nax_nv_moe_dn_f16_64h_, p_nax_nv_moe_dn_f16_96_, p_nax_nv_moe_dn_f16_128_;
    MetalPipeline p_nax_nv_moe_dn_f16_64r4v2_, p_nax_nv_moe_dn_f16_64r6v3_;
    MetalPipeline p_nax_mx_moe_gu_f16_32_, p_nax_mx_moe_gu_f16_64_, p_nax_mx_moe_gu_f16_96_, p_nax_mx_moe_gu_f16_128_;
    MetalPipeline p_nax_mx_moe_dn_f16_32_, p_nax_mx_moe_dn_f16_64_, p_nax_mx_moe_dn_f16_96_, p_nax_mx_moe_dn_f16_128_;
    MetalPipeline p_nax_mx_moe_gu_f16_64hr4_, p_nax_mx_moe_dn_f16_64hr4_;
    // v0.11.0 Target 1 & Target 2: Fused prep + M64R6v4 + BM=128 NVFP4/MXFP8 Direct-Gather Prefill MoE
    MetalPipeline p_nax_moe_prep_split_f16_;
    MetalPipeline p_nax_nv_moe_gu_f16_64r6v4_, p_nax_nv_moe_dn_f16_64r6v4_;
    MetalPipeline p_nax_nv_moe_gu_128_swz_,      p_nax_nv_moe_dn_128_swz_;
    MetalPipeline p_nax_mx_moe_gu_dg_128_,       p_nax_mx_moe_dn_dg_128_;
    // v0.13.0 Lane 1: High-occupancy NVFP4 (`SB8` + LPT) & MXFP8 (`144d` DG-FC) Batch MoE + Step 5 dense/lm_head
    MetalPipeline p_nax_mx_moe_gu_dg_m32_fc_, p_nax_mx_moe_dn_dg_m32_fc_;
    MetalPipeline p_nax_nv_moe_gu_r6_sb8_,    p_nax_nv_moe_dn_r6_sb8_;
    MetalPipeline p_nax_dequant_nv_fp8_split_bf16_;
    MetalPipeline p_nax_half_fp8_sc_f32_16x32_, p_nax_half_fp8_sc_f32_32x32_;
    MetalPipeline p_nax_half_fp8_sc_f32_16x64_;
    // v0.14.0 Lane 1: EXL3 Prefill (192d `V014M128N64Fc`) & Batch (`V014Bn64M32` R=10..34) pipelines
    MetalPipeline p_exl3_gu_k2_v014_m128_fc_, p_exl3_gu_k3_v014_m128_fc_;
    MetalPipeline p_exl3_gu_k2_v014_m32_r3_,  p_exl3_gu_k3_v014_m32_r3_;
    MetalPipeline p_exl3_dn_k2_v014_m32_r3_,  p_exl3_dn_k3_v014_m32_r3_;
    // v0.15.0 Lane 1: Proven ABBA winners (EXL3 SB4, MXFP8 SB4, NVFP4 SB8-L4, 4-SG 64x128 Ps)
    MetalPipeline p_exl3_gu_k2_v015_sb4_m64_r2_,  p_exl3_gu_k3_v015_sb4_m64_r2_;
    MetalPipeline p_exl3_dn_k2_v015_sb4_m64_r2_,  p_exl3_dn_k3_v015_sb4_m64_r2_;
    MetalPipeline p_nax_mx_gu_v015_sb4_r4_,       p_nax_mx_dn_v015_sb4_opt_r4_;
    MetalPipeline p_nax_nv_gu_v015_sb8_l4_,       p_nax_nv_dn_v015_sb8_l4_;
    MetalPipeline p_nax_dequant_nv_ps_bf16_,      p_nax_dq_bf_64x128_ps_, p_nax_inproj_uni_dq_bf_64x128_ps_;
    // v0.16.0 Wave 1 Proven Lossless P12 Dense pipelines (`SB4`, `DB8`, `SB8K128`)
    MetalPipeline p_nax_p12_bf16_v016_sb4_k64_,   p_nax_p12_f32_v016_sb4_k64_,  p_nax_p12_bf16_v016_db8_k64_;
    MetalPipeline p_nax_p12_bf16_v016_sb8_k128_,  p_nax_p12_f32_v016_sb8_k128_;
    MetalPipeline p_nax_inproj_uni_p12_v016_sb4_k64_, p_nax_inproj_uni_p12_v016_db8_k64_, p_nax_inproj_uni_p12_v016_sb8_k128_;
    // v0.16.0 Wave 4c: NVFP4 c=1 R=7..8 Exact Union (`MAX_W=8`, 0-bit-diff!)
    MetalPipeline p_nv_w13_union_v016_h4lut_r8_, p_nv_w2_union_v016_h4lut_r8_;
    // v0.14.0 Lane 1: Prefill Dense (`in_proj` 1d direct), MXFP8 Prefill MoE (ALU), & NVFP4 Batch MoE
    MetalPipeline p_nax_inproj_split_nv_direct_bf_128x64k64_;
    MetalPipeline p_nax_mx_moe_gu_dg_128_alu_, p_nax_mx_moe_dn_dg_128_alu_;
    // v0.17.0 Lane 1 cold-layer winners (B=16 FP8/NVFP4 SB8K128 + single-pass grid_y=1 FP8 lm_head 48x32w3)
    MetalPipeline p_nax_fp8_bf16_v017_sb8_k128_, p_nax_nvfp4_bf16_v017_sb8_k128_;
    MetalPipeline p_nax_half_fp8_sc_f32_48x32w3_;

    // Exact FP8 HeadScreen pipelines (`lm_head_screen.metal` & `dense_proj.metal`)
    MetalPipeline p_screen_fp8_gemv_;
    MetalPipeline p_screen_fp8_gemv_p1_;
    MetalPipeline p_screen_fp8_gemv_p1_v013_;
    MetalPipeline p_head_screen_hn_mr_;
    MetalPipeline p_screen_fp8_gemv_p1_m4_;
    MetalPipeline p_screen_fp8_gemv_p1_m8_;
    MetalPipeline p_screen_fp8_gemv_p1_m16_;
    MetalPipeline p_head_screen_cands_;
    MetalPipeline p_head_screen_p1_;
    MetalPipeline p_head_screen_p2_;
    MetalPipeline p_head_screen_compact_;
    MetalPipeline p_head_screen_p2_compact_;
    MetalPipeline p_head_screen_p2_compact_mr_;
    MetalPipeline p_screen_argmax_;
    MetalPipeline p_hs_gather_argmax_bf16_;
    MetalPipeline p_hs_gather_argmax_p12_;
    MetalPipeline p_hs_gather_argmax_fp8_;
    MetalPipeline p_hs_gather_argmax_nvfp4_;
    bool is_turbo_model_       = false;
    bool is_exl3_model_        = false;
    bool allow_dense_half_fp8_ = true;
    bool allow_fp8_pass0_half_ = false;
    bool allow_turbo_half_fp8_ = true;
    bool allow_mx_half_fp8_    = true;
    bool allow_fast_nv_nax_    = true;
    bool allow_nv_f16_moe_     = false;

    bool     tree_active_       = false;
    uint32_t tree_R_            = 0;
    uint32_t tree_parent_pk_[4] = {};

    R32MoeMode     r32_moe_mode_     = R32MoeMode::Auto;
    R32DenseMode   r32_dense_mode_   = R32DenseMode::Auto;
    R64MoeMode     r64_moe_mode_     = R64MoeMode::Auto;
    R64DenseMode   r64_dense_mode_   = R64DenseMode::Auto;
    PrefillMoeMode prefill_moe_mode_ = PrefillMoeMode::Auto;
    Nvfp4DenseMode nvfp4_dense_mode_ = Nvfp4DenseMode::Auto;
    ExactDenseMode  exact_dense_mode_  = ExactDenseMode::Auto;
    R8MoeMode       r8_moe_mode_       = R8MoeMode::Auto;
    Exl3PrefillMode exl3_prefill_mode_ = Exl3PrefillMode::Auto;
    Exl3BatchMode   exl3_batch_mode_   = Exl3BatchMode::Auto;
    Fp8DenseMode    fp8_dense_mode_    = Fp8DenseMode::Auto;
    P12DenseMode    p12_dense_mode_    = P12DenseMode::Auto;
    MxBatchMode     mx_batch_mode_     = MxBatchMode::Auto;
    NvF16BatchMode  nv_f16_batch_mode_ = NvF16BatchMode::Auto;
    R1MoeMode       r1_moe_mode_       = R1MoeMode::Auto;
    V013DenseMode   v013_dense_mode_   = V013DenseMode::Auto;
    HeadScreenMode  head_screen_mode_  = HeadScreenMode::Auto;
    uint32_t        dense_swz_log_     = 0u;
    uint32_t        exl3_gx_ov_        = 0xFFFFFFFFu;
    uint32_t        moe_gx_ov_         = 0xFFFFFFFFu;
    int             moe_lpt_ov_        = -1; // -1=auto, 0=off, 1=on
    int             v015_combine_ov_   = -1; // -1=auto, 0=legacy, 1=v015 96T coalesced
};

} // namespace dynamo::inkling2

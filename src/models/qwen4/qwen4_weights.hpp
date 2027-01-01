#pragma once

// src/models/qwen4/qwen4_weights.hpp — Qwen4 `.dynamo` v2 weight resolution into POD layer structs.
//
// Residency model (contract §5.6, roadmap §5.6):
//   * The bundle is mmapped by `BundleMmap::load(path, /*device=*/nullptr, ...)`: the wired fd keeps F_NOCACHE +
//     F_RDAHEAD = 0, the unwired PLE slab gets its own fd with MADV_RANDOM (or a prefault when
//     `prefault_unwired`). Because no device is passed, BundleMmap never wraps the UNWIRED slab in a MTLBuffer.
//   * This loader wraps only the WIRED byte ranges that hold dense (BF16 / I64-as-U64) tensors, at most
//     `kWeightShardCount` (20) residency shards, then commits + warms them.
//   * Routed experts are packed one tensor per expert (+ its F32 `weight_scale_inv` aux) by the packer, but the
//     M2.2 MoE kernels index stacked `[E, I, D]` / `[E, I/128, D/128]` arrays. They are restacked at load into one
//     wired `alloc_shared` buffer per layer (expert mmap pages are read once and never wired).
//   * The unwired PLE `FP8_Embedding` table is read ONLY through its host pointer by the CPU gather; it is never
//     wrapped, never added to an MTLResidencySet (`unwired_ple_bytes_in_residency_sets() == 0`).
// Pure C++ header (implementation in qwen4_weights.mm, ObjC++ with -fobjc-arc).

#include "qwen4_config.hpp"
#include "kernels/qwen4_kernels.hpp"
#include "kernels/fitq_kernels.hpp"
#include "kernels/dq_kernels.hpp"

#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dynamo {
class BundleMmap;
}

namespace dynamo::qwen4 {

// ---- P6 FITQ views (spec §2.2-§2.3). A projection is FITQ when `rot_in != 0`, else its BF16 view is used. -------
// Resolved once at load; the forward picks the path per projection (monomorphic per bundle, no string lookups).
struct FitqLin {
    FitqWeight w;                      // code, streams, s_row, out_signs, n, k, rot_out, unit (src/kernels/fitq_kernels.hpp)
    BufferView sign_in;                // u32 sign bits [ceil(k / 32)] (rot_in > 1)
    uint32_t   rot_in  = 0;            // 0 => not a FITQ projection
    uint32_t   sign_id = 0xFFFFFFFFu;  // index of the shared `sign_in` record: equal (sign_id, rot_in, k) => one rotation
    bool valid() const noexcept { return rot_in != 0; }
};

// Routed experts (fused gate_up [2I, D] + down [D, I] per expert), FitqExpertRef tables uploaded to a wired buffer.
struct FitqMoeWeights {
    bool       present = false;
    BufferView gate_up_refs, down_refs;            // FitqExpertRef [E] (GPU)
    std::vector<FitqExpertRef> host_gate_up, host_down;
    BufferView sign_gu;                            // shared σ_gu bits of the gate_up input rotation
    uint32_t   rot_gu = 0;
    uint32_t   sign_id_gu = 0xFFFFFFFFu;           // dedup id of σ_gu (== the shared-expert input sign when shared)
    uint32_t   ct_mask_gu = 0, ct_mask_dn = 0;     // code-type buckets present among the layer's experts
};

// ---- P6 Phase C DynamoQ views (spec §3.1-§3.5). A projection is DynamoQ when `valid()`, else its BF16 view is used
// (the packer keeps any K % 128 != 0 tensor and the §3.3 hard floor in BF16). Resolved once at load.
struct DqLin {
    DqWeight w;                          // q, scales, n, k, bits, group_size, scale_bf16 (src/kernels/dq_kernels.hpp)
    uint32_t sign_mode    = 0;           // DynamoQMeta::sign_mode (0 none | 2 seeded; SIGN_BITS tensors unsupported)
    uint64_t sign_seed    = 0;           // DynamoQMeta::sign_seed
    uint32_t rot          = 128;         // input rotation block (DynamoQMeta::rot_in_log2: 7 -> 128 | 8 -> 256)
    uint32_t act_group_id = 0xFFFFFFFFu; // activation rotation dedup key ((slot, group) of allocate.py)
    bool valid() const noexcept { return w.bits != 0 && w.q.valid(); }
    DqSigns signs() const noexcept {
        DqSigns s;
        s.mode = sign_mode;
        s.seed = sign_seed;
        return s;
    }
};

// Host twin of the GPU expert table entry (shaders/qwen4/qw4_dq_moe.h).
using DqExpertRef = Qw4DqExpertRef;

// Routed DynamoQ experts of one layer: separate gate / up [I, D] + down [D, I] tensors per expert, read in place from
// the wired mmap spans (no restack). All routed + shared gate/up share σ_gu (act group "moe_in"), all downs σ_dn.
struct DqMoeWeights {
    bool                     present = false;
    BufferView               refs;                // DqExpertRef [E] (wired)
    std::vector<DqExpertRef> host_refs;
    std::vector<DqLin>       gate, up, down;      // per expert (NAX prefill + tests)
    uint32_t                 bits_mask = 0;       // kDqBucketMask* of every gate/up/down bit width present
    uint32_t                 bits_mask_gu = 0;    // kDqBucketMask* of gate/up experts
    uint32_t                 bits_mask_dn = 0;    // kDqBucketMask* of down experts
    uint32_t                 sign_mode_gu = 2, sign_mode_dn = 2;
    uint64_t                 sign_seed_gu = 0, sign_seed_dn = 0;
    uint32_t                 act_group_id_gu = 0xFFFFFFFFu, act_group_id_dn = 0xFFFFFFFFu;
    bool                     uniform_group128 = false;  // every expert gate/up/down has G == 128 (NAX prefill tilek)
};

// DynamoQ PLE table (host-only, UNWIRED, NEVER a MetalBuffer): E[r, c] = rA(q[r, c] * f16|bf16(s[r])).
// Supports DynamoQ_Row_Int4 (int8_row == false) and Fitq_Int8Row fallback (int8_row == true, spec §3.1.4).
struct DqPleTable {
    const uint8_t*  i4_data    = nullptr;  // [rows, head_dim / 2] (int4) or [rows, head_dim] (u8 - 128)
    const uint16_t* scales_f16 = nullptr;  // [rows] (fp16; bf16 when scale_bf16)
    uint64_t        rows       = 0;
    uint32_t        head_dim   = 0;
    bool            scale_bf16 = false;
    bool            int8_row   = false;
    bool valid() const noexcept { return i4_data != nullptr && scales_f16 != nullptr && rows != 0; }
};

// One int8row PLE shard (host-only, NEVER a MetalBuffer): E[r, c] = rA((u8[r, c] - 128) * f16(scale[r])).
struct FitqPleShard {
    const uint8_t*  u8    = nullptr;   // [rows, head_dim]
    const uint16_t* scale = nullptr;   // fp16 bits [rows]
    uint64_t        rows  = 0;
};

// CPU PLE gather of one FITQ int8row value (spec §2.3.4): exact FP32 product (8 x 11 significant bits), one RNE.
uint16_t fitq_int8row_to_bf16(uint8_t u8, uint16_t scale_f16) noexcept;
float    fitq_f16_to_f32(uint16_t h) noexcept;

struct HcWeights {
    BufferView norm;   // BF16 [hc * D] raw w (1 + w applied in-kernel)
    BufferView down;   // BF16 [rank, hc * D]
    BufferView up;     // BF16 [hc * D, rank]
    BufferView inject; // BF16 [hc, hc * D] (invalid for the final mixer)
};

struct GdnWeights {
    BufferView qkv, z, b, a;       // BF16 projections
    BufferView conv;               // BF16 [C, 4]
    BufferView a_log, dt_bias;     // BF16 [Hv]
    BufferView norm;               // BF16 [128] (plain w, gated)
    BufferView out;                // BF16 [D, Hv * 128]
    FitqLin    fq_qkv, fq_z, fq_b, fq_a, fq_out;   // FITQ bundles (BF16 views above stay invalid)
    DqLin      dq_qkv, dq_z, dq_out;               // DynamoQ bundles (act groups gdn_in, gdn_in, gdn_out)
};

struct AttnWeights {
    BufferView q, k, v, o;         // BF16
    BufferView q_norm, k_norm;     // BF16 [head_dim]
    BufferView idx_qk;             // BF16 [(ih + 1) * 128, D]
    BufferView idx_q_norm, idx_k_norm; // BF16 [128]
    FitqLin    fq_q, fq_k, fq_v, fq_o, fq_idx_qk;
    DqLin      dq_q, dq_o;                         // DynamoQ (attn_in, attn_out); k / v / indexer stay BF16
};

struct MoeWeights {
    BufferView       router;       // BF16 [E, D]
    MoeExpertWeights experts;      // stacked (restacked at load)
    BufferView       sh_gate, sh_up, sh_down, sh_gate_scalar;
    FitqLin          fq_router, fq_sh_gate, fq_sh_up, fq_sh_down, fq_sh_gate_scalar;
    FitqMoeWeights   fq_experts;
    DqLin            dq_sh_gate, dq_sh_up, dq_sh_down; // DynamoQ shared expert (moe_in, moe_in, shared_down)
    DqMoeWeights     dq_experts;                       // DynamoQ routed experts (else `experts` = FP8 restack)
};

struct LayerWeights {
    bool        full = false;
    uint32_t    sub  = 0;          // index among full or GDN layers
    HcWeights   attn_hc, mlp_hc;
    GdnWeights  gdn;
    AttnWeights attn;
    MoeWeights  moe;
};

struct PleWeights {
    bool             present = false;
    BufferView       key, value, norm_key, norm_query, norm_conv, conv;
    const uint8_t*   table      = nullptr; // UNWIRED host pointer (E4M3 [rows, head_dim])
    uint64_t         table_rows = 0;
    uint32_t         head_dim   = 0;
    float            scale      = 0.0f;
    Qw4PleHashConsts consts{};
};

// MTP module (contract §8.3): fusion (pre-fc norms + fc projections), one full-attention decoder layer and its own
// final hyper-connection mixer (the head reuses the trunk lm_head).
struct MtpWeights {
    bool         present = false;
    BufferView   pre_fc_norm_embedding;  // BF16 [D]
    BufferView   fc_embedding;           // BF16 [D, D]
    BufferView   pre_fc_norm_hidden;     // BF16 [hc * D] (global RMS over hc * D)
    BufferView   fc_hidden;              // BF16 [D, D] (applied per stream)
    LayerWeights layer;                  // full = true, sub = num_full() (paged KV plane f_mtp)
    HcWeights    mixer;                  // mtp.hyper_connection_mixer (no inject)
};

struct ResidencyAudit {
    uint64_t unwired_bytes_in_residency_sets = 0; // MUST be 0
    uint32_t audited_buffers                 = 0; // engine-created Metal buffers checked for overlap
    uint32_t bundle_unwired_buffers          = 0; // BundleMmap unwired wrappers (MUST be 0)
    uint64_t unwired_slab_bytes              = 0;
    uint64_t wired_weight_bytes              = 0; // bytes added to weight residency shards
    uint32_t weight_spans                    = 0;
    uint32_t weight_shards                   = 0; // DynamoQ: residency shards holding weights (<= 20)
};

// R2 guarded auto-prefault of the unwired PLE slab (Qwen4Weights::auto_prefault_unwired).
struct PrefaultPolicy {
    uint64_t start_headroom = 24ull << 30;  // start only if free + inactive >= slab bytes + this
    uint64_t stop_headroom  = 16ull << 30;  // re-checked before every chunk: stop below this
    uint64_t chunk_bytes    = 1ull << 30;
};
struct HostMemory {
    uint64_t available_bytes = 0;  // free + inactive pages (host_statistics64)
    uint64_t pressure_events = 0;  // cumulative compressions + swapouts
    bool     ok              = false;
};
HostMemory query_host_memory() noexcept;

struct PrefaultResult {
    uint64_t    table_bytes = 0, done_bytes = 0;
    uint64_t    available_before = 0, available_after = 0;
    double      ms = 0.0;
    const char* outcome = "skipped: no unwired slab";  // static string
};

struct WeightLoadOptions {
    bool wire_weights_on_start = true;
    bool prefault_unwired      = false;
    bool verify_checksums      = false;
    bool load_mtp              = false;   // resolve + wire the MTP module (needs mtp_included && mtp_layers == 1)
    uint32_t restack_jobs      = 0;       // expert restack threads (0 => hardware concurrency); capped at 8
    // ---- P6 ----
    bool        verify_fitq_payload = false; // FITQ: full payload verification (tensor_sha256, zero gaps, ...)
    std::string mtp_sidecar_path;            // FITQ: load ONLY the kTensorMtpModule tensors of this FP8 `.dynamo`
    bool        mtp_only            = false; // `.dynamo`: resolve + wire only the MTP module (sidecar loading)
};

// Identity of the MTP sidecar check (FITQ target vs FP8 `.dynamo` sidecar): every geometry / token field of the
// text config must match (`why` names the first differing field).
bool qwen4_config_identity_matches(const Qwen4Config& a, const Qwen4Config& b, std::string* why);

class Qwen4Weights final {
public:
    Qwen4Weights();
    ~Qwen4Weights();
    Qwen4Weights(const Qwen4Weights&) = delete;
    Qwen4Weights& operator=(const Qwen4Weights&) = delete;

    static Status load(MetalDevice& device, const std::string& bundle_path, const Qwen4Config& cfg,
                       const WeightLoadOptions& opts, std::unique_ptr<Qwen4Weights>* out);

    // Resolved views (load-time POD; the hot path indexes `layers[l]` directly).
    BufferView                embed;
    BufferView                lm_head;
    HcWeights                 mixer;
    std::vector<LayerWeights> layers;
    PleWeights                ple;
    MtpWeights                mtp;

    // ---- P6 FITQ (container == Fitq). Projections carry `fq_*` views; BF16 views of quantized tensors stay invalid.
    bool                      fitq = false;
    FitqLin                   fq_lm_head;                     // plain8 [V, D] rot 2048 / 1
    BufferView                fq_embed_u8, fq_embed_scale;    // int8row embed_tokens [V, D] u8 + fp16 scale [V]
    std::vector<FitqPleShard> fq_ple_shards;                  // host-only int8row PLE shards (<= 128)
    uint64_t                  fq_ple_rows_per_shard = 0;
    uint32_t                  fq_sign_records       = 0;      // distinct shared sign_in records referenced
    uint32_t                  fq_skipped_records    = 0;      // Skip-classified records (vision, unreferenced)
    uint32_t                  fq_unwired_spans      = 0;
    uint32_t                  fitq_unwired_buffer_count() const noexcept;   // FitqMmap::unwired_buffer_count() (MUST be 0)
    bool                      mtp_from_sidecar = false;
    Hash256                   sidecar_fp{};
    // FITQ PLE row (host-only) -> BF16 [head_dim]: shard = r / rows_per_shard; exact per-element int8row decode.
    void fitq_ple_row_bf16(uint64_t row, uint16_t* out) const noexcept;

    // ---- P6 Phase C DynamoQ (weight_tier == WeightTier::DynamoQ, bundle flag kQw4FlagDynamoQ). Projections carry
    // `dq_*` views; BF16 views of quantized tensors stay invalid. Embeddings stay BF16 (`embed`).
    bool       dynamoq = false;
    DqLin      dq_lm_head;                  // WHT-INT8 [V, D] (lm_head act group); else `lm_head` BF16
    DqPleTable dq_ple;                      // unwired Row_Int4 PLE table (host-only)
    uint32_t   dq_tensors     = 0;          // DynamoQ tensors validated (validate_dynamoq_meta)
    uint32_t   dq_moe_layers  = 0;          // layers (+ MTP) whose routed experts are DynamoQ
    bool       mtp_fp8_experts = false;     // MTP module routed experts are FP8_Block128 (verbatim FP8 sidecar)
    // Exact CPU decode of one DynamoQ PLE row -> BF16 [head_dim]: rA(float(q) * f16(s_r)) per element.
    void dq_ple_row_bf16(uint64_t row, uint16_t* out) const noexcept;
    // Every DynamoQ projection of the bundle (trunk + MTP + lm_head + routed experts), for workspace sizing.
    template <typename F> void for_each_dq_lin(F&& fn) const {
        auto layer = [&](const LayerWeights& L) {
            for (const DqLin* q : {&L.gdn.dq_qkv, &L.gdn.dq_z, &L.gdn.dq_out, &L.attn.dq_q, &L.attn.dq_o,
                                   &L.moe.dq_sh_gate, &L.moe.dq_sh_up, &L.moe.dq_sh_down}) {
                if (q->valid()) fn(*q);
            }
            for (const auto* v : {&L.moe.dq_experts.gate, &L.moe.dq_experts.up, &L.moe.dq_experts.down}) {
                for (const DqLin& q : *v) {
                    if (q.valid()) fn(q);
                }
            }
        };
        for (const LayerWeights& L : layers) layer(L);
        if (mtp.present) layer(mtp.layer);
        if (dq_lm_head.valid()) fn(dq_lm_head);
    }

    // Register an engine-created Metal buffer for the residency audit (host-address overlap check).
    void track_buffer(const MetalBuffer& buf);
    // Bytes of the unwired PLE slab reachable from any engine Metal buffer / residency set (MUST be 0).
    uint64_t       unwired_ple_bytes_in_residency_sets() const noexcept;
    ResidencyAudit audit() const noexcept;

    // Touch the unwired PLE slab into the page cache, chunk by chunk, only while `mem` reports enough headroom and the
    // memory compressor / swap stays idle. Never fails: a stop leaves the remaining pages demand-paged.
    PrefaultResult auto_prefault_unwired(const PrefaultPolicy& policy = {},
                                         HostMemory (*mem)() noexcept = &query_host_memory) const noexcept;

    const void* unwired_base() const noexcept;
    uint64_t    unwired_bytes() const noexcept;
    const Hash256& model_fp() const noexcept;

private:
    static Status load_fitq(MetalDevice& device, const std::string& path, const Qwen4Config& cfg,
                            const WeightLoadOptions& opts, std::unique_ptr<Qwen4Weights>* out);
    // DynamoQ `.dynamo` v2 (qwen4_weights_dq.mm): `w` already holds the opened BundleMmap.
    static Status load_dynamoq(MetalDevice& device, const Qwen4Config& cfg, const WeightLoadOptions& opts,
                               std::unique_ptr<Qwen4Weights> w, std::unique_ptr<Qwen4Weights>* out);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dynamo::qwen4

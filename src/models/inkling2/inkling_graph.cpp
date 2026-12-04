// src/model/inkling_graph.cpp — Complete 48-Visit `inkling2_loop` Forward Graph,
// Composite KernelRegistry, Stage-0 Suffix Automaton + Stage-1 DSpark Cascade, and InklingEngine.

#include "inkling_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

// Auto-wire Worker 2 (`kernels-moe-gemm`), Worker 3 (`kernels-attn-loop`),
// and Worker 5 (`kv-ssd-cache`) when present on integrated branches!
#if __has_include("../kernels/moe_dispatch.hpp")
#include "../kernels/moe_dispatch.hpp"
#define DYNAMO_HAS_MOE_DISPATCHER 1
#else
#define DYNAMO_HAS_MOE_DISPATCHER 0
#endif

#if __has_include("../kernels/attn_dispatch.hpp")
#include "../kernels/attn_dispatch.hpp"
#define DYNAMO_HAS_ATTN_DISPATCHER 1
#else
#define DYNAMO_HAS_ATTN_DISPATCHER 0
#endif

#if __has_include("../cache/kv_pool_views.hpp")
#include "../cache/kv_pool_views.hpp"
#define DYNAMO_HAS_KV_POOL_VIEWS 1
#else
#define DYNAMO_HAS_KV_POOL_VIEWS 0
#endif

namespace dynamo {

namespace {

inline uint64_t align_up_128(uint64_t v) noexcept {
    return (v + kDynamoTensorAlign - 1ULL) & ~(kDynamoTensorAlign - 1ULL);
}

struct EmbedNormParams {
    uint32_t num_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    float    eps;
};

struct RmsNormParamsLocal {
    uint32_t num_rows;
    uint32_t dim;
    float    eps;
    uint32_t pad;
};

// Local exact #46 fallback when `src/cache/kv_pool_views.hpp` is absent in standalone worktree.
#if !DYNAMO_HAS_KV_POOL_VIEWS
struct VisitKVViews {
    BufferView kv_cache_k, kv_cache_v;
    BufferView kv_scales_k, kv_scales_v;
    BufferView kv_hot_bf16;
    BufferView page_table;
    BufferView conv_ring_k, conv_ring_v;
    BufferView conv_ring_attn, conv_ring_mlp;
};

struct DSparkKVViews {
    BufferView kv_k[kDsparkNumLayers];
    BufferView kv_v[kDsparkNumLayers];
    BufferView f_rnn_ring;
};

VisitKVViews resolve_visit_kv_views(const KVCacheManager& /*mgr*/,
                                    const SequenceKVState& slot,
                                    uint32_t visit_idx) {
    VisitKVViews v{};
    const uint32_t conv_rows = kSConvHistory + kRingMargin; // 19
    const uint64_t k_conv_b    = static_cast<uint64_t>(conv_rows) * kKVDim * 2ULL;      // 38,912 B
    const uint64_t v_conv_b    = static_cast<uint64_t>(conv_rows) * kKVDim * 2ULL;      // 38,912 B
    const uint64_t attn_conv_b = static_cast<uint64_t>(conv_rows) * kHiddenSize * 2ULL; // 87,552 B
    const uint64_t mlp_conv_b  = static_cast<uint64_t>(conv_rows) * kHiddenSize * 2ULL; // 87,552 B
    const uint64_t visit_conv_b = k_conv_b + v_conv_b + attn_conv_b + mlp_conv_b;       // 252,928 B

    if (slot.conv_rings.size >= static_cast<uint64_t>(visit_idx + 1u) * visit_conv_b) {
        const uint64_t base = static_cast<uint64_t>(visit_idx) * visit_conv_b;
        v.conv_ring_k    = slot.conv_rings.slice(base, k_conv_b);
        v.conv_ring_v    = slot.conv_rings.slice(base + k_conv_b, v_conv_b);
        v.conv_ring_attn = slot.conv_rings.slice(base + k_conv_b + v_conv_b, attn_conv_b);
        v.conv_ring_mlp  = slot.conv_rings.slice(base + k_conv_b + v_conv_b + attn_conv_b, mlp_conv_b);
    }

    if (is_full_visit(visit_idx)) {
        const uint32_t fv = full_visit_index(visit_idx);
        v.page_table = slot.full_page_table_gpu;
        const uint64_t hot_per_visit =
            static_cast<uint64_t>(kSinkAnchorTokens + kHotTailTokens) * 2ULL * kNumKVHeads * kHeadDim * 2ULL;
        if (slot.full_hot_bf16.size >= static_cast<uint64_t>(fv + 1u) * hot_per_visit) {
            v.kv_hot_bf16 = slot.full_hot_bf16.slice(static_cast<uint64_t>(fv) * hot_per_visit, hot_per_visit);
        }
    } else {
        const uint32_t lv = local_visit_index(visit_idx);
        const uint64_t ring_cap = kSlidingWindow + kRingMargin; // 1040
        const uint64_t half_visit_bytes = static_cast<uint64_t>(kNumKVHeads) * ring_cap * kHeadDim * 2ULL;
        const uint64_t visit_bytes = 2ULL * half_visit_bytes;
        if (slot.swa_kv_rings.size >= static_cast<uint64_t>(lv + 1u) * visit_bytes) {
            const uint64_t base = static_cast<uint64_t>(lv) * visit_bytes;
            v.kv_cache_k = slot.swa_kv_rings.slice(base, half_visit_bytes);
            v.kv_cache_v = slot.swa_kv_rings.slice(base + half_visit_bytes, half_visit_bytes);
        }
    }
    return v;
}

DSparkKVViews resolve_dspark_kv_views(const SequenceKVState& slot) {
    DSparkKVViews d{};
    d.f_rnn_ring = slot.dspark_f_rnn_ring;
    if (slot.dspark_kv_rings.size > 0) {
        const uint64_t per_layer = slot.dspark_kv_rings.size / kDsparkNumLayers;
        const uint64_t half = per_layer / 2ULL;
        for (uint32_t i = 0; i < kDsparkNumLayers; ++i) {
            d.kv_k[i] = slot.dspark_kv_rings.slice(i * per_layer, half);
            d.kv_v[i] = slot.dspark_kv_rings.slice(i * per_layer + half, half);
        }
    }
    return d;
}
#else
VisitKVViews resolve_visit_kv_views(const KVCacheManager& mgr,
                                    const SequenceKVState& slot,
                                    uint32_t visit_idx) {
    return get_visit_kv_views(mgr, slot, visit_idx);
}

DSparkKVViews resolve_dspark_kv_views(const SequenceKVState& slot) {
    return get_dspark_kv_views(slot);
}
#endif

bool is_stop_token(int32_t tok, const SamplingParams& sp, uint32_t generated_after) noexcept {
    if (sp.ignore_eos || generated_after <= sp.min_tokens) return false;
    if (tok == kTokEos) return true;
    for (int32_t s : sp.stop_token_ids) {
        if (tok == s) return true;
    }
    return false;
}

} // namespace

// ============================================================================
// CompositeKernelRegistry (Worker 2 + Worker 3 + Worker 4 composition per #37)
// ============================================================================
struct CompositeKernelRegistry::Impl {
#if DYNAMO_HAS_MOE_DISPATCHER
    MoeDispatcher moe;
#endif
#if DYNAMO_HAS_ATTN_DISPATCHER
    AttnDispatcher attn;
#endif
};

CompositeKernelRegistry::CompositeKernelRegistry() : impl_(std::make_unique<Impl>()) {}
CompositeKernelRegistry::~CompositeKernelRegistry() = default;

namespace {
inline bool is_nvfp4_kind(QuantKind q) noexcept {
    return q == QuantKind::NVFP4_G16 || q == QuantKind::NVFP4_AWQ_GPTQ;
}
} // namespace

Status CompositeKernelRegistry::init(MetalDevice& device) {
    Status st;
#if DYNAMO_HAS_MOE_DISPATCHER
    if (!(st = impl_->moe.init(device)).ok()) return st;
#endif
#if DYNAMO_HAS_ATTN_DISPATCHER
    if (!(st = impl_->attn.init(device)).ok()) return st;
#endif
    if (!(st = dspark_.init(device)).ok()) return st;
    if (!(st = sampler_.init(device, 64u, 256u)).ok()) return st;
    return Status::Ok();
}

void CompositeKernelRegistry::encode_in_proj(MetalCommandStream& s, const InProjDispatch& p) {
#if DYNAMO_HAS_MOE_DISPATCHER
    impl_->moe.encode_in_proj(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_wo_proj(MetalCommandStream& s, const WoProjDispatch& p) {
#if DYNAMO_HAS_MOE_DISPATCHER
    impl_->moe.encode_wo_proj(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_moe(MetalCommandStream& s, const MoeExpertDispatch& p) {
#if DYNAMO_HAS_MOE_DISPATCHER
    impl_->moe.encode_moe(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_moe_fused_tail(MetalCommandStream& s, const MoeFusedTailDispatch& p) {
#if DYNAMO_HAS_MOE_DISPATCHER
    impl_->moe.encode_moe_fused_tail(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_head_screen_greedy(MetalCommandStream& s, const HeadScreenDispatch& p) {
#if DYNAMO_HAS_MOE_DISPATCHER
    impl_->moe.encode_head_screen_greedy(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_lm_head_full(MetalCommandStream& s, const LmHeadFullDispatch& p) {
#if DYNAMO_HAS_MOE_DISPATCHER
    impl_->moe.encode_lm_head_full(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_visit_prep_inproj(MetalCommandStream& s, const VisitPrepInProjDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_visit_prep_inproj(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_attn_decode_fused(MetalCommandStream& s, const AttnDecodeFusedDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_attn_decode_fused(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_attn_prefill_nax(MetalCommandStream& s, const AttnPrefillNaxDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_attn_prefill_nax(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_attn_decode_batch(MetalCommandStream& s, const BatchAttnDecodeDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_attn_decode_batch(s, p);
#else
    (void)s; (void)p;
#endif
}

bool CompositeKernelRegistry::supports_batch_attn_prefill(const BatchAttnPrefillDispatch& p) const noexcept {
#if DYNAMO_HAS_ATTN_DISPATCHER
    return impl_->attn.supports_batch_attn_prefill(p);
#else
    (void)p;
    return false;
#endif
}

void CompositeKernelRegistry::encode_attn_prefill_nax_batch(MetalCommandStream& s, const BatchAttnPrefillDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_attn_prefill_nax_batch(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_wo_postnorm_route(MetalCommandStream& s, const WoPostNormRouteDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_wo_postnorm_route(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_loop_msg_pre(MetalCommandStream& s, const LoopMsgPreDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_loop_msg_pre(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_mix_route_fused(MetalCommandStream& s, const MixRouteFusedDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_mix_route_fused(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_conv_next_mix_fused(MetalCommandStream& s, const ConvNextMixFusedDispatch& p) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    impl_->attn.encode_conv_next_mix_fused(s, p);
#else
    (void)s; (void)p;
#endif
}

void CompositeKernelRegistry::encode_dspark_ingest(MetalCommandStream& s, const DSparkIngestDispatch& p) {
    dspark_.encode_dspark_ingest(s, p);
}

void CompositeKernelRegistry::encode_dspark_draft(MetalCommandStream& s, const DSparkBlockAndMarkovDispatch& p) {
    dspark_.encode_dspark_draft(s, p);
}

void CompositeKernelRegistry::encode_sample_or_verify(MetalCommandStream& s, const SamplerDispatch& p) {
    sampler_.encode_sample_or_verify(s, p);
}

void CompositeKernelRegistry::encode_prompt_logprobs(MetalCommandStream& s, const PromptLogprobsTopKDispatch& p) {
    sampler_.encode_prompt_logprobs(s, p);
}

namespace {

template <typename D>
concept HasTreeTopoMethods = requires(D& d, const int8_t p[16], const uint32_t pos[16],
                                      const uint32_t m[16], uint32_t R) {
    d.set_tree_topology(p, pos, m, R);
    d.clear_tree_topology();
};

template <typename D>
concept HasTreeCompactMethod = requires(D& d) {
    &D::encode_tree_commit_compact;
};

template <typename Fn>
struct SecondArgType;
template <typename C, typename Ret, typename Arg1, typename Arg2>
struct SecondArgType<Ret (C::*)(Arg1, const Arg2&)> {
    using type = Arg2;
};

template <typename D>
constexpr bool has_tree_topo_v = HasTreeTopoMethods<D>;

template <typename D>
constexpr bool has_tree_compact_v = HasTreeCompactMethod<D>;

template <typename D>
void maybe_set_tree_topo(D& d,
                         const int8_t parent[16],
                         const uint32_t pos_lane[16],
                         const uint32_t ancestor_mask[16],
                         uint32_t R) {
    if constexpr (HasTreeTopoMethods<D>) {
        d.set_tree_topology(parent, pos_lane, ancestor_mask, R);
    } else {
        (void)d; (void)parent; (void)pos_lane; (void)ancestor_mask; (void)R;
    }
}

template <typename D>
void maybe_clear_tree_topo(D& d) {
    if constexpr (HasTreeTopoMethods<D>) {
        d.clear_tree_topology();
    } else {
        (void)d;
    }
}

template <typename AttnD>
void maybe_encode_tree_compact(AttnD& attn,
                               MetalCommandStream& s,
                               const SequenceKVState& slot,
                               const KVCacheManager& kv_mgr,
                               uint32_t pos0,
                               uint32_t kv_page_tokens,
                               const uint32_t win_lanes[16],
                               uint32_t win_len,
                               uint32_t num_cand_rows) {
    if constexpr (HasTreeCompactMethod<AttnD>) {
        using DispatchT = typename SecondArgType<decltype(&AttnD::encode_tree_commit_compact)>::type;
        using VisitT    = std::remove_const_t<std::remove_pointer_t<decltype(DispatchT{}.visits)>>;
        VisitT visits[kNumVisits]{};
        for (uint32_t vi = 0u; vi < kNumVisits; ++vi) {
            const VisitKVViews kv = resolve_visit_kv_views(kv_mgr, slot, vi);
            VisitT& dst        = visits[vi];
            dst.kv_cache_k     = kv.kv_cache_k;
            dst.kv_cache_v     = kv.kv_cache_v;
            dst.kv_scales_k    = kv.kv_scales_k;
            dst.kv_scales_v    = kv.kv_scales_v;
            dst.kv_hot_bf16    = kv.kv_hot_bf16;
            dst.page_table     = kv.page_table;
            dst.conv_ring_k    = kv.conv_ring_k;
            dst.conv_ring_v    = kv.conv_ring_v;
            dst.conv_ring_attn = kv.conv_ring_attn;
            dst.conv_ring_mlp  = kv.conv_ring_mlp;
            dst.visit_idx      = vi;
            dst.is_full_visit  = is_full_visit(vi);
        }
        DispatchT disp{};
        disp.visits        = visits;
        disp.num_visits    = kNumVisits;
        disp.pos0          = pos0;
        disp.ring_capacity = kSlidingWindow + kRingMargin;
        disp.page_tokens   = kv_page_tokens;
        disp.kv_dtype      = slot.kv_dtype;
        for (uint32_t i = 0u; i < std::min<uint32_t>(win_len, 16u); ++i) {
            disp.win_lanes[i] = win_lanes[i];
        }
        disp.win_len       = win_len;
        disp.num_cand_rows = num_cand_rows;
        attn.encode_tree_commit_compact(s, disp);
    } else {
        (void)attn; (void)s; (void)slot; (void)kv_mgr;
        (void)pos0; (void)kv_page_tokens; (void)win_lanes;
        (void)win_len; (void)num_cand_rows;
    }
}

} // namespace

bool CompositeKernelRegistry::has_tree_support() const noexcept {
#if DYNAMO_HAS_ATTN_DISPATCHER && DYNAMO_HAS_MOE_DISPATCHER
    return has_tree_topo_v<AttnDispatcher> &&
           has_tree_topo_v<MoeDispatcher> &&
           has_tree_compact_v<AttnDispatcher>;
#else
    return false;
#endif
}

void CompositeKernelRegistry::set_tree_topology(const int8_t parent[16],
                                                const uint32_t pos_lane[16],
                                                const uint32_t ancestor_mask[16],
                                                uint32_t R) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    maybe_set_tree_topo(impl_->attn, parent, pos_lane, ancestor_mask, R);
#else
    (void)parent; (void)pos_lane; (void)ancestor_mask; (void)R;
#endif
#if DYNAMO_HAS_MOE_DISPATCHER
    maybe_set_tree_topo(impl_->moe, parent, pos_lane, ancestor_mask, R);
#endif
}

void CompositeKernelRegistry::clear_tree_topology() {
#if DYNAMO_HAS_ATTN_DISPATCHER
    maybe_clear_tree_topo(impl_->attn);
#endif
#if DYNAMO_HAS_MOE_DISPATCHER
    maybe_clear_tree_topo(impl_->moe);
#endif
}

void CompositeKernelRegistry::encode_tree_commit_compact(MetalCommandStream& s,
                                                         const SequenceKVState& slot,
                                                         const KVCacheManager& kv_mgr,
                                                         uint32_t pos0,
                                                         uint32_t kv_page_tokens,
                                                         const uint32_t win_lanes[16],
                                                         uint32_t win_len,
                                                         uint32_t num_cand_rows) {
#if DYNAMO_HAS_ATTN_DISPATCHER
    maybe_encode_tree_compact(impl_->attn, s, slot, kv_mgr, pos0, kv_page_tokens,
                              win_lanes, win_len, num_cand_rows);
#else
    (void)s; (void)slot; (void)kv_mgr; (void)pos0; (void)kv_page_tokens;
    (void)win_lanes; (void)win_len; (void)num_cand_rows;
#endif
}

// ============================================================================
// InklingGraph — Exact 48-Visit `inkling2_loop` Forward Engine
// ============================================================================
InklingGraph::InklingGraph(const EngineConfig& cfg,
                           const DynamoWeights& weights,
                           MetalDevice& device,
                           MetalCommandStream& stream,
                           KernelRegistry& kernels,
                           KVCacheManager& kv_mgr,
                           MemoryArena& arena)
    : cfg_(cfg),
      weights_(weights),
      device_(device),
      stream_(stream),
      kernels_(kernels),
      kv_mgr_(kv_mgr),
      arena_(arena),
      head_screen_enabled_(cfg.spec.enable_head_screen),
      max_chunk_rows_([]() {
          if (const char* s = std::getenv("DYNAMO_MAX_CHUNK_ROWS")) {
              const uint32_t v = static_cast<uint32_t>(std::strtoul(s, nullptr, 10));
              if (v >= 16u && v <= 8192u) return v;
          }
          return 0u;
      }() ? std::max<uint32_t>({cfg.prefill_chunk, cfg.busy_chunk, cfg.max_num_seqs, 64u,
                                static_cast<uint32_t>(std::strtoul(std::getenv("DYNAMO_MAX_CHUNK_ROWS"), nullptr, 10))})
          : std::max<uint32_t>({cfg.prefill_chunk, cfg.busy_chunk, cfg.max_num_seqs,
                                (cfg.prefill_chunk > 2080u)
                                    ? ((std::getenv("DYNAMO_NO_V011_PACKED_CAP") != nullptr)
                                           ? (cfg.prefill_chunk + 128u)
                                           : std::max<uint32_t>(cfg.prefill_chunk + 128u, 4864u))
                                    : ((cfg.prefill_chunk >= 2048u) ? 2080u : 64u)})) {}

Status InklingGraph::init() {
    comp_kernels_ = dynamic_cast<CompositeKernelRegistry*>(&kernels_);
    // Load lightweight embed_norm + rmsnorm pipelines if metallib is loaded (graceful in mock tests)
    if (device_.get_pipeline("dspark_embed_norm", &pl_embed_norm_).ok() &&
        device_.get_pipeline("dspark_rmsnorm", &pl_rmsnorm_).ok()) {
        has_embed_pipeline_ = true;
    }
    if (device_.get_pipeline("dspark_batch_loop_msg_pre", &pl_batch_loop_msg_pre_).ok() &&
        device_.get_pipeline("dspark_batch_visit_prep_pair", &pl_batch_visit_prep_).ok() &&
        device_.get_pipeline("dspark_batch_mix_route_part", &pl_batch_mix_route_part_).ok() &&
        device_.get_pipeline("dspark_batch_loop_down", &pl_batch_loop_down_).ok() &&
        device_.get_pipeline("dspark_batch_loop_gf_y", &pl_batch_loop_gf_y_).ok() &&
        device_.get_pipeline("dspark_batch_loop_norm", &pl_batch_loop_norm_).ok() &&
        device_.get_pipeline("dspark_batch_route_union", &pl_batch_route_union_).ok() &&
        device_.get_pipeline("dspark_batch_conv_next_mix_fused", &pl_batch_conv_next_mix_).ok()) {
        constexpr uint32_t kMaxFastBatch = 64u;
        const uint32_t d_hidden = weights_.config().dims.hidden_size;
        const uint32_t g_rank   = weights_.config().dims.gate_rank;
        const uint32_t n_exp    = weights_.config().dims.num_experts;
        if (device_.alloc_private(3ULL * kMaxFastBatch * 2ULL * d_hidden * sizeof(uint16_t), 128ULL, &batch_pair_buf_).ok() &&
            device_.alloc_private(3ULL * kMaxFastBatch * d_hidden * sizeof(float), 128ULL, &batch_dest_buf_).ok() &&
            device_.alloc_private(3ULL * 18ULL * kMaxFastBatch * g_rank * sizeof(float), 128ULL, &batch_h_buf_).ok() &&
            device_.alloc_private(3ULL * kMaxFastBatch * d_hidden * sizeof(float), 128ULL, &batch_y_ws_).ok() &&
            device_.alloc_private(3ULL * kMaxFastBatch * 72ULL * sizeof(float), 128ULL, &batch_ss_ws_).ok() &&
            device_.alloc_private(18ULL * static_cast<uint64_t>(kMaxFastBatch) * n_exp * sizeof(float), 128ULL, &batch_route_logits_).ok() &&
            device_.alloc_shared(1024ULL, 128ULL, &batch_ctr_).ok() &&
            device_.alloc_private(128ULL * 1024ULL, 128ULL, &batch_dummy_).ok()) {
            if (batch_ctr_.host_ptr) std::memset(batch_ctr_.host_ptr, 0, batch_ctr_.size);
            has_batch_pipelines_ = true;
            has_batch_loop_fused_norm_ =
                device_.get_pipeline("dspark_batch_loop_gf_y_norm", &pl_batch_loop_gf_y_norm_).ok();
            has_batch_route_split_ =
                device_.get_pipeline("dspark_batch_route_logits_nc", &pl_batch_route_logits_nc_).ok() &&
                device_.get_pipeline("dspark_batch_topk_only", &pl_batch_topk_only_).ok();
            has_batch_route_nax_ =
                device_.get_pipeline("dsb_batch_route_nax_logits_sk_m16", &pl_batch_route_nax_sk_m16_).ok() &&
                device_.get_pipeline("dsb_batch_route_nax_logits_sk_m32", &pl_batch_route_nax_sk_m32_).ok() &&
                device_.get_pipeline("dsb_batch_route_nax_logits_sk_m64", &pl_batch_route_nax_sk_m64_).ok() &&
                device_.get_pipeline("dspark_batch_topk_sk", &pl_batch_topk_sk_).ok();
            has_batch_loop_nax_ =
                device_.get_pipeline("dspark_batch_loop_down_nax_sk_m16", &pl_batch_loop_down_nax_sk_m16_).ok() &&
                device_.get_pipeline("dspark_batch_loop_down_nax_sk_m32", &pl_batch_loop_down_nax_sk_m32_).ok() &&
                device_.get_pipeline("dspark_batch_loop_down_nax_sk_m64", &pl_batch_loop_down_nax_sk_m64_).ok() &&
                device_.get_pipeline("dspark_batch_loop_gf_y_nax_sk", &pl_batch_loop_gf_y_nax_sk_).ok() &&
                device_.get_pipeline("dspark_batch_loop_norm_288", &pl_batch_loop_norm_288_).ok();
            has_batch_v080_opt_ =
                has_batch_route_nax_ && has_batch_loop_nax_ &&
                device_.get_pipeline("dsb_batch_loop_norm_route_nax_sk_m16", &pl_batch_loop_norm_route_nax_sk_m16_).ok() &&
                device_.get_pipeline("dspark_batch_loop_gf_y_nax_bn64_m16", &pl_batch_loop_gf_y_nax_bn64_m16_).ok() &&
                device_.get_pipeline("dspark_batch_loop_gf_y_nax_bn64_m32", &pl_batch_loop_gf_y_nax_bn64_m32_).ok();
            has_batch_v090_opt_ =
                has_batch_v080_opt_ &&
                device_.get_pipeline("dspark_batch_embed_l0_norm", &pl_batch_embed_l0_norm_).ok() &&
                device_.get_pipeline("dspark_batch_loop_msg_pre_288", &pl_batch_loop_msg_pre_288_).ok() &&
                device_.get_pipeline("dspark_batch_visit_prep_pair_288_copy", &pl_batch_visit_prep_288_copy_).ok() &&
                device_.get_pipeline("dspark_batch_conv_next_mix_v090", &pl_batch_conv_next_mix_v090_).ok() &&
                device_.get_pipeline("dspark_batch_topk_sk_nowrite", &pl_batch_topk_sk_nowrite_).ok() &&
                device_.get_pipeline("dsb_batch_route_bn32_sk_m16", &pl_batch_route_bn32_sk_m16_).ok() &&
                device_.get_pipeline("dsb_batch_route_bn32_sk_m32", &pl_batch_route_bn32_sk_m32_).ok() &&
                device_.get_pipeline("dsb_batch_route_bn32_sk_m64", &pl_batch_route_bn32_sk_m64_).ok() &&
                device_.get_pipeline("dsb_batch_loop_norm_route_bn32_sk_m16", &pl_batch_loop_norm_route_bn32_sk_m16_).ok() &&
                device_.get_pipeline("dsb_batch_loop_norm_route_bn32_sk_m32", &pl_batch_loop_norm_route_bn32_sk_m32_).ok() &&
                device_.get_pipeline("dsb_batch_loop_norm_route_bn32_sk_m64", &pl_batch_loop_norm_route_bn32_sk_m64_).ok() &&
                device_.get_pipeline("dspark_batch_loop_gf_y_nax_bn64_half_m16", &pl_batch_loop_gf_y_nax_bn64_half_m16_).ok() &&
                device_.get_pipeline("dspark_batch_loop_gf_y_nax_bn64_half_m32", &pl_batch_loop_gf_y_nax_bn64_half_m32_).ok() &&
                device_.get_pipeline("dspark_batch_loop_norm_288_half", &pl_batch_loop_norm_288_half_).ok();
            has_batch_inproj_aux_v090_ =
                device_.get_pipeline("dsb_batch_inproj_aux_fp8_nax_m16", &pl_batch_inproj_aux_fp8_nax_m16_).ok() &&
                device_.get_pipeline("dsb_batch_inproj_aux_fp8_nax_m32", &pl_batch_inproj_aux_fp8_nax_m32_).ok() &&
                device_.get_pipeline("dsb_batch_inproj_aux_fp8_nax_m64", &pl_batch_inproj_aux_fp8_nax_m64_).ok();
            has_batch_visit_prep_288_ =
                device_.get_pipeline("dspark_batch_visit_prep_pair_288", &pl_batch_visit_prep_288_).ok();
            has_batch_conv_next_fast_ =
                device_.get_pipeline("dspark_batch_conv_next_mix_fast", &pl_batch_conv_next_mix_fast_).ok();
            has_r8_exact_opt_ =
                device_.get_pipeline("dspark_r8_loop_prep_pair", &pl_r8_loop_prep_pair_).ok() &&
                device_.get_pipeline("dspark_r8_ctrl_down_exact", &pl_r8_ctrl_down_exact_).ok() &&
                device_.get_pipeline("dspark_r8_loop_gf_exact", &pl_r8_loop_gf_exact_).ok() &&
                device_.get_pipeline("dspark_r8_loop_norm_256", &pl_r8_loop_norm_256_).ok() &&
                device_.get_pipeline("dspark_r8_sconv_mlp_norm_exact", &pl_r8_sconv_mlp_norm_exact_).ok() &&
                device_.get_pipeline("dspark_r8_route_exact", &pl_r8_route_exact_).ok() &&
                device_.get_pipeline("dspark_r8_topk_union_exact", &pl_r8_topk_union_exact_).ok();
            if (device_.get_pipeline("dsb_packed_sconv_ring_write", &pl_packed_sconv_ring_write_).ok() &&
                device_.get_pipeline("dsb_packed_save_rows", &pl_packed_save_rows_).ok() &&
                device_.get_pipeline("dsb_packed_scatter_rows", &pl_packed_scatter_rows_).ok() &&
                device_.get_pipeline("dsb_packed_fix_mix_route", &pl_packed_fix_mix_route_).ok() &&
                device_.get_pipeline("dsb_packed_fix_route_nax_topk", &pl_packed_fix_route_nax_topk_).ok() &&
                device_.get_pipeline("dsb_packed_fix_conv_next_mix", &pl_packed_fix_conv_next_mix_).ok() &&
                device_.alloc_private(19ULL * d_hidden * sizeof(uint16_t), 128ULL, &packed_dummy_conv_ring_).ok() &&
                device_.alloc_private(48ULL * d_hidden * sizeof(uint16_t), 128ULL, &packed_saved_partial_).ok() &&
                device_.alloc_private(3ULL * 48ULL * d_hidden * sizeof(float), 128ULL, &packed_fix_msg_).ok() &&
                device_.alloc_private(64ULL * d_hidden * sizeof(uint16_t), 128ULL, &packed_fix_x0_).ok() &&
                device_.alloc_private(64ULL * d_hidden * sizeof(uint16_t), 128ULL, &packed_fix_x1_).ok() &&
                device_.alloc_private(64ULL * d_hidden * sizeof(uint16_t), 128ULL, &packed_fix_x2_).ok() &&
                device_.alloc_private(64ULL * kTopKExperts * sizeof(int32_t), 128ULL, &packed_fix_ids_).ok() &&
                device_.alloc_private(64ULL * kTopKExperts * sizeof(float), 128ULL, &packed_fix_wts_).ok()) {
                has_packed_fix_pipelines_ = true;
            }
            const size_t nv = weights_.config().visits.size();
            if (has_batch_v090_opt_ &&
                device_.get_pipeline("dsb_v010_loop_norm_route_bn16_sk_z", &pl_v010_loop_norm_route_bn16_sk_z_).ok() &&
                device_.get_pipeline("dsb_v010_msg_pre_norm_288", &pl_v010_msg_pre_norm_288_).ok() &&
                device_.get_pipeline("dsb_v010_mix_route_part_slim", &pl_v010_mix_route_part_slim_).ok() &&
                device_.get_pipeline("dsb_v010_conv_next_mix_slim", &pl_v010_conv_next_mix_slim_).ok() &&
                device_.get_pipeline("dsb_v010_visit_prep_slim", &pl_v010_visit_prep_slim_).ok() &&
                device_.get_pipeline("dsb_v010_loop_down_nax_sk_split_m16", &pl_v010_loop_down_nax_sk_split_m16_).ok() &&
                device_.get_pipeline("dsb_v010_loop_down_nax_sk_split_m32", &pl_v010_loop_down_nax_sk_split_m32_).ok() &&
                device_.get_pipeline("dsb_v010_loop_down_nax_sk_split_m64", &pl_v010_loop_down_nax_sk_split_m64_).ok() &&
                device_.get_pipeline("dsb_v010_loop_gf_y_nax_bn64_direct_bf16_m16", &pl_v010_loop_gf_y_nax_bn64_direct_bf16_m16_).ok() &&
                device_.get_pipeline("dsb_v010_loop_gf_y_nax_bn64_direct_bf16_m32", &pl_v010_loop_gf_y_nax_bn64_direct_bf16_m32_).ok() &&
                device_.alloc_private(48ULL * kMaxFastBatch * d_hidden * sizeof(uint16_t), 128ULL, &batch_msgs_norm_buf_).ok() &&
                device_.alloc_shared(static_cast<uint64_t>(nv) * 256ULL, 256ULL, &batch_conv_attn_ptrs_).ok() &&
                device_.alloc_shared(static_cast<uint64_t>(nv) * 256ULL, 256ULL, &batch_conv_mlp_ptrs_).ok()) {
                has_batch_v010_opt_ = true;
            }
            if (has_batch_v010_opt_ && has_packed_fix_pipelines_ &&
                device_.get_pipeline("dsb_v011_packed_loop_msg_coeffs", &pl_v011_pk_loop_msg_coeffs_).ok() &&
                device_.get_pipeline("dsb_v011_packed_visit_prep_u", &pl_v011_pk_visit_prep_u_).ok() &&
                device_.get_pipeline("dsb_v011_packed_mix_route_part", &pl_v011_pk_mix_route_part_).ok() &&
                device_.get_pipeline("dsb_v011_packed_conv_next_mix", &pl_v011_pk_conv_next_mix_).ok() &&
                device_.get_pipeline("dsb_v011_packed_ctrl_down_dequant", &pl_v011_pk_ctrl_down_dequant_).ok() &&
                device_.get_pipeline("dsb_v011_packed_loop_down_implicit", &pl_v011_pk_loop_down_implicit_).ok() &&
                device_.get_pipeline("dsb_v011_packed_loop_gf_y_implicit", &pl_v011_pk_loop_gf_y_implicit_).ok() &&
                device_.get_pipeline("dsb_v011_packed_loop_gf_y_implicit_bf16", &pl_v011_pk_loop_gf_y_implicit_bf16_).ok() &&
                device_.get_pipeline("dsb_v011_packed_loop_norm_y_half", &pl_v011_pk_loop_norm_y_half_).ok() &&
                device_.get_pipeline("dsb_v011_packed_route_nax_topk", &pl_v011_pk_route_nax_topk_).ok() &&
                device_.get_pipeline("dsb_v011_packed_loop_norm_route_nax_topk", &pl_v011_pk_loop_norm_route_nax_topk_).ok()) {
                has_v011_packed_opt_ = true;
            }
            if (has_v011_packed_opt_ &&
                device_.get_pipeline("dsb_v012_packed_loop_msg_coeffs_hybrid", &pl_v012_pk_loop_msg_coeffs_hybrid_).ok() &&
                device_.get_pipeline("dsb_v012_packed_loop_down_implicit_b01", &pl_v012_pk_loop_down_implicit_b01_).ok() &&
                device_.get_pipeline("dsb_v012_packed_loop_gf_y_implicit_bf16_b01", &pl_v012_pk_loop_gf_y_implicit_bf16_b01_).ok() &&
                device_.get_pipeline("dsb_v012_packed_mix_route_part", &pl_v012_pk_mix_route_part_).ok() &&
                device_.get_pipeline("dsb_v012_packed_conv_next_mix", &pl_v012_pk_conv_next_mix_).ok() &&
                device_.get_pipeline("dsb_v012_packed_visit_prep_u", &pl_v012_pk_visit_prep_u_).ok()) {
                has_v012_packed_opt_ = true;
            }
            if (has_batch_v010_opt_ &&
                device_.get_pipeline("dsb_v011_p12_decode_bf16", &pl_v011_p12_decode_bf16_).ok() &&
                device_.get_pipeline("dsb_v011_loop_down_nax_sk_direct_bf16_m16", &pl_v011_loop_down_nax_sk_direct_bf16_m16_).ok() &&
                device_.get_pipeline("dsb_v011_loop_down_nax_sk_direct_bf16_m32", &pl_v011_loop_down_nax_sk_direct_bf16_m32_).ok() &&
                device_.get_pipeline("dsb_v011_loop_down_nax_sk_direct_bf16_m64", &pl_v011_loop_down_nax_sk_direct_bf16_m64_).ok()) {
                has_batch_v011_opt_ = true;
            }
            if (has_batch_v011_opt_ && has_batch_inproj_aux_v090_ &&
                device_.get_pipeline("dsb_v012_loop_norm_route_bn16_sk_m16", &pl_v012_loop_norm_route_bn16_sk_m16_).ok() &&
                device_.get_pipeline("dsb_v012_inproj_aux_fp8_nax_direct_m16", &pl_v012_inproj_aux_fp8_nax_direct_m16_).ok()) {
                has_batch_v012_opt_ = true;
            }
            // One-time lossless P12 -> BF16 decode cache for core ctrl.{down,gain,forget} (~54 MiB, <1.5 ms at load).
            // Unlocks zero-P12-unpack direct-device BF16 NAX across Fast-Batch & Packed Prefill (100% bit-exact!).
            const auto& mdims = weights_.config().dims;
            const uint32_t core_cnt = (mdims.core_end > mdims.core_start && mdims.core_end <= weights_.layers().size())
                                          ? (mdims.core_end - mdims.core_start) : 0u;
            const bool no_ctrl_cache = (std::getenv("DYNAMO_NO_V011_CTRL_BF16_CACHE") != nullptr);
            if (!no_ctrl_cache && has_batch_v011_opt_ && core_cnt > 0u && core_cnt <= 16u &&
                (d_hidden & 7u) == 0u && (g_rank & 7u) == 0u) {
                bool need_decode = false;
                bool all_supported = true;
                for (uint32_t c = 0u; c < core_cnt && all_supported; ++c) {
                    const LayerWeights& clw = weights_.layers()[mdims.core_start + c];
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        const QuantWeightView* qs[3] = {&clw.ctrl[ci].down, &clw.ctrl[ci].gain, &clw.ctrl[ci].forget};
                        for (int k = 0; k < 3; ++k) {
                            if (qs[k]->quant_kind == QuantKind::P12_Lossless) {
                                if (!qs[k]->data.valid() || !qs[k]->scales.valid()) { all_supported = false; break; }
                                need_decode = true;
                            } else if (qs[k]->quant_kind != QuantKind::None || !qs[k]->data.valid()) {
                                all_supported = false;
                                break;
                            }
                        }
                    }
                }
                if (all_supported && !need_decode) {
                    for (uint32_t c = 0u; c < core_cnt; ++c) {
                        const LayerWeights& clw = weights_.layers()[mdims.core_start + c];
                        for (uint32_t ci = 0u; ci < 4u; ++ci) {
                            ctrl_bf16_cache_[c][ci].down   = clw.ctrl[ci].down;
                            ctrl_bf16_cache_[c][ci].gain   = clw.ctrl[ci].gain;
                            ctrl_bf16_cache_[c][ci].forget = clw.ctrl[ci].forget;
                        }
                    }
                    has_ctrl_bf16_cache_ = true;
                } else if (all_supported && need_decode) {
                    const uint64_t down_b = (static_cast<uint64_t>(g_rank) * (2ULL * d_hidden) * 2ULL + 127ULL) & ~127ULL;
                    const uint64_t gf_b   = (static_cast<uint64_t>(d_hidden) * g_rank * 2ULL + 127ULL) & ~127ULL;
                    const uint64_t per_c  = down_b + 2ULL * gf_b;
                    const uint64_t total_b = static_cast<uint64_t>(core_cnt) * 4ULL * per_c;
                    if (device_.alloc_private(total_b, 128ULL, &ctrl_bf16_buf_).ok() && stream_.begin_frame().ok()) {
                        struct DsbP12DecodeParamsHost { uint32_t rows, cols; };
                        auto mk_bf16 = [](const BufferView& bv, uint32_t rows, uint32_t cols) {
                            QuantWeightView v{};
                            v.data = bv;
                            v.quant_kind = QuantKind::None;
                            v.rows = rows;
                            v.cols = cols;
                            return v;
                        };
                        uint64_t off = 0ULL;
                        for (uint32_t c = 0u; c < core_cnt; ++c) {
                            const LayerWeights& clw = weights_.layers()[mdims.core_start + c];
                            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                                auto decode_one = [&](const QuantWeightView& src, uint32_t rows, uint32_t cols, uint64_t bytes) -> QuantWeightView {
                                    if (src.quant_kind == QuantKind::None) return src;
                                    BufferView dst = ctrl_bf16_buf_.view(off, bytes);
                                    off += bytes;
                                    DsbP12DecodeParamsHost dp{rows, cols};
                                    const BufferView bufs[3] = {src.data, src.scales, dst};
                                    const uint32_t nth = ((cols >> 3u) <= 32u) ? 32u : 256u;
                                    stream_.dispatch_threadgroups(pl_v011_p12_decode_bf16_, rows, 1u, 1u,
                                                                  nth, 1u, 1u, bufs, 3u, &dp, sizeof(dp));
                                    return mk_bf16(dst, rows, cols);
                                };
                                ctrl_bf16_cache_[c][ci].down   = decode_one(clw.ctrl[ci].down,   g_rank,   2u * d_hidden, down_b);
                                ctrl_bf16_cache_[c][ci].gain   = decode_one(clw.ctrl[ci].gain,   d_hidden, g_rank,        gf_b);
                                ctrl_bf16_cache_[c][ci].forget = decode_one(clw.ctrl[ci].forget, d_hidden, g_rank,        gf_b);
                            }
                        }
                        uint64_t ev = 0;
                        if (stream_.commit(&ev).ok() && stream_.wait_event(ev).ok()) {
                            has_ctrl_bf16_cache_ = true;
                        }
                    }
                }
            }
            // v0.13.0 Fast-Batch Dispatch Collapse pipelines (`R <= 8`, -94d) + precomputed h_msg & BF16 h buffers
            if (has_batch_v012_opt_ && has_ctrl_bf16_cache_ && core_cnt > 0u && core_cnt <= 12u && g_rank == 64u &&
                device_.get_pipeline("dsb_v013_batch_precomp_h_msg", &pl_v013_batch_precomp_h_msg_).ok() &&
                device_.get_pipeline("dsb_v013_batch_mix_route_down_m1", &pl_v013_batch_mix_route_down_m1_).ok() &&
                device_.get_pipeline("dsb_v013_batch_mix_route_down_m2", &pl_v013_batch_mix_route_down_m2_).ok() &&
                device_.get_pipeline("dsb_v013_batch_conv_next_mix_down_m1", &pl_v013_batch_conv_next_mix_down_m1_).ok() &&
                device_.get_pipeline("dsb_v013_batch_conv_next_mix_down_m2", &pl_v013_batch_conv_next_mix_down_m2_).ok() &&
                device_.get_pipeline("dsb_v013_batch_visit_prep_down_m1", &pl_v013_batch_visit_prep_down_m1_).ok() &&
                device_.get_pipeline("dsb_v013_batch_visit_prep_down_m2", &pl_v013_batch_visit_prep_down_m2_).ok() &&
                device_.get_pipeline("dsb_v013_loop_gf_y_bf16_h_m16", &pl_v013_loop_gf_y_bf16_h_m16_).ok() &&
                device_.get_pipeline("dsb_v013_batch_mix_route_base_1disp_m1", &pl_v013_batch_mix_route_base_1disp_m1_).ok() &&
                device_.get_pipeline("dsb_v013_batch_mix_route_base_1disp_m2", &pl_v013_batch_mix_route_base_1disp_m2_).ok() &&
                device_.alloc_private(48ULL * kMaxFastBatch * g_rank * sizeof(float), 128ULL, &batch_h_msg_buf_).ok() &&
                device_.alloc_private(3ULL * 80ULL * g_rank * sizeof(uint16_t), 128ULL, &batch_h_bf16_buf_).ok() &&
                device_.alloc_shared(48ULL * sizeof(uint64_t), 128ULL, &batch_ctrl_wr_ptrs_).ok()) {
                auto* wrp = static_cast<uint64_t*>(batch_ctrl_wr_ptrs_.host_ptr);
                bool wr_ok = (wrp != nullptr);
                const uint64_t dummy_addr = batch_dummy_.view().gpu_addr;
                for (uint32_t s = 0u; s < 48u && wr_ok; ++s) {
                    const uint32_t c = s >> 2u, ci = s & 3u;
                    if (c < core_cnt) {
                        const uint64_t base_addr = ctrl_bf16_cache_[c][ci].down.data.gpu_addr;
                        if (base_addr == 0ULL) { wr_ok = false; break; }
                        wrp[s] = base_addr + static_cast<uint64_t>(d_hidden) * 2ULL;
                    } else {
                        wrp[s] = dummy_addr;
                    }
                }
                has_v013_batch_opt_ = wr_ok;
            }
            if (has_v012_packed_opt_ &&
                device_.get_pipeline("dsb_v013_packed_loop_full_route_msgu", &pl_v013_pk_loop_full_route_msgu_).ok()) {
                has_v013_packed_fuse_ = true;
            }
            if (has_v013_packed_fuse_ &&
                device_.get_pipeline("dsb_v014_packed_loop_down_implicit_b01_s3_m32", &pl_v014_pk_loop_down_implicit_b01_s3_m32_).ok()) {
                has_v014_packed_opt_ = true;
            }
            if (has_v014_packed_opt_ &&
                device_.get_pipeline("dsb_v016_packed_loop_full_route_msgu", &pl_v016_pk_loop_full_route_msgu_).ok()) {
                has_v016_packed_opt_ = true;
            }
            if (has_v013_batch_opt_ &&
                device_.get_pipeline("dsb_v014_inproj_aux_fp8_nax_direct_m32", &pl_v014_inproj_aux_fp8_nax_direct_m32_).ok() &&
                device_.get_pipeline("dsb_v014_loop_gf_y_nax_bn64_dual_m16", &pl_v014_loop_gf_y_nax_bn64_dual_m16_).ok()) {
                has_v014_batch_opt_ = true;
            }
            if (has_v014_batch_opt_ &&
                device_.get_pipeline("dsb_v015_conv_next_mix_slim_u4", &pl_v015_conv_next_mix_slim_u4_).ok() &&
                device_.get_pipeline("dsb_v015_loop_norm_288_f32_u4", &pl_v015_loop_norm_288_f32_u4_).ok()) {
                has_v015_batch_opt_ = true;
            }
            if (has_v015_batch_opt_ &&
                device_.get_pipeline("dsb_v016_mix_route_part_slim_u4", &pl_v016_mix_route_part_slim_u4_).ok()) {
                has_v016_batch_opt_ = true;
            }
            if (has_v016_batch_opt_ &&
                device_.get_pipeline("dsb_v017_loop_down_nax_sk_left_bf16_m32", &pl_v017_loop_down_nax_sk_left_bf16_m32_).ok() &&
                device_.get_pipeline("dsb_v017_loop_down_nax_sk_left_bf16_m64", &pl_v017_loop_down_nax_sk_left_bf16_m64_).ok()) {
                has_v017_batch_opt_ = true;
            }
            batch_conv_attn_views_.resize(nv * 16u);
            batch_conv_mlp_views_.resize(nv * 16u);
            const uint64_t desc_bytes = static_cast<uint64_t>(nv) * 16ULL * 64ULL;
            const bool got_m1_h24 = device_.get_pipeline("ink_attn_decode_m1_h24_batch", &pl_batch_attn_m1_h24_).ok();
            const bool got_m1_g3  = device_.get_pipeline("ink_attn_decode_m1_g3_batch", &pl_batch_attn_m1_g3_).ok();
            const bool got_mr2_g3 = device_.get_pipeline("ink_attn_decode_mr2_g3_batch", &pl_batch_attn_mr2_g3_).ok();
            const bool got_mr3_g3 = device_.get_pipeline("ink_attn_decode_mr3_g3_batch", &pl_batch_attn_mr3_g3_).ok();
            const bool got_mr4_g3 = device_.get_pipeline("ink_attn_decode_mr4_g3_batch", &pl_batch_attn_mr4_g3_).ok();
            const bool got_mr6_g3 = device_.get_pipeline("ink_attn_decode_mr6_g3_batch", &pl_batch_attn_mr6_g3_).ok();
            if ((got_m1_h24 || got_m1_g3 || got_mr2_g3 || got_mr3_g3 || got_mr4_g3 || got_mr6_g3) &&
                device_.alloc_shared(std::max<uint64_t>(desc_bytes, 4096ULL), 128ULL, &batch_attn_descs_).ok()) {
                has_batch_attn_h24_    = got_m1_h24;
                has_batch_attn_g3_     = got_m1_g3;
                has_batch_attn_mr2_g3_ = got_mr2_g3;
                has_batch_attn_mr3_g3_ = got_mr3_g3;
                has_batch_attn_mr4_g3_ = got_mr4_g3;
                has_batch_attn_mr6_g3_ = got_mr6_g3;
            }
            const uint64_t wht_desc_bytes = static_cast<uint64_t>(nv) * 16ULL * 96ULL;
            const bool got_m1_wht  = device_.get_pipeline("ink_attn_decode_m1_wht_g3_batch", &pl_batch_attn_m1_wht_g3_).ok();
            const bool got_mr2_wht = device_.get_pipeline("ink_attn_decode_mr2_wht_g3_batch", &pl_batch_attn_mr2_wht_g3_).ok();
            const bool got_mr3_wht = device_.get_pipeline("ink_attn_decode_mr3_wht_g3_batch", &pl_batch_attn_mr3_wht_g3_).ok();
            const bool got_mr4_wht = device_.get_pipeline("ink_attn_decode_mr4_wht_g3_batch", &pl_batch_attn_mr4_wht_g3_).ok();
            const bool got_mr6_wht = device_.get_pipeline("ink_attn_decode_mr6_wht_g3_batch", &pl_batch_attn_mr6_wht_g3_).ok();
            if ((got_m1_wht || got_mr2_wht || got_mr3_wht || got_mr4_wht || got_mr6_wht) &&
                device_.alloc_shared(std::max<uint64_t>(wht_desc_bytes, 4096ULL), 128ULL, &batch_attn_wht_descs_).ok()) {
                has_batch_attn_m1_wht_g3_  = got_m1_wht;
                has_batch_attn_mr2_wht_g3_ = got_mr2_wht;
                has_batch_attn_mr3_wht_g3_ = got_mr3_wht;
                has_batch_attn_mr4_wht_g3_ = got_mr4_wht;
                has_batch_attn_mr6_wht_g3_ = got_mr6_wht;
            }
        }
    }

    {
        const auto& dims = weights_.config().dims;
        auto q_ok = [](QuantKind q) {
            return q == QuantKind::None || q == QuantKind::P12_Lossless || q == QuantKind::FP8_PerRow;
        };
        bool ok = (dims.hidden_size <= 2304u) && ((dims.hidden_size & 7u) == 0u) &&
                  (dims.gate_rank == 64u) && (dims.num_experts <= 128u);
        for (const auto& ve : weights_.config().visits) {
            if (!ok) break;
            if (!ve.is_looped) continue;
            const LayerWeights& lw = weights_.layers()[ve.layer_idx];
            if (!q_ok(lw.ctrl[3].down.quant_kind) ||
                !q_ok(lw.ctrl[3].gain.quant_kind) ||
                !q_ok(lw.ctrl[3].forget.quant_kind)) {
                ok = false;
                break;
            }
            for (int c = 0; c < 3; ++c) {
                if (!q_ok(lw.ctrl[c].down.quant_kind) ||
                    !q_ok(lw.ctrl[c].gain.quant_kind) ||
                    !q_ok(lw.ctrl[c].forget.quant_kind)) {
                    ok = false;
                    break;
                }
            }
            if (lw.ctrl[0].down.quant_kind   != lw.ctrl[1].down.quant_kind ||
                lw.ctrl[0].down.quant_kind   != lw.ctrl[2].down.quant_kind ||
                lw.ctrl[0].gain.quant_kind   != lw.ctrl[1].gain.quant_kind ||
                lw.ctrl[0].gain.quant_kind   != lw.ctrl[2].gain.quant_kind ||
                lw.ctrl[0].forget.quant_kind != lw.ctrl[1].forget.quant_kind ||
                lw.ctrl[0].forget.quant_kind != lw.ctrl[2].forget.quant_kind) {
                ok = false;
            }
        }
        batch_weights_supported_ = ok;
    }

    const uint32_t T = max_chunk_rows_;
    const uint32_t D = weights_.config().dims.hidden_size;
    const uint32_t V = weights_.config().dims.vocab_size_real;
    const uint32_t core_layers = weights_.config().dims.core_end - weights_.config().dims.core_start;
    max_plp_rows_ = std::min<uint32_t>(T, 64u); // Bounds logits_buf_ to <= 51 MiB

    auto a = [&](uint64_t bytes, BufferView* out) -> Status {
        return arena_.alloc(align_up_128(std::max<uint64_t>(bytes, 128ULL)), kDynamoTensorAlign, out);
    };

    Status st;
    // AttnRes block banks (4 blocks) + running partial + prelude backup + final hidden + 4 DSpark taps
    if (!(st = a(4ULL * T * D * 2ULL, &blocks_buf_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &partial_buf_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &prelude_partial_buf_)).ok()) return st;
    if (!(st = a(static_cast<uint64_t>(core_layers) * 4ULL * T * D * sizeof(float), &pass_msgs_buf_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &h_final_buf_)).ok()) return st;
    // v0.17.0: +16 slack rows on tap_bufs_ so 2048/4096-aligned prefill chunks still keep Step-1 R=2 fast-TTFT contiguous tap append!
    const uint64_t tap_rows_cap = static_cast<uint64_t>(T) + 16ULL;
    for (int i = 0; i < 4; ++i) {
        if (!(st = a(tap_rows_cap * D * 2ULL, &tap_bufs_[i])).ok()) return st;
    }

    // Per-visit activations & attention scratch
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_x_q_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_x_k_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_x_v_)).ok()) return st;
    if (!(st = a(1ULL * T * kQDim * 2ULL, &scratch_q_)).ok()) return st;
    if (!(st = a(1ULL * T * kRDim * 2ULL, &scratch_r_)).ok()) return st;
    if (!(st = a(1ULL * T * kQDim * 2ULL, &scratch_gate_)).ok()) return st;
    if (!(st = a(1ULL * T * kNumQHeads * 2ULL, &scratch_sink_)).ok()) return st; // [T, 24] BF16 per #41/#42!
    if (!(st = a(1ULL * T * kKVDim * 2ULL, &scratch_k_)).ok()) return st;
    if (!(st = a(1ULL * T * kKVDim * 2ULL, &scratch_v_)).ok()) return st;
    if (!(st = a(1ULL * T * kDynTapDim * 2ULL, &scratch_k_taps_)).ok()) return st;
    if (!(st = a(1ULL * T * kDynTapDim * 2ULL, &scratch_v_taps_)).ok()) return st;
    if (!(st = a(1ULL * T * kQDim * 2ULL, &scratch_attn_gated_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_attn_proj_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_attn_conv_)).ok()) return st;
    split_kv_per_seq_ = align_up_128(36ULL * kNumQHeads * (kHeadDim + 8ULL) * sizeof(float));
    const uint32_t split_kv_slots = std::max<uint32_t>(cfg_.max_num_seqs, 64u);
    if (!(st = a(static_cast<uint64_t>(split_kv_slots) * split_kv_per_seq_, &scratch_split_kv_)).ok()) return st;
    if (!(st = a(1ULL * T * (kQDim + kRDim + 2ULL * kKVDim) * 2ULL, &scratch_prefill_ws_)).ok()) return st;

    // MoE router, union table (3088 B per #41/#42), indirect grid (32 B per #41/#42), and experts scratch
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_mlp_in_)).ok()) return st;
    if (!(st = a(1ULL * T * kTopKExperts * sizeof(int32_t), &scratch_expert_ids_)).ok()) return st;
    if (!(st = a(1ULL * T * kTopKExperts * sizeof(float), &scratch_expert_wts_)).ok()) return st;
    if (!(st = a(8192ULL, &scratch_union_table_)).ok()) return st;
    if (!(st = a(32ULL, &scratch_indirect_grid_)).ok()) return st;
    if (!(st = a(64ULL, &scratch_tg_counter_)).ok()) return st;
    // Size 3x (`mid_bytes + ypair_bytes` where H = 2*I) so T>=16 prefill hits grouped NAX `*_nax_dn` (#82).
    if (!(st = a(3ULL * T * kTopKExperts * kIntermediateSize * 2ULL, &scratch_moe_mid_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_half_x_)).ok()) return st;
    if (!(st = a(1ULL * T * D * 2ULL, &scratch_moe_out_)).ok()) return st;

    // LM Head, Sampler, DSpark & TokenFeedbackRing
    if (!(st = a(1ULL * T * sizeof(int32_t), &token_ids_in_)).ok()) return st;
    if (!(st = a(1ULL * max_plp_rows_ * V * sizeof(float), &logits_buf_)).ok()) return st;
    if (!(st = a(16ULL * 65ULL * sizeof(int32_t), &head_screen_cands_)).ok()) return st;
    if (!(st = a(16ULL * sizeof(int32_t), &head_screen_out_id_)).ok()) return st;
    if (!(st = a(16ULL * sizeof(float), &head_screen_out_max_)).ok()) return st;
    const uint32_t bias_slots = std::max<uint32_t>(cfg_.max_num_seqs, 32u);
    if (!(st = a(static_cast<uint64_t>(bias_slots) * 256ULL * sizeof(int32_t), &bias_ids_buf_)).ok()) return st;
    if (!(st = a(static_cast<uint64_t>(bias_slots) * 256ULL * sizeof(float), &bias_vals_buf_)).ok()) return st;
    if (!(st = a(128ULL * sizeof(int32_t), &draft_ids_buf_)).ok()) return st;
    if (!(st = a(128ULL * sizeof(float), &draft_probs_buf_)).ok()) return st;
    if (!(st = a(16ULL * sizeof(uint32_t), &draft_k_buf_)).ok()) return st;
    if (!(st = a(16ULL * D * 2ULL, &anchor_embed_buf_)).ok()) return st;
    if (!(st = a(16ULL * sizeof(int32_t), &dflash_mask_tok_buf_)).ok()) return st;
    if (!(st = a(1ULL * D * 2ULL, &dflash_mask_embed_buf_)).ok()) return st;
    pending_taps_.reserve(16);
    if (!(st = a(64ULL * sizeof(TokenFeedbackSlot), &feedback_ring_)).ok()) return st;
    if (!(st = a(1ULL * max_plp_rows_ * sizeof(int32_t), &plp_prompt_ids_)).ok()) return st;
    if (!(st = a(1ULL * max_plp_rows_ * 65ULL * sizeof(int32_t), &plp_out_ids_)).ok()) return st;
    if (!(st = a(1ULL * max_plp_rows_ * 65ULL * sizeof(float), &plp_out_logprobs_)).ok()) return st;
    if (!(st = a(1ULL * max_plp_rows_ * 65ULL * sizeof(int32_t), &plp_out_ranks_)).ok()) return st;

    // Optional Native Metal 4 DFlash2 Drafter activation via #222 env ABI (`DYNAMO_DFLASH_MODE` / `DYNAMO_DFLASH_DIR`)
    use_dflash_  = false;
    dflash_only_ = false;
    if (cfg_.spec.mode != SpecMode::Off) {
        const char* df_mode = std::getenv("DYNAMO_DFLASH_MODE");
        const char* df_dir  = std::getenv("DYNAMO_DFLASH_DIR");
        const bool explicit_off = (df_mode != nullptr) &&
            (std::strcmp(df_mode, "0") == 0 || std::strcmp(df_mode, "off") == 0);
        const bool explicit_on = (df_mode != nullptr && !explicit_off) ||
            (df_mode == nullptr && df_dir != nullptr && df_dir[0] != '\0');
        if (explicit_on) {
            auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_);
            if (comp != nullptr) {
                std::string hf_default;
                if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0] != '\0') {
                    hf_default = std::string(hub) + "/models--incoai--Inkling-2-Mini-DFlash2";
                } else if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
                    hf_default = std::string(hf_home) + "/hub/models--incoai--Inkling-2-Mini-DFlash2";
                } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
                    hf_default = std::string(home) + "/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2";
                }
                const bool use_raw = (std::getenv("DYNAMO_DFLASH_RAW") != nullptr);
                std::string resolved_dir = (df_dir != nullptr && df_dir[0] != '\0') ? std::string(df_dir) : hf_default;
                if (!use_raw && (resolved_dir.empty() || resolved_dir == hf_default)) {
                    if (::access("weights/dflash2-prequant/model.safetensors", R_OK) == 0) {
                        resolved_dir = std::string("weights/dflash2-prequant");
                    } else if (::access(".worktrees/weights/dflash2-prequant/model.safetensors", R_OK) == 0) {
                        resolved_dir = std::string(".worktrees/weights/dflash2-prequant");
                    }
                }
                if (!comp->dflash().is_ready()) {
                    st = comp->dflash().load_and_init(
                        resolved_dir, device_, std::max<uint32_t>(cfg_.max_num_seqs, 16u));
                    if (!st.ok()) return st;
                }
                const auto& gw = weights_.globals();
                QuantWeightView fp8v{};
                if (gw.has_head_screen && gw.screen_fp8.valid()) {
                    fp8v.data       = gw.screen_fp8;
                    fp8v.scales     = gw.screen_scale;
                    fp8v.rows       = weights_.config().dims.vocab_size_real;
                    fp8v.cols       = D;
                    fp8v.quant_kind = QuantKind::FP8_HeadScreen;
                } else if (gw.unembed.quant_kind == QuantKind::FP8_PerRow && gw.unembed.data.valid()) {
                    fp8v = gw.unembed;
                }
                const QuantWeightView nv4v = weights_.dspark().loaded
                    ? weights_.dspark().draft_unembed
                    : QuantWeightView{};
                comp->dflash().bind_target_heads(fp8v, nv4v, gw.unembed);
                comp->dflash().set_target_weight_tier(weights_.config().weight_tier);
                const QuantWeightView sel_head = comp->dflash().select_head_weight();
                if (!sel_head.data.valid() || !comp->dflash().supports_head_kind(sel_head.quant_kind)) {
                    return Status::Err(ErrorCode::Unsupported,
                                       "DFlash2: unsupported or missing target unembed head weight");
                }

                if (gw.embed.valid()) {
                    const int32_t mask_id = static_cast<int32_t>(comp->dflash().config().mask_token_id);
                    if (dflash_mask_tok_buf_.host_ptr) {
                        std::memcpy(dflash_mask_tok_buf_.host_ptr, &mask_id, sizeof(int32_t));
                    }
                    st = stream_.begin_frame();
                    if (!st.ok()) return st;
                    if (comp->dflash().use_embed_norm() && has_embed_pipeline_) {
                        encode_embed_norm(dflash_mask_tok_buf_, 1u, dflash_mask_embed_buf_);
                    } else {
                        comp->dflash().encode_lookup_embed(
                            stream_, dflash_mask_tok_buf_, 1u, gw.embed, dflash_mask_embed_buf_);
                    }
                    uint64_t ev = 0;
                    st = stream_.commit(&ev);
                    if (!st.ok()) return st;
                    st = stream_.wait_event(ev);
                    if (!st.ok()) return st;
                    comp->dflash().set_mask_embed(dflash_mask_embed_buf_);
                } else if (weights_.dspark().loaded && weights_.dspark().mask_embed.valid()) {
                    comp->dflash().set_mask_embed(weights_.dspark().mask_embed);
                }

                use_dflash_ = true;
                dflash_only_ = (cfg_.spec.mode == SpecMode::DSpark) ||
                    (df_mode != nullptr && std::strcmp(df_mode, "dflash_only") == 0);
                if (std::getenv("DYNAMO_DFLASH_K") != nullptr) {
                    dflash_k_ = comp->dflash().config().block_size - 1u;
                } else if (cfg_.spec.max_draft_k >= 1u && cfg_.spec.max_draft_k <= 15u) {
                    dflash_k_ = cfg_.spec.max_draft_k;
                } else {
                    dflash_k_ = comp->dflash().config().block_size - 1u;
                }
                const char* tree_env = std::getenv("DYNAMO_DFLASH_TREE");
                const bool tree_cap_ok = comp->has_tree_support() &&
                                         comp->dflash().has_tree_build() &&
                                         comp->sampler().has_verify_tree();
                if (tree_env != nullptr && tree_env[0] != '\0') {
                    const bool env_off = (std::strcmp(tree_env, "0") == 0 ||
                                          std::strcmp(tree_env, "off") == 0 ||
                                          std::strcmp(tree_env, "false") == 0 ||
                                          std::strcmp(tree_env, "no") == 0);
                    dflash_tree_enabled_  = !env_off && tree_cap_ok;
                    dflash_tree_force_on_ = !env_off && tree_cap_ok;
                } else {
                    // Per Phase 10 policy (#361/#380): keep --spec dflash on linear chain by default
                    // (0% regression across all tiers & temps); tree stays opt-in via --spec dflash-tree / DYNAMO_DFLASH_TREE=1.
                    dflash_tree_enabled_  = false;
                    dflash_tree_force_on_ = false;
                }
            }
        }
    }

    initialized_ = true;
    return Status::Ok();
}

void InklingGraph::encode_embed_norm(const BufferView& tok_ids_view,
                                     uint32_t num_tokens,
                                     const BufferView& out_x0) {
    if (!has_embed_pipeline_ || num_tokens == 0) return;
    EmbedNormParams ep{};
    ep.num_tokens  = num_tokens;
    ep.hidden_size = weights_.config().dims.hidden_size;
    ep.vocab_size  = weights_.config().dims.vocab_size_real;
    ep.eps         = weights_.config().dims.rms_norm_eps;

    const BufferView bufs[4] = {
        tok_ids_view,
        weights_.globals().embed,
        weights_.globals().embed_norm,
        out_x0,
    };
    stream_.dispatch_threadgroups(pl_embed_norm_, num_tokens, 1, 1, 256, 1, 1,
                                  bufs, 4, &ep, sizeof(ep));
    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
}

bool InklingGraph::can_use_head_screen(const SamplingParams& sp,
                                       const BufferView& grammar_mask,
                                       uint32_t generated_so_far) const noexcept {
    // Exact FP8 HeadScreen MUST ONLY be used on greedy 1-row steps with no mask/bias/ignore_eos!
    if (!head_screen_enabled_ || !weights_.globals().has_head_screen) return false;
    if (sp.temperature > 0.0f) return false;
    if (grammar_mask.valid()) return false;
    if (!sp.logit_bias.empty()) return false;
    if (sp.ignore_eos || generated_so_far < sp.min_tokens) return false;
    return true;
}

Status InklingGraph::encode_forward_48_visits(SequenceKVState& slot,
                                              const int32_t* tokens,
                                              uint32_t num_tokens,
                                              uint32_t pos0,
                                              bool open_verify,
                                              bool export_dspark_taps,
                                              ForwardTraceStats* out_trace,
                                              bool force_exact_rows,
                                              const DFlashTreePlan* tree_plan,
                                              uint32_t tap_dst_row_offset,
                                              uint32_t tap_src_row_start) {
    if (!initialized_) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::init() not called");
    }
    if (num_tokens == 0 || num_tokens > max_chunk_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "num_tokens out of range");
    }

    const uint64_t tap_dst_byte_off =
        static_cast<uint64_t>(tap_dst_row_offset) * weights_.config().dims.hidden_size * 2ULL;
    auto tap_dst_view = [&](uint32_t slot_k) -> BufferView {
        const BufferView& tb = tap_bufs_[slot_k];
        if (tap_dst_row_offset == 0u || tap_dst_byte_off >= tb.size) return tb;
        return tb.slice(tap_dst_byte_off, tb.size - tap_dst_byte_off);
    };

    struct TreeTopoScope {
        CompositeKernelRegistry* comp = nullptr;
        ~TreeTopoScope() {
            if (comp) comp->clear_tree_topology();
        }
    } topo_scope;

    const bool use_tree_topo = (tree_plan != nullptr && tree_plan->is_tree && tree_plan->R > 1u && num_tokens <= 16u);
    if (use_tree_topo) {
        if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_)) {
            comp->set_tree_topology(tree_plan->parent, tree_plan->pos_lane, tree_plan->ancestor_mask, tree_plan->R);
            topo_scope.comp = comp;
        }
    }

    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint64_t row_bytes_bf16 = static_cast<uint64_t>(num_tokens) * D * 2ULL;
    const uint64_t row_bytes_f32  = static_cast<uint64_t>(num_tokens) * D * sizeof(float);

    if (token_ids_in_.host_ptr != nullptr && tokens != nullptr) {
        std::memcpy(token_ids_in_.host_ptr, tokens, static_cast<size_t>(num_tokens) * sizeof(int32_t));
    }

    // 0. Embedding + post-embed RMSNorm -> partial_buf_
    encode_embed_norm(token_ids_in_, num_tokens, partial_buf_);

    const bool is_prefill = (num_tokens > 16u);
    const bool use_macro  = cfg_.enable_macro_fused && !is_prefill && (num_tokens <= 8u);
    const bool exact_rows = is_prefill ? false : (num_tokens == 1u || open_verify || force_exact_rows || cfg_.strict_rows_exact);

    static const bool kNoFastR8Loop    = (std::getenv("DYNAMO_NO_FAST_R8_LOOP") != nullptr);
    static const bool kFastR8All       = (std::getenv("DYNAMO_FAST_R8_ALL") != nullptr);
    static const bool kNoFastR8WoRoute = (std::getenv("DYNAMO_NO_FAST_R8_WOROUTE") != nullptr);
    static const bool kR8Route64Tg     = (std::getenv("DYNAMO_R8_ROUTE_64TG") != nullptr);
    const bool r8_exact_ok = use_macro && has_batch_pipelines_ && has_r8_exact_opt_ && batch_weights_supported_ &&
                             exact_rows && !use_tree_topo && (num_tokens >= 7u) && (num_tokens <= 8u);
    // v0.15.0: Wire R=7..8 base visits to Lane 2's fused `encode_wo_postnorm_route` (96d -> 72d/48d,
    // strict 0-bit-diff vs R=1!). Rollback via `DYNAMO_NO_V015_R8_WO_ROUTE=1`.
    const char* no_v015_r8_wo_env = std::getenv("DYNAMO_NO_V015_R8_WO_ROUTE");
    const bool  no_v015_r8_wo     = (no_v015_r8_wo_env != nullptr && no_v015_r8_wo_env[0] != '\0' &&
                                     std::strcmp(no_v015_r8_wo_env, "0") != 0);
    const bool fast_r8_inproj  = r8_exact_ok && kFastR8All && !kNoFastR8Loop;
    const bool fast_r8_wo_base = r8_exact_ok && !kNoFastR8Loop && !kNoFastR8WoRoute && no_v015_r8_wo;
    const bool fast_r8_wo_loop = r8_exact_ok && kFastR8All && !kNoFastR8Loop;

    // Zero atomic TG barrier counter once for macro-fused Launch 3
    if (use_macro) {
        stream_.fill_buffer(scratch_tg_counter_, 64, 0);
        stream_.stage_barrier(StageBarrier::BlitToDispatch);
    }

    struct alignas(4) DsbR8PrepParams {
        uint32_t R, D, N_blocks, Q, S, Sd, pos0, Rr, flags;
        float    cscale, eps, src_eps;
    };
    struct alignas(4) DsbR8LoopParams {
        uint32_t B, D, S, Sd, G, q_down, q_gain, q_forget;
        float    eps, src_eps;
        uint32_t pad[2];
    };
    struct alignas(4) DsbR8RouteParams {
        uint32_t R, D, E, K_top, grid_y_w13, grid_y_w2, flags;
        float    route_scale;
    };
    auto r8_qcode = [](QuantKind q) -> uint32_t {
        if (q == QuantKind::None) return 0u;
        if (q == QuantKind::P12_Lossless) return 3u;
        return 4u;
    };
    auto r8_or_dum = [&](const BufferView& v) -> BufferView {
        return v.valid() ? v : batch_dummy_.view();
    };
    constexpr float    kR8ConvScaleStatic = 0.4472135955f; // 1 / sqrt(5)
    constexpr uint32_t kR8ConvRingRows    = 19u;

    const bool use_c1_ctrl_cache =
        (num_tokens <= 8u) && has_ctrl_bf16_cache_ &&
        (std::getenv("DYNAMO_NO_V011_CTRL_BF16_CACHE") == nullptr) &&
        (std::getenv("DYNAMO_NO_V011_C1_OPT") == nullptr);
    // DYNAMO_NO_V013_R8_LOOP=1: explicit v0.13 R=1..8 rollback guard (Lane 3 keeps Lane 2's
    // fused RMSNorm->in_proj_split / wo+attn_sconv macro path where bypassing from Lane 3 regresses R=4/8).
    const bool no_v013_r8_loop = (std::getenv("DYNAMO_NO_V013_R8_LOOP") != nullptr);
    (void)no_v013_r8_loop;
    auto seq_ctrl_down = [&](uint32_t coff, const LayerWeights& clw, uint32_t ci) -> const QuantWeightView& {
        return (use_c1_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].down.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].down : clw.ctrl[ci].down;
    };
    auto seq_ctrl_gain = [&](uint32_t coff, const LayerWeights& clw, uint32_t ci) -> const QuantWeightView& {
        return (use_c1_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].gain.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].gain : clw.ctrl[ci].gain;
    };
    auto seq_ctrl_forget = [&](uint32_t coff, const LayerWeights& clw, uint32_t ci) -> const QuantWeightView& {
        return (use_c1_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].forget.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].forget : clw.ctrl[ci].forget;
    };
    const uint32_t num_visits = static_cast<uint32_t>(mcfg.visits.size());
    for (uint32_t vi = 0; vi < num_visits; ++vi) {
        const VisitScheduleEntry& ve = mcfg.visits[vi];
        const LayerWeights& lw = weights_.layers()[ve.layer_idx];
        const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, slot, ve.visit_idx);

        if (out_trace) {
            ++out_trace->visits_executed;
            if (ve.is_full) ++out_trace->full_visits_executed;
            else            ++out_trace->local_visits_executed;
        }

        // Prelude snapshot save at entry to v06 (L6, p0): blocks[0] = x0 stays intact; save partial = P(L0..5).
        if (ve.is_prelude_save) {
            stream_.stage_barrier(StageBarrier::DispatchToBlit);
            stream_.copy_buffer(partial_buf_, prelude_partial_buf_, row_bytes_bf16);
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            if (out_trace) ++out_trace->prelude_saves;
        }

        // Loop core restart at entry to v18 (L6, p1) and v30 (L6, p2):
        //   1. Compute ALL 12x4 = 48 cross-pass message mixes from bank = [blocks[2]=P(6..11), partial=P(12..17)]
        //   2. Restore prelude state: blocks_count=1 (blocks[0]=x0), partial = prelude_partial (P(0..5))!
        if (ve.is_loop_restart) {
            LoopMsgPreDispatch mp{};
            mp.bank0      = blocks_buf_.slice(2ULL * row_bytes_bf16, row_bytes_bf16);
            mp.bank1      = partial_buf_.slice(0, row_bytes_bf16);
            mp.loop_msg_q = gw.all_loop_msg_queries;
            mp.out_msgs   = pass_msgs_buf_;
            mp.num_rows   = num_tokens;
            kernels_.encode_loop_msg_pre(stream_, mp);
            stream_.stage_barrier(StageBarrier::AllToAll);

            stream_.copy_buffer(prelude_partial_buf_, partial_buf_, row_bytes_bf16);
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            if (out_trace) ++out_trace->loop_restarts;
        }

        // Export DSpark taps [5, 23, 41] = `partial` entering visits {5, 23, 41}!
        const bool want_tap = export_dspark_taps && (ve.dspark_tap_slot >= 0);
        if (want_tap && !use_macro) {
            stream_.stage_barrier(StageBarrier::DispatchToBlit);
            const uint32_t s_row = (tap_src_row_start < num_tokens) ? tap_src_row_start : 0u;
            const uint64_t s_off = static_cast<uint64_t>(s_row) * D * 2ULL;
            const uint64_t c_bytes = static_cast<uint64_t>(num_tokens - s_row) * D * 2ULL;
            const BufferView dst_tb = tap_dst_view(static_cast<uint32_t>(ve.dspark_tap_slot));
            if (s_row > 0u && s_off + c_bytes <= partial_buf_.size && s_off + c_bytes <= dst_tb.size) {
                stream_.copy_buffer(partial_buf_.slice(s_off, c_bytes), dst_tb.slice(s_off, c_bytes), c_bytes);
            } else {
                stream_.copy_buffer(partial_buf_, dst_tb, row_bytes_bf16);
            }
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            if (out_trace) {
                ++out_trace->dspark_taps_exported;
                out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
            }
        }

        const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;
        const BufferView layer_msgs_qkv = ve.is_looped
            ? pass_msgs_buf_.slice(static_cast<uint64_t>(core_off) * 4ULL * row_bytes_f32, 3ULL * row_bytes_f32)
            : BufferView{};
        const BufferView layer_msg_mlp = ve.is_looped
            ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * row_bytes_f32, row_bytes_f32)
            : BufferView{};

        auto fill_in_proj = [&](InProjDispatch& ip) {
            ip.x_q             = scratch_x_q_;
            ip.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
            ip.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
            ip.w_unified       = lw.in_proj;
            ip.w_main          = lw.in_proj_main;
            ip.w_r             = lw.wr_du;
            ip.w_sink          = lw.sink_proj;
            ip.w_kv_taps       = lw.kv_taps;
            ip.out_q           = scratch_q_;
            ip.out_r           = scratch_r_;
            ip.out_gate        = scratch_gate_;
            ip.out_sink        = scratch_sink_;
            ip.out_k           = scratch_k_;
            ip.out_v           = scratch_v_;
            ip.out_k_taps      = scratch_k_taps_;
            ip.out_v_taps      = scratch_v_taps_;
            ip.num_rows        = num_tokens;
            ip.is_full_layer   = lw.is_full_layer;
            ip.split_sensitive = lw.split_sensitive;
            ip.exact_rows      = exact_rows;
        };

        static const char* kProfEnvStr = std::getenv("DYNAMO_PROFILE_STAGES");
        static const bool kProfEnv = (kProfEnvStr != nullptr);
        static const bool kProfPrefill = (kProfEnv && std::strcmp(kProfEnvStr, "prefill") == 0);
        static uint32_t s_prof_calls_r[18] = {};
        static double s_prof_us[8] = {};
        static uint32_t s_prof_disp[8] = {};
        const bool want_prof_row = (comp_kernels_ != nullptr) &&
            (kProfPrefill ? (num_tokens >= 64u) : (num_tokens >= 1u && num_tokens <= 16u));
        const uint32_t rk = kProfPrefill ? 17u : num_tokens;
        if (kProfEnv && want_prof_row && vi == 0u) {
            ++s_prof_calls_r[rk];
            if (s_prof_calls_r[rk] == (kProfPrefill ? 2u : 3u)) {
                for (int k = 0; k < 8; ++k) { s_prof_us[k] = 0.0; s_prof_disp[k] = 0; }
            }
        }
        const bool prof_this = kProfEnv && want_prof_row && (s_prof_calls_r[rk] == (kProfPrefill ? 2u : 3u));
        auto prof_flush = [&](int bucket) {
            if (!prof_this) return;
            s_prof_disp[bucket] += stream_.dispatches_in_current_frame();
            uint64_t pev = 0;
            if (stream_.commit(&pev).ok() && stream_.wait_event(pev).ok()) {
                s_prof_us[bucket] += stream_.last_gpu_duration_us();
            }
            (void)stream_.begin_frame();
        };
        if (prof_this && vi == 0u) { prof_flush(7); }

        if (use_macro) {
            // ================================================================
            // 4-LAUNCH MACRO-FUSED VISIT PATH (R = 1..4 decode / small verify)
            // ================================================================
            if (out_trace) ++out_trace->macro_fused_visits;

            // Launch 1: ink_visit_prep_inproj (AttnRes + LoopBlend + RMSNorm + tap export + in_proj)
            VisitPrepInProjDispatch lp1{};
            lp1.blocks      = blocks_buf_;
            lp1.partial     = partial_buf_;
            lp1.attn_q      = (ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{};
            lp1.msgs_qkv    = layer_msgs_qkv;
            if (ve.is_looped) {
                for (int c = 0; c < 3; ++c) {
                    lp1.ctrl_down[c]   = seq_ctrl_down(core_off, lw, static_cast<uint32_t>(c));
                    lp1.ctrl_gain[c]   = seq_ctrl_gain(core_off, lw, static_cast<uint32_t>(c));
                    lp1.ctrl_forget[c] = seq_ctrl_forget(core_off, lw, static_cast<uint32_t>(c));
                }
            }
            if (lw.is_full_layer) {
                lp1.norm_w[0] = lw.q_norm;
                lp1.norm_w[1] = lw.k_norm;
                lp1.norm_w[2] = lw.v_norm;
            } else {
                lp1.norm_w[0] = lw.attn_norm;
                lp1.norm_w[1] = lw.attn_norm;
                lp1.norm_w[2] = lw.attn_norm;
            }
            fill_in_proj(lp1.in_proj);
            if (want_tap) {
                lp1.out_tap    = tap_dst_view(static_cast<uint32_t>(ve.dspark_tap_slot));
                lp1.export_tap = true;
                if (out_trace) {
                    ++out_trace->dspark_taps_exported;
                    out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
                }
            }
            lp1.visit_idx          = ve.visit_idx;
            lp1.num_blocks         = ve.num_blocks_entering;
            lp1.is_layer0          = (ve.layer_idx == 0u);
            lp1.looped_pass        = ve.is_looped;
            lp1.compute_group_sums = (mcfg.weight_tier == WeightTier::Turbo);
            if (fast_r8_inproj && ve.is_looped && ve.layer_idx > 0u) {
                const uint32_t Sd_in = lw.is_full_layer ? 3u : 1u;
                DsbR8PrepParams pp{};
                pp.R        = num_tokens;
                pp.D        = D;
                pp.N_blocks = ve.num_blocks_entering;
                pp.Q        = Sd_in;
                pp.S        = 3u;
                pp.Sd       = Sd_in;
                pp.pos0     = pos0;
                pp.Rr       = kR8ConvRingRows;
                pp.flags    = (want_tap ? 8u : 0u);
                pp.cscale   = kR8ConvScaleStatic;
                pp.eps      = kRmsNormEps;
                pp.src_eps  = kSrcEps;
                const BufferView pbufs[11] = {
                    blocks_buf_, partial_buf_, batch_dummy_.view(), batch_dummy_.view(),
                    batch_dummy_.view(), batch_dummy_.view(),
                    lp1.attn_q, layer_msgs_qkv,
                    batch_dest_buf_.view(), batch_pair_buf_.view(),
                    want_tap ? lp1.out_tap : batch_dummy_.view(),
                };
                stream_.dispatch_threadgroups(pl_r8_loop_prep_pair_, num_tokens, 3u, 1u,
                                              256u, 1u, 1u, pbufs, 11u, &pp, sizeof(pp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                DsbR8LoopParams blp{};
                blp.B        = num_tokens;
                blp.D        = D;
                blp.S        = 3u;
                blp.Sd       = Sd_in;
                blp.G        = 64u;
                const QuantWeightView& cd0 = seq_ctrl_down(core_off, lw, 0u);
                const QuantWeightView& cd1 = seq_ctrl_down(core_off, lw, 1u);
                const QuantWeightView& cd2 = seq_ctrl_down(core_off, lw, 2u);
                const QuantWeightView& cg0 = seq_ctrl_gain(core_off, lw, 0u);
                const QuantWeightView& cg1 = seq_ctrl_gain(core_off, lw, 1u);
                const QuantWeightView& cg2 = seq_ctrl_gain(core_off, lw, 2u);
                const QuantWeightView& cf0 = seq_ctrl_forget(core_off, lw, 0u);
                const QuantWeightView& cf1 = seq_ctrl_forget(core_off, lw, 1u);
                const QuantWeightView& cf2 = seq_ctrl_forget(core_off, lw, 2u);
                blp.q_down   = r8_qcode(cd0.quant_kind);
                blp.q_gain   = r8_qcode(cg0.quant_kind);
                blp.q_forget = r8_qcode(cf0.quant_kind);
                blp.eps      = kRmsNormEps;
                blp.src_eps  = kSrcEps;
                const BufferView dbufs[8] = {
                    batch_pair_buf_.view(),
                    r8_or_dum(cd0.data), r8_or_dum(cd0.scales),
                    r8_or_dum(cd1.data), r8_or_dum(cd1.scales),
                    r8_or_dum(cd2.data), r8_or_dum(cd2.scales),
                    batch_h_buf_.view(),
                };
                stream_.dispatch_threadgroups(pl_r8_ctrl_down_exact_, 16u, 3u, 1u,
                                              128u, 1u, 1u, dbufs, 8u, &blp, sizeof(blp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                const BufferView gfbufs[17] = {
                    batch_dest_buf_.view(), layer_msgs_qkv, batch_h_buf_.view(),
                    r8_or_dum(cg0.data), r8_or_dum(cg0.scales),
                    r8_or_dum(cf0.data), r8_or_dum(cf0.scales),
                    r8_or_dum(cg1.data), r8_or_dum(cg1.scales),
                    r8_or_dum(cf1.data), r8_or_dum(cf1.scales),
                    r8_or_dum(cg2.data), r8_or_dum(cg2.scales),
                    r8_or_dum(cf2.data), r8_or_dum(cf2.scales),
                    batch_y_ws_.view(), batch_ss_ws_.view(),
                };
                stream_.dispatch_threadgroups(pl_r8_loop_gf_exact_, (D + 31u) / 32u, 3u, 1u,
                                              256u, 1u, 1u, gfbufs, 17u, &blp, sizeof(blp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                const BufferView nbufs[8] = {
                    batch_y_ws_.view(), batch_ss_ws_.view(),
                    lp1.norm_w[0], lp1.norm_w[1], lp1.norm_w[2],
                    scratch_x_q_, scratch_x_k_, scratch_x_v_,
                };
                stream_.dispatch_threadgroups(pl_r8_loop_norm_256_, num_tokens, 3u, 1u,
                                              256u, 1u, 1u, nbufs, 8u, &blp, sizeof(blp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                kernels_.encode_in_proj(stream_, lp1.in_proj);
            } else {
                kernels_.encode_visit_prep_inproj(stream_, lp1);
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_flush(ve.is_looped ? 1 : 0);

            // Launch 2: ink_attn_gqa_splitk (KV-sharing GQA Split-K + conv + rel_proj + sink + gate)
            AttnDecodeFusedDispatch lp2{};
            lp2.q_raw            = scratch_q_;
            lp2.r_raw            = scratch_r_;
            lp2.gate             = scratch_gate_;
            lp2.sink             = scratch_sink_;
            lp2.k_raw            = scratch_k_;
            lp2.v_raw            = scratch_v_;
            lp2.k_taps           = scratch_k_taps_;
            lp2.v_taps           = scratch_v_taps_;
            lp2.q_l2_scale       = lw.q_l2_clip;
            lp2.rel_l2_scale     = lw.rel_l2_clip;
            lp2.rel_proj_t       = lw.rel_proj_t;
            lp2.k_sconv_w        = lw.k_sconv;
            lp2.v_sconv_w        = lw.v_sconv;
            lp2.conv_ring_k      = kv.conv_ring_k;
            lp2.conv_ring_v      = kv.conv_ring_v;
            lp2.kv_cache_k       = kv.kv_cache_k;
            lp2.kv_cache_v       = kv.kv_cache_v;
            lp2.kv_scales_k      = kv.kv_scales_k;
            lp2.kv_scales_v      = kv.kv_scales_v;
            lp2.kv_hot_bf16      = kv.kv_hot_bf16;
            lp2.page_table       = kv.page_table;
            lp2.out_gated        = scratch_attn_gated_;
            lp2.scratch_split_kv = scratch_split_kv_;
            lp2.visit_idx        = ve.visit_idx;
            lp2.pos0             = pos0;
            lp2.num_rows         = num_tokens;
            lp2.ring_capacity    = kSlidingWindow + kRingMargin;
            lp2.page_tokens      = cfg_.kv_page_tokens;
            lp2.kv_dtype         = slot.kv_dtype;
            lp2.is_full_visit    = ve.is_full;
            lp2.open_verify      = open_verify;
            lp2.exact_rows       = exact_rows;
            if (use_tree_topo) {
                for (uint32_t r = 0u; r < num_tokens; ++r) {
                    lp2.pos_lane[r]      = tree_plan->pos_lane[r];
                    lp2.ancestor_mask[r] = tree_plan->ancestor_mask[r];
                }
            }
            kernels_.encode_attn_decode_fused(stream_, lp2);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_flush(2);

            // Launch 3: ink_wo_postnorm_route (wo + attn_sconv + MLP AttnRes + LoopBlend + Router + Union + IndirectGrid)
            WoPostNormRouteDispatch lp3{};
            lp3.wo.attn_out       = scratch_attn_gated_;
            lp3.wo.w_o            = lw.wo_ud;
            lp3.wo.out_proj       = scratch_attn_proj_;
            lp3.wo.num_rows       = num_tokens;
            lp3.wo.fuse_gate      = false;
            lp3.wo.exact_rows     = exact_rows;
            lp3.attn_sconv_w      = lw.attn_sconv;
            lp3.attn_conv_ring    = kv.conv_ring_attn;
            lp3.blocks            = blocks_buf_;
            lp3.partial           = partial_buf_;
            lp3.mlp_query         = gw.mlp_queries[ve.layer_idx];
            lp3.msg_mlp           = layer_msg_mlp;
            if (ve.is_looped) {
                lp3.ctrl_down   = seq_ctrl_down(core_off, lw, 3u);
                lp3.ctrl_gain   = seq_ctrl_gain(core_off, lw, 3u);
                lp3.ctrl_forget = seq_ctrl_forget(core_off, lw, 3u);
            }
            lp3.mlp_norm_w         = lw.mlp_norm;
            lp3.router_w           = lw.router_w;
            lp3.router_bias        = lw.router_bias;
            lp3.out_attn_conv      = scratch_attn_conv_;
            lp3.out_mlp_in         = scratch_mlp_in_;
            lp3.out_expert_ids     = scratch_expert_ids_;
            lp3.out_expert_wts     = scratch_expert_wts_;
            lp3.out_union_table    = scratch_union_table_;
            lp3.out_indirect_grid  = scratch_indirect_grid_;
            lp3.scratch_tg_counter = scratch_tg_counter_;
            lp3.num_blocks         = ve.num_blocks_entering;
            lp3.pos0               = pos0;
            lp3.is_block_first     = ve.is_block_first;
            lp3.looped_pass        = ve.is_looped;
            lp3.open_verify        = open_verify;
            if ((!ve.is_looped && fast_r8_wo_base) || (ve.is_looped && fast_r8_wo_loop)) {
                kernels_.encode_wo_proj(stream_, lp3.wo);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                if (!ve.is_looped) {
                    DsbR8PrepParams pp{};
                    pp.R        = num_tokens;
                    pp.D        = D;
                    pp.N_blocks = ve.num_blocks_entering;
                    pp.Q        = 1u;
                    pp.S        = 1u;
                    pp.Sd       = 1u;
                    pp.pos0     = pos0;
                    pp.Rr       = kR8ConvRingRows;
                    pp.flags    = (ve.is_block_first ? 2u : 0u) | 32u;
                    pp.cscale   = kR8ConvScaleStatic;
                    pp.eps      = kRmsNormEps;
                    pp.src_eps  = kSrcEps;
                    const BufferView sbufs[9] = {
                        blocks_buf_, partial_buf_, scratch_attn_proj_,
                        lw.attn_sconv, kv.conv_ring_attn, scratch_attn_conv_,
                        gw.mlp_queries[ve.layer_idx], lw.mlp_norm, scratch_mlp_in_,
                    };
                    stream_.dispatch_threadgroups(pl_r8_sconv_mlp_norm_exact_, num_tokens, 1u, 1u,
                                                  256u, 1u, 1u, sbufs, 9u, &pp, sizeof(pp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                } else {
                    DsbR8PrepParams pp{};
                    pp.R        = num_tokens;
                    pp.D        = D;
                    pp.N_blocks = ve.num_blocks_entering;
                    pp.Q        = 1u;
                    pp.S        = 1u;
                    pp.Sd       = 1u;
                    pp.pos0     = pos0;
                    pp.Rr       = kR8ConvRingRows;
                    pp.flags    = 1u | (ve.is_block_first ? 2u : 0u) | 16u | 32u;
                    pp.cscale   = kR8ConvScaleStatic;
                    pp.eps      = kRmsNormEps;
                    pp.src_eps  = kSrcEps;
                    const BufferView pbufs[11] = {
                        blocks_buf_, partial_buf_, scratch_attn_proj_,
                        lw.attn_sconv, kv.conv_ring_attn, scratch_attn_conv_,
                        gw.mlp_queries[ve.layer_idx], layer_msg_mlp,
                        batch_dest_buf_.view(), batch_pair_buf_.view(), batch_dummy_.view(),
                    };
                    stream_.dispatch_threadgroups(pl_r8_loop_prep_pair_, num_tokens, 1u, 1u,
                                                  256u, 1u, 1u, pbufs, 11u, &pp, sizeof(pp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                    DsbR8LoopParams blp{};
                    blp.B        = num_tokens;
                    blp.D        = D;
                    blp.S        = 1u;
                    blp.Sd       = 1u;
                    blp.G        = 64u;
                    const QuantWeightView& cd3 = seq_ctrl_down(core_off, lw, 3u);
                    const QuantWeightView& cg3 = seq_ctrl_gain(core_off, lw, 3u);
                    const QuantWeightView& cf3 = seq_ctrl_forget(core_off, lw, 3u);
                    blp.q_down   = r8_qcode(cd3.quant_kind);
                    blp.q_gain   = r8_qcode(cg3.quant_kind);
                    blp.q_forget = r8_qcode(cf3.quant_kind);
                    blp.eps      = kRmsNormEps;
                    blp.src_eps  = kSrcEps;
                    const BufferView dbufs[8] = {
                        batch_pair_buf_.view(),
                        r8_or_dum(cd3.data), r8_or_dum(cd3.scales),
                        r8_or_dum(cd3.data), r8_or_dum(cd3.scales),
                        r8_or_dum(cd3.data), r8_or_dum(cd3.scales),
                        batch_h_buf_.view(),
                    };
                    stream_.dispatch_threadgroups(pl_r8_ctrl_down_exact_, 32u, 1u, 1u,
                                                  64u, 1u, 1u, dbufs, 8u, &blp, sizeof(blp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                    const BufferView gfbufs[17] = {
                        batch_dest_buf_.view(), layer_msg_mlp, batch_h_buf_.view(),
                        r8_or_dum(cg3.data), r8_or_dum(cg3.scales),
                        r8_or_dum(cf3.data), r8_or_dum(cf3.scales),
                        r8_or_dum(cg3.data), r8_or_dum(cg3.scales),
                        r8_or_dum(cf3.data), r8_or_dum(cf3.scales),
                        r8_or_dum(cg3.data), r8_or_dum(cg3.scales),
                        r8_or_dum(cf3.data), r8_or_dum(cf3.scales),
                        batch_y_ws_.view(), batch_ss_ws_.view(),
                    };
                    stream_.dispatch_threadgroups(pl_r8_loop_gf_exact_, (D + 31u) / 32u, 1u, 1u,
                                                  256u, 1u, 1u, gfbufs, 17u, &blp, sizeof(blp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                    const BufferView nbufs[8] = {
                        batch_y_ws_.view(), batch_ss_ws_.view(),
                        lw.mlp_norm, lw.mlp_norm, lw.mlp_norm,
                        scratch_mlp_in_, scratch_mlp_in_, scratch_mlp_in_,
                    };
                    stream_.dispatch_threadgroups(pl_r8_loop_norm_256_, num_tokens, 1u, 1u,
                                                  256u, 1u, 1u, nbufs, 8u, &blp, sizeof(blp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }

                DsbR8RouteParams rp{};
                rp.R           = num_tokens;
                rp.D           = D;
                rp.E           = mcfg.dims.num_experts;
                rp.K_top       = kTopKExperts;
                rp.grid_y_w13  = (2u * mcfg.dims.intermediate_size + 31u) / 32u;
                rp.grid_y_w2   = (D + 15u) / 16u;
                rp.flags       = 0u;
                rp.route_scale = kRouteScale;
                const BufferView rbufs[3] = {
                    scratch_mlp_in_, lw.router_w, batch_route_logits_.view(),
                };
                const uint32_t rt_tgs = kR8Route64Tg ? ((rp.E + 1u) / 2u) : ((rp.E + 3u) / 4u);
                const uint32_t rt_thr = kR8Route64Tg ? 64u : 128u;
                stream_.dispatch_threadgroups(pl_r8_route_exact_, rt_tgs, 1u, 1u,
                                              rt_thr, 1u, 1u, rbufs, 3u, &rp, sizeof(rp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                const BufferView tbufs[6] = {
                    batch_route_logits_.view(), lw.router_bias,
                    scratch_expert_ids_, scratch_expert_wts_,
                    scratch_union_table_, scratch_indirect_grid_,
                };
                stream_.dispatch_threadgroups(pl_r8_topk_union_exact_, 1u, 1u, 1u,
                                              256u, 1u, 1u, tbufs, 6u, &rp, sizeof(rp));
            } else {
                kernels_.encode_wo_postnorm_route(stream_, lp3);
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_flush(ve.is_looped ? 4 : 3);

            // Launch 4: Indirect-dispatched union MoE w13_situ + w2_tail (TAIL=1 on v < 47)
            const bool is_last = (vi + 1u == num_visits);
            if (!is_last) {
                MoeFusedTailDispatch lp4{};
                lp4.mlp_in                 = scratch_mlp_in_;
                lp4.expert_ids             = scratch_expert_ids_;
                lp4.expert_wts             = scratch_expert_wts_;
                lp4.union_table            = scratch_union_table_;
                lp4.indirect_grid_gpu_addr = scratch_indirect_grid_.gpu_addr;
                lp4.w13                    = lw.w13;
                lp4.w2                     = lw.w2;
                lp4.scratch_mid            = scratch_moe_mid_;
                lp4.mlp_sconv_w            = lw.mlp_sconv;
                lp4.mlp_conv_ring          = kv.conv_ring_mlp;
                lp4.attn_out               = scratch_attn_conv_;
                lp4.blocks                 = blocks_buf_;
                lp4.partial                = partial_buf_;
                lp4.num_blocks             = ve.num_blocks_entering;
                lp4.num_rows               = num_tokens;
                lp4.pos0                   = pos0;
                lp4.is_block_first         = ve.is_block_first;
                lp4.open_verify            = open_verify;
                lp4.fuse_tail              = true;
                kernels_.encode_moe_fused_tail(stream_, lp4);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                prof_flush(5);
            } else {
                // Final visit v47: run MoE -> ConvNextMixFused(is_final_visit=true) to produce final
                // AttnResMix(blocks[0..3], partial, output_query, norm.weight) -> h_final_buf_ + tap[3] (v48)!
                MoeExpertDispatch moe_d{};
                moe_d.mlp_in         = scratch_mlp_in_;
                moe_d.expert_ids     = scratch_expert_ids_;
                moe_d.expert_wts     = scratch_expert_wts_;
                moe_d.w13            = lw.w13;
                moe_d.w2             = lw.w2;
                moe_d.scratch_union  = scratch_union_table_;
                moe_d.scratch_mid    = scratch_moe_mid_;
                moe_d.scratch_half_x = scratch_half_x_;
                moe_d.out_moe        = scratch_moe_out_;
                moe_d.num_rows       = num_tokens;
                moe_d.exact_rows     = exact_rows;
                kernels_.encode_moe(stream_, moe_d);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                ConvNextMixFusedDispatch fin{};
                fin.moe_out        = scratch_moe_out_;
                fin.mlp_sconv_w    = lw.mlp_sconv;
                fin.mlp_conv_ring  = kv.conv_ring_mlp;
                fin.attn_out       = scratch_attn_conv_;
                fin.blocks         = blocks_buf_;
                fin.partial        = partial_buf_;
                fin.next_attn_q    = gw.output_query;
                fin.next_norm_w[0] = gw.norm;
                fin.out_x_q        = h_final_buf_;
                fin.out_tap        = export_dspark_taps ? tap_dst_view(3u) : BufferView{};
                fin.num_blocks     = ve.num_blocks_entering;
                fin.num_rows       = num_tokens;
                fin.pos0           = pos0;
                fin.is_block_first = ve.is_block_first;
                fin.is_final_visit = true;
                fin.export_tap     = export_dspark_taps;
                fin.exact_rows     = exact_rows;
                kernels_.encode_conv_next_mix_fused(stream_, fin);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                prof_flush(5);
                if (prof_this) {
                    const double tot = s_prof_us[0] + s_prof_us[1] + s_prof_us[2] + s_prof_us[3] +
                                       s_prof_us[4] + s_prof_us[5] + s_prof_us[7];
                    std::fprintf(stderr,
                        "[DYNAMO_PROFILE_STAGES R=%u 48-visit GPU ms] "
                        "inproj_base=%.3f(%u) inproj_loop=%.3f(%u) attn=%.3f(%u) "
                        "wo_route_base=%.3f(%u) wo_route_loop=%.3f(%u) moe=%.3f(%u) "
                        "embed_msg=%.3f(%u) TOTAL_48V=%.3f ms\n",
                        num_tokens,
                        s_prof_us[0]*1e-3, s_prof_disp[0], s_prof_us[1]*1e-3, s_prof_disp[1],
                        s_prof_us[2]*1e-3, s_prof_disp[2], s_prof_us[3]*1e-3, s_prof_disp[3],
                        s_prof_us[4]*1e-3, s_prof_disp[4], s_prof_us[5]*1e-3, s_prof_disp[5],
                        s_prof_us[7]*1e-3, s_prof_disp[7], tot*1e-3);
                }
                if (export_dspark_taps && out_trace) {
                    ++out_trace->dspark_taps_exported;
                    out_trace->tap_visit_ids[3] = num_visits; // 48
                }
            }
        } else {
            // ================================================================
            // MODULAR / CHUNKED PREFILL (T > 16) OR LARGE VERIFY (R = 5..16)
            // ================================================================
            // Step 1: Prep attention input(s) & dense in_proj
            if (ve.layer_idx == 0u || ve.is_loop_restart) {
                // On v00, v18, v30 (where prior visit couldn't pre-mix across restart), prep via VisitPrepInProj
                // (or norm x0 + InProj on v00 when T > 16).
                if (ve.layer_idx == 0u && has_embed_pipeline_ && is_prefill) {
                    RmsNormParamsLocal np{num_tokens, D, mcfg.dims.rms_norm_eps, 0};
                    const BufferView nbufs[3] = {partial_buf_, lw.attn_norm, scratch_x_q_};
                    stream_.dispatch_threadgroups(pl_rmsnorm_, num_tokens, 1, 1, 256, 1, 1,
                                                  nbufs, 3, &np, sizeof(np));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                    InProjDispatch ip{};
                    fill_in_proj(ip);
                    kernels_.encode_in_proj(stream_, ip);
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                } else {
                    VisitPrepInProjDispatch vp{};
                    vp.blocks   = blocks_buf_;
                    vp.partial  = partial_buf_;
                    vp.attn_q   = (ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{};
                    vp.msgs_qkv = layer_msgs_qkv;
                    if (ve.is_looped) {
                        for (int c = 0; c < 3; ++c) {
                            vp.ctrl_down[c]   = seq_ctrl_down(core_off, lw, static_cast<uint32_t>(c));
                            vp.ctrl_gain[c]   = seq_ctrl_gain(core_off, lw, static_cast<uint32_t>(c));
                            vp.ctrl_forget[c] = seq_ctrl_forget(core_off, lw, static_cast<uint32_t>(c));
                        }
                    }
                    vp.norm_w[0]   = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                    vp.norm_w[1]   = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                    vp.norm_w[2]   = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                    fill_in_proj(vp.in_proj);
                    vp.visit_idx   = ve.visit_idx;
                    vp.num_blocks  = ve.num_blocks_entering;
                    vp.is_layer0   = (ve.layer_idx == 0u);
                    vp.looped_pass = ve.is_looped;
                    kernels_.encode_visit_prep_inproj(stream_, vp);
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }
            } else {
                // Previous visit's ConvNextMixFused already populated scratch_x_q / x_k / x_v!
                InProjDispatch ip{};
                fill_in_proj(ip);
                kernels_.encode_in_proj(stream_, ip);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            prof_flush(ve.is_looped ? 1 : 0);

            // Step 2: Attention (NAX Flash Prefill for T > 16, KV-Sharing GQA Split-K for R <= 16)
            if (is_prefill) {
                if (out_trace) ++out_trace->prefill_nax_visits;
                AttnPrefillNaxDispatch ap{};
                ap.q_raw          = scratch_q_;
                ap.r_raw          = scratch_r_;
                ap.gate           = scratch_gate_;
                ap.sink           = scratch_sink_;
                ap.k_raw          = scratch_k_;
                ap.v_raw          = scratch_v_;
                ap.k_taps         = scratch_k_taps_;
                ap.v_taps         = scratch_v_taps_;
                ap.q_l2_scale     = lw.q_l2_clip;
                ap.rel_l2_scale   = lw.rel_l2_clip;
                ap.rel_proj_t     = lw.rel_proj_t;
                ap.k_sconv_w      = lw.k_sconv;
                ap.v_sconv_w      = lw.v_sconv;
                ap.conv_ring_k    = kv.conv_ring_k;
                ap.conv_ring_v    = kv.conv_ring_v;
                ap.kv_cache_k     = kv.kv_cache_k;
                ap.kv_cache_v     = kv.kv_cache_v;
                ap.kv_scales_k    = kv.kv_scales_k;
                ap.kv_scales_v    = kv.kv_scales_v;
                ap.kv_hot_bf16    = kv.kv_hot_bf16;
                ap.page_table     = kv.page_table;
                ap.out_gated      = scratch_attn_gated_;
                ap.scratch        = scratch_prefill_ws_;
                ap.visit_idx      = ve.visit_idx;
                ap.pos0           = pos0;
                ap.num_tokens     = num_tokens;
                ap.ring_capacity  = kSlidingWindow + kRingMargin;
                ap.page_tokens    = cfg_.kv_page_tokens;
                ap.kv_dtype       = slot.kv_dtype;
                ap.is_full_visit  = ve.is_full;
                ap.int8_qk        = cfg_.enable_int8_qk_prefill && ve.is_full;
                ap.rel_on_the_fly = true;
                kernels_.encode_attn_prefill_nax(stream_, ap);
            } else {
                AttnDecodeFusedDispatch ad{};
                ad.q_raw            = scratch_q_;
                ad.r_raw            = scratch_r_;
                ad.gate             = scratch_gate_;
                ad.sink             = scratch_sink_;
                ad.k_raw            = scratch_k_;
                ad.v_raw            = scratch_v_;
                ad.k_taps           = scratch_k_taps_;
                ad.v_taps           = scratch_v_taps_;
                ad.q_l2_scale       = lw.q_l2_clip;
                ad.rel_l2_scale     = lw.rel_l2_clip;
                ad.rel_proj_t       = lw.rel_proj_t;
                ad.k_sconv_w        = lw.k_sconv;
                ad.v_sconv_w        = lw.v_sconv;
                ad.conv_ring_k      = kv.conv_ring_k;
                ad.conv_ring_v      = kv.conv_ring_v;
                ad.kv_cache_k       = kv.kv_cache_k;
                ad.kv_cache_v       = kv.kv_cache_v;
                ad.kv_scales_k      = kv.kv_scales_k;
                ad.kv_scales_v      = kv.kv_scales_v;
                ad.kv_hot_bf16      = kv.kv_hot_bf16;
                ad.page_table       = kv.page_table;
                ad.out_gated        = scratch_attn_gated_;
                ad.scratch_split_kv = scratch_split_kv_;
                ad.visit_idx        = ve.visit_idx;
                ad.pos0             = pos0;
                ad.num_rows         = num_tokens;
                ad.ring_capacity    = kSlidingWindow + kRingMargin;
                ad.page_tokens      = cfg_.kv_page_tokens;
                ad.kv_dtype         = slot.kv_dtype;
                ad.is_full_visit    = ve.is_full;
                ad.open_verify      = open_verify;
                ad.exact_rows       = exact_rows;
                if (use_tree_topo) {
                    for (uint32_t r = 0u; r < num_tokens; ++r) {
                        ad.pos_lane[r]      = tree_plan->pos_lane[r];
                        ad.ancestor_mask[r] = tree_plan->ancestor_mask[r];
                    }
                }
                kernels_.encode_attn_decode_fused(stream_, ad);
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_flush(2);

            // Step 3: Output projection wo_ud
            {
                WoProjDispatch wo{};
                wo.attn_out   = scratch_attn_gated_;
                wo.w_o        = lw.wo_ud;
                wo.out_proj   = scratch_attn_proj_;
                wo.num_rows   = num_tokens;
                wo.fuse_gate  = false;
                wo.exact_rows = exact_rows;
                kernels_.encode_wo_proj(stream_, wo);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            // Step 4: Mix + Route (attn_sconv + MLP AttnRes + LoopBlend + mlp_norm + top-8 router)
            {
                MixRouteFusedDispatch mr{};
                mr.attn_proj      = scratch_attn_proj_;
                mr.attn_sconv_w   = lw.attn_sconv;
                mr.attn_conv_ring = kv.conv_ring_attn;
                mr.blocks         = blocks_buf_;
                mr.partial        = partial_buf_;
                mr.mlp_query      = gw.mlp_queries[ve.layer_idx];
                mr.msg_mlp        = layer_msg_mlp;
                if (ve.is_looped) {
                    mr.ctrl_down   = seq_ctrl_down(core_off, lw, 3u);
                    mr.ctrl_gain   = seq_ctrl_gain(core_off, lw, 3u);
                    mr.ctrl_forget = seq_ctrl_forget(core_off, lw, 3u);
                }
                mr.mlp_norm_w     = lw.mlp_norm;
                mr.router_w       = lw.router_w;
                mr.router_bias    = lw.router_bias;
                mr.out_attn_conv  = scratch_attn_conv_;
                mr.out_mlp_in     = scratch_mlp_in_;
                mr.out_expert_ids = scratch_expert_ids_;
                mr.out_expert_wts = scratch_expert_wts_;
                mr.num_blocks     = ve.num_blocks_entering;
                mr.num_rows       = num_tokens;
                mr.pos0           = pos0;
                mr.is_block_first = ve.is_block_first;
                mr.looped_pass    = ve.is_looped;
                mr.exact_rows     = exact_rows;
                kernels_.encode_mix_route_fused(stream_, mr);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            prof_flush(ve.is_looped ? 4 : 3);

            // Step 5: MoE Experts (R=2..8 union verify, T>=16 NAX grouped GEMM)
            {
                MoeExpertDispatch moe{};
                moe.mlp_in         = scratch_mlp_in_;
                moe.expert_ids     = scratch_expert_ids_;
                moe.expert_wts     = scratch_expert_wts_;
                moe.w13            = lw.w13;
                moe.w2             = lw.w2;
                moe.scratch_union  = scratch_union_table_;
                moe.scratch_mid    = scratch_moe_mid_;
                moe.scratch_half_x = scratch_half_x_;
                moe.out_moe        = scratch_moe_out_;
                moe.num_rows       = num_tokens;
                moe.exact_rows     = exact_rows;
                kernels_.encode_moe(stream_, moe);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            prof_flush(5);

            // Step 6: ConvNextMixFused (mlp_sconv + exact residual update + next-visit AttnRes/norm OR final v48 norm!)
            {
                const bool is_last = (vi + 1u == num_visits);
                const bool next_is_restart = !is_last && mcfg.visits[vi + 1u].is_loop_restart;

                ConvNextMixFusedDispatch cm{};
                cm.moe_out        = scratch_moe_out_;
                cm.mlp_sconv_w    = lw.mlp_sconv;
                cm.mlp_conv_ring  = kv.conv_ring_mlp;
                cm.attn_out       = scratch_attn_conv_;
                cm.blocks         = blocks_buf_;
                cm.partial        = partial_buf_;
                cm.num_blocks     = ve.num_blocks_entering;
                cm.num_rows       = num_tokens;
                cm.pos0           = pos0;
                cm.is_block_first = ve.is_block_first;
                cm.is_final_visit = is_last;
                cm.exact_rows     = exact_rows;

                if (is_last) {
                    cm.next_attn_q    = gw.output_query;
                    cm.next_norm_w[0] = gw.norm;
                    cm.out_x_q        = h_final_buf_;
                    cm.out_tap        = export_dspark_taps ? tap_dst_view(3u) : BufferView{};
                    cm.export_tap     = export_dspark_taps;
                    if (export_dspark_taps && out_trace) {
                        ++out_trace->dspark_taps_exported;
                        out_trace->tap_visit_ids[3] = num_visits; // 48
                    }
                } else if (!next_is_restart) {
                    // Safe to fuse next visit's AttnRes + LoopBlend + norm right here!
                    const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                    const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                    cm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                    cm.next_is_full   = nlw.is_full_layer;
                    cm.next_is_looped = nve.is_looped;
                    if (nve.is_looped) {
                        const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                        cm.next_msgs_qkv = pass_msgs_buf_.slice(
                            static_cast<uint64_t>(nc) * 4ULL * row_bytes_f32, 3ULL * row_bytes_f32);
                        for (int c = 0; c < 3; ++c) {
                            cm.ctrl_down[c]   = seq_ctrl_down(nc, nlw, static_cast<uint32_t>(c));
                            cm.ctrl_gain[c]   = seq_ctrl_gain(nc, nlw, static_cast<uint32_t>(c));
                            cm.ctrl_forget[c] = seq_ctrl_forget(nc, nlw, static_cast<uint32_t>(c));
                        }
                    }
                    cm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                    cm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                    cm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                    cm.out_x_q        = scratch_x_q_;
                    cm.out_x_k        = scratch_x_k_;
                    cm.out_x_v        = scratch_x_v_;
                }
                // Note: if next_is_restart (v17->v18 or v29->v30), ConvNextMixFused updates only
                // mlp_sconv + partial (bank[1]); v18/v30 then computes LoopMsgPre + restores prelude!
                kernels_.encode_conv_next_mix_fused(stream_, cm);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                prof_flush(6);
                if (prof_this && is_last) {
                    const double tot = s_prof_us[0] + s_prof_us[1] + s_prof_us[2] + s_prof_us[3] +
                                       s_prof_us[4] + s_prof_us[5] + s_prof_us[6] + s_prof_us[7];
                    std::fprintf(stderr,
                        "[DYNAMO_PROFILE_STAGES MODULAR R=1 48-visit GPU ms] "
                        "inproj_base=%.3f(%u) inproj_loop=%.3f(%u) attn=%.3f(%u) "
                        "wo_route_base=%.3f(%u) wo_route_loop=%.3f(%u) moe=%.3f(%u) "
                        "convmix=%.3f(%u) embed_msg=%.3f(%u) TOTAL_48V=%.3f ms\n",
                        s_prof_us[0]*1e-3, s_prof_disp[0], s_prof_us[1]*1e-3, s_prof_disp[1],
                        s_prof_us[2]*1e-3, s_prof_disp[2], s_prof_us[3]*1e-3, s_prof_disp[3],
                        s_prof_us[4]*1e-3, s_prof_disp[4], s_prof_us[5]*1e-3, s_prof_disp[5],
                        s_prof_us[6]*1e-3, s_prof_disp[6], s_prof_us[7]*1e-3, s_prof_disp[7], tot*1e-3);
                }
            }
        }
    }

    return Status::Ok();
}

void InklingGraph::encode_commit_dspark_taps(SequenceKVState& slot,
                                             uint32_t pos0,
                                             uint32_t num_commit,
                                             uint32_t tap_row_offset) {
    if (num_commit == 0) return;
    const uint64_t off_bytes = static_cast<uint64_t>(tap_row_offset) * weights_.config().dims.hidden_size * 2ULL;

    if (use_dflash_) {
        if (comp_kernels_ != nullptr) {
            DFlashIngestDispatch dfi{};
            for (int i = 0; i < 4; ++i) {
                dfi.tap_bufs[i] = (tap_row_offset > 0u && off_bytes < tap_bufs_[i].size)
                    ? tap_bufs_[i].slice(off_bytes, tap_bufs_[i].size - off_bytes)
                    : tap_bufs_[i];
            }
            dfi.slot_idx   = slot.seq_id;
            dfi.pos0       = pos0;
            dfi.num_commit = num_commit;
            comp_kernels_->dflash().encode_ingest(stream_, dfi);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        return;
    }

    if (!weights_.dspark().loaded) return;

    const DSparkWeights& dw = weights_.dspark();
    const DSparkKVViews dkv = resolve_dspark_kv_views(slot);

    DSparkIngestDispatch id{};
    for (int i = 0; i < 4; ++i) {
        id.tap_bufs[i] = (tap_row_offset > 0u && off_bytes < tap_bufs_[i].size)
            ? tap_bufs_[i].slice(off_bytes, tap_bufs_[i].size - off_bytes)
            : tap_bufs_[i];
    }
    id.fuse_alpha      = dw.fuse_alpha;
    id.dflare_norms[0] = dw.layers[0].dflare_norm;
    id.dflare_norms[1] = dw.layers[1].dflare_norm;
    id.dflare_norms[2] = dw.layers[2].dflare_norm;
    id.dflare_norms[3] = dw.markov_dflare_norm;
    for (int i = 0; i < 3; ++i) {
        id.ctx_kv_proj[i] = dw.layers[i].ctx_kv;
        id.k_norm_ctx[i]  = dw.layers[i].k_norm_ctx;
        id.draft_kv_k[i]  = dkv.kv_k[i];
        id.draft_kv_v[i]  = dkv.kv_v[i];
    }
    id.f_rnn_ring = dkv.f_rnn_ring;
    id.pos0       = pos0;
    id.num_commit = num_commit;

    kernels_.encode_dspark_ingest(stream_, id);
    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
}

void InklingGraph::flush_pending_dspark_taps_in_frame(SequenceKVState* /*active_slot*/) noexcept {
    if (pending_taps_.empty()) return;
    const char* no_v015_ing_env = std::getenv("DYNAMO_NO_V015_BATCH_INGEST");
    const bool  no_v015_ing     = (no_v015_ing_env != nullptr && no_v015_ing_env[0] != '\0' &&
                                   std::strcmp(no_v015_ing_env, "0") != 0);
    if (use_dflash_ && pending_taps_.size() >= 2u && comp_kernels_ != nullptr &&
        comp_kernels_->dflash().has_batch_ingest()) {
        const uint32_t max_batch_rows = (!no_v015_ing && comp_kernels_->dflash().has_large_batch_ingest())
            ? DFlash2Drafter::kMaxLargeIngestRows : 64u;
        DFlashBatchedIngestDispatch bdi{};
        for (int i = 0; i < 4; ++i) bdi.tap_bufs[i] = tap_bufs_[i];
        uint32_t total_commit = 0u;
        for (const auto& pt : pending_taps_) {
            if (pt.slot == nullptr || pt.num_commit == 0u) continue;
            if (bdi.num_streams < 16u && (total_commit + pt.num_commit) <= max_batch_rows) {
                const uint32_t idx = bdi.num_streams++;
                bdi.slot_idxs[idx]   = pt.slot->seq_id;
                bdi.pos0[idx]        = pt.pos0;
                bdi.num_commit[idx]  = pt.num_commit;
                bdi.tap_row_off[idx] = pt.tap_row_offset;
                total_commit        += pt.num_commit;
            } else {
                if (bdi.num_streams > 0u) {
                    comp_kernels_->dflash().encode_ingest_batch(stream_, bdi);
                    bdi.num_streams = 0u;
                    total_commit    = 0u;
                }
                if (pt.num_commit <= max_batch_rows) {
                    bdi.num_streams    = 1u;
                    bdi.slot_idxs[0]   = pt.slot->seq_id;
                    bdi.pos0[0]        = pt.pos0;
                    bdi.num_commit[0]  = pt.num_commit;
                    bdi.tap_row_off[0] = pt.tap_row_offset;
                    total_commit       = pt.num_commit;
                } else {
                    encode_commit_dspark_taps(*pt.slot, pt.pos0, pt.num_commit, pt.tap_row_offset);
                }
            }
        }
        if (bdi.num_streams > 0u) {
            comp_kernels_->dflash().encode_ingest_batch(stream_, bdi);
        }
        pending_taps_.clear();
        return;
    }
    for (const auto& pt : pending_taps_) {
        if (pt.slot != nullptr && pt.num_commit > 0u) {
            encode_commit_dspark_taps(*pt.slot, pt.pos0, pt.num_commit, pt.tap_row_offset);
        }
    }
    pending_taps_.clear();
}

void InklingGraph::clear_pending_dspark_tap_for_slot(const SequenceKVState* slot) noexcept {
    if (!slot || pending_taps_.empty()) return;
    pending_taps_.erase(
        std::remove_if(pending_taps_.begin(), pending_taps_.end(),
                       [slot](const PendingTapEntry& e) { return e.slot == slot; }),
        pending_taps_.end());
}

bool InklingGraph::has_pending_dspark_tap_for_slot(const SequenceKVState* slot) const noexcept {
    if (!slot) return false;
    for (const auto& e : pending_taps_) {
        if (e.slot == slot) return true;
    }
    return false;
}

bool InklingGraph::has_batched_dspark() const noexcept {
    if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_)) {
        return (use_dflash_ || comp->dspark().has_batched_dspark()) &&
               has_batch_pipelines_ && batch_weights_supported_;
    }
    return false;
}

static uint32_t upload_logit_bias_slot(uint32_t slot_idx,
                                       uint32_t bias_slots,
                                       const SamplingParams& sp,
                                       const BufferView& bias_ids_buf,
                                       const BufferView& bias_vals_buf,
                                       BufferView* out_ids,
                                       BufferView* out_vals) {
    *out_ids = BufferView{};
    *out_vals = BufferView{};
    if (sp.logit_bias.empty() || slot_idx >= bias_slots || !bias_ids_buf.host_ptr || !bias_vals_buf.host_ptr) {
        return 0u;
    }
    const uint32_t bias_cnt = static_cast<uint32_t>(std::min<size_t>(sp.logit_bias.size(), 256u));
    const uint64_t elem_off = static_cast<uint64_t>(slot_idx) * 256ULL;
    auto* ids  = static_cast<int32_t*>(bias_ids_buf.host_ptr) + elem_off;
    auto* vals = static_cast<float*>(bias_vals_buf.host_ptr) + elem_off;
    for (uint32_t i = 0u; i < bias_cnt; ++i) {
        ids[i]  = sp.logit_bias[i].first;
        vals[i] = sp.logit_bias[i].second;
    }
    *out_ids  = bias_ids_buf.slice(elem_off * sizeof(int32_t), bias_cnt * sizeof(int32_t));
    *out_vals = bias_vals_buf.slice(elem_off * sizeof(float), bias_cnt * sizeof(float));
    return bias_cnt;
}

void InklingGraph::encode_head_and_sample(const BufferView& h_rows,
                                          uint32_t num_rows,
                                          uint32_t pos0,
                                          const SamplingParams& sp,
                                          const BufferView& grammar_mask,
                                          uint32_t generated_so_far,
                                          bool is_verify_step,
                                          const BufferView& draft_ids_view,
                                          const BufferView& draft_probs_view,
                                          ForwardTraceStats* trace) {
    const GlobalWeights& gw = weights_.globals();
    const BufferView fb_slot = feedback_ring_.slice(
        static_cast<uint64_t>(feedback_cursor_ % 64u) * sizeof(TokenFeedbackSlot),
        sizeof(TokenFeedbackSlot));

    // Fast lossless path: Exact FP8 HeadScreen on 1-row decode, plus 2..8-row greedy on non-NVFP4 tiers (R>=9 uses NAX LmHeadFull)!
    static const bool kNoMultiRowHs = (std::getenv("DYNAMO_NO_MULTIROW_HS") != nullptr);
    const bool multirow_hs_ok = !kNoMultiRowHs && !is_nvfp4_kind(gw.unembed.quant_kind);
    const bool hs_row_ok = (num_rows == 1u) ? !is_verify_step : (multirow_hs_ok && num_rows >= 2u && num_rows <= 8u);
    if (hs_row_ok && can_use_head_screen(sp, grammar_mask, generated_so_far)) {
        const uint64_t row_bytes = static_cast<uint64_t>(weights_.config().dims.hidden_size) * 2ULL;
        const uint64_t tot_h_bytes = static_cast<uint64_t>(num_rows) * row_bytes;
        if (h_rows.size >= tot_h_bytes) {
            HeadScreenDispatch hs{};
            hs.hidden         = h_rows.slice(0u, tot_h_bytes);
            hs.screen_fp8     = gw.screen_fp8;
            hs.screen_scale   = gw.screen_scale;
            hs.screen_err_l2  = gw.screen_err_l2;
            hs.unembed_exact  = gw.unembed;
            hs.scratch_cands  = head_screen_cands_;
            hs.out_token_id   = head_screen_out_id_.slice(0u, static_cast<uint64_t>(num_rows) * sizeof(int32_t));
            hs.out_max_logit  = head_screen_out_max_.slice(0u, static_cast<uint64_t>(num_rows) * sizeof(float));
            hs.max_candidates = 64u;
            kernels_.encode_head_screen_greedy(stream_, hs);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            if (trace) ++trace->head_screen_calls;
            return;
        }
    }

    // Full unembed -> pre-softcap logits [R, 200058] F32
    LmHeadFullDispatch lm{};
    lm.hidden     = h_rows;
    lm.unembed    = gw.unembed;
    lm.out_logits = logits_buf_;
    lm.num_rows   = num_rows;
    lm.exact_rows = (num_rows <= 16u);
    kernels_.encode_lm_head_full(stream_, lm);
    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
    if (trace) ++trace->full_lm_head_calls;

    // Upload sparse logit_bias if present
    BufferView bias_ids_view{};
    BufferView bias_vals_view{};
    const uint32_t bias_cnt = upload_logit_bias_slot(
        0u, std::max<uint32_t>(cfg_.max_num_seqs, 32u), sp,
        bias_ids_buf_, bias_vals_buf_, &bias_ids_view, &bias_vals_view);

    const bool straddles_min = is_verify_step && !sp.ignore_eos &&
                               (generated_so_far < sp.min_tokens) &&
                               ((generated_so_far + num_rows) > sp.min_tokens);
    uint32_t row_eos_mask = 0u;
    if (straddles_min) {
        const uint32_t rem_min = std::min<uint32_t>(sp.min_tokens - generated_so_far, 31u);
        row_eos_mask = (1u << rem_min) - 1u;
    }

    // Mandatory softcap-30 sampler / speculative verifier!
    SamplerDispatch sd{};
    sd.logits            = logits_buf_;
    sd.logit_bias_ids    = bias_ids_view;
    sd.logit_bias_vals   = bias_vals_view;
    sd.grammar_mask      = grammar_mask;
    sd.draft_ids         = draft_ids_view;
    sd.draft_probs       = draft_probs_view;
    sd.out_feedback_slot = fb_slot;
    sd.num_rows          = num_rows;
    sd.bias_count        = bias_cnt;
    sd.pos0              = pos0;
    sd.temperature       = sp.temperature;
    sd.top_p             = sp.top_p;
    sd.top_k             = sp.top_k;
    sd.min_p             = sp.min_p;
    sd.softcap           = weights_.config().dims.final_logit_softcap; // MANDATORY 30.0f!
    sd.philox_seed       = sp.has_seed ? sp.seed : 0ULL;
    sd.ignore_eos        = sp.ignore_eos || (is_verify_step ? ((generated_so_far + num_rows) <= sp.min_tokens) : (generated_so_far < sp.min_tokens));
    sd.is_verify_step    = is_verify_step;
    if (is_verify_step && use_dflash_ && draft_probs_view.valid() && (sp.temperature > 0.0f)) {
        if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_)) {
            if (comp->dflash().has_cand_probs()) {
                comp->sampler().encode_sample_or_verify_mode_b(
                    stream_, sd, row_eos_mask,
                    comp->dflash().cand_ids_view(),
                    comp->dflash().cand_probs_view(),
                    comp->dflash().cand_stride(), 0u);
                return;
            }
        }
    }
    if (straddles_min) {
        if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_)) {
            comp->sampler().encode_sample_or_verify_masked(stream_, sd, row_eos_mask);
        } else {
            kernels_.encode_sample_or_verify(stream_, sd);
        }
    } else {
        kernels_.encode_sample_or_verify(stream_, sd);
    }
}

Status InklingGraph::run_prefill_step(SequenceKVState& slot,
                                      const int32_t* all_tokens,
                                      uint32_t total_len,
                                      uint32_t pos,
                                      uint32_t chunk_len,
                                      const SamplingParams& sampling,
                                      const BufferView& grammar_mask,
                                      uint32_t generated_so_far,
                                      bool export_dspark_taps,
                                      int32_t* out_first_token,
                                      bool* out_eos,
                                      ForwardTraceStats* out_trace) {
    if (!all_tokens || total_len == 0 || pos >= total_len || chunk_len == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "Invalid prefill step bounds");
    }

    const uint32_t cap = std::max<uint32_t>(1u, std::min(chunk_len, max_chunk_rows_));
    const uint32_t chunk = std::min(cap, total_len - pos);
    const bool is_last_chunk = (pos + chunk == total_len);
    const uint32_t D = weights_.config().dims.hidden_size;
    const bool base_dspark = export_dspark_taps && has_drafter() &&
                             (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);
    // DFlash2 uses a 2048-token sliding window ring buffer: skip early prompt chunks completely outside it.
    const uint32_t df_win_start = (use_dflash_ && total_len > 2048u) ? (total_len - 2048u) : 0u;
    const bool use_dspark = base_dspark && (!use_dflash_ || (pos + chunk > df_win_start));

    Status st = kv_mgr_.ensure_capacity(slot, is_last_chunk ? total_len : (pos + chunk));
    if (!st.ok()) return st;

    st = stream_.begin_frame();
    if (!st.ok()) return st;

    flush_pending_dspark_taps_in_frame(&slot);

    const char* no_v014_http_env = std::getenv("DYNAMO_NO_V014_HTTP_FAST");
    const bool  v014_http_fast   = !(no_v014_http_env != nullptr && no_v014_http_env[0] != '\0' &&
                                     std::strcmp(no_v014_http_env, "0") != 0);
    const uint32_t tap_src_start = (v014_http_fast && use_dspark && use_dflash_ && pos < df_win_start)
                                       ? (df_win_start - pos) : 0u;

    st = encode_forward_48_visits(slot, all_tokens + pos, chunk, pos,
                                  /*open_verify=*/false,
                                  /*export_dspark_taps=*/use_dspark,
                                  out_trace,
                                  /*force_exact_rows=*/false,
                                  /*tree_plan=*/nullptr,
                                  /*tap_dst_row_offset=*/0u,
                                  /*tap_src_row_start=*/tap_src_start);
    if (!st.ok()) return st;

    const char* no_v012_pf_env = std::getenv("DYNAMO_NO_V012_PREFILL_OPT");
    const bool  defer_dflash_ingest =
        is_last_chunk && use_dspark && use_dflash_ &&
        !(no_v012_pf_env != nullptr && no_v012_pf_env[0] != '\0' && std::strcmp(no_v012_pf_env, "0") != 0);
    uint32_t defer_ing_pos = 0u, defer_ing_off = 0u, defer_ing_len = 0u;
    if (use_dspark) {
        const uint32_t ing_pos = (use_dflash_ && pos < df_win_start) ? df_win_start : pos;
        const uint32_t ing_off = ing_pos - pos;
        const uint32_t ing_len = (pos + chunk) - ing_pos;
        if (defer_dflash_ingest) {
            defer_ing_pos = ing_pos;
            defer_ing_off = ing_off;
            defer_ing_len = ing_len;
        } else {
            encode_commit_dspark_taps(slot, ing_pos, ing_len, ing_off);
        }
    }

    bool used_head_screen = false;
    if (is_last_chunk) {
        const uint64_t last_row_off = static_cast<uint64_t>(chunk - 1u) * D * 2ULL;
        const BufferView h_last = h_final_buf_.slice(last_row_off, static_cast<uint64_t>(D) * 2ULL);
        used_head_screen = can_use_head_screen(sampling, grammar_mask, generated_so_far);
        encode_head_and_sample(h_last, 1u, total_len - 1u, sampling, grammar_mask,
                               generated_so_far, /*is_verify_step=*/false,
                               BufferView{}, BufferView{}, out_trace);
    }

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;
    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    slot.seq_len = pos + chunk;
    if (defer_dflash_ingest && defer_ing_len > 0u) {
        pending_taps_.clear();
        pending_taps_.push_back({&slot, defer_ing_pos, defer_ing_len, defer_ing_off});
    }

    if (is_last_chunk) {
        int32_t tok = 0;
        if (used_head_screen) {
            if (head_screen_out_id_.host_ptr) {
                std::memcpy(&tok, head_screen_out_id_.host_ptr, sizeof(int32_t));
            }
        } else {
            const auto* fb = reinterpret_cast<const TokenFeedbackSlot*>(
                static_cast<const uint8_t*>(feedback_ring_.host_ptr) +
                static_cast<uint64_t>(feedback_cursor_ % 64u) * sizeof(TokenFeedbackSlot));
            if (fb) tok = fb->token_ids[0];
            ++feedback_cursor_;
        }
        if (out_first_token) *out_first_token = tok;
        if (out_eos) *out_eos = is_stop_token(tok, sampling, generated_so_far + 1u);
    }
    return Status::Ok();
}

Status InklingGraph::run_packed_prefill_step(SequenceKVState* const* slots,
                                             const int32_t* const* all_tokens,
                                             const uint32_t* total_lens,
                                             const uint32_t* positions,
                                             const uint32_t* chunk_lens,
                                             const SamplingParams* const* samplings,
                                             const uint32_t* generated_counts,
                                             const bool* export_dspark_flags,
                                             uint32_t num_streams,
                                             int32_t* out_first_tokens,
                                             bool* out_eos_flags,
                                             ForwardTraceStats* out_trace) {
    if (!initialized_) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_packed_prefill_step: not initialized");
    }
    if (num_streams == 0u || num_streams > 16u || !slots || !all_tokens ||
        !total_lens || !positions || !chunk_lens || !samplings) {
        return Status::Err(ErrorCode::InvalidArgument, "Invalid packed prefill arguments");
    }

    std::array<uint32_t, 16> row_offsets{};
    std::array<bool, 16>     is_last{};
    uint32_t total_rows = 0u;
    bool any_export_dspark = false;
    for (uint32_t b = 0u; b < num_streams; ++b) {
        if (!slots[b] || !all_tokens[b] || !samplings[b] || chunk_lens[b] == 0u ||
            chunk_lens[b] > max_chunk_rows_ || positions[b] >= total_lens[b] ||
            positions[b] + chunk_lens[b] > total_lens[b]) {
            return Status::Err(ErrorCode::InvalidArgument, "Invalid packed prefill stream bounds");
        }
        row_offsets[b] = total_rows;
        total_rows += chunk_lens[b];
        is_last[b] = (positions[b] + chunk_lens[b] == total_lens[b]);
        if (export_dspark_flags && export_dspark_flags[b] && has_drafter() &&
            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade)) {
            const uint32_t win_start = (use_dflash_ && total_lens[b] > 2048u) ? (total_lens[b] - 2048u) : 0u;
            if (!use_dflash_ || (positions[b] + chunk_lens[b] > win_start)) {
                any_export_dspark = true;
            }
        }
        Status st = kv_mgr_.ensure_capacity(*slots[b], is_last[b] ? total_lens[b] : (positions[b] + chunk_lens[b]));
        if (!st.ok()) return st;
    }
    if (total_rows == 0u || total_rows > max_chunk_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "Packed prefill total_rows exceeds max_chunk_rows_");
    }

    Status st = stream_.begin_frame();
    if (!st.ok()) return st;
    flush_pending_dspark_taps_in_frame(nullptr);

    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint32_t core_layers = (mcfg.dims.core_end > mcfg.dims.core_start)
                                     ? (mcfg.dims.core_end - mcfg.dims.core_start)
                                     : 12u;
    const uint64_t batch_bf16_bytes = static_cast<uint64_t>(total_rows) * D * 2ULL;
    const uint64_t batch_f32_bytes  = static_cast<uint64_t>(total_rows) * D * sizeof(float);
    const uint64_t seq_blocks_bytes = 4ULL * D * 2ULL;
    const uint64_t seq_msgs_bytes   = static_cast<uint64_t>(core_layers) * 4ULL * D * sizeof(float);
    const uint64_t prefill_ws_row_bytes =
        static_cast<uint64_t>(kQDim + kRDim + 2u * kKVDim) * 2ULL; // 11008 B (exact 128 B multiple!)

    const char* no_packed_env = std::getenv("DYNAMO_NO_V010_PACKED_OPT");
    const bool no_v010_packed = (no_packed_env != nullptr && no_packed_env[0] != '\0' &&
                                 std::strcmp(no_packed_env, "0") != 0);
    const bool use_v010_packed = !no_v010_packed && has_packed_fix_pipelines_ && has_batch_pipelines_ &&
                                 has_batch_v090_opt_ && batch_weights_supported_ && (num_streams >= 2u) &&
                                 (total_rows > 16u) && ((D & 3u) == 0u) && (mcfg.dims.gate_rank == 64u) &&
                                 (mcfg.dims.num_experts <= 128u);

    const char* no_v011_pk_env = std::getenv("DYNAMO_NO_V011_PACKED_OPT");
    const bool no_v011_packed = (no_v011_pk_env != nullptr && no_v011_pk_env[0] != '\0' &&
                                 std::strcmp(no_v011_pk_env, "0") != 0);
    const char* no_v012_pk_env = std::getenv("DYNAMO_NO_V012_PACKED_OPT");
    const bool no_v012_packed = (no_v012_pk_env != nullptr && no_v012_pk_env[0] != '\0' &&
                                 std::strcmp(no_v012_pk_env, "0") != 0);
    const bool want_ctrl_bf16_cache =
        has_ctrl_bf16_cache_ && (std::getenv("DYNAMO_NO_V011_CTRL_BF16_CACHE") == nullptr) &&
        ctrl_bf16_cache_[0][0].down.data.valid() && ctrl_bf16_cache_[0][0].gain.data.valid() &&
        ctrl_bf16_cache_[0][0].forget.data.valid();
    const bool want_v012_pk = !no_v012_packed && !no_v011_packed && use_v010_packed && has_v012_packed_opt_ &&
                              has_batch_v010_opt_ && want_ctrl_bf16_cache && ((D & 127u) == 0u) && (core_layers <= 12u);
    const char* no_v013_pk_env = std::getenv("DYNAMO_NO_V013_PACKED_FUSE");
    const bool no_v013_packed  = (no_v013_pk_env != nullptr && no_v013_pk_env[0] != '\0' &&
                                  std::strcmp(no_v013_pk_env, "0") != 0);
    const uint32_t pk_bt_s1 = std::min<uint32_t>(total_rows, 4864u);
    const uint32_t pk_bt_s3 = std::min<uint32_t>(total_rows, 4864u);
    const uint32_t pk_bt_max = std::max(pk_bt_s1, pk_bt_s3);
    auto pk_a256 = [](uint64_t x) -> uint64_t { return (x + 255ULL) & ~255ULL; };
    const uint64_t pk_b0_bytes   = want_v012_pk
                                       ? pk_a256(batch_bf16_bytes)
                                       : pk_a256(48ULL * batch_bf16_bytes);
    const uint64_t pk_b1_bytes   = want_v012_pk
                                       ? pk_a256(batch_bf16_bytes)
                                       : pk_a256(48ULL * static_cast<uint64_t>(total_rows) * sizeof(float));
    const uint64_t pk_cf_bytes   = want_v012_pk
                                       ? pk_a256(48ULL * static_cast<uint64_t>(total_rows) * 2ULL * sizeof(float))
                                       : pk_a256(256ULL);
    const uint64_t pk_swm_bytes  = want_v012_pk
                                       ? pk_a256(60ULL * static_cast<uint64_t>(total_rows) * sizeof(float))
                                       : 0ULL;
    const uint64_t pk_mlp_u_bytes = want_v012_pk ? pk_a256(12ULL * batch_bf16_bytes) : 0ULL;
    const uint64_t pk_du_bytes   = pk_a256(3ULL * pk_bt_max * D * 2ULL);
    const uint64_t pk_iwd_bytes  = pk_a256(3ULL * pk_bt_max * sizeof(float));
    const uint64_t pk_wl_bytes   = pk_a256(3ULL * 64ULL * D * 2ULL);
    const uint64_t pk_wr_bytes   = pk_a256(3ULL * 64ULL * D * 2ULL);
    const uint64_t pk_h_bytes    = pk_a256(3ULL * pk_bt_max * 64ULL * 2ULL);
    const uint64_t pk_ysc_bytes  = pk_a256(3ULL * pk_bt_max * sizeof(float));
    const uint64_t pk_yh_bytes   = pk_a256(3ULL * pk_bt_max * D * 2ULL);
    const uint64_t pk_ssp_bytes  = pk_a256(3ULL * pk_bt_max * ((D + 63u) / 64u) * sizeof(float));
    const uint64_t pk_ws_need    = pk_b0_bytes + pk_b1_bytes + pk_cf_bytes + pk_swm_bytes + pk_mlp_u_bytes +
                                   pk_du_bytes + pk_iwd_bytes + pk_wl_bytes + pk_wr_bytes + pk_h_bytes +
                                   pk_ysc_bytes + pk_yh_bytes + pk_ssp_bytes;
    bool use_v011_packed = !no_v011_packed && use_v010_packed && has_v011_packed_opt_ && has_batch_v010_opt_ &&
                           ((D & 63u) == 0u) && (core_layers <= 12u) && (pk_ws_need <= pass_msgs_buf_.size) &&
                           (batch_conv_attn_ptrs_.host_ptr != nullptr) && (batch_conv_mlp_ptrs_.host_ptr != nullptr);
    BufferView pk_bank0{}, pk_bank1{}, pk_coeffs{}, pk_sqrt_wm{}, pk_mlp_msg_u{}, pk_mlp_sqrt_wm{};
    BufferView pk_dest_u{}, pk_inv_wd{}, pk_wl_bf{}, pk_wr_bf{}, pk_h_buf{}, pk_y_sc{}, pk_y_half{}, pk_ss_part{};
    bool all_pos0_zero = true;
    for (uint32_t b = 0u; b < num_streams && all_pos0_zero; ++b) {
        if (positions[b] != 0u) { all_pos0_zero = false; break; }
    }
    if (use_v011_packed) {
        const uint32_t nv = static_cast<uint32_t>(mcfg.visits.size());
        auto* attn_ptrs_base = static_cast<uint8_t*>(batch_conv_attn_ptrs_.host_ptr);
        auto* mlp_ptrs_base  = static_cast<uint8_t*>(batch_conv_mlp_ptrs_.host_ptr);
        const uint64_t dummy_addr = batch_dummy_.view().gpu_addr;
        if (dummy_addr == 0) {
            use_v011_packed = false;
        } else {
            for (uint32_t vi = 0u; vi < nv && use_v011_packed; ++vi) {
                auto* ap = reinterpret_cast<uint64_t*>(attn_ptrs_base + static_cast<size_t>(vi) * 256u);
                auto* mp = reinterpret_cast<uint64_t*>(mlp_ptrs_base  + static_cast<size_t>(vi) * 256u);
                for (uint32_t b = 0u; b < 16u; ++b) {
                    if (b < num_streams) {
                        const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], mcfg.visits[vi].visit_idx);
                        if (kv.conv_ring_attn.gpu_addr == 0 || kv.conv_ring_mlp.gpu_addr == 0) {
                            use_v011_packed = false;
                            break;
                        }
                        ap[b] = kv.conv_ring_attn.gpu_addr;
                        mp[b] = kv.conv_ring_mlp.gpu_addr;
                    } else {
                        ap[b] = dummy_addr;
                        mp[b] = dummy_addr;
                    }
                }
            }
        }
    }
    if (use_v011_packed) {
        uint64_t po = 0ULL;
        pk_bank0   = pass_msgs_buf_.slice(po, pk_b0_bytes);  po += pk_b0_bytes;
        pk_bank1   = pass_msgs_buf_.slice(po, pk_b1_bytes);  po += pk_b1_bytes;
        pk_coeffs  = pass_msgs_buf_.slice(po, pk_cf_bytes);  po += pk_cf_bytes;
        if (pk_swm_bytes > 0ULL) {
            pk_sqrt_wm = pass_msgs_buf_.slice(po, pk_swm_bytes); po += pk_swm_bytes;
            if (want_v012_pk) {
                pk_mlp_sqrt_wm = pk_sqrt_wm.slice(
                    48ULL * static_cast<uint64_t>(total_rows) * sizeof(float),
                    12ULL * static_cast<uint64_t>(total_rows) * sizeof(float));
            }
        }
        if (pk_mlp_u_bytes > 0ULL) {
            pk_mlp_msg_u = pass_msgs_buf_.slice(po, pk_mlp_u_bytes); po += pk_mlp_u_bytes;
        }
        pk_dest_u  = pass_msgs_buf_.slice(po, pk_du_bytes);  po += pk_du_bytes;
        pk_inv_wd  = pass_msgs_buf_.slice(po, pk_iwd_bytes); po += pk_iwd_bytes;
        pk_wl_bf   = pass_msgs_buf_.slice(po, pk_wl_bytes);  po += pk_wl_bytes;
        pk_wr_bf   = pass_msgs_buf_.slice(po, pk_wr_bytes);  po += pk_wr_bytes;
        pk_h_buf   = pass_msgs_buf_.slice(po, pk_h_bytes);   po += pk_h_bytes;
        pk_y_sc    = pass_msgs_buf_.slice(po, pk_ysc_bytes); po += pk_ysc_bytes;
        pk_y_half  = pass_msgs_buf_.slice(po, pk_yh_bytes);  po += pk_yh_bytes;
        pk_ss_part = pass_msgs_buf_.slice(po, pk_ssp_bytes); po += pk_ssp_bytes;
    }
    const bool use_v012_packed    = use_v011_packed && want_v012_pk;
    const bool use_v013_packed    = use_v012_packed && !no_v013_packed && has_v013_packed_fuse_ && (D == 2304u);
    const char* no_v014_pk_env    = std::getenv("DYNAMO_NO_V014_PACKED_CM");
    const bool no_v014_packed     = (no_v014_pk_env != nullptr && no_v014_pk_env[0] != '\0' &&
                                     std::strcmp(no_v014_pk_env, "0") != 0);
    const bool use_v014_packed    = use_v013_packed && !no_v014_packed && has_v014_packed_opt_ &&
                                    (mcfg.dims.num_experts <= 128u);
    const char* no_v016_b_env     = std::getenv("DYNAMO_NO_V016_BATCH_OPT");
    const bool no_v016_packed     = (no_v016_b_env != nullptr && no_v016_b_env[0] != '\0' &&
                                     std::strcmp(no_v016_b_env, "0") != 0);
    const bool use_v016_pk_mr_bk  = use_v014_packed && !no_v016_packed && has_v016_packed_opt_;
    const char* no_v017_pk_env    = std::getenv("DYNAMO_NO_V017_PACKED_OPT");
    const bool no_v017_packed     = (no_v017_pk_env != nullptr && no_v017_pk_env[0] != '\0' &&
                                     std::strcmp(no_v017_pk_env, "0") != 0);
    (void)no_v017_packed;
    const bool  use_v012_pk_regblk = use_v012_packed && !use_v013_packed;

    const char* prof_pk_env       = std::getenv("DYNAMO_PROFILE_PACKED");
    const bool  kProfPacked       = (prof_pk_env != nullptr && prof_pk_env[0] != '\0' && std::strcmp(prof_pk_env, "0") != 0);
    static uint32_t s_prof_pk_calls = 0u;
    const bool  prof_pk           = kProfPacked && (total_rows >= 2048u) && (++s_prof_pk_calls <= 4u);
    double   pk_us[12]            = {};
    uint32_t pk_disp[12]          = {};
    auto pk_flush = [&](int bkt) {
        if (!prof_pk) return;
        pk_disp[bkt] += stream_.dispatches_in_current_frame();
        uint64_t pev = 0;
        if (stream_.commit(&pev).ok() && stream_.wait_event(pev).ok()) {
            pk_us[bkt] += stream_.last_gpu_duration_us();
        }
        (void)stream_.begin_frame();
    };

    struct alignas(4) DsbV011PackedParamsHost {
        uint32_t bt;
        uint32_t total_rows;
        uint32_t row_offset;
        uint32_t D;
        uint32_t N_blocks;
        uint32_t Q;
        uint32_t S;
        uint32_t Sd;
        uint32_t flags;
        uint32_t q_down;
        uint32_t q_gain;
        uint32_t q_forget;
        uint32_t q_base;
        uint32_t m_per_tg;
        uint32_t E;
        uint32_t K_top;
        float    cscale;
        float    eps;
        float    src_eps;
        float    route_scale;
        uint32_t num_streams;
        uint32_t Rr;
        uint32_t pad[2];
        uint32_t row_off[16];
        uint32_t rcnt[16];
        uint32_t pos0[16];
    };

    struct alignas(4) DsbPackedRingWriteParamsHost {
        uint32_t num_streams;
        uint32_t D;
        uint32_t Rr;
        uint32_t pad;
        uint32_t row_off[16];
        uint32_t rcnt[16];
        uint32_t pos0[16];
    };
    struct alignas(4) DsbPackedFixParamsHost {
        uint32_t M_fix;
        uint32_t total_rows;
        uint32_t D;
        uint32_t N_blocks;
        uint32_t Rr;
        uint32_t flags;
        uint32_t Q;
        uint32_t next_nb;
        uint32_t E;
        uint32_t K_top;
        float    cscale;
        float    eps;
        float    src_eps;
        float    route_scale;
        uint32_t pad[2];
        uint32_t fix_row[48];
        uint32_t fix_pos[48];
        uint32_t fix_meta[48];
    };
    struct alignas(4) DsbPackedLoopParamsHost {
        uint32_t B, D, S, Sd, G, q_down, q_gain, q_forget;
        float    eps, src_eps;
        uint32_t pad[2];
    };
    struct alignas(4) DsbPackedRouteParamsHost {
        uint32_t B, D, E, K_top, grid_y_w13, grid_y_w2;
        float    route_scale;
        uint32_t pad;
    };
    struct alignas(4) DsbPackedRouteNormParamsHost {
        uint32_t B, D, E, K_top, ntx, sk;
        float    eps;
        uint32_t pad;
    };

    constexpr float    kPackedConvScale = 0.4472135955f; // 1 / sqrt(5)
    constexpr uint32_t kPackedConvRr    = kSConvHistory + kRingMargin; // 19
    DsbPackedRingWriteParamsHost rwp{};
    DsbPackedFixParamsHost       fp_base{};
    if (use_v010_packed) {
        rwp.num_streams = num_streams;
        rwp.D           = D;
        rwp.Rr          = kPackedConvRr;
        for (uint32_t b = 0u; b < num_streams; ++b) {
            rwp.row_off[b] = row_offsets[b];
            rwp.rcnt[b]    = chunk_lens[b];
            rwp.pos0[b]    = positions[b];
        }
        uint32_t m_fix = 0u;
        for (uint32_t b = 0u; b < num_streams; ++b) {
            if (b == 0u && positions[0] == 0u) continue;
            const uint32_t lim = std::min<uint32_t>(chunk_lens[b], 3u);
            for (uint32_t lt = 0u; lt < lim; ++lt) {
                fp_base.fix_row[m_fix]  = row_offsets[b] + lt;
                fp_base.fix_pos[m_fix]  = positions[b] + lt;
                fp_base.fix_meta[m_fix] = (b & 0xFu) | ((lt & 0xFu) << 4u);
                ++m_fix;
            }
        }
        fp_base.M_fix       = m_fix;
        fp_base.total_rows  = total_rows;
        fp_base.D           = D;
        fp_base.Rr          = kPackedConvRr;
        fp_base.E           = mcfg.dims.num_experts;
        fp_base.K_top       = kTopKExperts;
        fp_base.cscale      = kPackedConvScale;
        fp_base.eps         = mcfg.dims.rms_norm_eps;
        fp_base.src_eps     = kSrcEps;
        fp_base.route_scale = mcfg.dims.route_scale;
    }

    auto pk_safe = [&](const BufferView& v) -> BufferView {
        return v.valid() ? v : batch_dummy_.view();
    };
    auto pk_qk = [](QuantKind q) -> uint32_t {
        if (q == QuantKind::None) return 0u;
        if (q == QuantKind::P12_Lossless) return 3u;
        return 4u;
    };
    auto encode_packed_fix_loop_and_opt_route = [&](uint32_t M_fix, uint32_t S, uint32_t Sd,
                                                    const QuantWeightView* down, const QuantWeightView* gain,
                                                    const QuantWeightView* forget, const BufferView* norm_w,
                                                    const BufferView* out_x,
                                                    bool route_after,
                                                    const BufferView& router_w,
                                                    const BufferView& router_bias) {
        auto qd = [&](uint32_t st_i) -> const QuantWeightView& { return down[std::min(st_i, S - 1u)]; };
        auto qg = [&](uint32_t st_i) -> const QuantWeightView& { return gain[std::min(st_i, S - 1u)]; };
        auto qf = [&](uint32_t st_i) -> const QuantWeightView& { return forget[std::min(st_i, S - 1u)]; };
        auto nw = [&](uint32_t st_i) -> BufferView { return pk_safe(norm_w[std::min(st_i, S - 1u)]); };
        auto ox = [&](uint32_t st_i) -> BufferView { return pk_safe(out_x[std::min(st_i, S - 1u)]); };

        DsbPackedLoopParamsHost lp{};
        lp.B        = M_fix;
        lp.D        = D;
        lp.S        = S;
        lp.Sd       = Sd;
        lp.G        = mcfg.dims.gate_rank;
        lp.q_down   = pk_qk(down[0].quant_kind);
        lp.q_gain   = pk_qk(gain[0].quant_kind);
        lp.q_forget = pk_qk(forget[0].quant_kind);
        lp.eps      = mcfg.dims.rms_norm_eps;
        lp.src_eps  = kSrcEps;

        const BufferView db[8] = {
            batch_pair_buf_.view(),
            pk_safe(qd(0).data), pk_safe(qd(0).scales),
            pk_safe(qd(1).data), pk_safe(qd(1).scales),
            pk_safe(qd(2).data), pk_safe(qd(2).scales),
            batch_h_buf_.view(),
        };
        const BufferView gb[17] = {
            batch_dest_buf_.view(), packed_fix_msg_.view(), batch_h_buf_.view(),
            pk_safe(qg(0).data), pk_safe(qg(0).scales), pk_safe(qf(0).data), pk_safe(qf(0).scales),
            pk_safe(qg(1).data), pk_safe(qg(1).scales), pk_safe(qf(1).data), pk_safe(qf(1).scales),
            pk_safe(qg(2).data), pk_safe(qg(2).scales), pk_safe(qf(2).data), pk_safe(qf(2).scales),
            batch_y_ws_.view(), batch_ss_ws_.view(),
        };

        const bool use_nax_fix = has_batch_v090_opt_ && (M_fix >= 4u) && ((D % 128u) == 0u);
        if (use_nax_fix) {
            const uint32_t ntx_gf = (D + 63u) / 64u;
            const uint32_t gf_gz  = (M_fix <= 16u) ? 1u : ((M_fix + 31u) / 32u);
            const uint32_t sk = (S == 1u)
                ? (((2u * D) % (9u * 128u) == 0u) ? 9u : 4u)
                : (((2u * D) % (6u * 128u) == 0u) ? 6u : 4u);
            lp.pad[0] = sk;
            lp.pad[1] = ntx_gf;
            const MetalPipeline& pl_dn = (M_fix <= 16u) ? pl_batch_loop_down_nax_sk_m16_
                                       : ((M_fix <= 32u) ? pl_batch_loop_down_nax_sk_m32_
                                                         : pl_batch_loop_down_nax_sk_m64_);
            stream_.dispatch_threadgroups(pl_dn, (lp.G + 15u) / 16u, S, sk, 128u, 1u, 1u, db, 8u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            const MetalPipeline& pl_gf = (M_fix <= 16u) ? pl_batch_loop_gf_y_nax_bn64_m16_
                                                        : pl_batch_loop_gf_y_nax_bn64_m32_;
            stream_.dispatch_threadgroups(pl_gf, ntx_gf, S, gf_gz, 128u, 1u, 1u, gb, 17u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            if (route_after) {
                const uint32_t sk_l = (M_fix <= 16u)
                    ? (((D % (6u * 128u)) == 0u) ? 6u : 4u)
                    : (((D % (9u * 128u)) == 0u) ? 9u : (((D % (6u * 128u)) == 0u) ? 6u : 4u));
                DsbPackedRouteNormParamsHost rnp{M_fix, D, mcfg.dims.num_experts, kTopKExperts, ntx_gf, sk_l,
                                                 mcfg.dims.rms_norm_eps, 0u};
                const BufferView fnrb[6] = {
                    batch_y_ws_.view(), batch_ss_ws_.view(), nw(0), router_w,
                    ox(0), batch_route_logits_.view(),
                };
                const MetalPipeline& pl_fnr = (M_fix <= 16u) ? pl_batch_loop_norm_route_bn32_sk_m16_
                                            : ((M_fix <= 32u) ? pl_batch_loop_norm_route_bn32_sk_m32_
                                                              : pl_batch_loop_norm_route_bn32_sk_m64_);
                stream_.dispatch_threadgroups(pl_fnr, (mcfg.dims.num_experts + 31u) / 32u, sk_l, 1u,
                                              128u, 1u, 1u, fnrb, 6u, &rnp, sizeof(rnp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                DsbPackedRouteParamsHost rp_t{M_fix, D, mcfg.dims.num_experts, kTopKExperts, 0u, 0u,
                                              mcfg.dims.route_scale, sk_l};
                const BufferView tkb[4] = {
                    batch_route_logits_.view(), router_bias, packed_fix_ids_.view(), packed_fix_wts_.view(),
                };
                stream_.dispatch_threadgroups(pl_batch_topk_sk_nowrite_, M_fix, 1u, 1u,
                                              32u, 1u, 1u, tkb, 4u, &rp_t, sizeof(rp_t));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
                const BufferView nb[8] = {
                    batch_y_ws_.view(), batch_ss_ws_.view(), nw(0), nw(1), nw(2), ox(0), ox(1), ox(2),
                };
                stream_.dispatch_threadgroups(pl_batch_loop_norm_288_, M_fix, S, 1u,
                                              288u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return;
        }

        const uint32_t ntx = (D + 31u) / 32u;
        stream_.dispatch_threadgroups(pl_batch_loop_down_, lp.G, S, 1u, 128u, 1u, 1u, db, 8u, &lp, sizeof(lp));
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        stream_.dispatch_threadgroups(pl_batch_loop_gf_y_, ntx, S, 1u, 256u, 1u, 1u, gb, 17u, &lp, sizeof(lp));
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        const BufferView nb[8] = {
            batch_y_ws_.view(), batch_ss_ws_.view(), nw(0), nw(1), nw(2), ox(0), ox(1), ox(2),
        };
        stream_.dispatch_threadgroups(pl_batch_loop_norm_, M_fix, S, 1u, 288u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        if (route_after) {
            const uint32_t sk_r = ((D % (9u * 32u)) == 0u) ? 9u : (((D % (6u * 32u)) == 0u) ? 6u : 4u);
            DsbPackedRouteParamsHost rp_t{M_fix, D, mcfg.dims.num_experts, kTopKExperts, 0u, 0u,
                                          mcfg.dims.route_scale, sk_r};
            const BufferView rlb[3] = { ox(0), router_w, batch_route_logits_.view() };
            const MetalPipeline& pl_rl = (M_fix <= 16u) ? pl_batch_route_bn32_sk_m16_
                                       : ((M_fix <= 32u) ? pl_batch_route_bn32_sk_m32_
                                                         : pl_batch_route_bn32_sk_m64_);
            stream_.dispatch_threadgroups(pl_rl, (mcfg.dims.num_experts + 31u) / 32u, sk_r, 1u,
                                          128u, 1u, 1u, rlb, 3u, &rp_t, sizeof(rp_t));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            const BufferView tkb[4] = {
                batch_route_logits_.view(), router_bias, packed_fix_ids_.view(), packed_fix_wts_.view(),
            };
            stream_.dispatch_threadgroups(pl_batch_topk_sk_nowrite_, M_fix, 1u, 1u,
                                          32u, 1u, 1u, tkb, 4u, &rp_t, sizeof(rp_t));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    };

    DsbV011PackedParamsHost pkp_base{};
    if (use_v011_packed) {
        pkp_base.total_rows  = total_rows;
        pkp_base.D           = D;
        pkp_base.E           = mcfg.dims.num_experts;
        pkp_base.K_top       = kTopKExperts;
        pkp_base.cscale      = kPackedConvScale;
        pkp_base.eps         = mcfg.dims.rms_norm_eps;
        pkp_base.src_eps     = kSrcEps;
        pkp_base.route_scale = mcfg.dims.route_scale;
        pkp_base.num_streams = num_streams;
        pkp_base.Rr          = kPackedConvRr;
        for (uint32_t b = 0u; b < num_streams; ++b) {
            pkp_base.row_off[b] = row_offsets[b];
            pkp_base.rcnt[b]    = chunk_lens[b];
            pkp_base.pos0[b]    = positions[b];
        }
    }
    const bool use_v011_pk_ctrl_cache =
        use_v011_packed && has_ctrl_bf16_cache_ && (std::getenv("DYNAMO_NO_V011_CTRL_BF16_CACHE") == nullptr);
    auto pk_ctrl_down = [&](uint32_t coff, const LayerWeights& clw, uint32_t ci) -> const QuantWeightView& {
        return (use_v011_pk_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].down.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].down : clw.ctrl[ci].down;
    };
    auto pk_ctrl_gain = [&](uint32_t coff, const LayerWeights& clw, uint32_t ci) -> const QuantWeightView& {
        return (use_v011_pk_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].gain.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].gain : clw.ctrl[ci].gain;
    };
    auto pk_ctrl_forget = [&](uint32_t coff, const LayerWeights& clw, uint32_t ci) -> const QuantWeightView& {
        return (use_v011_pk_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].forget.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].forget : clw.ctrl[ci].forget;
    };
    auto encode_v011_pk_ctrl_down_dq = [&](uint32_t S, const QuantWeightView* down) {
        if (down[0].quant_kind == QuantKind::None) return; // Direct cached BF16: 0 dequant dispatches!
        auto qd = [&](uint32_t st_i) -> const QuantWeightView& { return down[std::min(st_i, S - 1u)]; };
        DsbV011PackedParamsHost dp = pkp_base;
        dp.S      = S;
        dp.q_down = pk_qk(down[0].quant_kind);
        const BufferView bufs[8] = {
            pk_safe(qd(0).data), pk_safe(qd(0).scales),
            pk_safe(qd(1).data), pk_safe(qd(1).scales),
            pk_safe(qd(2).data), pk_safe(qd(2).scales),
            pk_wl_bf, pk_wr_bf,
        };
        stream_.dispatch_threadgroups(pl_v011_pk_ctrl_down_dequant_, S, 64u, 1u,
                                      256u, 1u, 1u, bufs, 8u, &dp, sizeof(dp));
    };
    auto encode_v011_pk_loop_tail = [&](uint32_t r0, uint32_t bt, uint32_t S, uint32_t Sd, uint32_t q_base,
                                        const QuantWeightView* down, const QuantWeightView* gain,
                                        const QuantWeightView* forget, const BufferView* norm_w,
                                        const BufferView* out_x, bool route_after,
                                        const BufferView& router_w, const BufferView& router_bias) {
        auto qd = [&](uint32_t st_i) -> const QuantWeightView& { return down[std::min(st_i, S - 1u)]; };
        auto qg = [&](uint32_t st_i) -> const QuantWeightView& { return gain[std::min(st_i, S - 1u)]; };
        auto qf = [&](uint32_t st_i) -> const QuantWeightView& { return forget[std::min(st_i, S - 1u)]; };
        auto nw = [&](uint32_t st_i) -> BufferView { return pk_safe(norm_w[std::min(st_i, S - 1u)]); };
        auto ox = [&](uint32_t st_i) -> BufferView { return pk_safe(out_x[std::min(st_i, S - 1u)]); };

        const bool direct_down_bf16 = (down[0].quant_kind == QuantKind::None);
        const bool direct_gf_bf16   = (gain[0].quant_kind == QuantKind::None && forget[0].quant_kind == QuantKind::None);
        const bool use_b01_here     = use_v012_packed && (S > 1u);
        const bool use_hyb_mlp      = use_v012_packed && (S == 1u);
        const BufferView& msg_u_ref = use_hyb_mlp ? pk_mlp_msg_u : pk_bank0;
        const BufferView& swm_ref   = use_hyb_mlp ? pk_mlp_sqrt_wm : pk_bank1;

        DsbV011PackedParamsHost lp = pkp_base;
        lp.bt         = bt;
        lp.row_offset = r0;
        lp.S          = S;
        lp.Sd         = Sd;
        lp.q_down     = pk_qk(down[0].quant_kind);
        lp.q_gain     = pk_qk(gain[0].quant_kind);
        lp.q_forget   = pk_qk(forget[0].quant_kind);
        lp.q_base     = use_hyb_mlp ? (q_base >> 2u) : q_base;
        lp.m_per_tg   = direct_gf_bf16 ? 128u : ((bt >= 256u) ? 256u : 128u);
        if (direct_down_bf16) lp.flags |= 16u;

        // v0.13.0 Bit-Exact 1-dispatch fused MLP loop tail + RMSNorm + NAX router + top-k (-48d on mr!)
        if (use_v013_packed && route_after && S == 1u && use_hyb_mlp && direct_down_bf16 && direct_gf_bf16) {
            const BufferView f1b[14] = {
                pk_dest_u, pk_inv_wd, msg_u_ref, swm_ref,
                pk_safe(qd(0).data), pk_safe(qg(0).data), pk_safe(qf(0).data),
                nw(0), pk_safe(router_w), pk_safe(router_bias),
                ox(0), scratch_expert_ids_, scratch_expert_wts_, pk_y_half,
            };
            stream_.dispatch_threadgroups(use_v016_pk_mr_bk ? pl_v016_pk_loop_full_route_msgu_ : pl_v013_pk_loop_full_route_msgu_,
                                          (bt + 15u) / 16u, 1u, 1u,
                                          128u, 1u, 1u, f1b, 14u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            return;
        }

        if (use_b01_here && direct_down_bf16) {
            const BufferView db12[11] = {
                pk_dest_u, pk_inv_wd, pk_bank0, pk_bank1, pk_coeffs, pk_sqrt_wm,
                pk_safe(qd(0).data), pk_safe(qd(1).data), pk_safe(qd(2).data),
                pk_h_buf, pk_y_sc,
            };
            if (use_v014_packed && S == 3u) {
                stream_.dispatch_threadgroups(pl_v014_pk_loop_down_implicit_b01_s3_m32_, 1u, (bt + 31u) / 32u, 1u,
                                              192u, 1u, 1u, db12, 11u, &lp, sizeof(lp));
            } else {
                stream_.dispatch_threadgroups(pl_v012_pk_loop_down_implicit_b01_, S, (bt + 31u) / 32u, 1u,
                                              64u, 1u, 1u, db12, 11u, &lp, sizeof(lp));
            }
        } else {
            const BufferView db[12] = {
                pk_dest_u, pk_inv_wd, msg_u_ref, swm_ref, pk_coeffs,
                pk_wl_bf, pk_wr_bf,
                pk_safe(direct_down_bf16 ? qd(0).data : qd(0).scales),
                pk_safe(direct_down_bf16 ? qd(1).data : qd(1).scales),
                pk_safe(direct_down_bf16 ? qd(2).data : qd(2).scales),
                pk_h_buf, pk_y_sc,
            };
            stream_.dispatch_threadgroups(pl_v011_pk_loop_down_implicit_, S, (bt + 31u) / 32u, 1u,
                                          64u, 1u, 1u, db, 12u, &lp, sizeof(lp));
        }
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);

        const BufferView gb[21] = {
            pk_dest_u, pk_inv_wd, msg_u_ref, swm_ref, pk_coeffs, pk_y_sc, pk_h_buf,
            pk_safe(qg(0).data), pk_safe(qg(0).scales), pk_safe(qf(0).data), pk_safe(qf(0).scales),
            pk_safe(qg(1).data), pk_safe(qg(1).scales), pk_safe(qf(1).data), pk_safe(qf(1).scales),
            pk_safe(qg(2).data), pk_safe(qg(2).scales), pk_safe(qf(2).data), pk_safe(qf(2).scales),
            pk_y_half, pk_ss_part,
        };
        const BufferView gb_bf16[14] = {
            pk_dest_u, pk_inv_wd, msg_u_ref, swm_ref, pk_y_sc, pk_h_buf,
            pk_safe(qg(0).data), pk_safe(qf(0).data),
            pk_safe(qg(1).data), pk_safe(qf(1).data),
            pk_safe(qg(2).data), pk_safe(qf(2).data),
            pk_y_half, pk_ss_part,
        };
        const BufferView gb_bf16_b01[16] = {
            pk_dest_u, pk_inv_wd, pk_bank0, pk_bank1, pk_coeffs, pk_sqrt_wm, pk_y_sc, pk_h_buf,
            pk_safe(qg(0).data), pk_safe(qf(0).data),
            pk_safe(qg(1).data), pk_safe(qf(1).data),
            pk_safe(qg(2).data), pk_safe(qf(2).data),
            pk_y_half, pk_ss_part,
        };
        auto dispatch_gf = [&](uint32_t gx, const DsbV011PackedParamsHost& gfp) {
            const uint32_t gz = (bt + gfp.m_per_tg - 1u) / gfp.m_per_tg;
            if (use_b01_here && direct_gf_bf16) {
                stream_.dispatch_threadgroups(pl_v012_pk_loop_gf_y_implicit_bf16_b01_,
                                              gx, (D + 63u) / 64u, gz,
                                              256u, 1u, 1u, gb_bf16_b01, 16u, &gfp, sizeof(gfp));
            } else if (direct_gf_bf16) {
                stream_.dispatch_threadgroups(pl_v011_pk_loop_gf_y_implicit_bf16_,
                                              gx, (D + 63u) / 64u, gz,
                                              256u, 1u, 1u, gb_bf16, 14u, &gfp, sizeof(gfp));
            } else {
                stream_.dispatch_threadgroups(pl_v011_pk_loop_gf_y_implicit_,
                                              gx, (D + 63u) / 64u, gz,
                                              256u, 1u, 1u, gb, 21u, &gfp, sizeof(gfp));
            }
        };
        const bool stream_gf = (!route_after) && (S > 1u) && !use_v012_packed;
        if (stream_gf) {
            const BufferView nb[9] = {
                pk_y_half, pk_ss_part, pk_y_sc,
                nw(0), nw(1), nw(2), ox(0), ox(1), ox(2),
            };
            for (uint32_t si = 0u; si < S; ++si) {
                DsbV011PackedParamsHost lps = lp;
                lps.flags |= 8u;
                lps.pad[0] = si;
                dispatch_gf(1u, lps);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                stream_.dispatch_threadgroups(pl_v011_pk_loop_norm_y_half_, bt, 1u, 1u,
                                              192u, 1u, 1u, nb, 9u, &lps, sizeof(lps));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        } else {
            dispatch_gf(S, lp);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            if (route_after) {
                const BufferView nrb[9] = {
                    pk_y_half, pk_ss_part, pk_y_sc,
                    nw(0), pk_safe(router_w), pk_safe(router_bias),
                    ox(0), scratch_expert_ids_, scratch_expert_wts_,
                };
                stream_.dispatch_threadgroups(pl_v011_pk_loop_norm_route_nax_topk_,
                                              1u, (bt + 15u) / 16u, 1u,
                                              128u, 1u, 1u, nrb, 9u, &lp, sizeof(lp));
            } else {
                const BufferView nb[9] = {
                    pk_y_half, pk_ss_part, pk_y_sc,
                    nw(0), nw(1), nw(2), ox(0), ox(1), ox(2),
                };
                stream_.dispatch_threadgroups(pl_v011_pk_loop_norm_y_half_, bt, S, 1u,
                                              192u, 1u, 1u, nb, 9u, &lp, sizeof(lp));
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    };

    if (token_ids_in_.host_ptr) {
        auto* dst = static_cast<int32_t*>(token_ids_in_.host_ptr);
        for (uint32_t b = 0u; b < num_streams; ++b) {
            std::memcpy(dst + row_offsets[b], all_tokens[b] + positions[b],
                        static_cast<size_t>(chunk_lens[b]) * sizeof(int32_t));
        }
    }
    encode_embed_norm(token_ids_in_, total_rows, partial_buf_);

    struct alignas(4) RmsNormParamsLocal {
        uint32_t num_rows;
        uint32_t dim;
        float    eps;
        uint32_t pad;
    };

    const uint32_t num_visits = static_cast<uint32_t>(mcfg.visits.size());
    if (prof_pk) pk_flush(0);
    for (uint32_t vi = 0u; vi < num_visits; ++vi) {
        const VisitScheduleEntry& ve = mcfg.visits[vi];
        const LayerWeights& lw = weights_.layers()[ve.layer_idx];
        const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;

        if (out_trace) {
            ++out_trace->visits_executed;
            if (ve.is_full) ++out_trace->full_visits_executed;
            else            ++out_trace->local_visits_executed;
        }

        if (ve.is_prelude_save) {
            stream_.stage_barrier(StageBarrier::DispatchToBlit);
            stream_.copy_buffer(partial_buf_, prelude_partial_buf_, batch_bf16_bytes);
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            if (out_trace) ++out_trace->prelude_saves;
        }
        if (ve.is_loop_restart) {
            if (use_v012_packed) {
                const BufferView mcbufs[8] = {
                    blocks_buf_.slice(2ULL * batch_bf16_bytes, batch_bf16_bytes),
                    partial_buf_.slice(0, batch_bf16_bytes),
                    gw.all_loop_msg_queries,
                    pk_bank0,
                    pk_bank1,
                    pk_coeffs,
                    pk_sqrt_wm,
                    pk_mlp_msg_u,
                };
                stream_.dispatch_threadgroups(pl_v012_pk_loop_msg_coeffs_hybrid_,
                                              1u, (total_rows + 3u) / 4u, 1u,
                                              192u, 1u, 1u, mcbufs, 8u, &pkp_base, sizeof(pkp_base));
            } else if (use_v011_packed) {
                const BufferView mcbufs[6] = {
                    blocks_buf_.slice(2ULL * batch_bf16_bytes, batch_bf16_bytes),
                    partial_buf_.slice(0, batch_bf16_bytes),
                    gw.all_loop_msg_queries,
                    pk_bank0,
                    pk_bank1,
                    pk_coeffs,
                };
                stream_.dispatch_threadgroups(pl_v011_pk_loop_msg_coeffs_,
                                              2u, total_rows, 1u,
                                              192u, 1u, 1u, mcbufs, 6u, &pkp_base, sizeof(pkp_base));
            } else if (use_v010_packed) {
                LoopMsgPreDispatch mp{};
                mp.bank0      = blocks_buf_.slice(2ULL * batch_bf16_bytes, batch_bf16_bytes);
                mp.bank1      = partial_buf_.slice(0, batch_bf16_bytes);
                mp.loop_msg_q = gw.all_loop_msg_queries;
                mp.out_msgs   = pass_msgs_buf_;
                mp.num_rows   = total_rows;
                kernels_.encode_loop_msg_pre(stream_, mp);
            } else {
                for (uint32_t b = 0u; b < num_streams; ++b) {
                    const uint32_t roff = row_offsets[b];
                    const uint32_t rcnt = chunk_lens[b];
                    const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                    LoopMsgPreDispatch mp{};
                    mp.bank0      = b_blocks.slice(2ULL * rcnt * D * 2ULL, rcnt * D * 2ULL);
                    mp.bank1      = partial_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    mp.loop_msg_q = gw.all_loop_msg_queries;
                    mp.out_msgs   = pass_msgs_buf_.slice(roff * seq_msgs_bytes, rcnt * seq_msgs_bytes);
                    mp.num_rows   = rcnt;
                    kernels_.encode_loop_msg_pre(stream_, mp);
                }
            }
            stream_.stage_barrier(StageBarrier::AllToAll);
            stream_.copy_buffer(prelude_partial_buf_, partial_buf_, batch_bf16_bytes);
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            if (out_trace) ++out_trace->loop_restarts;
            pk_flush(1);
        }

        if (any_export_dspark && ve.dspark_tap_slot >= 0) {
            stream_.stage_barrier(StageBarrier::DispatchToBlit);
            stream_.copy_buffer(partial_buf_, tap_bufs_[ve.dspark_tap_slot], batch_bf16_bytes);
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            if (out_trace) {
                ++out_trace->dspark_taps_exported;
                out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
            }
        }

        // Step 1: Prep attention inputs + shared InProj over all packed rows
        if (ve.layer_idx == 0u || ve.is_loop_restart) {
            if (ve.layer_idx == 0u && has_embed_pipeline_) {
                RmsNormParamsLocal np{total_rows, D, mcfg.dims.rms_norm_eps, 0};
                const BufferView nbufs[3] = {partial_buf_, lw.attn_norm, scratch_x_q_};
                stream_.dispatch_threadgroups(pl_rmsnorm_, total_rows, 1, 1, 256, 1, 1,
                                              nbufs, 3, &np, sizeof(np));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                InProjDispatch ip{};
                ip.x_q             = scratch_x_q_;
                ip.x_k             = scratch_x_q_;
                ip.x_v             = scratch_x_q_;
                ip.w_unified       = lw.in_proj;
                ip.w_main          = lw.in_proj_main;
                ip.w_r             = lw.wr_du;
                ip.w_sink          = lw.sink_proj;
                ip.w_kv_taps       = lw.kv_taps;
                ip.out_q           = scratch_q_;
                ip.out_r           = scratch_r_;
                ip.out_gate        = scratch_gate_;
                ip.out_sink        = scratch_sink_;
                ip.out_k           = scratch_k_;
                ip.out_v           = scratch_v_;
                ip.out_k_taps      = scratch_k_taps_;
                ip.out_v_taps      = scratch_v_taps_;
                ip.num_rows        = total_rows;
                ip.is_full_layer   = lw.is_full_layer;
                ip.split_sensitive = lw.split_sensitive;
                ip.exact_rows      = false;
                kernels_.encode_in_proj(stream_, ip);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            } else if (use_v011_packed && ve.is_loop_restart) {
                const uint32_t q_vp = lw.is_full_layer ? 3u : 1u;
                const QuantWeightView c_dn[3] = {pk_ctrl_down(core_off, lw, 0u), pk_ctrl_down(core_off, lw, 1u), pk_ctrl_down(core_off, lw, 2u)};
                const QuantWeightView c_gn[3] = {pk_ctrl_gain(core_off, lw, 0u), pk_ctrl_gain(core_off, lw, 1u), pk_ctrl_gain(core_off, lw, 2u)};
                const QuantWeightView c_fg[3] = {pk_ctrl_forget(core_off, lw, 0u), pk_ctrl_forget(core_off, lw, 1u), pk_ctrl_forget(core_off, lw, 2u)};
                const BufferView nw3[3] = {
                    lw.is_full_layer ? lw.q_norm : lw.attn_norm,
                    lw.is_full_layer ? lw.k_norm : lw.attn_norm,
                    lw.is_full_layer ? lw.v_norm : lw.attn_norm,
                };
                const BufferView ox3[3] = {scratch_x_q_, scratch_x_k_, scratch_x_v_};
                for (uint32_t r0 = 0u; r0 < total_rows; r0 += pk_bt_s3) {
                    const uint32_t bt = std::min<uint32_t>(pk_bt_s3, total_rows - r0);
                    DsbV011PackedParamsHost vpp = pkp_base;
                    vpp.bt         = bt;
                    vpp.row_offset = r0;
                    vpp.N_blocks   = ve.num_blocks_entering;
                    vpp.Q          = q_vp;
                    const BufferView vbufs[5] = {
                        blocks_buf_, partial_buf_, gw.attn_queries[ve.layer_idx - 1u],
                        pk_dest_u, pk_inv_wd,
                    };
                    stream_.dispatch_threadgroups(use_v012_pk_regblk ? pl_v012_pk_visit_prep_u_ : pl_v011_pk_visit_prep_u_,
                                                  bt, 1u, 1u,
                                                  192u, 1u, 1u, vbufs, 5u, &vpp, sizeof(vpp));
                    if (r0 == 0u) encode_v011_pk_ctrl_down_dq(3u, c_dn);
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    encode_v011_pk_loop_tail(r0, bt, 3u, q_vp, core_off * 4u,
                                             c_dn, c_gn, c_fg, nw3, ox3,
                                             /*route_after=*/false, BufferView{}, BufferView{});
                }
                InProjDispatch ip{};
                ip.x_q             = scratch_x_q_;
                ip.x_k             = scratch_x_k_;
                ip.x_v             = scratch_x_v_;
                ip.w_unified       = lw.in_proj;
                ip.w_main          = lw.in_proj_main;
                ip.w_r             = lw.wr_du;
                ip.w_sink          = lw.sink_proj;
                ip.w_kv_taps       = lw.kv_taps;
                ip.out_q           = scratch_q_;
                ip.out_r           = scratch_r_;
                ip.out_gate        = scratch_gate_;
                ip.out_sink        = scratch_sink_;
                ip.out_k           = scratch_k_;
                ip.out_v           = scratch_v_;
                ip.out_k_taps      = scratch_k_taps_;
                ip.out_v_taps      = scratch_v_taps_;
                ip.num_rows        = total_rows;
                ip.is_full_layer   = lw.is_full_layer;
                ip.split_sensitive = lw.split_sensitive;
                ip.exact_rows      = false;
                kernels_.encode_in_proj(stream_, ip);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            } else if (use_v010_packed) {
                VisitPrepInProjDispatch vp{};
                vp.blocks   = blocks_buf_;
                vp.partial  = partial_buf_;
                vp.attn_q   = (ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{};
                vp.msgs_qkv = ve.is_looped
                    ? pass_msgs_buf_.slice(static_cast<uint64_t>(core_off) * 4ULL * batch_f32_bytes,
                                           3ULL * batch_f32_bytes)
                    : BufferView{};
                if (ve.is_looped) {
                    for (int c = 0; c < 3; ++c) {
                        vp.ctrl_down[c]   = lw.ctrl[c].down;
                        vp.ctrl_gain[c]   = lw.ctrl[c].gain;
                        vp.ctrl_forget[c] = lw.ctrl[c].forget;
                    }
                }
                vp.norm_w[0]               = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                vp.norm_w[1]               = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                vp.norm_w[2]               = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                vp.in_proj.x_q             = scratch_x_q_;
                vp.in_proj.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                vp.in_proj.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                vp.in_proj.w_unified       = lw.in_proj;
                vp.in_proj.w_main          = lw.in_proj_main;
                vp.in_proj.w_r             = lw.wr_du;
                vp.in_proj.w_sink          = lw.sink_proj;
                vp.in_proj.w_kv_taps       = lw.kv_taps;
                vp.in_proj.out_q           = scratch_q_;
                vp.in_proj.out_r           = scratch_r_;
                vp.in_proj.out_gate        = scratch_gate_;
                vp.in_proj.out_sink        = scratch_sink_;
                vp.in_proj.out_k           = scratch_k_;
                vp.in_proj.out_v           = scratch_v_;
                vp.in_proj.out_k_taps      = scratch_k_taps_;
                vp.in_proj.out_v_taps      = scratch_v_taps_;
                vp.in_proj.num_rows        = total_rows;
                vp.in_proj.is_full_layer   = lw.is_full_layer;
                vp.in_proj.split_sensitive = lw.split_sensitive;
                vp.in_proj.exact_rows      = false;
                vp.visit_idx               = ve.visit_idx;
                vp.num_blocks              = ve.num_blocks_entering;
                vp.is_layer0               = (ve.layer_idx == 0u);
                vp.looped_pass             = ve.is_looped;
                kernels_.encode_visit_prep_inproj(stream_, vp);
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
                for (uint32_t b = 0u; b < num_streams; ++b) {
                    const uint32_t roff = row_offsets[b];
                    const uint32_t rcnt = chunk_lens[b];
                    const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                    const BufferView b_msgs_qkv = ve.is_looped
                        ? pass_msgs_buf_.slice(roff * seq_msgs_bytes + static_cast<uint64_t>(core_off) * 4ULL * rcnt * D * sizeof(float),
                                               3ULL * rcnt * D * sizeof(float))
                        : BufferView{};
                    VisitPrepInProjDispatch vp{};
                    vp.blocks   = b_blocks;
                    vp.partial  = partial_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.attn_q   = (ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{};
                    vp.msgs_qkv = b_msgs_qkv;
                    if (ve.is_looped) {
                        for (int c = 0; c < 3; ++c) {
                            vp.ctrl_down[c]   = lw.ctrl[c].down;
                            vp.ctrl_gain[c]   = lw.ctrl[c].gain;
                            vp.ctrl_forget[c] = lw.ctrl[c].forget;
                        }
                    }
                    vp.norm_w[0]               = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                    vp.norm_w[1]               = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                    vp.norm_w[2]               = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                    vp.in_proj.x_q             = scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.in_proj.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_.slice(roff * D * 2ULL, rcnt * D * 2ULL) : scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.in_proj.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_.slice(roff * D * 2ULL, rcnt * D * 2ULL) : scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.in_proj.w_unified       = lw.in_proj;
                    vp.in_proj.w_main          = lw.in_proj_main;
                    vp.in_proj.w_r             = lw.wr_du;
                    vp.in_proj.w_sink          = lw.sink_proj;
                    vp.in_proj.w_kv_taps       = lw.kv_taps;
                    vp.in_proj.out_q           = scratch_q_.slice(roff * kQDim * 2ULL, rcnt * kQDim * 2ULL);
                    vp.in_proj.out_r           = scratch_r_.slice(roff * kRDim * 2ULL, rcnt * kRDim * 2ULL);
                    vp.in_proj.out_gate        = scratch_gate_.slice(roff * kQDim * 2ULL, rcnt * kQDim * 2ULL);
                    vp.in_proj.out_sink        = scratch_sink_.slice(roff * kNumQHeads * 2ULL, rcnt * kNumQHeads * 2ULL);
                    vp.in_proj.out_k           = scratch_k_.slice(roff * kKVDim * 2ULL, rcnt * kKVDim * 2ULL);
                    vp.in_proj.out_v           = scratch_v_.slice(roff * kKVDim * 2ULL, rcnt * kKVDim * 2ULL);
                    vp.in_proj.out_k_taps      = scratch_k_taps_.slice(roff * kDynTapDim * 2ULL, rcnt * kDynTapDim * 2ULL);
                    vp.in_proj.out_v_taps      = scratch_v_taps_.slice(roff * kDynTapDim * 2ULL, rcnt * kDynTapDim * 2ULL);
                    vp.in_proj.num_rows        = rcnt;
                    vp.in_proj.is_full_layer   = lw.is_full_layer;
                    vp.in_proj.split_sensitive = lw.split_sensitive;
                    vp.in_proj.exact_rows      = (rcnt <= 8u);
                    vp.visit_idx               = ve.visit_idx;
                    vp.num_blocks              = ve.num_blocks_entering;
                    vp.is_layer0               = (ve.layer_idx == 0u);
                    vp.looped_pass             = ve.is_looped;
                    kernels_.encode_visit_prep_inproj(stream_, vp);
                }
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        } else {
            InProjDispatch ip{};
            ip.x_q             = scratch_x_q_;
            ip.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
            ip.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
            ip.w_unified       = lw.in_proj;
            ip.w_main          = lw.in_proj_main;
            ip.w_r             = lw.wr_du;
            ip.w_sink          = lw.sink_proj;
            ip.w_kv_taps       = lw.kv_taps;
            ip.out_q           = scratch_q_;
            ip.out_r           = scratch_r_;
            ip.out_gate        = scratch_gate_;
            ip.out_sink        = scratch_sink_;
            ip.out_k           = scratch_k_;
            ip.out_v           = scratch_v_;
            ip.out_k_taps      = scratch_k_taps_;
            ip.out_v_taps      = scratch_v_taps_;
            ip.num_rows        = total_rows;
            ip.is_full_layer   = lw.is_full_layer;
            ip.split_sensitive = lw.split_sensitive;
            ip.exact_rows      = false;
            kernels_.encode_in_proj(stream_, ip);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        pk_flush(2);

        // Step 2: Packed Multi-Stream NAX Flash Prefill (v0.12.0: 384->96d) for T > 16, split-K for T <= 16
        uint32_t total_split_rows = 0u;
        uint32_t num_nax_streams = 0u;
        bool nax_kv_uniform = true;
        KVDtype nax_kv_dtype = KVDtype::BF16;
        for (uint32_t b = 0u; b < num_streams; ++b) {
            if (chunk_lens[b] <= 16u) {
                total_split_rows += chunk_lens[b];
            } else {
                if (num_nax_streams == 0u) nax_kv_dtype = slots[b]->kv_dtype;
                else if (slots[b]->kv_dtype != nax_kv_dtype) nax_kv_uniform = false;
                ++num_nax_streams;
            }
        }
        static const bool kNoV012PackedAttnWire = (std::getenv("DYNAMO_NO_V012_PACKED_ATTN_WIRE") != nullptr);
        bool ran_packed_attn_batch = false;
#if DYNAMO_HAS_ATTN_DISPATCHER
        if (!kNoV012PackedAttnWire && comp_kernels_ != nullptr &&
            num_nax_streams >= 2u && num_nax_streams <= 64u && nax_kv_uniform) {
            BatchPrefillStreamInput batch_inputs[64];
            uint32_t bi = 0u;
            for (uint32_t b = 0u; b < num_streams; ++b) {
                if (chunk_lens[b] <= 16u) continue;
                const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx);
                BatchPrefillStreamInput& st = batch_inputs[bi++];
                st.conv_ring_k = kv.conv_ring_k;
                st.conv_ring_v = kv.conv_ring_v;
                st.kv_cache_k  = kv.kv_cache_k;
                st.kv_cache_v  = kv.kv_cache_v;
                st.kv_scales_k = kv.kv_scales_k;
                st.kv_scales_v = kv.kv_scales_v;
                st.kv_hot_bf16 = kv.kv_hot_bf16;
                st.page_table  = kv.page_table;
                st.pos0        = positions[b];
                st.row_off     = row_offsets[b];
                st.num_tokens  = chunk_lens[b];
            }
            BatchAttnPrefillDispatch bp{};
            bp.q_raw          = scratch_q_;
            bp.r_raw          = scratch_r_;
            bp.gate           = scratch_gate_;
            bp.sink           = scratch_sink_;
            bp.k_raw          = scratch_k_;
            bp.v_raw          = scratch_v_;
            bp.k_taps         = scratch_k_taps_;
            bp.v_taps         = scratch_v_taps_;
            bp.q_l2_scale     = lw.q_l2_clip;
            bp.rel_l2_scale   = lw.rel_l2_clip;
            bp.rel_proj_t     = lw.rel_proj_t;
            bp.k_sconv_w      = lw.k_sconv;
            bp.v_sconv_w      = lw.v_sconv;
            bp.out_gated      = scratch_attn_gated_;
            bp.scratch        = scratch_prefill_ws_;
            bp.streams        = batch_inputs;
            bp.num_streams    = bi;
            bp.visit_idx      = ve.visit_idx;
            bp.ring_capacity  = kSlidingWindow + kRingMargin;
            bp.page_tokens    = cfg_.kv_page_tokens;
            bp.kv_dtype       = nax_kv_dtype;
            bp.is_full_visit  = ve.is_full;
            bp.int8_qk        = cfg_.enable_int8_qk_prefill && ve.is_full;
            bp.rel_on_the_fly = true;
            if (comp_kernels_->supports_batch_attn_prefill(bp)) {
                if (out_trace) out_trace->prefill_nax_visits += bi;
                comp_kernels_->encode_attn_prefill_nax_batch(stream_, bp);
                ran_packed_attn_batch = true;
            }
        }
#endif
        const uint64_t split_per_row = scratch_split_kv_.size / std::max<uint32_t>(total_split_rows, 1u);
        uint32_t split_row_cursor = 0u;
        for (uint32_t b = 0u; b < num_streams; ++b) {
            const uint32_t roff = row_offsets[b];
            const uint32_t rcnt = chunk_lens[b];
            if (rcnt > 16u && ran_packed_attn_batch) continue;
            const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx);
            if (rcnt > 16u) {
                if (out_trace) ++out_trace->prefill_nax_visits;
                AttnPrefillNaxDispatch ap{};
                ap.q_raw          = scratch_q_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
                ap.r_raw          = scratch_r_.slice(static_cast<uint64_t>(roff) * kRDim * 2ULL, static_cast<uint64_t>(rcnt) * kRDim * 2ULL);
                ap.gate           = scratch_gate_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
                ap.sink           = scratch_sink_.slice(static_cast<uint64_t>(roff) * kNumQHeads * 2ULL, static_cast<uint64_t>(rcnt) * kNumQHeads * 2ULL);
                ap.k_raw          = scratch_k_.slice(static_cast<uint64_t>(roff) * kKVDim * 2ULL, static_cast<uint64_t>(rcnt) * kKVDim * 2ULL);
                ap.v_raw          = scratch_v_.slice(static_cast<uint64_t>(roff) * kKVDim * 2ULL, static_cast<uint64_t>(rcnt) * kKVDim * 2ULL);
                ap.k_taps         = scratch_k_taps_.slice(static_cast<uint64_t>(roff) * kDynTapDim * 2ULL, static_cast<uint64_t>(rcnt) * kDynTapDim * 2ULL);
                ap.v_taps         = scratch_v_taps_.slice(static_cast<uint64_t>(roff) * kDynTapDim * 2ULL, static_cast<uint64_t>(rcnt) * kDynTapDim * 2ULL);
                ap.q_l2_scale     = lw.q_l2_clip;
                ap.rel_l2_scale   = lw.rel_l2_clip;
                ap.rel_proj_t     = lw.rel_proj_t;
                ap.k_sconv_w      = lw.k_sconv;
                ap.v_sconv_w      = lw.v_sconv;
                ap.conv_ring_k    = kv.conv_ring_k;
                ap.conv_ring_v    = kv.conv_ring_v;
                ap.kv_cache_k     = kv.kv_cache_k;
                ap.kv_cache_v     = kv.kv_cache_v;
                ap.kv_scales_k    = kv.kv_scales_k;
                ap.kv_scales_v    = kv.kv_scales_v;
                ap.kv_hot_bf16    = kv.kv_hot_bf16;
                ap.page_table     = kv.page_table;
                ap.out_gated      = scratch_attn_gated_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
                ap.scratch        = scratch_prefill_ws_.slice(static_cast<uint64_t>(roff) * prefill_ws_row_bytes,
                                                              static_cast<uint64_t>(rcnt) * prefill_ws_row_bytes);
                ap.visit_idx      = ve.visit_idx;
                ap.pos0           = positions[b];
                ap.num_tokens     = rcnt;
                ap.ring_capacity  = kSlidingWindow + kRingMargin;
                ap.page_tokens    = cfg_.kv_page_tokens;
                ap.kv_dtype       = slots[b]->kv_dtype;
                ap.is_full_visit  = ve.is_full;
                ap.int8_qk        = cfg_.enable_int8_qk_prefill && ve.is_full;
                ap.rel_on_the_fly = true;
                kernels_.encode_attn_prefill_nax(stream_, ap);
            } else {
                const uint64_t split_bytes = (static_cast<uint64_t>(rcnt) * split_per_row) & ~(kDynamoTensorAlign - 1ULL);
                const uint64_t split_off   = (static_cast<uint64_t>(split_row_cursor) * split_per_row) & ~(kDynamoTensorAlign - 1ULL);
                split_row_cursor += rcnt;
                AttnDecodeFusedDispatch ad{};
                ad.q_raw            = scratch_q_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
                ad.r_raw            = scratch_r_.slice(static_cast<uint64_t>(roff) * kRDim * 2ULL, static_cast<uint64_t>(rcnt) * kRDim * 2ULL);
                ad.gate             = scratch_gate_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
                ad.sink             = scratch_sink_.slice(static_cast<uint64_t>(roff) * kNumQHeads * 2ULL, static_cast<uint64_t>(rcnt) * kNumQHeads * 2ULL);
                ad.k_raw            = scratch_k_.slice(static_cast<uint64_t>(roff) * kKVDim * 2ULL, static_cast<uint64_t>(rcnt) * kKVDim * 2ULL);
                ad.v_raw            = scratch_v_.slice(static_cast<uint64_t>(roff) * kKVDim * 2ULL, static_cast<uint64_t>(rcnt) * kKVDim * 2ULL);
                ad.k_taps           = scratch_k_taps_.slice(static_cast<uint64_t>(roff) * kDynTapDim * 2ULL, static_cast<uint64_t>(rcnt) * kDynTapDim * 2ULL);
                ad.v_taps           = scratch_v_taps_.slice(static_cast<uint64_t>(roff) * kDynTapDim * 2ULL, static_cast<uint64_t>(rcnt) * kDynTapDim * 2ULL);
                ad.q_l2_scale       = lw.q_l2_clip;
                ad.rel_l2_scale     = lw.rel_l2_clip;
                ad.rel_proj_t       = lw.rel_proj_t;
                ad.k_sconv_w        = lw.k_sconv;
                ad.v_sconv_w        = lw.v_sconv;
                ad.conv_ring_k      = kv.conv_ring_k;
                ad.conv_ring_v      = kv.conv_ring_v;
                ad.kv_cache_k       = kv.kv_cache_k;
                ad.kv_cache_v       = kv.kv_cache_v;
                ad.kv_scales_k      = kv.kv_scales_k;
                ad.kv_scales_v      = kv.kv_scales_v;
                ad.kv_hot_bf16      = kv.kv_hot_bf16;
                ad.page_table       = kv.page_table;
                ad.out_gated        = scratch_attn_gated_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
                ad.scratch_split_kv = scratch_split_kv_.slice(split_off, split_bytes);
                ad.visit_idx        = ve.visit_idx;
                ad.pos0             = positions[b];
                ad.num_rows         = rcnt;
                ad.ring_capacity    = kSlidingWindow + kRingMargin;
                ad.page_tokens      = cfg_.kv_page_tokens;
                ad.kv_dtype         = slots[b]->kv_dtype;
                ad.is_full_visit    = ve.is_full;
                ad.open_verify      = false;
                ad.exact_rows       = (rcnt <= 8u);
                kernels_.encode_attn_decode_fused(stream_, ad);
            }
        }
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        pk_flush(3);

        // Step 3: Shared wo_ud across all packed rows
        {
            WoProjDispatch wo{};
            wo.attn_out   = scratch_attn_gated_;
            wo.w_o        = lw.wo_ud;
            wo.out_proj   = scratch_attn_proj_;
            wo.num_rows   = total_rows;
            wo.fuse_gate  = false;
            wo.exact_rows = false;
            kernels_.encode_wo_proj(stream_, wo);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        pk_flush(4);

        // Step 4: De-serialized MixRouteFused (v0.11.0 stream-aware + implicit loop msgs -> ZERO mr_fix!)
        if (use_v011_packed) {
            const BufferView attn_ring_tbl = batch_conv_attn_ptrs_.view(static_cast<uint64_t>(vi) * 256ULL, 256ULL);
            auto dispatch_attn_ring_write = [&]() {
                if (all_pos0_zero) return;
                BufferView rw_bufs[17];
                rw_bufs[0] = scratch_attn_proj_;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    rw_bufs[1u + b] = (b < num_streams)
                        ? resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx).conv_ring_attn
                        : batch_dummy_.view();
                }
                stream_.dispatch_threadgroups(pl_packed_sconv_ring_write_, kPackedConvRr, num_streams, 1u,
                                              288u, 1u, 1u, rw_bufs, 17u, &rwp, sizeof(rwp));
            };
            if (!ve.is_looped) {
                DsbV011PackedParamsHost mrp = pkp_base;
                mrp.bt         = total_rows;
                mrp.row_offset = 0u;
                mrp.N_blocks   = ve.num_blocks_entering;
                mrp.flags      = (ve.is_block_first ? 1u : 0u) | (all_pos0_zero ? 4u : 0u);
                {
                    const BufferView mrb[11] = {
                        scratch_attn_proj_, lw.attn_sconv, attn_ring_tbl,
                        blocks_buf_, partial_buf_, gw.mlp_queries[ve.layer_idx], lw.mlp_norm,
                        scratch_attn_conv_, scratch_mlp_in_, pk_dest_u, pk_inv_wd,
                    };
                    stream_.dispatch_threadgroups(use_v012_pk_regblk ? pl_v012_pk_mix_route_part_ : pl_v011_pk_mix_route_part_,
                                                  total_rows, 1u, 1u,
                                                  192u, 1u, 1u, mrb, 11u, &mrp, sizeof(mrp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    dispatch_attn_ring_write();
                    const BufferView rtb[5] = {
                        scratch_mlp_in_, lw.router_w, lw.router_bias,
                        scratch_expert_ids_, scratch_expert_wts_,
                    };
                    stream_.dispatch_threadgroups(pl_v011_pk_route_nax_topk_, 1u, (total_rows + 15u) / 16u, 1u,
                                                  128u, 1u, 1u, rtb, 5u, &mrp, sizeof(mrp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }
            } else {
                const BufferView nw1[1] = {lw.mlp_norm};
                const BufferView ox1[1] = {scratch_mlp_in_};
                for (uint32_t r0 = 0u; r0 < total_rows; r0 += pk_bt_s1) {
                    const uint32_t bt = std::min<uint32_t>(pk_bt_s1, total_rows - r0);
                    DsbV011PackedParamsHost mrp = pkp_base;
                    mrp.bt         = bt;
                    mrp.row_offset = r0;
                    mrp.N_blocks   = ve.num_blocks_entering;
                    mrp.flags      = (ve.is_block_first ? 1u : 0u) | 2u | (all_pos0_zero ? 4u : 0u);
                    const BufferView mrb[11] = {
                        scratch_attn_proj_, lw.attn_sconv, attn_ring_tbl,
                        blocks_buf_, partial_buf_, gw.mlp_queries[ve.layer_idx], lw.mlp_norm,
                        scratch_attn_conv_, scratch_mlp_in_, pk_dest_u, pk_inv_wd,
                    };
                    stream_.dispatch_threadgroups(use_v012_pk_regblk ? pl_v012_pk_mix_route_part_ : pl_v011_pk_mix_route_part_,
                                                  bt, 1u, 1u,
                                                  192u, 1u, 1u, mrb, 11u, &mrp, sizeof(mrp));
                    if (r0 == 0u) encode_v011_pk_ctrl_down_dq(1u, &pk_ctrl_down(core_off, lw, 3u));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    if (r0 + bt >= total_rows) dispatch_attn_ring_write();
                    encode_v011_pk_loop_tail(r0, bt, 1u, 1u, core_off * 4u + 3u,
                                             &pk_ctrl_down(core_off, lw, 3u),
                                             &pk_ctrl_gain(core_off, lw, 3u),
                                             &pk_ctrl_forget(core_off, lw, 3u),
                                             nw1, ox1, /*route_after=*/true, lw.router_w, lw.router_bias);
                }
            }
            pk_flush(5);
        } else if (use_v010_packed) {
            const BufferView msg_mlp = ve.is_looped
                ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * batch_f32_bytes,
                                       batch_f32_bytes)
                : BufferView{};
            MixRouteFusedDispatch mr{};
            mr.attn_proj      = scratch_attn_proj_;
            mr.attn_sconv_w   = lw.attn_sconv;
            mr.attn_conv_ring = packed_dummy_conv_ring_.view();
            mr.blocks         = blocks_buf_;
            mr.partial        = partial_buf_;
            mr.mlp_query      = gw.mlp_queries[ve.layer_idx];
            mr.msg_mlp        = msg_mlp;
            if (ve.is_looped) {
                mr.ctrl_down   = lw.ctrl[3].down;
                mr.ctrl_gain   = lw.ctrl[3].gain;
                mr.ctrl_forget = lw.ctrl[3].forget;
            }
            mr.mlp_norm_w     = lw.mlp_norm;
            mr.router_w       = lw.router_w;
            mr.router_bias    = lw.router_bias;
            mr.out_attn_conv  = scratch_attn_conv_;
            mr.out_mlp_in     = scratch_mlp_in_;
            mr.out_expert_ids = scratch_expert_ids_;
            mr.out_expert_wts = scratch_expert_wts_;
            mr.num_blocks     = ve.num_blocks_entering;
            mr.num_rows       = total_rows;
            mr.pos0           = 0u;
            mr.is_block_first = ve.is_block_first;
            mr.looped_pass    = ve.is_looped;
            mr.exact_rows     = false;
            kernels_.encode_mix_route_fused(stream_, mr);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            pk_flush(5);

            BufferView rw_bufs[17];
            rw_bufs[0] = scratch_attn_proj_;
            for (uint32_t b = 0u; b < 16u; ++b) {
                rw_bufs[1u + b] = (b < num_streams)
                    ? resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx).conv_ring_attn
                    : batch_dummy_.view();
            }

            if (fp_base.M_fix > 0u) {
                DsbPackedFixParamsHost fp = fp_base;
                fp.N_blocks = ve.num_blocks_entering;
                fp.flags    = (ve.is_block_first ? 1u : 0u) | (ve.is_looped ? 2u : 0u);
                BufferView fbufs[29];
                fbufs[0]  = scratch_attn_proj_;
                fbufs[1]  = lw.attn_sconv;
                fbufs[2]  = blocks_buf_;
                fbufs[3]  = partial_buf_;
                fbufs[4]  = gw.mlp_queries[ve.layer_idx];
                fbufs[5]  = lw.mlp_norm;
                fbufs[6]  = pk_safe(msg_mlp);
                fbufs[7]  = scratch_attn_conv_;
                fbufs[8]  = scratch_mlp_in_;
                fbufs[9]  = ve.is_looped ? batch_dest_buf_.view() : batch_dummy_.view();
                fbufs[10] = ve.is_looped ? batch_pair_buf_.view() : batch_dummy_.view();
                fbufs[11] = ve.is_looped ? packed_fix_msg_.view() : batch_dummy_.view();
                fbufs[12] = ve.is_looped ? batch_dummy_.view()    : packed_fix_x0_.view();
                for (uint32_t b = 0u; b < 16u; ++b) fbufs[13u + b] = rw_bufs[1u + b];
                stream_.dispatch_threadgroups(pl_packed_fix_mix_route_, fp.M_fix, 1u, 1u,
                                              192u, 1u, 1u, fbufs, 29u, &fp, sizeof(fp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                // Safe to update real conv rings now (fix_mix_route already read them); runs concurrently with NAX router / loop fix!
                stream_.dispatch_threadgroups(pl_packed_sconv_ring_write_, kPackedConvRr, num_streams, 1u,
                                              288u, 1u, 1u, rw_bufs, 17u, &rwp, sizeof(rwp));

                if (!ve.is_looped) {
                    const BufferView rtbufs[5] = {
                        packed_fix_x0_.view(), lw.router_w, lw.router_bias,
                        scratch_expert_ids_, scratch_expert_wts_,
                    };
                    stream_.dispatch_threadgroups(pl_packed_fix_route_nax_topk_,
                                                  1u, (fp.M_fix + 15u) / 16u, 1u,
                                                  128u, 1u, 1u, rtbufs, 5u, &fp, sizeof(fp));
                } else {
                    const BufferView ox1[1] = { packed_fix_x0_.view() };
                    const BufferView nw1[1] = { lw.mlp_norm };
                    encode_packed_fix_loop_and_opt_route(
                        fp.M_fix, 1u, 1u,
                        &lw.ctrl[3].down, &lw.ctrl[3].gain, &lw.ctrl[3].forget,
                        nw1, ox1, /*route_after=*/true, lw.router_w, lw.router_bias);
                    DsbPackedFixParamsHost sp = fp;
                    sp.flags = 2u; // scatter x0 + ids/wts
                    const BufferView sbufs[10] = {
                        packed_fix_x0_.view(), batch_dummy_.view(), batch_dummy_.view(),
                        scratch_mlp_in_, batch_dummy_.view(), batch_dummy_.view(),
                        packed_fix_ids_.view(), packed_fix_wts_.view(),
                        scratch_expert_ids_, scratch_expert_wts_,
                    };
                    stream_.dispatch_threadgroups(pl_packed_scatter_rows_, fp.M_fix, 1u, 1u,
                                                  288u, 1u, 1u, sbufs, 10u, &sp, sizeof(sp));
                }
            } else {
                stream_.dispatch_threadgroups(pl_packed_sconv_ring_write_, kPackedConvRr, num_streams, 1u,
                                              288u, 1u, 1u, rw_bufs, 17u, &rwp, sizeof(rwp));
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            pk_flush(6);
        } else {
            for (uint32_t b = 0u; b < num_streams; ++b) {
                const uint32_t roff = row_offsets[b];
                const uint32_t rcnt = chunk_lens[b];
                const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx);
                const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                const BufferView b_msg_mlp = ve.is_looped
                    ? pass_msgs_buf_.slice(roff * seq_msgs_bytes + (static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * rcnt * D * sizeof(float),
                                           rcnt * D * sizeof(float))
                    : BufferView{};
                MixRouteFusedDispatch mr{};
                mr.attn_proj      = scratch_attn_proj_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.attn_sconv_w   = lw.attn_sconv;
                mr.attn_conv_ring = kv.conv_ring_attn;
                mr.blocks         = b_blocks;
                mr.partial        = partial_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.mlp_query      = gw.mlp_queries[ve.layer_idx];
                mr.msg_mlp        = b_msg_mlp;
                if (ve.is_looped) {
                    mr.ctrl_down   = lw.ctrl[3].down;
                    mr.ctrl_gain   = lw.ctrl[3].gain;
                    mr.ctrl_forget = lw.ctrl[3].forget;
                }
                mr.mlp_norm_w     = lw.mlp_norm;
                mr.router_w       = lw.router_w;
                mr.router_bias    = lw.router_bias;
                mr.out_attn_conv  = scratch_attn_conv_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.out_mlp_in     = scratch_mlp_in_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.out_expert_ids = scratch_expert_ids_.slice(roff * kTopKExperts * sizeof(int32_t), rcnt * kTopKExperts * sizeof(int32_t));
                mr.out_expert_wts = scratch_expert_wts_.slice(roff * kTopKExperts * sizeof(float), rcnt * kTopKExperts * sizeof(float));
                mr.num_blocks     = ve.num_blocks_entering;
                mr.num_rows       = rcnt;
                mr.pos0           = positions[b];
                mr.is_block_first = ve.is_block_first;
                mr.looped_pass    = ve.is_looped;
                mr.exact_rows     = (rcnt <= 8u);
                kernels_.encode_mix_route_fused(stream_, mr);
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            pk_flush(5);
        }

        // Step 5: Shared NAX Direct-DMA MoE across all packed rows (halves 48x128 weight DRAM reads!)
        {
            MoeExpertDispatch moe{};
            moe.mlp_in         = scratch_mlp_in_;
            moe.expert_ids     = scratch_expert_ids_;
            moe.expert_wts     = scratch_expert_wts_;
            moe.w13            = lw.w13;
            moe.w2             = lw.w2;
            moe.scratch_union  = scratch_union_table_;
            moe.scratch_mid    = scratch_moe_mid_;
            moe.scratch_half_x = scratch_half_x_;
            moe.out_moe        = scratch_moe_out_;
            moe.num_rows       = total_rows;
            moe.exact_rows     = false;
            kernels_.encode_moe(stream_, moe);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        pk_flush(7);

        // Step 6: De-serialized ConvNextMixFused (v0.11.0 stream-aware + implicit loop msgs -> ZERO save_rows / cm_fix!)
        const bool is_final = (vi + 1u == num_visits);
        const bool next_is_restart = !is_final && mcfg.visits[vi + 1u].is_loop_restart;
        if (use_v011_packed) {
            const BufferView mlp_ring_tbl = batch_conv_mlp_ptrs_.view(static_cast<uint64_t>(vi) * 256ULL, 256ULL);
            auto dispatch_mlp_ring_write = [&]() {
                if (all_pos0_zero) return;
                BufferView rw_bufs[17];
                rw_bufs[0] = scratch_moe_out_;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    rw_bufs[1u + b] = (b < num_streams)
                        ? resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx).conv_ring_mlp
                        : batch_dummy_.view();
                }
                stream_.dispatch_threadgroups(pl_packed_sconv_ring_write_, kPackedConvRr, num_streams, 1u,
                                              288u, 1u, 1u, rw_bufs, 17u, &rwp, sizeof(rwp));
            };
            const bool next_loop = !is_final && !next_is_restart && mcfg.visits[vi + 1u].is_looped;
            const uint32_t q_next = next_is_restart
                ? 0u
                : (is_final ? 1u : (weights_.layers()[mcfg.visits[vi + 1u].layer_idx].is_full_layer ? 3u : 1u));
            BufferView next_attn_q{}, nw3[3]{}, ox3[3]{};
            if (is_final) {
                next_attn_q = gw.output_query;
                nw3[0]      = gw.norm;
                ox3[0]      = h_final_buf_;
            } else if (!next_is_restart) {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                next_attn_q = gw.attn_queries[nve.layer_idx - 1u];
                nw3[0]      = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                nw3[1]      = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                nw3[2]      = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                ox3[0]      = scratch_x_q_;
                ox3[1]      = scratch_x_k_;
                ox3[2]      = scratch_x_v_;
            }
            if (!next_loop) {
                DsbV011PackedParamsHost cmp = pkp_base;
                cmp.bt         = total_rows;
                cmp.row_offset = 0u;
                cmp.N_blocks   = ve.num_blocks_entering;
                cmp.Q          = q_next;
                cmp.flags      = (ve.is_block_first ? 1u : 0u) | (all_pos0_zero ? 4u : 0u);
                const BufferView cmb[15] = {
                    scratch_moe_out_, lw.mlp_sconv, mlp_ring_tbl, scratch_attn_conv_,
                    blocks_buf_, partial_buf_, pk_safe(next_attn_q),
                    pk_safe(nw3[0]), pk_safe(nw3[1]), pk_safe(nw3[2]),
                    pk_safe(ox3[0]), pk_safe(ox3[1]), pk_safe(ox3[2]),
                    pk_dest_u, pk_inv_wd,
                };
                stream_.dispatch_threadgroups(use_v012_pk_regblk ? pl_v012_pk_conv_next_mix_ : pl_v011_pk_conv_next_mix_,
                                              total_rows, 1u, 1u,
                                              192u, 1u, 1u, cmb, 15u, &cmp, sizeof(cmp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                if (!all_pos0_zero) {
                    dispatch_mlp_ring_write();
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }
            } else {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                const QuantWeightView c_dn[3] = {pk_ctrl_down(nc, nlw, 0u), pk_ctrl_down(nc, nlw, 1u), pk_ctrl_down(nc, nlw, 2u)};
                const QuantWeightView c_gn[3] = {pk_ctrl_gain(nc, nlw, 0u), pk_ctrl_gain(nc, nlw, 1u), pk_ctrl_gain(nc, nlw, 2u)};
                const QuantWeightView c_fg[3] = {pk_ctrl_forget(nc, nlw, 0u), pk_ctrl_forget(nc, nlw, 1u), pk_ctrl_forget(nc, nlw, 2u)};
                for (uint32_t r0 = 0u; r0 < total_rows; r0 += pk_bt_s3) {
                    const uint32_t bt = std::min<uint32_t>(pk_bt_s3, total_rows - r0);
                    DsbV011PackedParamsHost cmp = pkp_base;
                    cmp.bt         = bt;
                    cmp.row_offset = r0;
                    cmp.N_blocks   = ve.num_blocks_entering;
                    cmp.Q          = q_next;
                    cmp.flags      = (ve.is_block_first ? 1u : 0u) | 2u | (all_pos0_zero ? 4u : 0u);
                    const BufferView cmb[15] = {
                        scratch_moe_out_, lw.mlp_sconv, mlp_ring_tbl, scratch_attn_conv_,
                        blocks_buf_, partial_buf_, pk_safe(next_attn_q),
                        pk_safe(nw3[0]), pk_safe(nw3[1]), pk_safe(nw3[2]),
                        pk_safe(ox3[0]), pk_safe(ox3[1]), pk_safe(ox3[2]),
                        pk_dest_u, pk_inv_wd,
                    };
                    stream_.dispatch_threadgroups(use_v012_pk_regblk ? pl_v012_pk_conv_next_mix_ : pl_v011_pk_conv_next_mix_,
                                                  bt, 1u, 1u,
                                                  192u, 1u, 1u, cmb, 15u, &cmp, sizeof(cmp));
                    if (r0 == 0u) encode_v011_pk_ctrl_down_dq(3u, c_dn);
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    if (r0 + bt >= total_rows) dispatch_mlp_ring_write();
                    encode_v011_pk_loop_tail(r0, bt, 3u, q_next, nc * 4u,
                                             c_dn, c_gn, c_fg, nw3, ox3,
                                             /*route_after=*/false, BufferView{}, BufferView{});
                }
            }
            pk_flush(8);
        } else if (use_v010_packed) {
            if (fp_base.M_fix > 0u && !ve.is_block_first) {
                const BufferView sv_bufs[2] = { partial_buf_, packed_saved_partial_.view() };
                stream_.dispatch_threadgroups(pl_packed_save_rows_, fp_base.M_fix, 1u, 1u,
                                              288u, 1u, 1u, sv_bufs, 2u, &fp_base, sizeof(fp_base));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            ConvNextMixFusedDispatch cm{};
            cm.moe_out        = scratch_moe_out_;
            cm.mlp_sconv_w    = lw.mlp_sconv;
            cm.mlp_conv_ring  = packed_dummy_conv_ring_.view();
            cm.attn_out       = scratch_attn_conv_;
            cm.blocks         = blocks_buf_;
            cm.partial        = partial_buf_;
            cm.num_blocks     = ve.num_blocks_entering;
            cm.num_rows       = total_rows;
            cm.pos0           = 0u;
            cm.is_block_first = ve.is_block_first;
            cm.is_final_visit = is_final;
            cm.exact_rows     = false;
            if (is_final) {
                cm.next_attn_q    = gw.output_query;
                cm.next_norm_w[0] = gw.norm;
                cm.out_x_q        = h_final_buf_;
            } else if (!next_is_restart) {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                cm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                cm.next_is_full   = nlw.is_full_layer;
                cm.next_is_looped = nve.is_looped;
                if (nve.is_looped) {
                    const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                    cm.next_msgs_qkv = pass_msgs_buf_.slice(
                        static_cast<uint64_t>(nc) * 4ULL * batch_f32_bytes, 3ULL * batch_f32_bytes);
                    for (int c = 0; c < 3; ++c) {
                        cm.ctrl_down[c]   = nlw.ctrl[c].down;
                        cm.ctrl_gain[c]   = nlw.ctrl[c].gain;
                        cm.ctrl_forget[c] = nlw.ctrl[c].forget;
                    }
                }
                cm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                cm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                cm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                cm.out_x_q        = scratch_x_q_;
                cm.out_x_k        = scratch_x_k_;
                cm.out_x_v        = scratch_x_v_;
            }
            kernels_.encode_conv_next_mix_fused(stream_, cm);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            pk_flush(8);

            BufferView rw_bufs[17];
            rw_bufs[0] = scratch_moe_out_;
            for (uint32_t b = 0u; b < 16u; ++b) {
                rw_bufs[1u + b] = (b < num_streams)
                    ? resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx).conv_ring_mlp
                    : batch_dummy_.view();
            }

            if (fp_base.M_fix > 0u) {
                const bool next_loop = !is_final && !next_is_restart && cm.next_is_looped;
                const uint32_t q_next = next_is_restart ? 0u : (is_final ? 1u : (cm.next_is_full ? 3u : 1u));
                DsbPackedFixParamsHost fp = fp_base;
                fp.N_blocks = ve.num_blocks_entering;
                fp.flags    = (ve.is_block_first ? 1u : 0u) | (next_loop ? 2u : 0u);
                fp.Q        = q_next;
                fp.next_nb  = ve.num_blocks_entering + (ve.is_block_first ? 1u : 0u);
                BufferView fbufs[29];
                fbufs[0]  = scratch_moe_out_;
                fbufs[1]  = lw.mlp_sconv;
                fbufs[2]  = scratch_attn_conv_;
                fbufs[3]  = blocks_buf_;
                fbufs[4]  = partial_buf_;
                fbufs[5]  = packed_saved_partial_.view();
                fbufs[6]  = pk_safe(cm.next_attn_q);
                fbufs[7]  = next_loop ? pk_safe(cm.next_msgs_qkv) : pk_safe(cm.next_norm_w[0]);
                fbufs[8]  = next_loop ? batch_dest_buf_.view()    : pk_safe(cm.next_norm_w[1]);
                fbufs[9]  = next_loop ? batch_pair_buf_.view()    : pk_safe(cm.next_norm_w[2]);
                fbufs[10] = next_loop ? packed_fix_msg_.view()    : pk_safe(cm.out_x_q);
                fbufs[11] = pk_safe(cm.out_x_k);
                fbufs[12] = pk_safe(cm.out_x_v);
                for (uint32_t b = 0u; b < 16u; ++b) fbufs[13u + b] = rw_bufs[1u + b];
                stream_.dispatch_threadgroups(pl_packed_fix_conv_next_mix_, fp.M_fix, 1u, 1u,
                                              192u, 1u, 1u, fbufs, 29u, &fp, sizeof(fp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                stream_.dispatch_threadgroups(pl_packed_sconv_ring_write_, kPackedConvRr, num_streams, 1u,
                                              288u, 1u, 1u, rw_bufs, 17u, &rwp, sizeof(rwp));

                if (next_loop) {
                    const BufferView ox3[3] = {
                        packed_fix_x0_.view(), packed_fix_x1_.view(), packed_fix_x2_.view(),
                    };
                    encode_packed_fix_loop_and_opt_route(
                        fp.M_fix, 3u, q_next,
                        cm.ctrl_down, cm.ctrl_gain, cm.ctrl_forget,
                        cm.next_norm_w, ox3, /*route_after=*/false, BufferView{}, BufferView{});
                    DsbPackedFixParamsHost sp = fp;
                    sp.flags = 1u; // scatter x0, x1, x2
                    const BufferView sbufs[10] = {
                        packed_fix_x0_.view(), packed_fix_x1_.view(), packed_fix_x2_.view(),
                        scratch_x_q_, scratch_x_k_, scratch_x_v_,
                        batch_dummy_.view(), batch_dummy_.view(),
                        batch_dummy_.view(), batch_dummy_.view(),
                    };
                    stream_.dispatch_threadgroups(pl_packed_scatter_rows_, fp.M_fix, 1u, 1u,
                                                  288u, 1u, 1u, sbufs, 10u, &sp, sizeof(sp));
                }
            } else {
                stream_.dispatch_threadgroups(pl_packed_sconv_ring_write_, kPackedConvRr, num_streams, 1u,
                                              288u, 1u, 1u, rw_bufs, 17u, &rwp, sizeof(rwp));
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            pk_flush(9);
        } else {
            for (uint32_t b = 0u; b < num_streams; ++b) {
                const uint32_t roff = row_offsets[b];
                const uint32_t rcnt = chunk_lens[b];
                const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx);
                const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                ConvNextMixFusedDispatch cm{};
                cm.moe_out        = scratch_moe_out_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                cm.mlp_sconv_w    = lw.mlp_sconv;
                cm.mlp_conv_ring  = kv.conv_ring_mlp;
                cm.attn_out       = scratch_attn_conv_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                cm.blocks         = b_blocks;
                cm.partial        = partial_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                cm.num_blocks     = ve.num_blocks_entering;
                cm.num_rows       = rcnt;
                cm.pos0           = positions[b];
                cm.is_block_first = ve.is_block_first;
                cm.is_final_visit = is_final;
                cm.exact_rows     = (rcnt <= 8u);
                if (is_final) {
                    cm.next_attn_q    = gw.output_query;
                    cm.next_norm_w[0] = gw.norm;
                    cm.out_x_q        = h_final_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                } else if (!next_is_restart) {
                    const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                    const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                    cm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                    cm.next_is_full   = nlw.is_full_layer;
                    cm.next_is_looped = nve.is_looped;
                    if (nve.is_looped) {
                        const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                        cm.next_msgs_qkv = pass_msgs_buf_.slice(
                            roff * seq_msgs_bytes + static_cast<uint64_t>(nc) * 4ULL * rcnt * D * sizeof(float),
                            3ULL * rcnt * D * sizeof(float));
                        for (int c = 0; c < 3; ++c) {
                            cm.ctrl_down[c]   = nlw.ctrl[c].down;
                            cm.ctrl_gain[c]   = nlw.ctrl[c].gain;
                            cm.ctrl_forget[c] = nlw.ctrl[c].forget;
                        }
                    }
                    cm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                    cm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                    cm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                    cm.out_x_q        = scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    cm.out_x_k        = scratch_x_k_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    cm.out_x_v        = scratch_x_v_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                }
                kernels_.encode_conv_next_mix_fused(stream_, cm);
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            pk_flush(8);
        }

        if (is_final && any_export_dspark) {
            stream_.stage_barrier(StageBarrier::DispatchToBlit);
            stream_.copy_buffer(h_final_buf_, tap_bufs_[3], batch_bf16_bytes);
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            if (out_trace) {
                ++out_trace->dspark_taps_exported;
                out_trace->tap_visit_ids[3] = num_visits;
            }
        }
    }
    if (prof_pk) {
        double tot = 0.0;
        uint32_t td = 0u;
        for (int i = 0; i < 10; ++i) { tot += pk_us[i]; td += pk_disp[i]; }
        std::fprintf(stderr,
                     "[DYNAMO_PACKED_PROF v014=%d v013=%d v012=%d v011=%d v010=%d B=%u T=%u M_fix=%u] embed=%.2f(%u) rst=%.2f(%u) inproj=%.2f(%u) attn=%.2f(%u) wo=%.2f(%u) mr=%.2f(%u) mr_fix=%.2f(%u) moe=%.2f(%u) cm=%.2f(%u) cm_fix=%.2f(%u) | TOT=%.2fms(%ud)\n",
                     use_v014_packed ? 1 : 0, use_v013_packed ? 1 : 0, use_v012_packed ? 1 : 0, use_v011_packed ? 1 : 0, use_v010_packed ? 1 : 0, num_streams, total_rows, fp_base.M_fix,
                     pk_us[0]*1e-3, pk_disp[0], pk_us[1]*1e-3, pk_disp[1], pk_us[2]*1e-3, pk_disp[2],
                     pk_us[3]*1e-3, pk_disp[3], pk_us[4]*1e-3, pk_disp[4], pk_us[5]*1e-3, pk_disp[5],
                     pk_us[6]*1e-3, pk_disp[6], pk_us[7]*1e-3, pk_disp[7], pk_us[8]*1e-3, pk_disp[8],
                     pk_us[9]*1e-3, pk_disp[9], tot*1e-3, td);
    }

    const char* no_v012_pf_env = std::getenv("DYNAMO_NO_V012_PREFILL_OPT");
    const bool  v012_pf_on     = !(no_v012_pf_env != nullptr && no_v012_pf_env[0] != '\0' && std::strcmp(no_v012_pf_env, "0") != 0);
    bool all_dspark_last = v012_pf_on && use_dflash_ && any_export_dspark;
    std::vector<PendingTapEntry> defer_pk_taps;
    if (all_dspark_last) {
        for (uint32_t b = 0u; b < num_streams; ++b) {
            if (export_dspark_flags && export_dspark_flags[b] && !is_last[b]) {
                all_dspark_last = false;
                break;
            }
        }
    }
    const char* no_v015_pk_ing_env = std::getenv("DYNAMO_NO_V015_BATCH_INGEST");
    const bool  v015_pk_batch_ing  = !(no_v015_pk_ing_env != nullptr && no_v015_pk_ing_env[0] != '\0' &&
                                       std::strcmp(no_v015_pk_ing_env, "0") != 0) &&
                                     use_dflash_ && comp_kernels_ != nullptr &&
                                     comp_kernels_->dflash().has_large_batch_ingest();
    DFlashBatchedIngestDispatch imm_bdi{};
    for (int i = 0; i < 4; ++i) imm_bdi.tap_bufs[i] = tap_bufs_[i];
    uint32_t imm_total = 0u;
    for (uint32_t b = 0u; b < num_streams; ++b) {
        if (export_dspark_flags && export_dspark_flags[b] && has_drafter() &&
            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade)) {
            const uint32_t win_start = (use_dflash_ && total_lens[b] > 2048u) ? (total_lens[b] - 2048u) : 0u;
            if (!use_dflash_ || (positions[b] + chunk_lens[b] > win_start)) {
                const uint32_t ing_pos = (use_dflash_ && positions[b] < win_start) ? win_start : positions[b];
                const uint32_t ing_off = ing_pos - positions[b];
                const uint32_t ing_len = (positions[b] + chunk_lens[b]) - ing_pos;
                if (all_dspark_last) {
                    defer_pk_taps.push_back({slots[b], ing_pos, ing_len, row_offsets[b] + ing_off});
                } else if (v015_pk_batch_ing && imm_bdi.num_streams < 16u &&
                           (imm_total + ing_len) <= DFlash2Drafter::kMaxLargeIngestRows) {
                    const uint32_t idx = imm_bdi.num_streams++;
                    imm_bdi.slot_idxs[idx]   = slots[b]->seq_id;
                    imm_bdi.pos0[idx]        = ing_pos;
                    imm_bdi.num_commit[idx]  = ing_len;
                    imm_bdi.tap_row_off[idx] = row_offsets[b] + ing_off;
                    imm_total               += ing_len;
                } else {
                    if (imm_bdi.num_streams > 0u) {
                        comp_kernels_->dflash().encode_ingest_batch(stream_, imm_bdi);
                        imm_bdi.num_streams = 0u;
                        imm_total           = 0u;
                    }
                    encode_commit_dspark_taps(*slots[b], ing_pos, ing_len, row_offsets[b] + ing_off);
                }
            }
        }
    }
    if (imm_bdi.num_streams > 0u) {
        comp_kernels_->dflash().encode_ingest_batch(stream_, imm_bdi);
    }

    std::array<uint32_t, 16> fin_bs{};
    uint32_t n_fin = 0u;
    for (uint32_t b = 0u; b < num_streams; ++b) {
        if (is_last[b]) fin_bs[n_fin++] = b;
    }

    bool used_single_hs = false;
    bool used_batched_greedy = false;
    BufferView batched_sampled_view{};
    std::array<uint32_t, 16> fb_cursors{};

    if (n_fin == 1u) {
        const uint32_t b = fin_bs[0];
        const uint32_t last_row = row_offsets[b] + chunk_lens[b] - 1u;
        const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
        const BufferView h_last = h_final_buf_.slice(static_cast<uint64_t>(last_row) * D * 2ULL, static_cast<uint64_t>(D) * 2ULL);
        used_single_hs = can_use_head_screen(*samplings[b], BufferView{}, gen_b);
        fb_cursors[0] = feedback_cursor_;
        encode_head_and_sample(h_last, 1u, total_lens[b] - 1u, *samplings[b], BufferView{},
                               gen_b, /*is_verify_step=*/false, BufferView{}, BufferView{}, out_trace);
        if (!used_single_hs) ++feedback_cursor_;
    } else if (n_fin >= 2u) {
        auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_);
        bool all_fin_greedy = (comp != nullptr) && (n_fin <= comp->sampler().max_verify_rows());
        uint32_t row_ignore_eos_mask = 0u;
        for (uint32_t k = 0u; k < n_fin && all_fin_greedy; ++k) {
            const uint32_t b = fin_bs[k];
            const SamplingParams& sp = *samplings[b];
            const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
            if (sp.temperature > 0.0f || !sp.logit_bias.empty()) {
                all_fin_greedy = false;
                break;
            }
            if (sp.ignore_eos || (gen_b < sp.min_tokens)) {
                row_ignore_eos_mask |= (1u << k);
            }
        }
        if (all_fin_greedy) {
            stream_.stage_barrier(StageBarrier::DispatchToBlit);
            for (uint32_t k = 0u; k < n_fin; ++k) {
                const uint32_t b = fin_bs[k];
                const uint32_t last_row = row_offsets[b] + chunk_lens[b] - 1u;
                stream_.copy_buffer(
                    h_final_buf_.slice(static_cast<uint64_t>(last_row) * D * 2ULL, static_cast<uint64_t>(D) * 2ULL),
                    scratch_mlp_in_.slice(static_cast<uint64_t>(k) * D * 2ULL, static_cast<uint64_t>(D) * 2ULL),
                    static_cast<uint64_t>(D) * 2ULL);
            }
            stream_.stage_barrier(StageBarrier::BlitToDispatch);

            LmHeadFullDispatch lm{};
            lm.hidden     = scratch_mlp_in_.slice(0u, static_cast<uint64_t>(n_fin) * D * 2ULL);
            lm.unembed    = gw.unembed;
            lm.out_logits = logits_buf_;
            lm.num_rows   = n_fin;
            lm.exact_rows = false;
            kernels_.encode_lm_head_full(stream_, lm);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            if (out_trace) ++out_trace->full_lm_head_calls;

            comp->sampler().encode_batched_greedy(
                stream_, logits_buf_, n_fin,
                mcfg.dims.final_logit_softcap, row_ignore_eos_mask,
                &batched_sampled_view);
            used_batched_greedy = true;
        } else {
            LmHeadFullDispatch lm{};
            lm.hidden     = scratch_mlp_in_.slice(0u, static_cast<uint64_t>(n_fin) * D * 2ULL);
            lm.unembed    = gw.unembed;
            lm.out_logits = logits_buf_;
            lm.num_rows   = n_fin;
            lm.exact_rows = false;
            stream_.stage_barrier(StageBarrier::DispatchToBlit);
            for (uint32_t k = 0u; k < n_fin; ++k) {
                const uint32_t b = fin_bs[k];
                const uint32_t last_row = row_offsets[b] + chunk_lens[b] - 1u;
                stream_.copy_buffer(
                    h_final_buf_.slice(static_cast<uint64_t>(last_row) * D * 2ULL, static_cast<uint64_t>(D) * 2ULL),
                    scratch_mlp_in_.slice(static_cast<uint64_t>(k) * D * 2ULL, static_cast<uint64_t>(D) * 2ULL),
                    static_cast<uint64_t>(D) * 2ULL);
            }
            stream_.stage_barrier(StageBarrier::BlitToDispatch);
            kernels_.encode_lm_head_full(stream_, lm);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            if (out_trace) ++out_trace->full_lm_head_calls;

            auto* comp_fb = dynamic_cast<CompositeKernelRegistry*>(&kernels_);
            const uint32_t V = mcfg.dims.vocab_size_real;
            const uint32_t bias_slots = std::max<uint32_t>(cfg_.max_num_seqs, 32u);
            for (uint32_t k = 0u; k < n_fin; ++k) {
                const uint32_t b = fin_bs[k];
                const SamplingParams& sp = *samplings[b];
                const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
                BufferView b_ids_view{};
                BufferView b_vals_view{};
                const uint32_t bias_cnt = upload_logit_bias_slot(
                    k, bias_slots, sp, bias_ids_buf_, bias_vals_buf_, &b_ids_view, &b_vals_view);
                fb_cursors[k] = feedback_cursor_++;
                SamplerDispatch sd{};
                sd.logits            = logits_buf_.slice(static_cast<uint64_t>(k) * V * sizeof(float),
                                                         static_cast<uint64_t>(V) * sizeof(float));
                sd.logit_bias_ids    = b_ids_view;
                sd.logit_bias_vals   = b_vals_view;
                sd.out_feedback_slot = feedback_ring_.slice(
                    static_cast<uint64_t>(fb_cursors[k] % 64u) * sizeof(TokenFeedbackSlot),
                    sizeof(TokenFeedbackSlot));
                sd.num_rows          = 1u;
                sd.bias_count        = bias_cnt;
                sd.pos0              = total_lens[b] - 1u;
                sd.temperature       = sp.temperature;
                sd.top_p             = sp.top_p;
                sd.top_k             = sp.top_k;
                sd.min_p             = sp.min_p;
                sd.softcap           = mcfg.dims.final_logit_softcap;
                sd.philox_seed       = sp.has_seed ? sp.seed : 0ULL;
                sd.ignore_eos        = sp.ignore_eos || (gen_b < sp.min_tokens);
                sd.is_verify_step    = false;
                if (comp_fb != nullptr) {
                    comp_fb->sampler().encode_sample_or_verify(stream_, sd);
                } else {
                    kernels_.encode_sample_or_verify(stream_, sd);
                }
                if (k + 1u < n_fin) {
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }
        }
    }

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;
    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    for (uint32_t b = 0u; b < num_streams; ++b) {
        slots[b]->seq_len = positions[b] + chunk_lens[b];
    }
    if (!defer_pk_taps.empty()) {
        pending_taps_ = std::move(defer_pk_taps);
    }

    for (uint32_t k = 0u; k < n_fin; ++k) {
        const uint32_t b = fin_bs[k];
        const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
        int32_t tok = 0;
        if (n_fin == 1u && used_single_hs) {
            if (head_screen_out_id_.host_ptr) {
                std::memcpy(&tok, head_screen_out_id_.host_ptr, sizeof(int32_t));
            }
        } else if (used_batched_greedy && batched_sampled_view.host_ptr != nullptr) {
            tok = static_cast<const int32_t*>(batched_sampled_view.host_ptr)[k];
        } else {
            const auto* fb = reinterpret_cast<const TokenFeedbackSlot*>(
                static_cast<const uint8_t*>(feedback_ring_.host_ptr) +
                static_cast<uint64_t>(fb_cursors[k] % 64u) * sizeof(TokenFeedbackSlot));
            if (fb) tok = fb->token_ids[0];
        }
        if (out_first_tokens) out_first_tokens[b] = tok;
        if (out_eos_flags) out_eos_flags[b] = is_stop_token(tok, *samplings[b], gen_b + 1u);
    }
    return Status::Ok();
}

Status InklingGraph::run_chunked_prefill(SequenceKVState& slot,
                                         const int32_t* all_tokens,
                                         uint32_t total_len,
                                         uint32_t start_pos,
                                         const SamplingParams& sampling,
                                         const BufferView& grammar_mask,
                                         uint32_t generated_so_far,
                                         int32_t* out_first_token,
                                         bool* out_eos,
                                         ForwardTraceStats* out_trace) {
    if (!all_tokens || total_len == 0 || start_pos >= total_len) {
        return Status::Err(ErrorCode::InvalidArgument, "Invalid chunked prefill bounds");
    }

    Status st = kv_mgr_.ensure_capacity(slot, total_len);
    if (!st.ok()) return st;

    const uint32_t chunk_cap = std::max<uint32_t>(1u, std::min(cfg_.prefill_chunk, max_chunk_rows_));
    const bool use_dspark = has_drafter() &&
                            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);

    uint32_t pos = start_pos;
    while (pos < total_len) {
        const uint32_t chunk = std::min(chunk_cap, total_len - pos);
        st = run_prefill_step(slot, all_tokens, total_len, pos, chunk,
                              sampling, grammar_mask, generated_so_far,
                              use_dspark, out_first_token, out_eos, out_trace);
        if (!st.ok()) return st;
        pos += chunk;
    }
    return Status::Ok();
}

Status InklingGraph::run_decode_step(SequenceKVState& slot,
                                     int32_t input_token,
                                     uint32_t pos,
                                     const SamplingParams& sampling,
                                     const BufferView& grammar_mask,
                                     uint32_t generated_so_far,
                                     int32_t* out_next_token,
                                     bool* out_eos,
                                     ForwardTraceStats* out_trace,
                                     bool capture_dspark_taps,
                                     std::function<void()> on_gpu_in_flight) {
    Status st = kv_mgr_.ensure_capacity(slot, pos + 1u);
    if (!st.ok()) return st;

    st = stream_.begin_frame();
    if (!st.ok()) return st;

    flush_pending_dspark_taps_in_frame(&slot);

    const bool use_dspark = capture_dspark_taps && has_drafter() &&
                            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);

    st = encode_forward_48_visits(slot, &input_token, 1u, pos,
                                  /*open_verify=*/false,
                                  /*export_dspark_taps=*/use_dspark,
                                  out_trace);
    if (!st.ok()) return st;

    if (use_dspark) {
        encode_commit_dspark_taps(slot, pos, 1u);
    }

    const bool used_head_screen = can_use_head_screen(sampling, grammar_mask, generated_so_far);
    encode_head_and_sample(h_final_buf_, 1u, pos, sampling, grammar_mask,
                           generated_so_far, /*is_verify_step=*/false,
                           BufferView{}, BufferView{}, out_trace);

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;
    if (on_gpu_in_flight) on_gpu_in_flight();
    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    {
        static const bool kProfStep = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
        static uint32_t s_step_n = 0;
        if (kProfStep) {
            ++s_step_n;
            if (s_step_n >= 3u && s_step_n <= 6u) {
                std::fprintf(stderr, "[DYNAMO_STEP_GPU decode step=%u head_screen=%d] last_gpu_ms=%.3f dispatches=%u\n",
                             s_step_n, head_screen_enabled_ ? 1 : 0,
                             stream_.last_gpu_duration_us() * 1e-3,
                             stream_.dispatches_in_current_frame());
            }
        }
    }

    slot.seq_len = pos + 1u;

    int32_t tok = 0;
    if (used_head_screen) {
        if (head_screen_out_id_.host_ptr) {
            std::memcpy(&tok, head_screen_out_id_.host_ptr, sizeof(int32_t));
        }
    } else {
        const auto* fb = reinterpret_cast<const TokenFeedbackSlot*>(
            static_cast<const uint8_t*>(feedback_ring_.host_ptr) +
            static_cast<uint64_t>(feedback_cursor_ % 64u) * sizeof(TokenFeedbackSlot));
        if (fb) tok = fb->token_ids[0];
        ++feedback_cursor_;
    }

    if (out_next_token) *out_next_token = tok;
    if (out_eos) *out_eos = is_stop_token(tok, sampling, generated_so_far + 1u);
    return Status::Ok();
}

Status InklingGraph::run_spec_verify_step(SequenceKVState& slot,
                                          int32_t anchor_token,
                                          uint32_t pos0,
                                          const int32_t* draft_ids,
                                          const float* draft_probs,
                                          uint32_t draft_k,
                                          const SamplingParams& sampling,
                                          const BufferView& grammar_mask,
                                          uint32_t generated_so_far,
                                          SpecStepOutcome* out_outcome,
                                          ForwardTraceStats* out_trace,
                                          bool defer_dspark_ingest,
                                          bool capture_dspark_taps,
                                          std::function<void()> on_gpu_in_flight,
                                          bool defer_pending_tap_flush) {
    if (!out_outcome) {
        return Status::Err(ErrorCode::InvalidArgument, "run_spec_verify_step: null out_outcome");
    }
    if (draft_k == 0 || !draft_ids) {
        int32_t tok = 0;
        bool eos = false;
        const auto t0 = std::chrono::steady_clock::now();
        Status st = run_decode_step(slot, anchor_token, pos0, sampling, grammar_mask,
                                    generated_so_far, &tok, &eos, out_trace,
                                    capture_dspark_taps, std::move(on_gpu_in_flight));
        const auto t1 = std::chrono::steady_clock::now();
        if (!st.ok()) return st;
        out_outcome->emitted_tokens = {tok};
        out_outcome->draft_proposed = 0;
        out_outcome->draft_accepted = 0;
        out_outcome->eos_hit        = eos;
        out_outcome->step_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return Status::Ok();
    }

    // Cap draft_k to 7 (DSpark) or 15 (DFlash2) matching TokenFeedbackSlot / ext verify scratch!
    const uint32_t max_verify_k = use_dflash_ ? 15u : kDsparkMaxDraft;
    const uint32_t k = std::min<uint32_t>(draft_k, max_verify_k);
    const uint32_t R = k + 1u;
    std::array<int32_t, 16> verify_tokens{};
    verify_tokens[0] = anchor_token;
    for (uint32_t i = 0; i < k; ++i) {
        verify_tokens[i + 1u] = draft_ids[i];
    }

    const auto t0 = std::chrono::steady_clock::now();

    Status st = kv_mgr_.ensure_capacity(slot, pos0 + R);
    if (!st.ok()) return st;

    // Open-Verify zero-rollback cursor: reserves [pos0 .. pos0+R) within kRingMargin=16
    // WITHOUT mutating committed cursors!
    const bool use_open = cfg_.spec.use_open_verify;
    if (use_open) {
        st = kv_mgr_.open_verify(slot, R);
        if (!st.ok()) return st;
    }

    if (draft_ids_buf_.host_ptr) {
        std::memcpy(draft_ids_buf_.host_ptr, draft_ids, k * sizeof(int32_t));
    }
    BufferView probs_view{};
    if (draft_probs != nullptr && sampling.temperature > 0.0f && draft_probs_buf_.host_ptr) {
        std::memcpy(draft_probs_buf_.host_ptr, draft_probs, k * sizeof(float));
        probs_view = draft_probs_buf_;
    }

    st = stream_.begin_frame();
    if (!st.ok()) return st;

    const bool use_dspark = capture_dspark_taps &&
                            has_drafter() &&
                            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);

    // v0.14.0/v0.17.0 fast-TTFT contiguous tap append: when prefill deferred its 2048-row DFlash2 tap ingest
    // into `pending_taps_[0]` and `tap_end + R <= tap_cap`, write this R-row verify's taps
    // directly after the prefill taps so DFlash2 ingest stays deferred past TTFT (zero copy, bit-exact!).
    bool append_to_pending_tap = false;
    uint32_t tap_dst_row_off = 0u;
    if (defer_pending_tap_flush && defer_dspark_ingest && use_dspark && use_dflash_ &&
        pending_taps_.size() == 1u && pending_taps_[0].slot == &slot &&
        (pending_taps_[0].pos0 + pending_taps_[0].num_commit == pos0)) {
        const char* no_v017_http_env = std::getenv("DYNAMO_NO_V017_HTTP_OPT");
        const bool  v017_http_on     = !(no_v017_http_env != nullptr && no_v017_http_env[0] != '\0' &&
                                         std::strcmp(no_v017_http_env, "0") != 0);
        const uint32_t tap_cap = v017_http_on ? (max_chunk_rows_ + 16u) : max_chunk_rows_;
        const uint32_t tap_end = pending_taps_[0].tap_row_offset + pending_taps_[0].num_commit;
        if (tap_end + R <= tap_cap) {
            append_to_pending_tap = true;
            tap_dst_row_off       = tap_end;
        }
    }
    if (!append_to_pending_tap) {
        flush_pending_dspark_taps_in_frame(&slot);
    }

    st = encode_forward_48_visits(slot, verify_tokens.data(), R, pos0,
                                  /*open_verify=*/use_open,
                                  /*export_dspark_taps=*/use_dspark,
                                  out_trace,
                                  /*force_exact_rows=*/true,
                                  /*tree_plan=*/nullptr,
                                  /*tap_dst_row_offset=*/tap_dst_row_off);
    if (!st.ok()) return st;

    static const bool kNoMultiRowHs = (std::getenv("DYNAMO_NO_MULTIROW_HS") != nullptr);
    const bool verify_used_hs = !kNoMultiRowHs && !is_nvfp4_kind(weights_.globals().unembed.quant_kind) &&
                                (R >= 2u && R <= 8u) &&
                                can_use_head_screen(sampling, grammar_mask, generated_so_far);
    encode_head_and_sample(h_final_buf_, R, pos0, sampling, grammar_mask,
                           generated_so_far, /*is_verify_step=*/true,
                           draft_ids_buf_, probs_view, out_trace);

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;
    if (on_gpu_in_flight) on_gpu_in_flight();
    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    {
        static const bool kProfStep = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
        static uint32_t s_step_n = 0;
        if (kProfStep) {
            ++s_step_n;
            if (s_step_n >= 3u && s_step_n <= 6u) {
                std::fprintf(stderr, "[DYNAMO_STEP_GPU verify R=%u step=%u] last_gpu_ms=%.3f dispatches=%u\n",
                             R, s_step_n,
                             stream_.last_gpu_duration_us() * 1e-3,
                             stream_.dispatches_in_current_frame());
            }
        }
    }

    uint32_t emitted = 1u;
    out_outcome->emitted_tokens.clear();
    bool eos_hit = false;
    if (verify_used_hs && head_screen_out_id_.host_ptr) {
        const auto* hs_toks = static_cast<const int32_t*>(head_screen_out_id_.host_ptr);
        out_outcome->emitted_tokens.reserve(R);
        for (uint32_t i = 0; i < R; ++i) {
            const int32_t tok = hs_toks[i];
            out_outcome->emitted_tokens.push_back(tok);
            emitted = i + 1u;
            if (is_stop_token(tok, sampling, generated_so_far + i + 1u)) {
                eos_hit = true;
                break;
            }
            if (i < k && tok != draft_ids[i]) {
                break;
            }
        }
    } else {
        const auto* fb = reinterpret_cast<const TokenFeedbackSlot*>(
            static_cast<const uint8_t*>(feedback_ring_.host_ptr) +
            static_cast<uint64_t>(feedback_cursor_ % 64u) * sizeof(TokenFeedbackSlot));
        ++feedback_cursor_;

        const int32_t* ext_toks = nullptr;
        if (R > 8u) {
            if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_)) {
                if (comp->sampler().has_verify_ext()) {
                    ext_toks = static_cast<const int32_t*>(comp->sampler().verify_ext_tokens().host_ptr);
                }
            }
        }

        emitted = (fb && fb->num_emitted >= 1u) ? std::min<uint32_t>(fb->num_emitted, R) : 1u;
        out_outcome->emitted_tokens.reserve(emitted);
        for (uint32_t i = 0; i < emitted; ++i) {
            const int32_t tok = ext_toks ? ext_toks[i] : (fb ? fb->token_ids[i] : 0);
            out_outcome->emitted_tokens.push_back(tok);
            if (is_stop_token(tok, sampling, generated_so_far + i + 1u)) {
                eos_hit = true;
                emitted = i + 1u;
                break;
            }
        }
    }

    const uint32_t accepted = (emitted > 0u) ? (emitted - 1u) : 0u;

    // Commit ONLY the `accepted + 1` surviving slots (0.00 ms rollback cost on 0 accepts!).
    if (use_open) {
        kv_mgr_.commit_open(slot, emitted);
    } else {
        kv_mgr_.truncate(slot, pos0 + emitted);
    }

    // Ingest ONLY the committed rows `0..accepted` into DSpark ctx_kv & f_rnn!
    // When `defer_dspark_ingest` is set, defer into the next CB (single-CB pipelining!).
    if (use_dspark && !eos_hit) {
        if (defer_dspark_ingest) {
            if (append_to_pending_tap && pending_taps_.size() == 1u && pending_taps_[0].slot == &slot) {
                uint32_t new_len = pending_taps_[0].num_commit + emitted;
                if (new_len > 2048u) {
                    const uint32_t drop = new_len - 2048u;
                    pending_taps_[0].pos0           += drop;
                    pending_taps_[0].tap_row_offset += drop;
                    new_len                          = 2048u;
                }
                pending_taps_[0].num_commit = new_len;
            } else {
                pending_taps_.clear();
                pending_taps_.push_back({&slot, pos0, emitted, 0u});
            }
        } else {
            st = stream_.begin_frame();
            if (!st.ok()) return st;
            encode_commit_dspark_taps(slot, pos0, emitted);
            uint64_t ev2 = 0;
            st = stream_.commit(&ev2);
            if (!st.ok()) return st;
            st = stream_.wait_event(ev2);
            if (!st.ok()) return st;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_outcome->draft_proposed = k;
    out_outcome->draft_accepted = accepted;
    out_outcome->eos_hit        = eos_hit;
    out_outcome->step_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Status::Ok();
}

Status InklingGraph::run_tree_verify_step(SequenceKVState& slot,
                                          const DFlashTreePlan& plan,
                                          uint32_t pos0,
                                          const SamplingParams& sampling,
                                          const BufferView& grammar_mask,
                                          uint32_t generated_so_far,
                                          SpecStepOutcome* out_outcome,
                                          ForwardTraceStats* out_trace,
                                          bool defer_dspark_ingest,
                                          bool capture_dspark_taps,
                                          std::function<void()> on_gpu_in_flight) {
    if (!out_outcome) {
        return Status::Err(ErrorCode::InvalidArgument, "run_tree_verify_step: null out_outcome");
    }
    const uint32_t R = std::clamp<uint32_t>(plan.R, 1u, 16u);
    if (R <= 1u) {
        int32_t tok = 0;
        bool eos = false;
        const auto t0 = std::chrono::steady_clock::now();
        Status st = run_decode_step(slot, plan.token_ids[0], pos0, sampling, grammar_mask,
                                    generated_so_far, &tok, &eos, out_trace,
                                    capture_dspark_taps, std::move(on_gpu_in_flight));
        const auto t1 = std::chrono::steady_clock::now();
        if (!st.ok()) return st;
        out_outcome->emitted_tokens = {tok};
        out_outcome->draft_proposed = 0u;
        out_outcome->draft_accepted = 0u;
        out_outcome->eos_hit        = eos;
        out_outcome->step_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return Status::Ok();
    }

    const auto t0 = std::chrono::steady_clock::now();
    Status st = kv_mgr_.ensure_capacity(slot, pos0 + R);
    if (!st.ok()) return st;

    const bool use_open = cfg_.spec.use_open_verify;
    if (use_open) {
        st = kv_mgr_.open_verify(slot, R);
        if (!st.ok()) return st;
    }

    st = stream_.begin_frame();
    if (!st.ok()) return st;

    flush_pending_dspark_taps_in_frame(&slot);

    const bool use_dspark = capture_dspark_taps &&
                            has_drafter() &&
                            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);

    st = encode_forward_48_visits(slot, plan.token_ids, R, pos0,
                                  /*open_verify=*/use_open,
                                  /*export_dspark_taps=*/use_dspark,
                                  out_trace,
                                  /*force_exact_rows=*/true,
                                  /*tree_plan=*/&plan);
    if (!st.ok()) return st;

    const GlobalWeights& gw = weights_.globals();
    static const bool kNoMultiRowHs = (std::getenv("DYNAMO_NO_MULTIROW_HS") != nullptr);
    static const uint32_t kHsTreeMax = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_HS_TREE_MAX")) {
            return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 0u, 16u);
        }
        return 16u;
    }();
    const bool verify_used_hs = !kNoMultiRowHs && !is_nvfp4_kind(gw.unembed.quant_kind) &&
                                (R >= 2u && R <= kHsTreeMax) &&
                                can_use_head_screen(sampling, grammar_mask, generated_so_far);

    auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_);
    if (verify_used_hs) {
        const uint64_t row_bytes   = static_cast<uint64_t>(weights_.config().dims.hidden_size) * 2ULL;
        const uint64_t tot_h_bytes = static_cast<uint64_t>(R) * row_bytes;
        HeadScreenDispatch hs{};
        hs.hidden         = h_final_buf_.slice(0u, tot_h_bytes);
        hs.screen_fp8     = gw.screen_fp8;
        hs.screen_scale   = gw.screen_scale;
        hs.screen_err_l2  = gw.screen_err_l2;
        hs.unembed_exact  = gw.unembed;
        hs.scratch_cands  = head_screen_cands_;
        hs.out_token_id   = head_screen_out_id_.slice(0u, static_cast<uint64_t>(R) * sizeof(int32_t));
        hs.out_max_logit  = head_screen_out_max_.slice(0u, static_cast<uint64_t>(R) * sizeof(float));
        hs.max_candidates = 64u;
        kernels_.encode_head_screen_greedy(stream_, hs);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        if (out_trace) ++out_trace->head_screen_calls;
    } else {
        if (!comp || !comp->sampler().has_verify_tree()) {
            return Status::Err(ErrorCode::Unsupported, "run_tree_verify_step: tree sampler pipeline unavailable");
        }
        LmHeadFullDispatch lm{};
        lm.hidden     = h_final_buf_;
        lm.unembed    = gw.unembed;
        lm.out_logits = logits_buf_;
        lm.num_rows   = R;
        lm.exact_rows = (R <= 16u);
        kernels_.encode_lm_head_full(stream_, lm);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        if (out_trace) ++out_trace->full_lm_head_calls;

        BufferView bias_ids_view{};
        BufferView bias_vals_view{};
        const uint32_t bias_cnt = upload_logit_bias_slot(
            0u, std::max<uint32_t>(cfg_.max_num_seqs, 32u), sampling,
            bias_ids_buf_, bias_vals_buf_, &bias_ids_view, &bias_vals_view);

        uint32_t row_eos_mask = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (sampling.ignore_eos || (generated_so_far + plan.depth[r]) < sampling.min_tokens) {
                row_eos_mask |= (1u << r);
            }
        }

        SamplerDispatch sd{};
        sd.logits          = logits_buf_;
        sd.logit_bias_ids  = bias_ids_view;
        sd.logit_bias_vals = bias_vals_view;
        sd.grammar_mask    = grammar_mask;
        sd.num_rows        = R;
        sd.bias_count      = bias_cnt;
        sd.pos0            = pos0;
        sd.temperature     = sampling.temperature;
        sd.top_p           = sampling.top_p;
        sd.top_k           = sampling.top_k;
        sd.min_p           = sampling.min_p;
        sd.softcap         = weights_.config().dims.final_logit_softcap;
        sd.philox_seed     = sampling.has_seed ? sampling.seed : 0ULL;
        sd.ignore_eos      = sampling.ignore_eos;
        sd.is_verify_step  = true;

        TreeVerifyMeta meta{};
        for (uint32_t r = 0u; r < R; ++r) {
            meta.token_ids[r]   = plan.token_ids[r];
            meta.depth[r]       = plan.depth[r];
            meta.node_probs[r]  = plan.node_probs[r];
            meta.child_count[r] = plan.child_count[r];
        }
        std::memcpy(meta.children, plan.children, sizeof(meta.children));

        const BufferView cids_v = (sampling.temperature > 0.0f && use_dflash_)
                                    ? comp->dflash().tree_cand_ids_view() : BufferView{};
        const BufferView cprb_v = (sampling.temperature > 0.0f && use_dflash_)
                                    ? comp->dflash().tree_cand_probs_view() : BufferView{};
        const uint32_t cstride = (sampling.temperature > 0.0f && use_dflash_)
                                    ? comp->dflash().cand_stride() : 0u;
        comp->sampler().encode_verify_tree(stream_, sd, row_eos_mask, meta, cids_v, cprb_v, cstride);
    }

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;
    if (on_gpu_in_flight) on_gpu_in_flight();
    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    {
        static const bool kProfStep = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
        static uint32_t s_step_n = 0;
        if (kProfStep) {
            ++s_step_n;
            if (s_step_n >= 3u && s_step_n <= 6u) {
                std::fprintf(stderr, "[DYNAMO_STEP_GPU tree_verify R=%u step=%u] last_gpu_ms=%.3f dispatches=%u\n",
                             R, s_step_n,
                             stream_.last_gpu_duration_us() * 1e-3,
                             stream_.dispatches_in_current_frame());
            }
        }
    }

    std::array<uint32_t, 16> win_lanes{};
    win_lanes[0] = 0u;
    uint32_t win_len  = 1u;
    uint32_t accepted = 0u;
    bool     eos_hit  = false;
    out_outcome->emitted_tokens.clear();

    if (verify_used_hs && head_screen_out_id_.host_ptr) {
        const auto* hs_toks = static_cast<const int32_t*>(head_screen_out_id_.host_ptr);
        out_outcome->emitted_tokens.reserve(R);
        uint32_t u = 0u;
        while (accepted < 16u) {
            const int32_t t_star = hs_toks[u];
            out_outcome->emitted_tokens.push_back(t_star);
            if (is_stop_token(t_star, sampling, generated_so_far + accepted + 1u)) {
                eos_hit = true;
                break;
            }
            if (accepted >= 15u) break;
            int32_t hit_v = -1;
            const uint32_t cc = std::min<uint32_t>(plan.child_count[u], 15u);
            for (uint32_t j = 0u; j < cc; ++j) {
                const int32_t v = plan.children[u * 16u + j];
                if (v > 0 && static_cast<uint32_t>(v) < R && plan.token_ids[v] == t_star) {
                    hit_v = v;
                    break;
                }
            }
            if (hit_v < 0) break;
            win_lanes[accepted + 1u] = static_cast<uint32_t>(hit_v);
            ++accepted;
            u = static_cast<uint32_t>(hit_v);
        }
        const uint32_t emitted = static_cast<uint32_t>(out_outcome->emitted_tokens.size());
        win_len = std::max<uint32_t>(1u, emitted);
    } else if (comp) {
        const TreeVerifyOutput tv = comp->sampler().read_tree_verify_output();
        uint32_t emitted = std::clamp<uint32_t>(tv.num_emitted, 1u, R);
        out_outcome->emitted_tokens.reserve(emitted);
        for (uint32_t i = 0u; i < emitted; ++i) {
            const int32_t tok = tv.emitted_tokens[i];
            out_outcome->emitted_tokens.push_back(tok);
            win_lanes[i] = tv.win_lanes[i];
            if (is_stop_token(tok, sampling, generated_so_far + i + 1u)) {
                eos_hit = true;
                emitted = i + 1u;
                break;
            }
        }
        if (tv.eos_hit != 0u) eos_hit = true;
        win_len  = std::max<uint32_t>(1u, emitted);
        accepted = win_len - 1u;
    }

    bool non_contiguous = false;
    for (uint32_t i = 0u; i < win_len; ++i) {
        if (win_lanes[i] != i) {
            non_contiguous = true;
            break;
        }
    }

    if (non_contiguous && comp) {
        st = stream_.begin_frame();
        if (!st.ok()) return st;
        comp->encode_tree_commit_compact(stream_, slot, kv_mgr_, pos0, cfg_.kv_page_tokens,
                                         win_lanes.data(), win_len, R);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        if (use_dspark && use_dflash_ && !eos_hit) {
            comp->dflash().encode_compact_taps(stream_, tap_bufs_, win_lanes.data(), win_len);
        }
        if (use_dspark && !eos_hit && !defer_dspark_ingest) {
            encode_commit_dspark_taps(slot, pos0, win_len, 0u);
        }
        uint64_t ev2 = 0;
        st = stream_.commit(&ev2);
        if (!st.ok()) return st;
        st = stream_.wait_event(ev2);
        if (!st.ok()) return st;
    }

    if (use_open) {
        kv_mgr_.commit_open(slot, win_len);
    } else {
        kv_mgr_.truncate(slot, pos0 + win_len);
    }

    if (use_dspark && !eos_hit) {
        if (defer_dspark_ingest) {
            pending_taps_.clear();
            pending_taps_.push_back({&slot, pos0, win_len, 0u});
        } else if (!non_contiguous) {
            st = stream_.begin_frame();
            if (!st.ok()) return st;
            encode_commit_dspark_taps(slot, pos0, win_len, 0u);
            uint64_t ev2 = 0;
            st = stream_.commit(&ev2);
            if (!st.ok()) return st;
            st = stream_.wait_event(ev2);
            if (!st.ok()) return st;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_outcome->draft_proposed = R - 1u;
    out_outcome->draft_accepted = accepted;
    out_outcome->eos_hit        = eos_hit;
    out_outcome->step_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Status::Ok();
}

Status InklingGraph::run_batched_step_impl(SequenceKVState* const* slots,
                                           const int32_t* flat_input_tokens,
                                           const uint32_t* positions,
                                           const uint32_t* row_counts,
                                           uint32_t total_rows,
                                           uint32_t num_streams,
                                           bool is_verify,
                                           const int32_t* flat_draft_ids,
                                           const SamplingParams* const* samplings,
                                           const uint32_t* generated_counts,
                                           int32_t* out_next_tokens,
                                           bool* out_eos_flags,
                                           SpecStepOutcome* out_spec_outcomes,
                                           ForwardTraceStats* out_trace,
                                           bool defer_dspark_ingest,
                                           uint32_t capture_dspark_mask,
                                           std::function<void()> on_gpu_in_flight,
                                           const float* flat_draft_probs,
                                           const uint32_t* cand_row_offsets) {
    if (num_streams == 0u || total_rows == 0u || num_streams > cfg_.max_num_seqs ||
        total_rows > max_plp_rows_ || !slots || !flat_input_tokens || !positions || !row_counts) {
        return Status::Err(ErrorCode::InvalidArgument, "Invalid continuous batch arguments");
    }

    static const bool kEnvBatchExact = (std::getenv("DYNAMO_BATCH_EXACT") != nullptr);
    const bool batch_exact = cfg_.strict_rows_exact || kEnvBatchExact;
    const bool use_open_verify = is_verify && cfg_.spec.use_open_verify;
    const bool do_capture_taps = (capture_dspark_mask != 0u) && has_drafter();

    std::array<uint32_t, 64> row_offsets{};
    std::array<uint32_t, 64> flat_pos{};
    uint32_t spec_stream_bits[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t spec_local_bits[8]  = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t max_rcnt = 0u;
    {
        uint32_t cur = 0u;
        for (uint32_t b = 0u; b < num_streams; ++b) {
            row_offsets[b] = cur;
            const uint32_t rc = row_counts[b];
            max_rcnt = std::max(max_rcnt, rc);
            for (uint32_t l = 0u; l < rc; ++l) {
                const uint32_t t = cur + l;
                flat_pos[t] = positions[b] + l;
                if (is_verify && t < 64u) {
                    spec_stream_bits[t >> 3] |= ((b & 0xFu) << ((t & 7u) * 4u));
                    spec_local_bits[t >> 3]  |= ((l & 0xFu) << ((t & 7u) * 4u));
                }
            }
            cur += rc;
        }
        if (cur != total_rows) {
            return Status::Err(ErrorCode::InvalidArgument, "Mismatched total_rows in batched step");
        }
    }

    // Ensure KV capacity (and Open-Verify reservation when verifying) for every stream.
    uint32_t opened_verify_cnt = 0u;
    auto rollback_open_verify = [&]() {
        if (use_open_verify) {
            for (uint32_t j = 0u; j < opened_verify_cnt; ++j) {
                (void)kv_mgr_.commit_open(*slots[j], 0u);
            }
            opened_verify_cnt = 0u;
        }
    };
    for (uint32_t b = 0u; b < num_streams; ++b) {
        Status st = kv_mgr_.ensure_capacity(*slots[b], positions[b] + row_counts[b]);
        if (!st.ok()) {
            rollback_open_verify();
            return st;
        }
        if (use_open_verify) {
            st = kv_mgr_.open_verify(*slots[b], row_counts[b]);
            if (!st.ok()) {
                rollback_open_verify();
                return st;
            }
            ++opened_verify_cnt;
        }
    }

    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint64_t batch_bf16_bytes = static_cast<uint64_t>(total_rows) * D * 2ULL;
    const uint64_t batch_f32_bytes  = static_cast<uint64_t>(total_rows) * D * sizeof(float);
    const uint32_t core_layers      = (mcfg.dims.core_end > mcfg.dims.core_start)
                                          ? (mcfg.dims.core_end - mcfg.dims.core_start)
                                          : 12u;
    const bool use_fast_batch = has_batch_pipelines_ && batch_weights_supported_ && (total_rows <= 64u) &&
                                (total_rows <= 16u || has_batch_route_split_) &&
                                (D <= 2304u) && ((D & 7u) == 0u) &&
                                (mcfg.dims.gate_rank == 64u) && (mcfg.dims.num_experts <= 128u) &&
                                (blocks_buf_.size >= 4ULL * batch_bf16_bytes) &&
                                (pass_msgs_buf_.size >= static_cast<uint64_t>(core_layers) * 4ULL * batch_f32_bytes);

    auto qk_u32 = [](QuantKind q) -> uint32_t { return static_cast<uint32_t>(q); };
    auto safe_bv = [&](const BufferView& v) -> BufferView {
        return v.valid() ? v : batch_dummy_.view();
    };

    struct alignas(4) DsbMsgPreParams {
        uint32_t B;
        uint32_t D;
        float    src_eps;
        uint32_t pad;
    };
    struct alignas(4) DsbVisitPrepParams {
        uint32_t B;
        uint32_t D;
        uint32_t N_blocks;
        uint32_t Q;
        float    src_eps;
        uint32_t pad[3];
    };
    struct alignas(4) DsbLoopParams {
        uint32_t B;
        uint32_t D;
        uint32_t S;
        uint32_t Sd;
        uint32_t G;
        uint32_t q_down;
        uint32_t q_gain;
        uint32_t q_forget;
        float    eps;
        float    src_eps;
        uint32_t pad[2];
    };
    struct alignas(4) DsbRouteParams {
        uint32_t B;
        uint32_t D;
        uint32_t E;
        uint32_t K_top;
        uint32_t grid_y_w13;
        uint32_t grid_y_w2;
        float    route_scale;
        uint32_t pad;
    };
    struct alignas(4) DsbBatchVisitParams {
        uint32_t pos[64];
        uint32_t B;
        uint32_t D;
        uint32_t N_blocks;
        uint32_t Rr;
        uint32_t flags;
        uint32_t Q;
        uint32_t next_nb;
        float    cscale;
        float    eps;
        float    src_eps;
        uint32_t spec_stream_bits[8];
        uint32_t spec_local_bits[8];
    };

    static const bool kBatchV080Legacy     = (std::getenv("DYNAMO_BATCH_V080_LEGACY") != nullptr);
    static const bool kBatchV090Legacy     = (std::getenv("DYNAMO_BATCH_V090_LEGACY") != nullptr) || kBatchV080Legacy;
    static const bool kV090HalfY           = (std::getenv("DYNAMO_V090_HALF_Y") != nullptr);
    static const bool kV090DownSk4         = (std::getenv("DYNAMO_V090_DOWN_SK4") != nullptr);
    static const bool kV090NoInProjAux     = (std::getenv("DYNAMO_V090_NO_INPROJ_AUX") != nullptr);
    static const bool kV090BaseBn32        = (std::getenv("DYNAMO_V090_BASE_BN32") != nullptr);
    static const bool kV090RouteSk6        = (std::getenv("DYNAMO_V090_ROUTE_SK6") != nullptr);
    static const bool kV090ForceLoopBn32   = (std::getenv("DYNAMO_V090_FORCE_LOOP_BN32") != nullptr);
    const bool v010_batch_legacy = (std::getenv("DYNAMO_V010_BATCH_LEGACY") != nullptr) || kBatchV090Legacy;
    const char* no_v013_batch_env = std::getenv("DYNAMO_NO_V013_BATCH_FUSE");
    const bool v013_batch_off = (no_v013_batch_env != nullptr && no_v013_batch_env[0] != '\0' &&
                                 std::strcmp(no_v013_batch_env, "0") != 0);
    const bool want_v013_r2 = !v013_batch_off && has_v013_batch_opt_ && !batch_exact && !v010_batch_legacy;
    const bool use_v090_prep = !kBatchV090Legacy && use_fast_batch && has_batch_v090_opt_ && ((D & 3u) == 0u);
    const bool use_v090_core = use_v090_prep && (total_rows >= (want_v013_r2 ? 2u : 4u) && total_rows <= 64u) &&
                               ((D % 128u) == 0u) && (mcfg.dims.gate_rank == 64u) && (mcfg.dims.num_experts <= 128u);
    bool use_v010_core = !v010_batch_legacy && use_v090_core && has_batch_v010_opt_ && !batch_exact &&
                         (batch_conv_attn_ptrs_.host_ptr != nullptr) && (batch_conv_mlp_ptrs_.host_ptr != nullptr);

    const char* no_v011_batch_env = std::getenv("DYNAMO_NO_V011_BATCH_OPT");
    const bool v011_batch_off = (no_v011_batch_env != nullptr && no_v011_batch_env[0] != '\0' &&
                                 std::strcmp(no_v011_batch_env, "0") != 0);
    const bool use_v011_batch      = !v011_batch_off && has_batch_v011_opt_;
    const bool use_v011_ctrl_cache = use_v011_batch && has_ctrl_bf16_cache_ &&
                                     (std::getenv("DYNAMO_NO_V011_CTRL_BF16_CACHE") == nullptr);
    const char* no_v012_batch_env = std::getenv("DYNAMO_NO_V012_BATCH_OPT");
    const bool v012_batch_off = (no_v012_batch_env != nullptr && no_v012_batch_env[0] != '\0' &&
                                 std::strcmp(no_v012_batch_env, "0") != 0);
    const bool use_v012_batch = !v012_batch_off && use_v011_batch && has_batch_v012_opt_;
    const bool use_v013_batch_init = !v013_batch_off && use_v012_batch && use_v011_ctrl_cache && has_v013_batch_opt_ &&
                                     !batch_exact && (total_rows >= 2u && total_rows <= 64u) &&
                                     ((D % (6u * 96u)) == 0u) && (mcfg.dims.gate_rank == 64u) &&
                                     (mcfg.dims.num_experts <= 128u) && (core_layers > 0u && core_layers <= 12u);
    auto pick_ctrl_down = [&](uint32_t coff, uint32_t ci, const LayerWeights& clw) -> const QuantWeightView& {
        return (use_v011_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].down.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].down : clw.ctrl[ci].down;
    };
    auto pick_ctrl_gain = [&](uint32_t coff, uint32_t ci, const LayerWeights& clw) -> const QuantWeightView& {
        return (use_v011_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].gain.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].gain : clw.ctrl[ci].gain;
    };
    auto pick_ctrl_forget = [&](uint32_t coff, uint32_t ci, const LayerWeights& clw) -> const QuantWeightView& {
        return (use_v011_ctrl_cache && coff < 16u && ctrl_bf16_cache_[coff][ci].forget.data.valid())
                   ? ctrl_bf16_cache_[coff][ci].forget : clw.ctrl[ci].forget;
    };

    const char* no_v014_b_env = std::getenv("DYNAMO_NO_V014_BATCH_OPT");
    const bool no_v014_batch  = (no_v014_b_env != nullptr && no_v014_b_env[0] != '\0' &&
                                 std::strcmp(no_v014_b_env, "0") != 0);
    const char* no_v017_b_env = std::getenv("DYNAMO_NO_V017_BATCH_OPT");
    const bool no_v017_batch  = (no_v017_b_env != nullptr && no_v017_b_env[0] != '\0' &&
                                 std::strcmp(no_v017_b_env, "0") != 0);
    bool     v015_r17_lnorm_u4   = false;
    bool     v017_r17_down_left  = false;
    uint32_t v017_r17_down_sk_s1 = 9u;
    uint32_t v017_r17_down_sk_s3 = 3u;

    auto encode_batch_loop_blend = [&](uint32_t S, uint32_t Sd,
                                       const BufferView& dest_f32, const BufferView& msgs,
                                       const QuantWeightView* down, const QuantWeightView* gain,
                                       const QuantWeightView* forget, const BufferView* norm_w,
                                       const BufferView* out_x,
                                       bool skip_norm = false,
                                       uint32_t* out_ntx = nullptr,
                                       const BufferView* msgs_norm = nullptr,
                                       const BufferView* h_msg_view = nullptr) {
        auto qd = [&](uint32_t st_i) -> const QuantWeightView& { return down[std::min(st_i, S - 1u)]; };
        auto qg = [&](uint32_t st_i) -> const QuantWeightView& { return gain[std::min(st_i, S - 1u)]; };
        auto qf = [&](uint32_t st_i) -> const QuantWeightView& { return forget[std::min(st_i, S - 1u)]; };
        auto nw = [&](uint32_t st_i) -> BufferView { return safe_bv(norm_w[std::min(st_i, S - 1u)]); };
        auto ox = [&](uint32_t st_i) -> BufferView { return safe_bv(out_x[std::min(st_i, S - 1u)]); };

        DsbLoopParams lp{};
        lp.B        = total_rows;
        lp.D        = D;
        lp.S        = S;
        lp.Sd       = Sd;
        lp.G        = mcfg.dims.gate_rank;
        lp.q_down   = qk_u32(down[0].quant_kind);
        lp.q_gain   = qk_u32(gain[0].quant_kind);
        lp.q_forget = qk_u32(forget[0].quant_kind);
        lp.eps      = mcfg.dims.rms_norm_eps;
        lp.src_eps  = kSrcEps;

        const BufferView db[8] = {
            batch_pair_buf_.view(),
            safe_bv(qd(0).data), safe_bv(qd(0).scales),
            safe_bv(qd(1).data), safe_bv(qd(1).scales),
            safe_bv(qd(2).data), safe_bv(qd(2).scales),
            batch_h_buf_.view(),
        };
        const uint32_t ntx = (D + 31u) / 32u;
        static const bool kBatchLoopLegacy = (std::getenv("DYNAMO_BATCH_LOOP_LEGACY") != nullptr);
        const bool use_v090_loop = use_v090_core && !kBatchLoopLegacy;
        if (use_v090_loop) {
            const uint32_t ntx_gf = (D + 63u) / 64u;
            const uint32_t gf_gz  = (total_rows <= 16u) ? 1u : ((total_rows + 31u) / 32u);
            const bool use_v017_down_left = v017_r17_down_left && use_v010_core && use_v011_batch &&
                                            (lp.q_down == 0u) && (total_rows > 16u) && (total_rows <= 64u) &&
                                            (h_msg_view != nullptr) && h_msg_view->valid();
            // Balanced Split-K for BN=16 BK=128 DB-B `down_nax_sk`: SK=9 (S=1), SK=6 (S=3);
            // v0.17.0 left-only (`K = D = 2304`, adding precomputed `h_msg` on `tg.z==0`) halves K & SK partials!
            const uint32_t sk = use_v017_down_left
                ? ((S == 1u) ? v017_r17_down_sk_s1 : v017_r17_down_sk_s3)
                : ((S == 1u)
                    ? (((2u * D) % (9u * 128u) == 0u) ? 9u : 4u)
                    : ((!kV090DownSk4 && ((2u * D) % (6u * 128u) == 0u)) ? 6u : 4u));
            lp.pad[0] = sk;
            lp.pad[1] = ntx_gf;
            const uint32_t gz_m16 = (total_rows + 15u) / 16u;
            if (use_v017_down_left) {
                const BufferView dbf17[6] = {
                    batch_pair_buf_.view(), *h_msg_view,
                    safe_bv(qd(0).data), safe_bv(qd(1).data), safe_bv(qd(2).data),
                    batch_h_buf_.view(),
                };
                const MetalPipeline& pl_dn = (total_rows <= 32u)
                    ? pl_v017_loop_down_nax_sk_left_bf16_m32_
                    : pl_v017_loop_down_nax_sk_left_bf16_m64_;
                stream_.dispatch_threadgroups(pl_dn, (lp.G + 15u) / 16u, S, sk, 128u, 1u, 1u, dbf17, 6u, &lp, sizeof(lp));
            } else if (use_v010_core && msgs_norm != nullptr && msgs_norm->valid()) {
                const bool use_down_direct_bf16 = use_v011_batch && (lp.q_down == 0u);
                if (use_down_direct_bf16) {
                    const BufferView dbf[6] = {
                        batch_pair_buf_.view(), *msgs_norm,
                        safe_bv(qd(0).data), safe_bv(qd(1).data), safe_bv(qd(2).data),
                        batch_h_buf_.view(),
                    };
                    const MetalPipeline& pl_dn = (total_rows <= 16u) ? pl_v011_loop_down_nax_sk_direct_bf16_m16_
                                               : ((total_rows <= 32u) ? pl_v011_loop_down_nax_sk_direct_bf16_m32_
                                                                      : pl_v011_loop_down_nax_sk_direct_bf16_m64_);
                    stream_.dispatch_threadgroups(pl_dn, (lp.G + 15u) / 16u, S, sk, 128u, 1u, 1u, dbf, 6u, &lp, sizeof(lp));
                } else {
                    const BufferView dbs[9] = {
                        batch_pair_buf_.view(), *msgs_norm,
                        safe_bv(qd(0).data), safe_bv(qd(0).scales),
                        safe_bv(qd(1).data), safe_bv(qd(1).scales),
                        safe_bv(qd(2).data), safe_bv(qd(2).scales),
                        batch_h_buf_.view(),
                    };
                    const MetalPipeline& pl_dn = (total_rows <= 16u) ? pl_v010_loop_down_nax_sk_split_m16_
                                               : ((total_rows <= 32u) ? pl_v010_loop_down_nax_sk_split_m32_
                                                                      : pl_v010_loop_down_nax_sk_split_m64_);
                    stream_.dispatch_threadgroups(pl_dn, (lp.G + 15u) / 16u, S, sk, 128u, 1u, 1u, dbs, 9u, &lp, sizeof(lp));
                }
            } else {
                const MetalPipeline& pl_dn = (total_rows <= 16u) ? pl_batch_loop_down_nax_sk_m16_
                                           : ((total_rows <= 32u) ? pl_batch_loop_down_nax_sk_m32_
                                                                  : pl_batch_loop_down_nax_sk_m64_);
                stream_.dispatch_threadgroups(pl_dn, (lp.G + 15u) / 16u, S, sk, 128u, 1u, 1u, db, 8u, &lp, sizeof(lp));
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            const bool use_half_y = !skip_norm && kV090HalfY;
            const bool use_direct_bf16 = use_v010_core && !use_half_y && (lp.q_gain == 0u) && (lp.q_forget == 0u) && ((D % 64u) == 0u);
            const bool use_v014_dual_m16 = use_direct_bf16 && !no_v014_batch && has_v014_batch_opt_ &&
                                           (total_rows >= 16u) && (total_rows <= 64u);
            if (out_ntx) *out_ntx = ntx_gf;
            if (use_v014_dual_m16 && (total_rows > 16u)) {
                const BufferView gb14[11] = {
                    safe_bv(dest_f32), safe_bv(msgs), batch_h_buf_.view(),
                    safe_bv(qg(0).data), safe_bv(qf(0).data),
                    safe_bv(qg(1).data), safe_bv(qf(1).data),
                    safe_bv(qg(2).data), safe_bv(qf(2).data),
                    batch_y_ws_.view(), batch_ss_ws_.view(),
                };
                stream_.dispatch_threadgroups(pl_v014_loop_gf_y_nax_bn64_dual_m16_, ntx_gf, S, gz_m16,
                                              128u, 1u, 1u, gb14, 11u, &lp, sizeof(lp));
            } else {
                const MetalPipeline& pl_gf = use_direct_bf16
                    ? ((total_rows <= 16u) ? pl_v010_loop_gf_y_nax_bn64_direct_bf16_m16_ : pl_v010_loop_gf_y_nax_bn64_direct_bf16_m32_)
                    : (use_half_y
                        ? ((total_rows <= 16u) ? pl_batch_loop_gf_y_nax_bn64_half_m16_ : pl_batch_loop_gf_y_nax_bn64_half_m32_)
                        : ((total_rows <= 16u) ? pl_batch_loop_gf_y_nax_bn64_m16_      : pl_batch_loop_gf_y_nax_bn64_m32_));
                const BufferView gb[17] = {
                    safe_bv(dest_f32), safe_bv(msgs), batch_h_buf_.view(),
                    safe_bv(qg(0).data), safe_bv(qg(0).scales), safe_bv(qf(0).data), safe_bv(qf(0).scales),
                    safe_bv(qg(1).data), safe_bv(qg(1).scales), safe_bv(qf(1).data), safe_bv(qf(1).scales),
                    safe_bv(qg(2).data), safe_bv(qg(2).scales), safe_bv(qf(2).data), safe_bv(qf(2).scales),
                    batch_y_ws_.view(), batch_ss_ws_.view(),
                };
                stream_.dispatch_threadgroups(pl_gf, ntx_gf, S, gf_gz, 128u, 1u, 1u, gb, 17u, &lp, sizeof(lp));
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            if (!skip_norm) {
                const BufferView nb[8] = {
                    batch_y_ws_.view(), batch_ss_ws_.view(),
                    nw(0), nw(1), nw(2),
                    ox(0), ox(1), ox(2),
                };
                const MetalPipeline& pl_nm = (!use_half_y && v015_r17_lnorm_u4)
                    ? pl_v015_loop_norm_288_f32_u4_
                    : (use_half_y ? pl_batch_loop_norm_288_half_ : pl_batch_loop_norm_288_);
                stream_.dispatch_threadgroups(pl_nm, total_rows, S, 1u, 288u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return;
        }
        const bool use_v080_loop = !kBatchV080Legacy && !kBatchLoopLegacy && has_batch_v080_opt_ &&
                                   (total_rows >= 4u && total_rows <= 64u) &&
                                   (lp.G == 64u) && ((D % 64u) == 0u);
        if (use_v080_loop) {
            // Static-slice BK=128 `down_nax_sk` (1.40-1.46x at non-16-mult R) + BN=64 zero-idle-warp `gf_y` (R<=32 z=1, R=33..64 z=2: 1.40-1.64x)!
            const uint32_t sk = (S == 1u) ? (((2u * D) % (9u * 128u) == 0u) ? 9u : 4u) : 4u;
            const uint32_t ntx_gf = (D + 63u) / 64u;
            const uint32_t gf_gz  = (total_rows <= 16u) ? 1u : ((total_rows + 31u) / 32u);
            lp.pad[0] = sk;
            lp.pad[1] = ntx_gf;
            const MetalPipeline& pl_dn = (total_rows <= 16u) ? pl_batch_loop_down_nax_sk_m16_
                                       : ((total_rows <= 32u) ? pl_batch_loop_down_nax_sk_m32_
                                                              : pl_batch_loop_down_nax_sk_m64_);
            stream_.dispatch_threadgroups(pl_dn, (lp.G + 15u) / 16u, S, sk, 128u, 1u, 1u, db, 8u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            const MetalPipeline& pl_gf = (total_rows <= 16u) ? pl_batch_loop_gf_y_nax_bn64_m16_
                                                             : pl_batch_loop_gf_y_nax_bn64_m32_;
            const BufferView gb[17] = {
                safe_bv(dest_f32), safe_bv(msgs), batch_h_buf_.view(),
                safe_bv(qg(0).data), safe_bv(qg(0).scales), safe_bv(qf(0).data), safe_bv(qf(0).scales),
                safe_bv(qg(1).data), safe_bv(qg(1).scales), safe_bv(qf(1).data), safe_bv(qf(1).scales),
                safe_bv(qg(2).data), safe_bv(qg(2).scales), safe_bv(qf(2).data), safe_bv(qf(2).scales),
                batch_y_ws_.view(), batch_ss_ws_.view(),
            };
            stream_.dispatch_threadgroups(pl_gf, ntx_gf, S, gf_gz, 128u, 1u, 1u, gb, 17u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            if (out_ntx) *out_ntx = ntx_gf;
            if (!skip_norm) {
                const BufferView nb[8] = {
                    batch_y_ws_.view(), batch_ss_ws_.view(),
                    nw(0), nw(1), nw(2),
                    ox(0), ox(1), ox(2),
                };
                stream_.dispatch_threadgroups(pl_batch_loop_norm_288_, total_rows, S, 1u, 288u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return;
        }
        const bool use_nax_loop = !kBatchLoopLegacy && has_batch_loop_nax_ &&
                                  (total_rows >= 12u && total_rows <= 64u) &&
                                  (lp.G == 64u) && ((D % 64u) == 0u);
        if (use_nax_loop) {
            const uint32_t sk = (S == 1u) ? (((2u * D) % (9u * 128u) == 0u) ? 9u : 4u) : 4u;
            lp.pad[0] = sk;
            const MetalPipeline& pl_dn = (total_rows <= 16u) ? pl_batch_loop_down_nax_sk_m16_
                                       : ((total_rows <= 32u) ? pl_batch_loop_down_nax_sk_m32_
                                                              : pl_batch_loop_down_nax_sk_m64_);
            stream_.dispatch_threadgroups(pl_dn, (lp.G + 15u) / 16u, S, sk, 128u, 1u, 1u, db, 8u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView gb[17] = {
                safe_bv(dest_f32), safe_bv(msgs), batch_h_buf_.view(),
                safe_bv(qg(0).data), safe_bv(qg(0).scales), safe_bv(qf(0).data), safe_bv(qf(0).scales),
                safe_bv(qg(1).data), safe_bv(qg(1).scales), safe_bv(qf(1).data), safe_bv(qf(1).scales),
                safe_bv(qg(2).data), safe_bv(qg(2).scales), safe_bv(qf(2).data), safe_bv(qf(2).scales),
                batch_y_ws_.view(), batch_ss_ws_.view(),
            };
            stream_.dispatch_threadgroups(pl_batch_loop_gf_y_nax_sk_, ntx, S, 1u, 128u, 1u, 1u, gb, 17u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            if (out_ntx) *out_ntx = ntx;
            if (!skip_norm) {
                const BufferView nb[8] = {
                    batch_y_ws_.view(), batch_ss_ws_.view(),
                    nw(0), nw(1), nw(2),
                    ox(0), ox(1), ox(2),
                };
                stream_.dispatch_threadgroups(pl_batch_loop_norm_288_, total_rows, S, 1u, 288u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return;
        }

        stream_.dispatch_threadgroups(pl_batch_loop_down_, lp.G, S, 1u, 128u, 1u, 1u, db, 8u, &lp, sizeof(lp));
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);

        static const bool kForceFusedNorm = (std::getenv("DYNAMO_BATCH_LOOP_FUSED") != nullptr);
        const bool use_fused_norm = has_batch_loop_fused_norm_ && (kForceFusedNorm || total_rows < 4u);
        if (use_fused_norm) {
            const BufferView gnb[24] = {
                safe_bv(dest_f32), safe_bv(msgs), batch_h_buf_.view(),
                safe_bv(qg(0).data), safe_bv(qg(0).scales), safe_bv(qf(0).data), safe_bv(qf(0).scales),
                safe_bv(qg(1).data), safe_bv(qg(1).scales), safe_bv(qf(1).data), safe_bv(qf(1).scales),
                safe_bv(qg(2).data), safe_bv(qg(2).scales), safe_bv(qf(2).data), safe_bv(qf(2).scales),
                batch_y_ws_.view(), batch_ss_ws_.view(), batch_ctr_.view(),
                nw(0), nw(1), nw(2),
                ox(0), ox(1), ox(2),
            };
            stream_.dispatch_threadgroups(pl_batch_loop_gf_y_norm_, ntx, S, 1u, 256u, 1u, 1u, gnb, 24u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            const BufferView gb[17] = {
                safe_bv(dest_f32), safe_bv(msgs), batch_h_buf_.view(),
                safe_bv(qg(0).data), safe_bv(qg(0).scales), safe_bv(qf(0).data), safe_bv(qf(0).scales),
                safe_bv(qg(1).data), safe_bv(qg(1).scales), safe_bv(qf(1).data), safe_bv(qf(1).scales),
                safe_bv(qg(2).data), safe_bv(qg(2).scales), safe_bv(qf(2).data), safe_bv(qf(2).scales),
                batch_y_ws_.view(), batch_ss_ws_.view(),
            };
            stream_.dispatch_threadgroups(pl_batch_loop_gf_y_, ntx, S, 1u, 256u, 1u, 1u, gb, 17u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView nb[8] = {
                batch_y_ws_.view(), batch_ss_ws_.view(),
                nw(0), nw(1), nw(2),
                ox(0), ox(1), ox(2),
            };
            stream_.dispatch_threadgroups(pl_batch_loop_norm_, total_rows, S, 1u, 288u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    };

    if (token_ids_in_.host_ptr) {
        std::memcpy(token_ids_in_.host_ptr, flat_input_tokens, total_rows * sizeof(int32_t));
    }

    // Pre-populate per-visit batched BF16 / WHT-128 / Q8 decode/verify attention descriptors once per step (768 -> 48 launches!).
    struct BatchAttnStreamDescHost {
        uint64_t conv_ring_k; // 0
        uint64_t conv_ring_v; // 8
        uint64_t kv_cache_k;  // 16
        uint64_t kv_cache_v;  // 24
        uint64_t page_table;  // 32
        uint32_t pos0;        // 40
        uint32_t row_off;     // 44 (= row_offsets[b])
        uint32_t rcnt;        // 48 (= row_counts[b])
        uint32_t pad[3];      // 52..63
    };
    static_assert(sizeof(BatchAttnStreamDescHost) == 64);
    struct BatchAttnWhtStreamDescHost {
        uint64_t conv_ring_k; // 0
        uint64_t conv_ring_v; // 8
        uint64_t kv_cache_k;  // 16
        uint64_t kv_cache_v;  // 24
        uint64_t kv_scales_k; // 32
        uint64_t kv_scales_v; // 40
        uint64_t kv_hot_bf16; // 48
        uint64_t page_table;  // 56
        uint32_t pos0;        // 64
        uint32_t row_off;     // 68 (= row_offsets[b])
        uint32_t rcnt;        // 72 (= row_counts[b])
        uint32_t pad[5];      // 76..95
    };
    static_assert(sizeof(BatchAttnWhtStreamDescHost) == 96);
    static const bool kNoBatchAttn    = (std::getenv("DYNAMO_NO_BATCH_ATTN") != nullptr);
    static const bool kNoBatchAttnWht = (std::getenv("DYNAMO_NO_BATCH_ATTN_WHT") != nullptr);
    static const bool kForceAttnH24   = (std::getenv("DYNAMO_BATCH_ATTN_H24") != nullptr);

    KVDtype batch_kv_dtype = (num_streams > 0u) ? slots[0]->kv_dtype : KVDtype::BF16;
    bool kv_dtype_uniform = (num_streams >= 2u && num_streams <= 16u);
    uint32_t max_pos_b = 0u;
    for (uint32_t b = 0u; b < num_streams; ++b) {
        if (slots[b]->kv_dtype != batch_kv_dtype) { kv_dtype_uniform = false; break; }
        max_pos_b = std::max(max_pos_b, positions[b]);
    }
    const bool batch_is_wht = (batch_kv_dtype != KVDtype::BF16);
    const bool want_bf16_mr2 = is_verify && has_batch_attn_mr2_g3_ && (max_rcnt <= 2u);
    const bool want_bf16_mr3 = is_verify && (has_batch_attn_mr3_g3_ || has_batch_attn_mr4_g3_) && (max_rcnt == 3u);
    const bool want_bf16_mr4 = is_verify && has_batch_attn_mr4_g3_ && (max_rcnt == 4u);
    const bool want_bf16_mr6 = is_verify && has_batch_attn_mr6_g3_ && (max_rcnt >= 5u && max_rcnt <= 6u);
    const bool want_bf16_m1  = !is_verify && (has_batch_attn_h24_ || has_batch_attn_g3_);

    const bool want_wht_mr2 = is_verify && has_batch_attn_mr2_wht_g3_ && (max_rcnt <= 2u);
    const bool want_wht_mr3 = is_verify && (has_batch_attn_mr3_wht_g3_ || has_batch_attn_mr4_wht_g3_) && (max_rcnt == 3u);
    const bool want_wht_mr4 = is_verify && has_batch_attn_mr4_wht_g3_ && (max_rcnt == 4u);
    const bool want_wht_mr6 = is_verify && has_batch_attn_mr6_wht_g3_ && (max_rcnt >= 5u && max_rcnt <= 6u);
    const bool want_wht_m1  = !is_verify && has_batch_attn_m1_wht_g3_;

    const bool want_batch_pl = batch_is_wht
        ? (!kNoBatchAttnWht && (want_wht_m1 || want_wht_mr2 || want_wht_mr3 || want_wht_mr4 || want_wht_mr6) &&
           batch_attn_wht_descs_.host_ptr != nullptr &&
           (batch_kv_dtype == KVDtype::Q8_B32 ||
            batch_kv_dtype == KVDtype::WHT_KQ8B16_VQ8B32 ||
            batch_kv_dtype == KVDtype::WHT_KQ8B16_VQ4B32))
        : ((want_bf16_m1 || want_bf16_mr2 || want_bf16_mr3 || want_bf16_mr4 || want_bf16_mr6) &&
           batch_attn_descs_.host_ptr != nullptr);

    bool use_batch_attn = (!kNoBatchAttn && kv_dtype_uniform && want_batch_pl && comp_kernels_ != nullptr);
    if (use_batch_attn && !is_verify && num_streams < 4u && max_pos_b >= 1024u) {
        use_batch_attn = false;
    }
    bool cached_conv_rings = false;
    std::array<uint8_t, 64> visit_has_hot_bf16{};
    if (use_batch_attn) {
        const uint32_t nv = static_cast<uint32_t>(mcfg.visits.size());
        const bool fill_conv = use_fast_batch && (batch_conv_attn_views_.size() >= static_cast<size_t>(nv) * 16u);
        if (!batch_is_wht) {
            auto* dst_descs = static_cast<BatchAttnStreamDescHost*>(batch_attn_descs_.host_ptr);
            for (uint32_t vi = 0u; vi < nv && use_batch_attn; ++vi) {
                const bool is_full_v = mcfg.visits[vi].is_full;
                for (uint32_t b = 0u; b < num_streams; ++b) {
                    const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], mcfg.visits[vi].visit_idx);
                    if (kv.conv_ring_k.gpu_addr == 0 || kv.conv_ring_v.gpu_addr == 0 ||
                        kv.kv_cache_k.gpu_addr == 0 || kv.kv_cache_v.gpu_addr == 0 ||
                        (is_full_v && kv.page_table.gpu_addr == 0)) {
                        use_batch_attn = false;
                        break;
                    }
                    BatchAttnStreamDescHost& d = dst_descs[static_cast<size_t>(vi) * 16u + b];
                    d.conv_ring_k = kv.conv_ring_k.gpu_addr;
                    d.conv_ring_v = kv.conv_ring_v.gpu_addr;
                    d.kv_cache_k  = kv.kv_cache_k.gpu_addr;
                    d.kv_cache_v  = kv.kv_cache_v.gpu_addr;
                    d.page_table  = is_full_v ? kv.page_table.gpu_addr : batch_dummy_.view().gpu_addr;
                    d.pos0        = positions[b];
                    d.row_off     = row_offsets[b];
                    d.rcnt        = row_counts[b];
                    d.pad[0]      = 0u;
                    d.pad[1]      = 0u;
                    d.pad[2]      = 0u;
                    if (fill_conv) {
                        batch_conv_attn_views_[static_cast<size_t>(vi) * 16u + b] = kv.conv_ring_attn;
                        batch_conv_mlp_views_[static_cast<size_t>(vi) * 16u + b]  = kv.conv_ring_mlp;
                    }
                }
            }
        } else {
            auto* dst_descs = static_cast<BatchAttnWhtStreamDescHost*>(batch_attn_wht_descs_.host_ptr);
            for (uint32_t vi = 0u; vi < nv && use_batch_attn; ++vi) {
                const bool is_full_v = mcfg.visits[vi].is_full;
                bool hot_init = false;
                bool hot_flag = false;
                for (uint32_t b = 0u; b < num_streams; ++b) {
                    const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], mcfg.visits[vi].visit_idx);
                    if (kv.conv_ring_k.gpu_addr == 0 || kv.conv_ring_v.gpu_addr == 0 ||
                        kv.kv_cache_k.gpu_addr == 0 || kv.kv_cache_v.gpu_addr == 0 ||
                        kv.kv_scales_k.gpu_addr == 0 || kv.kv_scales_v.gpu_addr == 0 ||
                        (is_full_v && kv.page_table.gpu_addr == 0)) {
                        use_batch_attn = false;
                        break;
                    }
                    const bool has_hot = kv.kv_hot_bf16.valid() && (kv.kv_hot_bf16.gpu_addr != 0);
                    if (!hot_init) {
                        hot_init = true;
                        hot_flag = has_hot;
                    } else if (hot_flag != has_hot) {
                        use_batch_attn = false;
                        break;
                    }
                    BatchAttnWhtStreamDescHost& d = dst_descs[static_cast<size_t>(vi) * 16u + b];
                    d.conv_ring_k = kv.conv_ring_k.gpu_addr;
                    d.conv_ring_v = kv.conv_ring_v.gpu_addr;
                    d.kv_cache_k  = kv.kv_cache_k.gpu_addr;
                    d.kv_cache_v  = kv.kv_cache_v.gpu_addr;
                    d.kv_scales_k = kv.kv_scales_k.gpu_addr;
                    d.kv_scales_v = kv.kv_scales_v.gpu_addr;
                    d.kv_hot_bf16 = has_hot ? kv.kv_hot_bf16.gpu_addr : batch_dummy_.view().gpu_addr;
                    d.page_table  = is_full_v ? kv.page_table.gpu_addr : batch_dummy_.view().gpu_addr;
                    d.pos0        = positions[b];
                    d.row_off     = row_offsets[b];
                    d.rcnt        = row_counts[b];
                    for (int k = 0; k < 5; ++k) d.pad[k] = 0u;
                    if (fill_conv) {
                        batch_conv_attn_views_[static_cast<size_t>(vi) * 16u + b] = kv.conv_ring_attn;
                        batch_conv_mlp_views_[static_cast<size_t>(vi) * 16u + b]  = kv.conv_ring_mlp;
                    }
                }
                if (vi < visit_has_hot_bf16.size()) {
                    visit_has_hot_bf16[vi] = hot_flag ? 1u : 0u;
                }
            }
        }
        cached_conv_rings = use_batch_attn && fill_conv;
    }

    // Populate v0.10.0 conv-ring GPU-address tables (256-byte stride per visit -> 1 buffer slot instead of 16!)
    if (use_v010_core) {
        const uint32_t nv = static_cast<uint32_t>(mcfg.visits.size());
        auto* attn_ptrs_base = static_cast<uint8_t*>(batch_conv_attn_ptrs_.host_ptr);
        auto* mlp_ptrs_base  = static_cast<uint8_t*>(batch_conv_mlp_ptrs_.host_ptr);
        const uint64_t dummy_addr = batch_dummy_.view().gpu_addr;
        if (dummy_addr == 0) {
            use_v010_core = false;
        } else {
            for (uint32_t vi = 0u; vi < nv && use_v010_core; ++vi) {
                auto* ap = reinterpret_cast<uint64_t*>(attn_ptrs_base + static_cast<size_t>(vi) * 256u);
                auto* mp = reinterpret_cast<uint64_t*>(mlp_ptrs_base  + static_cast<size_t>(vi) * 256u);
                for (uint32_t b = 0u; b < 16u; ++b) {
                    if (b < num_streams) {
                        const BufferView ra = cached_conv_rings
                            ? batch_conv_attn_views_[static_cast<size_t>(vi) * 16u + b]
                            : resolve_visit_kv_views(kv_mgr_, *slots[b], mcfg.visits[vi].visit_idx).conv_ring_attn;
                        const BufferView rm = cached_conv_rings
                            ? batch_conv_mlp_views_[static_cast<size_t>(vi) * 16u + b]
                            : resolve_visit_kv_views(kv_mgr_, *slots[b], mcfg.visits[vi].visit_idx).conv_ring_mlp;
                        if (ra.gpu_addr == 0 || rm.gpu_addr == 0) {
                            use_v010_core = false;
                            break;
                        }
                        ap[b] = ra.gpu_addr;
                        mp[b] = rm.gpu_addr;
                    } else {
                        ap[b] = dummy_addr;
                        mp[b] = dummy_addr;
                    }
                }
            }
        }
    }
    const bool use_v013_batch = use_v013_batch_init && use_v010_core && (total_rows <= 4u);
    const bool use_v014_batch = use_v013_batch_init && use_v010_core && !no_v014_batch &&
                                has_v014_batch_opt_ && (total_rows > 4u) && (total_rows <= 64u) &&
                                ((D % 64u) == 0u);
    const char* no_v015_batch_env = std::getenv("DYNAMO_NO_V015_BATCH_OPT");
    const bool  no_v015_batch     = (no_v015_batch_env != nullptr && no_v015_batch_env[0] != '\0' &&
                                     std::strcmp(no_v015_batch_env, "0") != 0);
    const bool use_v015_batch     = use_v014_batch && !no_v015_batch && has_v015_batch_opt_;
    const char* no_v016_batch_env = std::getenv("DYNAMO_NO_V016_BATCH_OPT");
    const bool  no_v016_batch     = (no_v016_batch_env != nullptr && no_v016_batch_env[0] != '\0' &&
                                     std::strcmp(no_v016_batch_env, "0") != 0);
    const bool use_v016_batch     = use_v015_batch && !no_v016_batch && has_v016_batch_opt_ && (D == 2304u);
    const bool v016_r16_tail      = use_v016_batch && (total_rows == 16u);
    const bool v015_r17_cm_u4     = use_v015_batch && ((total_rows > 16u) || v016_r16_tail) && (D == 2304u);
    v015_r17_lnorm_u4             = use_v015_batch && ((total_rows > 16u) || v016_r16_tail) && (D == 2304u);
    const bool v016_r17_mix_u4    = use_v016_batch && (total_rows > 16u);
    const bool use_v017_batch     = use_v016_batch && !no_v017_batch && has_v017_batch_opt_ && (total_rows > 24u) && (total_rows <= 64u);
    v017_r17_down_left            = use_v017_batch;
    v017_r17_down_sk_s1           = 9u;
    v017_r17_down_sk_s3           = 3u;

    const bool v014_aux_opt   = use_v014_batch;
    const bool v014_base_opt  = use_v014_batch && (total_rows <= 16u);
    const bool v014_small_gt  = use_v014_batch && (total_rows <= 16u);
    const bool v014_small_cm  = v014_small_gt && !v016_r16_tail;
    const uint64_t batch_h_msg_slot_bytes = static_cast<uint64_t>(total_rows) * 64ULL * sizeof(float);
    auto encode_v013_loop_gf_y = [&](uint32_t S, uint32_t Sd,
                                     const BufferView& dest_f32, const BufferView& msgs,
                                     const QuantWeightView* gain, const QuantWeightView* forget,
                                     const BufferView* norm_w, const BufferView* out_x,
                                     bool run_norm, uint32_t* out_ntx = nullptr) {
        auto qg = [&](uint32_t i) -> BufferView { return safe_bv(gain[std::min(i, S - 1u)].data); };
        auto qf = [&](uint32_t i) -> BufferView { return safe_bv(forget[std::min(i, S - 1u)].data); };
        const uint32_t gx_gf = (D + 63u) / 64u;
        const uint32_t gz_gf = (total_rows + 15u) / 16u;
        if (out_ntx) *out_ntx = gx_gf;
        DsbLoopParams lp{};
        lp.B = total_rows; lp.D = D; lp.S = S; lp.Sd = Sd; lp.G = mcfg.dims.gate_rank;
        lp.q_down = 0u; lp.q_gain = 0u; lp.q_forget = 0u;
        lp.eps = mcfg.dims.rms_norm_eps; lp.src_eps = kSrcEps;
        lp.pad[0] = 0u; lp.pad[1] = gx_gf;
        const BufferView gb[11] = {
            safe_bv(dest_f32), safe_bv(msgs), batch_h_bf16_buf_.view(),
            qg(0), qf(0), qg(1), qf(1), qg(2), qf(2),
            batch_y_ws_.view(), batch_ss_ws_.view(),
        };
        const MetalPipeline& pl_gf = pl_v013_loop_gf_y_bf16_h_m16_;
        stream_.dispatch_threadgroups(pl_gf, gx_gf, S, gz_gf, 128u, 1u, 1u, gb, 11u, &lp, sizeof(lp));
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        if (run_norm) {
            auto nw = [&](uint32_t i) -> BufferView { return safe_bv(norm_w[std::min(i, S - 1u)]); };
            auto ox = [&](uint32_t i) -> BufferView { return safe_bv(out_x[std::min(i, S - 1u)]); };
            const BufferView nb[8] = {
                batch_y_ws_.view(), batch_ss_ws_.view(),
                nw(0), nw(1), nw(2), ox(0), ox(1), ox(2),
            };
            const MetalPipeline& pl_nm13 = v015_r17_lnorm_u4 ? pl_v015_loop_norm_288_f32_u4_ : pl_batch_loop_norm_288_;
            stream_.dispatch_threadgroups(pl_nm13, total_rows, S, 1u, 288u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    };

    Status st = stream_.begin_frame();
    if (!st.ok()) return st;
    flush_pending_dspark_taps_in_frame(nullptr);

    // 0. Batched embedding + embed_norm (+ fused L0 attn_norm in v0.9.0!) across all total_rows in ONE launch!
    bool l0_norm_done = false;
    if (use_v090_prep && has_embed_pipeline_ && !mcfg.visits.empty() &&
        mcfg.visits[0].layer_idx == 0u && !weights_.layers()[0].is_full_layer &&
        weights_.layers()[0].attn_norm.valid()) {
        EmbedNormParams ep{};
        ep.num_tokens  = total_rows;
        ep.hidden_size = D;
        ep.vocab_size  = mcfg.dims.vocab_size_real;
        ep.eps         = mcfg.dims.rms_norm_eps;
        const BufferView ebufs[6] = {
            token_ids_in_, gw.embed, gw.embed_norm, weights_.layers()[0].attn_norm,
            partial_buf_, scratch_x_q_,
        };
        stream_.dispatch_threadgroups(pl_batch_embed_l0_norm_, total_rows, 1u, 1u,
                                      256u, 1u, 1u, ebufs, 6u, &ep, sizeof(ep));
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        l0_norm_done = true;
    } else {
        encode_embed_norm(token_ids_in_, total_rows, partial_buf_);
    }

    auto encode_batch_in_proj = [&](const LayerWeights& lw, const VisitScheduleEntry& ve,
                                    const BufferView& xq, const BufferView& xk, const BufferView& xv) {
        const bool has_taps = lw.is_full_layer && lw.kv_taps.data.valid();
        const bool can_fuse_aux =
            use_v090_core && !kV090NoInProjAux && has_batch_inproj_aux_v090_ &&
            !batch_exact && lw.split_sensitive && lw.in_proj_main.data.valid() &&
            lw.wr_du.data.valid() && lw.wr_du.quant_kind == QuantKind::FP8_PerRow &&
            lw.sink_proj.data.valid() && lw.sink_proj.quant_kind == QuantKind::FP8_PerRow &&
            (!has_taps || lw.kv_taps.quant_kind == QuantKind::FP8_PerRow);
        InProjDispatch ip{};
        ip.x_q             = xq;
        ip.x_k             = xk;
        ip.x_v             = xv;
        ip.w_unified       = lw.in_proj;
        ip.w_main          = lw.in_proj_main;
        ip.w_r             = can_fuse_aux ? QuantWeightView{} : lw.wr_du;
        ip.w_sink          = can_fuse_aux ? QuantWeightView{} : lw.sink_proj;
        ip.w_kv_taps       = can_fuse_aux ? QuantWeightView{} : lw.kv_taps;
        ip.out_q           = scratch_q_;
        ip.out_r           = scratch_r_;
        ip.out_gate        = scratch_gate_;
        ip.out_sink        = scratch_sink_;
        ip.out_k           = scratch_k_;
        ip.out_v           = scratch_v_;
        ip.out_k_taps      = scratch_k_taps_;
        ip.out_v_taps      = scratch_v_taps_;
        ip.num_rows        = total_rows;
        ip.is_full_layer   = lw.is_full_layer;
        ip.split_sensitive = lw.split_sensitive;
        ip.exact_rows      = batch_exact;
        kernels_.encode_in_proj(stream_, ip);
        if (can_fuse_aux) {
            struct DsbInProjAuxParamsHost { uint32_t R, D, flags, pad; };
            uint32_t aflags = (has_taps ? 1u : 0u);
            if (lw.wr_du.scales.size >= static_cast<uint64_t>(kRDim) * 4ULL) aflags |= 2u;
            if (lw.sink_proj.scales.size >= static_cast<uint64_t>(kNumQHeads) * 4ULL) aflags |= 4u;
            if (has_taps && lw.kv_taps.scales.size >= 64ULL * 4ULL) aflags |= 8u;
            DsbInProjAuxParamsHost ap{total_rows, D, aflags, 0u};
            const BufferView auxb[13] = {
                xq, xk, xv,
                lw.wr_du.data, safe_bv(lw.wr_du.scales),
                lw.sink_proj.data, safe_bv(lw.sink_proj.scales),
                has_taps ? lw.kv_taps.data : batch_dummy_.view(),
                has_taps ? safe_bv(lw.kv_taps.scales) : batch_dummy_.view(),
                scratch_r_, scratch_sink_, scratch_k_taps_, scratch_v_taps_,
            };
            const bool use_aux_v012       = use_v012_batch && (total_rows <= 16u) && ((D % 384u) == 0u);
            const bool use_aux_v014_m32   = v014_aux_opt && (total_rows > 16u) && (total_rows <= 64u) && ((D % 192u) == 0u);
            const uint32_t gx_aux         = has_taps ? 30u : 26u;
            const uint32_t gy_aux         = use_aux_v014_m32 ? ((total_rows + 31u) / 32u) : 1u;
            const MetalPipeline& pl_aux = use_aux_v012
                ? pl_v012_inproj_aux_fp8_nax_direct_m16_
                : (use_aux_v014_m32
                    ? pl_v014_inproj_aux_fp8_nax_direct_m32_
                    : ((total_rows <= 16u) ? pl_batch_inproj_aux_fp8_nax_m16_
                                           : ((total_rows <= 32u) ? pl_batch_inproj_aux_fp8_nax_m32_
                                                                  : pl_batch_inproj_aux_fp8_nax_m64_)));
            stream_.dispatch_threadgroups(pl_aux, gx_aux, gy_aux, 1u,
                                          128u, 1u, 1u, auxb, 13u, &ap, sizeof(ap));
        }
        (void)ve;
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
    };

    const bool kProfBatch = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr) && (comp_kernels_ != nullptr);
    const bool kProfEvery = (std::getenv("DYNAMO_PROFILE_BATCH_EVERY") != nullptr) && (comp_kernels_ != nullptr);
    static uint32_t s_prof_b_calls[33] = {};
    double bp_us[8] = {};
    uint32_t bp_disp[8] = {};
    const uint32_t b_key = std::min<uint32_t>(num_streams, 32u);
    if (comp_kernels_ != nullptr) ++s_prof_b_calls[b_key];
    const bool bp_this = kProfEvery || (kProfBatch && (s_prof_b_calls[b_key] == 2u));
    auto bp_flush = [&](int bucket) {
        if (!bp_this) return;
        bp_disp[bucket] += stream_.dispatches_in_current_frame();
        uint64_t pev = 0;
        if (stream_.commit(&pev).ok() && stream_.wait_event(pev).ok()) {
            bp_us[bucket] += stream_.last_gpu_duration_us();
        }
        (void)stream_.begin_frame();
    };
    if (bp_this) bp_flush(0);

    // 48-visit batched pass:
    //   use_fast_batch==true  -> [4, total_rows, D] blocks & [12, 4, total_rows, D] pass_msgs
    //   use_fast_batch==false -> per-stream [4, rcnt, D] blocks fallback (CPU mock / >16 rows)
    const uint64_t seq_blocks_bytes = 4ULL * D * 2ULL;
    const uint64_t seq_msgs_bytes   = static_cast<uint64_t>(core_layers) * 4ULL * D * sizeof(float);
    const uint32_t num_visits = static_cast<uint32_t>(mcfg.visits.size());
    constexpr float kConvScaleStatic = 0.4472135955f; // 1 / sqrt(5)
    bool prelude_saved_inline = false;
    std::array<bool, 4> tap_captured_inline = {false, false, false, false};
    BufferView cur_partial = partial_buf_;
    const BufferView partial_alt = batch_pair_buf_.view(0ULL, batch_bf16_bytes);
    auto alt_partial = [&]() -> BufferView {
        return (cur_partial.gpu_addr == partial_buf_.gpu_addr) ? partial_alt : partial_buf_;
    };
    const uint32_t v013_bm_down = (total_rows <= 4u) ? 1u : 2u;
    const uint32_t v013_base_esplit = (total_rows <= 4u) ? 8u : 4u;
    const bool v013_fuse_down = use_v013_batch;
    const bool v013_precomp   = v013_fuse_down || v014_small_gt || v014_small_cm || v017_r17_down_left;
    for (uint32_t vi = 0; vi < num_visits; ++vi) {
        const VisitScheduleEntry& ve = mcfg.visits[vi];
        const LayerWeights& lw = weights_.layers()[ve.layer_idx];

        if (out_trace) {
            ++out_trace->visits_executed;
            if (ve.is_full) ++out_trace->full_visits_executed;
            else            ++out_trace->local_visits_executed;
        }

        if (ve.is_prelude_save) {
            if (!prelude_saved_inline) {
                stream_.stage_barrier(StageBarrier::DispatchToBlit);
                stream_.copy_buffer(cur_partial, prelude_partial_buf_, batch_bf16_bytes);
                stream_.stage_barrier(StageBarrier::BlitToDispatch);
            }
            if (out_trace) ++out_trace->prelude_saves;
        }
        bool restart_copy_in_prep = false;
        if (ve.is_loop_restart) {
            const bool inline_restart_copy = use_v090_prep && !(do_capture_taps && ve.dspark_tap_slot >= 0);
            if (use_fast_batch) {
                DsbMsgPreParams mp_p{total_rows, D, kSrcEps, 0u};
                if (use_v010_core) {
                    const BufferView mp_b[5] = {
                        blocks_buf_.slice(2ULL * batch_bf16_bytes, batch_bf16_bytes),
                        cur_partial,
                        gw.all_loop_msg_queries,
                        pass_msgs_buf_,
                        batch_msgs_norm_buf_.view(),
                    };
                    stream_.dispatch_threadgroups(pl_v010_msg_pre_norm_288_, 12u, (total_rows + 7u) / 8u, 1u,
                                                  288u, 1u, 1u, mp_b, 5u, &mp_p, sizeof(mp_p));
                    if (v013_precomp) {
                        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                        struct DsbPrecompHMsgParamsHost { uint32_t R, D, G, num_slots; };
                        DsbPrecompHMsgParamsHost hp{total_rows, D, mcfg.dims.gate_rank, core_layers * 4u};
                        const BufferView hpb[3] = {
                            batch_msgs_norm_buf_.view(),
                            batch_ctrl_wr_ptrs_.view(),
                            batch_h_msg_buf_.view(),
                        };
                        stream_.dispatch_threadgroups(pl_v013_batch_precomp_h_msg_,
                                                      (hp.G + 15u) / 16u, hp.num_slots, (total_rows + 15u) / 16u,
                                                      128u, 1u, 1u, hpb, 3u, &hp, sizeof(hp));
                    }
                } else {
                    const BufferView mp_b[4] = {
                        blocks_buf_.slice(2ULL * batch_bf16_bytes, batch_bf16_bytes),
                        cur_partial,
                        gw.all_loop_msg_queries,
                        pass_msgs_buf_,
                    };
                    if (use_v090_prep) {
                        stream_.dispatch_threadgroups(pl_batch_loop_msg_pre_288_, 12u, (total_rows + 7u) / 8u, 1u,
                                                      288u, 1u, 1u, mp_b, 4u, &mp_p, sizeof(mp_p));
                    } else {
                        stream_.dispatch_threadgroups(pl_batch_loop_msg_pre_, 12u, (total_rows + 7u) / 8u, 1u,
                                                      256u, 1u, 1u, mp_b, 4u, &mp_p, sizeof(mp_p));
                    }
                }
            } else {
                for (uint32_t b = 0; b < num_streams; ++b) {
                    const uint32_t roff = row_offsets[b];
                    const uint32_t rcnt = row_counts[b];
                    const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                    LoopMsgPreDispatch mp{};
                    mp.bank0      = b_blocks.slice(2ULL * rcnt * D * 2ULL, rcnt * D * 2ULL);
                    mp.bank1      = cur_partial.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    mp.loop_msg_q = gw.all_loop_msg_queries;
                    mp.out_msgs   = pass_msgs_buf_.slice(roff * seq_msgs_bytes, rcnt * seq_msgs_bytes);
                    mp.num_rows   = rcnt;
                    kernels_.encode_loop_msg_pre(stream_, mp);
                }
            }
            if (inline_restart_copy) {
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                restart_copy_in_prep = true;
            } else {
                stream_.stage_barrier(StageBarrier::AllToAll);
                stream_.copy_buffer(prelude_partial_buf_, partial_buf_, batch_bf16_bytes);
                stream_.stage_barrier(StageBarrier::BlitToDispatch);
                cur_partial = partial_buf_;
            }
            if (out_trace) ++out_trace->loop_restarts;
        }

        // Capture DSpark taps entering visits {5, 23, 41} across all active verify/batch rows!
        if (do_capture_taps && ve.dspark_tap_slot >= 0) {
            const size_t tslot = static_cast<size_t>(ve.dspark_tap_slot);
            if (!tap_captured_inline[tslot]) {
                stream_.stage_barrier(StageBarrier::DispatchToBlit);
                stream_.copy_buffer(cur_partial, tap_bufs_[ve.dspark_tap_slot], batch_bf16_bytes);
                stream_.stage_barrier(StageBarrier::BlitToDispatch);
            }
            if (out_trace) {
                ++out_trace->dspark_taps_exported;
                out_trace->tap_visit_ids[tslot] = ve.visit_idx;
            }
        }

        const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;

        // Step 1: Prep attention inputs (v00, v18, v30) + Batched in_proj across all rows!
        if (ve.layer_idx == 0u || ve.is_loop_restart) {
            if (ve.layer_idx == 0u && has_embed_pipeline_) {
                if (!l0_norm_done) {
                    RmsNormParamsLocal np{total_rows, D, mcfg.dims.rms_norm_eps, 0};
                    const BufferView nbufs[3] = {cur_partial, lw.attn_norm, scratch_x_q_};
                    stream_.dispatch_threadgroups(pl_rmsnorm_, total_rows, 1, 1, 256, 1, 1,
                                                  nbufs, 3, &np, sizeof(np));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                encode_batch_in_proj(lw, ve, scratch_x_q_, scratch_x_q_, scratch_x_q_);
            } else if (use_fast_batch && ve.is_loop_restart) {
                const uint32_t q_cnt = lw.is_full_layer ? 3u : 1u;
                const BufferView msgs_qkv = pass_msgs_buf_.slice(
                    static_cast<uint64_t>(core_off) * 4ULL * batch_f32_bytes, 3ULL * batch_f32_bytes);
                const BufferView msgs_norm_qkv = use_v010_core
                    ? batch_msgs_norm_buf_.view(static_cast<uint64_t>(core_off) * 4ULL * batch_bf16_bytes, 3ULL * batch_bf16_bytes)
                    : BufferView{};
                static const bool kBatchLoopLegacyR = (std::getenv("DYNAMO_BATCH_LOOP_LEGACY") != nullptr);
                const bool skip_dup_r = use_v090_core && !kBatchLoopLegacyR && (q_cnt == 1u);
                DsbVisitPrepParams vp_p{total_rows, D, ve.num_blocks_entering, q_cnt, kSrcEps,
                                        {skip_dup_r ? 1u : 0u, restart_copy_in_prep ? 1u : 0u, 0u}};
                QuantWeightView down[3]   = {pick_ctrl_down(core_off, 0u, lw),   pick_ctrl_down(core_off, 1u, lw),   pick_ctrl_down(core_off, 2u, lw)};
                QuantWeightView gain[3]   = {pick_ctrl_gain(core_off, 0u, lw),   pick_ctrl_gain(core_off, 1u, lw),   pick_ctrl_gain(core_off, 2u, lw)};
                QuantWeightView forget[3] = {pick_ctrl_forget(core_off, 0u, lw), pick_ctrl_forget(core_off, 1u, lw), pick_ctrl_forget(core_off, 2u, lw)};
                BufferView norm_w[3] = {
                    lw.is_full_layer ? lw.q_norm : lw.attn_norm,
                    lw.is_full_layer ? lw.k_norm : lw.attn_norm,
                    lw.is_full_layer ? lw.v_norm : lw.attn_norm,
                };
                BufferView out_x[3] = {scratch_x_q_, scratch_x_k_, scratch_x_v_};
                const BufferView h_msg_qkv = v013_precomp
                    ? batch_h_msg_buf_.view(static_cast<uint64_t>(core_off) * 4ULL * batch_h_msg_slot_bytes, 3ULL * batch_h_msg_slot_bytes)
                    : BufferView{};
                if (v013_fuse_down || v014_small_gt) {
                    const BufferView vpd[10] = {
                        blocks_buf_,
                        restart_copy_in_prep ? prelude_partial_buf_ : cur_partial,
                        safe_bv((ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{}),
                        safe_bv(down[0].data), safe_bv(down[1].data), safe_bv(down[2].data),
                        h_msg_qkv,
                        batch_dest_buf_.view(),
                        batch_h_bf16_buf_.view(),
                        partial_buf_,
                    };
                    const uint32_t bm_u = v013_fuse_down ? v013_bm_down : 1u;
                    const MetalPipeline& pl_vp = (bm_u == 1u) ? pl_v013_batch_visit_prep_down_m1_
                                                              : pl_v013_batch_visit_prep_down_m2_;
                    stream_.dispatch_threadgroups(pl_vp, (total_rows + bm_u - 1u) / bm_u, 4u,
                                                  3u, 256u, 1u, 1u, vpd, 10u, &vp_p, sizeof(vp_p));
                    if (restart_copy_in_prep) cur_partial = partial_buf_;
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    encode_v013_loop_gf_y(3u, q_cnt, batch_dest_buf_.view(), msgs_qkv,
                                          gain, forget, norm_w, out_x, /*run_norm=*/true);
                } else {
                if (use_v010_core) {
                    const BufferView vps[6] = {
                        blocks_buf_,
                        restart_copy_in_prep ? prelude_partial_buf_ : cur_partial,
                        safe_bv((ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{}),
                        batch_dest_buf_.view(),
                        batch_pair_buf_.view(),
                        partial_buf_,
                    };
                    stream_.dispatch_threadgroups(pl_v010_visit_prep_slim_, total_rows, 1u, 1u, 288u, 1u, 1u,
                                                  vps, 6u, &vp_p, sizeof(vp_p));
                } else if (restart_copy_in_prep) {
                    const BufferView vp_bc[7] = {
                        blocks_buf_,
                        prelude_partial_buf_,
                        safe_bv((ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{}),
                        msgs_qkv,
                        batch_dest_buf_.view(),
                        batch_pair_buf_.view(),
                        partial_buf_,
                    };
                    stream_.dispatch_threadgroups(pl_batch_visit_prep_288_copy_, total_rows, 1u, 1u, 288u, 1u, 1u,
                                                  vp_bc, 7u, &vp_p, sizeof(vp_p));
                } else {
                    const BufferView vp_b[6] = {
                        blocks_buf_,
                        cur_partial,
                        safe_bv((ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{}),
                        msgs_qkv,
                        batch_dest_buf_.view(),
                        batch_pair_buf_.view(),
                    };
                    if (!kBatchV080Legacy && has_batch_visit_prep_288_ && total_rows <= 64u && (D % 4u) == 0u) {
                        stream_.dispatch_threadgroups(pl_batch_visit_prep_288_, total_rows, 1u, 1u, 288u, 1u, 1u,
                                                      vp_b, 6u, &vp_p, sizeof(vp_p));
                    } else {
                        stream_.dispatch_threadgroups(pl_batch_visit_prep_, total_rows, 1u, 1u, 256u, 1u, 1u,
                                                      vp_b, 6u, &vp_p, sizeof(vp_p));
                    }
                }
                if (restart_copy_in_prep) cur_partial = partial_buf_;
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);

                encode_batch_loop_blend(3u, q_cnt, batch_dest_buf_.view(), msgs_qkv,
                                        down, gain, forget, norm_w, out_x,
                                        /*skip_norm=*/false, nullptr,
                                        use_v010_core ? &msgs_norm_qkv : nullptr,
                                        v013_precomp ? &h_msg_qkv : nullptr);
                }

                encode_batch_in_proj(lw, ve, scratch_x_q_, scratch_x_k_, scratch_x_v_);
            } else {
                for (uint32_t b = 0; b < num_streams; ++b) {
                    const uint32_t roff = row_offsets[b];
                    const uint32_t rcnt = row_counts[b];
                    const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                    const BufferView b_msgs_qkv = ve.is_looped
                        ? pass_msgs_buf_.slice(roff * seq_msgs_bytes + static_cast<uint64_t>(core_off) * 4ULL * rcnt * D * sizeof(float),
                                               3ULL * rcnt * D * sizeof(float))
                        : BufferView{};
                    VisitPrepInProjDispatch vp{};
                    vp.blocks   = b_blocks;
                    vp.partial  = partial_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.attn_q   = (ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : BufferView{};
                    vp.msgs_qkv = b_msgs_qkv;
                    if (ve.is_looped) {
                        for (int c = 0; c < 3; ++c) {
                            vp.ctrl_down[c]   = lw.ctrl[c].down;
                            vp.ctrl_gain[c]   = lw.ctrl[c].gain;
                            vp.ctrl_forget[c] = lw.ctrl[c].forget;
                        }
                    }
                    vp.norm_w[0]               = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                    vp.norm_w[1]               = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                    vp.norm_w[2]               = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                    vp.in_proj.x_q             = scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.in_proj.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_.slice(roff * D * 2ULL, rcnt * D * 2ULL) : scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.in_proj.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_.slice(roff * D * 2ULL, rcnt * D * 2ULL) : scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    vp.in_proj.w_unified       = lw.in_proj;
                    vp.in_proj.w_main          = lw.in_proj_main;
                    vp.in_proj.w_r             = lw.wr_du;
                    vp.in_proj.w_sink          = lw.sink_proj;
                    vp.in_proj.w_kv_taps       = lw.kv_taps;
                    vp.in_proj.out_q           = scratch_q_.slice(roff * kQDim * 2ULL, rcnt * kQDim * 2ULL);
                    vp.in_proj.out_r           = scratch_r_.slice(roff * kRDim * 2ULL, rcnt * kRDim * 2ULL);
                    vp.in_proj.out_gate        = scratch_gate_.slice(roff * kQDim * 2ULL, rcnt * kQDim * 2ULL);
                    vp.in_proj.out_sink        = scratch_sink_.slice(roff * kNumQHeads * 2ULL, rcnt * kNumQHeads * 2ULL);
                    vp.in_proj.out_k           = scratch_k_.slice(roff * kKVDim * 2ULL, rcnt * kKVDim * 2ULL);
                    vp.in_proj.out_v           = scratch_v_.slice(roff * kKVDim * 2ULL, rcnt * kKVDim * 2ULL);
                    vp.in_proj.out_k_taps      = scratch_k_taps_.slice(roff * kDynTapDim * 2ULL, rcnt * kDynTapDim * 2ULL);
                    vp.in_proj.out_v_taps      = scratch_v_taps_.slice(roff * kDynTapDim * 2ULL, rcnt * kDynTapDim * 2ULL);
                    vp.in_proj.num_rows        = rcnt;
                    vp.in_proj.is_full_layer   = lw.is_full_layer;
                    vp.in_proj.split_sensitive = lw.split_sensitive;
                    vp.in_proj.exact_rows      = true;
                    vp.visit_idx               = ve.visit_idx;
                    vp.num_blocks              = ve.num_blocks_entering;
                    vp.is_layer0               = (ve.layer_idx == 0u);
                    vp.looped_pass             = ve.is_looped;
                    kernels_.encode_visit_prep_inproj(stream_, vp);
                }
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        } else {
            // Prior visit's ConvNextMixFused already populated contiguous [total_rows, D] in scratch_x_q/k/v!
            const BufferView xk = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
            const BufferView xv = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
            encode_batch_in_proj(lw, ve, scratch_x_q_, xk, xv);
        }
        bp_flush(1);

        // Per-sequence attention (1 batched launch for B=2..16 BF16 or WHT-128/Q8 decode/verify, or per-stream fallback).
        // On M5 Max (40 cores), full visits at L>=8192 with B<=4 only launch 8*B<=32 TGs (num_splits=1) in batched WHT,
        // starving split-K (+20-33 ms); keep all 40 sliding visits batched (1.9x) and route only those 8 full visits to split-K!
        const bool use_batch_attn_v = use_batch_attn &&
            !(batch_is_wht && ve.is_full && num_streams <= 4u && max_pos_b >= 8192u && !kBatchV090Legacy);
        if (use_batch_attn_v) {
            const bool has_hot_v = batch_is_wht && (vi < visit_has_hot_bf16.size()) && (visit_has_hot_bf16[vi] != 0u);
            const BufferView visit_descs = batch_is_wht
                ? batch_attn_wht_descs_.view(static_cast<uint64_t>(vi) * 16ULL * 96ULL, 16ULL * 96ULL)
                : batch_attn_descs_.view(static_cast<uint64_t>(vi) * 16ULL * 64ULL, 16ULL * 64ULL);
            static const bool kNoV012BatchAttnWire = (std::getenv("DYNAMO_NO_V012_BATCH_ATTN_WIRE") != nullptr);
#if DYNAMO_HAS_ATTN_DISPATCHER
            if (!kNoV012BatchAttnWire && comp_kernels_ != nullptr && (!kForceAttnH24 || is_verify || batch_is_wht)) {
                BatchAttnDecodeDispatch bad{};
                bad.q_raw         = scratch_q_;
                bad.r_raw         = scratch_r_;
                bad.gate          = scratch_gate_;
                bad.sink          = scratch_sink_;
                bad.k_raw         = scratch_k_;
                bad.v_raw         = scratch_v_;
                bad.k_taps        = safe_bv(scratch_k_taps_);
                bad.v_taps        = safe_bv(scratch_v_taps_);
                bad.q_l2_scale    = safe_bv(lw.q_l2_clip);
                bad.rel_l2_scale  = safe_bv(lw.rel_l2_clip);
                bad.rel_proj_t    = safe_bv(lw.rel_proj_t);
                bad.k_sconv_w     = safe_bv(lw.k_sconv);
                bad.v_sconv_w     = safe_bv(lw.v_sconv);
                bad.stream_descs  = visit_descs;
                bad.out_gated     = scratch_attn_gated_;
                bad.num_streams   = num_streams;
                bad.max_rcnt      = is_verify ? max_rcnt : 1u;
                bad.ring_capacity = kSlidingWindow + kRingMargin;
                bad.page_tokens   = cfg_.kv_page_tokens;
                bad.kv_dtype      = batch_is_wht ? batch_kv_dtype : KVDtype::BF16;
                bad.is_full_visit = ve.is_full;
                bad.open_verify   = use_open_verify;
                bad.has_hot_bf16  = has_hot_v;
                comp_kernels_->encode_attn_decode_batch(stream_, bad);
            } else
#endif
            {
            struct BatchAttnDecodeParams {
                uint32_t R, H, Hk, Dh, d_rel, E_rel, window, ring_cap, page_tokens, conv_rr, pos0, flags;
                uint32_t kv_dtype, nq_stride, pkv_stride, num_splits, max_vis, tau_floor;
                float    qk_clip, rel_clip, eps, src_eps, scale, cscale, tau_alpha;
                uint32_t split_keys;
                uint32_t pad[2];
                uint32_t ancestor_mask[16];
                uint32_t pos_lane[16];
                uint32_t tree_parent[4];
            };
            BatchAttnDecodeParams ap{};
            ap.R           = num_streams;
            ap.H           = kNumQHeads;
            ap.Hk          = kNumKVHeads;
            ap.Dh          = kHeadDim;
            ap.d_rel       = kDRel;
            ap.E_rel       = kRelExtent;
            ap.window      = ve.is_full ? 0u : kSlidingWindow;
            ap.ring_cap    = kSlidingWindow + kRingMargin;
            ap.page_tokens = cfg_.kv_page_tokens;
            ap.conv_rr     = kSConvHistory + kRingMargin;
            ap.flags       = (ve.is_full ? 1u : 0u) | (use_open_verify ? 2u : 0u) |
                             (!ve.is_full ? 16u : 0u) | (has_hot_v ? 64u : 0u);
            ap.kv_dtype    = batch_is_wht ? static_cast<uint32_t>(batch_kv_dtype) : 0u;
            ap.nq_stride   = kQDim;
            ap.pkv_stride  = kKVDim;
            ap.num_splits  = 1u;
            ap.tau_floor   = kLogScalingNFloor;
            ap.qk_clip     = kQkL2Clip;
            ap.rel_clip    = kRelL2Clip;
            ap.eps         = mcfg.dims.rms_norm_eps;
            ap.src_eps     = kSrcEps;
            ap.scale       = 0.08838834764831845f;
            ap.cscale      = ve.is_full ? (1.0f / 3.0f) : kConvScaleStatic;
            ap.tau_alpha   = kLogScalingAlpha;

            const BufferView abufs[15] = {
                scratch_q_, scratch_r_, scratch_gate_, scratch_sink_,
                scratch_k_, scratch_v_,
                safe_bv(scratch_k_taps_), safe_bv(scratch_v_taps_),
                safe_bv(lw.q_l2_clip), safe_bv(lw.rel_l2_clip), safe_bv(lw.rel_proj_t),
                safe_bv(lw.k_sconv), safe_bv(lw.v_sconv),
                visit_descs,
                scratch_attn_gated_,
            };
            if (batch_is_wht) {
                if (is_verify) {
                    const MetalPipeline& pl_mr = (max_rcnt <= 2u)
                        ? pl_batch_attn_mr2_wht_g3_
                        : ((max_rcnt == 3u)
                            ? (has_batch_attn_mr3_wht_g3_ ? pl_batch_attn_mr3_wht_g3_ : pl_batch_attn_mr4_wht_g3_)
                            : ((max_rcnt == 4u) ? pl_batch_attn_mr4_wht_g3_ : pl_batch_attn_mr6_wht_g3_));
                    stream_.dispatch_threadgroups(pl_mr, kNumKVHeads, 1u, num_streams,
                                                  256u, 1u, 1u, abufs, 15u, &ap, sizeof(ap));
                } else {
                    stream_.dispatch_threadgroups(pl_batch_attn_m1_wht_g3_, kNumKVHeads, 1u, num_streams,
                                                  256u, 1u, 1u, abufs, 15u, &ap, sizeof(ap));
                }
            } else if (is_verify) {
                const MetalPipeline& pl_mr = (max_rcnt <= 2u)
                    ? pl_batch_attn_mr2_g3_
                    : ((max_rcnt == 3u)
                        ? (has_batch_attn_mr3_g3_ ? pl_batch_attn_mr3_g3_ : pl_batch_attn_mr4_g3_)
                        : ((max_rcnt == 4u) ? pl_batch_attn_mr4_g3_ : pl_batch_attn_mr6_g3_));
                stream_.dispatch_threadgroups(pl_mr, kNumKVHeads, 1u, num_streams,
                                              256u, 1u, 1u, abufs, 15u, &ap, sizeof(ap));
            } else if (has_batch_attn_g3_ && !kForceAttnH24) {
                stream_.dispatch_threadgroups(pl_batch_attn_m1_g3_, kNumKVHeads, 1u, num_streams,
                                              256u, 1u, 1u, abufs, 15u, &ap, sizeof(ap));
            } else {
                stream_.dispatch_threadgroups(pl_batch_attn_m1_h24_, kNumQHeads, 1u, num_streams,
                                              256u, 1u, 1u, abufs, 15u, &ap, sizeof(ap));
            }
            }
        } else {
        const uint64_t split_per_row = is_verify ? (scratch_split_kv_.size / std::max<uint32_t>(total_rows, 1u)) : split_kv_per_seq_;
        for (uint32_t b = 0; b < num_streams; ++b) {
            const uint32_t roff = row_offsets[b];
            const uint32_t rcnt = row_counts[b];
            const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx);
            const uint64_t split_bytes = is_verify
                ? ((static_cast<uint64_t>(rcnt) * split_per_row) & ~(kDynamoTensorAlign - 1ULL))
                : split_kv_per_seq_;
            const uint64_t split_off = is_verify
                ? ((static_cast<uint64_t>(roff) * split_per_row) & ~(kDynamoTensorAlign - 1ULL))
                : (static_cast<uint64_t>(b) * split_kv_per_seq_);
            AttnDecodeFusedDispatch ad{};
            ad.q_raw            = scratch_q_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
            ad.r_raw            = scratch_r_.slice(static_cast<uint64_t>(roff) * kRDim * 2ULL, static_cast<uint64_t>(rcnt) * kRDim * 2ULL);
            ad.gate             = scratch_gate_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
            ad.sink             = scratch_sink_.slice(static_cast<uint64_t>(roff) * kNumQHeads * 2ULL, static_cast<uint64_t>(rcnt) * kNumQHeads * 2ULL);
            ad.k_raw            = scratch_k_.slice(static_cast<uint64_t>(roff) * kKVDim * 2ULL, static_cast<uint64_t>(rcnt) * kKVDim * 2ULL);
            ad.v_raw            = scratch_v_.slice(static_cast<uint64_t>(roff) * kKVDim * 2ULL, static_cast<uint64_t>(rcnt) * kKVDim * 2ULL);
            ad.k_taps           = scratch_k_taps_.slice(static_cast<uint64_t>(roff) * kDynTapDim * 2ULL, static_cast<uint64_t>(rcnt) * kDynTapDim * 2ULL);
            ad.v_taps           = scratch_v_taps_.slice(static_cast<uint64_t>(roff) * kDynTapDim * 2ULL, static_cast<uint64_t>(rcnt) * kDynTapDim * 2ULL);
            ad.q_l2_scale       = lw.q_l2_clip;
            ad.rel_l2_scale     = lw.rel_l2_clip;
            ad.rel_proj_t       = lw.rel_proj_t;
            ad.k_sconv_w        = lw.k_sconv;
            ad.v_sconv_w        = lw.v_sconv;
            ad.conv_ring_k      = kv.conv_ring_k;
            ad.conv_ring_v      = kv.conv_ring_v;
            ad.kv_cache_k       = kv.kv_cache_k;
            ad.kv_cache_v       = kv.kv_cache_v;
            ad.kv_scales_k      = kv.kv_scales_k;
            ad.kv_scales_v      = kv.kv_scales_v;
            ad.kv_hot_bf16      = kv.kv_hot_bf16;
            ad.page_table       = kv.page_table;
            ad.out_gated        = scratch_attn_gated_.slice(static_cast<uint64_t>(roff) * kQDim * 2ULL, static_cast<uint64_t>(rcnt) * kQDim * 2ULL);
            ad.scratch_split_kv = scratch_split_kv_.slice(split_off, split_bytes);
            ad.visit_idx        = ve.visit_idx;
            ad.pos0             = positions[b];
            ad.num_rows         = rcnt;
            ad.ring_capacity    = kSlidingWindow + kRingMargin;
            ad.page_tokens      = cfg_.kv_page_tokens;
            ad.kv_dtype         = slots[b]->kv_dtype;
            ad.is_full_visit    = ve.is_full;
            ad.open_verify      = use_open_verify;
            ad.exact_rows       = is_verify ? true : batch_exact;
            kernels_.encode_attn_decode_fused(stream_, ad);
            if (is_verify && rcnt > 1u && positions[b] > 8192u && (b + 1u < num_streams)) {
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }
        }
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        bp_flush(2);

        // Batched wo_ud across all rows
        {
            WoProjDispatch wo{};
            wo.attn_out   = scratch_attn_gated_;
            wo.w_o        = lw.wo_ud;
            wo.out_proj   = scratch_attn_proj_;
            wo.num_rows   = total_rows;
            wo.fuse_gate  = false;
            wo.exact_rows = batch_exact;
            kernels_.encode_wo_proj(stream_, wo);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        bp_flush(3);

        // Batched attn_sconv + MLP AttnRes + (LoopBlend if looped) + Batched Router + UnionTable!
        if (use_fast_batch) {
            const BufferView msg_mlp = ve.is_looped
                ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * batch_f32_bytes, batch_f32_bytes)
                : BufferView{};
            const BufferView msg_norm_mlp = (ve.is_looped && use_v010_core)
                ? batch_msgs_norm_buf_.view((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * batch_bf16_bytes, batch_bf16_bytes)
                : BufferView{};
            DsbBatchVisitParams vp{};
            for (uint32_t b = 0; b < 64u; ++b) vp.pos[b] = (b < total_rows) ? flat_pos[b] : 0u;
            vp.B        = total_rows;
            vp.D        = D;
            vp.N_blocks = ve.num_blocks_entering;
            vp.Rr       = kSConvHistory + 16u;
            vp.flags    = 1u | (ve.is_block_first ? 2u : 0u) | (ve.is_looped ? 4u : 0u) | (is_verify ? 256u : 0u);
            vp.Q        = 1u;
            vp.next_nb  = 0u;
            vp.cscale   = kConvScaleStatic;
            vp.eps      = mcfg.dims.rms_norm_eps;
            vp.src_eps  = kSrcEps;
            for (uint32_t w = 0u; w < 8u; ++w) {
                vp.spec_stream_bits[w] = spec_stream_bits[w];
                vp.spec_local_bits[w]  = spec_local_bits[w];
            }

            DsbRouteParams rp{};
            rp.B           = total_rows;
            rp.D           = D;
            rp.E           = mcfg.dims.num_experts;
            rp.K_top       = mcfg.dims.top_k_experts;
            rp.grid_y_w13  = (kW13Rows + 31u) / 32u;
            rp.grid_y_w2   = (D + 15u) / 16u;
            rp.route_scale = mcfg.dims.route_scale;

            const bool v013_want_base_1disp = use_v013_batch && !ve.is_looped && (rp.E == 128u) && (rp.K_top == 8u);
            const bool v014_want_base_1disp = v014_base_opt  && !ve.is_looped && (rp.E == 128u) && (rp.K_top == 8u);
            if ((use_v013_batch && (ve.is_looped || v013_want_base_1disp)) ||
                (v014_small_gt && ve.is_looped) ||
                v014_want_base_1disp) {
                if (ve.is_looped) {
                    const QuantWeightView& qd_mlp = pick_ctrl_down(core_off, 3u, lw);
                    const QuantWeightView& qg_mlp = pick_ctrl_gain(core_off, 3u, lw);
                    const QuantWeightView& qf_mlp = pick_ctrl_forget(core_off, 3u, lw);
                    const BufferView h_msg_mlp = batch_h_msg_buf_.view(
                        (static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * batch_h_msg_slot_bytes,
                        batch_h_msg_slot_bytes);
                    uint32_t fused_ntx = (D + 63u) / 64u;
                    const BufferView mrd[11] = {
                        scratch_attn_proj_, lw.attn_sconv, blocks_buf_, cur_partial,
                        gw.mlp_queries[ve.layer_idx], safe_bv(qd_mlp.data), h_msg_mlp,
                        scratch_attn_conv_, batch_dest_buf_.view(), batch_h_bf16_buf_.view(),
                        batch_conv_attn_ptrs_.view(static_cast<uint64_t>(vi) * 256ULL, 256ULL),
                    };
                    const uint32_t bm_u = use_v013_batch ? v013_bm_down : 1u;
                    const MetalPipeline& pl_mrd = (bm_u == 1u) ? pl_v013_batch_mix_route_down_m1_
                                                               : pl_v013_batch_mix_route_down_m2_;
                    stream_.dispatch_threadgroups(pl_mrd, (total_rows + bm_u - 1u) / bm_u,
                                                  4u, 1u, 256u, 1u, 1u, mrd, 11u, &vp, sizeof(vp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    encode_v013_loop_gf_y(1u, 1u, batch_dest_buf_.view(), msg_mlp,
                                          &qg_mlp, &qf_mlp, nullptr, nullptr, /*run_norm=*/false, &fused_ntx);

                    struct DsbRouteNormParamsHost {
                        uint32_t B, D, E, K_top, ntx, sk;
                        float    eps;
                        uint32_t pad;
                    };
                    constexpr uint32_t sk_l = 6u;
                    DsbRouteNormParamsHost rnp{total_rows, D, rp.E, rp.K_top, fused_ntx, sk_l,
                                               mcfg.dims.rms_norm_eps, 0u};
                    const BufferView fnrb[6] = {
                        batch_y_ws_.view(), batch_ss_ws_.view(), lw.mlp_norm, lw.router_w,
                        scratch_mlp_in_, batch_route_logits_.view(),
                    };
                    if (total_rows <= 16u && ((D % (6u * 96u)) == 0u)) {
                        stream_.dispatch_threadgroups(pl_v012_loop_norm_route_bn16_sk_m16_, (rp.E + 15u) / 16u, sk_l, 1u,
                                                      128u, 1u, 1u, fnrb, 6u, &rnp, sizeof(rnp));
                    } else {
                        stream_.dispatch_threadgroups(pl_v010_loop_norm_route_bn16_sk_z_,
                                                      (rp.E + 15u) / 16u, sk_l, (total_rows + 15u) / 16u,
                                                      128u, 1u, 1u, fnrb, 6u, &rnp, sizeof(rnp));
                    }
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    rp.pad = sk_l;
                    const BufferView tkb[4] = {
                        batch_route_logits_.view(), lw.router_bias, scratch_expert_ids_, scratch_expert_wts_,
                    };
                    stream_.dispatch_threadgroups(pl_batch_topk_sk_nowrite_, total_rows, 1u, 1u, 32u, 1u, 1u,
                                                  tkb, 4u, &rp, sizeof(rp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                } else {
                    std::memcpy(&vp.next_nb, &rp.route_scale, sizeof(uint32_t));
                    const uint32_t bm_base  = use_v013_batch ? ((total_rows <= 4u) ? 1u : 2u) : 1u;
                    const uint32_t esp_base = use_v013_batch ? v013_base_esplit : 4u;
                    const BufferView mr1[15] = {
                        scratch_attn_proj_, lw.attn_sconv, blocks_buf_, cur_partial,
                        gw.mlp_queries[ve.layer_idx], lw.mlp_norm, lw.router_w, lw.router_bias,
                        scratch_attn_conv_, scratch_mlp_in_, scratch_expert_ids_, scratch_expert_wts_,
                        batch_route_logits_.view(), batch_ctr_.view(512ULL, 256ULL),
                        batch_conv_attn_ptrs_.view(static_cast<uint64_t>(vi) * 256ULL, 256ULL),
                    };
                    const MetalPipeline& pl_b1 = (bm_base == 1u) ? pl_v013_batch_mix_route_base_1disp_m1_
                                                                 : pl_v013_batch_mix_route_base_1disp_m2_;
                    stream_.dispatch_threadgroups(pl_b1, (total_rows + bm_base - 1u) / bm_base,
                                                  esp_base, 1u, 256u, 1u, 1u, mr1, 15u, &vp, sizeof(vp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }
            } else {
            if (use_v010_core) {
                const BufferView mrs[11] = {
                    scratch_attn_proj_, lw.attn_sconv, blocks_buf_, cur_partial,
                    gw.mlp_queries[ve.layer_idx], lw.mlp_norm,
                    scratch_attn_conv_, scratch_mlp_in_,
                    batch_dest_buf_.view(), batch_pair_buf_.view(),
                    batch_conv_attn_ptrs_.view(static_cast<uint64_t>(vi) * 256ULL, 256ULL),
                };
                stream_.dispatch_threadgroups(v016_r17_mix_u4 ? pl_v016_mix_route_part_slim_u4_ : pl_v010_mix_route_part_slim_,
                                              total_rows, 1u, 1u, 288u, 1u, 1u,
                                              mrs, 11u, &vp, sizeof(vp));
            } else {
                BufferView mrb[27];
                mrb[0]  = scratch_attn_proj_;
                mrb[1]  = lw.attn_sconv;
                mrb[2]  = blocks_buf_;
                mrb[3]  = cur_partial;
                mrb[4]  = gw.mlp_queries[ve.layer_idx];
                mrb[5]  = lw.mlp_norm;
                mrb[6]  = safe_bv(msg_mlp);
                mrb[7]  = scratch_attn_conv_;
                mrb[8]  = scratch_mlp_in_;
                mrb[9]  = batch_dest_buf_.view();
                mrb[10] = batch_pair_buf_.view();
                for (uint32_t b = 0; b < 16u; ++b) {
                    mrb[11u + b] = (b < num_streams)
                        ? (cached_conv_rings
                               ? batch_conv_attn_views_[static_cast<size_t>(vi) * 16u + b]
                               : resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx).conv_ring_attn)
                        : batch_dummy_.view();
                }
                stream_.dispatch_threadgroups(pl_batch_mix_route_part_, total_rows, 1u, 1u, 288u, 1u, 1u,
                                              mrb, 27u, &vp, sizeof(vp));
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);

            static const bool kNoBatchRouteSplit = (std::getenv("DYNAMO_NO_BATCH_ROUTE_SPLIT") != nullptr);
            static const bool kBatchRouteLegacy  = (std::getenv("DYNAMO_BATCH_ROUTE_LEGACY") != nullptr);
            const bool use_v090_route = use_v090_core && !kBatchRouteLegacy;
            if (use_v090_route) {
                const bool use_v010_loop_z = use_v010_core && ve.is_looped && ((D % (6u * 128u)) == 0u);
                const bool use_fused_loop_bn32 = !use_v010_loop_z && ve.is_looped && ((total_rows <= 16u) || kV090ForceLoopBn32);
                if (use_v010_loop_z) {
                    // v0.10.0 Z-tiled NAX fused `loop_norm + route`
                    constexpr uint32_t sk_l = 6u;
                    uint32_t fused_ntx = (D + 63u) / 64u;
                    const BufferView h_msg_mlp_v016 = v013_precomp
                        ? batch_h_msg_buf_.view((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * batch_h_msg_slot_bytes,
                                                batch_h_msg_slot_bytes)
                        : BufferView{};
                    encode_batch_loop_blend(1u, 1u, batch_dest_buf_.view(), msg_mlp,
                                            &pick_ctrl_down(core_off, 3u, lw),
                                            &pick_ctrl_gain(core_off, 3u, lw),
                                            &pick_ctrl_forget(core_off, 3u, lw),
                                            &lw.mlp_norm, &scratch_mlp_in_,
                                            /*skip_norm=*/true, &fused_ntx, &msg_norm_mlp,
                                            v013_precomp ? &h_msg_mlp_v016 : nullptr);
                    struct DsbRouteNormParamsHost {
                        uint32_t B, D, E, K_top, ntx, sk;
                        float    eps;
                        uint32_t pad;
                    };
                    DsbRouteNormParamsHost rnp{total_rows, D, rp.E, rp.K_top, fused_ntx, sk_l,
                                               mcfg.dims.rms_norm_eps, 0u};
                    const BufferView fnrb[6] = {
                        batch_y_ws_.view(), batch_ss_ws_.view(), lw.mlp_norm, lw.router_w,
                        scratch_mlp_in_, batch_route_logits_.view(),
                    };
                    if (use_v012_batch && (total_rows <= 16u) && ((D % (6u * 96u)) == 0u)) {
                        stream_.dispatch_threadgroups(pl_v012_loop_norm_route_bn16_sk_m16_, (rp.E + 15u) / 16u, sk_l, 1u,
                                                      128u, 1u, 1u, fnrb, 6u, &rnp, sizeof(rnp));
                    } else {
                        stream_.dispatch_threadgroups(pl_v010_loop_norm_route_bn16_sk_z_,
                                                      (rp.E + 15u) / 16u, sk_l, (total_rows + 15u) / 16u,
                                                      128u, 1u, 1u, fnrb, 6u, &rnp, sizeof(rnp));
                    }
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    rp.pad = sk_l;
                    const BufferView tkb[4] = {
                        batch_route_logits_.view(), lw.router_bias, scratch_expert_ids_, scratch_expert_wts_,
                    };
                    stream_.dispatch_threadgroups(pl_batch_topk_sk_nowrite_,
                                                  total_rows, 1u, 1u, 32u, 1u, 1u,
                                                  tkb, 4u, &rp, sizeof(rp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                } else if (use_fused_loop_bn32) {
                    const uint32_t sk_l = (total_rows <= 16u)
                        ? (((D % (6u * 128u)) == 0u) ? 6u : 4u)
                        : ((!kV090RouteSk6 && ((D % (9u * 128u)) == 0u)) ? 9u : (((D % (6u * 128u)) == 0u) ? 6u : 4u));
                    uint32_t fused_ntx = (D + 63u) / 64u;
                    encode_batch_loop_blend(1u, 1u, batch_dest_buf_.view(), msg_mlp,
                                            &lw.ctrl[3].down, &lw.ctrl[3].gain, &lw.ctrl[3].forget,
                                            &lw.mlp_norm, &scratch_mlp_in_,
                                            /*skip_norm=*/true, &fused_ntx);
                    struct DsbRouteNormParamsHost {
                        uint32_t B, D, E, K_top, ntx, sk;
                        float    eps;
                        uint32_t pad;
                    };
                    DsbRouteNormParamsHost rnp{total_rows, D, rp.E, rp.K_top, fused_ntx, sk_l,
                                               mcfg.dims.rms_norm_eps, 0u};
                    const BufferView fnrb[6] = {
                        batch_y_ws_.view(), batch_ss_ws_.view(), lw.mlp_norm, lw.router_w,
                        scratch_mlp_in_, batch_route_logits_.view(),
                    };
                    const MetalPipeline& pl_fnr = (total_rows <= 16u) ? pl_batch_loop_norm_route_bn32_sk_m16_
                                                : ((total_rows <= 32u) ? pl_batch_loop_norm_route_bn32_sk_m32_
                                                                       : pl_batch_loop_norm_route_bn32_sk_m64_);
                    stream_.dispatch_threadgroups(pl_fnr, (rp.E + 31u) / 32u, sk_l, 1u, 128u, 1u, 1u,
                                                  fnrb, 6u, &rnp, sizeof(rnp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    rp.pad = sk_l;
                    const BufferView tkb[4] = {
                        batch_route_logits_.view(), lw.router_bias, scratch_expert_ids_, scratch_expert_wts_,
                    };
                    stream_.dispatch_threadgroups(pl_batch_topk_sk_nowrite_, total_rows, 1u, 1u, 32u, 1u, 1u,
                                                  tkb, 4u, &rp, sizeof(rp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                } else {
                    if (ve.is_looped) {
                        encode_batch_loop_blend(1u, 1u, batch_dest_buf_.view(), msg_mlp,
                                                &lw.ctrl[3].down, &lw.ctrl[3].gain, &lw.ctrl[3].forget,
                                                &lw.mlp_norm, &scratch_mlp_in_);
                    }
                    const bool use_bn16 = !kV090BaseBn32 || (total_rows > 32u);
                    const uint32_t sk_b = use_bn16
                        ? (((D % (6u * 32u)) == 0u) ? 6u : 4u)
                        : ((!kV090RouteSk6 && ((D % (9u * 128u)) == 0u)) ? 9u : (((D % (6u * 128u)) == 0u) ? 6u : 4u));
                    rp.pad = sk_b;
                    const BufferView rlb[3] = {
                        scratch_mlp_in_, lw.router_w, batch_route_logits_.view(),
                    };
                    const MetalPipeline& pl_rl = use_bn16
                        ? ((total_rows <= 16u) ? pl_batch_route_nax_sk_m16_
                                               : ((total_rows <= 32u) ? pl_batch_route_nax_sk_m32_
                                                                      : pl_batch_route_nax_sk_m64_))
                        : ((total_rows <= 16u) ? pl_batch_route_bn32_sk_m16_
                                               : ((total_rows <= 32u) ? pl_batch_route_bn32_sk_m32_
                                                                      : pl_batch_route_bn32_sk_m64_));
                    stream_.dispatch_threadgroups(pl_rl, use_bn16 ? ((rp.E + 15u) / 16u) : ((rp.E + 31u) / 32u),
                                                  sk_b, 1u, 128u, 1u, 1u, rlb, 3u, &rp, sizeof(rp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                    const BufferView tkb[4] = {
                        batch_route_logits_.view(), lw.router_bias, scratch_expert_ids_, scratch_expert_wts_,
                    };
                    stream_.dispatch_threadgroups(pl_batch_topk_sk_nowrite_,
                                                  total_rows, 1u, 1u, 32u, 1u, 1u,
                                                  tkb, 4u, &rp, sizeof(rp));
                    stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                }
            } else {
            // Fused DB `loop_norm + route_nax_sk_m16` wins 1.12-1.26x AND saves -24 disp at R=4..16!
            // At R>16, hardware-pipelined `dynamic_length_v<int>` `route_nax_sk` beats manual K-loop.
            const bool fuse_loop_norm_route = ve.is_looped && !kBatchV080Legacy && !kBatchRouteLegacy &&
                                              has_batch_v080_opt_ &&
                                              (total_rows >= 4u && total_rows <= 16u) &&
                                              (mcfg.dims.gate_rank == 64u) && ((D % 64u) == 0u) && (rp.E <= 128u);
            if (fuse_loop_norm_route) {
                uint32_t fused_ntx = (D + 63u) / 64u;
                encode_batch_loop_blend(1u, 1u, batch_dest_buf_.view(), msg_mlp,
                                        &lw.ctrl[3].down, &lw.ctrl[3].gain, &lw.ctrl[3].forget,
                                        &lw.mlp_norm, &scratch_mlp_in_,
                                        /*skip_norm=*/true, &fused_ntx);
                const uint32_t sk = ((D % (6u * 64u)) == 0u) ? 6u : 4u;
                struct DsbRouteNormParamsHost {
                    uint32_t B, D, E, K_top, ntx, sk;
                    float    eps;
                    uint32_t pad;
                };
                DsbRouteNormParamsHost rnp{total_rows, D, rp.E, rp.K_top, fused_ntx, sk, mcfg.dims.rms_norm_eps, 0u};
                const BufferView fnrb[6] = {
                    batch_y_ws_.view(), batch_ss_ws_.view(), lw.mlp_norm, lw.router_w,
                    scratch_mlp_in_, batch_route_logits_.view(),
                };
                stream_.dispatch_threadgroups(pl_batch_loop_norm_route_nax_sk_m16_, (rp.E + 15u) / 16u, sk, 1u, 128u, 1u, 1u,
                                              fnrb, 6u, &rnp, sizeof(rnp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                rp.pad = sk;
                const BufferView tkb[4] = {
                    batch_route_logits_.view(), lw.router_bias, scratch_expert_ids_, scratch_expert_wts_,
                };
                stream_.dispatch_threadgroups(pl_batch_topk_sk_, total_rows, 1u, 1u, 32u, 1u, 1u,
                                              tkb, 4u, &rp, sizeof(rp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
            if (ve.is_looped) {
                encode_batch_loop_blend(1u, 1u, batch_dest_buf_.view(), msg_mlp,
                                        &lw.ctrl[3].down, &lw.ctrl[3].gain, &lw.ctrl[3].forget,
                                        &lw.mlp_norm, &scratch_mlp_in_);
            }
            const bool use_nax_route = !kBatchRouteLegacy && has_batch_route_nax_ &&
                                       (total_rows >= ((!kBatchV080Legacy) ? 8u : 12u) && total_rows <= 64u) &&
                                       ((D % 32u) == 0u) && (rp.E <= 128u);
            if (use_nax_route) {
                const uint32_t sk = ((D % (6u * 32u)) == 0u) ? 6u : 4u;
                rp.pad = sk;
                const MetalPipeline& pl_rl = (total_rows <= 16u) ? pl_batch_route_nax_sk_m16_
                                           : ((total_rows <= 32u) ? pl_batch_route_nax_sk_m32_
                                                                  : pl_batch_route_nax_sk_m64_);
                const BufferView rlb[3] = {
                    scratch_mlp_in_, lw.router_w, batch_route_logits_.view(),
                };
                stream_.dispatch_threadgroups(pl_rl, (rp.E + 15u) / 16u, sk, 1u, 128u, 1u, 1u,
                                              rlb, 3u, &rp, sizeof(rp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tkb[4] = {
                    batch_route_logits_.view(), lw.router_bias, scratch_expert_ids_, scratch_expert_wts_,
                };
                stream_.dispatch_threadgroups(pl_batch_topk_sk_, total_rows, 1u, 1u, 32u, 1u, 1u,
                                              tkb, 4u, &rp, sizeof(rp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            } else if (has_batch_route_split_ && (total_rows > 16u || (!kNoBatchRouteSplit && total_rows >= 4u))) {
                const BufferView rlb[3] = {
                    scratch_mlp_in_, lw.router_w, batch_route_logits_.view(),
                };
                stream_.dispatch_threadgroups(pl_batch_route_logits_nc_, rp.E, 1u, 1u, 128u, 1u, 1u,
                                              rlb, 3u, &rp, sizeof(rp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tkb[4] = {
                    batch_route_logits_.view(), lw.router_bias, scratch_expert_ids_, scratch_expert_wts_,
                };
                stream_.dispatch_threadgroups(pl_batch_topk_only_, total_rows, 1u, 1u, 32u, 1u, 1u,
                                              tkb, 4u, &rp, sizeof(rp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
                const BufferView rb[9] = {
                    scratch_mlp_in_, lw.router_w, lw.router_bias,
                    scratch_expert_ids_, scratch_expert_wts_,
                    scratch_union_table_, scratch_indirect_grid_,
                    batch_route_logits_.view(), batch_ctr_.view(64ULL, 4ULL),
                };
                stream_.dispatch_threadgroups(pl_batch_route_union_, (rp.E + 3u) / 4u, 1u, 1u, 128u, 1u, 1u,
                                              rb, 9u, &rp, sizeof(rp));
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            }
            }
            }
        } else {
            for (uint32_t b = 0; b < num_streams; ++b) {
                const uint32_t roff = row_offsets[b];
                const uint32_t rcnt = row_counts[b];
                const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx);
                const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                const BufferView b_msg_mlp = ve.is_looped
                    ? pass_msgs_buf_.slice(roff * seq_msgs_bytes + (static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * rcnt * D * sizeof(float),
                                           rcnt * D * sizeof(float))
                    : BufferView{};
                MixRouteFusedDispatch mr{};
                mr.attn_proj      = scratch_attn_proj_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.attn_sconv_w   = lw.attn_sconv;
                mr.attn_conv_ring = kv.conv_ring_attn;
                mr.blocks         = b_blocks;
                mr.partial        = partial_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.mlp_query      = gw.mlp_queries[ve.layer_idx];
                mr.msg_mlp        = b_msg_mlp;
                if (ve.is_looped) {
                    mr.ctrl_down   = lw.ctrl[3].down;
                    mr.ctrl_gain   = lw.ctrl[3].gain;
                    mr.ctrl_forget = lw.ctrl[3].forget;
                }
                mr.mlp_norm_w     = lw.mlp_norm;
                mr.router_w       = lw.router_w;
                mr.router_bias    = lw.router_bias;
                mr.out_attn_conv  = scratch_attn_conv_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.out_mlp_in     = scratch_mlp_in_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                mr.out_expert_ids = scratch_expert_ids_.slice(roff * kTopKExperts * sizeof(int32_t), rcnt * kTopKExperts * sizeof(int32_t));
                mr.out_expert_wts = scratch_expert_wts_.slice(roff * kTopKExperts * sizeof(float), rcnt * kTopKExperts * sizeof(float));
                mr.num_blocks     = ve.num_blocks_entering;
                mr.num_rows       = rcnt;
                mr.pos0           = positions[b];
                mr.is_block_first = ve.is_block_first;
                mr.looped_pass    = ve.is_looped;
                mr.exact_rows     = true;
                kernels_.encode_mix_route_fused(stream_, mr);
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        // Batched MoE across all rows (expert union / NAX GEMM amortizes expert weights!)
        bp_flush(4);
        {
            MoeExpertDispatch moe{};
            moe.mlp_in         = scratch_mlp_in_;
            moe.expert_ids     = scratch_expert_ids_;
            moe.expert_wts     = scratch_expert_wts_;
            moe.w13            = lw.w13;
            moe.w2             = lw.w2;
            moe.scratch_union  = scratch_union_table_;
            moe.scratch_mid    = scratch_moe_mid_;
            moe.scratch_half_x = scratch_half_x_;
            moe.out_moe        = scratch_moe_out_;
            moe.num_rows       = total_rows;
            moe.exact_rows     = batch_exact;
            kernels_.encode_moe(stream_, moe);
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        bp_flush(5);

        // Batched mlp_sconv + block residual update + next-visit AttnRes/norm (+ LoopBlend on looped next)
        const bool is_last = (vi + 1u == num_visits);
        const bool next_is_restart = !is_last && mcfg.visits[vi + 1u].is_loop_restart;
        if (use_fast_batch) {
            const bool next_is_looped = !is_last && !next_is_restart && mcfg.visits[vi + 1u].is_looped;
            const uint32_t next_q = is_last ? 1u
                : (next_is_restart ? 0u : (weights_.layers()[mcfg.visits[vi + 1u].layer_idx].is_full_layer ? 3u : 1u));
            DsbBatchVisitParams cp{};
            for (uint32_t b = 0; b < 64u; ++b) cp.pos[b] = (b < total_rows) ? flat_pos[b] : 0u;
            cp.B        = total_rows;
            cp.D        = D;
            cp.N_blocks = ve.num_blocks_entering;
            cp.Rr       = kSConvHistory + 16u;
            cp.flags    = 1u | (ve.is_block_first ? 4u : 0u) | (next_is_looped ? 128u : 0u) | (is_verify ? 256u : 0u);
            cp.Q        = next_q;
            cp.next_nb  = ve.num_blocks_entering + (ve.is_block_first ? 1u : 0u);
            cp.cscale   = kConvScaleStatic;
            cp.eps      = mcfg.dims.rms_norm_eps;
            cp.src_eps  = kSrcEps;
            for (uint32_t w = 0u; w < 8u; ++w) {
                cp.spec_stream_bits[w] = spec_stream_bits[w];
                cp.spec_local_bits[w]  = spec_local_bits[w];
            }

            BufferView cmb[30];
            cmb[0] = scratch_moe_out_;
            cmb[1] = lw.mlp_sconv;
            cmb[2] = scratch_attn_conv_;
            cmb[3] = blocks_buf_;
            cmb[4] = cur_partial;
            if (is_last) {
                cmb[5]  = gw.output_query;
                cmb[6]  = gw.norm;
                cmb[7]  = batch_dummy_.view();
                cmb[8]  = batch_dummy_.view();
                cmb[9]  = h_final_buf_;
                cmb[10] = batch_dummy_.view();
                cmb[11] = batch_dummy_.view();
            } else if (next_is_restart) {
                cmb[5] = batch_dummy_.view();
                for (int k = 6; k <= 11; ++k) cmb[k] = batch_dummy_.view();
            } else if (next_is_looped) {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                cmb[5]  = gw.attn_queries[nve.layer_idx - 1u];
                cmb[6]  = pass_msgs_buf_.slice(static_cast<uint64_t>(nc) * 4ULL * batch_f32_bytes, 3ULL * batch_f32_bytes);
                cmb[7]  = batch_dest_buf_.view();
                cmb[8]  = batch_pair_buf_.view();
                cmb[9]  = batch_dummy_.view();
                cmb[10] = batch_dummy_.view();
                cmb[11] = batch_dummy_.view();
            } else {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                cmb[5]  = gw.attn_queries[nve.layer_idx - 1u];
                cmb[6]  = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                cmb[7]  = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                cmb[8]  = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                cmb[9]  = scratch_x_q_;
                cmb[10] = scratch_x_k_;
                cmb[11] = scratch_x_v_;
            }
            for (uint32_t b = 0; b < 16u; ++b) {
                cmb[12u + b] = (b < num_streams)
                    ? (cached_conv_rings
                           ? batch_conv_mlp_views_[static_cast<size_t>(vi) * 16u + b]
                           : resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx).conv_ring_mlp)
                    : batch_dummy_.view();
            }
            static const bool kBatchConvmixFast = (std::getenv("DYNAMO_BATCH_CONVMIX_FAST") != nullptr);
            static const bool kBatchLoopLegacyC = (std::getenv("DYNAMO_BATCH_LOOP_LEGACY") != nullptr);
            bool v013_handled_tail = false;
            if ((v013_fuse_down || v014_small_cm) && next_is_looped) {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                const bool want_inline_pre = !is_last && nve.is_prelude_save;
                const int next_tap_slot = (!is_last && do_capture_taps && !nve.is_loop_restart)
                                              ? nve.dspark_tap_slot : -1;
                const bool want_inline_tap_p = (next_tap_slot >= 0);
                if (want_inline_pre)   { cp.flags |= 1024u; prelude_saved_inline = true; }
                if (want_inline_tap_p) { cp.flags |= 2048u; tap_captured_inline[static_cast<size_t>(next_tap_slot)] = true; }
                const BufferView next_msgs_qkv = pass_msgs_buf_.slice(
                    static_cast<uint64_t>(nc) * 4ULL * batch_f32_bytes, 3ULL * batch_f32_bytes);
                const BufferView next_h_msg_qkv = batch_h_msg_buf_.view(
                    static_cast<uint64_t>(nc) * 4ULL * batch_h_msg_slot_bytes, 3ULL * batch_h_msg_slot_bytes);
                QuantWeightView down[3]   = {pick_ctrl_down(nc, 0u, nlw),   pick_ctrl_down(nc, 1u, nlw),   pick_ctrl_down(nc, 2u, nlw)};
                QuantWeightView gain[3]   = {pick_ctrl_gain(nc, 0u, nlw),   pick_ctrl_gain(nc, 1u, nlw),   pick_ctrl_gain(nc, 2u, nlw)};
                QuantWeightView forget[3] = {pick_ctrl_forget(nc, 0u, nlw), pick_ctrl_forget(nc, 1u, nlw), pick_ctrl_forget(nc, 2u, nlw)};
                BufferView norm_w[3] = {
                    nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm,
                    nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm,
                    nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm,
                };
                BufferView out_x[3] = {scratch_x_q_, scratch_x_k_, scratch_x_v_};
                const BufferView next_partial = alt_partial();
                const BufferView cm13[16] = {
                    cmb[0], cmb[1], cmb[2], cmb[3], cur_partial, next_partial,
                    cmb[5],
                    safe_bv(down[0].data), safe_bv(down[1].data), safe_bv(down[2].data),
                    next_h_msg_qkv,
                    batch_dest_buf_.view(), batch_h_bf16_buf_.view(),
                    want_inline_pre ? prelude_partial_buf_ : batch_dummy_.view(),
                    want_inline_tap_p ? tap_bufs_[next_tap_slot] : batch_dummy_.view(),
                    batch_conv_mlp_ptrs_.view(static_cast<uint64_t>(vi) * 256ULL, 256ULL),
                };
                const uint32_t bm_u = v013_fuse_down ? v013_bm_down : 1u;
                const MetalPipeline& pl_cm13 = (bm_u == 1u) ? pl_v013_batch_conv_next_mix_down_m1_
                                                            : pl_v013_batch_conv_next_mix_down_m2_;
                stream_.dispatch_threadgroups(pl_cm13, (total_rows + bm_u - 1u) / bm_u,
                                              4u, 3u, 256u, 1u, 1u, cm13, 16u, &cp, sizeof(cp));
                cur_partial = next_partial;
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
                encode_v013_loop_gf_y(3u, next_q, batch_dest_buf_.view(), next_msgs_qkv,
                                      gain, forget, norm_w, out_x, /*run_norm=*/true);
                v013_handled_tail = true;
            } else if (use_v010_core) {
                const bool want_inline_pre = !is_last && mcfg.visits[vi + 1u].is_prelude_save;
                const int next_tap_slot = (!is_last && do_capture_taps && !mcfg.visits[vi + 1u].is_loop_restart)
                                              ? mcfg.visits[vi + 1u].dspark_tap_slot : -1;
                const bool want_inline_tap_p   = (next_tap_slot >= 0);
                const bool want_inline_tap_fin = is_last && do_capture_taps;
                if (want_inline_pre)     { cp.flags |= 1024u; prelude_saved_inline = true; }
                if (want_inline_tap_p)   { cp.flags |= 2048u; tap_captured_inline[static_cast<size_t>(next_tap_slot)] = true; }
                if (want_inline_tap_fin) { cp.flags |= 4096u; tap_captured_inline[3] = true; }
                const BufferView cms[15] = {
                    cmb[0], cmb[1], cmb[2], cmb[3], cmb[4], cmb[5],
                    next_is_looped ? batch_dummy_.view() : cmb[6],
                    cmb[7], cmb[8], cmb[9], cmb[10], cmb[11],
                    want_inline_pre ? prelude_partial_buf_ : batch_dummy_.view(),
                    want_inline_tap_p ? tap_bufs_[next_tap_slot]
                                      : (want_inline_tap_fin ? tap_bufs_[3] : batch_dummy_.view()),
                    batch_conv_mlp_ptrs_.view(static_cast<uint64_t>(vi) * 256ULL, 256ULL),
                };
                stream_.dispatch_threadgroups(v015_r17_cm_u4 ? pl_v015_conv_next_mix_slim_u4_ : pl_v010_conv_next_mix_slim_,
                                              total_rows, 1u, 1u, 288u, 1u, 1u,
                                              cms, 15u, &cp, sizeof(cp));
            } else if (use_v090_prep) {
                const bool want_inline_pre = !is_last && mcfg.visits[vi + 1u].is_prelude_save;
                const int next_tap_slot = (!is_last && do_capture_taps && !mcfg.visits[vi + 1u].is_loop_restart)
                                              ? mcfg.visits[vi + 1u].dspark_tap_slot : -1;
                const bool want_inline_tap_p   = (next_tap_slot >= 0);
                const bool want_inline_tap_fin = is_last && do_capture_taps;
                if (want_inline_pre)     { cp.flags |= 1024u; prelude_saved_inline = true; }
                if (want_inline_tap_p)   { cp.flags |= 2048u; tap_captured_inline[static_cast<size_t>(next_tap_slot)] = true; }
                if (want_inline_tap_fin) { cp.flags |= 4096u; tap_captured_inline[3] = true; }
                if (use_v090_core && !kBatchLoopLegacyC && next_is_looped && next_q == 1u) {
                    cp.flags |= 512u; // skip redundant pair[1..2, 0:D] writes!
                }
                cmb[28] = want_inline_pre ? prelude_partial_buf_ : batch_dummy_.view();
                cmb[29] = want_inline_tap_p ? tap_bufs_[next_tap_slot]
                                            : (want_inline_tap_fin ? tap_bufs_[3] : batch_dummy_.view());
                stream_.dispatch_threadgroups(pl_batch_conv_next_mix_v090_, total_rows, 1u, 1u, 288u, 1u, 1u,
                                              cmb, 30u, &cp, sizeof(cp));
            } else {
                const bool use_cn_fast = kBatchConvmixFast && has_batch_conv_next_fast_ && (total_rows >= 48u);
                if (use_cn_fast && !kBatchV080Legacy && !kBatchLoopLegacyC && has_batch_v080_opt_ &&
                    next_is_looped && next_q == 1u && (D % 256u) == 0u && mcfg.dims.gate_rank == 64u) {
                    cp.flags |= 512u; // skip redundant pair[1..2, 0:D] writes (read from pair[0] by SK=4 down_nax_sk)
                }
                const MetalPipeline& pl_cn = use_cn_fast ? pl_batch_conv_next_mix_fast_ : pl_batch_conv_next_mix_;
                stream_.dispatch_threadgroups(pl_cn, total_rows, 1u, 1u, 288u, 1u, 1u,
                                              cmb, 28u, &cp, sizeof(cp));
            }
            if (!v013_handled_tail) {
                stream_.stage_barrier(StageBarrier::DispatchToDispatch);
            }

            if (next_is_looped && !v013_handled_tail) {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                const BufferView next_msgs_qkv = pass_msgs_buf_.slice(
                    static_cast<uint64_t>(nc) * 4ULL * batch_f32_bytes, 3ULL * batch_f32_bytes);
                const BufferView next_msgs_norm_qkv = use_v010_core
                    ? batch_msgs_norm_buf_.view(static_cast<uint64_t>(nc) * 4ULL * batch_bf16_bytes, 3ULL * batch_bf16_bytes)
                    : BufferView{};
                QuantWeightView down[3]   = {pick_ctrl_down(nc, 0u, nlw),   pick_ctrl_down(nc, 1u, nlw),   pick_ctrl_down(nc, 2u, nlw)};
                QuantWeightView gain[3]   = {pick_ctrl_gain(nc, 0u, nlw),   pick_ctrl_gain(nc, 1u, nlw),   pick_ctrl_gain(nc, 2u, nlw)};
                QuantWeightView forget[3] = {pick_ctrl_forget(nc, 0u, nlw), pick_ctrl_forget(nc, 1u, nlw), pick_ctrl_forget(nc, 2u, nlw)};
                BufferView norm_w[3] = {
                    nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm,
                    nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm,
                    nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm,
                };
                BufferView out_x[3] = {scratch_x_q_, scratch_x_k_, scratch_x_v_};
                const BufferView next_h_msg_qkv_v016 = v013_precomp
                    ? batch_h_msg_buf_.view(static_cast<uint64_t>(nc) * 4ULL * batch_h_msg_slot_bytes, 3ULL * batch_h_msg_slot_bytes)
                    : BufferView{};
                encode_batch_loop_blend(3u, next_q, batch_dest_buf_.view(), next_msgs_qkv,
                                        down, gain, forget, norm_w, out_x,
                                        /*skip_norm=*/false, nullptr,
                                        use_v010_core ? &next_msgs_norm_qkv : nullptr,
                                        v013_precomp ? &next_h_msg_qkv_v016 : nullptr);
            }
        } else {
            for (uint32_t b = 0; b < num_streams; ++b) {
                const uint32_t roff = row_offsets[b];
                const uint32_t rcnt = row_counts[b];
                const VisitKVViews kv = resolve_visit_kv_views(kv_mgr_, *slots[b], ve.visit_idx);
                const BufferView b_blocks = blocks_buf_.slice(roff * seq_blocks_bytes, rcnt * seq_blocks_bytes);
                ConvNextMixFusedDispatch cm{};
                cm.moe_out        = scratch_moe_out_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                cm.mlp_sconv_w    = lw.mlp_sconv;
                cm.mlp_conv_ring  = kv.conv_ring_mlp;
                cm.attn_out       = scratch_attn_conv_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                cm.blocks         = b_blocks;
                cm.partial        = partial_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                cm.num_blocks     = ve.num_blocks_entering;
                cm.num_rows       = rcnt;
                cm.pos0           = positions[b];
                cm.is_block_first = ve.is_block_first;
                cm.is_final_visit = is_last;
                cm.exact_rows     = true;
                if (is_last) {
                    cm.next_attn_q    = gw.output_query;
                    cm.next_norm_w[0] = gw.norm;
                    cm.out_x_q        = h_final_buf_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                } else if (!next_is_restart) {
                    const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                    const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                    cm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                    cm.next_is_full   = nlw.is_full_layer;
                    cm.next_is_looped = nve.is_looped;
                    if (nve.is_looped) {
                        const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                        cm.next_msgs_qkv = pass_msgs_buf_.slice(
                            roff * seq_msgs_bytes + static_cast<uint64_t>(nc) * 4ULL * rcnt * D * sizeof(float),
                            3ULL * rcnt * D * sizeof(float));
                        for (int c = 0; c < 3; ++c) {
                            cm.ctrl_down[c]   = nlw.ctrl[c].down;
                            cm.ctrl_gain[c]   = nlw.ctrl[c].gain;
                            cm.ctrl_forget[c] = nlw.ctrl[c].forget;
                        }
                    }
                    cm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                    cm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                    cm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                    cm.out_x_q        = scratch_x_q_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    cm.out_x_k        = scratch_x_k_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                    cm.out_x_v        = scratch_x_v_.slice(roff * D * 2ULL, rcnt * D * 2ULL);
                }
                kernels_.encode_conv_next_mix_fused(stream_, cm);
            }
            stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        if (is_last && do_capture_taps) {
            // Tap 3 (visit 48) is post-final-norm hidden (`h_final_buf_`) per attnres_blend.metal#L3308.
            if (!tap_captured_inline[3]) {
                stream_.stage_barrier(StageBarrier::DispatchToBlit);
                stream_.copy_buffer(h_final_buf_, tap_bufs_[3], batch_bf16_bytes);
                stream_.stage_barrier(StageBarrier::BlitToDispatch);
            }
            if (out_trace) {
                ++out_trace->dspark_taps_exported;
                out_trace->tap_visit_ids[3] = num_visits;
            }
        }
        bp_flush(6);
    }

    const uint32_t V = mcfg.dims.vocab_size_real;
    bool all_greedy_simple = is_verify ? (total_rows <= 64u && num_streams <= 16u) : (num_streams <= 64u);
    uint64_t row_ignore_eos_mask = 0ULL;
    uint32_t stream_ignore_eos_mask = 0u;
    for (uint32_t b = 0; b < num_streams && all_greedy_simple; ++b) {
        const SamplingParams& sp = *samplings[b];
        if (sp.temperature > 0.0f || !sp.logit_bias.empty()) {
            all_greedy_simple = false;
            break;
        }
        const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
        if (is_verify) {
            if (sp.ignore_eos || (gen_b + row_counts[b] <= sp.min_tokens)) {
                stream_ignore_eos_mask |= (1u << b);
            }
            for (uint32_t l = 0u; l < row_counts[b]; ++l) {
                const uint32_t r = row_offsets[b] + l;
                if (r < 64u && (sp.ignore_eos || (gen_b + l < sp.min_tokens))) {
                    row_ignore_eos_mask |= (1ULL << r);
                }
            }
        } else if (sp.ignore_eos || (gen_b < sp.min_tokens)) {
            if (b < 64u) row_ignore_eos_mask |= (1ULL << b);
        }
    }

    static const bool kNoMultiRowHs = (std::getenv("DYNAMO_NO_MULTIROW_HS") != nullptr);
    const bool batch_hs_rows_ok = (total_rows == 1u) ||
                                  (!kNoMultiRowHs && !is_nvfp4_kind(gw.unembed.quant_kind) &&
                                   total_rows >= 2u && total_rows <= 8u);
    const bool batch_used_hs = all_greedy_simple && batch_hs_rows_ok &&
                               (row_ignore_eos_mask == 0u) && (stream_ignore_eos_mask == 0u) &&
                               head_screen_enabled_ && gw.has_head_screen && gw.screen_fp8.valid();

    // Batched LM head across all total_rows in ONE launch (1-pass Multi-Row HeadScreen when exact & greedy)!
    if (batch_used_hs) {
        const uint64_t row_bytes = static_cast<uint64_t>(mcfg.dims.hidden_size) * 2ULL;
        HeadScreenDispatch hs{};
        hs.hidden         = h_final_buf_.slice(0u, static_cast<uint64_t>(total_rows) * row_bytes);
        hs.screen_fp8     = gw.screen_fp8;
        hs.screen_scale   = gw.screen_scale;
        hs.screen_err_l2  = gw.screen_err_l2;
        hs.unembed_exact  = gw.unembed;
        hs.scratch_cands  = head_screen_cands_;
        hs.out_token_id   = head_screen_out_id_.slice(0u, static_cast<uint64_t>(total_rows) * sizeof(int32_t));
        hs.out_max_logit  = head_screen_out_max_.slice(0u, static_cast<uint64_t>(total_rows) * sizeof(float));
        hs.max_candidates = 64u;
        kernels_.encode_head_screen_greedy(stream_, hs);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        if (out_trace) ++out_trace->head_screen_calls;
    } else {
        LmHeadFullDispatch lm{};
        lm.hidden     = h_final_buf_;
        lm.unembed    = gw.unembed;
        lm.out_logits = logits_buf_;
        lm.num_rows   = total_rows;
        lm.exact_rows = batch_exact;
        kernels_.encode_lm_head_full(stream_, lm);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
        if (out_trace) ++out_trace->full_lm_head_calls;
    }
    bp_flush(7);
    if (bp_this) {
        const double btot = bp_us[0]+bp_us[1]+bp_us[2]+bp_us[3]+bp_us[4]+bp_us[5]+bp_us[6]+bp_us[7];
        const uint32_t dtot = bp_disp[0]+bp_disp[1]+bp_disp[2]+bp_disp[3]+bp_disp[4]+bp_disp[5]+bp_disp[6]+bp_disp[7];
        std::fprintf(stderr,
            "[DYNAMO_PROFILE_BATCH B=%u R=%u disp=%u] embed_pre=%.3f(%u) inproj=%.3f(%u) attn=%.3f(%u) "
            "wo=%.3f(%u) route=%.3f(%u) moe=%.3f(%u) tail=%.3f(%u) lm_head=%.3f(%u) TOTAL=%.3f ms\n",
            num_streams, total_rows, dtot,
            bp_us[0]*1e-3, bp_disp[0], bp_us[1]*1e-3, bp_disp[1], bp_us[2]*1e-3, bp_disp[2],
            bp_us[3]*1e-3, bp_disp[3], bp_us[4]*1e-3, bp_disp[4], bp_us[5]*1e-3, bp_disp[5],
            bp_us[6]*1e-3, bp_disp[6], bp_us[7]*1e-3, bp_disp[7], btot*1e-3);
    }

    if (is_verify && flat_draft_ids && draft_ids_buf_.host_ptr) {
        std::memcpy(draft_ids_buf_.host_ptr, flat_draft_ids, total_rows * sizeof(int32_t));
    }
    if (is_verify && flat_draft_probs && draft_probs_buf_.host_ptr) {
        std::memcpy(draft_probs_buf_.host_ptr, flat_draft_probs, total_rows * sizeof(float));
    }

    uint32_t fb_base = feedback_cursor_;
    bool used_batched_greedy = false;
    bool used_batched_verify = false;
    BufferView batched_sampled_view{};

    if (!batch_used_hs && all_greedy_simple) {
        if (auto* comp = comp_kernels_) {
            if (is_verify) {
                if (comp->sampler().has_verify_batch() && total_rows <= comp->sampler().max_verify_rows()) {
                    if ((feedback_cursor_ % 64u) + num_streams > 64u) {
                        feedback_cursor_ += 64u - (feedback_cursor_ % 64u);
                    }
                    fb_base = feedback_cursor_;
                    const BufferView fb_slots_view = feedback_ring_.slice(
                        static_cast<uint64_t>(fb_base % 64u) * sizeof(TokenFeedbackSlot),
                        static_cast<uint64_t>(num_streams) * sizeof(TokenFeedbackSlot));
                    comp->sampler().encode_batched_greedy_verify(
                        stream_, logits_buf_, total_rows, num_streams,
                        row_offsets.data(), row_counts, positions,
                        mcfg.dims.final_logit_softcap,
                        row_ignore_eos_mask, stream_ignore_eos_mask,
                        draft_ids_buf_, fb_slots_view);
                    feedback_cursor_ += num_streams;
                    used_batched_verify = true;
                }
            } else if (total_rows <= comp->sampler().max_verify_rows()) {
                comp->sampler().encode_batched_greedy(
                    stream_, logits_buf_, total_rows,
                    mcfg.dims.final_logit_softcap, row_ignore_eos_mask,
                    &batched_sampled_view);
                used_batched_greedy = true;
            }
        }
    }

    // v0.6.0 Fast Batched Heterogeneous Mode B + Mixed Greedy Speculative Verify (B <= 16, R_total <= 64)
    if (!batch_used_hs && !used_batched_greedy && !used_batched_verify &&
        is_verify && total_rows <= 64u && num_streams <= 16u) {
        if (auto* comp = comp_kernels_) {
            bool any_logit_bias = false;
            bool any_sampled    = false;
            uint64_t mb_row_ig_mask = 0ULL;
            std::array<BatchedModeBStreamParams, 16> bstreams{};
            for (uint32_t b = 0u; b < num_streams; ++b) {
                const SamplingParams& sp = *samplings[b];
                if (!sp.logit_bias.empty()) { any_logit_bias = true; break; }
                if (sp.temperature > 0.0f) any_sampled = true;
                const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
                bstreams[b].row_offset   = row_offsets[b];
                bstreams[b].row_count    = row_counts[b];
                bstreams[b].pos0         = positions[b];
                bstreams[b].cand_row_off = cand_row_offsets ? cand_row_offsets[b] : UINT32_MAX;
                bstreams[b].temperature  = sp.temperature;
                bstreams[b].min_p        = sp.min_p;
                bstreams[b].top_p        = sp.top_p;
                bstreams[b].top_k        = sp.top_k;
                bstreams[b].philox_seed  = sp.has_seed ? sp.seed : 0ULL;
                bstreams[b].ignore_eos   = sp.ignore_eos || ((gen_b + row_counts[b]) <= sp.min_tokens);
                for (uint32_t l = 0u; l < row_counts[b]; ++l) {
                    const uint32_t gr = row_offsets[b] + l;
                    if (gr < 64u && (sp.ignore_eos || (gen_b + l < sp.min_tokens))) {
                        mb_row_ig_mask |= (1ULL << gr);
                    }
                }
            }
            if (any_sampled && !any_logit_bias &&
                comp->sampler().has_verify_mode_b_batch() &&
                total_rows <= comp->sampler().max_verify_rows()) {
                if ((feedback_cursor_ % 64u) + num_streams > 64u) {
                    feedback_cursor_ += 64u - (feedback_cursor_ % 64u);
                }
                fb_base = feedback_cursor_;
                const BufferView fb_slots_view = feedback_ring_.slice(
                    static_cast<uint64_t>(fb_base % 64u) * sizeof(TokenFeedbackSlot),
                    static_cast<uint64_t>(num_streams) * sizeof(TokenFeedbackSlot));
                const bool has_df_cands = use_dflash_ && comp->dflash().is_ready() &&
                    (comp->dflash().has_cand_probs_batch() || comp->dflash().has_cand_probs());
                const BufferView c_ids_v  = has_df_cands ? comp->dflash().cand_ids_view() : BufferView{};
                const BufferView c_prb_v  = has_df_cands ? comp->dflash().cand_probs_view() : BufferView{};
                const uint32_t   c_stride = has_df_cands ? comp->dflash().cand_stride() : 0u;
                const BufferView d_prb_v  = flat_draft_probs ? draft_probs_buf_ : BufferView{};
                comp->sampler().encode_batched_mode_b_verify(
                    stream_, logits_buf_, total_rows, num_streams, bstreams.data(),
                    mcfg.dims.final_logit_softcap, mb_row_ig_mask,
                    draft_ids_buf_, d_prb_v, c_ids_v, c_prb_v, c_stride, fb_slots_view);
                feedback_cursor_ += num_streams;
                used_batched_verify = true;
            }
        }
    }

    if (!batch_used_hs && !used_batched_greedy && !used_batched_verify) {
        fb_base = feedback_cursor_;
        auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_);
        const uint32_t bias_slots = std::max<uint32_t>(cfg_.max_num_seqs, 32u);
        for (uint32_t b = 0; b < num_streams; ++b) {
            const uint32_t roff = row_offsets[b];
            const uint32_t rcnt = row_counts[b];
            const SamplingParams& sp = *samplings[b];

            BufferView b_ids_view{};
            BufferView b_vals_view{};
            const uint32_t bias_cnt = upload_logit_bias_slot(
                b, bias_slots, sp, bias_ids_buf_, bias_vals_buf_, &b_ids_view, &b_vals_view);

            const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
            const bool straddles_min = is_verify && !sp.ignore_eos && (gen_b < sp.min_tokens) && ((gen_b + rcnt) > sp.min_tokens);
            uint32_t row_eos_mask = 0u;
            if (straddles_min) {
                const uint32_t rem_min = std::min<uint32_t>(sp.min_tokens - gen_b, 31u);
                row_eos_mask = (1u << rem_min) - 1u;
            }

            SamplerDispatch sd{};
            sd.logits            = logits_buf_.slice(static_cast<uint64_t>(roff) * V * sizeof(float),
                                                     static_cast<uint64_t>(rcnt) * V * sizeof(float));
            sd.logit_bias_ids    = b_ids_view;
            sd.logit_bias_vals   = b_vals_view;
            sd.draft_ids         = is_verify ? draft_ids_buf_.slice(static_cast<uint64_t>(roff) * sizeof(int32_t),
                                                                    static_cast<uint64_t>(rcnt) * sizeof(int32_t))
                                             : BufferView{};
            sd.draft_probs       = (is_verify && flat_draft_probs && sp.temperature > 0.0f)
                                             ? draft_probs_buf_.slice(static_cast<uint64_t>(roff) * sizeof(float),
                                                                      static_cast<uint64_t>(rcnt) * sizeof(float))
                                             : BufferView{};
            sd.out_feedback_slot = feedback_ring_.slice(
                static_cast<uint64_t>((fb_base + b) % 64u) * sizeof(TokenFeedbackSlot),
                sizeof(TokenFeedbackSlot));
            sd.num_rows          = rcnt;
            sd.bias_count        = bias_cnt;
            sd.pos0              = positions[b];
            sd.temperature       = sp.temperature;
            sd.top_p             = sp.top_p;
            sd.top_k             = sp.top_k;
            sd.min_p             = sp.min_p;
            sd.softcap           = mcfg.dims.final_logit_softcap;
            sd.philox_seed       = sp.has_seed ? sp.seed : 0ULL;
            sd.ignore_eos        = sp.ignore_eos || (is_verify ? ((gen_b + rcnt) <= sp.min_tokens) : (gen_b < sp.min_tokens));
            sd.is_verify_step    = is_verify;
            const uint32_t c_off = cand_row_offsets ? cand_row_offsets[b] : UINT32_MAX;
            if (is_verify && sp.temperature > 0.0f && comp != nullptr && use_dflash_ &&
                comp->dflash().is_ready() && c_off != UINT32_MAX &&
                (comp->dflash().has_cand_probs_batch() || comp->dflash().has_cand_probs())) {
                comp->sampler().encode_sample_or_verify_mode_b(
                    stream_, sd, row_eos_mask,
                    comp->dflash().cand_ids_view(),
                    comp->dflash().cand_probs_view(),
                    comp->dflash().cand_stride(),
                    c_off);
            } else if (straddles_min && comp != nullptr) {
                comp->sampler().encode_sample_or_verify_masked(stream_, sd, row_eos_mask);
            } else {
                kernels_.encode_sample_or_verify(stream_, sd);
            }
            if (b + 1u < num_streams) {
                stream_.stage_barrier(StageBarrier::DispatchToDispatch); // GpuSampler reuses scratch_work_logits_
            }
        }
        feedback_cursor_ += num_streams;
    }

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) {
        rollback_open_verify();
        return st;
    }

    // Overlap CPU token emission / metrics from previous step while GPU runs this command buffer!
    if (on_gpu_in_flight) {
        on_gpu_in_flight();
    }

    st = stream_.wait_event(ev);
    if (!st.ok()) {
        rollback_open_verify();
        return st;
    }

    {
        static const bool kProfStep = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
        static uint32_t s_step_n = 0;
        if (kProfStep) {
            ++s_step_n;
            if (s_step_n >= 3u && s_step_n <= 6u) {
                std::fprintf(stderr, "[DYNAMO_STEP_GPU %s B=%u R=%u step=%u] last_gpu_ms=%.3f dispatches=%u\n",
                             is_verify ? "batch_verify" : "batch_decode",
                             num_streams, total_rows, s_step_n,
                             stream_.last_gpu_duration_us() * 1e-3,
                             stream_.dispatches_in_current_frame());
            }
        }
    }

    if (do_capture_taps) {
        pending_taps_.clear();
    }

    if (is_verify) {
        const auto* hs_toks = (batch_used_hs && head_screen_out_id_.host_ptr)
            ? static_cast<const int32_t*>(head_screen_out_id_.host_ptr) : nullptr;
        for (uint32_t b = 0; b < num_streams; ++b) {
            const uint32_t R_b = row_counts[b];
            SpecStepOutcome& outcome = out_spec_outcomes[b];
            outcome.emitted_tokens.clear();
            uint32_t emitted = 1u;
            bool eos_hit = false;
            const uint32_t gen_b = generated_counts ? generated_counts[b] : 0u;
            if (hs_toks != nullptr) {
                const uint32_t roff = row_offsets[b];
                const uint32_t k_b  = (R_b > 0u) ? (R_b - 1u) : 0u;
                outcome.emitted_tokens.reserve(R_b);
                for (uint32_t i = 0; i < R_b; ++i) {
                    const int32_t tok = hs_toks[roff + i];
                    outcome.emitted_tokens.push_back(tok);
                    emitted = i + 1u;
                    if (is_stop_token(tok, *samplings[b], gen_b + i + 1u)) {
                        eos_hit = true;
                        break;
                    }
                    if (i < k_b && flat_draft_ids != nullptr && tok != flat_draft_ids[roff + i]) {
                        break;
                    }
                }
            } else {
                const auto* fb = reinterpret_cast<const TokenFeedbackSlot*>(
                    static_cast<const uint8_t*>(feedback_ring_.host_ptr) +
                    static_cast<uint64_t>((fb_base + b) % 64u) * sizeof(TokenFeedbackSlot));
                emitted = (fb && fb->num_emitted >= 1u) ? std::min<uint32_t>(fb->num_emitted, R_b) : 1u;
                outcome.emitted_tokens.reserve(emitted);
                for (uint32_t i = 0; i < emitted; ++i) {
                    const int32_t tok = fb ? fb->token_ids[i] : 0;
                    outcome.emitted_tokens.push_back(tok);
                    if (is_stop_token(tok, *samplings[b], gen_b + i + 1u)) {
                        eos_hit = true;
                        emitted = i + 1u;
                        break;
                    }
                }
            }
            const uint32_t accepted = (emitted > 0u) ? (emitted - 1u) : 0u;
            if (use_open_verify) {
                kv_mgr_.commit_open(*slots[b], emitted);
            } else {
                kv_mgr_.truncate(*slots[b], positions[b] + emitted);
            }
            if (do_capture_taps && !eos_hit && ((capture_dspark_mask >> b) & 1u) != 0u && defer_dspark_ingest) {
                pending_taps_.push_back({slots[b], positions[b], emitted, row_offsets[b]});
            }
            outcome.draft_proposed = (R_b > 0u) ? (R_b - 1u) : 0u;
            outcome.draft_accepted = accepted;
            outcome.eos_hit        = eos_hit;
        }
        if (do_capture_taps && !defer_dspark_ingest) {
            st = stream_.begin_frame();
            if (!st.ok()) return st;
            if (use_dflash_ && comp_kernels_ != nullptr && comp_kernels_->dflash().has_batch_ingest() &&
                num_streams >= 2u && num_streams <= 16u) {
                DFlashBatchedIngestDispatch bdi{};
                for (int i = 0; i < 4; ++i) bdi.tap_bufs[i] = tap_bufs_[i];
                for (uint32_t b = 0; b < num_streams; ++b) {
                    if (!out_spec_outcomes[b].eos_hit && ((capture_dspark_mask >> b) & 1u) != 0u) {
                        const uint32_t emitted = static_cast<uint32_t>(out_spec_outcomes[b].emitted_tokens.size());
                        if (emitted > 0u) {
                            const uint32_t idx = bdi.num_streams++;
                            bdi.slot_idxs[idx]   = slots[b]->seq_id;
                            bdi.pos0[idx]        = positions[b];
                            bdi.num_commit[idx]  = emitted;
                            bdi.tap_row_off[idx] = row_offsets[b];
                        }
                    }
                }
                if (bdi.num_streams > 0u) {
                    comp_kernels_->dflash().encode_ingest_batch(stream_, bdi);
                }
            } else {
                for (uint32_t b = 0; b < num_streams; ++b) {
                    if (!out_spec_outcomes[b].eos_hit && ((capture_dspark_mask >> b) & 1u) != 0u) {
                        const uint32_t emitted = static_cast<uint32_t>(out_spec_outcomes[b].emitted_tokens.size());
                        encode_commit_dspark_taps(*slots[b], positions[b], emitted, row_offsets[b]);
                    }
                }
            }
            uint64_t ev2 = 0;
            st = stream_.commit(&ev2);
            if (!st.ok()) return st;
            st = stream_.wait_event(ev2);
            if (!st.ok()) return st;
        }
        return Status::Ok();
    }

    const auto* hs_dec_toks = (batch_used_hs && head_screen_out_id_.host_ptr)
        ? static_cast<const int32_t*>(head_screen_out_id_.host_ptr) : nullptr;
    for (uint32_t b = 0; b < num_streams; ++b) {
        slots[b]->seq_len = positions[b] + 1u;
        int32_t tok = 0;
        if (hs_dec_toks != nullptr) {
            tok = hs_dec_toks[b];
        } else if (used_batched_greedy && batched_sampled_view.host_ptr != nullptr) {
            const auto* sp = static_cast<const int32_t*>(batched_sampled_view.host_ptr);
            tok = sp[b];
        } else {
            const auto* fb = reinterpret_cast<const TokenFeedbackSlot*>(
                static_cast<const uint8_t*>(feedback_ring_.host_ptr) +
                static_cast<uint64_t>((fb_base + b) % 64u) * sizeof(TokenFeedbackSlot));
            tok = fb ? fb->token_ids[0] : 0;
        }
        out_next_tokens[b] = tok;
        const bool eos_hit = is_stop_token(tok, *samplings[b], (generated_counts ? generated_counts[b] : 0u) + 1u);
        out_eos_flags[b]   = eos_hit;
        if (do_capture_taps && !eos_hit && ((capture_dspark_mask >> b) & 1u) != 0u && defer_dspark_ingest) {
            pending_taps_.push_back({slots[b], positions[b], 1u, b});
        }
    }
    if (do_capture_taps && !defer_dspark_ingest) {
        st = stream_.begin_frame();
        if (!st.ok()) return st;
        if (use_dflash_ && comp_kernels_ != nullptr && comp_kernels_->dflash().has_batch_ingest() &&
            num_streams >= 2u && num_streams <= 16u) {
            DFlashBatchedIngestDispatch bdi{};
            for (int i = 0; i < 4; ++i) bdi.tap_bufs[i] = tap_bufs_[i];
            for (uint32_t b = 0; b < num_streams; ++b) {
                if (!out_eos_flags[b] && ((capture_dspark_mask >> b) & 1u) != 0u) {
                    const uint32_t idx = bdi.num_streams++;
                    bdi.slot_idxs[idx]   = slots[b]->seq_id;
                    bdi.pos0[idx]        = positions[b];
                    bdi.num_commit[idx]  = 1u;
                    bdi.tap_row_off[idx] = b;
                }
            }
            if (bdi.num_streams > 0u) {
                comp_kernels_->dflash().encode_ingest_batch(stream_, bdi);
            }
        } else {
            for (uint32_t b = 0; b < num_streams; ++b) {
                if (!out_eos_flags[b] && ((capture_dspark_mask >> b) & 1u) != 0u) {
                    encode_commit_dspark_taps(*slots[b], positions[b], 1u, b);
                }
            }
        }
        uint64_t ev2 = 0;
        st = stream_.commit(&ev2);
        if (!st.ok()) return st;
        st = stream_.wait_event(ev2);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

Status InklingGraph::run_batched_decode_step(SequenceKVState* const* slots,
                                             const int32_t* input_tokens,
                                             const uint32_t* positions,
                                             const SamplingParams* const* samplings,
                                             const uint32_t* generated_counts,
                                             uint32_t batch_size,
                                             int32_t* out_next_tokens,
                                             bool* out_eos_flags,
                                             ForwardTraceStats* out_trace,
                                             std::function<void()> on_gpu_in_flight,
                                             uint32_t capture_dspark_mask) {
    if (batch_size == 0u || !slots || !input_tokens || !positions || !samplings || !generated_counts) {
        return Status::Err(ErrorCode::InvalidArgument, "Invalid continuous batch arguments");
    }
    if (batch_size == 1u) {
        Status st = run_decode_step(*slots[0], input_tokens[0], positions[0], *samplings[0],
                                    BufferView{}, generated_counts[0],
                                    &out_next_tokens[0], &out_eos_flags[0], out_trace,
                                    (capture_dspark_mask & 1u) != 0u);
        if (on_gpu_in_flight) on_gpu_in_flight();
        return st;
    }
    std::array<uint32_t, 64> counts{};
    const uint32_t B = std::min<uint32_t>(batch_size, 64u);
    for (uint32_t b = 0u; b < B; ++b) counts[b] = 1u;
    return run_batched_step_impl(slots, input_tokens, positions, counts.data(), batch_size, batch_size,
                                 /*is_verify=*/false, nullptr, samplings, generated_counts,
                                 out_next_tokens, out_eos_flags, nullptr, out_trace,
                                 /*defer_dspark_ingest=*/true, capture_dspark_mask,
                                 std::move(on_gpu_in_flight));
}

Status InklingGraph::run_batched_spec_verify_step(SequenceKVState* const* slots,
                                                  const int32_t* anchor_tokens,
                                                  const uint32_t* positions,
                                                  const int32_t* flat_draft_ids,
                                                  const uint32_t* draft_ks,
                                                  const SamplingParams* const* samplings,
                                                  const uint32_t* generated_counts,
                                                  uint32_t batch_size,
                                                  SpecStepOutcome* out_outcomes,
                                                  ForwardTraceStats* out_trace,
                                                  bool defer_dspark_ingest,
                                                  uint32_t capture_dspark_mask,
                                                  std::function<void()> on_gpu_in_flight,
                                                  const float* flat_draft_probs,
                                                  const uint32_t* cand_row_offsets) {
    if (batch_size == 0u || batch_size > 16u || !slots || !anchor_tokens || !positions ||
        !draft_ks || !samplings || !generated_counts || !out_outcomes) {
        return Status::Err(ErrorCode::InvalidArgument, "run_batched_spec_verify_step: invalid arguments");
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::array<uint32_t, 16> row_counts{};
    std::array<int32_t, 64>  flat_inputs{};
    std::array<int32_t, 64>  aligned_drafts{};
    std::array<float, 64>    aligned_probs{};
    aligned_probs.fill(1.0f);
    uint32_t total_rows = 0u;
    uint32_t in_draft_off = 0u;
    for (uint32_t b = 0u; b < batch_size; ++b) {
        const uint32_t k_b = std::min<uint32_t>(draft_ks[b], kDsparkMaxDraft);
        const uint32_t r_b = k_b + 1u;
        if (total_rows + r_b > 64u) {
            return Status::Err(ErrorCode::InvalidArgument, "run_batched_spec_verify_step: total_rows > 64");
        }
        row_counts[b] = r_b;
        flat_inputs[total_rows] = anchor_tokens[b];
        for (uint32_t j = 0u; j < k_b; ++j) {
            const int32_t d = flat_draft_ids ? flat_draft_ids[in_draft_off + j] : 0;
            flat_inputs[total_rows + 1u + j] = d;
            aligned_drafts[total_rows + j]    = d;
            aligned_probs[total_rows + j]     = flat_draft_probs ? flat_draft_probs[in_draft_off + j] : 1.0f;
        }
        in_draft_off += draft_ks[b];
        total_rows += r_b;
    }

    Status st = run_batched_step_impl(slots, flat_inputs.data(), positions, row_counts.data(),
                                      total_rows, batch_size, /*is_verify=*/true, aligned_drafts.data(),
                                      samplings, generated_counts, nullptr, nullptr, out_outcomes,
                                      out_trace, defer_dspark_ingest, capture_dspark_mask,
                                      std::move(on_gpu_in_flight),
                                      flat_draft_probs ? aligned_probs.data() : nullptr,
                                      cand_row_offsets);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (uint32_t b = 0u; b < batch_size; ++b) {
        out_outcomes[b].step_ms = ms;
    }
    return st;
}

Status InklingGraph::run_batched_dspark_draft(SequenceKVState* const* slots,
                                              const int32_t* anchor_tokens,
                                              const uint32_t* anchor_positions,
                                              const uint32_t* max_ks,
                                              uint32_t batch_size,
                                              float cum_cut,
                                              float step_tau,
                                              float temperature,
                                              uint64_t rng_seed,
                                              uint32_t out_stride,
                                              int32_t* out_draft_ids,
                                              float* out_draft_probs,
                                              uint32_t* out_draft_ks,
                                              std::function<void()> on_gpu_in_flight) {
    if (!weights_.dspark().loaded || batch_size == 0u || out_stride == 0u) {
        if (out_draft_ks) {
            for (uint32_t b = 0u; b < batch_size; ++b) out_draft_ks[b] = 0u;
        }
        if (on_gpu_in_flight) on_gpu_in_flight();
        return Status::Ok();
    }
    auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_);
    if (!comp || !comp->dspark().has_batched_dspark() || batch_size > 4u) {
        return Status::Err(ErrorCode::InvalidArgument, "run_batched_dspark_draft: unsupported batch/pipeline");
    }
    const uint32_t D = weights_.config().dims.hidden_size;
    const uint32_t stride_k = std::min<uint32_t>(out_stride, kDsparkMaxDraft);
    if (batch_size * (stride_k + 1u) > 16u) {
        return Status::Err(ErrorCode::InvalidArgument, "run_batched_dspark_draft: B * (stride_k + 1) > 16");
    }

    if (token_ids_in_.host_ptr) {
        std::memcpy(token_ids_in_.host_ptr, anchor_tokens, batch_size * sizeof(int32_t));
    }

    Status st = stream_.begin_frame();
    if (!st.ok()) return st;

    flush_pending_dspark_taps_in_frame(nullptr);

    // 1. Batched anchor embed_norm [B, 2304] BF16
    encode_embed_norm(token_ids_in_, batch_size, anchor_embed_buf_);

    // 2. Single-CB batched DSpark rollout across B streams!
    const DSparkWeights& dw = weights_.dspark();
    DSparkBatchedDraftDispatch dd{};
    dd.B            = batch_size;
    dd.max_k_stride = stride_k;
    dd.mask_embed   = dw.mask_embed;
    dd.draft_unembed = dw.draft_unembed;
    dd.markov_w1    = dw.markov_w1;
    dd.rnn_proj_w   = dw.markov_rnn_proj_w;
    dd.rnn_proj_b   = dw.markov_rnn_proj_b;
    dd.fold_w       = dw.markov_fold_w;
    dd.fold_b       = dw.markov_fold_b;
    dd.out_draft_ids   = draft_ids_buf_;
    dd.out_draft_probs = draft_probs_buf_;
    dd.out_draft_k     = draft_k_buf_;
    dd.cum_cut     = cum_cut;
    dd.step_tau    = step_tau;
    dd.temperature = temperature;
    dd.rng_seed    = rng_seed;

    for (uint32_t b = 0u; b < batch_size; ++b) {
        const DSparkKVViews dkv = resolve_dspark_kv_views(*slots[b]);
        dd.anchor_embeds[b] = anchor_embed_buf_.slice(static_cast<uint64_t>(b) * D * 2ULL, D * 2ULL);
        for (int i = 0; i < 3; ++i) {
            dd.draft_kv_k[b][i] = dkv.kv_k[i];
            dd.draft_kv_v[b][i] = dkv.kv_v[i];
        }
        dd.f_rnn_ring[b]    = dkv.f_rnn_ring;
        dd.anchor_tokens[b] = anchor_tokens[b];
        dd.anchor_pos[b]    = anchor_positions[b];
        dd.max_k[b]         = std::min<uint32_t>(max_ks[b], stride_k);
    }

    comp->dspark().encode_dspark_draft_batched(stream_, dd);

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;

    if (on_gpu_in_flight) {
        on_gpu_in_flight();
    }

    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    {
        static const bool kProfStep = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
        static uint32_t s_step_n = 0;
        if (kProfStep) {
            ++s_step_n;
            if (s_step_n >= 3u && s_step_n <= 6u) {
                std::fprintf(stderr, "[DYNAMO_STEP_GPU dspark_batch B=%u K=%u step=%u] last_gpu_ms=%.3f dispatches=%u\n",
                             batch_size, stride_k, s_step_n,
                             stream_.last_gpu_duration_us() * 1e-3,
                             stream_.dispatches_in_current_frame());
            }
        }
    }

    const auto* ks_ptr = static_cast<const uint32_t*>(draft_k_buf_.host_ptr);
    const auto* ids_ptr = static_cast<const int32_t*>(draft_ids_buf_.host_ptr);
    const auto* probs_ptr = static_cast<const float*>(draft_probs_buf_.host_ptr);
    for (uint32_t b = 0u; b < batch_size; ++b) {
        const uint32_t k_b = ks_ptr ? std::min<uint32_t>(ks_ptr[b], dd.max_k[b]) : 0u;
        if (out_draft_ks) out_draft_ks[b] = k_b;
        if (k_b > 0u) {
            if (out_draft_ids && ids_ptr) {
                std::memcpy(out_draft_ids + static_cast<size_t>(b) * out_stride,
                            ids_ptr + static_cast<size_t>(b) * stride_k, k_b * sizeof(int32_t));
            }
            if (out_draft_probs && probs_ptr) {
                std::memcpy(out_draft_probs + static_cast<size_t>(b) * out_stride,
                            probs_ptr + static_cast<size_t>(b) * stride_k, k_b * sizeof(float));
            }
        }
    }
    return Status::Ok();
}

Status InklingGraph::run_dspark_draft(SequenceKVState& slot,
                                      int32_t anchor_token,
                                      uint32_t anchor_pos,
                                      uint32_t max_k,
                                      float cum_cut,
                                      float step_tau,
                                      float temperature,
                                      uint64_t rng_seed,
                                      int32_t* out_draft_ids,
                                      float* out_draft_probs,
                                      uint32_t* out_draft_k) {
    if (!weights_.dspark().loaded || max_k == 0) {
        if (out_draft_k) *out_draft_k = 0;
        return Status::Ok();
    }

    const DSparkWeights& dw = weights_.dspark();
    const DSparkKVViews dkv = resolve_dspark_kv_views(slot);

    if (token_ids_in_.host_ptr) {
        std::memcpy(token_ids_in_.host_ptr, &anchor_token, sizeof(int32_t));
    }
    if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_)) {
        comp->dspark().set_anchor_token_id(anchor_token);
    }

    Status st = stream_.begin_frame();
    if (!st.ok()) return st;

    flush_pending_dspark_taps_in_frame(&slot);

    // 1. Compute anchor_embed = bf(rms(embed[anchor_token], embed_norm, 1e-6)) on GPU
    encode_embed_norm(token_ids_in_, 1u, anchor_embed_buf_);

    // 2. Run 3-layer DSpark block + Full-Vocab Q8 Folded Markov head
    DSparkBlockAndMarkovDispatch dd{};
    dd.anchor_embed    = anchor_embed_buf_;
    dd.mask_embed      = dw.mask_embed;
    for (int i = 0; i < 3; ++i) {
        dd.draft_kv_k[i] = dkv.kv_k[i];
        dd.draft_kv_v[i] = dkv.kv_v[i];
    }
    dd.f_rnn_ring      = dkv.f_rnn_ring;
    dd.draft_unembed   = dw.draft_unembed;
    dd.markov_w1       = dw.markov_w1;
    dd.rnn_proj_w      = dw.markov_rnn_proj_w;
    dd.rnn_proj_b      = dw.markov_rnn_proj_b;
    dd.fold_w          = dw.markov_fold_w;
    dd.fold_b          = dw.markov_fold_b;
    dd.out_draft_ids   = draft_ids_buf_;
    dd.out_draft_probs = draft_probs_buf_;
    dd.out_draft_k     = draft_k_buf_;
    dd.anchor_pos      = anchor_pos;
    dd.max_k           = std::min(max_k, kDsparkMaxDraft);
    dd.cum_cut         = cum_cut;
    dd.step_tau        = step_tau;
    dd.temperature     = temperature;
    dd.rng_seed        = rng_seed;

    kernels_.encode_dspark_draft(stream_, dd);

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;
    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    {
        static const bool kProfStep = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
        static uint32_t s_step_n = 0;
        if (kProfStep) {
            ++s_step_n;
            if (s_step_n >= 3u && s_step_n <= 6u) {
                std::fprintf(stderr, "[DYNAMO_STEP_GPU dspark step=%u] last_gpu_ms=%.3f dispatches=%u\n",
                             s_step_n,
                             stream_.last_gpu_duration_us() * 1e-3,
                             stream_.dispatches_in_current_frame());
            }
        }
    }

    uint32_t k = 0;
    if (draft_k_buf_.host_ptr) {
        std::memcpy(&k, draft_k_buf_.host_ptr, sizeof(uint32_t));
    }
    k = std::min(k, dd.max_k);
    if (k > 0) {
        if (out_draft_ids && draft_ids_buf_.host_ptr) {
            std::memcpy(out_draft_ids, draft_ids_buf_.host_ptr, k * sizeof(int32_t));
        }
        if (out_draft_probs && draft_probs_buf_.host_ptr) {
            std::memcpy(out_draft_probs, draft_probs_buf_.host_ptr, k * sizeof(float));
        }
    }
    if (out_draft_k) *out_draft_k = k;
    return Status::Ok();
}

Status InklingGraph::run_batched_dflash_draft(SequenceKVState* const* slots,
                                              const int32_t* anchor_tokens,
                                              const uint32_t* anchor_positions,
                                              uint32_t max_k,
                                              uint32_t batch_size,
                                              float temperature,
                                              uint64_t rng_seed,
                                              uint32_t ignore_eos_mask,
                                              uint32_t out_stride,
                                              int32_t* out_draft_ids,
                                              float* out_draft_probs,
                                              uint32_t* out_draft_ks,
                                              std::function<void()> on_gpu_in_flight,
                                              const float* per_stream_temps,
                                              const uint64_t* per_stream_seeds,
                                              float* out_draft_cums) {
    if (!use_dflash_ || batch_size == 0u || max_k == 0u || out_stride == 0u) {
        if (out_draft_ks) {
            for (uint32_t b = 0u; b < batch_size; ++b) out_draft_ks[b] = 0u;
        }
        if (on_gpu_in_flight) on_gpu_in_flight();
        return Status::Ok();
    }
    auto* comp = comp_kernels_;
    if (!comp || !comp->dflash().is_ready() || batch_size > 16u) {
        return Status::Err(ErrorCode::InvalidArgument, "run_batched_dflash_draft: DFlash2 not initialized or B > 16");
    }
    const uint32_t cap_k = (DFlash2Drafter::kMaxBlockRows / batch_size) - 1u;
    const uint32_t k_eff = std::min({max_k, cap_k, out_stride});
    if (k_eff == 0u) {
        if (out_draft_ks) {
            for (uint32_t b = 0u; b < batch_size; ++b) out_draft_ks[b] = 0u;
        }
        if (on_gpu_in_flight) on_gpu_in_flight();
        return Status::Ok();
    }

    if (token_ids_in_.host_ptr) {
        std::memcpy(token_ids_in_.host_ptr, anchor_tokens, batch_size * sizeof(int32_t));
    }

    Status st = stream_.begin_frame();
    if (!st.ok()) return st;

    flush_pending_dspark_taps_in_frame(nullptr);

    if (comp->dflash().use_embed_norm() && has_embed_pipeline_) {
        encode_embed_norm(token_ids_in_, batch_size, anchor_embed_buf_);
    } else {
        comp->dflash().encode_lookup_embed(
            stream_, token_ids_in_, batch_size, weights_.globals().embed, anchor_embed_buf_);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    DFlashBatchedDraftDispatch dd{};
    dd.anchor_embeds   = anchor_embed_buf_;
    dd.mask_embed      = dflash_mask_embed_buf_;
    dd.out_draft_ids   = draft_ids_buf_;
    dd.out_draft_probs = draft_probs_buf_;
    dd.out_draft_k     = draft_k_buf_;
    dd.B               = batch_size;
    dd.max_k           = k_eff;
    for (uint32_t b = 0u; b < batch_size; ++b) {
        dd.slot_idxs[b]  = slots[b]->seq_id;
        dd.anchor_pos[b] = anchor_positions[b];
        dd.anchor_tok[b] = anchor_tokens[b];
    }
    dd.temperature     = temperature;
    dd.rng_seed        = rng_seed;
    dd.ignore_eos_mask = ignore_eos_mask;
    if (per_stream_temps != nullptr || per_stream_seeds != nullptr) {
        dd.use_per_stream_sampling = true;
        for (uint32_t b = 0u; b < batch_size; ++b) {
            dd.stream_temp[b] = per_stream_temps ? per_stream_temps[b] : temperature;
            dd.stream_seed[b] = per_stream_seeds ? per_stream_seeds[b] : rng_seed;
        }
    }

    comp->dflash().encode_draft_batched(stream_, dd);

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;

    if (on_gpu_in_flight) {
        on_gpu_in_flight();
    }

    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    {
        static const bool kProfStep = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
        static uint32_t s_step_n = 0;
        if (kProfStep) {
            ++s_step_n;
            if (s_step_n >= 3u && s_step_n <= 6u) {
                std::fprintf(stderr, "[DYNAMO_STEP_GPU dflash B=%u K=%u step=%u] last_gpu_ms=%.3f dispatches=%u\n",
                             batch_size, k_eff, s_step_n,
                             stream_.last_gpu_duration_us() * 1e-3,
                             stream_.dispatches_in_current_frame());
            }
        }
    }

    const auto* ks_ptr    = static_cast<const uint32_t*>(draft_k_buf_.host_ptr);
    const auto* ids_ptr   = static_cast<const int32_t*>(draft_ids_buf_.host_ptr);
    const auto* probs_ptr = static_cast<const float*>(draft_probs_buf_.host_ptr);
    const auto* cums_ptr  = comp->dflash().last_draft_cums();
    for (uint32_t b = 0u; b < batch_size; ++b) {
        const uint32_t kb = ks_ptr ? std::min(ks_ptr[b], k_eff) : 0u;
        if (out_draft_ks) out_draft_ks[b] = kb;
        if (kb > 0u) {
            if (out_draft_ids && ids_ptr) {
                std::memcpy(out_draft_ids + static_cast<size_t>(b) * out_stride,
                            ids_ptr + static_cast<size_t>(b) * k_eff, kb * sizeof(int32_t));
            }
            if (out_draft_probs && probs_ptr) {
                std::memcpy(out_draft_probs + static_cast<size_t>(b) * out_stride,
                            probs_ptr + static_cast<size_t>(b) * k_eff, kb * sizeof(float));
            }
            if (out_draft_cums && cums_ptr) {
                std::memcpy(out_draft_cums + static_cast<size_t>(b) * out_stride,
                            cums_ptr + static_cast<size_t>(b) * k_eff, kb * sizeof(float));
            }
        }
    }
    return Status::Ok();
}

Status InklingGraph::run_dflash_draft(SequenceKVState& slot,
                                      int32_t anchor_token,
                                      uint32_t anchor_pos,
                                      uint32_t max_k,
                                      float temperature,
                                      uint64_t rng_seed,
                                      bool ignore_eos,
                                      int32_t* out_draft_ids,
                                      float* out_draft_probs,
                                      uint32_t* out_draft_k,
                                      std::function<void()> on_gpu_in_flight) {
    SequenceKVState* slot_ptr = &slot;
    return run_batched_dflash_draft(
        &slot_ptr, &anchor_token, &anchor_pos, max_k, 1u,
        temperature, rng_seed, ignore_eos ? 1u : 0u, std::max(max_k, 1u),
        out_draft_ids, out_draft_probs, out_draft_k, std::move(on_gpu_in_flight));
}

Status InklingGraph::run_dflash_draft_tree(SequenceKVState& slot,
                                           int32_t anchor_token,
                                           uint32_t anchor_pos,
                                           uint32_t max_k,
                                           const DFlashTreeConfig& tree_cfg,
                                           float temperature,
                                           uint64_t rng_seed,
                                           bool ignore_eos,
                                           DFlashTreePlan* out_plan,
                                           int32_t* out_trunk_ids,
                                           float* out_trunk_probs,
                                           uint32_t* out_trunk_k,
                                           std::function<void()> on_gpu_in_flight) {
    if (!use_dflash_ || max_k == 0u || !out_plan) {
        if (on_gpu_in_flight) on_gpu_in_flight();
        if (out_trunk_k) *out_trunk_k = 0u;
        if (out_plan) {
            *out_plan = DFlashTreePlan{};
            out_plan->token_ids[0] = anchor_token;
            out_plan->pos_lane[0]  = anchor_pos;
            out_plan->ancestor_mask[0] = 1u;
            out_plan->R = 1u;
        }
        return Status::Ok();
    }
    auto* comp = comp_kernels_;
    if (!comp || !comp->dflash().is_ready()) {
        return Status::Err(ErrorCode::InvalidArgument, "run_dflash_draft_tree: DFlash2 not initialized");
    }
    const uint32_t k_eff = std::min<uint32_t>(max_k, DFlash2Drafter::kMaxBlockRows - 1u);

    if (token_ids_in_.host_ptr) {
        std::memcpy(token_ids_in_.host_ptr, &anchor_token, sizeof(int32_t));
    }

    Status st = stream_.begin_frame();
    if (!st.ok()) return st;

    flush_pending_dspark_taps_in_frame(nullptr);

    if (comp->dflash().use_embed_norm() && has_embed_pipeline_) {
        encode_embed_norm(token_ids_in_, 1u, anchor_embed_buf_);
    } else {
        comp->dflash().encode_lookup_embed(
            stream_, token_ids_in_, 1u, weights_.globals().embed, anchor_embed_buf_);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    DFlashDraftDispatch dd{};
    dd.anchor_embed    = anchor_embed_buf_;
    dd.mask_embed      = dflash_mask_embed_buf_;
    dd.out_draft_ids   = draft_ids_buf_;
    dd.out_draft_probs = draft_probs_buf_;
    dd.out_draft_k     = draft_k_buf_;
    dd.slot_idx        = slot.seq_id;
    dd.anchor_pos      = anchor_pos;
    dd.anchor_tok      = anchor_token;
    dd.max_k           = k_eff;
    dd.temperature     = temperature;
    dd.rng_seed        = rng_seed;
    dd.ignore_eos      = ignore_eos;

    comp->dflash().encode_draft_tree(stream_, dd, tree_cfg);

    uint64_t ev = 0;
    st = stream_.commit(&ev);
    if (!st.ok()) return st;
    if (on_gpu_in_flight) on_gpu_in_flight();
    st = stream_.wait_event(ev);
    if (!st.ok()) return st;

    const auto* ks_ptr    = static_cast<const uint32_t*>(draft_k_buf_.host_ptr);
    const auto* ids_ptr   = static_cast<const int32_t*>(draft_ids_buf_.host_ptr);
    const auto* probs_ptr = static_cast<const float*>(draft_probs_buf_.host_ptr);
    const uint32_t kb = ks_ptr ? std::min(ks_ptr[0], k_eff) : 0u;
    if (out_trunk_k) *out_trunk_k = kb;
    if (kb > 0u) {
        if (out_trunk_ids && ids_ptr) {
            std::memcpy(out_trunk_ids, ids_ptr, kb * sizeof(int32_t));
        }
        if (out_trunk_probs && probs_ptr) {
            std::memcpy(out_trunk_probs, probs_ptr, kb * sizeof(float));
        }
    }
    *out_plan = comp->dflash().read_tree_plan(anchor_pos, kb);
    return Status::Ok();
}

void InklingGraph::reset_dflash_slot(uint32_t slot_idx, uint32_t valid_pos_lo) noexcept {
    if (!use_dflash_) return;
    if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(&kernels_)) {
        comp->dflash().reset_slot(slot_idx, valid_pos_lo);
    }
}

Status InklingGraph::eval_prompt_logprobs(SequenceKVState& slot,
                                          const std::vector<int32_t>& prompt_tokens,
                                          uint32_t top_k,
                                          PromptLogprobsResult* out) {
    if (!out || prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: empty prompt or null out");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t N = static_cast<uint32_t>(prompt_tokens.size());
    const uint32_t K = std::min<uint32_t>(top_k, 64u);
    const uint32_t D = weights_.config().dims.hidden_size;

    Status st = kv_mgr_.ensure_capacity(slot, N);
    if (!st.ok()) return st;

    out->prompt_token_ids = prompt_tokens;
    out->rows.clear();
    out->rows.resize(N); // rows[0] remains empty -> serialized as JSON `null` per engine.hpp!

    if (N == 1u) {
        const auto t1 = std::chrono::steady_clock::now();
        out->eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return Status::Ok();
    }

    // Teacher-forced chunked evaluation: positions [0 .. N-2] predict targets prompt_tokens[1 .. N-1].
    const uint32_t total_eval = N - 1u;
    const uint32_t chunk_cap  = std::min<uint32_t>({cfg_.prefill_chunk, max_chunk_rows_, max_plp_rows_});
    uint32_t pos = 0;

    while (pos < total_eval) {
        const uint32_t chunk = std::min(chunk_cap, total_eval - pos);

        st = stream_.begin_frame();
        if (!st.ok()) return st;
        flush_pending_dspark_taps_in_frame(nullptr);

        st = encode_forward_48_visits(slot, prompt_tokens.data() + pos, chunk, pos,
                                      /*open_verify=*/false, /*export_dspark_taps=*/false, nullptr);
        if (!st.ok()) return st;

        // Compute pre-softcap logits for all `chunk` rows in this slice
        LmHeadFullDispatch lm{};
        lm.hidden     = h_final_buf_.slice(0, static_cast<uint64_t>(chunk) * D * 2ULL);
        lm.unembed    = weights_.globals().unembed;
        lm.out_logits = logits_buf_;
        lm.num_rows   = chunk;
        lm.exact_rows = (chunk <= 8u);
        kernels_.encode_lm_head_full(stream_, lm);
        stream_.stage_barrier(StageBarrier::DispatchToDispatch);

        // Target token IDs for positions [pos .. pos+chunk-1] are prompt_tokens[pos+1 .. pos+chunk]
        if (plp_prompt_ids_.host_ptr) {
            std::memcpy(plp_prompt_ids_.host_ptr, prompt_tokens.data() + pos + 1u, chunk * sizeof(int32_t));
        }

        PromptLogprobsTopKDispatch pd{};
        pd.logits            = logits_buf_;
        pd.prompt_ids        = plp_prompt_ids_;
        pd.out_topk_ids      = plp_out_ids_;
        pd.out_topk_logprobs = plp_out_logprobs_;
        pd.out_topk_ranks    = plp_out_ranks_;
        pd.num_tokens        = chunk;
        pd.top_k             = K;
        kernels_.encode_prompt_logprobs(stream_, pd);

        uint64_t ev = 0;
        st = stream_.commit(&ev);
        if (!st.ok()) return st;
        st = stream_.wait_event(ev);
        if (!st.ok()) return st;

        slot.seq_len = pos + chunk;

        const auto* o_ids = static_cast<const int32_t*>(plp_out_ids_.host_ptr);
        const auto* o_lps = static_cast<const float*>(plp_out_logprobs_.host_ptr);
        const auto* o_rks = static_cast<const int32_t*>(plp_out_ranks_.host_ptr);
        if (o_ids && o_lps && o_rks) {
            const uint32_t stride = K + 1u;
            for (uint32_t r = 0; r < chunk; ++r) {
                auto& row_vec = out->rows[pos + r + 1u];
                row_vec.clear();
                row_vec.reserve(stride);
                const int32_t actual_tok = prompt_tokens[pos + r + 1u];
                bool seen_actual = false;
                for (uint32_t j = 0; j < K; ++j) {
                    LogprobEntry e{};
                    e.token_id = o_ids[r * stride + j];
                    e.logprob  = o_lps[r * stride + j];
                    e.rank     = o_rks[r * stride + j];
                    if (e.token_id == actual_tok) seen_actual = true;
                    row_vec.push_back(e);
                }
                if (!seen_actual) {
                    LogprobEntry act{};
                    act.token_id = o_ids[r * stride + K];
                    act.logprob  = o_lps[r * stride + K];
                    act.rank     = o_rks[r * stride + K];
                    row_vec.push_back(act);
                }
            }
        }
        pos += chunk;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out->eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Status::Ok();
}

// ============================================================================
// InklingEngine — Top-Level Async Inference Engine & Speculative Cascade Facade
// ============================================================================
InklingEngine::InklingEngine(EngineConfig cfg, OwnedDeps deps)
    : cfg_(std::move(cfg)), deps_(std::move(deps)) {
    ab_spec_enabled_.store(cfg_.spec.mode != SpecMode::Off, std::memory_order_relaxed);
    ab_head_screen_enabled_.store(cfg_.spec.enable_head_screen, std::memory_order_relaxed);
    slots_.resize(std::min<uint32_t>(std::max<uint32_t>(1u, cfg_.max_num_seqs), 64u));
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        slots_[i].id = i;
    }
    metrics_.spec_enabled = (cfg_.spec.mode != SpecMode::Off);
}

InklingEngine::~InklingEngine() {
    stop();
}

Status InklingEngine::init() {
    if (!deps_.weights || !deps_.device || !deps_.stream || !deps_.kernels || !deps_.kv_mgr || !deps_.arena) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingEngine::init: missing dependency");
    }

    if (auto* comp = dynamic_cast<CompositeKernelRegistry*>(deps_.kernels.get())) {
        if (deps_.weights->dspark().loaded) {
            comp->dspark().bind_weights(&deps_.weights->dspark());
        }
        const auto& gw = deps_.weights->globals();
        if (gw.has_head_screen && gw.screen_fp8.valid()) {
            QuantWeightView fp8v{};
            fp8v.data       = gw.screen_fp8;
            fp8v.scales     = gw.screen_scale;
            fp8v.rows       = deps_.weights->config().dims.vocab_size_real;
            fp8v.cols       = deps_.weights->config().dims.hidden_size;
            fp8v.quant_kind = QuantKind::FP8_HeadScreen;
            comp->dspark().bind_target_fp8_unembed(fp8v);
        } else if (gw.unembed.quant_kind == QuantKind::FP8_PerRow && gw.unembed.data.valid()) {
            comp->dspark().bind_target_fp8_unembed(gw.unembed);
        }
    }

    graph_ = std::make_unique<InklingGraph>(
        cfg_, *deps_.weights, *deps_.device, *deps_.stream,
        *deps_.kernels, *deps_.kv_mgr, *deps_.arena);
    Status st = graph_->init();
    if (!st.ok()) return st;

    ready_.store(true, std::memory_order_release);
    return Status::Ok();
}

Status InklingEngine::start() {
    if (!ready_.load(std::memory_order_acquire)) {
        Status st = init();
        if (!st.ok()) return st;
    }
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true)) {
        return Status::Ok();
    }
    stop_requested_.store(false, std::memory_order_release);
    worker_thread_ = std::thread(&InklingEngine::worker_loop, this);
    return Status::Ok();
}

void InklingEngine::stop() {
    if (!running_.exchange(false)) return;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stop_requested_.store(true, std::memory_order_release);
    }
    queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

Status InklingEngine::submit(GenerationRequest req, TokenCallback on_event) {
    if (!ready_.load(std::memory_order_acquire)) {
        return Status::Err(ErrorCode::Busy, "Engine not ready");
    }
    if (req.prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "Empty prompt_tokens");
    }
    if (req.prompt_tokens.size() >= cfg_.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "Prompt length exceeds max_model_len");
    }

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        pending_.push_back(QueuedRequest{std::move(req), std::move(on_event)});
        std::lock_guard<std::mutex> slk(state_mu_);
        metrics_.requests_waiting = pending_.size();
    }
    queue_cv_.notify_one();
    return Status::Ok();
}

Status InklingEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                           uint32_t top_k,
                                           PromptLogprobsResult* out) {
    if (!ready_.load(std::memory_order_acquire)) {
        return Status::Err(ErrorCode::Busy, "Engine not ready");
    }
    std::lock_guard<std::mutex> exec_lk(exec_mu_);
    uint32_t free_slot_id = 0u;
    bool found_free = false;
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].is_processing) {
                free_slot_id = i;
                found_free = true;
                slots_[i].is_processing = true;
                break;
            }
        }
    }
    if (!found_free) {
        return Status::Err(ErrorCode::Busy, "All KV slots busy during eval_prompt_logprobs");
    }
    SequenceKVState* slot = nullptr;
    Status st = deps_.kv_mgr->acquire_slot(free_slot_id, &slot);
    if (st.ok()) {
        st = graph_->eval_prompt_logprobs(*slot, prompt_tokens, top_k, out);
        deps_.kv_mgr->release_slot(free_slot_id);
    }
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        slots_[free_slot_id].is_processing = false;
    }
    return st;
}

Status InklingEngine::set_runtime_ab_flags(bool spec_enabled,
                                           bool head_screen_enabled,
                                           float cut_override) {
    ab_spec_enabled_.store(spec_enabled, std::memory_order_relaxed);
    ab_head_screen_enabled_.store(head_screen_enabled, std::memory_order_relaxed);
    ab_cut_override_.store(cut_override, std::memory_order_relaxed);
    if (graph_) {
        graph_->set_head_screen_enabled(head_screen_enabled);
    }
    std::lock_guard<std::mutex> lk(state_mu_);
    metrics_.spec_enabled = spec_enabled && (cfg_.spec.mode != SpecMode::Off);
    return Status::Ok();
}

PrometheusSnapshot InklingEngine::metrics_snapshot() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    PrometheusSnapshot snap = metrics_;
    if (deps_.kv_mgr) {
        snap.kv_pages_used            = deps_.kv_mgr->pages_used();
        snap.kv_pages_total           = deps_.kv_mgr->pages_total();
        snap.ssd_cache_hits_total     = deps_.kv_mgr->ssd_hits_total();
        snap.ssd_cache_read_bytes_tot = deps_.kv_mgr->ssd_read_bytes_total();
        snap.ssd_cache_read_secs_tot  = deps_.kv_mgr->ssd_read_seconds_total();
    }
    return snap;
}

std::vector<SlotStatus> InklingEngine::slots_status() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return slots_;
}

ServerInfo InklingEngine::server_info() const {
    ServerInfo info{};
    info.model_id           = cfg_.served_model_name;
    info.model_root         = cfg_.model_path;
    info.git_sha            = "dev";
    info.weight_tier        = weight_tier_name(deps_.weights->config().weight_tier);
    info.draft_tier         = draft_tier_name(deps_.weights->config().draft_tier);
    info.kv_dtype           = kv_dtype_name(cfg_.kv_dtype);
    if (graph_ && graph_->has_dflash()) {
        if (graph_->dflash_tree_enabled()) {
            info.spec_mode = graph_->dflash_only() ? "dflash-tree"
                               : ((cfg_.spec.mode == SpecMode::Cascade) ? "dflash-tree-cascade" : "dflash-tree");
        } else {
            info.spec_mode = "dflash-chain";
        }
        info.spec_max_k = graph_->dflash_k();
        info.dflash_prec = graph_->dflash_prec_name();
    } else {
        info.spec_mode  = spec_mode_name(cfg_.spec.mode);
        info.spec_max_k = cfg_.spec.max_draft_k;
    }
    info.system_fingerprint = build_system_fingerprint(deps_.weights->config(), cfg_, info.git_sha);
    info.max_model_len      = cfg_.max_model_len;
    info.max_num_seqs       = cfg_.max_num_seqs;
    info.prefill_chunk      = cfg_.prefill_chunk;
    info.busy_chunk         = cfg_.busy_chunk;
    info.ssd_cache_on       = !cfg_.ssd_cache_dir.empty();
    return info;
}

const char* InklingGraph::dflash_prec_name() const noexcept {
    if (!use_dflash_) return "";
    const auto* comp = dynamic_cast<const CompositeKernelRegistry*>(&kernels_);
    return (comp && comp->dflash().is_ready()) ? comp->dflash().prec_name() : "";
}

uint32_t next_adaptive_draft_k(float* k_ema,
                               uint32_t k_used,
                               uint32_t proposed,
                               uint32_t accepted,
                               uint32_t k_min,
                               uint32_t k_max) noexcept {
    if (k_min > k_max) std::swap(k_min, k_max);
    if (!k_ema) return std::clamp(k_used, k_min, k_max);
    float target = *k_ema;
    if (proposed == 0u) {
        target = static_cast<float>(k_min);
    } else if (accepted >= proposed && proposed >= k_used) {
        target = std::min(static_cast<float>(k_max), static_cast<float>(k_used) + 3.0f);
    } else if (accepted >= proposed) {
        target = std::clamp(static_cast<float>(accepted) + 2.0f,
                            static_cast<float>(k_min), static_cast<float>(k_max));
    } else if (k_used > 1u && accepted + 1u >= k_used && k_used < k_max) {
        target = std::min(static_cast<float>(k_max), static_cast<float>(k_used) + 1.5f);
    } else {
        target = std::clamp(static_cast<float>(accepted) + 1.5f,
                            static_cast<float>(k_min), static_cast<float>(k_max));
    }
    *k_ema = std::clamp(0.65f * (*k_ema) + 0.35f * target,
                        static_cast<float>(k_min), static_cast<float>(k_max));
    return std::clamp(static_cast<uint32_t>(std::lround(*k_ema)), k_min, k_max);
}

struct InklingEngine::ActiveSequence {
    enum class Phase { Prefilling, Decoding };

    QueuedRequest                         item;
    uint32_t                              slot_idx        = 0;
    SequenceKVState*                      kv_slot         = nullptr;
    Phase                                 phase           = Phase::Prefilling;
    uint32_t                              prompt_len      = 0;
    uint32_t                              prefill_pos     = 0;
    uint32_t                              cur_pos         = 0;
    int32_t                               cur_tok         = 0;
    bool                                  dspark_prefill_ok = true;
    bool                                  dspark_synced   = false;
    bool                                  prefill_started = false;
    bool                                  pending_prompt_snapshot = false;
    bool                                  pending_sam_ingest      = false;
    int32_t                               sam_first_tok           = 0;
    bool                                  visible_token_emitted   = false;
    RequestMetrics                        rm{};
    std::chrono::steady_clock::time_point t_prefill0{};
    std::chrono::steady_clock::time_point t_dec0{};
    std::unique_ptr<SuffixAutomaton>      sam;
    AdaptiveSpecState                     spec_state{};
    float                                 batch_acc_ema   = 0.65f;
    uint32_t                              batch_dspark_skip = 0u;
    float                                 dflash_k_ema    = 7.0f;
    float                                 dspark_k_ema    = 6.0f;
    uint8_t                               dflash_full_streak = 0u;
    uint8_t                               dflash_cold_streak = 0u;
    uint8_t                               dflash_probe_cooldown = 0u;
};

void InklingEngine::admit_requests(std::vector<ActiveSequence>& active,
                                   std::vector<bool>& slot_used,
                                   uint32_t max_batch) {
    std::deque<QueuedRequest> popped;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (!pending_.empty() && active.size() + popped.size() < max_batch) {
            popped.push_back(std::move(pending_.front()));
            pending_.pop_front();
        }
        if (!popped.empty()) {
            std::lock_guard<std::mutex> slk(state_mu_);
            metrics_.requests_waiting = pending_.size();
        }
    }
    if (popped.empty()) return;

    while (!popped.empty()) {
        QueuedRequest qr = std::move(popped.front());
        popped.pop_front();

        if (qr.req.cancel_flag && qr.req.cancel_flag->load(std::memory_order_acquire)) {
            if (qr.cb) {
                TokenStreamEvent ev{};
                ev.finish_reason = FinishReason::Cancelled;
                ev.metrics.prompt_tokens = static_cast<uint32_t>(qr.req.prompt_tokens.size());
                qr.cb(ev);
            }
            continue;
        }

        uint32_t slot_idx = max_batch;
        for (uint32_t i = 0; i < max_batch; ++i) {
            if (!slot_used[i]) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx >= max_batch) break;
        slot_used[slot_idx] = true;

        const uint32_t prompt_len = static_cast<uint32_t>(qr.req.prompt_tokens.size());
        ActiveSequence seq{};
        seq.item       = std::move(qr);
        seq.slot_idx   = slot_idx;
        seq.prompt_len = prompt_len;
        seq.rm.prompt_tokens = prompt_len;
        seq.spec_state = adaptive_spec_;
        seq.spec_state.t1_ms_ema = 0.0; // Anchor per-request T1 to current prompt length & thermal state

        Status st;
        PrefixMatch pm{};
        {
            std::lock_guard<std::mutex> exec_lk(exec_mu_);
            st = deps_.kv_mgr->acquire_slot(slot_idx, &seq.kv_slot);
            if (st.ok() && cfg_.enable_prefix_cache) {
                st = deps_.kv_mgr->lookup_and_restore(
                    *seq.kv_slot, *deps_.stream,
                    seq.item.req.prompt_tokens.data(), prompt_len, &pm);
            }
            if (!st.ok()) {
                if (seq.kv_slot != nullptr) {
                    deps_.kv_mgr->release_slot(slot_idx);
                }
            } else {
                if (cfg_.enable_prefix_cache) {
                    seq.prefill_pos       = (pm.matched_tokens < prompt_len) ? pm.matched_tokens : (prompt_len - 1u);
                    seq.rm.cached_tokens  = seq.prefill_pos;
                    seq.rm.ssd_load_ms    = pm.ssd_load_ms;
                    seq.rm.ssd_read_bytes = pm.ssd_read_bytes;
                }
                if (seq.kv_slot != nullptr) {
                    graph_->reset_dflash_slot(seq.kv_slot->seq_id, seq.prefill_pos);
                }
                active.push_back(std::move(seq));
                std::lock_guard<std::mutex> slk(state_mu_);
                if (cfg_.enable_prefix_cache) {
                    metrics_.prefix_cache_queries_tot += 1;
                    if (pm.matched_tokens > 0) metrics_.prefix_cache_hits_total += 1;
                }
                slots_[slot_idx].is_processing  = true;
                slots_[slot_idx].n_ctx          = cfg_.max_model_len;
                slots_[slot_idx].prompt_tokens  = prompt_len;
                slots_[slot_idx].cached_tokens  = active.back().rm.cached_tokens;
                slots_[slot_idx].decoded_tokens = 0;
                metrics_.requests_running       = active.size();
            }
        }
        if (!st.ok()) {
            slot_used[slot_idx] = false;
            if (seq.item.cb) {
                TokenStreamEvent ev{};
                ev.finish_reason = FinishReason::Error;
                ev.metrics       = seq.rm;
                ev.error_message = st.message;
                seq.item.cb(ev);
            }
            continue;
        }
    }
}

void InklingEngine::capture_pending_snapshot_locked(ActiveSequence& seq) {
    if (!seq.pending_prompt_snapshot) return;
    seq.pending_prompt_snapshot = false;
    if (!cfg_.enable_ring_snapshots || seq.kv_slot == nullptr || seq.item.req.prompt_tokens.empty()) return;
    const auto ts0 = std::chrono::steady_clock::now();
    (void)deps_.kv_mgr->capture_prompt_snapshot(*seq.kv_slot, *deps_.stream,
                                                seq.item.req.prompt_tokens.data(), seq.prompt_len);
    static const bool kProfSnap = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
    if (kProfSnap) {
        const double snap_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ts0).count();
        std::fprintf(stderr, "[DYNAMO_SNAP_OVL slot=%u len=%u] %.2f ms\n", seq.slot_idx, seq.prompt_len, snap_ms);
    }
}

void InklingEngine::ensure_sam_ingested_locked(ActiveSequence& seq) {
    if (!seq.pending_sam_ingest) return;
    seq.pending_sam_ingest = false;
    if (!seq.sam) {
        seq.sam = SuffixAutomaton::create(cfg_.spec.suffix_min_ngram,
                                          cfg_.spec.suffix_confident_match,
                                          cfg_.spec.suffix_max_k,
                                          cfg_.spec.suffix_cooldown_steps);
        seq.sam->ingest(seq.item.req.prompt_tokens.data(), seq.item.req.prompt_tokens.size());
        seq.sam->ingest(&seq.sam_first_tok, 1u);
    }
}

void InklingEngine::finish_sequence(std::vector<ActiveSequence>& active,
                                    size_t idx,
                                    std::vector<bool>& slot_used,
                                    FinishReason reason,
                                    std::string err_msg,
                                    std::vector<int32_t> final_tokens) {
    ActiveSequence seq = std::move(active[idx]);
    active.erase(active.begin() + static_cast<std::ptrdiff_t>(idx));

    if (seq.spec_state.samples > adaptive_spec_.samples) {
        adaptive_spec_.row_slope_r = seq.spec_state.row_slope_r;
        adaptive_spec_.current_cut = seq.spec_state.current_cut;
        adaptive_spec_.samples     = seq.spec_state.samples;
    }

    if (seq.prefill_started && seq.phase == ActiveSequence::Phase::Decoding && seq.rm.decode_ms <= 0.0) {
        const auto now = std::chrono::steady_clock::now();
        seq.rm.decode_ms = std::chrono::duration<double, std::milli>(now - seq.t_dec0).count();
    }

    flush_deferred_emits();
    slot_used[seq.slot_idx] = false;
    {
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        capture_pending_snapshot_locked(seq);
        graph_->clear_pending_dspark_tap_for_slot(seq.kv_slot);
        deps_.kv_mgr->release_slot(seq.slot_idx);

        std::lock_guard<std::mutex> lk(state_mu_);
        slots_[seq.slot_idx].is_processing  = false;
        slots_[seq.slot_idx].decoded_tokens = seq.rm.completion_tokens;
        metrics_.prompt_tokens_total       += seq.rm.prompt_tokens;
        metrics_.generation_tokens_total   += seq.rm.completion_tokens;
        metrics_.requests_running           = active.size();
    }

    if (seq.item.cb) {
        TokenStreamEvent ev{};
        ev.token_ids     = std::move(final_tokens);
        ev.finish_reason = reason;
        ev.metrics       = seq.rm;
        ev.error_message = std::move(err_msg);
        seq.item.cb(ev);
    }
}

void InklingEngine::step_prefill_seq(std::vector<ActiveSequence>& active,
                                     size_t idx,
                                     std::vector<bool>& slot_used,
                                     uint32_t chunk_cap,
                                     bool allow_dspark) {
    ActiveSequence& seq = active[idx];
    const auto& req = seq.item.req;
    if (!seq.prefill_started) {
        seq.t_prefill0 = std::chrono::steady_clock::now();
        seq.prefill_started = true;
    }

    const uint32_t chunk = std::min(chunk_cap, seq.prompt_len - seq.prefill_pos);
    seq.dspark_prefill_ok = seq.dspark_prefill_ok && allow_dspark;
    const bool chunk_dspark = seq.dspark_prefill_ok && graph_->has_drafter();
    int32_t first_tok = 0;
    bool eos = false;
    Status st;
    {
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        st = graph_->run_prefill_step(*seq.kv_slot, req.prompt_tokens.data(), seq.prompt_len,
                                      seq.prefill_pos, chunk, req.sampling, BufferView{}, 0u,
                                      chunk_dspark, &first_tok, &eos);
    }
    if (!st.ok()) {
        finish_sequence(active, idx, slot_used, FinishReason::Error, st.message);
        return;
    }

    seq.prefill_pos += chunk;
    if (seq.prefill_pos < seq.prompt_len) {
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    seq.rm.prompt_ms = std::chrono::duration<double, std::milli>(now - seq.t_prefill0).count();
    seq.t_dec0 = now;
    seq.dspark_synced = seq.dspark_prefill_ok && graph_->has_drafter();

    static const bool kNoV010SnapOpt = []() -> bool {
        const char* e = std::getenv("DYNAMO_NO_V010_SNAP_OPT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    const bool v010_snap_opt = !kNoV010SnapOpt;

    seq.rm.completion_tokens = 1u;
    seq.cur_pos = seq.prompt_len;
    seq.cur_tok = first_tok;
    seq.phase   = ActiveSequence::Phase::Decoding;
    if (first_tok >= 0 && first_tok < 199998) {
        seq.visible_token_emitted = true;
    }

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        slots_[seq.slot_idx].decoded_tokens = seq.rm.completion_tokens;
    }

    const bool finished_on_first =
        eos || seq.rm.completion_tokens >= req.sampling.max_tokens || seq.cur_pos >= cfg_.max_model_len;
    const char* no_v012_pf_env = std::getenv("DYNAMO_NO_V012_PREFILL_OPT");
    const bool  v012_pf_on     = !(no_v012_pf_env != nullptr && no_v012_pf_env[0] != '\0' && std::strcmp(no_v012_pf_env, "0") != 0);
    bool emitted_first = false;
    if (v010_snap_opt && (!finished_on_first || v012_pf_on) && seq.item.cb) {
        TokenStreamEvent ev{};
        ev.token_ids = {first_tok};
        seq.item.cb(ev);
        emitted_first = true;
    }

    if (cfg_.enable_ring_snapshots) {
        if (!finished_on_first && v012_pf_on && graph_->has_dflash() && seq.dspark_synced) {
            // Overlap CPU LeafRingSnapshot memcpy with the upcoming GPU DFlash2 2048-tok prefill ingest + draft!
            seq.pending_prompt_snapshot = true;
        } else {
            const auto ts0 = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> exec_lk(exec_mu_);
            (void)deps_.kv_mgr->capture_prompt_snapshot(*seq.kv_slot, *deps_.stream,
                                                        req.prompt_tokens.data(), seq.prompt_len);
            static const bool kProfSnap = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
            if (kProfSnap) {
                const double snap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                std::fprintf(stderr, "[DYNAMO_SNAP slot=%u len=%u] %.2f ms\n", seq.slot_idx, seq.prompt_len, snap_ms);
            }
        }
    }

    const bool need_sam = !v010_snap_opt ||
                          (!finished_on_first && !graph_->dflash_only() &&
                           (cfg_.spec.mode == SpecMode::SuffixOnly || cfg_.spec.mode == SpecMode::Cascade));
    if (need_sam) {
        const char* no_v016_http_env = std::getenv("DYNAMO_NO_V016_HTTP_OPT");
        const bool  v016_http_opt    = !(no_v016_http_env != nullptr && no_v016_http_env[0] != '\0' &&
                                         std::strcmp(no_v016_http_env, "0") != 0);
        if (v016_http_opt && !finished_on_first && !seq.visible_token_emitted &&
            first_tok == kTokMsgModel && graph_->has_dflash() && seq.dspark_synced) {
            // v0.16.0: Defer SAM construction + prompt ingest off TTFT into Step 1 GPU overlap (strict 0-bit-diff!).
            seq.pending_sam_ingest = true;
            seq.sam_first_tok      = first_tok;
        } else {
            seq.sam = SuffixAutomaton::create(cfg_.spec.suffix_min_ngram,
                                              cfg_.spec.suffix_confident_match,
                                              cfg_.spec.suffix_max_k,
                                              cfg_.spec.suffix_cooldown_steps);
            seq.sam->ingest(req.prompt_tokens.data(), req.prompt_tokens.size());
            seq.sam->ingest(&first_tok, 1u);
        }
    }

    if (finished_on_first) {
        const FinishReason r = eos ? FinishReason::Stop : FinishReason::Length;
        finish_sequence(active, idx, slot_used, r, "", emitted_first ? std::vector<int32_t>{} : std::vector<int32_t>{first_tok});
        return;
    }

    if (!emitted_first && seq.item.cb) {
        TokenStreamEvent ev{};
        ev.token_ids = {first_tok};
        seq.item.cb(ev);
    }
}

void InklingEngine::step_prefill_packed(std::vector<ActiveSequence>& active,
                                         const std::vector<size_t>& chosen_idxs,
                                         const std::vector<uint32_t>& want_lens,
                                         std::vector<bool>& slot_used,
                                         const std::vector<bool>& allow_dspark_flags) {
    const uint32_t n = static_cast<uint32_t>(chosen_idxs.size());
    if (n == 0u) return;

    std::array<SequenceKVState*, 16>      slots{};
    std::array<const int32_t*, 16>        tok_ptrs{};
    std::array<uint32_t, 16>              total_lens{};
    std::array<uint32_t, 16>              positions{};
    std::array<uint32_t, 16>              chunks{};
    std::array<const SamplingParams*, 16> samplings{};
    std::array<uint32_t, 16>              gen_cnts{};
    std::array<bool, 16>                  export_ds{};
    std::array<int32_t, 16>               first_toks{};
    std::array<bool, 16>                  eos_flags{};

    for (uint32_t k = 0u; k < n; ++k) {
        ActiveSequence& seq = active[chosen_idxs[k]];
        const auto& req = seq.item.req;
        if (!seq.prefill_started) {
            seq.t_prefill0 = std::chrono::steady_clock::now();
            seq.prefill_started = true;
        }
        const uint32_t chunk = std::min(want_lens[k], seq.prompt_len - seq.prefill_pos);
        seq.dspark_prefill_ok = seq.dspark_prefill_ok && allow_dspark_flags[k];
        slots[k]      = seq.kv_slot;
        tok_ptrs[k]   = req.prompt_tokens.data();
        total_lens[k] = seq.prompt_len;
        positions[k]  = seq.prefill_pos;
        chunks[k]     = chunk;
        samplings[k]  = &req.sampling;
        gen_cnts[k]   = 0u;
        export_ds[k]  = seq.dspark_prefill_ok && graph_->has_drafter();
    }

    Status st;
    {
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        st = graph_->run_packed_prefill_step(slots.data(), tok_ptrs.data(), total_lens.data(),
                                             positions.data(), chunks.data(), samplings.data(),
                                             gen_cnts.data(), export_ds.data(),
                                             n, first_toks.data(), eos_flags.data());
    }
    if (!st.ok()) {
        std::vector<size_t> errs(chosen_idxs.begin(), chosen_idxs.end());
        std::sort(errs.begin(), errs.end());
        for (size_t i = errs.size(); i > 0; --i) {
            finish_sequence(active, errs[i - 1u], slot_used, FinishReason::Error, st.message);
        }
        return;
    }

    static const bool kNoV010SnapOpt = []() -> bool {
        const char* e = std::getenv("DYNAMO_NO_V010_SNAP_OPT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    const bool v010_snap_opt = !kNoV010SnapOpt;

    struct FinishedPrefillItem {
        size_t       idx;
        FinishReason reason;
        int32_t      first_tok;
    };
    std::vector<FinishedPrefillItem> to_finish;
    std::array<uint32_t, 16> done_ks{};
    std::array<bool, 16>     done_finished{};
    std::array<bool, 16>     done_emitted{};
    uint32_t                 n_done = 0u;

    const auto now = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < n; ++k) {
        ActiveSequence& seq = active[chosen_idxs[k]];
        const auto& req = seq.item.req;
        seq.prefill_pos += chunks[k];
        if (seq.prefill_pos < seq.prompt_len) continue;

        const int32_t first_tok = first_toks[k];
        const bool eos = eos_flags[k];

        seq.rm.prompt_ms = std::chrono::duration<double, std::milli>(now - seq.t_prefill0).count();
        seq.t_dec0 = now;
        seq.dspark_synced = seq.dspark_prefill_ok && graph_->has_drafter();
        seq.rm.completion_tokens = 1u;
        seq.cur_pos = seq.prompt_len;
        seq.cur_tok = first_tok;
        seq.phase   = ActiveSequence::Phase::Decoding;

        {
            std::lock_guard<std::mutex> lk(state_mu_);
            slots_[seq.slot_idx].decoded_tokens = seq.rm.completion_tokens;
        }

        const bool finished_on_first =
            eos || seq.rm.completion_tokens >= req.sampling.max_tokens || seq.cur_pos >= cfg_.max_model_len;
        bool emitted = false;
        if (v010_snap_opt && !finished_on_first && seq.item.cb) {
            TokenStreamEvent ev{};
            ev.token_ids = {first_tok};
            seq.item.cb(ev);
            emitted = true;
        }
        done_ks[n_done]       = k;
        done_finished[n_done] = finished_on_first;
        done_emitted[n_done]  = emitted;
        ++n_done;
    }

    for (uint32_t di = 0u; di < n_done; ++di) {
        const uint32_t k = done_ks[di];
        ActiveSequence& seq = active[chosen_idxs[k]];
        const auto& req = seq.item.req;
        const int32_t first_tok = first_toks[k];
        const bool eos = eos_flags[k];

        if (cfg_.enable_ring_snapshots) {
            const char* no_v012_pf_e = std::getenv("DYNAMO_NO_V012_PREFILL_OPT");
            const bool  v012_pf_pk   = !(no_v012_pf_e != nullptr && no_v012_pf_e[0] != '\0' && std::strcmp(no_v012_pf_e, "0") != 0);
            if (!done_finished[di] && v012_pf_pk && graph_->has_dflash() && seq.dspark_synced && active.size() < 4u) {
                seq.pending_prompt_snapshot = true;
            } else {
                const auto ts0 = std::chrono::steady_clock::now();
                std::lock_guard<std::mutex> exec_lk(exec_mu_);
                (void)deps_.kv_mgr->capture_prompt_snapshot(*seq.kv_slot, *deps_.stream,
                                                            req.prompt_tokens.data(), seq.prompt_len);
                static const bool kProfSnap = (std::getenv("DYNAMO_PROFILE_STAGES") != nullptr);
                if (kProfSnap) {
                    const double snap_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ts0).count();
                    std::fprintf(stderr, "[DYNAMO_SNAP slot=%u len=%u] %.2f ms\n", seq.slot_idx, seq.prompt_len, snap_ms);
                }
            }
        }

        const bool need_sam = !v010_snap_opt ||
                              (!done_finished[di] && !graph_->dflash_only() &&
                               (cfg_.spec.mode == SpecMode::SuffixOnly || cfg_.spec.mode == SpecMode::Cascade));
        if (need_sam) {
            seq.sam = SuffixAutomaton::create(cfg_.spec.suffix_min_ngram,
                                              cfg_.spec.suffix_confident_match,
                                              cfg_.spec.suffix_max_k,
                                              cfg_.spec.suffix_cooldown_steps);
            seq.sam->ingest(req.prompt_tokens.data(), req.prompt_tokens.size());
            seq.sam->ingest(&first_tok, 1u);
        }

        if (done_finished[di]) {
            to_finish.push_back({chosen_idxs[k], eos ? FinishReason::Stop : FinishReason::Length, first_tok});
        } else if (!done_emitted[di] && seq.item.cb) {
            TokenStreamEvent ev{};
            ev.token_ids = {first_tok};
            seq.item.cb(ev);
        }
    }

    std::sort(to_finish.begin(), to_finish.end(),
              [](const FinishedPrefillItem& a, const FinishedPrefillItem& b) { return a.idx < b.idx; });
    for (size_t i = to_finish.size(); i > 0; --i) {
        const auto& fi = to_finish[i - 1u];
        finish_sequence(active, fi.idx, slot_used, fi.reason, "", {fi.first_tok});
    }
}

void InklingEngine::step_solo_decode(std::vector<ActiveSequence>& active,
                                     size_t idx,
                                     std::vector<bool>& slot_used,
                                     bool allow_cascade) {
    ActiveSequence& seq = active[idx];
    const auto& req = seq.item.req;
    if (seq.rm.completion_tokens >= req.sampling.max_tokens || seq.cur_pos >= cfg_.max_model_len) {
        finish_sequence(active, idx, slot_used, FinishReason::Length, "");
        return;
    }

    static const bool sampled_spec_env = (std::getenv("DYNAMO_SAMPLED_SPEC") != nullptr &&
                                          std::strcmp(std::getenv("DYNAMO_SAMPLED_SPEC"), "0") != 0);
    const bool spec_active = allow_cascade &&
                             ab_spec_enabled_.load(std::memory_order_relaxed) &&
                             (cfg_.spec.mode != SpecMode::Off) &&
                             (req.sampling.temperature == 0.0f || cfg_.spec.sampled_spec || sampled_spec_env);
    const uint32_t rem_tokens = req.sampling.max_tokens - seq.rm.completion_tokens;
    const uint32_t rem_ctx    = cfg_.max_model_len - seq.cur_pos;

    std::array<int32_t, 16> draft_ids{};
    std::array<float, 16>   draft_probs{};
    DFlashTreePlan          tree_plan{};
    bool                    has_tree_plan  = false;
    uint32_t                draft_k        = 0;
    uint32_t                draft_cap_used = 0;
    bool                    from_suffix    = false;

    static const bool  kEnvDfKSet = (std::getenv("DYNAMO_DFLASH_K") != nullptr);
    static const char* kAdaptEnv  = std::getenv("DYNAMO_ADAPT_K");
    const bool adapt_k_on = (kAdaptEnv == nullptr || std::strcmp(kAdaptEnv, "0") != 0) &&
                            (cfg_.spec.max_draft_k >= 7u);
    const char* no_v014_http_env = std::getenv("DYNAMO_NO_V014_HTTP_FAST");
    const bool v014_http_fast    = !(no_v014_http_env != nullptr && no_v014_http_env[0] != '\0' &&
                                     std::strcmp(no_v014_http_env, "0") != 0);
    const char* no_v015_http_env = std::getenv("DYNAMO_NO_V015_HTTP_FAST");
    const bool v015_http_fast    = v014_http_fast &&
                                   !(no_v015_http_env != nullptr && no_v015_http_env[0] != '\0' &&
                                     std::strcmp(no_v015_http_env, "0") != 0);
    uint32_t fast_ttft_min_prompt = 1536u;
    if (const char* min_p_env = std::getenv("DYNAMO_V015_FAST_TTFT_MIN_PROMPT")) {
        if (min_p_env[0] != '\0') {
            fast_ttft_min_prompt = static_cast<uint32_t>(std::strtoul(min_p_env, nullptr, 10));
        }
    }
    const uint32_t uncached_prompt =
        (seq.prompt_len > seq.rm.cached_tokens) ? (seq.prompt_len - seq.rm.cached_tokens) : 0u;
    const bool allow_fast_ttft_r2 = v014_http_fast && (!v015_http_fast || uncached_prompt >= fast_ttft_min_prompt);
    bool fast_ttft_step = false;

    if (spec_active && rem_tokens > 1u && rem_ctx > 2u) {
        // v0.14.0/v0.15.0 Fast First-Visible-Token (`!DYNAMO_NO_V014_HTTP_FAST`, thresholded in v0.15.0):
        // Chat prompts end on `<|end_message|>` (no generation prompt), so prefill emits invisible
        // `<|message_model|>` (200001). On long uncached prompts (>= 1536 tokens, e.g. 4K/16K), speculate
        // `<|content_thinking|>` at R=2 (exact 0-bit-diff!) while keeping DFlash2 ingest + snapshot deferred
        // past TTFT (~-31 ms TTFT). On short prompts (< 1536 tokens: 128/GSM8K/1K), DFlash2 ingest is tiny
        // (~1-2 ms with v0.15.0 batched ingest), so running full K=7 draft + R=8 verify at Step 1 WITH
        // immediate TTFT flush (`need_immediate_ttft = true`) eliminates deferred ingest + extra R=2 step
        // from `decode_s` (+8..15 tok/s on 128/GSM8K/1K!). Rollback via `DYNAMO_NO_V015_HTTP_FAST=1`.
        if (allow_fast_ttft_r2 && !seq.visible_token_emitted &&
            seq.rm.completion_tokens == 1u && seq.cur_tok == kTokMsgModel) {
            // Live-verified on Inkling-2-Mini: ALL reasoning_effort levels (including "none") emit
            // `<|message_model|><|content_thinking|>` first! Speculating kTokContentThinking at R=2
            // accepts 100% and emits the first visible token in Step 1 (~14 ms instead of ~45-60 ms!).
            draft_ids[0]   = kTokContentThinking;
            draft_k        = 1u;
            from_suffix    = false;
            fast_ttft_step = true;
        }
        const uint32_t spec_cap = graph_->has_dflash() ? 15u : kDsparkMaxDraft;
        if (draft_k == 0u) ensure_sam_ingested_locked(seq);
        if (draft_k == 0u && seq.sam && !graph_->dflash_only() &&
            (cfg_.spec.mode == SpecMode::SuffixOnly || cfg_.spec.mode == SpecMode::Cascade)) {
            const uint32_t max_copy = std::min({cfg_.spec.suffix_max_k, rem_tokens - 1u, rem_ctx - 2u, spec_cap});
            draft_k = seq.sam->propose(draft_ids.data(), max_copy);
            draft_k = clamp_suffix_draft_k(draft_k);
            if (cfg_.spec.mode == SpecMode::Cascade && seq.dspark_synced && graph_->has_drafter() &&
                draft_k > 0u && draft_k < std::min<uint32_t>(3u, max_copy)) {
                draft_k = 0u;
            }
            if (draft_k > 0u) {
                from_suffix = true;
            }
        }
        if (draft_k == 0 && seq.dspark_synced && graph_->has_drafter() &&
            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade)) {
            Status dst;
            if (graph_->has_dflash()) {
                static const uint32_t kEnvAdaptMax = []() -> uint32_t {
                    if (const char* s = std::getenv("DYNAMO_ADAPT_K_MAX")) {
                        return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 4u, 15u);
                    }
                    return 7u;
                }();
                const uint32_t k_min_cur = (seq.dflash_cold_streak >= 5u) ? 4u : 7u;
                const uint32_t k_max_cur = (seq.dflash_full_streak >= 2u && seq.dflash_probe_cooldown == 0u) ? kEnvAdaptMax : 7u;
                const uint32_t k_target = (!kEnvDfKSet && adapt_k_on)
                    ? std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(seq.dflash_k_ema)), k_min_cur, k_max_cur)
                    : graph_->dflash_k();
                const uint32_t mk = std::min({k_target, rem_tokens - 1u, rem_ctx - 2u, 15u});
                draft_cap_used = mk;
                const bool ignore_eos_d = req.sampling.ignore_eos ||
                    ((seq.rm.completion_tokens + mk + 1u) <= req.sampling.min_tokens);
                if (graph_->dflash_tree_enabled_for_temp(req.sampling.temperature) &&
                    mk >= 2u && rem_tokens > 2u && rem_ctx > 3u) {
                    struct TreeEnvDefaults {
                        uint32_t max_r;
                        float    tau[2], alt[2], alt3[2], bpath[2], bpath3[2], ext_step[2], ext_path[2];
                        uint32_t max_s[2], max_depth[2];
                    };
                    static const TreeEnvDefaults kTreeEnv = []() {
                        auto ef = [](const char* name, float defv) -> float {
                            if (const char* s = std::getenv(name)) return std::strtof(s, nullptr);
                            return defv;
                        };
                        auto eu = [](const char* name, uint32_t defv) -> uint32_t {
                            if (const char* s = std::getenv(name)) return static_cast<uint32_t>(std::strtoul(s, nullptr, 10));
                            return defv;
                        };
                        TreeEnvDefaults d{};
                        d.max_r        = std::clamp<uint32_t>(eu("DYNAMO_DFLASH_TREE_MAX_R", 8u), 3u, 16u);
                        d.tau[0]       = ef("DYNAMO_DFLASH_TREE_TAU",      0.56f);
                        d.tau[1]       = ef("DYNAMO_DFLASH_TREE_TAU",      0.64f);
                        d.alt[0]       = ef("DYNAMO_DFLASH_TREE_ALT",      0.26f);
                        d.alt[1]       = ef("DYNAMO_DFLASH_TREE_ALT",      0.32f);
                        d.alt3[0]      = ef("DYNAMO_DFLASH_TREE_ALT3",     0.99f);
                        d.alt3[1]      = ef("DYNAMO_DFLASH_TREE_ALT3",     0.99f);
                        d.bpath[0]     = ef("DYNAMO_DFLASH_TREE_BPATH",    0.23f);
                        d.bpath[1]     = ef("DYNAMO_DFLASH_TREE_BPATH",    0.32f);
                        d.bpath3[0]    = ef("DYNAMO_DFLASH_TREE_BPATH3",   0.99f);
                        d.bpath3[1]    = ef("DYNAMO_DFLASH_TREE_BPATH3",   0.99f);
                        d.ext_step[0]  = ef("DYNAMO_DFLASH_TREE_EXT_STEP", 0.45f);
                        d.ext_step[1]  = ef("DYNAMO_DFLASH_TREE_EXT_STEP", 0.55f);
                        d.ext_path[0]  = ef("DYNAMO_DFLASH_TREE_EXT_PATH", 0.12f);
                        d.ext_path[1]  = ef("DYNAMO_DFLASH_TREE_EXT_PATH", 0.16f);
                        d.max_s[0]     = eu("DYNAMO_DFLASH_TREE_MAX_S",    1u);
                        d.max_s[1]     = eu("DYNAMO_DFLASH_TREE_MAX_S",    0u);
                        d.max_depth[0] = eu("DYNAMO_DFLASH_TREE_MAX_DEPTH",3u);
                        d.max_depth[1] = eu("DYNAMO_DFLASH_TREE_MAX_DEPTH",2u);
                        return d;
                    }();
                    const bool sampled_t = (req.sampling.temperature > 0.0f);
                    const int  ti        = sampled_t ? 1 : 0;

                    DFlashTreeConfig tcfg{};
                    tcfg.max_tree_rows    = std::min({kTreeEnv.max_r, rem_tokens, rem_ctx - 1u, 16u});
                    tcfg.tree_enabled     = (seq.dflash_cold_streak < 5u);
                    tcfg.tau_branch_top1  = kTreeEnv.tau[ti];
                    tcfg.tau_alt          = kTreeEnv.alt[ti];
                    tcfg.tau_alt3         = kTreeEnv.alt3[ti];
                    tcfg.tau_branch_path  = kTreeEnv.bpath[ti];
                    tcfg.tau_branch_path3 = kTreeEnv.bpath3[ti];
                    tcfg.tau_ext_step     = kTreeEnv.ext_step[ti];
                    tcfg.tau_ext_path     = kTreeEnv.ext_path[ti];
                    tcfg.max_branch_s     = kTreeEnv.max_s[ti];
                    tcfg.max_branch_depth = kTreeEnv.max_depth[ti];

                    std::lock_guard<std::mutex> exec_lk(exec_mu_);
                    dst = graph_->run_dflash_draft_tree(*seq.kv_slot, seq.cur_tok, seq.cur_pos, mk, tcfg,
                                                        req.sampling.temperature,
                                                        req.sampling.has_seed ? req.sampling.seed : 0ULL,
                                                        ignore_eos_d,
                                                        &tree_plan, draft_ids.data(), draft_probs.data(), &draft_k,
                                                        [this, &seq]() {
                                                            flush_deferred_emits();
                                                            capture_pending_snapshot_locked(seq);
                                                        });
                    capture_pending_snapshot_locked(seq);
                    flush_deferred_emits();
                    // Route T>0 linear-gate outputs (is_tree == false) through run_tree_verify_step too so
                    // Mode B reads tree_cand_{ids,probs}_view() written by dflash_tree_build (zero tree overhead when !is_tree).
                    has_tree_plan = dst.ok() &&
                        ((tree_plan.is_tree && tree_plan.R >= 3u) || (sampled_t && tree_plan.R >= 2u));
                } else {
                    std::lock_guard<std::mutex> exec_lk(exec_mu_);
                    dst = graph_->run_dflash_draft(*seq.kv_slot, seq.cur_tok, seq.cur_pos, mk,
                                                   req.sampling.temperature,
                                                   req.sampling.has_seed ? req.sampling.seed : 0ULL,
                                                   ignore_eos_d,
                                                   draft_ids.data(), draft_probs.data(), &draft_k,
                                                   [this, &seq]() {
                                                       flush_deferred_emits();
                                                       capture_pending_snapshot_locked(seq);
                                                   });
                    capture_pending_snapshot_locked(seq);
                    flush_deferred_emits();
                }
            } else {
                flush_deferred_emits();
                const float cut_ov = ab_cut_override_.load(std::memory_order_relaxed);
                const float cut = (cut_ov >= 0.0f) ? cut_ov : seq.spec_state.recommended_cut(cfg_.spec);
                const uint32_t k_target = adapt_k_on
                    ? std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(seq.dspark_k_ema)), 3u, 7u)
                    : cfg_.spec.max_draft_k;
                const uint32_t mk = std::min({k_target, rem_tokens - 1u, rem_ctx - 2u, kDsparkMaxDraft});
                draft_cap_used = mk;
                std::lock_guard<std::mutex> exec_lk(exec_mu_);
                dst = graph_->run_dspark_draft(*seq.kv_slot, seq.cur_tok, seq.cur_pos, mk, cut,
                                               cfg_.spec.per_step_tau, req.sampling.temperature,
                                               req.sampling.has_seed ? req.sampling.seed : 0ULL,
                                               draft_ids.data(), draft_probs.data(), &draft_k);
            }
            if (!dst.ok()) {
                finish_sequence(active, idx, slot_used, FinishReason::Error, dst.message);
                return;
            }
        }
    }

    if (draft_k > 0u || has_tree_plan) {
        SpecStepOutcome out{};
        Status st;
        if (has_tree_plan) {
            std::lock_guard<std::mutex> exec_lk(exec_mu_);
            capture_pending_snapshot_locked(seq);
            st = graph_->run_tree_verify_step(*seq.kv_slot, tree_plan, seq.cur_pos,
                                              req.sampling, BufferView{},
                                              seq.rm.completion_tokens, &out, nullptr,
                                              /*defer_dspark_ingest=*/seq.dspark_synced,
                                              /*capture_dspark_taps=*/seq.dspark_synced,
                                              [this]() { flush_deferred_emits(); });
            flush_deferred_emits();
        } else {
            // Mode B exact rejection sampling for DFlash2 T>0 (top-16 norm(max(0, p-q))); Mode A Gumbel-Max for DSpark/Suffix/fast_ttft.
            const float* verify_probs = (graph_->has_dflash() && req.sampling.temperature > 0.0f &&
                                         !from_suffix && !fast_ttft_step)
                ? draft_probs.data() : nullptr;
            std::lock_guard<std::mutex> exec_lk(exec_mu_);
            if (!fast_ttft_step) {
                capture_pending_snapshot_locked(seq);
            }
            st = graph_->run_spec_verify_step(*seq.kv_slot, seq.cur_tok, seq.cur_pos,
                                              draft_ids.data(), verify_probs,
                                              draft_k, req.sampling, BufferView{},
                                              seq.rm.completion_tokens, &out, nullptr,
                                              /*defer_dspark_ingest=*/seq.dspark_synced,
                                              /*capture_dspark_taps=*/seq.dspark_synced,
                                              [this, &seq, fast_ttft_step]() {
                                                  flush_deferred_emits();
                                                  if (fast_ttft_step) ensure_sam_ingested_locked(seq);
                                              },
                                              /*defer_pending_tap_flush=*/fast_ttft_step);
            ensure_sam_ingested_locked(seq);
            flush_deferred_emits();
        }
        if (!st.ok()) {
            finish_sequence(active, idx, slot_used, FinishReason::Error, st.message);
            return;
        }

        const uint32_t verify_rows_used = has_tree_plan ? tree_plan.R : (draft_k + 1u);
        const uint32_t trunk_proposed   = has_tree_plan ? tree_plan.trunk_k : out.draft_proposed;
        seq.spec_state.update(verify_rows_used, out.step_ms);
        if (!from_suffix && draft_cap_used > 0u && trunk_proposed > 0u) {
            if (graph_->has_dflash()) {
                if (seq.dflash_probe_cooldown > 0u) --seq.dflash_probe_cooldown;
                const bool high_accept = (draft_cap_used > 7u)
                    ? (out.draft_accepted >= 9u || out.draft_accepted >= draft_cap_used)
                    : (draft_cap_used >= 7u && out.draft_accepted >= draft_cap_used);
                if (high_accept) {
                    if (seq.dflash_full_streak < 255u) ++seq.dflash_full_streak;
                    seq.dflash_cold_streak = 0u;
                } else {
                    seq.dflash_full_streak = 0u;
                    // Crossing R=8 -> R>=9 doubles LG=8 union MoE passes; cooldown 16 steps if >7 didn't pay off.
                    if (draft_cap_used > 7u && out.draft_accepted < 9u) {
                        seq.dflash_k_ema = 7.0f;
                        seq.dflash_probe_cooldown = 16u;
                    }
                    if (trunk_proposed >= 5u && out.draft_accepted == 0u) {
                        if (seq.dflash_cold_streak < 255u) ++seq.dflash_cold_streak;
                    } else if (out.draft_accepted >= 2u) {
                        seq.dflash_cold_streak = 0u;
                    }
                }
                static const uint32_t kEnvAdaptMaxUpd = []() -> uint32_t {
                    if (const char* s = std::getenv("DYNAMO_ADAPT_K_MAX")) {
                        return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 4u, 15u);
                    }
                    return 7u;
                }();
                const uint32_t k_min_upd = (seq.dflash_cold_streak >= 5u) ? 4u : 7u;
                const uint32_t k_max_upd = (seq.dflash_full_streak >= 2u && seq.dflash_probe_cooldown == 0u) ? kEnvAdaptMaxUpd : 7u;
                (void)next_adaptive_draft_k(&seq.dflash_k_ema, draft_cap_used,
                                            trunk_proposed, out.draft_accepted,
                                            k_min_upd, k_max_upd);
                if (seq.dflash_full_streak == 2u && k_max_upd > 7u && seq.dflash_k_ema < 10.0f) {
                    // Jump directly over R=9..10 MoE deadzone to K=10 when probing >7!
                    seq.dflash_k_ema = 10.0f;
                }
            } else {
                (void)next_adaptive_draft_k(&seq.dspark_k_ema, draft_cap_used,
                                            out.draft_proposed, out.draft_accepted, 3u, 7u);
            }
        }
        if (seq.sam) {
            if (from_suffix) {
                seq.sam->record_outcome(out.draft_proposed, out.draft_accepted);
            } else {
                seq.sam->record_outcome(0, 0);
            }
            seq.sam->ingest(out.emitted_tokens.data(), out.emitted_tokens.size());
        }

        seq.rm.spec_proposed     += out.draft_proposed;
        seq.rm.spec_accepted     += out.draft_accepted;
        seq.rm.spec_steps        += 1u;
        seq.rm.completion_tokens += static_cast<uint32_t>(out.emitted_tokens.size());
        seq.cur_pos              += static_cast<uint32_t>(out.emitted_tokens.size());
        if (!out.emitted_tokens.empty()) {
            seq.cur_tok = out.emitted_tokens.back();
        }

        {
            std::lock_guard<std::mutex> lk(state_mu_);
            metrics_.spec_draft_tokens_total += out.draft_proposed;
            metrics_.spec_accepted_total     += out.draft_accepted;
            metrics_.spec_drafts_total       += 1u;
            if (from_suffix) {
                metrics_.suffix_draft_tokens_tot += out.draft_proposed;
                metrics_.suffix_accepted_tot     += out.draft_accepted;
            }
            metrics_.gpu_step_seconds_sum += out.step_ms * 1e-3;
            metrics_.gpu_step_count       += 1u;
            slots_[seq.slot_idx].decoded_tokens = seq.rm.completion_tokens;
        }

        if (out.eos_hit || seq.rm.completion_tokens >= req.sampling.max_tokens || seq.cur_pos >= cfg_.max_model_len) {
            const FinishReason r = out.eos_hit ? FinishReason::Stop : FinishReason::Length;
            finish_sequence(active, idx, slot_used, r, "", std::move(out.emitted_tokens));
            return;
        }
        const bool no_v011_solo_overlap = (std::getenv("DYNAMO_NO_V011_SOLO_OVERLAP") != nullptr);
        const bool need_immediate_ttft = v014_http_fast && !seq.visible_token_emitted;
        for (int32_t t : out.emitted_tokens) {
            if (t >= 0 && t < 199998) {
                seq.visible_token_emitted = true;
                break;
            }
        }
        if (seq.item.cb && !out.emitted_tokens.empty()) {
            if (!no_v011_solo_overlap && !need_immediate_ttft) {
                deferred_emits_.push_back({seq.item.cb, std::move(out.emitted_tokens)});
            } else {
                TokenStreamEvent ev{};
                ev.token_ids = std::move(out.emitted_tokens);
                seq.item.cb(ev);
            }
        }
        return;
    }

    // Standard 1-token step (when cascade off / no draft / DSpark deferred during multi-req overlap)
    int32_t next_tok = 0;
    bool hit_eos = false;
    Status st;
    const auto ts0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        capture_pending_snapshot_locked(seq);
        st = graph_->run_decode_step(*seq.kv_slot, seq.cur_tok, seq.cur_pos, req.sampling, BufferView{},
                                     seq.rm.completion_tokens, &next_tok, &hit_eos,
                                     nullptr, /*capture_dspark_taps=*/seq.dspark_synced,
                                     [this]() { flush_deferred_emits(); });
        flush_deferred_emits();
    }
    const auto ts1 = std::chrono::steady_clock::now();
    if (!st.ok()) {
        finish_sequence(active, idx, slot_used, FinishReason::Error, st.message);
        return;
    }

    const double step_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    seq.spec_state.update(1u, step_ms);
    ensure_sam_ingested_locked(seq);
    if (seq.sam) {
        seq.sam->record_outcome(0, 0);
        seq.sam->ingest(&next_tok, 1u);
    }
    if (!allow_cascade) {
        // Keep dspark_synced true if prefill had captured taps (run_decode_step commits taps too).
    }

    seq.rm.completion_tokens += 1u;
    seq.cur_pos              += 1u;
    seq.cur_tok               = next_tok;

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        metrics_.gpu_step_seconds_sum += step_ms * 1e-3;
        metrics_.gpu_step_count       += 1u;
        slots_[seq.slot_idx].decoded_tokens = seq.rm.completion_tokens;
    }

    if (hit_eos || seq.rm.completion_tokens >= req.sampling.max_tokens || seq.cur_pos >= cfg_.max_model_len) {
        const FinishReason r = hit_eos ? FinishReason::Stop : FinishReason::Length;
        finish_sequence(active, idx, slot_used, r, "", {next_tok});
        return;
    }
    const bool no_v011_solo_overlap1 = (std::getenv("DYNAMO_NO_V011_SOLO_OVERLAP") != nullptr);
    const bool need_immediate_ttft1 = v014_http_fast && !seq.visible_token_emitted;
    if (next_tok >= 0 && next_tok < 199998) {
        seq.visible_token_emitted = true;
    }
    if (seq.item.cb) {
        if (!no_v011_solo_overlap1 && !need_immediate_ttft1) {
            deferred_emits_.push_back({seq.item.cb, {next_tok}});
        } else {
            TokenStreamEvent ev{};
            ev.token_ids = {next_tok};
            seq.item.cb(ev);
        }
    }
}

uint32_t InklingEngine::clamp_suffix_draft_k(uint32_t draft_k) noexcept {
    if (std::getenv("DYNAMO_NO_V011_SUFFIX_R8_CLAMP") == nullptr &&
        draft_k > kDsparkMaxDraft && draft_k <= 10u) {
        return kDsparkMaxDraft;
    }
    return draft_k;
}

void InklingEngine::flush_deferred_emits() {
    if (deferred_emits_.empty()) return;
    for (auto& de : deferred_emits_) {
        if (de.cb && !de.tokens.empty()) {
            TokenStreamEvent ev{};
            ev.token_ids = std::move(de.tokens);
            de.cb(ev);
        }
    }
    deferred_emits_.clear();
}

void InklingEngine::step_batched_decode(std::vector<ActiveSequence>& active,
                                        const std::vector<size_t>& decode_idxs,
                                        std::vector<bool>& slot_used,
                                        bool preserve_dspark) {
    const uint32_t B = static_cast<uint32_t>(decode_idxs.size());
    if (B == 0u) return;

    std::vector<SequenceKVState*>      slots(B);
    std::vector<int32_t>               in_toks(B);
    std::vector<uint32_t>              positions(B);
    std::vector<const SamplingParams*> samplings(B);
    std::vector<uint32_t>              gen_cnts(B);
    std::vector<int32_t>               out_toks(B, 0);

    std::unique_ptr<bool[]> out_eos(new bool[B]());

    uint32_t capture_mask = 0u;
    static const uint32_t kSyncLimDf = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_BATCH_SPEC_MAX_B")) {
            return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 2u, 16u);
        }
        return 16u;
    }();
    const uint32_t sync_lim = graph_->has_dflash() ? kSyncLimDf : 4u;
    const bool can_preserve = preserve_dspark && (B <= sync_lim) && graph_->has_drafter();
    for (uint32_t b = 0; b < B; ++b) {
        const ActiveSequence& seq = active[decode_idxs[b]];
        slots[b]     = seq.kv_slot;
        in_toks[b]   = seq.cur_tok;
        positions[b] = seq.cur_pos;
        samplings[b] = &seq.item.req.sampling;
        gen_cnts[b]  = seq.rm.completion_tokens;
        if (can_preserve && seq.dspark_synced) {
            capture_mask |= (1u << b);
        }
    }

    Status st;
    const auto ts0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        for (uint32_t b = 0u; b < B; ++b) capture_pending_snapshot_locked(active[decode_idxs[b]]);
        st = graph_->run_batched_decode_step(slots.data(), in_toks.data(), positions.data(),
                                             samplings.data(), gen_cnts.data(), B,
                                             out_toks.data(), out_eos.get(), nullptr,
                                             [this]() { flush_deferred_emits(); },
                                             capture_mask);
    }
    const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    flush_deferred_emits();

    if (!st.ok()) {
        for (size_t b = B; b > 0; --b) {
            finish_sequence(active, decode_idxs[b - 1u], slot_used, FinishReason::Error, st.message);
        }
        return;
    }

    struct FinishedItem {
        size_t       idx;
        FinishReason reason;
        int32_t      tok;
    };
    std::vector<FinishedItem> to_finish;

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        metrics_.gpu_step_seconds_sum += step_ms * 1e-3;
        metrics_.gpu_step_count       += 1u;
    }

    for (uint32_t b = 0; b < B; ++b) {
        const size_t idx = decode_idxs[b];
        ActiveSequence& seq = active[idx];
        const int32_t tok = out_toks[b];
        const bool hit_eos = out_eos[b];

        if (((capture_mask >> b) & 1u) == 0u) {
            seq.dspark_synced = false;
        }
        seq.rm.completion_tokens += 1u;
        seq.cur_pos              += 1u;
        seq.cur_tok               = tok;
        ensure_sam_ingested_locked(seq);
        if (seq.sam) {
            seq.sam->ingest(&seq.cur_tok, 1u);
        }
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            slots_[seq.slot_idx].decoded_tokens = seq.rm.completion_tokens;
        }

        const bool len_hit = (seq.rm.completion_tokens >= seq.item.req.sampling.max_tokens) ||
                             (seq.cur_pos >= cfg_.max_model_len);
        if (hit_eos || len_hit) {
            to_finish.push_back({idx, hit_eos ? FinishReason::Stop : FinishReason::Length, tok});
        } else if (seq.item.cb) {
            deferred_emits_.push_back({seq.item.cb, {tok}});
        }
    }

    // Erase finished sequences in descending active index order so indices stay valid!
    for (size_t i = to_finish.size(); i > 0; --i) {
        const auto& fi = to_finish[i - 1u];
        finish_sequence(active, fi.idx, slot_used, fi.reason, "", {fi.tok});
    }
}

void InklingEngine::step_batched_spec_decode(std::vector<ActiveSequence>& active,
                                             const std::vector<size_t>& decode_idxs,
                                             std::vector<bool>& slot_used) {
    const uint32_t B = static_cast<uint32_t>(decode_idxs.size());
    static const bool kRowCapEnv   = (std::getenv("DYNAMO_BATCH_ROW_CAP") != nullptr);
    static const bool kSpecMaxBEnv = (std::getenv("DYNAMO_BATCH_SPEC_MAX_B") != nullptr);
    static const uint32_t kMaxSpecBEnv = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_BATCH_SPEC_MAX_B")) {
            return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 2u, 16u);
        }
        return 0u;
    }();
    // v0.6.0: DFlash2 supports B=2..16 (R<=64); keep DSpark-only at B<=4 so DSpark isn't regressed.
    const uint32_t kMaxSpecB = kSpecMaxBEnv ? kMaxSpecBEnv : (graph_->has_dflash() ? 16u : 4u);
    static const uint32_t kBatchRowCap = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_BATCH_ROW_CAP")) {
            return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 2u, 64u);
        }
        if (const char* mb = std::getenv("DYNAMO_BATCH_SPEC_MAX_B")) {
            const uint32_t v = static_cast<uint32_t>(std::strtoul(mb, nullptr, 10));
            if (v > 8u) return 64u;
            if (v > 4u) return 32u;
        }
        return 8u;
    }();
    static const int32_t kBatchKOverride = []() -> int32_t {
        if (const char* s = std::getenv("DYNAMO_BATCH_K")) {
            return static_cast<int32_t>(std::strtol(s, nullptr, 10));
        }
        return -1;
    }();

    // v0.6.0 / v0.17.0 / v0.18.0 DFlash2 row caps & dynamic per-stream budget (with mr2/mr3/mr4/mr6_g3_batch, R<=64 NAX):
    //   B=2..4  -> 24 (B=4 -> K<=5, B=3 -> K<=7, B=2 -> K<=7..11)
    //   B=5..16 -> v0.18.0 dynamic per-stream K<=4 (`max_stream_R<=5`) packed into `total_R <= 48`
    //              (stays inside single-pass LmHead48x32w3 + mr3/4 batch NAX + avoids diverged 64-expert MoE cliff;
    //               rollback: `DYNAMO_NO_V018_B16_CAP=1` -> 64, `DYNAMO_NO_V017_BATCH_SPEC=1` -> v0.16 static cap)!
    const char* no_v017_bspec_env = std::getenv("DYNAMO_NO_V017_BATCH_SPEC");
    const bool  v017_batch_spec   = graph_->has_dflash() && (kBatchKOverride < 0) && !kRowCapEnv &&
                                    !(no_v017_bspec_env != nullptr && no_v017_bspec_env[0] != '\0' &&
                                      std::strcmp(no_v017_bspec_env, "0") != 0);
    const char* no_v018_cap_env   = std::getenv("DYNAMO_NO_V018_B16_CAP");
    const bool  v018_b16_cap_on   = !(no_v018_cap_env != nullptr && no_v018_cap_env[0] != '\0' &&
                                      std::strcmp(no_v018_cap_env, "0") != 0);
    uint32_t kV017B16MaxK   = 4u;
    uint32_t kV017B16RowCap = v018_b16_cap_on ? 48u : 64u;
    if (const char* s = std::getenv("DYNAMO_V018_B16_MAX_K"); s != nullptr && s[0] != '\0') {
        kV017B16MaxK = std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 1u, 5u);
    }
    if (const char* s = std::getenv("DYNAMO_V018_B16_ROW_CAP"); s != nullptr && s[0] != '\0') {
        kV017B16RowCap = std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 8u, 64u);
    }
    uint32_t dflash_row_cap = kBatchRowCap;
    if (!kRowCapEnv && graph_->has_dflash()) {
        if (B <= 4u)              dflash_row_cap = 24u;
        else if (v017_batch_spec) dflash_row_cap = kV017B16RowCap;
        else if (B <= 8u)         dflash_row_cap = 32u;
        else                      dflash_row_cap = 64u;
    }
    uint32_t per_stream_cap = 0u;
    if (B >= 2u && B <= 16u) {
        const uint32_t cap_rows = graph_->has_dflash() ? dflash_row_cap : kBatchRowCap;
        if (v017_batch_spec && B >= 5u && cap_rows > B) {
            per_stream_cap = std::min<uint32_t>(kV017B16MaxK, cap_rows - B);
        } else if (cap_rows > B) {
            per_stream_cap = (cap_rows / B) - 1u;
        }
    }
    if (kBatchKOverride >= 0) {
        const uint32_t max_k_hw = (B >= 2u && B <= 16u) ? ((64u / B) - 1u) : 0u;
        per_stream_cap = std::min<uint32_t>(max_k_hw, static_cast<uint32_t>(kBatchKOverride));
    }
    if (B < 2u || (kBatchKOverride < 0 && B > kMaxSpecB) || per_stream_cap == 0u) {
        step_batched_decode(active, decode_idxs, slot_used,
                            /*preserve_dspark=*/(B <= kMaxSpecB));
        return;
    }

    const bool spec_active = ab_spec_enabled_.load(std::memory_order_relaxed) &&
                             (cfg_.spec.mode != SpecMode::Off);
    if (!spec_active) {
        step_batched_decode(active, decode_idxs, slot_used);
        return;
    }

    static const bool sampled_spec_env = (std::getenv("DYNAMO_SAMPLED_SPEC") != nullptr &&
                                          std::strcmp(std::getenv("DYNAMO_SAMPLED_SPEC"), "0") != 0);
    const bool allow_sampled_batch = graph_->has_dflash() && (cfg_.spec.sampled_spec || sampled_spec_env);

    // Check remaining token/context budget & per-stream cap so total R = sum(1 + k_b) <= 64.
    std::array<uint32_t, 16> max_k_allowed{};
    bool any_eligible = false;
    bool any_sampled_unsupported = false;
    bool any_stream_sampled = false;
    for (uint32_t b = 0u; b < B; ++b) {
        const ActiveSequence& seq = active[decode_idxs[b]];
        const auto& sp = seq.item.req.sampling;
        if (sp.temperature > 0.0f) {
            any_stream_sampled = true;
            if (!allow_sampled_batch || !sp.logit_bias.empty() || !seq.item.req.json_schema.empty()) {
                any_sampled_unsupported = true;
                break;
            }
        } else if (!seq.item.req.json_schema.empty()) {
            any_sampled_unsupported = true;
            break;
        }
        const uint32_t rem_tokens = (sp.max_tokens > seq.rm.completion_tokens)
                                        ? (sp.max_tokens - seq.rm.completion_tokens) : 0u;
        const uint32_t rem_ctx = (cfg_.max_model_len > seq.cur_pos)
                                     ? (cfg_.max_model_len - seq.cur_pos) : 0u;
        const uint32_t max_k_cfg = graph_->has_dflash() ? graph_->dflash_k() : cfg_.spec.max_draft_k;
        const uint32_t lim = (rem_tokens > 1u && rem_ctx > 2u)
                                 ? std::min({per_stream_cap, max_k_cfg, kDsparkMaxDraft, rem_tokens - 1u, rem_ctx - 2u})
                                 : 0u;
        max_k_allowed[b] = lim;
        if (lim > 0u) any_eligible = true;
    }

    if (any_sampled_unsupported || !any_eligible) {
        step_batched_decode(active, decode_idxs, slot_used,
                            /*preserve_dspark=*/(B <= kMaxSpecB));
        return;
    }

    // Phase 1: Stage-0 Suffix Automaton across all eligible streams on CPU (~1 us total).
    constexpr uint32_t kStride = kDsparkMaxDraft;
    std::array<int32_t, 16 * kStride> draft_ids{};
    std::array<float,   16 * kStride> draft_probs{};
    draft_probs.fill(1.0f);
    std::array<uint32_t, 16>          draft_ks{};
    std::array<bool, 16>              from_suffix{};
    std::array<uint32_t, 16>          cand_row_offsets{};
    cand_row_offsets.fill(UINT32_MAX);

    std::array<size_t, 16>            ds_map{};
    std::array<SequenceKVState*, 16>  ds_slots{};
    std::array<int32_t, 16>           ds_toks{};
    std::array<uint32_t, 16>          ds_pos{};
    std::array<uint32_t, 16>          ds_mk{};
    uint32_t                          ds_cnt = 0u;
    uint32_t                          ds_stride = 0u;
    uint32_t                          ds_skipped = 0u;
    uint32_t                          suffix_rows = 0u;
    if (B >= 4u) ++batch_probe_step_;

    const uint32_t phase1_row_cap = std::min<uint32_t>(
        64u, (kBatchKOverride >= 0) ? 64u : (graph_->has_dflash() ? dflash_row_cap : kBatchRowCap));
    for (uint32_t b = 0u; b < B; ++b) {
        ActiveSequence& seq = active[decode_idxs[b]];
        const uint32_t lim = max_k_allowed[b];
        if (lim == 0u) {
            ++suffix_rows;
            continue;
        }

        ensure_sam_ingested_locked(seq);
        if (seq.sam && !graph_->dflash_only() &&
            (cfg_.spec.mode == SpecMode::SuffixOnly || cfg_.spec.mode == SpecMode::Cascade)) {
            // Reserve 1 anchor row for every already-queued DFlash stream (`ds_cnt`), this stream, and
            // every remaining stream (`rem_anchors`) so Phase 1 + Phase 2 can NEVER exceed `phase1_row_cap <= 64`!
            const uint32_t committed_and_rem = suffix_rows + ds_cnt + 1u + (B - 1u - b);
            const uint32_t sfx_budget  = (phase1_row_cap > committed_and_rem)
                ? (phase1_row_cap - committed_and_rem) : 0u;
            const uint32_t max_copy = std::min({cfg_.spec.suffix_max_k, lim, sfx_budget});
            uint32_t sk = (max_copy > 0u)
                ? seq.sam->propose(draft_ids.data() + static_cast<size_t>(b) * kStride, max_copy)
                : 0u;
            if (cfg_.spec.mode == SpecMode::Cascade && seq.dspark_synced && graph_->has_drafter() &&
                sk > 0u && sk < std::min<uint32_t>(3u, max_copy)) {
                sk = 0u;
            }
            if (sk > 0u) {
                draft_ks[b]    = sk;
                from_suffix[b] = true;
                suffix_rows   += (1u + sk);
                continue;
            }
        }
        if (B >= 4u && !graph_->has_dflash() && seq.batch_dspark_skip > 0u) {
            --seq.batch_dspark_skip;
            ++ds_skipped;
            ++suffix_rows;
            continue;
        }
        if (seq.dspark_synced && graph_->has_drafter() && graph_->has_batched_dspark() &&
            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade)) {
            ds_map[ds_cnt]   = b;
            ds_slots[ds_cnt] = seq.kv_slot;
            ds_toks[ds_cnt]  = seq.cur_tok;
            ds_pos[ds_cnt]   = seq.cur_pos;
            ds_mk[ds_cnt]    = lim;
            ds_stride = std::max(ds_stride, lim);
            ++ds_cnt;
        } else {
            ++suffix_rows;
        }
    }

    if (B >= 4u && !graph_->has_dflash() && ds_cnt == 1u && ds_skipped > 0u) {
        ds_cnt = 0u;
    }

    // Phase 2: Batched Single-CB Drafter (DFlash2 B<=16 or Full-Q8 DSpark B<=4) for streams that missed Suffix!
    if (ds_cnt > 0u) {
        const bool direct_out = (ds_cnt == B);
        std::array<int32_t, 16 * kStride> ds_ids{};
        std::array<float,   16 * kStride> ds_probs{};
        std::array<float,   16 * kStride> ds_cums{};
        ds_cums.fill(1.0f);
        std::array<uint32_t, 16>          ds_out_k{};
        Status dst = Status::Ok();
        bool ran_drafter = false;
        uint32_t dflash_k_eff = 0u;
        uint32_t v017_avail_draft_budget = 0u;
        const bool use_v017_dyn_pack = v017_batch_spec && (B >= 5u) && (ds_cnt <= 16u);
        const uint32_t out_st = direct_out ? kStride : ds_stride;
        int32_t* out_ids_p   = direct_out ? draft_ids.data() : ds_ids.data();
        float*   out_probs_p = direct_out ? draft_probs.data() : ds_probs.data();
        if (graph_->has_dflash() && ds_cnt <= 16u) {
            const uint32_t eff_cap = (B == 3u && dflash_row_cap >= 8u) ? std::max(dflash_row_cap, 9u) : dflash_row_cap;
            const uint32_t row_cap = (kBatchKOverride >= 0) ? 64u : eff_cap;
            const uint32_t avail_rows = (row_cap > suffix_rows) ? (row_cap - suffix_rows) : 0u;
            v017_avail_draft_budget = (avail_rows > ds_cnt) ? (avail_rows - ds_cnt) : 0u;
            const uint32_t cap_k_hw = (DFlash2Drafter::kMaxBlockRows / ds_cnt) - 1u;
            const uint32_t ds_row_cap = use_v017_dyn_pack
                ? std::min({per_stream_cap, cap_k_hw, v017_avail_draft_budget})
                : ((avail_rows >= ds_cnt) ? ((avail_rows / ds_cnt) - 1u) : 0u);
            // v0.12.0/v0.17.0: Use max per-stream cap (clamped by ds_row_cap) so one near-finished stream
            // (`rem_tokens == 2 -> ds_mk == 1`) never throttles all other streams; v0.17.0 drafts up to K<=5
            // and dynamically packs per-stream tokens into `total_R <= 64` using exact F_{s-1} `cum_conf`!
            const uint32_t k_batch = std::min(ds_stride, ds_row_cap);
            if (k_batch > 0u) {
                uint32_t ig_eos_mask = 0u;
                std::array<float, 16>    ds_temps{};
                std::array<uint64_t, 16> ds_seeds{};
                bool any_ds_sampled = false;
                for (uint32_t d = 0u; d < ds_cnt; ++d) {
                    const ActiveSequence& bseq = active[decode_idxs[ds_map[d]]];
                    const auto& bsp = bseq.item.req.sampling;
                    const uint32_t k_eff_d = std::min(k_batch, ds_mk[d]);
                    const bool ig = bsp.ignore_eos || ((bseq.rm.completion_tokens + k_eff_d + 1u) <= bsp.min_tokens);
                    if (ig) ig_eos_mask |= (1u << d);
                    ds_temps[d] = bsp.temperature;
                    ds_seeds[d] = bsp.has_seed ? bsp.seed : 0ULL;
                    if (bsp.temperature > 0.0f) any_ds_sampled = true;
                }
                dflash_k_eff = std::min({k_batch, cap_k_hw, out_st});
                std::lock_guard<std::mutex> exec_lk(exec_mu_);
                dst = graph_->run_batched_dflash_draft(
                    ds_slots.data(), ds_toks.data(), ds_pos.data(), k_batch, ds_cnt,
                    0.0f, 0ULL, ig_eos_mask, out_st,
                    out_ids_p, any_ds_sampled ? out_probs_p : nullptr, ds_out_k.data(),
                    [this, &active, &decode_idxs, B]() {
                        flush_deferred_emits();
                        for (uint32_t bi = 0u; bi < B; ++bi) capture_pending_snapshot_locked(active[decode_idxs[bi]]);
                    },
                    any_ds_sampled ? ds_temps.data() : nullptr,
                    any_ds_sampled ? ds_seeds.data() : nullptr,
                    use_v017_dyn_pack ? ds_cums.data() : nullptr);
                for (uint32_t bi = 0u; bi < B; ++bi) capture_pending_snapshot_locked(active[decode_idxs[bi]]);
                ran_drafter = true;
            }
        } else if (!graph_->has_dflash() && ds_cnt <= 4u &&
                   ds_cnt * (1u + ds_stride) <= ((kBatchKOverride >= 0) ? 16u : kBatchRowCap)) {
            static const char* kEnvB4Cut = std::getenv("DYNAMO_BATCH4_CUT");
            static const char* kEnvB4Tau = std::getenv("DYNAMO_BATCH4_TAU");
            const float cut_ov = ab_cut_override_.load(std::memory_order_relaxed);
            double avg_cut = 0.0;
            for (uint32_t d = 0u; d < ds_cnt; ++d) {
                avg_cut += active[decode_idxs[ds_map[d]]].spec_state.recommended_cut(cfg_.spec);
            }
            const float base_cut = static_cast<float>(avg_cut / ds_cnt);
            const float batch_floor = (B == 2u) ? 0.38f : ((B == 3u) ? 0.50f : (kEnvB4Cut ? std::strtof(kEnvB4Cut, nullptr) : 0.76f));
            const float cut = (cut_ov >= 0.0f) ? cut_ov : std::max(base_cut, batch_floor);
            const float batch_tau = (B >= 4u)
                ? std::max(cfg_.spec.per_step_tau, kEnvB4Tau ? std::strtof(kEnvB4Tau, nullptr) : 0.72f)
                : cfg_.spec.per_step_tau;
            std::lock_guard<std::mutex> exec_lk(exec_mu_);
            dst = graph_->run_batched_dspark_draft(
                ds_slots.data(), ds_toks.data(), ds_pos.data(), ds_mk.data(), ds_cnt,
                cut, batch_tau, 0.0f, 0ULL, out_st,
                out_ids_p, out_probs_p, ds_out_k.data(),
                [this]() { flush_deferred_emits(); });
            ran_drafter = true;
        }
        flush_deferred_emits();
        if (!dst.ok()) {
            for (size_t b = B; b > 0; --b) {
                finish_sequence(active, decode_idxs[b - 1u], slot_used, FinishReason::Error, dst.message);
            }
            return;
        }
        if (ran_drafter) {
            std::array<uint32_t, 16> sel_k{};
            if (use_v017_dyn_pack) {
                std::array<uint32_t, 16> avail_k{};
                uint32_t sum_avail = 0u;
                for (uint32_t d = 0u; d < ds_cnt; ++d) {
                    const uint32_t b = static_cast<uint32_t>(ds_map[d]);
                    avail_k[d] = std::min(ds_out_k[d], max_k_allowed[b]);
                    sum_avail += avail_k[d];
                }
                auto pack_greedy = [&](uint32_t k_cap, std::array<uint32_t, 16>& out_sel) {
                    out_sel.fill(0u);
                    uint32_t used = 0u;
                    while (used < v017_avail_draft_budget) {
                        int      best_d = -1;
                        float    best_c = -1.0f;
                        uint32_t best_s = UINT32_MAX;
                        for (uint32_t d = 0u; d < ds_cnt; ++d) {
                            const uint32_t s     = out_sel[d];
                            const uint32_t lim_d = std::min(avail_k[d], k_cap);
                            if (s >= lim_d) continue;
                            const float c = ds_cums[static_cast<size_t>(d) * out_st + s];
                            if (c > best_c || (c == best_c && (s < best_s || (s == best_s && static_cast<int>(d) < best_d)))) {
                                best_c = c;
                                best_s = s;
                                best_d = static_cast<int>(d);
                            }
                        }
                        if (best_d < 0) break;
                        ++out_sel[static_cast<size_t>(best_d)];
                        ++used;
                    }
                };
                if (sum_avail <= v017_avail_draft_budget) {
                    sel_k = avail_k;
                } else {
                    pack_greedy(per_stream_cap, sel_k);
                }
            } else {
                for (uint32_t d = 0u; d < ds_cnt; ++d) {
                    const uint32_t b = static_cast<uint32_t>(ds_map[d]);
                    sel_k[d] = std::min(ds_out_k[d], max_k_allowed[b]);
                }
            }
            for (uint32_t d = 0u; d < ds_cnt; ++d) {
                const uint32_t b  = static_cast<uint32_t>(ds_map[d]);
                const uint32_t kb = sel_k[d];
                draft_ks[b] = kb;
                if (kb > 0u) {
                    if (!direct_out) {
                        std::memcpy(draft_ids.data() + static_cast<size_t>(b) * kStride,
                                    ds_ids.data() + static_cast<size_t>(d) * ds_stride,
                                    kb * sizeof(int32_t));
                        if (any_stream_sampled) {
                            std::memcpy(draft_probs.data() + static_cast<size_t>(b) * kStride,
                                        ds_probs.data() + static_cast<size_t>(d) * ds_stride,
                                        kb * sizeof(float));
                        }
                    }
                    if (graph_->has_dflash() && dflash_k_eff > 0u) {
                        cand_row_offsets[b] = d * dflash_k_eff;
                    }
                }
            }
        }
    }

    uint32_t total_draft = 0u;
    std::array<int32_t, 64> flat_drafts{};
    std::array<float,   64> flat_probs{};
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t j = 0u; j < draft_ks[b]; ++j) {
            flat_drafts[total_draft] = draft_ids[static_cast<size_t>(b) * kStride + j];
            flat_probs[total_draft]  = from_suffix[b] ? 1.0f : draft_probs[static_cast<size_t>(b) * kStride + j];
            ++total_draft;
        }
    }

    if (total_draft == 0u) {
        step_batched_decode(active, decode_idxs, slot_used,
                            /*preserve_dspark=*/(B <= kMaxSpecB));
        return;
    }

    // Phase 3: Single-CB Batched Verify (`R_tot = B + total_draft <= 64`)!
    std::array<SequenceKVState*, 16>      slots{};
    std::array<int32_t, 16>               anchors{};
    std::array<uint32_t, 16>              positions{};
    std::array<const SamplingParams*, 16> samplings{};
    std::array<uint32_t, 16>              gen_cnts{};
    std::array<SpecStepOutcome, 16>       outcomes{};
    uint32_t capture_mask = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const ActiveSequence& seq = active[decode_idxs[b]];
        slots[b]     = seq.kv_slot;
        anchors[b]   = seq.cur_tok;
        positions[b] = seq.cur_pos;
        samplings[b] = &seq.item.req.sampling;
        gen_cnts[b]  = seq.rm.completion_tokens;
        if (seq.dspark_synced && graph_->has_drafter()) {
            capture_mask |= (1u << b);
        }
    }

    Status vst;
    {
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        for (uint32_t bi = 0u; bi < B; ++bi) capture_pending_snapshot_locked(active[decode_idxs[bi]]);
        vst = graph_->run_batched_spec_verify_step(
            slots.data(), anchors.data(), positions.data(),
            flat_drafts.data(), draft_ks.data(),
            samplings.data(), gen_cnts.data(), B, outcomes.data(), nullptr,
            /*defer_dspark_ingest=*/(capture_mask != 0u), capture_mask,
            [this]() { flush_deferred_emits(); },
            any_stream_sampled ? flat_probs.data() : nullptr,
            any_stream_sampled ? cand_row_offsets.data() : nullptr);
    }
    flush_deferred_emits();

    if (!vst.ok()) {
        for (size_t b = B; b > 0; --b) {
            finish_sequence(active, decode_idxs[b - 1u], slot_used, FinishReason::Error, vst.message);
        }
        return;
    }

    struct FinishedSpecItem {
        size_t               idx;
        FinishReason         reason;
        std::vector<int32_t> tokens;
    };
    std::vector<FinishedSpecItem> to_finish;

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        uint32_t prop_sum = 0u, acc_sum = 0u, sfx_prop = 0u, sfx_acc = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            prop_sum += outcomes[b].draft_proposed;
            acc_sum  += outcomes[b].draft_accepted;
            if (from_suffix[b]) {
                sfx_prop += outcomes[b].draft_proposed;
                sfx_acc  += outcomes[b].draft_accepted;
            }
            const ActiveSequence& seq = active[decode_idxs[b]];
            slots_[seq.slot_idx].decoded_tokens =
                seq.rm.completion_tokens + static_cast<uint32_t>(outcomes[b].emitted_tokens.size());
        }
        metrics_.spec_draft_tokens_total += prop_sum;
        metrics_.spec_accepted_total     += acc_sum;
        metrics_.spec_drafts_total       += B;
        metrics_.suffix_draft_tokens_tot += sfx_prop;
        metrics_.suffix_accepted_tot     += sfx_acc;
        metrics_.gpu_step_seconds_sum    += outcomes[0].step_ms * 1e-3;
        metrics_.gpu_step_count          += 1u;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        const size_t idx = decode_idxs[b];
        ActiveSequence& seq = active[idx];
        SpecStepOutcome& out = outcomes[b];

        if (seq.sam) {
            if (from_suffix[b]) seq.sam->record_outcome(out.draft_proposed, out.draft_accepted);
            else                seq.sam->record_outcome(0, 0);
            seq.sam->ingest(out.emitted_tokens.data(), out.emitted_tokens.size());
        }
        seq.spec_state.update(out.draft_proposed + 1u, out.step_ms);
        if (B >= 4u && !from_suffix[b] && out.draft_proposed > 0u) {
            const float rate = static_cast<float>(out.draft_accepted) / static_cast<float>(out.draft_proposed);
            seq.batch_acc_ema = 0.70f * seq.batch_acc_ema + 0.30f * rate;
            if (seq.batch_acc_ema >= 0.58f) {
                seq.batch_dspark_skip = 0u;
            } else {
                const uint32_t rem_epoch = 16u - (batch_probe_step_ & 15u);
                seq.batch_dspark_skip = (rem_epoch >= 4u) ? rem_epoch : (rem_epoch + 16u);
            }
        }

        seq.rm.spec_proposed     += out.draft_proposed;
        seq.rm.spec_accepted     += out.draft_accepted;
        seq.rm.spec_steps        += 1u;
        seq.rm.completion_tokens += static_cast<uint32_t>(out.emitted_tokens.size());
        seq.cur_pos              += static_cast<uint32_t>(out.emitted_tokens.size());
        if (!out.emitted_tokens.empty()) {
            seq.cur_tok = out.emitted_tokens.back();
        }

        const bool len_hit = (seq.rm.completion_tokens >= seq.item.req.sampling.max_tokens) ||
                             (seq.cur_pos >= cfg_.max_model_len);
        if (out.eos_hit || len_hit) {
            to_finish.push_back({idx, out.eos_hit ? FinishReason::Stop : FinishReason::Length,
                                 std::move(out.emitted_tokens)});
        } else if (seq.item.cb && !out.emitted_tokens.empty()) {
            deferred_emits_.push_back({seq.item.cb, std::move(out.emitted_tokens)});
        }
    }

    for (size_t i = to_finish.size(); i > 0; --i) {
        auto& fi = to_finish[i - 1u];
        finish_sequence(active, fi.idx, slot_used, fi.reason, "", std::move(fi.tokens));
    }
}

void InklingEngine::worker_loop() {
    const uint32_t max_batch = std::min<uint32_t>(std::max<uint32_t>(1u, cfg_.max_num_seqs), 64u);
    std::vector<ActiveSequence> active;
    active.reserve(max_batch);
    std::vector<bool> slot_used(max_batch, false);
    size_t next_prefill_rr = 0;
    uint32_t prefill_streak = 0u;

    while (true) {
        if (active.empty()) {
            flush_deferred_emits();
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [&] { return stop_requested_.load() || !pending_.empty(); });
            if (stop_requested_.load() && pending_.empty()) {
                return;
            }
        }

        admit_requests(active, slot_used, max_batch);
        if (active.empty()) continue;

        if (stop_requested_.load(std::memory_order_acquire)) {
            flush_deferred_emits();
            while (!active.empty()) {
                finish_sequence(active, active.size() - 1u, slot_used, FinishReason::Cancelled, "Engine stopping");
            }
            return;
        }

        // Sweep any cancelled active sequences before GPU work
        for (size_t i = active.size(); i > 0; --i) {
            const size_t idx = i - 1u;
            const auto& cf = active[idx].item.req.cancel_flag;
            if (cf && cf->load(std::memory_order_acquire)) {
                finish_sequence(active, idx, slot_used, FinishReason::Cancelled, "");
            }
        }
        if (active.empty()) continue;

        std::vector<size_t> prefill_idxs;
        std::vector<size_t> decode_idxs;
        for (size_t i = 0; i < active.size(); ++i) {
            if (active[i].phase == ActiveSequence::Phase::Prefilling) {
                prefill_idxs.push_back(i);
            } else {
                decode_idxs.push_back(i);
            }
        }

        uint32_t queued_cnt = 0u;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            queued_cnt = static_cast<uint32_t>(pending_.size());
        }
        const bool has_queued = (queued_cnt > 0u);
        static const uint32_t kSpecSyncLimitDf = []() -> uint32_t {
            if (const char* s = std::getenv("DYNAMO_BATCH_SPEC_MAX_B")) {
                return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 2u, 16u);
            }
            return 16u;
        }();
        const uint32_t spec_sync_limit = graph_->has_dflash() ? kSpecSyncLimitDf : 4u;
        const bool allow_batched_dspark = graph_->has_batched_dspark() && ((active.size() + queued_cnt) <= spec_sync_limit);

        // Drain <= prefill_chunk arrival waves before partial-B decodes (keeping chunk_cap = 2048 so
        // 1035-tok prompts never slice into 512+512+11 or 1013+22 tails!), while still interleaving
        // active decodes cleanly on genuine long (> prefill_chunk) prefills.
        if (!prefill_idxs.empty()) {
            const uint32_t env_max_chunk = []() -> uint32_t {
                if (const char* s = std::getenv("DYNAMO_MAX_CHUNK_ROWS")) {
                    const uint32_t v = static_cast<uint32_t>(std::strtoul(s, nullptr, 10));
                    if (v >= 16u && v <= 8192u) return v;
                }
                return 0u;
            }();
            const uint32_t default_packed_rows = (cfg_.prefill_chunk > 2080u)
                ? ((std::getenv("DYNAMO_NO_V011_PACKED_CAP") != nullptr)
                       ? (cfg_.prefill_chunk + 128u)
                       : std::max<uint32_t>(cfg_.prefill_chunk + 128u, 4864u))
                : ((cfg_.prefill_chunk >= 2048u) ? 2080u : cfg_.prefill_chunk);
            const uint32_t max_packed_rows = env_max_chunk ? std::max(env_max_chunk, cfg_.prefill_chunk)
                                                           : default_packed_rows;
            bool has_long_prefill = false;
            for (size_t pi : prefill_idxs) {
                if ((active[pi].prompt_len - active[pi].prefill_pos) > max_packed_rows) {
                    has_long_prefill = true;
                    break;
                }
            }
            const bool no_waiting_decodes = decode_idxs.empty();
            const bool defer_decode_for_burst = (!has_long_prefill) && (no_waiting_decodes || prefill_streak < 32u);
            const bool use_full_prefill_chunk = no_waiting_decodes || defer_decode_for_burst;
            const uint32_t chunk_cap = use_full_prefill_chunk
                ? std::max<uint32_t>(1u, cfg_.prefill_chunk)
                : std::max<uint32_t>(1u, cfg_.busy_chunk);

            if (no_waiting_decodes) {
                prefill_streak = 0u;
            } else if (!defer_decode_for_burst) {
                prefill_streak = 0u;
                if (decode_idxs.size() >= 2u) {
                    step_batched_decode(active, decode_idxs, slot_used, /*preserve_dspark=*/allow_batched_dspark);
                } else if (decode_idxs.size() == 1u) {
                    flush_deferred_emits();
                    step_solo_decode(active, decode_idxs[0], slot_used, /*allow_cascade=*/false);
                }
            } else {
                ++prefill_streak;
            }

            static const bool kNoPackedPrefill = (std::getenv("DYNAMO_NO_PACKED_PREFILL") != nullptr);
            const uint32_t packed_chunk_cap = (!kNoPackedPrefill && use_full_prefill_chunk &&
                                               cfg_.prefill_chunk >= 2048u)
                ? std::max<uint32_t>(chunk_cap, max_packed_rows)
                : chunk_cap;
            if (kNoPackedPrefill) {
                uint32_t prefill_budget_used = 0u;
                while (prefill_budget_used < chunk_cap && !stop_requested_.load(std::memory_order_acquire)) {
                    admit_requests(active, slot_used, max_batch);
                    size_t chosen = active.size();
                    for (size_t offset = 0; offset < active.size(); ++offset) {
                        const size_t cand = (next_prefill_rr + offset) % active.size();
                        if (active[cand].phase == ActiveSequence::Phase::Prefilling) {
                            chosen = cand;
                            next_prefill_rr = cand + 1u;
                            break;
                        }
                    }
                    if (chosen >= active.size()) break;
                    const auto& cf = active[chosen].item.req.cancel_flag;
                    if (cf && cf->load(std::memory_order_acquire)) {
                        finish_sequence(active, chosen, slot_used, FinishReason::Cancelled, "");
                        continue;
                    }
                    const uint32_t rem = active[chosen].prompt_len - active[chosen].prefill_pos;
                    if (prefill_budget_used > 0u && rem <= cfg_.prefill_chunk &&
                        (prefill_budget_used + rem) > chunk_cap) {
                        break;
                    }
                    const uint32_t want = std::min(rem, chunk_cap - prefill_budget_used);
                    if (want == 0u) break;
                    uint32_t q_now = 0u;
                    { std::lock_guard<std::mutex> lk(queue_mu_); q_now = static_cast<uint32_t>(pending_.size()); }
                    const bool use_dspark_cfg = graph_->has_drafter() &&
                                                (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);
                    const bool allow_dspark = use_dspark_cfg &&
                        (graph_->has_batched_dspark() ? ((active.size() + q_now) <= spec_sync_limit)
                                                      : ((active.size() == 1u) && (q_now == 0u)));
                    flush_deferred_emits();
                    step_prefill_seq(active, chosen, slot_used, want, allow_dspark);
                    prefill_budget_used += want;
                }
            } else {
                admit_requests(active, slot_used, max_batch);
                for (size_t i = active.size(); i > 0; --i) {
                    const size_t idx = i - 1u;
                    if (active[idx].phase == ActiveSequence::Phase::Prefilling) {
                        const auto& cf = active[idx].item.req.cancel_flag;
                        if (cf && cf->load(std::memory_order_acquire)) {
                            finish_sequence(active, idx, slot_used, FinishReason::Cancelled, "");
                        }
                    }
                }
                uint32_t q_now = 0u;
                { std::lock_guard<std::mutex> lk(queue_mu_); q_now = static_cast<uint32_t>(pending_.size()); }
                const bool use_dspark_cfg = graph_->has_drafter() &&
                                            (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);
                const bool allow_dspark = use_dspark_cfg &&
                    (graph_->has_batched_dspark() ? ((active.size() + q_now) <= spec_sync_limit)
                                                  : ((active.size() == 1u) && (q_now == 0u)));
                std::vector<size_t>   p_idxs;
                std::vector<uint32_t> p_wants;
                std::vector<bool>     p_ds;
                uint32_t prefill_budget_used = 0u;
                const size_t n_act = active.size();
                const size_t rr_start = next_prefill_rr;
                for (size_t offset = 0; offset < n_act && prefill_budget_used < packed_chunk_cap && p_idxs.size() < 16u; ++offset) {
                    const size_t cand = (rr_start + offset) % n_act;
                    if (active[cand].phase != ActiveSequence::Phase::Prefilling) continue;
                    const uint32_t rem = active[cand].prompt_len - active[cand].prefill_pos;
                    if (!p_idxs.empty() &&
                        ((rem <= cfg_.prefill_chunk && (prefill_budget_used + rem) > packed_chunk_cap) ||
                         (rem > cfg_.prefill_chunk && prefill_budget_used >= chunk_cap))) {
                        next_prefill_rr = cand;
                        break;
                    }
                    const uint32_t per_seq_cap = (rem <= packed_chunk_cap) ? packed_chunk_cap : chunk_cap;
                    const uint32_t want = std::min({rem, packed_chunk_cap - prefill_budget_used, per_seq_cap});
                    if (want == 0u) break;
                    p_idxs.push_back(cand);
                    p_wants.push_back(want);
                    p_ds.push_back(allow_dspark);
                    prefill_budget_used += want;
                    next_prefill_rr = (cand + 1u) % n_act;
                }
                flush_deferred_emits();
                if (p_idxs.size() == 1u) {
                    step_prefill_seq(active, p_idxs[0], slot_used, p_wants[0], p_ds[0]);
                } else if (p_idxs.size() >= 2u) {
                    step_prefill_packed(active, p_idxs, p_wants, slot_used, p_ds);
                }
            }
            continue;
        }

        prefill_streak = 0u;
        if (decode_idxs.size() >= 2u && decode_idxs.size() <= 16u) {
            step_batched_spec_decode(active, decode_idxs, slot_used);
        } else if (decode_idxs.size() >= 17u) {
            step_batched_decode(active, decode_idxs, slot_used);
        } else if (decode_idxs.size() == 1u) {
            const bool allow_cascade = (active.size() == 1u) && !has_queued;
            step_solo_decode(active, decode_idxs[0], slot_used, allow_cascade);
        }
    }
}

} // namespace dynamo

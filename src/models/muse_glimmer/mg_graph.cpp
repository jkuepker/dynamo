// src/models/muse_glimmer/mg_graph.cpp — MuseGlimmerEngine: frames, prompt passes, batched decode, flat32 spec,
// prefix cache, scheduler, prompt logprobs, profiling and test hooks. See mg_graph.hpp for the design.

#include "mg_graph.hpp"

#include "mg_dflash.hpp"
#include "mg_kv_state.hpp"
#include "mg_spec_gate.hpp"
#include "mg_tree_spec.hpp"
#include "mg_weights.hpp"
#include "kernels/mg_kernels.hpp"

#include "cache/cache_internal.hpp"
#include "cache/kv_pool_views.hpp"
#include "cache/serving_guards.hpp"
#include "cache/spec_host_sampling.hpp"
#include "cache/suffix_automaton.hpp"
#include "format/hash.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "armature/morph_spec.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace dynamo::muse_glimmer {

namespace {

using Clock = std::chrono::steady_clock;

#define MG_TRY(expr)                \
    do {                            \
        const Status _s = (expr);   \
        if (!_s.ok()) return _s;    \
    } while (0)

Status err(ErrorCode c, const std::string& m) {
    return Status::Err(c, "muse_glimmer: " + m);
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::string_view(v) != "0";
}

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

bool file_exists(const std::string& p) {
    struct stat sb {};
    return ::stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode);
}

constexpr bool has_suffix_mode(SpecMode m) noexcept {
    return m == SpecMode::SuffixOnly || m == SpecMode::SuffixDFlash2;
}
constexpr bool has_dflash_mode(SpecMode m) noexcept {
    return m == SpecMode::DFlash2 || m == SpecMode::SuffixDFlash2;
}

std::shared_ptr<const armature::cache::MorphVocabTable> init_mg_morph_vocab(
    const EngineConfig& cfg,
    const BundleInfo& info,
    const MgConfig& mc) {
    namespace fs = std::filesystem;
    const bool canonical = (mc.vocab == kCanonVocab);
    std::unique_ptr<Tokenizer> tok;
    if (!cfg.tokenizer_dir.empty()) {
        (void)load_muse_glimmer_tokenizer(cfg.tokenizer_dir, &tok, canonical);
    }
    const std::string src_path = !info.path.empty() ? info.path : cfg.model_path;
    if (!tok && !src_path.empty()) {
        std::error_code ec;
        const fs::path base = fs::is_directory(src_path, ec) ? fs::path(src_path) : fs::path(src_path).parent_path();
        for (const char* rel : {".", "tokenizer", "Muse-Glimmer-1.5-30B-NVFP4", "meta-models/Muse-Glimmer-1.5-30B-NVFP4"}) {
            if (load_muse_glimmer_tokenizer((base / rel).string(), &tok, canonical).ok() && tok) break;
        }
    }
    if (tok && tok->vocab_size_real() > 0u && tok->vocab_size_real() <= mc.vocab) {
        return armature::cache::MorphVocabTable::from_tokenizer(*tok, mc.stop_ids);
    }
    return nullptr;
}

} // namespace

const char* mg_spec_mode_name(SpecMode m) noexcept {
    switch (m) {
        case SpecMode::Off:           return "off";
        case SpecMode::SuffixOnly:    return "suffix";
        case SpecMode::DFlash2:       return "dflash2";
        case SpecMode::SuffixDFlash2: return "suffix+dflash2";
        default:                      break;
    }
    return "unsupported";
}

Status mg_resolve_spec_mode(SpecMode requested, bool drafter_available, SpecMode* out) {
    switch (requested) {
        case SpecMode::Off:
        case SpecMode::SuffixOnly:
            *out = requested;
            return Status::Ok();
        case SpecMode::Cascade:  // SpecConfig's generic default => the family default
            *out = drafter_available ? SpecMode::SuffixDFlash2 : SpecMode::SuffixOnly;
            return Status::Ok();
        case SpecMode::DFlash2:
        case SpecMode::SuffixDFlash2:
            if (!drafter_available) {
                return err(ErrorCode::InvalidArgument, std::string("--spec ") + mg_spec_mode_name(requested) +
                                                           " needs the DFlash-2 assistant bundle (--draft-model or a "
                                                           "sibling <target>-assistant.dynamo)");
            }
            *out = requested;
            return Status::Ok();
        default:
            break;
    }
    return err(ErrorCode::Unsupported, "spec mode not supported by Muse-Glimmer (off | suffix | dflash2 | suffix+dflash2)");
}

std::string mg_default_assistant_path(const std::string& target_path) {
    const size_t slash = target_path.find_last_of('/');
    const size_t dot = target_path.find_last_of('.');
    const bool has_ext = dot != std::string::npos && (slash == std::string::npos || dot > slash);
    const std::string stem = has_ext ? target_path.substr(0, dot) : target_path;
    return stem + "-assistant.dynamo";
}

// =====================================================================================================================
// Impl
// =====================================================================================================================
struct MuseGlimmerEngine::Impl {
    // ---- identity / config -------------------------------------------------------------------------------------
    EngineConfig cfg;
    BundleInfo   info;
    MgConfig     mc;
    uint32_t     G = 256;       // kv_page_tokens = resume / snapshot granularity
    uint32_t     C = 256;       // prompt pass grid: a multiple of G (cfg.prefill_chunk, <= kMaxPassGrid)
    uint32_t     M = 256;       // max rows per frame
    uint32_t     max_len = 0;
    SpecMode     spec_mode = SpecMode::Off;
    bool         strict = false, nax_ok = false, fused_qkvg = true, profile = false;
    std::atomic<bool> fast_verify{false}, prefill_nax{false}, spec_runtime{true}, early_reject{false};
    // Wave 7 (rollbacks DYNAMO_NO_MG_W7_{BATCH_NAX,PREFILL_DRAIN,BATCH_SPEC,SAMPLED_TREE}=1, latched at init).
    bool         batch_nax = false, prefill_drain = true, batch_spec = true, sampled_tree = true;
    // Wave 9: swiglu_nax is opt-in (DYNAMO_MG_W9_SWIGLU_NAX=1); morph_spec is ON (DYNAMO_NO_MG_W9_MORPH_SPEC=1).
    bool         swiglu_nax = false, morph_spec = false;
    bool         batch_draft = true, multi_graft = true, pf_fuse = true, dyn_budget = true;
    bool         burst_drain = true;  // C2R2: drain same-burst prompts before the first decode step
    uint32_t     batch_nax_min = 4;  // DYNAMO_MG_W7_BATCH_NAX_MIN
    float        post_eps = 1e-8f;
    // Round 1 levers (rollbacks kEnvNo*, latched at init).
    bool         window_ingest = true, two_cmdbuf = true;
    MgSpecGate   spec_gate;  // batched-spec payoff gate
    // Round 3: zero-alloc dynamic spec_batch planner state (reserved once at create).
    armature::cache::VerifyLatencyCurve  bs_verify_curve;
    armature::cache::DraftLatencyEma     df_draft_ema;
    armature::cache::DraftPlannerScratch bs_planner_scratch;
    armature::cache::BatchedDraftPlan    bs_plan;
    Hash256      fp{};

    // ---- Metal / weights / cache -----------------------------------------------------------------------------
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> stream;
    MgKernels                           kern;
    std::unique_ptr<MgWeights>          w;
    std::unique_ptr<MgDrafter>          df;
    MgRingGeometry                      rg{};
    KVPoolGeometry                      geom{};
    std::unique_ptr<MgStateCodec>       codec;
    std::unique_ptr<KVCacheManager>     mgr;
    std::vector<std::unique_ptr<MgSlotState>> states;
    uint32_t                            next_state = 0;
    std::vector<BufferView>             full_k, full_v;  // pool planes per full layer
    uint32_t                            pages_total = 0;
    std::shared_ptr<const armature::cache::MorphVocabTable> morph_vocab;
    std::shared_ptr<armature::cache::MorphSessionCorpus>    morph_corpus;
    std::vector<std::unique_ptr<armature::cache::MorphSpecDrafter>> morph_drafters;

    // ---- scratch ------------------------------------------------------------------------------------------------
    struct Scratch {
        // masks: tree visibility (ancestors + self) for full layers; masks_swa: the same restricted to ancestors
        // inside the sliding window (depth(j) > depth(r) - window), so a chain row t has exactly the key list of an
        // R = 1 decode at pos0 + t on SWA layers too.
        MetalBuffer ids, pos, slot, masks, masks_swa, fixpos, seed_w, seed_s, seed_logits;
        MetalBuffer h, xn, q, k, v, g, ao, ag, o, mg, mu, act, md, fn, logits, am_ids, am_vals, inv_freq, taps, dump;
    } sc;
    MgSampler sampler;

    // ---- frames ---------------------------------------------------------------------------------------------------
    struct Group {
        SequenceKVState* kv = nullptr;
        MgSlotState*     st = nullptr;
        uint32_t         row0 = 0, rows = 0, pos0 = 0;
        bool             tree = false;
    };
    struct Frame {
        uint32_t                        rows = 0;
        std::array<Group, kMaxBatch>    g{};
        uint32_t                        ng = 0;
        bool nax_gemm = false, nax_attn = false, taps = false, collect = false, ingest = false;
        uint32_t head_row0 = 0, head_rows = 0;
        uint32_t seeds = 0;  // early rejection: final norm of all rows + seed-column logits instead of the full head
    };
    struct KvBind {
        BufferView k, v, table;
        uint32_t   pt = 0, window = 0;
    };

    // ---- profiling ------------------------------------------------------------------------------------------------
    std::array<double, static_cast<size_t>(Phase::Count)>   prof_ms{};
    std::array<uint64_t, static_cast<size_t>(Phase::Count)> prof_n{};
    Clock::time_point prof_t{};

    // ---- serving --------------------------------------------------------------------------------------------------
    struct Active {
        uint64_t          req_id = 0;
        uint32_t          seq_id = 0;
        GenerationRequest req;
        TokenCallback     cb;
        SequenceKVState*  kv = nullptr;
        MgSlotState*      st = nullptr;
        uint32_t          state_idx = 0;
        uint32_t          P = 0, pos = 0, start = 0, cap_at = 0;
        bool              decoding = false, done = false;
        int32_t           next_tok = 0;
        uint32_t          gen = 0;
        uint64_t          seed = 0, rng = 0;
        RequestMetrics    m;
        Clock::time_point t_admit{}, t_dec{};
        std::unique_ptr<SuffixAutomaton> sa;
        armature::cache::MorphSpecDrafter* morph = nullptr;
        std::vector<int32_t> morph_seq;
        uint32_t          adaptive_k = kMaxDraftK;
        armature::cache::MtpAcceptanceEma df_rate{};  // online DFlash-2 acceptance EMA for dynamic spec_batch budgets
        std::vector<int32_t> out;  // tokens emitted this step (reserved once)
        std::array<int32_t, kMaxSeeds> recent{};  // last generated tokens (early-rejection seed columns)
        uint32_t n_recent = 0;
        void remember(int32_t t) { recent[n_recent++ % kMaxSeeds] = t; }
    };
    struct Pending {
        GenerationRequest req;
        TokenCallback     cb;
    };
    struct SpecOut {
        uint32_t m = 0, proposed = 0;
        std::array<int32_t, kMaxDraftK + 1> emit{};
        bool from_suffix = false, tooth = false;
        uint32_t rows = 0;
    };
    struct Oracle {
        const std::vector<int32_t>* ids = nullptr;
        uint32_t gen = 0, force_accept = 0xFFFFFFFFu;
        bool tooth = false;
    };

    std::mutex                exec_mu;   // GPU / slot work (worker + test hooks + eval)
    mutable std::mutex        q_mu;
    std::condition_variable   q_cv;
    std::deque<Pending>       waiting;
    std::vector<std::unique_ptr<Active>> active;  // worker-owned
    std::atomic<bool>         running{false};
    std::thread               worker;
    std::atomic<uint32_t>     next_seq{1};
    std::atomic<uint64_t>     next_req_id{1};
    std::atomic<uint64_t>     n_active{0};

    mutable std::mutex        state_mu;
    PrometheusSnapshot        metrics{};
    std::vector<SlotStatus>   status;
    MgCounters                ctr{};

    // =================================================================================================================
    // creation
    // =================================================================================================================
    Status alloc(uint64_t bytes, MetalBuffer* b) {
        MG_TRY(dev->alloc_shared(std::max<uint64_t>(bytes, 256u), 256, b));
        std::memset(b->host_ptr, 0, b->size);
        return Status::Ok();
    }

    Status alloc_scratch() {
        const uint64_t R = M, H = mc.hidden, Q = mc.q_dim(), KV = mc.kv_dim(), I = mc.inter, V = mc.vocab;
        MG_TRY(alloc(R * 4u, &sc.ids));
        MG_TRY(alloc(R * 4u, &sc.pos));
        MG_TRY(alloc(R * 4u, &sc.slot));
        MG_TRY(alloc(R * 4u, &sc.masks));
        MG_TRY(alloc(R * 4u, &sc.masks_swa));
        MG_TRY(alloc(64u, &sc.fixpos));
        MG_TRY(alloc(R * H * 2u, &sc.h));
        MG_TRY(alloc(R * H * 2u, &sc.xn));
        MG_TRY(alloc(R * Q * 2u, &sc.q));
        MG_TRY(alloc(R * KV * 2u, &sc.k));
        MG_TRY(alloc(R * KV * 2u, &sc.v));
        MG_TRY(alloc(R * Q * 2u, &sc.g));
        MG_TRY(alloc(R * Q * 2u, &sc.ao));
        MG_TRY(alloc(R * Q * 2u, &sc.ag));
        MG_TRY(alloc(R * H * 2u, &sc.o));
        MG_TRY(alloc(R * I * 2u, &sc.mg));
        MG_TRY(alloc(R * I * 2u, &sc.mu));
        MG_TRY(alloc(R * I * 2u, &sc.act));
        MG_TRY(alloc(R * H * 2u, &sc.md));
        MG_TRY(alloc(uint64_t(kMaxStepRows) * H * 2u, &sc.fn));
        MG_TRY(alloc(uint64_t(kMaxStepRows) * V * 4u, &sc.logits));
        MG_TRY(alloc(uint64_t(kMaxStepRows) * 4u, &sc.am_ids));
        MG_TRY(alloc(uint64_t(kMaxStepRows) * 4u, &sc.am_vals));
        MG_TRY(alloc(uint64_t(kMaxSeeds) * H / 2u, &sc.seed_w));
        MG_TRY(alloc(uint64_t(kMaxSeeds) * H / 16u, &sc.seed_s));
        MG_TRY(alloc(uint64_t(kMaxStepRows) * kMaxSeeds * 4u, &sc.seed_logits));
        MG_TRY(alloc(64u * 4u, &sc.inv_freq));
        mg_rope_inv_freq_fp32(mc.rope_theta, static_cast<float*>(sc.inv_freq.host_ptr));
        if (df != nullptr) MG_TRY(alloc(uint64_t(df->config().num_taps) * R * H * 2u, &sc.taps));
        return Status::Ok();
    }

    Status ensure_dump() {
        if (sc.dump.valid()) return Status::Ok();
        return alloc(uint64_t(mc.layers) * M * mc.hidden * 2u, &sc.dump);
    }

    // Prefix-cache build fingerprint: family, bundle format / tier, KV dtype, pass grid, codec layout, ring geometry,
    // model_fp + json_meta hash and every knob that changes cached KV numerics (NAX prompt passes).
    void compute_build_fp() {
        format::Blake3Hasher h;
        const char tag[8] = {'M', 'G', '1', '5', 'F', 'P', '0', '1'};
        h.update(tag, sizeof(tag));
        const uint32_t ints[] = {static_cast<uint32_t>(ModelFamily::MuseGlimmer),
                                 info.format_version,
                                 info.weight_tier,
                                 static_cast<uint32_t>(KVDtype::BF16),
                                 G,
                                 kCodecLayoutVersion,
                                 mc.window,
                                 rg.capacity,
                                 (prefill_nax.load() ? 1u : 0u) |
                                     (prefill_nax.load() && swiglu_nax ? 2u : 0u) |
                                     (prefill_nax.load() && pf_fuse ? 4u : 0u)};  // NAX prompt passes change cached KV numerics
        h.update(ints, sizeof(ints));
        h.update(info.model_fp.data(), info.model_fp.size());
        const Hash256 js = format::blake3_hash(info.json_meta.data(), info.json_meta.size());
        h.update(js.data(), js.size());
        fp = h.finalize();
    }

    Status create(const EngineConfig& c, const BundleInfo& bi) {
        cfg = c;
        info = bi;
        MG_TRY(parse_mg_config(bi.json_meta, &mc));
        post_eps = mc.post_eps;
        if (cfg.kv_dtype != KVDtype::BF16) return err(ErrorCode::Unsupported, "only the BF16 KV pool is supported");
        G = cfg.kv_page_tokens;
        if (G < 32 || G > kMaxKvPageTokens || (G % 32u) != 0) {
            return err(ErrorCode::InvalidArgument, "kv_page_tokens must be a multiple of 32 in [32, 1024] (pass grid)");
        }
        C = G;
        const uint32_t pass_cap = mg_rollback_set(kEnvNoGrid2k) ? kMaxKvPageTokens : kMaxPassGrid;
        if (!env_on(kEnvNoV2Prefill)) C = std::max(G, (std::min(cfg.prefill_chunk, pass_cap) / G) * G);
        burst_drain = !mg_rollback_set(kEnvNoBurstDrain);
        M = std::max(C, kMaxStepRows);
        max_len = std::min(cfg.max_model_len, mc.max_positions);
        if (max_len < 2) return err(ErrorCode::InvalidArgument, "max_model_len too small");
        cfg.max_model_len = max_len;
        cfg.max_num_seqs = std::max<uint32_t>(1u, cfg.max_num_seqs);
        strict = cfg.strict_rows_exact;
        profile = env_on(kEnvProfile);
        fused_qkvg = !env_on(kEnvNoFusedQkvg);
        batch_draft = !env_on(kEnvNoBatchDraft);
        multi_graft = !env_on(kEnvNoMultiGraft);
        pf_fuse = env_on(kEnvPfFuse) && !env_on(kEnvNoPfFuse);
        dyn_budget = env_on(kEnvDynBudget) && !env_on(kEnvNoDynBudget);
        bs_verify_curve.default_anchor_ms = 14.0;
        bs_verify_curve.default_slot_ms = 0.5;
        bs_verify_curve.default_slope_ms = 0.45;
        df_draft_ema.default_base_ms = 2.0;
        df_draft_ema.default_per_depth_ms = 0.0;
        bs_planner_scratch.reserve(kMaxSpecBatch, kMaxStepRows);
        bs_plan.slots.reserve(kMaxSpecBatch);
        early_reject = env_on(kEnvEarlyReject) && !env_on(kEnvNoEarlyReject);

        MG_TRY(MetalDevice::create(&dev));
        MG_TRY(load_muse_glimmer_metallib(*dev, cfg));
        MG_TRY(kern.init(*dev));
        MG_TRY(MetalCommandStream::create(*dev, kMaxArgTableSlots, &stream));
        nax_ok = dev->caps().supports_nax;
        prefill_nax = nax_ok && !env_on(kEnvNoPrefillNax);
        fast_verify = nax_ok && !strict && !env_on(kEnvNoFastVerify);
        batch_nax = nax_ok && !strict && !env_on("DYNAMO_NO_MG_W7_BATCH_NAX");
        if (const auto n = mg_parse_u32(std::getenv("DYNAMO_MG_W7_BATCH_NAX_MIN"))) {
            batch_nax_min = std::clamp(*n, 1u, kMaxBatch);
        }
        prefill_drain = !env_on("DYNAMO_NO_MG_W7_PREFILL_DRAIN");
        batch_spec = !env_on("DYNAMO_NO_MG_W7_BATCH_SPEC");
        sampled_tree = !env_on("DYNAMO_NO_MG_W7_SAMPLED_TREE");
        swiglu_nax = kern.swiglu_nax();
        morph_spec = !env_on(kEnvNoMorphSpec);
        window_ingest = !env_on(kEnvNoWindowIngest);
        two_cmdbuf = !env_on(kEnvNo2CmdBuf);
        spec_gate.set_cost_aware(!env_on(kEnvNoC4Fix));

        BundleLoadOptions lo{};
        lo.wire_weights_on_start = cfg.wire_weights_on_start;
        MG_TRY(MgWeights::load(bi.path.empty() ? cfg.model_path : bi.path, dev.get(), lo, mc, &w));

        // ---- spec mode + DFlash-2 companion ------------------------------------------------------------------
        const SpecMode req = cfg.spec.mode;
        std::string dpath = cfg.draft_model_path;
        if (dpath.empty()) {
            const std::string sib = mg_default_assistant_path(bi.path.empty() ? cfg.model_path : bi.path);
            if (file_exists(sib)) dpath = sib;
        }
        const bool want_drafter = has_dflash_mode(req) || req == SpecMode::Cascade;
        std::unique_ptr<MgDraftWeights> dw;
        MgDraftConfig dcfg;
        if (want_drafter && !dpath.empty()) {
            // Parse the assistant config from its header (pread, no mmap), then map + wire it.
            BundleInfo dinfo;
            MG_TRY(peek_bundle_info(dpath, &dinfo));
            if (dinfo.family != ModelFamily::MuseGlimmer) return err(ErrorCode::InvalidArgument, dpath + " is not a Muse-Glimmer bundle");
            MG_TRY(parse_mg_draft_config(dinfo.json_meta, &dcfg));
            MG_TRY(validate_mg_draft_pair(mc, dcfg));
            BundleLoadOptions dlo{};
            dlo.wire_weights_on_start = cfg.wire_weights_on_start;
            MG_TRY(MgDraftWeights::load(dpath, dev.get(), dlo, dcfg, &dw));
        }
        MG_TRY(mg_resolve_spec_mode(req, dw != nullptr, &spec_mode));
        if (dw != nullptr && has_dflash_mode(spec_mode)) {
            MG_TRY(MgDrafter::create(*dev, kern, mc, *w, std::move(dw), dcfg, M, &df));
            df->set_nax_block(nax_ok && !env_on(kEnvNoNaxDraft));
        }
        morph_spec = morph_spec && spec_mode != SpecMode::Off;

        // ---- KV: SWA rings + paged full layers --------------------------------------------------------------------
        MG_TRY(mg_ring_geometry(mc, df ? &df->config() : nullptr, max_len, M, &rg));
        KVGeometrySpec gs{};
        gs.num_full_layers = std::max<uint32_t>(1u, mc.num_full);
        gs.num_kv_heads = mc.hkv;
        gs.head_dim = kHeadDim;
        MG_TRY(KVPoolGeometry::compute(gs, KVDtype::BF16, G, &geom));
        compute_build_fp();
        codec = std::make_unique<MgStateCodec>(mc, rg, G);
        MG_TRY(KVCacheManager::create(*dev, cfg, geom, codec.get(), fp, &mgr));
        pages_total = mgr->pages_total();
        {
            SequenceKVState probe;
            for (uint32_t f = 0; f < mc.num_full; ++f) {
                const FullLayerKVViews v = get_full_layer_kv_views(*mgr, probe, f);
                if (!v.kv_cache_k.valid() || !v.kv_cache_v.valid()) return err(ErrorCode::BackendError, "KV pool planes");
                full_k.push_back(v.kv_cache_k);
                full_v.push_back(v.kv_cache_v);
            }
        }
        states.resize(cfg.max_num_seqs);
        for (auto& s : states) {
            MG_TRY(MgSlotState::create(*dev, rg, &s));
            if (df != nullptr) {
                s->df_pend_cap = kMaxStepRows;  // >= one step's accepted rows; <= the drafter's ingest scratch
                MG_TRY(dev->alloc_unwired_shared(uint64_t(df->config().num_taps) * s->df_pend_cap * mc.hidden * 2u,
                                                 &s->df_pend));
            }
        }
        if (morph_spec) {  // greedy requests only (init_active_drafter)
            morph_vocab = init_mg_morph_vocab(cfg, info, mc);
            morph_corpus = std::make_shared<armature::cache::MorphSessionCorpus>(
                armature::cache::MorphSpecConfig::default_preset(), morph_vocab);
            const auto mcfg = (cfg.max_num_seqs > 4u)
                ? armature::cache::MorphSpecConfig::compact_slot_preset()
                : armature::cache::MorphSpecConfig::default_preset();
            morph_drafters.resize(cfg.max_num_seqs);
            for (uint32_t i = 0; i < cfg.max_num_seqs; ++i) {
                morph_drafters[i] = std::make_unique<armature::cache::MorphSpecDrafter>(
                    mcfg, mc.stop_ids, morph_vocab, morph_corpus);
            }
        }
        status.resize(cfg.max_num_seqs);
        for (uint32_t i = 0; i < status.size(); ++i) {
            status[i].id = i;
            status[i].n_ctx = max_len;
        }
        MG_TRY(alloc_scratch());
        sampler.build(static_cast<const float*>(sc.logits.host_ptr), mc.vocab, SamplingParams{});  // size once
        metrics.spec_enabled = spec_mode != SpecMode::Off;
        metrics.kv_pages_total = pages_total;
        return Status::Ok();
    }

    // =================================================================================================================
    // frames
    // =================================================================================================================
    inline void barrier() { stream->stage_barrier(StageBarrier::DispatchToDispatch); }

    Status begin() {
        MG_TRY(stream->begin_frame());
        if (profile) prof_t = Clock::now();
        return Status::Ok();
    }
    Status end() {
        uint64_t v = 0;
        MG_TRY(stream->commit(&v));
        return stream->wait_event(v);
    }
    // DYNAMO_MG_PROFILE=1: close the frame, attribute its wall time to `p`, open a new one.
    Status pmark(Phase p) {
        if (!profile) return Status::Ok();
        MG_TRY(end());
        const auto now = Clock::now();
        prof_ms[static_cast<size_t>(p)] += std::chrono::duration<double, std::milli>(now - prof_t).count();
        prof_n[static_cast<size_t>(p)] += 1;
        MG_TRY(stream->begin_frame());
        prof_t = Clock::now();
        return Status::Ok();
    }

    KvBind bind(uint32_t l, const Group& G_) const {
        KvBind b;
        if (mc.full[l] != 0) {
            const uint32_t f = static_cast<uint32_t>(mc.full_index[l]);
            b.k = full_k[f];
            b.v = full_v[f];
            b.table = G_.kv->full_page_table_gpu;
            b.pt = geom.page_tokens;
            b.window = 0;
        } else {
            const uint32_t i = static_cast<uint32_t>(mc.swa_index[l]);
            b.k = G_.st->swa_k_plane(i);
            b.v = G_.st->swa_v_plane(i);
            b.table = G_.st->table();
            b.pt = rg.capacity;
            b.window = mc.window;
        }
        return b;
    }

    // Host-side bounds checks of every group (Finding 4): ring capacity + table, paged coverage + page ids.
    Status check_frame(const Frame& F) const {
        if (F.rows == 0 || F.rows > M || F.ng == 0) return err(ErrorCode::InvalidArgument, "frame: bad row count");
        if (!F.nax_gemm && F.rows > kMaxStepRows) return err(ErrorCode::InvalidArgument, "frame: strict frames are <= 32 rows");
        if (F.nax_attn && (F.ng != 1 || F.g[0].tree)) return err(ErrorCode::InvalidArgument, "frame: NAX attention is single-group causal");
        if (F.head_rows > kMaxStepRows || F.head_row0 + F.head_rows > F.rows) return err(ErrorCode::InvalidArgument, "frame: head rows");
        uint32_t next = 0;
        for (uint32_t i = 0; i < F.ng; ++i) {
            const Group& G_ = F.g[i];
            if (G_.kv == nullptr || G_.st == nullptr || G_.rows == 0 || G_.row0 != next) {
                return err(ErrorCode::InvalidArgument, "frame: groups must tile the rows");
            }
            next += G_.rows;
            const uint32_t end_slot = G_.pos0 + G_.rows;
            if (end_slot > max_len) return err(ErrorCode::ContextOverflow, "frame: positions beyond max_model_len");
            if (mc.num_swa > 0 && !mg_ring_fits(rg.capacity, rg.table_len, mc.window, G_.rows, end_slot)) {
                return err(ErrorCode::InvalidArgument, "frame: SWA ring bounds");
            }
            if (mc.num_full > 0 && !mg_paged_fits(*G_.kv, geom.page_tokens, pages_total, end_slot)) {
                return err(ErrorCode::InvalidArgument, "frame: paged KV not allocated / page id out of range");
            }
        }
        if (next != F.rows) return err(ErrorCode::InvalidArgument, "frame: groups do not cover the rows");
        return Status::Ok();
    }

    Status linear(bool nax, const BufferView& x, uint32_t rows, uint32_t xs, const NvFp4Weight& wt, const BufferView& y,
                  bool out_f32 = false) {
        return mg_linear(kern, *stream, nax, x, rows, xs, wt, y, 0, out_f32);
    }

    Status encode_head(uint32_t row0, uint32_t n, bool nax) {
        const uint32_t H = mc.hidden;
        barrier();
        MG_TRY(kern.standard_rmsnorm(*stream, sc.h.view(uint64_t(row0) * H * 2u), w->final_norm, sc.fn.view(), n, H, mc.rms_eps));
        barrier();
        MG_TRY(linear(nax && n >= kFastVerifyMinR, sc.fn.view(), n, H, w->lm_head, sc.logits.view(), true));
        barrier();
        MG_TRY(kern.softcap(*stream, sc.logits.view(), sc.logits.view(), n, mc.vocab, mc.out_mult, mc.softcap));
        barrier();
        MG_TRY(kern.argmax(*stream, sc.logits.view(), n, mc.vocab, sc.am_ids.view(), sc.am_vals.view()));
        return pmark(Phase::LmHead);
    }

    // Early rejection, phase 1: final norm of every tree row + logits of the seed columns only (same GEMV path as
    // the full head: `nax` must be the value encode_head would use for all `n` rows).
    Status encode_seed_head(uint32_t n, uint32_t seeds, bool nax) {
        const uint32_t H = mc.hidden;
        barrier();
        MG_TRY(kern.standard_rmsnorm(*stream, sc.h.view(), w->final_norm, sc.fn.view(), n, H, mc.rms_eps));
        barrier();
        const NvFp4Weight sw{sc.seed_w.view(), sc.seed_s.view(), w->lm_head.gscale, seeds, H};
        MG_TRY(linear(nax && n >= kFastVerifyMinR, sc.fn.view(), n, H, sw, sc.seed_logits.view(), true));
        barrier();
        MG_TRY(kern.softcap(*stream, sc.seed_logits.view(), sc.seed_logits.view(), n, seeds, mc.out_mult, mc.softcap));
        return pmark(Phase::LmHead);
    }

    // Columns scored in phase 1: every distinct tree token, then recent output, then the prompt tail.
    uint32_t gather_seeds(const Active& a, const MgTreePlan& plan, std::array<int32_t, kMaxSeeds>& ids) {
        uint32_t n = 0;
        auto add = [&](int32_t t) {
            if (n >= kMaxSeeds || t < 0 || static_cast<uint32_t>(t) >= mc.vocab) return;
            if (std::find(ids.begin(), ids.begin() + n, t) == ids.begin() + n) ids[n++] = t;
        };
        for (uint32_t r = 0; r < plan.rows; ++r) add(plan.token[r]);
        const uint32_t have = std::min(a.n_recent, kMaxSeeds);
        for (uint32_t i = 0; i < have && n < kMaxSeeds; ++i) add(a.recent[(a.n_recent - 1u - i) % kMaxSeeds]);
        const std::vector<int32_t>& pr = a.req.prompt_tokens;
        for (size_t i = pr.size(); i > 0 && pr.size() - i < 2u * kMaxSeeds && n < kMaxSeeds; --i) add(pr[i - 1u]);
        const uint64_t wb = mc.hidden / 2u, sb = mc.hidden / 16u;
        const auto* src_w = static_cast<const uint8_t*>(w->lm_head.w.host_ptr);
        const auto* src_s = static_cast<const uint8_t*>(w->lm_head.s.host_ptr);
        for (uint32_t j = 0; j < n; ++j) {
            std::memcpy(static_cast<uint8_t*>(sc.seed_w.host_ptr) + j * wb, src_w + uint64_t(ids[j]) * wb, wb);
            std::memcpy(static_cast<uint8_t*>(sc.seed_s.host_ptr) + j * sb, src_s + uint64_t(ids[j]) * sb, sb);
        }
        return n;
    }

    // Phase 2: full head on the surviving rows only; scatters their argmaxes into target[] (pruned rows stay -1).
    Status head_survivors(const MgTreePlan& plan, const int32_t* seeds, uint32_t n_seeds, bool nax,
                          std::array<int32_t, kMaxTreeRows>& target, uint64_t* out_valid_mask = nullptr) {
        const uint32_t R = plan.rows, H = mc.hidden;
        const bool use_nax = nax && R >= kFastVerifyMinR;  // decided by R so the arithmetic matches the full head
        std::array<uint32_t, kMaxTreeRows> act{};
        const uint32_t n = mg_early_reject(plan, static_cast<const float*>(sc.seed_logits.host_ptr), n_seeds, seeds,
                                           n_seeds, use_nax ? kNaxRejectMargin : 0.0f, act);
        auto* fn = static_cast<uint16_t*>(sc.fn.host_ptr);
        for (uint32_t i = 0; i < n; ++i) {
            if (act[i] != i) std::memcpy(fn + uint64_t(i) * H, fn + uint64_t(act[i]) * H, uint64_t(H) * 2u);
        }
        MG_TRY(begin());
        auto enc = [&]() -> Status {
            MG_TRY(linear(use_nax, sc.fn.view(), n, H, w->lm_head, sc.logits.view(), true));
            barrier();
            MG_TRY(kern.softcap(*stream, sc.logits.view(), sc.logits.view(), n, mc.vocab, mc.out_mult, mc.softcap));
            barrier();
            MG_TRY(kern.argmax(*stream, sc.logits.view(), n, mc.vocab, sc.am_ids.view(), sc.am_vals.view()));
            return pmark(Phase::LmHead);
        };
        const Status es = enc();
        MG_TRY(end());
        MG_TRY(es);
        target.fill(-1);
        uint64_t vmask = 0ULL;
        for (uint32_t i = 0; i < n; ++i) {
            target[act[i]] = static_cast<const int32_t*>(sc.am_ids.host_ptr)[i];
            if (act[i] < 64u) vmask |= (1ULL << act[i]);
        }
        if (out_valid_mask != nullptr) *out_valid_mask = vmask;
        ctr.early_reject_steps += n < R ? 1u : 0u;
        ctr.early_reject_rows_saved += R - n;
        return Status::Ok();
    }

    Status encode_frame(const Frame& F) {
        MG_TRY(check_frame(F));
        MetalCommandStream& s = *stream;
        MgKernels& k = kern;
        const uint32_t R = F.rows, H = mc.hidden, Q = mc.q_dim(), KV = mc.kv_dim(), I = mc.inter;
        const bool nax = F.nax_gemm;
        MG_TRY(k.embed_nvfp4(s, sc.ids.view(), w->embed, mc.vocab, sc.h.view(), R, true, mc.rms_eps));
        barrier();
        MG_TRY(k.centered_rmsnorm(s, sc.h.view(), w->layers[0].in_norm, sc.xn.view(), R, H, mc.rms_eps));
        MG_TRY(pmark(Phase::Embed));
        const MgDraftConfig* dcfg = df ? &df->config() : nullptr;
        for (uint32_t l = 0; l < mc.layers; ++l) {
            const MgLayerWeights& L = w->layers[l];
            const bool swa = mc.full[l] == 0;
            barrier();
            const NvFp4Weight qkvg[4] = {L.q, L.k, L.v, L.g};
            const BufferView qkvg_y[4] = {sc.q.view(), sc.k.view(), sc.v.view(), sc.g.view()};
            // Prompt passes only: verify / decode frames never carry >= 128 rows.
            if (nax && pf_fuse && k.can_nax_qkvg(R, qkvg)) {
                MG_TRY(k.nax_qkvg(s, sc.xn.view(), R, H, qkvg, qkvg_y));
                ctr.pf_fused_layers += 1;
            } else if (nax || !fused_qkvg) {
                MG_TRY(linear(nax, sc.xn.view(), R, H, L.q, sc.q.view()));
                MG_TRY(linear(nax, sc.xn.view(), R, H, L.k, sc.k.view()));
                MG_TRY(linear(nax, sc.xn.view(), R, H, L.v, sc.v.view()));
                MG_TRY(linear(nax, sc.xn.view(), R, H, L.g, sc.g.view()));
            } else {
                MG_TRY(k.nvfp4_gemv(s, sc.xn.view(), R, H, qkvg, qkvg_y, 4));
            }
            MG_TRY(pmark(Phase::AttnProj));
            barrier();
            MG_TRY(k.qk_norm_rope(s, sc.q.view(), sc.q.view(), sc.pos.view(), R, mc.hq, QkNorm::NoScale, mc.qk_scale, swa,
                                  sc.inv_freq.view(), BufferView{}, mc.rms_eps));
            MG_TRY(k.qk_norm_rope(s, sc.k.view(), sc.k.view(), sc.pos.view(), R, mc.hkv, QkNorm::NoScale, 1.0f, swa,
                                  sc.inv_freq.view(), BufferView{}, mc.rms_eps));
            barrier();
            for (uint32_t i = 0; i < F.ng; ++i) {
                const Group& G_ = F.g[i];
                const KvBind b = bind(l, G_);
                MG_TRY(k.kv_append(s, sc.k.view(uint64_t(G_.row0) * KV * 2u), sc.v.view(uint64_t(G_.row0) * KV * 2u),
                                   b.k, b.v, b.table, sc.slot.view(uint64_t(G_.row0) * 4u), G_.rows, mc.hkv, b.pt));
            }
            barrier();
            for (uint32_t i = 0; i < F.ng; ++i) {
                const Group& G_ = F.g[i];
                const KvBind b = bind(l, G_);
                if (F.nax_attn) {
                    AttnPrefillArgs pa{};
                    pa.q = sc.q.view(uint64_t(G_.row0) * Q * 2u);
                    pa.k_pool = b.k; pa.v_pool = b.v; pa.page_table = b.table;
                    pa.out = sc.ao.view(uint64_t(G_.row0) * Q * 2u);
                    pa.rows = G_.rows; pa.pos0 = G_.pos0; pa.hq = mc.hq; pa.hkv = mc.hkv; pa.page_tokens = b.pt;
                    pa.window = b.window; pa.causal = true;
                    MG_TRY(k.attn_prefill_nax(s, pa));
                } else {
                    AttnArgs aa{};
                    aa.q = sc.q.view(uint64_t(G_.row0) * Q * 2u);
                    aa.k_pool = b.k; aa.v_pool = b.v; aa.page_table = b.table;
                    aa.positions = sc.pos.view(uint64_t(G_.row0) * 4u);
                    aa.masks = (swa ? sc.masks_swa : sc.masks).view(uint64_t(G_.row0) * 4u);
                    aa.out = sc.ao.view(uint64_t(G_.row0) * Q * 2u);
                    aa.rows = G_.rows; aa.hq = mc.hq; aa.hkv = mc.hkv; aa.pos0 = G_.pos0; aa.window = b.window;
                    aa.page_tokens = b.pt; aa.use_mask = G_.tree; aa.window_from_pos0 = false;
                    MG_TRY(k.attn_decode(s, aa));
                }
            }
            barrier();
            MG_TRY(k.attn_gate(s, sc.ao.view(), sc.g.view(), sc.ag.view(), R, Q));
            barrier();
            MG_TRY(linear(nax, sc.ag.view(), R, Q, L.o, sc.o.view()));
            barrier();
            MG_TRY(k.add_rmsnorm(s, sc.o.view(), L.post_attn_norm, sc.h.view(), R, H, post_eps, L.pre_ff_norm, sc.xn.view(),
                                 mc.rms_eps));
            MG_TRY(pmark(Phase::Attn));
            barrier();
            if (nax && swiglu_nax && R >= kNaxMinRows) {
                MG_TRY(k.nax_swiglu(s, sc.xn.view(), R, H, L.gate, L.up, sc.act.view()));
            } else {
                if (nax) {
                    MG_TRY(linear(true, sc.xn.view(), R, H, L.gate, sc.mg.view()));
                    MG_TRY(linear(true, sc.xn.view(), R, H, L.up, sc.mu.view()));
                } else {
                    const NvFp4Weight mats[2] = {L.gate, L.up};
                    const BufferView ys[2] = {sc.mg.view(), sc.mu.view()};
                    MG_TRY(k.nvfp4_gemv(s, sc.xn.view(), R, H, mats, ys, 2));
                }
                barrier();
                MG_TRY(k.swiglu(s, sc.mg.view(), sc.mu.view(), sc.act.view(), R, I));
            }
            barrier();
            MG_TRY(linear(nax, sc.act.view(), R, I, L.down, sc.md.view()));
            barrier();
            const bool last = l + 1u == mc.layers;
            MG_TRY(k.add_rmsnorm(s, sc.md.view(), L.post_ff_norm, sc.h.view(), R, H, post_eps,
                                 last ? BufferView{} : w->layers[l + 1].in_norm, last ? BufferView{} : sc.xn.view(),
                                 mc.rms_eps));
            const uint64_t hb = uint64_t(R) * H * 2u;
            if (F.taps && dcfg != nullptr) {
                for (uint32_t t = 0; t < dcfg->num_taps; ++t) {
                    if (dcfg->taps[t] != l) continue;
                    // dispatch (h written) -> blit -> dispatch (h overwritten, taps read); nothing else to stall.
                    s.stage_barrier(window_ingest ? StageBarrier::DispatchToBlit : StageBarrier::AllToAll);
                    s.copy_buffer(sc.h.view(0, hb), sc.taps.view(uint64_t(t) * M * H * 2u, hb), hb);
                    s.stage_barrier(window_ingest ? StageBarrier::BlitToDispatch : StageBarrier::AllToAll);
                }
            }
            if (F.collect) {
                s.stage_barrier(StageBarrier::AllToAll);
                s.copy_buffer(sc.h.view(0, hb), sc.dump.view(uint64_t(l) * M * H * 2u, hb), hb);
                s.stage_barrier(StageBarrier::AllToAll);
            }
            MG_TRY(pmark(Phase::Mlp));
        }
        if (F.head_rows > 0) MG_TRY(encode_head(F.head_row0, F.head_rows, nax));
        if (F.seeds > 0) MG_TRY(encode_seed_head(R, F.seeds, nax));
        if (F.ingest && df != nullptr) {
            std::array<MgIngestGroup, kMaxBatch> ig{};
            for (uint32_t i = 0; i < F.ng; ++i) ig[i] = MgIngestGroup{F.g[i].st, F.g[i].row0, F.g[i].rows, F.g[i].pos0};
            s.stage_barrier(window_ingest ? StageBarrier::DispatchToDispatch : StageBarrier::AllToAll);
            MG_TRY(df->encode_ingest(s, sc.taps.view(), M, ig.data(), F.ng, nax && R >= kNaxMinRows));
            ctr.ingest_rows += R;
            MG_TRY(pmark(Phase::Draft));
        }
        return Status::Ok();
    }

    Status run_frame(const Frame& F) {
        MG_TRY(begin());
        const Status st = encode_frame(F);
        if (!st.ok()) {
            (void)end();
            return st;
        }
        return end();
    }

    // Tree rows [0, R) of one group: ids / logical positions pos0 + depth / KV slots pos0 + r / full + SWA masks.
    // Writes the group's rows at [row0, row0 + R); masks stay group-relative.
    void fill_tree(uint32_t pos0, uint32_t R, const int32_t* tok, const uint32_t* depth, const uint32_t* mask,
                   uint32_t row0 = 0) {
        auto* hid = static_cast<int32_t*>(sc.ids.host_ptr);
        auto* hpos = static_cast<int32_t*>(sc.pos.host_ptr);
        auto* hslot = static_cast<int32_t*>(sc.slot.host_ptr);
        auto* hm = static_cast<uint32_t*>(sc.masks.host_ptr);
        auto* hs = static_cast<uint32_t*>(sc.masks_swa.host_ptr);
        for (uint32_t r = 0; r < R; ++r) {
            hid[row0 + r] = tok[r];
            hpos[row0 + r] = static_cast<int32_t>(pos0 + depth[r]);
            hslot[row0 + r] = static_cast<int32_t>(pos0 + r);
            hm[row0 + r] = mask[r];
            uint32_t sw = 0;
            for (uint32_t j = 0; j < R; ++j) {
                if (((mask[r] >> j) & 1u) != 0u && depth[j] + mc.window > depth[r]) sw |= 1u << j;
            }
            hs[row0 + r] = sw;
        }
    }

    // Logits row r of the last head (softcapped, host-visible).
    const float* logits_row(uint32_t r) const {
        return static_cast<const float*>(sc.logits.host_ptr) + uint64_t(r) * mc.vocab;
    }

    // =================================================================================================================
    // slots
    // =================================================================================================================
    Status acquire(uint32_t seq_id, SequenceKVState** kv, MgSlotState** st, uint32_t* idx) {
        *kv = nullptr;
        const Status as = mgr->acquire_slot(seq_id, kv);
        if (!as.ok() || *kv == nullptr) {
            *kv = nullptr;
            return as.ok() ? err(ErrorCode::Busy, "no KV slot") : as;
        }
        if ((*kv)->family == nullptr) {
            if (next_state >= states.size()) {
                mgr->release_slot(seq_id);
                *kv = nullptr;
                return err(ErrorCode::Busy, "no free slot state");
            }
            (*kv)->family = states[next_state++].get();
        }
        *st = static_cast<MgSlotState*>((*kv)->family);
        (*st)->reset();
        *idx = 0;
        for (uint32_t i = 0; i < states.size(); ++i) {
            if (states[i].get() == *st) *idx = i;
        }
        return Status::Ok();
    }

    bool prefix_enabled() const noexcept { return cfg.enable_prefix_cache && cfg.enable_ring_snapshots; }

    // Prefix lookup -> grid-aligned resume cursor (0 = cold). A match without a usable leaf snapshot is released and
    // the slot re-acquired (cold).
    Status lookup(uint32_t seq_id, SequenceKVState** kv, MgSlotState** st, uint32_t* idx, const int32_t* ids, uint32_t P,
                  uint32_t* start) {
        *start = 0;
        if (!prefix_enabled() || P < 2) return Status::Ok();
        PrefixMatch m;
        MG_TRY(mgr->lookup_and_restore(**kv, *stream, ids, P - 1u, &m));
        const uint32_t s = m.matched_tokens;
        const bool usable = s > 0 && m.has_leaf_snapshot && (s % G) == 0 && s < P;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.prefix_cache_queries_tot += 1;
            if (usable) metrics.prefix_cache_hits_total += 1;
            if (m.from_ssd && usable) {
                metrics.ssd_cache_hits_total += 1;
                metrics.ssd_cache_read_bytes_tot += m.ssd_read_bytes;
                metrics.ssd_cache_read_secs_tot += m.ssd_load_ms / 1000.0;
            }
        }
        if (s > 0 && !usable) {
            mgr->release_slot(seq_id);
            *kv = nullptr;
            MG_TRY(acquire(seq_id, kv, st, idx));
            return Status::Ok();
        }
        *start = s;
        return Status::Ok();
    }

    // Prompt rows [p0, p1) (p1 never crosses a grid point unless p0 is on it and p1 - p0 <= G): one NAX frame or
    // strict <= 32-row frames. `last_head`: logits of row p1 - 1 (sc row 0). `all_rows`: on_rows(abs_row0, n)
    // after each head block (logits rows 0..n-1 of sc.logits). `collect`: per-layer h / taps rows appended to dbg.
    // `P`: the prompt length. The first draft anchors at >= P, so no drafter key below P - window is ever visible:
    // chunks entirely below it skip the taps + ingest (the next ingest records the context hole in df_lo).
    uint32_t ingest_from(uint32_t P) const noexcept {
        if (!window_ingest || df == nullptr || P <= df->config().window) return 0;
        return P - df->config().window;
    }

    template <class OnRows>
    Status prompt_rows(SequenceKVState* kv, MgSlotState* st, const int32_t* ids, uint32_t p0, uint32_t p1, uint32_t P,
                       bool last_head, bool all_rows, MgDebugResult* collect, OnRows&& on_rows) {
        const bool nax = prefill_nax.load() && (p1 - p0) >= kNaxMinRows;
        if (collect != nullptr) MG_TRY(ensure_dump());
        for (uint32_t sub = p0; sub < p1;) {
            const uint32_t n = nax ? (p1 - p0) : std::min(kMaxStepRows, p1 - sub);
            kv->seq_len = sub;
            MG_TRY(mgr->ensure_capacity(*kv, sub + n));
            auto* hid = static_cast<int32_t*>(sc.ids.host_ptr);
            auto* hpos = static_cast<int32_t*>(sc.pos.host_ptr);
            auto* hslot = static_cast<int32_t*>(sc.slot.host_ptr);
            for (uint32_t r = 0; r < n; ++r) {
                hid[r] = ids[sub + r];
                hpos[r] = hslot[r] = static_cast<int32_t>(sub + r);
            }
            Frame F;
            F.rows = n;
            F.ng = 1;
            F.g[0] = Group{kv, st, 0, n, sub, false};
            F.nax_gemm = nax;
            F.nax_attn = nax;
            const bool need_ctx = df != nullptr && (collect != nullptr || sub + n > ingest_from(P));
            F.taps = need_ctx;
            F.ingest = need_ctx;
            if (df != nullptr && !need_ctx) ctr.ingest_skipped_rows += n;
            F.collect = collect != nullptr;
            if (last_head && sub + n == p1) {
                F.head_row0 = n - 1u;
                F.head_rows = 1;
            }
            MG_TRY(run_frame(F));
            ctr.prompt_passes += 1;
            (nax ? ctr.nax_passes : ctr.strict_passes) += 1;
            if (all_rows) {
                for (uint32_t r0 = 0; r0 < n; r0 += kLogitRowBlock) {
                    const uint32_t nb = std::min(kLogitRowBlock, n - r0);
                    MG_TRY(begin());
                    const Status hs = encode_head(r0, nb, false);
                    MG_TRY(end());
                    MG_TRY(hs);
                    on_rows(sub + r0, nb);
                }
            }
            if (collect != nullptr) {
                // Per-layer / per-tap streams; debug_forward concatenates them into [L][rows][H] / [T][rows][H].
                const uint64_t H = mc.hidden;
                const auto* d = static_cast<const uint16_t*>(sc.dump.host_ptr);
                dbg_layers_.resize(mc.layers);
                for (uint32_t l = 0; l < mc.layers; ++l) {
                    const uint16_t* src = d + uint64_t(l) * M * H;
                    dbg_layers_[l].insert(dbg_layers_[l].end(), src, src + uint64_t(n) * H);
                }
                if (df != nullptr) {
                    const uint32_t T = df->config().num_taps;
                    dbg_taps_.resize(T);
                    const auto* tp = static_cast<const uint16_t*>(sc.taps.host_ptr);
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint16_t* src = tp + uint64_t(t) * M * H;
                        dbg_taps_[t].insert(dbg_taps_[t].end(), src, src + uint64_t(n) * H);
                    }
                }
            }
            sub += n;
            kv->seq_len = sub;
        }
        return Status::Ok();
    }
    std::vector<std::vector<uint16_t>> dbg_layers_, dbg_taps_;

    // Next pass end for a prompt at cursor `pos`: the next pass-grid point (or P), split at the snapshot position
    // floor(P / G) * G so the prefix snapshot is always taken on a pass boundary.
    uint32_t cell_end(uint32_t pos, uint32_t P) const noexcept {
        const uint32_t end = std::min(P, (pos / C + 1u) * C);
        const uint32_t cap = (P / G) * G;
        return (pos < cap && cap < end) ? cap : end;
    }

    // Sample one token from head row r (softcapped logits); greedy uses the GPU argmax unless logit_bias is set.
    int32_t pick(const SamplingParams& sp, uint32_t r, uint64_t seed, uint64_t* counter) {
        if (!(sp.temperature > 0.0f)) {
            if (sp.logit_bias.empty()) return static_cast<const int32_t*>(sc.am_ids.host_ptr)[r];
            return mg_argmax_biased(logits_row(r), mc.vocab, sp.logit_bias);
        }
        sampler.build(logits_row(r), mc.vocab, sp);
        const double u = mg_philox_uniform(seed, 0x4D47u, (*counter)++);
        return sampler.sample(u);
    }

    // Run the remaining prompt passes of `a` up to (and including) the next grid point; captures the prefix
    // snapshot at cap_at. Returns first token when the prompt completed.
    Status prompt_cell(Active& a, bool* completed, int32_t* first) {
        *completed = false;
        const uint32_t end_pos = cell_end(a.pos, a.P);
        const bool last = end_pos == a.P;
        MG_TRY(prompt_rows(a.kv, a.st, a.req.prompt_tokens.data(), a.pos, end_pos, a.P, last, false,
                           nullptr, [](uint32_t, uint32_t) {}));
        a.pos = end_pos;
        if (a.cap_at != 0 && end_pos == a.cap_at) {
            a.kv->seq_len = end_pos;
            MG_TRY(mgr->capture_prompt_snapshot(*a.kv, *stream, a.req.prompt_tokens.data(), a.cap_at));
        }
        if (last) {
            *completed = true;
            *first = pick(a.req.sampling, 0, a.seed, &a.rng);
        }
        return Status::Ok();
    }

    // One rows-exact decode frame over B <= 16 slots: feeds next_tok at pos, samples out[b], advances pos.
    Status decode_core(Active* const* acts, uint32_t B, int32_t* out, std::vector<float>* rec_logits = nullptr) {
        Frame F;
        F.rows = B;
        F.ng = B;
        auto* hid = static_cast<int32_t*>(sc.ids.host_ptr);
        auto* hpos = static_cast<int32_t*>(sc.pos.host_ptr);
        auto* hslot = static_cast<int32_t*>(sc.slot.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *acts[b];
            if (a.pos >= max_len) return err(ErrorCode::ContextOverflow, "decode beyond max_model_len");
            a.kv->seq_len = a.pos;
            MG_TRY(mgr->ensure_capacity(*a.kv, a.pos + 1u));
            hid[b] = a.next_tok;
            hpos[b] = hslot[b] = static_cast<int32_t>(a.pos);
            F.g[b] = Group{a.kv, a.st, b, 1, a.pos, false};
        }
        // Deferred drafter rows go first, each in its own command buffer (ingest writes host scratch at encode time).
        for (uint32_t b = 0; b < B; ++b) MG_TRY(flush_pending(*acts[b]->st));
        F.head_rows = B;
        F.taps = df != nullptr;
        F.ingest = df != nullptr;
        F.nax_gemm = batch_nax && B >= batch_nax_min;
        MG_TRY(run_frame(F));
        ctr.decode_frames += 1;
        ctr.nax_decode_frames += F.nax_gemm ? 1u : 0u;
        ctr.max_batch = std::max<uint64_t>(ctr.max_batch, B);
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *acts[b];
            if (rec_logits != nullptr) rec_logits[b].insert(rec_logits[b].end(), logits_row(b), logits_row(b) + mc.vocab);
            out[b] = pick(a.req.sampling, b, a.seed, &a.rng);
            a.pos += 1;
            a.kv->seq_len = a.pos;
        }
        return Status::Ok();
    }

    // Copy the KV row of tree slot pos0 + row to pos0 + d in every layer (accepted #2 tooth) + its tap rows.
    // row / d are tree-local; tap_row0 is the group's first row inside the frame.
    Status encode_tooth_fixup(Active& a, uint32_t pos0, uint32_t row, uint32_t d, uint32_t tap_row0) {
        const uint32_t KV = mc.kv_dim();
        const uint64_t rb = uint64_t(KV) * 2u;
        static_cast<int32_t*>(sc.fixpos.host_ptr)[d] = static_cast<int32_t>(pos0 + d);  // one entry per moved row
        const uint32_t src = pos0 + row;
        for (uint32_t l = 0; l < mc.layers; ++l) {
            Group G_{a.kv, a.st, 0, 1, pos0, true};
            const KvBind b = bind(l, G_);
            uint64_t off = 0;
            if (mc.full[l] != 0) {
                const uint32_t pi = src / geom.page_tokens;
                if (pi >= a.kv->full_page_ids.size()) return err(ErrorCode::InvalidArgument, "fixup: page not allocated");
                const int32_t pid = a.kv->full_page_ids[pi];
                if (pid < 0 || static_cast<uint32_t>(pid) >= pages_total) return err(ErrorCode::InvalidArgument, "fixup: page id");
                off = (uint64_t(pid) * geom.page_tokens + src % geom.page_tokens) * rb;
            } else {
                off = uint64_t(src % rg.capacity) * rb;
            }
            if (off + rb > b.k.size) return err(ErrorCode::InvalidArgument, "fixup: source row outside the KV plane");
            MG_TRY(kern.kv_append(*stream, b.k.slice(off, rb), b.v.slice(off, rb), b.k, b.v, b.table, sc.fixpos.view(uint64_t(d) * 4u, 4u), 1,
                                  mc.hkv, b.pt));
        }
        if (df != nullptr) {
            const uint64_t H = mc.hidden;
            stream->stage_barrier(StageBarrier::AllToAll);
            for (uint32_t t = 0; t < df->config().num_taps; ++t) {
                stream->copy_buffer(sc.taps.view((uint64_t(t) * M + tap_row0 + row) * H * 2u, H * 2u),
                                    sc.taps.view((uint64_t(t) * M + tap_row0 + d) * H * 2u, H * 2u), H * 2u);
            }
        }
        stream->stage_barrier(StageBarrier::AllToAll);
        ctr.kv_fixups += 1;
        return Status::Ok();
    }

    // ---- deferred drafter ingest (2-cmdbuf spec loop) -----------------------------------------------------------
    // Encode the pending tap rows of `st` into the open frame.
    Status encode_pending(MgSlotState& st, uint32_t io_slot = 0) {
        if (df == nullptr || st.df_pend_rows == 0) return Status::Ok();
        const MgIngestGroup ig{&st, 0, st.df_pend_rows, st.df_pend_pos0};
        MG_TRY(df->encode_ingest(*stream, st.df_pend.view(), st.df_pend_cap, &ig, 1, false, io_slot));
        ctr.ingest_rows += st.df_pend_rows;
        ctr.df_flushes += 1;
        st.df_pend_rows = 0;
        return Status::Ok();
    }
    Status flush_pending(MgSlotState& st) {
        if (df == nullptr || st.df_pend_rows == 0) return Status::Ok();
        MG_TRY(begin());
        const Status s = encode_pending(st);
        MG_TRY(end());
        return s;
    }

    // Keep the m accepted tap rows of the finished verify frame (an accepted #2 tooth sits in tree row `tooth_row`).
    // The GPU is idle on sc.taps here, so this is a plain host copy.
    Status defer_taps(MgSlotState& st, uint32_t pos0, uint32_t m, uint32_t row0, const uint32_t* path) {
        if (st.df_pend_rows > 0 && (st.df_pend_pos0 + st.df_pend_rows != pos0 || st.df_pend_rows + m > st.df_pend_cap)) {
            MG_TRY(flush_pending(st));
        }
        if (m > st.df_pend_cap || !st.df_pend.valid()) return err(ErrorCode::InvalidArgument, "defer: pending capacity");
        if (st.df_pend_rows == 0) st.df_pend_pos0 = pos0;
        const uint64_t H = mc.hidden, row = H * 2u;
        const auto* src = static_cast<const uint8_t*>(sc.taps.host_ptr);
        auto* dst = static_cast<uint8_t*>(st.df_pend.host_ptr);
        for (uint32_t t = 0; t < df->config().num_taps; ++t) {
            for (uint32_t r = 0; r < m; ++r) {
                const uint32_t from = path[r];
                std::memcpy(dst + (uint64_t(t) * st.df_pend_cap + st.df_pend_rows + r) * row,
                            src + (uint64_t(t) * M + row0 + from) * row, row);
            }
        }
        st.df_pend_rows += m;
        ctr.df_deferred_rows += m;
        return Status::Ok();
    }

    // Host-side tooth fix-up: copy the KV row of slot pos0 + row to pos0 + d in every layer (same bytes as the
    // kv_append path; shared unified memory, GPU idle). `done` stays false when a plane is not host-visible.
    Status host_tooth_fixup(Active& a, uint32_t pos0, uint32_t row, uint32_t d, bool* done) {
        *done = false;
        const uint64_t rb = uint64_t(mc.kv_dim()) * 2u;
        for (uint32_t l = 0; l < mc.layers; ++l) {
            Group G_{a.kv, a.st, 0, 1, pos0, true};
            const KvBind b = bind(l, G_);
            if (b.k.host_ptr == nullptr || b.v.host_ptr == nullptr) return Status::Ok();
            const uint32_t at[2] = {pos0 + row, pos0 + d};
            uint64_t off[2] = {0, 0};
            for (uint32_t i = 0; i < 2; ++i) {
                if (mc.full[l] != 0) {
                    const uint32_t pi = at[i] / geom.page_tokens;
                    if (pi >= a.kv->full_page_ids.size()) return err(ErrorCode::InvalidArgument, "fixup: page not allocated");
                    const int32_t pid = a.kv->full_page_ids[pi];
                    if (pid < 0 || static_cast<uint32_t>(pid) >= pages_total) return err(ErrorCode::InvalidArgument, "fixup: page id");
                    off[i] = (uint64_t(pid) * geom.page_tokens + at[i] % geom.page_tokens) * rb;
                } else {
                    off[i] = uint64_t(at[i] % rg.capacity) * rb;
                }
                if (off[i] + rb > b.k.size || off[i] + rb > b.v.size) {
                    return err(ErrorCode::InvalidArgument, "fixup: row outside the KV plane");
                }
            }
            if (off[0] == off[1]) continue;
            for (void* plane : {b.k.host_ptr, b.v.host_ptr}) {
                auto* base = static_cast<uint8_t*>(plane);
                std::memcpy(base + off[1], base + off[0], rb);
            }
        }
        ctr.kv_fixups += 1;
        *done = true;
        return Status::Ok();
    }

    // Test hook: every drafter key an anchor >= st.df_len can see.
    Status dump_df_ring(MgSlotState& st, MgDraftRingDebug* out) {
        *out = MgDraftRingDebug{};
        MG_TRY(flush_pending(st));
        const uint32_t W = df->config().window, cap = st.geom.df_capacity, end_pos = st.df_len;
        out->df_lo = st.df_lo;
        out->df_len = end_pos;
        out->first = end_pos >= W ? end_pos - W + 1u : 0u;
        const uint64_t rb = uint64_t(st.geom.df_kv_dim) * 2u;
        for (uint32_t l = 0; l < st.geom.df_layers; ++l) {
            for (const BufferView& pl : {st.df_k_plane(l), st.df_v_plane(l)}) {
                const auto* base = static_cast<const uint8_t*>(pl.host_ptr);
                if (base == nullptr) return err(ErrorCode::BackendError, "dump_df_ring: ring not host visible");
                for (uint32_t pos = out->first; pos < end_pos; ++pos) {
                    const uint8_t* r = base + uint64_t(pos % cap) * rb;
                    out->live.insert(out->live.end(), r, r + rb);
                }
            }
        }
        return Status::Ok();
    }

    // One sequence's part of a speculative step (B = 1 tree, or one group of a batched frame).
    struct SpecJob {
        Active*                         a = nullptr;
        uint32_t                        pos0 = 0, row0 = 0, k = 0;
        std::array<int32_t, kMaxDraftK> chain{};
        std::array<int32_t, kMaxDraftK> alt{};
        std::array<float, kMaxDraftK>   chain_probs{};  // per-step conditional acceptance probs for dynamic budgeting
        bool                            from_suffix = false, from_df = false, has_alt = false;
        bool                            need_df = false;  // a drafter block is still to be run for this step
        uint32_t                        max_k = 0;
        MgTreePlan                      plan{};
        MgAcceptResult                  acc{};
    };

    void init_active_drafter(Active& a, const int32_t* prompt_ids, uint32_t P) {
        if (spec_mode == SpecMode::Off) return;
        // MorphSpec learns across requests (shared session corpus), so its drafts depend on request history. Sampled
        // (T > 0) requests consume their random stream according to the draft tree: they keep the per-request suffix
        // automaton so a seed stays reproducible. Greedy output is draft-independent.
        const bool greedy = !(a.req.sampling.temperature > 0.0f);
        if (morph_spec && greedy && a.state_idx < morph_drafters.size() && morph_drafters[a.state_idx] != nullptr) {
            a.morph = morph_drafters[a.state_idx].get();
            a.morph->reset();
            std::vector<int32_t> stops = mc.stop_ids;
            stops.insert(stops.end(), a.req.sampling.stop_token_ids.begin(), a.req.sampling.stop_token_ids.end());
            a.morph->set_stop_ids(stops);
            a.morph->ingest_prompt(std::span<const int32_t>(prompt_ids, P));
            a.morph_seq.assign(prompt_ids, prompt_ids + P);
        } else if (has_suffix_mode(spec_mode)) {
            a.sa = cache::create_suffix_automaton(cfg.spec.suffix_min_ngram, cfg.spec.suffix_confident_match,
                                                  std::min<uint32_t>(cfg.spec.suffix_max_k, kMaxDraftK),
                                                  cfg.spec.suffix_cooldown_steps, mc.stop_ids);
            a.sa->ingest(prompt_ids, P);
        }
    }

    void ingest_active_committed(Active& a, const int32_t* toks, uint32_t n, bool drop_last_from_corpus = false) {
        if (n == 0) return;
        if (a.morph != nullptr) {
            a.morph->ingest_committed(std::span<const int32_t>(toks, n));
            const uint32_t keep = (drop_last_from_corpus && n > 0u) ? (n - 1u) : n;
            if (keep > 0u) a.morph_seq.insert(a.morph_seq.end(), toks, toks + keep);
        } else if (a.sa != nullptr) {
            a.sa->ingest(toks, n);
        }
    }

    void publish_active_corpus(Active& a) {
        if (a.morph != nullptr && morph_corpus != nullptr && !a.morph_seq.empty()) {
            morph_corpus->publish_sequence(a.morph_seq);
            ctr.morph_corpus_pubs += 1;
        }
        a.morph_seq.clear();
    }

    void observe_morph_verify_greedy(const SpecJob& j,
                                     const std::array<int32_t, kMaxTreeRows>& target,
                                     uint64_t valid_row_mask) {
        Active& a = *j.a;
        if (a.morph == nullptr || j.k == 0 || j.plan.rows <= 1u) return;
        const MgTreePlan& plan = j.plan;
        const uint32_t R = plan.rows;
        const uint64_t learned_before = a.morph->stats().verify_rows_learned;
        if (R == 1u + plan.chain) {
            const uint32_t accepted_drafts = j.acc.m > 0u ? (j.acc.m - 1u) : 0u;
            a.morph->observe_verify_greedy(
                std::span<const int32_t>(plan.token.data() + 1, plan.chain),
                std::span<const int32_t>(target.data(), R),
                accepted_drafts,
                valid_row_mask);
        } else {
            std::array<armature::cache::DraftTreeNode, kMaxTreeRows> nodes{};
            const uint32_t n_nodes = R - 1u;
            for (uint32_t r = 1u; r < R; ++r) {
                nodes[r - 1u] = armature::cache::DraftTreeNode{
                    plan.token[r],
                    plan.parent[r] - 1,
                    plan.depth[r],
                };
            }
            std::array<uint32_t, kMaxDraftK + 1> acc_nodes{};
            const uint32_t n_acc = j.acc.m > 0u ? (j.acc.m - 1u) : 0u;
            for (uint32_t s = 0; s < n_acc; ++s) acc_nodes[s] = j.acc.path[s + 1u] - 1u;
            a.morph->observe_verify_tree_greedy(
                std::span<const armature::cache::DraftTreeNode>(nodes.data(), n_nodes),
                std::span<const int32_t>(target.data(), R),
                std::span<const uint32_t>(acc_nodes.data(), n_acc),
                valid_row_mask);
        }
        ctr.morph_verify_learned += (a.morph->stats().verify_rows_learned - learned_before);
    }

    // Draft for j.a with a tree budget of row_cap rows. j.k stays 0 when nothing can / may be drafted.
    Status spec_propose(SpecJob& j, const Oracle* oracle, uint32_t row_cap) {
        MG_TRY(spec_propose_head(j, oracle, row_cap));
        if (!j.need_df) return Status::Ok();
        SpecJob* one = &j;
        MG_TRY(spec_draft_df(&one, 1));
        spec_propose_tail(j, 0);
        return Status::Ok();
    }

    // Everything that needs no GPU work (oracle / MorphSpec / suffix drafts); sets j.need_df otherwise.
    Status spec_propose_head(SpecJob& j, const Oracle* oracle, uint32_t row_cap) {
        Active& a = *j.a;
        const SamplingParams& sp = a.req.sampling;
        const bool greedy = !(sp.temperature > 0.0f);
        j.pos0 = a.pos;
        j.k = 0;
        j.from_suffix = j.from_df = j.has_alt = j.need_df = false;
        j.alt.fill(-1);
        j.chain_probs.fill(0.0f);
        if (!greedy && !cfg.spec.sampled_spec) return Status::Ok();
        const uint32_t pos0 = a.pos;
        if (pos0 + 2u > max_len || row_cap < 2u) return Status::Ok();
        const uint32_t remaining = sp.max_tokens > a.gen ? sp.max_tokens - a.gen : 0u;
        if (remaining < 2u) return Status::Ok();
        uint32_t max_k = std::min<uint32_t>(kMaxDraftK, remaining - 1u);
        max_k = std::min<uint32_t>(max_k, max_len - pos0 - 1u);
        max_k = std::min<uint32_t>(max_k, row_cap - 1u);
        const uint32_t max_rows = std::min<uint32_t>({kMaxTreeRows, row_cap, max_len - pos0});
        const bool can_use_alt = greedy || sampled_tree;
        std::array<int32_t, kMaxDraftK>& chain = j.chain;
        std::array<int32_t, kMaxDraftK>& alt = j.alt;
        uint32_t& k = j.k;
        bool& from_suffix = j.from_suffix;
        bool& from_df = j.from_df;
        if (oracle != nullptr && oracle->ids != nullptr) {
            const std::vector<int32_t>& o = *oracle->ids;
            for (uint32_t d = 1; d <= max_k && oracle->gen + d - 1u < o.size(); ++d) {
                const int32_t truth = o[oracle->gen + d - 1u];
                const int32_t wrong = static_cast<int32_t>((uint32_t(truth) + 1u) % mc.vocab);
                chain[k] = d <= oracle->force_accept ? truth : wrong;
                if (oracle->tooth && d == oracle->force_accept + 1u) alt[k] = truth;
                ++k;
            }
            from_df = true;
            j.has_alt = can_use_alt;
        } else {
            if (has_suffix_mode(spec_mode)) {
                if (a.morph != nullptr) {
                    const uint32_t sfx_cap = std::min<uint32_t>(
                        max_k, cfg.spec.suffix_max_k > 0u ? cfg.spec.suffix_max_k : kMaxDraftK);
                    std::array<int32_t, kMaxDraftK> m_chain{};
                    std::array<int32_t, kMaxDraftK> m_alt{};
                    std::array<float, kMaxDraftK>   m_probs{};
                    m_alt.fill(-1);
                    double exp_acc = 0.0;
                    uint32_t mk = 0u;
                    if (dyn_budget) {
                        mk = a.morph->propose_chain_with_probs(
                            std::span<int32_t>(m_chain.data(), sfx_cap),
                            std::span<float>(m_probs.data(), sfx_cap),
                            &exp_acc);
                        for (uint32_t s = 0; s < mk; ++s) {
                            if (m_chain[s] < 0 || static_cast<uint32_t>(m_chain[s]) >= mc.vocab) {
                                mk = s;
                                break;
                            }
                        }
                    } else {
                        const uint32_t comb_rows = can_use_alt ? std::max<uint32_t>(max_rows, 2u) : (sfx_cap + 1u);
                        mk = a.morph->propose_flat_comb(
                            std::span<int32_t>(m_chain.data(), sfx_cap),
                            std::span<int32_t>(m_alt.data(), can_use_alt ? sfx_cap : 0u),
                            sfx_cap,
                            comb_rows,
                            &exp_acc);
                        for (uint32_t s = 0; s < mk; ++s) {
                            if (m_chain[s] < 0 || static_cast<uint32_t>(m_chain[s]) >= mc.vocab) {
                                mk = s;
                                break;
                            }
                            if (m_alt[s] < 0 || static_cast<uint32_t>(m_alt[s]) >= mc.vocab) m_alt[s] = -1;
                        }
                    }
                    const bool df_ready = has_dflash_mode(spec_mode) && df != nullptr && a.st->df_end() == pos0;
                    const uint32_t min_match = std::min<uint32_t>(
                        cfg.spec.suffix_min_ngram, a.morph->config().min_morph_spans);
                    const bool take_morph = (mk > 0u) && (
                        !df_ready ||
                        exp_acc >= 1.75 ||
                        (mk >= 2u && a.morph->last_match_len() >= min_match) ||
                        (mk >= 3u && exp_acc >= 1.25));
                    if (take_morph) {
                        k = mk;
                        if (dyn_budget && can_use_alt) {
                            a.morph->augment_neural_comb(
                                std::span<const int32_t>(m_chain.data(), k),
                                {},
                                std::span<int32_t>(m_alt.data(), k));
                            for (uint32_t s = 0; s < k; ++s) {
                                if (m_alt[s] < 0 || static_cast<uint32_t>(m_alt[s]) >= mc.vocab || m_alt[s] == m_chain[s]) {
                                    m_alt[s] = -1;
                                }
                            }
                        }
                        for (uint32_t s = 0; s < k; ++s) {
                            chain[s] = m_chain[s];
                            j.chain_probs[s] = dyn_budget ? std::clamp(m_probs[s], 0.0f, 1.0f) : 0.75f;
                            if (can_use_alt) alt[s] = m_alt[s];
                        }
                        from_suffix = true;
                        j.has_alt = can_use_alt;
                        ctr.morph_steps += 1;
                    }
                } else if (a.sa != nullptr) {
                    k = a.sa->propose(chain.data(), max_k);
                    for (uint32_t s = 0; s < k; ++s) j.chain_probs[s] = 0.70f;
                    from_suffix = k > 0;
                }
            }
            if (k == 0 && has_dflash_mode(spec_mode) && df != nullptr && a.st->df_end() == pos0) {
                j.need_df = true;
                j.max_k = max_k;
            }
        }
        return Status::Ok();
    }

    // One command buffer for all `n` slots: each slot's deferred rows, then the block that reads them; one wait.
    Status spec_draft_df(SpecJob* const* js, uint32_t n) {
        const auto td = Clock::now();
        MG_TRY(begin());
        Status ds = Status::Ok();
        for (uint32_t i = 0; i < n && ds.ok(); ++i) {
            Active& a = *js[i]->a;
            if (i > 0u) stream->stage_barrier(StageBarrier::DispatchToDispatch);  // shared drafter scratch
            ds = encode_pending(*a.st, i);
            if (ds.ok()) ds = df->encode_block(*stream, *a.st, a.next_tok, js[i]->pos0, false, i);
        }
        MG_TRY(end());
        MG_TRY(ds);
        if (n > 0u && df != nullptr) df_draft_ema.observe(df->k_rows(), ms_since(td) / double(n));
        ctr.df_draft_frames += 1;
        if (n > 1u) ctr.df_batched_blocks += n;
        if (profile) {
            prof_ms[static_cast<size_t>(Phase::Draft)] += ms_since(prof_t);
            prof_n[static_cast<size_t>(Phase::Draft)] += 1;
        }
        return Status::Ok();
    }

    // Turns the drafter outputs of `io_slot` into j's chain / #2 teeth.
    void spec_propose_tail(SpecJob& j, uint32_t io_slot) {
        Active& a = *j.a;
        const bool greedy = !(a.req.sampling.temperature > 0.0f);
        const bool can_use_alt = greedy || sampled_tree;
        std::array<int32_t, kMaxDraftK>& chain = j.chain;
        std::array<int32_t, kMaxDraftK>& alt = j.alt;
        uint32_t& k = j.k;
        const uint32_t kk = std::min<uint32_t>({df->k_rows(), j.max_k, std::max<uint32_t>(1u, a.adaptive_k)});
        const double emp_step = armature::cache::neural_step_prob_from_acceptance_rate(
            double(a.df_rate.value()), std::max<uint32_t>(1u, a.adaptive_k));
        std::array<float, kMaxDraftK> df_alt_probs{};
        for (uint32_t s = 0; s < kk; ++s) {
            const int32_t p = df->picks(io_slot)[s];
            if (p < 0 || static_cast<uint32_t>(p) >= mc.vocab) break;
            chain[k] = p;
            const float pp = std::clamp(df->pick_prob(s, io_slot), 0.0f, 1.0f);
            j.chain_probs[k] = (a.df_rate.samples >= 2u)
                                   ? std::clamp(0.5f * pp + 0.5f * static_cast<float>(emp_step), 0.0f, 1.0f)
                                   : pp;
            if (can_use_alt) {
                alt[k] = df->alt(s, io_slot);
                df_alt_probs[k] = df->alt_prob(s, io_slot);
            }
            ++k;
        }
        j.from_df = k > 0;
        j.has_alt = j.from_df && can_use_alt;
        ctr.dflash_steps += j.from_df ? 1u : 0u;
        if (j.from_df && can_use_alt && a.morph != nullptr) {
            std::array<int32_t, kMaxDraftK> aug_alt = alt;
            const uint32_t grafted = a.morph->augment_neural_comb(
                std::span<const int32_t>(chain.data(), k),
                std::span<const float>(df_alt_probs.data(), k),
                std::span<int32_t>(aug_alt.data(), k));
            if (grafted > 0u) {
                for (uint32_t s = 0; s < k; ++s) {
                    if (aug_alt[s] >= 0 && static_cast<uint32_t>(aug_alt[s]) < mc.vocab && aug_alt[s] != chain[s]) {
                        alt[s] = aug_alt[s];
                    }
                }
                ctr.morph_teeth_grafted += grafted;
            }
        }
    }

    // Build the tree of j (a single anchor row when j.k == 0) and reserve its KV rows.
    Status spec_plan(SpecJob& j, uint32_t row_cap) {
        Active& a = *j.a;
        const bool greedy = !(a.req.sampling.temperature > 0.0f);
        if (j.k == 0) {
            j.plan = MgTreePlan{};
            j.plan.rows = 1;
            j.plan.token[0] = a.next_tok;
            j.plan.parent[0] = -1;
            j.plan.mask[0] = 1u;
        } else {
            const uint32_t max_rows = std::min<uint32_t>({kMaxTreeRows, row_cap, max_len - j.pos0});
            const bool use_alt = (j.from_df || j.has_alt) && (greedy || sampled_tree);
            MG_TRY(mg_build_flat32(a.next_tok, j.chain.data(), j.k, use_alt ? j.alt.data() : nullptr,
                                   std::max(max_rows, j.k + 1u), &j.plan));
            // MorphSpec branches fill the rows the comb left free. Greedy only (Mode B consumes its random stream by
            // tree shape); no deeper than the chain, so a step never emits more than the chain allows.
            if (multi_graft && greedy && a.morph != nullptr && j.plan.rows < max_rows) {
                std::array<armature::cache::MorphGraft, 4> branches{};
                const std::array<int32_t, 1> first{j.chain[0]};
                const uint32_t nb = a.morph->propose_multi_grafts(branches, std::min<uint32_t>(j.k, 8u), first);
                ctr.graft_rows += mg_append_grafts(&j.plan,
                                                   std::span<const armature::cache::MorphGraft>(branches.data(), nb),
                                                   max_rows, j.k, mc.vocab);
            }
        }
        a.kv->seq_len = j.pos0;
        MG_TRY(mgr->ensure_capacity(*a.kv, j.pos0 + j.plan.rows));
        fill_tree(j.pos0, j.plan.rows, j.plan.token.data(), j.plan.depth.data(), j.plan.mask.data(), j.row0);
        return Status::Ok();
    }

    // Greedy argmax of every tree row of j from the last head.
    void spec_targets(const SpecJob& j, std::array<int32_t, kMaxTreeRows>& target) {
        const SamplingParams& sp = j.a->req.sampling;
        for (uint32_t r = 0; r < j.plan.rows; ++r) {
            target[r] = sp.logit_bias.empty() ? static_cast<const int32_t*>(sc.am_ids.host_ptr)[j.row0 + r]
                                              : mg_argmax_biased(logits_row(j.row0 + r), mc.vocab, sp.logit_bias);
        }
    }

    // Mode B (T > 0): multi-branch `#1+#2` comb tree via `armature::cache::spec_verify_tree_sampled` (default), or
    // chain-only rollback when `DYNAMO_NO_MG_W7_SAMPLED_TREE=1`.
    Status spec_accept_sampled(SpecJob& j) {
        Active& a = *j.a;
        const SamplingParams& sp = a.req.sampling;
        if (sampled_tree) {
            const uint32_t R = j.plan.rows;
            std::array<armature::cache::SparseDist, kMaxTreeRows> row_dists{};
            std::array<double, kMaxTreeRows> draws{};
            for (uint32_t r = 0; r < R; ++r) {
                sampler.build(logits_row(j.row0 + r), mc.vocab, sp);
                row_dists[r] = sampler.to_sparse_dist();
                draws[r] = mg_philox_uniform(a.seed, 0x4D47u, a.rng++);
            }
            return mg_accept_sampled_tree(j.plan, std::span<const armature::cache::SparseDist>(row_dists.data(), R),
                                          std::span<const double>(draws.data(), R), &j.acc);
        }
        MgAcceptResult& acc = j.acc;
        const uint32_t k = j.k;
        const std::array<int32_t, kMaxDraftK>& chain = j.chain;
        // Rollback path: chain only — accept d_t with probability p_t(d_t); on rejection resample p_t without d_t.
        uint32_t m = 1;
        bool rejected = false;
        acc.path[0] = 0;
        for (uint32_t d = 1; d <= k; ++d) {
            sampler.build(logits_row(j.row0 + d - 1u), mc.vocab, sp);
            const int32_t x = chain[d - 1u];
            const double u = mg_philox_uniform(a.seed, 0x4D47u, a.rng++);
            if (u < sampler.prob_of(x)) {
                acc.emit[m - 1u] = x;
                acc.path[m] = d;
                ++m;
                continue;
            }
            acc.emit[m - 1u] = sampler.sample_excluding(x, mg_philox_uniform(a.seed, 0x4D47u, a.rng++));
            rejected = true;
            break;
        }
        if (!rejected) {
            sampler.build(logits_row(j.row0 + k), mc.vocab, sp);
            acc.emit[m - 1u] = sampler.sample(mg_philox_uniform(a.seed, 0x4D47u, a.rng++));
        }
        acc.m = m;
        return Status::Ok();
    }

    // Commit j.acc: tooth KV fix-up, drafter ingest, position, adaptive draft length. Own command buffer: the fix-up
    // and the ingest both write shared host buffers at encode time. Counts a spec step only when j.k > 0.
    Status spec_commit(SpecJob& j, bool oracle_driven, const Clock::time_point& tv, SpecOut* so) {
        Active& a = *j.a;
        const MgAcceptResult& acc = j.acc;
        const uint32_t pos0 = j.pos0, k = j.k;
        const bool from_suffix = j.from_suffix, from_df = j.from_df;
        // ---- commit: tooth KV fix-up + drafter ingest ----------------------------------------------------------------
        const uint32_t m = acc.m;
        bool committed = false;
        if (two_cmdbuf) {
            // Ascending order is safe: path[] increases strictly with path[i] >= i, so no later source is overwritten.
            bool fixed = true;
            for (uint32_t i = 1; i < m && fixed; ++i) {
                if (acc.path[i] != i) MG_TRY(host_tooth_fixup(a, pos0, acc.path[i], i, &fixed));
            }
            if (fixed) {
                if (df != nullptr) MG_TRY(defer_taps(*a.st, pos0, m, j.row0, acc.path.data()));
                committed = true;
            }
        }
        if (!committed && (acc.tooth || df != nullptr)) {
            if (df != nullptr) MG_TRY(flush_pending(*a.st));
            MG_TRY(begin());
            Status cs = Status::Ok();
            for (uint32_t i = 1; i < m && cs.ok(); ++i) {
                if (acc.path[i] != i) cs = encode_tooth_fixup(a, pos0, acc.path[i], i, j.row0);
            }
            if (cs.ok() && df != nullptr) {
                const MgIngestGroup ig{a.st, j.row0, m, pos0};
                cs = df->encode_ingest(*stream, sc.taps.view(), M, &ig, 1, false);
                ctr.ingest_rows += m;
            }
            MG_TRY(end());
            MG_TRY(cs);
        }
        a.pos = pos0 + m;
        a.kv->seq_len = a.pos;
        if (profile) {
            prof_ms[static_cast<size_t>(Phase::Verify)] += ms_since(tv);
            prof_n[static_cast<size_t>(Phase::Verify)] += 1;
        }
        // adaptive draft length (DFlash-2): full accept -> +2, fewer than half -> shrink
        const uint32_t accepted = m - 1u;
        if (from_df && !oracle_driven) {
            a.df_rate.observe(k, accepted);
            if (accepted >= k) {
                a.adaptive_k = std::min<uint32_t>(kMaxDraftK, k + 2u);
            } else if (2u * accepted < k) {
                a.adaptive_k = std::max<uint32_t>(1u, std::min(k - 1u, std::max(accepted + 2u, k / 2u)));
            }
        }
        if (a.morph != nullptr) {
            a.morph->record_outcome(from_suffix ? k : 0u, from_suffix ? accepted : 0u);
        } else if (from_suffix && a.sa != nullptr) {
            a.sa->record_outcome(k, accepted);
        }
        so->m = m;
        so->proposed = k;
        so->from_suffix = from_suffix;
        so->tooth = acc.tooth;
        so->rows = j.plan.rows;
        for (uint32_t i = 0; i < m; ++i) so->emit[i] = acc.emit[i];
        ctr.spec_steps += k > 0 ? 1u : 0u;
        ctr.spec_drafted += k;
        ctr.spec_accepted += accepted;
        ctr.tooth_accepts += acc.tooth ? 1u : 0u;
        ctr.graft_accepts +=
            (j.plan.graft_begin != 0u && acc.path[m - 1u] >= j.plan.graft_begin) ? 1u : 0u;
        return Status::Ok();
    }

    // One B = 1 speculative step. did = false when no draft was available (caller decodes instead).
    Status spec_core(Active& a, const Oracle* oracle, bool* did, SpecOut* so) {
        *did = false;
        *so = SpecOut{};
        SpecJob j;
        j.a = &a;
        MG_TRY(spec_propose(j, oracle, kMaxTreeRows));
        if (j.k == 0) return Status::Ok();
        if (j.from_suffix) ctr.suffix_steps += 1;
        MG_TRY(spec_plan(j, kMaxTreeRows));
        const SamplingParams& sp = a.req.sampling;
        const bool greedy = !(sp.temperature > 0.0f);
        const MgTreePlan& plan = j.plan;
        const uint32_t R = plan.rows;
        // ---- verify frame -----------------------------------------------------------------------------------------
        Frame F;
        F.rows = R;
        F.ng = 1;
        F.g[0] = Group{a.kv, a.st, 0, R, j.pos0, true};
        F.nax_gemm = fast_verify.load() && !strict && R >= kFastVerifyMinR;
        F.taps = df != nullptr;
        F.head_rows = R;
        // Lossless subtree pruning needs the pure greedy argmax: no sampling, no logit_bias.
        std::array<int32_t, kMaxSeeds> seed_ids{};
        const bool prune = greedy && sp.logit_bias.empty() && early_reject.load() && R >= 2u &&
                           w->lm_head.w.host_ptr != nullptr && w->lm_head.s.host_ptr != nullptr;
        if (prune) {
            F.head_rows = 0;
            F.seeds = gather_seeds(a, plan, seed_ids);
        }
        MG_TRY(run_frame(F));
        (F.nax_gemm ? ctr.fast_verify_frames : ctr.strict_verify_frames) += 1;
        // ---- accept -------------------------------------------------------------------------------------------------
        const auto tv = Clock::now();
        if (greedy) {
            std::array<int32_t, kMaxTreeRows> target{};
            uint64_t valid_mask = (R >= 64u) ? ~0ULL : ((1ULL << R) - 1ULL);
            if (prune) {
                MG_TRY(head_survivors(plan, seed_ids.data(), F.seeds, F.nax_gemm, target, &valid_mask));
            } else {
                spec_targets(j, target);
            }
            j.acc = mg_accept_greedy(plan, target.data());
            observe_morph_verify_greedy(j, target, valid_mask);
        } else {
            MG_TRY(spec_accept_sampled(j));
        }
        MG_TRY(spec_commit(j, oracle != nullptr, tv, so));
        *did = true;
        return Status::Ok();
    }

    // Batched speculative step over 2 <= B <= kMaxSpecBatch slots: drafts run one sequence at a time (shared drafter
    // scratch), one multi-group verify frame of at most kMaxStepRows rows, commits one sequence at a time. A slot
    // without a draft joins as a single-row group (= its decode step). did = false when no slot drafted anything:
    // nothing was changed and the caller decodes instead. out[b].proposed == 0 marks a plain decode row.
    Status spec_batch(Active* const* acts, uint32_t B, bool* did, SpecOut* out, const Oracle* oracles = nullptr) {
        *did = false;
        const uint32_t uniform_cap = kMaxStepRows / B;
        const bool use_dyn = dyn_budget && oracles == nullptr;
        const uint32_t propose_cap = use_dyn ? kMaxTreeRows : uniform_cap;
        std::array<SpecJob, kMaxSpecBatch> jobs{};
        std::array<SpecJob*, kMaxSpecBatch> pend{};
        uint32_t n_pend = 0;
        bool any = false;
        for (uint32_t b = 0; b < B; ++b) {
            if (acts[b]->pos >= max_len) return Status::Ok();  // decode_core reports the overflow
            jobs[b].a = acts[b];
            const Oracle* oc = oracles != nullptr ? &oracles[b] : nullptr;
            if (batch_draft) {
                MG_TRY(spec_propose_head(jobs[b], oc, propose_cap));
                if (jobs[b].need_df) pend[n_pend++] = &jobs[b];
            } else {
                MG_TRY(spec_propose(jobs[b], oc, propose_cap));
            }
        }
        if (n_pend > 0u) {
            MG_TRY(spec_draft_df(pend.data(), n_pend));
            for (uint32_t i = 0; i < n_pend; ++i) spec_propose_tail(*pend[i], i);
        }
        for (uint32_t b = 0; b < B; ++b) any = any || jobs[b].k > 0;
        if (!any) return Status::Ok();
        std::array<uint32_t, kMaxSpecBatch> row_caps{};
        row_caps.fill(uniform_cap);
        if (use_dyn) {
            std::array<armature::cache::DraftSlotInput, kMaxSpecBatch> pin{};
            for (uint32_t b = 0; b < B; ++b) {
                pin[b].p_chain = std::span<const float>(jobs[b].chain_probs.data(), jobs[b].k);
            }
            const MgSpecBatchBudget bud = mg_allocate_spec_batch_budgets(
                std::span<const armature::cache::DraftSlotInput>(pin.data(), B),
                bs_verify_curve, df_draft_ema, &bs_planner_scratch, &bs_plan, kMaxStepRows,
                /*price_neural_draft=*/false);
            any = false;
            bool skewed = false;
            for (uint32_t b = 0; b < B; ++b) {
                jobs[b].k = std::min(jobs[b].k, bud.depths[b]);
                row_caps[b] = bud.row_caps[b];
                any = any || jobs[b].k > 0;
                skewed = skewed || row_caps[b] > uniform_cap;
            }
            if (!any) return Status::Ok();
            ctr.dyn_budget_steps += 1;
            if (skewed) ctr.dyn_budget_skewed += 1;
        }
        Frame F;
        F.ng = B;
        for (uint32_t b = 0; b < B; ++b) {
            SpecJob& j = jobs[b];
            j.row0 = F.rows;
            MG_TRY(spec_plan(j, row_caps[b]));
            F.g[b] = Group{j.a->kv, j.a->st, j.row0, j.plan.rows, j.pos0, j.plan.rows > 1u};
            F.rows += j.plan.rows;
        }
        F.nax_gemm = fast_verify.load() && !strict && F.rows >= kFastVerifyMinR;
        F.taps = df != nullptr;
        F.head_rows = F.rows;
        const auto t_vf = Clock::now();
        MG_TRY(run_frame(F));
        bs_verify_curve.observe(B, F.rows, ms_since(t_vf));
        (F.nax_gemm ? ctr.fast_verify_frames : ctr.strict_verify_frames) += 1;
        ctr.spec_batch_frames += 1;
        // Accept every sequence before any commit (all read the same head).
        const auto tv = Clock::now();
        for (uint32_t b = 0; b < B; ++b) {
            SpecJob& j = jobs[b];
            Active& a = *j.a;
            if (j.k == 0) {
                j.acc = MgAcceptResult{};
                j.acc.m = 1;
                j.acc.emit[0] = pick(a.req.sampling, j.row0, a.seed, &a.rng);
            } else if (!(a.req.sampling.temperature > 0.0f)) {
                std::array<int32_t, kMaxTreeRows> target{};
                spec_targets(j, target);
                j.acc = mg_accept_greedy(j.plan, target.data());
                const uint64_t valid_mask = (j.plan.rows >= 64u) ? ~0ULL : ((1ULL << j.plan.rows) - 1ULL);
                observe_morph_verify_greedy(j, target, valid_mask);
            } else {
                MG_TRY(spec_accept_sampled(j));
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            if (jobs[b].from_suffix && jobs[b].k > 0) ctr.suffix_steps += 1;
            MG_TRY(spec_commit(jobs[b], oracles != nullptr, tv, &out[b]));
        }
        *did = true;
        return Status::Ok();
    }

    // =================================================================================================================
    // serving
    // =================================================================================================================
    bool is_stop(int32_t tok, const SamplingParams& sp, uint32_t gen_after) const {
        if (sp.ignore_eos || gen_after <= sp.min_tokens) return false;
        for (int32_t s : mc.stop_ids) {
            if (tok == s) return true;
        }
        for (int32_t s : sp.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    }

    void set_status(uint32_t idx, bool busy, uint32_t prompt, uint32_t cached, uint32_t decoded) {
        std::lock_guard<std::mutex> lk(state_mu);
        if (idx >= status.size()) return;
        status[idx].is_processing = busy;
        status[idx].prompt_tokens = prompt;
        status[idx].cached_tokens = cached;
        status[idx].decoded_tokens = decoded;
    }

    void finish(Active& a, FinishReason fr, std::string msg = {}) {
        if (a.done) return;
        a.m.completion_tokens = a.gen;
        a.m.decode_ms = a.gen > 0 ? ms_since(a.t_dec) : 0.0;
        if (a.kv != nullptr) {
            mgr->release_slot(a.seq_id);
            a.kv = nullptr;
            set_status(a.state_idx, false, 0, 0, 0);
        }
        if (fr == FinishReason::Stop || fr == FinishReason::Length) {
            publish_active_corpus(a);
        } else {
            a.morph_seq.clear();
        }
        a.done = true;
        TokenStreamEvent ev;
        ev.token_ids = a.out;
        a.out.clear();
        ev.finish_reason = fr;
        ev.metrics = a.m;
        ev.error_message = std::move(msg);
        if (a.cb) a.cb(ev);
    }

    // Append generated tokens (stop truncation); flushes one stream event. Returns true when the request finished.
    bool emit(Active& a, const int32_t* toks, uint32_t n) {
        FinishReason fr = FinishReason::None;
        uint32_t used = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t t = toks[i];
            a.out.push_back(t);
            a.gen += 1;
            used += 1;
            a.remember(t);
            if (is_stop(t, a.req.sampling, a.gen)) {
                fr = FinishReason::Stop;
                break;
            }
            if (a.gen >= a.req.sampling.max_tokens) {
                fr = FinishReason::Length;
                break;
            }
        }
        ingest_active_committed(a, toks, used, fr == FinishReason::Stop);
        if (fr == FinishReason::None && a.pos >= max_len) fr = FinishReason::Length;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.generation_tokens_total += used;
        }
        set_status(a.state_idx, true, a.P, a.start, a.gen);
        if (fr != FinishReason::None) {
            finish(a, fr);
            return true;
        }
        a.next_tok = toks[used - 1u];
        TokenStreamEvent ev;
        ev.token_ids = a.out;
        a.out.clear();
        if (a.cb) a.cb(ev);
        return false;
    }

    void admit() {
        for (;;) {
            Pending p;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                if (waiting.empty() || active.size() >= cfg.max_num_seqs) return;
                p = std::move(waiting.front());
                waiting.pop_front();
            }
            auto a = std::make_unique<Active>();
            a->req = std::move(p.req);
            a->cb = std::move(p.cb);
            a->req_id = a->req.request_id;
            a->seq_id = next_seq.fetch_add(1);
            a->t_admit = Clock::now();
            a->P = static_cast<uint32_t>(a->req.prompt_tokens.size());
            a->m.prompt_tokens = a->P;
            a->out.reserve(kMaxDraftK + 1u);
            const uint64_t seed_id = (a->req_id != 0u) ? a->req_id : static_cast<uint64_t>(a->seq_id);
            a->seed = dynamo::cache::resolve_engine_request_seed(a->req.sampling, seed_id);
            bool bad_tok = false;
            for (int32_t t : a->req.prompt_tokens) bad_tok |= t < 0 || static_cast<uint32_t>(t) >= mc.vocab;
            if (a->P == 0 || bad_tok || a->P >= max_len) {
                finish(*a, FinishReason::Error, a->P == 0 ? "empty prompt" : (bad_tok ? "token id outside the vocabulary"
                                                          : "prompt exceeds max_model_len"));
                continue;
            }
            if (a->req.sampling.max_tokens == 0) {
                finish(*a, FinishReason::Length);
                continue;
            }
            Status st = acquire(a->seq_id, &a->kv, &a->st, &a->state_idx);
            if (!st.ok()) {
                std::lock_guard<std::mutex> lk(q_mu);
                waiting.push_front(Pending{std::move(a->req), std::move(a->cb)});
                return;
            }
            st = lookup(a->seq_id, &a->kv, &a->st, &a->state_idx, a->req.prompt_tokens.data(), a->P, &a->start);
            if (!st.ok()) {
                finish(*a, FinishReason::Error, st.message);
                continue;
            }
            a->pos = a->start;
            a->m.cached_tokens = a->start;
            const uint32_t cap = (a->P / G) * G;
            a->cap_at = (prefix_enabled() && cap > a->start) ? cap : 0u;
            init_active_drafter(*a, a->req.prompt_tokens.data(), a->P);
            {
                std::lock_guard<std::mutex> lk(state_mu);
                metrics.prompt_tokens_total += a->P;
            }
            set_status(a->state_idx, true, a->P, a->start, 0);
            active.push_back(std::move(a));
            n_active = active.size();
        }
    }

    bool cancelled(const Active& a) const {
        return a.req.cancel_flag != nullptr && a.req.cancel_flag->load();
    }

    void account_spec(Active& a, const SpecOut& so) {
        a.m.spec_steps += 1;
        a.m.spec_proposed += so.proposed;
        a.m.spec_accepted += so.m - 1u;
        std::lock_guard<std::mutex> lk(state_mu);
        metrics.spec_drafts_total += 1;
        metrics.spec_draft_tokens_total += so.proposed;
        metrics.spec_accepted_total += so.m - 1u;
        if (so.from_suffix) {
            metrics.suffix_draft_tokens_tot += so.proposed;
            metrics.suffix_accepted_tot += so.m - 1u;
        } else {
            metrics.dflash2_draft_tokens_tot += so.proposed;
            metrics.dflash2_accepted_tot += so.m - 1u;
        }
    }

    // True while every decoding request only has its first token and a prompt admitted before the earliest of those
    // first tokens is still prefilling: decode then starts as one batch. Later arrivals never qualify (no starvation).
    bool hold_decode_for_burst() const {
        bool have = false;
        Clock::time_point first{};
        for (const auto& a : active) {
            if (a->done || !a->decoding) continue;
            if (a->gen > 1u) return false;
            if (!have || a->t_dec < first) first = a->t_dec;
            have = true;
        }
        if (!have) return false;
        uint64_t min_waiting = UINT64_MAX;
        for (const auto& a : active) {
            if (!a->done && a->decoding) min_waiting = std::min<uint64_t>(min_waiting, a->P - a->start);
        }
        uint64_t total = 0, largest = 0;
        bool     pending_earlier = false;
        for (const auto& a : active) {
            if (a->done || a->decoding || a->t_admit > first) continue;
            pending_earlier = true;
            total += a->P - a->pos;
            largest = std::max<uint64_t>(largest, a->P - a->start);
        }
        return pending_earlier && dynamo::cache::burst_hold_allowed(total, largest, min_waiting, C);
    }

    void step() {
        for (auto& a : active) {
            if (!a->done && cancelled(*a)) finish(*a, FinishReason::Cancelled);
        }
        const auto t0 = Clock::now();
        // ---- prompt cells: oldest prefilling request first; further requests while the tick's C-row budget lasts ----
        uint32_t prefilled = 0;
        for (auto& ap : active) {
            Active& a = *ap;
            if (a.done || a.decoding) continue;
            const uint32_t rows = cell_end(a.pos, a.P) - a.pos;
            if (prefilled > 0 && prefilled + rows > C) break;
            prefilled += rows;
            bool completed = false;
            int32_t first = 0;
            const Status st = prompt_cell(a, &completed, &first);
            if (!st.ok()) {
                finish(a, FinishReason::Error, st.message);
            } else if (completed) {
                a.decoding = true;
                a.m.prompt_ms = ms_since(a.t_admit);
                a.t_dec = Clock::now();
                emit(a, &first, 1);
            }
            if (!prefill_drain) break;
        }
        // ---- decode / spec -------------------------------------------------------------------------------------------
        std::array<Active*, kMaxBatch> dec{};
        uint32_t nd = 0;
        for (auto& ap : active) {
            if (!ap->done && ap->decoding && nd < kMaxBatch) dec[nd++] = ap.get();
        }
        if (burst_drain && nd > 0 && hold_decode_for_burst()) {
            nd = 0;
            ctr.burst_drain_ticks += 1;
        }
        const bool spec_on = spec_mode != SpecMode::Off && spec_runtime.load();
        if (nd == 1 && spec_on) {
            Active& a = *dec[0];
            bool did = false;
            SpecOut so;
            const Status st = spec_core(a, nullptr, &did, &so);
            if (!st.ok()) {
                finish(a, FinishReason::Error, st.message);
                nd = 0;
            } else if (did) {
                account_spec(a, so);
                emit(a, so.emit.data(), so.m);
                nd = 0;
            }
        } else if (nd >= 2 && nd <= kMaxSpecBatch && spec_on && batch_spec && spec_gate.allow(nd)) {
            const auto ts = Clock::now();
            bool did = false;
            std::array<SpecOut, kMaxSpecBatch> so{};
            const Status st = spec_batch(dec.data(), nd, &did, so.data());
            if (!st.ok()) {
                for (uint32_t b = 0; b < nd; ++b) finish(*dec[b], FinishReason::Error, st.message);
                nd = 0;
            } else if (did) {
                uint32_t emitted = 0;
                for (uint32_t b = 0; b < nd; ++b) emitted += so[b].m;
                ctr.spec_batch_backoffs += spec_gate.record_spec(nd, ms_since(ts), emitted) ? 1u : 0u;
                for (uint32_t b = 0; b < nd; ++b) {
                    if (so[b].proposed > 0) account_spec(*dec[b], so[b]);
                    emit(*dec[b], so[b].emit.data(), so[b].m);
                }
                nd = 0;
            }
        }
        if (nd > 0) {
            std::array<int32_t, kMaxBatch> toks{};
            const auto td = Clock::now();
            const Status st = decode_core(dec.data(), nd, toks.data());
            if (st.ok() && nd >= 2) {
                const double dec_ms = ms_since(td);
                spec_gate.record_decode(nd, dec_ms, nd);
                if (nd <= kMaxSpecBatch) bs_verify_curve.observe(nd, nd, dec_ms);
            }
            for (uint32_t b = 0; b < nd; ++b) {
                if (!st.ok()) {
                    finish(*dec[b], FinishReason::Error, st.message);
                } else {
                    if (dec[b]->morph != nullptr) dec[b]->morph->record_outcome(0u, 0u);
                    emit(*dec[b], &toks[b], 1);
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.gpu_step_seconds_sum += ms_since(t0) / 1000.0;
            metrics.gpu_step_count += 1;
            metrics.kv_pages_used = mgr->pages_used();
        }
        active.erase(std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<Active>& a) { return a->done; }),
                     active.end());
        n_active = active.size();
    }

    void worker_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&] { return !running.load() || !waiting.empty() || !active.empty(); });
                if (!running.load()) break;
            }
            std::lock_guard<std::mutex> ex(exec_mu);
            admit();
            if (!active.empty()) step();
        }
        std::lock_guard<std::mutex> ex(exec_mu);
        for (auto& a : active) finish(*a, FinishReason::Cancelled, "engine stopped");
        active.clear();
        std::deque<Pending> rest;
        {
            std::lock_guard<std::mutex> lk(q_mu);
            rest.swap(waiting);
        }
        for (Pending& p : rest) {
            TokenStreamEvent ev;
            ev.finish_reason = FinishReason::Cancelled;
            ev.error_message = "engine stopped";
            if (p.cb) p.cb(ev);
        }
        n_active = 0;
    }

    std::string profile_report() const {
        std::string s = "muse_glimmer profile (DYNAMO_MG_PROFILE=1):\n";
        double total = 0.0;
        for (double v : prof_ms) total += v;
        char line[160];
        for (uint32_t i = 0; i < static_cast<uint32_t>(Phase::Count); ++i) {
            std::snprintf(line, sizeof(line), "  %-14s %10.3f ms  %8llu marks  %5.1f%%\n", kPhaseNames[i], prof_ms[i],
                          static_cast<unsigned long long>(prof_n[i]), total > 0.0 ? 100.0 * prof_ms[i] / total : 0.0);
            s += line;
        }
        std::snprintf(line, sizeof(line), "  %-14s %10.3f ms\n", "total", total);
        s += line;
        return s;
    }

    Status check_vocab(std::span<const int32_t> ids, const char* ctx) const {
        return mg_check_vocab(ids, mc.vocab, ctx);
    }
};

// =====================================================================================================================
// Engine facade
// =====================================================================================================================
MuseGlimmerEngine::MuseGlimmerEngine() : impl_(std::make_unique<Impl>()) {}

MuseGlimmerEngine::~MuseGlimmerEngine() {
    stop();
    if (impl_ && impl_->profile) std::fputs(impl_->profile_report().c_str(), stderr);
    if (impl_ && impl_->mgr) cache::flush_kv_cache_async_writes(*impl_->mgr);
}

Status MuseGlimmerEngine::create(const EngineConfig& cfg, const BundleInfo& info,
                                 std::unique_ptr<MuseGlimmerEngine>* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "create: null out");
    out->reset();
    if (info.family != ModelFamily::MuseGlimmer || info.format_version != kDynamoFormatVersionV2 ||
        info.container != BundleContainer::Dynamo) {
        return err(ErrorCode::Unsupported, "engine requires a Muse-Glimmer .dynamo v2 bundle");
    }
    std::unique_ptr<MuseGlimmerEngine> e(new MuseGlimmerEngine());
    MG_TRY(e->impl_->create(cfg, info));
    *out = std::move(e);
    return Status::Ok();
}

Status MuseGlimmerEngine::start() {
    Impl& I = *impl_;
    if (I.running.exchange(true)) return Status::Ok();
    I.worker = std::thread([&I] { I.worker_loop(); });
    return Status::Ok();
}

void MuseGlimmerEngine::stop() {
    if (!impl_) return;
    Impl& I = *impl_;
    if (!I.running.exchange(false)) return;
    I.q_cv.notify_all();
    if (I.worker.joinable()) I.worker.join();
}

bool MuseGlimmerEngine::is_ready() const noexcept {
    return impl_ && impl_->running.load();
}

Status MuseGlimmerEngine::submit(GenerationRequest req, TokenCallback on_event) {
    Impl& I = *impl_;
    if (!I.running.load()) return err(ErrorCode::InvalidArgument, "submit: engine not started");
    if (const Status js = dynamo::cache::reject_unsupported_json_schema(req); !js.ok()) return js;
    req.sampling.temperature = dynamo::cache::sanitize_temperature(req.sampling.temperature);
    if (req.request_id == 0u) req.request_id = I.next_req_id.fetch_add(1u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(I.q_mu);
        I.waiting.push_back(Impl::Pending{std::move(req), std::move(on_event)});
    }
    I.q_cv.notify_one();
    return Status::Ok();
}

void mg_append_prompt_logprobs(const float* l,
                               uint32_t V,
                               uint32_t top_k,
                               int32_t act,
                               std::vector<int32_t>* order_scratch,
                               std::vector<LogprobEntry>* out) {
    if (l == nullptr || out == nullptr || V == 0u) return;
    auto sane = [](float v) noexcept -> float {
        return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
    };

    double mx = -std::numeric_limits<double>::infinity();
    uint32_t n_pos_inf = 0u;
    for (uint32_t v = 0; v < V; ++v) {
        const double sv = static_cast<double>(sane(l[v]));
        if (sv > mx) mx = sv;
        if (std::isinf(sv) && sv > 0.0) ++n_pos_inf;
    }

    double lse = 0.0;
    const bool mx_pos_inf = std::isinf(mx) && mx > 0.0;
    const bool mx_neg_inf = std::isinf(mx) && mx < 0.0;
    if (!mx_pos_inf && !mx_neg_inf) {
        double z = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            const double sv = static_cast<double>(sane(l[v]));
            z += std::exp(sv - mx);
        }
        lse = mx + std::log(z);
    }

    auto token_logprob = [&](int32_t tok) noexcept -> float {
        const float sv = sane(l[tok]);
        if (mx_neg_inf) {
            return -std::numeric_limits<float>::infinity();
        }
        if (mx_pos_inf) {
            if (std::isinf(sv) && sv > 0.0f) {
                return static_cast<float>(-std::log(static_cast<double>(n_pos_inf)));
            }
            return -std::numeric_limits<float>::infinity();
        }
        if (std::isinf(sv) && sv < 0.0f) {
            return -std::numeric_limits<float>::infinity();
        }
        return static_cast<float>(static_cast<double>(sv) - lse);
    };

    const uint32_t K = std::min(top_k, V);
    if (K > 0u) {
        std::vector<int32_t> local_order;
        std::vector<int32_t>& order = (order_scratch != nullptr) ? *order_scratch : local_order;
        order.resize(V);
        for (uint32_t v = 0; v < V; ++v) order[v] = static_cast<int32_t>(v);
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [l, &sane](int32_t a, int32_t b) {
            const float va = sane(l[a]);
            const float vb = sane(l[b]);
            return va > vb || (va == vb && a < b);
        });
        for (uint32_t r = 0; r < K; ++r) {
            out->push_back(LogprobEntry{order[r], token_logprob(order[r]), static_cast<int32_t>(r + 1u)});
        }
    }

    if (act >= 0 && static_cast<uint32_t>(act) < V) {
        bool in_top = false;
        for (const LogprobEntry& x : *out) in_top |= (x.token_id == act);
        if (!in_top) {
            const float vact = sane(l[act]);
            int32_t rank = 1;
            for (uint32_t v = 0; v < V; ++v) {
                const float vv = sane(l[v]);
                rank += (vv > vact || (vv == vact && static_cast<int32_t>(v) < act)) ? 1 : 0;
            }
            out->push_back(LogprobEntry{act, token_logprob(act), rank});
        }
    }
}

Status MuseGlimmerEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt, uint32_t top_k,
                                               PromptLogprobsResult* out) {
    Impl& I = *impl_;
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: null out");
    const uint32_t P = static_cast<uint32_t>(prompt.size());
    if (P == 0 || P >= I.max_len) return err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: empty / oversized prompt");
    MG_TRY(I.check_vocab(prompt, "eval_prompt_logprobs"));
    const auto t0 = Clock::now();
    std::lock_guard<std::mutex> ex(I.exec_mu);
    const uint32_t seq = I.next_seq.fetch_add(1);
    SequenceKVState* kv = nullptr;
    MgSlotState* st = nullptr;
    uint32_t idx = 0;
    MG_TRY(I.acquire(seq, &kv, &st, &idx));
    out->prompt_token_ids = prompt;
    out->rows.assign(P, {});
    const uint32_t V = I.mc.vocab;
    std::vector<int32_t> order(V);
    // log_softmax (T = 1) of the softcapped logits of row j - 1 -> entries of prompt row j.
    auto on_rows = [&](uint32_t row0, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t j = row0 + i + 1u;
            if (j >= P) continue;
            mg_append_prompt_logprobs(I.logits_row(i), V, top_k, prompt[j], &order, &out->rows[j]);
        }
    };
    Status s = Status::Ok();
    for (uint32_t p = 0; p < P && s.ok();) {
        const uint32_t e = I.cell_end(p, P);
        s = I.prompt_rows(kv, st, prompt.data(), p, e, P, false, true, nullptr, on_rows);
        p = e;
    }
    I.mgr->release_slot(seq);
    out->eval_ms = ms_since(t0);
    return s;
}

Status MuseGlimmerEngine::set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) {
    (void)head_screen_enabled;  // no S = 256 head screen (acceptance regression in stator): flat32 only
    (void)cut_override;
    impl_->spec_runtime = spec_enabled;
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    impl_->metrics.spec_enabled = spec_enabled && impl_->spec_mode != SpecMode::Off;
    return Status::Ok();
}

armature::RuntimeAbFlags MuseGlimmerEngine::runtime_ab_flags() const {
    // No head screen and no draft cut in this backend (set_runtime_ab_flags ignores both).
    return {impl_->spec_runtime.load(), /*head_screen_enabled=*/false, /*cut_override=*/-1.0f};
}

armature::cache::MorphSessionCorpus* MuseGlimmerEngine::morph_corpus() noexcept { return impl_->morph_corpus.get(); }

PrometheusSnapshot MuseGlimmerEngine::metrics_snapshot() const {
    const Impl& I = *impl_;
    std::lock_guard<std::mutex> lk(I.state_mu);
    PrometheusSnapshot s = I.metrics;
    s.requests_running = I.n_active.load();
    {
        std::lock_guard<std::mutex> q(I.q_mu);
        s.requests_waiting = I.waiting.size();
    }
    s.kv_pages_total = I.pages_total;
    return s;
}

std::vector<SlotStatus> MuseGlimmerEngine::slots_status() const {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    return impl_->status;
}

ServerInfo MuseGlimmerEngine::server_info() const {
    const Impl& I = *impl_;
    ServerInfo s;
    s.model_id = I.cfg.served_model_name.empty() ? "muse-glimmer-1.5-30b" : I.cfg.served_model_name;
    s.model_root = I.info.path;
    s.system_fingerprint = "fp_" + format::hex_encode(I.fp.data(), 8);
    s.weight_tier = "nvfp4";
    s.draft_tier = I.df ? "nvfp4" : "none";
    s.kv_dtype = "bf16";
    s.spec_mode = mg_spec_mode_name(I.spec_mode);
    s.dflash_prec = I.df ? "nvfp4" : "none";
    s.model_family = "muse_glimmer";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len = I.max_len;
    s.max_num_seqs = I.cfg.max_num_seqs;
    s.prefill_chunk = I.C;
    s.busy_chunk = I.C;
    s.spec_max_k = kMaxDraftK;
    s.ssd_cache_on = !I.cfg.ssd_cache_dir.empty();
    return s;
}

// ---- test hooks ---------------------------------------------------------------------------------------------------
Status MuseGlimmerEngine::debug_forward(const std::vector<int32_t>& ids, const MgDebugOptions& o, MgDebugResult* out) {
    Impl& I = *impl_;
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "debug_forward: null out");
    *out = MgDebugResult{};
    const uint32_t P = static_cast<uint32_t>(ids.size());
    if (P == 0 || P >= I.max_len) return err(ErrorCode::InvalidArgument, "debug_forward: bad prompt");
    MG_TRY(I.check_vocab(ids, "debug_forward"));
    if (!o.oracle.empty()) MG_TRY(I.check_vocab(o.oracle, "debug_forward(oracle)"));
    std::lock_guard<std::mutex> ex(I.exec_mu);
    Impl::Active a;
    a.seq_id = I.next_seq.fetch_add(1);
    a.req.prompt_tokens = ids;
    a.req.sampling.max_tokens = std::max<uint32_t>(o.greedy_tokens, 1u);
    a.req.sampling.ignore_eos = true;
    a.P = P;
    MG_TRY(I.acquire(a.seq_id, &a.kv, &a.st, &a.state_idx));
    struct Release {
        Impl* I;
        uint32_t seq;
        ~Release() { I->mgr->release_slot(seq); }
    } rel{&I, a.seq_id};
    if (o.use_prefix_cache) MG_TRY(I.lookup(a.seq_id, &a.kv, &a.st, &a.state_idx, ids.data(), P, &a.start));
    out->cached_tokens = a.start;
    a.pos = a.start;
    const uint32_t cap = (P / I.G) * I.G;
    a.cap_at = (o.use_prefix_cache && I.prefix_enabled() && cap > a.start) ? cap : 0u;
    I.dbg_layers_.clear();
    I.dbg_taps_.clear();
    const uint32_t V = I.mc.vocab;
    auto on_rows = [&](uint32_t, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) out->logits.insert(out->logits.end(), I.logits_row(i), I.logits_row(i) + V);
    };
    int32_t first = 0;
    while (a.pos < P) {
        const uint32_t e = I.cell_end(a.pos, P);
        const bool last = e == P;
        MG_TRY(I.prompt_rows(a.kv, a.st, ids.data(), a.pos, e, P, last, o.all_logits, o.collect_layers ? out : nullptr, on_rows));
        if (last && !o.all_logits) out->logits.assign(I.logits_row(0), I.logits_row(0) + V);
        if (last) first = I.pick(a.req.sampling, 0, 0, &a.rng);
        if (o.all_logits && last) {
            // the all-rows head overwrote row 0: recompute the last row's argmax from its logits
            first = mg_argmax_biased(out->logits.data() + uint64_t(P - a.start - 1u) * V, V, {});
        }
        a.pos = e;
        if (a.cap_at != 0 && e == a.cap_at) {
            a.kv->seq_len = e;
            MG_TRY(I.mgr->capture_prompt_snapshot(*a.kv, *I.stream, ids.data(), a.cap_at));
        }
    }
    if (o.collect_layers) {
        for (auto& l : I.dbg_layers_) out->layer_h.insert(out->layer_h.end(), l.begin(), l.end());
        for (auto& t : I.dbg_taps_) out->taps.insert(out->taps.end(), t.begin(), t.end());
    }
    if (o.greedy_tokens == 0) return Status::Ok();
    out->gen_tokens.push_back(first);
    a.next_tok = first;
    a.gen = 1;
    if (o.spec && I.spec_mode != SpecMode::Off) {  // oracle drafts still get MorphSpec grafts
        I.init_active_drafter(a, ids.data(), P);
        I.ingest_active_committed(a, &first, 1);
    }
    while (a.gen < o.greedy_tokens && a.pos < I.max_len) {
        bool did = false;
        if (o.spec && I.spec_mode != SpecMode::Off) {
            Impl::SpecOut so;
            Impl::Oracle orc;
            orc.ids = &o.oracle;
            orc.gen = a.gen;
            orc.force_accept = o.force_accept;
            orc.tooth = o.oracle_tooth;
            a.req.sampling.max_tokens = o.greedy_tokens;
            MG_TRY(I.spec_core(a, o.oracle.empty() ? nullptr : &orc, &did, &so));
            if (did) {
                out->spec_steps += 1;
                out->spec_proposed += so.proposed;
                out->spec_accepted += so.m - 1u;
                out->tooth_accepts += so.tooth ? 1u : 0u;
                out->max_verify_rows = std::max(out->max_verify_rows, so.rows);
                uint32_t n_emit = 0;
                for (uint32_t i = 0; i < so.m && a.gen < o.greedy_tokens; ++i) {
                    out->gen_tokens.push_back(so.emit[i]);
                    a.remember(so.emit[i]);
                    a.gen += 1;
                    n_emit += 1;
                }
                I.ingest_active_committed(a, so.emit.data(), n_emit);
                a.next_tok = so.emit[so.m - 1u];
            }
        }
        if (!did) {
            Impl::Active* p = &a;
            int32_t t = 0;
            std::vector<float> rec;
            MG_TRY(I.decode_core(&p, 1, &t, o.gen_logits ? &rec : nullptr));
            if (o.gen_logits) out->gen_logits.insert(out->gen_logits.end(), rec.begin(), rec.end());
            out->gen_tokens.push_back(t);
            if (a.morph != nullptr) a.morph->record_outcome(0u, 0u);
            I.ingest_active_committed(a, &t, 1);
            a.next_tok = t;
            a.gen += 1;
        }
    }
    I.publish_active_corpus(a);
    if (o.collect_df_ring && I.df != nullptr) MG_TRY(I.dump_df_ring(*a.st, &out->df_ring));
    return Status::Ok();
}

Status MuseGlimmerEngine::debug_eval_rows(const std::vector<int32_t>& prefix, const std::vector<int32_t>& rows,
                                          bool as_verify, std::vector<float>* logits) {
    Impl& I = *impl_;
    const uint32_t P = static_cast<uint32_t>(prefix.size()), R = static_cast<uint32_t>(rows.size());
    if (logits == nullptr || P == 0 || R == 0 || R > kMaxStepRows || uint64_t(P) + R > I.max_len) {
        return err(ErrorCode::InvalidArgument, "debug_eval_rows: bad arguments");
    }
    MG_TRY(I.check_vocab(prefix, "debug_eval_rows(prefix)"));
    MG_TRY(I.check_vocab(rows, "debug_eval_rows(rows)"));
    logits->clear();
    std::lock_guard<std::mutex> ex(I.exec_mu);
    Impl::Active a;
    a.seq_id = I.next_seq.fetch_add(1);
    MG_TRY(I.acquire(a.seq_id, &a.kv, &a.st, &a.state_idx));
    struct Release {
        Impl* I;
        uint32_t seq;
        ~Release() { I->mgr->release_slot(seq); }
    } rel{&I, a.seq_id};
    for (uint32_t p = 0; p < P;) {
        const uint32_t e = I.cell_end(p, P);
        MG_TRY(I.prompt_rows(a.kv, a.st, prefix.data(), p, e, P, false, false, nullptr, [](uint32_t, uint32_t) {}));
        p = e;
    }
    a.pos = P;
    const uint32_t V = I.mc.vocab;
    if (!as_verify) {
        std::vector<float> rec;
        for (uint32_t r = 0; r < R; ++r) {
            a.next_tok = rows[r];
            Impl::Active* p = &a;
            int32_t t = 0;
            MG_TRY(I.decode_core(&p, 1, &t, &rec));
        }
        *logits = std::move(rec);
        return Status::Ok();
    }
    a.kv->seq_len = P;
    MG_TRY(I.mgr->ensure_capacity(*a.kv, P + R));
    std::array<uint32_t, kMaxStepRows> depth{}, mask{};
    for (uint32_t r = 0; r < R; ++r) {
        depth[r] = r;
        mask[r] = (r >= 31u) ? 0xFFFFFFFFu : ((2u << r) - 1u);  // causal chain
    }
    I.fill_tree(P, R, rows.data(), depth.data(), mask.data());
    Impl::Frame F;
    F.rows = R;
    F.ng = 1;
    F.g[0] = Impl::Group{a.kv, a.st, 0, R, P, true};
    F.nax_gemm = I.fast_verify.load() && !I.strict && R >= kFastVerifyMinR;
    F.head_rows = R;
    MG_TRY(I.run_frame(F));
    logits->assign(I.logits_row(0), I.logits_row(0) + uint64_t(R) * V);
    return Status::Ok();
}

Status MuseGlimmerEngine::debug_draft(const std::vector<int32_t>& ctx, int32_t anchor_tok, MgDraftDebug* out) {
    Impl& I = *impl_;
    if (out == nullptr || I.df == nullptr) return err(ErrorCode::InvalidArgument, "debug_draft: no drafter loaded");
    const uint32_t P = static_cast<uint32_t>(ctx.size());
    if (P == 0 || uint64_t(P) + I.df->block() > I.max_len) return err(ErrorCode::InvalidArgument, "debug_draft: bad context");
    MG_TRY(I.check_vocab(ctx, "debug_draft(ctx)"));
    MG_TRY(I.check_vocab(std::span<const int32_t>(&anchor_tok, 1), "debug_draft(anchor_tok)"));
    std::lock_guard<std::mutex> ex(I.exec_mu);
    Impl::Active a;
    a.seq_id = I.next_seq.fetch_add(1);
    MG_TRY(I.acquire(a.seq_id, &a.kv, &a.st, &a.state_idx));
    struct Release {
        Impl* I;
        uint32_t seq;
        ~Release() { I->mgr->release_slot(seq); }
    } rel{&I, a.seq_id};
    const uint32_t H = I.mc.hidden;
    for (uint32_t p = 0; p < P;) {
        const uint32_t e = I.cell_end(p, P);
        MG_TRY(I.prompt_rows(a.kv, a.st, ctx.data(), p, e, P, false, false, nullptr, [](uint32_t, uint32_t) {}));
        p = e;
    }
    MG_TRY(I.begin());
    const Status bs = I.df->encode_block(*I.stream, *a.st, anchor_tok, P, true);
    MG_TRY(I.end());
    MG_TRY(bs);
    const MgDrafter& d = *I.df;
    const uint32_t K = d.k_rows(), B = d.block(), L = d.config().layers, V = I.mc.vocab;
    out->picks.assign(d.picks(), d.picks() + K);
    out->top_ids.assign(d.cand_ids(), d.cand_ids() + uint64_t(K) * kTopK);
    out->top_vals.assign(d.cand_vals(), d.cand_vals() + uint64_t(K) * kTopK);
    out->sel.assign(d.sel(), d.sel() + uint64_t(K) * kTopK);
    out->logits.assign(d.debug_logits(), d.debug_logits() + uint64_t(K) * V);
    out->layer_x.assign(d.debug_layer_x(), d.debug_layer_x() + uint64_t(L) * B * H);
    out->hidden.assign(d.debug_hidden(), d.debug_hidden() + uint64_t(B) * H);
    // fc_out rows of the LAST ingest = the final prompt frame: positions [P - last_rows, P).
    uint32_t last_start = 0;
    for (uint32_t p = 0; p < P; p = I.cell_end(p, P)) last_start = p;
    const uint32_t cell = P - last_start;  // rows of the last pass
    const uint32_t last_rows =
        (I.prefill_nax.load() && cell >= kNaxMinRows) ? cell : ((cell - 1u) % kMaxStepRows) + 1u;
    out->fc_out.assign(d.debug_fc_out(), d.debug_fc_out() + uint64_t(last_rows) * H);
    return Status::Ok();
}

Status MuseGlimmerEngine::debug_decode_batch(const std::vector<std::vector<int32_t>>& prompts, uint32_t steps,
                                             std::vector<MgDebugResult>* out) {
    Impl& I = *impl_;
    const uint32_t B = static_cast<uint32_t>(prompts.size());
    if (out == nullptr || B == 0 || B > kMaxBatch || B > I.cfg.max_num_seqs) {
        return err(ErrorCode::InvalidArgument, "debug_decode_batch: 1..16 prompts");
    }
    for (uint32_t b = 0; b < B; ++b) {
        const uint64_t Pb = prompts[b].size();
        if (Pb == 0 || Pb + uint64_t(steps) + 1u > I.max_len) {
            return err(ErrorCode::InvalidArgument, "debug_decode_batch: prompt length");
        }
        MG_TRY(I.check_vocab(prompts[b], "debug_decode_batch"));
    }
    out->assign(B, MgDebugResult{});
    std::lock_guard<std::mutex> ex(I.exec_mu);
    std::vector<std::unique_ptr<Impl::Active>> acts(B);
    std::vector<uint32_t> seqs;
    struct Release {
        Impl* I;
        std::vector<uint32_t>* seqs;
        ~Release() {
            for (uint32_t s : *seqs) I->mgr->release_slot(s);
        }
    } rel{&I, &seqs};
    std::array<Impl::Active*, kMaxBatch> ap{};
    for (uint32_t b = 0; b < B; ++b) {
        acts[b] = std::make_unique<Impl::Active>();
        Impl::Active& a = *acts[b];
        a.seq_id = I.next_seq.fetch_add(1);
        a.req.prompt_tokens = prompts[b];
        a.P = static_cast<uint32_t>(prompts[b].size());
        if (a.P == 0 || a.P + steps + 1u > I.max_len) return err(ErrorCode::InvalidArgument, "debug_decode_batch: prompt length");
        MG_TRY(I.acquire(a.seq_id, &a.kv, &a.st, &a.state_idx));
        seqs.push_back(a.seq_id);
        for (uint32_t p = 0; p < a.P;) {
            const uint32_t e = I.cell_end(p, a.P);
            MG_TRY(I.prompt_rows(a.kv, a.st, a.req.prompt_tokens.data(), p, e, a.P, e == a.P, false, nullptr,
                                 [](uint32_t, uint32_t) {}));
            p = e;
        }
        a.pos = a.P;
        a.next_tok = static_cast<const int32_t*>(I.sc.am_ids.host_ptr)[0];
        (*out)[b].gen_tokens.push_back(a.next_tok);
        ap[b] = &a;
    }
    std::vector<std::vector<float>> rec(B);
    for (uint32_t s = 0; s < steps; ++s) {
        std::array<int32_t, kMaxBatch> toks{};
        std::vector<float> tmp[kMaxBatch];
        MG_TRY(I.decode_core(ap.data(), B, toks.data(), tmp));
        for (uint32_t b = 0; b < B; ++b) {
            (*out)[b].gen_tokens.push_back(toks[b]);
            (*out)[b].gen_logits.insert((*out)[b].gen_logits.end(), tmp[b].begin(), tmp[b].end());
            ap[b]->next_tok = toks[b];
        }
    }
    return Status::Ok();
}

Status MuseGlimmerEngine::debug_spec_batch(const std::vector<std::vector<int32_t>>& prompts, uint32_t n_tokens,
                                           const SamplingParams& sp, std::vector<std::vector<int32_t>>* out,
                                           const std::vector<std::vector<int32_t>>* oracle_truth) {
    Impl& I = *impl_;
    const uint32_t B = static_cast<uint32_t>(prompts.size());
    if (out == nullptr || B < 2 || B > kMaxSpecBatch || B > I.cfg.max_num_seqs || n_tokens == 0) {
        return err(ErrorCode::InvalidArgument, "debug_spec_batch: 2..4 prompts");
    }
    if (oracle_truth != nullptr && oracle_truth->size() != B) {
        return err(ErrorCode::InvalidArgument, "debug_spec_batch: one oracle sequence per prompt");
    }
    for (uint32_t b = 0; b < B; ++b) {
        const uint64_t Pb = prompts[b].size();
        if (Pb == 0 || Pb + uint64_t(n_tokens) > I.max_len) {
            return err(ErrorCode::InvalidArgument, "debug_spec_batch: prompt length");
        }
        MG_TRY(I.check_vocab(prompts[b], "debug_spec_batch"));
        if (oracle_truth != nullptr) {
            MG_TRY(I.check_vocab((*oracle_truth)[b], "debug_spec_batch(oracle)"));
        }
    }
    uint32_t step = 0;
    out->assign(B, {});
    std::lock_guard<std::mutex> ex(I.exec_mu);
    std::vector<std::unique_ptr<Impl::Active>> acts(B);
    std::vector<uint32_t> seqs;
    struct Release {
        Impl* I;
        std::vector<uint32_t>* seqs;
        ~Release() {
            for (uint32_t s : *seqs) I->mgr->release_slot(s);
        }
    } rel{&I, &seqs};
    for (uint32_t b = 0; b < B; ++b) {
        acts[b] = std::make_unique<Impl::Active>();
        Impl::Active& a = *acts[b];
        a.seq_id = I.next_seq.fetch_add(1);
        a.req.prompt_tokens = prompts[b];
        a.req.sampling = sp;
        a.req.sampling.max_tokens = n_tokens;
        SamplingParams bsp = sp;
        if (bsp.has_seed) bsp.seed += b;
        a.seed = dynamo::cache::resolve_engine_request_seed(bsp, static_cast<uint64_t>(a.seq_id));
        a.P = static_cast<uint32_t>(prompts[b].size());
        if (a.P == 0 || a.P + n_tokens > I.max_len) return err(ErrorCode::InvalidArgument, "debug_spec_batch: prompt length");
        MG_TRY(I.acquire(a.seq_id, &a.kv, &a.st, &a.state_idx));
        seqs.push_back(a.seq_id);
        if (I.spec_mode != SpecMode::Off) {
            I.init_active_drafter(a, prompts[b].data(), a.P);
        }
        for (uint32_t p = 0; p < a.P;) {
            const uint32_t e = I.cell_end(p, a.P);
            MG_TRY(I.prompt_rows(a.kv, a.st, a.req.prompt_tokens.data(), p, e, a.P, e == a.P, false, nullptr,
                                 [](uint32_t, uint32_t) {}));
            p = e;
        }
        a.pos = a.P;
        a.next_tok = I.pick(a.req.sampling, 0, a.seed, &a.rng);
        a.gen = 1;
        (*out)[b].push_back(a.next_tok);
        I.ingest_active_committed(a, &a.next_tok, 1);
    }
    auto push = [&](uint32_t b, const int32_t* toks, uint32_t n) {
        Impl::Active& a = *acts[b];
        uint32_t n_emit = 0;
        for (uint32_t i = 0; i < n && a.gen < n_tokens; ++i) {
            (*out)[b].push_back(toks[i]);
            a.gen += 1;
            n_emit += 1;
        }
        I.ingest_active_committed(a, toks, n_emit);
        a.next_tok = toks[n - 1u];
    };
    for (;;) {
        std::array<Impl::Active*, kMaxBatch> ap{};
        std::array<uint32_t, kMaxBatch> idx{};
        uint32_t nd = 0;
        for (uint32_t b = 0; b < B; ++b) {
            if (acts[b]->gen < n_tokens) {
                idx[nd] = b;
                ap[nd++] = acts[b].get();
            }
        }
        if (nd == 0) break;
        bool did = false;
        if (nd >= 2 && I.spec_mode != SpecMode::Off) {
            std::array<Impl::SpecOut, kMaxSpecBatch> so{};
            std::array<Impl::Oracle, kMaxSpecBatch> oc{};
            if (oracle_truth != nullptr) {
                // full accepts, partial rejects and tooth accepts in rotation, different per slot
                for (uint32_t b = 0; b < nd; ++b) {
                    oc[b].ids = &(*oracle_truth)[idx[b]];
                    oc[b].gen = ap[b]->gen;
                    oc[b].force_accept = (step + idx[b]) % 5u;
                    oc[b].tooth = ((step + idx[b]) % 2u) == 0u;
                }
                ++step;
            }
            MG_TRY(I.spec_batch(ap.data(), nd, &did, so.data(), oracle_truth != nullptr ? oc.data() : nullptr));
            if (did) {
                for (uint32_t b = 0; b < nd; ++b) push(idx[b], so[b].emit.data(), so[b].m);
            }
        }
        if (!did) {
            std::array<int32_t, kMaxBatch> toks{};
            MG_TRY(I.decode_core(ap.data(), nd, toks.data()));
            for (uint32_t b = 0; b < nd; ++b) {
                if (ap[b]->morph != nullptr) ap[b]->morph->record_outcome(0u, 0u);
                push(idx[b], &toks[b], 1);
            }
        }
    }
    for (uint32_t b = 0; b < B; ++b) I.publish_active_corpus(*acts[b]);
    return Status::Ok();
}

Status MuseGlimmerEngine::debug_df_ring(const std::vector<int32_t>& ids, MgDraftRingDebug* out) {
    Impl& I = *impl_;
    if (out == nullptr || I.df == nullptr) return err(ErrorCode::InvalidArgument, "debug_df_ring: no drafter loaded");
    const uint32_t P = static_cast<uint32_t>(ids.size());
    if (P == 0 || P >= I.max_len) return err(ErrorCode::InvalidArgument, "debug_df_ring: bad context");
    MG_TRY(I.check_vocab(ids, "debug_df_ring"));
    *out = MgDraftRingDebug{};
    std::lock_guard<std::mutex> ex(I.exec_mu);
    Impl::Active a;
    a.seq_id = I.next_seq.fetch_add(1);
    MG_TRY(I.acquire(a.seq_id, &a.kv, &a.st, &a.state_idx));
    struct Release {
        Impl* I;
        uint32_t seq;
        ~Release() { I->mgr->release_slot(seq); }
    } rel{&I, a.seq_id};
    for (uint32_t p = 0; p < P;) {
        const uint32_t e = I.cell_end(p, P);
        MG_TRY(I.prompt_rows(a.kv, a.st, ids.data(), p, e, P, false, false, nullptr, [](uint32_t, uint32_t) {}));
        p = e;
    }
    return I.dump_df_ring(*a.st, out);
}

void MuseGlimmerEngine::debug_set_window_ingest(bool on) noexcept {
    std::lock_guard<std::mutex> ex(impl_->exec_mu);
    impl_->window_ingest = on;
}
void MuseGlimmerEngine::debug_set_two_cmdbuf(bool on) noexcept {
    std::lock_guard<std::mutex> ex(impl_->exec_mu);
    impl_->two_cmdbuf = on;
}
void MuseGlimmerEngine::debug_set_nax_draft(bool on) noexcept {
    std::lock_guard<std::mutex> ex(impl_->exec_mu);
    if (impl_->df) impl_->df->set_nax_block(on && impl_->nax_ok);
}
bool MuseGlimmerEngine::nax_draft_enabled() const noexcept { return impl_->df && impl_->df->nax_block(); }

const MgConfig& MuseGlimmerEngine::config() const noexcept { return impl_->mc; }
SpecMode MuseGlimmerEngine::effective_spec_mode() const noexcept { return impl_->spec_mode; }
bool MuseGlimmerEngine::drafter_loaded() const noexcept { return impl_->df != nullptr; }
bool MuseGlimmerEngine::fast_verify_enabled() const noexcept { return impl_->fast_verify.load() && !impl_->strict; }
bool MuseGlimmerEngine::prefill_nax_enabled() const noexcept { return impl_->prefill_nax.load(); }
bool MuseGlimmerEngine::morph_spec_enabled() const noexcept { return impl_->morph_spec; }
const Hash256& MuseGlimmerEngine::build_fp() const noexcept { return impl_->fp; }

MgCounters MuseGlimmerEngine::debug_counters() const noexcept {
    std::lock_guard<std::mutex> ex(impl_->exec_mu);
    return impl_->ctr;
}
void MuseGlimmerEngine::debug_reset_counters() noexcept {
    std::lock_guard<std::mutex> ex(impl_->exec_mu);
    impl_->ctr = MgCounters{};
}
void MuseGlimmerEngine::debug_set_fast_verify(bool on) noexcept {
    impl_->fast_verify = on && impl_->nax_ok && !impl_->strict;
}
void MuseGlimmerEngine::debug_set_prefill_nax(bool on) noexcept {
    impl_->prefill_nax = on && impl_->nax_ok;
}
void MuseGlimmerEngine::debug_set_early_reject(bool on) noexcept {
    impl_->early_reject = on;
}
void MuseGlimmerEngine::debug_set_post_eps(float eps) noexcept {
    std::lock_guard<std::mutex> ex(impl_->exec_mu);
    impl_->post_eps = eps > 0.0f ? eps : impl_->mc.post_eps;
}
std::string MuseGlimmerEngine::profile_report() const {
    return impl_->profile_report();
}

} // namespace dynamo::muse_glimmer

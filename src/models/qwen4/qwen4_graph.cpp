// src/models/qwen4/qwen4_graph.cpp — Qwen4Engine: forward graph (contract §0–§7), chunked prefill on the absolute
// 64-token grid, R = 1 decode, prefix-cache resume through Qwen4StateCodec, CPU PLE gather and the worker loop.

#include "qwen4_graph.hpp"

#include "qwen4_constants.hpp"
#include "qwen4_state_codec.hpp"
#include "kernels/qwen4_kernels.hpp"

#include "cache/kv_pool_views.hpp"
#include "format/hash.hpp"

#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>

namespace dynamo::qwen4 {

namespace {

#define Q4_TRY(expr)                      \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = b >> 7, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    float v = (e == 0) ? std::ldexp(float(m) / 8.0f, -6) : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return s ? -v : v;
}

enum class Head : uint8_t { None, Last, All };
enum class Pick : uint8_t { None, Argmax, Sample };

struct PassReq {
    SequenceKVState* kv      = nullptr;
    Qwen4SlotState*  st      = nullptr;
    const int32_t*   ids     = nullptr;
    uint32_t         pos0    = 0;
    uint32_t         rows    = 0;
    bool             prompt  = true;
    Head             head    = Head::None;
    Pick             pick    = Pick::None;
    float            temperature = 1.0f;
    uint64_t         seed    = 0;
    bool             collect = false;
};

// Teacher-forced log-softmax row -> top-k entries (+ the actual token when outside the top-k). NaN logits are
// excluded from the normaliser and rank after every number (logit_ranks_before).
std::vector<LogprobEntry> logprob_row(const float* l, uint32_t V, uint32_t top_k, int32_t actual) {
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isnan(l[i])) mx = std::max(mx, double(l[i]));
    }
    double se = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isnan(l[i])) se += std::exp(double(l[i]) - mx);
    }
    const double lse = mx + std::log(se);
    auto better = [&](int32_t a, int32_t b) { return logit_ranks_before(l, a, b); };
    const uint32_t k = std::min(top_k, V);
    std::vector<int32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = static_cast<int32_t>(i);
    if (k > 0) std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
    std::vector<LogprobEntry> out;
    out.reserve(k + 1);
    bool have_actual = false;
    for (uint32_t r = 0; r < k; ++r) {
        out.push_back({idx[r], static_cast<float>(double(l[idx[r]]) - lse), static_cast<int32_t>(r + 1)});
        if (idx[r] == actual) have_actual = true;
    }
    if (!have_actual && actual >= 0 && static_cast<uint32_t>(actual) < V) {
        int32_t rank = 1;
        for (uint32_t i = 0; i < V; ++i) {
            if (better(static_cast<int32_t>(i), actual)) ++rank;
        }
        out.push_back({actual, static_cast<float>(double(l[actual]) - lse), rank});
    }
    return out;
}

} // namespace

uint32_t filter_sampling_logits(float* l, uint32_t V, const SamplingParams& sp, SamplingFilterScratch* s) {
    if (l == nullptr || V == 0 || s == nullptr) return 0;
    const float ninf = -std::numeric_limits<float>::infinity();
    uint32_t valid = 0;
    for (uint32_t i = 0; i < V; ++i) {
        if (std::isnan(l[i])) {
            l[i] = ninf; // never kept (and never fed to the GPU sampler)
        } else {
            ++valid;
        }
    }
    if (valid == 0) {
        l[0] = 0.0f;
        return 1;
    }
    const bool greedy    = !(sp.temperature > 0.0f);
    const bool use_top_p = sp.top_p > 0.0f && sp.top_p < 1.0f;
    const bool use_min_p = sp.min_p > 0.0f;
    uint32_t keep = V;
    if (sp.top_k > 0) keep = std::min<uint32_t>(keep, static_cast<uint32_t>(sp.top_k));
    if (greedy) keep = 1;
    if (keep == V && !use_top_p && !use_min_p) return valid;

    // Grow-only (sized to V at engine init, so the decode path never allocates).
    if (s->order.size() < V) s->order.resize(V);
    if (s->prob.size() < V) s->prob.resize(V);
    int32_t* order = s->order.data();
    double*  pr    = s->prob.data();
    for (uint32_t i = 0; i < V; ++i) order[i] = static_cast<int32_t>(i);
    auto before = [l](int32_t a, int32_t b) { return logit_ranks_before(l, a, b); };
    if (keep < V) {
        std::partial_sort(order, order + keep, order + V, before); // top-k: only the kept prefix is ordered
    } else {
        std::sort(order, order + V, before);
    }

    // Temperature-scaled probabilities of the top-k prefix (unnormalised; pr[0] = 1).
    const double inv_t = greedy ? 1.0 : 1.0 / double(sp.temperature);
    const double mx = double(l[order[0]]) * inv_t;
    if (greedy || !std::isfinite(mx)) keep = 1; // +-inf top logit: the distribution degenerates to the top token
    double sum = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        pr[i] = std::exp(double(l[order[i]]) * inv_t - mx);
        sum += pr[i];
    }
    if (use_top_p) { // 2. top-p over the top-k-renormalised distribution
        double cum = 0.0;
        uint32_t k = 0;
        while (k < keep) {
            cum += pr[k] / sum;
            ++k;
            if (cum >= double(sp.top_p)) break;
        }
        keep = std::max<uint32_t>(1u, k);
    }
    if (use_min_p) { // 3. min-p relative to the most probable token
        const double thr = double(sp.min_p) * pr[0];
        uint32_t k = 0;
        while (k < keep && pr[k] >= thr) ++k;
        keep = std::max<uint32_t>(1u, k);
    }
    for (uint32_t i = keep; i < V; ++i) l[order[i]] = ninf;
    return keep;
}

// =============================================================================================================
// Impl
// =============================================================================================================
struct Qwen4Engine::Impl {
    // ---- immutable after create ----------------------------------------------------------------------------
    EngineConfig cfg;
    BundleInfo   info;
    Qwen4Config  mc;
    Hash256      build_fp{};
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> stream;
    Qwen4Kernels                        k;
    std::unique_ptr<Qwen4Weights>       w;
    std::unique_ptr<Qwen4StateCodec>    codec;   // must outlive mgr (declared first => destroyed last)
    std::unique_ptr<KVCacheManager>     mgr;
    std::vector<std::unique_ptr<Qwen4SlotState>> states;
    std::vector<MetalBuffer>            runtime_buffers; // wired scratch / slot state (runtime shards 20..23)
    uint32_t next_state = 0;
    uint32_t R    = 0;      // pass rows (multiple of 64)
    uint32_t pt   = 0;      // page tokens
    uint32_t Gcap = 0;      // QSA group capacity
    uint32_t V = 0, D = 0, W = 0, HC = 0;
    uint64_t scratch_bytes = 0;
    float    e4m3_lut[256]{};

    // ---- scratch -------------------------------------------------------------------------------------------
    struct Scratch {
        MetalBuffer ids, pos, X, normed, hd, ha, hu, inj_raw, x_in, inj, y;
        MetalBuffer mixed, conv_out, z, ga, gb, beta, g, gout, gnorm, work;
        MetalBuffer qg, q, k, kn, v, qk, qi, attn_out, scores, sel, sel_count;
        MetalBuffer m_logits, m_ids, m_w, m_probs, m_union, m_ucount, m_h, m_ye, m_shg, m_shu, m_shh, m_sho, m_shgate;
        MetalBuffer ple_e[kPleStagingBuffers], ple_kp, ple_kn, ple_qn, ple_v, ple_g, ple_gn;
        MetalBuffer h, logits, am_ids, am_vals, inv_freq;
        MetalBuffer dump;  // lazily allocated: [L, R, W] BF16 (collect_layers)
        MetalBuffer sel_dump, cnt_dump; // lazily allocated: [Lf, R, bg] I32 / [Lf, R] U32 QSA selections (collect)
        MetalBuffer rt_dump;            // lazily allocated: [L, R, top_k] I32 routed expert ids (collect)
        MetalBuffer ple_dump;           // lazily allocated: [R, W] BF16 stream after the PLE block (collect)
    } sc;
    uint32_t ple_stage = 0;
    std::vector<FullLayerKVViews> kvv;   // per full layer, refreshed per pass (no allocation)
    std::vector<uint32_t>         ple_row_ids;
    SamplingFilterScratch         filt;  // CPU sampling filter scratch, sized to V in init_scratch (exec_mu)

    // ---- concurrency ---------------------------------------------------------------------------------------
    struct Active {
        GenerationRequest req;
        TokenCallback     cb;
        uint32_t          seq_id = 0;
        SequenceKVState*  kv = nullptr;
        Qwen4SlotState*   st = nullptr;
        uint32_t          state_idx = 0;
        std::vector<int32_t> toks;
        uint32_t          prompt_len = 0;
        uint32_t          gen = 0;
        uint64_t          seed = 0;
        RequestMetrics    m;
        Clock::time_point t0, t_dec;
        bool              done = false;
    };
    struct Pending {
        GenerationRequest req;
        TokenCallback     cb;
    };
    mutable std::mutex      exec_mu;   // serialises GPU work (worker steps, eval, debug hooks)
    mutable std::mutex      queue_mu;
    std::condition_variable queue_cv;
    std::deque<Pending>     pending;
    std::vector<Active>     active;    // worker thread only
    std::thread             worker;
    bool                    stop_req = false;
    std::atomic<bool>       running{false};
    uint32_t                next_seq_id = 1;

    mutable std::mutex      state_mu;  // metrics + slot status
    PrometheusSnapshot      metrics;
    std::vector<SlotStatus> status;
    std::atomic<uint64_t>   ple_gather_ns{0};
    std::atomic<bool>       fail_next_acquire{false}; // test fault injection (debug_fail_next_acquire)

    // =========================================================================================================
    // Setup
    // =========================================================================================================
    Status alloc_rt(uint64_t bytes, MetalBuffer* out) {
        Q4_TRY(dev->alloc_shared(std::max<uint64_t>(bytes, 256), 16384, out));
        if (out->host_ptr == nullptr) return Status::Err(ErrorCode::MetalError, "qwen4: scratch not host visible");
        std::memset(out->host_ptr, 0, static_cast<size_t>(out->size));
        runtime_buffers.push_back(*out);
        w->track_buffer(*out);
        scratch_bytes += out->size;
        return Status::Ok();
    }

    Status init_scratch() {
        const uint64_t r = R;
        const uint64_t Hv = mc.lin_v_heads, C = mc.gdn_conv_dim(), Hq = mc.num_heads, Hk = mc.num_kv_heads;
        const uint64_t hd = mc.head_dim, ih = mc.idx_heads, rank = mc.hc_lowrank, E = mc.num_experts;
        const uint64_t K = mc.top_k, Iff = mc.moe_inter, Is = mc.shared_inter, M = kMoeRowBlock;
        const uint64_t Rs = kQsaRowBlock, bg = mc.budget_groups();
        filt.order.assign(V, 0);
        filt.prob.assign(V, 0.0);
        Q4_TRY(alloc_rt(r * 4, &sc.ids));
        Q4_TRY(alloc_rt(3 * r * 4, &sc.pos));
        Q4_TRY(alloc_rt(r * W * 2, &sc.X));
        Q4_TRY(alloc_rt(r * W * 2, &sc.normed));
        Q4_TRY(alloc_rt(r * rank * 2, &sc.hd));
        Q4_TRY(alloc_rt(r * rank * 2, &sc.ha));
        Q4_TRY(alloc_rt(r * W * 2, &sc.hu));
        Q4_TRY(alloc_rt(r * HC * 2, &sc.inj_raw));
        Q4_TRY(alloc_rt(r * D * 2, &sc.x_in));
        Q4_TRY(alloc_rt(r * HC * 2, &sc.inj));
        Q4_TRY(alloc_rt(r * D * 2, &sc.y));
        if (mc.num_gdn() > 0) {
            Q4_TRY(alloc_rt(r * C * 2, &sc.mixed));
            Q4_TRY(alloc_rt(r * C * 2, &sc.conv_out));
            Q4_TRY(alloc_rt(r * Hv * 128 * 2, &sc.z));
            Q4_TRY(alloc_rt(r * Hv * 2, &sc.ga));
            Q4_TRY(alloc_rt(r * Hv * 2, &sc.gb));
            Q4_TRY(alloc_rt(r * Hv * 4, &sc.beta));
            Q4_TRY(alloc_rt(r * Hv * 4, &sc.g));
            Q4_TRY(alloc_rt(r * Hv * 128 * 2, &sc.gout));
            Q4_TRY(alloc_rt(r * Hv * 128 * 2, &sc.gnorm));
            Q4_TRY(alloc_rt(gdn_chunk_work_bytes(std::min<uint32_t>(R, kGdnChunkCallTokens), mc.lin_v_heads), &sc.work));
        }
        if (mc.num_full() > 0) {
            Q4_TRY(alloc_rt(r * 2 * Hq * hd * 2, &sc.qg));
            Q4_TRY(alloc_rt(r * Hq * hd * 2, &sc.q));
            Q4_TRY(alloc_rt(r * Hk * hd * 2, &sc.k));
            Q4_TRY(alloc_rt(r * Hk * hd * 2, &sc.kn));
            Q4_TRY(alloc_rt(r * Hk * hd * 2, &sc.v));
            Q4_TRY(alloc_rt(r * (ih + 1) * 128 * 2, &sc.qk));
            Q4_TRY(alloc_rt(r * ih * 128 * 2, &sc.qi));
            Q4_TRY(alloc_rt(r * Hq * hd * 2, &sc.attn_out));
            Q4_TRY(alloc_rt(Rs * uint64_t(Gcap) * 4, &sc.scores));
            Q4_TRY(alloc_rt(Rs * bg * 4, &sc.sel));
            Q4_TRY(alloc_rt(Rs * 4, &sc.sel_count));
        }
        Q4_TRY(alloc_rt(M * E * 2, &sc.m_logits));
        Q4_TRY(alloc_rt(M * K * 4, &sc.m_ids));
        Q4_TRY(alloc_rt(M * K * 2, &sc.m_w));
        Q4_TRY(alloc_rt(M * E * 4, &sc.m_probs));
        Q4_TRY(alloc_rt(M * K * 4, &sc.m_union));
        Q4_TRY(alloc_rt(16, &sc.m_ucount));
        Q4_TRY(alloc_rt(M * K * Iff * 2, &sc.m_h));
        Q4_TRY(alloc_rt(M * K * D * 2, &sc.m_ye));
        Q4_TRY(alloc_rt(M * Is * 2, &sc.m_shg));
        Q4_TRY(alloc_rt(M * Is * 2, &sc.m_shu));
        Q4_TRY(alloc_rt(M * Is * 2, &sc.m_shh));
        Q4_TRY(alloc_rt(M * D * 2, &sc.m_sho));
        Q4_TRY(alloc_rt(M * 2, &sc.m_shgate));
        if (mc.ple.present) {
            const uint64_t P = mc.ple.embed_dim;
            for (auto& e : sc.ple_e) Q4_TRY(alloc_rt(r * P * 2, &e));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_kp));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_kn));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_qn));
            Q4_TRY(alloc_rt(r * D * 2, &sc.ple_v));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_g));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_gn));
            ple_row_ids.assign(size_t(R) * QW4_PLE_HEADS, 0u);
        }
        Q4_TRY(alloc_rt(r * D * 2, &sc.h));
        Q4_TRY(alloc_rt(uint64_t(kLogitRowBlock) * V * 4, &sc.logits));
        Q4_TRY(alloc_rt(64, &sc.am_ids));
        Q4_TRY(alloc_rt(64, &sc.am_vals));
        Q4_TRY(alloc_rt(QW4_ROT_PAIRS * 4, &sc.inv_freq));
        rope_inv_freq_fp32(mc.rope_theta, static_cast<float*>(sc.inv_freq.host_ptr));
        kvv.resize(mc.num_full());
        return Status::Ok();
    }

    Status wire_runtime() {
        if (!cfg.wire_weights_on_start) return Status::Ok();
        uint32_t i = 0;
        for (const MetalBuffer& b : runtime_buffers) {
            Q4_TRY(dev->add_to_residency_shard(kRuntimeShardFirst + (i++ % kRuntimeShardCount), b));
        }
        return dev->commit_residency_shards();
    }

    // =========================================================================================================
    // Encoding helpers
    // =========================================================================================================
    void barrier(StageBarrier b = StageBarrier::DispatchToDispatch) { stream->stage_barrier(b); }

    Status commit_wait() {
        uint64_t v = 0;
        Q4_TRY(stream->commit(&v));
        return stream->wait_event(v);
    }

    Status hc_read(const HcWeights& hw, uint64_t row0, uint32_t rows, bool inj, const BufferView& x_in) {
        HcReadArgs a{};
        a.x = sc.X.view(row0 * W * 2);
        a.w_norm = hw.norm; a.w_down = hw.down; a.w_up = hw.up; a.w_inj = hw.inject;
        a.normed = sc.normed.view(); a.d = sc.hd.view(); a.a = sc.ha.view(); a.u = sc.hu.view();
        a.inj_raw = sc.inj_raw.view(); a.x_in = x_in; a.inj = sc.inj.view();
        a.rows = rows; a.d_model = D; a.hc_count = HC; a.rank = mc.hc_lowrank; a.has_inj = inj;
        return k.hc_read(*stream, a);
    }

    Status gemv(const BufferView& x, const BufferView& wt, const BufferView& y, uint32_t rows, uint32_t n, uint32_t kk,
                bool hc_fuse = false, bool out_f32 = false) {
        Bf16GemvArgs g{};
        g.x = x; g.w = wt; g.y = y; g.rows = rows; g.n = n; g.k = kk; g.out_f32 = out_f32;
        if (hc_fuse) {
            g.hc_fuse = true; g.hc_x = sc.X.view(); g.hc_inj = sc.inj.view(); g.hc_count = HC;
        }
        return k.bf16_gemv(*stream, g);
    }

    Status encode_ple(const PassReq& p, const BufferView& E) {
        const PleWeights& P = w->ple;
        const uint32_t Pd = mc.ple.embed_dim;
        Q4_TRY(gemv(E, P.key, sc.ple_kp.view(), p.rows, W, Pd));
        Q4_TRY(gemv(E, P.value, sc.ple_v.view(), p.rows, D, Pd));
        RmsNormArgs nq{};
        nq.x = sc.X.view(); nq.w = P.norm_query; nq.y = sc.ple_qn.view(); nq.rows = p.rows; nq.n_seg = HC;
        nq.seg_len = D; nq.w_len = W;
        Q4_TRY(k.rmsnorm(*stream, nq));
        barrier();
        RmsNormArgs nk = nq;
        nk.x = sc.ple_kp.view(); nk.w = P.norm_key; nk.y = sc.ple_kn.view();
        Q4_TRY(k.rmsnorm(*stream, nk));
        barrier();
        PleGateArgs ga{sc.ple_kn.view(), sc.ple_qn.view(), sc.ple_v.view(), sc.ple_g.view(), p.rows, HC, D, 0, 0, 0, 0};
        Q4_TRY(k.ple_gate(*stream, ga));
        barrier();
        RmsNormArgs nc = nq;
        nc.x = sc.ple_g.view(); nc.w = P.norm_conv; nc.y = sc.ple_gn.view();
        Q4_TRY(k.rmsnorm(*stream, nc));
        barrier();
        PleConvArgs ca{};
        ca.gn = sc.ple_gn.view(); ca.ring_in = p.st->ple_ring[p.st->ple_cur].view(); ca.w = P.conv;
        ca.g = sc.ple_g.view(); ca.x = sc.X.view(); ca.ring_out = p.st->ple_ring[p.st->ple_cur ^ 1u].view();
        ca.rows = p.rows; ca.channels = W;
        Q4_TRY(k.ple_conv(*stream, ca));
        barrier();
        return Status::Ok();
    }

    Status encode_gdn(const PassReq& p, const LayerWeights& L) {
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim(), rows = p.rows;
        const GdnWeights& G = L.gdn;
        Q4_TRY(gemv(sc.x_in.view(), G.qkv, sc.mixed.view(), rows, C, D));
        Q4_TRY(gemv(sc.x_in.view(), G.z, sc.z.view(), rows, Hv * 128u, D));
        Q4_TRY(gemv(sc.x_in.view(), G.b, sc.gb.view(), rows, Hv, D));
        Q4_TRY(gemv(sc.x_in.view(), G.a, sc.ga.view(), rows, Hv, D));
        barrier();
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        Qwen4SlotState& st = *p.st;
        GdnConvArgs ca{};
        ca.mixed = sc.mixed.view(); ca.state_in = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs); ca.w = G.conv;
        ca.y = sc.conv_out.view(); ca.state_out = st.gdn_conv[st.conv_cur ^ 1u].view(L.sub * cs, cs);
        ca.rows = rows; ca.channels = C;
        Q4_TRY(k.gdn_conv(*stream, ca));
        GdnGatesArgs gg{};
        gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
        gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = rows; gg.hv = Hv;
        Q4_TRY(k.gdn_gates(*stream, gg));
        barrier();
        const BufferView S = st.gdn_state[st.gdn_cur].view(L.sub * ss, ss);
        if (p.prompt) {
            for (uint32_t o = 0; o < rows; o += kGdnChunkCallTokens) {
                const uint32_t n = std::min(kGdnChunkCallTokens, rows - o);
                GdnChunkArgs ch{};
                ch.qkv = sc.conv_out.view(uint64_t(o) * C * 2); ch.beta = sc.beta.view(uint64_t(o) * Hv * 4);
                ch.g = sc.g.view(uint64_t(o) * Hv * 4); ch.work = sc.work.view(); ch.state_in = S; ch.state_out = S;
                ch.out = sc.gout.view(uint64_t(o) * Hv * 128u * 2); ch.tokens = n; ch.hv = Hv; ch.hk = Hk;
                Q4_TRY(k.gdn_chunk(*stream, ch));
                barrier();
            }
        } else {
            GdnRecurrentArgs ra{};
            ra.qkv = sc.conv_out.view(); ra.beta = sc.beta.view(); ra.g = sc.g.view(); ra.state_in = S;
            ra.state_out = S; ra.out = sc.gout.view(); ra.rows = rows; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
            Q4_TRY(k.gdn_recurrent(*stream, ra));
            barrier();
        }
        GatedNormArgs gn{};
        gn.x = sc.gout.view(); gn.z = sc.z.view(); gn.w = G.norm; gn.y = sc.gnorm.view(); gn.rows = rows;
        gn.heads = Hv; gn.dim = 128;
        Q4_TRY(k.rmsnorm_gated(*stream, gn));
        barrier();
        return gemv(sc.gnorm.view(), G.out, sc.y.view(), rows, D, Hv * 128u, /*hc_fuse=*/true);
    }

    Status encode_attn(const PassReq& p, const LayerWeights& L) {
        const uint32_t Hq = mc.num_heads, Hk = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t rows = p.rows, f = L.sub, bg = mc.budget_groups();
        const AttnWeights& A = L.attn;
        const uint32_t qk_w = (ih + 1u) * 128u;
        Q4_TRY(gemv(sc.x_in.view(), A.q, sc.qg.view(), rows, 2u * Hq * hd, D));
        Q4_TRY(gemv(sc.x_in.view(), A.k, sc.k.view(), rows, Hk * hd, D));
        Q4_TRY(gemv(sc.x_in.view(), A.v, sc.v.view(), rows, Hk * hd, D));
        Q4_TRY(gemv(sc.x_in.view(), A.idx_qk, sc.qk.view(), rows, qk_w, D));
        barrier();
        RmsNormArgs nq{};
        nq.x = sc.qg.view(); nq.w = A.q_norm; nq.y = sc.q.view(); nq.rows = rows; nq.n_seg = Hq; nq.seg_len = hd;
        nq.x_seg_stride = 2u * hd; nq.x_row_stride = 2u * Hq * hd;
        Q4_TRY(k.rmsnorm(*stream, nq));
        RmsNormArgs nk{};
        nk.x = sc.k.view(); nk.w = A.k_norm; nk.y = sc.kn.view(); nk.rows = rows; nk.n_seg = Hk; nk.seg_len = hd;
        Q4_TRY(k.rmsnorm(*stream, nk));
        RmsNormArgs ni{};
        ni.x = sc.qk.view(); ni.w = A.idx_q_norm; ni.y = sc.qi.view(); ni.rows = rows; ni.n_seg = ih;
        ni.seg_len = 128; ni.x_row_stride = qk_w;
        Q4_TRY(k.rmsnorm(*stream, ni));
        Qwen4SlotState& st = *p.st;
        const uint64_t tail_bytes = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2;
        const BufferView tail = st.qsa_tail.view(f * tail_bytes, tail_bytes);
        const BufferView k_rows = sc.qk.view(uint64_t(ih) * 128u * 2u);
        QsaCompressArgs qc{};
        qc.k_rows = k_rows; qc.tail = tail; qc.w_norm = A.idx_k_norm; qc.inv_freq = sc.inv_freq.view();
        qc.pool = st.qsa_keys[f].view(); qc.pos0 = p.pos0; qc.rows = rows; qc.k_stride = qk_w;
        Q4_TRY(k.qsa_compress(*stream, qc));
        barrier();
        RopeArgs ro{};
        ro.positions = sc.pos.view(); ro.inv_freq = sc.inv_freq.view(); ro.rows = rows; ro.pos_stride = R;
        ro.sec_h = mc.mrope_section[1]; ro.sec_w = mc.mrope_section[2];
        ro.x = sc.q.view(); ro.y = ro.x; ro.heads = Hq; ro.head_dim = hd;
        Q4_TRY(k.rope64(*stream, ro));
        ro.x = sc.kn.view(); ro.y = ro.x; ro.heads = Hk; ro.head_dim = hd;
        Q4_TRY(k.rope64(*stream, ro));
        ro.x = sc.qi.view(); ro.y = ro.x; ro.heads = ih; ro.head_dim = 128;
        Q4_TRY(k.rope64(*stream, ro));
        QsaTailCommitArgs tc{};
        tc.k_rows = k_rows; tc.tail = tail; tc.pos0 = p.pos0; tc.accepted = rows; tc.k_stride = qk_w;
        Q4_TRY(k.qsa_tail_commit(*stream, tc));
        barrier();
        const FullLayerKVViews& kv = kvv[f];
        KvAppendArgs ka{};
        ka.k = sc.kn.view(); ka.v = sc.v.view(); ka.page_table = p.kv->full_page_table_gpu;
        ka.k_pool = kv.kv_cache_k; ka.v_pool = kv.kv_cache_v; ka.rows = rows; ka.pos0 = p.pos0; ka.hk = Hk;
        ka.head_dim = hd; ka.page_tokens = pt;
        Q4_TRY(k.kv_append(*stream, ka));
        barrier();

        AttnArgs aa{};
        aa.k_pool = kv.kv_cache_k; aa.v_pool = kv.kv_cache_v; aa.page_table = p.kv->full_page_table_gpu;
        aa.heads = Hq; aa.hk = Hk; aa.head_dim = hd; aa.page_tokens = pt;
        aa.q_row_stride = Hq * hd; aa.q_head_stride = hd; aa.g_row_stride = 2u * Hq * hd; aa.g_head_stride = 2u * hd;
        aa.o_row_stride = Hq * hd; aa.o_head_stride = hd; aa.sel_stride = bg;
        const uint32_t cg_last = (p.pos0 + rows) / QW4_QSA_RATIO;
        if (cg_last <= bg) {
            // Dense regime for every row (cg(t) <= budget groups): plain causal attention.
            aa.q = sc.q.view(); aa.gate = sc.qg.view(uint64_t(hd) * 2u); aa.out = sc.attn_out.view();
            aa.rows = rows; aa.pos0 = p.pos0; aa.sparse = false;
            Q4_TRY(p.prompt ? k.attn_ref(*stream, aa) : k.attn_decode(*stream, aa));
            barrier();
        } else {
            for (uint32_t r0 = 0; r0 < rows; r0 += kQsaRowBlock) {
                const uint32_t n = std::min(kQsaRowBlock, rows - r0);
                QsaScoreArgs qs{};
                qs.q = sc.qi.view(uint64_t(r0) * ih * 128u * 2u); qs.pool = st.qsa_keys[f].view();
                qs.scores = sc.scores.view(); qs.rows = n; qs.pos0 = p.pos0 + r0; qs.n_heads = ih;
                qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u;
                Q4_TRY(k.qsa_score(*stream, qs));
                barrier();
                QsaTopkArgs tk{};
                tk.scores = sc.scores.view(); tk.sel = sc.sel.view(); tk.sel_count = sc.sel_count.view();
                tk.rows = n; tk.pos0 = p.pos0 + r0; tk.budget_groups = bg; tk.sel_stride = bg;
                Q4_TRY(k.qsa_topk(*stream, tk));
                if (p.collect) {
                    const uint64_t base = uint64_t(f) * R + r0;
                    barrier(StageBarrier::DispatchToBlit);
                    stream->copy_buffer(sc.sel.view(), sc.sel_dump.view(base * bg * 4u), uint64_t(n) * bg * 4u);
                    stream->copy_buffer(sc.sel_count.view(), sc.cnt_dump.view(base * 4u), uint64_t(n) * 4u);
                    barrier(StageBarrier::BlitToDispatch);
                }
                barrier();
                aa.q = sc.q.view(uint64_t(r0) * Hq * hd * 2u);
                aa.gate = sc.qg.view(uint64_t(r0) * 2u * Hq * hd * 2u + uint64_t(hd) * 2u);
                aa.out = sc.attn_out.view(uint64_t(r0) * Hq * hd * 2u);
                aa.sel = sc.sel.view(); aa.sel_count = sc.sel_count.view();
                aa.rows = n; aa.pos0 = p.pos0 + r0; aa.sparse = true;
                Q4_TRY(p.prompt ? k.attn_ref(*stream, aa) : k.attn_decode(*stream, aa));
                barrier();
            }
        }
        return gemv(sc.attn_out.view(), A.o, sc.y.view(), rows, D, Hq * hd, /*hc_fuse=*/true);
    }

    Status encode_moe(const PassReq& p, const LayerWeights& L, uint32_t l) {
        const MoeWeights& Mw = L.moe;
        for (uint32_t r0 = 0; r0 < p.rows; r0 += kMoeRowBlock) {
            const uint32_t n = std::min(kMoeRowBlock, p.rows - r0);
            MoeLayerArgs a{};
            a.x = sc.x_in.view(uint64_t(r0) * D * 2u); a.w_router = Mw.router; a.experts = Mw.experts;
            a.w_sh_gate = Mw.sh_gate; a.w_sh_up = Mw.sh_up; a.w_sh_down = Mw.sh_down;
            a.w_sh_gate_scalar = Mw.sh_gate_scalar; a.shared_ff = mc.shared_inter;
            a.logits = sc.m_logits.view(); a.ids = sc.m_ids.view(); a.weights = sc.m_w.view();
            a.probs = sc.m_probs.view(); a.union_ids = sc.m_union.view(); a.union_count = sc.m_ucount.view();
            a.h = sc.m_h.view(); a.y_experts = sc.m_ye.view(); a.sh_g = sc.m_shg.view(); a.sh_u = sc.m_shu.view();
            a.sh_h = sc.m_shh.view(); a.sh_out = sc.m_sho.view(); a.sh_gate = sc.m_shgate.view();
            a.out = sc.y.view(uint64_t(r0) * D * 2u); a.hc_x = sc.X.view(uint64_t(r0) * W * 2u);
            a.hc_inj = sc.inj.view(uint64_t(r0) * HC * 2u); a.rows = n; a.top_k = mc.top_k;
            a.hf_bitwise = false; a.hc_fuse = true; a.hc_count = HC;
            Q4_TRY(k.moe_layer(*stream, a));
            if (p.collect) {
                const uint64_t kk = mc.top_k;
                barrier(StageBarrier::DispatchToBlit);
                stream->copy_buffer(sc.m_ids.view(), sc.rt_dump.view((uint64_t(l) * R + r0) * kk * 4u),
                                    uint64_t(n) * kk * 4u);
                barrier(StageBarrier::BlitToDispatch);
            }
            barrier();
        }
        return Status::Ok();
    }

    // CPU n-gram row ids + FP8 dequant from the UNWIRED mmap into the wired BF16 staging buffer (contract §5.3-§5.4).
    Status ple_gather(const PassReq& p, const BufferView& E) {
        const auto t0 = Clock::now();
        const PleWeights& P = w->ple;
        ple_ngram_row_ids_cpu(p.ids, p.rows, p.st->ple_ctx, mc.eos_id, P.consts, ple_row_ids.data());
        const uint32_t hd = P.head_dim, nh = mc.ple.num_heads, Pd = mc.ple.embed_dim;
        auto* out = static_cast<uint16_t*>(E.host_ptr);
        for (uint32_t r = 0; r < p.rows; ++r) {
            for (uint32_t h = 0; h < nh; ++h) {
                const uint32_t row = ple_row_ids[size_t(r) * QW4_PLE_HEADS + h];
                if (row >= P.table_rows) return Status::Err(ErrorCode::FormatError, "qwen4 PLE row id out of range");
                const uint8_t* src = P.table + uint64_t(row) * hd;
                uint16_t* dst = out + size_t(r) * Pd + size_t(h) * hd;
                for (uint32_t d = 0; d < hd; ++d) dst[d] = f32_to_bf16_rne(e4m3_lut[src[d]] * P.scale);
            }
        }
        ple_gather_ns.fetch_add(static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                                std::memory_order_relaxed);
        return Status::Ok();
    }

    // One forward pass over `rows` consecutive tokens of one slot (prompt rows or one generated row).
    Status run_pass(const PassReq& p, int32_t* out_tok) {
        if (p.rows == 0 || p.rows > R) return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad pass rows");
        if (p.pos0 + p.rows > cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4: context overflow");
        for (uint32_t i = 0; i < p.rows; ++i) {
            if (p.ids[i] < 0 || static_cast<uint32_t>(p.ids[i]) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "qwen4: token id outside the model vocabulary");
            }
        }
        Q4_TRY(mgr->ensure_capacity(*p.kv, p.pos0 + p.rows));
        for (uint32_t f = 0; f < mc.num_full(); ++f) kvv[f] = get_full_layer_kv_views(*mgr, *p.kv, f);
        std::memcpy(sc.ids.host_ptr, p.ids, size_t(p.rows) * 4u);
        auto* pos = static_cast<int32_t*>(sc.pos.host_ptr);
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t r = 0; r < p.rows; ++r) pos[size_t(a) * R + r] = static_cast<int32_t>(p.pos0 + r);
        }
        BufferView E{};
        if (mc.ple.present) {
            E = sc.ple_e[ple_stage].view();
            ple_stage = (ple_stage + 1u) % kPleStagingBuffers;
            Q4_TRY(ple_gather(p, E));
        }
        if (p.collect && sc.cnt_dump.valid()) {
            std::memset(sc.cnt_dump.host_ptr, 0xFF, static_cast<size_t>(sc.cnt_dump.size)); // dense rows stay ~0u
        }

        Q4_TRY(stream->begin_frame());
        EmbedArgs ea{};
        ea.ids = sc.ids.view(); ea.embed = w->embed; ea.x = sc.X.view(); ea.rows = p.rows; ea.d_model = D;
        ea.hc_count = HC; ea.vocab = V;
        Q4_TRY(k.embed_hc_init(*stream, ea));
        barrier();
        const uint64_t layer_dump = uint64_t(R) * W * 2u;
        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            const LayerWeights& L = w->layers[l];
            if (mc.ple.present && l == mc.ple.layer) {
                Q4_TRY(encode_ple(p, E));
                if (p.collect) {
                    barrier(StageBarrier::DispatchToBlit);
                    stream->copy_buffer(sc.X.view(), sc.ple_dump.view(), uint64_t(p.rows) * W * 2u);
                    barrier(StageBarrier::BlitToDispatch);
                }
            }
            Q4_TRY(hc_read(L.attn_hc, 0, p.rows, true, sc.x_in.view()));
            barrier();
            Q4_TRY(L.full ? encode_attn(p, L) : encode_gdn(p, L));
            barrier();
            Q4_TRY(hc_read(L.mlp_hc, 0, p.rows, true, sc.x_in.view()));
            barrier();
            Q4_TRY(encode_moe(p, L, l));
            if (p.collect) {
                barrier(StageBarrier::DispatchToBlit);
                stream->copy_buffer(sc.X.view(), sc.dump.view(l * layer_dump), uint64_t(p.rows) * W * 2u);
                barrier(StageBarrier::BlitToDispatch);
            }
        }
        if (p.head != Head::None) {
            const uint32_t hr = p.head == Head::All ? p.rows : 1u;
            Q4_TRY(hc_read(w->mixer, p.rows - hr, hr, false, sc.h.view()));
            barrier();
            if (p.head == Head::Last) {
                Q4_TRY(gemv(sc.h.view(), w->lm_head, sc.logits.view(), 1, V, D, false, /*out_f32=*/true));
                barrier();
                if (p.pick == Pick::Argmax) {
                    ArgmaxArgs am{};
                    am.logits = sc.logits.view(); am.ids = sc.am_ids.view(); am.vals = sc.am_vals.view();
                    am.rows = 1; am.vocab = V;
                    Q4_TRY(k.argmax(*stream, am));
                } else if (p.pick == Pick::Sample) {
                    SampleArgs sa{};
                    sa.logits = sc.logits.view(); sa.ids = sc.am_ids.view(); sa.rows = 1; sa.vocab = V;
                    sa.seed = p.seed; sa.pos0 = p.pos0 + p.rows - 1u; sa.temperature = p.temperature;
                    Q4_TRY(k.sample(*stream, sa));
                }
            }
        }
        const auto tg = Clock::now();
        Q4_TRY(commit_wait());
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.gpu_step_seconds_sum += std::chrono::duration<double>(Clock::now() - tg).count();
            metrics.gpu_step_count += 1;
        }

        // Commit the pass: cursors, ring ping-pong, n-gram context.
        p.kv->seq_len = p.pos0 + p.rows;
        if (mc.num_gdn() > 0) p.st->conv_cur ^= 1u;
        if (mc.ple.present) p.st->ple_cur ^= 1u;
        if (p.rows >= 2) {
            p.st->ple_ctx[0] = p.ids[p.rows - 2];
            p.st->ple_ctx[1] = p.ids[p.rows - 1];
        } else {
            p.st->ple_ctx[0] = p.st->ple_ctx[1];
            p.st->ple_ctx[1] = p.ids[0];
        }
        if (out_tok != nullptr && p.head == Head::Last && p.pick != Pick::None) {
            *out_tok = static_cast<const int32_t*>(sc.am_ids.host_ptr)[0];
        }
        return Status::Ok();
    }

    // lm_head over mixer rows [r0, r0 + n) of the last All-head pass -> sc.logits [n, V].
    Status logits_block(uint32_t r0, uint32_t n) {
        Q4_TRY(stream->begin_frame());
        Q4_TRY(gemv(sc.h.view(uint64_t(r0) * D * 2u), w->lm_head, sc.logits.view(), n, V, D, false, true));
        return commit_wait();
    }

    int32_t cpu_argmax(const float* l) const {
        int32_t best = 0;
        for (uint32_t i = 1; i < V; ++i) {
            if (std::isnan(l[best]) || (!std::isnan(l[i]) && l[i] > l[best])) best = static_cast<int32_t>(i);
        }
        return best;
    }

    // Sampling with logit_bias / top-k / top-p / min-p: filter on CPU, then the GPU Gumbel-max sampler (same Philox
    // stream as the fast path) draws from the filtered logits. Greedy (T == 0) is a CPU argmax.
    Status pick_cpu(const SamplingParams& sp, uint64_t seed, uint32_t pos, int32_t* tok) {
        float* l = static_cast<float*>(sc.logits.host_ptr);
        for (const auto& [id, b] : sp.logit_bias) {
            if (id >= 0 && static_cast<uint32_t>(id) < V) l[id] += b;
        }
        if (sp.temperature <= 0.0f) {
            *tok = cpu_argmax(l);
            return Status::Ok();
        }
        (void)filter_sampling_logits(l, V, sp, &filt); // top-k -> top-p -> min-p, NaN-safe, no allocation
        Q4_TRY(stream->begin_frame());
        SampleArgs sa{};
        sa.logits = sc.logits.view(); sa.ids = sc.am_ids.view(); sa.rows = 1; sa.vocab = V; sa.seed = seed;
        sa.pos0 = pos; sa.temperature = sp.temperature;
        Q4_TRY(k.sample(*stream, sa));
        Q4_TRY(commit_wait());
        *tok = static_cast<const int32_t*>(sc.am_ids.host_ptr)[0];
        return Status::Ok();
    }

    static bool needs_cpu_pick(const SamplingParams& sp) {
        return !sp.logit_bias.empty() ||
               (sp.temperature > 0.0f && (sp.top_k > 0 || (sp.top_p > 0.0f && sp.top_p < 1.0f) || sp.min_p > 0.0f));
    }

    // Last-row (or single generated row) pass + token pick.
    Status pass_and_pick(PassReq p, const SamplingParams* sp, uint64_t seed, int32_t* tok) {
        p.head = Head::Last;
        if (sp == nullptr || (!needs_cpu_pick(*sp) && sp->temperature <= 0.0f)) {
            p.pick = Pick::Argmax;
        } else if (!needs_cpu_pick(*sp)) {
            p.pick = Pick::Sample;
            p.temperature = sp->temperature;
            p.seed = seed;
        } else {
            p.pick = Pick::None;
        }
        Q4_TRY(run_pass(p, tok));
        if (p.pick == Pick::None) Q4_TRY(pick_cpu(*sp, seed, p.pos0 + p.rows - 1u, tok));
        return Status::Ok();
    }

    // =========================================================================================================
    // Slots / prompts
    // =========================================================================================================
    Status acquire(uint32_t seq_id, SequenceKVState** kv, Qwen4SlotState** st, uint32_t* idx) {
        *kv = nullptr;
        if (fail_next_acquire.exchange(false)) return Status::Err(ErrorCode::Busy, "qwen4: injected acquire failure");
        Status as = mgr->acquire_slot(seq_id, kv);
        if (!as.ok() || *kv == nullptr) {
            *kv = nullptr;
            return as.ok() ? Status::Err(ErrorCode::Busy, "qwen4: no KV slot") : as;
        }
        if ((*kv)->family == nullptr) {
            if (next_state >= states.size()) {
                mgr->release_slot(seq_id);
                *kv = nullptr;
                return Status::Err(ErrorCode::Busy, "qwen4: no free family slot state");
            }
            (*kv)->family = states[next_state++].get();
        }
        *st = static_cast<Qwen4SlotState*>((*kv)->family);
        *idx = 0;
        for (uint32_t i = 0; i < states.size(); ++i) {
            if (states[i].get() == *st) *idx = i;
        }
        (*st)->reset(mc.eos_id);
        return Status::Ok();
    }

    // Prefix reuse requires BOTH the prefix cache and the prompt-boundary ring snapshots: a Qwen4 resume without the
    // codec snapshot would continue from zeroed GDN state / conv, PLE ring and QSA keys.
    bool snapshots_enabled() const noexcept { return cfg.enable_prefix_cache && cfg.enable_ring_snapshots; }

    // Prefix lookup (when enabled) -> resume cursor. State was reset by acquire(); a hit restores it.
    //  - A hit without a restored leaf snapshot (pure-page match) is unusable: the slot (and with it every pinned
    //    radix page ref) is released and re-acquired, and the prompt runs cold from 0.
    //  - Exclusive resume page: when the cursor s is not page-aligned and the query covers the whole page s / pt,
    //    lookup_and_restore may restore that page from the radix tree. Radix pages carry no baseline reference, so
    //    with a single restoring slot ensure_capacity does NOT copy-on-write it, and the codec restore (PKVS
    //    rows), the prefill's kv_append and the capture-time QSA mirror would write into a SHARED page (racing
    //    the SSD writers / other slots' restores). The lookup is then repeated on a fresh slot with the query
    //    truncated before that page's end: the same snapshot resumes, and page s / pt is freshly allocated.
    // *kv / *st / *idx are updated accordingly (*kv is null if a re-acquire fails). `requeries` counts repeats.
    Status lookup(uint32_t seq_id, SequenceKVState** kv, Qwen4SlotState** st, uint32_t* idx, const int32_t* ids,
                  uint32_t n, PrefixMatch* m, uint32_t* requeries = nullptr) {
        *m = PrefixMatch{};
        if (requeries != nullptr) *requeries = 0;
        if (!snapshots_enabled()) return Status::Ok();
        uint32_t n_q = n;
        for (;;) {
            Q4_TRY(mgr->lookup_and_restore(**kv, *stream, ids, n_q, m));
            const uint32_t s = m->matched_tokens;
            const bool unusable = s > 0 && !m->has_leaf_snapshot;
            const bool resume_page_maybe_shared = s > 0 && (s % pt) != 0 && n_q >= (s / pt + 1u) * pt;
            if (!unusable && !resume_page_maybe_shared) break;
            *m = PrefixMatch{};
            mgr->release_slot(seq_id);
            *kv = nullptr;
            *st = nullptr;
            Q4_TRY(acquire(seq_id, kv, st, idx));
            if (unusable) break;               // cold from 0
            n_q = (s / pt + 1u) * pt - 1u;     // > s (s is on the 64 grid, pt a multiple of 64); strictly shrinks
            if (requeries != nullptr) *requeries += 1;
        }
        std::lock_guard<std::mutex> lk(state_mu);
        metrics.prefix_cache_queries_tot += 1;
        if (m->matched_tokens > 0) metrics.prefix_cache_hits_total += 1;
        return Status::Ok();
    }

    // Prompt rows [start, P): passes of <= R rows on the 64 grid, split at floor64(P) for the snapshot capture.
    // `on_rows(abs_row0, n, logits)` receives every row's logits when `all_rows` (Head::All); otherwise the final
    // pass picks the first generated token into *tok.
    template <class OnRows>
    Status prefill(SequenceKVState* kv, Qwen4SlotState* st, const int32_t* ids, uint32_t P, uint32_t start,
                   bool capture, bool all_rows, bool collect, const SamplingParams* sp, uint64_t seed, int32_t* tok,
                   OnRows&& on_rows, DebugForwardResult* dbg = nullptr) {
        const uint32_t ns = (P / kResumeGranularity) * kResumeGranularity;
        // Without ring snapshots a Qwen4 prefix is never resumable (GDN / conv / PLE / QSA state live only in the
        // snapshot), so nothing is inserted into the radix tree at all (matches Inkling, roadmap §6.5).
        const uint32_t cap_at = (capture && snapshots_enabled() && ns > start) ? ns : 0u;
        uint32_t pos = start;
        while (pos < P) {
            uint32_t end = std::min(P, pos + R);
            if (cap_at != 0 && pos < cap_at && end > cap_at) end = cap_at;
            const bool last = end == P;
            PassReq p{};
            p.kv = kv; p.st = st; p.ids = ids + pos; p.pos0 = pos; p.rows = end - pos; p.prompt = true;
            p.collect = collect;
            if (collect && !sc.dump.valid()) {
                MetalBuffer d;
                Q4_TRY(dev->alloc_shared(uint64_t(mc.num_layers) * R * W * 2u, 16384, &d));
                w->track_buffer(d);
                sc.dump = d;
                MetalBuffer rd, pd;
                Q4_TRY(dev->alloc_shared(uint64_t(mc.num_layers) * R * mc.top_k * 4u, 16384, &rd));
                w->track_buffer(rd);
                sc.rt_dump = rd;
                Q4_TRY(dev->alloc_shared(uint64_t(R) * W * 2u, 16384, &pd));
                w->track_buffer(pd);
                sc.ple_dump = pd;
                if (mc.num_full() > 0) {
                    const uint64_t fr = uint64_t(mc.num_full()) * R;
                    MetalBuffer s, c;
                    Q4_TRY(dev->alloc_shared(std::max<uint64_t>(fr * mc.budget_groups() * 4u, 256), 16384, &s));
                    w->track_buffer(s);
                    sc.sel_dump = s;
                    Q4_TRY(dev->alloc_shared(std::max<uint64_t>(fr * 4u, 256), 16384, &c));
                    w->track_buffer(c);
                    sc.cnt_dump = c;
                }
            }
            if (all_rows) {
                p.head = Head::All;
                Q4_TRY(run_pass(p, nullptr));
                for (uint32_t r0 = 0; r0 < p.rows; r0 += kLogitRowBlock) {
                    const uint32_t n = std::min(kLogitRowBlock, p.rows - r0);
                    Q4_TRY(logits_block(r0, n));
                    on_rows(pos + r0, n, static_cast<const float*>(sc.logits.host_ptr));
                }
                if (last && tok != nullptr) {
                    // Last evaluated block holds the last prompt row at index (rows - 1) % block.
                    *tok = cpu_argmax(static_cast<const float*>(sc.logits.host_ptr) +
                                      size_t((p.rows - 1u) % kLogitRowBlock) * V);
                }
            } else if (last) {
                Q4_TRY(pass_and_pick(p, sp, seed, tok));
            } else {
                Q4_TRY(run_pass(p, nullptr));
            }
            if (collect && dbg != nullptr) {
                const uint64_t lb = uint64_t(p.rows) * W;
                dbg->layer_x.resize(mc.num_layers);
                for (uint32_t l = 0; l < mc.num_layers; ++l) {
                    const auto* src = static_cast<const uint16_t*>(sc.dump.host_ptr) + uint64_t(l) * R * W;
                    dbg->layer_x[l].insert(dbg->layer_x[l].end(), src, src + lb);
                }
                if (all_rows) {
                    const auto* h = static_cast<const uint16_t*>(sc.h.host_ptr);
                    dbg->final_h.insert(dbg->final_h.end(), h, h + size_t(p.rows) * D);
                }
                if (mc.ple.present) {
                    const uint32_t nh = mc.ple.num_heads, Pd = mc.ple.embed_dim;
                    for (uint32_t r = 0; r < p.rows; ++r) {
                        for (uint32_t h = 0; h < nh; ++h) dbg->ple_rows.push_back(ple_row_ids[size_t(r) * QW4_PLE_HEADS + h]);
                    }
                    // run_pass advanced ple_stage past the buffer it filled.
                    const uint32_t used = (ple_stage + kPleStagingBuffers - 1u) % kPleStagingBuffers;
                    const auto* e = static_cast<const uint16_t*>(sc.ple_e[used].host_ptr);
                    dbg->ple_e.insert(dbg->ple_e.end(), e, e + size_t(p.rows) * Pd);
                    const auto* x = static_cast<const uint16_t*>(sc.ple_dump.host_ptr);
                    dbg->ple_x.insert(dbg->ple_x.end(), x, x + size_t(p.rows) * W);
                }
                dbg->router_ids.resize(mc.num_layers);
                for (uint32_t l = 0; l < mc.num_layers; ++l) {
                    const auto* src = static_cast<const int32_t*>(sc.rt_dump.host_ptr) + uint64_t(l) * R * mc.top_k;
                    dbg->router_ids[l].insert(dbg->router_ids[l].end(), src, src + size_t(p.rows) * mc.top_k);
                }
                const uint32_t bg = mc.budget_groups();
                dbg->qsa_count.resize(mc.num_full());
                dbg->qsa_sel.resize(mc.num_full());
                for (uint32_t f = 0; f < mc.num_full(); ++f) {
                    const auto* cs = static_cast<const uint32_t*>(sc.cnt_dump.host_ptr) + uint64_t(f) * R;
                    const auto* ss = static_cast<const int32_t*>(sc.sel_dump.host_ptr) + uint64_t(f) * R * bg;
                    dbg->qsa_count[f].insert(dbg->qsa_count[f].end(), cs, cs + p.rows);
                    dbg->qsa_sel[f].insert(dbg->qsa_sel[f].end(), ss, ss + size_t(p.rows) * bg);
                }
            }
            if (cap_at != 0 && end == cap_at) {
                // Only the pages completed by THIS sequence ([start / pt, cap_at / pt)) are mirrored: full pages
                // below start / pt are shared radix pages restored by the lookup and must never be written.
                Q4_TRY(codec->mirror_qsa_keys_to_pool(*kv, start, cap_at,
                                                      dbg != nullptr ? &dbg->mirrored_page_ids : nullptr));
                Q4_TRY(mgr->capture_prompt_snapshot(*kv, *stream, ids, cap_at));
            }
            pos = end;
        }
        return Status::Ok();
    }

    // =========================================================================================================
    // Worker
    // =========================================================================================================
    bool is_stop(int32_t tok, const SamplingParams& sp, uint32_t gen_after) const {
        if (sp.ignore_eos || gen_after <= sp.min_tokens) return false;
        if (tok == mc.eos_id || (mc.im_end_id >= 0 && tok == mc.im_end_id)) return true;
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

    void finish(Active& a, FinishReason fr, const std::vector<int32_t>& last_tokens, std::string err = {}) {
        a.m.completion_tokens = a.gen;
        a.m.decode_ms = a.gen > 0 ? ms_since(a.t_dec) : 0.0;
        TokenStreamEvent ev;
        ev.token_ids = last_tokens;
        ev.finish_reason = fr;
        ev.metrics = a.m;
        ev.error_message = std::move(err);
        // Requests that never held a slot (empty / oversized prompt, acquire() Busy) own no /slots entry: they must
        // not clobber the status of the live request bound to state_idx (default 0).
        if (a.kv != nullptr) {
            mgr->release_slot(a.seq_id);
            a.kv = nullptr;
            set_status(a.state_idx, false, 0, 0, 0);
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running = metrics.requests_running > 0 ? metrics.requests_running - 1 : 0;
        }
        a.done = true;
        if (a.cb) a.cb(ev);
    }

    // Emit one generated token; returns true when the request finished.
    bool emit(Active& a, int32_t tok) {
        a.toks.push_back(tok);
        a.gen += 1;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.generation_tokens_total += 1;
        }
        set_status(a.state_idx, true, a.prompt_len, a.m.cached_tokens, a.gen);
        const bool cancelled = a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed);
        FinishReason fr = FinishReason::None;
        if (is_stop(tok, a.req.sampling, a.gen)) fr = FinishReason::Stop;
        else if (cancelled) fr = FinishReason::Cancelled;
        else if (a.gen >= a.req.sampling.max_tokens || a.kv->seq_len + 1u >= cfg.max_model_len) fr = FinishReason::Length;
        if (fr != FinishReason::None) {
            finish(a, fr, {tok});
            return true;
        }
        if (a.cb) {
            TokenStreamEvent ev;
            ev.token_ids = {tok};
            a.cb(ev);
        }
        return false;
    }

    void admit(Pending&& pd) {
        Active a;
        a.req = std::move(pd.req);
        a.cb = std::move(pd.cb);
        a.t0 = Clock::now();
        const uint32_t P = static_cast<uint32_t>(a.req.prompt_tokens.size());
        a.prompt_len = P;
        a.m.prompt_tokens = P;
        a.seed = a.req.sampling.has_seed ? a.req.sampling.seed
                                         : (uint64_t(std::random_device{}()) << 32) ^ a.req.request_id;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running += 1;
            metrics.prompt_tokens_total += P;
        }
        if (P == 0 || P + 1u > cfg.max_model_len) {
            finish(a, FinishReason::Error, {}, P == 0 ? "qwen4: empty prompt" : "qwen4: prompt exceeds max_model_len");
            return;
        }
        a.seq_id = next_seq_id++;
        Status st = acquire(a.seq_id, &a.kv, &a.st, &a.state_idx);
        if (!st.ok()) {
            a.kv = nullptr; // acquire() already released anything it took
            finish(a, FinishReason::Error, {}, st.message);
            return;
        }
        PrefixMatch m;
        st = lookup(a.seq_id, &a.kv, &a.st, &a.state_idx, a.req.prompt_tokens.data(), P, &m);
        if (st.ok()) {
            a.m.cached_tokens = m.matched_tokens;
            a.m.ssd_load_ms = m.ssd_load_ms;
            a.m.ssd_read_bytes = m.ssd_read_bytes;
            set_status(a.state_idx, true, P, m.matched_tokens, 0);
            int32_t tok = 0;
            st = prefill(a.kv, a.st, a.req.prompt_tokens.data(), P, m.matched_tokens, /*capture=*/true,
                         /*all_rows=*/false, false, &a.req.sampling, a.seed, &tok,
                         [](uint32_t, uint32_t, const float*) {});
            if (st.ok()) {
                a.m.prompt_ms = ms_since(a.t0);
                a.t_dec = Clock::now();
                a.toks = a.req.prompt_tokens;
                a.toks.reserve(size_t(P) + std::min<uint32_t>(a.req.sampling.max_tokens, cfg.max_model_len) + 1u);
                if (!emit(a, tok)) active.push_back(std::move(a));
                return;
            }
        }
        finish(a, FinishReason::Error, {}, st.message);
    }

    void decode_one(Active& a) {
        if (a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed)) {
            finish(a, FinishReason::Cancelled, {});
            return;
        }
        PassReq p{};
        p.kv = a.kv; p.st = a.st; p.ids = &a.toks.back(); p.pos0 = a.kv->seq_len; p.rows = 1; p.prompt = false;
        int32_t tok = 0;
        Status st = pass_and_pick(p, &a.req.sampling, a.seed, &tok);
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return;
        }
        emit(a, tok);
    }

    void worker_loop() {
        for (;;) {
            std::vector<Pending> admit_now;
            {
                std::unique_lock<std::mutex> lk(queue_mu);
                queue_cv.wait(lk, [&] { return stop_req || !pending.empty() || !active.empty(); });
                if (stop_req) break;
                const size_t cap = std::min<size_t>(states.size(), kMaxDecodeBatch);
                if (!pending.empty() && active.size() < cap) {
                    admit_now.push_back(std::move(pending.front()));
                    pending.pop_front();
                }
                std::lock_guard<std::mutex> sl(state_mu);
                metrics.requests_waiting = pending.size();
            }
            std::lock_guard<std::mutex> ex(exec_mu);
            for (Pending& pd : admit_now) admit(std::move(pd));
            for (Active& a : active) {
                if (!a.done) decode_one(a);
            }
            active.erase(std::remove_if(active.begin(), active.end(), [](const Active& a) { return a.done; }),
                         active.end());
        }
        // Shutdown: cancel everything still queued or running.
        std::lock_guard<std::mutex> ex(exec_mu);
        for (Active& a : active) {
            if (!a.done) finish(a, FinishReason::Cancelled, {});
        }
        active.clear();
        std::deque<Pending> left;
        {
            std::lock_guard<std::mutex> lk(queue_mu);
            left.swap(pending);
        }
        for (Pending& pd : left) {
            TokenStreamEvent ev;
            ev.finish_reason = FinishReason::Cancelled;
            if (pd.cb) pd.cb(ev);
        }
    }
};

// =============================================================================================================
// Qwen4Engine
// =============================================================================================================
Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}

Qwen4Engine::~Qwen4Engine() { stop(); }

Status Qwen4Engine::create(const EngineConfig& cfg_in, const BundleInfo& info, std::unique_ptr<Qwen4Engine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "Qwen4Engine::create: null out");
    out->reset();
    if (info.family != ModelFamily::Qwen4 || info.format_version != kDynamoFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: engine requires a Qwen4 .dynamo v2 bundle");
    }
    if (cfg_in.kv_dtype != KVDtype::BF16) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: M2 engine supports kv_dtype bf16 only");
    }
    std::unique_ptr<Qwen4Engine> e(new Qwen4Engine());
    Impl& I = *e->impl_;
    I.cfg = cfg_in;
    I.info = info;
    if (I.cfg.model_path.empty()) I.cfg.model_path = info.path;
    I.cfg.spec.mode = SpecMode::Off; // M2: speculative decoding off (MTP lands in M3)
    Q4_TRY(parse_qwen4_config(info, &I.mc));
    const Qwen4Config& mc = I.mc;
    I.V = mc.vocab; I.D = mc.hidden; I.HC = mc.hc_count; I.W = mc.hc_width();
    for (uint32_t b = 0; b < 256; ++b) I.e4m3_lut[b] = e4m3_to_f32(static_cast<uint8_t>(b));

    Q4_TRY(MetalDevice::create(&I.dev));
    Q4_TRY(load_qwen4_metallib(*I.dev, I.cfg));
    Q4_TRY(I.k.init(*I.dev));

    WeightLoadOptions wo{};
    wo.wire_weights_on_start = I.cfg.wire_weights_on_start;
    wo.prefault_unwired = I.cfg.prefault_unwired;
    Q4_TRY(Qwen4Weights::load(*I.dev, I.cfg.model_path, mc, wo, &I.w));

    // Paged KV pool (full-attention layers only; spec off => no MTP plane).
    KVGeometrySpec gs{};
    gs.num_full_layers = mc.num_full();
    gs.num_kv_heads = mc.num_kv_heads;
    gs.head_dim = mc.head_dim;
    gs.index_key_dim = QW4_QSA_DIM;
    gs.index_compress_ratio = QW4_QSA_RATIO;
    KVPoolGeometry geom{};
    Q4_TRY(KVPoolGeometry::compute(gs, KVDtype::BF16, I.cfg.kv_page_tokens, &geom));
    I.pt = geom.page_tokens;
    if ((I.pt % kResumeGranularity) != 0 && (kResumeGranularity % I.pt) != 0) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4: kv_page_tokens must align with the 64-token grid");
    }
    I.R = std::clamp<uint32_t>((std::min(I.cfg.prefill_chunk, kMaxPassRows) / kResumeGranularity) * kResumeGranularity,
                               kResumeGranularity, kMaxPassRows);
    I.Gcap = (I.cfg.max_model_len + QW4_QSA_RATIO - 1u) / QW4_QSA_RATIO + 1u;

    // Build fingerprint (roadmap §6.6): model identity + every knob that changes resumed numerics.
    {
        format::Blake3Hasher h;
        const char tag[] = "dynamo.qwen4.build_fp";
        h.update(tag, sizeof(tag));
        const uint32_t fields[] = {kBuildFingerprintVersion, static_cast<uint32_t>(ModelFamily::Qwen4),
                                   info.format_version, info.weight_tier, static_cast<uint32_t>(KVDtype::BF16),
                                   I.R, I.pt, info.flags, kCodecLayoutVersion, kResumeGranularity,
                                   static_cast<uint32_t>(I.cfg.spec.mode)};
        h.update(fields, sizeof(fields));
        h.update(I.w->model_fp().data(), I.w->model_fp().size());
        h.update(mc.json_sha.data(), mc.json_sha.size());
        I.build_fp = h.finalize();
    }
    I.codec = std::make_unique<Qwen4StateCodec>(mc);
    Q4_TRY(KVCacheManager::create(*I.dev, I.cfg, geom, I.codec.get(), I.build_fp, &I.mgr));
    I.codec->set_manager(I.mgr.get());
    Q4_TRY(MetalCommandStream::create(*I.dev, kMaxArgTableSlots, &I.stream));

    const uint32_t nslots = std::max<uint32_t>(1u, I.cfg.max_num_seqs);
    for (uint32_t i = 0; i < nslots; ++i) {
        std::unique_ptr<Qwen4SlotState> s;
        Q4_TRY(Qwen4SlotState::create(*I.dev, mc, I.cfg.max_model_len, &s));
        s->for_each_wired([](void* ctx, const MetalBuffer& b) { static_cast<Impl*>(ctx)->runtime_buffers.push_back(b); },
                          &I);
        for (const MetalBuffer& kb : s->qsa_keys) I.w->track_buffer(kb);
        I.states.push_back(std::move(s));
    }
    for (const MetalBuffer& b : I.runtime_buffers) I.w->track_buffer(b);
    Q4_TRY(I.init_scratch());
    Q4_TRY(I.wire_runtime());

    I.status.resize(nslots);
    for (uint32_t i = 0; i < nslots; ++i) {
        I.status[i].id = i;
        I.status[i].n_ctx = I.cfg.max_model_len;
    }
    I.metrics.spec_enabled = false;
    I.metrics.ple_gather_seconds = 0.0;
    *out = std::move(e);
    return Status::Ok();
}

Status Qwen4Engine::start() {
    Impl& I = *impl_;
    if (I.running.load()) return Status::Ok();
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.stop_req = false;
    }
    I.worker = std::thread([&I] { I.worker_loop(); });
    I.running.store(true);
    return Status::Ok();
}

void Qwen4Engine::stop() {
    if (!impl_) return;
    Impl& I = *impl_;
    if (!I.running.load()) return;
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.stop_req = true;
    }
    I.queue_cv.notify_all();
    if (I.worker.joinable()) I.worker.join();
    I.running.store(false);
}

bool Qwen4Engine::is_ready() const noexcept { return impl_ && impl_->running.load(); }

Status Qwen4Engine::submit(GenerationRequest req, TokenCallback on_event) {
    Impl& I = *impl_;
    if (!I.running.load()) return Status::Err(ErrorCode::InvalidArgument, "qwen4: engine not started");
    if (req.prompt_tokens.empty()) return Status::Err(ErrorCode::InvalidArgument, "qwen4: empty prompt");
    if (req.prompt_tokens.size() + 1u > I.cfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "qwen4: prompt exceeds max_model_len");
    }
    for (int32_t t : req.prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) return Status::Err(ErrorCode::InvalidArgument, "qwen4: token id out of range");
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.pending.push_back({std::move(req), std::move(on_event)});
    }
    I.queue_cv.notify_all();
    return Status::Ok();
}

Status Qwen4Engine::eval_prompt_logprobs(const std::vector<int32_t>& ids, uint32_t top_k, PromptLogprobsResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4: null out");
    Impl& I = *impl_;
    const uint32_t P = static_cast<uint32_t>(ids.size());
    if (P == 0) return Status::Err(ErrorCode::InvalidArgument, "qwen4: empty prompt");
    if (P > I.cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4: prompt exceeds max_model_len");
    const auto t0 = Clock::now();
    std::lock_guard<std::mutex> ex(I.exec_mu);
    const uint32_t seq = 0x80000000u | (I.next_seq_id++ & 0x7FFFFFFFu);
    SequenceKVState* kv = nullptr;
    Qwen4SlotState* st = nullptr;
    uint32_t idx = 0;
    Q4_TRY(I.acquire(seq, &kv, &st, &idx));
    out->prompt_token_ids = ids;
    out->rows.assign(P, {});
    Status s = I.prefill(kv, st, ids.data(), P, 0, /*capture=*/false, /*all_rows=*/true, false, nullptr, 0, nullptr,
                         [&](uint32_t row0, uint32_t n, const float* logits) {
                             for (uint32_t r = 0; r < n; ++r) {
                                 const uint32_t j = row0 + r + 1u; // logits of row t predict token t + 1
                                 if (j < P) out->rows[j] = logprob_row(logits + size_t(r) * I.V, I.V, top_k, ids[j]);
                             }
                         });
    I.mgr->release_slot(seq);
    out->eval_ms = ms_since(t0);
    return s;
}

Status Qwen4Engine::set_runtime_ab_flags(bool, bool, float) {
    return Status::Ok(); // M2: speculative decoding is off; the flags are accepted and ignored
}

PrometheusSnapshot Qwen4Engine::metrics_snapshot() const {
    const Impl& I = *impl_;
    PrometheusSnapshot s;
    {
        std::lock_guard<std::mutex> lk(I.state_mu);
        s = I.metrics;
    }
    s.spec_enabled = false;
    s.kv_pages_used = I.mgr->pages_used();
    s.kv_pages_total = I.mgr->pages_total();
    s.ssd_cache_hits_total = I.mgr->ssd_hits_total();
    s.ssd_cache_read_bytes_tot = I.mgr->ssd_read_bytes_total();
    s.ssd_cache_read_secs_tot = I.mgr->ssd_read_seconds_total();
    s.ple_gather_seconds = double(I.ple_gather_ns.load(std::memory_order_relaxed)) * 1e-9;
    return s;
}

std::vector<SlotStatus> Qwen4Engine::slots_status() const {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    return impl_->status;
}

ServerInfo Qwen4Engine::server_info() const {
    const Impl& I = *impl_;
    ServerInfo s;
    s.model_id = I.cfg.served_model_name.empty() ? std::string(I.mc.is_35b ? "qwen4-35b-a3b" : "qwen4")
                                                 : I.cfg.served_model_name;
    s.model_root = I.cfg.model_path;
    s.system_fingerprint = "fp_" + format::hex_encode(I.build_fp.data(), 6);
    s.weight_tier = "bf16+fp8_block128";
    s.draft_tier = "none";
    s.kv_dtype = "bf16";
    s.spec_mode = "off";
    s.model_family = "qwen4";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len = I.cfg.max_model_len;
    s.max_num_seqs = static_cast<uint32_t>(I.states.size());
    s.prefill_chunk = I.cfg.prefill_chunk;
    s.busy_chunk = I.cfg.busy_chunk;
    s.spec_max_k = 0;
    s.ssd_cache_on = !I.cfg.ssd_cache_dir.empty() && I.cfg.enable_prefix_cache;
    return s;
}

Status Qwen4Engine::debug_forward(const std::vector<int32_t>& ids, const DebugForwardOptions& o, DebugForwardResult* out) {
    if (out == nullptr || ids.empty()) return Status::Err(ErrorCode::InvalidArgument, "qwen4 debug_forward: bad args");
    Impl& I = *impl_;
    *out = DebugForwardResult{};
    const uint32_t P = static_cast<uint32_t>(ids.size());
    std::lock_guard<std::mutex> ex(I.exec_mu);
    const uint32_t seq = 0x40000000u | (I.next_seq_id++ & 0x3FFFFFFFu);
    SequenceKVState* kv = nullptr;
    Qwen4SlotState* st = nullptr;
    uint32_t idx = 0;
    Q4_TRY(I.acquire(seq, &kv, &st, &idx));
    Status s = Status::Ok();
    PrefixMatch m;
    if (o.use_prefix_cache) s = I.lookup(seq, &kv, &st, &idx, ids.data(), P, &m, &out->lookup_requeries);
    if (s.ok() && kv == nullptr) s = Status::Err(ErrorCode::Busy, "qwen4 debug_forward: slot lost");
    if (s.ok()) {
        // Full pages below the resume cursor are shared radix pages (pinned by the lookup).
        const uint32_t shared = std::min<uint32_t>(m.matched_tokens / I.pt, static_cast<uint32_t>(kv->full_page_ids.size()));
        out->shared_page_ids.assign(kv->full_page_ids.begin(), kv->full_page_ids.begin() + shared);
        out->resume_page_ids = kv->full_page_ids;
        out->cached_tokens = m.matched_tokens;
        out->first_row = m.matched_tokens;
        out->from_ram = m.from_ram;
        out->from_ssd = m.from_ssd;
        if (o.collect_layers) out->layer_x.assign(I.mc.num_layers, {});
        int32_t tok = 0;
        const bool all = o.all_logits || o.collect_layers;
        s = I.prefill(kv, st, ids.data(), P, m.matched_tokens, o.use_prefix_cache, all, o.collect_layers, nullptr, 0,
                      &tok,
                      [&](uint32_t, uint32_t n, const float* logits) {
                          out->logits.insert(out->logits.end(), logits, logits + size_t(n) * I.V);
                      },
                      out);
        if (s.ok() && !all) {
            const float* l = static_cast<const float*>(I.sc.logits.host_ptr);
            out->logits.assign(l, l + I.V);
        }
        if (s.ok()) out->gen_tokens.push_back(tok);
        for (uint32_t g = 0; s.ok() && g < o.greedy_tokens; ++g) {
            PassReq p{};
            p.kv = kv; p.st = st; p.ids = &out->gen_tokens.back(); p.pos0 = kv->seq_len; p.rows = 1; p.prompt = false;
            int32_t nt = 0;
            s = I.pass_and_pick(p, nullptr, 0, &nt);
            if (!s.ok()) break;
            const float* l = static_cast<const float*>(I.sc.logits.host_ptr);
            out->gen_logits.insert(out->gen_logits.end(), l, l + I.V);
            out->gen_tokens.push_back(nt);
        }
    }
    I.mgr->release_slot(seq);
    return s;
}

ResidencyAudit Qwen4Engine::residency_audit() const { return impl_->w->audit(); }

uint64_t Qwen4Engine::unwired_ple_bytes_in_residency_sets() const { return impl_->w->unwired_ple_bytes_in_residency_sets(); }

const Qwen4Config& Qwen4Engine::config() const noexcept { return impl_->mc; }

EngineMemoryReport Qwen4Engine::memory_report() const noexcept {
    EngineMemoryReport r;
    r.slot_wired_bytes = impl_->states.empty() ? 0 : impl_->states[0]->wired_bytes();
    r.scratch_bytes = impl_->scratch_bytes;
    r.pass_rows = impl_->R;
    r.slots = static_cast<uint32_t>(impl_->states.size());
    r.page_tokens = impl_->pt;
    return r;
}

void Qwen4Engine::debug_fail_next_acquire() noexcept { impl_->fail_next_acquire.store(true); }

} // namespace dynamo::qwen4

// src/models/qwen4/qwen4_graph.cpp — Qwen4Engine: forward graph (contract §0–§8), chunked prefill on the absolute
// 64-token grid (NAX prefill kernels for >= 16-row prompt passes), batched decode (B <= 16 slots in one rows-exact
// frame), MTP speculative decoding (draft chain -> R = k + 1 verify -> commit-by-replay), prefix-cache resume
// through Qwen4StateCodec, CPU PLE gather and the interleaving scheduler.

#include "qwen4_graph.hpp"

#include "qwen4_constants.hpp"
#include "qwen4_dflash.hpp"
#include "qwen4_mtp_tree.hpp"
#include "qwen4_litetree.hpp"
#include "qwen4_nax_draft16.hpp"
#include "qwen4_solospec_lora.hpp"
#include "qwen4_spec_cascade.hpp"
#include "qwen4_spec_gate.hpp"
#include "qwen4_state_codec.hpp"
#include "qwen4_tree_verify.hpp"
#include "../../../shaders/qwen4/qw4_nd16.h"
#include "kernels/qwen4_kernels.hpp"
#include "kernels/qwen4_nax_kernels.hpp"
#include "kernels/fitq_gemv_p6v.hpp"
#include "kernels/fitq_moe_p6v.hpp"
#include "kernels/fitq_moe_prefill_p6v.hpp"
#include "kernels/fitq_nax_p6v.hpp"

#include "cache/kv_pool_views.hpp"
#include "cache/serving_guards.hpp"
#include "cache/spec_host_sampling.hpp"
#include "format/fitq_container.hpp"
#include "format/hash.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "armature/morph_spec.hpp"

#include <dispatch/dispatch.h>
#include <sys/stat.h>

#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"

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
#include <fstream>
#include <functional>
#include <list>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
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

// Rollback flag parsing (same rule as the kernel-level DYNAMO_NO_QW4_* flags): set, non-empty and not exactly "0".
bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::string_view(v) != "0";
}

bool a16(const BufferView& v) noexcept { return (v.gpu_addr & 15u) == 0; }

constexpr uint64_t kDraftSeedSalt = 0x9E3779B97F4A7C15ULL; // MTP draft sampling key (independent of Mode B's)

enum class Head : uint8_t { None, Last, All };
enum class Pick : uint8_t { None, Argmax, Sample };
// Prompt: chunked / NAX prefill rows. Decode: <= 8 rows, in-place recurrent state (MTP draft / commit rows).
// Verify: R <= 8 spec rows into the ping-pong state halves (+ replay tape). Batch: B <= 16 slots x 1 row.
enum class Mode : uint8_t { Prompt, Decode, Verify, Batch };

struct PassReq {
    SequenceKVState* kv      = nullptr;
    Qwen4SlotState*  st      = nullptr;
    const int32_t*   ids     = nullptr;
    uint32_t         pos0    = 0;
    uint32_t         rows    = 0;
    Head             head    = Head::None;
    Pick             pick    = Pick::None;
    float            temperature = 1.0f;
    uint64_t         seed    = 0;
    bool             collect = false;
    bool             mtp     = false;   // warm the MTP layer: MTP rows [max(pos0 - 1, 0), pos0 + rows - 1)
    int32_t          mtp_next_tok = -1; // >= 0: also MTP row pos0 + rows - 1, paired with this (known) next token
    bool             mtp_mixer = false; // debug: MTP mixer over every warm row -> sc.mh (logits computed after)
    bool             screen  = false;   // M5: a Last / Argmax pick may take the 1-row HeadScreen (sc.logits unset)
    const int32_t*   ple_next_ids = nullptr; // M5: next prompt chunk of the same job (overlapped PLE prefetch)
    uint32_t         ple_next_rows = 0;
    bool*            screened = nullptr; // M5 out: the pick took the HeadScreen (sc.logits not the full row)
    bool             force_taps = false; // tap-dump: capture AttnNext + X_39 taps even with no drafter loaded
    bool             skip_ingest = false; // tap-dump / P6W: skip drafter KV ring ingest after trunk pass
    uint32_t         ingest_start_row = 0; // P6W: skip prompt rows outside direct_kv_ingest sliding window
    uint32_t         snap_pos = 0;         // R2: != 0: stage the recurrent state at this position (pos0, pos0 + rows]
};

struct MtpRun {
    uint32_t c0 = 0, n = 0;  // MTP cache rows warmed by the pass
    int32_t  cow_page = -1;  // page index (< pos0 / pt) copy-on-written so MTP row pos0 - 1 could be rewritten
};

struct BSlot {
    SequenceKVState* kv  = nullptr;
    Qwen4SlotState*  st  = nullptr;
    uint32_t         pos = 0;
};

// R2 batched linear verify: rows [r0, r0 + rows) of a Mode::Verify frame belong to one slot (positions pos..).
struct VSlot {
    SequenceKVState* kv   = nullptr;
    Qwen4SlotState*  st   = nullptr;
    uint32_t         pos  = 0;
    uint32_t         r0   = 0;
    uint32_t         rows = 0;
};

struct Fwd {
    Mode             mode = Mode::Prompt;
    bool             nax = false;      // NAX prefill kernels (Prompt mode, >= 16 rows)
    // P6i: Batch mode only. DynamoQ dense projections of >= dq_nax_bm16_min_rows rows (<= kMaxDecodeBatch) take the
    // BM=16 NAX tile (tolerance-equal, NOT rows-exact). Router / head / shared expert / routed experts stay STRICT.
    bool             batch_nax = false;
    // P6j: Batch mode (B >= 12) for FP8/BF16 dense projections on 16x64 BF16 NAX (!strict_rows_exact).
    bool             fp8_batch_nax = false;
    bool             collect = false;  // debug dumps (trunk Prompt only)
    bool             mtp = false;      // the MTP layer (QSA grouped by cache index, RoPE at c + 1)
    uint32_t         rows = 0;
    SequenceKVState* kv = nullptr;     // single-sequence modes
    Qwen4SlotState*  st = nullptr;
    uint32_t         pos0 = 0;         // cache index of row 0
    const BSlot*     bs = nullptr;     // Batch mode: rows slots
    BufferView       positions;        // I32 [3, RX] RoPE positions of row 0..
    bool             taps = false;     // P6: capture the drafter AttnNext taps of every row into sc.taps
    bool             capture_pre_mixer = false; // Phase D: also capture X_39 pre-mixer streams into sc.taps
    const TreePlan*  tree = nullptr;   // Phase D Stage D-3: branched/tree verify routing (null = linear)
    // P6T SoloSpec lossy draft pass (a tree16 Verify frame that is never committed): the adapter's LoRA deltas on rows
    // [lora_row0, rows) of q / k / v / o / gdn_qkv / gdn_z / gdn_out, its skip_layers bypassed, and (moe_shared_only)
    // the shared expert alone instead of the routed MoE. Never set on a frame whose rows are committed.
    bool                     draft_lossy = false;
    const Qwen4SoloSpecLora* lora = nullptr;
    uint32_t                 lora_row0 = 1;
    bool                     moe_shared_only = false;
    // R2 single-pass snapshot (Prompt mode): position strictly inside this pass whose recurrent state is checkpointed
    // into `snap` while the pass runs (0 = none; a checkpoint at the pass end is one blit after the last layer).
    StagedSnapshot*          snap = nullptr;
    uint32_t                 snap_pos = 0;
    // R2 batched verify (Mode::Verify, kv / st unset): row-independent kernels run over all rows, every stateful kernel
    // once per slot on its own <= 8 rows, exactly as that slot's solo linear verify dispatches it.
    const VSlot*             vs = nullptr;
    uint32_t                 n_vs = 0;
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

// ---- P6R: MTP draft distributions q_j = softmax(l_j / T) on the host (exact Mode B acceptance input) ----------------
// One draft row per GCD worker (dispatch_apply_f: no blocks, no allocation of ours, rows are independent). Each row runs
// the legacy single-threaded loop of spec_step VERBATIM (double max of l * (1 / T), double exp, sequential double sum,
// q = float(double(float(e)) * (1 / sum)); NaN -> 0; no finite max -> all 0), writing float(e) into q in place of the
// old [V] scratch -> bit-identical q for any row count / worker schedule (the fused and the unfused T > 0 paths share
// this helper, so their Mode B inputs are identical by construction).
// Stage 2 hook: Lane 2's GPU `Qwen4Kernels::sample_and_probs` writes the sampled ids AND these q rows in the draft /
// fused commit frame (zero CPU softmax); spec_step then skips this call (see `draft_qprobs()` in Impl).
struct DraftQprobsJob {
    const float* logits = nullptr;  // [rows, V]
    float*       q      = nullptr;  // [rows, V]
    uint32_t     V      = 0;
    double       inv_t  = 1.0;
};

void draft_qprobs_row(void* ctx, size_t j) {
    const DraftQprobsJob& job = *static_cast<const DraftQprobsJob*>(ctx);
    const uint32_t V = job.V;
    const double inv_t = job.inv_t;
    const float* l = job.logits + j * V;
    float* q = job.q + j * V;
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isnan(l[i])) mx = std::max(mx, double(l[i]) * inv_t);
    }
    const bool ok = std::isfinite(mx);
    double s = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        const double e = std::isnan(l[i]) || !ok ? 0.0 : std::exp(double(l[i]) * inv_t - mx);
        q[i] = static_cast<float>(e);
        s += e;
    }
    const double inv_s = s > 0.0 ? 1.0 / s : 0.0;
    for (uint32_t i = 0; i < V; ++i) q[i] = static_cast<float>(double(q[i]) * inv_s);
}

void compute_draft_qprobs_host(const float* logits, uint32_t rows, uint32_t V, float temperature, float* q) {
    if (rows == 0 || V == 0) return;
    DraftQprobsJob job{logits, q, V, 1.0 / double(temperature)};
    if (rows == 1) {
        draft_qprobs_row(&job, 0);
        return;
    }
    // Decode critical path (exec_mu held): the user-interactive global queue, one row per iteration.
    dispatch_apply_f(rows, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, &draft_qprobs_row);
}

// P6R Fast-Verify A8 BM=16 uses DqKernels::bm16_plan() / nax_a8_bm16_beneficial() directly (when !DYNAMO_NO_P6R_FV_A8).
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

Hash256 compute_build_fp(const BuildFpInputs& in) {
    format::Blake3Hasher h;
    const char tag[] = "dynamo.qwen4.build_fp";
    h.update(tag, sizeof(tag));
    // ---- M5 block: byte-identical to qwen4-v0.4.0 (field order, salts, model identity) ----
    const uint32_t fields[] = {kBuildFingerprintVersion, static_cast<uint32_t>(ModelFamily::Qwen4),
                               in.format_version, in.weight_tier, static_cast<uint32_t>(KVDtype::BF16),
                               in.pass_rows, in.page_tokens, in.bundle_flags, in.layout, kResumeGranularity,
                               static_cast<uint32_t>(in.m5_mode), in.nax_ready ? 1u : 0u};
    h.update(fields, sizeof(fields));
    auto salt = [&h](uint32_t v) { h.update(&v, sizeof(v)); };
    if (in.m4_nax) salt(0x4D344E41u);              // "M4NA"
    if (in.m5_nax_qsa) salt(0x4D354E41u);          // "M5NA"
    if (in.pass_rows > kMaxPassRowsM4) salt(0x4D355032u); // "M5P2"
    h.update(in.model_fp.data(), in.model_fp.size());
    h.update(in.json_sha.data(), in.json_sha.size());
    // ---- P6 salts: appended only when active (FP8 + default flags + non-DFlash2 spec => M5 fingerprint) ----
    if (in.fitq_container) {
        salt(kSaltP6FitqContainer);
        if (in.fitq_nax) salt(kSaltP6FitqNax);
        if (in.fitq_u8direct) salt(kSaltP6FitqU8Direct);
        if (in.a8_prefill) salt(kSaltP6A8);
        if (in.p6v_fitq != 0u) {
            salt(0x50365646u);  // "P6VF": P6V FITQ kernels that change prompt-pass numerics (mask)
            salt(in.p6v_fitq);
        }
    }
    if (in.dynamoq) {
        salt(kSaltP6DynamoQ);
        if (in.dq_no_nax) salt(kSaltP6DqNoNax);
        if (in.dq_no_i2_nax) {
            salt(kSaltP6DqNoNax);
            salt(2u);
        }
        if (in.dq_no_fused_wht) salt(kSaltP6DqNoFusedWht);
        if (in.dq_no_shared_rot) salt(kSaltP6DqNoSharedRot);
        if (in.dq_a8_prefill) salt(kSaltP6A8);
    }
    if (in.mtp_sidecar) {
        salt(kSaltP6MtpSidecar);
        h.update(in.sidecar_fp.data(), in.sidecar_fp.size());
    }
    if (in.p6_spec) {
        salt(kSaltP6Spec);
        salt(static_cast<uint32_t>(in.p6_mode));
        if (!in.df_warm) salt(kSaltP6DfNoWarm);
        if (!in.tap_fuse) salt(kSaltP6TapUnfused);
    }
    if (in.drafter_id) {
        salt(kSaltP6DrafterId);
        h.update(in.drafter_fp.data(), in.drafter_fp.size());
        salt(in.num_taps);
        for (uint32_t i = 0; i < in.num_taps && i < 8u; ++i) salt(in.tap_layers[i]);
        salt(in.tap_mode);
    }
    if (in.p6_nd16) salt(kSaltP6dNaxDraft16);
    if (in.p6_no_tree16) salt(kSaltP6dNoTree16);
    if (in.p6_no_tree_branch) salt(kSaltP6dNoTreeBranch);
    if (in.p6o_mtp_quant != 0u) {
        salt(0x50364F51u);  // "P6OQ": P6o MTP-layer weight compression (committed MTP KV / QSA rows change)
        salt(in.p6o_mtp_quant);
    }
    // P6Q A8 DynamoQ prefill (lossy activations: every resumed prompt row changes). Only ever set on DynamoQ bundles.
    if (in.p6q_a8_dense) salt(0x50365144u);  // "P6QD"
    if (in.p6q_a8_moe) salt(0x5036514Du);    // "P6QM"
    if (in.p6w_a8_moe_gu) salt(0x50365747u); // "P6WG"
    return h.finalize();
}

const char* qwen4_spec_mode_name(SpecMode m) noexcept {
    switch (m) {
        case SpecMode::Off:           return "off";
        case SpecMode::SuffixOnly:    return "suffix";
        case SpecMode::DSpark:        return "dspark";
        case SpecMode::Cascade:       return "cascade";
        case SpecMode::Mtp:           return "mtp";
        case SpecMode::DFlash2:       return "dflash2";
        case SpecMode::SuffixDFlash2: return "suffix+dflash2";
        case SpecMode::SuffixMtp:     return "suffix+mtp";
        case SpecMode::NaxDraft16:    return "nax-draft16";
        case SpecMode::SoloSpec:      return "solospec";
    }
    return "off";
}

uint32_t qwen4_next_adaptive_k(uint32_t cur, uint32_t proposed, uint32_t accepted, uint32_t kmax, bool fast_ramp,
                               uint32_t step_up) noexcept {
    kmax = std::max<uint32_t>(kmax, 1u);
    cur = std::clamp<uint32_t>(cur, 1u, kmax);
    accepted = std::min(accepted, proposed);
    if (!fast_ramp) {
        // M3..P6Q rule, verbatim (strict_rows_exact / DYNAMO_NO_P6R_SPEC_R16=1).
        if (accepted == proposed) return std::min<uint32_t>(cur + 1u, kmax);
        if (2u * accepted < proposed) return std::max<uint32_t>(cur - 1u, 1u);
        return cur;
    }
    step_up = std::clamp<uint32_t>(step_up, 1u, 4u);
    if (accepted == proposed) return std::min<uint32_t>(cur + step_up, kmax);  // full accept: ramp fast
    if (2u * accepted < proposed) {
        // Low acceptance: drop to max(accepted + 2, cur / 2) (zero accepted halves: 15 -> 7 -> 3 -> 2 -> 1), always
        // below cur. Monotone in `accepted`.
        const uint32_t target = std::max<uint32_t>(accepted + 2u, cur / 2u);
        return std::clamp<uint32_t>(std::min<uint32_t>(cur - 1u, target), 1u, kmax);
    }
    return cur;
}

namespace {
// M5 Max silicon verify-frame cost (ms) of an R-row ND16 verify, indexed by R (R = drafts + 1). Shared by the adaptive-k
// picker and the P6T LiteTree R* objective (when the bundle's /litetree policy carries no calibrated ver_ms).
constexpr float kNd16VerMs[kMaxTreeRows + 1] = {
    0.0f,  0.0f,  12.4f, 13.8f, 15.2f, 17.0f, 19.1f, 20.8f, 22.2f,
    25.7f, 27.1f, 28.2f, 29.2f, 30.8f, 32.3f, 33.8f, 35.3f,
};
// FITQ (P6V Wave 3: FitqGemvP6v rows-exact R <= 3, FitqNaxP6vKernels Fast-Verify plan R >= 4, FitqMoeP6v expert-grouped
// verify R >= 2) verify-frame cost (ms) by R; the adaptive-k picker / LiteTree R* objective use it on FITQ bundles so the
// chosen k tracks the FITQ verify curve instead of the DynamoQ one. Measured (35B FITQ-5.00bpw, nax-draft-16 v2, M5 Max,
// DYNAMO_QW4_PROFILE=2 nd16_ver_R total_gpu, fleetq #20285): R = 2 17.16, 4 19.40, 5 22.31, 6 25.96, 7 28.40, 8 29.07 ms;
// R = 3 linearly interpolated; R = 9..16 extrapolated from R = 8 with the DynamoQ table's per-row increments scaled by
// 29.07 / 22.2.
constexpr float kNd16VerMsFitq[kMaxTreeRows + 1] = {
    0.0f,  0.0f,  17.2f, 18.3f, 19.4f, 22.3f, 26.0f, 28.4f, 29.1f,
    33.7f, 35.5f, 36.9f, 38.2f, 40.3f, 42.3f, 44.3f, 46.2f,
};
} // namespace

const float* qwen4_nd16_ver_ms(bool fitq) noexcept { return fitq ? kNd16VerMsFitq : kNd16VerMs; }

uint32_t qwen4_nd16_pick_adaptive_k(const float* top_probs_2col, uint32_t block_size, uint32_t cap_k,
                                    uint32_t min_k, const float* ver_ms_in) {
    if (cap_k == 0u || block_size < 2u) return 0u;
    const uint32_t hi = std::min<uint32_t>({cap_k, block_size - 1u, kMaxTreeRows - 1u});
    const uint32_t lo = std::clamp<uint32_t>(min_k, 1u, cap_k);
    if (hi <= lo) return hi;

    static constexpr float kFixedMs = 2.0f;
    const float* ver_ms = ver_ms_in != nullptr ? ver_ms_in : kNd16VerMs;

    float p_cum = 1.0f;
    float e_tok = 1.0f;
    float best_rate = -1.0f;
    uint32_t best_k = lo;
    for (uint32_t k = 1u; k <= hi; ++k) {
        const float raw = (top_probs_2col != nullptr) ? top_probs_2col[(k - 1u) * 2u] : 0.0f;
        const float p = std::isfinite(raw) ? std::clamp(raw, 0.0f, 1.0f) : 0.0f;
        p_cum *= p;
        e_tok += p_cum;
        if (k >= lo) {
            const float rate = e_tok / (kFixedMs + ver_ms[k + 1u]);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
    }
    return best_k;
}

namespace {

Status build_nd16_tree_with_branches(int32_t t0, const int32_t* tids, uint32_t R_budget,
                                     const std::vector<uint32_t>& branch_rows, TreePlan* out_plan) {
    if (branch_rows.empty()) {
        int32_t lin[kMaxTreeRows] = {};
        lin[0] = t0;
        for (uint32_t d = 0u; d + 1u < R_budget; ++d) lin[d + 1u] = tids[size_t(d) * 2u + 0u];
        return build_tree_plan_linear(lin, R_budget, out_plan);
    }
    struct TempNode {
        int32_t tok = 0;
        int32_t c0  = -1;
        int32_t c1  = -1;
    };
    std::array<TempNode, kMaxTreeRows> nodes{};
    nodes[0].tok = t0;
    uint32_t total = 1u;
    const uint32_t trunk_drafts = R_budget - 1u - static_cast<uint32_t>(branch_rows.size());
    int32_t trunk_node[kMaxTreeRows] = {};
    trunk_node[0] = 0;
    for (uint32_t d = 0u; d < trunk_drafts; ++d) {
        const int32_t cid = static_cast<int32_t>(total++);
        nodes[cid].tok = tids[size_t(d) * 2u + 0u];
        nodes[trunk_node[d]].c0 = cid;
        trunk_node[d + 1u] = cid;
    }
    for (uint32_t r : branch_rows) {
        if (r >= trunk_drafts || total >= R_budget) continue;
        const int32_t alt_id = static_cast<int32_t>(total++);
        nodes[alt_id].tok = tids[size_t(r) * 2u + 1u];
        nodes[trunk_node[r]].c1 = alt_id;
    }
    int32_t out_toks[kMaxTreeRows] = {};
    int8_t out_parents[kMaxTreeRows] = {};
    uint32_t out_idx = 0u;
    auto emit = [&](auto& self, int32_t u, int8_t p_out) -> void {
        const int32_t cur = static_cast<int32_t>(out_idx++);
        out_toks[cur] = nodes[u].tok;
        out_parents[cur] = p_out;
        if (nodes[u].c0 >= 0) self(self, nodes[u].c0, static_cast<int8_t>(cur));
        if (nodes[u].c1 >= 0) self(self, nodes[u].c1, static_cast<int8_t>(cur));
    };
    emit(emit, 0, int8_t(-1));
    return build_tree_plan_branched(out_toks, out_parents, out_idx, out_plan);
}

} // namespace

Status qwen4_nd16_build_greedy_plan(int32_t t0, const int32_t* tids, const float* tprobs, uint32_t k_star,
                                    uint32_t max_br, float branch_thresh, TreePlan* out_plan) {
    if (tids == nullptr || tprobs == nullptr || out_plan == nullptr || k_star == 0u || k_star >= kMaxTreeRows) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_nd16_build_greedy_plan: invalid arguments");
    }
    const uint32_t R_budget = k_star + 1u;
    const uint32_t branch_cap = std::min(max_br, kMaxTreeBranchPoints);
    const bool early_only = k_star <= 7u;
    const float eff_thresh = early_only ? std::max(branch_thresh, 0.28f) : branch_thresh;
    std::vector<uint32_t> branch_rows;
    if (branch_cap > 0u && R_budget >= 3u) {
        branch_rows.reserve(branch_cap);
        const uint32_t r_end = early_only ? std::min<uint32_t>(3u, R_budget - 1u) : (R_budget - 1u);
        for (uint32_t r = 0u; r < r_end && branch_rows.size() < branch_cap; ++r) {
            const int32_t id0 = tids[size_t(r) * 2u + 0u];
            const int32_t id1 = tids[size_t(r) * 2u + 1u];
            const float   p1  = tprobs[size_t(r) * 2u + 1u];
            const uint32_t next_trunk = R_budget - 1u - static_cast<uint32_t>(branch_rows.size() + 1u);
            if (id1 != id0 && p1 >= eff_thresh && r < next_trunk) {
                branch_rows.push_back(r);
            }
        }
    }
    return build_nd16_tree_with_branches(t0, tids, R_budget, branch_rows, out_plan);
}

SpecResolution resolve_spec_mode(const SpecResolveInputs& in) {
    SpecResolution r{};
    const bool sfx = in.suffix_enabled, df = in.drafter_available, mtp = in.mtp_available;
    auto best_p6 = [&]() -> SpecMode {
        if (sfx && df) return SpecMode::SuffixDFlash2;
        if (df) return SpecMode::DFlash2;
        if (sfx) return SpecMode::SuffixOnly;
        return SpecMode::Off;
    };
    switch (in.requested) {
        case SpecMode::Off:
            r.effective = SpecMode::Off;
            break;
        case SpecMode::Mtp:
            if (mtp) {
                r.effective = SpecMode::Mtp;
            } else if (in.fitq_container) {
                // §2.4.6: FITQ ships no MTP => suffix+dflash2 when a drafter is configured, else off (one warning).
                r.effective = df ? (sfx ? SpecMode::SuffixDFlash2 : SpecMode::DFlash2) : SpecMode::Off;
                r.warn = true;
                r.message = std::string("qwen4: --spec mtp on a FITQ bundle without a matching --mtp-sidecar; using ") +
                            (r.effective == SpecMode::Off ? "off" : (sfx ? "suffix+dflash2" : "dflash2"));
            } else {
                r.effective = SpecMode::Off; // M5: an MTP-less FP8 bundle silently runs Off
            }
            break;
        case SpecMode::SuffixOnly:
            r.effective = sfx ? SpecMode::SuffixOnly : SpecMode::Off;
            break;
        case SpecMode::DFlash2:
            r.effective = df ? SpecMode::DFlash2 : (sfx ? SpecMode::SuffixOnly : SpecMode::Off);
            if (!df) {
                r.warn = true;
                r.message = "qwen4: --spec dflash2 without a usable --draft-model (or DYNAMO_NO_P6B_DFLASH2=1)";
            }
            break;
        case SpecMode::SuffixDFlash2:
            r.effective = best_p6();
            if (!df) {
                r.warn = true;
                r.message = "qwen4: --spec suffix+dflash2 without a usable --draft-model (or DYNAMO_NO_P6B_DFLASH2=1)";
            }
            break;
        case SpecMode::SuffixMtp:
            // Suffix drafts ride the MTP verify path (the MTP chain still warms its cache every step).
            r.effective = mtp ? SpecMode::Mtp : (in.fitq_container ? best_p6() : (sfx ? SpecMode::SuffixOnly : SpecMode::Off));
            if (mtp && sfx) r.effective = SpecMode::SuffixMtp;
            break;
        case SpecMode::Cascade:
            // Inkling default; for Qwen4 it means "the best available cascade" only when a drafter is configured,
            // otherwise the M5 behaviour (Off) is kept bit-for-bit.
            r.effective = df ? best_p6() : SpecMode::Off;
            break;
        case SpecMode::NaxDraft16:
            r.effective = df ? SpecMode::NaxDraft16 : (sfx ? SpecMode::SuffixOnly : SpecMode::Off);
            if (!df) {
                r.warn = true;
                r.message = "qwen4: --spec nax-draft-16 without a usable --draft-model";
            }
            break;
        case SpecMode::SoloSpec:
            // P6T: self-speculative LoRA drafting needs a paired SoloSpec adapter (--draft-model); the drafter tier is
            // the target itself, so no suffix tier rides along (drafter_available = adapter given && !rolled back).
            r.effective = df ? SpecMode::SoloSpec : (sfx ? SpecMode::SuffixOnly : SpecMode::Off);
            if (!df) {
                r.warn = true;
                r.message = "qwen4: --spec solospec without a usable --draft-model adapter (or DYNAMO_NO_P6T_SOLOSPEC=1)";
            }
            break;
        default:
            r.effective = SpecMode::Off;
            break;
    }
    return r;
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
    Qwen4NaxKernels                     nax;     // declared after dev => destroyed before the MetalDevice
    FitqKernels                         fq;      // P6 FITQ kernels (initialised for FITQ bundles only)
    bool                                fitq = false;
    // ---- P6V FITQ wiring (FITQ bundles only; switches = FitqOpts::p6v_* && pipelines resolved, decided in create) --------
    //   p6v_dense_dec : STRICT rot_out = 128 dense GEMV (+ fused HcWrite) and the plain8 lm_head (fused greedy argmax /
    //                   FP32 logits) on FitqGemvP6v (rows-exact R = 1..8; 8-row chunks beyond)
    //   p6v_moe_dec   : routed-MoE decode / verify on FitqMoeP6v (gu_k4 | gu_k1 mirroring moe_decode_fast's split, 0-bit)
    //                   with the shared expert * sigmoid(sh_gate) + HcWrite fused into its combine
    //   p6v_moe_pf    : routed-MoE NAX prefill on FitqMoePrefillP6v (unified mixed-code tiles) + qw4 moe_combine_inv
    //   p6v_dense_nax : dense NAX projections (prompt passes, Fast-Verify R >= 4) routed by kFitqNaxP6vPlan (Stg / Dev
    //                   tiles with fused HcWrite; Gemv / Base cells keep the rows-exact / pre-P6V chains), plus the BM=16
    //                   plain8 lm_head argmax (kFitqNaxP6vLmPlan, R >= 6) in Fast-Verify frames. A8 never (not in plan).
    //   p6v_fv        : FITQ Fast-Verify frames (needs p6v_dense_nax; !strict_rows_exact; DYNAMO_NO_P6Q_FAST_VERIFY too)
    FitqGemvP6v                         fq_p6v_dec;
    FitqMoeP6v                          fq_p6v_moe;
    FitqMoePrefillP6v                   fq_p6v_pf;
    FitqNaxP6vKernels                   fq_p6v_nax;
    bool p6v_dense_dec = false, p6v_moe_dec = false, p6v_moe_pf = false, p6v_dense_nax = false, p6v_fv = false;
    // ---- P6V Wave 3 (FITQ only) ----------------------------------------------------------------------------------------
    //   p6v_moe_pf_split_gu  : DYNAMO_P6V_FITQ_MOE_PF_SPLIT_GU=1 -> FitqMoePrefillP6v gate_up keeps the two-op split
    //                          activation rA(x') + rA(x' - rA(x')) (Wave 2 numerics); default false = single bfloat op
    //                          (salted into build_fp: kP6vFpMoePfNoSplitGu)
    //   no_p6v_fitq_nd16_ext : DYNAMO_NO_P6V_FITQ_ND16_EXT=1 -> no LiteTree / Prediction Carry over the FITQ int8row embed
    bool p6v_moe_pf_split_gu = false, no_p6v_fitq_nd16_ext = false;
    uint32_t p6v_ws_next = 0, p6v_ws_live = 0;  // FitqGemvP6v workspace ring cursor / slots used since the last barrier
    bool p6v_wdec_live = false;                 // the decode-once scratch is read by a GEMM encoded since the last barrier
    std::atomic<uint64_t> c_p6v_dense_dec{0}, c_p6v_hc_fused{0}, c_p6v_lm_argmax{0}, c_p6v_lm_logits{0};
    std::atomic<uint64_t> c_p6v_dense_nax{0}, c_p6v_nax_hc_fused{0}, c_p6v_lm_nax{0}, c_p6v_moe_dec{0}, c_p6v_moe_pf{0};
    std::atomic<uint64_t> c_p6v_fv_frames{0};
    DqKernels                           dq;      // P6 Phase C DynamoQ kernels (initialised for DynamoQ bundles only)
    bool                                dynamoq = false;
    bool                                no_dq_shared_rot = false;  // DYNAMO_NO_P6C_DQ_SHARED_ROT=1
    bool                                no_p6e_schedule = false;   // DYNAMO_NO_P6E_SCHEDULE=1
    bool                                no_p6e_dq_hc_fuse = false; // DYNAMO_NO_P6E_DQ_HC_FUSE=1
    bool                                no_p6e_fused_wht = false;  // DYNAMO_NO_P6E_FUSED_WHT=1
    bool                                no_p6e_moe_fused_dn = false; // DYNAMO_NO_P6E_MOE_FUSED_DN=1
    bool                                p6f_dq_head_screen = false;  // opt-in DYNAMO_P6F_DQ_HEAD_SCREEN=1 (default OFF)
    bool                                dq_screen_ok = false;        // DynamoQ Q4-g64 exact HeadScreen ready
    bool                                q4_rotated = false;        // Q4 draft head quantised from the rotated INT8 head
    bool                                dq_moe_nax_ready = false;  // qw4_dq_moe_prefill_nax pipelines resolved
    bool                                dq_has_i2_nax = false;     // dyn_dq_gemm_nax_i2 present (metal4.1 build)
    std::atomic<uint64_t>               c_dq_moe_nax{0}, c_dq_moe_strict{0};
    std::unique_ptr<Qwen4Weights>       w;
    std::unique_ptr<Qwen4StateCodec>    codec;   // must outlive mgr (declared first => destroyed last)
    std::unique_ptr<KVCacheManager>     mgr;
    std::vector<std::unique_ptr<Qwen4SlotState>> states;
    std::vector<MetalBuffer>            runtime_buffers; // wired scratch / slot state (runtime shards 20..23)
    uint32_t next_state = 0;
    uint32_t R    = 0;      // pass rows (multiple of 64)
    uint32_t RX   = 0;      // scratch rows (R + 8: MTP warm passes carry one extra row)
    uint32_t NP   = 0;      // paged full-attention layers (num_full + 1 with MTP)
    uint32_t pt   = 0;      // page tokens
    uint32_t Gcap = 0;      // QSA group capacity
    uint32_t V = 0, D = 0, W = 0, HC = 0;
    uint32_t kmax = kMaxSpecK;
    uint64_t scratch_bytes = 0;
    float    e4m3_lut[256]{};

    // ---- M3 switches (rollback flags read once in create; runtime A/B flags via set_runtime_ab_flags) -------
    bool no_nax = false, no_batch = false, no_screen = false, no_mtp = false;
    bool nax_ready = false;        // NAX pipelines resolved
    bool nax_attn_ok = false;      // head_dim 256 && page_tokens % 32 == 0
    bool screen_ok = false;        // HeadScreen operand quantised (d in {512, 1024, 2048})
    bool mtp_active = false;       // spec == Mtp, bundle carries the MTP module, not rolled back
    std::atomic<bool>  nax_on{true};       // test toggle (debug_set_nax_enabled)
    std::atomic<bool>  rt_spec{true};
    std::atomic<bool>  rt_screen{true};
    std::atomic<float> rt_cut{-1.0f};
    std::atomic<uint32_t> max_batch_seen{0};
    // ---- M4 rollback flags (AGENTS.md §7, read once in create) ---------------------------------------------
    //   no_m4_nax_all    : DYNAMO_NO_M4_NAX_ALL=1    -> M3 prompt coverage (IEEE hc_read / PLE proj / MTP layer)
    //   no_m4_fast_mtp   : DYNAMO_NO_M4_FAST_MTP=1   -> M3 MTP drafts (full lm_head) + unfused commit frame
    //   no_m4_batch_conv : DYNAMO_NO_M4_BATCH_CONV=1 -> M3 per-slot conv / KV append loops in decode_batch
    bool no_m4_nax_all = false, no_m4_fast_mtp = false, no_m4_batch_conv = false;
    std::atomic<uint64_t> c_nax_m4{0}, c_batch_conv{0}, c_screened{0}, c_fused{0}, c_cache_hit{0}, c_cache_miss{0};
    // ---- M5 rollback flags (AGENTS.md §7, read once in create) ---------------------------------------------
    //   no_m5_pass2048       : DYNAMO_NO_M5_PASS2048=1       -> pass rows capped at 1024 (M4 kMaxPassRows)
    //   no_m5_nax_qsa        : DYNAMO_NO_M5_NAX_QSA=1        -> sparse prefill QSA scores on the IEEE qsa_score
    //   no_m5_ple_opt        : DYNAMO_NO_M5_PLE_OPT=1        -> synchronous 1-thread PLE gather, per-element LUT math
    //   no_m5_batch_screen   : DYNAMO_NO_M5_BATCH_SCREEN=1   -> BF16 lm_head for R >= 2, no prompt-end HeadScreen
    //   no_m5_mtp_q4_head    : DYNAMO_NO_M5_MTP_Q4_HEAD=1    -> FP8 HeadScreen / BF16 lm_head MTP drafts
    //   no_m5_fuse_norm_rope : DYNAMO_NO_M5_FUSE_NORM_ROPE=1 -> separate rmsnorm + rope64 in encode_attn
    //   no_m5_replay_all     : DYNAMO_NO_M5_REPLAY_ALL=1     -> per-layer commit replay / per-slot QSA key updates
    bool no_m5_pass2048 = false, no_m5_nax_qsa = false, no_m5_ple_opt = false, no_m5_batch_screen = false;
    bool no_m5_mtp_q4_head = false, no_m5_fuse_norm_rope = false, no_m5_replay_all = false;
    // Wave 10 opt-in: 4096-row prompt passes (half the routed-expert weight sweeps per 4K, larger pass scratch).
    bool w10_pass4k = false;  // DYNAMO_QW4_W10_PASS4K=1 && !DYNAMO_NO_QW4_W10_PASS4K=1
    bool no_p6g_moe_opt = false;   // DYNAMO_NO_P6G_MOE_OPT=1 -> rollback Phase G MoE optimizations
    // ---- P6i rollback flags (AGENTS.md §7, read once in create) -----------------------------------------------
    //   no_p6i_batch_nax : DYNAMO_NO_P6I_BATCH_NAX=1 -> decode_batch stays on the rows-exact GEMV (never BM=16 NAX)
    //   no_p6i_ple_batch : DYNAMO_NO_P6I_PLE_BATCH=1 -> decode_batch gathers the PLE rows serially per slot
    //   no_p6i_df_fuse   : DYNAMO_NO_P6I_DF_FUSE=1   -> DFlash2 next-draft frame is never fused into the commit frame
    bool no_p6i_batch_nax = false, no_p6i_ple_batch = false, no_p6i_df_fuse = false;
    bool no_p6i_gdn_conv_fuse = false, no_p6i_df_top16 = false, p6i_q2_draft = false;
    bool no_p6j_batch_lm_nax = false, p6j_fp8_batch_nax = false;
    bool p6j_sh_batch_nax = false, no_p6j_hc_mix_wht = false;
    // ---- P6k rollback flags (AGENTS.md §7, read once in create) -----------------------------------------------
    //   no_p6k_prefill_drain : DYNAMO_NO_P6K_PREFILL_DRAIN=1 -> one prefill_step of ONE prefilling request per tick
    //   no_p6k_min_snap      : DYNAMO_NO_P6K_MIN_SNAP=1      -> capture a snapshot for every P >= 64 (even 65..127)
    bool no_p6k_prefill_drain = false, no_p6k_min_snap = false;
    // ---- Round 2 / Round 3 (latched once in create) ----
    //   no_q4_r2_snap : DYNAMO_NO_Q4_R2_SINGLE_PASS_SNAP=1 -> split the prompt at floor64(P), capture before token 0
    //   no_q4_r2_batch_spec : DYNAMO_NO_Q4_R2_BATCH_SPEC=1  -> 2..4 decoding requests always take decode_batch
    //   no_q4_r2_batch_spec_nax : DYNAMO_NO_Q4_R2_BATCH_SPEC_NAX=1 -> rollback Fast-Verify NAX in batched verify
    //   no_q4_r2_busy_chunk : DYNAMO_NO_Q4_R2_BUSY_CHUNK=1  -> cfg.busy_chunk uncapped while others decode
    //   no_q4_r3_busy_chunk : DYNAMO_NO_Q4_R3_BUSY_CHUNK=1  -> restore Round 2 512-row busy_chunk cap
    //   no_q4_c2r2_busy2k   : DYNAMO_NO_Q4_C2R2_BUSY2K=1     -> 1024-row last straggler, no burst decode hold
    //   no_q4_r2_morph      : DYNAMO_NO_Q4_R2_MORPH_SPEC=1  -> ND16 cascade keeps the suffix automaton
    //   no_q4_r3_batch_nd16 : DYNAMO_NO_Q4_R3_BATCH_ND16=1  -> rollback multi-slot batched ND16 encode_block_batch
    //   q4_r2_batch_spec_nax: default ON when !strict_rows_exact && !no_q4_r2_batch_spec && !no_q4_r2_batch_spec_nax
    bool q4_r2_batch_spec_nax = false;
    bool no_q4_r2_snap = false, no_q4_r2_batch_spec = false, no_q4_r2_batch_spec_nax = false;
    bool no_q4_r2_busy_chunk = false, no_q4_r2_morph = false;
    bool no_q4_c2r2_busy2k = false;
    bool no_q4_r3_batch_nd16 = false, no_q4_r3_busy_chunk = false;
    Qwen4SpecGate bs_gate;                                   // worker thread (exec_mu)
    armature::cache::VerifyLatencyCurve bs_curve, solo_curve; // batched step (measured) / solo verify (silicon table)
    armature::cache::DraftLatencyEma    nd16_draft_ema;      // EMA of one ND16 block draft frame
    armature::cache::DraftPlannerScratch bs_planner_scratch; // persistent zero-alloc scratch for batch_spec_step
    armature::cache::BatchedDraftPlan    bs_plan;            // persistent zero-alloc output plan for batch_spec_step
    std::atomic<bool>     morph_force_graft{false};          // test hook: no bypass, always graft the longest branch
    std::atomic<uint32_t> bs_force_k{0};                     // test hook: bypass the gate + planner, draft up to k
    std::shared_ptr<const armature::cache::MorphVocabTable>         morph_vocab;
    std::shared_ptr<armature::cache::MorphSessionCorpus>            morph_corpus;
    std::vector<std::unique_ptr<armature::cache::MorphSpecDrafter>> morph;  // one per slot state
    std::atomic<uint64_t> c_r2_checkpoints{0}, c_r2_deferred{0};
    std::atomic<uint64_t> c_r2_bs_steps{0}, c_r2_bs_rows{0}, c_r2_bs_drafted{0}, c_r2_bs_accepted{0}, c_r2_bs_closed{0};
    std::atomic<uint64_t> c_r2_morph_bypass{0}, c_r2_morph_grafts{0};
    std::atomic<uint64_t> c_r3_batch_nd16_calls{0}, c_r3_batch_nd16_slots{0};
    // ---- P6L rollback flags (qwen4-v1.5.0) ------------------------------------------------------------------
    bool no_p6l_mtp_opt = false;
    bool no_p6l_qsa_bq32 = false;
    bool no_p6l_qsa_bq2g8 = false;
    bool no_p6l_qsa_opt = false;
    bool no_p6l_hc_batch_nax = false;
    // ---- P6m rollback flags (qwen4-v1.6.0) ------------------------------------------------------------------
    bool no_p6m_mtp_shortlist = false;
    uint32_t p6m_mtp_shortlist_v = 0u; // opt-in (DYNAMO_P6M_MTP_SHORTLIST_V); default 0 (32K/64K lost -12.1%/-2.84% on 35B)
    bool no_p6m_sh_gu_mixed_scale = false;
    bool no_p6m_router_nax = false;
    bool p6m_router_nax_dq = false;
    bool no_p6m_moe_verify_opt = false;
    bool no_p6m_lm_argmax_r8 = false;
    bool q4_shortlist_ok = false;
    uint32_t q4_shortlist_v = 0u;
    // ---- P6n rollback flags (qwen4-v1.7.0) ------------------------------------------------------------------
    //   no_p6n_q1_draft    : DYNAMO_NO_P6N_Q1_DRAFT=1    -> full-vocab Q4-g64 MTP draft head (no Q1 coarse screen)
    //   p6n_q1_top1        : DYNAMO_P6N_Q1_TOP1=1        -> Q1 top-1 / 256-row block instead of top-2 / 128-row
    //   no_p6n_mtp_fc_fuse : DYNAMO_NO_P6N_MTP_FC_FUSE=1 -> 2 x GEMV + hc_write MTP input projection
    //   no_p6n_router_gemm : DYNAMO_NO_P6N_ROUTER_GEMM=1 -> rows >= 16 router logits on the 16-row-tile GEMV
    bool no_p6n_q1_draft = false, p6n_q1_top1 = false, no_p6n_mtp_fc_fuse = false, no_p6n_router_gemm = false;
    bool q1_draft_ok = false;      // P6n: Q1-g64 coarse screen + in-place Q4 rerank MTP draft head (init_head_screen)
    bool q1_rotated  = false;      // P6n: Q1 (and its Q4 rerank table) in the DynamoQ σ_lm rotated basis
    std::atomic<uint64_t> c_q1_drafts{0}, c_mtp_fc_fused{0}, c_router_gemm{0};
    // ---- P6o (qwen4-v1.8.0 wiring) ----------------------------------------------------------------------------------
    //   no_p6o_hc_nax     : DYNAMO_NO_P6O_HC_NAX=1     -> 6-dispatch NAX HcRead chain (also Qwen4NaxOpts::p6o_hc_nax)
    //   p6o_hc_batch_min  : DYNAMO_P6O_HC_BATCH_MIN    -> decode_batch NAX HcRead from B >= this (1..64, default 12;
    //                                                   the P6L 12 whenever the fused HcRead is rolled back)
    //   p6o_batch_moe_nax : DYNAMO_P6O_BATCH_MOE_NAX=1 -> opt-in: decode_batch B >= 12 DynamoQ MoE on the grouped NAX
    //                                                   MoE (tolerance-equal; never under strict_rows_exact)
    // MOE_SCAN / LM_HEAD_ARGMAX / MOE_GU_WHT live in Qwen4KernelOpts, DQ_GEMV_TGX in DqOpts, HC_SPLITK in Qwen4NaxOpts.
    bool no_p6o_hc_nax = false, p6o_batch_moe_nax = false;
    uint32_t p6o_hc_batch_min = 9u;  // P6W: lowered 12 -> 9 to eliminate +4.1 ms dec_9..11 cliff (rollback =12)
    static constexpr uint32_t kP6oBatchMoeNaxMinRows = 12u;
    std::atomic<uint64_t> c_p6o_hc_nax{0}, c_p6o_moe_scan{0}, c_p6o_lm_argmax{0}, c_p6o_gu_wht{0};
    std::atomic<uint64_t> c_p6o_batch_moe_nax{0}, c_p6o_dq_gemv{0};
    // ---- P6o MTP draft head (Stage 3, DYNAMO_NO_P6O_MTP_QUANT=1 master rollback) --------------------------------
    //   no_p6o_mtp_quant : DYNAMO_NO_P6O_MTP_QUANT=1 -> every P6O MTP change off: the P6N Q1 chain through
    //                      Qwen4Kernels::head_q1_rerank_argmax (HEAD code path) and the bundle's MTP weights. Overrides
    //                      every DYNAMO_P6O_Q1_* / DYNAMO_P6O_MTP_* knob below.
    //   p6o_q1           : the P6O Q1 -> Q4 pick (fused in-threadgroup Q4 rerank, qw4_head_q1_rr_p6o_*). Default:
    //                      128-row blocks, top-4 reranked rows per block, ONE Q1 scale per row (63.6 + 0.5 MB streamed
    //                      vs 63.6 + 15.9 MB; 35B shadow 99.69% vs P6N 98.96% agreement with the full Q4 head).
    //                      DYNAMO_P6O_Q1_BLOCK_ROWS 128|256|512, DYNAMO_P6O_Q1_TOPK 2|4|8 (reranked rows per block; the
    //                      instantiated (block, topk, scale) combos are listed in kP6oQ1Combos),
    //                      DYNAMO_P6O_Q1_SCALE 64|128|0 (Q1 scale columns; 0 = one scale per row), DYNAMO_P6O_Q1_FUSED=0
    //                      (unfused P6N-shaped chain: top-2, per-64 scales),
    //                      DYNAMO_P6O_Q1_TOP_BLOCKS=N (clamped 8..64): Q4 rerank budget in 128-row units -> the per-row
    //                      scale top-4 config with the most reranked rows <= 128 N (V = 248320: N >= 61 -> 128-row
    //                      blocks (7760 rows), 31..60 -> 256 (3880), <= 30 -> 512 (1940)); BLOCK_ROWS / TOPK override it.
    //                      (There is no "top 256 blocks x 128 rows" rerank: P6N reranks 2 rows per 128-row block.)
    //                      DYNAMO_P6O_Q1_SHADOW=1 (audit: every pick also runs the full Q4 head + each candidate config and
    //                      counts agreement; printed at teardown, never for timing runs).
    struct P6oQ1Cfg {
        uint32_t block = 128u, topk = 4u, sg = 0u;
        bool     fused = true;
    };
    bool no_p6o_mtp_quant = false, p6o_q1_shadow = false, p6o_q1_on = false;
    P6oQ1Cfg p6o_q1{};
    static constexpr uint32_t kP6oShadowMax = 12u;       // candidate configs audited per pick (+ the live pick)
    std::vector<P6oQ1Cfg> p6o_sh_cfgs;                  // shadow configs (index 0 = the P6N wrapper)
    std::vector<std::string> p6o_sh_names;
    MetalPipeline p_q1_prep, p_q4_s2, p_q4_rr_s1, p_q1_s128, p_q1_srow, p_p6o_sh_cmp;
    struct P6oQ1Pipe {
        P6oQ1Cfg      cfg;
        MetalPipeline pipe;
    };
    std::vector<P6oQ1Pipe> p_q1_rr;                     // fused stage 1 + rerank, one per instantiated combo
    const MetalPipeline* p_q1_rr_live = nullptr;        // the live config's pipeline (resolved once)
    MetalPipeline p_q1_s1[2];                           // unfused top-2 stage 1 [block 128|256]
    std::atomic<uint64_t> c_p6o_q1{0}, c_p6o_sh_picks{0};
    // ---- P6o MTP-layer startup weight compression (DynamoQ bundles; draft-only weights, T = 0 output unchanged) -----
    //   DYNAMO_P6O_MTP_FC   0 off (default) | 1 auto (D >= kP6oMtpFcMinD) | 2 force: fc_embedding / fc_hidden BF16 ->
    //                       WHT-128 INT8 g128 (seeded σ), run as DQ GEMV + hc_write instead of the fused BF16
    //                       qw4_mtp_fc_hc_write. OPT-IN LOSER (35B DynamoQ ABBA fleetq #18275: -0.73% tok/s, accept
    //                       1.866 -> 1.840; mtp_emb_fc 88.5 -> 85.7 us/call).
    //   DYNAMO_P6O_MTP_ATTN 0 (default) | 1: self_attn q_proj / o_proj WHT-INT8 -> WHT-INT4 g128 in the SAME rotated basis
    //                       (σ, rot, act group unchanged; packer RTN clip grid). OPT-IN LOSER (#18275: -0.33% tok/s, accept
    //                       1.866 -> 1.860; attn_proj + attn_o 77.0 -> 71.9 us/call). Converted once on the GPU at create
    //                       (no repacking); the bundle's BF16 / INT8 originals stay wired (bandwidth, not memory, saved).
    //   Both off under DYNAMO_NO_P6O_MTP_QUANT=1. The applied mask salts the build fingerprint ("P6OQ"): the committed MTP
    //   KV / QSA rows in snapshots depend on the MTP weights.
    static constexpr uint32_t kP6oMtpFc = 1u, kP6oMtpAttn = 2u, kP6oMtpFcMinD = 1024u;
    uint32_t p6o_mtp_want_fc = 0u, p6o_mtp_want_attn = 0u, p6o_mtp_mask = 0u;
    bool p6o_mtp_pipes = false;
    MetalPipeline p_p6o_requant_i4, p_p6o_quant_i8;
    LayerWeights p6o_mtp_layer;              // MTP layer views with the converted q / o (kP6oMtpAttn)
    DqLin p6o_fc_e, p6o_fc_h;                // converted fc projections (kP6oMtpFc)
    uint64_t p6o_mtp_bytes = 0;              // wired bytes added by the conversion
    std::atomic<uint64_t> c_p6o_mtp_fc{0}, c_p6o_mtp_layer{0};
    // ---- P6p (Wave 1 Phase P wiring; every path 0-bit vs its rollback) -------------------------------------------
    //   no_p6p_moe_str     : DYNAMO_NO_P6P_MOE_STR=1     -> both STRICT MoE P6P paths off (== _GU=1 + _DC=1)
    //   no_p6p_moe_gu      : DYNAMO_NO_P6P_MOE_GU=1      -> routed INT4 gate_up R >= 2 on qw4_dq_moe_gu_nowht_q1_i4
    //   no_p6p_moe_dc      : DYNAMO_NO_P6P_MOE_DC=1      -> fused down+combine on the r1 / i4_sh8 / p6m kernels
    //   no_p6p_gdn_prefill : DYNAMO_NO_P6P_GDN_PREFILL=1 -> NAX prompt GDN: gdn_conv + gdn_chunk (GdnNorm) (also clears
    //                        Qwen4NaxOpts::p6p_gdn_prefill => GdnScan instead of GdnScanP6p)
    // DYNAMO_NO_P6P_ATTN_DECODE lives in Qwen4KernelOpts, DYNAMO_NO_P6P_DQ_NAX_BM128 in DqOpts (no graph gating).
    bool no_p6p_moe_str = false, no_p6p_moe_gu = false, no_p6p_moe_dc = false, no_p6p_gdn_prefill = false;
    MetalPipeline p_dq_gu_p6p_i4;                       // qw4_dq_moe_gu_p6p_i4
    std::array<MetalPipeline, 3> p_dq_dc_p6p{};         // qw4_dq_moe_dc_p6p_{i8, i4, i4_sh8}
    std::atomic<uint64_t> c_p6p_moe_gu{0}, c_p6p_moe_dc{0}, c_p6p_gdn_conv_norm{0};
    bool p6p_gu_on() const noexcept { return !no_p6p_moe_str && !no_p6p_moe_gu && p_dq_gu_p6p_i4.valid(); }
    bool p6p_dc_on() const noexcept { return !no_p6p_moe_str && !no_p6p_moe_dc; }
    bool p6p_gdn_on() const noexcept { return nax_ready && !no_p6p_gdn_prefill && nax.opts().p6p_gdn_prefill; }
    // ---- P6Q / Stage 2 (qwen4-v2.0.0) wiring: every path requires !strict_rows_exact --------------------------------
    //   no_p6q_fast_verify : DYNAMO_NO_P6Q_FAST_VERIFY=1     -> verify frames keep the rows-exact GEMV (0-bit == R = 1)
    //   p6q_tree_optin     : DYNAMO_P6Q_MTP_TREE=1           -> opt-in Tree-MTP (demoted default-OFF in Stage 2)
    //   no_p6q_mtp_tree    : DYNAMO_NO_P6Q_MTP_TREE=1        -> force linear MTP chain (overrides opt-in)
    //   p6q_a8_optin       : DYNAMO_P6Q_A8_PREFILL=1         -> opt-in A8 routed-MoE prefill (also keeps Dense ON)
    //   p6q_a8_moe_optin   : DYNAMO_P6Q_A8_MOE_PREFILL=1     -> opt-in A8 routed-MoE prefill
    //   no_p6q_a8_prefill  : DYNAMO_NO_P6Q_A8_PREFILL=1      -> both A8 prefill paths off (== _DENSE + _MOE)
    //   no_p6q_a8_dense    : DYNAMO_NO_P6Q_A8_DENSE_PREFILL=1 -> dense DynamoQ prefill projections stay on BF16 NAX
    //   no_p6q_a8_moe      : DYNAMO_NO_P6Q_A8_MOE_PREFILL=1   -> routed-MoE NAX prefill stays on the BF16 x~ route
    bool no_p6q_fast_verify = false, p6q_tree_optin = false, no_p6q_mtp_tree = false;
    bool p6q_a8_optin = false, p6q_a8_moe_optin = false;
    bool no_p6q_a8_prefill = false, no_p6q_a8_dense = false, no_p6q_a8_moe = false;
    bool p6q_a8_dense = false, p6q_a8_moe = false;   // effective A8 switches (create; salted into build_fp)
    bool p6q_tree_infra = false;  // R <= 16 tree verify buffers / kernels sized for Tree-MTP (create, before slots)
    bool p6q_tree_ready = false;  // Tree-MTP usable: infra + qw4_head_q1_rr_topk_p6q + P6O Q1 / Q4 draft tables
    // ---- P6R (Phase R Wave 1 Lane 1; every path requires !strict_rows_exact) -----------------------------------------
    //   no_p6r_spec_r16     : DYNAMO_NO_P6R_SPEC_R16=1     -> linear MTP k <= 7 (R <= 8) + the legacy adaptive-k rule
    //   p6r_max_k           : DYNAMO_P6R_MAX_K (1..15, default 15) -> linear MTP bound (kmax_lin) when not rolled back
    //   p6r_k_step_up       : DYNAMO_P6R_K_STEP_UP (1..4, default 2) -> adaptive-k ramp on a full accept
    //   p6r_fv_min_rows     : DYNAMO_P6R_FV_MIN_ROWS (2..16, default 4) -> Fast-Verify frame gate
    //   no_p6r_fv_a8        : DYNAMO_NO_P6R_FV_A8=1        -> Fast-Verify never takes the A8 BM=16 tile (hook)
    //   no_p6r_sampled_fuse : DYNAMO_NO_P6R_SAMPLED_FUSE=1 -> T > 0 spec steps never fuse the next draft chain
    bool no_p6r_spec_r16 = false, no_p6r_fv_a8 = false, no_p6r_sampled_fuse = false, no_p6r_sampled_q4_draft = false;
    // P6W (Phase W): rollback flags (AGENTS.md §7).
    bool no_p6w_lm_nax = false;       // DYNAMO_NO_P6W_LM_NAX=1: keep GEMV argmax on Fast-Verify R = 7..8
    uint32_t p6w_lm_nax_min_r = 7u;   // DYNAMO_P6W_LM_NAX_MIN_R: min R for DynamoQ Fast-Verify BM=16 NAX lm_head
    bool no_p6w_gdn_pair = false;     // DYNAMO_NO_P6W_GDN_PAIR=1: revert pair-aware GDN qkv+z at R = 6
    uint32_t p6w_gdn_r6_mode = 1u;    // DYNAMO_P6W_GDN_R6_MODE: 0=plan, 1=G+G (default), 2=A4+A4
    uint32_t p6w_gdn_r7_mode = 0u;    // DYNAMO_P6W_GDN_R7_MODE: 0=plan (default), 1=G+G, 2=A4+A4
    bool no_p6w_ingest_skip = false;  // DYNAMO_NO_P6W_INGEST_SKIP=1: ingest every prompt chunk even outside window
    bool no_p6w_batch_moe_nax = false;// DYNAMO_NO_P6W_BATCH_MOE_NAX=1: revert default-ON R>=12 batched NAX MoE
    bool p6w_verify_moe_nax = false;  // DYNAMO_P6W_VERIFY_MOE_NAX=1: opt-in grouped NAX MoE in Fast-Verify frames
    uint32_t p6w_batch_moe_nax_min_r = kP6oBatchMoeNaxMinRows;  // DYNAMO_P6W_BATCH_MOE_NAX_MIN_R: min R (default 12)
    bool no_p6w_a8_moe_gu = false;    // DYNAMO_NO_P6W_A8_MOE_GU=1: rollback default-ON A8 gate_up-only MoE prefill
    bool p6w_a8_moe_gu = false;       // effective P6W A8 gate_up-only switch (salted into build_fp)
    std::atomic<uint64_t> c_p6w_a8_moe_gu{0};
    uint32_t p6r_max_k = kMaxSpecKLinearR16, p6r_k_step_up = kP6rKStepUp, p6r_fv_min_rows = kP6rFastVerifyMinRows;
    bool p6r_on = false;          // P6R linear rules live (!strict_rows_exact, MTP active, not rolled back; create)
    bool p6r_sampled_fuse = false; // T > 0 Commit + Next-Draft (!strict_rows_exact, MTP, M4 fusion, not rolled back)
    bool p6r_sampled_fuse_on() const noexcept { return p6r_sampled_fuse && !no_m4_fast_mtp; }
    bool p6r_r16_infra = false;   // R = 9..16 linear verify infra (tree16 kernels + 16-row tape / keep / stash; create)
    uint32_t kmax_lin = kMaxSpecK; // linear MTP draft bound (spec_k_at / adaptive k): kmax, or <= 15 with p6r_r16_infra
    uint32_t p6r_hc_min_frame = 0; // != 0 while an R = 9..16 linear verify frame is encoded: its HcRead NAX crossover
    // ---- P6T Stage 2 (SoloSpec host wiring; every T = 0 output stays 0-bit: drafts / plans / tiles only) ----------------
    //   no_p6t_verify_r16 : DYNAMO_NO_P6T_VERIFY_R16=1 -> tree16 verify frames keep hc_batch_min() (no 9-row NAX HcRead
    //                       crossover) and the fused dc_p6p down+combine stays capped at R <= 8
    //   no_p6t_litetree   : DYNAMO_NO_P6T_LITETREE=1   -> ND16 greedy plans from the top-2 planner only
    //   no_p6t_pred_carry : DYNAMO_NO_P6T_PRED_CARRY=1 -> ND16 draft blocks embed plain MASK rows (no Prediction Carry)
    //   no_p6t_solospec   : DYNAMO_NO_P6T_SOLOSPEC=1   -> --spec solospec resolves as if no adapter were configured
    //   p6t_lt_{min,max,fixed}_r : DYNAMO_P6T_LITETREE_{MIN,MAX,FIXED}_R (0 = bundle policy) Step 3 ablation overrides
    bool no_p6t_verify_r16 = false, no_p6t_litetree = false, no_p6t_pred_carry = false, no_p6t_solospec = false;
    uint32_t p6t_lt_min_r = 0, p6t_lt_max_r = 0, p6t_lt_fixed_r = 0;
    // Engine-level T > 0 draft-distribution cache (sc.qprobs rows of the fused next chain): owner slot + key mirrored
    // on the slot (cached_S / t0 / k / temp / seed). Every other sc.qprobs writer resets the owner.
    const Qwen4SlotState* qprobs_owner = nullptr;
    std::atomic<uint64_t> c_p6r_r16_steps{0}, c_p6r_r16_rows{0}, c_p6r_r16_fused{0}, c_p6r_sampled_fused{0};
    std::atomic<uint64_t> c_p6r_sampled_hits{0}, c_p6r_sampled_misses{0}, c_p6r_fv_a8{0};
    std::atomic<uint32_t> c_p6r_max_rows{0};
    MtpTreeConfig                 p6q_tree_cfg{};
    std::unique_ptr<Qwen4MtpTree> p6q_tree;      // planner (exec_mu; reused across steps)
    MtpTreeResult                 p6q_tree_res{};
    bool p6q_fv_frame = false, p6q_fv_hit = false;  // fast-verify engagement of the frame being encoded
    std::atomic<uint64_t> c_p6q_fast_verify{0}, c_p6q_tree_steps{0}, c_p6q_tree_nodes{0}, c_p6q_tree_accepted{0};
    std::atomic<uint64_t> c_p6q_tree_branched{0}, c_p6q_tree_passes{0}, c_p6q_tree_noncontig{0};
    std::atomic<uint64_t> c_p6q_a8_dense{0}, c_p6q_a8_hc{0}, c_p6q_a8_moe{0};
    uint32_t qsa_row_block = kQsaRowBlock;
    static constexpr uint32_t kPleBatchMinRows = 4u; // P6i: decode_batch PLE gathers of >= 4 slots share one pool job
    bool p6g_fp8_ready = false;    // Phase G FP8 MoE pipelines resolved
    bool p6g_dq_ready = false;     // Phase G DynamoQ MoE pipelines resolved
    bool q4_draft_ok = false;      // Q4-g64 MTP draft head quantised (init_head_screen)
    bool q2_draft_ok = false;      // Phase I: Q2-g64 MTP draft head quantised (opt-in DYNAMO_P6I_Q2_DRAFT=1)
    bool q2_rotated  = false;      // Phase I: Q2 draft head in DynamoQ σ_lm rotated basis
    std::atomic<uint64_t> c_nax_qsa{0}, c_batch_screened{0}, c_prompt_screened{0}, c_q4_drafts{0}, c_q2_drafts{0};

    // ---- Opt-in GPU hardware profiler (DYNAMO_QW4_PROFILE=1|2) ----------------------------------------------
    int prof_mode = 0;
    bool prof_active = false;
    std::string prof_prefix;
    struct ProfAcc {
        double gpu_us = 0.0;
        uint64_t calls = 0;
    };
    struct ProfFrameSummary {
        double wall_ms = 0.0;
        double gpu_ms = 0.0;
        double encode_ms = 0.0;
        double ple_ms = 0.0;
        uint64_t count = 0;
    };
    std::map<std::string, ProfAcc> prof_stages;
    std::map<std::string, ProfFrameSummary> prof_frames;
    std::set<std::string> prof_seen;
    std::map<std::string, uint32_t> prof_key_hits;
    std::atomic<uint64_t> c_fused_norm_rope{0}, c_batched_qsa{0}, c_replay_all{0}, c_ple_async_hits{0};

    // ---- scratch -------------------------------------------------------------------------------------------
    struct Scratch {
        MetalBuffer ids, pos, X, normed, hd, ha, hu, inj_raw, x_in, inj, y;
        MetalBuffer mixed, conv_out, z, ga, gb, beta, g, gout, gnorm, work;
        MetalBuffer qg, q, k, kn, v, qk, qi, attn_out, scores, sel, sel_count;
        MetalBuffer m_logits, m_ids, m_w, m_probs, m_union, m_ucount, m_h, m_ye, m_shg, m_shu, m_shh, m_sho, m_shgate;
        MetalBuffer ple_e[kPleStagingBuffers], ple_kp, ple_kn, ple_qn, ple_v, ple_g, ple_gn;
        MetalBuffer h, logits, am_ids, am_vals, inv_freq;
        MetalBuffer nax_ws;                                  // shared NAX workspace (MoE / GDN)
        MetalBuffer gdn_slots, attn_slots;                   // batched-decode GPU descriptors
        MetalBuffer gdn_conv_slots, gdn_conv_rec_slots, ple_conv_slots, kv_append_slots; // M4/P6i batched conv / KV descriptors
        MetalBuffer ikeep, qprobs, samp_scratch, mb_tokens, mb_count;      // spec verify
        MetalBuffer me, men, mehat, mn, mids, mpos, mh, mlogits, mdraft, ones, mtail_keep; // MTP
        MetalBuffer mtail_next;                              // M4 fused commit: committed MTP tail [0, S_next)
        MetalBuffer mtree_y, mtree_h, mtree_xq, mtree_bval, mtree_bid, mtree_lse, mtree_out; // P6Q Tree-MTP drafting
        MetalBuffer dq_a8q[2], dq_a8sx[2];                   // P6Q A8 prefill activations: int8 q / F32 s_x slots
        MetalBuffer head_q, head_scale, head_err, hs_hi, hs_blk, hs_cand, hs_ccnt, hs_list, hs_hdr, hs_ind, hs_info;
        MetalBuffer head_q4, head_q4_scale, hq4_blk_val, hq4_blk_id; // M5 Q4-g64 MTP draft head
        MetalBuffer head_q4_sl, head_q4_sl_scale, head_q4_sl_ids;    // P6m vocab-shortlist MTP Q4 head
        MetalBuffer head_q2, head_q2_scale;                          // P6i Q2-g64 MTP draft head
        MetalBuffer head_q1, head_q1_scale, hq1_xp, hq1_cand, hq1_cand_val; // P6n Q1-g64 coarse MTP draft head
        MetalBuffer p6o_q1_s128, p6o_q1_srow;                        // P6o Q1 scales [V, D / 128] / per row [V]
        MetalBuffer p6o_sh_ids, p6o_sh_ref, p6o_sh_cnt, p6o_sh_bval, p6o_sh_bid; // P6o Q1 shadow audit
        MetalBuffer qsa_slots;                               // M5 batched QSA key descriptors [NP, kMaxDecodeBatch]
        MetalBuffer dump;  // lazily allocated: [L, R, W] BF16 (collect_layers)
        MetalBuffer sel_dump, cnt_dump; // lazily allocated: [Lf, R, bg] I32 / [Lf, R] U32 QSA selections (collect)
        MetalBuffer rt_dump;            // lazily allocated: [L, R, top_k] I32 routed expert ids (collect)
        MetalBuffer ple_dump;           // lazily allocated: [R, W] BF16 stream after the PLE block (collect)
        MetalBuffer fq_ws;              // P6 FITQ linear workspace (rotated activations + split-K partials)
        MetalBuffer fq_moe_dec_ws;      // P6b fast MoE decode workspace (plan + h_rot + split-K part_gu)
        // P6V FITQ: FitqGemvP6v workspace ring (self-resetting arrival counters + split partials; zeroed ONCE by alloc_rt,
        // never shared with any other kernel), plain8 lm_head argmax workspace, decode-once int8 scratch (Dev routes),
        // BM=16 lm_head NAX argmax workspace, FitqMoeP6v gu [P, 2 d_ff] / y [P, d_model] scratch.
        MetalBuffer fq_p6v_ws[8], fq_p6v_head_ws, fq_p6v_wdec, fq_p6v_lm_nax_ws, fq_p6v_gu, fq_p6v_y;
        MetalBuffer bs_top_ids, bs_top_probs;  // R2 batched spec: per-slot copies of the ND16 top-2 rows
        MetalBuffer taps, df_ids;       // P6 DFlash2: AttnNext taps [RX, taps * D] + block ids [8] (drafter only)
        MetalBuffer df_t16_bval, df_t16_bid, df_t16_val, df_t16_id; // P6b DFlash2 GPU top-16 scratch + outputs
        // Phase D Stage D-3 branched tree verify scratch + compacted commit buffers
        MetalBuffer tree_k, tree_v, tree_virt_qsa, tree_attn_slots, tree_taps_tmp;
        // P6 Phase C DynamoQ: x~ rotation cache slots (FP32 / BF16 [RX, Kmax]), split-K partial ring, DqKernels::linear
        // workspace (no-shared-rot / A8 routes), routed-MoE plan + h~ [128, I], rotated Q4-head rows [16, D] BF16.
        MetalBuffer dq_xf[2], dq_xb[2], dq_part[2], dq_lin_ws, dq_moe_plan, dq_moe_ht, dq_head_x;
    } sc;
    struct DqRot {
        bool     valid = false;
        uint64_t x_addr = 0;
        uint32_t group = 0, mode = 0;
        uint64_t seed = 0;
        uint32_t rot = 0, k = 0, rows = 0, tier = 0;  // tier: 0 FP32 (STRICT), 1 BF16 (NAX)
    } dq_rot[2];
    uint32_t dq_rot_next = 0;
    // P6Q A8 activation cache (two slots of q = int8 WHT-128(σ ⊙ x) / s_x, keyed like DqRot; cleared by fq_reset()).
    DqRot dq_a8_rot[2];
    uint32_t dq_a8_next = 0;
    // P6 FITQ rotation cache: the rotated activation currently held in sc.fq_ws (one rotation per distinct
    // (input, shared sign record, rot_in, K, rows, kernel tier) inside a projection group; reset per group).
    struct FqRot {
        bool     valid = false;
        uint64_t x_addr = 0;
        uint32_t sign_id = 0, rot_in = 0, k = 0, rows = 0, tier = 0;  // tier: 0 STRICT, 1 NAX, 2 A8
    } fq_rot;
    uint32_t ple_stage = 0;
    std::vector<FullLayerKVViews> kvv;   // per paged layer (pool planes are shared by every slot)
    std::vector<uint32_t>         ple_row_ids[kPleStagingBuffers]; // CPU n-gram row ids of each staging buffer
    uint16_t                      ple_bf16_lut[256]{};             // M5: bf16(e4m3(b) * scale) (== per-element math)

    // ---- M5 PLE gather pool: kPleWorkerThreads persistent workers, one gather job at a time --------------------
    // A job dequantises rows [0, rows) of precomputed n-gram row ids into a staging buffer in shards claimed under
    // the pool mutex; the caller either waits at once (synchronous gather) or later (overlapped prefetch of the next
    // prompt chunk while the GPU runs the current one). No allocation per job; joined in ~Impl.
    struct PlePool {
        std::vector<std::thread> threads;
        std::mutex               mu;
        std::condition_variable  cv_work, cv_done;
        bool                     quit = false;
        uint64_t                 gen = 0;        // job generation (workers wake on a change)
        bool                     busy = false;   // a job is in flight
        // job (written under mu before gen++)
        const uint32_t*          row_ids = nullptr;
        uint16_t*                out = nullptr;
        uint32_t                 rows = 0, shard_rows = 1, shards = 0;
        uint32_t                 claimed = 0;    // shards handed out (mu)
        uint32_t                 done = 0;       // shards finished (mu)
        bool                     bad = false;    // a row id was out of range (mu)
        Clock::time_point        t_end{};        // last shard finished (mu)
    } pool;

    // Overlapped prefetch of the next prompt chunk's PLE rows (engine-owned copy of its ids; validated by content).
    struct PlePrefetch {
        bool                 pending = false;   // a pool job is in flight for it
        bool                 ready = false;     // gathered and consumable
        uint32_t             stage = 0, rows = 0;
        int32_t              ctx[2] = {0, 0};
        std::vector<int32_t> ids;               // [RX]
        Clock::time_point    t0{};
    } pf;
    SamplingFilterScratch         filt;  // CPU sampling filter scratch, sized to V in init_scratch (exec_mu)

    // ---- prefill job (resumable in <= budget-row steps; the worker interleaves it with decode steps) ---------
    struct PrefillJob {
        SequenceKVState* kv = nullptr;
        Qwen4SlotState*  st = nullptr;
        const int32_t*   ids = nullptr;
        uint32_t P = 0, start = 0, pos = 0, cap_at = 0;
        bool all_rows = false, collect = false, mtp = false, collect_mtp = false;
        const SamplingParams* sp = nullptr;
        uint64_t seed = 0;
        int32_t  tok = 0;
        uint32_t mtp_logged = 0;          // next MTP row whose debug logits are recorded
        int32_t  mtp_cow_page = -1;       // page < start / pt copy-on-written for MTP row start - 1 (private)
        bool     staged = false;          // R2: the capture reads the slot's staged checkpoint (set by prefill_init)
        bool     defer = false;           // R2 (serving): leave the capture pending; flush_deferred() runs it later
        bool     cap_pending = false;     // R2 out: staged and not captured yet
        bool     extend_pending = false;  // R2 out: cap_at == P: MTP row P - 1 still needs its mtp_extend
        bool     screen = false;          // M5: greedy prompt-end pick may take the HeadScreen (no last-row logits)
        bool     screened = false;        // M5 out: the prompt-end pick took it (sc.logits is not the last row)
        DebugForwardResult* dbg = nullptr;
    };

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
        bool              prefilling = false;
        PrefillJob        pj;
        uint32_t          k = 4;          // adaptive MTP draft length
        std::unique_ptr<SuffixCascade> cas; // P6 Tier-0 cascade (prompt + every emitted token ingested)
    };
    // R2: a finished request whose prefix snapshot is still staged; it holds its slot until flush_deferred().
    struct DeferredSnap {
        uint32_t             seq_id = 0;
        std::vector<int32_t> ids;
        PrefillJob           j;
    };
    std::deque<DeferredSnap> deferred;   // exec_mu
    struct Pending {
        GenerationRequest req;
        TokenCallback     cb;
    };
    mutable std::mutex      exec_mu;   // serialises GPU work (worker steps, eval, debug hooks)
    mutable std::mutex      queue_mu;
    std::condition_variable queue_cv;
    std::deque<Pending>     pending;
    // Worker thread only. std::list: erasing finished requests never moves live entries (PrefillJob holds pointers
    // into its Active's request: ids / sampling).
    std::list<Active>       active;
    std::thread             worker;
    bool                    stop_req = false;
    std::atomic<bool>       running{false};
    uint32_t                next_seq_id = 1;
    std::atomic<uint64_t>   next_req_id{1};

    mutable std::mutex      state_mu;  // metrics + slot status
    PrometheusSnapshot      metrics;
    std::vector<SlotStatus> status;
    std::atomic<uint64_t>   ple_gather_ns{0};
    std::atomic<bool>       fail_next_acquire{false}; // test fault injection (debug_fail_next_acquire)
    std::vector<int32_t>    dbg_oracle;               // test draft oracle for serving spec steps (state_mu)
    uint32_t                dbg_force_accept = UINT32_MAX;
    std::vector<int32_t>    dbg_oracle_view;          // worker-thread copy

    bool nax_enabled() const noexcept { return nax_ready && !no_nax && nax_on.load(std::memory_order_relaxed); }

    ~Impl() {
        pool_stop(); // joins the PLE workers before any member they read is destroyed
        p6o_print_shadow();
        if (fitq) {
            auto u = [](const std::atomic<uint64_t>& a) { return static_cast<unsigned long long>(a.load()); };
            std::fprintf(stderr,
                         "qwen4: P6V FITQ engagement: dense_dec=%llu (hc_fused %llu) lm_argmax=%llu lm_logits=%llu "
                         "dense_nax=%llu (hc_fused %llu) lm_nax=%llu moe_dec=%llu moe_pf=%llu fv_frames=%llu\n",
                         u(c_p6v_dense_dec), u(c_p6v_hc_fused), u(c_p6v_lm_argmax), u(c_p6v_lm_logits),
                         u(c_p6v_dense_nax), u(c_p6v_nax_hc_fused), u(c_p6v_lm_nax), u(c_p6v_moe_dec),
                         u(c_p6v_moe_pf), u(c_p6v_fv_frames));
        }
        if (prof_mode > 0 && (!prof_frames.empty() || !prof_stages.empty())) {
            std::fprintf(stderr, "\n=== DYNAMO_QW4_PROFILE (mode=%d) ===\n", prof_mode);
            if (!prof_frames.empty()) {
                std::fprintf(stderr, "Frames (mean ms): key | count | wall | gpu | encode | ple\n");
                for (const auto& [k, v] : prof_frames) {
                    const double n = std::max<double>(1.0, static_cast<double>(v.count));
                    std::fprintf(stderr, "  %-18s n=%4llu  wall=%7.3f  gpu=%7.3f  enc=%6.3f  ple=%6.3f\n",
                                 k.c_str(), static_cast<unsigned long long>(v.count),
                                 v.wall_ms / n, v.gpu_ms / n, v.encode_ms / n, v.ple_ms / n);
                }
            }
            if (!prof_stages.empty()) {
                std::map<std::string, double> totals;
                for (const auto& [k, v] : prof_stages) {
                    const size_t pos = k.find(':');
                    totals[pos == std::string::npos ? k : k.substr(0, pos)] += v.gpu_us;
                }
                std::fprintf(stderr, "Stages (one warmed frame per key): key | calls | gpu_ms | us/call | %%\n");
                for (const auto& [pref, tot_us] : totals) {
                    std::vector<std::pair<std::string, ProfAcc>> rows;
                    for (const auto& [k, v] : prof_stages) {
                        if (k.rfind(pref + ":", 0) == 0) rows.emplace_back(k.substr(pref.size() + 1), v);
                    }
                    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
                        return a.second.gpu_us > b.second.gpu_us;
                    });
                    std::fprintf(stderr, "  [%s] total_gpu=%.3f ms\n", pref.c_str(), tot_us / 1e3);
                    for (const auto& [st_name, acc] : rows) {
                        const double pct = tot_us > 0.0 ? (100.0 * acc.gpu_us / tot_us) : 0.0;
                        const double upc = acc.calls > 0 ? (acc.gpu_us / static_cast<double>(acc.calls)) : 0.0;
                        std::fprintf(stderr, "    %-20s calls=%3llu  gpu=%7.3f ms  %7.1f us/call (%5.1f%%)\n",
                                     st_name.c_str(), static_cast<unsigned long long>(acc.calls),
                                     acc.gpu_us / 1e3, upc, pct);
                    }
                }
            }
            std::fprintf(stderr, "=== END DYNAMO_QW4_PROFILE ===\n");
        }
    }

    // ---- P6 Phase B state (read once in create) --------------------------------------------------------------
    bool     p6_suffix_on  = true;   // !DYNAMO_NO_P6B_SUFFIX
    bool     p6_dflash2_on = false;  // --draft-model given && !DYNAMO_NO_P6B_DFLASH2
    bool     p6_df_warm    = true;   // !DYNAMO_NO_P6B_DF_WARM: drafter ingests taps after EVERY verify
    bool     p6_tap_fuse   = true;   // !DYNAMO_NO_P6B_TAP_FUSE: AttnNext tap store fused into hc_read
    bool     no_p6b_df_opt = false;  // DYNAMO_NO_P6B_DF_OPT: legacy DFlash2 full lm_head + CPU top-16 + cum_cut 0
    bool     no_p6h_decode_fuse = false; // DYNAMO_NO_P6H_DECODE_FUSE: disable Phase H decode kernel fusions
    bool     no_p6d_tree16 = false;  // DYNAMO_NO_P6D_TREE16: force NAX-Draft-16 R <= 8 verify rollback
    bool     no_p6d_tree_branch = false; // DYNAMO_NO_P6D_TREE_BRANCH: force linear R=16 (no branching)
    float    p6d_branch_thresh = 0.15f;  // DYNAMO_P6D_BRANCH_THRESH: secondary child probability threshold
    bool     no_p6s_nd16_adaptive_k = false;    // DYNAMO_NO_P6S_ND16_ADAPTIVE_K=1
    bool     no_p6s_nd16_fuse = false;          // DYNAMO_NO_P6S_ND16_FUSE=1
    bool     no_p6s_tree16_batch_commit = false; // DYNAMO_NO_P6S_TREE16_BATCH_COMMIT=1
    uint32_t p6s_nd16_min_k = 3u;               // DYNAMO_P6S_ND16_MIN_K (default 3)
    uint32_t p6s_nd16_max_k = kMaxTreeRows - 1u; // DYNAMO_P6S_ND16_MAX_K (optional cap)
    // Per-slot ND16 draft store. The drafter's host scratch (top_* / hfinal / logits) is SHARED by every slot and
    // overwritten by the next encode_block / ingest, so every consumer reads these copies, taken right after the frame
    // that produced the draft (cold draft frame or fused commit frame).
    //   valid / S / t0         : the fused (cached) next draft is for anchor t0 at S
    //   top_ids / top_probs    : top-2 rows of the latest captured draft [B, 2]
    //   has_topk / top_k_*     : P6T top-16 rows [B_out, 16] + none_lp [B_out] (GPU shortlist_topk, else CPU from logits)
    //   has_hfinal / hfinal    : BF16 drafter hidden rows feeding each output row [B_out, H] (LiteTree / rollout only)
    //   carry_*                : Prediction Carry source = the top-16 of the draft the LAST step verified (anchor carry_S,
    //                            carry_m rows committed; carry_m == 0 while that step's verify is still running)
    struct Nd16SlotCache {
        bool     valid = false;
        uint32_t S     = 0;
        int32_t  t0    = -1;
        std::array<int32_t, kMaxTreeRows * 2> top_ids{};
        std::array<float, kMaxTreeRows * 2>   top_probs{};
        bool     has_topk = false, has_hfinal = false;
        uint32_t out_rows = 0;
        std::array<int32_t, kMaxTreeRows * kLiteTreeMaxK> top_k_ids{};
        std::array<float, kMaxTreeRows * kLiteTreeMaxK>   top_k_lp{};
        std::array<float, kMaxTreeRows>                   none_lp{};
        std::vector<uint16_t>                             hfinal;  // grow-only (first capture)
        bool     carry_valid = false;
        uint32_t carry_S = 0, carry_m = 0, carry_rows = 0;
        std::array<int32_t, kMaxTreeRows * kLiteTreeMaxK> carry_ids{};
        std::array<float, kMaxTreeRows * kLiteTreeMaxK>   carry_lp{};
    };
    std::vector<Nd16SlotCache> nd16_slot_cache;
    Nd16SlotCache& nd16_cache(const Qwen4SlotState* st) { return nd16_slot_cache[state_index(st)]; }
    // P6T LiteTree scorer (engine-owned copy of the bundle scorer's weights, 16384-entry token projection cache).
    std::unique_ptr<Qwen4LiteTreeScorer> lt_scorer;
    LiteTreePlanResult                   lt_res{};
    // P6T nd16-rollout-dump recorder (exec_mu; non-null only inside Qwen4Engine::dump_nd16_rollout).
    struct Nd16Rollout {
        uint32_t depth = 0, H = 0;
        std::vector<int32_t>  root, S, cand_ids, target;
        std::vector<float>    cand_lp, none_lp;
        std::vector<uint16_t> hfinal;
    };
    Nd16Rollout* nd16_rollout = nullptr;
    std::atomic<uint64_t> c_p6t_lt_plans{0}, c_p6t_lt_fallback{0}, c_p6t_carry_blocks{0}, c_p6t_carry_rows{0};
    std::atomic<uint64_t> c_p6t_ss_steps{0}, c_p6t_ss_drafted{0}, c_p6t_ss_accepted{0};
    // Prediction Carry is live: bundle carry_topk / carry_beta > 0, env not rolled back, a host-readable embed table
    // (BF16, or FITQ int8row under P6V Wave 3).
    bool nd16_carry_on() const noexcept {
        return nd16 != nullptr && !no_p6t_pred_carry && nd16->carry_enabled() && nd16->carry_weights_view().valid() &&
               nd16_embed_host_ok();
    }
    // BF16 `w->embed` only (callers index it directly as BF16 [V, D]).
    bool embed_host_ok() const noexcept {
        return !w->fitq && w->embed.valid() && w->embed.host_ptr != nullptr && w->embed.size >= uint64_t(V) * D * 2u;
    }
    // P6V Wave 3: FITQ int8row embed (u8 [V, D] + fp16 scale [V]) host-readable for the LiteTree scorer / Prediction
    // Carry (DYNAMO_NO_P6V_FITQ_ND16_EXT=1 rolls back to the pre-Wave-3 FITQ state: top-2 planner, plain MASK rows).
    bool fitq_embed_host_ok() const noexcept {
        return w->fitq && !no_p6v_fitq_nd16_ext && w->fq_embed_u8.valid() && w->fq_embed_u8.host_ptr != nullptr &&
               w->fq_embed_u8.size >= uint64_t(V) * D && w->fq_embed_scale.valid() &&
               w->fq_embed_scale.host_ptr != nullptr && w->fq_embed_scale.size >= uint64_t(V) * 2u;
    }
    // ND16 LiteTree / Prediction Carry embed source: BF16 table, else (FITQ) the int8row table.
    bool nd16_embed_host_ok() const noexcept { return embed_host_ok() || fitq_embed_host_ok(); }
    bool nd16_need_topk() const noexcept { return lt_scorer != nullptr || nd16_carry_on() || nd16_rollout != nullptr; }
    bool nd16_need_hfinal() const noexcept { return lt_scorer != nullptr || nd16_rollout != nullptr; }

    // Copies the draft the last nd16 encode_block left in the drafter's host scratch into `nc` (caller: right after that
    // frame's wait). Top-16: the GPU qw4_nd16_shortlist_topk rows when enabled, else the same contract on the CPU from
    // the shortlist logits (legacy bundles: rollout capture only).
    void nd16_capture_draft(Nd16SlotCache& nc) {
        const NaxDraft16Config& c = nd16->config();
        const uint32_t B = c.block_size, out_rows = B - c.output_row_offset;
        std::memcpy(nc.top_ids.data(), nd16->top_ids_host(), size_t(B) * 2u * sizeof(int32_t));
        std::memcpy(nc.top_probs.data(), nd16->top_probs_host(), size_t(B) * 2u * sizeof(float));
        nc.out_rows = out_rows;
        nc.has_topk = false;
        nc.has_hfinal = false;
        if (!nd16_need_topk()) return;
        if (nd16->shortlist_topk_enabled() && nd16->top_k_ids_host() != nullptr) {
            std::memcpy(nc.top_k_ids.data(), nd16->top_k_ids_host(), size_t(out_rows) * kLiteTreeMaxK * sizeof(int32_t));
            std::memcpy(nc.top_k_lp.data(), nd16->top_k_lp_host(), size_t(out_rows) * kLiteTreeMaxK * sizeof(float));
            std::memcpy(nc.none_lp.data(), nd16->none_lp_host(), size_t(out_rows) * sizeof(float));
        } else {
            nd16_cpu_topk(out_rows, nc.top_k_ids.data(), nc.top_k_lp.data(), nc.none_lp.data());
        }
        nc.has_topk = true;
        if (!nd16_need_hfinal()) return;
        const size_t n = size_t(out_rows) * c.hidden;
        if (nc.hfinal.size() < n) nc.hfinal.resize(n);
        std::memcpy(nc.hfinal.data(), nd16->hfinal_out_host(), n * sizeof(uint16_t));
        nc.has_hfinal = true;
    }

    // CPU twin of the qw4_nd16_shortlist_topk contract (qw4_nd16.h): per row, top-16 by (logit desc, lower shortlist
    // index), NaN skipped; lp = (v - mx) - log Z over the full shortlist; none = log(max(1e-7, 1 - sum exp(lp)));
    // -1 / -inf pads; degenerate rows (no finite max) -> lp -inf, none 0, ids = lut of the first non-NaN indices.
    void nd16_cpu_topk(uint32_t rows, int32_t* ids, float* lp, float* none) const {
        const uint32_t Vs = nd16->config().shortlist_size, K = kLiteTreeMaxK;
        const float* lg = nd16->logits_host();
        const uint32_t* lut = nd16->shortlist_lut_host();
        const float ninf = -std::numeric_limits<float>::infinity();
        for (uint32_t r = 0; r < rows; ++r) {
            const float* row = lg + size_t(r) * Vs;
            int32_t* oi = ids + size_t(r) * K;
            float* ol = lp + size_t(r) * K;
            uint32_t idx[kLiteTreeMaxK] = {};
            uint32_t n = 0;
            float mx = ninf;
            bool any = false;
            for (uint32_t i = 0; i < Vs; ++i) {
                const float v = row[i];
                if (std::isnan(v)) continue;
                if (!any || v > mx) mx = v;
                any = true;
                // Insertion into the running top-K (strictly greater wins; equal keeps the lower index first).
                uint32_t p = n;
                while (p > 0 && row[idx[p - 1u]] < v) --p;
                if (p >= K) continue;
                if (n < K) ++n;
                for (uint32_t q = n - 1u; q > p; --q) idx[q] = idx[q - 1u];
                idx[p] = i;
            }
            for (uint32_t k = 0; k < K; ++k) {
                oi[k] = k < n ? static_cast<int32_t>(lut[idx[k]]) : -1;
                ol[k] = ninf;
            }
            none[r] = 0.0f;
            if (!any || !std::isfinite(mx)) continue;
            double z = 0.0;
            for (uint32_t i = 0; i < Vs; ++i) {
                if (!std::isnan(row[i])) z += std::exp(double(row[i]) - double(mx));
            }
            const double lz = std::log(z);
            double mass = 0.0;
            for (uint32_t k = 0; k < n; ++k) {
                ol[k] = static_cast<float>((double(row[idx[k]]) - double(mx)) - lz);
                mass += std::exp(double(ol[k]));
            }
            none[r] = static_cast<float>(std::log(std::max(double(QW4_ND16_NONE_FLOOR), 1.0 - mass)));
        }
    }

    // Prediction Carry staging (host, BEFORE the frame that runs qw4_nd16_embed_carry opens): the next block's mask row
    // j (anchor S + m, absolute position S + m + j) gets the soft embedding of the verified draft's prediction for that
    // position = its output row m + j - 1 (row r predicts depth r + 1; the trainer's apply_carry feeds input row r from
    // the logits row of the same position). Rows j = 1 .. n, n = min(B - 1, out_rows - m); same math as
    // Qwen4NaxDraft16::stage_carry_from_topk (first k_carry candidates, exp(lp) renormalised; invalid -> id -1, w 0).
    // Returns the carry rows (0 => plain MASK block).
    uint32_t nd16_stage_carry(const Nd16SlotCache& nc, uint32_t S, uint32_t m) {
        if (!nd16_carry_on() || !nc.carry_valid || nc.carry_S != S || m == 0u) return 0u;
        const NaxDraft16Config& c = nd16->config();
        const uint32_t B = c.block_size, kc = std::min<uint32_t>(c.carry_topk, QW4_ND16_CARRY_MAX);
        if (kc == 0u || nc.carry_rows <= m) return 0u;
        const uint32_t n = std::min<uint32_t>(B - 1u, nc.carry_rows - m);
        int32_t* c_ids = nd16->carry_ids_host();
        float* c_w = nd16->carry_weights_host();
        if (n == 0u || c_ids == nullptr || c_w == nullptr) return 0u;
        for (uint32_t j = 1; j <= n; ++j) {
            const uint32_t src = m + j - 1u;
            int32_t* di = c_ids + size_t(j) * QW4_ND16_CARRY_MAX;
            float* dw = c_w + size_t(j) * QW4_ND16_CARRY_MAX;
            double sum = 0.0;
            float wv[QW4_ND16_CARRY_MAX] = {};
            for (uint32_t q = 0; q < QW4_ND16_CARRY_MAX; ++q) {
                di[q] = -1;
                dw[q] = 0.0f;
            }
            for (uint32_t q = 0; q < kc; ++q) {
                const int32_t id = nc.carry_ids[size_t(src) * kLiteTreeMaxK + q];
                const float lpv = nc.carry_lp[size_t(src) * kLiteTreeMaxK + q];
                if (id < 0 || !std::isfinite(lpv)) continue;
                wv[q] = std::exp(lpv);
                sum += double(wv[q]);
                di[q] = id;
            }
            if (!(sum > 0.0)) continue;
            for (uint32_t q = 0; q < kc; ++q) dw[q] = float(double(wv[q]) / sum);
        }
        return n;
    }

    // Draft block x0 into nd16->x0_scratch() (open frame; sc.df_ids = [anchor, MASK x (B - 1)] already staged):
    // Prediction Carry rows when staged (`carry_rows` > 0), else the legacy plain embedding (bit-identical rows).
    Status nd16_encode_x0(int32_t anchor, uint32_t carry_rows) {
        const NaxDraft16Config& c = nd16->config();
        if (carry_rows > 0u) {
            c_p6t_carry_blocks.fetch_add(1, std::memory_order_relaxed);
            c_p6t_carry_rows.fetch_add(carry_rows, std::memory_order_relaxed);
            const uint32_t kc = std::min<uint32_t>(c.carry_topk, QW4_ND16_CARRY_MAX);
            if (w->fitq) {  // carry_rows > 0 => nd16_carry_on() => fitq_embed_host_ok()
                return nd16->encode_embed_carry_fitq(*stream, w->fq_embed_u8, w->fq_embed_scale, V, anchor,
                                                     c.block_size, carry_rows, kc, c.carry_beta);
            }
            return nd16->encode_embed_carry(*stream, w->embed, V, anchor, c.block_size, carry_rows, kc, c.carry_beta);
        }
        return embed_rows(sc.df_ids.view(), nd16->x0_scratch(), c.block_size, 1);
    }
    float    p6_df_cum_cut = 0.20f;  // DYNAMO_P6_DF_CUM_CUT: draft cumulative confidence cutoff (0 = off)
    SpecMode p6_mode       = SpecMode::Off; // effective spec mode (resolve_spec_mode)
    Qwen4Engine::P6Counters p6c{};          // state_mu
    bool p6_has_dflash2() const noexcept {
        return p6_mode == SpecMode::DFlash2 || p6_mode == SpecMode::SuffixDFlash2;
    }
    bool p6_has_nd16() const noexcept { return p6_mode == SpecMode::NaxDraft16; }
    bool p6_has_solospec() const noexcept { return p6_mode == SpecMode::SoloSpec; }
    bool p6_has_suffix() const noexcept {
        return p6_mode == SpecMode::SuffixOnly || p6_mode == SpecMode::SuffixDFlash2 ||
               p6_mode == SpecMode::SuffixMtp || p6_mode == SpecMode::NaxDraft16;
    }
    bool p6_spec_active() const noexcept {
        return p6_has_dflash2() || p6_has_suffix() || p6_has_nd16() || p6_has_solospec();
    }

    // ---- P6 / Phase D drafters (--spec dflash2 / suffix+dflash2 / nax-draft-16) -----------------------------
    std::unique_ptr<Qwen4DFlash2>    df;
    std::unique_ptr<Qwen4NaxDraft16> nd16;
    // P6T SoloSpec self-speculative adapter (--spec solospec --draft-model <adapter.dynamo>): row-selective LoRA deltas
    // on the target's own draft pass (shared-expert-only MoE when moe_routing == SharedOnly). Draft rows never commit.
    std::unique_ptr<Qwen4SoloSpecLora> solospec;
    uint32_t solospec_block() const noexcept {
        return solospec != nullptr ? std::clamp<uint32_t>(solospec->config().block_size, 2u, kMaxTreeRows) : 0u;
    }
    uint32_t                      df_ntaps = 0;
    uint32_t                      tap_row_stride = 0; // BF16 elems per tap row in sc.taps
    bool                          tap_pre_mixer = false;
    MetalPipeline                 p_tap_copy;         // qw4_nd16_copy_strided (lazy for dump_taps / tree16)
    MetalPipeline                 p_fp8_gu_r1n1;      // Phase G: qw4_moe_gate_up_p6g_r1n1
    MetalPipeline                 p_fp8_dn_n2;        // Phase G: qw4_moe_down_p6g_n2
    std::array<MetalPipeline, 3>  p_dq_gu_q1{};       // Phase G: qw4_dq_moe_gu_nowht_q1_{i8,i4,i2}
    std::array<MetalPipeline, 2>  p_dq_sh_gu{};       // Phase G: qw4_dq_sh_gu_nowht_{i8,i4}
    MetalPipeline                 p_dq_wht128;        // Phase G: qw4_dq_moe_wht128
    MetalPipeline                 p_dq_sh_wht128;     // Phase G: qw4_dq_sh_wht128
    MetalPipeline                 p_dq_dc_r1_sh8;     // Phase G: qw4_dq_moe_down_combine_r1_i4_sh8
    MetalPipeline                 p_dq_dc_i4_sh8;     // Phase G: qw4_dq_moe_down_combine_i4_sh8
    MetalPipeline                 p_dq_dc_p6m_sh8;    // Phase M: qw4_dq_moe_down_combine_p6m_i4_sh8
    MetalPipeline                 p_mtp_embed_norm;   // Phase L: qw4_mtp_embed_norm
    MetalPipeline                 p_copy_u4;          // Phase L: qw4_copy_u4
    bool                          p6l_mtp_ready = false;
    std::vector<int32_t>          df_tap_of_layer;  // [num_layers]: tap index captured at this layer's attn HcRead
    std::string                   target_cfg_sha;   // SHA-256 hex of the target config.json (pairing key)

    // R <= 16 tree verify (Phase D NAX-Draft-16, P6Q Tree-MTP or the P6R linear R = 9..16 MTP chain): 16-row GDN tape /
    // kept indexer keys + tree scratch.
    bool tree16_infra() const noexcept {
        return (p6_has_nd16() && !no_p6d_tree16) || p6_has_solospec() || p6q_tree_infra || p6r_r16_infra;
    }
    uint32_t gdn_tape_rows() const noexcept { return tree16_infra() ? kGdnTreeTapeRows : kGdnTapeRows; }
    uint32_t verify_keep_rows() const noexcept { return tree16_infra() ? kMaxTreeRows : QW4_MAX_ROWS; }
    uint32_t effective_tap_stride() const noexcept {
        return tap_row_stride != 0 ? tap_row_stride : df_ntaps * D;
    }
    Status ensure_tap_copy_pipe() {
        if (p_tap_copy.valid()) return Status::Ok();
        return dev->get_pipeline("qw4_nd16_copy_strided", &p_tap_copy);
    }
    Status encode_strided_copy(const BufferView& src, uint32_t src_stride, const BufferView& dst,
                               uint32_t dst_stride, uint32_t rows, uint32_t cols) {
        if (rows == 0 || cols == 0) return Status::Ok();
        Q4_TRY(ensure_tap_copy_pipe());
        Qw4Nd16CopyParams cp{rows, cols, src_stride ? src_stride : cols, dst_stride ? dst_stride : cols};
        const std::array<BufferView, 2> bufs = {src, dst};
        const uint32_t gx = (cols + 255u) / 256u;
        stream->dispatch_threadgroups(p_tap_copy, gx, rows, 1u, 256u, 1u, 1u, bufs.data(), 2u, &cp, sizeof(cp), 0u);
        return Status::Ok();
    }
    void encode_small_copy(const BufferView& src, const BufferView& dst, uint64_t bytes, bool pre_barrier = false) {
        if (p6l_mtp_ready && !no_p6l_mtp_opt && (bytes % 16u) == 0u && a16(src) && a16(dst)) {
            if (pre_barrier) barrier();
            struct CopyU4Params {
                uint32_t count_u4, p0, p1, p2;
            } cp{static_cast<uint32_t>(bytes / 16u), 0u, 0u, 0u};
            const std::array<BufferView, 2> bufs = {src, dst};
            stream->dispatch_threadgroups(p_copy_u4, (cp.count_u4 + 63u) / 64u, 1u, 1u, 64u, 1u, 1u, bufs.data(), 2u,
                                          &cp, sizeof(cp), 0u);
            barrier();
        } else {
            barrier(StageBarrier::DispatchToBlit);
            stream->copy_buffer(src, dst, bytes);
            barrier(StageBarrier::BlitToDispatch);
        }
    }

    uint32_t state_index(const Qwen4SlotState* st) const noexcept {
        for (uint32_t i = 0; i < states.size(); ++i) {
            if (states[i].get() == st) return i;
        }
        return 0;
    }

    // Pairing key: SHA-256 of the target's config.json bytes (spec §2.4.2), next to the bundle / container (or
    // inside it when model_path is a directory). Falls back to tokenizer_dir/config.json when a standalone
    // `.dynamo`/`.fitq` file sits outside the HF checkpoint directory.
    Status target_config_sha256(std::string* out) const {
        std::string primary = cfg.model_path;
        struct stat sb {};
        if (::stat(primary.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode)) {
            primary += "/config.json";
        } else {
            const size_t sl = primary.find_last_of('/');
            primary = (sl == std::string::npos ? std::string(".") : primary.substr(0, sl)) + "/config.json";
        }
        std::FILE* fp = std::fopen(primary.c_str(), "rb");
        std::string fallback;
        if (fp == nullptr && !cfg.tokenizer_dir.empty()) {
            fallback = cfg.tokenizer_dir;
            if (fallback.back() != '/') fallback.push_back('/');
            fallback += "config.json";
            fp = std::fopen(fallback.c_str(), "rb");
        }
        if (fp == nullptr) {
            return Status::Err(ErrorCode::IoError,
                               "qwen4: DFlash2 pairing needs the target config.json: " + primary +
                                   (fallback.empty() ? std::string() : (" (also checked " + fallback + ")")));
        }
        std::string bytes;
        char buf[65536];
        for (size_t n = 0; (n = std::fread(buf, 1, sizeof buf, fp)) > 0;) bytes.append(buf, n);
        std::fclose(fp);
        *out = canonical_target_config_sha256(format::sha256_hex(bytes.data(), bytes.size()));
        return Status::Ok();
    }

    // P6T SoloSpec adapter load: strict config_sha256 pairing, every adapter (K, N) must match the target projection it
    // rides on (q = [q | gate] rows), full layers carry only q / k / v / o, GDN layers only gdn_qkv / gdn_z / gdn_out.
    Status p6_load_solospec() {
        SoloSpecLoraOptions o;
        o.path = cfg.draft_model_path;
        o.expected_target_config_sha256 = target_cfg_sha;
        o.num_layers = mc.num_layers;
        o.wire_weights = cfg.wire_weights_on_start;
        Q4_TRY(Qwen4SoloSpecLora::load(*dev, o, &solospec));
        const Qwen4SoloSpecConfig& c = solospec->config();
        auto bad = [this](const std::string& why) {
            solospec.reset();
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: SoloSpec adapter does not match the target: " + why);
        };
        if (c.block_size < 2u || c.block_size > kMaxTreeRows || c.mask_token_id < 0 || uint32_t(c.mask_token_id) >= V) {
            return bad("block_size must be 2..16 and mask_token_id < vocab");
        }
        if (solospec->num_layers() != mc.num_layers) return bad("num_layers");
        const uint32_t Hq = mc.num_heads, Hk = mc.num_kv_heads, hd = mc.head_dim, Hv = mc.lin_v_heads;
        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            const bool full = w->layers[l].full;
            for (uint32_t t = 0; t < kSoloSpecNumTargets; ++t) {
                const SoloSpecTarget tg = static_cast<SoloSpecTarget>(t);
                if (!solospec->has_lora(l, tg)) continue;
                uint32_t K = 0, N = 0;
                bool attn_t = true;
                switch (tg) {
                    case SoloSpecTarget::Q:      K = D; N = 2u * Hq * hd; break;
                    case SoloSpecTarget::K:      K = D; N = Hk * hd; break;
                    case SoloSpecTarget::V:      K = D; N = Hk * hd; break;
                    case SoloSpecTarget::O:      K = Hq * hd; N = D; break;
                    case SoloSpecTarget::GdnQkv: K = D; N = mc.gdn_conv_dim(); attn_t = false; break;
                    case SoloSpecTarget::GdnZ:   K = D; N = Hv * 128u; attn_t = false; break;
                    case SoloSpecTarget::GdnOut: K = Hv * 128u; N = D; attn_t = false; break;
                    case SoloSpecTarget::Count:  break;
                }
                if (attn_t != full) {
                    return bad(std::string("layer ") + std::to_string(l) + " has a " + solospec_target_name(tg) +
                               " adapter but is a " + (full ? "full-attention" : "GDN") + " layer");
                }
                if (solospec->lora_in_features(l, tg) != K || solospec->lora_out_features(l, tg) != N) {
                    return bad(std::string("layer ") + std::to_string(l) + " " + solospec_target_name(tg) +
                               " adapter shape [" + std::to_string(solospec->lora_out_features(l, tg)) + ", " +
                               std::to_string(solospec->lora_in_features(l, tg)) + "] != projection [" +
                               std::to_string(N) + ", " + std::to_string(K) + "]");
                }
            }
        }
        return Status::Ok();
    }

    // DFlash2 / NAX-Draft-16 drafter load (P6 §2.4, Phase D §4): strict config_sha256 pairing, tap layers inside
    // the target, drafter hidden == target hidden, vocab/mask id bounds checked.
    Status p6_load_drafter() {
        if (!p6_has_dflash2() && !p6_has_nd16() && !p6_has_solospec()) return Status::Ok();
        Q4_TRY(target_config_sha256(&target_cfg_sha));
        if (p6_has_solospec()) return p6_load_solospec();
        if (p6_has_nd16()) {
            NaxDraft16Options o;
            o.path = cfg.draft_model_path;
            o.slots = std::max<uint32_t>(1u, cfg.max_num_seqs);
            o.expected_target_config_sha256 = target_cfg_sha;
            o.wire_weights = cfg.wire_weights_on_start;
            Q4_TRY(Qwen4NaxDraft16::load(*dev, o, &nd16));
            const NaxDraft16Config& c = nd16->config();
            if (mc.num_layers < 2 || c.target_hidden != D || c.hidden != D || uint32_t(c.mask_token_id) >= V ||
                c.num_taps == 0 || c.num_taps > kDfMaxTaps || (c.pre_mixer && c.pre_mixer_streams != HC)) {
                nd16.reset();
                return Status::Err(ErrorCode::InvalidArgument,
                                   "qwen4: NAX-Draft-16 drafter geometry does not match the target");
            }
            df_tap_of_layer.assign(mc.num_layers, -1);
            for (uint32_t i = 0; i < c.num_taps; ++i) {
                if (c.tap_layers[i] + 1u >= mc.num_layers) {
                    nd16.reset();
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "qwen4: NAX-Draft-16 tap_layer out of bounds for target");
                }
                df_tap_of_layer[c.tap_layers[i] + 1u] = static_cast<int32_t>(i);
            }
            df_ntaps = c.num_taps;
            tap_pre_mixer = c.pre_mixer;
            tap_row_stride = c.fusion_in();
            // P6T LiteTree: an engine-owned scorer over the bundle's weights (16384-entry per-token projection cache).
            // Needs the target's embed table on the host: BF16, or (P6V Wave 3) the FITQ int8-row table dequantised
            // per cache miss exactly like FitqKernels::gather (DYNAMO_NO_P6V_FITQ_ND16_EXT=1 and mismatched d_embed
            // fall back to the top-2 planner with one warning).
            if (!no_p6t_litetree && nd16->litetree() != nullptr) {
                const Qwen4LiteTreeScorer& base = *nd16->litetree();
                if (base.config().d_embed == D && nd16_embed_host_ok()) {
                    LiteTreeWeights lw = base.weights();
                    if (!Qwen4LiteTreeScorer::create(base.config(), std::move(lw), &lt_scorer, 16384u).ok()) {
                        lt_scorer.reset();
                    }
                }
                if (lt_scorer == nullptr) {
                    std::fprintf(stderr, "warning: qwen4: NAX-Draft-16 LiteTree unavailable (needs a host BF16 or FITQ "
                                         "int8row embed table with d_embed == hidden; FITQ: unset "
                                         "DYNAMO_NO_P6V_FITQ_ND16_EXT); using the top-2 tree planner\n");
                }
            }
            nd16->for_each_buffer([](const MetalBuffer& b, void* ctx) { static_cast<Impl*>(ctx)->w->track_buffer(b); },
                                  this);
            return Status::Ok();
        }
        DFlash2Options o;
        o.path = cfg.draft_model_path;
        o.slots = std::max<uint32_t>(1u, cfg.max_num_seqs);
        o.target_hidden = D;
        o.target_vocab = V;
        o.target_tap_layers_allowed_max = mc.num_layers >= 2 ? mc.num_layers - 2u : 0u;
        o.expected_target_config_sha256 = target_cfg_sha;
        o.verify_fitq_payload = cfg.verify_fitq_payload;
        Q4_TRY(Qwen4DFlash2::load(*dev, o, &df));
        const DFlash2Config& c = df->config();
        if (mc.num_layers < 2 || c.hidden != D || c.vocab != V || uint32_t(c.mask_token_id) >= V ||
            c.num_taps * D > kDfMaxTaps * D) {
            df.reset();
            return Status::Err(ErrorCode::InvalidArgument,
                               "qwen4: DFlash2 drafter geometry (hidden / vocab / mask id) does not match the target");
        }
        df_ntaps = c.num_taps;
        tap_pre_mixer = false;
        tap_row_stride = df_ntaps * D;
        df_tap_of_layer.assign(mc.num_layers, -1);
        for (uint32_t i = 0; i < c.num_taps; ++i) df_tap_of_layer[c.target_layer_ids[i] + 1u] = static_cast<int32_t>(i);
        df->for_each_buffer([](const MetalBuffer& b, void* ctx) { static_cast<Impl*>(ctx)->w->track_buffer(b); }, this);
        return Status::Ok();
    }
    void p6_fill_drafter_fp(BuildFpInputs* b) const {
        if (nd16 != nullptr) {
            b->drafter_id = true;
            b->drafter_fp = nd16->model_fp();
            b->num_taps = df_ntaps;
            for (uint32_t i = 0; i < df_ntaps && i < 8u; ++i) b->tap_layers[i] = nd16->config().tap_layers[i];
            b->tap_mode = tap_pre_mixer ? 1u : 0u;
            return;
        }
        b->drafter_id = df != nullptr;
        if (df == nullptr) return;
        b->drafter_fp = df->model_fp();
        b->num_taps = df_ntaps;
        for (uint32_t i = 0; i < df_ntaps && i < 8u; ++i) b->tap_layers[i] = df->config().target_layer_ids[i];
        b->tap_mode = 0;  // AttnNext: the HcRead x_in feeding layer id + 1's mixer
    }
    // DFlash2 / NAX-Draft-16 tier usable for the next decision (drafter loaded, not rolled back).
    bool p6_dflash2_ready() const noexcept { return df != nullptr && p6_has_dflash2(); }
    bool p6_nd16_ready() const noexcept { return nd16 != nullptr && p6_has_nd16(); }
    // Taps captured in target frames: always when a drafter is loaded.
    bool p6_taps_on() const noexcept { return df != nullptr || nd16 != nullptr; }
    BufferView tap_view(uint32_t row0) const { return sc.taps.view(uint64_t(row0) * effective_tap_stride() * 2u); }

    // Ring ingest of `rows` committed target rows (taps rows r0..) at absolute positions pos0.. into the state's
    // drafter slot (caller's open frame).
    Status p6_ingest(const Qwen4SlotState* st, uint32_t r0, uint32_t rows, uint32_t pos0) {
        if ((df == nullptr && nd16 == nullptr) || rows == 0) return Status::Ok();
        if (nd16 != nullptr) {
            const uint32_t slot = state_index(st);
            const uint32_t ts = effective_tap_stride();
            for (uint32_t o = 0; o < rows; o += kNd16MaxIngestRows) {
                const uint32_t n = std::min(kNd16MaxIngestRows, rows - o);
                barrier();
                Q4_TRY(nd16->encode_ingest(*stream, slot, tap_view(r0 + o), ts, n, pos0 + o));
            }
            std::lock_guard<std::mutex> lk(state_mu);
            p6c.df_ingests += 1;
            p6c.df_ingest_rows += rows;
            return Status::Ok();
        }
        barrier();
        Q4_TRY(df->encode_ingest(*stream, state_index(st), tap_view(r0), df_ntaps * D, rows, pos0));
        std::lock_guard<std::mutex> lk(state_mu);
        p6c.df_ingests += 1;
        p6c.df_ingest_rows += rows;
        return Status::Ok();
    }

    // P6V FITQ wiring (create, after fq.init and before build_fp): effective switches = FitqOpts::p6v_* && the P6V
    // pipelines resolve (one representative probe per wrapper: every P6V kernel ships in the same shaders/common AIR).
    Status init_p6v() {
        const FitqOpts& o = fq.opts();
        Q4_TRY(fq_p6v_dec.init(*dev));
        Q4_TRY(fq_p6v_moe.init(*dev));
        Q4_TRY(fq_p6v_pf.init(*dev, &fq));
        FitqNaxP6vOpts no = fitq_nax_p6v_opts_from_env();
        no.enable = no.enable && o.p6v_dense_nax;
        no.a8 = false;  // A8 misses the 5e-3 gate: never reachable from the graph (no plan cell selects it either)
        Q4_TRY(fq_p6v_nax.init(*dev, &fq, no));
        auto has = [this](const char* name) {
            MetalPipeline p;
            return dev->get_pipeline(name, &p).ok();
        };
        const uint32_t ct8 = fitq_code_info(FitqCode::Plain8)->ct;
        p6v_dense_dec = o.p6v_dense_dec && fq_p6v_dec.has_kernel(static_cast<FitqP6vKernel>(ct8 * 4u)) &&
                        fq_p6v_dec.has_kernel(FitqP6vKernel::HeadArgmaxR1) &&
                        fq_p6v_dec.has_kernel(FitqP6vKernel::HeadLogitsR1);
        {
            MetalPipeline p;
            p6v_moe_dec = o.p6v_moe_dec && fq_p6v_moe.opts().enable &&
                          fq_p6v_moe.pipeline(FitqMoeP6vKernel::GuK4, &p).ok() &&
                          fq_p6v_moe.pipeline(FitqMoeP6vKernel::GuK1, &p).ok() &&
                          fq_p6v_moe.pipeline(FitqMoeP6vKernel::Dn, &p).ok() &&
                          fq_p6v_moe.pipeline(FitqMoeP6vKernel::Cb, &p).ok();
            const bool p6v_moe_grp = p6v_moe_dec && fq_p6v_moe.opts().grouped &&
                                     fq_p6v_moe.pipeline(FitqMoeP6vKernel::Group, &p).ok() &&
                                     fq_p6v_moe.pipeline(FitqMoeP6vKernel::GuGrpK4, &p).ok() &&
                                     fq_p6v_moe.pipeline(FitqMoeP6vKernel::GuGrpK1, &p).ok() &&
                                     fq_p6v_moe.pipeline(FitqMoeP6vKernel::DnGrp, &p).ok() &&
                                     fq_p6v_moe.pipeline(FitqMoeP6vKernel::GuOneK4, &p).ok() &&
                                     fq_p6v_moe.pipeline(FitqMoeP6vKernel::GuOneK1, &p).ok() &&
                                     fq_p6v_moe.pipeline(FitqMoeP6vKernel::DnOne, &p).ok();
            if (p6v_moe_dec && fq_p6v_moe.opts().grouped && !p6v_moe_grp) {
                FitqMoeP6vOpts mo = fq_p6v_moe.opts();
                mo.grouped = false;
                fq_p6v_moe.set_opts(mo);
            }
            p6v_dense_nax = o.p6v_dense_nax && no.enable && o.nax && nax_ready && !no_nax &&
                            fq_p6v_nax.pipeline(FitqNaxP6vKernel::BfU8Bm64n128, &p).ok() &&
                            fq_p6v_nax.pipeline(FitqNaxP6vKernel::BfStgT6Bm16n128, &p).ok();
        }
        p6v_moe_pf = o.p6v_moe_pf && o.nax && o.opt && nax_ready && !no_nax &&
                     has("dyn_fitq_moe_prefill_nax_scan_p6v") && has("dyn_fitq_moe_prefill_nax_gu_m32_p6v");
        p6v_fv = o.p6v_fv && p6v_dense_nax && !cfg.strict_rows_exact && !no_p6q_fast_verify;
        std::fprintf(stderr, "qwen4: P6V FITQ dense_dec=%d dense_nax=%d moe_dec=%d moe_grp=%d moe_pf=%d "
                             "pf_split_gu=%d fast_verify=%d\n",
                     int(p6v_dense_dec), int(p6v_dense_nax), int(p6v_moe_dec),
                     int(p6v_moe_dec && fq_p6v_moe.opts().grouped), int(p6v_moe_pf), int(p6v_moe_pf_split_gu),
                     int(p6v_fv));
        return Status::Ok();
    }
    // P6V Wave 3: the no-split gate_up activation (new default) changes MoE prefill numerics vs Wave 2 (split_gu = true),
    // so it carries its own bit: DYNAMO_P6V_FITQ_MOE_PF_SPLIT_GU=1 reproduces the Wave 2 mask (and SSD prefix caches).
    static constexpr uint32_t kP6vFpMoePfNoSplitGu = 8u;  // next free bit after qwen4_graph.hpp's kP6vFp* (1 / 2 / 4)
    uint32_t p6v_fp_mask() const noexcept {
        return (p6v_dense_dec ? kP6vFpDenseDec : 0u) | (p6v_dense_nax ? kP6vFpDenseNax : 0u) |
               (p6v_moe_pf ? kP6vFpMoePf : 0u) | (p6v_moe_pf && !p6v_moe_pf_split_gu ? kP6vFpMoePfNoSplitGu : 0u);
    }

    void p6_fill_build_fp(BuildFpInputs* b) const {
        b->fitq_container = fitq;
        if (fitq) {
            const FitqOpts& o = fq.opts();
            b->fitq_nax = o.nax && nax_ready && !no_nax;
            b->fitq_u8direct = o.u8direct;
            b->a8_prefill = o.a8_prefill;
            b->p6v_fitq = p6v_fp_mask();
        }
        b->dynamoq = dynamoq;
        if (dynamoq) {
            const DqOpts& o = dq.opts();
            b->dq_no_nax = !(o.nax && nax_ready && !no_nax && dq_moe_nax_ready);
            b->dq_no_i2_nax = !o.i2_nax || !dq_has_i2_nax;
            b->dq_no_fused_wht = !o.fused_wht;
            b->dq_no_shared_rot = no_dq_shared_rot;
            b->dq_a8_prefill = o.a8_prefill;
            b->p6q_a8_dense = p6q_a8_dense;
            b->p6q_a8_moe = p6q_a8_moe;
            b->p6w_a8_moe_gu = p6w_a8_moe_gu;
        }
        b->mtp_sidecar = w->mtp_from_sidecar && mtp_active;
        b->sidecar_fp = w->sidecar_fp;
        b->p6_spec = p6_has_dflash2() || p6_has_nd16();
        b->p6_mode = p6_mode;
        b->df_warm = p6_df_warm;
        b->tap_fuse = p6_tap_fuse;
        b->p6_nd16 = p6_has_nd16();
        b->p6_no_tree16 = no_p6d_tree16;
        b->p6_no_tree_branch = no_p6d_tree_branch;
        p6_fill_drafter_fp(b);
    }

    // M5 predicates (one definition each: the descriptor writer and the encoder must agree).
    bool batch_qsa() const noexcept { return !no_m4_batch_conv && !no_m5_replay_all && mc.num_full() > 0; }
    bool use_q4() const noexcept { return q4_draft_ok && !w->fitq && !no_m5_mtp_q4_head && k.opts().m5_q4_draft; }

    // =========================================================================================================
    // M5 PLE gather: precomputed BF16 LUT, persistent worker pool, overlapped next-chunk prefetch
    // =========================================================================================================
    bool pool_ready() const noexcept { return !pool.threads.empty(); }

    void pool_start() {
        if (pool_ready()) return;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.quit = false;
        }
        try {
            pool.threads.reserve(kPleWorkerThreads);
            for (uint32_t i = 0; i < kPleWorkerThreads; ++i) pool.threads.emplace_back([this] { pool_worker(); });
        } catch (...) {
            pool_stop(); // partial start: join what started; gathers stay synchronous
        }
    }

    void pool_stop() noexcept {
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.quit = true;
        }
        pool.cv_work.notify_all();
        for (std::thread& t : pool.threads) {
            if (t.joinable()) t.join();
        }
        pool.threads.clear();
    }

    // Dequantise rows [r0, r1) of a gather (row ids precomputed). false: a row id is outside the table.
    bool ple_dequant_rows(const uint32_t* row_ids, uint32_t r0, uint32_t r1, uint16_t* out) const noexcept {
        const PleWeights& P = w->ple;
        const uint32_t hd = P.head_dim, nh = mc.ple.num_heads, Pd = mc.ple.embed_dim;
        if (w->dynamoq) {
            // P6 Phase C Row_Int4: unwired host-pointer table, bf16(rA(float(q) * f16(s[row]))) per element.
            for (uint32_t r = r0; r < r1; ++r) {
                for (uint32_t h = 0; h < nh; ++h) {
                    const uint32_t row = row_ids[size_t(r) * QW4_PLE_HEADS + h];
                    if (row >= P.table_rows) return false;
                    w->dq_ple_row_bf16(row, out + size_t(r) * Pd + size_t(h) * hd);
                }
            }
            return true;
        }
        if (w->fitq) {
            // P6 FITQ int8row: 128-shard host-pointer table, bf16(rA((u8 - 128) * f16(scale[row]))) per element.
            for (uint32_t r = r0; r < r1; ++r) {
                for (uint32_t h = 0; h < nh; ++h) {
                    const uint32_t row = row_ids[size_t(r) * QW4_PLE_HEADS + h];
                    if (row >= P.table_rows) return false;
                    w->fitq_ple_row_bf16(row, out + size_t(r) * Pd + size_t(h) * hd);
                }
            }
            return true;
        }
        for (uint32_t r = r0; r < r1; ++r) {
            for (uint32_t h = 0; h < nh; ++h) {
                const uint32_t row = row_ids[size_t(r) * QW4_PLE_HEADS + h];
                if (row >= P.table_rows) return false;
                const uint8_t* src = P.table + uint64_t(row) * hd;
                uint16_t* dst = out + size_t(r) * Pd + size_t(h) * hd;
                for (uint32_t d = 0; d < hd; ++d) dst[d] = ple_bf16_lut[src[d]];
            }
        }
        return true;
    }

    // Shards are claimed under the mutex together with the job they belong to, so a late worker can never pick up
    // a shard of the next job while reading the previous job's fields.
    void pool_worker() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(pool.mu);
        for (;;) {
            pool.cv_work.wait(lk, [&] { return pool.quit || pool.gen != seen; });
            if (pool.gen == seen) return; // quit with no unseen job
            seen = pool.gen;
            while (pool.busy && pool.claimed < pool.shards) {
                const uint32_t s = pool.claimed++;
                const uint32_t r0 = s * pool.shard_rows, r1 = std::min(pool.rows, r0 + pool.shard_rows);
                const uint32_t* ids = pool.row_ids;
                uint16_t* out = pool.out;
                lk.unlock();
                const bool ok = ple_dequant_rows(ids, r0, r1, out);
                lk.lock();
                pool.bad = pool.bad || !ok;
                if (++pool.done == pool.shards) {
                    pool.busy = false;
                    pool.t_end = Clock::now();
                    pool.cv_done.notify_all();
                }
            }
        }
    }

    // Publish a gather job (the pool must be idle: every caller waits for the previous job first).
    void pool_submit(const uint32_t* row_ids, uint32_t rows, uint16_t* out, uint32_t min_shard_rows = 8u) {
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.row_ids = row_ids;
            pool.out = out;
            pool.rows = rows;
            pool.shard_rows =
                std::max<uint32_t>(min_shard_rows, (rows + 4u * kPleWorkerThreads - 1u) / (4u * kPleWorkerThreads));
            pool.shards = (rows + pool.shard_rows - 1u) / pool.shard_rows;
            pool.claimed = 0;
            pool.done = 0;
            pool.bad = false;
            pool.busy = true;
            ++pool.gen;
        }
        pool.cv_work.notify_all();
    }

    // Wait for the in-flight job; returns false if a row id was out of range.
    bool pool_wait(Clock::time_point* t_end) {
        std::unique_lock<std::mutex> lk(pool.mu);
        pool.cv_done.wait(lk, [&] { return !pool.busy; });
        if (t_end != nullptr) *t_end = pool.t_end;
        return !pool.bad;
    }

    void add_ple_ns(Clock::time_point t0, Clock::time_point t1) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        ple_gather_ns.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, ns)), std::memory_order_relaxed);
    }

    // Join an in-flight prefetch (it stays consumable when it succeeded). Called on every prefill_run exit.
    void ple_prefetch_wait() {
        if (!pf.pending) return;
        Clock::time_point te{};
        const bool ok = pool_wait(&te);
        pf.pending = false;
        pf.ready = ok; // a bad row id: dropped here, the synchronous gather reports the error
        add_ple_ns(pf.t0, te);
    }

    void ple_prefetch_discard() {
        ple_prefetch_wait();
        pf.ready = false;
    }

    // Overlapped gather of the NEXT prompt chunk (rows ids[0, rows) after context ctx) into the staging buffer the
    // next next_ple_stage() returns, while the GPU runs the current chunk. The ids are copied (engine-owned).
    void ple_prefetch_spawn(const int32_t* ids, uint32_t rows, const int32_t ctx[2]) {
        if (no_m5_ple_opt || !pool_ready() || !mc.ple.present || rows < kPleParallelMinRows || rows > RX) return;
        ple_prefetch_discard();
        pf.t0 = Clock::now();
        std::memcpy(pf.ids.data(), ids, size_t(rows) * 4u);
        pf.rows = rows;
        pf.ctx[0] = ctx[0];
        pf.ctx[1] = ctx[1];
        pf.stage = ple_stage;
        uint32_t* rid = ple_row_ids[pf.stage].data();
        ple_ngram_row_ids_cpu(pf.ids.data(), rows, pf.ctx, mc.eos_id, w->ple.consts, rid);
        pool_submit(rid, rows, static_cast<uint16_t*>(sc.ple_e[pf.stage].host_ptr));
        pf.pending = true;
        pf.ready = false;
    }

    // Consume the prefetch for a pass of `rows` ids after context ctx: valid iff it targets the next staging buffer,
    // covers >= rows rows and was gathered from the same ids prefix and context (n-gram row ids are causal, so a
    // prefix of the prefetched rows is exactly the pass's gather). On a hit the staging ring advances to it.
    bool ple_prefetch_take(const int32_t* ids, uint32_t rows, const int32_t ctx[2], uint32_t* stage) {
        ple_prefetch_wait();
        const bool hit = pf.ready && pf.stage == ple_stage && rows <= pf.rows && pf.ctx[0] == ctx[0] &&
                         pf.ctx[1] == ctx[1] && std::memcmp(pf.ids.data(), ids, size_t(rows) * 4u) == 0;
        pf.ready = false;
        if (!hit) return false;
        *stage = ple_stage;
        ple_stage = (ple_stage + 1u) % kPleStagingBuffers;
        return true;
    }

    // =========================================================================================================
    // Setup
    // =========================================================================================================
    Status alloc_rt(uint64_t bytes, MetalBuffer* out) {
        Q4_TRY(dev->alloc_shared(std::max<uint64_t>(bytes, 256), 16384, out));
        if (out->host_ptr == nullptr) return Status::Err(ErrorCode::BackendError, "qwen4: scratch not host visible");
        std::memset(out->host_ptr, 0, static_cast<size_t>(out->size));
        runtime_buffers.push_back(*out);
        w->track_buffer(*out);
        scratch_bytes += out->size;
        return Status::Ok();
    }

    // P6V FITQ scratch (FITQ bundles; every buffer from alloc_rt, i.e. host-zeroed once: the FitqGemvP6v arrival
    // counters start at 0 and self-reset afterwards). Sized from the loaded FITQ projections:
    //   fq_p6v_ws[8]      : FitqGemvP6v counters + split partials, max over STRICT rot_out = 128 shapes (plan split)
    //   fq_p6v_head_ws    : plain8 lm_head fused-argmax counter + per-block (value, id)
    //   fq_p6v_wdec       : decode-once int8 [n, k] of the largest packed dense weight (Dev64 / Dev16 routes)
    //   fq_p6v_lm_nax_ws  : BM=16 lm_head NAX argmax workspace for kMaxTreeRows rows (Fast-Verify)
    //   fq_p6v_gu         : FitqMoeP6v gate_up output [kMaxDecodeBatch * top_k, 2 d_ff] BF16 (y reuses sc.m_ye)
    Status init_p6v_scratch() {
        uint64_t gemv_ws = 0, wdec = 0;
        auto size_lin = [&](const FitqLin& q) {
            if (!q.valid()) return;
            const FitqCodeInfo* ci = fitq_code_info(q.w.code);
            if (ci == nullptr) return;
            if (p6v_dense_dec && q.w.rot_out == 128u && (q.w.n % kFitqP6vBlock) == 0u) {
                const FitqP6vPlan pl = fq_p6v_dec.plan(q.w.code, q.w.n, q.w.k);
                if (pl.split_k != 0u) gemv_ws = std::max(gemv_ws, fitq_p6v_gemv_workspace_bytes(q.w.n, pl.split_k));
            }
            if (p6v_dense_nax && !ci->plain) wdec = std::max<uint64_t>(wdec, uint64_t(q.w.n) * q.w.k);
        };
        auto size_layer = [&](const LayerWeights& L) {
            for (const FitqLin* q : {&L.gdn.fq_qkv, &L.gdn.fq_z, &L.gdn.fq_b, &L.gdn.fq_a, &L.gdn.fq_out, &L.attn.fq_q,
                                     &L.attn.fq_k, &L.attn.fq_v, &L.attn.fq_o, &L.attn.fq_idx_qk, &L.moe.fq_router,
                                     &L.moe.fq_sh_gate, &L.moe.fq_sh_up, &L.moe.fq_sh_down, &L.moe.fq_sh_gate_scalar}) {
                size_lin(*q);
            }
        };
        for (const LayerWeights& L : w->layers) size_layer(L);
        if (w->mtp.present) size_layer(w->mtp.layer);
        const uint64_t before = scratch_bytes;
        if (gemv_ws != 0u) {
            for (MetalBuffer& b : sc.fq_p6v_ws) Q4_TRY(alloc_rt(gemv_ws, &b));
        }
        const FitqLin& h = w->fq_lm_head;
        if (p6v_dense_dec && h.valid() && h.w.code == FitqCode::Plain8 && h.w.rot_out == 1u) {
            Q4_TRY(alloc_rt(fitq_p6v_head_workspace_bytes(h.w.n), &sc.fq_p6v_head_ws));
        }
        if (wdec != 0u) Q4_TRY(alloc_rt(wdec, &sc.fq_p6v_wdec));
        if (p6v_fv && h.valid() && h.w.code == FitqCode::Plain8 && h.w.rot_out == 1u) {
            Q4_TRY(alloc_rt(fitq_nax_p6v_argmax_workspace_bytes(kMaxTreeRows, h.w.k, h.w.n), &sc.fq_p6v_lm_nax_ws));
        }
        if (p6v_moe_dec) {
            Q4_TRY(alloc_rt(fitq_moe_p6v_gu_bytes(kMaxDecodeBatch, mc.top_k, mc.moe_inter), &sc.fq_p6v_gu));
        }
        std::fprintf(stderr, "qwen4: P6V FITQ scratch %.1f MiB (gemv ring 8 x %.2f MiB, wdec %.1f MiB)\n",
                     double(scratch_bytes - before) / 1048576.0, double(gemv_ws) / 1048576.0,
                     double(wdec) / 1048576.0);
        return Status::Ok();
    }

    Status init_scratch() {
        const uint64_t r = RX;
        const uint64_t Hv = mc.lin_v_heads, C = mc.gdn_conv_dim(), Hq = mc.num_heads, Hk = mc.num_kv_heads;
        const uint64_t hd = mc.head_dim, ih = mc.idx_heads, rank = mc.hc_lowrank, E = mc.num_experts;
        const uint64_t K = mc.top_k, Iff = mc.moe_inter, Is = mc.shared_inter;
        const uint64_t Mb = kMaxDecodeBatch;                 // moe_layer rows per call (roofline path)
        const uint64_t Mr = std::max<uint64_t>(r, Mb);       // router / shared-expert rows (NAX: whole pass)
        const uint64_t Rs = qsa_row_block, bg = mc.budget_groups();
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
            Q4_TRY(alloc_rt(uint64_t(mc.num_gdn()) * kMaxDecodeBatch * sizeof(Qw4GdnBatchSlot), &sc.gdn_slots));
            Q4_TRY(alloc_rt(uint64_t(mc.num_gdn()) * kMaxDecodeBatch * sizeof(Qw4GdnConvBatchSlot), &sc.gdn_conv_slots));
            Q4_TRY(alloc_rt(uint64_t(mc.num_gdn()) * kMaxDecodeBatch * sizeof(Qw4GdnConvBatchGatesSlot),
                            &sc.gdn_conv_rec_slots));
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
            Q4_TRY(alloc_rt(uint64_t(kMaxDecodeBatch) * sizeof(Qw4AttnSlot), &sc.attn_slots));
            Q4_TRY(alloc_rt(uint64_t(NP) * kMaxDecodeBatch * sizeof(Qw4KvAppendBatchSlot), &sc.kv_append_slots));
            Q4_TRY(alloc_rt(uint64_t(mc.num_full()) * verify_keep_rows() * (ih + 1) * 128 * 2, &sc.ikeep));
            if (!no_m5_replay_all) {
                Q4_TRY(alloc_rt(uint64_t(NP) * kMaxDecodeBatch * sizeof(Qw4QsaBatchSlot), &sc.qsa_slots));
            }
        }
        Q4_TRY(alloc_rt(Mr * E * 2, &sc.m_logits));
        Q4_TRY(alloc_rt(Mr * K * 4, &sc.m_ids));
        Q4_TRY(alloc_rt(Mr * K * 2, &sc.m_w));
        Q4_TRY(alloc_rt(Mr * E * 4, &sc.m_probs));
        Q4_TRY(alloc_rt(Mb * K * 4, &sc.m_union));
        Q4_TRY(alloc_rt(16, &sc.m_ucount));
        Q4_TRY(alloc_rt(Mb * K * Iff * 2, &sc.m_h));
        Q4_TRY(alloc_rt(Mb * K * D * 2, &sc.m_ye));
        Q4_TRY(alloc_rt(Mr * Is * 2, &sc.m_shg));
        Q4_TRY(alloc_rt(Mr * Is * 2, &sc.m_shu));
        Q4_TRY(alloc_rt(Mr * Is * 2, &sc.m_shh));
        Q4_TRY(alloc_rt(Mr * D * 2, &sc.m_sho));
        Q4_TRY(alloc_rt(Mr * 2, &sc.m_shgate));
        if (mc.ple.present) {
            const uint64_t P = mc.ple.embed_dim;
            for (auto& e : sc.ple_e) Q4_TRY(alloc_rt(r * P * 2, &e));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_kp));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_kn));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_qn));
            Q4_TRY(alloc_rt(r * D * 2, &sc.ple_v));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_g));
            Q4_TRY(alloc_rt(r * W * 2, &sc.ple_gn));
            for (auto& v : ple_row_ids) v.assign(size_t(RX) * QW4_PLE_HEADS, 0u);
            pf.ids.assign(RX, 0);
            Q4_TRY(alloc_rt(uint64_t(kMaxDecodeBatch) * sizeof(Qw4PleConvBatchSlot), &sc.ple_conv_slots));
        }
        Q4_TRY(alloc_rt(r * D * 2, &sc.h));
        Q4_TRY(alloc_rt(uint64_t(kLogitRowBlock) * V * 4, &sc.logits));
        Q4_TRY(alloc_rt(256, &sc.am_ids));
        Q4_TRY(alloc_rt(256, &sc.am_vals));
        Q4_TRY(alloc_rt(QW4_ROT_PAIRS * 4, &sc.inv_freq));
        rope_inv_freq_fp32(mc.rope_theta, static_cast<float*>(sc.inv_freq.host_ptr));
        if (nax_ready && !no_nax) {
            uint64_t ws = nax_moe_workspace_bytes(RX, mc.top_k, mc.num_experts, D, mc.moe_inter);
            if (fitq) ws = std::max(ws, fitq_moe_workspace_bytes(RX, mc.top_k, D, mc.moe_inter, mc.num_experts));
            if (fitq && p6v_moe_pf) {
                // P6V unified-tile MoE prefill (x' FP32, hi/lo BF16 activations, gu, hs, y_sorted for RX rows).
                const uint64_t pf = fitq_moe_prefill_p6v_workspace_bytes(RX, mc.top_k, D, mc.moe_inter, mc.num_experts);
                if (pf > ws) {
                    std::fprintf(stderr, "qwen4: P6V FITQ MoE prefill grows the NAX workspace %.1f -> %.1f MiB\n",
                                 double(ws) / 1048576.0, double(pf) / 1048576.0);
                }
                ws = std::max(ws, pf);
            }
            if (dynamoq && dq_moe_nax_ready) {
                ws = std::max(ws, dq_moe_nax_workspace_bytes(RX, mc.top_k, mc.num_experts, D, mc.moe_inter));
            }
            if (mc.num_gdn() > 0) ws = std::max(ws, nax_gdn_workspace_bytes(RX, mc.lin_v_heads, mc.lin_k_heads));
            // P6o: T16x64 split-K partials of the fused HcRead (decode_batch / FP8 batch passes, <= kMaxDecodeBatch rows;
            // T64x64 prompt passes need none). Without them hc_read_nax runs the single-pass 16x64 down (0-bit).
            ws = std::max(ws, nax_hc_read_workspace_bytes(kMaxDecodeBatch, mc.hc_lowrank, NaxDenseTile::T16x64));
            Q4_TRY(alloc_rt(ws, &sc.nax_ws));
        }
        if (fitq) {
            const uint64_t qk_w = (ih + 1) * 128;
            fq_kmax = static_cast<uint32_t>(std::max<uint64_t>({D, Hv * 128, Hq * hd, Is, Iff, mc.ple.embed_dim}));
            fq_nmax = static_cast<uint32_t>(std::max<uint64_t>({V, C, Hv * 128, 2 * Hq * hd, Hk * hd, qk_w, E, D, Is,
                                                               2 * Iff, W}));
            Q4_TRY(alloc_rt(fq_ws_bytes(), &sc.fq_ws));
            Q4_TRY(alloc_rt(fitq_moe_decode_ws_bytes(std::max<uint32_t>(kMaxTokensPerStep, kMaxDecodeBatch),
                                                     mc.top_k, mc.moe_inter, 4),
                            &sc.fq_moe_dec_ws));
            Q4_TRY(init_p6v_scratch());
        }
        if (dynamoq) {
            // Rotation slots sized for the widest DynamoQ K; split-K partial slots for the widest fixed split (the
            // split never depends on the row count, so max_gemv_rows() bounds every chunk: 16, or 8 when rolled back).
            dq_kmax = 0;
            dq_nmax = 0;
            dq_part_bytes = 256;
            dq_lin_ws_bytes = 0;
            const bool lin_ws = nax_ready && !no_nax && dq.opts().nax && (no_dq_shared_rot || dq.opts().a8_prefill);
            const uint64_t gemv_rows_cap = dq.max_gemv_rows();
            const uint64_t part_rows_cap = std::max<uint64_t>(gemv_rows_cap, kDqNaxBm16MaxRows);
            auto size_lin = [&](const DqLin& q) {
                dq_kmax = std::max(dq_kmax, q.w.k);
                dq_nmax = std::max(dq_nmax, q.w.n);
                const uint64_t sk = std::max<uint64_t>(dq_gemv_split_k(q.w.n, q.w.k, q.w.bits),
                                                       dq_p6r_max_split(q.w.bits, q.w.n, q.w.k));
                if (sk > 1u) dq_part_bytes = std::max<uint64_t>(dq_part_bytes, sk * part_rows_cap * q.w.n * 4u);
                if (lin_ws) {
                    dq_lin_ws_bytes = std::max(dq_lin_ws_bytes, DqKernels::workspace_bytes(RX, q.w.k, q.w.n, q.w.bits));
                }
            };
            w->for_each_dq_lin(size_lin);
            for (const DqLin* q : {&p6o_fc_e, &p6o_fc_h, &p6o_mtp_layer.attn.dq_q, &p6o_mtp_layer.attn.dq_o}) {
                if (q->valid()) size_lin(*q);  // P6o converted MTP projections (init_p6o_mtp_quant ran before)
            }
            dq_kmax = std::max<uint32_t>(dq_kmax, D);
            for (uint32_t i = 0; i < 2; ++i) {
                Q4_TRY(alloc_rt(r * dq_kmax * 4u, &sc.dq_xf[i]));
                Q4_TRY(alloc_rt(r * dq_kmax * 2u, &sc.dq_xb[i]));
                Q4_TRY(alloc_rt(dq_part_bytes, &sc.dq_part[i]));
            }
            if (p6q_a8_dense || p6q_a8_moe || p6w_a8_moe_gu || p6r_fv_a8_hook()) {
                // P6Q A8: int8 q [RX, Kmax] + F32 s_x [RX, Kmax / 128] per slot (DqKernels::wht_i8s_prefill layout).
                for (uint32_t i = 0; i < 2; ++i) {
                    Q4_TRY(alloc_rt(r * dq_kmax, &sc.dq_a8q[i]));
                    Q4_TRY(alloc_rt(r * ((dq_kmax + 127u) / 128u) * 4u, &sc.dq_a8sx[i]));
                }
            }
            if (dq_lin_ws_bytes != 0) Q4_TRY(alloc_rt(dq_lin_ws_bytes, &sc.dq_lin_ws));
            Q4_TRY(alloc_rt(QW4_DQ_PLAN_BYTES, &sc.dq_moe_plan));
            Q4_TRY(alloc_rt(uint64_t(QW4_DQ_MOE_MAX_PAIRS) * Iff * 4u, &sc.dq_moe_ht));
            Q4_TRY(alloc_rt(uint64_t(kMaxDecodeBatch) * D * 2u, &sc.dq_head_x));
        }
        if (df != nullptr || nd16 != nullptr) {
            // P6 AttnNext (+ optional X_39 pre-mixer) taps [RX, effective_tap_stride()] BF16 + drafter block ids.
            Q4_TRY(alloc_rt(uint64_t(RX) * effective_tap_stride() * 2u, &sc.taps));
            Q4_TRY(alloc_rt(uint64_t(std::max<uint32_t>({kDfMaxBlock, kNd16BlockSize, kMaxTreeRows})) * 4u *
                                  (nd16 != nullptr ? Qwen4SpecGate::kMaxSlots : 1u),
                              &sc.df_ids));
            if (nd16 != nullptr) {
                Q4_TRY(alloc_rt(uint64_t(Qwen4SpecGate::kMaxSlots) * kMaxTreeRows * 2u * 4u, &sc.bs_top_ids));
                Q4_TRY(alloc_rt(uint64_t(Qwen4SpecGate::kMaxSlots) * kMaxTreeRows * 2u * 4u, &sc.bs_top_probs));
            }
            if (df != nullptr) {
                const uint64_t t16_r = kDfMaxBlock - 1u;
                const uint64_t t16_b = top16_blocks(V);
                Q4_TRY(alloc_rt(t16_r * t16_b * 16u * 4u, &sc.df_t16_bval));
                Q4_TRY(alloc_rt(t16_r * t16_b * 16u * 4u, &sc.df_t16_bid));
                Q4_TRY(alloc_rt(t16_r * 16u * 4u, &sc.df_t16_val));
                Q4_TRY(alloc_rt(t16_r * 16u * 4u, &sc.df_t16_id));
            }
            if (p6_has_nd16() && !no_p6d_tree16) {
                Q4_TRY(alloc_rt(uint64_t(kMaxTreeRows) * effective_tap_stride() * 2u, &sc.tree_taps_tmp));
            }
        }
        if (tree16_infra() && mc.num_full() > 0) {
            // Tree verify K / V stash (per full layer, compacted into the pool at commit) + virtual QSA keys + slots.
            const uint64_t frows = uint64_t(mc.num_full()) * kMaxTreeRows;
            Q4_TRY(alloc_rt(frows * Hk * hd * 2u, &sc.tree_k));
            Q4_TRY(alloc_rt(frows * Hk * hd * 2u, &sc.tree_v));
            Q4_TRY(alloc_rt(uint64_t(kMaxTreeRows) * 4u * QW4_QSA_DIM * 2u, &sc.tree_virt_qsa));
            Q4_TRY(alloc_rt(uint64_t(kMaxTreeRows) * sizeof(Qw4AttnSlot), &sc.tree_attn_slots));
        }
        if (p6q_tree_infra) {
            // P6Q Tree-MTP drafting: per-node MTP streams Y [16, W], one level's mixer rows [4, D] and the top-B head
            // scratch for kMtpTreeMaxLevelRows rows (B = kMtpTreeMaxB).
            const uint32_t lr = kMtpTreeMaxLevelRows;
            Q4_TRY(alloc_rt(uint64_t(kMaxTreeRows) * W * 2u, &sc.mtree_y));
            Q4_TRY(alloc_rt(uint64_t(lr) * D * 2u, &sc.mtree_h));
            Q4_TRY(alloc_rt(mtp_topk_xq_bytes(D, lr), &sc.mtree_xq));
            Q4_TRY(alloc_rt(mtp_topk_blk_bytes(V, kMtpTreeMaxB, lr), &sc.mtree_bval));
            Q4_TRY(alloc_rt(mtp_topk_blk_bytes(V, kMtpTreeMaxB, lr), &sc.mtree_bid));
            Q4_TRY(alloc_rt(mtp_topk_lse_bytes(V, lr), &sc.mtree_lse));
            Q4_TRY(alloc_rt(uint64_t(lr) * sizeof(MtpTopkRow), &sc.mtree_out));
        }
        if (mtp_active) {
            Q4_TRY(alloc_rt(r * D * 2, &sc.me));
            Q4_TRY(alloc_rt(r * D * 2, &sc.men));
            Q4_TRY(alloc_rt(r * D * 2, &sc.mehat));
            Q4_TRY(alloc_rt(r * W * 2, &sc.mn));
            Q4_TRY(alloc_rt(r * 4, &sc.mids));
            Q4_TRY(alloc_rt(3 * r * 4, &sc.mpos));
            Q4_TRY(alloc_rt(r * D * 2, &sc.mh));
            Q4_TRY(alloc_rt(uint64_t(kLogitRowBlock) * V * 4, &sc.mlogits));
            Q4_TRY(alloc_rt(256, &sc.mdraft));
            Q4_TRY(alloc_rt(r * HC * 2, &sc.ones));
            auto* one = static_cast<uint16_t*>(sc.ones.host_ptr);
            for (uint64_t i = 0; i < r * HC; ++i) one[i] = 0x3F80u; // BF16 1.0: HcWrite with inj = 1 is a plain add
            Q4_TRY(alloc_rt(QW4_QSA_RATIO * QW4_QSA_DIM * 2, &sc.mtail_keep));
            Q4_TRY(alloc_rt(QW4_QSA_RATIO * QW4_QSA_DIM * 2, &sc.mtail_next));
            // T > 0 draft distributions: kMaxSpecKSampled rows (the GPU Mode B verify serves R <= 8; the linear R <= 16
            // chain is greedy-only, so q never needs kMaxSpecKLinearR16 rows: no extra wired V-sized rows per row of k).
            // sc.mlogits (kLogitRowBlock = 64 rows) / sc.mdraft (64 ids) / sc.mids / sc.mpos (RX rows) already cover the
            // R <= 16 chain + fused next chain (m + next_k - 1 <= 30 MTP rows).
            static_assert(kLogitRowBlock >= kMaxSpecKLinearR16, "sc.mlogits rows cover the linear R16 draft chain");
            static_assert(64u >= kMaxSpecRowsLinearR16, "sc.mdraft (256 B) / am_ids cover R16 ids");
            Q4_TRY(alloc_rt(uint64_t(kMaxSpecKSampled) * V * 4, &sc.qprobs));
            Q4_TRY(alloc_rt(Qwen4Kernels::sample_scratch_bytes(kSampleProbsMaxRows, 1u), &sc.samp_scratch));
            Q4_TRY(alloc_rt(256, &sc.mb_tokens));
            Q4_TRY(alloc_rt(256, &sc.mb_count));
        }
        kvv.resize(NP);
        return Status::Ok();
    }

    bool can_dq_screen_cfg() const noexcept {
        const bool dim_ok = (D == 512u || D == 1024u || D == 2048u);
        return !no_screen && p6f_dq_head_screen && k.opts().p6f_dq_head_screen && dynamoq &&
               w->dq_lm_head.valid() && w->dq_lm_head.w.bits == 8u && w->dq_lm_head.rot == 128u &&
               dim_ok && (D % 128u) == 0 && a16(w->dq_lm_head.w.q) &&
               dq_gemv_split_k(V, D, 8u) == 1u && dq_gemv_sg_split(V, D, 8u, 1u) == 1u;
    }

    // HeadScreen operand (contract M3 §HeadScreen): FP8 lm_head copy (or DynamoQ Q4-g64 + L2 err) + per-row
    // error bound, quantised once at startup. Only the d in {512, 1024, 2048} screen kernels exist; other
    // geometries keep the full GEMV path.
    // M5: the screen scratch holds kMaxDecodeBatch rows (head_screen_argmax_batch: verify R = k + 1 / decode_batch
    // B >= 2; 1 row under DYNAMO_NO_M5_BATCH_SCREEN), and with MTP active the Q4-g64 draft head is quantised once.
    Status init_head_screen() {
        screen_ok = false;
        dq_screen_ok = false;
        q4_draft_ok = false;
        q4_shortlist_ok = false;
        q4_shortlist_v = 0u;
        q2_draft_ok = false;
        q2_rotated = false;
        q1_draft_ok = false;
        q1_rotated = false;
        const bool dim_ok = (D == 512u || D == 1024u || D == 2048u);
        const bool can_screen = !no_screen && !w->fitq && w->lm_head.valid() && dim_ok && (D % 16u) == 0 &&
                                a16(w->lm_head);
        const bool can_dq_screen = can_dq_screen_cfg() && dq_xt_view(0, 0, 1, D).valid();
        const bool fitq_q4_head = w->fitq && w->fq_lm_head.valid() && w->fq_lm_head.w.code == FitqCode::Plain8 &&
                                  w->fq_lm_head.w.rot_out == 1u && a16(w->fq_lm_head.w.streams);
        const bool bf16_q4_head = !w->fitq && w->lm_head.valid() && a16(w->lm_head);
        // P6 Phase C: the WHT-INT8 lm_head is re-quantised to Q4-g64 (~270 MB on the 35B) IN ITS ROTATED BASIS; every
        // Q4 consumer (MTP picks, DFlash2 block logits, DynamoQ HeadScreen) rotates its input with σ_lm first.
        const bool dq_q4_head = w->dynamoq && w->dq_lm_head.valid() && w->dq_lm_head.w.bits == 8u &&
                                w->dq_lm_head.rot == 128u && (D % 128u) == 0 && a16(w->dq_lm_head.w.q) &&
                                sc.dq_head_x.valid();
        const bool want_q4 = ((mtp_active && !w->fitq && !no_m5_mtp_q4_head) || (df != nullptr && !no_p6b_df_opt)) &&
                             k.opts().m5_q4_draft && dim_ok && (D % 64u) == 0 &&
                             (fitq_q4_head || bf16_q4_head || dq_q4_head);
        const bool want_q2 = p6i_q2_draft && mtp_active && !w->fitq && !no_m5_mtp_q4_head &&
                             k.opts().m5_q4_draft && dim_ok && (D % 64u) == 0 && (bf16_q4_head || dq_q4_head);
        const bool have_q4 = want_q4 || can_dq_screen;
        q4_rotated = false;
        if (!can_screen && !have_q4 && !want_q2) return Status::Ok();
        if (can_screen || can_dq_screen) {
            const uint64_t hr = (can_dq_screen || no_m5_batch_screen) ? 1u : kMaxDecodeBatch;
            if (can_screen) {
                Q4_TRY(alloc_rt(uint64_t(V) * D, &sc.head_q));
                Q4_TRY(alloc_rt(uint64_t(V) * 4, &sc.head_scale));
            }
            Q4_TRY(alloc_rt(uint64_t(V) * 4, &sc.head_err));
            Q4_TRY(alloc_rt(hr * V * 4, &sc.hs_hi));
            Q4_TRY(alloc_rt(hr * head_screen_blocks(V) * 4, &sc.hs_blk));
            Q4_TRY(alloc_rt(hr * kHeadScreenChunks * kHeadScreenCap * 4, &sc.hs_cand));
            Q4_TRY(alloc_rt(hr * kHeadScreenChunks * 4, &sc.hs_ccnt));
            Q4_TRY(alloc_rt(hr * kHeadScreenCap * 4, &sc.hs_list));
            Q4_TRY(alloc_rt(hr * 16, &sc.hs_hdr));
            Q4_TRY(alloc_rt(16, &sc.hs_ind));
            Q4_TRY(alloc_rt(hr * 8, &sc.hs_info));
        }
        if (have_q4) {
            Q4_TRY(alloc_rt(head_q4_bytes(V, D), &sc.head_q4));
            Q4_TRY(alloc_rt(head_q4_scale_bytes(V, D), &sc.head_q4_scale));
        }
        if (want_q2) {
            Q4_TRY(alloc_rt(head_q2_bytes(V, D), &sc.head_q2));
            Q4_TRY(alloc_rt(head_q4_scale_bytes(V, D), &sc.head_q2_scale));
        }
        if ((want_q4 || want_q2) && mtp_active) {
            Q4_TRY(alloc_rt(uint64_t(head_q4_blocks(V)) * 4, &sc.hq4_blk_val));
            Q4_TRY(alloc_rt(uint64_t(head_q4_blocks(V)) * 4, &sc.hq4_blk_id));
        }
        const bool want_sl = want_q4 && mtp_active && !no_p6m_mtp_shortlist && p6m_mtp_shortlist_v > 0u &&
                             p6m_mtp_shortlist_v < V;
        const uint32_t sl_v = want_sl ? p6m_mtp_shortlist_v : 0u;
        if (want_sl) {
            Q4_TRY(alloc_rt(head_q4_bytes(sl_v, D), &sc.head_q4_sl));
            Q4_TRY(alloc_rt(head_q4_scale_bytes(sl_v, D), &sc.head_q4_sl_scale));
            Q4_TRY(alloc_rt(uint64_t(sl_v) * 4u, &sc.head_q4_sl_ids));
            std::vector<uint32_t> specials;
            auto add_spec = [&](uint32_t id) {
                if (id < V && std::find(specials.begin(), specials.end(), id) == specials.end()) {
                    specials.push_back(id);
                }
            };
            if (mc.eos_id >= 0) add_spec(static_cast<uint32_t>(mc.eos_id));
            if (mc.bos_id >= 0) add_spec(static_cast<uint32_t>(mc.bos_id));
            for (uint32_t id = 248044u; id < std::min<uint32_t>(V, 248100u); ++id) add_spec(id);
            const uint32_t target_freq = sl_v > specials.size() ? sl_v - static_cast<uint32_t>(specials.size()) : 0u;
            std::vector<uint32_t> sl_ids;
            sl_ids.reserve(sl_v);
            for (uint32_t id = 0u; id < V && sl_ids.size() < target_freq; ++id) {
                if (std::find(specials.begin(), specials.end(), id) == specials.end()) sl_ids.push_back(id);
            }
            for (uint32_t id : specials) {
                if (sl_ids.size() < sl_v) sl_ids.push_back(id);
            }
            std::sort(sl_ids.begin(), sl_ids.end());
            std::memcpy(sc.head_q4_sl_ids.host_ptr, sl_ids.data(), sl_ids.size() * 4u);
        }
        // P6n: Q1-g64 coarse screen + exact in-place Q4 rerank of the block winners (MTP greedy picks only). The Q4
        // table above stays the rerank operand, so Q1 is quantised from the SAME source / basis: the rotated INT8
        // DynamoQ head (dq_q4_head) or the BF16 lm_head. FITQ has no Q1 quantiser and keeps the full Q4 head; the
        // opt-in Q2 head and P6m shortlist keep their own pick paths.
        const bool q1_dq = dq_q4_head;
        const bool q1_bf16 = !dq_q4_head && !can_dq_screen && bf16_q4_head;
        const bool want_q1 = want_q4 && mtp_active && !w->fitq && !no_m5_mtp_q4_head && !no_p6n_q1_draft &&
                             !want_q2 && !want_sl && dim_ok && (q1_dq || q1_bf16);
        if (want_q1) {
            Q4_TRY(alloc_rt(head_q1_bytes(V, D), &sc.head_q1));
            Q4_TRY(alloc_rt(head_q4_scale_bytes(V, D), &sc.head_q1_scale));
            Q4_TRY(alloc_rt(head_q1_xq_bytes(D), &sc.hq1_xp));
            Q4_TRY(alloc_rt(uint64_t(head_q1_max_cands(V)) * 4u, &sc.hq1_cand));
            Q4_TRY(alloc_rt(uint64_t(head_q1_max_cands(V)) * 4u, &sc.hq1_cand_val));
        }
        Q4_TRY(stream->begin_frame());
        if (can_screen) {
            HeadQuantArgs hq{w->lm_head, sc.head_q.view(), sc.head_scale.view(), sc.head_err.view(), V, D};
            Q4_TRY(k.head_quantize_fp8(*stream, hq));
        }
        if (have_q4) {
            if (fitq_q4_head) {
                HeadQ4Plain8QuantArgs qp{};
                qp.w_u8 = w->fq_lm_head.w.streams; qp.s_row = w->fq_lm_head.w.s_row;
                qp.q4 = sc.head_q4.view(); qp.scales = sc.head_q4_scale.view();
                qp.vocab = V; qp.d = D; qp.unit = w->fq_lm_head.w.unit;
                Q4_TRY(k.head_quantize_q4_g64_plain8(*stream, qp));
            } else if (dq_q4_head || can_dq_screen) {
                const DqLin& h = w->dq_lm_head;
                DqHeadQ4QuantArgs qd{};
                qd.q = h.w.q; qd.s = h.w.scales; qd.q4 = sc.head_q4.view(); qd.scales = sc.head_q4_scale.view();
                if (can_dq_screen) qd.err = sc.head_err.view();
                qd.vocab = V; qd.d = D; qd.group_size = h.w.group_size; qd.scale_bf16 = h.w.scale_bf16;
                Q4_TRY(k.dq_head_quantize_q4_g64(*stream, qd));
            } else {
                HeadQ4QuantArgs qa{};
                qa.w = w->lm_head; qa.q4 = sc.head_q4.view(); qa.scales = sc.head_q4_scale.view(); qa.vocab = V; qa.d = D;
                Q4_TRY(k.head_quantize_q4_g64(*stream, qa));
            }
        }
        if (want_q2) {
            if (dq_q4_head) {
                const DqLin& h = w->dq_lm_head;
                DqHeadQ2QuantArgs qd{};
                qd.q = h.w.q; qd.s = h.w.scales; qd.q2 = sc.head_q2.view(); qd.scales = sc.head_q2_scale.view();
                qd.vocab = V; qd.d = D; qd.group_size = h.w.group_size; qd.scale_bf16 = h.w.scale_bf16;
                Q4_TRY(k.dq_head_quantize_q2(*stream, qd));
            } else {
                HeadQ2QuantArgs qa{};
                qa.w = w->lm_head; qa.q2 = sc.head_q2.view(); qa.scales = sc.head_q2_scale.view();
                qa.vocab = V; qa.d = D;
                Q4_TRY(k.head_quantize_q2_bf16(*stream, qa));
            }
        }
        if (want_q1) {
            if (q1_dq) {
                const DqLin& h = w->dq_lm_head;
                DqHeadQ1QuantArgs qd{};
                qd.q = h.w.q; qd.s = h.w.scales; qd.q1 = sc.head_q1.view(); qd.scales = sc.head_q1_scale.view();
                qd.vocab = V; qd.d = D; qd.group_size = h.w.group_size; qd.scale_bf16 = h.w.scale_bf16;
                Q4_TRY(k.dq_head_quantize_q1_g64(*stream, qd));
            } else {
                HeadQ1QuantArgs qa{};
                qa.w = w->lm_head; qa.q1 = sc.head_q1.view(); qa.scales = sc.head_q1_scale.view();
                qa.vocab = V; qa.d = D;
                Q4_TRY(k.head_quantize_q1_g64(*stream, qa));
            }
        }
        if (want_sl) {
            barrier();
            HeadQ4ShortlistBuildArgs sb{};
            sb.q4_src = sc.head_q4.view(); sb.sc_src = sc.head_q4_scale.view();
            sb.ids = sc.head_q4_sl_ids.view(); sb.q4_dst = sc.head_q4_sl.view();
            sb.sc_dst = sc.head_q4_sl_scale.view(); sb.vocab = V; sb.d = D; sb.shortlist = sl_v;
            Q4_TRY(k.head_q4_shortlist_build(*stream, sb));
        }
        Q4_TRY(commit_wait());
        screen_ok = can_screen || can_dq_screen;
        dq_screen_ok = can_dq_screen;
        q4_draft_ok = want_q4;
        q4_shortlist_ok = want_sl;
        q4_shortlist_v = sl_v;
        q4_rotated = want_q4 && dq_q4_head;
        q2_draft_ok = want_q2;
        q2_rotated = want_q2 && dq_q4_head;
        q1_draft_ok = want_q1;
        q1_rotated = want_q1 && q1_dq;
        return Status::Ok();
    }

    // ---- P6o MTP-layer startup weight compression ------------------------------------------------------------
    // Applied sub-layers (kP6oMtp* mask) for this bundle / flags; 0 when rolled back or ineligible. Deterministic
    // before any conversion (it salts the build fingerprint).
    uint32_t p6o_mtp_plan() const {
        if (no_p6o_mtp_quant || !p6o_mtp_pipes || !dynamoq || w->fitq || !mtp_active || !w->mtp.present) return 0u;
        const MtpWeights& M = w->mtp;
        uint32_t m = 0u;
        const bool fc_ok = M.fc_embedding.valid() && M.fc_hidden.valid() && (D % 128u) == 0 && a16(M.fc_embedding) &&
                           a16(M.fc_hidden);
        if (fc_ok && (p6o_mtp_want_fc == 2u || (p6o_mtp_want_fc == 1u && D >= kP6oMtpFcMinD))) m |= kP6oMtpFc;
        auto i8 = [](const DqLin& d) {
            return d.valid() && d.w.bits == 8u && d.rot == 128u && (d.w.k % 128u) == 0 && d.sign_mode != 1u &&
                   (d.w.group_size == 64u || d.w.group_size == 128u);
        };
        if (p6o_mtp_want_attn != 0u && i8(M.layer.attn.dq_q) && i8(M.layer.attn.dq_o)) m |= kP6oMtpAttn;
        return m;
    }

    // One-time GPU conversion (create, after the stream exists, before init_scratch sizes the DQ workspaces).
    Status init_p6o_mtp_quant() {
        if (p6o_mtp_mask == 0u) return Status::Ok();
        const MtpWeights& M = w->mtp;
        struct QP { uint32_t n, k, g_src, src_bf16, sign_mode, seed_lo, seed_hi, pad; };
        static_assert(sizeof(QP) == 32, "Qw4P6oQuantParams layout (qw4_head_screen.metal)");
        auto alloc = [&](uint64_t bytes, MetalBuffer* b) -> Status {
            Q4_TRY(alloc_rt(bytes, b));
            p6o_mtp_bytes += b->size;
            return Status::Ok();
        };
        Q4_TRY(stream->begin_frame());
        std::vector<MetalBuffer> keep;
        if (p6o_mtp_mask & kP6oMtpFc) {
            const BufferView src[2] = {M.fc_embedding, M.fc_hidden};
            DqLin* dst[2] = {&p6o_fc_e, &p6o_fc_h};
            for (uint32_t i = 0; i < 2u; ++i) {
                MetalBuffer q, sc8;
                Q4_TRY(alloc(uint64_t(D) * D, &q));
                Q4_TRY(alloc(uint64_t(D) * (D / 128u) * 2u, &sc8));
                const uint64_t seed = 0x50364F4D54514643ull + i;  // "P6OMTQFC" + i
                const QP p{D, D, 128u, 0u, 2u, uint32_t(seed), uint32_t(seed >> 32), 0u};
                const std::array<BufferView, 3> b = {src[i], q.view(), sc8.view()};
                const uint32_t n = D * (D / 128u);
                stream->dispatch_threadgroups(p_p6o_quant_i8, (n + 63u) / 64u, 1u, 1u, 64u, 1u, 1u, b.data(), 3u, &p,
                                              sizeof p, 0u);
                DqLin& L = *dst[i];
                L = DqLin{};
                L.w.q = q.view(); L.w.scales = sc8.view(); L.w.n = D; L.w.k = D; L.w.bits = 8u; L.w.group_size = 128u;
                L.w.scale_bf16 = false; L.sign_mode = 2u; L.sign_seed = seed; L.rot = 128u;
                L.act_group_id = 0x50360000u + i;  // private act groups (one rotation per input)
            }
        }
        if (p6o_mtp_mask & kP6oMtpAttn) {
            p6o_mtp_layer = M.layer;
            const DqLin* src[2] = {&M.layer.attn.dq_q, &M.layer.attn.dq_o};
            DqLin* dst[2] = {&p6o_mtp_layer.attn.dq_q, &p6o_mtp_layer.attn.dq_o};
            for (uint32_t i = 0; i < 2u; ++i) {
                const DqLin& S = *src[i];
                MetalBuffer q, sc4;
                Q4_TRY(alloc(uint64_t(S.w.n) * S.w.k / 2u, &q));
                Q4_TRY(alloc(uint64_t(S.w.n) * (S.w.k / 128u) * 2u, &sc4));
                const QP p{S.w.n, S.w.k, S.w.group_size, S.w.scale_bf16 ? 1u : 0u, 0u, 0u, 0u, 0u};
                const std::array<BufferView, 4> b = {S.w.q, S.w.scales, q.view(), sc4.view()};
                const uint32_t n = S.w.n * (S.w.k / 128u);
                stream->dispatch_threadgroups(p_p6o_requant_i4, (n + 63u) / 64u, 1u, 1u, 64u, 1u, 1u, b.data(), 4u, &p,
                                              sizeof p, 0u);
                DqLin& L = *dst[i];
                L = S;  // same σ / rot / act group: the rotated activation is shared exactly as before
                L.w.q = q.view(); L.w.scales = sc4.view(); L.w.bits = 4u; L.w.group_size = 128u; L.w.scale_bf16 = false;
            }
        }
        return commit_wait();
    }

    // ---- P6o Q1 -> Q4 MTP draft pick -----------------------------------------------------------------------
    // Host mirrors of the `.metal`-local param structs (qw4_head_screen.metal; same layouts as the P6N wrappers').
    struct P6oQ1Params { uint32_t vocab, d, groups, n_blocks; };
    struct P6oRerankParams { uint32_t vocab, n_cand, d, n_blocks; };
    static_assert(sizeof(P6oQ1Params) == 16 && sizeof(P6oRerankParams) == 16, "P6o Q1 param layouts");

    static uint32_t p6o_bi(uint32_t block) noexcept { return block == 256u ? 1u : 0u; }
    // (block, topk, scale group; 0 = per row) combos instantiated in qw4_head_screen.metal (QW4_Q1RR_CPL).
    static constexpr uint32_t kP6oQ1Combos[][3] = {
        {128, 2, 64}, {128, 2, 128}, {128, 4, 64}, {128, 4, 128}, {256, 2, 64}, {256, 2, 128}, {256, 4, 64},
        {256, 4, 128}, {128, 2, 0}, {128, 4, 0}, {256, 2, 0}, {256, 4, 0}, {256, 8, 0}, {256, 8, 64},
        {512, 4, 0}, {512, 8, 0}, {512, 8, 64}, {512, 8, 128}};
    const MetalPipeline* p6o_q1_pipe(const P6oQ1Cfg& c) const noexcept {
        for (const P6oQ1Pipe& p : p_q1_rr) {
            if (p.cfg.block == c.block && p.cfg.topk == c.topk && p.cfg.sg == c.sg) return &p.pipe;
        }
        return nullptr;
    }

    // Resolve the P6o pick after init_head_screen (Q1 / Q4 tables quantised). Any missing pipeline keeps the P6N chain.
    Status init_p6o_q1() {
        p6o_q1_on = false;
        if (no_p6o_mtp_quant || !q1_draft_ok || p6n_q1_top1 || !use_q4()) return Status::Ok();
        const std::string c = "_c" + std::to_string(D / 512u);
        auto get = [&](const std::string& n, MetalPipeline* p) { return dev->get_pipeline(n, p).ok(); };
        bool ok = get("qw4_head_q1_prep_x", &p_q1_prep) && get("qw4_head_q4_argmax_stage2", &p_q4_s2) &&
                  get("qw4_head_q4_rerank_stage2" + c + "_s1", &p_q4_rr_s1) && get("qw4_head_q1_scale128_p6o", &p_q1_s128) &&
                  get("qw4_head_q1_scale_row_p6o", &p_q1_srow);
        for (uint32_t b = 0; ok && b < 2u; ++b) ok = get("qw4_head_q1_top2_stage1" + c + (b ? "_b256" : "_b128"), &p_q1_s1[b]);
        // Fused pipelines: the live config always; every instantiated combo in shadow mode (audit only).
        p_q1_rr.clear();
        for (const auto& k3 : kP6oQ1Combos) {
            const P6oQ1Cfg q{k3[0], k3[1], k3[2], true};
            const bool live = q.block == p6o_q1.block && q.topk == p6o_q1.topk && q.sg == p6o_q1.sg;
            if (!ok || (!live && !p6o_q1_shadow)) continue;
            P6oQ1Pipe pp{q, {}};
            ok = get("qw4_head_q1_rr_p6o" + c + "_b" + std::to_string(q.block) + "_k" + std::to_string(q.topk) + "_s" +
                         std::to_string(q.sg), &pp.pipe);
            p_q1_rr.push_back(pp);
        }
        p_q1_rr_live = p6o_q1.fused ? p6o_q1_pipe(p6o_q1) : nullptr;
        if (p6o_q1.fused && p_q1_rr_live == nullptr) ok = false;
        if (ok && p6o_q1_shadow) ok = get("qw4_head_p6o_shadow_cmp", &p_p6o_sh_cmp);
        if (!ok) {
            std::fprintf(stderr, "warning: qwen4 P6o Q1 draft-head pipelines missing; keeping the P6N Q1 chain\n");
            return Status::Ok();
        }
        const bool need_s128 = p6o_q1.sg == 128u || p6o_q1_shadow;
        const bool need_srow = p6o_q1.sg == 0u || p6o_q1_shadow;
        if (need_s128 || need_srow) {
            if (need_s128) Q4_TRY(alloc_rt(uint64_t(V) * (D / 128u) * 2u, &sc.p6o_q1_s128));
            if (need_srow) Q4_TRY(alloc_rt(uint64_t(V) * 2u, &sc.p6o_q1_srow));
            Q4_TRY(stream->begin_frame());
            if (need_s128) {
                const uint32_t n = V * (D / 128u);
                const std::array<BufferView, 2> b = {sc.head_q1_scale.view(), sc.p6o_q1_s128.view()};
                stream->dispatch_threadgroups(p_q1_s128, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, b.data(), 2u, &n,
                                              sizeof n, 0u);
            }
            if (need_srow) {
                const uint32_t vg[2] = {V, D / 64u};
                const std::array<BufferView, 2> b = {sc.head_q1_scale.view(), sc.p6o_q1_srow.view()};
                stream->dispatch_threadgroups(p_q1_srow, (V + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, b.data(), 2u, vg,
                                              sizeof vg, 0u);
            }
            Q4_TRY(commit_wait());
        }
        if (!p6o_q1_shadow && p6o_q1.fused && p6o_q1.sg != 64u && sc.head_q1_scale.valid()) {
            // The per-64 Q1 scales only fed the derivation above: release them (never wired; -15.9 MB on the 35B).
            const auto* impl = sc.head_q1_scale.impl.get();
            runtime_buffers.erase(std::remove_if(runtime_buffers.begin(), runtime_buffers.end(),
                                                 [&](const MetalBuffer& b) { return b.impl.get() == impl; }),
                                  runtime_buffers.end());
            scratch_bytes -= sc.head_q1_scale.size;
            sc.head_q1_scale = MetalBuffer{};
        }
        if (p6o_q1_shadow) {
            p6o_sh_cfgs.clear();
            p6o_sh_names.clear();
            p6o_sh_cfgs.push_back(P6oQ1Cfg{128u, 2u, 64u, false});  // [0]: the P6N wrapper (head_q1_rerank_argmax)
            p6o_sh_names.push_back("p6n_wrapper_b128k2s64");
            const P6oQ1Cfg cand[] = {{128u, 2u, 64u, true},  {128u, 4u, 64u, true},  {128u, 4u, 0u, true},
                                     {256u, 4u, 64u, true},  {256u, 4u, 0u, true},   {256u, 8u, 0u, true},
                                     {256u, 8u, 64u, true},  {512u, 4u, 0u, true},   {512u, 8u, 0u, true},
                                     {512u, 8u, 64u, true},  {512u, 8u, 128u, true}};
            for (const P6oQ1Cfg& q : cand) {
                p6o_sh_cfgs.push_back(q);
                p6o_sh_names.push_back("fused_b" + std::to_string(q.block) + "k" + std::to_string(q.topk) +
                                       (q.sg == 0u ? std::string("srow") : "s" + std::to_string(q.sg)));
            }
            const uint32_t nv = static_cast<uint32_t>(p6o_sh_cfgs.size());
            Q4_TRY(alloc_rt(uint64_t(kP6oShadowMax) * 4u, &sc.p6o_sh_ids));
            Q4_TRY(alloc_rt(64u, &sc.p6o_sh_ref));
            Q4_TRY(alloc_rt(uint64_t(kP6oShadowMax + 1u) * 8u, &sc.p6o_sh_cnt));
            Q4_TRY(alloc_rt(uint64_t(head_q4_blocks(V)) * 4u, &sc.p6o_sh_bval));
            Q4_TRY(alloc_rt(uint64_t(head_q4_blocks(V)) * 4u, &sc.p6o_sh_bid));
            if (nv > kP6oShadowMax) return Status::Err(ErrorCode::InvalidArgument, "qwen4 P6o: too many shadow configs");
        }
        p6o_q1_on = true;
        return Status::Ok();
    }

    // One configured pick of the prepared x (xq from qw4_head_q1_prep_x) -> out_id / out_val. `xr`: the (rotated) BF16
    // x of the Q4 rerank. Unfused = the P6N chain shape (stage 1 | rerank_s1 | stage 2; top-2 only).
    Status p6o_q1_variant(const P6oQ1Cfg& c, const BufferView& xr, const BufferView& bval, const BufferView& bid,
                          const BufferView& out_id, const BufferView& out_val, bool prof) {
        const uint32_t G = D / 64u, rows = c.block, nb1 = (V + rows - 1u) / rows;
        const P6oQ1Params p1{V, D, G, nb1};
        if (c.fused) {
            const BufferView s1 = c.sg == 128u ? sc.p6o_q1_s128.view()
                                  : (c.sg == 0u ? sc.p6o_q1_srow.view() : sc.head_q1_scale.view());
            const std::array<BufferView, 8> b = {sc.hq1_xp.view(), sc.head_q1.view(), s1, xr, sc.head_q4.view(),
                                                 sc.head_q4_scale.view(), bval, bid};
            const MetalPipeline* pipe = &c == &p6o_q1 ? p_q1_rr_live : p6o_q1_pipe(c);
            if (pipe == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 P6o: Q1 combo not instantiated");
            stream->dispatch_threadgroups(*pipe, nb1, 1u, 1u, 256u, 1u, 1u, b.data(), 8u, &p1, sizeof p1, 0u);
            barrier();
            if (prof) Q4_TRY(prof_split("q1_stage1_rr"));
            const Qw4HeadQ4Params p2{V, D, G, nb1};
            const std::array<BufferView, 4> b2 = {bval, bid, out_id, out_val};
            stream->dispatch_threadgroups(p_q4_s2, 1u, 1u, 1u, 1024u, 1u, 1u, b2.data(), 4u, &p2, sizeof p2, 0u);
            return Status::Ok();
        }
        const uint32_t nc = 2u * nb1, nb2 = head_q1_rerank_blocks(nc);
        const std::array<BufferView, 5> b1 = {sc.hq1_xp.view(), sc.head_q1.view(), sc.head_q1_scale.view(),
                                              sc.hq1_cand.view(), sc.hq1_cand_val.view()};
        stream->dispatch_threadgroups(p_q1_s1[p6o_bi(c.block)], nb1, 1u, 1u, 256u, 1u, 1u, b1.data(), 5u, &p1, sizeof p1,
                                      0u);
        barrier();
        if (prof) Q4_TRY(prof_split("q1_stage1"));
        const P6oRerankParams pr{V, nc, D, nb2};
        const std::array<BufferView, 6> b2 = {xr, sc.head_q4.view(), sc.head_q4_scale.view(), sc.hq1_cand.view(), bval,
                                              bid};
        stream->dispatch_threadgroups(p_q4_rr_s1, nb2, 1u, 1u, 256u, 1u, 1u, b2.data(), 6u, &pr, sizeof pr, 0u);
        barrier();
        if (prof) Q4_TRY(prof_split("q1_rerank"));
        const Qw4HeadQ4Params p3{V, D, G, nb2};
        const std::array<BufferView, 4> b3 = {bval, bid, out_id, out_val};
        stream->dispatch_threadgroups(p_q4_s2, 1u, 1u, 1u, 1024u, 1u, 1u, b3.data(), 4u, &p3, sizeof p3, 0u);
        return Status::Ok();
    }

    // P6o draft pick j (-> sc.mdraft[j + 1]): rotate (DynamoQ) | prep | configured pick [| shadow audit].
    Status p6o_mtp_pick(uint32_t j) {
        BufferView xr = sc.mh.view(0, uint64_t(D) * 2u);
        if (q1_rotated) Q4_TRY(dq_head_rotate(xr, 1, &xr));  // DynamoQ: Q1 + Q4 heads in the σ_lm basis
        const P6oQ1Params pp{V, D, D / 64u, 0u};
        const std::array<BufferView, 2> b0 = {xr, sc.hq1_xp.view()};
        stream->dispatch_threadgroups(p_q1_prep, D / 64u, 1u, 1u, 32u, 1u, 1u, b0.data(), 2u, &pp, sizeof pp, 0u);
        barrier();
        const bool prof = prof_mode == 2 && prof_active;
        if (prof) Q4_TRY(prof_split("q1_rot_prep"));
        const BufferView out_id = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u);
        const BufferView out_val = sc.am_vals.view(uint64_t(j) * 4u, 4u);
        c_q1_drafts.fetch_add(1, std::memory_order_relaxed);
        c_p6o_q1.fetch_add(1, std::memory_order_relaxed);
        Q4_TRY(p6o_q1_variant(p6o_q1, xr, sc.hq4_blk_val.view(), sc.hq4_blk_id.view(), out_id, out_val, prof));
        if (p6o_q1_shadow) Q4_TRY(p6o_q1_shadow_enc(xr, out_id));
        return Status::Ok();
    }

    // Shadow audit (DYNAMO_P6O_Q1_SHADOW=1): every candidate config + the full-vocabulary Q4 argmax on the same x;
    // cnt[2 v] / cnt[2 v + 1] = picks / agreements with the full Q4 head (v = nv: the live pick).
    Status p6o_q1_shadow_enc(const BufferView& xr, const BufferView& live_id) {
        barrier();
        const uint32_t nv = static_cast<uint32_t>(p6o_sh_cfgs.size());
        for (uint32_t v = 0; v < nv; ++v) {
            const BufferView oid = sc.p6o_sh_ids.view(uint64_t(v) * 4u, 4u);
            const BufferView oval = sc.p6o_sh_ref.view(16u, 4u);
            if (v == 0u) {
                HeadQ1RerankArgs qa{};
                qa.x = xr;
                qa.q1 = sc.head_q1.view(); qa.q1_scales = sc.head_q1_scale.view();
                qa.q4 = sc.head_q4.view(); qa.q4_scales = sc.head_q4_scale.view();
                qa.xq = sc.hq1_xp.view(); qa.cand_id = sc.hq1_cand.view(); qa.cand_val = sc.hq1_cand_val.view();
                qa.blk_val = sc.p6o_sh_bval.view(); qa.blk_id = sc.p6o_sh_bid.view();
                qa.out_id = oid; qa.out_val = oval; qa.vocab = V; qa.d = D; qa.mode = HeadQ1Mode::Top2B128;
                Q4_TRY(k.head_q1_rerank_argmax(*stream, qa));  // re-preps xq from xr (identical content)
            } else {
                Q4_TRY(p6o_q1_variant(p6o_sh_cfgs[v], xr, sc.p6o_sh_bval.view(), sc.p6o_sh_bid.view(), oid, oval, false));
            }
            barrier();
        }
        HeadQ4ArgmaxArgs qa{};
        qa.x = xr; qa.q4 = sc.head_q4.view(); qa.scales = sc.head_q4_scale.view();
        qa.blk_val = sc.p6o_sh_bval.view(); qa.blk_id = sc.p6o_sh_bid.view();
        qa.out_id = sc.p6o_sh_ref.view(0, 4u); qa.out_val = sc.p6o_sh_ref.view(16u, 4u); qa.vocab = V; qa.d = D;
        Q4_TRY(k.head_q4_argmax(*stream, qa));
        barrier();
        const std::array<BufferView, 3> b1 = {sc.p6o_sh_ref.view(0, 4u), sc.p6o_sh_ids.view(),
                                              sc.p6o_sh_cnt.view(0, uint64_t(nv) * 8u)};
        stream->dispatch_threadgroups(p_p6o_sh_cmp, 1u, 1u, 1u, 32u, 1u, 1u, b1.data(), 3u, &nv, sizeof nv, 0u);
        const uint32_t one = 1u;
        const std::array<BufferView, 3> b2 = {sc.p6o_sh_ref.view(0, 4u), live_id,
                                              sc.p6o_sh_cnt.view(uint64_t(kP6oShadowMax) * 8u, 8u)};
        stream->dispatch_threadgroups(p_p6o_sh_cmp, 1u, 1u, 1u, 32u, 1u, 1u, b2.data(), 3u, &one, sizeof one, 0u);
        barrier();
        c_p6o_sh_picks.fetch_add(1, std::memory_order_relaxed);
        return Status::Ok();
    }

    // Shadow counters (host-visible; every frame is waited before teardown / counter reads).
    void p6o_shadow_counts(uint32_t v, uint64_t* picks, uint64_t* agree) const {
        *picks = 0;
        *agree = 0;
        if (!sc.p6o_sh_cnt.valid() || sc.p6o_sh_cnt.host_ptr == nullptr) return;
        const auto* c = static_cast<const uint32_t*>(sc.p6o_sh_cnt.host_ptr);
        *picks = c[2u * v];
        *agree = c[2u * v + 1u];
    }

    void p6o_print_shadow() const {
        if (!p6o_q1_shadow || !p6o_q1_on) return;
        uint64_t n = 0, a = 0;
        p6o_shadow_counts(kP6oShadowMax, &n, &a);
        std::fprintf(stderr, "\n=== P6O Q1 SHADOW (agreement with the full-vocabulary Q4-g64 argmax) ===\n");
        std::fprintf(stderr, "  live b%u k%u s%u %s: %llu / %llu = %.4f%%\n", p6o_q1.block, p6o_q1.topk, p6o_q1.sg,
                     p6o_q1.fused ? "fused" : "unfused", static_cast<unsigned long long>(a),
                     static_cast<unsigned long long>(n), n ? 100.0 * double(a) / double(n) : 0.0);
        for (uint32_t v = 0; v < p6o_sh_cfgs.size(); ++v) {
            p6o_shadow_counts(v, &n, &a);
            std::fprintf(stderr, "  %-24s: %llu / %llu = %.4f%%\n", p6o_sh_names[v].c_str(),
                         static_cast<unsigned long long>(a), static_cast<unsigned long long>(n),
                         n ? 100.0 * double(a) / double(n) : 0.0);
        }
        std::fprintf(stderr, "=== END P6O Q1 SHADOW ===\n");
    }

    // 1-row exact greedy HeadScreen of x (BF16 [D]) -> out_id / out_val; z = F32 [V] scratch (screen row 0 slices).
    HeadScreenArgs screen_args(const BufferView& x, const BufferView& z, const BufferView& out_id,
                               const BufferView& out_val) const {
        HeadScreenArgs hs{};
        hs.x = x; hs.w = w->lm_head; hs.q = sc.head_q.view(); hs.scale = sc.head_scale.view();
        hs.err = sc.head_err.view(); hs.hi = sc.hs_hi.view(); hs.blk = sc.hs_blk.view(); hs.cand = sc.hs_cand.view();
        hs.ccnt = sc.hs_ccnt.view(); hs.list = sc.hs_list.view(); hs.hdr = sc.hs_hdr.view();
        hs.indirect = sc.hs_ind.view(); hs.z = z; hs.out_id = out_id; hs.out_val = out_val;
        hs.out_info = sc.hs_info.view(); hs.vocab = V; hs.d = D;
        return hs;
    }

    Status single_screen(const BufferView& x, const BufferView& z, const BufferView& out_id,
                         const BufferView& out_val) {
        if (dq_screen_ok) {
            fq_reset();
            BufferView xt;
            Q4_TRY(dq_rotate(x, w->dq_lm_head, 1u, 0u, &xt));
            fq_reset();
            const DqLin& h = w->dq_lm_head;
            DqHeadScreenArgs hs{};
            hs.xt = xt; hs.wq = h.w.q; hs.ws = h.w.scales;
            hs.q4 = sc.head_q4.view(); hs.scales = sc.head_q4_scale.view(); hs.err = sc.head_err.view();
            hs.hi = sc.hs_hi.view(); hs.blk = sc.hs_blk.view(); hs.cand = sc.hs_cand.view();
            hs.ccnt = sc.hs_ccnt.view(); hs.list = sc.hs_list.view(); hs.hdr = sc.hs_hdr.view();
            hs.indirect = sc.hs_ind.view(); hs.z = z; hs.out_id = out_id; hs.out_val = out_val;
            hs.out_info = sc.hs_info.view(); hs.vocab = V; hs.d = D;
            hs.group_size = h.w.group_size; hs.scale_bf16 = h.w.scale_bf16;
            return k.dq_head_screen_argmax(*stream, hs);
        }
        return k.head_screen_argmax(*stream, screen_args(x, z, out_id, out_val));
    }

    // Exact greedy lm_head of `rows` (2..16) mixer rows of sc.h in one FP8 weight pass -> sc.am_ids / sc.am_vals
    // (0-bit == BF16 lm_head + argmax per row; the kernel routes R outside the batch range itself).
    Status batch_screen(uint32_t rows) {
        HeadScreenBatchArgs b{};
        b.x = sc.h.view(); b.w = w->lm_head; b.q = sc.head_q.view(); b.scale = sc.head_scale.view();
        b.err = sc.head_err.view(); b.hi = sc.hs_hi.view(); b.blk = sc.hs_blk.view(); b.cand = sc.hs_cand.view();
        b.ccnt = sc.hs_ccnt.view(); b.list = sc.hs_list.view(); b.hdr = sc.hs_hdr.view(); b.indirect = sc.hs_ind.view();
        b.z = sc.logits.view(); b.out_id = sc.am_ids.view(); b.out_val = sc.am_vals.view(); b.out_info = sc.hs_info.view();
        b.rows = rows; b.vocab = V; b.d = D;
        c_batch_screened.fetch_add(1, std::memory_order_relaxed);
        return k.head_screen_argmax_batch(*stream, b);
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
    void barrier(StageBarrier b = StageBarrier::DispatchToDispatch) {
        stream->stage_barrier(b);
        if (b == StageBarrier::DispatchToDispatch) {
            p6v_ws_live = 0;      // every P6V workspace slot / decode scratch is free again after a dispatch barrier
            p6v_wdec_live = false;
        }
    }

    Status commit_wait() {
        uint64_t v = 0;
        Q4_TRY(stream->commit(&v));
        return stream->wait_event(v);
    }

    // ---- P6T SoloSpec lossy draft helpers -------------------------------------------------------------------------
    // Global trunk layer index of `L` (UINT32_MAX for the MTP layer / anything outside w->layers).
    uint32_t trunk_layer_of(const LayerWeights& L) const noexcept {
        const LayerWeights* b = w->layers.data();
        const std::less<const LayerWeights*> lt{};
        if (lt(&L, b) || !lt(&L, b + w->layers.size())) return UINT32_MAX;
        return static_cast<uint32_t>(&L - b);
    }
    // Adapter for (this frame, layer of L, target) or nullptr: draft frames only, never on skipped layers.
    bool draft_lora(const Fwd& f, const LayerWeights& L, SoloSpecTarget t, uint32_t* layer) const noexcept {
        if (!f.draft_lossy || f.lora == nullptr || f.rows <= f.lora_row0) return false;
        const uint32_t l = trunk_layer_of(L);
        if (l == UINT32_MAX || !f.lora->has_lora(l, t) || f.lora->config().layer_skipped(l)) return false;
        *layer = l;
        return true;
    }
    // y[lora_row0 .. rows) += LoRA(x) for `t` (caller barriers before: x and the base projection y complete; this
    // helper does NOT barrier after, so independent adds can overlap when they use distinct scratch slots).
    Status draft_lora_add(const Fwd& f, const LayerWeights& L, SoloSpecTarget t, const BufferView& x, uint32_t x_stride,
                          const BufferView& y, uint32_t y_stride, uint32_t scratch_slot) {
        uint32_t l = 0;
        if (!draft_lora(f, L, t, &l)) return Status::Ok();
        return f.lora->encode_lora_add(*stream, l, t, x, x_stride, y, y_stride, f.rows - f.lora_row0, f.lora_row0,
                                       scratch_slot);
    }
    // Standalone HcWrite of sc.y [rows, D] into the streams (the projection's fused HcWrite was split off so a LoRA
    // delta could land in y first).
    Status hc_write_y(uint32_t rows) {
        HcWriteArgs hw{};
        hw.x = sc.X.view(); hw.y = sc.y.view(); hw.inj = sc.inj.view(); hw.rows = rows; hw.d_model = D; hw.hc_count = HC;
        hw.y_stride = D;
        return k.hc_write(*stream, hw);
    }

    // P6o: the fused NAX HcRead is live (engine flag AND the NAX kernels' own DYNAMO_NO_P6O_HC_NAX switch).
    bool p6o_hc_fused() const noexcept { return nax_ready && !no_p6o_hc_nax && nax.opts().p6o_hc_nax; }
    // decode_batch rows from which HcRead runs on the T16x64 NAX tiles (P6L: 12; P6o tunable while fused).
    uint32_t hc_batch_min() const noexcept { return p6o_hc_fused() ? p6o_hc_batch_min : 12u; }
    // P6R: inside an R = 9..16 linear verify frame (p6r_hc_min_frame != 0) the fused NAX HcRead crosses at 9 rows
    // (T16x64 SP=2 small-pass up-mix, Phase Q 1.873x at M = 9); every other frame (decode_batch included) keeps
    // hc_batch_min(). Requires the fused HcRead (P6o) like the P6o knob.
    uint32_t hc_batch_min_eff() const noexcept {
        return (p6r_hc_min_frame != 0u && p6o_hc_fused()) ? std::min(hc_batch_min(), p6r_hc_min_frame) : hc_batch_min();
    }
    bool hc_batch_nax_on(bool batch_nax, uint32_t rows) const noexcept {
        return batch_nax && rows >= hc_batch_min_eff() && nax_ready && !no_p6l_hc_batch_nax && !no_m4_nax_all;
    }

    // HcRead (contract §3.2) / final mixer. `use_nax` (M4, prompt passes >= 16 rows): the two low-rank projections
    // run on the NAX dense GEMM (tile pinned to 64x64 so a row never depends on the pass size: cold == resumed on
    // the 64 grid); the HC injection projection [W -> hc] stays on the IEEE GEMV. Otherwise the rows-exact path.
    // `tap` (P6 fused AttnNext epilogue): x_in rows are also stored to tap [rows, tap_stride].
    Status hc_read(const HcWeights& hw, uint64_t row0, uint32_t rows, bool inj, const BufferView& x_in,
                   bool use_nax = false, const BufferView* tap = nullptr, uint32_t tap_stride = 0,
                   NaxDenseTile dense_tile = NaxDenseTile::T64x64, const DqLin* rot_for = nullptr,
                   bool* rot_seeded = nullptr) {
        if (rot_seeded != nullptr) *rot_seeded = false;
        const uint32_t rank = mc.hc_lowrank;
        if (use_nax && (W % 8u) == 0 && (rank % 8u) == 0) {
            const BufferView xv = sc.X.view(row0 * W * 2);
            if (a16(xv) && a16(sc.normed.view()) && a16(hw.down) && a16(sc.hd.view()) && a16(sc.ha.view()) &&
                a16(hw.up) && a16(sc.hu.view())) {
                // P6Q fast verify: a NAX HcRead (fused hc_read_nax or the NAX dense-GEMM chain below) in a verify frame.
                if (p6q_fv_frame) p6q_fv_hit = true;
                // P6Q A8 prefill: the consumer projections run int8 x int -> int32 (dq_use_a8 == dq_linear's pick), so
                // the HcRead epilogue emits q / s_x of x_in in their act group's basis instead of the BF16 x~.
                const bool can_a8 = row0 == 0 && rot_for != nullptr && rot_for->w.k == D && (D % 128u) == 0 &&
                                    dq_use_a8(false, *rot_for, rows) && dense_tile == NaxDenseTile::T64x64 &&
                                    (tap == nullptr || (tap_stride >= D && (tap_stride % 4u) == 0));
                const bool can_wht = !can_a8 && row0 == 0 && rot_for != nullptr && rot_for->valid() && rot_for->rot == 128u &&
                                     rot_for->w.k == D && D <= dq_kmax && rows <= RX && !no_p6j_hc_mix_wht &&
                                     !no_dq_shared_rot && !dq.opts().a8_prefill && (D % 128u) == 0 &&
                                     (tap == nullptr || (tap_stride >= D && (tap_stride % 4u) == 0));
                // P6o fused HcRead (rmsnorm | down_act + inj_act | up_mix (+ tap, + WHT-128 xt)): 0-bit == the chain below
                // at T64x64 (and at T16x64 with DYNAMO_NO_P6O_HC_SPLITK=1). Every precondition hc_read_nax would reject
                // is checked here first so an unsupported shape keeps the chain instead of failing the pass.
                if (p6o_hc_fused() && (D % 128u) == 0 && HC >= 1u && HC <= 8u && (!inj || a16(hw.inject)) &&
                    (x_in.gpu_addr & 7u) == 0 &&
                    (tap == nullptr || ((tap->gpu_addr & 7u) == 0 && tap_stride >= D))) {
                    NaxHcReadArgs na{};
                    na.x = xv; na.w_norm = hw.norm; na.w_down = hw.down; na.w_up = hw.up; na.w_inj = hw.inject;
                    na.normed = sc.normed.view(); na.a = sc.ha.view(); na.x_in = x_in; na.inj = sc.inj.view();
                    na.d = sc.hd.view(); na.u = sc.hu.view(); na.inj_raw = sc.inj_raw.view();
                    na.rows = rows; na.d_model = D; na.hc_count = HC; na.rank = rank; na.out_stride = D;
                    na.has_inj = inj;
                    na.tile = dense_tile;  // PINNED by the caller (T64x64 prompt / T16x64 batch), never from `rows`
                    if (tap != nullptr) {
                        na.tap = *tap;
                        na.tap_stride = tap_stride;
                    }
                    const uint64_t wsb = nax_hc_read_workspace_bytes(rows, rank, dense_tile);
                    if (wsb != 0u && sc.nax_ws.valid() && sc.nax_ws.size >= wsb) na.ws = sc.nax_ws.view(0, wsb);
                    if (can_wht) {
                        fq_reset();
                        na.wht = true; na.sign_bits = rot_for->signs().bits; na.xt = dq_xt_view(0u, 1u, rows, D);
                        na.xt_bf16 = true; na.sign_mode = rot_for->sign_mode; na.seed = rot_for->sign_seed;
                    } else if (can_a8) {
                        // x_in stays stored (router / shared gate scalar / GDN b, a / taps read the BF16 rows).
                        fq_reset();
                        const DqA8Act act = dq_a8_view(0u, rows, D);
                        na.a8 = true; na.q = act.q; na.s_x = act.s_x; na.q_stride = D;
                        na.sign_bits = rot_for->signs().bits; na.sign_mode = rot_for->sign_mode; na.seed = rot_for->sign_seed;
                    }
                    Q4_TRY(nax.hc_read_nax(*stream, k, na));
                    c_p6o_hc_nax.fetch_add(1, std::memory_order_relaxed);
                    if (can_a8) {
                        dq_seed_a8_cache(0u, x_in, *rot_for, rows);
                        c_p6q_a8_hc.fetch_add(1, std::memory_order_relaxed);
                        if (rot_seeded != nullptr) *rot_seeded = true;
                    }
                    if (can_wht) {
                        dq_seed_rot_cache(0u, x_in, *rot_for, rows, 1u);
                        if (rot_seeded != nullptr) *rot_seeded = true;
                    }
                    return Status::Ok();
                }
                RmsNormArgs n{};
                n.x = xv; n.w = hw.norm; n.y = sc.normed.view(); n.rows = rows; n.n_seg = HC; n.seg_len = D;
                n.w_len = W; n.add_one = true;
                Q4_TRY(k.rmsnorm(*stream, n));
                barrier();
                NaxDenseGemmArgs g{};
                g.x = sc.normed.view(); g.w = hw.down; g.y = sc.hd.view(); g.m = rows; g.n = rank; g.k = W;
                g.tile = dense_tile;
                Q4_TRY(nax.dense_gemm(*stream, g));
                if (inj) Q4_TRY(gemv(sc.normed.view(), hw.inject, sc.inj_raw.view(), rows, HC, W));
                barrier();
                HcLowrankActArgs la{};
                la.d = sc.hd.view(); la.a = sc.ha.view(); la.inj_raw = sc.inj_raw.view(); la.inj = sc.inj.view();
                la.rows = rows; la.rank = rank; la.hc_count = HC; la.has_inj = inj;
                Q4_TRY(k.hc_lowrank_act(*stream, la));
                barrier();
                NaxDenseGemmArgs u{};
                u.x = sc.ha.view(); u.w = hw.up; u.y = sc.hu.view(); u.m = rows; u.n = W; u.k = rank;
                u.tile = dense_tile;
                Q4_TRY(nax.dense_gemm(*stream, u));
                barrier();
                if (can_wht) {
                    fq_reset();
                    HcMixWhtArgs wa{};
                    wa.normed = sc.normed.view(); wa.u = sc.hu.view(); wa.sign_bits = rot_for->signs().bits;
                    wa.x_in = x_in; wa.xt = dq_xt_view(0u, 1u, rows, D);
                    wa.rows = rows; wa.d_model = D; wa.hc_count = HC;
                    wa.sign_mode = rot_for->sign_mode; wa.seed = rot_for->sign_seed; wa.out_bf16 = true;
                    if (tap != nullptr) {
                        wa.tap = *tap;
                        wa.tap_stride = tap_stride;
                    }
                    Q4_TRY(k.hc_mix_wht128(*stream, wa));
                    dq_seed_rot_cache(0u, x_in, *rot_for, rows, 1u);
                    if (rot_seeded != nullptr) *rot_seeded = true;
                    return Status::Ok();
                }
                HcMixArgs mx{};
                mx.normed = sc.normed.view(); mx.u = sc.hu.view(); mx.x_in = x_in; mx.rows = rows; mx.d_model = D;
                mx.hc_count = HC;
                if (tap != nullptr) {
                    mx.tap = *tap;
                    mx.tap_stride = tap_stride;
                }
                return k.hc_mix(*stream, mx);
            }
        }
        HcReadArgs a{};
        a.x = sc.X.view(row0 * W * 2);
        a.w_norm = hw.norm; a.w_down = hw.down; a.w_up = hw.up; a.w_inj = hw.inject;
        a.normed = sc.normed.view(); a.d = sc.hd.view(); a.a = sc.ha.view(); a.u = sc.hu.view();
        a.inj_raw = sc.inj_raw.view(); a.x_in = x_in; a.inj = sc.inj.view();
        a.rows = rows; a.d_model = D; a.hc_count = HC; a.rank = mc.hc_lowrank; a.has_inj = inj;
        if (tap != nullptr) {
            a.tap = *tap;
            a.tap_stride = tap_stride;
        }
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

    // Router logits m_logits = rA(W_router . x_in) (BF16 [rows, E], consumed by moe_route) on the IEEE GEMV, or (P6n)
    // for rows >= 16 on the register-tiled qw4_router_gemm_bf16_p6n: 0-bit == the GEMV for every row (same per-lane
    // fma chains + simd_sum xor tree), 2.99x..3.31x at M = 64..4096 x [256, 2048]. DYNAMO_NO_P6N_ROUTER_GEMM=1 reverts.
    static constexpr uint32_t kP6nRouterGemmMinRows = 16u;
    Status router_gemv(const BufferView& wr, uint32_t rows) {
        const uint32_t E = mc.num_experts;
        if (!no_p6n_router_gemm && rows >= kP6nRouterGemmMinRows && (D % 8u) == 0 && a16(sc.x_in.view()) && a16(wr)) {
            Bf16GemvArgs g{};
            g.x = sc.x_in.view(); g.w = wr; g.y = sc.m_logits.view(); g.rows = rows; g.n = E; g.k = D;
            c_router_gemm.fetch_add(1, std::memory_order_relaxed);
            return k.router_gemm_bf16_p6n(*stream, g);
        }
        return gemv(sc.x_in.view(), wr, sc.m_logits.view(), rows, E, D);
    }

    // Dense projection: NAX GEMM (prompt passes >= 16 rows on 64x64, or Phase J FP8 decode_batch >= 12 rows on
    // 16x64 for n >= 128) or the IEEE rows-exact GEMV. HcWrite epilogue == gemv hc_fuse.
    Status proj(const Fwd& f, const BufferView& x, const BufferView& wt, const BufferView& y, uint32_t rows, uint32_t n,
                uint32_t kk, bool hc_fuse = false) {
        const bool use_fp8_batch = f.fp8_batch_nax && n >= 128u;
        if ((f.nax || use_fp8_batch) && (kk % 8u) == 0 && a16(x) && a16(wt) && a16(y)) {
            NaxDenseGemmArgs g{};
            g.x = x; g.w = wt; g.y = y; g.m = rows; g.n = n; g.k = kk;
            g.tile = use_fp8_batch ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64;
            if (hc_fuse) {
                g.mode = NaxDenseMode::HcWrite; g.hc_x = sc.X.view(); g.hc_inj = sc.inj.view(); g.hc_count = HC;
            }
            return nax.dense_gemm(*stream, g);
        }
        return gemv(x, wt, y, rows, n, kk, hc_fuse);
    }

    // ---- P6 FITQ projections ---------------------------------------------------------------------------------
    // Workspace carve (same layout as FitqKernels::linear): x_rot F32 [RX, Kmax] | x_bf16 [RX, Kmax] | row_sums |
    // A8 q / s_x / qsum | split-K partials [8, Nmax] F32.
    struct FqWs { BufferView x_rot, x_bf16, row_sums, q, s_x, qsum, part; };
    uint32_t fq_kmax = 0, fq_nmax = 0;
    FqWs fq_carve(uint32_t rows, uint32_t kk) const {
        auto a256 = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
        const uint64_t M = rows, K = kk;
        FqWs o;
        uint64_t off = 0;
        auto take = [&](uint64_t bytes, uint64_t cap) {
            const BufferView v = sc.fq_ws.view(off, std::max<uint64_t>(bytes, 16));
            off += a256(cap);
            return v;
        };
        const uint64_t MX = RX, KX = fq_kmax;
        o.x_rot    = take(M * K * 4, MX * KX * 4);
        o.x_bf16   = take(M * K * 2, MX * KX * 2);
        o.row_sums = take(M * 4, MX * 4);
        o.q        = take(M * K, MX * KX);
        o.s_x      = take(M * (K / 256 + 1) * 4, MX * (KX / 256 + 1) * 4);
        o.qsum     = take(M * (K / 256 + 1) * 4, MX * (KX / 256 + 1) * 4);
        const uint64_t part_cap = std::max<uint64_t>(uint64_t(8) * fq_nmax * 4,
                                                     uint64_t(8) * kMaxTokensPerStep * 8192u * 4);
        o.part     = take(part_cap, part_cap);
        return o;
    }
    uint64_t fq_ws_bytes() const {
        auto a256 = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
        const uint64_t MX = RX, KX = fq_kmax;
        const uint64_t part_cap = std::max<uint64_t>(uint64_t(8) * fq_nmax * 4,
                                                     uint64_t(8) * kMaxTokensPerStep * 8192u * 4);
        return a256(MX * KX * 4) + a256(MX * KX * 2) + a256(MX * 4) + a256(MX * KX) +
               2u * a256(MX * (KX / 256 + 1) * 4) + a256(part_cap) + 256u;
    }
    // Ends a projection group: the FITQ and DynamoQ rotation caches are invalidated together (every caller that
    // rewrites an activation buffer in place resets before the next group reads it).
    void fq_reset() noexcept {
        fq_rot.valid = false;
        for (DqRot& r : dq_rot) r.valid = false;
        for (DqRot& r : dq_a8_rot) r.valid = false;
    }

    // ---- P6V FITQ helpers ----------------------------------------------------------------------------------------
    static constexpr uint32_t kP6vWsSlots = 8u;  // == size of Scratch::fq_p6v_ws
    // STRICT rot_out = 128 dense GEMV on FitqGemvP6v (rows-exact R = 1..8 per dispatch; the plan is fixed per shape).
    bool p6v_gemv_ok(const FitqLin& q) noexcept {
        if (!p6v_dense_dec || q.w.rot_out != 128u || (q.w.n % kFitqP6vBlock) != 0u || (q.w.k % 16u) != 0u ||
            !q.w.out_signs.valid() || fitq_code_info(q.w.code) == nullptr || !sc.fq_p6v_ws[0].valid()) {
            return false;
        }
        const FitqP6vPlan pl = fq_p6v_dec.plan(q.w.code, q.w.n, q.w.k);
        return pl.split_k != 0u && fitq_p6v_plan_ok(q.w.k, pl) &&
               sc.fq_p6v_ws[0].size >= fitq_p6v_gemv_workspace_bytes(q.w.n, pl.split_k);
    }
    // A FitqGemvP6v workspace slot not touched by any dispatch encoded since the last DispatchToDispatch barrier (two
    // dispatches that may run concurrently — one projection group, or the 8-row chunks of one projection — must never
    // share the self-resetting arrival counters / split partials). Wraps with a barrier.
    BufferView p6v_ws_take() {
        if (p6v_ws_live >= kP6vWsSlots) barrier();
        const uint32_t i = p6v_ws_next;
        p6v_ws_next = (p6v_ws_next + 1u) % kP6vWsSlots;
        ++p6v_ws_live;
        return sc.fq_p6v_ws[i].view();
    }
    // Greedy plain8 lm_head (rot_out = 1) on FitqGemvP6v: fused argmax / FP32 logits (same logit expression: 0-bit).
    bool p6v_head_ok() const noexcept {
        const FitqLin& h = w->fq_lm_head;
        return p6v_dense_dec && h.valid() && h.w.code == FitqCode::Plain8 && h.w.rot_out == 1u && (h.w.n % 16u) == 0u &&
               (h.w.k % 16u) == 0u && h.w.k <= fq_kmax && sc.fq_p6v_head_ws.valid() &&
               sc.fq_p6v_head_ws.size >= fitq_p6v_head_workspace_bytes(h.w.n);
    }
    bool can_fq_lm_head_argmax(uint32_t rows) const noexcept {
        return p6v_head_ok() && rows >= 1u && rows <= kMaxDecodeBatch && rows * 4u <= sc.am_ids.size;
    }
    // BM=16 NAX greedy plain8 lm_head argmax (Fast-Verify frames only; kFitqNaxP6vLmPlan Dev16 cells, R >= 6).
    bool can_fq_nax_lm_head_argmax(uint32_t rows) const noexcept {
        const FitqLin& h = w->fq_lm_head;
        return p6v_fv && p6v_dense_nax && fq_p6v_nax.opts().lm_argmax && !cfg.strict_rows_exact && rows >= 6u &&
               rows <= kMaxTreeRows && rows * 4u <= sc.am_ids.size &&
               kFitqNaxP6vLmPlan[fitq_nax_p6v_row_class(rows)] == static_cast<uint8_t>(FitqNaxP6vRoute::Dev16) &&
               h.valid() && h.w.code == FitqCode::Plain8 && h.w.rot_out == 1u && (h.w.k % 128u) == 0u &&
               sc.fq_p6v_lm_nax_ws.valid() &&
               sc.fq_p6v_lm_nax_ws.size >= fitq_nax_p6v_argmax_workspace_bytes(rows, h.w.k, h.w.n);
    }
    static FitqNaxP6vTile p6v_tile(FitqNaxP6vRoute r, uint32_t rot_out) noexcept {
        const bool bm16 = r == FitqNaxP6vRoute::Stg16 || r == FitqNaxP6vRoute::Dev16;
        if (rot_out == 128u) return bm16 ? FitqNaxP6vTile::Bm16n128 : FitqNaxP6vTile::Bm64n128;
        return bm16 ? FitqNaxP6vTile::Bm16n64 : FitqNaxP6vTile::Bm64n64;
    }
    static bool p6v_nax_route(FitqNaxP6vRoute r) noexcept {
        return r == FitqNaxP6vRoute::Stg64 || r == FitqNaxP6vRoute::Stg16 || r == FitqNaxP6vRoute::Dev64 ||
               r == FitqNaxP6vRoute::Dev16;
    }
    FitqNaxP6vHc p6v_hc() const noexcept {
        FitqNaxP6vHc hc{};
        hc.x = sc.X.view(); hc.inj = sc.inj.view(); hc.hc_count = HC; hc.hc_row_stride = W; hc.inj_stride = HC;
        return hc;
    }

    // y[rows, n] = W x for a FITQ projection. `strict` forces the STRICT rows-exact GEMV (<= 8-row chunks; bitwise
    // equal to 1-row decode); otherwise the FAST NAX tier (A8 under DYNAMO_P6_A8_PREFILL for >= 64 rows).
    // hc_fuse: HcWrite of y into sc.X afterwards (== the BF16 fused epilogue, which shares qw4_hc_write_elem).
    // P6V: the STRICT GEMV runs on FitqGemvP6v (rot_out = 128; HcWrite fused into its epilogue); NAX passes (and, with
    // `fv`, Fast-Verify frames of a strict call site) take the kFitqNaxP6vPlan route: Stg / Dev cells run the P6V BF16
    // GEMMs on the shared tier-1 rotation (HcWrite fused), Gemv cells the rows-exact chain, Base cells the pre-P6V chain.
    Status fq_linear(bool strict, const BufferView& x, const FitqLin& q, const BufferView& y, uint32_t rows,
                     bool hc_fuse = false, bool out_f32 = false, uint32_t y_stride = 0, bool fv = false) {
        const FitqOpts& o = fq.opts();
        const uint32_t K = q.w.k, N = q.w.n;
        if (K > fq_kmax || N > fq_nmax || rows > RX) return Status::Err(ErrorCode::InvalidArgument, "qwen4 fitq: workspace");
        if (!o.nax) strict = true;
        const bool a8 = !strict && o.a8_prefill && rows >= kFitqA8MinRows && K % kFitqA8Block == 0 &&
                        (q.rot_in == 256 || q.rot_in == 2048);
        FitqNaxP6vRoute p6r = FitqNaxP6vRoute::Base;
        if (p6v_dense_nax && !a8 && (!strict || (fv && p6v_fv))) {
            FitqNaxP6vLinearArgs la{};
            la.w = q.w; la.rows = rows; la.rot_in = q.rot_in; la.out_f32 = out_f32;
            if (hc_fuse) la.hc = p6v_hc();
            p6r = fq_p6v_nax.resolve_route(la);
            if (p6v_nax_route(p6r)) {
                strict = false;                       // P6V BF16 NAX GEMM (prompt pass or Fast-Verify cell)
            } else if (p6r == FitqNaxP6vRoute::Gemv) {
                strict = true;                        // measured rows-exact cell: the STRICT GEMV chain
            }                                         // Base: keep the caller's tier (pre-P6V chain)
        }
        const bool p6nax = !strict && p6v_nax_route(p6r);
        const uint32_t tier = strict ? 0u : (a8 ? 2u : 1u);
        const FqWs ws = fq_carve(rows, K);
        const bool hit = fq_rot.valid && fq_rot.x_addr == x.gpu_addr && fq_rot.sign_id == q.sign_id &&
                         q.sign_id != 0xFFFFFFFFu && fq_rot.rot_in == q.rot_in && fq_rot.k == K &&
                         fq_rot.rows == rows && fq_rot.tier == tier;
        if (!hit) {
            if (fq_rot.valid) barrier();  // a previous projection of this group may still read the rotated buffer
            FitqRotInArgs r{};
            r.x = x; r.sign_bits = q.sign_in; r.rows = rows; r.cols = K; r.rot_in = q.rot_in; r.x_stride = K;
            r.out_stride = K;
            if (tier == 0) {
                r.x_rot = ws.x_rot;
                Q4_TRY(fq.rot_in(*stream, r));
            } else if (tier == 2) {
                FitqA8Act act{ws.q, ws.s_x, ws.qsum, K};
                Q4_TRY(fq.rot_in_prefill_a8(*stream, r, act));
            } else {
                r.x_bf16 = ws.x_bf16; r.row_sums = ws.row_sums;
                Q4_TRY(fq.rot_in_prefill(*stream, r));
            }
            barrier();
            fq_rot = FqRot{true, x.gpu_addr, q.sign_id, q.rot_in, K, rows, tier};
        }
        const uint32_t ys = y_stride ? y_stride : N;
        const uint32_t esz = out_f32 ? 4u : 2u;
        bool hc_done = false;
        if (tier == 0 && p6v_gemv_ok(q) && (ys % 4u) == 0u) {
            // P6V STRICT GEMV: one dispatch per <= 8-row chunk, each on its own workspace slot (no barrier between
            // chunks); the HcWrite residual writers (gdn_out / attn_o) fuse X += y * inj into the epilogue.
            const bool hc = hc_fuse && !out_f32;
            const FitqCodeInfo* ci = fitq_code_info(q.w.code);
            for (uint32_t t0 = 0; t0 < rows; t0 += kMaxTokensPerStep) {
                const uint32_t Rr = std::min<uint32_t>(kMaxTokensPerStep, rows - t0);
                FitqP6vGemvArgs g{};
                g.code = q.w.code; g.streams = q.w.streams; g.s_row = q.w.s_row; g.out_signs = q.w.out_signs;
                g.x_rot = ws.x_rot.slice(uint64_t(t0) * K * 4, uint64_t(Rr) * K * 4);
                g.y = y.slice(uint64_t(t0) * ys * esz, uint64_t(Rr) * ys * esz);
                g.rows = Rr; g.n = N; g.k = K; g.x_stride = K; g.y_stride = ys;
                g.unit = ci->plain ? 1.0f : q.w.unit;  // plain8 carries no unit (== FitqKernels::gemv)
                g.out_f32 = out_f32;
                g.epilogue = hc ? FitqEpilogueMode::HcWrite : FitqEpilogueMode::Store;
                if (hc) {
                    g.hc_x = sc.X.view(uint64_t(t0) * W * 2u, uint64_t(Rr) * W * 2u);
                    g.hc_inj = sc.inj.view(uint64_t(t0) * HC * 2u, uint64_t(Rr) * HC * 2u);
                    g.hc_count = HC; g.hc_x_stride = W; g.inj_stride = HC;
                }
                g.workspace = p6v_ws_take();
                Q4_TRY(fq_p6v_dec.gemv(*stream, g));
            }
            c_p6v_dense_dec.fetch_add(1, std::memory_order_relaxed);
            if (hc) c_p6v_hc_fused.fetch_add(1, std::memory_order_relaxed);
            hc_done = hc;
        } else if (tier == 0) {
            // Fixed per-(N, K) split-K (never depends on Rr) to saturate 40 GPU cores on R=1..8 decode without
            // breaking rows-exact parity.
            uint32_t sk = 1u;
            if (o.opt && (K % 16u) == 0u) {
                const uint32_t kt = K / 16u;
                if (N <= 1024u && (kt % 8u) == 0u) sk = 8u;
                else if (N <= 2048u && (kt % 4u) == 0u) sk = 4u;
                else if (N <= 4096u && (kt % 2u) == 0u) sk = 2u;
                if (uint64_t(sk) * kMaxTokensPerStep * N * 4ULL > ws.part.size) sk = 1u;
            }
            for (uint32_t t0 = 0; t0 < rows; t0 += kMaxTokensPerStep) {
                const uint32_t Rr = std::min<uint32_t>(kMaxTokensPerStep, rows - t0);
                FitqGemvArgs g{};
                g.code = q.w.code; g.streams = q.w.streams; g.s_row = q.w.s_row; g.out_signs = q.w.out_signs;
                g.x_rot = ws.x_rot.slice(uint64_t(t0) * K * 4, uint64_t(Rr) * K * 4);
                g.y = y.slice(uint64_t(t0) * ys * esz, uint64_t(Rr) * ys * esz);
                g.part = ws.part; g.rows = Rr; g.n = N; g.k = K; g.rot_out = q.w.rot_out; g.split_k = sk;
                g.x_stride = K; g.y_stride = ys; g.unit = q.w.unit; g.out_f32 = out_f32;
                Q4_TRY(fq.gemv(*stream, g));
                if (sk > 1u) barrier();
            }
        } else if (tier == 2) {
            FitqGemmNaxA8Args g{};
            g.w = q.w; g.act = FitqA8Act{ws.q, ws.s_x, ws.qsum, K}; g.y = y; g.rows = rows; g.y_stride = ys;
            g.out_f32 = out_f32;
            Q4_TRY(fq.gemm_nax_a8(*stream, g));
        } else if (p6nax) {
            // P6V BF16 NAX GEMM on the tier-1 rotation (x' BF16 + row sums, identical producer to the pre-P6V chain).
            const FitqCodeInfo* ci = fitq_code_info(q.w.code);
            FitqNaxP6vRoute r = p6r;
            bool dev = r == FitqNaxP6vRoute::Dev64 || r == FitqNaxP6vRoute::Dev16;
            FitqNaxP6vGemmArgs g{};
            g.w = q.w.streams;
            if (dev && !ci->plain) {
                if (!sc.fq_p6v_wdec.valid() || sc.fq_p6v_wdec.size < uint64_t(N) * K) {
                    r = r == FitqNaxP6vRoute::Dev64 ? FitqNaxP6vRoute::Stg64 : FitqNaxP6vRoute::Stg16;  // same BM
                    dev = false;
                } else {
                    // Decode-once int8 scratch: a GEMM of this group may still read it -> barrier before rewriting.
                    if (p6v_wdec_live) barrier();
                    const BufferView wd = sc.fq_p6v_wdec.view(0, uint64_t(N) * K);
                    Q4_TRY(fq_p6v_nax.decode_i8(*stream, q.w, wd));
                    barrier();
                    g.w = wd;
                    p6v_wdec_live = true;
                }
            }
            g.op = !dev ? FitqNaxP6vOp::BfStg : (ci->plain ? FitqNaxP6vOp::BfU8 : FitqNaxP6vOp::BfI8);
            g.tile = p6v_tile(r, q.w.rot_out);
            g.code = q.w.code; g.s_row = q.w.s_row; g.out_signs = q.w.out_signs;
            g.a = ws.x_bf16; g.rs = ws.row_sums; g.y = y;
            if (hc_fuse && !out_f32 && fq_p6v_nax.opts().hc_fuse) {
                g.hc = p6v_hc();
                hc_done = true;
            }
            g.rows = rows; g.n = N; g.k = K; g.x_stride = K; g.y_stride = ys; g.rot_out = q.w.rot_out;
            g.unit = q.w.unit; g.out_f32 = out_f32;
            Q4_TRY(fq_p6v_nax.gemm(*stream, g));
            c_p6v_dense_nax.fetch_add(1, std::memory_order_relaxed);
            if (hc_done) c_p6v_nax_hc_fused.fetch_add(1, std::memory_order_relaxed);
            if (p6q_fv_frame) p6q_fv_hit = true;
        } else {
            const FitqCodeInfo* ci = fitq_code_info(q.w.code);
            FitqGemmNaxArgs g{};
            g.code = q.w.code; g.streams = q.w.streams; g.s_row = q.w.s_row; g.out_signs = q.w.out_signs;
            g.x_bf16 = ws.x_bf16; g.row_sums = ws.row_sums; g.y = y; g.rows = rows; g.n = N; g.k = K;
            g.rot_out = q.w.rot_out; g.unit = q.w.unit;
            g.u8_direct = ci != nullptr && ci->plain && o.u8direct && K % 128 == 0;
            Q4_TRY(fq.gemm_nax(*stream, g, out_f32, K, ys));
        }
        if (hc_fuse && !hc_done) {
            barrier();
            HcWriteArgs hw{};
            hw.x = sc.X.view(); hw.y = y; hw.inj = sc.inj.view(); hw.rows = rows; hw.d_model = D; hw.hc_count = HC;
            hw.y_stride = ys;
            Q4_TRY(k.hc_write(*stream, hw));
        }
        return Status::Ok();
    }

    // Projection dispatch: FITQ when the bundle quantised this projection, else the BF16 proj() (NAX | GEMV).
    Status lin(const Fwd& f, const BufferView& x, const FitqLin& q, const BufferView& wt, const BufferView& y,
               uint32_t rows, uint32_t n, uint32_t kk, bool hc_fuse = false) {
        // f.batch_nax on a FITQ bundle == a P6V Fast-Verify frame (p6q_fast_verify_on's FITQ arm).
        if (q.valid()) return fq_linear(!f.nax, x, q, y, rows, hc_fuse, false, 0, f.batch_nax);
        return proj(f, x, wt, y, rows, n, kk, hc_fuse);
    }
    // Rows-exact (never NAX) variant: router / shared gate scalar / any GEMV-only site.
    Status lin_strict(const BufferView& x, const FitqLin& q, const BufferView& wt, const BufferView& y, uint32_t rows,
                      uint32_t n, uint32_t kk, bool hc_fuse = false, bool out_f32 = false) {
        if (q.valid()) return fq_linear(true, x, q, y, rows, hc_fuse, out_f32);
        return gemv(x, wt, y, rows, n, kk, hc_fuse, out_f32);
    }
    // Projection dispatch with a DynamoQ view: DynamoQ when the bundle quantised this projection, else FITQ / BF16.
    Status lin(const Fwd& f, const BufferView& x, const FitqLin& q, const DqLin& d, const BufferView& wt,
               const BufferView& y, uint32_t rows, uint32_t n, uint32_t kk, bool hc_fuse = false) {
        if (d.valid()) return dq_linear(!f.nax, x, d, y, rows, hc_fuse, false, f.batch_nax);
        return lin(f, x, q, wt, y, rows, n, kk, hc_fuse);
    }

    // ---- P6 Phase C DynamoQ projections (spec §3.4-§3.5) -----------------------------------------------------
    // Rotation cache: two slots of x~ = H_rot(σ ⊙ x) (tier 0: FP32 for the STRICT GEMV / routed MoE, tier 1: BF16
    // for the NAX GEMM), keyed on (input address, act group, σ, rot, K, rows, tier). One rotation feeds every
    // projection of an act group (GDN qkv + z, shared + routed gate/up); fq_reset() ends a group.
    uint32_t dq_kmax = 0, dq_nmax = 0;
    uint64_t dq_part_bytes = 0, dq_lin_ws_bytes = 0;
    uint32_t dq_part_next = 0;
    BufferView dq_xt_view(uint32_t slot, uint32_t tier, uint32_t rows, uint32_t kk) const {
        return tier == 0 ? sc.dq_xf[slot].view(0, uint64_t(rows) * kk * 4u) : sc.dq_xb[slot].view(0, uint64_t(rows) * kk * 2u);
    }
    void dq_seed_rot_cache(uint32_t slot, const BufferView& x, const DqLin& d, uint32_t rows, uint32_t tier) noexcept {
        dq_rot[slot] = DqRot{true, x.gpu_addr, d.act_group_id, d.sign_mode, d.sign_seed, d.rot, d.w.k, rows, tier};
        dq_rot_next = slot ^ 1u;
    }
    Status dq_rotate(const BufferView& x, const DqLin& d, uint32_t rows, uint32_t tier, BufferView* xt) {
        const uint32_t K = d.w.k;
        if (K > dq_kmax || rows > RX) return Status::Err(ErrorCode::InvalidArgument, "qwen4 dynamoq: rotation workspace");
        for (uint32_t i = 0; i < 2; ++i) {
            const DqRot& r = dq_rot[i];
            if (r.valid && r.x_addr == x.gpu_addr && r.group == d.act_group_id && r.mode == d.sign_mode &&
                r.seed == d.sign_seed && r.rot == d.rot && r.k == K && r.rows == rows && r.tier == tier) {
                *xt = dq_xt_view(i, tier, rows, K);
                return Status::Ok();
            }
        }
        uint32_t i = !dq_rot[0].valid ? 0u : (!dq_rot[1].valid ? 1u : dq_rot_next);
        if (dq_rot[i].valid) barrier();  // a projection of the evicted group may still read this slot
        DqWhtArgs a{};
        a.x = x; a.xt = dq_xt_view(i, tier, rows, K); a.signs = d.signs(); a.rows = rows; a.cols = K; a.block = d.rot;
        a.x_stride = K; a.out_stride = K; a.x_f32 = false; a.out_bf16 = tier == 1;
        Q4_TRY(dq.wht_rows(*stream, a));
        barrier();
        dq_rot[i] = DqRot{true, x.gpu_addr, d.act_group_id, d.sign_mode, d.sign_seed, d.rot, K, rows, tier};
        dq_rot_next = i ^ 1u;
        *xt = a.xt;
        return Status::Ok();
    }
    // ---- P6Q A8 prefill (DynamoQ, !strict_rows_exact) -------------------------------------------------------------
    // The ONE A8 decision of a DynamoQ projection (the hc_read_nax a8 producer and dq_linear must agree): FAST NAX
    // prompt rows (>= kDqA8MinRows = 64, like the legacy DYNAMO_P6_A8_PREFILL route), WHT-128 rotation, K % 128 == 0,
    // the int8 x int{8,4,2} GEMM present. A row's tier depends only on its pass size (64-grid: cold == resumed).
    bool dq_use_a8(bool strict, const DqLin& d, uint32_t rows) {
        return p6q_a8_dense && !strict && rows >= kDqA8MinRows && rows <= RX && d.valid() && d.rot == 128u &&
               (d.w.k % 128u) == 0 && d.w.k <= dq_kmax && sc.dq_a8q[0].valid() &&
               dq.has_kernel(dq_nax_a8_kernel(d.w.bits)) && dq_use_nax(strict, false, d, rows);
    }
    // True whenever dq_linear(strict, ..., batch_nax) will read raw x (via dq_a8_act) rather than BF16 rotated x~.
    bool dq_will_use_a8(bool strict, bool batch_nax, const DqLin& d, uint32_t rows) {
        return dq_use_a8(strict, d, rows) ||
               (strict && batch_nax && dq_use_nax(strict, batch_nax, d, rows) && p6r_fv_a8_ok(d, rows));
    }
    DqA8Act dq_a8_view(uint32_t slot, uint32_t rows, uint32_t kk) const {
        return DqA8Act{sc.dq_a8q[slot].view(0, uint64_t(rows) * kk), sc.dq_a8sx[slot].view(0, uint64_t(rows) * (kk / 128u) * 4u),
                       kk};
    }
    void dq_seed_a8_cache(uint32_t slot, const BufferView& x, const DqLin& d, uint32_t rows) noexcept {
        dq_a8_rot[slot] = DqRot{true, x.gpu_addr, d.act_group_id, d.sign_mode, d.sign_seed, d.rot, d.w.k, rows, 2u};
        dq_a8_next = slot ^ 1u;
    }
    // A8 activations of x for d's act group (cache hit, else DqKernels::wht_i8s_prefill into the next slot).
    Status dq_a8_act(const BufferView& x, const DqLin& d, uint32_t rows, DqA8Act* act) {
        const uint32_t K = d.w.k;
        if (K > dq_kmax || rows > RX || !sc.dq_a8q[0].valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4 dynamoq: A8 activation workspace");
        }
        for (uint32_t i = 0; i < 2; ++i) {
            const DqRot& r = dq_a8_rot[i];
            if (r.valid && r.x_addr == x.gpu_addr && r.group == d.act_group_id && r.mode == d.sign_mode &&
                r.seed == d.sign_seed && r.rot == d.rot && r.k == K && r.rows == rows) {
                *act = dq_a8_view(i, rows, K);
                return Status::Ok();
            }
        }
        const uint32_t i = !dq_a8_rot[0].valid ? 0u : (!dq_a8_rot[1].valid ? 1u : dq_a8_next);
        if (dq_a8_rot[i].valid) barrier();  // a GEMM of the evicted group may still read this slot
        DqI8sArgs a{};
        a.x = x; a.signs = d.signs(); a.act = dq_a8_view(i, rows, K); a.rows = rows; a.cols = K; a.x_stride = K;
        a.x_f32 = false;
        Q4_TRY(dq.wht_i8s_prefill(*stream, a));
        barrier();
        dq_seed_a8_cache(i, x, d, rows);
        *act = a.act;
        return Status::Ok();
    }

    // NAX GEMM available for this weight (INT2 needs the metal4.1 kernel and DYNAMO_NO_P6C_DQ_I2_NAX unset).
    bool dq_nax_ok(const DqLin& d) {
        if (!nax_ready || no_nax || !dq.opts().nax || !dq.has_kernel(dq_nax_kernel(d.w.bits))) return false;
        return d.w.bits != 2u || dq.opts().i2_nax;
    }
    // y[rows, n] = W'' H_rot(σ ⊙ x). `strict`: STRICT rotate (FP32) + rows-exact GEMV in <= 8-row chunks (bitwise
    // equal to 1-row decode at any row count); else (prompt passes >= kDqNaxMinRows) the FAST NAX GEMM on the shared
    // BF16 x~ (Stage C-1 shared_rot) or, with DYNAMO_NO_P6C_DQ_SHARED_ROT / DYNAMO_P6_A8_PREFILL, DqKernels::linear's
    // own per-call route (fused WHT / prerot / A8). hc_fuse: HcWrite of y into sc.X afterwards.
    // P6i: decode_batch BM=16 NAX tile for this weight / row count (mirrors DqKernels::route's !strict_rows_exact arm).
    bool dq_batch_nax_ok(const DqLin& d, uint32_t rows) {
        if (rows > kMaxDecodeBatch || !dq_nax_ok(d)) return false;
        const DqBm16Plan pl = dq.bm16_plan(d.w.bits, rows, d.w.n, d.w.k);
        if (pl.kind == DqBm16Kind::Gemv) return false;
        if (pl.kind == DqBm16Kind::A8 && no_p6r_fv_a8) {
            return (d.w.bits == 4u || d.w.bits == 8u) && rows >= dq_nax_bm16_min_rows(d.w.bits, d.w.n) &&
                   dq.nax_tile(rows, d.w.bits) == DqKernels::NaxTile::Bm16;
        }
        return true;
    }
    // The ONE NAX decision of a DynamoQ projection: dq_linear's kernel pick AND every producer that writes the
    // rotated activation in the consumer's format (tier 1 BF16 vs tier 0 FP32) must call this with the same inputs.
    bool dq_use_nax(bool strict, bool batch_nax, const DqLin& d, uint32_t rows) {
        if (!strict) return rows >= kDqNaxMinRows && dq_nax_ok(d);
        return batch_nax && dq_batch_nax_ok(d, rows);
    }
    Status dq_linear(bool strict, const BufferView& x, const DqLin& d, const BufferView& y, uint32_t rows,
                     bool hc_fuse = false, bool out_f32 = false, bool batch_nax = false, int force_route = 0) {
        const uint32_t K = d.w.k, N = d.w.n;
        const uint32_t esz = out_f32 ? 4u : 2u;
        // P6W force_route: -1 = force GEMV (shared FP32 pre-pass), +1 = force A8 BM16 (shared q8 pre-pass), 0 = plan.
        const bool force_gemv = force_route < 0;
        const bool force_a8 = force_route > 0 && strict && batch_nax && p6r_fv_a8_hook() && sc.dq_a8q[0].valid() &&
                              d.valid() && d.rot == 128u && (K % 128u) == 0 && K <= dq_kmax &&
                              rows <= kDqNaxBm16MaxRows && dq_nax_ok(d);
        const bool nax = force_gemv ? false : (force_a8 ? true : dq_use_nax(strict, batch_nax, d, rows));
        if (nax && strict && p6q_fv_frame) p6q_fv_hit = true;  // P6Q fast verify: a BM=16 NAX projection ran
        // NAX prefill uses standalone coalesced qw4_hc_write (fusing HcWrite inside NAX GEMM adds register
        // pressure and strided RMWs: measured -117 ms regression on 4K prefill); GEMV decodes fuse HcWrite in-kernel.
        const bool fused_hc = hc_fuse && !nax && !no_p6e_dq_hc_fuse && !out_f32;
        // P6R Fast-Verify A8 BM=16 (strict call site + batch_nax == a Fast-Verify frame -> DqKernels::bm16_plan).
        const bool fv_a8 = force_a8 || (nax && strict && batch_nax && p6r_fv_a8_ok(d, rows));
        const bool fv_split = nax && strict && batch_nax && dq.nax_bm16_split(fv_a8, d.w.bits, rows, N, K) > 1u;
        if (dq_use_a8(strict, d, rows) || fv_a8) {
            // P6Q A8 prefill: int8 x~ (cached per act group; hc_read_nax(a8) seeds it) x int{8,4,2} -> int32, FP32 epi.
            DqA8Act act{};
            Q4_TRY(dq_a8_act(x, d, rows, &act));
            DqGemmNaxA8Args g{};
            g.w = d.w; g.act = act; g.y = y; g.rows = rows; g.y_stride = N; g.out_f32 = out_f32;
            if (fv_split) {
                g.part = sc.dq_part[dq_part_next].view();
                dq_part_next ^= 1u;
            }
            Q4_TRY(dq.gemm_nax_a8(*stream, g));
            (fv_a8 ? c_p6r_fv_a8 : c_p6q_a8_dense).fetch_add(1, std::memory_order_relaxed);
        } else if (nax && (no_dq_shared_rot || dq.opts().a8_prefill) && sc.dq_lin_ws.valid()) {
            DqLinearArgs a{};
            a.w = d.w; a.x = x; a.signs = d.signs(); a.rot = d.rot; a.y = y; a.workspace = sc.dq_lin_ws.view();
            a.rows = rows; a.x_stride = K; a.y_stride = N; a.out_f32 = out_f32;
            a.hc_fuse = fused_hc;
            if (fused_hc) {
                a.hc_x = sc.X.view(); a.hc_inj = sc.inj.view(); a.hc_count = HC; a.hc_row_stride = W; a.inj_stride = HC;
            }
            Q4_TRY(dq.linear(*stream, a));
        } else if (nax) {
            BufferView xt;
            Q4_TRY(dq_rotate(x, d, rows, 1, &xt));
            DqGemmNaxArgs g{};
            g.w = d.w; g.x = xt; g.y = y; g.rows = rows; g.x_stride = K; g.y_stride = N; g.amode = DqAMode::Bf16;
            g.out_f32 = out_f32;
            g.hc_fuse = fused_hc;
            if (fused_hc) {
                g.hc_x = sc.X.view(); g.hc_inj = sc.inj.view(); g.hc_count = HC; g.hc_row_stride = W; g.inj_stride = HC;
            }
            if (fv_split) {
                g.part = sc.dq_part[dq_part_next].view();
                dq_part_next ^= 1u;
            }
            Q4_TRY(dq.gemm_nax(*stream, g));
        } else {
            BufferView xt;
            Q4_TRY(dq_rotate(x, d, rows, 0, &xt));
            const uint32_t step = dq.max_gemv_rows();
            for (uint32_t t0 = 0; t0 < rows; t0 += step) {
                const uint32_t Rr = std::min<uint32_t>(step, rows - t0);
                DqGemvArgs g{};
                g.w = d.w;
                g.xt = xt.slice(uint64_t(t0) * K * 4u, uint64_t(Rr) * K * 4u);
                g.y = y.slice(uint64_t(t0) * N * esz, uint64_t(Rr) * N * esz);
                // Two-slot split-K partial ring (advanced only by split gemvs, the ones with an internal barrier): a
                // split gemv's reduce may overlap the NEXT split gemv's partials, never the one after (that one
                // follows the next split gemv's own barrier).
                g.part = sc.dq_part[dq_part_next].view();
                if (dq_gemv_split_k(N, K, d.w.bits) > 1u) dq_part_next ^= 1u;
                g.rows = Rr; g.x_stride = K; g.y_stride = N; g.split_k = 0; g.out_f32 = out_f32;
                g.hc_fuse = fused_hc;
                if (fused_hc) {
                    g.hc_x = sc.X.view(uint64_t(t0) * W * 2u);
                    g.hc_inj = sc.inj.view(uint64_t(t0) * HC * 2u);
                    g.hc_count = HC; g.hc_row_stride = W; g.inj_stride = HC;
                }
                Q4_TRY(dq.gemv(*stream, g));
                // P6o exact-R R = 3..8 kernels (routing is inside DqKernels::gemv; same query, same inputs).
                if (dq.gemv_p6o(d.w.bits, Rr, N, K) != kDqGemvP6oBase) {
                    c_p6o_dq_gemv.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        if (hc_fuse && !fused_hc) {
            barrier();
            HcWriteArgs hw{};
            hw.x = sc.X.view(); hw.y = y; hw.inj = sc.inj.view(); hw.rows = rows; hw.d_model = D; hw.hc_count = HC;
            hw.y_stride = N;
            Q4_TRY(k.hc_write(*stream, hw));
        }
        return Status::Ok();
    }
    // BF16 x~ = H_128(σ_lm ⊙ x) of `rows` rows for the rotated Q4-g64 draft head (DynamoQ INT8 lm_head basis).
    Status dq_head_rotate(const BufferView& x, uint32_t rows, BufferView* out) {
        if (rows > kMaxDecodeBatch || !sc.dq_head_x.valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4 dynamoq: Q4 head rotation rows");
        }
        const DqLin& h = w->dq_lm_head;
        DqWhtArgs a{};
        a.x = x; a.xt = sc.dq_head_x.view(0, uint64_t(rows) * D * 2u); a.signs = h.signs(); a.rows = rows; a.cols = D;
        a.block = h.rot; a.x_stride = D; a.out_stride = D; a.x_f32 = false; a.out_bf16 = true;
        Q4_TRY(dq.wht_rows(*stream, a));
        barrier();
        *out = a.xt;
        return Status::Ok();
    }
    bool dq_q4_draft() const noexcept { return dynamoq && q4_rotated && use_q4() && rt_screen.load(std::memory_order_relaxed); }

    // Token embedding into `hc` copies per row (FP8: BF16 table; FITQ: int8row gather, exact (u8 - 128) * scale).
    Status embed_rows(const BufferView& ids, const BufferView& x, uint32_t rows, uint32_t hc) {
        if (w->fitq && w->fq_embed_u8.valid()) {
            FitqGatherArgs g{};
            g.u8_table = w->fq_embed_u8; g.scales = w->fq_embed_scale; g.ids = ids; g.out = x; g.rows = rows;
            g.dim = D; g.hc_streams = hc;
            return fq.gather(*stream, g);
        }
        EmbedArgs ea{};
        ea.ids = ids; ea.embed = w->embed; ea.x = x; ea.rows = rows; ea.d_model = D; ea.hc_count = hc; ea.vocab = V;
        return k.embed_hc_init(*stream, ea);
    }

    // F32 lm_head logits of `rows` rows of x (BF16 [rows, D]) -> out [rows, V] (rows-exact on both tiers).
    // (FITQ bundles: the P6V BM=16 plain8 NAX argmax, Fast-Verify frames only — see can_fq_nax_lm_head_argmax.)
    bool can_dq_nax_lm_head_argmax(uint32_t rows) noexcept {
        if (w->fitq) return p6q_fv_frame && can_fq_nax_lm_head_argmax(rows);
        return !no_p6j_batch_lm_nax && !dq.opts().strict_rows_exact && dq.opts().nax && dq.opts().p6f_dq_nax_bm16 &&
               rows >= 6u && rows <= kMaxDecodeBatch && w->dq_lm_head.valid() && w->dq_lm_head.w.bits == 8u &&
               dq.has_kernel(DqKernel::NaxBm16ArgmaxI8) &&
               sc.logits.size >= dq_nax_bm16_argmax_scratch_bytes(rows, V);
    }
    Status head_nax_argmax_greedy(const BufferView& x, uint32_t rows) {
        if (p6q_fv_frame) p6q_fv_hit = true;  // P6Q fast verify: BM=16 NAX lm_head argmax
        fq_reset();
        if (w->fitq) {
            // P6V: plain8 lm_head BM=16 NAX tile with the fused per-tile argmax + block reduce (lowest id on ties).
            FitqNaxP6vArgmaxArgs a{};
            a.w = w->fq_lm_head.w; a.x = x; a.sign_in = w->fq_lm_head.sign_in;
            a.out_id = sc.am_ids.view(0, uint64_t(rows) * 4u); a.out_val = sc.am_vals.view(0, uint64_t(rows) * 4u);
            a.workspace = sc.fq_p6v_lm_nax_ws.view();
            a.rows = rows; a.x_stride = D; a.rot_in = w->fq_lm_head.rot_in; a.route = FitqNaxP6vRoute::Dev16;
            const Status s = fq_p6v_nax.lm_head_argmax(*stream, a);
            if (s.ok()) c_p6v_lm_nax.fetch_add(1, std::memory_order_relaxed);
            fq_reset();
            return s;
        }
        BufferView xt;
        Q4_TRY(dq_rotate(x, w->dq_lm_head, rows, 1u, &xt));
        DqGemmNaxArgmaxArgs a{};
        a.w = w->dq_lm_head.w;
        a.x = xt;
        a.scratch = sc.logits.view();
        a.out_id = sc.am_ids.view();
        a.out_val = sc.am_vals.view();
        a.rows = rows;
        a.x_stride = D;
        a.amode = DqAMode::Bf16;
        const Status s = dq.gemm_nax_bm16_argmax(*stream, a);
        fq_reset();
        return s;
    }
    // (FITQ bundles: the P6V fused plain8 argmax, rows-exact; a Fast-Verify frame whose BM=16 NAX head applies skips it.)
    bool can_dq_lm_head_argmax(uint32_t rows) noexcept {
        if (w->fitq) return can_fq_lm_head_argmax(rows) && !(p6q_fv_frame && can_fq_nax_lm_head_argmax(rows));
        if (p6q_fv_frame && !no_p6w_lm_nax && rows >= p6w_lm_nax_min_r && can_dq_nax_lm_head_argmax(rows)) {
            return false;
        }
        const uint32_t max_r = (!no_p6m_lm_argmax_r8 && k.opts().p6m_lm_argmax_r8 && k.opts().p6h_decode_fuse) ? 8u : 4u;
        return !no_p6h_decode_fuse && k.opts().p6h_decode_fuse && rows >= 1u && rows <= max_r &&
               w->dq_lm_head.valid() && w->dq_lm_head.w.bits == 8u && dq_gemv_split_k(V, D, 8u) == 1u &&
               dq_gemv_sg_split(V, D, 8u, 1u) == 1u &&
               sc.logits.size >= dq_lm_head_argmax_scratch_bytes(rows, V);
    }
    // FITQ plain8 lm_head on FitqGemvP6v: STRICT σ rotation, then <= 8-row chunks of the fused argmax kernel (one
    // shared workspace -> a barrier between chunks) or of the FP32 logits kernel (same logit expression).
    Status fq_head_p6v(const BufferView& x, uint32_t rows, const BufferView* logits_out) {
        const FitqLin& h = w->fq_lm_head;
        const uint32_t K = h.w.k, N = h.w.n;
        fq_reset();
        const FqWs ws = fq_carve(rows, K);
        FitqRotInArgs r{};
        r.x = x; r.sign_bits = h.sign_in; r.x_rot = ws.x_rot; r.rows = rows; r.cols = K; r.rot_in = h.rot_in;
        r.x_stride = D; r.out_stride = K;
        Q4_TRY(fq.rot_in(*stream, r));
        barrier();
        for (uint32_t t0 = 0; t0 < rows; t0 += kMaxTokensPerStep) {
            const uint32_t Rr = std::min<uint32_t>(kMaxTokensPerStep, rows - t0);
            if (t0 > 0 && logits_out == nullptr) barrier();  // the argmax counter / block slots are reused
            FitqP6vHeadArgs a{};
            a.streams = h.w.streams; a.s_row = h.w.s_row;
            a.x_rot = ws.x_rot.slice(uint64_t(t0) * K * 4, uint64_t(Rr) * K * 4);
            a.rows = Rr; a.n = N; a.k = K; a.x_stride = K; a.y_stride = N;
            a.unit = 1.0f;  // plain8: no unit scale (the kernel passes a.unit through verbatim)
            if (logits_out != nullptr) {
                a.logits = logits_out->slice(uint64_t(t0) * N * 4, uint64_t(Rr) * N * 4);
                Q4_TRY(fq_p6v_dec.lm_head_logits(*stream, a));
                c_p6v_lm_logits.fetch_add(1, std::memory_order_relaxed);
            } else {
                a.workspace = sc.fq_p6v_head_ws.view();
                a.out_id = sc.am_ids.view(uint64_t(t0) * 4u, uint64_t(Rr) * 4u);
                a.out_val = sc.am_vals.view(uint64_t(t0) * 4u, uint64_t(Rr) * 4u);
                Q4_TRY(fq_p6v_dec.lm_head_argmax(*stream, a));
                c_p6v_lm_argmax.fetch_add(1, std::memory_order_relaxed);
            }
        }
        fq_reset();
        return Status::Ok();
    }
    Status head_argmax_greedy(const BufferView& x, uint32_t rows) {
        if (w->fitq) return fq_head_p6v(x, rows, nullptr);
        fq_reset();
        BufferView xt;
        Q4_TRY(dq_rotate(x, w->dq_lm_head, rows, 0u, &xt));
        DqLmHeadArgmaxArgs a{};
        a.w = w->dq_lm_head.w.q;
        a.scales = w->dq_lm_head.w.scales;
        a.xt = xt;
        a.scratch = sc.logits.view();
        a.out_id = sc.am_ids.view();
        a.out_val = sc.am_vals.view();
        a.rows = rows;
        a.n = V;
        a.k = D;
        a.group_size = w->dq_lm_head.w.group_size;
        a.x_stride = D;
        a.scale_bf16 = w->dq_lm_head.w.scale_bf16;
        const Status s = k.dq_lm_head_argmax(*stream, a);
        if (s.ok() && k.dq_lm_head_argmax_uses_p6o(rows)) c_p6o_lm_argmax.fetch_add(1, std::memory_order_relaxed);
        fq_reset();
        return s;
    }
    Status head_logits(const BufferView& x, const BufferView& out, uint32_t rows) {
        if (w->dq_lm_head.valid()) {
            // Exact WHT-INT8 head: STRICT rotate + rows-exact GEMV (any row count, both tiers).
            fq_reset();
            const Status s = dq_linear(true, x, w->dq_lm_head, out, rows, false, /*out_f32=*/true);
            fq_reset();
            return s;
        }
        if (w->fq_lm_head.valid()) {
            // P6V: the same logit expression as the fused greedy argmax (logits + argmax == fused argmax, 0-bit).
            if (p6v_head_ok() && rows * uint64_t(V) * 4u <= out.size) return fq_head_p6v(x, rows, &out);
            fq_reset();
            const Status s = fq_linear(true, x, w->fq_lm_head, out, rows, false, /*out_f32=*/true);
            fq_reset();
            return s;
        }
        return gemv(x, w->lm_head, out, rows, V, D, false, /*out_f32=*/true);
    }

    // ---- P6Q Fast-Verify ----------------------------------------------------------------------------------------
    // Verify frames of R >= 6 rows (spec_step / p6_verify_step / p6_verify_tree16_step) take decode_batch's P6i BM=16
    // NAX tile for the DynamoQ dense projections (Fwd::batch_nax: tolerance-equal, NOT rows-exact), the T16x64 NAX
    // mixer HcRead and the BM=16 lm_head (greedy fused argmax / logits). The routed MoE stays on moe_str (batch_moe_nax
    // is Batch-mode only). Exactly decode_batch's gate + R >= 6; off under strict_rows_exact /
    // DYNAMO_NO_P6Q_FAST_VERIFY=1 / DYNAMO_NO_P6I_BATCH_NAX=1 (the verify then stays 0-bit == R = 1 decode).
    // P6R: the frame gate is p6r_fv_min_rows (default 4, DYNAMO_P6R_FV_MIN_ROWS; P6Q shipped 6). It only opens the frame:
    // each route below still applies its own crossover (dq_nax_bm16_min_rows, hc_batch_min_eff(), the BM=16 lm_head's
    // R >= 6), so R = 4 / 5 frames stay exact until a route's crossover reaches them.
    // P6V FITQ arm: p6v_fv (FitqOpts::p6v_fv && p6v_dense_nax && !cfg.strict_rows_exact && !DYNAMO_NO_P6Q_FAST_VERIFY,
    // decided in init_p6v — NOT dq.opts(), whose strict_rows_exact defaults to true on non-DynamoQ bundles). It opens the
    // trunk dense projections to the kFitqNaxP6vPlan Fast-Verify cells (R >= 4), the BM=16 plain8 lm_head argmax
    // (R >= 6) and the T16x64 NAX HcRead past its crossover; router / shared / routed experts stay rows-exact.
    bool p6q_fast_verify_on(uint32_t rows) const noexcept {
        if (fitq) return p6v_fv && !no_nax && rows >= p6r_fv_min_rows && rows <= kMaxTreeRows;
        return dynamoq && !no_p6q_fast_verify && !no_nax && !no_p6i_batch_nax && !dq.opts().strict_rows_exact &&
               dq.opts().nax && dq.opts().p6f_dq_nax_bm16 && !no_dq_shared_rot && !dq.opts().a8_prefill &&
               rows >= p6r_fv_min_rows && rows <= kMaxDecodeBatch;
    }
    bool verify_mixer_nax(bool batch_nax, uint32_t rows) const noexcept {
        return batch_nax && rows >= hc_batch_min_eff() && nax_ready && !no_p6l_hc_batch_nax && !no_m4_nax_all;
    }
    // P6R Fast-Verify A8 BM=16 (wired to DqKernels::bm16_plan / nax_a8_bm16_beneficial):
    // a Fast-Verify DynamoQ projection takes int8 x~ (dq_a8_act) x A8 BM=16 (+ split-K) when A8 beats BF16/GEMV.
    // Disabled under strict_rows_exact (Fast-Verify is off there) or DYNAMO_NO_P6R_FV_A8=1.
    bool p6r_fv_a8_hook() const noexcept { return !no_p6r_fv_a8 && dq.p6r_bm16_active(); }
    bool p6r_fv_a8_ok(const DqLin& d, uint32_t rows) {
        if (!p6r_fv_a8_hook() || !p6q_fv_frame || !sc.dq_a8q[0].valid() || !d.valid() || d.rot != 128u ||
            (d.w.k % 128u) != 0 || d.w.k > dq_kmax || rows > kDqNaxBm16MaxRows) {
            return false;
        }
        return dq.nax_a8_bm16_beneficial(d.w.bits, rows, d.w.n, d.w.k);
    }
    // F32 verify logits: the BM=16 NAX lm_head under fast verify (decode_batch's P6j route), else head_logits.
    Status verify_head_logits(bool batch_nax, const BufferView& x, const BufferView& out, uint32_t rows) {
        if (batch_nax && !no_p6j_batch_lm_nax && w->dq_lm_head.valid()) {
            fq_reset();
            const Status s = dq_linear(true, x, w->dq_lm_head, out, rows, false, /*out_f32=*/true, /*batch_nax=*/true);
            fq_reset();
            return s;
        }
        return head_logits(x, out, rows);
    }
    void p6q_fv_begin(bool on) noexcept {
        p6q_fv_frame = on;
        p6q_fv_hit = false;
        if (on && fitq) c_p6v_fv_frames.fetch_add(1, std::memory_order_relaxed);
    }
    void p6q_fv_end() noexcept {
        if (p6q_fv_frame && p6q_fv_hit) c_p6q_fast_verify.fetch_add(1, std::memory_order_relaxed);
        p6q_fv_frame = false;
        p6q_fv_hit = false;
    }

    // FITQ routed MoE (STRICT, <= 8-row chunks, any pass size): router -> route -> shared expert -> fused gate_up
    // (σ_gu rotation shared with the shared expert when the sign record is the same) -> per-expert down ->
    // Qwen4 moe_combine (ascending expert id + shared + HcWrite), identical combine semantics to the FP8 path.
    // P6V: prompt passes on FitqMoePrefillP6v (unified mixed-code tiles) and decode / verify blocks on FitqMoeP6v (gate_up
    // + down + combine with the shared expert * sigmoid(sh_gate) + HcWrite fused); DYNAMO_QW4_PROFILE=2 splits the layer
    // into "moe_fq_sh" (router + shared expert) and "moe_fq" (routed experts + combine) instead of leaking it into the
    // next layer's hc_read_1 (or the final mixer).
    Status encode_moe_fitq(const Fwd& f_in, const LayerWeights& L, uint32_t l) {
        const MoeWeights& Mw = L.moe;
        const FitqMoeWeights& X = Mw.fq_experts;
        const uint32_t rows = f_in.rows, E = mc.num_experts, K = mc.top_k, Is = mc.shared_inter, Iff = mc.moe_inter;
        Fwd f = f_in;
        f.batch_nax = false;  // Fast-Verify covers the trunk projections only: the shared expert stays rows-exact
        fq_reset();
        // P6V Wave 3: a BF16 router (no FITQ router weight) goes through router_gemv = the P6n register-tiled router
        // GEMM on rows >= 16 (0-bit == the IEEE GEMV lin_strict used; ~3.3x on prefill), the same GEMV below 16 rows.
        if (Mw.fq_router.valid()) {
            Q4_TRY(lin_strict(sc.x_in.view(), Mw.fq_router, Mw.router, sc.m_logits.view(), rows, E, D));
        } else {
            Q4_TRY(router_gemv(Mw.router, rows));
        }
        Q4_TRY(lin(f, sc.x_in.view(), Mw.fq_sh_gate, Mw.sh_gate, sc.m_shg.view(), rows, Is, D));
        Q4_TRY(lin(f, sc.x_in.view(), Mw.fq_sh_up, Mw.sh_up, sc.m_shu.view(), rows, Is, D));
        Q4_TRY(lin_strict(sc.x_in.view(), Mw.fq_sh_gate_scalar, Mw.sh_gate_scalar, sc.m_shgate.view(), rows, 1, D));
        barrier();
        MoeRouteArgs ra{sc.m_logits.view(), sc.m_ids.view(), sc.m_w.view(), sc.m_probs.view(), rows, E, K, E};
        Q4_TRY(k.moe_route(*stream, ra));
        SwigluArgs sw{sc.m_shg.view(), sc.m_shu.view(), sc.m_shh.view(), rows, Is, 0, 0, 0};
        Q4_TRY(k.swiglu(*stream, sw));
        barrier();
        fq_reset();
        Q4_TRY(lin(f, sc.m_shh.view(), Mw.fq_sh_down, Mw.sh_down, sc.m_sho.view(), rows, D, Is));
        barrier();
        Q4_TRY(prof_split("moe_fq_sh"));
        // Shared/routed experts: GPU-driven NAX prefill on >= 16-row passes when opt is active,
        // else rows-exact <= 8-row decode (fast indirect/split-K/prerot or legacy P6b loop under NO_P6B_FITQ_OPT).
        if (f.nax && fq.opts().nax && fq.opts().opt && E <= 1024u && (Iff % 256u) == 0u && (D % 128u) == 0u &&
            sc.nax_ws.valid()) {
            fq_reset();
            BufferView y_sorted, inv;
            const bool pf_p6v = p6v_moe_pf && (D % 256u) == 0u && X.rot_gu != 0u && (D % X.rot_gu) == 0u &&
                                sc.nax_ws.size >= fitq_moe_prefill_p6v_workspace_bytes(rows, K, D, Iff, E);
            if (pf_p6v) {
                FitqMoePrefillP6vArgs pa{};
                pa.x = sc.x_in.view(); pa.sign_gu = X.sign_gu; pa.ids = sc.m_ids.view(); pa.weights = sc.m_w.view();
                pa.gate_up_refs = X.gate_up_refs; pa.down_refs = X.down_refs; pa.out = sc.y.view();
                pa.workspace = sc.nax_ws.view(); pa.tokens = rows; pa.top_k = K; pa.n_experts = E;
                pa.d_model = D; pa.d_ff = Iff; pa.x_stride = D; pa.out_stride = D; pa.rot_gu = X.rot_gu;
                pa.act = FitqMoeActivation::SiluSwiglu; pa.skip_combine = true;  // shared + HcWrite: moe_combine_inv
                pa.split_gu = p6v_moe_pf_split_gu;  // Wave 3: single-op gate_up (DYNAMO_P6V_FITQ_MOE_PF_SPLIT_GU=1 reverts)
                FitqMoePrefillP6vViews v{};
                Q4_TRY(fq_p6v_pf.run(*stream, pa, &v));
                y_sorted = v.y_sorted;
                inv = v.inv;
                c_p6v_moe_pf.fetch_add(1, std::memory_order_relaxed);
            } else {
                FitqMoeNaxGpuArgs ga{};
                ga.x = sc.x_in.view(); ga.sign_gu = X.sign_gu; ga.ids = sc.m_ids.view(); ga.weights = sc.m_w.view();
                ga.gate_up_refs = X.gate_up_refs; ga.down_refs = X.down_refs; ga.out = sc.y.view();
                ga.workspace = sc.nax_ws.view(); ga.tokens = rows; ga.top_k = K; ga.n_experts = E;
                ga.d_model = D; ga.d_ff = Iff; ga.x_stride = D; ga.out_stride = D; ga.rot_gu = X.rot_gu;
                ga.ct_mask_gu = X.ct_mask_gu; ga.ct_mask_dn = X.ct_mask_dn; ga.act = FitqMoeActivation::SiluSwiglu;
                ga.skip_combine = true;
                Q4_TRY(fq.moe_nax_gpu(*stream, ga, &y_sorted, &inv));
            }
            barrier();
            NaxMoeCombineInvArgs ca{};
            ca.y_sorted = y_sorted; ca.inv = inv; ca.ids = sc.m_ids.view();
            ca.shared = sc.m_sho.view(); ca.shared_gate = sc.m_shgate.view(); ca.out = sc.y.view();
            ca.hc_x = sc.X.view(); ca.hc_inj = sc.inj.view();
            ca.tokens = rows; ca.top_k = K; ca.d_model = D; ca.has_shared = true; ca.hc_fuse = true; ca.hc_count = HC;
            Q4_TRY(nax.moe_combine_inv(*stream, ca));
            if (f.collect) {
                barrier(StageBarrier::DispatchToBlit);
                stream->copy_buffer(sc.m_ids.view(), sc.rt_dump.view(uint64_t(l) * R * K * 4u),
                                    uint64_t(rows) * K * 4u);
                barrier(StageBarrier::BlitToDispatch);
            }
            barrier();
            Q4_TRY(prof_split("moe_fq"));
            return Status::Ok();
        }
        // Routed experts decode / verify: σ_gu rotation of x (STRICT FP32).
        fq_reset();
        const FqWs ws = fq_carve(rows, D);
        {
            FitqRotInArgs r{};
            r.x = sc.x_in.view(); r.sign_bits = X.sign_gu; r.x_rot = ws.x_rot; r.rows = rows; r.cols = D;
            r.rot_in = X.rot_gu; r.x_stride = D; r.out_stride = D;
            Q4_TRY(fq.rot_in(*stream, r));
            barrier();
        }
        const bool fast_dec = fq.opts().opt && (Iff % 128u) == 0u && (D % 128u) == 0u && Iff <= 2048u &&
                              sc.fq_moe_dec_ws.valid();
        const uint32_t dec_sk = (D >= 1024u && ((D / 16u) % 4u) == 0u) ? 4u : 1u;
        const uint32_t blk = fast_dec ? std::min<uint32_t>(kMaxDecodeBatch, std::max<uint32_t>(1u, 128u / K))
                                      : kMaxTokensPerStep;
        // P6V: gate_up k4 mirrors moe_decode_fast(split_k = 4) and gate_up k1 the per-code strict chain, both 0-bit with
        // the qw4 moe_combine (expert order + shared * sigmoid(sh_gate) + HcWrite) fused into the third dispatch. A block
        // whose pre-P6V chain was moe_decode_fast with split_k = 1 keeps it (no bitwise twin).
        const bool p6v_dec_geom = p6v_moe_dec && K <= 8u && (Iff % 256u) == 0u && Iff <= 512u && (D % 128u) == 0u &&
                                  sc.fq_p6v_gu.valid();
        for (uint32_t t0 = 0; t0 < rows; t0 += blk) {
            const uint32_t n = std::min<uint32_t>(blk, rows - t0);
            if (p6v_dec_geom && sc.fq_p6v_gu.size >= fitq_moe_p6v_gu_bytes(n, K, Iff) &&
                sc.m_ye.size >= fitq_moe_p6v_y_bytes(n, K, D)) {
                const bool fast_blk = fast_dec && n * K <= 128u;
                if (!fast_blk || dec_sk == 4u) {
                    const FitqMoeP6vKernel gk = (fast_blk && !fq_p6v_moe.opts().strict) ? FitqMoeP6vKernel::GuK4
                                                                                        : FitqMoeP6vKernel::GuK1;
                    FitqMoeP6vArgs a{};
                    a.x_rot = ws.x_rot.slice(uint64_t(t0) * D * 4, uint64_t(n) * D * 4);
                    a.ids = sc.m_ids.view(uint64_t(t0) * K * 4, uint64_t(n) * K * 4);
                    a.weights = sc.m_w.view(uint64_t(t0) * K * 2, uint64_t(n) * K * 2);
                    a.gate_up_refs = X.gate_up_refs; a.down_refs = X.down_refs;
                    a.gu = sc.fq_p6v_gu.view(0, fitq_moe_p6v_gu_bytes(n, K, Iff));
                    a.y = sc.m_ye.view(0, fitq_moe_p6v_y_bytes(n, K, D));
                    a.out = sc.y.view(uint64_t(t0) * D * 2, uint64_t(n) * D * 2);
                    a.shared = sc.m_sho.view(uint64_t(t0) * D * 2, uint64_t(n) * D * 2);
                    a.shared_gate = sc.m_shgate.view(uint64_t(t0) * 2, uint64_t(n) * 2);
                    a.hc_x = sc.X.view(uint64_t(t0) * W * 2, uint64_t(n) * W * 2);
                    a.hc_inj = sc.inj.view(uint64_t(t0) * HC * 2, uint64_t(n) * HC * 2);
                    a.rows = n; a.top_k = K; a.d_model = D; a.d_ff = Iff; a.x_stride = D; a.out_stride = D;
                    a.shared_stride = D; a.gate_stride = 1; a.hc_count = HC; a.hc_row_stride = W; a.inj_stride = HC;
                    a.expert_order = true; a.has_shared = true; a.hc_fuse = true;
                    a.act = FitqMoeActivation::SiluSwiglu;
                    a.n_experts = E;
                    if (sc.fq_moe_dec_ws.valid()) a.group_ws = sc.fq_moe_dec_ws.view();
                    if (fq_p6v_moe.grouped_ok(a)) {
                        const FitqMoeP6vKernel grp_gk =
                            (gk == FitqMoeP6vKernel::GuK4) ? FitqMoeP6vKernel::GuGrpK4 : FitqMoeP6vKernel::GuGrpK1;
                        Q4_TRY(fq_p6v_moe.group(*stream, a));
                        barrier();
                        Q4_TRY(fq_p6v_moe.gate_up_grouped(*stream, a, grp_gk));
                        barrier();
                        Q4_TRY(fq_p6v_moe.down_grouped(*stream, a));
                        barrier();
                    } else {
                        Q4_TRY(fq_p6v_moe.gate_up(*stream, a, gk));
                        barrier();
                        Q4_TRY(fq_p6v_moe.down(*stream, a, FitqMoeP6vKernel::Dn));
                        barrier();
                    }
                    Q4_TRY(fq_p6v_moe.combine(*stream, a));
                    barrier();
                    c_p6v_moe_dec.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
            }
            FitqMoeDecodeArgs d{};
            d.x_rot = ws.x_rot.slice(uint64_t(t0) * D * 4, uint64_t(n) * D * 4);
            d.h = sc.m_h.view(0, uint64_t(n) * K * Iff * 2);
            d.ids = sc.m_ids.view(uint64_t(t0) * K * 4, uint64_t(n) * K * 4);
            d.weights = sc.m_w.view(uint64_t(t0) * K * 2, uint64_t(n) * K * 2);
            d.y = sc.m_ye.view(0, uint64_t(n) * K * D * 2);
            d.out = sc.y.view(uint64_t(t0) * D * 2, uint64_t(n) * D * 2);
            d.rows = n; d.top_k = K; d.d_model = D; d.d_ff = Iff; d.x_stride = D; d.out_stride = D;
            d.act = FitqMoeActivation::SiluSwiglu;
            if (fast_dec && n * K <= 128u) {
                FitqMoeDecodeFastArgs fa{};
                fa.x_rot = d.x_rot; fa.ids = d.ids; fa.weights = d.weights;
                fa.gate_up_refs = X.gate_up_refs; fa.down_refs = X.down_refs;
                fa.h = d.h; fa.y = d.y; fa.workspace = sc.fq_moe_dec_ws.view();
                fa.rows = n; fa.top_k = K; fa.d_model = D; fa.d_ff = Iff; fa.x_stride = D;
                fa.split_k = dec_sk; fa.ct_mask_gu = X.ct_mask_gu; fa.ct_mask_dn = X.ct_mask_dn;
                fa.act = FitqMoeActivation::SiluSwiglu;
                Q4_TRY(fq.moe_decode_fast(*stream, fa));
                barrier();
            } else {
                d.refs = X.gate_up_refs;
                for (uint32_t ct = 0; ct < 8; ++ct) {
                    if (X.ct_mask_gu & (1u << ct)) Q4_TRY(fq.moe_gate_up(*stream, d, static_cast<FitqCode>(ct + 1u)));
                }
                barrier();
                d.refs = X.down_refs;
                for (uint32_t ct = 0; ct < 8; ++ct) {
                    if (X.ct_mask_dn & (1u << ct)) Q4_TRY(fq.moe_down(*stream, d, static_cast<FitqCode>(ct + 1u)));
                }
                barrier();
            }
            MoeCombineArgs c{};
            c.y_experts = d.y; c.ids = d.ids; c.shared = sc.m_sho.view(uint64_t(t0) * D * 2);
            c.shared_gate = sc.m_shgate.view(uint64_t(t0) * 2); c.out = d.out;
            c.hc_x = sc.X.view(uint64_t(t0) * W * 2); c.hc_inj = sc.inj.view(uint64_t(t0) * HC * 2);
            c.rows = n; c.top_k = K; c.d_model = D; c.has_shared = true; c.hc_fuse = true; c.hc_count = HC;
            Q4_TRY(k.moe_combine(*stream, c));
            barrier();
        }
        if (f.collect) {
            barrier(StageBarrier::DispatchToBlit);
            stream->copy_buffer(sc.m_ids.view(), sc.rt_dump.view(uint64_t(l) * R * K * 4u), uint64_t(rows) * K * 4u);
            barrier(StageBarrier::BlitToDispatch);
        }
        fq_reset();
        Q4_TRY(prof_split("moe_fq"));
        return Status::Ok();
    }

    // DynamoQ routed MoE (spec §3.2, §3.4): router / shared gate scalar on the IEEE BF16 GEMV (hard floor) -> route
    // -> shared expert (DynamoQ, its gate/up sharing the routed σ_gu rotation of x) -> routed experts:
    //   * rows-exact qw4_dq_moe (plan | gate_up + SwiGLU + fused WHT-128 | down) in blocks of <= 128 / top_k rows
    //     (decode R <= 8, verify, batched decode B <= 16, and any prompt pass the NAX path does not take);
    //   * prompt passes >= kNaxMinRows with every expert INT8/INT4 (G = 128): the FAST grouped NAX prefill
    //     (qw4_dq_moe_prefill_nax; any INT2 expert routes the layer through the STRICT path);
    // then Qwen4 moe_combine (ascending expert id + shared + HcWrite) — identical combine semantics to FP8 / FITQ.
    bool dq_moe_nax_ok(const DqMoeWeights& X, uint32_t rows, uint32_t min_rows = kDqNaxMinRows) const noexcept {
        if (!dq_moe_nax_ready || !nax_ready || no_nax || !dq.opts().nax || !sc.nax_ws.valid()) return false;
        if (rows < min_rows || rows > RX || mc.num_experts > 1024u || mc.top_k > 16u) return false;
        if (!X.uniform_group128) return false;
        if ((X.bits_mask & kDqBucketMaskI2) != 0u) {
            if (X.bits_mask != kDqBucketMaskI2 || X.bits_mask_gu != kDqBucketMaskI2 || X.bits_mask_dn != kDqBucketMaskI2 ||
                !dq.opts().i2_nax || !k.dq_moe_nax_i2_ready()) {
                return false;
            }
        }
        if ((D % 128u) != 0u || (mc.moe_inter % 128u) != 0u || X.gate.empty()) return false;
        return sc.nax_ws.size >= dq_moe_nax_workspace_bytes(rows, mc.top_k, mc.num_experts, D, mc.moe_inter);
    }
    // FAST grouped NAX prefill: σ_gu BF16 x~ (tier 1, shared with the shared expert's NAX gate/up under shared_rot)
    // -> qw4_dq_moe_prefill_nax -> moe_combine_inv (shared expert + HcWrite).
    struct ProfScope {
        Impl* self = nullptr;
        explicit ProfScope(Impl* s, const std::string& key) noexcept : self(s) {
            if (self == nullptr || self->prof_mode != 2) return;
            const uint32_t hit = ++self->prof_key_hits[key];
            if (!self->prof_seen.count(key) && hit == 2u) {
                self->prof_seen.insert(key);
                self->prof_prefix = key;
                self->prof_active = true;
            }
        }
        ~ProfScope() {
            if (self != nullptr) self->prof_active = false;
        }
    };

    Status prof_split(const char* tag) {
        if (prof_mode != 2 || !prof_active) return Status::Ok();
        Q4_TRY(commit_wait());
        auto& acc = prof_stages[prof_prefix + ":" + tag];
        acc.gpu_us += stream->last_gpu_duration_us();
        acc.calls += 1;
        return stream->begin_frame();
    }

    Status prof_finish_frame(const char* tag, const std::string& frame_key,
                             Clock::time_point t_begin, double ple_ms) {
        const auto t_commit = Clock::now();
        const auto tg = Clock::now();
        Q4_TRY(commit_wait());
        const auto t_end = Clock::now();
        record_gpu_time(tg);
        const double gpu_us = stream->last_gpu_duration_us();
        if (prof_mode == 2 && prof_active) {
            auto& acc = prof_stages[prof_prefix + ":" + tag];
            acc.gpu_us += gpu_us;
            acc.calls += 1;
            prof_active = false;
        } else if (prof_mode == 1) {
            auto& fs = prof_frames[frame_key];
            fs.wall_ms += std::chrono::duration<double, std::milli>(t_end - t_begin).count();
            fs.gpu_ms += gpu_us / 1e3;
            fs.encode_ms += std::chrono::duration<double, std::milli>(t_commit - t_begin).count();
            fs.ple_ms += ple_ms;
            fs.count += 1;
        }
        return Status::Ok();
    }

    // P6Q A8 routed-MoE NAX prefill (DqMoeNaxArgs::a8): prompt NAX passes of >= kDqA8MinRows rows (same 64-grid rule as
    // the dense A8 tier) when the native A8 kernels serve this (D, I) shape.
    bool moe_use_a8(const Fwd& f, const DqMoeWeights& X, uint32_t rows) {
        const bool ok_shape = (X.bits_mask & kDqBucketMaskI2) == 0u && f.nax && rows >= kDqA8MinRows && rows <= RX &&
                              !X.gate.empty() && X.gate[0].valid() && X.gate[0].rot == 128u && X.gate[0].w.k == D &&
                              (D % 128u) == 0 && D <= dq_kmax && sc.dq_a8q[0].valid();
        if (!ok_shape) return false;
        if (p6q_a8_moe && k.dq_moe_nax_uses_a8(D, mc.moe_inter)) return true;
        return p6w_a8_moe_gu && k.dq_moe_nax_uses_a8_gu_only(D, mc.moe_inter);
    }

    Status encode_moe_dq_nax(const Fwd& f, const LayerWeights& L) {
        const DqMoeWeights& X = L.moe.dq_experts;
        const uint32_t rows = f.rows, E = mc.num_experts, K = mc.top_k, Iff = mc.moe_inter;
        const bool a8 = moe_use_a8(f, X, rows);
        const bool a8_gu_only = a8 && !p6q_a8_moe && p6w_a8_moe_gu;
        BufferView xt;
        DqA8Act act{};
        if (a8) {
            // P6Q / P6W A8 routed experts: int8 x~ of x_in in σ_gu's basis (cached: the MLP HcRead or the shared expert
            // may have produced it). xt is not read on the A8 route but must be a valid view.
            Q4_TRY(dq_a8_act(sc.x_in.view(), X.gate[0], rows, &act));
            xt = dq_xt_view(0u, 1u, rows, D);
        } else {
            Q4_TRY(dq_rotate(sc.x_in.view(), X.gate[0], rows, 1, &xt));
        }
        DqMoeNaxArgs a{};
        if (a8) {
            a.a8 = true; a.a8_gu_only = a8_gu_only; a.x_q = act.q; a.x_sx = act.s_x; a.xq_stride = D;
        }
        a.refs = X.refs; a.ids = sc.m_ids.view(); a.weights = sc.m_w.view(); a.xt = xt;
        a.sign_bits = X.refs; a.workspace = sc.nax_ws.view();
        a.tokens = rows; a.top_k = K; a.d_model = D; a.d_ff = Iff; a.x_stride = D; a.n_experts = E;
        a.sign_mode = X.sign_mode_dn; a.seed = X.sign_seed_dn;
        a.bucket_mask = X.bits_mask & 7u;
        a.bucket_mask_gu = no_p6e_schedule ? 0u : (X.bits_mask_gu & 7u);
        a.bucket_mask_dn = no_p6e_schedule ? 0u : (X.bits_mask_dn & 7u);
        BufferView y_sorted, inv;
        Q4_TRY(k.dq_moe_nax(*stream, a, &y_sorted, &inv));
        c_dq_moe_nax.fetch_add(1, std::memory_order_relaxed);
        if (a8) {
            if (a8_gu_only) c_p6w_a8_moe_gu.fetch_add(1, std::memory_order_relaxed);
            else            c_p6q_a8_moe.fetch_add(1, std::memory_order_relaxed);
        }
        if (k.dq_moe_nax_uses_p6o_scan(E)) c_p6o_moe_scan.fetch_add(1, std::memory_order_relaxed);
        if (!f.nax) c_p6o_batch_moe_nax.fetch_add(1, std::memory_order_relaxed);  // P6o opt-in decode_batch entry
        barrier();
        Q4_TRY(prof_split("moe_nax_routed"));
        NaxMoeCombineInvArgs ca{};
        ca.y_sorted = y_sorted; ca.inv = inv; ca.ids = sc.m_ids.view();
        ca.shared = sc.m_sho.view(); ca.shared_gate = sc.m_shgate.view(); ca.out = sc.y.view();
        ca.hc_x = sc.X.view(); ca.hc_inj = sc.inj.view();
        ca.tokens = rows; ca.top_k = K; ca.d_model = D; ca.has_shared = true; ca.hc_fuse = true; ca.hc_count = HC;
        Q4_TRY(nax.moe_combine_inv(*stream, ca));
        barrier();
        Q4_TRY(prof_split("moe_nax_comb"));
        return Status::Ok();
    }

    Status encode_moe_dq(const Fwd& f, const LayerWeights& L, uint32_t l, bool keep_xin_rot = false) {
        const MoeWeights& Mw = L.moe;
        const DqMoeWeights& X = Mw.dq_experts;
        const uint32_t rows = f.rows, E = mc.num_experts, K = mc.top_k, Is = mc.shared_inter, Iff = mc.moe_inter;
        // P6j opt-in (DYNAMO_P6J_SH_BATCH_NAX=1): BM=16 NAX shared expert for B >= 8; default OFF after live 35B ABBA
        // (-2.72% at c=8, -0.62% at c=16) lost to P6i p6g_sh_gu fused qw4_dq_sh_gu_nowht + qw4_dq_sh_wht128.
        Fwd fs = f;
        fs.batch_nax = f.batch_nax && p6j_sh_batch_nax && rows >= 8u && Mw.dq_sh_gate.valid() &&
                       Mw.dq_sh_up.valid() && Mw.dq_sh_down.valid();
        if (!keep_xin_rot) fq_reset();
        if (f.nax && rows >= kNaxMinRows && nax_ready && p6m_router_nax_dq && !no_m4_nax_all &&
            a16(sc.x_in.view()) && a16(Mw.router) && a16(sc.m_logits.view()) && (D % 8u) == 0) {
            Q4_TRY(proj(f, sc.x_in.view(), Mw.router, sc.m_logits.view(), rows, E, D));
        } else {
            Q4_TRY(router_gemv(Mw.router, rows));
        }
        Q4_TRY(gemv(sc.x_in.view(), Mw.sh_gate_scalar, sc.m_shgate.view(), rows, 1, D));
        const bool overlap_moe = !no_p6e_schedule && !no_dq_shared_rot && !dq.opts().a8_prefill &&
                                 Mw.dq_sh_gate.valid() && Mw.dq_sh_gate.rot == 128u;
        // P6o opt-in (DYNAMO_P6O_BATCH_MOE_NAX=1): decode_batch frames of B >= 12 slots (f.batch_nax => !strict_rows_exact)
        // run the routed experts on the grouped NAX MoE prefill kernels (tolerance-equal, not rows-exact). The shared
        // expert stays on its STRICT / BM=16 route (m_shg / m_shu / m_sho / m_shgate are sized max(RX, 16) rows) and
        // the combine is moe_combine_inv (shared + HcWrite), exactly as on prompt passes.
        const bool batch_moe_nax = ((p6o_batch_moe_nax && (f.mode == Mode::Batch || f.n_vs != 0)) ||
                                    (p6w_verify_moe_nax && f.mode == Mode::Verify)) &&
                                   f.batch_nax && !f.nax && rows >= p6w_batch_moe_nax_min_r &&
                                   !dq.opts().strict_rows_exact && dq_moe_nax_ok(X, rows, p6w_batch_moe_nax_min_r);
        const bool use_nax_moe = (f.nax && dq_moe_nax_ok(X, rows)) || batch_moe_nax;
        const bool fuse_shdn_wht = !no_p6e_fused_wht && !no_dq_shared_rot && !dq.opts().a8_prefill &&
                                   Mw.dq_sh_down.valid() && Mw.dq_sh_down.rot == 128u && (Is % 128u) == 0 &&
                                   Mw.dq_sh_down.w.k == Is && Mw.dq_sh_down.sign_mode != 1u &&
                                   rows <= RX && Is <= dq_kmax && (use_nax_moe || !f.nax);
        const bool p6g_sh_gu = p6g_dq_ready && !f.nax && !fs.batch_nax && !use_nax_moe &&
                               overlap_moe && fuse_shdn_wht &&
                               Mw.dq_sh_up.valid() && Mw.dq_sh_up.rot == 128u &&
                               Mw.dq_sh_gate.w.k == D && Mw.dq_sh_up.w.k == D &&
                               Mw.dq_sh_gate.w.n == Is && Mw.dq_sh_up.w.n == Is &&
                               Mw.dq_sh_gate.w.bits == Mw.dq_sh_up.w.bits &&
                               (Mw.dq_sh_gate.w.bits == 8u || Mw.dq_sh_gate.w.bits == 4u) &&
                               Mw.dq_sh_gate.w.group_size >= (128u / Mw.dq_sh_gate.w.bits) &&
                               Mw.dq_sh_gate.act_group_id == Mw.dq_sh_up.act_group_id &&
                               Mw.dq_sh_gate.sign_mode == Mw.dq_sh_up.sign_mode &&
                               Mw.dq_sh_gate.sign_seed == Mw.dq_sh_up.sign_seed &&
                               Mw.dq_sh_gate.w.group_size == Mw.dq_sh_up.w.group_size &&
                               (Mw.dq_sh_gate.w.scale_bf16 == Mw.dq_sh_up.w.scale_bf16 || !no_p6m_sh_gu_mixed_scale) &&
                               (D % 128u) == 0 && (D % Mw.dq_sh_gate.w.group_size) == 0 && (Is % 128u) == 0;
        const uint32_t mgu = no_p6e_schedule ? X.bits_mask : X.bits_mask_gu;
        const bool gu_uniform = (mgu == kDqBucketMaskI8 || mgu == kDqBucketMaskI4 || mgu == kDqBucketMaskI2);
        const uint32_t mdn = no_p6e_schedule ? X.bits_mask : X.bits_mask_dn;
        const bool dn_uniform = (mdn == kDqBucketMaskI8 || mdn == kDqBucketMaskI4);
        const uint32_t dn_bits = (mdn == kDqBucketMaskI8) ? 8u : 4u;
        const uint32_t blk = std::max<uint32_t>(1u, std::min<uint32_t>(kMaxDecodeBatch, kDqMoeMaxPairs / K));
        const bool fused_dn = !no_p6e_moe_fused_dn && dn_uniform && K <= 16u;
        const bool p6g_routed_gu = p6g_dq_ready && !f.nax && !use_nax_moe && fused_dn && gu_uniform &&
                                   (D % 128u) == 0 && (Iff % 128u) == 0 && Iff > 0 && X.sign_mode_dn != 1u &&
                                   rows <= blk && sc.m_h.size >= uint64_t(rows) * K * Iff * 2u;
        bool sh_wht_pending = false;

        if (p6g_sh_gu) {
            BufferView xt_rot;
            Q4_TRY(dq_rotate(sc.x_in.view(), Mw.dq_sh_gate, rows, 0u, &xt_rot));  // ends with barrier()
            MoeRouteArgs ra{sc.m_logits.view(), sc.m_ids.view(), sc.m_w.view(), sc.m_probs.view(), rows, E, K, E};
            Q4_TRY(k.moe_route(*stream, ra));
            const uint32_t sh_bits = Mw.dq_sh_gate.w.bits;
            const uint32_t sh_th = (rows == 1u) ? 32u : 64u;
            const uint32_t cpr = (D * sh_bits / 8u) / 16u;
            const uint32_t lg = dq_gemv_lanes_per_row(cpr);
            const uint32_t rows_tg = (sh_th / 32u) * (32u / lg);
            Qw4DqMoeParams sp{};
            sp.rows = rows; sp.d_model = D; sp.d_ff = Is; sp.x_stride = D;
            // Qw4DqMoeParams.{n_experts, flags} carry {group_size, scale_bf16} so qw4_dq_moe.h ABI stays frozen.
            sp.n_experts = Mw.dq_sh_gate.w.group_size;
            sp.flags = (Mw.dq_sh_gate.w.scale_bf16 ? 1u : 0u) | 2u | (Mw.dq_sh_up.w.scale_bf16 ? 4u : 0u);
            const BufferView shb[6] = {Mw.dq_sh_gate.w.q, Mw.dq_sh_gate.w.scales, Mw.dq_sh_up.w.q,
                                       Mw.dq_sh_up.w.scales, xt_rot, sc.m_shh.view()};
            stream->dispatch_threadgroups(p_dq_sh_gu[sh_bits == 8u ? 0u : 1u], (Is + rows_tg - 1u) / rows_tg, rows,
                                          1u, sh_th, 1u, 1u, shb, 6u, &sp, sizeof sp);
            barrier();
            // Same-group check lets us launch sh_wht128 immediately alongside routed gate_up (zero extra barrier).
            const bool same_rot = !X.gate.empty() && X.gate[0].valid() &&
                                  X.gate[0].act_group_id == Mw.dq_sh_gate.act_group_id &&
                                  X.gate[0].sign_mode == Mw.dq_sh_gate.sign_mode &&
                                  X.gate[0].sign_seed == Mw.dq_sh_gate.sign_seed &&
                                  X.gate[0].rot == Mw.dq_sh_gate.rot && X.gate[0].w.k == D;
            Qw4DqMoeParams wp{};
            wp.rows = rows; wp.d_model = D; wp.d_ff = Is; wp.x_stride = D;
            wp.sign_mode = Mw.dq_sh_down.sign_mode;
            wp.seed_lo = uint32_t(Mw.dq_sh_down.sign_seed);
            wp.seed_hi = uint32_t(Mw.dq_sh_down.sign_seed >> 32);
            const BufferView swb[3] = {sc.m_shh.view(), sc.m_shh.view(), dq_xt_view(1u, 0u, rows, Is)};
            stream->dispatch_threadgroups(p_dq_sh_wht128, Is / 128u, rows, 1u, 32u, 1u, 1u, swb, 3u, &wp, sizeof wp);
            dq_seed_rot_cache(1u, sc.m_shh.view(), Mw.dq_sh_down, rows, 0u);
            sh_wht_pending = true;
            if (!same_rot || !p6g_routed_gu) {
                barrier();
                sh_wht_pending = false;
            }
        } else {
            // When keep_xin_rot is true (e.g. P6J_HC_MIX_WHT pre-seeded slot 0), dq_rotate would hit cache without
            // emitting a barrier between gemv(router -> m_logits) and moe_route; fall through so router/sh_gate_scalar
            // overlap directly with sh_gate + sh_up before the single barrier() at line 2146.
            if (overlap_moe && !keep_xin_rot) {
                // Overlap router + sh_gate_scalar with x_in's WHT-128 rotation, then run moe_route in parallel with
                // sh_gate + sh_up (same x_in rotation slot).
                BufferView xt_rot;
                const uint32_t tier = dq_use_nax(!f.nax, fs.batch_nax, Mw.dq_sh_gate, rows) ? 1u : 0u;
                Q4_TRY(dq_rotate(sc.x_in.view(), Mw.dq_sh_gate, rows, tier, &xt_rot));
                MoeRouteArgs ra{sc.m_logits.view(), sc.m_ids.view(), sc.m_w.view(), sc.m_probs.view(), rows, E, K, E};
                Q4_TRY(k.moe_route(*stream, ra));
                Q4_TRY(lin(fs, sc.x_in.view(), Mw.fq_sh_gate, Mw.dq_sh_gate, Mw.sh_gate, sc.m_shg.view(), rows, Is, D));
                Q4_TRY(lin(fs, sc.x_in.view(), Mw.fq_sh_up, Mw.dq_sh_up, Mw.sh_up, sc.m_shu.view(), rows, Is, D));
                barrier();
            } else {
                Q4_TRY(lin(fs, sc.x_in.view(), Mw.fq_sh_gate, Mw.dq_sh_gate, Mw.sh_gate, sc.m_shg.view(), rows, Is, D));
                Q4_TRY(lin(fs, sc.x_in.view(), Mw.fq_sh_up, Mw.dq_sh_up, Mw.sh_up, sc.m_shu.view(), rows, Is, D));
                barrier();
                MoeRouteArgs ra{sc.m_logits.view(), sc.m_ids.view(), sc.m_w.view(), sc.m_probs.view(), rows, E, K, E};
                Q4_TRY(k.moe_route(*stream, ra));
            }
            const bool shdn_nax = dq_use_nax(!f.nax, fs.batch_nax, Mw.dq_sh_down, rows);
            if (fuse_shdn_wht && !shdn_nax) {
                const uint32_t tier = 0u;
                SwigluWhtArgs sw{};
                sw.g = sc.m_shg.view(); sw.u = sc.m_shu.view();
                sw.out = dq_xt_view(1u, tier, rows, Is);
                sw.rows = rows; sw.n = Is; sw.sign_mode = Mw.dq_sh_down.sign_mode; sw.seed = Mw.dq_sh_down.sign_seed;
                sw.out_bf16 = (tier == 1u);
                Q4_TRY(k.swiglu_wht128(*stream, sw));
                dq_seed_rot_cache(1u, sc.m_shh.view(), Mw.dq_sh_down, rows, tier);
            } else {
                SwigluArgs sw{sc.m_shg.view(), sc.m_shu.view(), sc.m_shh.view(), rows, Is, 0, 0, 0};
                Q4_TRY(k.swiglu(*stream, sw));
            }
            barrier();
            Q4_TRY(prof_split("moe_rt_sh_gu"));
        }
        const bool overlap_shdn = !no_p6e_schedule && !no_dq_shared_rot && !dq.opts().a8_prefill &&
                                  Mw.dq_sh_down.valid() && (rows <= kMaxDecodeBatch || use_nax_moe);
        if (use_nax_moe) {
            if (overlap_shdn) {
                if (!moe_use_a8(f, X, rows)) {
                    BufferView xt_in;
                    Q4_TRY(dq_rotate(sc.x_in.view(), X.gate[0], rows, 1, &xt_in));  // keep slot 0 warm for moe_nax
                }
                Q4_TRY(lin(fs, sc.m_shh.view(), Mw.fq_sh_down, Mw.dq_sh_down, Mw.sh_down, sc.m_sho.view(), rows, D, Is));
                Q4_TRY(encode_moe_dq_nax(f, L));
            } else {
                Q4_TRY(lin(fs, sc.m_shh.view(), Mw.fq_sh_down, Mw.dq_sh_down, Mw.sh_down, sc.m_sho.view(), rows, D, Is));
                barrier();
                Q4_TRY(encode_moe_dq_nax(f, L));
            }
        } else {
            const bool shdn_nax_dc = dq_use_nax(!f.nax, fs.batch_nax, Mw.dq_sh_down, rows);
            BufferView xt;
            Q4_TRY(dq_rotate(sc.x_in.view(), X.gate[0], rows, 0, &xt));  // σ_gu (act group moe_in), FP32
            const bool fuse_shdn_mixed_i4_sh8 = p6g_dq_ready && !shdn_nax_dc && fused_dn && fuse_shdn_wht && dn_bits == 4u &&
                                                Mw.dq_sh_down.valid() && Mw.dq_sh_down.w.bits == 8u &&
                                                Iff >= 256u && Is >= 128u;
            const bool fuse_shdn_in_dc = (!shdn_nax_dc && fused_dn && fuse_shdn_wht && Mw.dq_sh_down.valid() &&
                                          Mw.dq_sh_down.w.bits == dn_bits &&
                                          (dn_bits == 8u ? (Iff >= 128u && Is >= 128u) : (Iff >= 256u && Is >= 256u))) ||
                                         fuse_shdn_mixed_i4_sh8;
            if (!fuse_shdn_in_dc) {
                if (sh_wht_pending) {
                    barrier();
                    sh_wht_pending = false;
                }
                Q4_TRY(lin(fs, sc.m_shh.view(), Mw.fq_sh_down, Mw.dq_sh_down, Mw.sh_down, sc.m_sho.view(), rows, D, Is));
                if (!overlap_shdn) barrier();
            }
            for (uint32_t t0 = 0; t0 < rows; t0 += blk) {
                const uint32_t n = std::min<uint32_t>(blk, rows - t0);
                DqMoeArgs a{};
                a.refs = X.refs;
                a.ids = sc.m_ids.view(uint64_t(t0) * K * 4u, uint64_t(n) * K * 4u);
                a.weights = sc.m_w.view(uint64_t(t0) * K * 2u, uint64_t(n) * K * 2u);
                a.xt = xt.slice(uint64_t(t0) * D * 4u, uint64_t(n) * D * 4u);
                a.plan = sc.dq_moe_plan.view();
                a.ht = sc.dq_moe_ht.view();
                a.ye = sc.m_ye.view(0, uint64_t(n) * K * D * 2u);
                a.sign_bits = sc.dq_moe_plan.view();  // unused (sign_mode 0 | 2)
                a.rows = n; a.top_k = K; a.d_model = D; a.d_ff = Iff; a.x_stride = D; a.n_experts = E;
                a.sign_mode = X.sign_mode_dn; a.seed = X.sign_seed_dn; a.bucket_mask = X.bits_mask;
                a.bucket_mask_gu = no_p6e_schedule ? 0u : X.bits_mask_gu;
                a.bucket_mask_dn = no_p6e_schedule ? 0u : X.bits_mask_dn;
                if (fused_dn) {
                    if (p6g_routed_gu) {
                        const uint32_t gu_idx = (mgu == kDqBucketMaskI8) ? 0u : (mgu == kDqBucketMaskI4 ? 1u : 2u);
                        const uint32_t gu_bits = (mgu == kDqBucketMaskI8) ? 8u : (mgu == kDqBucketMaskI4 ? 4u : 2u);
                        const uint32_t cpr = (D * gu_bits / 8u) / 16u;
                        const uint32_t lg = dq_gemv_lanes_per_row(cpr);
                        const uint32_t rows_tg = 2u * (32u / lg);  // 64 threads = 2 simdgroups
                        Qw4DqMoeParams p{};
                        p.rows = n; p.top_k = K; p.d_model = D; p.d_ff = Iff; p.x_stride = D; p.n_pairs = n * K;
                        p.sign_mode = X.sign_mode_dn; p.seed_lo = uint32_t(X.sign_seed_dn);
                        p.seed_hi = uint32_t(X.sign_seed_dn >> 32); p.n_experts = E;
                        // P6o: INT8 R = 1 => ONE qw4_dq_moe_gu_wht128_p6o_i8 dispatch (== gu_nowht_q1_i8 | barrier |
                        // moe_wht128, 0-bit h~; same params, same skips on a uniform-INT8 gate_up layer, σ_dn sign_mode
                        // 0 | 2 as p6g_routed_gu requires). i4 and R >= 2 measured losers: never fused.
                        const MetalPipeline* gw = (mgu == kDqBucketMaskI8 && n == 1u && (Iff % 128u) == 0 &&
                                                   X.sign_mode_dn != 1u && n * K <= QW4_DQ_MOE_MAX_PAIRS)
                                                      ? k.dq_moe_gu_wht_p6o_i8()
                                                      : nullptr;
                        if (gw != nullptr) {
                            const BufferView bf[5] = {X.refs, a.xt, a.ids, X.refs, a.ht};
                            stream->dispatch_threadgroups(*gw, Iff / 128u, n * K, 1u, k.dq_moe_gu_wht_p6o_threads(), 1u,
                                                          1u, bf, 5u, &p, sizeof p);
                            c_p6o_gu_wht.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            // P6p: INT4 R >= 2 => qw4_dq_moe_gu_p6p_i4 (software-pipelined chunk loads, compile-time
                            // FP16 / BF16 scale decode; same ABI / grid / h bits as gu_nowht_q1_i4). R = 1 stays on q1
                            // (Wave 1 ABBA). Rollback DYNAMO_NO_P6P_MOE_GU / _STR.
                            const bool gu_p6p = mgu == kDqBucketMaskI4 && n >= 2u && p6p_gu_on();
                            const BufferView b1[4] = {X.refs, a.xt, a.ids, sc.m_h.view()};
                            stream->dispatch_threadgroups(gu_p6p ? p_dq_gu_p6p_i4 : p_dq_gu_q1[gu_idx],
                                                          (Iff + rows_tg - 1u) / rows_tg, n * K, 1u, 64u, 1u, 1u, b1,
                                                          4u, &p, sizeof p);
                            if (gu_p6p) c_p6p_moe_gu.fetch_add(1, std::memory_order_relaxed);
                            barrier();
                            const BufferView b2[4] = {sc.m_h.view(), a.ids, X.refs, a.ht};
                            stream->dispatch_threadgroups(p_dq_wht128, Iff / 128u, n * K, 1u, 32u, 1u, 1u, b2, 4u, &p,
                                                          sizeof p);
                        }
                        sh_wht_pending = false;
                        c_dq_moe_strict.fetch_add(1, std::memory_order_relaxed);
                        barrier();
                    } else {
                        if ((n * K > QW4_DQ_MOE_DIRECT_MAX_PAIRS && !k.opts().p6c_dq_moe_direct128) ||
                            (n * K > QW4_DQ_MOE_MAX_PAIRS)) {
                            Q4_TRY(k.dq_moe_plan(*stream, a));
                            barrier();
                        }
                        Q4_TRY(k.dq_moe_gate_up(*stream, a));
                        c_dq_moe_strict.fetch_add(1, std::memory_order_relaxed);
                        barrier();
                    }
                    Q4_TRY(prof_split("moe_str_gu"));
                    DqMoeDownCombineArgs dc{};
                    dc.refs = X.refs; dc.ht = a.ht; dc.ids = a.ids; dc.weights = a.weights;
                    dc.shared_gate = sc.m_shgate.view(uint64_t(t0) * 2u);
                    dc.out = sc.y.view(uint64_t(t0) * D * 2u, uint64_t(n) * D * 2u);
                    dc.hc_x = sc.X.view(uint64_t(t0) * W * 2u);
                    dc.hc_inj = sc.inj.view(uint64_t(t0) * HC * 2u);
                    dc.bits = dn_bits; dc.rows = n; dc.top_k = K; dc.d_model = D; dc.d_ff = Iff; dc.n_experts = E;
                    dc.hc_fuse = true; dc.hc_count = HC;
                    // P6p: every fused-shared-down R = 1..8 block on qw4_dq_moe_dc_p6p_{i8,i4,i4_sh8} (BR = 1, 2
                    // simdgroups, lane-parallel stable rank sort; same 12-slot ABI / params as down_combine_p6m, 0-bit).
                    // The gate re-checks what Qwen4Kernels::dq_moe_down_combine would (routed LG == shared LG, shared
                    // group 64 | 128, top_k <= 16). Rollback DYNAMO_NO_P6P_MOE_DC / _STR.
                    const uint32_t dc_p6p_idx = fuse_shdn_mixed_i4_sh8 ? 2u : (dn_bits == 8u ? 0u : 1u);
                    // P6T: rows 9..16 (tree16 verify / R16 frames, decode_batch B = 9..16 blocks) take dc_p6p too: one
                    // threadgroup row per token row, so each row stays 0-bit == its R = 1 dc_p6p result (rollback
                    // DYNAMO_NO_P6T_VERIFY_R16=1 -> R <= 8 cap, rows 9..16 on the legacy down_combine).
                    const uint32_t dc_p6p_max_rows = no_p6t_verify_r16 ? QW4_MAX_ROWS : kMaxTreeRows;
                    const bool dc_p6p =
                        fuse_shdn_in_dc && p6p_dc_on() && n >= 1u && n <= dc_p6p_max_rows && K <= 16u &&
                        p_dq_dc_p6p[dc_p6p_idx].valid() &&
                        (Mw.dq_sh_down.w.group_size == 64u || Mw.dq_sh_down.w.group_size == 128u) &&
                        dq_gemv_lanes_per_row((Iff * dn_bits / 8u) / 16u) ==
                            dq_gemv_lanes_per_row((Is * Mw.dq_sh_down.w.bits / 8u) / 16u);
                    if (dc_p6p) {
                        Qw4DqMoeDownCombineParams dp{};
                        dp.rows = n; dp.top_k = K; dp.d_model = D; dp.d_ff = Iff; dp.n_experts = E;
                        dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
                        dp.hc_count = HC; dp.hc_row_stride = W; dp.inj_stride = HC;
                        dp.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_HC_FUSE |
                                   (Mw.dq_sh_down.w.scale_bf16 ? QW4_DQ_DC_SH_BF16 : 0u);  // hf_bitwise: never set
                        dp.sh_d_ff = Is; dp.sh_group = Mw.dq_sh_down.w.group_size;
                        const BufferView sh_ht =
                            dq_xt_view(1u, 0u, rows, Is).slice(uint64_t(t0) * Is * 4u, uint64_t(n) * Is * 4u);
                        const BufferView dcb[11] = {
                            X.refs, a.ht, a.ids, a.weights, Mw.dq_sh_down.w.q, Mw.dq_sh_down.w.scales, sh_ht,
                            dc.shared_gate, dc.out, dc.hc_x, dc.hc_inj};
                        const uint32_t rows_tg = 2u * (32u / dq_gemv_lanes_per_row((Iff * dn_bits / 8u) / 16u));
                        stream->dispatch_threadgroups(p_dq_dc_p6p[dc_p6p_idx], (D + rows_tg - 1u) / rows_tg, n, 1u, 64u,
                                                      1u, 1u, dcb, 11u, &dp, sizeof dp);
                        c_p6p_moe_dc.fetch_add(1, std::memory_order_relaxed);
                    } else if (fuse_shdn_mixed_i4_sh8) {
                        Qw4DqMoeDownCombineParams dp{};
                        dp.rows = n; dp.top_k = K; dp.d_model = D; dp.d_ff = Iff; dp.n_experts = E;
                        dp.out_stride = D; dp.shared_stride = D; dp.gate_stride = 1u;
                        dp.hc_count = HC; dp.hc_row_stride = W; dp.inj_stride = HC;
                        dp.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_HC_FUSE |
                                   (Mw.dq_sh_down.w.scale_bf16 ? QW4_DQ_DC_SH_BF16 : 0u);
                        dp.sh_d_ff = Is; dp.sh_group = Mw.dq_sh_down.w.group_size;
                        const BufferView sh_ht =
                            dq_xt_view(1u, 0u, rows, Is).slice(uint64_t(t0) * Is * 4u, uint64_t(n) * Is * 4u);
                        const BufferView dcb[11] = {
                            X.refs, a.ht, a.ids, a.weights, Mw.dq_sh_down.w.q, Mw.dq_sh_down.w.scales, sh_ht,
                            dc.shared_gate, dc.out, dc.hc_x, dc.hc_inj};
                        const uint32_t lg = dq_gemv_lanes_per_row((Iff * dn_bits / 8u) / 16u);
                        const bool use_p6m_dc = (n >= 2u) && !no_p6m_moe_verify_opt && k.opts().p6m_moe_verify_opt;
                        const uint32_t sg = (use_p6m_dc || n == 1u) ? 2u : 4u;
                        const uint32_t nr = (use_p6m_dc || n == 1u) ? 1u : 2u;
                        const uint32_t rows_tg = sg * (32u / lg) * nr;
                        const MetalPipeline& pdc =
                            use_p6m_dc ? p_dq_dc_p6m_sh8 : ((n == 1u) ? p_dq_dc_r1_sh8 : p_dq_dc_i4_sh8);
                        stream->dispatch_threadgroups(pdc, (D + rows_tg - 1u) / rows_tg, n, 1u, sg * 32u, 1u, 1u,
                                                      dcb, 11u, &dp, sizeof dp);
                    } else if (fuse_shdn_in_dc) {
                        dc.has_shared_dq = true;
                        dc.sh_q = Mw.dq_sh_down.w.q;
                        dc.sh_s = Mw.dq_sh_down.w.scales;
                        dc.sh_ht = dq_xt_view(1u, 0u, rows, Is).slice(uint64_t(t0) * Is * 4u, uint64_t(n) * Is * 4u);
                        dc.sh_d_ff = Is;
                        dc.sh_group = Mw.dq_sh_down.w.group_size;
                        dc.sh_bf16 = Mw.dq_sh_down.w.scale_bf16;
                        Q4_TRY(k.dq_moe_down_combine(*stream, dc));
                    } else {
                        dc.has_shared_buf = true;
                        dc.shared = sc.m_sho.view(uint64_t(t0) * D * 2u);
                        Q4_TRY(k.dq_moe_down_combine(*stream, dc));
                    }
                    barrier();
                    Q4_TRY(prof_split("moe_str_dc"));
                } else {
                    Q4_TRY(k.dq_moe(*stream, a));
                    c_dq_moe_strict.fetch_add(1, std::memory_order_relaxed);
                    barrier();
                    MoeCombineArgs c{};
                    c.y_experts = a.ye; c.ids = a.ids; c.shared = sc.m_sho.view(uint64_t(t0) * D * 2u);
                    c.shared_gate = sc.m_shgate.view(uint64_t(t0) * 2u); c.out = sc.y.view(uint64_t(t0) * D * 2u, uint64_t(n) * D * 2u);
                    c.hc_x = sc.X.view(uint64_t(t0) * W * 2u); c.hc_inj = sc.inj.view(uint64_t(t0) * HC * 2u);
                    c.rows = n; c.top_k = K; c.d_model = D; c.has_shared = true; c.hc_fuse = true; c.hc_count = HC;
                    Q4_TRY(k.moe_combine(*stream, c));
                    barrier();
                }
            }
        }
        if (f.collect) {
            barrier(StageBarrier::DispatchToBlit);
            stream->copy_buffer(sc.m_ids.view(), sc.rt_dump.view(uint64_t(l) * R * K * 4u), uint64_t(rows) * K * 4u);
            barrier(StageBarrier::BlitToDispatch);
        }
        fq_reset();
        return Status::Ok();
    }

    BufferView tape_view(const Qwen4SlotState& st, uint32_t sub) const {
        const uint64_t trb = gdn_tape_row_bytes(mc.lin_k_heads, mc.lin_v_heads);
        return st.gdn_tape.view(uint64_t(sub) * gdn_tape_rows() * trb, uint64_t(gdn_tape_rows()) * trb);
    }

    BufferView tail_view(const Qwen4SlotState& st, uint32_t f) const {
        const uint64_t tb = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
        return st.qsa_tail.view(uint64_t(f) * tb, tb);
    }

    Status encode_ple(const Fwd& f, const BufferView& E) {
        const PleWeights& P = w->ple;
        const uint32_t Pd = mc.ple.embed_dim, rows = f.rows;
        if (no_m4_nax_all) {
            Q4_TRY(gemv(E, P.key, sc.ple_kp.view(), rows, W, Pd));
            Q4_TRY(gemv(E, P.value, sc.ple_v.view(), rows, D, Pd));
        } else {
            // M4: NAX dense GEMM on >= 16-row prompt passes (proj() falls back to the same GEMV otherwise).
            Q4_TRY(proj(f, E, P.key, sc.ple_kp.view(), rows, W, Pd));
            Q4_TRY(proj(f, E, P.value, sc.ple_v.view(), rows, D, Pd));
        }
        RmsNormArgs nq{};
        nq.x = sc.X.view(); nq.w = P.norm_query; nq.y = sc.ple_qn.view(); nq.rows = rows; nq.n_seg = HC;
        nq.seg_len = D; nq.w_len = W;
        Q4_TRY(k.rmsnorm(*stream, nq));
        barrier();
        RmsNormArgs nk = nq;
        nk.x = sc.ple_kp.view(); nk.w = P.norm_key; nk.y = sc.ple_kn.view();
        Q4_TRY(k.rmsnorm(*stream, nk));
        barrier();
        PleGateArgs ga{sc.ple_kn.view(), sc.ple_qn.view(), sc.ple_v.view(), sc.ple_g.view(), rows, HC, D, 0, 0, 0, 0};
        Q4_TRY(k.ple_gate(*stream, ga));
        barrier();
        RmsNormArgs nc = nq;
        nc.x = sc.ple_g.view(); nc.w = P.norm_conv; nc.y = sc.ple_gn.view();
        Q4_TRY(k.rmsnorm(*stream, nc));
        barrier();
        if (f.snap != nullptr) {
            // R2 checkpoint: the PLE conv ring after row snap_pos - 1 (the 9 rows before snap_pos; >= 64 rows precede it).
            const uint32_t m = f.snap_pos - f.pos0;
            RingCommitArgs rc{};
            rc.old_state = f.st->ple_ring[f.st->ple_cur].view();
            rc.rows = sc.ple_gn.view(uint64_t(m - QW4_PLE_CONV_LAGS) * W * 2u);
            rc.new_state = f.snap->ple_ring.view(); rc.lags = QW4_PLE_CONV_LAGS; rc.channels = W;
            rc.accepted = QW4_PLE_CONV_LAGS; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0;
            Q4_TRY(k.ring_commit(*stream, rc));
        }
        if (f.mode == Mode::Batch && !no_m4_batch_conv) {
            // M4: one launch over the per-slot descriptors written by decode_batch (bit-identical per slot).
            PleConvBatchArgs ba{};
            ba.w = P.conv; ba.slots = sc.ple_conv_slots.view(); ba.batch = rows; ba.rows = 1; ba.channels = W;
            Q4_TRY(k.ple_conv_batch(*stream, ba));
        } else if (f.mode == Mode::Batch) {
            // Per-slot conv rings; each call touches only its own row and ring (no barrier between slots).
            for (uint32_t b = 0; b < rows; ++b) {
                Qwen4SlotState& st = *f.bs[b].st;
                const uint64_t ro = uint64_t(b) * W * 2u;
                PleConvArgs ca{};
                ca.gn = sc.ple_gn.view(ro); ca.ring_in = st.ple_ring[st.ple_cur].view(); ca.w = P.conv;
                ca.g = sc.ple_g.view(ro); ca.x = sc.X.view(ro); ca.ring_out = st.ple_ring[st.ple_cur ^ 1u].view();
                ca.rows = 1; ca.channels = W;
                Q4_TRY(k.ple_conv(*stream, ca));
            }
        } else if (f.n_vs != 0) {
            for (uint32_t b = 0; b < f.n_vs; ++b) {
                const VSlot& s = f.vs[b];
                const uint64_t ro = uint64_t(s.r0) * W * 2u;
                PleConvArgs ca{};
                ca.gn = sc.ple_gn.view(ro); ca.ring_in = s.st->ple_ring[s.st->ple_cur].view(); ca.w = P.conv;
                ca.g = sc.ple_g.view(ro); ca.x = sc.X.view(ro); ca.ring_out = s.st->ple_ring[s.st->ple_cur ^ 1u].view();
                ca.rows = s.rows; ca.channels = W;
                Q4_TRY(k.ple_conv(*stream, ca));
            }
        } else if (f.tree != nullptr && (f.tree->is_tree != 0 || f.rows > QW4_MAX_ROWS)) {
            std::array<int8_t, kMaxTreeRows> par{};
            std::memcpy(par.data(), f.tree->parent, kMaxTreeRows);
            Qwen4Kernels::PleConvTreeArgs ca{};
            ca.gn = sc.ple_gn.view(); ca.ring_in = f.st->ple_ring[f.st->ple_cur].view(); ca.w = P.conv;
            ca.g = sc.ple_g.view(); ca.x = sc.X.view(); ca.rows = rows; ca.channels = W; ca.parent = par;
            Q4_TRY(k.ple_conv_tree(*stream, ca));
        } else {
            PleConvArgs ca{};
            ca.gn = sc.ple_gn.view(); ca.ring_in = f.st->ple_ring[f.st->ple_cur].view(); ca.w = P.conv;
            ca.g = sc.ple_g.view(); ca.x = sc.X.view(); ca.ring_out = f.st->ple_ring[f.st->ple_cur ^ 1u].view();
            ca.rows = rows; ca.channels = W;
            Q4_TRY(k.ple_conv(*stream, ca));
        }
        barrier();
        return Status::Ok();
    }

    Status encode_gdn(const Fwd& f, const LayerWeights& L, bool keep_xin_rot = false) {
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim(), rows = f.rows;
        const GdnWeights& G = L.gdn;
        if (!keep_xin_rot) fq_reset();
        // P6W pair-aware GDN qkv [8192] + z [4096] (dq_kernels.hpp:310): avoid the R=6/7 mixed A4+G double pre-pass
        // on 30 GDN layers. R=7 uses A4+A4 (z A4 beat GEMV 1.06x in #19616); R=6 defaults to G+G (or A4+A4 via env).
        int qkv_force = 0, z_force = 0;
        if (f.mode != Mode::Prompt && f.batch_nax && !no_p6w_gdn_pair && G.dq_qkv.valid() && G.dq_z.valid() &&
            G.dq_qkv.w.bits == 8u && G.dq_z.w.bits == 8u) {
            if (rows == 7u) {
                if (p6w_gdn_r7_mode == 1u) {
                    qkv_force = -1;
                    z_force = -1;
                } else if (p6w_gdn_r7_mode == 2u) {
                    z_force = +1;
                }
            } else if (rows == 6u) {
                if (p6w_gdn_r6_mode == 1u) {
                    qkv_force = -1;
                    z_force = -1;
                } else if (p6w_gdn_r6_mode == 2u) {
                    qkv_force = +1;
                    z_force = +1;
                }
            }
        }
        if (!no_p6e_schedule && G.dq_qkv.valid()) {
            Q4_TRY(lin(f, sc.x_in.view(), G.fq_b, G.b, sc.gb.view(), rows, Hv, D));
            Q4_TRY(lin(f, sc.x_in.view(), G.fq_a, G.a, sc.ga.view(), rows, Hv, D));
            if (qkv_force != 0 || z_force != 0) {
                Q4_TRY(dq_linear(!f.nax, sc.x_in.view(), G.dq_qkv, sc.mixed.view(), rows, false, false, f.batch_nax, qkv_force));
                Q4_TRY(dq_linear(!f.nax, sc.x_in.view(), G.dq_z, sc.z.view(), rows, false, false, f.batch_nax, z_force));
            } else {
                Q4_TRY(lin(f, sc.x_in.view(), G.fq_qkv, G.dq_qkv, G.qkv, sc.mixed.view(), rows, C, D));
                Q4_TRY(lin(f, sc.x_in.view(), G.fq_z, G.dq_z, G.z, sc.z.view(), rows, Hv * 128u, D));
            }
        } else {
            Q4_TRY(lin(f, sc.x_in.view(), G.fq_qkv, G.dq_qkv, G.qkv, sc.mixed.view(), rows, C, D));
            Q4_TRY(lin(f, sc.x_in.view(), G.fq_z, G.dq_z, G.z, sc.z.view(), rows, Hv * 128u, D));
            Q4_TRY(lin(f, sc.x_in.view(), G.fq_b, G.b, sc.gb.view(), rows, Hv, D));
            Q4_TRY(lin(f, sc.x_in.view(), G.fq_a, G.a, sc.ga.view(), rows, Hv, D));
        }
        barrier();
        Q4_TRY(prof_split("gdn_proj"));
        if (f.draft_lossy) {
            // P6T SoloSpec draft rows: gdn_qkv / gdn_z LoRA deltas before the conv / gated norm read them.
            Q4_TRY(draft_lora_add(f, L, SoloSpecTarget::GdnQkv, sc.x_in.view(), D, sc.mixed.view(), C, 0u));
            Q4_TRY(draft_lora_add(f, L, SoloSpecTarget::GdnZ, sc.x_in.view(), D, sc.z.view(), Hv * 128u, 1u));
            barrier();
        }
        fq_reset();
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        const bool fuse_gdn_gates =
            !no_p6h_decode_fuse && k.opts().p6h_decode_fuse &&
            (f.mode == Mode::Batch ||
             (f.mode != Mode::Prompt && !(f.mode == Mode::Verify && (rows > QW4_MAX_ROWS || (f.tree != nullptr && f.tree->is_tree != 0)))));
        const bool fuse_conv_rec =
            !no_p6i_gdn_conv_fuse && fuse_gdn_gates && rows <= QW4_MAX_ROWS &&
            (f.mode != Mode::Batch || !no_m4_batch_conv);
        // P6p: NAX prompt passes fuse conv4 + SiLU + conv_state_out + l2norm + split-precision planes into ONE dispatch
        // (gdn_prefill_conv_norm, concurrent with gdn_gates), then gdn_chunk(skip_norm) — 0-bit == gdn_conv + gdn_chunk.
        // sc.conv_out is never written (nothing reads it on a prompt pass); conv_state_out is. Rollback
        // DYNAMO_NO_P6P_GDN_PREFILL=1.
        const bool p6p_gdn = f.mode == Mode::Prompt && f.nax && p6p_gdn_on() &&
                             C == 2u * Hk * QW4_GDN_DK + Hv * QW4_GDN_DV;
        if (f.n_vs != 0) {
            for (uint32_t b = 0; b < f.n_vs; ++b) {
                const VSlot& s = f.vs[b];
                Qwen4SlotState& st = *s.st;
                GdnConvRecurrentGatesArgs ra{};
                ra.mixed = sc.mixed.view(uint64_t(s.r0) * C * 2u);
                ra.conv_state_in = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs);
                ra.conv_w = G.conv;
                ra.conv_state_out = st.gdn_conv[st.conv_cur ^ 1u].view(L.sub * cs, cs);
                ra.a = sc.ga.view(uint64_t(s.r0) * Hv * 2u); ra.b = sc.gb.view(uint64_t(s.r0) * Hv * 2u);
                ra.a_log = G.a_log; ra.dt_bias = G.dt_bias;
                ra.state_in = st.gdn_state[st.gdn_cur].view(L.sub * ss, ss);
                ra.state_out = st.gdn_state[st.gdn_cur ^ 1u].view(L.sub * ss, ss);
                ra.out = sc.gout.view(uint64_t(s.r0) * Hv * 128u * 2u);
                ra.rows = s.rows; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
                ra.a_stride = Hv; ra.b_stride = Hv;
                ra.write_tape = s.rows > 1; ra.tape = tape_view(st, L.sub); ra.tape_row_bytes = trb;
                ra.tape_mixed_off = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.gdn_conv_recurrent_gates(*stream, ra));
            }
        } else if (fuse_conv_rec) {
            if (f.mode == Mode::Batch) {
                GdnConvRecurrentBatchGatesArgs ba{};
                ba.slots = sc.gdn_conv_rec_slots.view(uint64_t(L.sub) * kMaxDecodeBatch * sizeof(Qw4GdnConvBatchGatesSlot));
                ba.conv_w = G.conv;
                ba.a = sc.ga.view(); ba.b = sc.gb.view(); ba.a_log = G.a_log; ba.dt_bias = G.dt_bias;
                ba.batch = rows; ba.rows = 1; ba.hv = Hv; ba.hk = Hk; ba.write_out = true;
                ba.a_stride = Hv; ba.b_stride = Hv;
                Q4_TRY(k.gdn_conv_recurrent_batch_gates(*stream, ba));
            } else {
                Qwen4SlotState& st = *f.st;
                const BufferView S = st.gdn_state[st.gdn_cur].view(L.sub * ss, ss);
                GdnConvRecurrentGatesArgs ra{};
                ra.mixed = sc.mixed.view();
                ra.conv_state_in = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs);
                ra.conv_w = G.conv;
                ra.conv_state_out = st.gdn_conv[st.conv_cur ^ 1u].view(L.sub * cs, cs);
                ra.a = sc.ga.view(); ra.b = sc.gb.view(); ra.a_log = G.a_log; ra.dt_bias = G.dt_bias;
                ra.state_in = S; ra.state_out = S; ra.out = sc.gout.view();
                ra.rows = rows; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
                ra.a_stride = Hv; ra.b_stride = Hv;
                if (f.mode == Mode::Verify) {
                    ra.state_out = st.gdn_state[st.gdn_cur ^ 1u].view(L.sub * ss, ss);
                    ra.write_tape = rows > 1; ra.tape = tape_view(st, L.sub); ra.tape_row_bytes = trb;
                    ra.tape_mixed_off = gdn_tape_mixed_off(Hk, Hv);
                }
                Q4_TRY(k.gdn_conv_recurrent_gates(*stream, ra));
            }
        } else {
        if (f.mode == Mode::Batch && !no_m4_batch_conv) {
            GdnConvBatchArgs ba{};
            ba.w = G.conv; ba.slots = sc.gdn_conv_slots.view(uint64_t(L.sub) * kMaxDecodeBatch * sizeof(Qw4GdnConvBatchSlot));
            ba.batch = rows; ba.rows = 1; ba.channels = C;
            Q4_TRY(k.gdn_conv_batch(*stream, ba));
        } else if (f.mode == Mode::Batch) {
            for (uint32_t b = 0; b < rows; ++b) {
                Qwen4SlotState& st = *f.bs[b].st;
                GdnConvArgs ca{};
                ca.mixed = sc.mixed.view(uint64_t(b) * C * 2); ca.state_in = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs);
                ca.w = G.conv; ca.y = sc.conv_out.view(uint64_t(b) * C * 2);
                ca.state_out = st.gdn_conv[st.conv_cur ^ 1u].view(L.sub * cs, cs);
                ca.rows = 1; ca.channels = C;
                Q4_TRY(k.gdn_conv(*stream, ca));
            }
        } else if (f.mode == Mode::Verify && (rows > QW4_MAX_ROWS || (f.tree != nullptr && f.tree->is_tree != 0))) {
            // Phase D (9..16 verify rows or branched <=16 tree): parent-indexed GDN conv tree kernel.
            Qwen4SlotState& st = *f.st;
            std::array<int8_t, kMaxTreeRows> par{};
            if (f.tree != nullptr) {
                std::memcpy(par.data(), f.tree->parent, kMaxTreeRows);
            } else {
                for (uint32_t i = 0; i < kMaxTreeRows; ++i) par[i] = static_cast<int8_t>(int(i) - 1);
            }
            Qwen4Kernels::GdnConvTreeArgs ca{};
            ca.mixed = sc.mixed.view(); ca.state_in = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs);
            ca.w = G.conv; ca.y = sc.conv_out.view(); ca.rows = rows; ca.channels = C; ca.parent = par;
            Q4_TRY(k.gdn_conv_tree(*stream, ca));
            const BufferView tv = tape_view(st, L.sub);
            const uint32_t moff = gdn_tape_mixed_off(Hk, Hv);
            Q4_TRY(encode_strided_copy(sc.mixed.view(), C, tv.slice(moff, tv.size - moff), trb / 2u, rows, C));
        } else if (p6p_gdn) {
            Qwen4SlotState& st = *f.st;
            NaxGdnConvNormArgs cna{};
            cna.mixed = sc.mixed.view(); cna.conv_state_in = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs);
            cna.conv_w = G.conv; cna.conv_state_out = st.gdn_conv[st.conv_cur ^ 1u].view(L.sub * cs, cs);
            cna.workspace = sc.nax_ws.view(); cna.tokens = rows; cna.hv = Hv; cna.hk = Hk; cna.x_stride = C;
            Q4_TRY(nax.gdn_prefill_conv_norm(*stream, cna));
            c_p6p_gdn_conv_norm.fetch_add(1, std::memory_order_relaxed);
        } else {
            Qwen4SlotState& st = *f.st;
            GdnConvArgs ca{};
            ca.mixed = sc.mixed.view(); ca.state_in = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs); ca.w = G.conv;
            ca.y = sc.conv_out.view(); ca.state_out = st.gdn_conv[st.conv_cur ^ 1u].view(L.sub * cs, cs);
            ca.rows = rows; ca.channels = C;
            if (f.mode == Mode::Verify && rows > 1) {
                ca.write_tape = true; ca.tape = tape_view(st, L.sub); ca.tape_row_bytes = trb;
                ca.tape_mixed_off = gdn_tape_mixed_off(Hk, Hv);
            }
            Q4_TRY(k.gdn_conv(*stream, ca));
        }
        if (!fuse_gdn_gates) {
            GdnGatesArgs gg{};
            gg.a = sc.ga.view(); gg.b = sc.gb.view(); gg.a_log = G.a_log; gg.dt_bias = G.dt_bias;
            gg.beta = sc.beta.view(); gg.g = sc.g.view(); gg.rows = rows; gg.hv = Hv;
            Q4_TRY(k.gdn_gates(*stream, gg));
        }
        barrier();
        if (f.mode == Mode::Batch) {
            if (fuse_gdn_gates) {
                GdnRecurrentBatchGatesArgs ba{};
                ba.slots = sc.gdn_slots.view(uint64_t(L.sub) * kMaxDecodeBatch * sizeof(Qw4GdnBatchSlot));
                ba.a = sc.ga.view(); ba.b = sc.gb.view(); ba.a_log = G.a_log; ba.dt_bias = G.dt_bias;
                ba.batch = rows; ba.rows = 1; ba.hv = Hv; ba.hk = Hk; ba.write_out = true;
                ba.a_stride = Hv; ba.b_stride = Hv;
                Q4_TRY(k.gdn_recurrent_batch_gates(*stream, ba));
            } else {
                GdnRecurrentBatchArgs ba{};
                ba.slots = sc.gdn_slots.view(uint64_t(L.sub) * kMaxDecodeBatch * sizeof(Qw4GdnBatchSlot));
                ba.batch = rows; ba.rows = 1; ba.hv = Hv; ba.hk = Hk; ba.write_out = true;
                Q4_TRY(k.gdn_recurrent_batch(*stream, ba));
            }
        } else {
            Qwen4SlotState& st = *f.st;
            const BufferView S = st.gdn_state[st.gdn_cur].view(L.sub * ss, ss);
            if (f.mode == Mode::Prompt) {
                if (f.nax) {
                    NaxGdnArgs na{};
                    na.qkv = sc.conv_out.view(); na.beta = sc.beta.view(); na.g = sc.g.view(); na.workspace = sc.nax_ws.view();
                    na.state_in = S; na.state_out = S; na.out = sc.gout.view(); na.tokens = rows; na.hv = Hv; na.hk = Hk;
                    na.skip_norm = p6p_gdn;  // planes already populated by gdn_prefill_conv_norm (P6p)
                    if (f.snap != nullptr) {
                        // R2 checkpoint: recurrence state at snap_pos + the 3 conv rows before it.
                        const uint32_t m = f.snap_pos - f.pos0;
                        na.mid_tokens = m; na.state_mid = f.snap->gdn_state.view(L.sub * ss, ss);
                        RingCommitArgs rc{};
                        rc.old_state = st.gdn_conv[st.conv_cur].view(L.sub * cs, cs);
                        rc.rows = sc.mixed.view(uint64_t(m - 3u) * C * 2u);
                        rc.new_state = f.snap->gdn_conv.view(L.sub * cs, cs); rc.lags = 3; rc.channels = C;
                        rc.accepted = 3; rc.src_row_bytes = C * 2u; rc.src_off_bytes = 0;
                        Q4_TRY(k.ring_commit(*stream, rc));
                    }
                    Q4_TRY(nax.gdn_chunk(*stream, na));
                    barrier();
                } else {
                    for (uint32_t o = 0; o < rows; o += kGdnChunkCallTokens) {
                        const uint32_t n = std::min(kGdnChunkCallTokens, rows - o);
                        GdnChunkArgs ch{};
                        ch.qkv = sc.conv_out.view(uint64_t(o) * C * 2); ch.beta = sc.beta.view(uint64_t(o) * Hv * 4);
                        ch.g = sc.g.view(uint64_t(o) * Hv * 4); ch.work = sc.work.view(); ch.state_in = S; ch.state_out = S;
                        ch.out = sc.gout.view(uint64_t(o) * Hv * 128u * 2); ch.tokens = n; ch.hv = Hv; ch.hk = Hk;
                        Q4_TRY(k.gdn_chunk(*stream, ch));
                        barrier();
                    }
                }
            } else if (f.mode == Mode::Verify && (rows > QW4_MAX_ROWS || (f.tree != nullptr && f.tree->is_tree != 0))) {
                std::array<int8_t, kMaxTreeRows> par{};
                if (f.tree != nullptr) {
                    std::memcpy(par.data(), f.tree->parent, kMaxTreeRows);
                } else {
                    for (uint32_t i = 0; i < kMaxTreeRows; ++i) par[i] = static_cast<int8_t>(int(i) - 1);
                }
                Qwen4Kernels::GdnRecurrentTreeArgs ra{};
                ra.qkv = sc.conv_out.view(); ra.beta = sc.beta.view(); ra.g = sc.g.view(); ra.state_in = S;
                ra.out = sc.gout.view(); ra.state_out = st.gdn_state[st.gdn_cur ^ 1u].view(L.sub * ss, ss);
                ra.tape = tape_view(st, L.sub); ra.rows = rows; ra.hv = Hv; ra.hk = Hk;
                ra.tape_row_bytes = trb; ra.trunk_leaf = f.tree != nullptr ? f.tree->trunk_leaf : (rows - 1u);
                ra.write_tape = true; ra.parent = par;
                Q4_TRY(k.gdn_recurrent_tree(*stream, ra));
            } else if (fuse_gdn_gates) {
                GdnRecurrentGatesArgs ra{};
                ra.qkv = sc.conv_out.view(); ra.a = sc.ga.view(); ra.b = sc.gb.view();
                ra.a_log = G.a_log; ra.dt_bias = G.dt_bias; ra.state_in = S; ra.state_out = S;
                ra.out = sc.gout.view(); ra.rows = rows; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
                ra.a_stride = Hv; ra.b_stride = Hv;
                if (f.mode == Mode::Verify) {
                    ra.state_out = st.gdn_state[st.gdn_cur ^ 1u].view(L.sub * ss, ss);
                    ra.write_tape = rows > 1; ra.tape = tape_view(st, L.sub); ra.tape_row_bytes = trb;
                }
                Q4_TRY(k.gdn_recurrent_gates(*stream, ra));
            } else {
                GdnRecurrentArgs ra{};
                ra.qkv = sc.conv_out.view(); ra.beta = sc.beta.view(); ra.g = sc.g.view(); ra.state_in = S;
                ra.state_out = S; ra.out = sc.gout.view(); ra.rows = rows; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
                if (f.mode == Mode::Verify) {
                    // Verify rows land in the other state half; commit = flip (all accepted) or replay m rows.
                    ra.state_out = st.gdn_state[st.gdn_cur ^ 1u].view(L.sub * ss, ss);
                    ra.write_tape = rows > 1; ra.tape = tape_view(st, L.sub); ra.tape_row_bytes = trb;
                }
                Q4_TRY(k.gdn_recurrent(*stream, ra));
            }
        }
        }
        barrier();
        Q4_TRY(prof_split("gdn_core"));
        // P6Q A8 / P6R Fast-Verify A8: fused gated-norm + WHT never materialises sc.gnorm, which dq_a8_act reads -> unfused.
        // P6T SoloSpec: a gdn_out LoRA reads the materialised sc.gnorm -> the unfused gated norm + split HcWrite.
        uint32_t lo = 0;
        const bool out_lora = draft_lora(f, L, SoloSpecTarget::GdnOut, &lo);
        const bool fuse_gdn_wht = !no_p6e_fused_wht && !no_dq_shared_rot && !dq.opts().a8_prefill &&
                                  G.dq_out.valid() && G.dq_out.rot == 128u && G.dq_out.w.k == Hv * 128u &&
                                  G.dq_out.sign_mode != 1u && !dq_will_use_a8(!f.nax, f.batch_nax, G.dq_out, rows) &&
                                  !out_lora;
        if (fuse_gdn_wht) {
            fq_reset();
            const bool out_nax = dq_use_nax(!f.nax, f.batch_nax, G.dq_out, rows);  // == dq_linear's pick below
            const uint32_t tier = out_nax ? 1u : 0u;
            RmsNormGatedWhtArgs gw{};
            gw.x = sc.gout.view(); gw.z = sc.z.view(); gw.w = G.norm;
            gw.out = dq_xt_view(0u, tier, rows, Hv * 128u);
            gw.rows = rows; gw.heads = Hv; gw.sign_mode = G.dq_out.sign_mode; gw.seed = G.dq_out.sign_seed;
            gw.out_bf16 = (tier == 1u);
            Q4_TRY(k.rmsnorm_gated_wht128(*stream, gw));
            barrier();
            dq_seed_rot_cache(0u, sc.gnorm.view(), G.dq_out, rows, tier);
            return dq_linear(!f.nax, sc.gnorm.view(), G.dq_out, sc.y.view(), rows, /*hc_fuse=*/true,
                             /*out_f32=*/false, f.batch_nax);
        }
        GatedNormArgs gn{};
        gn.x = sc.gout.view(); gn.z = sc.z.view(); gn.w = G.norm; gn.y = sc.gnorm.view(); gn.rows = rows;
        gn.heads = Hv; gn.dim = 128;
        Q4_TRY(k.rmsnorm_gated(*stream, gn));
        barrier();
        if (out_lora) {
            Q4_TRY(lin(f, sc.gnorm.view(), G.fq_out, G.dq_out, G.out, sc.y.view(), rows, D, Hv * 128u, /*hc_fuse=*/false));
            barrier();
            Q4_TRY(draft_lora_add(f, L, SoloSpecTarget::GdnOut, sc.gnorm.view(), Hv * 128u, sc.y.view(), D, 2u));
            barrier();
            return hc_write_y(rows);
        }
        return lin(f, sc.gnorm.view(), G.fq_out, G.dq_out, G.out, sc.y.view(), rows, D, Hv * 128u, /*hc_fuse=*/true);
    }

    // Rows of the sparse-attention block starting at row r0. R2: a block never crosses the checkpoint, so the prompt tail
    // is scored with the tile a resumed prompt uses.
    uint32_t qsa_block_rows(const Fwd& f, uint32_t r0) const noexcept {
        uint32_t n = std::min(qsa_row_block, f.rows - r0);
        if (f.snap != nullptr && f.pos0 + r0 < f.snap_pos) n = std::min(n, f.snap_pos - f.pos0 - r0);
        return n;
    }

    Status encode_attn(const Fwd& f, const LayerWeights& L, bool keep_xin_rot = false) {
        const uint32_t Hq = mc.num_heads, Hk = mc.num_kv_heads, hd = mc.head_dim, ih = mc.idx_heads;
        const uint32_t rows = f.rows, fl = L.sub, bg = mc.budget_groups();
        const AttnWeights& A = L.attn;
        const uint32_t qk_w = (ih + 1u) * 128u;
        if (!keep_xin_rot) fq_reset();
        if (!no_p6e_schedule && A.dq_q.valid()) {
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_k, A.k, sc.k.view(), rows, Hk * hd, D));
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_v, A.v, sc.v.view(), rows, Hk * hd, D));
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_idx_qk, A.idx_qk, sc.qk.view(), rows, qk_w, D));
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_q, A.dq_q, A.q, sc.qg.view(), rows, 2u * Hq * hd, D));
        } else {
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_q, A.dq_q, A.q, sc.qg.view(), rows, 2u * Hq * hd, D));
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_k, A.k, sc.k.view(), rows, Hk * hd, D));
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_v, A.v, sc.v.view(), rows, Hk * hd, D));
            Q4_TRY(lin(f, sc.x_in.view(), A.fq_idx_qk, A.idx_qk, sc.qk.view(), rows, qk_w, D));
        }
        barrier();
        Q4_TRY(prof_split("attn_proj"));
        if (f.draft_lossy) {
            // P6T SoloSpec draft rows: q ([q | gate] rows) / k / v LoRA deltas (distinct z scratch slots: no barrier
            // between the three adds), then one barrier before the norms read them.
            Q4_TRY(draft_lora_add(f, L, SoloSpecTarget::Q, sc.x_in.view(), D, sc.qg.view(), 2u * Hq * hd, 0u));
            Q4_TRY(draft_lora_add(f, L, SoloSpecTarget::K, sc.x_in.view(), D, sc.k.view(), Hk * hd, 1u));
            Q4_TRY(draft_lora_add(f, L, SoloSpecTarget::V, sc.x_in.view(), D, sc.v.view(), Hk * hd, 2u));
            barrier();
        }
        fq_reset();
        // M5: q / k / indexer-q norms fused with their in-place RoPE (0-bit == rmsnorm | barrier | rope64); the
        // fused kernels only read qg / k / qk, so they overlap the QSA key compression below like the norms did.
        const bool fuse_nr = !no_m5_fuse_norm_rope;
        if (fuse_nr) {
            RmsNormRopeArgs fr{};
            fr.positions = f.positions; fr.inv_freq = sc.inv_freq.view(); fr.rows = rows; fr.pos_stride = RX;
            fr.sec_h = mc.mrope_section[1]; fr.sec_w = mc.mrope_section[2]; fr.add_one = true;
            fr.x = sc.qg.view(); fr.w = A.q_norm; fr.y = sc.q.view(); fr.heads = Hq; fr.head_dim = hd;
            fr.x_seg_stride = 2u * hd; fr.x_row_stride = 2u * Hq * hd;
            Q4_TRY(k.rmsnorm_rope64(*stream, fr));
            fr.x = sc.k.view(); fr.w = A.k_norm; fr.y = sc.kn.view(); fr.heads = Hk; fr.head_dim = hd;
            fr.x_seg_stride = 0; fr.x_row_stride = 0;
            Q4_TRY(k.rmsnorm_rope64(*stream, fr));
            fr.x = sc.qk.view(); fr.w = A.idx_q_norm; fr.y = sc.qi.view(); fr.heads = ih; fr.head_dim = 128;
            fr.x_seg_stride = 0; fr.x_row_stride = qk_w;
            Q4_TRY(k.rmsnorm_rope64(*stream, fr));
            c_fused_norm_rope.fetch_add(1, std::memory_order_relaxed);
        } else {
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
        }
        const uint64_t koff = uint64_t(ih) * 128u * 2u;          // raw indexer k inside a qk row
        const uint64_t qk_row = uint64_t(qk_w) * 2u;
        // M5: one batched QSA compress / tail commit per layer over decode_batch's per-slot descriptors.
        const bool bqsa = f.mode == Mode::Batch && batch_qsa();
        const BufferView qslots =
            bqsa ? sc.qsa_slots.view(uint64_t(fl) * kMaxDecodeBatch * sizeof(Qw4QsaBatchSlot)) : BufferView{};
        if (bqsa) {
            QsaCompressBatchArgs cb{};
            cb.slots = qslots; cb.w_norm = A.idx_k_norm; cb.inv_freq = sc.inv_freq.view(); cb.batch = rows; cb.rows = 1;
            cb.k_stride = qk_w;
            Q4_TRY(k.qsa_compress_batch(*stream, cb));
        } else if (f.mode == Mode::Batch) {
            for (uint32_t b = 0; b < rows; ++b) {
                Qwen4SlotState& st = *f.bs[b].st;
                QsaCompressArgs qc{};
                qc.k_rows = sc.qk.view(b * qk_row + koff); qc.tail = tail_view(st, fl); qc.w_norm = A.idx_k_norm;
                qc.inv_freq = sc.inv_freq.view(); qc.pool = st.qsa_keys[fl].view(); qc.pos0 = f.bs[b].pos; qc.rows = 1;
                qc.k_stride = qk_w;
                Q4_TRY(k.qsa_compress(*stream, qc));
            }
        } else if (f.n_vs != 0) {
            for (uint32_t b = 0; b < f.n_vs; ++b) {
                const VSlot& s = f.vs[b];
                QsaCompressArgs qc{};
                qc.k_rows = sc.qk.view(s.r0 * qk_row + koff); qc.tail = tail_view(*s.st, fl); qc.w_norm = A.idx_k_norm;
                qc.inv_freq = sc.inv_freq.view(); qc.pool = s.st->qsa_keys[fl].view(); qc.pos0 = s.pos;
                qc.rows = s.rows; qc.k_stride = qk_w;
                Q4_TRY(k.qsa_compress(*stream, qc));
            }
        } else if (f.tree == nullptr) {
            QsaCompressArgs qc{};
            qc.k_rows = sc.qk.view(koff); qc.tail = tail_view(*f.st, fl); qc.w_norm = A.idx_k_norm;
            qc.inv_freq = sc.inv_freq.view(); qc.pool = f.st->qsa_keys[fl].view(); qc.pos0 = f.pos0; qc.rows = rows;
            qc.k_stride = qk_w;
            // MTP: groups over the cache index, compressed key roped at the group's first MTP position 4g + 1.
            Q4_TRY(f.mtp ? k.mtp_qsa_compress(*stream, qc, 1u) : k.qsa_compress(*stream, qc));
        }
        barrier();
        if (!fuse_nr) {
            RopeArgs ro{};
            ro.positions = f.positions; ro.inv_freq = sc.inv_freq.view(); ro.rows = rows; ro.pos_stride = RX;
            ro.sec_h = mc.mrope_section[1]; ro.sec_w = mc.mrope_section[2];
            ro.x = sc.q.view(); ro.y = ro.x; ro.heads = Hq; ro.head_dim = hd;
            Q4_TRY(k.rope64(*stream, ro));
            ro.x = sc.kn.view(); ro.y = ro.x; ro.heads = Hk; ro.head_dim = hd;
            Q4_TRY(k.rope64(*stream, ro));
            ro.x = sc.qi.view(); ro.y = ro.x; ro.heads = ih; ro.head_dim = 128;
            Q4_TRY(k.rope64(*stream, ro));
            barrier(); // kv_append reads the roped keys (rope64 runs in place)
        }
        const uint64_t kvr = uint64_t(Hk) * hd * 2u;
        if (f.mode == Mode::Batch) {
            if (bqsa) {
                QsaTailCommitBatchArgs tb{};
                tb.slots = qslots; tb.batch = rows; tb.rows = 1; tb.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit_batch(*stream, tb));
            }
            for (uint32_t b = 0; b < rows && (!bqsa || no_m4_batch_conv); ++b) {
                const BSlot& s = f.bs[b];
                if (!bqsa) {
                    QsaTailCommitArgs tc{};
                    tc.k_rows = sc.qk.view(b * qk_row + koff); tc.tail = tail_view(*s.st, fl); tc.pos0 = s.pos;
                    tc.accepted = 1; tc.k_stride = qk_w;
                    Q4_TRY(k.qsa_tail_commit(*stream, tc));
                }
                if (!no_m4_batch_conv) continue; // M4: one kv_append_batch below
                KvAppendArgs ka{};
                ka.k = sc.kn.view(b * kvr); ka.v = sc.v.view(b * kvr); ka.page_table = s.kv->full_page_table_gpu;
                ka.k_pool = kvv[fl].kv_cache_k; ka.v_pool = kvv[fl].kv_cache_v; ka.rows = 1; ka.pos0 = s.pos; ka.hk = Hk;
                ka.head_dim = hd; ka.page_tokens = pt;
                Q4_TRY(k.kv_append(*stream, ka));
            }
            if (!no_m4_batch_conv) {
                KvAppendBatchArgs ba{};
                ba.k_pool = kvv[fl].kv_cache_k; ba.v_pool = kvv[fl].kv_cache_v;
                ba.slots = sc.kv_append_slots.view(uint64_t(fl) * kMaxDecodeBatch * sizeof(Qw4KvAppendBatchSlot));
                ba.batch = rows; ba.rows = 1; ba.hk = Hk; ba.head_dim = hd; ba.page_tokens = pt;
                Q4_TRY(k.kv_append_batch(*stream, ba));
            }
        } else if (f.tree != nullptr) {
            // Tree verify: stash tree keys/values & indexer keys in scratch until commit compacts the accepted chain.
            const uint64_t layer_kv_bytes = uint64_t(kMaxTreeRows) * kvr;
            barrier(StageBarrier::DispatchToBlit);
            stream->copy_buffer(sc.kn.view(), sc.tree_k.view(uint64_t(fl) * layer_kv_bytes), uint64_t(rows) * kvr);
            stream->copy_buffer(sc.v.view(), sc.tree_v.view(uint64_t(fl) * layer_kv_bytes), uint64_t(rows) * kvr);
            stream->copy_buffer(sc.qk.view(), sc.ikeep.view(uint64_t(fl) * verify_keep_rows() * qk_row),
                                uint64_t(rows) * qk_row);
            barrier(StageBarrier::BlitToDispatch);
        } else {
            if (f.mode != Mode::Verify) {
                // Verify keeps the committed tail: the accepted rows are committed from sc.ikeep afterwards.
                QsaTailCommitArgs tc{};
                tc.k_rows = sc.qk.view(koff); tc.tail = tail_view(*f.st, fl); tc.pos0 = f.pos0; tc.accepted = rows;
                tc.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit(*stream, tc));
                if (f.snap != nullptr) {
                    // R2 checkpoint: the 4 raw indexer keys before snap_pos (the MTP layer rewrites row snap_pos - 1 on
                    // a resume and then reads the other three).
                    const uint64_t tb = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
                    tc.pos0 = f.snap_pos - QW4_QSA_RATIO; tc.accepted = QW4_QSA_RATIO;
                    tc.k_rows = sc.qk.view(uint64_t(tc.pos0 - f.pos0) * qk_row + koff);
                    tc.tail = f.snap->qsa_tail.view(uint64_t(fl) * tb, tb);
                    Q4_TRY(k.qsa_tail_commit(*stream, tc));
                }
            }
            for (uint32_t b = 0; b < std::max(1u, f.n_vs); ++b) {
                const VSlot s = f.n_vs != 0 ? f.vs[b] : VSlot{f.kv, f.st, f.pos0, 0u, rows};
                KvAppendArgs ka{};
                ka.k = sc.kn.view(s.r0 * kvr); ka.v = sc.v.view(s.r0 * kvr); ka.page_table = s.kv->full_page_table_gpu;
                ka.k_pool = kvv[fl].kv_cache_k; ka.v_pool = kvv[fl].kv_cache_v; ka.rows = s.rows; ka.pos0 = s.pos;
                ka.hk = Hk; ka.head_dim = hd; ka.page_tokens = pt;
                Q4_TRY(k.kv_append(*stream, ka));
            }
        }
        barrier();
        if (f.mode == Mode::Verify && f.tree == nullptr) {
            barrier(StageBarrier::DispatchToBlit);
            stream->copy_buffer(sc.qk.view(), sc.ikeep.view(uint64_t(fl) * verify_keep_rows() * qk_row),
                                uint64_t(rows) * qk_row);
            barrier(StageBarrier::BlitToDispatch);
        }
        Q4_TRY(prof_split("attn_prep"));

        const FullLayerKVViews& kv = kvv[fl];
        const bool batch_split = k.opts().split_kv && Hq <= 16u && (hd % 8u) == 0 && a16(sc.q.view()) &&
                                 a16(kv.kv_cache_k) && a16(kv.kv_cache_v);
        const bool fuse_attn_wht =
            !no_p6h_decode_fuse && k.opts().p6h_decode_fuse && !no_dq_shared_rot && !dq.opts().a8_prefill &&
            !f.nax && A.dq_o.valid() && A.dq_o.rot == 128u && A.dq_o.w.k == Hq * hd &&
            A.dq_o.sign_mode != 1u && (hd % 128u) == 0 && f.mode != Mode::Prompt && f.tree == nullptr &&
            !(f.mode == Mode::Batch && !batch_split) && rows == 1u && (Hq * hd) <= dq_kmax;
        AttnArgs aa{};
        aa.k_pool = kv.kv_cache_k; aa.v_pool = kv.kv_cache_v;
        aa.heads = Hq; aa.hk = Hk; aa.head_dim = hd; aa.page_tokens = pt;
        aa.q_row_stride = Hq * hd; aa.q_head_stride = hd; aa.g_row_stride = 2u * Hq * hd; aa.g_head_stride = 2u * hd;
        aa.o_row_stride = Hq * hd; aa.o_head_stride = hd; aa.sel_stride = bg;
        if (f.n_vs != 0) {
            for (uint32_t b = 0; b < f.n_vs; ++b) {
                const VSlot& s = f.vs[b];
                aa.q = sc.q.view(uint64_t(s.r0) * Hq * hd * 2u);
                aa.gate = sc.qg.view(uint64_t(s.r0) * 2u * Hq * hd * 2u + uint64_t(hd) * 2u);
                aa.out = sc.attn_out.view(uint64_t(s.r0) * Hq * hd * 2u);
                aa.page_table = s.kv->full_page_table_gpu; aa.rows = s.rows; aa.pos0 = s.pos;
                aa.sparse = (s.pos + s.rows) / QW4_QSA_RATIO > bg;
                if (aa.sparse) {
                    barrier();  // the score / top-k scratch is shared by the slots
                    QsaScoreArgs qs{};
                    qs.q = sc.qi.view(uint64_t(s.r0) * ih * 128u * 2u); qs.pool = s.st->qsa_keys[fl].view();
                    qs.scores = sc.scores.view(); qs.rows = s.rows; qs.pos0 = s.pos; qs.n_heads = ih;
                    qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u;
                    Q4_TRY(k.qsa_score(*stream, qs));
                    barrier();
                    QsaTopkArgs tk{};
                    tk.scores = sc.scores.view(); tk.sel = sc.sel.view(); tk.sel_count = sc.sel_count.view();
                    tk.rows = s.rows; tk.pos0 = s.pos; tk.budget_groups = bg; tk.sel_stride = bg;
                    Q4_TRY(k.qsa_topk(*stream, tk));
                    barrier();
                    aa.sel = sc.sel.view(); aa.sel_count = sc.sel_count.view();
                }
                Q4_TRY(k.attn_decode(*stream, aa));
            }
            barrier();
            Q4_TRY(prof_split("attn_core"));
        } else if (f.mode == Mode::Batch) {
            bool any_sparse_b = false;
            for (uint32_t b = 0; b < rows; ++b) {
                const BSlot& s = f.bs[b];
                if ((s.pos + 1u) / QW4_QSA_RATIO <= bg) continue; // dense regime: every complete group visible
                any_sparse_b = true;
                QsaIndexArgs qx{};
                qx.q = sc.qi.view(uint64_t(b) * ih * 128u * 2u); qx.pool = s.st->qsa_keys[fl].view();
                qx.scores = sc.scores.view(uint64_t(b) * Gcap * 4u); qx.sel = sc.sel.view(uint64_t(b) * bg * 4u);
                qx.sel_count = sc.sel_count.view(uint64_t(b) * 4u); qx.rows = 1; qx.pos0 = s.pos; qx.n_heads = ih;
                qx.q_row_stride = ih * 128u; qx.q_head_stride = 128u; qx.budget_groups = bg; qx.sel_stride = bg;
                Q4_TRY(k.qsa_index(*stream, qx));
                barrier(); // qsa_topk's internal candidate ring has 2 slots
            }
            if (any_sparse_b) Q4_TRY(prof_split("qsa_index"));
            if (batch_split) {
                AttnBatchArgs ab{};
                ab.q = sc.q.view(); ab.gate = sc.qg.view(uint64_t(hd) * 2u); ab.k_pool = kv.kv_cache_k;
                ab.v_pool = kv.kv_cache_v; ab.slots = sc.attn_slots.view(); ab.out = sc.attn_out.view(); ab.batch = rows;
                ab.heads = Hq; ab.hk = Hk; ab.head_dim = hd; ab.page_tokens = pt; ab.q_row_stride = Hq * hd;
                ab.q_head_stride = hd; ab.g_row_stride = 2u * Hq * hd; ab.g_head_stride = 2u * hd;
                ab.o_row_stride = Hq * hd; ab.o_head_stride = hd;
                if (fuse_attn_wht) {
                    AttnWhtArgs aw{};
                    aw.x_rot = dq_xt_view(0u, 0u, rows, Hq * hd);
                    aw.rot_stride = Hq * hd; aw.sign_mode = A.dq_o.sign_mode; aw.sign_seed = A.dq_o.sign_seed;
                    Q4_TRY(k.attn_decode_batch_wht128(*stream, ab, aw));
                } else {
                    Q4_TRY(k.attn_decode_batch(*stream, ab));
                }
            } else {
                for (uint32_t b = 0; b < rows; ++b) {
                    const BSlot& s = f.bs[b];
                    aa.q = sc.q.view(uint64_t(b) * Hq * hd * 2u);
                    aa.gate = sc.qg.view(uint64_t(b) * 2u * Hq * hd * 2u + uint64_t(hd) * 2u);
                    aa.out = sc.attn_out.view(uint64_t(b) * Hq * hd * 2u);
                    aa.page_table = s.kv->full_page_table_gpu; aa.rows = 1; aa.pos0 = s.pos;
                    aa.sparse = (s.pos + 1u) / QW4_QSA_RATIO > bg;
                    aa.sel = sc.sel.view(uint64_t(b) * bg * 4u); aa.sel_count = sc.sel_count.view(uint64_t(b) * 4u);
                    Q4_TRY(k.attn_decode(*stream, aa));
                }
            }
            barrier();
            Q4_TRY(prof_split("attn_core"));
        } else {
            Qwen4SlotState& st = *f.st;
            aa.page_table = f.kv->full_page_table_gpu;
            const bool prompt = f.mode == Mode::Prompt;
            const bool use_nax = prompt && f.nax && nax_attn_ok;
            auto run_attn = [&](const AttnArgs& a) -> Status {
                if (use_nax) return nax.attention(*stream, a, bg);
                if (prompt) return k.attn_ref(*stream, a);
                auto dispatch_dec = [&](const AttnArgs& sa, uint64_t row_off) -> Status {
                    if (fuse_attn_wht) {
                        AttnWhtArgs aw{};
                        const uint32_t w = Hq * hd;
                        aw.x_rot = dq_xt_view(0u, 0u, rows, w).slice(row_off * w * 4u, uint64_t(sa.rows) * w * 4u);
                        aw.rot_stride = w; aw.sign_mode = A.dq_o.sign_mode; aw.sign_seed = A.dq_o.sign_seed;
                        return k.attn_decode_wht128(*stream, sa, aw);
                    }
                    return k.attn_decode(*stream, sa);
                };
                const uint64_t base_row_off = (a.out.gpu_addr - sc.attn_out.view().gpu_addr) / (uint64_t(Hq) * hd * 2u);
                if (a.rows <= QW4_MAX_ROWS) return dispatch_dec(a, base_row_off);
                // Phase D: slice >8-row decode/verify pass into <=8-row attn_decode calls.
                for (uint32_t sr0 = 0; sr0 < a.rows; sr0 += QW4_MAX_ROWS) {
                    const uint32_t sn = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - sr0);
                    AttnArgs sub = a;
                    const uint64_t qoff = uint64_t(sr0) * a.q_row_stride * 2u;
                    const uint64_t goff = uint64_t(sr0) * a.g_row_stride * 2u;
                    const uint64_t ooff = uint64_t(sr0) * a.o_row_stride * 2u;
                    sub.q = a.q.slice(qoff, a.q.size - qoff);
                    sub.gate = a.gate.slice(goff, a.gate.size - goff);
                    sub.out = a.out.slice(ooff, a.out.size - ooff);
                    if (a.sparse) {
                        const uint64_t soff = uint64_t(sr0) * a.sel_stride * 4u;
                        const uint64_t coff = uint64_t(sr0) * 4u;
                        sub.sel = a.sel.slice(soff, a.sel.size - soff);
                        sub.sel_count = a.sel_count.slice(coff, a.sel_count.size - coff);
                    }
                    sub.rows = sn;
                    sub.pos0 = a.pos0 + sr0;
                    Q4_TRY(dispatch_dec(sub, base_row_off + sr0));
                }
                return Status::Ok();
            };
            const uint32_t cg_last = (f.pos0 + rows) / QW4_QSA_RATIO;
            if (f.tree != nullptr) {
                std::array<int8_t, kMaxTreeRows> par{};
                std::memcpy(par.data(), f.tree->parent, kMaxTreeRows);
                uint32_t max_depth = 0;
                for (uint32_t r = 0; r < rows; ++r) max_depth = std::max(max_depth, f.tree->depth[r]);
                if ((f.pos0 + max_depth + 1u) / QW4_QSA_RATIO > bg) {
                    Qwen4Kernels::QsaCompressTreeArgs qct{};
                    qct.k_rows = sc.qk.view(koff); qct.tail = tail_view(st, fl); qct.w = A.idx_k_norm;
                    qct.inv_freq = sc.inv_freq.view(); qct.virt_pool = sc.tree_virt_qsa.view();
                    qct.rows = rows; qct.pos0 = f.pos0; qct.k_stride = qk_w; qct.parent = par;
                    Q4_TRY(k.qsa_compress_tree(*stream, qct));
                    barrier();
                    Qwen4Kernels::QsaScoreTreeArgs qst{};
                    qst.q = sc.qi.view(); qst.pool = st.qsa_keys[fl].view();
                    qst.virt_pool = sc.tree_virt_qsa.view(); qst.scores = sc.scores.view();
                    qst.rows = rows; qst.pos0 = f.pos0; qst.n_heads = ih;
                    qst.q_row_stride = ih * 128u; qst.q_head_stride = 128u; qst.score_stride = Gcap;
                    qst.parent = par;
                    Q4_TRY(k.qsa_score_tree(*stream, qst));
                    barrier();
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t tr = f.pos0 + f.tree->depth[r];
                        if ((tr + 1u) / QW4_QSA_RATIO <= bg) continue;
                        QsaTopkArgs tk{};
                        tk.scores = sc.scores.view(uint64_t(r) * Gcap * 4u);
                        tk.sel = sc.sel.view(uint64_t(r) * bg * 4u);
                        tk.sel_count = sc.sel_count.view(uint64_t(r) * 4u);
                        tk.rows = 1; tk.pos0 = tr; tk.budget_groups = bg; tk.sel_stride = bg;
                        Q4_TRY(k.qsa_topk(*stream, tk));
                        barrier();
                    }
                }
                const uint64_t layer_kv_bytes = uint64_t(kMaxTreeRows) * kvr;
                Qwen4Kernels::AttnDecodeTreeArgs ad{};
                ad.q = sc.q.view(); ad.gate = sc.qg.view(uint64_t(hd) * 2u);
                ad.k_pool = kv.kv_cache_k; ad.v_pool = kv.kv_cache_v;
                ad.page_table = f.kv->full_page_table_gpu; ad.sel = sc.sel.view();
                ad.sel_count = sc.sel_count.view();
                ad.tree_k = sc.tree_k.view(uint64_t(fl) * layer_kv_bytes);
                ad.tree_v = sc.tree_v.view(uint64_t(fl) * layer_kv_bytes);
                ad.slots = sc.tree_attn_slots.view(); ad.out = sc.attn_out.view();
                ad.rows = rows; ad.pos0 = f.pos0; ad.heads = Hq; ad.hk = Hk; ad.head_dim = hd;
                ad.page_tokens = pt; ad.budget_groups = bg;
                ad.q_row_stride = Hq * hd; ad.q_head_stride = hd;
                ad.g_row_stride = 2u * Hq * hd; ad.g_head_stride = 2u * hd;
                ad.o_row_stride = Hq * hd; ad.o_head_stride = hd; ad.sel_stride = bg;
                ad.parent = par;
                Q4_TRY(k.attn_decode_tree(*stream, ad));
                barrier();
                Q4_TRY(prof_split("attn_core"));  // P6T: tree frames no longer fold attention into "attn_o"
            } else if (cg_last <= bg) {
                // Dense regime for every row (cg(t) <= budget groups): plain causal attention.
                aa.q = sc.q.view(); aa.gate = sc.qg.view(uint64_t(hd) * 2u); aa.out = sc.attn_out.view();
                aa.rows = rows; aa.pos0 = f.pos0; aa.sparse = false;
                Q4_TRY(run_attn(aa));
                barrier();
                Q4_TRY(prof_split("attn_core"));
            } else {
                // M5: NAX prompt passes score the indexer on the NAX (bfloat x bfloat, FP32 accumulate; same contract,
                // FP32 dot order differs from the IEEE kernel). A row's block size is the same cold / chunked /
                // resumed (pass boundaries sit on the 64 grid), so the tile choice never breaks 64-grid parity.
                const bool nax_qsa = use_nax && !no_m5_nax_qsa && nax.opts().m5_qsa;
                for (uint32_t r0 = 0; r0 < rows; r0 += qsa_block_rows(f, r0)) {
                    const uint32_t n = qsa_block_rows(f, r0);
                    if (nax_qsa) {
                        NaxQsaScoreArgs ns{};
                        ns.q = sc.qi.view(uint64_t(r0) * ih * 128u * 2u); ns.pool = st.qsa_keys[fl].view();
                        ns.scores = sc.scores.view(); ns.rows = n; ns.pos0 = f.pos0 + r0; ns.n_heads = ih;
                        ns.q_row_stride = ih * 128u; ns.q_head_stride = 128u;
                        Q4_TRY(nax.qsa_score(*stream, ns));
                        c_nax_qsa.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        QsaScoreArgs qs{};
                        qs.q = sc.qi.view(uint64_t(r0) * ih * 128u * 2u); qs.pool = st.qsa_keys[fl].view();
                        qs.scores = sc.scores.view(); qs.rows = n; qs.pos0 = f.pos0 + r0; qs.n_heads = ih;
                        qs.q_row_stride = ih * 128u; qs.q_head_stride = 128u;
                        Q4_TRY(k.qsa_score(*stream, qs));
                    }
                    barrier();
                    Q4_TRY(prof_split("qsa_score"));
                    QsaTopkArgs tk{};
                    tk.scores = sc.scores.view(); tk.sel = sc.sel.view(); tk.sel_count = sc.sel_count.view();
                    tk.rows = n; tk.pos0 = f.pos0 + r0; tk.budget_groups = bg; tk.sel_stride = bg;
                    Q4_TRY(k.qsa_topk(*stream, tk));
                    if (f.collect) {
                        const uint64_t base = uint64_t(fl) * R + r0;
                        barrier(StageBarrier::DispatchToBlit);
                        stream->copy_buffer(sc.sel.view(), sc.sel_dump.view(base * bg * 4u), uint64_t(n) * bg * 4u);
                        stream->copy_buffer(sc.sel_count.view(), sc.cnt_dump.view(base * 4u), uint64_t(n) * 4u);
                        barrier(StageBarrier::BlitToDispatch);
                    }
                    barrier();
                    Q4_TRY(prof_split("qsa_topk"));
                    aa.q = sc.q.view(uint64_t(r0) * Hq * hd * 2u);
                    aa.gate = sc.qg.view(uint64_t(r0) * 2u * Hq * hd * 2u + uint64_t(hd) * 2u);
                    aa.out = sc.attn_out.view(uint64_t(r0) * Hq * hd * 2u);
                    aa.sel = sc.sel.view(); aa.sel_count = sc.sel_count.view();
                    aa.rows = n; aa.pos0 = f.pos0 + r0; aa.sparse = true;
                    Q4_TRY(run_attn(aa));
                    barrier();
                    Q4_TRY(prof_split("attn_core"));
                }
            }
        }
        fq_reset();
        if (fuse_attn_wht) {
            dq_seed_rot_cache(0u, sc.attn_out.view(), A.dq_o, rows, 0u);
        }
        uint32_t lo = 0;
        if (draft_lora(f, L, SoloSpecTarget::O, &lo)) {
            // P6T SoloSpec: the o-projection's fused HcWrite is split so the LoRA delta reaches y before the streams.
            Q4_TRY(lin(f, sc.attn_out.view(), A.fq_o, A.dq_o, A.o, sc.y.view(), rows, D, Hq * hd, /*hc_fuse=*/false));
            barrier();
            Q4_TRY(draft_lora_add(f, L, SoloSpecTarget::O, sc.attn_out.view(), Hq * hd, sc.y.view(), D, 3u));
            barrier();
            return hc_write_y(rows);
        }
        return lin(f, sc.attn_out.view(), A.fq_o, A.dq_o, A.o, sc.y.view(), rows, D, Hq * hd, /*hc_fuse=*/true);
    }

    // P6T SoloSpec SharedOnly draft MoE (lossy; draft frames only): y = rA(rA(sigmoid(gate)) * shared(x)) + HcWrite —
    // the 256 routed experts are skipped entirely. Shared expert on the frame's normal routes (any weight format), then
    // moe_combine over ONE zeroed routed slot (sum 0 + shared == the shared term exactly).
    Status encode_moe_shared_only(const Fwd& f, const LayerWeights& L) {
        const MoeWeights& Mw = L.moe;
        const uint32_t rows = f.rows, Is = mc.shared_inter;
        fq_reset();
        Q4_TRY(lin_strict(sc.x_in.view(), Mw.fq_sh_gate_scalar, Mw.sh_gate_scalar, sc.m_shgate.view(), rows, 1, D));
        Q4_TRY(lin(f, sc.x_in.view(), Mw.fq_sh_gate, Mw.dq_sh_gate, Mw.sh_gate, sc.m_shg.view(), rows, Is, D));
        Q4_TRY(lin(f, sc.x_in.view(), Mw.fq_sh_up, Mw.dq_sh_up, Mw.sh_up, sc.m_shu.view(), rows, Is, D));
        barrier();
        fq_reset();
        SwigluArgs sw{sc.m_shg.view(), sc.m_shu.view(), sc.m_shh.view(), rows, Is, 0, 0, 0};
        Q4_TRY(k.swiglu(*stream, sw));
        barrier();
        Q4_TRY(lin(f, sc.m_shh.view(), Mw.fq_sh_down, Mw.dq_sh_down, Mw.sh_down, sc.m_sho.view(), rows, D, Is));
        barrier(StageBarrier::DispatchToBlit);
        stream->fill_buffer(sc.m_ye.view(0, uint64_t(rows) * D * 2u), uint64_t(rows) * D * 2u, uint8_t{0});
        stream->fill_buffer(sc.m_ids.view(0, uint64_t(rows) * 4u), uint64_t(rows) * 4u, uint8_t{0xFF});
        barrier(StageBarrier::BlitToDispatch);
        MoeCombineArgs c{};
        c.y_experts = sc.m_ye.view(); c.ids = sc.m_ids.view(); c.shared = sc.m_sho.view();
        c.shared_gate = sc.m_shgate.view(); c.out = sc.y.view(); c.hc_x = sc.X.view(); c.hc_inj = sc.inj.view();
        c.rows = rows; c.top_k = 1; c.d_model = D; c.has_shared = true; c.hf_bitwise = false; c.hc_fuse = true;
        c.hc_count = HC;
        Q4_TRY(k.moe_combine(*stream, c));
        barrier();
        Q4_TRY(prof_split("moe_shared_only"));
        fq_reset();
        return Status::Ok();
    }

    Status encode_moe(const Fwd& f, const LayerWeights& L, uint32_t l, bool keep_xin_rot = false) {
        const MoeWeights& Mw = L.moe;
        if (f.draft_lossy && f.moe_shared_only) return encode_moe_shared_only(f, L);
        if (Mw.fq_experts.present) return encode_moe_fitq(f, L, l);
        if (Mw.dq_experts.present) return encode_moe_dq(f, L, l, keep_xin_rot);
        if (f.nax) {
            // NAX grouped-expert MoE over the whole pass. Router logits stay on the IEEE GEMV (routing parity with
            // the rows-exact path); shared expert projections use the NAX GEMM.
            const uint32_t rows = f.rows, E = mc.num_experts, K = mc.top_k, Is = mc.shared_inter;
            if (rows >= kNaxMinRows && nax_ready && !no_p6m_router_nax && !no_m4_nax_all &&
                a16(sc.x_in.view()) && a16(Mw.router) && a16(sc.m_logits.view()) && (D % 8u) == 0) {
                Q4_TRY(proj(f, sc.x_in.view(), Mw.router, sc.m_logits.view(), rows, E, D));
            } else {
                Q4_TRY(router_gemv(Mw.router, rows));
            }
            Q4_TRY(proj(f, sc.x_in.view(), Mw.sh_gate, sc.m_shg.view(), rows, Is, D));
            Q4_TRY(proj(f, sc.x_in.view(), Mw.sh_up, sc.m_shu.view(), rows, Is, D));
            Q4_TRY(gemv(sc.x_in.view(), Mw.sh_gate_scalar, sc.m_shgate.view(), rows, 1, D));
            barrier();
            MoeRouteArgs ra{sc.m_logits.view(), sc.m_ids.view(), sc.m_w.view(), sc.m_probs.view(), rows, E, K, E};
            Q4_TRY(k.moe_route(*stream, ra));
            SwigluArgs sw{sc.m_shg.view(), sc.m_shu.view(), sc.m_shh.view(), rows, Is, 0, 0, 0};
            Q4_TRY(k.swiglu(*stream, sw));
            barrier();
            Q4_TRY(proj(f, sc.m_shh.view(), Mw.sh_down, sc.m_sho.view(), rows, D, Is));
            barrier();
            NaxMoeArgs na{};
            na.x = sc.x_in.view(); na.ids = sc.m_ids.view(); na.weights = sc.m_w.view(); na.ew = Mw.experts;
            na.shared = sc.m_sho.view(); na.shared_gate = sc.m_shgate.view(); na.out = sc.y.view();
            na.hc_x = sc.X.view(); na.hc_inj = sc.inj.view(); na.workspace = sc.nax_ws.view(); na.tokens = rows;
            na.top_k = K; na.has_shared = true; na.hc_fuse = true; na.hc_count = HC;
            Q4_TRY(nax.moe(*stream, na));
            if (f.collect) {
                barrier(StageBarrier::DispatchToBlit);
                stream->copy_buffer(sc.m_ids.view(), sc.rt_dump.view(uint64_t(l) * R * K * 4u), uint64_t(rows) * K * 4u);
                barrier(StageBarrier::BlitToDispatch);
            }
            barrier();
            return Status::Ok();
        }
        // Rows-exact sparse MoE: 8-row blocks (16 on the roofline path for batched decode rows).
        // (same rf-path conditions as Qwen4Kernels::moe_layer; otherwise it caps at 8 rows)
        const bool rf = k.opts().roofline_moe && a16(sc.x_in.view()) && a16(sc.m_h.view()) &&
                        a16(Mw.experts.w_down) && (Mw.experts.d_model % 8u) == 0;
        const uint32_t blk = ((f.mode == Mode::Batch || f.n_vs != 0) && rf) ? kMaxDecodeBatch : kMoeRowBlock;
        for (uint32_t r0 = 0; r0 < f.rows; r0 += blk) {
            const uint32_t n = std::min(blk, f.rows - r0);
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
            const MoeExpertWeights& ew = a.experts;
            const uint32_t E = ew.n_experts, K = a.top_k, Iff = ew.d_ff, Is = a.shared_ff;
            const bool p6g_gu = p6g_fp8_ready && rf && n == 1u &&
                                a16(ew.w_gate) && a16(ew.w_up) && (D % 128u) == 0 && (Iff % 128u) == 0;
            const bool p6g_2d = p6g_fp8_ready && rf && k.opts().m4_moe_2d && n >= 4u &&
                                sc.m_ye.size >= uint64_t(n) * K * D * 2u && (Iff % 128u) == 0 && (D % 16u) == 0;
            if (p6g_2d) {
                if (f.fp8_batch_nax) {
                    Bf16GemvArgs g{};
                    g.x = a.x; g.w = a.w_router; g.y = a.logits; g.rows = n; g.n = E; g.k = D;
                    Q4_TRY(k.bf16_gemv(*stream, g));
                    Q4_TRY(proj(f, a.x, a.w_sh_gate, a.sh_g, n, Is, D));
                    Q4_TRY(proj(f, a.x, a.w_sh_up, a.sh_u, n, Is, D));
                    g.w = a.w_sh_gate_scalar; g.y = a.sh_gate; g.n = 1;
                    Q4_TRY(k.bf16_gemv(*stream, g));
                } else {
                    Bf16GemvArgs g{};
                    g.x = a.x; g.w = a.w_router; g.y = a.logits; g.rows = n; g.n = E; g.k = D;
                    Q4_TRY(k.bf16_gemv(*stream, g));
                    g.w = a.w_sh_gate; g.y = a.sh_g; g.n = Is;
                    Q4_TRY(k.bf16_gemv(*stream, g));
                    g.w = a.w_sh_up; g.y = a.sh_u;
                    Q4_TRY(k.bf16_gemv(*stream, g));
                    g.w = a.w_sh_gate_scalar; g.y = a.sh_gate; g.n = 1;
                    Q4_TRY(k.bf16_gemv(*stream, g));
                }
                barrier();

                MoeRouteArgs ra{a.logits, a.ids, a.weights, a.probs, n, E, K, E};
                Q4_TRY(k.moe_route(*stream, ra));
                SwigluArgs sw{a.sh_g, a.sh_u, a.sh_h, n, Is, 0, 0, 0};
                Q4_TRY(k.swiglu(*stream, sw));
                barrier();

                MoeUnionArgs ua{a.ids, a.union_ids, a.union_count, n, K, E};
                Q4_TRY(k.moe_union(*stream, ua));
                if (f.fp8_batch_nax) {
                    Q4_TRY(proj(f, a.sh_h, a.w_sh_down, a.sh_out, n, D, Is));
                } else {
                    Bf16GemvArgs gd{};
                    gd.x = a.sh_h; gd.w = a.w_sh_down; gd.y = a.sh_out; gd.rows = n; gd.n = D; gd.k = Is;
                    Q4_TRY(k.bf16_gemv(*stream, gd));
                }
                barrier();

                if (p6g_gu) {
                    Qw4MoeExpertParams ep{1u, K, D, Iff, D, E, 0u, 0u};
                    const BufferView gu_b[9] = {a.x, a.ids, a.union_ids, a.union_count, ew.w_gate, ew.s_gate, ew.w_up,
                                                ew.s_up, a.h};
                    stream->dispatch_threadgroups(p_fp8_gu_r1n1, (Iff + 7u) / 8u, K, 1u, 256u, 1u, 1u, gu_b, 9u, &ep,
                                                  sizeof ep);
                } else {
                    MoeGateUpArgs gu{a.x, a.ids, a.union_ids, a.union_count, a.h, ew, n, K, 0};
                    Q4_TRY(k.moe_gate_up(*stream, gu));
                }
                barrier();

                if (p6g_2d) {
                    Qw4MoeExpertParams ep{n, K, D, Iff, D, E, 0u, 0u};
                    const BufferView dn_b[8] = {a.h, a.ids, a.weights, a.union_ids, a.union_count, ew.w_down,
                                                ew.s_down, a.y_experts};
                    stream->dispatch_threadgroups(p_fp8_dn_n2, (D + 15u) / 16u, n * K, 1u, 256u, 1u, 1u, dn_b, 8u, &ep,
                                                  sizeof ep);
                    barrier();
                    MoeCombineArgs cb{};
                    cb.y_experts = a.y_experts; cb.ids = a.ids; cb.shared = a.sh_out; cb.shared_gate = a.sh_gate;
                    cb.out = a.out; cb.hc_x = a.hc_x; cb.hc_inj = a.hc_inj; cb.rows = n; cb.top_k = K;
                    cb.d_model = D; cb.gate_stride = 1; cb.has_shared = true; cb.hf_bitwise = false;
                    cb.hc_fuse = true; cb.hc_count = HC;
                    Q4_TRY(k.moe_combine(*stream, cb));
                } else {
                    MoeDownCombineArgs dc{};
                    dc.h = a.h; dc.ids = a.ids; dc.weights = a.weights; dc.union_ids = a.union_ids;
                    dc.union_count = a.union_count; dc.shared = a.sh_out; dc.shared_gate = a.sh_gate; dc.out = a.out;
                    dc.hc_x = a.hc_x; dc.hc_inj = a.hc_inj; dc.ew = ew; dc.rows = n; dc.top_k = K;
                    dc.gate_stride = 1; dc.has_shared = true; dc.hf_bitwise = false; dc.hc_fuse = true;
                    dc.hc_count = HC;
                    Q4_TRY(k.moe_down_combine(*stream, dc));
                }
            } else {
                Q4_TRY(k.moe_layer(*stream, a));
            }
            if (f.collect) {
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

    Status encode_layer(const Fwd& f, const LayerWeights& L, uint32_t l) {
        const bool hc_batch_nax = hc_batch_nax_on(f.batch_nax, f.rows);  // P6L B >= 12 / P6o B >= p6o_hc_batch_min
        const bool hn = (f.nax || f.fp8_batch_nax || hc_batch_nax) && !no_m4_nax_all; // M4/P6j/P6l: NAX HcRead
        const NaxDenseTile dt = (f.fp8_batch_nax || hc_batch_nax) ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64;
        const DqLin* rot_attn = nullptr;
        if ((f.nax || hc_batch_nax) && dynamoq && hn) {
            const DqLin& cand = L.full ? L.attn.dq_q : L.gdn.dq_qkv;
            if (cand.valid() && dq_nax_ok(cand) && dq_use_nax(!f.nax, f.batch_nax, cand, f.rows)) rot_attn = &cand;
        }
        bool rot_seeded = false;
        // P6 / Phase D AttnNext tap: HcRead x_in feeding layer id + 1's mixer -> tap slot `ti`.
        const int32_t ti = (f.taps && l < df_tap_of_layer.size()) ? df_tap_of_layer[l] : -1;
        if (ti < 0) {
            Q4_TRY(hc_read(L.attn_hc, 0, f.rows, true, sc.x_in.view(), hn, nullptr, 0, dt, rot_attn, &rot_seeded));
        } else {
            const BufferView tv = sc.taps.view(uint64_t(ti) * D * 2u);
            const uint32_t ts = effective_tap_stride();
            if (p6_tap_fuse) {
                Q4_TRY(hc_read(L.attn_hc, 0, f.rows, true, sc.x_in.view(), hn, &tv, ts, dt, rot_attn, &rot_seeded));
            } else {
                Q4_TRY(hc_read(L.attn_hc, 0, f.rows, true, sc.x_in.view(), hn, nullptr, 0, dt, rot_attn, &rot_seeded));
                barrier();
                if (df != nullptr) {
                    Q4_TRY(df->encode_tap_store(*stream, sc.x_in.view(), D, tv, ts, f.rows, D));
                } else {
                    Q4_TRY(encode_strided_copy(sc.x_in.view(), D, tv, ts, f.rows, D));
                }
            }
        }
        barrier();
        Q4_TRY(prof_split("hc_read_1"));
        Q4_TRY(L.full ? encode_attn(f, L, rot_seeded) : encode_gdn(f, L, rot_seeded));
        barrier();
        Q4_TRY(prof_split(L.full ? "attn_o" : "gdn_out"));
        const DqLin* rot_mlp = nullptr;
        if (f.nax && dynamoq && hn && L.moe.dq_experts.present) {
            if (L.moe.dq_sh_gate.valid() && dq_nax_ok(L.moe.dq_sh_gate)) {
                rot_mlp = &L.moe.dq_sh_gate;
            } else if (!L.moe.dq_experts.gate.empty() && L.moe.dq_experts.gate[0].valid() &&
                       dq_nax_ok(L.moe.dq_experts.gate[0])) {
                rot_mlp = &L.moe.dq_experts.gate[0];
            }
        }
        bool mlp_rot_seeded = false;
        Q4_TRY(hc_read(L.mlp_hc, 0, f.rows, true, sc.x_in.view(), hn, nullptr, 0, dt, rot_mlp, &mlp_rot_seeded));
        barrier();
        Q4_TRY(prof_split("hc_read_2"));
        return encode_moe(f, L, l, mlp_rot_seeded);
    }

    // embed -> [PLE] -> every trunk layer, streams left in sc.X.
    Status encode_trunk(const Fwd& f, const BufferView& E) {
        Q4_TRY(embed_rows(sc.ids.view(), sc.X.view(), f.rows, HC));
        barrier();
        Q4_TRY(prof_split("embed"));
        const uint64_t layer_dump = uint64_t(R) * W * 2u;
        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            const LayerWeights& L = w->layers[l];
            if (mc.ple.present && l == mc.ple.layer) {
                Q4_TRY(encode_ple(f, E));
                if (f.collect) {
                    barrier(StageBarrier::DispatchToBlit);
                    stream->copy_buffer(sc.X.view(), sc.ple_dump.view(), uint64_t(f.rows) * W * 2u);
                    barrier(StageBarrier::BlitToDispatch);
                }
                Q4_TRY(prof_split("ple_gpu"));
            }
            // P6T SoloSpec draft frames bypass the adapter's skip_layers (streams pass through unchanged).
            if (f.draft_lossy && f.lora != nullptr && f.lora->config().layer_skipped(l)) continue;
            Q4_TRY(encode_layer(f, L, l));
            if (f.collect) {
                barrier(StageBarrier::DispatchToBlit);
                stream->copy_buffer(sc.X.view(), sc.dump.view(l * layer_dump), uint64_t(f.rows) * W * 2u);
                barrier(StageBarrier::BlitToDispatch);
            }
        }
        if (f.taps && f.capture_pre_mixer) {
            barrier();
            Q4_TRY(encode_strided_copy(sc.X.view(), W, sc.taps.view(uint64_t(df_ntaps) * D * 2u),
                                       effective_tap_stride(), f.rows, W));
        }
        return Status::Ok();
    }

    // ---- MTP layer (contract §8.3) ----------------------------------------------------------------------------
    // n MTP cache rows [c0, c0 + n): row j pairs trunk streams X[c0 + j] with token ids[j] (= token c0 + j + 1) at
    // RoPE position c0 + j + 1. Streams: row 0 from st->mtp_last_x when from_last_x, the rest from sc.X rows
    // x_row0.. (read BEFORE the fusion overwrites sc.X with the MTP streams Y). save_row >= 0 copies sc.X[save_row]
    // into st->mtp_last_x after those reads. The MTP layer output (pre-mixer Y) is left in sc.X.
    struct MtpReq {
        SequenceKVState* kv = nullptr;
        Qwen4SlotState*  st = nullptr;
        uint32_t   c0 = 0, n = 0;
        bool       from_last_x = false;
        uint32_t   x_row0 = 0;
        int32_t    save_row = -1;
        BufferView ids;                 // I32 [n]
        BufferView positions;           // I32 [3, RX] view whose row 0 is MTP row c0
        Mode       mode = Mode::Prompt; // Prompt: attn_ref blocks (any n) | Decode: attn_decode (n <= 8)
        bool       mixer = false;       // MTP mixer over the n rows -> sc.mh
        bool       mixer_last = false;  // M4: mixer (+ logits) over row n - 1 only -> sc.mh row 0
        bool       use_q4_head = false; // P6R T > 0: compute logits via rotated Q4-g64 draft head
        BufferView logits;              // valid: + lm_head -> F32 [n, V] (n <= 64)
        StagedSnapshot* snap = nullptr; // R2: see Fwd::snap (MTP QSA tail of the cache rows before snap_pos)
        uint32_t   snap_pos = 0;
    };

    Status encode_mtp(const MtpReq& r) {
        const MtpWeights& M = w->mtp;
        const uint32_t n = r.n;
        if (n > 0) {
            const bool fuse_emb = p6l_mtp_ready && !no_p6l_mtp_opt && !w->fitq;
            if (fuse_emb) {
                struct MtpEmbedNormParams {
                    uint32_t rows, d_model, vocab, add_one;
                    float eps;
                    uint32_t p0, p1, p2;
                } ep{n, D, V, 1u, kRmsEps, 0u, 0u, 0u};
                const std::array<BufferView, 4> eb = {r.ids, w->embed, M.pre_fc_norm_embedding, sc.men.view()};
                stream->dispatch_threadgroups(p_mtp_embed_norm, 1u, n, 1u, 256u, 1u, 1u, eb.data(), 4u, &ep, sizeof ep,
                                              0u);
            } else {
                Q4_TRY(embed_rows(r.ids, sc.me.view(), n, 1));
            }
            RmsNormArgs nh{};
            nh.w = M.pre_fc_norm_hidden; nh.n_seg = 1; nh.seg_len = W; nh.w_len = W;
            uint32_t j0 = 0;
            if (r.from_last_x) {
                nh.x = r.st->mtp_last_x.view(); nh.y = sc.mn.view(); nh.rows = 1;
                Q4_TRY(k.rmsnorm(*stream, nh));
                j0 = 1;
            }
            if (n > j0) {
                nh.x = sc.X.view(uint64_t(r.x_row0) * W * 2u); nh.y = sc.mn.view(uint64_t(j0) * W * 2u); nh.rows = n - j0;
                Q4_TRY(k.rmsnorm(*stream, nh));
            }
            barrier();
            if (!fuse_emb) {
                RmsNormArgs ne{};
                ne.x = sc.me.view(); ne.w = M.pre_fc_norm_embedding; ne.y = sc.men.view(); ne.rows = n; ne.n_seg = 1;
                ne.seg_len = D;
                Q4_TRY(k.rmsnorm(*stream, ne));
                barrier();
            }
        }
        if (r.save_row >= 0) {
            encode_small_copy(sc.X.view(uint64_t(r.save_row) * W * 2u), r.st->mtp_last_x.view(), uint64_t(W) * 2u,
                              n == 0);
        }
        if (n == 0) return Status::Ok();
        // Y_s = rA(rA(fc_hidden . n_s) + ehat): fc_hidden per stream ([n * hc, D] rows), then HcWrite with inj = 1.
        // M4: >= 16-row prompt passes run the MTP layer on the NAX prefill kernels (fc projections, HcRead, dense
        // projections, attention, grouped MoE); router / shared gate / HC injection stay on the IEEE GEMV.
        Fwd f{};
        f.mode = r.mode; f.mtp = true; f.rows = n; f.kv = r.kv; f.st = r.st; f.pos0 = r.c0; f.positions = r.positions;
        f.nax = r.mode == Mode::Prompt && n >= kNaxMinRows && nax_enabled() && !no_m4_nax_all;
        f.snap = r.snap; f.snap_pos = r.snap_pos;
        if (f.nax) c_nax_m4.fetch_add(1, std::memory_order_relaxed);
        // P6n: rows-exact (non-NAX) passes of n <= 8 rows run fc_embedding + fc_hidden + HcWrite as ONE dispatch
        // (qw4_mtp_fc_hc_write, 0-bit == the two GEMVs + hc_write below; DYNAMO_NO_P6N_MTP_FC_FUSE=1 reverts).
        // P6o converted fc: rows-exact (non-NAX) passes, in row chunks that fit the DQ rotation slots; NAX prompt
        // passes keep the BF16 NAX GEMM.
        const bool p6o_fc = (p6o_mtp_mask & kP6oMtpFc) != 0u && !f.nax;
        const bool fc_fuse = !p6o_fc && !f.nax && !no_p6n_mtp_fc_fuse && n >= 1u && n <= QW4_MAX_ROWS && HC >= 1u && HC <= 4u &&
                             (D % 8u) == 0 && M.fc_embedding.valid() && M.fc_hidden.valid() && a16(M.fc_embedding) &&
                             a16(M.fc_hidden) && a16(sc.men.view()) && a16(sc.mn.view());
        if (p6o_fc) {
            // P6o: WHT-INT8 fc projections (DQ GEMV / NAX GEMM; private act groups) + HcWrite (inj = 1).
            const uint32_t step = std::max<uint32_t>(1u, std::min<uint32_t>(RX / HC, dq.max_gemv_rows()));
            for (uint32_t r0 = 0; r0 < n; r0 += step) {
                const uint32_t c = std::min<uint32_t>(step, n - r0);
                Q4_TRY(dq_linear(true, sc.men.view(uint64_t(r0) * D * 2u), p6o_fc_e, sc.mehat.view(uint64_t(r0) * D * 2u),
                                 c));
                Q4_TRY(dq_linear(true, sc.mn.view(uint64_t(r0) * HC * D * 2u), p6o_fc_h, sc.X.view(uint64_t(r0) * W * 2u),
                                 c * HC));
            }
            barrier();
            HcWriteArgs hw{};
            hw.x = sc.X.view(); hw.y = sc.mehat.view(); hw.inj = sc.ones.view(); hw.rows = n; hw.d_model = D;
            hw.hc_count = HC;
            Q4_TRY(k.hc_write(*stream, hw));
            c_p6o_mtp_fc.fetch_add(1, std::memory_order_relaxed);
        } else if (fc_fuse) {
            MtpFcHcWriteArgs fa{};
            fa.men = sc.men.view(); fa.mn = sc.mn.view(); fa.fc_e = M.fc_embedding; fa.fc_h = M.fc_hidden;
            fa.x = sc.X.view(); fa.mehat = sc.mehat.view(); fa.inj = sc.ones.view();
            fa.rows = n; fa.d_model = D; fa.hc_count = HC; fa.x_stride = D; fa.x_row_stride = W; fa.inj_stride = HC;
            Q4_TRY(k.mtp_fc_hc_write(*stream, fa));
            c_mtp_fc_fused.fetch_add(1, std::memory_order_relaxed);
        } else {
            Q4_TRY(proj(f, sc.men.view(), M.fc_embedding, sc.mehat.view(), n, D, D));
            Q4_TRY(proj(f, sc.mn.view(), M.fc_hidden, sc.X.view(), n * HC, D, D));
            barrier();
            HcWriteArgs hw{};
            hw.x = sc.X.view(); hw.y = sc.mehat.view(); hw.inj = sc.ones.view(); hw.rows = n; hw.d_model = D;
            hw.hc_count = HC;
            Q4_TRY(k.hc_write(*stream, hw));
        }
        barrier();
        Q4_TRY(prof_split("mtp_emb_fc"));
        if (p6o_mtp_mask & kP6oMtpAttn) c_p6o_mtp_layer.fetch_add(1, std::memory_order_relaxed);
        Q4_TRY(encode_layer(f, (p6o_mtp_mask & kP6oMtpAttn) ? p6o_mtp_layer : M.layer, 0));
        barrier();
        Q4_TRY(prof_split("mtp_layer"));
        if (r.mixer || r.logits.valid()) {
            // mixer_last: only row n - 1 (-> sc.mh row 0), e.g. the fused commit's draft row.
            const uint32_t h0 = r.mixer_last ? n - 1u : 0u, hn = r.mixer_last ? 1u : n;
            Q4_TRY(hc_read(M.mixer, h0, hn, false, sc.mh.view(), f.nax && hn >= kNaxMinRows));
            barrier();
            Q4_TRY(prof_split("mtp_mixer"));
            if (r.logits.valid()) {
                if (r.use_q4_head) {
                    BufferView hx;
                    Q4_TRY(dq_head_rotate(sc.mh.view(), hn, &hx));
                    HeadQ4GemvArgs ga{};
                    ga.x = hx;
                    ga.q4 = sc.head_q4.view();
                    ga.scales = sc.head_q4_scale.view();
                    ga.logits = r.logits;
                    ga.rows = hn;
                    ga.vocab = V;
                    ga.d = D;
                    Q4_TRY(k.head_q4_gemv(*stream, ga));
                } else {
                    Q4_TRY(head_logits(sc.mh.view(), r.logits, hn));
                }
                barrier();
                Q4_TRY(prof_split("mtp_logits"));
            }
        }
        return Status::Ok();
    }

    // CPU n-gram row ids + FP8 dequant from the UNWIRED mmap into the wired BF16 staging rows (contract §5.3-§5.4).
    // M5: precomputed BF16 LUT (== the per-element math bit for bit) and, for >= 64 rows, the rows sharded over the
    // persistent pool. DYNAMO_NO_M5_PLE_OPT=1: the M4 single-threaded per-element loop.
    Status ple_dequant_slice(uint32_t rows, const uint32_t* row_ids, uint16_t* out) {
        const auto t0 = Clock::now();
        const PleWeights& P = w->ple;
        bool ok = true;
        if (no_m5_ple_opt && (w->fitq || w->dynamoq)) {
            ok = ple_dequant_rows(row_ids, 0, rows, out);  // FITQ int8row / DynamoQ Row_Int4: one exact decode path
        } else if (no_m5_ple_opt) {
            const uint32_t hd = P.head_dim, nh = mc.ple.num_heads, Pd = mc.ple.embed_dim;
            for (uint32_t r = 0; r < rows && ok; ++r) {
                for (uint32_t h = 0; h < nh; ++h) {
                    const uint32_t row = row_ids[size_t(r) * QW4_PLE_HEADS + h];
                    if (row >= P.table_rows) {
                        ok = false;
                        break;
                    }
                    const uint8_t* src = P.table + uint64_t(row) * hd;
                    uint16_t* dst = out + size_t(r) * Pd + size_t(h) * hd;
                    for (uint32_t d = 0; d < hd; ++d) dst[d] = f32_to_bf16_rne(e4m3_lut[src[d]] * P.scale);
                }
            }
        } else if (rows >= kPleParallelMinRows && pool_ready()) {
            ple_prefetch_discard(); // the pool runs one job at a time
            pool_submit(row_ids, rows, out);
            ok = pool_wait(nullptr);
        } else {
            ok = ple_dequant_rows(row_ids, 0, rows, out);
        }
        add_ple_ns(t0, Clock::now());
        if (!ok) return Status::Err(ErrorCode::FormatError, "qwen4 PLE row id out of range");
        return Status::Ok();
    }

    Status ple_gather_rows(const int32_t* ids, uint32_t rows, const int32_t ctx[2], uint32_t* row_ids, uint16_t* out) {
        const auto t0 = Clock::now();
        ple_ngram_row_ids_cpu(ids, rows, ctx, mc.eos_id, w->ple.consts, row_ids);
        add_ple_ns(t0, Clock::now());
        return ple_dequant_slice(rows, row_ids, out);
    }

    Status ple_gather_rows_tree(const TreePlan& plan, const int32_t ctx[2], uint32_t* row_ids, uint16_t* out) {
        const auto t0 = Clock::now();
        const PleWeights& P = w->ple;
        for (uint32_t r = 0; r < plan.R; ++r) {
            const int32_t p1 = plan.parent[r];
            const int32_t p2 = p1 >= 0 ? plan.parent[p1] : -1;
            const int32_t node_ctx[2] = {
                p2 >= 0 ? plan.token_ids[p2] : (p1 >= 0 ? ctx[1] : ctx[0]),
                p1 >= 0 ? plan.token_ids[p1] : ctx[1],
            };
            ple_ngram_row_ids_cpu(&plan.token_ids[r], 1u, node_ctx, mc.eos_id, P.consts,
                                  row_ids + size_t(r) * QW4_PLE_HEADS);
        }
        add_ple_ns(t0, Clock::now());
        return ple_dequant_slice(plan.R, row_ids, out);
    }

    // Next PLE staging buffer index (double-buffered ring). Any user other than a prefetch consumer drops a pending
    // prefetch first: it targets exactly this buffer.
    uint32_t next_ple_stage() {
        ple_prefetch_discard();
        const uint32_t s = ple_stage;
        ple_stage = (ple_stage + 1u) % kPleStagingBuffers;
        return s;
    }

    // ensure_capacity(target) + copy-on-write of every shared page at or after `first_write` (the MTP layer writes
    // row seq_len - 1, one row BEFORE the trunk's write cursor: temporarily lowering seq_len makes the manager COW
    // the radix / shared page holding it, e.g. after a page-aligned resume).
    Status ensure_cap(SequenceKVState& kv, uint32_t target, uint32_t first_write) {
        const uint32_t saved = kv.seq_len;
        if (first_write < saved) kv.seq_len = first_write;
        Status s = mgr->ensure_capacity(kv, target);
        if (!s.ok() && !deferred.empty()) {
            // R2: finished requests waiting for their snapshot export still hold pages.
            flush_deferred();
            s = mgr->ensure_capacity(kv, target);
        }
        kv.seq_len = saved;
        return s;
    }

    void refresh_kv_views(const SequenceKVState& kv) {
        for (uint32_t f = 0; f < NP; ++f) kvv[f] = get_full_layer_kv_views(*mgr, kv, f);
    }

    void set_positions(MetalBuffer& buf, uint32_t row0, uint32_t rows, uint32_t pos0) {
        auto* pos = static_cast<int32_t*>(buf.host_ptr);
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t r = 0; r < rows; ++r) pos[size_t(a) * RX + row0 + r] = static_cast<int32_t>(pos0 + r);
        }
    }

    void set_positions_tree(MetalBuffer& buf, const TreePlan& plan, uint32_t pos0) {
        auto* pos = static_cast<int32_t*>(buf.host_ptr);
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t r = 0; r < plan.R; ++r) {
                pos[size_t(a) * RX + r] = static_cast<int32_t>(pos0 + plan.depth[r]);
            }
        }
    }

    void record_gpu_time(Clock::time_point tg) {
        std::lock_guard<std::mutex> lk(state_mu);
        metrics.gpu_step_seconds_sum += std::chrono::duration<double>(Clock::now() - tg).count();
        metrics.gpu_step_count += 1;
    }

    // n-gram context after `rows` ids following context cur (pure; advance_ple_ctx and the prefetch both use it).
    static void compute_ple_ctx(const int32_t cur[2], const int32_t* ids, uint32_t rows, int32_t out[2]) {
        int32_t c0 = cur[0], c1 = cur[1];
        if (rows >= 2) {
            c0 = ids[rows - 2];
            c1 = ids[rows - 1];
        } else if (rows == 1) {
            c0 = cur[1];
            c1 = ids[0];
        }
        out[0] = c0;
        out[1] = c1;
    }

    static void advance_ple_ctx(Qwen4SlotState& st, const int32_t* ids, uint32_t rows) {
        int32_t nc[2];
        compute_ple_ctx(st.ple_ctx, ids, rows, nc);
        st.ple_ctx[0] = nc[0];
        st.ple_ctx[1] = nc[1];
    }

    static void advance_ple_ctx_tree(Qwen4SlotState& st, const TreePlan& plan, const uint32_t* nodes, uint32_t m) {
        int32_t toks[kMaxTreeRows] = {};
        for (uint32_t i = 0; i < m; ++i) toks[i] = plan.token_ids[nodes[i]];
        advance_ple_ctx(st, toks, m);
    }

    Status check_ids(const int32_t* ids, uint32_t n) const {
        for (uint32_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "qwen4: token id outside the model vocabulary");
            }
        }
        return Status::Ok();
    }

    // =========================================================================================================
    // Prompt pass: `rows` consecutive prompt tokens of one slot (+ MTP warm rows).
    // =========================================================================================================
    Status run_pass(const PassReq& p, int32_t* out_tok, MtpRun* mr = nullptr) {
        if (p.rows == 0 || p.rows > max_pass_rows() || (p.collect && p.rows > R)) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad pass rows");
        }
        if (p.pos0 + p.rows > cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4: context overflow");
        Q4_TRY(check_ids(p.ids, p.rows));
        Qwen4SlotState& st = *p.st;
        const bool mtp = p.mtp && mtp_active && st.with_mtp && (p.pos0 == 0 || st.mtp_ready);
        const uint32_t c0 = p.pos0 > 0 ? p.pos0 - 1u : 0u;
        const uint32_t c_end = p.pos0 + p.rows - 1u + (p.mtp_next_tok >= 0 ? 1u : 0u);
        const uint32_t mn = mtp ? c_end - c0 : 0u;
        // Page-aligned resume: MTP row pos0 - 1 lives in the page BELOW the trunk's write cursor; ensure_cap COWs it
        // if it is shared / in the radix tree. Track that page so its MTP QSA index plane is mirrored at capture.
        const bool below = mtp && p.pos0 > 0 && (c0 / pt) < (p.pos0 / pt) && (c0 / pt) < p.kv->full_page_ids.size();
        const int32_t old_pid = below ? p.kv->full_page_ids[c0 / pt] : -1;
        Q4_TRY(ensure_cap(*p.kv, p.pos0 + p.rows, mtp ? c0 : p.kv->seq_len));
        int32_t cow_page = -1;
        if (below && old_pid >= 0) {
            const int32_t new_pid = p.kv->full_page_ids[c0 / pt];
            if (new_pid >= 0 && new_pid != old_pid) cow_page = static_cast<int32_t>(c0 / pt);
        }
        refresh_kv_views(*p.kv);
        std::memcpy(sc.ids.host_ptr, p.ids, size_t(p.rows) * 4u);
        set_positions(sc.pos, 0, p.rows, p.pos0);
        if (mtp && mn > 0) {
            auto* mi = static_cast<int32_t*>(sc.mids.host_ptr);
            for (uint32_t j = 0; j < mn; ++j) {
                const uint32_t t = c0 + j + 1u; // token paired with MTP row c0 + j
                mi[j] = t < p.pos0 + p.rows ? p.ids[t - p.pos0] : p.mtp_next_tok;
            }
            Q4_TRY(check_ids(mi, mn));
            set_positions(sc.mpos, 0, mn, c0 + 1u);
        }
        BufferView E{};
        double ple_ms = 0.0;
        if (mc.ple.present) {
            const auto tp0 = Clock::now();
            uint32_t si = 0;
            if (ple_prefetch_take(p.ids, p.rows, st.ple_ctx, &si)) {
                c_ple_async_hits.fetch_add(1, std::memory_order_relaxed); // gathered while the previous chunk ran
            } else {
                si = next_ple_stage();
                Q4_TRY(ple_gather_rows(p.ids, p.rows, st.ple_ctx, ple_row_ids[si].data(),
                                       static_cast<uint16_t*>(sc.ple_e[si].host_ptr)));
            }
            ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
            E = sc.ple_e[si].view();
        }
        if (p.collect && sc.cnt_dump.valid()) {
            std::memset(sc.cnt_dump.host_ptr, 0xFF, static_cast<size_t>(sc.cnt_dump.size)); // dense rows stay ~0u
        }

        const auto t_frame_begin = Clock::now();
        const std::string pkey = "pf_" + std::to_string(p.rows);
        ProfScope pscope(this, pkey);
        Q4_TRY(stream->begin_frame());
        Fwd f{};
        f.mode = Mode::Prompt; f.nax = p.rows >= kNaxMinRows && nax_enabled(); f.collect = p.collect; f.rows = p.rows;
        f.kv = p.kv; f.st = p.st; f.pos0 = p.pos0; f.positions = sc.pos.view();
        f.taps = p.force_taps || p6_taps_on();
        f.capture_pre_mixer = f.taps && tap_pre_mixer;
        if (f.nax && !no_m4_nax_all) c_nax_m4.fetch_add(1, std::memory_order_relaxed);
        // R2 checkpoint: inside the pass (per-layer, NAX passes only) or, at the pass end, one blit of the live state.
        const uint32_t pend = p.pos0 + p.rows;
        const bool snap_mid = p.snap_pos != 0 && p.snap_pos < pend, snap_end = p.snap_pos == pend;
        if (p.snap_pos != 0) {
            if (p.snap_pos > pend || p.snap_pos < p.pos0 + kResumeGranularity || (p.snap_pos % kResumeGranularity) != 0 ||
                (snap_mid && !f.nax) || !st.staged.allocated()) {
                return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad staged snapshot position");
            }
            st.staged.valid = false;
        }
        if (snap_mid) {
            f.snap = &st.staged;
            f.snap_pos = p.snap_pos;
        }
        Q4_TRY(encode_trunk(f, E));
        if (f.taps && !p.skip_ingest) {
            // P6: the drafter ring ingests prompt rows within its sliding window.
            const uint32_t r0 = std::min(p.ingest_start_row, p.rows);
            if (r0 < p.rows) {
                Q4_TRY(p6_ingest(p.st, r0, p.rows - r0, p.pos0 + r0));
                barrier();
                Q4_TRY(prof_split("p6_ingest"));
            }
        }
        if (p.head != Head::None) {
            const uint32_t hr = p.head == Head::All ? p.rows : 1u;
            Q4_TRY(hc_read(w->mixer, p.rows - hr, hr, false, sc.h.view(), f.nax && hr >= kNaxMinRows && !no_m4_nax_all));
            barrier();
            Q4_TRY(prof_split("mixer"));
            const bool pscr = p.head == Head::Last && p.pick == Pick::Argmax && p.screen && !p.collect &&
                              !no_m5_batch_screen && screen_allowed();
            bool fused_head = false;
            if (pscr) {
                // M5: prompt-end greedy pick through the exact 1-row HeadScreen (0-bit == lm_head + argmax).
                Q4_TRY(single_screen(sc.h.view(0, uint64_t(D) * 2u), sc.logits.view(0, uint64_t(V) * 4u),
                                     sc.am_ids.view(0, 4u), sc.am_vals.view(0, 4u)));
                c_prompt_screened.fetch_add(1, std::memory_order_relaxed);
            } else if (p.head == Head::Last) {
                if (p.pick == Pick::Argmax && p.screen && !p.collect && can_dq_lm_head_argmax(1u)) {
                    Q4_TRY(head_argmax_greedy(sc.h.view(), 1u));
                    fused_head = true;
                } else {
                    Q4_TRY(head_logits(sc.h.view(), sc.logits.view(), 1));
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
            if (p.screened != nullptr) *p.screened = pscr || fused_head;
            barrier();
            Q4_TRY(prof_split("lm_head"));
        }
        if (mtp) {
            MtpReq r{};
            r.kv = p.kv; r.st = p.st; r.c0 = c0; r.n = mn; r.from_last_x = p.pos0 > 0; r.x_row0 = 0;
            r.save_row = static_cast<int32_t>(p.rows - 1u); r.ids = sc.mids.view(); r.positions = sc.mpos.view();
            r.mode = Mode::Prompt; r.mixer = p.mtp_mixer;
            if (snap_mid) {
                r.snap = &st.staged; r.snap_pos = p.snap_pos;
                // X[snap_pos - 1], read before the MTP fusion overwrites sc.X.
                encode_small_copy(sc.X.view(uint64_t(p.snap_pos - p.pos0 - 1u) * W * 2u), st.staged.mtp_last_x.view(),
                                  uint64_t(W) * 2u, /*pre_barrier=*/true);
            }
            Q4_TRY(encode_mtp(r));
        }
        if (snap_end) {
            barrier(StageBarrier::DispatchToBlit);
            if (mc.num_gdn() > 0) {
                const MetalBuffer &gs = st.gdn_state[st.gdn_cur], &gc = st.gdn_conv[st.conv_cur ^ 1u];
                stream->copy_buffer(gs.view(), st.staged.gdn_state.view(), gs.size);
                stream->copy_buffer(gc.view(), st.staged.gdn_conv.view(), gc.size);
            }
            if (mc.ple.present) {
                const MetalBuffer& pr = st.ple_ring[st.ple_cur ^ 1u];
                stream->copy_buffer(pr.view(), st.staged.ple_ring.view(), pr.size);
            }
            stream->copy_buffer(st.qsa_tail.view(), st.staged.qsa_tail.view(), st.qsa_tail.size);
            if (st.with_mtp) stream->copy_buffer(st.mtp_last_x.view(), st.staged.mtp_last_x.view(), st.mtp_last_x.size);
            barrier(StageBarrier::BlitToDispatch);
        }
        const auto t_commit = Clock::now();
        const auto tg = Clock::now();
        uint64_t ev = 0;
        Q4_TRY(stream->commit(&ev));
        if (p.ple_next_ids != nullptr && p.ple_next_rows > 0 && mc.ple.present) {
            // M5: gather the next chunk's PLE rows on the pool while the GPU runs this one (joined by prefill_run).
            int32_t nctx[2];
            compute_ple_ctx(st.ple_ctx, p.ids, p.rows, nctx);
            ple_prefetch_spawn(p.ple_next_ids, p.ple_next_rows, nctx);
        }
        Q4_TRY(stream->wait_event(ev));
        const auto t_end = Clock::now();
        record_gpu_time(tg);
        if (prof_mode == 2 && prof_active) {
            auto& acc = prof_stages[prof_prefix + ":" + (mtp ? "mtp_warm" : "tail")];
            acc.gpu_us += stream->last_gpu_duration_us();
            acc.calls += 1;
            prof_active = false;
        } else if (prof_mode == 1) {
            auto& fs = prof_frames[pkey];
            fs.wall_ms += std::chrono::duration<double, std::milli>(t_end - t_frame_begin).count();
            fs.gpu_ms += stream->last_gpu_duration_us() / 1e3;
            fs.encode_ms += std::chrono::duration<double, std::milli>(t_commit - t_frame_begin).count();
            fs.ple_ms += ple_ms;
            fs.count += 1;
        }

        // Commit the pass: cursors, ring ping-pong, n-gram context, MTP readiness.
        p.kv->seq_len = p.pos0 + p.rows;
        if (mc.num_gdn() > 0) st.conv_cur ^= 1u;
        if (mc.ple.present) st.ple_cur ^= 1u;
        if (p.snap_pos != 0) {
            compute_ple_ctx(st.ple_ctx, p.ids, p.snap_pos - p.pos0, st.staged.ple_ctx);
            st.staged.prompt_len = p.snap_pos;
            st.staged.mtp_ready = mtp;
            st.staged.valid = true;
            c_r2_checkpoints.fetch_add(1, std::memory_order_relaxed);
        }
        advance_ple_ctx(st, p.ids, p.rows);
        if (st.with_mtp) st.mtp_ready = mtp;
        st.cached_mtp_valid = false;
        st.cached_df_valid = false;
        nd16_cache(&st).valid = false;
        if (mr != nullptr) *mr = MtpRun{c0, mn, cow_page};
        if (out_tok != nullptr && p.head == Head::Last && p.pick != Pick::None) {
            *out_tok = static_cast<const int32_t*>(sc.am_ids.host_ptr)[0];
        }
        return Status::Ok();
    }

    // One MTP row c (= seq_len - 1) paired with the sampled next token, before a capture at the prompt end, so the
    // captured / radix-inserted pages never hold a stale MTP row. Recomputed bit-identically by the first draft step.
    Status mtp_extend(SequenceKVState* kv, Qwen4SlotState* st, uint32_t c, int32_t tok) {
        if (tok < 0 || static_cast<uint32_t>(tok) >= V) return Status::Ok();
        st->cached_mtp_valid = false;
        st->cached_df_valid = false;
        nd16_cache(st).valid = false;
        Q4_TRY(ensure_cap(*kv, kv->seq_len, c));
        refresh_kv_views(*kv);
        static_cast<int32_t*>(sc.mids.host_ptr)[0] = tok;
        set_positions(sc.mpos, 0, 1, c + 1u);
        Q4_TRY(stream->begin_frame());
        MtpReq r{};
        r.kv = kv; r.st = st; r.c0 = c; r.n = 1; r.from_last_x = true; r.ids = sc.mids.view(); r.positions = sc.mpos.view();
        r.mode = Mode::Decode;
        Q4_TRY(encode_mtp(r));
        return commit_wait();
    }

    // lm_head over mixer rows [r0, r0 + n) of the last All-head pass -> sc.logits [n, V].
    Status logits_block(const MetalBuffer& h, uint32_t r0, uint32_t n, MetalBuffer& out) {
        Q4_TRY(stream->begin_frame());
        Q4_TRY(head_logits(h.view(uint64_t(r0) * D * 2u), out.view(), n));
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
    // stream as the fast path) draws from the filtered logits. Greedy (T == 0) is a CPU argmax. `row` = sc.logits row.
    Status pick_cpu(const SamplingParams& sp, uint64_t seed, uint32_t pos, uint32_t row, int32_t* tok) {
        float* l = static_cast<float*>(sc.logits.host_ptr) + size_t(row) * V;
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
        sa.logits = sc.logits.view(uint64_t(row) * V * 4u, uint64_t(V) * 4u); sa.ids = sc.am_ids.view(uint64_t(row) * 4u, 4u);
        sa.rows = 1; sa.vocab = V; sa.seed = seed; sa.pos0 = pos; sa.temperature = sp.temperature;
        Q4_TRY(k.sample(*stream, sa));
        Q4_TRY(commit_wait());
        *tok = static_cast<const int32_t*>(sc.am_ids.host_ptr)[row];
        return Status::Ok();
    }

    static bool needs_cpu_pick(const SamplingParams& sp) {
        return !sp.logit_bias.empty() ||
               (sp.temperature > 0.0f && (sp.top_k > 0 || (sp.top_p > 0.0f && sp.top_p < 1.0f) || sp.min_p > 0.0f));
    }

    // Last-row prompt pass + token pick.
    Status pass_and_pick(PassReq p, const SamplingParams* sp, uint64_t seed, int32_t* tok, MtpRun* mr) {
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
        Q4_TRY(run_pass(p, tok, mr));
        if (p.pick == Pick::None) Q4_TRY(pick_cpu(*sp, seed, p.pos0 + p.rows - 1u, 0, tok));
        return Status::Ok();
    }

    // =========================================================================================================
    // Batched decode: B <= 16 slots x 1 row in ONE frame, every kernel rows-exact (0-bit identical to B = 1).
    // =========================================================================================================
    struct DecSlot {
        SequenceKVState*      kv = nullptr;
        Qwen4SlotState*       st = nullptr;
        int32_t               in_tok = 0;
        const SamplingParams* sp = nullptr;   // nullptr => greedy
        uint64_t              seed = 0;
        int32_t               out_tok = -1;
    };

    bool screen_allowed() const noexcept {
        return screen_ok && !no_screen && rt_screen.load(std::memory_order_relaxed);
    }

    // `screen`: allow the HeadScreen greedy fast path (B == 1, T == 0, no logit bias). `logits_out` (debug): full
    // logits [B, V] of the step (forces the full lm_head GEMV).
    Status decode_batch(DecSlot* ds, uint32_t B, bool screen, std::vector<float>* logits_out = nullptr) {
        if (B == 0 || B > kMaxDecodeBatch) return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad decode batch");
        BSlot bs[kMaxDecodeBatch];
        for (uint32_t b = 0; b < B; ++b) {
            DecSlot& d = ds[b];
            Q4_TRY(check_ids(&d.in_tok, 1));
            const uint32_t pos = d.kv->seq_len;
            if (pos + 1u > cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4: context overflow");
            Q4_TRY(ensure_cap(*d.kv, pos + 1u, pos));
            bs[b] = BSlot{d.kv, d.st, pos};
        }
        refresh_kv_views(*ds[0].kv); // pool planes are shared; page tables come from each slot
        auto* ids = static_cast<int32_t*>(sc.ids.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            ids[b] = ds[b].in_tok;
            set_positions(sc.pos, b, 1, bs[b].pos);
        }
        // GPU descriptors (host-written before the frame).
        const uint32_t bg = mc.budget_groups();
        if (mc.num_gdn() > 0) {
            const uint64_t ss = uint64_t(mc.lin_v_heads) * 128u * 128u * 4u, C = mc.gdn_conv_dim(), Hv = mc.lin_v_heads;
            auto* gd = static_cast<Qw4GdnBatchSlot*>(sc.gdn_slots.host_ptr);
            for (uint32_t l = 0; l < mc.num_layers; ++l) {
                const LayerWeights& L = w->layers[l];
                if (L.full) continue;
                for (uint32_t b = 0; b < B; ++b) {
                    const Qwen4SlotState& st = *bs[b].st;
                    Qw4GdnBatchSlot& d = gd[size_t(L.sub) * kMaxDecodeBatch + b];
                    d.qkv = sc.conv_out.gpu_addr + uint64_t(b) * C * 2u;
                    d.beta = sc.beta.gpu_addr + uint64_t(b) * Hv * 4u;
                    d.g = sc.g.gpu_addr + uint64_t(b) * Hv * 4u;
                    d.state_in = st.gdn_state[st.gdn_cur].gpu_addr + uint64_t(L.sub) * ss;
                    d.state_out = d.state_in; // in place (same as the R = 1 path)
                    d.out = sc.gout.gpu_addr + uint64_t(b) * Hv * 128u * 2u;
                }
            }
        }
        if (mc.num_full() > 0) {
            auto* ad = static_cast<Qw4AttnSlot*>(sc.attn_slots.host_ptr);
            for (uint32_t b = 0; b < B; ++b) {
                ad[b].page_table = bs[b].kv->full_page_table_gpu.gpu_addr;
                ad[b].sel = sc.sel.gpu_addr + uint64_t(b) * bg * 4u;
                ad[b].sel_count = sc.sel_count.gpu_addr + uint64_t(b) * 4u;
                ad[b].t = bs[b].pos;
                ad[b].sparse = (bs[b].pos + 1u) / QW4_QSA_RATIO > bg ? 1u : 0u;
            }
        }
        if (!no_m4_batch_conv) {
            // M4 batched conv / KV append descriptors (same views as the per-slot M3 calls).
            if (mc.num_gdn() > 0) {
                const uint64_t C = mc.gdn_conv_dim(), cs = uint64_t(3) * C * 2u;
                const uint64_t sbs = uint64_t(mc.lin_v_heads) * 128u * 128u * 4u, Hv = mc.lin_v_heads;
                auto* gcd = static_cast<Qw4GdnConvBatchSlot*>(sc.gdn_conv_slots.host_ptr);
                auto* gcr = static_cast<Qw4GdnConvBatchGatesSlot*>(sc.gdn_conv_rec_slots.host_ptr);
                for (uint32_t l = 0; l < mc.num_layers; ++l) {
                    const LayerWeights& L = w->layers[l];
                    if (L.full) continue;
                    for (uint32_t b = 0; b < B; ++b) {
                        const Qwen4SlotState& st = *bs[b].st;
                        Qw4GdnConvBatchSlot& d = gcd[size_t(L.sub) * kMaxDecodeBatch + b];
                        d.mixed = sc.mixed.gpu_addr + uint64_t(b) * C * 2u;
                        d.state_in = st.gdn_conv[st.conv_cur].gpu_addr + uint64_t(L.sub) * cs;
                        d.y = sc.conv_out.gpu_addr + uint64_t(b) * C * 2u;
                        d.state_out = st.gdn_conv[st.conv_cur ^ 1u].gpu_addr + uint64_t(L.sub) * cs;

                        Qw4GdnConvBatchGatesSlot& dr = gcr[size_t(L.sub) * kMaxDecodeBatch + b];
                        dr.mixed = d.mixed;
                        dr.conv_state_in = d.state_in;
                        dr.conv_state_out = d.state_out;
                        dr.state_in = st.gdn_state[st.gdn_cur].gpu_addr + uint64_t(L.sub) * sbs;
                        dr.state_out = dr.state_in;
                        dr.out = sc.gout.gpu_addr + uint64_t(b) * Hv * 128u * 2u;
                    }
                }
            }
            if (mc.ple.present) {
                auto* pcd = static_cast<Qw4PleConvBatchSlot*>(sc.ple_conv_slots.host_ptr);
                for (uint32_t b = 0; b < B; ++b) {
                    const Qwen4SlotState& st = *bs[b].st;
                    const uint64_t ro = uint64_t(b) * W * 2u;
                    Qw4PleConvBatchSlot& d = pcd[b];
                    d.gn = sc.ple_gn.gpu_addr + ro;
                    d.ring_in = st.ple_ring[st.ple_cur].gpu_addr;
                    d.g = sc.ple_g.gpu_addr + ro;
                    d.x = sc.X.gpu_addr + ro;
                    d.ring_out = st.ple_ring[st.ple_cur ^ 1u].gpu_addr;
                    d.ple_out = 0;
                }
            }
            if (mc.num_full() > 0) {
                const uint64_t kvr = uint64_t(mc.num_kv_heads) * mc.head_dim * 2u;
                auto* kvd = static_cast<Qw4KvAppendBatchSlot*>(sc.kv_append_slots.host_ptr);
                for (uint32_t fl = 0; fl < mc.num_full(); ++fl) {
                    for (uint32_t b = 0; b < B; ++b) {
                        Qw4KvAppendBatchSlot& d = kvd[size_t(fl) * kMaxDecodeBatch + b];
                        d.k = sc.kn.gpu_addr + uint64_t(b) * kvr;
                        d.v = sc.v.gpu_addr + uint64_t(b) * kvr;
                        d.page_table = bs[b].kv->full_page_table_gpu.gpu_addr;
                        d.pos0 = bs[b].pos;
                        d.rows = 1u;
                    }
                }
            }
            c_batch_conv.fetch_add(1, std::memory_order_relaxed);
        }
        if (batch_qsa()) {
            // M5 batched QSA key maintenance descriptors (same views as the per-slot qsa_compress / tail commit).
            const uint64_t qk_row = uint64_t(mc.idx_heads + 1u) * 128u * 2u, koff = uint64_t(mc.idx_heads) * 128u * 2u;
            const uint64_t tb = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
            auto* qd = static_cast<Qw4QsaBatchSlot*>(sc.qsa_slots.host_ptr);
            for (uint32_t fl = 0; fl < mc.num_full(); ++fl) {
                for (uint32_t b = 0; b < B; ++b) {
                    const Qwen4SlotState& st = *bs[b].st;
                    Qw4QsaBatchSlot& d = qd[size_t(fl) * kMaxDecodeBatch + b];
                    d.k_rows = sc.qk.gpu_addr + uint64_t(b) * qk_row + koff;
                    d.tail = st.qsa_tail.gpu_addr + uint64_t(fl) * tb;
                    d.pool = st.qsa_keys[fl].gpu_addr;
                    d.pos0 = bs[b].pos;
                    d.rows = 1u;
                    d.pos_offset = 0u;
                    d._pad0 = 0u;
                }
            }
            c_batched_qsa.fetch_add(1, std::memory_order_relaxed);
        }
        BufferView E{};
        double ple_ms = 0.0;
        if (mc.ple.present) {
            const auto tp0 = Clock::now();
            const uint32_t si = next_ple_stage();
            E = sc.ple_e[si].view();
            if (B >= kPleBatchMinRows && !no_p6i_ple_batch && !no_m5_ple_opt && pool_ready()) {
                // P6i: every slot's n-gram row ids first (own ctx, one token each; row b at b * QW4_PLE_HEADS), then
                // ONE pool job dequantises the B rows in parallel (row-independent == the serial per-slot gathers).
                const auto tp = Clock::now();
                uint32_t* rid = ple_row_ids[si].data();
                for (uint32_t b = 0; b < B; ++b) {
                    ple_ngram_row_ids_cpu(&ds[b].in_tok, 1u, bs[b].st->ple_ctx, mc.eos_id, w->ple.consts,
                                          rid + size_t(b) * QW4_PLE_HEADS);
                }
                pool_submit(rid, B, static_cast<uint16_t*>(sc.ple_e[si].host_ptr), 1u);
                const bool ple_ok = pool_wait(nullptr);
                add_ple_ns(tp, Clock::now());
                if (!ple_ok) return Status::Err(ErrorCode::FormatError, "qwen4 PLE row id out of range");
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    Q4_TRY(ple_gather_rows(&ds[b].in_tok, 1, bs[b].st->ple_ctx, ple_row_ids[si].data(),
                                           static_cast<uint16_t*>(sc.ple_e[si].host_ptr) + size_t(b) * mc.ple.embed_dim));
                }
            }
            ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        }
        // Token pick per slot: GPU argmax (greedy), GPU Gumbel sampler (T > 0, no filters) or CPU filter + sampler.
        bool any_greedy = false;
        bool cpu_pick[kMaxDecodeBatch] = {};
        bool gpu_sample[kMaxDecodeBatch] = {};
        for (uint32_t b = 0; b < B; ++b) {
            const SamplingParams* sp = ds[b].sp;
            if (sp != nullptr && needs_cpu_pick(*sp)) {
                cpu_pick[b] = true;
            } else if (sp != nullptr && sp->temperature > 0.0f) {
                gpu_sample[b] = true;
            } else {
                any_greedy = true;
            }
        }
        bool all_greedy = true;
        for (uint32_t b = 0; b < B; ++b) all_greedy = all_greedy && !cpu_pick[b] && !gpu_sample[b];
        const bool use_screen = screen && B == 1 && any_greedy && logits_out == nullptr && screen_allowed();
        // M5: B >= 2 all-greedy frames take the exact batched HeadScreen (one FP8 weight pass for every row).
        const bool use_bscreen = screen && B >= 2 && all_greedy && logits_out == nullptr && !no_m5_batch_screen &&
                                 !dq_screen_ok && screen_allowed() && B <= k.opts().m5_batch_screen_hi;

        const auto t_frame_begin = Clock::now();
        const std::string pkey = "dec_" + std::to_string(B);
        ProfScope pscope(this, pkey);
        Q4_TRY(stream->begin_frame());
        Fwd f{};
        f.mode = Mode::Batch; f.rows = B; f.bs = bs; f.positions = sc.pos.view();
        f.taps = p6_taps_on() && p6_df_warm;  // DF_WARM: the drafter stays warm through plain steps too
        f.capture_pre_mixer = f.taps && tap_pre_mixer;
        // P6i: BM=16 NAX tile for the DynamoQ dense projections of B >= 6 slots. Off (rows-exact GEMV, 0-bit == B = 1)
        // under strict_rows_exact, DYNAMO_NO_P6I_BATCH_NAX, DYNAMO_NO_P6C_DQ_SHARED_ROT / DYNAMO_P6_A8_PREFILL.
        f.batch_nax = dynamoq && !no_nax && !no_p6i_batch_nax && !dq.opts().strict_rows_exact && dq.opts().nax &&
                      dq.opts().p6f_dq_nax_bm16 && !no_dq_shared_rot && !dq.opts().a8_prefill && B >= 6u;
        // P6j opt-in (DYNAMO_P6J_FP8_BATCH_NAX=1): default OFF after live 35B FP8 c=16 ABBA lost -4.22% to BF16 GEMV.
        f.fp8_batch_nax = !dynamoq && !w->fitq && !no_nax && p6j_fp8_batch_nax && !dq.opts().strict_rows_exact &&
                          nax_ready && B >= 12u;
        Q4_TRY(encode_trunk(f, E));
        if (f.taps) {
            for (uint32_t b = 0; b < B; ++b) Q4_TRY(p6_ingest(bs[b].st, b, 1, bs[b].pos));
            barrier();
        }
        const bool mixer_batch_nax = f.fp8_batch_nax || (f.batch_nax && B >= hc_batch_min() && nax_ready &&
                                                         !no_p6l_hc_batch_nax);
        const bool mixer_hc_nax = mixer_batch_nax && !no_m4_nax_all;
        const NaxDenseTile mixer_dt = mixer_batch_nax ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64;
        Q4_TRY(hc_read(w->mixer, 0, B, false, sc.h.view(), mixer_hc_nax, nullptr, 0, mixer_dt));
        barrier();
        Q4_TRY(prof_split("mixer"));
        if (use_screen) {
            Q4_TRY(single_screen(sc.h.view(), sc.logits.view(), sc.am_ids.view(), sc.am_vals.view()));
        } else if (use_bscreen) {
            Q4_TRY(batch_screen(B));
        } else if (all_greedy && logits_out == nullptr && can_dq_lm_head_argmax(B)) {
            Q4_TRY(head_argmax_greedy(sc.h.view(), B));
        } else if (all_greedy && logits_out == nullptr && f.batch_nax && can_dq_nax_lm_head_argmax(B)) {
            Q4_TRY(head_nax_argmax_greedy(sc.h.view(), B));
        } else {
            if (f.batch_nax && !no_p6j_batch_lm_nax && w->dq_lm_head.valid()) {
                fq_reset();
                Q4_TRY(dq_linear(true, sc.h.view(), w->dq_lm_head, sc.logits.view(), B, false, /*out_f32=*/true,
                                 /*batch_nax=*/true));
                fq_reset();
            } else {
                Q4_TRY(head_logits(sc.h.view(), sc.logits.view(), B));
            }
            barrier();
            if (any_greedy) {
                ArgmaxArgs am{};
                am.logits = sc.logits.view(); am.ids = sc.am_ids.view(); am.vals = sc.am_vals.view(); am.rows = B;
                am.vocab = V;
                Q4_TRY(k.argmax(*stream, am));
                barrier();
            }
            for (uint32_t b = 0; b < B; ++b) {
                if (!gpu_sample[b]) continue;
                SampleArgs sa{};
                sa.logits = sc.logits.view(uint64_t(b) * V * 4u, uint64_t(V) * 4u);
                sa.ids = sc.am_ids.view(uint64_t(b) * 4u, 4u); sa.rows = 1; sa.vocab = V; sa.seed = ds[b].seed;
                sa.pos0 = bs[b].pos; sa.temperature = ds[b].sp->temperature;
                Q4_TRY(k.sample(*stream, sa));
            }
        }
        Q4_TRY(prof_finish_frame("lm_head", pkey, t_frame_begin, ple_ms));
        if (logits_out != nullptr) {
            const float* l = static_cast<const float*>(sc.logits.host_ptr);
            logits_out->assign(l, l + size_t(B) * V); // [B, V] (before any CPU filter edits a row)
        }
        for (uint32_t b = 0; b < B; ++b) {
            Qwen4SlotState& st = *bs[b].st;
            bs[b].kv->seq_len = bs[b].pos + 1u;
            if (mc.num_gdn() > 0) st.conv_cur ^= 1u;
            if (mc.ple.present) st.ple_cur ^= 1u;
            advance_ple_ctx(st, &ds[b].in_tok, 1);
            st.mtp_ready = false; // the trunk advanced without the MTP layer: spec stays off for this sequence
            st.cached_mtp_valid = false;
            st.cached_df_valid = false;
            nd16_cache(&st).valid = false;
            if (!cpu_pick[b]) ds[b].out_tok = static_cast<const int32_t*>(sc.am_ids.host_ptr)[b];
        }
        for (uint32_t b = 0; b < B; ++b) {
            if (cpu_pick[b]) Q4_TRY(pick_cpu(*ds[b].sp, ds[b].seed, bs[b].pos, b, &ds[b].out_tok));
        }
        uint32_t seen = max_batch_seen.load(std::memory_order_relaxed);
        while (B > seen && !max_batch_seen.compare_exchange_weak(seen, B)) {
        }
        return Status::Ok();
    }

    // =========================================================================================================
    // MTP speculative decoding (B == 1): draft chain (k MTP steps) -> R = k + 1 verify rows -> commit-by-replay.
    // Invariant between steps (st->mtp_ready): MTP KV rows [0, S - 1) committed, mtp_last_x = X[S - 1], where
    // S = seq_len and t0 (the last emitted token) is not yet in the trunk.
    // =========================================================================================================
    bool spec_feasible(const SequenceKVState& kv, const Qwen4SlotState& st, const SamplingParams* sp) const {
        if (!mtp_active || !rt_spec.load(std::memory_order_relaxed) || !st.with_mtp || !st.mtp_ready) return false;
        if (kv.seq_len == 0 || kv.seq_len + 2u > cfg.max_model_len) return false;
        if (sp == nullptr) return true;
        // T > 0 speculation (exact Mode B) only when sampled_spec is enabled; filters / bias need the CPU pick.
        return !needs_cpu_pick(*sp) && (sp->temperature <= 0.0f || cfg.spec.sampled_spec);
    }

    struct SpecOut {
        std::vector<int32_t> toks;      // emitted tokens (accepted drafts + correction / bonus)
        uint32_t             k = 0;     // drafts proposed
        uint32_t             accepted = 0;
    };

    // =========================================================================================================
    // P6 Phase B: external-draft verify (Tier-0 suffix drafts, DFlash2 drafts) — spec §2.4.4-§2.4.5 / §2.5
    // =========================================================================================================
    // Feasible when a P6 tier is configured, the runtime spec flag is on and the same sampling rules as MTP hold
    // (T > 0 needs sampled_spec; CPU-only filters / bias keep the plain path).
    bool p6_feasible(const SequenceKVState& kv, const SamplingParams* sp) const {
        if (!p6_spec_active() || !rt_spec.load(std::memory_order_relaxed)) return false;
        if (kv.seq_len == 0 || kv.seq_len + 2u > cfg.max_model_len) return false;
        if (sp == nullptr) return true;
        return !needs_cpu_pick(*sp) && (sp->temperature <= 0.0f || cfg.spec.sampled_spec);
    }

    std::vector<float> p6_prows;      // CPU Mode B target probabilities [Rv, V] (exec_mu)
    std::vector<float> p6_scratch;    // Mode B residual scratch [V]

    // One verify of `kk` external drafts at S = seq_len with last emitted token t0:
    //   verify frame (trunk rows [t0, d1..dk], Mode::Verify into the ping-pong halves + replay tape) ->
    //   T = 0: greedy longest-prefix accept + correction / bonus (lowest-id argmax);
    //   T > 0: exact Mode B on the CPU against q (PointMass suffix drafts, Sparse 16-candidate DFlash2 drafts) ->
    //   commit frame: replay m rows (GDN state / conv rings / PLE ring / QSA tails) == the MTP commit minus MTP rows,
    //   plus (SuffixMtp) the MTP rows S-1..S+m-2 the skipped MTP draft frame would have produced.
    // `q` may be null at T = 0. Missing sparse candidate probs at T > 0 -> Unsupported (never approximated).
    // `ingest`: capture the verify rows' AttnNext taps and let the DFlash2 ring ingest the m committed rows in the
    // commit frame (the drafter's own verifies always; other tiers with DF_WARM).
    //
    // P6i fused Commit + Ingest + Next-DFlash2-Draft (`fz` != nullptr, only from p6_dflash2_step): the commit frame
    // that ingests the m committed rows into the drafter ring also runs the NEXT step's drafter block + target top-16
    // (block rows S+m.. are scratch until the next ingest overwrites them; kv_len / valid_pos_lo stay exactly as the
    // unfused Frame 1 would find them) and caches the top-16 on the slot: the next DFlash2 step then skips its draft
    // frame (3 GPU syncs per step -> 2). Greedy only; any other step on the slot clears the cache.
    struct SpecFuse;
    // `restore_mtail` (P6Q Tree-MTP): MTP drafting ran in this step's draft frames and overwrote MTP QSA tail slots; the
    // committed tail [0, S - 1) saved in sc.mtail_keep is restored before the commit frame's MTP rows S - 1...
    Status p6_verify_step(SequenceKVState* kv, Qwen4SlotState* st, int32_t t0, const SamplingParams* sp, uint64_t seed,
                          const int32_t* drafts, uint32_t kk, const DraftQ* q, SpecOut* out, bool ingest,
                          std::vector<float>* dbg_logits = nullptr, const SpecFuse* fz = nullptr,
                          bool restore_mtail = false) {
        out->toks.clear();
        const uint32_t S = kv->seq_len, Rv = kk + 1u, fm = mc.num_full();
        const bool greedy = sp == nullptr || sp->temperature <= 0.0f;
        Q4_TRY(check_ids(&t0, 1));
        if (kk < 1 || kk > kMaxSpecK || S == 0 || S + Rv > cfg.max_model_len) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad P6 verify step");
        }
        if (!greedy) {
            if (q == nullptr) return Status::Err(ErrorCode::Unsupported, "qwen4: T > 0 verify needs draft distributions");
            for (uint32_t j = 0; j < kk; ++j) {
                if (q[j].kind == DraftQ::Kind::Sparse && (q[j].cand_ids == nullptr || q[j].cand_probs == nullptr)) {
                    return Status::Err(ErrorCode::Unsupported,
                                       "qwen4: DFlash2 T > 0 requires the 16 retained candidate probabilities");
                }
            }
        }
        st->cached_mtp_valid = false;
        st->cached_df_valid = false;  // consumed by p6_dflash2_step (or stale): this verify rewrites the drafter ring rows >= S
        nd16_cache(st).valid = false;
        Q4_TRY(ensure_cap(*kv, S + Rv, S - 1u));
        refresh_kv_views(*kv);
        auto* ids = static_cast<int32_t*>(sc.ids.host_ptr);
        ids[0] = t0;
        for (uint32_t j = 1; j <= kk; ++j) ids[j] = drafts[j - 1u];
        Q4_TRY(check_ids(ids, Rv));
        set_positions(sc.pos, 0, Rv, S);
        BufferView E{};
        double ple_ms = 0.0;
        if (mc.ple.present) {
            const auto tp0 = Clock::now();
            const uint32_t si = next_ple_stage();
            E = sc.ple_e[si].view();
            Q4_TRY(ple_gather_rows(ids, Rv, st->ple_ctx, ple_row_ids[si].data(),
                                   static_cast<uint16_t*>(sc.ple_e[si].host_ptr)));
            ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        }
        const bool vscr = greedy && !no_m5_batch_screen && !dq_screen_ok && screen_allowed() && Rv >= 2u &&
                          Rv <= k.opts().m5_batch_screen_hi && dbg_logits == nullptr;
        const auto t_ver_begin = Clock::now();
        const std::string vkey = (p6_nd16_ready() ? "nd16_ver_" : "ver_") + std::to_string(Rv);
        ProfScope pscope_v(this, vkey);
        Q4_TRY(stream->begin_frame());
        Fwd f{};
        f.mode = Mode::Verify; f.rows = Rv; f.kv = kv; f.st = st; f.pos0 = S; f.positions = sc.pos.view();
        f.taps = ingest && p6_taps_on();
        f.capture_pre_mixer = f.taps && tap_pre_mixer;
        f.batch_nax = p6q_fast_verify_on(Rv);  // P6Q Fast-Verify (DynamoQ, !strict_rows_exact, R >= 6)
        p6q_fv_begin(f.batch_nax);
        Q4_TRY(encode_trunk(f, E));
        {
            const bool mn = verify_mixer_nax(f.batch_nax, Rv);
            Q4_TRY(hc_read(w->mixer, 0, Rv, false, sc.h.view(), mn, nullptr, 0,
                           mn ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64));
        }
        barrier();
        Q4_TRY(prof_split("mixer"));
        if (vscr) {
            Q4_TRY(batch_screen(Rv));
        } else if (greedy && dbg_logits == nullptr && can_dq_lm_head_argmax(Rv)) {
            Q4_TRY(head_argmax_greedy(sc.h.view(), Rv));
        } else if (greedy && dbg_logits == nullptr && f.batch_nax && can_dq_nax_lm_head_argmax(Rv)) {
            Q4_TRY(head_nax_argmax_greedy(sc.h.view(), Rv));
        } else {
            Q4_TRY(verify_head_logits(f.batch_nax, sc.h.view(), sc.logits.view(), Rv));
            barrier();
            if (greedy) {
                ArgmaxArgs am{};
                am.logits = sc.logits.view(); am.ids = sc.am_ids.view(); am.vals = sc.am_vals.view(); am.rows = Rv;
                am.vocab = V;
                Q4_TRY(k.argmax(*stream, am));
            }
        }
        p6q_fv_end();
        Q4_TRY(prof_finish_frame("lm_head", vkey, t_ver_begin, ple_ms));
        uint32_t m = 0;
        if (greedy) {
            const auto* am = static_cast<const int32_t*>(sc.am_ids.host_ptr);
            uint32_t a = 0;
            while (a < kk && ids[a + 1u] == am[a]) ++a;
            for (uint32_t i = 0; i < a; ++i) out->toks.push_back(ids[i + 1u]);
            out->toks.push_back(am[a]);
            m = a + 1u;
        } else {
            p6_prows.resize(size_t(Rv) * V);
            const float* l = static_cast<const float*>(sc.logits.host_ptr);
            std::vector<float> row(V);
            for (uint32_t r = 0; r < Rv; ++r) {
                std::memcpy(row.data(), l + size_t(r) * V, size_t(V) * 4u);
                target_probs_from_logits(row.data(), V, *sp, &filt, p6_prows.data() + size_t(r) * V);
            }
            ModeBOutcome mo{};
            Q4_TRY(mode_b_verify(p6_prows.data(), V, ids + 1, kk, q, seed, S, &p6_scratch, &mo));
            m = std::clamp<uint32_t>(mo.count, 1u, Rv);
            for (uint32_t i = 0; i < m; ++i) out->toks.push_back(mo.tokens[i]);
        }
        Q4_TRY(check_ids(out->toks.data(), static_cast<uint32_t>(out->toks.size())));
        if (dbg_logits != nullptr) {
            const float* l = static_cast<const float*>(sc.logits.host_ptr);
            dbg_logits->insert(dbg_logits->end(), l, l + size_t(m) * V);
        }

        // ---- commit frame (identical replay / ring / tail commits to spec_step) ----------------------------------
        // MTP rows only while the MTP invariant holds (a plain trunk step clears mtp_ready for good).
        const bool with_mtp = mtp_active && st->with_mtp && st->mtp_ready;
        auto* mi = static_cast<int32_t*>(sc.mids.host_ptr);
        if (with_mtp) {
            // MTP rows S-1..S+m-2 pair X[S-1] (mtp_last_x), X[S].. with tokens t0, d1..d_{m-1} (RoPE S..).
            for (uint32_t j = 0; j < m; ++j) mi[j] = ids[j];
            set_positions(sc.mpos, 0, m, S);
        }
        // P6i: will the caller run another DFlash2 / ND16 step, and with which k?
        const uint32_t S_next = S + m;
        uint32_t df_next_k = 0;
        bool df_fuse = fz != nullptr && !no_p6i_df_fuse && !no_p6b_df_opt && greedy && f.taps && df != nullptr &&
                       !p6_nd16_ready() && p6_spec_active() && rt_spec.load(std::memory_order_relaxed) &&
                       sc.df_t16_val.valid() && S_next + 2u <= cfg.max_model_len && !spec_finishes(*fz, out->toks);
        if (df_fuse) {
            const uint32_t room = std::min<uint32_t>(kmax, cfg.max_model_len - S_next - 1u);
            df_next_k = std::min<uint32_t>(room, df->config().block_size - 1u);
            df_fuse = df_next_k >= 1u;
        }
        const bool nd16_fuse = nd16 != nullptr && f.taps && p6_nd16_ready() && greedy && fz != nullptr &&
                               !no_p6s_nd16_fuse && rt_spec.load(std::memory_order_relaxed) &&
                               !spec_finishes(*fz, out->toks) && S_next + 2u <= cfg.max_model_len &&
                               nd16->config().block_size >= 2u && nd16->config().block_size <= kMaxTreeRows;
        if (df_fuse) {
            // Next step's block ids [t_last, MASK x k]; written before the frame opens (host staging, read by the GPU).
            auto* di = static_cast<int32_t*>(sc.df_ids.host_ptr);
            di[0] = out->toks.back();
            for (uint32_t j = 1; j <= df_next_k; ++j) di[j] = df->config().mask_token_id;
        }
        uint32_t nd16_carry_rows = 0;
        if (!df_fuse && nd16_fuse) {
            const uint32_t B_nd = nd16->config().block_size;
            auto* di = static_cast<int32_t*>(sc.df_ids.host_ptr);
            di[0] = out->toks.back();
            for (uint32_t j = 1; j < B_nd; ++j) di[j] = nd16->config().mask_token_id;
            // P6T Prediction Carry rows of the next block (host staging before the frame opens).
            nd16_carry_rows = nd16_stage_carry(nd16_cache(st), S, m);
        }
        const auto t_com_begin = Clock::now();
        const std::string ckey = p6_nd16_ready() ? "nd16_commit" : (p6_dflash2_ready() ? "df_commit" : "p6_commit");
        ProfScope pscope_c(this, ckey);
        Q4_TRY(stream->begin_frame());
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim(), ih = mc.idx_heads;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv), qk_w = (ih + 1u) * 128u;
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        if (!no_m5_replay_all) {
            if (fm > 0) {
                QsaTailCommitAllArgs ta{};
                ta.k_rows = sc.ikeep.view(uint64_t(ih) * 128u * 2u); ta.tail = st->qsa_tail.view();
                ta.layers = fm; ta.k_layer_stride = verify_keep_rows() * qk_w * 2u;
                ta.tail_layer_stride = QW4_QSA_RATIO * QW4_QSA_DIM * 2u; ta.pos0 = S; ta.accepted = m; ta.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit_all(*stream, ta));
            }
            if (mc.num_gdn() > 0 && m < Rv) {
                GdnReplayAllArgs ra{};
                ra.tape = st->gdn_tape.view(); ra.state_in = st->gdn_state[st->gdn_cur].view();
                ra.state_out = st->gdn_state[st->gdn_cur ^ 1u].view(); ra.layers = mc.num_gdn();
                ra.tape_layer_stride = gdn_tape_rows() * trb; ra.state_layer_stride = static_cast<uint32_t>(ss);
                ra.accepted = m; ra.hv = Hv; ra.hk = Hk; ra.tape_row_bytes = trb;
                Q4_TRY(k.gdn_replay_all(*stream, ra));
                RingCommitAllArgs rc{};
                rc.old_state = st->gdn_conv[st->conv_cur].view(); rc.rows = st->gdn_tape.view();
                rc.new_state = st->gdn_conv[st->conv_cur ^ 1u].view(); rc.layers = mc.num_gdn();
                rc.state_layer_stride = static_cast<uint32_t>(cs); rc.rows_layer_stride = gdn_tape_rows() * trb;
                rc.lags = 3; rc.channels = C; rc.accepted = m; rc.src_row_bytes = trb;
                rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.ring_commit_all(*stream, rc));
            }
        }
        for (uint32_t l = 0; l < mc.num_layers && no_m5_replay_all; ++l) {
            const LayerWeights& L = w->layers[l];
            if (L.full) {
                QsaTailCommitArgs tc{};
                tc.k_rows = sc.ikeep.view(uint64_t(L.sub) * verify_keep_rows() * qk_w * 2u + uint64_t(ih) * 128u * 2u);
                tc.tail = tail_view(*st, L.sub); tc.pos0 = S; tc.accepted = m; tc.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit(*stream, tc));
            } else if (m < Rv) {
                GdnReplayArgs ra{};
                ra.tape = tape_view(*st, L.sub); ra.state_in = st->gdn_state[st->gdn_cur].view(L.sub * ss, ss);
                ra.state_out = st->gdn_state[st->gdn_cur ^ 1u].view(L.sub * ss, ss); ra.accepted = m; ra.hv = Hv;
                ra.hk = Hk; ra.tape_row_bytes = trb;
                Q4_TRY(k.gdn_replay(*stream, ra));
                RingCommitArgs rc{};
                rc.old_state = st->gdn_conv[st->conv_cur].view(L.sub * cs, cs); rc.rows = tape_view(*st, L.sub);
                rc.new_state = st->gdn_conv[st->conv_cur ^ 1u].view(L.sub * cs, cs); rc.lags = 3; rc.channels = C;
                rc.accepted = m; rc.src_row_bytes = trb; rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.ring_commit(*stream, rc));
            }
        }
        if (mc.ple.present && m < Rv) {
            RingCommitArgs rc{};
            rc.old_state = st->ple_ring[st->ple_cur].view(); rc.rows = sc.ple_gn.view();
            rc.new_state = st->ple_ring[st->ple_cur ^ 1u].view(); rc.lags = QW4_PLE_CONV_LAGS; rc.channels = W;
            rc.accepted = m; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0;
            Q4_TRY(k.ring_commit(*stream, rc));
        }
        if (f.taps) {
            // DFlash2 / NAX-Draft-16 rollback-by-overwrite: ring rows S..S+m-1 take the m committed rows' taps.
            if (df != nullptr) df->rollback(state_index(st), S);
            Q4_TRY(p6_ingest(st, 0, m, S));
        }
        if (with_mtp) {
            barrier();
            if (restore_mtail) {
                encode_small_copy(sc.mtail_keep.view(), tail_view(*st, fm), uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u,
                                  /*pre_barrier=*/false);
            }
            MtpReq r{};
            r.kv = kv; r.st = st; r.c0 = S - 1u; r.n = m; r.from_last_x = true; r.x_row0 = 0;
            r.save_row = static_cast<int32_t>(m - 1u); r.ids = sc.mids.view(); r.positions = sc.mpos.view();
            r.mode = Mode::Decode;
            Q4_TRY(encode_mtp(r));
        }
        bool df_fused = false;
        if (df_fuse) {
            // The ingest above left the ring at kv_len = S_next (>= the anchor) with valid_pos_lo <= S_next, i.e. the
            // state p6_dflash2_step's cold-ring check requires; anything else takes the unfused path.
            const uint32_t dslot = state_index(st);
            if (df->kv_len(dslot) >= S_next && df->valid_pos_lo(dslot) <= S_next) {
                barrier();  // after the MTP layer / ingest: the draft head shares the rotation + logits scratch
                Q4_TRY(p6_df_draft_ops(dslot, S_next, df_next_k));
                df_fused = true;
            }
        }
        bool nd16_fused = false;
        if (nd16_fuse) {
            const uint32_t dslot = state_index(st);
            const uint32_t B_nd = nd16->config().block_size;
            if (nd16->slot_kv_len(dslot) >= S_next && nd16->slot_valid_pos_lo(dslot) <= S_next) {
                barrier();
                Q4_TRY(nd16_encode_x0(out->toks.back(), nd16_carry_rows));
                barrier(StageBarrier::DispatchToBlit);
                Q4_TRY(nd16->encode_block(*stream, dslot, nd16->x0_scratch(), S_next, B_nd, nullptr, nullptr,
                                          /*fused_shortlist_top2=*/!nd16->shortlist_topk_enabled(),
                                          /*use_a8=*/true));
                nd16_fused = true;
            }
        }
        Q4_TRY(prof_finish_frame("p6_commit_tail", ckey, t_com_begin, 0.0));
        kv->seq_len = S + m;
        if (mc.num_gdn() > 0) {
            st->gdn_cur ^= 1u;
            st->conv_cur ^= 1u;
        }
        if (mc.ple.present) st->ple_cur ^= 1u;
        advance_ple_ctx(*st, ids, m);
        if (with_mtp) st->mtp_ready = true;
        if (df_fused) {
            st->cached_df_valid = true;
            st->cached_df_S = S_next;
            st->cached_df_t0 = out->toks.back();
            st->cached_df_k = df_next_k;
            std::memcpy(st->cached_df_val.data(), sc.df_t16_val.host_ptr, size_t(df_next_k) * kDfTopK * sizeof(float));
            std::memcpy(st->cached_df_id.data(), sc.df_t16_id.host_ptr, size_t(df_next_k) * kDfTopK * sizeof(int32_t));
            c_fused.fetch_add(1, std::memory_order_relaxed);
        }
        if (nd16_fused) {
            Nd16SlotCache& nc = nd16_cache(st);
            nd16_capture_draft(nc);
            nc.S = S_next;
            nc.t0 = out->toks.back();
            nc.valid = true;
            c_fused.fetch_add(1, std::memory_order_relaxed);
        }
        out->k = kk;
        out->accepted = m - 1u;
        return Status::Ok();
    }

    CascadeConfig p6_cascade_config() const {
        CascadeConfig cc{};
        if (mc.im_end_id >= 0) cc.stop_ids.push_back(mc.im_end_id);
        if (mc.eos_id >= 0 && mc.eos_id != mc.im_end_id) cc.stop_ids.push_back(mc.eos_id);
        return cc;
    }

    // Phase D Stage D-3: R <= 16 branched/linear verify for NAX-Draft-16 (T = 0 greedy & T > 0 Mode B RRS).
    // Delegates unbranched greedy R <= 8 to p6_verify_step (identical M5 path); handles branched <=16 or 9..16 or T > 0
    // through tree16 verify/replay/compaction kernels.
    // P6Q Tree-MTP reuses this verify (Pitfalls (i)/(ii)): every trunk kernel of the frame takes plan.parent[] (PLE
    // n-gram (prev2, prev1, tok) from the ancestor chain, PLE / GDN conv over ancestor rows, GDN recurrence from the
    // parent's state, QSA compress / score / attention over the ancestor mask), and the commit frame replays ONLY the
    // accepted root path (chain) from gdn_state[cur] into gdn_state[cur ^ 1] (or flips when it is the trunk leaf).
    // `restore_mtail`: see p6_verify_step (MTP drafting overwrote the MTP QSA tail).
    Status p6_verify_tree16_step(SequenceKVState* kv, Qwen4SlotState* st, const TreePlan& plan,
                                 const SamplingParams* sp, uint64_t seed, const DraftQ* q_nodes, SpecOut* out,
                                 std::vector<float>* dbg_logits = nullptr, bool restore_mtail = false,
                                 const SpecFuse* fz = nullptr) {
        Q4_TRY(validate_tree_plan(plan));
        const uint32_t Rv = plan.R, kk = Rv - 1u;
        const bool greedy = sp == nullptr || sp->temperature <= 0.0f;
        if (plan.is_tree == 0u && Rv <= QW4_MAX_ROWS && greedy) {
            int32_t lin[kMaxTreeRows] = {};
            for (uint32_t i = 0; i < kk; ++i) lin[i] = plan.token_ids[i + 1u];
            return p6_verify_step(kv, st, plan.token_ids[0], nullptr, 0, lin, kk, nullptr, out, /*ingest=*/true,
                                  dbg_logits, fz, restore_mtail);
        }
        out->toks.clear();
        const uint32_t S = kv->seq_len, fm = mc.num_full();
        Q4_TRY(check_ids(plan.token_ids, Rv));
        uint32_t max_depth = 0;
        for (uint32_t r = 0; r < Rv; ++r) max_depth = std::max(max_depth, plan.depth[r]);
        if (kk < 1 || Rv > kMaxTreeRows || S == 0 || S + max_depth + 1u > cfg.max_model_len) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad tree16 verify step");
        }
        if (!k.tree16_ready()) {
            return Status::Err(ErrorCode::Unsupported, "qwen4: tree16 kernels not initialised");
        }
        if (!greedy && q_nodes == nullptr) {
            return Status::Err(ErrorCode::Unsupported, "qwen4: tree16 T > 0 requires draft distributions");
        }
        st->cached_mtp_valid = false;
        st->cached_df_valid = false;
        nd16_cache(st).valid = false;
        Q4_TRY(ensure_cap(*kv, S + max_depth + 1u, S - 1u));
        refresh_kv_views(*kv);
        auto* ids = static_cast<int32_t*>(sc.ids.host_ptr);
        for (uint32_t r = 0; r < Rv; ++r) ids[r] = plan.token_ids[r];
        set_positions_tree(sc.pos, plan, S);
        set_tree_attn_slots(*kv, plan, S);
        BufferView E{};
        double ple_ms = 0.0;
        if (mc.ple.present) {
            const auto tp0 = Clock::now();
            const uint32_t si = next_ple_stage();
            E = sc.ple_e[si].view();
            Q4_TRY(ple_gather_rows_tree(plan, st->ple_ctx, ple_row_ids[si].data(),
                                        static_cast<uint16_t*>(sc.ple_e[si].host_ptr)));
            ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        }

        const auto t_ver_begin = Clock::now();
        const std::string vkey = (p6_nd16_ready() ? "nd16_ver_" : "tree16_ver_") + std::to_string(Rv);
        ProfScope pscope_v(this, vkey);
        Q4_TRY(stream->begin_frame());
        Fwd f{};
        f.mode = Mode::Verify; f.rows = Rv; f.kv = kv; f.st = st; f.pos0 = S; f.positions = sc.pos.view();
        f.taps = p6_taps_on(); f.capture_pre_mixer = f.taps && tap_pre_mixer; f.tree = &plan;
        f.batch_nax = p6q_fast_verify_on(Rv);  // P6Q Fast-Verify (row-independent dense projections only)
        p6q_fv_begin(f.batch_nax);
        // P6T: the T16x64 SP=2 NAX HcRead crosses at 9 rows inside this Fast-Verify frame too (== spec_step's P6R R16
        // frame; hc_read_1 / _2 at R = 9..11 otherwise fell back to the rows-exact chain). Covers the mixer HcRead
        // (verify_mixer_nax); reset before the commit frame and on any early return.
        p6r_hc_min_frame = (f.batch_nax && !no_p6t_verify_r16) ? kP6rR16HcBatchMin : 0u;
        struct HcMinReset {
            uint32_t& v;
            ~HcMinReset() { v = 0u; }
        } hc_min_reset{p6r_hc_min_frame};
        Q4_TRY(encode_trunk(f, E));
        {
            const bool mn = verify_mixer_nax(f.batch_nax, Rv);
            Q4_TRY(hc_read(w->mixer, 0, Rv, false, sc.h.view(), mn, nullptr, 0,
                           mn ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64));
        }
        barrier();
        Q4_TRY(prof_split("mixer"));
        if (greedy && dbg_logits == nullptr && can_dq_lm_head_argmax(Rv)) {
            Q4_TRY(head_argmax_greedy(sc.h.view(), Rv));
        } else if (greedy && dbg_logits == nullptr && f.batch_nax && can_dq_nax_lm_head_argmax(Rv)) {
            Q4_TRY(head_nax_argmax_greedy(sc.h.view(), Rv));
        } else {
            Q4_TRY(verify_head_logits(f.batch_nax, sc.h.view(), sc.logits.view(), Rv));
            barrier();
            if (greedy) {
                ArgmaxArgs am{};
                am.logits = sc.logits.view(); am.ids = sc.am_ids.view(); am.vals = sc.am_vals.view();
                am.rows = Rv; am.vocab = V;
                Q4_TRY(k.argmax(*stream, am));
            }
        }
        p6q_fv_end();
        p6r_hc_min_frame = 0u;
        Q4_TRY(prof_finish_frame("lm_head", vkey, t_ver_begin, ple_ms));

        TreeVerifyOutcome tvo{};
        if (greedy) {
            Q4_TRY(tree_verify_greedy(plan, static_cast<const int32_t*>(sc.am_ids.host_ptr), V, &tvo));
        } else {
            p6_prows.resize(size_t(Rv) * V);
            const float* l = static_cast<const float*>(sc.logits.host_ptr);
            std::vector<float> row(V);
            for (uint32_t r = 0; r < Rv; ++r) {
                std::memcpy(row.data(), l + size_t(r) * V, size_t(V) * 4u);
                target_probs_from_logits(row.data(), V, *sp, &filt, p6_prows.data() + size_t(r) * V);
            }
            Q4_TRY(tree_verify_mode_b_rrs(plan, p6_prows.data(), V, q_nodes, seed, S, &p6_scratch, &tvo));
        }
        const uint32_t m = tvo.emitted_count;
        out->toks.assign(tvo.emitted_tokens, tvo.emitted_tokens + m);
        Q4_TRY(check_ids(out->toks.data(), m));
        if (dbg_logits != nullptr) {
            const float* l = static_cast<const float*>(sc.logits.host_ptr);
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t u = tvo.accepted_nodes[i];
                dbg_logits->insert(dbg_logits->end(), l + size_t(u) * V, l + size_t(u + 1u) * V);
            }
        }

        // ---- commit frame ----------------------------------------------------------------------------------------
        const bool with_mtp = mtp_active && st->with_mtp && st->mtp_ready;
        auto* mi = static_cast<int32_t*>(sc.mids.host_ptr);
        if (with_mtp) {
            for (uint32_t j = 0; j < m; ++j) mi[j] = plan.token_ids[tvo.accepted_nodes[j]];
            set_positions(sc.mpos, 0, m, S);
        }
        std::array<uint8_t, kMaxTreeRows> chain{};
        bool chain_cont = true;
        for (uint32_t i = 0; i < m; ++i) {
            chain[i] = static_cast<uint8_t>(tvo.accepted_nodes[i]);
            if (tvo.accepted_nodes[i] != i) chain_cont = false;
        }
        if (restore_mtail && !chain_cont) c_p6q_tree_noncontig.fetch_add(1, std::memory_order_relaxed);  // P6Q Tree-MTP

        const uint32_t S_next = S + m;
        const bool nd16_fuse = nd16 != nullptr && f.taps && p6_nd16_ready() && greedy && fz != nullptr &&
                               !no_p6s_nd16_fuse && rt_spec.load(std::memory_order_relaxed) &&
                               !spec_finishes(*fz, out->toks) && S_next + 2u <= cfg.max_model_len &&
                               nd16->config().block_size >= 2u && nd16->config().block_size <= kMaxTreeRows;
        uint32_t nd16_carry_rows = 0;
        if (nd16_fuse) {
            const uint32_t B_nd = nd16->config().block_size;
            auto* di = static_cast<int32_t*>(sc.df_ids.host_ptr);
            di[0] = out->toks.back();
            for (uint32_t j = 1; j < B_nd; ++j) di[j] = nd16->config().mask_token_id;
            // P6T Prediction Carry rows of the next block (host staging before the frame opens).
            nd16_carry_rows = nd16_stage_carry(nd16_cache(st), S, m);
        }
        const auto t_com_begin = Clock::now();
        const std::string ckey = p6_nd16_ready() ? "nd16_commit" : "tree16_commit";
        ProfScope pscope_c(this, ckey);
        Q4_TRY(stream->begin_frame());
        Q4_TRY(encode_tree16_trunk_commit(kv, st, chain, m, S, tvo.used_trunk_fast_flip, chain_cont));
        if (f.taps) {
            if (chain_cont || nd16 == nullptr) {
                Q4_TRY(p6_ingest(st, 0, m, S));
            } else {
                const uint32_t ts = effective_tap_stride();
                Qwen4Kernels::GatherRowsArgs gt{};
                gt.src = sc.taps.view(); gt.dst = sc.tree_taps_tmp.view();
                gt.accepted = m; gt.cols = ts; gt.src_stride = ts; gt.dst_stride = ts; gt.chain = chain;
                Q4_TRY(k.gather_rows_bf16(*stream, gt));
                barrier();
                Q4_TRY(nd16->encode_ingest(*stream, state_index(st), sc.tree_taps_tmp.view(), ts, m, S));
                std::lock_guard<std::mutex> lk(state_mu);
                p6c.df_ingests += 1;
                p6c.df_ingest_rows += m;
            }
        }
        if (with_mtp) {
            barrier();
            if (!chain_cont) {
                Qwen4Kernels::GatherRowsArgs gx{};
                gx.src = sc.X.view(); gx.dst = sc.normed.view();
                gx.accepted = m; gx.cols = W; gx.src_stride = W; gx.dst_stride = W; gx.chain = chain;
                Q4_TRY(k.gather_rows_bf16(*stream, gx));
                barrier(StageBarrier::DispatchToBlit);
                stream->copy_buffer(sc.normed.view(), sc.X.view(), uint64_t(m) * W * 2u);
                barrier(StageBarrier::BlitToDispatch);
            }
            if (restore_mtail) {
                encode_small_copy(sc.mtail_keep.view(), tail_view(*st, fm), uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u,
                                  /*pre_barrier=*/false);
            }
            MtpReq r{};
            r.kv = kv; r.st = st; r.c0 = S - 1u; r.n = m; r.from_last_x = true; r.x_row0 = 0;
            r.save_row = static_cast<int32_t>(m - 1u); r.ids = sc.mids.view(); r.positions = sc.mpos.view();
            r.mode = Mode::Decode;
            Q4_TRY(encode_mtp(r));
        }
        bool nd16_fused = false;
        if (nd16_fuse) {
            const uint32_t dslot = state_index(st);
            const uint32_t B_nd = nd16->config().block_size;
            if (nd16->slot_kv_len(dslot) >= S_next && nd16->slot_valid_pos_lo(dslot) <= S_next) {
                barrier();
                Q4_TRY(nd16_encode_x0(out->toks.back(), nd16_carry_rows));
                barrier(StageBarrier::DispatchToBlit);
                Q4_TRY(nd16->encode_block(*stream, dslot, nd16->x0_scratch(), S_next, B_nd, nullptr, nullptr,
                                          /*fused_shortlist_top2=*/!nd16->shortlist_topk_enabled(),
                                          /*use_a8=*/true));
                nd16_fused = true;
            }
        }
        Q4_TRY(prof_finish_frame("tree16_commit_tail", ckey, t_com_begin, 0.0));
        kv->seq_len = S + m;
        if (mc.num_gdn() > 0) {
            st->gdn_cur ^= 1u;
            st->conv_cur ^= 1u;
        }
        if (mc.ple.present) st->ple_cur ^= 1u;
        advance_ple_ctx_tree(*st, plan, tvo.accepted_nodes, m);
        if (with_mtp) st->mtp_ready = true;
        if (nd16_fused) {
            Nd16SlotCache& nc = nd16_cache(st);
            nd16_capture_draft(nc);
            nc.S = S_next;
            nc.t0 = out->toks.back();
            nc.valid = true;
            c_fused.fetch_add(1, std::memory_order_relaxed);
        }
        out->k = kk;
        out->accepted = m - 1u;
        return Status::Ok();
    }

    // Per-row attention descriptors of a tree16 verify frame (row r at absolute position S + depth[r]).
    void set_tree_attn_slots(const SequenceKVState& kv, const TreePlan& plan, uint32_t S) {
        if (mc.num_full() == 0 || !sc.tree_attn_slots.valid()) return;
        const uint32_t bg = mc.budget_groups();
        auto* ad = static_cast<Qw4AttnSlot*>(sc.tree_attn_slots.host_ptr);
        for (uint32_t r = 0; r < plan.R; ++r) {
            ad[r].page_table = kv.full_page_table_gpu.gpu_addr;
            ad[r].sel = sc.sel.gpu_addr + uint64_t(r) * bg * 4u;
            ad[r].sel_count = sc.sel_count.gpu_addr + uint64_t(r) * 4u;
            ad[r].t = S + plan.depth[r];
            ad[r].sparse = ((ad[r].t + 1u) / QW4_QSA_RATIO > bg) ? 1u : 0u;
        }
    }

    // Tree16 commit of the accepted root path `chain[0..m)` (plan rows) into the open frame (Phase D / P6Q / P6R):
    // per full layer the chain's K / V rows from the tree stash -> paged pool (kv_append_tree), its indexer keys from
    // sc.ikeep -> QSA compress + tail commit; per GDN layer the conv ring along the chain and (unless the accepted tip is
    // the trunk leaf whose state the verify already wrote into gdn_state[cur ^ 1]: `fast_flip`) the GDN replay of the
    // chain from gdn_state[cur]; the PLE conv ring along the chain. Caller flips gdn / conv / ple cursors after the frame.
    Status encode_tree16_trunk_commit(SequenceKVState* kv, Qwen4SlotState* st, const std::array<uint8_t, kMaxTreeRows>& chain,
                                      uint32_t m, uint32_t S, bool fast_flip, bool chain_cont = false) {
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, Hkv = mc.num_kv_heads;
        const uint32_t C = mc.gdn_conv_dim(), ih = mc.idx_heads, hd = mc.head_dim;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv), qk_w = (ih + 1u) * 128u;
        const uint64_t koff = uint64_t(ih) * 128u * 2u, qk_row = uint64_t(qk_w) * 2u;
        const uint64_t kvr = uint64_t(Hkv) * hd * 2u, layer_kv_bytes = uint64_t(kMaxTreeRows) * kvr;
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        const uint32_t fm = mc.num_full();

        if (chain_cont && !no_m5_replay_all && !no_p6s_tree16_batch_commit) {
            for (uint32_t l = 0; l < mc.num_layers; ++l) {
                const LayerWeights& L = w->layers[l];
                if (!L.full) continue;
                const uint32_t fl = L.sub;
                Qwen4Kernels::KvAppendTreeArgs ka{};
                ka.tree_k = sc.tree_k.view(uint64_t(fl) * layer_kv_bytes);
                ka.tree_v = sc.tree_v.view(uint64_t(fl) * layer_kv_bytes);
                ka.page_table = kv->full_page_table_gpu;
                ka.k_pool = kvv[fl].kv_cache_k; ka.v_pool = kvv[fl].kv_cache_v;
                ka.accepted = m; ka.pos0 = S; ka.hk = Hkv; ka.head_dim = hd; ka.page_tokens = pt;
                ka.chain = chain;
                Q4_TRY(k.kv_append_tree(*stream, ka));

                QsaCompressArgs qc{};
                qc.k_rows = sc.ikeep.view(uint64_t(fl) * verify_keep_rows() * qk_row + koff);
                qc.tail = tail_view(*st, fl); qc.w_norm = L.attn.idx_k_norm;
                qc.inv_freq = sc.inv_freq.view(); qc.pool = st->qsa_keys[fl].view(); qc.pos0 = S; qc.rows = m;
                qc.k_stride = qk_w;
                Q4_TRY(k.qsa_compress(*stream, qc));
            }
            if (fm > 0) {
                barrier(); // qsa_compress reads st->qsa_tail before qsa_tail_commit_all updates it
                QsaTailCommitAllArgs ta{};
                ta.k_rows = sc.ikeep.view(koff); ta.tail = st->qsa_tail.view();
                ta.layers = fm; ta.k_layer_stride = verify_keep_rows() * qk_w * 2u;
                ta.tail_layer_stride = QW4_QSA_RATIO * QW4_QSA_DIM * 2u; ta.pos0 = S; ta.accepted = m; ta.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit_all(*stream, ta));
            }
            if (mc.num_gdn() > 0) {
                if (!fast_flip) {
                    GdnReplayAllArgs ra{};
                    ra.tape = st->gdn_tape.view(); ra.state_in = st->gdn_state[st->gdn_cur].view();
                    ra.state_out = st->gdn_state[st->gdn_cur ^ 1u].view(); ra.layers = mc.num_gdn();
                    ra.tape_layer_stride = gdn_tape_rows() * trb; ra.state_layer_stride = static_cast<uint32_t>(ss);
                    ra.accepted = m; ra.hv = Hv; ra.hk = Hk; ra.tape_row_bytes = trb;
                    Q4_TRY(k.gdn_replay_all(*stream, ra));
                }
                RingCommitAllArgs rc{};
                rc.old_state = st->gdn_conv[st->conv_cur].view(); rc.rows = st->gdn_tape.view();
                rc.new_state = st->gdn_conv[st->conv_cur ^ 1u].view(); rc.layers = mc.num_gdn();
                rc.state_layer_stride = static_cast<uint32_t>(cs); rc.rows_layer_stride = gdn_tape_rows() * trb;
                rc.lags = 3; rc.channels = C; rc.accepted = m; rc.src_row_bytes = trb;
                rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.ring_commit_all(*stream, rc));
            }
            if (mc.ple.present) {
                RingCommitArgs rc{};
                rc.old_state = st->ple_ring[st->ple_cur].view(); rc.rows = sc.ple_gn.view();
                rc.new_state = st->ple_ring[st->ple_cur ^ 1u].view(); rc.lags = QW4_PLE_CONV_LAGS; rc.channels = W;
                rc.accepted = m; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0;
                Q4_TRY(k.ring_commit(*stream, rc));
            }
            c_replay_all.fetch_add(1, std::memory_order_relaxed);
            return Status::Ok();
        }

        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            const LayerWeights& L = w->layers[l];
            if (L.full) {
                const uint32_t fl = L.sub;
                Qwen4Kernels::KvAppendTreeArgs ka{};
                ka.tree_k = sc.tree_k.view(uint64_t(fl) * layer_kv_bytes);
                ka.tree_v = sc.tree_v.view(uint64_t(fl) * layer_kv_bytes);
                ka.page_table = kv->full_page_table_gpu;
                ka.k_pool = kvv[fl].kv_cache_k; ka.v_pool = kvv[fl].kv_cache_v;
                ka.accepted = m; ka.pos0 = S; ka.hk = Hkv; ka.head_dim = hd; ka.page_tokens = pt;
                ka.chain = chain;
                Q4_TRY(k.kv_append_tree(*stream, ka));

                Qwen4Kernels::GatherRowsArgs ga{};
                ga.src = sc.ikeep.view(uint64_t(fl) * verify_keep_rows() * qk_row);
                ga.dst = sc.qk.view(); ga.accepted = m; ga.cols = qk_w;
                ga.src_stride = qk_w; ga.dst_stride = qk_w; ga.chain = chain;
                Q4_TRY(k.gather_rows_bf16(*stream, ga));
                barrier();

                QsaCompressArgs qc{};
                qc.k_rows = sc.qk.view(koff); qc.tail = tail_view(*st, fl); qc.w_norm = L.attn.idx_k_norm;
                qc.inv_freq = sc.inv_freq.view(); qc.pool = st->qsa_keys[fl].view(); qc.pos0 = S; qc.rows = m;
                qc.k_stride = qk_w;
                Q4_TRY(k.qsa_compress(*stream, qc));
                barrier();

                QsaTailCommitArgs tc{};
                tc.k_rows = sc.qk.view(koff); tc.tail = tail_view(*st, fl); tc.pos0 = S; tc.accepted = m;
                tc.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit(*stream, tc));
                barrier();
            } else {
                Qwen4Kernels::RingCommitTreeArgs rc{};
                rc.old_state = st->gdn_conv[st->conv_cur].view(L.sub * cs, cs); rc.rows = tape_view(*st, L.sub);
                rc.new_state = st->gdn_conv[st->conv_cur ^ 1u].view(L.sub * cs, cs); rc.lags = 3; rc.channels = C;
                rc.accepted = m; rc.src_row_bytes = trb; rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                rc.chain = chain;
                Q4_TRY(k.ring_commit_tree(*stream, rc));
                if (!fast_flip) {
                    Qwen4Kernels::GdnReplayTreeArgs ra{};
                    ra.tape = tape_view(*st, L.sub); ra.state_in = st->gdn_state[st->gdn_cur].view(L.sub * ss, ss);
                    ra.state_out = st->gdn_state[st->gdn_cur ^ 1u].view(L.sub * ss, ss);
                    ra.chain_len = m; ra.hv = Hv; ra.hk = Hk; ra.tape_row_bytes = trb; ra.chain = chain;
                    Q4_TRY(k.gdn_replay_tree(*stream, ra));
                }
            }
        }
        if (mc.ple.present) {
            Qwen4Kernels::RingCommitTreeArgs rc{};
            rc.old_state = st->ple_ring[st->ple_cur].view(); rc.rows = sc.ple_gn.view();
            rc.new_state = st->ple_ring[st->ple_cur ^ 1u].view(); rc.lags = QW4_PLE_CONV_LAGS; rc.channels = W;
            rc.accepted = m; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0; rc.chain = chain;
            Q4_TRY(k.ring_commit_tree(*stream, rc));
        }
        return Status::Ok();
    }

    // One P6 / Phase D cascade step (B = 1): SuffixAutomaton -> NAX-Draft-16 / DFlash2 -> MTP -> plain step.
    // `tier_out` reports the tier taken (None = plain R = 1 step, done by the caller).
    Status p6_cascade_step(SuffixCascade& cas, SequenceKVState* kv, Qwen4SlotState* st, int32_t t0,
                           const SamplingParams* sp, uint64_t seed, SpecOut* out, DraftTier* tier_out,
                           std::vector<float>* dbg_logits = nullptr, const SpecFuse* fz = nullptr) {
        *tier_out = DraftTier::None;
        if (p6_solospec_ready()) {
            // P6T SoloSpec: every step self-drafts (no suffix tier). DraftTier has no SoloSpec entry (shared header), so
            // the step reports the model-drafter tier label NaxDraft16 (the serving / debug loops treat it as a spec step).
            const uint32_t max_k = std::min<uint32_t>(kMaxTreeRows - 1u, cfg.max_model_len - kv->seq_len - 1u);
            *tier_out = DraftTier::NaxDraft16;
            Q4_TRY(p6_solospec_step(kv, st, t0, sp, seed, max_k, out, dbg_logits, fz));
            clamp_to_delivery(fz, out);
            std::lock_guard<std::mutex> lk(state_mu);
            p6c.dflash2_steps += 1; p6c.dflash2_drafted += out->k; p6c.dflash2_accepted += out->accepted;
            return Status::Ok();
        }
        if (p6_nd16_ready()) {
            const uint32_t sfx_max_k = std::min<uint32_t>(kmax, cfg.max_model_len - kv->seq_len - 1u);
            if (cas.morph() != nullptr) {
                return p6_morph_nd16_step(cas, kv, st, t0, sp, seed, sfx_max_k, out, tier_out, dbg_logits, fz);
            }
            const CascadeDecision d = cas.decide(sfx_max_k, /*dflash2_ok=*/false, /*mtp_ok=*/false);
            if (d.tier == DraftTier::Suffix && d.n >= 1) {
                *tier_out = DraftTier::Suffix;
                const uint32_t kk = std::min<uint32_t>(d.n, sfx_max_k);
                DraftQ q[kMaxSpecK];
                for (uint32_t j = 0; j < kk; ++j) q[j].kind = DraftQ::Kind::PointMass;
                Q4_TRY(p6_verify_step(kv, st, t0, sp, seed, d.drafts, kk, q, out, p6_df_warm, dbg_logits));
                clamp_to_delivery(fz, out);
                cas.record_outcome(d, out->accepted);
                std::lock_guard<std::mutex> lk(state_mu);
                p6c.suffix_steps += 1; p6c.suffix_drafted += kk; p6c.suffix_accepted += out->accepted;
                return Status::Ok();
            }
            const uint32_t cap = no_p6d_tree16 ? kMaxSpecK : (kMaxTreeRows - 1u);
            const uint32_t max_k = std::min<uint32_t>(cap, cfg.max_model_len - kv->seq_len - 1u);
            *tier_out = DraftTier::NaxDraft16;
            Q4_TRY(p6_nd16_step(kv, st, t0, sp, seed, max_k, out, dbg_logits, fz));
            clamp_to_delivery(fz, out);
            cas.record_outcome(d, 0);
            std::lock_guard<std::mutex> lk(state_mu);
            p6c.dflash2_steps += 1; p6c.dflash2_drafted += out->k; p6c.dflash2_accepted += out->accepted;
            return Status::Ok();
        }
        const uint32_t max_k = std::min<uint32_t>(kmax, cfg.max_model_len - kv->seq_len - 1u);
        const bool mtp_ok = mtp_active && st->with_mtp && st->mtp_ready;
        const CascadeDecision d = cas.decide(max_k, p6_dflash2_ready(), mtp_ok);
        *tier_out = d.tier;
        if (d.tier == DraftTier::Suffix && d.n >= 1) {
            const uint32_t kk = std::min<uint32_t>(d.n, max_k);
            DraftQ q[kMaxSpecK];
            for (uint32_t j = 0; j < kk; ++j) q[j].kind = DraftQ::Kind::PointMass;  // copy drafts: q = point mass
            Q4_TRY(p6_verify_step(kv, st, t0, sp, seed, d.drafts, kk, q, out, p6_df_warm, dbg_logits));
            clamp_to_delivery(fz, out);
            cas.record_outcome(d, out->accepted);
            std::lock_guard<std::mutex> lk(state_mu);
            p6c.suffix_steps += 1; p6c.suffix_drafted += kk; p6c.suffix_accepted += out->accepted;
            return Status::Ok();
        }
        if (d.tier == DraftTier::DFlash2) {
            Q4_TRY(p6_dflash2_step(kv, st, t0, sp, seed, max_k, out, dbg_logits, fz));
            clamp_to_delivery(fz, out);
            cas.record_outcome(d, out->accepted);
            cas.note_dflash2(out->k, out->accepted);
            std::lock_guard<std::mutex> lk(state_mu);
            p6c.dflash2_steps += 1; p6c.dflash2_drafted += out->k; p6c.dflash2_accepted += out->accepted;
            return Status::Ok();
        }
        // Mtp / None: the caller runs the MTP spec step / a plain R = 1 step; the automaton's hysteresis still ticks.
        cas.record_outcome(d, 0);
        if (d.tier == DraftTier::None) {
            std::lock_guard<std::mutex> lk(state_mu);
            p6c.plain_steps += 1;
        }
        return Status::Ok();
    }

    // R2 MorphSpec on the ND16 tier (greedy only, see SuffixCascade::attach_morph): verify the train-free chain when its
    // expected tokens / ms beat the neural draft by the planner's margin, else draft with ND16 and graft MorphSpec
    // branches onto its tree. Either way the target verify decides every token.
    Status p6_morph_nd16_step(SuffixCascade& cas, SequenceKVState* kv, Qwen4SlotState* st, int32_t t0,
                              const SamplingParams* sp, uint64_t seed, uint32_t max_chain, SpecOut* out,
                              DraftTier* tier_out, std::vector<float>* dbg_logits, const SpecFuse* fz) {
        namespace ac = armature::cache;
        const uint32_t room = cfg.max_model_len - kv->seq_len - 1u;
        const uint32_t max_k = std::min<uint32_t>(no_p6d_tree16 ? kMaxSpecK : (kMaxTreeRows - 1u), room);
        int32_t toks[kMaxTokensPerStep] = {};
        float probs[kMaxTokensPerStep] = {};
        const uint32_t n = cas.propose_train_free(toks, probs, max_chain);
        uint32_t depth = 0;
        if (n > 0 && !morph_force_graft.load(std::memory_order_relaxed) && check_ids(toks, n).ok()) {
            const Nd16SlotCache& nc = nd16_cache(st);
            ac::DraftSlotInput in{};
            in.p_chain = std::span<const float>(probs, n);
            in.neural_ema = cas.neural_step_prob();
            in.neural_max_depth = max_k;
            ac::DraftPlannerConfig pc{};
            // A draft fused into the previous commit frame is already paid for.
            if (nc.valid && nc.S == kv->seq_len && nc.t0 == t0) {
                pc.neural_draft_ms = 0.0;
                pc.neural_draft_ms_per_depth = 0.0;
            } else {
                pc.neural_draft_ms = nd16_draft_ema.base_ms();
                pc.neural_draft_ms_per_depth = nd16_draft_ema.per_depth_ms();
                nd16_draft_ema.apply(pc);
            }
            pc.max_total_rows = max_k + 1u;
            pc.max_per_slot_depth = max_k;
            const ac::DraftSourceDecision d = ac::choose_draft_source_and_depth(in, solo_curve, pc);
            if (d.source == ac::DraftSource::TrainFree) depth = std::min(d.depth, n);
        }
        if (depth > 0) {
            *tier_out = DraftTier::Suffix;
            Q4_TRY(p6_verify_step(kv, st, t0, sp, seed, toks, depth, nullptr, out, p6_df_warm, dbg_logits));
            clamp_to_delivery(fz, out);
            // Positions past the end of the request were never observable: not proposals for the drafter.
            cas.record_train_free(std::min<uint32_t>(depth, static_cast<uint32_t>(out->toks.size())), out->accepted);
            c_r2_morph_bypass.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(state_mu);
            p6c.suffix_steps += 1; p6c.suffix_drafted += depth; p6c.suffix_accepted += out->accepted;
            return Status::Ok();
        }
        *tier_out = DraftTier::NaxDraft16;
        Q4_TRY(p6_nd16_step(kv, st, t0, sp, seed, max_k, out, dbg_logits, fz, &cas));
        cas.record_train_free(0, 0);
        std::lock_guard<std::mutex> lk(state_mu);
        p6c.dflash2_steps += 1; p6c.dflash2_drafted += out->k; p6c.dflash2_accepted += out->accepted;
        return Status::Ok();
    }

    // Appends the best MorphSpec branch to a greedy ND16 plan as the root's last child (a suffix of the DFS preorder, so
    // the rest of the plan is unchanged) when the verify-cost table says the extra rows pay. `tprobs`: ND16 top-2 row 0.
    void morph_graft(const SuffixCascade& cas, uint32_t max_rows, const float* tprobs, TreePlan* plan) {
        namespace ac = armature::cache;
        const uint32_t R0 = plan->R, kids = plan->child_count[0];
        uint32_t branch_points = 0;
        for (uint32_t u = 0; u < R0; ++u) branch_points += plan->child_count[u] > 1u ? 1u : 0u;
        if (kids == 1u) ++branch_points;
        if (R0 >= max_rows || kids == 0u || branch_points > kMaxTreeBranchPoints) return;
        int32_t excl[kMaxTreeRows] = {};
        for (uint32_t c = 0; c < kids; ++c) excl[c] = plan->token_ids[plan->children[0][c]];
        ac::MorphGraft g[2];
        const uint32_t ng = cas.morph()->propose_multi_grafts(g, std::min(max_rows - R0, ac::MorphGraft::kMaxDepth),
                                                              std::span<const int32_t>(excl, kids));
        if (ng == 0u) return;
        // The branch only helps when the target leaves the root's existing children.
        const double miss = std::clamp(1.0 - double(tprobs[0]) - (kids > 1u ? double(tprobs[1]) : 0.0), 0.0, 1.0);
        const double p = std::clamp<double>(cas.neural_step_prob(), 0.0, 1.0);
        double base = 1.0, run = 1.0;
        for (uint32_t d = 1; d < R0; ++d) base += (run *= p);
        const float* vm = qwen4_nd16_ver_ms(fitq);
        double best = base / double(vm[R0]), gain = 0.0;
        uint32_t best_g = 0, best_n = 0;
        for (uint32_t q = 0; q < ng; ++q) {
            gain = 0.0;
            double path = std::min(miss, double(g[q].probs[0]));
            for (uint32_t d = 0; d < g[q].length && R0 + d + 1u <= max_rows; ++d) {
                if (d > 0) path *= double(g[q].probs[d]);
                gain += path;
                const double rate = (base + gain) / double(vm[R0 + d + 1u]);
                if (rate > best) {
                    best = rate;
                    best_g = q;
                    best_n = d + 1u;
                }
            }
        }
        if (morph_force_graft.load(std::memory_order_relaxed)) {
            best_g = 0;
            best_n = std::min(g[0].length, max_rows - R0);
        }
        if (best_n == 0u) return;
        int32_t toks[kMaxTreeRows] = {};
        int8_t par[kMaxTreeRows] = {};
        std::copy_n(plan->token_ids, R0, toks);
        std::copy_n(plan->parent, R0, par);
        for (uint32_t d = 0; d < best_n; ++d) {
            toks[R0 + d] = g[best_g].tokens[d];
            par[R0 + d] = static_cast<int8_t>(d == 0 ? 0u : R0 + d - 1u);
        }
        TreePlan grown{};
        if (!check_ids(toks, R0 + best_n).ok() || !build_tree_plan_branched(toks, par, R0 + best_n, &grown).ok()) return;
        *plan = grown;
        c_r2_morph_grafts.fetch_add(1, std::memory_order_relaxed);
    }

    // =========================================================================================================
    // R2 batched speculative step: 2..4 greedy slots, each [t0, d1..dk] (R_b <= 8), verified in one frame of
    // R_total <= 16 rows and committed independently. Drafts come from the train-free cascade or ND16.
    // =========================================================================================================
    bool batch_spec_feasible(const std::vector<Active*>& dec) const {
        if (no_q4_r2_batch_spec || no_batch || dec.size() < 2u || dec.size() > Qwen4SpecGate::kMaxSlots) return false;
        if (df != nullptr || solospec != nullptr || !p6_has_suffix()) return false;
        // The per-slot stateful kernels exist only on the fused decode path.
        if (no_p6h_decode_fuse || !k.opts().p6h_decode_fuse || no_p6i_gdn_conv_fuse || no_m5_replay_all) return false;
        for (const Active* a : dec) {
            if (!a->cas || sampled_sp(&a->req.sampling) || !p6_feasible(*a->kv, &a->req.sampling)) return false;
        }
        return true;
    }

    // Encodes one ND16 block per slot of `mask` into the open frame (anchors staged by nd16_stage_batch) and copies the
    // top-2 rows out of the drafter's shared scratch.
    void nd16_stage_batch(uint32_t b, int32_t anchor) {
        const uint32_t B = nd16->config().block_size;
        auto* di = static_cast<int32_t*>(sc.df_ids.host_ptr) + size_t(b) * kMaxTreeRows;
        di[0] = anchor;
        for (uint32_t j = 1; j < B; ++j) di[j] = nd16->config().mask_token_id;
    }
    Status nd16_encode_batch(uint32_t b, uint32_t slot, uint32_t S) {
        const uint32_t B = nd16->config().block_size;
        const uint64_t bytes = uint64_t(B) * 2u * 4u, off = uint64_t(b) * kMaxTreeRows * 2u * 4u;
        barrier();
        Q4_TRY(embed_rows(sc.df_ids.view(uint64_t(b) * kMaxTreeRows * 4u), nd16->x0_scratch(), B, 1));
        barrier(StageBarrier::DispatchToBlit);
        Q4_TRY(nd16->encode_block(*stream, slot, nd16->x0_scratch(), S, B, nullptr, nullptr,
                                  /*fused_shortlist_top2=*/!nd16->shortlist_topk_enabled(), /*use_a8=*/true));
        barrier(StageBarrier::DispatchToBlit);
        stream->copy_buffer(nd16->top_ids_view(), sc.bs_top_ids.view(off), bytes);
        stream->copy_buffer(nd16->top_probs_view(), sc.bs_top_probs.view(off), bytes);
        barrier(StageBarrier::BlitToDispatch);
        return Status::Ok();
    }
    void nd16_capture_batch(uint32_t b, const Qwen4SlotState* st, uint32_t S, int32_t t0) {
        const NaxDraft16Config& c = nd16->config();
        const size_t n = size_t(c.block_size) * 2u, off = size_t(b) * kMaxTreeRows * 2u;
        Nd16SlotCache& nc = nd16_cache(st);
        std::copy_n(static_cast<const int32_t*>(sc.bs_top_ids.host_ptr) + off, n, nc.top_ids.begin());
        std::copy_n(static_cast<const float*>(sc.bs_top_probs.host_ptr) + off, n, nc.top_probs.begin());
        nc.out_rows = c.block_size - c.output_row_offset;
        nc.has_topk = nc.has_hfinal = false;
        nc.carry_valid = false;
        nc.S = S;
        nc.t0 = t0;
        nc.valid = true;
    }

    // Round 3 (D1a): encode 2..4 ND16 blocks in a single weight sweep via encode_block_batch (zero extra TG SRAM).
    Status nd16_encode_batch_multi(const uint32_t* slot_ids, const uint32_t* pos0s, const int32_t* anchors,
                                   uint32_t n_slots) {
        const uint32_t blk = nd16->config().block_size;
        const int32_t mask_id = nd16->config().mask_token_id;
        auto* di = static_cast<int32_t*>(sc.df_ids.host_ptr);
        for (uint32_t i = 0; i < n_slots; ++i) {
            int32_t* row = di + size_t(i) * blk;
            row[0] = anchors[i];
            for (uint32_t j = 1; j < blk; ++j) row[j] = mask_id;
        }
        barrier();
        Q4_TRY(embed_rows(sc.df_ids.view(), nd16->x0_scratch(), n_slots * blk, 1));
        barrier(StageBarrier::DispatchToBlit);
        Q4_TRY(nd16->encode_block_batch(*stream, slot_ids, pos0s, n_slots, nd16->x0_scratch(), blk,
                                        /*fused_shortlist_top2=*/true, /*use_a8=*/true));
        c_r3_batch_nd16_calls.fetch_add(1, std::memory_order_relaxed);
        c_r3_batch_nd16_slots.fetch_add(n_slots, std::memory_order_relaxed);
        return Status::Ok();
    }
    void nd16_capture_batch_multi(uint32_t i, const Qwen4SlotState* st, uint32_t S, int32_t t0) {
        const NaxDraft16Config& c = nd16->config();
        const uint32_t out_rows = c.block_size - c.output_row_offset;
        const size_t n = size_t(out_rows) * 2u;
        Nd16SlotCache& nc = nd16_cache(st);
        std::copy_n(nd16->batch_slot_top_ids_host(i, c.block_size), n, nc.top_ids.begin());
        std::copy_n(nd16->batch_slot_top_probs_host(i, c.block_size), n, nc.top_probs.begin());
        nc.out_rows = out_rows;
        nc.has_topk = nc.has_hfinal = false;
        nc.carry_valid = false;
        nc.S = S;
        nc.t0 = t0;
        nc.valid = true;
    }

    struct BatchDraft {
        int32_t  toks[kMaxTokensPerStep] = {};
        float    probs[kMaxTokensPerStep] = {};
        uint32_t n = 0;              // chain length available
        uint32_t k = 0;              // drafts verified
        bool     train_free = false;
    };

    // One batched step. *emitted == 0 on return: nothing was worth drafting, no target state changed.
    Status batch_spec_step(const std::vector<Active*>& dec, SpecOut* outs, BatchDraft* dr, uint32_t* emitted,
                           uint32_t* rows_out) {
        const uint32_t B = static_cast<uint32_t>(dec.size()), fm = mc.num_full();
        const bool use_nd = p6_nd16_ready();
        *emitted = 0;
        // ---- drafts ------------------------------------------------------------------------------------------
        if (use_nd) {
            bool need[Qwen4SpecGate::kMaxSlots] = {};
            uint32_t need_b[Qwen4SpecGate::kMaxSlots] = {};
            uint32_t need_slot[Qwen4SpecGate::kMaxSlots] = {};
            uint32_t need_pos0[Qwen4SpecGate::kMaxSlots] = {};
            int32_t  need_anc[Qwen4SpecGate::kMaxSlots] = {};
            uint32_t n_need = 0;
            for (uint32_t b = 0; b < B; ++b) {
                const Active& a = *dec[b];
                const uint32_t slot = state_index(a.st), S = a.kv->seq_len;
                const Nd16SlotCache& nc = nd16_cache(a.st);
                need[b] = !(nc.valid && nc.S == S && nc.t0 == a.toks.back() && nd16->slot_kv_len(slot) >= S &&
                            nd16->slot_valid_pos_lo(slot) <= S);
                if (!need[b]) continue;
                if (nd16->slot_kv_len(slot) < S || nd16->slot_valid_pos_lo(slot) > S) nd16->reset_slot(slot, S);
                need_b[n_need] = b;
                need_slot[n_need] = slot;
                need_pos0[n_need] = S;
                need_anc[n_need] = a.toks.back();
                ++n_need;
            }
            if (n_need > 0u) {
                const bool use_multi = !no_q4_r3_batch_nd16 && n_need >= 2u;
                if (!use_multi) {
                    for (uint32_t i = 0; i < n_need; ++i) nd16_stage_batch(need_b[i], need_anc[i]);
                }
                const auto td = Clock::now();
                ProfScope ps(this, "bs_draft");
                Q4_TRY(stream->begin_frame());
                if (use_multi) {
                    Q4_TRY(nd16_encode_batch_multi(need_slot, need_pos0, need_anc, n_need));
                } else {
                    for (uint32_t i = 0; i < n_need; ++i) {
                        Q4_TRY(nd16_encode_batch(need_b[i], need_slot[i], need_pos0[i]));
                    }
                }
                Q4_TRY(prof_finish_frame("nd16_block", "bs_draft", td, 0.0));
                nd16_draft_ema.observe(nd16->config().block_size, ms_since(td) / double(n_need));
                for (uint32_t i = 0; i < n_need; ++i) {
                    const uint32_t b = need_b[i];
                    if (use_multi) {
                        nd16_capture_batch_multi(i, dec[b]->st, need_pos0[i], need_anc[i]);
                    } else {
                        nd16_capture_batch(b, dec[b]->st, need_pos0[i], need_anc[i]);
                    }
                }
            }
        }
        auto value = [](const float* p, uint32_t n) {
            double e = 0.0, run = 1.0;
            for (uint32_t i = 0; i < n; ++i) e += (run *= double(p[i]));
            return e;
        };
        armature::cache::DraftSlotInput in[Qwen4SpecGate::kMaxSlots];
        for (uint32_t b = 0; b < B; ++b) {
            const Active& a = *dec[b];
            BatchDraft& d = dr[b];
            d = BatchDraft{};
            const uint32_t left = a.req.sampling.max_tokens > a.gen ? a.req.sampling.max_tokens - a.gen : 1u;
            const uint32_t ctx_left = cfg.max_model_len > a.kv->seq_len + 1u ? cfg.max_model_len - a.kv->seq_len - 1u : 0u;
            const uint32_t cap = std::min<uint32_t>({kMaxTokensPerStep - 1u, kMaxSpecK, left - 1u, ctx_left});
            d.n = a.cas->propose_train_free(d.toks, d.probs, cap);
            if (d.n > 0 && !check_ids(d.toks, d.n).ok()) d.n = 0;
            d.train_free = d.n > 0;
            if (use_nd) {
                const Nd16SlotCache& nc = nd16_cache(a.st);
                const uint32_t n = std::min(cap, nc.out_rows);
                int32_t nt[kMaxTokensPerStep] = {};
                float np[kMaxTokensPerStep] = {};
                for (uint32_t j = 0; j < n; ++j) {
                    nt[j] = nc.top_ids[size_t(j) * 2u];
                    const float p = nc.top_probs[size_t(j) * 2u];
                    np[j] = p > 0.0f ? std::min(p, 1.0f) : 0.0f;
                }
                if (n > 0 && check_ids(nt, n).ok() && value(np, n) > value(d.probs, d.n)) {
                    std::copy_n(nt, n, d.toks);
                    std::copy_n(np, n, d.probs);
                    d.n = n;
                    d.train_free = false;
                }
            }
            in[b].p_chain = std::span<const float>(d.probs, d.n);
        }
        const uint32_t max_rows = std::min<uint32_t>(kMaxTreeRows, verify_keep_rows());
        if (max_rows <= B) return Status::Ok();
        const uint32_t force = bs_force_k.load(std::memory_order_relaxed);
        if (force != 0u) {
            const uint32_t each = std::min(force, max_rows / B - 1u);
            for (uint32_t b = 0; b < B; ++b) dr[b].k = std::min(dr[b].n, each);
        } else {
            armature::cache::DraftPlannerConfig pc{};  // the drafts exist already: no neural pass to price
            pc.max_total_rows = max_rows;
            pc.max_per_slot_depth = kMaxTokensPerStep - 1u;
            armature::cache::plan_batched_draft_depths_into(
                std::span<const armature::cache::DraftSlotInput>(in, B), bs_curve, pc, &bs_planner_scratch, &bs_plan);
            for (uint32_t b = 0; b < B && b < bs_plan.slots.size(); ++b) {
                dr[b].k = std::min(dr[b].n, bs_plan.slots[b].depth);
            }
        }
        VSlot vs[Qwen4SpecGate::kMaxSlots];
        uint32_t Rt = 0;
        for (uint32_t b = 0; b < B; ++b) {
            vs[b] = VSlot{dec[b]->kv, dec[b]->st, dec[b]->kv->seq_len, Rt, dr[b].k + 1u};
            Rt += vs[b].rows;
        }
        if (Rt == B) return Status::Ok();
        *rows_out = Rt;
        // ---- verify frame ------------------------------------------------------------------------------------
        for (uint32_t b = 0; b < B; ++b) {
            // Pool too tight for the draft rows: nothing is committed yet, so the caller runs 1-row steps instead.
            if (!ensure_cap(*vs[b].kv, vs[b].pos + vs[b].rows, vs[b].pos).ok()) return Status::Ok();
        }
        refresh_kv_views(*vs[0].kv);  // pool planes are shared; page tables come from each slot
        auto* ids = static_cast<int32_t*>(sc.ids.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            ids[vs[b].r0] = dec[b]->toks.back();
            std::copy_n(dr[b].toks, dr[b].k, ids + vs[b].r0 + 1u);
            set_positions(sc.pos, vs[b].r0, vs[b].rows, vs[b].pos);
        }
        Q4_TRY(check_ids(ids, Rt));
        BufferView E{};
        double ple_ms = 0.0;
        if (mc.ple.present) {
            const auto tp0 = Clock::now();
            const uint32_t si = next_ple_stage();
            E = sc.ple_e[si].view();
            for (uint32_t b = 0; b < B; ++b) {
                Q4_TRY(ple_gather_rows(ids + vs[b].r0, vs[b].rows, vs[b].st->ple_ctx,
                                       ple_row_ids[si].data() + size_t(vs[b].r0) * QW4_PLE_HEADS,
                                       static_cast<uint16_t*>(sc.ple_e[si].host_ptr) + size_t(vs[b].r0) * mc.ple.embed_dim));
            }
            ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        }
        for (uint32_t b = 0; b < B; ++b) {
            vs[b].st->cached_mtp_valid = false;
            vs[b].st->cached_df_valid = false;
            nd16_cache(vs[b].st).valid = false;
            nd16_cache(vs[b].st).carry_valid = false;
        }
        const bool vscr = !no_m5_batch_screen && !dq_screen_ok && screen_allowed() && Rt <= k.opts().m5_batch_screen_hi;
        const auto t_ver = Clock::now();
        const std::string vkey = "bs_ver_" + std::to_string(Rt);
        ProfScope ps_v(this, vkey);
        Q4_TRY(stream->begin_frame());
        Fwd f{};
        f.mode = Mode::Verify; f.rows = Rt; f.positions = sc.pos.view(); f.vs = vs; f.n_vs = B;
        f.taps = p6_taps_on();
        f.capture_pre_mixer = f.taps && tap_pre_mixer;
        // Fast-Verify NAX routes (dense BM=16, HcRead, grouped MoE) are default ON when !cfg.strict_rows_exact
        // (matching c=1 spec_step; rollback DYNAMO_NO_Q4_R2_BATCH_SPEC_NAX=1). Under --strict-rows-exact stays 0-bit.
        f.batch_nax = q4_r2_batch_spec_nax && p6q_fast_verify_on(Rt);
        p6q_fv_begin(f.batch_nax);
        p6r_hc_min_frame = (f.batch_nax && !no_p6t_verify_r16) ? kP6rR16HcBatchMin : 0u;
        struct HcMinReset {
            uint32_t& v;
            ~HcMinReset() { v = 0u; }
        } hc_min_reset{p6r_hc_min_frame};
        Q4_TRY(encode_trunk(f, E));
        {
            const bool mn = verify_mixer_nax(f.batch_nax, Rt);
            Q4_TRY(hc_read(w->mixer, 0, Rt, false, sc.h.view(), mn, nullptr, 0,
                           mn ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64));
        }
        barrier();
        Q4_TRY(prof_split("mixer"));
        if (vscr) {
            Q4_TRY(batch_screen(Rt));
        } else if (can_dq_lm_head_argmax(Rt)) {
            Q4_TRY(head_argmax_greedy(sc.h.view(), Rt));
        } else if (f.batch_nax && can_dq_nax_lm_head_argmax(Rt)) {
            Q4_TRY(head_nax_argmax_greedy(sc.h.view(), Rt));
        } else {
            Q4_TRY(verify_head_logits(f.batch_nax, sc.h.view(), sc.logits.view(), Rt));
            barrier();
            ArgmaxArgs am{};
            am.logits = sc.logits.view(); am.ids = sc.am_ids.view(); am.vals = sc.am_vals.view(); am.rows = Rt;
            am.vocab = V;
            Q4_TRY(k.argmax(*stream, am));
        }
        p6q_fv_end();
        p6r_hc_min_frame = 0u;
        Q4_TRY(prof_finish_frame("lm_head", vkey, t_ver, ple_ms));
        // ---- accept (per slot, longest greedy prefix + correction / bonus) -----------------------------------
        const auto* am = static_cast<const int32_t*>(sc.am_ids.host_ptr);
        uint32_t m[Qwen4SpecGate::kMaxSlots] = {};
        bool next[Qwen4SpecGate::kMaxSlots] = {};
        for (uint32_t b = 0; b < B; ++b) {
            const int32_t* di = ids + vs[b].r0;
            const int32_t* ai = am + vs[b].r0;
            uint32_t acc = 0;
            while (acc < dr[b].k && di[acc + 1u] == ai[acc]) ++acc;
            outs[b].toks.assign(di + 1, di + 1 + acc);
            outs[b].toks.push_back(ai[acc]);
            outs[b].k = dr[b].k;
            outs[b].accepted = acc;
            m[b] = acc + 1u;
            Q4_TRY(check_ids(outs[b].toks.data(), m[b]));
            SpecFuse fz{};
            fz.sp = &dec[b]->req.sampling; fz.prompt_len = dec[b]->prompt_len; fz.gen = dec[b]->gen;
            fz.cancel = dec[b]->req.cancel_flag ? dec[b]->req.cancel_flag.get() : nullptr;
            next[b] = use_nd && !no_p6s_nd16_fuse && !spec_finishes(fz, outs[b].toks) &&
                      vs[b].pos + m[b] + 2u <= cfg.max_model_len;
            if (next[b]) nd16_stage_batch(b, outs[b].toks.back());
        }
        // ---- commit frame: every slot's solo commit on its own rows, then the next ND16 drafts ---------------
        const auto t_com = Clock::now();
        ProfScope ps_c(this, "bs_commit");
        Q4_TRY(stream->begin_frame());
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim(), ih = mc.idx_heads;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv), qk_w = (ih + 1u) * 128u;
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        for (uint32_t b = 0; b < B; ++b) {
            Qwen4SlotState& st = *vs[b].st;
            if (fm > 0) {
                QsaTailCommitAllArgs ta{};
                ta.k_rows = sc.ikeep.view((uint64_t(vs[b].r0) * qk_w + uint64_t(ih) * 128u) * 2u);
                ta.tail = st.qsa_tail.view(); ta.layers = fm; ta.k_layer_stride = verify_keep_rows() * qk_w * 2u;
                ta.tail_layer_stride = QW4_QSA_RATIO * QW4_QSA_DIM * 2u; ta.pos0 = vs[b].pos; ta.accepted = m[b];
                ta.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit_all(*stream, ta));
            }
            if (m[b] == vs[b].rows) continue;  // all accepted: the verify halves are the committed state
            if (mc.num_gdn() > 0) {
                GdnReplayAllArgs ra{};
                ra.tape = st.gdn_tape.view(); ra.state_in = st.gdn_state[st.gdn_cur].view();
                ra.state_out = st.gdn_state[st.gdn_cur ^ 1u].view(); ra.layers = mc.num_gdn();
                ra.tape_layer_stride = gdn_tape_rows() * trb; ra.state_layer_stride = static_cast<uint32_t>(ss);
                ra.accepted = m[b]; ra.hv = Hv; ra.hk = Hk; ra.tape_row_bytes = trb;
                Q4_TRY(k.gdn_replay_all(*stream, ra));
                RingCommitAllArgs rc{};
                rc.old_state = st.gdn_conv[st.conv_cur].view(); rc.rows = st.gdn_tape.view();
                rc.new_state = st.gdn_conv[st.conv_cur ^ 1u].view(); rc.layers = mc.num_gdn();
                rc.state_layer_stride = static_cast<uint32_t>(cs); rc.rows_layer_stride = gdn_tape_rows() * trb;
                rc.lags = 3; rc.channels = C; rc.accepted = m[b]; rc.src_row_bytes = trb;
                rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.ring_commit_all(*stream, rc));
            }
            if (mc.ple.present) {
                RingCommitArgs rc{};
                rc.old_state = st.ple_ring[st.ple_cur].view(); rc.rows = sc.ple_gn.view(uint64_t(vs[b].r0) * W * 2u);
                rc.new_state = st.ple_ring[st.ple_cur ^ 1u].view(); rc.lags = QW4_PLE_CONV_LAGS; rc.channels = W;
                rc.accepted = m[b]; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0;
                Q4_TRY(k.ring_commit(*stream, rc));
            }
        }
        if (f.taps) {
            for (uint32_t b = 0; b < B; ++b) Q4_TRY(p6_ingest(vs[b].st, vs[b].r0, m[b], vs[b].pos));
        }
        uint32_t next_b[Qwen4SpecGate::kMaxSlots] = {};
        uint32_t next_slot[Qwen4SpecGate::kMaxSlots] = {};
        uint32_t next_pos0[Qwen4SpecGate::kMaxSlots] = {};
        int32_t  next_anc[Qwen4SpecGate::kMaxSlots] = {};
        uint32_t n_next = 0;
        for (uint32_t b = 0; b < B; ++b) {
            if (!next[b]) continue;
            const uint32_t slot = state_index(vs[b].st), S1 = vs[b].pos + m[b];
            next[b] = nd16->slot_kv_len(slot) >= S1 && nd16->slot_valid_pos_lo(slot) <= S1;
            if (!next[b]) continue;
            next_b[n_next] = b;
            next_slot[n_next] = slot;
            next_pos0[n_next] = S1;
            next_anc[n_next] = outs[b].toks.back();
            ++n_next;
        }
        const bool next_multi = !no_q4_r3_batch_nd16 && n_next >= 2u;
        if (next_multi) {
            Q4_TRY(nd16_encode_batch_multi(next_slot, next_pos0, next_anc, n_next));
        } else {
            for (uint32_t i = 0; i < n_next; ++i) {
                Q4_TRY(nd16_encode_batch(next_b[i], next_slot[i], next_pos0[i]));
            }
        }
        Q4_TRY(prof_finish_frame("p6_commit_tail", "bs_commit", t_com, 0.0));
        for (uint32_t b = 0; b < B; ++b) {
            Qwen4SlotState& st = *vs[b].st;
            vs[b].kv->seq_len = vs[b].pos + m[b];
            if (mc.num_gdn() > 0) {
                st.gdn_cur ^= 1u;
                st.conv_cur ^= 1u;
            }
            if (mc.ple.present) st.ple_cur ^= 1u;
            advance_ple_ctx(st, ids + vs[b].r0, m[b]);
            st.mtp_ready = false;  // like decode_batch: the trunk advanced without the MTP layer
            *emitted += m[b];
        }
        for (uint32_t i = 0; i < n_next; ++i) {
            const uint32_t b = next_b[i];
            if (next_multi) {
                nd16_capture_batch_multi(i, vs[b].st, next_pos0[i], next_anc[i]);
            } else {
                nd16_capture_batch(b, vs[b].st, next_pos0[i], next_anc[i]);
            }
        }
        return Status::Ok();
    }

    // True when the tick was handled. Otherwise *wasted_ms (>= 0) is draft time the caller adds to its decode_batch tick.
    bool batch_spec_decode(const std::vector<Active*>& dec, double* wasted_ms) {
        const uint32_t B = static_cast<uint32_t>(dec.size());
        if (bs_force_k.load(std::memory_order_relaxed) == 0u && !bs_gate.allow(B)) return false;
        SpecOut outs[Qwen4SpecGate::kMaxSlots];
        BatchDraft dr[Qwen4SpecGate::kMaxSlots];
        uint32_t emitted = 0, rows = 0;
        const auto t0 = Clock::now();
        Status st = batch_spec_step(dec, outs, dr, &emitted, &rows);
        const double ms = ms_since(t0);
        if (!st.ok()) {
            for (Active* a : dec) finish(*a, FinishReason::Error, {}, st.message);
            return true;
        }
        if (emitted == 0) {
            *wasted_ms = ms;
            return false;
        }
        emitted = 0;
        for (uint32_t b = 0; b < B; ++b) {
            const Active& a = *dec[b];
            SpecFuse fz{};
            fz.sp = &a.req.sampling; fz.prompt_len = a.prompt_len; fz.gen = a.gen;
            clamp_to_delivery(&fz, &outs[b]);
            emitted += static_cast<uint32_t>(outs[b].toks.size());
        }
        bs_curve.observe(B, rows, ms);
        if (bs_gate.record_spec(B, ms, emitted)) c_r2_bs_closed.fetch_add(1, std::memory_order_relaxed);
        c_r2_bs_steps.fetch_add(1, std::memory_order_relaxed);
        c_r2_bs_rows.fetch_add(rows, std::memory_order_relaxed);
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *dec[b];
            const SpecOut& so = outs[b];
            const bool tf = dr[b].train_free && so.k > 0;
            const uint32_t seen_k = std::min<uint32_t>(so.k, static_cast<uint32_t>(so.toks.size()));
            a.cas->record_train_free(tf ? seen_k : 0u, tf ? so.accepted : 0u);
            if (!tf && so.k > 0) a.cas->note_neural(seen_k, so.accepted);
            c_r2_bs_drafted.fetch_add(so.k, std::memory_order_relaxed);
            c_r2_bs_accepted.fetch_add(so.accepted, std::memory_order_relaxed);
            if (so.k > 0) {
                a.m.spec_steps += 1;
                a.m.spec_proposed += so.k;
                a.m.spec_accepted += so.accepted;
                std::lock_guard<std::mutex> lk(state_mu);
                metrics.spec_drafts_total += 1;
                metrics.spec_draft_tokens_total += so.k;
                metrics.spec_accepted_total += so.accepted;
                (tf ? metrics.suffix_draft_tokens_tot : metrics.dflash2_draft_tokens_tot) += so.k;
                (tf ? metrics.suffix_accepted_tot : metrics.dflash2_accepted_tot) += so.accepted;
            }
            for (int32_t t : so.toks) {
                if (emit(a, t)) break;
            }
        }
        return true;
    }

    // Exact pre-commit ND16 greedy planner (used under DYNAMO_NO_P6S_ND16_ADAPTIVE_K=1): mirrors
    // Qwen4NaxDraft16::propose_tree + the cap_k straight-chain truncation verbatim.
    static Status nd16_build_legacy_plan(int32_t t0, const int32_t* tids, const float* tprobs, uint32_t B,
                                         uint32_t cap_k, uint32_t max_br, float branch_thresh, TreePlan* out_plan) {
        const uint32_t branch_cap = std::min(max_br, kMaxTreeBranchPoints);
        std::vector<uint32_t> branch_rows;
        if (branch_cap > 0u && B > 2u) {
            branch_rows.reserve(branch_cap);
            for (uint32_t r = 0u; r + 1u < B && branch_rows.size() < branch_cap; ++r) {
                const int32_t id0 = tids[size_t(r) * 2u + 0u];
                const int32_t id1 = tids[size_t(r) * 2u + 1u];
                const float   p1  = tprobs[size_t(r) * 2u + 1u];
                if (id1 != id0 && p1 >= branch_thresh && (B - 1u - branch_rows.size()) > r) {
                    branch_rows.push_back(r);
                }
            }
        }
        Q4_TRY(build_nd16_tree_with_branches(t0, tids, B, branch_rows, out_plan));
        if (out_plan->R - 1u > cap_k) {
            int32_t lin[kMaxTreeRows] = {};
            uint32_t len = 1u;
            uint32_t u = 0u;
            lin[0] = out_plan->token_ids[0];
            while (len <= cap_k && out_plan->child_count[u] > 0u) {
                u = out_plan->children[u][0];
                lin[len++] = out_plan->token_ids[u];
            }
            return build_tree_plan_linear(lin, len, out_plan);
        }
        return Status::Ok();
    }

    // NAX-Draft-16 tier step (Phase D §4.4): embed [t0, MASK x (B-1)] -> adaptive-K + smart tree propose
    // (T=0 greedy or T>0 exact top-16 shortlist Mode B RRS without replacement) -> p6_verify_tree16_step -> ingest/fuse.
    Status p6_nd16_step(SequenceKVState* kv, Qwen4SlotState* st, int32_t t0, const SamplingParams* sp, uint64_t seed,
                        uint32_t max_k, SpecOut* out, std::vector<float>* dbg_logits, const SpecFuse* fz = nullptr,
                        SuffixCascade* cas = nullptr) {
        if (nd16 == nullptr) return Status::Err(ErrorCode::Unsupported, "qwen4: NAX-Draft-16 drafter not loaded");
        const uint32_t S = kv->seq_len, slot = state_index(st);
        const uint32_t B = nd16->config().block_size;
        const uint32_t cap_k = no_p6d_tree16 ? std::min<uint32_t>(max_k, kMaxSpecK) : std::min<uint32_t>(max_k, B - 1u);
        const uint32_t eff_cap_k = no_p6s_nd16_adaptive_k ? cap_k : std::min<uint32_t>(cap_k, p6s_nd16_max_k);
        // Top-2 planners keep the pre-P6T 3-branch cap (the measured Phase S plans, bit-for-bit); only LiteTree trees use
        // the raised kMaxTreeBranchPoints (7).
        const uint32_t max_br = (no_p6d_tree16 || no_p6d_tree_branch) ? 0u : kMaxTreeBranchPointsLegacy;
        const bool greedy = sp == nullptr || sp->temperature <= 0.0f;
        if (cap_k == 0 || B < 2u) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: NAX-Draft-16 step without room for a draft");
        }
        Q4_TRY(check_ids(&t0, 1));
        Nd16SlotCache& nc = nd16_cache(st);
        const bool use_cached = !no_p6s_nd16_fuse && greedy && nc.valid && nc.S == S && nc.t0 == t0 &&
                                nd16->slot_kv_len(slot) >= S && nd16->slot_valid_pos_lo(slot) <= S;
        if (nc.valid && !use_cached) c_cache_miss.fetch_add(1, std::memory_order_relaxed);
        nc.valid = false; // consumed (or stale) either way
        if (use_cached) {
            c_cache_hit.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (nd16->slot_kv_len(slot) < S || nd16->slot_valid_pos_lo(slot) > S) nd16->reset_slot(slot, S);
            auto* di = static_cast<int32_t*>(sc.df_ids.host_ptr);
            di[0] = t0;
            for (uint32_t j = 1; j < B; ++j) di[j] = nd16->config().mask_token_id;
            // P6T Prediction Carry from the previous step's verified draft (only when this block directly follows it).
            const uint32_t carry_rows =
                (nc.carry_valid && nc.carry_m > 0u && nc.carry_S + nc.carry_m == S) ? nd16_stage_carry(nc, nc.carry_S, nc.carry_m)
                                                                                  : 0u;
            const auto t_draft_begin = Clock::now();
            ProfScope pscope_d(this, "nd16_draft");
            Q4_TRY(stream->begin_frame());
            Q4_TRY(nd16_encode_x0(t0, carry_rows));
            barrier(StageBarrier::DispatchToBlit);
            Q4_TRY(nd16->encode_block(*stream, slot, nd16->x0_scratch(), S, B, nullptr, nullptr,
                                      /*fused_shortlist_top2=*/!nd16->shortlist_topk_enabled(),
                                      /*use_a8=*/true));
            Q4_TRY(prof_finish_frame("nd16_block", "nd16_draft", t_draft_begin, 0.0));
            nd16_draft_ema.observe(B, ms_since(t_draft_begin));
            nd16_capture_draft(nc);
        }
        // This step's draft (cached or just captured) is the Prediction Carry source of the next block: copied now,
        // because the fused commit frame of this step's verify recaptures `nc` with the NEXT draft.
        nc.carry_valid = nc.has_topk;
        nc.carry_S = S;
        nc.carry_m = 0u;
        nc.carry_rows = nc.has_topk ? nc.out_rows : 0u;
        if (nc.has_topk) {
            std::memcpy(nc.carry_ids.data(), nc.top_k_ids.data(), size_t(nc.out_rows) * kLiteTreeMaxK * sizeof(int32_t));
            std::memcpy(nc.carry_lp.data(), nc.top_k_lp.data(), size_t(nc.out_rows) * kLiteTreeMaxK * sizeof(float));
        }
        if (nd16_rollout != nullptr && greedy && nc.has_topk && nc.has_hfinal) nd16_record_rollout(nc, t0, S);

        const int32_t* tids   = nc.top_ids.data();
        const float*   tprobs = nc.top_probs.data();

        uint32_t k_star = eff_cap_k;
        if (!no_p6s_nd16_adaptive_k) {
            const float cut = rt_cut.load(std::memory_order_relaxed);
            if (std::isfinite(cut) && cut >= 1.0f) {
                k_star = static_cast<uint32_t>(std::clamp(std::lround(cut), 1L, static_cast<long>(eff_cap_k)));
            } else {
                k_star = qwen4_nd16_pick_adaptive_k(tprobs, B, eff_cap_k, p6s_nd16_min_k, qwen4_nd16_ver_ms(fitq));
            }
            k_star = std::clamp<uint32_t>(k_star, 1u, eff_cap_k);
        }

        if (greedy) {
            TreePlan plan{};
            // P6T LiteTree (greedy only: T > 0 keeps the exact sampled Mode B tree below, so Mode B stays unbiased).
            const bool lt = lt_scorer != nullptr && nc.has_topk && nc.has_hfinal &&
                            nd16_litetree_plan(
                                t0, nc, eff_cap_k,
                                no_p6d_tree16 ? (kMaxSpecK + 1u) : std::min<uint32_t>(max_k + 1u, kMaxTreeRows), &plan);
            if (!lt) {
                if (no_p6s_nd16_adaptive_k) {
                    Q4_TRY(nd16_build_legacy_plan(t0, tids, tprobs, B, cap_k, max_br, p6d_branch_thresh, &plan));
                } else {
                    Q4_TRY(qwen4_nd16_build_greedy_plan(t0, tids, tprobs, k_star, max_br, p6d_branch_thresh, &plan));
                }
            }
            if (cas != nullptr && cas->morph() != nullptr && max_br > 0u) {
                morph_graft(*cas, std::min<uint32_t>(max_k + 1u, kMaxTreeRows), tprobs, &plan);
            }
            uint32_t plan_depth = 0;
            for (uint32_t u = 0; u < plan.R; ++u) plan_depth = std::max(plan_depth, plan.depth[u]);
            Q4_TRY(check_ids(plan.token_ids, plan.R));
            Q4_TRY(p6_verify_tree16_step(kv, st, plan, nullptr, 0, nullptr, out, dbg_logits, /*restore_mtail=*/false, fz));
            nc.carry_m = static_cast<uint32_t>(out->toks.size());
            clamp_to_delivery(fz, out);
            if (cas != nullptr) {
                cas->note_neural(std::min<uint32_t>(plan_depth, static_cast<uint32_t>(out->toks.size())), out->accepted);
            }
            return Status::Ok();
        }

        // T > 0 exact shortlist top-K Mode B sampling + multi-branch tree construction
        const uint32_t Vs = nd16->config().shortlist_size;
        const uint32_t K = std::min<uint32_t>(16u, Vs);
        const uint32_t avail = no_p6s_nd16_adaptive_k ? std::min<uint32_t>(cap_k, B - 1u) : k_star;
        const float* all_lg = nd16->logits_host();
        const uint32_t* lut = nd16->shortlist_lut_host();
        const double inv_t = 1.0 / double(sp->temperature);
        const bool early_only = !no_p6s_nd16_adaptive_k && (avail <= 7u);
        const double eff_thresh = early_only ? std::max<double>(p6d_branch_thresh, 0.28) : double(p6d_branch_thresh);

        std::array<std::array<int32_t, 16>, kMaxTreeRows> c_ids{};
        std::array<std::array<float, 16>, kMaxTreeRows> c_probs{};
        std::array<uint32_t, kMaxTreeRows> c_cnt{};
        std::array<int32_t, kMaxTreeRows> primary{};
        std::array<int32_t, kMaxTreeRows> branch_alt{};
        branch_alt.fill(-1);
        std::vector<uint32_t> ord(Vs);
        std::vector<uint32_t> br_rows;
        for (uint32_t r = 0; r < avail; ++r) {
            const float* row = all_lg + size_t(r) * Vs;
            std::iota(ord.begin(), ord.end(), 0u);
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [row](uint32_t a, uint32_t b) {
                if (std::isnan(row[a])) return false;
                if (std::isnan(row[b])) return true;
                return row[a] > row[b] || (row[a] == row[b] && a < b);
            });
            const double mx = double(row[ord[0]]) * inv_t;
            double wsum = 0.0;
            double w[16] = {};
            uint32_t n = 0;
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t sid = ord[j];
                if (!std::isfinite(row[sid])) continue;
                const int32_t vid = static_cast<int32_t>(lut[sid]);
                bool dup = false;
                for (uint32_t p = 0; p < n; ++p) {
                    if (c_ids[r][p] == vid) dup = true;
                }
                if (dup) continue;
                const double e = std::exp(double(row[sid]) * inv_t - mx);
                if (!(e > 0.0) || !std::isfinite(e)) continue;
                c_ids[r][n] = vid;
                w[n] = e;
                wsum += e;
                ++n;
            }
            if (n == 0 || !(wsum > 0.0)) return Status::Err(ErrorCode::InvalidArgument, "qwen4: nd16 bad logits");
            for (uint32_t j = 0; j < n; ++j) c_probs[r][j] = static_cast<float>(w[j] / wsum);
            c_cnt[r] = n;

            // Sample primary child without replacement via Philox
            const double u0 = tree_mode_b_uniform(seed ^ kDraftSeedSalt, S + r, r, ModeBPurpose::Accept, 0u);
            double acc = 0.0;
            uint32_t p_idx = n - 1u;
            for (uint32_t j = 0; j < n; ++j) {
                acc += double(c_probs[r][j]);
                if (u0 < acc) {
                    p_idx = j;
                    break;
                }
            }
            primary[r] = c_ids[r][p_idx];
            const bool can_br_row = !early_only || r <= 2u;
            if (n >= 2u && can_br_row && br_rows.size() < max_br && (avail - br_rows.size()) > r + 1u) {
                const double rem = std::max(0.0, 1.0 - double(c_probs[r][p_idx]));
                double best_rem = 0.0;
                for (uint32_t j = 0; j < n; ++j) {
                    if (j != p_idx) best_rem = std::max(best_rem, double(c_probs[r][j]) / rem);
                }
                if (rem > 1e-6 && best_rem >= eff_thresh) {
                    const double u1 = tree_mode_b_uniform(seed ^ kDraftSeedSalt, S + r, r, ModeBPurpose::Accept, 1u);
                    double a2 = 0.0;
                    uint32_t alt_idx = (p_idx == 0u) ? 1u : 0u;
                    for (uint32_t j = 0; j < n; ++j) {
                        if (j == p_idx) continue;
                        a2 += double(c_probs[r][j]) / rem;
                        if (u1 < a2) {
                            alt_idx = j;
                            break;
                        }
                    }
                    branch_alt[r] = c_ids[r][alt_idx];
                    br_rows.push_back(r);
                }
            }
        }

        const uint32_t trunk_len = avail - static_cast<uint32_t>(br_rows.size());
        struct TNode {
            int32_t tok = 0;
            int32_t c0 = -1;
            int32_t c1 = -1;
            int32_t logits_row = -1;
        };
        std::array<TNode, kMaxTreeRows> tnodes{};
        tnodes[0] = TNode{t0, -1, -1, 0};
        uint32_t total = 1u;
        int32_t trunk_nid[kMaxTreeRows] = {};
        trunk_nid[0] = 0;
        for (uint32_t d = 0; d < trunk_len; ++d) {
            const int32_t cid = static_cast<int32_t>(total++);
            tnodes[cid] = TNode{primary[d], -1, -1, (d + 1u < trunk_len) ? static_cast<int32_t>(d + 1u) : -1};
            tnodes[trunk_nid[d]].c0 = cid;
            trunk_nid[d + 1u] = cid;
        }
        for (uint32_t r : br_rows) {
            if (r >= trunk_len || total >= avail + 1u || branch_alt[r] < 0) continue;
            const int32_t aid = static_cast<int32_t>(total++);
            tnodes[aid] = TNode{branch_alt[r], -1, -1, -1};
            tnodes[trunk_nid[r]].c1 = aid;
        }

        int32_t out_toks[kMaxTreeRows] = {};
        int8_t out_par[kMaxTreeRows] = {};
        int32_t dfs_row[kMaxTreeRows] = {};
        uint32_t out_idx = 0;
        auto emit_dfs = [&](auto& self, int32_t u, int8_t par_out) -> void {
            const uint32_t cur = out_idx++;
            out_toks[cur] = tnodes[u].tok;
            out_par[cur] = par_out;
            dfs_row[cur] = tnodes[u].logits_row;
            if (tnodes[u].c0 >= 0) self(self, tnodes[u].c0, static_cast<int8_t>(cur));
            if (tnodes[u].c1 >= 0) self(self, tnodes[u].c1, static_cast<int8_t>(cur));
        };
        emit_dfs(emit_dfs, 0, int8_t(-1));

        TreePlan plan{};
        Q4_TRY(build_tree_plan_branched(out_toks, out_par, out_idx, &plan));
        Q4_TRY(check_ids(plan.token_ids, plan.R));
        DraftQ q_nodes[kMaxTreeRows]{};
        for (uint32_t u = 0; u < plan.R; ++u) {
            if (plan.child_count[u] == 0u) continue;
            const int32_t rr = dfs_row[u];
            if (rr < 0 || static_cast<uint32_t>(rr) >= avail) {
                return Status::Err(ErrorCode::InvalidArgument, "qwen4: nd16 internal node missing logits row");
            }
            q_nodes[u].kind = DraftQ::Kind::Sparse;
            q_nodes[u].n_cand = c_cnt[rr];
            q_nodes[u].cand_ids = c_ids[rr].data();
            q_nodes[u].cand_probs = c_probs[rr].data();
        }
        Q4_TRY(p6_verify_tree16_step(kv, st, plan, sp, seed, q_nodes, out, dbg_logits, /*restore_mtail=*/false, fz));
        nc.carry_m = static_cast<uint32_t>(out->toks.size());
        return Status::Ok();
    }

    // P6T LiteTree greedy plan over this step's top-16 draft rows: the bundle /litetree policy with the R* objective's
    // ver_ms from the bundle (calibrated) or the silicon table, up to kMaxTreeBranchPoints branch points across
    // depths 1..max_depth, with R* node cap in [max(2, min_R), min(max_nodes, max_R)], fixed R from --cut (drafts)
    // or DYNAMO_P6T_LITETREE_FIXED_R. Any scorer / planner failure (or R < 2) returns false and the caller keeps the
    // top-2 planner (never fails the step).
    bool nd16_litetree_plan(int32_t t0, const Nd16SlotCache& nc, uint32_t max_depth, uint32_t max_nodes, TreePlan* plan) {
        const LiteTreeConfig& lc = lt_scorer->config();
        const NaxDraft16Config& c = nd16->config();
        const uint32_t depth =
            std::min<uint32_t>({max_depth, c.block_size - 1u, nc.out_rows, lc.max_depth, kLiteTreeMaxDepth});
        if (depth == 0u || max_depth == 0u || max_nodes < 2u) return false;
        LiteTreeInputs in{};
        in.root_tok = t0; in.depth = depth;
        in.cand_ids = nc.top_k_ids.data(); in.cand_lp = nc.top_k_lp.data(); in.cand_stride = kLiteTreeMaxK;
        in.none_lp = nc.none_lp.data(); in.hidden = nc.hfinal.data(); in.hidden_stride = c.hidden;
        in.vocab = V;
        if (w->fitq) {  // lt_scorer != nullptr on FITQ => fitq_embed_host_ok() (P6V Wave 3)
            in.embed = nullptr;
            in.embed_u8 = static_cast<const uint8_t*>(w->fq_embed_u8.host_ptr);
            in.embed_scale_f16 = static_cast<const uint16_t*>(w->fq_embed_scale.host_ptr);
        } else {
            in.embed = static_cast<const uint16_t*>(w->embed.host_ptr);
        }
        LiteTreePlanPolicy pol = c.litetree_policy;
        bool calibrated = false;
        for (uint32_t r = 2; r <= kMaxTreeRows; ++r) calibrated = calibrated || pol.ver_ms[r] > 0.0f;
        // FITQ always uses the FITQ verify curve: a bundle's calibrated /litetree/ver_ms was measured on the DynamoQ
        // target, whose verify frames are ~1.4-1.7x cheaper than FITQ's (kNd16VerMsFitq, fleetq #20241).
        if (!calibrated || fitq) {
            const float* vm = qwen4_nd16_ver_ms(fitq);
            for (uint32_t r = 0; r <= kMaxTreeRows; ++r) pol.ver_ms[r] = vm[r];
        }
        pol.max_branch_points = kMaxTreeBranchPoints;
        const uint32_t r_cap = std::clamp<uint32_t>(max_nodes, 2u, kMaxTreeRows);
        pol.max_R = std::clamp<uint32_t>(p6t_lt_max_r != 0u ? p6t_lt_max_r : pol.max_R, 2u, r_cap);
        pol.min_R = std::clamp<uint32_t>(p6t_lt_min_r != 0u ? p6t_lt_min_r : pol.min_R, 2u, pol.max_R);
        uint32_t fixed = p6t_lt_fixed_r != 0u ? p6t_lt_fixed_r : pol.fixed_R;
        const float cut = rt_cut.load(std::memory_order_relaxed);
        if (std::isfinite(cut) && cut >= 1.0f) fixed = static_cast<uint32_t>(std::lround(cut)) + 1u;  // --cut = drafts
        pol.fixed_R = fixed == 0u ? 0u : std::clamp<uint32_t>(fixed, 2u, pol.max_R);
        if (!lt_scorer->prepare(in).ok() || !lt_scorer->build_plan(pol, &lt_res).ok() || lt_res.R < 2u ||
            !check_ids(lt_res.plan.token_ids, lt_res.plan.R).ok()) {
            c_p6t_lt_fallback.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        *plan = lt_res.plan;
        c_p6t_lt_plans.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool p6_solospec_ready() const noexcept { return solospec != nullptr && p6_has_solospec(); }

    // P6T SoloSpec self-speculative step (B = 1, --spec solospec):
    //   draft frame: the TARGET trunk over the linear block [t0, MASK x kk] on the tree16 Verify route, which mutates no
    //   committed state (K / V rows -> tree stash, GDN state -> gdn_state[cur ^ 1] + tape, PLE conv-tree without
    //   ring_out, QSA tail untouched, no commit frame), with the adapter's row-selective LoRA deltas on draft rows
    //   1 .. kk, its skip_layers bypassed and (SharedOnly) the shared expert instead of the routed MoE -> greedy argmax
    //   per row: row r drafts depth r + 1 (the nd16 v1 convention).
    //   verify: p6_verify_tree16_step on the linear plan [t0, d1 .. dk] — the exact target, so T = 0 output is 0-bit ==
    //   spec off (under --strict-rows-exact as well); T > 0 drafts are deterministic given the context => PointMass q =>
    //   exact Mode B.
    // Stage 2 caveat: the draft block attends causally (the linear plan's ancestor mask); a bidirectional mask over the
    // mask block needs an attention kernel the tree16 route does not provide (GDN layers are causal by construction).
    Status p6_solospec_step(SequenceKVState* kv, Qwen4SlotState* st, int32_t t0, const SamplingParams* sp, uint64_t seed,
                            uint32_t max_k, SpecOut* out, std::vector<float>* dbg_logits, const SpecFuse* fz = nullptr) {
        if (solospec == nullptr) return Status::Err(ErrorCode::Unsupported, "qwen4: SoloSpec adapter not loaded");
        const Qwen4SoloSpecConfig& c = solospec->config();
        const uint32_t S = kv->seq_len;
        const uint32_t kk = std::min<uint32_t>({max_k, solospec_block() - 1u, kMaxTreeRows - 1u});
        if (kk == 0u || S == 0u || S + kk + 1u > cfg.max_model_len) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: SoloSpec step without room for a draft");
        }
        if (!k.tree16_ready()) return Status::Err(ErrorCode::Unsupported, "qwen4: tree16 kernels not initialised");
        Q4_TRY(check_ids(&t0, 1));
        const bool greedy = sp == nullptr || sp->temperature <= 0.0f;
        const uint32_t Bd = kk + 1u;
        int32_t blk[kMaxTreeRows] = {};
        blk[0] = t0;
        for (uint32_t j = 1; j < Bd; ++j) blk[j] = c.mask_token_id;
        TreePlan dplan{};
        Q4_TRY(build_tree_plan_linear(blk, Bd, &dplan));
        st->cached_mtp_valid = false;
        st->cached_df_valid = false;
        Q4_TRY(ensure_cap(*kv, S + Bd, S - 1u));
        refresh_kv_views(*kv);
        auto* ids = static_cast<int32_t*>(sc.ids.host_ptr);
        for (uint32_t r = 0; r < Bd; ++r) ids[r] = blk[r];
        set_positions_tree(sc.pos, dplan, S);
        set_tree_attn_slots(*kv, dplan, S);
        BufferView E{};
        double ple_ms = 0.0;
        if (mc.ple.present) {
            const auto tp0 = Clock::now();
            const uint32_t si = next_ple_stage();
            E = sc.ple_e[si].view();
            Q4_TRY(ple_gather_rows_tree(dplan, st->ple_ctx, ple_row_ids[si].data(),
                                        static_cast<uint16_t*>(sc.ple_e[si].host_ptr)));
            ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        }
        {
            const auto t_draft_begin = Clock::now();
            const std::string dkey = "ss_draft_" + std::to_string(Bd);
            ProfScope pscope_d(this, dkey);
            Q4_TRY(stream->begin_frame());
            Fwd f{};
            f.mode = Mode::Verify; f.rows = Bd; f.kv = kv; f.st = st; f.pos0 = S; f.positions = sc.pos.view();
            f.taps = false; f.tree = &dplan;
            f.batch_nax = p6q_fast_verify_on(Bd);
            f.draft_lossy = true; f.lora = solospec.get(); f.lora_row0 = 1u;
            f.moe_shared_only = c.moe_routing == SoloSpecMoeRouting::SharedOnly;
            p6q_fv_begin(f.batch_nax);
            p6r_hc_min_frame = (f.batch_nax && !no_p6t_verify_r16) ? kP6rR16HcBatchMin : 0u;
            struct HcMinReset {
                uint32_t& v;
                ~HcMinReset() { v = 0u; }
            } hc_min_reset{p6r_hc_min_frame};
            Q4_TRY(encode_trunk(f, E));
            {
                const bool mn = verify_mixer_nax(f.batch_nax, Bd);
                Q4_TRY(hc_read(w->mixer, 0, Bd, false, sc.h.view(), mn, nullptr, 0,
                               mn ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64));
            }
            barrier();
            if (can_dq_lm_head_argmax(Bd)) {
                Q4_TRY(head_argmax_greedy(sc.h.view(), Bd));
            } else if (f.batch_nax && can_dq_nax_lm_head_argmax(Bd)) {
                Q4_TRY(head_nax_argmax_greedy(sc.h.view(), Bd));
            } else {
                Q4_TRY(verify_head_logits(f.batch_nax, sc.h.view(), sc.logits.view(), Bd));
                barrier();
                ArgmaxArgs am{};
                am.logits = sc.logits.view(); am.ids = sc.am_ids.view(); am.vals = sc.am_vals.view();
                am.rows = Bd; am.vocab = V;
                Q4_TRY(k.argmax(*stream, am));
            }
            p6q_fv_end();
            p6r_hc_min_frame = 0u;
            Q4_TRY(prof_finish_frame("ss_head", dkey, t_draft_begin, ple_ms));
        }
        // Drafts leave sc.am_ids before the verify frame reuses it: row r -> depth r + 1.
        int32_t lin[kMaxTreeRows] = {};
        lin[0] = t0;
        const auto* am = static_cast<const int32_t*>(sc.am_ids.host_ptr);
        for (uint32_t j = 1; j <= kk; ++j) lin[j] = am[j - 1u];
        Q4_TRY(check_ids(lin, kk + 1u));
        TreePlan plan{};
        Q4_TRY(build_tree_plan_linear(lin, kk + 1u, &plan));
        DraftQ q_nodes[kMaxTreeRows]{};
        for (uint32_t u = 0; u < kMaxTreeRows; ++u) q_nodes[u].kind = DraftQ::Kind::PointMass;
        Q4_TRY(p6_verify_tree16_step(kv, st, plan, greedy ? nullptr : sp, seed, greedy ? nullptr : q_nodes, out,
                                     dbg_logits, /*restore_mtail=*/false, fz));
        c_p6t_ss_steps.fetch_add(1, std::memory_order_relaxed);
        c_p6t_ss_drafted.fetch_add(out->k, std::memory_order_relaxed);
        c_p6t_ss_accepted.fetch_add(out->accepted, std::memory_order_relaxed);
        return Status::Ok();
    }

    // nd16-rollout-dump: one sample per greedy ND16 spec step (root token + the step draft's first `depth` top-16 rows,
    // none_lp and drafter hidden rows). Target tokens are filled once the prompt's generation finishes.
    void nd16_record_rollout(const Nd16SlotCache& nc, int32_t t0, uint32_t S) {
        Nd16Rollout& ro = *nd16_rollout;
        const uint32_t Dd = std::min(ro.depth, nc.out_rows), K = kLiteTreeMaxK, H = ro.H;
        if (Dd != ro.depth) return;  // geometry mismatch: never write a ragged sample
        ro.root.push_back(t0);
        ro.S.push_back(static_cast<int32_t>(S));
        ro.cand_ids.insert(ro.cand_ids.end(), nc.top_k_ids.begin(), nc.top_k_ids.begin() + std::ptrdiff_t(Dd * K));
        ro.cand_lp.insert(ro.cand_lp.end(), nc.top_k_lp.begin(), nc.top_k_lp.begin() + std::ptrdiff_t(Dd * K));
        ro.none_lp.insert(ro.none_lp.end(), nc.none_lp.begin(), nc.none_lp.begin() + std::ptrdiff_t(Dd));
        ro.hfinal.insert(ro.hfinal.end(), nc.hfinal.begin(), nc.hfinal.begin() + std::ptrdiff_t(size_t(Dd) * H));
    }

    // DFlash2 tier step (spec §2.4.4): draft frame (x0 = target embeddings of [t0, MASK x k] -> drafter block ->
    // target head over hfinal rows 1..k) -> CPU top-16 selector (T > 0: the 16 FP32 (id, q) pairs retained) ->
    // p6_verify_step with Sparse q -> the m committed rows overwrite the block rows in the ring (rollback).
    // Drafter draft ops of one DFlash2 step (caller's open frame; sc.df_ids = [t_last, MASK x kk] already written):
    // x0 = target embeddings -> drafter block at anchor `P` (scratch ring rows P..P + kk) -> target head over hfinal
    // rows 1..kk (Q4-g64 draft head or the exact lm_head) -> GPU top-16 per row. ONE definition for the unfused draft
    // frame (p6_dflash2_step) and the P6i fused commit frame (p6_verify_step), so both run identical work.
    Status p6_df_draft_ops(uint32_t slot, uint32_t P, uint32_t kk) {
        Q4_TRY(embed_rows(sc.df_ids.view(), df->x0_scratch(), kk + 1u, 1));
        barrier();
        Q4_TRY(df->encode_block(*stream, slot, P, kk));
        const BufferView h_draft = df->hfinal().slice(uint64_t(D) * 2u, uint64_t(kk) * D * 2u);
        const bool df_q4 = !no_p6b_df_opt && q4_draft_ok && k.opts().m5_q4_draft && kk <= 7u;
        const bool df_t16 = !no_p6b_df_opt && sc.df_t16_val.valid();
        if (df_q4) {
            BufferView hx = h_draft;
            if (w->fitq) {
                const FqWs ws = fq_carve(kk, D);
                FitqRotInArgs r{};
                r.x = h_draft; r.sign_bits = w->fq_lm_head.sign_in; r.x_bf16 = ws.x_bf16; r.row_sums = ws.row_sums;
                r.rows = kk; r.cols = D; r.rot_in = w->fq_lm_head.rot_in; r.x_stride = D; r.out_stride = D;
                Q4_TRY(fq.rot_in_prefill(*stream, r));
                barrier();
                hx = ws.x_bf16.slice(0, uint64_t(kk) * D * 2u);
            } else if (q4_rotated) {
                Q4_TRY(dq_head_rotate(h_draft, kk, &hx));  // DynamoQ: rotated Q4 head (σ_lm, WHT-128)
            }
            if (df_t16 && !no_p6i_df_top16 && kk == 7u && V <= 262144u) {
                HeadQ4Top16Args ta{};
                ta.x = hx; ta.q4 = sc.head_q4.view(); ta.scales = sc.head_q4_scale.view();
                ta.blk_val = sc.df_t16_bval.view(); ta.blk_id = sc.df_t16_bid.view();
                ta.out_val = sc.df_t16_val.view(); ta.out_id = sc.df_t16_id.view();
                ta.rows = kk; ta.vocab = V; ta.d = D;
                return k.head_q4_top16(*stream, ta);
            }
            HeadQ4GemvArgs ga{};
            ga.x = hx; ga.q4 = sc.head_q4.view(); ga.scales = sc.head_q4_scale.view(); ga.logits = sc.logits.view();
            ga.rows = kk; ga.vocab = V; ga.d = D;
            Q4_TRY(k.head_q4_gemv(*stream, ga));
        } else {
            Q4_TRY(head_logits(h_draft, sc.logits.view(), kk));
        }
        if (df_t16) {
            barrier();
            LogitsTop16Args ta{};
            ta.logits = sc.logits.view(); ta.blk_val = sc.df_t16_bval.view(); ta.blk_id = sc.df_t16_bid.view();
            ta.out_val = sc.df_t16_val.view(); ta.out_id = sc.df_t16_id.view(); ta.rows = kk; ta.vocab = V;
            Q4_TRY(k.logits_top16(*stream, ta));
        }
        return Status::Ok();
    }

    Status p6_dflash2_step(SequenceKVState* kv, Qwen4SlotState* st, int32_t t0, const SamplingParams* sp,
                           uint64_t seed, uint32_t max_k, SpecOut* out, std::vector<float>* dbg_logits,
                           const SpecFuse* fz = nullptr) {
        if (df == nullptr) return Status::Err(ErrorCode::Unsupported, "qwen4: DFlash2 drafter not loaded");
        const uint32_t S = kv->seq_len, slot = state_index(st);
        const uint32_t kk = std::min<uint32_t>(max_k, df->config().block_size - 1u);
        const bool greedy = sp == nullptr || sp->temperature <= 0.0f;
        if (kk == 0) return Status::Err(ErrorCode::InvalidArgument, "qwen4: DFlash2 step without room for a draft");
        Q4_TRY(check_ids(&t0, 1));
        const bool df_t16 = !no_p6b_df_opt && sc.df_t16_val.valid();
        // P6i: the previous verify's commit frame already drafted exactly (S, t0, kk) on the post-ingest ring.
        const bool use_cached = !no_p6i_df_fuse && greedy && df_t16 && st->cached_df_valid && st->cached_df_S == S &&
                                st->cached_df_t0 == t0 && st->cached_df_k == kk && df->kv_len(slot) >= S &&
                                df->valid_pos_lo(slot) <= S;
        if (st->cached_df_valid && !use_cached) c_cache_miss.fetch_add(1, std::memory_order_relaxed);
        st->cached_df_valid = false;  // consumed (or stale) either way
        if (use_cached) {
            c_cache_hit.fetch_add(1, std::memory_order_relaxed);
        } else {
            // Cold ring (DF_WARM off / a step that did not ingest): the context below S is unknown -> hole at S.
            if (df->kv_len(slot) < S || df->valid_pos_lo(slot) > S) df->reset_slot(slot, S);
            auto* di = static_cast<int32_t*>(sc.df_ids.host_ptr);
            di[0] = t0;
            for (uint32_t j = 1; j <= kk; ++j) di[j] = df->config().mask_token_id;
            const auto t_draft_begin = Clock::now();
            ProfScope pscope_d(this, "df_draft");
            Q4_TRY(stream->begin_frame());
            Q4_TRY(p6_df_draft_ops(slot, S, kk));
            Q4_TRY(prof_finish_frame("df_draft_ops", "df_draft", t_draft_begin, 0.0));
        }
        DFlash2Draft dr{};
        if (df_t16) {
            const float*   tv = use_cached ? static_cast<const float*>(st->cached_df_val.data())
                                           : static_cast<const float*>(sc.df_t16_val.host_ptr);
            const int32_t* ti = use_cached ? static_cast<const int32_t*>(st->cached_df_id.data())
                                           : static_cast<const int32_t*>(sc.df_t16_id.host_ptr);
            Q4_TRY(df->select_top16(tv, ti, kk, t0, S, greedy ? 0.0f : sp->temperature, seed ^ kDraftSeedSalt,
                                    p6_df_cum_cut, mc.eos_id, &dr));
        } else {
            Q4_TRY(df->select(static_cast<const float*>(sc.logits.host_ptr), kk, t0, S,
                              greedy ? 0.0f : sp->temperature, seed ^ kDraftSeedSalt, 0.0f, mc.eos_id, &dr));
        }
        if (dr.k == 0) return Status::Err(ErrorCode::InvalidArgument, "qwen4: DFlash2 selector drafted nothing");
        DraftQ q[kMaxSpecK];
        for (uint32_t j = 0; j < dr.k; ++j) {
            q[j].kind = DraftQ::Kind::Sparse;
            q[j].n_cand = kDfTopK;
            q[j].cand_ids = dr.cand_ids[j];
            q[j].cand_probs = dr.has_cand_probs ? dr.cand_probs[j] : nullptr;  // T > 0 without probs -> Unsupported
        }
        return p6_verify_step(kv, st, t0, sp, seed, dr.ids, dr.k, greedy ? nullptr : q, out, /*ingest=*/true,
                              dbg_logits, fz);
    }

    // Linear MTP draft bound of a request: kmax_lin (<= 15 with P6R R16, else kmax <= 7) for greedy requests; T > 0
    // (exact Mode B on the R <= 8 GPU verify) stays <= kMaxSpecKSampled.
    uint32_t spec_kmax(bool sampled) const noexcept {
        return sampled ? std::min<uint32_t>(kmax_lin, kMaxSpecKSampled) : kmax_lin;
    }
    static bool sampled_sp(const SamplingParams* sp) noexcept { return sp != nullptr && sp->temperature > 0.0f; }

    // Draft length for a spec step at trunk length `seq_len` from the adaptive k (runtime cut override applied).
    uint32_t spec_k_at(uint32_t adaptive, uint32_t seq_len, bool sampled = false) const {
        const float cut = rt_cut.load(std::memory_order_relaxed);
        const uint32_t kcap = spec_kmax(sampled);
        uint32_t kk = adaptive;
        // cut_override >= 1 pins the draft length k (rounded); fractional cuts (e.g. dynamo-bench --abba's default
        // 0.50, an Inkling cascade threshold) and negatives leave the adaptive k in 1..kcap active.
        if (std::isfinite(cut) && cut >= 1.0f) {
            kk = static_cast<uint32_t>(std::clamp(std::lround(cut), 1L, static_cast<long>(kcap)));
        }
        kk = std::clamp<uint32_t>(kk, 1u, kcap);
        return std::min<uint32_t>(kk, cfg.max_model_len - seq_len - 1u);
    }

    uint32_t spec_k(uint32_t adaptive, const SequenceKVState& kv, bool sampled = false) const {
        return spec_k_at(adaptive, kv.seq_len, sampled);
    }

    // Adaptive k: qwen4_next_adaptive_k with this engine's bound (legacy rule unless P6R is live).
    uint32_t next_adaptive_k(uint32_t cur, uint32_t proposed, uint32_t accepted, bool sampled = false) const {
        return qwen4_next_adaptive_k(cur, proposed, accepted, spec_kmax(sampled), p6r_on, p6r_k_step_up);
    }

    struct SpecDebug {
        const int32_t* oracle = nullptr; // expected tokens after t0 (test draft injection)
        uint32_t       oracle_n = 0;
        uint32_t       force_accept = UINT32_MAX;
        uint32_t       tree_oracle = 0;  // DebugForwardOptions::tree_oracle (0: the oracle drives the linear chain)
        std::vector<float>* logits = nullptr;            // verify logits of the emitted rows
        std::vector<int32_t>* chain_ids = nullptr;       // MTP draft ids of this step
        std::vector<float>* chain_logits = nullptr;      // MTP step logits [k, V]
        std::vector<int32_t>* drafts = nullptr;          // every step's MTP drafts (appended, pre-oracle)
    };

    // M4 Commit + Next-Draft fusion context: lets spec_step predict, before its commit frame, whether the caller will
    // run another spec step and with which k (exactly the caller's own formulas), so the next draft chain can ride
    // in the commit frame. nullptr => never fuse.
    struct SpecFuse {
        uint32_t                 adaptive_k = 4;          // adaptive k this step's kk was derived from
        bool                     adaptive   = true;       // next adaptive k = next_adaptive_k(...) (else unchanged)
        const SamplingParams*    sp         = nullptr;    // serving: emit()'s stop / max_tokens / context rules
        uint32_t                 prompt_len = 0;
        uint32_t                 gen        = 0;          // tokens emitted before this step
        uint32_t                 budget     = UINT32_MAX; // debug: generated-token target (stop once reached)
        const std::atomic<bool>* cancel     = nullptr;
    };

    // Serving only (fz->sp != nullptr): drop verified tokens past the first one that finishes the request, before
    // anything counts them as accepted or learns from them. The debug loops keep every token.
    void clamp_to_delivery(const SpecFuse* fz, SpecOut* out) const {
        if (fz == nullptr || fz->sp == nullptr) return;
        const uint32_t n = dynamo::cache::deliverable_count(
            out->toks, fz->gen, fz->sp->max_tokens, fz->prompt_len, cfg.max_model_len,
            [&](int32_t tok, uint32_t gen_after) { return is_stop(tok, *fz->sp, gen_after); });
        out->toks.resize(n);
        out->accepted = std::min(out->accepted, n);
    }

    // True when emitting `toks` finishes the request (mirrors emit(): stop token, cancel, max_tokens, context).
    bool spec_finishes(const SpecFuse& fz, const std::vector<int32_t>& toks) const {
        if (fz.cancel != nullptr && fz.cancel->load(std::memory_order_relaxed)) return true;
        for (size_t i = 0; i < toks.size(); ++i) {
            const uint32_t g = fz.gen + static_cast<uint32_t>(i) + 1u;
            if (g >= fz.budget) return true;
            if (fz.sp != nullptr) {
                if (is_stop(toks[i], *fz.sp, g) || g >= fz.sp->max_tokens || fz.prompt_len + g >= cfg.max_model_len) {
                    return true;
                }
            }
        }
        return false;
    }

    // Greedy MTP draft pick j (-> sc.mdraft[j + 1]): HeadScreen on the mixer row sc.mh[0] (0-bit == lm_head +
    // argmax), or argmax over the step's F32 logits.
    // M5: with the Q4-g64 draft head quantised, `screen` picks run the approximate Q4 argmax instead (a draft is only
    // a proposal: the verify frame decides every emitted token, so T = 0 output stays 0-bit == Off).
    // P6n: DYNAMO_QW4_PROFILE=2 attributes every pick to its own "mtp_pick" stage (instead of folding the head into
    // the enclosing mtp_draft_pick / mtp_commit_tail frame total).
    Status mtp_pick(uint32_t j, bool screen, const BufferView& logits) {
        Q4_TRY(mtp_pick_enc(j, screen, logits));
        return prof_split("mtp_pick");
    }

    // T > 0 draft distributions of `rows` MTP draft rows: sc.mlogits rows [0, rows) -> sc.qprobs rows [0, rows).
    // Host GCD-parallel softmax (compute_draft_qprobs_host; bit-identical to the legacy single-threaded loop).
    // Stage 2 hook (Lane 2): when Qwen4Kernels::sample_and_probs is wired, the draft frame / fused commit frame writes
    // sc.qprobs on the GPU next to the sampled ids, and this call (the only CPU softmax of the spec path) goes away.
    // Resets qprobs_owner: the caller re-tags the buffer when it holds a cached next chain.
    void draft_qprobs(uint32_t rows, float temperature) {
        compute_draft_qprobs_host(static_cast<const float*>(sc.mlogits.host_ptr), rows, V, temperature,
                                  static_cast<float*>(sc.qprobs.host_ptr));
        qprobs_owner = nullptr;
    }

    // T > 0 MTP draft j of the chain drafted for the spec step at trunk length `S` (-> sc.mdraft[j + 1]): Philox
    // categorical sample of `logits` / T keyed by (seed ^ kDraftSeedSalt, pos0 = S + j + 1). The unfused draft frame
    // (S = this step's seq_len) and the P6R fused commit frame (S = S_next) use this one rule -> identical drafts.
    // P6R: the sample gets its own "mtp_sample" profiler stage. Before, the full-vocab sample kernel (one threadgroup
    // over V) had no split after it, so DYNAMO_QW4_PROFILE=2 charged it to the NEXT MTP row's first stage,
    // "mtp_emb_fc" (T = 0.7: 203.2 us/call vs 72.8 us at T = 0, where the HeadScreen pick has its own "mtp_pick"
    // split). qw4_mtp_fc_hc_write itself is gated on rows / shapes only (never on T / logits), so T > 0 already runs it.
    Status mtp_sample_draft(uint32_t j, uint32_t S, uint64_t seed, float temperature, const BufferView& logits,
                            bool compute_qprobs = false) {
        if (compute_qprobs && k.sample_and_probs_ready() && j < kSampleProbsMaxRows) {
            SampleAndProbsArgs sap{};
            sap.logits = logits;
            sap.ids = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u);
            sap.q_probs = sc.qprobs.view(uint64_t(j) * V * 4u, uint64_t(V) * 4u);
            sap.scratch = sc.samp_scratch.view();
            sap.rows = 1;
            sap.vocab = V;
            sap.seed = seed ^ kDraftSeedSalt;
            sap.pos0 = S + j + 1u;
            sap.temperature = temperature;
            Q4_TRY(k.sample_and_probs(*stream, sap));
            return prof_split("mtp_sample");
        }
        SampleArgs sa{};
        sa.logits = logits; sa.ids = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u); sa.rows = 1; sa.vocab = V;
        sa.seed = seed ^ kDraftSeedSalt; sa.pos0 = S + j + 1u; sa.temperature = temperature;
        Q4_TRY(k.sample(*stream, sa));
        return prof_split("mtp_sample");
    }

    Status mtp_pick_enc(uint32_t j, bool screen, const BufferView& logits) {
        if (screen && q1_draft_ok && use_q4() && p6o_q1_on) return p6o_mtp_pick(j);  // P6o (NO_P6O_MTP_QUANT: below)
        if (screen && q1_draft_ok && use_q4()) {
            // P6n coarse-to-fine: Q1-g64 block winners -> exact in-place Q4-g64 rerank -> Q4 stage 2.
            HeadQ1RerankArgs qa{};
            qa.x = sc.mh.view(0, uint64_t(D) * 2u);
            if (q1_rotated) Q4_TRY(dq_head_rotate(qa.x, 1, &qa.x));  // DynamoQ: Q1 + Q4 heads in the σ_lm basis
            qa.q1 = sc.head_q1.view(); qa.q1_scales = sc.head_q1_scale.view();
            qa.q4 = sc.head_q4.view(); qa.q4_scales = sc.head_q4_scale.view();
            qa.xq = sc.hq1_xp.view(); qa.cand_id = sc.hq1_cand.view(); qa.cand_val = sc.hq1_cand_val.view();
            qa.blk_val = sc.hq4_blk_val.view(); qa.blk_id = sc.hq4_blk_id.view();
            qa.out_id = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u); qa.out_val = sc.am_vals.view(uint64_t(j) * 4u, 4u);
            qa.vocab = V; qa.d = D; qa.mode = p6n_q1_top1 ? HeadQ1Mode::Top1B256 : HeadQ1Mode::Top2B128;
            c_q1_drafts.fetch_add(1, std::memory_order_relaxed);
            return k.head_q1_rerank_argmax(*stream, qa);
        }
        if (screen && q2_draft_ok) {
            HeadQ2ArgmaxArgs qa{};
            qa.x = sc.mh.view(0, uint64_t(D) * 2u);
            if (q2_rotated) Q4_TRY(dq_head_rotate(qa.x, 1, &qa.x));  // DynamoQ: Q2 head lives in the σ_lm basis
            qa.q2 = sc.head_q2.view(); qa.scales = sc.head_q2_scale.view();
            qa.blk_val = sc.hq4_blk_val.view(); qa.blk_id = sc.hq4_blk_id.view();
            qa.out_id = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u); qa.out_val = sc.am_vals.view(uint64_t(j) * 4u, 4u);
            qa.vocab = V; qa.d = D;
            c_q2_drafts.fetch_add(1, std::memory_order_relaxed);
            return k.head_q2_argmax(*stream, qa);
        }
        if (screen && use_q4()) {
            if (q4_shortlist_ok) {
                HeadQ4ShortlistArgmaxArgs qa{};
                qa.x = sc.mh.view(0, uint64_t(D) * 2u);
                if (q4_rotated) Q4_TRY(dq_head_rotate(qa.x, 1, &qa.x));
                qa.q4 = sc.head_q4_sl.view(); qa.scales = sc.head_q4_sl_scale.view();
                qa.ids = sc.head_q4_sl_ids.view();
                qa.blk_val = sc.hq4_blk_val.view(); qa.blk_id = sc.hq4_blk_id.view();
                qa.out_id = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u);
                qa.out_val = sc.am_vals.view(uint64_t(j) * 4u, 4u);
                qa.vocab = V; qa.d = D; qa.shortlist = q4_shortlist_v;
                return k.head_q4_shortlist_argmax(*stream, qa);
            }
            HeadQ4ArgmaxArgs qa{};
            qa.x = sc.mh.view(0, uint64_t(D) * 2u);
            if (q4_rotated) Q4_TRY(dq_head_rotate(qa.x, 1, &qa.x));  // DynamoQ: Q4 head lives in the σ_lm basis
            qa.q4 = sc.head_q4.view(); qa.scales = sc.head_q4_scale.view();
            qa.blk_val = sc.hq4_blk_val.view(); qa.blk_id = sc.hq4_blk_id.view();
            qa.out_id = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u); qa.out_val = sc.am_vals.view(uint64_t(j) * 4u, 4u);
            qa.vocab = V; qa.d = D;
            return k.head_q4_argmax(*stream, qa);
        }
        if (screen) {
            return single_screen(sc.mh.view(0, uint64_t(D) * 2u), sc.mlogits.view(0, uint64_t(V) * 4u),
                                 sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u), sc.am_vals.view(uint64_t(j) * 4u, 4u));
        }
        ArgmaxArgs am{};
        am.logits = logits; am.ids = sc.mdraft.view(uint64_t(j + 1u) * 4u, 4u);
        am.vals = sc.am_vals.view(uint64_t(j) * 4u, 4u); am.rows = 1; am.vocab = V;
        return k.argmax(*stream, am);
    }

    // =========================================================================================================
    // P6Q Tree-MTP (B == 1, !strict_rows_exact, !DYNAMO_NO_P6Q_MTP_TREE): Qwen4MtpTree grows a confidence-pruned
    // multi-branch tree level by level; each level is ONE draft frame: per evaluated node an n = 1 MTP layer pass
    // (MTP cache row S - 1 + depth, RoPE S + depth; input stream = the parent's MTP output Y, level 0 = mtp_last_x),
    // its mixer row staged, then the fused top-B head qw4_head_q1_rr_topk_p6q over the level's rows -> add_level.
    // The validated DFS-preorder plan is verified by p6_verify_tree16_step (exact target: greedy tree walk / Mode B
    // recursive rejection sampling against the drafter's retained q), whose commit frame replays only the accepted
    // root path (GDN / conv / PLE rings / KV / QSA) and re-runs the MTP rows S - 1.. of that path on the restored
    // committed MTP tail.
    // Draft-side note: siblings share a position and the MTP layer's paged KV / QSA tail are last-writer-wins per
    // position, so each level runs its rows in REVERSE order: row 0 (the trunk, Qwen4MtpTree level order) is the last
    // writer, so trunk nodes always see exact ancestry and a node whose ancestors are all trunk nodes does too; deeper
    // off-trunk nodes may attend to a cousin's MTP KV at the diverging positions. That only changes draft proposals —
    // never an emitted token (T = 0) or the Mode B distribution (q is exactly what the children were drawn from).
    // =========================================================================================================
    bool p6q_tree_usable(const SpecDebug* dbg) const noexcept {
        if (!p6q_tree_ready || p6q_tree == nullptr) return false;
        // A pinned draft length (--cut k >= 1 / set_runtime_ab_flags cut_override >= 1) asks for the k-draft chain.
        const float cut = rt_cut.load(std::memory_order_relaxed);
        if (std::isfinite(cut) && cut >= 1.0f) return false;
        // Test hooks that inspect / inject the LINEAR chain (oracle drafts, first-step chain capture) keep spec_step;
        // a tree oracle (DebugForwardOptions::tree_oracle) relabels the Tree-MTP plan instead (p6q_apply_tree_oracle).
        return dbg == nullptr || ((dbg->oracle == nullptr || dbg->tree_oracle != 0u) &&
                                  (dbg->chain_ids == nullptr || !dbg->chain_ids->empty()));
    }

    // Test hook (greedy): relabels the drafted plan from the oracle along the trunk (mode 1) or through an off-trunk child
    // of the shallowest branch point (mode 2). Depth j of the path gets oracle[j - 1] for j <= force_accept, else a
    // wrong id; a sibling already holding the new id takes the old one (sibling ids stay unique). Topology, depth and
    // ancestry are untouched (validate_tree_plan still holds). False: mode 2 on an unbranched plan (left unchanged).
    bool p6q_apply_tree_oracle(TreePlan& plan, const SpecDebug& dbg) const noexcept {
        uint32_t path[kMaxTreeRows];
        uint32_t n = 0, u = 0;
        auto first_child_chain = [&](uint32_t from) {
            u = from;
            while (plan.child_count[u] > 0u && n < kMaxTreeRows) {
                u = plan.children[u][0];
                path[n++] = u;
            }
        };
        if (dbg.tree_oracle == 1u) {
            first_child_chain(0u);
        } else {
            uint32_t b = 0;  // shallowest branch point on the trunk
            while (plan.child_count[b] == 1u) b = plan.children[b][0];
            if (plan.child_count[b] < 2u) return false;
            for (uint32_t t = 0; t != b;) {  // trunk prefix 1..b
                t = plan.children[t][0];
                path[n++] = t;
            }
            path[n++] = plan.children[b][1];
            first_child_chain(plan.children[b][1]);
        }
        for (uint32_t j = 1; j <= n; ++j) {
            const uint32_t node = path[j - 1u];
            const int32_t want = (j - 1u) < dbg.oracle_n ? dbg.oracle[j - 1u] : 0;
            const int32_t tok = j <= dbg.force_accept ? want : static_cast<int32_t>((uint32_t(want) + 1u) % V);
            const int32_t old = plan.token_ids[node];
            const int8_t par = plan.parent[node];
            if (par >= 0) {
                const uint32_t p = static_cast<uint32_t>(par);
                for (uint32_t c = 0; c < plan.child_count[p]; ++c) {
                    const uint32_t s = plan.children[p][c];
                    if (s != node && plan.token_ids[s] == tok) plan.token_ids[s] = old;
                }
            }
            plan.token_ids[node] = tok;
        }
        return true;
    }

    // `*done` false (nothing emitted, MTP tail restored) when the planner produced no draft: the caller runs the linear
    // chain instead.
    Status p6q_tree_step(SequenceKVState* kv, Qwen4SlotState* st, int32_t t0, const SamplingParams* sp, uint64_t seed,
                         SpecOut* out, const SpecDebug* dbg, bool* done) {
        *done = false;
        out->toks.clear();
        const uint32_t S = kv->seq_len, fm = mc.num_full();
        const bool greedy = sp == nullptr || sp->temperature <= 0.0f;
        Q4_TRY(check_ids(&t0, 1));
        if (S == 0 || S + 2u > cfg.max_model_len) return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad tree MTP step");
        st->cached_mtp_valid = false;
        st->cached_df_valid = false;
        nd16_cache(st).valid = false;
        const uint32_t room = cfg.max_model_len - S - 1u;  // deepest node that still fits (S + depth + 1 <= max)
        const uint32_t budget = std::min<uint32_t>(kMaxTreeRows, room + 1u);
        const uint32_t max_depth = std::min<uint32_t>(room, p6q_tree_cfg.max_depth);
        Q4_TRY(ensure_cap(*kv, S + max_depth + 1u, S - 1u));
        refresh_kv_views(*kv);
        Qwen4MtpTree& tree = *p6q_tree;
        Q4_TRY(tree.begin(t0, S, budget, greedy ? 0.0f : sp->temperature, seed));
        const uint64_t tail_bytes = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
        const uint64_t yb = uint64_t(W) * 2u, hb = uint64_t(D) * 2u;
        auto* mi = static_cast<int32_t*>(sc.mids.host_ptr);
        auto* mp = static_cast<int32_t*>(sc.mpos.host_ptr);
        MtpTreeLevel prev{};
        uint32_t passes = 0;
        bool first = true;
        ProfScope pscope_d(this, "mtp_tree_draft");
        while (const MtpTreeLevel* nl = tree.next_level()) {
            const MtpTreeLevel lv = *nl;  // add_level() rewrites the planner's current level
            if (lv.rows == 0u || lv.rows > kMtpTreeMaxLevelRows || lv.depth > max_depth) {
                return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad Tree-MTP level");
            }
            for (uint32_t r = 0; r < lv.rows; ++r) {
                mi[r] = lv.token[r];
                for (uint32_t a = 0; a < 3; ++a) mp[size_t(a) * RX + r] = static_cast<int32_t>(S + lv.depth);
            }
            Q4_TRY(check_ids(mi, lv.rows));
            Q4_TRY(stream->begin_frame());
            if (first) {
                // Committed MTP tail [0, S - 1): the draft rows overwrite its slots; the verify commit restores it.
                encode_small_copy(tail_view(*st, fm), sc.mtail_keep.view(), tail_bytes, /*pre_barrier=*/false);
                first = false;
            }
            for (uint32_t rr = lv.rows; rr-- > 0u;) {  // reverse: the trunk row 0 writes MTP row S - 1 + depth last
                const uint32_t node = lv.node[rr];
                if (node >= kMaxTreeRows) return Status::Err(ErrorCode::InvalidArgument, "qwen4: Tree-MTP node id");
                if (lv.depth > 0u) {
                    const int32_t sr = lv.src_row[rr];
                    if (sr < 0 || static_cast<uint32_t>(sr) >= prev.rows) {
                        return Status::Err(ErrorCode::InvalidArgument, "qwen4: Tree-MTP parent row");
                    }
                    const uint32_t pn = prev.node[sr];
                    encode_small_copy(sc.mtree_y.view(uint64_t(pn) * yb, yb), sc.X.view(0, yb), yb, /*pre_barrier=*/true);
                }
                MtpReq r{};
                r.kv = kv; r.st = st; r.c0 = S - 1u + lv.depth; r.n = 1; r.from_last_x = lv.depth == 0u; r.x_row0 = 0;
                r.ids = sc.mids.view(uint64_t(rr) * 4u, 4u); r.positions = sc.mpos.view(uint64_t(rr) * 4u);
                r.mode = Mode::Decode; r.mixer = true;  // save_row = -1: mtp_last_x stays X[S - 1] for the commit
                Q4_TRY(encode_mtp(r));
                barrier();
                encode_small_copy(sc.X.view(0, yb), sc.mtree_y.view(uint64_t(node) * yb, yb), yb, /*pre_barrier=*/false);
                encode_small_copy(sc.mh.view(0, hb), sc.mtree_h.view(uint64_t(rr) * hb, hb), hb, /*pre_barrier=*/false);
                ++passes;
            }
            BufferView hx = sc.mtree_h.view(0, uint64_t(lv.rows) * hb);
            if (q1_rotated) Q4_TRY(dq_head_rotate(hx, lv.rows, &hx));  // DynamoQ: Q1 + Q4 heads in the σ_lm basis
            MtpTopkArgs ta{};
            ta.x = hx; ta.q1 = sc.head_q1.view(); ta.q1_row_scales = sc.p6o_q1_srow.view();
            ta.q4 = sc.head_q4.view(); ta.q4_scales = sc.head_q4_scale.view();
            ta.xq = sc.mtree_xq.view(); ta.blk_val = sc.mtree_bval.view(); ta.blk_id = sc.mtree_bid.view();
            ta.blk_lse = sc.mtree_lse.view(); ta.out = sc.mtree_out.view(); ta.vocab = V; ta.rows = lv.rows;
            Q4_TRY(k.head_q1_rr_topk_p6q(*stream, ta));
            const auto tg = Clock::now();
            Q4_TRY(commit_wait());
            record_gpu_time(tg);
            MtpTopkRow rows_out[kMtpTreeMaxLevelRows];
            std::memcpy(rows_out, sc.mtree_out.host_ptr, size_t(lv.rows) * sizeof(MtpTopkRow));
            Q4_TRY(tree.add_level(rows_out, lv.rows));
            prev = lv;
        }
        MtpTreeResult& res = p6q_tree_res;
        Q4_TRY(tree.finalize(&res));
        if (greedy && dbg != nullptr && dbg->oracle != nullptr && dbg->tree_oracle != 0u && res.plan.R >= 2u) {
            (void)p6q_apply_tree_oracle(res.plan, *dbg);  // test hook: relabel the plan from the oracle
        }
        const TreePlan& plan = res.plan;
        if (plan.R < 2u) {
            // No draft (e.g. every top-B candidate pruned): restore the committed tail, let the linear chain run.
            if (!first) {
                Q4_TRY(stream->begin_frame());
                encode_small_copy(sc.mtail_keep.view(), tail_view(*st, fm), tail_bytes, /*pre_barrier=*/false);
                Q4_TRY(commit_wait());
            }
            return Status::Ok();
        }
        Q4_TRY(check_ids(plan.token_ids, plan.R));
        if (dbg != nullptr && dbg->drafts != nullptr) {
            dbg->drafts->insert(dbg->drafts->end(), plan.token_ids + 1, plan.token_ids + plan.R);
        }
        Q4_TRY(p6_verify_tree16_step(kv, st, plan, sp, seed, greedy ? nullptr : res.q_nodes, out,
                                     dbg != nullptr ? dbg->logits : nullptr, /*restore_mtail=*/true));
        c_p6q_tree_steps.fetch_add(1, std::memory_order_relaxed);
        c_p6q_tree_nodes.fetch_add(plan.R - 1u, std::memory_order_relaxed);
        c_p6q_tree_accepted.fetch_add(out->accepted, std::memory_order_relaxed);
        c_p6q_tree_passes.fetch_add(passes, std::memory_order_relaxed);
        if (plan.is_tree != 0u) c_p6q_tree_branched.fetch_add(1, std::memory_order_relaxed);
        *done = true;
        return Status::Ok();
    }

    // Spec step at S = seq_len with last emitted token t0:
    //   1. draft frame (skipped when the previous commit frame already drafted exactly (S, t0, kk): M4 cache)
    //   2. verify frame (trunk rows [t0, d1..dk])
    //   3. commit frame (replay m rows, MTP rows S..S+m-2) or, M4 fused, MTP rows S..S+m-1 + the next step's draft
    //      chain (rows S+m..), leaving the committed MTP tail [0, S+m) in place and the drafts cached on the slot.
    // Fused state == unfused state for any continuation: MTP KV rows [0, S+m) are the committed rows (row S+m-1 is
    // bit-identical to the next draft frame's row 0: rows-exact R <= 8), mtp_last_x = X[S+m-1], and a tail holding
    // [0, S+m) instead of [0, S+m-1) is equivalent for that row's recompute (mtp_qsa_compress reads only tail slots
    // of rows < pos0, qsa_tail_commit rewrites slot (S+m-1) % 4 with the same key).
    // P6R linear R16 (greedy, k = 8..15 -> R = 9..16; p6r_r16_infra): the verify frame runs the Phase D tree16 route on a
    // LINEAR TreePlan (parent[i] = i - 1, is_tree = 0: the ancestor mask is exactly causal; KV / indexer keys stashed in
    // the tree scratch, GDN conv / recurrence over the parent chain into the 16-row tape) with Fast-Verify and the
    // T16x64 HcRead crossing at 9 rows; the commit frame compacts the accepted prefix (encode_tree16_trunk_commit: fast
    // flip when every draft is accepted) and then runs exactly the R <= 8 MTP tail below (fused or not).
    // P6R T > 0 fusion (k <= kMaxSpecKSampled): the fused chain SAMPLES (Philox key seed ^ kDraftSeedSalt, pos0 =
    // S_next + j + 1: the unfused draft frame's rule) and the next step's draft distributions are computed right after the
    // commit frame (sc.qprobs, owner = this slot); the next step consumes them only for the exact (S, t0, k, T, seed).
    Status spec_step(SequenceKVState* kv, Qwen4SlotState* st, int32_t t0, const SamplingParams* sp, uint64_t seed,
                     uint32_t kk, SpecOut* out, const SpecDebug* dbg = nullptr, const SpecFuse* fz = nullptr) {
        out->toks.clear();
        const uint32_t S = kv->seq_len, Rv = kk + 1u, fm = mc.num_full();
        const bool greedy = sp == nullptr || sp->temperature <= 0.0f;
        Q4_TRY(check_ids(&t0, 1));
        if (kk < 1 || kk > spec_kmax(!greedy) || S == 0 || S + Rv > cfg.max_model_len) {
            st->cached_mtp_valid = false;
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: bad spec step");
        }
        // R = 9..16: only reachable through kmax_lin > 7, i.e. p6r_r16_infra (tree16 kernels + 16-row buffers).
        const bool r16 = Rv > QW4_MAX_ROWS;
        if (r16 && (!p6r_r16_infra || !k.tree16_ready() || !greedy)) {
            st->cached_mtp_valid = false;
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: R > 8 linear spec step without the P6R R16 infra");
        }
        if (p6q_tree_usable(dbg)) {
            // P6Q Tree-MTP (never under strict_rows_exact / DYNAMO_NO_P6Q_MTP_TREE=1: p6q_tree_ready is false there).
            bool done = false;
            Q4_TRY(p6q_tree_step(kv, st, t0, sp, seed, out, dbg, &done));
            if (done) return Status::Ok();
        }
        const uint64_t tail_bytes = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
        const bool want_chain = dbg != nullptr && dbg->chain_ids != nullptr && dbg->chain_ids->empty();
        bool use_cached = !no_m4_fast_mtp && !want_chain && st->cached_mtp_valid && st->cached_S == S &&
                          st->cached_t0 == t0 && st->cached_k == kk;
        if (greedy) {
            use_cached = use_cached && !st->cached_sampled;
        } else {
            // P6R T > 0: same chain only for the same Philox key + temperature, and only while sc.qprobs still holds this
            // slot's cached draft distributions (any other writer resets qprobs_owner).
            use_cached = use_cached && p6r_sampled_fuse_on() && st->cached_sampled && st->cached_temp == sp->temperature &&
                         st->cached_seed == seed && qprobs_owner == st && kk <= kMaxSpecKSampled;
            if (st->cached_mtp_valid) (use_cached ? c_p6r_sampled_hits : c_p6r_sampled_misses).fetch_add(1, std::memory_order_relaxed);
        }
        if (st->cached_mtp_valid && !use_cached) c_cache_miss.fetch_add(1, std::memory_order_relaxed);
        st->cached_mtp_valid = false; // consumed (or stale) either way
        st->cached_df_valid = false;  // an MTP spec step advances the trunk without the drafter ring
        nd16_cache(st).valid = false;
        // HeadScreen draft picks: greedy, screen kernels available, and no full draft logits requested.
        // DynamoQ (no FP8 HeadScreen operand): greedy picks run the rotated Q4-g64 draft head instead.
        const bool screen = greedy && !no_m4_fast_mtp && (screen_allowed() || dq_q4_draft());
        // P6R T > 0 sampled Q4 drafting: exact Mode B target logits stay INT8, while MTP draft logits use 2x smaller Q4-g64 head.
        const bool q4_s_draft = !greedy && !cfg.strict_rows_exact && dq_q4_draft() && !no_p6r_sampled_q4_draft &&
                                (dbg == nullptr || dbg->chain_logits == nullptr);
        Q4_TRY(ensure_cap(*kv, S + Rv, S - 1u));
        refresh_kv_views(*kv);

        auto* md = static_cast<int32_t*>(sc.mdraft.host_ptr);
        int32_t d[kMaxSpecKLinearR16 + 1] = {};
        auto tg = Clock::now();
        if (use_cached) {
            // ---- 1'. drafts from the previous commit frame (MTP row S - 1 and the chain already ran there) -----------
            c_cache_hit.fetch_add(1, std::memory_order_relaxed);
            md[0] = t0;
            for (uint32_t j = 1; j <= kk; ++j) md[j] = d[j] = st->cached_drafts[j - 1u];
        } else {
            // ---- 1. draft frame: MTP row S - 1 (committed: X[S - 1], t0) + k - 1 chained speculative rows ---------
            const bool scr = screen && !want_chain;
            md[0] = t0;
            set_positions(sc.mpos, 0, kk, S);
            const auto t_draft_begin = Clock::now();
            ProfScope pscope_d(this, "mtp_draft");
            Q4_TRY(stream->begin_frame());
            for (uint32_t j = 0; j < kk; ++j) {
                MtpReq r{};
                r.kv = kv; r.st = st; r.c0 = S - 1u + j; r.n = 1; r.from_last_x = j == 0; r.x_row0 = 0;
                r.ids = sc.mdraft.view(uint64_t(j) * 4u, 4u); r.positions = sc.mpos.view(uint64_t(j) * 4u);
                r.mode = Mode::Decode; r.mixer = true; r.use_q4_head = q4_s_draft;
                if (!scr) r.logits = sc.mlogits.view(uint64_t(j) * V * 4u, uint64_t(V) * 4u);
                Q4_TRY(encode_mtp(r));
                if (j == 0) {
                    // The chained rows overwrite MTP tail slots: keep the committed tail for the commit pass.
                    encode_small_copy(tail_view(*st, fm), sc.mtail_keep.view(), tail_bytes, /*pre_barrier=*/false);
                }
                if (greedy) {
                    Q4_TRY(mtp_pick(j, scr, r.logits));
                } else {
                    Q4_TRY(mtp_sample_draft(j, S, seed, sp->temperature, r.logits, kk <= kSampleProbsMaxRows));
                }
                barrier();
            }
            Q4_TRY(prof_finish_frame("mtp_draft_pick", "mtp_draft", t_draft_begin, 0.0));
            if (scr) (use_q4() ? c_q4_drafts : c_screened).fetch_add(kk, std::memory_order_relaxed);
            for (uint32_t j = 1; j <= kk; ++j) d[j] = md[j];
            if (want_chain) {
                dbg->chain_ids->assign(d + 1, d + 1 + kk);
                const float* ml = static_cast<const float*>(sc.mlogits.host_ptr);
                if (dbg->chain_logits != nullptr) dbg->chain_logits->assign(ml, ml + size_t(kk) * V);
            }
        }
        if (dbg != nullptr && dbg->drafts != nullptr) dbg->drafts->insert(dbg->drafts->end(), d + 1, d + 1 + kk);
        if (dbg != nullptr && dbg->oracle != nullptr) {
            // Test draft injection: the first force_accept drafts follow the oracle, the rest are wrong.
            for (uint32_t j = 1; j <= kk; ++j) {
                const int32_t want = (j - 1u) < dbg->oracle_n ? dbg->oracle[j - 1u] : 0;
                d[j] = (j <= dbg->force_accept) ? want : static_cast<int32_t>((uint32_t(want) + 1u) % V);
                md[j] = d[j];
            }
        }
        if (!greedy && !use_cached) {
            if (k.sample_and_probs_ready() && kk <= kSampleProbsMaxRows) {
                qprobs_owner = nullptr;  // Frame 1 already wrote sc.qprobs[0..kk-1] on GPU
            } else {
                // Draft distributions q_j = softmax(l_j / T) (F32) for the exact Mode B acceptance test (fallback).
                draft_qprobs(kk, sp->temperature);
            }
        }

        // ---- 2. verify frame: trunk rows [t0, d1..dk] at S..S+k into the ping-pong state halves ------------------
        auto* ids = static_cast<int32_t*>(sc.ids.host_ptr);
        ids[0] = t0;
        for (uint32_t j = 1; j <= kk; ++j) ids[j] = d[j];
        Q4_TRY(check_ids(ids, Rv));
        set_positions(sc.pos, 0, Rv, S);
        // P6R R = 9..16: linear TreePlan (POD on the stack; parent[i] = i - 1, depth[i] = i, is_tree = 0) -> the tree16
        // trunk route (rows > 8) with causal ancestry; positions S + depth[i] == set_positions above.
        TreePlan lplan{};
        if (r16) {
            Q4_TRY(build_tree_plan_linear(ids, Rv, &lplan));
            set_tree_attn_slots(*kv, lplan, S);
        }
        BufferView E{};
        double ple_ms = 0.0;
        if (mc.ple.present) {
            const auto tp0 = Clock::now();
            const uint32_t si = next_ple_stage();
            E = sc.ple_e[si].view();
            if (r16) {
                Q4_TRY(ple_gather_rows_tree(lplan, st->ple_ctx, ple_row_ids[si].data(),
                                            static_cast<uint16_t*>(sc.ple_e[si].host_ptr)));
            } else {
                Q4_TRY(ple_gather_rows(ids, Rv, st->ple_ctx, ple_row_ids[si].data(),
                                       static_cast<uint16_t*>(sc.ple_e[si].host_ptr)));
            }
            ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        }
        // M5: greedy verify rows (R = k + 1 in the batched-screen range) through the exact batched HeadScreen,
        // unless the caller wants the verify logits. (P6R R16 frames take the tree16 verify's head: BM=16 NAX argmax
        // under Fast-Verify, else logits + argmax.)
        const bool vscr = greedy && !r16 && !no_m5_batch_screen && !dq_screen_ok && screen_allowed() && Rv >= 2u &&
                          Rv <= k.opts().m5_batch_screen_hi && (dbg == nullptr || dbg->logits == nullptr);
        const auto t_ver_begin = Clock::now();
        const std::string vkey = "ver_" + std::to_string(Rv);
        ProfScope pscope_v(this, vkey);
        Q4_TRY(stream->begin_frame());
        Fwd f{};
        f.mode = Mode::Verify; f.rows = Rv; f.kv = kv; f.st = st; f.pos0 = S; f.positions = sc.pos.view();
        f.tree = r16 ? &lplan : nullptr;
        f.batch_nax = p6q_fast_verify_on(Rv);  // P6Q Fast-Verify (DynamoQ, !strict_rows_exact, R >= p6r_fv_min_rows)
        p6q_fv_begin(f.batch_nax);
        p6r_hc_min_frame = r16 ? kP6rR16HcBatchMin : 0u;  // P6R: T16x64 HcRead from 9 rows inside this frame only
        struct HcMinReset {
            uint32_t& v;
            ~HcMinReset() { v = 0u; }
        } hc_min_reset{p6r_hc_min_frame};  // also on an early error return
        Q4_TRY(encode_trunk(f, E));
        {
            const bool mn = verify_mixer_nax(f.batch_nax, Rv);
            Q4_TRY(hc_read(w->mixer, 0, Rv, false, sc.h.view(), mn, nullptr, 0,
                           mn ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64));
        }
        barrier();
        Q4_TRY(prof_split("mixer"));
        const bool want_vlogits = dbg != nullptr && dbg->logits != nullptr;
        if (vscr) {
            Q4_TRY(batch_screen(Rv)); // greedy ids -> sc.am_ids
        } else if (greedy && !want_vlogits && can_dq_lm_head_argmax(Rv)) {
            Q4_TRY(head_argmax_greedy(sc.h.view(), Rv));
        } else if (greedy && !want_vlogits && f.batch_nax && can_dq_nax_lm_head_argmax(Rv)) {
            Q4_TRY(head_nax_argmax_greedy(sc.h.view(), Rv));
        } else {
            Q4_TRY(verify_head_logits(f.batch_nax, sc.h.view(), sc.logits.view(), Rv));
            barrier();
            if (greedy) {
                ArgmaxArgs am{};
                am.logits = sc.logits.view(); am.ids = sc.am_ids.view(); am.vals = sc.am_vals.view(); am.rows = Rv;
                am.vocab = V;
                Q4_TRY(k.argmax(*stream, am));
            } else {
                ModeBArgs mb{};
                mb.logits = sc.logits.view(); mb.q_probs = sc.qprobs.view(); mb.drafts = sc.mdraft.view(4u);
                mb.tokens = sc.mb_tokens.view(); mb.count = sc.mb_count.view(); mb.rows = Rv; mb.vocab = V;
                mb.seed = seed; mb.pos0 = S; mb.temperature = sp->temperature; mb.n_seq = 1;
                mb.scratch = sc.samp_scratch.view();
                Q4_TRY(k.spec_verify_mode_b(*stream, mb));
            }
        }
        p6q_fv_end();
        p6r_hc_min_frame = 0u;
        Q4_TRY(prof_finish_frame("lm_head", vkey, t_ver_begin, ple_ms));
        (void)tg;
        uint32_t m = 0; // committed trunk rows (t0 + accepted drafts)
        if (greedy) {
            // Longest accepted prefix (== tree_verify_greedy on the linear R16 plan: tip node m - 1, trunk leaf Rv - 1).
            const auto* am = static_cast<const int32_t*>(sc.am_ids.host_ptr);
            uint32_t a = 0;
            while (a < kk && d[a + 1u] == am[a]) ++a;
            for (uint32_t i = 0; i < a; ++i) out->toks.push_back(d[i + 1u]);
            out->toks.push_back(am[a]);
            m = a + 1u;
        } else {
            const auto* tk = static_cast<const int32_t*>(sc.mb_tokens.host_ptr);
            m = std::clamp<uint32_t>(static_cast<const uint32_t*>(sc.mb_count.host_ptr)[0], 1u, Rv);
            for (uint32_t i = 0; i < m; ++i) out->toks.push_back(tk[i]);
        }
        Q4_TRY(check_ids(out->toks.data(), static_cast<uint32_t>(out->toks.size())));
        if (dbg != nullptr && dbg->logits != nullptr) {
            const float* l = static_cast<const float*>(sc.logits.host_ptr);
            dbg->logits->insert(dbg->logits->end(), l, l + size_t(m) * V);
        }

        // ---- M4: will the caller run another spec step, and with which k? (decided on the CPU before frame 3) ----
        const uint32_t S_next = S + m;
        const int32_t t_next = out->toks.back();
        uint32_t next_k = 0;
        // P6R: T > 0 fuses too (sampled chain + cached draft distributions; DYNAMO_NO_P6R_SAMPLED_FUSE=1 -> unfused).
        bool fuse = fz != nullptr && !no_m4_fast_mtp && (greedy || p6r_sampled_fuse_on()) && st->with_mtp &&
                    rt_spec.load(std::memory_order_relaxed) &&
                    (dbg == nullptr || dbg->chain_ids == nullptr || !dbg->chain_ids->empty()) &&
                    S_next + 2u <= cfg.max_model_len && !spec_finishes(*fz, out->toks);
        if (fuse) {
            // Exactly the caller's next-step formulas (spec_decode: next_adaptive_k then spec_k, both with the request's
            // sampled bound) so the next step's (S, t0, k) hits the cache.
            const uint32_t nak = fz->adaptive ? next_adaptive_k(fz->adaptive_k, kk, m - 1u, !greedy) : fz->adaptive_k;
            next_k = spec_k_at(nak, S_next, !greedy);
            // Pages for the next chain's MTP rows (cache index up to S_next + next_k - 2) + next verify headroom.
            // A full pool only skips the fusion: the unfused commit writes rows < S + Rv, already allocated.
            const uint32_t need = std::min<uint32_t>(cfg.max_model_len, S_next + next_k + 1u);
            fuse = next_k >= 1u && ensure_cap(*kv, need, S).ok();
            if (fuse) refresh_kv_views(*kv);
        }
        const bool fscr = fuse && screen;

        // ---- 3. commit frame: replay m rows into the state halves, ring commits, tails, MTP rows -----------------
        auto* mi = static_cast<int32_t*>(sc.mids.host_ptr);
        for (uint32_t j = 0; j + 1u < m; ++j) mi[j] = ids[j + 1u];
        if (fuse) mi[m - 1u] = t_next;
        // MTP rows S..S+m-1 (+ chain rows S_next..S_next+next_k-2) sit at contiguous RoPE positions S+1...
        set_positions(sc.mpos, 0, fuse ? m + next_k - 1u : m, S + 1u);
        const auto t_com_begin = Clock::now();
        ProfScope pscope_c(this, "mtp_commit");
        Q4_TRY(stream->begin_frame());
        const uint32_t Hv = mc.lin_v_heads, Hk = mc.lin_k_heads, C = mc.gdn_conv_dim(), ih = mc.idx_heads;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv), qk_w = (ih + 1u) * 128u;
        const uint64_t cs = uint64_t(3) * C * 2, ss = uint64_t(Hv) * 128u * 128u * 4u;
        if (r16) {
            // P6R R = 9..16: the verify stashed KV / indexer keys in the tree scratch and wrote no conv / PLE ring_out ->
            // tree16 commit of the contiguous accepted prefix 0..m-1 (GDN fast flip when every draft was accepted).
            std::array<uint8_t, kMaxTreeRows> chain{};
            for (uint32_t i = 0; i < m; ++i) chain[i] = static_cast<uint8_t>(i);
            Q4_TRY(encode_tree16_trunk_commit(kv, st, chain, m, S, /*fast_flip=*/m == Rv, /*chain_cont=*/true));
            barrier();  // the MTP rows below reuse sc.qk (the commit's gathered indexer keys) and the KV pool rows
        } else if (!no_m5_replay_all) {
            // M5: one launch each for every full layer's tail commit and every GDN layer's replay / conv ring commit
            // (layer l == the single-layer call on the l-th sub-buffer; all independent, as in the per-layer loop).
            if (fm > 0) {
                QsaTailCommitAllArgs ta{};
                ta.k_rows = sc.ikeep.view(uint64_t(ih) * 128u * 2u); ta.tail = st->qsa_tail.view();
                ta.layers = fm; ta.k_layer_stride = verify_keep_rows() * qk_w * 2u;
                ta.tail_layer_stride = QW4_QSA_RATIO * QW4_QSA_DIM * 2u; ta.pos0 = S; ta.accepted = m; ta.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit_all(*stream, ta));
            }
            if (mc.num_gdn() > 0 && m < Rv) {
                GdnReplayAllArgs ra{};
                ra.tape = st->gdn_tape.view(); ra.state_in = st->gdn_state[st->gdn_cur].view();
                ra.state_out = st->gdn_state[st->gdn_cur ^ 1u].view(); ra.layers = mc.num_gdn();
                ra.tape_layer_stride = gdn_tape_rows() * trb; ra.state_layer_stride = static_cast<uint32_t>(ss);
                ra.accepted = m; ra.hv = Hv; ra.hk = Hk; ra.tape_row_bytes = trb;
                Q4_TRY(k.gdn_replay_all(*stream, ra));
                RingCommitAllArgs rc{};
                rc.old_state = st->gdn_conv[st->conv_cur].view(); rc.rows = st->gdn_tape.view();
                rc.new_state = st->gdn_conv[st->conv_cur ^ 1u].view(); rc.layers = mc.num_gdn();
                rc.state_layer_stride = static_cast<uint32_t>(cs); rc.rows_layer_stride = gdn_tape_rows() * trb;
                rc.lags = 3; rc.channels = C; rc.accepted = m; rc.src_row_bytes = trb;
                rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.ring_commit_all(*stream, rc));
            }
            c_replay_all.fetch_add(1, std::memory_order_relaxed);
        }
        for (uint32_t l = 0; l < mc.num_layers && no_m5_replay_all && !r16; ++l) {
            const LayerWeights& L = w->layers[l];
            if (L.full) {
                QsaTailCommitArgs tc{};
                tc.k_rows = sc.ikeep.view(uint64_t(L.sub) * verify_keep_rows() * qk_w * 2u + uint64_t(ih) * 128u * 2u);
                tc.tail = tail_view(*st, L.sub); tc.pos0 = S; tc.accepted = m; tc.k_stride = qk_w;
                Q4_TRY(k.qsa_tail_commit(*stream, tc));
            } else if (m < Rv) {
                GdnReplayArgs ra{};
                ra.tape = tape_view(*st, L.sub); ra.state_in = st->gdn_state[st->gdn_cur].view(L.sub * ss, ss);
                ra.state_out = st->gdn_state[st->gdn_cur ^ 1u].view(L.sub * ss, ss); ra.accepted = m; ra.hv = Hv;
                ra.hk = Hk; ra.tape_row_bytes = trb;
                Q4_TRY(k.gdn_replay(*stream, ra));
                RingCommitArgs rc{};
                rc.old_state = st->gdn_conv[st->conv_cur].view(L.sub * cs, cs); rc.rows = tape_view(*st, L.sub);
                rc.new_state = st->gdn_conv[st->conv_cur ^ 1u].view(L.sub * cs, cs); rc.lags = 3; rc.channels = C;
                rc.accepted = m; rc.src_row_bytes = trb; rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                Q4_TRY(k.ring_commit(*stream, rc));
            }
        }
        if (mc.ple.present && m < Rv && !r16) {
            RingCommitArgs rc{};
            rc.old_state = st->ple_ring[st->ple_cur].view(); rc.rows = sc.ple_gn.view();
            rc.new_state = st->ple_ring[st->ple_cur ^ 1u].view(); rc.lags = QW4_PLE_CONV_LAGS; rc.channels = W;
            rc.accepted = m; rc.src_row_bytes = W * 2u; rc.src_off_bytes = 0;
            Q4_TRY(k.ring_commit(*stream, rc));
        }
        if (!use_cached) {
            // Committed MTP tail [0, S) (the draft chain overwrote it). With cached drafts the draft frame never ran:
            // the tail still holds [0, S), restored at the end of the previous (fused) commit frame.
            encode_small_copy(sc.mtail_keep.view(), tail_view(*st, fm), tail_bytes, /*pre_barrier=*/true);
        }
        Q4_TRY(prof_split("spec_replay"));
        if (!fuse) {
            MtpReq r{};
            r.kv = kv; r.st = st; r.c0 = S; r.n = m - 1u; r.from_last_x = false; r.x_row0 = 0;
            r.save_row = static_cast<int32_t>(m - 1u); r.ids = sc.mids.view(); r.positions = sc.mpos.view();
            r.mode = Mode::Decode;
            Q4_TRY(encode_mtp(r));
        } else {
            // M4 fused: MTP rows S..S+m-1 (row m - 1 pairs X[S_next - 1] with t_next == the next draft frame's row 0)
            // -> draft d'1 from the last row, then the chain rows S_next.. -> d'2..d'next_k.
            MtpReq r{};
            r.kv = kv; r.st = st; r.c0 = S; r.n = m; r.from_last_x = false; r.x_row0 = 0;
            r.save_row = static_cast<int32_t>(m - 1u); r.ids = sc.mids.view(); r.positions = sc.mpos.view();
            r.mode = Mode::Decode; r.mixer = true; r.mixer_last = true; r.use_q4_head = q4_s_draft;
            if (!fscr) r.logits = sc.mlogits.view(0, uint64_t(V) * 4u);
            Q4_TRY(encode_mtp(r));
            // Greedy: HeadScreen / argmax pick. P6R T > 0: GPU sample_and_probs (ids + q_probs) at S = S_next.
            auto pick_next = [&](uint32_t j, const BufferView& lg) -> Status {
                return greedy ? mtp_pick(j, fscr, lg)
                              : mtp_sample_draft(j, S_next, seed, sp->temperature, lg, next_k <= kSampleProbsMaxRows);
            };
            Q4_TRY(pick_next(0, r.logits));
            barrier();
            // Committed tail [0, S_next): kept for the next step's commit (the chain below overwrites it).
            encode_small_copy(tail_view(*st, fm), sc.mtail_next.view(), tail_bytes, /*pre_barrier=*/false);
            for (uint32_t j = 1; j < next_k; ++j) {
                MtpReq rj{};
                rj.kv = kv; rj.st = st; rj.c0 = S_next - 1u + j; rj.n = 1; rj.from_last_x = false;
                rj.x_row0 = j == 1u ? m - 1u : 0u; // the fused row's MTP stream sits at sc.X row m - 1
                rj.ids = sc.mdraft.view(uint64_t(j) * 4u, 4u); rj.positions = sc.mpos.view(uint64_t(m - 1u + j) * 4u);
                rj.mode = Mode::Decode; rj.mixer = true; rj.use_q4_head = q4_s_draft;
                if (!fscr) rj.logits = sc.mlogits.view(uint64_t(j) * V * 4u, uint64_t(V) * 4u);
                Q4_TRY(encode_mtp(rj));
                Q4_TRY(pick_next(j, rj.logits));
                barrier();
            }
            encode_small_copy(sc.mtail_next.view(), tail_view(*st, fm), tail_bytes, /*pre_barrier=*/false);
        }
        Q4_TRY(prof_finish_frame("mtp_commit_tail", "mtp_commit", t_com_begin, 0.0));
        kv->seq_len = S + m;
        if (mc.num_gdn() > 0) {
            st->gdn_cur ^= 1u;
            st->conv_cur ^= 1u;
        }
        if (mc.ple.present) st->ple_cur ^= 1u;
        advance_ple_ctx(*st, ids, m);
        st->mtp_ready = true;
        if (fuse) {
            for (uint32_t j = 0; j < next_k; ++j) st->cached_drafts[j] = md[j + 1u];
            st->cached_S = S_next;
            st->cached_t0 = t_next;
            st->cached_k = next_k;
            st->cached_sampled = !greedy;
            st->cached_temp = greedy ? 0.0f : sp->temperature;
            st->cached_seed = greedy ? 0u : seed;
            if (!greedy) {
                // P6R: when sample_and_probs_ready(), Frame 3 already wrote sc.qprobs rows 0..next_k-1 on GPU;
                // else fall back to host softmax.
                if (!k.sample_and_probs_ready() || next_k > kSampleProbsMaxRows) {
                    draft_qprobs(next_k, sp->temperature);
                }
                qprobs_owner = st;
                c_p6r_sampled_fused.fetch_add(1, std::memory_order_relaxed);
            }
            st->cached_mtp_valid = true;
            c_fused.fetch_add(1, std::memory_order_relaxed);
            if (fscr) (use_q4() ? c_q4_drafts : c_screened).fetch_add(next_k, std::memory_order_relaxed);
        }
        if (r16) {
            c_p6r_r16_steps.fetch_add(1, std::memory_order_relaxed);
            c_p6r_r16_rows.fetch_add(Rv, std::memory_order_relaxed);
            if (fuse) c_p6r_r16_fused.fetch_add(1, std::memory_order_relaxed);
        }
        for (uint32_t mx = c_p6r_max_rows.load(std::memory_order_relaxed);
             Rv > mx && !c_p6r_max_rows.compare_exchange_weak(mx, Rv, std::memory_order_relaxed);) {
        }
        out->k = kk;
        out->accepted = m - 1u;
        return Status::Ok();
    }

    // =========================================================================================================
    // Slots / prompts
    // =========================================================================================================
    Status acquire(uint32_t seq_id, SequenceKVState** kv, Qwen4SlotState** st, uint32_t* idx) {
        *kv = nullptr;
        flush_deferred();  // R2: a new sequence sees every finished request's prefix and may need its slot
        if (fail_next_acquire.exchange(false)) return Status::Err(ErrorCode::Busy, "qwen4: injected acquire failure");
        Status as = mgr->acquire_slot(seq_id, kv);
        if ((!as.ok() || *kv == nullptr) && !deferred.empty()) {
            flush_deferred();
            as = mgr->acquire_slot(seq_id, kv);
        }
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
        (*st)->cached_df_valid = false;  // Qwen4SlotState::reset predates the P6i drafter cache
        nd16_cache(*st).valid = false;
        nd16_cache(*st).carry_valid = false;  // P6T: never carry a previous request's draft into this one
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
            (*st)->cached_df_valid = false;  // a restore rewrites the recurrent state (the codec predates the P6i cache)
            nd16_cache(*st).valid = false;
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
        if (!qwen4_mtp_resume_safe(m->matched_tokens, pt)) (*st)->mtp_ready = false;
        std::lock_guard<std::mutex> lk(state_mu);
        metrics.prefix_cache_queries_tot += 1;
        if (m->matched_tokens > 0) metrics.prefix_cache_hits_total += 1;
        return Status::Ok();
    }

    void prefill_init(PrefillJob& j, bool capture) {
        const uint32_t ns = (j.P / kResumeGranularity) * kResumeGranularity;
        // Without ring snapshots a Qwen4 prefix is never resumable (GDN / conv / PLE / QSA state live only in the
        // snapshot), so nothing is inserted into the radix tree at all (matches Inkling, roadmap §6.5).
        // P6k: a prompt of 65..127 tokens only has the 64-row prefix to snapshot; the extra capture splits the prefill
        // into two passes for a prefix too short to pay back, so it is skipped (P == 64 and P >= 128 unchanged).
        j.cap_at = (capture && snapshots_enabled() && ns > j.start && (no_p6k_min_snap || ns >= 128u || j.P == ns)) ? ns : 0u;
        j.pos = j.start;
        // R2: stage the checkpoint inside the pass that crosses it. No staging memory -> the eager split path.
        j.staged = j.cap_at != 0 && !no_q4_r2_snap && j.st->ensure_staged(*dev, mc).ok();
        j.cap_pending = j.extend_pending = false;
        j.mtp_logged = j.start > 0 ? j.start - 1u : 0u;
        // P6: the drafter ring is not part of the prefix snapshot -> a resumed prompt starts with a hole below start.
        if (df != nullptr) df->reset_slot(state_index(j.st), j.start);
        if (nd16 != nullptr) nd16->reset_slot(state_index(j.st), j.start);
    }

    // Largest prompt pass: R, plus (R2) a < 64-row prompt tail absorbed into the last chunk. RX covers it.
    uint32_t max_pass_rows() const noexcept { return no_q4_r2_snap ? R : R + kResumeGranularity - 1u; }

    // Export + radix / SSD insertion of the job's snapshot (the slot must still hold its pages).
    Status capture_job(const PrefillJob& j) {
        // Only the pages completed by THIS sequence ([start / pt, cap_at / pt)) are mirrored: full pages
        // below start / pt are shared radix pages restored by the lookup and must never be written.
        Q4_TRY(codec->mirror_qsa_keys_to_pool(*j.kv, j.start, j.cap_at,
                                              j.dbg != nullptr ? &j.dbg->mirrored_page_ids : nullptr));
        // The page below start / pt that this job copy-on-wrote (MTP row start - 1 rewritten) is private to
        // the slot: mirror its MTP-layer QSA keys too, so its KV and index planes agree once inserted.
        if (j.mtp_cow_page >= 0 && uint32_t(j.mtp_cow_page) < j.start / pt && codec->with_mtp()) {
            Q4_TRY(codec->mirror_mtp_qsa_keys_page(*j.kv, uint32_t(j.mtp_cow_page),
                                                   j.dbg != nullptr ? &j.dbg->mtp_cow_mirrored_page_ids : nullptr));
        }
        Status s = mgr->capture_prompt_snapshot(*j.kv, *stream, j.ids, j.cap_at);
        j.st->staged.valid = false;
        return s;
    }

    // MTP row P - 1 paired with the first generated token, for a snapshot at the prompt end (see mtp_extend).
    Status extend_job(PrefillJob& j) {
        if (!j.extend_pending) return Status::Ok();
        j.extend_pending = false;
        return j.st->with_mtp && j.st->mtp_ready ? mtp_extend(j.kv, j.st, j.P - 1u, j.tok) : Status::Ok();
    }

    // R2: run the captures of finished requests and release their slots. Called when nothing decodes or prefills, before
    // any slot is acquired, when the deferred queue hits its bound, and at shutdown, so a steadily decoding request is
    // never stalled and continuous traffic cannot starve slots. A failed capture only loses a cache entry: the request
    // it belongs to has already completed.
    void flush_one_deferred() {
        if (deferred.empty()) return;
        DeferredSnap d = std::move(deferred.front());
        deferred.pop_front();
        d.j.ids = d.ids.data();
        Status s = extend_job(d.j);
        if (s.ok()) s = capture_job(d.j);
        if (!s.ok()) std::fprintf(stderr, "warning: qwen4: prefix snapshot skipped: %s\n", s.message.c_str());
        mgr->release_slot(d.seq_id);
    }

    void flush_deferred() {
        while (!deferred.empty()) {
            flush_one_deferred();
        }
    }

    Status ensure_dumps() {
        if (sc.dump.valid()) return Status::Ok();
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
        return Status::Ok();
    }

    void collect_debug(const PassReq& p, bool all_rows, DebugForwardResult* dbg) {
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
            // run_pass advanced ple_stage past the buffer it filled (a pending prefetch of the next chunk targets the
            // other staging buffer and its own row-id array).
            const uint32_t used = (ple_stage + kPleStagingBuffers - 1u) % kPleStagingBuffers;
            for (uint32_t r = 0; r < p.rows; ++r) {
                for (uint32_t h = 0; h < nh; ++h) {
                    dbg->ple_rows.push_back(ple_row_ids[used][size_t(r) * QW4_PLE_HEADS + h]);
                }
            }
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

    // Prompt rows [pos, P) in passes of <= R rows on the 64 grid (at most `budget` rows this call), split at
    // floor64(P) for the snapshot capture and (NAX) so a < 16-row prompt tail always runs alone on the IEEE kernels.
    // `on_rows(abs_row0, n, logits)` receives every row's logits when all_rows; otherwise the final pass picks the
    // first generated token into j.tok.
    // M5: while the GPU runs a pass, the pool gathers the PLE rows of the job's predicted next pass (same split
    // rules; budget left in this call, else R). The prefetch is joined on every exit and only consumed after a
    // content check, so a wrong prediction or an interleaved decode step merely costs a synchronous gather.
    template <class OnRows>
    Status prefill_run(PrefillJob& j, uint32_t budget, OnRows&& on_rows) {
        struct JoinPrefetch {
            Impl* I;
            ~JoinPrefetch() { I->ple_prefetch_wait(); }
        } join{this};
        const uint32_t P = j.P;
        const uint32_t f64 = (P / kResumeGranularity) * kResumeGranularity;
        // R2: a >= 16-row tail runs inside the last chunk's pass (0-bit == its own pass: the NAX kernels are row-exact
        // across 64-grid pass splits). A 1..15-row tail keeps its own pass: it runs on the IEEE kernels, and a prompt
        // resumed at floor64(P) could not reproduce NAX rows there.
        const bool single = !no_q4_r2_snap && nax_enabled() && (P - f64) >= kNaxMinRows;
        auto pass_end = [&](uint32_t pos, uint32_t bud) {
            uint32_t end = std::min(P, pos + std::min(R, bud));
            if (single && !j.collect && end == f64 && pos < f64) end = P;
            if (j.cap_at != 0 && pos < j.cap_at && end > j.cap_at && !(single && j.staged)) end = j.cap_at;
            if (nax_enabled() && (P - f64) < kNaxMinRows && pos < f64 && end > f64) end = f64;
            return end;
        };
        while (j.pos < j.P && budget > 0) {
            const uint32_t pos = j.pos;
            const uint32_t end = pass_end(pos, budget);
            budget -= std::min(budget, end - pos);
            const bool last = end == P;
            PassReq p{};
            p.kv = j.kv; p.st = j.st; p.ids = j.ids + pos; p.pos0 = pos; p.rows = end - pos;
            p.collect = j.collect; p.mtp = j.mtp; p.mtp_mixer = j.collect_mtp; p.screen = j.screen;
            p.screened = &j.screened;
            // P6W: direct_kv_ingest drafters (nd16-v2/v3) compute each ring row independently of prior rows, so prompt
            // rows strictly older than P - sliding_window are overwritten before the first draft and can be skipped
            // (0-bit identical ring state for [P - win, P)).
            if (nd16 != nullptr && nd16->config().direct_kv_ingest && !no_p6w_ingest_skip) {
                const uint32_t win = nd16->config().sliding_window;
                if (P > win) {
                    const uint32_t keep_lo = P - win;
                    if (end <= keep_lo) {
                        p.skip_ingest = true;
                    } else if (pos < keep_lo) {
                        p.ingest_start_row = keep_lo - pos;
                    }
                }
            }
            if (!last && mc.ple.present && !no_m5_ple_opt) {
                const uint32_t next_end = pass_end(end, budget > 0 ? budget : R);
                if (next_end - end >= kPleParallelMinRows) {
                    p.ple_next_ids = j.ids + end;
                    p.ple_next_rows = next_end - end;
                }
            }
            if (j.mtp && j.cap_at != 0 && end == j.cap_at && end < P) p.mtp_next_tok = j.ids[end];
            const bool crosses = j.cap_at != 0 && pos < j.cap_at && end >= j.cap_at;
            if (crosses && j.staged) p.snap_pos = j.cap_at;
            if (j.collect) Q4_TRY(ensure_dumps());
            MtpRun mr{};
            if (j.all_rows) {
                p.head = Head::All;
                Q4_TRY(run_pass(p, nullptr, &mr));
            } else if (last) {
                Q4_TRY(pass_and_pick(p, j.sp, j.seed, &j.tok, &mr));
            } else {
                Q4_TRY(run_pass(p, nullptr, &mr));
            }
            if (mr.cow_page >= 0) j.mtp_cow_page = mr.cow_page;
            if (j.collect_mtp && j.dbg != nullptr && mr.n > 0) {
                // MTP warm-row logits (debug): rows c >= mtp_logged (a capture extension row is recomputed once).
                for (uint32_t r0 = 0; r0 < mr.n; r0 += kLogitRowBlock) {
                    const uint32_t n = std::min(kLogitRowBlock, mr.n - r0);
                    Q4_TRY(logits_block(sc.mh, r0, n, sc.mlogits));
                    const auto* l = static_cast<const float*>(sc.mlogits.host_ptr);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t c = mr.c0 + r0 + i;
                        if (c < j.mtp_logged) continue;
                        j.dbg->mtp_logits.insert(j.dbg->mtp_logits.end(), l + size_t(i) * V, l + size_t(i + 1) * V);
                        j.mtp_logged = c + 1u;
                    }
                }
            }
            if (j.all_rows) {
                for (uint32_t r0 = 0; r0 < p.rows; r0 += kLogitRowBlock) {
                    const uint32_t n = std::min(kLogitRowBlock, p.rows - r0);
                    Q4_TRY(logits_block(sc.h, r0, n, sc.logits));
                    on_rows(pos + r0, n, static_cast<const float*>(sc.logits.host_ptr));
                }
                if (last) {
                    // Last evaluated block holds the last prompt row at index (rows - 1) % block.
                    j.tok = cpu_argmax(static_cast<const float*>(sc.logits.host_ptr) +
                                       size_t((p.rows - 1u) % kLogitRowBlock) * V);
                }
            }
            if (j.collect && j.dbg != nullptr) collect_debug(p, j.all_rows, j.dbg);
            if (crosses) {
                j.extend_pending = end == P && j.cap_at == P && j.mtp && j.st->with_mtp && j.st->mtp_ready;
                j.cap_pending = j.staged && j.defer;
                if (!j.cap_pending) {
                    Q4_TRY(extend_job(j));
                    Q4_TRY(capture_job(j));
                }
            }
            j.pos = end;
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
            const DeferredSnapDecision dec = qwen4_finish_deferred_policy(a.pj.cap_pending, fr, states.size());
            if (dec.queue_deferred) {
                // R2: the slot keeps its pages until flush_deferred() has exported the prefix snapshot.
                a.pj.cap_pending = false;
                a.pj.sp = nullptr;
                c_r2_deferred.fetch_add(1, std::memory_order_relaxed);
                deferred.push_back(DeferredSnap{a.seq_id, std::move(a.req.prompt_tokens), a.pj});
                while (deferred.size() > dec.max_deferred_queued) {
                    flush_one_deferred();
                }
            } else {
                a.pj.cap_pending = false;
                a.pj.extend_pending = false;
                a.pj.sp = nullptr;
                if (dec.discard_staged && a.st != nullptr) a.st->staged.valid = false;
                mgr->release_slot(a.seq_id);
            }
            a.kv = nullptr;
            set_status(a.state_idx, false, 0, 0, 0);
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running = metrics.requests_running > 0 ? metrics.requests_running - 1 : 0;
        }
        a.done = true;
        if (a.cb) a.cb(ev);
        if (a.cas && a.cas->morph() != nullptr && morph_corpus != nullptr && fr != FinishReason::Error && a.gen > 1u) {
            // The last token may be a stop token: never learn it. Bounded so a long prompt cannot stall the worker.
            constexpr size_t kMaxPublish = 16384;
            const size_t n = a.toks.size() - 1u, take = std::min(n, kMaxPublish);
            morph_corpus->publish_sequence(std::span<const int32_t>(a.toks.data() + (n - take), take));
        }
    }

    // Emit one generated token; returns true when the request finished.
    bool emit(Active& a, int32_t tok) {
        a.toks.push_back(tok);
        a.gen += 1;
        if (a.cas) a.cas->ingest(&tok, 1);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.generation_tokens_total += 1;
        }
        set_status(a.state_idx, true, a.prompt_len, a.m.cached_tokens, a.gen);
        const bool cancelled = a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed);
        FinishReason fr = FinishReason::None;
        if (is_stop(tok, a.req.sampling, a.gen)) fr = FinishReason::Stop;
        else if (cancelled) fr = FinishReason::Cancelled;
        else {
            // Context limit per EMITTED token (not kv->seq_len: a spec step commits m rows before its m tokens are
            // emitted): this token sits at position prompt_len + gen - 1, so the sequence is full once
            // prompt_len + gen == max_model_len -- the same token for spec Off and Mtp.
            const uint32_t trunk_len = a.prompt_len + a.gen - 1u;
            if (a.gen >= a.req.sampling.max_tokens || trunk_len + 1u >= cfg.max_model_len) fr = FinishReason::Length;
        }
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

    // Admission: slot + prefix lookup; the prompt itself runs in prefill chunks interleaved with decode steps.
    void admit(Pending&& pd) {
        active.emplace_back();
        Active& a = active.back();
        a.req = std::move(pd.req);
        a.cb = std::move(pd.cb);
        a.t0 = Clock::now();
        const uint32_t P = static_cast<uint32_t>(a.req.prompt_tokens.size());
        a.prompt_len = P;
        a.m.prompt_tokens = P;
        a.seed = dynamo::cache::resolve_engine_request_seed(a.req.sampling, a.req.request_id);
        a.k = std::min<uint32_t>(4u, kmax);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running += 1;
            metrics.prompt_tokens_total += P;
        }
        if (P == 0 || P + 1u > cfg.max_model_len) {
            finish(a, FinishReason::Error, {}, P == 0 ? "qwen4: empty prompt" : "qwen4: prompt exceeds max_model_len");
            return;
        }
        if (a.req.sampling.max_tokens == 0) {
            finish(a, FinishReason::Length, {});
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
        if (!st.ok() || a.kv == nullptr) {
            finish(a, FinishReason::Error, {}, st.ok() ? "qwen4: slot lost" : st.message);
            return;
        }
        a.m.cached_tokens = m.matched_tokens;
        a.m.ssd_load_ms = m.ssd_load_ms;
        a.m.ssd_read_bytes = m.ssd_read_bytes;
        set_status(a.state_idx, true, P, m.matched_tokens, 0);
        PrefillJob& j = a.pj;
        j.kv = a.kv; j.st = a.st; j.ids = a.req.prompt_tokens.data(); j.P = P; j.start = m.matched_tokens;
        j.mtp = mtp_active; j.sp = &a.req.sampling; j.seed = a.seed;
        j.screen = true; // serving: the greedy first token may come from the prompt-end HeadScreen
        j.defer = true;  // R2: token 0 first, prefix snapshot export after the request
        prefill_init(j, /*capture=*/true);
        a.prefilling = true;
    }

    // One prefill chunk (<= budget rows); on prompt completion emits the first token.
    void prefill_step(Active& a, uint32_t budget) {
        if (a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed)) {
            finish(a, FinishReason::Cancelled, {});
            return;
        }
        // Defensive: the job's views always point into THIS Active's request.
        a.pj.sp = &a.req.sampling;
        a.pj.ids = a.req.prompt_tokens.data();
        Status st = prefill_run(a.pj, budget, [](uint32_t, uint32_t, const float*) {});
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return;
        }
        if (a.pj.pos < a.pj.P) return;
        a.prefilling = false;
        a.m.prompt_ms = ms_since(a.t0);
        a.t_dec = Clock::now();
        a.toks = a.req.prompt_tokens;
        a.toks.reserve(size_t(a.prompt_len) + std::min<uint32_t>(a.req.sampling.max_tokens, cfg.max_model_len) + 1u);
        if (p6_spec_active()) {
            // P6 Tier-0 cascade of this request: the automaton sees the prompt and then every emitted token.
            if (SuffixCascade::create(p6_cascade_config(), p6_suffix_on && p6_has_suffix(), &a.cas).ok()) {
                // R2 MorphSpec: greedy only. Its drafts depend on earlier requests (shared corpus), which would change
                // what a seeded T > 0 request samples.
                if (a.state_idx < morph.size() && a.cas->suffix_enabled() && !sampled_sp(&a.req.sampling)) {
                    armature::cache::MorphSpecDrafter* md = morph[a.state_idx].get();
                    std::vector<int32_t> stops = p6_cascade_config().stop_ids;
                    stops.insert(stops.end(), a.req.sampling.stop_token_ids.begin(), a.req.sampling.stop_token_ids.end());
                    md->reset();
                    md->set_stop_ids(stops);
                    a.cas->attach_morph(md);
                    md->ingest_prompt(a.toks);
                } else {
                    a.cas->ingest(a.toks.data(), a.toks.size());
                }
            }
        }
        if (emit(a, a.pj.tok)) return;
        // R2: the snapshot's last MTP row, before any decode step moves the MTP state on.
        if (a.pj.cap_pending) st = extend_job(a.pj);
        if (!st.ok()) finish(a, FinishReason::Error, {}, st.message);
    }

    void spec_decode(Active& a) {
        SpecOut so;
        const bool sampled = sampled_sp(&a.req.sampling);  // T > 0: k <= kMaxSpecKSampled (R <= 8 GPU Mode B)
        const uint32_t kk = spec_k(a.k, *a.kv, sampled);
        // Test hook (debug_set_spec_oracle): drafts follow the oracle (indexed by generated-token count).
        SpecDebug sd{};
        const SpecDebug* sdp = nullptr;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!dbg_oracle.empty()) dbg_oracle_view = dbg_oracle;
            else dbg_oracle_view.clear();
            sd.force_accept = dbg_force_accept;
        }
        if (!dbg_oracle_view.empty()) {
            const uint32_t g = a.gen;
            sd.oracle = g < dbg_oracle_view.size() ? dbg_oracle_view.data() + g : nullptr;
            sd.oracle_n = g < dbg_oracle_view.size() ? static_cast<uint32_t>(dbg_oracle_view.size()) - g : 0u;
            static const int32_t kNone = 0;
            if (sd.oracle == nullptr) sd.oracle = &kNone; // exhausted: every draft is wrong
            sdp = &sd;
        }
        SpecFuse fz{};
        fz.adaptive_k = a.k; fz.adaptive = true; fz.sp = &a.req.sampling; fz.prompt_len = a.prompt_len; fz.gen = a.gen;
        fz.cancel = a.req.cancel_flag ? a.req.cancel_flag.get() : nullptr;
        Status st = spec_step(a.kv, a.st, a.toks.back(), &a.req.sampling, a.seed, kk, &so, sdp, &fz);
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return;
        }
        clamp_to_delivery(&fz, &so);
        a.m.spec_steps += 1;
        a.m.spec_proposed += so.k;
        a.m.spec_accepted += so.accepted;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_drafts_total += 1;
            metrics.spec_draft_tokens_total += so.k;
            metrics.spec_accepted_total += so.accepted;
        }
        a.k = next_adaptive_k(a.k, so.k, so.accepted, sampled); // same rule the fused commit frame predicted
        for (int32_t t : so.toks) {
            if (emit(a, t)) return;
        }
    }

    // P6 cascade step of a single decoding request. Returns true when the step was handled (tokens emitted or the
    // request finished); false => the caller runs a plain R = 1 step.
    bool p6_decode(Active& a) {
        SpecOut so;
        DraftTier tier = DraftTier::None;
        // P6i: lets a DFlash2 verify predict (stop token / max_tokens / context / cancel) whether another step follows.
        SpecFuse fz{};
        fz.sp = &a.req.sampling; fz.prompt_len = a.prompt_len; fz.gen = a.gen;
        fz.cancel = a.req.cancel_flag ? a.req.cancel_flag.get() : nullptr;
        Status st = p6_cascade_step(*a.cas, a.kv, a.st, a.toks.back(), &a.req.sampling, a.seed, &so, &tier, nullptr, &fz);
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return true;
        }
        if (tier == DraftTier::Mtp) {
            if (!spec_feasible(*a.kv, *a.st, &a.req.sampling)) return false;
            spec_decode(a);
            return true;
        }
        if (tier == DraftTier::None) return false;
        a.m.spec_steps += 1;
        a.m.spec_proposed += so.k;
        a.m.spec_accepted += so.accepted;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_drafts_total += 1;
            metrics.spec_draft_tokens_total += so.k;
            metrics.spec_accepted_total += so.accepted;
            if (tier == DraftTier::Suffix) {
                metrics.suffix_draft_tokens_tot += so.k;
                metrics.suffix_accepted_tot += so.accepted;
            } else {
                metrics.dflash2_draft_tokens_tot += so.k;
                metrics.dflash2_accepted_tot += so.accepted;
            }
        }
        for (int32_t t : so.toks) {
            if (emit(a, t)) return true;
        }
        return true;
    }

    // Reserve every decoding request's next KV row one by one, so an exhausted page pool fails only the request that
    // could not grow instead of the whole batch.
    void drop_unreservable(std::vector<Active*>& dec) {
        std::erase_if(dec, [&](Active* a) {
            const uint32_t pos = a->kv->seq_len;
            if (pos + 1u > cfg.max_model_len) return false;  // decode_batch reports the overflow
            const Status s = ensure_cap(*a->kv, pos + 1u, pos);
            if (s.ok()) return false;
            finish(*a, FinishReason::Error, {}, s.message);
            return true;
        });
    }

    // Solo drafting paths verify up to a whole tree of rows; without that headroom the request takes 1-row steps.
    bool spec_rows_available(SequenceKVState& kv) {
        const uint32_t pos = kv.seq_len;
        const uint32_t end = std::min<uint32_t>(pos + kMaxTreeRows, cfg.max_model_len);
        return end <= pos || ensure_cap(kv, end, pos).ok();
    }

    void decode_step(std::vector<Active*>& dec) {
        drop_unreservable(dec);
        if (dec.empty()) return;
        const bool solo_spec = dec.size() == 1 && spec_rows_available(*dec[0]->kv);
        if (solo_spec && dec[0]->cas && p6_feasible(*dec[0]->kv, &dec[0]->req.sampling)) {
            if (p6_decode(*dec[0])) return;
        } else if (solo_spec && spec_feasible(*dec[0]->kv, *dec[0]->st, &dec[0]->req.sampling)) {
            spec_decode(*dec[0]);
            return;
        }
        const bool bs = batch_spec_feasible(dec);
        double wasted_ms = 0.0;
        if (bs && batch_spec_decode(dec, &wasted_ms)) return;
        const uint32_t step = no_batch ? 1u : kMaxDecodeBatch;
        for (size_t i0 = 0; i0 < dec.size(); i0 += step) {
            const uint32_t B = static_cast<uint32_t>(std::min<size_t>(step, dec.size() - i0));
            DecSlot ds[kMaxDecodeBatch];
            for (uint32_t b = 0; b < B; ++b) {
                Active& a = *dec[i0 + b];
                ds[b] = DecSlot{a.kv, a.st, a.toks.back(), &a.req.sampling, a.seed, -1};
            }
            const auto t_dec = Clock::now();
            Status st = decode_batch(ds, B, /*screen=*/true);
            if (bs && st.ok()) {
                const double ms = ms_since(t_dec);
                bs_curve.observe(B, B, ms);
                bs_gate.record_decode(B, ms, B);
                // Drafting that produced nothing worth verifying is a losing probe.
                if (wasted_ms > 0.0 && bs_gate.record_spec(B, ms + wasted_ms, B)) {
                    c_r2_bs_closed.fetch_add(1, std::memory_order_relaxed);
                }
            }
            for (uint32_t b = 0; b < B; ++b) {
                Active& a = *dec[i0 + b];
                if (!st.ok()) {
                    finish(a, FinishReason::Error, {}, st.message);
                } else {
                    emit(a, ds[b].out_tok);
                }
            }
        }
    }

    // R3: 1024 prompt rows between decode steps (2048 when >= 2 requests are prefilling, or C2R2 when the last one has
    // >= 2048 rows left) to avoid thrashing all 256 MoE experts. Under strict_rows_exact or DYNAMO_NO_Q4_R2_BUSY_CHUNK=1 the configured chunk is kept;
    // DYNAMO_NO_Q4_R3_BUSY_CHUNK=1 restores the Round 2 512-row cap.
    uint32_t busy_chunk_rows(uint32_t live_pre_count = 1u, uint32_t remaining_rows = 0u) const noexcept {
        if (no_q4_r2_busy_chunk || cfg.strict_rows_exact) return cfg.busy_chunk;
        if (no_q4_r3_busy_chunk) return std::min(cfg.busy_chunk, 512u);
        return q4_busy_chunk_cap(cfg.busy_chunk, live_pre_count, remaining_rows, !no_q4_c2r2_busy2k);
    }

    // C2R2: true while every decoding request only has its first token and a prompt admitted before the earliest of
    // those first tokens is still prefilling. Later arrivals never qualify, so decode cannot be starved.
    bool hold_decode_for_burst(const std::vector<Active*>& dec) const {
        if (no_q4_c2r2_busy2k || dec.empty()) return false;
        Clock::time_point first = dec[0]->t_dec;
        uint64_t          min_waiting = UINT64_MAX;
        for (const Active* a : dec) {
            if (!a->done && a->gen > 1u) return false;
            first = std::min(first, a->t_dec);
            min_waiting = std::min<uint64_t>(min_waiting, a->pj.P - a->pj.start);
        }
        uint64_t total = 0, largest = 0;
        bool     pending_earlier = false;
        for (const Active& a : active) {
            if (a.done || !a.prefilling || a.t0 > first) continue;
            pending_earlier = true;
            total += a.pj.P - a.pj.pos;
            largest = std::max<uint64_t>(largest, a.pj.P - a.pj.start);
        }
        return pending_earlier && dynamo::cache::burst_hold_allowed(total, largest, min_waiting, cfg.busy_chunk);
    }

    // R2 MorphSpec state (create, ND16 mode only). Without a loadable tokenizer the drafters run without a vocab table.
    void init_morph() {
        namespace ac = armature::cache;
        namespace fs = std::filesystem;
        const float* vm = qwen4_nd16_ver_ms(fitq);
        solo_curve.default_slope_ms = double(vm[kMaxTreeRows] - vm[2]) / double(kMaxTreeRows - 2u);
        solo_curve.default_anchor_ms = double(vm[2]) - solo_curve.default_slope_ms;
        bs_curve.default_slope_ms = solo_curve.default_slope_ms;
        bs_curve.default_anchor_ms = solo_curve.default_anchor_ms;
        bs_curve.default_slot_ms = solo_curve.default_slope_ms;
        nd16_draft_ema.default_base_ms = 1.5;
        nd16_draft_ema.default_per_depth_ms = 0.0;
        bs_planner_scratch.reserve(Qwen4SpecGate::kMaxSlots, kMaxTreeRows);
        bs_plan.slots.reserve(Qwen4SpecGate::kMaxSlots);
        if (no_q4_r2_morph || !p6_nd16_ready() || !p6_suffix_on) return;
        std::vector<std::string> dirs;
        if (!cfg.tokenizer_dir.empty()) dirs.push_back(cfg.tokenizer_dir);
        if (!cfg.model_path.empty()) {
            std::error_code ec;
            const fs::path p(cfg.model_path);
            const fs::path base = fs::is_directory(p, ec) ? p : p.parent_path();
            for (const char* rel : {".", "tokenizer", "Qwen/Qwen4-35B-A3B-FP8"}) dirs.push_back((base / rel).string());
        }
        const std::vector<int32_t> stops = p6_cascade_config().stop_ids;
        for (const std::string& d : dirs) {
            std::unique_ptr<Tokenizer> tok;
            for (const TokenizerKind kind : {TokenizerKind::Qwen4Tiktoken, TokenizerKind::Qwen4HfTokenizerJson}) {
                if (load_qwen4_tokenizer(kind, d, &tok, /*require_canonical_vocab=*/false).ok() && tok) break;
                tok.reset();
            }
            if (!tok || tok->vocab_size_real() == 0u || tok->vocab_size_real() > V) continue;
            morph_vocab = ac::MorphVocabTable::from_tokenizer(*tok, stops);
            break;
        }
        morph_corpus = std::make_shared<ac::MorphSessionCorpus>(ac::MorphSpecConfig::default_preset(), morph_vocab);
        const ac::MorphSpecConfig mcfg = states.size() > 4u ? ac::MorphSpecConfig::compact_slot_preset()
                                                            : ac::MorphSpecConfig::default_preset();
        for (size_t i = 0; i < states.size(); ++i) {
            morph.push_back(std::make_unique<ac::MorphSpecDrafter>(mcfg, stops, morph_vocab, morph_corpus));
        }
    }

    // FIFO admission gate: true while the KV pool can take `prompt_len` rows next to the running requests.
    bool kv_headroom_for(size_t prompt_len) {
        dynamo::cache::KvAdmissionLoad load;
        for (const Active& a : active) {
            if (a.done || a.kv == nullptr) continue;
            const uint64_t rows = uint64_t(a.prompt_len) + (a.prefilling ? 0u : a.gen) + 1u;
            load.add(a.kv->full_page_ids.size(), dynamo::cache::kv_pages_for(rows, pt));
        }
        const uint64_t need = dynamo::cache::kv_pages_for(uint64_t(prompt_len) + 1u, pt);
        const auto fits = [&] {
            const uint32_t total = mgr->pages_total(), used = mgr->pages_used();
            return dynamo::cache::kv_admission_allowed(need, load, total, total > used ? total - used : 0u);
        };
        // Finished requests still waiting for their snapshot export hold pages too.
        while (!fits() && !deferred.empty()) flush_one_deferred();
        return fits();
    }

    // Admits waiting requests in arrival order; the head blocks the queue while the pool is too tight for it.
    void admit_waiting() {
        const size_t cap = std::min<size_t>(states.size(), kMaxDecodeBatch);
        for (;;) {
            size_t live = 0;
            for (const Active& a : active) live += a.done ? 0u : 1u;
            Pending pd;
            size_t head_prompt = 0;
            {
                std::lock_guard<std::mutex> lk(queue_mu);
                if (pending.empty() || live >= cap) break;
                head_prompt = pending.front().req.prompt_tokens.size();
            }
            // Only this thread pops `pending`, so the head is still the same request below.
            if (!kv_headroom_for(head_prompt)) break;
            {
                std::lock_guard<std::mutex> lk(queue_mu);
                pd = std::move(pending.front());
                pending.pop_front();
            }
            admit(std::move(pd));
        }
        std::lock_guard<std::mutex> lk(queue_mu);
        std::lock_guard<std::mutex> sl(state_mu);
        metrics.requests_waiting = pending.size();
    }

    void worker_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(queue_mu);
                queue_cv.wait(lk, [&] { return stop_req || !pending.empty() || !active.empty(); });
                if (stop_req) break;
            }
            std::lock_guard<std::mutex> ex(exec_mu);
            admit_waiting();
            // Cancellation of decoding requests.
            std::vector<Active*> dec;
            Active* pre = nullptr;
            uint32_t live_pre_count = 0;
            for (Active& a : active) {
                if (a.done) continue;
                if (a.prefilling) {
                    ++live_pre_count;
                    if (pre == nullptr) pre = &a;
                    continue;
                }
                if (a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed)) {
                    finish(a, FinishReason::Cancelled, {});
                    continue;
                }
                dec.push_back(&a);
            }
            // Prefill budget of this tick (busy_chunk while others decode, else prefill_chunk), then one decode step.
            const bool any_dec = !dec.empty();
            const uint32_t pre_left = pre != nullptr ? pre->pj.P - pre->pj.pos : 0u;
            uint32_t budget = std::max(
                kResumeGranularity,
                ((any_dec ? busy_chunk_rows(live_pre_count, pre_left) : cfg.prefill_chunk) / kResumeGranularity) *
                    kResumeGranularity);
            if (no_p6k_prefill_drain) {
                if (pre != nullptr) prefill_step(*pre, budget);
            } else if (pre != nullptr) {
                // P6k: spend the WHOLE budget across prefilling requests (oldest first) instead of one request's
                // partial chunk; Active nodes are std::list entries, so pointers stay valid until the remove_if below.
                while (budget > 0) {
                    Active* cur = nullptr;
                    for (Active& a : active) {
                        if (!a.done && a.prefilling) {
                            cur = &a;
                            break;
                        }
                    }
                    if (cur == nullptr) break;
                    const uint32_t before = cur->pj.pos;
                    prefill_step(*cur, budget);
                    // A finished-without-progress request (cancel / error) is done and leaves the candidate set, so
                    // the loop terminates; anything else always charges >= 1 row.
                    const uint32_t adv = cur->pj.pos > before ? (cur->pj.pos - before) : (cur->done ? 0u : 1u);
                    budget -= std::min(budget, adv);
                    // Bitwise cold == chunked requires every non-final pass to end on the absolute 64-row grid (GDN
                    // chunk grid). A prompt that ended mid-chunk leaves a ragged remainder; hand the next request only
                    // whole 64-row chunks (the remainder is spent next tick) so its passes stay grid-aligned.
                    budget = (budget / kResumeGranularity) * kResumeGranularity;
                }
                // Requests that finished prefill in this tick join the lockstep decode batch immediately.
                dec.clear();
                for (Active& a : active) {
                    if (!a.done && !a.prefilling) dec.push_back(&a);
                }
            }
            if (!hold_decode_for_burst(dec)) decode_step(dec);
            active.remove_if([](const Active& a) { return a.done; }); // node-based: live entries never move
            if (active.empty()) flush_deferred();
        }
        // Shutdown: cancel everything still queued or running.
        std::lock_guard<std::mutex> ex(exec_mu);
        for (Active& a : active) {
            if (!a.done) finish(a, FinishReason::Cancelled, {});
        }
        active.clear();
        flush_deferred();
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
    const bool is_fitq = info.container == BundleContainer::Fitq;
    if (info.family != ModelFamily::Qwen4 ||
        (is_fitq ? info.format_version != 1u : info.format_version != kDynamoFormatVersionV2)) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: engine requires a Qwen4 .dynamo v2 bundle or FITQ v1 container");
    }
    if (cfg_in.kv_dtype != KVDtype::BF16) {
        return Status::Err(ErrorCode::Unsupported, "qwen4: engine supports kv_dtype bf16 only");
    }
    std::unique_ptr<Qwen4Engine> e(new Qwen4Engine());
    Impl& I = *e->impl_;
    I.cfg = cfg_in;
    I.info = info;
    if (I.cfg.model_path.empty()) I.cfg.model_path = info.path;
    // M3 rollback flags (AGENTS.md §7), read once.
    I.no_nax    = env_flag("DYNAMO_NO_M3_NAX_PREFILL");
    I.no_batch  = env_flag("DYNAMO_NO_M3_BATCH_DECODE");
    I.no_screen = env_flag("DYNAMO_NO_M3_HEAD_SCREEN") || !I.cfg.spec.enable_head_screen;
    I.no_mtp    = env_flag("DYNAMO_NO_M3_MTP");
    // M4 rollback flags (AGENTS.md §7), read once.
    I.no_m4_nax_all    = env_flag("DYNAMO_NO_M4_NAX_ALL");
    I.no_m4_fast_mtp   = env_flag("DYNAMO_NO_M4_FAST_MTP");
    I.no_m4_batch_conv = env_flag("DYNAMO_NO_M4_BATCH_CONV");
    // M5 rollback flags (AGENTS.md §7), read once.
    I.no_m5_pass2048       = env_flag("DYNAMO_NO_M5_PASS2048");
    I.no_m5_nax_qsa        = env_flag("DYNAMO_NO_M5_NAX_QSA");
    I.no_m5_ple_opt        = env_flag("DYNAMO_NO_M5_PLE_OPT");
    I.no_m5_batch_screen   = env_flag("DYNAMO_NO_M5_BATCH_SCREEN");
    I.no_m5_mtp_q4_head    = env_flag("DYNAMO_NO_M5_MTP_Q4_HEAD");
    I.no_m5_fuse_norm_rope = env_flag("DYNAMO_NO_M5_FUSE_NORM_ROPE");
    I.no_m5_replay_all     = env_flag("DYNAMO_NO_M5_REPLAY_ALL");
    Q4_TRY(parse_qwen4_config(info, &I.mc));
    const Qwen4Config& mc = I.mc;
    I.V = mc.vocab; I.D = mc.hidden; I.HC = mc.hc_count; I.W = mc.hc_width();
    for (uint32_t b = 0; b < 256; ++b) I.e4m3_lut[b] = e4m3_to_f32(static_cast<uint8_t>(b));
    // --cut <k> --no-adaptive-cut: a fixed cut >= 1 pins the MTP draft length k from the first request (fractional
    // fixed cuts are Inkling cascade thresholds and leave the adaptive k active, as with set_runtime_ab_flags).
    if (!I.cfg.spec.adaptive_cut && std::isfinite(I.cfg.spec.fixed_cut) && I.cfg.spec.fixed_cut >= 1.0f) {
        I.rt_cut.store(I.cfg.spec.fixed_cut);
    }
    // Speculative mode (M5 + P6 §2.4.6 / §2.5): MTP when requested and available (bundle, or a FITQ bundle's
    // matching --mtp-sidecar), the P6 suffix / DFlash2 tiers when configured, else Off (never a hard failure).
    // An FP8 bundle with the default request (Cascade) and no drafter resolves exactly as M5 did.
    I.fitq = is_fitq;
    // P6V Wave 3 (FITQ only; parsed before init_p6v / p6_load_drafter).
    I.p6v_moe_pf_split_gu = env_flag("DYNAMO_P6V_FITQ_MOE_PF_SPLIT_GU");
    I.no_p6v_fitq_nd16_ext = env_flag("DYNAMO_NO_P6V_FITQ_ND16_EXT");
    I.p6_suffix_on  = !env_flag(kEnvNoSuffix);
    I.p6_dflash2_on = !env_flag(kEnvNoDFlash2) && !I.cfg.draft_model_path.empty();
    I.p6_df_warm    = !env_flag(kEnvNoDfWarm);
    I.p6_tap_fuse   = !env_flag(kEnvNoTapFuse);
    I.no_p6b_df_opt = env_flag("DYNAMO_NO_P6B_DF_OPT");
    I.no_p6h_decode_fuse = env_flag("DYNAMO_NO_P6H_DECODE_FUSE");
    I.no_p6g_moe_opt = env_flag("DYNAMO_NO_P6G_MOE_OPT");
    I.no_p6i_batch_nax = env_flag("DYNAMO_NO_P6I_BATCH_NAX");
    I.no_p6i_ple_batch = env_flag("DYNAMO_NO_P6I_PLE_BATCH");
    I.no_p6i_df_fuse = env_flag("DYNAMO_NO_P6I_DF_FUSE");
    I.no_p6i_gdn_conv_fuse = env_flag("DYNAMO_NO_P6I_GDN_CONV_FUSE");
    I.no_p6i_df_top16 = env_flag("DYNAMO_NO_P6I_DF_TOP16");
    I.p6i_q2_draft = env_flag("DYNAMO_P6I_Q2_DRAFT");
    I.no_p6j_batch_lm_nax = env_flag("DYNAMO_NO_P6J_BATCH_LM_NAX");
    I.p6j_fp8_batch_nax = env_flag("DYNAMO_P6J_FP8_BATCH_NAX");
    I.p6j_sh_batch_nax = env_flag("DYNAMO_P6J_SH_BATCH_NAX");
    I.no_p6j_hc_mix_wht = env_flag("DYNAMO_NO_P6J_HC_MIX_WHT");
    I.no_p6k_prefill_drain = env_flag("DYNAMO_NO_P6K_PREFILL_DRAIN");
    I.no_p6k_min_snap = env_flag("DYNAMO_NO_P6K_MIN_SNAP");
    I.no_q4_r2_snap = env_flag("DYNAMO_NO_Q4_R2_SINGLE_PASS_SNAP");
    I.no_q4_r2_batch_spec = env_flag("DYNAMO_NO_Q4_R2_BATCH_SPEC");
    I.no_q4_r2_batch_spec_nax = env_flag("DYNAMO_NO_Q4_R2_BATCH_SPEC_NAX");
    I.q4_r2_batch_spec_nax = !I.cfg.strict_rows_exact && !I.no_q4_r2_batch_spec && !I.no_q4_r2_batch_spec_nax;
    I.no_q4_r2_busy_chunk = env_flag("DYNAMO_NO_Q4_R2_BUSY_CHUNK");
    I.no_q4_r2_morph = env_flag("DYNAMO_NO_Q4_R2_MORPH_SPEC");
    I.no_q4_r3_batch_nd16 = env_flag("DYNAMO_NO_Q4_R3_BATCH_ND16");
    I.no_q4_r3_busy_chunk = env_flag("DYNAMO_NO_Q4_R3_BUSY_CHUNK");
    {
        const char* v = std::getenv(kEnvNoQ4C2r2Busy2k);
        I.no_q4_c2r2_busy2k = v != nullptr && std::string_view(v) == "1";
    }
    I.w10_pass4k = env_flag("DYNAMO_QW4_W10_PASS4K") && !env_flag("DYNAMO_NO_QW4_W10_PASS4K");
    I.no_p6l_mtp_opt = env_flag("DYNAMO_NO_P6L_MTP_OPT");
    I.no_p6l_qsa_opt = env_flag("DYNAMO_NO_P6L_QSA_OPT");
    I.no_p6l_qsa_bq32 = I.no_p6l_qsa_opt || env_flag("DYNAMO_NO_P6L_QSA_BQ32");
    I.no_p6l_qsa_bq2g8 = I.no_p6l_qsa_opt || env_flag("DYNAMO_NO_P6L_QSA_BQ2G8");
    I.no_p6l_hc_batch_nax = env_flag("DYNAMO_NO_P6L_HC_BATCH_NAX");
    I.no_p6m_mtp_shortlist = env_flag("DYNAMO_NO_P6M_MTP_SHORTLIST");
    if (const char* ev = std::getenv("DYNAMO_P6M_MTP_SHORTLIST_V"); ev != nullptr && ev[0] != '\0') {
        const long v = std::atol(ev);
        if (v >= 0 && v <= 1048576L) I.p6m_mtp_shortlist_v = static_cast<uint32_t>(v);
    }
    I.no_p6m_sh_gu_mixed_scale = env_flag("DYNAMO_NO_P6M_SH_GU_MIXED_SCALE");
    I.no_p6m_router_nax = env_flag("DYNAMO_NO_P6M_ROUTER_NAX");
    I.p6m_router_nax_dq = env_flag("DYNAMO_P6M_ROUTER_NAX");
    I.no_p6m_moe_verify_opt = env_flag("DYNAMO_NO_P6M_MOE_VERIFY_OPT");
    I.no_p6m_lm_argmax_r8 = env_flag("DYNAMO_NO_P6M_LM_ARGMAX_R8");
    I.no_p6n_q1_draft = env_flag("DYNAMO_NO_P6N_Q1_DRAFT");
    I.p6n_q1_top1 = env_flag("DYNAMO_P6N_Q1_TOP1");
    I.no_p6n_mtp_fc_fuse = env_flag("DYNAMO_NO_P6N_MTP_FC_FUSE");
    I.no_p6n_router_gemm = env_flag("DYNAMO_NO_P6N_ROUTER_GEMM");
    I.no_p6o_hc_nax = env_flag("DYNAMO_NO_P6O_HC_NAX");
    I.no_p6w_batch_moe_nax = env_flag("DYNAMO_NO_P6W_BATCH_MOE_NAX");
    {
        const char* ev = std::getenv("DYNAMO_P6O_BATCH_MOE_NAX");
        const bool explicit_off = (ev != nullptr && ev[0] == '0');
        I.p6o_batch_moe_nax = !I.no_p6w_batch_moe_nax && !explicit_off;
    }
    I.no_p6p_moe_str = env_flag("DYNAMO_NO_P6P_MOE_STR");
    I.no_p6p_moe_gu = env_flag("DYNAMO_NO_P6P_MOE_GU");
    I.no_p6p_moe_dc = env_flag("DYNAMO_NO_P6P_MOE_DC");
    I.no_p6p_gdn_prefill = env_flag("DYNAMO_NO_P6P_GDN_PREFILL");  // also parsed by Qwen4NaxKernels::init
    I.no_p6q_fast_verify = env_flag("DYNAMO_NO_P6Q_FAST_VERIFY");
    I.p6q_tree_optin = env_flag("DYNAMO_P6Q_MTP_TREE");
    I.no_p6q_mtp_tree = env_flag("DYNAMO_NO_P6Q_MTP_TREE");
    I.p6q_a8_optin = env_flag("DYNAMO_P6Q_A8_PREFILL");
    I.p6q_a8_moe_optin = env_flag("DYNAMO_P6Q_A8_MOE_PREFILL");
    I.no_p6q_a8_prefill = env_flag("DYNAMO_NO_P6Q_A8_PREFILL");
    I.no_p6q_a8_dense = env_flag("DYNAMO_NO_P6Q_A8_DENSE_PREFILL");
    I.no_p6q_a8_moe = env_flag("DYNAMO_NO_P6Q_A8_MOE_PREFILL");
    // P6R (Phase R Wave 1 Lane 1) flags.
    I.no_p6r_spec_r16 = env_flag(kEnvNoP6rSpecR16);
    I.no_p6r_fv_a8 = env_flag(kEnvNoP6rFvA8);
    I.no_p6r_sampled_fuse = env_flag(kEnvNoP6rSampledFuse);
    I.no_p6r_sampled_q4_draft = env_flag(kEnvNoP6rSampledQ4Draft);
    {
        auto env_clamped = [](const char* n, long lo, long hi, uint32_t def) -> uint32_t {
            const char* ev = std::getenv(n);
            if (ev == nullptr || ev[0] == '\0') return def;
            char* end = nullptr;
            const long v = std::strtol(ev, &end, 10);
            if (end == ev) return def;
            return static_cast<uint32_t>(std::clamp<long>(v, lo, hi));
        };
        I.p6r_max_k = env_clamped(kEnvP6rMaxK, 1, long(kMaxSpecKLinearR16), kMaxSpecKLinearR16);
        I.p6r_k_step_up = env_clamped(kEnvP6rKStepUp, 1, 4, kP6rKStepUp);
        I.p6r_fv_min_rows = env_clamped(kEnvP6rFvMinRows, 2, long(kMaxDecodeBatch), kP6rFastVerifyMinRows);
        I.no_p6w_lm_nax = env_flag("DYNAMO_NO_P6W_LM_NAX");
        I.p6w_lm_nax_min_r = env_clamped("DYNAMO_P6W_LM_NAX_MIN_R", 6, long(kMaxDecodeBatch), 7u);
        I.no_p6w_gdn_pair = env_flag("DYNAMO_NO_P6W_GDN_PAIR");
        I.p6w_gdn_r6_mode = env_clamped("DYNAMO_P6W_GDN_R6_MODE", 0, 2, 1u);
        I.p6w_gdn_r7_mode = env_clamped("DYNAMO_P6W_GDN_R7_MODE", 0, 2, 0u);
        I.no_p6w_ingest_skip = env_flag("DYNAMO_NO_P6W_INGEST_SKIP");
        I.p6w_verify_moe_nax = !I.no_p6w_batch_moe_nax && env_flag("DYNAMO_P6W_VERIFY_MOE_NAX");
        I.p6w_batch_moe_nax_min_r =
            env_clamped("DYNAMO_P6W_BATCH_MOE_NAX_MIN_R", 2, long(kMaxDecodeBatch), long(I.kP6oBatchMoeNaxMinRows));
        I.no_p6w_a8_moe_gu = env_flag("DYNAMO_NO_P6W_A8_MOE_GU");
    }
    if (const char* ev = std::getenv("DYNAMO_P6O_HC_BATCH_MIN"); ev != nullptr && ev[0] != '\0') {
        const long v = std::atol(ev);
        I.p6o_hc_batch_min = static_cast<uint32_t>(std::clamp<long>(v, 1L, 64L));
    }
    if (const char* ev = std::getenv("DYNAMO_QW4_PROFILE"); ev != nullptr && ev[0] != '\0') {
        I.prof_mode = std::atoi(ev);
    }
    // P6o MTP draft head (DYNAMO_NO_P6O_MTP_QUANT=1 overrides every knob: the P6N chain + bundle MTP weights).
    I.no_p6o_mtp_quant = env_flag("DYNAMO_NO_P6O_MTP_QUANT");
    if (!I.no_p6o_mtp_quant) {
        auto env_u = [](const char* n, long lo, long hi, long def) {
            const char* ev = std::getenv(n);
            if (ev == nullptr || ev[0] == '\0') return def;
            return std::clamp<long>(std::atol(ev), lo, hi);
        };
        if (const long tb = env_u("DYNAMO_P6O_Q1_TOP_BLOCKS", 8, 64, 0); tb > 0) {
            // Rerank budget (128-row units) -> the largest per-row-scale top-4 config within it (else 512-row blocks).
            const uint64_t budget = uint64_t(tb) * 128u;
            I.p6o_q1.block = 512u;
            for (const uint32_t b : {128u, 256u}) {
                if (uint64_t(4u) * ((I.V + b - 1u) / b) <= budget) {
                    I.p6o_q1.block = b;
                    break;
                }
            }
        }
        {
            const long b = env_u("DYNAMO_P6O_Q1_BLOCK_ROWS", 128, 512, long(I.p6o_q1.block));
            I.p6o_q1.block = b > 256 ? 512u : (b > 128 ? 256u : 128u);
            const long kk = env_u("DYNAMO_P6O_Q1_TOPK", 2, 8, long(I.p6o_q1.topk));
            I.p6o_q1.topk = kk > 4 ? 8u : (kk > 2 ? 4u : 2u);
        }
        {
            const long sg = env_u("DYNAMO_P6O_Q1_SCALE", 0, 128, long(I.p6o_q1.sg));
            I.p6o_q1.sg = sg == 0 ? 0u : (sg > 64 ? 128u : 64u);  // 0 = one scale per row
        }
        I.p6o_q1.fused = env_u("DYNAMO_P6O_Q1_FUSED", 0, 1, 1) != 0;
        if (!I.p6o_q1.fused) {  // the unfused chain exists for top-2 / per-64 scales / 128 | 256-row blocks only
            I.p6o_q1.topk = 2u;
            I.p6o_q1.sg = 64u;
            I.p6o_q1.block = std::min(I.p6o_q1.block, 256u);
        }
        I.p6o_q1_shadow = env_flag("DYNAMO_P6O_Q1_SHADOW");
        I.p6o_mtp_want_fc = static_cast<uint32_t>(env_u("DYNAMO_P6O_MTP_FC", 0, 2, 0));
        I.p6o_mtp_want_attn = static_cast<uint32_t>(env_u("DYNAMO_P6O_MTP_ATTN", 0, 1, 0));
    }
    I.no_p6d_tree16 = env_flag(kEnvNoTree16);
    I.no_p6d_tree_branch = env_flag(kEnvNoTreeBranch);
    if (const char* ev = std::getenv("DYNAMO_P6D_BRANCH_THRESH"); ev != nullptr && ev[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(ev, &end);
        if (end != ev && std::isfinite(v) && v >= 0.0f) I.p6d_branch_thresh = v;
    }
    I.no_p6s_nd16_adaptive_k = env_flag("DYNAMO_NO_P6S_ND16_ADAPTIVE_K");
    I.no_p6s_nd16_fuse = env_flag("DYNAMO_NO_P6S_ND16_FUSE");
    I.no_p6s_tree16_batch_commit = env_flag("DYNAMO_NO_P6S_TREE16_BATCH_COMMIT");
    {
        auto env_clamped = [](const char* n, long lo, long hi, uint32_t def) -> uint32_t {
            const char* ev = std::getenv(n);
            if (ev == nullptr || ev[0] == '\0') return def;
            char* end = nullptr;
            const long v = std::strtol(ev, &end, 10);
            if (end == ev) return def;
            return static_cast<uint32_t>(std::clamp<long>(v, lo, hi));
        };
        I.p6s_nd16_min_k = env_clamped("DYNAMO_P6S_ND16_MIN_K", 1, long(kMaxTreeRows - 1u), 3u);
        I.p6s_nd16_max_k = env_clamped("DYNAMO_P6S_ND16_MAX_K", 1, long(kMaxTreeRows - 1u), kMaxTreeRows - 1u);
        // P6T Stage 2 rollbacks + LiteTree ablation overrides (0 = bundle policy; R counts plan rows incl. the root).
        I.no_p6t_verify_r16 = env_flag(kEnvNoP6tVerifyR16);
        I.no_p6t_litetree = env_flag(kEnvNoP6tLiteTree);
        I.no_p6t_pred_carry = env_flag("DYNAMO_NO_P6T_PRED_CARRY");
        I.no_p6t_solospec = env_flag("DYNAMO_NO_P6T_SOLOSPEC");
        I.p6t_lt_min_r = env_clamped("DYNAMO_P6T_LITETREE_MIN_R", 0, long(kMaxTreeRows), 0u);
        I.p6t_lt_max_r = env_clamped("DYNAMO_P6T_LITETREE_MAX_R", 0, long(kMaxTreeRows), 0u);
        I.p6t_lt_fixed_r = env_clamped("DYNAMO_P6T_LITETREE_FIXED_R", 0, long(kMaxTreeRows), 0u);
    }
    I.p6_df_cum_cut = I.no_p6b_df_opt ? 0.0f : 0.20f;
    if (const char* ev = std::getenv("DYNAMO_P6_DF_CUM_CUT"); ev != nullptr && ev[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(ev, &end);
        if (end != ev && std::isfinite(v) && v >= 0.0f) I.p6_df_cum_cut = v;
    }
    const bool mtp_possible = !I.no_mtp && (is_fitq ? !I.cfg.mtp_sidecar_path.empty()
                                                    : (mc.mtp_included && mc.mtp_layers == 1));
    {
        SpecResolveInputs ri{};
        ri.requested = I.cfg.spec.mode; ri.fitq_container = is_fitq; ri.mtp_available = mtp_possible;
        ri.drafter_available =
            (I.cfg.spec.mode == SpecMode::NaxDraft16) ? !I.cfg.draft_model_path.empty()
            : (I.cfg.spec.mode == SpecMode::SoloSpec) ? (!I.cfg.draft_model_path.empty() && !I.no_p6t_solospec)
                                                       : I.p6_dflash2_on;
        ri.suffix_enabled = I.p6_suffix_on;
        const SpecResolution rs = resolve_spec_mode(ri);
        if (rs.warn && !rs.message.empty()) std::fprintf(stderr, "warning: %s\n", rs.message.c_str());
        I.p6_mode = rs.effective;
    }
    I.mtp_active = I.p6_mode == SpecMode::Mtp || I.p6_mode == SpecMode::SuffixMtp;
    I.kmax = std::clamp<uint32_t>(I.cfg.spec.max_draft_k, 1u, kMaxSpecK);

    Q4_TRY(MetalDevice::create(&I.dev));
    Q4_TRY(load_qwen4_metallib(*I.dev, I.cfg));
    Q4_TRY(I.k.init(*I.dev));
    if (!I.no_p6o_mtp_quant && (I.p6o_mtp_want_fc != 0u || I.p6o_mtp_want_attn != 0u)) {
        // Optional: a miss leaves the bundle's MTP weights (plan() == 0, no fingerprint salt).
        I.p6o_mtp_pipes = I.dev->get_pipeline("qw4_p6o_dq_requant_i4", &I.p_p6o_requant_i4).ok() &&
                          I.dev->get_pipeline("qw4_p6o_dq_quant_wht_i8", &I.p_p6o_quant_i8).ok();
    }
    if (!I.no_p6l_mtp_opt) {
        Q4_TRY(I.dev->get_pipeline("qw4_mtp_embed_norm", &I.p_mtp_embed_norm));
        Q4_TRY(I.dev->get_pipeline("qw4_copy_u4", &I.p_copy_u4));
        I.p6l_mtp_ready = true;
    }
    if (!I.no_p6g_moe_opt) {
        Q4_TRY(I.dev->get_pipeline("qw4_moe_gate_up_p6g_r1n1", &I.p_fp8_gu_r1n1));
        Q4_TRY(I.dev->get_pipeline("qw4_moe_down_p6g_n2", &I.p_fp8_dn_n2));
        I.p6g_fp8_ready = true;
    }
    if ((I.p6_has_nd16() && !I.no_p6d_tree16) || I.p6_has_solospec()) {
        // SoloSpec drafts AND verifies on the tree16 route (B <= 16 draft rows, R <= 16 verify rows).
        Q4_TRY(I.k.init_tree16(*I.dev));
        Q4_TRY(I.ensure_tap_copy_pipe());
    }
    I.nax_ready = !I.no_nax && I.nax.init(*I.dev).ok();
    if (is_fitq) Q4_TRY(I.fq.init(*I.dev));  // parses DYNAMO_NO_P6B_FITQ_NAX / _U8DIRECT / DYNAMO_P6_A8_PREFILL
    if (is_fitq) Q4_TRY(I.init_p6v());       // P6V switches (FitqOpts::p6v_*) + pipeline probes (salted into build_fp)
    // P6 Phase C: DynamoQ bundles (weight_tier 2). DqKernels::init parses DYNAMO_NO_P6C_DQ_{NAX,FUSED_WHT,I2_NAX} /
    // DYNAMO_P6_A8_PREFILL; this lane owns DYNAMO_NO_P6C_DQ_SHARED_ROT. Initialised BEFORE the weights load.
    I.dynamoq = !is_fitq && info.weight_tier == static_cast<uint8_t>(WeightTier::DynamoQ);
    if (I.dynamoq) {
        Q4_TRY(I.dq.init(*I.dev));
        {
            // P6i: the engine's own `strict_rows_exact` knob (--strict-rows-exact; default false) reaches DqKernels, so
            // `!dq.opts().strict_rows_exact` (decode_batch BM=16 NAX gate) is reachable. DqKernels::linear's route() is
            // only taken by NAX passes of >= 16 rows (> the 8-row cutoff), so this never changes a prompt pass.
            DqOpts dqo = I.dq.opts();
            dqo.strict_rows_exact = I.cfg.strict_rows_exact;
            I.dq.set_opts(dqo);
        }
        I.no_dq_shared_rot = env_flag(kEnvNoDqSharedRot);
        I.no_p6e_schedule = env_flag("DYNAMO_NO_P6E_SCHEDULE");
        I.no_p6e_dq_hc_fuse = env_flag("DYNAMO_NO_P6E_DQ_HC_FUSE");
        I.no_p6e_fused_wht = env_flag("DYNAMO_NO_P6E_FUSED_WHT");
        I.no_p6e_moe_fused_dn = env_flag("DYNAMO_NO_P6E_MOE_FUSED_DN");
        I.p6f_dq_head_screen = env_flag("DYNAMO_P6F_DQ_HEAD_SCREEN") && !env_flag("DYNAMO_NO_P6F_DQ_HEAD_SCREEN");
        if (!I.no_p6g_moe_opt) {
            Q4_TRY(I.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i8", &I.p_dq_gu_q1[0]));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i4", &I.p_dq_gu_q1[1]));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i2", &I.p_dq_gu_q1[2]));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_moe_wht128", &I.p_dq_wht128));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_sh_gu_nowht_i8", &I.p_dq_sh_gu[0]));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_sh_gu_nowht_i4", &I.p_dq_sh_gu[1]));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_sh_wht128", &I.p_dq_sh_wht128));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_moe_down_combine_r1_i4_sh8", &I.p_dq_dc_r1_sh8));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_moe_down_combine_i4_sh8", &I.p_dq_dc_i4_sh8));
            Q4_TRY(I.dev->get_pipeline("qw4_dq_moe_down_combine_p6m_i4_sh8", &I.p_dq_dc_p6m_sh8));
            I.p6g_dq_ready = true;
            // P6p STRICT MoE kernels: optional (a miss keeps the P6G / P6M kernel, 0-bit either way). Not loaded under
            // their rollback flags.
            auto get_p6p = [&](const char* name, MetalPipeline* out) {
                if (!I.dev->get_pipeline(name, out).ok()) {
                    *out = MetalPipeline{};
                    std::fprintf(stderr, "warning: qwen4: P6P pipeline %s missing from qwen4.metallib; using the "
                                         "pre-P6P kernel\n", name);
                }
            };
            if (!I.no_p6p_moe_str && !I.no_p6p_moe_gu) get_p6p("qw4_dq_moe_gu_p6p_i4", &I.p_dq_gu_p6p_i4);
            if (!I.no_p6p_moe_str && !I.no_p6p_moe_dc) {
                get_p6p("qw4_dq_moe_dc_p6p_i8", &I.p_dq_dc_p6p[0]);
                get_p6p("qw4_dq_moe_dc_p6p_i4", &I.p_dq_dc_p6p[1]);
                get_p6p("qw4_dq_moe_dc_p6p_i4_sh8", &I.p_dq_dc_p6p[2]);
            }
        }
        I.dq_has_i2_nax = I.dq.has_kernel(DqKernel::NaxI2);
        // FAST grouped MoE prefill pipelines: optional (a miss routes every MoE layer through STRICT and is folded
        // into build_fp via dq_no_nax).
        I.dq_moe_nax_ready = I.nax_ready && I.dq.opts().nax && I.k.init_dq_nax(*I.dev).ok();
        // P6Q A8 prefill (salted into build_fp): A8 Dense is default-ON on DynamoQ when !strict_rows_exact (Stage 2 A2:
        // GSM8K-25 96.0%, long KL21 improved, +7–10% prefill), while A8 routed-MoE stays opt-in OFF (dropped GSM8K 92%).
        const bool a8_base = !I.cfg.strict_rows_exact && !I.no_p6q_a8_prefill && I.nax_ready && !I.no_nax &&
                             !I.no_m4_nax_all && I.dq.opts().nax && !I.dq.opts().a8_prefill && !I.no_dq_shared_rot &&
                             (I.dq.has_kernel(DqKernel::Wht128Q8Rows) || I.dq.has_kernel(DqKernel::Wht128I8sPrefill));
        I.p6q_a8_dense = a8_base && !I.no_p6q_a8_dense &&
                         (I.dq.has_kernel(DqKernel::NaxA8I8) || I.dq.has_kernel(DqKernel::NaxA8I4));
        I.p6q_a8_moe = a8_base && (I.p6q_a8_optin || I.p6q_a8_moe_optin) && !I.no_p6q_a8_moe && I.dq_moe_nax_ready &&
                       I.k.dq_moe_nax_uses_a8(mc.hidden, mc.moe_inter);
        // P6W: A8 routed-MoE gate_up -> exact BF16 h~ -> exact BF16 down_proj (default ON when !strict_rows_exact;
        // Stage 2: GSM8K-25 96.0%, short KL21 improved 0.1297 -> 0.1213, moe_nax_routed -10..-12.6%).
        I.p6w_a8_moe_gu = a8_base && !I.p6q_a8_moe && !I.no_p6q_a8_moe && !I.no_p6w_a8_moe_gu && I.dq_moe_nax_ready &&
                          I.k.dq_moe_nax_uses_a8_gu_only(mc.hidden, mc.moe_inter);
    }

    WeightLoadOptions wo{};
    wo.wire_weights_on_start = I.cfg.wire_weights_on_start;
    wo.prefault_unwired = I.cfg.prefault_unwired;
    wo.load_mtp = I.mtp_active;
    wo.verify_fitq_payload = I.cfg.verify_fitq_payload;
    if (is_fitq && I.mtp_active) wo.mtp_sidecar_path = I.cfg.mtp_sidecar_path;
    Q4_TRY(Qwen4Weights::load(*I.dev, I.cfg.model_path, mc, wo, &I.w));
    if (I.w->dynamoq != I.dynamoq) {
        return Status::Err(ErrorCode::FormatError, "qwen4: DynamoQ weight tier disagrees with the loaded weights");
    }
    if (I.mtp_active && !I.w->mtp.present) {
        I.mtp_active = false;
        I.p6_mode = I.p6_mode == SpecMode::SuffixMtp && I.p6_suffix_on ? SpecMode::SuffixOnly : SpecMode::Off;
    }
    // P6 DFlash2 drafter (standalone; paired with this target's config.json).
    Q4_TRY(I.p6_load_drafter());
    I.cfg.spec.mode = I.p6_mode;
    // P6Q Tree-MTP infrastructure: opt-in DYNAMO_P6Q_MTP_TREE=1 (demoted default-OFF in Stage 2; linear chain is default).
    I.p6q_tree_infra = I.mtp_active && !I.cfg.strict_rows_exact && I.p6q_tree_optin && !I.no_p6q_mtp_tree && !is_fitq &&
                       (mc.hidden == 512u || mc.hidden == 1024u || mc.hidden == 2048u);
    if (I.p6q_tree_infra && !I.k.tree16_ready()) {
        if (!I.k.init_tree16(*I.dev).ok()) I.p6q_tree_infra = false;  // optional: the linear chain stays
    }
    // P6R: linear MTP chain bound + R = 9..16 linear verify infra (decided BEFORE RX / slot states / scratch: the 16-row
    // GDN tape, 16-row kept indexer keys and the tree KV stash all follow tree16_infra()). An explicit
    // spec.max_draft_k < 7 is honoured (the R16 extension applies to the default / maximal legacy bound 7 only).
    // FITQ bundles keep the legacy bound (the tree16 verify route is unexercised there).
    // P6R R16 linear chain extension (k <= 15) + fast ramp regressed live 35B Rust/Essay greedy decode & GSM8K-25 throughput
    // in Stage 2 (#19202, #19210), so keep it opt-in via DYNAMO_P6R_SPEC_R16=1 (rollback DYNAMO_NO_P6R_SPEC_R16=1).
    I.p6r_on = I.mtp_active && !I.cfg.strict_rows_exact && env_flag(kEnvP6rSpecR16) && !I.no_p6r_spec_r16;
    I.p6r_sampled_fuse = I.mtp_active && !I.cfg.strict_rows_exact && !I.no_p6r_sampled_fuse && !I.no_m4_fast_mtp;
    I.kmax_lin = I.kmax;
    if (I.p6r_on) {
        I.kmax_lin = I.kmax >= kMaxSpecK ? I.p6r_max_k : std::min<uint32_t>(I.kmax, I.p6r_max_k);
        if (I.kmax_lin > kMaxSpecK) {
            // The tree16 GDN route also stages conv inputs into the tape via qw4_nd16_copy_strided (resolved here, not
            // lazily inside a verify frame).
            I.p6r_r16_infra = !is_fitq && (I.k.tree16_ready() || I.k.init_tree16(*I.dev).ok()) &&
                              I.ensure_tap_copy_pipe().ok();
            if (!I.p6r_r16_infra) I.kmax_lin = kMaxSpecK;  // optional: the R <= 8 chain stays
        }
    }
    static_assert(kMaxSpecKLinearR16 + 1u <= kMaxTreeRows, "linear R16 verify rows fit the tree16 buffers");
    if (mc.ple.present && !is_fitq && !I.dynamoq) {
        // M5 PLE LUT: bf16(e4m3(b) * scale), bit-identical to the per-element FP32 multiply + RNE it replaces.
        for (uint32_t b = 0; b < 256; ++b) I.ple_bf16_lut[b] = f32_to_bf16_rne(I.e4m3_lut[b] * I.w->ple.scale);
    }

    // Paged KV pool: full-attention layers (+ the MTP layer f_mtp = num_full() when MTP is active).
    I.NP = mc.num_full() + (I.mtp_active ? 1u : 0u);
    KVGeometrySpec gs{};
    gs.num_full_layers = I.NP;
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
    I.nax_attn_ok = mc.head_dim == 256u && (I.pt % 32u) == 0;
    // M5: up to 2048 rows per prompt pass (DYNAMO_NO_M5_PASS2048=1: 1024).
    // DYNAMO_NO_M5_PASS2048=1 (the older rollback) still wins over the W10 opt-in.
    const uint32_t pass_cap = I.no_m5_pass2048 ? kMaxPassRowsM4 : (I.w10_pass4k ? kMaxPassRowsW10 : kMaxPassRows);
    I.R = std::clamp<uint32_t>((std::min(I.cfg.prefill_chunk, pass_cap) / kResumeGranularity) * kResumeGranularity,
                               kResumeGranularity, pass_cap);
    I.RX = I.R + std::max<uint32_t>(QW4_MAX_ROWS, I.verify_keep_rows()) + (I.no_q4_r2_snap ? 0u : kResumeGranularity);
    I.Gcap = (I.cfg.max_model_len + QW4_QSA_RATIO - 1u) / QW4_QSA_RATIO + 1u;
    I.qsa_row_block = kQsaRowBlock;
    const bool use_bq2g8 = !I.no_p6l_qsa_bq2g8 && I.nax.opts().p6l_qsa_bq2g8;
    const bool use_bq32  = !I.no_p6l_qsa_bq32 && I.nax.opts().p6l_qsa_bq32;
    if ((use_bq2g8 || use_bq32) && I.nax_ready) {
        if (uint64_t(256) * I.Gcap * 4u <= 32ULL * 1024 * 1024) {
            I.qsa_row_block = 256u;
        } else if (uint64_t(128) * I.Gcap * 4u <= 32ULL * 1024 * 1024) {
            I.qsa_row_block = 128u;
        }
    }
    const uint16_t layout = I.mtp_active ? kCodecLayoutVersionMtp : kCodecLayoutVersion;

    // Build fingerprint (roadmap §6.6, P6 §2.6): model identity + every knob that changes resumed numerics. The M5
    // block is hashed exactly as before; P6 salts are appended only when their feature is active.
    {
        BuildFpInputs b{};
        b.format_version = info.format_version; b.weight_tier = info.weight_tier; b.pass_rows = I.R;
        b.page_tokens = I.pt; b.bundle_flags = info.flags; b.layout = layout;
        b.m5_mode = I.mtp_active ? SpecMode::Mtp : SpecMode::Off;
        b.nax_ready = I.nax_ready;
        // M4 NAX prompt coverage / M5 NAX QSA scoring / > 1024-row passes (see M5 notes in qwen4_graph.hpp).
        b.m4_nax = I.nax_ready && !I.no_m4_nax_all;
        b.m5_nax_qsa = I.nax_ready && I.nax_attn_ok && !I.no_m5_nax_qsa && I.nax.opts().m5_qsa;
        b.model_fp = I.w->model_fp(); b.json_sha = mc.json_sha;
        I.p6_fill_build_fp(&b);
        I.p6o_mtp_mask = I.p6o_mtp_plan();
        b.p6o_mtp_quant = I.p6o_mtp_mask;
        I.build_fp = compute_build_fp(b);
        if (I.can_dq_screen_cfg()) {
            format::Blake3Hasher bh;
            bh.update(I.build_fp.data(), I.build_fp.size());
            const uint32_t salt_hs = 0x50364648u; // "P6FH": DynamoQ Q4 HeadScreen active
            bh.update(&salt_hs, sizeof(salt_hs));
            I.build_fp = bh.finalize();
        }
    }
    I.codec = std::make_unique<Qwen4StateCodec>(mc, I.mtp_active);
    Q4_TRY(KVCacheManager::create(*I.dev, I.cfg, geom, I.codec.get(), I.build_fp, &I.mgr));
    I.codec->set_manager(I.mgr.get());
    Q4_TRY(MetalCommandStream::create(*I.dev, kMaxArgTableSlots, &I.stream));
    Q4_TRY(I.init_p6o_mtp_quant());

    const uint32_t nslots = std::max<uint32_t>(1u, I.cfg.max_num_seqs);
    for (uint32_t i = 0; i < nslots; ++i) {
        std::unique_ptr<Qwen4SlotState> s;
        Q4_TRY(Qwen4SlotState::create(*I.dev, mc, I.cfg.max_model_len, &s, I.mtp_active, I.gdn_tape_rows()));
        s->for_each_wired([](void* ctx, const MetalBuffer& b) { static_cast<Impl*>(ctx)->runtime_buffers.push_back(b); },
                          &I);
        for (const MetalBuffer& kb : s->qsa_keys) I.w->track_buffer(kb);
        I.states.push_back(std::move(s));
    }
    I.nd16_slot_cache.resize(I.states.size());
    for (const MetalBuffer& b : I.runtime_buffers) I.w->track_buffer(b);
    Q4_TRY(I.init_scratch());
    Q4_TRY(I.init_head_screen());
    Q4_TRY(I.init_p6o_q1());
    if (I.p6q_tree_infra) {
        // Tree-MTP drafts through qw4_head_q1_rr_topk_p6q on the P6O Q1 (per-row scale) + Q4 tables; any miss keeps the
        // linear chain (the 16-row tree infra stays allocated: storage only, numerics unchanged).
        const bool tables = I.q1_draft_ok && I.use_q4() && I.p6o_q1_on && I.sc.head_q1.valid() &&
                            I.sc.p6o_q1_srow.valid() && I.sc.head_q4.valid() && I.sc.head_q4_scale.valid() &&
                            I.sc.mtree_out.valid() && I.sc.mids.valid();
        const bool pipes = tables && I.k.init_mtp_topk(*I.dev, mc.hidden, kMtpTreeMaxB).ok() && I.k.mtp_topk_ready();
        I.p6q_tree_ready = pipes && I.k.tree16_ready();
        if (I.p6q_tree_ready) {
            MtpTreeConfig tc = MtpTreeConfig::from_env();
            // DYNAMO_P6Q_MTP_TREE_MIN_PROB (draft-side tuning / tests): overrides both pruning floors (min_child_prob,
            // min_path_prob; default 0.02 / 0.01) so a flat MTP head can still branch. Proposals only: every node is
            // verified by the exact target, so no emitted token (T = 0) or the Mode B distribution changes.
            if (const char* ev = std::getenv("DYNAMO_P6Q_MTP_TREE_MIN_PROB"); ev != nullptr && ev[0] != '\0') {
                char* end = nullptr;
                const float v = std::strtof(ev, &end);
                if (end != ev && std::isfinite(v)) tc.min_child_prob = tc.min_path_prob = v;
            }
            // Trunk depth <= max_draft_k (<= 7): the commit's MTP replay of the accepted path stays <= 8 rows.
            tc.max_depth = std::min<uint32_t>(tc.max_depth, std::min<uint32_t>(I.kmax, kMaxSpecK));
            tc.chain_k = std::min<uint32_t>(tc.chain_k, kMaxSpecK);
            tc.clamp();
            I.p6q_tree_cfg = tc;
            I.p6q_tree = std::make_unique<Qwen4MtpTree>(tc);
        }
    }
    Q4_TRY(I.wire_runtime());
    I.init_morph();
    // R2: warm the unwired PLE slab when the host has room (the explicit --prefault-unwired path already did).
    if (mc.ple.present && !I.cfg.prefault_unwired && !env_flag("DYNAMO_NO_Q4_R2_PLE_PREFAULT")) {
        const PrefaultResult pr = I.w->auto_prefault_unwired();
        if (pr.table_bytes > 0) {
            constexpr double kGiB = double(1ull << 30);
            std::fprintf(stderr,
                         "[qwen4] PLE auto-prefault %s: %.2f / %.2f GiB in %.0f ms (free+inactive %.1f -> %.1f GiB)\n",
                         pr.outcome, double(pr.done_bytes) / kGiB, double(pr.table_bytes) / kGiB, pr.ms,
                         double(pr.available_before) / kGiB, double(pr.available_after) / kGiB);
        }
    }
    if (mc.ple.present && !I.no_m5_ple_opt) I.pool_start(); // joined in ~Impl (also on any later create failure)

    I.status.resize(nslots);
    for (uint32_t i = 0; i < nslots; ++i) {
        I.status[i].id = i;
        I.status[i].n_ctx = I.cfg.max_model_len;
    }
    I.metrics.spec_enabled = I.mtp_active || I.p6_spec_active();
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
    if (const Status js = dynamo::cache::reject_unsupported_json_schema(req); !js.ok()) return js;
    req.sampling.temperature = dynamo::cache::sanitize_temperature(req.sampling.temperature);
    if (req.request_id == 0u) req.request_id = I.next_req_id.fetch_add(1u, std::memory_order_relaxed);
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
    Impl::PrefillJob j{};
    j.kv = kv; j.st = st; j.ids = ids.data(); j.P = P; j.start = 0; j.all_rows = true;
    I.prefill_init(j, /*capture=*/false);
    Status s = I.prefill_run(j, UINT32_MAX, [&](uint32_t row0, uint32_t n, const float* logits) {
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t jj = row0 + r + 1u; // logits of row t predict token t + 1
            if (jj < P) out->rows[jj] = logprob_row(logits + size_t(r) * I.V, I.V, top_k, ids[jj]);
        }
    });
    I.mgr->release_slot(seq);
    out->eval_ms = ms_since(t0);
    return s;
}

Status Qwen4Engine::dump_taps(const std::vector<int32_t>& prompt_tokens, uint32_t top_k, const std::string& out_dir) {
    Impl& I = *impl_;
    const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());
    if (P == 0) return Status::Err(ErrorCode::InvalidArgument, "qwen4 dump_taps: empty prompt");
    if (P > I.cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4 dump_taps: prompt exceeds max_model_len");
    if (top_k == 0 || top_k > I.V) return Status::Err(ErrorCode::InvalidArgument, "qwen4 dump_taps: invalid top_k");
    if (out_dir.empty()) return Status::Err(ErrorCode::InvalidArgument, "qwen4 dump_taps: empty out_dir");
    if (I.mc.num_layers < 2u) return Status::Err(ErrorCode::InvalidArgument, "qwen4 dump_taps: num_layers < 2");

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) return Status::Err(ErrorCode::IoError, "qwen4 dump_taps: create_directories failed: " + ec.message());

    std::lock_guard<std::mutex> ex(I.exec_mu);
    Q4_TRY(I.ensure_tap_copy_pipe());

    std::array<uint32_t, kDfMaxTaps> tap_layers{};
    uint32_t ntaps = 0;
    bool pre_mixer = true;
    if (I.nd16 != nullptr) {
        const NaxDraft16Config& dc = I.nd16->config();
        ntaps = dc.num_taps;
        for (uint32_t i = 0; i < ntaps; ++i) tap_layers[i] = dc.tap_layers[i];
        pre_mixer = dc.pre_mixer;
    } else if (I.mc.num_layers >= 37u) {
        ntaps = kNd16TapCount;
        tap_layers = {19u, 23u, 27u, 31u, 35u};
    } else {
        const uint32_t max_l = I.mc.num_layers - 2u;
        std::vector<uint32_t> cand;
        for (uint32_t l = 0; l <= max_l; ++l) {
            if (I.w->layers[l].full) cand.push_back(l);
        }
        if (cand.empty()) {
            for (uint32_t l = 0; l <= max_l; ++l) cand.push_back(l);
        }
        ntaps = std::min<uint32_t>(kNd16TapCount, static_cast<uint32_t>(cand.size()));
        for (uint32_t i = 0; i < ntaps; ++i) {
            const uint32_t idx = (ntaps == 1u) ? 0u : (i * (static_cast<uint32_t>(cand.size()) - 1u)) / (ntaps - 1u);
            tap_layers[i] = cand[idx];
        }
    }
    const uint32_t fusion_in = (ntaps + (pre_mixer ? I.HC : 0u)) * I.D;
    const uint64_t need_taps_bytes = uint64_t(I.R) * fusion_in * 2u;

    MetalBuffer tmp_taps;
    const bool need_alloc = !I.sc.taps.valid() || I.sc.taps.size < need_taps_bytes;
    if (need_alloc) Q4_TRY(I.dev->alloc_unwired_shared(need_taps_bytes, &tmp_taps));

    struct StateGuard {
        Impl& I;
        uint32_t old_ntaps;
        uint32_t old_stride;
        bool old_pre_mixer;
        std::vector<int32_t> old_map;
        MetalBuffer saved_taps;
        bool swapped = false;
        ~StateGuard() {
            I.df_ntaps = old_ntaps;
            I.tap_row_stride = old_stride;
            I.tap_pre_mixer = old_pre_mixer;
            I.df_tap_of_layer = std::move(old_map);
            if (swapped) I.sc.taps = std::move(saved_taps);
        }
    } guard{I, I.df_ntaps, I.tap_row_stride, I.tap_pre_mixer, I.df_tap_of_layer, MetalBuffer{}, false};

    I.df_ntaps = ntaps;
    I.tap_row_stride = fusion_in;
    I.tap_pre_mixer = pre_mixer;
    I.df_tap_of_layer.assign(I.mc.num_layers, -1);
    for (uint32_t i = 0; i < ntaps; ++i) I.df_tap_of_layer[tap_layers[i] + 1u] = static_cast<int32_t>(i);
    if (need_alloc) {
        guard.saved_taps = std::move(I.sc.taps);
        I.sc.taps = std::move(tmp_taps);
        guard.swapped = true;
    }

    const std::string ft_name = "f_t.bf16";
    const std::string ids_name = "top" + std::to_string(top_k) + "_ids.i32";
    const std::string lg_name = "top" + std::to_string(top_k) + "_logits.f32";
    const std::string pids_name = "prompt_ids.i32";
    const std::filesystem::path dir(out_dir);
    std::ofstream f_taps(dir / ft_name, std::ios::binary | std::ios::trunc);
    std::ofstream f_ids(dir / ids_name, std::ios::binary | std::ios::trunc);
    std::ofstream f_lg(dir / lg_name, std::ios::binary | std::ios::trunc);
    std::ofstream f_pids(dir / pids_name, std::ios::binary | std::ios::trunc);
    if (!f_taps || !f_ids || !f_lg || !f_pids) {
        return Status::Err(ErrorCode::IoError, "qwen4 dump_taps: failed to open output files under " + out_dir);
    }
    f_pids.write(reinterpret_cast<const char*>(prompt_tokens.data()), std::streamsize(size_t(P) * sizeof(int32_t)));

    const uint32_t seq = 0x80000000u | (I.next_seq_id++ & 0x7FFFFFFFu);
    SequenceKVState* kv = nullptr;
    Qwen4SlotState* st = nullptr;
    uint32_t idx = 0;
    Q4_TRY(I.acquire(seq, &kv, &st, &idx));
    Status st_run = Status::Ok();
    std::vector<int32_t> order(I.V);
    std::vector<int32_t> top_ids(top_k);
    std::vector<float> top_logits(top_k);

    const uint32_t f64 = (P / kResumeGranularity) * kResumeGranularity;
    uint32_t pos = 0;
    while (st_run.ok() && pos < P) {
        uint32_t end = std::min(P, pos + I.R);
        if (I.nax_enabled() && (P - f64) < kNaxMinRows && pos < f64 && end > f64) end = f64;
        const uint32_t rows = end - pos;

        PassReq p{};
        p.kv = kv; p.st = st; p.ids = prompt_tokens.data() + pos; p.pos0 = pos; p.rows = rows;
        p.head = Head::All; p.force_taps = true; p.skip_ingest = true;
        st_run = I.run_pass(p, nullptr);
        if (!st_run.ok()) break;

        f_taps.write(static_cast<const char*>(I.sc.taps.host_ptr),
                     std::streamsize(uint64_t(rows) * fusion_in * sizeof(uint16_t)));

        for (uint32_t r0 = 0; r0 < rows; r0 += kLogitRowBlock) {
            const uint32_t n = std::min(kLogitRowBlock, rows - r0);
            st_run = I.logits_block(I.sc.h, r0, n, I.sc.logits);
            if (!st_run.ok()) break;
            const auto* logits_ptr = static_cast<const float*>(I.sc.logits.host_ptr);
            for (uint32_t r = 0; r < n; ++r) {
                const float* row = logits_ptr + size_t(r) * I.V;
                for (uint32_t v = 0; v < I.V; ++v) order[v] = static_cast<int32_t>(v);
                std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                                  [row](int32_t a, int32_t b) { return logit_ranks_before(row, a, b); });
                for (uint32_t j = 0; j < top_k; ++j) {
                    const int32_t id = order[j];
                    top_ids[j] = id;
                    top_logits[j] = row[id];
                }
                f_ids.write(reinterpret_cast<const char*>(top_ids.data()), std::streamsize(size_t(top_k) * 4u));
                f_lg.write(reinterpret_cast<const char*>(top_logits.data()), std::streamsize(size_t(top_k) * 4u));
            }
        }
        pos = end;
    }
    I.mgr->release_slot(seq);
    f_taps.flush(); f_ids.flush(); f_lg.flush(); f_pids.flush();
    if (!st_run.ok()) return st_run;
    if (!f_taps || !f_ids || !f_lg || !f_pids) {
        return Status::Err(ErrorCode::IoError, "qwen4 dump_taps: stream write failed");
    }

    std::string cfg_sha;
    if (!I.target_config_sha256(&cfg_sha).ok()) {
        cfg_sha = canonical_target_config_sha256(format::sha256_hex(I.mc.json_sha.data(), I.mc.json_sha.size()));
    }
    std::ofstream f_man(dir / "manifest.json", std::ios::trunc);
    if (!f_man) return Status::Err(ErrorCode::IoError, "qwen4 dump_taps: failed to write manifest.json");
    f_man << "{\n"
          << "  \"format\": \"nax_draft16_taps_v1\",\n"
          << "  \"num_tokens\": " << P << ",\n"
          << "  \"hidden\": " << I.D << ",\n"
          << "  \"hc_count\": " << I.HC << ",\n"
          << "  \"num_taps\": " << ntaps << ",\n"
          << "  \"tap_layers\": [";
    for (uint32_t i = 0; i < ntaps; ++i) f_man << (i ? ", " : "") << tap_layers[i];
    f_man << "],\n"
          << "  \"pre_mixer\": " << (pre_mixer ? "true" : "false") << ",\n"
          << "  \"fusion_in\": " << fusion_in << ",\n"
          << "  \"vocab\": " << I.V << ",\n"
          << "  \"top_k\": " << top_k << ",\n"
          << "  \"target_config_sha256\": \"" << cfg_sha << "\",\n"
          << "  \"files\": {\n"
          << "    \"f_t\": \"" << ft_name << "\",\n"
          << "    \"top_ids\": \"" << ids_name << "\",\n"
          << "    \"top_logits\": \"" << lg_name << "\",\n"
          << "    \"prompt_ids\": \"" << pids_name << "\"\n"
          << "  }\n"
          << "}\n";
    if (!f_man) return Status::Err(ErrorCode::IoError, "qwen4 dump_taps: manifest.json write failed");
    return Status::Ok();
}

Status Qwen4Engine::set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) {
    Impl& I = *impl_;
    I.rt_spec.store(spec_enabled);
    I.rt_screen.store(head_screen_enabled);
    I.rt_cut.store(cut_override);
    std::lock_guard<std::mutex> lk(I.state_mu);
    I.metrics.spec_enabled = spec_enabled && (I.mtp_active || I.p6_spec_active());  // == metrics_snapshot()
    return Status::Ok();
}

armature::RuntimeAbFlags Qwen4Engine::runtime_ab_flags() const {
    const Impl& I = *impl_;
    return {I.rt_spec.load(), I.rt_screen.load(), I.rt_cut.load()};
}

armature::cache::MorphSessionCorpus* Qwen4Engine::morph_corpus() noexcept { return impl_->morph_corpus.get(); }

PrometheusSnapshot Qwen4Engine::metrics_snapshot() const {
    const Impl& I = *impl_;
    PrometheusSnapshot s;
    {
        std::lock_guard<std::mutex> lk(I.state_mu);
        s = I.metrics;
    }
    s.spec_enabled = (I.mtp_active || I.p6_spec_active()) && I.rt_spec.load();
    if (!s.spec_enabled) {
        s.spec_draft_tokens_total = 0;
        s.spec_accepted_total = 0;
        s.spec_drafts_total = 0;
    }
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
    s.weight_tier = I.fitq ? "fitq" : (I.dynamoq ? "dynamoq" : "bf16+fp8_block128");
    // Resolved (configured) speculative mode, like Inkling's server_info; the runtime A/B flag is reported through
    // metrics (spec_enabled). draft_tier names the model drafter of that mode (suffix drafts need no weights).
    const SpecMode m = I.p6_mode;
    s.spec_mode = qwen4_spec_mode_name(m);
    s.draft_tier = (m == SpecMode::DFlash2 || m == SpecMode::SuffixDFlash2) ? "dflash2"
                   : (m == SpecMode::NaxDraft16)                            ? "nax-draft16"
                   : (m == SpecMode::SoloSpec)                              ? "solospec"
                   : (m == SpecMode::Mtp || m == SpecMode::SuffixMtp)       ? "mtp"
                   : m == SpecMode::SuffixOnly                              ? "suffix"
                                                                            : "none";
    if (I.df != nullptr) s.dflash_prec = I.df->format() == DFlash2WeightFormat::Fitq ? "fitq" : "bf16";
    if (I.nd16 != nullptr) s.dflash_prec = "wht_int4";
    if (I.solospec != nullptr) s.dflash_prec = "bf16_lora";
    s.kv_dtype = "bf16";
    s.model_family = "qwen4";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len = I.cfg.max_model_len;
    s.max_num_seqs = static_cast<uint32_t>(I.states.size());
    s.prefill_chunk = I.cfg.prefill_chunk;
    s.busy_chunk = I.cfg.busy_chunk;
    // Max drafts per verify over the active tiers (0 when spec is off).
    uint32_t mk = I.mtp_active ? I.kmax_lin : 0u;  // P6R: linear MTP chain up to 15 (greedy) when R16 is live
    if (I.p6_has_suffix()) mk = std::max(mk, std::min<uint32_t>(I.kmax, kSuffixMaxCopyK));
    if (I.df != nullptr) mk = std::max(mk, std::min<uint32_t>(I.kmax, I.df->config().block_size - 1u));
    if (I.nd16 != nullptr) {
        const uint32_t nd_max = I.no_p6d_tree16 ? kMaxSpecK : (I.nd16->config().block_size - 1u);
        mk = std::max(mk, nd_max);
    }
    if (I.solospec != nullptr) mk = std::max(mk, I.solospec_block() - 1u);
    s.spec_max_k = mk;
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
        const bool all = o.all_logits || o.collect_layers;
        Impl::PrefillJob j{};
        j.kv = kv; j.st = st; j.ids = ids.data(); j.P = P; j.start = m.matched_tokens; j.all_rows = all;
        j.collect = o.collect_layers; j.mtp = I.mtp_active; j.collect_mtp = o.collect_mtp && I.mtp_active; j.dbg = out;
        j.screen = o.head_screen;
        I.prefill_init(j, o.use_prefix_cache);
        s = I.prefill_run(j, UINT32_MAX, [&](uint32_t, uint32_t n, const float* logits) {
            out->logits.insert(out->logits.end(), logits, logits + size_t(n) * I.V);
        });
        if (s.ok() && !all && !j.screened) {
            const float* l = static_cast<const float*>(I.sc.logits.host_ptr);
            out->logits.assign(l, l + I.V);
        }
        if (s.ok()) out->gen_tokens.push_back(j.tok);
        const uint32_t want = o.greedy_tokens + 1u;
        // P6 cascade (greedy): Tier-0 suffix -> DFlash2 -> MTP -> plain, exactly as the serving worker decides.
        std::unique_ptr<SuffixCascade> cas;
        if (s.ok() && o.spec && I.p6_spec_active()) {
            s = SuffixCascade::create(I.p6_cascade_config(), I.p6_suffix_on && I.p6_has_suffix(), &cas);
            if (s.ok()) {
                cas->ingest(ids.data(), ids.size());
                cas->ingest(out->gen_tokens.data(), out->gen_tokens.size());
            }
        }
        while (s.ok() && out->gen_tokens.size() < want) {
            const uint32_t g = static_cast<uint32_t>(out->gen_tokens.size());
            DraftTier tier = DraftTier::None;
            if (cas && I.p6_feasible(*kv, nullptr)) {
                Impl::SpecOut so;
                std::vector<float> lg;
                Impl::SpecFuse pfz{};
                pfz.gen = g; pfz.budget = want;  // the debug loop stops once `want` tokens are generated
                s = I.p6_cascade_step(*cas, kv, st, out->gen_tokens.back(), nullptr, 0, &so, &tier, &lg, &pfz);
                if (!s.ok()) break;
                if (tier == DraftTier::Suffix || tier == DraftTier::DFlash2 || tier == DraftTier::NaxDraft16) {
                    out->spec_steps += 1;
                    out->spec_proposed += so.k;
                    out->spec_accepted += so.accepted;
                    out->spec_m.push_back(so.accepted + 1u);
                    for (size_t i = 0; i < so.toks.size() && out->gen_tokens.size() < want; ++i) {
                        out->gen_tokens.push_back(so.toks[i]);
                        cas->ingest(&so.toks[i], 1);
                        out->gen_logits.insert(out->gen_logits.end(), lg.begin() + std::ptrdiff_t(i * I.V),
                                               lg.begin() + std::ptrdiff_t((i + 1) * I.V));
                    }
                    continue;
                }
            }
            if ((cas == nullptr || tier == DraftTier::Mtp) && o.spec && I.spec_feasible(*kv, *st, nullptr)) {
                Impl::SpecOut so;
                Impl::SpecDebug sd{};
                std::vector<float> lg;
                sd.logits = o.head_screen ? nullptr : &lg;
                sd.chain_ids = &out->mtp_chain_ids;
                sd.chain_logits = &out->mtp_chain_logits;
                sd.drafts = &out->spec_drafts;
                if (!o.oracle.empty()) {
                    sd.oracle = g < o.oracle.size() ? o.oracle.data() + g : nullptr;
                    sd.oracle_n = g < o.oracle.size() ? static_cast<uint32_t>(o.oracle.size()) - g : 0u;
                    sd.force_accept = o.force_accept;
                    sd.tree_oracle = o.tree_oracle;
                }
                const uint32_t k0 = o.spec_k != 0 ? o.spec_k : 4u;
                const uint32_t kk = I.spec_k(k0, *kv);
                Impl::SpecFuse fz{};
                fz.adaptive_k = k0; fz.adaptive = false; fz.gen = g; fz.budget = want; // fixed k, stop at `want` tokens
                s = I.spec_step(kv, st, out->gen_tokens.back(), nullptr, 0, kk, &so, &sd, &fz);
                if (!s.ok()) break;
                out->spec_steps += 1;
                out->spec_proposed += so.k;
                out->spec_accepted += so.accepted;
                out->spec_m.push_back(so.accepted + 1u);
                for (size_t i = 0; i < so.toks.size() && out->gen_tokens.size() < want; ++i) {
                    out->gen_tokens.push_back(so.toks[i]);
                    if (cas) cas->ingest(&so.toks[i], 1);
                    if (!o.head_screen) {
                        out->gen_logits.insert(out->gen_logits.end(), lg.begin() + std::ptrdiff_t(i * I.V),
                                               lg.begin() + std::ptrdiff_t((i + 1) * I.V));
                    }
                }
            } else {
                Impl::DecSlot ds{kv, st, out->gen_tokens.back(), nullptr, 0, -1};
                std::vector<float> lg;
                s = I.decode_batch(&ds, 1, o.head_screen, o.head_screen ? nullptr : &lg);
                if (!s.ok()) break;
                out->gen_tokens.push_back(ds.out_tok);
                if (cas) cas->ingest(&ds.out_tok, 1);
                out->gen_logits.insert(out->gen_logits.end(), lg.begin(), lg.end());
            }
        }
        if (kv != nullptr) out->final_page_ids = kv->full_page_ids;
        if (s.ok() && kv != nullptr && I.mtp_active && !out->mtp_cow_mirrored_page_ids.empty()) {
            // Content check of the COW'd page's MTP index plane vs the slot's MTP QSA keys (page index of that pid).
            const uint32_t f = I.mc.num_full();
            const uint64_t pkb = uint64_t(I.pt / QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
            const int32_t pid = out->mtp_cow_mirrored_page_ids.back();
            const FullLayerKVViews v = get_full_layer_kv_views(*I.mgr, *kv, f);
            bool match = false;
            for (size_t i = 0; i < kv->full_page_ids.size(); ++i) {
                if (kv->full_page_ids[i] != pid || v.index_keys.host_ptr == nullptr) continue;
                match = std::memcmp(static_cast<const uint8_t*>(v.index_keys.host_ptr) + uint64_t(pid) * pkb,
                                    static_cast<const uint8_t*>(st->qsa_keys[f].host_ptr) + uint64_t(i) * pkb, pkb) == 0;
            }
            out->mtp_cow_index_match = match;
        }
    }
    I.mgr->release_slot(seq);
    return s;
}

Qwen4Engine::P6tCounters Qwen4Engine::debug_p6t_counters() const noexcept {
    const Impl& I = *impl_;
    P6tCounters c{};
    c.litetree_plans = I.c_p6t_lt_plans.load();
    c.litetree_fallbacks = I.c_p6t_lt_fallback.load();
    c.carry_blocks = I.c_p6t_carry_blocks.load();
    c.carry_rows = I.c_p6t_carry_rows.load();
    c.solospec_steps = I.c_p6t_ss_steps.load();
    c.solospec_drafted = I.c_p6t_ss_drafted.load();
    c.solospec_accepted = I.c_p6t_ss_accepted.load();
    c.litetree_on = I.lt_scorer != nullptr && I.p6_nd16_ready();
    c.carry_on = I.p6_nd16_ready() && I.nd16_carry_on();
    c.solospec_on = I.solospec != nullptr && I.p6_has_solospec();
    c.verify_r16_on = !I.no_p6t_verify_r16;
    return c;
}

Qwen4Engine::R2Counters Qwen4Engine::debug_r2_counters() const noexcept {
    const Impl& I = *impl_;
    R2Counters c{};
    c.snap_checkpoints = I.c_r2_checkpoints.load();
    c.deferred_captures = I.c_r2_deferred.load();
    c.batch_spec_steps = I.c_r2_bs_steps.load();
    c.batch_spec_rows = I.c_r2_bs_rows.load();
    c.batch_spec_drafted = I.c_r2_bs_drafted.load();
    c.batch_spec_accepted = I.c_r2_bs_accepted.load();
    c.batch_spec_gate_closed = I.c_r2_bs_closed.load();
    c.morph_bypass_steps = I.c_r2_morph_bypass.load();
    c.morph_grafts = I.c_r2_morph_grafts.load();
    c.r3_batch_nd16_calls = I.c_r3_batch_nd16_calls.load();
    c.r3_batch_nd16_slots = I.c_r3_batch_nd16_slots.load();
    c.morph_on = !I.morph.empty();
    c.batch_spec_on = !I.no_q4_r2_batch_spec;
    c.batch_spec_nax_on = I.q4_r2_batch_spec_nax && I.p6q_fast_verify_on(kMaxTreeRows);
    c.r3_batch_nd16_on = !I.no_q4_r3_batch_nd16 && I.p6_nd16_ready();
    c.busy_chunk_rows = I.busy_chunk_rows(1u);
    c.busy_chunk_rows_multi = I.busy_chunk_rows(2u);
    return c;
}

void Qwen4Engine::debug_force_batch_spec(uint32_t k) noexcept { impl_->bs_force_k.store(k); }
void Qwen4Engine::debug_force_morph_graft(bool on) noexcept { impl_->morph_force_graft.store(on); }
size_t Qwen4Engine::debug_deferred_count() const {
    std::lock_guard<std::mutex> ex(impl_->exec_mu);
    return impl_->deferred.size();
}

Qwen4Engine::P6vCounters Qwen4Engine::debug_p6v_counters() const noexcept {
    const Impl& I = *impl_;
    P6vCounters c{};
    c.dense_dec = I.c_p6v_dense_dec.load();
    c.hc_fused = I.c_p6v_hc_fused.load();
    c.lm_argmax = I.c_p6v_lm_argmax.load();
    c.lm_logits = I.c_p6v_lm_logits.load();
    c.dense_nax = I.c_p6v_dense_nax.load();
    c.nax_hc_fused = I.c_p6v_nax_hc_fused.load();
    c.lm_nax = I.c_p6v_lm_nax.load();
    c.moe_dec = I.c_p6v_moe_dec.load();
    c.moe_pf = I.c_p6v_moe_pf.load();
    c.fv_frames = I.c_p6v_fv_frames.load();
    c.dense_dec_on = I.p6v_dense_dec;
    c.dense_nax_on = I.p6v_dense_nax;
    c.moe_dec_on = I.p6v_moe_dec;
    c.moe_pf_on = I.p6v_moe_pf;
    c.fv_on = I.p6v_fv;
    return c;
}

Status Qwen4Engine::dump_nd16_rollout(const std::vector<int32_t>& prompt, uint32_t gen_tokens,
                                      const std::string& shard_dir, Nd16RolloutStats* stats) {
    Impl& I = *impl_;
    if (prompt.empty() || gen_tokens == 0u || shard_dir.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 nd16-rollout-dump: empty prompt / --gen 0 / no --out");
    }
    if (!I.p6_nd16_ready()) {
        return Status::Err(ErrorCode::Unsupported,
                           "qwen4 nd16-rollout-dump: requires --spec nax-draft-16 with a loaded --draft-model");
    }
    const NaxDraft16Config& c = I.nd16->config();
    const uint32_t out_rows = c.block_size - c.output_row_offset;
    const uint32_t depth = std::min<uint32_t>({c.block_size - 1u, out_rows, kLiteTreeMaxDepth});
    const uint32_t P = static_cast<uint32_t>(prompt.size());
    if (depth == 0u) return Status::Err(ErrorCode::Unsupported, "qwen4 nd16-rollout-dump: drafter block too small");
    if (uint64_t(P) + 2u > I.cfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "qwen4 nd16-rollout-dump: prompt exceeds max_model_len");
    }
    Q4_TRY(I.check_ids(prompt.data(), P));
    const uint32_t want = std::min<uint32_t>(gen_tokens, I.cfg.max_model_len - P);

    std::lock_guard<std::mutex> ex(I.exec_mu);
    Impl::Nd16Rollout ro{};
    ro.depth = depth;
    ro.H = c.hidden;
    const uint32_t seq = 0x10000000u | (I.next_seq_id++ & 0x0FFFFFFFu);
    SequenceKVState* kv = nullptr;
    Qwen4SlotState* st = nullptr;
    uint32_t idx = 0;
    Q4_TRY(I.acquire(seq, &kv, &st, &idx));
    struct Release {
        Impl& I;
        uint32_t seq;
        ~Release() {
            I.nd16_rollout = nullptr;
            I.mgr->release_slot(seq);
        }
    } release{I, seq};
    I.nd16_rollout = &ro;
    std::vector<int32_t> gen;
    gen.reserve(want + kMaxTreeRows);
    uint32_t steps = 0, accepted = 0;
    Impl::PrefillJob j{};
    j.kv = kv; j.st = st; j.ids = prompt.data(); j.P = P; j.start = 0; j.mtp = I.mtp_active;
    I.prefill_init(j, false);
    Q4_TRY(I.prefill_run(j, UINT32_MAX, [](uint32_t, uint32_t, const float*) {}));
    gen.push_back(j.tok);
    while (gen.size() < want) {
        if (I.p6_feasible(*kv, nullptr)) {
            // ND16 every step (no suffix tier: every step must draft). Greedy; fused Commit + Next-Draft like serving.
            const uint32_t cap = I.no_p6d_tree16 ? kMaxSpecK : (kMaxTreeRows - 1u);
            const uint32_t max_k = std::min<uint32_t>(cap, I.cfg.max_model_len - kv->seq_len - 1u);
            Impl::SpecOut so;
            Impl::SpecFuse fz{};
            fz.gen = static_cast<uint32_t>(gen.size());
            fz.budget = want;
            Q4_TRY(I.p6_nd16_step(kv, st, gen.back(), nullptr, 0, max_k, &so, nullptr, &fz));
            steps += 1;
            accepted += so.accepted;
            for (size_t i = 0; i < so.toks.size() && gen.size() < want; ++i) gen.push_back(so.toks[i]);
        } else {
            Impl::DecSlot ds{kv, st, gen.back(), nullptr, 0, -1};
            Q4_TRY(I.decode_batch(&ds, 1, false, nullptr));
            gen.push_back(ds.out_tok);
        }
    }
    I.nd16_rollout = nullptr;

    const size_t N = ro.root.size();
    if (stats != nullptr) {
        *stats = Nd16RolloutStats{};
        stats->prompt_tokens = P; stats->gen_tokens = static_cast<uint32_t>(gen.size());
        stats->samples = static_cast<uint32_t>(N); stats->depth = depth; stats->k = kLiteTreeMaxK;
        stats->d_embed = c.hidden; stats->spec_steps = steps; stats->spec_accepted = accepted;
    }
    if (N == 0) {
        return Status::Err(ErrorCode::Unsupported, "qwen4 nd16-rollout-dump: generation took no ND16 spec step");
    }
    // Targets from the greedy transcript: root_tok sits at full_seq[S], depth d + 1 at full_seq[S + 1 + d].
    std::vector<int32_t> full(prompt);
    full.insert(full.end(), gen.begin(), gen.end());
    ro.target.assign(N * depth, -1);
    for (size_t i = 0; i < N; ++i) {
        const size_t S = static_cast<size_t>(ro.S[i]);
        if (S >= full.size() || full[S] != ro.root[i]) {
            return Status::Err(ErrorCode::FormatError, "qwen4 nd16-rollout-dump: root token / transcript mismatch");
        }
        for (uint32_t d = 0; d < depth; ++d) {
            const size_t t = S + 1u + d;
            if (t < full.size()) ro.target[i * depth + d] = full[t];
        }
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir(shard_dir);
    fs::create_directories(dir, ec);
    if (ec) return Status::Err(ErrorCode::IoError, "qwen4 nd16-rollout-dump: create_directories " + shard_dir);
    auto write_bin = [&dir](const char* name, const void* data, size_t bytes) -> bool {
        std::ofstream f(dir / name, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(static_cast<const char*>(data), std::streamsize(bytes));
        return static_cast<bool>(f);
    };
    const bool ok = write_bin("root_tok.bin", ro.root.data(), N * sizeof(int32_t)) &&
                    write_bin("cand_ids.bin", ro.cand_ids.data(), ro.cand_ids.size() * sizeof(int32_t)) &&
                    write_bin("cand_lp.bin", ro.cand_lp.data(), ro.cand_lp.size() * sizeof(float)) &&
                    write_bin("none_lp.bin", ro.none_lp.data(), ro.none_lp.size() * sizeof(float)) &&
                    write_bin("hfinal_bf16.bin", ro.hfinal.data(), ro.hfinal.size() * sizeof(uint16_t)) &&
                    write_bin("target_tokens.bin", ro.target.data(), ro.target.size() * sizeof(int32_t));
    if (!ok) return Status::Err(ErrorCode::IoError, "qwen4 nd16-rollout-dump: failed to write shard files under " + shard_dir);
    std::ostringstream m;
    m << "{\"format\":\"nd16_rollout_v1\",\"num_samples\":" << N << ",\"depth\":" << depth << ",\"k\":" << kLiteTreeMaxK
      << ",\"d_embed\":" << c.hidden << ",\"files\":{\"root_tok\":\"root_tok.bin\",\"cand_ids\":\"cand_ids.bin\","
      << "\"cand_lp\":\"cand_lp.bin\",\"none_lp\":\"none_lp.bin\",\"hfinal_bf16\":\"hfinal_bf16.bin\","
      << "\"target_tokens\":\"target_tokens.bin\"},\"prompt_tokens\":" << P << ",\"gen_tokens\":" << gen.size()
      << ",\"spec_steps\":" << steps << ",\"spec_accepted\":" << accepted << ",\"block_size\":" << c.block_size
      << ",\"output_row_offset\":" << c.output_row_offset << ",\"vocab\":" << I.V
      << ",\"drafter_topk\":\"" << (I.nd16->shortlist_topk_enabled() ? "gpu" : "cpu") << "\"}\n";
    // manifest.json last: its presence marks a complete shard (--skip-existing).
    const std::string ms = m.str();
    if (!write_bin("manifest.json", ms.data(), ms.size())) {
        return Status::Err(ErrorCode::IoError, "qwen4 nd16-rollout-dump: failed to write manifest.json");
    }
    return Status::Ok();
}

Status Qwen4Engine::debug_decode_batch(const std::vector<std::vector<int32_t>>& prompts, uint32_t steps,
                                       std::vector<DebugForwardResult>* out, bool head_screen) {
    Impl& I = *impl_;
    const uint32_t B = static_cast<uint32_t>(prompts.size());
    if (out == nullptr || B == 0 || B > kMaxDecodeBatch || B > I.states.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 debug_decode_batch: bad args");
    }
    out->assign(B, DebugForwardResult{});
    std::lock_guard<std::mutex> ex(I.exec_mu);
    std::vector<uint32_t> seqs;
    Impl::DecSlot ds[kMaxDecodeBatch];
    Status s = Status::Ok();
    for (uint32_t b = 0; b < B && s.ok(); ++b) {
        if (prompts[b].empty()) {
            s = Status::Err(ErrorCode::InvalidArgument, "qwen4 debug_decode_batch: empty prompt");
            break;
        }
        const uint32_t seq = 0x20000000u | (I.next_seq_id++ & 0x1FFFFFFFu);
        SequenceKVState* kv = nullptr;
        Qwen4SlotState* st = nullptr;
        uint32_t idx = 0;
        s = I.acquire(seq, &kv, &st, &idx);
        if (!s.ok()) break;
        seqs.push_back(seq);
        Impl::PrefillJob j{};
        j.kv = kv; j.st = st; j.ids = prompts[b].data(); j.P = static_cast<uint32_t>(prompts[b].size());
        I.prefill_init(j, /*capture=*/false);
        s = I.prefill_run(j, UINT32_MAX, [](uint32_t, uint32_t, const float*) {});
        if (!s.ok()) break;
        (*out)[b].gen_tokens.push_back(j.tok);
        ds[b] = Impl::DecSlot{kv, st, j.tok, nullptr, 0, -1};
    }
    std::vector<float> lg;
    for (uint32_t step = 0; step < steps && s.ok(); ++step) {
        s = I.decode_batch(ds, B, head_screen, head_screen ? nullptr : &lg);
        if (!s.ok()) break;
        const auto* tv = static_cast<const float*>(I.sc.am_vals.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            DebugForwardResult& r = (*out)[b];
            r.gen_tokens.push_back(ds[b].out_tok);
            r.gen_top_vals.push_back(tv[b]);
            if (!head_screen) {
                r.gen_logits.insert(r.gen_logits.end(), lg.begin() + std::ptrdiff_t(size_t(b) * I.V),
                                    lg.begin() + std::ptrdiff_t(size_t(b + 1) * I.V));
            }
            ds[b].in_tok = ds[b].out_tok;
        }
    }
    for (uint32_t seq : seqs) I.mgr->release_slot(seq);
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

void Qwen4Engine::debug_set_nax_enabled(bool on) noexcept { impl_->nax_on.store(on); }

void Qwen4Engine::debug_set_spec_oracle(std::vector<int32_t> oracle, uint32_t force_accept) {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    impl_->dbg_oracle = std::move(oracle);
    impl_->dbg_force_accept = force_accept;
}

bool Qwen4Engine::nax_available() const noexcept { return impl_->nax_ready && !impl_->no_nax; }

bool Qwen4Engine::mtp_active() const noexcept { return impl_->mtp_active; }

bool Qwen4Engine::head_screen_available() const noexcept { return impl_->screen_ok; }

uint32_t Qwen4Engine::debug_max_decode_batch() const noexcept { return impl_->max_batch_seen.load(); }

void Qwen4Engine::debug_reset_max_decode_batch() noexcept { impl_->max_batch_seen.store(0); }

M4DebugCounters Qwen4Engine::debug_m4_counters() const noexcept {
    const Impl& I = *impl_;
    M4DebugCounters c;
    c.nax_m4_passes = I.c_nax_m4.load();
    c.batch_conv_frames = I.c_batch_conv.load();
    c.screened_drafts = I.c_screened.load();
    c.fused_frames = I.c_fused.load();
    c.cached_hits = I.c_cache_hit.load();
    c.cached_misses = I.c_cache_miss.load();
    return c;
}

void Qwen4Engine::debug_reset_m4_counters() noexcept {
    Impl& I = *impl_;
    for (auto* a : {&I.c_nax_m4, &I.c_batch_conv, &I.c_screened, &I.c_fused, &I.c_cache_hit, &I.c_cache_miss}) a->store(0);
}

M5DebugCounters Qwen4Engine::debug_m5_counters() const noexcept {
    const Impl& I = *impl_;
    M5DebugCounters c;
    c.nax_qsa_calls = I.c_nax_qsa.load();
    c.batch_screened = I.c_batch_screened.load();
    c.prompt_screened = I.c_prompt_screened.load();
    c.q4_drafts = I.c_q4_drafts.load();
    c.fused_norm_rope = I.c_fused_norm_rope.load();
    c.batched_qsa_frames = I.c_batched_qsa.load();
    c.replay_all_commits = I.c_replay_all.load();
    c.ple_async_hits = I.c_ple_async_hits.load();
    return c;
}

void Qwen4Engine::debug_reset_m5_counters() noexcept {
    Impl& I = *impl_;
    for (auto* a : {&I.c_nax_qsa, &I.c_batch_screened, &I.c_prompt_screened, &I.c_q4_drafts, &I.c_fused_norm_rope,
                    &I.c_batched_qsa, &I.c_replay_all, &I.c_ple_async_hits}) {
        a->store(0);
    }
}

bool Qwen4Engine::q4_draft_available() const noexcept { return impl_->use_q4(); }

const Hash256& Qwen4Engine::debug_build_fp() const noexcept { return impl_->build_fp; }

SpecMode Qwen4Engine::effective_spec_mode() const noexcept { return impl_->p6_mode; }

bool Qwen4Engine::fitq_container() const noexcept { return impl_->fitq; }

Qwen4Engine::FitqFacts Qwen4Engine::debug_fitq_facts() const noexcept {
    FitqFacts f{};
    const Qwen4Weights& w = *impl_->w;
    f.sign_records = w.fq_sign_records;
    f.skipped_records = w.fq_skipped_records;
    f.unwired_spans = w.fq_unwired_spans;
    f.fitq_unwired_buffers = w.fitq_unwired_buffer_count();
    f.ple_shards = static_cast<uint32_t>(w.fq_ple_shards.size());
    f.ple_rows_per_shard = w.fq_ple_rows_per_shard;
    f.mtp_from_sidecar = w.mtp_from_sidecar;
    return f;
}

Status Qwen4Engine::debug_fitq_ple_row(uint64_t row, std::vector<uint16_t>* out) const {
    const Qwen4Weights& w = *impl_->w;
    if (out == nullptr || !w.fitq || !w.ple.present || row >= w.ple.table_rows) {
        return Status::Err(ErrorCode::InvalidArgument, "debug_fitq_ple_row: no FITQ PLE row");
    }
    out->assign(w.ple.head_dim, 0);
    w.fitq_ple_row_bf16(row, out->data());
    return Status::Ok();
}

Qwen4Engine::DynamoQFacts Qwen4Engine::debug_dynamoq_facts() const noexcept {
    const Impl& I = *impl_;
    const Qwen4Weights& w = *I.w;
    DynamoQFacts f;
    f.dynamoq = w.dynamoq;
    f.dq_tensors = w.dq_tensors;
    f.dq_moe_layers = w.dq_moe_layers;
    f.lm_head_bits = w.dq_lm_head.valid() ? w.dq_lm_head.w.bits : 0u;
    f.q4_rotated_head = I.q4_rotated && I.q4_draft_ok;
    f.ple_rows = w.dq_ple.rows;
    f.mtp_present = w.mtp.present;
    f.mtp_fp8_experts = w.mtp_fp8_experts;
    f.moe_nax_calls = I.c_dq_moe_nax.load();
    f.moe_strict_calls = I.c_dq_moe_strict.load();
    return f;
}

Status Qwen4Engine::debug_dynamoq_ple_row(uint64_t row, std::vector<uint16_t>* out) const {
    const Qwen4Weights& w = *impl_->w;
    if (out == nullptr || !w.dynamoq || !w.dq_ple.valid() || row >= w.dq_ple.rows) {
        return Status::Err(ErrorCode::InvalidArgument, "debug_dynamoq_ple_row: no DynamoQ PLE row");
    }
    out->assign(w.dq_ple.head_dim, 0);
    w.dq_ple_row_bf16(row, out->data());
    return Status::Ok();
}

Qwen4Engine::P6Counters Qwen4Engine::debug_p6_counters() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    return impl_->p6c;
}

Qwen4Engine::P6nCounters Qwen4Engine::debug_p6n_counters() const noexcept {
    const Impl& I = *impl_;
    P6nCounters c;
    c.q1_draft_ok = I.q1_draft_ok;
    c.q1_drafts = I.c_q1_drafts.load();
    c.mtp_fc_fused = I.c_mtp_fc_fused.load();
    c.router_gemm = I.c_router_gemm.load();
    return c;
}

Qwen4Engine::P6oCounters Qwen4Engine::debug_p6o_counters() const noexcept {
    const Impl& I = *impl_;
    P6oCounters c;
    c.hc_read_nax = I.c_p6o_hc_nax.load();
    c.moe_scan_p6o = I.c_p6o_moe_scan.load();
    c.lm_head_argmax_p6o = I.c_p6o_lm_argmax.load();
    c.moe_gu_wht_p6o = I.c_p6o_gu_wht.load();
    c.batch_moe_nax = I.c_p6o_batch_moe_nax.load();
    c.dq_gemv_p6o = I.c_p6o_dq_gemv.load();
    c.hc_batch_min = I.hc_batch_min();
    c.mtp_q1_p6o = I.c_p6o_q1.load();
    c.mtp_quant_mask = I.p6o_mtp_mask;
    c.mtp_quant_bytes = I.p6o_mtp_bytes;
    c.mtp_fc_q8 = I.c_p6o_mtp_fc.load();
    c.mtp_layer_q = I.c_p6o_mtp_layer.load();
    if (I.p6o_q1_on) {
        c.q1_block_rows = I.p6o_q1.block;
        c.q1_topk = I.p6o_q1.topk;
        c.q1_scale_group = I.p6o_q1.sg;
        c.q1_fused = I.p6o_q1.fused;
    }
    if (I.p6o_q1_shadow && I.p6o_q1_on) {
        std::lock_guard<std::mutex> ex(I.exec_mu);
        I.p6o_shadow_counts(Impl::kP6oShadowMax, &c.q1_shadow_picks, &c.q1_shadow_agree);
    }
    return c;
}

void Qwen4Engine::debug_reset_p6o_counters() noexcept {
    Impl& I = *impl_;
    I.c_p6o_hc_nax = 0;
    I.c_p6o_moe_scan = 0;
    I.c_p6o_lm_argmax = 0;
    I.c_p6o_gu_wht = 0;
    I.c_p6o_batch_moe_nax = 0;
    I.c_p6o_dq_gemv = 0;
    I.c_p6o_q1 = 0;
    I.c_p6o_mtp_fc = 0;
    I.c_p6o_mtp_layer = 0;
}

Qwen4Engine::P6pCounters Qwen4Engine::debug_p6p_counters() const noexcept {
    const Impl& I = *impl_;
    P6pCounters c;
    c.moe_gu_p6p = I.c_p6p_moe_gu.load();
    c.moe_dc_p6p = I.c_p6p_moe_dc.load();
    c.gdn_conv_norm_p6p = I.c_p6p_gdn_conv_norm.load();
    c.moe_gu_on = I.p6p_gu_on();
    c.moe_dc_on = I.p6p_dc_on() && (I.p_dq_dc_p6p[0].valid() || I.p_dq_dc_p6p[1].valid() || I.p_dq_dc_p6p[2].valid());
    c.gdn_prefill_on = I.p6p_gdn_on();
    c.attn_decode_on = I.k.opts().p6p_attn_decode;
    c.dq_nax_bm128_on = I.dynamoq && I.dq.opts().p6p_dq_nax_bm128;
    return c;
}

void Qwen4Engine::debug_reset_p6p_counters() noexcept {
    Impl& I = *impl_;
    I.c_p6p_moe_gu = 0;
    I.c_p6p_moe_dc = 0;
    I.c_p6p_gdn_conv_norm = 0;
}

Qwen4Engine::P6qCounters Qwen4Engine::debug_p6q_counters() const noexcept {
    const Impl& I = *impl_;
    P6qCounters c;
    c.fast_verify_steps = I.c_p6q_fast_verify.load();
    c.tree_mtp_steps = I.c_p6q_tree_steps.load();
    c.tree_mtp_nodes = I.c_p6q_tree_nodes.load();
    c.tree_mtp_accepted = I.c_p6q_tree_accepted.load();
    c.tree_mtp_branched = I.c_p6q_tree_branched.load();
    c.tree_mtp_passes = I.c_p6q_tree_passes.load();
    c.tree_mtp_noncontig = I.c_p6q_tree_noncontig.load();
    c.a8_dense_calls = I.c_p6q_a8_dense.load();
    c.a8_hc_fused = I.c_p6q_a8_hc.load();
    c.a8_moe_calls = I.c_p6q_a8_moe.load();
    c.fast_verify_on = I.p6q_fast_verify_on(kMaxDecodeBatch);
    c.tree_mtp_on = I.p6q_tree_ready;
    c.a8_dense_on = I.p6q_a8_dense;
    c.a8_moe_on = I.p6q_a8_moe;
    return c;
}

void Qwen4Engine::debug_reset_p6q_counters() noexcept {
    Impl& I = *impl_;
    I.c_p6q_fast_verify = 0;
    I.c_p6q_tree_steps = 0;
    I.c_p6q_tree_nodes = 0;
    I.c_p6q_tree_accepted = 0;
    I.c_p6q_tree_branched = 0;
    I.c_p6q_tree_passes = 0;
    I.c_p6q_tree_noncontig = 0;
    I.c_p6q_a8_dense = 0;
    I.c_p6q_a8_hc = 0;
    I.c_p6q_a8_moe = 0;
}

Qwen4Engine::P6rCounters Qwen4Engine::debug_p6r_counters() const noexcept {
    const Impl& I = *impl_;
    P6rCounters c;
    c.r16_steps = I.c_p6r_r16_steps.load();
    c.r16_rows = I.c_p6r_r16_rows.load();
    c.r16_fused = I.c_p6r_r16_fused.load();
    c.r16_max_rows = I.c_p6r_max_rows.load();
    c.sampled_fused = I.c_p6r_sampled_fused.load();
    c.sampled_hits = I.c_p6r_sampled_hits.load();
    c.sampled_misses = I.c_p6r_sampled_misses.load();
    c.fv_a8_calls = I.c_p6r_fv_a8.load();
    c.kmax_linear = I.kmax_lin;
    c.fv_min_rows = I.p6r_fv_min_rows;
    c.r16_on = I.p6r_r16_infra && I.kmax_lin > kMaxSpecK;
    c.fast_ramp_on = I.p6r_on;
    c.sampled_fuse_on = I.p6r_sampled_fuse_on();
    c.fv_a8_hook_on = I.p6r_fv_a8_hook() && I.p6q_fast_verify_on(kMaxDecodeBatch);
    return c;
}

void Qwen4Engine::debug_reset_p6r_counters() noexcept {
    Impl& I = *impl_;
    I.c_p6r_r16_steps = 0;
    I.c_p6r_r16_rows = 0;
    I.c_p6r_r16_fused = 0;
    I.c_p6r_max_rows = 0;
    I.c_p6r_sampled_fused = 0;
    I.c_p6r_sampled_hits = 0;
    I.c_p6r_sampled_misses = 0;
    I.c_p6r_fv_a8 = 0;
}

Qwen4Engine::DrafterFacts Qwen4Engine::debug_drafter_facts(uint32_t slot) const {
    const Impl& I = *impl_;
    std::lock_guard<std::mutex> ex(I.exec_mu);
    DrafterFacts f{};
    if (I.df == nullptr) return f;
    const Qwen4DFlash2& d = *I.df;
    f.loaded = true;
    f.fitq_format = d.format() == DFlash2WeightFormat::Fitq;
    f.paired_target_config_sha256 = d.paired_target_config_sha256();
    f.model_fp = d.model_fp();
    f.num_taps = I.df_ntaps;
    f.kv_len = d.kv_len(slot);
    f.valid_pos_lo = d.valid_pos_lo(slot);
    // Ring rows still visible to the next anchor: [max(valid_lo, kv_len - (window - 1)), kv_len), every layer, K and V.
    const uint16_t* ring = d.ring_host(slot);
    if (ring != nullptr) {
        const DFlash2Config& c = d.config();
        const uint32_t w1 = c.sliding_window - 1u;
        const uint32_t lo = std::max(f.valid_pos_lo, f.kv_len > w1 ? f.kv_len - w1 : 0u);
        const size_t kvd = c.kv_dim();
        format::Blake3Hasher h;
        for (uint32_t l = 0; l < c.layers; ++l) {
            for (uint32_t kvi = 0; kvi < 2; ++kvi) {
                const uint16_t* base = ring + (size_t(l) * 2u + kvi) * kDfKvRingCap * kvd;
                for (uint32_t p = lo; p < f.kv_len; ++p) h.update(base + size_t(p % kDfKvRingCap) * kvd, kvd * 2u);
            }
        }
        f.ring_hash = h.finalize();
    }
    return f;
}

void Qwen4Engine::debug_set_batch_screen_range(uint32_t lo, uint32_t hi) {
    Impl& I = *impl_;
    std::lock_guard<std::mutex> ex(I.exec_mu); // the worker reads the kernel opts under exec_mu
    Qwen4KernelOpts o = I.k.opts();
    o.m5_batch_screen_lo = lo;
    o.m5_batch_screen_hi = std::min<uint32_t>(hi, kMaxDecodeBatch);
    I.k.set_opts(o);
}

} // namespace dynamo::qwen4

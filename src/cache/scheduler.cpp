// src/cache/scheduler.cpp — Dynamo adapter over `armature::cache::ContinuousBatchScheduler`
// (request lifecycle, decode-priority chunked prefill, prefix match & SSD restore scheduling, Prometheus / slots
// telemetry). The armature scheduler is GPU-free and keyed by logical `seq_id`; this file supplies the
// `SchedulerKVBackend` over dynamo's `KVCacheManager` and re-attaches `SequenceKVState*` to the step plan.

#include "scheduler.hpp"

#include <mutex>
#include <unordered_map>
#include <utility>

namespace dynamo::cache {

// ----------------------------------------------------------------------------------------------------
// KV backend: seq_id -> SequenceKVState* over KVCacheManager (+ the command stream used for codec blits)
// ----------------------------------------------------------------------------------------------------
class ContinuousBatchScheduler::KVBackend final : public ::armature::cache::SchedulerKVBackend {
public:
    KVBackend(KVCacheManager& kv, MetalCommandStream& stream) : kv_(kv), stream_(stream) {}

    Status acquire_slot(uint32_t seq_id) override {
        SequenceKVState* slot = nullptr;
        Status st = kv_.acquire_slot(seq_id, &slot);
        if (!st.ok()) return st;
        if (slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "acquire_slot: KV manager returned a null slot");
        }
        std::lock_guard<std::mutex> lock(mu_);
        slots_[seq_id] = slot;
        return Status::Ok();
    }

    void release_slot(uint32_t seq_id) override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            slots_.erase(seq_id);
        }
        kv_.release_slot(seq_id);
    }

    Status lookup_and_restore(uint32_t seq_id,
                              const int32_t* token_ids,
                              uint32_t num_tokens,
                              ::armature::cache::SchedulerPrefixMatch* out) override {
        SequenceKVState* slot = find(seq_id);
        if (slot == nullptr || out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: unknown sequence");
        }
        PrefixMatch match{};
        Status st = kv_.lookup_and_restore(*slot, stream_, token_ids, num_tokens, &match);
        if (!st.ok()) return st;
        out->matched_tokens  = match.matched_tokens;
        out->has_draft_state = false;
        out->ssd_load_ms     = match.ssd_load_ms;
        out->ssd_read_bytes  = match.ssd_read_bytes;
        return Status::Ok();
    }

    Status ensure_capacity(uint32_t seq_id, uint32_t target_len) override {
        SequenceKVState* slot = find(seq_id);
        if (slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "ensure_capacity: unknown sequence");
        }
        return kv_.ensure_capacity(*slot, target_len);
    }

    // The engine owns `seq_len` once decoding starts (open-verify / commit_open advance it); the scheduler's
    // mirror may only raise it, or reset it to 0 after a prefix-cache miss.
    void set_seq_len(uint32_t seq_id, uint32_t len) override {
        SequenceKVState* slot = find(seq_id);
        if (slot != nullptr && (len == 0 || len > slot->seq_len)) slot->seq_len = len;
    }

    Status capture_prompt_snapshot(uint32_t seq_id,
                                   const int32_t* token_ids,
                                   uint32_t prompt_len,
                                   bool /*draft_state_valid*/) override {
        SequenceKVState* slot = find(seq_id);
        if (slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "capture_prompt_snapshot: unknown sequence");
        }
        return kv_.capture_prompt_snapshot(*slot, stream_, token_ids, prompt_len);
    }

    uint32_t pages_used() const noexcept override { return kv_.pages_used(); }
    uint32_t pages_total() const noexcept override { return kv_.pages_total(); }
    uint32_t pages_free() const noexcept override {
        const uint32_t total = kv_.pages_total();
        const uint32_t used  = kv_.pages_used();
        return total > used ? total - used : 0u;
    }
    uint64_t ssd_hits_total() const noexcept override { return kv_.ssd_hits_total(); }
    uint64_t ssd_read_bytes_total() const noexcept override { return kv_.ssd_read_bytes_total(); }
    double   ssd_read_seconds_total() const noexcept override { return kv_.ssd_read_seconds_total(); }

    SequenceKVState* find(uint32_t seq_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = slots_.find(seq_id);
        return it == slots_.end() ? nullptr : it->second;
    }

private:
    KVCacheManager&      kv_;
    MetalCommandStream&  stream_;
    mutable std::mutex   mu_;
    std::unordered_map<uint32_t, SequenceKVState*> slots_;
};

namespace {

// Only the fields the armature scheduler reads. `strict_rows_exact` is deliberately NOT forwarded: the dynamo
// scheduler never gated busy-chunking on it (armature would stop capping prefill next to decodes).
::armature::EngineConfig to_armature_config(const EngineConfig& cfg) {
    ::armature::EngineConfig a{};
    a.max_model_len       = cfg.max_model_len;
    a.max_num_seqs        = cfg.max_num_seqs;
    a.prefill_chunk       = cfg.prefill_chunk;
    a.busy_chunk          = cfg.busy_chunk;
    a.kv_page_tokens      = cfg.kv_page_tokens;
    a.enable_prefix_cache = cfg.enable_prefix_cache;
    // armature only tests `spec.mode != Off` (-> `spec_enabled` in the Prometheus snapshot).
    a.spec.mode = (cfg.spec.mode != SpecMode::Off) ? ::armature::SpecMode::Custom : ::armature::SpecMode::Off;
    return a;
}

::armature::cache::SchedulerHooks to_armature_hooks(SchedulerFamilyHooks&& h) {
    const uint32_t min_rows    = h.min_pass_rows;
    const uint32_t granularity = h.resume_granularity;
    // FCFS chunked prefill, snapshot captured at prefill end (the dynamo scheduler's historical profile).
    return ::armature::cache::SchedulerHooks::simple(std::move(h.eos_token_ids), min_rows, granularity);
}

} // namespace

// ----------------------------------------------------------------------------------------------------
// ContinuousBatchScheduler
// ----------------------------------------------------------------------------------------------------
ContinuousBatchScheduler::ContinuousBatchScheduler(const EngineConfig& cfg,
                                                   KVCacheManager& kv_mgr,
                                                   MetalCommandStream& stream,
                                                   SchedulerFamilyHooks hooks)
    : backend_(std::make_unique<KVBackend>(kv_mgr, stream)),
      sched_(std::make_unique<::armature::cache::ContinuousBatchScheduler>(
          to_armature_config(cfg), *backend_, to_armature_hooks(std::move(hooks)))) {}

ContinuousBatchScheduler::~ContinuousBatchScheduler() = default;

Status ContinuousBatchScheduler::enqueue(GenerationRequest req, TokenCallback on_event) {
    return sched_->enqueue(std::move(req), std::move(on_event));
}

Status ContinuousBatchScheduler::schedule_next_step(SchedulerStepPlan* out_plan) {
    if (out_plan == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "schedule_next_step: out_plan is null");
    }
    out_plan->prefill_tasks.clear();
    out_plan->decode_tasks.clear();

    ::armature::cache::SchedulerStepPlan plan{};
    Status st = sched_->schedule_next_step(&plan);
    if (!st.ok()) return st;

    out_plan->prefill_tasks.reserve(plan.prefill_tasks.size());
    for (const auto& p : plan.prefill_tasks) {
        SequenceKVState* slot = backend_->find(p.seq_id);
        if (slot == nullptr) continue; // finished by a re-entrant callback after planning
        PrefillTask t{};
        t.slot_id        = p.slot_id;
        t.seq_id         = p.seq_id;
        t.request_id     = p.request_id;
        t.kv_slot        = slot;
        t.token_ids      = p.token_ids;
        t.prompt_len     = p.prompt_len;
        t.chunk_start    = p.chunk_start;
        t.chunk_tokens   = p.chunk_tokens;
        t.is_final_chunk = p.is_final_chunk;
        out_plan->prefill_tasks.push_back(t);
    }
    out_plan->decode_tasks.reserve(plan.decode_tasks.size());
    for (auto& d : plan.decode_tasks) {
        SequenceKVState* slot = backend_->find(d.seq_id);
        if (slot == nullptr) continue;
        DecodeTask t{};
        t.slot_id    = d.slot_id;
        t.seq_id     = d.seq_id;
        t.request_id = d.request_id;
        t.kv_slot    = slot;
        t.last_token = d.last_token;
        t.pos0       = d.pos0;
        t.sampling   = std::move(d.sampling);
        out_plan->decode_tasks.push_back(std::move(t));
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::complete_prefill_chunk(uint32_t slot_id,
                                                        uint32_t chunk_tokens,
                                                        int32_t first_sampled_token) {
    return sched_->complete_prefill_chunk(slot_id, chunk_tokens, first_sampled_token);
}

Status ContinuousBatchScheduler::commit_decode_tokens(uint32_t slot_id,
                                                      const int32_t* accepted_tokens,
                                                      uint32_t num_tokens,
                                                      uint32_t spec_proposed,
                                                      uint32_t spec_accepted,
                                                      bool from_suffix_automaton) {
    return sched_->commit_decode_tokens(slot_id, accepted_tokens, num_tokens, spec_proposed, spec_accepted,
                                        from_suffix_automaton);
}

void ContinuousBatchScheduler::record_gpu_step_time(double step_seconds) noexcept {
    sched_->record_gpu_step_time(step_seconds);
}

PrometheusSnapshot ContinuousBatchScheduler::metrics_snapshot() const {
    const ::armature::PrometheusSnapshot a = sched_->metrics_snapshot();
    PrometheusSnapshot snap{};
    snap.requests_running         = a.requests_running;
    snap.requests_waiting         = a.requests_waiting;
    snap.prompt_tokens_total      = a.prompt_tokens_total;
    snap.generation_tokens_total  = a.generation_tokens_total;
    snap.prefix_cache_hits_total  = a.prefix_cache_hits_total;
    snap.prefix_cache_queries_tot = a.prefix_cache_queries_tot;
    snap.spec_enabled             = a.spec_enabled;
    snap.spec_draft_tokens_total  = a.spec_draft_tokens_total;
    snap.spec_accepted_total      = a.spec_accepted_total;
    snap.spec_drafts_total        = a.spec_drafts_total;
    snap.suffix_draft_tokens_tot  = a.suffix_draft_tokens_tot;
    snap.suffix_accepted_tot      = a.suffix_accepted_tot;
    snap.ssd_cache_hits_total     = a.ssd_cache_hits_total;
    snap.ssd_cache_read_bytes_tot = a.ssd_cache_read_bytes_tot;
    snap.ssd_cache_read_secs_tot  = a.ssd_cache_read_secs_tot;
    snap.kv_pages_used            = a.kv_pages_used;
    snap.kv_pages_total           = a.kv_pages_total;
    snap.gpu_step_seconds_sum     = a.gpu_step_seconds_sum;
    snap.gpu_step_count           = a.gpu_step_count;
    return snap;
}

std::vector<SlotStatus> ContinuousBatchScheduler::slots_status() const {
    return sched_->slots_status();
}

uint32_t ContinuousBatchScheduler::num_running() const noexcept { return sched_->num_running(); }
uint32_t ContinuousBatchScheduler::num_waiting() const noexcept { return sched_->num_waiting(); }
bool     ContinuousBatchScheduler::has_work() const noexcept { return sched_->has_work(); }

} // namespace dynamo::cache

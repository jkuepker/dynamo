// tests/qwen4/test_qwen4_r4_safety.cpp — Round 4 regression & deterministic-seed randomized property tests:
//   Qwen4 finish() FinishReason::Error deferred-snapshot non-leak & bounded deferred-queue flush policy
//   (ensuring error paths release KV slots immediately and continuous traffic cannot starve acquire()).

#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::qwen4;

int g_failures = 0;

#define Q4_R4_CHECK(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

void test_deferred_policy_regression() {
    for (size_t num_slots : {size_t{1}, size_t{2}, size_t{4}, size_t{8}, size_t{16}}) {
        // FinishReason::Error MUST discard cap_pending and release immediately (NEVER queue into deferred!).
        {
            const DeferredSnapDecision d = qwen4_finish_deferred_policy(/*cap_pending=*/true, FinishReason::Error,
                                                                        num_slots);
            Q4_R4_CHECK(!d.queue_deferred, "Error + cap_pending must NOT queue deferred snapshot");
            Q4_R4_CHECK(d.discard_staged, "Error + cap_pending must discard staged state");
        }
        {
            const DeferredSnapDecision d = qwen4_finish_deferred_policy(/*cap_pending=*/false, FinishReason::Error,
                                                                        num_slots);
            Q4_R4_CHECK(!d.queue_deferred && d.discard_staged, "Error without cap_pending releases immediately");
        }

        // Normal completions with cap_pending == true queue deferred up to max_deferred_queued >= 1.
        for (FinishReason fr : {FinishReason::Stop, FinishReason::Length, FinishReason::Cancelled}) {
            const DeferredSnapDecision d = qwen4_finish_deferred_policy(/*cap_pending=*/true, fr, num_slots);
            Q4_R4_CHECK(d.queue_deferred && !d.discard_staged, "non-Error + cap_pending queues deferred");
            Q4_R4_CHECK(d.max_deferred_queued >= 1u && d.max_deferred_queued <= std::max<size_t>(1u, num_slots / 2u),
                        "deferred bound is positive and <= max(1, num_slots/2)");

            const DeferredSnapDecision d_no = qwen4_finish_deferred_policy(/*cap_pending=*/false, fr, num_slots);
            Q4_R4_CHECK(!d_no.queue_deferred, "cap_pending=false releases immediately");
        }
    }
    std::printf("[PASS] test_deferred_policy_regression\n");
}

// Mirrors Qwen4Engine::Impl's slot-lifecycle + deferred-snapshot state machine (`finish`, `acquire`,
// `flush_one_deferred`, `flush_deferred`) to prove zero slot leaks & zero starvation under continuous traffic.
struct SlotLifecycleModel {
    size_t total_slots = 0;
    size_t free_slots  = 0;

    struct LiveReq {
        uint64_t seq_id      = 0;
        bool     cap_pending = false;
        bool     staged      = false;
    };
    std::vector<LiveReq> live;
    std::deque<uint64_t> deferred;
    uint64_t next_seq       = 1;
    uint64_t error_releases = 0;
    uint64_t deferred_queued = 0;
    uint64_t deferred_flushed = 0;

    explicit SlotLifecycleModel(size_t slots) : total_slots(slots), free_slots(slots) {}

    void flush_one_deferred() {
        if (deferred.empty()) return;
        deferred.pop_front();
        ++free_slots;
        ++deferred_flushed;
    }

    void flush_deferred() {
        while (!deferred.empty()) flush_one_deferred();
    }

    bool acquire(bool cap_pending) {
        flush_deferred();
        if (free_slots == 0 && !deferred.empty()) {
            flush_deferred();
        }
        if (free_slots == 0) return false;
        --free_slots;
        live.push_back(LiveReq{next_seq++, cap_pending, cap_pending});
        return true;
    }

    void finish_idx(size_t idx, FinishReason fr) {
        LiveReq a = live[idx];
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(idx));
        const DeferredSnapDecision dec = qwen4_finish_deferred_policy(a.cap_pending, fr, total_slots);
        if (dec.queue_deferred) {
            deferred.push_back(a.seq_id);
            ++deferred_queued;
            while (deferred.size() > dec.max_deferred_queued) {
                flush_one_deferred();
            }
        } else {
            if (dec.discard_staged) a.staged = false;
            ++free_slots;
            if (fr == FinishReason::Error) ++error_releases;
        }
    }

    bool invariants_ok() const noexcept {
        const size_t max_def = std::max<size_t>(1u, total_slots / 2u);
        return (live.size() + deferred.size() + free_slots == total_slots) && (deferred.size() <= max_def);
    }
};

void test_deferred_slot_conservation_property() {
    std::mt19937_64 rng(0x94EE4404ull);
    for (size_t num_slots : {size_t{1}, size_t{2}, size_t{4}, size_t{8}, size_t{16}}) {
        SlotLifecycleModel m(num_slots);
        uint32_t busy_events = 0;

        for (uint32_t step = 0; step < 2500u; ++step) {
            const uint32_t op = static_cast<uint32_t>(rng() % 100u);
            if (op < 45u) {
                // Incoming request: acquire() MUST succeed whenever live.size() < num_slots (never starved by deferred!).
                const bool had_room = (m.live.size() < num_slots);
                const bool cap_pend = (rng() % 3u) != 0u;
                const bool ok       = m.acquire(cap_pend);
                Q4_R4_CHECK(ok == had_room, "acquire() never reports Busy while deferred holds slots");
                if (!ok) ++busy_events;
            } else if (op < 90u && !m.live.empty()) {
                // Finish a live request with Stop, Length, Cancelled, or Error.
                const size_t idx = static_cast<size_t>(rng() % m.live.size());
                const uint32_t r = static_cast<uint32_t>(rng() % 4u);
                const FinishReason fr = (r == 0u) ? FinishReason::Error
                                      : (r == 1u) ? FinishReason::Stop
                                      : (r == 2u) ? FinishReason::Length
                                                  : FinishReason::Cancelled;
                const size_t def_before  = m.deferred.size();
                const size_t free_before = m.free_slots;
                m.finish_idx(idx, fr);
                if (fr == FinishReason::Error) {
                    Q4_R4_CHECK(m.deferred.size() == def_before, "FinishReason::Error never queues deferred snapshot");
                    Q4_R4_CHECK(m.free_slots == free_before + 1u, "FinishReason::Error immediately releases slot");
                }
            } else {
                // Idle tick when active is empty.
                if (m.live.empty()) m.flush_deferred();
            }
            Q4_R4_CHECK(m.invariants_ok(), "slot conservation & deferred bound hold on every step");
        }

        // Drain remaining live requests & flush.
        while (!m.live.empty()) m.finish_idx(0, FinishReason::Cancelled);
        m.flush_deferred();
        Q4_R4_CHECK(m.free_slots == num_slots && m.deferred.empty() && m.invariants_ok(),
                    "all slots returned after drain (zero leak)");
        Q4_R4_CHECK(m.error_releases > 50u && m.deferred_queued > 50u && m.deferred_flushed == m.deferred_queued,
                    "all paths exercised and all deferred flushed");
        (void)busy_events;
    }
    std::printf("[PASS] test_deferred_slot_conservation_property (5 slot sizes x 2500 steps)\n");
}

} // namespace

// C2R2 busy-chunk policy over live_pre_count 0..4 and the straggler's remaining rows.
void test_busy_chunk_cap() {
    for (uint32_t live = 0; live <= 4; ++live) {
        for (uint32_t left : {0u, 1u, 64u, 2047u, 2048u, 4096u}) {
            const uint32_t wide = (live >= 2u || (live == 1u && left >= 2048u)) ? 2048u : 1024u;
            Q4_R4_CHECK(q4_busy_chunk_cap(2048u, live, left, true) == wide, "busy2k cap");
            Q4_R4_CHECK(q4_busy_chunk_cap(4096u, live, left, true) == wide, "never above 2048");
            Q4_R4_CHECK(q4_busy_chunk_cap(64u, live, left, true) == 64u, "configured busy_chunk honored");
            Q4_R4_CHECK(q4_busy_chunk_cap(2048u, live, left, false) == (live >= 2u ? 2048u : 1024u), "rollback cap");
        }
    }
}

int main() {
    std::printf("=== Qwen4 Round 4 Safety & Property Suite ===\n");
    test_busy_chunk_cap();
    test_deferred_policy_regression();
    test_deferred_slot_conservation_property();
    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== QWEN4 ROUND 4 SAFETY SUITE PASSED ===\n");
    return 0;
}

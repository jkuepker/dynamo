// A skipped or failed MTP job re-queues its catch-up rows plus its own rows: the MTP KV never gets a hole.

#include "../../src/models/nemochonk/nc_graph.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using dynamo::nemochonk::nc_append_mtp_catchup;

#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

int main() {
    std::mt19937 rng(0x5EED0202u);
    constexpr size_t kRow = 16;
    for (int round = 0; round < 500; ++round) {
        const uint32_t cap = 8u + rng() % 64u;
        uint32_t q_pos0 = 0;
        std::vector<int32_t> q_toks;
        std::vector<uint8_t> q_h;
        uint32_t pos = rng() % 100u;
        const uint32_t start = pos;
        // Every step either fails (rows stay queued) or runs (the queue drains).
        uint32_t drained_to = start;
        for (int step = 0; step < 40; ++step) {
            const uint32_t n = 1u + rng() % 6u;
            std::vector<int32_t> toks(n);
            std::vector<uint8_t> h(n * kRow);
            for (uint32_t i = 0; i < n; ++i) {
                toks[i] = static_cast<int32_t>(pos + i);
                for (size_t b = 0; b < kRow; ++b) h[i * kRow + b] = static_cast<uint8_t>(pos + i + b);
            }
            nc_append_mtp_catchup(q_pos0, q_toks, q_h, pos, toks, h, kRow, cap);
            pos += n;
            CHECK(q_toks.size() <= cap && q_h.size() == q_toks.size() * kRow);
            CHECK(q_pos0 + q_toks.size() == pos);
            CHECK(q_pos0 == drained_to || q_toks.size() == cap);  // no gap unless the cap trimmed it
            for (size_t i = 0; i < q_toks.size(); ++i) {
                CHECK(q_toks[i] == static_cast<int32_t>(q_pos0 + i));
                CHECK(q_h[i * kRow] == static_cast<uint8_t>(q_pos0 + i));
            }
            if (rng() % 3u == 0u) {
                q_toks.clear();
                q_h.clear();
                drained_to = pos;
            }
        }
    }
    std::printf("[PASS] test_nc_r2_catchup\n");
    return 0;
}

// GPU `dynamo_samp_filter_logits` keeps exactly the candidates of armature's CPU `build_target_dist`.

#include "dynamo/engine.hpp"
#include "dynamo/metal_ctx.hpp"

#include <armature/spec_sampling.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace dynamo;

#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

namespace {

struct FilterParams {
    uint32_t num_rows, vocab_size;
    float    inv_temp, min_p, top_p;
    int32_t  top_k;
    uint32_t pad0, pad1;
};

}  // namespace

int main() {
    const char* lib_dir = std::getenv("DYNAMO_METALLIB_DIR");
    std::unique_ptr<MetalDevice> dev;
    if (lib_dir == nullptr || !MetalDevice::create(&dev).ok()) return 77;
    CHECK(dev->load_metallib(std::string(lib_dir) + "/inkling2.metallib").ok());
    MetalPipeline pl;
    CHECK(dev->get_pipeline("dynamo_samp_filter_logits", &pl).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 16, &stream).ok());

    constexpr uint32_t V = 1024;
    MetalBuffer work, row_max, row_sum;
    CHECK(dev->alloc_shared(V * sizeof(float), 16, &work).ok());
    CHECK(dev->alloc_shared(sizeof(float), 16, &row_max).ok());
    CHECK(dev->alloc_shared(sizeof(float), 16, &row_sum).ok());
    float* w = static_cast<float*>(work.host_ptr);

    const float temps[] = {1e-5f, 1e-3f, 0.1f, 0.7f, 1.0f, 2.0f};
    const float min_ps[] = {0.0f, 0.02f, 0.5f, 1.0f, 1.5f, 100.0f};
    const float top_ps[] = {1.0f, 0.95f, 0.8f, 0.5f, 0.1f};
    const int32_t top_ks[] = {0, 1, 7, 40, 500};

    std::mt19937 rng(0x5EED0203u);
    std::uniform_real_distribution<float> logit(-8.0f, 8.0f);
    int failures = 0;
    for (int round = 0; round < 600; ++round) {
        const float t = temps[rng() % std::size(temps)];
        SamplingParams sp;
        sp.temperature = t;
        sp.min_p = min_ps[rng() % std::size(min_ps)];
        sp.top_p = top_ps[rng() % std::size(top_ps)];
        sp.top_k = top_ks[rng() % std::size(top_ks)];
        // Every third row is coarsely quantized, so the cut lands inside a run of ties.
        const bool ties = round % 3 == 0;
        std::vector<float> logits(V);
        for (auto& v : logits) v = ties ? std::floor(logit(rng)) : logit(rng);

        const float inv = 1.0f / t;
        std::copy(logits.begin(), logits.end(), w);
        const float mx = *std::max_element(logits.begin(), logits.end());
        *static_cast<float*>(row_max.host_ptr) = mx * inv;
        *static_cast<float*>(row_sum.host_ptr) = 1.0f;

        const FilterParams p{1u, V, inv, sp.min_p, sp.top_p, sp.top_k, 0u, 0u};
        const BufferView bufs[3] = {work.view(), row_max.view(), row_sum.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl, 1, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p), 32);
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto cpu = armature::cache::build_target_dist(std::span<const float>(logits), sp);
        std::vector<int32_t> want, got;
        for (const auto& e : cpu.entries) want.push_back(e.id);
        for (uint32_t i = 0; i < V; ++i) {
            if (std::isfinite(w[i])) got.push_back(static_cast<int32_t>(i));
        }
        // Weights that underflow to zero on the CPU carry no probability: compare the support above that.
        std::erase_if(got, [&](int32_t id) {
            return std::exp((double(logits[size_t(id)]) - double(mx)) / double(t)) < 1e-30;
        });
        std::erase_if(want, [&](int32_t id) {
            return std::exp((double(logits[size_t(id)]) - double(mx)) / double(t)) < 1e-30;
        });
        if (got != want) {
            ++failures;
            std::fprintf(stderr, "[FAIL] round %d T=%g min_p=%g top_p=%g top_k=%d ties=%d gpu=%zu cpu=%zu\n", round,
                         double(t), double(sp.min_p), double(sp.top_p), sp.top_k, ties ? 1 : 0, got.size(),
                         want.size());
        }
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d/600 filter parity rounds differ\n", failures);
        return 1;
    }
    std::printf("[PASS] test_sampler_filter (600 rounds)\n");
    return 0;
}

// tests/muse_glimmer/test_mg_round1.cpp — MgSampler stays a valid distribution for any min_p.

#include "models/muse_glimmer/mg_tree_spec.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace dynamo;
using namespace dynamo::muse_glimmer;

int main() {
    std::mt19937 rng(0x5EED0004u);
    std::uniform_real_distribution<float> logit(-8.0f, 8.0f), min_p(0.0f, 5.0f);
    int failures = 0;
    for (int i = 0; i < 2000; ++i) {
        std::vector<float> l(2 + rng() % 64);
        for (auto& v : l) v = logit(rng);
        SamplingParams sp;
        sp.temperature = 0.7f;
        sp.min_p       = (i == 0) ? 1.5f : min_p(rng);
        MgSampler s;
        s.build(l.data(), static_cast<uint32_t>(l.size()), sp);
        double z = 0.0;
        for (uint32_t k = 0; k < s.n; ++k) z += s.prob[k];
        if (s.n == 0 || !(std::fabs(z - 1.0) < 1e-9)) ++failures;
    }
    std::printf("test_mg_round1: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}

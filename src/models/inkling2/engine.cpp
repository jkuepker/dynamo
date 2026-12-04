// src/model/engine.cpp — Top-level `Engine::create(const EngineConfig&, ...)` factory.
// Isolated in its own translation unit inside `libdynamo_model.a` so standalone module unit tests
// link cleanly without `dynamo_metal`/`dynamo_cache`, while `dynamo-serve` & `dynamo-bench`
// auto-link the complete Metal 4 + KV/SSD + KernelRegistry stack on Phase 2 merge!

#include "dynamo/engine.hpp"
#include "inkling_graph.hpp"

namespace dynamo {

Status Engine::create(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "Engine::create: null out pointer");
    }

    InklingEngine::OwnedDeps deps{};
    Status st = MetalDevice::create(&deps.device);
    if (!st.ok()) return st;

    if (!cfg.metallib_path.empty()) {
        st = deps.device->load_metallib(cfg.metallib_path);
        if (!st.ok()) return st;
    }

    st = MetalCommandStream::create(*deps.device, kMaxArgTableSlots, &deps.stream);
    if (!st.ok()) return st;

    // Static unified-memory scratch arena: 2 GiB (or 3 GiB when DYNAMO_MAX_CHUNK_ROWS > 2080) for packed prefill, else 1.5 GiB.
    const uint32_t env_chunk_rows = []() -> uint32_t {
        if (const char* s = std::getenv("DYNAMO_MAX_CHUNK_ROWS")) {
            return static_cast<uint32_t>(std::strtoul(s, nullptr, 10));
        }
        return 0u;
    }();
    const uint32_t eff_chunk = std::max(env_chunk_rows, cfg.prefill_chunk);
    const uint64_t arena_bytes = (eff_chunk > 2080u)
        ? (3584ULL * 1024ULL * 1024ULL)
        : ((eff_chunk >= 2048u) ? (2048ULL * 1024ULL * 1024ULL) : (1536ULL * 1024ULL * 1024ULL));
    st = MemoryArena::create(*deps.device, arena_bytes, &deps.arena);
    if (!st.ok()) return st;

    WeightLoadOptions wopts{};
    wopts.wire_weights_on_start = cfg.wire_weights_on_start;
    st = DynamoWeights::load(cfg.model_path, deps.device.get(), wopts, &deps.weights);
    if (!st.ok()) return st;

    const Hash256 build_fp = compute_build_fingerprint(deps.weights->config(), cfg);
    st = KVCacheManager::create(*deps.device, cfg, build_fp, &deps.kv_mgr);
    if (!st.ok()) return st;

    auto reg = std::make_unique<CompositeKernelRegistry>();
    st = reg->init(*deps.device);
    if (!st.ok()) return st;
    deps.kernels = std::move(reg);

    auto eng = std::make_unique<InklingEngine>(cfg, std::move(deps));
    st = eng->init();
    if (!st.ok()) return st;

    *out = std::move(eng);
    return Status::Ok();
}

} // namespace dynamo

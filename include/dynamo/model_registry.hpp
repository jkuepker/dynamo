#pragma once

// include/dynamo/model_registry.hpp — Frozen v2 model-family registry & backend contract (roadmap §4.2).
//
// Implemented in `src/models/registry.cpp` (`dynamo_models`) with an EXPLICIT `switch` over ModelFamily
// (no static self-registration: static-archive dead-stripping drops it; `-Wswitch` + the 0-warning gate
// force exhaustive coverage). Each family exposes one immutable singleton, e.g. `inkling2::backend()`.
//
// Virtual dispatch here is allowed ONLY at coarse boundaries (AGENTS.md §2.1): every ModelBackend method is
// called at startup or request admission, never per layer / per kernel.

#include "armature/cache.hpp"
#include "armature/tokenizer.hpp"
#include "dynamo/format.hpp"  // BundleInfo, ModelFamily, TokenizerKind
#include "dynamo/types.hpp"   // Status, EngineConfig, SpecMode, KVDtype

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo {

// Per-family defaults applied by `dynamo-serve` to every field the user did NOT set explicitly (§8.1).
struct ModelDefaults {
    std::string              served_model_name;        // "inkling-2-mini" | "qwen4-35b-a3b"
    std::string              metallib_name;            // "inkling2.metallib" | "qwen4.metallib"
    std::vector<std::string> tokenizer_dir_candidates; // relative to bundle dir, then HF hub repo ids
    SpecMode                 default_spec        = SpecMode::Off;
    uint32_t                 supported_spec_mask = 0;  // bit i => SpecMode(i) accepted
    KVDtype                  default_kv_dtype    = KVDtype::BF16;
    uint32_t                 supported_kv_mask   = 0;  // bit i => KVDtype(i) accepted
    uint32_t                 default_max_model_len = 65536;
    uint32_t                 max_model_len_cap     = 1048576;
    uint32_t                 default_prefill_chunk = 4096;
    uint32_t                 default_busy_chunk    = 2048;
    uint64_t                 per_slot_wired_state_bytes = 0; // Family wired state per slot (0 => none)
};

// Shared CPU types are provided by `armature` (re-declaring an identical alias is legal and keeps this header
// self-contained; `dynamo/tokenizer.hpp` / `dynamo/kv_cache.hpp` declare the same aliases).
using Tokenizer             = armature::Tokenizer;
using ChatTemplateRenderer  = armature::ChatTemplateRenderer;
using ReasoningStreamParser = armature::StreamDeltaParser;
using KVPoolGeometry        = armature::KVPoolGeometry;
using KVGeometrySpec        = armature::KVGeometrySpec;
class Engine;

// One immutable singleton per family. Every method is called at startup or admission, never per layer.
class ModelBackend {
public:
    virtual ~ModelBackend() = default;
    virtual ModelFamily      family() const noexcept = 0;
    virtual std::string_view family_name() const noexcept = 0;                 // "inkling2" | "qwen4"
    virtual Status defaults(const BundleInfo& info, ModelDefaults* out) const = 0;
    virtual Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg,
                                    KVGeometrySpec* out) const = 0;
    virtual Status create_engine(const EngineConfig& cfg, const BundleInfo& info,
                                 std::unique_ptr<Engine>* out) const = 0;
    virtual Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                                    std::unique_ptr<Tokenizer>* out) const = 0;
    virtual Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                        std::unique_ptr<ChatTemplateRenderer>* out) const = 0;
    virtual std::unique_ptr<ReasoningStreamParser>
                   create_reasoning_parser(const Tokenizer& tok, bool starts_in_reasoning) const = 0;
};

using ModelFactory = const ModelBackend& (*)() noexcept;   // e.g. &inkling2::backend

class ModelRegistry {
public:
    // pread() of the 4096 B header + JSON meta; no mmap, no Metal. Directory => config.json model_type.
    static Status peek_bundle(const std::string& path, BundleInfo* out);
    static const ModelBackend* find(ModelFamily family) noexcept;        // nullptr if unknown
    // peek + find; `forced` != Unknown must match the bundle (else InvalidArgument).
    static Status resolve(const std::string& path, ModelFamily forced,
                          const ModelBackend** out_backend, BundleInfo* out_info);
};

} // namespace dynamo

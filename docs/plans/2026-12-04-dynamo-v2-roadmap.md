# Dynamo v2: Multi-Model Architecture Blueprint & Roadmap

- **Date:** 2026-12-04
- **Status:** Phase 0 is a proposal and is **awaiting user approval**. No implementation code exists yet.
- **Scope:** One native Metal 4 runtime (`/opt/code/dynamo`) serving two families:
  - **`Inkling2`**: migrated from `inkling-2-mini-dynamo` `v0.18.0`, `664c957`.
  - **`Qwen4`**: `Qwen4-35B-A3B-FP8`.
- **Source of truth for engineering rules:** `AGENTS.md`.
- **Tag legend:** `confirm@M2.0` marks a Qwen4 value that is *not* fixed by the brief. It must be read from the checkpoint's `config.json`, the tokenizer files and the reference modeling code before any Qwen4 kernel is written. All other numbers are either fixed requirements or show their arithmetic.

---

## 0. Decisions at a Glance

| # | Decision | Why |
|---|----------|-----|
| D1 | Per-family `.metallib`: `inkling2.metallib` and `qwen4.metallib`. Each one is `shaders/common` AIR + family AIR. AIR outputs are namespaced per family. | Kernel-name and AIR-stem collisions become impossible. Each engine loads only its own library. |
| D2 | `ModelRegistry` uses an **explicit `switch`** over `ModelFamily` in `src/models/registry.cpp`. No static self-registration. | Self-registering objects in static archives get dead-stripped. `-Wswitch` plus the 0-warning rule forces registry coverage. |
| D3 | Virtual calls happen only at startup, request admission and step boundaries. Engines are `final`. Layer/visit/kernel loops are monomorphic. | Zero measurable hot-path overhead. Budget: < 0.01% of a step (§4.4). |
| D4 | `.dynamo` v2 keeps magic `DYNAMO01` and uses `format_version` as the discriminator. The 4096 B header and 256 B tensor descriptor stay byte-identical. v2 fields occupy only v1 reserved or padding bytes, proven by `offsetof` asserts. | 100% of existing Inkling bundles load unchanged, with no repacking. |
| D5 | Qwen4's PLE table lives in an **unwired slab**. It is wrapped via `wrap_mmap_readonly` but never added to `MTLResidencySet`. In M2 the CPU gathers rows into a wired staging ring. | Wired residency stays around 36 GB instead of around 56 GB. The GPU never faults on pageable memory. |
| D6 | `KVPoolGeometry` is parameterized by `KVGeometrySpec` from the backend. Recurrent state is an **opaque, sectioned `RecurrentStateSnapshot`** produced by a per-family `RecurrentStateCodec`. | `src/cache/` becomes family-agnostic, and SSD `.idt` tails carry either family. |
| D7 | Qwen4 prefix resume happens **only on the absolute 64-token DeltaNet chunk grid**. | Cold prefill and resumed prefill are bitwise identical (§6.6). |
| D8 | Qwen4 spec rollback uses **commit-by-replay**: double-buffered DeltaNet state plus a per-row replay tape. | Rollback works without 60 MiB × R checkpoints, and `T=0` `off == mtp` holds bit-for-bit (§6.7). |
| D9 | The build fingerprint salts `model_family`, `format_version` and the snapshot `layout_version`. Pre-v2 Inkling SSD caches are orphaned once and stay valid as files. | Cross-family or cross-layout cache collisions become impossible. |
| D10 | M1 is a **pure move**: no numeric change to any Inkling kernel or graph. It is gated by a cross-binary `golden-dump` 0-bit diff. | Archiving `inkling-2-mini-dynamo` must be risk-free. |

---

## 1. Goals & Non-Goals

**Goals**
1. A single repo, build, server binary and bench binary for all families. `dynamo-serve --model X.dynamo` auto-detects everything.
2. Inkling `v0.18.0` behaviour and performance are preserved **exactly**. The old repo can then be archived.
3. Qwen4-35B-A3B-FP8 reaches bit-verified correctness first (M2), then speed (M3: NAX, MTP, 1M context).
4. Adding a third family later touches only `src/models/<family>/`, `shaders/<family>/`, `tools/packers/<family>/`, `tests/<family>/` and one `case` in `registry.cpp`.

**Non-Goals (this roadmap)**
- Sharing kernels between Inkling and Qwen4 *before* a bit-exact proof on the Inkling side.
- Python or any interpreted component in the serving process.
- HF-snapshot-directory loading for Qwen4. Qwen4 always requires a packed v2 bundle. Inkling keeps its existing paths.

---

## 2. Target Directory Layout

```
dynamo/
├── AGENTS.md  STATE.md  CMakeLists.txt  .gitignore
├── cmake/
│   ├── Metal4.cmake                # xcrun --sdk macosx resolution + dynamo_add_metallib(FAMILY ...)
│   └── DynamoModules.cmake         # dynamo_add_module(), dynamo_add_family_tests()
├── include/dynamo/                 # PUBLIC, family-agnostic contracts only
│   ├── types.hpp                   # DType, KVDtype, SpecMode, Status, SamplingParams, EngineConfig, ...
│   ├── format.hpp                  # .dynamo v1/v2 structs, ModelFamily, TokenizerKind, QuantKind, BundleInfo
│   ├── metal_ctx.hpp               # MetalDevice, MetalCommandStream, MemoryArena, BufferView (unchanged)
│   ├── kernels.hpp                 # QuantWeightView + common (dyn_*) dispatch structs
│   ├── kv_cache.hpp                # KVGeometrySpec, KVPoolGeometry, SequenceKVState, RecurrentStateSnapshot/Codec, SSD headers v2
│   ├── tokenizer.hpp               # Tokenizer, ChatTemplateRenderer, ReasoningStreamParser, JsonSchemaGrammar
│   ├── engine.hpp                  # Engine, GenerationRequest, Prometheus/Slot/ServerInfo, SuffixAutomaton
│   └── model_registry.hpp          # ModelBackend, ModelFactory, ModelDefaults, ModelRegistry
├── src/
│   ├── metal/                      # device.mm, command_stream.mm, memory_arena.mm, residency.mm, metal_internal.hpp
│   ├── format/                     # bundle_header.cpp (decode/validate v1+v2), bundle_mmap.{hpp,mm}, hash.{hpp,cpp}, json_meta.cpp
│   ├── kernels/                    # kernel_library.mm (per-family metallib + pipeline cache), sampler_dispatch.mm (M2), common dense/norm dispatch (M2)
│   ├── cache/                      # kv_pool.cpp, radix_tree.cpp, ssd_store.cpp, snapshot_store.cpp, scheduler.{hpp,cpp}, suffix_automaton.cpp, blake3.hpp, cache_internal.hpp
│   ├── tokenizer/                  # bpe_core.{hpp,cpp}, tiktoken_loader.cpp, hf_tokenizer_json.cpp, pretok_o200k.cpp, pretok_qwen.cpp,
│   │                               # unicode_tables.hpp, json_grammar.cpp, tokenizer_internal.hpp,
│   │   ├── templates/              # inkling2_template.cpp, qwen4_template.cpp
│   │   └── parsers/                # inkling2_parser.cpp, qwen4_parser.cpp
│   ├── server/                     # http_server.cpp, openai_api.cpp, metrics.cpp, server_internal.hpp
│   ├── models/
│   │   ├── registry.cpp            # ModelRegistry (explicit switch) + Engine::create compatibility shim
│   │   ├── inkling2/               # inkling2_backend.cpp, inkling2_constants.hpp, inkling2_config.{hpp,cpp},
│   │   │   │                       # inkling2_weights.{hpp,cpp}, inkling_graph.{hpp,cpp}, dspark_drafter.*, dflash_drafter.*,
│   │   │   │                       # sampler.{hpp,mm}, inkling2_state_codec.cpp, inkling2_tensor_names.hpp
│   │   │   └── kernels/            # moe_dispatch.{hpp,mm}, attn_dispatch.{hpp,mm}, inkling2_kernels.hpp
│   │   └── qwen4/                  # qwen4_backend.cpp, qwen4_config.{hpp,cpp}, qwen4_weights.{hpp,cpp}, qwen4_graph.{hpp,cpp},
│   │       │                       # qwen4_state_codec.cpp, qwen4_ple.{hpp,cpp}, qwen4_mtp.{hpp,cpp} (M3)
│   │       └── kernels/            # fp8_dispatch.{hpp,mm}, gdn_dispatch.{hpp,mm}, attn_dispatch.{hpp,mm}, moe_dispatch.{hpp,mm}
│   ├── main_serve.cpp              # dynamo-serve
│   └── main_bench.cpp              # dynamo-bench (info | speed | golden-dump | ssd-bench | g0)
├── shaders/
│   ├── common/                     # dyn_types.h, dyn_nax.h (operand/range-guard helpers), dyn_*.metal shared kernels
│   ├── inkling2/                   # ink_common.h (was shaders/common.metal) + all 14 v0.18.0 kernel files, byte-identical
│   └── qwen4/                      # qw4_fp8b128_gemv.metal, qw4_moe_route.metal, qw4_gdn_recurrent.metal, qw4_gdn_conv.metal,
│                                   # qw4_gdn_chunk_scan.metal, qw4_attn_decode.metal, qw4_attn_ref.metal, qw4_ple.metal,
│                                   # (M3) qw4_*_prefill_nax.metal, qw4_mtp_*.metal
├── tools/                          # OFFLINE ONLY (Python 3.11+)
│   ├── common/                     # dynamo_format.py (v1+v2 writer/reader), dtypes.py, blake3/xxh64 helpers
│   ├── packers/
│   │   ├── inkling2/               # pack_weights.py, p12_codec.py, quant_attn.py, nvfp4_repack.py, head_screen.py,
│   │   │                           # calibrate_turbo.py, dspark_pack.py, pack_dflash.py
│   │   └── qwen4/                  # pack_qwen4.py, ple_pack.py, (M3) requant_nvfp4.py / requant_exl3.py
│   ├── eval/                       # verify_golden.py, bench_ab.py, qwen4_reference.py (layer-streaming FP32 golden), kl21.py
│   └── tests/                      # pytest: test_dynamo_format.py, test_pack_*.py, test_verify_golden.py, ...
├── tests/
│   ├── test_metal_runtime.mm  test_format.cpp  test_kernels_common.mm  test_cache.cpp
│   ├── test_tokenizer.cpp  test_server_contract.cpp  test_registry.cpp
│   ├── inkling2/                   # test_kernels_moe.mm, test_kernels_attn.mm, test_model_forward.cpp (--gpu, --test-1m)
│   └── qwen4/                      # test_qwen4_kernels.mm, test_qwen4_state.cpp, test_qwen4_forward.cpp (--gpu)
├── scripts/                        # localeval sweep wrappers, macmon logging, golden-dump diffing, archival helpers
└── docs/plans/                     # this roadmap
```

**Layering rule (enforced by include paths and CMake link graph):**
`metal` ← `format`, `kernels_common`, `cache` ← `model_<family>` ← `models` (registry) ← executables.
`tokenizer` depends only on `include/` and simdjson. `server` depends on `tokenizer` and the public `engine.hpp` and `model_registry.hpp` headers. It does **not** link model libraries; `dynamo-serve` does.
Nothing outside `src/models/<family>/` may include `src/models/<family>/*`.

---

## 3. CMake Architecture

### 3.1 Toolchain (unchanged rules, carried from v0.18.0)
- `CMakeLists.txt` resolves `xcrun --sdk macosx --show-sdk-path` **before** `project()` and forces `CMAKE_OSX_SYSROOT` and `CMAKE_OSX_ARCHITECTURES=arm64`.
- `project(dynamo VERSION 2.0.0 LANGUAGES C CXX OBJCXX)`. C++20 and ObjC++20 are required, with extensions off.
- `cmake/Metal4.cmake` resolves `metal` and `metallib` via `xcrun --sdk macosx -f ...`. It fails hard if they are missing.
- `dynamo_compile_opts` uses:
  - `-Wall -Wextra -Wno-unused-parameter -fno-omit-frame-pointer`
  - `-fobjc-arc` for ObjC++
  - `-O3 -mcpu=native` for Release
- **0 warnings** is a merge gate. The coordinator may add `-Werror` in CI mode via `-DDYNAMO_WERROR=ON`.
- Optional Homebrew deps (`simdjson`, `llhttp`, `fmt`) are found with `_dynamo_find_brew_lib` exactly as in v0.18.0.

### 3.2 Library & Binary Targets

| Target | Kind | Sources | Links (PUBLIC unless noted) |
|--------|------|---------|-----------------------------|
| `dynamo_compile_opts` | INTERFACE | n/a | n/a |
| `dynamo_headers` | INTERFACE | `include/` | `dynamo_compile_opts` |
| `dynamo_metal_frameworks` | INTERFACE | n/a | `-framework Metal`, `-framework Foundation` |
| `dynamo_metal` | STATIC | `src/metal/*.{cpp,mm}` | `dynamo_headers`, `dynamo_metal_frameworks` |
| `dynamo_format` | STATIC | `src/format/*` | `dynamo_metal`, `dynamo::SIMDJSON` (PRIVATE) |
| `dynamo_kernels_common` | STATIC | `src/kernels/*` | `dynamo_metal` |
| `dynamo_cache` | STATIC | `src/cache/*` | `dynamo_metal` |
| `dynamo_tokenizer` | STATIC | `src/tokenizer/**` | `dynamo_headers`, `dynamo::SIMDJSON` (PRIVATE) |
| `dynamo_model_inkling2` | STATIC | `src/models/inkling2/**` | `dynamo_format`, `dynamo_kernels_common`, `dynamo_cache`, `dynamo_tokenizer` |
| `dynamo_model_qwen4` | STATIC | `src/models/qwen4/**` | same as above |
| `dynamo_models` | STATIC | `src/models/registry.cpp` | `dynamo_model_inkling2`, `dynamo_model_qwen4` |
| `dynamo_server` | STATIC | `src/server/*` | `dynamo_tokenizer`, `dynamo_headers`, `dynamo::LLHTTP`, `dynamo::FMT`, `dynamo::SIMDJSON` |
| `dynamo_metallib_inkling2` | custom | `shaders/common/*.metal` + `shaders/inkling2/*.metal` | output `${DYNAMO_METALLIB_DIR}/inkling2.metallib` |
| `dynamo_metallib_qwen4` | custom | `shaders/common/*.metal` + `shaders/qwen4/*.metal` | output `${DYNAMO_METALLIB_DIR}/qwen4.metallib` |
| `dynamo-serve` | EXE | `src/main_serve.cpp` | `dynamo_server`, `dynamo_models`; depends on both metallibs |
| `dynamo-bench` | EXE | `src/main_bench.cpp` | `dynamo_models`, `dynamo_tokenizer`; depends on both metallibs |
| `ctest` suite | tests | `tests/test_*.{cpp,mm}`, `tests/<family>/test_*.{cpp,mm}` | see §3.4 |

- `DYNAMO_METALLIB_DIR` is `${CMAKE_BINARY_DIR}/metallib`. `dynamo_kernels_common` receives it as `DYNAMO_DEFAULT_METALLIB_DIR`.
- `ModelDefaults::metallib_name` picks the file. `--metallib <path>` still overrides it.
- Source discovery keeps v0.18.0's "lanes never edit CMake" property. `dynamo_add_module(<target> <dir> [RECURSE] DEPS ...)` uses `file(GLOB[_RECURSE] CONFIGURE_DEPENDS *.cpp *.mm *.c)`.
- An empty module directory yields no target. Executables link only targets that exist, so M1 can build before `src/models/qwen4/` has sources.
- **`dynamo_models` registry and empty families:** `registry.cpp` references `qwen4::backend()`.
  - Until M2, `src/models/qwen4/qwen4_backend.cpp` is a stub.
  - The stub's `create_engine` returns `ErrorCode::Unsupported`.
  - This keeps the switch exhaustive from day one.

### 3.3 Metal 4 Shader Compilation Rule

`dynamo_add_metallib(TARGET <t> FAMILY <family> OUTPUT <file> INCLUDE_DIRS ... SOURCES ...)`:

1. **Include path, in order:**
   - `-I shaders/common`
   - `-I shaders/<family>`
   - `-I include`

   Header changes (`*.h`, `*.metalh`) in those directories trigger a recompile.
2. **Fast-math vs IEEE-strict, classified by file name:**
   - Files matching `(nax|prefill|screen)` compile with `-std=metal4.0 -O3 -ffast-math`. These are NAX GEMM, prefill and FP8 HeadScreen kernels.
   - **All other** `.metal` files compile with `-std=metal4.0 -O3 -fno-fast-math` (IEEE-strict). This covers rows-exact decode, verify, the sampler, DeltaNet recurrence and replay, conv1d, norms and MoE routing.
   - The rule is identical to v0.18.0's `CMakeLists.txt`, now applied per family directory.
3. **Never compiled standalone:**
   - `*.h` and `*.metalh` files.
   - Legacy `common.metal` names, as a safety net.
4. **AIR namespacing.** `.air` files go to `${CMAKE_CURRENT_BINARY_DIR}/air/<family>/<stem>.air`. Shared kernels compile once into `air/common/` and are linked into every family metallib. Same-named files in two families can no longer collide (v0.18.0 used `air_<target>/<stem>.air`).
5. **Kernel names:**
   - New kernels use `dyn_*` (common), `ink_*` (Inkling2) or `qw4_*` (Qwen4).
   - Existing Inkling names are grandfathered byte-for-byte.
   - `scripts/check_kernel_prefixes.sh` greps `kernel void` declarations in `shaders/common` and `shaders/qwen4` and fails on violations.
6. **Metal warnings count toward the 0-warning gate.**

### 3.4 Tests (`ctest`)
- `tests/test_*.{cpp,mm}` carry the label `common` and link only the common libraries they need.
- `tests/<family>/test_*.{cpp,mm}` carry the label `<family>` and link `dynamo_model_<family>`.
- Every test gets `DYNAMO_METALLIB_DIR` in its environment.
- Weight-dependent GPU suites skip with exit code `77` (`SKIP_RETURN_CODE`) when bundles are absent. Examples: `test_model_forward --gpu`, `--test-1m`, `test_qwen4_forward --gpu`. They run explicitly in gates.
- M1 must keep the 6 migrated v0.18.0 suites green and adds `test_format`, `test_registry` and `test_tokenizer`.

---

## 4. Zero-Hot-Path-Overhead Multi-Model Interfaces

### 4.1 `include/dynamo/format.hpp`: family identity
```cpp
namespace dynamo {
enum class ModelFamily : uint16_t { Unknown = 0, Inkling2 = 1, Qwen4 = 2 };

enum class TokenizerKind : uint8_t {
    Unknown              = 0,
    InklingTiktokenO200k = 1,  // tiktoken/tokenizer.model, o200k regex + 60 specials split out
    Qwen4Tiktoken        = 2,  // tiktoken.model
    Qwen4HfTokenizerJson = 3,  // tokenizer-compat/tokenizer.json (BPE merges + added_tokens)
};
}
```

### 4.2 `include/dynamo/model_registry.hpp`
```cpp
namespace dynamo {

struct BundleInfo {                       // Decoded once from the 4096 B header (+ JSON meta)
    std::string   path;
    ModelFamily   family            = ModelFamily::Unknown;
    uint32_t      format_version    = 0;  // 1 | 2
    TokenizerKind tokenizer_kind    = TokenizerKind::Unknown;
    uint8_t       weight_tier       = 0;  // family-scoped enum value
    uint8_t       draft_tier        = 0;  // family-scoped enum value
    uint32_t      flags             = 0;  // family-scoped bundle flags
    uint64_t      wired_data_offset = 0, wired_data_bytes = 0;
    uint64_t      unwired_data_offset = 0, unwired_data_bytes = 0;
    uint64_t      total_file_bytes  = 0;
    Hash256       model_fp{};
    std::string   json_meta;              // UTF-8 (may be empty for v1)
};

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
};

class Tokenizer; class ChatTemplateRenderer; class ReasoningStreamParser; class Engine;
struct KVPoolGeometry; struct KVGeometrySpec;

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
```

`src/models/registry.cpp` uses an explicit table with no static initializers:
```cpp
namespace dynamo {
namespace inkling2 { const ModelBackend& backend() noexcept; }
namespace qwen4    { const ModelBackend& backend() noexcept; }

const ModelBackend* ModelRegistry::find(ModelFamily f) noexcept {
    switch (f) {                                  // -Wswitch + 0-warning gate => exhaustive
        case ModelFamily::Inkling2: return &inkling2::backend();
        case ModelFamily::Qwen4:    return &qwen4::backend();
        case ModelFamily::Unknown:  return nullptr;
    }
    return nullptr;
}

// v0.18.0 compatibility shim: dynamo-bench and tests keep calling Engine::create(cfg, &eng).
Status Engine::create(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    const ModelBackend* be = nullptr; BundleInfo info;
    if (Status st = ModelRegistry::resolve(cfg.model_path, cfg.family, &be, &info); !st.ok()) return st;
    return be->create_engine(cfg, info, out);
}
} // namespace dynamo
```

### 4.3 `Engine` (public, `include/dynamo/engine.hpp`)
The v0.18.0 surface is kept verbatim:
- `start`, `stop`, `is_ready`
- `submit`
- `eval_prompt_logprobs`
- `set_runtime_ab_flags`
- `metrics_snapshot`, `slots_status`, `server_info`

It adds `virtual ModelFamily family() const noexcept = 0;`.

`EngineConfig` adds:
- `ModelFamily family = ModelFamily::Unknown`, meaning auto.
- `std::string metallib_dir`.

`SpecMode` reserves `Mtp = 4`. Values `0..3` are unchanged. DFlash2 keeps its existing `DYNAMO_DFLASH_*` env plumbing in M1 so behaviour stays identical.

### 4.4 Where virtual dispatch is allowed

| Boundary | Calls | Frequency |
|----------|-------|-----------|
| Startup | `ModelRegistry::resolve`, `ModelBackend::{defaults, kv_geometry_spec, create_engine, create_tokenizer, create_chat_template}` | once |
| Admission | `Engine::submit`, `eval_prompt_logprobs`, `ModelBackend::create_reasoning_parser`, `RecurrentStateCodec::{restore}`, `KVCacheManager::{acquire_slot, lookup_and_restore}` | per request |
| Step boundary | `KVCacheManager::{ensure_capacity, open_verify, commit_open, truncate}`, `RecurrentStateCodec::capture`, `ReasoningStreamParser::feed` (server thread) | ≤ ~4 × `max_num_seqs` per step |
| **Forbidden** | anything inside `InklingEngine::encode_*` / `Qwen4Engine::encode_*` visit, layer or kernel loops | n/a |

- **Budget:** about 64 indirect calls per step × ~2 ns ≈ 0.13 µs. The fastest decode step is ≥ ~2.5 ms (v0.18.0 B=16 smoke), so the cost is < 0.01%.
- **Enforcement:**
  - `static_assert(std::is_final_v<InklingEngine> && std::is_final_v<Qwen4Engine>)`.
  - Layer weights are resolved at load into flat POD structs (`std::vector<LayerWeights>`) and accessed by index.
  - Kernel dispatch structs (`InProjDispatch`, ...) are concrete.
  - Per-layer branching is a plain `switch`/`if` on a constexpr-derived layer kind. For Qwen4 the kind is `is_full_attn_layer(L)`, never a virtual call.
  - Reviewers reject `std::function`, `virtual`, `dynamic_cast`, `std::string` or map lookups in `src/models/*/…graph*.cpp` hot loops.

```cpp
// src/models/qwen4/qwen4_graph.cpp: shape of the monomorphic hot loop (illustrative contract)
for (uint32_t L = 0; L < kNumLayers; ++L) {                 // kNumLayers: constexpr 40
    const Qwen4LayerWeights& w = weights_.layers[L];        // POD, resolved at load
    if (is_full_attn_layer(L)) encode_gated_attention(L, w, rows, stream_);   // direct call
    else                       encode_gated_deltanet(L, w, rows, stream_);    // direct call
    encode_moe(L, w, rows, stream_);                                          // direct call
}
```

---

## 5. `.dynamo` v2 Bundle Format (`include/dynamo/format.hpp`)

### 5.1 File layout (little-endian)
```
[0 .. 4095]                              DynamoHeader (4096 B)
[table_offset .. +table_bytes]           DynamoTensorDesc[num_tensors] (256 B each)
[json_meta_offset .. +json_meta_bytes]   UTF-8 JSON metadata
[data_offset .. +data_bytes]             WIRED slab   (16 KiB aligned; tensors 128 B aligned)
[unwired_data_offset .. +unwired_bytes]  UNWIRED slab (v2 only; 16 KiB aligned; after wired slab)
```

### 5.2 Header: v1 layout preserved byte-for-byte
```cpp
inline constexpr char     kDynamoMagic[8]         = {'D','Y','N','A','M','O','0','1'}; // unchanged in v2
inline constexpr uint32_t kDynamoFormatVersionV1  = 1;
inline constexpr uint32_t kDynamoFormatVersionV2  = 2;
inline constexpr uint64_t kDynamoHeaderBytes      = 4096;
inline constexpr uint64_t kDynamoPageAlign        = 16384;
inline constexpr uint64_t kDynamoTensorAlign      = 128;

#pragma pack(push, 1)
struct DynamoHeader {                        // offset  v1 meaning           v2 meaning
    char            magic[8];                //    0    "DYNAMO01"           same
    uint32_t        format_version;          //    8    1                    2
    uint32_t        header_size;             //   12    4096                 same
    uint8_t         weight_tier;             //   16    WeightTier           family-scoped tier
    uint8_t         draft_tier;              //   17    DraftWeightTier      family-scoped tier
    uint16_t        model_family;            //   18    reserved_u16 (IGNORED) ModelFamily (!= 0)
    uint32_t        flags;                   //   20    DynamoBundleFlags    family-scoped flags
    uint32_t        num_tensors;             //   24
    uint32_t        tensor_desc_size;        //   28    256
    uint64_t        table_offset;            //   32
    uint64_t        table_bytes;             //   40
    uint64_t        json_meta_offset;        //   48
    uint64_t        json_meta_bytes;         //   56
    uint64_t        data_offset;             //   64    payload              WIRED slab offset
    uint64_t        data_bytes;              //   72    payload              WIRED slab bytes
    uint64_t        total_file_bytes;        //   80
    uint8_t         model_fp_blake3[32];     //   88
    uint8_t         source_sha256[32];       //  120
    DynamoModelDims dims;                    //  152..343  Inkling2 dims     Inkling2 dims; ALL-ZERO otherwise
    // ---- v2 fields carved from v1 padding. NEVER read when format_version == 1. ----
    uint64_t        unwired_data_offset;     //  344    (padding)            UNWIRED slab offset (0 if none)
    uint64_t        unwired_data_bytes;      //  352    (padding)            UNWIRED slab bytes  (0 if none)
    uint8_t         tokenizer_kind;          //  360    (padding)            TokenizerKind (!= 0)
    uint8_t         v2_reserved[7];          //  361    (padding)            must be 0
    uint8_t         padding[4096 - 368];     //  368..4095                   must be 0
};
static_assert(sizeof(DynamoModelDims) == 192,                     "dims frozen");
static_assert(sizeof(DynamoHeader) == 4096,                       "header frozen at 4096 B");
static_assert(offsetof(DynamoHeader, format_version)      ==   8, "v1 layout");
static_assert(offsetof(DynamoHeader, weight_tier)         ==  16, "v1 layout");
static_assert(offsetof(DynamoHeader, model_family)        ==  18, "v1 reserved_u16 slot");
static_assert(offsetof(DynamoHeader, flags)               ==  20, "v1 layout");
static_assert(offsetof(DynamoHeader, data_offset)         ==  64, "v1 layout");
static_assert(offsetof(DynamoHeader, total_file_bytes)    ==  80, "v1 layout");
static_assert(offsetof(DynamoHeader, model_fp_blake3)     ==  88, "v1 layout");
static_assert(offsetof(DynamoHeader, dims)                == 152, "v1 layout");
static_assert(offsetof(DynamoHeader, unwired_data_offset) == 344, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, unwired_data_bytes)  == 352, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, tokenizer_kind)      == 360, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, padding)             == 368, "v2 padding start");
```
- **Arithmetic check:** v1 padding was `4096 - (8+4+4+1+1+2+4+4+4+8*7+32+32+192) = 4096 - 344 = 3752` B starting at 344. v2 consumes `8+8+1+7 = 24` B, so it is `4096 - 368 = 3728` B starting at 368. Both sum to 4096.
- `DynamoModelDims` (192 B, unchanged) is documented as the **Inkling2 dims block**. Qwen4 writes zeros, and the backend reads its dims from JSON (§5.6).

### 5.3 Tensor descriptor: 256 B preserved
```cpp
enum TensorFlags : uint32_t {
    kTensorNone      = 0,
    kTensorUnwired   = 1u << 0,  // data_offset/aux_offset relative to unwired_data_offset (not data_offset)
    kTensorMtpModule = 1u << 1,  // belongs to the built-in MTP drafter (resolved only if spec == Mtp)
    // bits 2..31 reserved (0)
};

struct DynamoTensorDesc {        // offset
    char     name[128];          //   0  NUL-terminated canonical tensor name
    uint16_t dtype;              // 128  DType
    uint16_t quant_kind;         // 130  QuantKind
    uint8_t  ndim;               // 132
    uint8_t  layout_flags;       // 133  TensorLayoutFlags
    uint16_t group_size;         // 134  0/16/32/64; 128 for FP8_Block128
    uint64_t shape[4];           // 136
    uint64_t data_offset;        // 168  relative to the tensor's slab (128 B aligned)
    uint64_t byte_length;        // 176
    uint64_t aux_offset;         // 184  same slab as data
    uint64_t aux_bytes;          // 192  0 => no companion
    float    scalar_scale;       // 200
    uint32_t tensor_flags;       // 204  v1: reserved_u32 (IGNORED); v2: TensorFlags
    uint64_t checksum_xxh64;     // 208
    uint8_t  reserved[40];       // 216
};
static_assert(sizeof(DynamoTensorDesc) == 256,                  "descriptor frozen");
static_assert(offsetof(DynamoTensorDesc, data_offset)  == 168,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, scalar_scale) == 200,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, tensor_flags) == 204,  "v1 reserved_u32 slot");
static_assert(offsetof(DynamoTensorDesc, checksum_xxh64) == 208,"v1 layout");
#pragma pack(pop)
```

### 5.4 New `QuantKind` values (0..10 unchanged)
```cpp
enum class QuantKind : uint16_t {
    /* 0..10: None, NVFP4_G16, MXFP8_G32, P12_Lossless, FP8_PerRow, FP8_HeadScreen,
              NVFP4_AWQ_GPTQ, Affine4_G64, Affine8_G64, EXL3_MCG_K2, EXL3_MCG_K3 (unchanged) */
    FP8_Block128  = 11, // data F8_E4M3 [N, K]; aux F32 scale_inv [ceil(N/128), ceil(K/128)];
                        // w[n,k] = float(fp8[n,k]) * scale_inv[n/128, k/128]   (group_size = 128)
    FP8_Embedding = 12, // data F8_E4M3 [rows, dim]; aux F32 per-row scale [rows] (layout confirm@M2.0)
                        // row r = float(fp8[r,:]) * scale[r]; gathered, never GEMM'd
};
```
FP8 E4M3 is stored as `fn` (finite, max 448). The decode is exact: the FP8→F32 conversion is exact, followed by one F32 multiply.

### 5.5 Decode & validation
```cpp
// src/format/bundle_header.cpp
Status decode_bundle_header(const DynamoHeader& h, BundleInfo* out) {
    if (std::memcmp(h.magic, kDynamoMagic, 8) != 0)     return FormatError("bad magic");
    if (h.header_size != 4096 || h.tensor_desc_size != 256) return FormatError("bad sizes");
    if ((h.data_offset % kDynamoPageAlign) != 0)       return FormatError("wired slab align");
    if (h.total_file_bytes < h.data_offset + h.data_bytes) return FormatError("wired slab bounds");
    switch (h.format_version) {
    case 1:  // EXACTLY the v1 validator's checks above -- never stricter. Bytes 18..19, 344..4095 ignored.
        out->family = ModelFamily::Inkling2;  out->tokenizer_kind = TokenizerKind::InklingTiktokenO200k;
        out->wired_data_offset = h.data_offset; out->wired_data_bytes = h.data_bytes;
        out->unwired_data_offset = 0;           out->unwired_data_bytes = 0;
        break;
    case 2:
        if (h.model_family == 0 || h.tokenizer_kind == 0)        return FormatError("v2 identity");
        if ((h.data_bytes % kDynamoPageAlign) != 0)              return FormatError("wired size align");
        if (h.unwired_data_bytes != 0) {
            if ((h.unwired_data_offset % kDynamoPageAlign) != 0 ||
                (h.unwired_data_bytes  % kDynamoPageAlign) != 0) return FormatError("unwired align");
            if (h.unwired_data_offset < h.data_offset + h.data_bytes) return FormatError("slabs overlap");
            if (h.total_file_bytes < h.unwired_data_offset + h.unwired_data_bytes)
                                                                  return FormatError("unwired bounds");
        }
        out->family = static_cast<ModelFamily>(h.model_family);  // registry rejects unknown values
        out->tokenizer_kind = static_cast<TokenizerKind>(h.tokenizer_kind);
        out->wired_data_offset = h.data_offset; out->wired_data_bytes = h.data_bytes;
        out->unwired_data_offset = h.unwired_data_offset; out->unwired_data_bytes = h.unwired_data_bytes;
        break;
    default: return Unsupported("format_version");
    }
    return Ok();
}
```
- Per-tensor checks happen in `bundle_mmap.mm`:
  - `data_offset % 128 == 0`
  - `data_offset + byte_length ≤ slab_bytes` of the slab selected by `kTensorUnwired`
  - the same rule for `aux_*`
- For v1, `tensor_flags` is forced to 0, whatever the bytes at 204 contain.

### 5.6 Wired vs unwired slabs (`src/format/bundle_mmap.{hpp,mm}`)
- **One read-only `mmap` of the whole file.** The fd uses `F_NOCACHE`, as in v0.18.0.
- **Wired slab:**
  - Split into ≤ 24 16 KiB-aligned shards.
  - Each shard is wrapped with `wrap_mmap_readonly` and added with `add_to_residency_shard`.
  - It goes through `warmup_wire_buffer` and is committed.
  - The 160–220 ms wiring stall is absorbed at startup. Same as v0.18.0.
- **Unwired slab:**
  - Wrapped with `wrap_mmap_readonly` into separate `MetalBuffer`s so that `BufferView` addressing and `host_ptr` stay uniform.
  - **Never** passed to `add_to_residency_shard`, never warmed, never counted against `wired_budget_bytes()`.
  - The kernel pages it on demand: `madvise(MADV_RANDOM)` by default, with an optional `--prefault-unwired`.
  - In M2 it is accessed **only via `host_ptr` on the CPU** (§9.6). M3 may evaluate GPU-direct gathers behind a flag, but only with a residency proof.
- **Generic loader vs family resolution:**
  - `BundleMmap` exposes `find_tensor(name)` → `{desc, BufferView data, BufferView aux, bool unwired}`.
  - Family weight resolution (`inkling2_weights.cpp`, `qwen4_weights.cpp`) builds POD layer structs from it at load.
- **Budget example (Qwen4):** wired ≈ 36 GB (confirm at the M2.1 packer report) vs unwired ≈ 20 GB PLE. Wired stays well under the M5 Max 128 GB limit (`recommendedMaxWorkingSetSize = 107.52 GiB`), leaving room for the 20 GiB KV pool and arenas.

### 5.7 JSON metadata (v2, structured; v1 optional/unchanged)
```json
{
  "schema": "dynamo.bundle/v2",
  "family": "qwen4",
  "family_config_version": 1,
  "source": {"hf_repo": "<org>/Qwen4-35B-A3B-FP8", "revision": "<sha>"},
  "served_model_name": "qwen4-35b-a3b",
  "tokenizer": {"kind": "qwen4_tiktoken", "vocab_size": 248320,
                "bos_id": 248044, "eos_id": 248044, "im_end_id": 248046},
  "dims": { "...": "family-specific, parsed into qwen4::Qwen4Dims (§9.1)" },
  "quant": {"dense": "fp8_block128", "experts": "fp8_block128", "ple": "fp8_embedding"},
  "packer": {"tool": "tools/packers/qwen4/pack_qwen4.py", "git_sha": "<sha>", "created": "<iso8601>"}
}
```
- simdjson parses this once at load. It is never touched in the hot path.
- Unknown keys are ignored.
- Missing required keys fail the load with a message naming the key.

### 5.8 Packer contract (`tools/common/dynamo_format.py`)
- A single Python implementation of v1 and v2 writing and reading. `tools/tests/test_dynamo_format.py` asserts the same offsets as §5.2 and §5.3 using `struct.calcsize`/`ctypes.sizeof`.
- The Inkling packers keep emitting **v1**. **M1 parity:** re-pack of a reference tier is byte-identical by `sha256`.
- `pack_qwen4.py` emits v2 and:
  - writes `FP8_Block128` weights verbatim with no requantization
  - writes PLE rows as `FP8_Embedding` with `kTensorUnwired`
  - marks MTP tensors `kTensorMtpModule`
  - folds norm-weight conventions (§9.2) so that kernels see a single convention
  - writes `xxh64` checksums and the BLAKE3 `model_fp`

---

## 6. Unified Cache & Recurrent/Ring State Snapshots (`src/cache/`)

### 6.1 Geometry
```cpp
struct KVGeometrySpec {            // supplied by ModelBackend::kv_geometry_spec
    uint32_t num_full_layers;      // paged full-attention KV planes: Inkling2 8 (full *visits* {5,11,17,23,29,35,41,47}),
                                   // Qwen4 10 (+1 when MTP KV is paged, §9.7)
    uint32_t num_kv_heads;         // Inkling2 8   | Qwen4 2
    uint32_t head_dim;             // Inkling2 128 | Qwen4 256
    uint32_t sink_anchor_tokens;   // Inkling2 4 (quantized KV only) | Qwen4 0
    uint32_t hot_tail_tokens;      // Inkling2 64 (quantized KV only) | Qwen4 0
};

struct KVPoolGeometry {
    KVGeometrySpec spec{};
    KVDtype  kv_dtype          = KVDtype::BF16;
    uint32_t page_tokens       = 256;  // 1:1 with SSD global pages (.ips)
    uint64_t layer_token_bytes = 0;    // K+V (+scales) per token per full layer
    uint64_t token_bytes       = 0;    // layer_token_bytes * num_full_layers
    uint64_t page_bytes        = 0;    // token_bytes * page_tokens
    uint64_t page_disk_bytes   = 0;    // align_up(page_bytes, 16 KiB) (+16 KiB header on disk)
    static Status compute(const KVGeometrySpec&, KVDtype, uint32_t page_tokens, KVPoolGeometry* out);
    uint64_t ram_bytes_for(uint32_t max_model_len) const noexcept {
        return ((uint64_t(max_model_len) + page_tokens - 1) / page_tokens) * page_bytes;
    }
};
```
- `layer_token_bytes` for `heads × head_dim = E` elements per K or V row:
  - BF16: `2·E·2`
  - Q8_B32: `2·(E + E/32·2)`
  - WHT-Q8: `(E + E/16·2) + (E + E/32·2)`
  - WHT-Q4: `(E + E/16·2) + (E/2 + E/32·2)`
- WHT dtypes require `head_dim == 128` (WHT-128). For Qwen4 they are **rejected** in M2. Optional 2×WHT-128 support comes in M3.

| Family / dtype | E | B / layer·tok | B / tok | Page (256 tok) | 1,048,576 tok |
|---|---|---|---|---|---|
| Inkling2 BF16 (8×8×128) | 1024 | 4,096 | 32,768 | 8 MiB | **32.00 GiB** |
| Inkling2 Q8_B32 | 1024 | 2,176 | 17,408 | 4.25 MiB | 17.00 GiB |
| Inkling2 WHT-Q8 | 1024 | 2,240 | 17,920 | 4.375 MiB | 17.50 GiB |
| Inkling2 WHT-Q4 | 1024 | 1,728 | 13,824 | 3.375 MiB | **13.50 GiB** |
| **Qwen4 BF16 (10×2×256)** | 512 | 2,048 | **20,480 = 20 KiB** | 5 MiB | **20.00 GiB** |
| Qwen4 BF16 + paged MTP KV (11×2×256) | 512 | 2,048 | 22,528 | 5.5 MiB | 22.00 GiB |

- The Inkling rows reproduce v0.18.0 exactly:
  - `main_serve.cpp` constants 4096/2176/2240/1728 B per visit-token.
  - STATE values: 13.50 GiB for 1M WHT-Q4 and 32.00 GiB for 1M BF16.
- `test_cache` asserts these numbers, so the generalization cannot drift.
- The 1M pool is **unwired and demand-paged** via `alloc_unwired_shared`.

### 6.2 Generic slot vs family slot state
```cpp
struct FamilySlotState { virtual ~FamilySlotState() = default; };   // dtor only; never called per step

struct SequenceKVState {                    // generic part, owned by KVCacheManager
    uint32_t seq_id = 0, seq_len = 0, snapshot_len = 0;
    KVDtype  kv_dtype = KVDtype::BF16;
    std::vector<int32_t> full_page_ids;
    BufferView full_page_table_gpu;         // I32[max_pages]
    BufferView full_hot_bf16;               // sink + hot tail (Inkling quantized KV only)
    FamilySlotState* family = nullptr;      // owned by the family engine; static_cast to concrete type
};
```
- **Inkling** (`InklingSlotState final`) holds the v0.18.0 fields verbatim:
  - `swa_kv_rings`, 40 × 1040 rows
  - `swa_ring_snapshot`
  - `conv_rings`, 48 × 19 × 6656
  - `dspark_kv_rings`, `dspark_f_rnn_ring`
  - the DFlash2 ring
- **Qwen4** (`Qwen4SlotState final`) holds:
  - `gdn_state[2]`: ping-pong FP32 state, 30 × 2 MiB each
  - `gdn_conv_ring`: 30 × (3 + 16 margin) × conv_dim BF16
  - `ple_conv_ring`
  - `replay_tape` (§6.7)
  - MTP cursors

### 6.3 Opaque sectioned snapshots
```cpp
inline constexpr uint32_t kMaxSnapshotSections = 16;
struct SnapshotSectionDesc { uint32_t tag; uint32_t flags; uint64_t offset; uint64_t bytes; };
static_assert(sizeof(SnapshotSectionDesc) == 24);

struct RecurrentStateSnapshot {            // RAM form (L1); also the .idt payload
    Hash256       entry_hash{}, build_fp{};
    uint32_t      prompt_len     = 0;      // exact captured position
    ModelFamily   family         = ModelFamily::Unknown;
    uint16_t      layout_version = 0;      // family codec layout version
    uint32_t      num_sections   = 0;
    std::array<SnapshotSectionDesc, kMaxSnapshotSections> sections{};  // offsets 16 KiB-aligned
    cache::AlignedBuffer payload;          // posix_memalign(16384), pooled & pre-faulted (v0.10 opt)
    uint64_t payload_bytes() const noexcept;
};

class RecurrentStateCodec {                // one per family engine; boundary-only calls
public:
    virtual ~RecurrentStateCodec() = default;
    virtual ModelFamily family() const noexcept = 0;
    virtual uint16_t layout_version() const noexcept = 0;
    virtual uint32_t resume_granularity() const noexcept = 0;   // Inkling2 1    | Qwen4 64
    virtual uint32_t max_resume_backoff() const noexcept = 0;   // Inkling2 16   | Qwen4 0
    virtual uint32_t min_pass_rows() const noexcept = 0;        // Inkling2 17   | Qwen4 0 (grid rule instead)
    virtual bool     is_snapshot_boundary(int32_t token_id) const noexcept = 0;  // turn delimiters
    virtual uint64_t snapshot_bytes(const SequenceKVState&, uint32_t prompt_len) const noexcept = 0;
    virtual Status   capture(const SequenceKVState&, MetalCommandStream&, uint32_t prompt_len,
                             RecurrentStateSnapshot* out) = 0;
    virtual Status   restore(SequenceKVState&, MetalCommandStream&, const RecurrentStateSnapshot&,
                             uint32_t resume_len) = 0;
};
```
- `RadixPrefixTree` and `SsdStore` operate on `RecurrentStateSnapshot` only. They replace `LeafRingSnapshotData`.
- `align_resume_len_bitwise` becomes codec-parameterized. With the Inkling codec it is identical to v0.18.0: `kMinPrefillPassRows = 17` within `kRingMargin = 16`.
- `is_inkling_turn_boundary_token` moves into the Inkling codec. The `src/cache/` tree never sees Inkling token ids.

**Section tags**

| Family | Tag | Content | Size |
|---|---|---|---|
| Inkling2 | `SWA` | 40 SWA visits × `min(N,1024)` unrolled rows (+scales) | v0.18.0 |
| Inkling2 | `CONV` | 48 visits × 3 × 6656 BF16 | 1.83 MiB |
| Inkling2 | `DSPARK` | 3-layer `ctx_kv` + `f_rnn` | v0.18.0 |
| Inkling2 | `DFLASH` | DFlash2 sliding ring | v0.18.0 |
| Inkling2 | `HOT_BF16` | `[0..4)` anchor + partial-page tail of the 8 full visits | v0.18.0 |
| Qwen4 | `GDN_STATE` | 30 × FP32 `[H_v=32, d_v=128, d_k=128]` = 30 × 2 MiB | **60 MiB** |
| Qwen4 | `GDN_CONV` | 30 × 3 × conv_dim BF16 (conv_dim 8192 → 1.41 MiB, confirm@M2.0) | ~1.4 MiB |
| Qwen4 | `PLE_CONV` | Layer-1 PLE conv1d history (dims confirm@M2.0) | small |
| Qwen4 | `PARTIAL_KV` | rows `[floor256(N) .. N)` of the 10 full layers, BF16 | ≤ 5 MiB |
| Qwen4 | `MTP_KV` (optional) | partial-page rows of the paged MTP KV plane | ≤ 0.5 MiB |

Total Inkling payload is about 174 MiB BF16 or about 75 MiB asym-KV (v0.18.0). Qwen4 is about 62–67 MiB per snapshot.

### 6.4 SSD headers v2 (16 KiB, `F_NOCACHE` + `F_RDAHEAD=0`, all I/O 16 KiB-aligned)
```cpp
#pragma pack(push, 1)
struct SsdGlobalPageHeader {     // .ips, format_version 2 (same byte layout as v1)
    char     magic[4];           //  0 "IDKP"
    uint32_t format_version;     //  4 2
    uint32_t page_tokens;        //  8 256
    uint8_t  kv_dtype;           // 12
    uint8_t  num_full_layers;    // 13 (v1: num_full_visits) — 8 | 10 | 11
    uint16_t model_family;       // 14 (v1: reserved_u16)
    uint32_t kv_heads;           // 16 8 | 2
    uint32_t head_dim;           // 20 128 | 256
    uint64_t payload_bytes;      // 24 16 KiB multiple
    uint8_t  build_fp[32];       // 32
    uint8_t  prefix_hash[32];    // 64
    uint8_t  padding[16384 - 96];
};
static_assert(sizeof(SsdGlobalPageHeader) == 16384);

struct SsdLeafTailHeaderV2 {     // .idt, format_version 2
    char     magic[4];           //   0 "IDKT"
    uint32_t format_version;     //   4 2
    uint32_t prompt_len;         //   8 (Qwen4: multiple of 64)
    uint16_t model_family;       //  12
    uint16_t layout_version;     //  14
    uint32_t num_sections;       //  16
    uint32_t reserved_u32;       //  20
    uint64_t payload_bytes;      //  24 16 KiB multiple
    uint8_t  build_fp[32];       //  32
    uint8_t  entry_hash[32];     //  64
    SnapshotSectionDesc sections[kMaxSnapshotSections]; // 96 .. 479
    uint8_t  padding[16384 - 480];
};
static_assert(sizeof(SsdLeafTailHeaderV2) == 16384);
static_assert(offsetof(SsdLeafTailHeaderV2, sections) == 96);
#pragma pack(pop)
```
- Readers reject `format_version != 2` or a `model_family`/`layout_version` mismatch. That counts as a cache miss, not an error.
- **Build fingerprint:** `BLAKE3(model_fp ‖ model_family ‖ bundle format_version ‖ weight_tier ‖ kv_dtype ‖ prefill_chunk ‖ flags ‖ codec layout_version ‖ mtp_kv_paged)`.
- v0.18.0 SSD directories become orphaned under the old fingerprint, a one-time cold start. `scripts/` ships a cleanup helper.

### 6.5 Radix tree changes
- Page nodes are unchanged: BLAKE3-chained 256-token pages and RAM/SSD residency.
- Leaf entries store a `shared_ptr<RecurrentStateSnapshot>`.
- `lookup` takes the codec's `{resume_granularity, max_resume_backoff, min_pass_rows}` and returns `effective_resume` accordingly.
- `require_snapshot` is always true for both families, because both have recurrent or ring state.

### 6.6 Qwen4 resume rule: absolute 64-token chunk grid
- Chunked DeltaNet prefill (chunk `C = 64`) partitions positions on the **absolute grid** `[64j, 64j+64)`.
- `prefill_chunk` (2048/4096) and `busy_chunk` are multiples of 64. A cold prefill therefore always processes the same chunks in the same order.
- **Capture** happens at `Ns = floor64(prompt_len)`, while the prefill passes that boundary. The state at a chunk boundary is materialized by the chunked algorithm anyway. Capture is an in-encoder blit of 60 MiB, about 0.15 ms at ~400 GB/s, plus conv/PLE history and partial-page KV.
- **Restore** happens at `resume = Ns`, never anything else, so `max_resume_backoff = 0`. The suffix `[Ns, prompt_len)` re-runs on the same grid. **Cold == resumed, bitwise.** G0 test `qwen4/test_qwen4_state.cpp: resume_grid_bitwise`.
- Turn boundaries (`<|im_end|>`, `<|im_start|>`) are snapshot candidates, floored to the grid.

### 6.7 Qwen4 speculative rollback: commit-by-replay (needed for MTP, M3)
- Full-attention KV and the MTP KV use the existing `open_verify` / `commit_open` / `truncate` paths. These are O(1) length cursors.
- Conv1d histories are rings with `kRingMargin = 16`, so truncation is O(1).
- **DeltaNet state cannot be truncated.** The mechanism:
  1. A verify pass over `R = 1 + k` rows reads committed `S_c = gdn_state[cur]`. It **never writes** `S_c`.
  2. It writes the final state after all `R` rows to `gdn_state[cur ^ 1]`.
  3. It appends each row's state-update inputs to `replay_tape`: post-conv `k` (16×128 FP32), `v` (32×128 FP32), `g` and `β` (32 + 32 FP32).
     - That is 24,832 B per row per layer, about 745 KiB per row over 30 layers.
     - R ≤ 8 gives about 5.8 MiB per slot.
  4. Commit with `a` accepted drafts, meaning rows `0..a` are valid:
     - If `a + 1 == R`, flip `cur`. This is O(1).
     - Otherwise run `qw4_gdn_replay` once. It loads `S_c` tiles into registers, applies `a + 1` updates from the tape, and stores in place, for about 2 × 60 MiB of traffic, roughly 0.3 ms.
  5. Decode, verify and replay all call the **same** IEEE-strict inline `gdn_step()` in the same reduction order. The state after replay is therefore bit-identical to `a + 1` sequential 1-row decode steps. Verify outputs are rows-exact (G0), which gives **`T=0` `off == mtp`, 0-bit diff** (G1).
- Rejected alternative: per-row state checkpoints. They cost 60 MiB × R of writes per verify, which is 480 MiB at R = 8.

---

## 7. Multi-Backend Tokenizer & Templates (`src/tokenizer/`)

### 7.1 Public interfaces (`include/dynamo/tokenizer.hpp`)
```cpp
struct SpecialTokenIds {
    int32_t bos = -1, eos = -1, pad = -1;
    std::vector<int32_t> stop_ids;                 // any => FinishReason::Stop
    int32_t think_begin = -1, think_end = -1;      // Qwen4 <think>, </think> (ids from vocab, confirm@M2.0)
    int32_t tool_call_begin = -1, tool_call_end = -1;
    std::vector<int32_t> turn_boundary_ids;        // fed to RecurrentStateCodec
};

struct TokenizerLoadSpec { TokenizerKind kind; std::string dir; };

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    static Status load(const TokenizerLoadSpec& spec, std::unique_ptr<Tokenizer>* out);
    virtual TokenizerKind          kind() const noexcept = 0;
    virtual uint32_t               vocab_size_real() const noexcept = 0;   // 200058 | 248320 (confirm real vs padded)
    virtual const SpecialTokenIds& special_ids() const noexcept = 0;
    virtual int32_t eos_token_id() const noexcept = 0;                    // kept for v0.18.0 call sites
    virtual int32_t pad_token_id() const noexcept = 0;
    virtual Status  encode(std::string_view text, bool allow_special, std::vector<int32_t>* out) const = 0;
    virtual std::string decode(const int32_t* ids, size_t n, bool skip_special = false) const = 0;
    virtual std::string token_piece(int32_t id) const = 0;
    virtual std::optional<int32_t> special_token_id(std::string_view literal) const = 0;
};

struct ChatRenderOptions {                         // superset of v0.18.0
    std::optional<std::string> reasoning_effort_str;   // Inkling effort map
    std::optional<double>      reasoning_effort_num;
    std::optional<bool>        enable_thinking;        // Qwen4 (default true, confirm@M2.0)
    bool                       add_generation_prompt = true;  // Inkling template ignores (emits none)
    std::vector<ToolDeclaration> tools;
};

class ChatTemplateRenderer {
public:
    virtual ~ChatTemplateRenderer() = default;
    virtual Status render(const std::vector<ChatMessage>&, const ChatRenderOptions&, std::string* out) const = 0;
    // Injection-safe: framing specials emitted as ids, bodies encoded with allow_special=false.
    virtual Status encode_chat(const std::vector<ChatMessage>&, const ChatRenderOptions&,
                               std::vector<int32_t>* out_ids, bool* out_starts_in_reasoning) const = 0;
};
// ReasoningStreamParser (feed/flush/reset, DeltaChannel) and JsonSchemaGrammar are unchanged in shape.
// The grammar mask size becomes ceil(tokenizer.vocab_size_real() / 32) words (was kVocabSizeReal).
```
`Tokenizer::render_chat_template` is removed. Its only callers are `openai_api.cpp` and the tests, which move to `ChatTemplateRenderer`.

### 7.2 Backends

| Kind | Files | Vocab | Notes |
|---|---|---|---|
| `InklingTiktokenO200k` | `tiktoken/tokenizer.model` + `tokenizer_config.json` | **200,058** real: `0..199997` BPE + 60 specials `199998..200057`. Padded to 201,024. | o200k regex; loader **splits specials out of ranks**; no auto-BOS/EOS; EOS **only** `200006`; `200010` is a delimiter, not a stop. |
| `Qwen4Tiktoken` | `tiktoken.model` (+ specials from `tokenizer_config.json`) | **248,320** | Qwen pre-tokenizer regex (confirm@M2.0); `bos = eos = 248044`; `im_end = 248046`; stop ids `{248046, 248044}`. |
| `Qwen4HfTokenizerJson` | `tokenizer-compat/tokenizer.json` | **248,320** | Byte-level BPE from `model.vocab` + `merges`; `added_tokens` as specials; `pre_tokenizer` regex hand-compiled. |

- **Shared core.** `bpe_core.{hpp,cpp}` provides the inline-key rank-merge BPE (v0.15 path, ~100 Mtok/s) and Unicode tables. Pre-tokenizers are hand-written matchers (`pretok_o200k.cpp`, `pretok_qwen.cpp`) with no regex engine in the hot path.
- **Qwen4 dual-loader invariant.** Both loaders must produce **identical id sequences** on the test corpus, and both must match HF `AutoTokenizer` golden dumps from `tools/eval/`. This is checked by `test_tokenizer`.

### 7.3 Templates (`src/tokenizer/templates/`)
- **`inkling2_template.cpp`** is the v0.18.0 `chat_template.cpp`, moved verbatim. It covers:
  - the effort map `{none:0.0, minimal:0.1, low:0.2, medium:0.7, high:0.9, xhigh:0.99, max:0.99}` with default 0.9
  - the Python float repr
  - sorted compact JSON for tools
  - no generation prompt
- **`qwen4_template.cpp`** follows ChatML. The exact text is confirm@M2.0 against `chat_template.jinja` and must match HF token-for-token.
  - The per-message frame is `<|im_start|>{role}\n{content}<|im_end|>\n`.
  - Tools are injected into the system turn as `<tools>…</tools>` JSON lines.
  - Assistant history is `<think>\n{reasoning}\n</think>\n\n{content}`, subject to the template's last-turn reasoning rule.
  - Tool results are wrapped as `<tool_response>…</tool_response>`.
  - The generation prompt is `<|im_start|>assistant\n`, plus `<think>\n\n</think>\n\n` when `enable_thinking == false`. If the template pre-opens `<think>`, `out_starts_in_reasoning = true`.

### 7.4 Reasoning / tool parsers (`src/tokenizer/parsers/`)
- **Inkling** (v0.18.0 verbatim) maps:
  - `<|content_thinking|>` → `Reasoning`
  - `<|content_text|>` → `Content`
  - `<|content_invoke_tool_json|>` → `ToolCall`
  - `<|end_message|>` closes a block.
- **Qwen4** maps:
  - `<think>…</think>` → `Reasoning`, with initial state taken from `starts_in_reasoning`.
  - `<tool_call>…</tool_call>` → `ToolCall`. Both Hermes JSON `{"name":…,"arguments":{…}}` and the XML `<function=…><parameter=…>` form are supported. The default form is confirm@M2.0.
  - Everything else → `Content`.
- Both parsers buffer incomplete UTF-8 and never emit empty SSE deltas. Token ids come from `special_ids()`, never from literals.

---

## 8. Unified Server & Auto-Detection (`src/server/`, `src/main_serve.cpp`)

### 8.1 Startup sequence
1. **Parse the CLI.** All v0.18.0 flags are kept: `--model`, `--tokenizer-dir`, `--metallib`, `--served-model-name`, `--quant`, `--max-model-len`, `--max-batch/--max-num-seqs`, `--prefill-chunk`, `--busy-chunk`, `--kv-dtype`, `--kv-page-tokens`, `--spec`, `--draft-tier`, `--spec-k`, `--dflash-*`, `--spec-cut`, `--no-head-screen`, `--ssd-*`, `--ram-cache-gb`, `--no-prefix-cache`, `--no-ring-snapshots`, `--host`, `--port`, `--int8-qk`, `--no-wire`, `--no-macro-fused` and `--strict-rows-exact`.
   - New flags are `--family auto|inkling2|qwen4`, `--metallib-dir` and `--prefault-unwired`.
   - Which flags the user set explicitly is recorded.
2. **Resolve the bundle.** `ModelRegistry::resolve(model_path, forced_family)` reads 4096 B with `pread` and decodes it (§5.5).
   - v1 resolves to `Inkling2`. v2 uses `model_family`.
   - For a directory, `config.json` `model_type` is used. That path is Inkling-only, as in v0.18.0.
3. **Apply defaults.** `backend->defaults(info)` fills every field the user did **not** set:
   - served name
   - tokenizer directory: first existing candidate, then the HF hub cache for the family's repo id
   - spec mode: Inkling keeps the v0.18.0 default; Qwen4 is `off` in M2 and `mtp` in M3
   - KV dtype
   - `max_model_len`
   - prefill and busy chunk sizes
   - metallib name
4. **Validate against the family.** Unsupported combinations fail fast with the supported set listed:
   - `--spec dflash` on Qwen4
   - `--kv-dtype wht-q4` on Qwen4 in M2
   - `--draft-tier` on Qwen4
   - `--max-model-len` above `max_model_len_cap`, which is 1,048,576
5. **Size KV and memory.**
   - `geom = KVPoolGeometry::compute(backend->kv_geometry_spec(...), kv_dtype, page_tokens)`.
   - **Auto-size the unwired RAM KV pool** to `geom.ram_bytes_for(max_model_len)` when `--ram-cache-gb` is not explicit. Warn if an explicit value is too small, using the same message as v0.18.0.
   - Qwen4 at 1,048,576 tokens with BF16 KV gives **20.00 GiB** (4,096 pages × 5 MiB). Inkling reproduces 13.50 / 32.00 GiB.
   - **Wired budget check:** `wired_data_bytes + arena + max_num_seqs × per-slot wired state ≤ wired_budget_bytes()`.
     - Qwen4 per-slot wired state is `2 × 60 MiB` GDN + 5.8 MiB tape + conv rings, about 128 MiB. At 16 slots that is about 2 GiB.
     - On failure, print an actionable message: lower `--max-num-seqs` or raise `iogpu.wired_limit_mb`.
6. **Build tokenizer and engine.**
   - `tokenizer = backend->create_tokenizer(dir, info)`
   - `templ = backend->create_chat_template(*tokenizer, info)`
   - `engine = backend->create_engine(cfg, info)`, which loads `<metallib_dir>/<family>.metallib` and wires the wired slab.
7. **Start the server.** `OpenAiApiHandler(engine, tokenizer, templ, parser_factory, launch_meta)`.
   - `parser_factory` is a `std::function` called once per request at admission.
   - The HTTP server, signals and shutdown are unchanged.
8. **Log** the family, bundle version, wired and unwired GiB, KV geometry, spec mode and the metallib path.

### 8.2 Contract additions (backward compatible)
- `/server_info` and `/props` add `model_family` and `bundle_format_version`. `build_info` becomes `"dynamo v2 C++20/Metal4 (<family>)"`.
- `/metrics` adds `dynamo_model_info{family="…",format="v1|v2"} 1`.
- Every `vllm:*` name is unchanged. `vllm:spec_decode_*` is still **omitted when spec is off**.
- `/v1/models` keeps `max_model_len`. `usage.cached_tokens` and `/v1/completions` `prompt_logprobs` on raw token-id prompts are unchanged.
- `dynamo-bench` keeps the `info | speed | golden-dump | ssd-bench | g0` subcommands with identical output formats. `info` adds the family, the format version and the wired/unwired byte counts.

---

## 9. Qwen4 Math Contracts (`Qwen4-35B-A3B-FP8`)

Fixed by brief:
- vocab 248,320
- `bos/eos = 248044`, `im_end = 248046`
- 10 full-attention layers × 2 KV heads × head_dim 256
- 30 Gated-DeltaNet layers with FP32 states totalling about 60 MiB
- FP8 block-128 weights
- built-in `mtp.layers.0`
- a 10M-row N-gram PLE table of about 20 GB
- a Layer-1 PLE conv1d history
- 1M context

Everything else is `confirm@M2.0`. M2.0 replaces every tag in this section with values read from `config.json` and the reference modeling code before any kernel lands.

### 9.1 Dimensions (`src/models/qwen4/qwen4_config.hpp`, parsed from bundle JSON)

| Field | Value | Source / arithmetic |
|---|---|---|
| `num_layers` | 40 | 30 GDN + 10 full |
| full-attn placement | `L % 4 == 3`, i.e. 3, 7, …, 39 | 3:1 hybrid; confirm@M2.0 |
| `vocab_size` | 248,320 | brief; real vs padded confirm@M2.0 |
| `num_kv_heads` × `head_dim` (full) | 2 × 256 | brief |
| `num_q_heads` (full) | 16 | confirm@M2.0 (GQA 8:1) |
| GDN `H_v`, `d_v`, `d_k` | 32, 128, 128 | `30 × 32×128×128 × 4 B = 30 × 2,097,152 B = 60 MiB`, matching the brief; head split confirm@M2.0 |
| GDN `H_k` | 16 (2 V-heads per K-head) | confirm@M2.0 |
| GDN conv kernel | 4 (history 3), `conv_dim = 2·16·128 + 32·128 = 8192` | confirm@M2.0 |
| `hidden_size`, experts, top-k, expert / shared FFN | n/a | confirm@M2.0 (lineage suggests 2048 / 256 / 8 / 512 + shared) |
| MTP | 1 layer (`mtp.layers.0`) | brief |
| PLE | 10M rows, FP8 (~20 GB), N-gram hashing, Layer-1 conv1d | brief; row dim, n-gram set, hash and injection points confirm@M2.0 |
| final logit softcap | none | confirm@M2.0 |

### 9.2 Norms
- RMSNorm is `y = x · rsqrt(mean(x²) + eps) · w`, accumulated in FP32 in a fixed simd-tree order, with output in BF16.
- If the checkpoint uses the zero-centered `(1 + w)` convention, **the packer folds it** to plain `w`, so all kernels share one convention. Which convention applies is confirm@M2.0.
- Per-head `q_norm` and `k_norm` on full attention follow the same rule.

### 9.3 FP8 block-128 linear (`qw4_fp8b128_gemv`, IEEE-strict; `*_prefill_nax` in M3)
- The formula is `y[n] = Σ_k float(x[k]) · float(fp8[n,k]) · scale_inv[n/128, k/128]`.
- **Contract:** dequantize per 128-wide K block, accumulate each block's partial in FP32 in a fixed order, then sum blocks in a fixed order.
- **Rows-exact:** for `R = 1..8` (G0), row `t` of an R-row pass is bit-identical to R = 1.
- **M3 NAX path:**
  - The activation is converted to `half` with a **range guard**: `|x| ≤ 65504`. Each row is prescaled by `2^-e`, with `e` chosen so the row's max fits, and the result is rescaled exactly by `2^e`.
  - The operand pairing is `half × fp8_e4m3`. **Never `bfloat × fp8`.**
  - The FP32 accumulator output is BF16. This is the G2-checked path, not rows-exact.

### 9.4 Gated full attention (layers `L % 4 == 3`)
- `q, gate = split(q_proj(x))`, `k = k_proj(x)`, `v = v_proj(x)`. Then apply per-head RMSNorm to q and k, then RoPE (partial rotary dim and θ confirm@M2.0).
- `o = softmax(q·kᵀ/√256 + causal) · v` with GQA 16:2, followed by `o ← o ⊙ sigmoid(gate)` and `out = o_proj(o)`.
- **Decode** (`qw4_attn_decode`, IEEE-strict): paged split-K over 256-token pages with fixed split order. It is rows-exact for verify `R = 1..16`, and addressing is 64-bit `ulong` up to 1,048,576 tokens.
- **M2 prefill** is `qw4_attn_ref.metal` (strict). **M3 prefill** is `qw4_attn_prefill_nax.metal` (fast-math, NAX).

### 9.5 Gated DeltaNet (layers `L % 4 != 3`)
- **Projections:** `qkv = in_proj_qkv(x)`, `z = in_proj_z(x)`, `b = in_proj_b(x)`, `a = in_proj_a(x)`. Fused or split is confirm@M2.0.
- **Conv1d:** causal depthwise conv over `qkv` with kernel 4, followed by SiLU (`qw4_gdn_conv`, strict). History is a ring of `3 + 16` rows.
- **Normalization:** `q ← l2norm(q)·d_k^{-1/2}` and `k ← l2norm(k)` with eps `1e-6`. Each K-head feeds 2 V-heads.
- **Gates:**
  - decay `g = −exp(A_log) · softplus(a + dt_bias)`, which is ≤ 0
  - `α = exp(g)`
  - `β = sigmoid(b)`
- **Recurrence** per V-head, with `S ∈ ℝ^{d_v×d_k}` in FP32:
  `S_t = α_t·S_{t−1} + β_t·(v_t − α_t·S_{t−1}·k_t)·k_tᵀ`, and the output is `o_t = S_t·q_t`.
- **Output:** `o ← RMSNorm(o) ⊙ SiLU(z)`, then `out = out_proj(o)`.
- **Decode, verify and replay** use `qw4_gdn_recurrent` and `qw4_gdn_replay` (strict):
  - one shared inline `gdn_step()`
  - S tiles live in registers across the R steps of a dispatch
  - fixed reduction order
  - rows-exact `R = 1..8`, G0 against R sequential 1-row steps
- **Prefill** uses `qw4_gdn_chunk_scan` with chunked WY/UT form, `C = 64`, on the **absolute grid** (§6.6). It is strict in M2; the NAX variant (`*_prefill_nax`) comes in M3.
  - It is **not** bit-equal to sequential recurrence. G2 checks it instead.
  - Both spec modes share the same prefill, so spec parity is unaffected.

### 9.6 PLE (per-layer N-gram embeddings)
- **Index computation (CPU, exact integer):** at admission and each step, the CPU hashes the trailing n-grams of token ids into row indices `[0, 10M)`. The hash function and n-gram set are confirm@M2.0. The cost is O(tokens × n-gram orders).
- **M2 gather:** a CPU thread pool `memcpy`s the selected FP8 rows from the **unwired slab** (`host_ptr`) into a **wired double-buffered staging ring** of `R × rows/token × row_bytes`, overlapped with the previous GPU step.
  - The GPU dequantizes in `qw4_ple.metal` (strict) and injects at the confirm@M2.0 points.
  - Layer 1 applies a conv1d over the PLE stream. Its history ring is part of the slot state and the `PLE_CONV` snapshot section.
- **Determinism:** the gather is a pure copy, so it is exact.
- **M3** may test GPU-direct gather only with a residency proof.

### 9.7 MoE
- **Router:** `logits = W_r·x` in FP32, softmax over E, top-k with ties broken by lowest expert id, then renormalize top-k (`norm_topk_prob` confirm@M2.0).
- **Experts:** FP8 block-128 SwiGLU, `down(silu(gate(x)) ⊙ up(x))`, plus a shared expert scaled by `sigmoid(W_sg·x)` (confirm@M2.0).
- **Combine:** in fixed expert-slot order (rows-exact).

### 9.8 MTP (`mtp.layers.0`, M3)
- **Draft step:** `e = RMSNorm(embed(x_{t+1}))`, `h = RMSNorm(h_t)`, `u = fc([e; h])`, then one full decoder layer (gated attention + MoE), then the shared final norm and `lm_head`. This structure is confirm@M2.0.
- **Chain:** `k` steps reuse their own hidden state, with `k ≤ 3..4` set by acceptance measurements.
- **KV:** the MTP KV is paged as full-layer plane #11 whenever spec is `mtp`. Prefill populates it, and the `mtp_kv_paged` flag is salted into the fingerprint.
- **Sampled spec** is zero-bias Mode B with no softcap. **Greedy** follows §6.7.

### 9.9 Sampling & logits
- No final softcap, unless M2.0 finds one. `dyn_sampler` takes the softcap as a function constant: Inkling 30, Qwen4 0.
- Greedy breaks ties by lowest id. `T > 0` uses Philox4x32-10 and Mode B residual `norm(max(0, p − q))`.

### 9.10 Qwen4 golden reference & gates
- **`tools/eval/qwen4_reference.py`:**
  - streams one layer at a time from the FP8 safetensors
  - dequantizes exactly to FP32
  - runs the reference math in FP32 on the CPU
  - keeps peak memory at about one layer plus activations, well under the 128 GB RAM
  - emits top-20 logits per position on the `localeval accuracy` prompt set
- **G2/G3 thresholds are provisional:**
  - report-only until M2.0 measures the noise floor (FP32 reference vs BF16-activation reference)
  - proposal: G2 = 1.5× floor, G3 = 4× floor
  - final values recorded here on user approval
- **KL21** baseline is set at M2 sign-off, and any later regression blocks merge.

---

## 10. Milestones

### Milestone 1: Inkling `v0.18.0` Migration & Exact Parity Gate (repo tag `v2.0.0-m1`)

**Rule:** a pure move. No Inkling kernel, graph, threshold or default changes. Every rollback env flag (`DYNAMO_NO_V0xx_*`) keeps working.

| Step | Work | Lane / module |
|---|---|---|
| M1.1 | Scaffold the tree (§2) and CMake (§3): per-family metallib function, AIR namespacing, module helper, empty-module tolerance, ctest labels. 0 warnings on an empty build. | coordinator |
| M1.2 | Import `inkling-2-mini-dynamo` at `664c957` by file copy into the new paths (Appendix B). Record provenance in the commit message. | coordinator |
| M1.3 | Move Inkling constants and visit helpers to `dynamo::inkling2` (`inkling2_constants.hpp`). Make public headers family-free (Appendix A). Move `WeightTier`/`DraftWeightTier` into the family. | model-inkling2 |
| M1.4 | `format`: v2 structs with asserts, `decode_bundle_header` with an exact v1 path, `BundleMmap` (wired shards + unwired wrap), JSON meta. `test_format` covers v1 golden headers from real bundles, synthetic v2, overlap/alignment rejects and `offsetof`. | format |
| M1.5 | `cache`: `KVGeometrySpec`/`KVPoolGeometry::compute`, `SequenceKVState` + `FamilySlotState`, `RecurrentStateSnapshot`/codec, SSD v2 headers. The Inkling codec wraps `ring_snapshot.cpp` logic byte-for-byte. `test_cache` asserts the §6.1 table. | cache + model-inkling2 |
| M1.6 | `tokenizer`: `bpe_core` + `tiktoken_loader` split, `ChatTemplateRenderer`, `SpecialTokenIds`, Inkling template and parser moved verbatim. `test_tokenizer` covers the v0.18.0 golden ids plus the template corpus. | tokenizer |
| M1.7 | `registry` + `server`: `ModelRegistry`, `inkling2::backend()`, Qwen4 stub backend, `Engine::create` shim, `main_serve` auto-detect (§8.1) with identical Inkling defaults and messages. `test_registry` and `test_server_contract`. | registry + server |
| M1.8 | Rename `shaders/common.metal` to `shaders/inkling2/ink_common.h` and move all shaders. **Only** `#include` lines change. | model-inkling2 |
| M1.9 | Move tools to `tools/{common,packers/inkling2,eval,tests}` and get the pytest suite green. | bench-eval |

**M1 parity gates.** All must pass on the merge commit, run via `fleetq --quiet gpu,cpu`.
1. **Build:** 0 compiler and Metal warnings with `MacOSX27.2.sdk` resolved via `xcrun --sdk macosx`. The full `ctest` suite passes: the 6 migrated suites plus `test_format`, `test_registry` and `test_tokenizer`.
2. **Unit:** `tests/inkling2/test_model_forward --gpu` ALL PASS. `--test-1m` PASS:
   - `BF16 cos = 1.00000`
   - `WHT-Q4 cos ≥ 0.9985`
   - 0 non-finite values
   - `R=1 == R=4` with a 0-bit diff
3. **Cross-binary golden parity (the archival gate):**
   - `dynamo-bench golden-dump` from the **old** `v0.18.0` binary (`664c957`) and the **new** binary, on the **same unmodified v1 bundles** (`turbo-v5`, `p12`, `exl3`).
   - The comparison uses `cmp`, with **0-bit diff**, 3× per tier.
   - KL21 equals the baselines exactly: `turbo-v5 0.008687 (0/364)`, `p12 0.006295 (top1 97.68%, 0/364)` and `exl3 0.053865`.
4. **Spec parity:** `9/9` strict live `T=0` `off == dflash`.
5. **Format compatibility:** every existing Inkling bundle loads with **zero repacking**. Its `sha256` is unchanged before and after a load. Re-packing a reference tier with the moved packer is byte-identical.
6. **Contract:** `/v1/models`, `/metrics`, `/slots` and `/server_info` diff against v0.18.0 shows only the additive fields in §8.2.
7. **Speed:**
   - Interleaved process A-B-B-A runs of the old and new binary, with `macmon pipe -i 250` logged and cycle 0 dropped.
   - The median must be within ±1.0% for 128-token decode, 4K prefill, `c=16` EXL3 and 32K WHT-Q4 decode.
   - Live smoke must be within noise of `Mode B T=1 B=4 = 380.0` and `WHT-Q4 T=0 B=4 = 233.1 tok/s`.
8. **localeval:** one thermal-matched sweep on 4 tiers (cite the run and `unanimis` ids). It must be within ±2% of v0.18.0 at matched MHz, and GSM8K-25 must be `0.960`.

**Exit:** tag `v2.0.0-m1`. Then, **with explicit user sign-off**, archive the old repo. Each step is outward-facing and irreversible-ish:
- tag `archive/v0.18.0-final`
- add a README pointer to `dynamo`
- archive the GitHub repository

### Milestone 2: `Qwen4-35B-A3B-FP8` `qwen4-v0.1.0` Bit-Verified MVP

| Step | Work |
|---|---|
| M2.0 | **Freeze the contracts.** Read `config.json`, the tokenizer files, `chat_template.jinja` and the reference modeling code, and resolve every `confirm@M2.0` in §9. Build `qwen4_reference.py` and generate golden top-20 logits and tokenizer and template id dumps. Measure the G2/G3 noise floor and propose thresholds for user approval. |
| M2.1 | **Packer.** `tools/packers/qwen4/pack_qwen4.py` + `ple_pack.py` produce a v2 bundle: verbatim FP8 block-128, folded norms, unwired PLE slab, `kTensorMtpModule` MTP tensors, JSON meta, checksums. The report lists wired and unwired bytes (target ≈ 36 GB / ≈ 20 GB). A tiny synthetic Qwen4 bundle serves as the CI fixture. |
| M2.2 | **Kernels, all IEEE-strict reference first.** `qw4_fp8b128_gemv` (R=1..8), `qw4_moe_route` + expert rows, `qw4_gdn_conv`, `qw4_gdn_recurrent`/`qw4_gdn_replay`, `qw4_gdn_chunk_scan` (C=64), `qw4_attn_decode` (paged, head_dim 256, ulong), `qw4_attn_ref`, `qw4_ple`, RMSNorm/RoPE, `dyn_sampler` (softcap function constant). Each gets a G0 test in `tests/qwen4/test_qwen4_kernels.mm`. |
| M2.3 | **`Qwen4Engine final`.** Weight resolution into POD layers, monomorphic forward (§4.4), chunked prefill (2048/4096, 64-grid), batched decode B ≤ 16. Reuse `src/cache/scheduler.cpp` if the M1 audit shows it is family-agnostic; otherwise write `qwen4_scheduler.cpp`. Spec is **off**. |
| M2.4 | **Cache.** `KVGeometrySpec{10, 2, 256, 0, 0}` with BF16 KV, the Qwen4 codec (§6.3), grid capture and restore (§6.6), and SSD `.idt` v2 round-trips. |
| M2.5 | **Tokenizer, template and parser.** Both Qwen4 loaders (§7.2), with identical ids and HF parity; the ChatML template; the `<think>`/`<tool_call>` parser. |
| M2.6 | **Server.** Auto-detect a v2 bundle, then apply Qwen4 defaults, validation and memory checks (§8.1), plus contract tests. |

**M2 gates (`qwen4-v0.1.0`):**
1. **Build:** 0 warnings, and `ctest` passes for both labels.
2. **G0:**
   - FP8 block-128 `R=1..8` bitwise
   - recurrence `R=1..8` bitwise against sequential
   - conv ring truncation
   - `resume_grid_bitwise` (cold == resumed)
   - exact PLE gather
   - exact MoE routing tie-break
   - SSD snapshot round-trip bit-identical
3. **G1:** `golden-dump` 3× bit-identical, and live HTTP `T=0` determinism (N/N identical across repeats).
4. **G2/G3:** within the approved thresholds against the FP32 layer-streaming reference. **KL21** baseline recorded.
5. **Tokenizer:** 100% id parity with HF on the corpus, and template parity token-for-token.
6. **Contract:** the OpenAI and Prometheus contract (`vllm:spec_decode_*` absent because spec is off), `cached_tokens`, `max_model_len`, `prompt_logprobs`.
7. **Inkling non-regression:** M1 gate 3 (`golden-dump` 0-bit vs `v2.0.0-m1`) on the merge commit.
8. **Speed:** a baseline `localeval` speed sweep plus GSM8K-25, **report-only** with no targets. It sets the M3 targets.

### Milestone 3: Qwen4 Metal 4 NAX + Built-in MTP + 1M Context (`qwen4-v0.2.0`)

| Step | Work | Gate |
|---|---|---|
| M3.1 | NAX prefill: `qw4_fp8b128_prefill_nax` (dense + grouped MoE, `half × fp8_e4m3`, ≤ 65504 guard with exact pow-2 rescale), `qw4_gdn_chunk_prefill_nax` (same 64-grid), `qw4_attn_prefill_nax` (head_dim 256 tiles), all fast-math by file name. | G2/G3/KL21 unchanged within thresholds; `resume_grid_bitwise` still holds; paired ABBA wins logged. |
| M3.2 | MTP spec: `mtp.layers.0` drafter, paged MTP KV, commit-by-replay (§6.7), adaptive k, Mode B sampled spec, Prometheus spec counters. | G0 replay bitwise; **live `T=0` `off == mtp` N/N 0-bit**; `vllm:spec_decode_*` present only when on. |
| M3.3 | 1M context: `max_model_len = 1,048,576`, 20 GiB unwired demand-paged BF16 KV, split-K long-context decode, 64-bit audit, `--test-1m` for Qwen4 (needles at 500K and 1M), live NIAH ladder (70K → 140K → 281K → 1M). | `--test-1m` PASS with 0 non-finite and `R=1 == R=4`; live NIAH PASS with RSS logged. |
| M3.4 | Official `localeval` speed sweep (128 / 1K / 4K / 16K / 32K, `c=4`, `c=16`) + GSM8K-25, with `macmon pipe -i 250`; thermal-matched; `unanimis` ids cited. | Targets set from the M2 baseline at M3 kickoff. No invented targets. |
| M3.5 | **Optional:** BF16 → NVFP4 (AWQ+GPTQ calibrated) / EXL3 expert tiers via `tools/packers/qwen4/requant_*.py`, reusing `NVFP4_AWQ_GPTQ` / `EXL3_MCG_K*` QuantKinds. Generalize the kernels in `shaders/common` only with an Inkling bit-exact proof. Optional 2×WHT-128 KV for head_dim 256. | KL21/G3 within approved tier thresholds; Inkling `golden-dump` 0-bit. |

---

## 11. Risks & Open Questions

| Risk | Mitigation |
|---|---|
| Qwen4 details differ from lineage assumptions (PLE wiring, MTP input, norm convention, tool format). | M2.0 contract freeze blocks all kernel work. Every assumption is tagged `confirm@M2.0`. |
| The 60 MiB DeltaNet state × 16 slots inflates the wired budget. | Startup budget check (§8.1). Snapshots live in unwired, pooled `AlignedBuffer`s. |
| A cold PLE page fault on the CPU gather stalls a step. | Double-buffered staging ring overlapped with the GPU. `--prefault-unwired`. `MADV_RANDOM`. Fault-time telemetry exported as `dynamo_ple_gather_seconds`. |
| An M1 refactor accidentally changes Inkling numerics. | The cross-binary 0-bit `golden-dump` gate. Shader moves change only `#include` lines. Lanes never touch Inkling math. |
| The fast-math filename rule is applied by accident. | Kernel-prefix and filename review in `scripts/check_kernel_prefixes.sh`. New strict kernels avoid `nax`/`prefill`/`screen` in their names. |
| Orphaned v0.18.0 SSD caches waste disk. | One-time cleanup helper in `scripts/`, plus a release note. |
| The reference golden logits are too slow on the CPU. | Short accuracy prompt set. Layer-streaming lets it run overnight via `fleetq`. |

---

## Appendix A: Inkling Coupling Sites to Remove from Shared Code (M1)

| Site (v0.18.0) | Coupling | v2 resolution |
|---|---|---|
| `include/dynamo/types.hpp` | Inkling constants, visit helpers and token ids in `namespace dynamo` | Move to `src/models/inkling2/inkling2_constants.hpp` (`dynamo::inkling2`). |
| `include/dynamo/types.hpp` `WeightTier`, `DraftWeightTier` | Inkling tier enums | Family-scoped. `BundleInfo` carries raw `uint8_t`. |
| `include/dynamo/format.hpp` tensor-name catalog | Inkling names | Move to `inkling2_tensor_names.hpp`. `DynamoModelDims` stays, documented as the Inkling2 dims block. |
| `include/dynamo/kernels.hpp` | `InProjDispatch`, `AttnDecodeFusedDispatch`, ... use Inkling shapes | Move to `src/models/inkling2/kernels/inkling2_kernels.hpp`. Public file keeps `QuantWeightView` and the `dyn_*` structs. |
| `include/dynamo/kv_cache.hpp` `SequenceKVState` | SWA, conv and DSpark ring fields | Move to `InklingSlotState` (§6.2). |
| `SsdLeafTailHeader` (`swa_rows`, `dspark_ctx_rows`, `has_dspark_state`) | Inkling snapshot layout | Replace with `SsdLeafTailHeaderV2` and sections (§6.4). |
| `SsdGlobalPageHeader` `num_full_visits`, `kv_heads=8`, `head_dim=128` | Inkling geometry | Generalize the meaning, use the `model_family` slot, version 2. |
| `src/cache/cache_internal.hpp` `KVPoolGeometry::compute` (`kSlidingWindow`, `kKVDim`, `kHiddenSize`) | Inkling dims | `KVGeometrySpec` comes from the backend. SWA/conv sizes move to the Inkling codec. |
| `src/cache/cache_internal.hpp` `is_inkling_turn_boundary_token`, `find_inkling_turn_boundaries` | Inkling token ids | Use `RecurrentStateCodec::is_snapshot_boundary` and `SpecialTokenIds::turn_boundary_ids`. |
| `src/main_serve.cpp` RAM auto-size (`kNumFullVisits`, 4096/2176/2240/1728) | Inkling geometry | `KVPoolGeometry::ram_bytes_for` (§8.1). |
| `src/main_serve.cpp` HF fallback `models--thinkingmachines--Inkling-2-Mini`, DFlash2 dir discovery | Inkling paths | `ModelDefaults::tokenizer_dir_candidates`. DFlash2 discovery moves to `inkling2_backend.cpp`. |
| `JsonSchemaGrammar` mask size `kVocabSizeReal` | Inkling vocab | `tokenizer.vocab_size_real()`. |
| `TokenFeedbackSlot` sized by `kDsparkMaxDraft + 1` | DSpark constant | Generic `kMaxTokensPerStep = 8`. The layout stays 64 B. |
| `src/model/engine.cpp` `Engine::create` | Hard-wired `InklingEngine` | `ModelRegistry` → `inkling2::backend().create_engine` (§4.2). |
| `src/model/model_config.hpp` `compute_build_fingerprint` | No family salt | Family, version and layout salted (§6.4). |
| `ServerLaunchMeta::build_info = "inkling-2-mini-dynamo …"` | Inkling branding | `"dynamo v2 C++20/Metal4 (<family>)"`. |

## Appendix B: File Migration Map (`inkling-2-mini-dynamo` → `dynamo`)

| From | To |
|---|---|
| `src/metal/*` | `src/metal/*` (unchanged) |
| `src/model/weights_mmap.{hpp,mm}` | `src/format/bundle_mmap.{hpp,mm}` (generic) + `src/models/inkling2/inkling2_weights.{hpp,cpp}` |
| `src/model/model_config.hpp`, `config.cpp` | `src/models/inkling2/inkling2_config.{hpp,cpp}`; BLAKE3/XXH64 to `src/format/hash.{hpp,cpp}` |
| `src/model/engine.cpp` | `src/models/inkling2/inkling2_backend.cpp` + shim in `src/models/registry.cpp` |
| `src/model/{inkling_graph,dspark_drafter,dflash_drafter}.*`, `sampler.*` | `src/models/inkling2/` |
| `src/model/suffix_automaton.cpp` | `src/cache/suffix_automaton.cpp` (family-agnostic token-history drafter) |
| `src/kernels/{moe_dispatch,attn_dispatch}.*` | `src/models/inkling2/kernels/` |
| `src/cache/{kv_pool,radix_tree,ssd_store,scheduler}.*`, `blake3.hpp`, `kv_pool_views.hpp` | `src/cache/` (generalized) |
| `src/cache/ring_snapshot.cpp` | `src/models/inkling2/inkling2_state_codec.cpp` (+ generic `src/cache/snapshot_store.cpp`) |
| `src/tokenizer/tiktoken.cpp` | `src/tokenizer/{bpe_core,tiktoken_loader,pretok_o200k}.cpp` |
| `src/tokenizer/chat_template.cpp` | `src/tokenizer/templates/inkling2_template.cpp` |
| `src/tokenizer/reasoning_parser.cpp` | `src/tokenizer/parsers/inkling2_parser.cpp` |
| `src/tokenizer/{json_grammar.cpp,unicode_tables.hpp,tokenizer_internal.hpp}` | `src/tokenizer/` |
| `src/server/*`, `src/main_serve.cpp`, `src/main_bench.cpp` | same paths (generalized) |
| `shaders/common.metal` | `shaders/inkling2/ink_common.h` |
| `shaders/*.metal` (14 kernel files) | `shaders/inkling2/*.metal` (byte-identical except `#include`) |
| `tools/{pack_weights,p12_codec,quant_attn,nvfp4_repack,head_screen,calibrate_turbo,dspark_pack,pack_dflash}.py` | `tools/packers/inkling2/` |
| `tools/dtypes.py` | `tools/common/dtypes.py` (+ new `dynamo_format.py`) |
| `tools/{verify_golden,bench_ab}.py` | `tools/eval/` |
| `tools/tests/*` | `tools/tests/*` |
| `tests/{test_kernels_moe.mm,test_kernels_attn.mm,test_model_forward.cpp}` | `tests/inkling2/` |
| `tests/{test_metal_runtime.mm,test_cache.cpp,test_server_contract.cpp}` | `tests/` |

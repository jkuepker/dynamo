# Dynamo v2: Multi-Model Architecture Blueprint & Roadmap

- **Date:** 2026-12-04
- **Status:** Phase 0 is a proposal and is **awaiting user approval**. No implementation code exists yet.
- **Scope:** One native Metal 4 runtime (`/opt/code/dynamo`) serving two families:
  - **`Inkling2`**: migrated from `inkling-2-mini-dynamo` `v0.18.0`, `664c957`.
  - **`Qwen4`**: `Qwen4-35B-A3B-FP8`.
- **Source of truth for engineering rules:** `AGENTS.md`.
- **Source of truth for Qwen4 math:** `docs/plans/2026-12-04-qwen4-math-contracts.md`, which lands on `main` via the `phase0-qwen4-math-spec` branch merge. Every Qwen4 equation, tensor key, shape, dtype, epsilon, rounding point and byte count is verified there against:
  - all 33 HF safetensors headers (64,361 keys)
  - `config.json`
  - `modeling_qwen4_moe.py`
  - the tokenizer files

  This roadmap summarizes that contract (§9) and lists its few intentional deviations (§9.0). If the two disagree anywhere else, the contract wins.
- **Tag legend:** **⚠** marks the only remaining Qwen4 items that upstream `transformers` does not specify. These are:
  - MTP fusion, positions and head sharing
  - the multi-step MTP chain
  - the QSA top-k tie policy
  - the `reasoning_effort` system-message merge

  They are cross-checked against SGLang and `mlx-serve`, and each is closed by a recorded G2/MTP golden-logit fixture before M3 sign-off. All other numbers are verified facts, fixed requirements, or show their arithmetic.

---

## 0. Decisions at a Glance

| # | Decision | Why |
|---|----------|-----|
| D1 | Per-family `.metallib`: `inkling2.metallib` and `qwen4.metallib`. Each one is `shaders/common` AIR + family AIR. AIR outputs are namespaced per family. | Kernel-name and AIR-stem collisions become impossible. Each engine loads only its own library. |
| D2 | `ModelRegistry` uses an **explicit `switch`** over `ModelFamily` in `src/models/registry.cpp`. No static self-registration. | Self-registering objects in static archives get dead-stripped. `-Wswitch` plus the 0-warning rule forces registry coverage. |
| D3 | Virtual calls happen only at startup, request admission and step boundaries. Engines are `final`. Layer/visit/kernel loops are monomorphic. | Zero measurable hot-path overhead. Budget: < 0.01% of a step (§4.4). |
| D4 | `.dynamo` v2 keeps magic `DYNAMO01` and uses `format_version` as the discriminator. The 4096 B header and 256 B tensor descriptor stay byte-identical. v2 fields occupy only v1 reserved or padding bytes, proven by `offsetof` asserts. | 100% of existing Inkling bundles load unchanged, with no repacking. |
| D5 | Qwen4's PLE n-gram table (19.074 GiB FP8) lives in an **unwired slab**. It is `mmap`ed through a second, page-cached fd (no `F_NOCACHE`) and never added to `MTLResidencySet`. The CPU gathers rows into a wired staging ring. The 1M KV pool and the QSA compressed keys are also unwired and demand-paged. | Wired weights stay at **35.270 GiB**, or **36.119 GiB** with MTP, instead of 54.344 / 55.193 GiB. The GPU never faults on pageable memory, and hot n-gram pages stay in the macOS page cache. |
| D6 | `KVPoolGeometry` is parameterized by `KVGeometrySpec` from the backend. Recurrent state is an **opaque, sectioned `RecurrentStateSnapshot`** produced by a per-family `RecurrentStateCodec`. | `src/cache/` becomes family-agnostic, and SSD `.idt` tails carry either family. |
| D7 | Qwen4 prefix resume happens **only on the absolute 64-token DeltaNet chunk grid**. | Cold prefill and resumed prefill are bitwise identical (§6.6). |
| D8 | Qwen4 spec rollback uses **commit-by-replay**: double-buffered DeltaNet state (`gdn_state[2]`) plus a per-row replay tape of about 5.8 MiB. | Rollback works without 60 MiB × R checkpoints, and `T=0` `off == mtp` holds bit-for-bit (§6.7). |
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
│   └── qwen4/                      # qw4_bf16_gemv.metal (all dense), qw4_fp8b128_moe_gemv.metal (routed experts only),
│                                   # qw4_moe_route.metal, qw4_hc.metal, qw4_gdn_recurrent.metal, qw4_gdn_conv.metal,
│                                   # qw4_gdn_chunk_scan.metal, qw4_qsa_index.metal, qw4_attn_decode.metal, qw4_attn_ref.metal,
│                                   # qw4_ple.metal, (M3) qw4_bf16_dense_prefill_nax.metal, qw4_fp8b128_moe_prefill_nax.metal,
│                                   # qw4_gdn_chunk_prefill_nax.metal, qw4_attn_prefill_nax.metal, qw4_mtp_*.metal
├── tools/                          # OFFLINE ONLY (Python 3.11+)
│   ├── common/                     # dynamo_format.py (v1+v2 writer/reader), dtypes.py, blake3/xxh64 helpers
│   ├── packers/
│   │   ├── inkling2/               # pack_weights.py, p12_codec.py, quant_attn.py, nvfp4_repack.py, head_screen.py,
│   │   │                           # calibrate_turbo.py, dspark_pack.py, pack_dflash.py
│   │   └── qwen4/                  # pack_qwen4.py, ple_pack.py, (M3) requant_nvfp4.py / requant_exl3.py
│   ├── eval/                       # verify_golden.py, bench_ab.py, kl21.py, qwen4_reference.py (HF BF16-activation eager,
│   │   │                           # dequantized FP8 experts, layer-streaming), qwen4_tiny.py (G1 synthetic fixture)
│   │   └── golden/                 # inkling2/, qwen4/ : golden logits, tokenizer/template id dumps (generated, read-only)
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
encode_hc_init(rows, stream_);                              // X[R,4,2048] = embed_tokens(ids) repeated over 4 streams
for (uint32_t L = 0; L < kNumLayers; ++L) {                 // kNumLayers: constexpr 40
    const Qwen4LayerWeights& w = weights_.layers[L];        // POD, resolved at load
    if (L == kPleLayer) encode_ple(w.ple, rows, stream_);   // kPleLayer = 1: X += PLE(X, ids), BEFORE attn HC
    encode_hc_read(w.attn_hc, rows, stream_);               // x_in, inj = attn_hyper_connection(X)
    if (is_full_attn_layer(L)) encode_qsa_gated_attention(L, w, rows, stream_);  // direct call; HcWrite fused
    else                       encode_gated_deltanet(L, w, rows, stream_);       // direct call; HcWrite fused
    encode_hc_read(w.mlp_hc, rows, stream_);                // x_in, inj = mlp_hyper_connection(X)
    encode_moe(L, w, rows, stream_);                        // routed FP8 + shared BF16; HcWrite fused in combine
}
encode_hc_mixer(weights_.mixer, rows, stream_);             // 4 streams -> [R, 2048]; no model.norm
encode_lm_head(rows, stream_);                              // untied BF16 lm_head, FP32 logits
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
    FP8_Block128  = 11, // data F8_E4M3 [N, K]; aux F32 weight_scale_inv [N/128, K/128] (multiplicative);
                        // w[n,k] = float(fp8[n,k]) * scale_inv[n/128, k/128]   (group_size = 128)
                        // Qwen4: ROUTED MoE EXPERTS ONLY (trunk + mtp.layers.0). N % 128 == K % 128 == 0
                        // is asserted (gate/up [512,2048] -> aux [4,16]; down [2048,512] -> aux [16,4]): no tail blocks.
    FP8_Embedding = 12, // data F8_E4M3 [rows, dim]; ONE per-tensor scalar scale in scalar_scale; aux_bytes = 0
                        // E[r, d] = bf16_rne(float(fp8[r, d]) * scalar_scale); gathered, never GEMM'd
                        // Qwen4 PLE: [160,003,584, 128], scalar_scale = 0.005126953125f (BF16 0x3BA8, exact in F32)
};
```
- FP8 E4M3 is stored as `fn` (finite, max 448). Codes `0x7F`/`0xFF` (NaN) are asserted absent at pack time.
- The decode is exact: the FP8→F32 conversion is exact, followed by one F32 multiply.
- For `FP8_Embedding`, that product has at most 4 + 5 significant bits, so a single RNE to BF16 equals HF's BF16 multiply bit-for-bit.
- Every other Qwen4 tensor is `QuantKind::None` BF16. That covers:
  - all dense projections
  - routers and the shared expert and its gate
  - hyper-connections
  - PLE dense projections and MTP dense projections
  - `embed_tokens`, `lm_head` and norms
  - `A_log` and `dt_bias`

  The checkpoint's `modules_to_not_convert` has 809 entries.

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
- **Two file descriptors, two mappings.**
  - **Wired fd:** opened with `F_NOCACHE`, as in v0.18.0. It backs one read-only `mmap` of `[0, data_offset + data_bytes)`. Wired pages are pinned by the residency set, so the page cache must not hold a second copy.
  - **Unwired fd:** a second `open()` of the same file **without `F_NOCACHE`**. It backs a separate `mmap(PROT_READ, MAP_PRIVATE)` of `[unwired_data_offset, +unwired_data_bytes)`.
    - macOS's unified buffer cache then keeps hot PLE n-gram pages resident.
    - Those pages stay reclaimable under memory pressure.
    - `F_NOCACHE` on this fd would turn every gather into a cold SSD read.
- **Wired slab:**
  - Split into ≤ 24 16 KiB-aligned shards.
  - Each shard is wrapped with `wrap_mmap_readonly` and added with `add_to_residency_shard`.
  - It goes through `warmup_wire_buffer` and is committed.
  - The 160–220 ms wiring stall is absorbed at startup. Same as v0.18.0.
  - **MTP tensors** (`kTensorMtpModule`) are packed contiguously into their own trailing wired shard(s). With spec off they are never wired, so wired weights are 35.270 GiB without MTP and 36.119 GiB with it.
- **Unwired slab:**
  - Wrapped with `wrap_mmap_readonly` into separate `MetalBuffer`s so that `BufferView` addressing and `host_ptr` stay uniform.
  - **Never** passed to `add_to_residency_shard`, never warmed, never counted against `wired_budget_bytes()`.
  - The kernel pages it on demand: `madvise(MADV_RANDOM)` by default, with an optional `--prefault-unwired`.
  - In M2 and M3 it is accessed **only via `host_ptr` on the CPU** (§9.7). GPU-direct gathers would need a residency proof, and are out of scope.
- **Generic loader vs family resolution:**
  - `BundleMmap` exposes `find_tensor(name)` → `{desc, BufferView data, BufferView aux, bool unwired}`.
  - Family weight resolution (`inkling2_weights.cpp`, `qwen4_weights.cpp`) builds POD layer structs from it at load.
- **Budget (Qwen4, exact from the safetensors headers; contract §1.4):**
  - Wired weights are **37,870,823,962 B = 35.270 GiB**. With MTP that becomes 38,782,963,738 B = 36.119 GiB.
  - The unwired PLE table is **20,480,458,752 B = 19.074 GiB**: 128 shards × 1,250,028 rows × 128 B.
  - Wired stays well under the M5 Max limit (`recommendedMaxWorkingSetSize = 107.52 GiB`).
  - The 1M unwired KV + QSA pool (20.625 GiB, plus 2.0625 GiB with MTP) and the page cache fit beside it. The worst case is ≈ 78.4 GiB total at 1M with MTP (§9.1).

### 5.7 JSON metadata (v2, structured; v1 optional/unchanged)
```json
{
  "schema": "dynamo.bundle/v2",
  "family": "qwen4",
  "family_config_version": 1,
  "source": {"hf_repo": "Qwen/Qwen4-35B-A3B-FP8", "revision": "<sha>"},
  "served_model_name": "qwen4-35b-a3b",
  "tokenizer": {"kind": "qwen4_tiktoken", "vocab_size": 248320,
                "bos_id": 248044, "eos_id": 248044, "im_end_id": 248046},
  "dims": { "...": "family-specific, parsed into qwen4::Qwen4Dims (§9.1)" },
  "quant": {"dense": "bf16", "routed_moe": "fp8_block128", "mtp_routed_moe": "fp8_block128",
            "ple_ngram": "fp8_embedding", "ple_scale": 0.005126953125,
            "norms": "bf16_raw_w", "a_log_dt_bias": "bf16"},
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
  - writes routed-expert `FP8_Block128` weights verbatim, with no requantization
  - writes every other tensor as BF16 verbatim, including dense projections, routers, shared experts, HC and MTP dense
  - repacks the 128 PLE shards into one contiguous `FP8_Embedding` tensor `[160,003,584, 128]` with `kTensorUnwired` and `scalar_scale = 0.005126953125f`. It asserts `weight_scale == 0x3BA8` and that the I64 hash buffers equal the compile-time constants.
  - marks MTP tensors `kTensorMtpModule` and places them in trailing wired shard(s) (§5.6)
  - **never folds** the `(1 + w)` norm convention into BF16. Norm weights are stored as raw BF16 `w`, and kernels add `1.0f` in FP32 (§9.2).
  - skips `model.visual.*`: 333 tensors, text-only
  - writes `xxh64` checksums and the BLAKE3 `model_fp`

---

## 6. Unified Cache & Recurrent/Ring State Snapshots (`src/cache/`)

### 6.1 Geometry
```cpp
struct KVGeometrySpec {            // supplied by ModelBackend::kv_geometry_spec
    uint32_t num_full_layers;      // paged full-attention KV planes: Inkling2 8 (full *visits* {5,11,17,23,29,35,41,47}),
                                   // Qwen4 10 (+1 when MTP KV is paged, §9.9)
    uint32_t num_kv_heads;         // Inkling2 8   | Qwen4 2
    uint32_t head_dim;             // Inkling2 128 | Qwen4 256
    uint32_t sink_anchor_tokens;   // Inkling2 4 (quantized KV only) | Qwen4 0
    uint32_t hot_tail_tokens;      // Inkling2 64 (quantized KV only) | Qwen4 0
    uint32_t index_key_dim;        // Inkling2 0 | Qwen4 128: QSA compressed-key row (BF16), one per group
    uint32_t index_compress_ratio; // Inkling2 0 | Qwen4 4: tokens per compressed group (page_tokens % ratio == 0)
};

struct KVPoolGeometry {
    KVGeometrySpec spec{};
    KVDtype  kv_dtype          = KVDtype::BF16;
    uint32_t page_tokens       = 256;  // 1:1 with SSD global pages (.ips)
    uint64_t layer_token_bytes = 0;    // K+V (+scales) (+ index_key_dim*2/index_compress_ratio) per token per full layer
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
- **QSA compressed keys (Qwen4):** one BF16 `k̂_g [128]` per completed 4-token group per full layer. That is `128 × 2 B / 4 = 64 B` per layer·token, or 640 B/tok over 10 layers.
  - Keys are stored in the same 256-token pages as K/V: 64 groups × 128 × 2 B = 16 KiB per layer·page.
  - A Qwen4 page is therefore 5,406,720 B = 330 × 16 KiB, which stays SSD-aligned.
  - The uncompressed 4-row tail of the current group lives in `Qwen4SlotState` (§6.2), not in pages.

| Family / dtype | E | B / layer·tok | B / tok | Page (256 tok) | 1,048,576 tok |
|---|---|---|---|---|---|
| Inkling2 BF16 (8×8×128) | 1024 | 4,096 | 32,768 | 8 MiB | **32.00 GiB** |
| Inkling2 Q8_B32 | 1024 | 2,176 | 17,408 | 4.25 MiB | 17.00 GiB |
| Inkling2 WHT-Q8 | 1024 | 2,240 | 17,920 | 4.375 MiB | 17.50 GiB |
| Inkling2 WHT-Q4 | 1024 | 1,728 | 13,824 | 3.375 MiB | **13.50 GiB** |
| **Qwen4 BF16 KV (10×2×256)** | 512 | 2,048 | **20,480 = 20 KiB** | 5 MiB | **20.00 GiB** |
| **Qwen4 + QSA compressed keys (10 × 128 / 4)** | 512 | 2,048 + 64 = 2,112 | 21,120 | 5.156 MiB | 20.00 + **0.625** = **20.625 GiB** |
| Qwen4 + paged MTP KV + MTP QSA keys (11 layers) | 512 | 2,112 | 23,232 | 5.672 MiB | 22.00 + 0.6875 = **22.6875 GiB** |

MTP adds 2,048 B (KV) + 64 B (QSA) = 2,112 B/tok, which is 2.00 + 0.0625 GiB at 1M.

- The Inkling rows reproduce v0.18.0 exactly:
  - `main_serve.cpp` constants 4096/2176/2240/1728 B per visit-token.
  - STATE values: 13.50 GiB for 1M WHT-Q4 and 32.00 GiB for 1M BF16.
- `test_cache` asserts these numbers, so the generalization cannot drift.
- The 1M pool, including the QSA compressed keys, is **unwired and demand-paged** via `alloc_unwired_shared`. It is never counted against the wired budget. Wired GPU residency therefore stays at the weights: ≈ 35.27 GiB, or ≈ 36.12 GiB with MTP. Per-slot state and arenas come on top (§8.1).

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
- **Qwen4** (`Qwen4SlotState final`) holds. Exact shapes are in contract §1.5:
  - `gdn_state[2]`: ping-pong FP32 `[30, 32, 128, 128]` (`[layer, v_head, d_k, d_v]`), 60 MiB each
  - `gdn_conv_ring`: 30 × (3 + 16 margin) × 8192 BF16. It holds the last `K−1 = 3` **pre-conv** `mixed_qkv` rows.
  - `ple_conv_ring`: (9 + 16 margin) × 8192 BF16
    - The committed window is `[9, 8192]` BF16 = **147,456 B**: the last `(K−1)·dilation = 3·3 = 9` rows of `gated_value_normed`.
    - The dilation-3 conv reads lags 0, 3, 6 and 9.
  - `ple_ngram_ctx`: `I32[2]`, the last 2 committed token ids, which form the 3-gram context.
    - It is initialized to `[248044, 248044]`.
    - Segments reset **only** on `eos_token_id = 248044` (`<|endoftext|>`), never on `<|im_end|>` (248046). Chat turn boundaries therefore do not reset n-grams.
  - `qsa_tail`: `[10, 4, 128 + 64 + 64]` BF16 = 20 KiB, plus a ring margin of ≥ 8 rows. It holds raw indexer `k` rows and their cos/sin for the current incomplete 4-token group.
  - `replay_tape` (§6.7): about 5.8 MiB at `R ≤ 8`
  - MTP cursors, MTP `qsa_tail` (`[1, 4, 256]` BF16) and the MTP stream-carry row (`X'` `[4·2048]` BF16)
  - QSA compressed keys live in the paged pool (§6.1), not here.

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
| Qwen4 | `GDN_STATE` | FP32 `[30, 32, 128, 128]` (`[layer, v_head, d_k, d_v]`) = 30 × 2 MiB | **60 MiB** |
| Qwen4 | `GDN_CONV` | BF16 `[30, 3, 8192]`: last 3 pre-conv `mixed_qkv` rows | 1,474,560 B (1.41 MiB) |
| Qwen4 | `PLE_CONV` | Layer-1 PLE dilation-3 conv history, BF16 `[9, 8192]` (`(K−1)·dilation = 9` rows of `gated_value_normed`), **plus** `ple_ngram_ctx` `I32[2]` | 147,456 + 8 B |
| Qwen4 | `QSA_TAIL` | BF16 `[10, 4, 256]`: raw indexer `k` + cos/sin of the incomplete group. It is empty at 64-grid captures, but kept for generality. | ≤ 20 KiB |
| Qwen4 | `PARTIAL_KV` | rows `[floor256(N) .. N)` of the 10 full layers: BF16 K/V **plus** the QSA compressed keys of the completed groups | ≤ 5.16 MiB |
| Qwen4 | `MTP_KV` (optional) | partial-page rows of the paged MTP KV and QSA-key plane, plus the MTP `QSA_TAIL` | ≤ 0.52 MiB |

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
- **Capture** happens at `Ns = floor64(prompt_len)`, while the prefill passes that boundary. The state at a chunk boundary is materialized by the chunked algorithm anyway. Capture is an in-encoder blit of 60 MiB, about 0.15 ms at ~400 GB/s. It also copies the conv history, the PLE conv history and `ple_ngram_ctx`, the QSA tail, and the partial-page KV and QSA keys. Since 64 % 4 == 0, QSA groups align with the grid.
- **Restore** happens at `resume = Ns`, never anything else, so `max_resume_backoff = 0`. The suffix `[Ns, prompt_len)` re-runs on the same grid. **Cold == resumed, bitwise.** G0 test `qwen4/test_qwen4_state.cpp: resume_grid_bitwise`.
- Turn boundaries (`<|im_end|>`, `<|im_start|>`) are snapshot candidates, floored to the grid.

### 6.7 Qwen4 speculative rollback: commit-by-replay (needed for MTP, M3)
- Verify passes have `R = 1 + k ≤ kMaxTokensPerStep = 8` rows: at most 7 MTP drafts plus the anchor (4 + 1 by default).
- Full-attention KV and the MTP KV use the existing `open_verify` / `commit_open` / `truncate` paths. These are O(1) length cursors.
- Conv1d histories are rings with `kRingMargin = 16`, so truncation is O(1). That covers the GDN conv and the PLE dilation-3 conv (9 lag rows + 16 margin).
- **QSA state:**
  - Compressed group keys `k̂_g` are a pure function of their 4 raw keys and the group-start position, so a length cursor truncates them in O(1).
  - A group can complete on a rejected verify row. The raw-key `qsa_tail` is therefore a ring with ≥ 8 rows of margin, and truncation rewinds it.
  - The MTP QSA cache follows the same rules.
- **`ple_ngram_ctx`** is re-derived from the last 2 committed token ids at commit. No rollback is needed.
- **DeltaNet state cannot be truncated.** The mechanism:
  1. A verify pass over `R = 1 + k` rows reads committed `S_c = gdn_state[cur]`. It **never writes** `S_c`.
  2. It writes the final state after all `R` rows to `gdn_state[cur ^ 1]`.
  3. It appends each row's state-update inputs to `replay_tape`: post-conv, L2-normalized `k̂` (16×128 FP32), `v̂` (32×128 FP32), `g` and `β` (32 + 32 FP32).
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
    int32_t think_begin = -1, think_end = -1;      // Qwen4 <think> 248068, </think> 248069
    int32_t tool_call_begin = -1, tool_call_end = -1;  // Qwen4 <tool_call> 248058, </tool_call> 248059
    std::vector<int32_t> turn_boundary_ids;        // fed to RecurrentStateCodec
};

struct TokenizerLoadSpec { TokenizerKind kind; std::string dir; };

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    static Status load(const TokenizerLoadSpec& spec, std::unique_ptr<Tokenizer>* out);
    virtual TokenizerKind          kind() const noexcept = 0;
    virtual uint32_t               vocab_size_real() const noexcept = 0;   // 200058 | 248320 (248,044 BPE + 276 special/reserved)
    virtual const SpecialTokenIds& special_ids() const noexcept = 0;
    virtual int32_t eos_token_id() const noexcept = 0;                    // kept for v0.18.0 call sites
    virtual int32_t pad_token_id() const noexcept = 0;
    // allow_special=false == tiktoken encode_ordinary: special-token LITERALS in the text are plain BPE.
    virtual Status  encode(std::string_view text, bool allow_special, std::vector<int32_t>* out) const = 0;
    virtual std::string decode(const int32_t* ids, size_t n, bool skip_special = false) const = 0;
    virtual std::string token_piece(int32_t id) const = 0;
    virtual std::optional<int32_t> special_token_id(std::string_view literal) const = 0;
};

struct ChatRenderOptions {                         // superset of v0.18.0
    std::optional<std::string> reasoning_effort_str;   // Inkling effort map
    std::optional<double>      reasoning_effort_num;
    std::optional<bool>        enable_thinking;        // Qwen4: (None, None) effort => "high"; false == "off"
                                                       // Qwen4 also reads reasoning_effort_str (off|low|medium|high|...)
    bool                       add_generation_prompt = true;  // Inkling template ignores (emits none)
    std::vector<ToolDeclaration> tools;
};

class ChatTemplateRenderer {
public:
    virtual ~ChatTemplateRenderer() = default;
    virtual Status render(const std::vector<ChatMessage>&, const ChatRenderOptions&, std::string* out) const = 0;
    // Injection-safe, segment-level: control segments (framing specials) emitted as ids; data segments
    // (user/tool/model text) encoded independently with encode_ordinary (allow_special=false); no cross-segment merges.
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
| `Qwen4Tiktoken` (**canonical**) | `tiktoken.model` (248,044 BPE ranks, 4,579,414 B) + 276 specials/reserved from `tokenizer_config.json` (`added_tokens_decoder` 248044..248076, `<\|reserved_token_N\|>` 248077..248319) | **248,320** (hard-asserted) | Qwen pre-tokenizer regex (single-digit `\p{N}`, letters include `\p{M}`; contract §9.1); `bos = eos = pad = 248044`, no BOS prepended; `im_end = 248046`; stop ids `{248046, 248044}`. |
| `Qwen4HfTokenizerJson` (compatibility only) | `tokenizer-compat/tokenizer.json` | **248,320** | Byte-level BPE from `model.vocab` + `merges`; `added_tokens` as specials; `pre_tokenizer` regex hand-compiled. |

- **Shared core.** `bpe_core.{hpp,cpp}` provides the inline-key rank-merge BPE (v0.15 path, ~100 Mtok/s) and Unicode tables. Pre-tokenizers are hand-written matchers (`pretok_o200k.cpp`, `pretok_qwen.cpp`) with no regex engine in the hot path.
- **Special-literal semantics differ between the Qwen4 loaders:**
  - `tiktoken.model`, via `encoding_qwen4.py` (`disallowed_special=()`), encodes a literal special string inside user content as plain BPE. For example, `"<think>"` in user text becomes `' <' 'think' '>'`.
  - `tokenizer-compat/tokenizer.json` splits added tokens out of raw text unless `split_special_tokens` or segment-level encoding is enforced.
  - Dynamo therefore always encodes **per segment** in `ChatTemplateRenderer::encode_chat`:
    - Control segments are emitted as ids.
    - Data segments go through `encode_ordinary`, i.e. `encode(…, allow_special = false)`.

    This preserves `tiktoken.model` behaviour for both loaders.
- **Qwen4 dual-loader invariant, scoped to `encode_ordinary` on normal text:** both loaders must produce identical id sequences on the corpus when special literals are not split out.
  - Chat-level ids must match `encoding_qwen4.py` / `Qwen4ChatEncoder` golden dumps in `tools/eval/golden/qwen4/`, token for token.
  - That includes the README id dump: `24342 286 4879 369 716 310 1496 13`.
  - `test_tokenizer` checks both. It also checks data-vs-control `<think>` encoding.

### 7.3 Templates (`src/tokenizer/templates/`)
- **`inkling2_template.cpp`** is the v0.18.0 `chat_template.cpp`, moved verbatim. It covers:
  - the effort map `{none:0.0, minimal:0.1, low:0.2, medium:0.7, high:0.9, xhigh:0.99, max:0.99}` with default 0.9
  - the Python float repr
  - sorted compact JSON for tools
  - no generation prompt
- **`qwen4_template.cpp`** follows ChatML, as specified in contract §9.4. Its reference is `encoding_qwen4.py` (`Qwen4ChatEncoder`), not the compat Jinja template. Byte-exact fixtures come from running the reference encoder offline.
  - **system:** `<|im_start|>system\n{content}[\n\n{tools block}]<|im_end|>\n`. `developer` maps to `system`.
    - If tools exist and there is no system message, an empty system turn is synthesized.
  - **user:** `<|im_start|>user\n{content}<|im_end|>\n`
  - **Tool results:** `<|im_start|>tool\n{content}\n<|im_end|>\n`. There is **no** `<tool_response>` wrapper; ids 248066/248067 exist but are not rendered.
  - **Assistant history:** one **tight** think block, `<|im_start|>assistant\n<think>{reasoning_content}</think>{content}{tool_calls…}<|im_end|>\n`.
    - There are no newlines inside or after `<think>…</think>`.
    - Empty reasoning renders as `<think></think>`.
    - `preserve_thinking = true` by default.
    - `reasoning` is an alias for `reasoning_content`.
  - **Tool calls** use XML tags:
    `<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n…</function>\n</tool_call>`.
    - The tools block lists `json.dumps(tool, ensure_ascii=False)` lines inside `<tools>…</tools>`.
  - **Generation prompt:**
    - thinking on: `<|im_start|>assistant\n<think>`, with **no** trailing newline. `out_starts_in_reasoning = true`.
    - thinking off: `<|im_start|>assistant\n<think></think>`, with `out_starts_in_reasoning = false`.
  - **`reasoning_effort`:**
    - It is resolved by `THINKING_MAPPING[(enable_thinking, reasoning_effort)]`.
    - `(None, None)` maps to `"high"`, and `enable_thinking = false` is equivalent to `"off"`. Conflicting combinations are rejected.
    - A system message `"Reasoning effort is set to {effort}."` is injected at index 0.
    - ⚠ The merge-vs-separate-turn behaviour when the user also supplies a system message is pinned with `Qwen4ChatEncoder` fixtures at M2.5.

### 7.4 Reasoning / tool parsers (`src/tokenizer/parsers/`)
- **Inkling** (v0.18.0 verbatim) maps:
  - `<|content_thinking|>` → `Reasoning`
  - `<|content_text|>` → `Content`
  - `<|content_invoke_tool_json|>` → `ToolCall`
  - `<|end_message|>` closes a block.
- **Qwen4** maps:
  - `<think>…</think>` → `Reasoning`, with initial state taken from `starts_in_reasoning`. The prompt prefills `<think>`, so the stream starts in REASONING and `248069` switches to CONTENT.
  - `<tool_call>…</tool_call>` (`248058`…`248059`) → `ToolCall`, in the XML form only.
    - The body must match `<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n`.
    - Parameters match `<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>`.
    - Values are kept as raw strings. Schema-typed conversion is the caller's job.
    - Multiple tool calls may follow each other.
  - `<|im_end|>` (`248046`) ends the turn. Missing close tags count as incomplete: held back while streaming, and an error on finish.
  - Everything else → `Content`.
  - Boundaries are decided **by id, never by re-encoded text** (contract §9.5).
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
   - Qwen4 at 1,048,576 tokens is 4,096 pages × 5.156 MiB = **20.625 GiB**: 20.00 GiB BF16 KV plus 0.625 GiB QSA compressed keys. With MTP it is 22.6875 GiB (+2.00 KV, +0.0625 QSA). All of it is unwired. Inkling reproduces 13.50 / 32.00 GiB.
   - **Wired budget check:** `wired weight shards (35.270 GiB, or 36.119 with MTP) + arena + max_num_seqs × per-slot wired state ≤ wired_budget_bytes()`.
     - Qwen4 per-slot wired state is about 135 MiB:
       - GDN `2 × 60 MiB`
       - tape 5.8 MiB
       - GDN conv ring 8.9 MiB
       - PLE conv ring 0.4 MiB
       - QSA tail 20 KiB

       At 16 slots that is about 2.1 GiB.
     - The PLE staging ring is `[kMaxTokensPerStep × max_num_seqs, 2048]` BF16.
     - On failure, print an actionable message: lower `--max-num-seqs` or raise `iogpu.wired_limit_mb`.
   - **Unwired budget (informative):** the KV/QSA pool plus PLE page cache (≤ 19.074 GiB, reclaimable). Worst case at 1M with MTP is ≈ 36.12 + 22.69 + 19.07 + state/scratch ≈ **78.4 GiB**.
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

**Authoritative source:** `docs/plans/2026-12-04-qwen4-math-contracts.md`. It lands via the `phase0-qwen4-math-spec` merge and is cited below as "contract §N".
- Every value in this section is **verified** against:
  - all 33 `model-000NN-of-00033.safetensors` headers (64,361 keys, `total_size = 60,156,564,986` B)
  - `config.json` (`transformers 5.26.0.dev0`)
  - `transformers@main` `modeling_qwen4_moe.py`
  - `finegrained_fp8.py`
  - the tokenizer files
- This section is a summary. Kernel engineers implement from the contract, which pins every rounding point, NAX rule and G0 tolerance.
- **⚠** marks the only items upstream `transformers` does not specify: MTP fusion, positions and head sharing; the multi-step chain; the QSA tie policy; and the `reasoning_effort` system-message merge. They are cross-verified against SGLang (`qwen4_exp_mtp.py`) and `mlx-serve`, and closed by recorded G2/MTP golden fixtures before M3 sign-off.

### 9.0 Intentional deviations from the contract (this roadmap wins)

| Topic | Contract text | Roadmap decision | Reason |
|---|---|---|---|
| Rows-exact row count | `R = 1..16`, G0 `R ∈ {1,2,3,4,5,8,16}` | **`R = 1..8`** (`kMaxTokensPerStep = 8`), G0 `R ∈ {1,2,3,4,5,8}`. Decode/verify ≤ 8 rows use SIMT rows-exact kernels; > 8 rows is prefill. | One step-size constant shared with `TokenFeedbackSlot` (Appendix A). MTP `K ≤ 7` drafts + 1 anchor fits. |
| Golden fixture path | `reference-impl/golden/qwen4/` | **`tools/eval/golden/qwen4/`** (and `tools/eval/golden/inkling2/`) | Matches the §2 tree and the `bench-eval` lane ownership. |
| KV + QSA residency | §1.6 counts KV/QSA in the "wired total" column | **Unwired, demand-paged** (`alloc_unwired_shared`). Wired = weights (35.270 / 36.119 GiB) + per-slot state + arena. | Same rule as Inkling's 1M pool. Wired residency does not scale with context. |

Inkling's migrated `R = 12` tree-verify pass (`AGENTS.md` §5) is an **Inkling-only exception**. It is v0.18.0 behaviour moved verbatim, and the Qwen4 rule above does not apply to it.

### 9.1 Dimensions (`src/models/qwen4/qwen4_config.hpp`, parsed from bundle JSON; contract §1)

| Field | Value | Note |
|---|---|---|
| `hidden_size` `D` | 2048 | |
| `num_layers` | 40 = 30 `linear_attention` (GDN) + 10 `full_attention` | full at `L % 4 == 3` (3, 7, …, 39) |
| `vocab_size` | 248,320 = 248,044 BPE + 276 special/reserved | `lm_head` **untied** (`tie_word_embeddings = false`) |
| Full attention | `H_q = 16`, `H_kv = 2`, `head_dim = 256` (GQA 8) | partial interleaved mRoPE-64, `rope_theta = 1e7`, text-only, so standard 1-D RoPE |
| GDN | `H_qk = 16`, `H_v = 32`, `d_k = d_v = 128`, conv `K = 4` | `conv_dim = 2·16·128 + 32·128 = 8192`; state `30 × 32×128×128 × 4 B = 60 MiB` |
| GDN output gate | `output_gate_type = "sigmoid"` | **not** SiLU. The class default falls back to `silu`, so the config value must be read. |
| MoE | `E = 256`, top-8, `I = 512`, shared expert `I_s = 512` + `shared_expert_gate`, `norm_topk_prob = true` | |
| Hyper-connections | `hc_count = 4`, `hc_lowrank = 256` | 4-stream residual `[R, 4, 2048]` (§9.3) |
| QSA indexer | `indexer_n_heads = 4`, `indexer_num_kv_heads = 1`, `indexer_head_dim = 128`, `compress_ratio = 4`, `indexer_budget = 2048` | §9.5 |
| PLE | `ple_layer_ids = [2]` (1-indexed), so `layers.1.ple`; `ngram_size = 3`, 16 heads (8 bigram + 8 trigram) × 128 dims, `ple_conv_kernel_size = 4` with dilation 3 | table `[160,003,584, 128]` FP8 = 19.074 GiB (§9.7) |
| MTP | 1 layer `mtp.layers.0` (`full_attention` + QSA + MoE), 1,565 tensors, 912,139,776 B | §9.9 |
| Special ids | `bos = eos = pad = 248044` (`<\|endoftext\|>`), `im_end = 248046` | gen-config stop ids `[248046, 248044]` |
| `rms_norm_eps`, `max_position_embeddings` | `1e-6`, 1,048,576 | |
| Final logit softcap / `model.norm` | **none** / **absent** | the 4→1 `hyper_connection_mixer` is the final collapse |

**Exact memory (contract §1.4–1.6):**
- Wired text trunk: **35.270 GiB**. That is routed experts FP8 30.007 + GDN 1.884 + `embed_tokens` 0.947 + `lm_head` 0.947 + HC 0.639 + attention/QSA 0.532 + shared/router 0.274 + PLE dense 0.039.
- With MTP: **36.119 GiB**.
- Unwired PLE table: 19.074 GiB.
- Per-token KV: 20,480 B. QSA keys: 640 B (§6.1).
- Worst case at 1M with MTP: ≈ 78.4 GiB total, of which ≤ 19.07 is reclaimable page cache.
- Batch-1 decode weight traffic is ≈ 5.25 GiB/token, a 9.18 ms floor at 614 GB/s.
- At 1M the **QSA indexer key scan**, not attention, dominates long-context decode: 640 MiB/token vs ≈ 40 MiB of sparse KV.

### 9.2 Norms (contract §2)
There are two conventions, both verified from sampled checkpoint values. All norms use `eps = 1e-6` with FP32 statistics.
- **`Qwen4MoeTextRMSNorm`: zero-centered `(1 + w)`.**
  - Formula: `y = rA(float(x) · rsqrt(mean(x²) + 1e-6) · (1.0f + float(w)))`, with **one** rounding at the end.
  - Upstream forms `1.0 + self.weight.float()` in **FP32**.
  - **The packer never folds `1 + w` into BF16.** That would lose mantissa bits whenever `|w| ≪ 1`; for example, `1 + 0.0775…` is not BF16-exact.
  - The bundle stores raw BF16 `w`, and kernels compute `(1.0f + float(w))` in FP32. A packer may instead emit a pre-folded **FP32** weight; never a BF16 one.
  - Instances:
    - `q_norm` / `k_norm` (256, per head)
    - QSA `q_layernorm` / `k_layernorm` (128)
    - HC `hc_norm` (8192, **grouped** per 2048-wide stream)
    - PLE `norm_{key,query,conv}` (8192, grouped)
    - `mtp.pre_fc_norm_embedding` (2048)
    - `mtp.pre_fc_norm_hidden` (8192, **ungrouped**: one RMS over all 8192)
- **`Qwen4MoeTextRMSNormGated` (GDN `linear_attn.norm`, `[128]` shared by heads): plain `w`, sigmoid gate.** It has three BF16 rounding points, all reproduced in G0 parity mode:
  ```
  n = rA(float(o) · rsqrt(mean_d(o²) + 1e-6));   m = rA(float(w) · float(n));   y = rA(float(m) · sigmoid(float(z)))
  ```
  - That is `(w · rsqrt(mean(o²) + eps) · o) · sigmoid(z)`: norm, then weight, then gate.
  - There is **no** `1 + w` offset.
  - The gate is **sigmoid**, because `config.json` `output_gate_type = "sigmoid"`. It is not SiLU.
- There is **no** `input_layernorm`, `post_attention_layernorm` or `model.norm`. The HC `hc_norm`s and the final `hyper_connection_mixer` replace them.

### 9.3 4-stream Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`; contract §3)
- **Stream state:**
  - The residual is `X ∈ BF16[R, 4, 2048]`. It is initialized by **repeating `embed_tokens(ids)` across all 4 streams** (bit copies).
  - Its wired footprint is per-row activation only. It is not slot state.
- **Per sublayer**, each decoder layer has an `attn_hyper_connection` and an `mlp_hyper_connection`, both `Qwen4MoeTextGatedResidual`. Each holds:
  - `hc_norm [8192]`
  - `input_mix_weight_down [256, 8192]`
  - `input_mix_weight_up [8192, 256]`
  - `block_inject_weight [4, 8192]`
- **Read (`HcRead`):**
  - `N = hc_norm(X)`, grouped `(1 + w)` per stream
  - `M = sigmoid(W_up · silu((W_dn · N) / 4))`
  - `x_in = mean_s(M_s ⊙ N_s)`, an FP32 sum over `s = 0..3` in ascending order, rounded once
  - `inj_s = 2 · sigmoid((W_inj,s · N) / 4)`
- **Write (`HcWrite`):** `X_s ← rA(X_s + rA(y ⊙ inj_s))` for every stream. It is fused into the `out_proj`/`o_proj` epilogue and the MoE combine. Streams mix only on read.
- **Layer order:**
  1. `[L == 1: X ← X + PLE(X)]`
  2. `attn_HC` read → GDN or attention → write
  3. `mlp_HC` read → MoE → write
- **Final:** `model.hyper_connection_mixer` (`hc_norm`, `input_mix_weight_down`, `input_mix_weight_up`; no inject) collapses 4 streams → `h [R, 2048]`. Then `logits = lm_head · h` in FP32, with no final norm.
  - The **pre-mixer** `X_39` is the MTP input (§9.9).
- **Kernel (`qw4_hc.metal`, strict):** one `HcRead` launch per sublayer for `R ≤ 8`. It runs a grouped RMS across 4 simdgroups, then the `W_dn`/`W_inj` GEMVs sharing the `N` read, then `W_up`, then the mix.

### 9.4 Dense BF16 vs FP8 tensor split & GEMM kernels (contract §0.5, §1.2, §7)
- **Only two tensor classes are FP8:**
  - **routed MoE experts** (`mlp.experts.{e}.{gate,up,down}_proj` in the 40 trunk layers + `mtp.layers.0`): `FP8_Block128` E4M3, with `weight_scale_inv` F32 `128×128` blocks that are **multiplicative** and have no tail blocks
  - the **PLE n-gram table** (`FP8_Embedding`)
- **Everything else is BF16**, per `modules_to_not_convert` (809 entries). That covers:
  - GDN `in_proj_{qkv,z,a,b}` / `out_proj`
  - full-attention `q/k/v/o_proj`
  - QSA `index_qk_proj`
  - all HC weights
  - `shared_expert` and `shared_expert_gate`
  - routers `mlp.gate`
  - PLE `key_proj` / `value_proj`
  - MTP `fc_embedding` / `fc_hidden` and the MTP dense layer weights
  - `embed_tokens` and `lm_head`
  - norms, `conv1d`, and `A_log` / `dt_bias` (BF16 in the checkpoint, promoted to FP32 at load or in-kernel)
- **Decode / verify (`R ≤ 8`, IEEE-strict, rows-exact):**
  - `qw4_bf16_gemv` covers every dense projection: BF16 × BF16 → FP32 accumulate in a fixed simd-shuffle order.
  - `qw4_fp8b128_moe_gemv` covers routed experts:
    - `y[n] = Σ_kblk S[n/128, kblk] · Σ_{k∈kblk} float(e4m3[n,k]) · float(x[k])`
    - each 128-wide K block is accumulated in FP32, then scaled
    - blocks are summed in ascending order
- **M3 NAX prefill (`T > 8`, fast-math by file name):**
  - **`qw4_bf16_dense_prefill_nax`:** `matmul2d<bfloat, bfloat, float>` for all dense BF16 projections. It needs no `half` cast and no range guard.
  - **`qw4_fp8b128_moe_prefill_nax`:** grouped MoE GEMM, and the **only** FP8 NAX kernel.
    - **Path A:** `matmul2d<half, metal_fp8_e4m3_format, float>`, with a `bfloat→half` activation cast under a per-tile `amax ≤ 65504` guard. The guard is mandatory on the down-proj input.
    - **Path B (exact fallback):** raw E4M3 decoded to `threadgroup bfloat`, then `matmul2d<bfloat, bfloat, float>`.
    - Both paths use `tilek = 128` and apply `weight_scale_inv` to the FP32 `cooperative_tensor` partial per K block. The scale is **never** folded into a `half`/`bfloat` tile.
    - **Never** `bfloat × fp8`, and **never** NAX `float × float` (TF32).

### 9.5 Gated full attention + Sparse QSA Indexer (layers `L % 4 == 3`; contract §6)
- **Projections:**
  - `QG = q_proj(x)` is viewed `[16, 512]` and is **per-head interleaved**: `q_h = QG[h, 0:256]`, `gate_h = QG[h, 256:512]`.
  - `k`, `v` are `[2, 256]`.
  - `q_norm` and `k_norm` are `(1 + w)` over 256. `v` has no norm.
- **RoPE:**
  - Partial interleaved mRoPE on dims 0..63 (NeoX pairs `(d, d+32)`), with `θ = 1e7`.
  - Text-only, so `pos_T = pos_H = pos_W`.
  - `θ_i = float(p) · inv_freq[i]` is a single FP32 multiply. `cos`/`sin` are rounded to BF16.
- **Core:**
  - `s_j = q_h · k_j / 16` over the visible set `𝒱(t)` chosen by the indexer. Online FP32 softmax, GQA `h → ⌊h/8⌋`.
  - `a = rA(o_h ⊙ rA(sigmoid(gate_h)))`, then `out = o_proj(a)` with HcWrite fused.
- **`Qwen4MoeTextQSAIndexer`** (`indexer_n_heads = 4`, `indexer_num_kv_heads = 1`, `indexer_head_dim = 128`, `compress_ratio = 4`, `indexer_budget = 2048`):
  - `QK = index_qk_proj(x) [640]`, split into `q [4, 128]` and `k [128]`.
  - `q_h = rope64(q_layernorm(q_h), p)`.
  - **Group keys are averaged BEFORE `k_layernorm`:** `k̄_g = rA(mean_fp32(k_{4g..4g+3}))`.
  - `k̂_g = rope64(k_layernorm(k̄_g), p = 4g)`, i.e. RoPE at the **group's first token position**.
  - `score[t, g] = Σ_h ReLU(q_{t,h} · k̂_g) / √128` in FP32, with no per-head weights.
- **Selection:**
  - `cg(t) = ⌊(t+1)/4⌋` complete groups are visible.
  - The top-`min(512, cg)` groups are selected (budget 2048 / 4), plus the ≤ 3 tail tokens of the incomplete group.
  - **Dense causal for `t ≤ 2050`:** every group is selected, so dynamo runs the plain dense kernel and skips scoring.
  - **Sparse for `t ≥ 2051`:** `|𝒱(t)| = 2048 + ((t+1) mod 4)`.
  - There is **no forced self/local window or sink**. When `(t+1) mod 4 = 0`, token `t` is visible only if its group wins.
  - ⚠ Ties go to the lower `g`, which equals the stable sort. G2 verifies that no golden row sits on a budget-boundary tie.
- **Cache:**
  - Full K/V is stored for all positions, because selection is query-dependent.
  - Compressed keys `k̂_g` are 64 B per layer·token, held in the paged pool (§6.1).
  - The raw-key tail is `[10, 4, 256]` BF16 and lives in `Qwen4SlotState`.
- **Kernels (strict):**
  1. `qw4_qsa_index` covers score plus radix top-512 on FP32 bits.
  2. `qw4_attn_decode` covers paged sparse/dense GQA. Its addressing is 64-bit `ulong` up to 1,048,576 tokens, it is rows-exact for verify **`R = 1..8`**, and it uses a fixed reduction order.
- **Prefill:** M2 uses `qw4_attn_ref.metal` (strict). M3 uses `qw4_attn_prefill_nax.metal`.
- At 1M the 640 MiB/token indexer key scan dominates long-context decode, so it is the M3 optimisation target, not attention.

### 9.6 Gated DeltaNet (layers `L % 4 != 3`; contract §4)
- **Projections (BF16, split in the checkpoint):**
  - `mixed = in_proj_qkv(x) [8192]`: q `[0,2048)`, k `[2048,4096)`, v `[4096,8192)`
  - `z = in_proj_z(x) [32, 128]`
  - `b`, `a = in_proj_{b,a}(x) [32]`
  - The head repeat 16 → 32 is `repeat_interleave`: v head `j` uses q/k head `⌊j/2⌋`.
- **Conv1d:**
  - Causal depthwise, `K = 4`, over **pre-conv** `mixed`, then SiLU (`qw4_gdn_conv`, strict).
  - Tap 3 is the current token. The history is a ring of `3 + 16` rows.
- **Gates:**
  - `β = rA(sigmoid(b))`
  - `g = −exp(float(A_log)) · softplus(float(a) + float(dt_bias))`, which is ≤ 0. It is FP32 and never rounded.
    - `A_log` and `dt_bias` are **BF16 in the checkpoint**, promoted to FP32.
    - `softplus` has threshold 20.
    - `exp` uses `precise::exp`, with no clamping.
- **Normalization:** `q̂ = l2norm(q) · 128^−½` and `k̂ = l2norm(k)`, with eps **inside** the `rsqrt(Σx² + 1e-6)`.
- **Recurrence:**
  - Per v head, FP32 `S [d_k = 128, d_v = 128]`:
    `S ← e^g S;  δ = (v̂ − Sᵀk̂)·β;  S ← S + k̂ ⊗ δ;  o = Sᵀq̂`
  - Equivalently, `S_t = (I − β k̂ k̂ᵀ) e^{g} S_{t−1} + β k̂ v̂ᵀ`.
- **Output:** `y = RMSNormGated(rA(o), z)`, which is plain `w` with a **sigmoid** gate (§9.2). Then `out = out_proj(y)` with HcWrite fused.
- **Decode, verify and replay** use `qw4_gdn_recurrent` and `qw4_gdn_replay` (strict):
  - one shared inline `gdn_step()`
  - S tiles live in registers
  - fixed `simd_shuffle_xor` reduction order
  - rows-exact **`R = 1..8`**, G0 against R sequential 1-row steps
  - verify rows always use the **recurrent** rule
- **Prefill** uses `qw4_gdn_chunk_scan` with chunked WY/UT form, `C = 64`, on the **absolute grid** (§6.6). It is strict in M2. In M3 it becomes `qw4_gdn_chunk_prefill_nax`, which uses the split-precision `S = S_hi + S_lo` rule for state products.
  - It is **not** bit-equal to sequential recurrence. G0 checks its tolerance against the FP64 recurrent oracle, and G2 checks it end-to-end.
  - Both spec modes share the same prefill, so spec parity is unaffected.
- **Spec rollback** is commit-by-replay (§6.7): `gdn_state[2]` ping-pong plus a ~5.8 MiB tape.

### 9.7 PLE: Layer-1 N-gram per-layer embedding (`model.language_model.layers.1.ple`; contract §5)
- **Placement:**
  - `ple_layer_ids = [2]` is 1-indexed, so the module is `layers.1.ple`.
  - It is injected at layer 1 (0-based), **before** the attention hyper-connection: `X ← rA(X + PLE(X, ids))`.
- **Row ids (CPU, exact `int64`):**
  - `splitmix64`-derived multipliers `[23703573157769, 20109073645365, 8052911324071]`
  - 16 per-head primes `P_h` and offsets `off_h`; `Σ P_h = 160,003,086`, padded to **160,003,584 rows**
  - Heads 0–7 are bigrams `(t, t−1)` and heads 8–15 are trigrams `(t, t−1, t−2)`. There is no unigram head.
  - `row_h = (XOR_s shifted_s · mult[s]) mod P_h + off_h`
  - Constants are compile-time and **asserted equal** to the checkpoint's I64 buffers at load.
- **EOS segmentation:**
  - Segments reset only on `eos_token_id = 248044` (`<|endoftext|>`), **not** on `<|im_end|>` (248046).
  - The history context `ple_ngram_ctx` (`I32[2]`) is initialized to `[248044, 248044]` and carried across steps and snapshots.
- **Table and dequantization:**
  - `[160,003,584, 128]` E4M3 = 128 shards × 1,250,028 rows = **20,480,458,752 B (19.074 GiB)**, repacked into one contiguous unwired tensor.
  - Dequantization: `E[t, 128h + d] = rA(float(e4m3) · 0.005126953125f)`. This is a **single per-tensor BF16 `weight_scale` (`0x3BA8`)** held in `DynamoTensorDesc::scalar_scale`, with `aux_bytes = 0`.
- **Gather (M2 and M3):**
  - The CPU thread pool reads 16 rows × 128 B = 2 KiB/token from the unwired slab (`host_ptr`, page-cached fd, `MADV_RANDOM`), dequantizes exactly, and writes the wired double-buffered BF16 staging ring `[R, 2048]`.
  - The ids for position `t` depend only on `ids[t−2..t]`, so the gather for draft/verify rows overlaps layer 0.
  - The gather is a pure function of ids, so it is exact.
- **Layer math (`qw4_ple.metal`, strict):**
  - `K = norm_key(key_proj(E))` and `Q = norm_query(X)`, both grouped `(1 + w)` with shape `[4, 2048]`.
  - `v = value_proj(E)`.
  - `g_s = Σ K_s·Q_s / √2048` and `ĝ = sign(g)·√max(|g|, 1e-6)`.
  - `G_s = rA(sigmoid(ĝ_s) · v)` and `Gn = norm_conv(G)`.
  - `C = silu(conv1d_dil3(Gn))`, a depthwise `K = 4` with **dilation 3**, so lags 0, 3, 6 and 9.
  - `PLE = rA(G + C)`.
- **Slot and snapshot state:**
  - `ple_conv_ring` holds the `[9, 8192]` BF16 window (147,456 B), with a 16-row margin.
  - `ple_ngram_ctx` is `I32[2]`.
  - Both go into the `PLE_CONV` section (§6.3).

### 9.8 MoE (contract §7.4)
- **Router:**
  - `l = rA(W_gate · x)` gives BF16-rounded logits from the BF16 router `[256, 2048]`.
  - Softmax is FP32, max-subtracted, with `precise::exp`.
  - Top-8 is ordered by value descending, then index ascending, so ties go to the lower id.
  - `norm_topk_prob = true`, so `w_k = rA(v_k / Σv)`.
- **Experts:** FP8 block-128 SwiGLU.
  - `h = rA(rA(silu(g)) · u)`
  - `y_e = rA(rA(W_d · h) · w_k)`, i.e. the weight is applied **after** `down_proj`
- **Shared expert:** BF16 SwiGLU `s`, scaled by `rA(sigmoid(shared_expert_gate · x))`. The gate weight is `[1, 2048]`.
- **Combine:**
  - Sum the 8 `y_e` in FP32 in **ascending expert id**, which is independent of slot order and `R`.
  - Add `rA(σ_s · s)` last and round once. HcWrite is fused.
  - `--hf-bitwise-moe` reproduces HF's per-add BF16 rounding for G0.
- **Multi-row verify** uses union-bucketed indirect dispatch with identical per-(token, expert) FMA chains. It is rows-exact for `R = 1..8`.

### 9.9 MTP (`mtp.layers.0`, 1,565 tensors, M3; contract §8)
⚠ Upstream `transformers` ignores `^mtp.*` on load and specifies no forward. The structure below is from SGLang `qwen4_exp_mtp.py` (`_fuse_residual_linear_shared`) and `mlx-serve` `transformer.zig`, checked against the verified tensor shapes. It is gated on M2/M3 golden-logit fixtures.
- **Inputs for draft position `p+1`:**
  - `X_39[p]`, the trunk **pre-mixer** 4-stream state after layer 39, flattened `[4·2048]`
  - `tok_{p+1}`
- **Fusion:**
  - `ê = rA(mtp.fc_embedding · mtp.pre_fc_norm_embedding(embed_tokens(tok_{p+1})))`
    - `fc_embedding` is `[2048, 2048]`.
    - `pre_fc_norm_embedding` is `[2048]`, `(1 + w)`.
  - `n = mtp.pre_fc_norm_hidden(X_39[p])` is **one ungrouped** RMS over all 8192 with `(1 + w)`.
    - ⚠ This is the global RMS, unlike every grouped 8192-wide trunk norm.
  - `Y_s = rA(rA(mtp.fc_hidden · n_s) + ê)` for `s = 0..3`, i.e. `fc_hidden` per stream plus broadcast `fc_embedding`.
    - `fc_hidden` is `[2048, 2048]`.
    - There is no concatenation `fc([e; h])`.
- **Layer:** `Y` passes through `mtp.layers.0`:
  - a `full_attention` decoder layer with its own 4-stream attn/mlp HC
  - QSA at position `p+1`, with its own KV and QSA cache
  - MoE (FP8 experts) plus the shared expert
  - no PLE
- **Output:** `h = mtp.hyper_connection_mixer(Y)`, then `draft_logits(p+2) = lm_head · h`.
  - ⚠ This uses the trunk `lm_head`. SGLang's `model.shared_head.head` does not exist in the checkpoint.
  - There is no `mtp.norm` and no `mtp.embed_tokens`.
- **Chain:** step `k+1` feeds the MTP's own pre-mixer stream `Y'` plus the drafted token.
  - Default `K = 4`, max `K = 7`, so `R = K + 1 ≤ kMaxTokensPerStep = 8`.
  - ⚠ The trained depth is undocumented. Acceptance is measured at M3.
- **KV:** the MTP KV plus QSA keys are paged as full-layer plane #11 whenever spec is `mtp`. Prefill populates it, and the `mtp_kv_paged` flag is salted into the fingerprint.
- **Contract:** greedy `T = 0` with MTP on is **bit-identical** to MTP off, whatever the MTP numerics are (§6.7). Sampled spec is zero-bias Mode B with no softcap.

### 9.10 Sampling & logits
- There is no final softcap; this was verified, and there is no `final_logit_softcapping`. `dyn_sampler` takes the softcap as a function constant: Inkling 30, Qwen4 0.
- Greedy breaks ties by lowest id. `T > 0` uses Philox4x32-10 and Mode B residual `norm(max(0, p − q))`.
- **Order:** FP32 logits → penalties → temperature → top-k → top-p → min-p → sample.
- **`generation_config.json` defaults:** `T = 1.0`, `top_k = 20`, `top_p = 0.95`, stop ids `[248046, 248044]`.

### 9.11 Qwen4 golden reference & gates
Fixtures live under **`tools/eval/golden/qwen4/`**. They are generated at M2 and read-only thereafter.
- **G0 oracle:** per-kernel FP32/FP64 references run by `ctest`, with the contract §10.1 tolerances. This includes bitwise rows-exact `R ∈ {1,2,3,4,5,8}`.
- **G1 Tiny fixture:** `tools/eval/qwen4_tiny.py` emits a random-weight Qwen4 bundle plus FP64 HF dumps.
  - Shape: `D = 64`, 6 GDN + 2 full layers, `hc = 4`, PLE on layer 1, `E = 8, k = 2`, QSA budget 8.
  - It is used for bit-identical determinism and `T = 0` spec-on == spec-off.
- **G2 `tools/eval/qwen4_reference.py`:** HF `modeling_qwen4_moe.py` **eager**, in BF16 activations, with **dequantized FP8 experts** (W8A16 math). It streams one layer at a time so it fits the 128 GB RAM.
  - It emits top-20 logits on the short, long (≤ 8K), 32K and 256K sets.
  - Provisional KL21 thresholds:
    - `≤ 4.0e-3` short, `≤ 6.0e-3` long, `≤ 8.0e-3` at 32K, `≤ 1.0e-2` at 256K
    - confident misses ≤ 1 / 2 / 3 / 5
    - top-1 ≥ 97% (≥ 95% at 256K)
  - **Re-baselined at M2** as `max(stated, 2 × HF-FP32-vs-HF-BF16 self-noise)`, then frozen on user approval.
- **G3:** SGLang (`qwen4_exp`, FP8 W8A8) top-20 serving parity. Provisional thresholds:
  - mean KL21 ≤ 1.4e-2
  - confident misses ≤ 2
  - QSA selected-set Jaccard ≥ 0.98 at 32K
- **MTP fixtures:** SGLang draft logits. Draft KL21 ≤ 1e-2, and position-1 acceptance within 1.5 pp of SGLang.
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
| M2.0 | **Golden infrastructure on the frozen contract.** The math is already frozen in `qwen4-math-contracts.md`, verified against HF safetensors, `config.json` and `modeling_qwen4_moe.py`. This step: (1) adds load-time asserts for `config.json` values and the PLE I64 buffers; (2) builds `qwen4_reference.py` (HF BF16 eager, dequantized experts) and `qwen4_tiny.py`; (3) generates the golden top-20 logits and the `Qwen4ChatEncoder` tokenizer/template id dumps into `tools/eval/golden/qwen4/`; (4) measures the HF FP32-vs-BF16 self-noise and re-baselines the G2/G3 thresholds for user approval. |
| M2.1 | **Packer.** `tools/packers/qwen4/pack_qwen4.py` + `ple_pack.py` produce a v2 bundle: routed-expert FP8 block-128 verbatim, all other tensors BF16 verbatim, raw BF16 norm `w` (**no** `1 + w` folding), a contiguous unwired PLE `FP8_Embedding` slab with `scalar_scale`, `kTensorMtpModule` MTP tensors in trailing wired shards, JSON meta and checksums. The report lists wired and unwired bytes, which must equal **37,870,823,962 B** (+ 912,139,776 B MTP) and **20,480,458,752 B** exactly. The tiny synthetic Qwen4 bundle (`qwen4_tiny.py`) serves as the CI fixture. |
| M2.2 | **Kernels, all IEEE-strict reference first.** `qw4_bf16_gemv` (all dense, R=1..8), `qw4_fp8b128_moe_gemv` (routed experts, R=1..8), `qw4_moe_route` + union expert rows, `qw4_hc` (HcRead/HcWrite/mixer), `qw4_gdn_conv`, `qw4_gdn_recurrent`/`qw4_gdn_replay`, `qw4_gdn_chunk_scan` (C=64), `qw4_qsa_index`, `qw4_attn_decode` (paged sparse/dense, head_dim 256, ulong), `qw4_attn_ref`, `qw4_ple` (dilation-3 conv), `(1 + w)` RMSNorm / sigmoid `RMSNormGated` / mRoPE-64, `dyn_sampler` (softcap function constant). Each gets a G0 test in `tests/qwen4/test_qwen4_kernels.mm`. |
| M2.3 | **`Qwen4Engine final`.** Weight resolution into POD layers, monomorphic forward (§4.4), chunked prefill (2048/4096, 64-grid), batched decode B ≤ 16. Reuse `src/cache/scheduler.cpp` if the M1 audit shows it is family-agnostic; otherwise write `qwen4_scheduler.cpp`. Spec is **off**. |
| M2.4 | **Cache.** `KVGeometrySpec{10, 2, 256, 0, 0, 128, 4}` with BF16 KV and QSA compressed keys, the Qwen4 codec (§6.3, including `QSA_TAIL` and `PLE_CONV` + `ple_ngram_ctx`), grid capture and restore (§6.6), and SSD `.idt` v2 round-trips. |
| M2.5 | **Tokenizer, template and parser.** Both Qwen4 loaders (§7.2), with identical `encode_ordinary` ids and segment-level chat encoding; the ChatML template (§7.3: tight `<think>`, `tool` role without `<tool_response>`, `<think>` gen prompt, `reasoning_effort` injection, XML tool calls); the id-driven `<think>`/`<tool_call>` parser. |
| M2.6 | **Server.** Auto-detect a v2 bundle, then apply Qwen4 defaults, validation and memory checks (§8.1), plus contract tests. |

**M2 gates (`qwen4-v0.1.0`):**
1. **Build:** 0 warnings, and `ctest` passes for both labels.
2. **G0** (per-kernel FP32/FP64 oracle, `ctest`, contract §10.1 tolerances):
   - BF16 dense and FP8 block-128 expert GEMV `R=1..8` bitwise
   - recurrence `R=1..8` bitwise against sequential
   - `(1 + w)` in FP32 and the 3-rounding sigmoid `RMSNormGated`
   - HC read/write/mixer
   - QSA dense/sparse boundary `t = 2050/2051`, mean-before-norm and group-start RoPE
   - conv and QSA-tail ring truncation
   - `resume_grid_bitwise` (cold == resumed)
   - exact PLE hash/ids, dequant and EOS segmentation
   - exact MoE routing tie-break
   - SSD snapshot round-trip bit-identical
3. **G1:**
   - `golden-dump` 3× bit-identical
   - live HTTP `T=0` determinism (N/N identical across repeats)
   - the Tiny synthetic fixture (`qwen4_tiny.py`) passes per-layer dump parity
4. **G2/G3:**
   - **G2:** within the re-baselined KL21 thresholds against the HF BF16-activation eager reference with dequantized FP8 experts (§9.11)
   - **G3:** within thresholds against SGLang
   - **KL21** baseline recorded
5. **Tokenizer:** 100% `encode_ordinary` id parity between both loaders on the corpus, and chat-template ids token-for-token equal to the `Qwen4ChatEncoder` fixtures in `tools/eval/golden/qwen4/`.
6. **Contract:** the OpenAI and Prometheus contract (`vllm:spec_decode_*` absent because spec is off), `cached_tokens`, `max_model_len`, `prompt_logprobs`.
7. **Inkling non-regression:** M1 gate 3 (`golden-dump` 0-bit vs `v2.0.0-m1`) on the merge commit.
8. **Speed:** a baseline `localeval` speed sweep plus GSM8K-25, **report-only** with no targets. It sets the M3 targets.

### Milestone 3: Qwen4 Metal 4 NAX + Built-in MTP + 1M Context (`qwen4-v0.2.0`)

| Step | Work | Gate |
|---|---|---|
| M3.1 | NAX prefill, all fast-math by file name: `qw4_bf16_dense_prefill_nax` (all dense BF16 projections, `bfloat × bfloat`, no range guard), `qw4_fp8b128_moe_prefill_nax` (grouped routed-expert MoE only, Path A `half × fp8_e4m3` with a per-tile `amax ≤ 65504` guard and a Path B `bfloat` decode fallback, `weight_scale_inv` applied in the FP32 epilogue), `qw4_gdn_chunk_prefill_nax` (same 64-grid, split-precision state products), `qw4_attn_prefill_nax` (head_dim 256 tiles, QSA-masked). | G2/G3/KL21 unchanged within thresholds; `resume_grid_bitwise` still holds; paired ABBA wins logged. |
| M3.2 | MTP spec: `mtp.layers.0` drafter (§9.9 fusion), paged MTP KV + QSA keys, commit-by-replay (§6.7), adaptive k (`R ≤ 8`), Mode B sampled spec, Prometheus spec counters. Close every ⚠ MTP item with recorded fixtures. | G0 replay bitwise; MTP fixtures (§9.11); **live `T=0` `off == mtp` N/N 0-bit at 143 / 2K / 2,051 / 32K / 256K contexts**; `vllm:spec_decode_*` present only when on. |
| M3.3 | 1M context: `max_model_len = 1,048,576`, 20.00 GiB BF16 KV + 0.625 GiB QSA keys (+2.0625 GiB MTP), unwired and demand-paged; QSA indexer key-scan optimization (the dominant 1M decode cost) plus sparse ~2048-row attention gather; 64-bit audit; `--test-1m` for Qwen4 (needles at 500K and 1M); live NIAH ladder (70K → 140K → 281K → 1M). | `--test-1m` PASS with 0 non-finite and `R=1 == R=4`; live NIAH PASS with RSS logged; wired ≤ 36.2 GiB weights; `MTLResidencySet` audit of the PLE slab = 0 B. |
| M3.4 | Official `localeval` speed sweep (128 / 1K / 4K / 16K / 32K, `c=4`, `c=16`) + GSM8K-25, with `macmon pipe -i 250`; thermal-matched; `unanimis` ids cited. | Targets set from the M2 baseline at M3 kickoff. No invented targets. |
| M3.5 | **Optional:** BF16 → NVFP4 (AWQ+GPTQ calibrated) / EXL3 expert tiers via `tools/packers/qwen4/requant_*.py`, reusing `NVFP4_AWQ_GPTQ` / `EXL3_MCG_K*` QuantKinds. Generalize the kernels in `shaders/common` only with an Inkling bit-exact proof. Optional 2×WHT-128 KV for head_dim 256. | KL21/G3 within approved tier thresholds; Inkling `golden-dump` 0-bit. |

---

## 11. Risks & Open Questions

| Risk | Mitigation |
|---|---|
| Upstream-unspecified Qwen4 behaviour: MTP fusion/positions/head, the multi-step chain, the QSA tie policy, the `reasoning_effort` system merge. | Everything else is verified in `qwen4-math-contracts.md`. The remaining ⚠ items are cross-checked against SGLang and `mlx-serve`, and each must be closed by a recorded G2/MTP fixture before M3 sign-off. |
| BF16 norm folding or SiLU gating silently degrades accuracy. | The packer never folds `1 + w`. G0 has explicit `(1 + w)`-in-FP32 and sigmoid-gate cases. |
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

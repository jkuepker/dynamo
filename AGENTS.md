# AGENTS.md — `dynamo` (v2, multi-model)

Ground-up macOS Metal 4 / NAX inference engine for Apple Silicon (M5 Max), serving multiple model
families from one native runtime:

- **`Inkling2`** — `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`), migrated verbatim from
  `inkling-2-mini-dynamo` `v0.18.0` (`664c957`). Existing `.dynamo` v1 bundles load with zero repacking.
- **`Qwen4`** — `Qwen4-35B-A3B-FP8` (hybrid Gated-DeltaNet + gated full attention, MoE, built-in MTP,
  N-gram PLE), served from `.dynamo` v2 bundles.

Blueprint & roadmap: `docs/plans/2026-12-04-dynamo-v2-roadmap.md`. Live state: `STATE.md`.

## 1. Architecture & Build Rules

1. **Pure native runtime (`dynamo-serve`, `dynamo-bench`):**
   - Pure C++20 / Objective-C++20 (`.mm` with ARC, `-fobjc-arc`) + offline-compiled Metal 4.0
     (`.metallib`, `-std=metal4.0`) + `mpp::tensor_ops` NAX. **Zero Python, zero MLX, zero GC in the
     serving hot path.** No runtime shader JIT.
   - **Offline tooling only under `tools/`:** Python 3.11+ (`numpy`, `safetensors`, optional `mlx`)
     for `.dynamo` packing (P12 / HeadScreen / AWQ+GPTQ / NVFP4 / EXL3 / DSpark / DFlash2 / FP8-Block128 /
     PLE), golden-logit generation and KL21 verification. Python never runs inside `dynamo-serve`.
2. **SDK & toolchain:** **ALWAYS** resolve the SDK and Metal tools via `xcrun --sdk macosx`
   (`--show-sdk-path`, `--show-sdk-version`, `-f metal`, `-f metallib`). Never bare
   `xcrun --show-sdk-version` (can resolve a stale CommandLineTools SDK outside `Xcode.app`).
3. **Build:** CMake + Unix Makefiles, Release, **0 compiler warnings and 0 Metal warnings** (C++, ObjC++,
   and `.metal`) on every commit:
   `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(sysctl -n hw.ncpu) && (cd build && ctest --output-on-failure)`.
4. **Metal 4 NAX operand rule (`MPPTensorOpsMatMul2d.h`):** `bfloat` pairs only with
   `bfloat`/`int8`/`int4`/`int2`. `fp4_e2m1`/`fp8_e4m3` pair **only** with `half`/`fp4`/`fp8`. Any
   activation cast to `half` for an FP4/FP8 NAX matmul MUST carry a range guard (`|x| <= 65504`, clamp or
   prescale + exact rescale); accumulate in `float`, store `bfloat`.
5. **Shader math split (enforced by CMake filename rule):** `shaders/<family>/*{nax,prefill,screen}*.metal`
   compile with `-ffast-math`; **everything else** (rows-exact decode, verify, sampler, recurrence,
   DeltaNet, conv) compiles IEEE-strict `-fno-fast-math`. Choose file names deliberately — renaming a
   file changes its math mode. `shaders/common/` holds `*.h` headers (via `-I`) plus shared kernels.
6. **Kernel naming:** one `.metallib` per family (`inkling2.metallib`, `qwen4.metallib`, each =
   `shaders/common` + family AIR). New kernels use prefixes `dyn_` (common), `ink_` (Inkling2),
   `qw4_` (Qwen4). Pre-existing Inkling kernel names are grandfathered unchanged.

## 2. Multi-Model Rules (Zero Hot-Path Overhead)

1. **Virtual dispatch only at coarse boundaries:** startup (`ModelRegistry` → `ModelBackend::create_engine /
   create_tokenizer / create_chat_template / create_reasoning_parser`), request admission
   (`Engine::submit`, `eval_prompt_logprobs`), step boundaries (KV slot / snapshot codec calls).
   Inside `InklingEngine` / `Qwen4Engine` (both `final`), visit/layer/kernel loops are **monomorphic,
   direct-call** code: no virtuals, no `std::function`, no per-layer heap allocation, no string lookups.
2. **Explicit registration:** `src/models/registry.cpp` maps `ModelFamily` → factory with an explicit
   `switch`/table. No static self-registration (static-archive dead-stripping drops it).
3. **Family isolation:** model constants live in `namespace dynamo::inkling2` / `dynamo::qwen4` under
   `src/models/<family>/`. `include/dynamo/`, `src/{metal,format,kernels,cache,tokenizer,server}/` must
   **never** include a family header or use a family constant (vocab, head_dim, layer counts, special
   ids). Geometry flows in via `KVPoolGeometry`, `BundleInfo`, and `Tokenizer::special_ids()`.
4. **`.dynamo` compatibility:** v1 (`DYNAMO01`, `format_version == 1`) decodes as `ModelFamily::Inkling2`
   with `unwired_data_bytes = 0` — **never** require repacking an existing Inkling bundle. Header (4096 B)
   and tensor descriptor (256 B) byte layouts are frozen; v2 only claims reserved/padding bytes, proven
   by `static_assert(sizeof)` + `static_assert(offsetof)`. Unwired slabs (e.g. Qwen4 PLE) are never
   added to wired `MTLResidencySet` shards (`<= 24` shards).
5. **Cache fingerprints** salt `model_family`, bundle `format_version`, weight tier, KV dtype, chunk
   size and snapshot `layout_version` — two families can never share an SSD cache entry.
6. **Inkling parity is sacred:** any change touching shared code must keep Inkling `golden-dump`
   bit-exact vs the previous commit. Qwen4 work never changes an Inkling kernel's math.

## 3. Module Layout (Disjoint Ownership for Swarm Lanes)

| # | Module | Owns | Tests |
|---|--------|------|-------|
| 1 | `metal-runtime` | `src/metal/`, `include/dynamo/metal_ctx.hpp` | `tests/test_metal_runtime.mm` |
| 2 | `format` | `src/format/`, `include/dynamo/format.hpp`, `tools/common/dynamo_format.py` | `tests/test_format.cpp` |
| 3 | `kernels-common` | `src/kernels/`, `shaders/common/`, `include/dynamo/kernels.hpp` | `tests/test_kernels_common.mm` |
| 4 | `cache` | `src/cache/`, `include/dynamo/kv_cache.hpp` | `tests/test_cache.cpp` |
| 5 | `tokenizer` | `src/tokenizer/`, `include/dynamo/tokenizer.hpp` | `tests/test_tokenizer.cpp` |
| 6 | `server` | `src/server/`, `src/main_serve.cpp` | `tests/test_server_contract.cpp` |
| 7 | `registry` | `src/models/registry.cpp`, `include/dynamo/{engine,model_registry}.hpp` | `tests/test_registry.cpp` |
| 8 | `model-inkling2` | `src/models/inkling2/`, `shaders/inkling2/`, `tools/packers/inkling2/` | `tests/inkling2/` |
| 9 | `model-qwen4` | `src/models/qwen4/`, `shaders/qwen4/`, `tools/packers/qwen4/` | `tests/qwen4/` |
| 10 | `bench-eval` | `src/main_bench.cpp`, `tools/eval/`, `scripts/` | `tools/tests/` |

`CMakeLists.txt` + `cmake/` belong to the coordinator; lanes must not edit them (sources are
auto-discovered per module directory). Public headers in `include/dynamo/` change only with an explicit
contract-change note in the commit message.

CMake targets: `dynamo_metal`, `dynamo_format`, `dynamo_kernels_common`, `dynamo_cache`,
`dynamo_tokenizer`, `dynamo_server`, `dynamo_model_inkling2`, `dynamo_model_qwen4`, `dynamo_models`,
executables `dynamo-serve`, `dynamo-bench`, and the `ctest` suite (labels `common`, `inkling2`, `qwen4`).

## 4. Numerics Invariants

- **Rows-exact (G0):** with `exact_rows = true`, row `t` of an `R`-row verify pass is bit-identical to a
  1-row decode at `pos0 + t` (Inkling P12 active up to `R = 8`; Qwen4 FP8-Block128 GEMV and DeltaNet
  recurrence `R = 1..8`).
- **`T = 0` spec parity:** greedy output with spec **off** must be **0-bit-diff identical** to spec **on**
  (Inkling DSpark / DFlash2 cascade & tree; Qwen4 MTP). Spec is a speed feature, never a quality knob.
- **Zero-bias Mode B sampling (`T > 0`):** exact rejection sampling; on reject, resample from the
  residual `norm(max(0, p - q))`. Philox4x32-10 seeded; never a biased approximation.
- **Inkling softcap:** `30 * tanh(x / 30)` is mandatory before any `T > 0` sampling/verify and in
  `prompt_logprobs`. Qwen4 has no final softcap (function-constant off) unless its config says otherwise.
- **NVFP4 global scale:** preserve converter ULP order `(amax * 2688.0f / denom) / 2688.0f`.
- **Greedy tie-break:** lowest token id. FP8 `HeadScreen` (`C_cap = 64`) only on greedy 1-row steps.
- **Prefix resume:** Inkling enforces `min_pass_rows >= 17` bitwise backoff within `kRingMargin = 16`;
  Qwen4 resumes only on the absolute 64-token DeltaNet chunk grid (bitwise cold == resumed).

## 5. Verification Gates (every merge to `main`)

- **G0 (rows-exact kernel unit tests):** bitwise P12 (`R=1..8`), exact NVFP4 ULP, exact FP8 HeadScreen,
  softcap-before-sampling, Mode B residual, `0`-bit-diff tree verification (`R = 12`), `min_pass_rows`
  backoff; Qwen4: FP8-Block128 `R=1..8`, DeltaNet recurrence `R=1..8`, chunk-grid resume.
- **G1 (determinism):** `dynamo-bench golden-dump` repeated `>= 3×` per tier is 100% bit-identical; live
  HTTP `T = 0` strict spec parity (Inkling `9/9` `off == dflash`; Qwen4 `off == mtp`).
- **G2 / G3 (accuracy vs reference top-20 golden logits):** Inkling `G2`: short `<= 4e-3`, long `<= 6e-3`;
  `G3`: short `<= 1.05e-2`, long `<= 1.65e-2`. Qwen4 thresholds are **provisional** until calibrated in
  M2 (report-only before that).
- **KL21:** teacher-forced `prompt_logprobs` KL vs reference. Inkling baselines (v0.18.0): `turbo-v5`
  `0.008687` (`0/364`), `p12` `0.006295` (`top1 = 97.68%`, `0/364`), `exl3` `0.053865`. Any regression
  blocks merge.
- **OpenAI & Prometheus contract:** `vllm:*`-compatible `/metrics` gauges; `vllm:spec_decode_*` counters
  **omitted when spec is off**; `dynamo_*` telemetry; explicit `cached_tokens` in `usage`;
  `max_model_len` in `/v1/models`; `/v1/completions` `prompt_logprobs` on raw token-id prompts;
  `/slots`, `/server_info`, `/health`.
- **Build:** `0` warnings, full `ctest` pass, `test_model_forward --gpu` (per family) pass.

## 6. Benchmarking Discipline

- M5 Max on a 140 W adapter bursts at `~1617 MHz` after `>= 45 s` idle and clamps to `~1269–1464 MHz`
  under sustained heavy prefill. **Always** log `macmon pipe -i 250` alongside speed runs and report
  median/p90 GPU MHz and chassis °C next to results.
- Kernel A/Bs `< 5%`: **within-process paired ABBA** (drop cycle 0), never sequential cross-run claims.
  Report burst vs sustained prefill separately. Cross-binary comparisons (e.g. M1 parity) use interleaved
  A-B-B-A process runs with `macmon` logging.
- Official numbers come from `localeval` (`speed`, `quality`, `suite`, `accuracy`, `agent`) sweeps; cite
  the run directory timestamp and `unanimis` id for every reported number.

## 7. Workflow

- Run GPU/CPU-heavy jobs (build + `ctest`, `golden-dump`, `localeval`, benches) through
  `fleetq --quiet gpu,cpu`; cite the `fleetq #id` in commits/STATE.
- Parallel lanes work in isolated git worktrees under `.worktrees/<lane>` on file-disjoint modules
  (Section 3); the coordinator merges with 0 conflicts and re-runs all gates on the merge commit.
- Every risky optimization ships behind a rollback env flag `DYNAMO_NO_<VER>_<NAME>=1` (e.g.
  `DYNAMO_NO_V018_B16_CAP=1`) until it has survived one release; delete flags deliberately.
- Record measured losers under "Reverted Losers (Do Not Retry)" in `STATE.md` with their numbers.
- Keep `STATE.md` concise and current (focus, completed, verification, next steps); keep this file
  `< 24 KB`. Never commit model weights, `.metallib`/`.air`, logs, or secrets.
- `/opt/code/inkling-2-mini-dynamo` is **read-only reference** until M1 archival; never modify it.

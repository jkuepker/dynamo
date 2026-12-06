# STATE.md — `dynamo` (v2, multi-model)

**Last Updated:** 2026-12-05
**Branch:** `main` (verified at `bb1bf06`, tagged `qwen4-v0.1.0`; M1 tagged `v2.0.0-m1` @ `4911c02`)

## Current Focus

**Milestone 2 (`Qwen4-35B-A3B-FP8` `qwen4-v0.1.0` MVP): COMPLETE, awaiting user sign-off on re-baselined G2 thresholds & Milestone 3 kickoff.**
Pure-native Qwen4-35B-A3B-FP8 runs end-to-end with IEEE-strict Metal 4 reference kernels, dual BPE/ChatML tokenizer parity, unwired 19.074 GiB PLE table (`0 B` in `MTLResidencySet`), 64-grid DeltaNet chunk resume, OpenAI/Prometheus parity, `96.0%` GSM8K-25, and `0`-bit Inkling non-regression.

## Completed & Key Decisions

- **Milestone 1 (`v2.0.0-m1`, `4911c02`):** Inkling-2-Mini `v0.18.0` migrated & parity-verified (`ctest` 9/9, `KL21` `p12=0.006295`/`turbo-v5=0.008687`/`exl3=0.053865`, `1M` needle PASS, `localeval` + matched-MHz A-B-B-A parity PASS, `unanimis` `81b98c3f-6700-41f4-9a69-da136a363a6b`). `/opt/code/inkling-2-mini-dynamo` remains untouched read-only until user sign-off to archive.
- **Milestone 2 (`qwen4-v0.1.0`, `bb1bf06`):**
  - **M1 cleanup + M2.6 server/bench (`84cb3f5`):** Fixed `owned_by: "dynamo"`, DFlash2 dedup, `kTensorUnwired` `run_info_mode` bounds, overflow-safe `registry.cpp` JSON meta range; added `ModelDefaults::per_slot_wired_state_bytes` (`135 MiB` in `Qwen4Backend::defaults()`), `EngineConfig::prefault_unwired`, `PrometheusSnapshot::ple_gather_seconds` (`>= 0` only), `--prefault-unwired`, and Qwen4 v2 startup/metrics validation.
  - **M2.5 Tokenizer & Chat (`83c79d7`):** Implemented `Qwen4Tiktoken` (canonical `tiktoken.model` + `tokenizer_config.json`) + `Qwen4HfTokenizerJson` (`tokenizer.json` / `vocab.json` + `merges.txt`), hand-written `pretok_qwen4.cpp`, `qwen4_template.cpp` matching `encoding_qwen4.py`, and ID-driven streaming `<think>`/`<tool_call>` `qwen4_parser.cpp`.
  - **M2.0/M2.1 Packer & Reference (`e08ab3a`, `fleetq #15946`):** Packed `qwen4-35b-a3b-fp8.dynamo` (`59,271,741,440 B`, `32,413` tensors, `model.visual.*` skipped): wired trunk `37,870,823,962 B` (`35.270 GiB`) + MTP `912,139,776 B` (`0.849 GiB`), unwired PLE `FP8_Embedding` slab `20,480,458,752 B` (`19.074 GiB`). Note: 3 small PLE `int64` hash buffers stored as validated non-negative `DTypeId::U64`.
  - **M2.2 IEEE-Strict Metal 4 Kernels (`f8d848c`):** Implemented 7 `-fno-fast-math` shaders (`qw4_bf16_gemv`, `qw4_fp8b128_moe`, `qw4_norm_hc`, `qw4_gdn`, `qw4_qsa_attn`, `qw4_ple`, `qw4_sampler`) + `Qwen4Kernels` + 209-check G0 oracle suite (`test_qwen4_kernels`).
  - **M2.3/M2.4 `Qwen4Engine` & State Codec (`ae75ece`):** `Qwen4Config`, `Qwen4Weights` (`35.270 GiB` trunk wired weights, `0 B` unwired PLE in `MTLResidencySet`), `Qwen4StateCodec` (`128.90 MiB`/slot, `GDNS`/`GDNC`/`QSAT`/`PLEC`/`PKVS`, 64-grid `.idt` v2), `Qwen4Engine final`, and 257-check `test_qwen4_forward`.

## Verification Gates (`main` @ `bb1bf06`)

- **Build, `ctest`, Python (`fleetq #15985`):** Release `-DDYNAMO_WERROR=ON` 0 warnings (`inkling2.metallib` + `qwen4.metallib`); `ctest --output-on-failure` **11/11 PASS** (`112.87s`: `6` common, `3` inkling2, `2` qwen4 incl. `test_qwen4_kernels` `209/209` and `test_qwen4_forward` `257/257`); `./scripts/check_kernel_prefixes.sh` OK (`37` `qw4_*` decls); `pytest tools/tests/` `107 passed, 1 skipped` (`4.87s`); `dynamo-bench --mode info` PASS (`family=qwen4 format=v2`).
- **G1 Determinism & 64-Grid Parity (`fleetq #15993`, `#16002`):** `3× dynamo-bench golden-dump` on `qwen4-35b-a3b-fp8.dynamo` = `0`-bit diff; live HTTP `T=0` chat = `3/3` identical; `qwen4_tiny` `resume_grid_bitwise` (`320->390`, `192->233`), chunked (`64` vs `1024`), and SSD `.idt` round-trip = `0`-bit diff; unwired PLE `MTLResidencySet` audit = `0 B`.
- **G2 `KL21` vs HF BF16 Reference (`fleetq #15948`, `#15993`):**
  - HF FP32-vs-BF16 self-noise (`short`, `n=507`): `mean_kl21 = 0.106548`, `top1 = 89.74%`, `conf_miss = 6/321`, `max_abs_logit_diff = 14.04` -> proposed re-baselined G2 (`max(stated, 2x self-noise)`) = **`0.213097`**.
  - **Dynamo Metal 4 vs HF BF16 (`short`, `n=501`):** `mean_kl21 = 0.065723`, `top1 = 90.42%`, `conf_miss = 2/312`, `nonfinite = 0` — **tighter than HF self-noise on every prompt**: `count=0.003667` (`100%`), `code=0.000431` (`100%`), `science=0.003539` (`92.68%`), `story=0.010981` (`88.89%`), `chat_short=0.129689` (vs HF `0.299880`), `tool_use=0.151796` (vs HF `0.225389`).
  - **Dynamo Metal 4 vs HF BF16 (`long_architecture`, `n=407`):** `mean_kl21 = 0.023201`, `top1 = 92.63%`, `conf_miss = 0/159`, `nonfinite = 0`.
  - **G3 (SGLang):** Pending SGLang `Qwen4-35B-A3B-FP8` golden fixture.
- **Inkling Non-Regression (`fleetq #15997`):** `verify_m1_parity.py --golden-cmp` (`3×` old `v0.18.0` vs new) PASS with `0`-bit canonical diff across `turbo-v5`, `p12`, `exl3`.
- **OpenAI & Prometheus Contract (`fleetq #16002`):** Auto-detected `family=qwen4 bundle=v2`, `/v1/models` (`max_model_len=65536`, `owned_by="dynamo"`), `/server_info`, `/slots` (`16`), `/v1/completions` `prompt_logprobs`, 64-grid prefix `cached_tokens=320` on `377`-tok prompt, `/metrics` (`vllm:spec_decode_*` omitted, `dynamo_model_info{family="qwen4",format="v2"} 1`, `dynamo_ple_gather_seconds=0.060186`).
- **Baseline `localeval` Speed & Quality (`fleetq #16004`, report-only, sets M3 targets):**
  - *Note: `macmon` binary was not on `$PATH` during `#16004`, so clock/temp telemetry is absent for this report-only baseline.*
  - `localeval speed` (`2026-12-05T22:44`, `/opt/code/deepeval/results/20261205-224430-adhoc-dynamo-v2-m2-qwen4-speed/result.json`, `unanimis` `2338a061-8718-4d24-a14c-2044af72171b`, `gen=128`, IEEE-strict non-NAX, spec off): `125t` `pf=160 dec=47.5`, `1002t` `pf=155 (marg 154) dec=39.5`, `4098t` `pf=141 (marg 136) dec=32.3`, `4-stream` `agg=12.8 (5.5/stream)`, `16-stream` `agg=12.9 (1.3/stream) tok/s`.
  - `localeval quality GSM8K-25` (`2026-12-05T22:50`, `/opt/code/deepeval/results/20261205-225045-adhoc-dynamo-v2-m2-qwen4-gsm8k/result.json`, `unanimis` `ddc12011-3ddc-42e5-aad7-7b57d2671639`): **`gsm8k_flexible = 0.960`** (`gsm8k_bare_number = 0.800`), `25/25`, `0` errors, `0` truncated, wall `136.7s`.

## Open Questions / M3 Deferred Items

- **Pending user approval:**
  1. Re-baselined Qwen4 G2 KL21 threshold (`0.213097`, from `2× HF FP32-vs-BF16 self-noise = 0.106548`).
  2. Archival of `/opt/code/inkling-2-mini-dynamo` (still read-only/untouched).
  3. Proceeding to **Milestone 3 (`qwen4-v0.2.0`: Metal 4 NAX prefill, coalesced decode, built-in MTP spec, `1M` context)**.
- Technical M3 items noted during M2:
  1. `src/cache/kv_pool.cpp` `ensure_capacity`: add explicit `in_radix` COW handling so resumed partial pages copy-on-write without caller requery workarounds.
  2. `tools/packers/qwen4/pack_qwen4.py` / `tools/common/dynamo_format.py`: insert a `16 KiB` page break before trailing `kTensorMtpModule` tensors so trunk-only wiring works cleanly with optional/lazy MTP, and pre-stack experts offline to eliminate ~30 GiB load-time `memcpy`.
  3. Capture optional `floor256`/turn-boundary snapshots in `Qwen4Engine` for shorter branching prefix hits.
  4. Resolve remaining `⚠` MTP / SGLang G3 fixtures in M3.

## Next Steps

1. User review/approval of re-baselined G2 thresholds and M3 kickoff.
2. Execute Milestone 3 (`NAX` prefill, decode bandwidth optimization, wired `mtp.layers.0` with `0`-bit `T=0` parity, and `1M` demand-paged context).

## Reverted Losers (Do Not Retry)

- Inkling carry-over (`v0.18.0`): `L1 EXL3 R=2,3 Ind98`, `L2 in_proj_split_v18/unified_v18`, `L3 dflash_v018_*_pf{2,4}`.

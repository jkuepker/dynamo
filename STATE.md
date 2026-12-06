# STATE.md — `dynamo` (v2, multi-model)

**Last Updated:** 2026-12-06
**Branch:** `main` (Milestone 4 COMPLETE & tagged `qwen4-v0.3.0`; M3 `qwen4-v0.2.0` @ `cfe8764`; M2 `qwen4-v0.1.0` @ `202e6c1`; M1 `v2.0.0-m1` @ `4911c02`)

## Current Focus

**Milestone 4 (`qwen4-v0.3.0`, Roofline Kernels + Complete NAX Prefill + Fused Commit-Draft MTP): COMPLETE & VERIFIED.**
Complete NAX prefill (`hc_read` + `encode_ple` + `encode_mtp` + Stage 4A `hc_up_mix`/2D MoE) hits **`3,135 tok/s`** at 4K `--spec mtp` (`5,414 tok/s` marginal at 1K, `22.2x` vs M2; **`2,863–2,946 tok/s`** `--spec off`), batched `c=16` decode reaches **`132.7 tok/s`** (`10.3x` vs M2, `+33.1%` vs M3; `c=4` **`108.5 tok/s`**), `1K` decode hits **`73.2 tok/s`** (`121.3 tok/s` max 32-tok burst), and `GSM8K-25` stays `96%` at `71.4 tok/s` in `34.5s` (`3.96x` faster than M2), with strict `0`-bit `T=0` `off == mtp` `10/10` parity and Inkling `0`-bit parity intact.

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

- **Milestone 3 Stage 3A (`ea13b0a`, `fleetq #16089` gate PASS):**
  - **`m3-mtp-fixtures` (`9c7f4e6`):** Verified `mtp.layers.0` math in `qwen4_reference.py` (global 8192 `pre_fc_norm_hidden`, `mtp.hyper_connection_mixer -> lm_head`, Step-2 pre-mixer `Y1`/`d1`, `step1_vs_trunk_acc=0.6081`), generated `tools/eval/golden/qwen4/hf-mtp-reconstructed.safetensors` (`fleetq #16033`) + `qwen4_tiny` MTP goldens, inserted 16 KiB slab alignment break before trailing `kTensorMtpModule` tensors + repacked `qwen4-35b-a3b-fp8.dynamo` (`fleetq #16051`), and fixed `in_radix` partial-page COW + `pages_used_` double-count in `src/cache/kv_pool.cpp` (`tests/test_cache.cpp` Test 11).
  - **`m3-decode-opt` (`b48ac4c`):** Roofline `qw4_bf16_gemv`, coalesced/union `qw4_fp8b128_moe` (`B=1..16`), `qw4_gdn_recurrent_batch` (`B<=16`), multi-TG `qw4_qsa_attn` (`2.42x`/`2.00x`) + Split-KV FlashDecoding (`17.1x`/`17.2x`) + `pos_offset`, exact FP8 `qw4_head_screen` (`2.01x`, `C_cap=64`), `test_qwen4_kernels` (`313/313`), and `test_qwen4_1m --test-1m` (`30/30`: 500K/1M `cos=0.9999961`, `R=1==R=4` `0`-bit).
  - **`m3-nax-prefill` (`c40bf16`, `91df5a3`, `ea13b0a`):** `Qwen4NaxKernels` (dense BF16 `16.1x–18.55x`, FP8 MoE Path A/B `59.1x–91.8x`, GDN `C=64` `6.5x–6.67x` with `0`-bit `resume_grid_bitwise`, Attn `d=256` dense `71.7x–88.6x` + QSA sparse `13.2x` + `>8 GiB` 64-bit KV), `test_qwen4_nax` (`153/153`).
  - **Stage 3A Gate (`fleetq #16089`, `main` @ `ea13b0a`):** Release `-DDYNAMO_WERROR=ON` 0 warnings, `ctest --output-on-failure` **13/13 PASS** (`122.66s`), `test_qwen4_1m --test-1m` PASS, `./scripts/check_kernel_prefixes.sh` PASS, `pytest tools/tests/` PASS, Inkling `verify_m1_parity.py --golden-cmp --reps 1` `0`-bit PASS.
- **Milestone 3 Stage 3B (`5d86692`, `fleetq #16129` gate PASS, `m3-reviewer-3b` SIGN-OFF):**
  - **`m3-engine-batch-mtp` (`c79645c` + `aea594a` + `89f7f6d`):** Wired NAX prefill (`p.prompt && rows >= 16`), `B=1..16` batched decode (`0`-bit vs `B=1`) + chunk interleaving (`busy_chunk`), exact FP8 `HeadScreen` (`B=1, T=0`), parallel expert restack (`<= 8` threads), built-in `mtp.layers.0` spec (`SpecMode::Mtp` default, `Qwen4StateCodec` layout v2 `MTPX` + `f_mtp`, `qw4_mtp_qsa_compress` cache-index grouping, commit-by-replay GDN/conv/PLE/QSA rollback, Mode B verify, `vllm:spec_decode_*`), `DYNAMO_NO_M3_*` rollbacks, `Active` `std::list` lifetime + `max_model_len` emit boundary + COW MTP QSA mirror.
  - **Stage 3B Gate (`fleetq #16129`, `main` @ `5d86692`):** Release `-DDYNAMO_WERROR=ON` 0 warnings, `ctest --output-on-failure` **13/13 PASS** (`126.89s`, incl. `test_qwen4_forward` 616 checks), `check_kernel_prefixes.sh` OK (`88` decls), `pytest tools/tests/` `110 passed, 1 skipped` (`4.94s`).
- **Milestone 3 Stage 3C (`qwen4-v0.2.0` Full 35B Gates & Benchmarks, PASS):**
  - **35B G1/G2, `test_qwen4_1m`, Inkling Non-Regression (`fleetq #16130`):**
    - `test_qwen4_1m --test-1m`: **30/30 PASS** (`500K`/`1M` `cos=0.9999961`, `R=1==R=4` `0`-bit, `>8 GiB` 64-bit KV).
    - `3× golden-dump` (`qwen4-35b-a3b-fp8.dynamo`): **`0`-bit canonical identity** (`short`).
    - G2 `KL21` vs HF BF16 (NAX prefill active, gate `<= 0.213097`): `short` (`n=501`) `mean_kl21 = 0.056523`, `top1 = 91.02%`, **`conf_miss = 0/312`**, `nonfinite = 0` (tighter than M2 `0.065723`); `long` (`n=407`) `mean_kl21 = 0.016213`, `top1 = 93.12%`, **`conf_miss = 0/159`**, `nonfinite = 0`.
    - Inkling non-regression (`verify_m1_parity.py --golden-cmp --reps 1`): **PASS** (`0`-bit canonical diff across `turbo-v5`, `p12`, `exl3`).
  - **Live `off == mtp` `T=0` Parity, Metrics & `1M` NIAH (`fleetq #16132`):**
    - `dynamo-serve` `T=0`: `--spec off == --spec mtp` **10/10 exact match** across `hf-short-top20` (`6` prompts) + `143 / 2000 / 2051 / 32768` token prompts; `/metrics` omits `vllm:spec_decode_*` when `off` and records `363/621` accepted across `194` verify steps (`58.5%`, `1.87` accepted drafts/verify) when `mtp`.
    - Live `--max-model-len 1048576` (`wired=36.119 GiB`, `unwired=19.074 GiB`, auto-sized demand-paged KV `22.69 GiB` / `4096` pages): NIAH **`70K`** (`pt=65310`, `971.6 tok/s`, PASS), **`140K`** (`pt=130562`, `941.5 tok/s`, PASS), **`281K`** (`pt=262562`, `915.7 tok/s`, PASS), **`1M`** (`pt=922562`, `681.2 tok/s`, `19.00 GiB` RAM free, PASS).
  - **Official `localeval` Benchmarks (`fleetq #16135`; *note: `macmon` binary unavailable on `$PATH`, so clock/temp telemetry is absent*):**
    - M3 `--spec off` (`2026-12-06T03:01`, `/opt/code/deepeval/results/20261206-030126-adhoc-dynamo-v2-m3-qwen4-off-speed/result.json`, `unanimis` `89df3e92-c73a-421a-9965-f44ffc469a4d`, `gen=128`): `124t` `pf=652 dec=60.2`, `980t` `pf=1513 (marg 1849) dec=60.2`, `4099t` `pf=1492 (marg 1487) dec=59.5`, `4-stream` `agg=79.8`, `16-stream` `agg=83.7 tok/s`.
    - M3 `--spec mtp` (`2026-12-06T02:55`, `/opt/code/deepeval/results/20261206-025544-adhoc-dynamo-v2-m3-qwen4-mtp-speed/result.json`, `unanimis` `00cc4053-aafa-41c6-b3be-3675214bf416`, `gen=256`): `122t` `pf=585 dec=65.0 (peak 87.3)`, `1001t` `pf=1030 (marg 1149) dec=68.1 (peak 95.3)`, `4098t` `pf=1190 (marg 1253) dec=66.3 (peak 99.9)`, `16662t` `pf=1053 (marg 1015) dec=66.9 (peak 100.6)`, `33891t` `pf=1030 (marg 1010) dec=65.3 (peak 91.0)`, `4-stream` `agg=88.8`, `16-stream` `agg=99.7 tok/s`.
    - M3 `--spec mtp` `GSM8K-25` (`2026-12-06T03:00`, `/opt/code/deepeval/results/20261206-030028-adhoc-dynamo-v2-m3-qwen4-mtp-gsm8k/result.json`, `unanimis` `ef856738-4ced-4d44-8087-e625881d93be`): **`gsm8k_flexible = 0.960`** (`gsm8k_bare_number = 0.800`), `25/25`, `0` errors, `0` truncated, `decode = 69.1 tok/s`, wall **`43.3s`** (vs M2 `136.7s`, `3.16x` faster).

- **Milestone 4 Stage 4A (`6669066`, `fleetq #16160` gate PASS, `m4-reviewer-4a` SIGN-OFF):**
  - **`m4-kernels-opt` (`b165df2`):** 40-core small-`N` `4-SG` GEMV (`1.16x–1.71x`), `NR=2` `[512->2048]` (`1.090x`), fused `hc_read` (`qw4_hc_up_mix` + `hc_act`, `1.312x` at `R=1`, `1.077x–1.131x` at `R=4..16`), zero-spill FP8 MoE (`NR=1` at `R=1` `1.171x`; `ctz` tile-of-4 + 2D `qw4_moe_down_rf` at `R >= 5` `1.11x–1.556x`, `1.550x` at `B=16`), batched conv/KV-append (`1.702x–1.945x` at `B=16`), `DYNAMO_NO_QW4_M4_*` rollbacks, `test_qwen4_kernels` **426/426 PASS**.
  - **`m4-cache-proptest` (`c4a8f31` + `ee8c79d`):** Added `Test 12` in `tests/test_cache.cpp` (300 deterministic traces / 9,600 steps over 4–8 page pools mixing Inkling backoff + Qwen4 64-grid resumes, zero-leak `pages_used()` & COW invariance).
  - **Stage 4A Gate (`fleetq #16160`, `main` @ `6669066`):** Release `-DDYNAMO_WERROR=ON` 0 warnings, `ctest` **13/13 PASS** (`131.97s`), `check_kernel_prefixes.sh` OK (`104` decls), `pytest tools/tests/` `110 passed, 1 skipped`.
- **Milestone 4 Stage 4B (`3be4b49`, `fleetq #16173` gate PASS, `m4-reviewer-4b` SIGN-OFF):**
  - **`m4-engine-speed` (`b4a02cb`):** Wired complete NAX prefill (`hc_read`, `encode_ple`, `encode_mtp` + `"M4NA"` `build_fp` salt), `HeadScreen` inside greedy MTP drafts, Commit+Next-Draft frame fusion (`cached_mtp_valid` skipping Frame 1 when `S/t0/k` match), batched `gdn_conv_batch` / `ple_conv_batch` / `kv_append_batch` in `decode_batch`, `DYNAMO_NO_M4_*` rollbacks, and randomized property Tests 20–24 (`1,831` checks in `test_qwen4_forward`, `2,295` drafts `0`-bit identical to unfused MTP, `99/99` batched slots `0`-bit exact vs `B=1`).
  - **Stage 4B Gate (`fleetq #16173`, `main` @ `3be4b49`):** Release `-DDYNAMO_WERROR=ON` 0 warnings, `ctest` **13/13 PASS** (`140.41s`), `check_kernel_prefixes.sh` OK (`104` decls), `pytest tools/tests/` `110 passed, 1 skipped` (`4.54s`).
- **Milestone 4 Stage 4C (`qwen4-v0.3.0` Full 35B Gates, `localeval`, & Chart Update, PASS):**
  - **35B G1/G2, `test_qwen4_1m`, Live Parity & Inkling Non-Regression (`fleetq #16174`):**
    - `test_qwen4_1m --test-1m`: **30/30 PASS** (`500K`/`1M` `cos=0.9999961`, `R=1==R=4` `0`-bit, `>8 GiB` 64-bit KV).
    - `3× golden-dump`: **`0`-bit canonical identity** (`short`).
    - G2 `KL21` vs HF BF16 (full M4 NAX prefill active, gate `<= 0.213097`): `short` (`n=501`) `mean_kl21 = 0.092996`, `top1 = 90.42%`, `nonfinite = 0` (**PASS**); `long` (`n=407`) `mean_kl21 = 0.023618`, `top1 = 92.14%`, `nonfinite = 0` (**PASS**).
    - Inkling non-regression (`verify_m1_parity.py --golden-cmp --reps 1`): **PASS** (`0`-bit canonical diff across `turbo-v5`, `p12`, `exl3`).
    - Live `dynamo-serve` `T=0`: `--spec off == --spec mtp` **10/10 exact match** (`hf-short-top20` 6 prompts + `143 / 2000 / 2051 / 32768`); `/metrics` reports `vllm:spec_decode_num_drafts_total 200`, `proposed 631`, `accepted 357`, `dynamo_ple_gather_seconds 0.327190`, `dynamo_model_info{family="qwen4",format="v2"} 1`.
  - **Official `localeval` Benchmarks (`fleetq #16175`; *note: `macmon` binary unavailable on `$PATH`, so clock/temp telemetry is absent*):**
    - M4 `--spec mtp` (`2026-12-06T05:06`, `/opt/code/deepeval/results/20261206-050639-adhoc-dynamo-v2-m4-qwen4-mtp-speed/result.json`, `unanimis` `e6dc44bc-9ffd-4363-ae34-533669941696`, `gen=256`): `125t` `pf=696 dec=72.4 (peak 114.0, max 121.3)`, `1002t` `pf=2927 (marg 5414) dec=73.2 (peak 103.1)`, `4098t` `pf=3135 (marg 3208) dec=69.1 (peak 91.4)`, `16665t` `pf=2620 (marg 2486) dec=72.0 (peak 89.6)`, `33891t` `pf=2445 (marg 2297) dec=68.5 (peak 90.3)`, `4-stream` **`agg=108.5`**, `16-stream` **`agg=132.7 tok/s`**.
    - M4 `--spec mtp` `GSM8K-25` (`2026-12-06T05:09`, `/opt/code/deepeval/results/20261206-050933-adhoc-dynamo-v2-m4-qwen4-mtp-gsm8k/result.json`, `unanimis` `3f2264e1-5595-435c-bc45-9411c8f5d35d`): **`gsm8k_flexible = 0.960`** (`gsm8k_bare_number = 0.880`), `25/25`, `0` errors, `0` truncated, `decode = 71.4 tok/s`, `TTFT = 0.28s`, wall **`34.5s`** (vs M3 `43.3s` and M2 `136.7s`, `3.96x` faster).
    - M4 `--spec off` (`2026-12-06T05:10`, `/opt/code/deepeval/results/20261206-051021-adhoc-dynamo-v2-m4-qwen4-off-speed/result.json`, `unanimis` `2fccf0e3-ffb6-4c35-8aed-efb5cde83e5c`, `gen=128`): `121t` `pf=731 dec=64.1 (peak 65.5)`, `1002t` `pf=2946 (marg 5063) dec=62.4 (peak 64.7)`, `4098t` `pf=2863 (marg 2833) dec=61.7 (peak 63.9)`, `4-stream` **`agg=95.9`**, `16-stream` **`agg=114.1 tok/s`**.
  - **README & Chart (`AGENTS.md §7`):** Updated `docs/assets/benchmarks.svg` and `README.md` with M4 (`qwen4-v0.3.0`) stats and deleted temporary `.worktrees/logs/`.

## Open Questions / Remaining Items

1. Archival of `/opt/code/inkling-2-mini-dynamo` (remains untouched read-only until explicit user sign-off).
2. Resolve G3 (SGLang `Qwen4-35B-A3B-FP8` golden fixture if/when an SGLang image supporting Qwen4 is brought up).
3. Optional follow-ups: `Qwen/Qwen4-35B-A3B` BF16 -> NVFP4/EXL3 packer (note: `B=1` single-stream decode is DRAM-BW bound at ~35 GB wired FP8/BF16 weights; NVFP4/EXL3 cuts wired footprint ~2x); MTP multi-page branched resume (`P0` last-row dependency); `macmon` installation for thermal/clock logging.

## Next Steps

1. Milestone 4 (`qwen4-v0.3.0`) is complete; ready for user direction on BF16/NVFP4/EXL3 repacks, SGLang G3 parity, or archiving `/opt/code/inkling-2-mini-dynamo`.

## Reverted Losers (Do Not Retry)

- Inkling carry-over (`v0.18.0`): `L1 EXL3 R=2,3 Ind98`, `L2 in_proj_split_v18/unified_v18`, `L3 dflash_v018_*_pf{2,4}`.
- M4 Stage 4A kernel microbenchmarks (measured, kept on M3 paths): `R=1` `NR=2` GEMV on `[4096->2048]` (`0.947x`), `[2048->2048]` (`1.02–1.05x`), `[2048->8192]` (`1.001x`), `lm_head` (`1.007x`); `t4`/2D MoE at `R <= 4` (`0.79x–0.92x` vs M3 `RMAX=4`).

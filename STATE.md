# STATE.md — `dynamo` (v2, multi-model)

**Last Updated:** 2026-12-04
**Branch:** `main` (verified at `e31f3de`, tagged `v2.0.0-m1`)

## Current Focus

**Milestone 1 (`v2.0.0-m1` — Inkling-2-Mini v0.18.0 migration & parity gate): COMPLETE, awaiting user sign-off.**
All parity, determinism, `1M` context, OpenAI/Prometheus contract, `localeval`, and matched-MHz A-B-B-A speed gates pass with zero regressions. `/opt/code/inkling-2-mini-dynamo` remains untouched and read-only until explicit user sign-off.

## Completed & Key Decisions

- **Phase 0 (`94d8d95`):** Multi-model architecture blueprint ([docs/plans/2026-12-04-dynamo-v2-roadmap.md](docs/plans/2026-12-04-dynamo-v2-roadmap.md)) and Qwen4 math contracts ([docs/plans/2026-12-04-qwen4-math-contracts.md](docs/plans/2026-12-04-qwen4-math-contracts.md)); `unanimis` `0b1b1456-6fd7-477a-94c3-d26b49f95b28`. Approved by user.
- **Milestone 1 (`4eb001b`..`e31f3de`):** Migrated `inkling-2-mini-dynamo` (`v0.18.0` @ `86d9fd8`) into modular v2 layout (`include/dynamo/`, `src/{metal,format,kernels,cache,tokenizer,server}/`, `src/models/{registry.cpp,inkling2/,qwen4/}`, `shaders/{common,inkling2}/`, `tools/`, `tests/`). Release `-DDYNAMO_WERROR=ON` builds with zero C++, ObjC++, Metal, or linker warnings.

## Verification Gates (`main` @ `e31f3de`)

- **Build, `ctest`, Python (`fleetq #15729`):** Release `-DDYNAMO_WERROR=ON` 0 warnings; `ctest --output-on-failure` **9/9 PASS** (`107.63s`: `test_cache`, `test_format`, `test_metal_runtime`, `test_registry`, `test_server_contract`, `test_tokenizer`, `inkling2/test_kernels_attn`, `inkling2/test_kernels_moe`, `inkling2/test_model_forward`); `./scripts/check_kernel_prefixes.sh` OK; `pytest tools/tests/` `43 passed, 1 skipped` (`0.54s`).
- **Golden Bit-Exactness & `KL21` (`fleetq #15732`):**
  - `test_model_forward --gpu`: PASS.
  - `golden-cmp` (3x old `v0.18.0` vs new on unmodified `turbo-v5`, `p12`, `exl3`): 0-bit canonical diff; all 3 bundle `sha256` unchanged.
  - `KL21`: `p12` `0.006295` (`top1=97.68%`, `0/364`), `turbo-v5` `0.008687` (`top1=96.79%`, `0/364`), `exl3` `0.053865` (`top1=90.91%`, `3/364`).
  - `T=0` spec parity (`off == dflash`): `9/9` 0-bit diff.
- **`1M` Context (`fleetq #15755`):** `test_kernels_attn --test-1m` PASS (`BF16 cos@500K=1.00000 cos@1M=1.00000 non_fin=0 R1==R4_mm=0`; `WHT-Q4 cos@500K=0.99859 cos@1M=0.99852 non_fin=0 R1==R4_mm=0`).
- **OpenAI & Prometheus Contract (`fleetq #15756`):** `/v1/models` (`max_model_len=32768`), `/server_info` (`model_family=inkling2`, `bundle_format_version=1`), `/slots` (`16`), `/metrics` (`vllm:spec_decode_*` omitted when `--spec off`, present when `--spec dflash`, `dynamo_model_info{family="inkling2",format="v1"} 1`); `[turbo-v5 Mode B T=1.0 B=4]` `298.0 tok/s`, `[turbo-v5 WHT-Q4 T=0 B=4]` `210.0 tok/s`.
- **Interleaved Cross-Binary A-B-B-A (`A=v0.18.0`, `B=dynamo v2`, drop cycle 0):**
  - `fleetq #15765` `turbo-v5` (`macmon med=1605MHz p90=1617MHz temp=59.3->97.3C pwr_med=42.3W`): `128 dec` `69.5 -> 69.6 tok/s (+0.06%)`, `4K pf` `3891.8 -> 4373.9 tok/s (+12.39%)`.
  - `fleetq #15765` `exl3 c=16 1K` (`macmon med=1280MHz p90=1416MHz temp=62.2->81.2C pwr_med=39.2W`): `agg_dec` `278.8 -> 287.4 tok/s (+3.10%)`.
  - `fleetq #15770` `WHT-Q4 32K` per-arm matched-MHz median: `old=141.69@1488MHz`, `new=142.83@1491MHz` (`raw_delta=+0.80%`, `clock_norm_delta=+0.60%`).
- **Official `localeval` Sweep & `GSM8K-25` (`fleetq #15770`, `turbo-v5`, `dflash2`):**
  - `speed` (`2026-12-04T16:54`, `/opt/code/deepeval/results/20261204-165444-adhoc-dynamo-v2-m1-turbo-v5-speed/result.json`, `unanimis` `25bdaa2a-d699-4130-bf08-7aea0928eaf3`, `macmon 172 samples: med=1611MHz p90=1617MHz temp=59.4->95.2C pwr med=48.2W max=99.4W`): `134t dec=141.1`, `1038t pf=3881 (marg 5722) dec=130.0`, `4127t pf=4674 (marg 5023) dec=120.5`, `16425t pf=4281 (marg 4163) dec=135.1`, `4-stream=238.2`, `16-stream=357.5 tok/s`.
  - `quality GSM8K-25` (`2026-12-04T16:55`, `/opt/code/deepeval/results/20261204-165542-adhoc-dynamo-v2-m1-turbo-v5-gsm8k/result.json`, `unanimis` `751962d6-c657-464d-96e4-b6bfc289453f`): `gsm8k_flexible=0.960`, `gsm8k_bare_number=0.920` (`25/25`, `0` errors, `0` truncated, wall `52.3s`).

## Open Questions / M2 Deferred Items

- **Awaiting explicit user sign-off** before archiving `/opt/code/inkling-2-mini-dynamo` and starting Milestone 2.
- Non-blocking M2 cleanup items flagged by `m1-reviewer`:
  1. `src/server/openai_api.cpp:707` hardcodes `"owned_by":"inkling-2-mini-dynamo"` in `/v1/models`.
  2. `src/main_serve.cpp:608-644` duplicates Inkling DFlash2 discovery already in `inkling2_backend.cpp`.
  3. `src/main_bench.cpp:374-383` (`run_info_mode`) checks tensor bounds against `hdr.data_offset` without branching on `kTensorUnwired`.
  4. `src/models/registry.cpp:127` lacks overflow-safe `range_within` on `json_meta_offset + json_meta_bytes`.
- Phase 0 `⚠` contract items (MTP / QSA-tie / system-merge) in `docs/plans/2026-12-04-qwen4-math-contracts.md` to be resolved against HF golden logits in M2.

## Next Steps

1. Present Milestone 1 parity report and obtain user sign-off to archive `/opt/code/inkling-2-mini-dynamo`.
2. Address the four M2 cleanup items above and begin Milestone 2 (`Qwen4-35B-A3B-FP8` `v0.1.0` bit-verified MVP).

## Reverted Losers (Do Not Retry)

- Inkling carry-over (`v0.18.0`): `L1 EXL3 R=2,3 Ind98`, `L2 in_proj_split_v18/unified_v18`, `L3 dflash_v018_*_pf{2,4}`.

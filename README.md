# dynamo

**Pure native C++20 / Objective-C++20 + Metal 4.0 NAX multi-model inference engine for Apple Silicon.**

Zero Python, zero MLX, and zero garbage collection in the serving hot path — compiled directly against Metal 4.0 (`MTL4CommandQueue`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `mpp::tensor_ops` NAX), unified memory bandwidth, and `F_NOCACHE` NVMe SSD I/O on **Apple M5 Max (18-Core CPU / 40-Core GPU NAX / 128 GB Unified Memory)**.

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="dynamo Benchmarks — Qwen4-35B-A3B-FP8 and Inkling-2-Mini on Apple M5 Max" width="100%" />
</p>

---

## Benchmarks (Apple M5 Max · 128 GB Unified Memory · macOS)

All numbers were measured with [`localeval`](https://github.com/jkuepker/deepeval) over streamed OpenAI HTTP (`/v1/completions` and `/v1/chat/completions`) using nonce-prefixed cold prompts (3 reps + 1 warmup) and pinned `GSM8K-25` (`T = 0`), with GPU clocks and chassis temperatures logged via `macmon pipe -i 250` on M5 runs (`1564–1615 MHz` median GPU clock, `1613–1617 MHz` p90, `69.7–89.8 °C` median GPU).

### 1. `Qwen/Qwen4-35B-A3B-FP8` (`qwen4-v0.4.0` · BF16 + 128×128 Block-FP8 MoE · BF16 KV)

`36.119 GiB` wired weights (`35.270 GiB` trunk + `0.849 GiB` `mtp.layers.0`) + `19.074 GiB` unwired demand-paged N-gram PLE (`0 B` in `MTLResidencySet`) + unwired demand-paged KV (`23,232 B/tok`, `22.69 GiB` at `1M`).

| Phase & Config | Prefill `128 / 1K / 4K / 16K / 32K` *(Marg tok/s)* | Decode `128 / 1K / 4K / 16K / 32K` *(Peak tok/s)* | `c=4` / `c=16` Agg | `GSM8K-25` *(Score · Decode · Wall)* |
| :--- | :---: | :---: | :---: | :---: |
| **M2 Baseline** *(IEEE-strict · `--spec off` · `gen=128`)* | `160 / 155 / 141 / — / —` *(`— / 154 / 136`)* | `47.5 / 39.5 / 32.3 / — / —` | `12.8 / 12.9 tok/s` | `96%` *(`—` · `136.7 s`)* |
| **M3 `--spec off`** *(NAX prefill + Split-KV + `HeadScreen` · `gen=128`)* | `652 / 1,513 / 1,492 / — / —` *(`— / 1,849 / 1,487`)* | `60.2 / 60.2 / 59.5 / — / —` *(`61.6 / 61.6 / 60.7`)* | `79.8 / 83.7 tok/s` | — |
| **M3 `--spec mtp`** *(NAX + `B=1..16` + `mtp.layers.0` · `gen=256`)* | `585 / 1,030 / 1,190 / 1,053 / 1,030` *(`— / 1,149 / 1,253 / 1,015 / 1,010`)* | `65.0 / 68.1 / 66.3 / 66.9 / 65.3` *(`87.3 / 95.3 / 99.9 / 100.6 / 91.0`)* | `88.8 / 99.7 tok/s` | `96%` *(`69.1 tok/s` · `43.3 s`)* |
| **M4 `--spec off`** *(Roofline GEMV/MoE/HC + Batch Conv/KV · `gen=128`)* | `731 / 2,946 / 2,863 / — / —` *(`— / 5,063 / 2,833`)* | `64.1 / 62.4 / 61.7 / — / —` *(`65.5 / 64.7 / 63.9`)* | `95.9 / 114.1 tok/s` | — |
| **M4 `--spec mtp`** *(Full NAX + Fused Commit-Draft · `gen=256`)* | `696 / 2,927 / 3,135 / 2,620 / 2,445` *(`— / 5,414 / 3,208 / 2,486 / 2,297`)* | `72.4 / 73.2 / 69.1 / 72.0 / 68.5` *(`114.0 / 103.1 / 91.4 / 89.6 / 90.3`)* | `108.5 / 132.7 tok/s` | `96%` *(`71.4 tok/s` · `34.5 s`)* |
| **M5 `--spec off`** *(2K Pass + NAX QSA + 2D GEMV + Batch QSA/Screen · `gen=256`, `1615 MHz`)* | **`786 / 3,304 / 3,822 / — / —`** *(**`— / 5,920 / 4,022`**)* | `63.0 / 63.7 / 62.2 / — / —` *(`65.2 / 64.9 / 63.2`)* | **`115.5 / 154.3 tok/s`** | — |
| **M5 `--spec mtp`** *(Default · Q4-g64 Draft Head + Overlapped PLE + `*_all` Replay · `gen=256`, `1564–1597 MHz`)* | **`794 / 3,056 / 3,632 / 3,187 / 2,962`** *(**`— / 5,058 / 3,870 / 3,065 / 2,773`**)* | **`77.1 / 77.9 / 75.7 / 77.0 / 72.9`** *(**`105.1 / 106.7 / 106.7 / 106.6 / 93.4`**, `118.2` max)* | **`112.0 / 140.1 tok/s`** | **`96%`** *(**`79.2 tok/s`** · **`32.9 s`**)* |

#### Live `1M` Context NIAH Ladder (`--max-model-len 1048576 --kv-dtype bf16 --spec mtp`)

| Context Target | Prompt Tokens | End-to-End Throughput *(incl. gen)* | Wall Time | Host Available RAM *(post-call)* | Passkey Retrieval |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `70K` | `65,310` | **`971.6 tok/s`** | `67.22 s` | `16.76 GiB` | **PASS** |
| `140K` | `130,562` | **`941.5 tok/s`** | `138.67 s` | `17.94 GiB` | **PASS** |
| `281K` | `262,562` | **`915.7 tok/s`** | `286.74 s` | `18.25 GiB` | **PASS** |
| `1M` | `922,562` | **`681.2 tok/s`** | `1,354.26 s` | `19.00 GiB` | **PASS** |

---

### 2. `thinkingmachines/Inkling-2-Mini` (`v2.0.0-m1` · `turbo-v5` + `DFlash2` · `BF16` KV)

| Config (`Size`) | Prefill `128 / 1K / 4K / 16K` *(Marg tok/s)* | Decode `128 / 1K / 4K / 16K` *(Peak tok/s)* | `c=4` / `c=16` Agg | `GSM8K-25` *(Score · Decode · TTFT · Wall)* |
| :--- | :---: | :---: | :---: | :---: |
| **M1 `turbo-v5` + `DFlash2`** *(`16.2 GB` · 64K ctx)* | `1,215 / 3,881 / 4,674 / 4,281` *(`— / 5,722 / 5,023 / 4,163`)* | `141.1 / 130.0 / 120.5 / 135.1` *(`236.3 / 196.8 / 212.4 / 211.2`)* | `238.2 / 357.5 tok/s` | `96%` *(`170.6 tok/s` · `0.171 s` · `52.3 s`)* |

---

## Architecture Highlights

- **Shared Zero-Overhead Core (`src/{metal,format,kernels,cache,tokenizer,server}/`):** Virtual dispatch strictly at startup, request admission, and step boundaries — zero virtual calls, zero `std::function`, zero per-layer heap allocation, and zero string lookups inside layer/kernel hot loops.
- **Self-Describing `.dynamo` v1/v2 Bundles (`include/dynamo/format.hpp`):** Auto-detects `Inkling2` (backwards-compatible with v1 bundles) and `Qwen4` (v2 bundles with separate wired and unwired `F_NOCACHE`-free page-cache `mmap` slabs and a 16 KiB boundary before trailing MTP tensors).
- **Precision & Speculation Invariants:**
  - Strict Metal 4 NAX operand pairing (`bfloat` with `bfloat`/`int8`/`int4`/`int2`; `fp8_e4m3` with `half` + `|x| <= 65504` Path B `bfloat` fallback; IEEE-strict `-fno-fast-math` for decode/verify/GDN/QSA/sampling).
  - Exact **`T = 0` `spec off == spec on` 0-bit parity**: DeltaNet commit-by-replay (`gdn_state[2]` ping-pong + 7-row input tape), Mode B zero-bias rejection resampling (`T > 0`), and `vllm:spec_decode_*` Prometheus metrics emitted only when speculation is enabled.
- **Continuous Batching & Two-Tier Prefix Cache:** Up to `B = 16` batched decode interleaved with `busy_chunk` prefill, plus RAM + `F_NOCACHE` NVMe SSD radix prefix caching with full recurrent state snapshots (SWA/conv rings for Inkling2; FP32 DeltaNet + PLE + QSA states on the 64-token grid for Qwen4).

---

## Build, Test & Serve

```zsh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DDYNAMO_WERROR=ON
cmake --build build -j"$(sysctl -n hw.ncpu)"
(cd build && ctest --output-on-failure)
```

Serve `Qwen4-35B-A3B-FP8` (auto-detects family, tokenizer, and `SpecMode::Mtp` from the `.dynamo` v2 header):

```zsh
./build/dynamo-serve \
  --model /path/to/qwen4-35b-a3b-fp8.dynamo \
  --tokenizer-dir /path/to/Qwen4-35B-A3B-FP8 \
  --max-model-len 65536
```

Rollback environment flags (`AGENTS.md §7`): M3 (`DYNAMO_NO_M3_NAX_PREFILL=1`, `DYNAMO_NO_M3_BATCH_DECODE=1`, `DYNAMO_NO_M3_HEAD_SCREEN=1`, `DYNAMO_NO_M3_MTP=1`); M4 (`DYNAMO_NO_QW4_M4_SMALL_N=1`, `DYNAMO_NO_QW4_M4_MOE_2D=1`, `DYNAMO_NO_QW4_M4_HC_FUSE=1`, `DYNAMO_NO_M4_NAX_ALL=1`, `DYNAMO_NO_M4_FAST_MTP=1`, `DYNAMO_NO_M4_BATCH_CONV=1`); M5 (`DYNAMO_NO_QW4_M5_NAX_OPT=1`, `DYNAMO_NO_QW4_M5_GEMV_2D=1`, `DYNAMO_NO_QW4_M5_BATCH_SCREEN=1`, `DYNAMO_NO_QW4_M5_Q4_DRAFT=1`, `DYNAMO_NO_QW4_M5_FUSE_NORM_ROPE=1`, `DYNAMO_NO_QW4_M5_REPLAY_ALL=1`, `DYNAMO_NO_M5_PASS2048=1`, `DYNAMO_NO_M5_NAX_QSA=1`, `DYNAMO_NO_M5_PLE_OPT=1`, `DYNAMO_NO_M5_BATCH_SCREEN=1`, `DYNAMO_NO_M5_MTP_Q4_HEAD=1`, `DYNAMO_NO_M5_FUSE_NORM_ROPE=1`, `DYNAMO_NO_M5_REPLAY_ALL=1`).

---

## Latest Verification (`qwen4-v0.4.0`)

- **Build & C++ / Metal / Python Tests (`fleetq #16278` on `main` @ `4ade3b7`):** Release `-DDYNAMO_WERROR=ON` `0` warnings; `ctest` **13/13 PASS** (`176.79s`, incl. `test_qwen4_forward` 2,574 checks, `test_qwen4_kernels` 624 checks, `test_qwen4_nax` 371 checks); `check_kernel_prefixes.sh` OK (`131` declarations); `pytest tools/tests/` `110 passed, 1 skipped` (`9.42s`).
- **Qwen4 35B G1 & G2 (`fleetq #16279`):** `test_qwen4_1m --test-1m` **30/30 PASS** (`500K`/`1M` `cos = 0.9999961`); `3x golden-dump` `0`-bit deterministic; G2 `KL21` (`<= 0.213097` threshold): `short` (`n=501`) **`0.092996`** (`top1 = 90.42%`, `0` nonfinite), `long` (`n=407`) **`0.023618`** (`top1 = 92.14%`, `0` nonfinite).
- **Live `off == mtp` `T=0` Parity (`fleetq #16279`):** **10/10 exact match** across short prompts + `143 / 2000 / 2051 / 32768` contexts; `/metrics` omits `vllm:spec_decode_*` when `off` and records `vllm:spec_decode_num_drafts_total 161`, `proposed 482`, `accepted 263` when `mtp`.
- **Official `localeval` + `macmon` Sweep (`fleetq #16295`):** `--spec mtp` speed (`1564 MHz` med / `1613` p90, `89.8 °C`) `da4e3c4b-3911-41b8-af3a-717057888d80`, `GSM8K-25` (`96%` @ `79.2 tok/s`, `32.9 s` wall, `1596.5 MHz` med, `69.7 °C`) `f45fa331-d81b-44b2-96cf-bc0329aa0775`, `--spec off` speed (`1615 MHz` med / `1617` p90, `82.9 °C`) `94f57e4e-7c3a-45a1-a9cb-b9928552f5a8`.
- **Inkling2 Parity (`fleetq #16279`):** `verify_m1_parity.py --golden-cmp` **0-bit PASS** across `turbo-v5`, `p12`, and `exl3`.

# dynamo

**Pure native C++20 / Objective-C++20 + Metal 4.0 NAX multi-model inference engine for Apple Silicon.**

Zero Python, zero MLX, and zero garbage collection in the serving hot path — compiled directly against Metal 4.0 (`MTL4CommandQueue`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `mpp::tensor_ops` NAX), unified memory bandwidth, and `F_NOCACHE` NVMe SSD I/O on **Apple M5 Max (18-Core CPU / 40-Core GPU NAX / 128 GB Unified Memory)**.

<p align="center">
  <img src="docs/assets/benchmarks.png" alt="dynamo Benchmarks — Qwen4-35B-A3B and Inkling-2-Mini on Apple M5 Max" width="100%" />
</p>

---

## Benchmarks (Apple M5 Max · 128 GB Unified Memory · macOS)

All numbers were measured with [`localeval`](https://github.com/jkuepker/deepeval) over streamed OpenAI HTTP (`/v1/completions` and `/v1/chat/completions`) using nonce-prefixed cold prompts (3 reps + 1 warmup) and pinned `GSM8K-25` (`T = 0`), with GPU clocks and chassis temperatures logged via `macmon pipe -i 250` (M5 / P6B: `1542.5–1616 MHz` med; P6F: `1507–1617 MHz` med; P6G `qwen4-v1.0.0`: `1493–1617 MHz` med; P6H `qwen4-v1.1.0`: `1517–1617 MHz` med; P6I `qwen4-v1.2.0`: `1614.0–1617.0 MHz` med / `1617.0 MHz` p90 / `80.5–90.1 °C` med across every sweep).

### 1. `Qwen/Qwen4-35B-A3B` (`qwen4-v1.2.0` · `DynamoQ`, `FITQ-5.00bpw`, & `FP8-Block128` + `NAX-Draft-16` / `DFlash2` / `MTP` / `Suffix` · BF16 KV)

- **FP8 bundle (`.dynamo` v2):** `36.119 GiB` wired (`35.270 GiB` trunk + `0.849 GiB` `mtp.layers.0`) + `19.074 GiB` unwired demand-paged N-gram PLE (`0 B` in `MTLResidencySet`) + unwired demand-paged KV (`23,232 B/tok`, `22.69 GiB` at `1M`).
- **DynamoQ bundle (`.dynamo` v2, `-32.3%` wired RAM):** `24.456 GiB` (`26.260 GB`) wired (40L `gate/up` LDLQ `WHT-INT4-g128` + 40L `down_proj` & non-routed `WHT-INT8-g128` + BF16 `mtp.layers.0`, `24.88 GiB` with `0.424 GiB` DFlash2-6.00bpw drafter) + `19.372 GiB` (`20.800 GB`) unwired demand-paged `Fitq_Int8Row` PLE (`--prefault-unwired`).
- **FITQ-5.00bpw + DFlash2-6.00bpw (`-39.7%` wired RAM):** `21.350 GiB` wired trunk (`21.775 GiB` with `0.424 GiB` DFlash2-6.00bpw drafter) + `19.372 GiB` unwired demand-paged `int8row` PLE.

| Phase & Config | Prefill `128 / 1K / 4K / 16K / 32K` *(Marg tok/s)* | Decode `128 / 1K / 4K / 16K / 32K` *(Peak tok/s)* | `c=4` / `c=16` Agg | `GSM8K-25` *(Score · Decode · Wall)* |
| :--- | :---: | :---: | :---: | :---: |
| **M2 Baseline** *(IEEE-strict · `--spec off` · `gen=128`)* | `160 / 155 / 141 / — / —` *(`— / 154 / 136`)* | `47.5 / 39.5 / 32.3 / — / —` | `12.8 / 12.9 tok/s` | `96%` *(`—` · `136.7 s`)* |
| **M3 `--spec off`** *(NAX prefill + Split-KV + `HeadScreen` · `gen=128`)* | `652 / 1,513 / 1,492 / — / —` *(`— / 1,849 / 1,487`)* | `60.2 / 60.2 / 59.5 / — / —` *(`61.6 / 61.6 / 60.7`)* | `79.8 / 83.7 tok/s` | — |
| **M3 `--spec mtp`** *(NAX + `B=1..16` + `mtp.layers.0` · `gen=256`)* | `585 / 1,030 / 1,190 / 1,053 / 1,030` *(`— / 1,149 / 1,253 / 1,015 / 1,010`)* | `65.0 / 68.1 / 66.3 / 66.9 / 65.3` *(`87.3 / 95.3 / 99.9 / 100.6 / 91.0`)* | `88.8 / 99.7 tok/s` | `96%` *(`69.1 tok/s` · `43.3 s`)* |
| **M4 `--spec off`** *(Roofline GEMV/MoE/HC + Batch Conv/KV · `gen=128`)* | `731 / 2,946 / 2,863 / — / —` *(`— / 5,063 / 2,833`)* | `64.1 / 62.4 / 61.7 / — / —` *(`65.5 / 64.7 / 63.9`)* | `95.9 / 114.1 tok/s` | — |
| **M4 `--spec mtp`** *(Full NAX + Fused Commit-Draft · `gen=256`)* | `696 / 2,927 / 3,135 / 2,620 / 2,445` *(`— / 5,414 / 3,208 / 2,486 / 2,297`)* | `72.4 / 73.2 / 69.1 / 72.0 / 68.5` *(`114.0 / 103.1 / 91.4 / 89.6 / 90.3`)* | `108.5 / 132.7 tok/s` | `96%` *(`71.4 tok/s` · `34.5 s`)* |
| **M5 `--spec off`** *(2K Pass + NAX QSA + 2D GEMV + Batch QSA/Screen · `gen=256`, `1615 MHz`)* | **`786 / 3,304 / 3,822 / — / —`** *(**`— / 5,920 / 4,022`**)* | `63.0 / 63.7 / 62.2 / — / —` *(`65.2 / 64.9 / 63.2`)* | **`115.5 / 154.3 tok/s`** | — |
| **M5 `--spec mtp`** *(Default FP8 · Q4-g64 Draft Head + Overlapped PLE + `*_all` Replay · `gen=256`, `1564–1597 MHz`)* | **`794 / 3,056 / 3,632 / 3,187 / 2,962`** *(**`— / 5,058 / 3,870 / 3,065 / 2,773`**)* | **`77.1 / 77.9 / 75.7 / 77.0 / 72.9`** *(**`105.1 / 106.7 / 106.7 / 106.6 / 93.4`**, `118.2` max)* | **`112.0 / 140.1 tok/s`** | **`96%`** *(**`79.2 tok/s`** · **`32.9 s`**)* |
| **P6B FITQ-5.00bpw `--spec off`** *(`21.35 GiB` wired · `gen=256`, `1615–1617 MHz`)* | `396 / 1,645 / 2,310 / — / —` *(`— / 3,010 / 2,658`)* | `54.4 / 54.7 / 53.2 / — / —` *(`55.6 / 55.3 / 54.3`)* | `93.3 / 113.3 tok/s` | — |
| **P6B FITQ-5.00bpw + DFlash2 (`suffix+dflash2`)** *(`21.78 GiB` wired · `gen=256`, `1606.5–1617 MHz`)* | `388 / 1,539 / 1,997 / 1,795 / 1,855` *(`— / 2,689 / 2,209 / 1,738 / 1,917`)* | `66.1 / 65.2 / 57.2 / 56.2 / 56.6` *(`104.7 / 122.6 / 73.7 / 89.6 / 107.0`*, `126.5` max) | `83.7 / 101.9 tok/s` | **`96%`** *(**`86.7 tok/s`** · **`34.9 s`**)* |
| **P6B FP8 + DFlash2 (`suffix+dflash2`)** *(`35.69 GiB` wired · `gen=256`, `1542.5–1611 MHz`)* | `734 / 2,563 / 2,607 / — / —` *(`— / 3,902 / 2,621`)* | `66.1 / 63.6 / 63.8 / — / —` *(`113.3 / 108.3 / 92.4`*, `131.0` max) | `95.9 / 121.7 tok/s` | — |
| **P6C DynamoQ `--spec off`** *(`24.46 GiB` wired · `gen=256`, `1204.5 med / 1457 p90 MHz`)* | `694 / 2,006 / 1,795 / — / —` *(`— / 2,735 / 1,741`)* | `68.3 / 65.1 / 67.4 / — / —` *(`71.4 / 69.7 / 72.3`)* | `111.4 / 143.0 tok/s` | — |
| **P6C DynamoQ `--spec mtp`** *(`24.46 GiB` wired · `gen=256`, `1151 med / 1294 p90 MHz`)* | `646 / 1,852 / 1,999 / 1,938 / 1,963` *(`— / 2,504 / 2,052 / 1,919 / 1,988`)* | **`88.8 / 85.4 / 88.7 / 90.0 / 84.3`** *(**`126.4 / 120.2 / 128.7 / 126.1 / 113.9`**, `144.9` max)* | `109.4 / 142.5 tok/s` | `96%` *(`92.9 tok/s` · `28.0 s`)* |
| **P6C DynamoQ + DFlash2 (`suffix+dflash2`)** *(`24.88 GiB` wired · `gen=256`, `1421 med / 1612 p90 MHz`)* | `769 / 2,290 / 2,409 / — / —` *(`— / 3,173 / 2,452`)* | `74.5 / 96.9 / 79.0 / — / —` *(`131.5 / 152.8 / 131.7`, `244.9` max)* | `119.4 / 134.6 tok/s` | `96%` *(`109.4 tok/s` · `25.0 s`)* |
| **P6E DynamoQ `--spec off`** *(`24.46 GiB` wired · `gen=256`, `1591 med / 1617 p90 MHz`)* | **`842 / 2,745 / 3,241 / — / —`** *(**`— / 4,009 / 3,440`**)* | **`82.1 / 84.7 / 83.9 / — / —`** *(**`84.6 / 86.8 / 85.0`**)* | **`156.4 / 195.3 tok/s`** | — |
| **P6E DynamoQ `--spec mtp`** *(`24.46 GiB` wired · `gen=256`, `1326.5 med / 1518 p90 MHz`)* | `782 / 2,312 / 2,370 / 2,304 / 2,283` *(`— / 3,178 / 2,389 / 2,284 / 2,262`)* | **`102.7 / 108.2 / 107.6 / 105.6 / 98.7`** *(**`132.7 / 157.8 / 172.0 / 149.5 / 137.9`**, `189.8` max)* | `134.8 / 172.0 tok/s` | `96%` *(`102.2 tok/s` · `25.2 s`)* |
| **P6E DynamoQ + DFlash2 (`suffix+dflash2`)** *(`24.88 GiB` wired · `gen=256`, `1609–1616 MHz`)* | `793 / 2,427 / 2,778 / — / —` *(`— / 3,382 / 2,914`)* | `93.2 / 94.5 / 86.7 / — / —` *(`172.6 / 139.0 / 152.4`, `192.1` max)* | `134.1 / 167.3 tok/s` | `96%` *(`126.9 tok/s` · `21.2 s`)* |
| **P6F DynamoQ `--spec off`** *(`24.46 GiB` wired · `gen=256`, `1545 med / 1617 p90 MHz`)* | **`792 / 2,819 / 2,907 / — / —`** *(**`— / 4,429 / 2,937`**)* | **`83.5 / 85.3 / 83.4 / — / —`** *(**`87.5 / 87.0 / 85.9`**)* | `148.8 / 186.5 tok/s` | — |
| **P6F DynamoQ `--spec mtp`** *(`24.46 GiB` wired · `gen=256`, `1507–1610 MHz`)* | **`791 / 2,717 / 3,040 / 2,596 / 2,488`** *(**`— / 4,098 / 3,163 / 2,478 / 2,392`**)* | **`98.1 / 101.3 / 101.9 / 105.6 / 101.9`** *(**`142.4 / 158.4 / 127.5 / 152.8 / 131.0`**, `182.3` max)* | `142.7 / 179.6 tok/s` | `96%` *(`105.4 tok/s` · `24.6 s`)* |
| **P6F DynamoQ + DFlash2 (`suffix+dflash2`)** *(`24.88 GiB` wired · `gen=256`, `1616–1617 MHz`)* | `837 / 2,588 / 2,808 / — / —` *(`— / 3,613 / 2,888`)* | `90.2 / 93.7 / 84.5 / — / —` *(`154.6 / 155.6 / 131.7`, **`244.5`** max)* | `133.7 / 171.1 tok/s` | **`96%`** *(**`131.1 tok/s`** · **`21.5 s`**)* |
| **P6G DynamoQ `--spec off`** *(`v1.0.0` · `R=16` GEMV + MoE Roofline · `1617 MHz`)* | `901 / 2,969 / 3,254 / — / —` *(`— / 4,368 / 3,359`)* | **`90.3 / 89.6 / 87.5 / — / —`** *(**`90.9 / 90.3 / 88.0`**)* | **`163.9 / 213.2 tok/s`** | — |
| **P6G DynamoQ `--spec mtp`** *(`v1.0.0` · `R=16` + `Q=1` MoE · `1493–1617 MHz`)* | `843 / 2,828 / 2,990 / 2,615 / 2,479` *(`— / 4,226 / 3,046 / 2,513 / 2,359`)* | **`113.1 / 111.9 / 109.9 / 111.0 / 108.9`** *(**`168.3 / 158.5 / 139.8 / 152.2 / 146.3`**, `202.4` max)* | **`149.6 / 190.6 tok/s`** | `96%` *(`115.8 tok/s` · `24.4 s`)* |
| **P6G DynamoQ + DFlash2 (`suffix+dflash2`)** *(`v1.0.0` · `1577.5–1613 MHz`)* | `831 / 2,574 / 2,767 / — / —` *(`— / 3,642 / 2,834`)* | `88.3 / 86.0 / 88.0 / — / —` *(`165.0 / 119.3 / 139.1`, `188.8` max)* | `133.6 / 165.1 tok/s` | **`96%`** *(**`132.3 tok/s`** · **`21.5 s`**)* |
| **P6G FP8 `--spec off`** *(`v1.0.0` · FP8 Roofline MoE · `1615 MHz`)* | **`816 / 3,319 / 3,841 / — / —`** *(**`— / 5,823 / 4,047`**)* | **`68.1 / 68.2 / 66.6 / — / —`** *(**`70.6 / 70.0 / 68.8`**)* | `117.9 / 145.9 tok/s` | — |
| **P6G FP8 `--spec mtp`** *(`v1.0.0` · thermally throttled `1264 med / 1443 p90 MHz`)* | `660 / 2,289 / 2,384 / — / —` *(`— / 3,478 / 2,418`)* | `69.1 / 70.2 / 70.3 / — / —` *(`102.6 / 98.6 / 103.5`, `111.3` max)* | `98.3 / 113.0 tok/s` | — |
| **P6H DynamoQ `--spec off`** *(`v1.1.0` · GDN/LM/Attn Fusion + 16K NAX · `1617 MHz`)* | `893 / 2,948 / 3,252 / — / —` *(`— / 4,325 / 3,367`)* | **`91.0 / 90.3 / 88.2 / — / —`** *(**`91.4 / 90.8 / 88.8`**)* | **`164.1 / 201.6 tok/s`** | — |
| **P6H DynamoQ `--spec mtp`** *(`v1.1.0` · `1517–1616 MHz`)* | `885 / 2,866 / 3,132 / 2,747 / 2,633` *(`— / 4,216 / 3,227 / 2,640 / 2,534`)* | **`119.5 / 119.8 / 111.6 / 117.9 / 112.9`** *(**`167.7 / 164.7 / 150.1 / 157.3 / 159.5`**, **`213.1`** max)* | **`160.5 / 202.6 tok/s`** | **`96%`** *(`124.2 tok/s` · `21.7 s`)* |
| **P6H DynamoQ + DFlash2 (`suffix+dflash2`)** *(`v1.1.0` · DFlash2 Fusion + `BM=16` · `1615 MHz`)* | `847 / 2,873 / 3,156 / — / —` *(`— / 4,375 / 3,259`)* | **`103.6 / 107.7 / 104.5 / — / —`** *(**`149.5 / 151.8 / 146.1`**, `175.5` max)* | **`155.5 / 202.6 tok/s`** | **`96%`** *(**`154.1 tok/s`** · **`19.4 s`**)* |
| **P6H FP8 `--spec off`** *(`v1.1.0` · `1615 MHz`)* | **`849 / 3,306 / 3,797 / — / —`** *(**`— / 5,658 / 3,985`**)* | **`68.5 / 68.5 / 67.9 / — / —`** *(**`70.9 / 70.0 / 69.3`**)* | `115.9 / 138.9 tok/s` | — |
| **P6H FP8 `--spec mtp`** *(`v1.1.0` · Cool `1613 MHz`)* | **`848 / 3,186 / 3,700 / — / —`** *(**`— / 5,258 / 3,904`**)* | **`76.1 / 79.0 / 77.5 / — / —`** *(**`98.3 / 97.7 / 102.6`**, `118.3` max)* | `116.0 / 148.3 tok/s` | — |
| **P6I DynamoQ `--spec off`** *(`v1.2.0` · `BM=16` Batch NAX + Fused GDN-Conv + PLE Batch · `1616 MHz`)* | `856 / 2,913 / 3,197 / — / —` *(`— / 4,469 / 3,297`)* | `88.4 / 88.0 / 86.0 / — / —` *(`90.7 / 90.4 / 88.3`)* | **`161.0 / 218.5 tok/s`** | — |
| **P6I DynamoQ `--spec mtp`** *(`v1.2.0` · `R<=4` LM-Head Argmax + Fused GDN-Conv · `1617 MHz`)* | `873 / 2,848 / 3,096 / — / —` *(`— / 4,196 / 3,182`)* | **`115.4 / 120.1 / 113.8 / — / —`** *(**`163.3 / 161.4 / 172.2`**)* | **`160.2 / 219.2 tok/s`** | **`96%`** *(`120.8 tok/s` · `67.6 s`)* |
| **P6I DynamoQ `--spec suffix+mtp`** *(`v1.2.0` · Tier-0 Suffix + MTP + Batch NAX · `1616 MHz`)* | `851 / 2,771 / 3,112 / — / —` *(`— / 4,140 / 3,235`)* | **`111.3 / 121.0 / 111.1 / — / —`** *(**`155.6 / 206.6 / 144.4`**)* | **`159.0 / 221.2 tok/s`** | **`96%`** *(`121.8 tok/s` · `67.3 s`)* |
| **P6I DynamoQ + DFlash2 (`suffix+dflash2`)** *(`v1.2.0` · Fused Commit-Draft + Top-16 Q4 · `1615 MHz`)* | `856 / 2,862 / 3,149 / — / —` *(`— / 4,299 / 3,247`)* | **`112.9 / 117.3 / 102.8 / — / —`** *(**`260.0 / 206.5 / 141.7`**)* | **`154.3 / 207.3 tok/s`** | **`96%`** *(**`145.2 tok/s`** · `57.4 s`)* |
| **P6I FP8 `--spec off`** *(`v1.2.0` · `1615 MHz`)* | **`852 / 3,242 / 3,812 / — / —`** *(**`— / 5,414 / 4,043`**)* | `66.6 / 67.4 / 66.5 / — / —` *(`69.9 / 69.2 / 68.6`)* | **`114.8 / 150.4 tok/s`** | — |
| **P6I FP8 `--spec mtp`** *(`v1.2.0` · `1614 MHz`)* | `766 / 3,030 / 3,607 / — / —` *(`— / 5,135 / 3,838`)* | **`78.3 / 77.7 / 77.2 / — / —`** *(**`119.5 / 104.8 / 98.0`**)* | **`114.3 / 149.0 tok/s`** | — |

#### Phase D: `NAX-Draft-16` Hardware-Aligned Drafter (Apple M5 Max, 35B Geometry)

Custom `BM=16` WHT-INT4-g128 4-layer dense speculative drafter (`--spec nax-draft-16 --draft-model <nd16.dynamo>`) with `R <= 16` branched tree verification (GDN/PLE/Attention/QSA + unbiased `T > 0` Mode B RRS + Tier-0 Suffix cascade) and PyTorch MPS/CPU distillation from `dynamo-bench --mode tap-dump` (`tools/train/nax_draft16/train.py`):

| Shortlist (`V_s`) | Weights | GPU Latency (`med / p90`) | Wall Latency (`med / p90`) | Effective BW | Verify Topology |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`32,768`** | `138.4 MiB` | **`0.918 / 0.926 ms`** | `1.056 / 1.077 ms` | `158.0 GB/s` | `R <= 16` branched (`<= 3` branch pts) |
| **`65,536`** | `171.5 MiB` | **`1.057 / 1.067 ms`** | `1.213 / 1.230 ms` | `170.2 GB/s` | `R <= 16` branched (`<= 3` branch pts) |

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

Rollback environment flags (`AGENTS.md §7`): M3 (`DYNAMO_NO_M3_NAX_PREFILL=1`, `DYNAMO_NO_M3_BATCH_DECODE=1`, `DYNAMO_NO_M3_HEAD_SCREEN=1`, `DYNAMO_NO_M3_MTP=1`); M4 (`DYNAMO_NO_QW4_M4_SMALL_N=1`, `DYNAMO_NO_QW4_M4_MOE_2D=1`, `DYNAMO_NO_QW4_M4_HC_FUSE=1`, `DYNAMO_NO_M4_NAX_ALL=1`, `DYNAMO_NO_M4_FAST_MTP=1`, `DYNAMO_NO_M4_BATCH_CONV=1`); M5 (`DYNAMO_NO_QW4_M5_NAX_OPT=1`, `DYNAMO_NO_QW4_M5_GEMV_2D=1`, `DYNAMO_NO_QW4_M5_BATCH_SCREEN=1`, `DYNAMO_NO_QW4_M5_Q4_DRAFT=1`, `DYNAMO_NO_QW4_M5_FUSE_NORM_ROPE=1`, `DYNAMO_NO_QW4_M5_REPLAY_ALL=1`, `DYNAMO_NO_M5_PASS2048=1`, `DYNAMO_NO_M5_NAX_QSA=1`, `DYNAMO_NO_M5_PLE_OPT=1`, `DYNAMO_NO_M5_BATCH_SCREEN=1`, `DYNAMO_NO_M5_MTP_Q4_HEAD=1`, `DYNAMO_NO_M5_FUSE_NORM_ROPE=1`, `DYNAMO_NO_M5_REPLAY_ALL=1`); Phase B (`DYNAMO_NO_P6B_FITQ_OPT=1`, `DYNAMO_NO_P6B_DF_OPT=1`, `DYNAMO_P6_DF_CUM_CUT`, `DYNAMO_NO_P6B_SUFFIX=1`, `DYNAMO_NO_P6B_DFLASH2=1`, `DYNAMO_NO_P6B_DF_WARM=1`, `DYNAMO_NO_P6B_TAP_FUSE=1`); Phase C (`DYNAMO_NO_P6C_DQ_NAX=1`, `DYNAMO_NO_P6C_DQ_I2_NAX=1`, `DYNAMO_NO_P6C_DQ_FUSED_WHT=1`, `DYNAMO_NO_P6C_DQ_SHARED_ROT=1`, `DYNAMO_P6_A8_PREFILL=1`, `DYNAMO_NO_P6C_DQ_MOE_DIRECT128=1`); Phase D (`DYNAMO_NO_P6D_TREE16=1`, `DYNAMO_NO_P6D_TREE_BRANCH=1`, `DYNAMO_P6D_BRANCH_THRESH`); Phase E (`DYNAMO_NO_P6E_SCHEDULE=1`, `DYNAMO_NO_P6E_DQ_HC_FUSE=1`, `DYNAMO_NO_P6E_FUSED_WHT=1`, `DYNAMO_NO_P6E_MOE_FUSED_DN=1`); Phase F (`DYNAMO_NO_P6F_DQ_NAX_BM16=1`, `DYNAMO_NO_P6F_MOE_DC_R1=1`, `DYNAMO_P6F_DQ_HEAD_SCREEN=1`, `DYNAMO_NO_P6F_DQ_HEAD_SCREEN=1`); Phase G (`DYNAMO_NO_P6G_GEMV_R16=1`, `DYNAMO_NO_P6G_MOE_OPT=1`, `DYNAMO_NO_P6G_ND16_ALIGN=1`); Phase H (`DYNAMO_NO_P6H_DF_OPT=1`, `DYNAMO_NO_P6H_GEMV_RO1=1`, `DYNAMO_NO_P6H_NAX_BM16=1`, `DYNAMO_NO_P6H_WIDE_BM16=1`, `DYNAMO_NO_P6H_DQ_NAX_OPT=1`, `DYNAMO_P6H_DQ_MOE_ZCG=1`, `DYNAMO_NO_P6H_DECODE_FUSE=1`); Phase I (`DYNAMO_NO_P6I_BATCH_NAX=1`, `DYNAMO_NO_P6I_GDN_CONV_FUSE=1`, `DYNAMO_NO_P6I_PLE_BATCH=1`, `DYNAMO_NO_P6I_DF_FUSE=1`, `DYNAMO_NO_P6I_DF_TOP16=1`, opt-in `DYNAMO_P6I_Q2_DRAFT=1`).

---

## Latest Verification (`qwen4-v1.2.0` · Phase I + `v1.1.0` / `v1.0.0` / `v0.9.0`)

- **Phase I (`qwen4-v1.2.0` Hybrid-Swarm Push, `d244e65`, `fleetq #17336, #17347, #17351, #17355`):** Release `-DDYNAMO_WERROR=ON` `0` warnings; `check_kernel_prefixes.sh` OK (`268` declarations); `ctest` **20/20 PASS** (`375.66 s`, incl. `test_qwen4_forward` `3,420/3,420 PASS`); `pytest tools/tests/` **`170 passed, 63 skipped`** (`7.89 s`, `TensorFold`); wired `BM=16` NAX into `decode_batch` (`B >= 6`, `c=16` ABBA `210.1–211.4 -> 223.3–224.8 tok/s` `off`), fused IEEE-strict `qw4_gdn_conv_recurrent{_batch}_gates` (`1.132x–1.193x` at `R=1/B=1`), parallel `ple_gather_rows` (`B >= 4`), `Commit+Ingest+Next-DFlash2-Draft` fusion + `head_q4_top16` (`kk == 7u`, `123.45 vs 122.50 tok/s` ABBA), and `qw4_dq_lm_head_argmax_i8` `R <= 4` (`1.061x–1.081x`); 35B `DynamoQ` G1 `3x` **bit-identical** (`short` & `long`), G2 `short KL21 = 0.108683` (`87.62%`) / `long = 0.058882` (`87.22%`, `0` nonfinite), G3 live HTTP `T=0` **`10/10` 0-bit parity across all 5 modes (`off == mtp == suffix+mtp == suffix+dflash2 == nax-draft-16`)** + `/metrics` PASS; cool `localeval` + `macmon` (`1614–1617 MHz`): **`221.2 tok/s` `c=16` `suffix+mtp`** (`121.0 tok/s` `1K`, `206.6` peak, `96% GSM8K`), **`219.2 tok/s` `c=16` `mtp`** (`120.1 tok/s` `1K`, `96% GSM8K`), **`218.5 tok/s` `c=16` `off`** (`4,469` `1K` marg pf, `+8.4%`), **`260.0 tok/s` peak / `117.3 tok/s` `1K` / `145.2 tok/s` `GSM8K` (`96%`) `suffix+dflash2`**, and **`150.4 tok/s` `c=16` `FP8 off`** (`+8.3%`).

- **Phase H (`qwen4-v1.1.0` Hybrid-Swarm Push, `2babc93`, `fleetq #17210..#17218`):** Release `-DDYNAMO_WERROR=ON` `0` warnings (`#17210`, `#17214`); `check_kernel_prefixes.sh` OK (`255` declarations); `ctest` **20/20 PASS** (`357.07 s`, `#17218`); `pytest tools/tests/` **`170 passed, 63 skipped`** (`TensorFold`) + **`59 passed, 1 skipped`** (`kev-serve`); `Qwen4DFlash2` `encode_block T=8` **`2.66x`** (`2,339.3 us`) & `encode_ingest` **`5.18x–9.08x`** (`+16.0%` live `gen-dump`, `0-bit`); dense `dyn_dq_gemm_nax G=64 Fused` `+10.7%..+19.4%` & 16 KiB 2-TG/core `qw4_dq_moe_nax_gate_up` **`3,653.5 / 3,390.8 tok/s` `1K/4K` prefill**; IEEE-strict `gdn_recurrent_gates` `1.25x–1.32x` & `dq_lm_head_argmax` `1.080x` (`dynamo-bench` `c=16` **`262.0 tok/s`**); 35B `cbf23ed` G1 `3x` **bit-identical**, G2 `short KL21 = 0.108683` / `long = 0.058882`, G3 `T=0` **`10/10` 0-bit parity across all 4 spec modes**; cool `localeval` + `macmon` (`1517–1617 MHz`): **`154.1 tok/s` `GSM8K-25`** (`96.0%`, **`19.4 s`** `suffix+dflash2`), **`124.2 tok/s` `GSM8K-25` (`mtp`)**, **`91.0 tok/s` `off`** (`c=16` `201.6`), **`119.5 / 117.9 / 112.9 tok/s` `128 / 16K / 32K mtp`** (`213.1` max, `c=16` `202.6`), and **`3,700 tok/s` `4K` `FP8 mtp`** (`c=16` `148.3`).

- **Phase G (`qwen4-v1.0.0` Hybrid-Swarm Push, `cf4f60c`, `fleetq #17072, #17090, #17095, #17096, #17097`):** Release `-DDYNAMO_WERROR=ON` `0` warnings; `check_kernel_prefixes.sh` OK (`241` declarations); `ctest` **20/20 PASS** (`321.89 s`, incl. `test_kernels_dq` `599/599` `R=1..16` `0-bit` rows-exact, `test_qwen4_dynamoq` `0-bit` rollback under `DYNAMO_NO_M3_NAX_PREFILL=1`, `test_qwen4_nax_draft16` `2,035,714` checks `cos = 0.999996` torch->C++ parity); `pytest tools/tests/` **`170 passed, 63 skipped`** (`TensorFold`) + **`59 passed, 1 skipped`** (`kev-serve`, `60/60` on `spark2` CUDA `#16937`); `NAX-Draft-16` live 35B acceptance raised **`7.5x` (`0.097 -> 0.726` drafted tok/step = `1.726` eff tok/step)** with `0-bit` `T=0` parity; 35B G1 `3x` short + long **bit-identical**; G2 `short KL21 = 0.108683` / `long = 0.058882` (`0` nonfinite); G3 live HTTP `T=0` **`10/10` 0-bit parity across all 4 spec modes** (`off == mtp == suffix+dflash2 == nax-draft-16`) + `/metrics` PASS; `dynamo-bench` `c=16 off` **`237.3 tok/s`**; `localeval` + `macmon` (`1493–1617 MHz`): **`132.3 tok/s` `GSM8K-25`** (`96.0%`, `21.5 s`, `suffix+dflash2`), **`90.3 tok/s` `off`** (`c=16` **`213.2 tok/s`**), **`113.1 / 111.0 / 108.9 tok/s` `128 / 16K / 32K mtp`** (`GSM8K-25 96.0%` @ **`115.8 tok/s`**), and **`68.2 tok/s` / `3,841` `4K` pf `FP8 off`**.

- **Phase F (`qwen4-v0.9.0` Hybrid-Swarm Push, `c654a86`, `fleetq #16852`, `#16861`, `#16862`):** Release `-DDYNAMO_WERROR=ON` `0` warnings; `check_kernel_prefixes.sh` OK (`234` declarations); `ctest` **20/20 PASS** (`259.75 s`, incl. `test_kernels_dq` `500/500` `BM=16` `2.0x–4.5x` speedup @ `R=8..16` and `test_qwen4_dynamoq` `1,206/1,206` `41.31 us` `R=1` `down_combine`); `pytest tools/tests/` **`169 passed, 57 skipped`** (`TensorFold`) + **`52 passed, 1 skipped`** (`kev-serve`, `53/53` on `spark2` CUDA `#16805`); 35B G1 `3x` **bit-identical**; G2 `short KL21 = 0.108683` / `long = 0.058882` (`0` nonfinite); G3 live `T=0` **`10/10` 0-bit parity across all 4 modes** (`off == mtp == suffix+dflash2 == nax-draft-16`) + `/metrics` PASS; `localeval` + `macmon` (`1507–1617 MHz`): **`131.1 tok/s` `GSM8K-25`** (`96.0%`, `21.5 s`, `suffix+dflash2`), **`85.3 tok/s` `1K off`** (`4,429` `1K` marg pf), **`101.9 tok/s` `32K mtp`** (`3,040` `4K` pf), **`105.4 tok/s` `GSM8K-25` `mtp`** (`96.0%`, `24.6 s`).
- **Phase E (`qwen4-v0.8.0` DynamoQ Performance Push, Stages E-1–E-6, `fleetq #16723`–`#16736`, `#16738`):** Release `-DDYNAMO_WERROR=ON` `0` warnings; `check_kernel_prefixes.sh` OK (`227` declarations); `ctest` **20/20 PASS** (`217.87 s`); `test_kernels_dq` **448/448 PASS** (`28.9–30.8 TFLOPS` NAX GEMM); `test_qwen4_dynamoq` **1,089/1,089 PASS** (`R=4` `135.14 us`, `R=8` `243.86 us`, `R=16` `456.24 us` fused MoE down+combine+hc); `pytest tools/tests/` **`169 passed, 13 skipped`** (`7.33 s`); 35B G1 `3x` **bit-identical**; G2 `short KL21 = 0.108683` / `long = 0.058882` (`0` nonfinite); G3 live `T=0` **`10/10` 0-bit parity** (`off == mtp == suffix+dflash2`) + `/metrics` PASS; paired ABBA sust decode `+7.8%` (`1K`) / `+13.2%` (`4K`); `localeval` + `macmon`: **`195.3 tok/s` `c=16`** (`off`, `3,241 tok/s` `4K` pf, `84.7 tok/s` `1K` dec), **`108.2 tok/s` `1K` / `98.7 tok/s` `32K` (`mtp`)**, **`126.9 tok/s` `GSM8K-25` (`96.0%`, `21.2 s`, `suffix+dflash2`)**.

- **Phase D (`NAX-Draft-16`, Stages D-1–D-4, `fleetq #16714`, `#16715`, `#16718`):** Release `-DDYNAMO_WERROR=ON` `0` warnings; `check_kernel_prefixes.sh` OK (`224` declarations); `ctest` **20/20 PASS** (`203.91 s`, incl. `test_qwen4_nax_draft16` `2,035,799` checks across `BM=16` NAX WHT-INT4 GEMM, `R<=16` branched Attention/QSA/GDN/PLE/KV parity, `T>0` Mode B RRS `submit()`, and Suffix+NAX-Draft-16 cascade); `pytest tools/tests/` **`219 passed, 3 skipped`** (`15.26 s`); tiny E2E distillation `accepted=8/120` (`31.5 ms`, `0-bit PASS`); 35B Qwen4 DynamoQ `--mode tap-dump` (`128` tok, `190.27 ms`) -> 4-step MPS QAT (`6.914 -> 5.553`, `127.7 MB`) -> `--probe-35b` (`steps=15, drafted=225, accepted=1`, **`0-bit PASS`**, `1074.1 ms`).
- **Build, C++, Metal & Python Tests (`fleetq #16698`, `fleetq #16658`):** Release `-DDYNAMO_WERROR=ON` `0` warnings; `ctest` **19/19 PASS** (`204.32 s`, incl. `test_kernels_dq`, `test_qwen4_dynamoq` `633/633`, `test_qwen4_forward`, `test_qwen4_kernels`, `test_qwen4_nax`, Inkling `test_model_forward`); `check_kernel_prefixes.sh` OK (`201` declarations); `pytest tools/tests/` **`210 passed, 3 skipped`** (`13.98 s`).
- **Qwen4 35B DynamoQ G1/G2/G3 & `GSM8K-25` (`fleetq #16698`, `#16700`, `#16701`):** G1 determinism `3/3` canonical bit-identical (`short` & `long`); G2 `KL21` (`short` **`0.108683`**, `top1 = 87.62%`, `conf_miss = 2/312`, `0` nonfinite **PASS** vs `<= 0.122996`; `long` `0.058882`, `top1 = 87.22%`, `0` nonfinite — remaining delta over `<= 0.025` is in 40L INT4 `gate/up` weights); G3 live `T=0` **`10/10` 0-bit parity** across all 5 modes (`off == suffix == mtp == dflash2 == suffix+dflash2`) + `/metrics` & `/server_info` (`quant="dynamoq"`) contracts PASS; `GSM8K-25` **`96.0%`** at **`109.4 tok/s`** (`suffix+dflash2`, `25.0 s`) and **`92.9 tok/s`** (`mtp`, `28.0 s`); same-host `dynamo-bench --prefault-unwired --spec off` `4K` prefill **`2,904.2 tok/s`** (`1.042x` FP8 `2,786.0`) and decode **`73.4 tok/s`** (`1.50x` FP8 `48.9`).
- **Inkling2 Parity (`fleetq #16565`):** `verify_m1_parity.py --golden-cmp` **0-bit PASS** across `turbo-v5`, `p12`, and `exl3`.
- **Official Cool `localeval` + `macmon` Sweep (`fleetq #16568`):**
  - `FITQ-5.00bpw + DFlash2` (`suffix+dflash2`): speed (`1606.5 MHz` med / `1616` p90, `89.8 °C`) `10da8a72-27f3-484f-b3cf-eefab5867fd8`; **`GSM8K-25` (`96%` @ `86.7 tok/s`, `34.9 s` wall, `1616 MHz` med / `1617` p90, `73.2 °C`)** `5737d262-b574-4278-ad88-4b7e81af1c8a`.
  - `FITQ-5.00bpw --spec off` (`1615 MHz` med / `1617` p90, `86.9 °C`): `41f0c0f6-a8eb-444a-8fbb-a6b5432c9f14`.
  - `FP8 + DFlash2` (`suffix+dflash2`, `1542.5 MHz` med / `1611` p90, `82.6 °C`): `574e6fb4-ca3f-4534-8bbd-f8ce800564ae`.

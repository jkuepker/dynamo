# STATE.md — `dynamo` (v2, multi-model)

**Last Updated:** 2026-12-04
**Branch:** `phase0-arch-blueprint` (worktree `.worktrees/arch-blueprint`)

## Current Focus

**Phase 0: Architecture Blueprint & Qwen4 Math Contracts, awaiting user approval.**
No implementation code (C++ / Metal / CMake / Python) exists yet. Phase 0 delivers documents only.

## Completed

1. **Git repository init:** `323450e` (`chore: initialize dynamo v2 repository`, `.gitignore`).
2. **Architecture blueprint:** `docs/plans/2026-12-04-dynamo-v2-roadmap.md`. It covers:
   - the target tree and CMake target graph, with per-family metallibs and the fast-math vs IEEE-strict filename rule
   - the zero-hot-path-overhead `ModelFamily` / `ModelBackend` / `ModelFactory` / `ModelRegistry` design
   - the `.dynamo` v2 format: 100% v1-compatible, with byte offsets proven by `static_assert` and an unwired slab
   - the parameterized `KVPoolGeometry` and the opaque `RecurrentStateSnapshot` codec
   - multi-backend tokenizer, template and reasoning-parser support
   - `dynamo-serve` auto-detection
3. **Qwen4 math contracts:** the authoritative source is `docs/plans/2026-12-04-qwen4-math-contracts.md`, which lands via the `phase0-qwen4-math-spec` merge. It is verified against all 33 HF safetensors headers, `config.json` and `modeling_qwen4_moe.py`.
   - Roadmap §9 summarizes it and lists the intentional deviations (§9.0):
     - rows-exact `R = 1..8`
     - fixtures in `tools/eval/golden/qwen4/`
     - KV and QSA unwired
   - The stale `confirm@M2.0` tags are removed. ⚠ remains only on the MTP fusion/positions/head, the multi-step chain, the QSA tie policy and the `reasoning_effort` system merge.
   - Architecture:
     - 40 layers: 30 Gated-DeltaNet + 10 gated full attention with a **Sparse QSA indexer** (`budget = 2048`, `compress_ratio = 4`, dense for `t ≤ 2050`)
     - **4-stream Hyper-Connections** (`hc_count = 4`, final mixer, no `model.norm`)
     - MoE: 256 experts, top-8, plus a shared expert
     - Layer-1 N-gram PLE
     - 1-layer MTP
   - Precision: BF16 dense. FP8 is used only for the routed experts (`FP8_Block128`) and the PLE table (`FP8_Embedding`, scalar scale `0x3BA8`). The `(1 + w)` norm is computed in FP32, never folded into BF16. `RMSNormGated` uses a sigmoid gate.
   - PLE table: `[160,003,584, 128]` FP8 = 19.074 GiB, on an unwired page-cached fd without `F_NOCACHE`. PLE state is the `[9, 8192]` dilation-3 conv history plus `ple_ngram_ctx` `I32[2]`, with resets on `248044` only.
   - Memory: wired weights are 35.270 GiB, or 36.119 GiB with MTP. At 1M the unwired KV is 20.00 GiB, plus 0.625 GiB of QSA keys, plus 2.0625 GiB with MTP.
   - Spec rollback is DeltaNet commit-by-replay, and resume uses the 64-token chunk grid.
   - Gates follow the standardized G0–G3 definitions in `AGENTS.md` §5.
4. **`AGENTS.md`:** all `inkling-2-mini-dynamo` engineering rules carried forward. It is updated for the multi-model module layout, the standardized G0–G3 gates and the Qwen4 precision rules.
5. **Cross-model review reconciliation:** `AGENTS.md`, `STATE.md` and the roadmap are reconciled with the verified contract. That covers the FP8/BF16 split, PLE geometry and scale, sigmoid `RMSNormGated`, `(1 + w)` precision, HC, MTP fusion, QSA, the tokenizer and ChatML, `R ≤ 8`, the gates and the fixture paths.

## Verification (Phase 0)

- Docs only. `AGENTS.md` is under 24 KB. `git status` shows only `AGENTS.md`, `STATE.md` and the roadmap.
- Reference inputs were inspected read-only: `inkling-2-mini-dynamo` `v0.18.0` (`664c957`) headers, CMake, cache, tokenizer and server internals, `main_serve.cpp` and `main_bench.cpp`.

## Next Steps

1. **User approval** of the blueprint and Qwen4 math contracts. Merge `phase0-arch-blueprint` and `phase0-qwen4-math-spec` into `main`.
2. **M1: Inkling `v0.18.0` migration & parity gate.**
   - Scaffold the tree and CMake targets.
   - Import Inkling at `664c957`.
   - Namespace the constants.
   - Land the `.dynamo` v2 reader with v1 decode, the `KVPoolGeometry` and snapshot codec, the tokenizer split, and `ModelRegistry`.
   - Pass the parity gates:
     - cross-binary `golden-dump` 0-bit diff
     - KL21 baselines
     - `9/9` `off == dflash`
     - `--test-1m`
     - ABBA speed within noise
     - the `localeval` sweep
   - After that, archive `inkling-2-mini-dynamo` (requires user sign-off).
3. **M2: `Qwen4-35B-A3B-FP8` `qwen4-v0.1.0` bit-verified MVP.**
   - M2.0: add `config.json` and PLE buffer asserts.
   - Generate the HF BF16-eager goldens (dequantized experts), the `qwen4_tiny` fixture and the `Qwen4ChatEncoder` id dumps into `tools/eval/golden/qwen4/`.
   - Re-baseline the G2/G3 thresholds.
   - Build the v2 packer: BF16 dense verbatim, FP8 experts verbatim, raw norm `w`, and an unwired PLE slab.
   - Write IEEE-strict kernels:
     - BF16 GEMV and FP8-Block128 expert GEMV
     - MoE and HC
     - QSA + gated attention
     - DeltaNet and conv1d
     - PLE
   - Build `Qwen4Engine` with BF16 KV + QSA keys and spec off.
   - Pass G0/G1, re-baselined G2 (HF) / G3 (SGLang) and KL21, and the OpenAI contract.
4. **M3: Qwen4 Metal 4 NAX + MTP + 1M context.**
   - Add NAX prefill:
     - `qw4_bf16_dense_prefill_nax` (`bfloat×bfloat`)
     - `qw4_fp8b128_moe_prefill_nax` (`half`×`fp8` with a `<= 65504` guard and a `bfloat` fallback)
     - chunked DeltaNet
   - Add built-in `mtp.layers.0` spec with commit-by-replay and 0-bit `off == mtp`. Close the ⚠ MTP items with fixtures.
   - Support 1,048,576-token context with a 20.00 GiB BF16 KV + 0.625 GiB QSA keys, unwired and demand-paged, plus a needle test.
   - Run `localeval` speed and GSM8K-25.
   - Optional: BF16 → NVFP4 / EXL3 expert tiers.

## Reverted Losers (Do Not Retry)

- None yet for v2. The Inkling list carries over from `inkling-2-mini-dynamo/STATE.md` (`v0.18.0`):
  - `L1 EXL3 R=2,3 Ind98`
  - `L2 in_proj_split_v18/unified_v18`
  - `L3 dflash_v018_*_pf{2,4}`

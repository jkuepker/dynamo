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
3. **Qwen4 math contracts:** in the roadmap §9. They cover the hybrid 30× Gated-DeltaNet + 10× full-attention layout, the FP8-Block128 and PLE contracts, the DeltaNet commit-by-replay spec rollback and the 64-token chunk-grid resume. Every dimension not fixed by the brief is tagged `confirm@M2.0`.
4. **`AGENTS.md`:** all `inkling-2-mini-dynamo` engineering rules carried forward. It is updated for the multi-model module layout.

## Verification (Phase 0)

- Docs only. `AGENTS.md` is under 24 KB. `git status` shows only `AGENTS.md`, `STATE.md` and the roadmap.
- Reference inputs were inspected read-only: `inkling-2-mini-dynamo` `v0.18.0` (`664c957`) headers, CMake, cache, tokenizer and server internals, `main_serve.cpp` and `main_bench.cpp`.

## Next Steps

1. **User approval** of the blueprint and Qwen4 math contracts. Merge `phase0-arch-blueprint` into `main`.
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
   - Confirm `config.json`, tokenizer and template (M2.0).
   - Build the v2 packer with an unwired PLE slab.
   - Write IEEE-strict FP8-Block128, MoE, gated-attention, DeltaNet, conv1d and PLE kernels.
   - Build `Qwen4Engine` with BF16 KV and spec off.
   - Pass G0/G1, calibrated G2/G3 and KL21, and the OpenAI contract.
4. **M3: Qwen4 Metal 4 NAX + MTP + 1M context.**
   - Add NAX prefill/MoE (`half`×`fp8` with `<= 65504` guards) and chunked DeltaNet.
   - Add built-in `mtp.layers.0` spec with commit-by-replay and 0-bit `off == mtp`.
   - Support 1,048,576-token context with a 20 GiB demand-paged BF16 KV and a needle test.
   - Run `localeval` speed and GSM8K-25.
   - Optional: BF16 → NVFP4 / EXL3 expert tiers.

## Reverted Losers (Do Not Retry)

- None yet for v2. The Inkling list carries over from `inkling-2-mini-dynamo/STATE.md` (`v0.18.0`):
  - `L1 EXL3 R=2,3 Ind98`
  - `L2 in_proj_split_v18/unified_v18`
  - `L3 dflash_v018_*_pf{2,4}`

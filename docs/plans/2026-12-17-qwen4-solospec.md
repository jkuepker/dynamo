# Phase T (`qwen4-v2.3.0`): SoloSpec on `dynamo` (`Qwen4-35B-A3B`)

**Date:** 2026-12-17  
**Target Branch / Baseline:** `main @ 13bdf84` (`Phase S: NAX-Draft-16 v2`, cooled BetterBench `151.1 tok/s` on `DynamoQ`, `143.0 tok/s` on `DynamoQ-Q4`)  
**Reference:** `NVlabs/SoloSpec` (`LiteTree`, `Prediction Carry`, `Expected-Length Loss L_EL`, `Self-Speculative Row-Selective LoRA` + `Shared-Expert-Only Lossy Drafting`)

---

## 1. M5 Max Verify-Cliff Silicon Profile (`fleetq #19524`, `DYNAMO_QW4_PROFILE=2`)

Measured on `qwen4-35b-a3b-dynamoq.dynamo` (`S=512`) with `qwen4-35b-a3b-nd16.dynamo` (`block_size=16`, linear verify):

| Verify Frame Stage | `R=8` (`nd16_ver_8`) | `R=9` (`nd16_ver_9`) | `R=12` (`nd16_ver_12`) | Root Cause at `R=9..12` |
|---|---:|---:|---:|---|
| **Total GPU (verify frame)** | **22.954 ms** | **29.915 ms** (`+6.961`) | **30.633 ms** (`+7.679`) | — |
| `hc_read_1` | 1.877 ms | **4.220 ms** (`+2.343`) | 2.788 ms | `p6_verify_tree16_step` did not set `p6r_hc_min_frame = 9`; `R=9..11` missed `T16x64 SP=2` NAX `HcRead` (`1.873x` at `M=9`)! |
| `hc_read_2` | 1.784 ms | **4.165 ms** (`+2.381`) | 2.526 ms | Same (`p6r_hc_min_frame` unset in `tree16` path) |
| `attn_o` (+ `attn_core` when tree) | 0.470 + 0.433 = 0.903 ms | **1.487 ms** (`+0.584`) | 1.504 ms | `attn_decode_tree` missing `prof_split("attn_core")` + `A.dq_o` chunked 2-pass GEMV + un-fused `HcWrite` |
| `moe_str_gu` | 7.084 ms | 7.798 ms | 10.105 ms | Scales with routed experts; `gu_p6p_i4` handles `n<=16` |
| `moe_str_dc` | 3.605 ms | **4.258 ms** (`+0.653`) | 5.277 ms | `dc_p6p` gate (`qwen4_graph.cpp:3443`) capped `n <= QW4_MAX_ROWS (8)`, falling back to legacy `down_combine` |
| `gdn_core` | 0.762 ms | 0.877 ms (`+0.115`) | 0.958 ms | `R > 8` or `is_tree` bypassed fused `gdn_conv_recurrent_gates`, emitting 4 separate dispatches + 2 barriers per layer (60 extra barriers) |
| `gdn_proj` | 3.087 ms | 3.298 ms | 3.490 ms | Already `BM=16` NAX |
| `lm_head` | 1.304 ms | 1.169 ms | 1.166 ms | Already `BM=16` NAX argmax! |

**Actionable Fix (`p6t-verify-r16` + Stage 2 `p6t-graph-wire`):**
1. Set `p6r_hc_min_frame = kP6rR16HcBatchMin` (`9`) inside `p6_verify_tree16_step` (with RAII reset).
2. Widen `dc_p6p` (`qw4_dq_moe_dc_p6p_{i8,i4,i4_sh8}`) to `n <= kMaxTreeRows (16)` (`DYNAMO_NO_P6T_VERIFY_R16=1` rollback).
3. Add IEEE-strict `qw4_gdn_conv_recurrent_tree_p6t` (`shaders/qwen4/qw4_gdn_tree_fuse.metal`, `-fno-fast-math`, `0-bit == gdn_conv_tree -> gdn_gates -> gdn_recurrent_tree`, `DYNAMO_NO_P6T_GDN_TREE_FUSE=1` rollback).
4. Raise `kMaxTreeBranchPoints` from `3` to `7` (`qwen4_constants.hpp`) so `LiteTree` can construct richer multi-branch `R <= 16` trees (e.g., over `block_size=8` `nd16-v2` or `block_size=16` `nd16-v3-solospec`).

---

## 2. SoloSpec Adaptation on `dynamo`

1. **Full SoloSpec Toolkit Applied to `NAX-Draft-16` (`~2.0 ms` draft latency):**
   - **`qw4_nd16_shortlist_topk` (`K=16`):** Single-pass GPU extraction of `top_k_ids [rows, 16]`, `top_k_lp [rows, 16]`, `none_lp [rows]` over the 65K shortlist (plus `top_ids[rows, 2]`/`top_probs[rows, 2]` backward compatibility).
   - **Learned `LiteTree` Scorer (`Qwen4LiteTreeScorer`):** C++20/NEON port of `OnePassScorer` (`NVlabs/SoloSpec/serving/sglang_qwen38_onepass/head.py`) scaled to Qwen4 (`H=2048, D_max=15, K=16, slots=17, r=128, hid=256, m_h=32`), gathering only the unique candidate rows (`<= 241`) from `w->embed`, scoring in `< 0.25 ms`, running exact SoloSpec `best_first` priority queue, and selecting throughput-optimal `R*` maximizing `E[emitted(tree_R)] / (kFixedMs + ver_ms[R])` using recalibrated `ver_ms[2..16]`.
   - **Prediction Carry (`qw4_nd16_embed_carry`):** Reuses unused draft positions `m .. B-2` (`top_k <= 8` probabilities + blend `carry_beta`) to compute soft target embeddings directly on GPU inside the fused `nd16_commit` frame.
   - **On-Policy `L_EL + L_CE` Fine-Tuning (`train_nd16_solospec.py` & `train_litetree.py`):** Exact SoloSpec `el_loss` (`el_weight=2.7`) + decayed `ce_loss` (`ce_weight=0.3`, `decay=0.043`) over the full 65K shortlist on diverse on-policy rollouts collected directly from `dynamo-bench` (zero BetterBench prompt leakage).

2. **General Self-Speculative `SpecMode::SoloSpec` (`--spec solospec`):**
   - Adds `.dynamo` v2 SoloSpec adapter format (`kind = "solospec-lora"`) with rank-`<=128` BF16 LoRAs on attention (`q,k,v,o`) and GDN (`qkv,z,out`) projections, `skip_layers` bitmask, and `"shared_only"` MoE mode (skipping the 256 routed experts on draft passes for M5 Max bandwidth efficiency).
   - Enforces `T=0` **`0-bit` parity** (`off == mtp == nax-draft-16 == solospec` under `--strict-rows-exact`) and unbiased Mode B (`T > 0`).

3. **Rollback Flags:**
   - `DYNAMO_NO_P6T_GDN_TREE_FUSE=1`
   - `DYNAMO_NO_P6T_VERIFY_R16=1`
   - `DYNAMO_NO_P6T_LITETREE=1`
   - `DYNAMO_NO_P6T_PRED_CARRY=1`
   - `DYNAMO_NO_P6T_SOLOSPEC=1`

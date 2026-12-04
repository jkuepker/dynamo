# Qwen4-35B-A3B-FP8 Dynamo: Bit-Exact Metal 4 Kernel Math Contracts & Tensor Inventory

Owner: `arch-spec` (`dynamo` v2, branch `phase0-qwen4-math-spec`). Date: 2026-12-04.
Style/normative template: `inkling-2-mini-dynamo/docs/plans/kernel-math-contracts.md` (same Metal 4 NAX operand rules).
Reconciled with: `docs/plans/2026-12-04-dynamo-v2-roadmap.md` and `AGENTS.md` — `.dynamo` v2 single-bundle format (wired slab + unwired slab), `kMaxTokensPerStep = 8`, GDN commit-by-replay, unwired demand-paged KV/QSA pool, repo-wide G0–G3 gate definitions, golden fixtures under `tools/eval/golden/qwen4/`.

**Purpose.** Single authoritative shader-implementation bible for the Phase 1–3 Metal 4.0 kernel engineers bringing up `Qwen/Qwen4-35B-A3B-FP8` (text trunk + built-in MTP head) on Apple M5 Max (40 GPU cores, Metal 4 NAX `mpp::tensor_ops`, 614 GB/s). Every equation, tensor key, shape, dtype, epsilon, cast/rounding point, NAX operand rule, memory budget and G0–G3 threshold below is normative. Where an upstream detail is **not** specified by Hugging Face `transformers`, it is marked **⚠ UNVERIFIED-UPSTREAM** and is gated on Milestone 2/3 golden-logit verification against HF/vLLM/SGLang.

### Sources observed (2026-12-04)

| Tag | Source | What it pins |
|---|---|---|
| `[HF-M]` | `transformers@main` `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (2,779 lines) | All trunk equations (line refs `[HF-M:Lnnn]`) |
| `[HF-C]` | `transformers@main` `.../qwen4_moe/configuration_qwen4_moe.py` (generated from `modular_qwen4_moe.py`, which subclasses `Qwen4Exp*`) | Class defaults, validation |
| `[HF-MU]` | `transformers@main` `src/transformers/masking_utils.py` L1521–1700 | `create_compression_mask`, `build_attention_mask_from_topk` |
| `[HF-FP8]` | `transformers@main` `src/transformers/integrations/finegrained_fp8.py` | `FP8Linear` block dequant, `FP8Embedding` (L449–470) |
| `[CFG]` | `Qwen/Qwen4-35B-A3B-FP8` `config.json` (`transformers_version 5.26.0.dev0`) | Checkpoint hyper-parameters, `quantization_config` |
| `[IDX]` | `model.safetensors.index.json` | 64,361 keys, `total_size = 60,156,564,986` |
| `[HDR]` | All 33 `model-000NN-of-00033.safetensors` headers, fetched by HTTP `Range` | Exact dtypes / shapes / byte extents of every tensor (+ sampled values) |
| `[GEN]`, `[TOK]` | `generation_config.json`, `tokenizer_config.json`, `tokenizer-compat/tokenizer_config.json`, `tokenization_qwen4.py`, `encoding_qwen4.py` (814 lines), `README.md`, `README-tokenizer.md` | Tokenizer & chat protocol |
| `[SGL-MTP]` | `sgl-project/sglang@main` `python/sglang/srt/models/qwen4_exp_mtp.py` (+ `qwen4_exp.py`) | MTP input fusion (`_fuse_residual_linear_shared`) |
| `[MLXS]` | `mlx-serve/src/transformer.zig` L12755–12757, L21500–21540, L21756–21770, L22276–22346; `qwen4_exp.zig` | Independent MTP + PLE host implementation (targets the larger `qwen4_exp` sibling checkpoint: `H=2560`, 320M×160 table) |

`vllm-project/vllm@main` has **no** `qwen4*` model file today (probed `qwen4_moe*.py`, `qwen4_mtp.py`, `qwen4_exp*.py` → 404); mlx-serve cites vLLM PR #53896 / SGLang PR #36497 for the MTP head.

---

## 0. Global Numerical, NAX & Metal 4 Execution Invariants

1. **Activation dtype & rounding (`rA`):** Activation dtype `A = bfloat` (BF16, `[CFG] text_config.dtype = "bfloat16"`). `rA(x)` = IEEE RNE to BF16. HF runs every `nn.Linear`, elementwise op and residual add in BF16 tensors (PyTorch computes each BF16 op in FP32 and rounds once), so each `rA(·)` written below marks a **reference rounding point**. Dynamo kernels MAY fuse adjacent ops and skip intermediate rounding **only** where the G0 table (§10.1) permits; rows-exactness (below) is never relaxed.
2. **FP32 everywhere it matters:** all dot-product accumulations, reductions, norms, softmaxes, gated-delta state updates, conv sums, router math and hyper-connection mixes accumulate in `float`. Never accumulate in `half`/`bfloat`. Use `precise::{exp, log, sqrt, rsqrt, divide, tanh}` on norms, `softplus`, sigmoid, softmax denominators, L2-norms and decays (`-ffast-math` forbidden on these paths).
3. **Epsilons:** `rms_norm_eps = 1e-6` (all `Qwen4MoeTextRMSNorm`, `RMSNormGated`, grouped HC norms, PLE norms, QSA q/k layernorms, MTP pre-fc norms); `l2norm eps = 1e-6` **inside** `rsqrt(Σx² + eps)` (FLA convention, `[HF-M:L236-239]`); PLE gate clamp `1e-6` (inside `sqrt(max(|g|,1e-6))`).
4. **Strict rows-exact mode (G1 / debug):** row `r` of an `R`-row call (`R = 1..8`, `kMaxTokensPerStep = 8`; decode / MTP verify) MUST be bit-identical to the `R = 1` call at `pos[r]` after rows `0..r-1` were committed. This forces: GatedDeltaNet verify rows run the **recurrent** rule token-by-token (never the chunked WY path, §4.4) and commit by replay (§4.4.1); fixed FMA chains and `simd_shuffle_xor` trees independent of `R`/`pos0`; MoE expert-sum order independent of `R` (§7.4). Prefill (`T > 8`) may use chunked/NAX paths within G0 tolerances.
5. **Metal 4 NAX (`mpp::tensor_ops::matmul2d`) operand rules** (`MacOSX27.2.sdk/MPPTensorOpsMatMul2dImpl.h`):
   - Supported operand types: `half`, `bfloat`, `int8/uint8`, `int4b/uint4b`, `int2b/uint2b`, `metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`.
   - **Hard asymmetry:** `bfloat` pairs with `bfloat/int8/int4/int2` only — **never** with `fp8_e4m3` (which pairs with `half`, `fp8`, `fp4`). Therefore every FP8 expert GEMM is either (a) `half × metal_fp8_e4m3_format → float` with a `bfloat→half` activation cast under the §7.3 range guard, or (b) raw-E4M3 → `threadgroup bfloat` decode (exact) + `matmul2d<bfloat,bfloat,float>`; the FP32 `weight_scale_inv` is **always** applied in the FP32 `cooperative_tensor` epilogue per 128-K block (never folded into the BF16/half tile: an arbitrary FP32 scale times E4M3 is not BF16-representable).
   - **Never** NAX `float × float` (silently TF32, ~1e-3 error). GatedDeltaNet FP32 state products stay SIMT unless the §4.4 split-precision rule is used.
   - Decode & verify (`M = 1..8`): barrier-free SIMT GEMVs (`uint4` loads, simd-shuffle reductions). Prefill (`T > 8`) & batched (`B ≥ 16`): NAX.
6. **Metal 4 encoder/residency contract** (unchanged from template §0.4): one `MTL4ComputeCommandEncoder` per forward step, explicit `barrierAfterEncoderStages:` only at true data edges, `MTL4ArgumentTable` with raw GPU addresses, ring of 3 `MTL4CommandAllocator`s, in-stream `MTLSharedEvent` token ring. **Residency (`.dynamo` v2, matching `v0.18.0`):** the wired `MTLResidencySet` holds **only** the wired weight slab (trunk + MTP, 36.119 GiB) + the static arena + the small wired recurrent/conv/PLE-conv state and scratch (§1.5–1.6). The full-attention KV pool and QSA compressed-key pool are **unwired demand-paged** (`alloc_unwired_shared`), and the 19.074 GiB PLE n-gram table lives in the bundle's **unwired slab** (`kTensorUnwired`, §5.6); neither is ever added to any residency set.
7. **Alignment & I/O (`.dynamo` v2):** bundles align every tensor to 128 B and sections to 16 KiB (`kDynamoTensorAlign = 128`, `kDynamoPageAlign = 16384`). One bundle file, two slabs: the **wired slab** is read through a file descriptor with `F_NOCACHE` + `F_RDAHEAD = 0` (16 KiB-aligned offset/length/destination); the **unwired slab** (`unwired_data_offset` / `unwired_data_bytes`) is mapped through a **second file descriptor opened without `F_NOCACHE`** so the unified-memory page cache keeps hot n-gram pages (§5.6). There is no standalone `ple_table.bin`.

---

## 1. Dimensions, Layer Schedule & Exact Tensor / Memory Inventory

### 1.1 Checkpoint hyper-parameters (`[CFG] text_config`; class defaults that DIFFER are flagged)

| Symbol | Value | Key | Note |
|---|---:|---|---|
| `D` | 2048 | `hidden_size` | |
| `V` | 248,320 | `vocab_size` | 248,044 BPE + 276 special/reserved |
| `L` | 40 | `num_hidden_layers` | |
| layer types | 30 `linear_attention` + 10 `full_attention` | `layer_types` | full at `ℓ ∈ {3,7,11,15,19,23,27,31,35,39}` (0-based; `full_attention_interval = 4`). HF rewrites `"full_attention"` → `"indexed_attention"` at config load (`[HF-C:L197-201]`) |
| `H_q / H_kv / D_h` | 16 / 2 / 256 | `num_attention_heads`, `num_key_value_heads`, `head_dim` | GQA group 8 |
| RoPE | `rope_theta = 1e7`, `partial_rotary_factor = 0.25` → 64 rotary dims, `mrope_section = [11,11,10]`, `mrope_interleaved = true`, `rope_type = default` | `rope_parameters` | |
| `max_position_embeddings` | 1,048,576 | | class default 32,768 |
| GDN | `H_qk = 16`, `H_v = 32`, `d_k = d_v = 128`, conv `K = 4` | `linear_*` | `mamba_ssm_dtype = "float32"` |
| GDN gate act | `output_gate_type = "sigmoid"` | | **class default falls back to `hidden_act = silu`** |
| MoE | `E = 256`, `k = 8`, `I = 512`, shared `I_s = 512` | `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size` | class defaults 512 / 10 |
| `norm_topk_prob` | `true` | (absent in `[CFG]` → class default) | |
| HC | `hc_count = 4`, `hc_lowrank = 256` | | class default rank 320 |
| QSA | `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `indexer_budget = 2048`, `indexer_compress_ratio = 4` | | class default head dim 256 |
| PLE | `ple_layer_ids = [2]` (1-indexed ⇒ `model.language_model.layers.1`), `ple_embed_dim = 2048`, `ple_conv_kernel_size = 4`, `ngram_size = 3`, `heads_per_ngram = 8`, `ngram_vocab_size_base = 10,000,000`, `make_ngram_vocab_size_divisible_by = 512`, `split_ngram_parts = 128`, `seed` = 1234 (class default; absent in `[CFG]`) | | class defaults 20M / 128 / 512 |
| MTP | `mtp_num_hidden_layers = 1`, `mtp = {hybrid: true, layer_types: ["full_attention"], num_hidden_layers: 1, rope_theta: 1e7, mtp_use_hidden_state_from_layer: null}`, `mtp_use_dedicated_embeddings = false` | | |
| ids | `bos_token_id = eos_token_id = 248044` (`<\|endoftext\|>`), `pad_token_id = null`, `tie_word_embeddings = false` | | |
| `rms_norm_eps` | 1e-6 | | |

Hidden layout (README): `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`; 35B total / 3B active + 20B n-gram embedding + 2B MTP.

### 1.2 Quantization (`[CFG] quantization_config`)

`quant_method = "fp8"`, `weight_block_size = [128, 128]`, `activation_scheme = "dynamic"`, `weight_per_tensor = false`, `act_per_tensor = false`, `modules_to_convert = ["ple.ple_embedding.ngram_embedding"]`, `modules_to_not_convert` = 809 entries. Net effect (verified per-tensor in `[HDR]`):

- **FP8 E4M3 + `weight_scale_inv` (F32, 128×128 blocks):** only the **routed experts** (`*.mlp.experts.{e}.{gate,up,down}_proj`) of the 40 trunk layers and `mtp.layers.0`.
- **FP8 E4M3 + single BF16 `weight_scale` (per-tensor):** the PLE n-gram table only.
- **BF16:** everything else, including **all** GatedDeltaNet projections, **all** full-attention/QSA projections, shared experts, router `mlp.gate`, `shared_expert_gate`, all hyper-connection weights, embeddings, `lm_head`, all MTP non-expert weights, all norms, `A_log`, `dt_bias` (BF16, not F32).
- `model.visual.*` (333 tensors, 893,142,496 B) is skipped by dynamo (text-only; `Qwen4MoeForCausalLM._keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]`, `[HF-M:L2488]`).

### 1.3 Exact tensor inventory (all 64,361 keys; shapes/dtypes from `[HDR]`)

Prefix `LM = model.language_model.`; `ℓ` = layer, `e` = expert. "Bytes" = total over all instances.

| # keys | Key pattern | Shape | Dtype | Bytes |
|---:|---|---|---|---:|
| 1 | `LM embed_tokens.weight` | `[248320, 2048]` | BF16 | 1,017,118,720 |
| 1 | `lm_head.weight` (untied) | `[248320, 2048]` | BF16 | 1,017,118,720 |
| 1 / 1 / 1 | `LM hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}.weight` | `[8192]` / `[256, 8192]` / `[8192, 256]` | BF16 | 8,404,992 |
| 40 ×4 | `LM layers.ℓ.attn_hyper_connection.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256], block_inject_weight [4,8192]}.weight` | | BF16 | 338,821,120 |
| 40 ×4 | `LM layers.ℓ.mlp_hyper_connection.{…same…}.weight` | | BF16 | 338,821,120 |
| 30 | `LM layers.ℓ.linear_attn.in_proj_qkv.weight` | `[8192, 2048]` | BF16 | 1,006,632,960 |
| 30 | `… linear_attn.in_proj_z.weight` | `[4096, 2048]` | BF16 | 503,316,480 |
| 30 / 30 | `… linear_attn.in_proj_a.weight` / `in_proj_b.weight` | `[32, 2048]` | BF16 | 3,932,160 each |
| 30 | `… linear_attn.conv1d.weight` | `[8192, 1, 4]` | BF16 | 1,966,080 |
| 30 / 30 | `… linear_attn.A_log` / `dt_bias` | `[32]` | BF16 | 1,920 each |
| 30 | `… linear_attn.norm.weight` | `[128]` | BF16 | 7,680 |
| 30 | `… linear_attn.out_proj.weight` | `[2048, 4096]` | BF16 | 503,316,480 |
| 10 | `LM layers.ℓ.self_attn.q_proj.weight` | `[8192, 2048]` | BF16 | 335,544,320 |
| 10 / 10 | `… self_attn.k_proj.weight` / `v_proj.weight` | `[512, 2048]` | BF16 | 20,971,520 each |
| 10 | `… self_attn.o_proj.weight` | `[2048, 4096]` | BF16 | 167,772,160 |
| 10 / 10 | `… self_attn.q_norm.weight` / `k_norm.weight` | `[256]` | BF16 | 5,120 each |
| 10 | `… self_attn.indexer.index_qk_proj.weight` | `[640, 2048]` | BF16 | 26,214,400 |
| 10 / 10 | `… self_attn.indexer.q_layernorm.weight` / `k_layernorm.weight` | `[128]` | BF16 | 2,560 each |
| 40 | `LM layers.ℓ.mlp.gate.weight` (router) | `[256, 2048]` | BF16 | 41,943,040 |
| 40 ×3 | `… mlp.shared_expert.{gate_proj,up_proj}.weight` `[512,2048]`, `down_proj.weight` `[2048,512]` | | BF16 | 251,658,240 |
| 40 | `… mlp.shared_expert_gate.weight` | `[1, 2048]` | BF16 | 163,840 |
| 10,240 ×2 | `… mlp.experts.e.{gate_proj,up_proj}.weight` | `[512, 2048]` | F8_E4M3 | 21,474,836,480 |
| 10,240 | `… mlp.experts.e.down_proj.weight` | `[2048, 512]` | F8_E4M3 | 10,737,418,240 |
| 10,240 ×2 | `… mlp.experts.e.{gate_proj,up_proj}.weight_scale_inv` | `[4, 16]` | F32 | 5,242,880 |
| 10,240 | `… mlp.experts.e.down_proj.weight_scale_inv` | `[16, 4]` | F32 | 2,621,440 |
| 128 | `LM layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | `[1250028, 128]` each | F8_E4M3 | 20,480,458,752 |
| 1 | `… ple_embedding.ngram_embedding.weight_scale` | `[1]` (= `0x3BA8` = 0.005126953125) | BF16 | 2 |
| 1 / 1 / 1 | `… ple_embedding.{layer_multipliers [3], ngram_heads_offsets [16], ngram_heads_vocab_sizes [16]}` | | I64 | 280 |
| 1 / 1 | `… ple.key_proj.weight` `[8192, 2048]` / `ple.value_proj.weight` `[2048, 2048]` | | BF16 | 41,943,040 |
| 3 | `… ple.{norm_key, norm_query, norm_conv}.weight` | `[8192]` | BF16 | 49,152 |
| 1 | `… ple.conv1d.weight` | `[8192, 1, 4]` | BF16 | 65,536 |
| 1 / 1 | `mtp.fc_embedding.weight` / `mtp.fc_hidden.weight` | `[2048, 2048]` | BF16 | 16,777,216 |
| 1 / 1 | `mtp.pre_fc_norm_embedding.weight` `[2048]` / `mtp.pre_fc_norm_hidden.weight` **`[8192]`** | | BF16 | 20,480 |
| 3 | `mtp.hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}.weight` | as trunk mixer | BF16 | 8,404,992 |
| 8 | `mtp.layers.0.{attn,mlp}_hyper_connection.*` | as trunk | BF16 | 16,941,056 |
| 9 | `mtp.layers.0.self_attn.{q,k,v,o}_proj, q_norm, k_norm, indexer.{index_qk_proj, q_layernorm, k_layernorm}` | as trunk full-attn | BF16 | 57,147,392 |
| 5 | `mtp.layers.0.mlp.{gate, shared_expert.{gate,up,down}_proj, shared_expert_gate}` | as trunk | BF16 | 7,344,128 |
| 1,536 | `mtp.layers.0.mlp.experts.e.{gate,up,down}_proj.{weight, weight_scale_inv}` | as trunk | F8_E4M3 / F32 | 805,502,976 |
| 333 | `model.visual.*` (27 ViT blocks + merger + patch/pos embed) | — | BF16 | 893,142,496 |

**Absent by design (verify loaders do NOT expect them):** no `LM norm.weight` (final norm is the `hyper_connection_mixer`), no `input_layernorm` / `post_attention_layernorm` (replaced by HC `hc_norm`), no fused `gate_up_proj` (HF fuses per-expert `gate_proj ‖ up_proj` at load, gate rows first), no `mtp.norm`, no `mtp.layers.0.ple`, no `mtp.embed_tokens` / `mtp.shared_head` (embedding & `lm_head` shared with the trunk).

**Totals & cross-checks (`[HDR]` vs `[IDX]`):**
- Keys: 64,361 = 2 (embed, lm_head) + 3 (mixer) + 320 (HC) + 270 (GDN) + 90 (attn+QSA) + 61,640 (MoE) + 138 (PLE) + 333 (visual) + 1,565 (MTP). Text trunk w/o MTP & visual: **62,463** keys.
- Dtype counts: F8_E4M3 **31,616** (30,720 trunk experts + 768 MTP experts + 128 PLE shards), F32 **31,488** (`weight_scale_inv`), BF16 **1,254**, I64 **3**.
- Dtype bytes: F8 53,498,019,840; BF16 6,650,483,938; F32 8,060,928; I64 280 → Σ data = **60,156,564,986 = `total_size`** exactly. Header bytes (8 + JSON) across 33 shards: 9,215,280.
- Shard layout: 33 files; PLE shards in files 1–11 (files 1–10 = 1,920,043,008 B data each); visual in 11, 31–33; MTP in 31–33; file 32 is the largest (3,983,512,448 B).

### 1.4 Category byte budget (on-disk == in-memory for unrepacked tensors)

| Category | Bytes | GiB | Residency |
|---|---:|---:|---|
| Routed experts FP8 (+ 7,864,320 B scales) | 32,220,119,040 | 30.007 | wired |
| GatedDeltaNet BF16 (30 layers) | 2,023,107,840 | 1.884 | wired |
| `embed_tokens` BF16 | 1,017,118,720 | 0.947 | wired (row gather only) |
| `lm_head` BF16 | 1,017,118,720 | 0.947 | wired |
| Hyper-connections BF16 (80 sites + mixer) | 686,047,232 | 0.639 | wired |
| Full attention + QSA BF16 (10 layers) | 571,489,280 | 0.532 | wired |
| Shared experts + router + shared gate BF16 | 293,765,120 | 0.274 | wired |
| PLE dense (key/value/norms/conv/buffers) | 42,058,010 | 0.039 | wired |
| **Wired text trunk (Σ above)** | **37,870,823,962** | **35.270** | wired |
| MTP head (BF16 106,636,800 + FP8 experts 805,502,976) | 912,139,776 | 0.849 | wired |
| **Wired trunk + MTP** | **38,782,963,738** | **36.119** | wired |
| PLE n-gram table FP8 (128 shards → one tensor) | 20,480,458,752 | 19.074 | **unwired slab** (`kTensorUnwired`, 2nd fd without `F_NOCACHE`, page cache) |
| `model.visual.*` | 893,142,496 | 0.832 | not loaded |

### 1.5 Per-token dynamic state

| State | Shape (per sequence) | Dtype | Bytes | Residency |
|---|---|---|---:|---|
| GDN recurrent state, ping-pong `gdn_state[2]` | `2 × [30, 32, 128, 128]` (`[layer, v_head, d_k, d_v]`; committed + working) | **F32** | 2 × 62,914,560 = 125,829,120 (2 × 60 MiB) | wired |
| GDN replay tape (§4.4.1) | `[R−1 = 7 rows, 30 layers]` × {`k` 2048, `v` 4096 BF16; `g`, `β` 32 F32; pre-conv `mixed_qkv` 8192 BF16} = 28,928 B/row/layer | mixed | 6,074,880 (≈ 5.8 MiB) | wired |
| GDN conv state (ping-pong) | `2 × [30, 3, 8192]` (last `K−1 = 3` pre-conv `mixed_qkv` rows) | BF16 | 2 × 1,474,560 | wired |
| PLE short-conv state (+ 7-row `Gn` tape) | `[9, 8192]` (`(K−1)·dilation = 3·3` rows of `gated_value_normed`) | BF16 | 147,456 (+ 114,688) | wired |
| PLE n-gram context | `[2]` token ids (`ngram_size − 1`) | I32 | 8 | wired |
| Full-attn KV pool | `[10, 2 (K,V), T, 2, 256]` | BF16 | **2,048 B/token/layer** → 20,480 B/token (20 KiB) | **unwired** (`alloc_unwired_shared`) |
| QSA compressed keys | `[10, ⌈T/4⌉, 128]` (+ 4-row tail `[10, 4, 128 + 64 + 64]`) | BF16 | 64 B/token/layer → 640 B/token | **unwired** |
| MTP QSA compressed keys | `[1, ⌈T/4⌉, 128]` (+ tail) | BF16 | 64 B/token | **unwired** |
| MTP KV | `[1, 2, T, 2, 256]` | BF16 | 2,048 B/token | **unwired** (see note) |

### 1.6 RAM budget vs context (batch 1, `.dynamo` v2 residency, matching `v0.18.0`; GiB = 2^30)

**Wired GPU residency is context-independent: ≈ 36.12 GiB of weights** (35.270 GiB trunk slab + 0.849 GiB MTP) **+ ~0.13 GiB** wired recurrent ping-pong / replay tape / conv state (§1.5) + the static scratch arena — well under macOS wired limits. Everything that grows with context is unwired and demand-paged in unified RAM:

| Context `T` | Trunk KV | Trunk QSA keys | MTP QSA keys | PLE slab (page cache, max) | **Unwired max (KV + QSA + MTP-QSA + PLE)** | MTP KV (if MTP spans full context) |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0.078 | 0.002 | 0.0002 | 19.074 | 19.15 | 0.008 |
| 32,768 | 0.625 | 0.020 | 0.002 | 19.074 | 19.72 | 0.063 |
| 131,072 | 2.500 | 0.078 | 0.008 | 19.074 | 21.66 | 0.250 |
| 262,144 | 5.000 | 0.156 | 0.016 | 19.074 | 24.25 | 0.500 |
| 524,288 | 10.000 | 0.313 | 0.031 | 19.074 | 29.42 | 1.000 |
| 1,048,576 | **20.000** | **0.625** | **0.0625** | **19.074** | **≈ 39.76** | 2.000 |

Total unified-RAM high-water at 1M ≈ 36.12 (wired) + 39.76 (unwired) ≈ **75.9 GiB** (+ 2.0 GiB if the MTP layer keeps a full-length KV cache — ⚠ the roadmap's `~39.76 GiB` figure counts MTP QSA keys but not MTP KV; reconcile at M2 once MTP KV retention policy is fixed). The unwired pools are page-cache/VM backed: KV/QSA pages are touched only up to the live context, and PLE pages are reclaimable under memory pressure.

Decode weight traffic (batch 1, every wired dense weight + 8 routed + shared experts per layer + PLE gather): **5,637,036,032 B/token ≈ 5.25 GiB** → 9.18 ms/token floor at 614 GB/s (≈ 109 tok/s). Per layer: experts 25,171,968 B, GDN 67,371,008 B, full attn 57,147,392 B, shared+router 7,344,128 B, HC 16,908,288 B. MTP draft step: 1,148,856,320 B (≈ 1.87 ms, dominated by the shared 1.017 GB `lm_head`). At `T = 1M` add 64 MiB/layer of QSA key scan (640 MiB/token) + sparse KV 4 MiB/layer — the **indexer scan, not attention, dominates long-context decode**.

---

## 2. RMSNorm (`1 + w`) & Gated RMSNorm (`w`)

**Verified surprise:** the two norm classes use **different** weight conventions. Empirical confirmation from `[HDR]` sampled values:

| Tensor | mean | min | max | Convention |
|---|---:|---:|---:|---|
| `layers.0.attn_hyper_connection.hc_norm` | −0.060 | −6.50 | 13.0 | `1 + w` |
| `layers.3.self_attn.q_norm` / `k_norm` | 0.297 / 0.289 | −0.150 / −0.816 | 0.734 / 2.016 | `1 + w` |
| `layers.3.self_attn.indexer.{q,k}_layernorm` | 0.139 / 0.117 | | | `1 + w` |
| `hyper_connection_mixer.hc_norm` | 2.367 | −0.535 | 10.13 | `1 + w` |
| `mtp.pre_fc_norm_embedding` | −0.856 | −0.910 | −0.471 | `1 + w` (effective gain ≈ 0.14) |
| `mtp.pre_fc_norm_hidden` | −0.337 | −1.070 | 1.211 | `1 + w` (per-stream means −0.175, −0.202, −0.013, −0.959) |
| `layers.1.ple.norm_key` == `norm_query` stats | −0.0775 | −0.3555 | 1.4766 | `1 + w` (identical statistics; load both separately) |
| `layers.0.linear_attn.norm` (**Gated**) | **0.951** | 0.859 | 1.039 | **plain `w`** |

### 2.1 `Qwen4MoeTextRMSNorm` (`[HF-M:L76-99]`) — zero-centred, optional grouping

```
weight init = zeros;  group_size ∈ {None, 2048}
xf = float(x)                                    // whole row, FP32
if group_size: view xf as [n_groups, group_size] // per-group statistics
r  = rsqrt(mean_c(xf[c]^2) + 1e-6)               // over the group (or full row)
y  = rA( xf * r * (1.0f + float(w)) )            // ONE rounding at the end (output.type_as(x))
```
- The `(1 + w)` is formed in FP32 (`1.0 + self.weight.float()`), **not** pre-rounded to BF16. Dynamo loaders store `w` as BF16 and add `1.0f` in-kernel, or pre-compute `w1 = 1.0f + float(w)` as **FP32** (never BF16: e.g. `1 + 13.0` is fine but `1 + 0.0775…` loses bits in BF16).
- Instances & grouping: `q_norm`/`k_norm` (per head, 256, ungrouped), QSA `q_layernorm` (per head, 128), `k_layernorm` (128), HC `hc_norm` (8192, `group_size = 2048` ⇒ per-stream RMS), PLE `norm_{key,query,conv}` (8192, grouped 2048), `mtp.pre_fc_norm_embedding` (2048). `mtp.pre_fc_norm_hidden` (8192) is **ungrouped** — see §8.

### 2.2 `Qwen4MoeTextRMSNormGated` (`[HF-M:L103-120]`) — plain `w`, sigmoid gate

Per `(token, v_head)` over `d_v = 128`; `w` shared across heads (`norm.weight [128]`); activation = `output_gate_type = "sigmoid"` (**not** SiLU).
```
xf = float(o)                                     // o = BF16 core_attn_out
n  = rA( xf * rsqrt(mean_d(xf^2) + 1e-6) )        // .to(input_dtype)       — rounding #1
m  = rA( float(w) * float(n) )                    // BF16 × BF16 product    — rounding #2
y  = rA( float(m) * sigmoid(float(z)) )           // BF16·FP32 → FP32, .to(BF16) — rounding #3
```
"Norm before gate": normalization, then weight, then gate. G0 parity mode MUST reproduce all three roundings (they are cheap and inside one kernel).

---

## 3. 4-Stream Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`) & `hyper_connection_mixer`

### 3.1 Stream state & initialisation (`[HF-M:L1660-1662]`)
The residual is `X ∈ BF16[T, 4·2048]`, viewed `[T, 4, 2048]` (stream `s` = columns `2048s .. 2048s+2047`). Init: `X[t, s, :] = embed_tokens[id_t, :]` for **all four** `s` (`repeat(1,1,4)`, bit copies).

### 3.2 `Qwen4MoeTextGatedResidual` (`[HF-M:L1491-1519]`), per token
Weights: `w_hc [8192]`, `W_dn [256, 8192]`, `W_up [8192, 256]`, `W_inj [4, 8192]` (absent for the mixer).
```
N   = hc_norm(X)                              // grouped RMSNorm(1+w), per stream, BF16 [8192]
d   = rA(W_dn · N)                            // [256]
d'  = rA(d / 4)                               // "/ hc_count" — exact power-of-2 scaling
a   = rA(silu(d'))                            // [256]
u   = rA(W_up · a)                            // [8192]
M   = rA(sigmoid(u))                          // per-(stream, channel) read weight in (0,1)
P_s = rA(M_s ⊙ N_s)                           // s = 0..3
x_in[c] = rA( (P_0[c] + P_1[c] + P_2[c] + P_3[c]) / 4 )   // .mean(dim=-2): FP32 sum (fixed order s=0..3), one round
inj_s   = 2 · rA(sigmoid(rA(rA(W_inj_s · N) / 4)))         // [4], in (0, 2); ×2 exact
return (x_in, X /* raw, un-normalised */, inj)
```
**Residual write (`[HF-M:L1564-1571]`):** after the sub-layer produces `y = F(x_in) ∈ BF16[2048]`:
```
X_s ← rA( X_s + rA(y ⊙ inj_s) )               // s = 0..3; every stream receives the SAME y, scaled by its own inj_s
```
Streams never mix in the write; mixing only happens through `M` on read.

### 3.3 Decoder layer wiring (`[HF-M:L1537-1572]`) — exact order
```
if ℓ == 1:  X ← rA(X + PLE(X, ids))                      // §5 (BEFORE attn HC)
(x_in, X_raw, inj) = attn_hyper_connection(X)
y = (ℓ ∈ full) ? Attention(x_in) : GatedDeltaNet(x_in)   // §6 / §4
X = X_raw + y·inj     (per stream, §3.2 rounding)
(x_in, X_raw, inj) = mlp_hyper_connection(X)
y = SparseMoE(x_in)                                       // §7
X = X_raw + y·inj
```
There is **no** pre-norm other than `hc_norm` and **no** post-norm.

### 3.4 Final collapse (`[HF-M:L1675]`, `L2548-2550`)
`h = hyper_connection_mixer(X)` (same as §3.2, `use_combine = False` → returns `x_in` only) → `logits = lm_head · h` (BF16 weight; dynamo accumulates FP32 and emits FP32 logits). **No final RMSNorm after mixing** — `h` is a convex-ish mean of normalised streams. The pre-mixer `X` after layer 39 is the MTP `stream_prev` (§8).

### 3.5 Kernel contract
- `HcRead` = grouped-RMS (4 simdgroups, one per stream) + `W_dn` GEMV (256 rows × 8192) + `W_up` GEMV (8192 × 256) + mix + inject GEMV (4 × 8192) — one launch for `R ≤ 8`; `W_dn`/`W_inj` share the `N` read.
- `HcWrite` is fused into the epilogue of `out_proj`/`o_proj` (attention) and the MoE combine (§7.4): `X_s ← rA(X_s + rA(y·inj_s))`.
- G0: §10.1 row "HC".

---

## 4. 30× Gated DeltaNet (`linear_attention`)

### 4.1 Projections & splits (`[HF-M:L461-558]`)
`x = x_in ∈ BF16[2048]`.
```
mixed = rA(W_qkv · x)  [8192]   channel order: q = [0,2048), k = [2048,4096), v = [4096,8192)
z     = rA(W_z · x)    [4096] → [32, 128]
b     = rA(W_b · x)    [32]
a     = rA(W_a · x)    [32]
```
Head layout: q/k head `i ∈ 0..15` = channels `128i..128i+127` of its block; v head `j ∈ 0..31` = channels `4096 + 128j ..`. **Head repeat 16 → 32 is `repeat_interleave`** (consecutive): v head `j` uses q/k head `⌊j/2⌋` (not `j mod 16`).

### 4.2 Causal depthwise conv (`K = 4`) + SiLU (`[HF-M:L136-231]`)
Checkpoint `conv1d.weight [8192, 1, 4]`, tap index 3 = current token (F.conv1d with left padding 3):
```
c[t, ch] = rA( Σ_{j=0..3} float(w[ch, 0, j]) · float(mixed[t − 3 + j, ch]) )   // FP32 sum; rows t' < 0 (or before seq start) = 0
y[t, ch] = rA( silu(float(c[t, ch])) )
```
Conv state = the last 3 **pre-conv** `mixed` rows (BF16). Offline packer may flip to lag-major `[4, 8192]` (`taps[0] = current`). Padding tokens (`conv_mask = 0`) are zeroed before projections (`apply_mask_to_padding_states`).

### 4.3 Gates, L2 norm, scaling
```
β_t[j] = rA( sigmoid(float(b_t[j])) )                                  // BF16 sigmoid (rounded)
g_t[j] = −exp(float(A_log[j])) · softplus(float(a_t[j]) + float(dt_bias[j]))   // FP32; never rounded
softplus(u) = (u > 20) ? u : log1p(exp(u))                             // torch default beta=1, threshold=20
q̂ = l2norm(float(q)) · 128^−0.5 ;  k̂ = l2norm(float(k)) ;  v̂ = float(v)
l2norm(x) = x · rsqrt(Σ_d x_d² + 1e-6)                                 // eps INSIDE rsqrt
```
`g ≤ 0` always ⇒ decay `e^{g} ∈ (0, 1]`. Sampled `A_log` spans ≈ [−4.25, 4.88] (⇒ `exp(A_log)` up to ≈ 131): `exp` must be `precise::exp`, and `g` may reach large negative values (state wiped) — no clamping.

### 4.4 Recurrent rule (`torch_recurrent_gated_delta_rule`, `[HF-M:L385-449]`) — decode & all verify rows
State `S_j ∈ F32[d_k = 128, d_v = 128]` per v head (`[30, 32, 128, 128]`, 60 MiB, FP32).
```
S   ← e^{g_t} · S
kv  = S^T k̂_t                        // kv[v] = Σ_k S[k,v] k̂[k]
δ   = (v̂_t − kv) · β_t
S   ← S + k̂_t ⊗ δ                    // S[k,v] += k̂[k] δ[v]
o_t = S^T q̂_t                        // o[v] = Σ_k S[k,v] q̂[k];   output rA(o_t)
```
Equivalent closed form: `S_t = (I − β_t k̂_t k̂_tᵀ) e^{g_t} S_{t−1} + β_t k̂_t v̂_tᵀ`.
Metal mapping: one threadgroup per `(v_head, 32-col slice of d_v)`, state slice in registers (128 × 32 × 4 B = 16 KiB/TG), `k̂`/`q̂` broadcast from threadgroup memory, reductions over `k` by fixed `simd_shuffle_xor` tree. **Multi-row verify (`R = 2..8`) iterates rows `r = 0..R−1` sequentially inside the kernel** and rolls back by **commit-by-replay** (§4.4.1). Per-row snapshots of `S^{(r)}` are **not** stored: HF keeps `num_intermediate_recurrent_states` full states for rollback (`[HF-M:L577-635]`), which would cost `8 × 60 MiB = 480 MiB` at `R = 8`.

#### 4.4.1 Speculative rollback: commit-by-replay (roadmap contract)
Buffers: `gdn_state[2]` (ping-pong, each `[30, 32, 128, 128]` F32 = 60 MiB; index `c` = committed), conv state ping-pong `[2][30, 3, 8192]` BF16, and a per-step **replay tape** recorded during verify. The tape holds the roadmap's `(q, k, v, g, β)` + conv inputs, minus `q̂`: the state update never reads `q̂`, and replay never re-emits outputs. Per row and GDN layer it stores post-conv `k` (2048 BF16), `v` (4096 BF16), `g` (32 F32), `β` (32 F32, the BF16-rounded value) and pre-conv `mixed_qkv` (8192 BF16, the conv input). That is 28,928 B/row/layer. Only rows `0..R−2` can ever need replay, so `7 × 30 × 28,928 = 6,074,880 B ≈ 5.8 MiB` at `R = 8`. The PLE short-conv input `Gn` uses the same scheme (+112 KiB).
```
verify(R):   for r = 0..R−1 (sequential, same kernel code as R = 1 decode):
                 S_work = (r == 0 ? gdn_state[c] : S_work) advanced by row r      // written to gdn_state[1−c]
                 append (k_r, v_r, g_r, β_r, mixed_qkv_r) to tape (r ≤ R−2)
             gdn_state[c] is read-only during verify
commit(j):   j = index of the last accepted row (0 ≤ j ≤ R−1; row 0 = the anchor token)
             if j == R−1:  c ← 1−c                       // all rows accepted: the working state IS S^{(R−1)}; zero copy
             else:         gdn_state[1−c] ← replay rows 0..j from gdn_state[c] using the tape; c ← 1−c
             conv_state[c] ← last 3 rows of ( conv_state[old c] ‖ tape.mixed_qkv[0..j] )
```
Replay runs the **identical** recurrent FMA chain and reduction tree as decode (it reads the recorded inputs and does not recompute projections). So `S^{(j)}` is bit-identical to `j+1` sequential `R = 1` decode steps (G1). Cost: one pass of 60 MiB read + 60 MiB write + `(j+1)` tape rows, ≈ 0.2 ms at 614 GB/s, paid only on partial acceptance. Plain decode (`R = 1`, `j = 0 = R−1`) is always a pure flip.

### 4.5 Chunked WY/UT rule (`torch_chunk_gated_delta_rule`, `[HF-M:L243-381]`) — prefill only, chunk `C = 64`
Pad `T` to a multiple of 64 (padded `g = β = 0`, `q = k = v = 0`). Per chunk, per v head, with in-chunk positions `i, j ∈ [0, 64)`:
```
γ_i      = Σ_{u ≤ i} g_u                                   (in-chunk cumsum)
Γ_ij     = exp(γ_i − γ_j)  for j ≤ i,  0 for j > i         (masked BEFORE exp → no overflow)
A        = (diag(β) K̂) K̂ᵀ ⊙ Γ                               ("ut_system", diagonal ignored below)
T        = (I + strictlower(A))^{−1}                        (unit-lower-triangular solve)
U        = T · (diag(β) V̂)                                  ("new_values")
W        = T · (diag(β e^{γ}) K̂)                            ("k_cumdecay")
Aqk      = (Q̂ K̂ᵀ) ⊙ Γ                                       (diag INCLUDED; uses UNdecayed Q̂)
Q'       = diag(e^{γ}) Q̂ ;  K' = diag(e^{γ_63 − γ}) K̂
for each chunk n (sequential):
    V_new = U − W · S
    O     = Q' · S + Aqk · V_new
    S     ← e^{γ_63} · S + K'ᵀ · V_new
```
Forward-substitution form of `T` (export path, `[HF-M:L345-351]`): `L = −strictlower(A)`; for `i = 1..63`: `L[i,:i] ← L[i,:i] + Σ_m L[i,m] L[m,:i]`; `T = L + I`. Both forms are mathematically identical; dynamo uses forward substitution (64-step SIMT, one simdgroup per head).
**NAX mapping (prefill):** per chunk the products `K̂_βK̂ᵀ, Q̂K̂ᵀ` (64×128·128×64), `T·V̂_β`, `T·K̂_β` (64×64·64×128) and `Aqk·V_new` may run as `matmul2d<half,half,float>` on half-rounded operands (all factors are bounded: `|k̂|,|q̂·√128| ≤ 1`, `Γ ≤ 1`, `β ∈ (0,1)`). Products involving the FP32 state `S` (`W·S`, `Q'·S`, `K'ᵀV_new` accumulation into `S`) MUST either stay SIMT FP32 or use the **split-precision rule** `S = S_hi + S_lo` (`S_hi = half(S)`, `S_lo = half(S − S_hi)`, two NAX passes, FP32 accumulate); `S` itself is always stored FP32. Chunked output is **not** rows-exact vs recurrent; it must pass the §10.1 GDN-chunk tolerance against the FP64 recurrent oracle.

### 4.6 Output
```
o  = rA(o_t)  [32, 128]
y  = RMSNormGated(o, z)      // §2.2, per head, sigmoid(z)
out = rA(W_out · y)          // W_out [2048, 4096]; HcWrite fused in epilogue
```

---

## 5. Layer-1 N-gram PLE (`model.language_model.layers.1.ple`, `ple_layer_ids = [2]`)

### 5.1 Hash constants (`[HF-M:L750-794]`, reproduced bit-exactly from `[HDR]` buffers)
```
MASK64 = 2^64−1;  GAMMA = 0x9E3779B97F4A7C15;  M1 = 0xBF58476D1CE4E5B9;  M2 = 0x94D049BB133111EB;  PRIME_1 = 10007
splitmix64(v): v=(v+GAMMA)&MASK; v=((v^(v>>30))*M1)&MASK; v=((v^(v>>27))*M2)&MASK; return (v^(v>>31))&MASK
multiplier_max = ⌊(2^63−1)/248320⌋ = 37,143,089,710,272 ;  half_bound = 18,571,544,855,136
base_seed = seed + PRIME_1·ple_layer_index = 1234 + 0
mult[i] = 2·(splitmix64((base_seed + GAMMA·(i+1)) & MASK) mod half_bound) + 1,  i = 0,1,2
        = [23703573157769, 20109073645365, 8052911324071]          (== checkpoint layer_multipliers)
_is_prime: trial division by odd d ≤ isqrt(v);  _find_nth_prime_after(start, n): n-th prime > start
P_h = _find_nth_prime_after(10,000,000 − 1, global_head + 1),  global_head = 0·16 + h
P = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
     10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
off_h = Σ_{h'<h} P_h' = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
     80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
Σ P = 160,003,086 → padded ⌈·/512⌉·512 = 160,003,584 rows = 128 shards × 1,250,028 rows
```
Dynamo stores `mult`, `P`, `off` as compile-time constants **and** asserts equality with the checkpoint I64 buffers at load.

### 5.2 Token history & EOS segmentation (`_shift_right_ignore_eos`, `[HF-M:L830-852]`)
`EOS = 248044` (`<|endoftext|>`; **not** `<|im_end|>`, so chat turn boundaries do not reset n-grams). History `h = [ctx(2) ‖ ids]`, `ctx` initialised to `[EOS, EOS]`, afterwards the last 2 ids (conv-state slot 2). Padding positions (`conv_mask = 0`) are replaced by `EOS` before hashing (`[HF-M:L1655-1658]`).
```
seg_start(t) = 1 + max{u < t : h[u] == EOS}   (0 if none)      // EOS at t itself does not cut t's own shifts
shifted_s[t] = (t − seg_start(t) ≥ s  ∧  t − s ≥ 0) ? h[t − s] : EOS,   s = 0,1,2
```

### 5.3 Row ids
```
mixed_n[t] = XOR_{s=0}^{n−1} (shifted_s[t] · mult[s])        (int64; max product 5.886e18 < 2^63 → no wrap)
for n ∈ {2, 3}, j ∈ 0..7:  head h = 8(n−2) + j
    row_h[t] = (mixed_n[t] mod P_h) + off_h                    (torch.remainder: non-negative)
```
Heads 0..7 = bigrams `(t, t−1)`, heads 8..15 = trigrams `(t, t−1, t−2)`; no unigram head. `head_dim_per_ngram = 2048/16 = 128`.

### 5.4 Dequantisation (`FP8Embedding.forward`, `[HF-FP8:L449-470]`)
Row `r` lives in shard `r ÷ 1,250,028`, local row `r mod 1,250,028`.
```
E[t, 128h + d] = rA( float(e4m3(table[row_h[t], d])) · 0.005126953125f )   // weight_scale = 0x3BA8 = 21·2^-12
```
The FP32 product is exact (4 + 5 significant bits); a single RNE to BF16 equals HF's BF16 multiply bit-for-bit. `|E| ≤ 448 · 0.00513 = 2.297`. E4M3 `0x7F/0xFF` = NaN: assert absent at pack time.

### 5.5 PLE layer math (`Qwen4MoeTextPLELayer.forward`, `[HF-M:L912-990]`)
Inputs: `X ∈ BF16[4, 2048]` (streams entering layer 1), `E ∈ BF16[2048]`.
```
Kp  = rA(W_key · E)                [8192]   W_key [8192, 2048]
K   = norm_key(Kp)                 grouped RMSNorm(1+w) → [4, 2048]
v   = rA(W_val · E)                [2048]   W_val [2048, 2048]
Q   = norm_query(X)                grouped RMSNorm(1+w) → [4, 2048]
g_s = rA( Σ_c rA(K_s[c]·Q_s[c]) / sqrt(2048) )                 // FP32 sum, one round, then /√2048
ĝ_s = sign(g_s) · sqrt(max(|g_s|, 1e-6))                         // sign(0) = 0 ⇒ ĝ = 0
G_s = rA( sigmoid(ĝ_s) · v )       [4, 2048]                     // gated_value (un-normalised)
Gn  = norm_conv(G)                 grouped RMSNorm(1+w)          // gated_value_normed
C[t, ch] = rA(silu( Σ_{j=0..3} w_conv[ch, 0, j] · Gn[t − 3·(3 − j), ch] ))   // dilation = ngram_size = 3: lags 0,3,6,9
PLE(X) = rA(G + C)                 [8192]
X ← rA(X + PLE(X))                 // then attn_hyper_connection (§3.3)
```
Conv state holds the last 9 rows of `Gn` (rows before sequence start = 0). `ple.conv1d` is zero-initialised in `_init_weights` but the checkpoint holds trained values (mean −0.0018, range [−0.318, 0.054]) — never skip it.

### 5.6 `.dynamo` v2 unwired-slab, demand-paged contract
- **Packing:** the converter concatenates the 128 shards (in shard order `0..127`) into **one** tensor `[160,003,584, 128]` E4M3 (row = 128 B) stored in the bundle's **unwired slab** (`unwired_data_offset` / `unwired_data_bytes`, slab base 16 KiB-aligned), with tensor flag `kTensorUnwired`. The per-tensor scale is stored in `DynamoTensorDesc::scalar_scale` as FP32 `0.005126953125f` (exactly the BF16 `0x3BA8` value, so §5.4 stays bit-exact). The I64 buffers (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) stay in the wired slab as small tensors and are asserted against §5.1 at load. There is no standalone `ple_table.bin`.
- **Mapping:** the loader opens a **second file descriptor on the same bundle without `F_NOCACHE`** (and without `F_RDAHEAD = 0`). It maps the unwired slab `PROT_READ, MAP_SHARED`, applies `madvise(MADV_RANDOM)`, and exposes it through `wrap_mmap_readonly`. That buffer is **excluded from every `MTLResidencySet`**. The wired trunk slab keeps its own `F_NOCACHE` descriptor (§0.7), so the two access patterns never share page-cache policy. The macOS unified-memory page cache therefore retains hot n-gram pages across requests.
- **Gather:** per token, 16 rows × 128 B = **2 KiB** from up to 16 distinct 16 KiB pages (≤ 256 KiB cold page-in per token). The rows go through §5.4 dequant into a wired BF16 staging ring `[kMaxTokensPerStep = 8, 2048]` (ring index `pos % 64`), which the layer-1 kernel consumes. Ids for position `t` depend only on `ids[t−2..t]`, so the gather for draft/verify rows is issued as soon as tokens are known and overlaps layer 0.
- **Budget:** 0 B minimum, ≤ 19.074 GiB maximum (page cache, reclaimable), never counted against `iogpu.wired_limit_mb`.

---

## 6. 10× Full Gated Attention (`full_attention`) + Sparse QSA Indexer

### 6.1 Projections & packing (`[HF-M:L1399-1488]`)
```
QG = rA(W_q · x)  [8192] viewed [16, 512]:  q_h = QG[h, 0:256],  gate_h = QG[h, 256:512]   // per-head interleaved!
k  = rA(W_k · x)  [2, 256] ;  v = rA(W_v · x) [2, 256]
q_h = q_norm(q_h)  (RMSNorm 1+w over 256) ;  k_g = k_norm(k_g) ;  v: no norm
```
Rows `[512h, 512h+256)` of `q_proj` are query head `h`, rows `[512h+256, 512h+512)` its output gate. GQA: query head `h` reads KV head `⌊h/8⌋`. `scale = 256^−0.5 = 1/16` (exact).

### 6.2 Partial interleaved mRoPE-64 (`[HF-M:L1040-1101, L1247-1289]`)
- `inv_freq[i] = 1 / (1e7 ^ (2i/64))`, `i = 0..31`, computed by torch in **FP32**. Dynamo embeds the 32 FP32 bit patterns produced by the identical torch expression (never recompute in Metal/FP64).
- Frequency slot `i` takes its position from axis T if `i ≡ 0 (mod 3)`, H if `i ≡ 1 (mod 3)` and `i ≤ 31`, W if `i ≡ 2 (mod 3)` and `i ≤ 29` (`[11,11,10]` interleaved: H = {1,4,…,31}, W = {2,5,…,29}, T = {0,3,…,30}). **Text-only ⇒ `pos_T = pos_H = pos_W = p` ⇒ standard 1-D RoPE**; vision `rope_deltas` are out of scope.
- `θ_i = float(p) · inv_freq[i]` — single FP32 multiply (no FMA, no FP64): at `p ≈ 2^20` the FP32 rounding of `θ_0` is up to ~2^-5 rad, and HF golden logits contain exactly this error. `cos_i = rA(cos θ_i)`, `sin_i = rA(sin θ_i)` (HF casts cos/sin to BF16; `attention_scaling = 1.0`).
- NeoX half-split on dims `0..63` only, pairs `(d, d+32)`, `d = 0..31`:
  `y_d = x_d cos_d − x_{d+32} sin_d`, `y_{d+32} = x_{d+32} cos_d + x_d sin_d`; dims `64..255` pass through. HF rounds `rA(rA(x·cos) + rA(rot·sin))`; dynamo FP32-fused single rounding is within G0.

### 6.3 Attention core
`s_j = (q_h · k_j) / 16` over the **visible set `𝒱(t)` defined by the indexer** (§6.5) — the indexer mask is the *only* attention mask (`build_attention_mask_from_topk`, `[HF-MU:L1578-1606]`; causality/padding are enforced inside the selection). Online softmax in FP32 (log2 domain, `q·(1/16)·LOG2E`), `o = Σ p_j v_j`, `o_h = rA(o)`.
Output: `a[h·256 + d] = rA(o_h[d] · rA(sigmoid(gate_h[d])))` → `out = rA(W_o · a)` (`W_o [2048, 4096]`, head-major input).

### 6.4 `Qwen4MoeTextQSAIndexer` (`[HF-M:L1292-1359]`)
```
QK = rA(W_iqk · x)   [640]:  q = QK[0:512] → [4, 128],  k = QK[512:640] → [128]
q_h = rope64( q_layernorm(q_h), p )               // RMSNorm(1+w) per head, then RoPE on dims 0..63 at token position p
group g = 4 consecutive valid tokens (4g .. 4g+3):
k̄_g = rA( mean_fp32(k_{4g}, …, k_{4g+3}) )       // raw k, NO norm before pooling
k̂_g = rope64( k_layernorm(k̄_g), p = position of the group's FIRST token (4g) )
score[t, g] = ( Σ_{h=0..3} ReLU( float(q_{t,h}) · float(k̂_g) ) ) / sqrt(128)     // FP32, no per-head weights
```
Cached state: `k̂_g` (BF16 `[128]`) per completed group + a 4-row tail of raw `k` with its cos/sin (`prepare_compression_groups`, `[HF-M:L1116-1179]`).

### 6.5 Selection (`select_compression_indices`, `select_topk_indices`, `[HF-M:L1104-1244]`; `create_compression_mask`, `[HF-MU:L1643-1700]`)
For an unpadded single sequence, query position `t` (0-based):
```
cg(t)  = ⌊(t + 1) / 4⌋                         complete groups visible to t
cand   = { g : g < cg(t) }                     (others score −inf)
G_sel  = top-min(512, #cols) of score[t, cand] (budget 2048 / 4); −inf picks discarded
𝒱(t)   = { 4g + o : g ∈ G_sel, o ∈ 0..3 }  ∪  { 4·cg(t) + o : o ∈ {0,1,2}, 4·cg(t) + o ≤ t }   // tail outside budget
```
- **Dense regime:** `cg(t) ≤ 512 ⇔ t ≤ 2050` ⇒ every complete group is selected ⇒ `𝒱(t) = {0..t}` = exact dense causal attention (dynamo uses the plain dense kernel and skips scoring).
- **Sparse regime (`t ≥ 2051`):** `|𝒱(t)| = 2048 + ((t+1) mod 4)`. **No forced self/local window or sink:** when `(t+1) mod 4 = 0`, token `t` lies in group `cg−1` and is visible only if that group is selected. Replicate exactly.
- Ties: HF default `torch.topk` is unspecified on ties; `deterministic=True` = stable descending sort ⇒ lower `g` wins. Dynamo: ties → lower `g` (**⚠ verify at M2 that no golden row sits on a budget-boundary tie**).
- Packed/padded batches: counts come from the cumulative-valid-token mask; padding never forms groups. Dynamo serves unpadded per-sequence caches.
- Kernel: decode/verify = `qsa_score` (4 heads × `cg` keys, FP32, ReLU-sum) → `qsa_topk512` (radix select on FP32 bits, ties → lower `g`) → `gqa_sparse_attn` gathering 2048 + tail rows. KV for all positions is still stored (selection is query-dependent).

---

## 7. 128×128 Block-FP8 Dequantisation, MoE (`E = 256`, top-8, `I = 512`) & `shared_expert`

### 7.1 Block-FP8 formula
For expert weight `W_q ∈ E4M3[N, K]` with `S ∈ F32[⌈N/128⌉, ⌈K/128⌉]` (name `weight_scale_inv`, but **multiplicative**, DeepSeek-V3 convention; sampled ≈ 4.1e-4–5.7e-4):
$$W[n,k] = \mathrm{e4m3}(W_q[n,k]) \cdot S[\lfloor n/128 \rfloor, \lfloor k/128 \rfloor]$$
Shapes: `gate/up [512, 2048]` → `S [4, 16]`; `down [2048, 512]` → `S [16, 4]`. All dims are multiples of 128 ⇒ **no tail blocks** (the loader asserts `N % 128 == 0 && K % 128 == 0`; HF's `_dequantize_fp8_weight` remainder branch is never exercised).
E4M3 decode is the template's zero-LUT bit-trick (`value·2^-8` via `half`, guard `0x7F/0xFF`).
**GEMV/GEMM rule:** accumulate `Σ_{k ∈ block} e4m3·x` in FP32 per 128-wide K block, multiply by `S[n_blk, k_blk]` and add to the FP32 row accumulator — i.e. the K loop **must split at every 128 columns** (unlike per-row FP8 in the Inkling template). Fixed order: blocks `k_blk = 0, 1, …` ascending.

### 7.2 Reference semantics vs HF GPU path
HF's GPU path (`FP8Linear`/grouped experts → Triton `finegrained_fp8.matmul`, `activation_scheme = "dynamic"`) quantises activations per (token, 128-col) block to E4M3 (W8A8). Dynamo's canonical numerics are **W8A16** (exact dequantised weight × BF16/half activation, FP32 accumulate) — strictly closer to the BF16 model. G2 goldens are therefore generated with HF **dequantised-weight eager experts** (BF16 math); W8A8 parity against vLLM/SGLang is a G3 tolerance, not a bitwise goal.

### 7.3 Metal 4 NAX expert GEMM (prefill `T > 8`, batched `B ≥ 16`)
- **Path A (default, zero-staging):** `matmul2d<half, metal_fp8_e4m3_format, float>`. Activations `bfloat → half` conversion is exact iff `2^-17 ≤ |x| ≤ 65504` (BF16 8 significant bits fit half's 11; below `2^-17` half subnormals drop bits, below `2^-25` flush) — sub-`2^-17` rounding is permitted within G0. **Range guard:** per input tile compute `amax` in the staging pass; if `amax > 65504` (or non-finite) the tile falls back to Path B. Gate/up inputs are `x_in` from the HC mixer (bounded by `max_s |N_s| ≤ √2048·max|1+w|`, ≈ 633 worst case on this checkpoint — guard never trips in practice); the down-proj input `h = silu(g)⊙u` is **not** statically bounded → guard mandatory.
- **Path B (exact fallback):** decode raw E4M3 (no scale) to `threadgroup bfloat` (exact: 4 significant bits) → `matmul2d<bfloat, bfloat, float>`.
- Both paths: tile `tilek = 128` (or a divisor) so each MMA chunk lies in one scale block; apply `S[n_blk, k_blk]` to the FP32 `cooperative_tensor` partial before accumulating. Never pass unscaled sums > 65504 through `half`; never fold `S` into `half/bfloat` tiles.

### 7.4 `Qwen4MoeTextTopKRouter` + experts + shared expert (`[HF-M:L651-747]`)
```
l   = rA(W_gate · x)               [256]   // BF16 logits (rounded!) — router weight BF16 [256, 2048]
p   = softmax_fp32(float(l))       [256]   // max-subtracted, precise::exp
(v_k, e_k) = top-8 of p            // dynamo: (value desc, index asc); ties → lower expert id
w_k = rA( v_k / Σ_{m=0..7} v_m )   // norm_topk_prob = true; renorm in FP32, then .to(BF16)
for each selected expert e (gate rows first, then up — HF fuses gate‖up at load):
    g = rA(W_g^e · x),  u = rA(W_u^e · x)                  [512]
    h = rA( rA(silu(g)) · u )                              [512]   SwiGLU
    y_e = rA( rA(W_d^e · h) · w_k )                        [2048]
shared:  s = rA(W_sd · rA(rA(silu(rA(W_sg·x))) · rA(W_su·x)))       [2048]
         σs = rA( sigmoid(rA(w_sgate · x)) )                       scalar  (shared_expert_gate [1, 2048])
out = rA( Σ_experts y_e + rA(σs · s) )
```
- **Expert-sum order:** HF eager `index_add_` adds experts in **ascending expert id** into a BF16 buffer (rounding after each add). Dynamo canonical: accumulate the 8 BF16 `y_e` in FP32 in ascending expert-id order (independent of slot order and of `R`), add `rA(σs·s)` last, round once; this differs from HF by ≤ a few BF16 ULP and is covered by G0. An opt-in `--hf-bitwise-moe` mode reproduces the per-add rounding.
- `w_k` is applied **after** `down_proj` (unlike Inkling's γ-before-w2).
- Multi-row verify (`R = 2..8`) uses the template's union-bucketed indirect dispatch (`ink_moe_verify_union` pattern) with identical per-(token, expert) FMA chains ⇒ rows-exact.
- Edge cases: NaN logits lose to every finite value; all-equal probabilities pick ids 0..7.

---

## 8. Built-in 1-Layer MTP (`mtp.layers.0`)

### 8.1 What upstream `transformers` specifies
**Nothing about the forward pass.** `Qwen4MoePreTrainedModel._keys_to_ignore_on_load_unexpected = [r"^mtp\."]` (`[HF-M:L1001]`) and `Qwen4MoeForCausalLM` adds `r"^mtp.*"` (`[HF-M:L2488]`); the config only records `num_mtp_layers` / `mtp_layer_types = ["indexed_attention"]` (`[HF-C:L167-182]`). All MTP math below is therefore sourced from `[SGL-MTP]` + `[MLXS]` + `[HDR]` and is **⚠ UNVERIFIED-UPSTREAM until M2/M3 golden-logit verification against HF-reconstructed and SGLang/vLLM MTP logits.**

### 8.2 Verified tensor contract (`[HDR]`)
`mtp.fc_embedding.weight [2048,2048]`, `mtp.fc_hidden.weight [2048,2048]`, `mtp.pre_fc_norm_embedding.weight [2048]`, `mtp.pre_fc_norm_hidden.weight [8192]`, `mtp.hyper_connection_mixer.*` (no inject), one full-attention + QSA + MoE decoder layer `mtp.layers.0.*` with its own attn/mlp hyper-connections (shapes = trunk full-attention layer; experts FP8 + `weight_scale_inv`), **no** PLE, **no** norm, **no** embedding/head (shared with trunk; `mtp_use_dedicated_embeddings = false`). 1,565 keys, 912,139,776 B.

### 8.3 Forward (`[SGL-MTP] _fuse_residual_linear_shared` L106-116; `[MLXS] transformer.zig` L22294-22346)
Inputs for draft position `p+1`: `Xprev = X_39[p] ∈ BF16[8192]` = trunk **pre-mixer** stream after layer 39 at position `p`; `tok = id[p+1]`.
```
e   = embed_tokens[tok]                                       [2048]
ê   = rA(W_fe · RMSNorm_{1+w}(e; pre_fc_norm_embedding))      [2048]
n   = RMSNorm_{1+w}(Xprev; pre_fc_norm_hidden)                 ONE RMS over all 8192 (NOT grouped)
Y_s = rA( rA(W_fh · n_s) + ê )                                 s = 0..3   (fc_hidden per stream + broadcast embedding)
Y   → mtp.layers.0 (attn_HC → full attention+QSA at position p+1 → inject → mlp_HC → MoE → inject)   // §3.3, no PLE
h   = mtp.hyper_connection_mixer(Y)                            [2048]
draft_logits(p+2) = lm_head · h                                // trunk lm_head
```
- `GemmaRMSNorm(hc_count·hidden_size)` in SGLang (`[SGL-MTP]` L74-85) and the explicit comment "ONE rms over all hc*H" in `[MLXS]` L22298 agree: **global** RMS over 8192 with `(1+w)` gain — distinct from every trunk 8192-wide norm (grouped). ⚠ Confirm at M2.
- Positions: MTP RoPE/QSA position = `p+1`; MTP keeps its **own** KV cache and QSA compressed-key history (dense ≤ 2050 rule applies to MTP positions too). `[MLXS]` L21756-21759: "stream_prev at positions p.., token_ids at p+1.., pos_offset = p+1 … logits for positions p+2".
- Multi-step chain ("trained multi-steps", README): step `k+1` feeds the MTP's own pre-mixer output stream `Y'` (not the mixed `h`) as `Xprev` plus the drafted token (`[MLXS]` L21760-21765). ⚠ Depth > 1 acceptance must be measured; the trained depth is undocumented.
- ⚠ `mtp.hybrid = true` and `mtp_use_hidden_state_from_layer = null` have no documented semantics; dynamo treats them as "use final-layer pre-mixer stream".
- ⚠ SGLang names the head `model.shared_head.head`; no such tensor exists ⇒ it must resolve to `lm_head.weight` (verify at M2 by comparing MTP logits with both candidates: only `lm_head` exists).

### 8.4 `T = 0` draft/verify contract (0-bit diff)
Draft `d_1..d_K` (`K ≤ 4` default, `K ≤ 7 = kMaxTokensPerStep − 1` max) with MTP; verify rows `[a, d_1..d_K]` (`R = K + 1 ≤ 8`) at `P..P+K` through the trunk in **strict rows-exact mode** (§0.4). That mode means: sequential recurrent GDN into the working state plus a replay tape; QSA scoring per row, with groups completed by earlier verify rows; and the rows-exact MoE union. Accept the longest prefix with `d_{r+1} == argmax_r` (ties → lowest id), emit the bonus token, and commit to `P + j + 1`. GDN state commits by flip-or-replay (§4.4.1), the conv/PLE rings by tape tail, and KV and QSA groups by advancing `committed_len` (unwired pools, no copy). **Contract (G1): greedy output with MTP on is bit-identical to MTP off**, independent of MTP numerics; MTP quality only affects the acceptance rate.

---

## 9. Tokenizer & Chat / Reasoning / Tool Template Contract

### 9.1 Vocabulary
- Canonical: `tiktoken.model` (4,579,414 B; 248,044 BPE ranks) loaded by `Qwen4Tokenizer` (`auto_map → tokenization_qwen4.Qwen4Tokenizer`, `trust_remote_code`), plus `num_reserved_special_tokens = 276` ⇒ `n_vocab = 248,320` (hard-asserted). Same BPE as Qwen3.5. `tokenizer-compat/tokenizer.json` (HF fast, `TokenizersBackend`) + Jinja is **compatibility only**: rendered strings match, **token ids may not** (compat cannot distinguish control tokens from user text).
- Pre-tokenisation regex (identical in `tokenization_qwen4.py` `pat_str` and compat `pretokenize_regex`):
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  (single-digit `\p{N}`; letters include `\p{M}` marks).
- Byte-level: `get_vocab` returns GPT-2 `bytes_to_unicode` surface forms; grammar engines must use raw tiktoken bytes (`init_xgrammar`).

### 9.2 Special tokens (`added_tokens_decoder`, ids 248044..248076; 248077..248319 = `<|reserved_token_N|>`)
| id | token | special | id | token | special |
|---:|---|:-:|---:|---|:-:|
| 248044 | `<\|endoftext\|>` (bos/pad/PLE-EOS) | ✓ | 248060–248065 | `<\|fim_prefix\|> <\|fim_middle\|> <\|fim_suffix\|> <\|fim_pad\|> <\|repo_name\|> <\|file_sep\|>` | ✗ |
| 248045 | `<\|im_start\|>` | ✓ | 248066 / 248067 | `<tool_response>` / `</tool_response>` (no longer rendered) | ✓ |
| 248046 | `<\|im_end\|>` (tokenizer eos) | ✓ | 248068 / 248069 | `<think>` / `</think>` | ✓ |
| 248047–248052 | `<\|object_ref_start/end\|> <\|box_start/end\|> <\|quad_start/end\|>` | ✓ | 248070–248071 | `<\|audio_start\|> <\|audio_end\|>` | ✓ |
| 248053–248057 | `<\|vision_start\|> <\|vision_end\|> <\|vision_pad\|> <\|image_pad\|> <\|video_pad\|>` | ✓ | 248072–248075 | `<tts_pad> <tts_text_bos> <tts_text_eod> <tts_text_bos_single>` | ✓ |
| 248058 / 248059 | `<tool_call>` / `</tool_call>` | ✓ | 248076 | `<\|audio_pad\|>` | ✓ |

`add_bos_token = false`, `bos_token = null` (no BOS prepended despite `bos_token_id = 248044`), `eos_token = <|im_end|>`, `pad_token = <|endoftext|>`, `model_max_length = 1,048,576`. Dynamo rejects image/video/audio parts (visual tower not loaded).

### 9.3 Segment encoding rule (`encoding_qwen4.py`)
Protocol text is emitted as **control segments** (`_sp`, `allow_special = True` → special strings become their single ids) and user/model data as **data segments** (`_dt`, `allow_special = False` → `encode(…, disallowed_special=())`, so a literal `"<think>"` in user text is ordinary BPE, e.g. `' <' 'think' '>'`). Segments are BPE-encoded independently and concatenated (no cross-segment merges).

### 9.4 Rendering
```
[system]    <|im_start|>system\n{content}[\n\n{tools block}]<|im_end|>\n
[user]      <|im_start|>user\n{content}<|im_end|>\n
[tool]      <|im_start|>tool\n{content}\n<|im_end|>\n
[assistant] <|im_start|>assistant\n<think>{reasoning.strip()}</think>{content.strip()}{tool_calls…}<|im_end|>\n
[tool call] <tool_call>\n<function={name}>\n<parameter={k}>\n{v}\n</parameter>\n…</function>\n</tool_call>
[gen]       <|im_start|>assistant\n<think>                 (effort ≠ off; NO newline after <think>)
            <|im_start|>assistant\n<think></think>         (effort = off)
```
- Every historical assistant turn has exactly one tight think block (empty ⇒ `<think></think>`); `preserve_thinking = True` by default (False drops reasoning before the last user turn). `developer` role → `system`; `reasoning` alias → `reasoning_content`.
- Reasoning effort: `THINKING_MAPPING[(enable_thinking, reasoning_effort)]` with `(None, None) → "high"`, `enable_thinking=False ≡ "off"`, conflicting combos raise. A system message `"Reasoning effort is set to {effort}."` is inserted at index 0 (token ids in README: `24342 286 4879 369 716 310 1496 13` for `high`). ⚠ Behaviour when the user also supplies a system message (merge vs separate turn) must be pinned with `Qwen4ChatEncoder` fixtures at M3.
- Tools block: `# Tools\n\nYou may call one or more functions …\n<tools>\n{json.dumps(tool, ensure_ascii=False)}\n…</tools>\n\nIf you choose to call a function …:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>` (prose reproduced from `_render_tools_block`; dynamo calls the reference encoder offline to produce byte-exact fixtures rather than re-typing prose). If tools exist and no system message, an empty system turn is synthesised.

### 9.5 Streaming parse rules (`parse_assistant_response_ids`, compat `response_template`)
Control ids: `<think> 248068`, `</think> 248069`, `<tool_call> 248058`, `</tool_call> 248059`, `<|im_end|> 248046` — boundaries are decided **by id, never by re-encoded text**. Since the prompt prefills `<think>`, the stream starts in REASONING; `248069` → CONTENT; `248058` → TOOL_CALL until `248059` (body must match `<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n`, params `<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>`, values kept as raw strings; schema-typed conversion is the caller's job); multiple tool calls may follow; `248046` ends the turn (trailing whitespace consumed). Missing close tags = incomplete (error on finish, hold-back while streaming).

### 9.6 Generation defaults
`generation_config.json`: `do_sample = true`, `temperature = 1.0`, `top_k = 20`, `top_p = 0.95`, `eos_token_id = [248046, 248044]`, `pad_token_id = 248044`. README: thinking `T=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0, repetition_penalty=1.0`; non-thinking `T=0.7, top_p=0.80, top_k=20, min_p=0, presence_penalty=1.5, repetition_penalty=1.0`; max reasoning 262,144 tokens, max final 131,072 tokens. Sampling order: logits (FP32) → penalties → temperature → top-k → top-p → min-p → sample (no softcap in this model).

---

## 10. G0–G3 Verification & Acceptance Gates

Gate definitions are repo-wide (`AGENTS.md`, roadmap):

| Gate | Definition | Runner |
|---|---|---|
| **G0** | Per-kernel unit oracle against FP32/FP64 reference math | `ctest` |
| **G1** | Engine determinism: 0-bit diff across runs; `T = 0` spec off == spec on (0-bit diff); rows-exact `R = 1` sequential vs `R = 1..8` batched verify; tiny synthetic FP32/BF16 fixtures | `ctest` + `tools/eval` |
| **G2** | Full-model golden-logit parity (KL21, top-1 match, max logit diff) against Hugging Face `transformers` BF16-activation eager math, with `FP8_Block128` experts and the `FP8_Embedding` PLE dequantised on the fly | `tools/eval` |
| **G3** | External serving-engine parity against SGLang (`qwen4_exp.py` / `qwen4_exp_mtp.py`, including MTP draft/verify logits), plus `localeval` quality/throughput gates | `tools/eval`, `localeval` |

All golden fixtures live read-only under **`tools/eval/golden/qwen4/`**. They are generated at M2 from `[HF-M]` with dequantised-weight eager experts and from SGLang for G3.

### 10.1 G0: per-kernel unit oracle (`ctest`)
Pass per output tensor: `rel_l2 ≤ tol.rel_l2` AND `max_abs ≤ tol.max_abs · max(1, max|ref|)` against the FP32/FP64 reference math (FP64 unless stated). Bitwise rows-exact checks belong to G1 (§10.2).

| Kernel family | Out dtype | `tol.max_abs` | `tol.rel_l2` | Mandatory edge cases |
|---|---|---:|---:|---|
| Embedding gather, argmax, top-k/top-p sampler, tokenizer | I32/BF16 | **0 (exact)** | **0** | ties → lowest id, NaN logits, all 33 specials, data-vs-control `<think>` encoding, README id dump reproduced |
| PLE hash (`splitmix64`, primes, ids) | I64 | **0 (exact)** | **0** | constants == checkpoint buffers; EOS-split histories (`[eos,eos|5,7,eos,9,11]`); first-token; padding→EOS; decode ctx carry-over == full recompute |
| PLE FP8 dequant (unwired slab) | BF16 | **0 vs `rA(e4m3·0x3BA8)`** | 0 | all 254 finite E4M3 codes; former shard-boundary rows `1250027/1250028` in the concatenated slab; `scalar_scale == 0.005126953125f` |
| `Qwen4MoeTextRMSNorm` (plain/grouped), `RMSNormGated` | BF16 | **0 vs HF-rounding twin** / `8e-3` vs FP64 | `4e-3` | `1+w` in FP32; zero rows (`r = 1e3`); grouped vs global; gated 3-rounding chain; sigmoid (not SiLU) |
| HC read/write + mixer | BF16 | `1.5e-2` | `6e-3` | `/4` placement, `2·sigmoid`, ascending-stream mean, identical-stream init, fused `HcWrite` == unfused |
| GDN conv + gates + L2 + recurrent | BF16 out / F32 state | `1.5e-2` (out) / `1e-4` (state rel) | `6e-3` / `1e-5` | `repeat_interleave` head map, softplus threshold 20, `A_log` extremes (`g ≪ 0`), `pos < 3` zero pad, commit-by-replay `S^{(j)}` for every `j ∈ 0..R−1` == `j+1` sequential decode steps (bitwise), all-accepted flip == replay, tape layout 28,928 B/row/layer |
| GDN chunked (prefill, C=64) | BF16 / F32 | `2e-2` / state `5e-4` | `8e-3` / `1e-4` | `T ∈ {1, 63, 64, 65, 4096}`, chunk + carried state, split-precision NAX vs SIMT, prefill → decode continuation |
| Full attention + mRoPE + gate | BF16 | `1.5e-2` | `6e-3` | interleaved-section map, FP32 `θ` at `p ∈ {0, 2^16, 2^20−1}`, BF16 cos/sin, per-head Q/gate interleave, GQA `h/8` |
| QSA indexer score/select | F32 scores / I32 idx | `1e-3` (scores) / **exact set** | `2e-4` | dense boundary `t = 2050/2051`, `(t+1) mod 4 = 0` self-exclusion, ties → lower `g`, group-start RoPE, mean-before-norm, tail tokens |
| Router softmax/top-8/renorm | F32/BF16 w, I32 ids | `1e-3` (w) / exact ids on margin rows | `2e-4` | BF16-rounded logits, ties → lower id, renorm then BF16 cast |
| FP8 experts (SIMT GEMV, NAX A/B) + shared + combine | BF16 | `1.5e-2` | `2e-3` | 128-K block scale split, range-guard fallback (`amax = 65504, 65520, Inf`), `0x7F` NaN, W8A16 vs FP64, ascending-expert FP32 sum, `--hf-bitwise-moe` == HF eager bitwise |
| MTP fusion + layer + mixer | BF16 / F32 logits | `1.5e-2` / `1e-3` | `6e-3` / `2e-4` | global (not grouped) 8192 RMS, broadcast `ê`, positions `p+1`, own KV/QSA cache, chained stream feed |

### 10.2 G1: engine determinism (`ctest` + `tools/eval`)

| Check | Fixture (`tools/eval/golden/qwen4/…`) | Pass criteria |
|---|---|---|
| **Run-to-run** | any prompt set, real model | **0-bit diff** in logits and token ids across 3 runs and across process restarts |
| **Rows-exact verify** | real model + `tiny/` | for every `R ∈ {1, …, 8}` (`kMaxTokensPerStep = 8`), row `r` of the `R`-row verify == the `R = 1` sequential call at `pos[r]` (**0-bit diff**) on every decode/verify kernel (GDN replay, QSA, MoE union, HC, attention) |
| **Spec parity (`T = 0`)** | `greedy-prompts.json` | **spec on == spec off: 100% bitwise token ids** over 256 tokens at 143 / 2K / 2,051 / 32K / 256K contexts; commit-by-replay at every `j ∈ 0..R−1` |
| **Tiny FP32** | `tiny/` (random weights, `D=64`, 8 layers = 6 GDN + 2 full, `hc=4`, PLE on layer 1 with tiny primes, `E=8,k=2`, QSA budget 8 / ratio 4, `T=48` so the sparse regime is exercised) | 48/48 top-1 identical; `max_abs ≤ 1e-2` vs FP64 HF; prefill == chunked == decode on rows-exact kernels; QSA dense/sparse switch bit-matches §6.5 |
| **Tiny BF16 teacher-forced** | `tiny/` + per-layer dumps (`X`, `x_in`, `inj`, GDN state, QSA indices) | every dumped tensor `rel_err ≤ max(2·oracle_err, 1e-3)`; **identical QSA selected sets** and top-k expert sets on margin rows |

### 10.3 G2: full-model golden-logit parity vs HF `transformers` (`tools/eval`)

Reference: `[HF-M]` eager math with BF16 activations, `FP8_Block128` experts and the `FP8_Embedding` PLE dequantised on the fly (§5.4, §7.1).

| Fixture (`tools/eval/golden/qwen4/…`) | Pass criteria |
|---|---|
| `hf-{short,long,32k,256k}-top20.safetensors` | mean **KL21 ≤ 4.0e-3 (short), ≤ 6.0e-3 (long ≤ 8K), ≤ 8.0e-3 (32K), ≤ 1.0e-2 (256K, sparse QSA)**; confident misses (`p1 − p2 ≥ 0.5`) ≤ 1 / 2 / 3 / 5; top-1 match ≥ 97% (≥ 95% at 256K); max \|logit diff\| reported per row and bounded by the M2 baseline. Thresholds are re-baselined at M2 as `max(stated, 2× HF-fp32-vs-HF-bf16 self-noise)` and frozen thereafter |
| `hf-mtp-reconstructed.safetensors` (MTP head per §8.3 run in HF eager math) | closes the ⚠ MTP items: global 8192 RMS, positions `p+1`, `lm_head` sharing |

### 10.4 G3: serving-engine parity vs SGLang + `localeval` (`tools/eval`, `localeval`)

| Check | Fixture / source | Pass criteria |
|---|---|---|
| **Trunk logits** | `sglang-{short,long}-top20.safetensors` (SGLang `qwen4_exp.py`, FP8 W8A8) | mean KL21 ≤ 1.4e-2, confident misses ≤ 2; QSA selected-set Jaccard ≥ 0.98 at 32K |
| **MTP draft/verify logits** | `sglang-mtp-{short,long}.safetensors` (`qwen4_exp_mtp.py`; `[MLXS]` fixture format "stream rows 0..T−2 + tokens 1..T−1 → logits 2..T") | draft KL21 vs SGLang ≤ 1e-2; position-1 greedy acceptance within 1.5 pp of SGLang |
| **`localeval` quality** | needle/RULER-style 128K & 1M prompts + task suite | no NaN/Inf; 1M decode completes; no quality regression vs SGLang beyond `localeval` thresholds |
| **`localeval` throughput** | M5 Max, batch 1 | decode ≥ 85% of the 614 GB/s weight roofline (≤ 10.8 ms/token at 4K) |
| **Residency** | runtime telemetry | wired ≈ 36.12 GiB weights + ≤ 0.2 GiB state/scratch, **independent of context**; KV pool, QSA keys and PLE unwired slab **never** in any `MTLResidencySet` (audit = 0 B); unwired high-water ≤ §1.6 (≈ 39.76 GiB at 1M, ±1%); PLE pages reclaimable under pressure; no `IOGPUMemory` wired-limit faults at 1M |

*Interpretation:* G0 + G1 + G2 catch implementation bugs; G3 qualifies serving. Every ⚠ item above (MTP fusion norm, MTP positions/head sharing, multi-step chain, MTP KV retention, QSA tie policy, reasoning-effort system merge) must be closed by a recorded G2/G3 fixture before Milestone 3 sign-off.

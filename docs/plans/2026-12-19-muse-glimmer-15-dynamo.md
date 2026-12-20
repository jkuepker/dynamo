# Muse-Glimmer-1.5-30B-NVFP4 (+ DFlash-2) — Dynamo Metal 4 Math & Integration Contract

- **Date:** `2026-12-19`
- **Source checkpoints:**
  - Target: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`17.43 GB` total, `~15.6 GB` text-only; local copy in `.worktrees/weights/Muse-Glimmer-1.5-30B-NVFP4`)
  - Drafter: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash2DraftModel`, `1.87 GB`, pre-quantized `W4A16_NVFP4`; local copy in `.worktrees/weights/Muse-Glimmer-1.5-30B-NVFP4-assistant`)
- **Authoritative reference:** `/opt/code/stator/docs/plans/2026-12-18-muse-glimmer-15-contract.md` and `/opt/code/stator/src/models/muse_glimmer/`.
- **Dynamo identity:**
  - `ModelFamily::MuseGlimmer = 3` (`--family muse_glimmer` or `--family glimmer`)
  - `TokenizerKind::MuseGlimmerHfJson = 4`
  - Kernel prefix: **`mg_*`** (enforced by `scripts/check_kernel_prefixes.sh`)
  - Metallib: `muse_glimmer.metallib` (compiled from `shaders/common/*.metal` + `shaders/muse_glimmer/*.metal`)
  - Directories: `src/models/muse_glimmer/`, `shaders/muse_glimmer/`, `tools/packers/muse_glimmer/`, `tests/muse_glimmer/`
  - Rollback flags: `DYNAMO_NO_MG_*=1`
  - Profiling flag: `DYNAMO_MG_PROFILE=1`

> Note: Dynamo is single-GPU Apple Silicon (M5 Max, Metal 4.0 / NAX, no TP=2 sharding). All tensors remain full unsharded dimensions.

---

## 1. Text-Only v1 Geometry (skip `model.vision_*`)

| Constant | Value | Notes |
|---|---:|---|
| `L` (`num_hidden_layers`) | `52` | `[SWA, SWA, SWA, Full]` × 13 |
| `H` (`hidden_size`) | `6656` | divisible by 128 and 16 |
| `I` (`intermediate_size`) | `19968` | SwiGLU, `3 × H` |
| `Hq` (`num_attention_heads`) | `32` | full unsharded |
| `Hkv` (`num_key_value_heads`) | `2` | GQA `16:1` |
| `Dh` (`head_dim`) | `128` | full head dim RoPE on SWA layers |
| `V` (`vocab_size`) | `202048` | `tie_word_embeddings = false` |
| `sliding_window` | `2048` | active on `l % 4 != 3` (`39` layers) |
| `max_position_embeddings` | `1048576` | 1M+ native context |
| `rope_theta` | `500000.0f` | NeoX `rotate_half` on `l % 4 != 3`; **NoPE** (`0`) on `l % 4 == 3` (`13` full layers) |
| `rms_norm_eps` | `1e-5f` | `embed_norm`, `input_layernorm`, `pre_feedforward_layernorm`, QK norm, final `norm` |
| `post_norm_eps` | **`1e-8f`** | `post_attention_layernorm`, `post_feedforward_layernorm` (**NOT `1e-5`!**) |
| `qk_scale_factor` | `3.87f` | applied to `Q` after weightless QK RMSNorm (on top of `1/sqrt(128)`) |
| `output_multiplier` | `0.19611613513818404f` | `1 / sqrt(6656 / 256)` — applied **before** softcap |
| `final_logit_softcapping` | `20.0f` | `logits = 20.0f * tanh(logits * output_multiplier / 20.0f)` |

---

## 2. Exact Tensor Schemas (`.dynamo` v2, single-GPU)

Skipped (text-only v1): `model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`.

| Tensor | Dtype / Shape (HF) | Quant / Notes |
|---|---|---|
| `model.language_model.embed_tokens.{weight,weight_scale,weight_scale_2}` | `U8 [202048, 3328]`, `F8_E4M3 [202048, 416]`, `F32 [1]` | `NVFP4_G16` |
| `lm_head.{weight,weight_scale,weight_scale_2}` | `U8 [202048, 3328]`, `F8_E4M3 [202048, 416]`, `F32 [1]` | `NVFP4_G16` |
| `model.language_model.norm.weight` | `BF16 [6656]` | **Standard RMSNorm (`x * w`, NOT `1 + w`!)**, `eps = 1e-5` |
| `layers.{l}.input_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`)**, `eps = 1e-5` |
| `layers.{l}.post_attention_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`)**, `eps = 1e-8` |
| `layers.{l}.pre_feedforward_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`)**, `eps = 1e-5` |
| `layers.{l}.post_feedforward_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`)**, `eps = 1e-8` |
| `layers.{l}.self_attn.q_proj.*` | `U8 [4096, 3328]`, `F8_E4M3 [4096, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.gate_proj.*` | `U8 [4096, 3328]`, `F8_E4M3 [4096, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.k_proj.*` | `U8 [256, 3328]`, `F8_E4M3 [256, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.v_proj.*` | `U8 [256, 3328]`, `F8_E4M3 [256, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.o_proj.*` | `U8 [6656, 2048]`, `F8_E4M3 [6656, 256]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.mlp.{gate,up}_proj.*` | `U8 [19968, 3328]`, `F8_E4M3 [19968, 416]`, `F32 []`, `F32 []` | `NVFP4_G16` |
| `layers.{l}.mlp.down_proj.*` | `U8 [6656, 9984]`, `F8_E4M3 [6656, 1248]`, `F32 []`, `F32 []` | `NVFP4_G16` |

**ModelOpt NVFP4 dequantization formula:**
- Low nibble = even column (`k`), high nibble = odd column (`k + 1`).
- E2M1 sign-magnitude LUT: `{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}`.
- `w_fp32 = e2m1 * fp8_e4m3(weight_scale[row, k/16]) * weight_scale_2` (verify decoded std `~0.01..0.05` via `--verify-nvfp4-dequant`).
- `weight_scale_2` stored in `DynamoTensorDesc::scalar_scale` (accept shape `[1]` or scalar `[]`); `input_scale` (if present) stored in `json_meta["input_scales"][tensor_name]`.
- `DynamoModelDims` block at header offset `152` is all-zero; dims live in `json_meta` (`"dynamo.bundle/v2"`).

---

## 3. Target Forward Pass Math (Strict Exact Decode/Verify)

1. **Embedding:**
   - `h = dequant_nvfp4(embed_tokens[tok])`
   - **Target ONLY:** `h = RMSNorm_noscale(h, eps = 1e-5f)` (`MuseGlimmerTextNormedEmbedding`).
   - **DFlash-2 drafter:** uses RAW `embed_tokens[tok]` **WITHOUT** `embed_norm`.
2. **Per layer `l = 0..51`:**
   - `x = CenteredRMSNorm(h, input_layernorm, eps = 1e-5f)` — `(x * rsqrt(mean(x^2) + eps)) * (1.0f + w)` in FP32, cast to BF16.
   - `Q = q_proj(x)` `[32, 128]`, `K = k_proj(x)` `[2, 128]`, `V = v_proj(x)` `[2, 128]`, `G = gate_proj(x)` `[32, 128]`.
   - Weightless QK RMSNorm (`eps = 1e-5f`): `Q = RMSNorm_noscale(Q, 1e-5f) * 3.87f`, `K = RMSNorm_noscale(K, 1e-5f)`.
   - `l % 4 != 3` (SWA): NeoX `rotate_half` RoPE (`theta = 500000.0f`) on `Q, K`.
   - `l % 4 == 3` (Full): **NoPE** (no RoPE).
   - Attention (`scale = 1.0f / sqrtf(128.0f)`, GQA `16:1`):
     - `l % 4 != 3`: causal sliding window `[max(0, pos - 2047), pos]` (`window = 2048` inclusive).
     - `l % 4 == 3`: causal full `[0, pos]` over paged KV pool.
   - Gated output: `attn_out = attn_out * sigmoid(G)` (FP32 sigmoid -> BF16).
   - `attn_out = o_proj(attn_out)`.
   - `h = h + CenteredRMSNorm(attn_out, post_attention_layernorm, eps = 1e-8f)`.
   - `x = CenteredRMSNorm(h, pre_feedforward_layernorm, eps = 1e-5f)`.
   - `mlp_out = down_proj(silu(gate_proj(x)) * up_proj(x))`.
   - `h = h + CenteredRMSNorm(mlp_out, post_feedforward_layernorm, eps = 1e-8f)`.
   - Tap export hook: if `l` in `{1, 13, 25, 37, 49}`, capture post-layer `h` for DFlash-2.
3. **Final norm, LM head, softcap:**
   - `h = StandardRMSNorm(h, model.language_model.norm, eps = 1e-5f)` (`x * w`, **NOT `1 + w`**!).
   - `logits = lm_head(h)` `[202048]`.
   - `logits = 20.0f * tanh(logits * 0.19611613513818404f / 20.0f)`.
   - Apply `output_multiplier` + softcap before `T > 0` sampling and `eval_prompt_logprobs`.

---

## 4. Metal 4 / NAX Engineering Rules

1. **Operand rule (`AGENTS.md §1.4`):** `fp4_e2m1` pairs **only** with `half`/`fp4`/`fp8` (never `bfloat`). Any activation cast to `half` for an FP4 NAX matmul MUST carry a range guard (`|x| <= 65504`, clamp or prescale + exact rescale). Accumulate in `float`, store `bfloat`.
2. **File math split:**
   - `*{nax,prefill,screen}*.metal` compile with `-ffast-math` (e.g. `mg_nvfp4_nax.metal`, `mg_attn_prefill_nax.metal`).
   - All other `.metal` files compile IEEE-strict `-fno-fast-math` (e.g. `mg_ops_strict.metal`, `mg_nvfp4_gemv.metal`, `mg_attn_decode.metal`, `mg_dflash_ops.metal`).
3. **Rows-exact G0:** `R = 1..32` (`flat32` tree verify supports `R <= 31`; `dyn_gemv` / decode / attention / norms / DFlash-2 ops match 1-row decode bit-for-bit).
4. **Spec parity:** Strict `T = 0` `off == dflash2 == suffix+dflash2` `0-bit` diff.

---

## 5. Tokenizer, Chat Template & Reasoning/Tool Parser

- Pre-tokenizer: `o200k` regex + `ByteLevel(add_prefix_space=false, use_regex=false)`, `ignore_merges = true`, prepend `<|begin_of_text|>` (`200000`).
- Special IDs: `bos=200000`, `eos=200001`, `eom=200007`, `eot=200008`, `pad=200018`, `start=200022`, `message=200023`, `dflash_mask=201818`.
- Stop IDs: `{200001, 200008}`.
- **Required fix vs `stator`:** `muse_glimmer_template.cpp` MUST honor `enable_thinking=false` cleanly (omitting/disabling `to=self` thinking prompt cue when disabled; default behavior preserved when `enable_thinking=true` / unset).
- Assistant output channels:
  - `<|start|>assistant to=self<|message|>...<|eom|>` → `DeltaChannel::Reasoning`
  - `<|start|>assistant to=commentary<|message|>...<|eom|>` → `DeltaChannel::Content`
  - `<|start|>assistant to=user<|message|>...<|eot|>` → `DeltaChannel::Content`
  - `<|start|>assistant to=<tool_name><|message|><atem:function_calls>...</atem:function_calls><|eom|/|eot|>` → tool call / content channel.

---

## 6. DFlash-2 Drafter (`Muse-Glimmer-1.5-30B-NVFP4-assistant`)

- `5` layers, `H = 6656`, `I = 19968`, `Hq = 32`, `Hkv = 8`, `Dh = 128`, `rms_norm_eps = 1e-5`, `rope_theta = 500000.0`, `sliding_window = 2048`, `is_causal = false`.
- `block_size = 16` (`max_draft_k = 15`), `mask_token_id = 201818`, `target_layer_ids = [1, 13, 25, 37, 49]`.
- `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`.
- Pre-quantized `W4A16_NVFP4`: `fc`, `layers.{l}.self_attn.{q,k,v,o}_proj`, `layers.{l}.mlp.{gate,up,down}_proj`.
- BF16: `hidden_norm`, `norm`, `layers.{l}.{input,post_attention}_layernorm`, `layers.{l}.self_attn.{q,k}_norm`, `layers.{l}.{attention,mlp}_conv.{base_kernel,kernel_projection.weight}`, `candidate_selector.{hidden_projection.weight,predecessor_codebook,successor_codebook}`.
- Reuses target's **raw (un-normed)** `embed_tokens` and target's `lm_head`.
- Default verify shape: `flat32` (`#1+#2` comb, `R <= 31`); no SVD `S=256` head screen (proven acceptance regression in `stator`).

---

## 7. Verification Gates

- **M0:** Foundation enums, CMake, prefix checker, `--family muse_glimmer|glimmer`, `0`-warning `-DDYNAMO_WERROR=ON`.
- **G0:** `test_mg_kernels` FP64 oracle + `0-bit` rows-exact `R=1..32` + NAX vs BF16 ABBA microbench; `test_pack_muse_glimmer.py` + `mg15_tiny.py` 4L synthetic parity.
- **G1:** 30B `canon-hash` `3/3` determinism + `gen-dump` `0-bit` `off == dflash2 == suffix+dflash2`.
- **G3:** Live HTTP `dynamo-serve` (`port 18287`, `--strict-rows-exact`), `10/10` `0-bit` parity + `/metrics`.
- **A2:** `GSM8K-25` (`--thinking off --pin-gsm8k`, target `>= 92–96%+`).
- **Bench:** Cooled (`gpu_C <= 49.5 °C`, `macmon pipe -i 250`) BetterBench `26.12.2.2` (`--spec suffix+dflash2`) + `localeval speed`.

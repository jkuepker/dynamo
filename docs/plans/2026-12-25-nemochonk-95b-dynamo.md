# NemoChonk-Nano-95B-A7B-Preview (+ Built-in MTP) — Dynamo Metal 4 Port & Math Contract

- **Date:** `2026-12-25`
- **Source checkpoint:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (59 GB safetensors; staged locally in `.worktrees/weights/NemoChonk-Nano-95B-A7B-Preview`)
- **Authoritative references:**
  - `/opt/code/magneto/docs/plans/2026-12-18-nemochonk-architecture.md`
  - `/opt/code/magneto/models/nemochonk/` (`config.hpp`, `weights_nemochonk.hpp`, `nemochonk_graph.{hpp,cpp}`, `nemochonk_state.{hpp,cpp}`, `nemochonk_engine.cpp`, `kernels/nemochonk_*.{hpp,hip}`)
  - `/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py`
  - `third_party/armature/src/tokenizer/{nemochonk_loader.cpp,nemochonk_specials.hpp,templates/nemochonk_template.cpp,parsers/nemochonk_parser.cpp}`
- **Dynamo identity:**
  - `ModelFamily::NemoChonk = 4` (`--family nemochonk` or `--family chonk`)
  - `TokenizerKind::NemoChonkTekken = 5` (maps to `armature::tokenizers::kHfBpeNemoChonk`)
  - Kernel prefix: **`nc_*`** (enforced by `scripts/check_kernel_prefixes.sh`)
  - Metallib: `nemochonk.metallib` (compiled from `shaders/common/*.metal` + `shaders/nemochonk/*.metal`)
  - Directories: `src/models/nemochonk/`, `shaders/nemochonk/`, `tools/packers/nemochonk/`, `tests/nemochonk/`
  - Rollback flags: `DYNAMO_NO_NC_*=1`
  - Profiling flag: `DYNAMO_NC_PROFILE=1`

> Note: Dynamo is single-GPU Apple Silicon (M5 Max 128 GiB unified memory, Metal 4.0 / NAX, `TP = 1`). All weights remain full unsharded dimensions — no TP sharding or P2P AllReduce.

---

## 1. Geometry & Memory Budget (Single-GPU M5 Max, 128 GiB)

| Constant | Value | Notes |
|---|---:|---|
| `n_layers` (sublayers) | `72` | `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` |
| Blocks (`blocks_of_sublayers`) | `40` | `32` GDP (`M`) + `8` DSA (`*`); `4` Dense FFN (`-`) + `28` Shortcut Latent MoE (`E`) |
| `dim` | `3072` | divisible by 128 and 64 |
| `vocab_size` | `262144` | Tekken v15 (`1000` specials + `261144` BPE base), untied embeddings |
| `num_residuals` | `3` | 3-stream wide residual (`wide_embedding = false`, `max_forget = 0.1f`) |
| `rms_norm_eps` | `1e-5` | plain weight (`x * w`, NOT `1 + w`) |
| `hidden_dim` (dense FFN) | `12288` | 4 dense FFN sublayers (`1, 3, 69, 71`) |
| `squared_relu_tanh_clamp_scale` | `16.0` | `clamped_relu2(x) = max(0, 16 * tanh(x / 16))^2` |
| **GDP** (`M`, 32 blocks) | `nh=24, dk=128, dv=64, H_r=3, conv_k=4` | `q_dim=3072, k_dim=9216, v_dim=4608, conv_C=16896`? Wait: `q=24*128=3072`, `k=24*3*128=9216`, `v=24*3*64=4608`, `C=16896`; `o_dim=1536` |
| **DSA** (`*`, 8 blocks) | `nq=16, nkv=1, hd=256` (NoPE) | Indexer: `ih=4, ihd=128, topk=2048, ln_eps=1e-6`, attention scale `1/16` |
| **Shortcut Latent MoE** (`E`, 28 blocks) | `E=512, topk=10, latent=768, hidden=4096` | `routed_scale=3.16`, `shared_hidden=4096`, OCP MXFP4 (`E2M1` + `UE8M0` block-32) |
| **Built-in MTP** | `n_layers=1, depth=3` | Single-stream DSA + Shortcut Latent MoE (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`) |

**Unified Memory Footprint (128 GiB M5 Max, ~96 GiB Metal working set):**
- Text-only `.dynamo` v2 bundle (`weight_tier = 0`: `bf16+mxfp4`, vision encoder `3.11 GiB` skipped):
  - Routed MXFP4 experts (28 MoE blocks): `44.625 GiB`
  - Dense BF16 trunk (GDP, DSA, dense FFNs, shared experts, routers, latent projs, norms, F32 biases/logits): `6.70 GiB`
  - `tok_embeddings.weight` + `output.weight` (BF16): `1.500 + 1.500 = 3.00 GiB`
  - Optional built-in MTP (`kTensorMtpModule`): `1.749 GiB`
  - **Total wired weights:** **`55.83 GiB`** base / **`57.58 GiB`** with MTP (`<= 20` `MTLResidencySet` shards, `~2.9 GiB/shard`).
- Unwired demand-paged state (per slot, `page_tokens = 256`):
  - GDP FP32 state per record: `32 × 24 × 64 × 128 × 4 B = 24.0 MiB`; BF16 conv state: `32 × 3 × 16896 × 2 B = 3.09 MiB` (`27.1 MiB/record`).
  - Per slot with `mtp_depth = 3`: `1` committed + `3` private spec verify records (`O(1)` accept swap) = `108.4 MiB/slot`.
  - DSA paged BF16 KV (`8` trunk + `1` MTP = `9` layers, `n_kv = 1`, `hd = 256`, `ihd = 128`): `320 KiB/layer/page = 2.81 MiB/page` across 9 layers (`720 MiB` for full 64K context).

---

## 2. `.dynamo` v2 On-Disk Schema (`tools/packers/nemochonk/pack_nemochonk.py`)

- Header: `format_version = 2`, `model_family = 4 (NemoChonk)`, `tokenizer_kind = 5 (NemoChonkTekken)`, `dims` all-zero (geometry lives in `json_meta` `"dynamo.bundle/v2"`).
- `weight_tier = 0` (`bf16+mxfp4`): preserves exact checkpoint precision (BF16 trunk + OCP MXFP4 routed experts).
- `QuantKind::MXFP4_G32 = 20` (family-local constant `kQuantMxfp4G32 = 20`, `DType::FP4_E2M1_PACKED = 11`, `group_size = 32`):
  - Per MoE block `m` (and `mtp_layers.0`):
    - `layers.{m}.experts.w1`: `shape = [E, I, latent]`, `data` = packed E2M1 U8 `[E, I, latent/2]`, `aux` = UE8M0 U8 `[E, I, latent/32]`.
    - `layers.{m}.experts.w2`: `shape = [E, latent, I]`, `data` = packed E2M1 U8 `[E, latent, I/2]`, `aux` = UE8M0 U8 `[E, latent, I/32]`.
- Casts performed once at pack time (BF16 -> F32, matching `magneto` loader):
  - `wide_residual_readout.read_logit`, `*.{attention,ffn}_connection.{reader.read_logit,writer.write_logit,writer.discount.retention_logit}`, `*.shortcut_moe_reader.read_logit` -> F32 `[num_residuals]`.
  - `*.attention.decay.{A_log,dt_bias}` -> F32 `[n_v_heads]`.
  - `*.router_biases` -> F32 `[num_experts]`.
- MTP tensors (`mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_norm.weight`, `mtp_linear.weight`, `mtp_layers.0.*`) carry `kTensorMtpModule` (`flags |= kNcFlagHasMtp`).
- Skipped: `vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, `vision_language_adapter.*`, `mm_embeddings.*`, and unused `*.qscale_*`.

---

## 3. Exact Verified Forward Math Contract

1. **Wide residual (`S = num_residuals = 3`, `max_forget = 0.1f`, streams in BF16):**
   - Init: `streams[t, s, d] = tok_embeddings[tok_t, d]`.
   - `read_rmsnorm(streams, rl, w)`: `mix = sum_s sigmoid(rl[s]) * f32(streams[t, s, d])` (FP32, ascending `s`); `out = bf16(mix * rsqrt(mean(mix^2) + rms_eps) * w)`.
   - `write(streams, u, extra, wl, kl)`: `w[s] = 2 * sigmoid(wl[s])`, `r[s] = 1 - max_forget * sigmoid(-kl[s])`, `streams = bf16(streams * r[s] + (f32(u) + f32(extra)) * w[s])`.
2. **GDP mixer (`M`, 32 blocks):**
   - `xn = read_rmsnorm(streams, att_read_logit, attention_norm)`.
   - `q = bf16(xn @ wq^T)` `[T, nh*128]`, `k = bf16(xn @ wk^T)` `[T, nh*Hr*128]`, `v = bf16(xn @ wv^T)` `[T, nh*Hr*64]` (head-major `[h][r][d]`), packed into `qkv [T, qd+kd+vd]`.
   - `gate = bf16(xn @ wo_gate^T)` `[T, nh*64]`, `dec = bf16(xn @ w_decay^T)` `[T, nh]`, `bl = bf16(xn @ w_beta^T)` `[T, nh*Hr]`.
   - Causal depthwise Conv1D (`K=4`, no bias, `w[:, 3]` = current token) + SiLU -> split `q, k, v`. Conv state = last `K-1` pre-conv BF16 `qkv` rows.
   - FP32 Householder rank-`H_r` recurrence on FP32 `S[nh, 64, 128]`:
     - `log_decay = -exp(A_log[h]) * softplus(dec + dt_bias[h])` (`softplus(x) = x < 20 ? log1p(exp(x)) : x`).
     - `q_n = l2norm(q, 1e-6) * rsqrt(128)`, `k_r = l2norm(k_r, 1e-6)`.
     - `r = 0`: `S *= exp(log_decay)`; for `r = 0..H_r-1`: `S += sigmoid(bl_r) * (v_r - S @ k_r) k_r^T`; after `r = H_r-1`: `o = bf16(S @ q_n)`.
   - Gated RMSNorm (`norm_before_gate = False`, group = 64, `silu`, `eps = 1e-5`): `g = o * silu(gate)`, `y = bf16(RMSNorm_64(g, rms_eps) * o_norm)` -> `mixer_out = bf16(y @ wo^T)`.
3. **DSA sparse MQA (`*`, 8 blocks, NoPE):**
   - `q = bf16(xn @ wq^T)` `[T, nq, hd]`, `k = bf16(xn @ wk^T)` `[T, hd]`, `v = bf16(xn @ wv^T)` `[T, hd]`.
   - Indexer: `qi = bf16(LayerNorm(xn, q_input_norm, idx_eps) @ wq_b^T)` `[T, ih, ihd]`, `ki = bf16(LayerNorm(bf16(xn @ indexer.wk^T), k_norm, idx_eps))` `[T, ihd]` (cached per pos), `wi = bf16(xn @ weights_proj^T)` `[T, ih]`.
   - Cache `k, v, ki` into paged DSA pool.
   - Indexer score: `s(t, j) = sum_h (wi[t, h] * (ih * ihd)^-0.5) * max(0, dot(qi[t, h], ki[j]))` for `0 <= j <= pos_t`.
   - Selection: exact dense `[0, pos_t]` when `pos_t + 1 <= topk`; else top-`topk` by `(score desc, j asc)`, emitted in ascending `j` order.
   - BF16 MQA (`scale = 1 / sqrt(hd)`, FP32 online softmax) -> `mixer_out = bf16(o @ wo^T)`.
4. **Wide residual write + FFN:**
   - **Critical ordering for Shortcut MoE (`E`):** read `sc = read_rmsnorm(streams_pre, shortcut_moe_reader.read_logit, shortcut_moe_pre_norm)` **BEFORE** writing `mixer_out` into `streams`!
   - Write `streams = write(streams, mixer_out, none, att_write_logit, att_retention_logit)`.
   - **Dense FFN (`-`):** `xf = read_rmsnorm(streams, ffn_read_logit, ffn_norm)` -> `h = bf16(clamped_relu2(bf16(xf @ w1^T), 16.0f))` -> `out = bf16(h @ w2^T)` -> `streams = write(streams, out, none, ffn_write_logit, ffn_retention_logit)`.
   - **Shortcut Latent MoE (`E`):**
     - `logits = f32(sc @ moe_gate^T)`, `p = sigmoid(logits)`, `key = (bias_on_logits ? logits : p) + router_biases`, top-`k` by `(key desc, id asc)`, `w_k = p[id_k] / sum(p[top]) * routed_scale`.
     - `z = bf16(sc @ routed_expert_down_proj^T)` `[T, latent]`.
     - `y = bf16(sum_k w_k * (f32(clamped_relu2(z @ W1_e^T, 16.0f)) @ W2_e^T))` (MXFP4 E2M1 + UE8M0 block-32; stage-1 intermediate stays **FP32**!).
     - `routed = bf16(rmsnorm(y, routed_expert_norm, rms_eps) @ routed_expert_up_proj^T)`.
     - `xf = read_rmsnorm(streams, ffn_read_logit, ffn_norm)` (post-mixer streams) -> `shared = bf16(clamped_relu2(bf16(xf @ shared_w1^T), 16.0f) @ shared_w2^T)`.
     - `streams = write(streams, routed, shared, ffn_write_logit, ffn_retention_logit)`.
5. **Final readout & logits:**
   - `h_final = read_rmsnorm(streams, wide_residual_readout.read_logit, norm.weight)`.
   - `logits = f32(h_final @ output.weight^T)` (`[T, vocab_size]` FP32; no logit softcap).
6. **Built-in MTP (`depth = 3`, `--spec mtp`):**
   - `en = rmsnorm(embed[next_tok], mtp_norm_e)`, `hn = rmsnorm(h_post_norm, mtp_norm_h)`.
   - `x0 = bf16([en | hn] @ mtp_linear^T)`.
   - Single-stream residual DSA + Shortcut Latent MoE (`mtp_layers.0.*`):
     - `h1 = x0 + DSA(rmsnorm(x0, attention_norm))` (uses its own DSA KV layer ordinal `num_dsa_layers`).
     - `h2 = h1 + routed(rmsnorm(x0, shortcut_moe_pre_norm)) + shared(rmsnorm(h1, ffn_norm))`.
   - `h_next = rmsnorm(h2, mtp_norm)`; draft logits = `f32(h_next @ output.weight^T)` -> greedy argmax; next chained depth feeds `h_next` and the drafted token.

---

## 4. Metal 4 / NAX Kernel Plan (`shaders/nemochonk/`, prefix `nc_*`)

| File | Math Mode | Purpose |
|---|---|---|
| `nc_common.h` | header | Structs, BF16/E2M1/UE8M0 helpers, exact `clamped_relu2` |
| `nc_wide_gdp.metal` | IEEE-strict (`-fno-fast-math`) | Wide residual init/read_rmsnorm/write, RMSNorm, LayerNorm, embed gather, GDP conv1d+silu (split), GDP rank-3 Householder step, GDP gated RMSNorm |
| `nc_bf16_gemv.metal` | IEEE-strict (`-fno-fast-math`) | Rows-exact `R = 1..4` BF16 GEMV (BF16 or F32 out) + device greedy argmax (lowest id on tie, NaN -> -inf) |
| `nc_dsa_moe.metal` | IEEE-strict (`-fno-fast-math`) | `clamped_relu2`, sigmoid top-K router, rows-exact MXFP4 MoE (`R = 1..4`, stage-1 F32), DSA KV/IK write, lightning indexer top-K, exact BF16 dense/sparse MQA, MTP concat/add/gather |
| `nc_bf16_prefill_nax.metal` | `-ffast-math` | M5 NAX `bfloat × bfloat -> float` (`BM=64, BN=64, BK=32`) for prefill trunk & LM head (`T > 4` when `!strict_rows_exact`) |
| `nc_mxfp4_moe_prefill_nax.metal` | `-ffast-math` | Expert-grouped MXFP4 MoE prefill: on-device bucketing + exact MXFP4-to-`bfloat` dequant + M5 NAX `bfloat × bfloat -> float` (stage 2 uses hi+lo BF16 split for F32 intermediate fidelity) |

**Rows-Exact Invariant (`G0-NC`):**
- Every decode / MTP-verify step (`R = 1..4`) dispatches ONLY IEEE-strict, row-invariant kernels (`nc_bf16_gemv`, `nc_wide_gdp`, `nc_dsa_moe` SIMT MXFP4 MoE + MQA + indexer).
- Therefore greedy `T = 0` output with `--spec mtp` is **0-bit identical** to `--spec off` (`DYNAMO_NO_NC_PREFILL_NAX=1` and `DYNAMO_NO_NC_MOE_NAX=1` provide instant rollbacks).

---

## 5. Verification Gates

1. **M0 (Scaffold):** `ModelFamily::NemoChonk = 4`, `TokenizerKind::NemoChonkTekken = 5`, `CMakeLists.txt`, `check_kernel_prefixes.sh`, `registry.cpp`, `main_serve.cpp`, `main_bench.cpp`, `test_registry`, `test_tokenizer` (Tekken v15 + chat template + `[THINK]`/`[TOOL_CALLS]` parser via `armature`).
2. **G0-NC (Packer + Kernel Oracles):**
   - `tools/tests/test_pack_nemochonk.py`: synthetic `nemochonk-tiny` (`M-*E`, + MTP) pack -> load round-trip, MXFP4 exact round-trip, tensor flag/alignment checks.
   - `tests/nemochonk/test_nc_kernels.mm`: FP64 CPU oracle parity for every `nc_*` kernel + `0-bit` rows-exact (`R = 1..4`) + NAX prefill parity (`rel_l2 < 5e-3`).
3. **G1-NC (`nemochonk-tiny` Golden Logit Parity):**
   - `tests/nemochonk/test_nc_forward.cpp`: loads packed `nemochonk-tiny.dynamo` (generated from `magneto/tools/gen_nemochonk_tiny_golden.py`), verifies prefill & decode logits vs FP64 golden (`max_abs_diff < 2e-2`, `nonfinite == 0`), prefill == 1-by-1 decode, and `T = 0` `off == mtp` `0-bit` parity.
4. **G2-NC / G3-NC (Live 95B on `endor`):**
   - Pack real `NemoChonk-Nano-95B-A7B-Preview` -> `.worktrees/weights/nemochonk-nano-95b-a7b.dynamo` (`~57.6 GiB`).
   - `3x canon-hash` determinism + `--strict-rows-exact` `gen-dump` `0-bit` `off == mtp`.
   - Live HTTP `dynamo-serve` (`port 18287`, `--strict-rows-exact`): `10/10` `0-bit` parity (`off == mtp`), `/v1/models`, `/metrics`, `/slots`, `/server_info`, `/health`.
   - Official `localeval speed` (`--spec off`, `--spec mtp`) + `GSM8K-25` (`--pin-gsm8k`) via `fleetq --quiet gpu,cpu`, logged to `unanimis`, `STATE.md`, and `engine-spec`.

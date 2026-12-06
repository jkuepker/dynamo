# Dynamo P6: Metal 4 NAX Quantization (FITQ v1.0 → DynamoQ), Standalone Qwen4 DFlash2, Tier-0 Suffix Cascade & NAX-Draft-16

Owner: `p6a-spec-arch` (branch `feat/p6a-spec-arch`). Date: 2026-12-06. Status: **Pass 2** (architecture, math,
layouts and gates are normative; every empirical cell is filled from verified reports: staged assets #104 /
`fleetq #16358`, NAX silicon matrix #105 + reviewer SIGN-OFF #106 / `fleetq #16391`; remaining `[ESTIMATE …]` tags are
planning estimates, not measurements).

Normative companions (this document never overrides them silently; every deviation is listed in §0.2):
`AGENTS.md` (§1–§7), `STATE.md` (M5 `qwen4-v0.4.0`), `docs/plans/2026-12-04-qwen4-math-contracts.md` (cited as
**[MC §n]**), `include/dynamo/format.hpp`, `include/dynamo/types.hpp`, `src/format/bundle_{header.cpp,mmap.hpp,mmap.mm}`,
`src/models/qwen4/qwen4_{graph,constants}.{hpp,cpp}`, `src/models/inkling2/dflash_drafter.hpp`,
`src/cache/suffix_automaton.hpp`, magneto read-only references `include/magneto/fitq.hpp`,
`core/runtime/formats/fitq_reader.cpp` (cited as **[FQ-R:Lnnn]**), `core/kernels/fitq_device.cuh` (**[FQ-D:Lnnn]**),
`models/qwen4/src/qwen4_{dflash,graph}.hpp` (**[MG-Q4]**), `docs/plans/2026-12-05-qwen4-fitq.md` (**[MG-PLAN]**), and the
Xcode SDK `MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h` (**[MPP:Lnn]**).

---

## 0. Conventions, Reconciliations & Placeholder Index

### 0.1 Notation

- `rA(x)`: IEEE RNE to BF16 (as [MC §0.1]). `rH(x)`: RNE to `half`. `f16(h)`: exact IEEE fp16 → fp32
  (`fitq_f16_to_f32`, subnormals/Inf/NaN exact, [FQ-R:L770-792]).
- `H_b`: unnormalized Sylvester Hadamard of order `b = 2^m` (`H_1 = [1]`, `H_{2n} = [[H_n, H_n],[H_n, −H_n]]`), symmetric,
  `H_b H_b = b·I`. `Ĥ_b = H_b / √b` (orthonormal). Block-diagonal application over a length-`K` vector (`K % b == 0`)
  is written `H_b^{⊕}`.
- `σ ∈ {±1}^K`: sign vector, stored as bits: bit `(i & 31)` of word `i >> 5` set ⇔ `σ_i = −1` (FITQ §5.5 packing,
  [FQ-R:L839-849]). `D_σ = diag(σ)`.
- GEMM orientation (NAX): `C[M, N] = A[M, K] · B[K, N]`; **activations are always the left operand `A`, weights the right
  operand `B`** (forced: `int4b`/`int2b` are right-operand-only, [MPP:L52-71]).
- GiB = 2^30 B, MiB = 2^20 B; GB = 10^9 B (bandwidth only).
- Shader math mode: **FAST** = `-ffast-math` (file name matches regex `(nax|prefill|screen)` *anywhere* in the file name,
  `cmake/Metal4.cmake:71`), **STRICT** = `-fno-fast-math` (everything else).

### 0.2 Reconciliations with the task brief (resolved here, normative)

| # | Brief statement | Verified fact (source) | Resolution in this spec |
|---|---|---|---|
| R1 | Code symbols `DTypeId`, `TensorRole`, `QuantMeta`, `BundleHeader`, `TensorDesc`, `MappedBundle`, file `src/format/dynamo_format.cpp` | Actual: `DType` (`types.hpp:46`), `QuantKind` (`format.hpp:60`), `DynamoHeader` (`format.hpp:145`), `DynamoTensorDesc` (`format.hpp:199`), `BundleMmap` (`bundle_mmap.hpp:50`), `TensorLayoutFlags`, `TensorFlags`; loader = `src/format/bundle_header.cpp` + `bundle_mmap.mm` | Spec uses the real names; brief names appear only in this mapping. `TensorRole` has no on-disk field — roles live in tensor names / JSON meta. `QuantMeta` ≙ the new 40 B `DynamoQMeta` overlay (§3.1). |
| R2 | "`<= 24` `MTLResidencySet` shards" for weights | `kMaxWeightResidencyShards = 20` (`bundle_mmap.hpp:33`), shards 20..23 = runtime (`qwen4_constants.hpp:77-79`) | **Weights ≤ 20 shards; total ≤ 24.** All FITQ/DynamoQ/drafter weights share the 20 weight shards. |
| R3 | Unwired `int8row` PLE slab "≈ 9.54 GiB vs 19.07 GiB FP8" | FITQ `int8row` = `u8[128]` + fp16 scale per row ([MG-PLAN §1.1], [FQ-R:L1920-1938]): `160,003,584 × 130 B = 20,800,465,920 B = 19.372 GiB` (larger than FP8's 19.074 GiB). `9.537 GiB = 160,003,584 × 64 B` is a **4-bit** row payload | Phase B budgets the true **19.372 GiB** `int8row` slab (verified, `@p6a-stage-assets` #104: `128 × 162,503,640 B = 20,800,465,920 B`). The ~9.5 GiB figure is realised only by the Phase C `DynamoQ_Row_Int4` PLE repack (§3.1.4: `9.537 GiB` payload + `0.298 GiB` scales = `9.835 GiB`). Note: #104's per-shard total `162,503,640 B = 160,003,584 + 2,500,056` implies a **2 B (fp16) `scale` per row**, consistent with the reader's fp16 check ([FQ-R:L1697-1699]); the "FP32 scale" wording in #104 is arithmetically inconsistent with its own total and is overridden here. |
| R4 | FITQ + DFlash2 "lands at ~21.8 GiB wired" | Verified: text-only FITQ wired weights `22,924,359,448 B = 21.350 GiB` + drafter `455,691,776 B = 0.4244 GiB` = **`23,380,051,224 B = 21.775 GiB` weights only**; per-slot state (135 MiB budget, 128.90 MiB codec, `STATE.md`) and DFlash2 KV ring (10.31 MiB/slot) are extra | §2.6 itemizes weights / state × slots / scratch separately and compares FP8 on the same basis (FP8's 36.12 GiB is also weights-only). |
| R5 | `off == dflash2 == mtp` across FITQ targets | FITQ main asset ships **no MTP** (`meta.recipe.mtp = "omit"`, 0 `mtp.*` tensors, verified #104) | `mtp` cells are **N/A for FITQ** unless the optional MTP sidecar (§2.4.9: FP8 `mtp.*` tensors from the M2 bundle) is loaded. Parity does not depend on drafter numerics, so the sidecar is legal. |
| R6 | "Native NAX for `bfloat × int4b/int8/uint4b`; register dequant for non-power-of-2 `t3/t5/t6`" | **All 7 FITQ packed codes are trellis codes** (SyAv / split Q2/Q3) that decode to `u8` ([FQ-R:L739-768], [FQ-D:L79-279]); none is a bit-packed int. `plain8`/`int8row` are offset-binary `u8` with centre 128 ([FQ-R:L1899,L1933]) | §2.3: packed codes → trellis-decode to a threadgroup `int8` tile (per-code zero-point `z_ct`) → `bfloat × int8_t → float`; `plain8` → `bfloat × uint8_t → float` direct-from-device with exact `−128·Σx'` correction or XOR-staged `int8`. Native `int4b`/`int2b` is a **DynamoQ (Phase C)** feature. |
| R7 | NAX operand rule "`bfloat` pairs only with `bfloat/int8/int4/int2`" (`AGENTS.md` §1.4) | SDK also lists `bfloat × uint8_t / uint4b / uint2b / half / float` ([MPP:L34-71]) | `bfloat × uint8_t → float` is used by FITQ `plain8`. **Proposed `AGENTS.md` §1.4 amendment (coordinator):** add `uint8/uint4b/uint2b` (offset-binary with exact FP32 zero-point epilogue). `float × float` and `bfloat × fp8` remain forbidden. |
| R8 | G2 "`KL21 ≤ 0.025` vs BF16 reference" | HF FP32-vs-BF16 self-noise on `short` = 0.1065; Dynamo FP8 measured `short` 0.057–0.093, `long` 0.016–0.024 (`STATE.md`) | §3.6 binds `KL21 ≤ 0.025` to the **`long_architecture` suite** only; `short` is gated relatively (`≤ 0.213097` absolute and `≤ KL21_FP8,short + 0.030`). |
| R9 | Tree verify `R = 12..16` "with zero per-node `gdn_state` copies" | Verify must emit an output at **every** node; branch nodes need the state after their parent | §4.4.3 specifies **in-kernel ancestor re-replay** (reload `gdn_state[c]` slice + replay the fork prefix in registers) — zero device copies, cost = fork depth. `R > 8` stays **family-internal** (`qwen4::kMaxTreeRows = 16`); `types.hpp` `kMaxTokensPerStep = 8` is untouched. |

### 0.3 Evidence index (Pass 2: every measured/asset item is resolved and inlined)

| ID | Where | Source |
|---|---|---|
| `N-OP-*`, §1.2 packing table | §1.1–§1.2 | `@p6a-nax-bench` #105 (`feat/p6a-nax-bench` @ `dc95dfb`, `fleetq #16391`), reviewer SIGN-OFF #106: SDK 27.2 / Metal toolchain `v27.2.47.0` (`metal/32023`), silicon one-hot probe over 8,192 packed elements per sub-byte type, FP64/INT64 oracle table |
| WHT table (8 rows) | §1.3.3 | #105: WHT-128/256, register (simd-shuffle) vs threadgroup-memory, `bf16` vs `int8+scale` out, `M ∈ {1,8,16,2048}`, `D = 2048` |
| `N-GEMM-*` | §1.4.2 | #105: 5 Qwen4 shapes × 10 operand families × `M ∈ {1,8,16,64,512,2048}`, auto-tuned over 8 tiles |
| `N-TEL-*` | §1.4.3 | #105 `macmon pipe -i 250` (321 samples, 131 GPU-busy) |
| assets | §2.1, §2.6, §3.0 | `@p6a-stage-assets` #104 (`fleetq #16358`) |
| `S-1..S-6` | §4.6 | `[ESTIMATE @p6a-spark-budget]` — planning estimates for Phase D, confirmed on `spark1`/`spark2` before Phase D starts (not part of the Phase B/C evidence) |

Items that can only be known at run time (live scratch bytes, byte-disjointness / boundary pages of a given `.fitq`, gate baselines) are
computed and enforced by the loader / gate (§2.2.4, §2.6, §3.6).

<!-- END §0 -->

## 1. Section 1 — Measured M5 Max NAX Silicon Matrix

Hardware: Apple M5 Max (`endor`), 40 GPU cores, unified 128 GiB, 614 GB/s nominal DRAM bandwidth, 140 W adapter
(burst `~1617 MHz` after `>= 45 s` idle, sustained `~1269–1464 MHz`, `AGENTS.md` §6). SDK resolved via
`xcrun --sdk macosx` only. All measurements: `@p6a-nax-bench` #105 (`feat/p6a-nax-bench` @ `dc95dfb`, reviewer
SIGN-OFF #106), `fleetq #16391` on `endor`, macOS SDK 27.2, Metal toolchain `v27.2.47.0` (`metal/32023`).

**SDK language-standard finding (normative).** `int4b_format` / `uint4b_format` (`__HAVE_INT4B_FORMAT_TYPE__`) are
available at `-std=metal4.0` (`__METAL_VERSION__ == 400`). **`int2b_format` / `uint2b_format`
(`__HAVE_INT2B_FORMAT_TYPE__`) are gated behind `__METAL_VERSION__ == 410` (`-std=metal4.1`, `metal/metal_config:1954`).**
Both `-std=metal4.0 -ffast-math -Wall -Wextra -Werror` (2-bit code under `#if defined(__HAVE_INT2B_FORMAT_TYPE__)`) and
`-std=metal4.1 -ffast-math -Wall -Wextra -Werror` compile with 0 warnings, and the `-std=metal4.1` build executes all 10
operand families on M5 Max. Consequence: dynamo stays on `-std=metal4.0` (`AGENTS.md` §1.1, `cmake/Metal4.cmake`
`DYNAMO_METAL_BASE_FLAGS`); every 2-bit NAX path (DynamoQ cold-expert WHT-INT2, `i8 × i2b`) lives in **separate
`*_i2*.metal` files compiled at `-std=metal4.1` through a coordinator-owned CMake opt-in** (`DYNAMO_METAL_STD_41_SOURCES`
list or a `_metal41` filename rule), and all 2-bit kernel bodies are wrapped in `#if defined(__HAVE_INT2B_FORMAT_TYPE__)`
so a 4.0 compile of the same file is a clean no-op. Whether one `.metallib` may link 4.0 and 4.1 AIR is a coordinator
gate check; if not, the opt-in moves the whole `qwen4.metallib` + `shaders/common` to 4.1 behind a full Inkling
`golden-dump` 0-bit re-verification (§5.1).

### 1.1 `mpp::tensor_ops::matmul2d` operand legality matrix (SDK + silicon)

Source: the SDK table [MPP:L13-83] (`Left × Right → Destination`), `__impl/MPPTensorOpsMatMul2dImpl.h:4385-4437`, and the
#105 silicon/oracle runs (aligned `K=2048, N=520` + ragged `K=1056, N=328`, 8 tiles each). "Policy" = dynamo usage rule
(`AGENTS.md` §1.4 + R7).

| ID | Left (A, activations) | Right (B, weights) | Dest | SDK | Silicon (#105) | Policy | Used by |
|---|---|---|---|:-:|---|---|---|
| `N-OP-1` | `bfloat` | `bfloat` | `float` | ✓ | PASS, max abs err 0.0 vs exact-BF16 FP64 | **use** | Qwen4 dense BF16 (M3+), FP8 Path B |
| `N-OP-2` | `bfloat` | `int8_t` | `float` | ✓ | PASS, 0.0 | **use** | DynamoQ WHT-INT8; FITQ packed (trellis → `int8` staged) |
| `N-OP-3` | `bfloat` | `uint8_t` | `float` | ✓ | PASS, 0.0 | **use (R7 amendment)** | FITQ `plain8` direct-from-device, `−128·Σx'` epilogue |
| `N-OP-4` | `bfloat` | `int4b_format` | `float` | ✓ (4.0) | PASS, 0.0 | **use** | DynamoQ WHT-INT4 (native, zero staging) |
| `N-OP-5` | `bfloat` | `uint4b_format` | `float` | ✓ (4.0) | PASS, 0.0 | A/B only | offset-binary INT4 (`−8·Σx'` epilogue) |
| `N-OP-6` | `bfloat` | `int2b_format` | `float` | ✓ **(4.1 only)** | PASS, 0.0 | **use (opt-in 4.1)** | DynamoQ cold-expert WHT-INT2 |
| `N-OP-7` | `bfloat` | `uint2b_format` | `float` | ✓ **(4.1 only)** | PASS, 0.0 | A/B only | offset-binary INT2 (`−2·Σx'`) |
| `N-OP-8` | `bfloat` | `bfloat` | `bfloat` | ✓ | not probed | **forbid** | (rounds the K-partial to BF16 before the FP32 scale epilogue) |
| `N-OP-9` | `int8_t` | `int8_t` | `int32_t` | ✓ | PASS, exact 0 int32 diff | **use (opt-in A8 prefill, §1.6)** | DynamoQ/FITQ `a8` prefill |
| `N-OP-10` | `uint8_t` | `uint8_t` | `int32_t` | ✓ | not probed | unused | — |
| `N-OP-11` | `int8_t` | `int4b_format` | `int32_t` | ✓ (4.0) | PASS, exact 0 int32 diff | **use (opt-in A8 prefill)** | DynamoQ WHT-INT4 W4A8 prefill |
| `N-OP-12` | `uint8_t` | `uint4b_format` | `int32_t` | ✓ | not probed | unused | — |
| `N-OP-13` | `int8_t` | `int2b_format` | `int32_t` | ✓ **(4.1 only)** | PASS, exact 0 int32 diff | opt-in 4.1 + A8 | W2A8 cold experts |
| `N-OP-14` | `uint8_t` | `uint2b_format` | `int32_t` | ✓ (table L63) | not probed | unused | — |
| `N-OP-15` | `half` | `int4b_format` | `float` | ✓ | not probed | guarded | requires `|x| ≤ 65504` guard ([MC §7.3]) |
| `N-OP-16` | `half` | `uint4b_format` | `float` | ✓ | production precedent | guarded | Inkling WHT-Q4 KV PV (`attn_prefill_nax.metal:8027`) |
| `N-OP-17` | `half` | `metal_fp8_e4m3_format` | `float` | ✓ | production precedent (`test_qwen4_nax` 371/371) | guarded | Qwen4 FP8 expert Path A ([MC §7.3]) |
| `N-OP-18` | `half` | `metal_fp4_e2m1_format` | `float` | ✓ | production precedent | guarded | Inkling NVFP4 |
| `N-OP-19` | `metal_fp8_e4m3_format` | `metal_fp8_e4m3_format` | `float` | ✓ | not probed | unused | — |
| `N-OP-20` | `metal_fp4_e2m1_format` | `metal_fp4_e2m1_format` | `float` | ✓ | not probed | unused | — |
| `N-OP-21` | `bfloat` | `half` | `float` | ✓ | not probed | unused | (legal per SDK; no producer) |
| `N-OP-22` | `float` | `float` | `float` | ✓ | not probed | **forbid** | silently TF32 (~1e-3 rel error, [MC §0.5]) |
| `N-OP-23` | `bfloat` | `metal_fp8_e4m3_format` | — | ✗ | absent from SDK table (#105/#106) | **illegal** | — |
| `N-OP-24` | `int8_t` | `uint4b_format` | — | ✗ | absent from SDK table (#105/#106) | **illegal** | signedness must match on integer × integer |

Normative consequences:

1. **Weights are always `B` (right), NT layout.** `int4b/uint4b/int2b/uint2b` appear only as Right in [MPP:L52-71]. The
   primary layout is **NT (`transpose_right = true`)**: `A` row-major `[M, K]` (`dextents(K, M)`, strides `{1, K}`), `B`
   = the weight tensor `W` row-major `[N, K]` (`dextents(K, N)`, strides `{1, K}`) **packed along `K`** — dynamo weight
   tensors are consumed in place with zero repacking. NN (`transpose_right = false`, `B [K, N]` packed along `N`) is also
   legal and oracle-verified (all 10 families, `64x64x4`, 0 bad elements) but unused.
2. **Accumulate in `float` (or `int32`), epilogue in FP32.** Integer-valued weights are exact in `bfloat` and every
   `bfloat × int` product is exact in FP32; only the K-reduction order is unspecified (⇒ `bfloat`-activation NAX paths are
   never rows-exact; prefill/batched only). `int8 × int{8,4b,2b} → int32` accumulation is **exact and order-independent**
   (`|Σ| ≤ 2048·128·128 = 2^25 < 2^31`), so the A8 path's only non-determinism source is the activation quantizer,
   which is per-row and deterministic.
3. **Group scales are never folded into an integer tile**; they multiply the FP32 (or converted `int32`)
   `cooperative_tensor` partial of each K-chunk, `tilek | G` (same rule as the FP8_Block128 epilogue, [MC §7.3]).
4. **Zero `half` hazard on the DynamoQ path.** `bfloat × int{8,4b,2b}` keeps BF16's 8-bit exponent: no `|x| ≤ 65504`
   guard, no prescale, no fallback — unlike `half × fp8/fp4` (N-OP-15..18).
5. **Descriptor constraints (#105):** sub-byte `tensor<device TB, dextents<int,2>, tensor_inline>` uses
   `data_handle_type = device uchar*` with **extents and strides in elements**; extent 0 (`K` in NT) must be a multiple of
   **32** for sub-byte types (**16** for 8/16-bit); at simdgroup scope `BM`, `BN` are multiples of 8 or 16 with at least one
   a multiple of 16. Verified tiles (`BM×BN×NSG`): `16x32x1`, `16x64x2`, `16x128x4`, `32x64x2`, `64x64x4`, `128x64x8`,
   `64x128x4`, `128x128x8`. The header recommends 128 B row-stride alignment for packed layouts (ragged `K=1056, N=328`
   also passed); **dynamo policy requires row stride `% 128 B == 0`**, which every Qwen4 shape satisfies (all `K` are
   multiples of 512 ⇒ INT2 stride `K/4` and INT4 stride `K/2` are multiples of 128 B).

### 1.2 Bit-packing layout (silicon-verified, #105 one-hot probe over 8,192 packed elements per sub-byte type)

For contiguous element index `k` along the packed dimension (`b` bits/element):

```
byte = row_base[(k * b) / 8];   slot = k % (8 / b);   raw = (byte >> (slot * b)) & ((1 << b) - 1)      // LSB-first
v    = signed ? (raw >= (1 << (b - 1)) ? raw - (1 << b) : raw) : raw                                // two's complement
```

| Type | Range | Order | Verified examples |
|---|---|---|---|
| `int8_t` / `uint8_t` | −128..127 / 0..255 | plain bytes, row-major `W[n,k]` at `n·K + k` | FITQ `plain8`/`int8row` `u8` is **offset-binary** (`v = u8 − 128 == (int8)(u8 ^ 0x80)`, [FQ-R:L1899]) |
| `int4b_format` | −8..7 | `k % 2 == 0` → low nibble `[3:0]`, odd → `[7:4]` | byte `0x0D` → `k0 = −3, k1 = 0`; byte `0x70` → `k2 = 0, k3 = 7` |
| `uint4b_format` | 0..15 | same | byte `0x3E` → `k0 = 14, k1 = 3` |
| `int2b_format` | −2..1 | `k % 4 = 0..3` → bits `[1:0], [3:2], [5:4], [7:6]` | byte `0xDF` (`11_01_11_11`) → `k0 = −1, k1 = −1, k2 = 1, k3 = −1`; byte `0x80` → `k4..k7 = 0, 0, 0, −2` |
| `uint2b_format` | 0..3 | same | unsigned crumbs |

Signedness is standard **two's complement** — not offset-binary, not sign-magnitude. This matches the SIMT crumb
precedent (`dflash_ops.metal:6935`: `q0 | q1<<2 | q2<<4 | q3<<6`), so DynamoQ uses **one byte layout for both NAX and
SIMT kernels** (`DynamoQMeta::pack_order` must be 0, §3.1.2). **FITQ bitstreams are MSB-first** (bit `x` = bit
`31 − (x & 31)` of word `x >> 5`, [FQ-R:L532-536]); that asymmetry is the primary target of property test P3 (§5.3).

#### 1.2.1 Oracle pass table (#105)

| Check | Configs | Result |
|---|---|---|
| `int8 × {int8, int4b, int2b} → int32` vs INT64 oracle | aligned `K=2048, N=520` + ragged `K=1056, N=328` × 8 tiles | **exact, 0 int32 diff** — PASS |
| `bfloat × {bfloat, i8, u8, i4b, u4b, i2b, u2b} → float` vs exact-BF16 FP64 oracle | aligned + ragged × 8 tiles | **max abs err 0.0** — PASS |
| NN layout (`transpose_right = false`) | `64x64x4`, all 10 families | 0 bad elements — PASS |
| Negative control (adjacent-`k` nibble/crumb swap `k^1`, CPU self-check) | all sub-byte families | ≥ 99.8% elements fail immediately — PASS (oracle is sensitive) |
| Live benchmark spot checks | 1,400 configs | 0 failed — PASS |
| WHT-128 / WHT-256, `bf16` out | `M = 1, 8, 16, 2048`, `D = 2048` | within 0.5 ULP BF16 — PASS |
| WHT-128 / WHT-256, `int8 + scale` out | same | max `int8` diff ≤ 1 (tie rounding only), max scale err `1.3e-7` — PASS |

### 1.3 Sylvester WHT overhead analysis

#### 1.3.1 Operation counts (exact)

A length-`K` block-diagonal `H_b^{⊕}` costs `K·log₂ b` FP32 add/sub (`log₂ b` butterfly stages × `K` outputs) plus `K`
multiplies when normalized (`Ĥ_b`, FITQ) or **0** multiplies when the `1/b` factor is folded into weights (DynamoQ,
§3.2). A GEMV/GEMM row of `[K → N]` costs `2·K·N` FLOP. Input-side ratio `ρ_in = log₂ b / (2N)`; output-side
(`rot_out = b_o` on `N`) ratio `ρ_out = log₂ b_o / (2K)` — both **independent of `M`**.

| Shape `[K→N]` | GEMV FLOP/row | WHT-128 adds (`ρ_in`) | WHT-256 adds (`ρ_in`) | WHT-2048 adds (`ρ_in`) | `rot_out=128` adds (`ρ_out`) |
|---|---:|---:|---:|---:|---:|
| `[2048→2048]` | 8,388,608 | 14,336 (0.171%) | 16,384 (0.195%) | 22,528 (0.269%) | 14,336 (0.171%) |
| `[2048→8192]` | 33,554,432 | 14,336 (0.043%) | 16,384 (0.049%) | 22,528 (0.067%) | 57,344 (0.171%) |
| `[2048→512]` | 2,097,152 | 14,336 (0.684%) | 16,384 (0.781%) | 22,528 (1.074%) | 3,584 (0.171%) |
| `[512→2048]` | 2,097,152 | 3,584 (0.171%) | 4,096 (0.195%) | n/a (`b ≤ K`) | 14,336 (0.684%) |
| `[2048→248320]` | 1,017,118,720 | 14,336 (0.0014%) | 16,384 (0.0016%) | 22,528 (0.0022%) | n/a (FITQ `lm_head` `rot_out = 1`) |

FLOP ratios understate the real cost: the WHT is a memory/latency-bound standalone pass while the GEMM is NAX-bound.
Measured (§1.3.3): register WHT-128 at `M = 2048` costs `40.09 µs` = **14.4%** of the `bf_bf [2048→2048]` GEMM
(`277.8 µs`), WHT-256 `25.43 µs` = 9.2%. Hence the three mandatory rules:

1. **Rotate once, consume many.** The rotated activation `x' = H(σ ⊙ x)` is computed once per (activation buffer,
   `rot_in`, sign vector) and shared by every consumer: GDN `in_proj_qkv` + `in_proj_z` share `x_in`; all 8 routed
   experts' `gate/up` (and the shared expert, if quantized) share the MLP `x_in` (requires one sign vector per layer for
   `gate_up`, as FITQ does: `sign_in = L{l}.in.mlp.experts.gate_up`, [MG-PLAN §1.1]). Dedup key = (buffer, `rot_in`, sign
   tensor identity) resolved **at load time** into the per-layer POD plan (no runtime lookup, `AGENTS.md` §2.1). Amortized
   over the consumers of one `x_in` (e.g. `qkv [2048→8192]` + `z [2048→4096]`), the WHT share drops below 5%.
2. **Register / simd-shuffle WHT is mandatory for `b ≤ 256`; threadgroup-memory butterflies are forbidden.** Measured at
   `M = 2048`: register `25.4–44.7 µs` vs tgmem `150.4–173.9 µs` — a **4–6× loser** (bank conflicts + barriers) —
   recorded as a reverted loser for `STATE.md`. WHT-128 = one simdgroup, 4 values/lane (2 register stages +
   5 `simd_shuffle_xor`); WHT-256 = 8 values/lane (3 + 5). Zero threadgroup memory, zero barriers.
3. **WHT-2048 (FITQ `rot_in = 2048`) via the Sylvester Kronecker factorization** `H_2048 = H_16 ⊗ H_128`
   (equivalently `H_8 ⊗ H_256`): index `i = 128·i_hi + i_lo`; one simdgroup owns a whole 2048-row with lane `ℓ` holding
   `x[128·i_hi + 4ℓ + j]` for all `i_hi = 0..15`, `j = 0..3` (64 FP32 registers). Stage A = `H_128` on each of the 16
   blocks (strides 1, 2 in registers; strides 4..64 via 5 coalesced `simd_shuffle_xor`), stage B = `H_16` across blocks
   (strides 128..1024) **entirely in registers** (4 stages, no shuffles, no threadgroup memory). Stage order is strides
   1, 2, …, 1024 ascending — **identical to the CPU reference sum tree**, so STRICT WHT-2048 stays 0-ULP vs
   `fitq_hadamard_f32`. The 2048 variant was not timed in #105; it is a `p6b-kernels` microbench gate (must be
   `≤ 1.6 ×` the WHT-128 register time at equal `M`, the add-count ratio 11/7).

#### 1.3.2 Exact butterfly order (STRICT kernels must match the CPU reference bit-for-bit)

Stage `s = 0..log₂b − 1` uses stride `2^s` ascending; each butterfly writes `(lo + hi, lo − hi)` where `lo` is the
lower index ([FQ-R:L820-836]). The simdgroup mapping (lane `ℓ`, 4 values `a0..a3` at indices `4ℓ..4ℓ+3` for `b = 128`)
performs strides 1, 2 in registers and strides 4·2^j via `simd_shuffle_xor(·, 2^j)`, `j = 0..4`, computing
`hi ? (partner − self) : (self + partner)` ([FQ-D:L357-396]) — the same sum tree as the CPU loop. Normalization
(FITQ only) multiplies once at the end by `inv = 1.0f / sqrt((float)b)` with IEEE `sqrt` and IEEE divide (STRICT TU), so
**GPU WHT == `fitq_hadamard_f32` with 0 ULP** (G0, §5.3 P3). FAST TUs may use `rsqrt` and are tolerance-checked only.
For `b = 2048` the Kronecker mapping of §1.3.1 rule 3 keeps the same ascending stride order (1, 2 in registers; 4..64 by
`simd_shuffle_xor(·, 1..16)`; 128..1024 in registers across the 16 per-lane blocks), so the identical bit-exact contract
applies; normalization stays a single final multiply by `1/sqrt(2048)` (not `1/sqrt(16) · 1/sqrt(128)`, which rounds
differently).

#### 1.3.3 Measured WHT cost (#105; `D = 2048`, ±1 sign flip + butterfly + epilogue)

Cell = `µs / GB/s / % of bf_bf [2048→2048] / % of i8_i8 [2048→2048]` (same `M`).

| Variant | Out | M=1 | M=8 | M=16 | M=2048 |
|---|---|---|---|---|---|
| WHT-128 **reg** (simd-shuffle) | `bf16` | 1.22 / 6.7 / 6.0% / 10.6% | 1.39 / 47.3 / 6.6% / 11.7% | 1.46 / 90.0 / 6.9% / 12.9% | **40.09** / 418.5 / 14.4% / 27.8% |
| WHT-128 **reg** (simd-shuffle) | `int8+scale` | 1.35 / 4.6 / 6.6% / 11.6% | 1.52 / 32.6 / 7.3% / 12.8% | 1.59 / 62.4 / 7.6% / 14.1% | **44.66** / 284.7 / 16.1% / 31.0% |
| WHT-256 **reg** (simd-shuffle) | `bf16` | 1.30 / 6.3 / 6.3% / 11.2% | 1.48 / 44.1 / 7.1% / 12.5% | 1.52 / 86.2 / 7.2% / 13.5% | **25.43** / 659.6 / 9.2% / 17.6% |
| WHT-256 **reg** (simd-shuffle) | `int8+scale` | 1.49 / 4.1 / 7.3% / 12.9% | 1.64 / 30.1 / 7.9% / 13.9% | 1.70 / 58.3 / 8.1% / 15.1% | **30.61** / 413.1 / 11.0% / 21.2% |
| WHT-128 tgmem (**forbidden**) | `bf16` | 5.57 / 1.5 / 27.2% / 48.1% | 6.97 / 9.4 / 33.5% / 58.8% | 2.11 / 62.1 / 10.1% / 18.8% | 150.37 / 111.6 / 54.1% / 104.2% |
| WHT-128 tgmem (**forbidden**) | `int8+scale` | 1.54 / 4.0 / 7.5% / 13.3% | 1.83 / 27.2 / 8.8% / 15.4% | 2.33 / 42.7 / 11.1% / 20.7% | 164.26 / 77.4 / 59.1% / 113.8% |
| WHT-256 tgmem (**forbidden**) | `bf16` | 1.44 / 5.7 / 7.1% / 12.5% | 1.74 / 37.6 / 8.4% / 14.7% | 2.21 / 59.2 / 10.6% / 19.7% | 157.39 / 106.6 / 56.7% / 109.1% |
| WHT-256 tgmem (**forbidden**) | `int8+scale` | 1.66 / 3.7 / 8.1% / 14.3% | 1.95 / 25.3 / 9.4% / 16.4% | 2.45 / 40.3 / 11.7% / 21.8% | 173.93 / 72.7 / 62.6% / 120.5% |

Readings: (a) the `int8+scale` epilogue (per-128/256-block activation quantization) adds only `4.6–5.2 µs` at
`M = 2048` (`44.66 − 40.09`, `30.61 − 25.43`; `30.6–44.7 µs` total) — cheap enough to feed the `104.5–120.5 TOPS`
integer NAX path (§1.6); (b) WHT-256 is *faster* than WHT-128 at `M = 2048` (659.6 vs 418.5 GB/s) — this is the FITQ
`rot_in = 256` path; DynamoQ keeps `b = 128` (§3.2; the loader validates `group_size ∈ {64, 128}`, §3.1.3) and a
WHT-256 DynamoQ variant would need a format revision; (c) at `M ≤ 16` every WHT is
≈ `1.2–1.7 µs`, i.e. a fixed launch-latency cost — fuse it into the consumer's A-staging on the prefill path and into the
STRICT rotate kernel shared by all consumers on the decode path.

Acceptance rule for Phase C design freeze: fused register WHT-128 must add `≤ 15%` to the `[2048→2048]` NAX GEMM at
`M = 2048` (measured standalone: 14.4%; fused must not be worse) and `≤ 1.5 µs` to the `M = 1` STRICT decode step
(measured standalone: 1.22 µs); otherwise DynamoQ falls back to the standalone shared pre-pass.

### 1.4 GEMM/GEMV benchmark matrix

#### 1.4.1 Analytic weight-byte roofline (computed, not measured; 614 GB/s)

| Shape | params | BF16 B (µs) | `plain8` B (µs) | INT8-g128 B (µs) | INT4-g128 B (µs) | INT2-g64 B (µs) |
|---|---:|---:|---:|---:|---:|---:|
| `[2048→2048]` | 4,194,304 | 8,388,608 (13.66) | 4,198,400 (6.84) | 4,259,840 (6.94) | 2,162,688 (3.52) | 1,179,648 (1.92) |
| `[2048→8192]` | 16,777,216 | 33,554,432 (54.65) | 16,793,600 (27.35) | 17,039,360 (27.75) | 8,650,752 (14.09) | 4,718,592 (7.69) |
| `[2048→512]` | 1,048,576 | 2,097,152 (3.42) | 1,049,600 (1.71) | 1,064,960 (1.73) | 540,672 (0.88) | 294,912 (0.48) |
| `[512→2048]` | 1,048,576 | 2,097,152 (3.42) | 1,052,672 (1.71) | 1,064,960 (1.73) | 540,672 (0.88) | 294,912 (0.48) |
| `[2048→248320]` | 508,559,360 | 1,017,118,720 (1656.5) | 509,056,000 (829.1) | 516,505,600 (841.2) | 262,225,920 (427.1) | 143,032,320 (232.9) |

(`plain8` = `N·K` B + 2 B/row fp16 `s_row`; INT`b`-g`G` = `N·K·b/8 + N·(K/G)·2` B with fp16 group scales.) NAX
M-occupancy: tiles are 16 rows, so `M = 1` uses 1/16 and `M = 8` uses 1/2 of a micro-tile (motivates Phase D, §4.1).

#### 1.4.2 Measured NAX `matmul2d` kernels (#105; NT layout, auto-tuned over 8 tiles, every `M`)

Families: `bf_X` = `bfloat` activations × `X` weights → `float`; `i8_X` = `int8_t` activations × `X` weights → `int32_t`.
Path map: **P1** BF16 = `bf_bf` (current M5 operand) · **P2** FITQ `plain8` direct = `bf_u8` · **P3** FITQ packed
(trellis → `int8` staged) and **P4** DynamoQ WHT-INT8 = `bf_i8` · **P5** DynamoQ WHT-INT4 = `bf_i4` · **P6** DynamoQ
WHT-INT2 = `bf_i2` (metal4.1) · **A8** opt-in integer prefill = `i8_i8` / `i8_i4` / `i8_i2` (§1.6). Weights are the
Right operand `[N,K]`; `M` is the activation row count. These are pure NAX timings (no SIMT STRICT rows; the M5 SIMT
decode kernels are the incumbents they are compared against in §1.5).

Cell = `µs · TFLOPS(bf_*) or TOPS(i8_*) · total GB/s / weight GB/s · winning tile`. Stable address:
`N-GEMM-<shape>-<family>-<M>`, e.g. `N-GEMM-C-bf_i4-2048` = 78.7 µs.

**Shape A `[2048→2048]`** (GDN/attention square projections)

| Family | Path | M=1 | M=8 | M=16 | M=64 | M=512 | M=2048 |
|---|---|---|---|---|---|---|---|
| `bf_bf` | P1 | 20.5 · 0.41 · 410.2/409.6 · 16x32x1 | 20.8 · 3.22 · 407.2/402.5 · 16x32x1 | 21.0 · 6.39 · 409.0/399.7 · 16x64x2 | 22.5 · 23.82 · 407.1/372.2 · 16x32x1 | 74.6 · 57.57 · 196.8/112.4 · 32x64x2 | 277.8 · 61.84 · 120.8/30.2 · 64x64x4 |
| `bf_i8` | P3/P4 | 19.3 · 0.44 · 218.5/217.8 · 16x32x1 | 19.5 · 3.43 · 219.6/214.6 · 16x32x1 | 19.2 · 7.00 · 228.9/218.7 · 16x32x1 | 20.9 · 25.67 · 238.2/200.6 · 16x64x2 | 77.2 · 55.63 · 135.8/54.3 · 32x64x2 | 275.4 · 62.37 · 106.6/15.2 · 128x64x8 |
| `bf_u8` | P2 | 18.8 · 0.45 · 224.1/223.4 · 16x32x1 | 19.0 · 3.53 · 225.7/220.5 · 16x32x1 | 18.7 · 7.18 · 235.0/224.5 · 16x32x1 | 20.5 · 26.23 · 243.4/204.9 · 16x64x2 | 75.3 · 57.05 · 139.3/55.7 · 32x64x2 | 273.9 · 62.72 · 107.2/15.3 · 128x64x8 |
| `bf_i4` | P5 | 19.3 · 0.44 · 109.5/108.8 · 16x32x1 | 19.8 · 3.40 · 111.2/106.2 · 16x32x1 | 19.2 · 7.00 · 119.6/109.3 · 16x64x2 | 20.7 · 25.89 · 139.0/101.1 · 16x64x2 | 75.8 · 56.64 · 110.6/27.7 · 32x64x2 | 275.8 · 62.29 · 98.8/7.6 · 32x64x2 |
| `bf_u4` | A/B | 18.4 · 0.46 · 114.5/113.8 · 16x32x1 | 18.9 · 3.55 · 116.1/110.9 · 16x32x1 | 18.4 · 7.29 · 124.5/113.9 · 16x32x1 | 20.4 · 26.35 · 141.5/102.9 · 16x64x2 | 74.0 · 58.04 · 113.4/28.3 · 32x64x2 | 273.9 · 62.73 · 99.6/7.7 · 64x64x4 |
| `bf_i2` | P6 | 19.1 · 0.44 · 55.7/55.0 · 16x64x2 | 19.6 · 3.43 · 58.6/53.6 · 16x64x2 | 18.9 · 7.08 · 65.7/55.3 · 16x32x1 | 20.7 · 25.95 · 88.7/50.7 · 16x64x2 | 77.1 · 55.73 · 95.2/13.6 · 32x64x2 | 277.8 · 61.85 · 94.4/3.8 · 64x64x4 |
| `bf_u2` | A/B | 18.6 · 0.45 · 57.1/56.4 · 16x64x2 | 19.1 · 3.52 · 60.1/55.0 · 16x64x2 | 18.5 · 7.26 · 67.4/56.7 · 16x32x1 | 20.1 · 26.66 · 91.1/52.1 · 16x64x2 | 75.4 · 56.96 · 97.3/13.9 · 32x64x2 | 273.1 · 62.91 · 96.0/3.8 · 64x64x4 |
| `i8_i8` | A8 | 11.6 · 0.72 · 363.1/362.2 · 16x32x1 | 11.9 · 5.66 · 360.8/353.9 · 16x32x1 | 11.3 · 11.93 · 387.3/372.8 · 16x32x1 | 12.0 · 44.80 · 404.7/350.0 · 16x32x1 | 41.5 · 103.56 · 227.5/101.1 · 32x64x2 | **144.3 · 119.06** · 174.4/29.1 · 64x128x4 |
| `i8_i4` | A8 | 15.3 · 0.55 · 138.1/137.5 · 16x32x1 | 15.5 · 4.32 · 140.3/135.1 · 16x32x1 | 14.9 · 8.98 · 151.2/140.3 · 16x32x1 | 16.0 · 33.56 · 172.1/131.1 · 16x32x1 | 45.5 · 94.34 · 161.2/46.1 · 32x64x2 | 157.5 · 109.09 · 146.5/13.3 · 128x64x8 |
| `i8_i2` | A8 | 15.2 · 0.55 · 69.6/68.9 · 16x32x1 | 15.5 · 4.33 · 73.0/67.7 · 16x32x1 | 14.9 · 9.00 · 81.3/70.3 · 16x64x2 | 15.9 · 33.83 · 107.4/66.1 · 16x64x2 | 45.1 · 95.30 · 139.6/23.3 · 32x64x2 | 155.6 · 110.39 · 141.5/6.7 · 32x64x2 |

**Shape B `[2048→8192]`** (GDN `in_proj_qkv`, shared-expert / dense up-projections)

| Family | Path | M=1 | M=8 | M=16 | M=64 | M=512 | M=2048 |
|---|---|---|---|---|---|---|---|
| `bf_bf` | P1 | 42.3 · 0.79 · 795.0/794.1 · 16x32x1 | 40.7 · 6.60 · 832.5/825.2 · 16x128x4 | 40.0 · 13.41 · 852.7/838.0 · 16x128x4 | 46.7 · 45.97 · 768.8/718.3 · 32x64x2 | 280.3 · 61.29 · 187.0/119.7 · 64x64x4 | 1107.2 · 62.06 · 98.5/30.3 · 64x64x4 |
| `bf_i8` | P3/P4 | 25.9 · 1.30 · 650.0/648.6 · 16x32x1 | 28.5 · 9.42 · 598.8/588.5 · 16x128x4 | 28.0 · 19.16 · 619.8/598.8 · 16x128x4 | 39.9 · 53.89 · 480.2/421.0 · 32x64x2 | 275.5 · 62.37 · 129.4/60.9 · 128x64x8 | 1127.7 · 60.94 · 81.8/14.9 · 64x64x4 |
| `bf_u8` | P2 | 25.6 · 1.31 · 656.0/654.6 · 16x64x2 | 28.1 · 9.57 · 608.3/597.8 · 16x128x4 | 27.6 · 19.43 · 628.6/607.2 · 16x128x4 | 40.0 · 53.65 · 478.1/419.2 · 32x64x2 | 271.7 · 63.23 · 131.2/61.7 · 128x64x8 | 1121.5 · 61.28 · 82.3/15.0 · 32x64x2 |
| `bf_i4` | P5 | 22.4 · 1.50 · 376.4/374.7 · 16x32x1 | 24.7 · 10.87 · 351.7/339.7 · 16x128x4 | 24.6 · 21.84 · 365.3/341.3 · 16x128x4 | 40.3 · 53.30 · 266.8/208.2 · 32x64x2 | 273.1 · 62.91 · 99.8/30.7 · 128x64x8 | 1155.1 · 59.49 · 72.6/7.3 · 64x64x4 |
| `bf_u4` | A/B | 21.4 · 1.57 · 393.3/391.6 · 16x64x2 | 23.9 · 11.24 · 363.5/351.2 · 16x128x4 | 23.9 · 22.51 · 376.4/351.7 · 16x128x4 | 39.7 · 54.09 · 270.7/211.3 · 32x64x2 | 272.3 · 63.09 · 100.1/30.8 · 128x64x8 | 1321.0 · 52.02 · 63.5/6.4 · 64x64x4 |
| `bf_i2` | P6 | 19.8 · 1.69 · 213.7/211.8 · 16x32x1 | 20.5 · 13.08 · 218.8/204.4 · 16x32x1 | 20.7 · 25.89 · 230.7/202.3 · 16x32x1 | 40.3 · 53.29 · 162.6/104.1 · 32x64x2 | 274.7 · 62.54 · 84.0/15.3 · 128x64x8 | 1158.8 · 59.30 · 68.8/3.6 · 128x64x8 |
| `bf_u2` | A/B | 19.3 · 1.74 · 218.9/217.0 · 16x32x1 | 20.0 · 13.39 · 223.9/209.2 · 16x32x1 | 20.1 · 26.70 · 237.9/208.6 · 16x32x1 | 39.7 · 54.07 · 165.0/105.6 · 32x64x2 | 272.9 · 62.96 · 84.5/15.4 · 128x64x8 | 1092.1 · 62.93 · 73.0/3.8 · 64x64x4 |
| `i8_i8` | A8 | 20.7 · 1.62 · 813.3/811.6 · 16x32x1 | 20.9 · 12.82 · 814.6/801.3 · 16x32x1 | 20.1 · 26.74 · 863.4/835.6 · 16x128x4 | 23.9 · 89.73 · 794.2/701.0 · 32x64x2 | 144.7 · 118.76 · 239.2/116.0 · 64x128x4 | 627.4 · 109.52 · 140.4/26.7 · 64x128x4 |
| `i8_i4` | A8 | 17.4 · 1.93 · 483.4/481.4 · 16x32x1 | 18.4 · 14.63 · 472.2/457.1 · 16x32x1 | 17.8 · 30.09 · 501.4/470.2 · 16x32x1 | 25.0 · 85.81 · 424.2/335.2 · 32x64x2 | 157.4 · 109.14 · 166.5/53.3 · 32x64x2 | 678.6 · 101.27 · 117.4/12.4 · 64x64x4 |
| `i8_i2` | A8 | 15.9 · 2.11 · 265.6/263.4 · 16x32x1 | 16.3 · 16.51 · 275.1/258.0 · 16x32x1 | 15.8 · 34.04 · 301.3/265.9 · 16x64x2 | 23.9 · 89.68 · 268.2/175.2 · 32x64x2 | 160.1 · 107.28 · 137.5/26.2 · 32x64x2 | **589.1 · 116.66** · 128.2/7.1 · 64x128x4 |

**Shape C `[2048→512]`** (routed-expert `gate` / `up`, per expert)

| Family | Path | M=1 | M=8 | M=16 | M=64 | M=512 | M=2048 |
|---|---|---|---|---|---|---|---|
| `bf_bf` | P1 | 16.3 · 0.13 · 129.2/128.8 · 16x32x1 | 16.5 · 1.02 · 130.2/127.3 · 16x32x1 | 16.1 · 2.08 · 136.0/129.9 · 16x32x1 | 17.3 · 7.78 · 144.3/121.5 · 16x32x1 | 27.0 · 39.71 · 193.9/77.6 · 32x64x2 | 74.9 · 57.33 · 196.0/28.0 · 32x64x2 |
| `bf_i8` | P3/P4 | 19.1 · 0.11 · 55.2/54.9 · 16x32x1 | 19.5 · 0.86 · 56.3/53.8 · 16x32x1 | 18.8 · 1.79 · 61.1/55.8 · 16x32x1 | 19.0 · 7.05 · 75.8/55.1 · 16x32x1 | 28.8 · 37.32 · 145.8/36.4 · 32x64x2 | 79.1 · 54.28 · 172.3/13.3 · 32x64x2 |
| `bf_u8` | P2 | 18.3 · 0.11 · 57.6/57.3 · 16x32x1 | 18.8 · 0.89 · 58.3/55.7 · 16x32x1 | 18.3 · 1.83 · 62.7/57.3 · 16x32x1 | 18.5 · 7.25 · 77.9/56.6 · 16x32x1 | 26.8 · 40.07 · 156.5/39.1 · 32x64x2 | 77.6 · 55.34 · 175.6/13.5 · 32x64x2 |
| `bf_i4` | P5 | 19.1 · 0.11 · 27.8/27.4 · 16x64x2 | 19.6 · 0.86 · 29.3/26.8 · 16x32x1 | 19.0 · 1.77 · 32.8/27.6 · 16x32x1 | 19.0 · 7.06 · 48.3/27.6 · 16x64x2 | 27.9 · 38.48 · 131.5/18.8 · 128x64x8 | 78.7 · 54.55 · 166.5/6.7 · 32x64x2 |
| `bf_u4` | A/B | 18.3 · 0.11 · 29.0/28.7 · 16x32x1 | 18.8 · 0.89 · 30.5/27.9 · 16x32x1 | 18.4 · 1.82 · 33.9/28.5 · 16x32x1 | 18.5 · 7.26 · 49.6/28.4 · 16x32x1 | 26.6 · 40.40 · 138.1/19.7 · 128x64x8 | 77.1 · 55.74 · 170.1/6.8 · 32x64x2 |
| `bf_i2` | P6 | 18.7 · 0.11 · 14.4/14.1 · 16x64x2 | 19.4 · 0.86 · 16.0/13.5 · 16x64x2 | 19.2 · 1.75 · 18.8/13.7 · 16x64x2 | 19.0 · 7.08 · 34.6/13.8 · 16x64x2 | 29.1 · 36.90 · 117.1/9.0 · 128x64x8 | 80.4 · 53.45 · 159.8/3.3 · 64x64x4 |
| `bf_u2` | A/B | 18.3 · 0.11 · 14.7/14.4 · 16x64x2 | 19.0 · 0.88 · 16.4/13.8 · 16x32x1 | 18.5 · 1.82 · 19.5/14.2 · 16x32x1 | 18.4 · 7.30 · 35.6/14.2 · 16x32x1 | 26.5 · 40.47 · 128.5/9.9 · 128x64x8 | 78.7 · 54.57 · 163.2/3.3 · 64x64x4 |
| `i8_i8` | A8 | 11.4 · 0.18 · 92.2/91.8 · 16x32x1 | 11.4 · 1.47 · 94.8/91.9 · 16x32x1 | 10.7 · 3.14 · 104.1/98.0 · 16x32x1 | 11.3 · 11.91 · 116.3/93.1 · 16x32x1 | 16.0 · 66.94 · 196.1/65.4 · 32x64x2 | 41.1 · 104.50 · 229.6/25.5 · 32x64x2 |
| `i8_i4` | A8 | 15.0 · 0.14 · 35.1/34.9 · 16x32x1 | 15.3 · 1.09 · 36.3/34.2 · 16x32x1 | 14.6 · 2.30 · 40.4/35.9 · 16x32x1 | 14.9 · 9.00 · 52.7/35.2 · 16x32x1 | 20.0 · 53.60 · 130.9/26.2 · 32x64x2 | 46.1 · 93.09 · 193.2/11.4 · 32x64x2 |
| `i8_i2` | A8 | 15.3 · 0.14 · 17.4/17.1 · 16x32x1 | 15.5 · 1.08 · 19.0/16.9 · 16x32x1 | 14.8 · 2.27 · 22.1/17.7 · 16x64x2 | 14.9 · 9.01 · 35.2/17.6 · 16x64x2 | 20.0 · 53.70 · 118.0/13.1 · 64x64x4 | 46.1 · 93.10 · 187.5/5.7 · 64x128x4 |

**Shape D `[512→2048]`** (routed-expert `down`, per expert)

| Family | Path | M=1 | M=8 | M=16 | M=64 | M=512 | M=2048 |
|---|---|---|---|---|---|---|---|
| `bf_bf` | P1 | 5.9 · 0.36 · 356.9/355.4 · 16x32x1 | 6.0 · 2.81 · 363.0/350.7 · 16x32x1 | 5.2 · 6.43 · 429.8/401.6 · 16x32x1 | 5.8 · 23.32 · 466.8/364.4 · 16x32x1 | 20.2 · 53.21 · 337.8/103.9 · 32x64x2 | 70.9 · 60.54 · 295.6/29.6 · 64x64x4 |
| `bf_i8` | P3/P4 | 6.4 · 0.33 · 165.5/164.0 · 16x32x1 | 6.6 · 2.56 · 170.9/159.7 · 16x32x1 | 5.8 · 5.82 · 207.3/181.7 · 16x32x1 | 6.3 · 21.25 · 259.4/166.0 · 16x64x2 | 20.8 · 51.53 · 276.7/50.3 · 32x64x2 | 71.5 · 60.05 · 278.5/14.7 · 32x64x2 |
| `bf_u8` | P2 | 6.3 · 0.33 · 168.9/167.5 · 16x32x1 | 6.5 · 2.60 · 174.0/162.5 · 16x32x1 | 5.6 · 5.96 · 212.3/186.2 · 16x64x2 | 6.2 · 21.68 · 264.7/169.4 · 16x64x2 | 20.5 · 52.34 · 281.1/51.1 · 32x64x2 | 71.4 · 60.18 · 279.2/14.7 · 32x64x2 |
| `bf_i4` | P5 | 6.4 · 0.33 · 83.4/82.0 · 16x32x1 | 6.6 · 2.54 · 90.7/79.5 · 16x32x1 | 5.8 · 5.83 · 116.7/91.1 · 16x32x1 | 6.4 · 20.87 · 173.3/81.5 · 16x32x1 | 20.7 · 51.89 · 253.4/25.3 · 32x64x2 | 71.6 · 60.01 · 271.0/7.3 · 32x64x2 |
| `bf_u4` | A/B | 6.2 · 0.34 · 86.0/84.5 · 16x32x1 | 6.4 · 2.62 · 93.3/81.8 · 16x32x1 | 5.6 · 6.00 · 120.1/93.7 · 16x32x1 | 6.3 · 21.26 · 176.5/83.1 · 16x32x1 | 20.3 · 52.87 · 258.2/25.8 · 32x64x2 | 71.1 · 60.44 · 273.0/7.4 · 32x64x2 |
| `bf_i2` | P6 | 6.4 · 0.33 · 42.6/41.1 · 16x128x4 | 6.6 · 2.53 · 50.6/39.5 · 16x64x2 | 5.8 · 5.83 · 71.2/45.6 · 16x32x1 | 6.3 · 21.18 · 134.4/41.4 · 16x32x1 | 20.7 · 51.80 · 240.3/12.6 · 32x64x2 | 71.4 · 60.12 · 267.9/3.7 · 32x64x2 |
| `bf_u2` | A/B | 6.2 · 0.34 · 43.6/42.2 · 16x32x1 | 6.4 · 2.61 · 52.3/40.9 · 16x32x1 | 5.6 · 6.03 · 73.7/47.1 · 16x32x1 | 6.2 · 21.54 · 136.7/42.1 · 16x32x1 | 20.3 · 52.81 · 244.9/12.9 · 32x64x2 | 71.0 · 60.48 · 269.5/3.7 · 32x64x2 |
| `i8_i8` | A8 | 4.4 · 0.48 · 240.1/238.1 · 16x32x1 | 4.5 · 3.70 · 246.4/231.1 · 16x32x1 | 3.7 · 8.97 · 317.5/280.3 · 16x32x1 | 4.2 · 32.18 · 384.9/251.4 · 16x32x1 | 11.9 · 90.59 · 464.4/88.5 · 32x64x2 | 38.5 · 111.45 · 489.8/27.2 · 64x64x4 |
| `i8_i4` | A8 | 5.4 · 0.39 · 97.9/96.3 · 16x32x1 | 5.5 · 3.02 · 107.0/94.5 · 16x32x1 | 4.8 · 6.95 · 137.4/108.5 · 16x64x2 | 5.3 · 25.49 · 205.4/99.6 · 16x32x1 | 13.2 · 81.57 · 378.4/39.8 · 32x64x2 | 42.6 · 100.74 · 430.4/12.3 · 32x64x2 |
| `i8_i2` | A8 | 5.4 · 0.39 · 49.7/48.1 · 16x32x1 | 5.5 · 3.02 · 59.8/47.3 · 16x32x1 | 4.8 · 7.00 · 83.8/54.7 · 16x64x2 | 5.2 · 25.89 · 158.0/50.6 · 16x32x1 | 13.1 · 81.80 · 359.5/20.0 · 32x64x2 | 42.5 · 101.07 · 425.6/6.2 · 32x64x2 |

**Shape E `[2048→248320]`** (`lm_head`; 1.017 GB BF16 — the only shape that cannot stay SLC-resident between iterations)

| Family | Path | M=1 | M=8 | M=16 | M=64 | M=512 | M=2048 |
|---|---|---|---|---|---|---|---|
| `bf_bf` | P1 | 2369.0 · 0.43 · 429.8/429.3 · 16x32x1 | 2486.4 · 3.27 · 412.3/409.1 · 16x64x2 | 2500.2 · 6.51 · 413.2/406.8 · 16x128x4 | 2655.9 · 24.51 · 407.0/383.0 · 64x64x4 | 8066.7 · 64.56 · 189.4/126.1 · 64x128x4 | 39938.2 · 52.16 · 76.6/25.5 · 32x64x2 |
| `bf_i8` | P3/P4 | 1155.6 · 0.88 · 440.9/440.1 · 16x32x1 | 1214.5 · 6.70 · 425.3/418.7 · 16x64x2 | 1239.5 · 13.13 · 423.2/410.3 · 16x64x2 | 1434.4 · 45.38 · 399.1/354.6 · 64x64x4 | 8387.5 · 62.09 · 121.5/60.6 · 64x64x4 | 53293.6 · 39.09 · 47.9/9.5 · 128x64x8 |
| `bf_u8` | P2 | 1177.3 · 0.86 · 432.8/432.0 · 16x64x2 | 1216.2 · 6.69 · 424.7/418.2 · 16x64x2 | 1230.1 · 13.23 · 426.4/413.4 · 16x32x1 | 1413.7 · 46.05 · 404.9/359.7 · 64x64x4 | 8316.1 · 62.62 · 122.6/61.2 · 128x64x8 | 45470.7 · 45.81 · 56.1/11.2 · 128x128x8 |
| `bf_i4` | P5 | **590.1** · 1.72 · 432.6/430.9 · 16x64x2 | 635.7 · 12.80 · 412.6/400.0 · 16x64x2 | 682.0 · 23.86 · 396.2/372.8 · 16x32x1 | 1050.3 · 61.98 · 302.9/242.1 · 64x64x4 | 8188.6 · 63.60 · 93.4/31.1 · 32x64x2 | 43608.7 · 47.77 · 52.7/5.8 · 128x128x8 |
| `bf_u4` | A/B | 612.7 · 1.66 · 416.6/415.0 · 16x64x2 | 638.2 · 12.75 · 410.9/398.4 · 16x64x2 | 678.5 · 23.99 · 398.3/374.8 · 16x128x4 | 1042.5 · 62.44 · 305.2/243.9 · 32x64x2 | 8005.3 · 65.05 · 95.6/31.8 · 32x64x2 | 42590.3 · 48.91 · 53.9/6.0 · 128x128x8 |
| `bf_i2` | P6 | 349.2 · 2.91 · 366.9/364.1 · 16x128x4 | 399.8 · 20.35 · 338.0/318.0 · 16x64x2 | 468.0 · 34.77 · 305.7/271.6 · 16x32x1 | 1067.0 · 61.01 · 179.0/119.2 · 32x64x2 | 8242.8 · 63.18 · 77.4/15.4 · 128x64x8 | 42317.2 · 49.22 · 51.3/3.0 · 64x64x4 |
| `bf_u2` | A/B | 343.0 · 2.97 · 373.6/370.7 · 16x128x4 | 396.7 · 20.51 · 340.6/320.5 · 16x64x2 | 465.6 · 34.95 · 307.4/273.1 · 16x128x4 | 1043.7 · 62.37 · 183.0/121.8 · 64x64x4 | 9015.1 · 57.77 · 70.7/14.1 · 128x128x8 | 42135.7 · 49.44 · 51.5/3.0 · 32x64x2 |
| `i8_i8` | A8 | 1178.5 · 0.86 · 432.4/431.5 · 16x32x1 | 1198.0 · 6.79 · 431.1/424.5 · 16x128x4 | 1206.5 · 13.49 · 434.7/421.5 · 16x32x1 | 1354.0 · 48.08 · 422.6/375.6 · 64x64x4 | **4320.2 · 120.54** · 235.7/117.7 · 64x128x4 | 19554.1 · 106.53 · 130.3/26.0 · 64x128x4 |
| `i8_i4` | A8 | 624.2 · 1.63 · 408.9/407.3 · 16x64x2 | 613.2 · 13.27 · 427.6/414.6 · 16x128x4 | 642.3 · 25.34 · 420.7/395.9 · 16x128x4 | 777.0 · 83.78 · 409.2/327.3 · 64x64x4 | 4796.6 · 108.57 · 159.3/53.0 · 64x64x4 | 22464.8 · 92.73 · 102.1/11.3 · 32x64x2 |
| `i8_i2` | A8 | **302.7** · 3.36 · 423.4/420.1 · 16x32x1 | 323.4 · 25.16 · 417.7/393.1 · 16x32x1 | 344.5 · 47.24 · 415.3/369.0 · 16x128x4 | 599.0 · 108.68 · 318.6/212.3 · 64x64x4 | 4781.9 · 108.90 · 133.2/26.6 · 64x128x4 | 24439.2 · 85.23 · 88.6/5.2 · 128x128x8 |

Readings (normative inputs to §1.5):

1. **Prefill (`M ≥ 512`) — `bfloat × int*` has zero dequant penalty.** At `M = 2048` every `bf_*` family lands at
   `59.3–62.9 TFLOPS` on shapes A, B, D and `53.5–57.3 TFLOPS` on the narrow shape C (e.g. A: `bf_bf 277.8` vs
   `bf_i4 275.8` vs `bf_i2 277.8 µs`; within each shape the `bf_*` spread is ≤ 7%), i.e. sub-byte weights
   cost nothing on the compute-bound path and the results are exact (§1.2.1). Exception: `bf_u4` on B at `M = 2048`
   (`1321.0 µs`, 52.0 TFLOPS) — an A/B-only family, not adopted.
2. **Integer NAX is up to 1.93× BF16.** `int8 × {int8, int4b, int2b} → int32` reaches `93–120.5 TOPS` (best family
   per shape `104.5–120.5 TOPS`, 1.82–1.93× `bf_bf`; all integer families 1.63–1.93×): A `i8_i8`
   `144.3 µs` = **1.93×** `bf_bf`; B `i8_i2` `589.1 µs` = 1.88×; C `41.1 µs` = 1.82×; D `38.5 µs` = 1.84×; E `M = 512`
   `4320.2 µs` = 1.87× (120.54 TOPS, the matrix maximum). Sub-byte weights cost ≤ 12.2% vs `i8_i8` at `M = 2048` (A 7.8–9.1%, C 12.2%,
   D 10.4–10.6%; B `i8_i2` is 6% *faster*). This is
   the A8 prefill opportunity (§1.6).
3. **Decode (`M = 1`) on small shapes is latency-floored, not byte-bound.** Shapes A/C sit at `16.3–20.5 µs` for every
   `bf_*` family (D: `5.9–6.4 µs`) regardless of 2–16 bits/weight; the `i8_*` floor is `11.4–15.3 µs` (A/C). Shapes A–D
   are re-read every iteration and stay SLC-resident (the 795–863 GB/s cells on B exceed the 614 GB/s DRAM roofline), so
   their `M = 1` numbers are optimistic for bytes and pessimistic for latency. Consequence: the per-layer decode GEMVs stay
   on the M5 SIMT STRICT kernels; NAX does not replace them.
4. **`lm_head` decode is the one byte-bound `M = 1` shape, and NAX quantized weights win big.** `bf_i4 590.1 µs` vs
   `bf_bf 2369.0 µs` = **4.01×**; `bf_i8 1155.6` = 2.05×; `bf_i2 349.2` = 6.78×; `i8_i2 302.7 µs` = **7.83×**. All stream
   weights at `364–440 GB/s`. Draft verify rows are nearly free: `bf_i4` `M = 8 / 16` costs `635.7 / 682.0 µs`
   (1.08× / 1.16× the `M = 1` cost) — the verify economics of §2 and §4 depend on this.
5. **`lm_head` at `M = 2048` degrades** (`bf_bf 39.9 ms`, 52 TFLOPS; `bf_i8 53.3 ms`, 39 TFLOPS), likely because the
   `2048 × 248320` FP32 output (2.03 GB) dominates (hypothesis; not isolated in #105). Not on any critical path: prefill only evaluates `lm_head` on the
   prompt-end rows (M5 prompt-end `HeadScreen`).
6. MoE composition (8 of 256 experts × (`gate‖up` C, `down` D)) is not a separate #105 row; per-expert costs are rows C
   and D. The grouped-expert kernel is a `p6b-kernels` gate measured against the incumbent FP8 Path A (`test_qwen4_nax`).
#### 1.4.3 `macmon` telemetry (#105, `fleetq #16391`, `macmon pipe -i 250` over the whole matrix + WHT run)

| ID | Metric | Window | median | p90 | max |
|---|---|---|---:|---:|---:|
| `N-TEL-1` | GPU frequency (MHz) | GPU-busy samples (131 of 321) | 1541 | 1617 | — |
| `N-TEL-2` | GPU power (W) | GPU-busy | 47.5 | 85.8 | 98.0 |
| `N-TEL-3` | GPU temperature (°C) | GPU-busy | 86.4 | 90.3 | 93.5 |
| `N-TEL-4` | GPU temperature (°C) | whole run (321 samples) | 58.4 | — | — |
| `N-TEL-5` | CPU temperature (°C) | whole run | 65.3 | 83.8 | — |

The busy-window GPU temperature (median 86.4 °C, p90 90.3 °C, max 93.5 °C) is the normal operating envelope of these
measurements, so temperature alone does not invalidate a number. Every Phase B–D performance gate records its own
`macmon` window next to its result and compares ABBA within one process (`AGENTS.md` §6); a throughput claim is re-run
only on observed throttling — busy-window GPU MHz median more than 5% below the #105 reference of 1541 MHz.

### 1.5 Architectural conclusions (binding on §2–§5)

| # | Decision | Evidence |
|---|---|---|
| C1 | **Weights-only quantized prefill uses `bfloat × {int8, uint8, int4b, int2b} → float`** — exact (max abs err 0.0) and at BF16 speed (59.3–62.9 TFLOPS on A/B/D, 53.5–57.3 on C, at `M = 2048`). This is the default prefill path for FITQ (P2/P3) and DynamoQ (P4–P6) and the only one allowed in the T=0 0-bit parity reference. | §1.2.1, §1.4.2 reading 1 |
| C2 | **A8 prefill (`int8 × {int8, int4b, int2b} → int32`) is an opt-in FAST route** worth up to 1.93× on prefill GEMMs (best family per shape 1.82–1.93× `bf_bf`, 104.5–120.5 TOPS; vs the matching `bf_*` weight family 1.75–1.91× on `[2048→2048]`), fed by the register WHT `int8+scale` kernel (`30.6–44.7 µs` at `M = 2048`). Off by default; detailed in §1.6. | §1.4.2 reading 2, §1.3.3 |
| C3 | **Register / simd-shuffle WHT mandatory; threadgroup-memory WHT forbidden for `b ≤ 256`** (4–6× loser). WHT-2048 = `H_16 ⊗ H_128` (or `H_8 ⊗ H_256`) in one register pass + 5 coalesced shuffles. | §1.3.1 rules 2–3, §1.3.3 |
| C4 | **Per-layer decode GEMVs stay on the M5 SIMT STRICT kernels** (rows-exact, 0-bit T=0 contract); the NAX `M = 1` floor (`16.3–20.5 µs` for `bf_*` on A/C, flat in bits/weight) is 1.5–5.5× the 614 GB/s byte roofline on shape A (13.66 µs BF16, 3.52 µs INT4) and 4.8–39× on shape C (3.42 µs BF16, 0.48 µs INT2), so NAX buys nothing there. NAX is used for `M ≥ 16` FAST paths (prefill, batched draft verify per the existing M5 routing) and for `lm_head` (C5). | §1.4.1, §1.4.2 reading 3 |
| C5 | **`lm_head` is the NAX quantized-weight target for decode and verify** (`bf_i4` 4.01×, `bf_i2` 6.78× faster than `bf_bf` at `M = 1`; `M = 16` verify only 1.16× the `M = 1` cost). For the STRICT T=0 path the tile is pinned per shape at load (never chosen from `M`) and the kernel must pass the P2a rows-exact property test extended to `R = 1..16` (row `r` of `R` rows == `R = 1`, 0-bit) before it replaces the SIMT head; otherwise it is FAST-only. The `i8_i2` 7.83× route quantizes activations ⇒ FAST-only, never in the T=0 reference. | §1.4.2 reading 4, §5.3 P2a |
| C6 | **`int2b` / `uint2b` code lives in separate `*_i2*.metal` TUs compiled with `-std=metal4.1`** behind `#if defined(__HAVE_INT2B_FORMAT_TYPE__)`; everything else stays `-std=metal4.0`. The CMake opt-in (`DYNAMO_METAL_STD_41_SOURCES`) is a coordinator-owned contract change (§5.1). | §1 intro, N-OP-6/7/13 |
| C7 | **One LSB-first two's-complement byte layout for NAX and SIMT** (`DynamoQMeta::pack_order == 0`); FITQ MSB-first bitstreams are a decode-side concern only. | §1.2 |
| C8 | Sub-byte NAX device operands: row stride a multiple of 128 B (all Qwen4 `K ∈ {512, 2048}` satisfy it at 2 and 4 bits: `K·b/8 ∈ {128, 256, 512, 1024}` B); extent0 multiple of 32 elements. Otherwise stage through threadgroup memory. | §1.1 consequences 3–5 |

### 1.6 A8 prefill route (opt-in, FAST tier)

Definition. Activation-scale block `b_x`: DynamoQ `b_x = 128` (= its rotation block, §3.2); FITQ `activation_route =
"a8"` uses `b_x = 256` both for `rot_in = 256` and as 256-wide sub-blocks of the `rot_in = 2048` Kronecker WHT output.
Weight-scale group `G`: DynamoQ `group_size ∈ {64, 128}` (§3.1.3); FITQ has one per-row scale (`G = K`). The fused
register kernel emits per row `m` and activation block `j = ⌊k / b_x⌋`:

```
x̃        = H(σ ⊙ x)                                 (DynamoQ unnormalized; FITQ normalized)
s_x[m,j] = max_{k ∈ block j} |x̃[m,k]| / 127         (FP32; s_x = 0 ⇒ q = 0)
q[m,k]   = clamp(rne(x̃[m,k] / s_x[m,j]), −127, 127) (int8, symmetric, −128 never produced)
```

The GEMM runs `matmul2d<int8_t, {int8_t | int4b | int2b}, int32_t>` (signed × signed only — `int8 × uint*` is illegal,
N-OP-24) with `tilek = min(G, b_x)`, so each K-chunk `c` has a single `s_x` and a single `s_w` and its `int32` partial is
exact (`|Σ| ≤ 127·128·256 < 2^22`). FP32 epilogue in ascending `c` (deterministic order):
`y[m,n] += s_x[m, ⌊c·tilek / b_x⌋] · s_w[n, ⌊c·tilek / G⌋] · float(acc32_c)`. FITQ weights enter as signed `int8`
exactly as on the `bf_i8` path: packed codes stage `q − z_ct`, and the `Δc` correction becomes
`−Δc · Σ_c s_x · Σ_{k∈c} q[m,k]` (exact `int32` inner sums); `plain8` is XOR-0x80 staged to `int8` (`u8 − 128`,
`Δc = 0`, no correction). The `_u8direct` variant exists only on the `bfloat`-activation path.

Rules.
1. **Off by default**; enabled only by the explicit opt-in `DYNAMO_P6_A8_PREFILL=1` (a CLI spelling may be added by the
   `p6c-qwen4` lane). The opt-in is part of the plan fingerprint: `build_fp` salt **`"P6A8"`** (§3.5) so A8 and non-A8
   plans and prefix-cache entries never mix.
2. **Prefill-only, spec-mode-independent.** Applies to prompt rows `M ≥ 64`; decode GEMVs, draft-verify rows, `lm_head`
   and the drafter never use A8. The route choice must not depend on `SpecMode`, so the T=0 `off == suffix == dflash2 ==
   mtp` 0-bit parity (§3.6 G1, §5.3 P1/P1b) holds unchanged with A8 on — it is checked in both settings.
3. **Quality gate.** A8 is lossy (activation quantization). Enabling it by default requires a separate §3.6 G2 run with
   A8 on (`KL21 ≤ 0.025`, `top1 ≥ 91%`, `nonfinite = 0`) on top of the weights-only G2 — until then it is a
   benchmark-only FAST option.
4. Expected gain (from §1.4.2 at `M = 2048`, `[2048→2048]`, vs the matching `bf_*` weight family): GEMM 1.75–1.91×
   (`bf_i4 275.8 → i8_i4 157.5`, `bf_i8 275.4 → i8_i8 144.3`, `bf_i2 277.8 → i8_i2 155.6 µs`). Including the WHT-128
   (`int8+scale` 44.66 µs replacing `bf16` 40.09 µs), DynamoQ INT4 goes from `275.8 + 40.1 = 315.9` to
   `157.5 + 44.7 = 202.2 µs` — **≈ 113.7 µs (36%) saved** per single-consumer group; DynamoQ INT8 saves
   `315.5 − 189.0 ≈ 126.5 µs` (40%). Shared rotations (§1.3.1 rule 1) raise the saving toward the GEMM-only ratio.

<!-- END §1 -->

## 2. Section 2 — Phase B: FITQ v1.0 + Standalone Qwen4 DFlash2 + Tier-0 Suffix Cascade

### 2.1 Staged asset inventory (verified, `fleetq #16358`, report #104; `endor == tatooine` SHA-256 100% match)

Root: `/opt/code/dynamo/.worktrees/weights/` (never committed; `AGENTS.md` §7). `/opt/code` free space 447 → 410 GiB
after 42.32 GiB staged.

#### 2.1.1 `Qwen4-35B-A3B-FITQ-5.00bpw/` (44,198,493,915 B = 41.16 GiB)

| File | Bytes | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq` | 44,188,811,904 | `fc8ddd6808800056c2cd20972a1253ea29c7287c78c94eba82b9da070a53a047` |
| `…-Morrowmake.fitq.sha256` | 109 | `c32987dde51a7207230ad3528d8b6e8b5b8afe97f2c7a7fd07f700664132b7ab` |
| `config.json` | 3,831 | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` (== drafter `meta.drafter.target.config_sha256`) |
| `fitq_stats.json` (20,904 entries) | 4,795,567 | `84c4989f225e4830f1d871dbe3c34026c57aba6cb4ae15b57e7aafb0d65ab2ce` |
| `tiktoken.model` | 4,827,458 | `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` |
| `encoding_qwen4.py` | 32,745 | `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7` |
| `tokenization_qwen4.py` | 14,766 | `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18` |
| `tokenizer_config.json` | 7,334 | `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15` |
| `generation_config.json` | 201 | `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc` |

Container: `header_len H = 14,671,280`, `data_start = 16 + H = 14,671,296` (64 B aligned), payload
`44,174,133,720 B` (41.140 GiB). `meta`: `activation_route = "a8"`, `snapshot = "1.0"`,
`converter.commit = "pkg-86fed7769ed7"`, `rotation = {had_block_in: null, had_block_out: 128, rht: true, tp_safe: 2}`,
`seeds = {hout_labels: 0, rotation: 0}`, **`recipe.mtp = "omit"` (0 MTP tensors)**.

| Kind | Count | Bytes (GiB) | Parts | Notes |
|---|---:|---:|---|---|
| `packed` | 20,520 | 20,041,654,016 (18.665) | `out_signs, s_row, streams` | `rot_out = 128`; `rot_in = 2048` (K = 2048) or `256` (expert `down`, K = 512) |
| — `t6` (`L=32,V=4,kS=24`, centre 112.5, unit 0.036778420209884644) | 7,952 exp + 27 GDN + 7 attn | (8.401) | | |
| — `t5` (`kS=20`, centre 114.5, unit 0.033017490059137344) | 5,492 exp + 6 GDN | (5.311) | | |
| — `t4` (`kS=16`, centre 28.5, unit 0.12019883841276169) | 3,913 exp | (2.789) | | |
| — `t3p5` (`L=24,kS=14`, centre 21.0, unit 0.14546477794647217) | 1,854 exp | (1.266) | | **mandatory in the kernel contract** |
| — `t3` (`kS=12`, centre 126.35546875, unit 0.02089974470436573) | 1,269 exp | (0.899) | | `t2`, `t2p5` absent here but supported |
| `int8row` | 240 | 21,754,478,816 (20.260) | `scale, u8` | 128 PLE shards (19.372, **unwired**), `embed_tokens` `[248320,2048]` (0.474, wired), 111 `model.visual.*` (0.414, skipped) |
| `plain8` | 71 | 1,273,067,776 (1.186) | `out_signs?, s_row, u8` | 57 GDN + 13 attn (`rot 2048/128`); `lm_head` `[248320,2048]` (`rot 2048/1`, 0.474) |
| `exact` | 1,004 | 1,104,236,536 (1.028) | `data` | 1,001 BF16 (222 vision skipped) + 3 I64 PLE `table_const` |
| `signs` | 10,361 | 696,576 | `bits` | 10,240 `block=256` (per-expert `down`) + 121 `block=2048` |

Routed experts are stored **fused `gate_up` `[1024, 2048]`** (gate rows 0..511, up rows 512..1023) + `down` `[2048, 512]`:
`40 × 256 × 2 = 20,480` packed expert matrices (= 7,952 + 5,492 + 3,913 + 1,854 + 1,269). **Wired text-only target
footprint: `22,924,359,448 B = 21.350 GiB`** (excludes 19.372 GiB unwired PLE and 0.418 GiB skipped vision).

#### 2.1.2 `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/` (455,693,965 B)

| File | Bytes | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq` | 455,691,776 (434.58 MiB) | `d93c0dcd9a15c504b8d37e5711d606e96b5907b4be6f27f849ba45ed42f232a1` |
| `…-Morrowmake.fitq.sha256` | 117 | `293e54a49e53e7cf4c5a09a1362db40a55f288bf8dbc10ef1e4fb4b0937fa165` |
| `config.json` | 2,072 | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |

`H = 43,248`, `data_start = 43,264`, `converter.commit = "pkg-7d1595611329"`,
`rotation = {had_block_in: null, had_block_out: null, rht: true}`, `seeds = {rotation: 0}`,
`meta.drafter.target = {config_sha256: "14f1a743…b1ba", model_type: "qwen4_moe"}`. 128 records: 47 `packed` (`t6` only,
`parts = s_row, streams`, `rot_in = 2048`, `rot_out = 1`), 47 `signs` (`block = 2048`), 34 `exact` BF16
(`predecessor_codebook` + `successor_codebook` `[248320, 256]` = 121.25 MiB each, `base_kernel`s, norms).

#### 2.1.3 `Qwen4-35B-A3B-Dflash2/` (`RadixArk/Qwen4-35B-A3B-Dflash2`, 790,335,099 B)

| File | Bytes | SHA-256 |
|---|---:|---|
| `model.safetensors` (81 BF16 tensors, 395,158,784 params, `header_len = 8776`) | 790,326,352 (753.71 MiB) | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| `config.json` (identical to the FITQ drafter's) | 2,072 | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |
| `README.md` | 3,901 | `dce531bc72d258a325776ff616c6f74fcb790dc8a4f66a6fc18218dabb4c420a` |
| `.gitattributes` | 1,519 | `11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361` |

### 2.2 FITQ v1.0 container & the `src/format/` reader

#### 2.2.1 Container (normative, [FQ-R:L1046-1336])

```
[0..3]    magic "FITQ"          [4..7] u32 LE version == 1        [8..15] u64 LE H (0 < H <= 128 MiB, (16+H) % 64 == 0)
[16..16+H) canonical JSON, printable ASCII, right-padded with < 64 spaces:
           {"format":"FITQ","version":1,"meta":{…},"tensors":{name:{kind,layer,role,shape,parts:{p:[off,nbytes]},…}}}
[16+H ..)  payload; part offsets relative to 16+H, 64 B aligned, parts laid out in code-point order, gaps zero
```

Integrity: `meta.signature` (SHA-256 over the header with the 64 hex signature bytes zeroed), `meta.weights_sha256`
(over the `tensor_sha256` map), per-tensor `tensor_sha256` (payload), `meta.source_files`. Storage kinds and decode
(all FP32, exact):

| Kind | Parts | Decode (rotated basis `W̃`) |
|---|---|---|
| `packed` | `streams` u32 `[N/16][K/16][W]`, `s_row` fp16 `[N]`, `out_signs` bits `[⌈N/32⌉]` iff `rot_out>1` | `W̃[n,k] = (q − c)·unit·f16(s_row[n])`, `q` = trellis decode of tile `(n/16, k/16)` value `16·(n%16) + k%16` |
| `plain8` | `u8 [N,K]`, `s_row`, `out_signs?` | `W̃[n,k] = (u8 − 128)·f16(s_row[n])` |
| `int8row` | `u8 [R,d]`, `scale` fp16 `[R]` | `E[r,c] = (u8 − 128)·f16(scale[r])` (no rotation; gathered) |
| `exact` | `data` | raw `BF16` / `I64` / … passthrough (also `F16`/`F32` legal) |
| `signs` | `bits` u32 `[⌈n/32⌉]`, `n`, `block` | `σ_i = −1` iff bit set; unused high bits must be 0 |

Original weight: `W = D_{σ_out} Ĥ_{rot_out} W̃ Ĥ_{rot_in} D_{σ_in}` ([FQ-R:L1839]), hence for any input `x`:
`W x = σ_out ⊙ Ĥ_{rot_out}( W̃ · x' )`, `x' = Ĥ_{rot_in}(σ_in ⊙ x)`.

Trellis decode (bit-exact port of [FQ-R:L739-768] / [FQ-D:L79-279]); per 4-value step `t` of a 256-value ring:
`x_t = window(streams, B_c, (t+1)·kS_c, L)` (MSB-first, cyclic over `B_c = 64·kS_c` bits);
monolithic codes (`t2/t2p5/t3`): `r = (x·K_syav[t&3] & 0x87878787)·0x11 + x·K_syav[t&3]`;
split codes: `r = sc·coarse_{q2|q3}(x, t) + delta·fine(t)`; `q[4t + j] = byte_j(r)` (little-endian byte order). Constants
`K_syav, K0, K1` and per-code `(L, kS_c, f_bits, sc, delta, centre256, W_c, W_f)` are copied verbatim from
`kFitqCodeSpecs` / `FitqTraits` into `shaders/common/dyn_fitq.h` and `src/format/fitq_codes.hpp` with a `static_assert`
table test against magneto's values.

#### 2.2.2 Files & API (lane `format`)

| File | Role |
|---|---|
| `src/format/fitq_container.{hpp,cpp}` | strict JSON parse (header-only `pread`), record validation identical to [FQ-R] §11.1 rules, `FitqRecordView` POD table, signature + `weights_sha256` check (header-only, always on) |
| `src/format/fitq_mmap.mm` | `FitqMmap` — dual-fd mapping, wired spans ≤ `kMaxWeightResidencyShards`, `1..K` host-only unwired spans (`unwired_buffer_count() == 0`), residency classes from a caller-supplied `classify` callback (no family names in `src/format/`), `TensorEntry`-compatible views |
| `src/format/bundle_open.cpp` | `open_any_bundle(path)` — sniffs magic `"DYNAMO01"` vs `"FITQ"`, returns `BundleInfo` + `std::unique_ptr<WeightSource>` |
| `include/dynamo/format.hpp` (contract change) | `enum class BundleContainer : uint8_t { Dynamo = 0, Fitq = 1 }`; `BundleInfo::container` (default `Dynamo`); FITQ record POD `FitqTensorInfo` (kind, code, unit, rot_in, rot_out, part views) — family-agnostic |
| `tools/common/fitq_format.py` | offline reader + `.fitq → .dynamo v2` repack fallback (§2.2.4) |

`WeightSource` is a **load-time-only** abstraction (virtual allowed at startup, `AGENTS.md` §2.1): both `BundleMmap` and
`FitqMmap` expose `find_tensor(name) → const TensorEntry*`; FITQ entries carry `desc.quant_kind = QuantKind::None` and a
side `FitqTensorInfo`. Family weight resolution (`src/models/qwen4/qwen4_weights_fitq.mm`) converts them once into POD
layer views — zero hot-path cost. **Family isolation:** `src/format/` never interprets `model_type`; it exposes
`meta.model.config.model_type` as a string and the registry (`src/models/registry.cpp`) maps `"qwen4_moe" → Qwen4`.

`BundleInfo` for a `.fitq`: `container = Fitq`, `family` set by the registry, `format_version = 1` (FITQ container
version — disambiguated from `.dynamo` v1 by `container`, never by `format_version` alone), `tokenizer_kind =
Qwen4Tiktoken` when `tiktoken.model` is listed in `meta.source_files` and present in the folder, `weight_tier =
qwen4::WeightTier::Fitq (1)` (new family-scoped enum: `Fp8Block128 = 0, Fitq = 1, DynamoQ = 2`),
`model_fp = BLAKE3("dynamo.fitq.model_fp\0" ‖ signature_hex(64) ‖ weights_sha256_hex(64))`, `json_meta` = header JSON,
`wired_*`/`unwired_*` = summed span bytes. Full payload SHA-256 (44 GB) is **off by default** at serve time
(`--verify-fitq-payload` / `BundleLoadOptions::verify_fitq_payload`), on in the G1 asset test.

#### 2.2.3 Dual-fd mapping & residency (normative)

0. **Residency classification is family-supplied; `src/format/` stays family-agnostic (`AGENTS.md` §2.3).**
   `fitq_mmap.mm` never contains a Qwen4 tensor name (no `layers.1.ple…`, no `model.visual.*`). Each record gets a
   `enum class FitqResidency : uint8_t { Wired, UnwiredHostOnly, Skip }` from, in priority order: (a) a caller-supplied
   load-time callback `FitqLoadOptions::classify` (`FitqResidency (*)(const FitqTensorInfo&, std::string_view name, void*
   ctx)` + `ctx`; plain function pointer, called once per record at load, never on the hot path) passed in from
   `src/models/qwen4/qwen4_weights_fitq.mm`, which owns the Qwen4 names (PLE `ngram_embedding.shard_*` →
   `UnwiredHostOnly`; `model.visual.*` → `Skip`; records not referenced by the family plan → `Skip`); (b) without a
   callback, a generic `role` tag on the FITQ record if the producer wrote one (`"table"` → `UnwiredHostOnly`,
   `"vision"` → `Skip` when `FitqLoadOptions::skip_vision`); (c) otherwise `Wired`. The registry and the generic
   `fitq-inspect` path use (b)/(c); Qwen4 loading always passes (a).
1. `fd_w = open(O_RDONLY|O_CLOEXEC)`, `fcntl(F_NOCACHE, 1)`, `fcntl(F_RDAHEAD, 0)`: one `mmap(PROT_READ, MAP_PRIVATE)`
   per wired span (file offset/length rounded **outward** to 16 KiB); spans built by the existing `build_spans` algorithm
   over the `Wired` part set, `≤ kMaxWeightResidencyShards = 20` spans. Following the existing Qwen4 residency model
   (`qwen4_weights.hpp:5-15`), `FitqMmap::load` is called with `device = nullptr` and wraps nothing; the family loader
   wraps only the wired byte ranges (`wrap_mmap_readonly`) into residency shards 0..19, commits and warms them.
2. `fd_u = open(O_RDONLY|O_CLOEXEC)` **without** `F_NOCACHE`/`F_RDAHEAD`: one read-only `mmap(PROT_READ, MAP_PRIVATE)`
   per contiguous `UnwiredHostOnly` span (`1..K` spans, §2.2.4), `madvise(MADV_RANDOM)` (or prefault with
   `--prefault-unwired`). These slabs are exposed **only as CPU `const uint8_t* host_ptr`** views: `FitqMmap` never
   calls `wrap_mmap_readonly` / `newBufferWithBytesNoCopy` on them, never adds them to a residency set, never warms them,
   and guarantees **`unwired_buffer_count() == 0`** (same accessor and contract as `BundleMmap`,
   `bundle_mmap.hpp:75`). `Qwen4Weights::load` keeps rejecting any non-zero count (`qwen4_weights.mm:141`), and
   `ResidencyAudit` must show `bundle_unwired_buffers == 0` and `unwired_bytes_in_residency_sets == 0`.
3. `Skip` parts are never mapped by `fd_u` (a skipped byte can only appear inside a wired span's rounded edge page,
   §2.2.4).
4. PLE is gathered exclusively on the CPU through those host pointers by the existing 8-thread persistent pool into the
   double-buffered wired staging ring (`kPleStagingBuffers = 2`, `qwen4_constants.hpp:80`) — unchanged from M5. The
   gather receives a 128-entry POD table `{u8_host_ptr, scale_host_ptr}` per shard (row `r` → shard `r / 1,250,028`,
   local `r mod 1,250,028`), identical indexing to [MC §5.4], built once at load regardless of how the shards are split
   across unwired spans.

#### 2.2.4 Byte-disjointness rule with permitted boundary pages (enforced at load; no assumption about part order)

FITQ parts are only 64 B aligned, so on the real staged asset the 16 KiB pages at class transitions are shared.
Reviewer audit #108 measured on the staged `Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq` (#104) (`data_start = 14,671,296`): page `146682`
(wired `ple.norm_query.weight` + `ple_embedding.layer_multipliers` ending at `2,403,252,184` vs PLE
`ngram_embedding.shard_0.weight:scale` starting at `2,403,252,224`), page `1416242` (PLE `shard_99.weight:u8` ending at
`23,203,723,264` vs wired `ngram_heads_offsets` + `ngram_heads_vocab_sizes`), and page `2669647` (wired → skipped
vision). The rule therefore works on **bytes**, not pages:

- Let `bytes(S) = ⋃_{p∈S} [off_p, off_p + nbytes_p)`. **Required:** `bytes(Wired)`, `bytes(UnwiredHostOnly)` and
  `bytes(Skip)` pairwise disjoint (a part with two classes is a `FormatError`).
- Group `UnwiredHostOnly` parts into maximal contiguous spans `U_1..U_K` (gaps of only padding allowed; any `Wired`
  byte ends the span). `K` is not assumed to be 1: `ngram_heads_offsets`/`ngram_heads_vocab_sizes` sitting between
  PLE shard parts simply split the table into two spans, and the per-shard POD table (§2.2.3 item 4) hides the split.
  `K ≤ 8` (bounds the number of `fd_u` mappings; the staged asset needs 1 or 2, depending on whether shards ≥ 100
  follow the `ngram_heads_*` tables — the loader does not care which).
- **Permitted shared pages:** only the first and last 16 KiB page of each `U_k` (and of each `Skip` span) may also
  contain `Wired` bytes — ≤ 2 per span, total ≤ `2·(K + K_skip)` pages. Such a page is mapped by both fds (read-only
  `MAP_PRIVATE`, never written); because the wired mapping is made resident, the page is wired once and reported as
  `boundary_pinned_bytes` (staged asset: 3 pages = 48 KiB — negligible against the §2.6 wired budget, but included in
  the audited wired total). The `fd_u` mapping still covers its full span with the original `MADV_RANDOM` policy; `F_NOCACHE` on `fd_w`
  affects only `read`/`write` I/O, not page sharing, so no coherency issue arises (both views are read-only).
- **Rejected** (`FormatError("fitq: interleaved residency classes; repack with
  tools/packers/qwen4/fitq_to_dynamo.py")`): any byte overlap; any **interior** page of a `U_k` containing a `Wired`
  byte (pervasive interleaving); `K > 8`; more than 20 wired spans after splitting at unwired/skip gaps; or more than
  `1 MiB` of `Skip` bytes inside wired spans (reported as `wired_waste_bytes`, same tolerance as before).
- Consequence: **the staged `.fitq` loads directly with zero repacking.** The repack fallback (`.dynamo` v2 bundle
  whose descriptors carry `QuantKind::Fitq*`, §3.1.1 values 17–19, parts 128 B-aligned in a wired slab and PLE in the
  unwired slab — byte-identical payloads, kernels unchanged) exists only for third-party `.fitq` files that violate the
  rule above.
Metal device-pointer alignment: FITQ `streams` (u32) and `u8` parts are 64 B aligned ⇒ legal for `uint4` loads (16 B);
direct NAX device operands follow the #105 descriptor rules (§1.1 consequence 5 / C8): extent 0 a multiple of 16
(8-bit) and dynamo's row-stride policy `% 128 B == 0`, which every `plain8` FITQ tensor satisfies (`K ∈ {512, 2048}` B
rows). #105 states no base-alignment minimum beyond that, so the 64 B-aligned FITQ parts bind directly; packed codes
stage through threadgroup memory regardless (§2.3.3).

### 2.3 Shared `shaders/common/` FITQ kernels (lane `kernels-common`)

#### 2.3.1 Files, math mode, kernels

| File | Mode (by name) | Kernels (`dyn_` prefix) |
|---|---|---|
| `shaders/common/dyn_fitq.h` | header | `FitqTraits<CT>`, `fitq_window`, `fitq_syav`, `fitq_coarse_q2/q3`, `fitq_fine`, `fitq_f16`, `fitq_sign` (integer-only + explicitly IEEE ops ⇒ safe in both modes) |
| `shaders/common/dyn_wht.h` | header | `dyn_wht128_sg_strict/fast`, `dyn_wht256_sg_*`, `dyn_wht2048_kron_*` (`H_16 ⊗ H_128` register/simd-shuffle, §1.3.1 rule 3), `int8+scale` epilogue variants (A8, §1.6), unnormalized variants for DynamoQ — **no threadgroup-memory butterflies** (C3) |
| `shaders/common/dyn_fitq_rot.metal` | STRICT | `dyn_fitq_rot_in_b256`, `dyn_fitq_rot_in_b2048` (FP32 `x' [R,K]` from BF16 `x`), `dyn_fitq_rot_out_b128` (standalone, when not fused) |
| `shaders/common/dyn_fitq_gemv.metal` | STRICT | `dyn_fitq_gemv_{t2,t2p5,t3,t3p5,t4,t5,t6}`, `dyn_fitq_gemv_plain8` — `R = 1..8` rows-exact |
| `shaders/common/dyn_fitq_moe.metal` | STRICT | `dyn_fitq_moe_gate_up_{code}`, `dyn_fitq_moe_down_{code}` — rows-exact routed-expert GEMV (union buckets keyed by code) |
| `shaders/common/dyn_fitq_gather.metal` | STRICT | `dyn_fitq_int8row_gather` (embeddings, 4-stream init), `dyn_fitq_int8row_ple_gather` (16 heads × 128) |
| `shaders/common/dyn_fitq_gemm_nax.metal` | FAST | `dyn_fitq_gemm_nax_{code}` (trellis → TG `int8` → `bfloat×int8`), `dyn_fitq_gemm_nax_plain8{,_u8direct}` |
| `shaders/common/dyn_fitq_moe_prefill_nax.metal` | FAST | `dyn_fitq_moe_prefill_nax_{code}` grouped expert GEMM |
| `shaders/common/dyn_fitq_rot_prefill.metal` | FAST | `dyn_fitq_rot_in_prefill_b{256,2048}` |

Every name was checked against the CMake substring regex `(nax|prefill|screen)`; `gather`, `gemv`, `rot`, `moe` files are
STRICT. Because `shaders/common` AIR links into **both** `inkling2.metallib` and `qwen4.metallib`, the merge gate re-runs
Inkling `golden-dump` (`verify_m1_parity.py --golden-cmp`) — the new `dyn_` kernels are dead code for Inkling and must
not perturb it. `{code}` variants are separate kernels (monomorphic), not runtime switches.

#### 2.3.2 STRICT rows-exact GEMV contract (`dyn_fitq_gemv_*`, `R = 1..8`)

```metal
struct FitqGemvParams { uint N, K, R, x_stride, y_stride, rot_out, split_k, flags; float unit; };
kernel void dyn_fitq_gemv_t5(device const uint*   streams   [[buffer(0)]],  // [N/16][K/16][W=40]
                             device const ushort* s_row     [[buffer(1)]],  // fp16 bits [N]
                             device const uint*   out_signs [[buffer(2)]],  // [ceil(N/32)] (unused if rot_out == 1)
                             device const float*  xr        [[buffer(3)]],  // x' = Ĥ_rot_in(σ_in ⊙ x), FP32 [R, x_stride]
                             device bfloat*       y         [[buffer(4)]],  // [R, y_stride]
                             device float*        part      [[buffer(5)]],  // split-K partials [split_k, R, N]
                             constant FitqGemvParams& p     [[buffer(6)]], …);
```

- Threadgroup = 8 simdgroups × 16 output rows = **128 rows** (one `rot_out` block). Lane `ℓ`: row `n = ℓ & 15`,
  half `h = ℓ >> 4`; per 16×16 tile it decodes 8 values (steps `t0 = 4n + 2h`, `t0+1`) with the precomputed lane map.
- Per row `r` (inner loop, same code for every `R`): `acc_r = fma(float(q_j) − c, x'_r[k_j], acc_r)` over tiles `tj`
  ascending, `j = 0..7` ascending; then `acc_r += simd_shuffle_xor(acc_r, 16)`. `(q − c)` is exact in FP32
  (`q ≤ 255`, `c = centre256/256`, ≤ 24 significant bits).
- Fixed split-K `S ∈ {1,2,4,8}` chosen per shape **at load** (never from `R`); partials combined `s = 0..S−1` ascending.
- Epilogue: `y_rot[n] = (acc · unit) · f16(s_row[n])` (two FP32 multiplies, this order) → TG buffer `[128]` →
  `Ĥ_128` (STRICT butterfly + IEEE `1/sqrt(128)`) → `σ_out` → `rA`. Optional fused epilogues reuse the Qwen4 modes
  (`Store | Residual | HcWrite`, same rounding as `NaxDenseMode`). `rot_out = 1` (`lm_head`, drafter): per-row epilogue,
  logits kept FP32.
- `plain8`: identical with `q − c := float(u8) − 128.0f`, `unit := 1`.
- `x'` comes from `dyn_fitq_rot_in_b{256,2048}` once per (activation, sign record) — the load-time plan dedups shared
  `sign_in` (e.g. one `L{l}.in.mlp.experts.gate_up` rotation serves all 8 routed experts of a token).
- Rows-exactness argument: row `r`'s value depends only on `x'_r`, the weights and the fixed per-lane FMA order; the
  `R`-loop is the innermost loop and shares only weight loads ⇒ row `r` of `R` rows == `R = 1` (0-bit; P2).

#### 2.3.3 FAST NAX prefill (`M ≥ 16`)

- **Packed codes:** each simdgroup decodes FITQ tiles (16×16) of `B` and writes `int8` `q − z_ct` into a threadgroup
  tile `[tileK][tileN]`, then `matmul2d<bfloat, int8_t, float>` with `A = rA(x')` staged from the rotate pre-pass.
  Integer zero-points `z_ct` keep every decoded value in `int8` range (byte-lane bounds derived from the decoders, no
  inter-byte carry in split codes):

  | code | `q` range | `c` | `z_ct` | `Δc = c − z_ct` |
  |---|---|---:|---:|---:|
  | `t2/t2p5/t3` | 0..255 | 126.35546875 | 128 | −1.64453125 |
  | `t3p5` | 0..42 | 21.0 | 21 | 0 |
  | `t4` | 0..57 | 28.5 | 28 | 0.5 |
  | `t5` | 0..229 | 114.5 | 114 | 0.5 |
  | `t6` | 0..225 | 112.5 | 112 | 0.5 |

  Epilogue: `y_rot = (acc − Δc · Σ_k rA(x'_k)) · unit · f16(s_row)` where the row sum uses exactly the BF16 values fed
  to NAX (computed in the A-staging pass), then the `Ĥ_128`/`σ_out` output transform on 128-row blocks
  (`tileN % 128 == 0`).
- **`plain8`:** default = XOR-0x80 staging to `int8` (exact, `Δc = 0`); `_u8direct` variant feeds `device uint8_t`
  directly (`bfloat × uint8_t`, N-OP-3) with `acc − 128·Σ rA(x'_k)`. #105 measured `bf_u8` never slower than `bf_i8` at
  `M ≥ 512` (0.1–7% faster on shapes A–D, e.g. `N-GEMM-A-bf_u8-2048 = 273.9 µs` vs `bf_i8 275.4 µs`), so `_u8direct` is the preferred
  `plain8` prefill path (it removes the staging pass; descriptor rules per §2.2.4); the final choice is a
  within-process ABBA in `p6b-bench`.
- **Grouped MoE** (`dyn_fitq_moe_prefill_nax_{code}`): the existing Qwen4 token→expert bucketing gains a code key; one
  indirect dispatch per code present in the layer (≤ 5). `gate_up` epilogue applies `Ĥ_128`/`σ_out` per 128-row block
  (gate/up blocks never straddle: 512 % 128 = 0), then SwiGLU `h = rA(rA(silu(g))·u)` [MC §7.4]; `down` consumes
  `h' = Ĥ_256(σ_down,e ⊙ h)` (per-expert sign record, `block = 256`).
- `activation_route = "a8"` in the asset meta is magneto's int8-activation choice; dynamo's default is **W-FITQ ×
  A-BF16/FP32** (`bfloat × int8/uint8`, exact, zero dequant penalty — §1.5 C1) — numerically closer to BF16, so magneto
  `golden` logits are a G2 reference, not bitwise. The opt-in A8 prefill route (§1.6: register WHT with `int8+scale`
  epilogue → `int8 × int8 → int32`, 1.91× vs `bf_i8` on `[2048→2048]`) is the FITQ realisation of `a8`; packed codes
  stage `q − z_ct` as `int8` exactly as above and the `Δc` correction uses `Σ_k q_x[m,k]` per K-chunk; `plain8` is
  XOR-0x80 staged to `int8` (no `uint8` operand on the integer path, N-OP-24). Activation blocks are 256-wide
  (`rot_in = 256`, and sub-blocks of the `rot_in = 2048` Kronecker WHT output).

#### 2.3.4 Gathers

`embed_tokens` (`int8row`): `X[t, s, :] = rA((u8 − 128) · f16(scale[id]))` for all 4 streams (bit copies, [MC §3.1]).
PLE: `E[t, 128h + d] = rA((u8[row_h,d] − 128) · f16(scale[row_h]))` — the FP32 product is exact (8 × 11 significant
bits), one RNE; replaces [MC §5.4] for FITQ targets (G2-tolerance, not bitwise vs FP8). The M5 `ple_bf16_lut[256]`
optimisation becomes a per-row `scale` multiply (no LUT; LUT path kept for FP8).

### 2.4 Standalone Qwen4 DFlash2 (lane `model-qwen4`)

#### 2.4.1 Architecture (1:1 with `RadixArk/Qwen4-35B-A3B-Dflash2`; `config.json` verified)

`model_type = "qwen3"`, 5 **causal** GQA `sliding_attention` layers (`sliding_window = 2048`), `H = 2048`, `I = 6144`,
16 q / 2 kv heads × 128 (GQA-8), per-head `q_norm`/`k_norm [128]`, RoPE `θ = 1e7`, `partial_rotary_factor = 1.0`,
NeoX, `rms_norm_eps = 1e-6`, **`use_gemma_norm = false` ⇒ plain `w` RMSNorm (not `1 + w`, unlike the trunk)**,
`has_embed_tokens = false` (uses the target's `embed_tokens` and head), `vocab = 248320`. `dflash_config`:
`block_size = 8` (1 anchor + 7 masks), `target_layer_ids = [19, 23, 27, 31, 35]`, `fc [2048, 10240]`,
`mask_token_id = 248077`, dynamic grouped convs `conv_kernel_size = 2`, `conv_group_size = 16`
(`base_kernel [2,2,2048]` + `kernel_projection [512, 2048]` for both `attention_conv` and `mlp_conv`), candidate
selector `rank 256`, `top_k 16` (`hidden_projection [256,2048]`, `predecessor/successor_codebook [248320,256]`).
Note the contrast with Inkling's DFlash2 (non-causal block, `1+w`-free but softcap 30, `θ = 1e4`) — no Inkling kernel
is reused; Qwen4 kernels are new `qw4_df_*` in `shaders/qwen4/`. Op order inside a layer and the selector math are
ported 1:1 from magneto `qwen4_dflash.cpp` (block flow: embed → 5 layers → final norm → target head → per-row top-16 →
selector) and G0-checked against a BF16 reference forward of `model.safetensors` (fixture
`tools/eval/golden/qwen4/dflash2-ref.safetensors`).

#### 2.4.2 Target-format decoupling (one drafter for FP8, FITQ, DynamoQ)

Load-time resolved POD views; the hot path is monomorphic per bundle:

| Interface | FP8 target | FITQ target | DynamoQ target |
|---|---|---|---|
| `Qw4EmbedView` (anchor/mask rows) | BF16 gather | `int8row` gather (§2.3.4) | BF16 / INT8-row gather |
| `Qw4DraftHeadView` (top-16 logits) | M5 Q4-g64 draft head from BF16 `lm_head` | Q4-g64 built at load from the **unrotated** `plain8` head (`W = Ĥ… W̃ … D_σ` in FP64 → BF16 → Q4-g64) | Q4-g64 from dequantized WHT-INT8 head |
| `Qw4TapSource` | trunk `HcRead` tap epilogue (§2.4.3) | same | same |
| drafter linears | any of: BF16 (`model.safetensors`), FITQ `t6` (`rot_in 2048, rot_out 1`), `.dynamo` v2 DynamoQ | ← | ← |

The draft head is the same structure (Q4-g64, `C = 248,320`) for every target, so the drafter code path is identical;
only the head *values* derive from the target (draft quality may differ by target; `T = 0` output never does).
Drafter weight container is independent of the target container (any of the 3 drafter forms with any target).
Pairing check: `.fitq` drafter `meta.drafter.target.config_sha256` must equal SHA-256 of the target's `config.json`
(`14f1a743…b1ba`); FP8/DynamoQ bundles compare against `json_meta.source.config_sha256`. Mismatch ⇒ refuse
`--spec dflash2` (startup error, never silent).

#### 2.4.3 Tap capture (training contract: `AttnNext`)

Tap `k` for layer `ℓ_k ∈ {19,23,27,31,35}` = the BF16 `x_in [2048]` produced by the **attention `HcRead` of layer
`ℓ_k + 1`** (layers 20, 24, 28, 32, 36 — all GDN), i.e. the collapsed residual after layer `ℓ_k`
(magneto `Qwen4DFlashTapMode::AttnNext`, the default of 5 modes; [MG-Q4] `qwen4_graph.hpp:60-65`). Implemented as a
function-constant tap-store epilogue on `qw4_hc_up_mix` / the NAX `hc_read` path writing
`taps[row, k, :]` (`[kMaxPassRows + 8, 5, 2048]` BF16 = 42,106,880 B, shared) — pipelines without the constant are
used when spec ≠ DFlash2, so **zero overhead when off**. The match of `AttnNext` to the RadixArk training contract is
asserted by G0 test DF-T1 (taps from the HF-reference forward vs dynamo `rel_l2 ≤ 6e-3`) and by draft acceptance on the
fixture (≥ magneto's measured rate − 2 pp); a mismatch switches the mode, never the kernels.

#### 2.4.4 Ingest, propose, verify, commit

```
prefill(P):  taps captured only for rows ≥ max(0, P − 2048) (last window); ingest_rows(pos0, n):
             fc(t6|bf16)[2048 ← 10240] → hidden_norm → per layer {k_proj, v_proj → k_norm → RoPE(pos) → ring[pos % 2112]}
propose(a, P_a):  block ids [a, MASK×7] at positions P_a..P_a+7, window [P_a − 2047, P_a), causal within the block;
             5 layers → final norm → Qw4DraftHeadView → top-16/row → selector → drafts d_1..d_k (k ≤ 7, adaptive cut)
verify:      target R = k + 1 ≤ 8 rows [a, d_1..d_k] at P_a..P_a+k through the existing rows-exact verify frame
             (sequential recurrent GDN + tape, QSA per row, MoE union, HeadScreen rules unchanged) + tap capture
accept:      T = 0: longest prefix with d_{r+1} == argmax_r (ties → lowest id); j = #accepted
commit:      GDN flip-or-replay (gdn_state[2] + tape, [MC §4.4.1]), conv/PLE rings by tape tail, KV/QSA by committed_len;
             drafter: ingest tap rows 0..j at positions P_a..P_a+j; ring rows ≥ P_a+j+1 are overwritten later (rollback =
             kv_len clamp); next anchor = bonus token at P_a+j+1
```

Ring: `kKvRingCap = 2112 = 2048 + 64` rows per (slot, layer, K|V), `5 × 2 × 2112 × 256 × 2 B = 10,813,440 B`
(10.31 MiB) per slot. Spec runs at `B = 1` (as M5 MTP); at `B ≥ 2` taps are still captured and ingested in the batched
frame (≤ 16 rows) so rings stay warm (`DYNAMO_NO_P6B_DF_WARM=1` disables, then `valid_pos_lo` resets).
Prefix-cache resume: cached prefixes carry no taps ⇒ drafter starts with `valid_pos_lo = cursor` (keys below are masked),
identical to Inkling's `reset_slot(valid_pos_lo)`; ring snapshots (`DFKV` codec section, layout v3) are a later option
and would be salted (`"P6DK"`).

#### 2.4.5 `T = 0` parity and `T > 0` Mode B

- `T = 0`: emitted tokens are the target's argmax under the rows-exact verify ⇒ `off == dflash2` (0-bit) regardless of
  drafter numerics, target format, or tap mode.
- `T > 0`: the selector samples each draft from an explicit distribution `q_i` (temperature-scaled softmax over its
  `K_sel = selector_top_k = 16` candidates, exactly 0 on the remaining `248,320 − 16 = 248,304` ids). **Sparse-q
  retention contract:** for every proposed position `i` the drafter MUST write and keep all 16 pairs
  `(cand_id_i[0..15] : uint32, q_prob_i[0..15] : float)` — the *same* FP32 probabilities used for the draw, summing to
  1 — mirroring Inkling's `write_cand_probs` contract (`dflash_drafter.cpp:4311-4329`, `scratch_cand_probs_`
  `[kMaxBlockRows × selector_top_k]` FP32). Passing `nullptr` for the candidate probabilities (as magneto's
  `qwen4_dflash.cpp:825` does with `out_cand_probs = nullptr`) is **forbidden** for `T > 0`: the mode then refuses
  `T > 0` with `ErrorCode::Unsupported` instead of approximating. This differs from M3 MTP, which materializes a dense
  `[V]` `q_j` from full draft logits (`qwen4_graph.cpp:2136-2155`); DFlash2 never materializes a dense `q`.
  Verify computes target `p_i` over the full vocabulary with the full sampling filter ([MC §9.6],
  `filter_sampling_logits`). Accept `d_i` iff `u < min(1, p_i(d_i) / q_i(d_i))`, where `q_i(d_i)` is looked up in the
  16 retained pairs (`d_i` is always one of them, so `q_i(d_i) > 0`). On the first reject: form the residual on the
  dense `p_i[0..V−1]` by scattering `p_i[cand_id_i[c]] ← max(0, p_i[cand_id_i[c]] − q_prob_i[c])` for `c = 0..15`
  (ids outside the support keep `p_i` unchanged, since `q = 0` there), renormalize `norm(max(0, p_i − q_i))` with the
  same fixed ascending-id reduction as the M3 MTP residual, and sample from it. If all `k` drafts are accepted, sample the bonus from
  `p_{k+1}`. Uniforms from Philox4x32-10 (`key = seed`, counter = (absolute position, draw purpose ∈ {accept, residual,
  bonus}, 0, 0)) — exactly unbiased (zero-bias Mode B) over the sparse-support `q`. The M3 MTP Mode B code is reused
  for accept/bonus/Philox; only its residual step gains the 16-entry scatter path (dense-`q` callers unchanged).

#### 2.4.6 FITQ without MTP

`recipe.mtp = "omit"` ⇒ `mtp_active() = false`. `--spec mtp` on a FITQ target resolves to `suffix+dflash2` if a
drafter is configured, else `off`, with one startup warning; never an error/crash. Optional **MTP sidecar**
(`--mtp-sidecar qwen4-35b-a3b-fp8.dynamo`): loads only `kTensorMtpModule` tensors (0.849 GiB wired) from the FP8 bundle;
parity is unaffected, so `== mtp` cells become testable on FITQ.

### 2.5 Tier-0 `SuffixAutomaton` cascade

Per slot: `cache::create_suffix_automaton(min_ngram = 6, confident_match = 24, max_copy_k = min(16, 7) = 7,
cooldown_steps = 16, stop_token_ids = {248046, 248044})` (`SpecConfig` defaults; `suffix_max_k` clamped to
`kMaxTokensPerStep − 1`). `ingest()` the prompt and every committed token. Per decode step (`B = 1`):

```
n_s = suffix.propose(buf, 7)                              // < 5 µs CPU, 0 GPU
if n_s ≥ suffix_take_min (default 2) or suffix.last_match_len() ≥ 24:
      drafts = buf[0..n_s)          tier = suffix          // DFlash2 draft pass skipped entirely
elif dflash2 available:  drafts = dflash2.propose(...)    tier = dflash2
elif mtp active:         drafts = mtp chain               tier = mtp
else: plain R = 1 step
verify (shared rows-exact R ≤ 8 path) → commit → suffix.record_outcome(n, j); dflash2.ingest(taps rows 0..j)
```

`last_match_len()` is a new `const` accessor on `SuffixAutomaton` (`include/dynamo/engine.hpp`, contract change); until
it lands the rule uses `n_s` only. DFlash2 ingest happens after **every** verify whichever tier drafted (taps come from
the target verify), so switching tiers never leaves holes. `T > 0`: a suffix draft is a point mass `q = δ_d` ⇒ accept
with prob `p(d)`; on reject sample from `norm(p − p(d)·δ_d)` (= `p` with `d` removed) — exact Mode B. Telemetry:
`vllm:spec_decode_num_drafts_total`, `…_num_draft_tokens_total`, `…_num_accepted_tokens_total`,
`…_num_accepted_tokens_per_pos` (all tiers), plus `dynamo_suffix_{draft_tokens,accepted}_total` (existing fields) and
`dynamo_dflash2_{draft_tokens,accepted}_total` — **all omitted when spec is off**.

New `SpecMode` values (`include/dynamo/types.hpp`, coordinator contract change; existing values unchanged):
`DFlash2 = 5`, `SuffixDFlash2 = 6`, `SuffixMtp = 7`, `NaxDraft16 = 8` (Phase D). CLI: `--spec
off|suffix|mtp|dflash2|suffix+dflash2|suffix+mtp`, `--draft-model <.fitq | safetensors dir | .dynamo>`.

### 2.6 Wired RAM & swap safety budget on `endor`

`endor`: 128 GiB unified, ~50 GiB standing services ⇒ **~78 GiB ceiling, zero swap tolerance** (the M5 run under
23.2 GB host swap pressure shows why, `STATE.md` 5C). Per-slot wired state budget `135 MiB`
(`ModelDefaults::per_slot_wired_state_bytes`; codec measured 128.90 MiB: GDN ping-pong 120 MiB + tape 5.8 MiB + conv +
PLE rings); DFlash2 ring 10.31 MiB/slot; shared tap buffer 40.2 MiB. `S_scr` = static scratch arena (measured by
`memory_report().scratch_bytes`, reported at the gate, unchanged across tiers).

| Line (GiB) | FP8 + MTP (M5) | FITQ-5.00 + DFlash2-FITQ-6.00 |
|---|---:|---:|
| Target weights (wired) | 36.119 (35.270 + 0.849 MTP) | 21.350 (`22,924,359,448 B`) |
| Drafter weights (wired) | — | 0.424 (`455,691,776 B`) |
| **Weights subtotal** | **36.119** | **21.775** (`23,380,051,224 B`) |
| Slot state, B = 1 | 0.132 | 0.142 (135 + 10.31 MiB) |
| Slot state, B = 16 | 2.109 | 2.270 |
| Tap buffer | — | 0.039 |
| **Wired, B = 16** | **38.23 + S_scr** | **24.08 + S_scr** |
| PLE (unwired page cache, max) | 19.074 (FP8) | 19.372 (`int8row`) |
| KV + QSA (unwired, demand-paged), 16 × 64K tok | 22.69 (incl. MTP KV) | 20.63 (21,120 B/tok) |
| **Total high-water, 16 × 64K** | **79.99 + S_scr (> 78: over ceiling)** | **64.08 + S_scr (≈ 13.9 GiB headroom)** |
| Single stream 1M ctx (wired B=1 + PLE + KV) | 36.25 + 19.07 + 22.69 = 78.01 | 21.96 + 19.37 + 20.63 = 61.96 |

Policy: the engine refuses a configuration whose `wired + PLE_max + KV_reserve > 78 GiB` on `endor` unless
`--allow-overcommit`; KV auto-sizing uses the remaining headroom. Wired bytes are verified by `residency_audit()`
(`ResidencyAudit`: `unwired_bytes_in_residency_sets == 0`, `bundle_unwired_buffers == 0`; FITQ adds
`boundary_pinned_bytes` from §2.2.4 to the audited wired total), and `iogpu.wired_limit_mb` is read at startup and
logged.

**`build_fp` salting** (appended to the existing BLAKE3 block, `qwen4_graph.cpp:2980-3009`; each salt only when active
so FP8 fingerprints stay bit-identical): `info.weight_tier` (now 1 for FITQ) and `model_fp` (FITQ-derived, §2.2.2)
already flow in; add `BundleContainer` (`"P6FC"` = `0x50364643` when `container == Fitq`), FITQ NAX prefill
(`"P6FN"` = `0x5036464E`, absent under `DYNAMO_NO_P6B_FITQ_NAX=1`), `plain8` u8-direct variant (`"P6FU"`), and — only if
drafter ring snapshots are enabled — drafter identity (`"P6DK"` + drafter `model_fp` + tap layers + tap mode).
`cfg.spec.mode` is already a field, so new `SpecMode` values change the fingerprint automatically.

<!-- END §2 -->

## 3. Section 3 — Phase C: Custom Metal 4 NAX-Native DynamoQ Quantization

### 3.0 Step C0 — BF16 source staging (prerequisite)

`Qwen/Qwen4-35B-A3B` (BF16) is **not cached anywhere on the fleet** (#104: `tatooine`, `spark1` 197G free, `spark2`
110G free, `endor` 410G free). Estimated size ≈ 114 GB (experts 32.2 G params + PLE 20.5 G params + dense ≈ 3.3 G params,
all BF16). C0 = `huggingface-cli download Qwen/Qwen4-35B-A3B` to **`tatooine:/data` (1.3T free)**, rsync to `spark1`
(calibration host, fits) and `endor` (packing host, fits); `spark2` cannot hold it. C0 records per-file SHA-256 in
`tools/eval/golden/qwen4/bf16-source.sha256` and asserts whether `mtp.*` is present (if absent, DynamoQ bundles carry
the FP8 MTP re-quantized from its dequantized values *only* for the drafter role, flagged `mtp_source = "fp8"` in JSON
meta; quality gates never use MTP). **Never double-quantize trunk weights from FP8.**

### 3.1 Strictly backward-compatible `.dynamo` v2 extensions (lane `format`)

#### 3.1.1 Enum additions (append-only; zero bytes)

```cpp
// include/dynamo/format.hpp — QuantKind (values 0..12 unchanged)
DynamoQ_WHT_Int8   = 13, // data I8  [N,K] two's complement; aux F16|BF16 group scales [N, K/G]; DynamoQMeta in reserved[40]
DynamoQ_WHT_Int4   = 14, // data I4_PACKED [N, K/2 B];         aux scales [N, K/G];          DynamoQMeta
DynamoQ_WHT_Int2   = 15, // data I2_PACKED [N, K/4 B];         aux scales [N, K/G];          DynamoQMeta
DynamoQ_Row_Int4   = 16, // gathered tables (PLE/embeddings): data I4_PACKED [R, d/2]; aux F16 scale [R]; no rotation
Fitq_Packed        = 17, // .fitq → .dynamo passthrough (§2.2.4): data = streams, aux = s_row‖out_signs; FitqMeta
Fitq_Plain8        = 18, // passthrough plain8
Fitq_Int8Row       = 19, // passthrough int8row
// include/dynamo/types.hpp — DType (values 0..13 unchanged)
I4_PACKED = 14,  // 2 elements / byte, LSB-first two's complement (#105-verified int4b_format order, §1.2)
I2_PACKED = 15,  // 4 elements / byte, LSB-first two's complement (#105-verified int2b_format order; metal4.1 TUs)
SIGN_BITS = 16,  // u32 words, bit (i & 31) of word i >> 5 set ⇔ σ_i = −1
// TensorLayoutFlags: bit 4 (free) 
kLayoutNaxNativePacked = 1u << 4, // row-major [N,K] packed exactly as matmul2d<bfloat, int{4,2}b> consumes from device
```

No new `TensorFlags` bit and no `DynamoHeader` byte is claimed (`v2_reserved` stays zero — `decode_bundle_header`
rejects non-zero, `bundle_header.cpp:80`). Bundle-level DynamoQ identity lives in the family-scoped `weight_tier`
(`qwen4::WeightTier::DynamoQ = 2`), a family-scoped `flags` bit (`kQw4FlagDynamoQ = 1u << 4`), and the JSON meta
(`"dynamo.bundle/v2"` → `"quant": {"scheme":"dynamoq-wht128-v1", "calib_sha256":…, "solver":…, "source":…}`).

#### 3.1.2 Per-tensor metadata overlay — `DynamoTensorDesc::reserved[40]` @ 216 (struct itself unchanged)

```cpp
#pragma pack(push, 1)
struct DynamoQMeta {             // overlay of DynamoTensorDesc::reserved[40]; READ ONLY when quant_kind ∈ [13, 16]
    uint32_t magic;              // +0  (216) 'DQM1' = 0x314D5144
    uint8_t  meta_version;       // +4  (220) 1
    uint8_t  bits;               // +5  (221) 8 | 4 | 2
    uint8_t  scale_dtype;        // +6  (222) DType::F16 (2) | DType::BF16 (1)
    uint8_t  rot_in_log2;        // +7  (223) 7 (WHT-128) | 8 (WHT-256) | 0 (none: Row_Int4)
    uint8_t  rot_out_log2;       // +8  (224) 0 in v1 (reserved for output rotation)
    uint8_t  sign_mode;          // +9  (225) 0 none | 1 SIGN_BITS tensor | 2 seeded generator
    uint8_t  pack_order;         // +10 (226) must be 0 = LSB-first (#105, §1.2); loader rejects ≠ 0 (reserved for future)
    uint8_t  flags;              // +11 (227) bit0 symmetric (must be 1), bit1 weight_has_1_over_b (§3.2), bit2 shared_act_rotation
    uint64_t sign_seed;          // +12 (228) sign_mode 2: σ_i = splitmix64(sign_seed + i)>>63 ? −1 : +1
    uint32_t sign_tensor_index;  // +20 (236) sign_mode 1: index into the tensor table; else 0xFFFFFFFF
    uint32_t act_group_id;       // +24 (240) consumers with equal id share one rotated activation (load-time dedup)
    float    calib_dkl;          // +28 (244) solver ΔKL21 estimate (diagnostic only, never read by kernels)
    uint8_t  reserved[8];        // +32 (248..255) must be 0
};
#pragma pack(pop)
static_assert(sizeof(DynamoQMeta) == 40, "DynamoQMeta must fill reserved[40] exactly");
static_assert(offsetof(DynamoTensorDesc, reserved) == 216, "overlay anchor frozen");
static_assert(offsetof(DynamoTensorDesc, reserved) + sizeof(DynamoQMeta) == sizeof(DynamoTensorDesc), "ends at 256");
static_assert(offsetof(DynamoQMeta, sign_seed) == 12 && offsetof(DynamoQMeta, reserved) == 32, "overlay layout");
inline DynamoQMeta dynamoq_meta(const DynamoTensorDesc& d) noexcept {   // memcpy, never reinterpret_cast
    DynamoQMeta m; std::memcpy(&m, d.reserved, sizeof m); return m;
}
```

`FitqMeta` (same overlay technique, magic `'FQM1'`, for quant kinds 17–19: `code`, `rot_in_log2`, `rot_out_log2`,
`unit` (f32), `sign_tensor_index`) makes the §2.2.4 repack lossless.

#### 3.1.3 Compatibility proof

1. `sizeof(DynamoHeader) == 4096` and `sizeof(DynamoTensorDesc) == 256` and every existing `offsetof` assert in
   `format.hpp:174-230` are untouched — **no struct is edited**; only enums gain values and a separate overlay type is
   added, so all existing `static_assert`s still compile unchanged.
2. Every existing v1 (`DYNAMO01`, Inkling) and v2 (Qwen4 FP8) bundle has `quant_kind ≤ 12`; the overlay is read **only**
   for `quant_kind ∈ [13, 19]`, so whatever bytes old packers left in `reserved[40]` are never interpreted ⇒ zero
   repacking, bit-identical load.
3. A pre-P6 binary opening a DynamoQ bundle sees an unknown `quant_kind`; Qwen4 weight resolution rejects unknown kinds
   with `ErrorCode::Unsupported` (never silent misinterpretation). The generic loader (`bundle_mmap.mm`) does not inspect
   `quant_kind` and needs no change. New loads validate `magic`, `meta_version == 1`, `reserved[8] == 0`,
   `bits ∈ {8,4,2}` consistent with `quant_kind`, `group_size ∈ {64, 128}` with `K % group_size == 0`,
   `pack_order == 0`, and `aux_bytes == N · (K/G) · 2`.
4. `tools/common/dynamo_format.py` gains the same enums + `pack_dynamoq_meta()` in the same commit (P1 golden-bytes
   test: Python-packed descriptor == C++ `memcpy` view).

#### 3.1.4 PLE options for DynamoQ bundles

(a) default: the source table is BF16 (never re-derived from the FP8 table), quantized to a fresh
**`DynamoQ_Row_Int4`** unwired table: per row `d = 128` values → 64 B `I4_PACKED` + 2 B fp16 scale
(`s_r = amax_r / 7`, `q = clamp(rne(e/s_r), −8, 7)`), `160,003,584 × 64 B = 10,240,229,376 B = 9.537 GiB` + scales
`320,007,168 B = 0.298 GiB` = **9.835 GiB** unwired (vs 19.074 FP8 / 19.372 FITQ). (b) quality fallback: `int8` row
(`Fitq_Int8Row`-compatible, 19.372 GiB). The solver (§3.3) decides by measured ΔKL21; both stay unwired, second fd.

### 3.2 Math: WHT-128 incoherence with deterministic ±1 signs

For each quantized linear `y = W x`, `W ∈ ℝ^{N×K}`, block `b = 128` (= group `G`, = NAX `tilek` multiple), sign vector
`σ` (per layer & activation group, `sign_mode = 2`, seed recorded):

```
W x = W D_σ (H_b^⊕ H_b^⊕ / b) D_σ x = (W D_σ H_b^⊕ / b) · (H_b^⊕ D_σ x)
W'' = W D_σ H_b^⊕ / b          (offline, FP64, then quantized per group)
x̃   = H_b^⊕ (σ ⊙ x)            (online, UNNORMALIZED: only ± adds, no 1/√b — flags.bit1 = 1)
```

Equivalent to the normalized form `W' = W D_σ Ĥ_b`, `x' = Ĥ_b D_σ x`, but avoids the irrational `1/√128` entirely
(exact power-of-two bookkeeping; `x̃` is `√128 ×` larger, harmless in FP32/BF16). **Folding into a preceding RMSNorm is not
available for Qwen4**: every quantized input (`x_in` = HC read mean of `M_s ⊙ N_s`, `h = silu(g)⊙u`,
`a = o ⊙ sigmoid(gate)`, `y = RMSNormGated(o, z)`) is produced by an elementwise nonlinearity, and `D_g Ĥ ≠ Ĥ D_g` for a
per-channel gain `g`; so `x̃` is always computed online — once per `act_group_id` (`in_proj_qkv`+`in_proj_z`; all routed
experts' `gate_up` + shared expert of a layer) in registers (WHT-128 = one simdgroup, zero barriers, §1.3; measured
`1.22 µs` at `M = 1` and `40.09 µs` at `M = 2048`, §1.3.3 — threadgroup-memory variants are forbidden, C3).

Quantization (symmetric two's complement, per row `n`, group `g` of 128 rotated columns):
`s_{n,g} = α_{n,g} · max_{k∈g} |W''_{n,k}| / (2^{b−1} − 1)` with clip `α ∈ {1.00, 0.98, …, 0.80}` chosen by the solver
(H-weighted error), stored fp16 (finite, non-zero, `≥ 2^-24`, else BF16); `q = clamp(rne(W''/s), −2^{b−1}, 2^{b−1}−1)`:
INT8 −128..127, INT4 −8..7, INT2 −2..1 (INT2 uses `s = α·amax/1.5` with levels `{−2,−1,0,1}·s` shifted by the GPTQ
compensation, symmetric-in-expectation; `flags.bit0` stays 1 = no zero-point tensor). `G = 128` default; `G = 64` allowed
for INT2 (`group_size` field), still `b = 128` rotation.

Kernel arithmetic:
- **Decode GEMV (STRICT, rows-exact):** `acc_{r,n,g} = Σ_{k∈g} fma(float(q_{n,k}), x̃_{r,k}, ·)` in fixed lane order;
  `y_{r,n} = Σ_{g ascending} acc_{r,n,g} · float(s_{n,g})` then `rA`. `x̃` kept **FP32** (no BF16 rounding of the rotated
  activation on the decode path).
- **Prefill NAX (FAST):** `A = rA(x̃)` (BF16 tile, rotation fused into A-staging), `B = W_q` straight from device
  (`int8_t` / `int4b` / `int2b`, N-OP-2/4/6, `kLayoutNaxNativePacked`), `tilek = G`; per K-chunk the FP32
  `cooperative_tensor` partial is multiplied by `s[n, g]` (per destination column `n`) and accumulated in FP32; epilogue
  modes reuse `NaxDenseMode`. No `half` cast anywhere ⇒ no `65504` hazard. `int2b` consumers live in the separate
  `-std=metal4.1` TU (§1.5 C6). Measured at `M = 2048`: `bf_i4` / `bf_i2` run at BF16 speed (`[2048→2048]` 275.8 /
  277.8 µs vs `bf_bf` 277.8 µs; §1.4.2 reading 1) — DynamoQ prefill pays only the rotation, never a dequant pass.
- **Prefill NAX A8 (FAST, opt-in, §1.6):** the fused register WHT-128 emits `int8 + s_x[m, ⌊k/128⌋]` and the GEMM runs
  `int8 × {int8, int4b, int2b} → int32` with `tilek = G` (`G ∈ {64, 128}` ≤ 128, so each chunk has one `s_x` and one
  `s[n, g]`); epilogue `y += s_x[m, ⌊g·G/128⌋] · s[n, g] · float(acc32_g)`, `g` ascending. Measured 1.75–1.91× the
  matching BF16-activation GEMM at `M = 2048` (`[2048→2048]`: `i8_i4` 157.5 vs `bf_i4` 275.8 µs; `i8_i8` 144.3 vs
  `bf_i8` 275.4 µs). Lossy ⇒ gated by a separate G2 run (§1.6 rule 3) and salted `"P6A8"`.

### 3.3 Offline calibration & mixed-precision solver (`tools/packers/qwen4/dynamoq/`)

| File | Role |
|---|---|
| `calib_corpus.py` | curated corpus: code, math (GSM8K/MATH train splits only), reasoning traces, long-context (8K–64K), multilingual, chat/tool-use; 8M tokens default, fixed shuffle seed; SHA-256 manifest |
| `capture_hessians.py` | BF16 eager forward (HF `modeling_qwen4_moe.py`) on `spark1`; per linear `H = XᵀX + λI`, `λ = 0.01 · mean(diag H)`, accumulated in FP64, **in rotated space** `H̃ = Σ x̃ x̃ᵀ = H_b^⊕ D_σ H D_σ H_b^⊕` (computed directly from `x̃`); routed experts: per-expert `H_e` from routed tokens, blended `H_e ← (n_e H_e + τ H_pool)/(n_e + τ)` with `τ = 4096` for cold experts |
| `gptq_ldlq.py` | block LDLQ/GPTQ (block 128 = group = WHT block) sequential column compensation in rotated space; per-group clip search |
| `allocate.py` | greedy Pareto allocator: candidates per tensor `{BF16, WHT-INT8, WHT-INT4, WHT-INT2 (cold experts only)}`; cost = bytes; benefit = ΔKL21 measured by **per-tensor sensitivity probes** (quantize one tensor group, teacher-forced KL21 on a 256-prompt dev split); exact knapsack over groups (ILP via `scipy.optimize.milp` when ≤ 10⁴ groups, else greedy by ΔKL/Δbyte); budget target `B_w` |
| `pack_dynamoq.py` | writes `.dynamo` v2 (`weight_tier = 2`, `DynamoQMeta`, `kLayoutNaxNativePacked`, unwired PLE) via `tools/common/dynamo_format.py` |

Hard precision floor (never quantized, kept BF16/FP32 as in [MC §1.2]): all norms (`(1+w)` FP32 rule intact), router
`mlp.gate`, `shared_expert_gate`, all HC weights (`hc_norm`, `input_mix_weight_{down,up}`, `block_inject_weight`, mixer),
GDN `in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`, `linear_attn.norm`, attention `k_proj`/`v_proj`, QSA indexer, PLE
`key/value_proj` + norms + conv, embeddings (BF16 gather). Priority to higher bits: shared expert, `q_proj`/`o_proj`,
hot experts (top-25% by routed-token frequency on the corpus), `lm_head` (WHT-INT8 default).

**Reference allocation** (used for budgeting; the solver output replaces it):

| Group | Params | Format | Bytes |
|---|---:|---|---:|
| Routed experts (40 × 256 × 3,145,728) | 32,212,254,720 | WHT-INT4-g128 | 16,609,443,840 |
| GDN `qkv`/`z`/`out_proj` | 1,006,632,960 | WHT-INT8-g128 | 1,022,361,600 |
| GDN small (`a`,`b`,conv,`A_log`,`dt_bias`,norm) | — | BF16 | 9,841,920 |
| Attn `q_proj`/`o_proj` | 251,658,240 | WHT-INT8-g128 | 255,590,400 |
| Attn `k`/`v`, indexer, norms | — | BF16 | 68,172,800 |
| Shared experts | 125,829,120 | WHT-INT8-g128 | 127,795,200 |
| Router + shared gate | — | BF16 | 42,106,880 |
| Hyper-connections | — | BF16 | 686,047,232 |
| `embed_tokens` | — | BF16 | 1,017,118,720 |
| `lm_head` | 508,559,360 | WHT-INT8-g128 | 516,505,600 |
| PLE dense | — | BF16 | 42,058,010 |
| **Wired trunk** | | | **20,397,042,202 (18.996 GiB)** |
| MTP (if C0 finds `mtp.*`): experts INT4 + BF16 rest | | | ≈ 521,872,896 (0.486 GiB) |
| PLE (unwired) | | `DynamoQ_Row_Int4` | 10,560,236,544 (9.835 GiB) |

Expected decode weight traffic/token ≈ `0.55 ×` FP8 (experts dominate: 8 × 3,145,728 × 4.125/8 B per layer).

### 3.4 Metal 4 kernels

| File | Mode | Kernels | Notes |
|---|---|---|---|
| `shaders/common/dyn_dq.h` | header | `dq_unpack4/2` (LSB-first two's complement, `pack_order == 0` only), group-scale helpers | |
| `shaders/common/dyn_dq_rot.metal` | STRICT | `dyn_dq_wht128_rows` (FP32 `x̃ [R,K]` from BF16 `x`, unnormalized; register/simd-shuffle) | decode/verify |
| `shaders/common/dyn_dq_gemv.metal` | STRICT | `dyn_dq_gemv_i8`, `dyn_dq_gemv_i4`, `dyn_dq_gemv_i2` (`R = 1..8`; SIMT crumb unpack, no `int2b` type ⇒ metal4.0) | `exact_rows = true`: row `t` == `R = 1` at `pos0 + t` |
| `shaders/common/dyn_dq_gemm_nax.metal` | FAST | `dyn_dq_gemm_nax_{i8,i4}` (`bfloat × {int8_t, int4b} → float`) | metal4.0; WHT-128 fused in A-staging |
| `shaders/common/dyn_dq_gemm_nax_i2.metal` | FAST | `dyn_dq_gemm_nax_i2` (`bfloat × int2b → float`), `dyn_dq_gemm_nax_a8_i2` | **`-std=metal4.1`** via `DYNAMO_METAL_STD_41_SOURCES`; body under `#if defined(__HAVE_INT2B_FORMAT_TYPE__)` |
| `shaders/common/dyn_dq_gemm_nax_a8.metal` | FAST | `dyn_dq_wht{128,256}_i8s_prefill` (register WHT → `int8 + s_x`), `dyn_dq_gemm_nax_a8_{i8,i4}` (`int8 × {int8, int4b} → int32`) | opt-in A8 (§1.6), metal4.0 |
| `shaders/qwen4/qw4_dq_moe.metal` | STRICT | `qw4_dq_moe_gate_up_{i4,i2,i8}`, `qw4_dq_moe_down_{…}` | rows-exact union buckets keyed by `bits` (mixed per expert), ascending-expert FP32 combine, HcWrite |
| `shaders/qwen4/qw4_dq_moe_prefill_nax.metal` | FAST | grouped expert GEMM per bit-width bucket | SwiGLU + `down` input WHT-128 fused (4 blocks of 128 over `I = 512`) |
| `shaders/common/dyn_dq_row_gather.metal` | STRICT | `dyn_dq_row_i4_gather` (PLE/embeddings) | `rA(q · f16(s_r))` exact single rounding |

GEMV signature (STRICT):

```metal
struct DqGemvParams { uint N, K, G, R, x_stride, y_stride, split_k, mode; };
kernel void dyn_dq_gemv_i4(device const uchar*  w     [[buffer(0)]],  // I4_PACKED [N, K/2]
                           device const half*   s     [[buffer(1)]],  // [N, K/G] (or bfloat via function constant)
                           device const float*  xt    [[buffer(2)]],  // x̃ FP32 [R, x_stride]
                           device bfloat*       y     [[buffer(3)]],
                           device float*        part  [[buffer(4)]],
                           constant DqGemvParams& p   [[buffer(5)]], …);
```

Rows-exact rules identical to §2.3.2 (fixed split-K from shape only, `R` innermost, fixed `simd_shuffle_xor` tree, group
order ascending, `fma` explicit).

### 3.5 Rollback flags

`DYNAMO_NO_P6C_DQ_NAX=1` (prefill through STRICT GEMV/row-chunked path), `DYNAMO_NO_P6C_DQ_FUSED_WHT=1` (standalone
`dyn_dq_wht128_rows` pre-pass for prefill), `DYNAMO_NO_P6C_DQ_SHARED_ROT=1` (no `act_group_id` dedup), each salted into
`build_fp` when it changes prompt numerics (`"P6QN"`, `"P6QW"`); tier salt via `weight_tier = 2` + `"P6DQ"` =
`0x50364451`. The A8 prefill route is opt-**in** (`DYNAMO_P6_A8_PREFILL=1`, default off, §1.6) and salted `"P6A8"` =
`0x50364138` whenever enabled (FITQ and DynamoQ alike). `DYNAMO_NO_P6C_DQ_I2_NAX=1` routes `int2b` prefill through the
STRICT GEMV path (for toolchains without metal4.1); it changes prompt numerics and is salted under `"P6QN"`.

### 3.6 Verification gates (G0–G2)

- **G0 (`ctest`, `test_kernels_common` + `test_qwen4_kernels`):** every kernel vs FP64 oracle on the *dequantized*
  weights (`rel_l2 ≤ 2e-3`, `max_abs ≤ 1.5e-2·max(1,|ref|)`); integer unpack **exact** vs an INT64 CPU oracle; WHT
  bitwise vs CPU (0 ULP STRICT); `R = 1..8` rows-exact 0-bit; `B = 1..16` batched == `B = 1`; Δc epilogue vs exact.
- **G1:** `3×` `golden-dump` per tier (FP8 / FITQ / DynamoQ) 100% bit-identical; `T = 0` `off == suffix == dflash2 ==
  suffix+dflash2 == mtp` (MTP where present) 0-bit; `qwen4_tiny` DynamoQ fixture; chunk-grid resume bitwise; Inkling
  `golden-dump` 0-bit vs previous commit.
- **G2 (reference = HF eager on the C0 BF16 source, unquantized experts):**
  - `long_architecture`: mean **`KL21 ≤ 0.025`**, `top1 ≥ 91%`, `nonfinite = 0` (FP8 measured 0.016–0.024 vs its own
    reference, `STATE.md`).
  - `short`: `KL21 ≤ 0.213097` (re-baselined G2) **and** `≤ KL21_FP8,short + 0.030` with both measured in the same
    gate run against the same BF16-source reference; `conf_miss ≤ 2/312`.
  - FITQ (Phase B) uses the same suite as **report + soft gate**: `long ≤ 0.050`, `short ≤ 0.213097`.
  - `localeval quality GSM8K-25 ≥ 96%` (24/25), `localeval speed` with `macmon`: decode `≥ 1.3×` FP8 at 1K/4K
    `--spec off`, prefill `≥ 0.9×` FP8 at 4K (cool-chassis protocol, `AGENTS.md` §6).

<!-- END §3 -->

## 4. Section 4 — Phase D: Custom NAX-Draft-16 Hardware-Aligned Drafter

### 4.1 Why `BM = 16`

NAX `matmul2d` micro-tiles are 16 rows (all dynamo NAX kernels use `M ∈ {16, 32, 64}` descriptors). DFlash2's block of
8 rows runs every drafter GEMM at **8/16 = 50% M-occupancy**, and its 5-layer forward is latency-bound, not
bandwidth-bound (434.58 MiB FITQ weights ≈ 0.74 ms floor at 614 GB/s, paid per proposal). NAX-Draft-16 sizes the block
to **exactly one `M = 16` tile wave** (1 anchor + 15 masks / tree nodes), is **dense** (no MoE routing, no bucketing
bubble, no per-expert indirect dispatch), and keeps weights at WHT-INT4 so the per-proposal byte floor drops ≥ 3.5×.
Target-side verify stays STRICT SIMT (rows-exact) where cost is weight bytes: dense layers amortize perfectly over
`R`, routed experts do not (`U(R)` distinct experts per layer: `≤ 8R`, i.e. `≤ 64` at `R = 8`, `≤ 128` at `R = 16`).
Adoption rule: NAX-Draft-16 (with `R = 12..16` tree verify) ships only if `localeval speed` decode `≥ 1.10×`
`suffix+dflash2` at 1K/4K/32K and `c = 1`, with identical `T = 0` output.

### 4.2 Architecture (`qwen4::NaxDraft16Config`)

| Item | Value | Params |
|---|---|---:|
| Layers | 4 dense, causal within block, sliding window 2048 over committed context | |
| Hidden / heads | `H = 2048`, 16 q / 2 kv × 128, plain-`w` RMSNorm, per-head `q_norm`/`k_norm`, NeoX RoPE `θ = 1e7` | |
| Per layer | `q 2048²`, `k,v 2×2048×256`, `o 2048²`, SwiGLU `I = 5632` (`3 × 2048 × 5632`) | 44,040,192 |
| 4 layers | | 176,160,768 |
| Fusion `fc` | `[2048 ← 18,432]` (5 AttnNext taps × 2048 + pre-mixer `X_39` 4 × 2048) | 37,748,736 |
| Shortlist Q4 head | `V_s = 65,536` (or 32,768) × 2048, WHT-INT4-g128 | 134,217,728 |
| **Body total (excl. head)** | WHT-INT4-g128 → `213,909,504 × 4.125/8 = 110,297,088 B` (105.2 MiB) | 213,909,504 |
| Head bytes | 65,536 rows: 69,206,016 B (66.0 MiB); 32,768 rows: 34,603,008 B | |

Every GEMM has `M = 16`, `K ∈ {2048, 5632, 18432}` (all `% 128 == 0`), `N ∈ {256, 2048, 5632·2, 65536}`; WHT-128
activation rotation fused into A-staging (§3.2); epilogues FP32.

### 4.3 Multi-tap GDN + full-attention feature fusion

Features at committed position `t` (all causal in `t` ⇒ no future-token leakage):
`f_t = [AttnNext_{19}(t), AttnNext_{23}(t), AttnNext_{27}(t), AttnNext_{31}(t), AttnNext_{35}(t), X_39(t)_{s=0..3}]`.
The five `AttnNext` taps (§2.4.3) are the collapsed residuals after the five **full-attention/QSA** layers (each read
through the following **GDN** layer's HC mixer, so they mix long-range attention with the recurrent stream view); `X_39`
is the 4-stream pre-mixer residual (the MTP input, [MC §8.3]) and preserves per-stream Hyper-Connection information that
the collapsed taps lose. Normalization before `fc`: grouped RMS per 2048-chunk, no learned gain
(`f̂ = f · rsqrt(mean(f_chunk²) + 1e-6)`), then `fc` (WHT-INT4) → `hidden_norm`. Context ingest writes per-layer K/V
for committed positions only; the block rows (anchor + masks / tree nodes) never see taps of positions `≥ P_a`.

### 4.4 `R = 12..16` tree verify with parent-index commit-by-replay

#### 4.4.1 Limits & scope

`qwen4::kMaxTreeRows = 16` (family-internal, mirroring Inkling's `R = 12` exception); `types.hpp`
`kMaxTokensPerStep = 8` is unchanged, and `AGENTS.md` §4's exception list gains "Qwen4 `R ≤ 16` tree verify" (coordinator
amendment). Tree plan (POD, like `DFlashTreePlan`): `token[16]`, `parent[16]` (−1 = root/anchor), `depth[16]`,
`ancestor_mask[16]` (bit `j` set ⇔ `j ∈ anc(i) ∪ {i}`), DFS-preorder node indices, `≤ 3` branch points, depth `≤ 15`.

#### 4.4.2 Per-node semantics (verify pass over `R` nodes)

- Position / RoPE: `pos(i) = P + depth(i)`; mRoPE-64 uses `pos(i)` ([MC §6.2]).
- Full attention + QSA: node `i` attends `committed[0..P) ∪ anc(i) ∪ {i}` (tree causal mask). Its QSA candidate set
  uses committed groups plus **per-path virtual groups**: any group completed inside the tree along `anc(i)`
  (`(pos+1) % 4 == 0`) is pooled from the raw `k` of that path's 4 rows (the existing 4-row tail mechanism, evaluated per
  path) — at most `⌊16/4⌋ = 4` per path; the dense regime (`pos ≤ 2050`) needs no change.
- KV: node rows are written to the verify scratch region indexed by node id; commit compacts the accepted chain into
  positions `P..P+K_acc` (≤ 15 rows × 10 layers × 2 KiB).
- PLE n-gram ids: `(tok(i), tok(parent(i)), tok(parent²(i)))` along the ancestor walk, falling back to the committed
  context for `depth < 2`; PLE short-conv (dilation 3: lags 0, 3, 6, 9) and GDN conv (`K = 4`) inputs are read along
  `parent^m(i)`, falling back to the committed conv rings.
- MoE: union-bucketed rows-exact routing for `R ≤ 16` (the `B ≤ 16` batched-decode union already exists).

#### 4.4.3 GDN recurrent tree kernel — in-kernel ancestor re-replay (no per-node state copies)

One threadgroup per `(layer, v_head, 32-col slice)` holds its `S` slice (`128 × 32 × 4 B = 16 KiB`) in registers; TG
memory ≤ 2 KiB (`k̂`/`q̂` broadcast). Nodes are processed in DFS preorder:

```
S ← gdn_state[c] slice; prev ← root
for i in preorder(1..R−1):                       // node 0 = anchor (root)
    if parent(i) ≠ prev:                         // branch switch
        S ← gdn_state[c] slice                   // device reload (16 KiB)
        for a in path(root → parent(i)): S ← update(S, tape[a])   // state-only replay, identical FMA chain
    S ← update(S, inputs(i)); o_i ← Sᵀ q̂_i;  tape[i] ← (k_i, v_i, g_i, β_i, mixed_qkv_i)
    if i is the trunk leaf: write S → gdn_state[1−c] slice
    prev ← i
```

- Cost: `Σ_{branch switches} (depth(parent(i)) + 1)` extra state updates in registers (`≤ 3 × 15`), zero device copies,
  zero stacks. Tape holds **all** `R − 1` nodes: `15 × 30 × 28,928 B = 13,017,600 B` (12.41 MiB/slot, vs 5.8 MiB at
  `R = 8`), wired.
- **Commit (accepted chain `root = c_0 → c_1 → … → c_K`, `1 ≤ K_acc ≤ depth`):** if the chain equals the whole trunk,
  `c ← 1 − c` (pure flip); else `gdn_state[1−c] ← replay(gdn_state[c], tape[c_0..c_K])`, flip — exactly
  [MC §4.4.1] with tape indices taken from `parent[]`, not row order. Conv/PLE rings take the chain's tail rows.
- Rows-exactness (G0/G1): for every node `i`, `o_i` is bit-identical to `R = 1` sequential decode along
  `root → i` (same update code, same inputs, same order); committed state bit-identical to `K_acc + 1` sequential steps.

#### 4.4.4 `T = 0` and `T > 0`

`T = 0`: walk from the root, at each node follow the child equal to the target argmax (ties → lowest id); emit the
accepted chain + bonus ⇒ identical to spec off (0-bit). `T > 0` (multi-branch recursive rejection sampling, unbiased):
children `c_1..c_m` of node `u` were drafted by sampling **without replacement** from `q_u`
(`q^{(j+1)} = norm(q^{(j)}` with `c_j` removed`)`); `p_res ← p_u`; for `j = 1..m`: accept `c_j` with prob
`min(1, p_res(c_j)/q^{(j)}(c_j))` and descend; else `p_res ← norm(max(0, p_res − q^{(j)}))`. If none accepted, sample
from `p_res` and stop. Philox4x32-10 counter = (absolute position, node id, purpose).

### 4.5 WHT-INT4 QAT & `32K–64K` shortlist `Q4` draft head

- Shortlist: top-`V_s` tokens by frequency over the calibration + distillation corpus (`V_s = 65,536` default, `32,768`
  ablation), always including all 33 specials used in chat (`248044..248076`); stored as `U32 [V_s]` LUT
  (`shortlist_id → vocab_id`, 256 KiB) + `DynamoQ_WHT_Int4` head `[V_s, 2048]`. Draft argmax/top-k operate on shortlist
  ids and are mapped through the LUT **before** any verify/accept logic, so the target always sees full-vocab ids.
  Tokens outside the shortlist are never drafted (acceptance cost only; `T = 0` parity unaffected). `T > 0`: `q` is
  defined over the shortlist (zero mass elsewhere), which Mode B handles exactly.
- QAT: final 25% of steps; weights in rotated space `W'' = W D_σ H_128/128` (fixed seeds, recorded in `DynamoQMeta`),
  LSQ-learned group scales (fp16-rounded in forward), straight-through estimator on `rne`, INT4 range −8..7; activations
  stay BF16 (matching `bfloat × int4b`); exported weights must reproduce the QAT forward exactly in the G0 oracle.

### 4.6 `spark1 + spark2` training & distillation pipeline (`tools/train/nax_draft16/`)

| Stage | Host | Work | Estimate |
|---|---|---|---|
| D0 data | `spark1` | tokenized mixture (code/math/reasoning/chat/long-ctx/multilingual), 1.0 B tokens, 4K–8K sequences | `[ESTIMATE @p6a-spark-budget S-1]` 3 h |
| D1 teacher | `spark1` (GB10, 128 GB unified) | HF eager Qwen4 on the FP8 checkpoint (60.16 GB resident incl. FP8 PLE; experts dequantized per block on the fly — the G2 reference math); the ≈ 114 GB BF16 source does not fit beside activations; emits per token `f_t` (18,432 BF16 = 36 KiB) + top-64 logits (384 B) | 2·3e9·1e9 = 6e18 FLOP ⇒ `[ESTIMATE @p6a-spark-budget S-2]` ≈ 33 h at 50 TFLOP/s effective |
| D2 transport | ConnectX link `spark1 → spark2` | online stream ≈ 8K tok/s × 36.4 KiB ≈ 0.3 GB/s; 32 GiB RAM ring buffer (≈ 15 min) on `spark2` (110 GB disk free ⇒ no offline tap store: 1 B tokens × 36.4 KiB ≈ 37 TB) | `[ESTIMATE @p6a-spark-budget S-3]` |
| D3 student | `spark2` | 214 M-param body + head, block-16 masked training (4 anchors/seq), BF16 AdamW, then QAT | 6·0.35e9·1e9·4 ≈ 8.4e18 FLOP ⇒ `[ESTIMATE @p6a-spark-budget S-4]` ≈ 47 h |
| D4 target adapt | `endor` → `spark2` | 50 M tokens of taps dumped from the **deployed** dynamo target (`dynamo-bench --mode tap-dump`, FITQ/DynamoQ) for a short fine-tune | `[ESTIMATE @p6a-spark-budget S-5]` 4 h |
| D5 pack + gate | `endor` | `.dynamo` v2 drafter bundle; G0/G1 + acceptance + `localeval speed` | `[ESTIMATE @p6a-spark-budget S-6]` 2 h |

Loss per block position `d = 1..15` (weight `γ^{d−1}`, `γ = 0.9`):
`L = KL(p_T^{top-64, renorm on shortlist} ‖ q_θ) + λ_acc · (1 − Σ_v min(p_T(v), q_θ(v)))`, `λ_acc = 0.5` (the second term
is exactly 1 − expected single-step acceptance under Mode B). Packing: `.dynamo` v2, `model_family = Qwen4`,
`weight_tier = DynamoQ`, family flag `kQw4FlagDrafterBundle = 1u << 5`, JSON
`"drafter": {"kind":"nax-draft-16","target_config_sha256":"14f1a743…b1ba","taps":[19,23,27,31,35],"tap_mode":"attn_next",
"pre_mixer":true,"block":16,"shortlist":65536}`; loaded through the same `Qw4TapSource`/`Qw4EmbedView` interfaces as
DFlash2 (`SpecMode::NaxDraft16`, rollback `DYNAMO_NO_P6D_TREE16=1` → linear `R ≤ 8` verify of the trunk only).

<!-- END §4 -->

## 5. Section 5 — File-Disjoint Swarm Lane Plan & Property-Test Matrix

### 5.1 Contract commit (coordinator only, lands first, no behaviour change)

One commit on `main` with a contract-change note (`AGENTS.md` §3) touching only: `include/dynamo/types.hpp`
(`SpecMode` 5–8, `DType` 14–16), `include/dynamo/format.hpp` (`QuantKind` 13–19, `kLayoutNaxNativePacked`,
`DynamoQMeta`/`FitqMeta` overlays + `static_assert`s, `BundleContainer`, `BundleInfo::container`,
`FitqTensorInfo`), `include/dynamo/kernels.hpp` (FITQ/DynamoQ arg PODs + entry points, stubs returning `Unsupported`),
`include/dynamo/engine.hpp` (`SuffixAutomaton::last_match_len()` default `0`), `CMakeLists.txt`/`cmake/` (new test
executables registered: `test_format_fitq`, `test_kernels_fitq`, `test_qwen4_dflash`, `test_qwen4_dynamoq`; plus the
**metal4.1 opt-in**: a `DYNAMO_METAL_STD_41_SOURCES` list in `cmake/Metal4.cmake` compiling only the listed `*_i2*.metal`
files with `-std=metal4.1 -ffast-math -Wall -Wextra -Werror` (STRICT/FAST still chosen by the `(nax|prefill|screen)`
name rule; the list starts empty), and the `AGENTS.md` amendments R7 (`uint8/uint4b/uint2b` operand rule; `int2b`
requires a metal4.1 TU, #105) and R9 (`R ≤ 16` Qwen4 tree exception, Phase D only). Gate: full build 0 warnings, `ctest`
unchanged-pass, Inkling `golden-dump` 0-bit, and `metallib` bytes for every existing TU unchanged (the opt-in is inert
until a file is listed).

### 5.2 Lanes (file-disjoint; worktrees `.worktrees/p6b-*`, `.worktrees/p6c-*`)

**Phase B**

| Lane | Module (`AGENTS.md` §3) | Owns (new/edited files) | Depends on | Rollback flags |
|---|---|---|---|---|
| `p6b-format` | `format` | `src/format/fitq_container.{hpp,cpp}`, `src/format/fitq_codes.hpp`, `src/format/fitq_mmap.mm`, `src/format/bundle_open.cpp`, `tools/common/fitq_format.py`, `tests/test_format.cpp`, `tests/test_format_fitq.cpp` | contract | — (container is opt-in by file) |
| `p6b-kernels` | `kernels-common` | `shaders/common/dyn_fitq.h`, `dyn_wht.h`, `dyn_fitq_{rot,gemv,moe,gather}.metal`, `dyn_fitq_gemm_nax.metal`, `dyn_fitq_moe_prefill_nax.metal`, `dyn_fitq_rot_prefill.metal`, `dyn_nax_probe.metal` (port of the #105 harness: 8-bit/4-bit families, metal4.0) + `dyn_nax_probe_i2.metal` (2-bit families, metal4.1 list), `src/kernels/fitq_kernels.{hpp,mm}`, `tests/test_kernels_common.mm`, `tests/test_kernels_fitq.mm` | contract | `DYNAMO_NO_P6B_FITQ_NAX=1`, `DYNAMO_NO_P6B_FITQ_U8DIRECT=1` |
| `p6b-cache` | `cache` | `src/cache/suffix_automaton.{hpp,cpp}` (`last_match_len`, per-slot reuse, stop ids), `tests/test_cache.cpp` (Test 13: cascade traces) | contract | `DYNAMO_NO_P6B_SUFFIX=1` |
| `p6b-registry` | `registry` + `server` | `src/models/registry.cpp` (container sniff, `model_type` map, drafter pairing), `src/server/` + `src/main_serve.cpp` (`--spec …`, `--draft-model`, `--mtp-sidecar`, `--verify-fitq-payload`, metrics) | format | — |
| `p6b-qwen4` | `model-qwen4` | `src/models/qwen4/qwen4_weights_fitq.mm`, `qwen4_dflash.{hpp,cpp}`, `qwen4_spec_cascade.{hpp,cpp}`, `qwen4_graph.cpp`, `qwen4_constants.hpp` (`WeightTier`, flags, salts), `shaders/qwen4/qw4_df_*.metal`, `qw4_df_attn_prefill_nax.metal`, tap-store variants in `qw4_norm_hc.metal`, `tools/packers/qwen4/fitq_to_dynamo.py`, `tests/qwen4/` | format, kernels, cache | `DYNAMO_NO_P6B_DFLASH2=1`, `DYNAMO_NO_P6B_DF_WARM=1`, `DYNAMO_NO_P6B_TAP_FUSE=1` |
| `p6b-bench` | `bench-eval` | `src/main_bench.cpp` (`--mode nax-probe|nax-bench|tap-dump`, `--spec` values), `tools/eval/` (DFlash2 reference fixture, FITQ G2 runner), `scripts/` | all | — |

**Phase C**

| Lane | Module | Owns | Depends on | Rollback flags |
|---|---|---|---|---|
| `p6c-format` | `format` | `DynamoQMeta` validation in `src/format/bundle_mmap.mm`-adjacent `src/format/dynamoq_meta.cpp`, `tools/common/dynamo_format.py`, `tests/test_format.cpp` | contract | — |
| `p6c-kernels` | `kernels-common` | `shaders/common/dyn_dq.h`, `dyn_dq_{rot,gemv,row_gather}.metal`, `dyn_dq_gemm_nax.metal`, `dyn_dq_gemm_nax_i2.metal` (metal4.1 list), `dyn_dq_gemm_nax_a8.metal`, `src/kernels/dq_kernels.{hpp,mm}`, `tests/test_kernels_common.mm` | contract (incl. metal4.1 opt-in), p6b-kernels (`dyn_wht.h`, `dyn_nax_probe*`) | `DYNAMO_NO_P6C_DQ_NAX=1`, `DYNAMO_NO_P6C_DQ_FUSED_WHT=1`, `DYNAMO_NO_P6C_DQ_I2_NAX=1`; A8 is opt-in `DYNAMO_P6_A8_PREFILL=1` |
| `p6c-qwen4` | `model-qwen4` | `src/models/qwen4/qwen4_weights_dq.mm`, `qwen4_graph.cpp`, `shaders/qwen4/qw4_dq_moe.metal`, `qw4_dq_moe_prefill_nax.metal`, `tools/packers/qwen4/dynamoq/*`, `tests/qwen4/` | p6c-format, p6c-kernels | `DYNAMO_NO_P6C_DQ_SHARED_ROT=1` |
| `p6c-bench` | `bench-eval` | `tools/eval/` (BF16-source reference fixtures, G2 suite), `scripts/`, README/benchmarks chart (post-phase) | all | — |

Phase D reuses the Phase C lanes plus `tools/train/nax_draft16/` (owned by `p6d-train`, offline only).

**Merge order:** contract → {`p6b-format`, `p6b-kernels`, `p6b-cache`} (parallel, 0 conflicts by construction) →
`p6b-registry` → `p6b-qwen4` → `p6b-bench` → Phase B gate (§3.6 G0–G2 incl. Inkling `golden-dump`, 35B FITQ G1/G2,
`localeval` + `macmon`) → contract delta for C (if any) → {`p6c-format`, `p6c-kernels`} → `p6c-qwen4` → `p6c-bench` →
Phase C gate. `qwen4_graph.cpp` is touched by exactly one lane per phase. Every flag above is salted into `build_fp`
when it alters prompt-pass numerics (§2.6, §3.5) and is deleted only after one release (`AGENTS.md` §7).

### 5.3 Mandatory property-test matrix

Labels: `common` (CPU/GPU kernel + format), `qwen4` (engine). "Seeds" = deterministic Philox streams recorded in the test.

| # | Property | Test (file → case) | Inputs / sweep | Pass criterion |
|---|---|---|---|---|
| **P1a** | `T = 0` spec parity, tiny | `tests/qwen4/test_qwen4_dflash.cpp → parity_tiny` | `qwen4_tiny` (6 GDN + 2 full, PLE, MoE `E=8,k=2`) × tiers {BF16-fp8-emul, FITQ-synthetic, DynamoQ-synthetic} × spec {off, suffix, dflash2, suffix+dflash2, mtp, nax-draft-16(random weights)} × 64 prompts × 128 tokens, incl. oracle-forced accept `j = 0..7` | token ids 0-bit identical to `off` for every (tier, mode); commit-by-replay `S^{(j)}` == `j+1` sequential steps bitwise |
| **P1b** | `T = 0` spec parity, 35B | `scripts/p6_parity_35b.sh` (G1) | FP8, FITQ (+MTP sidecar), DynamoQ × `hf-short-top20` + 143 / 2000 / 2051 / 32768-token prompts × 256 tokens | 100% bitwise vs `off`; `vllm:spec_decode_*` absent when off, present otherwise |
| **P1c** | `T > 0` unbiasedness | `test_qwen4_dflash → mode_b_chi2` | synthetic `p`, `q` (incl. point-mass suffix `q`, shortlist-support `q`, **DFlash2 sparse 16-candidate `q` passed only as `(cand_id[16], q_prob[16])`** with candidates both inside and outside `p`'s filtered support, multi-branch RRS) × 10⁶ draws | χ² p-value `≥ 1e-3` vs `p` for every position; residual never samples a rejected point-mass token with `p = 0`; sparse-scatter residual == dense-`q` residual bitwise on the same inputs; DFlash2 with `T > 0` and no candidate probabilities returns `Unsupported` |
| **P2a** | Rows-exact `R = 1..8` | `tests/test_kernels_fitq.mm → rows_exact`, `test_qwen4_dynamoq → rows_exact` | every FITQ code (`t2,t2p5,t3,t3p5,t4,t5,t6`), `plain8`, DynamoQ i8/i4/i2 × shapes `[2048→{2048,8192,512}]`, `[512→2048]`, `[2048→248320]` × `R = 1..8` × random `x` | row `t` of `R` rows == `R = 1` at `pos0 + t`, **0-bit**, under default and every rollback flag |
| **P2b** | Batched invariance | `test_qwen4_forward → batch_invariance_p6` | `B = 1..16` × tiers × HeadScreen on/off | per-slot logits/tokens 0-bit == `B = 1` |
| **P2c** | Tree rows-exact | `test_qwen4_dflash → tree_paths` (Phase D) | random trees `R ≤ 16`, ≤ 3 branch points | each node output == `R = 1` along its root path (0-bit); commit == sequential replay |
| **P3a** | Bit-unpacking asymmetry | `tests/test_kernels_fitq.mm → unpack_oracle` | all FITQ codes: random streams + adversarial words (all-0, all-1, `0x80000001`, single-bit walks), every `L`-window that crosses a word boundary and the cyclic ring wrap (`x mod B_c`), `t3p5` `L = 24 >> 8` shift | GPU decode == independent INT64 CPU oracle (re-derived from FORMAT §6.6, not magneto code) for all 256 values/tile |
| **P3b** | Nibble/crumb order & signedness | `test_kernels_common → dq_pack_probe` (+ `dyn_nax_probe*` silicon one-hot probe, port of #105) | patterns `0x0..0xF`, `0x01/0x10/0x80/0x08`; deliberately swapped `pack_order`, offset-binary vs two's complement encodings | correct encoding matches oracle exactly; each injected bug (swapped lo/hi, signed↔offset, MSB-vs-LSB stream) is **detected** (test asserts mismatch) |
| **P3c** | Tails & boundaries | `unpack_oracle`, `rows_exact` | `K ∈ {128, 256, 512, 2048, 10240}`, `N ∈ {16, 32, 128, 1024, 248320}`; FITQ `packedrow` tails `d % 256 ≠ 0` (pad bits must be 0) | exact; non-zero pad bits rejected at load |
| **P3d** | WHT / sign flip | `test_kernels_common → wht_bitwise` | `b ∈ {128, 256, 2048}`, random signs, sign bits at word boundaries (`i = 31, 32, 63`), unused-bit violations | STRICT GPU == `fitq_hadamard_f32` / unnormalized CPU (0 ULP); unrotate∘rotate ≈ id (FP64 `≤ 1e-12`); wrong-seed σ detected |
| **P4a** | Chunk-grid resume | `test_qwen4_forward → resume_grid_bitwise_p6` | FITQ & DynamoQ tiny × prompts `{320→390, 192→233, 64·k ± 1}`, chunk 64 vs 2048, SSD `.idt` round-trip | cold == resumed, 0-bit logits & tokens |
| **P4b** | `build_fp` collision resistance | `test_qwen4_forward → build_fp_matrix` | Cartesian set {FP8, FITQ, DynamoQ} × {spec modes} × {each `DYNAMO_NO_P6*` flag} × {drafter A/B, ring snapshot on/off} | all fingerprints pairwise distinct where numerics differ; FP8 default fingerprint **byte-identical to M5** (no salt added when inactive) |
| **P5a** | Unwired PLE fd & residency | `tests/test_format_fitq.cpp → dual_fd` + `test_qwen4_forward → residency_p6` | real staged FITQ asset (skips if absent; must load **without repack** with 3 boundary pages = 48 KiB `boundary_pinned_bytes`) + synthetic `.fitq` files: (i) unwired span sharing first/last 16 KiB page with wired parts, (ii) PLE split into `K = 2` spans by a small wired table between shards (the `ngram_heads_offsets` case), (iii) wired→skip boundary page, (iv) byte overlap between classes, (v) a wired part inside an interior page of an unwired span, (vi) `K = 9` spans | test hook `debug_fd_policy()` (records the `fcntl` calls issued per fd, plus distinct inode/fd identity) shows `F_NOCACHE` on the wired fd only; unwired fd has neither `F_NOCACHE` nor `F_RDAHEAD=0`; (i)–(iii) load with the shared pages reported and every shard's host pointer correct; (iv)–(vi) → `FormatError` with repack hint; `residency_shard_count() ≤ 20` (+ ≤ 4 runtime); **`unwired_buffer_count() == 0`**, `ResidencyAudit::bundle_unwired_buffers == 0`, `unwired_bytes_in_residency_sets == 0`; a grep gate asserts `src/format/fitq_*` contains no Qwen4 tensor-name string literals (`"layers.`, `"model.visual`, `ngram_embedding`) |
| **P5b** | Format compatibility | `tests/test_format.cpp → frozen_layout_p6` | every existing `static_assert` + overlay asserts; load an M2 Qwen4 FP8 v2 bundle and an Inkling v1 bundle (or their golden headers); descriptors with garbage in `reserved[40]` and `quant_kind ≤ 12` | loads unchanged; overlay never read for `quant_kind ≤ 12`; Python-packed `DynamoQMeta` == C++ view |
| **P5c** | Inkling non-regression | `verify_m1_parity.py --golden-cmp --reps 1` | `turbo-v5`, `p12`, `exl3` | 0-bit canonical diff vs previous `main` (new `dyn_` AIR linked into `inkling2.metallib`) |

All GPU tests run under `fleetq --quiet gpu,cpu` (`AGENTS.md` §7); every Phase B/C/D merge cites the `fleetq #` and
records measured losers in `STATE.md` "Reverted Losers".

<!-- END §5 -->

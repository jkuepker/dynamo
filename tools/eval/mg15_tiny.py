"""Deterministic synthetic tiny Muse-Glimmer-1.5 + DFlash-2 fixture & FP64 reference forward (G0 / Wave 2).

Generates into `out_dir`:
  * `target_hf/`        — tiny HF ModelOpt NVFP4 checkpoint (2 shards + index + config.json + dummy vision tensors)
  * `assistant_hf/`     — tiny HF DFlash-2 assistant checkpoint (model.safetensors + index + config.json)
  * `target.dynamo`     — packed `.dynamo` v2 target bundle (`ModelFamily.MUSE_GLIMMER = 3`)
  * `assistant.dynamo`  — packed `.dynamo` v2 DFlash-2 assistant bundle (`draft_tier = 1`)
  * `golden/`           — FP64 NumPy reference forward dump for target + DFlash-2:
      - `reference.npz`
      - `reference.json` (summary, geometry, greedy ids, top-20 last-row logits, norm-trap sensitivities)
      - `manifest.json`  (exact dtypes, shapes, byte lengths, and sha256 of every `.bin` blob)
      - raw little-endian `.bin` tensors for zero-dependency C++ `test_mg_forward` / `test_mg_dflash`

Default tiny geometry (every linear dim divisible by 128 and 16; `Dh = 128` matches real 30B):
  * Target:    `L = 4` (`[SWA, SWA, SWA, Full]`), `H = 128`, `I = 384`, `Hq = 4`, `Hkv = 2`, `Dh = 128`,
               `V = 512`, `sliding_window = 8`, `rope_theta = 500000.0` (0 on full layer 3),
               `rms_norm_eps = 1e-5`, `post_norm_eps = 1e-8`, `qk_scale_factor = 3.87`,
               `output_multiplier = 1 / sqrt(6656 / 256)`, `final_logit_softcapping = 20.0`.
  * Assistant: `L_d = 2`, `H = 128`, `I = 384`, `Hq = 4`, `Hkv = 2`, `Dh = 128`, `V = 512`,
               `target_layer_ids = [0, 2]`, `block_size = 16`, `sliding_window = 8`, `is_causal = false`,
               `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 32`, `selector_top_k = 16`.

Norm traps baked in by construction:
  * Centered layer norms (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`) draw non-zero
    BF16 `w` so `x * (1 + w)` != `x * w` and `(1 + w)` is not always BF16-exact (catches folding!).
  * Final target `norm.weight` draws BF16 `w ~ N(1.0, 0.25)` (standard `x * w`, NOT `1 + w`).
  * `post_norm_eps = 1e-8` vs `rms_norm_eps = 1e-5` (verified by sensitivity check in `generate_fixture`).
  * Target uses `RMSNorm_noscale` on embeddings; DFlash-2 uses raw un-normed `embed_tokens`.

CLI:
    python3 -m tools.eval.mg15_tiny --out DIR [--seed 0] [--seq-len 12] [--gen-steps 4] [--verify]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tools.common import dynamo_format as df
from tools.packers.muse_glimmer import pack_muse_glimmer as pk

LM = pk.LM_PREFIX
DEFAULT_OUTPUT_MULTIPLIER = 1.0 / math.sqrt(6656.0 / 256.0)

# Precomputed FP8 E4M3 and E2M1 tables for fast vectorized quantization / dequantization.
_E2M1_ARR = np.array(pk.E2M1_LUT, dtype=np.float64)
_E4M3_ARR = np.array([pk.e4m3_decode(i) for i in range(256)], dtype=np.float64)
_E4M3_FINITE_POS = np.array([pk.e4m3_decode(c) for c in range(127)], dtype=np.float64)  # codes 0..126


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even float32 -> BF16 uint16."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    # Preserve NaN payloads as quiet NaN.
    is_nan = (u & 0x7FFFFFFF) > 0x7F800000
    rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    nan_q = (u >> np.uint32(16)) | np.uint32(0x40)
    return np.where(is_nan, nan_q, rounded).astype(np.uint16)


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def quantize_nvfp4_modelopt(
    w_f32: np.ndarray, *, scalar_ws2: bool
) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], np.ndarray]:
    """Quantize `[N, K]` float32 matrix to exact ModelOpt NVFP4_G16 tensors + exact dequantized FP64 array."""
    w = np.asarray(w_f32, dtype=np.float64)
    n, k = w.shape
    if k % pk.NVFP4_GROUP != 0:
        raise ValueError(f"K={k} not divisible by {pk.NVFP4_GROUP}")

    amax = float(np.max(np.abs(w))) if w.size else 0.0
    ws2 = np.float32(max(amax / (6.0 * 448.0), 1e-6))
    ws2_f64 = float(ws2)

    groups = w.reshape(n, k // pk.NVFP4_GROUP, pk.NVFP4_GROUP)
    g_amax = np.max(np.abs(groups), axis=2)
    s_target = g_amax / (6.0 * ws2_f64)
    # Nearest finite non-negative E4M3 code (0..126; avoids NaN 0x7F and negative scales).
    s_idx = np.argmin(np.abs(s_target[..., None] - _E4M3_FINITE_POS[None, None, :]), axis=2).astype(np.uint8)
    s_dec = _E4M3_ARR[s_idx]  # [N, K//16]

    denom = s_dec * ws2_f64
    scaled = np.where(denom[..., None] > 0.0, groups / np.where(denom[..., None] > 0.0, denom[..., None], 1.0), 0.0)
    sign_bit = np.where(scaled < 0.0, np.uint8(8), np.uint8(0))
    mag = np.abs(scaled)
    # Nearest positive E2M1 magnitude (codes 0..7).
    mag_idx = np.argmin(np.abs(mag[..., None] - _E2M1_ARR[None, None, None, :8]), axis=3).astype(np.uint8)
    codes = (sign_bit | mag_idx).reshape(n, k)

    # Low nibble = even column, high nibble = odd column.
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    scales = np.ascontiguousarray(s_idx, dtype=np.uint8)

    parts: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "weight": ("U8", (n, k // 2), packed.tobytes()),
        "weight_scale": ("F8_E4M3", (n, k // pk.NVFP4_GROUP), scales.tobytes()),
        "weight_scale_2": ("F32", () if scalar_ws2 else (1,), struct.pack("<f", float(ws2))),
    }

    # Exact ModelOpt dequantization in FP64 (mirrors contract §2 formula verbatim).
    w_q = _E2M1_ARR[codes] * np.repeat(s_dec, pk.NVFP4_GROUP, axis=1) * ws2_f64
    return parts, w_q


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    blobs: list[bytes] = []
    off = 0
    for name in sorted(tensors):
        dt, shape, raw = tensors[name]
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    h += b" " * ((8 - len(h) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def write_hf_dir(
    out_dir: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    config: dict[str, Any],
    *,
    num_shards: int = 2,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    wm: dict[str, str] = {}
    total = sum(len(tensors[n][2]) for n in names)
    if num_shards <= 1:
        fn = "model.safetensors"
        write_safetensors(out_dir / fn, tensors)
        wm = {n: fn for n in names}
    else:
        chunk = (len(names) + num_shards - 1) // num_shards
        for s in range(num_shards):
            part = names[s * chunk : (s + 1) * chunk]
            if not part:
                continue
            fn = f"model-{s + 1:05d}-of-{num_shards:05d}.safetensors"
            write_safetensors(out_dir / fn, {n: tensors[n] for n in part})
            for n in part:
                wm[n] = fn
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------
def make_tiny_target_config(
    *,
    vocab_size: int = 512,
    hidden_size: int = 128,
    intermediate_size: int = 384,
    num_layers: int = 4,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 128,
    sliding_window: int = 8,
    rope_theta: float = 500000.0,
    rms_norm_eps: float = 1e-5,
    post_norm_eps: float = 1e-8,
    qk_scale_factor: float = 3.87,
    output_multiplier: float = DEFAULT_OUTPUT_MULTIPLIER,
    final_logit_softcapping: float = 20.0,
) -> dict[str, Any]:
    if hidden_size % 128 or intermediate_size % 16 or (num_attention_heads * head_dim) % 16:
        raise ValueError("tiny target dims must be divisible by 16 (and H by 128)")
    layer_types = ["full_attention" if l % 4 == 3 else "sliding_attention" for l in range(num_layers)]
    tc: dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "sliding_window": sliding_window,
        "layer_types": layer_types,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "post_norm_eps": post_norm_eps,
        "qk_scale_factor": qk_scale_factor,
        "output_multiplier": output_multiplier,
        "final_logit_softcapping": final_logit_softcapping,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "bos_token_id": vocab_size - 12,
        "eos_token_id": vocab_size - 11,
        "eom_token_id": vocab_size - 10,
        "eot_token_id": vocab_size - 9,
        "pad_token_id": vocab_size - 8,
        "start_token_id": vocab_size - 7,
        "message_token_id": vocab_size - 6,
        "dflash_mask_token_id": vocab_size - 5,
    }
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": tc,
        "tie_word_embeddings": False,
        "_dynamo_tiny": True,
    }


def make_tiny_assistant_config(
    target_cfg: dict[str, Any],
    *,
    num_layers: int = 2,
    target_layer_ids: tuple[int, ...] = (0, 2),
    block_size: int = 16,
    conv_kernel_size: int = 2,
    conv_group_size: int = 16,
    selector_rank: int = 32,
    selector_top_k: int = 16,
) -> dict[str, Any]:
    tc = target_cfg["text_config"]
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": tc["hidden_size"],
        "intermediate_size": tc["intermediate_size"],
        "num_hidden_layers": num_layers,
        "num_attention_heads": tc["num_attention_heads"],
        "num_key_value_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "rms_norm_eps": tc["rms_norm_eps"],
        "rope_parameters": {"rope_theta": tc["rope_theta"], "rope_type": "default"},
        "vocab_size": tc["vocab_size"],
        "max_position_embeddings": tc["max_position_embeddings"],
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "is_causal": False,
        "num_target_layers": tc["num_hidden_layers"],
        "bos_token_id": tc["bos_token_id"],
        "eos_token_id": [tc["eos_token_id"], tc["eot_token_id"]],
        "pad_token_id": tc["pad_token_id"],
        "sliding_window": tc["sliding_window"],
        "use_sliding_window": True,
        "max_window_layers": num_layers,
        "layer_types": ["sliding_attention"] * num_layers,
        "dflash_config": {
            "block_size": block_size,
            "mask_token_id": tc["dflash_mask_token_id"],
            "target_layer_ids": list(target_layer_ids),
            "conv_kernel_size": conv_kernel_size,
            "conv_group_size": conv_group_size,
            "selector_rank": selector_rank,
            "selector_top_k": selector_top_k,
        },
        "_dynamo_tiny": True,
    }


# ---------------------------------------------------------------------------
# Tensor synthesis
# ---------------------------------------------------------------------------
def _bf16_raw(arr: np.ndarray) -> tuple[tuple[str, tuple[int, ...], bytes], np.ndarray]:
    u16 = np.ascontiguousarray(f32_to_bf16_u16(arr), dtype=np.uint16)
    return ("BF16", tuple(u16.shape), u16.tobytes()), bf16_u16_to_f64(u16)


def synthesize_target(
    target_cfg: dict[str, Any], seed: int
) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], dict[str, np.ndarray]]:
    tc = target_cfg["text_config"]
    rng = np.random.Generator(np.random.PCG64(seed))
    H, I, V = tc["hidden_size"], tc["intermediate_size"], tc["vocab_size"]
    Hq, Hkv, Dh, L = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"], tc["num_hidden_layers"]
    raw_hf: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    weights: dict[str, np.ndarray] = {}
    flip = [False]

    def add_nvfp4(cname: str, hf_base: str, n: int, k: int, *, std: float = 0.03, input_scale: bool = False) -> None:
        flip[0] = not flip[0]
        w_f32 = rng.standard_normal((n, k), dtype=np.float32) * np.float32(std)
        parts, w_q = quantize_nvfp4_modelopt(w_f32, scalar_ws2=flip[0])
        if input_scale:
            isc = float(rng.uniform(0.005, 0.05))
            parts["input_scale"] = ("F32", (), struct.pack("<f", isc))
        for sfx, val in parts.items():
            raw_hf[f"{hf_base}.{sfx}"] = val
        weights[cname] = w_q

    def add_bf16(cname: str, hf_name: str, arr: np.ndarray) -> None:
        t, f64 = _bf16_raw(arr)
        raw_hf[hf_name] = t
        weights[cname] = f64

    add_nvfp4("embed_tokens.weight", LM + "embed_tokens", V, H, std=0.04)
    add_nvfp4("lm_head.weight", "lm_head", V, H, std=0.04)
    # Standard RMSNorm (x * w): centered around 1.0 so confusing with (1 + w) breaks parity loudly.
    add_bf16("norm.weight", LM + "norm.weight", 1.0 + rng.standard_normal((H,), dtype=np.float32) * 0.25)

    for l in range(L):
        p_hf = f"{LM}layers.{l}."
        p_cn = f"layers.{l}."
        for nm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            # Centered RMSNorm (x * (1 + w)): non-zero raw w so folding or using x * w breaks parity loudly.
            add_bf16(
                f"{p_cn}{nm}.weight",
                f"{p_hf}{nm}.weight",
                rng.standard_normal((H,), dtype=np.float32) * 0.25,
            )
        add_nvfp4(f"{p_cn}self_attn.q_proj.weight", f"{p_hf}self_attn.q_proj", Hq * Dh, H, std=0.03)
        add_nvfp4(f"{p_cn}self_attn.k_proj.weight", f"{p_hf}self_attn.k_proj", Hkv * Dh, H, std=0.03)
        add_nvfp4(f"{p_cn}self_attn.v_proj.weight", f"{p_hf}self_attn.v_proj", Hkv * Dh, H, std=0.03)
        add_nvfp4(f"{p_cn}self_attn.gate_proj.weight", f"{p_hf}self_attn.gate_proj", Hq * Dh, H, std=0.03)
        add_nvfp4(f"{p_cn}self_attn.o_proj.weight", f"{p_hf}self_attn.o_proj", H, Hq * Dh, std=0.03)
        add_nvfp4(f"{p_cn}mlp.gate_proj.weight", f"{p_hf}mlp.gate_proj", I, H, std=0.03, input_scale=True)
        add_nvfp4(f"{p_cn}mlp.up_proj.weight", f"{p_hf}mlp.up_proj", I, H, std=0.03, input_scale=True)
        add_nvfp4(f"{p_cn}mlp.down_proj.weight", f"{p_hf}mlp.down_proj", H, I, std=0.03, input_scale=True)

    # Dummy vision tensors (must be skipped by the packer).
    raw_hf["model.vision_tower.blocks.0.attn.qkv.weight"] = ("BF16", (4, 4), bytes(32))
    raw_hf["model.vision_adapter.proj.weight"] = ("U8", (4, 4), bytes(16))
    raw_hf["model.vision_projection.weight"] = ("BF16", (4,), bytes(8))
    return raw_hf, weights


def synthesize_assistant(
    asst_cfg: dict[str, Any], seed: int
) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], dict[str, np.ndarray]]:
    rng = np.random.Generator(np.random.PCG64(seed + 10_000))
    H, I, V = asst_cfg["hidden_size"], asst_cfg["intermediate_size"], asst_cfg["vocab_size"]
    Hq, Hkv, Dh, L = (
        asst_cfg["num_attention_heads"],
        asst_cfg["num_key_value_heads"],
        asst_cfg["head_dim"],
        asst_cfg["num_hidden_layers"],
    )
    dfc = asst_cfg["dflash_config"]
    T = len(dfc["target_layer_ids"])
    Kc = dfc["conv_kernel_size"]
    G = H // dfc["conv_group_size"]
    Kp = 2 * Kc * G
    R = dfc["selector_rank"]

    raw_hf: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    weights: dict[str, np.ndarray] = {}

    def add_nvfp4(stem: str, n: int, k: int, *, std: float = 0.03) -> None:
        w_f32 = rng.standard_normal((n, k), dtype=np.float32) * np.float32(std)
        parts, w_q = quantize_nvfp4_modelopt(w_f32, scalar_ws2=True)
        for sfx, val in parts.items():
            raw_hf[f"{stem}.{sfx}"] = val
        weights[f"{stem}.weight"] = w_q

    def add_bf16(name: str, arr: np.ndarray) -> None:
        t, f64 = _bf16_raw(arr)
        raw_hf[name] = t
        weights[name] = f64

    add_nvfp4("fc", H, T * H, std=0.03)
    add_bf16("hidden_norm.weight", 1.0 + rng.standard_normal((H,), dtype=np.float32) * 0.2)
    add_bf16("norm.weight", 1.0 + rng.standard_normal((H,), dtype=np.float32) * 0.2)
    add_bf16("candidate_selector.hidden_projection.weight", rng.standard_normal((R, H), dtype=np.float32) * 0.05)
    add_bf16("candidate_selector.predecessor_codebook", rng.standard_normal((V, R), dtype=np.float32) * 0.05)
    add_bf16("candidate_selector.successor_codebook", rng.standard_normal((V, R), dtype=np.float32) * 0.05)

    for l in range(L):
        p = f"layers.{l}."
        add_bf16(p + "input_layernorm.weight", 1.0 + rng.standard_normal((H,), dtype=np.float32) * 0.2)
        add_bf16(p + "post_attention_layernorm.weight", 1.0 + rng.standard_normal((H,), dtype=np.float32) * 0.2)
        add_bf16(p + "self_attn.q_norm.weight", 1.0 + rng.standard_normal((Dh,), dtype=np.float32) * 0.2)
        add_bf16(p + "self_attn.k_norm.weight", 1.0 + rng.standard_normal((Dh,), dtype=np.float32) * 0.2)
        add_nvfp4(p + "self_attn.q_proj", Hq * Dh, H, std=0.03)
        add_nvfp4(p + "self_attn.k_proj", Hkv * Dh, H, std=0.03)
        add_nvfp4(p + "self_attn.v_proj", Hkv * Dh, H, std=0.03)
        add_nvfp4(p + "self_attn.o_proj", H, Hq * Dh, std=0.03)
        add_nvfp4(p + "mlp.gate_proj", I, H, std=0.03)
        add_nvfp4(p + "mlp.up_proj", I, H, std=0.03)
        add_nvfp4(p + "mlp.down_proj", H, I, std=0.03)
        add_bf16(p + "attention_conv.base_kernel", rng.standard_normal((2, Kc, H), dtype=np.float32) * 0.15)
        add_bf16(p + "attention_conv.kernel_projection.weight", rng.standard_normal((Kp, H), dtype=np.float32) * 0.05)
        add_bf16(p + "mlp_conv.base_kernel", rng.standard_normal((2, Kc, H), dtype=np.float32) * 0.15)
        add_bf16(p + "mlp_conv.kernel_projection.weight", rng.standard_normal((Kp, H), dtype=np.float32) * 0.05)
    return raw_hf, weights


# ---------------------------------------------------------------------------
# FP64 Reference Forward Math (matches contract §3 & §6 and stator mg_dflash_exact.cu)
# ---------------------------------------------------------------------------
def rmsnorm_noscale(x: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps)


def rmsnorm_weighted(x: np.ndarray, w: np.ndarray, eps: float, *, centered: bool) -> np.ndarray:
    scale = (1.0 + w) if centered else w
    return rmsnorm_noscale(x, eps) * scale


def rope_neox(x: np.ndarray, pos: np.ndarray, theta: float) -> np.ndarray:
    """x: [R, heads, Dh], pos: [R]. NeoX rotate_half."""
    if theta == 0.0:
        return x
    dh = x.shape[-1]
    half = dh // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / dh))
    ang = pos[:, None] * inv_freq[None, :]  # [R, Dh/2]
    cs = np.cos(ang)[:, None, :]
    sn = np.sin(ang)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * cs - x1 * sn, x1 * cs + x0 * sn], axis=-1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def softmax_1d(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return e / np.sum(e)


def greedy_lowest_id(vec: np.ndarray) -> int:
    """Argmax with lowest-index tie-break (matches Dynamo invariant)."""
    return int(np.argmax(vec))


def topk_lowest_id(vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k (ids, vals) sorted by descending val, ascending id on ties."""
    ids = np.arange(vec.shape[0], dtype=np.int64)
    # Sort key: (-val, id)
    order = np.lexsort((ids, -vec))[:k]
    return order.astype(np.int32), vec[order].astype(np.float64)


def target_forward_fp64(
    target_cfg: dict[str, Any],
    w: dict[str, np.ndarray],
    token_ids: np.ndarray,
    *,
    tap_layer_ids: tuple[int, ...] = (0, 2),
    post_norm_eps_override: float | None = None,
    final_norm_centered_bug: bool = False,
) -> dict[str, np.ndarray]:
    tc = target_cfg["text_config"]
    H, L = tc["hidden_size"], tc["num_hidden_layers"]
    Hq, Hkv, Dh = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    gqa = Hq // Hkv
    win = tc["sliding_window"]
    eps = float(tc["rms_norm_eps"])
    post_eps = float(tc["post_norm_eps"] if post_norm_eps_override is None else post_norm_eps_override)
    qk_scale = float(tc["qk_scale_factor"])
    out_mult = float(tc["output_multiplier"])
    softcap = float(tc["final_logit_softcapping"])
    layer_types = tc["layer_types"]
    theta = float(tc["rope_theta"])
    attn_scale = 1.0 / math.sqrt(float(Dh))

    R = int(token_ids.shape[0])
    pos = np.arange(R, dtype=np.float64)

    embed_raw = w["embed_tokens.weight"][token_ids].astype(np.float64)
    h = rmsnorm_noscale(embed_raw, eps)
    embed_normed = h.copy()

    layer_out = np.empty((L, R, H), dtype=np.float64)
    taps = np.empty((R, len(tap_layer_ids), H), dtype=np.float64)
    tap_map = {lid: i for i, lid in enumerate(tap_layer_ids)}

    for l in range(L):
        p = f"layers.{l}."
        is_swa = layer_types[l] != "full_attention"
        x = rmsnorm_weighted(h, w[p + "input_layernorm.weight"], eps, centered=True)

        q = (x @ w[p + "self_attn.q_proj.weight"].T).reshape(R, Hq, Dh)
        k = (x @ w[p + "self_attn.k_proj.weight"].T).reshape(R, Hkv, Dh)
        v = (x @ w[p + "self_attn.v_proj.weight"].T).reshape(R, Hkv, Dh)
        g = x @ w[p + "self_attn.gate_proj.weight"].T

        # Weightless QK RMSNorm; scale Q by qk_scale_factor (3.87).
        q = rmsnorm_noscale(q, eps) * qk_scale
        k = rmsnorm_noscale(k, eps)

        if is_swa:
            q = rope_neox(q, pos, theta)
            k = rope_neox(k, pos, theta)

        attn_out = np.empty((R, Hq, Dh), dtype=np.float64)
        for qh in range(Hq):
            kvh = qh // gqa
            scores = (q[:, qh, :] @ k[:, kvh, :].T) * attn_scale  # [R, R]
            for r in range(R):
                lo = max(0, r - (win - 1)) if is_swa else 0
                row_s = scores[r].copy()
                row_s[:lo] = -np.inf
                row_s[r + 1 :] = -np.inf
                probs = softmax_1d(row_s)
                attn_out[r, qh, :] = probs @ v[:, kvh, :]

        gated = attn_out.reshape(R, Hq * Dh) * sigmoid(g)
        ao = gated @ w[p + "self_attn.o_proj.weight"].T
        h = h + rmsnorm_weighted(ao, w[p + "post_attention_layernorm.weight"], post_eps, centered=True)

        x = rmsnorm_weighted(h, w[p + "pre_feedforward_layernorm.weight"], eps, centered=True)
        mg = x @ w[p + "mlp.gate_proj.weight"].T
        mu = x @ w[p + "mlp.up_proj.weight"].T
        mo = (silu(mg) * mu) @ w[p + "mlp.down_proj.weight"].T
        h = h + rmsnorm_weighted(mo, w[p + "post_feedforward_layernorm.weight"], post_eps, centered=True)

        layer_out[l] = h
        if l in tap_map:
            taps[:, tap_map[l], :] = h

    final_norm = rmsnorm_weighted(h, w["norm.weight"], eps, centered=final_norm_centered_bug)
    logits_raw = final_norm @ w["lm_head.weight"].T
    logits = softcap * np.tanh(logits_raw * out_mult / softcap) if softcap > 0.0 else logits_raw * out_mult
    greedy_ids = np.array([greedy_lowest_id(logits[r]) for r in range(R)], dtype=np.int32)

    return {
        "target_embed_raw": embed_raw,
        "target_embed_normed": embed_normed,
        "target_layer_out": layer_out,
        "target_taps": taps,
        "target_final_norm": final_norm,
        "target_logits_raw": logits_raw,
        "target_logits": logits,
        "target_greedy_ids": greedy_ids,
    }


def _dyn_conv(x: np.ndarray, kp: np.ndarray, base: np.ndarray, conv_k: int, conv_g: int, side: int) -> np.ndarray:
    """Grouped causal dynamic conv matching stator `mg_df_dyn_conv_kernel`."""
    rows, H = x.shape
    G = H // conv_g
    out = np.empty_like(x)
    g_idx = np.arange(H) // conv_g
    for t in range(rows):
        w0 = base[side, 0, :] + kp[t, (side * conv_k) * G + g_idx]
        y = w0 * x[t]
        if conv_k == 2 and t > 0:
            w1 = base[side, 1, :] + kp[t, (side * conv_k + 1) * G + g_idx]
            y = y + w1 * x[t - 1]
        out[t] = y
    return out


def dflash_forward_fp64(
    target_cfg: dict[str, Any],
    tw: dict[str, np.ndarray],
    asst_cfg: dict[str, Any],
    aw: dict[str, np.ndarray],
    target_taps: np.ndarray,
    anchor_tok: int,
    anchor_pos: int,
) -> dict[str, np.ndarray]:
    """Exact FP64 DFlash-2 context ingest (0..anchor_pos-1) + non-causal block body + candidate selector."""
    tc = target_cfg["text_config"]
    out_mult = float(tc["output_multiplier"])
    softcap = float(tc["final_logit_softcapping"])

    H = asst_cfg["hidden_size"]
    V = asst_cfg["vocab_size"]
    L = asst_cfg["num_hidden_layers"]
    Hq = asst_cfg["num_attention_heads"]
    Hkv = asst_cfg["num_key_value_heads"]
    Dh = asst_cfg["head_dim"]
    gqa = Hq // Hkv
    win = asst_cfg["sliding_window"]
    eps = float(asst_cfg["rms_norm_eps"])
    theta = float(asst_cfg["rope_parameters"]["rope_theta"])
    dfc = asst_cfg["dflash_config"]
    B = int(dfc["block_size"])
    mask_id = int(dfc["mask_token_id"])
    Kc = int(dfc["conv_kernel_size"])
    conv_g = int(dfc["conv_group_size"])
    top_k = int(dfc["selector_top_k"])
    attn_scale = 1.0 / math.sqrt(float(Dh))

    # Context ingest: positions [0, anchor_pos)
    ctx_rows = anchor_pos
    taps_flat = target_taps[:ctx_rows].reshape(ctx_rows, -1)  # [ctx_rows, T * H]
    fc_out = rmsnorm_weighted(taps_flat @ aw["fc.weight"].T, aw["hidden_norm.weight"], eps, centered=False)
    ctx_pos = np.arange(ctx_rows, dtype=np.float64)

    # Block tokens: [anchor_tok, mask x (B - 1)], RAW target embed_tokens (no embed_norm!)
    block_tokens = np.full((B,), mask_id, dtype=np.int32)
    block_tokens[0] = anchor_tok
    blk_pos = np.arange(anchor_pos, anchor_pos + B, dtype=np.float64)

    x = tw["embed_tokens.weight"][block_tokens].astype(np.float64)
    n = rmsnorm_weighted(x, aw["layers.0.input_layernorm.weight"], eps, centered=False)
    layer_out = np.empty((L, B, H), dtype=np.float64)

    for l in range(L):
        p = f"layers.{l}."
        # Context KV
        k_ctx = (fc_out @ aw[p + "self_attn.k_proj.weight"].T).reshape(ctx_rows, Hkv, Dh)
        k_ctx = rmsnorm_weighted(k_ctx, aw[p + "self_attn.k_norm.weight"], eps, centered=False)
        k_ctx = rope_neox(k_ctx, ctx_pos, theta)
        v_ctx = (fc_out @ aw[p + "self_attn.v_proj.weight"].T).reshape(ctx_rows, Hkv, Dh)

        # Attention branch + dynamic conv
        kp_a = n @ aw[p + "attention_conv.kernel_projection.weight"].T
        c_a = _dyn_conv(n, kp_a, aw[p + "attention_conv.base_kernel"], Kc, conv_g, side=0)
        q = (c_a @ aw[p + "self_attn.q_proj.weight"].T).reshape(B, Hq, Dh)
        k_b = (c_a @ aw[p + "self_attn.k_proj.weight"].T).reshape(B, Hkv, Dh)
        v_b = (c_a @ aw[p + "self_attn.v_proj.weight"].T).reshape(B, Hkv, Dh)
        q = rope_neox(rmsnorm_weighted(q, aw[p + "self_attn.q_norm.weight"], eps, centered=False), blk_pos, theta)
        k_b = rope_neox(rmsnorm_weighted(k_b, aw[p + "self_attn.k_norm.weight"], eps, centered=False), blk_pos, theta)

        k_all = np.concatenate([k_ctx, k_b], axis=0)  # [anchor_pos + B, Hkv, Dh]
        v_all = np.concatenate([v_ctx, v_b], axis=0)
        total_k = anchor_pos + B

        ao = np.empty((B, Hq, Dh), dtype=np.float64)
        for qh in range(Hq):
            kvh = qh // gqa
            scores = (q[:, qh, :] @ k_all[:, kvh, :].T) * attn_scale
            for r in range(B):
                q_pos = anchor_pos + r
                row_s = scores[r].copy()
                # mg_df_attn_visible (is_causal=False): kp >= anchor_pos || kp + win > q_pos
                for kp_i in range(total_k):
                    if not (kp_i >= anchor_pos or kp_i + win > q_pos):
                        row_s[kp_i] = -np.inf
                ao[r, qh, :] = softmax_1d(row_s) @ v_all[:, kvh, :]

        o = ao.reshape(B, Hq * Dh) @ aw[p + "self_attn.o_proj.weight"].T
        x = x + _dyn_conv(o, kp_a, aw[p + "attention_conv.base_kernel"], Kc, conv_g, side=1)

        # MLP branch + dynamic conv
        n = rmsnorm_weighted(x, aw[p + "post_attention_layernorm.weight"], eps, centered=False)
        kp_m = n @ aw[p + "mlp_conv.kernel_projection.weight"].T
        c_m = _dyn_conv(n, kp_m, aw[p + "mlp_conv.base_kernel"], Kc, conv_g, side=0)
        mg = c_m @ aw[p + "mlp.gate_proj.weight"].T
        mu = c_m @ aw[p + "mlp.up_proj.weight"].T
        mo = (silu(mg) * mu) @ aw[p + "mlp.down_proj.weight"].T
        x = x + _dyn_conv(mo, kp_m, aw[p + "mlp_conv.base_kernel"], Kc, conv_g, side=1)

        layer_out[l] = x
        if l + 1 < L:
            n = rmsnorm_weighted(x, aw[f"layers.{l + 1}.input_layernorm.weight"], eps, centered=False)

    dflash_hidden = rmsnorm_weighted(x, aw["norm.weight"], eps, centered=False)
    # Target lm_head on rows 1..B-1 (raw pre-softcap logits for top-16).
    logits = dflash_hidden[1:] @ tw["lm_head.weight"].T  # [B - 1, V]
    top_ids = np.empty((B - 1, top_k), dtype=np.int32)
    top_vals = np.empty((B - 1, top_k), dtype=np.float64)
    for s in range(B - 1):
        top_ids[s], top_vals[s] = topk_lowest_id(logits[s], top_k)

    # Candidate selector chain (mirrors stator `mg_df_selector_kernel`).
    hp = dflash_hidden[1:] @ aw["candidate_selector.hidden_projection.weight"].T  # [B - 1, R]
    pcb = aw["candidate_selector.predecessor_codebook"]
    scb = aw["candidate_selector.successor_codebook"]
    draft_ids = np.empty((B - 1,), dtype=np.int32)
    draft_probs = np.empty((B - 1,), dtype=np.float64)
    prev = anchor_tok
    for s in range(B - 1):
        ph = pcb[prev] * hp[s]
        c_ids = top_ids[s]
        c_vals = top_vals[s]
        c_sc = (c_vals * out_mult)
        if softcap > 0.0:
            c_sc = softcap * np.tanh(c_sc / softcap)
        sel_logits = c_sc + scb[c_ids] @ ph
        # Tie-break by lowest token id.
        best_j = 0
        for j in range(1, top_k):
            if sel_logits[j] > sel_logits[best_j] or (
                sel_logits[j] == sel_logits[best_j] and c_ids[j] < c_ids[best_j]
            ):
                best_j = j
        pick_id = int(c_ids[best_j])
        probs = softmax_1d(sel_logits)
        draft_ids[s] = pick_id
        draft_probs[s] = float(probs[best_j])
        prev = pick_id

    return {
        "dflash_anchor_pos": np.array(anchor_pos, dtype=np.int32),
        "dflash_block_tokens": block_tokens,
        "dflash_fc_out": fc_out,
        "dflash_layer_out": layer_out,
        "dflash_hidden": dflash_hidden,
        "dflash_logits": logits,
        "dflash_top16_ids": top_ids,
        "dflash_top16_vals": top_vals,
        "dflash_draft_ids": draft_ids,
        "dflash_draft_probs": draft_probs,
    }


def _save_golden_bundle(
    golden_dir: Path,
    arrays: dict[str, np.ndarray],
    summary: dict[str, Any],
) -> None:
    golden_dir.mkdir(parents=True, exist_ok=True)
    np.savez(golden_dir / "reference.npz", **arrays)
    manifest: dict[str, Any] = {"tensors": {}}
    for name, arr in sorted(arrays.items()):
        c_arr = np.ascontiguousarray(arr)
        ext = "i32" if c_arr.dtype == np.int32 else "f64"
        fn = f"{name}.{ext}"
        raw = c_arr.tobytes()
        (golden_dir / fn).write_bytes(raw)
        manifest["tensors"][name] = {
            "file": fn,
            "dtype": str(c_arr.dtype),
            "shape": list(c_arr.shape),
            "nbytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    (golden_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (golden_dir / "reference.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def generate_fixture(
    out_dir: str | Path,
    *,
    seed: int = 0,
    seq_len: int = 12,
    gen_steps: int = 4,
    block_size: int = 16,
    target_layer_ids: tuple[int, ...] = (0, 2),
    verify_pack: bool = True,
) -> dict[str, Any]:
    """Generate target + DFlash-2 assistant HF checkpoints, `.dynamo` v2 bundles, and FP64 golden dumps."""
    out = Path(out_dir)
    if seq_len < 4:
        raise ValueError("seq_len must be >= 4")

    target_cfg = make_tiny_target_config()
    asst_cfg = make_tiny_assistant_config(target_cfg, target_layer_ids=target_layer_ids, block_size=block_size)
    tc = target_cfg["text_config"]
    V = tc["vocab_size"]

    # Deterministic token ids strictly below special token range.
    rng = np.random.Generator(np.random.PCG64(seed + 999))
    prompt_ids = rng.integers(0, V - 32, size=(seq_len,), dtype=np.int32)

    target_hf_tensors, tw = synthesize_target(target_cfg, seed)
    asst_hf_tensors, aw = synthesize_assistant(asst_cfg, seed)

    target_hf = out / "target_hf"
    asst_hf = out / "assistant_hf"
    write_hf_dir(target_hf, target_hf_tensors, target_cfg, num_shards=2)
    write_hf_dir(asst_hf, asst_hf_tensors, asst_cfg, num_shards=1)

    target_dynamo = out / "target.dynamo"
    asst_dynamo = out / "assistant.dynamo"
    th = pk.pack(target_hf, target_dynamo)
    ah = pk.pack_assistant(asst_hf, asst_dynamo)

    if verify_pack:
        t_items = pk.plan_items(pk.index_checkpoint(target_hf)[0], tc["num_hidden_layers"])
        a_items = pk.plan_assistant_items(pk.index_checkpoint(asst_hf)[0], pk.load_assistant_config(asst_hf))
        if not pk.verify_dequant(t_items, list(range(tc["num_hidden_layers"])), rows=64, out=sys.stderr):
            raise RuntimeError("tiny target NVFP4 dequant verification failed")
        if not pk.verify_dequant(a_items, list(range(asst_cfg["num_hidden_layers"])), rows=64, out=sys.stderr):
            raise RuntimeError("tiny assistant NVFP4 dequant verification failed")

    # FP64 target forward on prompt.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        t_out = target_forward_fp64(target_cfg, tw, prompt_ids, tap_layer_ids=target_layer_ids)

        # Sensitivity checks confirming norm traps actually fire.
        t_wrong_eps = target_forward_fp64(
            target_cfg, tw, prompt_ids, tap_layer_ids=target_layer_ids, post_norm_eps_override=1e-5
        )
        t_wrong_final = target_forward_fp64(
            target_cfg, tw, prompt_ids, tap_layer_ids=target_layer_ids, final_norm_centered_bug=True
        )
        eps_trap_max_diff = float(np.max(np.abs(t_out["target_logits"] - t_wrong_eps["target_logits"])))
        final_norm_trap_max_diff = float(np.max(np.abs(t_out["target_logits"] - t_wrong_final["target_logits"])))

        # Autoregressive greedy rollout continuation.
        seq = list(int(x) for x in prompt_ids)
        rollout_ids: list[int] = []
        for _ in range(gen_steps):
            nxt = int(t_out["target_greedy_ids"][-1]) if not rollout_ids else int(
                target_forward_fp64(target_cfg, tw, np.array(seq, dtype=np.int32), tap_layer_ids=target_layer_ids)[
                    "target_greedy_ids"
                ][-1]
            )
            rollout_ids.append(nxt)
            seq.append(nxt)

        # FP64 DFlash-2 forward anchored at the last prompt token (context = positions 0..seq_len-2).
        anchor_pos = seq_len - 1
        anchor_tok = int(prompt_ids[anchor_pos])
        d_out = dflash_forward_fp64(target_cfg, tw, asst_cfg, aw, t_out["target_taps"], anchor_tok, anchor_pos)

    arrays: dict[str, np.ndarray] = {"prompt_ids": prompt_ids}
    arrays.update(t_out)
    arrays["target_rollout_ids"] = np.array(rollout_ids, dtype=np.int32)
    arrays.update(d_out)
    for k, v in arrays.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise RuntimeError(f"non-finite values detected in golden tensor {k}")

    last_ids, last_vals = topk_lowest_id(t_out["target_logits"][-1], min(20, V))
    summary = {
        "seed": seed,
        "target_bundle": str(target_dynamo.name),
        "assistant_bundle": str(asst_dynamo.name),
        "target_header": {
            "format_version": int(th.format_version),
            "model_family": int(th.model_family),
            "tokenizer_kind": int(th.tokenizer_kind),
            "num_tensors": int(th.num_tensors),
            "dims_zeroed": th.dims.is_zero(),
        },
        "assistant_header": {
            "format_version": int(ah.format_version),
            "model_family": int(ah.model_family),
            "tokenizer_kind": int(ah.tokenizer_kind),
            "draft_tier": int(ah.draft_tier),
            "num_tensors": int(ah.num_tensors),
            "dims_zeroed": ah.dims.is_zero(),
        },
        "target_config": tc,
        "assistant_config": {
            "num_hidden_layers": asst_cfg["num_hidden_layers"],
            "num_key_value_heads": asst_cfg["num_key_value_heads"],
            "dflash_config": asst_cfg["dflash_config"],
        },
        "prompt_ids": [int(x) for x in prompt_ids],
        "target_greedy_ids": [int(x) for x in t_out["target_greedy_ids"]],
        "target_rollout_ids": rollout_ids,
        "target_last_top20_ids": [int(x) for x in last_ids],
        "target_last_top20_vals": [float(x) for x in last_vals],
        "dflash_anchor_pos": int(anchor_pos),
        "dflash_anchor_tok": int(anchor_tok),
        "dflash_draft_ids": [int(x) for x in d_out["dflash_draft_ids"]],
        "dflash_draft_probs": [float(x) for x in d_out["dflash_draft_probs"]],
        "norm_traps": {
            "post_norm_eps_1e8_vs_1e5_max_logit_diff": eps_trap_max_diff,
            "final_norm_standard_vs_centered_max_logit_diff": final_norm_trap_max_diff,
        },
    }
    _save_golden_bundle(out / "golden", arrays, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output directory for tiny HF dirs, .dynamo bundles, and golden/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=12)
    ap.add_argument("--gen-steps", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--no-verify", action="store_true", help="skip --verify-nvfp4-dequant self-check")
    a = ap.parse_args(argv)
    summary = generate_fixture(
        a.out,
        seed=a.seed,
        seq_len=a.seq_len,
        gen_steps=a.gen_steps,
        block_size=a.block_size,
        verify_pack=not a.no_verify,
    )
    print(
        f"generated mg15_tiny fixture in {a.out}: "
        f"target={summary['target_header']['num_tensors']} tensors, "
        f"assistant={summary['assistant_header']['num_tensors']} tensors, "
        f"prompt_len={len(summary['prompt_ids'])}, "
        f"final_norm_trap_diff={summary['norm_traps']['final_norm_standard_vs_centered_max_logit_diff']:.4g}, "
        f"post_eps_trap_diff={summary['norm_traps']['post_norm_eps_1e8_vs_1e5_max_logit_diff']:.4g}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

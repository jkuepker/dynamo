"""Muse-Glimmer-1.5-30B-NVFP4 (+ DFlash-2 assistant) -> single-file `.dynamo` v2 bundle (text-only v1).

Contract: docs/plans/2026-12-19-muse-glimmer-15-dynamo.md.  Streaming + stdlib-only for packing
(safetensors headers are parsed by hand; payloads are copied in 8 MiB chunks, never a whole shard in RAM).
numpy is needed only for `--verify-nvfp4-dequant`.

Single-GPU unsharded (no TP=2 sharding).  Skipped for target (text-only v1):
`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`.

Header (`.dynamo` v2, validated by `src/format/json_meta.cpp`):
    magic           = b"DYNAMO01"
    format_version  = 2
    model_family    = ModelFamily.MUSE_GLIMMER (3)
    tokenizer_kind  = TokenizerKind.MUSE_GLIMMER_HF_JSON (4)
    weight_tier     = 1  (NVFP4_G16)
    draft_tier      = 0  (target) | 1 (dflash2_assistant)
    dims            = DynamoModelDims()  (all-zero 192 B; dims live in json_meta "dynamo.bundle/v2")
    unwired_data_*  = 0

`json_meta` schema (passes `validate_bundle_json_meta` in `src/format/json_meta.cpp`):
    schema                 = "dynamo.bundle/v2"
    family                 = "muse_glimmer"
    family_config_version  = 1
    bundle_kind            = "target" | "dflash2_assistant"
    tokenizer              = {"kind": "muse_glimmer_hf_json", ...}
    dims                   = {...}   (all geometry, eps, softcap, masks, layer_types, layer_rope_theta)
    dflash_config          = {...}   (assistant bundles only)
    input_scales           = {canonical_name: float, ...}

Canonical target tensor names (HF prefix `model.language_model.` stripped; `lm_head.*` is top-level):
    embed_tokens.weight                                 NVFP4_G16   [V, H]
    lm_head.weight                                      NVFP4_G16   [V, H]
    norm.weight                                         BF16        [H]  standard RMSNorm (x * w)
    layers.{l}.input_layernorm.weight                   BF16        [H]  centered RMSNorm (x * (1 + w)), eps 1e-5
    layers.{l}.post_attention_layernorm.weight          BF16        [H]  centered, eps post_norm_eps (1e-8)
    layers.{l}.pre_feedforward_layernorm.weight         BF16        [H]  centered, eps 1e-5
    layers.{l}.post_feedforward_layernorm.weight        BF16        [H]  centered, eps post_norm_eps (1e-8)
    layers.{l}.self_attn.{q,k,v,o,gate}_proj.weight     NVFP4_G16
    layers.{l}.mlp.{gate,up,down}_proj.weight           NVFP4_G16

Canonical DFlash-2 assistant tensor names (`architectures: ["DFlash2DraftModel"]`):
    fc.weight                                           NVFP4_G16   [H, T * H]
    hidden_norm.weight                                  BF16        [H]  standard RMSNorm (x * w)
    norm.weight                                         BF16        [H]  standard RMSNorm (x * w)
    candidate_selector.hidden_projection.weight         BF16        [R, H]
    candidate_selector.predecessor_codebook             BF16        [V, R]
    candidate_selector.successor_codebook               BF16        [V, R]
    layers.{l}.input_layernorm.weight                   BF16        [H]
    layers.{l}.post_attention_layernorm.weight          BF16        [H]
    layers.{l}.self_attn.q_norm.weight                  BF16        [Dh]
    layers.{l}.self_attn.k_norm.weight                  BF16        [Dh]
    layers.{l}.self_attn.{q,k,v,o}_proj.weight          NVFP4_G16
    layers.{l}.mlp.{gate,up,down}_proj.weight           NVFP4_G16
    layers.{l}.attention_conv.base_kernel               BF16        [2, Kc, H]
    layers.{l}.attention_conv.kernel_projection.weight  BF16        [2 * Kc * (H // conv_group_size), H]
    layers.{l}.mlp_conv.base_kernel                     BF16        [2, Kc, H]
    layers.{l}.mlp_conv.kernel_projection.weight        BF16        [2 * Kc * (H // conv_group_size), H]

NVFP4_G16 tensor encoding (one descriptor per linear; HF `.weight_scale` / `.weight_scale_2` folded in):
    dtype        = FP4_E2M1_PACKED (11), quant_kind = NVFP4_G16 (1), group_size = 16, layout ROW_MAJOR
    shape        = (N, K) logical;  data = HF U8 [N, K/2] verbatim (low nibble = even k, high nibble = odd k)
    aux          = HF F8_E4M3 [N, K/16] block scales verbatim
    scalar_scale = weight_scale_2 (HF F32 shape [1] or scalar [] -> one float)
    w[n, k]      = e2m1(q[n, k]) * fp8_e4m3(aux[n, k // 16]) * scalar_scale
Optional `input_scale` (F32 `[]` or `[1]`) is preserved verbatim in `json_meta["input_scales"][canonical_name]`.

CLI examples:
    # Target only:
    python3 -m tools.packers.muse_glimmer.pack_muse_glimmer \\
        /path/to/Muse-Glimmer-1.5-30B-NVFP4 -o target.dynamo --verify-nvfp4-dequant

    # Assistant only (auto-detected from config.json, or pass --kind assistant):
    python3 -m tools.packers.muse_glimmer.pack_muse_glimmer \\
        /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant -o assistant.dynamo --verify-nvfp4-dequant

    # Target + sibling DFlash-2 assistant in one invocation:
    python3 -m tools.packers.muse_glimmer.pack_muse_glimmer \\
        /path/to/Muse-Glimmer-1.5-30B-NVFP4 -o target.dynamo \\
        --assistant-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \\
        --assistant-output target-assistant.dynamo --verify-nvfp4-dequant
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from tools.common import dynamo_format as df

FAMILY_NAME = "muse_glimmer"
BUNDLE_JSON_SCHEMA = "dynamo.bundle/v2"
FAMILY_CONFIG_VERSION = 1
TOKENIZER_KIND_NAME = "muse_glimmer_hf_json"
BUNDLE_KIND_TARGET = "target"
BUNDLE_KIND_ASSISTANT = "dflash2_assistant"

NVFP4_GROUP = 16
CHUNK_BYTES = 8 << 20
WEIGHT_TIER_NVFP4 = 1
DRAFT_TIER_NONE = 0
DRAFT_TIER_DFLASH2 = 1

VISION_PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
LM_PREFIX = "model.language_model."

E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

CANONICAL_SCHEMA = [
    "embed_tokens.weight",
    "lm_head.weight",
    "norm.weight",
    "layers.{l}.input_layernorm.weight",
    "layers.{l}.post_attention_layernorm.weight",
    "layers.{l}.pre_feedforward_layernorm.weight",
    "layers.{l}.post_feedforward_layernorm.weight",
    "layers.{l}.self_attn.q_proj.weight",
    "layers.{l}.self_attn.k_proj.weight",
    "layers.{l}.self_attn.v_proj.weight",
    "layers.{l}.self_attn.o_proj.weight",
    "layers.{l}.self_attn.gate_proj.weight",
    "layers.{l}.mlp.gate_proj.weight",
    "layers.{l}.mlp.up_proj.weight",
    "layers.{l}.mlp.down_proj.weight",
]

CANONICAL_ASSISTANT_SCHEMA = [
    "fc.weight",
    "hidden_norm.weight",
    "norm.weight",
    "candidate_selector.hidden_projection.weight",
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
    "layers.{l}.input_layernorm.weight",
    "layers.{l}.post_attention_layernorm.weight",
    "layers.{l}.self_attn.q_norm.weight",
    "layers.{l}.self_attn.k_norm.weight",
    "layers.{l}.self_attn.q_proj.weight",
    "layers.{l}.self_attn.k_proj.weight",
    "layers.{l}.self_attn.v_proj.weight",
    "layers.{l}.self_attn.o_proj.weight",
    "layers.{l}.mlp.gate_proj.weight",
    "layers.{l}.mlp.up_proj.weight",
    "layers.{l}.mlp.down_proj.weight",
    "layers.{l}.attention_conv.base_kernel",
    "layers.{l}.attention_conv.kernel_projection.weight",
    "layers.{l}.mlp_conv.base_kernel",
    "layers.{l}.mlp_conv.kernel_projection.weight",
]

_NORM_RE = re.compile(
    r"^(layers\.\d+\.(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
    r"post_feedforward_layernorm)|norm)\.weight$"
)
_LINEAR_RE = re.compile(
    r"^(embed_tokens|lm_head|layers\.\d+\.(self_attn\.(q|k|v|o|gate)_proj|mlp\.(gate|up|down)_proj))"
    r"\.(?P<sfx>weight|weight_scale|weight_scale_2|input_scale)$"
)
_ASST_BF16_RE = re.compile(
    r"^(hidden_norm\.weight|norm\.weight|"
    r"candidate_selector\.(hidden_projection\.weight|predecessor_codebook|successor_codebook)|"
    r"layers\.\d+\.(input_layernorm\.weight|post_attention_layernorm\.weight|"
    r"self_attn\.(q|k)_norm\.weight|"
    r"(attention|mlp)_conv\.(base_kernel|kernel_projection\.weight)))$"
)
_ASST_LINEAR_RE = re.compile(
    r"^(fc|layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj))"
    r"\.(?P<sfx>weight|weight_scale|weight_scale_2|input_scale)$"
)
_IGNORED_RE = re.compile(r"(^|\.)(rotary_emb\.|inv_freq$)")
_LAYER_IDX_RE = re.compile(r"^layers\.(\d+)\.")

ST_DTYPES: dict[str, tuple[int, int]] = {
    "F32": (df.DTypeId.F32, 4),
    "BF16": (df.DTypeId.BF16, 2),
    "F16": (df.DTypeId.F16, 2),
    "U8": (df.DTypeId.U8, 1),
    "I8": (df.DTypeId.I8, 1),
    "I32": (df.DTypeId.I32, 4),
    "F8_E4M3": (df.DTypeId.FP8_E4M3, 1),
}


class PackError(ValueError):
    """Invalid checkpoint / unsupported shape / bad option / failed verification."""


# ---------------------------------------------------------------------------
# NVFP4 codecs (stdlib)
# ---------------------------------------------------------------------------
def e2m1_encode(v: float) -> int:
    """Nearest E2M1 code (sign-magnitude) for a float."""
    sign = 8 if (v < 0 or (v == 0 and math.copysign(1.0, v) < 0)) else 0
    a = abs(v)
    best, bd = 0, float("inf")
    for i in range(8):
        d = abs(a - E2M1_LUT[i])
        if d < bd:
            best, bd = i, d
    return sign | best


def pack_nibbles(codes: Sequence[int]) -> bytes:
    """4-bit codes -> bytes; low nibble = even index, high nibble = odd index."""
    if len(codes) % 2:
        raise ValueError("odd number of nibbles")
    return bytes((codes[i] & 0xF) | ((codes[i + 1] & 0xF) << 4) for i in range(0, len(codes), 2))


def unpack_nibbles(data: bytes) -> list[int]:
    out: list[int] = []
    for b in data:
        out.append(b & 0xF)
        out.append(b >> 4)
    return out


def e4m3_decode(b: int) -> float:
    s = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 7
    if e == 15 and m == 7:
        return float("nan")
    if e == 0:
        return s * (m / 8.0) * 2.0 ** -6
    return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)


def e4m3_encode(v: float) -> int:
    """Nearest finite E4M3 code (avoids NaN codes 0x7F / 0xFF)."""
    sign = 0x80 if v < 0 else 0
    a = abs(v)
    best, bd = 0, float("inf")
    for c in range(0x7F):  # 0x7F is NaN
        d = abs(e4m3_decode(c) - a)
        if d < bd:
            best, bd = c, d
    return sign | best


# ---------------------------------------------------------------------------
# safetensors
# ---------------------------------------------------------------------------
@dataclass
class SrcTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    path: Path
    begin: int   # absolute file offset
    nbytes: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def read_safetensors_header(
    path: Path,
    *,
    skip_prefixes: tuple[str, ...] = VISION_PREFIXES,
) -> list[SrcTensor]:
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise PackError(f"{path}: truncated safetensors file")
        (hlen,) = struct.unpack("<Q", raw_len)
        if hlen > size - 8 or hlen > (1 << 30):
            raise PackError(f"{path}: bad safetensors header length {hlen}")
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    base = 8 + hlen
    out = []
    for name, v in hdr.items():
        if name == "__metadata__" or (skip_prefixes and name.startswith(skip_prefixes)):
            continue
        dt = v["dtype"]
        if dt not in ST_DTYPES:
            raise PackError(f"{path}: tensor {name}: unsupported dtype {dt}")
        shape = tuple(int(x) for x in v["shape"])
        b, e = (int(x) for x in v["data_offsets"])
        if e - b != ST_DTYPES[dt][1] * math.prod(shape) or b < 0 or base + e > size:
            raise PackError(f"{path}: tensor {name}: data_offsets inconsistent with shape/dtype/file size")
        out.append(SrcTensor(name, dt, shape, path, base + b, e - b))
    return out


def read_bytes(t: SrcTensor) -> bytes:
    with open(t.path, "rb") as f:
        f.seek(t.begin)
        return f.read(t.nbytes)


def read_scalar_f32(t: SrcTensor) -> float:
    """`weight_scale_2` / `input_scale`: F32 scalar `[]` or `[1]` -> float."""
    if t.dtype != "F32" or t.numel != 1 or t.shape not in ((), (1,)):
        raise PackError(
            f"{t.name}: expected a single F32 value (shape [] or [1]), got {t.dtype}{list(t.shape)}"
        )
    return struct.unpack("<f", read_bytes(t))[0]


def index_checkpoint(
    input_dir: Path,
    *,
    skip_prefixes: tuple[str, ...] = VISION_PREFIXES,
) -> tuple[dict[str, SrcTensor], bytes]:
    """Map tensor name -> SrcTensor via model.safetensors.index.json (or a lone model.safetensors)."""
    idx = input_dir / "model.safetensors.index.json"
    if idx.exists():
        raw = idx.read_bytes()
        wm = json.loads(raw.decode("utf-8")).get("weight_map")
        if not isinstance(wm, dict):
            raise PackError(f"{idx}: missing weight_map")
        shards = sorted(set(wm.values()))
    elif (input_dir / "model.safetensors").exists():
        raw, wm, shards = b"", None, ["model.safetensors"]
    else:
        raise PackError(f"{input_dir}: no model.safetensors.index.json / model.safetensors")
    tensors: dict[str, SrcTensor] = {}
    for sh in shards:
        for t in read_safetensors_header(input_dir / sh, skip_prefixes=skip_prefixes):
            if t.name in tensors:
                raise PackError(f"duplicate tensor {t.name}")
            if wm is not None and wm.get(t.name) != sh:
                raise PackError(f"{t.name}: found in {sh} but index says {wm.get(t.name)}")
            tensors[t.name] = t
    if wm is not None:
        expected = {n for n in wm if not (skip_prefixes and n.startswith(skip_prefixes))}
        missing = sorted(expected - set(tensors))
        if missing:
            raise PackError(f"index lists tensors absent from shards: {missing[:5]}")
    return tensors, raw


# ---------------------------------------------------------------------------
# Config / metadata
# ---------------------------------------------------------------------------
DEFAULT_CFG: dict[str, Any] = {
    "vocab_size": 202048,
    "hidden_size": 6656,
    "num_hidden_layers": 52,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "sliding_window": 2048,
    "intermediate_size": 19968,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "final_logit_softcapping": 20.0,
    "rope_theta": 500000.0,
    "qk_scale_factor": 3.87,
    "output_multiplier": 0.19611613513818404,
    "bos_token_id": 200000,
    "eos_token_id": 200001,
    "eom_token_id": 200007,
    "eot_token_id": 200008,
    "pad_token_id": 200018,
    "start_token_id": 200022,
    "message_token_id": 200023,
    "dflash_mask_token_id": 201818,
    "max_position_embeddings": 1048576,
}

DEFAULT_ASSISTANT_CFG: dict[str, Any] = {
    "vocab_size": 202048,
    "hidden_size": 6656,
    "num_hidden_layers": 5,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "sliding_window": 2048,
    "intermediate_size": 19968,
    "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0,
    "max_position_embeddings": 1048576,
    "num_target_layers": 52,
    "is_causal": False,
    "bos_token_id": 200000,
    "eos_token_id": [200001, 200008],
    "pad_token_id": 200018,
    "dflash_config": {
        "block_size": 16,
        "mask_token_id": 201818,
        "target_layer_ids": [1, 13, 25, 37, 49],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    },
}


def _normalize_eos(val: Any, fallback_eom_eot: tuple[int, ...] = ()) -> tuple[int, list[int]]:
    if isinstance(val, list):
        ids = [int(x) for x in val]
        if not ids:
            raise PackError("eos_token_id list must be non-empty")
        return ids[0], ids
    eos = int(val)
    stops = [eos]
    for extra in fallback_eom_eot:
        if extra not in stops:
            stops.append(extra)
    return eos, stops


def _extract_rope_theta(raw: dict[str, Any], default: float) -> float:
    if "rope_theta" in raw and raw["rope_theta"] is not None:
        return float(raw["rope_theta"])
    rp = raw.get("rope_parameters")
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    return float(default)


def detect_checkpoint_kind(input_dir: Path) -> str:
    """Return `target` or `assistant` based on `config.json`."""
    p = input_dir / "config.json"
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        archs = raw.get("architectures") or []
        if "DFlash2DraftModel" in archs or "dflash_config" in raw:
            return BUNDLE_KIND_ASSISTANT
    return BUNDLE_KIND_TARGET


def load_config(input_dir: Path, overrides: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Contract defaults, overridden by config.json (nested `text_config` flattened on top), then `overrides`."""
    cfg = dict(DEFAULT_CFG)
    p = input_dir / "config.json"
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in raw.items() if k != "text_config"})
        tc = raw.get("text_config") or {}
        cfg.update(tc)
        if "rope_theta" not in tc and "rope_theta" not in raw:
            cfg["rope_theta"] = _extract_rope_theta(tc if "rope_parameters" in tc else raw, DEFAULT_CFG["rope_theta"])
    cfg.update(overrides or {})
    return cfg


def load_assistant_config(input_dir: Path, overrides: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """DFlash-2 assistant defaults, overridden by `config.json` (merging `dflash_config`), then `overrides`."""
    cfg = dict(DEFAULT_ASSISTANT_CFG)
    dfc = dict(DEFAULT_ASSISTANT_CFG["dflash_config"])
    p = input_dir / "config.json"
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in raw.items() if k != "dflash_config"})
        if isinstance(raw.get("dflash_config"), dict):
            dfc.update(raw["dflash_config"])
        cfg["rope_theta"] = _extract_rope_theta(raw, DEFAULT_ASSISTANT_CFG["rope_theta"])
    if overrides:
        for k, v in overrides.items():
            if k == "dflash_config" and isinstance(v, dict):
                dfc.update(v)
            else:
                cfg[k] = v
    cfg["dflash_config"] = dfc
    if not dfc.get("target_layer_ids"):
        raise PackError("assistant dflash_config.target_layer_ids must be non-empty")
    if int(cfg["hidden_size"]) % int(dfc["conv_group_size"]) != 0:
        raise PackError("assistant hidden_size must be divisible by conv_group_size")
    return cfg


def derive_layer_info(cfg: dict[str, Any], num_layers: int) -> tuple[list[str], list[float]]:
    lt = cfg.get("layer_types")
    if not lt:
        lt = ["full_attention" if l % 4 == 3 else "sliding_attention" for l in range(num_layers)]
    if len(lt) != num_layers:
        raise PackError(f"layer_types has {len(lt)} entries, expected {num_layers}")
    theta = float(cfg["rope_theta"])
    lrt = cfg.get("layer_rope_theta")
    if not lrt:
        lrt = [0.0 if t == "full_attention" else theta for t in lt]  # NoPE on full layers
    if len(lrt) != num_layers:
        raise PackError(f"layer_rope_theta has {len(lrt)} entries, expected {num_layers}")
    return list(lt), [float(x) for x in lrt]


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
@dataclass
class PlanItem:
    name: str                       # canonical
    kind: str                       # "nvfp4" | "bf16"
    shape: tuple[int, ...]          # logical (N, K) for nvfp4
    main: SrcTensor
    scale: Optional[SrcTensor] = None
    scalar_scale: float = 1.0
    input_scale: Optional[float] = None
    data_offset: int = 0
    aux_offset: int = 0


def canonical_name(src: str) -> Optional[str]:
    if src.startswith(LM_PREFIX):
        return src[len(LM_PREFIX):]
    if src.startswith("lm_head."):
        return src
    return None


def sort_key(name: str) -> tuple[int, int, str]:
    m = _LAYER_IDX_RE.match(name)
    if name.startswith(("embed_tokens", "fc.", "hidden_norm")):
        return (0, 0, name)
    if m:
        return (1, int(m.group(1)), name)
    return (2, 0 if name.startswith("norm") else 1, name)


def _plan_nvfp4_group(base: str, g: dict[str, SrcTensor]) -> PlanItem:
    name = base + ".weight"
    miss = [s for s in ("weight", "weight_scale", "weight_scale_2") if s not in g]
    if miss:
        raise PackError(f"{base}: missing {miss}")
    w, s = g["weight"], g["weight_scale"]
    if w.dtype != "U8" or len(w.shape) != 2:
        raise PackError(f"{name}: weight must be U8 [N, K/2], got {w.dtype}{list(w.shape)}")
    n, kh = w.shape
    k = kh * 2
    if k % NVFP4_GROUP:
        raise PackError(f"{name}: K={k} not divisible by {NVFP4_GROUP}")
    if s.dtype != "F8_E4M3" or s.shape != (n, k // NVFP4_GROUP):
        raise PackError(
            f"{name}: weight_scale must be F8_E4M3 [{n}, {k // NVFP4_GROUP}], got {s.dtype}{list(s.shape)}"
        )
    ws2 = read_scalar_f32(g["weight_scale_2"])
    if not math.isfinite(ws2) or ws2 <= 0.0:
        raise PackError(f"{name}: weight_scale_2 must be finite and > 0, got {ws2!r}")
    isc = read_scalar_f32(g["input_scale"]) if "input_scale" in g else None
    if isc is not None and not math.isfinite(isc):
        raise PackError(f"{name}: input_scale must be finite, got {isc!r}")
    return PlanItem(name, "nvfp4", (n, k), w, s, ws2, isc)


def plan_items(
    tensors: dict[str, SrcTensor],
    num_layers: int,
    *,
    skip_unknown: bool = False,
    cfg: Optional[dict[str, Any]] = None,
) -> list[PlanItem]:
    groups: dict[str, dict[str, SrcTensor]] = {}
    norms: dict[str, SrcTensor] = {}
    unknown: list[str] = []
    for src, t in tensors.items():
        if src.startswith(VISION_PREFIXES):
            continue
        cn = canonical_name(src)
        if cn is None:
            unknown.append(src)
            continue
        m = _LINEAR_RE.match(cn)
        if m:
            groups.setdefault(cn[: -len(m.group("sfx")) - 1], {})[m.group("sfx")] = t
        elif _NORM_RE.match(cn):
            norms[cn] = t
        elif _IGNORED_RE.search(cn):
            continue
        else:
            unknown.append(src)
    if unknown and not skip_unknown:
        raise PackError(f"unrecognised tensors (use --skip-unknown to drop): {sorted(unknown)[:8]}")

    items: list[PlanItem] = [_plan_nvfp4_group(base, g) for base, g in groups.items()]
    for cn, t in norms.items():
        if t.dtype != "BF16" or len(t.shape) != 1:
            raise PackError(f"{cn}: norm must be BF16 [H], got {t.dtype}{list(t.shape)}")
        items.append(PlanItem(cn, "bf16", t.shape, t))
    items.sort(key=lambda i: sort_key(i.name))

    by_name = {i.name: i for i in items}
    need = ["embed_tokens.weight", "lm_head.weight", "norm.weight"]
    for l in range(num_layers):
        need += [x.replace("{l}", str(l)) for x in CANONICAL_SCHEMA[3:]]
    missing = [n for n in need if n not in by_name]
    if missing:
        raise PackError(f"missing {len(missing)} required tensors, e.g. {missing[:5]}")
    extra = sorted(
        {
            int(m.group(1))
            for i in items
            for m in [_LAYER_IDX_RE.match(i.name)]
            if m and int(m.group(1)) >= num_layers
        }
    )
    if extra:
        raise PackError(f"checkpoint has layers beyond num_hidden_layers={num_layers}: {extra[:5]}")

    if cfg is not None:
        H = int(cfg["hidden_size"])
        I = int(cfg["intermediate_size"])
        Hq = int(cfg["num_attention_heads"])
        Hkv = int(cfg["num_key_value_heads"])
        Dh = int(cfg["head_dim"])
        V = int(cfg["vocab_size"])
        expected_shapes: dict[str, tuple[int, ...]] = {
            "embed_tokens.weight": (V, H),
            "lm_head.weight": (V, H),
            "norm.weight": (H,),
        }
        for l in range(num_layers):
            p = f"layers.{l}."
            expected_shapes.update(
                {
                    p + "input_layernorm.weight": (H,),
                    p + "post_attention_layernorm.weight": (H,),
                    p + "pre_feedforward_layernorm.weight": (H,),
                    p + "post_feedforward_layernorm.weight": (H,),
                    p + "self_attn.q_proj.weight": (Hq * Dh, H),
                    p + "self_attn.k_proj.weight": (Hkv * Dh, H),
                    p + "self_attn.v_proj.weight": (Hkv * Dh, H),
                    p + "self_attn.gate_proj.weight": (Hq * Dh, H),
                    p + "self_attn.o_proj.weight": (H, Hq * Dh),
                    p + "mlp.gate_proj.weight": (I, H),
                    p + "mlp.up_proj.weight": (I, H),
                    p + "mlp.down_proj.weight": (H, I),
                }
            )
        for name, want in expected_shapes.items():
            got = by_name[name].shape
            if got != want:
                raise PackError(f"{name}: expected logical shape {want}, got {got}")
    return items


def plan_assistant_items(
    tensors: dict[str, SrcTensor], cfg: dict[str, Any], *, skip_unknown: bool = False
) -> list[PlanItem]:
    num_layers = int(cfg["num_hidden_layers"])
    groups: dict[str, dict[str, SrcTensor]] = {}
    bf16s: dict[str, SrcTensor] = {}
    unknown: list[str] = []
    for src, t in tensors.items():
        m = _ASST_LINEAR_RE.match(src)
        if m:
            groups.setdefault(src[: -len(m.group("sfx")) - 1], {})[m.group("sfx")] = t
        elif _ASST_BF16_RE.match(src):
            bf16s[src] = t
        elif _IGNORED_RE.search(src):
            continue
        else:
            unknown.append(src)
    if unknown and not skip_unknown:
        raise PackError(f"unrecognised assistant tensors (use --skip-unknown to drop): {sorted(unknown)[:8]}")

    items: list[PlanItem] = [_plan_nvfp4_group(base, g) for base, g in groups.items()]
    for cn, t in bf16s.items():
        if t.dtype != "BF16":
            raise PackError(f"{cn}: assistant tensor must be BF16, got {t.dtype}{list(t.shape)}")
        items.append(PlanItem(cn, "bf16", t.shape, t))
    items.sort(key=lambda i: sort_key(i.name))

    by_name = {i.name: i for i in items}
    need = list(CANONICAL_ASSISTANT_SCHEMA[:6])
    for l in range(num_layers):
        need += [x.replace("{l}", str(l)) for x in CANONICAL_ASSISTANT_SCHEMA[6:]]
    missing = [n for n in need if n not in by_name]
    if missing:
        raise PackError(f"missing {len(missing)} required assistant tensors, e.g. {missing[:5]}")
    extra = sorted(
        {
            int(m.group(1))
            for i in items
            for m in [_LAYER_IDX_RE.match(i.name)]
            if m and int(m.group(1)) >= num_layers
        }
    )
    if extra:
        raise PackError(f"assistant checkpoint has layers beyond num_hidden_layers={num_layers}: {extra[:5]}")

    # Validate logical shapes against config.
    H = int(cfg["hidden_size"])
    I = int(cfg["intermediate_size"])
    Hq = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    Dh = int(cfg["head_dim"])
    V = int(cfg["vocab_size"])
    dfc = cfg["dflash_config"]
    T = len(dfc["target_layer_ids"])
    Kc = int(dfc["conv_kernel_size"])
    G = H // int(dfc["conv_group_size"])
    Kp = 2 * Kc * G
    R = int(dfc["selector_rank"])
    expected_shapes: dict[str, tuple[int, ...]] = {
        "fc.weight": (H, T * H),
        "hidden_norm.weight": (H,),
        "norm.weight": (H,),
        "candidate_selector.hidden_projection.weight": (R, H),
        "candidate_selector.predecessor_codebook": (V, R),
        "candidate_selector.successor_codebook": (V, R),
    }
    for l in range(num_layers):
        p = f"layers.{l}."
        expected_shapes.update(
            {
                p + "input_layernorm.weight": (H,),
                p + "post_attention_layernorm.weight": (H,),
                p + "self_attn.q_norm.weight": (Dh,),
                p + "self_attn.k_norm.weight": (Dh,),
                p + "self_attn.q_proj.weight": (Hq * Dh, H),
                p + "self_attn.k_proj.weight": (Hkv * Dh, H),
                p + "self_attn.v_proj.weight": (Hkv * Dh, H),
                p + "self_attn.o_proj.weight": (H, Hq * Dh),
                p + "mlp.gate_proj.weight": (I, H),
                p + "mlp.up_proj.weight": (I, H),
                p + "mlp.down_proj.weight": (H, I),
                p + "attention_conv.base_kernel": (2, Kc, H),
                p + "attention_conv.kernel_projection.weight": (Kp, H),
                p + "mlp_conv.base_kernel": (2, Kc, H),
                p + "mlp_conv.kernel_projection.weight": (Kp, H),
            }
        )
    for name, want in expected_shapes.items():
        got = by_name[name].shape
        if got != want:
            raise PackError(f"{name}: expected logical shape {want}, got {got}")
    return items


# ---------------------------------------------------------------------------
# Metadata builders (strictly passing src/format/json_meta.cpp)
# ---------------------------------------------------------------------------
def _nvfp4_format_details() -> dict[str, Any]:
    return {
        "dtype": "FP4_E2M1_PACKED",
        "quant_kind": "NVFP4_G16",
        "group_size": NVFP4_GROUP,
        "shape": "logical [N, K]; main bytes U8 [N, K/2] (low nibble = even k)",
        "aux": "F8_E4M3 [N, K/16] block scales",
        "scalar_scale": "weight_scale_2 (F32)",
        "dequant": "e2m1 * fp8_e4m3(aux[n, k//16]) * scalar_scale",
    }


def build_metadata(
    items: list[PlanItem],
    cfg: dict[str, Any],
    layer_types: list[str],
    lrt: list[float],
    source_index_sha256: str,
) -> dict[str, Any]:
    local = sum(1 << l for l, t in enumerate(layer_types) if t != "full_attention")
    eos_id, stop_ids = _normalize_eos(cfg["eos_token_id"], (int(cfg["eot_token_id"]),))
    return {
        "schema": BUNDLE_JSON_SCHEMA,
        "family": FAMILY_NAME,
        "family_config_version": FAMILY_CONFIG_VERSION,
        "bundle_kind": BUNDLE_KIND_TARGET,
        "tokenizer": {
            "kind": TOKENIZER_KIND_NAME,
            "vocab_size": int(cfg["vocab_size"]),
            "bos_id": int(cfg["bos_token_id"]),
            "eos_id": eos_id,
            "stop_ids": stop_ids,
            "eom_id": int(cfg["eom_token_id"]),
            "eot_id": int(cfg["eot_token_id"]),
            "pad_id": int(cfg["pad_token_id"]),
            "start_id": int(cfg["start_token_id"]),
            "message_id": int(cfg["message_token_id"]),
            "dflash_mask_id": int(cfg.get("dflash_mask_token_id", 201818)),
        },
        "dims": {
            "vocab_size": int(cfg["vocab_size"]),
            "hidden_size": int(cfg["hidden_size"]),
            "num_hidden_layers": len(layer_types),
            "num_layers": len(layer_types),
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
            "sliding_window": int(cfg["sliding_window"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "output_multiplier": float(cfg["output_multiplier"]),
            "qk_scale_factor": float(cfg["qk_scale_factor"]),
            "post_norm_eps": float(cfg["post_norm_eps"]),
            "rms_norm_eps": float(cfg["rms_norm_eps"]),
            "final_logit_softcapping": float(cfg["final_logit_softcapping"]),
            "final_logit_softcap": float(cfg["final_logit_softcapping"]),
            "rope_theta": float(cfg["rope_theta"]),
            "max_position_embeddings": int(cfg["max_position_embeddings"]),
            "layer_types": layer_types,
            "layer_rope_theta": lrt,
            "local_layer_mask_u64": local,
            "tie_word_embeddings": False,
        },
        "input_scales": {i.name: i.input_scale for i in items if i.input_scale is not None},
        "format_details": {
            "tensor_names": CANONICAL_SCHEMA,
            "nvfp4_encoding": _nvfp4_format_details(),
            "norms": "BF16 verbatim; norm.weight standard (x*w), layer norms centered (x*(1+w))",
            "skipped_prefixes": list(VISION_PREFIXES),
        },
        "hashes": {"tensor_xxh64": "zero", "model_fp": "zero"},
        "source_index_sha256": source_index_sha256,
    }


def build_assistant_metadata(
    items: list[PlanItem],
    cfg: dict[str, Any],
    source_index_sha256: str,
) -> dict[str, Any]:
    dfc = cfg["dflash_config"]
    eos_id, stop_ids = _normalize_eos(cfg["eos_token_id"])
    num_layers = int(cfg["num_hidden_layers"])
    return {
        "schema": BUNDLE_JSON_SCHEMA,
        "family": FAMILY_NAME,
        "family_config_version": FAMILY_CONFIG_VERSION,
        "bundle_kind": BUNDLE_KIND_ASSISTANT,
        "tokenizer": {
            "kind": TOKENIZER_KIND_NAME,
            "vocab_size": int(cfg["vocab_size"]),
            "bos_id": int(cfg["bos_token_id"]),
            "eos_id": eos_id,
            "stop_ids": stop_ids,
            "pad_id": int(cfg["pad_token_id"]),
            "dflash_mask_id": int(dfc["mask_token_id"]),
        },
        "dims": {
            "vocab_size": int(cfg["vocab_size"]),
            "hidden_size": int(cfg["hidden_size"]),
            "num_hidden_layers": num_layers,
            "num_layers": num_layers,
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
            "sliding_window": int(cfg["sliding_window"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "rms_norm_eps": float(cfg["rms_norm_eps"]),
            "rope_theta": float(cfg["rope_theta"]),
            "max_position_embeddings": int(cfg["max_position_embeddings"]),
            "num_target_layers": int(cfg["num_target_layers"]),
            "is_causal": bool(cfg.get("is_causal", False)),
            "use_sliding_window": bool(cfg.get("use_sliding_window", True)),
            "max_window_layers": int(cfg.get("max_window_layers", num_layers)),
            "layer_types": list(cfg.get("layer_types") or ["sliding_attention"] * num_layers),
            "tie_word_embeddings": False,
        },
        "dflash_config": {
            "block_size": int(dfc["block_size"]),
            "mask_token_id": int(dfc["mask_token_id"]),
            "target_layer_ids": [int(x) for x in dfc["target_layer_ids"]],
            "conv_kernel_size": int(dfc["conv_kernel_size"]),
            "conv_group_size": int(dfc["conv_group_size"]),
            "selector_rank": int(dfc["selector_rank"]),
            "selector_top_k": int(dfc["selector_top_k"]),
        },
        "input_scales": {i.name: i.input_scale for i in items if i.input_scale is not None},
        "format_details": {
            "tensor_names": CANONICAL_ASSISTANT_SCHEMA,
            "nvfp4_encoding": _nvfp4_format_details(),
            "norms": "BF16 verbatim; all assistant norms standard (x*w)",
        },
        "hashes": {"tensor_xxh64": "zero", "model_fp": "zero"},
        "source_index_sha256": source_index_sha256,
    }


# ---------------------------------------------------------------------------
# Streaming writer
# ---------------------------------------------------------------------------
@dataclass
class Layout:
    descs: list[df.DynamoTensorDesc]
    header: df.DynamoHeader
    json_raw: bytes


def compute_layout(
    items: list[PlanItem],
    meta: dict[str, Any],
    source_sha256: bytes,
    *,
    draft_tier: int = DRAFT_TIER_NONE,
) -> Layout:
    cursor = 0
    descs = []
    for it in items:
        it.data_offset = df.align_up(cursor, df.DYNAMO_TENSOR_ALIGN)
        cursor = it.data_offset + it.main.nbytes
        aux_off = aux_bytes = 0
        if it.scale is not None:
            it.aux_offset = aux_off = df.align_up(cursor, df.DYNAMO_TENSOR_ALIGN)
            aux_bytes = it.scale.nbytes
            cursor = aux_off + aux_bytes
        nv = it.kind == "nvfp4"
        descs.append(
            df.DynamoTensorDesc(
                name=it.name,
                dtype=df.DTypeId.FP4_E2M1_PACKED if nv else df.DTypeId.BF16,
                quant_kind=df.QuantKind.NVFP4_G16 if nv else df.QuantKind.NONE,
                shape=tuple(it.shape),
                data_offset=it.data_offset,
                byte_length=it.main.nbytes,
                group_size=NVFP4_GROUP if nv else 0,
                aux_offset=aux_off,
                aux_bytes=aux_bytes,
                scalar_scale=it.scalar_scale,
            )
        )
    json_raw = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
    table_bytes = len(items) * df.DYNAMO_TENSOR_DESC_BYTES
    data_offset = df.align_up(df.DYNAMO_HEADER_BYTES + table_bytes + len(json_raw), df.DYNAMO_PAGE_ALIGN)
    data_bytes = df.align_up(cursor, df.DYNAMO_PAGE_ALIGN)
    # DynamoModelDims is strictly all-zero for Muse-Glimmer `.dynamo` v2 bundles.
    header = df.DynamoHeader(
        format_version=df.FORMAT_VERSION_V2,
        weight_tier=WEIGHT_TIER_NVFP4,
        draft_tier=draft_tier,
        model_family=df.ModelFamily.MUSE_GLIMMER,
        tokenizer_kind=df.TokenizerKind.MUSE_GLIMMER_HF_JSON,
        num_tensors=len(items),
        table_offset=df.DYNAMO_HEADER_BYTES,
        table_bytes=table_bytes,
        json_meta_offset=df.DYNAMO_HEADER_BYTES + table_bytes,
        json_meta_bytes=len(json_raw),
        data_offset=data_offset,
        data_bytes=data_bytes,
        total_file_bytes=data_offset + data_bytes,
        source_sha256=source_sha256,
        dims=df.DynamoModelDims(),
        unwired_data_offset=0,
        unwired_data_bytes=0,
    )
    return Layout(descs, header, json_raw)


def _copy(src: SrcTensor, out, dest: int) -> None:
    out.seek(dest)
    with open(src.path, "rb") as f:
        f.seek(src.begin)
        left = src.nbytes
        while left:
            buf = f.read(min(CHUNK_BYTES, left))
            if not buf:
                raise PackError(f"{src.path}: unexpected EOF reading {src.name}")
            out.write(buf)
            left -= len(buf)


def _write_layout(output: Path, items: list[PlanItem], lay: Layout) -> df.DynamoHeader:
    base = lay.header.data_offset
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".part")
    try:
        with tmp.open("wb") as f:
            f.write(lay.header.pack())
            for d in lay.descs:
                f.write(d.pack(df.FORMAT_VERSION_V2))
            f.write(lay.json_raw)
            f.write(b"\x00" * (base - f.tell()))
            for it in items:
                _copy(it.main, f, base + it.data_offset)
                if it.scale is not None:
                    _copy(it.scale, f, base + it.aux_offset)
            f.seek(lay.header.total_file_bytes - 1)
            f.write(b"\x00")
        os.replace(tmp, output)
    finally:
        if tmp.exists():
            tmp.unlink()
    return lay.header


def pack(
    input_dir: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    overrides: Optional[dict[str, Any]] = None,
    skip_unknown: bool = False,
) -> df.DynamoHeader:
    """Pack a target `Muse-Glimmer-1.5-30B-NVFP4` HF checkpoint into a `.dynamo` v2 bundle."""
    input_dir, output = Path(input_dir), Path(output)
    tensors, idx_raw = index_checkpoint(input_dir)
    cfg = load_config(input_dir, overrides)
    layer_types, lrt = derive_layer_info(cfg, int(cfg["num_hidden_layers"]))
    items = plan_items(tensors, len(layer_types), skip_unknown=skip_unknown, cfg=cfg)
    idx_sha = hashlib.sha256(idx_raw).hexdigest() if idx_raw else ""
    meta = build_metadata(items, cfg, layer_types, lrt, idx_sha)
    lay = compute_layout(
        items,
        meta,
        bytes.fromhex(idx_sha) if idx_sha else b"\x00" * 32,
        draft_tier=DRAFT_TIER_NONE,
    )
    return _write_layout(output, items, lay)


def pack_assistant(
    input_dir: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    overrides: Optional[dict[str, Any]] = None,
    skip_unknown: bool = False,
) -> df.DynamoHeader:
    """Pack a DFlash-2 assistant HF checkpoint into a sibling `.dynamo` v2 bundle."""
    input_dir, output = Path(input_dir), Path(output)
    tensors, idx_raw = index_checkpoint(input_dir)
    cfg = load_assistant_config(input_dir, overrides)
    items = plan_assistant_items(tensors, cfg, skip_unknown=skip_unknown)
    idx_sha = hashlib.sha256(idx_raw).hexdigest() if idx_raw else ""
    meta = build_assistant_metadata(items, cfg, idx_sha)
    lay = compute_layout(
        items,
        meta,
        bytes.fromhex(idx_sha) if idx_sha else b"\x00" * 32,
        draft_tier=DRAFT_TIER_DFLASH2,
    )
    return _write_layout(output, items, lay)


# ---------------------------------------------------------------------------
# --verify-nvfp4-dequant
# ---------------------------------------------------------------------------
def dequant_rows(it: PlanItem, rows: int, *, apply_scale2: bool = True):
    """Decode the first `rows` rows of an NVFP4 item to a float32 numpy array [rows, K]."""
    import numpy as np

    if it.scale is None:
        raise PackError(f"{it.name}: missing weight_scale")
    n, k = it.shape
    rows = min(rows, n)
    with open(it.main.path, "rb") as f:
        f.seek(it.main.begin)
        q = np.frombuffer(f.read(rows * k // 2), dtype=np.uint8).reshape(rows, k // 2)
    with open(it.scale.path, "rb") as f:
        f.seek(it.scale.begin)
        s = np.frombuffer(f.read(rows * k // NVFP4_GROUP), dtype=np.uint8).reshape(rows, k // NVFP4_GROUP)
    lut = np.array(E2M1_LUT, dtype=np.float32)
    codes = np.empty((rows, k), dtype=np.float32)
    codes[:, 0::2] = lut[q & 0xF]
    codes[:, 1::2] = lut[q >> 4]
    e4 = np.array([e4m3_decode(i) for i in range(256)], dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        w = codes * np.repeat(e4[s], NVFP4_GROUP, axis=1)
        return w * np.float32(it.scalar_scale) if apply_scale2 else w


def verify_dequant(
    items: list[PlanItem],
    layers: Sequence[int],
    rows: int = 64,
    out=None,
    *,
    std_lo: float = 1e-3,
    std_hi: float = 1.0,
) -> bool:
    """Print decoded weight std/min/max/nonfinite; False if any tensor is non-finite or std is out of range."""
    import numpy as np

    out = out or sys.stdout
    prefixes = tuple(f"layers.{l}." for l in layers)
    always = ("embed_tokens.weight", "lm_head.weight", "fc.weight")
    ok = True
    checked = 0
    for it in items:
        if it.kind != "nvfp4" or not (it.name.startswith(prefixes) or it.name in always):
            continue
        checked += 1
        ws2_ok = math.isfinite(it.scalar_scale) and it.scalar_scale != 0.0
        w = dequant_rows(it, rows)
        fin = np.isfinite(w)
        nonfinite = int((~fin).sum())
        std = float(np.std(w[fin])) if fin.any() else float("nan")
        raw_w = dequant_rows(it, rows, apply_scale2=False)
        raw_fin = np.isfinite(raw_w)
        raw_std = float(np.std(raw_w[raw_fin])) if raw_fin.any() else float("nan")
        good = ws2_ok and nonfinite == 0 and math.isfinite(std) and (std_lo <= std <= std_hi)
        ok &= good
        lo, hi = (float(w[fin].min()), float(w[fin].max())) if fin.any() else (float("nan"),) * 2
        print(
            f"{it.name}: rows={w.shape[0]} scale2={it.scalar_scale:.6g} std={std:.6g} "
            f"(no-scale2 std={raw_std:.6g}) min={lo:.6g} max={hi:.6g} nonfinite={nonfinite} "
            f"{'OK' if good else f'SUSPECT (expected finite std in [{std_lo:g}, {std_hi:g}], typical ~0.01..0.05)'}",
            file=out,
        )
    if checked == 0:
        print("SUSPECT: no NVFP4 tensors matched --verify-layers", file=out)
        return False
    return ok


def _default_assistant_output(target_output: Path) -> Path:
    stem = target_output.stem
    suffix = target_output.suffix or ".dynamo"
    return target_output.with_name(f"{stem}-assistant{suffix}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input_dir", help="HF checkpoint dir (model.safetensors.index.json / model.safetensors + config.json)")
    ap.add_argument("-o", "--output", help="output .dynamo path (omit with --verify-nvfp4-dequant for verify-only)")
    ap.add_argument(
        "--kind",
        choices=("auto", BUNDLE_KIND_TARGET, "assistant"),
        default="auto",
        help="checkpoint kind (default: auto-detect from config.json)",
    )
    ap.add_argument(
        "--assistant-dir",
        help="optional DFlash-2 assistant HF checkpoint dir to pack as a sibling .dynamo bundle",
    )
    ap.add_argument(
        "--assistant-output",
        help="output .dynamo path for --assistant-dir (default: <target_stem>-assistant.dynamo)",
    )
    ap.add_argument(
        "--verify-nvfp4-dequant",
        action="store_true",
        help="verify decoded NVFP4 std/min/max/nonfinite (exits non-zero on huge/tiny/NaN/Inf values)",
    )
    ap.add_argument("--verify-layers", default="", help="comma-separated layers to sample (default: 0,mid,last)")
    ap.add_argument("--verify-rows", type=int, default=64)
    ap.add_argument("--skip-unknown", action="store_true", help="drop unrecognised tensors instead of failing")
    a = ap.parse_args(argv)
    if not a.output and not a.verify_nvfp4_dequant and not a.assistant_dir:
        ap.error("need --output, --assistant-dir, and/or --verify-nvfp4-dequant")
    try:
        kind = detect_checkpoint_kind(Path(a.input_dir)) if a.kind == "auto" else a.kind
        is_asst = kind in ("assistant", BUNDLE_KIND_ASSISTANT)

        if a.verify_nvfp4_dequant:
            tensors, _ = index_checkpoint(Path(a.input_dir))
            if is_asst:
                cfg = load_assistant_config(Path(a.input_dir))
                items = plan_assistant_items(tensors, cfg, skip_unknown=a.skip_unknown)
            else:
                cfg = load_config(Path(a.input_dir))
                items = plan_items(tensors, int(cfg["num_hidden_layers"]), skip_unknown=a.skip_unknown, cfg=cfg)
            n_layers = int(cfg["num_hidden_layers"])
            if a.verify_layers:
                layers = [int(x) for x in a.verify_layers.split(",") if x]
            else:
                layers = sorted({0, n_layers // 2, max(0, n_layers - 1)})
            if not verify_dequant(items, layers, a.verify_rows):
                raise PackError("NVFP4 dequant verification failed (non-finite or out-of-range weight std)")

        if a.output:
            if is_asst:
                h = pack_assistant(a.input_dir, a.output, skip_unknown=a.skip_unknown)
            else:
                h = pack(a.input_dir, a.output, skip_unknown=a.skip_unknown)
            print(f"wrote {a.output}: {h.num_tensors} tensors, {h.total_file_bytes} bytes")

        if a.assistant_dir:
            asst_dir = Path(a.assistant_dir)
            if a.verify_nvfp4_dequant:
                tensors_a, _ = index_checkpoint(asst_dir)
                cfg_a = load_assistant_config(asst_dir)
                items_a = plan_assistant_items(tensors_a, cfg_a, skip_unknown=a.skip_unknown)
                nl_a = int(cfg_a["num_hidden_layers"])
                layers_a = sorted({0, nl_a // 2, max(0, nl_a - 1)})
                if not verify_dequant(items_a, layers_a, a.verify_rows):
                    raise PackError("assistant NVFP4 dequant verification failed")
            asst_out = (
                Path(a.assistant_output)
                if a.assistant_output
                else _default_assistant_output(Path(a.output)) if a.output else None
            )
            if asst_out is None:
                raise PackError("--assistant-dir requires --assistant-output or --output")
            ha = pack_assistant(asst_dir, asst_out, skip_unknown=a.skip_unknown)
            print(f"wrote {asst_out}: {ha.num_tensors} tensors, {ha.total_file_bytes} bytes")
    except PackError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

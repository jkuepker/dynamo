"""Packer / reader for the `.dynamo` v2 SoloSpec self-speculative adapter (`kind = "solospec-lora"`).

Tensors (all BF16, row-major): `layers.{l}.{q,k,v,o,gdn_qkv,gdn_z,gdn_out}.lora_A` `[rank, in]` and `.lora_B` `[out, rank]`
(`delta_W = (alpha / rank) * B @ A`). `/solospec/` JSON: `kind, rank, alpha, moe_routing ("shared_only"), skip_layers, layers,
targets, target_config_sha256`. Layers in `skip_layers` carry no adapter tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.common import dynamo_format as df  # noqa: E402
from tools.train.nax_draft16.qat import pack_bf16_np  # noqa: E402

SOLOSPEC_KIND = "solospec-lora"
ATTN_TARGETS = ("q", "k", "v", "o")
GDN_TARGETS = ("gdn_qkv", "gdn_z", "gdn_out")
ALL_TARGETS = ATTN_TARGETS + GDN_TARGETS
MIN_RANK = 4
MAX_RANK = 128
QW4_FLAG_DRAFTER_BUNDLE = 1 << 5  # qwen4_solospec_lora.cpp kQw4FlagDrafterBundle
DEFAULT_MASK_TOKEN_ID = 248077
_NAME_RE = re.compile(r"^layers\.(\d+)\.(q|k|v|o|gdn_qkv|gdn_z|gdn_out)\.lora_([AB])$")


def lora_tensor_name(layer: int, target: str, ab: str) -> str:
    return f"layers.{layer}.{target}.lora_{ab}"


def pack_solospec_lora(
    output_path: str | Path,
    lora: Mapping[str, np.ndarray],
    *,
    rank: int,
    alpha: float,
    skip_layers: Sequence[int] = (),
    num_layers: int = 40,
    moe_routing: str = "shared_only",
    target_config_sha256: str = "0" * 64,
    block_size: int = 16,
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
) -> df.DynamoHeader:
    """Validate and write the adapter bundle. `lora` maps tensor names (see module doc) to float arrays.

    Mirrors `qwen4_solospec_lora.cpp`: header flag `QW4_FLAG_DRAFTER_BUNDLE`; `/solospec/` requires `rank` in 4..128 (multiple
    of 4), `block_size` in 1..16, `mask_token_id >= 0`; every `lora_A` input dim `K` must be a multiple of 4."""
    if not MIN_RANK <= int(rank) <= MAX_RANK or int(rank) % 4:
        raise ValueError(f"rank={rank} must be in [{MIN_RANK}, {MAX_RANK}] and a multiple of 4")
    if not 1 <= int(block_size) <= 16:
        raise ValueError(f"block_size={block_size} must be in [1, 16]")
    if not 0 <= int(mask_token_id) <= 0x7FFFFFFF:
        raise ValueError(f"mask_token_id={mask_token_id} must be in [0, 2^31)")
    if moe_routing != "shared_only":
        raise ValueError(f"moe_routing={moe_routing!r}: only 'shared_only' is supported")
    skip = sorted({int(s) for s in skip_layers})
    if any(not 0 <= s < num_layers for s in skip):
        raise ValueError(f"skip_layers {skip} out of range for num_layers={num_layers}")
    tensors: list[df.TensorInput] = []
    targets_seen: set[tuple[int, str]] = set()
    for name in sorted(lora):
        m = _NAME_RE.match(name)
        if not m:
            raise ValueError(f"unexpected LoRA tensor name {name!r}")
        layer, target, ab = int(m.group(1)), m.group(2), m.group(3)
        if layer >= num_layers:
            raise ValueError(f"{name}: layer {layer} >= num_layers={num_layers}")
        if layer in skip:
            raise ValueError(f"{name}: layer {layer} is in skip_layers")
        w = np.asarray(lora[name], dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"{name}: expected 2-D, got {w.shape}")
        if (ab == "A" and w.shape[0] != rank) or (ab == "B" and w.shape[1] != rank):
            raise ValueError(f"{name}: shape {w.shape} inconsistent with rank={rank}")
        if ab == "A" and w.shape[1] % 4:
            raise ValueError(f"{name}: lora_A input dim K={w.shape[1]} must be a multiple of 4")
        targets_seen.add((layer, target))
        tensors.append(
            df.TensorInput(
                name=name, dtype=int(df.DTypeId.BF16), quant_kind=int(df.QuantKind.NONE),
                shape=tuple(int(x) for x in w.shape), data=pack_bf16_np(w),
            )
        )
    for layer, target in sorted(targets_seen):
        for ab in "AB":
            if lora_tensor_name(layer, target, ab) not in lora:
                raise ValueError(f"layer {layer} target {target}: missing lora_{ab}")
        # a layer is either full attention (q,k,v,o) or GDN (gdn_*): never both
        kinds = {t in GDN_TARGETS for (l2, t) in targets_seen if l2 == layer}
        if len(kinds) > 1:
            raise ValueError(f"layer {layer}: mixes attention and GDN adapters")
    if not tensors:
        raise ValueError("no LoRA tensors")
    meta: dict[str, Any] = {
        "schema": "dynamo.bundle/v2",
        "family": "qwen4",
        "family_config_version": 1,
        "tokenizer": {"kind": "qwen4_hf_tokenizer_json"},
        "solospec": {
            "kind": SOLOSPEC_KIND,
            "rank": int(rank),
            "alpha": float(alpha),
            "moe_routing": moe_routing,
            "block_size": int(block_size),
            "mask_token_id": int(mask_token_id),
            "skip_layers": skip,
            "num_layers": int(num_layers),
            "layers": sorted({l for l, _ in targets_seen}),
            "targets": sorted({t for _, t in targets_seen}),
            "dtype": "bf16",
            "target_config_sha256": target_config_sha256,
        },
    }
    h = hashlib.blake2b(digest_size=32)
    h.update(b"dynamo.solospec.lora_fp")
    for t in tensors:
        h.update(t.name.encode("utf-8"))
        h.update(t.data[:64])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    return df.write_v2_bundle(
        output_path, tensors, model_family=int(df.ModelFamily.QWEN4),
        tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON), weight_tier=0, flags=QW4_FLAG_DRAFTER_BUNDLE,
        dims=None, metadata_json=meta, model_fp=h.digest(),
    )


def read_solospec_lora(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return `(solospec_json, {name: float32 array})` (BF16 widened exactly)."""
    header = df.read_bundle_header(path)
    meta = df.read_json_meta(path, header)
    if not meta or meta.get("solospec", {}).get("kind") != SOLOSPEC_KIND:
        raise ValueError(f"{path}: not a solospec-lora bundle")
    out: dict[str, np.ndarray] = {}
    for d in df.read_tensor_table(path, header):
        raw = df.read_tensor_payload(path, header, d)
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        out[d.name] = u.view(np.float32).reshape(d.shape).copy()
    return meta["solospec"], out


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack a SoloSpec LoRA checkpoint (train_lora.py) into a `.dynamo` v2 adapter")
    ap.add_argument("--ckpt", required=True, help="`solospec_lora_v1` checkpoint (torch) from train_lora.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--mask-token-id", type=int, default=DEFAULT_MASK_TOKEN_ID)
    args = ap.parse_args()
    import torch

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if ck.get("format") != "solospec_lora_v1":
        raise SystemExit(f"{args.ckpt}: not a solospec_lora_v1 checkpoint")
    lora = {k: v.float().numpy() for k, v in ck["lora"].items()}
    hdr = pack_solospec_lora(
        args.out, lora, rank=int(ck["rank"]), alpha=float(ck["alpha"]), skip_layers=ck["skip_layers"],
        num_layers=int(ck.get("num_layers", 40)), target_config_sha256=str(ck.get("target_config_sha256", "0" * 64)),
        block_size=args.block_size, mask_token_id=args.mask_token_id,
    )
    print(f"Packed {args.ckpt} -> {args.out} ({int(hdr.total_file_bytes)} bytes)")


if __name__ == "__main__":
    main()

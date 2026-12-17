#!/usr/bin/env python3
"""Convert `Qwen4-35B-A3B-Dflash2` (HF `model.safetensors` + `config.json`) into a DFlash2-NAX NAX-Draft-16 drafter.

Outputs (either or both):
  * ``--out``        a `.dynamo` v2 NAX-Draft-16 bundle (WHT-INT4 linears, BF16 norms / conv base kernels,
                     `shortlist_head.weight = target lm_head.weight[shortlist_lut]`, `/drafter/` JSON incl. the
                     `direct_kv_ingest` / `use_group_rms` / `has_dyn_conv` / `conv_group_size` / `conv_kp_dim` fields);
  * ``--save-ckpt``  a `nax_draft16_ckpt_v1` PyTorch checkpoint (FP weights, `qat_initialized=False`, step 0) that
                     `train.py --init-ckpt` warm-starts from and `pack_nd16.py --ckpt` packs (byte-identical to ``--out``).

Mapping (the on-disk DFlash2 graph is `src/models/qwen4/qwen4_dflash.cpp`; the candidate selector is dropped):
  layers=5 hidden=2048 heads=16 kv_heads=2 head_dim=128 inter=6144 sliding_window=2048 taps=(19,23,27,31,35)
  pre_mixer=False direct_kv_ingest=True use_group_rms=False has_dyn_conv=True conv_group_size=16 conv_kp_dim=512
  mask_token_id=248077. `base_kernel` `[2, K=2, H]` is flattened C-order to the `[branch][tap][ch]` `[4H]` vector.

Pairing: `target_config_sha256` = SHA-256 of the target's raw `config.json` bytes (never re-serialised), with the
official FP8 checkpoint's hash canonicalised to the base config hash exactly like
`qwen4_dflash.hpp::canonical_target_config_sha256`.

Shortlist: all 33 Qwen4 chat specials (248044..248076), the mask token, the 256 single-byte tokens (ids 0..255) are
always kept; the rest is filled by `--freq-file` rank (JSON `{token_id: count}` / list, or `.npy` counts) or, without
one, by the lowest BPE token ids.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.train.nax_draft16.model import NaxDraft16Spec  # noqa: E402
from tools.train.nax_draft16.pack_nd16 import (  # noqa: E402
    QWEN4_CHAT_SPECIALS,
    build_shortlist_lut,
    pack_nax_draft16_bundle,
)

# Keep in lockstep with `src/models/qwen4/qwen4_dflash.hpp`.
K35B_TARGET_CONFIG_SHA256 = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
K35B_FP8_TARGET_CONFIG_SHA256 = "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f"
DEFAULT_MASK_TOKEN_ID = 248077
SINGLE_BYTE_TOKEN_IDS = tuple(range(256))  # byte-level BPE: ids 0..255 are the 256 single-byte tokens

_LM_HEAD_NAMES = ("lm_head.weight", "model.lm_head.weight", "language_model.lm_head.weight",
                  "model.language_model.lm_head.weight")
_EMBED_NAMES = ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight")


# ------------------------------------------------------------------------------------------------ pairing hash
def canonical_target_config_sha256(sha: str) -> str:
    """Exact twin of the C++ helper: known quantized re-serialisations map to the base config hash."""
    sha = sha.lower()
    return K35B_TARGET_CONFIG_SHA256 if sha == K35B_FP8_TARGET_CONFIG_SHA256 else sha


def target_config_sha256(config_path: str | Path) -> str:
    """SHA-256 of the target `config.json` BYTES (as `qwen4_graph.cpp::target_config_sha256`), canonicalised."""
    return canonical_target_config_sha256(hashlib.sha256(Path(config_path).read_bytes()).hexdigest())


# ------------------------------------------------------------------------------------------------ safetensors
_ST_DTYPES: dict[str, Any] = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}


class SafeTensorsFile:
    """Minimal read-only safetensors reader (u64 LE header length + JSON + raw bytes); rows are gathered via memmap."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with open(self.path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            if hlen <= 0 or hlen > (1 << 28):
                raise ValueError(f"{self.path}: implausible safetensors header length {hlen}")
            header = json.loads(f.read(hlen).decode("utf-8"))
        self.data0 = 8 + int(hlen)
        self.entries: dict[str, dict[str, Any]] = {k: v for k, v in header.items() if k != "__metadata__"}
        self.size = self.path.stat().st_size

    def names(self) -> list[str]:
        return list(self.entries)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(int(x) for x in self.entries[name]["shape"])

    def read(self, name: str, rows: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        """float32 tensor (optionally only `rows` of the leading axis; BF16 widening is exact)."""
        e = self.entries[name]
        dt = str(e["dtype"])
        if dt not in _ST_DTYPES:
            raise ValueError(f"{self.path}:{name}: unsupported dtype {dt} (BF16 / F16 / F32 only)")
        np_dt = _ST_DTYPES[dt]
        shape = self.shape(name)
        lo, hi = (int(x) for x in e["data_offsets"])
        n = int(np.prod(shape, dtype=np.int64)) if shape else 1
        if hi - lo != n * np.dtype(np_dt).itemsize or self.data0 + hi > self.size:
            raise ValueError(f"{self.path}:{name}: data_offsets {lo}..{hi} inconsistent with shape {shape} / file size")
        if n == 0 or not shape:
            raise ValueError(f"{self.path}:{name}: empty / scalar tensors are not supported")
        mm = np.memmap(self.path, dtype=np_dt, mode="r", offset=self.data0 + lo, shape=shape)
        if rows is not None:
            idx = np.asarray(rows, dtype=np.int64)
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= shape[0]):
                raise IndexError(f"{name}: row index outside [0, {shape[0]})")
            arr = np.asarray(mm[idx])
        else:
            arr = np.asarray(mm)
        if dt == "BF16":
            return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return arr.astype(np.float32)


class SafeTensorsDir:
    """A HF checkpoint directory: single `model.safetensors` or sharded via `model.safetensors.index.json`."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._files: dict[str, SafeTensorsFile] = {}
        self._where: dict[str, str] = {}
        index = self.root / "model.safetensors.index.json"
        if index.exists():
            wm = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
            self._where = {str(k): str(v) for k, v in wm.items()}
        else:
            shards = sorted(self.root.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"{self.root}: no model.safetensors / model.safetensors.index.json")
            for sp in shards:
                for n in self._file(sp.name).names():
                    self._where[n] = sp.name

    def _file(self, fname: str) -> SafeTensorsFile:
        if fname not in self._files:
            self._files[fname] = SafeTensorsFile(self.root / fname)
        return self._files[fname]

    def has(self, name: str) -> bool:
        return name in self._where

    def shape(self, name: str) -> tuple[int, ...]:
        return self._file(self._where[name]).shape(name)

    def read(self, name: str, rows: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        if name not in self._where:
            raise KeyError(f"{self.root}: missing tensor {name!r}")
        return self._file(self._where[name]).read(name, rows)


# ------------------------------------------------------------------------------------------------ shortlist
def load_freq_file(path: str | Path, vocab: int) -> np.ndarray:
    """Token frequency counts `int64 [vocab]` from `.npy` (1-D array) or JSON (`{token_id: count}` or a list)."""
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p)
        if arr.ndim != 1:
            raise ValueError(f"{p}: expected a 1-D counts array, got shape {arr.shape}")
        raw = [(i, int(c)) for i, c in enumerate(arr.tolist())]
    else:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            raw = [(i, int(c)) for i, c in enumerate(obj)]
        elif isinstance(obj, dict):
            try:
                raw = [(int(k), int(v)) for k, v in obj.items()]
            except ValueError as exc:
                raise ValueError(f"{p}: JSON keys must be integer token ids ({exc})") from exc
        else:
            raise ValueError(f"{p}: expected a JSON object or list")
    counts = np.zeros(vocab, dtype=np.int64)
    for tid, c in raw:
        if tid < 0:
            raise ValueError(f"{p}: negative token id {tid}")
        if tid >= vocab:
            if c:
                raise ValueError(f"{p}: token id {tid} >= vocab {vocab}")
            continue
        counts[tid] += c
    return counts


def build_dflash2_shortlist(
    vocab: int,
    shortlist_size: int,
    mask_token_id: int,
    freq_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Sorted `uint32 [shortlist_size]` LUT: forced (chat specials + mask + single bytes) then frequency / lowest id."""
    if not 0 <= mask_token_id < vocab:
        raise ValueError(f"mask_token_id={mask_token_id} outside vocab {vocab}")
    forced = tuple(sorted({*QWEN4_CHAT_SPECIALS, int(mask_token_id), *SINGLE_BYTE_TOKEN_IDS}))
    counts = np.zeros(vocab, dtype=np.int64) if freq_counts is None else np.asarray(freq_counts, dtype=np.int64)
    if counts.shape != (vocab,):
        raise ValueError(f"freq counts shape {counts.shape} != ({vocab},)")
    lut = build_shortlist_lut(counts, int(shortlist_size), specials=forced)
    lut_set = set(lut.tolist())
    missing = [t for t in forced if t < vocab and t not in lut_set]
    if missing:  # pragma: no cover - build_shortlist_lut guarantees this
        raise AssertionError(f"forced tokens missing from shortlist: {missing[:8]}")
    return lut


# ------------------------------------------------------------------------------------------------ config / tensors
def drafter_spec_from_config(
    cfg: Mapping[str, Any],
    *,
    target_hidden: int,
    shortlist_size: int,
    block_size: int,
    mask_token_id: int | None,
    target_sha: str,
) -> NaxDraft16Spec:
    dfc = cfg.get("dflash_config", {}) or {}

    def g(key: str, default: Any = None) -> Any:
        return cfg[key] if key in cfg else dfc.get(key, default)

    hidden = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    theta = cfg.get("rope_theta", (cfg.get("rope_parameters") or {}).get("rope_theta", 1.0e7))
    if int(g("conv_kernel_size", 2)) != 2:
        raise ValueError("conv_kernel_size must be 2 (NAX-Draft-16 dyn-conv is the 2-tap form)")
    taps = tuple(int(x) for x in g("target_layer_ids"))
    gsize = int(g("conv_group_size", 16))
    mask_id = int(mask_token_id) if mask_token_id is not None else int(g("mask_token_id", DEFAULT_MASK_TOKEN_ID))
    return NaxDraft16Spec(
        layers=int(cfg["num_hidden_layers"]),
        hidden=hidden,
        heads=heads,
        kv_heads=int(cfg["num_key_value_heads"]),
        head_dim=int(cfg.get("head_dim", hidden // heads)),
        inter=int(cfg["intermediate_size"]),
        block_size=int(block_size),
        shortlist_size=int(shortlist_size),
        sliding_window=int(cfg.get("sliding_window", 2048)),
        rope_theta=float(theta),
        rms_eps=float(cfg.get("rms_norm_eps", 1.0e-6)),
        tap_layers=taps,
        pre_mixer=False,
        target_hidden=int(target_hidden),
        mask_token_id=mask_id,
        target_config_sha256=target_sha,
        direct_kv_ingest=True,
        use_group_rms=False,
        has_dyn_conv=True,
        conv_group_size=gsize,
        conv_kp_dim=4 * (hidden // gsize),
        output_row_offset=1,
    )


def _expect(name: str, got: tuple[int, ...], want: tuple[int, ...]) -> None:
    if tuple(got) != tuple(want):
        raise ValueError(f"{name}: shape {tuple(got)} != expected {tuple(want)}")


def load_drafter_weights(ck: SafeTensorsDir, spec: NaxDraft16Spec) -> dict[str, np.ndarray]:
    """HF DFlash2 tensors -> bundle-named float32 arrays (selector tensors are intentionally not read)."""
    H, I = spec.hidden, spec.inter
    qd, kvd = spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim
    raw: dict[str, np.ndarray] = {}

    def take(name: str, shape: tuple[int, ...], out_name: str | None = None, flat: bool = False) -> None:
        if not ck.has(name):
            raise KeyError(f"drafter checkpoint is missing {name!r}")
        _expect(name, ck.shape(name), shape)
        a = ck.read(name)
        raw[out_name or name] = np.ascontiguousarray(a.reshape(-1) if flat else a)

    take("fc.weight", (H, spec.fusion_in))
    take("hidden_norm.weight", (H,))
    for l in range(spec.layers):
        p = f"layers.{l}."
        take(p + "input_layernorm.weight", (H,))
        take(p + "post_attention_layernorm.weight", (H,))
        take(p + "self_attn.q_norm.weight", (spec.head_dim,))
        take(p + "self_attn.k_norm.weight", (spec.head_dim,))
        take(p + "self_attn.q_proj.weight", (qd, H))
        take(p + "self_attn.k_proj.weight", (kvd, H))
        take(p + "self_attn.v_proj.weight", (kvd, H))
        take(p + "self_attn.o_proj.weight", (H, qd))
        take(p + "mlp.gate_proj.weight", (I, H))
        take(p + "mlp.up_proj.weight", (I, H))
        take(p + "mlp.down_proj.weight", (H, I))
        for tag in ("attention_conv", "mlp_conv"):
            take(p + f"{tag}.kernel_projection.weight", (spec.conv_kp_dim, H))
            take(p + f"{tag}.base_kernel", (2, 2, H), flat=True)  # [branch][tap][ch] C-order == C++ `4H` vector
    take("norm.weight", (H,))
    return raw


def load_lm_head_rows(target_dir: str | Path, lut: np.ndarray, hidden: int) -> tuple[np.ndarray, int]:
    """`lm_head.weight[lut]` (float32 `[S, hidden]`) read through the HF index / memmap, plus the target vocab."""
    tdir = Path(target_dir)
    ck = SafeTensorsDir(tdir)
    name = next((n for n in _LM_HEAD_NAMES if ck.has(n)), None)
    if name is None:
        cfg = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
        tied = bool(cfg.get("tie_word_embeddings", (cfg.get("text_config") or {}).get("tie_word_embeddings", False)))
        name = next((n for n in _EMBED_NAMES if ck.has(n)), None) if tied else None
        if name is None:
            raise KeyError(f"{tdir}: no lm_head.weight (and no tied embed_tokens) in the safetensors index")
    shp = ck.shape(name)
    if len(shp) != 2 or shp[1] != hidden:
        raise ValueError(f"{name}: shape {shp} incompatible with drafter hidden {hidden}")
    vocab = int(shp[0])
    if int(lut.max()) >= vocab:
        raise ValueError(f"shortlist id {int(lut.max())} >= target vocab {vocab}")
    return ck.read(name, rows=np.asarray(lut, dtype=np.int64)), vocab


def _target_vocab(target_dir: str | Path) -> int:
    tdir = Path(target_dir)
    ck = SafeTensorsDir(tdir)
    name = next((n for n in (*_LM_HEAD_NAMES, *_EMBED_NAMES) if ck.has(n)), None)
    if name is None:
        raise KeyError(f"{tdir}: no lm_head / embed_tokens tensor")
    return int(ck.shape(name)[0])


# ------------------------------------------------------------------------------------------------ convert
def convert(
    drafter_dir: str | Path,
    target_dir: str | Path,
    *,
    out: str | Path | None = None,
    save_ckpt: str | Path | None = None,
    shortlist: int = 65536,
    block_size: int = 8,
    freq_file: str | Path | None = None,
    mask_token_id: int | None = None,
) -> dict[str, Any]:
    if out is None and save_ckpt is None:
        raise ValueError("pass out and/or save_ckpt")
    if block_size not in (8, 16):
        raise ValueError(f"block_size must be 8 or 16, got {block_size}")
    ddir, tdir = Path(drafter_dir), Path(target_dir)
    cfg = json.loads((ddir / "config.json").read_text(encoding="utf-8"))
    sha = target_config_sha256(tdir / "config.json")

    dck = SafeTensorsDir(ddir)
    taps = cfg.get("dflash_config", {}).get("target_layer_ids", cfg.get("target_layer_ids"))
    if not taps:
        raise ValueError(f"{ddir}/config.json: missing dflash_config.target_layer_ids")
    fc_shape = dck.shape("fc.weight")
    if fc_shape[1] % len(taps) != 0:
        raise ValueError(f"fc.weight width {fc_shape[1]} is not a multiple of {len(taps)} taps")
    target_hidden = fc_shape[1] // len(taps)

    vocab = _target_vocab(tdir)
    spec = drafter_spec_from_config(
        cfg, target_hidden=target_hidden, shortlist_size=shortlist, block_size=block_size,
        mask_token_id=mask_token_id, target_sha=sha,
    )
    if spec.hidden != target_hidden:
        raise ValueError(f"drafter hidden {spec.hidden} != target hidden {target_hidden}")
    freq = load_freq_file(freq_file, vocab) if freq_file is not None else None
    lut = build_dflash2_shortlist(vocab, shortlist, spec.mask_token_id, freq)

    raw = load_drafter_weights(dck, spec)
    head, _ = load_lm_head_rows(tdir, lut, spec.hidden)
    raw["shortlist_head.weight"] = head

    info: dict[str, Any] = {
        "target_config_sha256": sha, "shortlist": int(shortlist), "block_size": int(block_size),
        "vocab": vocab, "mask_token_id": spec.mask_token_id, "layers": spec.layers, "taps": list(spec.tap_layers),
    }
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        hdr, _ = pack_nax_draft16_bundle(out, spec, raw, lut)
        info["bundle"] = str(out)
        info["bundle_bytes"] = int(hdr.total_file_bytes)
    if save_ckpt is not None:
        import torch

        from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel

        model = NaxDraft16TorchModel(spec)
        model.import_raw(raw)
        payload = {
            "format": "nax_draft16_ckpt_v1",
            "spec": asdict(spec),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "shortlist_lut": torch.from_numpy(np.asarray(lut, dtype=np.int64)),
            "qat_initialized": False,
            "step": 0,
            "best_score": float("inf"),
            "metrics": {},
        }
        Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(save_ckpt) + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(save_ckpt)
        info["ckpt"] = str(save_ckpt)
    return info


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B-Dflash2 -> DFlash2-NAX NAX-Draft-16 (.dynamo / .pt)")
    ap.add_argument("--drafter", required=True, help="HF Dflash2 dir (model.safetensors + config.json)")
    ap.add_argument("--target", required=True, help="HF target dir (config.json + safetensors index with lm_head.weight)")
    ap.add_argument("--out", default="", help="output .dynamo v2 NAX-Draft-16 bundle")
    ap.add_argument("--save-ckpt", default="", help="output nax_draft16_ckpt_v1 .pt (QAT / train.py --init-ckpt warm start)")
    ap.add_argument("--shortlist", type=int, default=65536, help="shortlist size (65536 or 32768)")
    ap.add_argument("--block-size", type=int, default=8, choices=[8, 16])
    ap.add_argument("--freq-file", default="", help="token frequency counts: JSON {id: count} / list, or .npy")
    ap.add_argument("--mask-token-id", type=int, default=None, help="override dflash_config.mask_token_id (248077)")
    args = ap.parse_args(argv)
    if not args.out and not args.save_ckpt:
        ap.error("pass --out and/or --save-ckpt")
    info = convert(
        args.drafter, args.target, out=(args.out or None), save_ckpt=(args.save_ckpt or None),
        shortlist=args.shortlist, block_size=args.block_size, freq_file=(args.freq_file or None),
        mask_token_id=args.mask_token_id,
    )
    print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Attach a trained LiteTree (`.safetensors`, 21 tensors) + `/litetree/` JSON (+ optional Prediction Carry) to an existing
NAX-Draft-16 `.dynamo` v2 drafter bundle WITHOUT touching its quantized tensors.

Every existing tensor descriptor field (dtype, quant kind, layout flags, group size, scalar scale, tensor flags, checksum,
reserved/DynamoQ meta) and payload + aux blob is carried over byte-for-byte; the header fields (family, tiers, flags, dims,
tokenizer kind, source sha) are preserved. `litetree.*` F32 tensors (canonical C++ order) are appended after the last
tensor, `/litetree/` is added to the JSON and `model_fp` is recomputed with the `pack_nd16` algorithm -- so for a
bundle written by `pack_nax_draft16_bundle`, `attach(plain)` is byte-identical to packing with the same LiteTree directly.

    python -m tools.train.solospec.attach_litetree --bundle nd16.dynamo --litetree lt.safetensors --out nd16-lt.dynamo \
        [--carry-topk 8 --carry-beta 0.5] [--fixed-ms 2.0] [--ver-ms-json ver.json] [--replace]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.common import dynamo_format as df  # noqa: E402
from tools.train.solospec import litetree as lt  # noqa: E402


def _model_fp(tensors: Sequence[df.TensorInput]) -> bytes:
    h = hashlib.blake2b(digest_size=32)
    h.update(b"dynamo.nax_draft16.model_fp")
    for t in tensors:
        h.update(t.name.encode("utf-8"))
        h.update(t.data[:64])
    return h.digest()


def attach_litetree(
    bundle_path: str | Path,
    out_path: str | Path,
    weights: dict[str, np.ndarray],
    cfg: lt.LiteTreeConfig,
    policy: lt.PlanPolicy | None = None,
    *,
    carry_topk: int | None = None,
    carry_beta: float | None = None,
    replace: bool = False,
    strict: bool = True,
) -> df.DynamoHeader:
    """Rewrite `bundle_path` -> `out_path` (may be the same file) with the LiteTree / carry additions."""
    lt.validate_weights(weights, cfg)
    hdr = df.read_bundle_header(bundle_path)
    if not hdr.is_v2:
        raise ValueError(f"{bundle_path}: not a .dynamo v2 bundle")
    meta = df.read_json_meta(bundle_path, hdr)
    drafter = (meta or {}).get("drafter")
    if not drafter or drafter.get("kind") != "nax-draft-16":
        raise ValueError(f"{bundle_path}: not a NAX-Draft-16 drafter bundle")
    if int(cfg.d_embed) != int(drafter["hidden"]):
        raise ValueError(f"/litetree/d_embed={cfg.d_embed} must equal /drafter/hidden={drafter['hidden']}")
    if strict and cfg.K != 16:
        raise ValueError(f"/litetree/K={cfg.K}: the engine requires K == 16 (qw4_nd16_shortlist_topk)")
    has_lt = "litetree" in meta or any(d.name.startswith(lt.LITETREE_PREFIX) for d in df.read_tensor_table(bundle_path, hdr))
    if has_lt and not replace:
        raise ValueError(f"{bundle_path}: already carries LiteTree tensors (pass replace=True / --replace)")

    tensors: list[df.TensorInput] = []
    for d in df.read_tensor_table(bundle_path, hdr):
        if d.name.startswith(lt.LITETREE_PREFIX):
            continue  # replaced below
        tensors.append(
            df.TensorInput(
                name=d.name, dtype=d.dtype, quant_kind=d.quant_kind, shape=tuple(d.shape),
                data=df.read_tensor_payload(bundle_path, hdr, d),
                aux=df.read_tensor_payload(bundle_path, hdr, d, aux=True) if d.aux_bytes else None,
                layout_flags=d.layout_flags, group_size=d.group_size, scalar_scale=d.scalar_scale,
                tensor_flags=d.tensor_flags, checksum_xxh64=d.checksum_xxh64, reserved=d.reserved,
            )
        )
    for name, arr in lt.litetree_bundle_tensors(weights, cfg).items():
        a = np.asarray(arr, dtype=np.float32)
        tensors.append(
            df.TensorInput(
                name=name, dtype=int(df.DTypeId.F32), quant_kind=int(df.QuantKind.NONE), shape=tuple(int(x) for x in a.shape),
                data=np.ascontiguousarray(a, dtype="<f4").tobytes(),
            )
        )

    new_meta: dict[str, Any] = json.loads(json.dumps(meta))
    new_meta.pop("litetree", None)
    if carry_topk is not None:
        if not 0 <= int(carry_topk) <= 8:
            raise ValueError(f"carry_topk={carry_topk} must be in [0, 8]")
        new_meta["drafter"]["carry_topk"] = int(carry_topk)
    if carry_beta is not None:
        if not 0.0 <= float(carry_beta) <= 1.0:
            raise ValueError(f"carry_beta={carry_beta} must be in [0, 1]")
        new_meta["drafter"]["carry_beta"] = float(carry_beta)
    new_meta["litetree"] = lt.litetree_json(cfg, policy)

    return df.write_v2_bundle(
        out_path, tensors, model_family=int(hdr.model_family), tokenizer_kind=int(hdr.tokenizer_kind),
        weight_tier=int(hdr.weight_tier), draft_tier=int(hdr.draft_tier), flags=int(hdr.flags), dims=hdr.dims,
        metadata_json=new_meta, model_fp=_model_fp(tensors), source_sha256=hdr.source_sha256,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Attach a LiteTree (+ Prediction Carry) to a NAX-Draft-16 .dynamo bundle")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--litetree", required=True, help="LiteTree .safetensors (train_litetree.py output)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--carry-topk", type=int, default=None)
    ap.add_argument("--carry-beta", type=float, default=None)
    ap.add_argument("--fixed-ms", type=float, default=None, help="override /litetree/fixed_ms")
    ap.add_argument("--ver-ms-json", default="", help="JSON list of 17 floats (ver_ms[R], index 0 unused)")
    ap.add_argument("--min-r", type=int, default=None)
    ap.add_argument("--max-r", type=int, default=None)
    ap.add_argument("--fixed-r", type=int, default=None)
    ap.add_argument("--max-branch-points", type=int, default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--no-strict", dest="strict", action="store_false", default=True)
    a = ap.parse_args(argv)
    w, cfg, pol = lt.import_litetree_full(a.litetree)
    for attr, val in (("fixed_ms", a.fixed_ms), ("min_R", a.min_r), ("max_R", a.max_r), ("fixed_R", a.fixed_r),
                      ("max_branch_points", a.max_branch_points)):
        if val is not None:
            setattr(pol, attr, val)
    if a.ver_ms_json:
        pol.ver_ms = [float(x) for x in json.loads(Path(a.ver_ms_json).read_text())]
    hdr = attach_litetree(a.bundle, a.out, w, cfg, pol, carry_topk=a.carry_topk, carry_beta=a.carry_beta,
                          replace=a.replace, strict=a.strict)
    print(f"Attached LiteTree -> {a.out} ({int(hdr.total_file_bytes)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

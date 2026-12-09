#!/usr/bin/env python3
"""Surgically update `MTP_MODULE` weights inside an existing Qwen4 `.dynamo` v2 bundle.

Supports both FP8 (`pack_qwen4`) and DynamoQ (`pack_dynamoq`) v2 bundles without modifying any trunk
or unwired slab bytes or changing JSON metadata offsets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ is None or __package__ == "":  # pragma: no cover - script entrypoint
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.common import dtypes as dt
from tools.common import dynamo_format as df
from tools.packers.qwen4 import pack_qwen4 as pq
from tools.packers.qwen4 import ple_pack
from tools.packers.qwen4.dynamoq import allocate as al
from tools.packers.qwen4.dynamoq import gptq_ldlq as gq
from tools.packers.qwen4.dynamoq import pack_dynamoq as pd


@dataclass
class PatchedMtpTensor:
    name: str
    dtype: int
    quant_kind: int
    shape: tuple[int, ...]
    group_size: int
    data: bytes
    aux: bytes
    reserved: bytes | None = None


@dataclass
class UpdateMtpReport:
    bundle_path: str
    source_dir: str
    mode: str
    dry_run: bool
    mtp_tensors: int
    changed_tensors: int
    changed_aux: int
    max_bf16_abs_diff: float
    checksums_enabled: bool
    fingerprint_enabled: bool
    old_model_fp: str
    new_model_fp: str


def _infer_dq_routed_bits(descs: list[df.DynamoTensorDesc], mtp_indices: list[int]) -> int:
    for idx in mtp_indices:
        d = descs[idx]
        if ".experts." in d.name and pd.QK_INT8 <= d.quant_kind <= pd.QK_INT2:
            return int(pd.unpack_meta(d.reserved)["bits"])
    return 4


def _build_fp8_mtp(source_dir: Path, *, nan_check: bool = True) -> tuple[pq.Checkpoint, dict[str, PatchedMtpTensor]]:
    plan = pq.build_plan(source_dir, include_mtp=True)
    items: dict[str, PatchedMtpTensor] = {}
    for p in plan.tensors:
        if p.category != pq.CAT_MTP:
            continue
        t = p.tensor
        data_bytes = b"".join(pq._chunks(t.data))
        if nan_check and int(t.dtype) == int(df.DTypeId.FP8_E4M3):
            nans = ple_pack.fp8_nan_count(data_bytes)
            if nans:
                raise AssertionError(f"{t.name}: {nans} E4M3 NaN codes (0x7F/0xFF)")
        aux_bytes = b"".join(pq._chunks(t.aux)) if t.aux is not None else b""
        items[t.name] = PatchedMtpTensor(
            name=t.name,
            dtype=int(t.dtype),
            quant_kind=int(t.quant_kind),
            shape=tuple(int(s) for s in t.shape),
            group_size=int(t.group_size),
            data=data_bytes,
            aux=aux_bytes,
            reserved=None,
        )
    return plan.checkpoint, items


def _build_dynamoq_mtp(
    source_dir: Path,
    *,
    base_seed: int,
    routed_bits: int,
    allow_fp8_source: bool = False,
    row_batch: int = 8192,
) -> tuple[pq.Checkpoint, dict[str, PatchedMtpTensor]]:
    ck = pq.scan_checkpoint(source_dir)
    reader = pd.SourceReader(ck, allow_fp8_source=allow_fp8_source)
    tc = ck.text_config
    num_layers = int(tc["num_hidden_layers"])
    mtp_names = [
        n
        for n in sorted(reader.t, key=pq.natural_key)
        if n.startswith(pq.MTP_PREFIX)
        and not n.endswith(".weight_scale_inv")
        and not ple_pack.PLE_SHARD_RE.match(n)
    ]
    shapes = {n: tuple(reader.t[n].shape) for n in mtp_names}
    fmts = al.plan_formats(shapes, routed_bits=routed_bits)
    out: list[pd.DqTensor] = []

    for n in mtp_names:
        role = al.classify(n)
        fmt = fmts.get(n, al.FMT_BF16)
        if fmt.rotated and role.quantizable:
            N, K = shapes[n]
            ql = pd.quantize_linear(
                pd.source_rows_fn(reader, n),
                (N, K),
                fmt,
                seed=pd.seed_for(role, base_seed),
                H=None,
                row_batch=row_batch,
            )
            t = pd.dq_tensor_for(
                n,
                ql,
                role,
                base_seed=base_seed,
                tensor_flags=int(df.TensorFlags.MTP_MODULE),
                num_layers=num_layers,
            )
            out.append(t)
        else:
            if reader.t[n].dtype == "F8_E4M3":
                raise pd.SourceFormatError(f"{n}: FP8 tensor on the BF16 hard floor (pass a BF16 source)")
            out.append(pd._passthrough(reader, n, tensor_flags=int(df.TensorFlags.MTP_MODULE)))

    # Harmonize routed gate/up scale_dtype per expert just like pack_dynamoq.py.
    fmt_by_shape = {
        (8, 128): al.FMT_INT8,
        (4, 128): al.FMT_INT4,
        (2, 128): al.FMT_INT2,
        (2, 64): al.FMT_INT2_G64,
    }
    gu_pairs: dict[tuple[bool, int | None, int], dict[str, int]] = {}
    for idx, dt_item in enumerate(out):
        r = al.classify(dt_item.name)
        if r.role in ("routed_gate", "routed_up") and r.expert is not None:
            if dt_item.quant_kind in (pd.QK_INT8, pd.QK_INT4, pd.QK_INT2) and dt_item.meta and len(dt_item.meta) == 40:
                gu_pairs.setdefault((r.is_mtp, r.layer, r.expert), {})[r.role] = idx
    for pair in gu_pairs.values():
        gi, ui = pair.get("routed_gate"), pair.get("routed_up")
        if gi is None or ui is None:
            continue
        mg, mu = pd.unpack_meta(out[gi].meta), pd.unpack_meta(out[ui].meta)  # type: ignore[arg-type]
        if mg["bits"] == mu["bits"] and out[gi].group_size == out[ui].group_size and mg["scale_dtype"] != mu["scale_dtype"]:
            for ti, m in ((gi, mg), (ui, mu)):
                if m["scale_dtype"] == int(df.DTypeId.BF16):
                    continue
                cur = out[ti]
                r = al.classify(cur.name)
                fmt = (
                    al.FORMATS[cur.stats["fmt"]]
                    if cur.stats.get("fmt") in al.FORMATS
                    else fmt_by_shape[(m["bits"], cur.group_size)]
                )
                ql = pd.quantize_linear(
                    pd.source_rows_fn(reader, cur.name),
                    cur.shape,
                    fmt,
                    seed=pd.seed_for(r, base_seed),
                    H=None,
                    row_batch=row_batch,
                    scale_dtype=gq.SCALE_BF16,
                )
                out[ti] = pd.dq_tensor_for(
                    cur.name,
                    ql,
                    r,
                    base_seed=base_seed,
                    tensor_flags=cur.tensor_flags,
                    num_layers=num_layers,
                )

    items: dict[str, PatchedMtpTensor] = {}
    for t in out:
        inp = t.as_input()
        data_bytes = b"".join(pq._chunks(inp.data))
        aux_bytes = b"".join(pq._chunks(inp.aux)) if inp.aux is not None else b""
        items[t.name] = PatchedMtpTensor(
            name=t.name,
            dtype=int(t.dtype),
            quant_kind=int(t.quant_kind),
            shape=tuple(int(s) for s in t.shape),
            group_size=int(t.group_size),
            data=data_bytes,
            aux=aux_bytes,
            reserved=bytes(t.meta) if t.meta is not None else None,
        )
    return ck, items


def update_bundle_mtp(
    bundle_path: str | os.PathLike[str],
    source_dir: str | os.PathLike[str],
    *,
    dry_run: bool = False,
    checksums: bool | None = None,
    fingerprint: bool | None = None,
    allow_fp8_source: bool = False,
) -> UpdateMtpReport:
    """In-place patch of all `MTP_MODULE` tensors inside a Qwen4 v2 `.dynamo` bundle."""
    bpath = Path(bundle_path)
    sdir = Path(source_dir)
    hdr = df.read_bundle_header(bpath)
    if hdr.format_version != df.FORMAT_VERSION_V2:
        raise ValueError(f"{bpath}: expected v2 bundle, got format_version={hdr.format_version}")
    if hdr.model_family != int(df.ModelFamily.QWEN4):
        raise ValueError(f"{bpath}: expected Qwen4 model_family, got {hdr.model_family}")

    with bpath.open("rb") as f:
        f.seek(hdr.table_offset)
        raw_table = f.read(hdr.num_tensors * df.DYNAMO_TENSOR_DESC_BYTES)
        f.seek(hdr.json_meta_offset)
        meta_raw = f.read(hdr.json_meta_bytes) if hdr.json_meta_bytes else b""

    descs = [
        df.DynamoTensorDesc.unpack(raw_table[i * df.DYNAMO_TENSOR_DESC_BYTES:(i + 1) * df.DYNAMO_TENSOR_DESC_BYTES],
                                   df.FORMAT_VERSION_V2)
        for i in range(hdr.num_tensors)
    ]
    meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}
    mtp_indices = [i for i, d in enumerate(descs) if d.tensor_flags & df.TensorFlags.MTP_MODULE]
    if not mtp_indices:
        raise ValueError(f"{bpath}: bundle has no MTP_MODULE tensors")

    is_dynamoq = (hdr.weight_tier == pd.WEIGHT_TIER_DYNAMOQ) or bool(hdr.flags & pd.FLAG_DYNAMOQ)
    had_nonzero_xxh = any(descs[i].checksum_xxh64 != 0 for i in mtp_indices)
    had_nonzero_fp = any(hdr.model_fp)

    eff_checksums = True if (checksums is None and had_nonzero_xxh) else checksums
    eff_fingerprint = True if (fingerprint is None and had_nonzero_fp) else fingerprint
    xxh, b3 = pq._hash_modules(eff_checksums, eff_fingerprint)

    if is_dynamoq:
        mode = "dynamoq"
        base_seed_raw = meta.get("quant", {}).get("base_seed")
        base_seed = int(base_seed_raw, 16) if isinstance(base_seed_raw, str) else int(base_seed_raw or pd.DEFAULT_BASE_SEED)
        routed_bits = _infer_dq_routed_bits(descs, mtp_indices)
        ck, new_items = _build_dynamoq_mtp(
            sdir,
            base_seed=base_seed,
            routed_bits=routed_bits,
            allow_fp8_source=allow_fp8_source,
        )
    else:
        mode = "fp8"
        ck, new_items = _build_fp8_mtp(sdir)

    bundle_names = {descs[i].name for i in mtp_indices}
    source_names = set(new_items)
    if bundle_names != source_names:
        missing = sorted(bundle_names - source_names)
        extra = sorted(source_names - bundle_names)
        raise AssertionError(f"MTP tensor name mismatch (missing={missing[:5]}, extra={extra[:5]})")

    for i in mtp_indices:
        d = descs[i]
        it = new_items[d.name]
        if d.dtype != it.dtype or d.quant_kind != it.quant_kind:
            raise AssertionError(f"{d.name}: dtype/quant mismatch ({d.dtype},{d.quant_kind}) != ({it.dtype},{it.quant_kind})")
        if d.shape != it.shape or d.group_size != it.group_size:
            raise AssertionError(f"{d.name}: shape/group mismatch ({d.shape},{d.group_size}) != ({it.shape},{it.group_size})")
        if d.byte_length != len(it.data) or d.aux_bytes != len(it.aux):
            raise AssertionError(
                f"{d.name}: byte size mismatch ({d.byte_length},{d.aux_bytes}) != ({len(it.data)},{len(it.aux)})"
            )
        if d.tensor_flags & df.TensorFlags.UNWIRED:
            raise AssertionError(f"{d.name}: MTP_MODULE tensor unexpectedly marked UNWIRED")

    changed_tensors = 0
    changed_aux = 0
    max_bf16_abs_diff = 0.0
    old_model_fp = hdr.model_fp.hex()

    with bpath.open("r+b") as f:
        for i in mtp_indices:
            d = descs[i]
            it = new_items[d.name]
            f.seek(hdr.data_offset + d.data_offset)
            old_data = f.read(d.byte_length)
            if len(old_data) != d.byte_length:
                raise IOError(f"{d.name}: short read of existing data")
            if old_data != it.data:
                changed_tensors += 1
                if d.dtype == int(df.DTypeId.BF16):
                    a = dt.bf16_u16_to_f32(np.frombuffer(old_data, "<u2"))
                    b = dt.bf16_u16_to_f32(np.frombuffer(it.data, "<u2"))
                    max_bf16_abs_diff = max(max_bf16_abs_diff, float(np.abs(a - b).max()))
            if d.aux_bytes:
                f.seek(hdr.data_offset + d.aux_offset)
                old_aux = f.read(d.aux_bytes)
                if len(old_aux) != d.aux_bytes:
                    raise IOError(f"{d.name}: short read of existing aux")
                if old_aux != it.aux:
                    changed_aux += 1

        if dry_run:
            return UpdateMtpReport(
                bundle_path=str(bpath),
                source_dir=str(sdir),
                mode=mode,
                dry_run=True,
                mtp_tensors=len(mtp_indices),
                changed_tensors=changed_tensors,
                changed_aux=changed_aux,
                max_bf16_abs_diff=max_bf16_abs_diff,
                checksums_enabled=xxh is not None,
                fingerprint_enabled=b3 is not None,
                old_model_fp=old_model_fp,
                new_model_fp=old_model_fp,
            )

        table_buf = bytearray(raw_table)
        for i in mtp_indices:
            d = descs[i]
            it = new_items[d.name]
            f.seek(hdr.data_offset + d.data_offset)
            f.write(it.data)
            if d.aux_bytes:
                f.seek(hdr.data_offset + d.aux_offset)
                f.write(it.aux)
            if xxh is not None:
                h = xxh.xxh64(seed=0)
                h.update(it.data)
                d.checksum_xxh64 = h.intdigest()
            else:
                d.checksum_xxh64 = 0
            if it.reserved is not None:
                d.reserved = it.reserved
            start = i * df.DYNAMO_TENSOR_DESC_BYTES
            table_buf[start:start + df.DYNAMO_TENSOR_DESC_BYTES] = d.pack(df.FORMAT_VERSION_V2)

        new_fp = b3.blake3(bytes(table_buf) + meta_raw).digest() if b3 is not None else b"\x00" * 32
        hdr.model_fp = new_fp
        hdr.source_sha256 = ck.source_sha256
        f.seek(0)
        f.write(hdr.pack())
        f.seek(hdr.table_offset)
        f.write(table_buf)
        f.flush()
        os.fsync(f.fileno())

    return UpdateMtpReport(
        bundle_path=str(bpath),
        source_dir=str(sdir),
        mode=mode,
        dry_run=False,
        mtp_tensors=len(mtp_indices),
        changed_tensors=changed_tensors,
        changed_aux=changed_aux,
        max_bf16_abs_diff=max_bf16_abs_diff,
        checksums_enabled=xxh is not None,
        fingerprint_enabled=b3 is not None,
        old_model_fp=old_model_fp,
        new_model_fp=new_fp.hex(),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, help="Existing Qwen4 .dynamo v2 bundle to update in-place")
    ap.add_argument("--source-dir", required=True, help="HF checkpoint dir containing updated mtp.* weights")
    ap.add_argument("--dry-run", action="store_true", help="Validate shapes and report diffs without writing")
    ap.add_argument("--checksums", dest="checksums", action="store_true", default=None)
    ap.add_argument("--no-checksums", dest="checksums", action="store_false")
    ap.add_argument("--fingerprint", dest="fingerprint", action="store_true", default=None)
    ap.add_argument("--no-fingerprint", dest="fingerprint", action="store_false")
    ap.add_argument("--allow-fp8-source", action="store_true")
    args = ap.parse_args(argv)

    rep = update_bundle_mtp(
        args.bundle,
        args.source_dir,
        dry_run=args.dry_run,
        checksums=args.checksums,
        fingerprint=args.fingerprint,
        allow_fp8_source=args.allow_fp8_source,
    )
    print(json.dumps(rep.__dict__, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

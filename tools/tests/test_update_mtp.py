"""Tests for surgical in-place MTP weight patching (`tools/packers/qwen4/update_mtp.py`)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tools.common import dynamo_format as df
from tools.eval import qwen4_tiny as qt
from tools.packers.qwen4 import pack_qwen4 as pq
from tools.packers.qwen4.dynamoq import allocate as al
from tools.packers.qwen4.dynamoq import pack_dynamoq as pd
from tools.packers.qwen4.update_mtp import update_bundle_mtp


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _split_spans(bundle_bytes: bytes, hdr: df.DynamoHeader, descs: list[df.DynamoTensorDesc]) -> tuple[bytes, bytes, bytes]:
    trunk_parts: list[bytes] = []
    unwired_parts: list[bytes] = []
    mtp_parts: list[bytes] = []
    for d in descs:
        base = hdr.unwired_data_offset if (d.tensor_flags & df.TensorFlags.UNWIRED) else hdr.data_offset
        chunk = bundle_bytes[base + d.data_offset:base + d.data_offset + d.byte_length]
        if d.aux_bytes:
            chunk += bundle_bytes[base + d.aux_offset:base + d.aux_offset + d.aux_bytes]
        if d.tensor_flags & df.TensorFlags.UNWIRED:
            unwired_parts.append(chunk)
        elif d.tensor_flags & df.TensorFlags.MTP_MODULE:
            mtp_parts.append(chunk)
        else:
            trunk_parts.append(chunk)
    return b"".join(trunk_parts), b"".join(unwired_parts), b"".join(mtp_parts)


def test_update_mtp_fp8_preserves_trunk_and_unwired_bytes(tmp_path: Path):
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    qt.write_tiny_fixture(src_a, seed=11, golden=False)
    qt.write_tiny_fixture(src_b, seed=22, golden=False)

    bundle = tmp_path / "tiny_fp8.dynamo"
    pq.pack(src_a, bundle, checksums=None, fingerprint=None)

    before_bytes = bundle.read_bytes()
    hdr0 = df.read_bundle_header(bundle)
    descs0 = df.read_tensor_table(bundle, hdr0)
    trunk0, unwired0, mtp0 = _split_spans(before_bytes, hdr0, descs0)

    # Dry-run leaves file byte-identical.
    dry_rep = update_bundle_mtp(bundle, src_b, dry_run=True)
    assert dry_rep.mode == "fp8"
    assert dry_rep.dry_run
    assert dry_rep.changed_tensors == dry_rep.mtp_tensors > 0
    assert bundle.read_bytes() == before_bytes

    # Apply patch.
    rep = update_bundle_mtp(bundle, src_b)
    assert not rep.dry_run
    assert rep.changed_tensors == rep.mtp_tensors
    assert rep.max_bf16_abs_diff > 0.0

    after_bytes = bundle.read_bytes()
    assert len(after_bytes) == len(before_bytes)
    hdr1 = df.read_bundle_header(bundle)
    descs1 = df.read_tensor_table(bundle, hdr1)
    trunk1, unwired1, mtp1 = _split_spans(after_bytes, hdr1, descs1)

    assert _sha256(trunk0) == _sha256(trunk1)
    assert _sha256(unwired0) == _sha256(unwired1)
    assert mtp1 != mtp0
    assert hdr1.source_sha256 == pq.scan_checkpoint(src_b).source_sha256
    assert before_bytes[hdr0.json_meta_offset:hdr0.json_meta_offset + hdr0.json_meta_bytes] == (
        after_bytes[hdr1.json_meta_offset:hdr1.json_meta_offset + hdr1.json_meta_bytes]
    )

    xxhash = pytest.importorskip("xxhash")
    blake3 = pytest.importorskip("blake3")
    assert hdr1.model_fp != hdr0.model_fp
    for d in descs1:
        if d.tensor_flags & df.TensorFlags.MTP_MODULE:
            assert d.checksum_xxh64 == xxhash.xxh64(df.read_tensor_payload(bundle, hdr1, d), seed=0).intdigest()
    raw_table1 = after_bytes[hdr1.table_offset:hdr1.table_offset + hdr1.table_bytes]
    meta1 = after_bytes[hdr1.json_meta_offset:hdr1.json_meta_offset + hdr1.json_meta_bytes]
    assert hdr1.model_fp == blake3.blake3(raw_table1 + meta1).digest()


def test_update_mtp_dynamoq_patches_and_harmonizes_experts(tmp_path: Path):
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    qt.write_tiny_fixture(src_a, seed=101, golden=False)
    qt.write_tiny_fixture(src_b, seed=202, golden=False)

    bundle = tmp_path / "tiny_dq.dynamo"
    pd.pack_dynamoq(src_a, bundle, allow_fp8_source=True, checksums=False, fingerprint=False)

    before_bytes = bundle.read_bytes()
    hdr0 = df.read_bundle_header(bundle)
    descs0 = df.read_tensor_table(bundle, hdr0)
    trunk0, unwired0, mtp0 = _split_spans(before_bytes, hdr0, descs0)

    rep = update_bundle_mtp(bundle, src_b, allow_fp8_source=True)
    assert rep.mode == "dynamoq"
    assert rep.changed_tensors == rep.mtp_tensors > 0
    assert rep.max_bf16_abs_diff > 0.0

    after_bytes = bundle.read_bytes()
    assert len(after_bytes) == len(before_bytes)
    hdr1 = df.read_bundle_header(bundle)
    descs1 = df.read_tensor_table(bundle, hdr1)
    trunk1, unwired1, mtp1 = _split_spans(after_bytes, hdr1, descs1)

    assert _sha256(trunk0) == _sha256(trunk1)
    assert _sha256(unwired0) == _sha256(unwired1)
    assert mtp1 != mtp0
    assert hdr1.source_sha256 == pq.scan_checkpoint(src_b).source_sha256

    # Check gate/up scale_dtype harmonization on every MTP routed expert.
    gu: dict[tuple[int | None, int], dict[str, dict]] = {}
    for d in descs1:
        if not (d.tensor_flags & df.TensorFlags.MTP_MODULE):
            continue
        r = al.classify(d.name)
        if r.role in ("routed_gate", "routed_up") and r.expert is not None:
            gu.setdefault((r.layer, r.expert), {})[r.role] = pd.unpack_meta(d.reserved)
    assert gu
    for pair in gu.values():
        assert pair["routed_gate"]["scale_dtype"] == pair["routed_up"]["scale_dtype"]

    xxhash = pytest.importorskip("xxhash")
    for d in descs1:
        if d.tensor_flags & df.TensorFlags.MTP_MODULE:
            assert d.checksum_xxh64 == xxhash.xxh64(df.read_tensor_payload(bundle, hdr1, d), seed=0).intdigest()


def test_update_mtp_aborts_cleanly_on_shape_mismatch(tmp_path: Path):
    src_a = tmp_path / "src_a"
    src_bad = tmp_path / "src_bad"
    qt.write_tiny_fixture(src_a, seed=5, golden=False)
    qt.write_tiny_fixture(src_bad, seed=6, golden=False)

    bundle = tmp_path / "tiny_fp8.dynamo"
    pq.pack(src_a, bundle, checksums=False, fingerprint=False)
    before_bytes = bundle.read_bytes()

    # Corrupt hidden_size in src_bad config/weights mismatch by changing an index tensor shape indirectly
    # or dropping a required MTP tensor key from model.safetensors.index.json.
    idx_path = src_bad / "model.safetensors.index.json"
    idx = pq.json.loads(idx_path.read_text())
    wm = idx["weight_map"]
    dropped_key = next(k for k in wm if k.startswith("mtp.") and ".experts." not in k)
    wm.pop(dropped_key)
    idx_path.write_text(pq.json.dumps(idx))

    with pytest.raises((ValueError, AssertionError)):
        update_bundle_mtp(bundle, src_bad)
    assert bundle.read_bytes() == before_bytes

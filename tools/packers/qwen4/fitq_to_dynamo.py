#!/usr/bin/env python3
"""tools/packers/qwen4/fitq_to_dynamo.py -- `.fitq -> .dynamo v2` repack fallback for Qwen4 (P6 spec §2.2.4).

The staged FITQ asset loads directly (dual-fd mapping, §2.2.3).  This tool exists only for third-party `.fitq`
containers whose residency classes interleave (`FormatError("fitq: interleaved residency classes; repack with
tools/packers/qwen4/fitq_to_dynamo.py")`).  It emits ONE `.dynamo` v2 bundle:

  * header: magic DYNAMO01, format_version 2, model_family 2 (Qwen4), tokenizer_kind 2 (Qwen4Tiktoken),
    weight_tier = qwen4::WeightTier::Fitq (1), source_sha256 = FITQ `meta.weights_sha256`, model_fp = 0
    (accepted: the Qwen4 loader sets `require_nonzero_blake3 = false`);
  * descriptors: QuantKind Fitq_Packed 17 / Fitq_Plain8 18 / Fitq_Int8Row 19 (data = streams|u8, aux =
    s_row||out_signs | scale) with the 40 B `FitqMeta` ('FQM1') overlay in `DynamoTensorDesc::reserved` (@216);
    `exact` records -> QuantKind None (raw dtype), `signs` records -> DType SIGN_BITS (16);
  * payloads byte-identical to the FITQ parts, 128 B aligned; PLE `ngram_embedding.shard_*` tables in the
    UNWIRED slab (`kTensorUnwired`), everything else in the wired slab; `model.visual.*` skipped (text-only)
    unless `--keep-vision`;
  * JSON metadata = the same `dynamo.bundle/v2` block `qwen4_config.cpp::fitq_synthetic_meta` derives for a
    direct FITQ load (`dims` = HF text config from `meta.model.config` or `config.json` next to INPUT).

Residency classification is family-owned and lives here (`classify_qwen4`); the container reader, the tensor-input
builder and the bundle writer are reused verbatim from `tools/common/{fitq_format,dynamo_format}.py`.

Note: the library writer takes in-memory payloads, so a real repack holds every kept payload in RAM.

Usage (repo root):
  python3 tools/packers/qwen4/fitq_to_dynamo.py INPUT.fitq OUTPUT.dynamo [--verify-payload] [--keep-vision] [--json]
  python3 tools/packers/qwen4/fitq_to_dynamo.py INPUT.fitq --dry-run [--keep-vision] [--json]
  python3 tools/packers/qwen4/fitq_to_dynamo.py --self-test
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # direct script execution: make `tools.*` importable from the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.common import dynamo_format as df  # noqa: E402
from tools.common import fitq_format as fq  # noqa: E402

# ---------------------------------------------------------------------------
# Qwen4 residency classification (family-owned; src/format/ and tools/common/ stay family-agnostic)
# ---------------------------------------------------------------------------
WIRED = "wired"
UNWIRED = "unwired"
SKIP = "skip"
CLASSES = (WIRED, UNWIRED, SKIP)

PLE_SHARD_MARK = "ngram_embedding.shard_"
VISUAL_PREFIX = "model.visual."
MTP_PROBE = "mtp.fc_hidden.weight"  # same probe as qwen4_config.cpp::fitq_synthetic_meta

QWEN4_WEIGHT_TIER_FITQ = 1  # qwen4::WeightTier::Fitq
FAMILY_CONFIG_VERSION = 1   # qwen4::kFamilyConfigVersion
K35B_VOCAB = 248320
K35B_IM_END_ID = 248046

# Sentinel roles for the proxy container handed to `fq.fitq_to_tensor_inputs` (never collide with producer roles).
_ROLE_WIRED = "__qwen4_wired__"
_ROLE_UNWIRED = "__qwen4_unwired__"

_QK_BY_KIND = {"packed": fq.QuantKindExt.Fitq_Packed, "plain8": fq.QuantKindExt.Fitq_Plain8,
               "int8row": fq.QuantKindExt.Fitq_Int8Row}


def classify_qwen4(name: str, record: Any = None, *, keep_vision: bool = False) -> str:
    """Residency class of one FITQ record by Qwen4 tensor name: "wired" | "unwired" | "skip".

    `record` is accepted for parity with `FitqLoadOptions::classify` (FitqTensorInfo + name); Qwen4 needs only the name.
    """
    if PLE_SHARD_MARK in name:
        return UNWIRED
    if name.startswith(VISUAL_PREFIX):
        return WIRED if keep_vision else SKIP
    return WIRED


def plan_residency(ff: fq.FitqFile, *, keep_vision: bool = False) -> dict[str, str]:
    """classify_qwen4 per record, then close over `sign_in` references: a signs record used by any kept tensor is
    forced wired; one referenced only by skipped tensors is skipped. A dangling `sign_in` is an error."""
    cls = {n: classify_qwen4(n, r, keep_vision=keep_vision) for n, r in ff.records.items()}
    users: dict[str, list[str]] = {}
    for n, r in ff.records.items():
        s = r.raw.get("sign_in")
        if s is None:
            continue
        if not isinstance(s, str) or s not in ff.records or ff.records[s].kind != "signs":
            raise fq.FitqError(f"{n}: sign_in {s!r} does not name a signs record")
        users.setdefault(s, []).append(n)
    for s, us in users.items():
        if any(cls[u] != SKIP for u in us):
            if cls[s] == SKIP:
                cls[s] = WIRED
        else:
            cls[s] = SKIP
    return cls


# ---------------------------------------------------------------------------
# Metadata (mirrors qwen4_config.cpp::fitq_synthetic_meta)
# ---------------------------------------------------------------------------
def _text_config(ff: fq.FitqFile, input_path: str | os.PathLike) -> tuple[dict | None, str]:
    cfg = (ff.meta.get("model") or {}).get("config")
    if isinstance(cfg, dict):
        if isinstance(cfg.get("text_config"), dict):
            return cfg["text_config"], "meta.model.config.text_config"
        return cfg, "meta.model.config"
    p = Path(input_path).resolve().parent / "config.json"
    if p.is_file():
        cj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(cj.get("text_config"), dict):
            return cj["text_config"], f"{p} (text_config)"
        return cj, str(p)
    return None, "missing"


def build_metadata(ff: fq.FitqFile, input_path: str | os.PathLike, cls: dict[str, str], *,
                   keep_vision: bool) -> dict[str, Any]:
    tc, src = _text_config(ff, input_path)
    if tc is None or not isinstance(tc.get("vocab_size"), int):
        raise fq.FitqError("no Qwen4 text config (meta.model.config or config.json next to INPUT with vocab_size); "
                           "the Qwen4 loader needs the bundle /dims block")
    vocab = int(tc["vocab_size"])
    tok: dict[str, Any] = {"kind": "qwen4_tiktoken", "vocab_size": vocab}
    for key, out in (("bos_token_id", "bos_id"), ("eos_token_id", "eos_id")):
        if isinstance(tc.get(key), int) and tc[key] >= 0:
            tok[out] = tc[key]
    if isinstance(tc.get("im_end_token_id"), int):
        tok["im_end_id"] = tc["im_end_token_id"]
    elif vocab == K35B_VOCAB:
        tok["im_end_id"] = K35B_IM_END_ID
    counts = {c: sum(1 for v in cls.values() if v == c) for c in CLASSES}
    return {
        "schema": "dynamo.bundle/v2",
        "family": "qwen4",
        "family_config_version": FAMILY_CONFIG_VERSION,
        "tokenizer": tok,
        "dims": tc,
        "mtp": {"included": cls.get(MTP_PROBE, SKIP) != SKIP},
        "quant": {"scheme": "fitq-v1-passthrough",
                  "overlay": "FitqMeta 'FQM1' in DynamoTensorDesc.reserved[40] @216 (quant_kind 17..19)",
                  "aux": {"packed": "s_row||out_signs", "plain8": "s_row||out_signs", "int8row": "scale"},
                  "exact": "QuantKind None, raw dtype", "signs": "DType SIGN_BITS (16)"},
        "residency": {"unwired": f"*{PLE_SHARD_MARK}*", "skip": None if keep_vision else f"{VISUAL_PREFIX}*",
                      "keep_vision": keep_vision, "tensors": counts},
        "source": {"container": "FITQ", "file": Path(input_path).name, "model_type": ff.model_type,
                   "snapshot": ff.meta.get("snapshot"), "signature": ff.meta.get("signature"),
                   "weights_sha256": ff.meta.get("weights_sha256"), "config_source": src},
        "checksums": {"tensor": "none (xxh64 = 0)", "model_fp": "zero; source_sha256 = FITQ meta.weights_sha256"},
        "packer": {"tool": "tools/packers/qwen4/fitq_to_dynamo.py"},
    }


# ---------------------------------------------------------------------------
# Planning / summary (header-only: never reads payload bytes)
# ---------------------------------------------------------------------------
def _data_aux_bytes(r: fq.FitqRecord) -> tuple[int, int]:
    nb = lambda p: r.parts[p][1] if p in r.parts else 0  # noqa: E731
    if r.kind == "packed":
        return nb("streams"), nb("s_row") + nb("out_signs")
    if r.kind == "plain8":
        return nb("u8"), nb("s_row") + nb("out_signs")
    if r.kind == "int8row":
        return nb("u8"), nb("scale")
    if r.kind == "exact":
        return nb("data"), 0
    return nb("bits"), 0


def summarize(ff: fq.FitqFile, cls: dict[str, str], meta: dict | None = None) -> dict[str, Any]:
    per: dict[str, dict[str, Any]] = {c: {"tensors": 0, "raw_bytes": 0, "kinds": {}} for c in CLASSES}
    cursor = {WIRED: 0, UNWIRED: 0}
    problems: list[str] = []
    overlays: dict[str, int] = {}
    for n in sorted(ff.records):
        r, c = ff.records[n], cls[n]
        d = per[c]
        d["tensors"] += 1
        d["raw_bytes"] += sum(nbytes for _, nbytes in r.parts.values())
        d["kinds"][r.kind] = d["kinds"].get(r.kind, 0) + 1
        if c == SKIP:
            continue
        data, aux = _data_aux_bytes(r)  # same arithmetic as dynamo_format._layout_slab
        cur = df.align_up(cursor[c], df.DYNAMO_TENSOR_ALIGN) + data
        if aux:
            cur = df.align_up(cur, df.DYNAMO_TENSOR_ALIGN) + aux
        cursor[c] = cur
        if r.kind in _QK_BY_KIND:
            overlays[r.kind] = overlays.get(r.kind, 0) + 1
        if len(n.encode("utf-8")) >= df.DYNAMO_NAME_MAX:
            problems.append(f"{n}: name >= {df.DYNAMO_NAME_MAX} bytes")
        if len(r.shape) > 4:
            problems.append(f"{n}: ndim {len(r.shape)} > 4")
    for c in (WIRED, UNWIRED):
        per[c]["slab_bytes"] = df.align_up(cursor[c], df.DYNAMO_PAGE_ALIGN)
    kept = per[WIRED]["tensors"] + per[UNWIRED]["tensors"]
    json_len = len(json.dumps(meta, separators=(",", ":")).encode("utf-8")) if meta else 0
    data_offset = df.align_up(df.DYNAMO_HEADER_BYTES + kept * df.DYNAMO_TENSOR_DESC_BYTES + json_len,
                              df.DYNAMO_PAGE_ALIGN)
    kinds_all: dict[str, int] = {}
    for r in ff.records.values():
        kinds_all[r.kind] = kinds_all.get(r.kind, 0) + 1
    return {
        "input": ff.path, "model_type": ff.model_type, "records": len(ff.records), "fitq_kinds": kinds_all,
        "data_start": ff.data_start, "file_bytes": ff.file_bytes, "classes": per,
        "fitq_meta_overlays": overlays, "tensors_written": kept,
        "est_output_bytes": data_offset + per[WIRED]["slab_bytes"] + per[UNWIRED]["slab_bytes"],
        "in_memory_payload_bytes": per[WIRED]["raw_bytes"] + per[UNWIRED]["raw_bytes"],
        "config_source": (meta or {}).get("source", {}).get("config_source", "missing"),
        "problems": problems,
    }


def _print_summary(s: dict[str, Any]) -> None:
    print(f"fitq_to_dynamo: {s['input']}")
    print(f"  model_type={s['model_type'] or '?'} records={s['records']} data_start={s['data_start']:,} "
          f"file_bytes={s['file_bytes']:,} config={s['config_source']}")
    print("  fitq kinds: " + ", ".join(f"{k}={v}" for k, v in sorted(s["fitq_kinds"].items())))
    for c in CLASSES:
        d = s["classes"][c]
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(d["kinds"].items())) or "-"
        slab = f"  slab {d['slab_bytes']:,} B" if "slab_bytes" in d else ""
        print(f"  {c:<8}: {d['tensors']:>6} tensors  {d['raw_bytes']:>18,} B raw{slab}  [{kinds}]")
    ov = ", ".join(f"{k}={v}" for k, v in sorted(s["fitq_meta_overlays"].items())) or "-"
    print(f"  FitqMeta overlays: {ov}")
    print(f"  tensors written: {s['tensors_written']}  est. output {s['est_output_bytes']:,} B  "
          f"(payload held in RAM while writing: {s['in_memory_payload_bytes']:,} B)")
    if "output" in s:
        h = s["output"]
        print(f"  wrote {h['path']}: {h['total_file_bytes']:,} B (wired {h['data_bytes']:,} B @ {h['data_offset']}, "
              f"unwired {h['unwired_data_bytes']:,} B @ {h['unwired_data_offset']})")
    for p in s["problems"]:
        print(f"  PROBLEM: {p}")


# ---------------------------------------------------------------------------
# Repack
# ---------------------------------------------------------------------------
def repack(input_path: str | os.PathLike, output_path: str | os.PathLike, *, keep_vision: bool = False,
           verify_payload: bool = False) -> dict[str, Any]:
    ff = fq.read_fitq(input_path, verify_payload=verify_payload)
    cls = plan_residency(ff, keep_vision=keep_vision)
    meta = build_metadata(ff, input_path, cls, keep_vision=keep_vision)
    summary = summarize(ff, cls, meta)
    if summary["problems"]:
        raise fq.FitqError("cannot repack: " + "; ".join(summary["problems"]))

    # Proxy container: skipped records dropped, every kept record re-tagged with a sentinel role so producer roles
    # ("table", "vision", ...) cannot leak into the library's role-based classification.
    proxy = dataclasses.replace(ff, records={
        n: dataclasses.replace(r, role=_ROLE_UNWIRED if cls[n] == UNWIRED else _ROLE_WIRED)
        for n, r in ff.records.items() if cls[n] != SKIP})
    inputs, overlays = fq.fitq_to_tensor_inputs(proxy, unwired_roles=(_ROLE_UNWIRED,), skip_roles=())

    out = Path(output_path)
    tmp = out.with_name(out.name + ".repack-tmp")
    try:
        hdr = df.write_v2_bundle(
            tmp, inputs, model_family=df.ModelFamily.QWEN4, tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN,
            weight_tier=QWEN4_WEIGHT_TIER_FITQ, metadata_json=meta,
            source_sha256=bytes.fromhex(ff.meta["weights_sha256"]))
        with open(tmp, "r+b") as f:  # FitqMeta overlays -> DynamoTensorDesc::reserved[40] (same as write_repacked_dynamo)
            for i, t in enumerate(inputs):
                if t.name in overlays:
                    f.seek(hdr.table_offset + i * df.DYNAMO_TENSOR_DESC_BYTES + df.DESC_OFF_RESERVED)
                    f.write(overlays[t.name])
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    summary["output"] = {"path": str(out), "total_file_bytes": hdr.total_file_bytes, "data_offset": hdr.data_offset,
                         "data_bytes": hdr.data_bytes, "unwired_data_offset": hdr.unwired_data_offset,
                         "unwired_data_bytes": hdr.unwired_data_bytes, "num_tensors": hdr.num_tensors}
    return summary


# ---------------------------------------------------------------------------
# Self test (offline; writes only under a TemporaryDirectory)
# ---------------------------------------------------------------------------
LM = "model.language_model."
ST_PACKED = LM + "layers.0.mlp.experts.0.down_proj.weight"
ST_SIGNS = LM + "layers.0.mlp.experts.0.down_proj.sign_in"
ST_PLAIN8 = LM + "layers.0.self_attn.q_proj.weight"
ST_SHARD0 = LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
ST_SHARD1 = LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
ST_EXACT = LM + "norm.weight"
ST_VISUAL = "model.visual.blocks.0.attn.qkv.weight"
ST_VIS_SIGNS = "signs.visual_qkv_in"  # not name-skipped: skipped only because just the visual tensor references it


def _blob(n: int, seed: str) -> bytes:
    return hashlib.shake_256(seed.encode()).digest(n)


def _f16_rows(n: int, base: float) -> bytes:
    return b"".join(struct.pack("<e", base + 0.125 * i) for i in range(n))


def synthetic_qwen4_fitq() -> bytes:
    spec = fq.CODE_SPECS["t4"]
    N = K = 32
    packed = {"L": spec[0], "V": 4, "centre": spec[3] / 256.0, "code": "t4", "effort": "1x", "kS": spec[1],
              "kind": "packed", "layer": 0, "role": "experts", "rot_in": 32, "rot_out": 32, "shape": [N, K],
              "sign_in": ST_SIGNS, "unit": 0.036778420209884644}
    recs = {
        ST_PACKED: (packed, {"streams": _blob((N // 16) * (K // 16) * spec[2] * 4, "streams"),
                             "s_row": _f16_rows(N, 0.5), "out_signs": b"\x96\x69\x3c\xc3"}),
        ST_SIGNS: ({"block": 32, "kind": "signs", "layer": 0, "n": 32, "role": "signs", "shape": [32]},
                   {"bits": b"\x0f\xf0\x55\xaa"}),
        ST_PLAIN8: ({"kind": "plain8", "layer": 0, "role": "attn", "rot_in": 32, "rot_out": 1, "shape": [16, 32],
                     "sign_in": ST_SIGNS}, {"u8": _blob(16 * 32, "p8"), "s_row": _f16_rows(16, 1.0)}),
        ST_SHARD0: ({"kind": "int8row", "layer": 1, "role": "ple", "shape": [4, 8]},
                    {"u8": _blob(32, "s0"), "scale": _f16_rows(4, 0.25)}),
        ST_SHARD1: ({"kind": "int8row", "layer": 1, "role": "ple", "shape": [4, 8]},
                    {"u8": _blob(32, "s1"), "scale": _f16_rows(4, 0.75)}),
        ST_EXACT: ({"dtype": "BF16", "kind": "exact", "layer": -1, "role": "table", "shape": [8]},  # role must not leak
                   {"data": _blob(16, "norm")}),
        ST_VISUAL: ({"kind": "plain8", "layer": -1, "role": "vision", "rot_in": 16, "rot_out": 1, "shape": [16, 16],
                     "sign_in": ST_VIS_SIGNS}, {"u8": _blob(256, "vis"), "s_row": _f16_rows(16, 2.0)}),
        ST_VIS_SIGNS: ({"block": 16, "kind": "signs", "layer": -1, "n": 16, "role": "signs", "shape": [16]},
                       {"bits": b"\x5a\xa5\x00\x00"}),
    }
    text_config = {"model_type": "qwen4_moe_text", "vocab_size": 64, "bos_token_id": 0, "eos_token_id": 1,
                   "hidden_size": 32, "num_hidden_layers": 2}
    return fq.build_fitq_bytes(recs, {"model": {"model_type": "qwen4_moe",
                                                "config": {"model_type": "qwen4_moe", "text_config": text_config}}})


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _verify_output(ff: fq.FitqFile, out: Path, *, keep_vision: bool) -> None:
    h = df.read_bundle_header(out)
    with open(out, "rb") as f:
        _check(f.read(8) == b"DYNAMO01", "magic")
    _check(h.format_version == 2 and h.model_family == 2 and h.tokenizer_kind == 2, "version / family / tokenizer")
    _check(h.weight_tier == QWEN4_WEIGHT_TIER_FITQ, "weight_tier")
    _check(h.source_sha256 == bytes.fromhex(ff.meta["weights_sha256"]), "source_sha256")
    _check(h.data_offset % df.DYNAMO_PAGE_ALIGN == 0 and h.unwired_data_offset % df.DYNAMO_PAGE_ALIGN == 0, "slab align")
    _check(h.unwired_data_offset > 0 and h.unwired_data_bytes > 0, "unwired slab present")
    _check(h.total_file_bytes == out.stat().st_size, "total_file_bytes")
    meta = df.read_json_meta(out, h)
    _check(meta is not None and meta["schema"] == "dynamo.bundle/v2" and meta["family"] == "qwen4"
           and meta["family_config_version"] == 1 and meta["tokenizer"]["kind"] == "qwen4_tiktoken"
           and meta["dims"]["vocab_size"] == 64, "json meta")

    descs = df.read_tensor_table(out, h)
    names = [d.name for d in descs]
    expect = {ST_PACKED, ST_SIGNS, ST_PLAIN8, ST_SHARD0, ST_SHARD1, ST_EXACT}
    if keep_vision:
        expect |= {ST_VISUAL, ST_VIS_SIGNS}
    _check(set(names) == expect and len(names) == len(expect), f"written set {sorted(names)}")
    _check(names == sorted(names), "descriptor order")
    raw = out.read_bytes()
    for i, d in enumerate(descs):
        r = ff.records[d.name]
        unwired = PLE_SHARD_MARK in d.name
        _check(bool(d.tensor_flags & df.TensorFlags.UNWIRED) == unwired, f"{d.name}: slab flag")
        slab = h.unwired_data_bytes if unwired else h.data_bytes
        _check(d.data_offset % 128 == 0 and d.aux_offset % 128 == 0, f"{d.name}: 128 B alignment")
        _check(d.data_offset + d.byte_length <= slab and d.aux_offset + d.aux_bytes <= slab, f"{d.name}: in slab")
        src = lambda p: ff.read_part(r, p)  # noqa: E731
        data = df.read_tensor_payload(out, h, d)
        aux = df.read_tensor_payload(out, h, d, aux=True)
        res = raw[h.table_offset + i * 256 + df.DESC_OFF_RESERVED:h.table_offset + (i + 1) * 256]
        _check(len(res) == 40, "reserved slice")
        if r.kind in _QK_BY_KIND:
            _check(d.quant_kind == _QK_BY_KIND[r.kind], f"{d.name}: quant_kind {d.quant_kind}")
            m = fq.unpack_fitq_meta(res)
            _check(m["magic"] == 0x314D5146 and m["meta_version"] == 1 and m["reserved_u16"] == 0
                   and m["reserved"] == bytes(20), f"{d.name}: FitqMeta header")
            if r.kind == "packed":
                _check(data == src("streams") and aux == src("s_row") + src("out_signs"), f"{d.name}: payload")
                unit32 = struct.unpack("<f", struct.pack("<f", r.raw["unit"]))[0]
                _check(m["code"] == fq.CODE_ID[r.code] and m["unit"] == unit32 and d.scalar_scale == unit32,
                       f"{d.name}: code / unit")
            elif r.kind == "plain8":
                extra = src("out_signs") if "out_signs" in r.parts else b""
                _check(data == src("u8") and aux == src("s_row") + extra, f"{d.name}: payload")
                _check(m["code"] == fq.FitqCode.Plain8 and m["unit"] == 1.0, f"{d.name}: code / unit")
            else:
                _check(data == src("u8") and aux == src("scale"), f"{d.name}: payload")
                _check(m["code"] == fq.FitqCode.Int8Row and m["unit"] == 1.0, f"{d.name}: code / unit")
            rot = (r.raw.get("rot_in", 0), r.raw.get("rot_out", 0)) if r.kind != "int8row" else (0, 0)
            _check((m["rot_in"], m["rot_out"]) == rot, f"{d.name}: rot_in / rot_out")
            si = r.raw.get("sign_in")
            want = names.index(si) if isinstance(si, str) else fq.NO_INDEX
            _check(m["sign_tensor_index"] == want, f"{d.name}: sign_tensor_index {m['sign_tensor_index']} != {want}")
        else:
            _check(d.quant_kind == 0 and res == bytes(40), f"{d.name}: non-FITQ quant kind / reserved")
            part = "data" if r.kind == "exact" else "bits"
            _check(data == src(part) and d.aux_bytes == 0, f"{d.name}: payload")
            if r.kind == "signs":
                _check(d.dtype == fq.DTYPE_SIGN_BITS, f"{d.name}: SIGN_BITS dtype")


def self_test() -> None:
    _check(classify_qwen4(ST_SHARD0) == UNWIRED and classify_qwen4(ST_PACKED) == WIRED, "classify basic")
    _check(classify_qwen4(ST_VISUAL) == SKIP and classify_qwen4(ST_VISUAL, keep_vision=True) == WIRED, "classify vis")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "synth.fitq"
        src.write_bytes(synthetic_qwen4_fitq())
        ff = fq.read_fitq(src, verify_payload=True)

        cls = plan_residency(ff)
        _check(cls[ST_VIS_SIGNS] == SKIP and cls[ST_VISUAL] == SKIP and cls[ST_SIGNS] == WIRED, "sign closure")
        dry = summarize(ff, cls, build_metadata(ff, src, cls, keep_vision=False))
        _check(dry["classes"][UNWIRED]["tensors"] == 2 and dry["classes"][SKIP]["tensors"] == 2
               and dry["classes"][WIRED]["tensors"] == 4 and not dry["problems"], f"dry-run counts {dry['classes']}")

        for keep in (False, True):
            out = Path(td) / f"out_keep{int(keep)}.dynamo"
            s = repack(src, out, keep_vision=keep, verify_payload=True)
            _verify_output(ff, out, keep_vision=keep)
            _check(s["est_output_bytes"] == out.stat().st_size, "dry-run size estimate == written size")
        leftovers = sorted(p.name for p in Path(td).iterdir()
                           if p.name not in ("synth.fitq", "out_keep0.dynamo", "out_keep1.dynamo"))
        _check(not leftovers, f"leftover files {leftovers}")

        bad = dataclasses.replace(ff, records=dict(ff.records))
        bad.records[ST_PLAIN8] = dataclasses.replace(ff.records[ST_PLAIN8],
                                                     raw=dict(ff.records[ST_PLAIN8].raw, sign_in="nope"))
        try:
            plan_residency(bad)
            raise AssertionError("dangling sign_in not rejected")
        except fq.FitqError:
            pass
    print("fitq_to_dynamo self-test: OK")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="fitq_to_dynamo.py",
        description="Repack a Qwen4 FITQ v1.0 container into a .dynamo v2 bundle (P6 spec §2.2.4 fallback): "
                    "QuantKind Fitq_* 17-19 + FitqMeta overlays, byte-identical payloads, PLE in the unwired slab.")
    ap.add_argument("input", nargs="?", type=Path, help="source .fitq container")
    ap.add_argument("output", nargs="?", type=Path, help="destination .dynamo (not needed with --dry-run)")
    ap.add_argument("--verify-payload", action="store_true",
                    help="check every per-tensor tensor_sha256 (reads the whole payload)")
    ap.add_argument("--keep-vision", action="store_true", help="keep model.visual.* tensors (wired) instead of skipping")
    ap.add_argument("--dry-run", action="store_true", help="parse + classify + byte report only (header-only read)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--self-test", action="store_true", help="offline synthetic round-trip test")
    a = ap.parse_args(argv)

    try:
        if a.self_test:
            self_test()
            return 0
        if a.input is None or (a.output is None and not a.dry_run):
            ap.error("INPUT and OUTPUT are required (OUTPUT optional with --dry-run)")
        if a.dry_run:
            ff = fq.read_fitq(a.input, verify_payload=a.verify_payload)
            cls = plan_residency(ff, keep_vision=a.keep_vision)
            try:
                meta = build_metadata(ff, a.input, cls, keep_vision=a.keep_vision)
            except fq.FitqError as e:
                meta = None
                cls_problem = str(e)
            else:
                cls_problem = None
            s = summarize(ff, cls, meta)
            if cls_problem:
                s["problems"].append(cls_problem)
        else:
            s = repack(a.input, a.output, keep_vision=a.keep_vision, verify_payload=a.verify_payload)
        if a.json:
            print(json.dumps(s, indent=2, sort_keys=True))
        else:
            _print_summary(s)
        return 1 if s["problems"] else 0
    except AssertionError as e:
        label = "self-test: FAILED" if a.self_test else "error: internal assertion"
        print(f"fitq_to_dynamo {label}: {e}", file=sys.stderr)
        return 1
    except (fq.FitqError, ValueError, OSError, KeyError) as e:
        print(f"fitq_to_dynamo: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

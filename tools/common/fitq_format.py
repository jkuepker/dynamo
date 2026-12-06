#!/usr/bin/env python3
"""tools/common/fitq_format.py — offline FITQ v1.0 reader / validator / synthetic builder and the
`.fitq -> .dynamo v2` passthrough helpers (spec §2.2.4 repack fallback, §3.1.2 overlays).

Also owns the byte-exact packers for the `DynamoTensorDesc::reserved[40]` overlays (`DynamoQMeta` 'DQM1',
`FitqMeta` 'FQM1'); `tools/common/dynamo_format.py` is intentionally untouched (lane p6c-format).

Self test:  python3 tools/common/fitq_format.py --self-test
Meta golden (consumed by tests/test_format.cpp):  python3 tools/common/fitq_format.py --emit-meta-golden
Inspect:    python3 tools/common/fitq_format.py --inspect FILE.fitq [--verify-payload]
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

try:  # package import (pytest / tools.common) or direct script execution (also under `python3 -I`)
    from . import dynamo_format as _df
except ImportError:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dynamo_format as _df  # type: ignore

# ---------------------------------------------------------------------------
# Constants (mirror include/dynamo/format.hpp)
# ---------------------------------------------------------------------------
DYNAMOQ_META_MAGIC = 0x314D5144  # 'DQM1'
FITQ_META_MAGIC = 0x314D5146  # 'FQM1'
DYNAMOQ_META_FMT = "<I8BQIIf8s"  # magic, ver, bits, scale_dtype, rot_in_log2, rot_out_log2, sign_mode, pack_order, flags, seed, sign_idx, act_group, dkl, reserved[8]
FITQ_META_FMT = "<IBBHHHfI20s"  # magic, ver, code, rot_in, rot_out, reserved_u16, unit, sign_idx, reserved[20]
assert struct.calcsize(DYNAMOQ_META_FMT) == 40 and struct.calcsize(FITQ_META_FMT) == 40

FITQ_MAGIC = b"FITQ"
FITQ_MAX_HEADER = 128 << 20
FITQ_PART_ALIGN = 64
PAGE = 16384
NO_INDEX = 0xFFFFFFFF
REPACK_HINT = "fitq: interleaved residency classes; repack with tools/packers/qwen4/fitq_to_dynamo.py"


class QuantKindExt(IntEnum):
    DynamoQ_WHT_Int8 = 13
    DynamoQ_WHT_Int4 = 14
    DynamoQ_WHT_Int2 = 15
    DynamoQ_Row_Int4 = 16
    Fitq_Packed = 17
    Fitq_Plain8 = 18
    Fitq_Int8Row = 19


class FitqCode(IntEnum):
    Unknown = 0
    T2 = 1
    T2p5 = 2
    T3 = 3
    T3p5 = 4
    T4 = 5
    T5 = 6
    T6 = 7
    Plain8 = 8
    Int8Row = 9
    Bf16 = 10
    I64 = 11
    SignBits = 12


# name -> (L, kS, W, centre256, kS_c, f_bits, is_q2, sc, delta, W_c, W_f)   (FORMAT.md §6.6)
CODE_SPECS: dict[str, tuple] = {
    "t2": (32, 8, 16, 32347, 0, 0, False, 0, 0, 16, 0),
    "t2p5": (32, 10, 20, 32347, 0, 0, False, 0, 0, 20, 0),
    "t3": (32, 12, 24, 32347, 0, 0, False, 0, 0, 24, 0),
    "t3p5": (24, 14, 28, 5376, 6, 2, True, 1, 4, 12, 16),
    "t4": (32, 16, 32, 7296, 8, 2, False, 1, 4, 16, 16),
    "t5": (32, 20, 40, 29312, 8, 3, False, 4, 7, 16, 24),
    "t6": (32, 24, 48, 28800, 8, 4, False, 4, 3, 16, 32),
}
CODE_ID = {"t2": 1, "t2p5": 2, "t3": 3, "t3p5": 4, "t4": 5, "t5": 6, "t6": 7}
EXACT_ELEM = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
              "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
EXACT_DTYPE_ID = {"BF16": 1, "F16": 2, "U8": 3, "BOOL": 3, "I8": 4, "I32": 5, "U32": 6, "U64": 7, "I64": 7,
                  "F32": 0, "F8_E4M3": 8, "F8_E5M2": 9}
DTYPE_SIGN_BITS = 16


def _self_check_codes() -> None:
    for name, (L, kS, W, c, kSc, f, q2, sc, dl, Wc, Wf) in CODE_SPECS.items():
        assert W == Wc + Wf
        if f:
            assert kS == kSc + 4 * f and Wc == 2 * kSc and Wf == 8 * f
        else:
            assert W == 2 * kS and Wc == W and Wf == 0


_self_check_codes()


# ---------------------------------------------------------------------------
# reserved[40] overlays
# ---------------------------------------------------------------------------
def pack_dynamoq_meta(bits: int, scale_dtype: int, rot_in_log2: int, rot_out_log2: int = 0, sign_mode: int = 0,
                      pack_order: int = 0, flags: int = 0, sign_seed: int = 0, sign_tensor_index: int = NO_INDEX,
                      act_group_id: int = 0, calib_dkl: float = 0.0, meta_version: int = 1) -> bytes:
    return struct.pack(DYNAMOQ_META_FMT, DYNAMOQ_META_MAGIC, meta_version, bits, scale_dtype, rot_in_log2,
                       rot_out_log2, sign_mode, pack_order, flags, sign_seed, sign_tensor_index, act_group_id,
                       calib_dkl, b"\x00" * 8)


def unpack_dynamoq_meta(raw: bytes) -> dict[str, Any]:
    v = struct.unpack(DYNAMOQ_META_FMT, raw)
    if v[0] != DYNAMOQ_META_MAGIC:
        raise ValueError("not a DynamoQMeta overlay (bad magic)")
    keys = ("magic", "meta_version", "bits", "scale_dtype", "rot_in_log2", "rot_out_log2", "sign_mode", "pack_order",
            "flags", "sign_seed", "sign_tensor_index", "act_group_id", "calib_dkl", "reserved")
    return dict(zip(keys, v))


def pack_fitq_meta(code: int, rot_in: int, rot_out: int, unit: float, sign_tensor_index: int = NO_INDEX,
                   meta_version: int = 1) -> bytes:
    return struct.pack(FITQ_META_FMT, FITQ_META_MAGIC, meta_version, int(code), rot_in, rot_out, 0, unit,
                       sign_tensor_index, b"\x00" * 20)


def unpack_fitq_meta(raw: bytes) -> dict[str, Any]:
    v = struct.unpack(FITQ_META_FMT, raw)
    if v[0] != FITQ_META_MAGIC:
        raise ValueError("not a FitqMeta overlay (bad magic)")
    return dict(zip(("magic", "meta_version", "code", "rot_in", "rot_out", "reserved_u16", "unit",
                     "sign_tensor_index", "reserved"), v))


def meta_golden_lines() -> list[str]:
    """Deterministic golden overlays; tests/test_format.cpp rebuilds the same structs and compares hex."""
    out = [
        "dq0 " + pack_dynamoq_meta(4, 2, 7, 0, 1, 0, 0x5, 0, 1234, 77, 0.125).hex(),
        "dq1 " + pack_dynamoq_meta(8, 1, 8, 0, 2, 0, 0x2, 0x0123456789ABCDEF, NO_INDEX, 3, -1.5).hex(),
        "dq2 " + pack_dynamoq_meta(2, 2, 0, 0, 0, 0, 0, 0, NO_INDEX, 0, 0.0).hex(),
        "fq0 " + pack_fitq_meta(FitqCode.T6, 2048, 128, 0.036778420209884644, 42).hex(),
        "fq1 " + pack_fitq_meta(FitqCode.Plain8, 256, 1, 1.0, NO_INDEX).hex(),
        "fq2 " + pack_fitq_meta(FitqCode.Int8Row, 0, 0, 1.0, NO_INDEX).hex(),
    ]
    return out


# ---------------------------------------------------------------------------
# FITQ reader / validator
# ---------------------------------------------------------------------------
class FitqError(ValueError):
    pass


def _no_dups(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise FitqError(f"duplicate JSON key {k!r}")
        d[k] = v
    return d


@dataclass
class FitqRecord:
    name: str
    raw: dict
    kind: str
    role: str
    shape: list
    parts: dict  # name -> (offset, nbytes)

    @property
    def code(self) -> str | None:
        return self.raw.get("code")


@dataclass
class FitqFile:
    path: str
    header_bytes: int
    file_bytes: int
    header: dict
    header_text: bytes
    records: dict = field(default_factory=dict)

    @property
    def data_start(self) -> int:
        return 16 + self.header_bytes

    @property
    def meta(self) -> dict:
        return self.header["meta"]

    @property
    def model_type(self) -> str:
        m = self.meta.get("model") or {}
        return m.get("model_type") or (m.get("config") or {}).get("model_type") or ""

    def read_part(self, rec: FitqRecord, part: str) -> bytes:
        off, n = rec.parts[part]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + off)
            return f.read(n)


def _validate_record(name: str, r: dict, records: dict) -> FitqRecord:
    for k in ("kind", "layer", "role", "shape", "parts"):
        if k not in r:
            raise FitqError(f"{name}: missing {k}")
    kind, shape, parts = r["kind"], r["shape"], {p: tuple(v) for p, v in r["parts"].items()}
    for p, (off, n) in parts.items():
        if off < 0 or n <= 0 or off % FITQ_PART_ALIGN:
            raise FitqError(f"{name}.{p}: bad span ({off}, {n})")
    nb = lambda p: parts[p][1] if p in parts else -1  # noqa: E731
    if kind == "packed":
        spec = CODE_SPECS.get(r.get("code"))
        if spec is None:
            raise FitqError(f"{name}: unknown code")
        L, kS, W, c256 = spec[0], spec[1], spec[2], spec[3]
        if (r["L"], r["kS"], r["V"], r["centre"]) != (L, kS, 4, c256 / 256.0):
            raise FitqError(f"{name}: redundant code constants mismatch")
        N, K = shape
        if N % 16 or K % 16 or nb("streams") != (N // 16) * (K // 16) * W * 4 or nb("s_row") != 2 * N:
            raise FitqError(f"{name}: streams / s_row size mismatch")
        if (r["rot_in"] > 1) != isinstance(r.get("sign_in"), str):
            raise FitqError(f"{name}: sign_in / rot_in mismatch")
        if r["rot_out"] > 1 and nb("out_signs") != 4 * ((N + 31) // 32):
            raise FitqError(f"{name}: out_signs size")
        if r["rot_out"] == 1 and "out_signs" in parts:
            raise FitqError(f"{name}: unexpected out_signs")
    elif kind == "plain8":
        N, K = shape
        if nb("u8") != N * K or nb("s_row") != 2 * N:
            raise FitqError(f"{name}: u8 / s_row size mismatch")
    elif kind == "int8row":
        R, d = shape
        if nb("u8") != R * d or nb("scale") != 2 * R:
            raise FitqError(f"{name}: u8 / scale size mismatch")
    elif kind == "exact":
        es = EXACT_ELEM.get(r.get("dtype"))
        if es is None:
            raise FitqError(f"{name}: unknown dtype")
        n = 1
        for d in shape:
            n *= d
        if nb("data") != n * es:
            raise FitqError(f"{name}: data size mismatch")
    elif kind == "signs":
        if shape != [r["n"]] or nb("bits") != 4 * ((r["n"] + 31) // 32) or r["n"] % r["block"]:
            raise FitqError(f"{name}: signs size")
    return FitqRecord(name, r, kind, r["role"], shape, parts)


def read_fitq(path: str | os.PathLike, verify_payload: bool = False) -> FitqFile:
    path = str(path)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        pre = f.read(16)
        if pre[:4] != FITQ_MAGIC or struct.unpack("<I", pre[4:8])[0] != 1:
            raise FitqError("bad magic / version")
        H = struct.unpack("<Q", pre[8:])[0]
        if H == 0 or H > FITQ_MAX_HEADER or (16 + H) % 64 or 16 + H > size:
            raise FitqError(f"invalid header length {H}")
        raw = f.read(H)
    text = raw.rstrip(b" ")
    if not text or len(raw) - len(text) >= 64 or any(b < 0x20 or b > 0x7E for b in text):
        raise FitqError("header padding / charset")
    hdr = json.loads(text, object_pairs_hook=_no_dups)
    if set(hdr) != {"format", "version", "meta", "tensors"} or hdr["format"] != "FITQ" or hdr["version"] != 1:
        raise FitqError("bad top-level keys")
    marker = b'"signature":"'
    if text.count(marker) != 1:
        raise FitqError("signature marker")
    at = text.index(marker) + len(marker)
    sig = hashlib.sha256(text[:at] + b"0" * 64 + text[at + 64:]).hexdigest()
    if sig != hdr["meta"]["signature"]:
        raise FitqError("meta.signature mismatch")
    canon = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":")).encode()  # noqa: E731
    if canon(hdr) != text:
        raise FitqError("header is not canonical JSON")
    w = hashlib.sha256(b'{"tensor_sha256":' + canon(hdr["meta"]["tensor_sha256"]) + b',"tensors":' + canon(hdr["tensors"]) + b"}")
    if w.hexdigest() != hdr["meta"]["weights_sha256"]:
        raise FitqError("meta.weights_sha256 mismatch")
    ff = FitqFile(path, H, size, hdr, text)
    end = 0
    for name, r in hdr["tensors"].items():
        ff.records[name] = _validate_record(name, r, ff.records)
        for off, n in ff.records[name].parts.values():
            end = max(end, off + n)
    if 16 + H + end != size:
        raise FitqError("file size != end of last part")
    if verify_payload:
        with open(path, "rb") as f:
            for name, rec in ff.records.items():
                h = hashlib.sha256()
                for p in sorted(rec.parts):
                    off, n = rec.parts[p]
                    f.seek(ff.data_start + off)
                    h.update(f.read(n))
                if h.hexdigest() != hdr["meta"]["tensor_sha256"][name]:
                    raise FitqError(f"tensor_sha256 mismatch for {name}")
    return ff


# ---------------------------------------------------------------------------
# Synthetic builder
# ---------------------------------------------------------------------------
def build_fitq_bytes(records: dict[str, tuple[dict, dict[str, bytes]]], meta_extra: dict | None = None) -> bytes:
    """records: name -> (record JSON without `parts`, {part: bytes}); parts are laid out sequentially, 64 B aligned,
    in name order (the layout real converters emit)."""
    tensors, sha, payload, cur = {}, {}, bytearray(), 0
    for name in sorted(records):
        rec, parts = records[name]
        h, spans = hashlib.sha256(), {}
        for p in sorted(parts):
            cur = (cur + 63) // 64 * 64
            payload.extend(b"\0" * (cur - len(payload)))
            payload.extend(parts[p])
            spans[p] = [cur, len(parts[p])]
            cur += len(parts[p])
            h.update(parts[p])
        tensors[name] = dict(rec, parts=spans)
        sha[name] = h.hexdigest()
    canon = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":")).encode()  # noqa: E731
    weights = hashlib.sha256(b'{"tensor_sha256":' + canon(sha) + b',"tensors":' + canon(tensors) + b"}").hexdigest()
    meta = {"names": {"embedding": "e", "experts": "x", "head": "h", "layers": "l"}, "signature": "0" * 64,
            "snapshot": "1.0", "tensor_sha256": sha, "weights_sha256": weights}
    meta.update(meta_extra or {})
    text = canon({"format": "FITQ", "meta": meta, "tensors": tensors, "version": 1})
    at = text.index(b'"signature":"') + len(b'"signature":"')
    text = text[:at] + hashlib.sha256(text).hexdigest().encode() + text[at + 64:]
    H = (16 + len(text) + 63) // 64 * 64 - 16
    return FITQ_MAGIC + struct.pack("<IQ", 1, H) + text + b" " * (H - len(text)) + bytes(payload)


def synthetic_example() -> bytes:
    n = 16
    spec = CODE_SPECS["t4"]
    recs = {
        "w.t4": ({"L": 32, "V": 4, "centre": spec[3] / 256.0, "code": "t4", "effort": "1x", "kS": spec[1], "kind": "packed",
                  "layer": 0, "role": "experts", "rot_in": 1, "rot_out": 1, "shape": [n, n], "sign_in": None, "unit": 0.25},
                 {"streams": bytes(range(256))[: (n // 16) * (n // 16) * spec[2] * 4].ljust(128, b"\1"), "s_row": b"\x00\x3c" * n}),
        "p8": ({"kind": "plain8", "layer": 0, "role": "attn", "rot_in": 1, "rot_out": 1, "shape": [n, n], "sign_in": None},
               {"u8": bytes(range(n * n)), "s_row": b"\x00\x3c" * n}),
        "tbl": ({"kind": "int8row", "layer": -1, "role": "table", "shape": [4, 8]}, {"u8": bytes(32), "scale": b"\x00\x3c" * 4}),
        "ex": ({"dtype": "BF16", "kind": "exact", "layer": -1, "role": "norms", "shape": [8]}, {"data": bytes(16)}),
        "sg": ({"block": 16, "kind": "signs", "layer": -1, "n": 32, "role": "signs", "shape": [32]}, {"bits": b"\x0f\x00\x00\x00" * 1 + bytes(0)}),
    }
    recs["sg"][1]["bits"] = b"\x0f\x00\x00\x00"
    return build_fitq_bytes(recs, {"model": {"model_type": "synth_moe"}})


# ---------------------------------------------------------------------------
# .fitq -> .dynamo v2 passthrough (descriptors with FitqMeta overlays)
# ---------------------------------------------------------------------------
def fitq_to_tensor_inputs(ff: FitqFile, unwired_roles: tuple = ("table",), skip_roles: tuple = ("vision",)):
    """Returns (TensorInput list, {name: FitqMeta bytes}). Byte-identical payloads; aux = s_row || out_signs."""
    inputs, overlays = [], {}
    names = [n for n in sorted(ff.records) if ff.records[n].role not in skip_roles]
    index = {n: i for i, n in enumerate(names)}
    for n in names:
        r = ff.records[n]
        part = lambda p: ff.read_part(r, p)  # noqa: E731
        flags = _df.TensorFlags.UNWIRED if r.role in unwired_roles else 0
        if r.kind == "packed":
            aux = part("s_row") + (part("out_signs") if "out_signs" in r.parts else b"")
            ti = _df.TensorInput(n, _df.DTypeId.U32, QuantKindExt.Fitq_Packed, tuple(r.shape), part("streams"), aux,
                                 scalar_scale=float(r.raw["unit"]), tensor_flags=flags)
            si = index.get(r.raw["sign_in"], NO_INDEX) if r.raw.get("sign_in") else NO_INDEX
            overlays[n] = pack_fitq_meta(CODE_ID[r.code], r.raw["rot_in"], r.raw["rot_out"], r.raw["unit"], si)
        elif r.kind == "plain8":
            aux = part("s_row") + (part("out_signs") if "out_signs" in r.parts else b"")
            ti = _df.TensorInput(n, _df.DTypeId.U8, QuantKindExt.Fitq_Plain8, tuple(r.shape), part("u8"), aux, tensor_flags=flags)
            si = index.get(r.raw["sign_in"], NO_INDEX) if r.raw.get("sign_in") else NO_INDEX
            overlays[n] = pack_fitq_meta(FitqCode.Plain8, r.raw["rot_in"], r.raw["rot_out"], 1.0, si)
        elif r.kind == "int8row":
            ti = _df.TensorInput(n, _df.DTypeId.U8, QuantKindExt.Fitq_Int8Row, tuple(r.shape), part("u8"), part("scale"), tensor_flags=flags)
            overlays[n] = pack_fitq_meta(FitqCode.Int8Row, 0, 0, 1.0, NO_INDEX)
        elif r.kind == "exact":
            ti = _df.TensorInput(n, EXACT_DTYPE_ID.get(r.raw["dtype"], 3), _df.QuantKind.NONE, tuple(r.shape) or (1,), part("data"), tensor_flags=flags)
        else:  # signs
            ti = _df.TensorInput(n, DTYPE_SIGN_BITS, _df.QuantKind.NONE, tuple(r.shape), part("bits"), tensor_flags=flags)
        inputs.append(ti)
    return inputs, overlays


def write_repacked_dynamo(ff: FitqFile, out_path: str | os.PathLike, model_family: int, tokenizer_kind: int, **kw) -> Any:
    """Writes the v2 bundle then patches the FitqMeta overlays into descriptor `reserved[40]` (offset 216)."""
    inputs, overlays = fitq_to_tensor_inputs(ff)
    hdr = _df.write_v2_bundle(out_path, inputs, model_family=model_family, tokenizer_kind=tokenizer_kind, **kw)
    with open(out_path, "r+b") as f:
        for i, t in enumerate(inputs):
            if t.name in overlays:
                f.seek(hdr.table_offset + i * _df.DYNAMO_TENSOR_DESC_BYTES + _df.DESC_OFF_RESERVED)
                f.write(overlays[t.name])
    return hdr


# ---------------------------------------------------------------------------
def self_test() -> None:
    d = unpack_dynamoq_meta(pack_dynamoq_meta(4, 2, 7, sign_mode=1, flags=5, sign_tensor_index=9, act_group_id=3, calib_dkl=0.5))
    assert d["bits"] == 4 and d["sign_tensor_index"] == 9 and d["magic"] == DYNAMOQ_META_MAGIC and d["reserved"] == bytes(8)
    f = unpack_fitq_meta(pack_fitq_meta(FitqCode.T5, 256, 128, 0.5, 7))
    assert f["code"] == 6 and f["rot_out"] == 128 and f["unit"] == 0.5 and f["reserved"] == bytes(20)
    raw = pack_dynamoq_meta(2, 2, 7)
    assert raw[216 - 216:4] == struct.pack("<I", DYNAMOQ_META_MAGIC) and raw[12:20] == bytes(8) and raw[20:24] == b"\xff" * 4
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "s.fitq"
        p.write_bytes(synthetic_example())
        ff = read_fitq(p, verify_payload=True)
        assert len(ff.records) == 5 and ff.model_type == "synth_moe" and ff.data_start % 64 == 0
        bad = bytearray(p.read_bytes())
        bad[-1] ^= 0xFF
        (Path(td) / "b.fitq").write_bytes(bytes(bad))
        read_fitq(Path(td) / "b.fitq")  # header-only passes
        try:
            read_fitq(Path(td) / "b.fitq", verify_payload=True)
            raise AssertionError("payload flip not detected")
        except FitqError:
            pass
        out = Path(td) / "r.dynamo"
        hdr = write_repacked_dynamo(ff, out, model_family=2, tokenizer_kind=2)
        descs = _df.read_tensor_table(out)
        by = {t.name: t for t in descs}
        assert by["w.t4"].quant_kind == QuantKindExt.Fitq_Packed and by["tbl"].tensor_flags & _df.TensorFlags.UNWIRED
        with open(out, "rb") as fh:
            i = [t.name for t in descs].index("w.t4")
            fh.seek(hdr.table_offset + i * 256 + 216)
            assert unpack_fitq_meta(fh.read(40))["code"] == FitqCode.T4
    print("fitq_format self-test OK")


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        self_test()
    elif "--emit-meta-golden" in argv:
        print("\n".join(meta_golden_lines()))
    elif "--inspect" in argv:
        ff = read_fitq(argv[argv.index("--inspect") + 1], verify_payload="--verify-payload" in argv)
        kinds: dict[str, int] = {}
        for r in ff.records.values():
            kinds[r.kind] = kinds.get(r.kind, 0) + 1
        print(json.dumps({"records": len(ff.records), "kinds": kinds, "model_type": ff.model_type, "data_start": ff.data_start}))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

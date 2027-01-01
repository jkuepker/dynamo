"""DynamoQ `.dynamo` v2 packer (spec §3.1, §3.3): `weight_tier = 2`, `flags = 1 << 4`, `DynamoQMeta`, chunked PLE.

  * Quantises (or consumes pre-quantised layer shards from `capture_hessians --quantize-inline`) every tensor
    according to `allocate.py` (hard precision floor stays BF16/FP32/U64 verbatim).  `--profile v1` (default) is the
    spec §3.3 reference; `--profile q4` (DynamoQ-Q4) makes every quantizable linear but lm_head WHT-INT4-g128;
    `--profile q3` / `q3-lite` (DynamoQ-Q3) is `q4` with WHT-INT2-g128 trunk routed experts in the middle layers
    (`--q3-int2-range LO:HI`, default 4:35 / 8:31); `--profile v2` (DynamoQ-v2, hybrid down) keeps the v1 WHT-INT8
    floor on every shared / GDN / attention linear and lm_head, routed gate/up WHT-INT4, and routed `down_proj`
    WHT-INT4 only on the middle trunk layers (`--down-i4-range LO:HI`, default 4:35) -- boundary trunk layers and every
    MTP expert `down_proj` stay WHT-INT8; `--lm-head-bits 8|4` picks the lm_head width in every profile.
  * PLE: `--ple-format row_int4` (default, `DynamoQ_Row_Int4`, quant kind 16) or `row_int8` (`Fitq_Int8Row`, kind 19);
    the PLE table is unwired and independent of `--profile` (identical bytes in v1 / v2 / q4 / q3).
  * WHT tensors:  `quant_kind` 13/14/15, `dtype` I8 / I4_PACKED / I2_PACKED, `shape = [N, K]` *logical*,
    `aux = scales [N, K/G]` (F16 | BF16), `layout_flags = kLayoutNaxNativePacked`, `reserved[40] = DynamoQMeta`.
  * PLE: one unwired `DynamoQ_Row_Int4` tensor `[padded_rows, d]` quantised in `65,536`-row chunks straight from the
    (possibly 41 GB, BF16) source shards: peak RAM is one chunk, never the table.
  * Optional FP8 `mtp.*` sidecar copied verbatim (16 KiB-aligned by the format's `MTP_MODULE` rule).
  * Own streaming writer: `df.TensorInput` is not edited; `DynamoTensorDesc.pack` zero-fills `reserved[40]`, so the
    40 B overlay is patched into the packed descriptor bytes (a compatibility adapter that keeps working after
    `p6c-format` teaches `tools/common/dynamo_format.py` the same enums / `pack_dynamoq_meta`).

`pack_tiny_dynamoq_bundle` packs the synthetic `qwen4_tiny` fixture (FP8 layout; opt-in `allow_fp8_source`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from tools.common import dtypes as dt
from tools.common import dynamo_format as df
from tools.packers.qwen4 import ple_pack
from tools.packers.qwen4 import pack_qwen4 as pq

from . import allocate as al
from . import gptq_ldlq as gq
from . import wht

# ---------------------------------------------------------------------------
# Constants (getattr-fallback: `p6c-format` may or may not have landed in tools/common/dynamo_format.py yet)
# ---------------------------------------------------------------------------
def _enum(cls: Any, name: str, default: int) -> int:
    return int(getattr(cls, name, default))


QK_INT8 = _enum(df.QuantKind, "DynamoQ_WHT_Int8", 13)
QK_INT4 = _enum(df.QuantKind, "DynamoQ_WHT_Int4", 14)
QK_INT2 = _enum(df.QuantKind, "DynamoQ_WHT_Int2", 15)
QK_ROW_INT4 = _enum(df.QuantKind, "DynamoQ_Row_Int4", 16)
QK_FITQ_INT8ROW = _enum(df.QuantKind, "Fitq_Int8Row", 19)
DT_I8 = _enum(df.DTypeId, "I8", 4)
DT_U8 = _enum(df.DTypeId, "U8", 5)
DT_I4_PACKED = _enum(df.DTypeId, "I4_PACKED", 14)
DT_I2_PACKED = _enum(df.DTypeId, "I2_PACKED", 15)
DT_F16 = _enum(df.DTypeId, "F16", 2)
DT_BF16 = _enum(df.DTypeId, "BF16", 1)
LAYOUT_NAX_NATIVE_PACKED = 1 << 4  # kLayoutNaxNativePacked
for _n in ("NAX_NATIVE_PACKED", "kLayoutNaxNativePacked"):
    if hasattr(df.TensorLayoutFlags, _n):
        LAYOUT_NAX_NATIVE_PACKED = int(getattr(df.TensorLayoutFlags, _n))
WEIGHT_TIER_DYNAMOQ = 2      # qwen4::WeightTier::DynamoQ
FLAG_DYNAMOQ = 1 << 4        # kQw4FlagDynamoQ
NO_INDEX = 0xFFFFFFFF
META_FLAG_SYMMETRIC, META_FLAG_INV_B, META_FLAG_SHARED_ACT = 1, 2, 4
DESC_RESERVED_OFF, DESC_RESERVED_LEN = df.DESC_OFF_RESERVED, 40
PLE_CHUNK_ROWS = 65_536
DEFAULT_BASE_SEED = 0x4459_4E41_4D4F_5131  # "DYNAMOQ1"
SCHEME = "dynamoq-wht128-v1"
_QK = {8: QK_INT8, 4: QK_INT4, 2: QK_INT2}
_DT = {8: DT_I8, 4: DT_I4_PACKED, 2: DT_I2_PACKED}
_SDT_CODE = {gq.SCALE_F16: DT_F16, gq.SCALE_BF16: DT_BF16}

_META_FMT = "<I8BQIIf8s"  # magic, ver, bits, scale_dtype, rot_in, rot_out, sign_mode, pack_order, flags, seed, sidx, gid, dkl, rsv
assert struct.calcsize(_META_FMT) == 40


def pack_meta(*, bits: int, scale_dtype: int, rot_in_log2: int, rot_out_log2: int = 0, sign_mode: int = 0,
              pack_order: int = 0, flags: int = 0, sign_seed: int = 0, sign_tensor_index: int = NO_INDEX,
              act_group_id: int = 0, calib_dkl: float = 0.0) -> bytes:
    """40 B `DynamoQMeta` overlay.  Prefers the repo's `pack_dynamoq_meta` (dynamo_format after `p6c-format`, else
    `fitq_format`); falls back to a local `struct` layout that is byte-identical to `format.hpp`."""
    kw = dict(bits=bits, scale_dtype=scale_dtype, rot_in_log2=rot_in_log2, rot_out_log2=rot_out_log2,
              sign_mode=sign_mode, pack_order=pack_order, flags=flags, sign_seed=sign_seed,
              sign_tensor_index=sign_tensor_index, act_group_id=act_group_id, calib_dkl=calib_dkl)
    fn = getattr(df, "pack_dynamoq_meta", None)
    if fn is None:
        try:
            from tools.common import fitq_format as _ff

            fn = getattr(_ff, "pack_dynamoq_meta", None)
        except Exception:  # pragma: no cover - optional module
            fn = None
    if fn is not None:
        try:
            out = fn(**kw)
            if isinstance(out, (bytes, bytearray)) and len(out) == 40:
                return bytes(out)
        except TypeError:  # signature drift between lanes -> local layout
            pass
    return struct.pack(_META_FMT, 0x314D5144, 1, bits, scale_dtype, rot_in_log2, rot_out_log2, sign_mode, pack_order,
                       flags, sign_seed & 0xFFFFFFFFFFFFFFFF, sign_tensor_index, act_group_id, calib_dkl, b"\x00" * 8)


def unpack_meta(raw: bytes) -> dict[str, Any]:
    v = struct.unpack(_META_FMT, bytes(raw))
    keys = ("magic", "meta_version", "bits", "scale_dtype", "rot_in_log2", "rot_out_log2", "sign_mode", "pack_order",
            "flags", "sign_seed", "sign_tensor_index", "act_group_id", "calib_dkl", "reserved")
    return dict(zip(keys, v))


# ---------------------------------------------------------------------------
# Source access (pread per tensor: no mmap residency, so RSS stays bounded)
# ---------------------------------------------------------------------------
class SourceFormatError(RuntimeError):
    pass


def read_extent(path: Path, off: int, n: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(off)
        b = f.read(n)
    if len(b) != n:
        raise IOError(f"{path}: short read ({len(b)} < {n} at {off})")
    return b


def decode_raw(dtype: str, shape: Sequence[int], raw: bytes) -> np.ndarray:
    if dtype == "BF16":
        return dt.bf16_u16_to_f32(np.frombuffer(raw, "<u2")).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, "<f4").reshape(shape).astype(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, "<f2").reshape(shape).astype(np.float32)
    if dtype == "F8_E4M3":
        return dt.fp8_e4m3_to_f32(np.frombuffer(raw, np.uint8)).reshape(shape)
    if dtype == "I64":
        return np.frombuffer(raw, "<i8").reshape(shape).astype(np.int64)
    raise ValueError(f"unsupported source dtype {dtype}")


def expand_stacked_experts(tensors: Mapping[str, pq.SrcTensor]) -> dict[str, pq.SrcTensor]:
    """Expand BF16 3D fused stacked experts (`mlp.experts.{gate_up,down}_proj`) into virtual per-expert slices."""
    out: dict[str, pq.SrcTensor] = {}
    for name, s in tensors.items():
        if name.endswith(".mlp.experts.gate_up_proj") and len(s.shape) == 3:
            e_cnt, two_i, d = s.shape
            if two_i % 2 != 0:
                raise SourceFormatError(f"{name}: gate_up_proj odd dim {two_i}")
            inter = two_i // 2
            isz = pq.ST_ITEMSIZE[s.dtype]
            half_bytes = inter * d * isz
            prefix = name[:-len("gate_up_proj")]
            for e in range(e_cnt):
                gname = f"{prefix}{e}.gate_proj.weight"
                uname = f"{prefix}{e}.up_proj.weight"
                out[gname] = pq.SrcTensor(gname, s.dtype, (inter, d), s.path, s.offset + (2 * e) * half_bytes, half_bytes)
                out[uname] = pq.SrcTensor(uname, s.dtype, (inter, d), s.path, s.offset + (2 * e + 1) * half_bytes, half_bytes)
        elif name.endswith(".mlp.experts.down_proj") and len(s.shape) == 3:
            e_cnt, d, inter = s.shape
            isz = pq.ST_ITEMSIZE[s.dtype]
            ebytes = d * inter * isz
            prefix = name[:-len("down_proj")]
            for e in range(e_cnt):
                dname = f"{prefix}{e}.down_proj.weight"
                out[dname] = pq.SrcTensor(dname, s.dtype, (d, inter), s.path, s.offset + e * ebytes, ebytes)
        else:
            out[name] = s
    return out


class SourceReader:
    """Lazy tensor access over a scanned HF checkpoint (`pq.scan_checkpoint`)."""

    def __init__(self, ck: pq.Checkpoint, *, allow_fp8_source: bool = False):
        assert ck.tensors is not None
        self.ck, self.t, self.allow_fp8 = ck, expand_stacked_experts(ck.tensors), allow_fp8_source

    def has(self, name: str) -> bool:
        return name in self.t

    def raw(self, name: str) -> bytes:
        s = self.t[name]
        return read_extent(s.path, s.offset, s.nbytes)

    def f32(self, name: str) -> np.ndarray:
        s = self.t[name]
        return decode_raw(s.dtype, s.shape, self.raw(name))

    def rows_f32(self, name: str, a: int, b: int) -> np.ndarray:
        s = self.t[name]
        isz = pq.ST_ITEMSIZE[s.dtype]
        rb = int(np.prod(s.shape[1:], dtype=np.int64)) * isz
        raw = read_extent(s.path, s.offset + a * rb, (b - a) * rb)
        return decode_raw(s.dtype, (b - a,) + tuple(s.shape[1:]), raw)

    def is_fp8_expert(self, name: str) -> bool:
        return self.t[name].dtype == "F8_E4M3"

    def linear_f32(self, name: str) -> np.ndarray:
        """FP32 weight; FP8 block-128 experts are dequantised only behind `allow_fp8_source` (never double-quantise)."""
        s = self.t[name]
        if s.dtype != "F8_E4M3":
            return self.f32(name)
        if not self.allow_fp8:
            raise SourceFormatError(
                f"{name} is FP8 in the source checkpoint; DynamoQ must be quantised from the BF16 `Qwen/Qwen4-35B-A3B` "
                "weights (spec §3.0: never double-quantise trunk weights from FP8). Pass allow_fp8_source=True only "
                "for the synthetic tiny fixture / tests.")
        w = self.f32(name)
        sc = self.f32(name[: -len(".weight")] + ".weight_scale_inv")
        N, K = w.shape
        blk = pq.FP8_BLOCK
        return (w * np.repeat(np.repeat(sc, blk, 0), blk, 1)[:N, :K]).astype(np.float32)


class ShardedRows:
    """Row view `[R, d]` over the concatenated PLE shards (BF16, or FP8 * scale behind `allow_fp8_source`)."""

    def __init__(self, reader: SourceReader, names: Sequence[str], scale: float | None):
        self.reader, self.names, self.scale = reader, list(names), scale
        shp = [reader.t[n].shape for n in names]
        self.d = int(shp[0][1])
        self.rows = [int(s[0]) for s in shp]
        if any(int(s[1]) != self.d for s in shp):
            raise SourceFormatError("PLE shards disagree on the row width")
        self.starts = np.concatenate([[0], np.cumsum(self.rows)]).astype(np.int64)
        fp8 = [reader.t[n].dtype == "F8_E4M3" for n in names]
        if any(fp8):
            if not reader.allow_fp8:
                raise SourceFormatError("PLE table is FP8 in the source; use the BF16 checkpoint (or allow_fp8_source)")
            if scale is None:
                raise SourceFormatError("FP8 PLE table without weight_scale")
        self.fp8 = any(fp8)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.starts[-1]), self.d

    def __getitem__(self, sl: slice) -> np.ndarray:
        a, b, _ = sl.indices(self.shape[0])
        out = np.empty((b - a, self.d), dtype=np.float32)
        i = int(np.searchsorted(self.starts, a, side="right")) - 1
        pos = a
        while pos < b:
            lo = pos - int(self.starts[i])
            hi = min(self.rows[i], lo + (b - pos))
            blk = self.reader.rows_f32(self.names[i], lo, hi)
            if self.fp8:
                blk = (blk * np.float32(self.scale)).astype(np.float32)
            out[pos - a:pos - a + (hi - lo)] = blk
            pos += hi - lo
            i += 1
        return out


class ChunkedRowInt4:
    """`DynamoQ_Row_Int4` of a row source, produced `chunk_rows` at a time (data and aux in one source pass)."""

    class _Len:
        def __init__(self, n: int):
            self.n = n

        def __len__(self) -> int:
            return self.n

        def __bool__(self) -> bool:
            return self.n > 0

    def __init__(self, rows: Any, chunk_rows: int = PLE_CHUNK_ROWS):
        self.rows, self.chunk_rows = rows, int(chunk_rows)
        R, d = rows.shape
        if d % 2:
            raise ValueError("row width must be even")
        self.R, self.d = int(R), int(d)
        self.data = self._Len(self.R * (self.d // 2))
        self.aux = self._Len(self.R * 2)

    def iter_pairs(self) -> Iterator[tuple[bytes, bytes]]:
        for a in range(0, self.R, self.chunk_rows):
            packed, s16 = wht.quantize_row_int4(self.rows[a:a + self.chunk_rows])
            yield np.ascontiguousarray(packed).tobytes(), np.ascontiguousarray(s16.astype("<f2")).tobytes()


class ChunkedRowInt8:
    """`Fitq_Int8Row` of a row source, produced `chunk_rows` at a time (U8 data [R, d] + F16 aux [R])."""

    def __init__(self, rows: Any, chunk_rows: int = PLE_CHUNK_ROWS):
        self.rows, self.chunk_rows = rows, int(chunk_rows)
        R, d = rows.shape
        self.R, self.d = int(R), int(d)
        self.data = ChunkedRowInt4._Len(self.R * self.d)
        self.aux = ChunkedRowInt4._Len(self.R * 2)

    def iter_pairs(self) -> Iterator[tuple[bytes, bytes]]:
        for a in range(0, self.R, self.chunk_rows):
            u8, s16 = wht.quantize_row_int8(self.rows[a:a + self.chunk_rows])
            yield np.ascontiguousarray(u8).tobytes(), np.ascontiguousarray(s16.astype("<f2")).tobytes()


# ---------------------------------------------------------------------------
# Tensors to emit
# ---------------------------------------------------------------------------
@dataclass
class DqTensor:
    name: str
    dtype: int
    quant_kind: int
    shape: tuple[int, ...]
    data: Any                       # bytes | np.ndarray | pq.Payload | _Len proxy (when `pair` is set)
    aux: Any = None
    layout_flags: int = 0
    group_size: int = 0
    scalar_scale: float = 1.0
    tensor_flags: int = 0
    meta: bytes | None = None       # 40 B DynamoQMeta overlay for quant_kind in [13, 16]
    pair: ChunkedRowInt4 | ChunkedRowInt8 | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def as_input(self) -> df.TensorInput:
        data = self.pair.data if self.pair else _as_blob(self.data)
        aux = self.pair.aux if self.pair else (_as_blob(self.aux) if self.aux is not None else None)
        return df.TensorInput(name=self.name, dtype=self.dtype, quant_kind=self.quant_kind, shape=tuple(self.shape),
                              data=data, aux=aux, layout_flags=self.layout_flags, group_size=self.group_size,
                              scalar_scale=self.scalar_scale, tensor_flags=self.tensor_flags)  # type: ignore[arg-type]


def _as_blob(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x).tobytes()
    return x


def _chunks(blob: Any, chunk: int = pq.CHUNK_BYTES) -> Iterator[bytes]:
    if isinstance(blob, pq.Payload):
        yield from blob.iter_chunks(chunk)
    elif blob:
        mv = memoryview(blob)
        for i in range(0, len(mv), chunk):
            yield bytes(mv[i:i + chunk])


# ---------------------------------------------------------------------------
# Quantisation of one linear
# ---------------------------------------------------------------------------
@dataclass
class QuantizedLinear:
    fmt: al.Fmt
    shape: tuple[int, int]
    data: np.ndarray                # uint8 packed (or int8 for INT8) row-major
    scales: np.ndarray              # float64 [N, K/G]
    scale_dtype: str
    h_error: float | None
    damp: float
    rtn_error: float | None = None

    @property
    def scale_bytes(self) -> bytes:
        return gq.scales_to_bytes(self.scales, self.scale_dtype)


def pack_codes(q: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        return np.ascontiguousarray(q.astype(np.int8))
    if bits == 4:
        return wht.pack_i4_lsb(q)
    if bits == 2:
        return wht.pack_i2_lsb(q)
    raise ValueError(bits)


def quantize_linear(
    W: np.ndarray | Callable[[int, int], np.ndarray],
    shape: tuple[int, int],
    fmt: al.Fmt,
    *,
    seed: int,
    H: np.ndarray | None = None,
    factor: gq.HessianFactor | None = None,
    backend: str | None = None,
    device: str = "cpu",
    row_batch: int = 8192,
    damp_frac: float = 0.01,
    scale_dtype: str = "auto",
) -> QuantizedLinear:
    """Rotate (`W'' = W D_sigma H_128 / 128`, FP64) and quantise `W [N, K]` with LDLQ/GPTQ (or RTN when `H is None`).

    `W` may be an array or a `(a, b) -> rows` callable so `lm_head`-sized matrices never exist in FP64 at once.
    """
    N, K = shape
    if not fmt.rotated:
        raise ValueError(f"{fmt.name} is not a WHT format")
    if K % wht_block(fmt):
        raise ValueError(f"K={K} not a multiple of the WHT block")
    get = (lambda a, b: np.asarray(W[a:b])) if not callable(W) else W
    if H is not None and factor is None:
        factor = gq.prepare_hessian(H, damp_frac=damp_frac, backend=backend or gq.default_backend(), device=device)

    def run(sdt: str) -> list[gq.QuantResult]:
        out = []
        for a in range(0, N, row_batch):
            b = min(N, a + row_batch)
            Wr = wht.rotate_weights_wht(get(a, b), 128, seed)
            out.append(gq.quantize_weight(Wr, H, bits=fmt.bits, group_size=fmt.group_size, scale_dtype=sdt,
                                          backend=backend, device=device, factor=factor, damp_frac=damp_frac))
        return out

    parts = run(scale_dtype)
    if len({p.scale_dtype for p in parts}) > 1:  # batches disagreed: one tensor, one scale dtype -> redo in BF16
        parts = run(gq.SCALE_BF16)
    q = np.concatenate([p.q for p in parts], 0) if len(parts) > 1 else parts[0].q
    S = np.concatenate([p.scales for p in parts], 0) if len(parts) > 1 else parts[0].scales
    err = None if H is None else float(sum(p.h_error or 0.0 for p in parts))
    return QuantizedLinear(fmt, (N, K), pack_codes(q, fmt.bits), S, parts[0].scale_dtype, err, parts[0].damp)


def source_rows_fn(reader: SourceReader, name: str) -> Callable[[int, int], np.ndarray]:
    """`(a, b) -> W[a:b]` FP32 rows of a source linear (FP8 experts dequantised once, behind `allow_fp8_source`)."""
    if reader.is_fp8_expert(name):
        full = reader.linear_f32(name)
        return lambda a, b: full[a:b]
    return lambda a, b: reader.rows_f32(name, a, b)


def wht_block(fmt: al.Fmt) -> int:
    return al.WHT_BLOCK


def dq_tensor_for(name: str, ql: QuantizedLinear, role: al.TensorRole, *, base_seed: int, tensor_flags: int = 0,
                  num_layers: int = 40) -> DqTensor:
    shared = role.act_group in ("gdn_in", "moe_in")
    seed = wht.derive_seed(base_seed, role.layer_slot, al.ACT_GROUP_CODE[role.act_group or "lm_head"])
    meta = pack_meta(
        bits=ql.fmt.bits, scale_dtype=_SDT_CODE[ql.scale_dtype], rot_in_log2=7, sign_mode=2,
        flags=META_FLAG_SYMMETRIC | META_FLAG_INV_B | (META_FLAG_SHARED_ACT if shared else 0),
        sign_seed=seed, sign_tensor_index=NO_INDEX, act_group_id=role.act_group_id(num_layers),
        calib_dkl=float(ql.h_error or 0.0) if ql.h_error is not None and np.isfinite(ql.h_error) else 0.0)
    return DqTensor(
        name=name, dtype=_DT[ql.fmt.bits], quant_kind=_QK[ql.fmt.bits], shape=ql.shape, data=ql.data,
        aux=ql.scale_bytes, layout_flags=LAYOUT_NAX_NATIVE_PACKED, group_size=ql.fmt.group_size,
        tensor_flags=tensor_flags, meta=meta,
        stats={"h_error": ql.h_error, "damp": ql.damp, "scale_dtype": ql.scale_dtype, "fmt": ql.fmt.name, "seed": seed})


def seed_for(role: al.TensorRole, base_seed: int) -> int:
    return wht.derive_seed(base_seed, role.layer_slot, al.ACT_GROUP_CODE[role.act_group or "lm_head"])


# ---------------------------------------------------------------------------
# Layer shards (written by capture_hessians --quantize-inline, consumed here)
# ---------------------------------------------------------------------------
def write_shard(shard_dir: str | os.PathLike[str], tag: str, tensors: Sequence[DqTensor]) -> Path:
    """`<tag>.dqs` (concatenated payloads) + `<tag>.json` (index).  Only already-materialised tensors."""
    d = Path(shard_dir)
    d.mkdir(parents=True, exist_ok=True)
    index = []
    off = 0
    with open(d / f"{tag}.dqs.part", "wb") as f:
        for t in tensors:
            ent = {"name": t.name, "dtype": t.dtype, "quant_kind": t.quant_kind, "shape": list(t.shape),
                   "layout_flags": t.layout_flags, "group_size": t.group_size, "tensor_flags": t.tensor_flags,
                   "scalar_scale": t.scalar_scale, "meta": t.meta.hex() if t.meta else None, "stats": {
                       k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in t.stats.items()}}
            for key, blob in (("data", t.data), ("aux", t.aux)):
                if blob is None:
                    ent[key] = None
                    continue
                n = 0
                start = off
                for c in _chunks(_as_blob(blob)):
                    f.write(c)
                    n += len(c)
                off += n
                ent[key] = [start, n]
            index.append(ent)
    os.replace(d / f"{tag}.dqs.part", d / f"{tag}.dqs")
    (d / f"{tag}.json").write_text(json.dumps({"version": 1, "tensors": index}, separators=(",", ":")))
    return d / f"{tag}.json"


def load_shard(shard_dir: str | os.PathLike[str], tag: str) -> list[DqTensor]:
    d = Path(shard_dir)
    idx = json.loads((d / f"{tag}.json").read_text())
    path = d / f"{tag}.dqs"
    out = []
    for e in idx["tensors"]:
        def seg(k: str) -> Any:
            return None if e[k] is None else pq.Payload([(path, e[k][0], e[k][1])])

        out.append(DqTensor(
            name=e["name"], dtype=e["dtype"], quant_kind=e["quant_kind"], shape=tuple(e["shape"]), data=seg("data"),
            aux=seg("aux"), layout_flags=e["layout_flags"], group_size=e["group_size"], scalar_scale=e["scalar_scale"],
            tensor_flags=e["tensor_flags"], meta=bytes.fromhex(e["meta"]) if e["meta"] else None, stats=e.get("stats", {})))
    return out


def list_shards(shard_dir: str | os.PathLike[str]) -> list[str]:
    return sorted(p.stem for p in Path(shard_dir).glob("*.json"))


# ---------------------------------------------------------------------------
# Streaming bundle writer with the reserved[40] adapter
# ---------------------------------------------------------------------------
def patched_desc_bytes(d: df.DynamoTensorDesc, meta: bytes | None) -> bytes:
    raw = bytearray(d.pack(df.FORMAT_VERSION_V2))
    if meta is not None:
        if len(meta) != DESC_RESERVED_LEN:
            raise ValueError("DynamoQMeta overlay must be 40 bytes")
        raw[DESC_RESERVED_OFF:DESC_RESERVED_OFF + DESC_RESERVED_LEN] = meta
    return bytes(raw)


def write_dynamoq_bundle(
    output_path: str | os.PathLike[str],
    tensors: Sequence[DqTensor],
    *,
    metadata_json: dict[str, Any] | None = None,
    source_sha256: bytes = b"\x00" * 32,
    model_family: int = df.ModelFamily.QWEN4,
    tokenizer_kind: int = df.TokenizerKind.QWEN4_TIKTOKEN,
    weight_tier: int = WEIGHT_TIER_DYNAMOQ,
    flags: int = FLAG_DYNAMOQ,
    draft_tier: int = 0,
    checksums: bool | None = None,
    fingerprint: bool | None = None,
) -> df.DynamoHeader:
    """Layout identical to `df.write_v2_bundle` (128 B tensors, 16 KiB slabs, MTP page break); payloads are streamed."""
    output_path = Path(output_path)
    xxh, b3 = pq._hash_modules(checksums, fingerprint)
    inputs = [t.as_input() for t in tensors]
    json_raw = json.dumps(metadata_json, separators=(",", ":")).encode("utf-8") if metadata_json else b""
    lay = pq.compute_layout(inputs, len(json_raw))
    wired = [i for i, t in enumerate(inputs) if not (t.tensor_flags & df.TensorFlags.UNWIRED)]
    unwired = [i for i, t in enumerate(inputs) if t.tensor_flags & df.TensorFlags.UNWIRED]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".part")
    try:
        with tmp.open("wb") as f:
            f.truncate(lay.total_file_bytes)
            for base, idxs in ((lay.data_offset, wired), (lay.unwired_data_offset, unwired)):
                for i in idxs:
                    t, d = tensors[i], lay.descs[i]
                    h = xxh.xxh64(seed=0) if xxh is not None else None
                    if t.pair is not None:
                        pos_d, pos_a = base + d.data_offset, base + d.aux_offset
                        wrote_d = wrote_a = 0
                        for cd, ca in t.pair.iter_pairs():
                            f.seek(pos_d)
                            f.write(cd)
                            f.seek(pos_a)
                            f.write(ca)
                            pos_d += len(cd)
                            pos_a += len(ca)
                            wrote_d += len(cd)
                            wrote_a += len(ca)
                            if h is not None:
                                h.update(cd)
                        if wrote_d != d.byte_length or wrote_a != d.aux_bytes:
                            raise AssertionError(f"{t.name}: chunked write {wrote_d}/{wrote_a} != {d.byte_length}/{d.aux_bytes}")
                    else:
                        f.seek(base + d.data_offset)
                        n = 0
                        for c in _chunks(inputs[i].data):
                            f.write(c)
                            n += len(c)
                            if h is not None:
                                h.update(c)
                        if n != d.byte_length:
                            raise AssertionError(f"{t.name}: wrote {n} != {d.byte_length}")
                        if inputs[i].aux:
                            f.seek(base + d.aux_offset)
                            n = 0
                            for c in _chunks(inputs[i].aux):
                                f.write(c)
                                n += len(c)
                            if n != d.aux_bytes:
                                raise AssertionError(f"{t.name}: aux wrote {n} != {d.aux_bytes}")
                    d.checksum_xxh64 = h.intdigest() if h is not None else 0
            table = b"".join(patched_desc_bytes(d, tensors[i].meta) for i, d in enumerate(lay.descs))
            model_fp = b3.blake3(table + json_raw).digest() if b3 is not None else b"\x00" * 32
            header = df.DynamoHeader(
                format_version=df.FORMAT_VERSION_V2, weight_tier=weight_tier, draft_tier=draft_tier,
                model_family=int(model_family), flags=flags, num_tensors=len(tensors), table_offset=lay.table_offset,
                table_bytes=lay.table_bytes, json_meta_offset=lay.json_meta_offset, json_meta_bytes=len(json_raw),
                data_offset=lay.data_offset, data_bytes=lay.data_bytes, total_file_bytes=lay.total_file_bytes,
                model_fp=model_fp, source_sha256=source_sha256, unwired_data_offset=lay.unwired_data_offset,
                unwired_data_bytes=lay.unwired_data_bytes, tokenizer_kind=int(tokenizer_kind))
            f.seek(0)
            f.write(header.pack())
            f.write(table)
            if json_raw:
                f.write(json_raw)
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return header


def read_dynamoq_table(path: str | os.PathLike[str]) -> list[tuple[df.DynamoTensorDesc, dict[str, Any] | None]]:
    """Descriptors **with** the raw `reserved[40]` parsed as `DynamoQMeta` for quant kinds 13..16 (else None)."""
    h = df.read_bundle_header(path)
    with open(path, "rb") as f:
        f.seek(h.table_offset)
        blob = f.read(h.num_tensors * df.DYNAMO_TENSOR_DESC_BYTES)
    out = []
    for i in range(h.num_tensors):
        raw = blob[i * df.DYNAMO_TENSOR_DESC_BYTES:(i + 1) * df.DYNAMO_TENSOR_DESC_BYTES]
        d = df.DynamoTensorDesc.unpack(raw, h.format_version)
        out.append((d, unpack_meta(raw[DESC_RESERVED_OFF:]) if QK_INT8 <= d.quant_kind <= QK_ROW_INT4 else None))
    return out


def dequantize_bundle_tensor(path: str | os.PathLike[str], name: str) -> np.ndarray:
    """Dequantise a DynamoQ tensor back to the **original** (un-rotated) FP64 weight (test / verification helper)."""
    h = df.read_bundle_header(path)
    for d, m in read_dynamoq_table(path):
        if d.name != name:
            continue
        data = np.frombuffer(df.read_tensor_payload(path, h, d), np.uint8)
        N, K = d.shape
        if d.quant_kind == QK_ROW_INT4:
            aux = np.frombuffer(df.read_tensor_payload(path, h, d, aux=True), "<f2")
            return wht.dequantize_row_int4(data.reshape(N, K // 2), aux).astype(np.float64)
        if d.quant_kind == QK_FITQ_INT8ROW:
            aux = np.frombuffer(df.read_tensor_payload(path, h, d, aux=True), "<f2")
            return wht.dequantize_row_int8(data.reshape(N, K), aux).astype(np.float64)
        assert m is not None
        bits = m["bits"]
        q = (data.view(np.int8).reshape(N, K) if bits == 8 else
             (wht.unpack_i4_lsb(data.reshape(N, K // 2)) if bits == 4 else wht.unpack_i2_lsb(data.reshape(N, K // 4))))
        raw_s = df.read_tensor_payload(path, h, d, aux=True)
        if m["scale_dtype"] == DT_F16:
            S = np.frombuffer(raw_s, "<f2").astype(np.float64)
        else:
            S = dt.bf16_u16_to_f32(np.frombuffer(raw_s, "<u2")).astype(np.float64)
        Wr = gq.dequantize(q, S.reshape(N, K // d.group_size), d.group_size)
        return wht.unrotate_weights_wht(Wr, 128, m["sign_seed"])
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Hessian providers (offline path; the capture driver normally quantises inline instead)
# ---------------------------------------------------------------------------
class NpyHessianDir:
    """`<dir>/<key>.npy` rotated Hessians, `key = L{layer}.{group}` | `L{layer}.e{expert}.{group}` | `lm_head`
    (`M{layer}...` for MTP).  Missing key -> `None` (RTN + clip fallback)."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)

    @staticmethod
    def key(role: al.TensorRole) -> str:
        if role.role == "lm_head":
            return "lm_head"
        pre = ("M" if role.is_mtp else "L") + str(role.layer)
        return f"{pre}.e{role.expert}.{role.act_group}" if role.expert is not None else f"{pre}.{role.act_group}"

    def path(self, role: al.TensorRole) -> Path | None:
        p = self.root / f"{self.key(role)}.npy"
        if not p.exists() and role.expert is not None:  # cold expert: fall back to the layer pool
            p = self.root / f"{('M' if role.is_mtp else 'L')}{role.layer}.{role.act_group}.npy"
        return p if p.exists() else None

    def get(self, role: al.TensorRole) -> np.ndarray | None:
        p = self.path(role)
        return None if p is None else np.load(p)


class _FactorCache:
    """LRU of `(H, factor)` per Hessian *file*: all experts of a layer share one pooled Hessian, so one Cholesky serves
    512 gate/up tensors.  Providers without `path()` are queried per tensor.  Bit-identical to the uncached path."""

    def __init__(self, provider: Any, backend: str | None, device: str, size: int = 8):
        self.provider, self.backend, self.device, self.size = provider, backend, device, size
        self.lru: OrderedDict[Path, tuple[np.ndarray, gq.HessianFactor]] = OrderedDict()

    def get(self, role: al.TensorRole) -> tuple[np.ndarray | None, gq.HessianFactor | None]:
        if self.provider is None:
            return None, None
        if not hasattr(self.provider, "path"):
            return self.provider.get(role), None
        p = self.provider.path(role)
        if p is None:
            return None, None
        hit = self.lru.get(p)
        if hit is None:
            H = self.provider.get(role)
            hit = self.lru[p] = (H, gq.prepare_hessian(H, backend=self.backend or gq.default_backend(),
                                                       device=self.device))
            if len(self.lru) > self.size:
                self.lru.popitem(last=False)
        self.lru.move_to_end(p)
        return hit


def check_hessian_coverage(source_dir: str | os.PathLike[str], hessians: NpyHessianDir, *, base_seed: int,
                           formats: Mapping[str, al.Fmt] | None = None, shards_dir: str | os.PathLike[str] | None = None,
                           routed_bits: int = 4, profile: str = "v1", lm_head_bits: int = 8,
                           int2_layers: Sequence[int] | None = None,
                           down_i4_layers: Sequence[int] | None = None) -> list[str]:
    """Header-only preflight of `--hessians`: sorted keys of the *trunk* Hessians that are missing (the packer would
    silently fall back to RTN for them).  MTP is never captured, and shard tensors need none.  Raises `ValueError` when
    the capture's `progress.json` records another `base_seed` (the Hessians would be in the wrong rotated basis)."""
    progress = hessians.root.parent / "progress.json"
    if progress.exists():
        seed = json.loads(progress.read_text()).get("base_seed")
        if seed is not None and int(seed) != base_seed:
            raise ValueError(f"Hessians in {hessians.root} were captured with base_seed=0x{int(seed):016x}, "
                             f"packing with 0x{base_seed:016x}")
    t = expand_stacked_experts(pq.scan_checkpoint(source_dir).tensors)  # type: ignore[arg-type]
    shapes = {n: tuple(s.shape) for n, s in t.items()
              if not n.startswith(pq.VISUAL_PREFIX) and not ple_pack.PLE_SHARD_RE.match(n)}
    fmts = al.plan_formats(shapes, routed_bits=routed_bits, overrides=formats, profile=profile,
                           lm_head_bits=lm_head_bits, int2_layers=int2_layers, down_i4_layers=down_i4_layers)
    prepared: set[str] = set()
    if shards_dir is not None:
        for tag in list_shards(shards_dir):
            prepared.update(x.name for x in load_shard(shards_dir, tag))
    missing = set()
    for n, f in fmts.items():
        role = al.classify(n)
        if f.rotated and role.quantizable and not role.is_mtp and n not in prepared and hessians.path(role) is None:
            pooled = al.TensorRole(n, role.role, role.layer, False, None, role.act_group)
            missing.add(hessians.key(pooled))
    return sorted(missing, key=pq.natural_key)


# ---------------------------------------------------------------------------
# Full-checkpoint packing
# ---------------------------------------------------------------------------
_DTYPE_ID = {k: v[0] for k, v in pq.ST_DTYPES.items()}


def _passthrough(reader: SourceReader, name: str, *, tensor_flags: int = 0) -> DqTensor:
    s = reader.t[name]
    if s.dtype == "I64":
        pq._u64_from_i64(s)  # asserts non-negative
    return DqTensor(name=name, dtype=int(_DTYPE_ID[s.dtype]), quant_kind=int(df.QuantKind.NONE), shape=tuple(s.shape),
                    data=pq.Payload.of(s), tensor_flags=tensor_flags)


def _fp8_source_tensors(reader: SourceReader) -> list[str]:
    return [n for n, s in reader.t.items() if s.dtype == "F8_E4M3" and not ple_pack.PLE_SHARD_RE.match(n)]


@dataclass
class PackReport:
    tensors: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    bytes: dict[str, int] = field(default_factory=dict)
    h_error_sum: float = 0.0
    ldlq: int = 0                   # WHT tensors solved against a Hessian (packed here or in a shard)
    rtn: int = 0                    # WHT tensors that fell back to RTN + clip
    header: df.DynamoHeader | None = None

    def add(self, kind: str, nbytes: int) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + 1
        self.bytes[kind] = self.bytes.get(kind, 0) + nbytes


def _blob_len(x: Any) -> int:
    """Payload bytes of a blob (`len()` of a 2-D packed `ndarray` would be its row count, not its size)."""
    if x is None:
        return 0
    return int(x.nbytes) if isinstance(x, np.ndarray) else len(x)


def build_dynamoq_tensors(
    source_dir: str | os.PathLike[str],
    *,
    formats: Mapping[str, al.Fmt] | None = None,
    routed_bits: int = 4,
    shards_dir: str | os.PathLike[str] | None = None,
    hessians: Any | None = None,
    allow_fp8_source: bool = False,
    include_mtp: bool = True,
    mtp_sidecar_dir: str | os.PathLike[str] | None = None,
    base_seed: int = DEFAULT_BASE_SEED,
    backend: str | None = None,
    device: str = "cpu",
    row_batch: int = 8192,
    ple_chunk_rows: int = PLE_CHUNK_ROWS,
    ple_format: str = "row_int4",
    progress: bool = False,
    profile: str = "v1",
    lm_head_bits: int = 8,
    int2_layers: Sequence[int] | None = None,
    down_i4_layers: Sequence[int] | None = None,
) -> tuple[list[DqTensor], pq.Checkpoint, PackReport, dict[str, Any]]:
    al.check_profile(profile, lm_head_bits, routed_bits, int2_layers, down_i4_layers)
    ck = pq.scan_checkpoint(source_dir)
    reader = SourceReader(ck, allow_fp8_source=allow_fp8_source)
    tc = ck.text_config
    names = [n for n in reader.t if not n.startswith(pq.VISUAL_PREFIX)]  # type: ignore[union-attr]
    shapes = {n: tuple(reader.t[n].shape) for n in names}
    prepared: dict[str, DqTensor] = {}
    if shards_dir is not None:
        for tag in list_shards(shards_dir):
            for t in load_shard(shards_dir, tag):
                prepared[t.name] = t
    fmts = al.plan_formats({n: s for n, s in shapes.items() if not ple_pack.PLE_SHARD_RE.match(n)},
                           routed_bits=routed_bits, overrides=formats, profile=profile, lm_head_bits=lm_head_bits,
                           int2_layers=int2_layers, down_i4_layers=down_i4_layers)
    rep = PackReport()
    cache = _FactorCache(hessians, backend, device)
    out: list[DqTensor] = []
    mtp_meta: dict[str, Any] = {"included": False, "source": None}
    consumed: set[str] = set()
    shard_sets = ple_pack.collect_ple_shards(names)
    geom = ple_pack.PleGeometry.from_text_config(tc) if tc.get("ple_layer_ids") else None

    for n in sorted(names, key=pq.natural_key):
        if n in consumed or n.endswith(".weight_scale_inv") or ple_pack.PLE_SHARD_RE.match(n):
            continue
        is_mtp = n.startswith(pq.MTP_PREFIX)
        if is_mtp and not include_mtp:
            continue
        tflags = int(df.TensorFlags.MTP_MODULE) if is_mtp else 0
        if is_mtp:
            mtp_meta = {"included": True, "source": "bf16" if not allow_fp8_source else "bf16/fp8-dequant"}
        role = al.classify(n)
        fmt = fmts.get(n, al.FMT_BF16)
        if n in prepared:
            t = prepared[n]
            if t.stats.get("profile", profile) != profile:
                raise ValueError(f"{n}: shard was captured for profile={t.stats['profile']!r}, not {profile!r}")
            if (profile != "v1" or lm_head_bits != 8) and t.stats.get("fmt") and al.FORMATS[t.stats["fmt"]] != fmt:
                # capture_hessians plans v1 formats: never let a shard silently contradict the requested preset.
                raise ValueError(f"{n}: pre-quantised shard is {t.stats['fmt']} but profile={profile!r} / "
                                 f"lm_head_bits={lm_head_bits} / int2_layers="
                                 f"{al.resolve_int2_layers(profile, int2_layers)} / down_i4_layers="
                                 f"{al.resolve_down_i4_layers(profile, down_i4_layers)} plans {fmt.name}; "
                                 f"re-quantise the shards or drop --shards")
            t.tensor_flags |= tflags
            out.append(t)
            rep.add(al.FORMATS[t.stats["fmt"]].name if t.stats.get("fmt") else "prepared",
                    _blob_len(t.data) + _blob_len(t.aux))
            continue
        if fmt.rotated and role.quantizable:
            N, K = shapes[n]
            H, factor = cache.get(role)
            ql = quantize_linear(source_rows_fn(reader, n), (N, K), fmt, seed=seed_for(role, base_seed), H=H,
                                 factor=factor, backend=backend, device=device, row_batch=row_batch)
            t = dq_tensor_for(n, ql, role, base_seed=base_seed, tensor_flags=tflags,
                              num_layers=int(tc["num_hidden_layers"]))
            out.append(t)
            rep.add(fmt.name, _blob_len(t.data) + _blob_len(t.aux))
            if ql.h_error:
                rep.h_error_sum += ql.h_error
            if progress and len(out) % 500 == 0:
                print(f"  packed {len(out)} tensors", file=sys.stderr)
            continue
        if reader.t[n].dtype == "F8_E4M3":
            raise SourceFormatError(f"{n}: FP8 tensor on the BF16 hard floor (pass a BF16 source)")
        out.append(_passthrough(reader, n, tensor_flags=tflags))
        rep.add("passthrough", len(out[-1].data))

    # C++ requires gate_proj and up_proj of each routed expert to share bits, group size and scale dtype.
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
            if dt_item.quant_kind in (QK_INT8, QK_INT4, QK_INT2) and dt_item.meta and len(dt_item.meta) == 40:
                gu_pairs.setdefault((r.is_mtp, r.layer, r.expert), {})[r.role] = idx
    num_layers = int(tc["num_hidden_layers"])
    for pair in gu_pairs.values():
        gi, ui = pair.get("routed_gate"), pair.get("routed_up")
        if gi is None or ui is None:
            continue
        mg, mu = unpack_meta(out[gi].meta), unpack_meta(out[ui].meta)  # type: ignore[arg-type]
        if (mg["bits"] == mu["bits"] and out[gi].group_size == out[ui].group_size
                and mg["scale_dtype"] != mu["scale_dtype"]):
            for ti, m in ((gi, mg), (ui, mu)):
                if m["scale_dtype"] == int(df.DTypeId.BF16):
                    continue
                cur = out[ti]
                r = al.classify(cur.name)
                fmt = (al.FORMATS[cur.stats["fmt"]] if cur.stats.get("fmt") in al.FORMATS
                       else fmt_by_shape[(m["bits"], cur.group_size)])
                H, factor = cache.get(r)
                ql = quantize_linear(source_rows_fn(reader, cur.name), cur.shape, fmt,
                                     seed=seed_for(r, base_seed), H=H, factor=factor, backend=backend,
                                     device=device, row_batch=row_batch, scale_dtype=gq.SCALE_BF16)
                out[ti] = dq_tensor_for(cur.name, ql, r, base_seed=base_seed,
                                        tensor_flags=cur.tensor_flags, num_layers=num_layers)

    # --- PLE table (unwired DynamoQ_Row_Int4 or Fitq_Int8Row, chunked) -------------------------------------------
    ple_meta: dict[str, Any] | None = None
    if shard_sets:
        if geom is None:
            raise SourceFormatError("PLE shards present but config has no ple_layer_ids")
        (prefix, ss), = shard_sets.items()
        scale = None
        sname = geom.layer_prefix() + ple_pack.PLE_SCALE_SUFFIX
        if reader.has(sname):
            scale = ple_pack.decode_weight_scale(reader.raw(sname), expect_bits=None)
        src_rows = ShardedRows(reader, ss.names, scale)
        if src_rows.shape != (geom.padded_rows, geom.head_dim):
            raise SourceFormatError(f"PLE rows {src_rows.shape} != geometry {(geom.padded_rows, geom.head_dim)}")
        if ple_format == "row_int8":
            pair_i8 = ChunkedRowInt8(src_rows, ple_chunk_rows)
            out.append(DqTensor(name=ss.table_name, dtype=DT_U8, quant_kind=QK_FITQ_INT8ROW, shape=src_rows.shape,
                                data=pair_i8.data, aux=pair_i8.aux, tensor_flags=int(df.TensorFlags.UNWIRED),
                                meta=None, pair=pair_i8))
            rep.add("Fitq_Int8Row", len(pair_i8.data) + len(pair_i8.aux))
            ple_meta = {**geom.as_json(), "table_tensor": ss.table_name, "format": "fitq_int8row", "unwired": True,
                        "chunk_rows": ple_chunk_rows, "source_dtype": "F8_E4M3*weight_scale" if src_rows.fp8 else "BF16",
                        "source_weight_scale": scale}
        elif ple_format == "row_int4":
            pair = ChunkedRowInt4(src_rows, ple_chunk_rows)
            meta = pack_meta(bits=4, scale_dtype=DT_F16, rot_in_log2=0, sign_mode=0, flags=META_FLAG_SYMMETRIC)
            out.append(DqTensor(name=ss.table_name, dtype=DT_I4_PACKED, quant_kind=QK_ROW_INT4, shape=src_rows.shape,
                                data=pair.data, aux=pair.aux, tensor_flags=int(df.TensorFlags.UNWIRED), meta=meta, pair=pair))
            rep.add(al.FMT_ROW_INT4.name, len(pair.data) + len(pair.aux))
            ple_meta = {**geom.as_json(), "table_tensor": ss.table_name, "format": "dynamoq_row_int4", "unwired": True,
                        "chunk_rows": ple_chunk_rows, "source_dtype": "F8_E4M3*weight_scale" if src_rows.fp8 else "BF16",
                        "source_weight_scale": scale}
        else:
            raise ValueError(f"unsupported ple_format {ple_format!r}")

    # --- optional FP8 MTP sidecar (copied verbatim; MTP_MODULE => 16 KiB aligned) -----------------------------------
    if mtp_sidecar_dir is not None and not mtp_meta["included"]:
        side = pq.build_plan(mtp_sidecar_dir, include_mtp=True)
        for p in side.tensors:
            if p.category != pq.CAT_MTP:
                continue
            ti = p.tensor
            out.append(DqTensor(name=ti.name, dtype=int(ti.dtype), quant_kind=int(ti.quant_kind), shape=tuple(ti.shape),
                                data=ti.data, aux=ti.aux, layout_flags=int(ti.layout_flags), group_size=int(ti.group_size),
                                scalar_scale=float(ti.scalar_scale), tensor_flags=int(ti.tensor_flags)))
            rep.add("mtp_fp8_sidecar", _blob_len(ti.data) + _blob_len(ti.aux))
        mtp_meta = {"included": True, "source": "fp8", "mtp_source": "fp8", "sidecar": str(mtp_sidecar_dir)}

    # trunk / MTP / unwired ordering (matches pack_qwen4's category order; layout puts MTP on a 16 KiB break)
    out.sort(key=lambda t: ((1 if t.tensor_flags & df.TensorFlags.UNWIRED else
                             (0.5 if t.tensor_flags & df.TensorFlags.MTP_MODULE else 0)), pq.natural_key(t.name)))
    for t in out:
        if len(t.name.encode()) >= df.DYNAMO_NAME_MAX:
            raise AssertionError(f"tensor name too long: {t.name}")
    rep.tensors = len(out)
    for t in out:
        if t.quant_kind in (QK_INT8, QK_INT4, QK_INT2) and t.meta is not None:
            if t.stats.get("h_error") is None:
                rep.rtn += 1
            else:
                rep.ldlq += 1
    extra = {"mtp": mtp_meta, "ple": ple_meta, "geom": geom}
    return out, ck, rep, extra


def build_metadata(ck: pq.Checkpoint, rep: PackReport, extra: Mapping[str, Any], *, base_seed: int,
                   calib_sha256: str | None = None, solver: Mapping[str, Any] | None = None,
                   source_name: str = "Qwen/Qwen4-35B-A3B", revision: str | None = None,
                   served_model_name: str = "qwen4-35b-a3b-dynamoq", profile: str = "v1",
                   lm_head_bits: int = 8, int2_layers: Sequence[int] | None = None,
                   down_i4_layers: Sequence[int] | None = None) -> dict[str, Any]:
    """Bundle JSON.  The default preset (`v1`, `lm_head_bits = 8`) is byte-identical to the pre-profile packer;
    anything else additionally records `quant.profile` / `quant.lm_head_bits` (and, for `q3` / `q3-lite`, the
    resolved inclusive `quant.int2_layers = [lo, hi]`).  `quant.scheme` is unchanged: the C++ loader never reads it,
    every tensor's format is self-described by its descriptor + `DynamoQMeta`."""
    tc = ck.text_config
    dims = {k: tc[k] for k in pq._DIM_KEYS if k in tc}
    dims.setdefault("norm_topk_prob", True)
    meta = {
        "schema": "dynamo.bundle/v2", "family": "qwen4", "family_config_version": 1,
        "source": {"hf_repo": source_name, "revision": revision or "unknown",
                   "source_sha256_def": "sha256(config.json || for f in sorted(shards): f.name || raw safetensors header)"},
        "served_model_name": served_model_name,
        "tokenizer": {"kind": "qwen4_tiktoken", "vocab_size": int(tc["vocab_size"]), "bos_id": tc.get("bos_token_id"),
                      "eos_id": tc.get("eos_token_id"),
                      "im_end_id": 248046 if pq.is_qwen4_35b_config(tc) else None},
        "dims": dims,
        "quant": {"scheme": SCHEME, "calib_sha256": calib_sha256, "solver": dict(solver or {"method": "reference"}),
                  "source": source_name, "wht_block": 128, "base_seed": f"0x{base_seed:016x}",
                  "weight_tier": WEIGHT_TIER_DYNAMOQ, "pack_order": 0, "weight_has_1_over_b": True,
                  "norms": "bf16_raw_w", "formats": dict(rep.counts)},
        "ple": extra.get("ple"),
        "mtp": extra.get("mtp"),
        "bytes": {"by_format": dict(rep.bytes), "tensors": rep.tensors},
        "packer": {"tool": "tools/packers/qwen4/dynamoq/pack_dynamoq.py", "git_sha": pq._git_sha()},
    }
    if profile != "v1" or lm_head_bits != 8:
        meta["quant"]["profile"] = profile
        meta["quant"]["lm_head_bits"] = int(lm_head_bits)
    rng = al.resolve_int2_layers(profile, int2_layers)
    if rng is not None:
        meta["quant"]["int2_layers"] = [int(rng[0]), int(rng[1])]
    drng = al.resolve_down_i4_layers(profile, down_i4_layers)
    if drng is not None:
        meta["quant"]["down_i4_layers"] = [int(drng[0]), int(drng[1])]
    return meta


def pack_dynamoq(
    source_dir: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    calib_sha256: str | None = None,
    solver: Mapping[str, Any] | None = None,
    revision: str | None = None,
    source_name: str = "Qwen/Qwen4-35B-A3B",
    checksums: bool | None = None,
    fingerprint: bool | None = None,
    profile: str = "v1",
    lm_head_bits: int = 8,
    int2_layers: Sequence[int] | None = None,
    down_i4_layers: Sequence[int] | None = None,
    **kw: Any,
) -> tuple[df.DynamoHeader, PackReport]:
    """Quantise/pack `source_dir` into `output_path`; extra kwargs go to `build_dynamoq_tensors`."""
    base_seed = int(kw.get("base_seed", DEFAULT_BASE_SEED))
    tensors, ck, rep, extra = build_dynamoq_tensors(source_dir, profile=profile, lm_head_bits=lm_head_bits,
                                                    int2_layers=int2_layers, down_i4_layers=down_i4_layers, **kw)
    meta = build_metadata(ck, rep, extra, base_seed=base_seed, calib_sha256=calib_sha256, solver=solver,
                          revision=revision, source_name=source_name, profile=profile, lm_head_bits=lm_head_bits,
                          int2_layers=int2_layers, down_i4_layers=down_i4_layers)
    header = write_dynamoq_bundle(output_path, tensors, metadata_json=meta, source_sha256=ck.source_sha256,
                                  checksums=checksums, fingerprint=fingerprint)
    rep.header = header
    return header, rep


def pack_tiny_dynamoq_bundle(
    tiny_dir: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    hessians: Any | None = None,
    base_seed: int = DEFAULT_BASE_SEED,
    routed_bits: int = 4,
    include_mtp: bool = True,
    backend: str | None = None,
    formats: Mapping[str, al.Fmt] | None = None,
    ple_format: str = "row_int4",
    checksums: bool | None = False,
    fingerprint: bool | None = False,
    profile: str = "v1",
    lm_head_bits: int = 8,
    int2_layers: Sequence[int] | None = None,
    down_i4_layers: Sequence[int] | None = None,
) -> tuple[df.DynamoHeader, PackReport]:
    """Pack the synthetic `qwen4_tiny` fixture (`tools.eval.qwen4_tiny.write_tiny_fixture(dir, golden=False)`).

    The fixture ships FP8 experts / PLE (the real FP8 checkpoint layout), so `allow_fp8_source=True` is set: this is
    the only sanctioned use of an FP8 source (G1 `qwen4_tiny` DynamoQ fixture); real packs use the BF16 checkpoint.
    """
    return pack_dynamoq(
        tiny_dir, output_path, allow_fp8_source=True, hessians=hessians, base_seed=base_seed, routed_bits=routed_bits,
        include_mtp=include_mtp, backend=backend, formats=formats, ple_format=ple_format,
        solver={"method": "tiny-reference"}, source_name="qwen4_tiny", checksums=checksums, fingerprint=fingerprint,
        profile=profile, lm_head_bits=lm_head_bits, int2_layers=int2_layers, down_i4_layers=down_i4_layers)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _int2_range_arg(spec: str) -> tuple[int, int]:
    try:
        return al.parse_int2_range(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _down_i4_range_arg(spec: str) -> tuple[int, int]:
    try:
        return al.parse_down_i4_range(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


GIB = float(1 << 30)
_GEOM_KEYS = ("hidden_size", "num_hidden_layers", "num_experts", "moe_intermediate_size",
              "shared_expert_intermediate_size", "vocab_size")


def v2_byte_lines(tc: Mapping[str, Any] | None, rep: PackReport | None, *, lm_head_bits: int = 8,
                  down_i4_layers: Sequence[int] | None = None) -> list[str]:
    """Human-readable projected (allocator) and actual (packed) byte accounting of a `v2` pack.

    Projected rows are the trunk table of `al.v2_byte_report` (no MTP, no 128 B / 16 KiB padding) for `tc` (the 35B
    reference geometry when `tc` is `None` / incomplete).  Actual rows are the packed WHT byte totals from `rep`."""
    geom = tc if tc is not None and all(k in tc for k in _GEOM_KEYS) else None
    r = al.v2_byte_report(geom, lm_head_bits=lm_head_bits, down_i4_layers=down_i4_layers)
    lo, hi = r["down_i4_range"]
    out = [
        f"[v2] down_i4_range {lo}:{hi} -> {r['down_i4_layers']} INT4-down trunk layers (projected, trunk only)",
        f"[v2]   v2 wired_trunk          {r['v2_wired_trunk']:>18,d} B ({r['v2_wired_trunk'] / GIB:9.4f} GiB)",
        f"[v2]   v1 wired_trunk          {r['v1_wired_trunk']:>18,d} B ({r['v1_wired_trunk'] / GIB:9.4f} GiB)"
        f"  v2-v1 {r['delta_vs_v1']:+,d} B ({r['delta_vs_v1'] / GIB:+.4f} GiB)",
        f"[v2]   v1 all-INT8-down trunk  {r['v1_down_int8_wired_trunk']:>18,d} B "
        f"({r['v1_down_int8_wired_trunk'] / GIB:9.4f} GiB)  v2-v1dn8 {r['delta_vs_v1_down_int8']:+,d} B "
        f"({r['delta_vs_v1_down_int8'] / GIB:+.4f} GiB)",
    ]
    if rep is not None:
        out.append(f"[v2]   actual packed: WHT-INT8-g128 {rep.bytes.get('WHT-INT8-g128', 0):,d} B "
                   f"(n={rep.counts.get('WHT-INT8-g128', 0)}), WHT-INT4-g128 {rep.bytes.get('WHT-INT4-g128', 0):,d} B "
                   f"(n={rep.counts.get('WHT-INT4-g128', 0)})")
    return out


PACK_EPILOG = """\
DynamoQ-v2 (hybrid down) pack of the BF16 35B checkpoint (RTN WHT-128; add --hessians OUT/hessians for LDLQ):
  python -m tools.packers.qwen4.dynamoq.pack_dynamoq \\
      --source-dir .worktrees/weights/Qwen4-35B-A3B \\
      --output .worktrees/weights/qwen4-35b-a3b-dynamoq-v2.dynamo \\
      --profile v2 --down-i4-range 4:35 --lm-head-bits 8 --ple-format row_int4
Add --mtp-sidecar <FP8 dir> only when the BF16 dir carries no mtp.* tensors.
LDLQ with per-expert Hessians: capture_hessians --quantize-inline --profile v2 --down-i4-range 4:35 --shards DIR, then
add --shards DIR --hessians OUT/hessians here (the latter covers MTP-free tensors the shards lack).  Shards captured
for another profile are rejected.  --hessians fails when a trunk Hessian is missing (--allow-missing-hessians: RTN).
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack Qwen/Qwen4-35B-A3B (BF16) into a DynamoQ .dynamo v2 bundle",
                                 epilog=PACK_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source_pos", nargs="?", metavar="source", help="BF16 HF checkpoint dir (or --source-dir)")
    ap.add_argument("output_pos", nargs="?", metavar="output", help="output .dynamo path (or --output)")
    ap.add_argument("--source-dir", dest="source_opt", metavar="DIR", help="BF16 HF checkpoint dir")
    ap.add_argument("--output", "-o", dest="output_opt", metavar="PATH", help="output .dynamo path")
    ap.add_argument("--profile", default="v1", choices=al.PROFILES,
                    help="v1: spec §3.3 reference (INT4 routed, INT8 dense); q4: DynamoQ-Q4 (WHT-INT4-g128 everywhere "
                         "but lm_head and the BF16 hard floor); q3 / q3-lite: DynamoQ-Q3 (q4 with WHT-INT2-g128 trunk "
                         "routed experts in the middle layers, see --q3-int2-range); v2: DynamoQ-v2 hybrid down (v1 "
                         "INT8 floor, routed gate/up WHT-INT4, routed down WHT-INT4 on --down-i4-range trunk layers, "
                         "WHT-INT8 on boundary trunk layers and MTP)")
    ap.add_argument("--lm-head-bits", type=int, default=8, choices=al.LM_HEAD_BITS)
    ap.add_argument("--q3-int2-range", type=_int2_range_arg, default=None, metavar="LO:HI",
                    help="q3 / q3-lite only: inclusive trunk layers whose routed experts are WHT-INT2-g128 "
                         f"(default {al.Q3_INT2_LAYERS['q3'][0]}:{al.Q3_INT2_LAYERS['q3'][1]} for q3, "
                         f"{al.Q3_INT2_LAYERS['q3-lite'][0]}:{al.Q3_INT2_LAYERS['q3-lite'][1]} for q3-lite)")
    ap.add_argument("--down-i4-range", type=_down_i4_range_arg, default=None, metavar="LO:HI",
                    help="v2 only: inclusive trunk layers whose routed down_proj is WHT-INT4-g128 (default "
                         f"{al.V2_DOWN_I4_LAYERS[0]}:{al.V2_DOWN_I4_LAYERS[1]}); other trunk layers and MTP stay "
                         "WHT-INT8-g128")
    ap.add_argument("--shards", help="capture_hessians --quantize-inline shard dir (pre-quantised layers)")
    ap.add_argument("--hessians", help="dir of rotated Hessians (<key>.npy) for on-the-fly LDLQ; omit -> RTN+clip")
    ap.add_argument("--allow-missing-hessians", action="store_true",
                    help="with --hessians: fall back to RTN for trunk tensors without a Hessian instead of failing")
    ap.add_argument("--mtp-sidecar", help="FP8 checkpoint dir whose mtp.* tensors are copied verbatim")
    ap.add_argument("--allow-fp8-source", action="store_true", help="tests only: dequantise an FP8 source")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--routed-bits", type=int, default=4, choices=(2, 4, 8))
    ap.add_argument("--ple-format", default="row_int4", choices=("row_int4", "row_int8"))
    ap.add_argument("--base-seed", type=lambda s: int(s, 0), default=DEFAULT_BASE_SEED)
    ap.add_argument("--backend", choices=("torch", "numpy"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--calib-sha256")
    ap.add_argument("--revision")
    ap.add_argument("--formats-json", help="JSON {tensor name: 'WHT-INT8-g128' | ...} allocator output")
    args = ap.parse_args(argv)
    for what, pos, opt, flag in (("source", args.source_pos, args.source_opt, "--source-dir"),
                                 ("output", args.output_pos, args.output_opt, "--output")):
        if pos is not None and opt is not None:
            ap.error(f"{what} given twice (positional and {flag})")
        if pos is None and opt is None:
            ap.error(f"missing {what} (positional or {flag})")
    source, output = args.source_pos or args.source_opt, args.output_pos or args.output_opt
    try:
        al.check_profile(args.profile, args.lm_head_bits, args.routed_bits, args.q3_int2_range, args.down_i4_range)
    except ValueError as e:
        ap.error(str(e))
    formats = None
    if args.formats_json:
        formats = {k: al.FORMATS[v] for k, v in json.loads(Path(args.formats_json).read_text()).items()}
    hessians = NpyHessianDir(args.hessians) if args.hessians else None
    if hessians is not None:
        try:
            missing = check_hessian_coverage(
                source, hessians, base_seed=args.base_seed, formats=formats, shards_dir=args.shards,
                routed_bits=args.routed_bits, profile=args.profile, lm_head_bits=args.lm_head_bits,
                int2_layers=args.q3_int2_range, down_i4_layers=args.down_i4_range)
        except ValueError as e:
            ap.error(str(e))
        if missing and not args.allow_missing_hessians:
            ap.error(f"--hessians {args.hessians}: {len(missing)} trunk Hessians missing (e.g. {', '.join(missing[:4])}); "
                     "point at <capture OUT>/hessians of a complete capture, or pass --allow-missing-hessians")
    header, rep = pack_dynamoq(
        source, output, calib_sha256=args.calib_sha256, revision=args.revision, formats=formats,
        shards_dir=args.shards, hessians=hessians,
        allow_fp8_source=args.allow_fp8_source, include_mtp=not args.no_mtp, mtp_sidecar_dir=args.mtp_sidecar,
        routed_bits=args.routed_bits, ple_format=args.ple_format, base_seed=args.base_seed, backend=args.backend,
        device=args.device, progress=True, profile=args.profile, lm_head_bits=args.lm_head_bits,
        int2_layers=args.q3_int2_range, down_i4_layers=args.down_i4_range)
    print(f"wrote {output}: {header.total_file_bytes:,} B  wired {header.data_bytes:,}  "
          f"unwired {header.unwired_data_bytes:,}  tensors {header.num_tensors}")
    print(f"  WHT solver: {rep.ldlq} LDLQ, {rep.rtn} RTN")
    for k in sorted(rep.counts):
        print(f"  {k:24s} n={rep.counts[k]:6d}  {rep.bytes[k]:>18,d} B")
    if args.profile == "v2":
        dims = (df.read_json_meta(output) or {}).get("dims")
        for line in v2_byte_lines(dims, rep, lm_head_bits=args.lm_head_bits, down_i4_layers=args.down_i4_range):
            print(line)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Offline `.dynamo` v1 binary mmap bundle packer & validator (matches `include/dynamo/format.hpp`).

Emits 16 KiB-aligned Apple M5 Max zero-copy `.dynamo` bundles directly from
`thinkingmachines/Inkling-2-Mini` (streaming safetensors one tensor at a time, CPU-only).

Binary layout (`format.hpp` v1, all little-endian):
  - `[0 .. 4096)`              DynamoHeader (4096 B, magic="DYNAMO01")
  - `[4096 .. 4096 + N*256)`   DynamoTensorDesc[N] (256 B each)
  - `[json_off .. +json_len)`  Optional UTF-8 JSON metadata
  - `[data_offset .. total)`   16 KiB-aligned payload; every tensor & aux slice 128 B-aligned
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
import json
import math
from pathlib import Path
import gc
import os
import shutil
import struct
from typing import Any

import mmap
import numpy as np

from .dspark_pack import fold_markov_head
from tools.common.dtypes import (
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    fp8_e4m3_to_f32,
    quantize_fp8_per_row,
    quantize_nvfp4,
    quantize_nvfp4_bf16_u16,
)
from .head_screen import build_head_screen
from .nvfp4_repack import (
    deinterleave_w13,
    dequant_mxfp8_expert,
    effective_nvfp4_global_scale,
    pack_sconv_lag_major,
    repack_relproj,
)
from .p12_codec import pack_p12
from .quant_attn import (
    _prepare_block16_hessians,
    awq_search_and_fold_norm,
    compute_awq_channel_scales,
    fold_awq_into_rmsnorm,
    quantize_nvfp4_gptq,
)

DYNAMO_MAGIC = b"DYNAMO01"
DYNAMO_FORMAT_VERSION: int = 1
DYNAMO_HEADER_BYTES: int = 4096
DYNAMO_TENSOR_DESC_BYTES: int = 256
DYNAMO_MODEL_DIMS_BYTES: int = 192
DYNAMO_PAGE_ALIGN: int = 16384
DYNAMO_TENSOR_ALIGN: int = 128
DYNAMO_NAME_MAX: int = 128
REAL_VOCAB: int = 200058


class DTypeId(IntEnum):
    F32 = 0
    BF16 = 1
    F16 = 2
    U8 = 3
    I8 = 4
    I32 = 5
    U32 = 6
    U64 = 7
    FP8_E4M3 = 8
    FP8_E5M2 = 9
    UE8M0 = 10
    FP4_E2M1_PACKED = 11
    P12_CODES = 12
    P12_AUX = 13


class WeightTier(IntEnum):
    NATIVE = 0
    P12 = 1
    FP8_ATTN = 2
    TURBO = 3
    EXL3 = 4


class DraftWeightTier(IntEnum):
    BF16 = 0
    FP8 = 1
    NVFP4_SIDECAR = 2


class QuantKind(IntEnum):
    NONE = 0
    NVFP4_G16 = 1
    MXFP8_G32 = 2
    P12_LOSSLESS = 3
    FP8_PER_ROW = 4
    FP8_HEAD_SCREEN = 5
    NVFP4_AWQ_GPTQ = 6
    AFFINE4_G64 = 7
    AFFINE8_G64 = 8
    EXL3_MCG_K2 = 9
    EXL3_MCG_K3 = 10


class BundleFlags:
    NONE = 0
    DEINTERLEAVED_W13 = 1 << 0
    TRANSPOSED_REL_PROJ = 1 << 1
    HAS_HEAD_SCREEN = 1 << 2
    HAS_DSPARK = 1 << 3
    HAS_FOLDED_MARKOV = 1 << 4
    HOT_EXPERT_SORTED = 1 << 5
    AWQ_FOLDED_INTO_NORM = 1 << 6
    NAX_HALF_READY = 1 << 7
    PRE_SCALED_QUERIES = 1 << 8
    SPLIT_SENSITIVE_ATTN = 1 << 9
    CODA_NVFP4 = 1 << 10
    LAG_MAJOR_SCONV = 1 << 11


class LayoutFlags:
    ROW_MAJOR = 0
    TRANSPOSED = 1 << 0
    DEINTERLEAVED_GU = 1 << 1
    P12_PLANE_AB = 1 << 2
    NAX_TILE_SWIZZLED = 1 << 3


TIER_MAP = {
    "native": WeightTier.NATIVE,
    "p12": WeightTier.P12,
    "fp8_attn": WeightTier.FP8_ATTN,
    "turbo": WeightTier.TURBO,
    "exl3": WeightTier.EXL3,
}

DRAFT_TIER_MAP = {
    "bf16": DraftWeightTier.BF16,
    "fp8": DraftWeightTier.FP8,
    "nvfp4_sidecar": DraftWeightTier.NVFP4_SIDECAR,
}

_MODEL_DIMS_FMT = "<" + ("I" * 30) + ("f" * 10) + ("I" * 8)
assert struct.calcsize(_MODEL_DIMS_FMT) == DYNAMO_MODEL_DIMS_BYTES

_HEADER_PREFIX_FMT = "<8sIIBBHIIIQQQQQQQ32s32s"
_HEADER_PREFIX_BYTES = struct.calcsize(_HEADER_PREFIX_FMT)
_HEADER_PAD_BYTES = DYNAMO_HEADER_BYTES - _HEADER_PREFIX_BYTES - DYNAMO_MODEL_DIMS_BYTES
assert _HEADER_PAD_BYTES > 0

_TENSOR_DESC_FMT = f"<{DYNAMO_NAME_MAX}sHHBBH4Q4QfIQ40s"
assert struct.calcsize(_TENSOR_DESC_FMT) == DYNAMO_TENSOR_DESC_BYTES


@dataclass(frozen=True)
class BinaryTensorEntry:
    """One tensor + optional auxiliary companion slice inside `.dynamo` payload."""

    name: str
    dtype: DTypeId
    quant_kind: QuantKind
    shape: tuple[int, ...]
    data_offset: int
    byte_length: int
    layout_flags: int = LayoutFlags.ROW_MAJOR
    group_size: int = 0
    aux_offset: int = 0
    aux_bytes: int = 0
    scalar_scale: float = 1.0

    def pack_desc(self) -> bytes:
        name_b = self.name.encode("utf-8")
        if len(name_b) >= DYNAMO_NAME_MAX:
            raise ValueError(f"Tensor name exceeds {DYNAMO_NAME_MAX - 1} bytes: {self.name}")
        padded_shape = list(self.shape) + [0] * (4 - len(self.shape))
        if len(padded_shape) != 4:
            raise ValueError(f"ndim {len(self.shape)} > 4 for {self.name}")
        return struct.pack(
            _TENSOR_DESC_FMT,
            name_b.ljust(DYNAMO_NAME_MAX, b"\x00"),
            int(self.dtype),
            int(self.quant_kind),
            len(self.shape),
            int(self.layout_flags),
            int(self.group_size),
            *padded_shape,
            self.data_offset,
            self.byte_length,
            self.aux_offset,
            self.aux_bytes,
            float(self.scalar_scale),
            0,
            0,
            b"\x00" * 40,
        )


def _align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


@dataclass
class DynamoWriterPlan:
    """Tracks 128 B-aligned tensor & aux offsets prior to emission (supports low-RAM disk spooling)."""

    spool_path: Path | None = None
    entries: list[BinaryTensorEntry] = field(default_factory=list)
    payloads: list[tuple[int, bytes]] = field(default_factory=list)
    cursor: int = 0
    _spool_fh: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.spool_path is not None:
            self.spool_path.parent.mkdir(parents=True, exist_ok=True)
            self._spool_fh = self.spool_path.open("w+b")

    def close(self) -> None:
        if self._spool_fh is not None:
            self._spool_fh.close()
            self._spool_fh = None

    def __enter__(self) -> "DynamoWriterPlan":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _emit_blob(self, offset: int, raw: bytes) -> None:
        if self._spool_fh is not None:
            self._spool_fh.seek(offset)
            self._spool_fh.write(raw)
        else:
            self.payloads.append((offset, raw))

    def add(
        self,
        name: str,
        dtype: DTypeId,
        quant_kind: QuantKind,
        shape: tuple[int, ...],
        data: bytes | np.ndarray,
        layout_flags: int = LayoutFlags.ROW_MAJOR,
        group_size: int = 0,
        aux: bytes | np.ndarray | None = None,
        scalar_scale: float = 1.0,
    ) -> BinaryTensorEntry:
        raw = bytes(data) if isinstance(data, (bytes, bytearray, memoryview)) else np.ascontiguousarray(data).tobytes()
        off = _align_up(self.cursor, DYNAMO_TENSOR_ALIGN)
        self._emit_blob(off, raw)
        self.cursor = off + len(raw)

        aux_off = 0
        aux_len = 0
        if aux is not None:
            aux_raw = bytes(aux) if isinstance(aux, (bytes, bytearray, memoryview)) else np.ascontiguousarray(aux).tobytes()
            if aux_raw:
                aux_off = _align_up(self.cursor, DYNAMO_TENSOR_ALIGN)
                self._emit_blob(aux_off, aux_raw)
                self.cursor = aux_off + len(aux_raw)
                aux_len = len(aux_raw)

        entry = BinaryTensorEntry(
            name=name,
            dtype=dtype,
            quant_kind=quant_kind,
            shape=tuple(shape),
            data_offset=off,
            byte_length=len(raw),
            layout_flags=layout_flags,
            group_size=group_size,
            aux_offset=aux_off,
            aux_bytes=aux_len,
            scalar_scale=scalar_scale,
        )
        self.entries.append(entry)
        return entry

    def data_bytes(self) -> int:
        return _align_up(self.cursor, DYNAMO_PAGE_ALIGN)


def build_model_dims_bytes(
    cfg: dict[str, Any],
    coda_nvfp4: bool = False,
    coda_nvfp4_layers: set[int] | None = None,
) -> bytes:
    """Pack exact 192-byte `DynamoModelDims` matching `include/dynamo/format.hpp:71-111`."""
    tc = cfg["text_config"]
    mtp = cfg.get("mtp_config", {})
    lc = tc["loop_config"]
    local_mask = 0
    for lid in tc["local_layer_ids"]:
        local_mask |= 1 << int(lid)
    n_layers = int(tc["num_hidden_layers"])
    all_layers_mask = (1 << n_layers) - 1
    if coda_nvfp4:
        nvfp4_mask = all_layers_mask
    else:
        nvfp4_mask = ((1 << min(n_layers, 20)) - 1)
        if coda_nvfp4_layers:
            for cl in coda_nvfp4_layers:
                if 0 <= int(cl) < n_layers:
                    nvfp4_mask |= 1 << int(cl)
    mxfp8_mask = all_layers_mask ^ nvfp4_mask
    dspark_local = 0
    for lid in mtp.get("local_layer_ids", [0, 2]):
        dspark_local |= 1 << int(lid)
    taps = list(mtp.get("target_layer_ids", [5, 23, 41, 48]))
    while len(taps) < 4:
        taps.append(0)

    return struct.pack(
        _MODEL_DIMS_FMT,
        int(tc["vocab_size"]),
        int(tc.get("unpadded_vocab_size", REAL_VOCAB)),
        int(tc["hidden_size"]),
        n_layers,
        int(lc["core_start"]),
        int(lc["core_end"]),
        int(lc["num_passes"]),
        int(tc["num_attention_heads"]),
        int(tc["num_key_value_heads"]),
        int(tc["head_dim"]),
        int(tc["d_rel"]),
        int(tc["rel_extent"]),
        int(tc.get("sliding_window_size", tc.get("sliding_window", 1024))),
        int(tc["sconv_kernel_size"]),
        int(tc.get("n_layers_per_attn_res_block", 6)),
        int(tc["n_routed_experts"]),
        int(tc["num_experts_per_tok"]),
        int(tc["intermediate_size"]),
        int(lc["gate_rank"]),
        local_mask,
        nvfp4_mask,
        mxfp8_mask,
        int(mtp.get("num_hidden_layers", 3)),
        int(mtp.get("intermediate_size", 9216)),
        int(mtp.get("markov_rank", 256)),
        dspark_local,
        *taps[:4],
        float(tc.get("rms_norm_eps", 1e-6)),
        float(tc.get("qk_l2_clip_threshold", tc.get("qk_clip", 22.627416997969522))),
        float(tc.get("rel_l2_clip_threshold", tc.get("rel_clip", 8.0))),
        float(tc.get("log_scaling_n_floor", 8192.0)),
        float(tc.get("log_scaling_alpha", 0.1)),
        float(tc.get("mlp_gate_softcap", 4.0)),
        float(tc.get("mlp_up_softcap", 25.0)),
        float(tc.get("route_scale", 8.0)),
        float(tc.get("final_logit_softcapping", 30.0)),
        float(mtp.get("rope_theta", 1e6)),
        *([0] * 8),
    )


def write_dynamo_bundle(
    output_path: Path,
    cfg: dict[str, Any],
    weight_tier: WeightTier,
    draft_tier: DraftWeightTier,
    flags: int,
    plan: DynamoWriterPlan,
    metadata_json: dict[str, Any] | None = None,
    coda_nvfp4: bool = False,
    coda_nvfp4_layers: set[int] | None = None,
) -> None:
    """Serialize a `.dynamo` v1 file matching `DynamoHeader` / `DynamoTensorDesc`."""
    num_tensors = len(plan.entries)
    table_offset = DYNAMO_HEADER_BYTES
    table_bytes = num_tensors * DYNAMO_TENSOR_DESC_BYTES

    json_bytes_raw = (
        json.dumps(metadata_json, separators=(",", ":")).encode("utf-8") if metadata_json else b""
    )
    json_meta_offset = table_offset + table_bytes if json_bytes_raw else 0
    json_meta_bytes = len(json_bytes_raw)

    data_offset = _align_up(table_offset + table_bytes + json_meta_bytes, DYNAMO_PAGE_ALIGN)
    data_bytes = plan.data_bytes()
    total_file_bytes = data_offset + data_bytes

    fp_hash = hashlib.sha256(
        f"{cfg.get('model_type','inkling2_loop')}:{int(weight_tier)}:{int(draft_tier)}:{flags}".encode("utf-8")
    ).digest()
    src_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).digest()

    header_prefix = struct.pack(
        _HEADER_PREFIX_FMT,
        DYNAMO_MAGIC,
        DYNAMO_FORMAT_VERSION,
        DYNAMO_HEADER_BYTES,
        int(weight_tier),
        int(draft_tier),
        0,
        int(flags),
        num_tensors,
        DYNAMO_TENSOR_DESC_BYTES,
        table_offset,
        table_bytes,
        json_meta_offset,
        json_meta_bytes,
        data_offset,
        data_bytes,
        total_file_bytes,
        fp_hash,
        src_hash,
    )
    dims_bytes = build_model_dims_bytes(cfg, coda_nvfp4=coda_nvfp4, coda_nvfp4_layers=coda_nvfp4_layers)
    header = header_prefix + dims_bytes + (b"\x00" * _HEADER_PAD_BYTES)
    assert len(header) == DYNAMO_HEADER_BYTES

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(output_path.name + ".part")
    try:
        with tmp_out.open("wb") as f:
            f.write(header)
            for entry in plan.entries:
                f.write(entry.pack_desc())
            if json_bytes_raw:
                f.write(json_bytes_raw)
            if f.tell() < data_offset:
                f.write(b"\x00" * (data_offset - f.tell()))
            if plan._spool_fh is not None:
                plan._spool_fh.seek(0, os.SEEK_END)
                cur = plan._spool_fh.tell()
                if data_bytes > cur:
                    plan._spool_fh.seek(data_bytes - 1)
                    plan._spool_fh.write(b"\x00")
                plan._spool_fh.flush()
                plan._spool_fh.seek(0)
                f.seek(data_offset)
                shutil.copyfileobj(plan._spool_fh, f, length=16 * 1024 * 1024)
            else:
                for off, blob in plan.payloads:
                    f.seek(data_offset + off)
                    f.write(blob)
                if total_file_bytes > data_offset:
                    f.seek(total_file_bytes - 1)
                    f.write(b"\x00")
        os.replace(tmp_out, output_path)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)


_SAFETENSORS_RAW_DTYPE = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),      # raw uint16 bits -> interpreted via dtypes.bf16_u16_to_f32
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "F8_E4M3": np.dtype("u1"),    # raw E4M3fn byte -> interpreted via dtypes.fp8_e4m3_to_f32
    "F8_E5M2": np.dtype("u1"),
    "U8": np.dtype("u1"),
    "I8": np.dtype("i1"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
}


class SafeTensorReader:
    """Zero-copy mmap safetensors reader supporting `BF16` and `F8_E4M3` without torch/ml_dtypes."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._file = self._path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        hlen = struct.unpack_from("<Q", self._mm, 0)[0]
        raw_hdr = json.loads(bytes(self._mm[8 : 8 + hlen]))
        self._base = 8 + hlen
        self._meta = {k: v for k, v in raw_hdr.items() if k != "__metadata__"}

    def __enter__(self) -> "SafeTensorReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def keys(self) -> set[str]:
        return set(self._meta.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        info = self._meta[name]
        st_dtype = info["dtype"]
        shape = tuple(info["shape"])
        a, b = info["data_offsets"]
        np_dt = _SAFETENSORS_RAW_DTYPE[st_dtype]
        arr = np.frombuffer(self._mm, dtype=np_dt, count=(b - a) // np_dt.itemsize, offset=self._base + a)
        return np.array(arr.reshape(shape), copy=True)

    def get_bf16_u16(self, name: str) -> np.ndarray:
        info = self._meta[name]
        if info["dtype"] not in ("BF16", "U16"):
            raise TypeError(f"{name}: expected BF16/U16, got {info['dtype']}")
        shape = tuple(info["shape"])
        a, b = info["data_offsets"]
        arr = np.frombuffer(self._mm, dtype="<u2", count=(b - a) // 2, offset=self._base + a)
        return np.array(arr.reshape(shape), copy=True)

    def get_f32(self, name: str) -> np.ndarray:
        info = self._meta[name]
        if info["dtype"] == "F32":
            return self.get_tensor(name)
        if info["dtype"] == "BF16":
            return bf16_u16_to_f32(self.get_bf16_u16(name))
        return self.get_tensor(name).astype(np.float32)


def _load_u16_view(f_handle: SafeTensorReader, name: str) -> np.ndarray:
    """Load a BF16 tensor as exact uint16 bit patterns (CPU-only)."""
    return f_handle.get_bf16_u16(name)


def pack_checkpoint_to_dynamo(
    model_dir: Path,
    output_path: Path,
    tier: str = "p12",
    draft_tier: str = "bf16",
    coda_nvfp4: bool = False,
    unpadded_vocab: int | None = None,
    head_screen: bool | None = None,
    calib_path: Path | None = None,
    turbo_fp8_inproj_layers: set[int] | None = None,
    turbo_fp8_wo_layers: set[int] | None = None,
    coda_nvfp4_layers: set[int] | None = None,
    gptq_compensate: bool | None = None,
) -> Path:
    """Stream Inkling-2-Mini checkpoint into a valid 16 KiB-aligned `.dynamo` bundle."""
    wt = TIER_MAP[tier]
    dt = DRAFT_TIER_MAP[draft_tier]
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    is_real_24l = int(tc["num_hidden_layers"]) > 2
    use_head_screen = (wt in (WeightTier.P12, WeightTier.FP8_ATTN)) if head_screen is None else bool(head_screen)
    d = int(tc["hidden_size"])
    v_real = min(REAL_VOCAB, int(tc["vocab_size"])) if unpadded_vocab is None else int(unpadded_vocab)
    local_ids = set(tc["local_layer_ids"])
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d)))

    flags = (
        BundleFlags.DEINTERLEAVED_W13
        | BundleFlags.TRANSPOSED_REL_PROJ
        | BundleFlags.PRE_SCALED_QUERIES
        | BundleFlags.LAG_MAJOR_SCONV
    )
    if wt in (WeightTier.FP8_ATTN, WeightTier.TURBO):
        flags |= BundleFlags.SPLIT_SENSITIVE_ATTN
    if wt == WeightTier.TURBO and (coda_nvfp4 or bool(coda_nvfp4_layers)):
        flags |= BundleFlags.CODA_NVFP4

    model_st = model_dir / "model-00001-of-00001.safetensors"
    mtp_st = model_dir / "mtp.safetensors"
    spool_path = output_path.with_name(output_path.name + ".spool.tmp")
    plan = DynamoWriterPlan(spool_path=spool_path)
    try:
        return _pack_checkpoint_with_plan(
            plan=plan,
            model_dir=model_dir,
            output_path=output_path,
            tier=tier,
            draft_tier=draft_tier,
            coda_nvfp4=coda_nvfp4,
            unpadded_vocab=unpadded_vocab,
            head_screen=head_screen,
            calib_path=calib_path,
            turbo_fp8_inproj_layers=turbo_fp8_inproj_layers,
            turbo_fp8_wo_layers=turbo_fp8_wo_layers,
            coda_nvfp4_layers=coda_nvfp4_layers,
            gptq_compensate=gptq_compensate,
        )
    finally:
        plan.close()
        spool_path.unlink(missing_ok=True)


def _load_block_fp8_or_bf16_f32(f: SafeTensorReader, name: str, keys: set[str]) -> np.ndarray:
    """Load a dense matrix as F32 from either Block-FP8 (`weight_scale_inv`) or BF16."""
    sc_name = f"{name}_scale_inv"
    if sc_name in keys:
        w_q = f.get_tensor(name)
        sc = f.get_tensor(sc_name).astype(np.float32)
        rows, cols = w_q.shape
        if sc.shape[0] == rows:
            sc_exp = np.repeat(sc, 128, axis=1)[:, :cols]
        else:
            sc_exp = np.repeat(np.repeat(sc, 128, axis=0), 128, axis=1)[:rows, :cols]
        return fp8_e4m3_to_f32(w_q) * sc_exp
    return bf16_u16_to_f32(_load_u16_view(f, name))


def _pack_exl3_checkpoint_with_plan(
    *,
    plan: DynamoWriterPlan,
    model_dir: Path,
    output_path: Path,
    draft_tier: str,
    unpadded_vocab: int | None,
) -> Path:
    """Pack a `grant-ai/Inkling-2-Mini-EXL3` (2.5 bpw EXL3 + Block-FP8) checkpoint into `.dynamo`."""
    dt = DRAFT_TIER_MAP[draft_tier]
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    d = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])
    n_layers = int(tc["num_hidden_layers"])
    n_exp = int(tc["n_routed_experts"])
    v_real = min(REAL_VOCAB, int(tc["vocab_size"])) if unpadded_vocab is None else int(unpadded_vocab)
    local_ids = set(tc["local_layer_ids"])
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d)))

    flags = (
        BundleFlags.DEINTERLEAVED_W13
        | BundleFlags.TRANSPOSED_REL_PROJ
        | BundleFlags.PRE_SCALED_QUERIES
        | BundleFlags.LAG_MAJOR_SCONV
        | BundleFlags.SPLIT_SENSITIVE_ATTN
    )

    dense_st = model_dir / "dense-00001.safetensors"
    if not dense_st.exists():
        raise FileNotFoundError(f"Missing EXL3 dense shard: {dense_st}")

    with SafeTensorReader(dense_st) as f:
        keys = set(f.keys())

        # 1. Embed (`1x128` Block-FP8 -> BF16 `[v_real, d]`, chunked for low peak RAM)
        if "model.llm.embed.weight_scale_inv" in keys:
            emb_q = f.get_tensor("model.llm.embed.weight")[:v_real]
            emb_sc = f.get_tensor("model.llm.embed.weight_scale_inv")[:v_real].astype(np.float32)
            emb_u16 = np.empty((v_real, d), dtype="<u2")
            chunk = 32768
            for r0 in range(0, v_real, chunk):
                r1 = min(v_real, r0 + chunk)
                w_f = fp8_e4m3_to_f32(emb_q[r0:r1]) * np.repeat(emb_sc[r0:r1], 128, axis=1)[:, :d]
                emb_u16[r0:r1] = f32_to_bf16_u16(w_f)
            del emb_q, emb_sc
        else:
            emb_u16 = _load_u16_view(f, "model.llm.embed.weight")[:v_real]
        plan.add("embed.weight", DTypeId.BF16, QuantKind.NONE, emb_u16.shape, emb_u16)
        del emb_u16

        for src_k, dst_k in [
            ("model.llm.embed_norm.weight", "embed_norm.weight"),
            ("model.llm.norm.weight", "norm.weight"),
        ]:
            arr = _load_u16_view(f, src_k)
            plan.add(dst_k, DTypeId.BF16, QuantKind.NONE, arr.shape, arr)

        # 2. Unembed (`128x128` Block-FP8 -> FP8_PerRow `[v_real, d]`, 461 MB)
        if "model.llm.unembed.weight_scale_inv" in keys:
            u_q_in = f.get_tensor("model.llm.unembed.weight")[:v_real]
            u_sc_in = f.get_tensor("model.llm.unembed.weight_scale_inv").astype(np.float32)
            q_u = np.empty((v_real, d), dtype=np.uint8)
            sc_u = np.empty((v_real,), dtype=np.float32)
            chunk = 16384  # Exact multiple of 128!
            for r0 in range(0, v_real, chunk):
                r1 = min(v_real, r0 + chunk)
                b0, b1 = r0 // 128, (r1 + 127) // 128
                sc_blk = np.repeat(np.repeat(u_sc_in[b0:b1], 128, axis=0), 128, axis=1)[: (r1 - r0), :d]
                w_f = fp8_e4m3_to_f32(u_q_in[r0:r1]) * sc_blk
                qc, scc = quantize_fp8_per_row(w_f)
                q_u[r0:r1] = qc
                sc_u[r0:r1] = scc
            del u_q_in, u_sc_in
        else:
            q_u, sc_u = quantize_fp8_per_row(bf16_u16_to_f32(_load_u16_view(f, "model.llm.unembed.weight")[:v_real]))
        plan.add("unembed.weight", DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, q_u.shape, q_u, aux=sc_u)
        del q_u, sc_u
        gc.collect()

        # 3. AttnRes & cross-pass queries (pre-scaled by D^-0.5)
        for idx in range(n_layers - 1):
            arr = f.get_tensor(f"model.llm.attn_res.attn_queries.{idx}").astype(np.float32) * inv_sqrt_d
            plan.add(f"attn_res.attn_queries.{idx}", DTypeId.F32, QuantKind.NONE, arr.shape, arr)
        for idx in range(n_layers):
            arr = f.get_tensor(f"model.llm.attn_res.mlp_queries.{idx}").astype(np.float32) * inv_sqrt_d
            plan.add(f"attn_res.mlp_queries.{idx}", DTypeId.F32, QuantKind.NONE, arr.shape, arr)
        out_q = f.get_tensor("model.llm.attn_res.output_query").astype(np.float32) * inv_sqrt_d
        plan.add("attn_res.output_query", DTypeId.F32, QuantKind.NONE, out_q.shape, out_q)

        mcq = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").astype(np.float32) * inv_sqrt_d
        mckv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").astype(np.float32) * inv_sqrt_d

        # 4. Per-layer dense projections + EXL3 MoE experts
        exl3_layer_bits: list[dict[str, int]] = []
        for li in range(n_layers):
            lp = f"model.llm.layers.{li}"
            is_local = li in local_ids

            main_parts = [
                _load_block_fp8_or_bf16_f32(f, f"{lp}.attn.wq_du.weight", keys),
                _load_block_fp8_or_bf16_f32(f, f"{lp}.attn.gate_attn.weight", keys),
                _load_block_fp8_or_bf16_f32(f, f"{lp}.attn.wk_dv.weight", keys),
                _load_block_fp8_or_bf16_f32(f, f"{lp}.attn.wv_dv.weight", keys),
            ]
            qm, scm = quantize_fp8_per_row(np.concatenate(main_parts, axis=0))
            plan.add(f"layers.{li}.attn.in_proj_main.weight", DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qm.shape, qm)
            plan.add(f"layers.{li}.attn.in_proj_main.scale", DTypeId.F32, QuantKind.NONE, scm.shape, scm)

            for dst_k, src_k in [
                (f"layers.{li}.attn.wr_du.weight", f"{lp}.attn.wr_du.weight"),
                (f"layers.{li}.attn.sink_proj.weight", f"{lp}.attn.attn_sink_proj.weight"),
            ]:
                qs, ss = quantize_fp8_per_row(_load_block_fp8_or_bf16_f32(f, src_k, keys))
                plan.add(dst_k, DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qs.shape, qs, aux=ss)

            if not is_local:
                taps_f = np.concatenate(
                    [
                        _load_block_fp8_or_bf16_f32(f, f"{lp}.attn.k_sconv.weight_proj", keys),
                        _load_block_fp8_or_bf16_f32(f, f"{lp}.attn.v_sconv.weight_proj", keys),
                    ],
                    axis=0,
                )
                qt, st = quantize_fp8_per_row(taps_f)
                plan.add(f"layers.{li}.attn.kv_taps.weight", DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qt.shape, qt, aux=st)

            qw, scw = quantize_fp8_per_row(_load_block_fp8_or_bf16_f32(f, f"{lp}.attn.wo_ud.weight", keys))
            plan.add(f"layers.{li}.attn.wo_ud.weight", DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qw.shape, qw)
            plan.add(f"layers.{li}.attn.wo_ud.scale", DTypeId.F32, QuantKind.NONE, scw.shape, scw)

            for src_s, dst_s in [("attn.q_l2_clip.scale", "attn.q_l2_clip"), ("attn.rel_l2_clip.scale", "attn.rel_l2_clip")]:
                arr = _load_u16_view(f, f"{lp}.{src_s}")
                plan.add(f"layers.{li}.{dst_s}", DTypeId.BF16, QuantKind.NONE, arr.shape, arr)

            rel_t = repack_relproj(_load_u16_view(f, f"{lp}.attn.rel_logits_proj.proj"), align_d_rel=16)
            plan.add(f"layers.{li}.attn.rel_proj_t", DTypeId.BF16, QuantKind.NONE, rel_t.shape, rel_t, layout_flags=LayoutFlags.TRANSPOSED)

            if is_local:
                plan.add(f"layers.{li}.attn.norm", DTypeId.BF16, QuantKind.NONE, (d,), _load_u16_view(f, f"{lp}.attn_norm.weight"))
                for kv_s in ("k_sconv", "v_sconv"):
                    sc_arr = pack_sconv_lag_major(_load_u16_view(f, f"{lp}.attn.{kv_s}.weight"))
                    plan.add(f"layers.{li}.attn.{kv_s}", DTypeId.BF16, QuantKind.NONE, sc_arr.shape, sc_arr)
            else:
                for qkv in ("q", "k", "v"):
                    plan.add(f"layers.{li}.attn.{qkv}_norm", DTypeId.BF16, QuantKind.NONE, (d,), _load_u16_view(f, f"{lp}.{qkv}_input_norm.weight"))
                for kv_s in ("k_sconv", "v_sconv"):
                    sc_arr = _load_u16_view(f, f"{lp}.attn.{kv_s}.static_w")
                    plan.add(f"layers.{li}.attn.{kv_s}_static", DTypeId.BF16, QuantKind.NONE, sc_arr.shape, sc_arr)

            for conv_name in ("attn_sconv", "mlp_sconv"):
                arr = pack_sconv_lag_major(_load_u16_view(f, f"{lp}.{conv_name}.weight"))
                plan.add(f"layers.{li}.{conv_name}", DTypeId.BF16, QuantKind.NONE, arr.shape, arr)
            plan.add(f"layers.{li}.mlp_norm", DTypeId.BF16, QuantKind.NONE, (d,), _load_u16_view(f, f"{lp}.mlp_norm.weight"))

            if int(tc["loop_config"]["core_start"]) <= li < int(tc["loop_config"]["core_end"]):
                j = li - int(tc["loop_config"]["core_start"])
                q4 = np.ascontiguousarray(np.stack([mcq[2 * j], mckv[2 * j], mckv[2 * j + 1], mcq[2 * j + 1]], axis=0))
                plan.add(f"layers.{li}.loop_msg_queries", DTypeId.F32, QuantKind.NONE, q4.shape, q4)
                for sname in ("attn", "k", "v", "mlp"):
                    for leaf, cname in (("down_weight", "down"), ("gain_weight", "gain"), ("forget_weight", "forget")):
                        pc = pack_p12(_load_u16_view(f, f"{lp}.controllers.{sname}.{leaf}"))
                        plan.add(
                            f"layers.{li}.ctrl.{sname}.{cname}",
                            DTypeId.P12_CODES,
                            QuantKind.P12_LOSSLESS,
                            pc.codes.shape,
                            pc.codes,
                            layout_flags=LayoutFlags.P12_PLANE_AB,
                            aux=pc.aux,
                        )

            rw = _load_u16_view(f, f"{lp}.mlp.gate.weight")
            rb = f.get_tensor(f"{lp}.mlp.gate.bias").astype(np.float32)
            plan.add(f"layers.{li}.mlp.router.weight", DTypeId.BF16, QuantKind.NONE, rw.shape, rw)
            plan.add(f"layers.{li}.mlp.router.bias", DTypeId.F32, QuantKind.NONE, rb.shape, rb)

            # Stream EXL3 MoE shard for layer `li`:
            exl3_st = model_dir / f"exl3-layer-{li:02d}.safetensors"
            if not exl3_st.exists():
                raise FileNotFoundError(f"Missing EXL3 expert shard: {exl3_st}")
            kt_gu, nt_gu = d // 16, inter // 16       # 144, 72
            nb_gu = inter // 128                       # 9
            kt_dn, nt_dn = inter // 16, d // 16       # 72, 144
            nb_dn = d // 128                           # 18
            with SafeTensorReader(exl3_st) as ef:
                t_g0 = ef.get_tensor(f"{lp}.mlp.experts.0.gate_proj.trellis")
                t_u0 = ef.get_tensor(f"{lp}.mlp.experts.0.up_proj.trellis")
                t_d0 = ef.get_tensor(f"{lp}.mlp.experts.0.down_proj.trellis")
                k_gu = t_g0.shape[2] // 16
                k_dn = t_d0.shape[2] // 16
                assert t_u0.shape[2] // 16 == k_gu and k_gu in (2, 3), f"L{li}: unsupported gate/up bits"
                assert k_dn in (2, 3), f"L{li}: unsupported down bits {k_dn}"
                exl3_layer_bits.append({"layer": li, "k_gu": k_gu, "k_dn": k_dn})

                # Sequential TG-streaming layout:
                #   w13: [E, nb_gu(9), 2(gate/up), kt_gu(144), 8, 16*k_gu] int16
                #   w2:  [E, nb_dn(18), kt_dn(72), 8, 16*k_dn] int16
                w13_packed = np.empty((n_exp, nb_gu, 2, kt_gu, 8, 16 * k_gu), dtype="<i2")
                svh_13 = np.empty((n_exp, 2, inter), dtype="<f2")
                w2_packed = np.empty((n_exp, nb_dn, kt_dn, 8, 16 * k_dn), dtype="<i2")
                svh_2 = np.empty((n_exp, d), dtype="<f2")
                suh_2 = np.empty((n_exp, inter), dtype="<f2")

                suh_g0 = ef.get_tensor(f"{lp}.mlp.experts.0.gate_proj.suh").astype("<f2")
                suh_u0 = ef.get_tensor(f"{lp}.mlp.experts.0.up_proj.suh").astype("<f2")
                suh_13 = np.ascontiguousarray(np.stack([suh_g0, suh_u0], axis=0))

                for e in range(n_exp):
                    ep = f"{lp}.mlp.experts.{e}"
                    tg = ef.get_tensor(f"{ep}.gate_proj.trellis")
                    tu = ef.get_tensor(f"{ep}.up_proj.trellis")
                    td = ef.get_tensor(f"{ep}.down_proj.trellis")
                    if e > 0:
                        assert np.array_equal(ef.get_tensor(f"{ep}.gate_proj.suh"), suh_g0), f"L{li} E{e} gate suh mismatch"
                        assert np.array_equal(ef.get_tensor(f"{ep}.up_proj.suh"), suh_u0), f"L{li} E{e} up suh mismatch"
                    w13_packed[e, :, 0] = tg.reshape(kt_gu, nb_gu, 8, 16 * k_gu).transpose(1, 0, 2, 3)
                    w13_packed[e, :, 1] = tu.reshape(kt_gu, nb_gu, 8, 16 * k_gu).transpose(1, 0, 2, 3)
                    svh_13[e, 0] = ef.get_tensor(f"{ep}.gate_proj.svh").astype("<f2")
                    svh_13[e, 1] = ef.get_tensor(f"{ep}.up_proj.svh").astype("<f2")

                    w2_packed[e] = td.reshape(kt_dn, nb_dn, 8, 16 * k_dn).transpose(1, 0, 2, 3)
                    svh_2[e] = ef.get_tensor(f"{ep}.down_proj.svh").astype("<f2")
                    suh_2[e] = ef.get_tensor(f"{ep}.down_proj.suh").astype("<f2")

                qk_gu = QuantKind.EXL3_MCG_K2 if k_gu == 2 else QuantKind.EXL3_MCG_K3
                qk_dn = QuantKind.EXL3_MCG_K2 if k_dn == 2 else QuantKind.EXL3_MCG_K3
                plan.add(
                    f"layers.{li}.mlp.w13.weight",
                    DTypeId.U8,
                    qk_gu,
                    (n_exp, 2 * inter, d),
                    w13_packed,
                    layout_flags=LayoutFlags.DEINTERLEAVED_GU,
                    group_size=k_gu,
                )
                plan.add(f"layers.{li}.mlp.w13.scale", DTypeId.F16, QuantKind.NONE, svh_13.shape, svh_13)
                plan.add(f"layers.{li}.mlp.w13.amax", DTypeId.F16, QuantKind.NONE, suh_13.shape, suh_13)

                plan.add(
                    f"layers.{li}.mlp.w2.weight",
                    DTypeId.U8,
                    qk_dn,
                    (n_exp, d, inter),
                    w2_packed,
                    group_size=k_dn,
                )
                plan.add(f"layers.{li}.mlp.w2.scale", DTypeId.F16, QuantKind.NONE, svh_2.shape, svh_2)
                plan.add(f"layers.{li}.mlp.w2.amax", DTypeId.F16, QuantKind.NONE, suh_2.shape, suh_2)
                del w13_packed, svh_13, suh_13, w2_packed, svh_2, suh_2

    write_dynamo_bundle(
        output_path,
        cfg=cfg,
        weight_tier=WeightTier.EXL3,
        draft_tier=dt,
        flags=flags,
        plan=plan,
        metadata_json={"source": str(model_dir), "tier": "exl3", "exl3_layers": exl3_layer_bits},
    )
    return output_path


def _pack_checkpoint_with_plan(
    *,
    plan: DynamoWriterPlan,
    model_dir: Path,
    output_path: Path,
    tier: str,
    draft_tier: str,
    coda_nvfp4: bool,
    unpadded_vocab: int | None,
    head_screen: bool | None,
    calib_path: Path | None = None,
    turbo_fp8_inproj_layers: set[int] | None = None,
    turbo_fp8_wo_layers: set[int] | None = None,
    coda_nvfp4_layers: set[int] | None = None,
    gptq_compensate: bool | None = None,
) -> Path:
    wt = TIER_MAP[tier]
    if wt == WeightTier.EXL3:
        return _pack_exl3_checkpoint_with_plan(
            plan=plan,
            model_dir=model_dir,
            output_path=output_path,
            draft_tier=draft_tier,
            unpadded_vocab=unpadded_vocab,
        )
    dt = DRAFT_TIER_MAP[draft_tier]
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    is_real_24l = int(tc["num_hidden_layers"]) > 2
    use_head_screen = (wt in (WeightTier.P12, WeightTier.FP8_ATTN)) if head_screen is None else bool(head_screen)
    d = int(tc["hidden_size"])
    v_real = min(REAL_VOCAB, int(tc["vocab_size"])) if unpadded_vocab is None else int(unpadded_vocab)
    local_ids = set(tc["local_layer_ids"])
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d)))

    flags = (
        BundleFlags.DEINTERLEAVED_W13
        | BundleFlags.TRANSPOSED_REL_PROJ
        | BundleFlags.PRE_SCALED_QUERIES
        | BundleFlags.LAG_MAJOR_SCONV
    )
    if wt in (WeightTier.FP8_ATTN, WeightTier.TURBO):
        flags |= BundleFlags.SPLIT_SENSITIVE_ATTN
    if wt == WeightTier.TURBO and (coda_nvfp4 or bool(coda_nvfp4_layers)):
        flags |= BundleFlags.CODA_NVFP4

    model_st = model_dir / "model-00001-of-00001.safetensors"
    mtp_st = model_dir / "mtp.safetensors"
    unembed_u16: np.ndarray | None = None

    with SafeTensorReader(model_st) as f:
        keys = set(f.keys())

        # Global embeddings & norms (vocab trimmed to v_real).
        embed_u16 = _load_u16_view(f, "model.llm.embed.weight")[:v_real]
        plan.add("embed.weight", DTypeId.BF16, QuantKind.NONE, embed_u16.shape, embed_u16)
        del embed_u16
        for src_k, dst_k in [
            ("model.llm.embed_norm.weight", "embed_norm.weight"),
            ("model.llm.norm.weight", "norm.weight"),
        ]:
            arr = _load_u16_view(f, src_k)
            plan.add(dst_k, DTypeId.BF16, QuantKind.NONE, arr.shape, arr)

        unembed_u16 = np.ascontiguousarray(_load_u16_view(f, "model.llm.unembed.weight")[:v_real])
        if wt == WeightTier.NATIVE:
            plan.add("unembed.weight", DTypeId.BF16, QuantKind.NONE, unembed_u16.shape, unembed_u16)
        elif wt == WeightTier.P12 or use_head_screen:
            p12_u = pack_p12(unembed_u16)
            plan.add(
                "unembed.weight",
                DTypeId.P12_CODES,
                QuantKind.P12_LOSSLESS,
                p12_u.codes.shape,
                p12_u.codes,
                layout_flags=LayoutFlags.P12_PLANE_AB,
                aux=p12_u.aux,
            )
            del p12_u
        else:
            q_u, sc_u = quantize_fp8_per_row(bf16_u16_to_f32(unembed_u16))
            plan.add(
                "unembed.weight",
                DTypeId.FP8_E4M3,
                QuantKind.FP8_PER_ROW,
                q_u.shape,
                q_u,
                aux=sc_u,
            )
            del q_u, sc_u

        if use_head_screen:
            scr = build_head_screen(unembed_u16, unpadded_vocab=v_real)
            flags |= BundleFlags.HAS_HEAD_SCREEN
            plan.add("unembed.screen_fp8", DTypeId.FP8_E4M3, QuantKind.FP8_HEAD_SCREEN, scr.q_fp8.shape, scr.q_fp8)
            sc_vec = np.full(v_real, np.float32(scr.weight_scale), dtype=np.float32)
            plan.add("unembed.screen_scale", DTypeId.F32, QuantKind.NONE, sc_vec.shape, sc_vec)
            plan.add("unembed.screen_err_l2", DTypeId.F32, QuantKind.NONE, scr.beta.shape, scr.beta)
            del scr, sc_vec

        if not mtp_st.exists():
            unembed_u16 = None
        gc.collect()

            # AttnRes & cross-pass queries (pre-scaled by D^-0.5).
        for idx in range(int(tc["num_hidden_layers"]) - 1):
            arr = (f.get_tensor(f"model.llm.attn_res.attn_queries.{idx}").astype(np.float32) * inv_sqrt_d)
            plan.add(f"attn_res.attn_queries.{idx}", DTypeId.F32, QuantKind.NONE, arr.shape, arr)
        for idx in range(int(tc["num_hidden_layers"])):
            arr = (f.get_tensor(f"model.llm.attn_res.mlp_queries.{idx}").astype(np.float32) * inv_sqrt_d)
            plan.add(f"attn_res.mlp_queries.{idx}", DTypeId.F32, QuantKind.NONE, arr.shape, arr)
        out_q = (f.get_tensor("model.llm.attn_res.output_query").astype(np.float32) * inv_sqrt_d)
        plan.add("attn_res.output_query", DTypeId.F32, QuantKind.NONE, out_q.shape, out_q)

        mcq = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").astype(np.float32) * inv_sqrt_d
        mckv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").astype(np.float32) * inv_sqrt_d

        calib_data: dict[str, np.ndarray] | None = None
        if wt == WeightTier.TURBO:
            resolved_calib = calib_path
            if resolved_calib is None and is_real_24l:
                repo_root = Path(__file__).resolve().parents[1]
                for cand in (
                    repo_root / "weights" / "turbo_v2_calib.npz",
                    repo_root / ".worktrees" / "weights" / "turbo_v2_calib.npz",
                ):
                    if cand.exists():
                        resolved_calib = cand
                        break
            if resolved_calib is not None and resolved_calib.exists():
                with np.load(resolved_calib) as npz:
                    calib_data = {k: npz[k] for k in npz.files}

        def _calib_act(key: str, li_idx: int, expected_d: int) -> np.ndarray | None:
            if calib_data is None or key not in calib_data:
                return None
            arr = calib_data[key]
            if arr.ndim != 2 or li_idx >= arr.shape[0]:
                return None
            act = arr[li_idx]
            return act if act.shape == (expected_d,) else None

        def _calib_hess(key: str, li_idx: int, expected_k: int) -> np.ndarray | None:
            if calib_data is None or key not in calib_data or expected_k % 16 != 0:
                return None
            arr = calib_data[key]
            if arr.ndim != 4 or li_idx >= arr.shape[0]:
                return None
            hess = arr[li_idx]
            return hess if hess.shape == (expected_k // 16, 16, 16) else None

        fp8_inproj_set = set(turbo_fp8_inproj_layers) if turbo_fp8_inproj_layers is not None else set()
        fp8_wo_set = set(turbo_fp8_wo_layers) if turbo_fp8_wo_layers is not None else set()
        coda_nv_set = set(coda_nvfp4_layers) if coda_nvfp4_layers is not None else set()
        use_gptq_comp = (not is_real_24l) if gptq_compensate is None else bool(gptq_compensate)
        if wt == WeightTier.TURBO and is_real_24l and calib_data is not None:
            # Phase 9 turbo-v4 recipe: retain Layer 0, full-attention layers {5,11,17,23}, and top-sensitivity
            # core projections ({13,14,15,16} for in_proj_main; {8,9,14,15,16} for wo_ud) in FP8_PerRow while
            # quantizing 31/48 in_proj_main visits (incl. L6 & L7), 28/48 wo_ud visits (+3 L10 visits over turbo-v3),
            # and Coda L22 MoE experts (128 experts, -481 MB -> 17.7369 GB) to 9-point Pooled-Hessian NVFP4.
            # Strictly passes G3 short (0.007288 <= 0.0105, 0/364 misses) & G3 long (0.016205 <= 0.0165, 0/1206 misses).
            full_layers = {i for i in range(int(tc["num_hidden_layers"])) if i not in local_ids}
            base_fp8 = full_layers | {0}
            if turbo_fp8_inproj_layers is None and "sens_inproj" in calib_data:
                core_anchor_in = [13, 14, 15, 16]
                ranked_local_in = [
                    int(i) for i in np.argsort(-calib_data["sens_inproj"])
                    if int(i) not in base_fp8 and int(i) not in core_anchor_in
                ]
                fp8_inproj_set = set((core_anchor_in + ranked_local_in)[:4]) | base_fp8
            if turbo_fp8_wo_layers is None and "sens_wo" in calib_data:
                core_anchor_wo = [8, 9, 14, 15, 16]
                ranked_local_wo = [
                    int(i) for i in np.argsort(-calib_data["sens_wo"])
                    if int(i) not in base_fp8 and int(i) not in core_anchor_wo
                ]
                fp8_wo_set = set((core_anchor_wo + ranked_local_wo)[:5]) | base_fp8
            if not coda_nvfp4 and coda_nvfp4_layers is None:
                coda_nv_set = {22}
                flags |= BundleFlags.CODA_NVFP4

        # 24 physical layers
        for li in range(int(tc["num_hidden_layers"])):
            lp = f"model.llm.layers.{li}"
            is_local = li in local_ids
            in_names = [
                f"{lp}.attn.wq_du.weight",
                f"{lp}.attn.wr_du.weight",
                f"{lp}.attn.gate_attn.weight",
                f"{lp}.attn.attn_sink_proj.weight",
                f"{lp}.attn.wk_dv.weight",
                f"{lp}.attn.wv_dv.weight",
            ]
            if not is_local:
                in_names.extend([f"{lp}.attn.k_sconv.weight_proj", f"{lp}.attn.v_sconv.weight_proj"])

            if wt in (WeightTier.NATIVE, WeightTier.P12):
                stacked_u16 = np.ascontiguousarray(np.concatenate([_load_u16_view(f, k) for k in in_names], axis=0))
                if wt == WeightTier.NATIVE:
                    plan.add(f"layers.{li}.attn.in_proj.weight", DTypeId.BF16, QuantKind.NONE, stacked_u16.shape, stacked_u16)
                else:
                    p12_in = pack_p12(stacked_u16)
                    plan.add(
                        f"layers.{li}.attn.in_proj.weight",
                        DTypeId.P12_CODES,
                        QuantKind.P12_LOSSLESS,
                        p12_in.codes.shape,
                        p12_in.codes,
                        layout_flags=LayoutFlags.P12_PLANE_AB,
                        aux=p12_in.aux,
                    )
            else:
                # Split sensitive sub-tensors cleanly so tiny sink/wr/taps never lose scale dynamic range!
                main_u16 = [bf16_u16_to_f32(_load_u16_view(f, in_names[i])) for i in (0, 2, 4, 5)]
                wr_f = bf16_u16_to_f32(_load_u16_view(f, f"{lp}.attn.wr_du.weight"))
                sink_f = bf16_u16_to_f32(_load_u16_view(f, f"{lp}.attn.attn_sink_proj.weight"))
                taps_list = (
                    [
                        bf16_u16_to_f32(_load_u16_view(f, f"{lp}.attn.k_sconv.weight_proj")),
                        bf16_u16_to_f32(_load_u16_view(f, f"{lp}.attn.v_sconv.weight_proj")),
                    ]
                    if not is_local
                    else []
                )
                use_turbo_fp8_inproj = (wt == WeightTier.TURBO) and (li in fp8_inproj_set)

                in_k = int(main_u16[0].shape[1])
                act_q = _calib_act("act_rms_q", li, in_k)
                act_k = _calib_act("act_rms_k", li, in_k)
                act_v = _calib_act("act_rms_v", li, in_k)
                hq = _calib_hess("hess_q", li, in_k)
                hk = _calib_hess("hess_k", li, in_k)
                hv = _calib_hess("hess_v", li, in_k)

                full_norms_emitted = False
                if wt == WeightTier.TURBO and is_local and not use_turbo_fp8_inproj and not is_real_24l:
                    norm_u16 = _load_u16_view(f, f"{lp}.attn_norm.weight")
                    pooled_act = (
                        np.sqrt((act_q * act_q + act_k * act_k + act_v * act_v) / 3.0).astype(np.float32)
                        if (act_q is not None and act_k is not None and act_v is not None)
                        else None
                    )
                    norm_u16, main_u16, oth_scaled, _ = awq_search_and_fold_norm(
                        norm_u16, main_u16, [wr_f, sink_f], act_rms=pooled_act
                    )
                    wr_f, sink_f = oth_scaled[0], oth_scaled[1]
                    flags |= BundleFlags.AWQ_FOLDED_INTO_NORM
                    plan.add(f"layers.{li}.attn.norm", DTypeId.BF16, QuantKind.NONE, norm_u16.shape, norm_u16)
                elif wt == WeightTier.TURBO and is_local:
                    # On 24L models with 3-pass pooled Hessians, keep attn_norm bit-exact BF16 so wr_du & sink_proj
                    # receive zero BF16 activation rounding perturbation while quantize_nvfp4_gptq uses full H_b!
                    nrm = _load_u16_view(f, f"{lp}.attn_norm.weight")
                    flags |= BundleFlags.AWQ_FOLDED_INTO_NORM
                    plan.add(f"layers.{li}.attn.norm", DTypeId.BF16, QuantKind.NONE, nrm.shape, nrm)

                if wt == WeightTier.FP8_ATTN or use_turbo_fp8_inproj:
                    main_cat = np.concatenate(main_u16, axis=0)
                    qm, scm = quantize_fp8_per_row(main_cat)
                    plan.add(f"layers.{li}.attn.in_proj_main.weight", DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qm.shape, qm)
                    plan.add(f"layers.{li}.attn.in_proj_main.scale", DTypeId.F32, QuantKind.NONE, scm.shape, scm)
                else:
                    w4a8_gptq_damp = 25.0 if is_real_24l else None
                    sub_q = [
                        quantize_nvfp4_gptq(main_u16[0], hessian_blocks=hq, act_rms=act_q, gptq_damping=w4a8_gptq_damp, gptq_compensate=use_gptq_comp),
                        quantize_nvfp4_gptq(main_u16[1], hessian_blocks=hq, act_rms=act_q, gptq_damping=w4a8_gptq_damp, gptq_compensate=use_gptq_comp),
                        quantize_nvfp4_gptq(main_u16[2], hessian_blocks=hk, act_rms=act_k, gptq_damping=w4a8_gptq_damp, gptq_compensate=use_gptq_comp),
                        quantize_nvfp4_gptq(main_u16[3], hessian_blocks=hv, act_rms=act_v, gptq_damping=w4a8_gptq_damp, gptq_compensate=use_gptq_comp),
                    ]
                    pm = np.concatenate([x[0] for x in sub_q], axis=0)
                    bsm = np.concatenate([x[1] for x in sub_q], axis=0)
                    am = np.array([float(x[2]) * 2688.0 for x in sub_q], dtype=np.float32)
                    plan.add(f"layers.{li}.attn.in_proj_main.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_AWQ_GPTQ, pm.shape, pm, group_size=16)
                    plan.add(f"layers.{li}.attn.in_proj_main.scale", DTypeId.FP8_E4M3, QuantKind.NONE, bsm.shape, bsm)
                    plan.add(f"layers.{li}.attn.in_proj_main.amax", DTypeId.F32, QuantKind.NONE, am.shape, am, scalar_scale=2688.0)
                for dst_k, w_mat in [
                    (f"layers.{li}.attn.wr_du.weight", wr_f),
                    (f"layers.{li}.attn.sink_proj.weight", sink_f),
                ]:
                    qs, ss = quantize_fp8_per_row(w_mat)
                    plan.add(dst_k, DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qs.shape, qs, aux=ss)
                if not is_local:
                    taps_f = np.concatenate(taps_list, axis=0)
                    qt, st = quantize_fp8_per_row(taps_f)
                    plan.add(f"layers.{li}.attn.kv_taps.weight", DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qt.shape, qt, aux=st)

            # wo_ud (calibrated 3-pass pooled-Hessian Block-16 GPTQ NVFP4 in Turbo tier unless layer is in fp8_wo_set)
            wo_u16 = _load_u16_view(f, f"{lp}.attn.wo_ud.weight")
            if wt == WeightTier.NATIVE:
                plan.add(f"layers.{li}.attn.wo_ud.weight", DTypeId.BF16, QuantKind.NONE, wo_u16.shape, wo_u16)
            elif wt == WeightTier.P12:
                pw = pack_p12(wo_u16)
                plan.add(f"layers.{li}.attn.wo_ud.weight", DTypeId.P12_CODES, QuantKind.P12_LOSSLESS, pw.codes.shape, pw.codes, layout_flags=LayoutFlags.P12_PLANE_AB, aux=pw.aux)
            elif wt == WeightTier.FP8_ATTN or (wt == WeightTier.TURBO and (li in fp8_wo_set)):
                qw, scw = quantize_fp8_per_row(bf16_u16_to_f32(wo_u16))
                plan.add(f"layers.{li}.attn.wo_ud.weight", DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qw.shape, qw)
                plan.add(f"layers.{li}.attn.wo_ud.scale", DTypeId.F32, QuantKind.NONE, scw.shape, scw)
            else:
                wo_k = int(wo_u16.shape[1])
                h_wo = _calib_hess("hess_wo", li, wo_k)
                act_wo = _calib_act("act_rms_wo", li, wo_k)
                w4a8_gptq_damp = 25.0 if is_real_24l else None
                pw, bsw, gsw = quantize_nvfp4_gptq(
                    bf16_u16_to_f32(wo_u16),
                    hessian_blocks=h_wo,
                    act_rms=act_wo,
                    gptq_damping=w4a8_gptq_damp,
                    gptq_compensate=use_gptq_comp,
                )
                plan.add(f"layers.{li}.attn.wo_ud.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_AWQ_GPTQ, pw.shape, pw, group_size=16)
                plan.add(f"layers.{li}.attn.wo_ud.scale", DTypeId.FP8_E4M3, QuantKind.NONE, bsw.shape, bsw)
                aw = np.array([float(gsw) * 2688.0], dtype=np.float32)
                plan.add(f"layers.{li}.attn.wo_ud.amax", DTypeId.F32, QuantKind.NONE, aw.shape, aw, scalar_scale=2688.0)

            # Clips, transposed relproj, norms, sconv
            for src_s, dst_s in [("attn.q_l2_clip.scale", "attn.q_l2_clip"), ("attn.rel_l2_clip.scale", "attn.rel_l2_clip")]:
                arr = _load_u16_view(f, f"{lp}.{src_s}")
                plan.add(f"layers.{li}.{dst_s}", DTypeId.BF16, QuantKind.NONE, arr.shape, arr)

            rel_t = repack_relproj(_load_u16_view(f, f"{lp}.attn.rel_logits_proj.proj"), align_d_rel=16)
            plan.add(f"layers.{li}.attn.rel_proj_t", DTypeId.BF16, QuantKind.NONE, rel_t.shape, rel_t, layout_flags=LayoutFlags.TRANSPOSED)

            if is_local:
                if not (wt == WeightTier.TURBO):  # already emitted AWQ-folded norm above
                    nrm = _load_u16_view(f, f"{lp}.attn_norm.weight")
                    plan.add(f"layers.{li}.attn.norm", DTypeId.BF16, QuantKind.NONE, nrm.shape, nrm)
                for kv_s in ("k_sconv", "v_sconv"):
                    sc_arr = pack_sconv_lag_major(_load_u16_view(f, f"{lp}.attn.{kv_s}.weight"))
                    plan.add(f"layers.{li}.attn.{kv_s}", DTypeId.BF16, QuantKind.NONE, sc_arr.shape, sc_arr)
            else:
                if not (wt in (WeightTier.FP8_ATTN, WeightTier.TURBO) and full_norms_emitted):
                    for qkv in ("q", "k", "v"):
                        nrm = _load_u16_view(f, f"{lp}.{qkv}_input_norm.weight")
                        plan.add(f"layers.{li}.attn.{qkv}_norm", DTypeId.BF16, QuantKind.NONE, nrm.shape, nrm)
                for kv_s in ("k_sconv", "v_sconv"):
                    sc_arr = _load_u16_view(f, f"{lp}.attn.{kv_s}.static_w")
                    plan.add(f"layers.{li}.attn.{kv_s}_static", DTypeId.BF16, QuantKind.NONE, sc_arr.shape, sc_arr)

            for conv_name in ("attn_sconv", "mlp_sconv"):
                arr = pack_sconv_lag_major(_load_u16_view(f, f"{lp}.{conv_name}.weight"))
                plan.add(f"layers.{li}.{conv_name}", DTypeId.BF16, QuantKind.NONE, arr.shape, arr)
            mn = _load_u16_view(f, f"{lp}.mlp_norm.weight")
            plan.add(f"layers.{li}.mlp_norm", DTypeId.BF16, QuantKind.NONE, mn.shape, mn)

            # Loop controllers + cross-pass queries for core layers 6..17
            if int(tc["loop_config"]["core_start"]) <= li < int(tc["loop_config"]["core_end"]):
                j = li - int(tc["loop_config"]["core_start"])
                q4 = np.ascontiguousarray(np.stack([mcq[2 * j], mckv[2 * j], mckv[2 * j + 1], mcq[2 * j + 1]], axis=0))
                plan.add(f"layers.{li}.loop_msg_queries", DTypeId.F32, QuantKind.NONE, q4.shape, q4)
                for sname in ("attn", "k", "v", "mlp"):
                    for leaf, cname in (("down_weight", "down"), ("gain_weight", "gain"), ("forget_weight", "forget")):
                        cw_u16 = _load_u16_view(f, f"{lp}.controllers.{sname}.{leaf}")
                        dst = f"layers.{li}.ctrl.{sname}.{cname}"
                        if wt in (WeightTier.P12, WeightTier.FP8_ATTN) or (wt == WeightTier.TURBO and is_real_24l):
                            pc = pack_p12(cw_u16)
                            plan.add(dst, DTypeId.P12_CODES, QuantKind.P12_LOSSLESS, pc.codes.shape, pc.codes, layout_flags=LayoutFlags.P12_PLANE_AB, aux=pc.aux)
                        elif wt == WeightTier.TURBO:
                            qc, scc = quantize_fp8_per_row(bf16_u16_to_f32(cw_u16))
                            plan.add(dst, DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qc.shape, qc, aux=scc)
                        else:
                            plan.add(dst, DTypeId.BF16, QuantKind.NONE, cw_u16.shape, cw_u16)

            # Router & pre-deinterleaved MoE experts
            rw = _load_u16_view(f, f"{lp}.mlp.gate.weight")
            rb = f.get_tensor(f"{lp}.mlp.gate.bias").astype(np.float32)
            plan.add(f"layers.{li}.mlp.router.weight", DTypeId.BF16, QuantKind.NONE, rw.shape, rw)
            plan.add(f"layers.{li}.mlp.router.bias", DTypeId.F32, QuantKind.NONE, rb.shape, rb)

            w13_raw = f.get_tensor(f"{lp}.mlp.experts.w13_weight")
            s13_raw = f.get_tensor(f"{lp}.mlp.experts.w13_weight_scale")
            w2_raw = f.get_tensor(f"{lp}.mlp.experts.w2_weight")
            s2_raw = f.get_tensor(f"{lp}.mlp.experts.w2_weight_scale")

            w13_de = deinterleave_w13(w13_raw)
            s13_de = deinterleave_w13(s13_raw)
            if f"{lp}.mlp.experts.w13_weight_amax" in keys:
                a13 = f.get_tensor(f"{lp}.mlp.experts.w13_weight_amax").astype(np.float32)
                a2 = f.get_tensor(f"{lp}.mlp.experts.w2_weight_amax").astype(np.float32)
                d13_k = f"{lp}.mlp.experts.w13_weight_outer_scale_denominator"
                d2_k = f"{lp}.mlp.experts.w2_weight_outer_scale_denominator"
                den13 = float(f.get_tensor(d13_k).reshape(-1)[0]) if d13_k in keys else 2688.0
                den2 = float(f.get_tensor(d2_k).reshape(-1)[0]) if d2_k in keys else 2688.0
                plan.add(f"layers.{li}.mlp.w13.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_G16, w13_de.shape, w13_de, layout_flags=LayoutFlags.DEINTERLEAVED_GU, group_size=16)
                plan.add(f"layers.{li}.mlp.w13.scale", DTypeId.FP8_E4M3, QuantKind.NONE, s13_de.shape, s13_de)
                plan.add(f"layers.{li}.mlp.w13.amax", DTypeId.F32, QuantKind.NONE, a13.shape, a13, scalar_scale=den13)
                plan.add(f"layers.{li}.mlp.w2.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_G16, w2_raw.shape, w2_raw, group_size=16)
                plan.add(f"layers.{li}.mlp.w2.scale", DTypeId.FP8_E4M3, QuantKind.NONE, s2_raw.shape, s2_raw)
                plan.add(f"layers.{li}.mlp.w2.amax", DTypeId.F32, QuantKind.NONE, a2.shape, a2, scalar_scale=den2)
            elif wt == WeightTier.TURBO and (coda_nvfp4 or (li in coda_nv_set)):
                n_exp = w13_de.shape[0]
                w13_q = np.empty((n_exp, w13_de.shape[1], w13_de.shape[2] // 2), dtype=np.uint8)
                s13_q = np.empty((n_exp, s13_de.shape[1], s13_de.shape[2] * 2), dtype=np.uint8)
                a13 = np.empty(n_exp, dtype=np.float32)
                w2_q = np.empty((n_exp, w2_raw.shape[1], w2_raw.shape[2] // 2), dtype=np.uint8)
                s2_q = np.empty((n_exp, s2_raw.shape[1], s2_raw.shape[2] * 2), dtype=np.uint8)
                a2 = np.empty(n_exp, dtype=np.float32)
                h_mlp = _calib_hess("hess_mlp", li, int(w13_de.shape[2]))
                act_mlp = _calib_act("act_rms_mlp", li, int(w13_de.shape[2]))
                if act_mlp is None and is_real_24l:
                    act_mlp = np.maximum(np.abs(bf16_u16_to_f32(mn)), 1e-4).astype(np.float32)
                pre_h_mlp = (
                    _prepare_block16_hessians(
                        np.zeros((1, int(w13_de.shape[2]) // 16, 16), dtype=np.float32),
                        h_mlp,
                        act_mlp,
                        0.015,
                    )
                    if (h_mlp is not None or act_mlp is not None)
                    else None
                )
                def _quant_one_coda_expert(ex: int) -> None:
                    w13_f = dequant_mxfp8_expert(w13_de[ex], s13_de[ex])
                    p13, b13, g13 = quantize_nvfp4_gptq(
                        w13_f,
                        hessian_blocks=h_mlp,
                        act_rms=act_mlp,
                        gptq_compensate=False,
                        precomputed_hess=pre_h_mlp,
                    )
                    w13_q[ex], s13_q[ex], a13[ex] = p13, b13, np.float32(g13) * np.float32(2688.0)
                    act_w2: np.ndarray | None = None
                    if act_mlp is not None and is_real_24l:
                        inter_d = w13_f.shape[0] // 2
                        g_rms = np.sqrt(np.mean((w13_f[:inter_d] * act_mlp[None, :]) ** 2, axis=1))
                        u_rms = np.sqrt(np.mean((w13_f[inter_d:] * act_mlp[None, :]) ** 2, axis=1))
                        act_w2 = np.maximum(g_rms * u_rms, 1e-6).astype(np.float32)
                    p2, b2, g2 = quantize_nvfp4_gptq(
                        dequant_mxfp8_expert(w2_raw[ex], s2_raw[ex]),
                        hessian_blocks=None,
                        act_rms=act_w2,
                        gptq_compensate=False,
                    )
                    w2_q[ex], s2_q[ex], a2[ex] = p2, b2, np.float32(g2) * np.float32(2688.0)

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex_pool:
                    list(ex_pool.map(_quant_one_coda_expert, range(n_exp)))
                plan.add(f"layers.{li}.mlp.w13.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_AWQ_GPTQ, w13_q.shape, w13_q, layout_flags=LayoutFlags.DEINTERLEAVED_GU, group_size=16)
                plan.add(f"layers.{li}.mlp.w13.scale", DTypeId.FP8_E4M3, QuantKind.NONE, s13_q.shape, s13_q)
                plan.add(f"layers.{li}.mlp.w13.amax", DTypeId.F32, QuantKind.NONE, a13.shape, a13, scalar_scale=2688.0)
                plan.add(f"layers.{li}.mlp.w2.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_AWQ_GPTQ, w2_q.shape, w2_q, group_size=16)
                plan.add(f"layers.{li}.mlp.w2.scale", DTypeId.FP8_E4M3, QuantKind.NONE, s2_q.shape, s2_q)
                plan.add(f"layers.{li}.mlp.w2.amax", DTypeId.F32, QuantKind.NONE, a2.shape, a2, scalar_scale=2688.0)
            else:
                plan.add(f"layers.{li}.mlp.w13.weight", DTypeId.FP8_E4M3, QuantKind.MXFP8_G32, w13_de.shape, w13_de, layout_flags=LayoutFlags.DEINTERLEAVED_GU, group_size=32)
                plan.add(f"layers.{li}.mlp.w13.scale", DTypeId.UE8M0, QuantKind.NONE, s13_de.shape, s13_de)
                plan.add(f"layers.{li}.mlp.w2.weight", DTypeId.FP8_E4M3, QuantKind.MXFP8_G32, w2_raw.shape, w2_raw, group_size=32)
                plan.add(f"layers.{li}.mlp.w2.scale", DTypeId.UE8M0, QuantKind.NONE, s2_raw.shape, s2_raw)
            del w13_raw, s13_raw, w2_raw, s2_raw, w13_de, s13_de

    # Pack DSpark MTP7 sidecar + pre-folded Markov head if present
    if mtp_st.exists() and unembed_u16 is not None:
        flags |= BundleFlags.HAS_DSPARK | BundleFlags.HAS_FOLDED_MARKOV
        with SafeTensorReader(mtp_st) as mf:
            fuse_f32 = bf16_u16_to_f32(_load_u16_view(mf, "fuse_weight"))
            fuse_alpha = np.exp(fuse_f32 - np.max(fuse_f32, axis=-1, keepdims=True))
            fuse_alpha = (fuse_alpha / np.sum(fuse_alpha, axis=-1, keepdims=True)).astype(np.float32)
            plan.add("mtp.fuse_alpha", DTypeId.F32, QuantKind.NONE, fuse_alpha.shape, fuse_alpha)

            mf_keys = mf.keys()
            mask_arr = _load_u16_view(mf, "mask_embed")
            plan.add("mtp.mask_embed", DTypeId.BF16, QuantKind.NONE, mask_arr.shape, mask_arr)
            norm_arr = _load_u16_view(mf, "norm.weight" if "norm.weight" in mf_keys else "norm")
            plan.add("mtp.norm", DTypeId.BF16, QuantKind.NONE, norm_arr.shape, norm_arr)

            folded = fold_markov_head(
                unembed_u16,
                _load_u16_view(mf, "markov_head.hidden_out.weight"),
                _load_u16_view(mf, "markov_head.hidden_out.bias"),
                _load_u16_view(mf, "markov_head.rnn_proj.weight"),
                _load_u16_view(mf, "markov_head.rnn_proj.bias"),
                unpadded_vocab=v_real,
            )
            w1_trimmed = _load_u16_view(mf, "markov_head.markov_w1.weight")[:v_real]
            plan.add("mtp.markov.dflare_norm", DTypeId.BF16, QuantKind.NONE, (d,), _load_u16_view(mf, "markov_head.dflare_norm.weight"))
            plan.add("mtp.markov.w1", DTypeId.BF16, QuantKind.NONE, w1_trimmed.shape, w1_trimmed)
            plan.add("mtp.markov.rnn_proj.weight", DTypeId.BF16, QuantKind.NONE, _load_u16_view(mf, "markov_head.rnn_proj.weight").shape, _load_u16_view(mf, "markov_head.rnn_proj.weight"))
            plan.add("mtp.markov.rnn_proj.bias", DTypeId.BF16, QuantKind.NONE, _load_u16_view(mf, "markov_head.rnn_proj.bias").shape, _load_u16_view(mf, "markov_head.rnn_proj.bias"))
            plan.add("mtp.markov.fold_w", DTypeId.BF16, QuantKind.NONE, folded.fold_w_u16.shape, folded.fold_w_u16)
            plan.add("mtp.markov.fold_b", DTypeId.F32, QuantKind.NONE, folded.fold_bias_f32.shape, folded.fold_bias_f32)

            if dt == DraftWeightTier.NVFP4_SIDECAR:
                p_du, bs_du, gs_du = quantize_nvfp4_bf16_u16(unembed_u16, fouroversix_mae=True)
                plan.add("mtp.draft_unembed.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_G16, p_du.shape, p_du, group_size=16)
                plan.add("mtp.draft_unembed.scale", DTypeId.FP8_E4M3, QuantKind.NONE, bs_du.shape, bs_du)
                am_du = np.array([float(gs_du) * 2688.0], dtype=np.float32)
                plan.add("mtp.draft_unembed.amax", DTypeId.F32, QuantKind.NONE, am_du.shape, am_du, scalar_scale=2688.0)
                del p_du, bs_du, am_du
            unembed_u16 = None
            del folded
            gc.collect()

            for ml in range(int(cfg["mtp_config"].get("num_hidden_layers", 3))):
                mp = f"layers.{ml}"
                for nk, dst_n in (("input_layernorm.weight", "input_norm"), ("post_attention_layernorm.weight", "post_attn_norm"), ("dflare_norm.weight", "dflare_norm")):
                    arr = _load_u16_view(mf, f"{mp}.{nk}")
                    plan.add(f"mtp.layers.{ml}.{dst_n}", DTypeId.BF16, QuantKind.NONE, arr.shape, arr)
                for qn in ("q_norm", "k_norm", "k_norm_ctx"):
                    arr = _load_u16_view(mf, f"{mp}.self_attn.{qn}.weight")
                    plan.add(f"mtp.layers.{ml}.attn.{qn}", DTypeId.BF16, QuantKind.NONE, arr.shape, arr)
                qkv = np.concatenate([_load_u16_view(mf, f"{mp}.self_attn.{k}.weight") for k in ("q_proj", "k_proj", "v_proj")], axis=0)
                ctx_kv = np.concatenate([_load_u16_view(mf, f"{mp}.self_attn.{k}.weight") for k in ("k_proj_ctx", "v_proj_ctx")], axis=0)
                o_w = _load_u16_view(mf, f"{mp}.self_attn.o_proj.weight")
                gu_w = np.concatenate([_load_u16_view(mf, f"{mp}.mlp.gate_proj.weight"), _load_u16_view(mf, f"{mp}.mlp.up_proj.weight")], axis=0)
                dn_w = _load_u16_view(mf, f"{mp}.mlp.down_proj.weight")
                for sub_name, arr_u16 in [
                    (f"mtp.layers.{ml}.attn.qkv.weight", qkv),
                    (f"mtp.layers.{ml}.attn.ctx_kv.weight", ctx_kv),
                    (f"mtp.layers.{ml}.attn.o_proj.weight", o_w),
                    (f"mtp.layers.{ml}.mlp.gate_up.weight", gu_w),
                    (f"mtp.layers.{ml}.mlp.down.weight", dn_w),
                ]:
                    if dt == DraftWeightTier.BF16:
                        plan.add(sub_name, DTypeId.BF16, QuantKind.NONE, arr_u16.shape, arr_u16)
                    elif dt == DraftWeightTier.FP8:
                        qt, st = quantize_fp8_per_row(bf16_u16_to_f32(arr_u16))
                        plan.add(sub_name, DTypeId.FP8_E4M3, QuantKind.FP8_PER_ROW, qt.shape, qt, aux=st)
                    else:
                        prefix = sub_name.removesuffix(".weight")
                        pt, bst, gst = quantize_nvfp4(bf16_u16_to_f32(arr_u16), fouroversix_mae=True)
                        plan.add(f"{prefix}.weight", DTypeId.FP4_E2M1_PACKED, QuantKind.NVFP4_G16, pt.shape, pt, group_size=16)
                        plan.add(f"{prefix}.scale", DTypeId.FP8_E4M3, QuantKind.NONE, bst.shape, bst)
                        am_mt = np.array([float(gst) * 2688.0], dtype=np.float32)
                        plan.add(f"{prefix}.amax", DTypeId.F32, QuantKind.NONE, am_mt.shape, am_mt, scalar_scale=2688.0)

    write_dynamo_bundle(
        output_path,
        cfg=cfg,
        weight_tier=wt,
        draft_tier=dt,
        flags=flags,
        plan=plan,
        metadata_json={"source": str(model_dir), "tier": tier, "draft_tier": draft_tier},
        coda_nvfp4=coda_nvfp4,
        coda_nvfp4_layers=coda_nv_set,
    )
    return output_path


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    """Read only the JSON header of a `.safetensors` file without allocating weights."""
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}, 8 + hlen


def plan_bundle_summary_from_checkpoint(
    model_dir: Path,
    tier: str = "p12",
    draft_tier: str = "bf16",
    coda_nvfp4: bool = False,
    head_screen: bool | None = None,
) -> dict[str, int | str]:
    """Dry-run size estimator over safetensors headers (reads 0 bytes of tensor payloads)."""
    if tier not in TIER_MAP or draft_tier not in DRAFT_TIER_MAP:
        raise ValueError(f"Unsupported tier={tier}, draft_tier={draft_tier}")
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    local_ids = set(tc["local_layer_ids"])
    d = int(tc["hidden_size"])
    nh, nkvh, hd, dr = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), int(tc["d_rel"])

    model_hdr, _ = read_safetensors_header(model_dir / "model-00001-of-00001.safetensors")
    mtp_path = model_dir / "mtp.safetensors"
    mtp_hdr = read_safetensors_header(mtp_path)[0] if mtp_path.exists() else {}

    use_head_screen = (tier in ("p12", "fp8_attn")) if head_screen is None else bool(head_screen)
    total = _align_up(REAL_VOCAB * d * 2, DYNAMO_TENSOR_ALIGN)  # embed
    if tier == "native":
        total += _align_up(REAL_VOCAB * d * 2, DYNAMO_TENSOR_ALIGN)
    elif tier == "p12" or use_head_screen:
        total += _align_up(REAL_VOCAB * (3 * d // 2), DYNAMO_TENSOR_ALIGN) + _align_up((REAL_VOCAB + 1) * 4, DYNAMO_TENSOR_ALIGN)
    else:
        total += _align_up(REAL_VOCAB * d, DYNAMO_TENSOR_ALIGN) + _align_up(REAL_VOCAB * 4, DYNAMO_TENSOR_ALIGN)
    if use_head_screen:
        total += _align_up(REAL_VOCAB * d, DYNAMO_TENSOR_ALIGN) + _align_up(REAL_VOCAB * 8, DYNAMO_TENSOR_ALIGN)

    for li in range(int(tc["num_hidden_layers"])):
        in_rows = nh * hd + nh * dr + nh * hd + nh + 2 * nkvh * hd + (0 if li in local_ids else 64)
        wo_cols = nh * hd
        if tier == "native":
            total += in_rows * d * 2 + d * wo_cols * 2
        elif tier == "p12":
            total += (in_rows * (3 * d // 2)) + (d * (3 * wo_cols // 2))
        elif tier == "fp8_attn":
            total += in_rows * d + in_rows * 4 + d * wo_cols + d * 4
        else:
            main_rows = 2 * nh * hd + 2 * nkvh * hd
            sens_rows = in_rows - main_rows
            total += main_rows * (d // 2 + d // 16) + sens_rows * d + d * (wo_cols // 2 + wo_cols // 16)
        lp = f"model.llm.layers.{li}"
        for k_name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            m = model_hdr[f"{lp}.mlp.experts.{k_name}"]
            sz = m["data_offsets"][1] - m["data_offsets"][0]
            if tier == "turbo" and coda_nvfp4 and m["dtype"] == "F8_E4M3" and "weight_scale" not in k_name:
                sz //= 2
            elif tier == "turbo" and coda_nvfp4 and m["dtype"] == "U8" and "weight_scale" in k_name:
                sz *= 2
            total += sz

    if mtp_hdr:
        rank = int(cfg["mtp_config"]["markov_rank"])
        total += REAL_VOCAB * rank * 2 + REAL_VOCAB * 4
        body = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in mtp_hdr.values())
        if draft_tier == "bf16":
            total += body
        elif draft_tier == "fp8":
            total += body // 2
        else:
            total += body // 4 + REAL_VOCAB * (d // 2 + d // 16)

    return {"tier": tier, "draft_tier": draft_tier, "estimated_data_bytes": _align_up(total, DYNAMO_PAGE_ALIGN)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inkling-2-Mini `.dynamo` v1 binary weight packer (CPU-only)")
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to HF snapshot directory")
    parser.add_argument("--output", type=Path, default=None, help="Output `.dynamo` bundle file path")
    parser.add_argument("--tier", choices=tuple(TIER_MAP.keys()), default="p12", help="Target weight precision tier")
    parser.add_argument("--draft-tier", choices=tuple(DRAFT_TIER_MAP.keys()), default="bf16", help="DSpark draft tier")
    parser.add_argument("--coda-nvfp4", action="store_true", help="Compress L20-23 MXFP8 experts to NVFP4 (turbo tier)")
    parser.add_argument(
        "--head-screen",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit P12 unembed + FP8 HeadScreen sidecar (defaults ON for p12 and fp8_attn)",
    )
    parser.add_argument(
        "--calib",
        type=Path,
        default=None,
        help="Optional calibration .npz path from tools/packers/inkling2/calibrate_turbo.py (auto-detected for turbo tier)",
    )
    parser.add_argument(
        "--turbo-fp8-inproj-layers",
        type=str,
        default="",
        help="Comma-separated layer indices to keep in_proj_main in FP8_PerRow in turbo tier",
    )
    parser.add_argument(
        "--turbo-fp8-wo-layers",
        type=str,
        default="",
        help="Comma-separated layer indices to keep wo_ud in FP8_PerRow in turbo tier",
    )
    parser.add_argument(
        "--coda-nvfp4-layers",
        type=str,
        default="",
        help="Comma-separated coda layer indices (subset of 20,21,22,23) to quantize MXFP8 experts to NVFP4",
    )
    parser.add_argument(
        "--gptq-compensate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable intra-block-16 Cholesky GPTQ weight perturbation (default: False on 24L looped models)",
    )
    parser.add_argument("--inspect-checkpoint", action="store_true", help="Dry-run size breakdown (0 tensor bytes read)")
    args = parser.parse_args(argv)

    if args.inspect_checkpoint:
        summary = plan_bundle_summary_from_checkpoint(
            args.model_dir,
            tier=args.tier,
            draft_tier=args.draft_tier,
            coda_nvfp4=args.coda_nvfp4,
            head_screen=args.head_screen,
        )
        print(
            f"tier={summary['tier']} draft_tier={summary['draft_tier']} "
            f"est_bytes={summary['estimated_data_bytes']:,} ({summary['estimated_data_bytes'] / 1e9:.3f} GB)"
        )
        return 0
    if args.output is None:
        parser.error("--output is required unless --inspect-checkpoint is passed")

    def _parse_layer_set(raw: str) -> set[int] | None:
        s = raw.strip().lower()
        if not s:
            return None
        if s in ("none", "empty", "all-nvfp4", "nvfp4"):
            return set()
        return {int(x) for x in raw.split(",") if x.strip()}

    fp8_inproj = _parse_layer_set(args.turbo_fp8_inproj_layers)
    fp8_wo = _parse_layer_set(args.turbo_fp8_wo_layers)
    coda_nv = {int(x) for x in args.coda_nvfp4_layers.split(",") if x.strip()}
    pack_checkpoint_to_dynamo(
        args.model_dir,
        args.output,
        tier=args.tier,
        draft_tier=args.draft_tier,
        coda_nvfp4=args.coda_nvfp4,
        head_screen=args.head_screen,
        calib_path=args.calib,
        turbo_fp8_inproj_layers=fp8_inproj,
        turbo_fp8_wo_layers=fp8_wo,
        coda_nvfp4_layers=coda_nv if coda_nv else None,
        gptq_compensate=args.gptq_compensate,
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

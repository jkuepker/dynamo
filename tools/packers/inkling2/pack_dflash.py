"""Offline pre-quantized DFlash2 weight packer (`tools/packers/inkling2/pack_dflash.py`).

Pre-quantizes `incoai/Inkling-2-Mini-DFlash2` (`model.safetensors` + `config.json`)
linear projections (`fc`, per-layer fused `qkv_proj`/`o_proj`, fused `gu_proj`/`down_proj`,
and `attention_conv`/`mlp_conv` kernel projections) into exact symmetric per-row INT8
(`[-127, 127]` + F32 scales) and/or packed symmetric per-row INT4 (`[-7, 7]` two's-complement
nibbles + F32 scales), matching `DFlash2Drafter` (`src/model/dflash_drafter.cpp`) bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import time
from typing import Any

import numpy as np

from tools.common.dtypes import bf16_u16_to_f32
from tools.packers.inkling2.pack_weights import SafeTensorReader


def quantize_bf16_rows_to_int8(src_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize BF16 `[N, K]` (uint16 raw bits) to symmetric per-row INT8 `[N, K]` + F32 scales `[N]`.

    Matches `quantize_bf16_rows_to_int8` in `src/model/dflash_drafter.cpp:331-352` bit-for-bit.
    """
    u16 = np.asarray(src_u16, dtype=np.uint16)
    if u16.ndim != 2:
        raise ValueError(f"Expected 2D BF16 array [N, K], got {u16.shape}")
    f32 = bf16_u16_to_f32(u16)
    max_abs = np.max(np.abs(f32), axis=1).astype(np.float32)
    active = max_abs > np.float32(1e-12)
    sc = np.where(active, max_abs / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(sc > np.float32(0.0), np.float32(1.0) / np.where(sc > 0.0, sc, np.float32(1.0)), np.float32(0.0)).astype(
        np.float32
    )
    q = np.rint(f32 * inv[:, None])
    q_i8 = np.clip(q, -127, 127).astype(np.int8)
    return np.ascontiguousarray(q_i8), np.ascontiguousarray(sc)


def quantize_bf16_rows_to_int4(src_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize BF16 `[N, K]` (`K % 2 == 0`) to symmetric per-row packed INT4 `[N, K//2]` (`uint8`) + F32 scales `[N]`.

    Two's-complement nibbles in `[-7, 7]`: low nibble = `2*j`, high nibble = `2*j + 1`.
    Matches `quantize_bf16_rows_to_int4` in `src/model/dflash_drafter.cpp:355-378` bit-for-bit.
    """
    u16 = np.asarray(src_u16, dtype=np.uint16)
    if u16.ndim != 2 or (u16.shape[1] % 2) != 0:
        raise ValueError(f"Expected 2D BF16 array [N, K] with even K, got {u16.shape}")
    f32 = bf16_u16_to_f32(u16)
    max_abs = np.max(np.abs(f32), axis=1).astype(np.float32)
    active = max_abs > np.float32(1e-12)
    sc = np.where(active, max_abs / np.float32(7.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(sc > np.float32(0.0), np.float32(1.0) / np.where(sc > 0.0, sc, np.float32(1.0)), np.float32(0.0)).astype(
        np.float32
    )
    q = np.clip(np.rint(f32 * inv[:, None]), -7, 7).astype(np.int16)
    q0 = (q[:, 0::2] & 0x0F).astype(np.uint8)
    q1 = (q[:, 1::2] & 0x0F).astype(np.uint8)
    packed = np.ascontiguousarray((q0 | (q1 << 4)).astype(np.uint8))
    return packed, np.ascontiguousarray(sc)


def quantize_bf16_rows_to_int4_grouped(
    src_u16: np.ndarray,
    group_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize BF16 `[N, K]` (`K % group_size == 0`) to group-quantized packed INT4 `[N, K//2]` (`uint8`)
    + transposed F32 scales `[K // group_size, N]` (`dst_sc[kg * N + n]`).

    Matches `quantize_bf16_rows_to_int4_g64(..., group_size)` in `src/model/dflash_drafter.cpp:474-523` bit-for-bit.
    """
    if group_size <= 0 or (group_size % 2) != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")
    u16 = np.asarray(src_u16, dtype=np.uint16)
    if u16.ndim != 2 or (u16.shape[1] % group_size) != 0:
        raise ValueError(f"Expected 2D BF16 array [N, K] with K % {group_size} == 0, got {u16.shape}")
    n_rows, k_cols = u16.shape
    n_groups = k_cols // group_size
    f32 = bf16_u16_to_f32(u16).reshape(n_rows, n_groups, group_size)
    max_abs = np.max(np.abs(f32), axis=2).astype(np.float32)
    active = max_abs > np.float32(1e-12)
    sc = np.where(active, max_abs / np.float32(7.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(
        sc > np.float32(0.0),
        np.float32(1.0) / np.where(sc > np.float32(0.0), sc, np.float32(1.0)),
        np.float32(0.0),
    ).astype(np.float32)
    q = np.clip(np.rint(f32 * inv[:, :, None]), -7, 7).astype(np.int16).reshape(n_rows, k_cols)
    q0 = (q[:, 0::2] & 0x0F).astype(np.uint8)
    q1 = (q[:, 1::2] & 0x0F).astype(np.uint8)
    packed = np.ascontiguousarray((q0 | (q1 << 4)).astype(np.uint8))
    scales_t = np.ascontiguousarray(sc.T, dtype=np.float32)
    return packed, scales_t


def permute_kp_rows(src_u16: np.ndarray, k_conv: int = 2) -> np.ndarray:
    """Permute dynamic conv `kernel_projection.weight` `[2 * K_conv * G, H]` into group-packed
    `[G, 4=(b0k0, b0k1, b1k0, b1k1), H]` -> `[4 * G, H]` order matching `load_kp` in `dflash_drafter.cpp:526-600`.
    """
    u16 = np.asarray(src_u16, dtype=np.uint16)
    if u16.ndim != 2 or (u16.shape[0] % (2 * k_conv)) != 0:
        raise ValueError(f"Expected 2D kp array with rows divisible by {2 * k_conv}, got {u16.shape}")
    g_c = u16.shape[0] // (2 * k_conv)
    h = u16.shape[1]
    k1 = 1 if k_conv > 1 else 0
    sub_indices = [
        0 * k_conv + 0,
        0 * k_conv + k1,
        1 * k_conv + 0,
        1 * k_conv + k1,
    ]
    reshaped = u16.reshape(2 * k_conv, g_c, h)[sub_indices, :, :]  # [4, G, H]
    return np.ascontiguousarray(np.transpose(reshaped, (1, 0, 2)).reshape(4 * g_c, h))


def dequantize_int8_rows(q_i8: np.ndarray, sc_f32: np.ndarray) -> np.ndarray:
    """Dequantize per-row INT8 `[N, K]` + F32 scale `[N]` back to F32 `[N, K]`."""
    return q_i8.astype(np.float32) * sc_f32.astype(np.float32)[:, None]


def dequantize_int4_rows(packed_u8: np.ndarray, sc_f32: np.ndarray) -> np.ndarray:
    """Dequantize packed two's-complement INT4 `[N, K//2]` + F32 scale `[N]` back to F32 `[N, K]`."""
    u8 = np.asarray(packed_u8, dtype=np.uint8)
    n, kb = u8.shape
    lo = (u8 & 0x0F).astype(np.int8)
    hi = ((u8 >> 4) & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo).astype(np.float32)
    hi = np.where(hi >= 8, hi - 16, hi).astype(np.float32)
    out = np.empty((n, kb * 2), dtype=np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return out * sc_f32.astype(np.float32)[:, None]


def dequantize_int4_grouped_rows(
    packed_u8: np.ndarray,
    sc_t_f32: np.ndarray,
    group_size: int = 64,
) -> np.ndarray:
    """Dequantize group-packed INT4 `[N, K//2]` + transposed F32 scale `[K//group_size, N]` back to F32 `[N, K]`."""
    u8 = np.asarray(packed_u8, dtype=np.uint8)
    n, kb = u8.shape
    k = kb * 2
    n_groups = k // group_size
    lo = (u8 & 0x0F).astype(np.int8)
    hi = ((u8 >> 4) & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo).astype(np.float32)
    hi = np.where(hi >= 8, hi - 16, hi).astype(np.float32)
    out = np.empty((n, k), dtype=np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    sc = np.asarray(sc_t_f32, dtype=np.float32).T  # [N, n_groups]
    return (out.reshape(n, n_groups, group_size) * sc[:, :, None]).reshape(n, k)


def resolve_dflash_snapshot_dir(model_dir: Path) -> Path:
    """Resolve direct snapshot dir or HuggingFace cache root (`refs/main` / `snapshots/<rev>`)."""
    p = Path(model_dir)
    if (p / "config.json").is_file() and (p / "model.safetensors").is_file():
        return p
    ref_main = p / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        cand = p / "snapshots" / rev
        if (cand / "config.json").is_file():
            return cand
    snaps = p / "snapshots"
    if snaps.is_dir():
        for child in sorted(snaps.iterdir()):
            if child.is_dir() and (child / "config.json").is_file():
                return child
    raise FileNotFoundError(f"Cannot resolve DFlash2 snapshot directory under {model_dir}")


def write_safetensors_file(
    output_path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a 64-byte aligned `.safetensors` file supporting `BF16`, `I8`, `U8`, and `F32`."""
    header_obj: dict[str, Any] = {}
    if metadata:
        header_obj["__metadata__"] = dict(metadata)

    cur_off = 0
    ordered_blobs: list[bytes] = []
    for name, (st_dtype, shape, raw_bytes) in tensors.items():
        nbytes = len(raw_bytes)
        header_obj[name] = {
            "dtype": st_dtype,
            "shape": list(shape),
            "data_offsets": [cur_off, cur_off + nbytes],
        }
        ordered_blobs.append(raw_bytes)
        cur_off += nbytes

    hdr_raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with spaces so data payload starts on a 64-byte boundary (8 + len(hdr_raw) % 64 == 0).
    rem = (8 + len(hdr_raw)) % 64
    if rem != 0:
        hdr_raw += b" " * (64 - rem)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".part")
    try:
        with tmp_path.open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_raw)))
            f.write(hdr_raw)
            for blob in ordered_blobs:
                f.write(blob)
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def pack_dflash_directory(
    input_dir: Path,
    output_dir: Path,
    prec: str = "all",
    keep_bf16_linears: bool = False,
) -> dict[str, Any]:
    """Pack a DFlash2 snapshot directory into pre-quantized INT8/INT4/INT4_G64/INT4_G32/mixed tensors."""
    if prec not in ("int8", "mixed", "int4", "int4_g64", "int4_g32", "all"):
        raise ValueError(f"Unsupported --prec {prec!r}; expected int8|mixed|int4|int4_g64|int4_g32|all")

    t0 = time.perf_counter()
    snap_dir = resolve_dflash_snapshot_dir(input_dir)
    cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    k_conv = int(cfg.get("conv_kernel_size", 2))

    out_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def add_bf16(reader: SafeTensorReader, name: str) -> None:
        u16 = np.ascontiguousarray(reader.get_bf16_u16(name))
        out_tensors[name] = ("BF16", tuple(int(x) for x in u16.shape), u16.tobytes())

    def add_quant_linear(
        reader: SafeTensorReader,
        src_names: list[str],
        fused_name: str,
        emit_int8: bool,
        emit_int4: bool,
        emit_int4_g64: bool = False,
        emit_int4_g32: bool = False,
    ) -> None:
        parts = [reader.get_bf16_u16(nm) for nm in src_names]
        u16 = np.ascontiguousarray(np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])
        if keep_bf16_linears:
            for nm, p in zip(src_names, parts):
                p_c = np.ascontiguousarray(p)
                out_tensors[nm] = ("BF16", tuple(int(x) for x in p_c.shape), p_c.tobytes())
        if emit_int8:
            q8, sc8 = quantize_bf16_rows_to_int8(u16)
            out_tensors[f"{fused_name}.int8"] = ("I8", tuple(int(x) for x in q8.shape), q8.tobytes())
            out_tensors[f"{fused_name}.int8_sc"] = ("F32", tuple(int(x) for x in sc8.shape), sc8.tobytes())
        if emit_int4 and (u16.shape[1] % 2) == 0:
            q4, sc4 = quantize_bf16_rows_to_int4(u16)
            out_tensors[f"{fused_name}.int4"] = ("U8", tuple(int(x) for x in q4.shape), q4.tobytes())
            out_tensors[f"{fused_name}.int4_sc"] = ("F32", tuple(int(x) for x in sc4.shape), sc4.tobytes())
        if emit_int4_g64 and (u16.shape[1] % 64) == 0:
            q4g64, sc4g64 = quantize_bf16_rows_to_int4_grouped(u16, group_size=64)
            out_tensors[f"{fused_name}.int4_g64"] = ("U8", tuple(int(x) for x in q4g64.shape), q4g64.tobytes())
            out_tensors[f"{fused_name}.int4_g64_sc"] = ("F32", tuple(int(x) for x in sc4g64.shape), sc4g64.tobytes())
        if emit_int4_g32 and (u16.shape[1] % 32) == 0:
            q4g32, sc4g32 = quantize_bf16_rows_to_int4_grouped(u16, group_size=32)
            out_tensors[f"{fused_name}.int4_g32"] = ("U8", tuple(int(x) for x in q4g32.shape), q4g32.tobytes())
            out_tensors[f"{fused_name}.int4_g32_sc"] = ("F32", tuple(int(x) for x in sc4g32.shape), sc4g32.tobytes())

    def add_quant_kp(
        reader: SafeTensorReader,
        src_name: str,
        emit_kp_i8: bool,
        emit_kp_g64: bool,
        emit_kp_g32: bool,
    ) -> None:
        add_quant_linear(reader, [src_name], src_name, emit_int8=True, emit_int4=False)
        u16 = np.ascontiguousarray(reader.get_bf16_u16(src_name))
        if k_conv <= 2 and (u16.shape[0] % (2 * k_conv)) == 0:
            perm_u16 = permute_kp_rows(u16, k_conv=k_conv)
            if emit_kp_i8:
                q8, sc8 = quantize_bf16_rows_to_int8(perm_u16)
                out_tensors[f"{src_name}.kp_int8"] = ("I8", tuple(int(x) for x in q8.shape), q8.tobytes())
                out_tensors[f"{src_name}.kp_int8_sc"] = ("F32", tuple(int(x) for x in sc8.shape), sc8.tobytes())
            if emit_kp_g64 and (perm_u16.shape[1] % 64) == 0:
                qg64, scg64 = quantize_bf16_rows_to_int4_grouped(perm_u16, group_size=64)
                out_tensors[f"{src_name}.kp_int4_g64"] = ("U8", tuple(int(x) for x in qg64.shape), qg64.tobytes())
                out_tensors[f"{src_name}.kp_int4_g64_sc"] = ("F32", tuple(int(x) for x in scg64.shape), scg64.tobytes())
            if emit_kp_g32 and (perm_u16.shape[1] % 32) == 0:
                qg32, scg32 = quantize_bf16_rows_to_int4_grouped(perm_u16, group_size=32)
                out_tensors[f"{src_name}.kp_int4_g32"] = ("U8", tuple(int(x) for x in qg32.shape), qg32.tobytes())
                out_tensors[f"{src_name}.kp_int4_g32_sc"] = ("F32", tuple(int(x) for x in scg32.shape), scg32.tobytes())

    emit_fc_i8 = prec in ("int8", "mixed", "all")
    emit_fc_i4 = prec in ("int4", "all")
    emit_fc_g64 = prec in ("int4", "int4_g64", "int4_g32", "all")
    emit_fc_g32 = prec in ("int4_g32", "all")

    emit_qkvo_i8 = prec in ("int8", "mixed", "all")
    emit_qkvo_i4 = prec in ("int4", "all")
    emit_qkvo_g64 = prec in ("int4", "int4_g64", "all")
    emit_qkvo_g32 = prec in ("int4_g32", "all")

    emit_mlp_i8 = prec in ("int8", "all")
    emit_mlp_i4 = prec in ("mixed", "int4", "all")
    emit_mlp_g64 = prec in ("mixed", "int4", "int4_g64", "all")
    emit_mlp_g32 = prec in ("int4_g32", "all")

    emit_kp_i8 = prec in ("int8", "mixed", "all")
    emit_kp_g64 = prec in ("int4", "int4_g64", "all")
    emit_kp_g32 = prec in ("int4_g32", "all")

    with SafeTensorReader(snap_dir / "model.safetensors") as reader:
        for bf16_name in (
            "hidden_norm.weight",
            "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ):
            add_bf16(reader, bf16_name)

        add_quant_linear(
            reader, ["fc.weight"], "fc.weight",
            emit_fc_i8, emit_fc_i4, emit_fc_g64, emit_fc_g32,
        )

        for l_idx in range(num_layers):
            p = f"layers.{l_idx}."
            for ln_name in (
                f"{p}input_layernorm.weight",
                f"{p}post_attention_layernorm.weight",
                f"{p}self_attn.q_norm.weight",
                f"{p}self_attn.k_norm.weight",
                f"{p}attention_conv.base_kernel",
                f"{p}mlp_conv.base_kernel",
            ):
                add_bf16(reader, ln_name)

            add_quant_linear(
                reader,
                [
                    f"{p}self_attn.q_proj.weight",
                    f"{p}self_attn.k_proj.weight",
                    f"{p}self_attn.v_proj.weight",
                ],
                f"{p}self_attn.qkv_proj.weight",
                emit_qkvo_i8,
                emit_qkvo_i4,
                emit_qkvo_g64,
                emit_qkvo_g32,
            )
            add_quant_linear(
                reader,
                [f"{p}self_attn.o_proj.weight"],
                f"{p}self_attn.o_proj.weight",
                emit_qkvo_i8,
                emit_qkvo_i4,
                emit_qkvo_g64,
                emit_qkvo_g32,
            )
            add_quant_linear(
                reader,
                [f"{p}mlp.gate_proj.weight", f"{p}mlp.up_proj.weight"],
                f"{p}mlp.gu_proj.weight",
                emit_mlp_i8,
                emit_mlp_i4,
                emit_mlp_g64,
                emit_mlp_g32,
            )
            add_quant_linear(
                reader,
                [f"{p}mlp.down_proj.weight"],
                f"{p}mlp.down_proj.weight",
                emit_mlp_i8,
                emit_mlp_i4,
                emit_mlp_g64,
                emit_mlp_g32,
            )
            add_quant_kp(
                reader,
                f"{p}attention_conv.kernel_projection.weight",
                emit_kp_i8=emit_kp_i8,
                emit_kp_g64=emit_kp_g64,
                emit_kp_g32=emit_kp_g32,
            )
            add_quant_kp(
                reader,
                f"{p}mlp_conv.kernel_projection.weight",
                emit_kp_i8=emit_kp_i8,
                emit_kp_g64=emit_kp_g64,
                emit_kp_g32=emit_kp_g32,
            )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(snap_dir / "config.json", output_dir / "config.json")
    out_st_path = output_dir / "model.safetensors"
    write_safetensors_file(
        out_st_path,
        out_tensors,
        metadata={
            "format": "dynamo_dflash2_prequant_v2",
            "prec": prec,
            "keep_bf16_linears": "1" if keep_bf16_linears else "0",
        },
    )
    elapsed_s = time.perf_counter() - t0
    return {
        "input_dir": str(snap_dir),
        "output_dir": str(output_dir),
        "prec": prec,
        "num_tensors": len(out_tensors),
        "file_bytes": out_st_path.stat().st_size,
        "elapsed_s": elapsed_s,
    }


def main(argv: list[str] | None = None) -> int:
    default_dflash = (
        Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))
        / "models--incoai--Inkling-2-Mini-DFlash2"
    )
    parser = argparse.ArgumentParser(description="Pre-quantize DFlash2 weights for sub-second startup.")
    parser.add_argument(
        "--input",
        type=Path,
        default=default_dflash,
        help="Input DFlash2 HF model directory or snapshot directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for pre-quantized config.json + model.safetensors",
    )
    parser.add_argument(
        "--prec",
        choices=("int8", "mixed", "int4", "int4_g64", "int4_g32", "all"),
        default="all",
        help="Precision tier(s) to pre-quantize (default: all)",
    )
    parser.add_argument(
        "--keep-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also retain original BF16 linear weights in output model.safetensors (default: True)",
    )
    args = parser.parse_args(argv)
    info = pack_dflash_directory(
        args.input,
        args.output,
        prec=args.prec,
        keep_bf16_linears=args.keep_bf16,
    )
    print(
        f"[pack_dflash] Packed {info['num_tensors']} tensors ({info['file_bytes'] / 1e6:.2f} MB, prec={info['prec']}) "
        f"to {info['output_dir']} in {info['elapsed_s']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

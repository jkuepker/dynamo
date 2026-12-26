#!/usr/bin/env python3
"""NemoChonk-Nano-95B-A7B-Preview (+ built-in MTP) -> single-file `.dynamo` v2 bundle packer.

Contract: docs/plans/2026-12-25-nemochonk-95b-dynamo.md.
Streaming, stdlib-only for packing (reads safetensors shard headers and copies payloads directly in
8 MiB chunks — never loads a full 20 GB shard into RAM).

Single-GPU unsharded (`bf16+mxfp4`, weight_tier = 0):
  - Skips vision encoder (`vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`,
    `vision_language_adapter.*`, `mm_embeddings.*`) and unused `*.qscale_*` tensors.
  - Casts wide-residual logits (`*.read_logit`, `*.write_logit`, `*.retention_logit`), GDP
    `A_log`/`dt_bias`, and MoE `router_biases` from BF16 -> F32 at pack time.
  - Packs 512 per-expert MXFP4 tensors (`layers.{m}.experts.{0..E-1}.w{1,2}.{weight,weight_scale}`
    and `mtp_layers.0.experts.*`) into contiguous 3D `MXFP4_G32` tensors (`layers.{m}.experts.w{1,2}`
    with `data` = packed E2M1 U8 `[E, N, K/2]`, `aux` = UE8M0 U8 `[E, N, K/32]`).
  - Tags MTP tensors (`mtp_norm_*`, `mtp_linear.weight`, `mtp_layers.0.*`) with `TensorFlags.MTP_MODULE`.

CLI:
  python3 -m tools.packers.nemochonk.pack_nemochonk \
      /path/to/NemoChonk-Nano-95B-A7B-Preview -o nemochonk-nano-95b-a7b.dynamo [--no-mtp]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from tools.common import dynamo_format as df

FAMILY_NAME = "nemochonk"
BUNDLE_JSON_SCHEMA = "dynamo.bundle/v2"
FAMILY_CONFIG_VERSION = 1
TOKENIZER_KIND_NAME = "hf_bpe_nemochonk"

WEIGHT_TIER_BF16_MXFP4 = 0
NC_FLAG_HAS_MTP = 1 << 0
MXFP4_BLOCK = 32
CHUNK_BYTES = 8 << 20

VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.",
)

EXPERT_RE = re.compile(r"^(layers\.\d+|mtp_layers\.0)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")


# ---------------------------------------------------------------------------
# Streaming safetensors reader (stdlib only)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SfTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    shard: Path
    file_offset: int
    nbytes: int


def index_safetensors_dir(src_dir: Path) -> dict[str, SfTensor]:
    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No *.safetensors found in {src_dir}")
    out: dict[str, SfTensor] = {}
    for shard in shards:
        with open(shard, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            if name in out:
                raise ValueError(f"Duplicate tensor {name!r} across shards")
            out[name] = SfTensor(
                name=name,
                dtype=str(meta["dtype"]),
                shape=tuple(int(x) for x in meta["shape"]),
                shard=shard,
                file_offset=data_base + int(off0),
                nbytes=int(off1) - int(off0),
            )
    return out


def read_sf_bytes(t: SfTensor) -> bytes:
    with open(t.shard, "rb") as f:
        f.seek(t.file_offset)
        blob = f.read(t.nbytes)
    if len(blob) != t.nbytes:
        raise IOError(f"Short read for {t.name}: got {len(blob)}, expected {t.nbytes}")
    return blob


def bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}H", raw)
    return struct.pack(f"<{n}I", *(v << 16 for v in vals))


def load_as_f32_bytes(t: SfTensor) -> bytes:
    raw = read_sf_bytes(t)
    if t.dtype == "F32":
        return raw
    if t.dtype == "BF16":
        return bf16_bytes_to_f32_bytes(raw)
    raise ValueError(f"Cannot cast {t.name} dtype {t.dtype} to F32")


# ---------------------------------------------------------------------------
# Pattern parsing & params.json normalization
# ---------------------------------------------------------------------------
@dataclass
class NcBlock:
    block_idx: int
    mixer_sublayer: int
    mixer: str  # "gdp" | "dsa"
    ffn: str = "none"  # "none" | "dense" | "moe"
    ffn_sublayer: int = -1

    @property
    def ffn_weight_sublayer(self) -> int:
        return self.ffn_sublayer if self.ffn == "dense" else self.mixer_sublayer


def parse_pattern(pattern: str) -> list[NcBlock]:
    blocks: list[NcBlock] = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append(NcBlock(len(blocks), i, "gdp" if ch == "M" else "dsa"))
        elif ch in "-E":
            if not blocks or blocks[-1].ffn != "none":
                raise ValueError(f"Invalid hybrid_layer_pattern at {i}: {ch!r}")
            blocks[-1].ffn = "dense" if ch == "-" else "moe"
            blocks[-1].ffn_sublayer = i
        else:
            raise ValueError(f"Unknown pattern char {ch!r} at {i}")
    if not blocks:
        raise ValueError("Empty hybrid_layer_pattern")
    return blocks


def parse_params(params: dict[str, Any]) -> dict[str, Any]:
    dim = int(params["dim"])
    vocab_size = int(params["vocab_size"])
    pattern = str(params["hybrid_layer_pattern"])
    n_layers = int(params.get("n_layers", len(pattern)))
    if n_layers != len(pattern):
        raise ValueError(f"n_layers ({n_layers}) != len(hybrid_layer_pattern) ({len(pattern)})")

    rms_eps = float(params.get("rms_norm_eps", params.get("norm_eps", 1e-5)))
    clamp = float(params.get("squared_relu_tanh_clamp_scale", 16.0))
    hidden_dim = int(params.get("hidden_dim", 0))
    max_pos = int(params.get("max_position_embeddings", params.get("max_seq_len", 1048576)))

    res_sec = params.get("residual") or {}
    wr = res_sec.get("wide_residual") or params.get("wide_residual") or {}
    num_residuals = int(wr.get("num_residuals", params.get("num_residuals", 3)))
    ret = wr.get("retention") or {}
    max_forget = float(ret.get("max_forget", wr.get("max_forget", params.get("wide_residual_max_forget", 0.1))))

    gdp_raw = params.get("gdp") or {}
    gdp = {
        "n_qk_heads": int(gdp_raw.get("n_qk_heads", 0)),
        "n_v_heads": int(gdp_raw.get("n_v_heads", 0)),
        "qk_head_dim": int(gdp_raw.get("qk_head_dim", 128)),
        "v_head_dim": int(gdp_raw.get("v_head_dim", 64)),
        "conv_kernel_size": int(gdp_raw.get("conv_kernel_size", 4)),
        "num_householder": int(gdp_raw.get("num_householder", 3)),
    }

    dsa_raw = params.get("dsa") or {}
    dsa = {
        "n_heads": int(params.get("n_heads", dsa_raw.get("n_heads", 0))),
        "n_kv_heads": int(params.get("n_kv_heads", dsa_raw.get("n_kv_heads", 1))),
        "head_dim": int(params.get("head_dim", 256)),
        "index_n_heads": int(dsa_raw.get("index_n_heads", dsa_raw.get("n_heads", 4))),
        "index_head_dim": int(dsa_raw.get("index_head_dim", dsa_raw.get("head_dim", 128))),
        "index_topk": int(dsa_raw.get("index_topk", dsa_raw.get("topk", 2048))),
        "indexer_norm_eps": float(dsa_raw.get("indexer_norm_eps", dsa_raw.get("norm_eps", 1e-6))),
    }

    moe_raw = params.get("moe") or {}
    moe = {
        "num_experts": int(moe_raw.get("num_experts", 0)),
        "topk": int(moe_raw.get("num_experts_per_tok", moe_raw.get("topk", 0))),
        "routed_scale": float(moe_raw.get("routed_scale", 3.16)),
        "expert_hidden_dim": int(moe_raw.get("expert_hidden_dim", 0)),
        "expert_latent_dim": int(moe_raw.get("expert_latent_dim", 0)),
        "router_bias_space": str(moe_raw.get("router_bias_space", "score")),
    }

    mtp_raw = params.get("mtp") or {}
    mtp_depth = int(mtp_raw.get("depth", params.get("mtp_depth", 0)))

    return {
        "dim": dim,
        "vocab_size": vocab_size,
        "n_layers": n_layers,
        "hybrid_layer_pattern": pattern,
        "hidden_dim": hidden_dim,
        "max_position_embeddings": max_pos,
        "rms_norm_eps": rms_eps,
        "l2_eps": 1e-6,
        "squared_relu_tanh_clamp_scale": clamp,
        "num_residuals": num_residuals,
        "wide_residual_max_forget": max_forget,
        "gdp": gdp,
        "dsa": dsa,
        "moe": moe,
        "mtp_depth": mtp_depth,
    }


def is_skipped_tensor(name: str, include_mtp: bool) -> bool:
    if any(name.startswith(p) for p in VISION_PREFIXES):
        return True
    if ".qscale_" in name or name.endswith(".qscale_weight") or name.endswith(".qscale_act"):
        return True
    if not include_mtp and (name.startswith("mtp_") or name.startswith("mtp.")):
        return True
    return False


# ---------------------------------------------------------------------------
# Streaming bundle writer for huge (57 GiB+) `.dynamo` v2 files
# ---------------------------------------------------------------------------
@dataclass
class StreamSpec:
    name: str
    dtype: int
    quant_kind: int
    shape: tuple[int, ...]
    byte_length: int
    write_data: Callable[[Any], None]
    aux_bytes: int = 0
    write_aux: Optional[Callable[[Any], None]] = None
    group_size: int = 0
    scalar_scale: float = 1.0
    tensor_flags: int = df.TensorFlags.NONE


def _copy_sf_range(out_f: Any, t: SfTensor) -> None:
    with open(t.shard, "rb") as src:
        src.seek(t.file_offset)
        rem = t.nbytes
        while rem > 0:
            chunk = src.read(min(CHUNK_BYTES, rem))
            if not chunk:
                raise IOError(f"Unexpected EOF reading {t.name} from {t.shard}")
            out_f.write(chunk)
            rem -= len(chunk)


def _write_streaming_v2(
    output_path: Path,
    specs: Sequence[StreamSpec],
    *,
    json_meta: dict[str, Any],
    weight_tier: int,
    flags: int,
    source_sha256: bytes,
) -> dict[str, Any]:
    # Lay out wired slab (all NemoChonk weights live in wired slab; MTP starts on a 16 KiB boundary).
    descs: list[df.DynamoTensorDesc] = []
    data_offsets: list[int] = []
    aux_offsets: list[int] = []
    cursor = 0
    in_mtp = False
    for s in specs:
        if (s.tensor_flags & df.TensorFlags.MTP_MODULE) and not in_mtp:
            cursor = df.align_up(cursor, df.DYNAMO_PAGE_ALIGN)
            in_mtp = True
        doff = df.align_up(cursor, df.DYNAMO_TENSOR_ALIGN)
        cursor = doff + s.byte_length
        aoff = 0
        if s.aux_bytes > 0:
            aoff = df.align_up(cursor, df.DYNAMO_TENSOR_ALIGN)
            cursor = aoff + s.aux_bytes
        data_offsets.append(doff)
        aux_offsets.append(aoff)
        descs.append(
            df.DynamoTensorDesc(
                name=s.name,
                dtype=s.dtype,
                quant_kind=s.quant_kind,
                shape=s.shape,
                data_offset=doff,
                byte_length=s.byte_length,
                layout_flags=df.TensorLayoutFlags.ROW_MAJOR,
                group_size=s.group_size,
                aux_offset=aoff,
                aux_bytes=s.aux_bytes,
                scalar_scale=s.scalar_scale,
                tensor_flags=s.tensor_flags,
            )
        )

    wired_bytes = df.align_up(cursor, df.DYNAMO_PAGE_ALIGN)
    json_bytes = json.dumps(json_meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    table_offset = df.DYNAMO_HEADER_BYTES
    table_bytes = len(descs) * df.DYNAMO_TENSOR_DESC_BYTES
    json_offset = table_offset + table_bytes
    data_offset = df.align_up(json_offset + len(json_bytes), df.DYNAMO_PAGE_ALIGN)
    total_bytes = data_offset + wired_bytes

    fp_hasher = hashlib.blake2b(digest_size=32)
    fp_hasher.update(json_bytes)
    for d in descs:
        fp_hasher.update(d.pack(df.FORMAT_VERSION_V2))
    model_fp = fp_hasher.digest()

    hdr = df.DynamoHeader(
        format_version=df.FORMAT_VERSION_V2,
        weight_tier=weight_tier,
        draft_tier=0,
        model_family=int(df.ModelFamily.NEMOCHONK),
        flags=flags,
        num_tensors=len(descs),
        table_offset=table_offset,
        table_bytes=table_bytes,
        json_meta_offset=json_offset,
        json_meta_bytes=len(json_bytes),
        data_offset=data_offset,
        data_bytes=wired_bytes,
        total_file_bytes=total_bytes,
        model_fp=model_fp,
        source_sha256=source_sha256,
        dims=df.DynamoModelDims(),
        unwired_data_offset=0,
        unwired_data_bytes=0,
        tokenizer_kind=int(df.TokenizerKind.NEMOCHONK_TEKKEN),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    def pad_to(f: Any, target: int) -> None:
        pos = f.tell()
        if target < pos:
            raise AssertionError(f"Backward seek requested: pos={pos}, target={target}")
        rem = target - pos
        while rem > 0:
            n = min(rem, 1 << 20)
            f.write(b"\x00" * n)
            rem -= n

    try:
        with open(tmp_path, "wb") as out_f:
            out_f.write(hdr.pack())
            for d in descs:
                out_f.write(d.pack(df.FORMAT_VERSION_V2))
            out_f.write(json_bytes)
            pad_to(out_f, data_offset)
            for s, doff, aoff in zip(specs, data_offsets, aux_offsets):
                pad_to(out_f, data_offset + doff)
                before = out_f.tell()
                s.write_data(out_f)
                wrote = out_f.tell() - before
                if wrote != s.byte_length:
                    raise IOError(f"{s.name}: wrote {wrote} data bytes, expected {s.byte_length}")
                if s.aux_bytes > 0:
                    assert s.write_aux is not None
                    pad_to(out_f, data_offset + aoff)
                    abefore = out_f.tell()
                    s.write_aux(out_f)
                    awrote = out_f.tell() - abefore
                    if awrote != s.aux_bytes:
                        raise IOError(f"{s.name}: wrote {awrote} aux bytes, expected {s.aux_bytes}")
            pad_to(out_f, total_bytes)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "output": str(output_path),
        "num_tensors": len(descs),
        "wired_bytes": wired_bytes,
        "total_bytes": total_bytes,
        "has_mtp": bool(flags & NC_FLAG_HAS_MTP),
    }


def pack_nemochonk(
    src_dir: Path,
    output_path: Path,
    *,
    include_mtp: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    params_path = src_dir / "params.json"
    if not params_path.is_file():
        raise FileNotFoundError(f"Missing params.json in {src_dir}")
    params_raw = json.loads(params_path.read_text(encoding="utf-8"))
    dims = parse_params(params_raw)
    blocks = parse_pattern(dims["hybrid_layer_pattern"])
    sf_index = index_safetensors_dir(src_dir)

    has_mtp_in_ckpt = "mtp_norm_e.weight" in sf_index and "mtp_linear.weight" in sf_index
    emit_mtp = bool(include_mtp and has_mtp_in_ckpt)
    if emit_mtp and dims["mtp_depth"] == 0:
        dims["mtp_depth"] = 3
    dims["has_mtp"] = emit_mtp
    if not emit_mtp:
        dims["mtp_depth"] = 0

    # Infer shared_hidden_dim from the first MoE layer's shared_experts.w1.weight.
    shared_hidden = dims["moe"]["expert_hidden_dim"]
    for b in blocks:
        if b.ffn == "moe":
            k = f"layers.{b.mixer_sublayer}.shared_experts.w1.weight"
            if k in sf_index:
                shared_hidden = int(sf_index[k].shape[0])
                break
    dims["moe"]["shared_hidden_dim"] = shared_hidden

    claimed: set[str] = set()
    specs: list[StreamSpec] = []

    def add_bf16(name: str, expected_shape: tuple[int, ...], flags: int = df.TensorFlags.NONE) -> None:
        if name not in sf_index:
            raise KeyError(f"Missing required BF16 tensor: {name}")
        t = sf_index[name]
        if t.dtype != "BF16":
            raise ValueError(f"{name}: expected BF16, got {t.dtype}")
        if t.shape != expected_shape:
            raise ValueError(f"{name}: shape {t.shape} != expected {expected_shape}")
        claimed.add(name)
        specs.append(
            StreamSpec(
                name=name,
                dtype=int(df.DTypeId.BF16),
                quant_kind=int(df.QuantKind.NONE),
                shape=t.shape,
                byte_length=t.nbytes,
                write_data=lambda f, _t=t: _copy_sf_range(f, _t),
                tensor_flags=flags,
            )
        )

    def add_f32_cast(name: str, expected_shape: tuple[int, ...], flags: int = df.TensorFlags.NONE) -> None:
        if name not in sf_index:
            raise KeyError(f"Missing required F32/BF16 tensor: {name}")
        t = sf_index[name]
        if t.shape != expected_shape:
            raise ValueError(f"{name}: shape {t.shape} != expected {expected_shape}")
        blob = load_as_f32_bytes(t)
        claimed.add(name)
        specs.append(
            StreamSpec(
                name=name,
                dtype=int(df.DTypeId.F32),
                quant_kind=int(df.QuantKind.NONE),
                shape=t.shape,
                byte_length=len(blob),
                write_data=lambda f, _b=blob: f.write(_b),
                tensor_flags=flags,
            )
        )

    def add_mxfp4_experts(prefix: str, which: str, E: int, N: int, K: int, flags: int = df.TensorFlags.NONE) -> None:
        assert K % MXFP4_BLOCK == 0
        w_list: list[SfTensor] = []
        s_list: list[SfTensor] = []
        exp_w_shape = (N, K // 2)
        exp_s_shape = (N, K // MXFP4_BLOCK)
        for e in range(E):
            wn = f"{prefix}.experts.{e}.{which}.weight"
            sn = f"{prefix}.experts.{e}.{which}.weight_scale"
            if wn not in sf_index or sn not in sf_index:
                raise KeyError(f"Missing MXFP4 expert tensor: {wn} / {sn}")
            wt = sf_index[wn]
            st = sf_index[sn]
            if wt.dtype != "U8" or st.dtype != "U8":
                raise ValueError(f"{wn}/{sn}: expected U8, got {wt.dtype}/{st.dtype}")
            if wt.shape != exp_w_shape or st.shape != exp_s_shape:
                raise ValueError(f"{wn}/{sn}: shapes {wt.shape}/{st.shape} != {exp_w_shape}/{exp_s_shape}")
            claimed.add(wn)
            claimed.add(sn)
            w_list.append(wt)
            s_list.append(st)

        def _write_list(f: Any, lst: list[SfTensor]) -> None:
            # Group reads by shard so OS sequential readahead stays fast.
            for t in lst:
                _copy_sf_range(f, t)

        specs.append(
            StreamSpec(
                name=f"{prefix}.experts.{which}",
                dtype=int(df.DTypeId.FP4_E2M1_PACKED),
                quant_kind=int(df.QuantKind.MXFP4_G32),
                shape=(E, N, K),
                byte_length=E * N * (K // 2),
                write_data=lambda f, _l=w_list: _write_list(f, _l),
                aux_bytes=E * N * (K // MXFP4_BLOCK),
                write_aux=lambda f, _l=s_list: _write_list(f, _l),
                group_size=MXFP4_BLOCK,
                tensor_flags=flags,
            )
        )

    D = dims["dim"]
    V = dims["vocab_size"]
    R = dims["num_residuals"]
    H = dims["hidden_dim"]
    gdp = dims["gdp"]
    dsa = dims["dsa"]
    moe = dims["moe"]

    # Global tensors
    add_bf16("tok_embeddings.weight", (V, D))
    add_bf16("output.weight", (V, D))
    add_bf16("norm.weight", (D,))
    add_f32_cast("wide_residual_readout.read_logit", (R,))

    def add_dsa_and_indexer(prefix: str, flags: int = df.TensorFlags.NONE) -> None:
        Q = dsa["n_heads"] * dsa["head_dim"]
        KV = dsa["n_kv_heads"] * dsa["head_dim"]
        IH = dsa["index_n_heads"]
        IHD = dsa["index_head_dim"]
        add_bf16(f"{prefix}.attention.wq.weight", (Q, D), flags)
        add_bf16(f"{prefix}.attention.wk.weight", (KV, D), flags)
        add_bf16(f"{prefix}.attention.wv.weight", (KV, D), flags)
        add_bf16(f"{prefix}.attention.wo.weight", (D, Q), flags)
        add_bf16(f"{prefix}.attention.indexer.q_input_norm.weight", (D,), flags)
        add_bf16(f"{prefix}.attention.indexer.q_input_norm.bias", (D,), flags)
        add_bf16(f"{prefix}.attention.indexer.wq_b.weight", (IH * IHD, D), flags)
        add_bf16(f"{prefix}.attention.indexer.wk.weight", (IHD, D), flags)
        add_bf16(f"{prefix}.attention.indexer.k_norm.weight", (IHD,), flags)
        add_bf16(f"{prefix}.attention.indexer.k_norm.bias", (IHD,), flags)
        add_bf16(f"{prefix}.attention.indexer.weights_proj.weight", (IH, D), flags)

    def add_shortcut_moe(prefix: str, has_wide_conn: bool, flags: int = df.TensorFlags.NONE) -> None:
        E = moe["num_experts"]
        I = moe["expert_hidden_dim"]
        L = moe["expert_latent_dim"]
        S = moe["shared_hidden_dim"]
        if has_wide_conn:
            add_f32_cast(f"{prefix}.shortcut_moe_reader.read_logit", (R,), flags)
        add_bf16(f"{prefix}.shortcut_moe_pre_norm.weight", (D,), flags)
        add_bf16(f"{prefix}.gate.weight", (E, D), flags)
        add_f32_cast(f"{prefix}.router_biases", (E,), flags)
        add_bf16(f"{prefix}.routed_expert_down_proj.weight", (L, D), flags)
        add_bf16(f"{prefix}.routed_expert_norm.weight", (L,), flags)
        add_bf16(f"{prefix}.routed_expert_up_proj.weight", (D, L), flags)
        add_mxfp4_experts(prefix, "w1", E, I, L, flags)
        add_mxfp4_experts(prefix, "w2", E, L, I, flags)
        add_bf16(f"{prefix}.shared_experts.w1.weight", (S, D), flags)
        add_bf16(f"{prefix}.shared_experts.w2.weight", (D, S), flags)

    # Trunk blocks
    for b in blocks:
        mp = f"layers.{b.mixer_sublayer}"
        add_f32_cast(f"{mp}.attention_connection.reader.read_logit", (R,))
        add_f32_cast(f"{mp}.attention_connection.writer.write_logit", (R,))
        add_f32_cast(f"{mp}.attention_connection.writer.discount.retention_logit", (R,))
        add_bf16(f"{mp}.attention_norm.weight", (D,))
        if b.mixer == "gdp":
            NH = gdp["n_v_heads"]
            HR = gdp["num_householder"]
            K = gdp["conv_kernel_size"]
            QD = NH * gdp["qk_head_dim"]
            KD = HR * QD
            VD = HR * NH * gdp["v_head_dim"]
            OD = NH * gdp["v_head_dim"]
            add_bf16(f"{mp}.attention.wq.weight", (QD, D))
            add_bf16(f"{mp}.attention.wk.weight", (KD, D))
            add_bf16(f"{mp}.attention.wv.weight", (VD, D))
            add_bf16(f"{mp}.attention.wo_gate.weight", (OD, D))
            add_bf16(f"{mp}.attention.w_decay.weight", (NH, D))
            add_bf16(f"{mp}.attention.w_beta.weight", (NH * HR, D))
            add_bf16(f"{mp}.attention.q_conv1d.weight", (QD, K))
            add_bf16(f"{mp}.attention.k_conv1d.weight", (KD, K))
            add_bf16(f"{mp}.attention.v_conv1d.weight", (VD, K))
            add_f32_cast(f"{mp}.attention.decay.A_log", (NH,))
            add_f32_cast(f"{mp}.attention.decay.dt_bias", (NH,))
            on_name = f"{mp}.attention.o_norm.weight"
            on_shape = sf_index[on_name].shape if on_name in sf_index else (OD,)
            if on_shape not in ((OD,), (gdp["v_head_dim"],)):
                raise ValueError(f"{on_name}: unexpected shape {on_shape}")
            add_bf16(on_name, on_shape)
            add_bf16(f"{mp}.attention.wo.weight", (D, OD))
        else:
            add_dsa_and_indexer(mp)

        if b.ffn != "none":
            fp = f"layers.{b.ffn_weight_sublayer}"
            add_f32_cast(f"{fp}.ffn_connection.reader.read_logit", (R,))
            add_f32_cast(f"{fp}.ffn_connection.writer.write_logit", (R,))
            add_f32_cast(f"{fp}.ffn_connection.writer.discount.retention_logit", (R,))
            add_bf16(f"{fp}.ffn_norm.weight", (D,))
            if b.ffn == "dense":
                add_bf16(f"{fp}.ffn.ffn.w1.weight", (H, D))
                add_bf16(f"{fp}.ffn.ffn.w2.weight", (D, H))
            else:
                add_shortcut_moe(fp, has_wide_conn=True)

    # Built-in MTP (placed at the end with TensorFlags.MTP_MODULE on a 16 KiB boundary)
    if emit_mtp:
        mf = df.TensorFlags.MTP_MODULE
        add_bf16("mtp_norm_e.weight", (D,), mf)
        add_bf16("mtp_norm_h.weight", (D,), mf)
        add_bf16("mtp_norm.weight", (D,), mf)
        add_bf16("mtp_linear.weight", (D, 2 * D), mf)
        add_bf16("mtp_layers.0.attention_norm.weight", (D,), mf)
        add_bf16("mtp_layers.0.ffn_norm.weight", (D,), mf)
        add_dsa_and_indexer("mtp_layers.0", mf)
        add_shortcut_moe("mtp_layers.0", has_wide_conn=False, flags=mf)

    unclaimed = sorted(
        n for n in sf_index if n not in claimed and not is_skipped_tensor(n, include_mtp=emit_mtp)
    )
    if strict and unclaimed:
        preview = ", ".join(unclaimed[:8])
        raise ValueError(f"Unclaimed checkpoint tensors ({len(unclaimed)}): {preview}")

    # Resolve EOS / stop ids from tekken.json if present.
    eos_id = 2
    stop_ids = [2]
    tekken_path = src_dir / "tekken.json"
    if tekken_path.is_file():
        tk = json.loads(tekken_path.read_text(encoding="utf-8"))
        for sp in tk.get("special_tokens", []):
            if sp.get("token_str") == "</s>":
                eos_id = int(sp["rank"])
                stop_ids = [eos_id]
                break

    json_meta = {
        "schema": BUNDLE_JSON_SCHEMA,
        "family": FAMILY_NAME,
        "family_config_version": FAMILY_CONFIG_VERSION,
        "tokenizer": {
            "kind": TOKENIZER_KIND_NAME,
            "eos_id": eos_id,
            "stop_ids": stop_ids,
        },
        "dims": dims,
    }

    src_hash = hashlib.sha256(params_path.read_bytes()).digest()
    flags = NC_FLAG_HAS_MTP if emit_mtp else 0
    stats = _write_streaming_v2(
        output_path,
        specs,
        json_meta=json_meta,
        weight_tier=WEIGHT_TIER_BF16_MXFP4,
        flags=flags,
        source_sha256=src_hash,
    )
    stats["claimed_source_tensors"] = len(claimed)
    stats["skipped_source_tensors"] = len(sf_index) - len(claimed) - len(unclaimed)
    stats["unclaimed_source_tensors"] = len(unclaimed)
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack NemoChonk safetensors checkpoint into a .dynamo v2 bundle")
    ap.add_argument("src_dir", type=Path, help="Directory with params.json + *.safetensors")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .dynamo file path")
    ap.add_argument("--no-mtp", action="store_true", help="Exclude built-in MTP tensors")
    ap.add_argument("--non-strict", action="store_true", help="Ignore unclaimed tensors instead of failing")
    args = ap.parse_args(argv)

    stats = pack_nemochonk(
        args.src_dir,
        args.output,
        include_mtp=not args.no_mtp,
        strict=not args.non_strict,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Packer for Qwen4 NAX-Draft-16 `.dynamo` v2 drafter bundles (spec §4.5-§4.6)."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Mapping

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.common import dynamo_format as df  # noqa: E402
from tools.train.nax_draft16.model import NaxDraft16Spec, nd16_seed_indices  # noqa: E402
from tools.train.nax_draft16.qat import pack_bf16_np, quantize_wht_int4_g128  # noqa: E402

QW4_FLAG_DRAFTER_BUNDLE = 1 << 5
QWEN4_CHAT_SPECIALS = tuple(range(248044, 248077))  # 33 specials (§4.5)


def build_shortlist_lut(
    freq_counts: np.ndarray,
    shortlist_size: int,
    *,
    specials: tuple[int, ...] | list[int] = QWEN4_CHAT_SPECIALS,
) -> np.ndarray:
    """Build deterministic U32 [shortlist_size] LUT (frequency-ranked, guaranteed to contain valid `specials`)."""
    counts = np.asarray(freq_counts, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError(f"freq_counts must be 1D, got {counts.shape}")
    vocab = counts.shape[0]
    if shortlist_size > vocab:
        raise ValueError(f"shortlist_size={shortlist_size} > vocab={vocab}")

    forced = [int(s) for s in specials if 0 <= int(s) < vocab]
    forced = sorted(set(forced))
    if len(forced) > shortlist_size:
        raise ValueError(f"{len(forced)} specials exceed shortlist_size={shortlist_size}")

    forced_set = set(forced)
    others = [i for i in range(vocab) if i not in forced_set]
    # Descending count, ascending id tie-break
    others.sort(key=lambda idx: (-int(counts[idx]), idx))
    chosen = forced + others[: shortlist_size - len(forced)]
    chosen.sort()
    return np.asarray(chosen, dtype=np.uint32)


def pack_nax_draft16_bundle(
    output_path: str | Path,
    spec: NaxDraft16Spec,
    raw_weights_f32: Mapping[str, np.ndarray],
    shortlist_lut: np.ndarray,
    *,
    sign_seed_base: int = 0x5157344E44313600,
    scale_dtype: str = "f16",
    rotate: bool = True,
    scales_override: Mapping[str, np.ndarray] | None = None,
    litetree_weights: Mapping[str, np.ndarray] | None = None,
    litetree_meta: Mapping[str, object] | None = None,
    carry_topk: int | None = None,
    carry_beta: float | None = None,
) -> tuple[df.DynamoHeader, dict[str, dict[str, object]]]:
    """Quantize linear layers to WHT-INT4-g128 and write a `.dynamo` v2 NAX-Draft-16 drafter bundle.

    Returns `(header, q_ref_map)` where `q_ref_map[name]` holds the dequantized reference weights for G0 parity.
    """
    lut = np.asarray(shortlist_lut, dtype=np.uint32)
    if lut.shape != (spec.shortlist_size,):
        raise ValueError(f"shortlist_lut must have shape ({spec.shortlist_size},), got {lut.shape}")

    tensors: list[df.TensorInput] = []
    q_ref: dict[str, dict[str, object]] = {}

    def add_bf16(name: str, expected_shape: tuple[int, ...]) -> None:
        w = np.asarray(raw_weights_f32[name], dtype=np.float32)
        if w.shape != expected_shape:
            raise ValueError(f"{name}: expected {expected_shape}, got {w.shape}")
        tensors.append(
            df.TensorInput(
                name=name,
                dtype=int(df.DTypeId.BF16),
                quant_kind=int(df.QuantKind.NONE),
                shape=expected_shape,
                data=pack_bf16_np(w),
            )
        )

    def add_q4(name: str, expected_shape: tuple[int, int], idx_seed: int) -> None:
        w = np.asarray(raw_weights_f32[name], dtype=np.float32)
        if w.shape != expected_shape:
            raise ValueError(f"{name}: expected {expected_shape}, got {w.shape}")
        seed = (sign_seed_base + idx_seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        s_ov = scales_override.get(name) if scales_override is not None else None
        q_bytes, s_bytes, meta, w_dequant = quantize_wht_int4_g128(
            w, sign_seed=seed, sign_mode=2, scale_dtype=scale_dtype, rotate=rotate, scale_override=s_ov
        )
        tensors.append(
            df.TensorInput(
                name=name,
                dtype=int(df.DTypeId.I4_PACKED),
                quant_kind=int(df.QuantKind.DynamoQ_WHT_Int4),
                shape=expected_shape,
                data=q_bytes,
                aux=s_bytes,
                layout_flags=df.TensorLayoutFlags.NAX_NATIVE_PACKED | df.TensorLayoutFlags.TRANSPOSED,
                group_size=128,
                reserved=meta,
            )
        )
        q_ref[name] = {
            "w_dequant": w_dequant,
            "sign_seed": seed,
            "sign_mode": 2,
            "rotate": rotate,
        }

    H, I = spec.hidden, spec.inter
    qd, kvd = spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim
    plan = nd16_seed_indices(spec)  # shared with `torch_model.NaxDraft16TorchModel`
    add_q4("fc.weight", (H, spec.fusion_in), plan["fc"])
    add_bf16("hidden_norm.weight", (H,))
    for l in range(spec.layers):
        p = f"layers.{l}."
        add_bf16(p + "input_layernorm.weight", (H,))
        qkv_seed = plan[f"{l}.qkv"]
        add_q4(p + "self_attn.q_proj.weight", (qd, H), qkv_seed)
        add_q4(p + "self_attn.k_proj.weight", (kvd, H), qkv_seed)
        add_q4(p + "self_attn.v_proj.weight", (kvd, H), qkv_seed)
        add_q4(p + "self_attn.o_proj.weight", (H, qd), plan[f"{l}.o"])
        add_bf16(p + "self_attn.q_norm.weight", (spec.head_dim,))
        add_bf16(p + "self_attn.k_norm.weight", (spec.head_dim,))
        add_bf16(p + "post_attention_layernorm.weight", (H,))
        gu_seed = plan[f"{l}.gu"]
        add_q4(p + "mlp.gate_proj.weight", (I, H), gu_seed)
        add_q4(p + "mlp.up_proj.weight", (I, H), gu_seed)
        add_q4(p + "mlp.down_proj.weight", (H, I), plan[f"{l}.down"])
        if spec.has_dyn_conv:
            add_bf16(p + "attention_conv.base_kernel", (4 * H,))  # flat [branch][tap][ch]
            add_q4(p + "attention_conv.kernel_projection.weight", (spec.conv_kp_dim, H), plan[f"{l}.attn_kp"])
            add_bf16(p + "mlp_conv.base_kernel", (4 * H,))
            add_q4(p + "mlp_conv.kernel_projection.weight", (spec.conv_kp_dim, H), plan[f"{l}.mlp_kp"])
    add_bf16("norm.weight", (H,))
    add_q4("shortlist_head.weight", (spec.shortlist_size, H), plan["head"])
    tensors.append(
        df.TensorInput(
            name="shortlist_lut",
            dtype=int(df.DTypeId.U32),
            quant_kind=int(df.QuantKind.NONE),
            shape=(spec.shortlist_size,),
            data=np.ascontiguousarray(lut).tobytes(),
        )
    )

    # SoloSpec (Phase T) extras: appended AFTER `shortlist_lut`, only when requested (bundles without them are byte-identical).
    # LiteTree tensors are dense F32 (the C++ loader also accepts BF16), in the caller's (canonical C++ index) order, named
    # `litetree.<name>`; `litetree_meta` is the `/litetree/` JSON object (`tools.train.solospec.litetree.litetree_json`).
    lt_names: list[str] = []
    if litetree_weights:
        if not litetree_meta:
            raise ValueError("litetree_weights requires litetree_meta (the /litetree/ JSON object)")
        missing = [k for k in ("d_embed", "max_depth", "K", "r", "m_h", "mlp_hid") if k not in litetree_meta]
        if missing:
            raise ValueError(f"litetree_meta missing keys {missing}")
        if int(litetree_meta["K"]) != 16:  # C++: /litetree/K must equal QW4_ND16_TOPK
            raise ValueError(f"/litetree/K={litetree_meta['K']} must equal 16")
        if int(litetree_meta["d_embed"]) != spec.hidden:
            raise ValueError(f"/litetree/d_embed={litetree_meta['d_embed']} must equal drafter hidden={spec.hidden}")
        for raw_name in litetree_weights:
            name = raw_name if raw_name.startswith("litetree.") else "litetree." + raw_name
            w = np.asarray(litetree_weights[raw_name], dtype=np.float32)
            tensors.append(
                df.TensorInput(
                    name=name,
                    dtype=int(df.DTypeId.F32),
                    quant_kind=int(df.QuantKind.NONE),
                    shape=tuple(int(x) for x in w.shape),
                    data=np.ascontiguousarray(w, dtype="<f4").tobytes(),
                )
            )
            lt_names.append(name)

    meta_json = {
        "schema": "dynamo.bundle/v2",
        "family": "qwen4",
        "family_config_version": 1,
        "tokenizer": {"kind": "qwen4_hf_tokenizer_json"},
        "drafter": {
            "kind": "nax-draft-16",
            "target_config_sha256": spec.target_config_sha256,
            "taps": list(spec.tap_layers),
            "tap_mode": "attn_next",
            "pre_mixer": bool(spec.pre_mixer),
            "pre_mixer_streams": int(spec.pre_mixer_streams),
            "target_hidden": int(spec.target_hidden),
            "layers": int(spec.layers),
            "hidden": int(spec.hidden),
            "heads": int(spec.heads),
            "kv_heads": int(spec.kv_heads),
            "head_dim": int(spec.head_dim),
            "inter": int(spec.inter),
            "sliding_window": int(spec.sliding_window),
            "rope_theta": float(spec.rope_theta),
            "rms_eps": float(spec.rms_eps),
            "block": int(spec.block_size),
            "shortlist": int(spec.shortlist_size),
            "mask_token_id": int(spec.mask_token_id),
        },
    }
    if spec.is_v2:  # v1 bundles stay byte-identical: the DFlash2-NAX fields are emitted only for v2 specs
        meta_json["drafter"].update(
            {
                "direct_kv_ingest": bool(spec.direct_kv_ingest),
                "use_group_rms": bool(spec.use_group_rms),
                "has_dyn_conv": bool(spec.has_dyn_conv),
                "conv_group_size": int(spec.conv_group_size),
                "conv_kp_dim": int(spec.conv_kp_dim),
                "output_row_offset": int(spec.output_row_offset),
            }
        )

    if carry_topk is not None:
        if not 0 <= int(carry_topk) <= 8:  # C++: QW4_ND16_CARRY_MAX
            raise ValueError(f"carry_topk={carry_topk} must be in [0, 8]")
        meta_json["drafter"]["carry_topk"] = int(carry_topk)
    if carry_beta is not None:
        if not 0.0 <= float(carry_beta) <= 1.0:  # C++: carry_beta in [0, 1]
            raise ValueError(f"carry_beta={carry_beta} must be in [0, 1]")
        meta_json["drafter"]["carry_beta"] = float(carry_beta)
    if lt_names:
        meta_json["litetree"] = dict(litetree_meta)  # type: ignore[arg-type]

    h_obj = hashlib.blake2b(digest_size=32)
    h_obj.update(b"dynamo.nax_draft16.model_fp")
    for t in tensors:
        h_obj.update(t.name.encode("utf-8"))
        h_obj.update(t.data[:64])

    header = df.write_v2_bundle(
        output_path,
        tensors,
        model_family=int(df.ModelFamily.QWEN4),
        tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON),
        weight_tier=2,  # WeightTier::DynamoQ
        flags=QW4_FLAG_DRAFTER_BUNDLE,
        dims=None,
        metadata_json=meta_json,
        model_fp=h_obj.digest(),
    )
    return header, q_ref


def make_synthetic_weights(spec: NaxDraft16Spec, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Generate deterministic small-variance test weights matching `spec`."""
    H, I = spec.hidden, spec.inter
    qd, kvd = spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim
    w: dict[str, np.ndarray] = {}

    def mat(r: int, c: int, std: float = 0.04) -> np.ndarray:
        return (rng.standard_normal((r, c)).astype(np.float32)) * std

    def ones(n: int) -> np.ndarray:
        return (0.9 + 0.2 * rng.random(n)).astype(np.float32)

    w["fc.weight"] = mat(H, spec.fusion_in, 0.02)
    w["hidden_norm.weight"] = ones(H)
    for l in range(spec.layers):
        p = f"layers.{l}."
        w[p + "input_layernorm.weight"] = ones(H)
        w[p + "self_attn.q_proj.weight"] = mat(qd, H)
        w[p + "self_attn.k_proj.weight"] = mat(kvd, H)
        w[p + "self_attn.v_proj.weight"] = mat(kvd, H)
        w[p + "self_attn.o_proj.weight"] = mat(H, qd)
        w[p + "self_attn.q_norm.weight"] = ones(spec.head_dim)
        w[p + "self_attn.k_norm.weight"] = ones(spec.head_dim)
        w[p + "post_attention_layernorm.weight"] = ones(H)
        w[p + "mlp.gate_proj.weight"] = mat(I, H)
        w[p + "mlp.up_proj.weight"] = mat(I, H)
        w[p + "mlp.down_proj.weight"] = mat(H, I)
        if spec.has_dyn_conv:
            # Identity-like base kernel ([branch][tap][ch]: cur=1, prev~0) so the conv stays well-conditioned.
            for tag in ("attention_conv", "mlp_conv"):
                base = np.zeros((4, H), dtype=np.float32)
                base[0] = base[2] = 1.0 + 0.05 * (rng.random(H).astype(np.float32) - 0.5)
                base[1] = base[3] = 0.05 * (rng.random(H).astype(np.float32) - 0.5)
                w[p + f"{tag}.base_kernel"] = base.reshape(-1)
                w[p + f"{tag}.kernel_projection.weight"] = mat(spec.conv_kp_dim, H, 0.01)
    w["norm.weight"] = ones(H)
    w["shortlist_head.weight"] = mat(spec.shortlist_size, H, 0.05)
    return w


def pack_from_checkpoint(
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    litetree_path: str | Path | None = None,
    carry_topk: int | None = None,
    carry_beta: float | None = None,
):
    """Pack a `train.py` checkpoint (`ckpt_best.pt` / `ckpt_last.pt`) into a `.dynamo` v2 drafter bundle."""
    import torch

    from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if ck.get("format") != "nax_draft16_ckpt_v1":
        raise ValueError(f"{ckpt_path}: not a nax_draft16 checkpoint (format={ck.get('format')!r})")
    sd = dict(ck["spec"])
    sd["tap_layers"] = tuple(int(x) for x in sd["tap_layers"])
    spec = NaxDraft16Spec(**sd)
    model = NaxDraft16TorchModel(spec)
    model.load_state_dict(ck["model"])
    raw, scales = model.export_for_pack()
    lut = np.asarray(ck["shortlist_lut"].numpy(), dtype=np.uint32)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    lt_w = lt_meta = None
    if litetree_path is not None:
        from tools.train.solospec.litetree import import_litetree_full, litetree_bundle_tensors, litetree_json

        lt_raw, lt_cfg, lt_pol = import_litetree_full(litetree_path)
        lt_w, lt_meta = litetree_bundle_tensors(lt_raw, lt_cfg), litetree_json(lt_cfg, lt_pol)
    return pack_nax_draft16_bundle(
        out_path, spec, raw, lut, scales_override=scales if bool(ck["qat_initialized"]) else None,
        litetree_weights=lt_w, litetree_meta=lt_meta, carry_topk=carry_topk, carry_beta=carry_beta,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Qwen4 NAX-Draft-16 `.dynamo` v2 bundle")
    ap.add_argument("--out", required=True, help="Output `.dynamo` file path")
    ap.add_argument("--synthetic-tiny", action="store_true", help="Emit a synthetic tiny bundle for testing")
    ap.add_argument("--ckpt", type=str, default="", help="Pack a train.py checkpoint (ckpt_best.pt / ckpt_last.pt)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--litetree", type=str, default="", help="LiteTree `.safetensors` to embed (`litetree.*` tensors)")
    ap.add_argument("--carry-topk", type=int, default=None, help="Prediction Carry top-k (<= 8 recommended)")
    ap.add_argument("--carry-beta", type=float, default=None, help="Prediction Carry blend beta")
    args = ap.parse_args()
    if args.ckpt:
        hdr, _ = pack_from_checkpoint(
            args.ckpt, args.out, litetree_path=args.litetree or None, carry_topk=args.carry_topk, carry_beta=args.carry_beta
        )
        print(f"Packed {args.ckpt} -> {args.out} ({int(hdr.total_file_bytes)} bytes)")
        return
    if not args.synthetic_tiny:
        raise SystemExit("Pass --ckpt <ckpt.pt> or --synthetic-tiny")

    spec = NaxDraft16Spec(
        layers=2,
        hidden=256,
        heads=2,
        kv_heads=1,
        head_dim=128,
        inter=256,
        block_size=16,
        shortlist_size=256,
        sliding_window=512,
        tap_layers=(0, 1),
        pre_mixer=True,
        pre_mixer_streams=2,
        target_hidden=128,
    )
    rng = np.random.default_rng(args.seed)
    w = make_synthetic_weights(spec, rng)
    lut = np.arange(spec.shortlist_size, dtype=np.uint32)
    pack_nax_draft16_bundle(args.out, spec, w, lut)
    print(f"Wrote synthetic NAX-Draft-16 bundle to {args.out}")


if __name__ == "__main__":
    main()

"""Unit & property tests for tools/packers/nemochonk/pack_nemochonk.py."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from tools.common import dynamo_format as df
from tools.packers.nemochonk import pack_nemochonk as pnc


def _write_sf(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, object] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    off = 0
    for name in sorted(tensors):
        dt, shape, data = tensors[name]
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    hj = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def _bf16_zeros(n: int) -> bytes:
    return b"\x00\x00" * n


def _bf16_val(val_f32: float, n: int) -> bytes:
    u32 = struct.unpack("<I", struct.pack("<f", val_f32))[0]
    bf = (u32 >> 16) & 0xFFFF
    return struct.pack(f"<{n}H", *([bf] * n))


def _make_synthetic_ckpt(root: Path, *, with_mtp: bool = True, add_vision_and_qscale: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    dim = 64
    hidden = 128
    vocab = 64
    nh = 2
    hr = 3
    dk = 128
    dv = 64
    conv_k = 4
    dsa_h = 2
    dsa_hd = 128
    ih = 2
    ihd = 64
    E = 4
    I = 64
    L = 32
    S = 64
    R = 3

    params = {
        "dim": dim,
        "vocab_size": vocab,
        "n_layers": 4,
        "hybrid_layer_pattern": "M-*E",
        "hidden_dim": hidden,
        "n_heads": dsa_h,
        "n_kv_heads": 1,
        "head_dim": dsa_hd,
        "norm_eps": 1e-5,
        "squared_relu_tanh_clamp_scale": 16.0,
        "residual": {"wide_residual": {"num_residuals": R, "retention": {"max_forget": 0.1}}},
        "gdp": {
            "n_qk_heads": nh,
            "n_v_heads": nh,
            "qk_head_dim": dk,
            "v_head_dim": dv,
            "conv_kernel_size": conv_k,
            "num_householder": hr,
        },
        "dsa": {"n_heads": ih, "head_dim": ihd, "topk": 8, "norm_eps": 1e-6},
        "moe": {
            "num_experts": E,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": I,
            "expert_latent_dim": L,
            "router_bias_space": "score",
        },
        "mtp": {"n_layers": 1, "depth": 3},
    }
    (root / "params.json").write_text(json.dumps(params), encoding="utf-8")

    t: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    t["tok_embeddings.weight"] = ("BF16", (vocab, dim), _bf16_zeros(vocab * dim))
    t["output.weight"] = ("BF16", (vocab, dim), _bf16_zeros(vocab * dim))
    t["norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
    t["wide_residual_readout.read_logit"] = ("BF16", (R,), _bf16_val(0.5, R))

    # Block 0: GDP (sublayer 0) + Dense FFN (sublayer 1)
    qd = nh * dk
    kd = hr * qd
    vd = hr * nh * dv
    od = nh * dv
    t["layers.0.attention_connection.reader.read_logit"] = ("BF16", (R,), _bf16_val(0.25, R))
    t["layers.0.attention_connection.writer.write_logit"] = ("BF16", (R,), _bf16_val(0.5, R))
    t["layers.0.attention_connection.writer.discount.retention_logit"] = ("BF16", (R,), _bf16_val(1.0, R))
    t["layers.0.attention_norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
    t["layers.0.attention.wq.weight"] = ("BF16", (qd, dim), _bf16_zeros(qd * dim))
    t["layers.0.attention.wk.weight"] = ("BF16", (kd, dim), _bf16_zeros(kd * dim))
    t["layers.0.attention.wv.weight"] = ("BF16", (vd, dim), _bf16_zeros(vd * dim))
    t["layers.0.attention.wo_gate.weight"] = ("BF16", (od, dim), _bf16_zeros(od * dim))
    t["layers.0.attention.w_decay.weight"] = ("BF16", (nh, dim), _bf16_zeros(nh * dim))
    t["layers.0.attention.w_beta.weight"] = ("BF16", (nh * hr, dim), _bf16_zeros(nh * hr * dim))
    t["layers.0.attention.q_conv1d.weight"] = ("BF16", (qd, conv_k), _bf16_zeros(qd * conv_k))
    t["layers.0.attention.k_conv1d.weight"] = ("BF16", (kd, conv_k), _bf16_zeros(kd * conv_k))
    t["layers.0.attention.v_conv1d.weight"] = ("BF16", (vd, conv_k), _bf16_zeros(vd * conv_k))
    t["layers.0.attention.decay.A_log"] = ("BF16", (nh,), _bf16_val(-1.0, nh))
    t["layers.0.attention.decay.dt_bias"] = ("BF16", (nh,), _bf16_val(0.5, nh))
    t["layers.0.attention.o_norm.weight"] = ("BF16", (od,), _bf16_val(1.0, od))
    t["layers.0.attention.wo.weight"] = ("BF16", (dim, od), _bf16_zeros(dim * od))

    t["layers.1.ffn_connection.reader.read_logit"] = ("BF16", (R,), _bf16_val(0.25, R))
    t["layers.1.ffn_connection.writer.write_logit"] = ("BF16", (R,), _bf16_val(0.5, R))
    t["layers.1.ffn_connection.writer.discount.retention_logit"] = ("BF16", (R,), _bf16_val(1.0, R))
    t["layers.1.ffn_norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
    t["layers.1.ffn.ffn.w1.weight"] = ("BF16", (hidden, dim), _bf16_zeros(hidden * dim))
    t["layers.1.ffn.ffn.w2.weight"] = ("BF16", (dim, hidden), _bf16_zeros(dim * hidden))

    def _add_dsa_moe(prefix: str, with_wr: bool) -> None:
        if with_wr:
            t[f"{prefix}.attention_connection.reader.read_logit"] = ("BF16", (R,), _bf16_val(0.25, R))
            t[f"{prefix}.attention_connection.writer.write_logit"] = ("BF16", (R,), _bf16_val(0.5, R))
            t[f"{prefix}.attention_connection.writer.discount.retention_logit"] = ("BF16", (R,), _bf16_val(1.0, R))
            t[f"{prefix}.ffn_connection.reader.read_logit"] = ("BF16", (R,), _bf16_val(0.25, R))
            t[f"{prefix}.ffn_connection.writer.write_logit"] = ("BF16", (R,), _bf16_val(0.5, R))
            t[f"{prefix}.ffn_connection.writer.discount.retention_logit"] = ("BF16", (R,), _bf16_val(1.0, R))
            t[f"{prefix}.shortcut_moe_reader.read_logit"] = ("BF16", (R,), _bf16_val(0.25, R))
        t[f"{prefix}.attention_norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
        t[f"{prefix}.ffn_norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
        t[f"{prefix}.attention.wq.weight"] = ("BF16", (dsa_h * dsa_hd, dim), _bf16_zeros(dsa_h * dsa_hd * dim))
        t[f"{prefix}.attention.wk.weight"] = ("BF16", (dsa_hd, dim), _bf16_zeros(dsa_hd * dim))
        t[f"{prefix}.attention.wv.weight"] = ("BF16", (dsa_hd, dim), _bf16_zeros(dsa_hd * dim))
        t[f"{prefix}.attention.wo.weight"] = ("BF16", (dim, dsa_h * dsa_hd), _bf16_zeros(dim * dsa_h * dsa_hd))
        t[f"{prefix}.attention.indexer.q_input_norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
        t[f"{prefix}.attention.indexer.q_input_norm.bias"] = ("BF16", (dim,), _bf16_zeros(dim))
        t[f"{prefix}.attention.indexer.wq_b.weight"] = ("BF16", (ih * ihd, dim), _bf16_zeros(ih * ihd * dim))
        t[f"{prefix}.attention.indexer.wk.weight"] = ("BF16", (ihd, dim), _bf16_zeros(ihd * dim))
        t[f"{prefix}.attention.indexer.k_norm.weight"] = ("BF16", (ihd,), _bf16_val(1.0, ihd))
        t[f"{prefix}.attention.indexer.k_norm.bias"] = ("BF16", (ihd,), _bf16_zeros(ihd))
        t[f"{prefix}.attention.indexer.weights_proj.weight"] = ("BF16", (ih, dim), _bf16_zeros(ih * dim))
        t[f"{prefix}.shortcut_moe_pre_norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
        t[f"{prefix}.gate.weight"] = ("BF16", (E, dim), _bf16_zeros(E * dim))
        t[f"{prefix}.router_biases"] = ("BF16", (E,), _bf16_val(0.125, E))
        t[f"{prefix}.routed_expert_down_proj.weight"] = ("BF16", (L, dim), _bf16_zeros(L * dim))
        t[f"{prefix}.routed_expert_norm.weight"] = ("BF16", (L,), _bf16_val(1.0, L))
        t[f"{prefix}.routed_expert_up_proj.weight"] = ("BF16", (dim, L), _bf16_zeros(dim * L))
        t[f"{prefix}.shared_experts.w1.weight"] = ("BF16", (S, dim), _bf16_zeros(S * dim))
        t[f"{prefix}.shared_experts.w2.weight"] = ("BF16", (dim, S), _bf16_zeros(dim * S))
        for e in range(E):
            t[f"{prefix}.experts.{e}.w1.weight"] = ("U8", (I, L // 2), bytes([(e * 17 + i) & 0xFF for i in range(I * (L // 2))]))
            t[f"{prefix}.experts.{e}.w1.weight_scale"] = ("U8", (I, L // 32), bytes([127 + e] * (I * (L // 32))))
            t[f"{prefix}.experts.{e}.w2.weight"] = ("U8", (L, I // 2), bytes([(e * 23 + i) & 0xFF for i in range(L * (I // 2))]))
            t[f"{prefix}.experts.{e}.w2.weight_scale"] = ("U8", (L, I // 32), bytes([126 + e] * (L * (I // 32))))

    _add_dsa_moe("layers.2", with_wr=True)

    if with_mtp:
        t["mtp_norm_e.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
        t["mtp_norm_h.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
        t["mtp_norm.weight"] = ("BF16", (dim,), _bf16_val(1.0, dim))
        t["mtp_linear.weight"] = ("BF16", (dim, 2 * dim), _bf16_zeros(dim * 2 * dim))
        _add_dsa_moe("mtp_layers.0", with_wr=False)

    if add_vision_and_qscale:
        t["vision_encoder.dummy"] = ("BF16", (4,), _bf16_zeros(4))
        t["layers.0.attention.wq.qscale_weight"] = ("U8", (4,), b"\x7f" * 4)

    _write_sf(root / "consolidated.safetensors", t)


class TestPackNemoChonk(unittest.TestCase):
    def test_pack_roundtrip_with_mtp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "ckpt"
            out = Path(td) / "tiny.dynamo"
            _make_synthetic_ckpt(src, with_mtp=True)
            stats = pnc.pack_nemochonk(src, out, include_mtp=True, strict=True)
            self.assertTrue(stats["has_mtp"])
            self.assertEqual(stats["unclaimed_source_tensors"], 0)
            self.assertEqual(stats["skipped_source_tensors"], 2)

            hdr = df.read_bundle_header(out)
            self.assertEqual(hdr.format_version, df.FORMAT_VERSION_V2)
            self.assertEqual(hdr.model_family, int(df.ModelFamily.NEMOCHONK))
            self.assertEqual(hdr.tokenizer_kind, int(df.TokenizerKind.NEMOCHONK_TEKKEN))
            self.assertEqual(hdr.flags & pnc.NC_FLAG_HAS_MTP, pnc.NC_FLAG_HAS_MTP)

            meta = df.read_json_meta(out, hdr)
            assert meta is not None
            self.assertEqual(meta["family"], "nemochonk")
            self.assertTrue(meta["dims"]["has_mtp"])
            self.assertEqual(meta["dims"]["mtp_depth"], 3)

            descs = {d.name: d for d in df.read_tensor_table(out, hdr)}
            # Verify F32 cast of wide_residual_readout.read_logit (0.5)
            rl = descs["wide_residual_readout.read_logit"]
            self.assertEqual(rl.dtype, int(df.DTypeId.F32))
            vals = struct.unpack("<3f", df.read_tensor_payload(out, hdr, rl))
            self.assertEqual(vals, (0.5, 0.5, 0.5))

            # Verify 3D packed MXFP4 experts + scales
            w1 = descs["layers.2.experts.w1"]
            self.assertEqual(w1.quant_kind, int(df.QuantKind.MXFP4_G32))
            self.assertEqual(w1.dtype, int(df.DTypeId.FP4_E2M1_PACKED))
            self.assertEqual(w1.group_size, 32)
            self.assertEqual(w1.shape, (4, 64, 32))
            scales = df.read_tensor_payload(out, hdr, w1, aux=True)
            self.assertEqual(len(scales), 4 * 64 * 1)
            self.assertEqual(scales[0], 127)
            self.assertEqual(scales[64], 128)

            # Verify MTP flag & 16 KiB boundary
            me = descs["mtp_norm_e.weight"]
            self.assertTrue(me.tensor_flags & df.TensorFlags.MTP_MODULE)
            self.assertEqual(me.data_offset % df.DYNAMO_PAGE_ALIGN, 0)

    def test_pack_no_mtp_and_strict_reject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "ckpt"
            out = Path(td) / "tiny_nomtp.dynamo"
            _make_synthetic_ckpt(src, with_mtp=True)
            stats = pnc.pack_nemochonk(src, out, include_mtp=False, strict=True)
            self.assertFalse(stats["has_mtp"])
            hdr = df.read_bundle_header(out)
            self.assertEqual(hdr.flags & pnc.NC_FLAG_HAS_MTP, 0)

            # Adding an unknown tensor must fail strict mode
            _write_sf(src / "extra.safetensors", {"mystery.weight": ("BF16", (4,), _bf16_zeros(4))})
            with self.assertRaises(ValueError):
                pnc.pack_nemochonk(src, out, include_mtp=False, strict=True)


if __name__ == "__main__":
    unittest.main()

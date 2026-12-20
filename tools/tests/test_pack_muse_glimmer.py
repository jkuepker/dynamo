"""Muse-Glimmer-1.5-30B-NVFP4 (+ DFlash-2) -> `.dynamo` v2 packer tests (seeded property tests).

Runs under pytest and `python3 -m unittest`.  The synthetic target checkpoint mirrors the real schema at tiny
dims (L = 4: SWA, SWA, SWA, Full; 2 shards + index; vision tensors; `weight_scale_2` alternating `[]` / `[1]`).
Also verifies DFlash-2 assistant packing, `dynamo.bundle/v2` json_meta schema contract (matching
`src/format/json_meta.cpp`), `--verify-nvfp4-dequant` failure modes, and `tools/eval/mg15_tiny.py` fixture output.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import struct
import tempfile
import unittest
from pathlib import Path

from tools.common import dynamo_format as df
from tools.eval import mg15_tiny
from tools.packers.muse_glimmer import pack_muse_glimmer as pk

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

H, I, HQ, HKV, DH, V, L = 32, 64, 4, 2, 16, 48, 4
ASST_L, ASST_T, ASST_KC, ASST_CG, ASST_R = 2, 2, 2, 16, 8
SEEDS = range(8)


# ---------------------------------------------------------------------------
# synthetic checkpoints
# ---------------------------------------------------------------------------
def write_safetensors(path: Path, tensors: dict) -> None:
    """tensors: name -> (dtype_str, shape, raw bytes)."""
    hdr, blob = {}, b""
    for name, (dt, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def _linear(
    rng: random.Random,
    n: int,
    k: int,
    *,
    scalar_ws2: bool,
    input_scale: bool,
    ws2: float,
    small_scale: bool = False,
):
    q = bytes(rng.randrange(256) for _ in range(n * k // 2))
    if small_scale:
        # Finite positive E4M3 codes near ~0.5..2.0 so decoded std stays ~0.01..0.05 with ws2 ~0.01.
        valid_sc = [pk.e4m3_encode(v) for v in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)]
    else:
        valid_sc = [c for c in range(0x7F) if (c >> 3) > 0]
    sc = bytes(rng.choice(valid_sc) for _ in range(n * k // 16))
    out = {
        "weight": ("U8", (n, k // 2), q),
        "weight_scale": ("F8_E4M3", (n, k // 16), sc),
        "weight_scale_2": ("F32", () if scalar_ws2 else (1,), struct.pack("<f", ws2)),
    }
    if input_scale:
        out["input_scale"] = ("F32", (), struct.pack("<f", rng.uniform(0.001, 0.1)))
    return out


def make_checkpoint(
    root: Path,
    seed: int,
    *,
    vision: bool = True,
    extra: dict | None = None,
    realistic_scales: bool = False,
) -> dict:
    """Write a tiny target checkpoint; returns {canonical_name: {suffix: (dtype, shape, raw)}}."""
    rng = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    src: dict[str, tuple] = {}
    expect: dict[str, dict] = {}
    flip = [seed % 2 == 0]

    def add_linear(cname: str, hf_name: str, n: int, k: int, mlp: bool = False) -> None:
        flip[0] = not flip[0]
        ws2 = 0.01 if realistic_scales else rng.choice([0.5, 0.25, 0.0123, 2.0])
        parts = _linear(rng, n, k, scalar_ws2=flip[0], input_scale=mlp, ws2=ws2, small_scale=realistic_scales)
        expect[cname] = parts
        for sfx, v in parts.items():
            src[f"{hf_name[:-len('.weight')]}.{sfx}"] = v

    def add_norm(cname: str, hf_name: str) -> None:
        raw = bytes(rng.randrange(256) for _ in range(2 * H))
        expect[cname] = {"weight": ("BF16", (H,), raw)}
        src[hf_name] = ("BF16", (H,), raw)

    P = pk.LM_PREFIX
    add_linear("embed_tokens.weight", P + "embed_tokens.weight", V, H)
    add_linear("lm_head.weight", "lm_head.weight", V, H)
    add_norm("norm.weight", P + "norm.weight")
    for l in range(L):
        for n in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            add_norm(f"layers.{l}.{n}.weight", f"{P}layers.{l}.{n}.weight")
        for p, n in (("q", HQ * DH), ("k", HKV * DH), ("v", HKV * DH), ("gate", HQ * DH)):
            add_linear(f"layers.{l}.self_attn.{p}_proj.weight", f"{P}layers.{l}.self_attn.{p}_proj.weight", n, H)
        add_linear(f"layers.{l}.self_attn.o_proj.weight", f"{P}layers.{l}.self_attn.o_proj.weight", H, HQ * DH)
        for p in ("gate", "up"):
            add_linear(f"layers.{l}.mlp.{p}_proj.weight", f"{P}layers.{l}.mlp.{p}_proj.weight", I, H, mlp=True)
        add_linear(f"layers.{l}.mlp.down_proj.weight", f"{P}layers.{l}.mlp.down_proj.weight", H, I, mlp=True)
    if vision:
        src["model.vision_tower.blocks.0.attn.qkv.weight"] = ("BF16", (4, 4), bytes(32))
        src["model.vision_adapter.proj.weight"] = ("U8", (4, 4), bytes(16))
        src["model.vision_projection.weight"] = ("BF16", (4,), bytes(8))
    src.update(extra or {})

    names = sorted(src)
    half = len(names) // 2
    shards = {"model-00001-of-00002.safetensors": names[:half], "model-00002-of-00002.safetensors": names[half:]}
    wm = {}
    for fn, ns in shards.items():
        write_safetensors(root / fn, {n: src[n] for n in ns})
        wm.update({n: fn for n in ns})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (root / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "vocab_size": V,
                    "hidden_size": H,
                    "num_hidden_layers": L,
                    "num_attention_heads": HQ,
                    "num_key_value_heads": HKV,
                    "head_dim": DH,
                    "intermediate_size": I,
                    "sliding_window": 8,
                }
            }
        )
    )
    return expect


def make_assistant_checkpoint(root: Path, seed: int, *, realistic_scales: bool = True) -> dict:
    """Write a tiny DFlash-2 assistant checkpoint (single model.safetensors + index + config.json)."""
    rng = random.Random(seed + 100)
    root.mkdir(parents=True, exist_ok=True)
    src: dict[str, tuple] = {}
    expect: dict[str, dict] = {}
    kp = 2 * ASST_KC * (H // ASST_CG)
    flip = [False]

    def add_linear(stem: str, n: int, k: int) -> None:
        flip[0] = not flip[0]
        ws2 = 0.01 if realistic_scales else 0.5
        parts = _linear(rng, n, k, scalar_ws2=flip[0], input_scale=False, ws2=ws2, small_scale=realistic_scales)
        expect[stem + ".weight"] = parts
        for sfx, v in parts.items():
            src[f"{stem}.{sfx}"] = v

    def add_bf16(name: str, shape: tuple[int, ...]) -> None:
        numel = 1
        for d in shape:
            numel *= d
        raw = bytes(rng.randrange(256) for _ in range(2 * numel))
        expect[name] = {"weight": ("BF16", shape, raw)}
        src[name] = ("BF16", shape, raw)

    add_linear("fc", H, ASST_T * H)
    add_bf16("hidden_norm.weight", (H,))
    add_bf16("norm.weight", (H,))
    add_bf16("candidate_selector.hidden_projection.weight", (ASST_R, H))
    add_bf16("candidate_selector.predecessor_codebook", (V, ASST_R))
    add_bf16("candidate_selector.successor_codebook", (V, ASST_R))
    for l in range(ASST_L):
        p = f"layers.{l}."
        add_bf16(p + "input_layernorm.weight", (H,))
        add_bf16(p + "post_attention_layernorm.weight", (H,))
        add_bf16(p + "self_attn.q_norm.weight", (DH,))
        add_bf16(p + "self_attn.k_norm.weight", (DH,))
        add_linear(p + "self_attn.q_proj", HQ * DH, H)
        add_linear(p + "self_attn.k_proj", HKV * DH, H)
        add_linear(p + "self_attn.v_proj", HKV * DH, H)
        add_linear(p + "self_attn.o_proj", H, HQ * DH)
        add_linear(p + "mlp.gate_proj", I, H)
        add_linear(p + "mlp.up_proj", I, H)
        add_linear(p + "mlp.down_proj", H, I)
        add_bf16(p + "attention_conv.base_kernel", (2, ASST_KC, H))
        add_bf16(p + "attention_conv.kernel_projection.weight", (kp, H))
        add_bf16(p + "mlp_conv.base_kernel", (2, ASST_KC, H))
        add_bf16(p + "mlp_conv.kernel_projection.weight", (kp, H))

    write_safetensors(root / "model.safetensors", src)
    wm = {n: "model.safetensors" for n in sorted(src)}
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "model_type": "qwen3",
                "hidden_size": H,
                "intermediate_size": I,
                "num_hidden_layers": ASST_L,
                "num_attention_heads": HQ,
                "num_key_value_heads": HKV,
                "head_dim": DH,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                "vocab_size": V,
                "max_position_embeddings": 4096,
                "is_causal": False,
                "num_target_layers": L,
                "bos_token_id": 1,
                "eos_token_id": [2, 3],
                "pad_token_id": 4,
                "sliding_window": 8,
                "dflash_config": {
                    "block_size": 16,
                    "mask_token_id": 5,
                    "target_layer_ids": [0, 2],
                    "conv_kernel_size": ASST_KC,
                    "conv_group_size": ASST_CG,
                    "selector_rank": ASST_R,
                    "selector_top_k": 16,
                },
            }
        )
    )
    return expect


def _assert_dynamo_v2_json_meta(tc: unittest.TestCase, meta: dict, bundle_kind: str) -> None:
    """Mirror `validate_bundle_json_meta` in `src/format/json_meta.cpp`."""
    tc.assertIsInstance(meta, dict)
    tc.assertEqual(meta["schema"], "dynamo.bundle/v2")
    tc.assertEqual(meta["family"], "muse_glimmer")
    tc.assertIsInstance(meta["family_config_version"], int)
    tc.assertGreaterEqual(meta["family_config_version"], 1)
    tc.assertIsInstance(meta["tokenizer"], dict)
    tc.assertEqual(meta["tokenizer"]["kind"], "muse_glimmer_hf_json")
    tc.assertEqual(meta["bundle_kind"], bundle_kind)


def pack_to(tmp: str, seed: int, **kw):
    root = Path(tmp) / "ckpt"
    expect = make_checkpoint(root, seed, **kw)
    out = Path(tmp) / "m.dynamo"
    hdr = pk.pack(root, out)
    return root, out, hdr, expect


# ---------------------------------------------------------------------------
class NibbleCodecTests(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            codes = [rng.randrange(16) for _ in range(2 * rng.randrange(1, 200))]
            packed = pk.pack_nibbles(codes)
            self.assertEqual(len(packed), len(codes) // 2)
            self.assertEqual(pk.unpack_nibbles(packed), codes)
            for i, b in enumerate(packed):  # low nibble = even column, high = odd
                self.assertEqual(b & 0xF, codes[2 * i])
                self.assertEqual(b >> 4, codes[2 * i + 1])

    def test_e2m1_lut_roundtrip_and_sign(self):
        for c in range(16):
            self.assertEqual(pk.e2m1_encode(pk.E2M1_LUT[c]), c)
        self.assertEqual(pk.E2M1_LUT[:8], (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
        for c in range(8):
            self.assertEqual(pk.E2M1_LUT[c + 8], -pk.E2M1_LUT[c])

    def test_e4m3(self):
        self.assertEqual(pk.e4m3_decode(0x38), 1.0)
        self.assertEqual(pk.e4m3_decode(0x7E), 448.0)
        self.assertTrue(pk.e4m3_decode(0x7F) != pk.e4m3_decode(0x7F))  # +NaN
        self.assertTrue(pk.e4m3_decode(0xFF) != pk.e4m3_decode(0xFF))  # -NaN
        for c in list(range(0x7F)):
            self.assertEqual(pk.e4m3_encode(pk.e4m3_decode(c)), c)


class PackerTests(unittest.TestCase):
    def test_header_and_descs_roundtrip(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, expect = pack_to(tmp, seed)
                h = df.read_bundle_header(out)
                self.assertEqual(h.magic, df.DYNAMO_MAGIC)
                self.assertEqual(h.format_version, df.FORMAT_VERSION_V2)
                self.assertEqual(h.family, df.ModelFamily.MUSE_GLIMMER)
                self.assertEqual(h.model_family, 3)
                self.assertEqual(h.tokenizer_kind, int(df.TokenizerKind.MUSE_GLIMMER_HF_JSON))
                self.assertEqual(h.tokenizer_kind, 4)
                self.assertEqual(h.draft_tier, pk.DRAFT_TIER_NONE)
                self.assertEqual(h.unwired_data_offset, 0)
                self.assertEqual(h.unwired_data_bytes, 0)
                self.assertTrue(h.dims.is_zero(), "DynamoModelDims must be all-zero for Muse-Glimmer v2")
                self.assertEqual(h.pack(), hdr.pack())
                self.assertEqual(out.stat().st_size, h.total_file_bytes)
                descs = df.read_tensor_table(out, h)
                self.assertEqual({d.name for d in descs}, set(expect))
                self.assertEqual(len(descs), 3 + L * (4 + 5 + 3))
                meta = df.read_json_meta(out, h)
                _assert_dynamo_v2_json_meta(self, meta, "target")
                self.assertEqual(meta["dims"]["local_layer_mask_u64"], 0b0111)

    def test_payloads_verbatim_and_descriptor_encoding(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, expect = pack_to(tmp, seed)
                for d in df.read_tensor_table(out, hdr):
                    e = expect[d.name]
                    if "weight_scale" in e:
                        n, kh = e["weight"][1]
                        self.assertEqual(d.dtype, df.DTypeId.FP4_E2M1_PACKED)
                        self.assertEqual(d.quant_kind, df.QuantKind.NVFP4_G16)
                        self.assertEqual(d.group_size, 16)
                        self.assertEqual(d.shape, (n, kh * 2))
                        self.assertEqual(df.read_tensor_payload(out, hdr, d), e["weight"][2])
                        self.assertEqual(df.read_tensor_payload(out, hdr, d, aux=True), e["weight_scale"][2])
                        self.assertEqual(d.aux_bytes, n * kh * 2 // 16)
                        self.assertEqual(d.scalar_scale, struct.unpack("<f", e["weight_scale_2"][2])[0])
                    else:
                        self.assertEqual(d.dtype, df.DTypeId.BF16)
                        self.assertEqual(d.quant_kind, df.QuantKind.NONE)
                        self.assertEqual(d.aux_bytes, 0)
                        self.assertEqual(df.read_tensor_payload(out, hdr, d), e["weight"][2])

    def test_norms_are_bf16_verbatim_no_folding(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out, hdr, expect = pack_to(tmp, 1)
            descs = {d.name: d for d in df.read_tensor_table(out, hdr)}
            want = {"embed_tokens.weight", "lm_head.weight", "norm.weight"}
            for l in range(L):
                want |= {t.replace("{l}", str(l)) for t in pk.CANONICAL_SCHEMA[3:]}
            self.assertEqual(set(descs), want)
            for n, d in descs.items():
                if "layernorm" in n or n == "norm.weight":
                    self.assertEqual((d.dtype, d.shape), (df.DTypeId.BF16, (H,)))
                    # Byte-exact copy: never folds (1 + w) into BF16.
                    self.assertEqual(df.read_tensor_payload(out, hdr, d), expect[n]["weight"][2])
            meta = df.read_json_meta(out, hdr)
            self.assertEqual(meta["format_details"]["tensor_names"], pk.CANONICAL_SCHEMA)

    def test_vision_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out, hdr, _ = pack_to(tmp, 2, vision=True)
            for d in df.read_tensor_table(out, hdr):
                self.assertNotIn("vision", d.name)
            meta = df.read_json_meta(out, hdr)
            self.assertEqual(
                meta["format_details"]["skipped_prefixes"],
                ["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."],
            )

    def test_unknown_tensor_rejected_unless_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 0, extra={"model.language_model.mystery.weight": ("BF16", (2,), bytes(4))})
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "a.dynamo")
            pk.pack(root, Path(tmp) / "b.dynamo", skip_unknown=True)

    def test_missing_tensor_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 0)
            cfg = json.loads((root / "config.json").read_text())
            cfg["text_config"]["num_hidden_layers"] = L + 1
            (root / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "a.dynamo")

    def test_weight_scale_2_scalar_vs_len1(self):
        for seed in (0, 1):
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, expect = pack_to(tmp, seed)
                shapes = {v["weight_scale_2"][1] for v in expect.values() if "weight_scale_2" in v}
                self.assertEqual(shapes, {(), (1,)})
                for d in df.read_tensor_table(out, hdr):
                    if d.quant_kind == df.QuantKind.NVFP4_G16:
                        self.assertEqual(d.scalar_scale, struct.unpack("<f", expect[d.name]["weight_scale_2"][2])[0])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            key = "model.language_model.layers.0.self_attn.q_proj.weight_scale_2"
            make_checkpoint(root, 0, extra={key: ("F32", (2,), struct.pack("<2f", 1.0, 2.0))})
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "a.dynamo")

    def test_input_scales_metadata(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, expect = pack_to(tmp, seed)
                meta = df.read_json_meta(out, hdr)
                want = {n: struct.unpack("<f", v["input_scale"][2])[0] for n, v in expect.items() if "input_scale" in v}
                self.assertEqual(
                    set(want),
                    {f"layers.{l}.mlp.{p}_proj.weight" for l in range(L) for p in ("gate", "up", "down")},
                )
                self.assertEqual(meta["input_scales"], want)

    def test_json_meta_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out, hdr, _ = pack_to(tmp, 3)
            m = df.read_json_meta(out, hdr)
            _assert_dynamo_v2_json_meta(self, m, "target")
            d = m["dims"]
            self.assertAlmostEqual(d["output_multiplier"], 0.19611613513818404)
            self.assertEqual(d["qk_scale_factor"], 3.87)
            self.assertEqual(d["post_norm_eps"], 1e-8)
            self.assertEqual(d["rms_norm_eps"], 1e-5)
            self.assertEqual(d["final_logit_softcapping"], 20.0)
            self.assertEqual(d["rope_theta"], 500000.0)
            self.assertEqual(d["layer_types"], ["sliding_attention"] * 3 + ["full_attention"])
            self.assertEqual(d["layer_rope_theta"], [500000.0] * 3 + [0.0])
            self.assertEqual(d["num_layers"], L)
            self.assertEqual(d["num_hidden_layers"], L)
            tok = m["tokenizer"]
            self.assertEqual(
                {k: tok[k] for k in ("bos_id", "eos_id", "eom_id", "eot_id", "pad_id", "start_id", "message_id", "dflash_mask_id")},
                dict(
                    bos_id=200000,
                    eos_id=200001,
                    eom_id=200007,
                    eot_id=200008,
                    pad_id=200018,
                    start_id=200022,
                    message_id=200023,
                    dflash_mask_id=201818,
                ),
            )

    def test_alignment(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, _ = pack_to(tmp, seed)
                self.assertEqual(hdr.data_offset % df.DYNAMO_PAGE_ALIGN, 0)
                self.assertEqual(hdr.data_bytes % df.DYNAMO_PAGE_ALIGN, 0)
                self.assertEqual(hdr.total_file_bytes, hdr.data_offset + hdr.data_bytes)
                self.assertGreaterEqual(hdr.data_offset, hdr.json_meta_offset + hdr.json_meta_bytes)
                prev_end = 0
                for d in df.read_tensor_table(out, hdr):
                    self.assertEqual(d.data_offset % 128, 0)
                    self.assertGreaterEqual(d.data_offset, prev_end)
                    prev_end = d.data_offset + d.byte_length
                    if d.aux_bytes:
                        self.assertEqual(d.aux_offset % 128, 0)
                        self.assertGreaterEqual(d.aux_offset, prev_end)
                        prev_end = d.aux_offset + d.aux_bytes
                self.assertLessEqual(prev_end, hdr.data_bytes)

    def test_matches_reference_writer(self):
        """Streaming writer is byte-identical to dynamo_format.write_v2_bundle for the same inputs."""
        with tempfile.TemporaryDirectory() as tmp:
            root, out, hdr, _ = pack_to(tmp, 5)
            tensors, idx_raw = pk.index_checkpoint(root)
            items = pk.plan_items(tensors, L)
            cfg = pk.load_config(root)
            lt, lrt = pk.derive_layer_info(cfg, L)
            meta = pk.build_metadata(items, cfg, lt, lrt, hashlib.sha256(idx_raw).hexdigest())
            ins = []
            for it in items:
                nv = it.kind == "nvfp4"
                ins.append(
                    df.TensorInput(
                        name=it.name,
                        dtype=df.DTypeId.FP4_E2M1_PACKED if nv else df.DTypeId.BF16,
                        quant_kind=df.QuantKind.NVFP4_G16 if nv else df.QuantKind.NONE,
                        shape=tuple(it.shape),
                        data=pk.read_bytes(it.main),
                        aux=pk.read_bytes(it.scale) if it.scale else None,
                        group_size=16 if nv else 0,
                        scalar_scale=it.scalar_scale,
                    )
                )
            ref = Path(tmp) / "ref.dynamo"
            df.write_v2_bundle(
                ref,
                ins,
                model_family=df.ModelFamily.MUSE_GLIMMER,
                tokenizer_kind=df.TokenizerKind.MUSE_GLIMMER_HF_JSON,
                weight_tier=1,
                dims=df.DynamoModelDims(),
                metadata_json=meta,
                source_sha256=hdr.source_sha256,
            )
            self.assertEqual(ref.read_bytes(), out.read_bytes())

    def test_assistant_packing_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "target"
            a_dir = Path(tmp) / "assistant"
            make_checkpoint(t_dir, 4, realistic_scales=True)
            expect_a = make_assistant_checkpoint(a_dir, 4, realistic_scales=True)
            t_out = Path(tmp) / "t.dynamo"
            a_out = Path(tmp) / "t-assistant.dynamo"

            # Pack both target and sibling assistant in one CLI invocation.
            rc = pk.main([str(t_dir), "-o", str(t_out), "--assistant-dir", str(a_dir), "--verify-nvfp4-dequant"])
            self.assertEqual(rc, 0)
            self.assertTrue(t_out.exists())
            self.assertTrue(a_out.exists())

            ah = df.read_bundle_header(a_out)
            self.assertEqual(ah.magic, df.DYNAMO_MAGIC)
            self.assertEqual(ah.format_version, df.FORMAT_VERSION_V2)
            self.assertEqual(ah.model_family, 3)
            self.assertEqual(ah.tokenizer_kind, 4)
            self.assertEqual(ah.draft_tier, pk.DRAFT_TIER_DFLASH2)
            self.assertTrue(ah.dims.is_zero())
            descs = df.read_tensor_table(a_out, ah)
            self.assertEqual({d.name for d in descs}, set(expect_a))
            self.assertEqual(len(descs), 6 + ASST_L * 15)
            meta = df.read_json_meta(a_out, ah)
            _assert_dynamo_v2_json_meta(self, meta, "dflash2_assistant")
            self.assertEqual(meta["dflash_config"]["target_layer_ids"], [0, 2])
            self.assertEqual(meta["dflash_config"]["block_size"], 16)
            self.assertEqual(meta["dflash_config"]["mask_token_id"], 5)
            self.assertEqual(meta["tokenizer"]["stop_ids"], [2, 3])
            for d in descs:
                e = expect_a[d.name]
                if "weight_scale" in e:
                    self.assertEqual(d.quant_kind, df.QuantKind.NVFP4_G16)
                    self.assertEqual(df.read_tensor_payload(a_out, ah, d), e["weight"][2])
                    self.assertEqual(df.read_tensor_payload(a_out, ah, d, aux=True), e["weight_scale"][2])
                    self.assertEqual(d.scalar_scale, struct.unpack("<f", e["weight_scale_2"][2])[0])
                else:
                    self.assertEqual(d.dtype, df.DTypeId.BF16)
                    self.assertEqual(df.read_tensor_payload(a_out, ah, d), e["weight"][2])

            # Auto-detect assistant standalone CLI.
            a_only = Path(tmp) / "only.dynamo"
            self.assertEqual(pk.main([str(a_dir), "-o", str(a_only), "--verify-nvfp4-dequant"]), 0)
            self.assertEqual(a_only.read_bytes(), a_out.read_bytes())

    @unittest.skipIf(np is None, "numpy missing")
    def test_verify_dequant_convention(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "c"
                make_checkpoint(root, seed, realistic_scales=True)
                tensors, _ = pk.index_checkpoint(root)
                items = pk.plan_items(tensors, L)
                it = next(i for i in items if i.name == "layers.0.mlp.up_proj.weight")
                w = pk.dequant_rows(it, 5)
                raw = pk.read_bytes(it.main)
                sc = pk.read_bytes(it.scale)
                _, k = it.shape
                for r in range(5):
                    for c in (0, 1, 7, k - 1):
                        byte = raw[r * (k // 2) + c // 2]
                        code = (byte >> 4) if c % 2 else (byte & 0xF)
                        want = pk.E2M1_LUT[code] * pk.e4m3_decode(sc[r * (k // 16) + c // 16]) * it.scalar_scale
                        self.assertAlmostEqual(float(w[r, c]), want, delta=abs(want) * 1e-6 + 1e-30)
                buf = io.StringIO()
                self.assertTrue(pk.verify_dequant(items, [0, L - 1], rows=4, out=buf))
                text = buf.getvalue()
                for needle in ("std=", "min=", "max=", "nonfinite=0", "embed_tokens.weight", "layers.3.self_attn.o_proj.weight"):
                    self.assertIn(needle, text)

    @unittest.skipIf(np is None, "numpy missing")
    def test_verify_fails_on_corrupted_scales(self):
        # 1) E4M3 NaN in block scale
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 0, realistic_scales=True)
            tensors, _ = pk.index_checkpoint(root)
            it = next(i for i in pk.plan_items(tensors, L) if i.name == "lm_head.weight")
            with open(it.scale.path, "r+b") as f:
                f.seek(it.scale.begin)
                f.write(b"\x7f")
            self.assertEqual(pk.main([str(root), "--verify-nvfp4-dequant"]), 2)

        # 2) Huge weight_scale_2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(
                root,
                0,
                realistic_scales=True,
                extra={"lm_head.weight_scale_2": ("F32", (1,), struct.pack("<f", 1e4))},
            )
            self.assertEqual(pk.main([str(root), "--verify-nvfp4-dequant"]), 2)

        # 3) Tiny weight_scale_2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(
                root,
                0,
                realistic_scales=True,
                extra={"lm_head.weight_scale_2": ("F32", (1,), struct.pack("<f", 1e-7))},
            )
            self.assertEqual(pk.main([str(root), "--verify-nvfp4-dequant"]), 2)

        # 4) Inf weight_scale_2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(
                root,
                0,
                realistic_scales=True,
                extra={"lm_head.weight_scale_2": ("F32", (1,), struct.pack("<f", float("inf")))},
            )
            self.assertEqual(pk.main([str(root), "--verify-nvfp4-dequant"]), 2)

    @unittest.skipIf(np is None, "numpy missing")
    def test_mg15_tiny_fixture_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tiny"
            summary = mg15_tiny.generate_fixture(out, seed=0, seq_len=12, gen_steps=3, block_size=8)
            th = df.read_bundle_header(out / "target.dynamo")
            ah = df.read_bundle_header(out / "assistant.dynamo")
            self.assertEqual((th.format_version, th.model_family, th.tokenizer_kind), (2, 3, 4))
            self.assertEqual((ah.format_version, ah.model_family, ah.tokenizer_kind, ah.draft_tier), (2, 3, 4, 1))
            self.assertTrue(th.dims.is_zero())
            self.assertTrue(ah.dims.is_zero())
            _assert_dynamo_v2_json_meta(self, df.read_json_meta(out / "target.dynamo", th), "target")
            _assert_dynamo_v2_json_meta(self, df.read_json_meta(out / "assistant.dynamo", ah), "dflash2_assistant")
            # Norm traps must fire meaningfully.
            self.assertGreater(summary["norm_traps"]["final_norm_standard_vs_centered_max_logit_diff"], 1e-2)
            self.assertGreater(summary["norm_traps"]["post_norm_eps_1e8_vs_1e5_max_logit_diff"], 1e-5)
            manifest = json.loads((out / "golden" / "manifest.json").read_text())
            for key in ("prompt_ids", "target_taps", "target_logits", "dflash_logits", "dflash_draft_ids"):
                self.assertIn(key, manifest["tensors"])
                info = manifest["tensors"][key]
                self.assertEqual((out / "golden" / info["file"]).stat().st_size, info["nbytes"])
            ref = np.load(out / "golden" / "reference.npz")
            for k in ref.files:
                arr = ref[k]
                if np.issubdtype(arr.dtype, np.floating):
                    self.assertTrue(np.all(np.isfinite(arr)), f"non-finite values in {k}")
            self.assertEqual(ref["target_greedy_ids"].tolist(), np.argmax(ref["target_logits"], axis=-1).tolist())
            self.assertTrue(np.all((ref["dflash_draft_ids"] >= 0) & (ref["dflash_draft_ids"] < 512)))
            self.assertTrue(np.all((ref["dflash_draft_probs"] > 0.0) & (ref["dflash_draft_probs"] <= 1.0)))

    def test_ws2_and_input_scale_validated_at_pack_time(self):
        for bad_val in (float("nan"), float("inf"), 0.0, -0.1):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "c"
                make_checkpoint(
                    root,
                    0,
                    extra={"lm_head.weight_scale_2": ("F32", (1,), struct.pack("<f", bad_val))},
                )
                with self.assertRaises(pk.PackError):
                    pk.pack(root, Path(tmp) / "out.dynamo")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            key = "model.language_model.layers.0.mlp.gate_proj.input_scale"
            make_checkpoint(root, 0, extra={key: ("F32", (), struct.pack("<f", float("nan")))})
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "out.dynamo")

    def test_vision_unsupported_dtype_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(
                root,
                1,
                vision=True,
                extra={
                    "model.vision_tower.pos_ids": ("I64", (4,), struct.pack("<4q", 0, 1, 2, 3)),
                    "model.vision_adapter.mask": ("BOOL", (2,), b"\x00\x01"),
                },
            )
            out = Path(tmp) / "t.dynamo"
            hdr = pk.pack(root, out)
            for d in df.read_tensor_table(out, hdr):
                self.assertNotIn("vision", d.name)

    def test_target_shape_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 0)
            cfg = json.loads((root / "config.json").read_text())
            cfg["text_config"]["hidden_size"] = H + 16
            (root / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "out.dynamo")

    def test_assistant_dims_sliding_window_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            a_dir = Path(tmp) / "assistant"
            make_assistant_checkpoint(a_dir, 2)
            a_out = Path(tmp) / "a.dynamo"
            hdr = pk.pack_assistant(a_dir, a_out)
            dims = df.read_json_meta(a_out, hdr)["dims"]
            self.assertEqual(dims["layer_types"], ["sliding_attention"] * ASST_L)
            self.assertTrue(dims["use_sliding_window"])
            self.assertEqual(dims["max_window_layers"], ASST_L)

    def test_json_meta_rejects_nan(self):
        with self.assertRaises(ValueError):
            pk.compute_layout([], {"bad": float("nan")}, b"\x00" * 32)

    def test_cli_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(pk.main([str(Path(tmp) / "nope"), "-o", str(Path(tmp) / "x.dynamo")]), 2)


if __name__ == "__main__":
    unittest.main()

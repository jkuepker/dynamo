import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.common.dtypes import bf16_u16_to_f32, f32_to_bf16_u16
from tools.packers.inkling2.pack_dflash import (
    dequantize_int4_grouped_rows,
    dequantize_int4_rows,
    dequantize_int8_rows,
    pack_dflash_directory,
    permute_kp_rows,
    quantize_bf16_rows_to_int4,
    quantize_bf16_rows_to_int4_grouped,
    quantize_bf16_rows_to_int8,
    write_safetensors_file,
)
from tools.packers.inkling2.pack_weights import SafeTensorReader


class TestPackDFlash(unittest.TestCase):
    def test_quantize_int8_and_int4_match_cpp_reference_bit_for_bit(self) -> None:
        rng = np.random.default_rng(123)
        w_f32 = rng.normal(0.0, 0.25, size=(16, 32)).astype(np.float32)
        w_f32[0, :] = 0.0  # Explicit all-zero row edge case
        w_u16 = f32_to_bf16_u16(w_f32)
        bf16_f32 = bf16_u16_to_f32(w_u16)

        q8, sc8 = quantize_bf16_rows_to_int8(w_u16)
        self.assertEqual(q8.shape, (16, 32))
        self.assertEqual(sc8.shape, (16,))
        self.assertEqual(float(sc8[0]), 0.0)
        self.assertTrue(np.all(q8[0] == 0))

        # Verify scalar reference matching C++ quantize_bf16_rows_to_int8
        for n in range(16):
            row = bf16_f32[n]
            max_abs = float(np.max(np.abs(row)))
            sc_ref = np.float32(max_abs / 127.0) if max_abs > 1e-12 else np.float32(0.0)
            self.assertEqual(sc8[n], sc_ref)
            inv_ref = np.float32(1.0 / float(sc_ref)) if sc_ref > 0.0 else np.float32(0.0)
            for k in range(32):
                q_ref = int(np.clip(int(np.rint(np.float32(row[k]) * inv_ref)), -127, 127))
                self.assertEqual(int(q8[n, k]), q_ref)

        dq8 = dequantize_int8_rows(q8, sc8)
        rel_err8 = float(np.linalg.norm(dq8 - bf16_f32) / np.linalg.norm(bf16_f32))
        self.assertLess(rel_err8, 0.01)

        # Verify scalar reference matching C++ quantize_bf16_rows_to_int4
        q4, sc4 = quantize_bf16_rows_to_int4(w_u16)
        self.assertEqual(q4.shape, (16, 16))
        self.assertEqual(sc4.shape, (16,))
        self.assertEqual(float(sc4[0]), 0.0)
        self.assertTrue(np.all(q4[0] == 0))

        for n in range(16):
            row = bf16_f32[n]
            max_abs = float(np.max(np.abs(row)))
            sc_ref = np.float32(max_abs / 7.0) if max_abs > 1e-12 else np.float32(0.0)
            self.assertEqual(sc4[n], sc_ref)
            inv_ref = np.float32(1.0 / float(sc_ref)) if sc_ref > 0.0 else np.float32(0.0)
            for kb in range(16):
                v0 = int(np.clip(int(np.rint(np.float32(row[2 * kb + 0]) * inv_ref)), -7, 7))
                v1 = int(np.clip(int(np.rint(np.float32(row[2 * kb + 1]) * inv_ref)), -7, 7))
                b_ref = ((v0 & 0x0F) | ((v1 & 0x0F) << 4)) & 0xFF
                self.assertEqual(int(q4[n, kb]), b_ref)

        dq4 = dequantize_int4_rows(q4, sc4)
        rel_err4 = float(np.linalg.norm(dq4 - bf16_f32) / np.linalg.norm(bf16_f32))
        self.assertLess(rel_err4, 0.12)

    def test_pack_dflash_directory_roundtrip(self) -> None:
        rng = np.random.default_rng(99)
        h = 16
        inter = 32
        q_dim = 16
        kv_dim = 8
        kp_dim = 12
        rank = 8
        vocab = 64

        def rand_bf16(shape: tuple[int, ...]) -> tuple[str, tuple[int, ...], bytes]:
            u16 = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=shape).astype(np.float32))
            return ("BF16", shape, np.ascontiguousarray(u16).tobytes())

        src_tensors = {
            "fc.weight": rand_bf16((h, 4 * h)),
            "hidden_norm.weight": rand_bf16((4 * h,)),
            "norm.weight": rand_bf16((h,)),
            "candidate_selector.hidden_projection.weight": rand_bf16((2 * rank, h)),
            "candidate_selector.predecessor_codebook": rand_bf16((vocab, rank)),
            "candidate_selector.successor_codebook": rand_bf16((vocab, rank)),
            "layers.0.input_layernorm.weight": rand_bf16((h,)),
            "layers.0.post_attention_layernorm.weight": rand_bf16((h,)),
            "layers.0.self_attn.q_norm.weight": rand_bf16((8,)),
            "layers.0.self_attn.k_norm.weight": rand_bf16((8,)),
            "layers.0.self_attn.q_proj.weight": rand_bf16((q_dim, h)),
            "layers.0.self_attn.k_proj.weight": rand_bf16((kv_dim, h)),
            "layers.0.self_attn.v_proj.weight": rand_bf16((kv_dim, h)),
            "layers.0.self_attn.o_proj.weight": rand_bf16((h, q_dim)),
            "layers.0.mlp.gate_proj.weight": rand_bf16((inter, h)),
            "layers.0.mlp.up_proj.weight": rand_bf16((inter, h)),
            "layers.0.mlp.down_proj.weight": rand_bf16((h, inter)),
            "layers.0.attention_conv.kernel_projection.weight": rand_bf16((kp_dim, h)),
            "layers.0.attention_conv.base_kernel": rand_bf16((4, 3)),
            "layers.0.mlp_conv.kernel_projection.weight": rand_bf16((kp_dim, h)),
            "layers.0.mlp_conv.base_kernel": rand_bf16((4, 3)),
        }

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in_dflash"
            out_dir = Path(tmp) / "out_dflash"
            in_dir.mkdir(parents=True)
            (in_dir / "config.json").write_text(
                json.dumps({"hidden_size": h, "num_hidden_layers": 1, "intermediate_size": inter}),
                encoding="utf-8",
            )
            write_safetensors_file(in_dir / "model.safetensors", src_tensors)

            summary = pack_dflash_directory(in_dir, out_dir, prec="all", keep_bf16_linears=False)
            self.assertEqual(summary["prec"], "all")
            self.assertTrue((out_dir / "config.json").is_file())
            self.assertTrue((out_dir / "model.safetensors").is_file())

            with SafeTensorReader(out_dir / "model.safetensors") as r:
                keys = r.keys()
                self.assertIn("fc.weight.int8", keys)
                self.assertIn("fc.weight.int4", keys)
                self.assertIn("layers.0.self_attn.qkv_proj.weight.int8", keys)
                self.assertIn("layers.0.self_attn.qkv_proj.weight.int4", keys)
                self.assertIn("layers.0.mlp.gu_proj.weight.int8", keys)
                self.assertIn("layers.0.mlp.gu_proj.weight.int4", keys)
                self.assertEqual(r.get_tensor("layers.0.self_attn.qkv_proj.weight.int8").shape, (q_dim + 2 * kv_dim, h))
                self.assertEqual(r.get_tensor("layers.0.self_attn.qkv_proj.weight.int4").shape, (q_dim + 2 * kv_dim, h // 2))
                self.assertEqual(r.get_tensor("layers.0.mlp.gu_proj.weight.int4").shape, (2 * inter, h // 2))

    def test_quantize_int4_g32_g64_and_kp_match_cpp_reference_bit_for_bit(self) -> None:
        rng = np.random.default_rng(2026)
        h = 64
        inter = 128
        q_dim = 64
        kv_dim = 64
        g_c = 2
        k_conv = 2
        kp_dim = 2 * k_conv * g_c  # 8
        rank = 8
        vocab = 64

        w_f32 = rng.normal(0.0, 0.25, size=(12, 128)).astype(np.float32)
        w_f32[0, :32] = 0.0
        w_u16 = f32_to_bf16_u16(w_f32)
        bf16_f32 = bf16_u16_to_f32(w_u16)

        for gsz in (32, 64):
            q4g, sc4g = quantize_bf16_rows_to_int4_grouped(w_u16, group_size=gsz)
            n_groups = 128 // gsz
            self.assertEqual(q4g.shape, (12, 64))
            self.assertEqual(sc4g.shape, (n_groups, 12))
            for n in range(12):
                for kg in range(n_groups):
                    blk = bf16_f32[n, kg * gsz : (kg + 1) * gsz]
                    max_abs = float(np.max(np.abs(blk)))
                    sc_ref = np.float32(max_abs / 7.0) if max_abs > 1e-12 else np.float32(0.0)
                    self.assertEqual(sc4g[kg, n], sc_ref)
                    inv_ref = np.float32(1.0 / float(sc_ref)) if sc_ref > 0.0 else np.float32(0.0)
                    for kb in range(gsz // 2):
                        v0 = int(np.clip(int(np.rint(np.float32(blk[2 * kb + 0]) * inv_ref)), -7, 7))
                        v1 = int(np.clip(int(np.rint(np.float32(blk[2 * kb + 1]) * inv_ref)), -7, 7))
                        b_ref = ((v0 & 0x0F) | ((v1 & 0x0F) << 4)) & 0xFF
                        self.assertEqual(int(q4g[n, kg * (gsz // 2) + kb]), b_ref)
            dq4g = dequantize_int4_grouped_rows(q4g, sc4g, group_size=gsz)
            rel_err = float(np.linalg.norm(dq4g - bf16_f32) / np.linalg.norm(bf16_f32))
            self.assertLess(rel_err, 0.12)

        # Verify permute_kp_rows matches C++ quantize_kp_bf16_to_int4_g64 src_rows mapping
        kp_u16 = np.arange(kp_dim * h, dtype=np.uint16).reshape(kp_dim, h)
        perm_kp = permute_kp_rows(kp_u16, k_conv=k_conv)
        self.assertEqual(perm_kp.shape, (4 * g_c, h))
        for g in range(g_c):
            src_rows = [
                (0 * k_conv + 0) * g_c + g,
                (0 * k_conv + 1) * g_c + g,
                (1 * k_conv + 0) * g_c + g,
                (1 * k_conv + 1) * g_c + g,
            ]
            for sub in range(4):
                np.testing.assert_array_equal(perm_kp[g * 4 + sub], kp_u16[src_rows[sub]])

        def rand_bf16(shape: tuple[int, ...]) -> tuple[str, tuple[int, ...], bytes]:
            u16 = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=shape).astype(np.float32))
            return ("BF16", shape, np.ascontiguousarray(u16).tobytes())

        src_tensors = {
            "fc.weight": rand_bf16((h, 4 * h)),
            "hidden_norm.weight": rand_bf16((4 * h,)),
            "norm.weight": rand_bf16((h,)),
            "candidate_selector.hidden_projection.weight": rand_bf16((2 * rank, h)),
            "candidate_selector.predecessor_codebook": rand_bf16((vocab, rank)),
            "candidate_selector.successor_codebook": rand_bf16((vocab, rank)),
            "layers.0.input_layernorm.weight": rand_bf16((h,)),
            "layers.0.post_attention_layernorm.weight": rand_bf16((h,)),
            "layers.0.self_attn.q_norm.weight": rand_bf16((8,)),
            "layers.0.self_attn.k_norm.weight": rand_bf16((8,)),
            "layers.0.self_attn.q_proj.weight": rand_bf16((q_dim, h)),
            "layers.0.self_attn.k_proj.weight": rand_bf16((kv_dim, h)),
            "layers.0.self_attn.v_proj.weight": rand_bf16((kv_dim, h)),
            "layers.0.self_attn.o_proj.weight": rand_bf16((h, q_dim)),
            "layers.0.mlp.gate_proj.weight": rand_bf16((inter, h)),
            "layers.0.mlp.up_proj.weight": rand_bf16((inter, h)),
            "layers.0.mlp.down_proj.weight": rand_bf16((h, inter)),
            "layers.0.attention_conv.kernel_projection.weight": rand_bf16((kp_dim, h)),
            "layers.0.attention_conv.base_kernel": rand_bf16((4, 3)),
            "layers.0.mlp_conv.kernel_projection.weight": rand_bf16((kp_dim, h)),
            "layers.0.mlp_conv.base_kernel": rand_bf16((4, 3)),
        }

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in_dflash_v2"
            out_dir = Path(tmp) / "out_dflash_v2"
            in_dir.mkdir(parents=True)
            (in_dir / "config.json").write_text(
                json.dumps({
                    "hidden_size": h,
                    "num_hidden_layers": 1,
                    "intermediate_size": inter,
                    "conv_group_size": h // g_c,
                    "conv_kernel_size": k_conv,
                }),
                encoding="utf-8",
            )
            write_safetensors_file(in_dir / "model.safetensors", src_tensors)
            pack_dflash_directory(in_dir, out_dir, prec="all", keep_bf16_linears=True)
            with SafeTensorReader(out_dir / "model.safetensors") as r:
                keys = r.keys()
                self.assertIn("fc.weight.int4_g64", keys)
                self.assertIn("fc.weight.int4_g32", keys)
                self.assertIn("layers.0.self_attn.qkv_proj.weight.int4_g32", keys)
                self.assertIn("layers.0.self_attn.qkv_proj.weight.int4_g32_sc", keys)
                self.assertIn("layers.0.mlp.gu_proj.weight.int4_g32", keys)
                self.assertIn("layers.0.attention_conv.kernel_projection.weight.kp_int4_g32", keys)
                self.assertIn("layers.0.attention_conv.kernel_projection.weight.kp_int4_g64", keys)
                self.assertIn("layers.0.attention_conv.kernel_projection.weight.kp_int8", keys)
                self.assertEqual(
                    r.get_tensor("layers.0.self_attn.qkv_proj.weight.int4_g32_sc").shape,
                    (h // 32, q_dim + 2 * kv_dim),
                )
                self.assertEqual(
                    r.get_tensor("layers.0.attention_conv.kernel_projection.weight.kp_int4_g32_sc").shape,
                    (h // 32, 4 * g_c),
                )


if __name__ == "__main__":
    unittest.main()

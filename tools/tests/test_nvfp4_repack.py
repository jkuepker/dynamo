import unittest
import numpy as np

from tools.common.dtypes import f32_to_fp4_e2m1, fp4_e2m1_to_f32, quantize_nvfp4, dequant_nvfp4, quantize_fp8_per_row
from tools.packers.inkling2.nvfp4_repack import (
    align_k_pad,
    deinterleave_w13,
    dequant_mxfp8_expert,
    dequant_nvfp4_expert,
    effective_nvfp4_global_scale,
    moe_repack_rows,
    moe_unpack_rows,
    pack_sconv_lag_major,
    permute_experts,
    reinterleave_w13,
    repack_relproj,
)


class TestNvfp4Repack(unittest.TestCase):
    def test_deinterleave_roundtrip(self) -> None:
        rng = np.random.default_rng(1)
        w = rng.integers(0, 255, size=(4, 16, 32), dtype=np.uint8)
        de = deinterleave_w13(w)
        np.testing.assert_array_equal(de[:, :8], w[:, 0::2])
        np.testing.assert_array_equal(de[:, 8:], w[:, 1::2])
        np.testing.assert_array_equal(reinterleave_w13(de), w)

    def test_moe_repack_rows_inkling_shapes(self) -> None:
        rng = np.random.default_rng(2)
        # Test exact Inkling-2-Mini gate_up (I=1152, K/2=1152, scales=144) and down (D=2304, I/2=576, scales=72).
        for shape, rows, lanes, chunk in [
            ((2, 16, 1152), 4, 8, 16),
            ((2, 16, 144), 4, 8, 2),
            ((2, 16, 576), 8, 4, 16),
            ((2, 16, 72), 8, 4, 2),
        ]:
            arr = rng.integers(0, 255, size=shape, dtype=np.uint8)
            rep = moe_repack_rows(arr, rows=rows, lanes=lanes, chunk=chunk)
            self.assertEqual(rep.shape, arr.shape)
            restored = moe_unpack_rows(rep, rows=rows, lanes=lanes, chunk=chunk)
            np.testing.assert_array_equal(restored, arr)

    def test_e2m1_ties_and_fouroversix_mae(self) -> None:
        ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.0, -0.75, -1.75, -3.5], dtype=np.float32)
        codes = f32_to_fp4_e2m1(ties)
        vals = fp4_e2m1_to_f32(codes)
        expected = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 0.0, -1.0, -2.0, -4.0], dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        self.assertEqual(int(codes[7]), 0)  # -0.0 maps to code 0

        rng = np.random.default_rng(3)
        w = rng.normal(0.0, 0.04, size=(32, 64)).astype(np.float32)
        p_mae, s_mae, g_mae = quantize_nvfp4(w, fouroversix_mae=True)
        p_rtn, s_rtn, g_rtn = quantize_nvfp4(w, fouroversix_mae=False)
        mae_46 = float(np.mean(np.abs(w - dequant_nvfp4(p_mae, s_mae, float(g_mae)))))
        mae_6 = float(np.mean(np.abs(w - dequant_nvfp4(p_rtn, s_rtn, float(g_rtn)))))
        self.assertLessEqual(mae_46, mae_6)

    def test_nvfp4_ulp_order_and_mxfp8(self) -> None:
        amax = np.float32(0.37123456)
        s = effective_nvfp4_global_scale(amax, np.float32(2688.0))
        expected = np.float32((amax * np.float32(2688.0)) / np.float32(2688.0) / np.float32(2688.0))
        self.assertEqual(s.view(np.uint32), expected.view(np.uint32))

        # Smoke test dequant_nvfp4_expert & dequant_mxfp8_expert
        rng = np.random.default_rng(4)
        w = rng.normal(0.0, 0.03, size=(8, 64)).astype(np.float32)
        p, bs, gs = quantize_nvfp4(w, fouroversix_mae=True)
        dq = dequant_nvfp4_expert(p, bs, float(np.float32(gs) * np.float32(2688.0)))
        self.assertEqual(dq.shape, w.shape)

        # MXFP8 1x32 UE8M0
        w_e4, _ = quantize_fp8_per_row(w)
        ue = np.full((8, 2), 127, dtype=np.uint8)
        dq_mx = dequant_mxfp8_expert(w_e4, ue)
        self.assertEqual(dq_mx.shape, w.shape)

    def test_permute_experts_and_misc_repack(self) -> None:
        rng = np.random.default_rng(5)
        e, d, inter = 8, 16, 12
        gate_w = rng.normal(size=(e, d)).astype(np.float32)
        gate_b = rng.normal(size=e).astype(np.float32)
        w13 = rng.integers(0, 255, size=(e, 2 * inter, d), dtype=np.uint8)
        s13 = rng.integers(0, 255, size=(e, 2 * inter, 1), dtype=np.uint8)
        w2 = rng.integers(0, 255, size=(e, d, inter), dtype=np.uint8)
        s2 = rng.integers(0, 255, size=(e, d, 1), dtype=np.uint8)

        order = np.array([3, 0, 7, 2, 1, 5, 4, 6])
        perm = permute_experts(order, gate_w, gate_b, w13, s13, w2, s2)
        x = rng.normal(size=d).astype(np.float32)
        logits_orig = gate_w @ x + gate_b
        logits_perm = perm["gate_weight"] @ x + perm["gate_bias"]
        self.assertAlmostEqual(float(np.max(logits_orig)), float(np.max(logits_perm)), places=5)
        top_orig = int(np.argmax(logits_orig))
        top_perm = int(np.argmax(logits_perm))
        np.testing.assert_array_equal(w13[top_orig], perm["w13"][top_perm])

        rel = repack_relproj(np.arange(16 * 12).reshape(16, 12), align_d_rel=16)
        self.assertEqual(rel.shape, (12, 16))
        sconv_in = np.arange(16 * 4).reshape(16, 1, 4)
        sconv_lag = pack_sconv_lag_major(sconv_in)
        self.assertEqual(sconv_lag.shape, (4, 16))
        np.testing.assert_array_equal(sconv_lag[0], sconv_in[:, 0, 3])
        np.testing.assert_array_equal(sconv_lag[3], sconv_in[:, 0, 0])
        self.assertEqual(align_k_pad(np.zeros((4, 10)), 16).shape, (4, 16))


if __name__ == "__main__":
    unittest.main()

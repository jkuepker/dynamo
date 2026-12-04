import unittest
import numpy as np

from tools.common.dtypes import bf16_u16_to_f32, dequant_fp8_per_row, dequant_nvfp4, f32_to_bf16_u16, quantize_fp8_per_row, quantize_nvfp4
from tools.packers.inkling2.quant_attn import (
    Nvfp4LinearTensor,
    PerRowFp8Tensor,
    _block_hessian_loss,
    _prepare_block16_hessians,
    accumulate_pooled_hessian,
    compute_awq_channel_scales,
    fold_awq_into_rmsnorm,
    quantize_in_proj_per_row_fp8,
    quantize_mixed_layer_attn,
    quantize_nvfp4_gptq,
    reconstruction_mse,
)


class TestQuantAttn(unittest.TestCase):
    def test_per_row_fp8_prevents_sink_dynamic_range_collapse(self) -> None:
        rng = np.random.default_rng(10)
        d = 64
        wq = rng.normal(0.0, 0.5, size=(128, d)).astype(np.float32)
        wsink = rng.normal(0.0, 5e-4, size=(24, d)).astype(np.float32)  # 1000x smaller than wq!

        # Single shared FP8 scale ruins wsink; independent per-row scales keep both crisp.
        per_row = quantize_in_proj_per_row_fp8([wq, wsink])
        dq = dequant_fp8_per_row(per_row.codes, per_row.scales)
        sink_rel_err = np.linalg.norm(dq[128:] - wsink) / np.linalg.norm(wsink)
        self.assertLess(sink_rel_err, 0.04)

    def test_awq_fold_into_rmsnorm_preserves_linear_output(self) -> None:
        rng = np.random.default_rng(20)
        d = 128
        norm_u16 = f32_to_bf16_u16(rng.uniform(0.5, 2.0, size=d).astype(np.float32))
        w1 = rng.normal(0.0, 0.05, size=(64, d)).astype(np.float32)
        w2 = rng.normal(0.0, 0.05, size=(32, d)).astype(np.float32)
        # Inject an extreme outlier activation channel at index 7
        act_mean = np.ones(d, dtype=np.float32)
        act_mean[7] = 50.0
        s = compute_awq_channel_scales([w1, w2], act_mean, alpha=0.5)
        self.assertGreater(s[7], s[0] * 3.0)

        norm_new, [w1_new, w2_new] = fold_awq_into_rmsnorm(norm_u16, [w1, w2], s)
        x = rng.normal(0.0, 1.0, size=(8, d)).astype(np.float32)
        x[:, 7] *= 50.0
        x_norm = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)

        y_ref = (x_norm * bf16_u16_to_f32(norm_u16)[None, :]) @ w1.T
        y_new = (x_norm * bf16_u16_to_f32(norm_new)[None, :]) @ w1_new.T
        np.testing.assert_allclose(y_new, y_ref, atol=2e-2, rtol=1e-2)

    def test_mixed_layer_attn_and_pooled_hessian(self) -> None:
        rng = np.random.default_rng(30)
        d = 64
        tensors = {
            "attn_norm.weight": f32_to_bf16_u16(np.ones(d, dtype=np.float32)),
            "attn.wq_du.weight": f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(64, d)).astype(np.float32)),
            "attn.gate_attn.weight": f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(64, d)).astype(np.float32)),
            "attn.wk_dv.weight": f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(32, d)).astype(np.float32)),
            "attn.wv_dv.weight": f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(32, d)).astype(np.float32)),
            "attn.wo_ud.weight": f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(d, 64)).astype(np.float32)),
            "attn.wr_du.weight": f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(16, d)).astype(np.float32)),
            "attn.attn_sink_proj.weight": f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(8, d)).astype(np.float32)),
            "attn.k_sconv.weight_proj": f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(16, d)).astype(np.float32)),
        }
        awq_s = compute_awq_channel_scales(
            [bf16_u16_to_f32(tensors["attn.wq_du.weight"])],
            np.ones(d, dtype=np.float32),
        )
        q_res = quantize_mixed_layer_attn(tensors, is_local=False, awq_scales=awq_s)
        self.assertIsInstance(q_res["attn.wq_du.weight"], Nvfp4LinearTensor)
        self.assertIsInstance(q_res["attn.wr_du.weight"], PerRowFp8Tensor)
        self.assertIsInstance(q_res["attn.k_sconv.weight_proj"], PerRowFp8Tensor)
        self.assertLess(reconstruction_mse(tensors["attn.wr_du.weight"], q_res["attn.wr_du.weight"]), 0.04)
        self.assertLess(reconstruction_mse(tensors["attn.wq_du.weight"], q_res["attn.wq_du.weight"]), 0.12)

        H = accumulate_pooled_hessian([rng.normal(size=(16, d)) for _ in range(3)])
        self.assertEqual(H.shape, (d, d))
        self.assertTrue(np.all(np.linalg.eigvalsh(H) > 0.0))

    def test_block16_cholesky_gptq_upper_triangular_and_lowers_hessian_mse(self) -> None:
        rng = np.random.default_rng(42)
        rows, k = 128, 64
        nb = k // 16
        w = rng.normal(0.0, 0.08, size=(rows, k)).astype(np.float32)

        # Build strongly correlated 16x16 block Hessians X^T X
        hess_blocks = np.zeros((nb, 16, 16), dtype=np.float64)
        for b in range(nb):
            z = rng.normal(0.0, 1.0, size=(256, 4))
            mix = rng.normal(0.0, 1.0, size=(4, 16))
            xb = z @ mix + 0.15 * rng.normal(0.0, 1.0, size=(256, 16))
            hess_blocks[b] = (xb.T @ xb) / 256.0

        w_blocks = w.reshape(rows, nb, 16)
        chol_l, gptq_u, _, _, has_off_diag = _prepare_block16_hessians(
            w_blocks, hess_blocks, act_rms=None, damping=0.015
        )
        self.assertTrue(has_off_diag)
        # Strict upper triangle of gptq_u must be non-zero, and strict lower triangle must be zero
        self.assertGreater(float(np.max(np.abs(np.triu(gptq_u, k=1)))), 0.1)
        self.assertEqual(float(np.max(np.abs(np.tril(gptq_u, k=-1)))), 0.0)

        p_rtn, bs_rtn, gs_rtn = quantize_nvfp4(w, fouroversix_mae=True)
        w_rtn = dequant_nvfp4(p_rtn, bs_rtn, float(gs_rtn)).reshape(rows, nb, 16)
        loss_rtn = float(np.sum(_block_hessian_loss(w_blocks - w_rtn, chol_l)))

        p_gptq, bs_gptq, gs_gptq = quantize_nvfp4_gptq(w, hessian_blocks=hess_blocks)
        w_gptq = dequant_nvfp4(p_gptq, bs_gptq, float(gs_gptq)).reshape(rows, nb, 16)
        loss_gptq = float(np.sum(_block_hessian_loss(w_blocks - w_gptq, chol_l)))

        self.assertLess(loss_gptq, loss_rtn)


if __name__ == "__main__":
    unittest.main()

import unittest
import numpy as np

from tools.packers.inkling2.dspark_pack import (
    eval_draft_head_agreement,
    fold_markov_head,
    markov_rollout_reference,
    pack_dspark_quantized,
    softcap_logits,
)
from tools.common.dtypes import bf16_u16_to_f32, f32_to_bf16_u16


class TestDSparkPack(unittest.TestCase):
    def test_fold_and_top64_markov_rollout(self) -> None:
        rng = np.random.default_rng(101)
        v_pad, v_real, h, rank = 300, 256, 32, 16
        unembed_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(v_pad, h)).astype(np.float32))
        ho_w_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(h, rank)).astype(np.float32))
        ho_b_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.05, size=h).astype(np.float32))
        rnn_w_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(3 * rank, 2 * rank + 2 * h)).astype(np.float32))
        rnn_b_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.05, size=3 * rank).astype(np.float32))
        w1_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(v_pad, rank)).astype(np.float32))

        folded = fold_markov_head(
            unembed_u16, ho_w_u16, ho_b_u16, rnn_w_u16, rnn_b_u16, unpadded_vocab=v_real, chunk_rows=64
        )
        self.assertEqual(folded.fold_w_u16.shape, (v_real, rank))
        self.assertEqual(folded.fold_bias_f32.shape, (v_real,))

        # Compare folded matrix against explicit (latent @ hidden_out.T + b) @ unembed[:v_real].T
        latent = rng.normal(0.0, 0.5, size=rank).astype(np.float32)
        u_f = bf16_u16_to_f32(unembed_u16[:v_real])
        direct = u_f @ (bf16_u16_to_f32(ho_w_u16) @ latent + bf16_u16_to_f32(ho_b_u16))
        via_fold = bf16_u16_to_f32(folded.fold_w_u16) @ latent + folded.fold_bias_f32
        np.testing.assert_allclose(via_fold, direct, atol=2e-2, rtol=2e-2)

        # Verify top-64 candidate rollout matches full-vocab rollout cleanly when base signal peaks strongly
        h_blk = rng.normal(0.0, 0.5, size=(7, h)).astype(np.float32)
        # Boost row 0 logit strongly so Markov bias cannot pull an outsider from tail >64
        h_blk[0] = u_f[42] * 5.0
        f_rnn = rng.normal(0.0, 0.2, size=h).astype(np.float32)
        tok_full, _ = markov_rollout_reference(5, h_blk, f_rnn, u_f, w1_u16, folded, top_cand=None)
        tok_64, _ = markov_rollout_reference(5, h_blk, f_rnn, u_f, w1_u16, folded, top_cand=64)
        self.assertEqual(int(tok_full[0]), int(tok_64[0]))

        # Verify softcap monotonicity and asymptotic bound <= 30.0
        capped = softcap_logits(np.array([-500.0, 0.0, 15.0, 500.0], dtype=np.float32))
        self.assertTrue(np.all(np.abs(capped) <= 30.0001))
        self.assertTrue(np.all(np.diff(capped) > 0))

    def test_pack_dspark_quantized_and_draft_head_agreement(self) -> None:
        rng = np.random.default_rng(202)
        v, h, rank = 256, 64, 16
        unembed_u16 = f32_to_bf16_u16(rng.normal(0.0, 0.15, size=(v, h)).astype(np.float32))
        mtp = {
            "layers.0.self_attn.q_proj.weight": f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(64, h)).astype(np.float32)),
            "layers.0.mlp.gate_proj.weight": f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(128, h)).astype(np.float32)),
            "layers.0.input_layernorm.weight": f32_to_bf16_u16(np.ones(h, dtype=np.float32)),
            "markov_head.hidden_out.weight": f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(h, rank)).astype(np.float32)),
            "markov_head.hidden_out.bias": f32_to_bf16_u16(np.zeros(h, dtype=np.float32)),
            "markov_head.rnn_proj.weight": f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(3 * rank, 2 * rank + 2 * h)).astype(np.float32)),
            "markov_head.rnn_proj.bias": f32_to_bf16_u16(np.zeros(3 * rank, dtype=np.float32)),
        }
        bundle = pack_dspark_quantized(mtp, unembed_u16, mode="nvfp4", quantize_draft_head=True)
        self.assertIsNotNone(bundle.draft_head)
        # Norm stays BF16, linear weight becomes Nvfp4LinearTensor
        self.assertIsInstance(bundle.tensors["layers.0.input_layernorm.weight"], np.ndarray)
        self.assertNotIsInstance(bundle.tensors["layers.0.mlp.gate_proj.weight"], np.ndarray)

        # Build aligned hidden queries correlated with specific vocab rows to model real LM confidence
        u_f = bf16_u16_to_f32(unembed_u16)
        chosen = rng.integers(0, v, size=32)
        h_q = (u_f[chosen] * 2.5 + rng.normal(0.0, 0.1, size=(32, h))).astype(np.float32)
        top1, in_top64 = eval_draft_head_agreement(h_q, unembed_u16, bundle.draft_head, top_k=64)
        self.assertGreaterEqual(top1, 0.90)
        self.assertEqual(in_top64, 1.0)


if __name__ == "__main__":
    unittest.main()

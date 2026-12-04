import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from tools.eval.verify_golden import (
    DEFAULT_GOLDEN_DIR,
    check_gate,
    compare_topk_to_full_logits,
    compare_topk_to_topk_dict,
    evaluate_offline_dump,
    resolve_golden_path,
)


class TestVerifyGolden(unittest.TestCase):
    def test_kl21_exact_and_perturbed_full_logits(self) -> None:
        # True vocab logits over V=64, take exact top-20 reference logprobs.
        rng = np.random.default_rng(7)
        true_logits = rng.normal(0.0, 1.5, size=(64,)).astype(np.float32)
        true_logits[11] = 10.0  # strong confident winner (p1 - p2 >= 0.5)
        m = float(np.max(true_logits))
        lse = m + np.log(np.sum(np.exp(true_logits - m)))
        log_probs = true_logits - lse
        top20 = np.argsort(-log_probs)[:20].astype(np.int32)
        top20_lps = log_probs[top20].astype(np.float32)

        exact = compare_topk_to_full_logits(top20, top20_lps, true_logits)
        self.assertTrue(exact.top1)
        self.assertEqual(exact.overlap, 5)
        self.assertLess(exact.kl21, 1e-10)
        self.assertLess(exact.kl, 1e-10)
        self.assertTrue(exact.confident)
        self.assertFalse(exact.nonfinite)

        noisy_logits = true_logits + rng.normal(0.0, 0.02, size=(64,)).astype(np.float32)
        noisy = compare_topk_to_full_logits(top20, top20_lps, noisy_logits)
        self.assertTrue(noisy.top1)
        self.assertGreater(noisy.kl21, 0.0)
        self.assertLess(noisy.kl21, 1e-3)

        bad_logits = true_logits.copy()
        bad_logits[5] = np.nan
        bad = compare_topk_to_full_logits(top20, top20_lps, bad_logits)
        self.assertTrue(bad.nonfinite)
        self.assertEqual(bad.kl21, float("inf"))

    def test_topk_sparse_dict_missing_token_floor_and_gates(self) -> None:
        probs = np.linspace(0.5, 0.005, 20)
        probs /= np.sum(probs) * 1.02  # leave ~2% tail
        ref_ids = np.arange(20, dtype=np.int32)
        ref_lps = np.log(probs).astype(np.float32)

        exact_dict = {int(i): float(lp) for i, lp in zip(ref_ids, ref_lps)}
        st_exact = compare_topk_to_topk_dict(ref_ids, ref_lps, exact_dict)
        self.assertTrue(st_exact.top1)
        self.assertLess(st_exact.kl21, 1e-10)
        self.assertEqual(st_exact.missing_tokens, 0)

        # Drop rank-19 token cleanly and verify bounded tail allocation
        partial_dict = {int(i): float(lp) for i, lp in zip(ref_ids[:-1], ref_lps[:-1])}
        st_miss = compare_topk_to_topk_dict(ref_ids, ref_lps, partial_dict)
        self.assertEqual(st_miss.missing_tokens, 1)
        self.assertTrue(st_miss.top1)

        ok_g2, _ = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.003, "top1_pct": 99.0, "confident_misses": 1},
            gate="g2",
            tier="short",
        )
        self.assertTrue(ok_g2)
        fail_g2_kl, reasons_kl = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.005, "top1_pct": 98.0, "confident_misses": 0},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_kl)
        self.assertIn("g2/short", reasons_kl[0])

        # Enforce default G2 confident-miss & min-top1 limits and G3 4k=1.40e-2 ceiling.
        fail_g2_miss, reasons_miss = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.002, "top1_pct": 99.0, "confident_misses": 2},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_miss)
        self.assertIn("confident_misses=2 > 1", reasons_miss[0])

        fail_g2_top1, reasons_top1 = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.002, "top1_pct": 96.5, "confident_misses": 0},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_top1)
        self.assertIn("96.50% < 97.00%", reasons_top1[0])

        fail_g3_4k, reasons_4k = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.015, "top1_pct": 95.0, "confident_misses": 5},
            gate="g3",
            tier="4k",
        )
        self.assertFalse(fail_g3_4k)
        self.assertIn("0.015 > 0.014 (g3/4k)", reasons_4k[0])

        # Verify resolve_golden_path never falls back silently to short when long/4k is absent.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "inkling2-mini-vllm-short-top20.safetensors").write_bytes(b"stub")
            with self.assertRaises(FileNotFoundError):
                resolve_golden_path(None, "long", tdp, gate="g3")
            with self.assertRaises(FileNotFoundError):
                resolve_golden_path(None, "4k", DEFAULT_GOLDEN_DIR, gate="g2")

    def test_offline_dump_evaluation_full_and_json_prompt_logprobs(self) -> None:
        rng = np.random.default_rng(11)
        t_rows, vocab = 6, 32
        logits = rng.normal(0.0, 1.5, size=(t_rows, vocab)).astype(np.float32)
        lse = np.log(np.sum(np.exp(logits - np.max(logits, axis=1, keepdims=True)), axis=1, keepdims=True)) + np.max(logits, axis=1, keepdims=True)
        lps = logits - lse
        t_ids = np.argsort(-lps, axis=1)[:, :20].astype(np.int32)
        t_lps = np.take_along_axis(lps, t_ids, axis=1).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            golden_p = tdp / "inkling2-mini-vllm-short-top20.safetensors"
            save_file(
                {"ids_0": np.arange(t_rows, dtype=np.int32), "topk_ids_0": t_ids, "topk_logprobs_0": t_lps},
                golden_p,
                metadata={"prompts": json.dumps([{"name": "unit_0"}])},
            )
            dump_st = tdp / "dump.safetensors"
            save_file({"logits_0": logits}, dump_st)
            tot, prompts = evaluate_offline_dump(golden_p, dump_st)
            self.assertEqual(tot.n, t_rows)
            self.assertLess(tot.summary()["mean_kl21"], 1e-12)
            self.assertEqual(prompts[0].greedy_match_len, t_rows)

            # JSON row_offset=1 format matching PromptLogprobsResult
            json_p = tdp / "dump.json"
            json_rows = [None] + [{str(int(k)): float(v) for k, v in zip(t_ids[r], t_lps[r])} for r in range(t_rows - 1)]
            json_p.write_text(json.dumps({"prompts": [{"row_offset": 1, "rows": json_rows}]}))
            tot_j, _ = evaluate_offline_dump(golden_p, json_p)
            self.assertEqual(tot_j.n, t_rows - 1)
            self.assertLess(tot_j.summary()["mean_kl21"], 1e-10)

    def test_real_golden_schema_loads_if_present(self) -> None:
        if not DEFAULT_GOLDEN_DIR.exists():
            self.skipTest("intarsiaml golden dir not present")
        for ps in ("short", "long"):
            p_g2 = resolve_golden_path(None, ps, DEFAULT_GOLDEN_DIR, gate="g2")
            self.assertIn("oracle", str(p_g2))
            self.assertTrue(p_g2.exists())
        for ps in ("short", "long", "4k"):
            p_g3 = resolve_golden_path(None, ps, DEFAULT_GOLDEN_DIR, gate="g3")
            self.assertIn("vllm", str(p_g3))
            self.assertTrue(p_g3.exists())


if __name__ == "__main__":
    unittest.main()

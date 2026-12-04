import json
from pathlib import Path
import tempfile
import unittest

from tools.eval.bench_ab import (
    analyze_paired_abba,
    classify_prefill_regimes,
    parse_macmon_jsonl,
    summarize_macmon,
)


class TestBenchAB(unittest.TestCase):
    def test_paired_abba_drops_cycle0_and_detects_gain(self) -> None:
        # Cycle 0 has toxic outlier warmup; cycles 1..5 have linear thermal drift (~5% slow-down)
        # while B consistently runs +6% faster per cycle.
        records = [
            {"cycle": 0, "arm": "A", "decode_tok_s": 50.0},
            {"cycle": 0, "arm": "B", "decode_tok_s": 400.0},
        ]
        for c in range(1, 6):
            drift = 1.0 - 0.015 * (c - 1)
            base = 200.0 * drift
            records.extend(
                [
                    {"cycle": c, "arm": "A", "decode_tok_s": base},
                    {"cycle": c, "arm": "B", "decode_tok_s": base * 1.06},
                    {"cycle": c, "arm": "B", "decode_tok_s": base * 1.061},
                    {"cycle": c, "arm": "A", "decode_tok_s": base * 0.999},
                ]
            )
        res = analyze_paired_abba(records, metric="decode_tok_s", higher_is_better=True, drop_cycle0=True)
        self.assertEqual(res["cycles_used"], 5)
        self.assertEqual(res["b_wins"], 5)
        self.assertTrue(res["significant_95"])
        self.assertAlmostEqual(res["gmean_b_over_a"], 1.061, places=2)
        self.assertGreater(res["ci95_low"], 1.04)

    def test_macmon_jsonl_parsing_burst_vs_clamped(self) -> None:
        sample_lines = "\n".join(
            [
                json.dumps({"all_power": 18.0, "gpu_power": 4.0, "cpu_power": 5.0, "sys_power": 9.0, "gpu_usage": [900, 0.01], "temp": {"gpu_temp_avg": 48.0}}),
                json.dumps({"all_power": 102.0, "gpu_power": 78.0, "cpu_power": 9.0, "sys_power": 15.0, "gpu_usage": [1617, 0.99], "temp": {"gpu_temp_avg": 62.0}}),
                json.dumps({"all_power": 139.0, "gpu_power": 82.0, "cpu_power": 12.0, "sys_power": 45.0, "gpu_usage": [1269, 0.99], "temp": {"gpu_temp_avg": 74.0}}),
                json.dumps({"all_power": 138.0, "gpu_power": 81.0, "cpu_power": 12.0, "sys_power": 45.0, "gpu_usage": [1269, 0.98], "temp": {"gpu_temp_avg": 75.0}}),
            ]
        )
        samples = parse_macmon_jsonl(sample_lines)
        self.assertEqual(len(samples), 4)
        sm = summarize_macmon(samples)
        self.assertEqual(sm["active_count"], 3)
        self.assertEqual(sm["burst_samples"], 1)
        self.assertEqual(sm["clamped_samples"], 2)
        self.assertTrue(sm["power_clamped_suspected"])
        self.assertAlmostEqual(sm["gpu_mhz_max"], 1617.0)

        reg = classify_prefill_regimes(
            [
                {"regime": "burst", "prefill_tok_s": 3100.0},
                {"regime": "sustained", "prefill_tok_s": 2450.0},
            ],
            samples,
        )
        self.assertAlmostEqual(reg["burst_prefill_tok_s"], 3100.0)
        self.assertAlmostEqual(reg["sustained_prefill_tok_s"], 2450.0)

    def test_cli_input_mode_writes_json(self) -> None:
        from tools.eval.bench_ab import main as ab_main

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = tdp / "in.json"
            out = tdp / "out.json"
            inp.write_text(
                json.dumps(
                    [
                        {"cycle": 0, "arm": "A", "decode_ms": 12.0},
                        {"cycle": 0, "arm": "B", "decode_ms": 11.0},
                        {"cycle": 1, "arm": "A", "decode_ms": 10.0},
                        {"cycle": 1, "arm": "B", "decode_ms": 8.0},
                        {"cycle": 2, "arm": "A", "decode_ms": 10.2},
                        {"cycle": 2, "arm": "B", "decode_ms": 8.1},
                    ]
                )
            )
            rc = ab_main(["--input", str(inp), "--metric", "decode_ms", "--lower-is-better", "--json-out", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text())
            self.assertAlmostEqual(data["abba"]["speedup_ratio"], 1.255, places=2)


if __name__ == "__main__":
    unittest.main()

"""Within-process paired ABBA benchmark & M5 Max `macmon pipe -i 250` power-budget telemetry.

Enforces `AGENTS.md` 140 W Adapter Power-Budget Protocol:
  - Captures `macmon pipe -i 250` JSONL (`all_power`, `gpu_power`, `cpu_power`, `sys_power`, `gpu_usage [freq_mhz, util]`).
  - Separates burst prefill windows (~1617 MHz after >= 45s idle cooldown) vs sustained thermally/power clamped windows (~1269 MHz).
  - Evaluates within-process paired ABBA cycles `[A, B, B, A]`, dropping cycle 0 warmup, computing paired log-ratio
    geometric mean and 95% confidence interval for sub-5% kernel/spec A/B validation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any


MACMON_FALLBACK_PATHS = (
    Path.home() / "bin" / "macmon",
    Path("/opt/homebrew/bin/macmon"),
    Path("/usr/local/bin/macmon"),
)


def find_macmon() -> str | None:
    found = shutil.which("macmon")
    if found:
        return found
    for p in MACMON_FALLBACK_PATHS:
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return None


@dataclass(frozen=True)
class MacmonSample:
    all_power_w: float
    gpu_power_w: float
    cpu_power_w: float
    sys_power_w: float
    gpu_freq_mhz: float
    gpu_util: float
    gpu_temp_c: float | None = None
    cpu_temp_c: float | None = None
    timestamp: str | None = None


def parse_macmon_jsonl(text: str) -> list[MacmonSample]:
    samples: list[MacmonSample] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        gu = obj.get("gpu_usage") or [0.0, 0.0]
        temp = obj.get("temp") or {}
        samples.append(
            MacmonSample(
                all_power_w=float(obj.get("all_power", 0.0)),
                gpu_power_w=float(obj.get("gpu_power", 0.0)),
                cpu_power_w=float(obj.get("cpu_power", 0.0)),
                sys_power_w=float(obj.get("sys_power", 0.0)),
                gpu_freq_mhz=float(gu[0]) if len(gu) > 0 else 0.0,
                gpu_util=float(gu[1]) if len(gu) > 1 else 0.0,
                gpu_temp_c=float(temp["gpu_temp_avg"]) if "gpu_temp_avg" in temp else None,
                cpu_temp_c=float(temp["cpu_temp_avg"]) if "cpu_temp_avg" in temp else None,
                timestamp=obj.get("timestamp"),
            )
        )
    return samples


def summarize_macmon(samples: list[MacmonSample]) -> dict[str, Any]:
    if not samples:
        return {"count": 0}
    active = [s for s in samples if s.gpu_util >= 0.05 or s.gpu_power_w >= 5.0]
    tgt = active or samples
    all_p = [s.all_power_w for s in tgt]
    gpu_p = [s.gpu_power_w for s in tgt]
    sys_p = [s.sys_power_w for s in tgt]
    mhz = sorted(s.gpu_freq_mhz for s in tgt)
    temps = [s.gpu_temp_c for s in tgt if s.gpu_temp_c is not None]
    burst = [s for s in tgt if s.gpu_freq_mhz >= 1500.0]
    clamped = [s for s in tgt if 0.0 < s.gpu_freq_mhz <= 1350.0]

    def _pctl(arr: list[float], q: float) -> float:
        idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
        return float(arr[idx])

    return {
        "count": len(samples),
        "active_count": len(active),
        "all_power_mean_w": sum(all_p) / len(all_p),
        "all_power_peak_w": max(all_p),
        "gpu_power_mean_w": sum(gpu_p) / len(gpu_p),
        "gpu_power_peak_w": max(gpu_p),
        "sys_power_mean_w": sum(sys_p) / len(sys_p),
        "sys_power_peak_w": max(sys_p),
        "gpu_mhz_mean": sum(mhz) / len(mhz),
        "gpu_mhz_p10": _pctl(mhz, 0.10),
        "gpu_mhz_p90": _pctl(mhz, 0.90),
        "gpu_mhz_max": max(mhz),
        "gpu_temp_peak_c": max(temps) if temps else None,
        "burst_samples": len(burst),
        "clamped_samples": len(clamped),
        "power_clamped_suspected": len(clamped) > len(burst) and max(all_p) >= 95.0,
    }


def _t_crit_95(df: int) -> float:
    # Exact two-sided 95% Student-t critical values for small cycle counts (df = 1..30), then Z=1.96.
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
    }
    if df <= 0:
        return 1.96
    if df in table:
        return table[df]
    keys = sorted(table.keys())
    if df > keys[-1]:
        return 1.96
    for lo, hi in zip(keys, keys[1:]):
        if lo <= df <= hi:
            return table[lo]
    return 1.96


def analyze_paired_abba(
    records: list[dict[str, Any]],
    metric: str = "decode_tok_s",
    higher_is_better: bool = True,
    drop_cycle0: bool = True,
) -> dict[str, Any]:
    """Evaluate paired ABBA measurements `{cycle, arm ('A'|'B'), <metric>}` dropping cycle 0."""
    by_cycle: dict[int, dict[str, list[float]]] = {}
    for rec in records:
        cyc = int(rec["cycle"])
        if drop_cycle0 and cyc == 0:
            continue
        arm = str(rec["arm"]).upper()
        if arm not in ("A", "B") or metric not in rec:
            continue
        by_cycle.setdefault(cyc, {"A": [], "B": []})[arm].append(float(rec[metric]))

    paired_cycles = sorted(cyc for cyc, arms in by_cycle.items() if arms["A"] and arms["B"])
    if not paired_cycles:
        raise ValueError(f"No valid paired A/B cycles after drop_cycle0={drop_cycle0} for metric={metric}")

    a_means = [sum(by_cycle[c]["A"]) / len(by_cycle[c]["A"]) for c in paired_cycles]
    b_means = [sum(by_cycle[c]["B"]) / len(by_cycle[c]["B"]) for c in paired_cycles]
    ratios = [b / a for a, b in zip(a_means, b_means)]
    log_ratios = [math.log(r) for r in ratios]

    n = len(log_ratios)
    mean_lr = sum(log_ratios) / n
    gmean_ratio = math.exp(mean_lr)
    if n > 1:
        var_lr = sum((x - mean_lr) ** 2 for x in log_ratios) / (n - 1)
        se_lr = math.sqrt(var_lr / n)
        half_w = _t_crit_95(n - 1) * se_lr
    else:
        half_w = 0.0
    ci_low = math.exp(mean_lr - half_w)
    ci_high = math.exp(mean_lr + half_w)

    b_wins = sum(1 for a, b in zip(a_means, b_means) if (b > a if higher_is_better else b < a))
    speedup_ratio = gmean_ratio if higher_is_better else (1.0 / gmean_ratio)
    pct_change = (speedup_ratio - 1.0) * 100.0
    significant = (ci_low > 1.0) if higher_is_better else (ci_high < 1.0)

    return {
        "metric": metric,
        "higher_is_better": higher_is_better,
        "cycles_used": n,
        "drop_cycle0": drop_cycle0,
        "mean_a": sum(a_means) / n,
        "mean_b": sum(b_means) / n,
        "gmean_b_over_a": gmean_ratio,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "speedup_ratio": speedup_ratio,
        "speedup_pct": pct_change,
        "b_wins": b_wins,
        "significant_95": significant,
    }


def classify_prefill_regimes(
    runs: list[dict[str, Any]],
    samples: list[MacmonSample],
) -> dict[str, Any]:
    """Separate burst (first run / high clock >= 1500 MHz) vs sustained clamped prefill runs."""
    burst_runs = [r for r in runs if str(r.get("regime", "")).lower() == "burst"]
    sustained_runs = [r for r in runs if str(r.get("regime", "")).lower() == "sustained"]
    mac_sum = summarize_macmon(samples)
    out: dict[str, Any] = {"macmon": mac_sum}
    if burst_runs:
        vals = [float(r["prefill_tok_s"]) for r in burst_runs if "prefill_tok_s" in r]
        if vals:
            out["burst_prefill_tok_s"] = sum(vals) / len(vals)
    if sustained_runs:
        vals = [float(r["prefill_tok_s"]) for r in sustained_runs if "prefill_tok_s" in r]
        if vals:
            out["sustained_prefill_tok_s"] = sum(vals) / len(vals)
    return out


class MacmonCapture:
    """Context manager running `macmon pipe -i 250` cleanly in background and saving JSONL."""

    def __init__(self, log_path: Path | None, interval_ms: int = 250, require: bool = False) -> None:
        self.log_path = log_path
        self.interval_ms = interval_ms
        self.require = require
        self.proc: subprocess.Popen[str] | None = None
        self.samples: list[MacmonSample] = []

    def __enter__(self) -> "MacmonCapture":
        exe = find_macmon()
        if exe is None:
            if self.require:
                raise FileNotFoundError("macmon binary not found (checked PATH, ~/bin, /opt/homebrew/bin, /usr/local/bin)")
            return self
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [exe, "pipe", "-i", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            out, _ = self.proc.communicate(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, _ = self.proc.communicate()
        if self.log_path is not None:
            self.log_path.write_text(out)
        self.samples = parse_macmon_jsonl(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired within-process ABBA runner + macmon power logger")
    parser.add_argument("--input", type=Path, default=None, help="Existing ABBA JSON records file to analyze")
    parser.add_argument("--bench-bin", type=Path, default=None, help="Path to `dynamo-bench` executable")
    parser.add_argument("--model", type=Path, default=None, help="Path to `.dynamo` bundle when running bench-bin")
    parser.add_argument("--cycles", type=int, default=6, help="Number of ABBA cycles (cycle 0 dropped; default 6)")
    parser.add_argument("--metric", type=str, default="decode_tok_s", help="Metric field to compare")
    parser.add_argument("--lower-is-better", action="store_true", help="Treat smaller values as faster (e.g. latency ms)")
    parser.add_argument("--keep-cycle0", action="store_true", help="Do not drop warmup cycle 0 (not recommended)")
    parser.add_argument("--macmon-log", type=Path, default=None, help="Output JSONL path for `macmon pipe -i 250`")
    parser.add_argument("--existing-macmon", type=Path, default=None, help="Existing macmon JSONL to summarize")
    parser.add_argument("--burst-idle-gap", type=int, default=0, help="Idle seconds before burst trial (protocol: 45)")
    parser.add_argument("--json-out", type=Path, default=None, help="Output summary JSON path")
    parser.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[], help="Extra flags forwarded to dynamo-bench")
    args = parser.parse_args(argv)

    records: list[dict[str, Any]] = []
    samples: list[MacmonSample] = []

    if args.input is not None:
        payload = json.loads(args.input.read_text())
        records = payload if isinstance(payload, list) else payload.get("abba_records", payload.get("records", []))
    elif args.bench_bin is not None:
        if args.model is None:
            parser.error("--model is required when running --bench-bin")
        if args.burst_idle_gap > 0:
            time.sleep(args.burst_idle_gap)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_json = Path(tf.name)
        try:
            extra = args.extra_args[1:] if args.extra_args and args.extra_args[0] == "--" else args.extra_args
            cmd = [
                str(args.bench_bin),
                "--model", str(args.model),
                "--mode", "speed",
                "--abba",
                "--cycles", str(args.cycles),
                "--json-out", str(tmp_json),
                *extra,
            ]
            with MacmonCapture(args.macmon_log) as mc:
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    return proc.returncode
            samples = mc.samples
            payload = json.loads(tmp_json.read_text())
            records = payload.get("abba_records", payload.get("records", []))
        finally:
            tmp_json.unlink(missing_ok=True)
    else:
        parser.error("Provide --input <json> or --bench-bin <path>")

    if args.existing_macmon is not None and args.existing_macmon.exists():
        samples = parse_macmon_jsonl(args.existing_macmon.read_text())

    stats = analyze_paired_abba(
        records,
        metric=args.metric,
        higher_is_better=not args.lower_is_better,
        drop_cycle0=not args.keep_cycle0,
    )
    regimes = classify_prefill_regimes(records, samples)
    result = {"abba": stats, **regimes}

    print(
        f"ABBA metric={stats['metric']} cycles={stats['cycles_used']} "
        f"mean_A={stats['mean_a']:.3f} mean_B={stats['mean_b']:.3f} "
        f"ratio(B/A)={stats['gmean_b_over_a']:.4f} 95%CI=[{stats['ci95_low']:.4f}, {stats['ci95_high']:.4f}] "
        f"speedup={stats['speedup_pct']:+.2f}% wins={stats['b_wins']}/{stats['cycles_used']} "
        f"sig={stats['significant_95']}"
    )
    if regimes["macmon"].get("count", 0) > 0:
        mm = regimes["macmon"]
        print(
            f"MACMON samples={mm['count']} all_power(mean/peak)={mm['all_power_mean_w']:.1f}/{mm['all_power_peak_w']:.1f}W "
            f"gpu_mhz(mean/max)={mm['gpu_mhz_mean']:.0f}/{mm['gpu_mhz_max']:.0f} "
            f"burst={mm['burst_samples']} clamped={mm['clamped_samples']}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

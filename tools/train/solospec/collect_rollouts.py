"""Collect SoloSpec on-policy rollouts: diverse non-BetterBench prompt corpus (8 domains) + `dynamo-bench` dump invocation.

    python -m tools.train.solospec.collect_rollouts --target t.dynamo --drafter nd16.dynamo --tokenizer-dir tok/ \
        --out-dir run1 --n-prompts 4000            # runs `--mode nd16-rollout-dump` then `--mode tap-dump`
    ... --dry-run                                  # only print the commands

Prompts come from `gen_onpolicy_corpus.build_prompts` (code / math / json_api / diff_edit / summarization / logic / prose /
chat) and are leakage-checked against `tools/eval` and `/opt/code/betterbench` (n-gram overlap) before anything runs.
`nd16-rollout-dump` shards (`<out>/rollouts/shard_NNNN/manifest.json`, format `nd16_rollout_v1`) feed `train_litetree.py`;
`tap-dump` shards feed `train_nd16_solospec.py` (`nax_draft16_taps_v1`).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.train.nax_draft16 import gen_onpolicy_corpus as gc  # noqa: E402

DOMAINS = tuple(gc.CATEGORY_WEIGHTS)  # 8 domains
MODES = ("nd16-rollout-dump", "tap-dump")


def build_corpus(n_prompts: int = 4000, seed: int = 0) -> list[dict[str, str]]:
    """`[{"prompt": chat-templated user turn (assistant open), "kind": category, "user": raw}]`, unique, domain-balanced.

    For `n_prompts` > 1200 the (seeded) generator is called with growing seeds and de-duplicated, so large corpora stay unique."""
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    s = seed
    while len(rows) < n_prompts:
        need = n_prompts - len(rows)
        for r in gc.build_prompts(max(need, len(DOMAINS) * 4), seed=s):
            key = gc.normalize(r["user"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "prompt": f"<|im_start|>user\n{r['user']}<|im_end|>\n<|im_start|>assistant\n",
                    "kind": gc.category_of(r["kind"]),
                    "user": r["user"],
                }
            )
            if len(rows) >= n_prompts:
                break
        s += 1_000_003
        if s - seed > 50 * 1_000_003:
            raise RuntimeError(f"could only build {len(rows)} unique prompts (< {n_prompts}); enlarge the prompt banks")
    return rows


def check_corpus_leakage(
    rows: Sequence[dict[str, str]], extra_roots: Sequence[str | Path] = (), *, no_default_leak_roots: bool = False
) -> None:
    """Raise `gen_onpolicy_corpus.LeakageError` when a prompt overlaps benchmark data (BetterBench / `tools/eval`)."""
    roots = list(extra_roots) + ([] if no_default_leak_roots else gc.default_leak_roots())
    if roots:
        gc.check_leakage([r["user"] for r in rows], roots)


def write_corpus(rows: Sequence[dict[str, str]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "kind": r["kind"]}, ensure_ascii=False) + "\n")


def bench_command(
    mode: str,
    target: str | Path,
    drafter: str | Path | None,
    prompts_file: str | Path,
    out_dir: str | Path,
    *,
    bench_bin: str = "dynamo-bench",
    tokenizer_dir: str | Path | None = None,
    max_prompt_tokens: int = 0,
    gen: int = 512,
    skip_existing: bool = True,
) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    cmd = [bench_bin, "--model", str(target), "--mode", mode, "--prompts-file", str(prompts_file), "--out", str(out_dir)]
    if drafter is not None:
        cmd += ["--spec", "nax-draft-16", "--draft-model", str(drafter)]
    if tokenizer_dir is not None:
        cmd += ["--tokenizer-dir", str(tokenizer_dir)]
    if max_prompt_tokens > 0:
        cmd += ["--max-prompt-tokens", str(int(max_prompt_tokens))]
    if mode == "nd16-rollout-dump":
        cmd += ["--gen", str(int(gen))]
    if skip_existing:
        cmd += ["--skip-existing"]
    return cmd


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the SoloSpec prompt corpus and run dynamo-bench rollout / tap dumps")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target", required=True, help="target `.dynamo` bundle")
    ap.add_argument("--drafter", default=None, help="NAX-Draft-16 `.dynamo` (needed for nd16-rollout-dump)")
    ap.add_argument("--tokenizer-dir", default=None)
    ap.add_argument("--bench-bin", default="dynamo-bench")
    ap.add_argument("--n-prompts", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--max-prompt-tokens", type=int, default=0)
    ap.add_argument("--modes", default=",".join(MODES), help="comma list of: " + ", ".join(MODES))
    ap.add_argument("--leak-root", action="append", default=[])
    ap.add_argument("--no-default-leak-roots", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="write the corpus and print the commands only")
    args = ap.parse_args(argv)

    rows = build_corpus(args.n_prompts, args.seed)
    check_corpus_leakage(rows, args.leak_root, no_default_leak_roots=args.no_default_leak_roots)
    out = Path(args.out_dir)
    corpus = out / "corpus.jsonl"
    write_corpus(rows, corpus)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"[collect] {len(rows)} prompts -> {corpus}  domains={counts}", flush=True)

    for mode in [m for m in args.modes.split(",") if m]:
        if mode == "nd16-rollout-dump" and args.drafter is None:
            raise SystemExit("--drafter is required for nd16-rollout-dump")
        sub = "rollouts" if mode == "nd16-rollout-dump" else "taps"
        cmd = bench_command(
            mode, args.target, args.drafter if mode == "nd16-rollout-dump" else None, corpus, out / sub,
            bench_bin=args.bench_bin, tokenizer_dir=args.tokenizer_dir, max_prompt_tokens=args.max_prompt_tokens, gen=args.gen,
        )
        print("[collect] " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Qwen4 `T = 0` speculative-decoding parity helper for `scripts/p6_parity_35b.sh` (spec §5.3 P1b, §3.6 G1).

Pure stdlib (no numpy / torch); runs under any python3. Subcommands:

  canon-hash  <dump.json>...        SHA-256 of `dynamo-bench --mode golden-dump --json-out` files with the
                                    nondeterministic wall-clock fields (`eval_ms`) stripped: G1 determinism identity.
  gen         --url U --model M --out F   Send the 10 fixed diverse prompts at `temperature: 0` (fixed `max_tokens`)
                                    to `<url>/chat/completions`, save text / token ids / finish reasons as JSON.
  compare     A.json B.json [...]   Require 100% (10/10) exact identity of every record across all files (0-bit:
                                    text, token ids when the server returns them, finish_reason, completion_tokens).
  metrics     --url U --expect absent|present [--require-draft-tokens]
                                    Prometheus `/metrics` contract: `off` => NO `vllm:spec_decode_*` and NO
                                    `dynamo_dflash2_*` lines at all; spec on => both families present
                                    (`dynamo_dflash2_{draft,accepted}_tokens_total`, and draft tokens > 0 on request).

Exit codes: 0 pass, 1 contract/identity failure, 2 usage / transport error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Ten diverse prompts: prose, code, arithmetic, copy-heavy / repetitive (stresses the suffix-automaton tier),
# structured output, list continuation, translation, multi-turn style, long-ish context, and a short one.
_REPEAT_BLOCK = "The quick brown fox jumps over the lazy dog. " * 6
PROMPTS: list[str] = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "What is 17 * 23 + 144 / 12? Show the arithmetic step by step.",
    "Repeat the following text exactly twice, then summarize it in five words:\n" + _REPEAT_BLOCK,
    "List the first twelve prime numbers separated by commas, then state their sum.",
    "Translate into French and German: 'The meeting has been moved to Thursday afternoon.'",
    'Return a JSON object with keys "name", "age", "languages" describing a fictional software engineer.',
    "Continue the sequence and explain the rule: 2, 6, 12, 20, 30, 42,",
    "Write a haiku about unified memory on a GPU, then a one-line critique of it.",
    "Summarize the plot of Romeo and Juliet in under 60 words.",
]
MAX_TOKENS = 128


def _post(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cmd_gen(args: argparse.Namespace) -> int:
    endpoint = args.url.rstrip("/") + "/chat/completions"
    records: list[dict[str, Any]] = []
    for i, prompt in enumerate(PROMPTS):
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "stream": False,
        }
        try:
            body = _post(endpoint, payload, args.timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"gen: request {i} failed: {exc}", file=sys.stderr)
            return 2
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        records.append(
            {
                "i": i,
                "text": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "token_ids": choice.get("token_ids"),
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": (body.get("usage") or {}).get("completion_tokens"),
            }
        )
        print(f"gen: prompt {i} -> {records[-1]['completion_tokens']} tokens, finish={records[-1]['finish_reason']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"max_tokens": args.max_tokens, "records": records}, indent=1))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    runs = [json.loads(Path(p).read_text())["records"] for p in args.files]
    n = len(PROMPTS)
    for p, recs in zip(args.files, runs):
        if len(recs) != n:
            print(f"compare: {p} has {len(recs)} records, expected {n}", file=sys.stderr)
            return 1
    base = runs[0]
    ok = 0
    for i in range(n):
        same = all(r[i] == base[i] for r in runs[1:])
        empty = not base[i]["text"] and not base[i]["reasoning"] and not base[i]["tool_calls"]
        if same and not empty:
            ok += 1
        else:
            print(f"compare: prompt {i} {'EMPTY' if empty else 'DIVERGES'} across {', '.join(args.files)}")
            if not same:
                for p, recs in zip(args.files, runs):
                    print(f"  {p}: {recs[i]['text'][:120]!r} ({recs[i]['completion_tokens']} tok)")
    print(f"compare: {ok}/{n} prompts 0-bit identical across {len(runs)} runs")
    return 0 if ok == n else 1


def _strip_nondeterministic(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_nondeterministic(v) for k, v in obj.items() if k != "eval_ms"}
    if isinstance(obj, list):
        return [_strip_nondeterministic(v) for v in obj]
    return obj


def cmd_canon_hash(args: argparse.Namespace) -> int:
    for p in args.files:
        canon = json.dumps(_strip_nondeterministic(json.loads(Path(p).read_text())), sort_keys=True, separators=(",", ":"))
        print(f"{hashlib.sha256(canon.encode('utf-8')).hexdigest()}  {p}")
    return 0


def _parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_labels, _, val = line.rpartition(" ")
        name = name_labels.split("{", 1)[0]
        try:
            out[name] = out.get(name, 0.0) + float(val)
        except ValueError:
            continue
    return out


def cmd_metrics(args: argparse.Namespace) -> int:
    try:
        with urllib.request.urlopen(args.url.rstrip("/") + "/metrics", timeout=args.timeout) as resp:
            text = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"metrics: GET /metrics failed: {exc}", file=sys.stderr)
        return 2
    m = _parse_metrics(text)
    spec = sorted(k for k in m if k.startswith("vllm:spec_decode_"))
    dfl = sorted(k for k in m if k.startswith("dynamo_dflash2_"))
    problems: list[str] = []
    if args.expect == "absent":
        if spec or dfl:
            problems.append(f"spec off but metrics present: {spec + dfl}")
    else:
        for need in (
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "dynamo_dflash2_draft_tokens_total",
            "dynamo_dflash2_accepted_tokens_total",
        ):
            if need not in m:
                problems.append(f"missing {need}")
        if args.require_draft_tokens and m.get("dynamo_dflash2_draft_tokens_total", 0.0) <= 0.0:
            problems.append("dynamo_dflash2_draft_tokens_total == 0 after requests")
        if args.require_draft_tokens and m.get("vllm:spec_decode_num_draft_tokens_total", 0.0) <= 0.0:
            problems.append("vllm:spec_decode_num_draft_tokens_total == 0 after requests")
    print(
        f"metrics: expect={args.expect} vllm:spec_decode_*={len(spec)} dynamo_dflash2_*={len(dfl)} "
        f"draft_tokens={m.get('dynamo_dflash2_draft_tokens_total', 0):.0f} "
        f"accepted={m.get('dynamo_dflash2_accepted_tokens_total', 0):.0f} -> {'FAIL' if problems else 'PASS'}"
    )
    for p in problems:
        print(f"  FAIL REASON: {p}")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen")
    g.add_argument("--url", required=True, help="OpenAI base URL, e.g. http://127.0.0.1:8090/v1")
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    g.add_argument("--timeout", type=float, default=600.0)
    g.set_defaults(fn=cmd_gen)

    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    c.set_defaults(fn=cmd_compare)

    h = sub.add_parser("canon-hash")
    h.add_argument("files", nargs="+")
    h.set_defaults(fn=cmd_canon_hash)

    m = sub.add_parser("metrics")
    m.add_argument("--url", required=True, help="server root (no /v1), e.g. http://127.0.0.1:8090")
    m.add_argument("--expect", choices=("absent", "present"), required=True)
    m.add_argument("--require-draft-tokens", action="store_true")
    m.add_argument("--timeout", type=float, default=30.0)
    m.set_defaults(fn=cmd_metrics)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())

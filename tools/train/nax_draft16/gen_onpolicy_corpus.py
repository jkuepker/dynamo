#!/usr/bin/env python3
"""On-policy NAX-Draft-16 / DFlash2-NAX corpus: diverse prompts answered by the live target model.

1. Builds ~1,200 deterministic, de-duplicated user prompts over 8 categories
   (code [Rust / Python / C++ / TypeScript], math, JSON / API schemas, file-edit diffs, summarization, multi-step
   logic reasoning, prose, chat).
2. LEAKAGE GUARD: every `.jsonl` / `.json` / `.txt` under `tools/eval/` and `/opt/code/betterbench` (when present) is
   scanned; if any normalized prompt equals / shares an 8-gram window with a benchmark string the run ABORTS (exit 3)
   before a single request is sent.
3. Calls an OpenAI-compatible server (`--base-url http://127.0.0.1:18287/v1`, `/chat/completions`) with a
   `ThreadPoolExecutor` (`--concurrency 16`, stdlib `urllib` only) and assembles Qwen4 chat transcripts

       <|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n[<think>\\n{reasoning}\\n</think>\\n\\n]{content}<|im_end|>\\n

   into ``--out`` as one ``{"prompt": transcript, "kind": category}`` JSON object per line (the `gen_corpus.py`
   schema), ready for `dynamo-bench --mode tap-dump --prompts-file`.

``--dry-run`` builds the prompts, runs the leakage guard and prints per-category counts without any network I/O.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

REPO = Path(__file__).resolve().parents[3]
BETTERBENCH = Path("/opt/code/betterbench")
LEAK_NGRAM = 8
MAX_SCAN_BYTES = 256 * 1024 * 1024

CATEGORY_WEIGHTS: dict[str, int] = {
    "code": 240, "math": 150, "json_api": 150, "diff_edit": 130,
    "summarization": 130, "logic": 150, "prose": 130, "chat": 120,
}  # sums to 1200


class LeakageError(RuntimeError):
    """A generated prompt overlaps a benchmark / eval string."""


# =============================================================================================== prompt banks
_SUBJECTS = [
    "an LRU cache", "a ring buffer", "a min-heap priority queue", "a trie for autocomplete", "a union-find structure",
    "an interval merger", "a rate limiter (token bucket)", "a bloom filter", "a matrix transpose helper",
    "a CSV row parser", "a tiny tokenizer for arithmetic expressions", "a topological sort", "Dijkstra's shortest path",
    "a sliding-window maximum", "a binary search over a rotated array", "a thread-safe counter", "a debounce helper",
    "a retry-with-backoff wrapper", "an event emitter", "a state machine for a traffic light", "a JSON path lookup",
    "a text diff of two line lists", "a run-length encoder", "a base64 encoder", "a simple key-value store with TTL",
    "a work-stealing queue", "a semantic version comparator", "a histogram of word frequencies", "a LRU-K eviction policy",
    "a sparse matrix in CSR format",
]
_TWISTS = [
    "Keep it under 60 lines.", "Include unit tests.", "Explain the time complexity afterwards.",
    "Handle empty input explicitly.", "Avoid heap allocation in the hot path.", "Add doc comments.",
    "Make it generic over the element type.", "Prefer clarity over cleverness.", "Show a short usage example.",
    "Mention one subtle edge case.", "Return errors instead of panicking or throwing.", "Make it deterministic.",
]
_CODE_TASKS = [
    "Implement {s} in {lang}. {t}", "Write {s} in {lang} and walk through how it works. {t}",
    "Show an idiomatic {lang} implementation of {s}. {t}", "I need {s} for a {lang} project. {t}",
    "Can you write {s} in {lang}? {t}", "Give me a minimal but correct {lang} version of {s}. {t}",
    "Refactor-friendly {lang} code for {s}, please. {t}", "Write {s} in {lang}, then list three ways it could fail. {t}",
]
_LANGS = {"rust": "Rust", "python": "Python 3", "cpp": "C++17", "ts": "TypeScript"}


def gen_code(rng: random.Random, lang_key: str) -> str:
    return rng.choice(_CODE_TASKS).format(s=rng.choice(_SUBJECTS), lang=_LANGS[lang_key], t=rng.choice(_TWISTS))


def gen_math(rng: random.Random) -> str:
    a, b, c, d = rng.randint(3, 97), rng.randint(2, 45), rng.randint(2, 12), rng.randint(11, 400)
    p, q = rng.randint(2, 9), rng.randint(2, 9)
    name = rng.choice(["Maya", "Tomas", "Priya", "Jun", "Elena", "Omar", "Sofia", "Liam"])
    item = rng.choice(["notebooks", "tickets", "marbles", "stamps", "bolts", "cookies", "seedlings"])
    templates = [
        f"{name} buys {a} {item} at ${b}.{c:02d} each and pays with ${(a * b) // 100 * 100 + 100}. How much change does {name} get? Think step by step.",
        f"A train leaves at {c}:00 going {a + 20} km/h; a second train leaves {p} hours later at {a + 45} km/h on the same track. When does the second catch up?",
        f"Solve for x: {p}x + {a} = {q}x + {d}. Show every step.",
        f"What is the sum of all integers from {c} to {d}? Give the closed form and the number.",
        f"A recipe needs {p}/{q + 1} cup of flour per batch. How many full batches can {name} make with {a} cups?",
        f"How many ways can {c} distinct books be arranged on a shelf if {p} specific books must stay together?",
        f"The area of a rectangle is {a * b} and its length is {a}. What is its perimeter?",
        f"A bag has {a} red and {b} blue marbles. Drawing two without replacement, what is the probability both are red?",
        f"If compound interest at {p}.{q}% per year is applied to ${d * 10}, what is the balance after {c} years?",
        f"Find the remainder when {a}^{c} is divided by {d}. Explain your method.",
        f"A tank fills in {a} minutes with pipe A and {b + 5} minutes with pipe B. How long with both open?",
        f"Use mathematical induction to verify the closed form for odd integers 1 + 3 + ... + (2*{d} - 1), and compute the exact total.",
        f"Simplify (x^{p} * x^{q}) / x^{c} and evaluate it at x = {p}.",
        f"What is the derivative of f(x) = {p}x^{q} + {a}sin(x) at x = {c}? Show the rule used.",
    ]
    return rng.choice(templates)


_ENTITIES = [
    "user account", "shopping cart", "invoice", "support ticket", "blog post", "calendar event", "IoT sensor reading",
    "playlist", "bank transfer", "inventory item", "flight booking", "chat message", "build job", "feature flag",
    "log record", "warehouse shipment", "recipe", "course enrollment", "GPU cluster node", "git webhook payload",
]
_FIELDS = ["id", "created_at", "status", "owner", "tags", "amount", "currency", "labels", "priority", "metadata",
           "updated_at", "region", "quantity", "notes", "email", "url", "retry_count", "is_active"]


def gen_json_api(rng: random.Random) -> str:
    ent = rng.choice(_ENTITIES)
    fields = ", ".join(rng.sample(_FIELDS, rng.randint(3, 6)))
    templates = [
        f"Write a JSON Schema (draft 2020-12) for a {ent} with fields {fields}. Mark the sensible ones required.",
        f"Draft an OpenAPI 3.1 snippet for `GET /{ent.replace(' ', '-')}s/{{id}}` returning a {ent} with {fields}.",
        f"Give me an example JSON response for listing {ent}s (with pagination) including {fields}.",
        f"Design a REST API for a {ent}: list the endpoints, then show the request body for create using {fields}.",
        f"Convert this to a strict JSON Schema: a {ent} object with {fields}; enums where sensible, no extra properties.",
        f"Write a tool-call JSON for a function `create_{ent.replace(' ', '_')}` taking {fields}, plus a plausible tool response.",
        f"Produce a GraphQL type and the equivalent JSON example for a {ent} with {fields}.",
    ]
    return rng.choice(templates)


_SNIPPETS: dict[str, Callable[[str, str], str]] = {
    "python": lambda fn, v: f"def {fn}({v}):\n    out = []\n    for x in {v}:\n        if x:\n            out.append(x * 2)\n    return out\n",
    "rust": lambda fn, v: f"fn {fn}({v}: &[i32]) -> Vec<i32> {{\n    let mut out = Vec::new();\n    for x in {v} {{\n        if *x != 0 {{\n            out.push(x * 2);\n        }}\n    }}\n    out\n}}\n",
    "ts": lambda fn, v: f"export function {fn}({v}: number[]): number[] {{\n  const out: number[] = [];\n  for (const x of {v}) {{\n    if (x !== 0) out.push(x * 2);\n  }}\n  return out;\n}}\n",
    "cpp": lambda fn, v: f"std::vector<int> {fn}(const std::vector<int>& {v}) {{\n    std::vector<int> out;\n    for (int x : {v}) {{\n        if (x != 0) out.push_back(x * 2);\n    }}\n    return out;\n}}\n",
}
_EDITS = [
    "add input validation and a clear error for negative values", "make it skip duplicates while keeping order",
    "rename the helper and update the doc comment", "return early when the input is empty",
    "add a `limit` parameter that caps the result length", "switch the doubling to a configurable multiplier",
    "add logging of how many items were dropped", "make it lazy / iterator-based instead of building a list",
]
_FNAMES = ["scale_values", "double_nonzero", "collect_scaled", "map_active", "prepare_batch", "normalize_inputs",
           "filter_and_scale", "build_output", "expand_items", "tally_ready"]
_VARS = ["items", "values", "xs", "batch", "rows", "inputs", "data", "samples"]


def gen_diff_edit(rng: random.Random) -> str:
    lang = rng.choice(list(_SNIPPETS))
    fn, v = rng.choice(_FNAMES), rng.choice(_VARS)
    path = f"src/{rng.choice(['utils', 'core', 'pipeline', 'batch', 'ingest'])}/{fn}.{ {'python': 'py', 'rust': 'rs', 'ts': 'ts', 'cpp': 'cpp'}[lang]}"
    return (
        f"Here is `{path}`:\n\n```{lang}\n{_SNIPPETS[lang](fn, v)}```\n\n"
        f"Please {rng.choice(_EDITS)}. Reply with a unified diff against that file, then one sentence on the change."
    )


_SUM_TOPICS = [
    ("the city council", ["approved a {n}-million-dollar budget for road repairs", "delayed the vote on the new transit line",
                          "heard {m} residents argue about parking rules", "asked staff to publish quarterly spending reports"]),
    ("a research team", ["measured a {n}% drop in latency after caching", "ran {m} trials on three datasets",
                         "found the effect vanished under a stricter baseline", "plans to release the benchmark next quarter"]),
    ("the engineering group", ["migrated {m} services to the new scheduler", "cut deploy time from {n} to {k} minutes",
                               "hit a regression in the retry logic", "wrote a postmortem and added two alerts"]),
    ("a small bakery", ["opened a second shop in the old market", "sold {n} loaves on the first weekend",
                        "struggled to hire {m} night bakers", "started a weekly subscription box"]),
    ("the hospital board", ["reviewed {m} incident reports from the winter", "voted to extend visiting hours",
                            "budgeted {n} thousand dollars for new monitors", "asked for a staffing study by spring"]),
]


def gen_summarization(rng: random.Random) -> str:
    who, facts = rng.choice(_SUM_TOPICS)
    picked = rng.sample(facts, rng.randint(3, len(facts)))
    nums = {"n": rng.randint(7, 95), "m": rng.randint(3, 40), "k": rng.randint(2, 9)}
    body = " ".join(f"{who.capitalize()} {'also ' if i else ''}{f.format(**nums)}." for i, f in enumerate(picked))
    ask = rng.choice(["Summarize the passage in two sentences.", "Give me three bullet points covering the key facts.",
                      "Write a one-line headline and a short summary.", "TL;DR in under 30 words, please.",
                      "Summarize this for a busy executive, then list one open question."])
    return f"{ask}\n\n\"\"\"\n{body}\n\"\"\""


_NAMES = ["Alice", "Bruno", "Chen", "Dara", "Emeka", "Farah", "Gus", "Hana", "Ivo", "Jalil"]


def gen_logic(rng: random.Random) -> str:
    names = rng.sample(_NAMES, rng.randint(3, 5))
    order = names[:]
    rng.shuffle(order)
    clues = [f"{order[i]} finished before {order[i + 1]}." for i in range(len(order) - 1)]
    rng.shuffle(clues)
    k = rng.randint(2, 6)
    templates = [
        f"{len(names)} people ({', '.join(names)}) ran a race. " + " ".join(clues) + " Who finished first, and who last? Reason step by step.",
        f"On an island, knights always tell the truth and knaves always lie. {names[0]} says: \"{names[1]} is a knave.\" "
        f"{names[1]} says: \"{names[0]} and I are the same kind.\" What are they? Explain each deduction.",
        f"A meeting needs {k} rooms but only {k + rng.randint(0, 2)} are free; {names[0]} blocks every room with a projector on days {rng.randint(1, 3)} and {rng.randint(4, 6)}. "
        f"Plan a schedule that satisfies everyone and justify it step by step.",
        f"All {rng.choice(['bloops', 'razzies', 'lorps'])} are {rng.choice(['wugs', 'tazzles'])}. Some {rng.choice(['wugs', 'tazzles'])} are not {rng.choice(['zinks', 'moops'])}. "
        f"Which conclusions necessarily follow? Check each carefully.",
        f"You have {k + 3} coins, one of which is heavier. Using a balance scale at most {k // 2 + 2} times, can you always find it? Give the procedure or explain why not.",
        f"{names[0]} is twice as old as {names[1]} was when {names[0]} was as old as {names[1]} is now; together they are {rng.randint(40, 120)}. Find both ages with clear steps.",
    ]
    return rng.choice(templates)


_FORMS = ["short story", "product announcement", "diary entry", "speech", "letter to a friend", "essay paragraph",
          "dialogue", "poem in free verse", "travel blurb", "newsletter intro"]
_PROSE_TOPICS = ["a lighthouse keeper who loses their voice", "the first day of autumn in a harbor town",
                 "a robot learning to cook", "a village that votes to ban clocks", "moving to a city after thirty years",
                 "a library that opens only at night", "a long train ride through the mountains", "the last bus home",
                 "a garden that grows in unexpected seasons", "an old radio that picks up tomorrow's weather",
                 "a chess match between strangers", "the quietest room in the world"]
_TONES = ["warm", "wry", "melancholy", "hopeful", "dry and understated", "playful", "reflective"]


def gen_prose(rng: random.Random) -> str:
    return (f"Write a {rng.choice(['short', 'medium-length', 'compact'])} {rng.choice(_FORMS)} about {rng.choice(_PROSE_TOPICS)}, "
            f"in a {rng.choice(_TONES)} tone, around {rng.choice([120, 150, 200, 250, 300])} words.")


_CHAT = [
    "Can you recommend a good way to learn {x} in {n} weeks?", "I'm feeling stuck on {x}. Any advice?",
    "What's the difference between {x} and {y}, in plain words?", "Help me plan a weekend that mixes {x} and {y}.",
    "Give me {n} fun facts about {x}.", "Explain {x} like I'm twelve.", "How do I get started with {x} on a budget?",
    "Is it worth learning {x} if I already know {y}?", "Settle a debate: {x} or {y}, and why?",
    "Quick question about {x}: what are the common beginner mistakes?",
]
_CHAT_TOPICS = ["bouldering", "sourdough baking", "the cello", "personal budgeting", "birdwatching", "linear algebra",
                "chess openings", "home espresso", "public speaking", "photography", "hiking in the Alps",
                "learning Portuguese", "woodworking", "meditation", "typography", "tabletop RPGs", "gardening",
                "running a 10k", "podcasting", "sketching"]


def gen_chat(rng: random.Random) -> str:
    x, y = rng.sample(_CHAT_TOPICS, 2)
    return rng.choice(_CHAT).format(x=x, y=y, n=rng.randint(2, 12))


_GENERATORS: dict[str, list[tuple[str, Callable[[random.Random], str]]]] = {
    "code": [(f"code_{k}", (lambda r, k=k: gen_code(r, k))) for k in _LANGS],
    "math": [("math", gen_math)],
    "json_api": [("json_api", gen_json_api)],
    "diff_edit": [("diff_edit", gen_diff_edit)],
    "summarization": [("summarization", gen_summarization)],
    "logic": [("logic", gen_logic)],
    "prose": [("prose", gen_prose)],
    "chat": [("chat", gen_chat)],
}


# =============================================================================================== prompt building
def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def category_of(kind: str) -> str:
    return "code" if kind.startswith("code_") else kind


def build_prompts(n_total: int = 1200, seed: int = 0) -> list[dict[str, str]]:
    """Deterministic, unique `{"kind", "user"}` rows; category counts follow `CATEGORY_WEIGHTS` (sum 1200)."""
    total_w = sum(CATEGORY_WEIGHTS.values())
    counts = {c: max(1, round(n_total * w / total_w)) for c, w in CATEGORY_WEIGHTS.items()}
    drift = n_total - sum(counts.values())
    counts["code"] += drift  # absorb rounding so the total is exact
    rng = random.Random(seed)
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for cat, n_cat in counts.items():
        gens = _GENERATORS[cat]
        made, attempts = 0, 0
        while made < n_cat:
            attempts += 1
            if attempts > n_cat * 400:
                raise RuntimeError(f"cannot generate {n_cat} unique '{cat}' prompts (got {made}); enlarge the banks")
            kind, fn = gens[made % len(gens)]
            text = fn(rng)
            key = normalize(text)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"kind": kind, "user": text})
            made += 1
    rng.shuffle(rows)
    return rows


# =============================================================================================== leakage guard
def default_leak_roots() -> list[Path]:
    return [p for p in (REPO / "tools" / "eval", BETTERBENCH) if p.exists()]


def _iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_strings(v)


def iter_reference_texts(roots: Iterable[str | Path]) -> Iterator[str]:
    """Every string value of every `.jsonl` / `.json` and every `.txt` (whole file + each line) under `roots`."""
    for root in roots:
        r = Path(root)
        if not r.exists():
            continue
        files = [r] if r.is_file() else sorted(p for p in r.rglob("*") if p.is_file())
        for p in files:
            suf = p.suffix.lower()
            if suf not in (".jsonl", ".json", ".txt"):
                continue
            try:
                if p.stat().st_size > MAX_SCAN_BYTES:
                    print(f"[leak-guard] WARNING: skipping oversized file {p}", file=sys.stderr)
                    continue
                if suf == ".jsonl":
                    with open(p, "r", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                yield from _iter_strings(json.loads(line))
                            except json.JSONDecodeError:
                                yield line
                elif suf == ".json":
                    try:
                        yield from _iter_strings(json.loads(p.read_text(encoding="utf-8", errors="replace")))
                    except json.JSONDecodeError:
                        yield p.read_text(encoding="utf-8", errors="replace")
                else:
                    text = p.read_text(encoding="utf-8", errors="replace")
                    yield text
                    for line in text.splitlines():
                        if line.strip():
                            yield line
            except OSError as exc:
                print(f"[leak-guard] WARNING: cannot read {p}: {exc}", file=sys.stderr)


def build_leak_index(roots: Iterable[str | Path], ngram: int = LEAK_NGRAM) -> tuple[set[str], set[int]]:
    exact: set[str] = set()
    shingles: set[int] = set()
    for text in iter_reference_texts(roots):
        words = normalize(text).split()
        if not words:
            continue
        exact.add(" ".join(words))
        for i in range(0, len(words) - ngram + 1):
            shingles.add(hash(tuple(words[i : i + ngram])))
    return exact, shingles


def find_leaks(prompts: Sequence[str], roots: Iterable[str | Path], ngram: int = LEAK_NGRAM) -> list[tuple[int, str]]:
    """`(prompt_index, reason)` for every prompt that equals / shares an `ngram`-word window with a reference string."""
    exact, shingles = build_leak_index(list(roots), ngram)
    hits: list[tuple[int, str]] = []
    for i, text in enumerate(prompts):
        words = normalize(text).split()
        if " ".join(words) in exact:
            hits.append((i, "exact normalized match"))
            continue
        for j in range(0, len(words) - ngram + 1):
            if hash(tuple(words[j : j + ngram])) in shingles:
                hits.append((i, f"shares the {ngram}-word window {' '.join(words[j : j + ngram])!r}"))
                break
    return hits


def check_leakage(prompts: Sequence[str], roots: Iterable[str | Path], ngram: int = LEAK_NGRAM) -> None:
    """Raise `LeakageError` when any prompt overlaps a benchmark string under `roots`."""
    hits = find_leaks(prompts, roots, ngram)
    if hits:
        lines = [f"  prompt[{i}] {why}: {prompts[i][:100]!r}" for i, why in hits[:10]]
        raise LeakageError(f"{len(hits)} generated prompt(s) overlap benchmark data:\n" + "\n".join(lines))


# =============================================================================================== HTTP + transcript
def chat_completion(
    base_url: str,
    user: str,
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: float,
    api_key: str = "",
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def split_thinking(message: dict[str, Any]) -> tuple[str | None, str]:
    """`(reasoning | None, content)` from an OpenAI-style assistant message (separate field or inline `<think>`)."""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    content = message.get("content") or ""
    if not reasoning and "</think>" in content:
        head, _, tail = content.partition("</think>")
        reasoning, content = head.replace("<think>", ""), tail
    return (reasoning.strip() if reasoning and reasoning.strip() else None), content.strip()


def build_transcript(user: str, content: str, reasoning: str | None = None, *, empty_think: bool = False) -> str:
    if reasoning and content:
        assistant = f"<think>\n{reasoning}\n</think>\n\n{content}"
    elif reasoning:
        return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n{reasoning}"
    elif empty_think:
        assistant = f"<think>\n\n</think>\n\n{content}"
    else:
        assistant = content
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>\n"


def _generate_one(idx: int, row: dict[str, str], args: argparse.Namespace) -> dict[str, str] | None:
    no_think = random.Random(args.seed * 1_000_003 + idx).random() < args.no_think_frac
    user = f"{row['user']} /no_think" if no_think else row["user"]
    last: Exception | None = None
    for attempt in range(args.retries + 1):
        try:
            resp = chat_completion(
                args.base_url, user, model=args.model, max_tokens=args.max_tokens, temperature=args.temperature,
                top_p=args.top_p, timeout=args.timeout, api_key=args.api_key,
            )
            choice = resp["choices"][0]
            reasoning, content = split_thinking(choice["message"])
            if (not content and not reasoning) or (choice.get("finish_reason") not in (None, "stop") and not args.keep_truncated):
                return None
            return {"prompt": build_transcript(user, content, reasoning, empty_think=no_think), "kind": row["kind"]}
        except (urllib.error.URLError, OSError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            last = exc
            time.sleep(min(2.0**attempt, 30.0))
    print(f"[gen] prompt {idx} failed after {args.retries + 1} attempts: {last!r}", file=sys.stderr)
    return None


# =============================================================================================== CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate an on-policy NAX-Draft-16 tap-dump prompts corpus")
    ap.add_argument("--out", default="", help="output .jsonl ({\"prompt\": transcript, \"kind\": category} per line)")
    ap.add_argument("--base-url", default="http://127.0.0.1:18287/v1")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--n-prompts", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--no-think-frac", type=float, default=0.06, help="fraction of prompts sent with /no_think")
    ap.add_argument("--keep-truncated", action="store_true", help="keep generations cut off by --max-tokens")
    ap.add_argument("--leak-root", action="append", default=[], help="extra directory to scan for benchmark overlap")
    ap.add_argument("--no-default-leak-roots", action="store_true", help="skip tools/eval and /opt/code/betterbench")
    ap.add_argument("--dry-run", action="store_true", help="build prompts + leakage guard only (no network, no output)")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.out:
        ap.error("--out is required unless --dry-run")

    rows = build_prompts(args.n_prompts, args.seed)
    roots = ([] if args.no_default_leak_roots else default_leak_roots()) + [Path(p) for p in args.leak_root]
    try:
        check_leakage([r["user"] for r in rows], roots)
    except LeakageError as exc:
        print(f"[leak-guard] ABORT: {exc}", file=sys.stderr)
        return 3
    cats = Counter(category_of(r["kind"]) for r in rows)
    print(f"[gen] {len(rows)} prompts, leakage guard clean over {[str(r) for r in roots]}; categories={dict(sorted(cats.items()))}")
    if args.dry_run:
        for r in rows[:3]:
            print(f"[gen] sample ({r['kind']}): {r['user'][:120]!r}")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = 0
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=max(args.concurrency, 1)) as pool:
        futs = [pool.submit(_generate_one, i, r, args) for i, r in enumerate(rows)]
        for n_done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                ok += 1
            if n_done % 25 == 0 or n_done == len(futs):
                print(f"[gen] {n_done}/{len(futs)} done, {ok} kept, {time.time() - t0:.0f}s", flush=True)
    print(f"[gen] wrote {ok} transcripts -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

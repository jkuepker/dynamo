#!/usr/bin/env python3
"""Deterministic NAX-Draft-16 distillation corpus (assistant-completion style, Qwen4 chat template).

Categories (shard counts at --scale 1.0): math/reasoning 14, generated multi-language code 12, repo source 14,
repo prose/docs 8, chat+JSON+think 10, repetition/structured 8.  Output: one JSON object per line {"prompt": text}.
Reads repo sources for code/prose shards (never tools/eval (benchmark prompts) so there is zero benchmark leakage).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TARGET_CHARS = 2600


def chat(user: str, assistant: str, think: str | None = None, system: str | None = None) -> str:
    s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    a = f"<think>\n{think}\n</think>\n\n{assistant}" if think else assistant
    return f"{s}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"


# ---------------------------------------------------------------- math / reasoning
NAMES = ["Priya", "Tomas", "Lena", "Kofi", "Mei", "Oskar", "Sana", "Diego", "Ingrid", "Ravi", "Noor", "Hugo"]
ITEMS = ["notebooks", "apples", "marbles", "tickets", "bolts", "stickers", "bottles", "cookies", "pencils", "seeds"]


def math_problem(rng: random.Random) -> tuple[str, str, str]:
    kind = rng.randrange(7)
    n = rng.choice(NAMES)
    it = rng.choice(ITEMS)
    if kind == 0:
        a, b, c = rng.randint(12, 60), rng.randint(3, 9), rng.randint(5, 40)
        q = f"{n} buys {b} packs of {it}, each pack holds {a} {it}. Then {n} gives away {c}. How many {it} remain?"
        t = f"{b} packs times {a} per pack is {b * a}. Subtract the {c} given away: {b * a - c}."
        ans = (f"Step 1: total = {b} x {a} = {b * a}.\nStep 2: remaining = {b * a} - {c} = {b * a - c}.\n\n"
               f"**Answer: {b * a - c}**")
    elif kind == 1:
        p, d = rng.choice([20, 25, 30, 40, 15]), rng.randint(40, 400)
        q = f"A jacket costs ${d}. It is discounted by {p}% and then a 8% tax is applied to the sale price. What is the final price?"
        s = d * (100 - p) / 100
        f = s * 1.08
        t = f"Discounted price = {d} * {(100 - p) / 100:.2f} = {s:.2f}. Tax: {s:.2f} * 1.08 = {f:.2f}."
        ans = (f"1. Sale price: ${d} x (1 - {p}/100) = ${s:.2f}\n2. Add tax: ${s:.2f} x 1.08 = ${f:.2f}\n\n"
               f"**Final price: ${f:.2f}**")
    elif kind == 2:
        x, m, k = rng.randint(2, 15), rng.randint(2, 9), rng.randint(1, 30)
        rhs = m * x + k
        q = f"Solve for x: {m}x + {k} = {rhs}."
        t = f"Subtract {k}: {m}x = {rhs - k}. Divide by {m}: x = {x}."
        ans = f"{m}x + {k} = {rhs}\n{m}x = {rhs} - {k} = {rhs - k}\nx = {rhs - k} / {m} = {x}\n\nCheck: {m}*{x} + {k} = {rhs}. Correct.\n\n**x = {x}**"
    elif kind == 3:
        nn, r = rng.randint(5, 12), rng.randint(2, 4)
        from math import comb
        q = f"How many ways can a committee of {r} be chosen from {nn} people?"
        t = f"Order does not matter so use C({nn},{r}) = {nn}! / ({r}! * {nn - r}!)."
        ans = f"Use combinations: C({nn},{r}) = {nn}! / ({r}!({nn - r})!) = {comb(nn, r)}.\n\n**{comb(nn, r)} ways**"
    elif kind == 4:
        a1, dd, k = rng.randint(2, 9), rng.randint(2, 7), rng.randint(8, 20)
        tot = k * (2 * a1 + (k - 1) * dd) // 2
        q = f"An arithmetic sequence starts at {a1} with common difference {dd}. What is the sum of the first {k} terms?"
        t = f"S_n = n/2 * (2a + (n-1)d) = {k}/2 * ({2 * a1} + {(k - 1) * dd})."
        ans = f"S_{k} = {k}/2 x (2*{a1} + {k - 1}*{dd}) = {k}/2 x {2 * a1 + (k - 1) * dd} = {tot}.\n\n**Sum = {tot}**"
    elif kind == 5:
        v1, v2, tm = rng.randint(40, 70), rng.randint(50, 90), rng.randint(2, 6)
        q = f"Two trains leave the same station in opposite directions at {v1} km/h and {v2} km/h. How far apart are they after {tm} hours?"
        t = f"Relative separation speed is {v1}+{v2}={v1 + v2} km/h, times {tm} h."
        ans = f"Opposite directions, so speeds add: {v1} + {v2} = {v1 + v2} km/h.\nDistance = {v1 + v2} x {tm} = {(v1 + v2) * tm} km.\n\n**{(v1 + v2) * tm} km**"
    else:
        a, b = rng.randint(3, 12), rng.randint(3, 12)
        q = f"A rectangle has sides {a} cm and {b} cm. Find its area, perimeter and the length of its diagonal."
        t = f"Area = ab, perimeter = 2(a+b), diagonal = sqrt(a^2+b^2) = sqrt({a * a + b * b})."
        ans = (f"- Area: {a} x {b} = {a * b} cm^2\n- Perimeter: 2({a} + {b}) = {2 * (a + b)} cm\n"
               f"- Diagonal: sqrt({a}^2 + {b}^2) = sqrt({a * a + b * b}) = {(a * a + b * b) ** 0.5:.3f} cm")
    return q, t, ans


def shard_math(rng: random.Random) -> str:
    out, size = [], 0
    while size < TARGET_CHARS:
        q, t, a = math_problem(rng)
        s = chat(q, a, think=t if rng.random() < 0.6 else None)
        out.append(s)
        size += len(s)
    return "".join(out)


# ---------------------------------------------------------------- generated multi-language code
FIELDS = [("id", "int"), ("name", "str"), ("price", "float"), ("count", "int"), ("active", "bool"), ("label", "str"),
          ("score", "float"), ("created", "int"), ("owner", "str"), ("weight", "float")]
CLASSES = ["Order", "Sensor", "Account", "Shipment", "Ticket", "Reading", "Invoice", "Device", "Session", "Task"]
PY_T = {"int": "int", "str": "str", "float": "float", "bool": "bool"}
TS_T = {"int": "number", "str": "string", "float": "number", "bool": "boolean"}
RS_T = {"int": "i64", "str": "String", "float": "f64", "bool": "bool"}
CPP_T = {"int": "int64_t", "str": "std::string", "float": "double", "bool": "bool"}


def shard_codegen(rng: random.Random, lang: str) -> str:
    out, size = [], 0
    while size < TARGET_CHARS:
        cls = rng.choice(CLASSES)
        fs = rng.sample(FIELDS, rng.randint(3, 5))
        if lang == "python":
            body = "\n".join(f"    {n}: {PY_T[t]}" for n, t in fs)
            m = "\n".join(
                f"    def with_{n}(self, value: {PY_T[t]}) -> \"{cls}\":\n"
                f"        \"\"\"Return a copy with `{n}` replaced.\"\"\"\n        return replace(self, {n}=value)\n" for n, t in fs)
            code = (f"```python\nfrom dataclasses import dataclass, replace\n\n\n@dataclass(frozen=True)\nclass {cls}:\n"
                    f"{body}\n\n{m}\n    def to_dict(self) -> dict[str, object]:\n        return {{{', '.join(repr(n) + ': self.' + n for n, _ in fs)}}}\n```")
        elif lang == "ts":
            body = "\n".join(f"  {n}: {TS_T[t]};" for n, t in fs)
            m = "\n".join(f"  set{n.capitalize()}(value: {TS_T[t]}): {cls} {{\n    return {{ ...this.data, {n}: value }} as {cls};\n  }}\n" for n, t in fs)
            code = (f"```typescript\nexport interface {cls} {{\n{body}\n}}\n\nexport class {cls}Store {{\n  private items = new Map<number, {cls}>();\n\n"
                    f"  upsert(item: {cls}): void {{\n    this.items.set(item.{fs[0][0]} as unknown as number, item);\n  }}\n\n"
                    f"  filter(pred: (x: {cls}) => boolean): {cls}[] {{\n    return [...this.items.values()].filter(pred);\n  }}\n}}\n```")
            code = code.replace("this.data", "{}") if m == "" else code
        elif lang == "rust":
            body = "\n".join(f"    pub {n}: {RS_T[t]}," for n, t in fs)
            m = "\n".join(f"    pub fn with_{n}(mut self, value: {RS_T[t]}) -> Self {{\n        self.{n} = value;\n        self\n    }}\n" for n, t in fs)
            code = f"```rust\n#[derive(Debug, Clone, PartialEq)]\npub struct {cls} {{\n{body}\n}}\n\nimpl {cls} {{\n{m}}}\n```"
        else:
            body = "\n".join(f"    {CPP_T[t]} {n}_{{}};" for n, t in fs)
            m = "\n".join(f"    const {CPP_T[t]}& {n}() const noexcept {{ return {n}_; }}\n    {cls}& set_{n}({CPP_T[t]} v) {{ {n}_ = std::move(v); return *this; }}\n" for n, t in fs)
            code = f"```cpp\n#include <cstdint>\n#include <string>\n#include <utility>\n\nclass {cls} {{\npublic:\n{m}\nprivate:\n{body}\n}};\n```"
        q = f"Write a {lang if lang != 'ts' else 'TypeScript'} data model for a `{cls}` with fields {', '.join(n for n, _ in fs)}."
        s = chat(q, f"Here is a clean implementation:\n\n{code}\n\nEach accessor returns a new or updated value, keeping the type easy to reason about.")
        out.append(s)
        size += len(s)
    return "".join(out)


ALGOS = [
    ("Implement an LRU cache in Python.", "python", '''from collections import OrderedDict


class LRUCache:
    """Fixed-capacity cache that evicts the least recently used key."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._data: OrderedDict[int, int] = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self._data:
            return -1
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: int, value: int) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)
'''),
    ("Write Dijkstra's shortest path in Rust.", "rust", '''use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub fn dijkstra(adj: &Vec<Vec<(usize, u64)>>, src: usize) -> Vec<u64> {
    let mut dist = vec![u64::MAX; adj.len()];
    let mut heap = BinaryHeap::new();
    dist[src] = 0;
    heap.push(Reverse((0u64, src)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &adj[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                heap.push(Reverse((nd, v)));
            }
        }
    }
    dist
}
'''),
    ("Give me a debounce helper in TypeScript.", "typescript", '''export function debounce<T extends (...args: any[]) => void>(fn: T, waitMs: number): (...args: Parameters<T>) => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return (...args: Parameters<T>) => {
    if (timer !== undefined) clearTimeout(timer);
    timer = setTimeout(() => fn(...args), waitMs);
  };
}
'''),
    ("Write a thread-safe bounded queue in C++20.", "cpp", '''#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t cap) : cap_(cap) {}

    void push(T v) {
        std::unique_lock lk(mu_);
        not_full_.wait(lk, [&] { return q_.size() < cap_; });
        q_.push_back(std::move(v));
        not_empty_.notify_one();
    }

    std::optional<T> pop() {
        std::unique_lock lk(mu_);
        not_empty_.wait(lk, [&] { return !q_.empty(); });
        T v = std::move(q_.front());
        q_.pop_front();
        not_full_.notify_one();
        return v;
    }

private:
    std::size_t cap_;
    std::deque<T> q_;
    std::mutex mu_;
    std::condition_variable not_empty_, not_full_;
};
'''),
    ("Write a PyTorch module for multi-head self-attention.", "python", '''import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        scores = scores.masked_fill(mask, float("-inf"))
        y = F.softmax(scores, dim=-1) @ v
        return self.out(y.transpose(1, 2).reshape(b, t, d))
'''),
    ("Show a Metal compute kernel that adds two float buffers.", "metal", '''#include <metal_stdlib>
using namespace metal;

kernel void vec_add(device const float* a [[buffer(0)]],
                    device const float* b [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant uint& n [[buffer(3)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        out[gid] = a[gid] + b[gid];
    }
}
'''),
    ("Write a Python function to compute edit distance with explanation.", "python", '''def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance using two rolling rows (O(len(b)) memory)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]
'''),
    ("Write a Go worker pool.", "go", '''package pool

import "sync"

func Run(jobs []func(), workers int) {
	ch := make(chan func())
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for job := range ch {
				job()
			}
		}()
	}
	for _, j := range jobs {
		ch <- j
	}
	close(ch)
	wg.Wait()
}
'''),
]


def shard_algos(rng: random.Random) -> str:
    items = rng.sample(ALGOS, 3)
    return "".join(
        chat(q, f"Here is an implementation:\n\n```{lang}\n{code}```\n\nIt runs in the expected complexity and handles the empty case.",
             think=f"The user wants: {q} Keep it idiomatic, with clear names and no external dependencies.")
        for q, lang, code in items)


# ---------------------------------------------------------------- repo source / prose
def repo_chunks(globs: list[str], excl: tuple[str, ...], chunk_chars: int) -> list[tuple[str, int, str]]:
    out = []
    for pat in globs:
        for p in sorted(REPO.glob(pat)):
            rel = p.relative_to(REPO).as_posix()
            if any(rel.startswith(e) for e in excl) or not p.is_file():
                continue
            try:
                lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
            except Exception:
                continue
            cur, k = "", 0
            for ln in lines:
                cur += ln
                if len(cur) >= chunk_chars:
                    out.append((rel, k, cur))
                    cur, k = "", k + 1
            if len(cur) > chunk_chars // 2:
                out.append((rel, k, cur))
    return out


LANG = {".cpp": "cpp", ".hpp": "cpp", ".mm": "objective-c++", ".metal": "metal", ".py": "python", ".h": "cpp"}


def shard_repo_code(rng: random.Random, chunks: list[tuple[str, int, str]]) -> str:
    rel, k, txt = rng.choice(chunks)
    lang = LANG.get(Path(rel).suffix, "text")
    return chat(f"Show part {k + 1} of `{rel}` and keep the comments.",
                f"Here is part {k + 1} of `{rel}`:\n\n```{lang}\n{txt}```")


def shard_repo_prose(rng: random.Random, chunks: list[tuple[str, int, str]]) -> str:
    rel, k, txt = rng.choice(chunks)
    return chat(f"Write up the design notes for section {k + 1} of {Path(rel).stem.replace('-', ' ')}.", txt)


# ---------------------------------------------------------------- chat / JSON / think
JSON_KEYS = ["id", "user", "status", "latency_ms", "region", "retries", "tags", "version"]


def shard_json_chat(rng: random.Random) -> str:
    out, size = [], 0
    while size < TARGET_CHARS:
        mode = rng.randrange(4)
        if mode == 0:
            recs = [{"id": i, "user": rng.choice(NAMES).lower(), "status": rng.choice(["ok", "retry", "failed"]),
                     "latency_ms": rng.randint(3, 900), "region": rng.choice(["eu-west", "us-east", "ap-south"])}
                    for i in range(rng.randint(4, 7))]
            s = chat("Return a JSON array of recent API calls with id, user, status, latency_ms and region.",
                     "```json\n" + json.dumps(recs, indent=2) + "\n```")
        elif mode == 1:
            city = rng.choice(["Oslo", "Lagos", "Quito", "Osaka", "Perth", "Cairo"])
            call = {"name": "get_weather", "arguments": {"city": city, "unit": rng.choice(["celsius", "fahrenheit"])}}
            s = chat(f"What is the weather like in {city} right now?",
                     "<tool_call>\n" + json.dumps(call) + "\n</tool_call>",
                     think=f"I need live data for {city}, so I should call get_weather instead of guessing.")
        elif mode == 2:
            topic = rng.choice(["why the sky is blue", "how TCP congestion control works", "what a Bloom filter is",
                                "why floating point addition is not associative", "how a B-tree stays balanced"])
            s = chat(f"Explain {topic} to a first-year student.",
                     f"Great question. Let's build up {topic} in three steps.\n\n1. **Intuition.** Start from the everyday picture before any formulas.\n"
                     f"2. **Mechanism.** Then identify the single rule that does the work.\n3. **Consequences.** Finally, note where the simple model breaks.\n\n"
                     f"In short: {topic} follows from one idea applied consistently, and the exceptions are what make it interesting.",
                     think=f"Audience is a student. Avoid jargon. Structure the answer as intuition, mechanism, consequences.")
        else:
            sc = {"type": "object", "required": ["name", "port"], "properties": {"name": {"type": "string"},
                  "port": {"type": "integer", "minimum": 1, "maximum": 65535}, "tls": {"type": "boolean"}}}
            s = chat("Give me a JSON schema for a service config with name, port and optional tls.",
                     "```json\n" + json.dumps(sc, indent=2) + "\n```\n\nThe `port` field is bounded to the valid TCP range.")
        out.append(s)
        size += len(s)
    return "".join(out)


# ---------------------------------------------------------------- repetition / structured
def shard_repetition(rng: random.Random) -> str:
    mode = rng.randrange(4)
    if mode == 0:
        t0 = rng.randint(1_700_000_000, 1_790_000_000)
        lines = [f"{t0 + i * 7} INFO  worker-{i % 4} request id={1000 + i} path=/v1/items/{rng.randint(1, 50)} status=200 took={rng.randint(2, 40)}ms"
                 for i in range(24)]
        return chat("Show a sample of the service access log.", "```\n" + "\n".join(lines) + "\n```")
    if mode == 1:
        names = rng.sample(["alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "theta"], 6)
        code = "\n".join(f"    {n.upper()}_ENABLED = os.environ.get(\"{n.upper()}_ENABLED\", \"0\") == \"1\"\n"
                         f"    {n.upper()}_TIMEOUT = float(os.environ.get(\"{n.upper()}_TIMEOUT\", \"30\"))" for n in names)
        return chat("Generate the settings block that reads feature flags and timeouts from the environment.",
                    f"```python\nimport os\n\n\nclass Settings:\n{code}\n```")
    if mode == 2:
        rows = "\n".join(f"| {i} | node-{i:02d} | {rng.choice(['ready', 'ready', 'draining'])} | {rng.randint(10, 99)}% |" for i in range(1, 17))
        return chat("Print the cluster status table.", "| # | node | state | cpu |\n|---|------|-------|-----|\n" + rows)
    nums = ", ".join(str(i * rng.choice([3, 5, 7])) for i in range(1, 40))
    items = "\n".join(f"- Step {i}: run `make target-{i}` and confirm the output ends with `OK`." for i in range(1, 15))
    return chat("List the build steps and a few multiples.", f"{items}\n\nMultiples: {nums}\n")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    code_chunks = repo_chunks(["src/**/*.cpp", "src/**/*.hpp", "src/**/*.mm", "shaders/**/*.metal", "tools/train/**/*.py",
                               "tools/packers/**/*.py", "tools/common/*.py"], ("tools/eval",), 2400)
    prose_chunks = repo_chunks(["docs/plans/*.md", "README.md", "AGENTS.md"], (), 3000)
    print(f"repo code chunks={len(code_chunks)} prose chunks={len(prose_chunks)}")

    n = lambda base: max(1, int(round(base * args.scale)))
    shards: list[tuple[str, str]] = []
    for _ in range(n(14)):
        shards.append(("math", shard_math(rng)))
    for i in range(n(12)):
        shards.append(("codegen", shard_codegen(rng, ["python", "ts", "rust", "cpp"][i % 4])))
    for _ in range(n(4)):
        shards.append(("algos", shard_algos(rng)))
    for _ in range(n(14)):
        shards.append(("repo_code", shard_repo_code(rng, code_chunks)))
    for _ in range(n(8)):
        shards.append(("repo_prose", shard_repo_prose(rng, prose_chunks)))
    for _ in range(n(10)):
        shards.append(("chat_json", shard_json_chat(rng)))
    for _ in range(n(8)):
        shards.append(("repetition", shard_repetition(rng)))
    rng.shuffle(shards)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for kind, text in shards:
            f.write(json.dumps({"prompt": text, "kind": kind}, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"wrote {len(shards)} prompts, {sum(len(t) for _, t in shards)} chars -> {out}")
    print(dict(Counter(k for k, _ in shards)))


if __name__ == "__main__":
    main()

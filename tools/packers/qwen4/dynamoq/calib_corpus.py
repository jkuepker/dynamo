"""Deterministic multi-domain calibration corpus for DynamoQ (spec §3.3 `calib_corpus.py`).

Zero internet dependency.  Sources, all optional and merged in a fixed order:

  1. local files under `--corpus-dir` (`*.jsonl` with `{"text": ..., "domain": ...}` lines, or `*.txt`; the domain
     is the sub-directory / file stem when absent),
  2. the built-in multi-domain corpus below (code, math, reasoning, multilingual, chat/tool-use, long-context),
  3. the golden prompts under `tools/eval/golden/qwen4/` (`short_prompts.json`, `long_prompts.json`).

Documents are tokenised (HF `tokenizers` / `tiktoken` from the model dir when installed, else the byte fallback that
needs no files), shuffled per domain with a fixed-seed PCG64, interleaved round-robin across domains, EOS-joined and cut
into fixed-length `[n_seq, seq_len]` int32 sequences.  The manifest carries SHA-256 of every input file, the
tokenizer identity, the final token array and itself, so a calibration run is reproducible bit for bit.

CLI: `python -m tools.packers.qwen4.dynamoq.calib_corpus --out DIR [--corpus-dir D] [--model-dir M] [--seed 1234]
      [--seq-len 2048] [--max-tokens 8388608] [--no-builtin] [--no-golden]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

DEFAULT_SEED = 1234
DEFAULT_SEQ_LEN = 2048
DEFAULT_MAX_TOKENS = 8 * 1024 * 1024
DOMAINS = ("code", "math", "reasoning", "long_context", "multilingual", "chat_tools", "general")
GOLDEN_DIR = Path(__file__).resolve().parents[3] / "eval" / "golden" / "qwen4"
QWEN4_EOS = 248044
_QWEN4_PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------
class Tokenizer:
    name = "abstract"
    vocab_size = 0
    eos_id = 0

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def identity(self) -> dict[str, Any]:
        return {"kind": self.name, "vocab_size": self.vocab_size, "eos_id": self.eos_id}


class ByteTokenizer(Tokenizer):
    """UTF-8 bytes -> ids `0..255`; `eos_id` defaults to a value inside any vocab >= 257 (tiny fixture: 500)."""

    name = "bytes-v1"
    vocab_size = 256

    def __init__(self, eos_id: int = 256):
        self.eos_id = int(eos_id)

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


class HfTokenizersTokenizer(Tokenizer):
    name = "hf-tokenizers"

    def __init__(self, path: Path, eos_id: int):
        from tokenizers import Tokenizer as _T  # type: ignore[import-not-found]

        self.tok = _T.from_file(str(path))
        self.vocab_size = self.tok.get_vocab_size(with_added_tokens=True)
        self.eos_id = int(eos_id)
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def identity(self) -> dict[str, Any]:
        return {**super().identity(), "sha256": self.sha}


class TiktokenTokenizer(Tokenizer):
    name = "tiktoken"

    def __init__(self, path: Path, eos_id: int, vocab_size: int):
        import tiktoken  # type: ignore[import-not-found]
        from tiktoken.load import load_tiktoken_bpe  # type: ignore[import-not-found]

        ranks = load_tiktoken_bpe(str(path))
        self.enc = tiktoken.Encoding("qwen4", pat_str=_QWEN4_PAT, mergeable_ranks=ranks, special_tokens={})
        self.vocab_size, self.eos_id = int(vocab_size), int(eos_id)
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text, disallowed_special=())

    def identity(self) -> dict[str, Any]:
        return {**super().identity(), "sha256": self.sha}


def load_tokenizer(model_dir: str | os.PathLike[str] | None = None, eos_id: int | None = None,
                   vocab_size: int | None = None) -> Tokenizer:
    """Best available tokenizer for `model_dir`; the byte fallback is always available and fully offline."""
    if model_dir is not None:
        md = Path(model_dir)
        eos = int(eos_id if eos_id is not None else QWEN4_EOS)
        tj = md / "tokenizer-compat" / "tokenizer.json"
        if tj.exists():
            try:
                return HfTokenizersTokenizer(tj, eos)
            except ImportError:
                pass
        tm = md / "tiktoken.model"
        if tm.exists():
            try:
                return TiktokenTokenizer(tm, eos, vocab_size or 248320)
            except ImportError:
                pass
        if tj.exists() or tm.exists():  # never calibrate a real model on byte ids just because a package is missing
            raise ImportError(f"{md} ships a tokenizer but neither `tokenizers` nor `tiktoken` can load it; "
                              "pip install tokenizers")
    if eos_id is not None and vocab_size is not None and not 256 <= int(eos_id) < int(vocab_size):
        raise ValueError("eos_id outside the vocabulary")
    return ByteTokenizer(eos_id if eos_id is not None else 256)


# ---------------------------------------------------------------------------
# Built-in multi-domain corpus (deterministic; no RNG)
# ---------------------------------------------------------------------------
_CODE = [
    "def fwht(x):\n    h = 1\n    while h < len(x):\n        for i in range(0, len(x), h * 2):\n            for j in range(i, i + h):\n                a, b = x[j], x[j + h]\n                x[j], x[j + h] = a + b, a - b\n        h *= 2\n    return x\n",
    "#include <cstdint>\nstatic inline uint64_t splitmix64(uint64_t v) {\n  v += 0x9E3779B97F4A7C15ull;\n  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;\n  v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;\n  return v ^ (v >> 31);\n}\n",
    "kernel void add_rows(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* c [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n    c[i] = a[i] + b[i];\n}\n",
    "class LRUCache:\n    def __init__(self, cap):\n        self.cap, self.d = cap, {}\n    def get(self, k):\n        if k not in self.d:\n            return -1\n        v = self.d.pop(k)\n        self.d[k] = v\n        return v\n    def put(self, k, v):\n        self.d.pop(k, None)\n        if len(self.d) >= self.cap:\n            self.d.pop(next(iter(self.d)))\n        self.d[k] = v\n",
    "fn gcd(a: u64, b: u64) -> u64 {\n    if b == 0 { a } else { gcd(b, a % b) }\n}\n\nfn main() {\n    println!(\"{}\", gcd(48, 18));\n}\n",
    "SELECT user_id, COUNT(*) AS n, AVG(latency_ms) FROM requests WHERE ts > now() - interval '1 day' GROUP BY user_id HAVING COUNT(*) > 10 ORDER BY n DESC LIMIT 20;\n",
    "const debounce = (fn, ms) => { let t; return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); }; };\n",
]
_REASONING = [
    "Question: A train leaves at 3 pm travelling 60 km/h and a second leaves at 4 pm travelling 90 km/h on the same track. When does the second catch the first?\nLet the first train have travelled t hours. Its distance is 60 t. The second has travelled t - 1 hours, so its distance is 90 (t - 1). Setting 60 t = 90 t - 90 gives 30 t = 90, so t = 3 hours after 3 pm, i.e. at 6 pm. Check: 60 * 3 = 180 km and 90 * 2 = 180 km. The answer is 6 pm.\n",
    "Premise: every prime greater than 2 is odd. 91 is odd, but 91 = 7 * 13, so oddness alone does not imply primality. To test a number n for primality it suffices to check divisibility by primes up to sqrt(n). For 97 the primes 2, 3, 5, 7 do not divide it, hence 97 is prime.\n",
    "Plan: (1) read the config, (2) validate the shapes, (3) stream the tensors one layer at a time, (4) accumulate the statistics in float64, (5) write the result atomically. Each step is checked before the next begins, because a silent shape error here would corrupt every later stage.\n",
    "Observation: the loss plateaued at step 4000 while the gradient norm kept growing. Hypothesis: the learning rate warm-up ended too late. Test: rerun with a shorter warm-up and compare. Result: the plateau disappears, so the hypothesis is supported.\n",
]
_MULTI = [
    "Die schnelle braune Füchsin springt über den faulen Hund. Am Morgen scheint die Sonne über den Bergen.\n",
    "Le renard brun rapide saute par-dessus le chien paresseux. Il fait beau aujourd'hui et nous irons au marché.\n",
    "El zorro marrón rápido salta sobre el perro perezoso. Mañana viajaremos a la costa para pasar el fin de semana.\n",
    "敏捷的棕色狐狸跳过了懒狗。今天天气很好，我们打算去公园散步，然后在河边吃午饭。\n",
    "素早い茶色の狐がのろまな犬を飛び越える。今日は天気が良いので、公園を散歩します。\n",
    "Быстрая коричневая лиса перепрыгивает через ленивую собаку. Сегодня хорошая погода, поэтому мы пойдём гулять.\n",
    "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.\n",
]
_CHAT = [
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nSummarise the benefits of block-wise quantisation in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>The user wants two sentences about block-wise quantisation.</think>Block-wise quantisation stores one scale per small group of weights, so outliers only distort their own block. This keeps accuracy high at 4 bits while adding well under one bit per weight of overhead.<|im_end|>\n",
    "<|im_start|>system\n# Tools\n\n<tools>\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"string\"}}\n</tools><|im_end|>\n<|im_start|>user\nWhat is the weather in Lisbon?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nLisbon\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
    "<|im_start|>user\nWrite a haiku about autumn.<|im_end|>\n<|im_start|>assistant\n<think></think>Crimson leaves descend,\nquiet wind carries the year\ntoward the cold earth.<|im_end|>\n",
]


def _math_docs() -> list[str]:
    docs = []
    for a in range(3, 60, 4):
        b = a * 3 + 7
        docs.append(f"Problem: Mia has {a} apples and buys {b} more, then gives away {a + 2}. How many does she have?\n"
                    f"Solution: {a} + {b} = {a + b}. Then {a + b} - {a + 2} = {b - 2}. Answer: {b - 2}.\n")
    docs += [
        "Solve 2x^2 - 8x + 6 = 0. Divide by 2: x^2 - 4x + 3 = 0, which factors as (x - 1)(x - 3) = 0, so x = 1 or x = 3.\n",
        "The derivative of f(x) = x^3 sin x is f'(x) = 3x^2 sin x + x^3 cos x by the product rule.\n",
        "Compute the sum 1 + 2 + ... + n = n(n + 1) / 2. For n = 100 this is 5050.\n",
        "Let A be a 2x2 matrix with eigenvalues 3 and 5. Then det A = 15 and trace A = 8.\n",
    ]
    return docs


def builtin_documents() -> dict[str, list[str]]:
    code = list(_CODE)
    reasoning = list(_REASONING)
    multi = list(_MULTI)
    chat = list(_CHAT)
    math = _math_docs()
    # long-context: deterministic concatenations of the other domains, each far longer than one sequence
    pool = code + reasoning + multi + chat + math
    long_docs = []
    for k in range(4):
        long_docs.append("\n".join(pool[(k * 5 + j) % len(pool)] for j in range(len(pool) * 2)))
    return {"code": code, "math": math, "reasoning": reasoning, "multilingual": multi, "chat_tools": chat,
            "long_context": long_docs}


def golden_documents(golden_dir: Path = GOLDEN_DIR) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for fn, dom in (("short_prompts.json", "general"), ("long_prompts.json", "long_context")):
        p = golden_dir / fn
        if not p.exists():
            continue
        for e in json.loads(p.read_text()).get("prompts", []):
            if isinstance(e, dict) and isinstance(e.get("text"), str):
                out.setdefault(dom, []).append(e["text"])
    return out


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------
def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def local_documents(root: Path) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    """(docs per domain, per-file manifest rows) for `*.jsonl` / `*.txt` under `root` (sorted, deterministic)."""
    docs: dict[str, list[str]] = {}
    rows: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in (".jsonl", ".txt"):
            continue
        rel = p.relative_to(root)
        default_dom = rel.parts[0] if len(rel.parts) > 1 else p.stem
        n = 0
        if p.suffix == ".jsonl":
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    o = json.loads(line)
                    text = o["text"] if isinstance(o, dict) else str(o)
                    dom = (o.get("domain") if isinstance(o, dict) else None) or default_dom
                    docs.setdefault(dom, []).append(text)
                    n += 1
        else:
            docs.setdefault(default_dom, []).append(p.read_text(encoding="utf-8"))
            n = 1
        rows.append({"path": str(rel), "sha256": _sha256_file(p), "bytes": p.stat().st_size, "docs": n})
    return docs, rows


# ---------------------------------------------------------------------------
# Corpus assembly
# ---------------------------------------------------------------------------
@dataclass
class CalibCorpus:
    tokens: np.ndarray                      # int32 [n_seq, seq_len]
    seq_domain: list[str]                   # domain of the first document in each sequence
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def n_seq(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.tokens.shape[1])

    def sha256(self) -> str:
        return self.manifest["manifest_sha256"]

    def save(self, out_dir: str | os.PathLike[str]) -> Path:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "tokens.npy", self.tokens)
        (d / "manifest.json").write_text(json.dumps(self.manifest, indent=1, sort_keys=True))
        return d

    @classmethod
    def load(cls, out_dir: str | os.PathLike[str], *, verify: bool = True) -> "CalibCorpus":
        d = Path(out_dir)
        tokens = np.load(d / "tokens.npy")
        man = json.loads((d / "manifest.json").read_text())
        if verify:
            if hashlib.sha256(np.ascontiguousarray(tokens, dtype="<i4").tobytes()).hexdigest() != man["tokens_sha256"]:
                raise ValueError("calibration tokens do not match the manifest SHA-256")
            if _manifest_hash(man) != man["manifest_sha256"]:
                raise ValueError("manifest SHA-256 mismatch")
        return cls(tokens.astype(np.int32, copy=False), list(man.get("seq_domain", [])), man)


def _manifest_hash(man: dict[str, Any]) -> str:
    body = {k: v for k, v in man.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_corpus(
    *,
    tokenizer: Tokenizer | None = None,
    corpus_dir: str | os.PathLike[str] | None = None,
    include_builtin: bool = True,
    include_golden: bool = True,
    golden_dir: str | os.PathLike[str] | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    seed: int = DEFAULT_SEED,
    repeat: bool = False,
    domain_weights: dict[str, float] | None = None,
) -> CalibCorpus:
    """Assemble the calibration token matrix.  `repeat=True` cycles the (re-shuffled) corpus up to `max_tokens`;
    otherwise the corpus is used once (so tiny local corpora yield tiny, still deterministic, calibration sets)."""
    tok = tokenizer or ByteTokenizer()
    sources: list[dict[str, Any]] = []
    docs: dict[str, list[str]] = {}

    def merge(extra: dict[str, list[str]]) -> None:
        for dom, lst in extra.items():
            docs.setdefault(dom, []).extend(lst)

    if corpus_dir is not None:
        loc, rows = local_documents(Path(corpus_dir))
        merge(loc)
        sources += [{"kind": "local", **r} for r in rows]
    if include_builtin:
        b = builtin_documents()
        merge(b)
        sources.append({"kind": "builtin", "sha256": hashlib.sha256(
            json.dumps(b, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "docs": sum(len(v) for v in b.values())})
    if include_golden:
        g = golden_documents(Path(golden_dir) if golden_dir else GOLDEN_DIR)
        merge(g)
        for fn in ("short_prompts.json", "long_prompts.json"):
            p = (Path(golden_dir) if golden_dir else GOLDEN_DIR) / fn
            if p.exists():
                sources.append({"kind": "golden", "path": fn, "sha256": _sha256_file(p)})
    doms = sorted(d for d, v in docs.items() if v)
    if not doms:
        raise ValueError("no calibration documents found")
    rng = np.random.Generator(np.random.PCG64(seed))
    per_dom_tokens = {d: [tok.encode(t) for t in docs[d]] for d in doms}
    weights = {d: float((domain_weights or {}).get(d, 1.0)) for d in doms}
    eos = tok.eos_id

    n_target = max(1, max_tokens // seq_len)
    stream: list[int] = []
    stream_dom: list[tuple[int, str]] = []   # (start offset, domain) of each doc
    epoch = 0
    produced_docs = 0
    while True:
        orders = {d: list(rng.permutation(len(per_dom_tokens[d]))) for d in doms}
        cursor = {d: 0 for d in doms}
        credit = {d: 0.0 for d in doms}
        progressed = False
        while any(cursor[d] < len(orders[d]) for d in doms):
            for d in doms:   # weighted round-robin (deterministic credit scheme)
                credit[d] += weights[d]
                while credit[d] >= 1.0 and cursor[d] < len(orders[d]):
                    ids = per_dom_tokens[d][orders[d][cursor[d]]]
                    cursor[d] += 1
                    credit[d] -= 1.0
                    if not ids:
                        continue
                    stream_dom.append((len(stream), d))
                    stream.extend(ids)
                    stream.append(eos)
                    produced_docs += 1
                    progressed = True
            if len(stream) >= n_target * seq_len:
                break
        epoch += 1
        if len(stream) >= n_target * seq_len or not repeat or not progressed:
            break
    n_seq = min(n_target, len(stream) // seq_len)
    if n_seq == 0:
        raise ValueError(f"corpus has {len(stream)} tokens, fewer than one sequence of {seq_len}")
    arr = np.asarray(stream[: n_seq * seq_len], dtype=np.int32).reshape(n_seq, seq_len)
    starts = np.asarray([s for s, _ in stream_dom])
    seq_domain = [stream_dom[max(0, int(np.searchsorted(starts, i * seq_len, side="right")) - 1)][1] for i in range(n_seq)]
    man: dict[str, Any] = {
        "version": 1, "seed": seed, "seq_len": seq_len, "n_seq": n_seq, "tokens": n_seq * seq_len,
        "max_tokens": max_tokens, "repeat": repeat, "epochs": epoch, "docs_used": produced_docs,
        "domains": {d: {"docs": len(docs[d]), "tokens": int(sum(len(x) for x in per_dom_tokens[d]))} for d in doms},
        "domain_weights": weights, "tokenizer": tok.identity(), "sources": sources, "seq_domain": seq_domain,
        "tokens_sha256": hashlib.sha256(np.ascontiguousarray(arr, dtype="<i4").tobytes()).hexdigest(),
    }
    man["manifest_sha256"] = _manifest_hash(man)
    return CalibCorpus(arr, seq_domain, man)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the deterministic DynamoQ calibration corpus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus-dir")
    ap.add_argument("--model-dir", help="HF model dir (tokenizer + eos id); omit for the offline byte tokenizer")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--repeat", action="store_true")
    ap.add_argument("--no-builtin", action="store_true")
    ap.add_argument("--no-golden", action="store_true")
    a = ap.parse_args(argv)
    eos = vocab = None
    if a.model_dir:
        tc = json.loads((Path(a.model_dir) / "config.json").read_text())
        tc = tc.get("text_config", tc)
        eos, vocab = tc.get("eos_token_id", QWEN4_EOS), tc.get("vocab_size")
    tok = load_tokenizer(a.model_dir, eos, vocab)
    c = build_corpus(tokenizer=tok, corpus_dir=a.corpus_dir, include_builtin=not a.no_builtin,
                     include_golden=not a.no_golden, seq_len=a.seq_len, max_tokens=a.max_tokens, seed=a.seed,
                     repeat=a.repeat)
    c.save(a.out)
    print(f"{c.n_seq} sequences x {c.seq_len} tokens  tokenizer={tok.name}  manifest_sha256={c.sha256()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

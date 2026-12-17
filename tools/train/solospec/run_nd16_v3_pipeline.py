#!/usr/bin/env python3
"""End-to-end `nd16-v3` SoloSpec pipeline: prompts -> `dynamo-bench --mode tap-dump` -> init ckpt -> SoloSpec train -> pack.

    # local (MPS on endor), everything under fleetq:
    python -m tools.train.solospec.run_nd16_v3_pipeline --backend local --work-dir .worktrees/nd16-v3
    # DGX Spark (CUDA on spark2): taps / init ckpt / embed rows synced, trained inside `fleetq --expect`, ckpt fetched back
    python -m tools.train.solospec.run_nd16_v3_pipeline --backend spark --host spark2 --work-dir .worktrees/nd16-v3
    # validate inputs, generate + leak-check the prompt file, print every command; no GPU job, no ssh, no rsync
    ... --dry-run

Stages (`--stages`, default all):

  1. `prompts`  `--n-prompts` (default 384) procedural / public-style prompts, balanced over the 8 domains
                `math, code, json, reasoning, chat, prose, summarization, file_edit` (generators of
                `nax_draft16/gen_onpolicy_corpus.py`), de-duplicated, chat-templated, then checked by the
                BetterBench / `tools/eval` leakage guard (exact normalised match or a shared 8-gram window ABORTS).
                Zero benchmark prompts can reach the tap dump.
  2. `tapdump`  `dynamo-bench --model <target> --mode tap-dump --prompts-file <prompts> --out <work>/taps` (batch mode,
                `--skip-existing` resume), on endor's GPU through `fleetq run --load gpu --expect ...`.
  3. `convert`  `convert_dflash2.py --save-ckpt <work>/init/nd16_v3_init.pt --block-size 16` (skipped with
                `--init-ckpt`).
  4. `train`    `train_nd16_solospec.py --block-size 16 --carry-topk 8 --carry-beta 0.5 --carry-prob 0.5 --el-weight 2.7
                --ce-weight 0.3 --qat-start-frac 0.75 --steps 2000 --batch-size 4 --lr 3e-5` (`TRAIN_HPARAMS`).
                * `local`: `--device mps --target-bundle <target>` on endor (fleetq `--load gpu`).
                * `spark`: the embedding rows the trainer needs (prompt ids + mask + the 65,536-row shortlist for
                  Prediction Carry) are extracted locally into `<work>/init/embed_rows.npz`; `tools/`, the tap shards,
                  the init ckpt and the npz are rsynced to `<host>:<remote-dir>`; DGX Spark OOM rules are checked
                  (`free -g` available >= `--min-avail-gb`, default 43, and `systemctl is-active earlyoom` == active)
                  and the run executes as `fleetq run --host <host> --expect <min> --load gpu --mem <GB> -- ssh ...`;
                  `ckpt_best.pt` is fetched back to `<work>/ckpt/`.
  5. `pack`     `pack_nd16.py --ckpt <work>/ckpt/ckpt_best.pt --out <out> --carry-topk 8 --carry-beta 0.5`
                (`ckpt_last.pt` only with an explicit warning when no QAT-validated best checkpoint exists).

`--dry-run` never executes a subprocess (no `dynamo-bench`, ssh, rsync, fleetq or trainer); it still writes the prompt
file + `plan.json` and exits 2 when a required input path is missing.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import subprocess
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.train.nax_draft16 import gen_onpolicy_corpus as gc  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------------------------------------
DOMAINS: tuple[str, ...] = ("math", "code", "json", "reasoning", "chat", "prose", "summarization", "file_edit")
# pipeline domain -> `gen_onpolicy_corpus` generator category
DOMAIN_SOURCE: dict[str, str] = {"math": "math", "code": "code", "json": "json_api", "reasoning": "logic",
                                 "chat": "chat", "prose": "prose", "summarization": "summarization",
                                 "file_edit": "diff_edit"}
MIN_PROMPTS, MAX_PROMPTS, DEFAULT_PROMPTS = 64, 8192, 384
STAGES: tuple[str, ...] = ("prompts", "tapdump", "convert", "train", "pack")
BACKENDS: tuple[str, ...] = ("local", "spark")
TRAIN_HPARAMS: dict[str, Any] = {
    "block_size": 16, "carry_topk": 8, "carry_beta": 0.5, "carry_prob": 0.5, "el_weight": 2.7, "ce_weight": 0.3,
    "qat_start_frac": 0.75, "steps": 2000, "batch_size": 4, "lr": 3e-5,
}
DEFAULT_WEIGHTS = Path(".worktrees/weights")
DEFAULT_TARGET = DEFAULT_WEIGHTS / "qwen4-35b-a3b-dynamoq.dynamo"
DEFAULT_TARGET_DIR = DEFAULT_WEIGHTS / "Qwen4-35B-A3B"
DEFAULT_DRAFTER_DIR = DEFAULT_WEIGHTS / "Qwen4-35B-A3B-Dflash2"
DEFAULT_OUT = DEFAULT_WEIGHTS / "qwen4-35b-a3b-nd16-v3.dynamo"
DEFAULT_BENCH = Path("build/dynamo-bench")
SPARK_MIN_AVAIL_GB = 43  # STATE.md `nd16-align-scale`: spark2 CUDA QAT ran with `earlyoom` active, `min_avail_gb >= 43`
_FREE_MEM_RE = re.compile(r"^Mem:\s+(.*)$", re.M)


class PipelineError(RuntimeError):
    """Configuration / preflight failure (bad args, missing input, DGX Spark OOM guard)."""


# ---------------------------------------------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------------------------------------------
def chat_template(user: str) -> str:
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def domain_counts(n: int) -> dict[str, int]:
    """Balanced per-domain counts summing to `n` (the first `n % 8` domains get one extra)."""
    base, extra = divmod(int(n), len(DOMAINS))
    return {d: base + (1 if i < extra else 0) for i, d in enumerate(DOMAINS)}


def build_prompts(n: int = DEFAULT_PROMPTS, seed: int = 0) -> list[dict[str, str]]:
    """`[{"prompt": chat-templated user turn, "kind": domain, "user": raw}]`: unique, deterministic in `(n, seed)`,
    balanced over `DOMAINS`, interleaved (seeded shuffle) so any prefix of the file is still multi-domain."""
    if not (MIN_PROMPTS <= int(n) <= MAX_PROMPTS):
        raise PipelineError(f"--n-prompts must be in [{MIN_PROMPTS}, {MAX_PROMPTS}], got {n}")
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for dom, cnt in domain_counts(n).items():
        gens = gc._GENERATORS[DOMAIN_SOURCE[dom]]
        rng = random.Random((int(seed) * 1_000_003) ^ zlib.crc32(dom.encode()))
        made = attempts = 0
        while made < cnt:
            attempts += 1
            if attempts > cnt * 400:
                raise PipelineError(f"cannot generate {cnt} unique {dom!r} prompts (got {made}); lower --n-prompts")
            _, fn = gens[made % len(gens)]
            user = fn(rng)
            key = gc.normalize(user)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"prompt": chat_template(user), "kind": dom, "user": user})
            made += 1
    random.Random(int(seed) + 17).shuffle(rows)
    return rows


def diversity_report(rows: Sequence[dict[str, str]]) -> dict[str, Any]:
    counts = {d: 0 for d in DOMAINS}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    uniq = len({gc.normalize(r["user"]) for r in rows})
    return {"n": len(rows), "counts": counts, "unique": uniq, "min": min(counts.values()), "max": max(counts.values())}


def check_diversity(rows: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Every domain present, per-domain counts within 1 of each other, every prompt unique."""
    rep = diversity_report(rows)
    if set(rep["counts"]) != set(DOMAINS):
        raise PipelineError(f"unexpected prompt domains {sorted(set(rep['counts']) - set(DOMAINS))}")
    if rep["min"] < 1 or rep["max"] - rep["min"] > 1:
        raise PipelineError(f"prompt domains unbalanced: {rep['counts']}")
    if rep["unique"] != rep["n"]:
        raise PipelineError(f"{rep['n'] - rep['unique']} duplicate prompts")
    return rep


def leak_roots(extra: Iterable[str | Path] = (), *, betterbench_root: str | Path | None = None,
               no_default: bool = False) -> list[Path]:
    """Benchmark roots scanned by the leakage guard: `tools/eval` + BetterBench (when present) + `extra`."""
    roots = [Path(p) for p in extra]
    if not no_default:
        roots += [_REPO_ROOT / "tools" / "eval", Path(betterbench_root) if betterbench_root else gc.BETTERBENCH]
    out: list[Path] = []
    for r in roots:
        if r.exists() and r not in out:
            out.append(r)
    return out


def check_contamination(rows: Sequence[dict[str, str]], roots: Sequence[str | Path]) -> int:
    """Raise `gen_onpolicy_corpus.LeakageError` when any prompt (raw user text) overlaps a benchmark string under
    `roots` (exact normalised match or a shared 8-word window).  Returns the number of prompts checked."""
    gc.check_leakage([r["user"] for r in rows], roots)
    return len(rows)


def write_prompts(rows: Sequence[dict[str, str]], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "kind": r["kind"]}, ensure_ascii=False) + "\n")
    return p


# ---------------------------------------------------------------------------------------------------------------------
# command builders (pure: argv lists only)
# ---------------------------------------------------------------------------------------------------------------------
def fleetq_wrap(cmd: Sequence[str], *, host: str, label: str, expect: int, load: str = "gpu",
                mem_gb: int | None = None, fleetq_bin: str = "fleetq") -> list[str]:
    out = [fleetq_bin, "run", "--host", host, "--expect", str(int(expect)), "--load", load, "--label", label]
    if mem_gb:
        out += ["--mem", str(int(mem_gb))]
    return out + ["--", *map(str, cmd)]


def tap_dump_cmd(bench_bin: str | Path, target: str | Path, prompts: str | Path, taps_dir: str | Path, *,
                 tokenizer_dir: str | Path | None, max_prompt_tokens: int = 0, skip_existing: bool = True) -> list[str]:
    cmd = [str(bench_bin), "--model", str(target), "--mode", "tap-dump", "--prompts-file", str(prompts),
           "--out", str(taps_dir)]
    if tokenizer_dir is not None:
        cmd += ["--tokenizer-dir", str(tokenizer_dir)]
    if max_prompt_tokens > 0:
        cmd += ["--max-prompt-tokens", str(int(max_prompt_tokens))]
    if skip_existing:
        cmd += ["--skip-existing"]
    return cmd


def convert_cmd(python: str, drafter_dir: str | Path, target_dir: str | Path, init_ckpt: str | Path, *,
                block_size: int = 16, shortlist: int = 65536) -> list[str]:
    return [python, "-m", "tools.train.nax_draft16.convert_dflash2", "--drafter", str(drafter_dir),
            "--target", str(target_dir), "--save-ckpt", str(init_ckpt), "--block-size", str(int(block_size)),
            "--shortlist", str(int(shortlist))]


def train_cmd(python: str, taps_dirs: Sequence[str | Path], init_ckpt: str | Path, out_bundle: str | Path,
              ckpt_dir: str | Path, *, device: str, target_bundle: str | Path | None = None,
              embed_npz: str | Path | None = None, hparams: dict[str, Any] | None = None, eval_every: int = 100,
              seed: int = 42) -> list[str]:
    if (target_bundle is None) == (embed_npz is None):
        raise PipelineError("train_cmd needs exactly one of target_bundle / embed_npz")
    hp = {**TRAIN_HPARAMS, **(hparams or {})}
    cmd = [python, "-m", "tools.train.solospec.train_nd16_solospec", "--taps-dir", *map(str, taps_dirs),
           "--init-ckpt", str(init_ckpt), "--out", str(out_bundle), "--ckpt-dir", str(ckpt_dir), "--device", device]
    cmd += ["--target-bundle", str(target_bundle)] if target_bundle is not None else ["--embed-npz", str(embed_npz)]
    for k in ("block_size", "carry_topk", "carry_beta", "carry_prob", "el_weight", "ce_weight", "qat_start_frac",
              "steps", "batch_size", "lr"):
        cmd += [f"--{k.replace('_', '-')}", _fmt(hp[k])]
    cmd += ["--eval-every", str(int(eval_every)), "--seed", str(int(seed))]
    return cmd


def pack_cmd(python: str, ckpt: str | Path, out: str | Path, *, carry_topk: int = 8, carry_beta: float = 0.5,
             litetree: str | Path | None = None) -> list[str]:
    cmd = [python, "-m", "tools.train.nax_draft16.pack_nd16", "--ckpt", str(ckpt), "--out", str(out),
           "--carry-topk", str(int(carry_topk)), "--carry-beta", _fmt(carry_beta)]
    if litetree is not None:
        cmd += ["--litetree", str(litetree)]
    return cmd


def spark_preflight_cmds(host: str) -> list[list[str]]:
    return [["ssh", host, "free", "-g"], ["ssh", host, "systemctl", "is-active", "earlyoom"]]


def rsync_cmd(src: str | Path, dst: str, *, delete: bool = False) -> list[str]:
    cmd = ["rsync", "-a", "--partial", "--exclude", "__pycache__"]
    if delete:
        cmd.append("--delete")
    return cmd + [str(src), dst]


def _fmt(v: Any) -> str:
    return repr(v) if isinstance(v, float) else str(v)


def parse_free_g(text: str) -> int:
    """`available` GB from `free -g` (`Mem: total used free shared buff/cache available`)."""
    m = _FREE_MEM_RE.search(text or "")
    if not m:
        raise PipelineError(f"cannot parse `free -g` output: {text!r}")
    cols = m.group(1).split()
    if len(cols) < 6:
        raise PipelineError(f"`free -g` has no 'available' column: {text!r}")
    return int(cols[5])


def check_spark_guard(free_text: str, earlyoom_text: str, *, min_avail_gb: int = SPARK_MIN_AVAIL_GB) -> int:
    """DGX Spark OOM rules: `earlyoom` must be active and `available >= min_avail_gb`.  Returns available GB."""
    state = (earlyoom_text or "").strip().splitlines()[-1:] or [""]
    if state[0].strip() != "active":
        raise PipelineError(f"earlyoom is not active on the Spark host ({state[0].strip()!r}); refusing to train")
    avail = parse_free_g(free_text)
    if avail < int(min_avail_gb):
        raise PipelineError(f"only {avail} GB available on the Spark host (< {min_avail_gb} GB); refusing to train")
    return avail


# ---------------------------------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    name: str
    stage: str
    argv: list[str] | None = None                 # subprocess (PYTHONPATH = this checkout)
    fn: Callable[[], Any] | None = None           # in-process action (never run under --dry-run unless `safe`)
    note: str = ""
    safe: bool = False                            # in-process step that is also run under --dry-run (no GPU / net)

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name, "stage": self.stage, "argv": self.argv, "note": self.note,
                "cmd": shlex.join(self.argv) if self.argv else None}


@dataclass
class Pipeline:
    args: argparse.Namespace
    steps: list[Step] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def work(self) -> Path:
        return Path(self.args.work_dir)

    @property
    def prompts_path(self) -> Path:
        return self.work / "prompts.jsonl"

    @property
    def taps_dir(self) -> Path:
        return Path(self.args.taps_dir) if self.args.taps_dir else self.work / "taps"

    @property
    def init_ckpt(self) -> Path:
        return Path(self.args.init_ckpt) if self.args.init_ckpt else self.work / "init" / "nd16_v3_init.pt"

    @property
    def embed_npz(self) -> Path:
        return self.work / "init" / "embed_rows.npz"

    @property
    def ckpt_dir(self) -> Path:
        return self.work / "ckpt"


def _require(pl: Pipeline, what: str, path: str | Path | None, *, kind: str = "any") -> None:
    if path is None:
        pl.missing.append(f"{what}: not given")
        return
    p = Path(path)
    ok = p.is_dir() if kind == "dir" else (p.is_file() if kind == "file" else p.exists())
    if not ok:
        pl.missing.append(f"{what}: {p} ({'directory' if kind == 'dir' else 'file' if kind == 'file' else 'path'} "
                          "not found)")


def validate_args(a: argparse.Namespace) -> None:
    if a.backend not in BACKENDS:
        raise PipelineError(f"--backend must be one of {BACKENDS}")
    if a.backend == "spark" and not a.host:
        raise PipelineError("--backend spark needs --host (e.g. spark2)")
    if a.backend == "local" and a.host not in (None, "", "endor"):
        raise PipelineError("--host only applies to --backend spark (local runs on endor)")
    stages = [s for s in a.stages.split(",") if s]
    bad = [s for s in stages if s not in STAGES]
    if bad or not stages:
        raise PipelineError(f"--stages must be a comma list of {STAGES}, got {a.stages!r}")
    if not (MIN_PROMPTS <= a.n_prompts <= MAX_PROMPTS):
        raise PipelineError(f"--n-prompts must be in [{MIN_PROMPTS}, {MAX_PROMPTS}], got {a.n_prompts}")
    if a.steps < 1 or a.batch_size < 1 or not (a.lr > 0):
        raise PipelineError("--steps / --batch-size must be >= 1 and --lr > 0")
    if a.min_avail_gb < 0 or a.expect_train < 1 or a.expect_tapdump < 1:
        raise PipelineError("--min-avail-gb must be >= 0 and --expect-* >= 1")
    if Path(a.out).suffix != ".dynamo":
        raise PipelineError(f"--out must be a .dynamo path, got {a.out}")


def build_pipeline(a: argparse.Namespace) -> Pipeline:
    """Validate arguments + input paths and assemble the step list (nothing runs here)."""
    validate_args(a)
    pl = Pipeline(a)
    stages = [s for s in a.stages.split(",") if s]
    py = a.python
    hp = {**TRAIN_HPARAMS, "steps": a.steps, "batch_size": a.batch_size, "lr": a.lr}
    wrap = (lambda cmd, **k: fleetq_wrap(cmd, fleetq_bin=a.fleetq_bin, **k)) if not a.no_fleetq else \
        (lambda cmd, **k: list(map(str, cmd)))

    if "prompts" in stages:
        pl.steps.append(Step("prompts", "prompts", fn=lambda: _stage_prompts(pl), safe=True,
                             note=f"{a.n_prompts} prompts over {len(DOMAINS)} domains -> {pl.prompts_path}"))
    elif "tapdump" in stages:
        _require(pl, "prompts file (stage 'prompts' skipped)", pl.prompts_path, kind="file")

    if "tapdump" in stages:
        _require(pl, "dynamo-bench binary", a.bench_bin, kind="file")
        _require(pl, "target bundle", a.target, kind="file")
        _require(pl, "tokenizer dir", a.tokenizer_dir, kind="dir")
        cmd = tap_dump_cmd(a.bench_bin, a.target, pl.prompts_path, pl.taps_dir, tokenizer_dir=a.tokenizer_dir,
                           max_prompt_tokens=a.max_prompt_tokens)
        pl.steps.append(Step("tapdump", "tapdump", argv=wrap(cmd, host="endor", label="nd16-v3-tapdump",
                                                                 expect=a.expect_tapdump, load="gpu")))
    elif {"train"} & set(stages):
        _require(pl, "tap-dump dir (stage 'tapdump' skipped)", pl.taps_dir, kind="dir")

    if "convert" in stages and not a.init_ckpt:
        _require(pl, "Dflash2 drafter dir", a.drafter_dir, kind="dir")
        _require(pl, "HF target dir", a.target_dir, kind="dir")
        pl.steps.append(Step("convert", "convert", argv=convert_cmd(py, a.drafter_dir, a.target_dir, pl.init_ckpt,
                                                                    block_size=TRAIN_HPARAMS["block_size"])))
    elif "train" in stages:
        _require(pl, "init ckpt", pl.init_ckpt, kind="file")

    if "train" in stages:
        if a.backend == "local":
            _require(pl, "target bundle (embedding rows)", a.target, kind="file")
            cmd = train_cmd(py, [pl.taps_dir], pl.init_ckpt, pl.work / "nd16_v3_final.dynamo", pl.ckpt_dir,
                            device=a.device or "mps", target_bundle=a.target, hparams=hp, eval_every=a.eval_every,
                            seed=a.seed)
            pl.steps.append(Step("train", "train", argv=wrap(cmd, host="endor", label="nd16-v3-solospec",
                                                             expect=a.expect_train, load="gpu")))
        else:
            _require(pl, "target bundle (embedding rows)", a.target, kind="file")
            _spark_steps(pl, hp)

    if "pack" in stages:
        if "train" not in stages:
            _require(pl, "trained ckpt dir (stage 'train' skipped)", pl.ckpt_dir, kind="dir")
        _require(pl, "output dir", Path(a.out).parent, kind="dir")
        pl.steps.append(Step("pack", "pack", fn=lambda: _stage_pack(pl),
                             argv=pack_cmd(py, pl.ckpt_dir / "ckpt_best.pt", a.out,
                                           carry_topk=TRAIN_HPARAMS["carry_topk"],
                                           carry_beta=TRAIN_HPARAMS["carry_beta"],
                                           litetree=a.litetree or None),
                             note="ckpt_best.pt (falls back to ckpt_last.pt with a warning)"))
    return pl


def _spark_steps(pl: Pipeline, hp: dict[str, Any]) -> None:
    a = pl.args
    host, rdir = a.host, a.remote_dir.rstrip("/")
    remote = lambda sub: f"{host}:{rdir}/{sub}"  # noqa: E731
    pl.steps.append(Step("embed-rows", "train", fn=lambda: _stage_embed_rows(pl),
                         note=f"extract prompt + mask + shortlist embedding rows -> {pl.embed_npz}"))
    for c in spark_preflight_cmds(host):
        pl.steps.append(Step("spark-preflight", "train", argv=c,
                             note=f"DGX Spark OOM rules: earlyoom active, available >= {a.min_avail_gb} GB"))
    pl.steps.append(Step("spark-guard", "train", fn=lambda: _stage_spark_guard(pl)))
    pl.steps.append(Step("sync-mkdir", "train", argv=["ssh", host, "mkdir", "-p", f"{rdir}/repo", f"{rdir}/taps",
                                                       f"{rdir}/init", f"{rdir}/out/ckpt"]))
    pl.steps.append(Step("sync-code", "train", argv=rsync_cmd(_REPO_ROOT / "tools", remote("repo/"), delete=True)))
    pl.steps.append(Step("sync-taps", "train", argv=rsync_cmd(f"{pl.taps_dir}/", remote("taps/"))))
    pl.steps.append(Step("sync-init", "train", argv=rsync_cmd(pl.init_ckpt, remote("init/nd16_v3_init.pt"))))
    pl.steps.append(Step("sync-embed", "train", argv=rsync_cmd(pl.embed_npz, remote("init/embed_rows.npz"))))
    # paths relative to `<remote-dir>` (the remote shell `cd`s there; `repo/tools` is on PYTHONPATH)
    tc = train_cmd(a.remote_python, ["taps"], "init/nd16_v3_init.pt", "out/nd16_v3_final.dynamo", "out/ckpt",
                   device=a.device or "cuda", embed_npz="init/embed_rows.npz", hparams=hp, eval_every=a.eval_every,
                   seed=a.seed)
    remote_sh = (f"test \"$(systemctl is-active earlyoom)\" = active && cd {shlex.quote(rdir)} && "
                 f"PYTHONPATH=repo {shlex.join(tc)}")
    ssh = ["ssh", host, remote_sh]
    argv = ssh if a.no_fleetq else fleetq_wrap(ssh, host=host, label="nd16-v3-solospec", expect=a.expect_train,
                                               load="gpu", mem_gb=a.spark_mem_gb, fleetq_bin=a.fleetq_bin)
    pl.steps.append(Step("train", "train", argv=argv, note="remote SoloSpec training inside fleetq"))
    pl.steps.append(Step("fetch-ckpt", "train", fn=lambda: _stage_fetch(pl),
                         argv=rsync_cmd(remote("out/ckpt/ckpt_best.pt"), f"{pl.ckpt_dir}/"),
                         note="ckpt_best.pt (ckpt_last.pt fallback with a warning)"))


# ---------------------------------------------------------------------------------------------------------------------
# in-process stages
# ---------------------------------------------------------------------------------------------------------------------
def _stage_prompts(pl: Pipeline) -> dict[str, Any]:
    a = pl.args
    rows = build_prompts(a.n_prompts, a.seed)
    rep = check_diversity(rows)
    roots = leak_roots(a.leak_root, betterbench_root=a.betterbench_root, no_default=a.no_default_leak_roots)
    bb = Path(a.betterbench_root) if a.betterbench_root else gc.BETTERBENCH
    if a.require_betterbench and not a.no_default_leak_roots and bb not in roots:
        raise PipelineError(f"--require-betterbench: BetterBench root {bb} not found")
    check_contamination(rows, roots)
    write_prompts(rows, pl.prompts_path)
    rep.update({"leak_roots": [str(r) for r in roots], "betterbench_scanned": bb in roots, "leaks": 0,
                "path": str(pl.prompts_path)})
    pl.report["prompts"] = rep
    print(f"[nd16-v3] prompts: {rep['n']} unique, domains {rep['counts']}, 0 leaks vs {rep['leak_roots']}"
          + ("" if rep["betterbench_scanned"] else "  (WARNING: BetterBench root not present on this host)"),
          flush=True)
    return rep


def _stage_embed_rows(pl: Pipeline) -> dict[str, Any]:
    """Embedding rows for `--embed-npz` training on a box without the target bundle (prompt ids + mask + shortlist)."""
    import numpy as np
    import torch

    from tools.train.nax_draft16.qat import pack_bf16_np
    from tools.train.nax_draft16.train import load_dynamo_embed_tokens, load_tap_dumps

    ck = torch.load(str(pl.init_ckpt), map_location="cpu", weights_only=True)
    lut = np.asarray(ck["shortlist_lut"].numpy(), dtype=np.int64)
    mask = int(dict(ck["spec"])["mask_token_id"])
    shards = load_tap_dumps([pl.taps_dir])
    ids = np.unique(np.concatenate([sh.prompt_ids.astype(np.int64) for sh in shards] + [lut, np.array([mask])]))
    rows = load_dynamo_embed_tokens(pl.args.target, token_ids=ids)
    u16 = np.frombuffer(pack_bf16_np(rows), dtype=np.uint16).reshape(rows.shape)
    pl.embed_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(pl.embed_npz, ids=ids.astype(np.int32), rows_bf16=u16)
    return {"rows": int(ids.shape[0]), "hidden": int(rows.shape[1])}


def _stage_spark_guard(pl: Pipeline) -> int:
    a = pl.args
    free = subprocess.run(["ssh", a.host, "free", "-g"], check=True, capture_output=True, text=True).stdout
    eo = subprocess.run(["ssh", a.host, "systemctl", "is-active", "earlyoom"], check=False, capture_output=True,
                        text=True).stdout
    avail = check_spark_guard(free, eo, min_avail_gb=a.min_avail_gb)
    print(f"[nd16-v3] {a.host}: earlyoom active, {avail} GB available (>= {a.min_avail_gb})", flush=True)
    return avail


def _stage_fetch(pl: Pipeline) -> Path:
    a = pl.args
    rdir = a.remote_dir.rstrip("/")
    pl.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best = subprocess.run(rsync_cmd(f"{a.host}:{rdir}/out/ckpt/ckpt_best.pt", f"{pl.ckpt_dir}/"), check=False)
    if best.returncode != 0:
        print("[nd16-v3] WARNING: no ckpt_best.pt on the Spark host (no QAT-validated best); fetching ckpt_last.pt",
              file=sys.stderr, flush=True)
        subprocess.run(rsync_cmd(f"{a.host}:{rdir}/out/ckpt/ckpt_last.pt", f"{pl.ckpt_dir}/"), check=True)
    return pick_ckpt(pl.ckpt_dir)


def pick_ckpt(ckpt_dir: str | Path) -> Path:
    """`ckpt_best.pt`, else `ckpt_last.pt` with a warning, else PipelineError."""
    d = Path(ckpt_dir)
    if (d / "ckpt_best.pt").is_file():
        return d / "ckpt_best.pt"
    if (d / "ckpt_last.pt").is_file():
        print(f"[nd16-v3] WARNING: {d}/ckpt_best.pt missing (no QAT-phase validation win); packing ckpt_last.pt",
              file=sys.stderr, flush=True)
        return d / "ckpt_last.pt"
    raise PipelineError(f"no ckpt_best.pt / ckpt_last.pt in {d}")


def _stage_pack(pl: Pipeline) -> Path:
    a = pl.args
    ck = pick_ckpt(pl.ckpt_dir)
    cmd = pack_cmd(a.python, ck, a.out, carry_topk=TRAIN_HPARAMS["carry_topk"], carry_beta=TRAIN_HPARAMS["carry_beta"],
                   litetree=a.litetree or None)
    print("[nd16-v3] $ " + shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=_subprocess_env())
    return Path(a.out)


def _subprocess_env() -> dict[str, str]:
    """`python -m tools....` must resolve to *this* checkout while relative paths stay relative to the caller's cwd."""
    pp = os.environ.get("PYTHONPATH", "")
    return {**os.environ, "PYTHONPATH": str(_REPO_ROOT) + (os.pathsep + pp if pp else "")}


# ---------------------------------------------------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------------------------------------------------
def execute(pl: Pipeline, *, dry_run: bool) -> int:
    pl.work.mkdir(parents=True, exist_ok=True)
    for st in pl.steps:
        if st.safe and st.fn is not None:
            st.fn()
            continue
        shown = shlex.join(st.argv) if st.argv else f"<in-process {st.name}>"
        print(f"[nd16-v3] {'(dry-run) ' if dry_run else ''}{st.name}: {shown}" + (f"   # {st.note}" if st.note else ""),
              flush=True)
        if dry_run:
            continue
        if st.fn is not None:
            st.fn()
        elif st.argv:
            subprocess.run(st.argv, check=True, env=_subprocess_env())
    plan = {"backend": pl.args.backend, "host": pl.args.host or "endor", "dry_run": dry_run, "out": str(pl.args.out),
            "train_hparams": {**TRAIN_HPARAMS, "steps": pl.args.steps, "batch_size": pl.args.batch_size,
                              "lr": pl.args.lr},
            "steps": [s.as_json() for s in pl.steps], "missing": pl.missing, "report": pl.report}
    (pl.work / "plan.json").write_text(json.dumps(plan, indent=1, default=str))
    return 0


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="nd16-v3 SoloSpec pipeline: prompts -> tap-dump -> train -> pack",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--backend", choices=BACKENDS, default="local")
    ap.add_argument("--host", default=None, help="Spark host for --backend spark (e.g. spark2)")
    ap.add_argument("--work-dir", default=".worktrees/nd16-v3")
    ap.add_argument("--stages", default=",".join(STAGES), help="comma list of " + ", ".join(STAGES))
    ap.add_argument("--dry-run", action="store_true", help="validate + write prompts/plan, never run a subprocess")
    ap.add_argument("--n-prompts", type=int, default=DEFAULT_PROMPTS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--leak-root", action="append", default=[], help="extra benchmark root for the leakage guard")
    ap.add_argument("--betterbench-root", default=None, help=f"default {gc.BETTERBENCH}")
    ap.add_argument("--require-betterbench", action="store_true", help="fail when the BetterBench root is absent")
    ap.add_argument("--no-default-leak-roots", action="store_true", help="skip tools/eval + BetterBench (tests only)")
    ap.add_argument("--target", default=str(DEFAULT_TARGET), help="target .dynamo (tap-dump + embedding rows)")
    ap.add_argument("--tokenizer-dir", default=str(DEFAULT_TARGET_DIR))
    ap.add_argument("--target-dir", default=str(DEFAULT_TARGET_DIR), help="HF target dir for convert_dflash2")
    ap.add_argument("--drafter-dir", default=str(DEFAULT_DRAFTER_DIR), help="HF Qwen4-35B-A3B-Dflash2 dir")
    ap.add_argument("--init-ckpt", default="", help="existing nax_draft16_ckpt_v1 (skips convert)")
    ap.add_argument("--taps-dir", default="", help="existing tap-dump root (default <work>/taps)")
    ap.add_argument("--bench-bin", default=str(DEFAULT_BENCH))
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--litetree", default="", help="optional LiteTree .safetensors to embed on pack")
    ap.add_argument("--python", default=sys.executable or "python3")
    ap.add_argument("--remote-python", default="python3")
    ap.add_argument("--remote-dir", default="nd16-v3", help="Spark work dir (relative to the remote $HOME)")
    ap.add_argument("--device", default="", help="trainer device (default mps local / cuda spark)")
    ap.add_argument("--steps", type=int, default=TRAIN_HPARAMS["steps"])
    ap.add_argument("--batch-size", type=int, default=TRAIN_HPARAMS["batch_size"])
    ap.add_argument("--lr", type=float, default=TRAIN_HPARAMS["lr"])
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--min-avail-gb", type=int, default=SPARK_MIN_AVAIL_GB)
    ap.add_argument("--spark-mem-gb", type=int, default=60, help="fleetq --mem for the Spark training job")
    ap.add_argument("--expect-train", type=int, default=240, help="fleetq --expect minutes for training")
    ap.add_argument("--expect-tapdump", type=int, default=45, help="fleetq --expect minutes for the tap dump")
    ap.add_argument("--fleetq-bin", default="fleetq")
    ap.add_argument("--no-fleetq", action="store_true", help="run GPU jobs directly (already inside a fleetq job)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = make_parser()
    a = ap.parse_args(argv)
    try:
        pl = build_pipeline(a)
        if pl.missing and not a.dry_run:
            raise PipelineError("missing inputs:\n  " + "\n  ".join(pl.missing))
        rc = execute(pl, dry_run=a.dry_run)
    except PipelineError as e:
        print(f"[nd16-v3] ERROR: {e}", file=sys.stderr)
        return 2
    except gc.LeakageError as e:
        print(f"[nd16-v3] LEAKAGE: {e}", file=sys.stderr)
        return 3
    if pl.missing:
        print("[nd16-v3] (dry-run) missing inputs:\n  " + "\n  ".join(pl.missing), file=sys.stderr)
        return 2
    print(f"[nd16-v3] {'dry-run OK' if a.dry_run else 'done'}: {len(pl.steps)} steps, plan {pl.work / 'plan.json'}",
          flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

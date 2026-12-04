#!/usr/bin/env python3
"""M1 Inkling parity gate driver (roadmap §10 "M1 parity gates" 2, 3, 4, 5).

Adapted from `inkling-2-mini-dynamo/.worktrees/v018_verify.py`. Offline/dev tool only.

Checks (select with flags, or `--all`):

  --golden-cmp   Gate 3a: `dynamo-bench --mode golden-dump` with the OLD (v0.18.0 @ 664c957) and NEW
                 binary on the SAME unmodified v1 bundles (turbo-v5, p12, exl3), N reps each (default 3),
                 then `cmp` every old/new/rep dump. Raw `cmp` is the gate; if the dumps differ only in the
                 wall-clock `eval_ms` field the check reports that explicitly and still FAILS under
                 `--strict-raw-cmp`, otherwise passes on the eval_ms-stripped canonical form.
  --kl21         Gate 3b: `tools.eval.verify_golden` on the new dump must reproduce the baselines exactly
                 (turbo-v5 0.008687 0/364, p12 0.006295 top1 97.68 pct 0/364, exl3 0.053865).
  --t0-parity    Gate 4: live strict T=0 `--spec off` == `--spec dflash` over 3 tiers x 3 prompts = 9/9.
  --test-1m      Gate 2: `test_model_forward --gpu <metallib> --test-1m` (BF16 cos 1.00000, WHT-Q4 cos >= 0.9985,
                 0 non-finite, R=1 == R=4 0-bit diff).
  --bundle-sha   Gate 5: sha256 of every bundle must equal the pre-run manifest (`--sha-record` writes it
                 first; the check runs again at the end so no gate may mutate a bundle).

Examples:
  scripts/verify_m1_parity.py --sha-record --old-bench /path/old/dynamo-bench   # snapshot bundle hashes
  scripts/verify_m1_parity.py --all --old-bench /path/old/dynamo-bench --old-metallib /path/old/dynamo.metallib
  scripts/verify_m1_parity.py --test-1m --dry-run
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DYNAMO_ROOT = Path(os.environ.get("DYNAMO_ROOT", "/opt/code/dynamo"))

BUNDLE_FILES = {
    "turbo-v5": "inkling2-turbo-v5.dynamo",
    "p12": "inkling2-p12.dynamo",
    "exl3": "inkling2-exl3-2.5bpw.dynamo",
}
# v0.18.0 baselines (roadmap §10 gate 3): KL21 6-dp, top1 where recorded, confident misses of 364.
KL21_BASELINES = {
    "turbo-v5": {"mean_kl21": 0.008687, "confident_misses": 0, "confident": 364},
    "p12": {"mean_kl21": 0.006295, "confident_misses": 0, "confident": 364, "top1_pct": 97.68},
    "exl3": {"mean_kl21": 0.053865},
}
PROMPTS = [
    "Explain why speculative decoding preserves the exact target distribution in three concise sentences.",
    "Solve step by step: A train leaves at 9:15 AM traveling 72 mph. Another leaves 45 minutes later at 96 mph on a parallel track. When do they meet?",
    "Write a short C++20 function that computes the greatest common divisor of a span of uint64_t values.",
]
WHT_COS_MIN = 0.9985

_dry = False


class GateFailure(RuntimeError):
    pass


def run(cmd, env=None, check=True, capture=False, cwd=None):
    cmd = [str(c) for c in cmd]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    if _dry:
        return 0, ""
    res = subprocess.run(cmd, cwd=cwd or REPO, env=env, text=True,
                         stdout=subprocess.PIPE if capture else None,
                         stderr=subprocess.STDOUT if capture else None)
    out = res.stdout or ""
    if capture:
        print(out, end="", flush=True)
    if check and res.returncode != 0:
        raise GateFailure(f"command failed with exit {res.returncode}: {' '.join(cmd)}")
    return res.returncode, out


def sha256_file(path, chunk=16 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blob := f.read(chunk):
            h.update(blob)
    return h.hexdigest()


def canonical_dump_hash(path):
    """sha256 of a golden-dump JSON with wall-clock fields stripped (`eval_ms`)."""
    d = json.loads(Path(path).read_text())
    for p in d.get("prompts", []):
        p.pop("eval_ms", None)
    blob = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def files_identical(a, b):
    """`cmp -s a b` semantics (byte-exact)."""
    if _dry:
        return True
    rc = subprocess.run(["cmp", "-s", str(a), str(b)]).returncode
    return rc == 0


# --------------------------------------------------------------------------- bundles / paths
def resolve_weights_dir(arg):
    if arg:
        return Path(arg)
    for cand in (os.environ.get("WEIGHTS_DIR"), REPO / "weights", DYNAMO_ROOT / "weights",
                 DYNAMO_ROOT / ".worktrees" / "weights", Path("/opt/code/inkling-2-mini-dynamo/.worktrees/weights")):
        if cand and Path(cand).is_dir():
            return Path(cand)
    return DYNAMO_ROOT / ".worktrees" / "weights"


def resolve_tokenizer(arg):
    if arg:
        return arg
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    for cand in sorted(glob.glob(os.path.join(hub, "models--thinkingmachines--Inkling-2-Mini", "snapshots", "*"))):
        if os.path.isfile(os.path.join(cand, "model-00001-of-00001.safetensors")):
            return cand
    return os.path.join(hub, "models--thinkingmachines--Inkling-2-Mini", "snapshots", "MISSING")


def bundle_paths(args):
    wd = resolve_weights_dir(args.weights_dir)
    out = {}
    for tier in args.tiers:
        if tier not in BUNDLE_FILES:
            raise SystemExit(f"unknown tier {tier!r}; choose from {sorted(BUNDLE_FILES)}")
        out[tier] = str(wd / BUNDLE_FILES[tier])
    return out


# --------------------------------------------------------------------------- gate 5: sha256
def sha_record(args, bundles):
    manifest = {t: {"path": p, "sha256": sha256_file(p)} for t, p in bundles.items()} if not _dry else {}
    print(f"[sha] recorded {len(manifest)} bundle hashes -> {args.sha_manifest}")
    if not _dry:
        Path(args.sha_manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.sha_manifest).write_text(json.dumps(manifest, indent=2, sort_keys=True))


def sha_verify(args, bundles):
    print("\n=== BUNDLE sha256 IMMUTABILITY (zero repack) ===", flush=True)
    if _dry:
        return
    mp = Path(args.sha_manifest)
    if not mp.is_file():
        raise GateFailure(f"no sha manifest at {mp}; run with --sha-record BEFORE the other gates")
    manifest = json.loads(mp.read_text())
    bad = []
    for tier, p in bundles.items():
        want = manifest.get(tier)
        if want is None:
            bad.append(f"{tier}: missing from manifest")
            continue
        got = sha256_file(p)
        ok = got == want["sha256"]
        print(f"  [{tier}] {got} {'==' if ok else '!='} {want['sha256']}", flush=True)
        if not ok:
            bad.append(f"{tier}: sha256 changed")
    if bad:
        raise GateFailure("bundle sha256 mismatch: " + "; ".join(bad))
    print("  sha256 UNCHANGED for all bundles", flush=True)


# --------------------------------------------------------------------------- gate 3: golden-dump
def golden_dump(bench, metallib, model, tok, golden, out):
    run([bench, "--mode", "golden-dump", "--model", model, "--tokenizer-dir", tok,
         "--metallib", metallib, "--golden", golden, "--json-out", out])


def check_golden_cmp(args, bundles, tok, logdir):
    if not args.old_bench:
        raise GateFailure("--golden-cmp needs --old-bench (v0.18.0 @ 664c957 dynamo-bench)")
    results = {}
    for tier, model in bundles.items():
        print(f"\n=== CROSS-BINARY golden-dump cmp: {tier} ({args.reps}x old vs new) ===", flush=True)
        olds, news = [], []
        for i in range(args.reps):
            o, n = f"{logdir}/golden_{tier}_old_r{i}.json", f"{logdir}/golden_{tier}_new_r{i}.json"
            golden_dump(args.old_bench, args.old_metallib, model, tok, args.golden, o)
            golden_dump(args.new_bench, args.new_metallib, model, tok, args.golden, n)
            olds.append(o)
            news.append(n)
        raw_ok = all(files_identical(olds[0], f) for f in olds[1:] + news)
        canon_ok = raw_ok
        if not raw_ok and not _dry:
            hs = {canonical_dump_hash(f) for f in olds + news}
            canon_ok = len(hs) == 1
            print(f"  [{tier}] raw cmp DIFFERS; eval_ms-stripped canonical identical: {canon_ok}", flush=True)
        ok = raw_ok or (canon_ok and not args.strict_raw_cmp)
        results[tier] = (ok, "0-bit raw cmp" if raw_ok else ("canonical only (eval_ms differs)" if ok else "DIFF"))
        print(f"  [{tier}] golden-dump old vs new: {results[tier][1]} -> {'PASS' if ok else 'FAIL'}", flush=True)
        args._dumps[tier] = news[0]
    bad = [t for t, (ok, _) in results.items() if not ok]
    if bad:
        raise GateFailure(f"golden-dump cmp FAILED for {bad}")


def check_kl21(args, bundles, tok, logdir):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    bad = []
    for tier, model in bundles.items():
        dump = args._dumps.get(tier)
        if dump is None:  # --kl21 without --golden-cmp: produce one with the new binary
            dump = f"{logdir}/golden_{tier}_new_kl.json"
            golden_dump(args.new_bench, args.new_metallib, model, tok, args.golden, dump)
        js = f"{logdir}/kl21_{tier}.json"
        print(f"\n=== KL21: {tier} ===", flush=True)
        run(args.verify_python.split() + ["-m", "tools.eval.verify_golden", "--golden", args.golden,
                                          "--dump", dump, "--gate", "none", "--json-out", js], env=env)
        if _dry:
            continue
        ov = json.loads(Path(js).read_text())["overall"]
        base = KL21_BASELINES.get(tier, {})
        for key, want in base.items():
            got = ov[key]
            ok = (round(got, 6) == want) if key == "mean_kl21" else (round(got, 2) == want if key == "top1_pct" else got == want)
            print(f"  [{tier}] {key}: got {got} baseline {want} -> {'OK' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                bad.append(f"{tier}.{key}")
        if ov.get("nonfinite", 0):
            bad.append(f"{tier}.nonfinite")
    if bad:
        raise GateFailure(f"KL21 baseline mismatch: {bad}")


# --------------------------------------------------------------------------- gate 4: live T=0 parity
def wait_health(port, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise GateFailure("dynamo-serve failed to become healthy")


def post_json(url, payload, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


class Server:
    def __init__(self, cmd, log):
        self.cmd, self.log, self.proc, self.f = cmd, log, None, None

    def __enter__(self):
        print(f"\n>>> {' '.join(map(str, self.cmd))}", flush=True)
        self.f = open(self.log, "w")
        self.proc = subprocess.Popen([str(c) for c in self.cmd], cwd=REPO, stdout=self.f, stderr=subprocess.STDOUT)
        try:
            wait_health(self.port)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    port = 0

    def __exit__(self, *_):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.f:
            self.f.close()


def check_t0_parity(args, bundles, tok, logdir):
    total = match = 0
    for tier, model in bundles.items():
        print(f"\n=== LIVE T=0 c=1 PARITY (off == dflash): {tier} ===", flush=True)
        outs = {}
        for mode in ("off", "dflash"):
            cmd = [args.new_serve, "--model", model, "--tokenizer-dir", tok, "--metallib", args.new_metallib,
                   "--host", "127.0.0.1", "--port", args.port, "--max-model-len", "32768", "--max-batch", "16",
                   "--spec", mode]
            if mode == "dflash":
                cmd += ["--dflash-model", args.dflash_model, "--dflash-prec", "nvfp4_g16"]
            if _dry:
                print(">>> " + " ".join(map(str, cmd)))
                continue
            srv = Server(cmd, f"{logdir}/serve_{tier}_{mode}.log")
            srv.port = args.port
            with srv:
                outs[mode] = [post_json(f"http://127.0.0.1:{args.port}/v1/completions",
                                        {"model": "inkling-2-mini", "prompt": p, "max_tokens": 64,
                                         "temperature": 0.0, "seed": 42})["choices"][0]["text"] for p in PROMPTS]
        if _dry:
            continue
        for i, (a, b) in enumerate(zip(outs["off"], outs["dflash"])):
            total += 1
            if a == b:
                match += 1
            else:
                print(f"  MISMATCH {tier} prompt {i}:\n    off   : {a!r}\n    dflash: {b!r}", flush=True)
    if _dry:
        return
    print(f"\nT=0 off == dflash: {match}/{total}", flush=True)
    if total != 9 or match != total:
        raise GateFailure(f"strict T=0 parity requires 9/9 (3 tiers x 3 prompts), got {match}/{total}")


# --------------------------------------------------------------------------- gate 2: --test-1m & --forward-gpu
def find_inkling_test_binary(args, name):
    b = Path(args.build_dir)
    for cand in (b / "tests" / "inkling2" / name, b / name):
        if cand.exists():
            return str(cand)
    return str(b / "tests" / "inkling2" / name)


def check_test_1m(args):
    print("\n=== TEST_KERNELS_ATTN --test-1m ===", flush=True)
    bin_path = args.test_kernels_attn or find_inkling_test_binary(args, "test_kernels_attn")
    rc, out = run([bin_path, args.new_metallib, "--test-1m"], check=True, capture=True)
    if _dry:
        return
    low = out.lower()
    problems = []
    bf16 = re.findall(r"bf16[^\n]*?cos(?:@[0-9a-z]+)?\s*[=:]\s*([0-9.]+)", low)
    wht = re.findall(r"wht[^\n]*?cos(?:@[0-9a-z]+)?\s*[=:]\s*([0-9.]+)", low)
    if not bf16:
        problems.append("missing BF16 1M cos in test_kernels_attn --test-1m output")
    elif min(float(x) for x in bf16) < 1.0 - 5e-6:
        problems.append(f"BF16 cos {bf16} != 1.00000")
    if not wht:
        problems.append("missing WHT-Q4 1M cos in test_kernels_attn --test-1m output")
    elif min(float(x) for x in wht) < WHT_COS_MIN:
        problems.append(f"WHT-Q4 cos {wht} < {WHT_COS_MIN}")
    for m in re.findall(r"non-?finite[^\n]*?[=:]\s*(\d+)", low):
        if int(m) != 0:
            problems.append(f"non-finite count {m}")
    if "fail" in low.replace("0 fail", ""):
        problems.append("output contains FAIL")
    if problems:
        raise GateFailure("--test-1m: " + "; ".join(problems))


def check_forward_gpu(args):
    print("\n=== TEST_MODEL_FORWARD --gpu ===", flush=True)
    bin_path = args.test_model_forward or find_inkling_test_binary(args, "test_model_forward")
    rc, out = run([bin_path, "--gpu", args.new_metallib], check=True, capture=True)
    if _dry:
        return
    if "fail" in out.lower().replace("0 fail", ""):
        raise GateFailure("--forward-gpu: output contains FAIL")


# --------------------------------------------------------------------------- main
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("checks")
    g.add_argument("--all", action="store_true", help="run every check below (sha record is separate)")
    g.add_argument("--golden-cmp", action="store_true", help="old vs new dynamo-bench golden-dump cmp (gate 3)")
    g.add_argument("--kl21", action="store_true", help="KL21 baselines via tools.eval.verify_golden (gate 3)")
    g.add_argument("--t0-parity", action="store_true", help="live T=0 off == dflash, 9/9 (gate 4)")
    g.add_argument("--test-1m", action="store_true", help="test_kernels_attn <metallib> --test-1m (gate 2)")
    g.add_argument("--forward-gpu", action="store_true", help="test_model_forward --gpu <metallib> (gate 2)")
    g.add_argument("--bundle-sha", action="store_true", help="bundle sha256 unchanged vs manifest (gate 5)")
    g.add_argument("--sha-record", action="store_true", help="write the bundle sha256 manifest and exit")
    p.add_argument("--tiers", nargs="+", default=list(BUNDLE_FILES), help="bundle tiers (default: turbo-v5 p12 exl3)")
    p.add_argument("--reps", type=int, default=3, help="golden-dump repetitions per binary per tier (default 3)")
    p.add_argument("--strict-raw-cmp", action="store_true", help="fail unless raw dumps are byte-identical (no eval_ms stripping)")
    p.add_argument("--dry-run", action="store_true", help="print commands without executing")
    pa = p.add_argument_group("paths")
    pa.add_argument("--build-dir", default=str(REPO / "build"))
    pa.add_argument("--new-bench", default=None, help="new dynamo-bench (default <build>/dynamo-bench)")
    pa.add_argument("--new-serve", default=None, help="new dynamo-serve (default <build>/dynamo-serve)")
    pa.add_argument("--new-metallib", default=None, help="default <build>/metallib/inkling2.metallib")
    pa.add_argument("--old-bench", default=os.environ.get("OLD_DYNAMO_BENCH"), help="v0.18.0 (664c957) dynamo-bench")
    pa.add_argument("--old-metallib", default=os.environ.get("OLD_DYNAMO_METALLIB"), help="v0.18.0 dynamo.metallib")
    pa.add_argument("--test-model-forward", default=None)
    pa.add_argument("--test-kernels-attn", default=None)
    pa.add_argument("--weights-dir", default=None)
    pa.add_argument("--tokenizer-dir", default=None)
    pa.add_argument("--golden", default=os.environ.get("DYNAMO_GOLDEN", "/opt/code/intarsiaml/golden/inkling2-mini-vllm-short-top20.safetensors"))
    pa.add_argument("--dflash-model", default=None, help="default <weights>/dflash2-nvfp4-qat")
    pa.add_argument("--log-dir", default=None, help="default <dynamo_root>/.worktrees/logs/m1_parity")
    pa.add_argument("--sha-manifest", default=None, help="default <log-dir>/bundle_sha256.json")
    pa.add_argument("--port", type=int, default=18095)
    pa.add_argument("--verify-python", default=sys.executable, help="python (with numpy+safetensors) for tools.eval.verify_golden")
    return p


def main(argv=None):
    global _dry
    args = build_parser().parse_args(argv)
    _dry = args.dry_run
    b = Path(args.build_dir)
    args.new_bench = args.new_bench or str(b / "dynamo-bench")
    args.new_serve = args.new_serve or str(b / "dynamo-serve")
    args.new_metallib = args.new_metallib or str(b / "metallib" / "inkling2.metallib")
    args.old_metallib = args.old_metallib or (str(Path(args.old_bench).parent / "dynamo.metallib") if args.old_bench else None)
    wd = resolve_weights_dir(args.weights_dir)
    args.dflash_model = args.dflash_model or str(wd / "dflash2-nvfp4-qat")
    logdir = args.log_dir or str(DYNAMO_ROOT / ".worktrees" / "logs" / "m1_parity")
    args.sha_manifest = args.sha_manifest or f"{logdir}/bundle_sha256.json"
    args._dumps = {}
    if args.all:
        args.golden_cmp = args.kl21 = args.t0_parity = args.test_1m = args.forward_gpu = args.bundle_sha = True
    if not (args.golden_cmp or args.kl21 or args.t0_parity or args.test_1m or args.forward_gpu or args.bundle_sha or args.sha_record):
        build_parser().error("select at least one check (or --all)")
    if not _dry:
        os.makedirs(logdir, exist_ok=True)
    bundles = bundle_paths(args)
    tok = resolve_tokenizer(args.tokenizer_dir)
    t0 = time.perf_counter()
    summary = []

    if args.sha_record:
        sha_record(args, bundles)
        if not (args.golden_cmp or args.kl21 or args.t0_parity or args.test_1m or args.bundle_sha):
            return 0

    steps = [
        ("forward-gpu", args.forward_gpu, lambda: check_forward_gpu(args)),
        ("test-1m", args.test_1m, lambda: check_test_1m(args)),
        ("golden-cmp", args.golden_cmp, lambda: check_golden_cmp(args, bundles, tok, logdir)),
        ("kl21", args.kl21, lambda: check_kl21(args, bundles, tok, logdir)),
        ("t0-parity", args.t0_parity, lambda: check_t0_parity(args, bundles, tok, logdir)),
        ("bundle-sha", args.bundle_sha, lambda: sha_verify(args, bundles)),
    ]
    failed = False
    for name, enabled, fn in steps:
        if not enabled:
            continue
        try:
            fn()
            summary.append((name, "PASS"))
        except GateFailure as e:
            print(f"\nFAIL [{name}]: {e}", flush=True)
            summary.append((name, "FAIL"))
            failed = True
    print("\n=== M1 PARITY SUMMARY ===")
    for name, st in summary:
        print(f"  {name:12s} {st}")
    print(f"elapsed {time.perf_counter() - t0:.1f}s{' (dry-run)' if _dry else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

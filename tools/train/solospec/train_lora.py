"""Shared-Expert-Only SoloSpec LoRA trainer (self-speculative drafting: `--spec solospec`).

The DRAFT pass is the target itself with (a) rank-r BF16 LoRAs on attention `q,k,v,o` and GDN `qkv,z,out` projections and
(b) every routed MoE expert skipped (only the shared expert runs, `moe_routing = "shared_only"`). The VERIFY pass is the
unmodified target (LoRA off, routed experts on). Training teacher-forces a recorded sequence: the frozen target gives the
sparse top-K distribution `p_t` at each position, the LoRA draft gives `q_t`, and per window of `--window` positions the
SoloSpec loss `2.7 * L_EL + 0.3 * L_CE` is applied with `a_t = sum_v min(q_t, p_t)` (full-vocab ids, no shortlist).

Needs `torch` + `transformers`; module names are configurable (`--attn-names`, `--gdn-names`, `--shared-attr`).
The output `solospec_lora_v1` checkpoint is packed by `pack_solospec.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.train.solospec import loss as sl  # noqa: E402
from tools.train.solospec.pack_solospec import lora_tensor_name  # noqa: E402

try:
    import torch as _torch
    from torch import nn as _nn
except Exception:  # noqa: BLE001
    _torch = None
    _nn = None

DEFAULT_ATTN = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj"}
DEFAULT_GDN = {"gdn_qkv": "linear_attn.in_proj_qkv", "gdn_z": "linear_attn.in_proj_z", "gdn_out": "linear_attn.out_proj"}
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def parse_skip_layers(spec: str | Sequence[int], num_layers: int) -> list[int]:
    """`"0,1,39"` / `"0-3,10"` / iterable -> sorted unique layer ids (validated)."""
    if isinstance(spec, str):
        out: set[int] = set()
        for part in filter(None, (p.strip() for p in spec.split(","))):
            if "-" in part:
                lo, hi = part.split("-", 1)
                out.update(range(int(lo), int(hi) + 1))
            else:
                out.add(int(part))
    else:
        out = {int(x) for x in spec}
    if any(not 0 <= x < num_layers for x in out):
        raise ValueError(f"skip_layers {sorted(out)} out of range for {num_layers} layers")
    return sorted(out)


if _nn is not None:

    class LoRALinear(_nn.Module):
        """`y = base(x) + enabled * (alpha / rank) * (x @ A^T) @ B^T`; `A [r, in]` (kaiming), `B [out, r]` (zero) -> identity at init."""

        enabled: bool = True

        def __init__(self, base: Any, rank: int, alpha: float) -> None:
            super().__init__()
            self.base, self.rank, self.alpha = base, int(rank), float(alpha)
            out_f, in_f = base.weight.shape
            dev = base.weight.device
            self.lora_A = _nn.Parameter(_torch.empty(rank, in_f, device=dev, dtype=_torch.float32))
            self.lora_B = _nn.Parameter(_torch.zeros(out_f, rank, device=dev, dtype=_torch.float32))
            _nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

        def forward(self, x: Any) -> Any:
            y = self.base(x)
            if not self.enabled:
                return y
            d = (x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
            return y + (self.alpha / self.rank) * d.to(y.dtype)

else:

    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("torch is required for LoRA training")


def attach_lora(
    model: Any, rank: int, alpha: float, skip_layers: Sequence[int], attn_names: dict[str, str], gdn_names: dict[str, str]
) -> dict[tuple[int, str], Any]:
    """Wrap the configured projections of every non-skipped layer; returns `{(layer, target): LoRALinear}`."""
    wrapped: dict[tuple[int, str], Any] = {}
    skip = set(skip_layers)
    by_name = dict(model.named_modules())
    for name in list(by_name):
        m = _LAYER_RE.search(name + ".")
        if not m:
            continue
        layer = int(m.group(1))
        if layer in skip:
            continue
        for target, suffix in {**attn_names, **gdn_names}.items():
            if name.endswith("." + suffix) and name.count("layers.") == 1:
                parent_name, _, child = name.rpartition(".")
                lin = LoRALinear(by_name[name], rank, alpha)
                setattr(by_name[parent_name], child, lin)
                wrapped[(layer, target)] = lin
    if not wrapped:
        raise ValueError("no projections matched: check --attn-names / --gdn-names against the model's module names")
    return wrapped


def set_lora_enabled(wrapped: dict[tuple[int, str], Any], on: bool) -> None:
    for m in wrapped.values():
        m.enabled = bool(on)


@contextlib.contextmanager
def shared_only_moe(model: Any, shared_attr: str = "shared_expert", gate_attr: str = "shared_expert_gate") -> Iterator[int]:
    """Patch every MoE block (a module owning `shared_attr`) to run ONLY the shared expert; restores on exit.
    Returns the number of patched blocks."""
    patched: list[tuple[Any, Any]] = []
    for mod in model.modules():
        if hasattr(mod, shared_attr) and hasattr(mod, "experts"):
            orig = mod.forward

            def fwd(x: Any, *a: Any, _m: Any = mod, **k: Any) -> Any:
                shape = x.shape
                flat = x.reshape(-1, shape[-1])
                out = getattr(_m, shared_attr)(flat)
                gate = getattr(_m, gate_attr, None)
                if gate is not None:
                    out = _torch.sigmoid(gate(flat)) * out
                return out.reshape(shape)

            mod.forward = fwd
            patched.append((mod, orig))
    try:
        yield len(patched)
    finally:
        for mod, orig in patched:
            mod.forward = orig


def lora_state(wrapped: dict[tuple[int, str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for (layer, target), m in sorted(wrapped.items()):
        out[lora_tensor_name(layer, target, "A")] = m.lora_A.detach().cpu().float()
        out[lora_tensor_name(layer, target, "B")] = m.lora_B.detach().cpu().float()
    return out


def train_lora(
    target_dir: str | Path,
    sequences_jsonl: str | Path,
    out_ckpt: str | Path,
    *,
    rank: int = 64,
    alpha: float = 128.0,
    skip_layers: str | Sequence[int] = "",
    steps: int = 500,
    seq_len: int = 256,
    window: int = 8,
    lr: float = 2.0e-4,
    topk: int = 16,
    el_weight: float = sl.DEFAULT_EL_WEIGHT,
    ce_weight: float = sl.DEFAULT_CE_WEIGHT,
    decay: float = sl.DEFAULT_DECAY,
    device: str = "auto",
    seed: int = 0,
    log_every: int = 10,
    attn_names: dict[str, str] | None = None,
    gdn_names: dict[str, str] | None = None,
    shared_attr: str = "shared_expert",
) -> dict[str, Any]:
    """`sequences_jsonl`: one `{"tokens": [ids]}` (or `{"input_ids"}`) per line -- recorded on-policy rollouts."""
    if _torch is None:
        raise RuntimeError("torch is required")
    if not 4 <= rank <= 128 or rank % 4:
        raise ValueError("rank must be in [4, 128] and a multiple of 4")
    from transformers import AutoModelForCausalLM

    torch = _torch
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    model = AutoModelForCausalLM.from_pretrained(str(target_dir), torch_dtype=torch.bfloat16).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = json.loads((Path(target_dir) / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg.get("num_hidden_layers", cfg.get("text_config", {}).get("num_hidden_layers", 40)))
    skip = parse_skip_layers(skip_layers, num_layers)
    wrapped = attach_lora(model, rank, alpha, skip, attn_names or DEFAULT_ATTN, gdn_names or DEFAULT_GDN)
    params = [p for m in wrapped.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    seqs = []
    for line in Path(sequences_jsonl).read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            t = o.get("tokens") or o.get("input_ids")
            if t and len(t) > window + 1:
                seqs.append(np.asarray(t, dtype=np.int64))
    if not seqs:
        raise ValueError("no usable sequences")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    last = float("nan")
    for step in range(steps):
        s = seqs[int(rng.integers(len(seqs)))]
        lo = int(rng.integers(0, max(len(s) - seq_len, 0) + 1))
        ids = torch.from_numpy(s[lo : lo + seq_len])[None].to(dev)
        with torch.no_grad():  # verify pass: LoRA off, routed experts on
            set_lora_enabled(wrapped, False)
            t_logits = model(input_ids=ids).logits[0].float()
            tv = t_logits.topk(topk, dim=-1)
        set_lora_enabled(wrapped, True)
        with shared_only_moe(model, shared_attr):  # draft pass
            q_logits = model(input_ids=ids).logits[0].float()
        n = (ids.shape[1] // window) * window
        T = n
        sid = tv.indices[:T].reshape(-1, window, topk)
        tlg = tv.values[:T].reshape(-1, window, topk)
        lg = q_logits[:T].reshape(-1, window, q_logits.shape[-1])
        loss = sl.solospec_loss_torch(lg, sid, tlg, el_weight=el_weight, ce_weight=ce_weight, decay=decay)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last = float(loss.item())
        if log_every and (step + 1) % log_every == 0:
            print(f"[lora] step={step + 1}/{steps} loss={last:.4f}", flush=True)
    Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format": "solospec_lora_v1", "lora": lora_state(wrapped), "rank": rank, "alpha": alpha, "skip_layers": skip,
         "num_layers": num_layers, "moe_routing": "shared_only"},
        out_ckpt,
    )
    return {"steps": steps, "loss": last, "wrapped": len(wrapped), "skip_layers": skip}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a Shared-Expert-Only SoloSpec LoRA (HF Qwen4 target)")
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--sequences", required=True, help="JSONL of {tokens:[ids]} on-policy sequences")
    ap.add_argument("--out", required=True, help="`solospec_lora_v1` .pt (pack with pack_solospec.py)")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--skip-layers", default="")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shared-attr", default="shared_expert")
    a = ap.parse_args(argv)
    m = train_lora(
        a.target_dir, a.sequences, a.out, rank=a.rank, alpha=a.alpha, skip_layers=a.skip_layers, steps=a.steps,
        seq_len=a.seq_len, window=a.window, lr=a.lr, device=a.device, seed=a.seed, shared_attr=a.shared_attr,
    )
    print(json.dumps(m, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

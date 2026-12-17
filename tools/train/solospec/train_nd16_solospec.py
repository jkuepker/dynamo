"""SoloSpec fine-tune of NAX-Draft-16 (`Qwen4-35B-A3B-Dflash2` init): `2.7 * L_EL + 0.3 * L_CE` + Prediction Carry + QAT.

* Init: a `nax_draft16_ckpt_v1` checkpoint (`--init-ckpt`, from `convert_dflash2.py --save-ckpt`: exact BF16 drafter weights and
  `shortlist_head.weight = target lm_head.weight[shortlist_lut]`) or, with `--drafter-dir/--target-dir`, converted on the fly.
  The exact target shortlist head stays FROZEN (`--train-head` unfreezes it).
* Data: `tap-dump` shards (`nax_draft16_taps_v1`) -- including dumps of on-policy rollout transcripts from
  `collect_rollouts.py`. Everything is a read-only memmap (`load_tap_dumps`); only sampled rows page in (host RAM << 12 GB).
  The loss uses the sparse verifier top-K over the FULL shortlist (65 536 rows, never densified for the target).
* Prediction Carry (`--carry-topk 8 --carry-beta b`): with probability `--carry-prob`, the mask inputs of block rows `1..B-1` are
  replaced by `(1-b) * mask_emb + b * sum_top8 softmax(top8 logits) * E[token]`, the soft embedding of a first (no-grad) pass's own
  predictions -- the training twin of `qw4_nd16_embed_carry`. `carry_topk/carry_beta` are written to `/drafter/` JSON on pack.
* QAT: the final `--qat-start-frac` (default 25 %) of the steps run with WHT-INT4 fake-quant (LSQ scales), as in `train.py`.
* Output: `ckpt_last.pt` / `ckpt_best.pt` (pack with `pack_nd16.py --ckpt`) and a packed `.dynamo` (+ optional `--litetree`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.train.nax_draft16.model import NaxDraft16Spec  # noqa: E402
from tools.train.nax_draft16.pack_nd16 import pack_nax_draft16_bundle  # noqa: E402
from tools.train.solospec import loss as sl  # noqa: E402


def carry_blend_np(mask_emb: np.ndarray, logits: np.ndarray, lut_emb: np.ndarray, topk: int, beta: float) -> np.ndarray:
    """Reference Prediction-Carry input: `(1-beta) * mask_emb + beta * sum_top softmax(top logits) * lut_emb[top ids]`.

    `logits [..., V_s]`, `lut_emb [V_s, H]`, `mask_emb [H]` -> `[..., H]`."""
    idx = np.argsort(-logits, axis=-1, kind="stable")[..., :topk]
    top = np.take_along_axis(logits, idx, axis=-1).astype(np.float64)
    p = np.exp(top - top.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    soft = np.einsum("...k,...kh->...h", p, lut_emb[idx].astype(np.float64))
    return ((1.0 - beta) * mask_emb + beta * soft).astype(np.float32)


def train_nd16_solospec(
    taps_dirs: Sequence[str | Path],
    target_bundle_path: str | Path | None,
    output_bundle_path: str | Path,
    *,
    init_ckpt: str | Path | None = None,
    drafter_dir: str | Path | None = None,
    target_dir: str | Path | None = None,
    embed_npz: str | Path | None = None,
    litetree_path: str | Path | None = None,
    block_size: int = 16,
    steps: int = 1000,
    batch_size: int = 4,
    max_ctx: int = 512,
    lr: float = 5.0e-5,
    el_weight: float = sl.DEFAULT_EL_WEIGHT,
    ce_weight: float = sl.DEFAULT_CE_WEIGHT,
    decay: float = sl.DEFAULT_DECAY,
    carry_topk: int = 8,
    carry_beta: float = 0.5,
    carry_prob: float = 0.5,
    qat_start_frac: float = 0.75,
    train_head: bool = False,
    device: str = "auto",
    seed: int = 42,
    val_frac: float = 0.05,
    val_max_anchors: int = 256,
    eval_every: int = 0,
    log_every: int = 10,
    ckpt_dir: str | Path | None = None,
    amp: bool = True,
    warmup_steps: int = 0,
) -> dict[str, Any]:
    import torch

    from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel
    from tools.train.nax_draft16.train import (
        _select_device,
        bf16_bits_to_f32_torch,
        load_dynamo_embed_tokens,
        load_embed_npz_rows,
        load_tap_dumps,
    )

    shards = load_tap_dumps(taps_dirs)
    m0 = shards[0].manifest
    vocab, target_hidden = int(m0["vocab"]), int(m0["hidden"])
    target_sha = str(m0["target_config_sha256"]).lower()

    if init_ckpt is None:
        if drafter_dir is None or target_dir is None:
            raise ValueError("pass --init-ckpt, or --drafter-dir + --target-dir (convert Qwen4-35B-A3B-Dflash2 on the fly)")
        from tools.train.nax_draft16.convert_dflash2 import convert

        init_ckpt = Path(output_bundle_path).with_suffix(".init.pt")
        convert(drafter_dir, target_dir, save_ckpt=init_ckpt, shortlist=65536, block_size=block_size)
    ck = torch.load(str(init_ckpt), map_location="cpu", weights_only=True)
    if ck.get("format") != "nax_draft16_ckpt_v1":
        raise ValueError(f"{init_ckpt}: not a nax_draft16 checkpoint")
    sd = dict(ck["spec"])
    sd["tap_layers"] = tuple(int(x) for x in sd["tap_layers"])
    sd["block_size"] = int(block_size)
    ck_sha = str(sd.get("target_config_sha256", "0" * 64)).lower()
    if ck_sha != target_sha:
        if set(ck_sha) <= {"0"}:
            sd["target_config_sha256"] = target_sha
        else:
            raise ValueError(f"{init_ckpt}: target sha {ck_sha} != tap dump {target_sha}")
    spec = NaxDraft16Spec(**sd)
    if tuple(spec.tap_layers) != tuple(int(x) for x in m0["tap_layers"]) or spec.target_hidden != target_hidden:
        raise ValueError(f"{init_ckpt}: taps / target hidden do not match the tap dump")
    lut = np.asarray(ck["shortlist_lut"].numpy(), dtype=np.int64)
    if lut.shape != (spec.shortlist_size,) or lut.min() < 0 or lut.max() >= vocab:
        raise ValueError(f"{init_ckpt}: invalid shortlist_lut")
    v2s = np.full(vocab, -1, dtype=np.int32)
    v2s[lut] = np.arange(len(lut), dtype=np.int32)
    n_pos, k_top, d_hidden = block_size - 1, int(shards[0].top_ids.shape[1]), spec.hidden
    out_off = int(spec.output_row_offset)

    # anchors (shard, position) as one int32 array
    parts = []
    for si, sh in enumerate(shards):
        hi = sh.num_tokens - (block_size - 1)
        if hi >= 1:
            pos = np.arange(1, hi + 1, dtype=np.int32)
            parts.append(np.stack((np.full(pos.shape, si, np.int32), pos), axis=1))
    if not parts:
        raise ValueError("tap-dump shards too short for the block size")
    anchors = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(anchors))
    n_val = min(val_max_anchors, int(round(len(anchors) * val_frac))) if val_frac > 0 else 0
    val_anchors = anchors[np.sort(order[:n_val])]
    train_anchors = anchors[order[n_val:]] if len(anchors) - n_val >= 1 else anchors

    # embedding rows: prompt ids + mask + the shortlist (carry needs E[lut]); one `[n, H]` fp32 table (<~ 2.2 GB)
    use_carry = carry_topk > 0 and carry_prob > 0.0
    need = [sh.prompt_ids for sh in shards] + [np.array([spec.mask_token_id], dtype=np.int32)]
    if use_carry:
        need.append(lut.astype(np.int32))
    needed_ids = np.unique(np.concatenate(need))
    if embed_npz is not None:
        emb_rows = load_embed_npz_rows(embed_npz, needed_ids)
    else:
        if target_bundle_path is None:
            raise ValueError("pass target_bundle_path or embed_npz")
        emb_rows = load_dynamo_embed_tokens(target_bundle_path, token_ids=needed_ids)
    if emb_rows.shape[1] != d_hidden:
        raise ValueError(f"embedding dim {emb_rows.shape[1]} != drafter hidden {d_hidden}")
    id_row = {int(t): i for i, t in enumerate(needed_ids.tolist())}
    mask_emb_np = emb_rows[id_row[int(spec.mask_token_id)]]

    torch.manual_seed(seed)
    dev = _select_device(device)
    use_amp = bool(amp) and dev.type == "cuda"
    autocast = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext
    model = NaxDraft16TorchModel(spec).to(dev)
    model.load_state_dict(ck["model"])
    qat_initialized = bool(ck.get("qat_initialized", False))
    if not train_head:
        for n, p in model.named_parameters():
            if n == "shortlist_head.weight":
                p.requires_grad_(False)  # exact target lm_head[lut]
    lut_emb = None
    if use_carry:
        lut_rows = np.stack([emb_rows[id_row[int(t)]] for t in lut.tolist()]).astype(np.float32)
        lut_emb = torch.from_numpy(lut_rows).to(dev)
    mask_emb = torch.from_numpy(np.ascontiguousarray(mask_emb_np)).to(dev)

    scale_p = [p for n, p in model.named_parameters() if n.endswith(".scale")]
    w_p = [p for n, p in model.named_parameters() if not n.endswith(".scale") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": w_p, "lr": lr, "weight_decay": 0.01}, {"params": scale_p, "lr": lr * 0.01, "weight_decay": 0.0}]
    )
    warm = max(int(warmup_steps), 0)

    def lr_lambda(s: int) -> float:
        if warm > 0 and s < warm:
            return (s + 1) / warm
        prog = min(max(s - warm, 0), max(steps - warm, 1)) / max(steps - warm, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    qat_step = int(math.floor(steps * qat_start_frac))

    def make_batch(picks: Sequence[tuple[int, int]]):
        B = len(picks)
        ctx_len = max(min(max_ctx, max(p[1] for p in picks)), 1)
        taps = np.zeros((B, ctx_len, spec.fusion_in), dtype=np.int16)
        x0 = np.zeros((B, block_size, d_hidden), dtype=np.float32)
        x0[:, 1:, :] = mask_emb_np[None, None, :]
        sid = np.full((B, n_pos, k_top), -1, dtype=np.int64)
        tlg = np.zeros((B, n_pos, k_top), dtype=np.float32)
        cv = np.zeros((B, ctx_len), dtype=bool)
        cp0 = np.zeros(B, dtype=np.int64)
        bp0 = np.zeros(B, dtype=np.int64)
        for bi, (si, sp) in enumerate(picks):
            sh = shards[si]
            lo = max(0, sp - ctx_len)
            pad = ctx_len - (sp - lo)
            taps[bi, pad:] = np.asarray(sh.f_t_u16[lo:sp, : spec.fusion_in]).view(np.int16)
            cv[bi, pad:] = True
            cp0[bi], bp0[bi] = lo - pad, sp
            x0[bi, 0] = emb_rows[id_row[int(sh.prompt_ids[sp])]]
            sid[bi] = v2s[np.asarray(sh.top_ids[sp : sp + n_pos])]
            tlg[bi] = np.asarray(sh.top_logits[sp : sp + n_pos])
        t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
        kw = {"ctx_valid": t(cv), "ctx_pos0": t(cp0), "block_pos0": t(bp0)}
        return bf16_bits_to_f32_torch(t(taps)), t(x0), t(sid), t(tlg), kw

    def fwd(taps, x0, kw, qat):
        with autocast():
            return model(taps, x0, qat_enabled=qat, **kw).float()

    def apply_carry(taps, x0, kw, qat):
        with torch.no_grad():
            lg = fwd(taps, x0, kw, qat)
            rows = torch.arange(1, block_size, device=dev) - 1 + out_off
            lg_rows = lg[:, rows.clamp(max=block_size - 1), :]            # logits row feeding input row r
            top = lg_rows.topk(carry_topk, dim=-1)
            pr = torch.softmax(top.values, dim=-1)
            soft = (pr[..., None] * lut_emb[top.indices]).sum(dim=-2)     # [B, B-1, H]
            blend = (1.0 - carry_beta) * mask_emb + carry_beta * soft
        x = x0.clone()
        x[:, 1:, :] = blend
        return x

    def evaluate(qat: bool) -> dict[str, float]:
        model.eval()
        el = ce = 0.0
        n = 0
        with torch.no_grad():
            for i in range(0, len(val_anchors), max(batch_size, 1)):
                picks = [(int(a), int(b)) for a, b in val_anchors[i : i + batch_size]]
                taps, x0, sid, tlg, kw = make_batch(picks)
                lg = fwd(taps, x0, kw, qat)[:, out_off : out_off + n_pos]
                el += float(sl.el_loss_torch(lg, sid, tlg)) * len(picks)
                ce += float(sl.ce_loss_torch(lg, sid, decay)) * len(picks)
                n += len(picks)
        model.train()
        return {"val_expected_length": -el / max(n, 1), "val_ce": ce / max(n, 1), "val_anchors": float(n)}

    ckdir = Path(ckpt_dir) if ckpt_dir is not None else None

    def save(name: str, step_done: int, metrics: dict[str, Any]) -> None:
        if ckdir is None:
            return
        ckdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "nax_draft16_ckpt_v1",
            "spec": asdict(spec),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "shortlist_lut": torch.from_numpy(lut),
            "qat_initialized": bool(qat_initialized),
            "step": int(step_done),
            "best_score": 0.0,
            "metrics": {k: float(v) for k, v in metrics.items()},
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "solospec": {"carry_topk": carry_topk, "carry_beta": carry_beta, "el_weight": el_weight, "ce_weight": ce_weight},
        }
        tmp = ckdir / (name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(ckdir / name)

    model.train()
    best, last_eval, qat_steps = -math.inf, {}, 0
    loss_v = float("nan")
    for step in range(steps):
        qat = step >= qat_step
        if qat and not qat_initialized:
            model.init_qat_scales()
            qat_initialized = True
        qat_steps += int(qat)
        sel = train_anchors[rng.integers(0, len(train_anchors), size=batch_size)]
        taps, x0, sid, tlg, kw = make_batch([(int(a), int(b)) for a, b in sel])
        if use_carry and rng.random() < carry_prob:
            x0 = apply_carry(taps, x0, kw, qat)
        lg = fwd(taps, x0, kw, qat)[:, out_off : out_off + n_pos]
        loss = sl.solospec_loss_torch(lg, sid, tlg, el_weight=el_weight, ce_weight=ce_weight, decay=decay)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        loss_v = float(loss.item())
        done = step + 1
        if log_every and done % log_every == 0:
            print(f"[solospec] step={done}/{steps} loss={loss_v:.4f} qat={int(qat)}", flush=True)
        if val_anchors.shape[0] and ((eval_every and done % eval_every == 0) or done == steps):
            last_eval = evaluate(qat)
            print(f"[solospec] val {last_eval}", flush=True)
            score = last_eval["val_expected_length"]
            if (qat or qat_step >= steps) and score > best:  # only QAT-trained weights pack faithfully
                best = score
                save("ckpt_best.pt", done, {"train_loss": loss_v, **last_eval})
        if done == steps:
            save("ckpt_last.pt", done, {"train_loss": loss_v, **last_eval})

    raw, scales = model.export_for_pack()
    lt_w = lt_meta = None
    if litetree_path is not None:
        from tools.train.solospec import litetree as lt

        lt_raw, lt_cfg, lt_pol = lt.import_litetree_full(litetree_path)
        lt_w, lt_meta = lt.litetree_bundle_tensors(lt_raw, lt_cfg), lt.litetree_json(lt_cfg, lt_pol)
    Path(output_bundle_path).parent.mkdir(parents=True, exist_ok=True)
    hdr, _ = pack_nax_draft16_bundle(
        output_bundle_path, spec, raw, lut.astype(np.uint32), scales_override=scales if qat_initialized else None,
        litetree_weights=lt_w, litetree_meta=lt_meta,
        carry_topk=carry_topk if use_carry else None, carry_beta=carry_beta if use_carry else None,
    )
    return {"steps": steps, "qat_steps": qat_steps, "train_loss": loss_v, "bundle_bytes": int(hdr.total_file_bytes), **last_eval}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SoloSpec L_EL + L_CE fine-tune of NAX-Draft-16 (+ Prediction Carry, QAT, pack)")
    ap.add_argument("--taps-dir", nargs="+", required=True, help="tap-dump dirs (incl. dumps of on-policy rollout transcripts)")
    ap.add_argument("--target-bundle", default="")
    ap.add_argument("--embed-npz", default="")
    ap.add_argument("--out", required=True, help="output packed `.dynamo`")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--drafter-dir", default="", help="HF Qwen4-35B-A3B-Dflash2 dir (with --target-dir; converted on the fly)")
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--litetree", default="", help="trained LiteTree .safetensors to embed in the bundle")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--el-weight", type=float, default=sl.DEFAULT_EL_WEIGHT)
    ap.add_argument("--ce-weight", type=float, default=sl.DEFAULT_CE_WEIGHT)
    ap.add_argument("--decay", type=float, default=sl.DEFAULT_DECAY)
    ap.add_argument("--carry-topk", type=int, default=8)
    ap.add_argument("--carry-beta", type=float, default=0.5)
    ap.add_argument("--carry-prob", type=float, default=0.5)
    ap.add_argument("--qat-start-frac", type=float, default=0.75)
    ap.add_argument("--train-head", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    a = ap.parse_args(argv)
    m = train_nd16_solospec(
        a.taps_dir, a.target_bundle or None, a.out, init_ckpt=a.init_ckpt or None, drafter_dir=a.drafter_dir or None,
        target_dir=a.target_dir or None, embed_npz=a.embed_npz or None, litetree_path=a.litetree or None,
        block_size=a.block_size, steps=a.steps, batch_size=a.batch_size, max_ctx=a.max_ctx, lr=a.lr,
        el_weight=a.el_weight, ce_weight=a.ce_weight, decay=a.decay, carry_topk=a.carry_topk, carry_beta=a.carry_beta,
        carry_prob=a.carry_prob, qat_start_frac=a.qat_start_frac, train_head=a.train_head, device=a.device, seed=a.seed,
        val_frac=a.val_frac, eval_every=a.eval_every, log_every=a.log_every, ckpt_dir=a.ckpt_dir or None, amp=a.amp,
        warmup_steps=a.warmup_steps,
    )
    print(json.dumps(m, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

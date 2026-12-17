"""Train the 21-tensor LiteTree scorer with MLX on Apple Silicon GPU (`endor` M5 Max).

Exact differentiable mirror of `tools/train/solospec/litetree.py::LiteTreeHead` and `qwen4_litetree.{hpp,cpp}`,
reusing rollout shard loading, embedding extraction, `prefix_rows` / `build_rows`, `evaluate_expected_accepted`, and
`export_litetree` from `train_litetree.py` and `litetree.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mlx.core as mx  # noqa: E402
import mlx.optimizers as optim  # noqa: E402

from tools.train.solospec import litetree as lt  # noqa: E402
from tools.train.solospec.train_litetree import (  # noqa: E402
    build_embed_table,
    build_rows,
    evaluate_expected_accepted,
    load_rollout_shards,
    sample_arrays,
)

_MASK_LOGIT = -1e9


def _rms_bf16_mlx(x: mx.array, eps: float) -> mx.array:
    """`rA(x / sqrt(mean(x^2) + eps))` rounded to BF16 and cast back to F32."""
    ss = mx.mean(x * x, axis=-1, keepdims=True)
    y = x * mx.rsqrt(ss + eps)
    return y.astype(mx.bfloat16).astype(mx.float32)


def _layernorm_mlx(y: mx.array, w: mx.array, b: mx.array, eps: float) -> mx.array:
    mu = mx.mean(y, axis=-1, keepdims=True)
    var = mx.mean((y - mu) ** 2, axis=-1, keepdims=True)
    return (y - mu) * mx.rsqrt(var + eps) * w + b


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def params_from_numpy(w: Mapping[str, np.ndarray], cfg: lt.LiteTreeConfig) -> dict[str, mx.array]:
    stripped = lt.strip_prefix(w)
    lt.validate_weights(stripped, cfg)
    return {name: mx.array(np.ascontiguousarray(stripped[name], dtype=np.float32)) for name, _ in lt.litetree_tensor_table(cfg)}


def params_to_numpy(params: Mapping[str, mx.array], cfg: lt.LiteTreeConfig) -> dict[str, np.ndarray]:
    mx.eval(list(params.values()))
    return {name: np.array(params[name], dtype=np.float32, copy=True) for name, _ in lt.litetree_tensor_table(cfg)}


def prepare_mlx(
    params: Mapping[str, mx.array], cfg: lt.LiteTreeConfig, root_emb: mx.array, cand_emb: mx.array, hidden: mx.array
) -> dict[str, mx.array]:
    """Token / depth projections for a batch: `root_emb [B,d]`, `cand_emb [B,D,K,d]`, `hidden [B,D,d]`."""
    er = _rms_bf16_mlx(root_emb, cfg.rms_eps)
    ec = _rms_bf16_mlx(cand_emb, cfg.rms_eps)
    x = _rms_bf16_mlx(hidden, cfg.rms_eps)
    uu = _layernorm_mlx(ec @ params["Wu.weight"].T, params["ln_u.weight"], params["ln_u.bias"], cfg.ln_eps)
    return {
        "hh": _layernorm_mlx(x @ params["Wh.weight"].T, params["ln_h.weight"], params["ln_h.bias"], cfg.ln_eps),
        "mm": x @ params["Wm.weight"].T,
        "uu": uu,
        "vv": ec @ params["Wv.weight"].T,
        "sig": (ec @ params["w_tok.weight"].T)[..., 0],
        "mu": uu @ params["M"].T,
        "vv_root": er @ params["Wv.weight"].T,
    }


def rows_log_probs_mlx(
    params: Mapping[str, mx.array],
    cfg: lt.LiteTreeConfig,
    proj: Mapping[str, mx.array],
    root_tok: mx.array,
    cand_ids: mx.array,
    cand_lp: mx.array,
    none_lp: mx.array,
    b: mx.array,
    d: mx.array,
    s: mx.array,
    *,
    mask_inf: bool = False,
) -> mx.array:
    """Log-probs `[N, K+1]` (children then none) for rows `(b[i], d[i], s[i])`."""
    K, S = cfg.K, cfg.slots
    N = int(b.shape[0])
    floor = lambda x: mx.where(x >= lt.LP_FLOOR, x, lt.LP_FLOOR)  # noqa: E731

    ids = cand_ids[b, d]  # [N, K]
    lp_raw = cand_lp[b, d]  # [N, K]
    valid = (ids >= 0) & mx.isfinite(lp_raw)
    has_prev = d > 0
    dm1 = mx.maximum(d - 1, 0)
    lp_prev = mx.where(has_prev[:, None], floor(cand_lp[b, dm1]), mx.zeros((N, K), dtype=mx.float32))
    none_prev = mx.where(has_prev, floor(none_lp[b, dm1]), mx.zeros((N,), dtype=mx.float32))
    lp_d = floor(lp_raw)
    none_d = floor(none_lp[b, d])

    from_cand = has_prev & (s < K)
    sc = mx.minimum(s, K - 1)
    pid = mx.where(from_cand, cand_ids[b, dm1, sc], root_tok[b])
    vv_p = mx.where(from_cand[:, None], proj["vv"][b, dm1, sc], proj["vv_root"][b])
    plp = mx.where(from_cand, mx.take_along_axis(lp_prev, sc[:, None], axis=1)[:, 0], mx.zeros((N,), dtype=mx.float32))

    eqc = ((ids == pid[:, None]) & (ids >= 0)).astype(mx.float32)
    eqv = mx.concatenate([eqc, (s == K).astype(mx.float32)[:, None]], axis=1)
    onehot_d = (mx.arange(cfg.max_depth, dtype=mx.int32)[None, :] == d[:, None]).astype(mx.float32)
    onehot_s = (mx.arange(S, dtype=mx.int32)[None, :] == s[:, None]).astype(mx.float32)

    f = mx.concatenate(
        [lp_d, lp_prev, none_d[:, None], onehot_d, onehot_s, plp[:, None], eqv, proj["mm"][b, d]],
        axis=-1,
    )
    o = _silu(f @ params["mlp1.weight"].T + params["mlp1.bias"]) @ params["mlp2.weight"].T + params["mlp2.bias"]
    cr = (mx.concatenate([lp_d, none_d[:, None], lp_prev, none_prev[:, None]], axis=-1) @ params["cross.weight"].T)[:, 0]

    hh = proj["hh"][b, d]
    isr = 1.0 / math.sqrt(cfg.r)
    a = mx.exp(params["log_a"][d])
    uu_c = proj["uu"][b, d]
    mu_c = proj["mu"][b, d]
    sig_c = proj["sig"][b, d]

    z = a[:, None] * mx.where(valid, lp_raw, 0.0) + params["T"][d, s] + sig_c
    z = z + isr * mx.sum((params["g"] * hh)[:, None, :] * uu_c, axis=-1)
    z = z + isr * mx.sum(vv_p[:, None, :] * mu_c, axis=-1)
    z = z + params["eq"][d][:, None] * (ids == pid[:, None]).astype(mx.float32) + o[:, :K]
    z = z + isr * mx.sum(params["gh"] * hh * vv_p, axis=-1)[:, None] + o[:, K + 1 : K + 2] * cr[:, None]

    # Use finite -1e9 inside logsumexp so backward autograd has zero inf/NaN terms.
    z_safe = mx.where(valid, z, _MASK_LOGIT)
    z_none = params["bn"][d] + a * none_d + o[:, K]
    z_all = mx.concatenate([z_safe, z_none[:, None]], axis=-1)
    lse = mx.logsumexp(z_all, axis=-1, keepdims=True)
    logp = z_all - lse
    if mask_inf:
        valid_all = mx.concatenate([valid, mx.ones((N, 1), dtype=mx.bool_)], axis=-1)
        logp = mx.where(valid_all, logp, -float("inf"))
    return logp


def train_litetree_mlx(
    rollout_dirs: Sequence[str | Path],
    out_path: str | Path,
    *,
    target_bundle: str | Path | None = None,
    embed_npz: str | Path | None = None,
    r: int = 128,
    m_h: int = 32,
    mlp_hid: int = 256,
    max_depth: int | None = None,
    steps: int = 2000,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    neg_weight: float = 0.0,
    neg_per_sample: int = 2,
    val_frac: float = 0.05,
    val_max: int = 256,
    seed: int = 0,
    log_every: int = 50,
    policy: lt.PlanPolicy | None = None,
) -> dict[str, Any]:
    shards = load_rollout_shards(rollout_dirs)
    D, K, H = shards[0].depth, shards[0].k, shards[0].d_embed
    cfg_depth = D if max_depth is None else int(max_depth)
    cfg = lt.LiteTreeConfig(d_embed=H, max_depth=cfg_depth, K=K, r=r, m_h=m_h, mlp_hid=mlp_hid)
    cfg.validate()
    emb = build_embed_table(shards, target_bundle, embed_npz)

    allp = np.concatenate([np.stack([np.full(s.n, i), np.arange(s.n)], axis=1) for i, s in enumerate(shards)]).astype(np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(allp))
    n_val = min(val_max, int(round(len(allp) * val_frac))) if len(allp) > 1 else 0
    val = [(int(a), int(b)) for a, b in allp[perm[:n_val]]]
    tr = allp[perm[n_val:]] if len(allp) - n_val > 0 else allp

    mx.random.seed(seed)
    params = params_from_numpy(lt.init_litetree_weights_np(rng, cfg, identity=True), cfg)
    sched = optim.cosine_decay(lr, max(steps, 1), lr * 0.1)
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)

    def _loss(
        p: dict[str, mx.array],
        root_emb: mx.array,
        cand_emb: mx.array,
        hid: mx.array,
        root_tok: mx.array,
        cand_ids: mx.array,
        cand_lp: mx.array,
        none_lp: mx.array,
        b: mx.array,
        d: mx.array,
        s: mx.array,
        lab: mx.array,
        neg: mx.array,
    ) -> mx.array:
        proj = prepare_mlx(p, cfg, root_emb, cand_emb, hid)
        logp = rows_log_probs_mlx(p, cfg, proj, root_tok, cand_ids, cand_lp, none_lp, b, d, s, mask_inf=False)
        pos_mask = (neg == 0).astype(mx.float32)
        lab_safe = mx.maximum(lab, 0)
        nll = -mx.take_along_axis(logp, lab_safe[:, None], axis=1)[:, 0]
        pos_count = mx.maximum(mx.sum(pos_mask), 1.0)
        loss = mx.sum(nll * pos_mask) / pos_count
        if neg_weight > 0.0:
            neg_mask = (neg != 0).astype(mx.float32)
            neg_count = mx.maximum(mx.sum(neg_mask), 1.0)
            valid = (cand_ids[b, d] >= 0) & mx.isfinite(cand_lp[b, d])
            lp_d = mx.where(cand_lp[b, d] >= lt.LP_FLOOR, cand_lp[b, d], lt.LP_FLOOR)
            none_d = mx.where(none_lp[b, d] >= lt.LP_FLOOR, none_lp[b, d], lt.LP_FLOOR)
            z_q = mx.concatenate([mx.where(valid, lp_d, _MASK_LOGIT), none_d[:, None]], axis=-1)
            q = mx.softmax(z_q, axis=-1)
            ce = -mx.sum(q * logp, axis=-1)
            loss = loss + neg_weight * (mx.sum(ce * neg_mask) / neg_count)
        return loss

    loss_and_grad = mx.value_and_grad(_loss)

    metrics: dict[str, Any] = {
        "steps": steps,
        "train_samples": int(len(tr)),
        "val_samples": len(val),
        "shard_depth": D,
        "cfg_max_depth": cfg_depth,
        "neg_weight": float(neg_weight),
    }
    if val:
        metrics["baseline"] = evaluate_expected_accepted(shards, val, emb, cfg, None)
        print(f"[litetree-mlx] val baseline={metrics['baseline']}", flush=True)

    for step in range(steps):
        sel = tr[rng.integers(0, len(tr), size=batch_size)]
        arrs = [sample_arrays(shards[int(si)], int(ii)) for si, ii in sel]
        ids_np = np.stack([a["ids"] for a in arrs]).astype(np.int32)
        root_np = np.array([a["root"] for a in arrs], dtype=np.int32)
        b_np, d_np, s_np, lab_np, neg_np = build_rows(arrs, K, rng, neg_per_sample if neg_weight > 0.0 else 0)
        if b_np.size == 0:
            continue

        root_emb_mx = mx.array(np.ascontiguousarray(emb.gather(root_np), dtype=np.float32))
        cand_ids_safe = np.where(ids_np >= 0, ids_np, root_np[:, None, None])
        cand_emb_mx = mx.array(np.ascontiguousarray(emb.gather(cand_ids_safe), dtype=np.float32))
        hid_mx = mx.array(np.ascontiguousarray(np.stack([a["hid"] for a in arrs]), dtype=np.float32))
        root_mx = mx.array(root_np)
        ids_mx = mx.array(ids_np)
        lp_mx = mx.array(np.ascontiguousarray(np.stack([a["lp"] for a in arrs]), dtype=np.float32))
        none_mx = mx.array(np.ascontiguousarray(np.stack([a["none"] for a in arrs]), dtype=np.float32))
        b_mx = mx.array(b_np.astype(np.int32))
        d_mx = mx.array(d_np.astype(np.int32))
        s_mx = mx.array(s_np.astype(np.int32))
        lab_mx = mx.array(lab_np.astype(np.int32))
        neg_mx = mx.array(neg_np.astype(np.int32))

        loss, grads = loss_and_grad(
            params, root_emb_mx, cand_emb_mx, hid_mx, root_mx, ids_mx, lp_mx, none_mx, b_mx, d_mx, s_mx, lab_mx, neg_mx
        )
        sq = sum(mx.sum(g * g) for g in grads.values())
        norm = mx.sqrt(sq)
        scale = mx.minimum(1.0, 1.0 / (norm + 1e-6))
        grads = {k: g * scale for k, g in grads.items()}
        opt.update(params, grads)
        mx.eval(params, opt.state, loss)

        loss_val = float(loss.item())
        metrics["train_loss"] = loss_val
        if log_every and (step + 1) % log_every == 0:
            print(f"[litetree-mlx] step={step + 1}/{steps} loss={loss_val:.4f}", flush=True)

    weights = params_to_numpy(params, cfg)
    if val:
        metrics["trained"] = evaluate_expected_accepted(shards, val, emb, cfg, weights)
        print(f"[litetree-mlx] val trained={metrics['trained']}", flush=True)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    lt.export_litetree(out_path, weights, cfg, policy)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the 21-tensor LiteTree scorer with MLX on Apple Silicon")
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output .safetensors (litetree.* F32 + /litetree/ JSON metadata)")
    ap.add_argument("--target-bundle", default="")
    ap.add_argument("--embed-npz", default="")
    ap.add_argument("--r", type=int, default=128)
    ap.add_argument("--m-h", type=int, default=32)
    ap.add_argument("--mlp-hid", type=int, default=256)
    ap.add_argument("--max-depth", type=int, default=0, help="0 = infer from rollout shard depth")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-weight", type=float, default=0.1, help="negative-parent regularization weight (0 = off)")
    ap.add_argument("--neg-per-sample", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--val-max", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args(argv)
    m = train_litetree_mlx(
        a.rollouts,
        a.out,
        target_bundle=a.target_bundle or None,
        embed_npz=a.embed_npz or None,
        r=a.r,
        m_h=a.m_h,
        mlp_hid=a.mlp_hid,
        max_depth=a.max_depth or None,
        steps=a.steps,
        batch_size=a.batch_size,
        lr=a.lr,
        neg_weight=a.neg_weight,
        neg_per_sample=a.neg_per_sample,
        val_frac=a.val_frac,
        val_max=a.val_max,
        seed=a.seed,
        log_every=a.log_every,
    )
    print(json.dumps(m, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

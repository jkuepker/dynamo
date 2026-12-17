"""Train the 21-tensor LiteTree scorer (`litetree.LiteTreeHead`) on `nd16-rollout-dump` shards.

Shard directory (`manifest.json`, format `nd16_rollout_v1`), N samples (= verify steps), depth D <= 15, K = 16; memmapped:
    root_tok [N] i32          cand_ids [N,D,K] i32       cand_lp [N,D,K] f32     none_lp [N,D] f32
    hfinal_bf16 [N,D,H] u16 (BF16 bits of the drafter hidden row feeding depth d)   target_tokens [N,D] i32 (-1 = unavailable)
Loss (parent-conditioned CE along the TRUE target prefix): depth 0 is scored from the root slot `K`; at depth `d` from slot =
the matched candidate rank at `d-1`; the label is the matched rank at `d` or `K` (none); the walk stops after the first
miss/none. Optional negative-parent regularization (`--neg-weight`): rows under WRONG parent slots are pulled toward the draft
distribution `softmax([lpf(cand_lp), lpf(none_lp)])` (they have no observed label). Validation: exact `best_first`
`E[accepted]` at R = 8, 12, 16 (+ the draft-only baseline), computed with the NumPy reference scorer.

Host RAM: shards are memmapped; candidate embeddings are gathered from one `[n_unique_ids, d_embed]` table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.train.solospec import litetree as lt  # noqa: E402

ROLLOUT_FORMAT = "nd16_rollout_v1"
EVAL_RS = (8, 12, 16)
_FILES = ("root_tok", "cand_ids", "cand_lp", "none_lp", "hfinal_bf16", "target_tokens")


class RolloutShard:
    def __init__(self, d: Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m.get("format") != ROLLOUT_FORMAT:
            raise ValueError(f"{d}: unsupported rollout format {m.get('format')!r}")
        n, D, K, H = int(m["num_samples"]), int(m["depth"]), int(m["k"]), int(m["d_embed"])
        f = m["files"]
        self.manifest, self.n, self.depth, self.k, self.d_embed = m, n, D, K, H
        self.root_tok = np.memmap(d / f["root_tok"], dtype=np.int32, mode="r", shape=(n,))
        self.cand_ids = np.memmap(d / f["cand_ids"], dtype=np.int32, mode="r", shape=(n, D, K))
        self.cand_lp = np.memmap(d / f["cand_lp"], dtype=np.float32, mode="r", shape=(n, D, K))
        self.none_lp = np.memmap(d / f["none_lp"], dtype=np.float32, mode="r", shape=(n, D))
        self.h_u16 = np.memmap(d / f["hfinal_bf16"], dtype=np.uint16, mode="r", shape=(n, D, H))
        self.target = np.memmap(d / f["target_tokens"], dtype=np.int32, mode="r", shape=(n, D))


def load_rollout_shards(dirs: Sequence[str | Path]) -> list[RolloutShard]:
    out: list[RolloutShard] = []
    for d_in in dirs:
        d = Path(d_in)
        cands = [d] if (d / "manifest.json").exists() else sorted(p for p in d.glob("shard_*") if (p / "manifest.json").exists())
        out.extend(RolloutShard(p) for p in cands)
    if not out:
        raise ValueError("no rollout shards found")
    g = {(s.depth, s.k, s.d_embed) for s in out}
    if len(g) != 1:
        raise ValueError(f"inconsistent rollout geometry across shards: {g}")
    return out


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


class EmbedTable:
    """Embedding lookup over a set of token ids (`id -> row`); raw BF16-valued rows (RMS/rounding happens in the scorer)."""

    def __init__(self, ids: np.ndarray, rows: np.ndarray) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.rows = np.asarray(rows, dtype=np.float32)
        self._order = np.argsort(self.ids)

    def gather(self, token_ids: np.ndarray) -> np.ndarray:
        t = np.asarray(token_ids, dtype=np.int64)
        pos = np.clip(np.searchsorted(self.ids[self._order], t.reshape(-1)), 0, len(self.ids) - 1)
        idx = self._order[pos]
        if not np.array_equal(self.ids[idx], t.reshape(-1)):
            raise KeyError("token id missing from the embedding table")
        return self.rows[idx].reshape(t.shape + (self.rows.shape[-1],))


def build_embed_table(
    shards: Sequence[RolloutShard], target_bundle: str | Path | None, embed_npz: str | Path | None, chunk: int = 1 << 14
) -> EmbedTable:
    from tools.train.nax_draft16.train import load_dynamo_embed_tokens, load_embed_npz_rows

    ids: set[int] = set()
    for sh in shards:
        ids.update(np.unique(np.asarray(sh.root_tok)).tolist())
        for lo in range(0, sh.n, chunk):
            ids.update(np.unique(np.asarray(sh.cand_ids[lo : lo + chunk])).tolist())
    uniq = np.asarray(sorted(i for i in ids if i >= 0), dtype=np.int64)
    if embed_npz is not None:
        rows = load_embed_npz_rows(embed_npz, uniq)
    elif target_bundle is not None:
        rows = load_dynamo_embed_tokens(target_bundle, token_ids=uniq)
    else:
        raise ValueError("pass --target-bundle or --embed-npz")
    return EmbedTable(uniq, rows)


def sample_arrays(sh: RolloutShard, i: int) -> dict[str, np.ndarray]:
    return {
        "root": np.int64(sh.root_tok[i]), "ids": np.asarray(sh.cand_ids[i]).astype(np.int64), "lp": np.asarray(sh.cand_lp[i]),
        "none": np.asarray(sh.none_lp[i]), "hid": bf16_bits_to_f32(sh.h_u16[i]), "target": np.asarray(sh.target[i]).astype(np.int64),
    }


def draft_scores(cand_lp: np.ndarray, none_lp: np.ndarray, cand_ids: np.ndarray) -> np.ndarray:
    """Draft-only baseline `[D, K+1, K]`: `log_softmax([lp, lpf(none)])` children, independent of the parent slot."""
    D, K = cand_ids.shape
    valid = (cand_ids >= 0) & np.isfinite(cand_lp)
    z = np.concatenate([np.where(valid, cand_lp, -np.inf), lt.lpf(none_lp)[:, None]], axis=1)
    m = z.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(z - m).sum(axis=1))
    sc = (z[:, :K] - lse[:, None]).astype(np.float32)
    return np.broadcast_to(sc[:, None, :], (D, K + 1, K)).copy()


def evaluate_expected_accepted(
    shards: Sequence[RolloutShard],
    picks: Sequence[tuple[int, int]],
    emb: EmbedTable,
    cfg: lt.LiteTreeConfig,
    weights: Mapping[str, np.ndarray] | None,
    rs: Sequence[int] = EVAL_RS,
) -> dict[str, float]:
    """Mean accepted draft tokens of the exact best-first tree at fixed `R` (`weights=None`: the draft-only baseline)."""
    tot = {r: 0.0 for r in rs}
    n = 0
    for si, i in picks:
        a = sample_arrays(shards[si], i)
        if weights is None:
            sc = draft_scores(a["lp"], a["none"], a["ids"])
        else:
            sc, _ = lt.litetree_score_all_np(weights, cfg, int(a["root"]), a["ids"], a["lp"], a["none"], a["hid"], emb.gather)
        for r in rs:
            res = lt.best_first(int(a["root"]), a["ids"], sc, lt.PlanPolicy(fixed_R=r))
            tot[r] += lt.tree_accepted_length(res, a["target"])
        n += 1
    return {f"val_accepted_R{r}": tot[r] / max(n, 1) for r in rs}


def build_rows(
    arrs: Sequence[Mapping[str, np.ndarray]], K: int, rng: np.random.Generator, neg_per_sample: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(b, d, s, label, is_neg)` row-index arrays: positives along the true prefix (`lt.prefix_rows`), plus up to
    `neg_per_sample` rows under wrong-but-valid parent slots (label = -1)."""
    B_, D_, S_, L_, N_ = [], [], [], [], []
    for bi, a in enumerate(arrs):
        rows = lt.prefix_rows(a["ids"], a["target"])
        for d, s, lab in rows:
            B_.append(bi), D_.append(d), S_.append(s), L_.append(lab), N_.append(0)
        for _ in range(neg_per_sample if len(rows) > 1 else 0):
            d, s_true, _lab = rows[int(rng.integers(1, len(rows)))]
            wrong = [k for k in range(K) if k != s_true and a["ids"][d - 1, k] >= 0]
            if wrong:
                B_.append(bi), D_.append(d), S_.append(int(rng.choice(wrong))), L_.append(-1), N_.append(1)
    return tuple(np.asarray(x, dtype=np.int64) for x in (B_, D_, S_, L_, N_))  # type: ignore[return-value]


def train_litetree(
    rollout_dirs: Sequence[str | Path],
    out_path: str | Path,
    *,
    target_bundle: str | Path | None = None,
    embed_npz: str | Path | None = None,
    r: int = 128,
    m_h: int = 32,
    mlp_hid: int = 256,
    steps: int = 2000,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    neg_weight: float = 0.0,
    neg_per_sample: int = 2,
    val_frac: float = 0.05,
    val_max: int = 256,
    seed: int = 0,
    device: str = "auto",
    log_every: int = 50,
    policy: lt.PlanPolicy | None = None,
) -> dict[str, Any]:
    import torch

    shards = load_rollout_shards(rollout_dirs)
    D, K, H = shards[0].depth, shards[0].k, shards[0].d_embed
    cfg = lt.LiteTreeConfig(d_embed=H, max_depth=D, K=K, r=r, m_h=m_h, mlp_hid=mlp_hid)
    cfg.validate()
    emb = build_embed_table(shards, target_bundle, embed_npz)
    allp = np.concatenate([np.stack([np.full(s.n, i), np.arange(s.n)], axis=1) for i, s in enumerate(shards)]).astype(np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(allp))
    n_val = min(val_max, int(round(len(allp) * val_frac))) if len(allp) > 1 else 0
    val = [(int(a), int(b)) for a, b in allp[perm[:n_val]]]
    tr = allp[perm[n_val:]] if len(allp) - n_val > 0 else allp
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    torch.manual_seed(seed)
    head = lt.LiteTreeHead(cfg).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    T_ = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(dev)  # noqa: E731

    def batch_loss(picks: Sequence[tuple[int, int]]) -> Any:
        arrs = [sample_arrays(shards[s], i) for s, i in picks]
        ids = np.stack([a["ids"] for a in arrs])
        P = head.prepare(
            T_(emb.gather(np.array([a["root"] for a in arrs])), torch.float32),
            T_(emb.gather(np.where(ids >= 0, ids, np.array([a["root"] for a in arrs])[:, None, None])), torch.float32),
            T_(np.stack([a["hid"] for a in arrs]), torch.float32),
        )
        root, ids_t = T_(np.array([a["root"] for a in arrs]), torch.long), T_(ids, torch.long)
        lp_t, none_t = T_(np.stack([a["lp"] for a in arrs]), torch.float32), T_(np.stack([a["none"] for a in arrs]), torch.float32)
        b, d, s, lab, neg = (T_(x, torch.long) for x in build_rows(arrs, K, rng, neg_per_sample if neg_weight > 0 else 0))
        if b.numel() == 0:
            return None
        logp = head.rows(P, root, ids_t, lp_t, none_t, b, d, s)               # [N, K+1]
        pos = neg == 0
        loss = -(logp[pos].gather(1, lab[pos][:, None])[:, 0]).mean() if pos.any() else logp.sum() * 0.0
        if neg_weight > 0 and (~pos).any():
            valid = (ids_t[b[~pos], d[~pos]] >= 0) & torch.isfinite(lp_t[b[~pos], d[~pos]])
            fl = lambda x: torch.where(x >= lt.LP_FLOOR, x, torch.full_like(x, lt.LP_FLOOR))  # noqa: E731
            z = torch.cat([torch.where(valid, lp_t[b[~pos], d[~pos]], torch.full_like(lp_t[b[~pos], d[~pos]], float("-inf"))),
                           fl(none_t[b[~pos], d[~pos]])[:, None]], dim=-1)
            q = torch.softmax(z, dim=-1)
            lq = torch.log_softmax(logp[~pos], dim=-1)
            loss = loss + neg_weight * (-(q * torch.where(q > 0, lq, torch.zeros_like(lq))).sum(-1)).mean()
        return loss

    metrics: dict[str, Any] = {"steps": steps, "train_samples": int(len(tr)), "val_samples": len(val)}
    for step in range(steps):
        sel = tr[rng.integers(0, len(tr), size=batch_size)]
        loss = batch_loss([(int(a), int(c)) for a, c in sel])
        if loss is None:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        metrics["train_loss"] = float(loss)
        if log_every and (step + 1) % log_every == 0:
            print(f"[litetree] step={step + 1}/{steps} loss={float(loss):.4f}", flush=True)
    weights = head.to_numpy()
    if val:
        metrics["baseline"] = evaluate_expected_accepted(shards, val, emb, cfg, None)
        metrics["trained"] = evaluate_expected_accepted(shards, val, emb, cfg, weights)
        print(f"[litetree] val E[accepted] baseline={metrics['baseline']} trained={metrics['trained']}", flush=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    lt.export_litetree(out_path, weights, cfg, policy)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the 21-tensor LiteTree scorer on nd16-rollout-dump shards")
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output .safetensors (litetree.* F32 + /litetree/ JSON metadata)")
    ap.add_argument("--target-bundle", default="")
    ap.add_argument("--embed-npz", default="")
    ap.add_argument("--r", type=int, default=128)
    ap.add_argument("--m-h", type=int, default=32)
    ap.add_argument("--mlp-hid", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-weight", type=float, default=0.0, help="negative-parent regularization weight (0 = off)")
    ap.add_argument("--neg-per-sample", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args(argv)
    m = train_litetree(
        a.rollouts, a.out, target_bundle=a.target_bundle or None, embed_npz=a.embed_npz or None, r=a.r, m_h=a.m_h,
        mlp_hid=a.mlp_hid, steps=a.steps, batch_size=a.batch_size, lr=a.lr, neg_weight=a.neg_weight,
        neg_per_sample=a.neg_per_sample, val_frac=a.val_frac, seed=a.seed, device=a.device, log_every=a.log_every,
    )
    print(json.dumps(m, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

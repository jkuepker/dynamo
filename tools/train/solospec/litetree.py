"""LiteTree scorer: Python mirror of the authoritative C++ `Qwen4LiteTreeScorer` (`src/models/qwen4/qwen4_litetree.{hpp,cpp}`).

21 tensors (bundle names `litetree.<name>`, row-major `[out, in]`, **F32** in the bundle; the loader also accepts BF16):

    Wh.weight [r,d]  ln_h.weight [r]  ln_h.bias [r]  Wm.weight [m_h,d]  mlp1.weight [mlp_hid,in_feat]  mlp1.bias [mlp_hid]
    mlp2.weight [K+2,mlp_hid]  mlp2.bias [K+2]  Wu.weight [r,d]  ln_u.weight [r]  ln_u.bias [r]  Wv.weight [r,d]  M [r,r]
    g [r]  gh [r]  w_tok.weight [1,d]  cross.weight [1,2*slots]  log_a [max_depth]  T [max_depth,slots,K]  eq [max_depth]
    bn [max_depth]                                  (slots = K+1, in_feat = 2K + 1 + max_depth + slots + 1 + slots + m_h)

Forward pass: see the MATH CONTRACT in `qwen4_litetree.hpp` (reproduced in `litetree_rows_np`). The header itself says the
contract is a reconstruction of SoloSpec's `OnePassScorer`, not a verified port; this file follows the C++ bit-for-intent.
`/litetree/` JSON keys: `d_embed, max_depth, K, r, m_h, mlp_hid, rms_eps, ln_eps, min_R, max_R, fixed_R, max_branch_points,
fixed_ms, ver_ms` (`ver_ms` = 17 floats indexed by R, `ver_ms[0]` unused).

`torch` is optional: the NumPy reference, `best_first`, safetensors I/O and bundle helpers all work without it.
"""

from __future__ import annotations

import heapq
import json
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.train.nax_draft16.qat import pack_bf16_np, rne_bf16_np  # noqa: E402

try:  # guarded: NumPy reference + packing must work in a venv without torch
    import torch as _torch
    from torch import nn as _nn
    from torch.nn import functional as _F
except Exception:  # noqa: BLE001
    _torch = None
    _nn = None
    _F = None

LITETREE_PREFIX = "litetree."
LP_FLOOR = -30.0
MAX_TREE_ROWS = 16           # kMaxTreeRows
MAX_BRANCH_POINTS = 7        # kMaxTreeBranchPoints (raised 3 -> 7 in Phase T)
NUM_TENSORS = 21

# Post-fix M5 Max silicon verify-frame totals (ms, fleetq #19556 / kNd16VerMs in qwen4_graph.cpp).
VER_MS_ANCHORS = {
    2: 12.4, 3: 13.8, 4: 15.2, 5: 17.0, 6: 19.1, 7: 20.8, 8: 22.2, 9: 25.7,
    10: 27.1, 11: 28.2, 12: 29.2, 13: 30.8, 14: 32.3, 15: 33.8, 16: 35.3,
}
DEFAULT_FIXED_MS = 2.0   # kLiteTreeFixedMs


def default_ver_ms(r_max: int = MAX_TREE_ROWS) -> np.ndarray:
    """`ver_ms[R]`, `R in 0..r_max` (index 0 unused = 0); piecewise-interpolated from `VER_MS_ANCHORS`."""
    rs = sorted(VER_MS_ANCHORS.keys())
    vs = [VER_MS_ANCHORS[r] for r in rs]
    out = np.zeros(r_max + 1, dtype=np.float64)
    for r in range(1, r_max + 1):
        if r <= rs[-1]:
            out[r] = float(np.interp(r, rs, vs))
        else:
            slope = (vs[-1] - vs[-2]) / (rs[-1] - rs[-2])
            out[r] = vs[-1] + slope * (r - rs[-1])
    return out


# --------------------------------------------------------------------------------------------------------------------
# Config / tensor table
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LiteTreeConfig:
    d_embed: int = 2048
    max_depth: int = 15
    K: int = 16
    r: int = 128
    m_h: int = 32
    mlp_hid: int = 256
    rms_eps: float = 1e-6
    ln_eps: float = 1e-5

    @property
    def slots(self) -> int:
        return self.K + 1

    @property
    def in_feat(self) -> int:
        return 2 * self.K + 1 + self.max_depth + self.slots + 1 + self.slots + self.m_h

    @property
    def out_dim(self) -> int:
        return self.K + 2

    def validate(self) -> None:
        """Mirror of `validate_litetree_config`."""
        if not 1 <= self.K <= 16:
            raise ValueError("K must be in 1..16")
        if not 1 <= self.max_depth <= 15:
            raise ValueError("max_depth must be in 1..15")
        for n in ("d_embed", "r", "m_h", "mlp_hid"):
            v = getattr(self, n)
            if v <= 0 or v % 4:
                raise ValueError(f"{n}={v} must be a positive multiple of 4")
        if not (self.rms_eps > 0 and self.ln_eps > 0 and math.isfinite(self.rms_eps) and math.isfinite(self.ln_eps)):
            raise ValueError("eps must be finite and > 0")


def litetree_tensor_table(c: LiteTreeConfig) -> list[tuple[str, tuple[int, ...]]]:
    """The 21 `(name, shape)` entries in C++ index order (`litetree_tensor_info`)."""
    d, r, S, K, Dm = c.d_embed, c.r, c.slots, c.K, c.max_depth
    return [
        ("Wh.weight", (r, d)), ("ln_h.weight", (r,)), ("ln_h.bias", (r,)), ("Wm.weight", (c.m_h, d)),
        ("mlp1.weight", (c.mlp_hid, c.in_feat)), ("mlp1.bias", (c.mlp_hid,)), ("mlp2.weight", (K + 2, c.mlp_hid)),
        ("mlp2.bias", (K + 2,)), ("Wu.weight", (r, d)), ("ln_u.weight", (r,)), ("ln_u.bias", (r,)), ("Wv.weight", (r, d)),
        ("M", (r, r)), ("g", (r,)), ("gh", (r,)), ("w_tok.weight", (1, d)), ("cross.weight", (1, 2 * S)),
        ("log_a", (Dm,)), ("T", (Dm, S, K)), ("eq", (Dm,)), ("bn", (Dm,)),
    ]


@dataclass
class PlanPolicy:
    """`LiteTreePlanPolicy`."""

    min_R: int = 1
    max_R: int = MAX_TREE_ROWS
    fixed_R: int = 0
    max_branch_points: int = MAX_BRANCH_POINTS
    fixed_ms: float = DEFAULT_FIXED_MS
    ver_ms: Sequence[float] = field(default_factory=lambda: default_ver_ms().tolist())

    def validate(self) -> None:
        """Mirror of the tightened `parse_nd16_json` policy checks."""
        if not 1 <= self.min_R <= self.max_R <= MAX_TREE_ROWS:
            raise ValueError(f"need 1 <= min_R ({self.min_R}) <= max_R ({self.max_R}) <= {MAX_TREE_ROWS}")
        if not 0 <= self.fixed_R <= MAX_TREE_ROWS:
            raise ValueError(f"fixed_R={self.fixed_R} must be in 0..{MAX_TREE_ROWS}")
        if self.max_branch_points < 0:
            raise ValueError("max_branch_points must be >= 0")
        if not (math.isfinite(self.fixed_ms) and self.fixed_ms > 0.0):
            raise ValueError(f"fixed_ms={self.fixed_ms} must be finite and > 0")
        v = [float(x) for x in self.ver_ms]
        if len(v) != MAX_TREE_ROWS + 1 or not all(math.isfinite(x) and x >= 0.0 for x in v):
            raise ValueError(f"ver_ms must have {MAX_TREE_ROWS + 1} finite entries >= 0 (got {len(v)})")


def litetree_json(cfg: LiteTreeConfig, policy: PlanPolicy | None = None) -> dict[str, Any]:
    """The `/litetree/` JSON object (key order fixed => deterministic bundles)."""
    p = policy or PlanPolicy()
    p.validate()
    cfg.validate()
    ver = [float(x) for x in p.ver_ms]
    return {
        "d_embed": cfg.d_embed, "max_depth": cfg.max_depth, "K": cfg.K, "r": cfg.r, "m_h": cfg.m_h, "mlp_hid": cfg.mlp_hid,
        "rms_eps": cfg.rms_eps, "ln_eps": cfg.ln_eps, "min_R": int(p.min_R), "max_R": int(p.max_R), "fixed_R": int(p.fixed_R),
        "max_branch_points": int(p.max_branch_points), "fixed_ms": float(p.fixed_ms), "ver_ms": ver,
    }


def config_from_json(j: Mapping[str, Any]) -> tuple[LiteTreeConfig, PlanPolicy]:
    cfg = LiteTreeConfig(
        d_embed=int(j["d_embed"]), max_depth=int(j["max_depth"]), K=int(j["K"]), r=int(j["r"]), m_h=int(j["m_h"]),
        mlp_hid=int(j["mlp_hid"]), rms_eps=float(j.get("rms_eps", 1e-6)), ln_eps=float(j.get("ln_eps", 1e-5)),
    )
    d = PlanPolicy()
    pol = PlanPolicy(
        min_R=int(j.get("min_R", d.min_R)), max_R=int(j.get("max_R", d.max_R)), fixed_R=int(j.get("fixed_R", d.fixed_R)),
        max_branch_points=int(j.get("max_branch_points", d.max_branch_points)), fixed_ms=float(j.get("fixed_ms", d.fixed_ms)),
        ver_ms=[float(x) for x in j["ver_ms"]] if "ver_ms" in j else d.ver_ms,
    )
    return cfg, pol


def strip_prefix(weights: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k.removeprefix(LITETREE_PREFIX): np.asarray(v, dtype=np.float32) for k, v in weights.items()}


def infer_config(weights: Mapping[str, np.ndarray], *, rms_eps: float = 1e-6, ln_eps: float = 1e-5) -> LiteTreeConfig:
    w = strip_prefix(weights)
    missing = [n for n, _ in litetree_tensor_table(LiteTreeConfig()) if n not in w]
    if missing:
        raise ValueError(f"litetree tensors missing: {missing}")
    cfg = LiteTreeConfig(
        d_embed=int(w["Wh.weight"].shape[1]), max_depth=int(w["log_a"].shape[0]), K=int(w["mlp2.weight"].shape[0]) - 2,
        r=int(w["Wh.weight"].shape[0]), m_h=int(w["Wm.weight"].shape[0]), mlp_hid=int(w["mlp1.weight"].shape[0]),
        rms_eps=rms_eps, ln_eps=ln_eps,
    )
    cfg.validate()
    return cfg


def validate_weights(weights: Mapping[str, np.ndarray], cfg: LiteTreeConfig | None = None) -> LiteTreeConfig:
    """Check all 21 tensors (names + exact shapes); returns the (inferred) config."""
    cfg = cfg or infer_config(weights)
    w = strip_prefix(weights)
    for name, shp in litetree_tensor_table(cfg):
        if name not in w:
            raise ValueError(f"litetree tensor missing: {name}")
        if tuple(w[name].shape) != shp:
            raise ValueError(f"litetree tensor {name}: expected {shp}, got {tuple(w[name].shape)}")
    extra = set(w) - {n for n, _ in litetree_tensor_table(cfg)}
    if extra:
        raise ValueError(f"unexpected litetree tensors: {sorted(extra)}")
    return cfg


def init_litetree_weights_np(rng: np.random.Generator, cfg: LiteTreeConfig, *, identity: bool = True) -> dict[str, np.ndarray]:
    """Random init. `identity=True`: every term except `a_d * lp` is exactly zero, so the scorer starts as the draft
    distribution (`log_softmax([lp, lpf(none)])`) while still having non-zero gradients; `False`: all tensors ~N(0, 0.1)."""
    w: dict[str, np.ndarray] = {}
    for name, shp in litetree_tensor_table(cfg):
        if name.startswith("ln_") and name.endswith(".weight"):
            w[name] = np.ones(shp, np.float32)
        elif name.startswith("ln_") and name.endswith(".bias"):
            w[name] = np.zeros(shp, np.float32)
        elif identity and name in ("g", "gh", "M", "w_tok.weight", "cross.weight", "log_a", "T", "eq", "bn", "mlp2.weight", "mlp2.bias"):
            w[name] = np.zeros(shp, np.float32)
        elif name in ("mlp1.bias",):
            w[name] = np.zeros(shp, np.float32)
        elif name == "log_a" and not identity:
            w[name] = np.zeros(shp, np.float32)
        elif len(shp) == 2 and name.endswith(".weight") and name != "cross.weight":
            w[name] = (rng.standard_normal(shp) / math.sqrt(shp[1])).astype(np.float32)
        else:
            w[name] = (rng.standard_normal(shp) * 0.1).astype(np.float32)
    return w


# --------------------------------------------------------------------------------------------------------------------
# NumPy reference scorer (FP64 internally, mirrors the C++ G0 oracle)
# --------------------------------------------------------------------------------------------------------------------
def lpf(x: np.ndarray) -> np.ndarray:
    """`(x >= -30) ? x : -30` (NaN / -inf -> -30)."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= LP_FLOOR, x, LP_FLOOR)


def rms_bf16_np(x: np.ndarray, eps: float) -> np.ndarray:
    """`rA(x / sqrt(mean(x^2) + eps))` over the last axis (BF16 round-to-nearest-even, no weight); float64 out."""
    x = np.asarray(x, dtype=np.float32)
    ss = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(ss + eps)).astype(np.float32)
    return rne_bf16_np((x * inv).astype(np.float32)).astype(np.float64)


def _layernorm_np(y: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mu = y.mean(axis=-1, keepdims=True)
    var = ((y - mu) ** 2).mean(axis=-1, keepdims=True)
    return (y - mu) / np.sqrt(var + eps) * w + b


def _logsumexp(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return m[..., 0] + np.log(np.sum(np.exp(z - m), axis=-1))


def litetree_score_all_np(
    weights: Mapping[str, np.ndarray],
    cfg: LiteTreeConfig,
    root_tok: int,
    cand_ids: np.ndarray,
    cand_lp: np.ndarray,
    none_lp: np.ndarray,
    hidden: np.ndarray,
    embed_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Dense scores `[D, K+1, K]` (children log-probs) and `none_scores [D, K+1]` for one verify step.

    `cand_ids/cand_lp [D,K]` (id < 0 = invalid), `none_lp [D]`, `hidden [D, d_embed]` (BF16-valued drafter rows),
    `embed_fn(ids) -> [n, d_embed]` BF16-valued target embedding rows. Implements the `qwen4_litetree.hpp` MATH CONTRACT:

      x_d = rms(hid_d); hh_d = LN_h(Wh x_d); mm_d = Wm x_d; a_d = exp(log_a[d]);   e_t = rms(embed[t])
      uu_t = LN_u(Wu e_t); vv_t = Wv e_t; sig_t = w_tok . e_t; Mu_t = M uu_t
      parent slot s: p = cand[d-1, s] if (d > 0 and s < K) else root; plp = lp[d-1, s] (0 otherwise)
      f = [lp_d | lp_{d-1} | none_d | onehot(d) | onehot(s) | plp | eqv | mm_d]; o = mlp2(silu(mlp1 f)) ; cr = cross . [...]
      z_k = a lp_k + T[d,s,k] + sig_c + isr (<g hh, uu_c> + <vv_p, Mu_c>) + eq[d][c==p] + o_k + isr <gh hh, vv_p> + o_{K+1} cr
      z_none = bn[d] + a lpf(none_d) + o_K ;  scores = z - logsumexp(z_0..z_{K-1}, z_none)
    """
    w = {k: np.asarray(v, dtype=np.float64) for k, v in strip_prefix(weights).items()}
    cfg.validate()
    K, S, r = cfg.K, cfg.slots, cfg.r
    cand_ids = np.asarray(cand_ids, dtype=np.int64)
    cand_lp = np.asarray(cand_lp, dtype=np.float64)
    none_lp = np.asarray(none_lp, dtype=np.float64)
    D = cand_ids.shape[0]
    if D > cfg.max_depth or cand_ids.shape[1] < K:
        raise ValueError(f"input (D={D}, K={cand_ids.shape[1]}) does not fit cfg (max_depth={cfg.max_depth}, K={K})")
    cand_ids, cand_lp = cand_ids[:, :K], cand_lp[:, :K]
    isr = 1.0 / math.sqrt(r)

    uniq = sorted({int(root_tok)} | {int(t) for t in cand_ids.reshape(-1) if t >= 0})
    emb = np.asarray(embed_fn(np.asarray(uniq, dtype=np.int64)), dtype=np.float32)
    e = rms_bf16_np(emb, cfg.rms_eps)
    uu_all = _layernorm_np(e @ w["Wu.weight"].T, w["ln_u.weight"], w["ln_u.bias"], cfg.ln_eps)
    vv_all = e @ w["Wv.weight"].T
    sig_all = (e @ w["w_tok.weight"].T)[:, 0]
    mu_all = uu_all @ w["M"].T
    row_of = {t: i for i, t in enumerate(uniq)}

    x = rms_bf16_np(np.asarray(hidden, dtype=np.float32)[:D], cfg.rms_eps)
    hh = _layernorm_np(x @ w["Wh.weight"].T, w["ln_h.weight"], w["ln_h.bias"], cfg.ln_eps)
    mm = x @ w["Wm.weight"].T
    a = np.exp(w["log_a"])

    scores = np.full((D, S, K), -np.inf)
    none_scores = np.zeros((D, S))
    zero_row = np.zeros(K)
    for d in range(D):
        valid_c = (cand_ids[d] >= 0) & ~np.isnan(cand_lp[d]) & (cand_lp[d] != -np.inf)
        uu_c = np.stack([uu_all[row_of[int(t)]] if t >= 0 else np.zeros(r) for t in cand_ids[d]])
        mu_c = np.stack([mu_all[row_of[int(t)]] if t >= 0 else np.zeros(r) for t in cand_ids[d]])
        sig_c = np.array([sig_all[row_of[int(t)]] if t >= 0 else 0.0 for t in cand_ids[d]])
        lp_d = lpf(cand_lp[d])
        lp_prev = lpf(cand_lp[d - 1]) if d > 0 else zero_row
        none_d = float(lpf(none_lp[d]))
        none_prev = float(lpf(none_lp[d - 1])) if d > 0 else 0.0
        cr = float(w["cross.weight"][0] @ np.concatenate([lp_d, [none_d], lp_prev, [none_prev]]))
        for s in range(S):
            if d > 0 and s < K:
                pid = int(cand_ids[d - 1, s])
                if pid < 0:  # invalid parent: {-inf x K, 0}
                    continue
                plp = lp_prev[s]
            else:
                pid, plp = int(root_tok), 0.0
            vv_p = vv_all[row_of[pid]]
            eqv = np.zeros(S)
            eqv[:K] = (cand_ids[d] == pid) & (cand_ids[d] >= 0)
            eqv[K] = 1.0 if s == K else 0.0
            onehot_d = np.zeros(cfg.max_depth)
            onehot_d[d] = 1.0
            onehot_s = np.zeros(S)
            onehot_s[s] = 1.0
            f = np.concatenate([lp_d, lp_prev, [none_d], onehot_d, onehot_s, [plp], eqv, mm[d]])
            h1 = w["mlp1.weight"] @ f + w["mlp1.bias"]
            o = w["mlp2.weight"] @ (h1 / (1.0 + np.exp(-h1))) + w["mlp2.bias"]
            z = np.where(valid_c, cand_lp[d], 0.0) * a[d] + w["T"][d, s] + sig_c
            z = z + isr * ((w["g"] * hh[d]) @ uu_c.T + vv_p @ mu_c.T)
            z = z + w["eq"][d] * (cand_ids[d] == pid) + o[:K] + isr * float((w["gh"] * hh[d]) @ vv_p) + o[K + 1] * cr
            z = np.where(valid_c, z, -np.inf)
            z_none = w["bn"][d] + a[d] * none_d + o[K]
            lse = _logsumexp(np.concatenate([z, [z_none]]))
            scores[d, s] = z - lse
            none_scores[d, s] = z_none - lse
    return scores.astype(np.float32), none_scores.astype(np.float32)


# --------------------------------------------------------------------------------------------------------------------
# best_first + throughput-optimal R*  (exact mirror of `qwen4_litetree_build_plan`)
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class LiteTreeResult:
    """Pop-order (level / topological) arrays, `popped` entries, index 0 = root; the plan is the first `R` nodes."""

    tokens: np.ndarray    # int32 [popped]
    parents: np.ndarray   # int32 [popped] (-1 root)
    depth: np.ndarray     # int32 [popped] tree depth (root 0)
    slot: np.ndarray      # int32 [popped] parent slot this node occupies for ITS children (rank; root = K)
    rank: np.ndarray      # int32 [popped] candidate rank within its row (-1 root); == slot for non-root
    cum_lp: np.ndarray    # float64 [popped]
    cond_lp: np.ndarray   # float32 [popped]
    popped: int
    R: int
    expected_len: float
    objective: float

    @property
    def path_prob(self) -> np.ndarray:
        return np.exp(self.cum_lp[: self.R])

    @property
    def branch_points(self) -> int:
        if self.R <= 1:
            return 0
        return int((np.bincount(self.parents[1 : self.R], minlength=self.R) >= 2).sum())


def best_first(
    root_tok: int,
    cand_ids: np.ndarray,
    scores: np.ndarray | Callable[[int, int], np.ndarray],
    policy: PlanPolicy | None = None,
    *,
    depth: int | None = None,
) -> LiteTreeResult:
    """Exact SoloSpec `best_first` over `scores [D, K+1, K]` (or a lazy `row_fn(d, s) -> [K]`).

    Pops by key `(-(cum + score), parent pop order, rank)`; a pop that would make a parent its `(max_branch_points+1)`-th
    branching node is discarded; stops at `r_cap = fixed_R or min(max_R, 16)` nodes. Then
    `R* = argmax_{R in [min_R, min(r_cap, popped)]} (1 + sum_{0<u<R} exp(cum[u])) / (fixed_ms + ver_ms[R])` (ties -> smaller R)."""
    pol = policy or PlanPolicy()
    cand_ids = np.asarray(cand_ids)
    if callable(scores):
        row_fn = scores
        D = int(depth if depth is not None else cand_ids.shape[0])
    else:
        sc = np.asarray(scores)
        D = int(sc.shape[0])
        row_fn = lambda d, s: sc[d, s]  # noqa: E731
    K = int(cand_ids.shape[1]) if cand_ids.ndim == 2 else 0
    if D > 15:
        raise ValueError("depth must be <= 15")
    if not 1 <= pol.min_R <= MAX_TREE_ROWS or pol.fixed_R > MAX_TREE_ROWS:
        raise ValueError("min_R must be in 1..16 and fixed_R <= 16")
    r_cap = pol.fixed_R if pol.fixed_R > 0 else max(1, min(pol.max_R, MAX_TREE_ROWS))
    bp_cap = min(pol.max_branch_points, MAX_BRANCH_POINTS)  # C++: min(policy, kMaxTreeBranchPoints)
    tokens, parents, depths, slots, ranks, cum, cond = [int(root_tok)], [-1], [0], [K], [-1], [0.0], [0.0]
    heap: list[tuple[float, int, int, float]] = []

    def push_children(u: int) -> None:
        d = depths[u]
        if d >= D:
            return
        row = row_fn(d, slots[u])
        for k in range(K):
            if cand_ids[d, k] < 0 or not math.isfinite(float(row[k])):
                continue
            heapq.heappush(heap, (-(cum[u] + float(row[k])), u, k, float(row[k])))

    push_children(0)
    child_cnt: dict[int, int] = {}
    branch_pts = 0
    while len(tokens) < r_cap and heap:
        key, par, rk, cnd = heapq.heappop(heap)
        if child_cnt.get(par, 0) == 1:
            if branch_pts >= bp_cap:
                continue
            branch_pts += 1
        child_cnt[par] = child_cnt.get(par, 0) + 1
        u = len(tokens)
        pd = depths[par]
        tokens.append(int(cand_ids[pd, rk]))
        parents.append(par)
        depths.append(pd + 1)
        slots.append(rk)
        ranks.append(rk)
        cum.append(-key)
        cond.append(cnd)
        push_children(u)
    count = len(tokens)
    E = np.zeros(count + 2)
    E[1] = 1.0
    for i in range(1, count):
        E[i + 1] = E[i] + math.exp(cum[i])
    ver = np.asarray(pol.ver_ms, dtype=np.float64)

    def objective(n: int) -> float:
        return float(E[n] / (pol.fixed_ms + (ver[n] if n < len(ver) else 0.0)))

    if pol.fixed_R > 0:
        R = min(pol.fixed_R, count)
    else:
        hi = min(r_cap, count)
        lo = min(pol.min_R, hi)
        R, best = lo, -1.0
        for n in range(lo, hi + 1):
            v = objective(n)
            if v > best:
                best, R = v, n
    return LiteTreeResult(
        np.asarray(tokens, np.int32), np.asarray(parents, np.int32), np.asarray(depths, np.int32),
        np.asarray(slots, np.int32), np.asarray(ranks, np.int32), np.asarray(cum, np.float64),
        np.asarray(cond, np.float32), count, R, float(E[R]), objective(R),
    )


def select_r_star(
    root_tok: int, cand_ids: np.ndarray, scores: np.ndarray, ver_ms: Sequence[float] | np.ndarray | None = None,
    fixed_ms: float = DEFAULT_FIXED_MS, min_R: int = 2, max_R: int = MAX_TREE_ROWS, max_branch_points: int = MAX_BRANCH_POINTS,
) -> LiteTreeResult:
    """Throughput-optimal tree: `best_first` with the `R*` objective (`result.R` is `R*`)."""
    ver = default_ver_ms() if ver_ms is None else np.asarray(ver_ms, dtype=np.float64)
    if len(ver) <= max_R:
        raise ValueError(f"ver_ms needs entries for R=0..{max_R}, got {len(ver)}")
    pol = PlanPolicy(min_R=min_R, max_R=max_R, fixed_R=0, max_branch_points=max_branch_points, fixed_ms=fixed_ms, ver_ms=ver.tolist())
    return best_first(root_tok, cand_ids, scores, pol)


def tree_accepted_length(res: LiteTreeResult, target_tokens: np.ndarray) -> int:
    """Draft tokens accepted when the target emits `target_tokens [D]` (-1 = unavailable): walk the first `R` nodes."""
    kids: dict[int, list[int]] = {}
    for i in range(1, res.R):
        kids.setdefault(int(res.parents[i]), []).append(i)
    node, n = 0, 0
    for d in range(len(target_tokens)):
        tok = int(target_tokens[d])
        if tok < 0:
            break
        nxt = next((c for c in kids.get(node, ()) if int(res.tokens[c]) == tok), None)
        if nxt is None:
            break
        node, n = nxt, n + 1
    return n


def prefix_rows(cand_ids: np.ndarray, target_tokens: np.ndarray) -> list[tuple[int, int, int]]:
    """Training rows along the TRUE target prefix: `[(depth d, parent slot s, label)]`; `s = K` at depth 0, else the matched
    rank at `d-1`; `label` = matched rank at `d` or `K` (none). The walk stops after the first miss/none (that row is kept)
    and at the first unavailable target (`< 0`)."""
    cand_ids = np.asarray(cand_ids)
    K = cand_ids.shape[1]
    rows: list[tuple[int, int, int]] = []
    s = K
    for d in range(len(target_tokens)):
        tok = int(target_tokens[d])
        if tok < 0:
            break
        hit = np.nonzero(cand_ids[d] == tok)[0]
        lab = int(hit[0]) if len(hit) else K
        rows.append((d, s, lab))
        if lab == K:
            break
        s = lab
    return rows


# --------------------------------------------------------------------------------------------------------------------
# Minimal pure-NumPy safetensors (no dependency on the `safetensors` package)
# --------------------------------------------------------------------------------------------------------------------
def save_safetensors(
    path: str | Path, tensors: Mapping[str, np.ndarray], *, dtype: str = "F32", metadata: Mapping[str, str] | None = None
) -> None:
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    off = 0
    for name, arr in tensors.items():
        a = np.asarray(arr, dtype=np.float32)
        if dtype == "BF16":
            blob = pack_bf16_np(a)
        elif dtype == "F16":
            blob = a.astype("<f2").tobytes()
        elif dtype == "F32":
            blob = a.astype("<f4").tobytes()
        else:
            raise ValueError(f"unsupported dtype {dtype}")
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(blob)]}
        blobs.append(blob)
        off += len(blob)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def load_safetensors(path: str | Path, with_metadata: bool = False) -> Any:
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n].decode("utf-8"))
    base = 8 + n
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        lo, hi = info["data_offsets"]
        buf = raw[base + lo : base + hi]
        dt = info["dtype"]
        if dt == "BF16":
            a = (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            a = np.frombuffer(buf, dtype="<f4").astype(np.float32)
        elif dt == "F16":
            a = np.frombuffer(buf, dtype="<f2").astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        out[name] = a.reshape(info["shape"]).copy()
    return (out, header.get("__metadata__", {})) if with_metadata else out


def export_litetree(
    path: str | Path, weights: Mapping[str, np.ndarray], cfg: LiteTreeConfig | None = None, policy: PlanPolicy | None = None,
    *, dtype: str = "F32",
) -> None:
    """`litetree.<name>` tensors (canonical order) + the `/litetree/` JSON in the safetensors metadata (`litetree_json`)."""
    cfg = validate_weights(weights, cfg)
    w = strip_prefix(weights)
    save_safetensors(
        path, {LITETREE_PREFIX + n: w[n] for n, _ in litetree_tensor_table(cfg)}, dtype=dtype,
        metadata={"format": "litetree_v1", "litetree_json": json.dumps(litetree_json(cfg, policy))},
    )


def import_litetree_full(path: str | Path) -> tuple[dict[str, np.ndarray], LiteTreeConfig, PlanPolicy]:
    """`(un-prefixed float32 weights, config, policy)`; missing JSON metadata -> config inferred from the shapes."""
    tensors, meta = load_safetensors(path, with_metadata=True)
    w = strip_prefix(tensors)
    if "litetree_json" in meta:
        cfg, pol = config_from_json(json.loads(meta["litetree_json"]))
    else:
        cfg, pol = infer_config(w), PlanPolicy()
    validate_weights(w, cfg)
    return w, cfg, pol


def import_litetree(path: str | Path) -> dict[str, np.ndarray]:
    return import_litetree_full(path)[0]


def litetree_bundle_tensors(weights: Mapping[str, np.ndarray], cfg: LiteTreeConfig | None = None) -> dict[str, np.ndarray]:
    """`litetree.*`-prefixed float32 dict in canonical (C++ index) order for `pack_nax_draft16_bundle(litetree_weights=...)`."""
    cfg = validate_weights(weights, cfg)
    w = strip_prefix(weights)
    return {LITETREE_PREFIX + n: w[n] for n, _ in litetree_tensor_table(cfg)}


# --------------------------------------------------------------------------------------------------------------------
# PyTorch module (state_dict keys == the 21 tensor names)
# --------------------------------------------------------------------------------------------------------------------
if _nn is not None:

    def _rms_bf16_torch(x: Any, eps: float) -> Any:
        inv = _torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x.float() * inv).to(_torch.bfloat16).float()

    class LiteTreeHead(_nn.Module):
        """Differentiable twin of `litetree_score_all_np`; `state_dict()` keys are exactly the 21 bundle tensor names."""

        def __init__(self, cfg: LiteTreeConfig | None = None) -> None:
            super().__init__()
            self.cfg = cfg or LiteTreeConfig()
            c = self.cfg
            c.validate()
            self.Wh = _nn.Linear(c.d_embed, c.r, bias=False)
            self.ln_h = _nn.LayerNorm(c.r, eps=c.ln_eps)
            self.Wm = _nn.Linear(c.d_embed, c.m_h, bias=False)
            self.mlp1 = _nn.Linear(c.in_feat, c.mlp_hid)
            self.mlp2 = _nn.Linear(c.mlp_hid, c.K + 2)
            self.Wu = _nn.Linear(c.d_embed, c.r, bias=False)
            self.ln_u = _nn.LayerNorm(c.r, eps=c.ln_eps)
            self.Wv = _nn.Linear(c.d_embed, c.r, bias=False)
            self.M = _nn.Parameter(_torch.zeros(c.r, c.r))
            self.g = _nn.Parameter(_torch.zeros(c.r))
            self.gh = _nn.Parameter(_torch.zeros(c.r))
            self.w_tok = _nn.Linear(c.d_embed, 1, bias=False)
            self.cross = _nn.Linear(2 * c.slots, 1, bias=False)
            self.log_a = _nn.Parameter(_torch.zeros(c.max_depth))
            self.T = _nn.Parameter(_torch.zeros(c.max_depth, c.slots, c.K))
            self.eq = _nn.Parameter(_torch.zeros(c.max_depth))
            self.bn = _nn.Parameter(_torch.zeros(c.max_depth))
            self.load_numpy(init_litetree_weights_np(np.random.default_rng(0), c, identity=True))

        def load_numpy(self, w: Mapping[str, np.ndarray]) -> None:
            w = strip_prefix(w)
            validate_weights(w, self.cfg)
            self.load_state_dict({k: _torch.from_numpy(np.ascontiguousarray(w[k])) for k in self.state_dict()})

        def to_numpy(self) -> dict[str, np.ndarray]:
            sd = {k: v.detach().cpu().float().numpy().copy() for k, v in self.state_dict().items()}
            return {n: sd[n] for n, _ in litetree_tensor_table(self.cfg)}

        def prepare(self, root_emb: Any, cand_emb: Any, hidden: Any) -> dict[str, Any]:
            """Token / depth projections for a batch: `root_emb [B,d]`, `cand_emb [B,D,K,d]`, `hidden [B,D,d]`
            (raw BF16-valued float rows; RMS+BF16 rounding is applied here)."""
            c = self.cfg
            er, ec = _rms_bf16_torch(root_emb, c.rms_eps), _rms_bf16_torch(cand_emb, c.rms_eps)
            x = _rms_bf16_torch(hidden, c.rms_eps)
            uu = self.ln_u(self.Wu(ec))
            return {
                "hh": self.ln_h(self.Wh(x)), "mm": self.Wm(x), "uu": uu, "vv": self.Wv(ec), "sig": self.w_tok(ec)[..., 0],
                "mu": uu @ self.M.t(), "vv_root": self.Wv(er),
            }

        def rows(self, P: dict[str, Any], root_tok: Any, cand_ids: Any, cand_lp: Any, none_lp: Any, b: Any, d: Any, s: Any) -> Any:
            """Log-probs `[N, K+1]` (children then none) for rows `(b[i], d[i], s[i])` (all valid parents)."""
            c = self.cfg
            K, S = c.K, c.slots
            N = b.shape[0]
            dev = b.device
            floor = lambda x: _torch.where(x >= LP_FLOOR, x, _torch.full_like(x, LP_FLOOR))  # noqa: E731
            ids = cand_ids[b, d]                                          # [N,K]
            lp_raw = cand_lp[b, d]
            valid = (ids >= 0) & _torch.isfinite(lp_raw)
            has_prev = d > 0
            dm1 = (d - 1).clamp(min=0)
            lp_prev = _torch.where(has_prev[:, None], floor(cand_lp[b, dm1]), _torch.zeros(N, K, device=dev))
            none_prev = _torch.where(has_prev, floor(none_lp[b, dm1]), _torch.zeros(N, device=dev))
            lp_d = floor(lp_raw)
            none_d = floor(none_lp[b, d])
            from_cand = has_prev & (s < K)
            sc = s.clamp(max=K - 1)
            pid = _torch.where(from_cand, cand_ids[b, dm1, sc], root_tok[b])
            vv_p = _torch.where(from_cand[:, None], P["vv"][b, dm1, sc], P["vv_root"][b])
            plp = _torch.where(from_cand, lp_prev.gather(1, sc[:, None])[:, 0], _torch.zeros(N, device=dev))
            eqc = ((ids == pid[:, None]) & (ids >= 0)).float()
            eqv = _torch.cat([eqc, (s == K).float()[:, None]], dim=1)
            f = _torch.cat(
                [lp_d, lp_prev, none_d[:, None], _F.one_hot(d, c.max_depth).float(), _F.one_hot(s, S).float(), plp[:, None], eqv,
                 P["mm"][b, d]], dim=-1,
            )
            o = self.mlp2(_F.silu(self.mlp1(f)))
            cr = self.cross(_torch.cat([lp_d, none_d[:, None], lp_prev, none_prev[:, None]], dim=-1))[:, 0]
            hh = P["hh"][b, d]
            isr = 1.0 / math.sqrt(c.r)
            a = _torch.exp(self.log_a[d])
            uu_c, mu_c, sig_c = P["uu"][b, d], P["mu"][b, d], P["sig"][b, d]
            z = a[:, None] * _torch.where(valid, lp_raw, _torch.zeros_like(lp_raw)) + self.T[d, s] + sig_c
            z = z + isr * ((self.g * hh)[:, None, :] * uu_c).sum(-1) + isr * (vv_p[:, None, :] * mu_c).sum(-1)
            z = z + self.eq[d][:, None] * (ids == pid[:, None]).float() + o[:, :K]
            z = z + isr * (self.gh * hh * vv_p).sum(-1)[:, None] + o[:, K + 1 : K + 2] * cr[:, None]
            z = _torch.where(valid, z, _torch.full_like(z, float("-inf")))
            z_none = self.bn[d] + a * none_d + o[:, K]
            return _torch.log_softmax(_torch.cat([z, z_none[:, None]], dim=-1), dim=-1)

else:

    class LiteTreeHead:  # type: ignore[no-redef]
        def __init__(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("torch is not installed: use litetree_score_all_np / best_first (pure NumPy)")

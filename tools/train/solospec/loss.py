"""SoloSpec Expected-Length (EL) loss + decayed CE, PyTorch (optional) and pure NumPy.

Notation (per draft position k = 0..n-1, student distribution `q_k` over the V_s shortlist):

* acceptance      `a_k = sum_v min(q_k(v), p_k(v))`   (speculative-sampling accept prob. of the draft token)
* expected length `EL  = sum_k prod_{j<=k} a_j`      (= `cumprod(a)` summed over active positions)
* `el_loss = -mean_batch(EL)`; an inactive position has `a = 0`, which ends the chain (no gradient past it).

The target `p_k` is SPARSE: the verifier's top-K logits. `p_k = softmax(verify_top_logits_k)` over the K entries
(a truncated target, exactly as `train.py`), and `shortlist_ids[..., j]` is the SHORTLIST index of `verify_top_ids[..., j]`
(-1 when the token is outside the 65K shortlist: that mass is unreachable by the drafter and contributes 0 to `a_k`).
With `p` zero outside the top-K, `a_k = sum_j min(q_k[shortlist_ids_j], p_j)` is exact -- the dense V_s target is never built.

`ce_loss`: `sum_j exp(-decay * j) * (-log q_j(t_j))`, `t_j` = the teacher's top-1 (`verify_top_ids[..., 0]`), positions whose
top-1 is outside the shortlist are inactive.

`torch` is imported lazily: every `*_np` function works in a NumPy-only venv.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:  # guarded: the NumPy implementations must work where torch is not installed
    import torch as _torch
except Exception:  # noqa: BLE001
    _torch = None

DEFAULT_EL_WEIGHT = 2.7
DEFAULT_CE_WEIGHT = 0.3
DEFAULT_DECAY = 0.043


def _softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def ce_position_weights(n: int, decay: float = DEFAULT_DECAY) -> np.ndarray:
    """`exp(-decay * j)` for j = 0..n-1 (float64)."""
    return np.exp(-float(decay) * np.arange(n, dtype=np.float64))


def teacher_probs_np(verify_top_logits: np.ndarray) -> np.ndarray:
    """Softmax over the K verifier top-logits `[..., K]` (float64)."""
    return _softmax_np(verify_top_logits)


# --------------------------------------------------------------------------------------------------------------------
# NumPy
# --------------------------------------------------------------------------------------------------------------------
def acceptance_np(q: np.ndarray, shortlist_ids: np.ndarray, verify_top_logits: np.ndarray) -> np.ndarray:
    """`a [..., n]` from student probs `q [..., n, V_s]` and the sparse target (`shortlist_ids/verify_top_logits [..., n, K]`)."""
    q = np.asarray(q, dtype=np.float64)
    sid = np.asarray(shortlist_ids)
    p = teacher_probs_np(verify_top_logits)
    inside = sid >= 0
    qg = np.take_along_axis(q, np.where(inside, sid, 0).astype(np.int64), axis=-1)
    return np.sum(np.where(inside, np.minimum(qg, p), 0.0), axis=-1)


def acceptance_dense_np(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Dense reference: `a = sum_v min(q, p)` over the last axis."""
    return np.sum(np.minimum(np.asarray(q, dtype=np.float64), np.asarray(p, dtype=np.float64)), axis=-1)


def expected_length_np(a: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
    """`sum_k cumprod(a)_k` over the last axis -> `[...]`. Inactive positions force `a = 0`."""
    a = np.asarray(a, dtype=np.float64)
    if active is not None:
        a = np.where(np.asarray(active, dtype=bool), a, 0.0)
    return np.sum(np.cumprod(a, axis=-1), axis=-1)


def student_probs_np(student_logits: np.ndarray) -> np.ndarray:
    return _softmax_np(student_logits)


def _active_np(shortlist_ids: np.ndarray, active: np.ndarray | None) -> np.ndarray:
    base = (np.asarray(shortlist_ids) >= 0).any(axis=-1)
    return base if active is None else (base & np.asarray(active, dtype=bool))


def el_loss_np(
    student_logits: np.ndarray,
    shortlist_ids: np.ndarray,
    verify_top_logits: np.ndarray,
    active: np.ndarray | None = None,
) -> float:
    """`-mean_batch(EL)`; `student_logits [B, n, V_s]`, sparse target `[B, n, K]`."""
    q = student_probs_np(student_logits)
    a = acceptance_np(q, shortlist_ids, verify_top_logits)
    return float(-np.mean(expected_length_np(a, _active_np(shortlist_ids, active))))


def ce_loss_np(
    student_logits: np.ndarray,
    shortlist_ids: np.ndarray,
    decay: float = DEFAULT_DECAY,
    active: np.ndarray | None = None,
) -> float:
    """Decayed hard-target CE vs the teacher top-1 (`shortlist_ids[..., 0]`), mean over the batch of `sum_j w_j nll_j`."""
    logits = np.asarray(student_logits, dtype=np.float64)
    n = logits.shape[-2]
    sid0 = np.asarray(shortlist_ids)[..., 0]
    act = (sid0 >= 0) & (np.ones_like(sid0, dtype=bool) if active is None else np.asarray(active, dtype=bool))
    mx = np.max(logits, axis=-1, keepdims=True)
    lse = (mx + np.log(np.sum(np.exp(logits - mx), axis=-1, keepdims=True)))[..., 0]
    tgt = np.take_along_axis(logits, np.where(act, sid0, 0).astype(np.int64)[..., None], axis=-1)[..., 0]
    nll = np.where(act, lse - tgt, 0.0)
    return float(np.mean(np.sum(nll * ce_position_weights(n, decay), axis=-1)))


def solospec_loss_np(
    student_logits: np.ndarray,
    shortlist_ids: np.ndarray,
    verify_top_logits: np.ndarray,
    *,
    el_weight: float = DEFAULT_EL_WEIGHT,
    ce_weight: float = DEFAULT_CE_WEIGHT,
    decay: float = DEFAULT_DECAY,
    active: np.ndarray | None = None,
) -> float:
    return el_weight * el_loss_np(student_logits, shortlist_ids, verify_top_logits, active) + ce_weight * ce_loss_np(
        student_logits, shortlist_ids, decay, active
    )


# --------------------------------------------------------------------------------------------------------------------
# PyTorch (same math; differentiable). Only callable when torch is installed.
# --------------------------------------------------------------------------------------------------------------------
def _need_torch() -> Any:
    if _torch is None:
        raise RuntimeError("torch is not installed: use the *_np implementations")
    return _torch


def el_loss_torch(student_logits: Any, shortlist_ids: Any, verify_top_logits: Any, active: Any = None) -> Any:
    torch = _need_torch()
    q = torch.softmax(student_logits.float(), dim=-1)
    p = torch.softmax(verify_top_logits.float(), dim=-1)
    inside = shortlist_ids >= 0
    qg = torch.gather(q, -1, shortlist_ids.clamp(min=0).long())
    a = torch.where(inside, torch.minimum(qg, p), torch.zeros_like(p)).sum(dim=-1)
    act = inside.any(dim=-1)
    if active is not None:
        act = act & active.bool()
    a = torch.where(act, a, torch.zeros_like(a))
    return -torch.cumprod(a, dim=-1).sum(dim=-1).mean()


def ce_loss_torch(student_logits: Any, shortlist_ids: Any, decay: float = DEFAULT_DECAY, active: Any = None) -> Any:
    torch = _need_torch()
    logits = student_logits.float()
    n = logits.shape[-2]
    sid0 = shortlist_ids[..., 0]
    act = sid0 >= 0
    if active is not None:
        act = act & active.bool()
    lp = torch.log_softmax(logits, dim=-1)
    nll = -torch.gather(lp, -1, sid0.clamp(min=0).long()[..., None])[..., 0]
    nll = torch.where(act, nll, torch.zeros_like(nll))
    w = torch.exp(-float(decay) * torch.arange(n, device=logits.device, dtype=torch.float32))
    return (nll * w).sum(dim=-1).mean()


def solospec_loss_torch(
    student_logits: Any,
    shortlist_ids: Any,
    verify_top_logits: Any,
    *,
    el_weight: float = DEFAULT_EL_WEIGHT,
    ce_weight: float = DEFAULT_CE_WEIGHT,
    decay: float = DEFAULT_DECAY,
    active: Any = None,
) -> Any:
    return el_weight * el_loss_torch(student_logits, shortlist_ids, verify_top_logits, active) + ce_weight * ce_loss_torch(
        student_logits, shortlist_ids, decay, active
    )


def _is_torch(x: Any) -> bool:
    return _torch is not None and isinstance(x, _torch.Tensor)


def el_loss(student_logits: Any, shortlist_ids: Any, verify_top_logits: Any, active: Any = None) -> Any:
    """Dispatching `L_EL` (torch tensors -> differentiable torch scalar; arrays -> float)."""
    fn = el_loss_torch if _is_torch(student_logits) else el_loss_np
    return fn(student_logits, shortlist_ids, verify_top_logits, active)


def ce_loss(student_logits: Any, shortlist_ids: Any, decay: float = DEFAULT_DECAY, active: Any = None) -> Any:
    """Dispatching decayed CE (`exp(-decay*j)` weights)."""
    fn = ce_loss_torch if _is_torch(student_logits) else ce_loss_np
    return fn(student_logits, shortlist_ids, decay, active)


def solospec_loss(student_logits: Any, shortlist_ids: Any, verify_top_logits: Any, **kw: Any) -> Any:
    fn = solospec_loss_torch if _is_torch(student_logits) else solospec_loss_np
    return fn(student_logits, shortlist_ids, verify_top_logits, **kw)

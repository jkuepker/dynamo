"""Distillation + QAT trainer for Qwen4 NAX-Draft-16 (`spark1` teacher -> ConnectX -> `spark2` student, §4.6).

Loss per block position `d = 1..15` (`weight = gamma^{d-1}`, `gamma = 0.9`):
  L_d = KL(p_T^{top-64, renorm on shortlist} || q_theta) + lambda_acc * (1 - sum_v min(p_T(v), q_theta(v)))
with `lambda_acc = 0.5`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TrainConfig:
    total_steps: int = 100_000
    qat_start_frac: float = 0.75  # final 25% steps enable WHT-INT4 QAT (§4.5)
    gamma: float = 0.9
    lambda_acc: float = 0.5
    lr: float = 2.0e-4
    shortlist_size: int = 65536
    block_size: int = 16


def nax_draft16_loss_np(
    teacher_probs: np.ndarray,
    student_logits: np.ndarray,
    *,
    gamma: float = 0.9,
    lambda_acc: float = 0.5,
) -> tuple[float, float, float]:
    """Exact NumPy implementation of the §4.6 NAX-Draft-16 distillation loss over `[B, D_pos, V_s]`.

    Returns `(total_loss, weighted_kl, weighted_mode_b_reject)`.
    """
    p = np.asarray(teacher_probs, dtype=np.float64)
    logits = np.asarray(student_logits, dtype=np.float64)
    if p.shape != logits.shape or p.ndim != 3:
        raise ValueError(f"shape mismatch: teacher={p.shape}, student={logits.shape} (expected 3D [B, D, V_s])")

    # Renormalize p along shortlist vocab safely
    p = np.maximum(p, 0.0)
    p_sum = np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-12)
    p = p / p_sum

    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(logits - mx), axis=-1, keepdims=True))
    log_q = logits - lse
    q = np.exp(log_q)

    # Safe KL: p * (log(p) - log(q)) where p > 0
    log_p = np.where(p > 0.0, np.log(np.maximum(p, 1e-30)), 0.0)
    kl_pos = np.sum(np.where(p > 0.0, p * (log_p - log_q), 0.0), axis=-1)  # [B, D]

    # Mode B acceptance overlap: sum_v min(p_v, q_v); reject loss = 1 - alpha
    alpha_pos = np.sum(np.minimum(p, q), axis=-1)
    rej_pos = 1.0 - alpha_pos

    d_len = p.shape[1]
    weights = np.array([gamma**d for d in range(d_len)], dtype=np.float64)
    weights /= np.sum(weights)

    w_kl = float(np.mean(kl_pos @ weights))
    w_rej = float(np.mean(rej_pos @ weights))
    total = w_kl + lambda_acc * w_rej
    return total, w_kl, w_rej


def build_distill_loss_torch(gamma: float = 0.9, lambda_acc: float = 0.5) -> Any:
    """Return a PyTorch callable implementing `nax_draft16_loss_np` with gradients w.r.t. `student_logits`."""
    import torch

    def _loss(teacher_probs: Any, student_logits: Any) -> Any:
        p = teacher_probs.float().clamp(min=0.0)
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        log_q = torch.log_softmax(student_logits.float(), dim=-1)
        q = log_q.exp()
        log_p = torch.where(p > 0.0, torch.log(p.clamp(min=1e-30)), torch.zeros_like(p))
        kl_pos = (p * (log_p - log_q)).sum(dim=-1)
        rej_pos = 1.0 - torch.minimum(p, q).sum(dim=-1)
        d_len = p.shape[1]
        w = torch.tensor([gamma**d for d in range(d_len)], device=p.device, dtype=torch.float32)
        w = w / w.sum()
        return ((kl_pos + lambda_acc * rej_pos) * w[None, :]).sum(dim=-1).mean()

    return _loss


def main() -> None:
    ap = argparse.ArgumentParser(description="NAX-Draft-16 distillation trainer entrypoint (spark1 + spark2, §4.6)")
    ap.add_argument("--dry-run", action="store_true", help="Run a synthetic NumPy smoke pass on the loss contract")
    ap.add_argument("--shortlist", type=int, default=65536)
    args = ap.parse_args()
    if args.dry_run:
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((2, 15, 256))
        p = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        p /= np.sum(p, axis=-1, keepdims=True)
        tot, kl, rej = nax_draft16_loss_np(p, logits)
        print(f"dry-run identical dist: total={tot:.3e} kl={kl:.3e} rej={rej:.3e}")
        return
    raise SystemExit("Live spark1->spark2 training requires ConnectX stream endpoint (stage D1+D3).")


if __name__ == "__main__":
    main()

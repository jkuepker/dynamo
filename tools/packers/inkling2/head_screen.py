"""Exact FP8 E4M3 Cauchy-Schwarz unembed screening builder (`HeadScreen`).

Exact Cauchy-Schwarz unembed screening specification:
- Builds a global-scaled FP8 E4M3 copy `q [V, D]` (`s = amax / 448.0`) of BF16 `unembed`.
- Computes rigorous f64 row error bounds `beta [V]` rounded upward to f32 (`nextafter`),
  absorbing weight quantization error `||W_n - s*q_n||_2`, summation order error `g_{D+2}`,
  and safety margin `(1 + 2^-20)`.
- Guarantees every true BF16 argmax maximizer passes `{n : hi_n >= max_j lo_j}`, ensuring
  100% bit-exact greedy token parity while cutting decode `unembed` reads by ~2x on P12.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from tools.common.dtypes import (
    FP8_E4M3_MAX,
    bf16_u16_to_f32,
    f32_to_fp8_e4m3,
    fp8_e4m3_to_f32,
)

WIDEN_C: np.float32 = np.float32(2.0 ** -20)
HN_MARGIN: np.float32 = np.float32(1.0 + (2.0 ** -11))
HN_FLOOR: np.float32 = np.float32(2.0 ** -50)
T_ABS: np.float32 = np.float32(2.0 ** -96)
M_MAX: np.float32 = np.float32(2.0 ** 90)
W_NORM_MAX: float = float(2.0 ** 20)
NONFINITE_CNT: int = 0x7FFF_FFFF


@dataclass(frozen=True)
class HeadScreenData:
    """Packed HeadScreen buffers ready for runtime `.dynamo` export."""

    vocab: int
    hidden: int
    q_fp8: np.ndarray    # [vocab, hidden] uint8 (OCP FP8 E4M3)
    weight_scale: float  # f32 tensor scale `s`
    beta: np.ndarray     # [vocab] float32 upper-bound coefficients


def hn_margin_covers(d: int) -> bool:
    """Return True iff `1 + 2^-11` covers `D` float32 squares + sqrt error."""
    u = 2.0 ** -24
    du = d * u
    if du >= 0.5:
        return False
    g = du / (1.0 - du)
    return (1.0 + (2.0 ** -11)) * np.sqrt(1.0 - g) * (1.0 - u) >= 1.0


def compute_row_bounds(w_bf16_u16: np.ndarray, q_fp8: np.ndarray, scale: float) -> np.ndarray:
    """Compute exact per-row error coefficients `beta[V]` (f64 arithmetic, rounded up to f32)."""
    w = np.asarray(w_bf16_u16, dtype=np.uint16)
    q = np.asarray(q_fp8, dtype=np.uint8)
    if w.shape != q.shape or w.ndim != 2:
        raise ValueError(f"Shape mismatch: w={w.shape}, q={q.shape}")
    v, d = w.shape
    if not hn_margin_covers(d):
        raise ValueError(f"Head width D={d} exceeds hn_margin_covers tolerance")

    uk = (d + 2) * (2.0 ** -24)
    g = uk / (1.0 - uk)
    s = float(scale)

    # Compute in chunks to stay frugal on host RAM for V=200k x D=2304 (~1.8 GiB if materialized once in f64).
    beta = np.empty(v, dtype=np.float32)
    chunk_rows = 4096
    c_mul = 1.0 + (2.0 ** -20)
    inf32 = np.float32(np.inf)

    for r0 in range(0, v, chunk_rows):
        r1 = min(v, r0 + chunk_rows)
        wf = bf16_u16_to_f32(w[r0:r1]).astype(np.float64)
        qf = fp8_e4m3_to_f32(q[r0:r1]).astype(np.float64) * s
        diff = wf - qf
        e_norm = np.sqrt(np.sum(diff * diff, axis=1))
        w_norm = np.sqrt(np.sum(wf * wf, axis=1))
        q_norm = np.sqrt(np.sum(qf * qf, axis=1))
        if np.any(~(w_norm < W_NORM_MAX)) or np.any(~(q_norm < W_NORM_MAX)):
            raise ValueError(f"Row norm exceeded W_NORM_MAX (2^20) in rows [{r0}, {r1})")
        b64 = (e_norm + g * (w_norm + q_norm)) * c_mul
        b32 = b64.astype(np.float32)
        round_up = b32.astype(np.float64) < b64
        b32 = np.where(round_up, np.nextafter(b32, inf32), b32)
        beta[r0:r1] = b32
    return beta


def build_head_screen(
    w_bf16_u16: np.ndarray,
    unpadded_vocab: int | None = None,
) -> HeadScreenData:
    """Build exact FP8 E4M3 screening matrix + per-row `beta` from BF16 `unembed` `[V_all, D]`."""
    w = np.asarray(w_bf16_u16, dtype=np.uint16)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D unembed tensor, got {w.shape}")
    v = w.shape[0] if unpadded_vocab is None else int(unpadded_vocab)
    if v <= 0 or v > w.shape[0]:
        raise ValueError(f"Invalid unpadded_vocab={v} for shape {w.shape}")
    w_real = w[:v]
    d = w_real.shape[1]

    # Stream global amax across chunks to avoid large peak float32 buffers.
    amax = 0.0
    chunk_rows = 8192
    for r0 in range(0, v, chunk_rows):
        r1 = min(v, r0 + chunk_rows)
        wf = bf16_u16_to_f32(w_real[r0:r1])
        cmax = float(np.max(np.abs(wf)))
        if cmax > amax:
            amax = cmax
    scale = np.float32(amax / FP8_E4M3_MAX if amax > 0.0 else 1.0)
    inv_scale = np.float32(1.0 / scale)

    q_fp8 = np.empty((v, d), dtype=np.uint8)
    for r0 in range(0, v, chunk_rows):
        r1 = min(v, r0 + chunk_rows)
        wf = bf16_u16_to_f32(w_real[r0:r1])
        q_fp8[r0:r1] = f32_to_fp8_e4m3(wf * inv_scale)

    beta = compute_row_bounds(w_real, q_fp8, float(scale))
    return HeadScreenData(vocab=v, hidden=d, q_fp8=q_fp8, weight_scale=float(scale), beta=beta)


def row_norm_f32(h: np.ndarray) -> np.float32:
    """32-lane partial squares + xor-tree reduction + `(1 + 2^-11) * sqrt(ss) + 2^-50`."""
    hf = np.asarray(h, dtype=np.float32).ravel()
    d = hf.shape[0]
    pad = (-d) % 32
    if pad:
        hf = np.pad(hf, (0, pad))
    lanes = hf.reshape(-1, 32)
    p = np.zeros(32, dtype=np.float32)
    for row in lanes:
        p = np.float32(1.0) * (row * row) + p
    for off in (16, 8, 4, 2, 1):
        p = p + p[np.arange(32) ^ off]
    return np.float32(np.sqrt(p[0]) * HN_MARGIN + HN_FLOOR)


def lo_hi(a: np.ndarray | np.float32, hn: np.float32, beta: np.ndarray | np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigorous `(lo, hi)` bounds around exact dot product matching `screen.rs:273-278`."""
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(beta, dtype=np.float32)
    hn32 = np.float32(hn)
    m = (hn32 * b32 + np.abs(a32)).astype(np.float32)
    lo = ((-WIDEN_C) * m + ((-hn32) * b32 + a32) - T_ABS).astype(np.float32)
    hi = (WIDEN_C * m + (hn32 * b32 + a32) + T_ABS).astype(np.float32)
    return lo, hi


def screen_candidates(
    screen_logits: np.ndarray,
    h: np.ndarray,
    beta: np.ndarray,
    cap: int = 64,
) -> tuple[np.ndarray, int]:
    """Select candidate row indices guaranteed to contain exact BF16 argmax.

    Returns `(cand_indices, total_candidates)` where `cand_indices` holds up to `cap`
    indices (falling back to full head when `cnt == 0` or `cnt > cap` or `NONFINITE_CNT`).
    """
    a = np.asarray(screen_logits, dtype=np.float32)
    b = np.asarray(beta, dtype=np.float32)
    hn = row_norm_f32(h)
    if not np.isfinite(hn) or not np.all(np.isfinite(a)):
        return np.empty(0, dtype=np.int32), NONFINITE_CNT

    m = (hn * b + np.abs(a)).astype(np.float32)
    if np.any(~(m <= M_MAX)):
        return np.empty(0, dtype=np.int32), NONFINITE_CNT

    lo, hi = lo_hi(a, hn, b)
    l_max = np.float32(np.max(lo))
    if not np.isfinite(l_max):
        return np.empty(0, dtype=np.int32), NONFINITE_CNT

    idx = np.nonzero(hi >= l_max)[0].astype(np.int32)
    cnt = int(idx.shape[0])
    if cnt == 0 or cnt > cap:
        return np.empty(0, dtype=np.int32), cnt
    return idx, cnt


def screened_greedy_argmax(
    h_bf16_u16: np.ndarray,
    w_bf16_u16: np.ndarray,
    screen: HeadScreenData,
    cap: int = 64,
) -> tuple[int, int]:
    """Reference CPU execution of FP8 screen + exact BF16 rescore returning `(token_id, cnt)`."""
    h_f = bf16_u16_to_f32(h_bf16_u16).astype(np.float32)
    qf = fp8_e4m3_to_f32(screen.q_fp8) * np.float32(screen.weight_scale)
    a = qf @ h_f
    cand, cnt = screen_candidates(a, h_f, screen.beta, cap=cap)
    if 1 <= cnt <= cap:
        w_sub = bf16_u16_to_f32(w_bf16_u16[cand])
        y_sub = w_sub @ h_f
        return int(cand[int(np.argmax(y_sub))]), cnt
    w_all = bf16_u16_to_f32(w_bf16_u16[: screen.vocab])
    y_all = w_all @ h_f
    return int(np.argmax(y_all)), cnt

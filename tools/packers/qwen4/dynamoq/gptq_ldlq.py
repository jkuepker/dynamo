"""Block-128 LDLQ / GPTQ for DynamoQ (spec §3.2-§3.3), in *rotated* (WHT-128) space.

Given the rotated weight `W'' [R, K]` and the rotated Hessian `H~ = sum x~ x~^T [K, K]` (FP64), quantise to symmetric
two's-complement `INT8 / INT4 / INT2` with a per-(row, group) scale `s = alpha * amax / qmax`:

    qmax = 127 | 7 | 1.5          q = clamp(rne(W''/s), -2^(b-1), 2^(b-1) - 1)         G in {128, 64}

  * `alpha in {1.00, 0.98, ..., 0.80}` is chosen per (row, group) by minimising the GPTQ-weighted error
    `sum_k (w_k - q_k s)^2 / Uinv_kk^2` of the group (`Uinv` = upper Cholesky factor of `H^-1`, i.e. the quantity
    GPTQ's column compensation is proportional to); `H is None` degrades to RTN + clip search (unweighted error).
  * Sequential column compensation in blocks of 128 (= WHT block = default group): exactly GPTQ's lazy-batch update,
    which is mathematically LDLQ (`H = L D L^T` feedback) in the Cholesky-of-inverse parameterisation.
  * `lambda = damp_frac * mean(diag H~)` (`damp_frac = 0.01`); if the Cholesky fails (or yields non-finite values) the
    damping is bumped x10 automatically (up to `max_bumps`).  Dead columns (`diag <= 0`) are zeroed like GPTQ does.
  * Two interchangeable backends: `"torch"` (FP64, optionally CUDA) and `"numpy"` (NumPy + SciPy if installed).  Only
    NumPy is a hard dependency; torch / scipy are imported lazily.

Scales are rounded to their *storage* dtype (`f16`, or `bf16` when fp16 would underflow) **inside** the search so the
compensation sees the exact dequantised values the kernel will use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

ALPHAS: tuple[float, ...] = tuple(round(1.0 - 0.02 * i, 2) for i in range(11))  # 1.00, 0.98, ..., 0.80
QMAX: dict[int, float] = {8: 127.0, 4: 7.0, 2: 1.5}
QLO: dict[int, int] = {8: -128, 4: -8, 2: -2}
QHI: dict[int, int] = {8: 127, 4: 7, 2: 1}
# fp16 can hold scales down to 2^-24 (spec §3.2), but below ~2^-16 its subnormals carry fewer mantissa bits than BF16, so
# `auto` switches to BF16 there (a *valid* superset choice: DynamoQMeta.scale_dtype allows both).
F16_MIN_SCALE = 2.0 ** -16
F16_TINY = 2.0 ** -24
BF16_TINY = 2.0 ** -126
F16_MAX = 65504.0
BLOCK = 128
SCALE_F16, SCALE_BF16 = "f16", "bf16"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def round_scale_np(s: np.ndarray, dtype: str) -> np.ndarray:
    """Round float64 scales to their storage precision (returned as float64)."""
    if dtype == SCALE_F16:
        return s.astype(np.float16).astype(np.float64)
    if dtype == SCALE_BF16:
        u = s.astype(np.float32).view(np.uint32)
        r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        return r.view(np.float32).astype(np.float64)
    raise ValueError(f"unknown scale dtype {dtype!r}")


def scales_to_bytes(scales: np.ndarray, dtype: str) -> bytes:
    """Little-endian storage bytes of a `[R, K/G]` scale matrix in `f16` / `bf16`."""
    if dtype == SCALE_F16:
        return np.ascontiguousarray(scales.astype("<f2")).tobytes()
    if dtype == SCALE_BF16:
        u = np.ascontiguousarray(scales.astype(np.float32)).view(np.uint32)
        r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        return r.tobytes()
    raise ValueError(dtype)


def choose_scale_dtype(W: np.ndarray, bits: int, group_size: int, requested: str = "auto") -> str:
    """`f16` unless the scales would drop below `2^-16` or exceed 65504, then `bf16` (see `F16_MIN_SCALE`)."""
    if requested in (SCALE_F16, SCALE_BF16):
        return requested
    R, K = W.shape
    amax = np.abs(W.reshape(R, K // group_size, group_size)).max(axis=2)
    nz = amax[amax > 0]
    if nz.size == 0:
        return SCALE_F16
    lo = ALPHAS[-1] * float(nz.min()) / QMAX[bits]
    hi = float(nz.max()) / QMAX[bits]
    return SCALE_F16 if (lo >= F16_MIN_SCALE and hi <= F16_MAX) else SCALE_BF16


def dequantize(q: np.ndarray, scales: np.ndarray, group_size: int) -> np.ndarray:
    """`W^ = q * s` (float64 `[R, K]`) in rotated space."""
    R, K = q.shape
    s = np.repeat(np.asarray(scales, dtype=np.float64), group_size, axis=1)[:, :K]
    return q.astype(np.float64) * s


def h_error(W: np.ndarray, W_hat: np.ndarray, H: np.ndarray) -> float:
    """`sum_r (w_r - w^_r) H (w_r - w^_r)^T` (the layer-output error GPTQ minimises)."""
    D = np.asarray(W, dtype=np.float64) - np.asarray(W_hat, dtype=np.float64)
    return float(np.sum((D @ np.asarray(H, dtype=np.float64)) * D))


@dataclass
class QuantResult:
    bits: int
    group_size: int
    scale_dtype: str                      # "f16" | "bf16"
    q: np.ndarray                         # int8 [R, K] (two's complement values, NOT packed)
    scales: np.ndarray                    # float64 [R, K/G] (exactly representable in `scale_dtype`)
    alpha: np.ndarray                     # float32 [R, K/G] chosen clip
    damp: float = 0.0                     # absolute lambda used (0 for RTN)
    h_error: float | None = None          # undamped H~-weighted error vs the input W (None without H)
    backend: str = "rtn"
    notes: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.q.shape

    def dequant(self) -> np.ndarray:
        return dequantize(self.q, self.scales, self.group_size)


# ---------------------------------------------------------------------------
# Hessian preparation: damping + Cholesky of the inverse
# ---------------------------------------------------------------------------
@dataclass
class HessianFactor:
    U: np.ndarray            # upper Cholesky factor of (H + lambda I)^-1, float64 [K, K]
    dead: np.ndarray         # bool [K]
    damp: float
    wk: np.ndarray           # 1 / diag(U)^2  (GPTQ per-column error weight), float64 [K]


def _chol_inverse_upper_numpy(Hd: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(Hd)
    try:
        from scipy.linalg import solve_triangular

        Linv = solve_triangular(L, np.eye(L.shape[0]), lower=True)
    except Exception:  # SciPy missing: dense inverse of a triangular matrix is fine at K <= 8192
        Linv = np.linalg.inv(L)
    Hinv = Linv.T @ Linv
    Hinv = (Hinv + Hinv.T) * 0.5
    return np.linalg.cholesky(Hinv).T


def _chol_inverse_upper_torch(Hd: np.ndarray, device: str) -> np.ndarray:
    import torch

    t = torch.from_numpy(np.ascontiguousarray(Hd)).to(device=device, dtype=torch.float64)
    L = torch.linalg.cholesky(t)
    Hinv = torch.cholesky_inverse(L)
    Hinv = (Hinv + Hinv.T) * 0.5
    return torch.linalg.cholesky(Hinv, upper=True).cpu().numpy()


def prepare_hessian(H: np.ndarray, *, damp_frac: float = 0.01, backend: str = "numpy", device: str = "cpu",
                    max_bumps: int = 8) -> HessianFactor:
    """Damp `H~` with `lambda = damp_frac * mean(diag H~)` (bumped x10 on Cholesky failure) and factor `H^-1`."""
    H = np.array(H, dtype=np.float64, copy=True)
    K = H.shape[0]
    if H.shape != (K, K):
        raise ValueError("H must be square")
    if not np.all(np.isfinite(H)):  # a NaN diagonal would otherwise pass as a "dead" column and zero the weights
        raise ValueError("H contains non-finite values (corrupt or overflowed Hessian)")
    H = (H + H.T) * 0.5
    diag = np.diag(H).copy()
    dead = ~(diag > 0)
    mean = float(diag[~dead].mean()) if (~dead).any() else 1.0
    lam = damp_frac * mean if damp_frac > 0 and mean > 0 else (1e-8 if mean <= 0 else 0.0)
    idx = np.arange(K)
    H[dead, :] = 0.0
    H[:, dead] = 0.0
    H[idx[dead], idx[dead]] = 1.0
    last_err: Exception | None = None
    for _ in range(max_bumps + 1):
        Hd = H.copy()
        Hd[idx, idx] += lam
        try:
            U = (_chol_inverse_upper_torch(Hd, device) if backend == "torch" else _chol_inverse_upper_numpy(Hd))
            if np.all(np.isfinite(U)) and np.all(np.diag(U) > 0):
                return HessianFactor(U=U, dead=dead, damp=lam, wk=1.0 / np.diag(U) ** 2)
        except (np.linalg.LinAlgError, RuntimeError) as e:  # torch raises RuntimeError / LinAlgError subclass
            last_err = e
        lam = lam * 10.0 if lam > 0 else 1e-8 * mean
    raise np.linalg.LinAlgError(f"Hessian not positive definite after {max_bumps} damping bumps: {last_err}")


# ---------------------------------------------------------------------------
# NumPy backend
# ---------------------------------------------------------------------------
def _choose_scale_np(Wg: np.ndarray, wk: np.ndarray | None, bits: int, sdt: str, alphas: Sequence[float]):
    """Per-row clip search on a `[R, G]` group.  Returns (scale float64 [R], alpha float32 [R])."""
    qmax, lo, hi = QMAX[bits], QLO[bits], QHI[bits]
    amax = np.abs(Wg).max(axis=1)
    zero = amax <= 0
    best_err = np.full(Wg.shape[0], np.inf)
    best_s = np.ones(Wg.shape[0])
    best_a = np.ones(Wg.shape[0], dtype=np.float32)
    for a in alphas:
        s = round_scale_np(np.where(zero, 1.0, a * amax / qmax), sdt)
        s = np.where(s > 0, s, F16_TINY if sdt == SCALE_F16 else BF16_TINY)   # underflow floor, never 1.0
        q = np.clip(np.rint(Wg / s[:, None]), lo, hi)
        d = Wg - q * s[:, None]
        err = ((d * d) if wk is None else (d * d) * wk[None, :]).sum(axis=1)
        take = err < best_err
        best_err = np.where(take, err, best_err)
        best_s = np.where(take, s, best_s)
        best_a = np.where(take, np.float32(a), best_a)
    return best_s, best_a


def _gptq_np(W: np.ndarray, fac: HessianFactor | None, bits: int, G: int, sdt: str, block: int,
             alphas: Sequence[float]):
    R, K = W.shape
    lo, hi = QLO[bits], QHI[bits]
    W = W.copy()
    Q = np.zeros((R, K), dtype=np.int8)
    S = np.zeros((R, K // G))
    A = np.zeros((R, K // G), dtype=np.float32)
    wk = None if fac is None else fac.wk
    if fac is not None and fac.dead.any():
        W[:, fac.dead] = 0.0
    for b0 in range(0, K, block):
        b1 = min(b0 + block, K)
        nb = b1 - b0
        W1 = W[:, b0:b1].copy()
        Err1 = np.zeros((R, nb))
        U1 = fac.U[b0:b1, b0:b1] if fac is not None else None
        s = None
        for j in range(nb):
            c = b0 + j
            if c % G == 0:
                s, a = _choose_scale_np(W1[:, j:j + G], None if wk is None else wk[c:c + G], bits, sdt, alphas)
                S[:, c // G] = s
                A[:, c // G] = a
            w = W1[:, j]
            q = np.clip(np.rint(w / s), lo, hi)
            Q[:, c] = q.astype(np.int8)
            if fac is not None:
                err = (w - q * s) / U1[j, j]
                if j + 1 < nb:
                    W1[:, j + 1:] -= err[:, None] * U1[j, j + 1:][None, :]
                Err1[:, j] = err
        if fac is not None and b1 < K:
            W[:, b1:] -= Err1 @ fac.U[b0:b1, b1:]
    return Q, S, A


# ---------------------------------------------------------------------------
# PyTorch backend (same algorithm, FP64)
# ---------------------------------------------------------------------------
def _gptq_torch(W: np.ndarray, fac: HessianFactor | None, bits: int, G: int, sdt: str, block: int,
                alphas: Sequence[float], device: str):
    import torch

    f64 = torch.float64
    sdtype = torch.float16 if sdt == SCALE_F16 else torch.bfloat16
    R, K = W.shape
    lo, hi, qmax = QLO[bits], QHI[bits], QMAX[bits]
    Wt = torch.from_numpy(np.ascontiguousarray(W)).to(device=device, dtype=f64).clone()
    Ut = None if fac is None else torch.from_numpy(fac.U).to(device=device, dtype=f64)
    wk = None if fac is None else torch.from_numpy(fac.wk).to(device=device, dtype=f64)
    if fac is not None and fac.dead.any():
        Wt[:, torch.from_numpy(fac.dead).to(device)] = 0.0
    Q = torch.zeros(R, K, dtype=torch.int8, device=device)
    S = torch.zeros(R, K // G, dtype=f64, device=device)
    A = torch.zeros(R, K // G, dtype=torch.float32, device=device)
    one = torch.ones((), dtype=f64, device=device)

    def choose(Wg, wg):
        amax = Wg.abs().amax(dim=1)
        zero = amax <= 0
        best_err = torch.full((Wg.shape[0],), float("inf"), dtype=f64, device=device)
        best_s = torch.ones(Wg.shape[0], dtype=f64, device=device)
        best_a = torch.ones(Wg.shape[0], dtype=torch.float32, device=device)
        for a in alphas:
            s = torch.where(zero, one, a * amax / qmax).to(sdtype).to(f64)
            s = torch.where(s > 0, s, torch.full_like(s, F16_TINY if sdt == SCALE_F16 else BF16_TINY))
            q = torch.clamp(torch.round(Wg / s[:, None]), lo, hi)
            d = Wg - q * s[:, None]
            err = ((d * d) if wg is None else (d * d) * wg[None, :]).sum(dim=1)
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_s = torch.where(take, s, best_s)
            best_a = torch.where(take, torch.full_like(best_a, a), best_a)
        return best_s, best_a

    for b0 in range(0, K, block):
        b1 = min(b0 + block, K)
        nb = b1 - b0
        W1 = Wt[:, b0:b1].clone()
        Err1 = torch.zeros(R, nb, dtype=f64, device=device)
        U1 = None if Ut is None else Ut[b0:b1, b0:b1]
        s = None
        for j in range(nb):
            c = b0 + j
            if c % G == 0:
                s, a = choose(W1[:, j:j + G], None if wk is None else wk[c:c + G])
                S[:, c // G] = s
                A[:, c // G] = a
            w = W1[:, j]
            q = torch.clamp(torch.round(w / s), lo, hi)
            Q[:, c] = q.to(torch.int8)
            if U1 is not None:
                err = (w - q * s) / U1[j, j]
                if j + 1 < nb:
                    W1[:, j + 1:] -= err[:, None] * U1[j, j + 1:][None, :]
                Err1[:, j] = err
        if Ut is not None and b1 < K:
            Wt[:, b1:] -= Err1 @ Ut[b0:b1, b1:]
    return Q.cpu().numpy(), S.cpu().numpy(), A.cpu().numpy()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def default_backend() -> str:
    try:
        import torch  # noqa: F401

        return "torch"
    except ImportError:
        return "numpy"


def quantize_weight(
    W: np.ndarray,
    H: np.ndarray | None = None,
    *,
    bits: int = 4,
    group_size: int = 128,
    block: int = BLOCK,
    damp_frac: float = 0.01,
    scale_dtype: str = "auto",
    alphas: Sequence[float] = ALPHAS,
    backend: str | None = None,
    device: str = "cpu",
    row_batch: int = 8192,
    factor: HessianFactor | None = None,
) -> QuantResult:
    """Quantise rotated weights `W [R, K]` (float64-able) against the rotated Hessian `H [K, K]`.

    `H is None` (and no precomputed `factor`) -> RTN + per-group clip search.  `factor` lets callers reuse one
    Cholesky across many weight matrices sharing an input (e.g. `in_proj_qkv` + `in_proj_z`, or all experts'
    gate/up of a cold expert blended with the same pool).  Rows are processed in `row_batch` slices (RAM bound for
    `lm_head`-sized matrices); rows are independent given `H`, so batching changes nothing numerically.
    """
    if bits not in QMAX:
        raise ValueError(f"bits must be 8, 4 or 2, got {bits}")
    if group_size not in (64, 128):
        raise ValueError("group_size must be 64 or 128")
    W = np.asarray(W, dtype=np.float64)
    if W.ndim != 2:
        raise ValueError("W must be [R, K]")
    R, K = W.shape
    if K % group_size or block % group_size:
        raise ValueError(f"K={K} must be a multiple of group_size={group_size} (and block {block} of the group)")
    if not np.all(np.isfinite(W)):
        raise ValueError("W contains non-finite values")
    for what, n in (("H", None if H is None else np.shape(H)), ("factor", None if factor is None else factor.U.shape)):
        if n is not None and tuple(n) != (K, K):
            raise ValueError(f"{what} shape {tuple(n)} does not match W with K={K}")
    backend = backend or default_backend()
    sdt = choose_scale_dtype(W, bits, group_size, scale_dtype)
    fac = factor
    if fac is None and H is not None:
        fac = prepare_hessian(H, damp_frac=damp_frac, backend=backend, device=device)
    Q = np.zeros((R, K), dtype=np.int8)
    S = np.zeros((R, K // group_size))
    A = np.zeros((R, K // group_size), dtype=np.float32)
    for a in range(0, R, row_batch):
        b = min(R, a + row_batch)
        if backend == "torch":
            q, s, al = _gptq_torch(W[a:b], fac, bits, group_size, sdt, block, alphas, device)
        elif backend == "numpy":
            q, s, al = _gptq_np(W[a:b], fac, bits, group_size, sdt, block, alphas)
        else:
            raise ValueError(f"unknown backend {backend!r}")
        Q[a:b], S[a:b], A[a:b] = q, s, al
    res = QuantResult(bits=bits, group_size=group_size, scale_dtype=sdt, q=Q, scales=S, alpha=A,
                      damp=0.0 if fac is None else fac.damp, backend=("rtn" if fac is None else backend))
    if H is not None:
        res.h_error = h_error(W, res.dequant(), H)
    return res


def quantize_rtn(W: np.ndarray, *, bits: int = 4, group_size: int = 128, scale_dtype: str = "auto",
                 backend: str | None = None, **kw: Any) -> QuantResult:
    """RTN + clip search (the `H is None` fallback)."""
    return quantize_weight(W, None, bits=bits, group_size=group_size, scale_dtype=scale_dtype, backend=backend, **kw)

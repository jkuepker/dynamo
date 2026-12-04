"""MoE expert layout repacking, dequantization & Inkling-2 geometry transforms.

Exact parity with Thinking Machines' Inkling-2-Mini release & intarsiaml Metal contracts:
- `deinterleave_w13`: separates alternating checkpoint rows `gate = 0::2`, `up = 1::2`.
- `moe_repack_rows`: packs rows into warp-step-contiguous order (`rows * lanes == 32`).
- `effective_nvfp4_global_scale`: exact F32 rounding order `(amax * 2688.0) / den / 2688.0`.
- `dequant_nvfp4_expert` / `dequant_mxfp8_expert`: exact reference dequantizers (`1x32` UE8M0!).
- `permute_experts`: mathematically exact offline expert index permutation (hot experts first).
- `repack_relproj` & `pack_sconv_lag_major`: pre-transpose `[16, 1024]->[1024, 16]` & `[dim,1,K]->[K,dim]`.
"""

from __future__ import annotations

import numpy as np

from tools.common.dtypes import (
    MXFP8_GROUP,
    NVFP4_GROUP,
    NVFP4_OUTER_DEN,
    bf16_u16_to_f32,
    dequant_nvfp4,
    fp8_e4m3_to_f32,
    ue8m0_to_f32,
)


def deinterleave_w13(arr: np.ndarray) -> np.ndarray:
    """Reorder `w13` (`[E, 2*I, ...]` or `[2*I, ...]`) from alternating `g,u,g,u` to `[gate; up]`."""
    a = np.asarray(arr)
    if a.ndim == 2:
        if a.shape[0] % 2 != 0:
            raise ValueError(f"Expected even row count in w13, got {a.shape}")
        return np.ascontiguousarray(np.concatenate([a[0::2], a[1::2]], axis=0))
    if a.ndim == 3:
        if a.shape[1] % 2 != 0:
            raise ValueError(f"Expected even row count in w13, got {a.shape}")
        return np.ascontiguousarray(np.concatenate([a[:, 0::2], a[:, 1::2]], axis=1))
    raise ValueError(f"Expected 2D or 3D array for deinterleave_w13, got {a.shape}")


def reinterleave_w13(arr: np.ndarray) -> np.ndarray:
    """Inverse of `deinterleave_w13` for testing and validation."""
    a = np.asarray(arr)
    if a.ndim == 2:
        i = a.shape[0] // 2
        out = np.empty_like(a)
        out[0::2] = a[:i]
        out[1::2] = a[i:]
        return out
    if a.ndim == 3:
        i = a.shape[1] // 2
        out = np.empty_like(a)
        out[:, 0::2] = a[:, :i]
        out[:, 1::2] = a[:, i:]
        return out
    raise ValueError(f"Expected 2D or 3D array for reinterleave_w13, got {a.shape}")


def moe_repack_rows(
    data: np.ndarray,
    rows: int,
    lanes: int,
    chunk: int,
) -> np.ndarray:
    """Repack `[..., N, row_bytes]` into warp-step-contiguous order (`rows * lanes == 32`).

    For Inkling-2 NVFP4 (`D=2304`, `I=1152`):
      - `gate_up` weights (`row_bytes = 1152`): `rows=4, lanes=8, chunk=16`
      - `gate_up` scales  (`row_bytes = 144`):  `rows=4, lanes=8, chunk=2`
      - `down` weights    (`row_bytes = 576`):  `rows=8, lanes=4, chunk=16`
      - `down` scales     (`row_bytes = 72`):   `rows=8, lanes=4, chunk=2`
    """
    if rows * lanes != 32:
        raise ValueError(f"rows * lanes must be 32, got {rows} * {lanes}")
    a = np.ascontiguousarray(data)
    if a.ndim < 2:
        raise ValueError(f"Expected >= 2D array, got {a.shape}")
    row_bytes = a.shape[-1]
    n_rows = a.shape[-2]
    if n_rows % rows != 0:
        raise ValueError(f"n_rows={n_rows} not divisible by rows={rows}")
    if row_bytes % (lanes * chunk) != 0:
        raise ValueError(f"row_bytes={row_bytes} not divisible by lanes*chunk={lanes * chunk}")

    n_iters = row_bytes // (lanes * chunk)
    lead = a.shape[:-2]
    n_blocks = n_rows // rows

    # Original layout: [..., n_blocks, rows (q), n_iters (it), lanes (sub), chunk]
    view = a.reshape(*lead, n_blocks, rows, n_iters, lanes, chunk)
    # Target order per block: iterate by (it, q, sub, chunk) -> matches j // 32 = it, (j%32)/lanes = q, (j%32)%lanes = sub
    repacked = np.transpose(view, (*range(len(lead)), len(lead), len(lead) + 2, len(lead) + 1, len(lead) + 3, len(lead) + 4))
    return np.ascontiguousarray(repacked).reshape(a.shape)


def moe_unpack_rows(
    repacked: np.ndarray,
    rows: int,
    lanes: int,
    chunk: int,
) -> np.ndarray:
    """Inverse of `moe_repack_rows` for verification."""
    if rows * lanes != 32:
        raise ValueError(f"rows * lanes must be 32, got {rows} * {lanes}")
    a = np.ascontiguousarray(repacked)
    row_bytes = a.shape[-1]
    n_rows = a.shape[-2]
    n_iters = row_bytes // (lanes * chunk)
    lead = a.shape[:-2]
    n_blocks = n_rows // rows
    view = a.reshape(*lead, n_blocks, n_iters, rows, lanes, chunk)
    restored = np.transpose(view, (*range(len(lead)), len(lead), len(lead) + 2, len(lead) + 1, len(lead) + 3, len(lead) + 4))
    return np.ascontiguousarray(restored).reshape(a.shape)


def effective_nvfp4_global_scale(amax: np.ndarray, den: float | np.ndarray = NVFP4_OUTER_DEN) -> np.ndarray:
    """Compute exact converter F32 scale: `(amax * 2688.0f) / den / 2688.0f`.

    Preserves the exact 1-ULP rounding path used by Thinking Machines' converter & mlx-serve,
    preventing borderline top-8 expert selection flips.
    """
    a = np.asarray(amax, dtype=np.float32)
    d = np.asarray(den, dtype=np.float32)
    m = np.float32(NVFP4_OUTER_DEN)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Compute scaled numerator in F32, divide by den in F32, then divide by 2688.0 in F32.
        num = (a * m).astype(np.float32)
        q = (num / d).astype(np.float32)
        return (q / m).astype(np.float32)


def dequant_nvfp4_expert(
    w_u8: np.ndarray,
    scale_e4m3: np.ndarray,
    amax: float,
    den: float = NVFP4_OUTER_DEN,
) -> np.ndarray:
    """Dequantize one NVFP4 weight matrix `[N, K//2]` to float32."""
    gs = float(effective_nvfp4_global_scale(np.float32(amax), np.float32(den)))
    return dequant_nvfp4(w_u8, scale_e4m3, gs)


def dequant_mxfp8_expert(w_e4m3: np.ndarray, scale_ue8m0: np.ndarray) -> np.ndarray:
    """Dequantize one MXFP8 weight matrix `[N, K]` (`1x32` UE8M0 scales `[N, K//32]`) to float32."""
    w = fp8_e4m3_to_f32(w_e4m3)
    s = ue8m0_to_f32(scale_ue8m0)
    if w.ndim != 2 or s.shape != (w.shape[0], w.shape[1] // MXFP8_GROUP):
        raise ValueError(f"Expected w [N, K] and 1x32 scale [N, K//32], got {w.shape} and {s.shape}")
    return w * np.repeat(s, MXFP8_GROUP, axis=1)


def align_k_pad(arr: np.ndarray, align_cols: int, pad_byte: int = 0) -> np.ndarray:
    """Pad trailing dimension of a 2D/3D weight/scale array to `align_cols` (e.g. Metal 4 NAX 128B/32-el)."""
    a = np.asarray(arr)
    rem = (-a.shape[-1]) % align_cols
    if rem == 0:
        return np.ascontiguousarray(a)
    pad_spec = [(0, 0)] * (a.ndim - 1) + [(0, rem)]
    return np.ascontiguousarray(np.pad(a, pad_spec, constant_values=pad_byte))


def permute_experts(
    order: np.ndarray,
    gate_weight: np.ndarray,
    gate_bias: np.ndarray,
    w13: np.ndarray,
    s13: np.ndarray,
    w2: np.ndarray,
    s2: np.ndarray,
    w13_amax: np.ndarray | None = None,
    w2_amax: np.ndarray | None = None,
) -> dict[str, np.ndarray | None]:
    """Permute experts offline (e.g. descending activation frequency) while keeping MoE routing identical."""
    idx = np.asarray(order, dtype=np.intp)
    e = idx.shape[0]
    if np.any(np.sort(idx) != np.arange(e)):
        raise ValueError("Expert permutation must be a bijection over 0..E-1")
    return {
        "gate_weight": np.ascontiguousarray(gate_weight[idx]),
        "gate_bias": np.ascontiguousarray(gate_bias[idx]),
        "w13": np.ascontiguousarray(w13[idx]),
        "s13": np.ascontiguousarray(s13[idx]),
        "w2": np.ascontiguousarray(w2[idx]),
        "s2": np.ascontiguousarray(s2[idx]),
        "w13_amax": np.ascontiguousarray(w13_amax[idx]) if w13_amax is not None else None,
        "w2_amax": np.ascontiguousarray(w2_amax[idx]) if w2_amax is not None else None,
    }


def repack_relproj(relproj: np.ndarray, align_d_rel: int = 16) -> np.ndarray:
    """Transpose `rel_logits_proj.proj` `[d_rel=16, rel_extent]` -> `[rel_extent, align_d_rel]` contiguous."""
    a = np.asarray(relproj)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D relproj, got {a.shape}")
    t = np.ascontiguousarray(a.T)
    if align_d_rel > t.shape[1]:
        t = align_k_pad(t, align_d_rel)
    return t


def pack_sconv_lag_major(weight: np.ndarray) -> np.ndarray:
    """Convert `[C, 1, K]` (tap `K-1` = current) causal short-conv static weights into `[K, C]` lag-major (`lag 0` = current)."""
    a = np.asarray(weight)
    if a.ndim == 3 and a.shape[1] == 1:
        a = a[:, 0, :]
    if a.ndim != 2:
        raise ValueError(f"Expected [D, 1, K] or [D, K] sconv weight, got {weight.shape}")
    return np.ascontiguousarray(a[:, ::-1].T)


def prepare_nax_half_expert_inputs(x_bf16_u16: np.ndarray) -> np.ndarray:
    """Convert `[M, K]` bf16 activations to `float16` (for Metal 4 NAX `half x fp4_e2m1` prefill)."""
    xf = bf16_u16_to_f32(x_bf16_u16)
    return xf.astype(np.float16)

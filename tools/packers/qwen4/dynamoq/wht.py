"""DynamoQ WHT-128 incoherence processing + sub-byte packing (spec §1.2, §3.1.4, §3.2).

Everything here is exact, deterministic, NumPy-only offline math (FP64 for the rotation):

  * `splitmix64`            exact SplitMix64 (scalar + vectorised, wraps mod 2**64 with no overflow warnings)
  * `sign_vector`           `sigma_i = splitmix64(seed + i) >> 63 ? -1 : +1`  (`DynamoQMeta.sign_mode == 2`)
  * `fwht_1d`               block-diagonal *unnormalised* Sylvester Hadamard `H_b^(+)` along the last axis, FP64,
                            butterfly strides ascending (1, 2, 4, ...) exactly as the STRICT kernels (§1.3.2)
  * `rotate_weights_wht`    `W'' = W D_sigma H_b^(+) / b`            (offline, FP64)
  * `rotate_acts_wht`       `x~  = H_b^(+) (sigma * x)`               (online in the engine; unnormalised)
  * `pack_i4_lsb` / `pack_i2_lsb` (+ unpack)   LSB-first two's complement, the silicon-verified `int4b/int2b` order
  * `quantize_row_int4`     `DynamoQ_Row_Int4` PLE / embedding row quantiser (`I4_PACKED [R, d/2]` + `F16 [R]`)

Identity used by the whole toolchain (`H_b H_b = b I`):  `W'' x~ = W D H H D x / b = W x`.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB

_U64 = np.uint64
_G = _U64(GAMMA)
_M1 = _U64(SPLITMIX_M1)
_M2 = _U64(SPLITMIX_M2)
_S30, _S27, _S31 = _U64(30), _U64(27), _U64(31)


# ---------------------------------------------------------------------------
# splitmix64 + sign vectors
# ---------------------------------------------------------------------------
def splitmix64(v: int) -> int:
    """Scalar SplitMix64 (identical to `ple_pack.splitmix64`, contract §5.1)."""
    v = (int(v) + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * SPLITMIX_M1) & MASK64
    v = ((v ^ (v >> 27)) * SPLITMIX_M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def splitmix64_np(v: np.ndarray) -> np.ndarray:
    """Vectorised SplitMix64 over a `uint64` array (modular arithmetic, no overflow warnings)."""
    a = np.asarray(v).astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        a = a + _G
        a = (a ^ (a >> _S30)) * _M1
        a = (a ^ (a >> _S27)) * _M2
        a = a ^ (a >> _S31)
    return a


def sign_bits(seed: int, n: int, start: int = 0) -> np.ndarray:
    """Boolean `[n]`: True <=> `sigma_i = -1`, with `i = start .. start+n-1` and `seed + i` wrapped mod 2**64."""
    idx = np.arange(start, start + n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = idx + _U64(int(seed) & MASK64)
    return (splitmix64_np(z) >> _U64(63)).astype(bool)


def sign_vector(seed: int, n: int, dtype: Any = np.float64) -> np.ndarray:
    """`sigma in {+1, -1}^n` for `DynamoQMeta.sign_mode == 2` (`sigma_i = splitmix64(seed + i) >> 63 ? -1 : +1`)."""
    return np.where(sign_bits(seed, n), -1.0, 1.0).astype(dtype)


def derive_seed(base_seed: int, layer: int, group: int) -> int:
    """Deterministic per-(layer, activation-group) sign seed; recorded verbatim in `DynamoQMeta.sign_seed`."""
    return splitmix64(splitmix64((int(base_seed) & MASK64) ^ ((int(layer) & 0xFFFFFFFF) << 32)) ^ (int(group) & MASK64))


# ---------------------------------------------------------------------------
# Walsh-Hadamard (Sylvester) transform
# ---------------------------------------------------------------------------
def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def fwht_1d(x: Any, block: int = 128) -> Any:
    """Unnormalised block-diagonal Sylvester WHT along the last axis (`H_b^(+) x`), FP64 for NumPy input.

    Stage `s = 0 .. log2(b)-1` uses stride `2^s` ascending; each butterfly writes `(lo + hi, lo - hi)` with `lo` the
    lower index (spec §1.3.2), i.e. the same sum tree as the STRICT GPU kernels.  `H_b H_b = b I`, so the inverse is
    `fwht_1d(y, b) / b`.  Accepts NumPy arrays (cast to float64) or `torch.Tensor` (computed in its own dtype).
    """
    if not _is_pow2(block):
        raise ValueError(f"block {block} must be a power of two")
    is_torch = type(x).__module__.startswith("torch")
    if is_torch:
        import torch

        a = x
        stack, cat_shape = torch.stack, tuple(a.shape)
    else:
        a = np.asarray(x, dtype=np.float64)
        stack, cat_shape = np.stack, a.shape
    K = cat_shape[-1]
    if K % block:
        raise ValueError(f"last dim {K} is not a multiple of the WHT block {block}")
    lead = cat_shape[:-1]
    y = a.reshape(*lead, K // block, block)
    h = 1
    while h < block:
        y = y.reshape(*lead, K // block, block // (2 * h), 2, h)
        lo, hi = y[..., 0, :], y[..., 1, :]
        y = stack((lo + hi, lo - hi), -2)
        h *= 2
    return y.reshape(*lead, K)


def ifwht_1d(y: Any, block: int = 128) -> Any:
    """Exact inverse of `fwht_1d`: `H_b^(+) y / b`."""
    return fwht_1d(y, block) / block


def rotate_weights_wht(W: Any, block: int = 128, seed: int = 0) -> np.ndarray:
    """`W'' = W D_sigma H_b^(+) / b` in FP64 (`W [..., N, K]`, `K % block == 0`).  The 1/b is folded here (flag bit1)."""
    W = np.asarray(W, dtype=np.float64)
    sig = sign_vector(seed, W.shape[-1])
    return fwht_1d(W * sig, block) / float(block)


def rotate_acts_wht(x: Any, block: int = 128, seed: int = 0) -> np.ndarray:
    """`x~ = H_b^(+) (sigma * x)` in FP64 (unnormalised: only +/- adds in the engine)."""
    x = np.asarray(x, dtype=np.float64)
    sig = sign_vector(seed, x.shape[-1])
    return fwht_1d(x * sig, block)


def unrotate_weights_wht(Wr: Any, block: int = 128, seed: int = 0) -> np.ndarray:
    """Exact inverse of `rotate_weights_wht` (`W = W'' H_b^(+) D_sigma`, since `H H = b I`)."""
    Wr = np.asarray(Wr, dtype=np.float64)
    return fwht_1d(Wr, block) * sign_vector(seed, Wr.shape[-1])


# ---------------------------------------------------------------------------
# Sub-byte packing (LSB-first two's complement; spec §1.2, `DynamoQMeta.pack_order == 0`)
# ---------------------------------------------------------------------------
def _check_range(q: np.ndarray, lo: int, hi: int, what: str) -> np.ndarray:
    q = np.asarray(q)
    if q.dtype.kind not in "iu":
        raise TypeError(f"{what}: integer input required, got {q.dtype}")
    if q.size and (int(q.min()) < lo or int(q.max()) > hi):
        raise ValueError(f"{what}: values must lie in [{lo}, {hi}], got [{int(q.min())}, {int(q.max())}]")
    return q.astype(np.int16, copy=False)


def pack_i4_lsb(q: np.ndarray) -> np.ndarray:
    """`[..., K]` int in `[-8, 7]` -> `[..., K/2]` uint8; even `k` = low nibble, odd `k` = high nibble."""
    q = _check_range(q, -8, 7, "pack_i4_lsb")
    if q.shape[-1] % 2:
        raise ValueError("pack_i4_lsb: last dim must be even")
    n = (q & 0xF).astype(np.uint8)
    return (n[..., 0::2] | (n[..., 1::2] << 4)).astype(np.uint8)


def unpack_i4_lsb(b: np.ndarray) -> np.ndarray:
    """`[..., K/2]` uint8 -> `[..., K]` int8 (sign-extended two's complement nibbles)."""
    b = np.asarray(b, dtype=np.uint8)
    out = np.empty(b.shape[:-1] + (b.shape[-1] * 2,), dtype=np.int8)
    lo = (b & 0xF).astype(np.int8)
    hi = (b >> 4).astype(np.int8)
    out[..., 0::2] = np.where(lo >= 8, lo - 16, lo)
    out[..., 1::2] = np.where(hi >= 8, hi - 16, hi)
    return out


def pack_i2_lsb(q: np.ndarray) -> np.ndarray:
    """`[..., K]` int in `[-2, 1]` -> `[..., K/4]` uint8; `k % 4 = 0..3` -> bits `[1:0] [3:2] [5:4] [7:6]`."""
    q = _check_range(q, -2, 1, "pack_i2_lsb")
    if q.shape[-1] % 4:
        raise ValueError("pack_i2_lsb: last dim must be a multiple of 4")
    c = (q & 0x3).astype(np.uint8)
    return (c[..., 0::4] | (c[..., 1::4] << 2) | (c[..., 2::4] << 4) | (c[..., 3::4] << 6)).astype(np.uint8)


def unpack_i2_lsb(b: np.ndarray) -> np.ndarray:
    """`[..., K/4]` uint8 -> `[..., K]` int8 (sign-extended two's complement crumbs)."""
    b = np.asarray(b, dtype=np.uint8)
    out = np.empty(b.shape[:-1] + (b.shape[-1] * 4,), dtype=np.int8)
    for j in range(4):
        c = ((b >> (2 * j)) & 0x3).astype(np.int8)
        out[..., j::4] = np.where(c >= 2, c - 4, c)
    return out


# ---------------------------------------------------------------------------
# DynamoQ_Row_Int4 (PLE / embedding tables; no rotation)
# ---------------------------------------------------------------------------
def _bf16_like_to_f32(w: Any) -> np.ndarray:
    """Accepts float32/float64, `uint16` raw BF16 bit patterns, or a `torch.bfloat16` tensor -> float32."""
    if type(w).__module__.startswith("torch"):
        return w.detach().to(dtype=__import__("torch").float32).cpu().numpy()
    a = np.asarray(w)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32, copy=False)


def quantize_row_int4(W_bf16: Any) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT4: `s_r = f16(amax_r / 7)`, `q = clamp(rne(e / s_r), -8, 7)`.

    Returns `(I4_PACKED uint8 [R, d/2], F16 float16 [R])`.  The quantiser divides by the *stored* fp16 scale so the
    kernel's `rA(q * f16(s_r))` is the exact dequantisation of what was chosen.  All-zero rows get `s = 1`.
    """
    w = _bf16_like_to_f32(W_bf16)
    if w.ndim != 2:
        raise ValueError("quantize_row_int4 expects [R, d]")
    if w.shape[1] % 2:
        raise ValueError("row length d must be even")
    if not np.all(np.isfinite(w)):
        raise ValueError("quantize_row_int4: non-finite input")
    amax = np.abs(w).max(axis=1)
    s16 = np.where(amax > 0, amax / np.float32(7.0), np.float32(1.0)).astype(np.float16)
    if not np.all(np.isfinite(s16)) or np.any(s16 == 0):
        raise ValueError("quantize_row_int4: row scale not representable in fp16")
    s32 = s16.astype(np.float32)
    q = np.clip(np.rint(w / s32[:, None]), -8, 7).astype(np.int16)  # np.rint = round-half-to-even
    return pack_i4_lsb(q), s16


def dequantize_row_int4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """`float32 [R, d]` = `q * f16(s_r)` (the kernel rounds this once to BF16)."""
    return unpack_i4_lsb(packed).astype(np.float32) * np.asarray(scales, dtype=np.float16).astype(np.float32)[:, None]


def iter_row_int4_chunks(rows: Any, chunk_rows: int = 65536) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Quantise a `[R, d]` row source (array-like supporting slicing) in `chunk_rows` pieces (bounded RAM)."""
    R = rows.shape[0]
    for a in range(0, R, chunk_rows):
        yield quantize_row_int4(rows[a:a + chunk_rows])


def quantize_row_int8(W_bf16: Any) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 (`Fitq_Int8Row`): `s_r = f16(amax_r / 127)`, `u8 = clamp(rne(e / s_r), -128, 127) + 128`."""
    w = _bf16_like_to_f32(W_bf16)
    if w.ndim != 2:
        raise ValueError("quantize_row_int8 expects [R, d]")
    if not np.all(np.isfinite(w)):
        raise ValueError("quantize_row_int8: non-finite input")
    amax = np.abs(w).max(axis=1)
    s16 = np.where(amax > 0, amax / np.float32(127.0), np.float32(1.0)).astype(np.float16)
    if not np.all(np.isfinite(s16)) or np.any(s16 == 0):
        raise ValueError("quantize_row_int8: row scale not representable in fp16")
    s32 = s16.astype(np.float32)
    q = np.clip(np.rint(w / s32[:, None]), -128, 127).astype(np.int16)
    return (q + 128).astype(np.uint8), s16


def dequantize_row_int8(u8: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """`float32 [R, d]` = `(u8 - 128) * f16(s_r)`."""
    return (np.asarray(u8, dtype=np.int16) - 128).astype(np.float32) * np.asarray(scales, dtype=np.float16).astype(np.float32)[:, None]

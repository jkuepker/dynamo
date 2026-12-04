"""P12: 100% lossless 12-bit storage for bfloat16 weights (`12.016 bpw` typical).

Bit layout specification:
- Weight `[N, K]` (bf16 as uint16, `K % 8 == 0`, `K <= 65536`) is packed into:
  - `codes`: uint8 `[N, 3 * K // 2]`
  - `aux`:   uint32 `[N + 1 + E]`, where `E < 2^24` is total escape count.
- For each row `r`, choose base exponent `b_r in 0..=240` maximizing elements whose bf16 exponent
  `e = (u >> 7) & 0xFF` lies in `[b_r, b_r + 15]` (smallest `b_r` on ties).
- In-window element -> 12 bits packed in low 16 bits (`s<<15 | (e-b_r)<<7 | m`, holes at bits 11..14 = 0).
- Escapes store `0` in-place and append `(col << 16) | bf16_u16` in ascending column order to `aux[N + 1 + ...]`.
- Each 8-element chunk `c` forms 4 pairs `q[0..3]` u32 (`h[2j] | (h[2j+1] << 16)`):
  - `W0 = q0 | ((q3 & 0x000F_000F) << 11)` at row bytes `[8c, 8c + 4)` (plane A)
  - `W1 = q1 | ((q3 & 0x00F0_00F0) << 7)`  at row bytes `[8c + 4, 8c + 8)` (plane A)
  - `W2 = q2 | ((q3 & 0x0700_0700) << 3) | ((q3 & 0x8000_8000) >> 1)` at row bytes `[K + 4c, K + 4c + 4)` (plane B)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class P12Packed:
    """Losslessly packed P12 weight representation."""

    n: int
    k: int
    codes: np.ndarray  # [n, 3*k//2] uint8
    aux: np.ndarray    # [n + 1 + escapes] uint32

    @property
    def escapes(self) -> int:
        return int(self.aux.shape[0] - self.n - 1)

    @property
    def total_bytes(self) -> int:
        return int(self.codes.nbytes + self.aux.nbytes)

    @property
    def bits_per_weight(self) -> float:
        return (self.total_bytes * 8.0) / (self.n * self.k)


def _find_row_bases(exp_field: np.ndarray) -> np.ndarray:
    """Find best 16-exponent base `b_n in 0..=240` per row (smallest on tie)."""
    n, k = exp_field.shape
    # Fast vectorized 2D histogram over [n, 256] exponents.
    hist = np.zeros((n, 256), dtype=np.int32)
    rows = np.repeat(np.arange(n, dtype=np.intp), k)
    np.add.at(hist, (rows, exp_field.ravel()), 1)

    # Prefix sums give exact sliding window counts over [b, b+16) in O(N * 256).
    csum = np.zeros((n, 257), dtype=np.int32)
    np.cumsum(hist, axis=1, out=csum[:, 1:])
    win = csum[:, 16:] - csum[:, :241]  # shape [n, 241] for b = 0..240
    # np.argmax picks the FIRST occurrence on ties -> matches smallest b_r rule.
    return np.argmax(win, axis=1).astype(np.uint32)


def pack_p12(w_u16: np.ndarray, chunk_rows: int = 8192) -> P12Packed:
    """Losslessly pack a row-major `[N, K]` uint16 bfloat16 matrix into `P12Packed` (chunked low-RAM)."""
    w = np.asarray(w_u16, dtype=np.uint16)
    if w.ndim != 2:
        raise ValueError(f"p12: expected 2D array, got {w.shape}")
    n, k = w.shape
    if k == 0 or k % 8 != 0 or k > 65536:
        raise ValueError(f"p12: K={k} must be a positive multiple of 8, <= 65536")

    chunks = k // 8
    codes = np.empty((n, (3 * k) // 2), dtype=np.uint8)
    bases_all = np.empty(n, dtype=np.uint32)
    esc_counts = np.empty(n, dtype=np.uint32)
    esc_entries: list[np.ndarray] = []

    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        nr = r1 - r0
        w32 = w[r0:r1].astype(np.uint32)
        exp_f = (w32 >> np.uint32(7)) & np.uint32(0xFF)
        bases = _find_row_bases(exp_f)  # [nr] u32 in 0..=240
        bases_all[r0:r1] = bases

        in_win = (exp_f >= bases[:, None]) & (exp_f <= (bases[:, None] + np.uint32(15)))
        halves = np.where(
            in_win,
            (w32 & np.uint32(0x807F)) | ((exp_f - bases[:, None]) << np.uint32(7)),
            np.uint32(0),
        )

        esc_rows, esc_cols = np.nonzero(~in_win)
        esc_counts[r0:r1] = np.bincount(esc_rows, minlength=nr).astype(np.uint32)
        if esc_rows.shape[0] > 0:
            esc_entries.append((esc_cols.astype(np.uint32) << np.uint32(16)) | w32[esc_rows, esc_cols])

        h4 = halves.reshape(nr, chunks, 4, 2)
        q = (h4[..., 0] | (h4[..., 1] << np.uint32(16))).astype(np.uint32)
        q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

        w0 = q0 | ((q3 & np.uint32(0x000F_000F)) << np.uint32(11))
        w1 = q1 | ((q3 & np.uint32(0x00F0_00F0)) << np.uint32(7))
        w2 = q2 | ((q3 & np.uint32(0x0700_0700)) << np.uint32(3)) | ((q3 & np.uint32(0x8000_8000)) >> np.uint32(1))

        plane_a = codes[r0:r1, :k].view("<u4").reshape(nr, chunks, 2)
        plane_a[..., 0] = w0
        plane_a[..., 1] = w1
        plane_b = codes[r0:r1, k:].view("<u4").reshape(nr, chunks)
        plane_b[...] = w2

    starts = np.zeros(n + 1, dtype=np.uint32)
    np.cumsum(esc_counts, out=starts[1:])
    num_esc = int(starts[n])
    if num_esc >= (1 << 24):
        raise ValueError(f"p12: {num_esc} escapes exceeds 2^24 - 1 limit")

    aux = np.empty(n + 1 + num_esc, dtype=np.uint32)
    aux[:n] = (starts[:n] << np.uint32(8)) | bases_all
    aux[n] = starts[n] << np.uint32(8)
    if num_esc > 0:
        aux[n + 1 :] = np.concatenate(esc_entries)
    return P12Packed(n=n, k=k, codes=codes, aux=aux)


def unpack_p12(codes: np.ndarray, aux: np.ndarray, n: int, k: int) -> np.ndarray:
    """Bit-exact decode of P12 (`codes`, `aux`) back to `[N, K]` uint16 bfloat16 bits."""
    if k == 0 or k % 8 != 0 or k > 65536:
        raise ValueError(f"p12: invalid K={k}")
    codes_arr = np.asarray(codes, dtype=np.uint8)
    aux_arr = np.asarray(aux, dtype=np.uint32)
    if codes_arr.shape != (n, (3 * k) // 2):
        raise ValueError(f"p12: codes shape {codes_arr.shape} != {(n, (3 * k) // 2)}")
    if aux_arr.ndim != 1 or aux_arr.shape[0] < n + 1:
        raise ValueError(f"p12: aux length {aux_arr.shape} too short for n={n}")
    total_e = int(aux_arr[n] >> np.uint32(8))
    if (aux_arr[n] & np.uint32(0xFF)) != 0 or aux_arr.shape[0] != n + 1 + total_e:
        raise ValueError(f"p12: malformed aux header for n={n}, E={total_e}")

    bases = aux_arr[:n] & np.uint32(0xFF)
    if np.any(bases > 240):
        raise ValueError("p12: base exponent > 240")

    chunks = k // 8
    plane_a = codes_arr[:, :k].view("<u4").reshape(n, chunks, 2)
    w0 = plane_a[..., 0].astype(np.uint32)
    w1 = plane_a[..., 1].astype(np.uint32)
    w2 = codes_arr[:, k:].view("<u4").reshape(n, chunks).astype(np.uint32)

    q0 = w0 & np.uint32(0x87FF_87FF)
    q1 = w1 & np.uint32(0x87FF_87FF)
    q2 = w2 & np.uint32(0x87FF_87FF)
    q3 = (
        ((w0 >> np.uint32(11)) & np.uint32(0x000F_000F))
        | ((w1 >> np.uint32(7)) & np.uint32(0x00F0_00F0))
        | ((w2 >> np.uint32(3)) & np.uint32(0x0700_0700))
        | ((w2 << np.uint32(1)) & np.uint32(0x8000_8000))
    )

    exp_add = bases[:, None] * np.uint32(0x0080_0080)
    out32 = np.empty((n, chunks, 4), dtype=np.uint32)
    out32[..., 0] = q0 + exp_add
    out32[..., 1] = q1 + exp_add
    out32[..., 2] = q2 + exp_add
    out32[..., 3] = q3 + exp_add

    out_u16 = out32.view("<u2").reshape(n, k).copy()

    # Overwrite escapes cleanly using row slice starts.
    starts = (aux_arr[: n + 1] >> np.uint32(8)).astype(np.int64)
    if not np.all(starts[1:] >= starts[:-1]):
        raise ValueError("p12: non-monotonic escape offsets")
    if total_e > 0:
        row_lens = np.diff(starts)
        esc_rows = np.repeat(np.arange(n, dtype=np.intp), row_lens)
        escs = aux_arr[n + 1 :]
        esc_cols = (escs >> np.uint32(16)).astype(np.intp)
        if np.any(esc_cols >= k):
            raise ValueError("p12: escape col out of bounds")
        out_u16[esc_rows, esc_cols] = (escs & np.uint32(0xFFFF)).astype(np.uint16)

    return out_u16

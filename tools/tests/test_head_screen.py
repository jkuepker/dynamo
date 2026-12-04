import unittest
import numpy as np

from tools.common.dtypes import bf16_u16_to_f32, f32_to_bf16_u16, f32_to_fp8_e4m3, fp8_e4m3_to_f32
from tools.packers.inkling2.head_screen import (
    NONFINITE_CNT,
    build_head_screen,
    lo_hi,
    row_norm_f32,
    screen_candidates,
    screened_greedy_argmax,
)


def _scalar_e4m3(x: float) -> int:
    """Port of Rust `f32_to_fp8_e4m3` (dtype.rs:128-156) for cross-validation."""
    if np.isnan(x):
        return 0x7F
    sign = 0x80 if np.signbit(x) else 0
    a = abs(x)
    pos = [0.0] * 127
    for b in range(127):
        e = (b >> 3) & 0xF
        m = b & 7
        pos[b] = (m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
    if a >= pos[126]:
        return sign | 126
    hi = 0
    while pos[hi] < a:
        hi += 1
    if hi == 0:
        return sign
    lo = hi - 1
    dl, dh = a - pos[lo], pos[hi] - a
    if dl < dh:
        pick = lo
    elif dh < dl:
        pick = hi
    elif lo % 2 == 0:
        pick = lo
    else:
        pick = hi
    return sign | pick


class TestHeadScreen(unittest.TestCase):
    def test_fp8_e4m3_vectorized_matches_scalar_reference(self) -> None:
        rng = np.random.default_rng(11)
        xs = np.concatenate([
            rng.normal(0.0, 20.0, size=200).astype(np.float32),
            np.array([0.0, -0.0, 448.0, -448.0, 500.0, -500.0, 2e-3, 1.0 + 1/16, 1.0 + 3/16, np.nan], dtype=np.float32),
        ])
        vec = f32_to_fp8_e4m3(xs)
        for v, x in zip(vec, xs):
            self.assertEqual(int(v), _scalar_e4m3(float(x)), f"Mismatch at x={x}")

    def test_screen_greedy_argmax_exact_parity(self) -> None:
        rng = np.random.default_rng(99)
        v, d = 512, 256
        w_f = rng.normal(0.0, 0.05, size=(v, d)).astype(np.float32)
        # Inject ties & narrow near-ties on rows 10 and 200
        w_f[200] = w_f[10]
        w_u16 = f32_to_bf16_u16(w_f)
        screen = build_head_screen(w_u16)

        w_exact = bf16_u16_to_f32(w_u16)
        qf = fp8_e4m3_to_f32(screen.q_fp8) * np.float32(screen.weight_scale)

        for trial in range(40):
            h_f = rng.normal(0.0, 1.2, size=d).astype(np.float32)
            # Every 10th trial makes row 10 & 200 strongly dominate
            if trial % 10 == 0:
                h_f += 3.0 * w_exact[10]
            h_u16 = f32_to_bf16_u16(h_f)
            h_dec = bf16_u16_to_f32(h_u16)

            tok_screen, cnt = screened_greedy_argmax(h_u16, w_u16, screen, cap=64)
            # Check exact BF16 argmax
            y_ref = w_exact @ h_dec
            tok_ref = int(np.argmax(y_ref))
            self.assertEqual(tok_screen, tok_ref)

            # Verify rigorous bound invariant lo <= y_ref <= hi for every row
            hn = row_norm_f32(h_dec)
            a = qf @ h_dec
            for r in range(v):
                lo_r, hi_r = lo_hi(a[r], hn, screen.beta[r])
                self.assertLessEqual(float(lo_r), float(y_ref[r]))
                self.assertGreaterEqual(float(hi_r), float(y_ref[r]))

        # Non-finite activation triggers fallback cleanly
        nan_a = np.zeros(v, dtype=np.float32)
        nan_a[0] = np.nan
        cand, cnt = screen_candidates(nan_a, np.ones(d, dtype=np.float32), screen.beta)
        self.assertEqual(cnt, NONFINITE_CNT)
        self.assertEqual(cand.size, 0)


if __name__ == "__main__":
    unittest.main()

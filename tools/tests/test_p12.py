import unittest
import numpy as np

from tools.common.dtypes import f32_to_bf16_u16
from tools.packers.inkling2.p12_codec import pack_p12, unpack_p12


class TestP12Codec(unittest.TestCase):
    def test_exhaustive_bf16_special_patterns_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        # Mix normal gaussian, subnormals, +/-0, +/-inf, NaNs, and extreme 8-bit exponent spreads.
        n, k = 32, 64
        specials = np.array(
            [0x0000, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0x7FC0, 0x7FFF, 0xFFFF, 0x3F80, 0xBF80, 0x0080, 0x7F7F],
            dtype=np.uint16,
        )
        w = rng.integers(0, 65536, size=(n, k), dtype=np.uint16)
        w[0, : specials.size] = specials
        # Force all elements in row 1 to exponent 127 (0 escapes).
        w[1] = (rng.integers(0, 2, size=k, dtype=np.uint16) << 15) | (127 << 7) | rng.integers(0, 128, size=k, dtype=np.uint16)
        # Force row 2 to span every exponent across columns (many escapes).
        w[2] = ((np.arange(k, dtype=np.uint16) * 4) << 7) | 0x0015

        packed = pack_p12(w)
        packed_chunked = pack_p12(w, chunk_rows=5)
        np.testing.assert_array_equal(packed.codes, packed_chunked.codes)
        np.testing.assert_array_equal(packed.aux, packed_chunked.aux)
        decoded = unpack_p12(packed.codes, packed.aux, n, k)
        np.testing.assert_array_equal(decoded, w)
        # All elements in row 1 share exp=127, so smallest window [b, b+15] containing 127 is b=112.
        self.assertEqual(int(packed.aux[1] & 0xFF), 112)
        self.assertEqual(int((packed.aux[2] >> 8) - (packed.aux[1] >> 8)), 0)

    def test_tie_picks_smallest_exponent_base(self) -> None:
        # Half of elements at exp=10, half at exp=40 -> max window size tied -> b_r=0 (smallest window [0..15] containing exp=10).
        w = np.empty((1, 16), dtype=np.uint16)
        w[0, :8] = 10 << 7
        w[0, 8:] = 40 << 7
        packed = pack_p12(w)
        self.assertEqual(int(packed.aux[0] & 0xFF), 0)
        np.testing.assert_array_equal(unpack_p12(packed.codes, packed.aux, 1, 16), w)

    def test_inkling_realistic_normal_distribution_rate(self) -> None:
        rng = np.random.default_rng(7)
        wf = rng.normal(0.0, 0.02, size=(64, 2304)).astype(np.float32)
        w_u16 = f32_to_bf16_u16(wf)
        packed = pack_p12(w_u16)
        decoded = unpack_p12(packed.codes, packed.aux, 64, 2304)
        np.testing.assert_array_equal(decoded, w_u16)
        self.assertLess(packed.escapes / w_u16.size, 5e-3)
        self.assertLess(packed.bits_per_weight, 12.1)


if __name__ == "__main__":
    unittest.main()

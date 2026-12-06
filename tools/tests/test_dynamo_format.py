"""`tools/common/dynamo_format.py` vs `include/dynamo/format.hpp` (roadmap §5.8)."""

import ctypes
import hashlib
import json
import re
import struct
import tempfile
import unittest
from pathlib import Path

from tools.common import dynamo_format as df
from tools.packers.inkling2 import pack_weights as pw

HPP = Path(__file__).resolve().parents[2] / "include" / "dynamo" / "format.hpp"


class _CDims(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [(n, ctypes.c_uint32) for n in df._DIMS_FIELDS[:30]] + \
               [(n, ctypes.c_float) for n in df._DIMS_FIELDS[30:]] + [("reserved", ctypes.c_uint32 * 8)]


class _CHeader(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_char * 8), ("format_version", ctypes.c_uint32), ("header_size", ctypes.c_uint32),
        ("weight_tier", ctypes.c_uint8), ("draft_tier", ctypes.c_uint8), ("model_family", ctypes.c_uint16),
        ("flags", ctypes.c_uint32), ("num_tensors", ctypes.c_uint32), ("tensor_desc_size", ctypes.c_uint32),
        ("table_offset", ctypes.c_uint64), ("table_bytes", ctypes.c_uint64),
        ("json_meta_offset", ctypes.c_uint64), ("json_meta_bytes", ctypes.c_uint64),
        ("data_offset", ctypes.c_uint64), ("data_bytes", ctypes.c_uint64), ("total_file_bytes", ctypes.c_uint64),
        ("model_fp_blake3", ctypes.c_uint8 * 32), ("source_sha256", ctypes.c_uint8 * 32),
        ("dims", _CDims),
        ("unwired_data_offset", ctypes.c_uint64), ("unwired_data_bytes", ctypes.c_uint64),
        ("tokenizer_kind", ctypes.c_uint8), ("v2_reserved", ctypes.c_uint8 * 7),
        ("padding", ctypes.c_uint8 * (4096 - 368)),
    ]


class _CDesc(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("name", ctypes.c_char * 128), ("dtype", ctypes.c_uint16), ("quant_kind", ctypes.c_uint16),
        ("ndim", ctypes.c_uint8), ("layout_flags", ctypes.c_uint8), ("group_size", ctypes.c_uint16),
        ("shape", ctypes.c_uint64 * 4), ("data_offset", ctypes.c_uint64), ("byte_length", ctypes.c_uint64),
        ("aux_offset", ctypes.c_uint64), ("aux_bytes", ctypes.c_uint64), ("scalar_scale", ctypes.c_float),
        ("tensor_flags", ctypes.c_uint32), ("checksum_xxh64", ctypes.c_uint64),
        ("reserved", ctypes.c_uint8 * 40),
    ]


def _t(name, data, **kw):
    return df.TensorInput(name=name, dtype=df.DTypeId.U8, quant_kind=df.QuantKind.NONE,
                          shape=(len(data),), data=data, **kw)


class TestSizesAndOffsets(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(struct.calcsize(df.TENSOR_DESC_FMT), 256)
        self.assertEqual(struct.calcsize(df.DIMS_FMT), 192)
        self.assertEqual(struct.calcsize(df.HEADER_PREFIX_FMT) + 192 + struct.calcsize(df.HEADER_V2_FMT)
                         + df.HEADER_V2_PAD_BYTES, 4096)
        self.assertEqual(ctypes.sizeof(_CDims), 192)
        self.assertEqual(ctypes.sizeof(_CHeader), 4096)
        self.assertEqual(ctypes.sizeof(_CDesc), 256)
        self.assertEqual(len(df.DynamoHeader().pack()), 4096)
        self.assertEqual(len(df.DynamoHeader(format_version=2, model_family=2, tokenizer_kind=3).pack()), 4096)
        self.assertEqual(df.HEADER_V1_PAD_BYTES, 3752)
        self.assertEqual(df.HEADER_V2_PAD_BYTES, 3728)

    def test_header_offsets(self):
        exp = {"format_version": 8, "header_size": 12, "weight_tier": 16, "draft_tier": 17, "model_family": 18,
               "flags": 20, "num_tensors": 24, "tensor_desc_size": 28, "table_offset": 32,
               "json_meta_offset": 48, "data_offset": 64, "data_bytes": 72, "total_file_bytes": 80,
               "model_fp_blake3": 88, "source_sha256": 120, "dims": 152, "unwired_data_offset": 344,
               "unwired_data_bytes": 352, "tokenizer_kind": 360, "v2_reserved": 361, "padding": 368}
        for k, v in exp.items():
            self.assertEqual(getattr(_CHeader, k).offset, v, k)
        consts = {"format_version": df.OFF_FORMAT_VERSION, "model_family": df.OFF_MODEL_FAMILY,
                  "dims": df.OFF_DIMS, "unwired_data_offset": df.OFF_UNWIRED_DATA_OFFSET,
                  "unwired_data_bytes": df.OFF_UNWIRED_DATA_BYTES, "tokenizer_kind": df.OFF_TOKENIZER_KIND,
                  "v2_reserved": df.OFF_V2_RESERVED, "padding": df.OFF_PADDING}
        for k, v in consts.items():
            self.assertEqual(exp[k], v, k)

    def test_desc_offsets(self):
        exp = {"dtype": 128, "quant_kind": 130, "ndim": 132, "layout_flags": 133, "group_size": 134,
               "shape": 136, "data_offset": 168, "byte_length": 176, "aux_offset": 184, "aux_bytes": 192,
               "scalar_scale": 200, "tensor_flags": 204, "checksum_xxh64": 208, "reserved": 216}
        for k, v in exp.items():
            self.assertEqual(getattr(_CDesc, k).offset, v, k)

    def test_header_matches_hpp_static_asserts(self):
        """Every `offsetof(...) == N` in format.hpp must equal the ctypes mirror."""
        if not HPP.exists():
            self.skipTest("format.hpp not present")
        text = HPP.read_text()
        pat = re.compile(r"offsetof\((DynamoHeader|DynamoTensorDesc),\s*(\w+)\)\s*==\s*(\d+)")
        found = pat.findall(text)
        self.assertGreater(len(found), 30)
        for cls, field, off in found:
            ctype = _CHeader if cls == "DynamoHeader" else _CDesc
            self.assertEqual(getattr(ctype, field).offset, int(off), f"{cls}.{field}")

    def test_enums_match_hpp(self):
        self.assertEqual(df.QuantKind.FP8_Block128, 11)
        self.assertEqual(df.QuantKind.FP8_Embedding, 12)
        self.assertEqual(df.QuantKind.EXL3_MCG_K3, 10)
        self.assertEqual(df.TensorFlags.UNWIRED, 1)
        self.assertEqual(df.TensorFlags.MTP_MODULE, 2)
        self.assertEqual((df.ModelFamily.INKLING2, df.ModelFamily.QWEN4), (1, 2))
        self.assertEqual(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON, 3)
        if HPP.exists():
            text = HPP.read_text()
            for name in ("FP8_Block128", "FP8_Embedding", "P12_Lossless"):
                m = re.search(name + r"\s*=\s*(\d+)", text)
                self.assertEqual(int(m.group(1)), int(df.QuantKind[name]))

    def test_unpack_via_ctypes(self):
        h = df.DynamoHeader(format_version=2, model_family=2, tokenizer_kind=3, unwired_data_offset=0x4000,
                            unwired_data_bytes=0x8000, weight_tier=5, flags=7)
        c = _CHeader.from_buffer_copy(h.pack())
        self.assertEqual((c.format_version, c.model_family, c.tokenizer_kind), (2, 2, 3))
        self.assertEqual((c.unwired_data_offset, c.unwired_data_bytes), (0x4000, 0x8000))
        d = df.DynamoTensorDesc("x", 1, 12, (3, 4), scalar_scale=0.005126953125, tensor_flags=3).pack()
        cd = _CDesc.from_buffer_copy(d)
        self.assertEqual((cd.tensor_flags, cd.ndim, cd.quant_kind), (3, 2, 12))
        self.assertEqual(cd.scalar_scale, 0.005126953125)


class TestV1Compat(unittest.TestCase):
    def test_v1_zeroes_v2_bytes(self):
        h = df.DynamoHeader(model_family=2, tokenizer_kind=3, unwired_data_offset=99)  # v1: all ignored
        raw = h.pack()
        self.assertEqual(raw[18:20], b"\x00\x00")
        self.assertEqual(raw[344:], b"\x00" * (4096 - 344))
        d = df.DynamoTensorDesc("a", 0, 0, (1,), tensor_flags=3).pack(df.FORMAT_VERSION_V1)
        self.assertEqual(d[204:208], b"\x00" * 4)

    def test_v1_header_matches_pack_weights_bytes(self):
        """Inkling packers keep producing byte-identical v1 bundles."""
        dims = struct.pack(pw._MODEL_DIMS_FMT, *range(1, 31), *([0.5] * 10), *([0] * 8))
        payloads = [(b"\x01" * 300, b"\x02" * 70), (b"\x03" * 5, None), (bytes(range(256)) * 3, b"\x09" * 33)]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            plan = pw.DynamoWriterPlan()
            tens = []
            for i, (d, a) in enumerate(payloads):
                plan.add(f"t{i}", pw.DTypeId.U8, pw.QuantKind.NONE, (len(d),), d, aux=a, scalar_scale=2.5, group_size=16)
                tens.append(df.TensorInput(f"t{i}", df.DTypeId.U8, df.QuantKind.NONE, (len(d),), d, aux=a,
                                           scalar_scale=2.5, group_size=16))
            cfg = {"model_type": "inkling2_loop"}
            orig_dims = pw.build_model_dims_bytes
            pw.build_model_dims_bytes = lambda *a, **k: dims  # isolate the container format from HF config parsing
            try:
                pw.write_dynamo_bundle(td / "old.dynamo", cfg, pw.WeightTier.P12, pw.DraftWeightTier.FP8,
                                       0x21, plan, metadata_json={"k": "v"})
            finally:
                pw.build_model_dims_bytes = orig_dims
            fp = hashlib.sha256(f"inkling2_loop:{int(pw.WeightTier.P12)}:{int(pw.DraftWeightTier.FP8)}:33".encode()).digest()
            src = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).digest()
            df.write_v1_bundle(td / "new.dynamo", tens, weight_tier=1, draft_tier=1, flags=0x21, dims=dims,
                               metadata_json={"k": "v"}, model_fp=fp, source_sha256=src)
            self.assertEqual((td / "old.dynamo").read_bytes(), (td / "new.dynamo").read_bytes())
            h = df.read_bundle_header(td / "new.dynamo")
            self.assertEqual(h.family, df.ModelFamily.INKLING2)
            self.assertEqual(h.unwired_data_bytes, 0)
            self.assertEqual(h.tokenizer_kind, 0)
            self.assertEqual(h.data_offset % df.DYNAMO_PAGE_ALIGN, 0)

    def test_v1_rejects_unwired(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                df.write_v1_bundle(Path(td) / "x.dynamo", [_t("a", b"1", tensor_flags=df.TensorFlags.UNWIRED)])

    def test_bad_magic_and_version(self):
        raw = bytearray(df.DynamoHeader().pack())
        raw[:8] = b"NOTDYNAM"
        with self.assertRaises(ValueError):
            df.DynamoHeader.unpack(bytes(raw))
        raw = bytearray(df.DynamoHeader().pack())
        struct.pack_into("<I", raw, 8, 3)
        with self.assertRaises(ValueError):
            df.DynamoHeader.unpack(bytes(raw))


class TestV2RoundTrip(unittest.TestCase):
    def test_unwired_slab_round_trip(self):
        wired_a, wired_b = b"\xaa" * 1000, b"\xbb" * 17
        ple = bytes(range(256)) * 100  # 25600 B
        tensors = [
            _t("w.a", wired_a, aux=b"\x11" * 40),
            df.TensorInput("ple", df.DTypeId.FP8_E4M3, df.QuantKind.FP8_Embedding, (200, 128), ple,
                           scalar_scale=0.005126953125, tensor_flags=df.TensorFlags.UNWIRED),
            _t("mtp.w", wired_b, tensor_flags=df.TensorFlags.MTP_MODULE),
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "q.dynamo"
            meta = {"schema": "dynamo.bundle/v2"}
            w = df.write_v2_bundle(p, tensors, model_family=df.ModelFamily.QWEN4,
                                   tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN, metadata_json=meta)
            h = df.read_bundle_header(p)
            self.assertEqual(h, w)
            self.assertTrue(h.is_v2)
            self.assertEqual(h.family, df.ModelFamily.QWEN4)
            self.assertEqual(h.tokenizer_kind, df.TokenizerKind.QWEN4_TIKTOKEN)
            self.assertTrue(h.dims.is_zero())
            self.assertEqual(h.data_offset % df.DYNAMO_PAGE_ALIGN, 0)
            self.assertEqual(h.data_bytes % df.DYNAMO_PAGE_ALIGN, 0)
            self.assertEqual(h.unwired_data_offset, h.data_offset + h.data_bytes)  # after wired slab
            self.assertEqual(h.unwired_data_offset % df.DYNAMO_PAGE_ALIGN, 0)
            self.assertEqual(h.unwired_data_bytes % df.DYNAMO_PAGE_ALIGN, 0)
            self.assertEqual(h.total_file_bytes, h.unwired_data_offset + h.unwired_data_bytes)
            self.assertEqual(p.stat().st_size, h.total_file_bytes)
            self.assertEqual(df.read_json_meta(p), meta)

            descs = df.read_tensor_table(p, h)
            self.assertEqual([d.name for d in descs], ["w.a", "ple", "mtp.w"])
            by = {d.name: d for d in descs}
            self.assertEqual(by["ple"].tensor_flags, df.TensorFlags.UNWIRED)
            self.assertEqual(by["ple"].quant_kind, df.QuantKind.FP8_Embedding)
            self.assertEqual(by["ple"].scalar_scale, 0.005126953125)
            self.assertEqual(by["ple"].shape, (200, 128))
            self.assertEqual(by["ple"].data_offset, 0)  # relative to the unwired slab
            self.assertEqual(by["w.a"].data_offset % df.DYNAMO_TENSOR_ALIGN, 0)
            self.assertEqual(by["mtp.w"].tensor_flags, df.TensorFlags.MTP_MODULE)
            self.assertEqual(by["mtp.w"].data_offset % df.DYNAMO_PAGE_ALIGN, 0)
            trunk_end = max(by["w.a"].data_offset + by["w.a"].byte_length,
                            by["w.a"].aux_offset + by["w.a"].aux_bytes)
            self.assertGreaterEqual(by["mtp.w"].data_offset, df.align_up(trunk_end, df.DYNAMO_PAGE_ALIGN))
            self.assertEqual(df.read_tensor_payload(p, h, by["ple"]), ple)
            self.assertEqual(df.read_tensor_payload(p, h, by["w.a"]), wired_a)
            self.assertEqual(df.read_tensor_payload(p, h, by["w.a"], aux=True), b"\x11" * 40)
            self.assertEqual(df.read_tensor_payload(p, h, by["mtp.w"]), wired_b)

    def test_mtp_16k_alignment_keeps_non_mtp_byte_identical(self):
        trunk = [_t("a", b"\x12" * 300), _t("b", b"\x34" * 777, aux=b"\x56" * 33)]
        mtp = [_t("mtp.0", b"\x78" * 500, tensor_flags=df.TensorFlags.MTP_MODULE)]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p_no = td / "no_mtp.dynamo"
            p_yes = td / "with_mtp.dynamo"
            h_no = df.write_v2_bundle(p_no, trunk, model_family=df.ModelFamily.QWEN4,
                                      tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN)
            h_yes = df.write_v2_bundle(p_yes, trunk + mtp, model_family=df.ModelFamily.QWEN4,
                                       tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN)
            descs_no = df.read_tensor_table(p_no, h_no)
            descs_yes = df.read_tensor_table(p_yes, h_yes)
            self.assertEqual(descs_no, descs_yes[:len(trunk)])
            self.assertEqual(descs_yes[-1].data_offset, h_no.data_bytes)
            self.assertEqual(descs_yes[-1].data_offset % df.DYNAMO_PAGE_ALIGN, 0)
            # Every trunk 16 KiB page is byte-identical between --no-mtp and --mtp bundles.
            b_no = p_no.read_bytes()[h_no.data_offset:h_no.data_offset + h_no.data_bytes]
            b_yes = p_yes.read_bytes()[h_yes.data_offset:h_yes.data_offset + h_no.data_bytes]
            self.assertEqual(b_no, b_yes)

    def test_v2_without_unwired(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "n.dynamo"
            df.write_v2_bundle(p, [_t("a", b"zz")], model_family=2, tokenizer_kind=3)
            h = df.read_bundle_header(p)
            self.assertEqual((h.unwired_data_offset, h.unwired_data_bytes), (0, 0))
            self.assertEqual(h.total_file_bytes, h.data_offset + h.data_bytes)

    def test_v2_requires_family_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                df.write_v2_bundle(Path(td) / "x", [_t("a", b"1")], model_family=0, tokenizer_kind=3)
            with self.assertRaises(ValueError):
                df.write_v2_bundle(Path(td) / "x", [_t("a", b"1")], model_family=2, tokenizer_kind=0)

    def test_dims_round_trip(self):
        d = df.DynamoModelDims.from_fields(vocab_size_padded=201024, hidden_size=2304, rms_norm_eps=1e-6,
                                           dspark_tap_visits3=48)
        f = df.DynamoHeader(dims=d).pack()
        got = df.DynamoHeader.unpack(f).dims.fields()
        self.assertEqual(got["vocab_size_padded"], 201024)
        self.assertEqual(got["dspark_tap_visits3"], 48)
        self.assertAlmostEqual(got["rms_norm_eps"], 1e-6, places=12)


if __name__ == "__main__":
    unittest.main()

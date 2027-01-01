"""`tools/common/dynamo_format.py` vs `include/dynamo/format.hpp` (roadmap §5.8)."""

import ctypes
import hashlib
import json
import re
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.common import dynamo_format as df
from tools.packers.inkling2 import pack_weights as pw

HPP = Path(__file__).resolve().parents[2] / "include" / "dynamo" / "format.hpp"
ARMATURE_HPP = Path(__file__).resolve().parents[2] / "third_party" / "armature" / "include" / "armature" / "format.hpp"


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


class _CDynamoQMeta(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint32), ("meta_version", ctypes.c_uint8), ("bits", ctypes.c_uint8),
        ("scale_dtype", ctypes.c_uint8), ("rot_in_log2", ctypes.c_uint8), ("rot_out_log2", ctypes.c_uint8),
        ("sign_mode", ctypes.c_uint8), ("pack_order", ctypes.c_uint8), ("flags", ctypes.c_uint8),
        ("sign_seed", ctypes.c_uint64), ("sign_tensor_index", ctypes.c_uint32),
        ("act_group_id", ctypes.c_uint32), ("calib_dkl", ctypes.c_float), ("reserved", ctypes.c_uint8 * 8),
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
        if not ARMATURE_HPP.exists():
            self.skipTest("third_party/armature not checked out")
        text = ARMATURE_HPP.read_text()  # the byte-frozen structs and their static_asserts live in armature
        pat = re.compile(r"offsetof\((BundleHeader|BundleTensorDesc),\s*(\w+)\)\s*==\s*(\d+)")
        found = pat.findall(text)
        self.assertGreater(len(found), 30)
        for cls, field, off in found:
            ctype = _CHeader if cls == "BundleHeader" else _CDesc
            self.assertEqual(getattr(ctype, field).offset, int(off), f"{cls}.{field}")

    def test_enums_match_hpp(self):
        self.assertEqual(df.QuantKind.FP8_Block128, 11)
        self.assertEqual(df.QuantKind.FP8_Embedding, 12)
        self.assertEqual(df.QuantKind.EXL3_MCG_K3, 10)
        self.assertEqual(df.TensorFlags.UNWIRED, 1)
        self.assertEqual(df.TensorFlags.MTP_MODULE, 2)
        self.assertEqual((df.ModelFamily.INKLING2, df.ModelFamily.QWEN4), (1, 2))
        self.assertEqual(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON, 3)
        self.assertEqual(
            (df.DTypeId.I4_PACKED, df.DTypeId.I2_PACKED, df.DTypeId.SIGN_BITS, df.DTypeId.U4_PACKED),
            (14, 15, 16, 17),
        )
        self.assertEqual(df.TensorLayoutFlags.NAX_NATIVE_PACKED, 1 << 4)
        self.assertEqual(
            (
                df.QuantKind.DYNAMOQ_WHT_INT8,
                df.QuantKind.DYNAMOQ_WHT_INT4,
                df.QuantKind.DYNAMOQ_WHT_INT2,
                df.QuantKind.DYNAMOQ_ROW_INT4,
                df.QuantKind.FITQ_PACKED,
                df.QuantKind.FITQ_PLAIN8,
                df.QuantKind.FITQ_INT8ROW,
            ),
            (13, 14, 15, 16, 17, 18, 19),
        )
        if ARMATURE_HPP.exists():
            text = ARMATURE_HPP.read_text()
            text = text[text.index("enum class DynamoQuantKind"):]
            for name in (
                "FP8_Block128", "FP8_Embedding", "P12_Lossless",
                "DynamoQ_WHT_Int8", "DynamoQ_WHT_Int4", "DynamoQ_WHT_Int2", "DynamoQ_Row_Int4",
                "Fitq_Packed", "Fitq_Plain8", "Fitq_Int8Row",
            ):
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


class TestDynamoQFormat(unittest.TestCase):
    KNOWN_VEC = bytes([
        0x44, 0x51, 0x4D, 0x31,                          # magic 'DQM1' = 0x314D5144
        0x01, 0x04, 0x02, 0x07, 0x00, 0x02, 0x00, 0x07,  # ver=1, bits=4, f16, rin=7, rout=0, sm=2, po=0, flags=7
        0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01,  # sign_seed = 0x0123456789ABCDEF
        0xFF, 0xFF, 0xFF, 0xFF,                          # sign_tensor_index = 0xFFFFFFFF
        0x44, 0x33, 0x22, 0x11,                          # act_group_id = 0x11223344
        0x00, 0x00, 0x00, 0x3E,                          # calib_dkl = 0.125f
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  # reserved[8]
    ])

    def test_pack_unpack_dynamoq_meta(self):
        self.assertEqual(ctypes.sizeof(_CDynamoQMeta), 40)
        self.assertEqual(_CDynamoQMeta.sign_seed.offset, 12)
        self.assertEqual(_CDynamoQMeta.reserved.offset, 32)
        self.assertEqual(df.DYNAMOQ_META_MAGIC, 0x314D5144)
        self.assertEqual(
            (df.DYNAMOQ_FLAG_SYMMETRIC, df.DYNAMOQ_FLAG_WEIGHT_HAS_INV_B, df.DYNAMOQ_FLAG_SHARED_ACT_ROT),
            (1, 2, 4),
        )

        raw = df.pack_dynamoq_meta(
            bits=4,
            scale_dtype=df.DTypeId.F16,
            rot_in_log2=7,
            rot_out_log2=0,
            sign_mode=2,
            pack_order=0,
            flags=df.DYNAMOQ_FLAG_SYMMETRIC | df.DYNAMOQ_FLAG_WEIGHT_HAS_INV_B | df.DYNAMOQ_FLAG_SHARED_ACT_ROT,
            sign_seed=0x0123456789ABCDEF,
            sign_tensor_index=0xFFFFFFFF,
            act_group_id=0x11223344,
            calib_dkl=0.125,
        )
        self.assertEqual(raw, self.KNOWN_VEC)

        c = _CDynamoQMeta.from_buffer_copy(raw)
        self.assertEqual((c.magic, c.meta_version, c.bits, c.scale_dtype), (0x314D5144, 1, 4, 2))
        self.assertEqual((c.rot_in_log2, c.rot_out_log2, c.sign_mode, c.pack_order, c.flags), (7, 0, 2, 0, 7))
        self.assertEqual((c.sign_seed, c.sign_tensor_index, c.act_group_id), (0x0123456789ABCDEF, 0xFFFFFFFF, 0x11223344))
        self.assertEqual(c.calib_dkl, 0.125)

        unpacked = df.unpack_dynamoq_meta(raw)
        self.assertEqual(unpacked["magic"], df.DYNAMOQ_META_MAGIC)
        self.assertEqual(unpacked["meta_version"], 1)
        self.assertEqual(unpacked["bits"], 4)
        self.assertEqual(unpacked["scale_dtype"], df.DTypeId.F16)
        self.assertEqual(unpacked["rot_in_log2"], 7)
        self.assertEqual(unpacked["rot_out_log2"], 0)
        self.assertEqual(unpacked["sign_mode"], 2)
        self.assertEqual(unpacked["pack_order"], 0)
        self.assertEqual(unpacked["flags"], 0x07)
        self.assertEqual(unpacked["sign_seed"], 0x0123456789ABCDEF)
        self.assertEqual(unpacked["sign_tensor_index"], 0xFFFFFFFF)
        self.assertEqual(unpacked["act_group_id"], 0x11223344)
        self.assertEqual(unpacked["calib_dkl"], 0.125)
        self.assertEqual(unpacked["reserved"], b"\x00" * 8)

        with self.assertRaises(ValueError):
            df.unpack_dynamoq_meta(raw[:39])
        bad = bytearray(raw)
        bad[0] ^= 0xFF
        with self.assertRaises(ValueError):
            df.unpack_dynamoq_meta(bytes(bad))
        with self.assertRaises(ValueError):
            df.pack_dynamoq_meta(bits=4, reserved=b"\x00" * 7)

    def test_pack_i4_lsb_ranges_and_order(self):
        # Spec §1.2 silicon-verified example: [-3, 0, 0, 7] -> 0x0D, 0x70
        self.assertEqual(df.pack_i4_lsb(np.array([-3, 0, 0, 7], dtype=np.int8)), b"\x0d\x70")

        # Full signed range [-8..7] in 2D shape [2, 8]
        vals = np.arange(-8, 8, dtype=np.int8).reshape(2, 8)
        raw = df.pack_i4_lsb(vals)
        self.assertEqual(len(raw), 8)
        decoded = []
        for b in raw:
            for slot in (0, 1):
                nib = (b >> (slot * 4)) & 0x0F
                decoded.append(nib - 16 if nib >= 8 else nib)
        self.assertEqual(decoded, list(range(-8, 8)))

        with self.assertRaises(ValueError):
            df.pack_i4_lsb(np.array([-9, 0], dtype=np.int16))
        with self.assertRaises(ValueError):
            df.pack_i4_lsb(np.array([0, 8], dtype=np.int16))
        with self.assertRaises(ValueError):
            df.pack_i4_lsb(np.zeros((2, 3), dtype=np.int8))

    def test_pack_i2_lsb_ranges_and_order(self):
        # Spec §1.2 silicon-verified example: [-1, -1, 1, -1, 0, 0, 0, -2] -> 0xDF, 0x80
        self.assertEqual(df.pack_i2_lsb(np.array([-1, -1, 1, -1, 0, 0, 0, -2], dtype=np.int8)), b"\xdf\x80")

        # Full signed range [-2..1] across slot permutations in 2D shape [4, 4]
        vals = np.array(
            [[-2, -1, 0, 1], [1, 0, -1, -2], [-2, -2, 1, 1], [0, -1, 1, -2]],
            dtype=np.int8,
        )
        raw = df.pack_i2_lsb(vals)
        self.assertEqual(len(raw), 4)
        decoded = []
        for b in raw:
            for slot in range(4):
                crumb = (b >> (slot * 2)) & 0x03
                decoded.append(crumb - 4 if crumb >= 2 else crumb)
        self.assertEqual(decoded, vals.reshape(-1).tolist())

        with self.assertRaises(ValueError):
            df.pack_i2_lsb(np.array([-3, 0, 0, 0], dtype=np.int8))
        with self.assertRaises(ValueError):
            df.pack_i2_lsb(np.array([0, 2, 0, 0], dtype=np.int8))
        with self.assertRaises(ValueError):
            df.pack_i2_lsb(np.zeros((2, 6), dtype=np.int8))

    def test_splitmix64_signs_exact_reference(self):
        mask = 0xFFFFFFFFFFFFFFFF

        def py_splitmix64(x: int) -> int:
            x = (x + 0x9E3779B97F4A7C15) & mask
            z = x
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            return (z ^ (z >> 31)) & mask

        self.assertEqual(df.splitmix64_signs(0, 0).shape, (0,))
        for seed in (0, 1, 0x0123456789ABCDEF, 0xFFFFFFFFFFFFFFFF):
            got = df.splitmix64_signs(seed, 256)
            ref = [-1 if ((py_splitmix64((seed + i) & mask) >> 63) != 0) else 1 for i in range(256)]
            self.assertEqual(got.tolist(), ref)
            self.assertTrue(set(got.tolist()).issubset({-1, 1}))
        with self.assertRaises(ValueError):
            df.splitmix64_signs(0, -1)

    def test_tensor_input_reserved_roundtrip_and_v1_zeros(self):
        with self.assertRaises(ValueError):
            df.DynamoTensorDesc("bad", df.DTypeId.I8, df.QuantKind.DynamoQ_WHT_Int8, (4, 128), reserved=b"\x00" * 39)
        with self.assertRaises(ValueError):
            df.TensorInput("bad", df.DTypeId.I8, df.QuantKind.DynamoQ_WHT_Int8, (4, 128), b"\x00" * 512, reserved=b"\x00" * 41)

        meta_wht4 = df.pack_dynamoq_meta(
            bits=4,
            scale_dtype=df.DTypeId.F16,
            rot_in_log2=7,
            sign_mode=2,
            flags=df.DYNAMOQ_FLAG_SYMMETRIC | df.DYNAMOQ_FLAG_WEIGHT_HAS_INV_B,
            sign_seed=0xCAFEBABE12345678,
            act_group_id=3,
            calib_dkl=0.0025,
        )
        meta_ple = df.pack_dynamoq_meta(
            bits=4,
            scale_dtype=df.DTypeId.F16,
            rot_in_log2=0,
            sign_mode=0,
            flags=df.DYNAMOQ_FLAG_SYMMETRIC,
        )
        w_q = np.arange(-8, 8, dtype=np.int8).reshape(1, 16).repeat(8, axis=1).repeat(4, axis=0)  # [4, 128]
        w_bytes = df.pack_i4_lsb(w_q)
        w_scales = np.ones((4, 1), dtype=np.float16).tobytes()
        ple_bytes = df.pack_i4_lsb(np.zeros((8, 128), dtype=np.int8))
        ple_scales = np.full((8,), 0.25, dtype=np.float16).tobytes()

        # v1 packs 40 zero bytes in reserved[216:256] even if reserved is supplied on the input/desc.
        d_v1 = df.DynamoTensorDesc("a", df.DTypeId.U8, df.QuantKind.NONE, (16,), reserved=meta_wht4)
        self.assertEqual(d_v1.pack(df.FORMAT_VERSION_V1)[216:256], b"\x00" * 40)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            v1_path = td_p / "v1_res.dynamo"
            df.write_v1_bundle(v1_path, [_t("t0", b"\xaa" * 64, reserved=meta_wht4)])
            raw_v1 = v1_path.read_bytes()
            self.assertEqual(raw_v1[4096 + 216:4096 + 256], b"\x00" * 40)

            v2_path = td_p / "v2_dq.dynamo"
            tensors = [
                df.TensorInput(
                    name="blk.0.mlp.experts.0.gate",
                    dtype=df.DTypeId.I4_PACKED,
                    quant_kind=df.QuantKind.DynamoQ_WHT_Int4,
                    shape=(4, 128),
                    data=w_bytes,
                    aux=w_scales,
                    layout_flags=df.TensorLayoutFlags.NAX_NATIVE_PACKED,
                    group_size=128,
                    reserved=meta_wht4,
                ),
                df.TensorInput(
                    name="ple.embed_tokens",
                    dtype=df.DTypeId.I4_PACKED,
                    quant_kind=df.QuantKind.DynamoQ_Row_Int4,
                    shape=(8, 128),
                    data=ple_bytes,
                    aux=ple_scales,
                    tensor_flags=df.TensorFlags.UNWIRED,
                    reserved=meta_ple,
                ),
            ]
            hdr = df.write_v2_bundle(
                v2_path,
                tensors,
                model_family=df.ModelFamily.QWEN4,
                tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN,
                weight_tier=2,
                flags=1 << 4,
                metadata_json={"schema": "dynamo.bundle/v2"},
            )
            descs = df.read_tensor_table(v2_path, hdr)
            by = {d.name: d for d in descs}
            self.assertEqual(by["blk.0.mlp.experts.0.gate"].reserved, meta_wht4)
            self.assertEqual(by["blk.0.mlp.experts.0.gate"].layout_flags, df.TensorLayoutFlags.NAX_NATIVE_PACKED)
            self.assertEqual(df.unpack_dynamoq_meta(by["blk.0.mlp.experts.0.gate"].reserved)["sign_seed"], 0xCAFEBABE12345678)
            self.assertEqual(by["ple.embed_tokens"].reserved, meta_ple)
            self.assertEqual(df.unpack_dynamoq_meta(by["ple.embed_tokens"].reserved)["rot_in_log2"], 0)
            self.assertEqual(df.read_tensor_payload(v2_path, hdr, by["blk.0.mlp.experts.0.gate"]), w_bytes)
            self.assertEqual(df.read_tensor_payload(v2_path, hdr, by["ple.embed_tokens"], aux=True), ple_scales)


if __name__ == "__main__":
    unittest.main()

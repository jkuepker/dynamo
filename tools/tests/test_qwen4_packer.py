"""Qwen4 `.dynamo` v2 packer + tiny fixture synthesis (roadmap §5.8 / M2.1; contract §1.2–§1.4, §5.6, §7.1)."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from tools.common import dynamo_format as df
from tools.common.dtypes import bf16_u16_to_f32, f32_to_bf16_u16
from tools.eval import qwen4_tiny as qt
from tools.packers.qwen4 import pack_qwen4 as pq
from tools.packers.qwen4 import ple_pack

REAL_DIR = Path("/opt/code/dynamo/.worktrees/weights/Qwen4-35B-A3B-FP8")
REAL_INDEX = REAL_DIR / "model.safetensors.index.json"
REAL_SHARDS = REAL_DIR / "model-00001-of-00033.safetensors"
needs_real_index = pytest.mark.skipif(not REAL_INDEX.exists(), reason="Qwen4-35B-A3B-FP8 index not present")
needs_real_shards = pytest.mark.skipif(not REAL_SHARDS.exists(), reason="Qwen4-35B-A3B-FP8 shards not present")


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


HAS_HASHES = _has("xxhash") and _has("blake3")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("qwen4_tiny")
    qt.write_tiny_fixture(d, golden=False)
    return d


@pytest.fixture(scope="module")
def packed(tiny, tmp_path_factory) -> tuple[Path, df.DynamoHeader, dict]:
    out = tmp_path_factory.mktemp("qwen4_pack") / "tiny.dynamo"
    header, rep = pq.pack(tiny, out, checksums=None, fingerprint=None)
    return out, header, rep


def _src(tiny: Path) -> pq.Checkpoint:
    return pq.scan_checkpoint(tiny)


# ---------------------------------------------------------------------------
# Tiny synthesis
# ---------------------------------------------------------------------------
def test_tiny_is_deterministic(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    qt.write_tiny_fixture(a, seed=3, golden=False)
    qt.write_tiny_fixture(b, seed=3, golden=False)
    qt.write_tiny_fixture(c, seed=4, golden=False)
    for f in ("config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
              "model-00002-of-00002.safetensors", "golden/prompts.json"):
        assert _sha(a / f) == _sha(b / f), f
    assert _sha(a / "model-00002-of-00002.safetensors") != _sha(c / "model-00002-of-00002.safetensors")


def test_tiny_layout_matches_contract(tiny):
    ck = _src(tiny)
    tc = ck.text_config
    assert tc["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    assert tc["hc_count"] == 4 and tc["ple_layer_ids"] == [2] and tc["output_gate_type"] == "sigmoid"
    assert "model.language_model.norm.weight" not in ck.tensors
    assert any(n.startswith("model.visual.") for n in ck.tensors)
    for n, t in ck.tensors.items():
        if n.startswith("model.visual."):
            continue
        assert (t.dtype, t.shape) == pq.infer_tensor_spec(n, tc), n
    # files split: PLE shards land in both files; the index total equals the payload bytes
    files = {ck.weight_map[n] for n in ck.tensors if ple_pack.PLE_SHARD_RE.match(n)}
    assert len(files) == 2
    assert ck.total_size == sum(t.nbytes for t in ck.tensors.values())
    # experts: FP8 E4M3 + F32 [N/128, K/128] multiplicative scales; both block axes exercised
    e = ck.tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]
    assert (e.dtype, e.shape) == ("F8_E4M3", (256, 128))
    assert ck.tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"].shape == (2, 1)
    assert ck.tensors["model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv"].shape == (1, 2)
    # shared expert + router + norms BF16
    for n in ("model.language_model.layers.0.mlp.gate.weight", "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
              "model.language_model.layers.3.self_attn.q_norm.weight", "mtp.pre_fc_norm_hidden.weight"):
        assert ck.tensors[n].dtype == "BF16"


def _bf16_vals(t: pq.SrcTensor) -> np.ndarray:
    return bf16_u16_to_f32(np.frombuffer(pq.Payload.of(t).read(), dtype="<u2"))


def test_tiny_norms_are_raw_not_folded(tiny):
    ck = _src(tiny)
    for n in ("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
              "model.language_model.layers.3.self_attn.k_norm.weight",
              "model.language_model.layers.1.ple.norm_key.weight", "mtp.pre_fc_norm_embedding.weight"):
        w = _bf16_vals(ck.tensors[n])
        assert abs(float(w.mean())) < 0.1, n  # zero-centred raw w (`1 + w` convention)
        one_plus = (1.0 + w.astype(np.float64)).astype(np.float32)
        assert np.any(bf16_u16_to_f32(f32_to_bf16_u16(one_plus)) != one_plus), "(1+w) must not be BF16-exact"
    g = _bf16_vals(ck.tensors["model.language_model.layers.0.linear_attn.norm.weight"])
    assert 0.8 < float(g.mean()) < 1.2  # RMSNormGated: plain w


def test_tiny_ple_buffers_and_table(tiny):
    ck = _src(tiny)
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    lp = geom.layer_prefix() + "ple.ple_embedding."
    get = lambda n: np.frombuffer(pq.Payload.of(ck.tensors[lp + n]).read(), dtype="<i8")
    assert ck.tensors[lp + "layer_multipliers"].dtype == "I64"
    ple_pack.assert_ple_buffers(geom, get("layer_multipliers"), get("ngram_heads_offsets"), get("ngram_heads_vocab_sizes"))
    assert list(geom.primes[:4]) == [101, 103, 107, 109]
    raw = pq.Payload.of(ck.tensors[lp + "ngram_embedding.weight_scale"]).read()
    assert ple_pack.decode_weight_scale(raw) == 0.005126953125
    shards = ple_pack.collect_ple_shards(ck.tensors)
    (ss,) = shards.values()
    codes = np.concatenate([np.frombuffer(pq.Payload.of(ck.tensors[n]).read(), dtype=np.uint8) for n in ss.names])
    assert codes.size == geom.table_bytes
    finite = {c for c in range(256) if (c & 0x7F) != 0x7F}
    assert set(np.unique(codes).tolist()) == finite  # all 254 finite E4M3 codes, no NaN
    assert ple_pack.fp8_nan_count(codes) == 0


# ---------------------------------------------------------------------------
# PLE helpers
# ---------------------------------------------------------------------------
def test_ple_shards_sorted_numerically():
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    names = [f"{pre}.shard_{i}.weight" for i in (10, 2, 0, 1, 11, 3, 4, 5, 6, 7, 8, 9)]
    (ss,) = ple_pack.collect_ple_shards(names).values()
    assert ss.names == [f"{pre}.shard_{i}.weight" for i in range(12)]
    assert ss.table_name == pre + ".weight"
    with pytest.raises(ValueError):
        ple_pack.collect_ple_shards(names[:2] + names[3:])  # gap


def test_ple_scale_assertion():
    assert ple_pack.decode_weight_scale(struct.pack("<H", 0x3BA8)) == 0.005126953125
    with pytest.raises(AssertionError):
        ple_pack.decode_weight_scale(struct.pack("<H", 0x3BA9))


def test_35b_ple_constants_from_formulas():
    g = ple_pack.PleGeometry(vocab_size=248320, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=10_000_000,
                             make_divisible_by=512, split_ngram_parts=128, embed_dim=2048, eos_token_id=248044)
    assert g.multipliers == ple_pack.QWEN4_35B_MULTIPLIERS
    assert g.primes == ple_pack.QWEN4_35B_PRIMES and g.offsets == ple_pack.QWEN4_35B_OFFSETS
    assert g.total_rows == 160_003_086 and g.padded_rows == 160_003_584 and g.shard_rows == 1_250_028
    assert g.table_bytes == pq.QWEN4_35B.unwired == 16384 * 1_250_028


# ---------------------------------------------------------------------------
# Pack + round trip
# ---------------------------------------------------------------------------
def test_pack_header_and_slabs(packed):
    path, header, rep = packed
    h = df.read_bundle_header(path)
    assert h.format_version == 2 and h.model_family == df.ModelFamily.QWEN4
    assert h.tokenizer_kind == df.TokenizerKind.QWEN4_TIKTOKEN
    assert h.dims.is_zero()
    assert h.data_offset % df.DYNAMO_PAGE_ALIGN == 0 and h.data_bytes % df.DYNAMO_PAGE_ALIGN == 0
    assert h.unwired_data_offset == h.data_offset + h.data_bytes
    assert h.unwired_data_offset % df.DYNAMO_PAGE_ALIGN == 0 and h.unwired_data_bytes % df.DYNAMO_PAGE_ALIGN == 0
    assert h.total_file_bytes == path.stat().st_size == h.unwired_data_offset + h.unwired_data_bytes
    raw = path.read_bytes()
    assert raw[361:4096] == b"\x00" * (4096 - 361)
    meta = df.read_json_meta(path, h)
    assert meta["schema"] == "dynamo.bundle/v2" and meta["family"] == "qwen4"
    assert meta["family_config_version"] == 1 and meta["tokenizer"]["kind"] == "qwen4_tiktoken"
    assert meta["quant"]["norms"] == "bf16_raw_w" and meta["quant"]["ple_scale"] == 0.005126953125
    assert meta["dims"]["hc_count"] == 4 and meta["ple"]["primes"][0] == 101


def test_pack_roundtrip_every_tensor(tiny, packed):
    path, h, rep = packed
    ck = _src(tiny)
    descs = df.read_tensor_table(path)
    by = {d.name: d for d in descs}
    assert len(by) == len(descs)
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    table_name = geom.layer_prefix() + ple_pack.PLE_TABLE_SUFFIX
    covered: set[str] = set()
    for d in descs:
        assert d.data_offset % 128 == 0 and (d.aux_bytes == 0 or d.aux_offset % 128 == 0)
        slab = h.unwired_data_bytes if d.tensor_flags & df.TensorFlags.UNWIRED else h.data_bytes
        assert d.data_offset + d.byte_length <= slab
        got = df.read_tensor_payload(path, h, d)
        if d.name == table_name:
            assert d.quant_kind == df.QuantKind.FP8_EMBEDDING and d.dtype == df.DTypeId.FP8_E4M3
            assert d.tensor_flags == df.TensorFlags.UNWIRED and d.aux_bytes == 0
            assert d.scalar_scale == np.float32(0.005126953125)
            assert tuple(d.shape) == (geom.padded_rows, geom.head_dim)
            (ss,) = ple_pack.collect_ple_shards(ck.tensors).values()
            assert got == b"".join(pq.Payload.of(ck.tensors[n]).read() for n in ss.names)
            covered.update(ss.names)
            continue
        src = ck.tensors[d.name]
        assert got == pq.Payload.of(src).read(), d.name
        covered.add(d.name)
        is_mtp = d.name.startswith("mtp.")
        assert bool(d.tensor_flags & df.TensorFlags.MTP_MODULE) == is_mtp
        assert not d.tensor_flags & df.TensorFlags.UNWIRED
        if ".mlp.experts." in d.name:
            assert d.quant_kind == df.QuantKind.FP8_BLOCK128 and d.dtype == df.DTypeId.FP8_E4M3 and d.group_size == 128
            sname = d.name[: -len(".weight")] + ".weight_scale_inv"
            assert df.read_tensor_payload(path, h, d, aux=True) == pq.Payload.of(ck.tensors[sname]).read()
            covered.add(sname)
        else:
            assert d.quant_kind == df.QuantKind.NONE and d.aux_bytes == 0
            exp_dt = {"BF16": df.DTypeId.BF16, "I64": df.DTypeId.U64}[src.dtype]
            assert d.dtype == exp_dt and tuple(d.shape) == src.shape
    skipped = {n for n in ck.tensors if n.startswith("model.visual.")}
    assert skipped and not skipped & set(by)
    assert covered | skipped == set(ck.tensors)  # every source tensor accounted for exactly once


def test_norm_weights_verbatim_not_folded(tiny, packed):
    path, h, _ = packed
    ck = _src(tiny)
    descs = {d.name: d for d in df.read_tensor_table(path)}
    n = "model.language_model.layers.3.self_attn.q_norm.weight"
    d = descs[n]
    assert d.dtype == df.DTypeId.BF16 and d.quant_kind == df.QuantKind.NONE
    assert df.read_tensor_payload(path, h, d) == pq.Payload.of(ck.tensors[n]).read()


def test_mtp_tensors_trail_the_wired_slab(packed):
    path, h, rep = packed
    descs = df.read_tensor_table(path)
    mtp = [d for d in descs if d.tensor_flags & df.TensorFlags.MTP_MODULE]
    trunk = [d for d in descs if not d.tensor_flags & (df.TensorFlags.MTP_MODULE | df.TensorFlags.UNWIRED)]
    assert mtp and trunk
    start = min(d.data_offset for d in mtp)
    trunk_end = max(max(d.data_offset + d.byte_length, d.aux_offset + d.aux_bytes) for d in trunk)
    assert start >= trunk_end
    assert start % df.DYNAMO_PAGE_ALIGN == 0
    assert start == df.align_up(trunk_end, df.DYNAMO_PAGE_ALIGN)
    assert (trunk_end % df.DYNAMO_PAGE_ALIGN) != 0  # proves the 16 KiB break actually pads a non-aligned trunk tail
    meta = df.read_json_meta(path)
    assert meta["mtp"]["included"] and meta["mtp"]["wired_offset"] == start == rep["slab_bytes"]["mtp_wired_offset"]
    assert rep["raw_bytes"]["wired_mtp"] == sum(d.byte_length + d.aux_bytes for d in mtp)


def test_no_mtp_trunk_offsets_and_pages_identical_to_mtp(tiny, packed, tmp_path):
    path, h_mtp, _ = packed
    no_path = tmp_path / "nomtp_cmp.dynamo"
    h_no, _ = pq.pack(tiny, no_path, include_mtp=False, checksums=None, fingerprint=None)
    d_mtp = {d.name: d for d in df.read_tensor_table(path, h_mtp) if not (d.tensor_flags & df.TensorFlags.MTP_MODULE)}
    d_no = {d.name: d for d in df.read_tensor_table(no_path, h_no)}
    assert d_mtp == d_no
    raw_mtp = path.read_bytes()[h_mtp.data_offset:h_mtp.data_offset + h_no.data_bytes]
    raw_no = no_path.read_bytes()[h_no.data_offset:h_no.data_offset + h_no.data_bytes]
    assert raw_mtp == raw_no


def test_byte_report_accounts_all_source_bytes(tiny, packed):
    _, _, rep = packed
    ck = _src(tiny)
    rb = rep["raw_bytes"]
    total = sum(t.nbytes for t in ck.tensors.values())
    assert rb["wired_trunk"] + rb["wired_mtp"] + rb["unwired"] + rb["skipped_visual"] == total == ck.total_size
    idx = pq.index_byte_report(tiny)
    for k in ("wired_trunk", "wired_mtp", "unwired", "skipped_visual"):
        assert idx["raw_bytes"][k] == rb[k], k
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    assert rb["unwired"] == geom.table_bytes == rep["slab_bytes"]["unwired_cursor"]


def test_no_mtp(tiny, tmp_path):
    out = tmp_path / "nomtp.dynamo"
    _, rep = pq.pack(tiny, out, include_mtp=False, checksums=None, fingerprint=None)
    descs = df.read_tensor_table(out)
    assert not any(d.tensor_flags & df.TensorFlags.MTP_MODULE for d in descs)
    assert not any(d.name.startswith("mtp.") for d in descs)
    assert rep["raw_bytes"]["wired_mtp"] == 0 and rep["raw_bytes"]["excluded_mtp"] > 0
    assert df.read_json_meta(out)["mtp"]["included"] is False


def test_streaming_writer_byte_identical_to_reference_writer(packed, tmp_path):
    path, h, _ = packed
    descs = df.read_tensor_table(path, h)
    meta = df.read_json_meta(path, h)
    # Rebuild identical TensorInputs (in-memory bytes) and feed the canonical writer.
    tensors = []
    for d in descs:
        aux = df.read_tensor_payload(path, h, d, aux=True) if d.aux_bytes else None
        tensors.append(df.TensorInput(
            name=d.name, dtype=d.dtype, quant_kind=d.quant_kind, shape=tuple(d.shape),
            data=df.read_tensor_payload(path, h, d), aux=aux, layout_flags=d.layout_flags, group_size=d.group_size,
            scalar_scale=d.scalar_scale, tensor_flags=d.tensor_flags, checksum_xxh64=d.checksum_xxh64))
    ref = tmp_path / "ref.dynamo"
    df.write_v2_bundle(ref, tensors, model_family=df.ModelFamily.QWEN4, tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN,
                       metadata_json=meta, model_fp=h.model_fp, source_sha256=h.source_sha256)
    assert _sha(ref) == _sha(path)
    # and the streaming writer itself on in-memory payloads (checksums carried through when hashing is off)
    again = tmp_path / "again.dynamo"
    pq.write_bundle_streaming(again, tensors, metadata_json=meta, source_sha256=h.source_sha256,
                              checksums=False, fingerprint=False)
    a = again.read_bytes()
    b = path.read_bytes()
    assert a[:88] == b[:88] and a[120:] == b[120:]  # identical except model_fp (zeros when fingerprint=False)


@pytest.mark.skipif(not HAS_HASHES, reason="xxhash/blake3 not installed")
def test_checksums_and_model_fp(packed):
    import blake3
    import xxhash

    path, h, _ = packed
    descs = df.read_tensor_table(path, h)
    for d in descs:
        assert d.checksum_xxh64 == xxhash.xxh64(df.read_tensor_payload(path, h, d), seed=0).intdigest(), d.name
    raw = path.read_bytes()
    table = raw[h.table_offset:h.table_offset + h.table_bytes]
    js = raw[h.json_meta_offset:h.json_meta_offset + h.json_meta_bytes]
    assert h.model_fp == blake3.blake3(table + js).digest() != b"\x00" * 32


def test_pack_is_reproducible(tiny, packed, tmp_path):
    path, _, _ = packed
    out = tmp_path / "again.dynamo"
    pq.pack(tiny, out, checksums=None, fingerprint=None)
    assert _sha(out) == _sha(path)


def _copy_fixture(tiny: Path, dst: Path) -> Path:
    shutil.copytree(tiny, dst)
    return dst


def _rewrite_tensor(fx: Path, name: str, mutate) -> None:
    ck = pq.scan_checkpoint(fx)
    t = ck.tensors[name]
    with open(t.path, "r+b") as f:
        f.seek(t.offset)
        buf = bytearray(f.read(t.nbytes))
        mutate(buf)
        f.seek(t.offset)
        f.write(bytes(buf))


def test_fp8_nan_code_rejected(tiny, tmp_path):
    fx = _copy_fixture(tiny, tmp_path / "fx")
    _rewrite_tensor(fx, "model.language_model.layers.2.mlp.experts.5.up_proj.weight", lambda b: b.__setitem__(17, 0x7F))
    with pytest.raises(AssertionError, match="NaN"):
        pq.pack(fx, tmp_path / "x.dynamo", checksums=False, fingerprint=False)
    assert not (tmp_path / "x.dynamo").exists() and not (tmp_path / "x.dynamo.part").exists()


def test_bad_ple_buffer_rejected(tiny, tmp_path):
    fx = _copy_fixture(tiny, tmp_path / "fx")
    _rewrite_tensor(fx, "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                    lambda b: b.__setitem__(0, b[0] ^ 2))
    with pytest.raises(AssertionError, match="layer_multipliers"):
        pq.build_plan(fx)


def test_unclassified_tensor_rejected(tiny, tmp_path):
    fx = _copy_fixture(tiny, tmp_path / "fx")
    extra = {"model.language_model.layers.0.mystery.weight": qt.RawTensor("BF16", (4,), np.zeros(4, np.uint16))}
    qt.write_safetensors(fx / "model-00003-of-00002.safetensors", extra)
    idx = json.loads((fx / "model.safetensors.index.json").read_text())
    idx["weight_map"]["model.language_model.layers.0.mystery.weight"] = "model-00003-of-00002.safetensors"
    (fx / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(AssertionError, match="unclassified"):
        pq.build_plan(fx)


def test_infer_spec_rejects_wrong_layer_kind(tiny):
    tc = _src(tiny).text_config
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.0.self_attn.q_proj.weight", tc)  # layer 0 is GDN
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.3.linear_attn.A_log", tc)
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.0.mlp.experts.8.up_proj.weight", tc)  # E = 8
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.2.ple.key_proj.weight", tc)  # PLE lives on layer 1


def test_cli_dry_run_and_pack(tiny, tmp_path, capsys):
    rj = tmp_path / "rep.json"
    assert pq.main([str(tiny), "--dry-run", "--report-json", str(rj)]) == 0
    assert "wired_trunk" in capsys.readouterr().out and json.loads(rj.read_text())["raw_bytes"]["unwired"] > 0
    assert pq.main([str(tiny), "--index-only"]) == 0
    out = tmp_path / "cli.dynamo"
    assert pq.main([str(tiny), "-o", str(out), "--allow-missing-hashes"]) == 0
    assert df.read_bundle_header(out).format_version == 2


# ---------------------------------------------------------------------------
# Real 35B checkpoint byte budget (skips when the weights are absent, e.g. CI)
# ---------------------------------------------------------------------------
@needs_real_index
def test_real_35b_index_only_byte_budget():
    rep = pq.index_byte_report(REAL_DIR)
    assert rep["raw_bytes"]["wired_trunk"] == 37_870_823_962
    assert rep["raw_bytes"]["wired_mtp"] == 912_139_776
    assert rep["raw_bytes"]["unwired"] == 20_480_458_752
    assert rep["raw_bytes"]["skipped_visual"] == 893_142_496 and rep["visual_count"] == 333
    assert rep["source_total_size"] == 60_156_564_986 and rep["source_keys"] == 64_361
    assert pq.verify_35b_report(rep) == []


@needs_real_shards
def test_real_35b_header_byte_budget_and_layout():
    plan = pq.build_plan(REAL_DIR)
    rep = pq.byte_report(plan)
    assert pq.verify_35b_report(rep) == []
    rb, sb, nt = rep["raw_bytes"], rep["slab_bytes"], rep["tensors"]
    assert (rb["wired_trunk"], rb["wired_mtp"], rb["unwired"]) == (37_870_823_962, 912_139_776, 20_480_458_752)
    assert rb["wired_total"] == 38_782_963_738 and rb["skipped_visual"] == 893_142_496
    assert sb["unwired_slab"] == sb["unwired_cursor"] == 20_480_458_752  # 16384 * 1,250,028: no padding
    assert sb["wired_slab"] % df.DYNAMO_PAGE_ALIGN == 0 and sb["wired_slab"] >= rb["wired_total"]
    assert sb["mtp_wired_offset"] >= sb["trunk_wired_end"]
    assert nt["fp8_block128"] == 31_488 and nt["ple_table"] == 1 and nt["skipped_visual"] == 333
    assert nt["source_keys_mtp"] == 1_565 and nt["source_keys_ple_table"] == 128
    assert nt["source_keys_trunk"] + nt["source_keys_mtp"] + nt["source_keys_ple_table"] + 333 == 64_361
    assert plan.ple_scalar_scale == 0.005126953125
    table = next(p.tensor for p in plan.tensors if p.category == pq.CAT_PLE_TABLE)
    assert tuple(table.shape) == (160_003_584, 128) and table.tensor_flags == df.TensorFlags.UNWIRED
    shard_idx = [int(ple_pack.PLE_SHARD_RE.match(n).group("idx"))
                 for n in next(p.source_names for p in plan.tensors if p.category == pq.CAT_PLE_TABLE)]
    assert shard_idx == list(range(128))
    no_mtp = pq.byte_report(pq.build_plan(plan.checkpoint, include_mtp=False))
    assert no_mtp["raw_bytes"]["wired_mtp"] == 0 and no_mtp["raw_bytes"]["excluded_mtp"] == 912_139_776
    assert no_mtp["raw_bytes"]["wired_trunk"] == 37_870_823_962
    assert pq.verify_35b_report(no_mtp, mtp_included=False) == []


@needs_real_shards
def test_real_35b_ple_buffers_match_formulas():
    ck = pq.scan_checkpoint(REAL_DIR)
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    lp = geom.layer_prefix() + "ple.ple_embedding."
    get = lambda n: np.frombuffer(pq.Payload.of(ck.tensors[lp + n]).read(), dtype="<i8").tolist()
    assert tuple(get("layer_multipliers")) == ple_pack.QWEN4_35B_MULTIPLIERS == geom.multipliers
    assert tuple(get("ngram_heads_vocab_sizes")) == ple_pack.QWEN4_35B_PRIMES == geom.primes
    assert tuple(get("ngram_heads_offsets")) == ple_pack.QWEN4_35B_OFFSETS == geom.offsets
    assert ple_pack.decode_weight_scale(pq.Payload.of(ck.tensors[lp + "ngram_embedding.weight_scale"]).read()) == 0.005126953125

"""`--profile v2 --down-i4-range 4:35` with LDLQ Hessians: solver edge cases, packer wiring, capture shards.

The shared tiny fixture has 4 layers, which never reaches the INT4 range; these tests use a 6-layer one (layers 4, 5
inside `4:35`, layers 0..3 outside).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from tools.common import dynamo_format as df
from tools.eval import qwen4_tiny as qt
from tools.packers.qwen4 import pack_qwen4 as pq
from tools.packers.qwen4.dynamoq import allocate as al
from tools.packers.qwen4.dynamoq import calib_corpus as cc
from tools.packers.qwen4.dynamoq import capture_hessians as ch
from tools.packers.qwen4.dynamoq import gptq_ldlq as gq
from tools.packers.qwen4.dynamoq import pack_dynamoq as pd
from tools.packers.qwen4.dynamoq import wht

LM = pq.LM
RANGE = al.parse_down_i4_range("4:35")
SEED = pd.DEFAULT_BASE_SEED


def _correlated(rng: np.random.Generator, K: int, rank: int, noise: float = 0.02, T: int = 768) -> np.ndarray:
    return rng.standard_normal((T, rank)) @ rng.standard_normal((rank, K)) + noise * rng.standard_normal((T, K))


# --- solver -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(8))
def test_ldlq_strictly_beats_rtn_on_random_correlated_hessians(seed):
    rng = np.random.default_rng(seed)
    K = int(rng.choice([128, 256]))
    W = rng.standard_normal((int(rng.integers(4, 32)), K)) * 10.0 ** rng.uniform(-3, 1)
    X = _correlated(rng, K, int(rng.integers(2, 12)), noise=10.0 ** rng.uniform(-3, -1))
    H = X.T @ X / len(X)
    for bits in (8, 4):  # the two widths of v2
        r = gq.quantize_weight(W, H, bits=bits, backend="numpy")
        rtn = gq.quantize_rtn(W, bits=bits, backend="numpy")
        assert r.h_error < gq.h_error(W, rtn.dequant(), H)
        assert np.isfinite(r.scales).all() and np.isfinite(r.h_error) and r.damp > 0


@pytest.mark.parametrize("kind", ["rank1", "duplicate_columns", "dead_columns", "cond_1e18", "huge", "tiny", "zero"])
def test_rank_deficient_and_ill_conditioned_hessians_stay_finite(kind):
    rng = np.random.default_rng(11)
    K = 128
    X = _correlated(rng, K, 6)
    if kind == "rank1":
        X = _correlated(rng, K, 1, noise=0.0)
    elif kind == "duplicate_columns":
        X[:, K // 2:] = X[:, :K // 2]
    elif kind == "dead_columns":
        X[:, ::7] = 0.0
    elif kind == "cond_1e18":
        X = X * np.logspace(0, -9, K)
    H = X.T @ X / len(X) * {"huge": 1e30, "tiny": 1e-30, "zero": 0.0}.get(kind, 1.0)
    W = rng.standard_normal((8, K))
    for bits in (8, 4):
        r = gq.quantize_weight(W, H, bits=bits, backend="numpy")
        assert np.isfinite(r.scales).all() and np.isfinite(r.dequant()).all() and np.isfinite(r.h_error)
        assert r.q.min() >= gq.QLO[bits] and r.q.max() <= gq.QHI[bits]


@pytest.mark.parametrize("where,value", [((5, 5), np.nan), ((5, 5), np.inf), ((5, 7), np.nan)])
def test_non_finite_hessian_is_rejected_instead_of_zeroing_weights(where, value):
    H = np.eye(128)
    H[where] = H[where[::-1]] = value
    with pytest.raises(ValueError, match="non-finite"):
        gq.quantize_weight(np.ones((2, 128)), H, bits=4, backend="numpy")


def test_hessian_and_factor_shape_mismatch_is_reported():
    W = np.ones((2, 256))
    with pytest.raises(ValueError, match="does not match"):
        gq.quantize_weight(W, np.eye(128), bits=4, backend="numpy")
    with pytest.raises(ValueError, match="does not match"):
        gq.quantize_weight(W, factor=gq.prepare_hessian(np.eye(512)), bits=4, backend="numpy")


# --- packer -----------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def _restore_torch_grad_mode():
    try:
        import torch
    except ImportError:
        yield
        return
    prev = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(prev)


@pytest.fixture(scope="module")
def six_layers(tmp_path_factory) -> Path:
    cfg = qt.make_tiny_config(num_layers=6, mtp=False)
    d = tmp_path_factory.mktemp("tiny6")
    qt.write_checkpoint(d, cfg, qt.make_tiny_tensors(cfg, seed=0))
    return d


def _write_hessians(root: Path, ck_dir: Path, seed: int = 0) -> Path:
    tc = pq.scan_checkpoint(ck_dir).text_config
    D, I, Is = tc["hidden_size"], tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)

    def save(name: str, layer: int, group: str, K: int) -> None:
        acc = ch.HessianAccumulator(K, wht.derive_seed(SEED, layer, al.ACT_GROUP_CODE[group]))
        acc.add(_correlated(rng, K, 4, T=512))
        np.save(root / f"{name}.npy", acc.mean())

    for layer in range(tc["num_hidden_layers"]):
        for group, K in (("gdn_in", D), ("gdn_out", D), ("attn_in", D), ("attn_out", D), ("moe_in", D),
                         ("expert_down", I), ("shared_down", Is)):
            save(f"L{layer}.{group}", layer, group, K)
    save("lm_head", 40, "lm_head", D)
    return root


def _pack(ck_dir: Path, out: Path, **kw):
    kw.setdefault("profile", "v2")
    return pd.pack_dynamoq(ck_dir, out, allow_fp8_source=True, include_mtp=False, checksums=False, fingerprint=False,
                           source_name="qwen4_tiny", backend="numpy", **kw)


def _h_err(bundle: Path, reader: pd.SourceReader, hdir: Path, name: str) -> float:
    role = al.classify(name)
    H = np.load(pd.NpyHessianDir(hdir).path(role))
    W = reader.linear_f32(name).astype(np.float64)
    D = wht.rotate_weights_wht(pd.dequantize_bundle_tensor(bundle, name) - W, 128, pd.seed_for(role, SEED))
    return float(np.sum((D @ H) * D))


def test_v2_range_4_35_ldlq_formats_metadata_and_error(six_layers, tmp_path):
    hdir = _write_hessians(tmp_path / "H", six_layers)
    _, rep = _pack(six_layers, tmp_path / "ldlq.dynamo", down_i4_layers=RANGE, hessians=pd.NpyHessianDir(hdir))
    _, rep_rtn = _pack(six_layers, tmp_path / "rtn.dynamo", down_i4_layers=RANGE)
    assert rep.rtn == 0 and rep.ldlq > 0 and rep_rtn.ldlq == 0 and rep_rtn.rtn == rep.ldlq
    quant = df.read_json_meta(tmp_path / "ldlq.dynamo")["quant"]
    assert quant["profile"] == "v2" and quant["down_i4_layers"] == [4, 35] and quant["lm_head_bits"] == 8
    reader = pd.SourceReader(pq.scan_checkpoint(six_layers), allow_fp8_source=True)
    seen = set()
    for d, m in pd.read_dynamoq_table(tmp_path / "ldlq.dynamo"):
        if m is None or d.quant_kind == pd.QK_ROW_INT4:
            continue
        r = al.classify(d.name)
        if r.role == "routed_down":
            assert m["bits"] == (4 if r.layer >= 4 else 8), d.name
            seen.add(m["bits"])
        elif r.role in ("routed_gate", "routed_up"):
            assert m["bits"] == 4
        else:
            assert m["bits"] == 8
        assert np.isfinite(m["calib_dkl"]) and m["calib_dkl"] > 0, d.name
    assert seen == {4, 8}
    for name in [LM + f"layers.{li}.mlp.experts.1.{p}_proj.weight" for li in (3, 4) for p in ("gate", "up", "down")] + [
            LM + "layers.0.linear_attn.in_proj_qkv.weight", "lm_head.weight"]:
        assert _h_err(tmp_path / "ldlq.dynamo", reader, hdir, name) < _h_err(tmp_path / "rtn.dynamo", reader, hdir, name), name


def test_factor_cache_is_bit_identical_and_factors_once_per_file(six_layers, tmp_path, monkeypatch):
    hdir = _write_hessians(tmp_path / "H", six_layers)

    class Uncached:  # no `path()` -> one Cholesky per tensor
        get = pd.NpyHessianDir(hdir).get

    calls = []
    real = gq.prepare_hessian
    monkeypatch.setattr(gq, "prepare_hessian", lambda H, **kw: (calls.append(1), real(H, **kw))[1])
    _pack(six_layers, tmp_path / "cached.dynamo", hessians=pd.NpyHessianDir(hdir))
    n_cached = len(calls)
    calls.clear()
    _pack(six_layers, tmp_path / "plain.dynamo", hessians=Uncached())
    assert (tmp_path / "cached.dynamo").read_bytes() == (tmp_path / "plain.dynamo").read_bytes()
    assert n_cached <= len(list(hdir.glob("*.npy"))) < len(calls)


def _cli(ck_dir: Path, out: Path, *extra: str) -> int:
    return pd.main([str(ck_dir), str(out), "--profile", "v2", "--down-i4-range", "4:35", "--allow-fp8-source",
                    "--no-mtp", "--backend", "numpy", *extra])


def test_cli_hessians_preflight(six_layers, tmp_path, capsys):
    hdir = _write_hessians(tmp_path / "cap" / "hessians", six_layers)
    out = tmp_path / "x.dynamo"
    for bad in (tmp_path / "typo", tmp_path / "cap"):  # nonexistent, and the capture OUT dir instead of OUT/hessians
        with pytest.raises(SystemExit):
            _cli(six_layers, out, "--hessians", str(bad))
        assert "trunk Hessians missing" in capsys.readouterr().err and not out.exists()
    (hdir / "L5.moe_in.npy").unlink()  # partial capture
    with pytest.raises(SystemExit):
        _cli(six_layers, out, "--hessians", str(hdir))
    assert "L5.moe_in" in capsys.readouterr().err and not out.exists()
    assert _cli(six_layers, out, "--hessians", str(hdir), "--allow-missing-hessians") == 0
    assert " 0 RTN" not in capsys.readouterr().out
    (tmp_path / "cap" / "progress.json").write_text('{"base_seed": 7}')
    with pytest.raises(SystemExit):
        _cli(six_layers, tmp_path / "y.dynamo", "--hessians", str(hdir))
    assert "base_seed" in capsys.readouterr().err


# --- capture --quantize-inline --profile v2 ---------------------------------------------------------------------------
def test_capture_v2_shards_pack_as_v2_and_are_rejected_elsewhere(six_layers, tmp_path):
    pytest.importorskip("torch")
    corpus = cc.build_corpus(tokenizer=cc.ByteTokenizer(eos_id=500), seq_len=32, max_tokens=64, seed=4)
    cap = ch.HessianCapture(six_layers, corpus.tokens.astype(np.int32), tmp_path / "sc", tmp_path / "out",
                            quantize_inline=True, shards_dir=tmp_path / "sh", expert_group=4, allow_fp8_source=True,
                            backend="numpy", corpus_sha256=corpus.sha256(), profile="v2", down_i4_layers=RANGE)
    try:
        cap.run()
    finally:
        cap.close(remove_scratch=True)
    hdir = tmp_path / "out" / "hessians"
    _, rep = _pack(six_layers, tmp_path / "v2.dynamo", down_i4_layers=RANGE, shards_dir=tmp_path / "sh")
    assert rep.rtn == 0 and rep.ldlq > 0
    assert pd.check_hessian_coverage(six_layers, pd.NpyHessianDir(hdir), base_seed=SEED, profile="v2",
                                     down_i4_layers=RANGE) == []
    for d, m in pd.read_dynamoq_table(tmp_path / "v2.dynamo"):
        r = al.classify(d.name)
        if r.role == "routed_down":
            assert m["bits"] == (4 if r.layer >= 4 else 8) and m["calib_dkl"] > 0, d.name
    for kw in ({"profile": "v1"}, {"profile": "q4"}):
        with pytest.raises(ValueError, match="profile"):
            _pack(six_layers, tmp_path / "bad.dynamo", shards_dir=tmp_path / "sh", **kw)


def test_capture_expert_gate_up_scale_dtypes_are_harmonized_with_ldlq(tmp_path):
    """gate and up disagreeing on F16 / BF16 scales must be re-solved against the Hessian, never left to RTN."""
    pytest.importorskip("torch")
    cfg = qt.make_tiny_config(mtp=False)
    T = qt.make_tiny_tensors(cfg, seed=0)
    lm = LM + "layers.0.mlp.experts."
    T[f"{lm}0.gate_proj.weight_scale_inv"].data.fill(10.0)
    T[f"{lm}0.up_proj.weight_scale_inv"].data.fill(1e-7)
    ck_dir = tmp_path / "ck"
    qt.write_checkpoint(ck_dir, cfg, T)
    corpus = cc.build_corpus(tokenizer=cc.ByteTokenizer(eos_id=500), seq_len=32, max_tokens=64, seed=5)
    cap = ch.HessianCapture(ck_dir, corpus.tokens.astype(np.int32), tmp_path / "sc", tmp_path / "out",
                            quantize_inline=True, shards_dir=tmp_path / "sh", expert_group=4, allow_fp8_source=True,
                            backend="numpy", corpus_sha256=corpus.sha256(), profile="v2")
    try:
        cap.run(stop_after_layer=0)
    finally:
        cap.close(remove_scratch=True)
    ts = {t.name: t for t in pd.load_shard(tmp_path / "sh", "L00")}
    gate, up = ts[f"{lm}0.gate_proj.weight"], ts[f"{lm}0.up_proj.weight"]
    assert gate.stats["scale_dtype"] == up.stats["scale_dtype"] == "bf16"
    assert gate.stats["h_error"] is not None and up.stats["h_error"] is not None


def test_calibration_never_falls_back_to_bytes_when_the_model_ships_a_tokenizer(tmp_path, monkeypatch):
    (tmp_path / "tiktoken.model").write_bytes(b"")
    monkeypatch.setitem(sys.modules, "tiktoken", None)  # makes `import tiktoken` raise ImportError
    with pytest.raises(ImportError, match="pip install tokenizers"):
        cc.load_tokenizer(tmp_path, eos_id=248044, vocab_size=248320)

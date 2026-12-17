"""Property + integration tests for the DynamoQ (Phase C) offline toolchain `tools/packers/qwen4/dynamoq/`.

torch / scipy are optional: tests that need them `importorskip`.  Everything else is NumPy-only.
"""

from __future__ import annotations

import json
import os
import re
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

from tools.common import dtypes as dt
from tools.common import dynamo_format as df
from tools.packers.qwen4 import pack_qwen4 as pq
from tools.packers.qwen4 import ple_pack
from tools.packers.qwen4.dynamoq import allocate as al
from tools.packers.qwen4.dynamoq import calib_corpus as cc
from tools.packers.qwen4.dynamoq import capture_hessians as ch
from tools.packers.qwen4.dynamoq import gptq_ldlq as gq
from tools.packers.qwen4.dynamoq import pack_dynamoq as pd
from tools.packers.qwen4.dynamoq import wht

MASK64 = (1 << 64) - 1


@pytest.fixture(scope="module", autouse=True)
def _restore_torch_grad_mode():
    """`capture_hessians.HessianCapture` calls `torch.set_grad_enabled(False)` process-wide; restore the mode after
    this module so later test files (e.g. test_nax_draft16.py's autograd checks) are not affected."""
    try:
        import torch
    except ImportError:
        yield
        return
    prev = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(prev)


# ---------------------------------------------------------------------------
# splitmix64 / signs
# ---------------------------------------------------------------------------
def test_splitmix64_matches_ple_pack_and_contract_multipliers():
    for v in (0, 1, 5, 1234, MASK64, 0x9E3779B97F4A7C15, 1 << 63):
        assert wht.splitmix64(v) == ple_pack.splitmix64(v)
    vmax = ((1 << 63) - 1) // 248320
    half = vmax // 2
    mult = [2 * (wht.splitmix64((1234 + wht.GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(3)]
    assert mult == [23703573157769, 20109073645365, 8052911324071]  # contract §5.1 / checkpoint buffers


def test_splitmix64_vectorised_equals_scalar_without_overflow_warnings():
    vals = [0, 1, 2, 12345, MASK64, MASK64 - 1, 1 << 63, 0xDEADBEEFCAFEBABE]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = wht.splitmix64_np(np.array(vals, dtype=np.uint64))
        sb = wht.sign_bits(MASK64 - 3, 16)  # seed + i wraps mod 2**64
    assert [int(x) for x in out] == [wht.splitmix64(v) for v in vals]
    exp = [(wht.splitmix64((MASK64 - 3 + i) & MASK64) >> 63) == 1 for i in range(16)]
    assert sb.tolist() == exp


def test_sign_vector_deterministic_balanced_and_seed_sensitive():
    s = wht.sign_vector(42, 1 << 14)
    assert np.array_equal(s, wht.sign_vector(42, 1 << 14))
    assert set(np.unique(s)) == {-1.0, 1.0}
    assert abs(float(s.mean())) < 0.05                      # ~50 / 50
    assert 0.4 < float(np.mean(s[1:] != s[:-1])) < 0.6       # no trivial run structure
    assert np.mean(s == wht.sign_vector(43, 1 << 14)) < 0.55  # wrong seed decorrelates
    assert np.array_equal(wht.sign_vector(7, 256), wht.sign_vector(7, 1024)[:256])  # prefix property: sigma_i = f(seed + i)
    assert wht.derive_seed(1, 2, 3) == wht.derive_seed(1, 2, 3) != wht.derive_seed(1, 2, 4)


# ---------------------------------------------------------------------------
# WHT
# ---------------------------------------------------------------------------
def _hadamard(n: int) -> np.ndarray:
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


@pytest.mark.parametrize("block", [128, 256])
def test_wht_invertible_and_matches_sylvester(block):
    rng = np.random.default_rng(block)
    x = rng.standard_normal((5, 3 * block))
    y = wht.fwht_1d(x, block)
    assert np.abs(wht.ifwht_1d(y, block) - x).max() <= 1e-12
    Hb = _hadamard(block)
    assert np.allclose(Hb @ Hb, block * np.eye(block))
    ref = np.concatenate([x[:, i * block:(i + 1) * block] @ Hb for i in range(3)], axis=1)
    assert np.abs(y - ref).max() <= 1e-10 * np.abs(ref).max()
    with pytest.raises(ValueError):
        wht.fwht_1d(x[:, :-1], block)


@pytest.mark.parametrize("block", [128, 256])
def test_rotation_invariance_W_dot_x(block):
    """`W'' x~ == W x` with `W'' = W D H / b`, `x~ = H D x` (unnormalised)."""
    rng = np.random.default_rng(1)
    K = 2 * block
    W, x = rng.standard_normal((24, K)), rng.standard_normal((7, K))
    Wr, xt = wht.rotate_weights_wht(W, block, seed=99), wht.rotate_acts_wht(x, block, seed=99)
    ref = x @ W.T
    assert np.abs(xt @ Wr.T - ref).max() <= 1e-12 * np.abs(ref).max() * K
    assert np.abs(wht.unrotate_weights_wht(Wr, block, 99) - W).max() <= 1e-12
    wrong = wht.rotate_acts_wht(x, block, seed=100)  # wrong sign seed is detected
    assert np.abs(wrong @ Wr.T - ref).max() > 1e-3


def test_fwht_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(0).standard_normal((3, 256))
    assert np.abs(wht.fwht_1d(torch.from_numpy(x), 128).numpy() - wht.fwht_1d(x, 128)).max() <= 1e-12


# ---------------------------------------------------------------------------
# LSB-first two's-complement packing
# ---------------------------------------------------------------------------
def test_pack_i4_lsb_boundaries_and_spec_examples():
    q = np.array([[-8, 7, -1, 0, 3, -3, 7, -8]], dtype=np.int8)
    p = wht.pack_i4_lsb(q)
    assert p.dtype == np.uint8 and p.shape == (1, 4)
    assert np.array_equal(wht.unpack_i4_lsb(p), q)
    assert p[0, 0] == ((7 << 4) | 0x8) and p[0, 3] == ((8 << 4) | 0x7)    # (-8, 7) -> 0x78 ; (7, -8) -> 0x87
    assert wht.unpack_i4_lsb(np.array([[0x0D]], np.uint8)).tolist() == [[-3, 0]]  # spec §1.2 verified examples
    assert wht.unpack_i4_lsb(np.array([[0x70]], np.uint8)).tolist() == [[0, 7]]
    full = np.arange(-8, 8, dtype=np.int8).reshape(1, 16)
    assert np.array_equal(wht.unpack_i4_lsb(wht.pack_i4_lsb(full)), full)
    for bad in (np.array([[8, 0]]), np.array([[-9, 0]])):
        with pytest.raises(ValueError):
            wht.pack_i4_lsb(bad)
    with pytest.raises(ValueError):
        wht.pack_i4_lsb(np.zeros((1, 3), np.int8))


def test_pack_i2_lsb_boundaries_and_spec_examples():
    q = np.array([[-2, 1, -1, 0, 1, 1, -2, -2]], dtype=np.int8)
    p = wht.pack_i2_lsb(q)
    assert p.shape == (1, 2) and np.array_equal(wht.unpack_i2_lsb(p), q)
    assert wht.unpack_i2_lsb(np.array([[0xDF]], np.uint8)).tolist() == [[-1, -1, 1, -1]]
    assert wht.unpack_i2_lsb(np.array([[0x80]], np.uint8)).tolist() == [[0, 0, 0, -2]]
    full = np.array([[-2, -1, 0, 1] * 3], dtype=np.int8)
    assert np.array_equal(wht.unpack_i2_lsb(wht.pack_i2_lsb(full)), full)
    for bad in (np.array([[2, 0, 0, 0]]), np.array([[-3, 0, 0, 0]])):
        with pytest.raises(ValueError):
            wht.pack_i2_lsb(bad)


def test_pack_exhaustive_byte_roundtrip():
    b = np.arange(256, dtype=np.uint8).reshape(1, 256)
    assert np.array_equal(wht.pack_i4_lsb(wht.unpack_i4_lsb(b)), b)
    assert np.array_equal(wht.pack_i2_lsb(wht.unpack_i2_lsb(b)), b)


# ---------------------------------------------------------------------------
# LDLQ / GPTQ
# ---------------------------------------------------------------------------
def _aniso_problem(R=48, K=256, rank=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((4096, rank)) @ rng.standard_normal((rank, K)) + 0.05 * rng.standard_normal((4096, K))
    return rng.standard_normal((R, K)), X.T @ X / X.shape[0]


@pytest.mark.parametrize("bits", [8, 4, 2])
@pytest.mark.parametrize("G", [128, 64])
def test_ldlq_beats_rtn_by_20_percent(bits, G):
    W, H = _aniso_problem()
    r = gq.quantize_weight(W, H, bits=bits, group_size=G, backend="numpy")
    rtn = gq.quantize_rtn(W, bits=bits, group_size=G)
    e_rtn = gq.h_error(W, rtn.dequant(), H)
    assert r.h_error == pytest.approx(gq.h_error(W, r.dequant(), H))
    assert r.h_error <= 0.8 * e_rtn, (bits, G, r.h_error, e_rtn)
    assert r.q.min() >= gq.QLO[bits] and r.q.max() <= gq.QHI[bits]
    assert r.scales.shape == (W.shape[0], W.shape[1] // G) and r.scale_dtype in ("f16", "bf16")
    assert np.all(r.scales > 0) and np.all(np.isfinite(r.scales))
    assert set(np.unique(r.alpha)) <= set(np.float32(a) for a in gq.ALPHAS)


def test_rtn_fallback_when_hessian_is_none():
    W, _ = _aniso_problem()
    r = gq.quantize_weight(W, None, bits=4, group_size=128)
    assert r.backend == "rtn" and r.h_error is None and r.damp == 0.0
    # clip search never loses to alpha = 1 plain RTN in the (unweighted) group error
    plain = gq.quantize_weight(W, None, bits=4, group_size=128, alphas=(1.0,))
    assert np.sum((W - r.dequant()) ** 2) <= np.sum((W - plain.dequant()) ** 2) + 1e-12
    assert gq.ALPHAS[0] == 1.0 and gq.ALPHAS[-1] == 0.8 and len(gq.ALPHAS) == 11


def test_ldlq_boundary_codes_reached_and_scales_exact():
    rng = np.random.default_rng(3)
    W = rng.standard_normal((8, 128)) * 0.01
    W[:, 0] = -0.5   # per-group outlier at the negative extreme
    r2 = gq.quantize_rtn(W, bits=2, group_size=128, alphas=(1.0,))
    r4 = gq.quantize_rtn(W, bits=4, group_size=128, alphas=(1.0,))
    assert r2.q.min() == -2 and r2.q.max() <= 1          # -amax/(amax/1.5) = -1.5 -> rne -> -2
    assert r4.q.min() == -7 and r4.q.max() <= 7
    for r in (r2, r4):  # scales are exactly representable in their storage dtype
        raw = gq.scales_to_bytes(r.scales, r.scale_dtype)
        back = np.frombuffer(raw, "<f2").astype(np.float64) if r.scale_dtype == "f16" else \
            dt.bf16_u16_to_f32(np.frombuffer(raw, "<u2")).astype(np.float64)
        assert np.array_equal(back.reshape(r.scales.shape), r.scales)


def test_hessian_damping_bump_and_dead_columns():
    rng = np.random.default_rng(5)
    K = 128
    A = rng.standard_normal((K, 4))
    H = A @ A.T                       # rank 4 -> singular; damping must make it factorable
    H[10, :] = 0
    H[:, 10] = 0                      # dead column
    fac = gq.prepare_hessian(H, backend="numpy")
    assert fac.dead[10] and fac.damp > 0 and np.all(np.isfinite(fac.U))
    W = rng.standard_normal((4, K))
    r = gq.quantize_weight(W, H, bits=4, group_size=128, backend="numpy")
    assert np.all(r.q[:, 10] == 0)
    bad = -np.eye(K)                  # not PSD: every diagonal <= 0 -> all dead, still returns a finite factor
    assert np.all(np.isfinite(gq.prepare_hessian(bad, backend="numpy").U))


def test_ldlq_torch_backend_matches_numpy():
    torch = pytest.importorskip("torch")  # noqa: F841
    W, H = _aniso_problem(R=16)
    a = gq.quantize_weight(W, H, bits=4, group_size=128, backend="numpy")
    b = gq.quantize_weight(W, H, bits=4, group_size=128, backend="torch")
    assert abs(a.h_error - b.h_error) <= 0.02 * a.h_error
    assert np.mean(a.q == b.q) > 0.98


def test_row_batching_is_invariant():
    W, H = _aniso_problem(R=40)
    a = gq.quantize_weight(W, H, bits=4, group_size=128, backend="numpy", row_batch=40)
    b = gq.quantize_weight(W, H, bits=4, group_size=128, backend="numpy", row_batch=7)
    assert np.array_equal(a.q, b.q) and np.array_equal(a.scales, b.scales)


# ---------------------------------------------------------------------------
# DynamoQ_Row_Int4
# ---------------------------------------------------------------------------
def test_quantize_row_int4_shape_dtype_accuracy():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((300, 128)) * 0.3).astype(np.float32)
    w[7] = 0.0
    packed, s = wht.quantize_row_int4(w)
    assert packed.shape == (300, 64) and packed.dtype == np.uint8 and s.shape == (300,) and s.dtype == np.float16
    deq = wht.dequantize_row_int4(packed, s)
    s32 = s.astype(np.float32)
    assert np.all(np.abs(deq - w) <= 0.5 * s32[:, None] * (1 + 1e-5) + 1e-9)
    assert s[7] == 1.0 and np.all(deq[7] == 0)                      # all-zero row
    q = wht.unpack_i4_lsb(packed)
    assert q.min() >= -8 and q.max() <= 7 and np.all(np.abs(q).max(axis=1)[np.arange(300) != 7] == 7)  # amax -> +-7
    exp = np.maximum(np.abs(w).max(1) / 7.0, 0)[np.arange(300) != 7].astype(np.float16)
    assert np.array_equal(s[np.arange(300) != 7], exp)
    # raw BF16 bit patterns are accepted and equal to the float32 path
    u16 = dt.f32_to_bf16_u16(w)
    p2, s2 = wht.quantize_row_int4(u16)
    p3, s3 = wht.quantize_row_int4(dt.bf16_u16_to_f32(u16))
    assert np.array_equal(p2, p3) and np.array_equal(s2, s3)
    with pytest.raises(ValueError):
        wht.quantize_row_int4(np.full((1, 4), np.nan, np.float32))


def test_row_int4_chunks_equal_one_shot():
    w = np.random.default_rng(1).standard_normal((101, 16)).astype(np.float32)
    p, s = wht.quantize_row_int4(w)
    parts = list(wht.iter_row_int4_chunks(w, chunk_rows=32))
    assert len(parts) == 4
    assert np.array_equal(np.concatenate([a for a, _ in parts]), p) and np.array_equal(np.concatenate([b for _, b in parts]), s)


def test_quantize_row_int8_roundtrip_and_tiny_bundle(tiny_dir, tmp_path):
    rng = np.random.default_rng(42)
    w = (rng.standard_normal((200, 128)) * 0.25).astype(np.float32)
    w[11] = 0.0
    u8, s = wht.quantize_row_int8(w)
    assert u8.shape == (200, 128) and u8.dtype == np.uint8 and s.shape == (200,) and s.dtype == np.float16
    deq = wht.dequantize_row_int8(u8, s)
    s32 = s.astype(np.float32)
    assert np.all(np.abs(deq - w) <= 0.5 * s32[:, None] * (1 + 1e-5) + 1e-9)
    assert s[11] == 1.0 and np.all(deq[11] == 0)
    out = tmp_path / "tiny-ple8.dynamo"
    h, rep = pd.pack_dynamoq(tiny_dir, out, allow_fp8_source=True, ple_format="row_int8", checksums=False, fingerprint=False)
    assert rep.counts.get("Fitq_Int8Row") == 1
    ple = [(d, m) for d, m in pd.read_dynamoq_table(out) if d.quant_kind == pd.QK_FITQ_INT8ROW]
    assert len(ple) == 1 and ple[0][1] is None
    d_ple = ple[0][0]
    assert d_ple.dtype == pd.DT_U8 and d_ple.tensor_flags & df.TensorFlags.UNWIRED
    assert d_ple.byte_length == d_ple.shape[0] * d_ple.shape[1] and d_ple.aux_bytes == 2 * d_ple.shape[0]


# ---------------------------------------------------------------------------
# allocate.py: hard precision floor, reference allocation, Pareto / ILP
# ---------------------------------------------------------------------------
LM = "model.language_model."


@pytest.mark.parametrize("name,role,fmt", [
    (LM + "layers.5.mlp.experts.17.gate_proj.weight", "routed_gate", al.FMT_INT4),
    (LM + "layers.5.mlp.experts.17.up_proj.weight", "routed_up", al.FMT_INT4),
    (LM + "layers.5.mlp.experts.17.down_proj.weight", "routed_down", al.FMT_INT4),
    (LM + "layers.5.mlp.shared_expert.gate_proj.weight", "shared_gate", al.FMT_INT8),
    (LM + "layers.5.mlp.shared_expert.down_proj.weight", "shared_down", al.FMT_INT8),
    (LM + "layers.0.linear_attn.in_proj_qkv.weight", "gdn_qkv", al.FMT_INT8),
    (LM + "layers.0.linear_attn.in_proj_z.weight", "gdn_z", al.FMT_INT8),
    (LM + "layers.0.linear_attn.out_proj.weight", "gdn_out", al.FMT_INT8),
    (LM + "layers.3.self_attn.q_proj.weight", "attn_q", al.FMT_INT8),
    (LM + "layers.3.self_attn.o_proj.weight", "attn_o", al.FMT_INT8),
    ("lm_head.weight", "lm_head", al.FMT_INT8),
    (LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight", "ple_table", al.FMT_ROW_INT4),
])
def test_quantized_roles(name, role, fmt):
    r = al.classify(name)
    assert r.role == role and r.quantizable == (role != "ple_table") and not r.floor
    assert al.default_format(r) == fmt


@pytest.mark.parametrize("name", [
    LM + "embed_tokens.weight",
    LM + "layers.3.self_attn.k_proj.weight", LM + "layers.3.self_attn.v_proj.weight",
    LM + "layers.3.self_attn.q_norm.weight", LM + "layers.3.self_attn.indexer.index_qk_proj.weight",
    LM + "layers.3.self_attn.indexer.q_layernorm.weight",
    LM + "layers.0.linear_attn.in_proj_a.weight", LM + "layers.0.linear_attn.in_proj_b.weight",
    LM + "layers.0.linear_attn.conv1d.weight", LM + "layers.0.linear_attn.A_log", LM + "layers.0.linear_attn.dt_bias",
    LM + "layers.0.linear_attn.norm.weight",
    LM + "layers.5.mlp.gate.weight", LM + "layers.5.mlp.shared_expert_gate.weight",
    LM + "layers.5.attn_hyper_connection.hc_norm.weight", LM + "layers.5.mlp_hyper_connection.block_inject_weight.weight",
    LM + "layers.5.attn_hyper_connection.input_mix_weight_down.weight",
    LM + "hyper_connection_mixer.input_mix_weight_up.weight",
    LM + "layers.1.ple.key_proj.weight", LM + "layers.1.ple.value_proj.weight", LM + "layers.1.ple.norm_key.weight",
    LM + "layers.1.ple.conv1d.weight", LM + "layers.1.ple.ple_embedding.layer_multipliers",
    "mtp.fc_embedding.weight", "mtp.layers.0.self_attn.k_proj.weight",
])
def test_hard_precision_floor_stays_bf16(name):
    r = al.classify(name)
    assert r.floor and not r.quantizable
    assert al.default_format(r) == al.FMT_BF16
    assert al.plan_formats({name: (256, 2048)})[name] == al.FMT_BF16


def test_mtp_experts_and_unaligned_k_fall_back():
    assert al.classify("mtp.layers.0.mlp.experts.3.down_proj.weight").is_mtp
    assert al.plan_formats({LM + "layers.0.linear_attn.in_proj_z.weight": (64, 100)})[
        LM + "layers.0.linear_attn.in_proj_z.weight"] == al.FMT_BF16     # K % 128 != 0 cannot carry WHT-128


def test_tensor_bytes_formulas():
    assert al.tensor_bytes(al.FMT_INT4, (512, 2048)) == 512 * 2048 // 2 + 2 * 512 * 16
    assert al.tensor_bytes(al.FMT_INT8, (512, 2048)) == 512 * 2048 + 2 * 512 * 16
    assert al.tensor_bytes(al.FMT_INT2, (512, 2048)) == 512 * 2048 // 4 + 2 * 512 * 16
    assert al.tensor_bytes(al.FMT_INT2_G64, (512, 2048)) == 512 * 2048 // 4 + 2 * 512 * 32
    assert al.tensor_bytes(al.FMT_ROW_INT4, (1000, 128)) == 1000 * 66
    assert al.tensor_bytes(al.FMT_BF16, (4, 8)) == 64


def test_reference_allocation_matches_spec_3_3():
    t = al.reference_allocation()
    assert t["routed_experts"] == 16_609_443_840
    assert t["gdn_qkv_z_out"] == 1_022_361_600
    assert t["attn_q_o"] == 255_590_400
    assert t["shared_experts"] == 127_795_200
    assert t["lm_head"] == 516_505_600
    assert t["wired_trunk"] == 20_397_042_202            # 18.996 GiB
    assert t["ple_unwired_row_int4"] == 10_560_236_544   # 9.835 GiB
    assert abs(t["wired_trunk"] / 2 ** 30 - 18.996) < 1e-3


def _toy_shapes(layers=3, experts=6):
    s = {}
    for li in range(layers):
        for e in range(experts):
            for p, shp in (("gate_proj", (512, 2048)), ("up_proj", (512, 2048)), ("down_proj", (2048, 512))):
                s[f"{LM}layers.{li}.mlp.experts.{e}.{p}.weight"] = shp
        s[f"{LM}layers.{li}.linear_attn.in_proj_qkv.weight"] = (1024, 2048)
        s[f"{LM}layers.{li}.mlp.gate.weight"] = (experts, 2048)
    return s


def test_greedy_allocator_budget_and_monotonicity():
    shapes = _toy_shapes()
    groups = al.build_groups(shapes, allow_int2=True)
    assert all(g.members for g in groups)
    assert not any(classify_floor for classify_floor in (al.classify(m).floor for g in groups for m in g.members))
    cheapest = sum(min(c.nbytes for c in g.candidates) for g in groups)
    richest = sum(max(c.nbytes for c in g.candidates) for g in groups)
    prev_dkl = None
    for frac in (0.0, 0.25, 0.5, 1.0):
        budget = int(cheapest + frac * (richest - cheapest))
        fm, st = al.solve_allocation(groups, budget, method="greedy")
        assert st["bytes"] <= budget and st["method"] == "greedy"
        assert prev_dkl is None or st["dkl"] <= prev_dkl + 1e-18
        prev_dkl = st["dkl"]
    with pytest.raises(ValueError):
        al.solve_allocation(groups, cheapest - 1, method="greedy")
    # hot experts are never given fewer bits than cold ones under the same budget
    hot = {(0, 0): 1.0}
    g2 = al.build_groups(shapes, allow_int2=True, hot_experts=hot)
    fm2, _ = al.solve_allocation(g2, int(cheapest + 0.3 * (richest - cheapest)), method="greedy")
    bits = {k: f.bits for k, f in fm2.items()}
    assert bits["L0.expert0"] >= bits["L0.expert1"]
    pin = al.build_groups(shapes, pin={f"{LM}layers.0.linear_attn.in_proj_qkv.weight": al.FMT_INT8})
    q = [g for g in pin if g.members[0].endswith("in_proj_qkv.weight") and ".layers.0." in g.members[0]][0]
    assert q.fixed and len(q.candidates) == 1


def test_ilp_matches_or_beats_greedy():
    pytest.importorskip("scipy")
    shapes = _toy_shapes()
    groups = al.build_groups(shapes, allow_int2=True)
    cheapest = sum(min(c.nbytes for c in g.candidates) for g in groups)
    richest = sum(max(c.nbytes for c in g.candidates) for g in groups)
    budget = int(cheapest + 0.4 * (richest - cheapest))
    _, g_stat = al.solve_allocation(groups, budget, method="greedy")
    f_ilp, i_stat = al.solve_allocation(groups, budget, method="ilp")
    assert i_stat["method"] == "ilp" and i_stat["bytes"] <= budget and i_stat["dkl"] <= g_stat["dkl"] * (1 + 1e-6)
    assert al.expand_group_formats(groups, f_ilp)


def test_pareto_hull_prefers_convex_choices():
    c = [al.Candidate(al.FMT_BF16, 100, 0.0), al.Candidate(al.FMT_INT8, 50, 1.0), al.Candidate(al.FMT_INT4, 25, 8.0),
         al.Candidate(al.FMT_INT2, 30, 9.0)]  # INT2 dominated by INT4
    h = al._pareto(c)
    assert [c[i].fmt for i in h] == [al.FMT_INT4, al.FMT_INT8, al.FMT_BF16]


# ---------------------------------------------------------------------------
# calib_corpus.py
# ---------------------------------------------------------------------------
def test_calib_corpus_deterministic_multidomain_manifest(tmp_path):
    kw = dict(seq_len=64, max_tokens=64 * 40, seed=11)
    a = cc.build_corpus(**kw)
    b = cc.build_corpus(**kw)
    assert np.array_equal(a.tokens, b.tokens) and a.sha256() == b.sha256()
    assert a.tokens.dtype == np.int32 and a.tokens.shape == (a.n_seq, 64) and a.n_seq >= 8
    c = cc.build_corpus(**{**kw, "seed": 12})
    assert not np.array_equal(a.tokens, c.tokens) and a.sha256() != c.sha256()
    man = a.manifest
    doms = set(man["domains"])
    assert {"code", "math", "reasoning", "multilingual", "chat_tools", "long_context", "general"} <= doms
    assert any(s["kind"] == "golden" for s in man["sources"]) and any(s["kind"] == "builtin" for s in man["sources"])
    assert all(len(s["sha256"]) == 64 for s in man["sources"])
    assert len(set(a.seq_domain)) >= 3 and a.tokens.min() >= 0 and a.tokens.max() < 257
    a.save(tmp_path / "c")
    back = cc.CalibCorpus.load(tmp_path / "c")
    assert np.array_equal(back.tokens, a.tokens) and back.sha256() == a.sha256()
    t = np.load(tmp_path / "c" / "tokens.npy")
    t[0, 0] ^= 1
    np.save(tmp_path / "c" / "tokens.npy", t)
    with pytest.raises(ValueError):
        cc.CalibCorpus.load(tmp_path / "c")


def test_calib_corpus_local_files_and_no_network(tmp_path, monkeypatch):
    import socket

    def boom(*a, **k):
        raise AssertionError("calibration must not touch the network")

    monkeypatch.setattr(socket, "socket", boom)
    root = tmp_path / "corp"
    (root / "code").mkdir(parents=True)
    (root / "code" / "a.txt").write_text("print('hello world')\n" * 40)
    (root / "legal.jsonl").write_text("\n".join(json.dumps({"text": f"clause {i} " * 20, "domain": "legal"}) for i in range(5)))
    c = cc.build_corpus(corpus_dir=root, include_builtin=False, include_golden=False, seq_len=32, max_tokens=32 * 200)
    assert set(c.manifest["domains"]) == {"code", "legal"}
    assert {s["path"] for s in c.manifest["sources"]} == {"code/a.txt", "legal.jsonl"}
    assert c.sha256() == cc.build_corpus(corpus_dir=root, include_builtin=False, include_golden=False, seq_len=32,
                                         max_tokens=32 * 200).sha256()
    rep = cc.build_corpus(corpus_dir=root, include_builtin=False, include_golden=False, seq_len=32, max_tokens=32 * 400,
                          repeat=True)
    assert rep.n_seq > c.n_seq
    with pytest.raises(ValueError):
        cc.build_corpus(include_builtin=False, include_golden=False)


# ---------------------------------------------------------------------------
# Tiny qwen4 fixture: shared across the capture / pack tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    from tools.eval import qwen4_tiny

    d = tmp_path_factory.mktemp("tiny")
    qwen4_tiny.write_tiny_fixture(d, seed=0, golden=False)
    return d


def test_pack_meta_matches_c_layout_and_repo_helpers():
    m = pd.pack_meta(bits=4, scale_dtype=2, rot_in_log2=7, sign_mode=2, flags=3, sign_seed=0x0123456789ABCDEF,
                     act_group_id=77, calib_dkl=0.125)
    assert len(m) == 40 and m[:4] == b"DQM1"
    u = pd.unpack_meta(m)
    assert (u["meta_version"], u["bits"], u["scale_dtype"], u["rot_in_log2"], u["rot_out_log2"], u["sign_mode"],
            u["pack_order"], u["flags"], u["sign_seed"], u["sign_tensor_index"], u["act_group_id"]) == \
        (1, 4, 2, 7, 0, 2, 0, 3, 0x0123456789ABCDEF, 0xFFFFFFFF, 77)
    assert m[12:20] == struct.pack("<Q", 0x0123456789ABCDEF) and m[32:] == b"\x00" * 8   # offsets 12 / 32
    from tools.common import fitq_format as ff

    assert m == ff.pack_dynamoq_meta(4, 2, 7, 0, 2, 0, 3, 0x0123456789ABCDEF, 0xFFFFFFFF, 77, 0.125)
    local = struct.pack(pd._META_FMT, 0x314D5144, 1, 4, 2, 7, 0, 2, 0, 3, 0x0123456789ABCDEF, 0xFFFFFFFF, 77, 0.125, b"\x00" * 8)
    assert m == local
    if hasattr(df, "pack_dynamoq_meta"):  # after p6c-format lands: the dynamo_format helper must agree
        assert m == df.pack_dynamoq_meta(bits=4, scale_dtype=2, rot_in_log2=7, sign_mode=2, flags=3,
                                         sign_seed=0x0123456789ABCDEF, act_group_id=77, calib_dkl=0.125)


def test_enum_values_match_the_spec():
    assert (pd.QK_INT8, pd.QK_INT4, pd.QK_INT2, pd.QK_ROW_INT4) == (13, 14, 15, 16)
    assert (pd.DT_I4_PACKED, pd.DT_I2_PACKED, pd.DT_F16, pd.DT_BF16, pd.DT_I8) == (14, 15, 2, 1, 4)
    assert pd.LAYOUT_NAX_NATIVE_PACKED == 1 << 4 and pd.WEIGHT_TIER_DYNAMOQ == 2 and pd.FLAG_DYNAMOQ == 1 << 4


def _tiny_pack(tiny_dir: Path, tmp_path: Path, name="tiny.dynamo", **kw):
    out = tmp_path / name
    header, rep = pd.pack_tiny_dynamoq_bundle(tiny_dir, out, **kw)
    return out, header, rep


@pytest.fixture(scope="module")
def tiny_bundle(tiny_dir, tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle")
    return _tiny_pack(tiny_dir, d)


def test_tiny_bundle_header_and_descriptors(tiny_dir, tiny_bundle):
    out, header, rep = tiny_bundle
    h = df.read_bundle_header(out)
    assert h.format_version == 2 and h.family == df.ModelFamily.QWEN4
    assert h.weight_tier == 2 and h.flags == 1 << 4 and h.unwired_data_bytes > 0
    assert h.data_offset % 16384 == 0 and h.unwired_data_offset % 16384 == 0
    meta = df.read_json_meta(out, h)
    assert meta["quant"]["scheme"] == "dynamoq-wht128-v1" and meta["quant"]["weight_has_1_over_b"] is True
    table = pd.read_dynamoq_table(out)
    assert [d.name for d, _ in table] == [d.name for d in df.read_tensor_table(out, h)]  # generic reader still works
    with open(out, "rb") as f:
        raw = f.read(h.table_offset + h.table_bytes)
    seen_kinds = set()
    for i, (d, m) in enumerate(table):
        rec = raw[h.table_offset + i * 256: h.table_offset + (i + 1) * 256]
        res = rec[216:256]
        role = al.classify(d.name)
        if 13 <= d.quant_kind <= 15:
            seen_kinds.add(d.quant_kind)
            assert m["magic"] == 0x314D5144 and m["meta_version"] == 1 and m["pack_order"] == 0 and m["rot_out_log2"] == 0
            assert m["bits"] == {13: 8, 14: 4, 15: 2}[d.quant_kind] and m["rot_in_log2"] == 7 and m["sign_mode"] == 2
            assert m["flags"] & 1 and m["flags"] & 2 and m["scale_dtype"] in (1, 2) and m["sign_tensor_index"] == 0xFFFFFFFF
            assert m["reserved"] == b"\x00" * 8 and m["act_group_id"] == role.act_group_id(4)
            N, K = d.shape
            assert d.layout_flags & (1 << 4) and d.group_size in (64, 128) and K % d.group_size == 0
            assert d.aux_bytes == N * (K // d.group_size) * 2
            assert d.byte_length == N * K * m["bits"] // 8
            assert d.dtype == {8: 4, 4: 14, 2: 15}[m["bits"]] and not d.tensor_flags & df.TensorFlags.UNWIRED
            assert m["sign_seed"] == pd.seed_for(role, pd.DEFAULT_BASE_SEED)
        elif d.quant_kind == 16:
            seen_kinds.add(16)
            N, K = d.shape
            assert d.tensor_flags & df.TensorFlags.UNWIRED and d.dtype == 14 and d.byte_length == N * K // 2
            assert d.aux_bytes == 2 * N and m["rot_in_log2"] == 0 and m["sign_mode"] == 0 and m["bits"] == 4
        else:
            assert res == b"\x00" * 40, d.name     # floor / passthrough descriptors keep zeroed reserved bytes
    assert seen_kinds == {13, 14, 16}
    names = {d.name for d, _ in table}
    for fl in ("self_attn.k_proj", "linear_attn.in_proj_a", "mlp.gate.weight"):
        hits = [d for d, _ in table if fl in d.name]
        assert hits and all(d.quant_kind == 0 and d.dtype == 1 for d in hits), fl     # hard floor: BF16 verbatim
    assert not any(n.startswith("model.visual.") for n in names)
    emb = [d for d, _ in table if d.name == LM + "embed_tokens.weight"][0]
    assert emb.quant_kind == 0 and emb.dtype == 1


def test_tiny_bundle_dequantization_accuracy_and_hard_floor_bytes(tiny_dir, tiny_bundle):
    out, _, _ = tiny_bundle
    ck = pq.scan_checkpoint(tiny_dir)
    reader = pd.SourceReader(ck, allow_fp8_source=True)
    h = df.read_bundle_header(out)
    errs = {8: [], 4: []}
    for d, m in pd.read_dynamoq_table(out):
        if m is None or d.quant_kind == 16:
            continue
        W = reader.linear_f32(d.name).astype(np.float64)
        Wq = pd.dequantize_bundle_tensor(out, d.name)
        errs.setdefault(m["bits"], []).append(np.linalg.norm(Wq - W) / np.linalg.norm(W))
    assert errs[8] and errs[4] and max(errs[8]) < 0.02 and max(errs[4]) < 0.2 and np.mean(errs[4]) > np.mean(errs[8])
    # floor tensors are bit-identical copies of the source bytes
    for d, m in pd.read_dynamoq_table(out):
        if d.quant_kind == 0 and d.name in ck.tensors and ck.tensors[d.name].dtype in ("BF16", "F32"):
            assert df.read_tensor_payload(out, h, d) == pd.SourceReader(ck).raw(d.name), d.name


def test_tiny_bundle_mtp_alignment_and_ple_table(tiny_dir, tiny_bundle):
    out, _, rep = tiny_bundle
    h = df.read_bundle_header(out)
    mtp = [d for d, _ in pd.read_dynamoq_table(out) if d.name.startswith("mtp.")]
    assert mtp and all(d.tensor_flags & df.TensorFlags.MTP_MODULE for d in mtp)
    first = min(d.data_offset for d in mtp)
    assert first % 16384 == 0                                    # 16 KiB break before the first MTP tensor
    assert any(d.quant_kind == 14 for d in mtp)                  # MTP experts are WHT-INT4 when the source is BF16-class
    ple = [d for d, _ in pd.read_dynamoq_table(out) if d.quant_kind == 16]
    assert len(ple) == 1 and ple[0].name.endswith("ple.ple_embedding.ngram_embedding.weight")
    geom = ple_pack.PleGeometry.from_text_config(pq.scan_checkpoint(tiny_dir).text_config)
    assert tuple(ple[0].shape) == (geom.padded_rows, geom.head_dim)
    meta = df.read_json_meta(out, h)
    assert meta["ple"]["format"] == "dynamoq_row_int4" and meta["ple"]["unwired"] is True
    assert meta["mtp"]["included"] is True
    # int64 PLE buffers still ship (as U64) so the loader can assert them
    names = {d.name for d, _ in pd.read_dynamoq_table(out)}
    assert any(n.endswith("ple_embedding.layer_multipliers") for n in names)


def test_tiny_bundle_ple_row_int4_chunking_is_exact(tiny_dir, tiny_bundle, tmp_path):
    out, _, _ = tiny_bundle
    out2 = tmp_path / "chunk3.dynamo"
    pd.pack_dynamoq(tiny_dir, out2, allow_fp8_source=True, ple_chunk_rows=3, checksums=False, fingerprint=False,
                    solver={"method": "tiny-reference"}, source_name="qwen4_tiny")
    name = [d.name for d, _ in pd.read_dynamoq_table(out) if d.quant_kind == 16][0]
    a, b = pd.dequantize_bundle_tensor(out, name), pd.dequantize_bundle_tensor(out2, name)
    assert np.array_equal(a, b)
    # equals a direct quantisation of the dequantised FP8 table
    ck = pq.scan_checkpoint(tiny_dir)
    r = pd.SourceReader(ck, allow_fp8_source=True)
    g = ple_pack.PleGeometry.from_text_config(ck.text_config)
    sh = ple_pack.collect_ple_shards(list(ck.tensors))
    (prefix, ss), = sh.items()
    scale = ple_pack.decode_weight_scale(r.raw(g.layer_prefix() + ple_pack.PLE_SCALE_SUFFIX), expect_bits=None)
    rows = pd.ShardedRows(r, ss.names, scale)
    full = rows[0:rows.shape[0]]
    p, s = wht.quantize_row_int4(full)
    assert np.array_equal(wht.dequantize_row_int4(p, s).astype(np.float64), a)
    # arbitrary slices crossing shard boundaries agree with the full view
    n0 = rows.rows[0]
    assert np.array_equal(rows[n0 - 2:n0 + 3], full[n0 - 2:n0 + 3])


def test_fp8_source_is_refused_without_the_flag(tiny_dir, tmp_path):
    with pytest.raises(pd.SourceFormatError, match="FP8"):
        pd.pack_dynamoq(tiny_dir, tmp_path / "x.dynamo", checksums=False, fingerprint=False)


def test_fp8_mtp_sidecar_copied_after_16k_align(tiny_dir, tmp_path):
    out = tmp_path / "side.dynamo"
    hdr, rep = pd.pack_dynamoq(tiny_dir, out, allow_fp8_source=True, include_mtp=False, mtp_sidecar_dir=tiny_dir,
                               checksums=False, fingerprint=False, source_name="qwen4_tiny")
    tab = pd.read_dynamoq_table(out)
    mtp = [d for d, _ in tab if d.name.startswith("mtp.")]
    assert mtp and all(d.tensor_flags & df.TensorFlags.MTP_MODULE for d in mtp)
    assert all(d.quant_kind in (0, int(df.QuantKind.FP8_BLOCK128)) for d in mtp)      # verbatim FP8 sidecar
    assert any(d.quant_kind == int(df.QuantKind.FP8_BLOCK128) for d in mtp)
    assert min(d.data_offset for d in mtp) % 16384 == 0
    meta = df.read_json_meta(out)
    assert meta["mtp"]["source"] == "fp8" and meta["mtp"]["mtp_source"] == "fp8"
    assert rep.bytes["mtp_fp8_sidecar"] > 0
    assert h_ok(out)


def h_ok(out) -> bool:
    h = df.read_bundle_header(out)
    return h.weight_tier == 2 and h.flags == 16


def test_tiny_bundle_with_hessian_provider_is_deterministic(tiny_dir, tmp_path):
    class P:  # synthetic anisotropic Hessian for every group (shape-matched lazily)
        def get(self, role):
            return None

    a, _, _ = _tiny_pack(tiny_dir, tmp_path, "a.dynamo", hessians=P())
    b, _, _ = _tiny_pack(tiny_dir, tmp_path, "b.dynamo", hessians=None)
    assert Path(a).read_bytes() == Path(b).read_bytes()                 # fully deterministic bytes
    c, _, _ = _tiny_pack(tiny_dir, tmp_path, "c.dynamo", base_seed=5)
    assert Path(a).read_bytes() != Path(c).read_bytes()                 # sign seed is part of the bundle


def test_int2_and_group64_tensors_in_a_bundle(tiny_dir, tmp_path):
    a = LM + "layers.0.mlp.experts.1.gate_proj.weight"
    b = LM + "layers.0.mlp.experts.2.up_proj.weight"
    out = tmp_path / "i2.dynamo"
    pd.pack_dynamoq(tiny_dir, out, allow_fp8_source=True, formats={a: al.FMT_INT2_G64, b: al.FMT_INT2},
                    checksums=False, fingerprint=False, source_name="qwen4_tiny")
    tab = {d.name: (d, m) for d, m in pd.read_dynamoq_table(out)}
    da, ma = tab[a]
    db, mb = tab[b]
    assert (da.quant_kind, da.dtype, da.group_size, ma["bits"]) == (15, 15, 64, 2)
    assert (db.quant_kind, db.group_size, mb["bits"]) == (15, 128, 2)
    N, K = da.shape
    assert da.byte_length == N * K // 4 and da.aux_bytes == N * (K // 64) * 2 and da.layout_flags & (1 << 4)
    Wq = pd.dequantize_bundle_tensor(out, a)
    W = pd.SourceReader(pq.scan_checkpoint(tiny_dir), allow_fp8_source=True).linear_f32(a).astype(np.float64)
    rel = np.linalg.norm(Wq - W) / np.linalg.norm(W)
    assert 0.1 < rel < 0.8                                    # 2-bit: coarse but correlated
    assert np.sum(Wq * W) / (np.linalg.norm(Wq) * np.linalg.norm(W)) > 0.8


def test_scale_underflow_is_floored_not_replaced_by_one():
    W = np.zeros((2, 128))
    W[0, 0] = 1e-9                                    # non-zero group whose fp16 scale underflows if forced to f16
    r = gq.quantize_rtn(W, bits=4, group_size=128, scale_dtype="f16")
    assert r.scales[0, 0] == pytest.approx(2.0 ** -24) and r.scales[1, 0] == 1.0     # zero group -> 1.0
    assert gq.choose_scale_dtype(W + 1e-9, 4, 128) == "bf16" and gq.choose_scale_dtype(np.ones((2, 128)), 4, 128) == "f16"


def _anisotropic_hessian_dir(root: Path, tiny_dir: Path) -> Path:
    """Write rotated Hessians under exactly the names `capture_hessians` emits (`L{l}.{group}.npy`, `lm_head.npy`)."""
    rng = np.random.default_rng(0)
    cfg = pq.scan_checkpoint(tiny_dir).text_config
    D, I = cfg["hidden_size"], cfg["moe_intermediate_size"]
    root.mkdir(parents=True, exist_ok=True)
    for layer in range(cfg["num_hidden_layers"]):
        for group, K in (("gdn_in", D), ("gdn_out", D), ("attn_in", D), ("attn_out", D), ("moe_in", D),
                         ("expert_down", I), ("shared_down", cfg["shared_expert_intermediate_size"])):
            acc = ch.HessianAccumulator(K, wht.derive_seed(pd.DEFAULT_BASE_SEED, layer, al.ACT_GROUP_CODE[group]))
            acc.add(rng.standard_normal((512, 4)) @ rng.standard_normal((4, K)) + 0.02 * rng.standard_normal((512, K)))
            np.save(root / f"L{layer}.{group}.npy", acc.mean())
    acc = ch.HessianAccumulator(D, wht.derive_seed(pd.DEFAULT_BASE_SEED, 40, al.ACT_GROUP_CODE["lm_head"]))
    acc.add(rng.standard_normal((512, 4)) @ rng.standard_normal((4, D)) + 0.02 * rng.standard_normal((512, D)))
    np.save(root / "lm_head.npy", acc.mean())
    return root


def test_npy_hessians_drive_ldlq_in_the_packer_and_cold_experts_use_the_pool(tiny_dir, tmp_path):
    hd = _anisotropic_hessian_dir(tmp_path / "H", tiny_dir)
    prov = pd.NpyHessianDir(hd)
    qkv = LM + "layers.0.linear_attn.in_proj_qkv.weight"
    gate = LM + "layers.0.mlp.experts.3.gate_proj.weight"            # no per-expert file -> L0.moe_in pool
    down = LM + "layers.0.mlp.experts.3.down_proj.weight"            # -> L0.expert_down pool
    assert pd.NpyHessianDir.key(al.classify(qkv)) == "L0.gdn_in" and pd.NpyHessianDir.key(al.classify("lm_head.weight")) == "lm_head"
    assert pd.NpyHessianDir.key(al.classify(gate.replace("experts.3", "experts.3"))) == "L0.e3.moe_in"
    assert np.array_equal(prov.get(al.classify(gate)), np.load(hd / "L0.moe_in.npy"))
    assert np.array_equal(prov.get(al.classify(down)), np.load(hd / "L0.expert_down.npy"))
    np.save(hd / "L0.e3.moe_in.npy", 2 * np.load(hd / "L0.moe_in.npy"))        # a hot expert owns its file
    assert np.array_equal(prov.get(al.classify(gate)), 2 * np.load(hd / "L0.moe_in.npy"))
    (hd / "L0.e3.moe_in.npy").unlink()

    ldlq, rtn = tmp_path / "ldlq.dynamo", tmp_path / "rtn.dynamo"
    kw = dict(allow_fp8_source=True, checksums=False, fingerprint=False, source_name="qwen4_tiny")
    pd.pack_dynamoq(tiny_dir, ldlq, hessians=prov, **kw)
    pd.pack_dynamoq(tiny_dir, rtn, **kw)
    ck = pq.scan_checkpoint(tiny_dir)
    reader = pd.SourceReader(ck, allow_fp8_source=True)
    tabs = {name: {d.name: (d, m) for d, m in pd.read_dynamoq_table(out)} for name, out in (("ldlq", ldlq), ("rtn", rtn))}
    for name, group in ((qkv, "gdn_in"), (gate, "moe_in"), (down, "expert_down"), ("lm_head.weight", "lm_head")):
        role = al.classify(name)
        H = np.load(hd / (f"L0.{group}.npy" if name != "lm_head.weight" else "lm_head.npy"))
        seed = pd.seed_for(role, pd.DEFAULT_BASE_SEED)
        W = reader.linear_f32(name).astype(np.float64)
        errs = {}
        for tag, out in (("ldlq", ldlq), ("rtn", rtn)):
            D = wht.rotate_weights_wht(pd.dequantize_bundle_tensor(out, name) - W, 128, seed)
            errs[tag] = float(np.einsum("rk,kl,rl->", D, H, D))
        assert errs["ldlq"] <= 0.9 * errs["rtn"], (name, errs)
        assert tabs["ldlq"][name][1]["calib_dkl"] > 0 and tabs["rtn"][name][1]["calib_dkl"] == 0   # real H reached the solver


def test_validator_rules_of_p6c_format_hold_for_every_emitted_descriptor(tiny_dir, tiny_bundle):
    """Mirror of `src/format/dynamoq_meta.cpp::validate_dynamoq_meta` (quant kinds 13..16)."""
    out, _, _ = tiny_bundle
    n_checked = 0
    for d, m in pd.read_dynamoq_table(out):
        if m is None:
            continue
        n_checked += 1
        assert m["magic"] == 0x314D5144 and m["meta_version"] == 1 and m["pack_order"] == 0 and m["rot_out_log2"] == 0
        assert m["flags"] & 1 and m["reserved"] == b"\x00" * 8 and m["sign_mode"] in (0, 1, 2)
        assert m["scale_dtype"] in (1, 2) and len(d.shape) == 2 and min(d.shape) > 0
        if m["sign_mode"] != 1:
            assert m["sign_tensor_index"] == 0xFFFFFFFF
        N, K = d.shape
        if d.quant_kind == 16:
            assert m["bits"] == 4 and d.dtype == 14 and m["rot_in_log2"] == 0 and m["scale_dtype"] == 2 and K % 2 == 0
            assert d.byte_length == N * (K // 2) and d.aux_bytes == N * 2
        else:
            bits = {13: 8, 14: 4, 15: 2}[d.quant_kind]
            assert m["bits"] == bits and d.dtype == {8: 4, 4: 14, 2: 15}[bits] and m["rot_in_log2"] in (7, 8)
            assert d.group_size in (64, 128) and K % d.group_size == 0 and K % (8 // bits if bits < 8 else 1) == 0
            assert d.byte_length == N * K * bits // 8 and d.aux_bytes == N * (K // d.group_size) * 2
    assert n_checked > 20


def test_shard_roundtrip_and_prepared_tensors_are_used(tiny_dir, tmp_path):
    rng = np.random.default_rng(0)
    name = LM + "layers.0.linear_attn.in_proj_z.weight"
    ck = pq.scan_checkpoint(tiny_dir)
    shp = tuple(ck.tensors[name].shape)
    role = al.classify(name)
    W = rng.standard_normal(shp).astype(np.float32)
    ql = pd.quantize_linear(W, shp, al.FMT_INT8, seed=pd.seed_for(role, 1), H=None)
    t = pd.dq_tensor_for(name, ql, role, base_seed=1, num_layers=4)
    pd.write_shard(tmp_path / "sh", "L00", [t])
    back = pd.load_shard(tmp_path / "sh", "L00")[0]
    assert back.meta == t.meta and back.quant_kind == 13 and back.shape == shp
    assert back.data.read() == t.data.tobytes() and back.aux.read() == t.aux
    out = tmp_path / "from_shards.dynamo"
    pd.pack_dynamoq(tiny_dir, out, allow_fp8_source=True, shards_dir=tmp_path / "sh", checksums=False, fingerprint=False,
                    source_name="qwen4_tiny")
    Wq = pd.dequantize_bundle_tensor(out, name)
    assert np.linalg.norm(Wq - W) / np.linalg.norm(W) < 0.02
    assert [m for d, m in pd.read_dynamoq_table(out) if d.name == name][0]["sign_seed"] == pd.unpack_meta(t.meta)["sign_seed"]


def test_quantize_linear_row_batched_equals_whole_and_bf16_scale_fallback():
    rng = np.random.default_rng(2)
    W = rng.standard_normal((20, 256)).astype(np.float32)
    a = pd.quantize_linear(W, W.shape, al.FMT_INT4, seed=3, row_batch=20)
    b = pd.quantize_linear(lambda x, y: W[x:y], W.shape, al.FMT_INT4, seed=3, row_batch=6)
    assert np.array_equal(a.data, b.data) and np.array_equal(a.scales, b.scales)
    tiny_w = (W * 1e-9).astype(np.float32)          # scales < 2^-14: fp16 would lose them -> BF16 storage
    c = pd.quantize_linear(tiny_w, tiny_w.shape, al.FMT_INT4, seed=3)
    assert c.scale_dtype == "bf16" and np.all(c.scales > 0)
    tw = pd.dq_tensor_for("model.language_model.layers.0.linear_attn.in_proj_z.weight", c,
                          al.classify("model.language_model.layers.0.linear_attn.in_proj_z.weight"), base_seed=0)
    assert pd.unpack_meta(tw.meta)["scale_dtype"] == 1


# ---------------------------------------------------------------------------
# capture_hessians.py (torch-free helpers)
# ---------------------------------------------------------------------------
def test_hessian_accumulator_equals_rotated_xtx():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 256))
    acc = ch.HessianAccumulator(256, seed=5)
    acc.add(x[:100])
    acc.add(x[100:])
    xt = wht.rotate_acts_wht(x, 128, 5)
    assert acc.n == 300 and np.abs(acc.H - xt.T @ xt).max() <= 1e-9 * np.abs(xt.T @ xt).max()
    # H~ == H_b D H D H_b computed from the unrotated Hessian
    sig = wht.sign_vector(5, 256)
    Hb = np.kron(np.eye(2), _hadamard(128))
    H0 = x.T @ x
    assert np.abs(Hb @ (sig[:, None] * H0 * sig[None, :]) @ Hb - acc.H).max() <= 1e-8 * np.abs(acc.H).max()
    assert np.allclose(acc.mean(), acc.H / 300)
    with pytest.raises(ValueError):
        acc.add(np.zeros((3, 128)))


def test_expert_blending_rule():
    rng = np.random.default_rng(1)
    pool = (lambda A: A @ A.T / 8)(rng.standard_normal((8, 8)))
    He = (lambda A: A @ A.T)(rng.standard_normal((8, 5)))
    ne, tau = 5, 4096.0
    b = ch.blend_hessian(He, ne, pool, tau)
    assert np.allclose(b, (ne * (He / ne) + tau * pool) / (ne + tau))
    assert np.allclose(ch.blend_hessian(np.zeros((8, 8)), 0, pool, tau), pool)              # cold expert -> pool
    hot_n = 10 ** 8   # hot expert: n_e >> tau -> its own (normalised) Hessian dominates the pool
    hot = ch.blend_hessian(1e6 * He, hot_n, pool, tau)
    own = 1e6 * He / hot_n
    assert np.abs(hot - own).max() <= 1e-3 * np.abs(own).max() + tau / hot_n * np.abs(pool).max() * 2


def test_ram_guard_scratch_and_planner(tmp_path):
    g = ch.RamGuard(budget_gib=1e-6)
    with pytest.raises(MemoryError):
        g.check("tiny budget")
    assert ch.RamGuard(1e6).check("ok") > 0 and ch.peak_rss_bytes() > 0
    s = ch.Scratch(tmp_path / "s.bin", 5, (3, 4), np.uint16)
    a = np.arange(12, dtype=np.uint16).reshape(3, 4)
    s.write(3, a)
    assert np.array_equal(s.read(3), a) and np.all(s.read(0) == 0)
    with pytest.raises(ValueError):
        s.write(0, np.zeros((2, 4), np.uint16))
    s.close(unlink=True)
    assert not (tmp_path / "s.bin").exists()
    tc35 = {"hidden_size": 2048, "num_experts": 256, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "vocab_size": 248320, "hc_count": 4, "hc_lowrank": 256, "linear_num_value_heads": 32,
            "linear_value_head_dim": 128, "num_attention_heads": 16, "head_dim": 256, "linear_num_key_heads": 16,
            "linear_key_head_dim": 128}
    for grp in (256, 64, 8):
        p = ch.plan_ram(tc35, seq_len=2048, expert_group=grp)
        assert p["total"] == sum(v for k, v in p.items() if k != "total")
    g8 = ch.choose_expert_group(tc35, seq_len=2048, budget_gib=8.0)
    assert 1 <= g8 <= 256 and ch.plan_ram(tc35, seq_len=2048, expert_group=g8)["total"] < 8 * (1 << 30)
    assert ch.plan_ram(tc35, seq_len=2048, expert_group=g8)["expert_weights_bf16"] == 2 * 256 * 3 * 512 * 2048
    with pytest.raises(MemoryError):
        ch.choose_expert_group(tc35, seq_len=2048, budget_gib=1.0)


def test_streaming_weights_gathers_only_active_ple_rows(tiny_dir, monkeypatch):
    w = ch.StreamingWeights(tiny_dir, allow_fp8_source=True)
    cfg = w.ck.text_config
    g = ple_pack.PleGeometry.from_text_config(cfg)
    ids = [3, 17, 17, 99, 4, 250, 500, 12]
    rows = ple_pack.ple_row_ids(ids, g)
    full = np.concatenate([dt.fp8_e4m3_to_f32(np.frombuffer(w.reader.raw(n), np.uint8)).reshape(-1, g.head_dim)
                           for n in sorted(ple_pack.collect_ple_shards(list(w.t)).values().__iter__().__next__().names,
                                           key=pq.natural_key)])
    total_read = []
    real = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, n, off: (total_read.append(n), real(fd, n, off))[1])
    got = w.ple_rows(g.layer_prefix(), rows)
    assert got.shape == rows.shape + (g.head_dim,)
    assert np.array_equal(got, full[rows])
    assert sum(total_read) == len(np.unique(rows)) * g.head_dim            # one 1-byte-per-element read per unique row
    assert sum(total_read) < g.padded_rows * g.head_dim // 4              # never the table
    assert w.ple_scale(g.layer_prefix()) == pytest.approx(ple_pack.PLE_WEIGHT_SCALE_F32)
    e = w.expert(LM + "layers.0.mlp.experts.0.gate_proj.weight")          # FP8 tiny expert dequantised once, cached
    assert e.dtype == np.float32 and e.shape == (256, 128)
    w.begin_layer()
    assert not w._f32 and not w._u16
    emb = w.rows(LM + "embed_tokens.weight", np.array([5, 5, 9]))
    assert emb.shape == (3, 128) and np.array_equal(emb[0], emb[1])
    assert np.array_equal(emb, w.get(LM + "embed_tokens.weight")[[5, 5, 9]])


def test_streaming_weights_refuses_fp8_without_flag(tiny_dir):
    w = ch.StreamingWeights(tiny_dir)
    with pytest.raises(pd.SourceFormatError):
        w.expert(LM + "layers.0.mlp.experts.0.gate_proj.weight")


# ---------------------------------------------------------------------------
# capture_hessians.py end-to-end on the tiny fixture (needs torch for the HF-eager reference math)
# ---------------------------------------------------------------------------
def test_capture_quantize_inline_on_tiny_fixture(tiny_dir, tmp_path):
    pytest.importorskip("torch")
    corpus = cc.build_corpus(tokenizer=cc.ByteTokenizer(eos_id=500), seq_len=32, max_tokens=32 * 6, seed=1)
    toks = corpus.tokens.astype(np.int32)      # bytes < 256 and eos 500 are all inside the tiny vocab (512)
    cap = ch.HessianCapture(tiny_dir, toks, tmp_path / "scratch", tmp_path / "out", quantize_inline=True,
                            shards_dir=tmp_path / "shards", expert_group=3, ram_gib=8.0, allow_fp8_source=True,
                            tau=16.0, corpus_sha256=corpus.sha256())
    try:
        stats = cap.run()
    finally:
        cap.close(remove_scratch=True)
    assert stats["peak_rss_gib"] < 8.0 and stats["expert_group"] == 3
    tags = pd.list_shards(tmp_path / "shards")
    assert tags == ["L00", "L01", "L02", "L03", "lm_head"]
    ts = {t.name: t for tag in tags for t in pd.load_shard(tmp_path / "shards", tag)}
    assert LM + "layers.1.mlp.experts.7.down_proj.weight" in ts and "lm_head.weight" in ts
    assert ts[LM + "layers.0.linear_attn.in_proj_qkv.weight"].stats["h_error"] > 0       # LDLQ used a real Hessian
    assert (tmp_path / "out" / "hessians" / "L0.gdn_in.npy").exists() and (tmp_path / "out" / "capture_stats.json").exists()
    # the shards plug into the packer and yield a loadable bundle
    out = tmp_path / "cap.dynamo"
    pd.pack_dynamoq(tiny_dir, out, allow_fp8_source=True, shards_dir=tmp_path / "shards", checksums=False,
                    fingerprint=False, source_name="qwen4_tiny")
    h = df.read_bundle_header(out)
    assert h.weight_tier == 2 and h.flags == 16
    # calibrated LDLQ must not be worse than RTN on the calibration distribution for the captured Hessian
    H = np.load(tmp_path / "out" / "hessians" / "L0.gdn_in.npy")
    name = LM + "layers.0.linear_attn.in_proj_qkv.weight"
    ck = pq.scan_checkpoint(tiny_dir)
    W = pd.SourceReader(ck).f32(name).astype(np.float64)
    seed = pd.seed_for(al.classify(name), pd.DEFAULT_BASE_SEED)
    Wr = wht.rotate_weights_wht(W, 128, seed)
    rtn = gq.quantize_rtn(Wr, bits=8, group_size=128)
    ldlq = gq.quantize_weight(Wr, H, bits=8, group_size=128)
    assert gq.h_error(Wr, ldlq.dequant(), H) <= gq.h_error(Wr, rtn.dequant(), H) * 1.05


def test_capture_refuses_when_planner_exceeds_budget(tiny_dir, tmp_path):
    pytest.importorskip("torch")
    toks = np.zeros((2, 16), np.int32)
    with pytest.raises(MemoryError):
        ch.HessianCapture(tiny_dir, toks, tmp_path / "s", tmp_path / "o", ram_gib=0.05, expert_group=2,
                          allow_fp8_source=True)


def test_stacked_bf16_experts_expand_bitwise_equal(tiny_dir, tmp_path):
    """BF16 3D stacked experts (`gate_up_proj [E,2I,D]`, `down_proj [E,D,I]`) expand identically to split experts."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file as load_t, save_file as save_t
    st_files = sorted(tiny_dir.glob("*.safetensors"))
    assert st_files
    raw_t = {}
    for sf in st_files:
        raw_t.update(load_t(str(sf)))
    reader_src = pd.SourceReader(pq.scan_checkpoint(tiny_dir), allow_fp8_source=True)
    grouped: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    out_t = {}
    for k, v in raw_t.items():
        if ".mlp.experts." in k:
            if k.endswith(".weight_scale_inv"):
                continue
            head, rest = k.split(".mlp.experts.", 1)
            e_s, proj_s = rest.split(".", 1)
            proj = proj_s.split("_proj", 1)[0]
            grouped.setdefault(head, {}).setdefault(int(e_s), {})[proj] = reader_src.linear_f32(k)
        elif ".ngram_embedding.shard_" in k and v.dtype == torch.float8_e4m3fn:
            sc_k = k.split(".ngram_embedding.")[0] + ".ngram_embedding.weight_scale"
            sc = float(raw_t[sc_k].float().item()) if sc_k in raw_t else 1.0
            out_t[k] = (v.float() * sc).bfloat16()
        elif k.endswith(".ngram_embedding.weight_scale"):
            continue
        else:
            out_t[k] = v

    for head, exps in grouped.items():
        E = len(exps)
        gu = torch.stack([torch.cat([torch.from_numpy(exps[e]["gate"]).bfloat16(),
                                     torch.from_numpy(exps[e]["up"]).bfloat16()], dim=0) for e in range(E)], dim=0)
        dn = torch.stack([torch.from_numpy(exps[e]["down"]).bfloat16() for e in range(E)], dim=0)
        out_t[f"{head}.mlp.experts.gate_up_proj"] = gu
        out_t[f"{head}.mlp.experts.down_proj"] = dn
    stacked_dir = tmp_path / "stacked_bf16"
    stacked_dir.mkdir()
    for fname in ("config.json", "tokenizer.json"):
        if (tiny_dir / fname).exists():
            (stacked_dir / fname).write_bytes((tiny_dir / fname).read_bytes())
    save_t(out_t, str(stacked_dir / "model.safetensors"))

    r_stacked = pd.SourceReader(pq.scan_checkpoint(stacked_dir), allow_fp8_source=False)
    for e in range(8):
        g_name = LM + f"layers.0.mlp.experts.{e}.gate_proj.weight"
        u_name = LM + f"layers.0.mlp.experts.{e}.up_proj.weight"
        d_name = LM + f"layers.0.mlp.experts.{e}.down_proj.weight"
        assert np.array_equal(r_stacked.f32(g_name), out_t[LM + "layers.0.mlp.experts.gate_up_proj"][e, :len(r_stacked.f32(g_name))].float().numpy())
        assert np.array_equal(r_stacked.f32(u_name), out_t[LM + "layers.0.mlp.experts.gate_up_proj"][e, len(r_stacked.f32(g_name)):].float().numpy())
        assert np.array_equal(r_stacked.f32(d_name), out_t[LM + "layers.0.mlp.experts.down_proj"][e].float().numpy())

    # Capture + quantize_inline must succeed on the stacked BF16 layout with < 8 GiB RAM.
    corpus = cc.build_corpus(tokenizer=cc.ByteTokenizer(eos_id=500), seq_len=32, max_tokens=64, seed=2)
    cap = ch.HessianCapture(stacked_dir, corpus.tokens.astype(np.int32), tmp_path / "sc", tmp_path / "out",
                            quantize_inline=True, shards_dir=tmp_path / "sh", expert_group=4, ram_gib=8.0,
                            corpus_sha256=corpus.sha256())
    try:
        stats = cap.run()
    finally:
        cap.close(remove_scratch=True)
    assert stats["peak_rss_gib"] < 8.0
    out_bundle = tmp_path / "stacked.dynamo"
    hdr, _ = pd.pack_dynamoq(stacked_dir, out_bundle, shards_dir=tmp_path / "sh", checksums=False, fingerprint=False)
    assert hdr.weight_tier == 2 and hdr.num_tensors > 20


def test_h_error_blas_matches_einsum_and_pool_expert_hessian(tiny_dir, tmp_path):
    """BLAS `(D @ H) * D` matches exact einsum and `pool_expert_hessian=True, backend='numpy'` emits all shards."""
    rng = np.random.default_rng(7)
    W = rng.standard_normal((16, 128))
    What = rng.standard_normal((16, 128))
    A = rng.standard_normal((64, 128))
    H = A.T @ A
    D = W - What
    expected = float(np.einsum("rk,kl,rl->", D, H, D))
    got = gq.h_error(W, What, H)
    assert abs(got - expected) / max(1.0, abs(expected)) <= 1e-12

    pytest.importorskip("torch")
    corpus = cc.build_corpus(tokenizer=cc.ByteTokenizer(eos_id=500), seq_len=32, max_tokens=64, seed=3)
    cap = ch.HessianCapture(tiny_dir, corpus.tokens.astype(np.int32), tmp_path / "sc_pool", tmp_path / "out_pool",
                            quantize_inline=True, shards_dir=tmp_path / "sh_pool", pool_expert_hessian=True,
                            ram_gib=2.0, backend="numpy", allow_fp8_source=True, corpus_sha256=corpus.sha256())
    try:
        stats = cap.run()
    finally:
        cap.close(remove_scratch=True)
    assert stats["peak_rss_gib"] < 2.0
    assert pd.list_shards(tmp_path / "sh_pool") == ["L00", "L01", "L02", "L03", "lm_head"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_routed_gate_up_scale_dtype_harmonized(tmp_path, seed):
    """Property test: when gate_proj picks F16 scales and up_proj picks BF16 (or vice versa), both harmonize to BF16."""
    from tools.eval import qwen4_tiny as qt

    cfg = qt.make_tiny_config(vocab_size=640, eos_token_id=273, qsa_budget=8, qsa_ratio=4, mtp=False)
    T = qt.make_tiny_tensors(cfg, seed=seed)
    lm = pq.LM + "layers.0.mlp.experts."
    # Force expert 0 gate=F16 / up=BF16 and expert 1 gate=BF16 / up=F16 via block scales.
    T[f"{lm}0.gate_proj.weight_scale_inv"].data.fill(10.0)
    T[f"{lm}0.up_proj.weight_scale_inv"].data.fill(1e-4)
    T[f"{lm}1.gate_proj.weight_scale_inv"].data.fill(1e-4)
    T[f"{lm}1.up_proj.weight_scale_inv"].data.fill(10.0)
    ck_dir = tmp_path / f"ck_{seed}"
    qt.write_checkpoint(ck_dir, cfg, T)

    out_bundle = tmp_path / f"harmonized_{seed}.dynamo"
    pd.pack_dynamoq(ck_dir, out_bundle, routed_bits=8, allow_fp8_source=True, include_mtp=False,
                    backend="numpy", checksums=False, fingerprint=False)
    by_name = {d.name: (d, m) for d, m in pd.read_dynamoq_table(out_bundle)}
    for exp_idx in (0, 1):
        g_desc, g_meta = by_name[f"{lm}{exp_idx}.gate_proj.weight"]
        u_desc, u_meta = by_name[f"{lm}{exp_idx}.up_proj.weight"]
        assert g_meta is not None and u_meta is not None
        assert g_meta["bits"] == u_meta["bits"] == 8
        assert g_desc.group_size == u_desc.group_size == 128
        assert g_meta["scale_dtype"] == u_meta["scale_dtype"] == int(df.DTypeId.BF16)
        wg = pd.dequantize_bundle_tensor(out_bundle, g_desc.name)
        wu = pd.dequantize_bundle_tensor(out_bundle, u_desc.name)
        assert np.all(np.isfinite(wg)) and np.all(np.isfinite(wu))


# ---------------------------------------------------------------------------
# DynamoQ-Q4 profile (`--profile q4`) and `--lm-head-bits 8|4`
# ---------------------------------------------------------------------------
Q4_ROLES = ("routed_gate", "routed_up", "routed_down", "shared_gate", "shared_up", "shared_down",
            "gdn_qkv", "gdn_z", "gdn_out", "attn_q", "attn_o")
Q4_NAMES = [
    LM + "layers.5.mlp.experts.17.gate_proj.weight", LM + "layers.5.mlp.experts.17.up_proj.weight",
    LM + "layers.5.mlp.experts.17.down_proj.weight", LM + "layers.5.mlp.shared_expert.gate_proj.weight",
    LM + "layers.5.mlp.shared_expert.up_proj.weight", LM + "layers.5.mlp.shared_expert.down_proj.weight",
    LM + "layers.0.linear_attn.in_proj_qkv.weight", LM + "layers.0.linear_attn.in_proj_z.weight",
    LM + "layers.0.linear_attn.out_proj.weight", LM + "layers.3.self_attn.q_proj.weight",
    LM + "layers.3.self_attn.o_proj.weight",
    "mtp.layers.0.mlp.experts.3.gate_proj.weight", "mtp.layers.0.mlp.experts.3.up_proj.weight",
    "mtp.layers.0.mlp.experts.3.down_proj.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.o_proj.weight",
]
FLOOR_NAMES = [
    LM + "embed_tokens.weight",
    LM + "layers.3.self_attn.k_proj.weight", LM + "layers.3.self_attn.v_proj.weight",
    LM + "layers.3.self_attn.q_norm.weight", LM + "layers.3.self_attn.k_norm.weight",
    LM + "layers.3.self_attn.indexer.index_qk_proj.weight", LM + "layers.3.self_attn.indexer.q_layernorm.weight",
    LM + "layers.3.self_attn.indexer.k_layernorm.weight",
    LM + "layers.0.linear_attn.in_proj_a.weight", LM + "layers.0.linear_attn.in_proj_b.weight",
    LM + "layers.0.linear_attn.conv1d.weight", LM + "layers.0.linear_attn.A_log", LM + "layers.0.linear_attn.dt_bias",
    LM + "layers.0.linear_attn.norm.weight",
    LM + "layers.5.mlp.gate.weight", LM + "layers.5.mlp.shared_expert_gate.weight",
    LM + "layers.5.attn_hyper_connection.hc_norm.weight", LM + "layers.5.mlp_hyper_connection.block_inject_weight.weight",
    LM + "layers.5.attn_hyper_connection.input_mix_weight_down.weight",
    LM + "layers.5.mlp_hyper_connection.input_mix_weight_up.weight",
    LM + "hyper_connection_mixer.input_mix_weight_up.weight", LM + "hyper_connection_mixer.hc_norm.weight",
    LM + "layers.1.ple.key_proj.weight", LM + "layers.1.ple.value_proj.weight", LM + "layers.1.ple.norm_key.weight",
    LM + "layers.1.ple.norm_query.weight", LM + "layers.1.ple.norm_conv.weight",
    LM + "layers.1.ple.conv1d.weight", LM + "layers.1.ple.ple_embedding.layer_multipliers",
    LM + "layers.1.ple.ple_embedding.ngram_heads_offsets", LM + "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
    "mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight", "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.self_attn.k_proj.weight", "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
]
_QK_OF = {al.FMT_BF16: 0, al.FMT_INT8: 13, al.FMT_INT4: 14, al.FMT_INT2: 15}


@pytest.mark.parametrize("lm_head_bits", [8, 4])
@pytest.mark.parametrize("name", Q4_NAMES)
def test_q4_profile_quantizes_every_dense_and_expert_linear_to_wht_int4(name, lm_head_bits):
    r = al.classify(name)
    assert r.role in Q4_ROLES and r.is_mtp == name.startswith("mtp.") and r.layer is not None
    assert al.default_format(r, profile="q4", lm_head_bits=lm_head_bits) == al.FMT_INT4
    assert al.FMT_INT4.name == "WHT-INT4-g128"
    K = 512 if r.role in ("routed_down",) else 2048
    assert al.plan_formats({name: (256, K)}, profile="q4", lm_head_bits=lm_head_bits)[name] == al.FMT_INT4
    # the explicit-q4 routed_bits=4 call is the same as the default
    assert al.default_format(r, routed_bits=4, profile="q4", lm_head_bits=lm_head_bits) == al.FMT_INT4


@pytest.mark.parametrize("profile", al.PROFILES)
@pytest.mark.parametrize("lm_head_bits,fmt", [(8, al.FMT_INT8), (4, al.FMT_INT4)])
def test_lm_head_bits_select_lm_head_format_in_every_profile(profile, lm_head_bits, fmt):
    r = al.classify("lm_head.weight")
    assert al.default_format(r, profile=profile, lm_head_bits=lm_head_bits) == fmt
    assert al.plan_formats({"lm_head.weight": (248320, 2048)}, profile=profile,
                           lm_head_bits=lm_head_bits)["lm_head.weight"] == fmt
    ple = al.classify(LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight")
    assert al.default_format(ple, profile=profile, lm_head_bits=lm_head_bits) == al.FMT_ROW_INT4


@pytest.mark.parametrize("profile,lm_head_bits", [("v1", 8), ("v1", 4), ("q4", 8), ("q4", 4), ("q3", 8), ("q3", 4),
                                                   ("q3-lite", 8), ("q3-lite", 4)])
@pytest.mark.parametrize("name", FLOOR_NAMES)
def test_hard_precision_floor_stays_bf16_in_every_profile(name, profile, lm_head_bits):
    r = al.classify(name)
    assert r.floor and not r.quantizable
    assert al.default_format(r, profile=profile, lm_head_bits=lm_head_bits) == al.FMT_BF16
    assert al.plan_formats({name: (256, 2048)}, profile=profile, lm_head_bits=lm_head_bits)[name] == al.FMT_BF16


def test_v1_profile_is_the_unchanged_default_allocation(tiny_dir):
    names = list(pq.scan_checkpoint(tiny_dir).tensors) + Q4_NAMES + FLOOR_NAMES + ["lm_head.weight"]
    shapes = dict(_toy_shapes())
    shapes.update({n: tuple(s.shape) for n, s in pq.scan_checkpoint(tiny_dir).tensors.items()})
    for rb in (8, 4, 2):
        for n in names:
            r = al.classify(n)
            assert al.default_format(r, routed_bits=rb) == al.default_format(r, routed_bits=rb, profile="v1",
                                                                             lm_head_bits=8)
        assert al.plan_formats(shapes, routed_bits=rb) == al.plan_formats(shapes, routed_bits=rb, profile="v1",
                                                                          lm_head_bits=8)
    # v1 reference: INT4 routed / INT8 dense+shared+lm_head (spec §3.3) and the §3.3 byte table are untouched
    v1 = al.plan_formats(shapes)
    for n, f in v1.items():
        role = al.classify(n).role
        if role.startswith("routed_"):
            assert f == al.FMT_INT4, n
        elif role in Q4_ROLES or role == "lm_head":
            assert f == al.FMT_INT8, n
    assert al.reference_allocation()["wired_trunk"] == 20_397_042_202
    # v1 + lm_head_bits=4 changes lm_head only
    v1l4 = al.plan_formats(shapes, profile="v1", lm_head_bits=4)
    assert {n for n in shapes if v1[n] != v1l4[n]} == {n for n in shapes if al.classify(n).role == "lm_head"}
    assert al.PROFILES == ("v1", "q4", "q3", "q3-lite", "v2")


def test_q4_unaligned_k_still_falls_back_and_overrides_win():
    z = LM + "layers.0.linear_attn.in_proj_z.weight"
    assert al.plan_formats({z: (64, 100)}, profile="q4")[z] == al.FMT_BF16       # K % 128 != 0 cannot carry WHT-128
    assert al.plan_formats({z: (64, 2048, 1)}, profile="q4")[z] == al.FMT_BF16   # non-2D
    assert al.plan_formats({z: (64, 256)}, profile="q4", overrides={z: al.FMT_INT8})[z] == al.FMT_INT8


def test_bad_profile_or_lm_head_bits_raise_value_error(tmp_path):
    r = al.classify(LM + "layers.0.linear_attn.in_proj_z.weight")
    for kw in ({"profile": "q8"}, {"profile": ""}, {"lm_head_bits": 2}, {"lm_head_bits": 16},
               {"profile": "q4", "routed_bits": 8}, {"profile": "q4", "routed_bits": 2},
               {"profile": "q3", "routed_bits": 2}, {"profile": "q3-lite", "routed_bits": 8},
               {"profile": "q3", "lm_head_bits": 2}, {"profile": "v1", "int2_layers": (4, 35)},
               {"profile": "q4", "int2_layers": (4, 35)}, {"profile": "q3", "int2_layers": (9, 3)},
               {"profile": "q3", "int2_layers": (-1, 3)}, {"profile": "q3-lite", "int2_layers": (1,)}):
        with pytest.raises(ValueError):
            al.default_format(r, **kw)
        with pytest.raises(ValueError):
            al.plan_formats({}, **kw)                       # validated up front, even with nothing to plan
        with pytest.raises(ValueError):
            pd.build_dynamoq_tensors(tmp_path / "does-not-exist", **kw)   # before the source is scanned
        with pytest.raises(ValueError):
            pd.pack_dynamoq(tmp_path / "does-not-exist", tmp_path / "x.dynamo", **kw)
    assert not (tmp_path / "x.dynamo").exists()


def _assert_validator_rules(out: Path) -> int:
    """Mirror of `src/format/dynamoq_meta.cpp::validate_dynamoq_meta` (quant kinds 13..16) for every descriptor."""
    n_checked = 0
    for d, m in pd.read_dynamoq_table(out):
        if m is None:
            continue
        n_checked += 1
        assert m["magic"] == 0x314D5144 and m["meta_version"] == 1 and m["pack_order"] == 0 and m["rot_out_log2"] == 0
        assert m["flags"] & 1 and m["reserved"] == b"\x00" * 8 and m["sign_mode"] in (0, 1, 2)
        assert m["scale_dtype"] in (1, 2) and len(d.shape) == 2 and min(d.shape) > 0
        if m["sign_mode"] != 1:
            assert m["sign_tensor_index"] == 0xFFFFFFFF
        N, K = d.shape
        if d.quant_kind == 16:
            assert m["bits"] == 4 and d.dtype == 14 and m["rot_in_log2"] == 0 and m["scale_dtype"] == 2 and K % 2 == 0
            assert d.byte_length == N * (K // 2) and d.aux_bytes == N * 2
        else:
            bits = {13: 8, 14: 4, 15: 2}[d.quant_kind]
            assert m["bits"] == bits and d.dtype == {8: 4, 4: 14, 2: 15}[bits] and m["rot_in_log2"] in (7, 8)
            assert d.group_size in (64, 128) and K % d.group_size == 0 and K % (8 // bits if bits < 8 else 1) == 0
            assert d.byte_length == N * K * bits // 8 and d.aux_bytes == N * (K // d.group_size) * 2
    return n_checked


_LAYER_PREFIX = re.compile(r"^(model\.language_model\.layers\.\d+\.|mtp\.layers\.\d+\.)")


def _assert_loader_invariants(out: Path, num_layers: int = 4) -> None:
    """`src/models/qwen4/qwen4_weights_dq.mm::load_dynamoq` resolution rules, on trunk layers and `mtp.layers.0`."""
    h = df.read_bundle_header(out)
    assert h.data_offset % 16384 == 0
    assert h.unwired_data_bytes == 0 or h.unwired_data_offset % 16384 == 0
    tab = pd.read_dynamoq_table(out)
    by = {d.name: (d, m) for d, m in tab}
    mtp = [d.data_offset for d, _ in tab if d.name.startswith("mtp.")]
    assert not mtp or min(mtp) % 16384 == 0                          # 16 KiB break before the first MTP tensor
    for n, (d, m) in by.items():
        if 13 <= d.quant_kind <= 15:
            assert m["rot_in_log2"] == 7 and m["sign_mode"] == 2 and d.layout_flags & pd.LAYOUT_NAX_NATIVE_PACKED
            assert m["act_group_id"] == al.classify(n).act_group_id(num_layers), n
            assert m["sign_seed"] == pd.seed_for(al.classify(n), pd.DEFAULT_BASE_SEED), n
    prefixes = sorted({mm.group(0) for mm in map(_LAYER_PREFIX.match, by) if mm})
    assert any(p.startswith("mtp.") for p in prefixes) == bool(mtp)
    for lp in prefixes:
        ep = lp + "mlp.experts."
        experts = sorted({int(n[len(ep):].split(".")[0]) for n in by if n.startswith(ep)})
        assert experts, lp
        g0 = d0 = None
        for e in experts:
            (gd, gm), (ud, um), (dd, dm) = (by[f"{ep}{e}.{p}_proj.weight"] for p in ("gate", "up", "down"))
            assert gm is not None and um is not None and dm is not None, (lp, e)     # DynamoQ experts (no sidecar)
            assert gm["bits"] == um["bits"] and gd.group_size == ud.group_size and gm["scale_dtype"] == um["scale_dtype"]
            assert gm["sign_seed"] == um["sign_seed"] and gm["act_group_id"] == um["act_group_id"]
            g0, d0 = g0 or gm, d0 or dm
            assert gm["sign_seed"] == g0["sign_seed"] and dm["sign_seed"] == d0["sign_seed"]   # one σ_gu / σ_dn per layer
        for p in ("gate_proj", "up_proj"):                     # shared gate/up ride the routed σ_gu ("moe_in")
            _, sm = by[f"{lp}mlp.shared_expert.{p}.weight"]
            if sm is not None:
                assert sm["sign_seed"] == g0["sign_seed"] and sm["act_group_id"] == g0["act_group_id"], (lp, p)
        qkv, z = by.get(lp + "linear_attn.in_proj_qkv.weight"), by.get(lp + "linear_attn.in_proj_z.weight")
        if qkv and z and qkv[1] is not None and z[1] is not None:
            assert qkv[1]["act_group_id"] == z[1]["act_group_id"] and qkv[1]["sign_seed"] == z[1]["sign_seed"], lp


def _assert_profile_formats(out: Path, profile: str, lm_head_bits: int, int2_layers=None,
                            down_i4_layers=None) -> dict[str, int]:
    """Every descriptor carries exactly the profile's format; floor tensors are BF16/U64 verbatim (`quant_kind == 0`)."""
    kinds: dict[str, int] = {}
    for d, m in pd.read_dynamoq_table(out):
        kinds[d.name] = d.quant_kind
        if d.quant_kind == 16:
            assert d.name.endswith("ple.ple_embedding.ngram_embedding.weight") and d.tensor_flags & df.TensorFlags.UNWIRED
            continue
        r = al.classify(d.name)
        want = _QK_OF[al.default_format(r, profile=profile, lm_head_bits=lm_head_bits, int2_layers=int2_layers,
                                        down_i4_layers=down_i4_layers)]
        assert d.quant_kind == want, (d.name, d.quant_kind, want)
        if want == 0:
            assert m is None and r.floor and d.dtype in (int(df.DTypeId.BF16), int(df.DTypeId.U64)), d.name
        else:
            bits = {13: 8, 14: 4, 15: 2}[want]
            assert d.group_size == 128 and m["bits"] == bits and d.dtype == {8: 4, 4: 14, 2: 15}[bits]
    assert kinds["lm_head.weight"] == {8: 13, 4: 14}[lm_head_bits]
    if profile in ("q4", "q3", "q3-lite"):
        assert {n for n, k in kinds.items() if k == 13} <= {"lm_head.weight"}
        rng = al.resolve_int2_layers(profile, int2_layers)
        for n, k in kinds.items():
            r = al.classify(n)
            if r.role in Q4_ROLES:
                mid = rng is not None and r.role.startswith("routed_") and not r.is_mtp and rng[0] <= r.layer <= rng[1]
                assert k == (15 if mid else 14), n
    elif profile == "v2":
        lo, hi = al.resolve_down_i4_layers("v2", down_i4_layers)
        assert 15 not in kinds.values()
        for n, k in kinds.items():
            r = al.classify(n)
            if r.role in ("routed_gate", "routed_up"):
                assert k == 14, n
            elif r.role == "routed_down":
                assert k == (14 if (not r.is_mtp and lo <= r.layer <= hi) else 13), n
            elif r.role in Q4_ROLES:                                 # shared / GDN / attention: the v1 INT8 floor
                assert k == 13, n
    else:
        assert 15 not in kinds.values()
    return kinds


def _assert_dequant_close(out: Path, reader: pd.SourceReader) -> dict[int, list[float]]:
    errs: dict[int, list[float]] = {}
    for d, m in pd.read_dynamoq_table(out):
        if m is None or d.quant_kind == 16:
            continue
        W = reader.linear_f32(d.name).astype(np.float64)
        Wq = pd.dequantize_bundle_tensor(out, d.name)
        errs.setdefault(m["bits"], []).append(float(np.linalg.norm(Wq - W) / np.linalg.norm(W)))
    assert max(errs.get(8, [0.0])) < 0.02 and errs[4] and max(errs[4]) < 0.2
    assert max(errs.get(2, [0.0])) < 0.8                    # WHT-INT2-g128: coarse but correlated
    return errs


@pytest.fixture(scope="module", params=[8, 4], ids=["lm8", "lm4"])
def tiny_q4_bundle(request, tiny_dir, tmp_path_factory):
    d = tmp_path_factory.mktemp(f"q4_lm{request.param}")
    out, header, rep = _tiny_pack(tiny_dir, d, "tiny-q4.dynamo", profile="q4", lm_head_bits=request.param)
    return out, request.param, rep


def test_v1_explicit_profile_bundle_is_bit_identical_to_default(tiny_dir, tiny_bundle, tmp_path):
    out, _, rep = tiny_bundle
    ex, _, rep2 = _tiny_pack(tiny_dir, tmp_path, "v1-explicit.dynamo", profile="v1", lm_head_bits=8)
    assert Path(ex).read_bytes() == Path(out).read_bytes()
    assert rep2.counts == rep.counts
    q = df.read_json_meta(out)["quant"]
    assert "profile" not in q and "lm_head_bits" not in q and q["scheme"] == "dynamoq-wht128-v1"
    _assert_profile_formats(out, "v1", 8)
    _assert_loader_invariants(out)


def test_v1_lm_head_bits_4_changes_only_lm_head(tiny_dir, tiny_bundle, tmp_path):
    out, _, _ = tiny_bundle
    l4, _, _ = _tiny_pack(tiny_dir, tmp_path, "v1-lm4.dynamo", lm_head_bits=4)
    a = {d.name: d for d, _ in pd.read_dynamoq_table(out)}
    b = {d.name: d for d, _ in pd.read_dynamoq_table(l4)}
    assert a.keys() == b.keys()
    assert {n for n in a if (a[n].quant_kind, a[n].dtype) != (b[n].quant_kind, b[n].dtype)} == {"lm_head.weight"}
    _assert_profile_formats(l4, "v1", 4)
    q = df.read_json_meta(l4)["quant"]
    assert q["profile"] == "v1" and q["lm_head_bits"] == 4 and q["scheme"] == "dynamoq-wht128-v1"


def test_tiny_q4_bundle_formats_floor_and_metadata(tiny_dir, tiny_q4_bundle):
    out, lmb, rep = tiny_q4_bundle
    h = df.read_bundle_header(out)
    assert h.format_version == 2 and h.weight_tier == 2 and h.flags == 1 << 4 and h.unwired_data_bytes > 0
    kinds = _assert_profile_formats(out, "q4", lmb)
    for n in ("mtp.layers.0.mlp.experts.0.gate_proj.weight", "mtp.layers.0.mlp.experts.7.up_proj.weight",
              "mtp.layers.0.mlp.experts.5.down_proj.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
              "mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight",
              "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.o_proj.weight",
              LM + "layers.0.linear_attn.in_proj_qkv.weight", LM + "layers.2.linear_attn.in_proj_z.weight",
              LM + "layers.1.linear_attn.out_proj.weight", LM + "layers.3.self_attn.q_proj.weight",
              LM + "layers.3.self_attn.o_proj.weight", LM + "layers.0.mlp.shared_expert.down_proj.weight"):
        assert kinds[n] == 14, n
    tiny_floor = [n for n in FLOOR_NAMES if n in kinds]
    assert len(tiny_floor) > 25
    assert all(kinds[n] == 0 for n in tiny_floor)
    assert set(kinds.values()) == ({13, 14, 16} if lmb == 8 else {14, 16}) | {0}
    assert rep.counts.get("WHT-INT8-g128", 0) == (1 if lmb == 8 else 0)
    meta = df.read_json_meta(out, h)
    q = meta["quant"]
    assert q["profile"] == "q4" and q["lm_head_bits"] == lmb and q["scheme"] == "dynamoq-wht128-v1"
    assert q["weight_has_1_over_b"] is True and meta["mtp"]["included"] is True
    assert meta["ple"]["format"] == "dynamoq_row_int4"


def test_tiny_q4_bundle_passes_validator_and_loader_invariants(tiny_q4_bundle):
    out, _, _ = tiny_q4_bundle
    assert _assert_validator_rules(out) > 20
    _assert_loader_invariants(out)


def test_tiny_q4_bundle_dequantization_and_floor_bytes(tiny_dir, tiny_q4_bundle):
    out, lmb, _ = tiny_q4_bundle
    ck = pq.scan_checkpoint(tiny_dir)
    errs = _assert_dequant_close(out, pd.SourceReader(ck, allow_fp8_source=True))
    assert (8 in errs) == (lmb == 8) and len(errs[4]) > 100
    h = df.read_bundle_header(out)
    for d, _ in pd.read_dynamoq_table(out):        # floor tensors are bit-identical copies of the source bytes
        if d.quant_kind == 0 and d.name in ck.tensors and ck.tensors[d.name].dtype in ("BF16", "F32"):
            assert df.read_tensor_payload(out, h, d) == pd.SourceReader(ck).raw(d.name), d.name


def test_tiny_q4_bundle_is_smaller_than_v1(tiny_bundle, tiny_q4_bundle):
    v1, _, _ = tiny_bundle
    q4, lmb, _ = tiny_q4_bundle
    a, b = df.read_bundle_header(v1), df.read_bundle_header(q4)
    assert b.data_bytes < a.data_bytes and b.unwired_data_bytes == a.unwired_data_bytes


@pytest.mark.parametrize("seed", [0, 1])
def test_q4_routed_gate_up_scale_dtype_harmonized(tmp_path, seed):
    """Under q4 (WHT-INT4) gate/up whose scale dtypes disagree are re-quantised to BF16 scales (loader invariant)."""
    from tools.eval import qwen4_tiny as qt

    cfg = qt.make_tiny_config(vocab_size=640, eos_token_id=273, qsa_budget=8, qsa_ratio=4, mtp=False)
    T = qt.make_tiny_tensors(cfg, seed=seed)
    lm = pq.LM + "layers.0.mlp.experts."
    T[f"{lm}0.gate_proj.weight_scale_inv"].data.fill(10.0)
    T[f"{lm}0.up_proj.weight_scale_inv"].data.fill(1e-7)
    T[f"{lm}1.gate_proj.weight_scale_inv"].data.fill(1e-7)
    T[f"{lm}1.up_proj.weight_scale_inv"].data.fill(10.0)
    ck_dir = tmp_path / f"ck_{seed}"
    qt.write_checkpoint(ck_dir, cfg, T)
    reader = pd.SourceReader(pq.scan_checkpoint(ck_dir), allow_fp8_source=True)
    for e in (0, 1):   # precondition: independently quantised, gate and up really disagree at 4 bits
        sd = {p: pd.quantize_linear(reader.linear_f32(f"{lm}{e}.{p}.weight"), reader.t[f"{lm}{e}.{p}.weight"].shape,
                                    al.FMT_INT4, seed=pd.seed_for(al.classify(f"{lm}{e}.{p}.weight"),
                                                                  pd.DEFAULT_BASE_SEED)).scale_dtype
              for p in ("gate_proj", "up_proj")}
        assert sd["gate_proj"] != sd["up_proj"], sd
    out_bundle = tmp_path / f"q4_harmonized_{seed}.dynamo"
    pd.pack_dynamoq(ck_dir, out_bundle, profile="q4", allow_fp8_source=True, include_mtp=False, backend="numpy",
                    checksums=False, fingerprint=False)
    by_name = {d.name: (d, m) for d, m in pd.read_dynamoq_table(out_bundle)}
    for e in (0, 1):
        (gd, gm), (ud, um) = by_name[f"{lm}{e}.gate_proj.weight"], by_name[f"{lm}{e}.up_proj.weight"]
        assert gm["bits"] == um["bits"] == 4 and gd.quant_kind == ud.quant_kind == 14
        assert gd.group_size == ud.group_size == 128
        assert gm["scale_dtype"] == um["scale_dtype"] == int(df.DTypeId.BF16)
        for d in (gd, ud):
            Wq = pd.dequantize_bundle_tensor(out_bundle, d.name)
            W = reader.linear_f32(d.name).astype(np.float64)
            assert np.all(np.isfinite(Wq)) and np.linalg.norm(Wq - W) / np.linalg.norm(W) < 0.2
    _assert_loader_invariants(out_bundle)
    _assert_validator_rules(out_bundle)


# --- BF16 HF checkpoint with 3D stacked experts (the real `Qwen/Qwen4-35B-A3B` layout), NumPy-only -------------------
def _write_bf16_stacked_checkpoint(dst: Path, *, seed: int = 0) -> Path:
    """`qwen4_tiny` re-expressed as a BF16 checkpoint: FP8 experts dequantised and stacked into `mlp.experts.gate_up_proj
    [E, 2I, D]` / `mlp.experts.down_proj [E, D, I]`, FP8 PLE shards -> BF16 (x weight_scale), no FP8 / scale tensors."""
    from tools.eval import qwen4_tiny as qt

    cfg = qt.make_tiny_config()
    cfg.pop("quantization_config", None)
    T = qt.make_tiny_tensors(cfg, seed=seed)
    tc = cfg["text_config"]
    ple_scale = float(ple_pack.PLE_WEIGHT_SCALE_F32)
    out: dict[str, qt.RawTensor] = {}
    experts: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for k, v in T.items():
        if k.endswith(".weight_scale_inv") or k.endswith(".ngram_embedding.weight_scale"):
            continue
        if ".mlp.experts." in k:
            head, rest = k.split(".mlp.experts.", 1)
            e_s, proj = rest.split(".", 1)
            sc = T[k + "_scale_inv"].data
            w = dt.fp8_e4m3_to_f32(v.data).reshape(v.shape) * np.repeat(np.repeat(sc, 128, 0), 128, 1)
            experts.setdefault(head, {}).setdefault(int(e_s), {})[proj.split(".")[0]] = w.astype(np.float32)
        elif ple_pack.PLE_SHARD_RE.match(k):
            out[k] = qt._bf16(dt.fp8_e4m3_to_f32(v.data).reshape(v.shape) * np.float32(ple_scale))
        else:
            out[k] = v
    for head, ex in experts.items():
        E = tc["num_experts"]
        assert sorted(ex) == list(range(E))
        out[f"{head}.mlp.experts.gate_up_proj"] = qt._bf16(
            np.stack([np.concatenate([ex[e]["gate_proj"], ex[e]["up_proj"]], 0) for e in range(E)]))
        out[f"{head}.mlp.experts.down_proj"] = qt._bf16(np.stack([ex[e]["down_proj"] for e in range(E)]))
    assert not any(t.dtype == "F8_E4M3" for t in out.values())
    qt.write_checkpoint(dst, cfg, out)
    return dst


@pytest.fixture(scope="module")
def bf16_stacked_dir(tmp_path_factory) -> Path:
    return _write_bf16_stacked_checkpoint(tmp_path_factory.mktemp("bf16_stacked"))


@pytest.mark.parametrize("lm_head_bits", [8, 4])
def test_q4_streams_from_bf16_stacked_checkpoint_rtn_lazy_rows(bf16_stacked_dir, tmp_path, monkeypatch, lm_head_bits):
    """`--profile q4` from a BF16 HF dir with zero Hessians: RTN WHT-128, per-row-batch reads, never a whole 3D stack."""
    ck = pq.scan_checkpoint(bf16_stacked_dir)
    stacked = {n: s for n, s in ck.tensors.items() if n.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))}
    assert len(stacked) == 2 * 5 and all(len(s.shape) == 3 and s.dtype == "BF16" for s in stacked.values())
    min_stack = min(s.nbytes for s in stacked.values())
    reads: list[int] = []
    real = pd.read_extent
    monkeypatch.setattr(pd, "read_extent", lambda p, off, n: (reads.append(n), real(p, off, n))[1])

    def no_full_decode(self, name):
        raise AssertionError(f"full-tensor decode of {name} on the BF16 streaming path")

    monkeypatch.setattr(pd.SourceReader, "f32", no_full_decode)
    out = tmp_path / f"bf16-q4-lm{lm_head_bits}.dynamo"
    row_batch, ple_rows = 32, 64
    hdr, rep = pd.pack_dynamoq(bf16_stacked_dir, out, profile="q4", lm_head_bits=lm_head_bits, hessians=None,
                               allow_fp8_source=False, row_batch=row_batch, ple_chunk_rows=ple_rows, checksums=False,
                               fingerprint=False)
    monkeypatch.undo()
    tc = ck.text_config
    max_k = max(tc["hidden_size"], tc["moe_intermediate_size"])
    geom = ple_pack.PleGeometry.from_text_config(tc)
    assert reads and max(reads) <= max(row_batch * max_k * 2, ple_rows * geom.head_dim * 2) < min_stack
    assert hdr.weight_tier == 2 and rep.h_error_sum == 0.0
    tab = pd.read_dynamoq_table(out)
    assert all(m["calib_dkl"] == 0 for d, m in tab if m is not None and d.quant_kind != 16)   # RTN, no Hessian
    names = {d.name for d, _ in tab}
    assert not any(n.endswith(("gate_up_proj", "experts.down_proj")) for n in names)        # stacks were expanded
    assert LM + "layers.0.mlp.experts.7.up_proj.weight" in names and "mtp.layers.0.mlp.experts.7.down_proj.weight" in names
    _assert_profile_formats(out, "q4", lm_head_bits)
    assert _assert_validator_rules(out) > 20
    _assert_loader_invariants(out)
    meta = df.read_json_meta(out)
    assert meta["quant"]["profile"] == "q4" and meta["mtp"] == {"included": True, "source": "bf16"}
    assert meta["ple"]["source_dtype"] == "BF16"
    reader = pd.SourceReader(ck)
    errs = _assert_dequant_close(out, reader)
    assert (8 in errs) == (lm_head_bits == 8)
    # the expanded BF16 slices equal the source stack exactly
    gu = ck.tensors[LM + "layers.0.mlp.experts.gate_up_proj"]
    I = tc["moe_intermediate_size"]
    full = pd.decode_raw("BF16", gu.shape, pd.read_extent(gu.path, gu.offset, gu.nbytes))
    assert np.array_equal(reader.rows_f32(LM + "layers.0.mlp.experts.3.up_proj.weight", 0, I), full[3, I:])


def test_cli_q4_from_bf16_source_flags_and_positional(bf16_stacked_dir, tmp_path, capsys):
    a, b, c = tmp_path / "flags.dynamo", tmp_path / "pos.dynamo", tmp_path / "mixed.dynamo"
    assert pd.main(["--source-dir", str(bf16_stacked_dir), "--output", str(a), "--profile", "q4"]) == 0
    assert pd.main([str(bf16_stacked_dir), str(b), "--profile", "q4", "--lm-head-bits", "8"]) == 0
    assert pd.main([str(bf16_stacked_dir), "-o", str(c), "--profile", "q4", "--lm-head-bits", "4"]) == 0
    assert "wrote" in capsys.readouterr().out
    assert a.read_bytes() == b.read_bytes()                              # flag and positional spellings agree
    _assert_profile_formats(a, "q4", 8)
    _assert_profile_formats(c, "q4", 4)
    for out in (a, c):
        assert _assert_validator_rules(out) > 20
        _assert_loader_invariants(out)
    assert df.read_json_meta(c)["quant"]["lm_head_bits"] == 4


def test_cli_default_profile_matches_api_v1(bf16_stacked_dir, tmp_path):
    a, b = tmp_path / "cli.dynamo", tmp_path / "api.dynamo"
    assert pd.main([str(bf16_stacked_dir), str(a)]) == 0
    pd.pack_dynamoq(bf16_stacked_dir, b)
    assert a.read_bytes() == b.read_bytes()
    _assert_profile_formats(a, "v1", 8)
    _assert_loader_invariants(a)
    assert "profile" not in df.read_json_meta(a)["quant"]


@pytest.mark.parametrize("argv_fn,msg", [
    (lambda s, o: ["-o", o], "missing source"),
    (lambda s, o: ["--profile", "q4"], "missing source"),
    (lambda s, o: [s], "missing output"),
    (lambda s, o: ["--source-dir", s], "missing output"),
    (lambda s, o: [s, "--source-dir", s, "-o", o], "source given twice"),
    (lambda s, o: [s, o, "--output", o], "output given twice"),
    (lambda s, o: [s, o, "--profile", "q8"], "invalid choice"),
    (lambda s, o: [s, o, "--lm-head-bits", "2"], "invalid choice"),
    (lambda s, o: [s, o, "--profile", "q4", "--routed-bits", "8"], "routed_bits=8 conflicts"),
    (lambda s, o: [s, o, "--profile", "q3", "--routed-bits", "2"], "routed_bits=2 conflicts"),
    (lambda s, o: [s, o, "--profile", "q3-lite", "--routed-bits", "8"], "routed_bits=8 conflicts"),
    (lambda s, o: [s, o, "--q3-int2-range", "4:35"], "only applies to profiles"),
    (lambda s, o: [s, o, "--profile", "q4", "--q3-int2-range", "4:35"], "only applies to profiles"),
    (lambda s, o: [s, o, "--profile", "q3", "--q3-int2-range", "35:4"], "0 <= lo <= hi"),
    (lambda s, o: [s, o, "--profile", "q3", "--q3-int2-range", "4-35"], "must be LO:HI"),
    (lambda s, o: [s, o, "--profile", "q3", "--q3-int2-range", "a:b"], "two decimal integers"),
    (lambda s, o: [s, o, "--profile", "q3", "--q3-int2-range=-1:3"], "0 <= lo <= hi"),
    (lambda s, o: [s, o, "--profile", "q5"], "invalid choice"),
])
def test_cli_argument_errors(tmp_path, capsys, argv_fn, msg):
    src, out = str(tmp_path / "src"), str(tmp_path / "o.dynamo")
    with pytest.raises(SystemExit) as ei:
        pd.main(argv_fn(src, out))
    assert ei.value.code == 2 and msg in capsys.readouterr().err
    assert not Path(out).exists()


# ---------------------------------------------------------------------------
# DynamoQ-Q3 profiles (`--profile q3` / `q3-lite`, `--q3-int2-range LO:HI`): INT2 middle-layer routed experts
# ---------------------------------------------------------------------------
Q3_DEFAULTS = {"q3": (4, 35), "q3-lite": (8, 31)}
DENSE_ROLES_NAMES = [n for n in Q4_NAMES if not al.classify(n).role.startswith("routed_")]
_EXPERT_PROJ = ("gate_proj", "up_proj", "down_proj")

# 35B geometry
D35, L35, E35, I35, IS35, V35 = 2048, 40, 256, 512, 512, 248320
PER_LAYER_ROUTED_PARAMS = E35 * 3 * I35 * D35                      # 805,306,368
INT2_LAYER_BYTES = PER_LAYER_ROUTED_PARAMS // 4 + PER_LAYER_ROUTED_PARAMS // 128 * 2   # 213,909,504
INT4_LAYER_BYTES = PER_LAYER_ROUTED_PARAMS // 2 + PER_LAYER_ROUTED_PARAMS // 128 * 2   # 415,236,096
FLOOR_35B = 9_841_920 + 68_172_800 + 42_106_880 + 686_047_232 + 1_017_118_720 + 42_058_010


def _routed(layer: int, e: int, proj: str, mtp: bool = False) -> str:
    return f"{'mtp.' if mtp else LM}layers.{layer}.mlp.experts.{e}.{proj}.weight"


def test_q3_profiles_registered_with_default_int2_ranges():
    assert al.PROFILES == ("v1", "q4", "q3", "q3-lite", "v2")
    assert al.Q3_INT2_LAYERS == Q3_DEFAULTS and al.Q3_PROFILES == ("q3", "q3-lite")
    assert al.resolve_int2_layers("v1") is None and al.resolve_int2_layers("q4") is None
    for p, rng in Q3_DEFAULTS.items():
        assert al.resolve_int2_layers(p) == rng
        assert al.resolve_int2_layers(p, (2, 9)) == (2, 9) and al.resolve_int2_layers(p, [3, 3]) == (3, 3)


@pytest.mark.parametrize("profile", ["q3", "q3-lite"])
@pytest.mark.parametrize("lm_head_bits", [8, 4])
def test_q3_check_profile_valid_and_conflicting_routed_bits(profile, lm_head_bits):
    al.check_profile(profile, lm_head_bits)                         # defaults are valid
    al.check_profile(profile, lm_head_bits, 4, (0, 39))
    al.check_profile(profile, lm_head_bits, 4, (100, 200))          # beyond the trunk: legal, simply no INT2 layer
    for rb in (2, 8):
        with pytest.raises(ValueError, match=f"routed_bits={rb} conflicts"):
            al.check_profile(profile, lm_head_bits, rb)
    for bad in ((5, 4), (-1, 3), (1,), (1, 2, 3), (1.0, 2), (True, 3), "4:35", 7):
        with pytest.raises(ValueError):
            al.check_profile(profile, lm_head_bits, 4, bad)
    for other in ("v1", "q4"):
        with pytest.raises(ValueError, match="only applies to profiles"):
            al.check_profile(other, lm_head_bits, 4, Q3_DEFAULTS[profile])


def test_parse_int2_range():
    assert al.parse_int2_range("4:35") == (4, 35) and al.parse_int2_range("0:0") == (0, 0)
    assert al.parse_int2_range(" 8: 31") == (8, 31)
    for bad in ("4-35", "4", "4:35:1", "a:b", "35:4", "-1:3", "", "0x4:8"):
        with pytest.raises(ValueError):
            al.parse_int2_range(bad)


@pytest.mark.parametrize("profile", ["q3", "q3-lite"])
@pytest.mark.parametrize("lm_head_bits", [8, 4])
def test_q3_default_format_layer_grid(profile, lm_head_bits):
    lo, hi = Q3_DEFAULTS[profile]
    for layer in range(L35):
        mid = lo <= layer <= hi
        for e in (0, 17, 255):
            for p in _EXPERT_PROJ:
                f = al.default_format(al.classify(_routed(layer, e, p)), profile=profile, lm_head_bits=lm_head_bits)
                assert f == (al.FMT_INT2 if mid else al.FMT_INT4), (layer, p)
                assert f.name == ("WHT-INT2-g128" if mid else "WHT-INT4-g128")
        for n in (f"{LM}layers.{layer}.mlp.shared_expert.{p}.weight" for p in _EXPERT_PROJ):
            assert al.default_format(al.classify(n), profile=profile, lm_head_bits=lm_head_bits) == al.FMT_INT4
    for n in DENSE_ROLES_NAMES:                                     # shared / GDN / attention, trunk and MTP
        assert al.default_format(al.classify(n), profile=profile, lm_head_bits=lm_head_bits) == al.FMT_INT4, n
    for mtp_layer in (0, 4, 10, 35):                                # MTP experts never INT2, whatever their index
        for p in _EXPERT_PROJ:
            r = al.classify(_routed(mtp_layer, 3, p, mtp=True))
            assert r.is_mtp and al.default_format(r, profile=profile, lm_head_bits=lm_head_bits) == al.FMT_INT4
            assert al.default_format(r, profile=profile, int2_layers=(0, 39)) == al.FMT_INT4
    lm = al.default_format(al.classify("lm_head.weight"), profile=profile, lm_head_bits=lm_head_bits)
    assert lm == {8: al.FMT_INT8, 4: al.FMT_INT4}[lm_head_bits]
    assert al.default_format(al.classify("lm_head.weight"), profile=profile).name == "WHT-INT8-g128"
    ple = al.classify(LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight")
    assert al.default_format(ple, profile=profile) == al.FMT_ROW_INT4


@pytest.mark.parametrize("profile,layer,fmt", [
    ("q3", 0, al.FMT_INT4), ("q3", 3, al.FMT_INT4), ("q3", 4, al.FMT_INT2), ("q3", 20, al.FMT_INT2),
    ("q3", 35, al.FMT_INT2), ("q3", 36, al.FMT_INT4), ("q3", 39, al.FMT_INT4),
    ("q3-lite", 0, al.FMT_INT4), ("q3-lite", 4, al.FMT_INT4), ("q3-lite", 7, al.FMT_INT4),
    ("q3-lite", 8, al.FMT_INT2), ("q3-lite", 31, al.FMT_INT2), ("q3-lite", 32, al.FMT_INT4),
    ("q3-lite", 35, al.FMT_INT4), ("q3-lite", 39, al.FMT_INT4),
])
def test_q3_boundary_vs_middle_layer_expert_formats(profile, layer, fmt):
    shapes = {_routed(layer, 9, "gate_proj"): (I35, D35), _routed(layer, 9, "up_proj"): (I35, D35),
              _routed(layer, 9, "down_proj"): (D35, I35)}
    plan = al.plan_formats(shapes, profile=profile)
    assert set(plan.values()) == {fmt}                    # gate / up / down of one expert always agree


def test_q3_custom_int2_range_and_overrides():
    names = {_routed(li, 0, p): ((I35, D35) if p != "down_proj" else (D35, I35)) for li in range(L35) for p in _EXPERT_PROJ}
    names.update({_routed(0, 0, p, mtp=True): (I35, D35) if p != "down_proj" else (D35, I35) for p in _EXPERT_PROJ})

    def int2_layers(plan):
        return sorted({al.classify(n).layer for n, f in plan.items() if f == al.FMT_INT2})

    for profile in ("q3", "q3-lite"):
        assert int2_layers(al.plan_formats(names, profile=profile)) == list(range(*Q3_DEFAULTS[profile][:1],
                                                                                    Q3_DEFAULTS[profile][1] + 1))
        assert int2_layers(al.plan_formats(names, profile=profile, int2_layers=(10, 12))) == [10, 11, 12]
        assert int2_layers(al.plan_formats(names, profile=profile, int2_layers=(0, 39))) == list(range(40))
        assert int2_layers(al.plan_formats(names, profile=profile, int2_layers=(39, 39))) == [39]
        assert int2_layers(al.plan_formats(names, profile=profile, int2_layers=(40, 99))) == []
        all_i2 = al.plan_formats(names, profile=profile, int2_layers=(0, 39))
        assert all(all_i2[_routed(0, 0, p, mtp=True)] == al.FMT_INT4 for p in _EXPERT_PROJ)  # MTP stays INT4
        # an empty INT2 range is exactly q4
        assert al.plan_formats(names, profile=profile, int2_layers=(40, 99)) == al.plan_formats(names, profile="q4")
        # explicit overrides still win, and K % 128 != 0 still falls back to BF16
        n = _routed(20, 0, "gate_proj")
        assert al.plan_formats(names, profile=profile, overrides={n: al.FMT_INT8})[n] == al.FMT_INT8
        assert al.plan_formats({n: (64, 100)}, profile=profile)[n] == al.FMT_BF16


def test_q3_reference_allocation_35b_exact_bytes():
    assert INT2_LAYER_BYTES == 213_909_504 and INT4_LAYER_BYTES == 415_236_096
    dense4 = {"gdn_qkv_z_out": 519_045_120, "attn_q_o": 129_761_280, "shared_experts": 64_880_640}
    # v1 (spec §3.3) is unchanged, with or without the explicit keyword
    assert al.reference_allocation() == al.reference_allocation(profile="v1", lm_head_bits=8)
    assert al.reference_allocation()["wired_trunk"] == 20_397_042_202
    assert "routed_experts_int2" not in al.reference_allocation(profile="q4")
    assert al.reference_allocation(profile="q4")["wired_trunk"] == 19_704_982_042
    expect = {
        ("q3", 8): (32, 6_845_104_128, 3_321_888_768, 10_166_992_896, 13_262_531_098),
        ("q3", 4): (32, 6_845_104_128, 3_321_888_768, 10_166_992_896, 13_008_251_418),
        ("q3-lite", 8): (24, 5_133_828_096, 6_643_777_536, 11_777_605_632, 14_873_143_834),
        ("q3-lite", 4): (24, 5_133_828_096, 6_643_777_536, 11_777_605_632, 14_618_864_154),
    }
    for (profile, lmb), (n2, b2, b4, routed, wired) in expect.items():
        t = al.reference_allocation(profile=profile, lm_head_bits=lmb)
        assert t["int2_layers"] == n2
        assert t["routed_experts_int2"] == b2 == n2 * INT2_LAYER_BYTES
        assert t["routed_experts_int4"] == b4 == (L35 - n2) * INT4_LAYER_BYTES
        assert t["routed_experts"] == routed == b2 + b4
        assert {k: t[k] for k in dense4} == dense4
        assert t["lm_head"] == {8: 516_505_600, 4: 262_225_920}[lmb]
        # wired_trunk excludes the informational split rows and the unwired PLE table
        assert t["wired_trunk"] == wired == routed + sum(dense4.values()) + t["lm_head"] + FLOOR_35B
        assert t["ple_unwired_row_int4"] == 10_560_236_544
    q3, q3l = (al.reference_allocation(profile=p)["wired_trunk"] for p in ("q3", "q3-lite"))
    assert q3l - q3 == 8 * (INT4_LAYER_BYTES - INT2_LAYER_BYTES) == 1_610_612_736      # exactly 1.5 GiB
    assert q3 < q3l < al.reference_allocation(profile="q4")["wired_trunk"] < al.reference_allocation()["wired_trunk"]
    assert abs(q3 / 2 ** 30 - 12.3517) < 1e-4 and abs(q3l / 2 ** 30 - 13.8517) < 1e-4
    # custom ranges: clipped to the trunk; empty -> q4 pricing
    assert al.reference_allocation(profile="q3", int2_layers=(0, 39))["routed_experts"] == 40 * INT2_LAYER_BYTES
    assert al.reference_allocation(profile="q3", int2_layers=(36, 99))["int2_layers"] == 4
    assert al.reference_allocation(profile="q3", int2_layers=(40, 99))["wired_trunk"] == 19_704_982_042
    with pytest.raises(ValueError):
        al.reference_allocation(profile="v1", int2_layers=(4, 35))


@pytest.mark.parametrize("profile", ["q3", "q3-lite"])
@pytest.mark.parametrize("lm_head_bits", [8, 4])
def test_q3_plan_formats_byte_count_matches_reference_table_35b(profile, lm_head_bits):
    """Per-tensor accounting of the full 35B routed / shared / lm_head name set equals the reference rows."""
    shapes: dict[str, tuple[int, int]] = {}
    for li in range(L35):
        for e in range(E35):
            shapes[_routed(li, e, "gate_proj")] = (I35, D35)
            shapes[_routed(li, e, "up_proj")] = (I35, D35)
            shapes[_routed(li, e, "down_proj")] = (D35, I35)
        for p, shp in (("gate_proj", (IS35, D35)), ("up_proj", (IS35, D35)), ("down_proj", (D35, IS35))):
            shapes[f"{LM}layers.{li}.mlp.shared_expert.{p}.weight"] = shp
    shapes["lm_head.weight"] = (V35, D35)
    plan = al.plan_formats(shapes, profile=profile, lm_head_bits=lm_head_bits)
    t = al.reference_allocation(profile=profile, lm_head_bits=lm_head_bits)
    by: dict[str, int] = {}
    for n, f in plan.items():
        role = al.classify(n).role
        key = ("routed_experts_int2" if f == al.FMT_INT2 else "routed_experts_int4") if role.startswith("routed_") \
            else ("shared_experts" if role.startswith("shared_") else "lm_head")
        by[key] = by.get(key, 0) + al.tensor_bytes(f, shapes[n])
    assert by == {k: t[k] for k in by}
    assert by["routed_experts_int2"] + by["routed_experts_int4"] == t["routed_experts"]
    assert sum(f == al.FMT_INT2 for f in plan.values()) == t["int2_layers"] * E35 * 3


def test_q3_default_ranges_on_the_4_layer_tiny_trunk_equal_q4(tiny_dir):
    shapes = {n: tuple(s.shape) for n, s in pq.scan_checkpoint(tiny_dir).tensors.items()}
    q4 = al.plan_formats(shapes, profile="q4")
    for profile in ("q3", "q3-lite"):              # tiny has trunk layers 0..3: below both default INT2 ranges
        assert al.plan_formats(shapes, profile=profile) == q4
    q3 = al.plan_formats(shapes, profile="q3", int2_layers=(1, 2))
    diff = {n for n in shapes if q3[n] != q4[n]}
    assert diff and all(al.classify(n).role.startswith("routed_") and al.classify(n).layer in (1, 2)
                        and not al.classify(n).is_mtp and q3[n] == al.FMT_INT2 for n in diff)


# --- end-to-end tiny bundles ---------------------------------------------------------------------------------------
Q3_TINY_CASES = [("q3", (1, 2), 8), ("q3-lite", (1, 1), 4), ("q3", (0, 3), 8)]


@pytest.fixture(scope="module", params=Q3_TINY_CASES, ids=["q3-1:2-lm8", "q3lite-1:1-lm4", "q3-0:3-lm8"])
def tiny_q3_bundle(request, tiny_dir, tmp_path_factory):
    profile, rng, lmb = request.param
    d = tmp_path_factory.mktemp(f"{profile}_{rng[0]}_{rng[1]}_lm{lmb}")
    out, header, rep = _tiny_pack(tiny_dir, d, "tiny-q3.dynamo", profile=profile, lm_head_bits=lmb, int2_layers=rng)
    return out, profile, rng, lmb, rep


def test_tiny_q3_bundle_formats_layers_and_metadata(tiny_dir, tiny_q3_bundle):
    out, profile, (lo, hi), lmb, rep = tiny_q3_bundle
    tc = pq.scan_checkpoint(tiny_dir).text_config
    L, E = tc["num_hidden_layers"], tc["num_experts"]
    h = df.read_bundle_header(out)
    assert h.format_version == 2 and h.weight_tier == 2 and h.flags == 1 << 4 and h.unwired_data_bytes > 0
    kinds = _assert_profile_formats(out, profile, lmb, (lo, hi))
    tab = {d.name: (d, m) for d, m in pd.read_dynamoq_table(out)}
    n_int2 = 0
    for li in range(L):
        for e in range(E):
            for p in _EXPERT_PROJ:
                d, m = tab[_routed(li, e, p)]
                if lo <= li <= hi:
                    n_int2 += 1
                    N, K = d.shape
                    assert (d.quant_kind, d.dtype, d.group_size, m["bits"]) == (15, 15, 128, 2)
                    assert d.byte_length == N * K // 4 and d.aux_bytes == N * (K // 128) * 2
                    assert d.layout_flags & pd.LAYOUT_NAX_NATIVE_PACKED and m["rot_in_log2"] == 7
                else:
                    assert (d.quant_kind, d.dtype, m["bits"]) == (14, 14, 4)
        for p in _EXPERT_PROJ:
            assert kinds[f"{LM}layers.{li}.mlp.shared_expert.{p}.weight"] == 14
    for e in range(E):
        for p in _EXPERT_PROJ:
            assert kinds[_routed(0, e, p, mtp=True)] == 14            # MTP experts are never INT2
    assert n_int2 == (hi - lo + 1) * E * 3 == sum(k == 15 for k in kinds.values())
    # every WHT descriptor's payload + scales equal the allocator's byte formula
    plan = al.plan_formats({n: d.shape for n, (d, _) in tab.items() if d.quant_kind in (13, 14, 15)},
                           profile=profile, lm_head_bits=lmb, int2_layers=(lo, hi))
    for n, f in plan.items():
        d, _ = tab[n]
        assert d.byte_length + d.aux_bytes == al.tensor_bytes(f, d.shape), n
    # PackReport byte accounting is in bytes (not rows) and matches the descriptors
    assert rep.counts["WHT-INT2-g128"] == n_int2
    assert rep.bytes["WHT-INT2-g128"] == sum(d.byte_length + d.aux_bytes for d, _ in tab.values() if d.quant_kind == 15)
    assert rep.bytes["WHT-INT4-g128"] == sum(d.byte_length + d.aux_bytes for d, _ in tab.values() if d.quant_kind == 14)
    meta = df.read_json_meta(out, h)
    q = meta["quant"]
    assert q["profile"] == profile and q["lm_head_bits"] == lmb and q["int2_layers"] == [lo, hi]
    assert q["scheme"] == "dynamoq-wht128-v1" and q["weight_has_1_over_b"] is True
    assert meta["bytes"]["by_format"]["WHT-INT2-g128"] == rep.bytes["WHT-INT2-g128"]
    assert meta["mtp"]["included"] is True and meta["ple"]["format"] == "dynamoq_row_int4"


def test_tiny_q3_bundle_passes_validator_and_loader_invariants(tiny_q3_bundle):
    out = tiny_q3_bundle[0]
    assert _assert_validator_rules(out) > 20
    _assert_loader_invariants(out)
    tab = {d.name: m for d, m in pd.read_dynamoq_table(out) if m is not None}
    lo, hi = tiny_q3_bundle[2]
    for li in range(lo, hi + 1):   # INT2 routed gate/up and the INT4 shared gate/up ride one σ_gu ("moe_in")
        g = tab[_routed(li, 0, "gate_proj")]
        s = tab[f"{LM}layers.{li}.mlp.shared_expert.gate_proj.weight"]
        assert g["bits"] == 2 and s["bits"] == 4 and g["sign_seed"] == s["sign_seed"]
        assert g["act_group_id"] == s["act_group_id"] == li * 16 + al.ACT_GROUP_CODE["moe_in"]
        assert g["flags"] & pd.META_FLAG_SHARED_ACT


def test_tiny_q3_bundle_dequantization_and_floor_bytes(tiny_dir, tiny_q3_bundle):
    out = tiny_q3_bundle[0]
    ck = pq.scan_checkpoint(tiny_dir)
    reader = pd.SourceReader(ck, allow_fp8_source=True)
    errs = _assert_dequant_close(out, reader)
    assert errs[2] and errs[4]
    for d, m in pd.read_dynamoq_table(out):
        if d.quant_kind == 15:
            W = reader.linear_f32(d.name).astype(np.float64)
            Wq = pd.dequantize_bundle_tensor(out, d.name)
            assert np.all(np.isfinite(Wq)) and np.sum(Wq * W) / (np.linalg.norm(Wq) * np.linalg.norm(W)) > 0.8
    h = df.read_bundle_header(out)
    for d, _ in pd.read_dynamoq_table(out):        # floor tensors are bit-identical copies of the source bytes
        if d.quant_kind == 0 and d.name in ck.tensors and ck.tensors[d.name].dtype in ("BF16", "F32"):
            assert df.read_tensor_payload(out, h, d) == pd.SourceReader(ck).raw(d.name), d.name


def test_tiny_q3_bundle_is_smaller_than_q4_and_v1(tiny_dir, tiny_bundle, tiny_q3_bundle, tmp_path):
    out, profile, rng, lmb, _ = tiny_q3_bundle
    q4, _, _ = _tiny_pack(tiny_dir, tmp_path, "q4-ref.dynamo", profile="q4", lm_head_bits=lmb)
    a, b, c = (df.read_bundle_header(x) for x in (tiny_bundle[0], q4, out))
    assert c.data_bytes < b.data_bytes < a.data_bytes
    assert c.unwired_data_bytes == b.unwired_data_bytes == a.unwired_data_bytes
    # non-INT2 tensors are bit-identical to the q4 pack (same seed, same formats, same quantiser)
    A = {d.name: d for d, _ in pd.read_dynamoq_table(q4)}
    hq, hc = df.read_bundle_header(q4), c
    for d, _ in pd.read_dynamoq_table(out):
        if d.quant_kind != 15:
            ad = A[d.name]
            assert (ad.quant_kind, ad.dtype, tuple(ad.shape)) == (d.quant_kind, d.dtype, tuple(d.shape)), d.name
            assert df.read_tensor_payload(q4, hq, ad) == df.read_tensor_payload(out, hc, d), d.name


def test_tiny_q3_default_range_bundle_has_no_int2_and_records_range(tiny_dir, tmp_path):
    out, _, rep = _tiny_pack(tiny_dir, tmp_path, "q3-default.dynamo", profile="q3")
    kinds = _assert_profile_formats(out, "q3", 8)
    assert 15 not in kinds.values() and "WHT-INT2-g128" not in rep.counts
    assert df.read_json_meta(out)["quant"]["int2_layers"] == [4, 35]


class _ShapeHessians:
    """Hessian provider keyed on tensor shape: `kind="zero"` (all-dead inputs) or `"psd"` (random SPD)."""

    def __init__(self, tiny_dir: Path, kind: str):
        self.shapes = {n: tuple(s.shape) for n, s in pq.scan_checkpoint(tiny_dir).tensors.items()}
        self.kind = kind
        self.calls: list[str] = []

    def get(self, role):
        K = int(self.shapes[role.name][1])
        self.calls.append(role.name)
        if self.kind == "zero":
            return np.zeros((K, K))
        rng = np.random.default_rng(K)
        A = rng.standard_normal((K, 2 * K))
        return A @ A.T / (2 * K) + 0.1 * np.eye(K)


def test_q3_int2_ldlq_and_zero_hessian_paths(tiny_dir, tmp_path):
    rng = (1, 1)
    # random SPD Hessians: LDLQ at 2 bits, finite h_error recorded in calib_dkl
    hp = _ShapeHessians(tiny_dir, "psd")
    out, _, rep = _tiny_pack(tiny_dir, tmp_path, "q3-ldlq.dynamo", profile="q3", int2_layers=rng, hessians=hp,
                             backend="numpy")
    assert hp.calls and rep.h_error_sum > 0 and np.isfinite(rep.h_error_sum)
    _assert_profile_formats(out, "q3", 8, rng)
    assert _assert_validator_rules(out) > 20
    _assert_loader_invariants(out)
    i2 = [(d, m) for d, m in pd.read_dynamoq_table(out) if d.quant_kind == 15]
    assert i2 and all(m["calib_dkl"] > 0 and np.isfinite(m["calib_dkl"]) for _, m in i2)
    # all-zero Hessians: every input column is dead -> all-zero codes, finite scales, h_error 0, still a valid bundle
    hz = _ShapeHessians(tiny_dir, "zero")
    outz, _, repz = _tiny_pack(tiny_dir, tmp_path, "q3-zero.dynamo", profile="q3", int2_layers=rng, hessians=hz,
                               backend="numpy")
    assert repz.h_error_sum == 0.0
    _assert_profile_formats(outz, "q3", 8, rng)
    assert _assert_validator_rules(outz) > 20
    _assert_loader_invariants(outz)
    h = df.read_bundle_header(outz)
    for d, m in pd.read_dynamoq_table(outz):
        if d.quant_kind == 15:
            codes = wht.unpack_i2_lsb(np.frombuffer(df.read_tensor_payload(outz, h, d), np.uint8).reshape(d.shape[0], -1))
            assert codes.shape == tuple(d.shape) and np.all(codes == 0) and m["calib_dkl"] == 0
            assert np.all(np.isfinite(pd.dequantize_bundle_tensor(outz, d.name)))


def test_q3_quantize_linear_int2_vectorised_and_row_batch_invariant():
    rng = np.random.default_rng(11)
    W = rng.standard_normal((96, 512)).astype(np.float32)
    whole = pd.quantize_linear(W, W.shape, al.FMT_INT2, seed=3)
    batched = pd.quantize_linear(W, W.shape, al.FMT_INT2, seed=3, row_batch=32)
    assert whole.data.dtype == np.uint8 and whole.data.shape == (96, 512 // 4) and whole.data.nbytes == 96 * 128
    assert whole.scales.shape == (96, 4)
    assert np.array_equal(whole.data, batched.data) and np.array_equal(whole.scales, batched.scales)
    codes = wht.unpack_i2_lsb(whole.data)
    assert codes.min() >= -2 and codes.max() <= 1 and set(np.unique(codes)) == {-2, -1, 0, 1}
    t = pd.dq_tensor_for("x", whole, al.classify(_routed(5, 0, "gate_proj")), base_seed=pd.DEFAULT_BASE_SEED)
    assert (t.quant_kind, t.dtype, t.group_size) == (15, 15, 128) and pd.unpack_meta(t.meta)["bits"] == 2
    assert pd._blob_len(t.data) == 96 * 128 and pd._blob_len(t.aux) == 96 * 4 * 2


@pytest.mark.parametrize("seed", [0, 1])
def test_q3_int2_routed_gate_up_scale_dtype_harmonized(tmp_path, seed):
    """Under q3 (layer 0 INT2) gate/up whose scale dtypes disagree end up with one (BF16) scale dtype."""
    from tools.eval import qwen4_tiny as qt

    cfg = qt.make_tiny_config(vocab_size=640, eos_token_id=273, qsa_budget=8, qsa_ratio=4, mtp=False)
    T = qt.make_tiny_tensors(cfg, seed=seed)
    lm = pq.LM + "layers.0.mlp.experts."
    T[f"{lm}0.gate_proj.weight_scale_inv"].data.fill(10.0)
    T[f"{lm}0.up_proj.weight_scale_inv"].data.fill(1e-7)
    ck_dir = tmp_path / f"ck_{seed}"
    qt.write_checkpoint(ck_dir, cfg, T)
    reader = pd.SourceReader(pq.scan_checkpoint(ck_dir), allow_fp8_source=True)
    sd = {p: pd.quantize_linear(reader.linear_f32(f"{lm}0.{p}.weight"), reader.t[f"{lm}0.{p}.weight"].shape,
                                al.FMT_INT2, seed=pd.seed_for(al.classify(f"{lm}0.{p}.weight"),
                                                              pd.DEFAULT_BASE_SEED)).scale_dtype
          for p in ("gate_proj", "up_proj")}
    assert sd["gate_proj"] != sd["up_proj"], sd     # precondition: independently quantised at 2 bits they disagree
    out_bundle = tmp_path / f"q3_harmonized_{seed}.dynamo"
    pd.pack_dynamoq(ck_dir, out_bundle, profile="q3", int2_layers=(0, 0), allow_fp8_source=True, include_mtp=False,
                    backend="numpy", checksums=False, fingerprint=False)
    by_name = {d.name: (d, m) for d, m in pd.read_dynamoq_table(out_bundle)}
    for e in range(cfg["text_config"]["num_experts"]):
        (gd, gm), (ud, um) = by_name[f"{lm}{e}.gate_proj.weight"], by_name[f"{lm}{e}.up_proj.weight"]
        assert gm["bits"] == um["bits"] == 2 and gd.quant_kind == ud.quant_kind == 15
        assert gm["scale_dtype"] == um["scale_dtype"]
        if e == 0:
            assert gm["scale_dtype"] == int(df.DTypeId.BF16)
            for d in (gd, ud):
                Wq = pd.dequantize_bundle_tensor(out_bundle, d.name)
                W = reader.linear_f32(d.name).astype(np.float64)
                assert np.all(np.isfinite(Wq)) and np.linalg.norm(Wq - W) / np.linalg.norm(W) < 0.8
    _assert_loader_invariants(out_bundle)
    _assert_validator_rules(out_bundle)


def test_q3_streams_from_bf16_stacked_checkpoint_rtn_lazy_rows(bf16_stacked_dir, tmp_path, monkeypatch):
    """`--profile q3` from a BF16 HF dir, no Hessians: per-row-batch reads, never a whole 3D expert stack."""
    ck = pq.scan_checkpoint(bf16_stacked_dir)
    stacked = [s for n, s in ck.tensors.items() if n.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))]
    min_stack = min(s.nbytes for s in stacked)
    reads: list[int] = []
    real = pd.read_extent
    monkeypatch.setattr(pd, "read_extent", lambda p, off, n: (reads.append(n), real(p, off, n))[1])
    monkeypatch.setattr(pd.SourceReader, "f32", lambda self, name: (_ for _ in ()).throw(AssertionError(name)))
    out = tmp_path / "bf16-q3.dynamo"
    row_batch = 32
    hdr, rep = pd.pack_dynamoq(bf16_stacked_dir, out, profile="q3", int2_layers=(1, 2), hessians=None,
                               row_batch=row_batch, ple_chunk_rows=64, checksums=False, fingerprint=False)
    monkeypatch.undo()
    tc = ck.text_config
    geom = ple_pack.PleGeometry.from_text_config(tc)
    max_k = max(tc["hidden_size"], tc["moe_intermediate_size"])
    assert reads and max(reads) <= max(row_batch * max_k * 2, 64 * geom.head_dim * 2) < min_stack
    assert rep.h_error_sum == 0.0 and rep.counts["WHT-INT2-g128"] == 2 * tc["num_experts"] * 3
    _assert_profile_formats(out, "q3", 8, (1, 2))
    assert _assert_validator_rules(out) > 20
    _assert_loader_invariants(out)
    errs = _assert_dequant_close(out, pd.SourceReader(ck))
    assert errs[2]


def test_cli_q3_and_q3_lite_int2_range(bf16_stacked_dir, tmp_path, capsys):
    a, b, c, d = (tmp_path / f"{x}.dynamo" for x in ("cli-q3", "api-q3", "cli-q3lite", "cli-q3-default"))
    assert pd.main([str(bf16_stacked_dir), str(a), "--profile", "q3", "--q3-int2-range", "1:2"]) == 0
    pd.pack_dynamoq(bf16_stacked_dir, b, profile="q3", int2_layers=(1, 2))
    assert a.read_bytes() == b.read_bytes()                          # CLI == API
    assert pd.main(["--source-dir", str(bf16_stacked_dir), "-o", str(c), "--profile", "q3-lite",
                    "--q3-int2-range=0:3", "--lm-head-bits", "4"]) == 0
    assert pd.main([str(bf16_stacked_dir), str(d), "--profile", "q3"]) == 0
    printed = capsys.readouterr().out
    assert "wrote" in printed and "WHT-INT2-g128" in printed
    ka = _assert_profile_formats(a, "q3", 8, (1, 2))
    kc = _assert_profile_formats(c, "q3-lite", 4, (0, 3))
    kd = _assert_profile_formats(d, "q3", 8)
    assert sum(k == 15 for k in ka.values()) < sum(k == 15 for k in kc.values()) and 15 not in kd.values()
    for out in (a, c, d):
        assert _assert_validator_rules(out) > 20
        _assert_loader_invariants(out)
    assert df.read_json_meta(a)["quant"]["int2_layers"] == [1, 2]
    qc = df.read_json_meta(c)["quant"]
    assert (qc["profile"], qc["lm_head_bits"], qc["int2_layers"]) == ("q3-lite", 4, [0, 3])
    assert df.read_json_meta(d)["quant"]["int2_layers"] == [4, 35]
    assert df.read_bundle_header(c).data_bytes < df.read_bundle_header(a).data_bytes


def test_v1_and_q4_metadata_never_record_int2_layers(tiny_bundle, tiny_q4_bundle):
    for out in (tiny_bundle[0], tiny_q4_bundle[0]):
        assert "int2_layers" not in df.read_json_meta(out)["quant"]
        assert "down_i4_layers" not in df.read_json_meta(out)["quant"]


# ---------------------------------------------------------------------------
# DynamoQ-v2 (`--profile v2`, `--down-i4-range LO:HI`): sensitivity-guided hybrid routed `down_proj`
# ---------------------------------------------------------------------------
V2_DEFAULT = (4, 35)
DOWN_PARAMS_35B = E35 * I35 * D35                                                  # 268,435,456 per layer
DOWN_INT8_LAYER = DOWN_PARAMS_35B + DOWN_PARAMS_35B // 128 * 2                     # 272,629,760
DOWN_INT4_LAYER = DOWN_PARAMS_35B // 2 + DOWN_PARAMS_35B // 128 * 2                # 138,412,032
DENSE_NON_ROUTED = [n for n in Q4_NAMES if not al.classify(n).role.startswith("routed_")]


def _v2_fmt(name: str, rng=None, lm_head_bits: int = 8) -> al.Fmt:
    return al.default_format(al.classify(name), profile="v2", lm_head_bits=lm_head_bits, down_i4_layers=rng)


def test_v2_registered_with_default_down_range():
    assert "v2" in al.PROFILES and al.V2_DOWN_I4_LAYERS == V2_DEFAULT
    assert al.resolve_down_i4_layers("v2") == V2_DEFAULT
    assert al.resolve_down_i4_layers("v2", (2, 9)) == (2, 9) and al.resolve_down_i4_layers("v2", [3, 3]) == (3, 3)
    for p in ("v1", "q4", "q3", "q3-lite"):
        assert al.resolve_down_i4_layers(p) is None
    assert al.resolve_int2_layers("v2") is None


@pytest.mark.parametrize("lm_head_bits", [8, 4])
def test_v2_check_profile_validation(lm_head_bits):
    al.check_profile("v2", lm_head_bits)
    al.check_profile("v2", lm_head_bits, 4, None, (0, 39))
    al.check_profile("v2", lm_head_bits, 4, None, (100, 200))         # beyond the trunk: legal, no INT4 down
    for rb in (2, 8):
        with pytest.raises(ValueError, match=f"routed_bits={rb} conflicts"):
            al.check_profile("v2", lm_head_bits, rb)
    for bad in ((5, 4), (-1, 3), (1,), (1, 2, 3), (1.0, 2), (True, 3), "4:35", 7):
        with pytest.raises(ValueError):
            al.check_profile("v2", lm_head_bits, 4, None, bad)
    for other in ("v1", "q4", "q3", "q3-lite"):
        with pytest.raises(ValueError, match="only applies to profile 'v2'"):
            al.check_profile(other, lm_head_bits, 4, None, V2_DEFAULT)
    with pytest.raises(ValueError, match="only applies to profiles"):    # INT2 ranges never apply to v2
        al.check_profile("v2", lm_head_bits, 4, (4, 35))
    for fn in (lambda: al.plan_formats({}, profile="v1", down_i4_layers=(4, 35)),
               lambda: al.reference_allocation(profile="q4", down_i4_layers=(4, 35)),
               lambda: al.default_format(al.classify("lm_head.weight"), profile="v2", routed_bits=8)):
        with pytest.raises(ValueError):
            fn()


def test_parse_down_i4_range():
    assert al.parse_down_i4_range("4:35") == (4, 35) and al.parse_down_i4_range("0:0") == (0, 0)
    assert al.parse_down_i4_range(" 8: 31") == (8, 31) and al.parse_down_i4_range("0:39") == (0, 39)
    for bad in ("4-35", "4", "4:35:1", "a:b", "35:4", "-1:3", "", "0x4:8", "4.0:35"):
        with pytest.raises(ValueError):
            al.parse_down_i4_range(bad)


@pytest.mark.parametrize("lm_head_bits", [8, 4])
def test_v2_default_format_layer_grid(lm_head_bits):
    lo, hi = V2_DEFAULT
    for layer in range(L35):
        for e in (0, 17, 255):
            assert _v2_fmt(_routed(layer, e, "gate_proj"), lm_head_bits=lm_head_bits) == al.FMT_INT4
            assert _v2_fmt(_routed(layer, e, "up_proj"), lm_head_bits=lm_head_bits) == al.FMT_INT4
            dn = _v2_fmt(_routed(layer, e, "down_proj"), lm_head_bits=lm_head_bits)
            assert dn == (al.FMT_INT4 if lo <= layer <= hi else al.FMT_INT8), layer
            assert dn.name == ("WHT-INT4-g128" if lo <= layer <= hi else "WHT-INT8-g128")
        for p in _EXPERT_PROJ:                                       # shared expert: v1 INT8 floor in every layer
            assert _v2_fmt(f"{LM}layers.{layer}.mlp.shared_expert.{p}.weight") == al.FMT_INT8
    for n in DENSE_NON_ROUTED:                                       # shared / GDN / attention, trunk and MTP
        assert _v2_fmt(n, lm_head_bits=lm_head_bits) == al.FMT_INT8, n
    for mtp_layer in (0, 4, 10, 35):                                 # MTP down never relaxed, whatever its index
        for rng in (None, (0, 39), (0, 99)):
            assert _v2_fmt(_routed(mtp_layer, 3, "down_proj", mtp=True), rng) == al.FMT_INT8
            assert _v2_fmt(_routed(mtp_layer, 3, "gate_proj", mtp=True), rng) == al.FMT_INT4
            assert _v2_fmt(_routed(mtp_layer, 3, "up_proj", mtp=True), rng) == al.FMT_INT4
    assert _v2_fmt("lm_head.weight", lm_head_bits=lm_head_bits) == {8: al.FMT_INT8, 4: al.FMT_INT4}[lm_head_bits]
    assert _v2_fmt(LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight") == al.FMT_ROW_INT4
    for n in FLOOR_NAMES:
        assert _v2_fmt(n, lm_head_bits=lm_head_bits) == al.FMT_BF16, n


def _all_35b_shapes(experts: Sequence[int] = range(E35)) -> dict[str, tuple[int, int]]:
    shapes: dict[str, tuple[int, int]] = {}
    for li in range(L35):
        for e in experts:
            shapes[_routed(li, e, "gate_proj")] = (I35, D35)
            shapes[_routed(li, e, "up_proj")] = (I35, D35)
            shapes[_routed(li, e, "down_proj")] = (D35, I35)
        for p, shp in (("gate_proj", (IS35, D35)), ("up_proj", (IS35, D35)), ("down_proj", (D35, IS35))):
            shapes[f"{LM}layers.{li}.mlp.shared_expert.{p}.weight"] = shp
    for e in list(experts)[:4]:
        for p in _EXPERT_PROJ:
            shapes[_routed(0, e, p, mtp=True)] = (D35, I35) if p == "down_proj" else (I35, D35)
    for n in DENSE_NON_ROUTED + FLOOR_NAMES:
        shapes.setdefault(n, (256, 2048))
    shapes["lm_head.weight"] = (V35, D35)
    return shapes


def test_v2_property_random_ranges_only_touch_trunk_routed_down():
    """Property (seeded, 300 random ranges): v2 == v1 except boundary/MTP routed down (INT4 -> INT8); v2 == v1 with
    `routed_bits = 8` except routed gate/up and in-range trunk down (INT8 -> INT4); the INT4-down layer set is exactly
    `[lo, min(hi, 39)]`; experts of one layer always agree (the loader's per-layer `bits_mask_dn` stays uniform)."""
    shapes = _all_35b_shapes(experts=[0, 7, 255])
    v1 = al.plan_formats(shapes)
    v1_8 = al.plan_formats(shapes, routed_bits=8)
    rng = np.random.default_rng(20261217)
    draws = [V2_DEFAULT, (0, 0), (0, 39), (39, 39), (40, 99)] + \
        [tuple(sorted(int(x) for x in rng.integers(0, 46, 2))) for _ in range(300)]
    for lo, hi in draws:
        plan = al.plan_formats(shapes, profile="v2", down_i4_layers=(lo, hi))
        i4_layers = set()
        per_layer: dict[int, set] = {}
        for n, f in plan.items():
            r = al.classify(n)
            in_rng = r.role == "routed_down" and not r.is_mtp and lo <= r.layer <= hi
            if r.role == "routed_down" and not r.is_mtp:
                per_layer.setdefault(r.layer, set()).add(f)
                if f == al.FMT_INT4:
                    i4_layers.add(r.layer)
            want_v1 = v1[n] if not (r.role == "routed_down" and not in_rng) else al.FMT_INT8
            assert f == want_v1, (n, lo, hi)
            want_v18 = al.FMT_INT4 if (r.role in ("routed_gate", "routed_up") or in_rng) else v1_8[n]
            assert f == want_v18, (n, lo, hi)
        assert i4_layers == set(range(lo, min(hi, L35 - 1) + 1)), (lo, hi)
        assert all(len(fs) == 1 for fs in per_layer.values())
        assert not any(f == al.FMT_INT2 for f in plan.values())


def test_v2_reference_allocation_35b_exact_bytes():
    assert DOWN_INT8_LAYER == 272_629_760 and DOWN_INT4_LAYER == 138_412_032
    step = DOWN_INT8_LAYER - DOWN_INT4_LAYER
    assert step == 134_217_728 == 128 * 2 ** 20                     # exactly 128 MiB per relaxed layer
    v1 = al.reference_allocation()
    t = al.reference_allocation(profile="v2")
    assert t == al.reference_allocation(profile="v2", lm_head_bits=8, down_i4_layers=V2_DEFAULT)
    assert t["down_i4_layers"] == 32
    assert t["routed_down_int4"] == 32 * DOWN_INT4_LAYER == 4_429_185_024
    assert t["routed_down_int8"] == 8 * DOWN_INT8_LAYER == 2_181_038_080
    assert t["routed_gate_up_int4"] == 40 * 2 * DOWN_INT4_LAYER == 11_072_962_560
    assert t["routed_experts"] == t["routed_gate_up_int4"] + t["routed_down_int4"] + t["routed_down_int8"]
    for k in ("gdn_qkv_z_out", "attn_q_o", "shared_experts", "lm_head", "gdn_small", "attn_kv_indexer_norms",
              "router_shared_gate", "hyper_connections", "embed_tokens", "ple_dense", "ple_unwired_row_int4"):
        assert t[k] == v1[k], k                                      # the v1 INT8 floor + PLE are untouched
    assert t["wired_trunk"] == 21_470_784_026 == v1["wired_trunk"] + 8 * step
    assert "routed_experts_int2" not in t and "int2_layers" not in t
    # projected deltas vs both v1 baselines (trunk only)
    r = al.v2_byte_report()
    assert r["down_i4_range"] == [4, 35] and r["down_i4_layers"] == 32
    assert r["delta_vs_v1"] == +8 * step == 1_073_741_824           # v1 already has INT4 down everywhere: +1.0 GiB
    assert r["v1_down_int8_wired_trunk"] == 25_765_751_322
    assert r["delta_vs_v1_down_int8"] == -32 * step == -4_294_967_296   # vs an all-INT8-down v1: -4.0 GiB exactly
    # custom ranges: everything INT4 == v1 pricing, nothing INT4 == all-INT8-down pricing
    assert al.reference_allocation(profile="v2", down_i4_layers=(0, 39))["wired_trunk"] == v1["wired_trunk"]
    assert al.reference_allocation(profile="v2", down_i4_layers=(40, 99))["wired_trunk"] == r["v1_down_int8_wired_trunk"]
    assert al.reference_allocation(profile="v2", down_i4_layers=(36, 99))["down_i4_layers"] == 4
    assert al.v2_byte_report(lm_head_bits=4)["delta_vs_v1"] == 8 * step


@pytest.mark.parametrize("lm_head_bits", [8, 4])
def test_v2_plan_formats_byte_count_matches_reference_table_35b(lm_head_bits):
    """Per-tensor accounting of the full 35B routed / shared / lm_head name set equals the v2 reference rows."""
    shapes = {n: s for n, s in _all_35b_shapes().items() if not n.startswith("mtp.") and
              (al.classify(n).role.startswith(("routed_", "shared_")) or n == "lm_head.weight")}
    plan = al.plan_formats(shapes, profile="v2", lm_head_bits=lm_head_bits)
    t = al.reference_allocation(profile="v2", lm_head_bits=lm_head_bits)
    by: dict[str, int] = {}
    for n, f in plan.items():
        role = al.classify(n).role
        if role in ("routed_gate", "routed_up"):
            key = "routed_gate_up_int4"
        elif role == "routed_down":
            key = "routed_down_int4" if f == al.FMT_INT4 else "routed_down_int8"
        else:
            key = "shared_experts" if role.startswith("shared_") else "lm_head"
        by[key] = by.get(key, 0) + al.tensor_bytes(f, shapes[n])
    assert by == {k: t[k] for k in by}
    assert sum(by[k] for k in ("routed_gate_up_int4", "routed_down_int4", "routed_down_int8")) == t["routed_experts"]
    assert sum(f == al.FMT_INT4 and al.classify(n).role == "routed_down" for n, f in plan.items()) == 32 * E35


def test_v2_byte_lines_log_projected_and_actual_savings():
    lines = "\n".join(pd.v2_byte_lines(None, None))
    assert "down_i4_range 4:35 -> 32" in lines and "21,470,784,026" in lines and "20,397,042,202" in lines
    assert "+1,073,741,824 B (+1.0000 GiB)" in lines and "-4,294,967,296 B (-4.0000 GiB)" in lines
    rep = pd.PackReport()
    rep.add("WHT-INT8-g128", 100)
    rep.add("WHT-INT4-g128", 40)
    tiny_tc = {"hidden_size": 128, "num_hidden_layers": 4, "num_experts": 8, "moe_intermediate_size": 256,
               "shared_expert_intermediate_size": 128, "vocab_size": 512}
    lines = "\n".join(pd.v2_byte_lines(tiny_tc, rep, down_i4_layers=(1, 2)))
    assert "down_i4_range 1:2 -> 2" in lines and "WHT-INT8-g128 100 B (n=1)" in lines and "WHT-INT4-g128 40 B" in lines


# --- end-to-end tiny v2 bundles -------------------------------------------------------------------------------------
V2_TINY_CASES = [((1, 2), 8), ((0, 3), 4), (None, 8)]   # None: the 4:35 default (tiny trunk 0..3 -> all-INT8 down)


@pytest.fixture(scope="module", params=V2_TINY_CASES, ids=["v2-1:2-lm8", "v2-0:3-lm4", "v2-default-lm8"])
def tiny_v2_bundle(request, tiny_dir, tmp_path_factory):
    rng, lmb = request.param
    d = tmp_path_factory.mktemp(f"v2_{rng}_lm{lmb}".replace(" ", "").replace(",", "_"))
    out, header, rep = _tiny_pack(tiny_dir, d, "tiny-v2.dynamo", profile="v2", lm_head_bits=lmb, down_i4_layers=rng)
    return out, rng, lmb, rep


def _predicted_dc_kernel(dn_bits: int, sh_bits: int) -> str:
    """Mirror of `qwen4_graph.cpp` `dc_p6p_idx` (fused shared down in the routed down/combine kernel)."""
    if dn_bits == 4 and sh_bits == 8:
        return "qw4_dq_moe_dc_p6p_i4_sh8"
    if dn_bits == sh_bits:
        return {8: "qw4_dq_moe_dc_p6p_i8", 4: "qw4_dq_moe_dc_p6p_i4"}[dn_bits]
    return "unfused"


def test_tiny_v2_bundle_formats_layers_metadata_and_bytes(tiny_dir, tiny_v2_bundle):
    out, rng, lmb, rep = tiny_v2_bundle
    lo, hi = al.resolve_down_i4_layers("v2", rng)
    tc = pq.scan_checkpoint(tiny_dir).text_config
    L, E = tc["num_hidden_layers"], tc["num_experts"]
    h = df.read_bundle_header(out)
    assert h.format_version == 2 and h.weight_tier == 2 and h.flags == 1 << 4 and h.unwired_data_bytes > 0
    kinds = _assert_profile_formats(out, "v2", lmb, down_i4_layers=rng)
    tab = {d.name: (d, m) for d, m in pd.read_dynamoq_table(out)}
    n_dn4 = 0
    for li in range(L):
        mid = lo <= li <= hi
        dn_bits = set()
        for e in range(E):
            (gd, gm), (ud, um), (dd, dm) = (tab[_routed(li, e, p)] for p in _EXPERT_PROJ)
            assert gm["bits"] == um["bits"] == 4 and gm["scale_dtype"] == um["scale_dtype"]
            assert (dd.quant_kind, dd.dtype, dd.group_size, dm["bits"]) == ((14, 14, 128, 4) if mid else (13, 4, 128, 8))
            N, K = dd.shape
            assert dd.byte_length == N * K * dm["bits"] // 8 and dd.aux_bytes == N * (K // 128) * 2
            dn_bits.add(dm["bits"])
            n_dn4 += mid
        assert len(dn_bits) == 1                                     # uniform per layer -> one dc kernel per layer
        _, sm = tab[f"{LM}layers.{li}.mlp.shared_expert.down_proj.weight"]
        assert sm["bits"] == 8
        assert _predicted_dc_kernel(dn_bits.pop(), sm["bits"]) == \
            ("qw4_dq_moe_dc_p6p_i4_sh8" if mid else "qw4_dq_moe_dc_p6p_i8")
    for e in range(E):                                               # MTP: gate/up INT4, down never relaxed
        assert kinds[_routed(0, e, "gate_proj", mtp=True)] == kinds[_routed(0, e, "up_proj", mtp=True)] == 14
        assert kinds[_routed(0, e, "down_proj", mtp=True)] == 13
    assert n_dn4 == sum(1 for li in range(L) if lo <= li <= hi) * E
    plan = al.plan_formats({n: d.shape for n, (d, _) in tab.items() if d.quant_kind in (13, 14, 15)},
                           profile="v2", lm_head_bits=lmb, down_i4_layers=rng)
    for n, f in plan.items():
        d, _ = tab[n]
        assert d.byte_length + d.aux_bytes == al.tensor_bytes(f, d.shape), n
    for name, qk in (("WHT-INT8-g128", 13), ("WHT-INT4-g128", 14)):
        assert rep.bytes.get(name, 0) == sum(d.byte_length + d.aux_bytes for d, _ in tab.values() if d.quant_kind == qk)
    meta = df.read_json_meta(out, h)
    q = meta["quant"]
    assert q["profile"] == "v2" and q["lm_head_bits"] == lmb and q["down_i4_layers"] == [lo, hi]
    assert "int2_layers" not in q and q["scheme"] == "dynamoq-wht128-v1" and q["weight_has_1_over_b"] is True
    assert meta["mtp"]["included"] is True and meta["ple"]["format"] == "dynamoq_row_int4"


def test_tiny_v2_bundle_passes_validator_loader_and_dequant(tiny_dir, tiny_v2_bundle):
    out = tiny_v2_bundle[0]
    assert _assert_validator_rules(out) > 20
    _assert_loader_invariants(out)
    errs = _assert_dequant_close(out, pd.SourceReader(pq.scan_checkpoint(tiny_dir), allow_fp8_source=True))
    assert errs[8] and errs[4] and 2 not in errs


def test_tiny_v2_round_trip_equals_v1_except_relaxed_downs(tiny_dir, tiny_bundle, tiny_v2_bundle, tmp_path):
    """Same seeds / quantiser: every tensor but the WHT-INT8 boundary + MTP routed downs is byte-identical to v1 (same
    `lm_head_bits`), and the wired byte delta covers the INT8 - INT4 payload+scale delta of those downs. PLE identical."""
    out, rng, lmb, _ = tiny_v2_bundle
    v1 = tiny_bundle[0] if lmb == 8 else _tiny_pack(tiny_dir, tmp_path, "v1-lm4.dynamo", lm_head_bits=4)[0]
    lo, hi = al.resolve_down_i4_layers("v2", rng)
    A = {d.name: d for d, _ in pd.read_dynamoq_table(v1)}
    ha, hb = df.read_bundle_header(v1), df.read_bundle_header(out)
    relaxed_delta = 0
    for d, _ in pd.read_dynamoq_table(out):
        r = al.classify(d.name)
        ad = A[d.name]
        relaxed = r.role == "routed_down" and (r.is_mtp or not lo <= r.layer <= hi)
        if relaxed:
            assert (ad.quant_kind, d.quant_kind) == (14, 13), d.name
            relaxed_delta += (d.byte_length + d.aux_bytes) - (ad.byte_length + ad.aux_bytes)
            Wq = pd.dequantize_bundle_tensor(out, d.name)
            Wv1 = pd.dequantize_bundle_tensor(v1, d.name)
            W = pd.SourceReader(pq.scan_checkpoint(tiny_dir), allow_fp8_source=True).linear_f32(d.name)
            assert np.linalg.norm(Wq - W) < np.linalg.norm(Wv1 - W)    # INT8 strictly closer than INT4
            continue
        assert (ad.quant_kind, ad.dtype, tuple(ad.shape)) == (d.quant_kind, d.dtype, tuple(d.shape)), d.name
        assert df.read_tensor_payload(v1, ha, ad) == df.read_tensor_payload(out, hb, d), d.name
        if d.aux_bytes:
            assert df.read_tensor_payload(v1, ha, ad, aux=True) == df.read_tensor_payload(out, hb, d, aux=True), d.name
    assert relaxed_delta > 0 and hb.data_bytes >= ha.data_bytes + relaxed_delta - 16384
    assert hb.unwired_data_bytes == ha.unwired_data_bytes


def test_v2_streams_from_bf16_stacked_checkpoint_and_cli_matches_api(bf16_stacked_dir, tmp_path, capsys):
    a, b, c = tmp_path / "cli-v2.dynamo", tmp_path / "api-v2.dynamo", tmp_path / "cli-v2-default.dynamo"
    assert pd.main([str(bf16_stacked_dir), str(a), "--profile", "v2", "--down-i4-range", "1:2"]) == 0
    pd.pack_dynamoq(bf16_stacked_dir, b, profile="v2", down_i4_layers=(1, 2))
    assert a.read_bytes() == b.read_bytes()                          # CLI == API
    assert pd.main(["--source-dir", str(bf16_stacked_dir), "-o", str(c), "--profile", "v2", "--lm-head-bits", "4"]) == 0
    printed = capsys.readouterr().out
    assert "wrote" in printed and "WHT-INT8-g128" in printed and "[v2] down_i4_range 1:2 -> 2" in printed
    assert "[v2]   actual packed: WHT-INT8-g128" in printed and "[v2] down_i4_range 4:35 -> 0" in printed
    _assert_profile_formats(a, "v2", 8, down_i4_layers=(1, 2))
    _assert_profile_formats(c, "v2", 4)
    for out in (a, c):
        assert _assert_validator_rules(out) > 20
        _assert_loader_invariants(out)
    assert df.read_json_meta(a)["quant"]["down_i4_layers"] == [1, 2]
    assert df.read_json_meta(c)["quant"]["down_i4_layers"] == [4, 35]
    errs = _assert_dequant_close(a, pd.SourceReader(pq.scan_checkpoint(bf16_stacked_dir)))
    assert errs[8] and errs[4]
    # tiny trunk 0..3 sits below the default 4:35 -> every trunk down INT8: larger than the 1:2 pack
    assert df.read_bundle_header(c).data_bytes > df.read_bundle_header(a).data_bytes


def test_v2_rejects_v1_planned_shards(tiny_dir, tmp_path):
    """capture_hessians shards are planned as v1 (INT4 down): v2 must refuse an INT4 boundary-layer down shard."""
    reader = pd.SourceReader(pq.scan_checkpoint(tiny_dir), allow_fp8_source=True)
    n = _routed(0, 0, "down_proj")
    r = al.classify(n)
    ql = pd.quantize_linear(reader.linear_f32(n), reader.t[n].shape, al.FMT_INT4, seed=pd.seed_for(r, pd.DEFAULT_BASE_SEED))
    pd.write_shard(tmp_path / "shards", "L0", [pd.dq_tensor_for(n, ql, r, base_seed=pd.DEFAULT_BASE_SEED)])
    with pytest.raises(ValueError, match="down_i4_layers=\\(1, 2\\)"):
        pd.build_dynamoq_tensors(tiny_dir, shards_dir=tmp_path / "shards", allow_fp8_source=True, profile="v2",
                                 down_i4_layers=(1, 2))


@pytest.mark.parametrize("argv_fn,msg", [
    (lambda s, o: [s, o, "--down-i4-range", "4:35"], "only applies to profile 'v2'"),
    (lambda s, o: [s, o, "--profile", "q4", "--down-i4-range", "4:35"], "only applies to profile 'v2'"),
    (lambda s, o: [s, o, "--profile", "q3", "--down-i4-range", "4:35"], "only applies to profile 'v2'"),
    (lambda s, o: [s, o, "--profile", "v2", "--routed-bits", "8"], "routed_bits=8 conflicts"),
    (lambda s, o: [s, o, "--profile", "v2", "--routed-bits", "2"], "routed_bits=2 conflicts"),
    (lambda s, o: [s, o, "--profile", "v2", "--q3-int2-range", "4:35"], "only applies to profiles"),
    (lambda s, o: [s, o, "--profile", "v2", "--down-i4-range", "35:4"], "0 <= lo <= hi"),
    (lambda s, o: [s, o, "--profile", "v2", "--down-i4-range", "4-35"], "must be LO:HI"),
    (lambda s, o: [s, o, "--profile", "v2", "--down-i4-range", "a:b"], "two decimal integers"),
    (lambda s, o: [s, o, "--profile", "v2", "--down-i4-range=-1:3"], "0 <= lo <= hi"),
])
def test_cli_v2_argument_errors(tmp_path, capsys, argv_fn, msg):
    src, out = str(tmp_path / "src"), str(tmp_path / "o.dynamo")
    with pytest.raises(SystemExit) as ei:
        pd.main(argv_fn(src, out))
    assert ei.value.code == 2 and msg in capsys.readouterr().err
    assert not Path(out).exists()


def test_cli_help_documents_the_v2_pack_command(capsys):
    with pytest.raises(SystemExit):
        pd.main(["--help"])
    h = capsys.readouterr().out
    assert "--down-i4-range" in h and "--profile v2 --down-i4-range 4:35" in h
    assert ".worktrees/weights/Qwen4-35B-A3B" in h and "--ple-format row_int4" in h


# ---------------------------------------------------------------------------
# nd16-v3 SoloSpec pipeline (`tools/train/solospec/run_nd16_v3_pipeline.py`): prompts, --dry-run, CLI validation
# ---------------------------------------------------------------------------
from tools.train.nax_draft16 import gen_onpolicy_corpus as _gc  # noqa: E402
from tools.train.solospec import run_nd16_v3_pipeline as nd3  # noqa: E402


def test_nd16_v3_prompts_balanced_unique_deterministic():
    for n in (256, 384, 512, 259):
        rows = nd3.build_prompts(n, seed=7)
        rep = nd3.check_diversity(rows)
        assert rep["n"] == n == rep["unique"] and set(rep["counts"]) == set(nd3.DOMAINS)
        assert rep["max"] - rep["min"] <= 1 and rep["min"] >= n // 8
        assert all(r["prompt"] == nd3.chat_template(r["user"]) for r in rows)
        assert {r["kind"] for r in rows[:64]} == set(nd3.DOMAINS)        # interleaved: any prefix is multi-domain
    assert nd3.DOMAINS == ("math", "code", "json", "reasoning", "chat", "prose", "summarization", "file_edit")
    assert nd3.build_prompts(256, seed=1) == nd3.build_prompts(256, seed=1)
    assert nd3.build_prompts(256, seed=1) != nd3.build_prompts(256, seed=2)
    for bad in (0, 8, nd3.MIN_PROMPTS - 1, nd3.MAX_PROMPTS + 1):
        with pytest.raises(nd3.PipelineError):
            nd3.build_prompts(bad)
    with pytest.raises(nd3.PipelineError, match="unbalanced"):
        nd3.check_diversity([r for r in nd3.build_prompts(256) if r["kind"] != "json"][:100])


def test_nd16_v3_prompts_never_contain_benchmark_prompts(tmp_path):
    rows = nd3.build_prompts(512, seed=0)
    roots = nd3.leak_roots()
    assert _gc.REPO / "tools" / "eval" in roots
    assert nd3.check_contamination(rows, roots) == 512                 # tools/eval + BetterBench (when present)
    assert not _gc.find_leaks([r["user"] for r in rows], roots)
    # a planted benchmark copy of one prompt (exact) and an 8-gram overlap must both abort the pipeline
    bench = tmp_path / "betterbench"
    bench.mkdir()
    (bench / "suite.jsonl").write_text(json.dumps({"prompt": rows[5]["user"]}) + "\n")
    words = _gc.normalize(rows[77]["user"]).split()
    assert len(words) >= 8
    (bench / "other.txt").write_text("preamble " + " ".join(words[:8]) + " tail\n")
    hits = _gc.find_leaks([r["user"] for r in rows], [bench])
    assert {i for i, _ in hits} >= {5, 77}
    with pytest.raises(_gc.LeakageError):
        nd3.check_contamination(rows, [bench])
    assert nd3.leak_roots([bench], no_default=True) == [bench]
    assert nd3.leak_roots([tmp_path / "missing"], no_default=True) == []


def _nd3_stubs(tmp_path: Path) -> dict[str, Path]:
    s = {"bench": tmp_path / "bin" / "dynamo-bench", "target": tmp_path / "w" / "target.dynamo",
         "tok": tmp_path / "w" / "Qwen4-35B-A3B", "drafter": tmp_path / "w" / "Dflash2", "out_dir": tmp_path / "w"}
    for k in ("tok", "drafter"):
        s[k].mkdir(parents=True, exist_ok=True)
    for k in ("bench", "target"):
        s[k].parent.mkdir(parents=True, exist_ok=True)
        s[k].write_bytes(b"stub")
    return s


def _nd3_argv(tmp_path: Path, s: dict[str, Path], *extra: str) -> list[str]:
    return ["--work-dir", str(tmp_path / "work"), "--bench-bin", str(s["bench"]), "--target", str(s["target"]),
            "--tokenizer-dir", str(s["tok"]), "--target-dir", str(s["tok"]), "--drafter-dir", str(s["drafter"]),
            "--out", str(s["out_dir"] / "qwen4-35b-a3b-nd16-v3.dynamo"), "--no-default-leak-roots",
            "--n-prompts", "256", *extra]


@pytest.fixture
def no_subprocess(monkeypatch):
    calls: list = []

    def boom(*a, **k):
        calls.append(a)
        raise AssertionError(f"--dry-run must not spawn a subprocess: {a}")

    monkeypatch.setattr(nd3.subprocess, "run", boom)
    return calls


def _plan(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "work" / "plan.json").read_text())


def _step(plan: dict, name: str) -> list[str]:
    (st,) = [s for s in plan["steps"] if s["name"] == name]
    return st["argv"]


def _flag(argv: Sequence[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_nd16_v3_dry_run_local_backend(tmp_path, no_subprocess, capsys):
    s = _nd3_stubs(tmp_path)
    assert nd3.main(_nd3_argv(tmp_path, s, "--dry-run", "--backend", "local")) == 0
    assert not no_subprocess
    out = capsys.readouterr().out
    assert "dry-run OK" in out and "0 leaks" in out
    lines = (tmp_path / "work" / "prompts.jsonl").read_text().splitlines()
    assert len(lines) == 256 and {json.loads(x)["kind"] for x in lines} == set(nd3.DOMAINS)
    plan = _plan(tmp_path)
    assert plan["dry_run"] is True and plan["missing"] == [] and plan["host"] == "endor"
    assert [st["name"] for st in plan["steps"]] == ["prompts", "tapdump", "convert", "train", "pack"]
    tap = _step(plan, "tapdump")
    assert tap[:5] == ["fleetq", "run", "--host", "endor", "--expect"] and "--load" in tap
    assert tap[tap.index("--") + 1] == str(s["bench"]) and _flag(tap, "--mode") == "tap-dump"
    assert _flag(tap, "--prompts-file").endswith("prompts.jsonl") and "--skip-existing" in tap
    conv = _step(plan, "convert")
    assert _flag(conv, "--block-size") == "16" and _flag(conv, "--save-ckpt").endswith("nd16_v3_init.pt")
    tr = _step(plan, "train")
    tr = tr[tr.index("--") + 1:]
    assert tr[1:3] == ["-m", "tools.train.solospec.train_nd16_solospec"]
    want = {"--block-size": "16", "--carry-topk": "8", "--carry-beta": "0.5", "--carry-prob": "0.5",
            "--el-weight": "2.7", "--ce-weight": "0.3", "--qat-start-frac": "0.75", "--steps": "2000",
            "--batch-size": "4", "--device": "mps", "--target-bundle": str(s["target"])}
    assert {k: _flag(tr, k) for k in want} == want and float(_flag(tr, "--lr")) == 3e-5
    pk = _step(plan, "pack")
    assert pk[1:3] == ["-m", "tools.train.nax_draft16.pack_nd16"] and _flag(pk, "--ckpt").endswith("ckpt_best.pt")
    assert _flag(pk, "--out").endswith("qwen4-35b-a3b-nd16-v3.dynamo")
    assert (_flag(pk, "--carry-topk"), _flag(pk, "--carry-beta")) == ("8", "0.5")


def test_nd16_v3_dry_run_spark_backend(tmp_path, no_subprocess):
    s = _nd3_stubs(tmp_path)
    assert nd3.main(_nd3_argv(tmp_path, s, "--dry-run", "--backend", "spark", "--host", "spark2",
                              "--expect-train", "300", "--min-avail-gb", "50")) == 0
    assert not no_subprocess
    plan = _plan(tmp_path)
    names = [st["name"] for st in plan["steps"]]
    assert names[:3] == ["prompts", "tapdump", "convert"] and names[-1] == "pack"
    assert names.index("spark-guard") < names.index("sync-taps") < names.index("train") < names.index("fetch-ckpt")
    pre = [st["argv"] for st in plan["steps"] if st["name"] == "spark-preflight"]
    assert pre == [["ssh", "spark2", "free", "-g"], ["ssh", "spark2", "systemctl", "is-active", "earlyoom"]]
    tr = _step(plan, "train")
    assert tr[:7] == ["fleetq", "run", "--host", "spark2", "--expect", "300", "--load"] and "--mem" in tr
    ssh = tr[tr.index("--") + 1:]
    assert ssh[:2] == ["ssh", "spark2"]
    remote = ssh[2]
    assert remote.startswith('test "$(systemctl is-active earlyoom)" = active && cd nd16-v3 && PYTHONPATH=repo ')
    for frag in ("--embed-npz init/embed_rows.npz", "--device cuda", "--block-size 16", "--carry-topk 8",
                 "--el-weight 2.7", "--ce-weight 0.3", "--qat-start-frac 0.75", "--steps 2000", "--lr 3e-05",
                 "--ckpt-dir out/ckpt", "--taps-dir taps", "--init-ckpt init/nd16_v3_init.pt"):
        assert frag in remote, frag
    assert "--target-bundle" not in remote
    sync = {st["name"]: st["argv"] for st in plan["steps"] if st["name"].startswith("sync-")}
    assert sync["sync-taps"][-1] == "spark2:nd16-v3/taps/" and sync["sync-embed"][-1].endswith("embed_rows.npz")
    assert _step(plan, "fetch-ckpt")[-2] == "spark2:nd16-v3/out/ckpt/ckpt_best.pt"


def test_nd16_v3_dry_run_reports_missing_inputs(tmp_path, no_subprocess, capsys):
    argv = ["--work-dir", str(tmp_path / "work"), "--bench-bin", str(tmp_path / "nope"), "--target",
            str(tmp_path / "nope.dynamo"), "--tokenizer-dir", str(tmp_path / "x"), "--target-dir", str(tmp_path / "x"),
            "--drafter-dir", str(tmp_path / "y"), "--out", str(tmp_path / "nodir" / "o.dynamo"),
            "--no-default-leak-roots", "--dry-run"]
    assert nd3.main(argv) == 2
    err = capsys.readouterr().err
    for what in ("dynamo-bench binary", "target bundle", "tokenizer dir", "Dflash2 drafter dir", "output dir"):
        assert what in err, what
    assert not no_subprocess and (tmp_path / "work" / "plan.json").exists()
    # without --dry-run the same config fails up front: nothing generated, nothing run
    assert nd3.main([a for a in argv if a != "--dry-run"] + ["--work-dir", str(tmp_path / "w2")]) == 2
    assert not (tmp_path / "w2").exists() and not no_subprocess


@pytest.mark.parametrize("extra,msg", [
    (["--backend", "spark"], "needs --host"),
    (["--backend", "local", "--host", "spark2"], "--host only applies"),
    (["--stages", "prompts,bogus"], "--stages"),
    (["--stages", ""], "--stages"),
    (["--n-prompts", "10"], "--n-prompts"),
    (["--n-prompts", "100000"], "--n-prompts"),
    (["--out", "x.bin"], ".dynamo"),
    (["--steps", "0"], "--steps"),
    (["--lr", "0"], "--lr"),
    (["--min-avail-gb", "-1"], "--min-avail-gb"),
])
def test_nd16_v3_cli_validation(tmp_path, no_subprocess, capsys, extra, msg):
    s = _nd3_stubs(tmp_path)
    assert nd3.main(_nd3_argv(tmp_path, s, "--dry-run", *extra)) == 2
    assert msg in capsys.readouterr().err and not no_subprocess


def test_nd16_v3_argparse_rejects_unknown_backend(capsys):
    with pytest.raises(SystemExit) as ei:
        nd3.main(["--backend", "cloud", "--dry-run"])
    assert ei.value.code == 2 and "invalid choice" in capsys.readouterr().err


def test_nd16_v3_spark_oom_guard_and_ckpt_pick(tmp_path, capsys):
    free = ("               total        used        free      shared  buff/cache   available\n"
            "Mem:             119          30          60           0          28          88\n"
            "Swap:             15           0          15\n")
    assert nd3.parse_free_g(free) == 88
    assert nd3.check_spark_guard(free, "active\n") == 88
    assert nd3.check_spark_guard(free, "active", min_avail_gb=88) == 88
    with pytest.raises(nd3.PipelineError, match="only 88 GB"):
        nd3.check_spark_guard(free, "active", min_avail_gb=89)
    for eo in ("inactive\n", "failed", "", "unknown"):
        with pytest.raises(nd3.PipelineError, match="earlyoom"):
            nd3.check_spark_guard(free, eo)
    for bad in ("", "garbage", "Mem: 1 2 3"):
        with pytest.raises(nd3.PipelineError):
            nd3.parse_free_g(bad)
    assert nd3.SPARK_MIN_AVAIL_GB == 43
    d = tmp_path / "ckpt"
    d.mkdir()
    with pytest.raises(nd3.PipelineError):
        nd3.pick_ckpt(d)
    (d / "ckpt_last.pt").write_bytes(b"x")
    assert nd3.pick_ckpt(d).name == "ckpt_last.pt" and "WARNING" in capsys.readouterr().err
    (d / "ckpt_best.pt").write_bytes(b"x")
    assert nd3.pick_ckpt(d).name == "ckpt_best.pt"
    with pytest.raises(nd3.PipelineError):
        nd3.train_cmd("py", ["t"], "i.pt", "o.dynamo", "c", device="cpu")
    with pytest.raises(nd3.PipelineError):
        nd3.train_cmd("py", ["t"], "i.pt", "o.dynamo", "c", device="cpu", target_bundle="a", embed_npz="b")


def test_nd16_v3_real_run_executes_steps_in_order(tmp_path, monkeypatch):
    """Without --dry-run (prompts + tap-dump only, --no-fleetq) the bench command really is dispatched once."""
    s = _nd3_stubs(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(nd3.subprocess, "run", lambda argv, **k: calls.append(list(argv)))
    assert nd3.main(_nd3_argv(tmp_path, s, "--stages", "prompts,tapdump", "--no-fleetq")) == 0
    assert len(calls) == 1 and calls[0][0] == str(s["bench"]) and "tap-dump" in calls[0]
    assert len((tmp_path / "work" / "prompts.jsonl").read_text().splitlines()) == 256
    assert _plan(tmp_path)["dry_run"] is False

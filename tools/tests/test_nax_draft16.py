"""Tests for Qwen4 NAX-Draft-16 offline tooling: shortlist LUT, WHT-INT4 QAT/pack, ref forward, loss, v2 bundle."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.common import dynamo_format as df  # noqa: E402
from tools.train.nax_draft16 import (  # noqa: E402
    QW4_FLAG_DRAFTER_BUNDLE,
    NaxDraft16Spec,
    build_shortlist_lut,
    fwht128_np,
    nax_draft16_forward_np,
    nax_draft16_loss_np,
    pack_nax_draft16_bundle,
    quantize_wht_int4_g128,
    rne_bf16_np,
)
from tools.train.nax_draft16.pack_nd16 import QWEN4_CHAT_SPECIALS, make_synthetic_weights  # noqa: E402


def _tiny_spec() -> NaxDraft16Spec:
    return NaxDraft16Spec(
        layers=2,
        hidden=128,
        heads=1,
        kv_heads=1,
        head_dim=128,
        inter=256,
        block_size=16,
        shortlist_size=256,
        sliding_window=512,
        tap_layers=(19, 23),
        pre_mixer=True,
        pre_mixer_streams=2,
        target_hidden=128,
        target_config_sha256="ab" * 32,
    )


def test_shortlist_lut_preserves_all_chat_specials() -> None:
    vocab = 248320
    rng = np.random.default_rng(1)
    freq = rng.integers(10, 1000, size=vocab, dtype=np.int64)
    # Force specials to have zero frequency to prove they are still preserved!
    freq[list(QWEN4_CHAT_SPECIALS)] = 0
    lut = build_shortlist_lut(freq, 32768)
    assert lut.shape == (32768,)
    assert lut.dtype == np.uint32
    assert len(np.unique(lut)) == 32768
    lut_set = set(lut.tolist())
    for sp in QWEN4_CHAT_SPECIALS:
        assert sp in lut_set


def test_fwht128_orthogonality_and_wht_int4_roundtrip() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 256)).astype(np.float32)
    # H_128 is symmetric orthogonal: fwht128(fwht128(x)) / 128 == x
    recon = fwht128_np(fwht128_np(x)) / 128.0
    np.testing.assert_allclose(recon, x, rtol=1e-5, atol=1e-5)

    w = rng.standard_normal((16, 256)).astype(np.float32)
    q_bytes, s_bytes, meta, w_deq = quantize_wht_int4_g128(w, sign_seed=99, sign_mode=2, scale_dtype="f16", rotate=True)
    assert len(q_bytes) == 16 * 256 // 2
    assert len(s_bytes) == 16 * (256 // 128) * 2
    parsed = df.unpack_dynamoq_meta(meta)
    assert parsed["bits"] == 4
    assert parsed["rot_in_log2"] == 7
    assert parsed["sign_mode"] == 2
    assert parsed["sign_seed"] == 99

    # Exact dot-product relation: fwht128(sigma * x) @ w_deq^T ≈ x @ w^T
    signs = df.splitmix64_signs(99, 256).astype(np.float32)
    x_rot = fwht128_np(x * signs[None, :])
    y_q = x_rot @ w_deq.T
    y_exact = x @ w.T
    rel_err = np.linalg.norm(y_q - y_exact) / np.linalg.norm(y_exact)
    assert rel_err < 0.25  # 4-bit random Gaussian weight reconstruction sanity


def test_loss_nonnegative_and_zero_on_exact_match() -> None:
    rng = np.random.default_rng(3)
    logits = rng.standard_normal((4, 15, 128))
    mx = np.max(logits, axis=-1, keepdims=True)
    q = np.exp(logits - mx)
    q /= np.sum(q, axis=-1, keepdims=True)
    tot0, kl0, rej0 = nax_draft16_loss_np(q, logits)
    assert abs(tot0) < 1e-12
    assert abs(kl0) < 1e-12
    assert abs(rej0) < 1e-12

    p_other = rng.dirichlet(np.ones(128), size=(4, 15))
    tot1, kl1, rej1 = nax_draft16_loss_np(p_other, logits)
    assert tot1 > 0.0 and kl1 >= 0.0 and 0.0 <= rej1 <= 1.0


def test_reference_forward_determinism_and_causality() -> None:
    spec = _tiny_spec()
    rng = np.random.default_rng(11)
    raw = make_synthetic_weights(spec, rng)
    q_weights = {}
    for k, arr in raw.items():
        if k.endswith(("fc.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight", "shortlist_head.weight")):
            _, _, _, w_deq = quantize_wht_int4_g128(arr, sign_seed=17, sign_mode=2, rotate=True)
            q_weights[k] = {"w_dequant": w_deq, "sign_seed": 17, "sign_mode": 2, "rotate": True}
        else:
            q_weights[k] = rne_bf16_np(arr)

    taps = rne_bf16_np(rng.standard_normal((4, spec.fusion_in)).astype(np.float32) * 0.1)
    x0 = rne_bf16_np(rng.standard_normal((16, spec.hidden)).astype(np.float32) * 0.1)
    logits_a, _, kv_len = nax_draft16_forward_np(spec, q_weights, taps_ingest_bf=taps, x0_block_bf=x0)
    assert kv_len == 4
    logits_b, _, _ = nax_draft16_forward_np(spec, q_weights, taps_ingest_bf=taps, x0_block_bf=x0)
    assert np.array_equal(logits_a, logits_b)

    # Mutating future block row 10 cannot affect row 0..9 logits under causal mask!
    x0_mut = x0.copy()
    x0_mut[10:] += 5.0
    x0_mut = rne_bf16_np(x0_mut)
    logits_c, _, _ = nax_draft16_forward_np(spec, q_weights, taps_ingest_bf=taps, x0_block_bf=x0_mut)
    assert np.array_equal(logits_a[:10], logits_c[:10])


def test_pack_nd16_v2_bundle_roundtrip(tmp_path: Path) -> None:
    spec = _tiny_spec()
    rng = np.random.default_rng(19)
    w = make_synthetic_weights(spec, rng)
    lut = np.arange(spec.shortlist_size, dtype=np.uint32)
    out_file = tmp_path / "nd16_tiny.dynamo"
    hdr, q_ref = pack_nax_draft16_bundle(out_file, spec, w, lut)
    assert hdr.format_version == df.FORMAT_VERSION_V2
    assert hdr.model_family == int(df.ModelFamily.QWEN4)
    assert (hdr.flags & QW4_FLAG_DRAFTER_BUNDLE) != 0
    assert hdr.unwired_data_bytes == 0

    meta = df.read_json_meta(out_file)
    assert meta is not None
    assert meta["drafter"]["kind"] == "nax-draft-16"
    assert meta["drafter"]["target_config_sha256"] == spec.target_config_sha256
    assert meta["drafter"]["shortlist"] == spec.shortlist_size
    assert "shortlist_head.weight" in q_ref

    descs = {d.name: d for d in df.read_tensor_table(out_file)}
    assert "fc.weight" in descs
    assert "shortlist_lut" in descs
    assert descs["fc.weight"].quant_kind == int(df.QuantKind.DynamoQ_WHT_Int4)


def test_torch_qat_linear_forward_and_grad() -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.qat import make_wht_int4_qat_linear

    with torch.enable_grad():
        mod = make_wht_int4_qat_linear(128, 64, sign_seed=5)
        x = torch.randn(16, 128, dtype=torch.bfloat16, requires_grad=True)
        y = mod(x, qat_enabled=True)
        assert y.shape == (16, 64)
        assert y.dtype == torch.bfloat16
        y.float().sum().backward()
        assert mod.weight.grad is not None and mod.scale.grad is not None

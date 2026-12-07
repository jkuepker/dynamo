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


def test_torch_model_qat_matches_numpy_reference(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel

    spec = _tiny_spec()
    torch.manual_seed(7)
    model = NaxDraft16TorchModel(spec)
    model.init_qat_scales()

    rng = np.random.default_rng(13)
    taps_np = rne_bf16_np(rng.standard_normal((4, spec.fusion_in)).astype(np.float32) * 0.1)
    x0_np = rne_bf16_np(rng.standard_normal((spec.block_size, spec.hidden)).astype(np.float32) * 0.1)

    with torch.no_grad():
        logits_torch = (
            model(
                torch.from_numpy(taps_np)[None, :, :],
                torch.from_numpy(x0_np)[None, :, :],
                qat_enabled=True,
            )[0]
            .cpu()
            .numpy()
        )

    raw, scales = model.export_for_pack()
    lut = np.arange(spec.shortlist_size, dtype=np.uint32)
    _, q_ref = pack_nax_draft16_bundle(tmp_path / "nd16_qat_ref.dynamo", spec, raw, lut, scales_override=scales)

    ref_weights = {**raw, **q_ref}
    logits_np, _, kv_len = nax_draft16_forward_np(spec, ref_weights, taps_ingest_bf=taps_np, x0_block_bf=x0_np)
    assert kv_len == 4
    rel_l2 = float(np.linalg.norm(logits_torch - logits_np) / max(np.linalg.norm(logits_np), 1e-8))
    assert rel_l2 < 1e-2


def test_train_from_taps_overfits_and_packs(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import json
    from tools.train.nax_draft16 import pack_bf16_np, train_from_taps

    vocab, hidden, n_tok, top_k = 256, 128, 24, 16
    rng = np.random.default_rng(21)

    # Minimal `.dynamo` v2 target holding only `embed_tokens.weight`
    emb = rng.standard_normal((vocab, hidden)).astype(np.float32) * 0.1
    tgt_path = tmp_path / "target.dynamo"
    df.write_v2_bundle(
        tgt_path,
        [
            df.TensorInput(
                name="model.language_model.embed_tokens.weight",
                dtype=int(df.DTypeId.BF16),
                quant_kind=int(df.QuantKind.NONE),
                shape=(vocab, hidden),
                data=pack_bf16_np(emb),
            )
        ],
        model_family=int(df.ModelFamily.QWEN4),
        tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON),
    )

    tap_dir = tmp_path / "taps"
    tap_dir.mkdir()
    prompt_ids = np.arange(n_tok, dtype=np.int32)
    top_ids = np.zeros((n_tok, top_k), dtype=np.int32)
    top_logits = np.full((n_tok, top_k), -5.0, dtype=np.float32)
    for t in range(n_tok):
        tgt = (t * 7 + 5) % vocab
        top_ids[t, 0] = tgt
        for j in range(1, top_k):
            top_ids[t, j] = (tgt + j) % vocab
        top_logits[t, 0] = 6.0

    fusion_in = 3 * hidden
    f_t_u16 = np.frombuffer(pack_bf16_np(rng.standard_normal((n_tok, fusion_in)).astype(np.float32) * 0.1), dtype=np.uint16).reshape(n_tok, fusion_in)

    prompt_ids.tofile(tap_dir / "prompt_ids.i32")
    top_ids.tofile(tap_dir / "top16_ids.i32")
    top_logits.tofile(tap_dir / "top16_logits.f32")
    f_t_u16.tofile(tap_dir / "f_t.bf16")
    manifest = {
        "format": "nax_draft16_taps_v1",
        "num_tokens": n_tok,
        "hidden": hidden,
        "hc_count": 1,
        "num_taps": 2,
        "tap_layers": [0, 1],
        "pre_mixer": True,
        "fusion_in": fusion_in,
        "vocab": vocab,
        "top_k": top_k,
        "target_config_sha256": "cd" * 32,
        "files": {
            "f_t": "f_t.bf16",
            "top_ids": "top16_ids.i32",
            "top_logits": "top16_logits.f32",
            "prompt_ids": "prompt_ids.i32",
        },
    }
    (tap_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out_bundle = tmp_path / "trained.dynamo"
    metrics = train_from_taps(
        [tap_dir],
        tgt_path,
        out_bundle,
        layers=2,
        hidden=hidden,
        heads=1,
        kv_heads=1,
        head_dim=128,
        inter=256,
        shortlist_size=256,
        steps=80,
        batch_size=8,
        max_ctx=16,
        lr=4e-3,
        qat_start_frac=0.65,
        device="cpu",
        seed=5,
    )
    assert metrics["qat_steps"] > 0
    assert metrics["final_loss"] < 0.25 * metrics["init_loss"]
    assert metrics["final_top1"] >= 0.70

    hdr = df.read_bundle_header(out_bundle)
    assert hdr.format_version == df.FORMAT_VERSION_V2
    assert (hdr.flags & QW4_FLAG_DRAFTER_BUNDLE) != 0
    meta = df.read_json_meta(out_bundle)
    assert meta is not None and meta["drafter"]["target_config_sha256"] == "cd" * 32


def _random_sparse_case(rng: np.random.Generator, *, dup: bool, holes: bool, empty_rows: bool):
    """Random `[B, D, K]` sparse teacher (ids, raw probs) + `[B, D, V_s]` student logits."""
    b = int(rng.integers(1, 5))
    d = int(rng.integers(1, 16))
    vs = int(rng.integers(4, 97))
    k = int(rng.integers(1, min(vs, 24) + 1))
    sids = np.empty((b, d, k), dtype=np.int64)
    for bi in range(b):
        for di in range(d):
            sids[bi, di] = rng.choice(vs, size=k, replace=False)
    if dup:  # force duplicate shortlist indices inside a row
        mask = rng.random((b, d, k)) < 0.3
        sids = np.where(mask, sids[..., :1], sids)
    if holes:  # tokens outside the shortlist (v2s == -1)
        sids = np.where(rng.random((b, d, k)) < 0.3, -1, sids)
    if empty_rows:  # whole rows outside the shortlist
        sids[rng.random((b, d)) < 0.2] = -1
    temp = float(rng.choice([0.5, 1.0, 2.0]))
    tl = rng.standard_normal((b, d, k)) * 3.0
    pr = np.exp(tl / temp - (tl / temp).max(-1, keepdims=True))
    pr = (pr / pr.sum(-1, keepdims=True)).astype(np.float32)
    logits = (rng.standard_normal((b, d, vs)) * 2.0).astype(np.float32)
    valid = (sids >= 0).any(-1).astype(np.float32)
    return sids, pr, logits, valid, vs


@pytest.mark.parametrize("seed", list(range(40)))
def test_sparse_topk_distill_loss_matches_dense_value_and_grad(seed: int) -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.train import (
        build_distill_loss_torch,
        build_sparse_distill_loss_torch,
        dense_targets_from_sparse,
    )

    rng = np.random.default_rng(1000 + seed)
    sids, pr, logits, valid, vs = _random_sparse_case(
        rng, dup=bool(seed % 2), holes=bool((seed // 2) % 2), empty_rows=bool((seed // 4) % 2)
    )
    gamma = float(rng.choice([0.5, 0.9, 1.0]))
    lam = float(rng.choice([0.0, 0.5, 2.0]))
    sids_t, pr_t, valid_t = torch.from_numpy(sids), torch.from_numpy(pr), torch.from_numpy(valid)
    dense_t = dense_targets_from_sparse(sids_t, pr_t, vs)
    assert dense_t.shape == (*sids.shape[:2], vs)

    dense_fn = build_distill_loss_torch(gamma=gamma, lambda_acc=lam)
    sparse_fn = build_sparse_distill_loss_torch(gamma=gamma, lambda_acc=lam)
    for vm in (None, valid_t):
        z_d = torch.from_numpy(logits).clone().requires_grad_(True)
        z_s = torch.from_numpy(logits).clone().requires_grad_(True)
        l_dense = dense_fn(dense_t, z_d, valid_mask=vm)
        l_sparse = sparse_fn(sids_t, pr_t, z_s, valid_mask=vm)
        l_dense.backward()
        l_sparse.backward()
        assert abs(l_dense.item() - l_sparse.item()) <= 1e-5
        assert float((z_d.grad - z_s.grad).abs().max()) <= 1e-5


def test_sparse_loss_matches_numpy_contract_and_acceptance_bounds() -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.train import (
        build_sparse_distill_loss_torch,
        dense_targets_from_sparse,
        sparse_distill_terms_torch,
    )

    rng = np.random.default_rng(77)
    sids, pr, logits, _, vs = _random_sparse_case(rng, dup=True, holes=False, empty_rows=False)
    dense = dense_targets_from_sparse(torch.from_numpy(sids), torch.from_numpy(pr), vs).numpy()
    tot_np, _, _ = nax_draft16_loss_np(dense, logits, gamma=0.9, lambda_acc=0.5)
    tot_sp = float(
        build_sparse_distill_loss_torch(0.9, 0.5)(torch.from_numpy(sids), torch.from_numpy(pr), torch.from_numpy(logits))
    )
    assert abs(tot_np - tot_sp) <= 1e-5

    kl_pos, alpha_pos = sparse_distill_terms_torch(torch.from_numpy(sids), torch.from_numpy(pr), torch.from_numpy(logits))
    assert float(kl_pos.min()) >= -1e-6
    assert 0.0 <= float(alpha_pos.min()) and float(alpha_pos.max()) <= 1.0 + 1e-6

    # Student == teacher (k == V_s, unique ids): zero loss, full acceptance.
    ids = np.tile(np.arange(vs, dtype=np.int64), (2, 3, 1))
    lg = rng.standard_normal((2, 3, vs)).astype(np.float32)
    p = np.exp(lg - lg.max(-1, keepdims=True))
    p = (p / p.sum(-1, keepdims=True)).astype(np.float32)
    kl0, a0 = sparse_distill_terms_torch(torch.from_numpy(ids), torch.from_numpy(p), torch.from_numpy(lg))
    assert float(kl0.abs().max()) <= 1e-5 and float((a0 - 1.0).abs().max()) <= 1e-5


def test_bf16_bits_widening_matches_numpy_bit_for_bit() -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.train import _bf16_u16_to_f32, bf16_bits_to_f32_torch

    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    # Every one of the 65536 bit patterns (sign bit set, +-Inf, NaNs, subnormals included).
    u16 = np.arange(65536, dtype=np.uint16)
    want = _bf16_u16_to_f32(u16)
    for dev in devs:
        got = bf16_bits_to_f32_torch(torch.from_numpy(u16.view(np.int16)).to(dev)).cpu().numpy()
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def _write_tap_shard(tap_dir: Path, *, vocab: int, hidden: int, n_tok: int, top_k: int, seed: int) -> None:
    import json

    from tools.train.nax_draft16 import pack_bf16_np

    rng = np.random.default_rng(seed)
    tap_dir.mkdir(parents=True, exist_ok=True)
    prompt_ids = rng.integers(0, vocab, size=n_tok).astype(np.int32)
    top_ids = np.zeros((n_tok, top_k), dtype=np.int32)
    top_logits = np.full((n_tok, top_k), -5.0, dtype=np.float32)
    for t in range(n_tok):
        tgt = (t * 7 + 5) % vocab
        top_ids[t] = [(tgt + j) % vocab for j in range(top_k)]
        top_logits[t, 0] = 6.0
    fusion_in = 3 * hidden
    f_t = np.frombuffer(
        pack_bf16_np(rng.standard_normal((n_tok, fusion_in)).astype(np.float32) * 0.1), dtype=np.uint16
    ).reshape(n_tok, fusion_in)
    prompt_ids.tofile(tap_dir / "prompt_ids.i32")
    top_ids.tofile(tap_dir / f"top{top_k}_ids.i32")
    top_logits.tofile(tap_dir / f"top{top_k}_logits.f32")
    f_t.tofile(tap_dir / "f_t.bf16")
    (tap_dir / "manifest.json").write_text(
        json.dumps(
            {
                "format": "nax_draft16_taps_v1",
                "num_tokens": n_tok,
                "hidden": hidden,
                "hc_count": 1,
                "num_taps": 2,
                "tap_layers": [0, 1],
                "pre_mixer": True,
                "fusion_in": fusion_in,
                "vocab": vocab,
                "top_k": top_k,
                "target_config_sha256": "cd" * 32,
                "files": {
                    "f_t": "f_t.bf16",
                    "top_ids": f"top{top_k}_ids.i32",
                    "top_logits": f"top{top_k}_logits.f32",
                    "prompt_ids": "prompt_ids.i32",
                },
            }
        ),
        encoding="utf-8",
    )


def test_train_batch_shards_validation_checkpoint_and_pack_from_ckpt(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16 import pack_bf16_np, train_from_taps
    from tools.train.nax_draft16.pack_nd16 import pack_from_checkpoint

    vocab, hidden = 256, 128
    emb = np.random.default_rng(4).standard_normal((vocab, hidden)).astype(np.float32) * 0.1
    tgt_path = tmp_path / "target.dynamo"
    df.write_v2_bundle(
        tgt_path,
        [
            df.TensorInput(
                name="model.language_model.embed_tokens.weight",
                dtype=int(df.DTypeId.BF16),
                quant_kind=int(df.QuantKind.NONE),
                shape=(vocab, hidden),
                data=pack_bf16_np(emb),
            )
        ],
        model_family=int(df.ModelFamily.QWEN4),
        tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON),
    )
    root = tmp_path / "taps"  # batch tap-dump root: shard_0000, shard_0001, ...
    for i in range(3):
        _write_tap_shard(root / f"shard_{i:04d}", vocab=vocab, hidden=hidden, n_tok=24, top_k=16, seed=30 + i)

    ckpt_dir = tmp_path / "ckpt"
    out_bundle = tmp_path / "trained.dynamo"
    metrics = train_from_taps(
        [root],
        tgt_path,
        out_bundle,
        layers=2,
        hidden=hidden,
        heads=1,
        kv_heads=1,
        head_dim=128,
        inter=256,
        shortlist_size=256,
        steps=12,
        batch_size=4,
        max_ctx=16,
        lr=2e-3,
        qat_start_frac=0.5,
        device="cpu",
        seed=3,
        val_frac=0.2,
        eval_every=6,
        save_every=6,
        ckpt_dir=ckpt_dir,
    )
    assert metrics["val_anchors"] > 0 and metrics["train_anchors"] > 0
    assert len(metrics["val_history"]) == 2  # step 6 and the final step
    v = metrics["val"]
    assert np.isfinite(v["val_loss"]) and 0.0 <= v["val_top1"] <= 1.0
    assert 0.0 <= v["val_accept_rate"] <= 1.0 + 1e-6
    assert 0.0 <= v["val_expected_accept_len"] <= 15.0 + 1e-6
    assert (ckpt_dir / "ckpt_best.pt").exists() and (ckpt_dir / "ckpt_last.pt").exists()

    for name in ("ckpt_best.pt", "ckpt_last.pt"):
        packed = tmp_path / f"{name}.dynamo"
        hdr, _ = pack_from_checkpoint(ckpt_dir / name, packed)
        assert hdr.format_version == df.FORMAT_VERSION_V2
        assert (df.read_bundle_header(packed).flags & QW4_FLAG_DRAFTER_BUNDLE) != 0
        assert df.read_json_meta(packed)["drafter"]["target_config_sha256"] == "cd" * 32

    # `ckpt_best.pt` must be post-QAT (eval at step 6 happens before QAT turns on at step 6 -> never "best").
    best = torch.load(str(ckpt_dir / "ckpt_best.pt"), map_location="cpu", weights_only=True)
    assert best["qat_initialized"] is True and best["step"] > 6

    # Embed-rows `.npz` (no 44 GB bundle needed) trains identically to reading the bundle.
    from tools.train.nax_draft16.train import extract_embed_npz

    npz = tmp_path / "embed_rows.npz"
    info = extract_embed_npz(tgt_path, [root], npz)
    assert info["hidden"] == hidden and 0 < info["rows"] <= vocab
    kw = dict(layers=2, hidden=hidden, heads=1, kv_heads=1, head_dim=128, inter=256, shortlist_size=256, steps=4,
              batch_size=4, max_ctx=16, lr=2e-3, qat_start_frac=0.5, device="cpu", seed=3, val_frac=0.2)
    m_bundle = train_from_taps([root], tgt_path, tmp_path / "a.dynamo", **kw)
    m_npz = train_from_taps([root], None, tmp_path / "b.dynamo", embed_npz=npz, **kw)
    assert m_bundle["final_loss"] == m_npz["final_loss"]
    assert (tmp_path / "a.dynamo").read_bytes() == (tmp_path / "b.dynamo").read_bytes()

    # Packing the last checkpoint reproduces the bundle train_from_taps wrote (same weights + learned scales).
    assert (tmp_path / "ckpt_last.pt.dynamo").read_bytes() == out_bundle.read_bytes()

    # Resume continues from the stored step instead of restarting.
    m2 = train_from_taps(
        [root], tgt_path, tmp_path / "resumed.dynamo", layers=2, hidden=hidden, heads=1, kv_heads=1, head_dim=128,
        inter=256, shortlist_size=256, steps=14, batch_size=4, max_ctx=16, lr=2e-3, qat_start_frac=0.5,
        device="cpu", seed=3, val_frac=0.2, resume=ckpt_dir / "ckpt_last.pt",
    )
    assert m2["qat_steps"] == 2


# ---------------------------------------------------------------- Phase G lane 3: train-vs-engine alignment
def _tiny_torch_model(seed: int = 7):
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel

    spec = _tiny_spec()
    torch.manual_seed(seed)
    model = NaxDraft16TorchModel(spec)
    model.init_qat_scales()
    return spec, model


def _rand_taps(spec: NaxDraft16Spec, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rne_bf16_np(rng.standard_normal((n, spec.fusion_in)).astype(np.float32) * 0.1)


@pytest.mark.parametrize("qat", [False, True])
@pytest.mark.parametrize("l_real", [5, 19])
def test_left_pad_mask_invariance_and_finite_grads(qat: bool, l_real: int) -> None:
    torch = pytest.importorskip("torch")
    spec, model = _tiny_torch_model()
    L_pad = 32
    taps = _rand_taps(spec, l_real, 1)
    x0 = torch.from_numpy(_rand_taps(spec, spec.block_size, 2)[:, : spec.hidden].copy())[None]
    with torch.no_grad():
        ref = model(torch.from_numpy(taps)[None], x0, ctx_pos0=0, block_pos0=l_real, qat_enabled=qat)
        for fill in ("zeros", "garbage"):
            pad = L_pad - l_real
            padded = np.zeros((1, L_pad, spec.fusion_in), dtype=np.float32)
            if fill == "garbage":
                padded[:, :pad] = np.random.default_rng(9).standard_normal((1, pad, spec.fusion_in)) * 3.0
            padded[0, pad:] = taps
            valid = torch.zeros(1, L_pad, dtype=torch.bool)
            valid[0, pad:] = True
            got = model(
                torch.from_numpy(padded), x0, ctx_valid=valid, ctx_pos0=-pad, block_pos0=l_real, qat_enabled=qat
            )
            assert float((got - ref).abs().max()) <= 1e-5

    # Gradients are finite with heavy padding and with zero valid rows at all.
    for n_valid in (3, 0):
        model.zero_grad()
        padded = torch.zeros(1, L_pad, spec.fusion_in)
        valid = torch.zeros(1, L_pad, dtype=torch.bool)
        valid[0, L_pad - n_valid :] = True
        out = model(padded, x0, ctx_valid=valid, ctx_pos0=-(L_pad - n_valid), block_pos0=n_valid, qat_enabled=qat)
        out.square().mean().backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_absolute_position_alignment_mixed_batch(tmp_path: Path) -> None:
    """Short (s_pos=7) + long (s_pos=45, max_ctx=32 -> lo=13) anchors batched == each run alone at true positions."""
    torch = pytest.importorskip("torch")
    spec, model = _tiny_torch_model(11)
    full = _rand_taps(spec, 64, 3)
    x0 = torch.from_numpy(_rand_taps(spec, 2 * spec.block_size, 4)[:, : spec.hidden].copy()).reshape(
        2, spec.block_size, spec.hidden
    )
    max_ctx = 32
    picks = [7, 45]
    ctx_len = min(max_ctx, max(picks))
    taps_b = np.zeros((2, ctx_len, spec.fusion_in), dtype=np.float32)
    valid = torch.zeros(2, ctx_len, dtype=torch.bool)
    pos0s, solo = [], []
    for bi, s in enumerate(picks):
        lo = max(0, s - ctx_len)
        pad = ctx_len - (s - lo)
        taps_b[bi, pad:] = full[lo:s]
        valid[bi, pad:] = True
        pos0s.append(lo - pad)
        solo.append((lo, s))
    assert solo == [(0, 7), (13, 45)]
    with torch.no_grad():
        for qat in (False, True):
            got = model(
                torch.from_numpy(taps_b), x0, ctx_valid=valid, ctx_pos0=torch.tensor(pos0s),
                block_pos0=torch.tensor(picks), qat_enabled=qat,
            )
            for bi, (lo, s) in enumerate(solo):
                one = model(
                    torch.from_numpy(full[lo:s])[None], x0[bi : bi + 1], ctx_pos0=lo, block_pos0=s, qat_enabled=qat
                )
                assert float((got[bi : bi + 1] - one).abs().max()) <= 1e-5

    # lo=0 anchor also agrees with the numpy reference (ingest at true positions 0..s-1, block at s).
    raw, scales = model.export_for_pack()
    _, q_ref = pack_nax_draft16_bundle(
        tmp_path / "m.dynamo", spec, raw, np.arange(spec.shortlist_size, dtype=np.uint32), scales_override=scales
    )
    ref, _, _ = nax_draft16_forward_np(spec, {**raw, **q_ref}, taps_ingest_bf=full[:7], x0_block_bf=x0[0].numpy())
    with torch.no_grad():
        t = model(torch.from_numpy(full[:7])[None], x0[:1], qat_enabled=True)[0].numpy()
    assert float(np.linalg.norm(t - ref) / np.linalg.norm(ref)) < 1e-2


def test_resume_restores_lut_and_best_score(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16 import pack_bf16_np, train_from_taps

    vocab, hidden = 256, 128
    emb = np.random.default_rng(4).standard_normal((vocab, hidden)).astype(np.float32) * 0.1
    tgt = tmp_path / "target.dynamo"
    df.write_v2_bundle(
        tgt,
        [
            df.TensorInput(
                name="model.language_model.embed_tokens.weight",
                dtype=int(df.DTypeId.BF16),
                quant_kind=int(df.QuantKind.NONE),
                shape=(vocab, hidden),
                data=pack_bf16_np(emb),
            )
        ],
        model_family=int(df.ModelFamily.QWEN4),
        tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON),
    )
    root = tmp_path / "taps"
    for i in range(3):
        _write_tap_shard(root / f"shard_{i:04d}", vocab=vocab, hidden=hidden, n_tok=24, top_k=16, seed=30 + i)
    ckpt_dir = tmp_path / "ckpt"
    kw = dict(layers=2, hidden=hidden, heads=1, kv_heads=1, head_dim=128, inter=256, shortlist_size=256,
              batch_size=4, max_ctx=16, lr=2e-3, qat_start_frac=0.5, device="cpu", seed=3, val_frac=0.2,
              eval_every=4, save_every=4)
    train_from_taps([root], tgt, tmp_path / "a.dynamo", steps=12, ckpt_dir=ckpt_dir, **kw)
    last = torch.load(str(ckpt_dir / "ckpt_last.pt"), map_location="cpu", weights_only=True)
    assert "best_score" in last and np.isfinite(last["best_score"])
    perm_lut = last["shortlist_lut"].flip(0).clone()

    def _rewrite(name: str, best: float) -> None:
        ck = torch.load(str(ckpt_dir / name), map_location="cpu", weights_only=True)
        ck["best_score"] = best
        ck["shortlist_lut"] = perm_lut
        torch.save(ck, ckpt_dir / name)

    # Different shards -> different token frequencies, so a recomputed LUT would differ from the checkpoint's.
    root2 = tmp_path / "taps2"
    for i in range(3):
        _write_tap_shard(root2 / f"shard_{i:04d}", vocab=vocab, hidden=hidden, n_tok=24, top_k=16, seed=90 + i)

    # (1) Unbeatable best: resume keeps ckpt_best.pt untouched and the LUT bit-for-bit.
    _rewrite("ckpt_last.pt", 1e-9)
    _rewrite("ckpt_best.pt", 1e-9)
    best_bytes = (ckpt_dir / "ckpt_best.pt").read_bytes()
    train_from_taps([root2], tgt, tmp_path / "b.dynamo", steps=14, ckpt_dir=ckpt_dir,
                    resume=ckpt_dir / "ckpt_last.pt", **kw)
    assert (ckpt_dir / "ckpt_best.pt").read_bytes() == best_bytes
    after = torch.load(str(ckpt_dir / "ckpt_last.pt"), map_location="cpu", weights_only=True)
    assert after["step"] == 14 and torch.equal(after["shortlist_lut"], perm_lut)

    # (2) Terrible stored best: a post-resume eval beats it and rewrites ckpt_best.pt.
    _rewrite("ckpt_last.pt", 1e9)
    _rewrite("ckpt_best.pt", 1e9)
    train_from_taps([root2], tgt, tmp_path / "c.dynamo", steps=16, ckpt_dir=ckpt_dir,
                    resume=ckpt_dir / "ckpt_last.pt", **kw)
    best = torch.load(str(ckpt_dir / "ckpt_best.pt"), map_location="cpu", weights_only=True)
    assert best["step"] == 16 and best["best_score"] < 1e9 and torch.equal(best["shortlist_lut"], perm_lut)


def test_gen_corpus_small_scale(tmp_path: Path) -> None:
    import json
    import subprocess

    script = _REPO_ROOT / "tools/train/nax_draft16/gen_corpus.py"
    outs = []
    for tag, scale in (("a", 0.05), ("a2", 0.05), ("b", 0.1)):
        out = tmp_path / f"{tag}.jsonl"
        subprocess.run([sys.executable, str(script), "--out", str(out), "--scale", str(scale), "--seed", "1"],
                       check=True, capture_output=True, cwd=_REPO_ROOT)
        outs.append(out)
    rows = [json.loads(ln) for ln in outs[0].read_text(encoding="utf-8").splitlines()]
    assert rows and all("<|im_start|>assistant\n" in r["prompt"] for r in rows)
    prompts = [r["prompt"] for r in rows]
    assert len(set(prompts)) == len(prompts)
    assert "tools/eval" not in "".join(prompts)
    assert outs[0].read_bytes() == outs[1].read_bytes()  # deterministic
    assert len(outs[2].read_text(encoding="utf-8").splitlines()) > len(rows)  # --scale scales prompt count
    assert len({r["kind"] for r in rows}) >= 4

    # Qwen4 thinking-mode distribution: most assistant turns open with a multi-sentence <think> block.
    import re

    turns = [m for p in prompts for m in re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", p, re.S)]
    thinking = [t for t in turns if t.startswith("<think>\n") and not t.startswith("<think>\n\n</think>")]
    assert len(thinking) / len(turns) >= 0.75
    blocks = [t.split("</think>")[0][len("<think>\n"):] for t in thinking]
    assert sum(len(b) for b in blocks) / len(blocks) >= 150
    assert max(len(b) for b in blocks) <= 700
    assert any("/no_think" in p for p in prompts) or len(prompts) < 20


def test_sparse_loss_cuda_matches_cpu() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA only")

    from tools.train.nax_draft16.train import build_sparse_distill_loss_torch

    rng = np.random.default_rng(5)
    sids, pr, logits, valid, _ = _random_sparse_case(rng, dup=True, holes=True, empty_rows=True)
    fn = build_sparse_distill_loss_torch(0.9, 0.5)
    cpu = float(fn(torch.from_numpy(sids), torch.from_numpy(pr), torch.from_numpy(logits), torch.from_numpy(valid)))
    gpu = float(
        fn(torch.from_numpy(sids).cuda(), torch.from_numpy(pr).cuda(), torch.from_numpy(logits).cuda(), torch.from_numpy(valid).cuda())
    )
    assert abs(cpu - gpu) <= 1e-5


def test_quantize_wht_int4_tiny_and_zero_scale_safe() -> None:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for n, k in ((16, 128), (32, 256)):
            for w in (
                np.zeros((n, k), dtype=np.float32),
                np.full((n, k), 1e-9, dtype=np.float32),
            ):
                q_b, s_b, _, w_dq = quantize_wht_int4_g128(w, scale_dtype="f16")
                assert len(q_b) == n * k // 2
                s_f16 = np.frombuffer(s_b, dtype=np.float16).astype(np.float32)
                assert np.all(np.isfinite(s_f16)) and np.all(s_f16 >= 1e-4 - 1e-5)
                assert np.all(np.isfinite(w_dq))

            tiny_ov = np.zeros((n, k // 128), dtype=np.float32)
            q_b, s_b, _, w_dq = quantize_wht_int4_g128(
                np.ones((n, k), dtype=np.float32) * 1e-4,
                scale_dtype="f16",
                scale_override=tiny_ov,
            )
            assert len(q_b) == n * k // 2
            s_f16 = np.frombuffer(s_b, dtype=np.float16).astype(np.float32)
            assert np.all(np.isfinite(s_f16)) and np.all(s_f16 >= 1e-4 - 1e-5)
            assert np.all(np.isfinite(w_dq))
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

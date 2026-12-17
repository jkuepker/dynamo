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


def _write_tap_shard(
    tap_dir: Path,
    *,
    vocab: int,
    hidden: int,
    n_tok: int,
    top_k: int,
    seed: int,
    n_chunks: int = 3,
    tap_layers: tuple[int, ...] = (0, 1),
    sha: str = "cd" * 32,
    pre_mixer: bool = True,
) -> None:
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
    fusion_in = n_chunks * hidden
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
                "num_taps": len(tap_layers),
                "tap_layers": list(tap_layers),
                "pre_mixer": pre_mixer,
                "fusion_in": fusion_in,
                "vocab": vocab,
                "top_k": top_k,
                "target_config_sha256": sha,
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


# ====================================================================================================================
# DFlash2-NAX (direct_kv_ingest + dyn_conv + raw taps) -- spec, reference forward, torch parity, pack, convert, train
# ====================================================================================================================
def _v2_spec(**kw) -> NaxDraft16Spec:
    base = dict(
        layers=2, hidden=128, heads=2, kv_heads=1, head_dim=128, inter=256, block_size=16, shortlist_size=256,
        sliding_window=512, tap_layers=(19, 23), pre_mixer=False, target_hidden=128, target_config_sha256="ab" * 32,
        direct_kv_ingest=True, use_group_rms=False, has_dyn_conv=True, conv_group_size=16, conv_kp_dim=32,
    )
    base.update(kw)
    return NaxDraft16Spec(**base)


def _quant_weights(raw: dict, seed: int = 17) -> dict:
    """Quantize every 2-D weight (reference dict form for `nax_draft16_forward_np`), BF16-round the vectors."""
    out = {}
    for k, arr in raw.items():
        if arr.ndim == 2:
            _, _, _, w_deq = quantize_wht_int4_g128(arr, sign_seed=seed, sign_mode=2, rotate=True)
            out[k] = {"w_dequant": w_deq, "sign_seed": seed, "sign_mode": 2, "rotate": True}
        else:
            out[k] = rne_bf16_np(arr)
    return out


def test_v2_spec_defaults_validation_and_seed_plan() -> None:
    from tools.train.nax_draft16.model import nd16_seed_indices

    v1 = _tiny_spec()
    assert (v1.direct_kv_ingest, v1.use_group_rms, v1.has_dyn_conv) == (False, True, False)
    assert (v1.conv_group_size, v1.conv_kp_dim) == (16, 512) and not v1.is_v2
    v2 = _v2_spec()
    assert v2.is_v2 and v2.conv_groups == 8
    with pytest.raises(ValueError):
        _v2_spec(direct_kv_ingest=False)  # conv is block-local: needs the direct-ingest graph
    with pytest.raises(ValueError):
        _v2_spec(conv_kp_dim=512)  # must equal 4 * hidden / conv_group_size
    with pytest.raises(ValueError):
        _v2_spec(conv_group_size=48)  # hidden % group != 0
    # v1 seeds are identical with / without the conv-projection seeds (those are appended after the head).
    p1 = nd16_seed_indices(_v2_spec(has_dyn_conv=False))
    p2 = nd16_seed_indices(v2)
    assert all(p2[k] == v for k, v in p1.items())
    assert p1["fc"] == 1 and p1["0.qkv"] == 2 and p1["head"] == 2 + 4 * v2.layers
    extra = sorted(set(p2) - set(p1))
    assert extra == ["0.attn_kp", "0.mlp_kp", "1.attn_kp", "1.mlp_kp"]
    assert sorted(p2[k] for k in extra) == list(range(p1["head"] + 1, p1["head"] + 5))


def _ref_conv_scalar(x, dyn, base, branch, res, gs):
    """Literal scalar port of `qwen4_dflash.cpp::ref_conv` (float32 arithmetic, one BF16 round at the end)."""
    t_n, h = x.shape
    g_n = h // gs
    out = np.zeros((t_n, h), dtype=np.float32)
    f32 = np.float32
    for t in range(t_n):
        for ch in range(h):
            g = ch // gs
            acc = f32(base[2 * branch * h + ch] + dyn[t, 2 * branch * g_n + g]) * x[t, ch]
            if t > 0:
                acc = acc + f32(base[2 * branch * h + h + ch] + dyn[t, 2 * branch * g_n + g_n + g]) * x[t - 1, ch]
            if res is not None:
                acc = acc + res[t, ch]
            out[t, ch] = acc
    return rne_bf16_np(out)


@pytest.mark.parametrize("branch", [0, 1])
@pytest.mark.parametrize("with_res", [False, True])
def test_dyn_conv_np_matches_cpp_ref_conv(branch: int, with_res: bool) -> None:
    from tools.train.nax_draft16.model import _dyn_conv_np

    rng = np.random.default_rng(100 + branch)
    t_n, h, gs = 6, 64, 16
    x = rne_bf16_np(rng.standard_normal((t_n, h)).astype(np.float32))
    dyn = rne_bf16_np(rng.standard_normal((t_n, 4 * (h // gs))).astype(np.float32) * 0.3)
    base = rne_bf16_np(rng.standard_normal(4 * h).astype(np.float32))
    res = rne_bf16_np(rng.standard_normal((t_n, h)).astype(np.float32)) if with_res else None
    got = _dyn_conv_np(x, dyn, base, branch, res, gs)
    want = _ref_conv_scalar(x, dyn, base, branch, res, gs)
    assert np.array_equal(got, want)


def test_identity_dyn_conv_equals_plain_direct_ingest_forward() -> None:
    """base = [1, 0, 1, 0] and a zero kernel_projection make both conv branches the plain (residual) path, bit-exact."""
    from tools.train.nax_draft16.model import nax_draft16_forward_np as fwd

    spec_a = _v2_spec(has_dyn_conv=False)
    spec_b = _v2_spec()
    rng = np.random.default_rng(31)
    raw_a = make_synthetic_weights(spec_a, rng)
    raw_b = dict(raw_a)
    ident = np.repeat(np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32), spec_b.hidden)
    for l in range(spec_b.layers):
        for tag in ("attention_conv", "mlp_conv"):
            raw_b[f"layers.{l}.{tag}.base_kernel"] = ident.copy()
            raw_b[f"layers.{l}.{tag}.kernel_projection.weight"] = np.zeros((spec_b.conv_kp_dim, spec_b.hidden), np.float32)
    taps = rne_bf16_np(rng.standard_normal((5, spec_a.fusion_in)).astype(np.float32) * 0.1)
    x0 = rne_bf16_np(rng.standard_normal((16, spec_a.hidden)).astype(np.float32) * 0.1)
    la, _, kv_a = fwd(spec_a, _quant_weights(raw_a), taps_ingest_bf=taps, x0_block_bf=x0)
    lb, _, kv_b = fwd(spec_b, _quant_weights(raw_b), taps_ingest_bf=taps, x0_block_bf=x0)
    assert kv_a == kv_b == 5
    assert np.array_equal(la, lb)
    # ... and the dyn conv really does something once the kernel departs from the identity.
    raw_c = dict(raw_b)
    raw_c["layers.0.attention_conv.base_kernel"] = ident * np.float32(0.5)
    lc, _, _ = fwd(spec_b, _quant_weights(raw_c), taps_ingest_bf=taps, x0_block_bf=x0)
    assert not np.array_equal(la, lc)


def test_direct_kv_ingest_np_writes_only_kv_rows_and_is_incremental() -> None:
    """Direct ingest = hidden_norm(fc(raw taps)) -> k_norm+RoPE(k_proj) / v_proj per layer; deterministic ring writes."""
    spec = _v2_spec(has_dyn_conv=False)
    rng = np.random.default_rng(41)
    q_w = _quant_weights(make_synthetic_weights(spec, rng))
    taps = rne_bf16_np(rng.standard_normal((7, spec.fusion_in)).astype(np.float32) * 0.1)
    _, ring, kv_len = nax_draft16_forward_np(spec, q_w, taps_ingest_bf=taps)
    assert kv_len == 7
    for rk, rv in ring:
        assert np.abs(rk[:7]).sum() > 0 and np.abs(rv[:7]).sum() > 0
        assert not rk[7:].any() and not rv[7:].any()
    # Ingesting in two pieces equals one shot (positions continue from kv_len).
    _, r1, n1 = nax_draft16_forward_np(spec, q_w, taps_ingest_bf=taps[:3])
    _, r2, n2 = nax_draft16_forward_np(spec, q_w, taps_ingest_bf=taps[3:], ring_kv=r1, kv_len=n1)
    assert n2 == 7 and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(ring, r2))


def _perturb_v2_model(model, torch, seed: int = 9) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in model.layers:
            for base in (layer.attn_conv_base, layer.mlp_conv_base):
                base.add_(0.05 * torch.randn(base.shape, generator=g))
            for kp in (layer.attn_kp, layer.mlp_kp):
                kp.weight.copy_(0.02 * torch.randn(kp.weight.shape, generator=g))


def test_torch_v2_matches_numpy_reference_and_grads(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel

    spec = _v2_spec()
    torch.manual_seed(5)
    model = NaxDraft16TorchModel(spec)
    _perturb_v2_model(model, torch)
    model.init_qat_scales()

    rng = np.random.default_rng(17)
    taps_np = rne_bf16_np(rng.standard_normal((4, spec.fusion_in)).astype(np.float32) * 0.1)
    x0_np = rne_bf16_np(rng.standard_normal((spec.block_size, spec.hidden)).astype(np.float32) * 0.1)
    with torch.no_grad():
        logits_torch = model(torch.from_numpy(taps_np)[None], torch.from_numpy(x0_np)[None], qat_enabled=True)[0].numpy()

    raw, scales = model.export_for_pack()
    lut = np.arange(spec.shortlist_size, dtype=np.uint32)
    _, q_ref = pack_nax_draft16_bundle(tmp_path / "v2.dynamo", spec, raw, lut, scales_override=scales)
    logits_np, _, kv_len = nax_draft16_forward_np(
        spec, {**raw, **q_ref}, taps_ingest_bf=taps_np, x0_block_bf=x0_np
    )
    assert kv_len == 4
    rel = float(np.linalg.norm(logits_torch - logits_np) / max(np.linalg.norm(logits_np), 1e-8))
    assert rel < 3e-2, rel

    # Gradients reach the conv base kernels, the kernel projections and the (K/V-only) ingest path.
    model.zero_grad()
    out = model(torch.from_numpy(taps_np)[None], torch.from_numpy(x0_np)[None], qat_enabled=True)
    out.square().mean().backward()
    l0 = model.layers[0]
    for p in (l0.attn_conv_base, l0.mlp_conv_base, l0.attn_kp.weight, l0.mlp_kp.weight, l0.k_proj.weight, model.fc.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0
    assert l0.q_proj.weight.grad is not None  # block path
    assert model.layers[0].input_layernorm_weight.grad is not None


def test_torch_v2_left_pad_invariance() -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel

    spec = _v2_spec()
    torch.manual_seed(3)
    model = NaxDraft16TorchModel(spec)
    _perturb_v2_model(model, torch)
    model.init_qat_scales()
    rng = np.random.default_rng(5)
    l_real, l_pad = 5, 24
    taps = rne_bf16_np(rng.standard_normal((l_real, spec.fusion_in)).astype(np.float32) * 0.1)
    x0 = torch.from_numpy(rne_bf16_np(rng.standard_normal((spec.block_size, spec.hidden)).astype(np.float32) * 0.1))[None]
    padded = np.zeros((1, l_pad, spec.fusion_in), dtype=np.float32)
    padded[:, : l_pad - l_real] = rng.standard_normal((1, l_pad - l_real, spec.fusion_in)) * 3.0
    padded[0, l_pad - l_real :] = taps
    valid = torch.zeros(1, l_pad, dtype=torch.bool)
    valid[0, l_pad - l_real :] = True
    with torch.no_grad():
        for qat in (False, True):
            ref = model(torch.from_numpy(taps)[None], x0, ctx_pos0=0, block_pos0=l_real, qat_enabled=qat)
            got = model(
                torch.from_numpy(padded), x0, ctx_valid=valid, ctx_pos0=-(l_pad - l_real), block_pos0=l_real,
                qat_enabled=qat,
            )
            assert float((got - ref).abs().max()) <= 1e-5


def test_pack_v2_bundle_roundtrip_fields_and_seed_alignment(tmp_path: Path) -> None:
    from tools.train.nax_draft16.model import nd16_seed_indices

    spec = _v2_spec()
    rng = np.random.default_rng(51)
    w = make_synthetic_weights(spec, rng)
    lut = np.arange(spec.shortlist_size, dtype=np.uint32)
    out_file = tmp_path / "nd16_v2.dynamo"
    hdr, q_ref = pack_nax_draft16_bundle(out_file, spec, w, lut)
    assert (hdr.flags & QW4_FLAG_DRAFTER_BUNDLE) != 0
    d = df.read_json_meta(out_file)["drafter"]
    assert d["direct_kv_ingest"] is True and d["use_group_rms"] is False and d["has_dyn_conv"] is True
    assert d["conv_group_size"] == 16 and d["conv_kp_dim"] == 32 and d["pre_mixer"] is False
    assert d["taps"] == [19, 23] and d["block"] == 16

    descs = {t.name: t for t in df.read_tensor_table(out_file)}
    plan = nd16_seed_indices(spec)
    for l in range(spec.layers):
        for tag, key in (("attention_conv", "attn_kp"), ("mlp_conv", "mlp_kp")):
            base = descs[f"layers.{l}.{tag}.base_kernel"]
            assert base.dtype == int(df.DTypeId.BF16) and tuple(base.shape) == (4 * spec.hidden,)
            kp = descs[f"layers.{l}.{tag}.kernel_projection.weight"]
            assert kp.quant_kind == int(df.QuantKind.DynamoQ_WHT_Int4) and tuple(kp.shape) == (32, spec.hidden)
            want_seed = (0x5157344E44313600 + plan[f"{l}.{key}"] * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            assert df.unpack_dynamoq_meta(kp.reserved)["sign_seed"] == want_seed
            assert q_ref[f"layers.{l}.{tag}.kernel_projection.weight"]["sign_seed"] == want_seed

    # v1 bundles keep their exact JSON (no v2 keys) and tensor set.
    v1_file = tmp_path / "nd16_v1.dynamo"
    pack_nax_draft16_bundle(v1_file, _tiny_spec(), make_synthetic_weights(_tiny_spec(), np.random.default_rng(2)),
                            np.arange(256, dtype=np.uint32))
    d1 = df.read_json_meta(v1_file)["drafter"]
    assert not any(k in d1 for k in ("direct_kv_ingest", "use_group_rms", "has_dyn_conv", "conv_group_size", "conv_kp_dim"))
    assert not any("conv" in t.name for t in df.read_tensor_table(v1_file))


def test_torch_sign_seeds_match_pack_seeds_v1_and_v2() -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16.model import nd16_seed_indices
    from tools.train.nax_draft16.torch_model import DEFAULT_SIGN_SEED_BASE, NaxDraft16TorchModel

    for spec in (_tiny_spec(), _v2_spec()):
        model = NaxDraft16TorchModel(spec)
        plan = nd16_seed_indices(spec)
        for name, mod in model._named_q4_modules():
            if name == "fc.weight":
                idx = plan["fc"]
            elif name == "shortlist_head.weight":
                idx = plan["head"]
            else:
                l = int(name.split(".")[1])
                idx = plan[
                    f"{l}."
                    + (
                        "qkv" if any(s in name for s in ("q_proj", "k_proj", "v_proj"))
                        else "o" if "o_proj" in name
                        else "gu" if any(s in name for s in ("gate_proj", "up_proj"))
                        else "down" if "down_proj" in name
                        else "attn_kp" if "attention_conv" in name
                        else "mlp_kp"
                    )
                ]
            seed = (DEFAULT_SIGN_SEED_BASE + idx * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            want = df.splitmix64_signs(seed, mod.weight.shape[1]).astype(np.float32)
            assert np.array_equal(mod.signs.numpy(), want), name


# ----------------------------------------------------------------------------------------------- convert_dflash2
def _write_safetensors(path: Path, tensors: dict) -> None:
    import json
    import struct

    from tools.train.nax_draft16 import pack_bf16_np

    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        b = pack_bf16_np(a)
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header).encode("utf-8")
    hj += b" " * (-len(hj) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


_CONV_VOCAB, _CONV_H, _CONV_MASK = 512, 128, 450


def _make_dflash2_fixture(tmp_path: Path) -> tuple[Path, Path, dict, np.ndarray, bytes]:
    import json

    rng = np.random.default_rng(77)
    h, inter, layers, kv, heads, taps = _CONV_H, 256, 2, 1, 2, [3, 7]

    def bf(*shape, std=0.05):
        return rne_bf16_np(rng.standard_normal(shape).astype(np.float32) * std)

    def nrm(n):  # BF16-exact norm weights around 1 (the checkpoint dtype is BF16: round-trips bit-exactly)
        return rne_bf16_np(np.float32(1.0) + bf(n, std=0.01))

    t: dict[str, np.ndarray] = {
        "fc.weight": bf(h, len(taps) * h), "hidden_norm.weight": nrm(h), "norm.weight": nrm(h),
        "candidate_selector.hidden_projection.weight": bf(4, h),
        "candidate_selector.predecessor_codebook": bf(_CONV_VOCAB, 4),
        "candidate_selector.successor_codebook": bf(_CONV_VOCAB, 4),
    }
    for l in range(layers):
        p = f"layers.{l}."
        t[p + "input_layernorm.weight"] = nrm(h)
        t[p + "post_attention_layernorm.weight"] = nrm(h)
        t[p + "self_attn.q_norm.weight"] = nrm(128)
        t[p + "self_attn.k_norm.weight"] = nrm(128)
        t[p + "self_attn.q_proj.weight"] = bf(heads * 128, h)
        t[p + "self_attn.k_proj.weight"] = bf(kv * 128, h)
        t[p + "self_attn.v_proj.weight"] = bf(kv * 128, h)
        t[p + "self_attn.o_proj.weight"] = bf(h, heads * 128)
        t[p + "mlp.gate_proj.weight"] = bf(inter, h)
        t[p + "mlp.up_proj.weight"] = bf(inter, h)
        t[p + "mlp.down_proj.weight"] = bf(h, inter)
        for tag in ("attention_conv", "mlp_conv"):
            t[p + f"{tag}.kernel_projection.weight"] = bf(32, h, std=0.02)
            base = np.zeros((2, 2, h), dtype=np.float32)
            base[:, 0, :] = 1.0
            t[p + f"{tag}.base_kernel"] = rne_bf16_np(base + bf(2, 2, h, std=0.02))
    ddir = tmp_path / "dflash2"
    ddir.mkdir()
    _write_safetensors(ddir / "model.safetensors", t)
    (ddir / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": h, "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv,
                "head_dim": 128, "intermediate_size": inter, "vocab_size": _CONV_VOCAB, "rope_theta": 1.0e7,
                "rms_norm_eps": 1.0e-6, "sliding_window": 512,
                "dflash_config": {"block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 4,
                                  "selector_top_k": 16, "mask_token_id": _CONV_MASK, "target_layer_ids": taps},
            }
        ),
        encoding="utf-8",
    )
    # Target: sharded HF layout; lm_head lives in the 2nd shard behind another tensor (non-zero offset).
    tdir = tmp_path / "target"
    tdir.mkdir()
    lm_head = bf(_CONV_VOCAB, h, std=0.1)
    _write_safetensors(tdir / "model-00001-of-00002.safetensors", {"model.norm.weight": bf(h)})
    _write_safetensors(tdir / "model-00002-of-00002.safetensors", {"lm_head.weight": lm_head})
    (tdir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.norm.weight": "model-00001-of-00002.safetensors",
                                   "lm_head.weight": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    cfg_bytes = b'{ "model_type":  "qwen4",\n  "hidden_size": 128 }\n'  # odd whitespace: hash must be of the raw bytes
    (tdir / "config.json").write_bytes(cfg_bytes)
    return ddir, tdir, t, lm_head, cfg_bytes


def test_convert_dflash2_fixture_roundtrip_bundle_and_ckpt(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import hashlib
    import json

    from tools.train.nax_draft16 import convert_dflash2 as cv
    from tools.train.nax_draft16.pack_nd16 import pack_from_checkpoint

    ddir, tdir, src, lm_head, cfg_bytes = _make_dflash2_fixture(tmp_path)
    out, ckpt = tmp_path / "d2.dynamo", tmp_path / "d2.pt"
    rc = cv.main(["--drafter", str(ddir), "--target", str(tdir), "--out", str(out), "--save-ckpt", str(ckpt),
                  "--shortlist", "384", "--block-size", "8"])
    assert rc == 0

    sha = hashlib.sha256(cfg_bytes).hexdigest()
    d = df.read_json_meta(out)["drafter"]
    assert d["target_config_sha256"] == sha and d["kind"] == "nax-draft-16"
    assert d["shortlist"] == 384 and d["block"] == 8 and d["mask_token_id"] == _CONV_MASK
    assert d["taps"] == [3, 7] and d["layers"] == 2 and d["pre_mixer"] is False
    assert d["direct_kv_ingest"] is True and d["use_group_rms"] is False and d["has_dyn_conv"] is True
    assert d["conv_group_size"] == 16 and d["conv_kp_dim"] == 32 and d["target_hidden"] == _CONV_H

    ck = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    assert ck["format"] == "nax_draft16_ckpt_v1" and ck["qat_initialized"] is False and ck["step"] == 0
    assert ck["spec"]["block_size"] == 8 and ck["spec"]["has_dyn_conv"] is True
    assert ck["spec"]["output_row_offset"] == 1
    assert df.read_json_meta(out)["drafter"]["output_row_offset"] == 1
    lut = ck["shortlist_lut"].numpy()
    # forced = 256 single bytes + mask; the rest are the lowest remaining ids (no frequency file).
    assert lut.tolist() == list(range(383)) + [_CONV_MASK]
    sd = ck["model"]
    assert np.array_equal(sd["fc.weight"].numpy(), src["fc.weight"])
    assert np.array_equal(sd["shortlist_head.weight"].numpy(), lm_head[lut])
    assert np.array_equal(sd["layers.1.attn_conv_base"].numpy(), src["layers.1.attention_conv.base_kernel"].reshape(-1))
    assert np.array_equal(sd["layers.0.mlp_kp.weight"].numpy(), src["layers.0.mlp_conv.kernel_projection.weight"])
    assert np.array_equal(sd["hidden_norm_weight"].numpy(), src["hidden_norm.weight"])

    # The checkpoint packs to exactly the bundle `--out` wrote.
    packed = tmp_path / "from_ckpt.dynamo"
    pack_from_checkpoint(ckpt, packed)
    assert packed.read_bytes() == out.read_bytes()


def test_convert_dflash2_shortlist_specials_freq_and_sha_canonicalization(tmp_path: Path) -> None:
    import json

    from tools.train.nax_draft16 import convert_dflash2 as cv

    # Full-size Qwen4 vocab: 33 chat specials + mask + 256 byte tokens always survive, whatever the frequencies say.
    vocab = 248320
    counts = np.zeros(vocab, dtype=np.int64)
    counts[200_000:200_100] = 10_000  # far above the lowest-id range even for a 65536 shortlist
    counts[list(QWEN4_CHAT_SPECIALS) + [248077] + list(range(256))] = 0
    for size in (32768, 65536):
        lut = cv.build_dflash2_shortlist(vocab, size, 248077, counts)
        assert lut.shape == (size,) and lut.dtype == np.uint32 and len(np.unique(lut)) == size
        assert np.all(np.diff(lut.astype(np.int64)) > 0)
        s = set(lut.tolist())
        assert set(QWEN4_CHAT_SPECIALS) <= s and 248077 in s and set(range(256)) <= s
        assert set(range(200_000, 200_100)) <= s  # frequent tokens outrank the lowest-id fill
    lo = cv.build_dflash2_shortlist(vocab, 32768, 248077)  # no freq: lowest ids + forced
    assert set(range(32768 - 34)) <= set(lo.tolist()) and 248077 in set(lo.tolist())

    # freq-file loaders: JSON {token: count}, JSON list, .npy
    (tmp_path / "f.json").write_text(json.dumps({"7": 5, "300": 9}), encoding="utf-8")
    c = cv.load_freq_file(tmp_path / "f.json", 512)
    assert c[7] == 5 and c[300] == 9 and c.sum() == 14
    np.save(tmp_path / "f.npy", np.arange(512, dtype=np.int64))
    assert np.array_equal(cv.load_freq_file(tmp_path / "f.npy", 512), np.arange(512))
    with pytest.raises(ValueError):
        (tmp_path / "bad.json").write_text(json.dumps({"hello": 1}), encoding="utf-8")
        cv.load_freq_file(tmp_path / "bad.json", 512)

    # Pairing hash: raw bytes, FP8 config hash canonicalised exactly like the C++ helper.
    assert cv.canonical_target_config_sha256(cv.K35B_FP8_TARGET_CONFIG_SHA256) == cv.K35B_TARGET_CONFIG_SHA256
    assert cv.canonical_target_config_sha256("ab" * 32) == "ab" * 32
    assert cv.K35B_TARGET_CONFIG_SHA256.startswith("14f1a743") and cv.K35B_FP8_TARGET_CONFIG_SHA256.startswith("fd8c8182")


def test_convert_dflash2_freq_file_and_dims_checks(tmp_path: Path) -> None:
    import json

    from tools.train.nax_draft16 import convert_dflash2 as cv

    ddir, tdir, _, lm_head, _ = _make_dflash2_fixture(tmp_path)
    freq = tmp_path / "freq.json"
    freq.write_text(json.dumps({str(i): 1000 + i for i in range(480, 500)}), encoding="utf-8")
    info = cv.convert(ddir, tdir, out=tmp_path / "f.dynamo", shortlist=300, block_size=16, freq_file=freq)
    assert info["block_size"] == 16 and info["shortlist"] == 300
    # 256 bytes + mask 450 forced; 43 more by frequency rank (the 20 frequent ids 480..499, then lowest ids 256..278).
    meta = df.read_json_meta(tmp_path / "f.dynamo")["drafter"]
    assert meta["block"] == 16 and meta["shortlist"] == 300
    with pytest.raises(ValueError):
        cv.convert(ddir, tdir, out=tmp_path / "x.dynamo", shortlist=300, block_size=12)
    with pytest.raises(ValueError):
        cv.convert(ddir, tdir, shortlist=300)  # neither --out nor --save-ckpt


# --------------------------------------------------------------------------------------------- embed loader / train
def test_load_dynamo_embed_tokens_bf16_and_fitq_int8row_u8(tmp_path: Path) -> None:
    from tools.train.nax_draft16 import pack_bf16_np
    from tools.train.nax_draft16.train import load_dynamo_embed_tokens

    rng = np.random.default_rng(6)
    vocab, hid = 40, 16
    emb = rne_bf16_np(rng.standard_normal((vocab, hid)).astype(np.float32))
    kw = dict(model_family=int(df.ModelFamily.QWEN4), tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON))
    name = "model.language_model.embed_tokens.weight"
    p_bf = tmp_path / "bf16.dynamo"
    df.write_v2_bundle(
        p_bf,
        [df.TensorInput(name="other", dtype=int(df.DTypeId.BF16), quant_kind=int(df.QuantKind.NONE), shape=(3,),
                        data=pack_bf16_np(np.ones(3, np.float32))),
         df.TensorInput(name=name, dtype=int(df.DTypeId.BF16), quant_kind=int(df.QuantKind.NONE), shape=(vocab, hid),
                        data=pack_bf16_np(emb))],
        **kw,
    )
    ids = np.array([5, 0, 39, 5])
    assert np.array_equal(load_dynamo_embed_tokens(p_bf, token_ids=ids), emb[ids])
    assert np.array_equal(load_dynamo_embed_tokens(p_bf), emb)
    with pytest.raises(IndexError):
        load_dynamo_embed_tokens(p_bf, token_ids=[vocab])

    # Fitq_Int8Row as written by fitq_to_dynamo / dynamoq: U8 payload biased by +128, F16 scale per row in aux.
    scales = (np.abs(emb).max(axis=1) / 127.0).astype(np.float16)
    q = np.clip(np.rint(emb / scales.astype(np.float32)[:, None]), -128, 127).astype(np.int16)
    u8 = (q + 128).astype(np.uint8)
    p_i8 = tmp_path / "int8row.dynamo"
    df.write_v2_bundle(
        p_i8,
        [df.TensorInput(name=name, dtype=int(df.DTypeId.U8), quant_kind=int(df.QuantKind.Fitq_Int8Row),
                        shape=(vocab, hid), data=u8.tobytes(), aux=scales.tobytes())],
        **kw,
    )
    want = q.astype(np.float32) * scales.astype(np.float32)[:, None]
    assert np.array_equal(load_dynamo_embed_tokens(p_i8, token_ids=ids), want[ids])
    assert np.array_equal(load_dynamo_embed_tokens(p_i8), want)


def test_train_init_ckpt_warm_start_block16_extension_and_metrics(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from tools.train.nax_draft16 import convert_dflash2 as cv
    from tools.train.nax_draft16 import pack_bf16_np, train_from_taps
    from tools.train.nax_draft16.pack_nd16 import pack_from_checkpoint

    ddir, tdir, _, _, cfg_bytes = _make_dflash2_fixture(tmp_path)
    ckpt0 = tmp_path / "init.pt"
    cv.convert(ddir, tdir, save_ckpt=ckpt0, shortlist=384, block_size=8)
    sha = cv.target_config_sha256(tdir / "config.json")

    emb = np.random.default_rng(4).standard_normal((_CONV_VOCAB, _CONV_H)).astype(np.float32) * 0.1
    tgt = tmp_path / "target.dynamo"
    df.write_v2_bundle(
        tgt,
        [df.TensorInput(name="model.language_model.embed_tokens.weight", dtype=int(df.DTypeId.BF16),
                        quant_kind=int(df.QuantKind.NONE), shape=(_CONV_VOCAB, _CONV_H), data=pack_bf16_np(emb))],
        model_family=int(df.ModelFamily.QWEN4), tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON),
    )
    root = tmp_path / "taps"
    for i in range(3):
        _write_tap_shard(root / f"shard_{i:04d}", vocab=_CONV_VOCAB, hidden=_CONV_H, n_tok=40, top_k=16, seed=60 + i,
                         n_chunks=2, tap_layers=(3, 7), sha=sha, pre_mixer=False)

    ckpt_dir, out = tmp_path / "ck", tmp_path / "trained_v2.dynamo"
    m = train_from_taps(
        [root], tgt, out, init_ckpt=ckpt0, block_size=16, steps=8, batch_size=2, max_ctx=8, lr=1e-3,
        qat_start_frac=0.5, device="cpu", seed=1, val_frac=0.2, eval_every=4, save_every=4, ckpt_dir=ckpt_dir,
        warmup_steps=2, head_lr_mult=3.0, amp=False,
    )
    assert m["qat_steps"] > 0 and m["block_size"] == 16 and m["init_ckpt"] == str(ckpt0)
    v = m["val"]
    assert all(f"val_top1_d{d}" in v and 0.0 <= v[f"val_top1_d{d}"] <= 1.0 for d in range(1, 16))
    assert "val_top1_d16" not in v
    assert 0.0 <= v["val_expected_accept_greedy"] <= 15.0 and 0.0 <= v["val_expected_accept_len"] <= 15.0 + 1e-6
    d = df.read_json_meta(out)["drafter"]
    assert d["block"] == 16 and d["direct_kv_ingest"] is True and d["has_dyn_conv"] is True
    assert d["mask_token_id"] == _CONV_MASK and d["target_config_sha256"] == sha and d["shortlist"] == 384

    ck = torch.load(str(ckpt_dir / "ckpt_last.pt"), map_location="cpu", weights_only=True)
    assert ck["spec"]["block_size"] == 16 and len(ck["optimizer"]["param_groups"]) == 3
    assert ck["shortlist_lut"].numpy().tolist() == list(range(383)) + [_CONV_MASK]  # LUT comes from the init ckpt
    packed = tmp_path / "last.dynamo"
    pack_from_checkpoint(ckpt_dir / "ckpt_last.pt", packed)
    assert packed.read_bytes() == out.read_bytes()

    # Resume restores the 3-group optimizer; mismatching head_lr_mult is rejected with a clear error.
    m2 = train_from_taps(
        [root], tgt, tmp_path / "resumed.dynamo", init_ckpt=ckpt0, block_size=16, steps=10, batch_size=2, max_ctx=8,
        lr=1e-3, qat_start_frac=0.5, device="cpu", seed=1, val_frac=0.2, resume=ckpt_dir / "ckpt_last.pt",
        head_lr_mult=3.0, amp=False,
    )
    assert m2["steps"] == 10
    with pytest.raises(ValueError, match="param groups"):
        train_from_taps(
            [root], tgt, tmp_path / "bad.dynamo", init_ckpt=ckpt0, block_size=16, steps=10, batch_size=2, max_ctx=8,
            lr=1e-3, device="cpu", val_frac=0.2, resume=ckpt_dir / "ckpt_last.pt", head_lr_mult=1.0, amp=False,
        )
    # An init checkpoint paired with a different target is refused.
    bad_ck = torch.load(str(ckpt0), map_location="cpu", weights_only=True)
    bad_ck["spec"]["target_config_sha256"] = "ee" * 32
    torch.save(bad_ck, tmp_path / "other_target.pt")
    with pytest.raises(ValueError, match="target"):
        train_from_taps([root], tgt, tmp_path / "bad2.dynamo", init_ckpt=tmp_path / "other_target.pt", block_size=16,
                        steps=2, batch_size=2, max_ctx=8, device="cpu", amp=False)


def test_streaming_token_counts_and_truncated_tap_dump_rejected(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from tools.train.nax_draft16.train import _accumulate_token_counts, load_tap_dumps

    shard_dir = tmp_path / "s"
    _write_tap_shard(shard_dir, vocab=64, hidden=128, n_tok=50, top_k=4, seed=3)
    shards = load_tap_dumps([shard_dir])
    got = _accumulate_token_counts(shards, 64, chunk_rows=7)  # tiny chunks exercise the streaming path
    want = np.zeros(64, dtype=np.int64)
    sh = shards[0]
    np.add.at(want, np.asarray(sh.prompt_ids), 1)
    np.add.at(want, np.asarray(sh.top_ids[:, 0]), 4)
    np.add.at(want, np.asarray(sh.top_ids[:, 1:]).reshape(-1), 1)
    assert np.array_equal(got, want)
    # truncated dumps are rejected up front instead of silently mis-sized
    (shard_dir / "f_t.bf16").write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="truncated"):
        load_tap_dumps([shard_dir])


# ------------------------------------------------------------------------------------- gen_onpolicy_corpus.py
def test_gen_onpolicy_prompts_are_diverse_unique_and_deterministic() -> None:
    from collections import Counter

    from tools.train.nax_draft16 import gen_onpolicy_corpus as g

    rows = g.build_prompts(1200, seed=0)
    assert len(rows) == 1200
    users = [r["user"] for r in rows]
    assert len({g.normalize(u) for u in users}) == 1200
    cats = Counter(g.category_of(r["kind"]) for r in rows)
    assert set(cats) == {"code", "math", "json_api", "diff_edit", "summarization", "logic", "prose", "chat"}
    assert all(n >= 100 for n in cats.values())
    assert {r["kind"] for r in rows if r["kind"].startswith("code_")} == {"code_rust", "code_python", "code_cpp", "code_ts"}
    assert g.build_prompts(1200, seed=0) == rows and g.build_prompts(1200, seed=1) != rows


def test_gen_onpolicy_leakage_guard_aborts_on_overlap(tmp_path: Path) -> None:
    import json

    from tools.train.nax_draft16 import gen_onpolicy_corpus as g

    rows = g.build_prompts(1200, seed=0)
    users = [r["user"] for r in rows]
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "bench.jsonl").write_text(
        json.dumps({"question": "How many moons does the planet Neptune have, and what are their names called?"}) + "\n",
        encoding="utf-8",
    )
    g.check_leakage(users, [clean])  # nothing overlaps
    assert g.main(["--dry-run", "--no-default-leak-roots", "--leak-root", str(clean)]) == 0

    target = max(users, key=len)  # long enough for the 8-word-window path (short prompts are matched exactly)
    assert len(g.normalize(target).split()) >= 20
    variants = {
        "a.jsonl": json.dumps({"id": 1, "prompt": target}) + "\n",                         # exact, nested jsonl field
        "b.json": json.dumps({"items": [{"q": "Question: " + target + " Answer:"}]}),      # embedded in a bigger string
        "c.txt": "header line\n" + target.upper() + "\nfooter\n",                          # case / whitespace insensitive
    }
    for fname, content in variants.items():
        d = tmp_path / ("dirty_" + fname.replace(".", "_"))
        d.mkdir()
        (d / fname).write_text(content, encoding="utf-8")
        with pytest.raises(g.LeakageError):
            g.check_leakage(users, [d])
        out = tmp_path / f"out_{fname}.jsonl"
        assert g.main(["--out", str(out), "--no-default-leak-roots", "--leak-root", str(d)]) == 3  # abort, no requests
        assert not out.exists()


def test_gen_onpolicy_transcripts_and_fake_server_run(tmp_path: Path, monkeypatch) -> None:
    import json

    from tools.train.nax_draft16 import gen_onpolicy_corpus as g

    assert g.split_thinking({"content": "<think>\nplan it\n</think>\n\nThe answer."}) == ("plan it", "The answer.")
    assert g.split_thinking({"reasoning_content": " why ", "content": " ans "}) == ("why", "ans")
    assert g.split_thinking({"content": "just text"}) == (None, "just text")
    assert g.build_transcript("hi", "yo", "think") == (
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nthink\n</think>\n\nyo<|im_end|>\n"
    )
    assert g.build_transcript("hi /no_think", "yo", None, empty_think=True).endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\nyo<|im_end|>\n"
    )
    assert g.build_transcript("hi", "", "partial thought") == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\npartial thought"
    assert g.build_transcript("hi", "yo") == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>\n"

    import itertools

    calls: list[str] = []
    counter = itertools.count(1)  # next() is atomic under the GIL: every call gets a unique ordinal

    def fake(base_url, user, **kw):
        calls.append(base_url)
        n = next(counter)
        if n % 7 == 0:  # a truncated generation is dropped unless --keep-truncated is set
            return {"choices": [{"message": {"content": "", "reasoning_content": f"think cut {n}"}, "finish_reason": "length"}]}
        return {"choices": [{"message": {"content": f"answer {n}", "reasoning_content": f"reason {n}"},
                             "finish_reason": "stop"}]}

    monkeypatch.setattr(g, "chat_completion", fake)
    out = tmp_path / "corpus.jsonl"
    rc = g.main(["--out", str(out), "--n-prompts", "40", "--concurrency", "4", "--no-default-leak-roots",
                 "--base-url", "http://127.0.0.1:1/v1", "--no-think-frac", "0.0", "--retries", "0"])
    assert rc == 0 and len(calls) == 40 and all(c == "http://127.0.0.1:1/v1" for c in calls)
    got = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    assert len(got) == 40 - 40 // 7 and set(got[0]) == {"prompt", "kind"}  # every 7th (length-truncated) call dropped
    for r in got:
        assert r["prompt"].startswith("<|im_start|>user\n") and r["prompt"].endswith("<|im_end|>\n")
        assert "<|im_start|>assistant\n<think>\nreason " in r["prompt"] and "</think>\n\nanswer " in r["prompt"]

    out_kt = tmp_path / "corpus_kt.jsonl"
    rc2 = g.main(["--out", str(out_kt), "--n-prompts", "40", "--concurrency", "4", "--no-default-leak-roots",
                  "--base-url", "http://127.0.0.1:1/v1", "--no-think-frac", "0.0", "--retries", "0", "--keep-truncated"])
    assert rc2 == 0
    got_kt = [json.loads(ln) for ln in out_kt.read_text(encoding="utf-8").splitlines()]
    assert len(got_kt) == 40
    assert any("<think>\nthink cut " in r["prompt"] and "</think>" not in r["prompt"] for r in got_kt)


def test_gen_onpolicy_http_client_posts_chat_completions(monkeypatch) -> None:
    import io
    import json

    from tools.train.nax_draft16 import gen_onpolicy_corpus as g

    seen = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["url"], seen["body"], seen["timeout"] = req.full_url, json.loads(req.data.decode()), timeout
        return _Resp(json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode())

    monkeypatch.setattr(g.urllib.request, "urlopen", fake_urlopen)
    resp = g.chat_completion("http://127.0.0.1:18287/v1/", "hello", model="m", max_tokens=5, temperature=0.5, top_p=0.9,
                             timeout=7.0)
    assert resp["choices"][0]["message"]["content"] == "ok"
    assert seen["url"] == "http://127.0.0.1:18287/v1/chat/completions" and seen["timeout"] == 7.0
    assert seen["body"]["messages"] == [{"role": "user", "content": "hello"}] and seen["body"]["max_tokens"] == 5


def test_output_row_offset_numpy_torch_parity(tmp_path: Path) -> None:
    from tools.train.nax_draft16 import NaxDraft16Spec, nax_draft16_forward_np, pack_nax_draft16_bundle
    from tools.train.nax_draft16.pack_nd16 import make_synthetic_weights

    rng = np.random.default_rng(17)
    s0 = NaxDraft16Spec(
        layers=2, hidden=128, heads=2, kv_heads=1, head_dim=128, inter=256,
        block_size=8, shortlist_size=128, sliding_window=128, tap_layers=(19, 23),
        pre_mixer=False, target_hidden=128, mask_token_id=7,
        direct_kv_ingest=True, use_group_rms=False, has_dyn_conv=True,
        conv_group_size=16, conv_kp_dim=32, output_row_offset=0,
    )
    s1 = NaxDraft16Spec(**{**s0.__dict__, "output_row_offset": 1})
    raw = make_synthetic_weights(s0, rng)
    _, q0 = pack_nax_draft16_bundle(tmp_path / "b0.dynamo", s0, raw, np.arange(128, dtype=np.uint32))
    _, q1 = pack_nax_draft16_bundle(tmp_path / "b1.dynamo", s1, raw, np.arange(128, dtype=np.uint32))
    w0 = {**{k: v for k, v in raw.items() if k not in q0}, **q0}
    w1 = {**{k: v for k, v in raw.items() if k not in q1}, **q1}
    taps = (rng.standard_normal((5, s0.fusion_in)).astype(np.float32)) * 0.2
    x0 = (rng.standard_normal((8, s0.hidden)).astype(np.float32)) * 0.2
    lg0, _, _ = nax_draft16_forward_np(s0, w0, taps_ingest_bf=taps, x0_block_bf=x0)
    lg1, _, _ = nax_draft16_forward_np(s1, w1, taps_ingest_bf=taps, x0_block_bf=x0)
    assert lg0.shape == (8, 128) and lg1.shape == (7, 128)
    assert np.array_equal(lg1, lg0[1:])


def test_train_init_ckpt_slices_pre_mixer_taps_when_pre_mixer_false(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from tools.train.nax_draft16 import convert_dflash2 as cv
    from tools.train.nax_draft16 import pack_bf16_np, train_from_taps

    ddir, tdir, _, _, _ = _make_dflash2_fixture(tmp_path)
    ckpt0 = tmp_path / "init.pt"
    cv.convert(ddir, tdir, save_ckpt=ckpt0, shortlist=384, block_size=8)
    sha = cv.target_config_sha256(tdir / "config.json")

    emb = np.random.default_rng(11).standard_normal((_CONV_VOCAB, _CONV_H)).astype(np.float32) * 0.1
    tgt = tmp_path / "target.dynamo"
    df.write_v2_bundle(
        tgt,
        [df.TensorInput(name="model.language_model.embed_tokens.weight", dtype=int(df.DTypeId.BF16),
                        quant_kind=int(df.QuantKind.NONE), shape=(_CONV_VOCAB, _CONV_H), data=pack_bf16_np(emb))],
        model_family=int(df.ModelFamily.QWEN4), tokenizer_kind=int(df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON),
    )
    # Tap dump has pre_mixer=True (n_chunks=3 => 2*H AttnNext taps + 1*H pre_mixer stream columns).
    # Fill the trailing stream columns with BF16 NaN sentinels so any read past `2*H` immediately fails finite loss.
    import math

    root = tmp_path / "taps_pm"
    for i in range(3):
        sd = root / f"shard_{i:04d}"
        _write_tap_shard(sd, vocab=_CONV_VOCAB, hidden=_CONV_H, n_tok=40, top_k=16, seed=70 + i,
                         n_chunks=3, tap_layers=(3, 7), sha=sha, pre_mixer=True)
        ft = np.fromfile(sd / "f_t.bf16", dtype=np.uint16).reshape(40, 3 * _CONV_H)
        ft[:, 2 * _CONV_H :] = 0x7FC0
        ft.tofile(sd / "f_t.bf16")

    out = tmp_path / "sliced.dynamo"
    m = train_from_taps(
        [root], tgt, out, init_ckpt=ckpt0, block_size=16, steps=4, batch_size=2, max_ctx=8, lr=1e-3,
        qat_start_frac=0.5, device="cpu", seed=2, val_frac=0.2, eval_every=2, amp=False,
    )
    assert m["steps"] == 4 and m["block_size"] == 16 and math.isfinite(m["final_loss"])
    assert df.read_json_meta(out)["drafter"]["pre_mixer"] is False

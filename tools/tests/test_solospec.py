"""Tests for SoloSpec (Phase T) offline tooling: EL/CE loss, 21-tensor LiteTree + best_first, pack_nd16 / attach_litetree,
LoRA packer, collector, rollout shards."""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.common import dynamo_format as df  # noqa: E402
from tools.train.nax_draft16.model import NaxDraft16Spec  # noqa: E402
from tools.train.nax_draft16.pack_nd16 import make_synthetic_weights, pack_nax_draft16_bundle  # noqa: E402
from tools.train.nax_draft16.qat import rne_bf16_np  # noqa: E402
from tools.train.solospec import attach_litetree as al  # noqa: E402
from tools.train.solospec import litetree as lt  # noqa: E402
from tools.train.solospec import loss as sl  # noqa: E402
from tools.train.solospec import pack_solospec as ps  # noqa: E402

# sha256 of the synthetic tiny v1 bundle produced by the UNMODIFIED `pack_nd16.py` (pinned before the SoloSpec edit).
GOLDEN_TINY_SHA256 = "05cf4973f792bede12cbe5f488dd23d6947aef92e8e8930db7f4376f493bdc2b"

EXPECTED_NAMES = [
    "Wh.weight", "ln_h.weight", "ln_h.bias", "Wm.weight", "mlp1.weight", "mlp1.bias", "mlp2.weight", "mlp2.bias", "Wu.weight",
    "ln_u.weight", "ln_u.bias", "Wv.weight", "M", "g", "gh", "w_tok.weight", "cross.weight", "log_a", "T", "eq", "bn",
]
JSON_KEYS = ["d_embed", "max_depth", "K", "r", "m_h", "mlp_hid", "rms_eps", "ln_eps", "min_R", "max_R", "fixed_R",
             "max_branch_points", "fixed_ms", "ver_ms"]


def _tiny_spec() -> NaxDraft16Spec:
    return NaxDraft16Spec(
        layers=2, hidden=256, heads=2, kv_heads=1, head_dim=128, inter=256, block_size=16, shortlist_size=256,
        sliding_window=512, tap_layers=(0, 1), pre_mixer=True, pre_mixer_streams=2, target_hidden=128,
    )


# ---------------------------------------------------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------------------------------------------------
def _sparse_case(rng: np.random.Generator, B=3, n=5, V=64, K=8):
    logits = rng.standard_normal((B, n, V))
    ids = np.stack([[rng.choice(V + 10, size=K, replace=False) for _ in range(n)] for _ in range(B)])  # >= V => outside
    sid = np.where(ids < V, ids, -1)
    tl = np.sort(rng.standard_normal((B, n, K)) * 2.0, axis=-1)[..., ::-1].copy()
    return logits, sid, tl


def _dense_p(sid, tl, V):
    p = sl.teacher_probs_np(tl)
    out = np.zeros(sid.shape[:-1] + (V,))
    for idx in np.ndindex(*sid.shape[:-1]):
        for j in range(sid.shape[-1]):
            if sid[idx + (j,)] >= 0:
                out[idx + (int(sid[idx + (j,)]),)] += p[idx + (j,)]
    return out


def test_acceptance_bounds_and_dense_identity() -> None:
    rng = np.random.default_rng(0)
    logits, sid, tl = _sparse_case(rng)
    q = sl.student_probs_np(logits)
    a = sl.acceptance_np(q, sid, tl)
    assert np.all(a >= 0.0) and np.all(a <= 1.0 + 1e-12)
    np.testing.assert_allclose(a, sl.acceptance_dense_np(q, _dense_p(sid, tl, q.shape[-1])), atol=1e-12)


def test_acceptance_is_one_minus_half_l1_on_dense() -> None:
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.ones(32), size=(4, 3))
    p = rng.dirichlet(np.ones(32), size=(4, 3))
    np.testing.assert_allclose(sl.acceptance_dense_np(q, p), 1.0 - 0.5 * np.abs(q - p).sum(-1), atol=1e-12)


def test_el_equals_block_length_when_q_equals_p_and_zero_when_disjoint() -> None:
    rng = np.random.default_rng(2)
    B, n, V, K = 2, 6, 16, 16
    tl = rng.standard_normal((B, n, K))
    sid = np.broadcast_to(np.arange(V), (B, n, K)).copy()
    logits = tl.copy()
    a = sl.acceptance_np(sl.student_probs_np(logits), sid, tl)
    np.testing.assert_allclose(a, 1.0, atol=1e-12)
    assert sl.el_loss_np(logits, sid, tl) == pytest.approx(-float(n), abs=1e-9)
    assert sl.el_loss_np(logits, np.full_like(sid, -1), tl) == pytest.approx(0.0, abs=1e-12)


def test_el_chain_stops_at_inactive_and_bounds() -> None:
    rng = np.random.default_rng(3)
    logits, sid, tl = _sparse_case(rng, B=4, n=6)
    el = -sl.el_loss_np(logits, sid, tl)
    assert 0.0 <= el <= 6.0
    act = np.ones(sid.shape[:2], dtype=bool)
    act[:, 2] = False
    a = sl.acceptance_np(sl.student_probs_np(logits), sid, tl)
    ref = np.mean(np.sum(np.cumprod(np.where(act, a, 0.0), axis=-1), axis=-1))
    assert -sl.el_loss_np(logits, sid, tl, active=act) == pytest.approx(ref)
    assert -sl.el_loss_np(logits, sid, tl, active=act) <= 2.0 + 1e-9


def test_ce_weights_and_value() -> None:
    w = sl.ce_position_weights(5, 0.043)
    np.testing.assert_allclose(w, np.exp(-0.043 * np.arange(5)))
    rng = np.random.default_rng(4)
    logits, sid, tl = _sparse_case(rng, B=2, n=4)
    sid[..., 0] = np.abs(sid[..., 0])
    lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    nll = -np.take_along_axis(lp, sid[..., 0:1], axis=-1)[..., 0]
    ref = np.mean((nll * w[:4]).sum(-1))
    assert sl.ce_loss_np(logits, sid, 0.043) == pytest.approx(ref)
    assert sl.solospec_loss_np(logits, sid, tl) == pytest.approx(
        2.7 * sl.el_loss_np(logits, sid, tl) + 0.3 * sl.ce_loss_np(logits, sid, 0.043)
    )
    assert sl.el_loss(logits, sid, tl) == sl.el_loss_np(logits, sid, tl)


def test_loss_torch_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    logits, sid, tl = _sparse_case(rng)
    lg = torch.tensor(logits, requires_grad=True)
    t_sid, t_tl = torch.tensor(sid), torch.tensor(tl)
    assert float(sl.el_loss(lg, t_sid, t_tl)) == pytest.approx(sl.el_loss_np(logits, sid, tl), rel=1e-5)
    assert float(sl.ce_loss(lg, t_sid)) == pytest.approx(sl.ce_loss_np(logits, sid), rel=1e-5)
    sl.solospec_loss(lg, t_sid, t_tl).backward()
    assert torch.isfinite(lg.grad).all() and float(lg.grad.abs().sum()) > 0.0


# ---------------------------------------------------------------------------------------------------------------------
# LiteTree: 21-tensor schema + NumPy reference
# ---------------------------------------------------------------------------------------------------------------------
SMALL = lt.LiteTreeConfig(d_embed=24, max_depth=4, K=5, r=8, m_h=4, mlp_hid=12)


def _embed_fn(rng, vocab=60, d=24):
    table = rng.standard_normal((vocab, d)).astype(np.float32)
    return lambda ids: table[np.asarray(ids)]


def _step_inputs(rng, cfg=SMALL, vocab=60):
    D, K = cfg.max_depth, cfg.K
    ids = np.stack([rng.choice(vocab - 1, K, replace=False) + 1 for _ in range(D)]).astype(np.int64)
    lp = np.log(rng.dirichlet(np.ones(K + 1), size=D))[:, :K].astype(np.float32)
    none = np.log(np.maximum(1 - np.exp(lp).sum(-1), 1e-12)).astype(np.float32)
    hid = rne_bf16_np(rng.standard_normal((D, cfg.d_embed)).astype(np.float32))
    return 7, ids, lp, none, hid


def test_tensor_table_matches_cpp_schema() -> None:
    cfg = lt.LiteTreeConfig()  # d_embed=2048, max_depth=15, K=16, r=128, m_h=32, mlp_hid=256
    assert cfg.slots == 17 and cfg.in_feat == 2 * 16 + 1 + 15 + 17 + 1 + 17 + 32 == 115 and cfg.out_dim == 18
    tab = lt.litetree_tensor_table(cfg)
    assert [n for n, _ in tab] == EXPECTED_NAMES and len(tab) == lt.NUM_TENSORS == 21
    shapes = dict(tab)
    assert shapes["Wh.weight"] == (128, 2048) and shapes["Wm.weight"] == (32, 2048) and shapes["mlp1.weight"] == (256, 115)
    assert shapes["mlp2.weight"] == (18, 256) and shapes["mlp2.bias"] == (18,) and shapes["w_tok.weight"] == (1, 2048)
    assert shapes["cross.weight"] == (1, 34) and shapes["T"] == (15, 17, 16) and shapes["M"] == (128, 128)
    assert shapes["log_a"] == shapes["eq"] == shapes["bn"] == (15,) and shapes["g"] == shapes["gh"] == (128,)
    with pytest.raises(ValueError):
        lt.LiteTreeConfig(r=130).validate()  # not a multiple of 4
    with pytest.raises(ValueError):
        lt.LiteTreeConfig(max_depth=16).validate()


def test_validate_weights_checks_all_21_tensors() -> None:
    w = lt.init_litetree_weights_np(np.random.default_rng(0), SMALL)
    assert list(w) == EXPECTED_NAMES or set(w) == set(EXPECTED_NAMES)
    assert lt.validate_weights(w) == SMALL or lt.validate_weights(w).K == 5
    for n in EXPECTED_NAMES:
        bad = {k: v for k, v in w.items() if k != n}
        with pytest.raises(ValueError):
            lt.validate_weights(bad, SMALL)
    bad = dict(w)
    bad["T"] = np.zeros((4, 5, 5), np.float32)
    with pytest.raises(ValueError):
        lt.validate_weights(bad, SMALL)


def test_litetree_identity_at_init_and_normalization() -> None:
    rng = np.random.default_rng(20)
    w = lt.init_litetree_weights_np(rng, SMALL, identity=True)
    root, ids, lp, none, hid = _step_inputs(rng)
    sc, ns = lt.litetree_score_all_np(w, SMALL, root, ids, lp, none, hid, _embed_fn(rng))
    assert sc.shape == (4, 6, 5) and ns.shape == (4, 6)
    np.testing.assert_allclose(np.exp(sc).sum(-1) + np.exp(ns), 1.0, atol=1e-5)
    from tools.train.solospec import train_litetree as tlt

    np.testing.assert_allclose(sc, tlt.draft_scores(lp, none, ids), atol=1e-5)  # identity => draft distribution


def test_litetree_nontrivial_structure() -> None:
    rng = np.random.default_rng(21)
    w = lt.init_litetree_weights_np(rng, SMALL, identity=False)
    emb = _embed_fn(rng)
    root, ids, lp, none, hid = _step_inputs(rng)
    sc, ns = lt.litetree_score_all_np(w, SMALL, root, ids, lp, none, hid, emb)
    np.testing.assert_allclose(np.exp(sc).sum(-1) + np.exp(ns), 1.0, atol=1e-5)
    assert np.abs(sc[1, 0] - sc[1, 1]).max() > 1e-4  # depends on the parent slot
    # an invalid candidate is -inf in every row of its depth; an invalid parent gives {-inf x K, 0}
    ids2, lp2 = ids.copy(), lp.copy()
    ids2[1, 2] = -1
    ids2[0, 3] = -1
    sc2, ns2 = lt.litetree_score_all_np(w, SMALL, root, ids2, lp2, none, hid, emb)
    assert np.all(np.isneginf(sc2[1, :, 2]))
    assert np.all(np.isneginf(sc2[1, 3])) and ns2[1, 3] == 0.0  # parent slot 3 of depth 1 == cand[0, 3] (invalid)
    assert np.isfinite(sc2[1, 0, 0]) and np.isfinite(ns2[1, 0])
    # locality: hidden row d only feeds depth d; cand_lp[d-1] only feeds depths d-1 and d
    hid2 = hid.copy()
    hid2[2] = rne_bf16_np(rng.standard_normal(SMALL.d_embed).astype(np.float32))
    sc3, _ = lt.litetree_score_all_np(w, SMALL, root, ids, lp, none, hid2, emb)
    assert np.abs(sc3[2] - sc[2]).max() > 1e-4
    np.testing.assert_allclose(sc3[[0, 1, 3]], sc[[0, 1, 3]], atol=1e-6)
    lp4 = lp.copy()
    lp4[1] = np.log(np.full(5, 0.1, np.float32))
    sc4, _ = lt.litetree_score_all_np(w, SMALL, root, ids, lp4, none, hid, emb)
    np.testing.assert_allclose(sc4[3], sc[3], atol=1e-6)
    assert np.abs(sc4[2] - sc[2]).max() > 1e-4 and np.abs(sc4[1] - sc[1]).max() > 1e-4


def test_litetree_torch_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(22)
    w = lt.init_litetree_weights_np(rng, SMALL, identity=False)
    head = lt.LiteTreeHead(SMALL)
    head.load_numpy(w)
    assert list(head.state_dict()) != [] and set(head.state_dict()) == set(EXPECTED_NAMES)
    emb = _embed_fn(rng)
    root, ids, lp, none, hid = _step_inputs(rng)
    sc, ns = lt.litetree_score_all_np(w, SMALL, root, ids, lp, none, hid, emb)
    P = head.prepare(torch.tensor(emb([root])), torch.tensor(emb(ids))[None], torch.tensor(hid)[None])
    pairs = [(d, s) for d in range(4) for s in range(6)]
    b = torch.zeros(len(pairs), dtype=torch.long)
    d = torch.tensor([p[0] for p in pairs])
    s = torch.tensor([p[1] for p in pairs])
    out = head.rows(P, torch.tensor([root]), torch.tensor(ids)[None], torch.tensor(lp)[None], torch.tensor(none)[None], b, d, s)
    out = out.detach().numpy()
    for i, (dd, ss) in enumerate(pairs):
        if dd > 0 and ss < 5 and ids[dd - 1, ss] < 0:
            continue
        np.testing.assert_allclose(out[i, :5], sc[dd, ss], atol=3e-4)
        np.testing.assert_allclose(out[i, 5], ns[dd, ss], atol=3e-4)


# ---------------------------------------------------------------------------------------------------------------------
# best_first (parent-slot conditioned) + R*
# ---------------------------------------------------------------------------------------------------------------------
def _random_scores(rng, D, K):
    z = rng.standard_normal((D, K + 1, K + 1)) * 1.5
    z = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return z[..., :K].astype(np.float32)  # [D, slots, K] (the none outcome is excluded)


def _brute_force_best(scores: np.ndarray, r: int) -> float:
    D, S, K = scores.shape
    nodes = [p for d in range(1, D + 1) for p in itertools.product(range(K), repeat=d)]
    pp = []
    for p in nodes:
        lp, s = 0.0, K
        for d, k in enumerate(p):
            lp += float(scores[d, s, k])
            s = k
        pp.append(float(np.exp(lp)))
    index = {p: i for i, p in enumerate(nodes)}
    best = 0.0
    for mask in range(1 << len(nodes)):
        if bin(mask).count("1") != r - 1:
            continue
        if all(len(p) == 1 or (mask >> index[p[:-1]]) & 1 for i, p in enumerate(nodes) if (mask >> i) & 1):
            best = max(best, sum(pp[i] for i in range(len(nodes)) if (mask >> i) & 1))
    return 1.0 + best


@pytest.mark.parametrize("D,K", [(2, 3), (3, 2)])
def test_best_first_is_optimal_by_brute_force(D: int, K: int) -> None:
    rng = np.random.default_rng(30 + D)
    ids = np.arange(D * K).reshape(D, K) + 1
    for _ in range(3):
        sc = _random_scores(rng, D, K)
        for r in range(1, 7):
            res = lt.best_first(0, ids, sc, lt.PlanPolicy(fixed_R=r))
            assert res.R == min(r, 1 + D * K) and res.expected_len == pytest.approx(_brute_force_best(sc, r), abs=1e-9)


def test_best_first_invariants() -> None:
    rng = np.random.default_rng(31)
    D, K = 8, 16
    ids = rng.permutation(1000)[: D * K].reshape(D, K)
    sc = _random_scores(rng, D, K)
    res = lt.best_first(5, ids, sc, lt.PlanPolicy(fixed_R=16))
    assert res.R == 16 and res.popped == 16 and res.tokens[0] == 5 and res.parents[0] == -1 and res.slot[0] == K
    for u in range(1, res.R):
        p = int(res.parents[u])
        assert 0 <= p < u and res.depth[u] == res.depth[p] + 1
        assert res.cum_lp[u] == pytest.approx(res.cum_lp[p] + float(sc[res.depth[p], res.slot[p], res.rank[u]]), abs=1e-6)
        assert res.tokens[u] == ids[res.depth[p], res.rank[u]] and res.slot[u] == res.rank[u]
    assert np.all(np.diff(res.cum_lp[1:]) <= 1e-9)  # pop order: non-increasing cumulative log-prob
    assert len({(int(p), int(k)) for p, k in zip(res.parents[1:], res.rank[1:])}) == 15
    # branch-point cap: 0 => a single chain; k => at most k branching nodes
    chain = lt.best_first(5, ids, sc, lt.PlanPolicy(fixed_R=10, max_branch_points=0))
    assert chain.branch_points == 0
    assert lt.best_first(5, ids, sc, lt.PlanPolicy(fixed_R=16, max_branch_points=2)).branch_points <= 2
    assert lt.best_first(5, ids, sc, lt.PlanPolicy(fixed_R=16, max_branch_points=99)).branch_points <= lt.MAX_BRANCH_POINTS
    # root-only plan and nested pop prefix
    assert lt.best_first(5, ids[:0], np.zeros((0, K + 1, K))).R == 1
    full = lt.best_first(5, ids, sc, lt.PlanPolicy(fixed_R=16))
    for r in (2, 8, 12):
        part = lt.best_first(5, ids, sc, lt.PlanPolicy(fixed_R=r))
        np.testing.assert_array_equal(part.tokens, full.tokens[:r])


def test_best_first_tie_break_and_invalid_candidates() -> None:
    K = 3
    ids = np.array([[10, 11, 12], [20, 21, 22]])
    sc = np.full((2, K + 1, K), np.log(1.0 / 3.0), np.float32)
    res = lt.best_first(0, ids, sc, lt.PlanPolicy(fixed_R=4))
    assert list(res.rank[1:]) == [0, 1, 2]  # equal keys: lowest rank first (child rank 0 of node 1 has a lower cum)
    ids2 = ids.copy()
    ids2[0, 0] = -1
    res2 = lt.best_first(0, ids2, sc, lt.PlanPolicy(fixed_R=16))
    assert 10 not in res2.tokens.tolist()


def test_r_star_is_throughput_argmax() -> None:
    rng = np.random.default_rng(32)
    D, K = 15, 16
    ids = rng.permutation(5000)[: D * K].reshape(D, K)
    sc = _random_scores(rng, D, K)
    ver = lt.default_ver_ms(16)
    assert np.all(np.diff(ver[1:]) >= 0) and ver[8] == pytest.approx(22.2) and ver[12] == pytest.approx(29.2) and ver[16] == pytest.approx(35.3)
    res = lt.select_r_star(1, ids, sc, ver, fixed_ms=2.0, min_R=2)
    full = lt.best_first(1, ids, sc, lt.PlanPolicy(fixed_R=16))
    E = np.concatenate([[0.0], np.cumsum(np.concatenate([[1.0], np.exp(full.cum_lp[1:])]))])
    vals = {n: E[n] / (2.0 + ver[n]) for n in range(2, 17)}
    assert res.R == max(vals, key=lambda n: (vals[n], -n)) and res.objective == pytest.approx(vals[res.R])
    assert res.expected_len == pytest.approx(E[res.R]) and res.popped >= res.R
    assert lt.select_r_star(1, ids, sc, np.zeros(17), 1.0).R == 16
    assert lt.select_r_star(1, ids, sc, np.array([0.0] + [100.0**n for n in range(1, 17)]), 1.0).R == 2


def test_prefix_rows_and_accepted_length() -> None:
    ids = np.array([[10, 11, 12], [20, 21, 22], [30, 31, 32]])
    assert lt.prefix_rows(ids, np.array([11, 22, 31])) == [(0, 3, 1), (1, 1, 2), (2, 2, 1)]
    assert lt.prefix_rows(ids, np.array([11, 99, 31])) == [(0, 3, 1), (1, 1, 3)]  # stop after the first miss (none row kept)
    assert lt.prefix_rows(ids, np.array([99, 21, 31])) == [(0, 3, 3)]
    assert lt.prefix_rows(ids, np.array([10, -1, 31])) == [(0, 3, 0)]
    sc = np.log(np.full((3, 4, 3), 0.05, np.float32))
    for dd, rk in enumerate((1, 2, 1)):
        sc[dd, :, rk] = np.log(0.9)  # a strongly preferred chain: ranks 1, 2, 1 -> tokens 11, 22, 31
    res = lt.best_first(0, ids, sc, lt.PlanPolicy(fixed_R=16))
    assert lt.tree_accepted_length(res, np.array([11, 22, 31])) == 3
    assert lt.tree_accepted_length(res, np.array([11, 99, 31])) == 1
    assert lt.tree_accepted_length(res, np.array([99, 21, 31])) == 0
    small = lt.best_first(0, ids, sc, lt.PlanPolicy(fixed_R=2))
    assert lt.tree_accepted_length(small, np.array([11, 22, 31])) == 1  # only the first node fits in R=2
    assert lt.tree_accepted_length(small, np.array([10, 20, 30])) == 0


# ---------------------------------------------------------------------------------------------------------------------
# safetensors / export / JSON
# ---------------------------------------------------------------------------------------------------------------------
def test_safetensors_and_export_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(40)
    w = lt.init_litetree_weights_np(rng, SMALL, identity=False)
    pol = lt.PlanPolicy(min_R=2, max_R=12, fixed_R=0, max_branch_points=5, fixed_ms=1.5, ver_ms=list(np.linspace(0, 40, 17)))
    p = tmp_path / "lt.safetensors"
    lt.export_litetree(p, w, SMALL, pol)
    raw, meta = lt.load_safetensors(p, with_metadata=True)
    assert list(raw) == ["litetree." + n for n in EXPECTED_NAMES]  # canonical order, prefixed
    w2, cfg2, pol2 = lt.import_litetree_full(p)
    assert cfg2 == SMALL and pol2.max_branch_points == 5 and pol2.fixed_ms == 1.5 and len(pol2.ver_ms) == 17
    for k in w:
        np.testing.assert_array_equal(w2[k], w[k])
    j = lt.litetree_json(cfg2, pol2)
    assert list(j) == JSON_KEYS and j["K"] == 5 and len(j["ver_ms"]) == 17
    lt.export_litetree(p, w, SMALL, dtype="BF16")
    for k, v in lt.import_litetree(p).items():
        np.testing.assert_array_equal(v, rne_bf16_np(w[k]))
    cfg3, pol3 = lt.config_from_json(j)
    assert cfg3 == SMALL and pol3.fixed_ms == 1.5


# ---------------------------------------------------------------------------------------------------------------------
# pack_nd16 extras + attach_litetree
# ---------------------------------------------------------------------------------------------------------------------
LT_CFG = lt.LiteTreeConfig(d_embed=256, max_depth=3, K=16, r=8, m_h=4, mlp_hid=8)  # K=16, d_embed == drafter hidden


def _lt_weights():
    w = lt.init_litetree_weights_np(np.random.default_rng(50), LT_CFG, identity=False)
    return w, lt.litetree_bundle_tensors(w, LT_CFG), lt.litetree_json(LT_CFG, lt.PlanPolicy(fixed_ms=2.5))


def _pack_tiny(path: Path, **kw):
    spec = _tiny_spec()
    w = make_synthetic_weights(spec, np.random.default_rng(42))
    return pack_nax_draft16_bundle(path, spec, w, np.arange(spec.shortlist_size, dtype=np.uint32), **kw)


def test_pack_nd16_unchanged_without_solospec_extras(tmp_path: Path) -> None:
    p = tmp_path / "plain.dynamo"
    _pack_tiny(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == GOLDEN_TINY_SHA256
    meta = df.read_json_meta(p)
    assert "litetree" not in meta and "carry_topk" not in meta["drafter"] and "carry_beta" not in meta["drafter"]


def test_pack_nd16_litetree_and_carry_roundtrip(tmp_path: Path) -> None:
    w, tens, meta_json = _lt_weights()
    p = tmp_path / "lt.dynamo"
    _pack_tiny(p, litetree_weights=tens, litetree_meta=meta_json, carry_topk=8, carry_beta=0.35)
    hdr = df.read_bundle_header(p)
    meta = df.read_json_meta(p, hdr)
    assert meta["drafter"]["carry_topk"] == 8 and meta["drafter"]["carry_beta"] == pytest.approx(0.35)
    assert list(meta["litetree"]) == JSON_KEYS and meta["litetree"]["K"] == 16 and meta["litetree"]["fixed_ms"] == 2.5
    descs = df.read_tensor_table(p, hdr)
    names = [d.name for d in descs]
    assert names[-22:-21] == ["shortlist_lut"] and names[-21:] == ["litetree." + n for n in EXPECTED_NAMES]
    by = {d.name: d for d in descs}
    for n, shp in lt.litetree_tensor_table(LT_CFG):
        d = by["litetree." + n]
        assert int(d.dtype) == int(df.DTypeId.F32) and int(d.quant_kind) == int(df.QuantKind.NONE) and tuple(d.shape) == shp
        got = np.frombuffer(df.read_tensor_payload(p, hdr, d), dtype="<f4").reshape(shp)
        np.testing.assert_array_equal(got, w[n])  # F32 verbatim (no BF16 rounding)
    p2 = tmp_path / "carry.dynamo"
    _pack_tiny(p2, carry_topk=4, carry_beta=0.5)
    m2 = df.read_json_meta(p2)
    assert "litetree" not in m2 and m2["drafter"]["carry_topk"] == 4
    for bad in (dict(carry_topk=9), dict(carry_beta=1.5), dict(carry_topk=-1)):
        with pytest.raises(ValueError):
            _pack_tiny(tmp_path / "bad.dynamo", **bad)
    with pytest.raises(ValueError):
        _pack_tiny(tmp_path / "bad.dynamo", litetree_weights=tens)  # meta required
    with pytest.raises(ValueError):
        _pack_tiny(tmp_path / "bad.dynamo", litetree_weights=tens, litetree_meta={**meta_json, "d_embed": 128})
    with pytest.raises(ValueError):  # /litetree/K must equal 16 even when weights are passed directly
        _pack_tiny(tmp_path / "bad.dynamo", litetree_weights=tens, litetree_meta={**meta_json, "K": 8})


def test_plan_policy_validation() -> None:
    lt.PlanPolicy().validate()
    bads = [dict(min_R=0), dict(min_R=5, max_R=4), dict(max_R=17), dict(fixed_R=17), dict(fixed_ms=0.0),
            dict(fixed_ms=float("nan")), dict(fixed_ms=float("inf")), dict(ver_ms=[0.0] * 16), dict(ver_ms=[0.0] * 18),
            dict(ver_ms=[0.0] * 16 + [float("inf")]), dict(ver_ms=[0.0] * 16 + [-1.0])]
    for kw in bads:
        with pytest.raises(ValueError):
            lt.PlanPolicy(**kw).validate()
        with pytest.raises(ValueError):
            lt.litetree_json(LT_CFG, lt.PlanPolicy(**kw))
    w, _, _ = _lt_weights()
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "p.dynamo"
        _pack_tiny(b)
        with pytest.raises(ValueError):
            al.attach_litetree(b, Path(td) / "o.dynamo", w, LT_CFG, lt.PlanPolicy(min_R=9, max_R=8))
        assert not (Path(td) / "o.dynamo").exists()


def test_attach_litetree_equals_direct_pack_and_preserves_tensors(tmp_path: Path) -> None:
    w, tens, meta_json = _lt_weights()
    plain, direct, attached = tmp_path / "plain.dynamo", tmp_path / "direct.dynamo", tmp_path / "attached.dynamo"
    _pack_tiny(plain)
    _pack_tiny(direct, litetree_weights=tens, litetree_meta=meta_json, carry_topk=8, carry_beta=0.5)
    al.attach_litetree(plain, attached, w, LT_CFG, lt.PlanPolicy(fixed_ms=2.5), carry_topk=8, carry_beta=0.5)
    assert attached.read_bytes() == direct.read_bytes()  # byte-identical to packing with the LiteTree directly
    # existing drafter tensors: descriptors, payloads and aux blobs are verbatim
    h0, h1 = df.read_bundle_header(plain), df.read_bundle_header(attached)
    assert (h1.model_family, h1.tokenizer_kind, h1.weight_tier, h1.flags) == (h0.model_family, h0.tokenizer_kind, h0.weight_tier, h0.flags)
    d1 = {d.name: d for d in df.read_tensor_table(attached, h1)}
    n_q4 = 0
    for d0 in df.read_tensor_table(plain, h0):
        d = d1[d0.name]
        assert (d.dtype, d.quant_kind, d.shape, d.layout_flags, d.group_size, d.reserved) == (
            d0.dtype, d0.quant_kind, d0.shape, d0.layout_flags, d0.group_size, d0.reserved)
        assert df.read_tensor_payload(attached, h1, d) == df.read_tensor_payload(plain, h0, d0)
        if d0.aux_bytes:
            n_q4 += 1
            assert df.read_tensor_payload(attached, h1, d, aux=True) == df.read_tensor_payload(plain, h0, d0, aux=True)
    assert n_q4 > 0  # quantized tensors (with scale aux) really were carried over
    # in-place attach, replace semantics, validation
    with pytest.raises(ValueError):
        al.attach_litetree(attached, tmp_path / "x.dynamo", w, LT_CFG)  # already has a LiteTree
    al.attach_litetree(attached, attached, w, LT_CFG, lt.PlanPolicy(fixed_ms=9.0), replace=True)
    assert df.read_json_meta(attached)["litetree"]["fixed_ms"] == 9.0
    assert sum(d.name.startswith("litetree.") for d in df.read_tensor_table(attached)) == 21
    w5 = lt.init_litetree_weights_np(np.random.default_rng(1), lt.LiteTreeConfig(d_embed=256, max_depth=3, K=5, r=8, m_h=4, mlp_hid=8))
    with pytest.raises(ValueError):
        al.attach_litetree(plain, tmp_path / "k5.dynamo", w5, lt.infer_config(w5))  # K != 16
    wbad = lt.init_litetree_weights_np(np.random.default_rng(1), lt.LiteTreeConfig(d_embed=128, max_depth=3, K=16, r=8, m_h=4, mlp_hid=8))
    with pytest.raises(ValueError):
        al.attach_litetree(plain, tmp_path / "d.dynamo", wbad, lt.infer_config(wbad))  # d_embed != hidden


def test_attach_litetree_cli(tmp_path: Path) -> None:
    w, _, _ = _lt_weights()
    st, plain, out = tmp_path / "lt.safetensors", tmp_path / "plain.dynamo", tmp_path / "out.dynamo"
    lt.export_litetree(st, w, LT_CFG)
    _pack_tiny(plain)
    ver = tmp_path / "ver.json"
    ver.write_text(json.dumps(list(np.linspace(0, 32, 17))))
    assert al.main(["--bundle", str(plain), "--litetree", str(st), "--out", str(out), "--carry-topk", "8", "--carry-beta", "0.25",
                    "--fixed-ms", "3.0", "--ver-ms-json", str(ver)]) == 0
    m = df.read_json_meta(out)
    assert m["litetree"]["fixed_ms"] == 3.0 and m["litetree"]["ver_ms"][16] == 32.0 and m["drafter"]["carry_beta"] == 0.25


# ---------------------------------------------------------------------------------------------------------------------
# pack_solospec
# ---------------------------------------------------------------------------------------------------------------------
def _lora(rng, rank=4, layers=(0, 1, 3), hid=16):
    out = {}
    for l in layers:
        for t in (ps.GDN_TARGETS if l % 4 != 3 else ps.ATTN_TARGETS):
            out[ps.lora_tensor_name(l, t, "A")] = rng.standard_normal((rank, hid)).astype(np.float32)
            out[ps.lora_tensor_name(l, t, "B")] = rng.standard_normal((hid * 2, rank)).astype(np.float32) * 0.1
    return out


def test_pack_solospec_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(60)
    lora = _lora(rng)
    p = tmp_path / "ss.dynamo"
    ps.pack_solospec_lora(p, lora, rank=4, alpha=8.0, skip_layers=[2, 5])
    hdr = df.read_bundle_header(p)
    assert int(hdr.model_family) == int(df.ModelFamily.QWEN4)
    assert hdr.flags & (1 << 5) and ps.QW4_FLAG_DRAFTER_BUNDLE == 1 << 5
    meta, back = ps.read_solospec_lora(p)
    assert meta["block_size"] == 16 and meta["mask_token_id"] == 248077
    p2 = tmp_path / "ss2.dynamo"
    ps.pack_solospec_lora(p2, lora, rank=4, alpha=8.0, block_size=8, mask_token_id=7)
    m2, _ = ps.read_solospec_lora(p2)
    assert m2["block_size"] == 8 and m2["mask_token_id"] == 7
    assert meta["kind"] == "solospec-lora" and meta["rank"] == 4 and meta["alpha"] == 8.0
    assert meta["moe_routing"] == "shared_only" and meta["skip_layers"] == [2, 5]
    assert set(back) == set(lora)
    for k, v in lora.items():
        np.testing.assert_array_equal(back[k], rne_bf16_np(v))
    assert any(k.endswith("gdn_qkv.lora_A") for k in back) and any(k.endswith(".q.lora_B") for k in back)


def test_pack_solospec_validation(tmp_path: Path) -> None:
    rng = np.random.default_rng(61)
    lora = _lora(rng)
    out = tmp_path / "x.dynamo"
    with pytest.raises(ValueError):
        ps.pack_solospec_lora(out, lora, rank=8, alpha=8.0)
    with pytest.raises(ValueError):
        ps.pack_solospec_lora(out, lora, rank=4, alpha=8.0, skip_layers=[0])
    with pytest.raises(ValueError):
        ps.pack_solospec_lora(out, lora, rank=4, alpha=8.0, moe_routing="full")
    bad = dict(lora)
    bad.pop(ps.lora_tensor_name(0, "gdn_z", "B"))
    with pytest.raises(ValueError):
        ps.pack_solospec_lora(out, bad, rank=4, alpha=8.0)
    with pytest.raises(ValueError):
        ps.pack_solospec_lora(out, {"layers.0.mlp.lora_A": np.zeros((4, 4))}, rank=4, alpha=1.0)
    with pytest.raises(ValueError):
        ps.pack_solospec_lora(out, lora, rank=256, alpha=1.0)
    for kw in (dict(block_size=0), dict(block_size=17), dict(mask_token_id=-1)):
        with pytest.raises(ValueError):
            ps.pack_solospec_lora(out, lora, rank=4, alpha=8.0, **kw)
    for bad_rank in (2, 6, 0):  # rank must be 4..128 and a multiple of 4
        with pytest.raises(ValueError):
            ps.pack_solospec_lora(out, _lora(rng, rank=bad_rank), rank=bad_rank, alpha=1.0)
    ps.pack_solospec_lora(out, _lora(rng, rank=8), rank=8, alpha=1.0)  # valid multiple of 4
    with pytest.raises(ValueError):  # lora_A K % 4 != 0
        ps.pack_solospec_lora(out, _lora(rng, hid=18), rank=4, alpha=1.0)


# ---------------------------------------------------------------------------------------------------------------------
# collector (corpus + command building only; never launches dynamo-bench)
# ---------------------------------------------------------------------------------------------------------------------
def test_collect_rollouts_corpus_and_commands(tmp_path: Path) -> None:
    from tools.train.solospec import collect_rollouts as cr

    rows = cr.build_corpus(160, seed=3)
    assert len(rows) == 160
    assert {r["kind"] for r in rows} >= set(cr.DOMAINS) and len(cr.DOMAINS) == 8
    assert len({r["prompt"] for r in rows}) == 160
    cr.check_corpus_leakage(rows, no_default_leak_roots=True)
    out = tmp_path / "corpus.jsonl"
    cr.write_corpus(rows, out)
    assert len(out.read_text().splitlines()) == 160 and json.loads(out.read_text().splitlines()[0])["prompt"]
    cmd = cr.bench_command("nd16-rollout-dump", "target.dynamo", "nd16.dynamo", out, tmp_path / "o", bench_bin="dynamo-bench")
    assert cmd[0] == "dynamo-bench" and "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "nd16-rollout-dump"
    cmd2 = cr.bench_command("tap-dump", "target.dynamo", None, out, tmp_path / "t")
    assert cmd2[cmd2.index("--mode") + 1] == "tap-dump"
    with pytest.raises(ValueError):
        cr.bench_command("bogus", "t", None, out, tmp_path)
    assert cr.main(["--out-dir", str(tmp_path / "run"), "--target", "t.dynamo", "--drafter", "d.dynamo", "--n-prompts", "40",
                    "--dry-run", "--no-default-leak-roots"]) == 0


# ---------------------------------------------------------------------------------------------------------------------
# trainers: import-safety without torch, NumPy helpers, rollout shards
# ---------------------------------------------------------------------------------------------------------------------
def test_trainer_modules_import_without_torch() -> None:
    import importlib

    for name in ("train_litetree", "train_nd16_solospec", "train_lora", "collect_rollouts", "pack_solospec", "attach_litetree"):
        importlib.import_module(f"tools.train.solospec.{name}")


def test_parse_skip_layers_and_carry_blend() -> None:
    from tools.train.solospec import train_lora as tl
    from tools.train.solospec import train_nd16_solospec as tn

    assert tl.parse_skip_layers("0-2,5,39", 40) == [0, 1, 2, 5, 39]
    assert tl.parse_skip_layers([3, 3, 1], 40) == [1, 3]
    with pytest.raises(ValueError):
        tl.parse_skip_layers("40", 40)
    rng = np.random.default_rng(70)
    mask, emb = rng.standard_normal(6).astype(np.float32), rng.standard_normal((10, 6)).astype(np.float32)
    logits = rng.standard_normal((2, 3, 10))
    np.testing.assert_allclose(tn.carry_blend_np(mask, logits, emb, 8, 0.0), np.broadcast_to(mask, (2, 3, 6)), atol=1e-6)
    np.testing.assert_allclose(tn.carry_blend_np(mask, logits, emb, 1, 1.0), emb[logits.argmax(-1)], atol=1e-6)
    mid = tn.carry_blend_np(mask, logits, emb, 8, 0.4)
    assert mid.shape == (2, 3, 6) and np.isfinite(mid).all()


def _write_rollout_shard(d: Path, rng, n=12, D=4, K=5, H=24, vocab=60) -> None:
    d.mkdir(parents=True)
    ids = np.stack([[rng.choice(vocab - 1, K, replace=False) + 1 for _ in range(D)] for _ in range(n)]).astype(np.int32)
    lp = np.log(rng.dirichlet(np.ones(K + 1), size=(n, D)))[..., :K].astype(np.float32)
    none = np.log(np.maximum(1 - np.exp(lp).sum(-1), 1e-12)).astype(np.float32)
    h = (rne_bf16_np(rng.standard_normal((n, D, H)).astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16)
    tgt = np.where(rng.random((n, D)) < 0.6, ids[:, :, 0], -1).astype(np.int32)
    files = dict(root_tok=rng.integers(1, vocab, n).astype(np.int32), cand_ids=ids, cand_lp=lp, none_lp=none,
                 hfinal_bf16=h, target_tokens=tgt)
    for k, v in files.items():
        v.tofile(d / f"{k}.bin")
    manifest = dict(format="nd16_rollout_v1", num_samples=n, depth=D, k=K, d_embed=H, files={k: f"{k}.bin" for k in files})
    (d / "manifest.json").write_text(json.dumps(manifest))


def test_rollout_shards_rows_and_expected_accepted(tmp_path: Path) -> None:
    from tools.train.solospec import train_litetree as tlt

    rng = np.random.default_rng(80)
    root = tmp_path / "roll"
    _write_rollout_shard(root / "shard_0000", rng)
    shards = tlt.load_rollout_shards([root])
    assert len(shards) == 1 and shards[0].n == 12 and shards[0].h_u16.shape == (12, 4, 24)
    table = tlt.EmbedTable(np.arange(60), rng.standard_normal((60, 24)).astype(np.float32))
    arrs = [tlt.sample_arrays(shards[0], i) for i in range(12)]
    b, d, s, lab, neg = tlt.build_rows(arrs, 5, np.random.default_rng(0), neg_per_sample=2)
    assert len(b) == len(d) == len(s) == len(lab) == len(neg) and (neg == 0).sum() > 0
    for i in np.nonzero(neg == 0)[0]:  # positives follow the true prefix
        assert (d[i] == 0 and s[i] == 5) or s[i] < 5
    for i in np.nonzero(neg == 1)[0]:
        assert d[i] >= 1 and lab[i] == -1 and arrs[b[i]]["ids"][d[i] - 1, s[i]] >= 0
    picks = [(0, i) for i in range(12)]
    cfg = lt.LiteTreeConfig(d_embed=24, max_depth=4, K=5, r=8, m_h=4, mlp_hid=12)
    w = lt.init_litetree_weights_np(rng, cfg, identity=True)
    base = tlt.evaluate_expected_accepted(shards, picks, table, cfg, None, rs=(2, 4, 6))
    trained = tlt.evaluate_expected_accepted(shards, picks, table, cfg, w, rs=(2, 4, 6))
    assert set(base) == {"val_accepted_R2", "val_accepted_R4", "val_accepted_R6"}
    assert base == trained  # identity-initialized scorer == draft distribution -> identical trees
    assert base["val_accepted_R2"] <= base["val_accepted_R4"] <= base["val_accepted_R6"]


def test_train_litetree_smoke_torch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from tools.train.solospec import train_litetree as tlt

    rng = np.random.default_rng(81)
    root = tmp_path / "roll"
    _write_rollout_shard(root / "shard_0000", rng, n=24)
    emb = tlt.EmbedTable(np.arange(60), rng.standard_normal((60, 24)).astype(np.float32))
    orig = tlt.build_embed_table
    tlt.build_embed_table = lambda *a, **k: emb  # type: ignore[assignment]
    try:
        m = tlt.train_litetree([root], tmp_path / "lt.safetensors", r=8, m_h=4, mlp_hid=12, steps=3, batch_size=4, device="cpu",
                               log_every=0, neg_weight=0.1)
    finally:
        tlt.build_embed_table = orig  # type: ignore[assignment]
    w, cfg, _ = lt.import_litetree_full(tmp_path / "lt.safetensors")
    assert cfg.K == 5 and len(w) == 21 and "trained" in m


def test_litetree_mlx_parity_and_smoke(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from tools.train.solospec import train_litetree as tlt
    from tools.train.solospec import train_litetree_mlx as tltm

    rng = np.random.default_rng(82)
    D, K, H, V = 4, 5, 24, 60
    cfg = lt.LiteTreeConfig(d_embed=H, max_depth=D, K=K, r=8, m_h=4, mlp_hid=12)
    w = lt.init_litetree_weights_np(rng, cfg, identity=False)
    emb_arr = rng.standard_normal((V, H)).astype(np.float32)
    root = int(rng.integers(1, V))
    ids = np.stack([rng.choice(V - 1, K, replace=False) + 1 for _ in range(D)]).astype(np.int32)
    ids[2, 3] = -1  # exercise invalid candidate slot
    lp = np.log(rng.dirichlet(np.ones(K + 1), size=D))[..., :K].astype(np.float32)
    lp[2, 3] = -np.inf
    none = np.log(np.maximum(1.0 - np.exp(np.where(ids >= 0, lp, -np.inf)).sum(-1), 1e-6)).astype(np.float32)
    hid = rne_bf16_np(rng.standard_normal((D, H)).astype(np.float32))
    sc_np, none_np = lt.litetree_score_all_np(w, cfg, root, ids, lp, none, hid, lambda x: emb_arr[x])

    p_mx = tltm.params_from_numpy(w, cfg)
    ids_safe = np.where(ids >= 0, ids, root)[None, ...]
    bs, ds, ss = [], [], []
    for d in range(D):
        for s in range(K + 1):
            if d > 0 and s < K and ids[d - 1, s] < 0:
                continue
            bs.append(0), ds.append(d), ss.append(s)

    prev_dev = mx.default_device()
    try:
        for dev, tol in [(mx.cpu, 1e-4), (prev_dev, 1e-2)]:
            mx.set_default_device(dev)
            proj = tltm.prepare_mlx(
                p_mx,
                cfg,
                mx.array(emb_arr[root : root + 1]),
                mx.array(emb_arr[ids_safe]),
                mx.array(hid[None, ...]),
            )
            logp_mx = tltm.rows_log_probs_mlx(
                p_mx,
                cfg,
                proj,
                mx.array([root], dtype=mx.int32),
                mx.array(ids[None, ...]),
                mx.array(lp[None, ...]),
                mx.array(none[None, ...]),
                mx.array(bs, dtype=mx.int32),
                mx.array(ds, dtype=mx.int32),
                mx.array(ss, dtype=mx.int32),
                mask_inf=True,
            )
            mx.eval(logp_mx)
            out_mx = np.array(logp_mx, copy=False)
            for row_idx, (d, s) in enumerate(zip(ds, ss)):
                valid = ids[d] >= 0
                np.testing.assert_allclose(out_mx[row_idx, :K][valid], sc_np[d, s, valid], atol=tol, rtol=tol)
                np.testing.assert_allclose(out_mx[row_idx, K], none_np[d, s], atol=tol, rtol=tol)
    finally:
        mx.set_default_device(prev_dev)

    roll_root = tmp_path / "roll"
    _write_rollout_shard(roll_root / "shard_0000", rng, n=24, D=D, K=K, H=H, vocab=V)
    emb = tlt.EmbedTable(np.arange(V), emb_arr)
    orig = tltm.build_embed_table
    tltm.build_embed_table = lambda *a, **k: emb  # type: ignore[assignment]
    try:
        m = tltm.train_litetree_mlx(
            [roll_root], tmp_path / "lt_mlx.safetensors", r=8, m_h=4, mlp_hid=12, steps=5, batch_size=4,
            log_every=0, neg_weight=0.1,
        )
    finally:
        tltm.build_embed_table = orig  # type: ignore[assignment]
    w2, cfg2, _ = lt.import_litetree_full(tmp_path / "lt_mlx.safetensors")
    assert cfg2.K == K and cfg2.max_depth == D and len(w2) == 21
    assert np.isfinite(m["train_loss"]) and "trained" in m

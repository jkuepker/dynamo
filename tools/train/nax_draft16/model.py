"""Pure-NumPy FP32/BF16 reference model matching Qwen4 `Qwen4NaxDraft16` Metal shaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .qat import fwht128_np, rne_bf16_np


@dataclass
class NaxDraft16Spec:
    layers: int = 4
    hidden: int = 2048
    heads: int = 16
    kv_heads: int = 2
    head_dim: int = 128
    inter: int = 5632
    block_size: int = 16
    shortlist_size: int = 65536
    sliding_window: int = 2048
    rope_theta: float = 1.0e7
    rms_eps: float = 1.0e-6
    tap_layers: tuple[int, ...] = (19, 23, 27, 31, 35)
    pre_mixer: bool = True
    target_hidden: int = 2048
    pre_mixer_streams: int = 4
    mask_token_id: int = 0
    target_config_sha256: str = "0" * 64

    @property
    def fusion_chunks(self) -> int:
        return len(self.tap_layers) + (self.pre_mixer_streams if self.pre_mixer else 0)

    @property
    def fusion_in(self) -> int:
        return self.fusion_chunks * self.target_hidden


def _group_rms_np(x_bf: np.ndarray, n_chunks: int, chunk_dim: int, eps: float) -> np.ndarray:
    rows = x_bf.shape[0]
    xg = x_bf.reshape(rows, n_chunks, chunk_dim).astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + eps)
    return rne_bf16_np((xg * inv.astype(np.float32)).reshape(rows, n_chunks * chunk_dim))


def _rmsnorm_np(x_bf: np.ndarray, w_bf: np.ndarray, eps: float) -> np.ndarray:
    x64 = x_bf.astype(np.float64)
    inv = (1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)).astype(np.float32)
    return rne_bf16_np(rne_bf16_np(x_bf * inv) * w_bf[None, :])


def _qk_rope_np(
    q_bf: np.ndarray,
    k_bf: np.ndarray,
    qn_bf: np.ndarray,
    kn_bf: np.ndarray,
    pos: np.ndarray,
    theta: float,
    eps: float,
    heads: int,
    kv_heads: int,
    hd: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = q_bf.shape[0]
    half = hd // 2
    inv_freq = (theta ** (-2.0 * np.arange(half, dtype=np.float32) / float(hd))).astype(np.float64)

    def _apply(inp: np.ndarray, n_h: int, w_bf: np.ndarray) -> np.ndarray:
        x = inp.reshape(rows, n_h, hd)
        x64 = x.astype(np.float64)
        inv = (1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)).astype(np.float32)
        xn = rne_bf16_np(rne_bf16_np(x * inv) * w_bf[None, None, :])
        angles = pos[:, None].astype(np.float64) * inv_freq[None, :]
        cs = np.cos(angles)[:, None, :]
        sn = np.sin(angles)[:, None, :]
        x0 = xn[..., :half].astype(np.float64)
        x1 = xn[..., half:].astype(np.float64)
        r0 = x0 * cs - x1 * sn
        r1 = x1 * cs + x0 * sn
        out = np.concatenate((r0, r1), axis=-1).astype(np.float32)
        return rne_bf16_np(out).reshape(rows, n_h * hd)

    return _apply(q_bf, heads, qn_bf), _apply(k_bf, kv_heads, kn_bf)


def _linear_q4_ref(
    x_bf: np.ndarray,
    w_dequant: np.ndarray,
    sign_seed: int,
    sign_mode: int,
    rotate: bool,
    out_f32: bool = False,
) -> np.ndarray:
    """Exact twin of `qw4_nd16_gemm_nax_i4` given dequantized `w_dequant` [N, K]."""
    if rotate:
        if sign_mode == 2:
            from tools.common import dynamo_format as df

            signs = df.splitmix64_signs(sign_seed, x_bf.shape[1]).astype(np.float32)
            xs = x_bf * signs[None, :]
        else:
            xs = x_bf
        a_bf = rne_bf16_np(fwht128_np(xs))
    else:
        a_bf = rne_bf16_np(x_bf)
    y = a_bf.astype(np.float64) @ w_dequant.astype(np.float64).T
    y32 = y.astype(np.float32)
    return y32 if out_f32 else rne_bf16_np(y32)


def nax_draft16_forward_np(
    spec: NaxDraft16Spec,
    weights: Mapping[str, Any],
    *,
    taps_ingest_bf: np.ndarray | None = None,
    x0_block_bf: np.ndarray | None = None,
    ring_kv: list[tuple[np.ndarray, np.ndarray]] | None = None,
    kv_len: int = 0,
    anc_mask: Sequence[int] | None = None,
    depths: Sequence[int] | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], int]:
    """Reference ingest + block forward matching `Qwen4NaxDraft16`.

    Each Q4 linear in `weights` is a dict `{"w_dequant": f32[N,K], "sign_seed": int, "sign_mode": int, "rotate": bool}`.
    BF16 norms / LUT are raw `float32` (pre-rounded via `rne_bf16_np`) / `uint32`.
    Returns `(logits_f32, updated_ring_kv, updated_kv_len)`.
    """
    H = spec.hidden
    nq, nkv, hd = spec.heads, spec.kv_heads, spec.head_dim
    cap = spec.sliding_window + 64
    if ring_kv is None:
        ring_kv = [(np.zeros((cap, nkv * hd), dtype=np.float32), np.zeros((cap, nkv * hd), dtype=np.float32)) for _ in range(spec.layers)]
    else:
        ring_kv = [(k.copy(), v.copy()) for k, v in ring_kv]

    def _run_layers(x_cur: np.ndarray, pos0: int, in_block: bool) -> np.ndarray:
        R = x_cur.shape[0]
        pos_arr = np.array([pos0 + (depths[r] if (in_block and depths is not None) else r) for r in range(R)], dtype=np.int32)
        h = x_cur.copy()
        for l in range(spec.layers):
            pfx = f"layers.{l}."
            xn = _rmsnorm_np(h, weights[pfx + "input_layernorm.weight"], spec.rms_eps)
            ql = _linear_q4_ref(xn, **weights[pfx + "self_attn.q_proj.weight"])
            kl = _linear_q4_ref(xn, **weights[pfx + "self_attn.k_proj.weight"])
            vl = _linear_q4_ref(xn, **weights[pfx + "self_attn.v_proj.weight"])
            qr, kr = _qk_rope_np(
                ql,
                kl,
                weights[pfx + "self_attn.q_norm.weight"],
                weights[pfx + "self_attn.k_norm.weight"],
                pos_arr,
                spec.rope_theta,
                spec.rms_eps,
                nq,
                nkv,
                hd,
            )
            rk, rv = ring_kv[l]
            if in_block:
                bk, bv = kr, vl
            else:
                for r in range(R):
                    slot = (pos0 + r) % cap
                    rk[slot] = kr[r]
                    rv[slot] = vl[r]

            q3 = qr.reshape(R, nq, hd).astype(np.float64)
            ao = np.zeros((R, nq, hd), dtype=np.float64)
            scale = 1.0 / np.sqrt(float(hd))
            g_ratio = nq // nkv
            for r in range(R):
                max_pos = pos0 + R - 1 if in_block else pos0 + r
                ctx_lo = max(0, max_pos + 1 - spec.sliding_window)
                ring_hi = pos0 if in_block else (pos0 + r + 1)
                ks_list = []
                vs_list = []
                if ring_hi > ctx_lo:
                    idx = np.arange(ctx_lo, ring_hi) % cap
                    ks_list.append(rk[idx].reshape(-1, nkv, hd))
                    vs_list.append(rv[idx].reshape(-1, nkv, hd))
                if in_block:
                    mask = anc_mask[r] if anc_mask is not None else ((1 << (r + 1)) - 1)
                    b_idx = [b for b in range(R) if (mask >> b) & 1]
                    if b_idx:
                        ks_list.append(bk[b_idx].reshape(-1, nkv, hd))
                        vs_list.append(bv[b_idx].reshape(-1, nkv, hd))
                if not ks_list:
                    continue
                k_all = np.concatenate(ks_list, axis=0).astype(np.float64)
                v_all = np.concatenate(vs_list, axis=0).astype(np.float64)
                for hq in range(nq):
                    hk = hq // g_ratio
                    scores = (k_all[:, hk, :] @ q3[r, hq, :]) * scale
                    scores -= np.max(scores)
                    w_soft = np.exp(scores)
                    w_soft /= np.sum(w_soft)
                    ao[r, hq, :] = w_soft @ v_all[:, hk, :]
            attn_bf = rne_bf16_np(ao.reshape(R, nq * hd).astype(np.float32))
            o_res = _linear_q4_ref(attn_bf, **weights[pfx + "self_attn.o_proj.weight"])
            h = rne_bf16_np(h + o_res)

            pn = _rmsnorm_np(h, weights[pfx + "post_attention_layernorm.weight"], spec.rms_eps)
            g_bf = _linear_q4_ref(pn, **weights[pfx + "mlp.gate_proj.weight"])
            u_bf = _linear_q4_ref(pn, **weights[pfx + "mlp.up_proj.weight"])
            g32 = g_bf.astype(np.float32)
            sg = rne_bf16_np(g32 / (1.0 + np.exp(-g32)))
            sw = rne_bf16_np(sg * u_bf)
            dn = _linear_q4_ref(sw, **weights[pfx + "mlp.down_proj.weight"])
            h = rne_bf16_np(h + dn)
        return h

    if taps_ingest_bf is not None and taps_ingest_bf.shape[0] > 0:
        r_ing = taps_ingest_bf.shape[0]
        f_hat = _group_rms_np(taps_ingest_bf, spec.fusion_chunks, spec.target_hidden, spec.rms_eps)
        x_ing = _linear_q4_ref(f_hat, **weights["fc.weight"])
        x_ing = _rmsnorm_np(x_ing, weights["hidden_norm.weight"], spec.rms_eps)
        _run_layers(x_ing, kv_len, in_block=False)
        kv_len += r_ing

    if x0_block_bf is None:
        return np.zeros((0, spec.shortlist_size), dtype=np.float32), ring_kv, kv_len

    h_blk = _run_layers(x0_block_bf, kv_len, in_block=True)
    hn = _rmsnorm_np(h_blk, weights["norm.weight"], spec.rms_eps)
    logits = _linear_q4_ref(hn, **weights["shortlist_head.weight"], out_f32=True)
    return logits, ring_kv, kv_len

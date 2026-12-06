#!/usr/bin/env python3
"""Standalone BF16 numpy reference forward of the Qwen4 DFlash2 block drafter (spec §2.4.1, G0 fixture source).

Ported op-for-op from magneto `models/qwen4/src/qwen4_dflash.cpp` (`ingest_rows`, `block_body`, `head_and_top16`,
`propose_tokens`) and `core/kernels/dflash_ops.hip` (dyn_conv, dyn_conv_res_norm, qk_rope_write_ring, cand_select):

  ingest (taps [n, 5*H], positions pos0..):  fc -> hidden_norm -> per layer { k_proj, v_proj (same h_ctx, no ln1)
                                              -> per-head k_norm -> NeoX RoPE(pos) ; v raw } -> KV cache
  propose (anchor a at P, block ids [a, MASK x (B-1)] at P..P+B-1):
      x0 = embed(ids) ; n = RMS(x0, ln1_0)
      layer l:  dyn = attention_conv.kernel_projection(n) ; c = dynconv_branch0(n, dyn)
                q,k,v = proj(c) ; q/k per-head RMS(w, plain) -> NeoX RoPE (theta 1e7) ; causal GQA-8 SWA attention over
                [ctx window | block] ; o = o_proj ; x1 = dynconv_branch1(o, dyn) + x0 ; n = RMS(x1, ln2)
                dm = mlp_conv.kernel_projection(n) ; c = dynconv_branch0(n, dm) ; mid = silu(gate(c)) * up(c)
                d = down(mid) ; x0 = dynconv_branch1(d, dm) + x1 ; n = RMS(x0, ln1_{l+1} | final norm)
      rows 1..k of the final norm -> target lm_head -> per-row top-16 (desc logit, ties -> low id) ->
      rank-R pairwise candidate selector: logit_j = base_j + succ_cb[id_j] . (pred_cb[prev] * hidden_proj(row))
      greedy pick (ties -> low id), prev := pick.   `use_gemma_norm = false`: RMSNorm weight is plain `w`.

Every op boundary rounds to BF16 (RNE) exactly where the device kernels store BF16; accumulation is FP32. Pure numpy
(re-execs under $VERIFY_PY / the TensorFold venv when the running python lacks numpy).

Usage:
  qwen4_dflash_reference.py --self-test
  qwen4_dflash_reference.py --check-weights DRAFTER_DIR_OR_SAFETENSORS          # header-only name/shape validation
  qwen4_dflash_reference.py --run --weights DRAFTER --target TARGET_DIR_OR_SAFETENSORS --out fixture.safetensors
                            [--ctx-rows 16] [--anchor-token 1000] [--seed 0] [--k 7]
(--run reads BF16 `embed_tokens` / `lm_head` of the target and drives synthetic seeded taps; it is the fixture generator
for tools/eval/golden/qwen4/dflash2-ref.safetensors and needs ~5 GB RAM.)
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - environment dependent
    _alt = os.environ.get("VERIFY_PY", "/opt/code/TensorFold/.venv/bin/python3")
    if os.path.exists(_alt) and not os.environ.get("_QWEN4_DF_REEXEC"):
        os.environ["_QWEN4_DF_REEXEC"] = "1"
        os.execv(_alt, [_alt, *sys.argv])
    raise SystemExit("qwen4_dflash_reference.py needs numpy (set VERIFY_PY to a python that has it)")

TOPK = 16
MAX_BLOCK = 16


# ---------------------------------------------------------------------------------------------------------------------
# BF16 helpers
# ---------------------------------------------------------------------------------------------------------------------
def rb(x: np.ndarray) -> np.ndarray:
    """Round float32 to BF16 precision (RNE), keep float32 storage."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).astype(np.uint32)
    out = r.view(np.float32)
    return np.where(np.isfinite(x), out, x)


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    return (rb(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


# ---------------------------------------------------------------------------------------------------------------------
# safetensors (header parse + lazy mmap'd tensor access; BF16/F32/I32/I64)
# ---------------------------------------------------------------------------------------------------------------------
_ST_DT = {"BF16": np.dtype("<u2"), "F16": np.dtype("<f2"), "F32": np.dtype("<f4"), "I32": np.dtype("<i4"),
          "I64": np.dtype("<i8"), "U8": np.dtype("u1")}


class SafeTensors:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._f = self.path.open("rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        hlen = struct.unpack_from("<Q", self._mm, 0)[0]
        hdr = json.loads(bytes(self._mm[8 : 8 + hlen]))
        self.meta = hdr.pop("__metadata__", {})
        self.header: dict[str, Any] = hdr
        self._base = 8 + hlen

    def names(self) -> list[str]:
        return list(self.header)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.header[name]["shape"])

    def raw(self, name: str) -> np.ndarray:
        info = self.header[name]
        dt = _ST_DT[info["dtype"]]
        a, b = info["data_offsets"]
        arr = np.frombuffer(self._mm, dtype=dt, count=(b - a) // dt.itemsize, offset=self._base + a)
        return arr.reshape(tuple(info["shape"]))

    def f32(self, name: str) -> np.ndarray:
        info = self.header[name]
        arr = self.raw(name)
        if info["dtype"] == "BF16":
            return bf16_bits_to_f32(arr)
        return arr.astype(np.float32)


def write_safetensors(path: str | os.PathLike[str], tensors: dict[str, np.ndarray], bf16: set[str] | None = None,
                      metadata: dict[str, str] | None = None) -> None:
    """Names in `bf16` are float32 arrays stored as BF16; everything else keeps its numpy dtype."""
    bf16 = bf16 or set()
    names = sorted(tensors)
    hdr: dict[str, Any] = {}
    blobs: list[bytes] = []
    off = 0
    st_name = {np.dtype(np.float32): "F32", np.dtype(np.int32): "I32", np.dtype(np.int64): "I64",
               np.dtype(np.uint16): "BF16", np.dtype(np.uint8): "U8"}
    for n in names:
        a = tensors[n]
        if n in bf16:
            a = f32_to_bf16_bits(a)
        a = np.ascontiguousarray(a)
        blob = a.tobytes()
        hdr[n] = {"dtype": st_name[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(blob)]}
        off += len(blob)
        blobs.append(blob)
    if metadata:
        hdr["__metadata__"] = metadata
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


# ---------------------------------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class DFlashConfig:
    hidden: int = 2048
    layers: int = 5
    nq: int = 16
    nkv: int = 2
    hd: int = 128
    inter: int = 6144
    vocab: int = 248320
    window: int = 2048
    block: int = 8
    mask_id: int = 248077
    conv_k: int = 2
    conv_g: int = 16
    rank: int = 256
    top_k: int = 16
    eps: float = 1e-6
    theta: float = 1e7
    mult: float = 1.0
    softcap: float = 0.0
    causal: bool = True
    taps: list[int] = field(default_factory=lambda: [19, 23, 27, 31, 35])

    @staticmethod
    def from_json(cfg: dict[str, Any]) -> "DFlashConfig":
        df = cfg.get("dflash_config", {})

        def g(k: str, default: Any = None) -> Any:
            return cfg[k] if k in cfg else df.get(k, default)

        c = DFlashConfig(
            hidden=cfg["hidden_size"], layers=cfg["num_hidden_layers"], nq=cfg["num_attention_heads"],
            nkv=cfg["num_key_value_heads"], hd=cfg["head_dim"], inter=cfg["intermediate_size"],
            vocab=cfg["vocab_size"], window=cfg["sliding_window"], block=g("block_size"), mask_id=g("mask_token_id"),
            conv_k=g("conv_kernel_size"), conv_g=g("conv_group_size"), rank=g("selector_rank"),
            top_k=g("selector_top_k"), eps=float(cfg.get("rms_norm_eps", 1e-6)), theta=float(cfg.get("rope_theta", 1e7)),
            mult=float(g("output_multiplier", 1.0) or 1.0), softcap=float(g("final_logit_softcapping", 0.0) or 0.0),
            causal=bool(cfg.get("is_causal", True)), taps=list(g("target_layer_ids")),
        )
        c.validate()
        return c

    def validate(self) -> None:
        assert self.conv_k in (1, 2), "conv_kernel_size must be 1 or 2"
        assert self.hidden % self.conv_g == 0 and self.hd % 2 == 0 and self.nq % self.nkv == 0
        assert 2 <= self.block <= MAX_BLOCK and self.top_k == TOPK and 0 < self.rank <= 256

    @property
    def kp(self) -> int:  # kernel_projection rows: 2 branches x K taps x groups
        return 2 * self.conv_k * (self.hidden // self.conv_g)


def expected_shapes(c: DFlashConfig) -> dict[str, tuple[int, ...]]:
    H, I, hd = c.hidden, c.inter, c.hd
    s: dict[str, tuple[int, ...]] = {
        "fc.weight": (H, len(c.taps) * H), "hidden_norm.weight": (H,), "norm.weight": (H,),
        "candidate_selector.hidden_projection.weight": (c.rank, H),
        "candidate_selector.predecessor_codebook": (c.vocab, c.rank),
        "candidate_selector.successor_codebook": (c.vocab, c.rank),
    }
    for l in range(c.layers):
        p = f"layers.{l}."
        s.update({
            p + "input_layernorm.weight": (H,), p + "post_attention_layernorm.weight": (H,),
            p + "self_attn.q_norm.weight": (hd,), p + "self_attn.k_norm.weight": (hd,),
            p + "self_attn.q_proj.weight": (c.nq * hd, H), p + "self_attn.k_proj.weight": (c.nkv * hd, H),
            p + "self_attn.v_proj.weight": (c.nkv * hd, H), p + "self_attn.o_proj.weight": (H, c.nq * hd),
            p + "mlp.gate_proj.weight": (I, H), p + "mlp.up_proj.weight": (I, H), p + "mlp.down_proj.weight": (H, I),
            p + "attention_conv.kernel_projection.weight": (c.kp, H),
            p + "attention_conv.base_kernel": (2, c.conv_k, H),
            p + "mlp_conv.kernel_projection.weight": (c.kp, H),
            p + "mlp_conv.base_kernel": (2, c.conv_k, H),
        })
    return s


# ---------------------------------------------------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------------------------------------------------
def lin(x: np.ndarray, w: np.ndarray, out_f32: bool = False) -> np.ndarray:
    y = np.matmul(x.astype(np.float32), w.T.astype(np.float32))
    return y if out_f32 else rb(y)


def rms_f32(y: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    inv = (1.0 / np.sqrt(np.mean(y.astype(np.float32) ** 2, axis=-1, keepdims=True) + np.float32(eps))).astype(np.float32)
    return (y * inv * w).astype(np.float32)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return rb(rms_f32(x, w, eps))


def neox_rope(x: np.ndarray, pos: np.ndarray, theta: float) -> np.ndarray:
    """x [rows, heads, hd] (float32, not yet rounded); half-split pairs (d, d + hd/2). No rounding here."""
    hd = x.shape[-1]
    half = hd // 2
    inv = np.exp(-np.log(np.float32(theta)) * (2.0 * np.arange(half, dtype=np.float32)) / np.float32(hd)).astype(np.float32)
    ang = pos.astype(np.float32)[:, None] * inv[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(np.float32)


def qk_norm_rope(x: np.ndarray, w: np.ndarray, pos: np.ndarray, c: DFlashConfig) -> np.ndarray:
    """x [rows, heads*hd] BF16 -> per-head RMS(w) -> RoPE -> BF16 [rows, heads, hd]."""
    r = x.shape[0]
    xh = x.reshape(r, -1, c.hd)
    return rb(neox_rope(rms_f32(xh, w, c.eps), pos, c.theta))


def dyn_conv_f32(x: np.ndarray, dkp: np.ndarray, base: np.ndarray, branch: int, c: DFlashConfig) -> np.ndarray:
    """Grouped dynamic causal conv (K <= 2, per-row `t_local > 0` for the second tap). Returns the FP32 accumulator."""
    B, H = x.shape
    G = H // c.conv_g
    acc = np.zeros((B, H), np.float32)
    for tap in range(c.conv_k):
        bk = base[branch, tap][None, :]
        dk = np.repeat(dkp[:, branch * c.conv_k * G + tap * G : branch * c.conv_k * G + (tap + 1) * G], c.conv_g, axis=1)
        xs = np.zeros_like(x)
        xs[tap:] = x[: B - tap] if tap else x
        term = (bk * xs + dk * xs).astype(np.float32)
        if tap:
            term[:tap] = 0.0
        acc = acc + term
    return acc


def conv_res_norm(o: np.ndarray, dkp: np.ndarray, base: np.ndarray, resid: np.ndarray, norm_w: np.ndarray,
                  c: DFlashConfig) -> tuple[np.ndarray, np.ndarray]:
    """branch-1 conv + residual (stored BF16) and RMSNorm computed from the UNROUNDED sum (as the fused kernel does)."""
    y = dyn_conv_f32(o, dkp, base, 1, c) + resid
    return rb(y), rb(rms_f32(y, norm_w, c.eps))


# ---------------------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Proposal:
    ids: list[int]
    cand_ids: np.ndarray       # [k, 16]
    cand_logits: np.ndarray    # [k, 16] raw (pre-selector, x output_multiplier)
    h_final: np.ndarray        # [k, H] BF16-valued
    sel_logits: np.ndarray     # [k, 16] selector logits (softcap applied if configured; -inf where invalid)


class DFlashRef:
    def __init__(self, cfg: DFlashConfig, w: dict[str, np.ndarray], embed: Callable[[np.ndarray], np.ndarray],
                 head: Callable[[np.ndarray], np.ndarray]) -> None:
        self.c, self.w, self.embed, self.head = cfg, w, embed, head
        self.kv_k = [np.zeros((0, cfg.nkv, cfg.hd), np.float32) for _ in range(cfg.layers)]
        self.kv_v = [np.zeros((0, cfg.nkv, cfg.hd), np.float32) for _ in range(cfg.layers)]
        self.kv_len = 0

    def _p(self, l: int, n: str) -> np.ndarray:
        return self.w[f"layers.{l}.{n}"]

    # ---- ingest -----------------------------------------------------------------------------------------------------
    def ingest(self, taps: np.ndarray, pos0: int) -> None:
        c = self.c
        n = taps.shape[0]
        assert taps.shape[1] == len(c.taps) * c.hidden
        if pos0 > self.kv_len:
            raise ValueError("ingest: pos0 > kv_len (hole in the draft KV)")
        h = rmsnorm(lin(taps, self.w["fc.weight"]), self.w["hidden_norm.weight"], c.eps)
        pos = np.arange(pos0, pos0 + n)
        for l in range(c.layers):
            k = lin(h, self._p(l, "self_attn.k_proj.weight"))
            v = lin(h, self._p(l, "self_attn.v_proj.weight")).reshape(n, c.nkv, c.hd)
            k = qk_norm_rope(k, self._p(l, "self_attn.k_norm.weight"), pos, c)
            for buf, val in ((self.kv_k, k), (self.kv_v, v)):
                cur = buf[l]
                if len(cur) < pos0 + n:
                    cur = np.concatenate([cur, np.zeros((pos0 + n - len(cur), c.nkv, c.hd), np.float32)])
                cur[pos0 : pos0 + n] = val
                buf[l] = cur
        self.kv_len = pos0 + n

    # ---- attention --------------------------------------------------------------------------------------------------
    def _attn(self, l: int, q: np.ndarray, kb: np.ndarray, vb: np.ndarray, anchor_pos: int, valid_pos_lo: int) -> np.ndarray:
        c = self.c
        B = q.shape[0]
        win_lo = max(0, anchor_pos - (c.window - 1))
        ctx_lo = max(win_lo, valid_pos_lo)
        k_all = np.concatenate([self.kv_k[l][ctx_lo:anchor_pos], kb])  # [Lc + B, nkv, hd]
        v_all = np.concatenate([self.kv_v[l][ctx_lo:anchor_pos], vb])
        n_ctx = anchor_pos - ctx_lo
        gqa = c.nq // c.nkv
        scale = np.float32(1.0 / math.sqrt(c.hd))
        out = np.zeros((B, c.nq, c.hd), np.float32)
        for h in range(c.nq):
            kvh = h // gqa
            s = (q[:, h, :] @ k_all[:, kvh, :].T) * scale  # [B, Lc+B]
            if c.causal:
                for m in range(B):
                    s[m, n_ctx + m + 1 :] = -np.inf
            s = s - s.max(axis=1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(axis=1, keepdims=True)
            out[:, h, :] = p @ v_all[:, kvh, :]
        return rb(out.reshape(B, c.nq * c.hd))

    # ---- propose ----------------------------------------------------------------------------------------------------
    def propose(self, anchor: int, anchor_pos: int, k: int, valid_pos_lo: int = 0, eos: int | None = None,
                ignore_eos: bool = True) -> Proposal:
        c = self.c
        B = c.block
        k = min(k, B - 1)
        if self.kv_len < anchor_pos:
            raise ValueError("propose: draft KV does not cover [0, anchor_pos) (missing ingest)")
        ids = np.array([anchor] + [c.mask_id] * (B - 1), np.int64)
        pos = np.arange(anchor_pos, anchor_pos + B)
        x0 = rb(self.embed(ids))
        n = rmsnorm(x0, self._p(0, "input_layernorm.weight"), c.eps)
        for l in range(c.layers):
            a_base, m_base = self._p(l, "attention_conv.base_kernel"), self._p(l, "mlp_conv.base_kernel")
            dyn = lin(n, self._p(l, "attention_conv.kernel_projection.weight"))
            cc = rb(dyn_conv_f32(n, dyn, a_base, 0, c))
            q = qk_norm_rope(lin(cc, self._p(l, "self_attn.q_proj.weight")), self._p(l, "self_attn.q_norm.weight"), pos, c)
            kb = qk_norm_rope(lin(cc, self._p(l, "self_attn.k_proj.weight")), self._p(l, "self_attn.k_norm.weight"), pos, c)
            vb = lin(cc, self._p(l, "self_attn.v_proj.weight")).reshape(B, c.nkv, c.hd)
            att = self._attn(l, q, kb, vb, anchor_pos, valid_pos_lo)
            o = lin(att, self._p(l, "self_attn.o_proj.weight"))
            x1, n2 = conv_res_norm(o, dyn, a_base, x0, self._p(l, "post_attention_layernorm.weight"), c)
            dm = lin(n2, self._p(l, "mlp_conv.kernel_projection.weight"))
            c2 = rb(dyn_conv_f32(n2, dm, m_base, 0, c))
            g, u = lin(c2, self._p(l, "mlp.gate_proj.weight")), lin(c2, self._p(l, "mlp.up_proj.weight"))
            mid = rb((g / (1.0 + np.exp(-g))).astype(np.float32) * u)
            d = lin(mid, self._p(l, "mlp.down_proj.weight"))
            nw = self.w["norm.weight"] if l + 1 == c.layers else self._p(l + 1, "input_layernorm.weight")
            x0, n = conv_res_norm(d, dm, m_base, x1, nw, c)
        h_final = n[1 : k + 1]
        hproj = lin(h_final, self.w["candidate_selector.hidden_projection.weight"], out_f32=True)
        logits = (self.head(h_final).astype(np.float32)) * np.float32(c.mult)
        cand_ids = np.zeros((k, TOPK), np.int64)
        cand_val = np.zeros((k, TOPK), np.float32)
        for r in range(k):
            lg = np.where(np.isfinite(logits[r]), logits[r], -3.0e38)
            order = np.lexsort((np.arange(lg.shape[0]), -lg))[:TOPK]  # desc logit, ties -> low id
            cand_ids[r], cand_val[r] = order, lg[order]
        picks, sel_all = self._select(anchor, cand_ids, cand_val, hproj, eos, ignore_eos)
        return Proposal(picks, cand_ids, cand_val, h_final, sel_all)

    def _select(self, anchor: int, cand_ids: np.ndarray, cand_val: np.ndarray, hproj: np.ndarray, eos: int | None,
                ignore_eos: bool) -> tuple[list[int], np.ndarray]:
        c = self.c
        pred, succ = self.w["candidate_selector.predecessor_codebook"], self.w["candidate_selector.successor_codebook"]
        k = cand_ids.shape[0]
        sel_all = np.full((k, TOPK), -np.inf, np.float32)
        picks: list[int] = []
        prev = anchor
        for s in range(k):
            ph = (pred[prev, : c.rank] * hproj[s]).astype(np.float32) if 0 <= prev < c.vocab else np.zeros(c.rank, np.float32)
            best_v, best_score = -1, -np.inf
            for j in range(TOPK):
                vid = int(cand_ids[s, j])
                if not (0 <= vid < c.vocab):
                    continue
                raw = np.float32(cand_val[s, j] + np.float32(np.dot(succ[vid, : c.rank], ph)))
                if c.softcap > 0.0:
                    raw = np.float32(c.softcap * np.tanh(raw / c.softcap))
                sel_all[s, j] = raw
                if not np.isfinite(raw):
                    continue
                if raw > best_score or (raw == best_score and vid < best_v):
                    best_score, best_v = raw, vid
            if best_v < 0:
                break
            picks.append(best_v)
            prev = best_v
            if not ignore_eos and eos is not None and best_v == eos:
                break
        return picks, sel_all


# ---------------------------------------------------------------------------------------------------------------------
# Loading real weights
# ---------------------------------------------------------------------------------------------------------------------
def _resolve_st(path: str) -> tuple[Path, Path]:
    p = Path(path)
    if p.is_dir():
        return p / "model.safetensors", p / "config.json"
    return p, p.parent / "config.json"


def check_weights(path: str) -> int:
    st_path, cfg_path = _resolve_st(path)
    cfg = DFlashConfig.from_json(json.loads(cfg_path.read_text()))
    st = SafeTensors(st_path)
    exp = expected_shapes(cfg)
    bad = 0
    for n, shp in exp.items():
        if n not in st.header:
            print(f"MISSING  {n} expected {shp}")
            bad += 1
        elif st.shape(n) != shp:
            print(f"SHAPE    {n}: file {st.shape(n)} != expected {shp}")
            bad += 1
        elif st.header[n]["dtype"] != "BF16":
            print(f"DTYPE    {n}: {st.header[n]['dtype']} (expected BF16)")
            bad += 1
    extra = sorted(set(st.names()) - set(exp))
    print(f"check-weights: {len(exp)} expected tensors, {bad} problem(s), {len(extra)} extra: {extra[:6]}")
    print(f"config: H={cfg.hidden} L={cfg.layers} q/kv={cfg.nq}/{cfg.nkv}x{cfg.hd} I={cfg.inter} block={cfg.block} "
          f"taps={cfg.taps} rank={cfg.rank} theta={cfg.theta:g} causal={cfg.causal}")
    return 0 if bad == 0 else 1


def _find_in_index(d: Path, names: list[str]) -> tuple[Path, str]:
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        for n in names:
            if n in wm:
                return d / wm[n], n
    for f in sorted(d.glob("*.safetensors")):
        st = SafeTensors(f)
        for n in names:
            if n in st.header:
                return f, n
    raise KeyError(f"none of {names} found under {d}")


def load_target_tables(target: str) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], int]:
    p = Path(target)
    if p.is_dir():
        ef, en = _find_in_index(p, ["model.embed_tokens.weight", "model.language_model.embed_tokens.weight", "embed_tokens.weight"])
        hf, hn = _find_in_index(p, ["lm_head.weight", "model.lm_head.weight", "language_model.lm_head.weight"])
    else:
        ef = hf = p
        ef_st = SafeTensors(p)
        en = next(n for n in ("model.embed_tokens.weight", "embed_tokens.weight") if n in ef_st.header)
        hn = next(n for n in ("lm_head.weight", "model.lm_head.weight") if n in ef_st.header)
    est, hst = SafeTensors(ef), SafeTensors(hf)
    if est.header[en]["dtype"] != "BF16" or hst.header[hn]["dtype"] != "BF16":
        raise SystemExit("target embed_tokens / lm_head must be BF16 for the standalone reference")
    emb, head = est.raw(en), hst.raw(hn)

    def embed(ids: np.ndarray) -> np.ndarray:
        return bf16_bits_to_f32(emb[ids])

    def head_fn(h: np.ndarray) -> np.ndarray:
        out = np.empty((h.shape[0], head.shape[0]), np.float32)
        for s in range(0, head.shape[0], 8192):
            out[:, s : s + 8192] = h.astype(np.float32) @ bf16_bits_to_f32(head[s : s + 8192]).T
        return out

    return embed, head_fn, head.shape[0]


def run_real(args: argparse.Namespace) -> int:
    st_path, cfg_path = _resolve_st(args.weights)
    cfg = DFlashConfig.from_json(json.loads(cfg_path.read_text()))
    st = SafeTensors(st_path)
    w = {n: st.f32(n) for n in expected_shapes(cfg)}
    embed, head, vocab = load_target_tables(args.target)
    assert vocab == cfg.vocab, f"target vocab {vocab} != drafter vocab {cfg.vocab}"
    rng = np.random.default_rng(args.seed)
    n_ctx = args.ctx_rows
    taps = rb(rng.standard_normal((n_ctx, len(cfg.taps) * cfg.hidden)).astype(np.float32))
    ref = DFlashRef(cfg, w, embed, head)
    ref.ingest(taps, 0)
    prop = ref.propose(args.anchor_token, n_ctx, args.k)
    out = {
        "taps": taps, "anchor_token": np.array([args.anchor_token], np.int32), "anchor_pos": np.array([n_ctx], np.int32),
        "cand_ids": prop.cand_ids.astype(np.int32), "cand_logits": prop.cand_logits, "h_final": prop.h_final,
        "draft_ids": np.array(prop.ids, np.int32), "sel_logits": np.nan_to_num(prop.sel_logits, neginf=-3.0e38),
    }
    write_safetensors(args.out, out, bf16={"taps", "h_final"}, metadata={"generator": "qwen4_dflash_reference.py",
                                                                         "seed": str(args.seed)})
    print(f"drafts={prop.ids}  wrote {args.out}")
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Self test (synthetic tiny model; no files, no torch)
# ---------------------------------------------------------------------------------------------------------------------
def _tiny(seed: int = 0, window: int = 64) -> tuple[DFlashConfig, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    cfg = DFlashConfig(hidden=32, layers=2, nq=4, nkv=2, hd=16, inter=48, vocab=64, window=window, block=4, mask_id=63,
                       conv_k=2, conv_g=16, rank=8, top_k=16, theta=1e4, taps=[1, 2])
    rng = np.random.default_rng(seed)
    w: dict[str, np.ndarray] = {}
    for n, shp in expected_shapes(cfg).items():
        if n.endswith("norm.weight") or n.endswith("layernorm.weight"):
            w[n] = rb(1.0 + 0.1 * rng.standard_normal(shp).astype(np.float32))
        elif "base_kernel" in n:
            w[n] = rb(0.5 * rng.standard_normal(shp).astype(np.float32))
        else:
            w[n] = rb((0.3 / math.sqrt(shp[-1])) * rng.standard_normal(shp).astype(np.float32))
    emb = rb(rng.standard_normal((cfg.vocab, cfg.hidden)).astype(np.float32))
    head = rb(rng.standard_normal((cfg.vocab, cfg.hidden)).astype(np.float32) / math.sqrt(cfg.hidden))
    return cfg, w, emb, head


def self_test() -> int:
    fails = 0

    def check(ok: bool, msg: str) -> None:
        nonlocal fails
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        fails += 0 if ok else 1

    print("qwen4_dflash_reference self-test")
    # --- bf16 rounding
    one_ulp = np.float32(2.0 ** -7)
    tie_even = np.float32(1.0) + one_ulp / 2   # exactly halfway between 1.0 and 1+2^-7 -> even (1.0)
    tie_odd = np.float32(1.0) + one_ulp + one_ulp / 2  # halfway between 1+2^-7 and 1+2^-6 -> even (1+2^-6)
    r = rb(np.array([tie_even, tie_odd, 3.14159265, -0.0, np.inf], np.float32))
    check(r[0] == 1.0 and r[1] == np.float32(1.0 + 2 * one_ulp) and r[3] == 0.0 and np.isinf(r[4]), "bf16 RNE ties-to-even")
    x = np.random.default_rng(1).standard_normal(1000).astype(np.float32)
    check(np.array_equal(rb(rb(x)), rb(x)) and np.array_equal(bf16_bits_to_f32(f32_to_bf16_bits(x)), rb(x)),
          "bf16 rounding idempotent; bits roundtrip")

    cfg, w, emb, head = _tiny()
    embed = lambda ids: emb[ids]  # noqa: E731
    headfn = lambda h: h @ head.T  # noqa: E731
    rng = np.random.default_rng(7)
    nctx = 12
    taps = rb(rng.standard_normal((nctx, 2 * cfg.hidden)).astype(np.float32))

    def fresh(win: int | None = None) -> DFlashRef:
        c = cfg if win is None else DFlashConfig(**{**cfg.__dict__, "window": win})
        return DFlashRef(c, w, embed, headfn)

    # --- rope: position 0 is identity; pairs rotate by pos*inv_freq (explicit python oracle)
    v = rng.standard_normal((3, 2, cfg.hd)).astype(np.float32)
    got = neox_rope(v, np.array([0, 5, 9]), cfg.theta)
    ok = np.allclose(got[0], v[0], atol=1e-6)
    for ri, p in ((1, 5), (2, 9)):
        for d in range(cfg.hd // 2):
            a = p * cfg.theta ** (-2.0 * d / cfg.hd)
            e0 = v[ri, 0, d] * math.cos(a) - v[ri, 0, d + cfg.hd // 2] * math.sin(a)
            e1 = v[ri, 0, d + cfg.hd // 2] * math.cos(a) + v[ri, 0, d] * math.sin(a)
            ok &= abs(got[ri, 0, d] - e0) < 1e-4 and abs(got[ri, 0, d + cfg.hd // 2] - e1) < 1e-4
    check(bool(ok), "NeoX half-split RoPE == explicit per-pair rotation")

    # --- dyn conv vs explicit loops (K=2, g=16, tap 1 masked on row 0)
    B, H, G = cfg.block, cfg.hidden, cfg.hidden // cfg.conv_g
    xin = rb(rng.standard_normal((B, H)).astype(np.float32))
    dkp = rb(rng.standard_normal((B, cfg.kp)).astype(np.float32))
    base = w["layers.0.attention_conv.base_kernel"]
    for br in (0, 1):
        got = dyn_conv_f32(xin, dkp, base, br, cfg)
        exp = np.zeros((B, H), np.float32)
        for t in range(B):
            for ch in range(H):
                g = ch // cfg.conv_g
                acc = np.float32(base[br, 0, ch] * xin[t, ch] + dkp[t, br * 2 * G + g] * xin[t, ch])
                if t > 0:
                    acc += np.float32(base[br, 1, ch] * xin[t - 1, ch] + dkp[t, br * 2 * G + G + g] * xin[t - 1, ch])
                exp[t, ch] = acc
        check(np.allclose(got, exp, rtol=1e-5, atol=1e-5), f"dyn_conv branch {br} == explicit loops")

    # --- ingest chunk-invariance + hole rejection
    a, b = fresh(), fresh()
    a.ingest(taps, 0)
    b.ingest(taps[:5], 0)
    b.ingest(taps[5:], 5)
    check(all(np.array_equal(a.kv_k[l], b.kv_k[l]) and np.array_equal(a.kv_v[l], b.kv_v[l]) for l in range(cfg.layers)),
          "ingest in one call == ingest in two chunks (bitwise)")
    try:
        fresh().ingest(taps, 3)
        check(False, "ingest with a hole is rejected")
    except ValueError:
        check(True, "ingest with a hole is rejected")

    # --- determinism + structure
    p1 = a.propose(5, nctx, 3)
    p2 = a.propose(5, nctx, 3)
    check(p1.ids == p2.ids and np.array_equal(p1.h_final, p2.h_final), "propose deterministic / re-entrant (no state leak)")
    check(len(p1.ids) == 3 and all(int(t) in set(p1.cand_ids[i].tolist()) for i, t in enumerate(p1.ids)),
          "each draft is one of that row's top-16 candidates")
    srt = all(np.all(np.diff(p1.cand_logits[r]) <= 0) for r in range(3))
    full = headfn(p1.h_final)
    check(srt and all(p1.cand_ids[r, 0] == int(np.argmax(full[r])) for r in range(3)),
          "top-16 sorted desc and cand[0] == lm_head argmax (lowest id on ties)")

    # --- causality inside the block: perturbing a LATER block position cannot change earlier rows.
    # rows are h_final[0..k) == block positions 1..k; changing the last mask id is invisible to positions < B-1
    # because masks share one id, so instead perturb the embedding of the mask token AND compare row 0 only via the
    # anchor: use two proposals that differ only in `anchor` -> everything changes; the converse check uses a clone
    # whose mask embedding differs at the last row through `embed` returning a row-dependent perturbation.
    calls: list[np.ndarray] = []

    def embed_pert(ids: np.ndarray) -> np.ndarray:
        e = emb[ids].copy()
        if calls:  # second run: perturb the LAST block row only
            e[-1] += 0.5
        calls.append(e)
        return e

    r1 = DFlashRef(cfg, w, embed_pert, headfn)
    r1.ingest(taps, 0)
    h_a = r1.propose(5, nctx, cfg.block - 1).h_final
    h_b = r1.propose(5, nctx, cfg.block - 1).h_final
    check(np.array_equal(h_a[:-1], h_b[:-1]) and not np.array_equal(h_a[-1], h_b[-1]),
          "block is causal: perturbing the last row changes only that row")

    # --- sliding window: keys older than anchor_pos - (window-1) are invisible
    win = 4
    t2 = taps.copy()
    t2[: nctx - win] = rb(rng.standard_normal((nctx - win, 2 * cfg.hidden)).astype(np.float32))  # positions < win_lo
    ra, rbk = fresh(win), fresh(win)
    ra.ingest(taps, 0)
    rbk.ingest(t2, 0)
    pa, pb = ra.propose(5, nctx, 3), rbk.propose(5, nctx, 3)
    # window is [anchor-(win-1), anchor): positions nctx-win+1 .. nctx-1 ; position nctx-win is outside
    t3 = taps.copy()
    t3[nctx - win + 1 :] = rb(rng.standard_normal((win - 1, 2 * cfg.hidden)).astype(np.float32))
    rc = fresh(win)
    rc.ingest(t3, 0)
    pc = rc.propose(5, nctx, 3)
    check(np.array_equal(pa.h_final, pb.h_final) and not np.array_equal(pa.h_final, pc.h_final),
          "sliding window: keys below anchor-(W-1) invisible, keys inside visible")

    # --- selector oracle: explicit python loops + tie -> lowest id
    cfg2 = DFlashConfig(**cfg.__dict__)
    w2 = dict(w)
    w2["candidate_selector.successor_codebook"] = np.zeros_like(w["candidate_selector.successor_codebook"])
    r2 = DFlashRef(cfg2, w2, embed, lambda h: np.zeros((h.shape[0], cfg.vocab), np.float32))  # all logits tie
    r2.ingest(taps, 0)
    pt = r2.propose(5, nctx, 3)
    check(pt.ids == [0, 0, 0] and all(list(pt.cand_ids[r]) == list(range(16)) for r in range(3)),
          "all-equal logits: top-16 == ids 0..15 and selector picks the lowest id")
    pred, succ = w["candidate_selector.predecessor_codebook"], w["candidate_selector.successor_codebook"]
    hproj = lin(p1.h_final, w["candidate_selector.hidden_projection.weight"], out_f32=True)
    prev, exp_ids = 5, []
    for s in range(3):
        best, bs = -1, -1e30
        for j in range(16):
            vid = int(p1.cand_ids[s, j])
            sc = float(p1.cand_logits[s, j]) + float(sum(float(succ[vid, i]) * float(pred[prev, i]) * float(hproj[s, i])
                                                         for i in range(cfg.rank)))
            if sc > bs + 1e-12 or (abs(sc - bs) <= 1e-12 and vid < best):
                best, bs = vid, sc
        exp_ids.append(best)
        prev = best
    check(exp_ids == p1.ids, f"selector == explicit python oracle ({exp_ids})")

    # --- safetensors writer/reader roundtrip
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pth = Path(td) / "t.safetensors"
        write_safetensors(pth, {"a": rb(x[:8].reshape(2, 4)), "b": np.arange(3, dtype=np.int32)}, bf16={"a"})
        st = SafeTensors(pth)
        check(np.array_equal(st.f32("a"), rb(x[:8].reshape(2, 4))) and np.array_equal(st.raw("b"), np.arange(3)),
              "safetensors write/read roundtrip (BF16 + I32)")

    print(f"self-test: {'ALL PASS' if fails == 0 else f'{fails} FAILURE(S)'}")
    return 0 if fails == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check-weights", metavar="DRAFTER")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--weights")
    ap.add_argument("--target")
    ap.add_argument("--out", default="dflash2-ref.safetensors")
    ap.add_argument("--ctx-rows", type=int, default=16)
    ap.add_argument("--anchor-token", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=7)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.check_weights:
        return check_weights(args.check_weights)
    if args.run:
        if not args.weights or not args.target:
            ap.error("--run needs --weights and --target")
        return run_real(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

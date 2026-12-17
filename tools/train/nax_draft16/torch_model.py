"""PyTorch WHT-INT4 QAT model for Qwen4 NAX-Draft-16 matching `model.py` and Metal 4 shaders 1-to-1."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.train.nax_draft16.model import NaxDraft16Spec, nd16_seed_indices
from tools.train.nax_draft16.qat import make_wht_int4_qat_linear

DEFAULT_SIGN_SEED_BASE = 0x5157344E44313600


def _group_rms_torch(x: torch.Tensor, n_chunks: int, chunk_dim: int, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    xg = x.reshape(*orig_shape[:-1], n_chunks, chunk_dim).float()
    inv = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xg * inv).to(torch.bfloat16).reshape(orig_shape)


def _rmsnorm_torch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * inv).to(torch.bfloat16).float()
    wf = w.to(torch.bfloat16).float()
    return (xn * wf).to(torch.bfloat16)


def _qk_rope_torch(
    q_bf: torch.Tensor,
    k_bf: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    inv_freq: torch.Tensor,
    pos: torch.Tensor,
    heads: int,
    kv_heads: int,
    hd: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = q_bf.shape
    half = hd // 2
    if pos.dim() == 1:
        pos = pos[None, :].expand(B, T)
    angles = pos.float()[:, :, None] * inv_freq[None, None, :]  # [B, T, half]
    cs = torch.cos(angles)[:, None, :, :]
    sn = torch.sin(angles)[:, None, :, :]

    def _apply(inp: torch.Tensor, n_h: int, w: torch.Tensor) -> torch.Tensor:
        x = inp.reshape(B, T, n_h, hd).permute(0, 2, 1, 3)  # [B, H, T, hd]
        xn = _rmsnorm_torch(x, w, eps).float()
        x0 = xn[..., :half]
        x1 = xn[..., half:]
        r0 = x0 * cs - x1 * sn
        r1 = x1 * cs + x0 * sn
        return torch.cat((r0, r1), dim=-1).to(torch.bfloat16)  # [B, H, T, hd]

    return _apply(q_bf, heads, qn_w), _apply(k_bf, kv_heads, kn_w)


def _k_rope_torch(
    k_bf: torch.Tensor, kn_w: torch.Tensor, inv_freq: torch.Tensor, pos: torch.Tensor, kv_heads: int, hd: int, eps: float
) -> torch.Tensor:
    """K-only twin of `_qk_rope_torch` (direct KV ingest): `[B, T, kv*hd]` -> `[B, kv, T, hd]` BF16."""
    B, T, _ = k_bf.shape
    half = hd // 2
    if pos.dim() == 1:
        pos = pos[None, :].expand(B, T)
    angles = pos.float()[:, :, None] * inv_freq[None, None, :]
    cs = torch.cos(angles)[:, None, :, :]
    sn = torch.sin(angles)[:, None, :, :]
    x = k_bf.reshape(B, T, kv_heads, hd).permute(0, 2, 1, 3)
    xn = _rmsnorm_torch(x, kn_w, eps).float()
    x0, x1 = xn[..., :half], xn[..., half:]
    return torch.cat((x0 * cs - x1 * sn, x1 * cs + x0 * sn), dim=-1).to(torch.bfloat16)


def _dyn_conv_torch(
    x: torch.Tensor,
    dyn: torch.Tensor,
    base: torch.Tensor,
    branch: int,
    res: torch.Tensor | None,
    gsize: int,
) -> torch.Tensor:
    """Twin of `model._dyn_conv_np` / `qwen4_dflash.cpp::ref_conv` over `[B, T, H]` (conv axis = T, block-local)."""
    B, T, H = x.shape
    G = H // gsize
    b = base.to(torch.bfloat16).float().reshape(4, H)
    d = dyn.float().reshape(B, T, 4, G)
    cur_w = b[2 * branch] + d[:, :, 2 * branch, :].repeat_interleave(gsize, dim=-1)
    prv_w = b[2 * branch + 1] + d[:, :, 2 * branch + 1, :].repeat_interleave(gsize, dim=-1)
    xf = x.float()
    acc = cur_w * xf
    if T > 1:
        acc = acc + F.pad(prv_w[:, 1:] * xf[:, :-1], (0, 0, 1, 0))  # row 0 has no previous-tap term
    if res is not None:
        acc = acc + res.float()
    return acc.to(torch.bfloat16)


class _DrafterLayer(nn.Module):
    def __init__(
        self,
        spec: NaxDraft16Spec,
        qkv_seed: int,
        o_seed: int,
        gu_seed: int,
        down_seed: int,
        attn_kp_seed: int = 0,
        mlp_kp_seed: int = 0,
    ) -> None:
        super().__init__()
        self.has_dyn_conv = bool(spec.has_dyn_conv)
        self.conv_group_size = int(spec.conv_group_size)
        H, I = spec.hidden, spec.inter
        qd = spec.heads * spec.head_dim
        kvd = spec.kv_heads * spec.head_dim
        self.heads = spec.heads
        self.kv_heads = spec.kv_heads
        self.head_dim = spec.head_dim
        self.sliding_window = spec.sliding_window
        self.rms_eps = spec.rms_eps

        self.input_layernorm_weight = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.q_proj = make_wht_int4_qat_linear(H, qd, sign_seed=qkv_seed)
        self.k_proj = make_wht_int4_qat_linear(H, kvd, sign_seed=qkv_seed)
        self.v_proj = make_wht_int4_qat_linear(H, kvd, sign_seed=qkv_seed)
        self.o_proj = make_wht_int4_qat_linear(qd, H, sign_seed=o_seed)
        self.q_norm_weight = nn.Parameter(torch.ones(spec.head_dim, dtype=torch.float32))
        self.k_norm_weight = nn.Parameter(torch.ones(spec.head_dim, dtype=torch.float32))
        self.post_attention_layernorm_weight = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.gate_proj = make_wht_int4_qat_linear(H, I, sign_seed=gu_seed)
        self.up_proj = make_wht_int4_qat_linear(H, I, sign_seed=gu_seed)
        self.down_proj = make_wht_int4_qat_linear(I, H, sign_seed=down_seed)
        if self.has_dyn_conv:
            # Identity-like start: current tap 1, previous tap 0 ([branch][tap][ch] flat), small dynamic projection.
            ident = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32).repeat_interleave(H)
            self.attn_conv_base = nn.Parameter(ident.clone())
            self.mlp_conv_base = nn.Parameter(ident.clone())
            self.attn_kp = make_wht_int4_qat_linear(H, spec.conv_kp_dim, sign_seed=attn_kp_seed)
            self.mlp_kp = make_wht_int4_qat_linear(H, spec.conv_kp_dim, sign_seed=mlp_kp_seed)
            nn.init.normal_(self.attn_kp.weight, std=0.002)
            nn.init.normal_(self.mlp_kp.weight, std=0.002)

    def ingest_kv(
        self, hn: torch.Tensor, inv_freq: torch.Tensor, pos: torch.Tensor, *, qat_enabled: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """DFlash2 direct KV ingest: `hn` `[B, T, H]` -> `(k_rope [B, kv, T, hd], v [B, kv, T, hd])` (no layer stack)."""
        B, T, _ = hn.shape
        kl = self.k_proj(hn, qat_enabled=qat_enabled)
        vl = self.v_proj(hn, qat_enabled=qat_enabled)
        kr = _k_rope_torch(kl, self.k_norm_weight, inv_freq, pos, self.kv_heads, self.head_dim, self.rms_eps)
        v_h = vl.reshape(B, T, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        return kr, v_h

    def forward(
        self,
        h: torch.Tensor,
        inv_freq: torch.Tensor,
        pos: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_pos: torch.Tensor | None = None,
        past_valid: torch.Tensor | None = None,
        self_valid: torch.Tensor | None = None,
        qat_enabled: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """`pos` is `[B, T]` (or `[T]`) absolute RoPE positions of the rows of `h`.

        Ingest mode (`past_kv is None`): query at `q` attends valid keys with `q + 1 - W <= k_pos <= q`.
        Block mode: `past_kv` holds ingested context K/V with `past_pos`/`past_valid`; the sliding window is
        anchored at the last block row (`pos[:, -1]`), matching `Qwen4NaxDraft16`.
        `self_valid` `[B, T]` masks padded rows of `h` as keys. Rows with no visible key output 0 (no NaN).
        """
        B, T, _ = h.shape
        device = h.device
        xn = _rmsnorm_torch(h, self.input_layernorm_weight, self.rms_eps)
        if self.has_dyn_conv:  # branch 0 (no residual) feeds q/k/v; `dyn_a` is reused by branch 1 after o_proj
            dyn_a = self.attn_kp(xn, qat_enabled=qat_enabled)
            xn = _dyn_conv_torch(xn, dyn_a, self.attn_conv_base, 0, None, self.conv_group_size)
        ql = self.q_proj(xn, qat_enabled=qat_enabled)
        kl = self.k_proj(xn, qat_enabled=qat_enabled)
        vl = self.v_proj(xn, qat_enabled=qat_enabled)

        if pos.dim() == 1:
            pos = pos[None, :].expand(B, T)
        qr, kr = _qk_rope_torch(
            ql,
            kl,
            self.q_norm_weight,
            self.k_norm_weight,
            inv_freq,
            pos,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )
        v_h = vl.reshape(B, T, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)

        sv = self_valid if self_valid is not None else torch.ones(B, T, dtype=torch.bool, device=device)
        if past_kv is not None and past_kv[0].shape[2] > 0:
            k_all = torch.cat((past_kv[0], kr), dim=2)
            v_all = torch.cat((past_kv[1], v_h), dim=2)
            k_pos = torch.cat((past_pos, pos), dim=1)
            k_valid = torch.cat((past_valid, sv), dim=1)
        else:
            k_all, v_all = kr, v_h
            k_pos, k_valid = pos, sv

        # Keep KV cache only when running the context ingest phase (matches nax_draft16_forward_np)
        present_kv = (kr, v_h) if past_kv is None else (k_all, v_all)

        g_ratio = self.heads // self.kv_heads
        if g_ratio > 1:
            k_exp = k_all.repeat_interleave(g_ratio, dim=1)
            v_exp = v_all.repeat_interleave(g_ratio, dim=1)
        else:
            k_exp, v_exp = k_all, v_all

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(qr.float(), k_exp.float().transpose(-2, -1)) * scale  # [B, H, T, K_tot]

        q_pos = pos[:, :, None]  # [B, T, 1]
        allowed = (k_pos[:, None, :] <= q_pos) & k_valid[:, None, :]
        if self.sliding_window > 0:
            # block mode: window anchored at the last block row (nax_draft16_forward_np); ingest: per-row
            win_ref = pos[:, -1:, None] if past_kv is not None else q_pos
            allowed = allowed & (k_pos[:, None, :] >= (win_ref + 1 - self.sliding_window))
        any_key = allowed.any(dim=-1)  # [B, T]
        scores = scores.masked_fill(~allowed[:, None, :, :], -1.0e30)
        w_soft = torch.softmax(scores, dim=-1) * any_key[:, None, :, None].to(scores.dtype)
        ao = torch.matmul(w_soft, v_exp.float()).permute(0, 2, 1, 3).reshape(B, T, self.heads * self.head_dim)
        attn_bf = ao.to(torch.bfloat16)

        o_res = self.o_proj(attn_bf, qat_enabled=qat_enabled)
        if self.has_dyn_conv:
            h = _dyn_conv_torch(o_res, dyn_a, self.attn_conv_base, 1, h, self.conv_group_size)
        else:
            h = (h.float() + o_res.float()).to(torch.bfloat16)

        pn = _rmsnorm_torch(h, self.post_attention_layernorm_weight, self.rms_eps)
        if self.has_dyn_conv:
            dyn_m = self.mlp_kp(pn, qat_enabled=qat_enabled)
            pn = _dyn_conv_torch(pn, dyn_m, self.mlp_conv_base, 0, None, self.conv_group_size)
        g_bf = self.gate_proj(pn, qat_enabled=qat_enabled).float()
        u_bf = self.up_proj(pn, qat_enabled=qat_enabled).float()
        sg = (g_bf * torch.sigmoid(g_bf)).to(torch.bfloat16).float()
        sw = (sg * u_bf).to(torch.bfloat16)
        dn = self.down_proj(sw, qat_enabled=qat_enabled)
        if self.has_dyn_conv:
            h = _dyn_conv_torch(dn, dyn_m, self.mlp_conv_base, 1, h, self.conv_group_size)
        else:
            h = (h.float() + dn.float()).to(torch.bfloat16)
        return h, present_kv


class NaxDraft16TorchModel(nn.Module):
    """Differentiable WHT-INT4 QAT model paired with `NaxDraft16Spec` and `pack_nax_draft16_bundle`."""

    def __init__(self, spec: NaxDraft16Spec, *, sign_seed_base: int = DEFAULT_SIGN_SEED_BASE) -> None:
        super().__init__()
        self.spec = spec
        self.sign_seed_base = sign_seed_base

        def _seed(idx: int) -> int:
            return (sign_seed_base + idx * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF

        plan = nd16_seed_indices(spec)  # shared with `pack_nd16.pack_nax_draft16_bundle`
        self.fc = make_wht_int4_qat_linear(spec.fusion_in, spec.hidden, sign_seed=_seed(plan["fc"]))
        self.hidden_norm_weight = nn.Parameter(torch.ones(spec.hidden, dtype=torch.float32))

        layers: list[_DrafterLayer] = []
        for l in range(spec.layers):
            layers.append(
                _DrafterLayer(
                    spec,
                    _seed(plan[f"{l}.qkv"]),
                    _seed(plan[f"{l}.o"]),
                    _seed(plan[f"{l}.gu"]),
                    _seed(plan[f"{l}.down"]),
                    _seed(plan[f"{l}.attn_kp"]) if spec.has_dyn_conv else 0,
                    _seed(plan[f"{l}.mlp_kp"]) if spec.has_dyn_conv else 0,
                )
            )
        self.layers = nn.ModuleList(layers)

        self.norm_weight = nn.Parameter(torch.ones(spec.hidden, dtype=torch.float32))
        self.shortlist_head = make_wht_int4_qat_linear(spec.hidden, spec.shortlist_size, sign_seed=_seed(plan["head"]))

        half = spec.head_dim // 2
        inv_freq = (spec.rope_theta ** (-2.0 * np.arange(half, dtype=np.float32) / float(spec.head_dim))).astype(
            np.float32
        )
        self.register_buffer("inv_freq", torch.from_numpy(inv_freq))

    def _named_q4_modules(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = [("fc.weight", self.fc)]
        for l_idx, layer in enumerate(self.layers):
            p = f"layers.{l_idx}."
            out.extend(
                [
                    (p + "self_attn.q_proj.weight", layer.q_proj),
                    (p + "self_attn.k_proj.weight", layer.k_proj),
                    (p + "self_attn.v_proj.weight", layer.v_proj),
                    (p + "self_attn.o_proj.weight", layer.o_proj),
                    (p + "mlp.gate_proj.weight", layer.gate_proj),
                    (p + "mlp.up_proj.weight", layer.up_proj),
                    (p + "mlp.down_proj.weight", layer.down_proj),
                ]
            )
            if self.spec.has_dyn_conv:
                out.extend(
                    [
                        (p + "attention_conv.kernel_projection.weight", layer.attn_kp),
                        (p + "mlp_conv.kernel_projection.weight", layer.mlp_kp),
                    ]
                )
        out.append(("shortlist_head.weight", self.shortlist_head))
        return out

    def _named_vec_params(self) -> list[tuple[str, nn.Parameter]]:
        """Non-quantized (BF16 in the bundle) parameters keyed by their bundle tensor names."""
        out: list[tuple[str, nn.Parameter]] = [("hidden_norm.weight", self.hidden_norm_weight)]
        for l_idx, layer in enumerate(self.layers):
            p = f"layers.{l_idx}."
            out.extend(
                [
                    (p + "input_layernorm.weight", layer.input_layernorm_weight),
                    (p + "self_attn.q_norm.weight", layer.q_norm_weight),
                    (p + "self_attn.k_norm.weight", layer.k_norm_weight),
                    (p + "post_attention_layernorm.weight", layer.post_attention_layernorm_weight),
                ]
            )
            if self.spec.has_dyn_conv:
                out.extend(
                    [
                        (p + "attention_conv.base_kernel", layer.attn_conv_base),
                        (p + "mlp_conv.base_kernel", layer.mlp_conv_base),
                    ]
                )
        out.append(("norm.weight", self.norm_weight))
        return out

    @torch.no_grad()
    def import_raw(self, raw: dict[str, np.ndarray]) -> None:
        """Inverse of `export_for_pack` (weights / norms / conv bases only; LSQ scales are left untouched)."""
        for name, mod in self._named_q4_modules():
            w = torch.from_numpy(np.ascontiguousarray(raw[name], dtype=np.float32))
            if tuple(w.shape) != tuple(mod.weight.shape):
                raise ValueError(f"{name}: expected {tuple(mod.weight.shape)}, got {tuple(w.shape)}")
            mod.weight.copy_(w)
        for name, par in self._named_vec_params():
            w = torch.from_numpy(np.ascontiguousarray(raw[name], dtype=np.float32)).reshape(-1)
            if w.numel() != par.numel():
                raise ValueError(f"{name}: expected {par.numel()} elements, got {w.numel()}")
            par.copy_(w.reshape(par.shape))

    @torch.no_grad()
    def init_qat_scales(self) -> None:
        """Initialize LSQ scale parameters to `max(|fwht128(w * signs) / 128|) / 7` before enabling QAT."""
        for _, mod in self._named_q4_modules():
            w_rot = mod._fwht128_torch(mod.weight.float() * mod.signs) / 128.0
            s = w_rot.reshape(w_rot.shape[0], -1, 128).abs().amax(dim=-1, keepdim=True) / 7.0
            mod.scale.copy_(s.clamp(min=1e-4))

    def forward(
        self,
        taps_ctx: torch.Tensor | None,
        x0_block: torch.Tensor,
        *,
        ctx_valid: torch.Tensor | None = None,
        ctx_pos0: Any = None,
        block_pos0: Any = None,
        qat_enabled: bool = True,
    ) -> torch.Tensor:
        """Context tap ingest `[B, L_ctx, fusion_in]` + block `[B, blk, H]` -> `[B, blk, V_s]`.

        `ctx_valid` `[B, L_ctx]` bool (False = left-pad slot, masked everywhere); `ctx_pos0` (int or `[B]`) is the
        absolute position of context slot 0 (slot `j` has RoPE position `ctx_pos0 + j`; may be negative for padded
        slots); `block_pos0` (int or `[B]`) is the absolute position of block row 0 (the anchor).
        Defaults: unpadded, `ctx_pos0=0`, `block_pos0=L_ctx`.
        """
        dev = x0_block.device
        B = x0_block.shape[0]
        blk = x0_block.shape[1]

        def _as_b(v: Any, default: int) -> torch.Tensor:
            t = torch.as_tensor(default if v is None else v, device=dev, dtype=torch.long)
            return t.expand(B).clone() if t.dim() == 0 else t

        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        L_ctx = 0
        ctx_pos = ctx_ok = None
        if taps_ctx is not None and taps_ctx.shape[1] > 0:
            L_ctx = taps_ctx.shape[1]
            ctx_pos = _as_b(ctx_pos0, 0)[:, None] + torch.arange(L_ctx, device=dev, dtype=torch.long)[None, :]
            ctx_ok = (
                ctx_valid.to(dev).bool() if ctx_valid is not None else torch.ones(B, L_ctx, dtype=torch.bool, device=dev)
            )
            if self.spec.use_group_rms:
                f_hat = _group_rms_torch(taps_ctx, self.spec.fusion_chunks, self.spec.target_hidden, self.spec.rms_eps)
            else:
                f_hat = taps_ctx.to(torch.bfloat16)
            h_ctx = self.fc(f_hat, qat_enabled=qat_enabled)
            h_ctx = _rmsnorm_torch(h_ctx, self.hidden_norm_weight, self.spec.rms_eps)
            if self.spec.direct_kv_ingest:
                # DFlash2: hidden_norm(fc(taps)) -> every layer's K/V projection (no layer stack on the context).
                for layer in self.layers:
                    past_kvs.append(layer.ingest_kv(h_ctx, self.inv_freq, ctx_pos, qat_enabled=qat_enabled))
            else:
                for layer in self.layers:
                    h_ctx, kv = layer(
                        h_ctx, self.inv_freq, ctx_pos, past_kv=None, self_valid=ctx_ok, qat_enabled=qat_enabled
                    )
                    past_kvs.append(kv)

        blk_pos = _as_b(block_pos0, L_ctx)[:, None] + torch.arange(blk, device=dev, dtype=torch.long)[None, :]
        h = x0_block.to(torch.bfloat16)
        z = torch.zeros((B, self.spec.kv_heads, 0, self.spec.head_dim), dtype=torch.bfloat16, device=dev)
        for idx, layer in enumerate(self.layers):
            if past_kvs:
                past, pp, pv = past_kvs[idx], ctx_pos, ctx_ok
            else:
                past = (z, z)
                pp = torch.zeros(B, 0, dtype=torch.long, device=dev)
                pv = torch.zeros(B, 0, dtype=torch.bool, device=dev)
            h, _ = layer(h, self.inv_freq, blk_pos, past_kv=past, past_pos=pp, past_valid=pv, qat_enabled=qat_enabled)

        hn = _rmsnorm_torch(h, self.norm_weight, self.spec.rms_eps)
        return self.shortlist_head(hn, qat_enabled=qat_enabled).float()

    @torch.no_grad()
    def export_for_pack(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return `(raw_weights_f32, learned_scales_f32)` compatible with `pack_nax_draft16_bundle`."""
        raw: dict[str, np.ndarray] = {}
        scales: dict[str, np.ndarray] = {}
        for name, mod in self._named_q4_modules():
            raw[name] = mod.weight.detach().cpu().float().numpy()
            scales[name] = mod.scale.detach().cpu().float().squeeze(-1).numpy()

        for name, par in self._named_vec_params():
            raw[name] = par.detach().cpu().float().numpy()
        return raw, scales

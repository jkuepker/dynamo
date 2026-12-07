"""Distillation + WHT-INT4 QAT trainer for Qwen4 NAX-Draft-16 (`tap-dump` -> `.dynamo` v2, §4.6).

Loss per block position `d = 1..15` (`weight = gamma^{d-1}`, `gamma = 0.9`):
  L_d = KL(p_T^{top-K, renorm on shortlist} || q_theta) + lambda_acc * (1 - sum_v min(p_T(v), q_theta(v)))
with `lambda_acc = 0.5`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.common import dynamo_format as df  # noqa: E402
from tools.train.nax_draft16.model import NaxDraft16Spec  # noqa: E402
from tools.train.nax_draft16.pack_nd16 import (  # noqa: E402
    QWEN4_CHAT_SPECIALS,
    build_shortlist_lut,
    pack_nax_draft16_bundle,
)


@dataclass
class TrainConfig:
    total_steps: int = 100_000
    qat_start_frac: float = 0.75  # final 25% steps enable WHT-INT4 QAT (§4.5)
    gamma: float = 0.9
    lambda_acc: float = 0.5
    lr: float = 2.0e-4
    shortlist_size: int = 65536
    block_size: int = 16


@dataclass
class TapDumpShard:
    manifest: dict[str, Any]
    prompt_ids: np.ndarray   # I32 [N]
    top_ids: np.ndarray      # I32 [N, K]
    top_logits: np.ndarray   # F32 [N, K]
    f_t_u16: np.ndarray      # U16 [N, fusion_in] raw BF16 bit patterns

    @property
    def num_tokens(self) -> int:
        return int(self.prompt_ids.shape[0])

    @property
    def fusion_in(self) -> int:
        return int(self.f_t_u16.shape[1])

    @property
    def vocab(self) -> int:
        return int(self.manifest["vocab"])

    @property
    def hidden(self) -> int:
        return int(self.manifest["hidden"])

    @property
    def target_config_sha256(self) -> str:
        return str(self.manifest["target_config_sha256"]).lower()


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def _f16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return np.asarray(u16, dtype=np.uint16).view(np.float16).astype(np.float32)


def load_dynamo_embed_tokens(
    bundle_path: str | Path,
    *,
    token_ids: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Read ONLY `model.language_model.embed_tokens.weight` rows from a `.dynamo` v2 bundle (zero full-file load)."""
    p = Path(bundle_path)
    hdr = df.read_bundle_header(p)
    descs = df.read_tensor_table(p, hdr)
    emb_desc = None
    for d in descs:
        if d.name == "model.language_model.embed_tokens.weight":
            emb_desc = d
            break
    if emb_desc is None:
        raise KeyError(f"{p}: missing tensor 'model.language_model.embed_tokens.weight'")
    if len(emb_desc.shape) != 2:
        raise ValueError(f"{p}: expected 2D embed_tokens, got shape {emb_desc.shape}")

    vocab, hidden = int(emb_desc.shape[0]), int(emb_desc.shape[1])
    base = hdr.unwired_data_offset if (emb_desc.tensor_flags & df.TensorFlags.UNWIRED) else hdr.data_offset
    data_start = base + emb_desc.data_offset

    if emb_desc.quant_kind == int(df.QuantKind.NONE) and emb_desc.dtype == int(df.DTypeId.BF16):
        row_bytes = hidden * 2
        with open(p, "rb") as f:
            if token_ids is None:
                f.seek(data_start)
                raw = np.frombuffer(f.read(vocab * row_bytes), dtype=np.uint16).reshape(vocab, hidden)
                return _bf16_u16_to_f32(raw)
            ids = np.asarray(token_ids, dtype=np.int64)
            out = np.empty((len(ids), hidden), dtype=np.float32)
            for idx, tid in enumerate(ids.tolist()):
                if tid < 0 or tid >= vocab:
                    raise IndexError(f"token_id {tid} out of vocab range [0, {vocab})")
                f.seek(data_start + tid * row_bytes)
                row_u16 = np.frombuffer(f.read(row_bytes), dtype=np.uint16)
                out[idx] = _bf16_u16_to_f32(row_u16)
            return out

    if emb_desc.quant_kind == int(df.QuantKind.Fitq_Int8Row) and emb_desc.dtype == int(df.DTypeId.I8):
        aux_start = base + emb_desc.aux_offset
        with open(p, "rb") as f:
            f.seek(aux_start)
            scales = _f16_u16_to_f32(np.frombuffer(f.read(vocab * 2), dtype=np.uint16))
            if token_ids is None:
                f.seek(data_start)
                raw_i8 = np.frombuffer(f.read(vocab * hidden), dtype=np.int8).reshape(vocab, hidden)
                return raw_i8.astype(np.float32) * scales[:, None]
            ids = np.asarray(token_ids, dtype=np.int64)
            out = np.empty((len(ids), hidden), dtype=np.float32)
            for idx, tid in enumerate(ids.tolist()):
                if tid < 0 or tid >= vocab:
                    raise IndexError(f"token_id {tid} out of vocab range [0, {vocab})")
                f.seek(data_start + tid * hidden)
                row_i8 = np.frombuffer(f.read(hidden), dtype=np.int8)
                out[idx] = row_i8.astype(np.float32) * scales[tid]
            return out

    raise ValueError(
        f"{p}: unsupported embed_tokens format dtype={emb_desc.dtype}, quant_kind={emb_desc.quant_kind}"
    )


def load_tap_dumps(taps_dirs: Sequence[str | Path]) -> list[TapDumpShard]:
    """Load one or more `dynamo-bench --mode tap-dump` directories."""
    shards: list[TapDumpShard] = []
    for d_in in taps_dirs:
        d = Path(d_in)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "nax_draft16_taps_v1":
            raise ValueError(f"{d}: unsupported tap-dump format {manifest.get('format')!r}")
        n_tok = int(manifest["num_tokens"])
        top_k = int(manifest["top_k"])
        fusion_in = int(manifest["fusion_in"])
        files = manifest["files"]

        prompt_ids = np.fromfile(d / files["prompt_ids"], dtype=np.int32)
        top_ids = np.fromfile(d / files["top_ids"], dtype=np.int32).reshape(n_tok, top_k)
        top_logits = np.fromfile(d / files["top_logits"], dtype=np.float32).reshape(n_tok, top_k)
        f_t_u16 = np.fromfile(d / files["f_t"], dtype=np.uint16).reshape(n_tok, fusion_in)

        if prompt_ids.shape != (n_tok,):
            raise ValueError(f"{d}: prompt_ids shape {prompt_ids.shape} != ({n_tok},)")
        shards.append(TapDumpShard(manifest=manifest, prompt_ids=prompt_ids, top_ids=top_ids, top_logits=top_logits, f_t_u16=f_t_u16))
    if not shards:
        raise ValueError("at least one tap-dump directory is required")
    return shards


def nax_draft16_loss_np(
    teacher_probs: np.ndarray,
    student_logits: np.ndarray,
    *,
    gamma: float = 0.9,
    lambda_acc: float = 0.5,
) -> tuple[float, float, float]:
    """Exact NumPy implementation of the §4.6 NAX-Draft-16 distillation loss over `[B, D_pos, V_s]`.

    Returns `(total_loss, weighted_kl, weighted_mode_b_reject)`.
    """
    p = np.asarray(teacher_probs, dtype=np.float64)
    logits = np.asarray(student_logits, dtype=np.float64)
    if p.shape != logits.shape or p.ndim != 3:
        raise ValueError(f"shape mismatch: teacher={p.shape}, student={logits.shape} (expected 3D [B, D, V_s])")

    # Renormalize p along shortlist vocab safely
    p = np.maximum(p, 0.0)
    p_sum = np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-12)
    p = p / p_sum

    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(logits - mx), axis=-1, keepdims=True))
    log_q = logits - lse
    q = np.exp(log_q)

    # Safe KL: p * (log(p) - log(q)) where p > 0
    log_p = np.where(p > 0.0, np.log(np.maximum(p, 1e-30)), 0.0)
    kl_pos = np.sum(np.where(p > 0.0, p * (log_p - log_q), 0.0), axis=-1)  # [B, D]

    # Mode B acceptance overlap: sum_v min(p_v, q_v); reject loss = 1 - alpha
    alpha_pos = np.sum(np.minimum(p, q), axis=-1)
    rej_pos = 1.0 - alpha_pos

    d_len = p.shape[1]
    weights = np.array([gamma**d for d in range(d_len)], dtype=np.float64)
    weights /= np.sum(weights)

    w_kl = float(np.mean(kl_pos @ weights))
    w_rej = float(np.mean(rej_pos @ weights))
    total = w_kl + lambda_acc * w_rej
    return total, w_kl, w_rej


def build_distill_loss_torch(gamma: float = 0.9, lambda_acc: float = 0.5) -> Any:
    """Return a PyTorch callable implementing `nax_draft16_loss_np` with gradients w.r.t. `student_logits`."""
    import torch

    def _loss(teacher_probs: Any, student_logits: Any, valid_mask: Any | None = None) -> Any:
        p_raw = teacher_probs.float().clamp(min=0.0)
        row_mass = p_raw.sum(dim=-1, keepdim=True)
        p = p_raw / row_mass.clamp(min=1e-12)
        log_q = torch.log_softmax(student_logits.float(), dim=-1)
        q = log_q.exp()
        log_p = torch.where(p > 0.0, torch.log(p.clamp(min=1e-30)), torch.zeros_like(p))
        kl_pos = (p * (log_p - log_q)).sum(dim=-1)
        rej_pos = 1.0 - torch.minimum(p, q).sum(dim=-1)
        d_len = p.shape[1]
        w = torch.tensor([gamma**d for d in range(d_len)], device=p.device, dtype=torch.float32)
        if valid_mask is not None:
            wm = w[None, :] * valid_mask.float()
            wm = wm / wm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            return ((kl_pos + lambda_acc * rej_pos) * wm).sum(dim=-1).mean()
        w = w / w.sum()
        return ((kl_pos + lambda_acc * rej_pos) * w[None, :]).sum(dim=-1).mean()

    return _loss


def _select_device(pref: str) -> Any:
    import torch

    if pref == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(pref)


def train_from_taps(
    taps_dirs: Sequence[str | Path],
    target_bundle_path: str | Path,
    output_bundle_path: str | Path,
    *,
    layers: int = 4,
    hidden: int | None = None,
    heads: int = 16,
    kv_heads: int = 2,
    head_dim: int = 128,
    inter: int | None = None,
    block_size: int = 16,
    shortlist_size: int = 65536,
    sliding_window: int = 2048,
    rope_theta: float = 1.0e7,
    rms_eps: float = 1.0e-6,
    mask_token_id: int = 0,
    steps: int = 100,
    batch_size: int = 4,
    max_ctx: int = 128,
    lr: float = 2.0e-4,
    gamma: float = 0.9,
    lambda_acc: float = 0.5,
    qat_start_frac: float = 0.75,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train a `NaxDraft16TorchModel` from `tap-dump` fixtures with WHT-INT4 QAT and pack `.dynamo` v2."""
    import torch
    from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel

    shards = load_tap_dumps(taps_dirs)
    m0 = shards[0].manifest
    vocab = int(m0["vocab"])
    target_hidden = int(m0["hidden"])
    hc_count = int(m0["hc_count"])
    tap_layers = tuple(int(x) for x in m0["tap_layers"])
    pre_mixer = bool(m0["pre_mixer"])
    target_sha = str(m0["target_config_sha256"]).lower()

    for sh in shards[1:]:
        if sh.vocab != vocab or sh.hidden != target_hidden or sh.fusion_in != shards[0].fusion_in:
            raise ValueError("inconsistent manifest geometry across tap-dump shards")

    d_hidden = hidden if hidden is not None else target_hidden
    d_inter = inter if inter is not None else (5632 if d_hidden == 2048 else 2 * d_hidden)
    eff_shortlist = min(int(shortlist_size), vocab)

    spec = NaxDraft16Spec(
        layers=layers,
        hidden=d_hidden,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        inter=d_inter,
        block_size=block_size,
        shortlist_size=eff_shortlist,
        sliding_window=sliding_window,
        rope_theta=rope_theta,
        rms_eps=rms_eps,
        tap_layers=tap_layers,
        pre_mixer=pre_mixer,
        target_hidden=target_hidden,
        pre_mixer_streams=hc_count,
        mask_token_id=mask_token_id,
        target_config_sha256=target_sha,
    )

    counts = np.zeros(vocab, dtype=np.int64)
    for sh in shards:
        np.add.at(counts, sh.prompt_ids, 1)
        np.add.at(counts, sh.top_ids[:, 0], 4)
        if sh.top_ids.shape[1] > 1:
            np.add.at(counts, sh.top_ids[:, 1:].reshape(-1), 1)
    lut = build_shortlist_lut(counts, eff_shortlist)
    v2s = np.full(vocab, -1, dtype=np.int32)
    v2s[lut] = np.arange(eff_shortlist, dtype=np.int32)

    anchors: list[tuple[int, int]] = []
    for s_idx, sh in enumerate(shards):
        max_anchor = sh.num_tokens - (block_size - 1)
        for s in range(1, max_anchor + 1):
            if s + block_size - 1 <= sh.num_tokens:
                anchors.append((s_idx, s))
    if not anchors:
        raise ValueError(f"tap-dump shards too short for block_size={block_size}")

    needed_ids = np.unique(
        np.concatenate([sh.prompt_ids for sh in shards] + [np.array([mask_token_id], dtype=np.int32)])
    )
    emb_rows = load_dynamo_embed_tokens(target_bundle_path, token_ids=needed_ids)
    if emb_rows.shape[1] != d_hidden:
        raise ValueError(f"target embedding dim {emb_rows.shape[1]} != drafter hidden {d_hidden}")
    id_to_row = {int(tid): i for i, tid in enumerate(needed_ids.tolist())}
    mask_emb_np = emb_rows[id_to_row[int(mask_token_id)]]

    # Build sparse [batch, blk-1, Vs] dense targets only per batch using precomputed [N, K] probabilities
    shard_probs: list[tuple[np.ndarray, np.ndarray]] = []
    for sh in shards:
        lg = sh.top_logits.astype(np.float64)
        mx = np.max(lg, axis=-1, keepdims=True)
        ex = np.exp(lg - mx)
        pr = (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)
        sids = v2s[sh.top_ids]  # [N, K]
        shard_probs.append((sids, pr))

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    dev = _select_device(device)

    model = NaxDraft16TorchModel(spec).to(dev)
    loss_fn = build_distill_loss_torch(gamma=gamma, lambda_acc=lambda_acc)
    scale_params = [p for n, p in model.named_parameters() if n.endswith(".scale")]
    weight_params = [p for n, p in model.named_parameters() if not n.endswith(".scale")]
    opt = torch.optim.AdamW(
        [
            {"params": weight_params, "lr": lr, "weight_decay": 0.01},
            {"params": scale_params, "lr": lr * 0.01, "weight_decay": 0.0},
        ]
    )
    t_max = max(steps, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(s, t_max) / t_max)),
    )

    qat_step = int(math.floor(float(steps) * float(qat_start_frac)))
    qat_initialized = False

    def _sample_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B_cur = min(batch_size, len(anchors))
        picks = np_rng.integers(0, len(anchors), size=B_cur)
        ctx_len = min(max_ctx, max(anchors[i][1] for i in picks))
        ctx_len = max(ctx_len, 1)

        taps_np = np.zeros((B_cur, ctx_len, spec.fusion_in), dtype=np.float32)
        x0_np = np.zeros((B_cur, block_size, d_hidden), dtype=np.float32)
        x0_np[:, 1:, :] = mask_emb_np[None, None, :]
        tgt_np = np.zeros((B_cur, block_size - 1, eff_shortlist), dtype=np.float32)
        valid_np = np.zeros((B_cur, block_size - 1), dtype=np.float32)
        top1_sid = np.full((B_cur, block_size - 1), -1, dtype=np.int64)

        for bi, ai in enumerate(picks.tolist()):
            s_idx, s_pos = anchors[ai]
            sh = shards[s_idx]
            lo = max(0, s_pos - ctx_len)
            use = s_pos - lo
            taps_np[bi, ctx_len - use :] = _bf16_u16_to_f32(sh.f_t_u16[lo:s_pos])
            x0_np[bi, 0] = emb_rows[id_to_row[int(sh.prompt_ids[s_pos])]]

            sids, pr = shard_probs[s_idx]
            for d in range(block_size - 1):
                r_sids = sids[s_pos + d]
                r_pr = pr[s_pos + d]
                m = r_sids >= 0
                if np.any(m):
                    np.add.at(tgt_np[bi, d], r_sids[m], r_pr[m])
                    valid_np[bi, d] = 1.0
                    top1_sid[bi, d] = int(r_sids[0])

        return (
            torch.from_numpy(taps_np).to(dev),
            torch.from_numpy(x0_np).to(dev),
            torch.from_numpy(tgt_np).to(dev),
            torch.from_numpy(valid_np).to(dev),
            torch.from_numpy(top1_sid).to(dev),
        )

    init_loss: float | None = None
    final_loss = 0.0
    final_top1 = 0.0
    qat_steps_run = 0

    model.train()
    with torch.enable_grad():
        for step in range(steps):
            use_qat = step >= qat_step
            if use_qat and not qat_initialized:
                model.init_qat_scales()
                qat_initialized = True
            if use_qat:
                qat_steps_run += 1

            taps_b, x0_b, tgt_b, val_b, t1_b = _sample_batch()
            opt.zero_grad(set_to_none=True)
            logits = model(taps_b, x0_b, qat_enabled=use_qat)
            loss = loss_fn(tgt_b, logits[:, :-1, :], valid_mask=val_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for p in scale_params:
                    p.clamp_(min=1e-4)
            sched.step()

            lv = float(loss.detach().cpu().item())
            if init_loss is None:
                init_loss = lv
            final_loss = lv
            with torch.no_grad():
                pred = logits[:, :-1, :].argmax(dim=-1)
                mask = t1_b >= 0
                if mask.any():
                    final_top1 = float((pred[mask] == t1_b[mask]).float().mean().cpu().item())

    raw_weights, learned_scales = model.export_for_pack()
    Path(output_bundle_path).parent.mkdir(parents=True, exist_ok=True)
    hdr, _ = pack_nax_draft16_bundle(
        output_bundle_path,
        spec,
        raw_weights,
        lut,
        scales_override=learned_scales if qat_initialized else None,
    )
    return {
        "init_loss": float(init_loss or 0.0),
        "final_loss": final_loss,
        "final_top1": final_top1,
        "qat_steps": qat_steps_run,
        "steps": steps,
        "device": str(dev),
        "bundle_bytes": int(hdr.total_file_bytes),
        "shortlist_size": eff_shortlist,
        "target_config_sha256": target_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NAX-Draft-16 distillation + QAT trainer (§4.6)")
    ap.add_argument("--dry-run", action="store_true", help="Run a synthetic NumPy smoke pass on the loss contract")
    ap.add_argument("--taps-dir", action="append", default=[], help="Path(s) to tap-dump directories")
    ap.add_argument("--target-bundle", type=str, default="", help="Target .dynamo bundle (for embed_tokens.weight)")
    ap.add_argument("--out", type=str, default="", help="Output NAX-Draft-16 .dynamo path")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--shortlist", type=int, default=65536)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=0, help="0 => match target hidden")
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--inter", type=int, default=0, help="0 => 5632 if hidden==2048 else 2*hidden")
    ap.add_argument("--qat-start-frac", type=float, default=0.75)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.dry_run:
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((2, 15, 256))
        p = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        p /= np.sum(p, axis=-1, keepdims=True)
        tot, kl, rej = nax_draft16_loss_np(p, logits)
        print(f"dry-run identical dist: total={tot:.3e} kl={kl:.3e} rej={rej:.3e}")
        return
    if not args.taps_dir or not args.target_bundle or not args.out:
        raise SystemExit("Pass --dry-run or all of --taps-dir, --target-bundle, --out")
    metrics = train_from_taps(
        args.taps_dir,
        args.target_bundle,
        args.out,
        layers=args.layers,
        hidden=(args.hidden if args.hidden > 0 else None),
        heads=args.heads,
        kv_heads=args.kv_heads,
        inter=(args.inter if args.inter > 0 else None),
        shortlist_size=args.shortlist,
        steps=args.steps,
        batch_size=args.batch_size,
        max_ctx=args.max_ctx,
        lr=args.lr,
        qat_start_frac=args.qat_start_frac,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()

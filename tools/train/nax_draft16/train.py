"""Distillation + WHT-INT4 QAT trainer for Qwen4 NAX-Draft-16 (`tap-dump` -> `.dynamo` v2, §4.6).

Loss per block position `d = 1..15` (`weight = gamma^{d-1}`, `gamma = 0.9`):
  L_d = KL(p_T^{top-K, renorm on shortlist} || q_theta) + lambda_acc * (1 - sum_v min(p_T(v), q_theta(v)))
with `lambda_acc = 0.5`.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import struct
import sys
import time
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


def bf16_bits_to_f32_torch(bits_i16: Any) -> Any:
    """Exact on-device BF16 -> F32 widening of raw bit patterns held in an int16 tensor (`bits << 16` as float32)."""
    import torch

    return ((bits_i16.to(torch.int32) & 0xFFFF) << 16).view(torch.float32)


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
    file_size = p.stat().st_size

    ids: np.ndarray | None = None
    if token_ids is not None:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= vocab):
            bad = int(ids.min()) if int(ids.min()) < 0 else int(ids.max())
            raise IndexError(f"token_id {bad} out of vocab range [0, {vocab})")

    def _rows_memmap(dtype: Any, start: int) -> np.ndarray:
        """Read-only `[vocab, hidden]` memmap (only the gathered rows are paged in: safe on a 40+ GB bundle)."""
        itemsize = np.dtype(dtype).itemsize
        if start + vocab * hidden * itemsize > file_size:
            raise ValueError(f"{p}: embed_tokens payload exceeds file size (truncated bundle?)")
        return np.memmap(p, dtype=dtype, mode="r", offset=start, shape=(vocab, hidden))

    # BF16 (`quant_kind NONE`): the DynamoQ / BF16 "floor" layout of `qwen4-35b-a3b-dynamoq.dynamo`.
    if emb_desc.quant_kind == int(df.QuantKind.NONE) and emb_desc.dtype == int(df.DTypeId.BF16):
        mm = _rows_memmap(np.uint16, data_start)
        raw = np.asarray(mm if ids is None else mm[ids])
        return _bf16_u16_to_f32(raw)

    if emb_desc.quant_kind == int(df.QuantKind.NONE) and emb_desc.dtype == int(df.DTypeId.F32):
        mm = _rows_memmap(np.float32, data_start)
        return np.array(mm if ids is None else mm[ids], dtype=np.float32)

    # `Fitq_Int8Row`: per-row F16 scale in `aux`; payload is U8 biased by 128 (`fitq_to_dynamo` / `quantize_row_int8`:
    # `u8 = q + 128`) -- signed I8 payloads (no bias) are accepted too.
    if emb_desc.quant_kind == int(df.QuantKind.Fitq_Int8Row) and emb_desc.dtype in (
        int(df.DTypeId.U8),
        int(df.DTypeId.I8),
    ):
        aux_start = base + emb_desc.aux_offset
        if aux_start + vocab * 2 > file_size:
            raise ValueError(f"{p}: embed_tokens row scales exceed file size (truncated bundle?)")
        scales = _f16_u16_to_f32(np.asarray(np.memmap(p, dtype=np.uint16, mode="r", offset=aux_start, shape=(vocab,))))
        if emb_desc.dtype == int(df.DTypeId.U8):
            mm = _rows_memmap(np.uint8, data_start)
            q = np.asarray(mm if ids is None else mm[ids]).astype(np.int16) - 128
        else:
            mm = _rows_memmap(np.int8, data_start)
            q = np.asarray(mm if ids is None else mm[ids]).astype(np.int16)
        row_scales = scales if ids is None else scales[ids]
        return q.astype(np.float32) * row_scales[:, None]

    raise ValueError(
        f"{p}: unsupported embed_tokens format dtype={emb_desc.dtype}, quant_kind={emb_desc.quant_kind}"
    )


def extract_embed_npz(
    bundle_path: str | Path,
    taps_dirs: Sequence[str | Path],
    out_npz: str | Path,
    *,
    mask_token_id: int = 0,
) -> dict[str, int]:
    """Pull ONLY the embedding rows a tap corpus needs out of the (44 GB) target bundle into a small `.npz`.

    The `.npz` (`ids` int32 `[M]`, `rows_bf16` uint16 `[M, hidden]`) lets `train_from_taps(embed_npz=...)` train on a
    box that never sees the full bundle (e.g. spark2). Embedding values are BF16 (or int8*scale -> RNE BF16).
    """
    from tools.train.nax_draft16.qat import pack_bf16_np

    shards = load_tap_dumps(taps_dirs)
    ids = np.unique(np.concatenate([sh.prompt_ids for sh in shards] + [np.array([mask_token_id], dtype=np.int32)]))
    rows = load_dynamo_embed_tokens(bundle_path, token_ids=ids)
    u16 = np.frombuffer(pack_bf16_np(rows), dtype=np.uint16).reshape(rows.shape)
    out = Path(out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=ids.astype(np.int32), rows_bf16=u16)
    return {"rows": int(ids.shape[0]), "hidden": int(rows.shape[1])}


def load_embed_npz_rows(npz_path: str | Path, token_ids: np.ndarray) -> np.ndarray:
    """Return float32 `[len(token_ids), hidden]` rows (same order as `token_ids`) from an `extract_embed_npz` file."""
    z = np.load(Path(npz_path))
    ids = np.asarray(z["ids"], dtype=np.int64)
    rows = _bf16_u16_to_f32(np.asarray(z["rows_bf16"], dtype=np.uint16))
    pos = np.searchsorted(ids, np.asarray(token_ids, dtype=np.int64))
    pos = np.minimum(pos, len(ids) - 1)
    if not np.array_equal(ids[pos], np.asarray(token_ids, dtype=np.int64)):
        raise KeyError(f"{npz_path}: missing embedding rows for some token ids (re-extract from the same tap corpus)")
    return rows[pos]


def load_tap_dumps(taps_dirs: Sequence[str | Path]) -> list[TapDumpShard]:
    """Load one or more `dynamo-bench --mode tap-dump` directories."""
    shards: list[TapDumpShard] = []
    expanded: list[Path] = []
    for d_in in taps_dirs:
        d0 = Path(d_in)
        if (d0 / "manifest.json").exists():
            expanded.append(d0)
        else:  # batch tap-dump root: `<root>/shard_0000`, `<root>/shard_0001`, ...
            expanded.extend(sorted(p for p in d0.glob("shard_*") if (p / "manifest.json").exists()))
    for d in expanded:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "nax_draft16_taps_v1":
            raise ValueError(f"{d}: unsupported tap-dump format {manifest.get('format')!r}")
        n_tok = int(manifest["num_tokens"])
        top_k = int(manifest["top_k"])
        fusion_in = int(manifest["fusion_in"])
        files = manifest["files"]

        # Read-only memmaps: a 20K-50K prompt corpus must not be resident in RAM (OOM guard); only sampled rows page in.
        for key, itemsize, cols in (("top_ids", 4, top_k), ("top_logits", 4, top_k), ("f_t", 2, fusion_in)):
            want = n_tok * cols * itemsize
            got = (d / files[key]).stat().st_size
            if got < want:
                raise ValueError(f"{d}: {files[key]} is {got} B, manifest needs {want} B (truncated tap dump?)")
        prompt_ids = np.fromfile(d / files["prompt_ids"], dtype=np.int32, count=n_tok)
        top_ids = np.memmap(d / files["top_ids"], dtype=np.int32, mode="r", shape=(n_tok, top_k))
        top_logits = np.memmap(d / files["top_logits"], dtype=np.float32, mode="r", shape=(n_tok, top_k))
        f_t_u16 = np.memmap(d / files["f_t"], dtype=np.uint16, mode="r", shape=(n_tok, fusion_in))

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


def sparse_distill_terms_torch(
    top_sids: Any,
    top_probs: Any,
    student_logits: Any,
) -> tuple[Any, Any]:
    """Exact sparse equivalent of the dense `[B, D, V_s]` KL / acceptance terms. Never materializes `[B, D, V_s]` targets.

    `top_sids` int `[B, D, K]` shortlist indices (`< 0` == token outside the shortlist / padding, ignored),
    `top_probs` float `[B, D, K]` raw teacher probabilities, `student_logits` float `[B, D, V_s]`.
    Returns `(kl_pos, alpha_pos)`, each `[B, D]`, equal (<= 1e-5) to the dense loss' per-position
    `sum_v p (log p - log q)` and `sum_v min(p, q)` where the dense `p` is the scatter-add of the valid entries
    (duplicate shortlist indices accumulate), clamped >= 0 and renormalized by its row mass (all-zero row -> p = 0).
    Off-support `p_v = 0` contributes 0 to both sums (min(0, q) = 0, KL skips p = 0), so only `K` gathers are needed.
    """
    import torch

    sids = top_sids.long()
    ok = sids >= 0
    p_raw = torch.where(ok, top_probs.float().clamp(min=0.0), torch.zeros_like(top_probs, dtype=torch.float32))
    # Merge duplicate shortlist indices exactly like the dense scatter-add: each distinct index keeps its first slot.
    same = (sids[..., :, None] == sids[..., None, :]) & ok[..., :, None] & ok[..., None, :]  # [B, D, K, K]
    merged = (same.float() * p_raw[..., None, :]).sum(dim=-1)
    k = sids.shape[-1]
    earlier = torch.tril(torch.ones(k, k, dtype=torch.bool, device=sids.device), diagonal=-1)
    first = ok & ~(same & earlier).any(dim=-1)
    mass = (merged * first.float()).sum(dim=-1, keepdim=True)
    p = merged * first.float() / mass.clamp(min=1e-12)

    log_q = torch.log_softmax(student_logits.float(), dim=-1)
    lq = torch.gather(log_q, -1, sids.clamp(min=0))
    q = lq.exp()
    log_p = torch.where(p > 0.0, torch.log(p.clamp(min=1e-30)), torch.zeros_like(p))
    kl_pos = torch.where(p > 0.0, p * (log_p - lq), torch.zeros_like(p)).sum(dim=-1)
    alpha_pos = torch.minimum(p, q).sum(dim=-1)
    return kl_pos, alpha_pos


def _position_weights(d_len: int, gamma: float, device: Any, valid_mask: Any | None) -> Any:
    import torch

    w = torch.tensor([gamma**d for d in range(d_len)], device=device, dtype=torch.float32)
    if valid_mask is not None:
        wm = w[None, :] * valid_mask.float()
        return wm / wm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return (w / w.sum())[None, :]


def build_sparse_distill_loss_torch(gamma: float = 0.9, lambda_acc: float = 0.5) -> Any:
    """Sparse top-K twin of `build_distill_loss_torch`: `loss(top_sids, top_probs, student_logits, valid_mask=None)`."""

    def _loss(top_sids: Any, top_probs: Any, student_logits: Any, valid_mask: Any | None = None) -> Any:
        kl_pos, alpha_pos = sparse_distill_terms_torch(top_sids, top_probs, student_logits)
        wm = _position_weights(kl_pos.shape[1], gamma, kl_pos.device, valid_mask)
        return ((kl_pos + lambda_acc * (1.0 - alpha_pos)) * wm).sum(dim=-1).mean()

    return _loss


def dense_targets_from_sparse(top_sids: Any, top_probs: Any, vocab_s: int) -> Any:
    """Reference/test helper: scatter-add `[B, D, K]` entries into the dense `[B, D, V_s]` target (index < 0 dropped)."""
    import torch

    sids = top_sids.long()
    ok = sids >= 0
    pr = torch.where(ok, top_probs.float(), torch.zeros_like(top_probs, dtype=torch.float32))
    dense = torch.zeros((*sids.shape[:-1], vocab_s), dtype=torch.float32, device=sids.device)
    dense.scatter_add_(-1, sids.clamp(min=0), pr)
    return dense


def _select_device(pref: str) -> Any:
    import torch

    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(pref)


def _accumulate_token_counts(shards: Sequence[TapDumpShard], vocab: int, chunk_rows: int = 1 << 18) -> np.ndarray:
    """Shortlist-ranking token counts (prompt id x1, teacher top-1 x4, other top-K x1) without ever materializing a
    whole `[N, K]` memmap (OOM guard for multi-million-token corpora): rows are streamed in `chunk_rows` blocks."""
    counts = np.zeros(vocab, dtype=np.int64)

    def _add(ids: np.ndarray, weight: int) -> None:
        flat = np.asarray(ids).reshape(-1)
        if flat.size == 0:
            return
        if int(flat.min()) < 0 or int(flat.max()) >= vocab:
            raise ValueError(f"token id outside [0, {vocab}) in tap dump")
        counts[:] += weight * np.bincount(flat, minlength=vocab)

    for sh in shards:
        _add(sh.prompt_ids, 1)
        for lo in range(0, sh.num_tokens, chunk_rows):
            blk = np.asarray(sh.top_ids[lo : lo + chunk_rows])
            _add(blk[:, 0], 4)
            if blk.shape[1] > 1:
                _add(blk[:, 1:], 1)
    return counts


def train_from_taps(
    taps_dirs: Sequence[str | Path],
    target_bundle_path: str | Path | None,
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
    max_ctx: int = 512,
    lr: float = 2.0e-4,
    gamma: float = 0.9,
    lambda_acc: float = 0.5,
    qat_start_frac: float = 0.75,
    device: str = "auto",
    seed: int = 42,
    val_frac: float = 0.05,
    val_max_anchors: int = 256,
    eval_every: int = 0,
    log_every: int = 0,
    save_every: int = 0,
    ckpt_dir: str | Path | None = None,
    resume: str | Path | None = None,
    amp: bool = True,
    embed_npz: str | Path | None = None,
    init_ckpt: str | Path | None = None,
    compile: bool = False,
    warmup_steps: int = 0,
    head_lr_mult: float = 1.0,
) -> dict[str, Any]:
    """Train a `NaxDraft16TorchModel` from `tap-dump` fixtures with WHT-INT4 QAT and pack `.dynamo` v2.

    Targets stay sparse (`[B, 15, K]` shortlist ids + probs); the `[B, 15, V_s]` distribution is never built.
    `eval_every > 0` runs validation periodically (always once at the end when a validation split exists);
    `ckpt_dir` receives `ckpt_last.pt` (every `save_every` steps + end) and `ckpt_best.pt` (best val loss, or
    train loss without a validation split). `pack_nd16.py --ckpt` packs either file. CUDA runs use bf16 autocast.

    `init_ckpt` warm-starts from a `nax_draft16_ckpt_v1` file (e.g. `convert_dflash2.py --save-ckpt`): the checkpoint
    supplies the architecture / DFlash2 flags / shortlist LUT / mask token id (the `layers`/`hidden`/... arguments are
    ignored) and only `block_size` may differ (no weight depends on it), so a `block_size=8` init trains at 16.
    The optimizer / scheduler start fresh at step 0 (use `resume` to continue a run). `warmup_steps` adds a linear LR
    warmup before the cosine decay; `head_lr_mult != 1` gives `shortlist_head.weight` its own LR group (older
    checkpoints, saved with 2 param groups, resume only with `head_lr_mult == 1`). `compile` wraps the forward in
    `torch.compile` (falls back to eager on failure).
    """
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

    init_ck: dict[str, Any] | None = None
    if init_ckpt is not None:
        init_ck = torch.load(str(init_ckpt), map_location="cpu", weights_only=True)
        if init_ck.get("format") != "nax_draft16_ckpt_v1":
            raise ValueError(f"{init_ckpt}: not a nax_draft16 checkpoint (format={init_ck.get('format')!r})")
        sd = dict(init_ck["spec"])
        sd["tap_layers"] = tuple(int(x) for x in sd["tap_layers"])
        sd["block_size"] = int(block_size)  # no weight shape depends on the block size: 8 -> 16 extension is free
        if int(mask_token_id) != 0:
            sd["mask_token_id"] = int(mask_token_id)
        ck_sha = str(sd.get("target_config_sha256", "0" * 64)).lower()
        if ck_sha != target_sha:
            if set(ck_sha) <= {"0"}:  # un-paired checkpoint: adopt the tap corpus' target
                sd["target_config_sha256"] = target_sha
            else:
                raise ValueError(
                    f"{init_ckpt}: drafter was converted for target config sha256 {ck_sha} but the tap dump was "
                    f"produced by target {target_sha}"
                )
        spec = NaxDraft16Spec(**sd)
        if tuple(spec.tap_layers) != tap_layers:
            raise ValueError(f"{init_ckpt}: drafter taps {spec.tap_layers} != tap dump {tap_layers}")
        tap_only_dim = len(tap_layers) * target_hidden
        if spec.fusion_in != shards[0].fusion_in and not (
            not spec.pre_mixer and pre_mixer and spec.fusion_in == tap_only_dim and shards[0].fusion_in > tap_only_dim
        ):
            raise ValueError(
                f"{init_ckpt}: drafter taps {spec.tap_layers} / fusion_in {spec.fusion_in} != tap dump "
                f"{tap_layers} / {shards[0].fusion_in}"
            )
        if spec.target_hidden != target_hidden:
            raise ValueError(f"{init_ckpt}: target_hidden {spec.target_hidden} != tap dump hidden {target_hidden}")
        d_hidden = spec.hidden
        eff_shortlist = spec.shortlist_size
        mask_token_id = spec.mask_token_id
        ck_lut0 = np.asarray(init_ck["shortlist_lut"].cpu().numpy(), dtype=np.int64)
        if ck_lut0.shape != (eff_shortlist,) or int(ck_lut0.min()) < 0 or int(ck_lut0.max()) >= vocab:
            raise ValueError(f"{init_ckpt}: shortlist_lut invalid for shortlist={eff_shortlist} vocab={vocab}")
        lut = ck_lut0.astype(np.uint32)  # head rows are tied to this LUT: never re-derive it from the shards
    else:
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
        lut = build_shortlist_lut(_accumulate_token_counts(shards, vocab), eff_shortlist)
    v2s = np.full(vocab, -1, dtype=np.int32)
    v2s[lut] = np.arange(eff_shortlist, dtype=np.int32)

    # Anchors live in one int32 `[M, 2]` array (shard, position): a 50M-token corpus must not become 50M Python tuples.
    anchor_parts: list[np.ndarray] = []
    for s_idx, sh in enumerate(shards):
        max_anchor = sh.num_tokens - (block_size - 1)
        if max_anchor >= 1:
            pos_arr = np.arange(1, max_anchor + 1, dtype=np.int32)
            anchor_parts.append(np.stack((np.full(pos_arr.shape, s_idx, dtype=np.int32), pos_arr), axis=1))
    if not anchor_parts:
        raise ValueError(f"tap-dump shards too short for block_size={block_size}")
    anchors = np.concatenate(anchor_parts, axis=0)
    del anchor_parts

    def _as_picks(arr: np.ndarray) -> list[tuple[int, int]]:
        return [(int(a), int(b)) for a, b in arr.tolist()]

    # Hold out a validation split: whole shards (prompts) when there are many, random anchors otherwise.
    val_anchors = anchors[:0]
    n_val = int(round(len(anchors) * float(val_frac))) if val_frac > 0.0 else 0
    if n_val >= 1 and len(anchors) - n_val >= 1:
        split_rng = np.random.default_rng(seed + 1)
        if len(shards) >= 10:
            n_val_shards = max(1, int(round(len(shards) * float(val_frac))))
            val_shards = split_rng.permutation(len(shards))[:n_val_shards].astype(np.int64)
            is_val = np.isin(anchors[:, 0], val_shards)
            val_anchors = anchors[is_val]
            anchors = anchors[~is_val]
        else:
            order = split_rng.permutation(len(anchors))
            val_idx = np.sort(order[:n_val])
            keep = np.ones(len(anchors), dtype=bool)
            keep[val_idx] = False
            val_anchors = anchors[val_idx]
            anchors = anchors[keep]
        if len(anchors) == 0:  # degenerate (e.g. a single huge validation shard): train on everything, validate on the split
            anchors = val_anchors.copy()
        if len(val_anchors) > val_max_anchors:
            pick = split_rng.choice(len(val_anchors), size=val_max_anchors, replace=False)
            val_anchors = val_anchors[np.sort(pick)]

    needed_ids = np.unique(
        np.concatenate([sh.prompt_ids for sh in shards] + [np.array([mask_token_id], dtype=np.int32)])
    )
    if embed_npz is not None:
        emb_rows = load_embed_npz_rows(embed_npz, needed_ids)
    else:
        if target_bundle_path is None:
            raise ValueError("pass target_bundle_path or embed_npz")
        emb_rows = load_dynamo_embed_tokens(target_bundle_path, token_ids=needed_ids)
    if emb_rows.shape[1] != d_hidden:
        raise ValueError(f"target embedding dim {emb_rows.shape[1]} != drafter hidden {d_hidden}")
    id_to_row = {int(tid): i for i, tid in enumerate(needed_ids.tolist())}
    mask_emb_np = emb_rows[id_to_row[int(mask_token_id)]]

    def _sparse_rows(sh: TapDumpShard, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        """Teacher `[hi-lo, K]` shortlist ids (-1 == outside shortlist) + softmax-over-top-K probs (lazy, per batch)."""
        lg = np.asarray(sh.top_logits[lo:hi], dtype=np.float64)
        ex = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
        pr = (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)
        return v2s[np.asarray(sh.top_ids[lo:hi])], pr

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    dev = _select_device(device)
    use_amp = bool(amp) and dev.type == "cuda"

    def _autocast() -> Any:
        if use_amp:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    model = NaxDraft16TorchModel(spec).to(dev)
    loss_fn = build_sparse_distill_loss_torch(gamma=gamma, lambda_acc=lambda_acc)
    scale_params = [p for n, p in model.named_parameters() if n.endswith(".scale")]
    use_head_group = float(head_lr_mult) != 1.0
    head_params = (
        [p for n, p in model.named_parameters() if n.startswith("shortlist_head.") and not n.endswith(".scale")]
        if use_head_group
        else []
    )
    head_ids = {id(p) for p in head_params}
    weight_params = [
        p for n, p in model.named_parameters() if not n.endswith(".scale") and id(p) not in head_ids
    ]
    param_groups: list[dict[str, Any]] = [{"params": weight_params, "lr": lr, "weight_decay": 0.01}]
    if use_head_group:  # 3 groups only when requested; the default keeps the 2-group layout of older checkpoints
        param_groups.append({"params": head_params, "lr": lr * float(head_lr_mult), "weight_decay": 0.01})
    param_groups.append({"params": scale_params, "lr": lr * 0.01, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    t_max = max(steps, 1)
    warm = max(int(warmup_steps), 0)

    def _lr_lambda(s: int) -> float:
        """Linear warmup over `warm` steps, then cosine decay to 10% of the base LR (`warm == 0`: the original curve)."""
        if warm > 0 and s < warm:
            return float(s + 1) / float(warm)
        span = max(t_max - warm, 1)
        prog = min(max(s - warm, 0), span) / span
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    qat_step = int(math.floor(float(steps) * float(qat_start_frac)))
    qat_initialized = False

    compiled_model: Any = None
    if compile:
        try:
            compiled_model = torch.compile(model, dynamic=True)
        except Exception as exc:  # noqa: BLE001 - torch.compile availability varies by platform/build
            print(f"[train] torch.compile unavailable ({exc!r}); running eager", flush=True)

    def _fwd(*args: Any, **kwargs: Any) -> Any:
        """Forward through the compiled module when enabled (eager fallback on failure); `model` stays the raw module
        for `state_dict` / `init_qat_scales` / export (compiled state-dict keys carry an `_orig_mod.` prefix)."""
        nonlocal compiled_model
        if compiled_model is not None:
            try:
                return compiled_model(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                print(f"[train] torch.compile failed ({exc!r}); falling back to eager", flush=True)
                compiled_model = None
        return model(*args, **kwargs)

    if init_ck is not None:
        model.load_state_dict(init_ck["model"])
        qat_initialized = bool(init_ck.get("qat_initialized", False))

    def _make_batch(picks: Sequence[tuple[int, int]]) -> tuple[Any, Any, Any, Any, Any, dict[str, Any]]:
        """Return `(taps, x0, top_sids[B,15,K] i64, top_probs[B,15,K] f32, valid[B,15], pos_kw)` on `dev`.

        `pos_kw` = `{ctx_valid, ctx_pos0, block_pos0}` for `NaxDraft16TorchModel.forward`: left-pad slots are masked
        and every real tap / block row carries its true absolute position (live engine parity)."""
        B_cur = len(picks)
        ctx_len = max(min(max_ctx, max(a[1] for a in picks)), 1)
        k_top = shards[0].top_ids.shape[1]
        n_pos = block_size - 1

        # Taps ride to the device as raw BF16 bit patterns (int16, half the bytes of f32 and no host-side conversion);
        # `bits << 16` reinterpreted as float32 on the device is the exact BF16 -> F32 widening.
        taps_np = np.zeros((B_cur, ctx_len, spec.fusion_in), dtype=np.int16)
        x0_np = np.zeros((B_cur, block_size, d_hidden), dtype=np.float32)
        x0_np[:, 1:, :] = mask_emb_np[None, None, :]
        sid_np = np.full((B_cur, n_pos, k_top), -1, dtype=np.int64)
        pr_np = np.zeros((B_cur, n_pos, k_top), dtype=np.float32)
        valid_ctx_np = np.zeros((B_cur, ctx_len), dtype=bool)
        ctx_pos0_np = np.zeros(B_cur, dtype=np.int64)
        block_pos0_np = np.zeros(B_cur, dtype=np.int64)

        for bi, (s_idx, s_pos) in enumerate(picks):
            sh = shards[s_idx]
            lo = max(0, s_pos - ctx_len)
            pad = ctx_len - (s_pos - lo)
            taps_np[bi, pad:] = np.asarray(sh.f_t_u16[lo:s_pos, : spec.fusion_in]).view(np.int16)
            valid_ctx_np[bi, pad:] = True
            ctx_pos0_np[bi] = lo - pad
            block_pos0_np[bi] = s_pos
            x0_np[bi, 0] = emb_rows[id_to_row[int(sh.prompt_ids[s_pos])]]
            sids, pr = _sparse_rows(sh, s_pos, s_pos + n_pos)
            sid_np[bi] = sids
            pr_np[bi] = pr

        valid_np = (sid_np >= 0).any(axis=-1).astype(np.float32)
        taps_dev = bf16_bits_to_f32_torch(torch.from_numpy(taps_np).to(dev))
        return (
            taps_dev,
            torch.from_numpy(x0_np).to(dev),
            torch.from_numpy(sid_np).to(dev),
            torch.from_numpy(pr_np).to(dev),
            torch.from_numpy(valid_np).to(dev),
            {
                "ctx_valid": torch.from_numpy(valid_ctx_np).to(dev),
                "ctx_pos0": torch.from_numpy(ctx_pos0_np).to(dev),
                "block_pos0": torch.from_numpy(block_pos0_np).to(dev),
            },
        )

    out_off = int(spec.output_row_offset)
    if out_off < 0 or out_off + block_size - 1 > block_size:
        raise ValueError(f"invalid output_row_offset={out_off} for block_size={block_size}")

    def _draft_logits(logits: Any, n_pos: int) -> Any:
        return logits[:, out_off : out_off + n_pos, :]

    def _top1_hits(logits: Any, sid_b: Any) -> tuple[float, int]:
        t1 = sid_b[:, :, 0]
        mask = t1 >= 0
        n = int(mask.sum().item())
        if n == 0:
            return 0.0, 0
        pred = _draft_logits(logits, sid_b.shape[1]).argmax(dim=-1)
        return float((pred[mask] == t1[mask]).float().sum().item()), n

    def _evaluate(use_qat: bool) -> dict[str, float]:
        """Deterministic validation: loss, top-1 vs teacher argmax, mean/expected speculative acceptance."""
        tot_loss = 0.0
        hits = 0.0
        n_top = 0
        alpha_sum = 0.0
        n_alpha = 0
        acc_len_sum = 0.0
        n_seq = 0
        n_pos_eval = block_size - 1
        pos_hits = np.zeros(n_pos_eval, dtype=np.float64)
        pos_n = np.zeros(n_pos_eval, dtype=np.float64)
        greedy_acc_sum = 0.0
        bs = max(batch_size, 1)
        model.eval()
        with torch.no_grad():
            for i in range(0, len(val_anchors), bs):
                chunk = _as_picks(val_anchors[i : i + bs])
                taps_b, x0_b, sid_b, pr_b, val_b, pos_kw = _make_batch(chunk)
                with _autocast():
                    logits = _fwd(taps_b, x0_b, qat_enabled=use_qat, **pos_kw)
                logits = logits.float()
                # Per-position top-1 vs the teacher argmax; the greedy chain (E[acc]) stops at the first miss, and a
                # position whose teacher top-1 left the shortlist counts as a miss.
                logits_d = _draft_logits(logits, n_pos_eval)
                t1_b = sid_b[:, :, 0]
                ok_b = t1_b >= 0
                hit_b = (logits_d.argmax(dim=-1) == t1_b) & ok_b
                pos_hits += hit_b.float().sum(dim=0).cpu().numpy().astype(np.float64)
                pos_n += ok_b.float().sum(dim=0).cpu().numpy().astype(np.float64)
                greedy_acc_sum += float(torch.cumprod(hit_b.float(), dim=-1).sum().item())
                kl_pos, alpha_pos = sparse_distill_terms_torch(sid_b, pr_b, logits_d)
                wm = _position_weights(kl_pos.shape[1], gamma, kl_pos.device, val_b)
                per = ((kl_pos + lambda_acc * (1.0 - alpha_pos)) * wm).sum(dim=-1)
                tot_loss += float(per.sum().item())
                h, n = _top1_hits(logits, sid_b)
                hits += h
                n_top += n
                alpha_sum += float((alpha_pos * val_b).sum().item())
                n_alpha += int(val_b.sum().item())
                # Expected accepted draft tokens: sum_d prod_{j<=d} alpha_j (an invalid position ends the chain).
                acc_len_sum += float(torch.cumprod(alpha_pos * val_b, dim=-1).sum().item())
                n_seq += len(chunk)
        model.train()
        out = {
            "val_loss": tot_loss / max(n_seq, 1),
            "val_top1": hits / max(n_top, 1),
            "val_accept_rate": alpha_sum / max(n_alpha, 1),
            "val_expected_accept_len": acc_len_sum / max(n_seq, 1),
            "val_expected_accept_greedy": greedy_acc_sum / max(n_seq, 1),
            "val_anchors": float(n_seq),
        }
        for d in range(n_pos_eval):  # scalar keys only: `_save_ckpt` stores metrics as floats
            out[f"val_top1_d{d + 1}"] = float(pos_hits[d] / max(pos_n[d], 1.0))
        return out

    ckpt_path_dir = Path(ckpt_dir) if ckpt_dir is not None else None

    def _save_ckpt(name: str, step_done: int, metrics: Mapping[str, Any]) -> None:
        if ckpt_path_dir is None:
            return
        ckpt_path_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "nax_draft16_ckpt_v1",
            "spec": asdict(spec),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "shortlist_lut": torch.from_numpy(np.asarray(lut, dtype=np.int64)),
            "qat_initialized": bool(qat_initialized),
            "step": int(step_done),
            "best_score": float(best_score),
            "metrics": {k: float(v) for k, v in metrics.items()},
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
        }
        tmp = ckpt_path_dir / (name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(ckpt_path_dir / name)

    start_step = 0
    best_score = math.inf
    if resume is not None:
        ck = torch.load(str(resume), map_location="cpu", weights_only=True)
        if ck.get("format") != "nax_draft16_ckpt_v1":
            raise ValueError(f"{resume}: not a nax_draft16 checkpoint")
        ck_spec = ck.get("spec", {})
        for key in ("layers", "hidden", "heads", "kv_heads", "head_dim", "inter", "fusion_in", "shortlist_size",
                    "block_size", "sliding_window", "direct_kv_ingest", "use_group_rms", "has_dyn_conv",
                    "conv_group_size", "conv_kp_dim"):
            if key in ck_spec and getattr(spec, key, ck_spec[key]) != ck_spec[key]:
                raise ValueError(f"{resume}: spec.{key}={ck_spec[key]} != requested {getattr(spec, key)}")
        # The shortlist head rows are tied to the checkpoint's LUT; never re-derive it from (possibly changed) shards.
        ck_lut = np.asarray(ck["shortlist_lut"].cpu().numpy(), dtype=np.int64)
        if ck_lut.shape != (eff_shortlist,) or int(ck_lut.min()) < 0 or int(ck_lut.max()) >= vocab:
            raise ValueError(f"{resume}: shortlist_lut invalid for shortlist={eff_shortlist} vocab={vocab}")
        lut = ck_lut.astype(np.uint32)
        v2s = np.full(vocab, -1, dtype=np.int32)
        v2s[lut] = np.arange(eff_shortlist, dtype=np.int32)
        ck_best = ck.get("best_score")
        if ck_best is not None and math.isfinite(float(ck_best)):
            best_score = float(ck_best)
        if ckpt_path_dir is not None and (ckpt_path_dir / "ckpt_best.pt").exists():
            try:
                bk = torch.load(str(ckpt_path_dir / "ckpt_best.pt"), map_location="cpu", weights_only=True)
                cand_b = bk.get("best_score")
                if cand_b is None or not math.isfinite(float(cand_b)):
                    cand_b = bk.get("metrics", {}).get("val_loss", bk.get("metrics", {}).get("train_loss"))
                if cand_b is not None and math.isfinite(float(cand_b)):
                    best_score = min(best_score, float(cand_b))
            except Exception:
                pass
        model.load_state_dict(ck["model"])
        if len(ck["optimizer"]["param_groups"]) != len(opt.param_groups):
            raise ValueError(
                f"{resume}: checkpoint optimizer has {len(ck['optimizer']['param_groups'])} param groups but this run "
                f"builds {len(opt.param_groups)} (head_lr_mult != 1 adds a group): resume with the same --head-lr-mult"
            )
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        qat_initialized = bool(ck["qat_initialized"])
        start_step = int(ck["step"])

    init_loss: float | None = None
    final_loss = 0.0
    final_top1 = 0.0
    qat_steps_run = 0
    last_eval: dict[str, float] = {}
    history: list[dict[str, float]] = []

    model.train()
    t_train0 = time.time()
    with torch.enable_grad():
        for step in range(start_step, steps):
            use_qat = step >= qat_step
            if use_qat and not qat_initialized:
                model.init_qat_scales()
                qat_initialized = True
            if use_qat:
                qat_steps_run += 1

            n_pick = min(batch_size, len(anchors))
            picks = _as_picks(anchors[np_rng.integers(0, len(anchors), size=n_pick)])
            taps_b, x0_b, sid_b, pr_b, val_b, pos_kw = _make_batch(picks)
            opt.zero_grad(set_to_none=True)
            with _autocast():
                logits = _fwd(taps_b, x0_b, qat_enabled=use_qat, **pos_kw)
            logits = logits.float()
            loss = loss_fn(sid_b, pr_b, _draft_logits(logits, block_size - 1), valid_mask=val_b)  # float32 loss path (outside autocast)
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
                h, n = _top1_hits(logits.detach(), sid_b)
                if n > 0:
                    final_top1 = h / n

            done = step + 1
            if log_every > 0 and done % log_every == 0:
                el = time.time() - t_train0
                print(
                    f"[train] step={done}/{steps} loss={lv:.4f} top1={final_top1:.3f} qat={int(use_qat)} "
                    f"elapsed={el:.0f}s ({el / max(done - start_step, 1):.2f}s/step)",
                    flush=True,
                )
            do_eval = len(val_anchors) > 0 and ((eval_every > 0 and done % eval_every == 0) or done == steps)
            if do_eval:
                last_eval = _evaluate(use_qat)
                history.append({"step": float(done), **last_eval})
                pos_str = " ".join(f"{last_eval[f'val_top1_d{d + 1}']:.2f}" for d in range(block_size - 1))
                print(
                    f"[eval] step={done} val_loss={last_eval['val_loss']:.4f} val_top1={last_eval['val_top1']:.3f} "
                    f"accept_rate={last_eval['val_accept_rate']:.3f} exp_accept_len={last_eval['val_expected_accept_len']:.2f} "
                    f"E[acc]_greedy={last_eval['val_expected_accept_greedy']:.2f} top1_by_pos=[{pos_str}]",
                    flush=True,
                )
            at_save_point = (save_every > 0 and done % save_every == 0) or done == steps
            # "best": validation loss whenever validated; without a validation split, train loss at save points.
            if len(val_anchors) > 0:
                cand = last_eval["val_loss"] if do_eval else math.inf
            else:
                cand = lv if at_save_point else math.inf
            # The packed drafter is WHT-INT4: only a checkpoint whose weights/scales were trained under QAT may be
            # "best" (a pre-QAT FP checkpoint would pack with un-adapted weights). qat_start_frac == 1.0 => no QAT.
            qat_eligible = use_qat or qat_step >= steps
            if qat_eligible and cand < best_score:
                best_score = cand
                _save_ckpt("ckpt_best.pt", done, {"train_loss": lv, **last_eval})
            if at_save_point:
                _save_ckpt("ckpt_last.pt", done, {"train_loss": lv, **last_eval})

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
        "amp_bf16": use_amp,
        "bundle_bytes": int(hdr.total_file_bytes),
        "shortlist_size": eff_shortlist,
        "target_config_sha256": target_sha,
        "train_anchors": len(anchors),
        "val_anchors": len(val_anchors),
        "val": last_eval,
        "val_history": history,
        "ckpt_dir": str(ckpt_path_dir) if ckpt_path_dir is not None else "",
        "init_ckpt": str(init_ckpt) if init_ckpt is not None else "",
        "block_size": int(block_size),
        "compiled": compiled_model is not None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NAX-Draft-16 distillation + QAT trainer (§4.6)")
    ap.add_argument("--dry-run", action="store_true", help="Run a synthetic NumPy smoke pass on the loss contract")
    ap.add_argument("--taps-dir", action="append", default=[], help="Path(s) to tap-dump directories")
    ap.add_argument("--target-bundle", type=str, default="", help="Target .dynamo bundle (for embed_tokens.weight)")
    ap.add_argument("--out", type=str, default="", help="Output NAX-Draft-16 .dynamo path")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--shortlist", type=int, default=65536)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=0, help="0 => match target hidden")
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--inter", type=int, default=0, help="0 => 5632 if hidden==2048 else 2*hidden")
    ap.add_argument("--qat-start-frac", type=float, default=0.75)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.05, help="fraction of anchors (or shards, >=10) held out; 0 disables")
    ap.add_argument("--val-max-anchors", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=0, help="validate every N steps (always once at the end)")
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0, help="write ckpt_last.pt every N steps (and at the end)")
    ap.add_argument("--ckpt-dir", type=str, default="", help="dir for ckpt_best.pt / ckpt_last.pt (pack with pack_nd16.py --ckpt)")
    ap.add_argument("--resume", type=str, default="", help="resume model/optimizer/scheduler from a ckpt_*.pt")
    ap.add_argument("--amp-bf16", dest="amp", action="store_true", default=True,
                    help="CUDA bf16 autocast via torch.amp.autocast('cuda', dtype=torch.bfloat16) (default on; no-op off CUDA)")
    ap.add_argument("--no-amp", dest="amp", action="store_false", help="disable CUDA bf16 autocast")
    ap.add_argument("--compile", action="store_true", help="torch.compile the forward (eager fallback on failure)")
    ap.add_argument("--init-ckpt", type=str, default="",
                    help="warm-start from a convert_dflash2.py --save-ckpt checkpoint (architecture + LUT come from it)")
    ap.add_argument("--block-size", type=int, default=16, help="draft block size (an init ckpt trained at 8 may use 16)")
    ap.add_argument("--mask-token-id", type=int, default=0, help="mask token id (0 => the init ckpt's / unset)")
    ap.add_argument("--warmup-steps", type=int, default=0, help="linear LR warmup steps before the cosine decay")
    ap.add_argument("--head-lr-mult", type=float, default=1.0, help="LR multiplier for shortlist_head.weight (e.g. 3.0)")
    ap.add_argument("--embed-npz", type=str, default="", help="small embed-rows .npz (replaces --target-bundle for training)")
    ap.add_argument("--extract-embed-npz", type=str, default="", help="write the embed-rows .npz from --target-bundle and exit")
    args = ap.parse_args()
    if args.dry_run:
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((2, 15, 256))
        p = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        p /= np.sum(p, axis=-1, keepdims=True)
        tot, kl, rej = nax_draft16_loss_np(p, logits)
        print(f"dry-run identical dist: total={tot:.3e} kl={kl:.3e} rej={rej:.3e}")
        return
    if args.extract_embed_npz:
        if not args.taps_dir or not args.target_bundle:
            raise SystemExit("--extract-embed-npz needs --taps-dir and --target-bundle")
        print(json.dumps(extract_embed_npz(args.target_bundle, args.taps_dir, args.extract_embed_npz), sort_keys=True))
        return
    if not args.taps_dir or not (args.target_bundle or args.embed_npz) or not args.out:
        raise SystemExit("Pass --dry-run or --taps-dir, (--target-bundle | --embed-npz), --out")
    metrics = train_from_taps(
        args.taps_dir,
        (args.target_bundle or None),
        args.out,
        embed_npz=(args.embed_npz or None),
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
        val_frac=args.val_frac,
        val_max_anchors=args.val_max_anchors,
        eval_every=args.eval_every,
        log_every=args.log_every,
        save_every=args.save_every,
        ckpt_dir=(args.ckpt_dir or None),
        resume=(args.resume or None),
        amp=bool(args.amp),
        block_size=args.block_size,
        mask_token_id=args.mask_token_id,
        init_ckpt=(args.init_ckpt or None),
        compile=bool(args.compile),
        warmup_steps=args.warmup_steps,
        head_lr_mult=args.head_lr_mult,
    )
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()

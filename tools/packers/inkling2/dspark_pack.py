"""DSpark MTP7 offline packer: Markov head folding, RNN projection splitting, and Q4/NVFP4 draft sidecar.

Matches Thinking Machines' DSpark spec (`mtp.safetensors`, `config.json:mtp_config`):
- Pre-folds `markov_head.hidden_out` (`[H, rank]`, `[H]`) into `unembed[:V_real, :]` (`[V_real, H]`):
  - `markov_fold_w`: `[V_real, rank]` bf16 (row-major so top-64 candidate gathers are contiguous!)
  - `markov_fold_b`: `[V_real]` f32
- Splits `markov_head.rnn_proj` `[3*rank, 2*rank + 2*H]` into:
  - `rnn_w_sp` (`[3*rank, 2*rank]`) for the fast 7-step sequential loop
  - `rnn_w_h` (`[3*rank, H]`) & `rnn_w_f` (`[3*rank, H]`) pre-computed in parallel before step 0!
- Quantizes DSpark's 3 transformer layers (`q/k/v/o`, `k/v_ctx`, `mlp.{gate,up,down}_proj`) to
  Per-Row FP8 or NVFP4 `g16` + builds optional NVFP4 draft `lm_head` (`~414 MB` total read sidecar),
  preserving 100% target distribution fidelity under exact rejection sampling.
- Includes CPU reference Markov rollout comparing full-vocab vs Top-64 candidate evaluation &
  quantized-drafter top-1/top-64 agreement.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from tools.common.dtypes import (
    bf16_u16_to_f32,
    dequant_nvfp4,
    f32_to_bf16_u16,
    quantize_fp8_per_row,
    quantize_nvfp4,
)
from .quant_attn import Nvfp4LinearTensor, PerRowFp8Tensor


DSPARK_SOFTCAP: float = 30.0


@dataclass(frozen=True)
class FoldedMarkovHead:
    """Pre-folded `unembed @ hidden_out` weights & split RNN projections."""

    vocab: int
    rank: int
    fold_w_u16: np.ndarray     # [vocab, rank] uint16 bf16
    fold_bias_f32: np.ndarray  # [vocab] float32
    rnn_w_sp_f32: np.ndarray   # [3*rank, 2*rank] float32
    rnn_w_h_u16: np.ndarray    # [3*rank, hidden] uint16 bf16
    rnn_w_f_u16: np.ndarray    # [3*rank, hidden] uint16 bf16
    rnn_bias_f32: np.ndarray   # [3*rank] float32


@dataclass(frozen=True)
class QuantizedDSparkBundle:
    """Offline quantized DSpark weight bundle (`fp8` or `nvfp4` draft sidecar)."""

    mode: str  # "bf16", "fp8", or "nvfp4"
    tensors: dict[str, object]
    draft_head: Nvfp4LinearTensor | PerRowFp8Tensor | None
    folded_head: FoldedMarkovHead


def fold_markov_head(
    unembed_bf16_u16: np.ndarray,
    hidden_out_weight_u16: np.ndarray,
    hidden_out_bias_u16: np.ndarray,
    rnn_proj_weight_u16: np.ndarray,
    rnn_proj_bias_u16: np.ndarray,
    unpadded_vocab: int | None = None,
    chunk_rows: int = 8192,
) -> FoldedMarkovHead:
    """Pre-fold `unembed[:V_real]` with `markov_head.hidden_out` in chunked f32 (low host RAM)."""
    u_u16 = np.asarray(unembed_bf16_u16, dtype=np.uint16)
    ho_w = bf16_u16_to_f32(hidden_out_weight_u16)
    ho_b = bf16_u16_to_f32(hidden_out_bias_u16)
    rnn_w = bf16_u16_to_f32(rnn_proj_weight_u16)
    rnn_b = bf16_u16_to_f32(rnn_proj_bias_u16)

    v_all, h = u_u16.shape
    v_real = v_all if unpadded_vocab is None else int(unpadded_vocab)
    if v_real <= 0 or v_real > v_all:
        raise ValueError(f"Invalid unpadded_vocab={v_real} for unembed {u_u16.shape}")
    if ho_w.shape[0] != h or ho_b.shape != (h,):
        raise ValueError(f"hidden_out shape mismatch: w={ho_w.shape}, b={ho_b.shape}, H={h}")
    rank = ho_w.shape[1]
    if rnn_w.shape != (3 * rank, 2 * rank + 2 * h) or rnn_b.shape != (3 * rank,):
        raise ValueError(f"rnn_proj shape mismatch: w={rnn_w.shape}, b={rnn_b.shape}")

    fold_w_u16 = np.empty((v_real, rank), dtype=np.uint16)
    fold_bias_f32 = np.empty(v_real, dtype=np.float32)

    for r0 in range(0, v_real, chunk_rows):
        r1 = min(v_real, r0 + chunk_rows)
        u_blk = bf16_u16_to_f32(u_u16[r0:r1])
        fw_blk = (u_blk @ ho_w).astype(np.float32)
        fb_blk = (u_blk @ ho_b).astype(np.float32)
        fold_w_u16[r0:r1] = f32_to_bf16_u16(fw_blk)
        fold_bias_f32[r0:r1] = fb_blk

    w_sp = np.ascontiguousarray(rnn_w[:, : 2 * rank])
    w_h = f32_to_bf16_u16(rnn_w[:, 2 * rank : 2 * rank + h])
    w_f = f32_to_bf16_u16(rnn_w[:, 2 * rank + h : 2 * rank + 2 * h])

    return FoldedMarkovHead(
        vocab=v_real,
        rank=rank,
        fold_w_u16=fold_w_u16,
        fold_bias_f32=fold_bias_f32,
        rnn_w_sp_f32=w_sp,
        rnn_w_h_u16=w_h,
        rnn_w_f_u16=w_f,
        rnn_bias_f32=rnn_b.astype(np.float32),
    )


def pack_dspark_quantized(
    mtp_tensors_u16: dict[str, np.ndarray],
    unembed_bf16_u16: np.ndarray,
    unpadded_vocab: int | None = None,
    mode: str = "nvfp4",
    quantize_draft_head: bool = True,
    fouroversix_mae: bool = True,
) -> QuantizedDSparkBundle:
    """Pack DSpark transformer + folded Markov head + optional quantized draft `lm_head`."""
    if mode not in ("bf16", "fp8", "nvfp4"):
        raise ValueError(f"Unsupported DSpark quant mode '{mode}'")

    folded = fold_markov_head(
        unembed_bf16_u16,
        mtp_tensors_u16["markov_head.hidden_out.weight"],
        mtp_tensors_u16["markov_head.hidden_out.bias"],
        mtp_tensors_u16["markov_head.rnn_proj.weight"],
        mtp_tensors_u16["markov_head.rnn_proj.bias"],
        unpadded_vocab=unpadded_vocab,
    )

    quant_tensors: dict[str, object] = {}
    layer_suffixes = (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.k_proj_ctx.weight",
        "self_attn.v_proj_ctx.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    )
    for k, arr_u16 in mtp_tensors_u16.items():
        if mode != "bf16" and any(k.endswith(s) for s in layer_suffixes):
            wf = bf16_u16_to_f32(arr_u16)
            if mode == "fp8":
                c, sc = quantize_fp8_per_row(wf)
                quant_tensors[k] = PerRowFp8Tensor(codes=c, scales=sc)
            else:
                p, bs, gs = quantize_nvfp4(wf, fouroversix_mae=fouroversix_mae)
                quant_tensors[k] = Nvfp4LinearTensor(packed=p, block_scales=bs, global_scale=float(gs))
        else:
            quant_tensors[k] = np.ascontiguousarray(arr_u16)

    draft_head: Nvfp4LinearTensor | PerRowFp8Tensor | None = None
    if quantize_draft_head and mode != "bf16":
        u_real = np.asarray(unembed_bf16_u16[: folded.vocab], dtype=np.uint16)
        u_f32 = bf16_u16_to_f32(u_real)
        if mode == "fp8":
            c, sc = quantize_fp8_per_row(u_f32)
            draft_head = PerRowFp8Tensor(codes=c, scales=sc)
        else:
            p, bs, gs = quantize_nvfp4(u_f32, fouroversix_mae=fouroversix_mae)
            draft_head = Nvfp4LinearTensor(packed=p, block_scales=bs, global_scale=float(gs))

    return QuantizedDSparkBundle(
        mode=mode,
        tensors=quant_tensors,
        draft_head=draft_head,
        folded_head=folded,
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softcap_logits(logits: np.ndarray, cap: float = DSPARK_SOFTCAP) -> np.ndarray:
    """Apply `cap * tanh(logits / cap)` cleanly in float32."""
    if cap <= 0.0:
        return logits.astype(np.float32)
    return (np.float32(cap) * np.tanh(logits.astype(np.float32) / np.float32(cap))).astype(np.float32)


def markov_rollout_reference(
    anchor_tok: int,
    h_block_f32: np.ndarray,
    f_rnn_f32: np.ndarray,
    unembed_f32: np.ndarray,
    markov_w1_u16: np.ndarray,
    folded: FoldedMarkovHead,
    top_cand: int | None = None,
    softcap: float = DSPARK_SOFTCAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference CPU execution of the 7-step DSpark Markov RNN head.

    When `top_cand` is given (e.g. `64`), evaluates `markov_fold` ONLY on the `top_cand`
    highest `base_logits` indices per step instead of the full `[V_real, rank]` table!
    Returns `(draft_tokens [steps], confidences [steps])`.
    """
    steps = h_block_f32.shape[0]
    rank = folded.rank
    w1_f = bf16_u16_to_f32(markov_w1_u16[: folded.vocab])
    fold_w_f = bf16_u16_to_f32(folded.fold_w_u16)
    w_h_f = bf16_u16_to_f32(folded.rnn_w_h_u16)
    w_f_f = bf16_u16_to_f32(folded.rnn_w_f_u16)

    base_logits = (h_block_f32.astype(np.float32) @ unembed_f32[: folded.vocab].T).astype(np.float32)
    ctx_f = (w_f_f @ f_rnn_f32.astype(np.float32)) + folded.rnn_bias_f32
    ctx_all = (h_block_f32.astype(np.float32) @ w_h_f.T) + ctx_f[None, :]

    state = np.zeros(rank, dtype=np.float32)
    prev = int(anchor_tok)
    tokens = np.empty(steps, dtype=np.int32)
    confs = np.empty(steps, dtype=np.float32)

    for i in range(steps):
        sp = np.concatenate([state, w1_f[prev]])
        p = folded.rnn_w_sp_f32 @ sp + ctx_all[i]
        keep = _sigmoid(p[:rank])
        cand = np.tanh(p[rank : 2 * rank])
        state = (keep * state + (1.0 - keep) * cand).astype(np.float32)
        latent = np.tanh(p[2 * rank : 3 * rank]).astype(np.float32)

        row_base = base_logits[i]
        if top_cand is not None and top_cand < folded.vocab:
            idx = np.argpartition(row_base, -top_cand)[-top_cand:]
            bias = (fold_w_f[idx] @ latent) + folded.fold_bias_f32[idx]
            cand_logits = softcap_logits(row_base[idx] + bias, cap=softcap)
            best_local = int(np.argmax(cand_logits))
            prev = int(idx[best_local])
            # Confidence via full-base softcap approximation or candidate softmax:
            full_logits_sub = cand_logits - np.max(cand_logits)
            exp_s = np.exp(full_logits_sub)
            confs[i] = np.float32(exp_s[best_local] / np.sum(exp_s))
        else:
            bias = (fold_w_f @ latent) + folded.fold_bias_f32
            logits = softcap_logits(row_base + bias, cap=softcap)
            prev = int(np.argmax(logits))
            shifted = logits - logits[prev]
            exp_s = np.exp(shifted)
            confs[i] = np.float32(1.0 / np.sum(exp_s))
        tokens[i] = prev

    return tokens, confs


def eval_draft_head_agreement(
    h_samples_f32: np.ndarray,
    unembed_bf16_u16: np.ndarray,
    draft_head: Nvfp4LinearTensor,
    top_k: int = 64,
) -> tuple[float, float]:
    """Compare NVFP4 draft `lm_head` vs BF16 `unembed` on hidden states: returns `(top1_match, bf16_top1_in_topk)`."""
    w_ref = bf16_u16_to_f32(unembed_bf16_u16)
    w_q = dequant_nvfp4(draft_head.packed, draft_head.block_scales, draft_head.global_scale)
    ref_logits = h_samples_f32 @ w_ref.T
    q_logits = h_samples_f32 @ w_q.T
    ref_top1 = np.argmax(ref_logits, axis=1)
    q_top1 = np.argmax(q_logits, axis=1)
    q_topk = np.argpartition(q_logits, -top_k, axis=1)[:, -top_k:]
    top1_agree = float(np.mean(ref_top1 == q_top1))
    in_topk = float(np.mean([r in row for r, row in zip(ref_top1, q_topk)]))
    return top1_agree, in_topk

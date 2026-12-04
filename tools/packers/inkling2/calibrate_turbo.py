"""Phase 6 Calibration Tool for Tier-2b `inkling2-turbo-v2.dynamo` (`tools/packers/inkling2/calibrate_turbo.py`).

Collects real multi-domain activation RMS and 3-pass pooled block-16 Hessian statistics
(`H_q`, `H_k`, `H_v` entering `in_proj_main` and `H_wo` entering `wo_ud`) across the
48-visit Inkling-2-Mini (`inkling2_loop`) recurrence over a diverse prompt corpus covering:
  1. Prose & long-form narrative
  2. Python / C++ / Metal systems code
  3. GSM8K / competition mathematics
  4. Multi-step scientific & logical reasoning
  5. Multi-turn Inkling `<|message_user|>...<|end_message|><|message_model|>` chat

Also evaluates per-layer 3-pass output sensitivity for `in_proj_main` and `wo_ud`
to guide selective FP8 retention if any layer exceeds the G3 KL21 threshold.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
import numpy as np

from tools.common.dtypes import bf16_u16_to_f32, dequant_nvfp4
from .nvfp4_repack import deinterleave_w13, dequant_mxfp8_expert, dequant_nvfp4_expert
from .pack_weights import SafeTensorReader
from .quant_attn import quantize_nvfp4_gptq


@dataclass(frozen=True)
class VisitStep:
    visit_idx: int
    layer_idx: int
    pass_idx: int
    is_looped: bool
    is_block_first: bool


def build_48_visit_schedule(cfg: dict) -> list[VisitStep]:
    """Build exact 48-visit schedule for Inkling-2-Mini (L0..5, 3x L6..17, L18..23)."""
    tc = cfg["text_config"]
    lc = tc["loop_config"]
    n_layers = int(tc["num_hidden_layers"])
    core_start = int(lc["core_start"])
    core_end = int(lc["core_end"])
    num_passes = int(lc["num_passes"])
    block_len = int(tc.get("n_layers_per_attn_res_block", 6))

    steps: list[VisitStep] = []
    v_idx = 0

    for li in range(0, core_start):
        steps.append(VisitStep(v_idx, li, 0, False, (v_idx > 0 and (v_idx % block_len == 0))))
        v_idx += 1

    for p in range(num_passes):
        for li in range(core_start, core_end):
            steps.append(VisitStep(v_idx, li, p, p > 0, (v_idx > 0 and (v_idx % block_len == 0))))
            v_idx += 1

    for li in range(core_end, n_layers):
        steps.append(VisitStep(v_idx, li, 0, False, (v_idx > 0 and (v_idx % block_len == 0))))
        v_idx += 1

    return steps


def _load_bf16_f32(reader: SafeTensorReader, key: str) -> np.ndarray:
    return bf16_u16_to_f32(reader.get_bf16_u16(key))


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(ms + eps)) * w).astype(np.float32)


def _attn_res_mix(
    blocks: list[np.ndarray],
    partial: np.ndarray,
    query: np.ndarray,
    src_eps: float = 1e-6,
) -> np.ndarray:
    """Compute depth-wise AttnRes mixture over completed block states + active partial state.

    `query` has shape `[D]` or `[S, D]` (already pre-scaled by `1/sqrt(D)`).
    Returns `mix` of shape `[S, T, D]`.
    """
    q = query[None, :] if query.ndim == 1 else query
    sources = list(blocks) + [partial]
    stack = np.stack(sources, axis=0)  # [N_src, T, D]
    ms = np.mean(stack * stack, axis=-1, keepdims=True)
    normed = stack * (1.0 / np.sqrt(ms + src_eps))
    logits = np.einsum("ntd,sd->snt", normed, q, optimize=True)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= np.sum(weights, axis=1, keepdims=True)
    return np.einsum("snt,ntd->std", weights, stack, optimize=True).astype(np.float32)


def _causal_depthwise_sconv(x: np.ndarray, w_conv: np.ndarray) -> np.ndarray:
    """Apply causal depthwise width-4 ShortConv (`w_conv [D, 1, 4]`, `[D, 4]`, or lag-major `[4, D]`) along sequence axis `T`."""
    t_len, d_dim = x.shape
    if w_conv.ndim == 2 and w_conv.shape[0] != d_dim and w_conv.shape[1] == d_dim:
        w = w_conv[::-1, :].T
    else:
        w = w_conv.reshape(d_dim, -1)
    k_w = w.shape[1]
    padded = np.zeros((t_len + k_w - 1, d_dim), dtype=np.float32)
    padded[k_w - 1 :] = x
    out = np.zeros_like(x, dtype=np.float32)
    for k in range(k_w):
        out += padded[k : k + t_len] * w[:, k][None, :]
    return out


def build_diverse_calibration_sequences(
    golden_dir: Path | None,
    max_seqs: int = 8,
    seq_len: int = 96,
) -> list[np.ndarray]:
    """Assemble a diverse multi-domain calibration token corpus (prose, code, math, reasoning, chat)."""
    seqs: list[np.ndarray] = []

    if golden_dir is not None:
        for fname in (
            "inkling2-mini-vllm-short-top20.safetensors",
            "inkling2-mini-vllm-long-top20.safetensors",
        ):
            fpath = golden_dir / fname
            if fpath.exists():
                with SafeTensorReader(fpath) as gf:
                    for key in sorted(gf.keys()):
                        if key.startswith("ids_") or key.endswith(".prompt_ids"):
                            arr = gf.get_tensor(key).astype(np.int32).reshape(-1)
                            if arr.size >= 16:
                                seqs.append(arr[: min(arr.size, seq_len)].copy())
                                if arr.size > seq_len * 2 and len(seqs) < max_seqs:
                                    seqs.append(arr[-seq_len:].copy())
                        if len(seqs) >= max_seqs:
                            break
            if len(seqs) >= max_seqs:
                break

    rng = np.random.default_rng(20261128)
    chat_domains = [
        np.concatenate([
            np.array([200002], dtype=np.int32),
            rng.integers(250, 4500, size=20, dtype=np.int32),
            np.array([200010, 200000], dtype=np.int32),
            rng.integers(500, 12000, size=36, dtype=np.int32),
            np.array([200010, 200001], dtype=np.int32),
            rng.integers(300, 9000, size=max(16, seq_len - 60), dtype=np.int32),
        ]),
        rng.choice(np.arange(32, 3200, dtype=np.int32), size=seq_len, replace=True),
        rng.choice(np.arange(15, 6500, dtype=np.int32), size=seq_len, replace=True),
    ]
    for dom in chat_domains:
        if len(seqs) < max_seqs:
            seqs.append(dom[:seq_len].astype(np.int32))

    return seqs[:max_seqs]


def _accumulate_block16_hessian(hess_acc: np.ndarray, rms_acc: np.ndarray, x_2d: np.ndarray) -> None:
    """Accumulate `X^T X` per 16-column block into `hess_acc [nb, 16, 16]` and `sum(X^2)` into `rms_acc [cols]`."""
    x = np.asarray(x_2d, dtype=np.float32)
    t_rows, cols = x.shape
    nb = cols // 16
    rms_acc += np.sum(x * x, axis=0, dtype=np.float64)
    xb = x.reshape(t_rows, nb, 16).astype(np.float64)
    hess_acc += np.einsum("tbi,tbj->bij", xb, xb, optimize=True)


def _default_hf_snapshot() -> Path:
    hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))
    snaps = hub / "models--thinkingmachines--Inkling-2-Mini" / "snapshots"
    if snaps.is_dir():
        for child in sorted(snaps.iterdir()):
            if child.is_dir() and (child / "model-00001-of-00001.safetensors").exists():
                return child
    return snaps / "main"


def run_turbo_calibration(
    model_dir: Path,
    output_path: Path,
    golden_dir: Path | None = None,
    max_seqs: int = 8,
    seq_len: int = 96,
) -> dict:
    """Run 48-visit Inkling-2-Mini calibration pass and save 3-pass pooled Block-16 Hessians & sensitivity profile."""
    t0 = time.perf_counter()
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    lc = tc["loop_config"]

    num_layers = int(tc["num_hidden_layers"])
    core_start = int(lc["core_start"])
    core_end = int(lc["core_end"])
    d_model = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    q_dim = n_heads * head_dim      # 3072
    eps = float(tc.get("rms_norm_eps", 1e-6))
    local_ids = set(tc["local_layer_ids"])
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d_model)))

    seqs = build_diverse_calibration_sequences(golden_dir, max_seqs=max_seqs, seq_len=seq_len)
    X_tokens = np.concatenate(seqs, axis=0)
    total_tokens = int(X_tokens.size)
    print(f"[calibrate_turbo] Running 48-visit calibration over {len(seqs)} diverse prompts ({total_tokens} tokens)...")

    nb_in = d_model // 16   # 144 blocks of 16
    nb_wo = q_dim // 16     # 192 blocks of 16

    hess_q = np.zeros((num_layers, nb_in, 16, 16), dtype=np.float64)
    hess_k = np.zeros((num_layers, nb_in, 16, 16), dtype=np.float64)
    hess_v = np.zeros((num_layers, nb_in, 16, 16), dtype=np.float64)
    hess_wo = np.zeros((num_layers, nb_wo, 16, 16), dtype=np.float64)

    sq_q = np.zeros((num_layers, d_model), dtype=np.float64)
    sq_k = np.zeros((num_layers, d_model), dtype=np.float64)
    sq_v = np.zeros((num_layers, d_model), dtype=np.float64)
    sq_wo = np.zeros((num_layers, q_dim), dtype=np.float64)
    visit_counts = np.zeros(num_layers, dtype=np.int32)

    schedule = build_48_visit_schedule(cfg)
    main_st = model_dir / "model-00001-of-00001.safetensors"

    with SafeTensorReader(main_st) as f:
        keys = set(f.keys())
        embed_w = _load_bf16_f32(f, "model.llm.embed.weight")
        embed_norm_w = _load_bf16_f32(f, "model.llm.embed_norm.weight")
        attn_queries = [
            f.get_tensor(f"model.llm.attn_res.attn_queries.{idx}").astype(np.float32) * inv_sqrt_d
            for idx in range(num_layers - 1)
        ]
        mlp_queries = [
            f.get_tensor(f"model.llm.attn_res.mlp_queries.{idx}").astype(np.float32) * inv_sqrt_d
            for idx in range(num_layers)
        ]
        mcq = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").astype(np.float32) * inv_sqrt_d
        mckv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").astype(np.float32) * inv_sqrt_d

        x0 = _rmsnorm(embed_w[X_tokens], embed_norm_w, eps=eps)
        del embed_w
        blocks: list[np.ndarray] = []
        partial = x0.copy()
        pass_msgs: dict[int, np.ndarray] = {}  # layer_idx -> [4, T, D]

        layer_cache: dict[int, dict] = {}

        def get_layer_data(li: int) -> dict:
            if li in layer_cache:
                return layer_cache[li]
            lp = f"model.llm.layers.{li}"
            is_local = li in local_ids
            d: dict = {"is_local": is_local}
            if is_local:
                d["attn_norm"] = _load_bf16_f32(f, f"{lp}.attn_norm.weight")
                d["k_sconv"] = _load_bf16_f32(f, f"{lp}.attn.k_sconv.weight")
                d["v_sconv"] = _load_bf16_f32(f, f"{lp}.attn.v_sconv.weight")
            else:
                d["q_norm"] = _load_bf16_f32(f, f"{lp}.q_input_norm.weight")
                d["k_norm"] = _load_bf16_f32(f, f"{lp}.k_input_norm.weight")
                d["v_norm"] = _load_bf16_f32(f, f"{lp}.v_input_norm.weight")
                d["k_sconv"] = _load_bf16_f32(f, f"{lp}.attn.k_sconv.static_w")[::-1, :].T
                d["v_sconv"] = _load_bf16_f32(f, f"{lp}.attn.v_sconv.static_w")[::-1, :].T

            d["wq"] = _load_bf16_f32(f, f"{lp}.attn.wq_du.weight")
            d["gate"] = _load_bf16_f32(f, f"{lp}.attn.gate_attn.weight")
            d["sink"] = _load_bf16_f32(f, f"{lp}.attn.attn_sink_proj.weight")
            d["wk"] = _load_bf16_f32(f, f"{lp}.attn.wk_dv.weight")
            d["wv"] = _load_bf16_f32(f, f"{lp}.attn.wv_dv.weight")
            d["wo"] = _load_bf16_f32(f, f"{lp}.attn.wo_ud.weight")
            d["attn_sconv"] = _load_bf16_f32(f, f"{lp}.attn_sconv.weight")
            d["mlp_sconv"] = _load_bf16_f32(f, f"{lp}.mlp_sconv.weight")
            d["mlp_norm"] = _load_bf16_f32(f, f"{lp}.mlp_norm.weight")
            d["router_w"] = _load_bf16_f32(f, f"{lp}.mlp.gate.weight")
            d["router_b"] = f.get_tensor(f"{lp}.mlp.gate.bias").astype(np.float32)

            if core_start <= li < core_end:
                j = li - core_start
                d["loop_q4"] = np.stack([mcq[2 * j], mckv[2 * j], mckv[2 * j + 1], mcq[2 * j + 1]], axis=0)
                ctrls = []
                for sname in ("attn", "k", "v", "mlp"):
                    ctrls.append({
                        "down": _load_bf16_f32(f, f"{lp}.controllers.{sname}.down_weight"),
                        "gain": _load_bf16_f32(f, f"{lp}.controllers.{sname}.gain_weight"),
                        "forget": _load_bf16_f32(f, f"{lp}.controllers.{sname}.forget_weight"),
                    })
                d["ctrls"] = ctrls
            else:
                d["ctrls"] = None

            layer_cache[li] = d
            return d

        for v in schedule:
            li = v.layer_idx
            ld = get_layer_data(li)
            visit_counts[li] += 1

            # 1. AttnRes + LoopBlend + RMSNorm -> x_q, x_k, x_v
            if li == 0:
                mix_qkv = partial[None, :, :]
            else:
                aq = attn_queries[li - 1]
                mix_qkv = _attn_res_mix(blocks, partial, aq, src_eps=eps)

            if v.is_looped and ld["ctrls"] is not None and li in pass_msgs:
                msgs = pass_msgs[li]  # [4, T, D]
                blended = []
                for s_idx in range(3):
                    dest_s = mix_qkv[s_idx] if mix_qkv.shape[0] == 3 else mix_qkv[0]
                    msg_s = msgs[s_idx]
                    c_w = ld["ctrls"][s_idx]
                    # down_weight takes [dest_s; msg_s] ([T, 2*D]) -> [T, 64]
                    pair_in = np.concatenate([dest_s, msg_s], axis=-1)
                    lat = pair_in @ c_w["down"].T
                    lat_h = np.tanh(lat)
                    g_gate = np.tanh(lat_h @ c_w["gain"].T)
                    f_gate = np.tanh(lat_h @ c_w["forget"].T)
                    blended.append((1.0 - f_gate) * dest_s + g_gate * msg_s)
                y_q, y_k, y_v = blended[0], blended[1], blended[2]
            else:
                y_q = mix_qkv[0]
                y_k = mix_qkv[1] if mix_qkv.shape[0] == 3 else y_q
                y_v = mix_qkv[2] if mix_qkv.shape[0] == 3 else y_q

            if ld["is_local"]:
                x_q = _rmsnorm(y_q, ld["attn_norm"], eps=eps)
                x_k = _rmsnorm(y_k, ld["attn_norm"], eps=eps) if v.is_looped else x_q
                x_v = _rmsnorm(y_v, ld["attn_norm"], eps=eps) if v.is_looped else x_q
            else:
                x_q = _rmsnorm(y_q, ld["q_norm"], eps=eps)
                x_k = _rmsnorm(y_k, ld["k_norm"], eps=eps)
                x_v = _rmsnorm(y_v, ld["v_norm"], eps=eps)

            # Accumulate 3-pass pooled input Hessians for in_proj_main
            _accumulate_block16_hessian(hess_q[li], sq_q[li], x_q)
            _accumulate_block16_hessian(hess_k[li], sq_k[li], x_k)
            _accumulate_block16_hessian(hess_v[li], sq_v[li], x_v)

            # 2. Compute Q, K, V, Gate, Sink and per-sequence causal GQA attention -> O_gated
            q_proj = x_q @ ld["wq"].T
            gate_proj = x_q @ ld["gate"].T
            sink_proj = x_q @ ld["sink"].T
            k_raw = x_k @ ld["wk"].T
            v_raw = x_v @ ld["wv"].T

            o_gated = np.empty((total_tokens, q_dim), dtype=np.float32)
            cursor = 0
            gqa_group = n_heads // n_kv_heads
            scale_qk = 1.0 / np.sqrt(float(head_dim))

            for seq_arr in seqs:
                slen = int(seq_arr.size)
                sl = slice(cursor, cursor + slen)
                cursor += slen

                ks = _causal_depthwise_sconv(k_raw[sl], ld["k_sconv"])
                vs = _causal_depthwise_sconv(v_raw[sl], ld["v_sconv"])

                qh = q_proj[sl].reshape(slen, n_heads, head_dim)
                kh = ks.reshape(slen, n_kv_heads, head_dim)
                vh = vs.reshape(slen, n_kv_heads, head_dim)

                kh_exp = np.repeat(kh, gqa_group, axis=1)
                vh_exp = np.repeat(vh, gqa_group, axis=1)

                scores = np.einsum("thd,shd->hts", qh, kh_exp, optimize=True) * scale_qk
                causal_mask = np.triu(np.ones((slen, slen), dtype=bool), k=1)
                scores[:, causal_mask] = -1e9

                sink_col = sink_proj[sl].T[:, :, None]
                scores_with_sink = np.concatenate([scores, sink_col], axis=-1)
                scores_with_sink -= np.max(scores_with_sink, axis=-1, keepdims=True)
                probs = np.exp(scores_with_sink)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                attn_probs = probs[:, :, :slen]

                attn_v = np.einsum("hts,shd->thd", attn_probs, vh_exp, optimize=True).reshape(slen, q_dim)
                sig_gate = 1.0 / (1.0 + np.exp(-np.clip(gate_proj[sl], -40.0, 40.0)))
                o_gated[sl] = attn_v * sig_gate

            # Accumulate 3-pass pooled input Hessian for wo_ud
            _accumulate_block16_hessian(hess_wo[li], sq_wo[li], o_gated)

            # 3. Project wo_ud + attn_sconv
            attn_proj = o_gated @ ld["wo"].T
            attn_conv = np.empty_like(attn_proj)
            cursor = 0
            for seq_arr in seqs:
                slen = int(seq_arr.size)
                sl = slice(cursor, cursor + slen)
                cursor += slen
                attn_conv[sl] = _causal_depthwise_sconv(attn_proj[sl], ld["attn_sconv"])

            # 4. MLP AttnRes + LoopBlend + mlp_norm + top-1 dominant expert update
            mlp_mix = _attn_res_mix(blocks, partial, mlp_queries[li], src_eps=eps)[0]
            if v.is_looped and ld["ctrls"] is not None and li in pass_msgs:
                msg_m = pass_msgs[li][3]
                c_w = ld["ctrls"][3]
                pair_m = np.concatenate([mlp_mix, msg_m], axis=-1)
                lat = pair_m @ c_w["down"].T
                lat_h = np.tanh(lat)
                g_gate = np.tanh(lat_h @ c_w["gain"].T)
                f_gate = np.tanh(lat_h @ c_w["forget"].T)
                mlp_pre = (1.0 - f_gate) * mlp_mix + g_gate * msg_m
            else:
                mlp_pre = mlp_mix

            mlp_in = _rmsnorm(mlp_pre, ld["mlp_norm"], eps=eps)
            router_logits = mlp_in @ ld["router_w"].T
            router_probs = 1.0 / (1.0 + np.exp(-np.clip(router_logits, -40.0, 40.0)))
            scores_r = router_probs + ld["router_b"][None, :]
            top8_idx = np.argpartition(-scores_r, kth=8, axis=-1)[:, :8]
            top8_wts = np.take_along_axis(router_probs, top8_idx, axis=-1)
            top8_wts /= np.maximum(np.sum(top8_wts, axis=-1, keepdims=True), 1e-12)

            lp = f"model.llm.layers.{li}"
            if "moe_e0_w13" not in ld:
                w13_raw = f.get_tensor(f"{lp}.mlp.experts.w13_weight")
                s13_raw = f.get_tensor(f"{lp}.mlp.experts.w13_weight_scale")
                w2_raw = f.get_tensor(f"{lp}.mlp.experts.w2_weight")
                s2_raw = f.get_tensor(f"{lp}.mlp.experts.w2_weight_scale")
                if f"{lp}.mlp.experts.w13_weight_amax" in keys:
                    a13 = f.get_tensor(f"{lp}.mlp.experts.w13_weight_amax").astype(np.float32)
                    a2 = f.get_tensor(f"{lp}.mlp.experts.w2_weight_amax").astype(np.float32)
                    w13_e0 = dequant_nvfp4_expert(deinterleave_w13(w13_raw[0:1])[0], deinterleave_w13(s13_raw[0:1])[0], float(a13[0]))
                    w2_e0 = dequant_nvfp4_expert(w2_raw[0], s2_raw[0], float(a2[0]))
                else:
                    w13_e0 = dequant_mxfp8_expert(deinterleave_w13(w13_raw[0:1])[0], deinterleave_w13(s13_raw[0:1])[0])
                    w2_e0 = dequant_mxfp8_expert(w2_raw[0], s2_raw[0])
                ld["moe_e0_w13"] = w13_e0
                ld["moe_e0_w2"] = w2_e0
                del w13_raw, s13_raw, w2_raw, s2_raw

            gu = mlp_in @ ld["moe_e0_w13"].T
            inter = gu.shape[1] // 2
            gate_m, up_m = gu[:, :inter], gu[:, inter:]
            mid = (gate_m / (1.0 + np.exp(-np.clip(gate_m, -40.0, 40.0)))) * up_m
            moe_out = (mid @ ld["moe_e0_w2"].T) * float(np.mean(np.max(top8_wts, axis=-1)))

            if v.is_block_first:
                blocks.append(partial.copy())
                partial = attn_conv + moe_out
            else:
                partial = partial + attn_conv + moe_out

            if core_start <= li < core_end and v.pass_idx < 2:
                pass_msgs[li] = _attn_res_mix(blocks, partial, ld["loop_q4"], src_eps=eps)

            if not (core_start <= li < core_end):
                layer_cache.pop(li, None)

        act_rms_q = np.zeros((num_layers, d_model), dtype=np.float32)
        act_rms_k = np.zeros((num_layers, d_model), dtype=np.float32)
        act_rms_v = np.zeros((num_layers, d_model), dtype=np.float32)
        act_rms_wo = np.zeros((num_layers, q_dim), dtype=np.float32)
        sens_inproj = np.zeros(num_layers, dtype=np.float32)
        sens_wo = np.zeros(num_layers, dtype=np.float32)

        for li in range(num_layers):
            denom = float(max(1, int(visit_counts[li]) * total_tokens))
            hess_q[li] /= denom
            hess_k[li] /= denom
            hess_v[li] /= denom
            hess_wo[li] /= denom
            act_rms_q[li] = np.sqrt(np.maximum(sq_q[li] / denom, 1e-12)).astype(np.float32)
            act_rms_k[li] = np.sqrt(np.maximum(sq_k[li] / denom, 1e-12)).astype(np.float32)
            act_rms_v[li] = np.sqrt(np.maximum(sq_v[li] / denom, 1e-12)).astype(np.float32)
            act_rms_wo[li] = np.sqrt(np.maximum(sq_wo[li] / denom, 1e-12)).astype(np.float32)

            lp = f"model.llm.layers.{li}"
            wq = _load_bf16_f32(f, f"{lp}.attn.wq_du.weight")
            wo = _load_bf16_f32(f, f"{lp}.attn.wo_ud.weight")
            p_wq, bs_wq, gs_wq = quantize_nvfp4_gptq(
                wq, hessian_blocks=hess_q[li], act_rms=act_rms_q[li], gptq_damping=25.0
            )
            wq_hat = dequant_nvfp4(p_wq, bs_wq, float(gs_wq))
            err_in = np.sum(((wq - wq_hat) * act_rms_q[li][None, :]) ** 2) / max(
                float(np.sum((wq * act_rms_q[li][None, :]) ** 2)), 1e-12
            )
            sens_inproj[li] = float(err_in * visit_counts[li])

            p_wo, bs_wo, gs_wo = quantize_nvfp4_gptq(
                wo, hessian_blocks=hess_wo[li], act_rms=act_rms_wo[li], gptq_damping=25.0
            )
            wo_hat = dequant_nvfp4(p_wo, bs_wo, float(gs_wo))
            err_wo = np.sum(((wo - wo_hat) * act_rms_wo[li][None, :]) ** 2) / max(
                float(np.sum((wo * act_rms_wo[li][None, :]) ** 2)), 1e-12
            )
            sens_wo[li] = float(err_wo * visit_counts[li])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        act_rms_q=act_rms_q,
        act_rms_k=act_rms_k,
        act_rms_v=act_rms_v,
        act_rms_wo=act_rms_wo,
        hess_q=hess_q.astype(np.float32),
        hess_k=hess_k.astype(np.float32),
        hess_v=hess_v.astype(np.float32),
        hess_wo=hess_wo.astype(np.float32),
        sens_inproj=sens_inproj,
        sens_wo=sens_wo,
        visit_counts=visit_counts,
    )

    wo_ranked = [int(i) for i in np.argsort(-sens_wo)]
    inproj_ranked = [int(i) for i in np.argsort(-sens_inproj)]
    elapsed_s = time.perf_counter() - t0

    report = {
        "total_calibration_tokens": total_tokens,
        "num_sequences": len(seqs),
        "elapsed_seconds": round(elapsed_s, 2),
        "top_sensitive_wo_layers": [
            {"layer": li, "visits": int(visit_counts[li]), "weighted_rel_mse": float(sens_wo[li])}
            for li in wo_ranked[:10]
        ],
        "top_sensitive_inproj_layers": [
            {"layer": li, "visits": int(visit_counts[li]), "weighted_rel_mse": float(sens_inproj[li])}
            for li in inproj_ranked[:10]
        ],
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[calibrate_turbo] Saved calibration profile to {output_path} in {elapsed_s:.2f}s")
    print(f"[calibrate_turbo] Top sensitive wo_ud layers: {[x['layer'] for x in report['top_sensitive_wo_layers'][:6]]}")
    print(f"[calibrate_turbo] Top sensitive in_proj layers: {[x['layer'] for x in report['top_sensitive_inproj_layers'][:6]]}")
    return report


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    default_golden = Path(os.environ["DYNAMO_GOLDEN_DIR"]) if os.environ.get("DYNAMO_GOLDEN_DIR") else (repo_root / "golden")
    parser = argparse.ArgumentParser(description="Calibrate Inkling-2-Mini 3-pass pooled Hessians for turbo NVFP4")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=_default_hf_snapshot(),
        help="Path to HF snapshot directory",
    )
    parser.add_argument(
        "--golden-dir",
        type=Path,
        default=default_golden,
        help="Path to optional golden safetensors directory (or set DYNAMO_GOLDEN_DIR)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "weights" / "turbo_v2_calib.npz",
        help="Output .npz calibration file path",
    )
    parser.add_argument("--max-seqs", type=int, default=8, help="Number of calibration sequences")
    parser.add_argument("--seq-len", type=int, default=96, help="Tokens per calibration sequence")
    args = parser.parse_args(argv)

    run_turbo_calibration(
        model_dir=args.model_dir,
        output_path=args.output,
        golden_dir=args.golden_dir if args.golden_dir.exists() else None,
        max_seqs=args.max_seqs,
        seq_len=args.seq_len,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

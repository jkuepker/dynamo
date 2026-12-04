"""Tier 2a guarded per-row FP8 & Tier 2b Calibrated AWQ+GPTQ mixed NVFP4+FP8 attention quantizer.

Key features & optimizations:
1. Stacks layer `in_proj` identically to Inkling-2 decode kernels:
   - Local SWA layers: `[wq_du(3072) | wr_du(384) | gate_attn(3072) | attn_sink_proj(24) | wk_dv(1024) | wv_dv(1024)]` = `[8600, 2304]`
   - Global Full layers: query group `[6552, 2304]` + K group `[wk_dv(1024) | k_sconv.weight_proj(32)]` + V group `[wv_dv(1024) | v_sconv.weight_proj(32)]`.
2. Tier 2a uses **independent per-row FP8 E4M3 scales** (`[N] f32`).
3. Tier 2b (`inkling2-turbo-v2.dynamo`) applies:
   - Exact BF16-aware AWQ channel scale search (`awq_search_and_fold_norm`) into `attn_norm.weight`
     on all 20 local SWA layers (including 3-pass looped core `L6..10, 12..16`) and into
     `q_input_norm`, `k_input_norm`, `v_input_norm` on full layers (`L5, 11, 17, 23`).
   - 3-Pass Pooled-Hessian Block-16 Cholesky GPTQ + 7-point E4M3 scale neighborhood search
     (`quantize_nvfp4_gptq`) minimizing `||(W_b - Q(W_b)) L_b||_F^2` for `wq_du`, `gate_attn`,
     `wk_dv`, `wv_dv`, and `wo_ud`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from tools.common.dtypes import (
    NVFP4_GROUP,
    NVFP4_OUTER_DEN,
    bf16_u16_to_f32,
    dequant_fp8_per_row,
    dequant_nvfp4,
    f32_to_bf16_u16,
    f32_to_fp4_e2m1,
    f32_to_fp8_e4m3,
    fp4_e2m1_to_f32,
    fp8_e4m3_to_f32,
    pack_e2m1_pairs,
    quantize_fp8_per_row,
    quantize_nvfp4,
)

# Inkling-2-Mini canonical tensor names in checkpoint order:
LOCAL_IN_PROJ_COMPONENTS: tuple[tuple[str, int], ...] = (
    ("attn.wq_du.weight", 3072),
    ("attn.wr_du.weight", 384),
    ("attn.gate_attn.weight", 3072),
    ("attn.attn_sink_proj.weight", 24),
    ("attn.wk_dv.weight", 1024),
    ("attn.wv_dv.weight", 1024),
)

GLOBAL_Q_COMPONENTS: tuple[tuple[str, int], ...] = (
    ("attn.wq_du.weight", 3072),
    ("attn.wr_du.weight", 384),
    ("attn.gate_attn.weight", 3072),
    ("attn.attn_sink_proj.weight", 24),
)

SENSITIVE_ATTN_SUBTENSORS = frozenset({
    "attn.wr_du.weight",
    "attn.attn_sink_proj.weight",
    "attn.k_sconv.weight_proj",
    "attn.v_sconv.weight_proj",
})


@dataclass(frozen=True)
class PerRowFp8Tensor:
    """FP8 E4M3 matrix `[N, K]` with independent `[N]` float32 row scales."""

    codes: np.ndarray   # [N, K] uint8 E4M3
    scales: np.ndarray  # [N] float32


@dataclass(frozen=True)
class Nvfp4LinearTensor:
    """NVFP4 linear `[N, K]` tensor with block-16 E4M3 scales + f32 global scale."""

    packed: np.ndarray        # [N, K//2] uint8
    block_scales: np.ndarray  # [N, K//16] uint8 E4M3
    global_scale: float       # float32 scalar


def stack_bf16_matrices(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate `[rows_i, D]` uint16 BF16 sub-tensors vertically into `[sum rows_i, D]`."""
    return np.ascontiguousarray(np.concatenate([np.asarray(p, dtype=np.uint16) for p in parts], axis=0))


def quantize_in_proj_per_row_fp8(parts_f32: list[np.ndarray]) -> PerRowFp8Tensor:
    """Stack `[q, r, gate, sink, k, v]` and quantize with independent per-row FP8 E4M3 scales."""
    stacked = np.concatenate([np.asarray(p, dtype=np.float32) for p in parts_f32], axis=0)
    codes, scales = quantize_fp8_per_row(stacked)
    return PerRowFp8Tensor(codes=codes, scales=scales)


def compute_awq_channel_scales(
    weights_f32: list[np.ndarray],
    act_abs_mean: np.ndarray,
    alpha: float = 0.5,
    clip_ratio: tuple[float, float] = (0.1, 10.0),
) -> np.ndarray:
    """Compute SmoothQuant / AWQ per-channel smoothing scales `s [D]`."""
    a = np.maximum(np.asarray(act_abs_mean, dtype=np.float32), 1e-6)
    w_col_max = np.zeros_like(a)
    for w in weights_f32:
        wf = np.asarray(w, dtype=np.float32)
        if wf.shape[1] != a.shape[0]:
            raise ValueError(f"Weight K={wf.shape[1]} != D={a.shape[0]}")
        w_col_max = np.maximum(w_col_max, np.max(np.abs(wf), axis=0))
    w_col_max = np.maximum(w_col_max, 1e-6)

    s = np.power(a, alpha) / np.power(w_col_max, 1.0 - alpha)
    s = s / np.exp(np.mean(np.log(s)))
    s = np.clip(s, clip_ratio[0], clip_ratio[1]).astype(np.float32)
    return s


def fold_awq_into_rmsnorm(
    norm_weight_u16: np.ndarray,
    weights_f32: list[np.ndarray],
    awq_scales: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fold AWQ smoothing scales `s` into `RMSNorm.weight` (`norm' = norm / s`, `W' = W * s_eff`)."""
    norm_f = bf16_u16_to_f32(norm_weight_u16)
    s = np.asarray(awq_scales, dtype=np.float32)
    if norm_f.shape != s.shape:
        raise ValueError(f"norm shape {norm_f.shape} != scales {s.shape}")
    norm_new = f32_to_bf16_u16(norm_f / s)
    norm_new_f = bf16_u16_to_f32(norm_new)
    s_eff = np.where(np.abs(norm_new_f) > 1e-12, norm_f / norm_new_f, s).astype(np.float32)
    weights_new = [(np.asarray(w, dtype=np.float32) * s_eff[None, :]).astype(np.float32) for w in weights_f32]
    return norm_new, weights_new


def _prepare_block16_hessians(
    w_blocks: np.ndarray,
    hessian_blocks: np.ndarray | None,
    act_rms: np.ndarray | None,
    damping: float,
    gptq_damping: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Prepare Cholesky factors `L_b` (`H_b = L_b @ L_b.T`) and GPTQ inverse Cholesky factors `U_b` per 16-col block."""
    _, nb, _ = w_blocks.shape
    has_off_diag = False
    eff_gptq_damp = max(float(damping if gptq_damping is None else gptq_damping), 1e-4)

    if hessian_blocks is not None:
        h_raw = np.asarray(hessian_blocks, dtype=np.float64)
        if h_raw.shape != (nb, 16, 16):
            raise ValueError(f"hessian_blocks shape {h_raw.shape} != ({nb}, 16, 16)")
        h_blocks = 0.5 * (h_raw + np.swapaxes(h_raw, -1, -2))
        has_off_diag = True
    elif act_rms is not None:
        rms = np.asarray(act_rms, dtype=np.float64).reshape(nb, 16)
        diag_v = np.maximum(rms * rms, 1e-12)
        h_blocks = np.zeros((nb, 16, 16), dtype=np.float64)
        idx = np.arange(16)
        h_blocks[:, idx, idx] = diag_v
    else:
        w_var = np.mean(w_blocks.astype(np.float64) ** 2, axis=0)
        diag_v = np.maximum(w_var, 1e-12)
        h_blocks = np.zeros((nb, 16, 16), dtype=np.float64)
        idx = np.arange(16)
        h_blocks[:, idx, idx] = diag_v

    chol_l = np.zeros((nb, 16, 16), dtype=np.float32)
    gptq_u = np.zeros((nb, 16, 16), dtype=np.float32)
    perms = np.zeros((nb, 16), dtype=np.int64)
    inv_perms = np.zeros((nb, 16), dtype=np.int64)
    eye16 = np.eye(16, dtype=np.float64)
    damp = max(float(damping), 1e-4)

    if not has_off_diag:
        idx16 = np.arange(16)
        diag_all = h_blocks[:, idx16, idx16]  # [nb, 16]
        tr_all = np.mean(diag_all, axis=1, keepdims=True)
        d_norm = np.where(tr_all <= 1e-20, 1.0, diag_all / np.where(tr_all <= 1e-20, 1.0, tr_all))
        d_damped = d_norm + damp * np.maximum(d_norm, 1e-4)
        chol_l[:, idx16, idx16] = np.sqrt(d_damped).astype(np.float32)
        return chol_l, gptq_u, perms, inv_perms, False

    for b in range(nb):
        hb = h_blocks[b].copy()
        tr = float(np.trace(hb)) / 16.0
        if tr <= 1e-20:
            hb = eye16.copy()
        else:
            hb /= tr
        hb_damped = hb + damp * np.diag(np.maximum(np.diag(hb), 1e-4))

        p = np.argsort(-np.diag(hb_damped))
        inv_p = np.argsort(p)
        perms[b] = p
        inv_perms[b] = inv_p

        try:
            lb = np.linalg.cholesky(hb_damped)
        except np.linalg.LinAlgError:
            lb = np.linalg.cholesky(hb + 0.1 * eye16)
        chol_l[b] = lb.astype(np.float32)

        if has_off_diag:
            hb_gptq = hb + eff_gptq_damp * np.diag(np.maximum(np.diag(hb), 1e-4))
            hb_perm = hb_gptq[p][:, p]
            try:
                h_inv = np.linalg.inv(hb_perm)
                u_upper = np.linalg.cholesky(h_inv).T
                diag_u = np.maximum(np.diag(u_upper)[:, None], 1e-12)
                gptq_u[b] = (u_upper / diag_u).astype(np.float32)
            except np.linalg.LinAlgError:
                gptq_u[b] = np.eye(16, dtype=np.float32)

    return chol_l, gptq_u, perms, inv_perms, has_off_diag


def _block_hessian_loss(err_blocks: np.ndarray, chol_l: np.ndarray, has_off_diag: bool = True) -> np.ndarray:
    """Compute exact Hessian reconstruction loss `||(W_b - Q_b) L_b||_2^2` of shape `[rows, nb]`."""
    if not has_off_diag:
        diag_l = np.diagonal(chol_l, axis1=1, axis2=2)
        return np.sum((err_blocks * err_blocks) * (diag_l * diag_l)[None, :, :], axis=2)
    proj_b = np.swapaxes(err_blocks, 0, 1) @ chol_l
    return np.swapaxes(np.sum(proj_b * proj_b, axis=2), 0, 1)


def _gptq_compensate_blocks(
    w_blocks: np.ndarray,
    eff_scale: np.ndarray,
    gptq_u: np.ndarray,
    perms: np.ndarray,
    inv_perms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run within-block-16 Cholesky GPTQ error compensation across all rows `[rows, nb, 16]`."""
    rows, nb, _ = w_blocks.shape
    b_idx = np.arange(nb)[None, :, None]
    r_idx = np.arange(rows)[:, None, None]
    w_work = w_blocks[r_idx, b_idx, perms[None, :, :]].copy()
    q_perm = np.empty((rows, nb, 16), dtype=np.uint8)
    deq_perm = np.empty((rows, nb, 16), dtype=np.float32)

    safe_sc = np.where(eff_scale > 0.0, eff_scale, np.float32(1.0))
    pos_mask = eff_scale > 0.0
    for j in range(16):
        vj = w_work[:, :, j]
        qj_code = np.where(pos_mask, f32_to_fp4_e2m1(vj / safe_sc), np.uint8(0))
        qj_val = fp4_e2m1_to_f32(qj_code) * eff_scale
        q_perm[:, :, j] = qj_code
        deq_perm[:, :, j] = qj_val
        if j < 15:
            delta_j = vj - qj_val
            u_row = gptq_u[:, j, j + 1 :]
            w_work[:, :, j + 1 :] -= delta_j[:, :, None] * u_row[None, :, :]

    q_out = q_perm[r_idx, b_idx, inv_perms[None, :, :]]
    deq_out = deq_perm[r_idx, b_idx, inv_perms[None, :, :]]
    return q_out, deq_out


def quantize_nvfp4_gptq(
    w: np.ndarray,
    hessian_blocks: np.ndarray | None = None,
    act_rms: np.ndarray | None = None,
    damping: float = 0.015,
    gptq_damping: float | None = None,
    gptq_compensate: bool = True,
    precomputed_hess: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Quantize `[N, K]` (`K % 16 == 0`) weights to NVFP4 (`g16`) using 3-pass pooled-Hessian Block-16 GPTQ + E4M3 scale grid search.

    Returns `(packed [N, K//2] u8, block_scales [N, K//16] u8, global_scale f32)` matching `quantize_nvfp4`.
    """
    wf = np.asarray(w, dtype=np.float32)
    if wf.ndim != 2 or wf.shape[1] % NVFP4_GROUP != 0:
        raise ValueError(f"Expected 2D weight with K % 16 == 0, got {wf.shape}")
    nr, k = wf.shape
    nb = k // NVFP4_GROUP
    amax = float(np.max(np.abs(wf))) if nr > 0 and k > 0 else 0.0
    gs = np.float32(amax / NVFP4_OUTER_DEN if amax > 0.0 else 1.0)
    if nr == 0 or k == 0 or amax == 0.0:
        return quantize_nvfp4(wf, fouroversix_mae=True)

    blocks = wf.reshape(nr, nb, NVFP4_GROUP)
    if precomputed_hess is not None:
        chol_l, gptq_u, perms, inv_perms, has_off_diag = precomputed_hess
    else:
        chol_l, gptq_u, perms, inv_perms, has_off_diag = _prepare_block16_hessians(
            blocks, hessian_blocks, act_rms, damping, gptq_damping=gptq_damping
        )

    bmax = np.max(np.abs(blocks), axis=2)
    sc6_base = f32_to_fp8_e4m3((bmax / np.float32(6.0)) / gs).astype(np.int32)
    sc5_base = f32_to_fp8_e4m3((bmax / np.float32(5.0)) / gs).astype(np.int32)
    sc45_base = f32_to_fp8_e4m3((bmax / np.float32(4.5)) / gs).astype(np.int32)
    sc4_base = f32_to_fp8_e4m3((bmax / np.float32(4.0)) / gs).astype(np.int32)

    cand_codes = [
        np.clip(sc6_base, 0, 126).astype(np.uint8),
        np.clip(sc5_base, 0, 126).astype(np.uint8),
        np.clip(sc45_base, 0, 126).astype(np.uint8),
        np.clip(sc4_base, 0, 126).astype(np.uint8),
        np.clip(sc6_base - 1, 0, 126).astype(np.uint8),
        np.clip(sc6_base + 1, 0, 126).astype(np.uint8),
        np.clip(sc6_base - 2, 0, 126).astype(np.uint8),
        np.clip(sc4_base - 1, 0, 126).astype(np.uint8),
        np.clip(sc4_base + 1, 0, 126).astype(np.uint8),
    ]

    best_sc = cand_codes[0].copy()
    sd0 = fp8_e4m3_to_f32(best_sc) * gs
    safe_sd0 = np.where(sd0[..., None] > 0.0, sd0[..., None], np.float32(1.0))
    best_q = np.where(sd0[..., None] > 0.0, f32_to_fp4_e2m1(blocks / safe_sd0), np.uint8(0))
    best_loss = _block_hessian_loss(blocks - fp4_e2m1_to_f32(best_q) * sd0[..., None], chol_l, has_off_diag)

    for sc_u8 in cand_codes[1:]:
        sd_c = fp8_e4m3_to_f32(sc_u8) * gs
        safe_sdc = np.where(sd_c[..., None] > 0.0, sd_c[..., None], np.float32(1.0))
        q_c = np.where(sd_c[..., None] > 0.0, f32_to_fp4_e2m1(blocks / safe_sdc), np.uint8(0))
        loss_c = _block_hessian_loss(blocks - fp4_e2m1_to_f32(q_c) * sd_c[..., None], chol_l, has_off_diag)
        better = (loss_c < best_loss) & (bmax > 0.0)
        if np.any(better):
            best_loss = np.where(better, loss_c, best_loss)
            best_sc = np.where(better, sc_u8, best_sc)
            best_q = np.where(better[..., None], q_c, best_q)

    if gptq_compensate and has_off_diag:
        for sc_try in (best_sc.copy(), cand_codes[0], cand_codes[1], cand_codes[2], cand_codes[3], cand_codes[4]):
            sd_g = fp8_e4m3_to_f32(sc_try) * gs
            q_g, deq_g = _gptq_compensate_blocks(blocks, sd_g, gptq_u, perms, inv_perms)
            loss_g = _block_hessian_loss(blocks - deq_g, chol_l, has_off_diag)
            better_g = (loss_g < best_loss) & (bmax > 0.0)
            if np.any(better_g):
                best_loss = np.where(better_g, loss_g, best_loss)
                best_sc = np.where(better_g, sc_try, best_sc)
                best_q = np.where(better_g[..., None], q_g, best_q)

    return pack_e2m1_pairs(best_q.reshape(nr, k)), best_sc.astype(np.uint8), gs


def awq_search_and_fold_norm(
    norm_weight_u16: np.ndarray,
    nvfp4_weights_f32: list[np.ndarray],
    other_weights_f32: list[np.ndarray] | None = None,
    act_rms: np.ndarray | None = None,
    max_ratio: float = 1.35,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Grid-search optimal BF16-exact AWQ norm scale `s_eff` minimizing activation-weighted NVFP4 + FP8 output error."""
    norm_u16 = np.asarray(norm_weight_u16, dtype=np.uint16)
    norm_f32 = bf16_u16_to_f32(norm_u16)
    others = [np.asarray(w, dtype=np.float32) for w in (other_weights_f32 or [])]
    nv_list = [np.asarray(w, dtype=np.float32) for w in nvfp4_weights_f32]
    d = norm_f32.shape[0]

    if act_rms is not None and np.asarray(act_rms).shape == (d,):
        imp = np.maximum(np.asarray(act_rms, dtype=np.float32), 1e-5)
    elif act_rms is not None:
        raise ValueError(f"act_rms shape {np.asarray(act_rms).shape} != ({d},)")
    else:
        w_cat = np.concatenate(nv_list + others, axis=0)
        imp = np.maximum(np.sqrt(np.mean(w_cat * w_cat, axis=0)), 1e-5)

    col_weight2 = (imp * imp)[None, :]
    best_loss = float("inf")
    best_norm_u16 = norm_u16.copy()
    best_s_eff = np.ones_like(norm_f32, dtype=np.float32)

    for alpha in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        if alpha == 0.0:
            cand_norm_u16 = norm_u16.copy()
            s_eff = np.ones_like(norm_f32, dtype=np.float32)
        else:
            # Pure W4A16 AWQ activation salience scaling: s = (act_rms / geom_mean(act_rms)) ** alpha
            s_raw = np.power(imp, alpha).astype(np.float32)
            if d % 16 == 0 and d >= 64:
                s_g16 = s_raw.reshape(-1, 16)
                s_g16 = s_g16 / np.exp(np.mean(np.log(np.maximum(s_g16, 1e-6)), axis=1, keepdims=True))
                s_raw = np.clip(s_g16.reshape(-1), 1.0 / max_ratio, max_ratio).astype(np.float32)
            else:
                s_raw = s_raw / np.exp(np.mean(np.log(np.maximum(s_raw, 1e-6))))
                s_raw = np.clip(s_raw, 1.0 / max_ratio, max_ratio).astype(np.float32)
            cand_norm_u16 = f32_to_bf16_u16(norm_f32 / s_raw)
            cand_norm_f32 = bf16_u16_to_f32(cand_norm_u16)
            valid = (np.abs(cand_norm_f32) > 1e-6) & (np.abs(norm_f32) > 1e-6)
            s_eff = np.where(valid, norm_f32 / np.where(valid, cand_norm_f32, 1.0), 1.0).astype(np.float32)
            cand_norm_u16 = np.where(valid, cand_norm_u16, norm_u16)

        inv_s_eff = (np.float32(1.0) / s_eff)[None, :]
        total_loss = 0.0
        for w_mat in nv_list:
            w_scaled = (w_mat * s_eff[None, :]).astype(np.float32)
            p, bs, gs = quantize_nvfp4(w_scaled, fouroversix_mae=True)
            w_hat_orig = dequant_nvfp4(p, bs, float(gs)) * inv_s_eff
            diff = w_mat - w_hat_orig
            total_loss += float(np.sum((diff * diff) * col_weight2))
        for w_oth in others:
            w_scaled = (w_oth * s_eff[None, :]).astype(np.float32)
            qo, so = quantize_fp8_per_row(w_scaled)
            w_hat_orig = dequant_fp8_per_row(qo, so) * inv_s_eff
            diff = w_oth - w_hat_orig
            # Weight sensitive projections (wr_du, attn_sink_proj) strongly so AWQ never degrades them
            total_loss += 4.0 * float(np.sum((diff * diff) * col_weight2))

        if total_loss < best_loss:
            best_loss = total_loss
            best_norm_u16 = cand_norm_u16
            best_s_eff = s_eff

    scaled_nv = [(w * best_s_eff[None, :]).astype(np.float32) for w in nv_list]
    scaled_other = [(w * best_s_eff[None, :]).astype(np.float32) for w in others]
    return best_norm_u16, scaled_nv, scaled_other, best_s_eff


def accumulate_pooled_hessian(
    activations_list: list[np.ndarray],
    damp_frac: float = 0.01,
) -> np.ndarray:
    """Build pooled `[D, D]` float64 Hessian `H = X^T X + damp * I` across loop passes."""
    h_acc: np.ndarray | None = None
    n_tok = 0
    for x in activations_list:
        xf = np.asarray(x, dtype=np.float64)
        if xf.ndim != 2:
            xf = xf.reshape(-1, xf.shape[-1])
        prod = xf.T @ xf
        h_acc = prod if h_acc is None else (h_acc + prod)
        n_tok += xf.shape[0]
    if h_acc is None or n_tok == 0:
        raise ValueError("Need at least one non-empty activation batch")
    h_acc /= float(n_tok)
    diag_mean = float(np.mean(np.diag(h_acc)))
    damp = damp_frac * max(diag_mean, 1e-8)
    h_acc[np.diag_indices_from(h_acc)] += damp
    return h_acc


def quantize_mixed_layer_attn(
    named_tensors_u16: dict[str, np.ndarray],
    is_local: bool,
    awq_scales: np.ndarray | None = None,
    fouroversix_mae: bool = True,
) -> dict[str, object]:
    """Tier 2b mixed quantizer for one layer's attention block."""
    out: dict[str, object] = {}
    main_names = ["attn.wq_du.weight", "attn.gate_attn.weight", "attn.wk_dv.weight", "attn.wv_dv.weight"]
    sens_names = ["attn.wr_du.weight", "attn.attn_sink_proj.weight"]
    if not is_local:
        sens_names.extend(["attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj"])

    in_names = main_names + sens_names
    in_f32 = {k: bf16_u16_to_f32(named_tensors_u16[k]) for k in in_names if k in named_tensors_u16}

    if awq_scales is not None and is_local and "attn_norm.weight" in named_tensors_u16:
        ordered_keys = list(in_f32.keys())
        norm_new, scaled_list = fold_awq_into_rmsnorm(
            named_tensors_u16["attn_norm.weight"],
            [in_f32[k] for k in ordered_keys],
            awq_scales,
        )
        out["attn_norm.weight"] = norm_new
        for k, w in zip(ordered_keys, scaled_list):
            in_f32[k] = w

    for k in main_names:
        if k in in_f32:
            p, bs, gs = quantize_nvfp4_gptq(in_f32[k]) if fouroversix_mae else quantize_nvfp4(in_f32[k], fouroversix_mae=False)
            out[k] = Nvfp4LinearTensor(packed=p, block_scales=bs, global_scale=float(gs))

    if "attn.wo_ud.weight" in named_tensors_u16:
        wo_f = bf16_u16_to_f32(named_tensors_u16["attn.wo_ud.weight"])
        p, bs, gs = quantize_nvfp4_gptq(wo_f) if fouroversix_mae else quantize_nvfp4(wo_f, fouroversix_mae=False)
        out["attn.wo_ud.weight"] = Nvfp4LinearTensor(packed=p, block_scales=bs, global_scale=float(gs))

    for k in sens_names:
        if k in in_f32:
            c, s = quantize_fp8_per_row(in_f32[k])
            out[k] = PerRowFp8Tensor(codes=c, scales=s)

    return out


def reconstruction_mse(orig_u16: np.ndarray, quant_obj: PerRowFp8Tensor | Nvfp4LinearTensor) -> float:
    """Compute normalized relative L2 reconstruction error `||W - Q(W)||_2 / ||W||_2`."""
    w = bf16_u16_to_f32(orig_u16)
    if isinstance(quant_obj, PerRowFp8Tensor):
        wq = dequant_fp8_per_row(quant_obj.codes, quant_obj.scales)
    else:
        wq = dequant_nvfp4(quant_obj.packed, quant_obj.block_scales, quant_obj.global_scale)
    denom = float(np.linalg.norm(w))
    return float(np.linalg.norm(w - wq) / max(denom, 1e-12))

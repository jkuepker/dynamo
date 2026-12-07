"""WHT-128 INT4-g128 quantization & QAT primitives (spec §4.5, parity with `qw4_nd16_gemm_nax_i4`)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.common import dynamo_format as df  # noqa: E402


def rne_bf16_np(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 -> FP32 matching `nd16_rA` / `dq_rA` bit-for-bit."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    nan_mask = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    round_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    u = (u + round_bias) & np.uint32(0xFFFF0000)
    u[nan_mask] = np.uint32(0x7FC00000)
    return u.view(np.float32)


def pack_bf16_np(x: np.ndarray) -> bytes:
    """Serialize float32 array as raw uint16 BF16 bit patterns."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    nan_mask = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf = (u >> np.uint32(16)).astype(np.uint16)
    bf[nan_mask] = np.uint16(0x7FC0)
    return np.ascontiguousarray(bf).tobytes()


def fwht128_np(x: np.ndarray) -> np.ndarray:
    """Unnormalized 128-point Fast Walsh-Hadamard Transform along the last axis (in float64 -> float32)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % 128 != 0:
        raise ValueError(f"last dim must be divisible by 128, got {arr.shape[-1]}")
    orig_shape = arr.shape
    v = arr.reshape(-1, 128).copy()
    stride = 1
    while stride < 128:
        v = v.reshape(-1, 128 // (2 * stride), 2, stride)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        v = np.stack((a + b, a - b), axis=2).reshape(-1, 128)
        stride *= 2
    return v.reshape(orig_shape).astype(np.float32)


def quantize_wht_int4_g128(
    w_f32: np.ndarray,
    *,
    sign_seed: int = 0x5157344E44313600,
    sign_mode: int = 2,
    scale_dtype: str = "f16",
    rotate: bool = True,
    scale_override: np.ndarray | None = None,
) -> tuple[bytes, bytes, bytes, np.ndarray]:
    """Quantize [N, K] weights to DynamoQ WHT-INT4 (group size 128, LSB-first, `[-8, 7]`).

    Returns `(q_packed_bytes, scales_bytes, dynamo_meta_bytes, dequant_rot_f32)`.
    When `rotate=True`, transforms `W'' = fwht128(W * diag(sigma)) / 128.0`.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected 2D weight matrix, got {w.shape}")
    n, k = w.shape
    if k % 128 != 0:
        raise ValueError(f"K={k} must be a multiple of 128")

    if sign_mode == 2:
        signs = df.splitmix64_signs(sign_seed, k).astype(np.float32)
        w_signed = w * signs[None, :]
    elif sign_mode == 0:
        w_signed = w
    else:
        raise ValueError(f"quantize_wht_int4_g128 supports sign_mode 0 or 2, got {sign_mode}")

    w_rot = fwht128_np(w_signed) / 128.0 if rotate else w_signed
    groups = k // 128
    wg = w_rot.reshape(n, groups, 128)
    if scale_override is not None:
        s_ov = np.asarray(scale_override, dtype=np.float32)
        if s_ov.shape != (n, groups):
            raise ValueError(f"scale_override shape {s_ov.shape} != expected {(n, groups)}")
        s_min = 1e-4 if scale_dtype == "f16" else 1e-8
        s_raw = np.maximum(s_ov, s_min).astype(np.float32)
    else:
        maxabs = np.max(np.abs(wg), axis=-1)
        s_min = 1e-4 if scale_dtype == "f16" else 1e-8
        s_raw = np.maximum(maxabs / 7.0, s_min).astype(np.float32)

    if scale_dtype == "f16":
        s_q = s_raw.astype(np.float16).astype(np.float32)
        scales_bytes = np.ascontiguousarray(s_raw.astype(np.float16)).tobytes()
        dt_id = int(df.DTypeId.F16)
    elif scale_dtype == "bf16":
        s_q = rne_bf16_np(s_raw)
        scales_bytes = pack_bf16_np(s_raw)
        dt_id = int(df.DTypeId.BF16)
    else:
        raise ValueError(f"unsupported scale_dtype {scale_dtype!r}")

    q = np.clip(np.rint(wg / s_q[:, :, None]), -8, 7).astype(np.int8).reshape(n, k)
    q_bytes = df.pack_i4_lsb(q)
    meta = df.pack_dynamoq_meta(
        bits=4,
        scale_dtype=dt_id,
        rot_in_log2=7 if rotate else 0,
        rot_out_log2=0,
        sign_mode=sign_mode,
        pack_order=0,
        flags=df.DYNAMOQ_FLAG_SYMMETRIC | (df.DYNAMOQ_FLAG_WEIGHT_HAS_INV_B if rotate else 0),
        sign_seed=sign_seed if sign_mode == 2 else 0,
        sign_tensor_index=df.DYNAMOQ_NO_SIGN_TENSOR,
    )
    dequant_rot = (q.reshape(n, groups, 128).astype(np.float32) * s_q[:, :, None]).reshape(n, k)
    return q_bytes, scales_bytes, meta, dequant_rot


class _TorchQatFactory:
    """Lazy PyTorch WHT-INT4 QAT linear layer (`spec §4.5`: LSQ scale + STE on rne, unrotated BF16 A)."""

    @staticmethod
    def build_layer(in_features: int, out_features: int, sign_seed: int = 0) -> Any:
        import torch
        import torch.nn as nn

        class WhtInt4LinearQAT(nn.Module):
            def __init__(self, k_in: int, n_out: int, seed: int) -> None:
                super().__init__()
                if k_in % 128 != 0:
                    raise ValueError(f"in_features={k_in} must be divisible by 128")
                self.weight = nn.Parameter(torch.empty(n_out, k_in, dtype=torch.float32))
                nn.init.normal_(self.weight, std=0.02)
                self.register_buffer("signs", torch.from_numpy(df.splitmix64_signs(seed, k_in).astype(np.float32)))
                self.scale = nn.Parameter(torch.ones(n_out, k_in // 128, 1, dtype=torch.float32) * 0.01)

            def _fwht128_torch(self, x: Any) -> Any:
                v = x.reshape(*x.shape[:-1], -1, 128)
                h = 1
                while h < 128:
                    v = v.reshape(*v.shape[:-1], 128 // (2 * h), 2, h)
                    a = v[..., 0, :]
                    b = v[..., 1, :]
                    v = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], -1, 128)
                    h *= 2
                return v.reshape(x.shape)

            def forward(self, x: Any, *, qat_enabled: bool = True) -> Any:
                if not qat_enabled:
                    w_bf = self.weight.to(torch.bfloat16)
                    w_eff = self.weight + (w_bf.float() - self.weight).detach()
                    return torch.nn.functional.linear(x.to(torch.bfloat16).float(), w_eff).to(torch.bfloat16)
                w_f = self.weight
                w_rot = self._fwht128_torch(w_f * self.signs) / 128.0
                x_rot = self._fwht128_torch(x.to(torch.bfloat16).float() * self.signs).to(torch.bfloat16).float()
                g = w_rot.reshape(w_rot.shape[0], -1, 128)
                s_fp16 = self.scale.clamp(min=1e-4).to(torch.float16).float()
                s_eff = self.scale + (s_fp16 - self.scale).detach()
                q_real = g / s_eff
                q_int = torch.clamp(torch.round(q_real), -8.0, 7.0)
                q_ste = q_real + (q_int - q_real).detach()
                w_q = (q_ste * s_eff).reshape_as(w_rot)
                return torch.nn.functional.linear(x_rot, w_q).to(torch.bfloat16)

        return WhtInt4LinearQAT(in_features, out_features, sign_seed)


def make_wht_int4_qat_linear(in_features: int, out_features: int, sign_seed: int = 0) -> Any:
    """Create a PyTorch `WhtInt4LinearQAT` module (requires `torch`)."""
    return _TorchQatFactory.build_layer(in_features, out_features, sign_seed)

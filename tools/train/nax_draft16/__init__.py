"""Offline reference, WHT-INT4 QAT, distillation trainer, and `.dynamo` v2 packer for Qwen4 NAX-Draft-16."""

from .model import NaxDraft16Spec, nax_draft16_forward_np
from .qat import fwht128_np, pack_bf16_np, quantize_wht_int4_g128, rne_bf16_np
from .pack_nd16 import QW4_FLAG_DRAFTER_BUNDLE, build_shortlist_lut, pack_nax_draft16_bundle
from .train import (
    TapDumpShard,
    load_dynamo_embed_tokens,
    load_tap_dumps,
    nax_draft16_loss_np,
    train_from_taps,
)

__all__ = [
    "NaxDraft16Spec",
    "QW4_FLAG_DRAFTER_BUNDLE",
    "TapDumpShard",
    "build_shortlist_lut",
    "fwht128_np",
    "load_dynamo_embed_tokens",
    "load_tap_dumps",
    "nax_draft16_forward_np",
    "nax_draft16_loss_np",
    "pack_bf16_np",
    "pack_nax_draft16_bundle",
    "quantize_wht_int4_g128",
    "rne_bf16_np",
    "train_from_taps",
]

"""Layer-streaming rotated-Hessian capture (+ optional inline quantisation) with a strict `< 8 GiB` RAM budget.

Pipeline (spec §3.3 `capture_hessians.py`, exact Qwen4 layer math from `tools/eval/qwen4_reference.py` = [MC §0-§8]):

  * **Layers outermost, calibration sequences innermost.**  Only one layer's weights are resident at a time; the
    residual streams `X [n_seq, T, 4, 2048]` live in two ping-pong BF16 scratch files read/written with `pread`/`pwrite`
    (no `mmap`, so touched pages never inflate RSS).  The 114 GB BF16 shards are read tensor-by-tensor with `pread`.
  * Hessians are accumulated in **FP64 in rotated space**: `H~ = sum x~ x~^T`, `x~ = H_128^(+) (sigma * x)` computed
    directly from the BF16-exact activations the reference feeds to each linear (`nm.linear` is intercepted), so the
    rotated Hessian is identical to `H_b D_sigma H D_sigma H_b`.  Activation-rotation groups (`allocate.ACT_GROUP_CODE`)
    share one accumulator: `gdn_in` (qkv+z), `gdn_out`, `attn_in`, `attn_out`, `moe_in` (pool of the MoE input, also
    shared-expert gate/up), `shared_down`, `expert_down` (pool), `lm_head`.
  * Routed experts: per-expert `H_e` come from a second, expert-group-wise scan over the spilled MoE inputs
    (`--expert-group`, chosen by the RAM planner), then blended with the pool
    `H_e <- (n_e H_e + tau H_pool)/(n_e + tau)` (`tau = 4096`, on per-token averages), so cold experts fall back to the pool.
  * Layer-1 PLE (`ple_layer_ids = [2]`): only the 16 active n-gram rows per token are gathered (`pread` of 256 B rows);
    the 41 GB table is never loaded.
  * `--quantize-inline`: at the end of every layer the dense linears and all experts are LDLQ/GPTQ-quantised (formats
    from `allocate.plan_formats`) and emitted as a layer shard (`pack_dynamoq.write_shard`); every Hessian, weight and
    activation buffer of that layer is then freed.  `pack_dynamoq --shards DIR` assembles the bundle.
  * `RamGuard` raises `MemoryError` if RSS crosses the budget; `plan_ram` refuses to start when the *predicted* peak
    does not fit.  Peak RSS is reported at the end.

Scratch disk need: `2 * n_seq * T * 4 * D * 2 B` (residual ping-pong) + `n_seq * T * (D * 2 + 12 * k) B` (MoE spill).

CLI: `python -m tools.packers.qwen4.dynamoq.capture_hessians MODEL_DIR --corpus CORPUS_DIR --scratch SCRATCH
      --out OUT [--quantize-inline --shards SHARDS] [--expert-group N|auto] [--ram-gib 8] [--tau 4096]`
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from tools.common import dtypes as dt
from tools.packers.qwen4 import ple_pack
from tools.packers.qwen4 import pack_qwen4 as pq

from . import allocate as al
from . import gptq_ldlq as gq
from . import pack_dynamoq as pd
from . import wht

try:  # torch + the HF-eager reference are only needed to *run* a capture, not to import this module
    import torch
    from tools.eval import qwen4_reference as qr

    HAVE_TORCH = True
except Exception:  # pragma: no cover - exercised only where torch is missing
    torch = None  # type: ignore[assignment]
    qr = None  # type: ignore[assignment]
    HAVE_TORCH = False

GIB = 1 << 30
DEFAULT_TAU = 4096
CHUNK_ROWS = 4096
DENSE_GROUPS = {"gdn_qkv": "gdn_in", "gdn_z": "gdn_in", "gdn_out": "gdn_out", "attn_q": "attn_in", "attn_o": "attn_out",
                "shared_gate": "moe_in", "shared_up": "moe_in", "shared_down": "shared_down"}
RECORDED_ROLES = {"gdn_qkv": "gdn_in", "gdn_out": "gdn_out", "attn_q": "attn_in", "attn_o": "attn_out"}


# ---------------------------------------------------------------------------
# RAM safety
# ---------------------------------------------------------------------------
def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def current_rss_bytes() -> int:
    try:
        import psutil  # type: ignore[import-not-found]

        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return peak_rss_bytes()


class RamGuard:
    """Hard budget on process RSS (default 8 GiB).  `check()` is called after every sequence / expert group."""

    def __init__(self, budget_gib: float = 8.0, enforce: bool = True):
        self.budget = int(budget_gib * GIB)
        self.enforce = enforce
        self.peak = 0

    def check(self, tag: str = "") -> int:
        rss = current_rss_bytes()
        self.peak = max(self.peak, rss)
        if self.enforce and rss > self.budget:
            raise MemoryError(f"RSS {rss / GIB:.2f} GiB exceeds the {self.budget / GIB:.2f} GiB budget at {tag}")
        return rss


def plan_ram(tc: Mapping[str, Any], *, seq_len: int, expert_group: int, row_batch: int = 8192) -> dict[str, int]:
    """Predicted peak RSS components (bytes) for one capture of this config (conservative upper bounds)."""
    D, E = int(tc["hidden_size"]), int(tc["num_experts"])
    I, Is = int(tc["moe_intermediate_size"]), int(tc["shared_expert_intermediate_size"])
    hc, V = int(tc["hc_count"]), int(tc["vocab_size"])
    Hv, dv = int(tc["linear_num_value_heads"]), int(tc["linear_value_head_dim"])
    Hq, hd = int(tc["num_attention_heads"]), int(tc["head_dim"])
    Hk, dk = int(tc["linear_num_key_heads"]), int(tc["linear_key_head_dim"])
    conv = 2 * Hk * dk + Hv * dv
    kout = max(Hv * dv, Hq * hd)
    kmax = max(D, kout)
    r = int(tc.get("hc_lowrank", 256))
    comp: dict[str, int] = {}
    comp["interpreter+torch"] = int(0.7 * GIB)
    comp["dense_hessians"] = 8 * (2 * D * D + kout * kout + I * I + Is * Is) + 8 * kmax * kmax          # + syrk temp
    comp["gram_chunk"] = 8 * CHUNK_ROWS * kmax * 2
    comp["dense_weights_f32"] = 4 * (conv * D + 2 * Hv * dv * D + 2 * Hq * hd * D + 3 * Is * D) + 4 * hc * hc * D * r * 4
    comp["expert_weights_bf16"] = 2 * E * 3 * I * D                                                # per-layer cache
    comp["activations"] = seq_len * hc * D * 4 * 10 + Hq * 512 * seq_len * 4 * 4
    comp["expert_group_hessians"] = expert_group * 8 * (D * D + I * I)
    comp["expert_group_f32"] = expert_group * 3 * I * D * 4
    comp["quant_temp"] = 8 * max(conv, V // 30) * D * 4 + 8 * row_batch * D * 3
    comp["total"] = sum(comp.values())
    return comp


def choose_expert_group(tc: Mapping[str, Any], *, seq_len: int, budget_gib: float = 8.0, margin: float = 0.80) -> int:
    E = int(tc["num_experts"])
    for g in sorted({E, 128, 64, 32, 16, 8, 4, 2, 1}, reverse=True):
        if g <= E and plan_ram(tc, seq_len=seq_len, expert_group=g)["total"] <= margin * budget_gib * GIB:
            return g
    raise MemoryError(f"no expert group size fits {budget_gib} GiB for this config (planner total too large)")


# ---------------------------------------------------------------------------
# Hessians
# ---------------------------------------------------------------------------
class HessianAccumulator:
    """FP64 `H~ = sum x~ x~^T` for one activation-rotation group (`x~ = H_128^(+)(sigma * x)`)."""

    def __init__(self, K: int, seed: int, block: int = 128):
        self.K, self.seed, self.block = int(K), int(seed), int(block)
        self.H = np.zeros((self.K, self.K), dtype=np.float64)
        self.n = 0

    def add(self, x: Any) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.K:
            raise ValueError(f"expected [T, {self.K}], got {x.shape}")
        for a in range(0, x.shape[0], CHUNK_ROWS):
            xt = wht.rotate_acts_wht(x[a:a + CHUNK_ROWS], self.block, self.seed)
            self.H += xt.T @ xt
        self.n += x.shape[0]

    def mean(self) -> np.ndarray:
        return self.H / max(1, self.n)


def rotated_gram(x: np.ndarray, seed: int, block: int = 128) -> np.ndarray:
    xt = wht.rotate_acts_wht(x, block, seed)
    return xt.T @ xt


def blend_hessian(H_e_sum: np.ndarray, n_e: int, H_pool_mean: np.ndarray, tau: float = DEFAULT_TAU) -> np.ndarray:
    """`H_e <- (n_e Hbar_e + tau Hbar_pool) / (n_e + tau)` with `Hbar_e = H_e_sum / n_e` (so `n_e = 0` -> the pool)."""
    return (H_e_sum + tau * H_pool_mean) / (n_e + tau)


# ---------------------------------------------------------------------------
# Disk-backed fixed-record arrays (pread / pwrite: no mmap, no RSS growth)
# ---------------------------------------------------------------------------
class Scratch:
    def __init__(self, path: str | os.PathLike[str], n_rec: int, rec_shape: Sequence[int], dtype: Any):
        self.path, self.n, self.shape, self.dtype = Path(path), int(n_rec), tuple(rec_shape), np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        os.ftruncate(self.fd, self.nbytes * self.n)

    def read(self, i: int) -> np.ndarray:
        b = os.pread(self.fd, self.nbytes, i * self.nbytes)
        if len(b) != self.nbytes:
            raise IOError(f"{self.path}: short read at record {i}")
        return np.frombuffer(b, self.dtype).reshape(self.shape)

    def write(self, i: int, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=self.dtype)
        if a.shape != self.shape:
            raise ValueError(f"{self.path}: record shape {a.shape} != {self.shape}")
        if os.pwrite(self.fd, a.tobytes(), i * self.nbytes) != self.nbytes:
            raise IOError(f"{self.path}: short write at record {i}")

    def close(self, unlink: bool = False) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        if unlink and self.path.exists():
            self.path.unlink()


def _bf16_to_torch(u16: np.ndarray) -> "torch.Tensor":
    return torch.from_numpy(dt.bf16_u16_to_f32(u16).copy())


# ---------------------------------------------------------------------------
# Streaming weight source (duck-types qwen4_reference.WeightSource for the methods the layer code calls)
# ---------------------------------------------------------------------------
class StreamingWeights:
    def __init__(self, model_dir: str | os.PathLike[str], *, allow_fp8_source: bool = False):
        self.ck = pq.scan_checkpoint(model_dir)
        self.reader = pd.SourceReader(self.ck, allow_fp8_source=allow_fp8_source)
        self.config = self.ck.config
        self.t = self.reader.t
        assert self.t is not None
        self._f32: dict[str, np.ndarray] = {}
        self._u16: dict[str, np.ndarray] = {}
        self._shards = {ss.prefix: ss.names for ss in ple_pack.collect_ple_shards(self.t).values()}

    def begin_layer(self) -> None:
        self._f32.clear()
        self._u16.clear()
        gc.collect()

    def has(self, name: str) -> bool:
        return name in self.t

    def get(self, name: str) -> np.ndarray:
        a = self._f32.get(name)
        if a is None:
            a = self._f32[name] = self.reader.f32(name)
        return a

    def rows(self, name: str, idx: np.ndarray) -> np.ndarray:
        s = self.t[name]
        idx = np.asarray(idx, dtype=np.int64).ravel()
        isz = pq.ST_ITEMSIZE[s.dtype]
        rb = int(np.prod(s.shape[1:], dtype=np.int64)) * isz
        uniq, inv = np.unique(idx, return_inverse=True)
        blob = np.empty((len(uniq), rb), dtype=np.uint8)
        fd = os.open(s.path, os.O_RDONLY)
        try:
            for j, r in enumerate(uniq):
                b = os.pread(fd, rb, s.offset + int(r) * rb)
                if len(b) != rb:
                    raise IOError(f"{name}: short read of row {int(r)}")
                blob[j] = np.frombuffer(b, np.uint8)
        finally:
            os.close(fd)
        dec = pd.decode_raw(s.dtype, (len(uniq),) + tuple(s.shape[1:]), blob.tobytes())
        return dec[inv].reshape((len(idx),) + tuple(s.shape[1:]))

    def expert(self, name: str) -> np.ndarray:
        """FP32 routed-expert weight.  BF16 sources are cached as raw `uint16` (half the RAM) and widened per call."""
        s = self.t[name]
        if s.dtype == "BF16":
            u = self._u16.get(name)
            if u is None:
                u = self._u16[name] = np.frombuffer(self.reader.raw(name), "<u2").reshape(s.shape)
            return dt.bf16_u16_to_f32(u)
        a = self._f32.get(name)
        if a is None:
            a = self._f32[name] = self.reader.linear_f32(name)  # FP8 only behind allow_fp8_source
        return a

    def ple_scale(self, layer_prefix: str) -> float | None:
        n = layer_prefix + ple_pack.PLE_SCALE_SUFFIX
        return ple_pack.decode_weight_scale(self.reader.raw(n), expect_bits=None) if self.has(n) else None

    def ple_rows(self, layer_prefix: str, rows: np.ndarray) -> np.ndarray:
        """Decoded rows (BF16 values, or unscaled E4M3 codes) of the **active** n-gram ids only."""
        names = self._shards[layer_prefix + "ple.ple_embedding.ngram_embedding"]
        shard_rows, hd = self.t[names[0]].shape
        flat = np.asarray(rows, dtype=np.int64).ravel()
        out = np.empty((flat.size, hd), dtype=np.float32)
        sh, loc = np.divmod(flat, shard_rows)
        for s in np.unique(sh):
            m = sh == s
            out[m] = self.rows(names[int(s)], loc[m])
        return out.reshape(tuple(np.shape(rows)) + (hd,))


# ---------------------------------------------------------------------------
# Capture model (HF-eager reference with intercepted linears and a hooked MoE)
# ---------------------------------------------------------------------------
@dataclass
class LayerCtx:
    layer: int
    acc: dict[str, HessianAccumulator] = field(default_factory=dict)
    seq: int = 0
    moe_in: Scratch | None = None
    route_ids: Scratch | None = None
    route_w: Scratch | None = None
    counts: np.ndarray | None = None


if HAVE_TORCH:

    class CaptureNumerics(qr.Numerics):
        def __init__(self, owner: "CaptureReference"):
            super().__init__("bf16")
            self.owner, self.names, self.keep = owner, {}, []

        def register(self, t: "torch.Tensor", name: str) -> None:
            self.names[id(t)] = name
            self.keep.append(t)  # strong ref: ids stay unique until reset()

        def reset(self) -> None:
            self.names.clear()
            self.keep.clear()

        def linear(self, x, w):  # type: ignore[override]
            name = self.names.get(id(w))
            if name is not None:
                self.owner.on_linear(name, x)
            return super().linear(x, w)

    class CaptureReference(qr.Qwen4Reference):
        """`Qwen4Reference` (mode `bf16`, `moe_sum="hf"`) + Hessian hooks.  Math is the reference's, unmodified."""

        def __init__(self, weights: StreamingWeights, config: Mapping[str, Any], base_seed: int):
            super().__init__(weights, config, mode="bf16", attn="eager", moe_sum="hf", gdn="chunk")
            self.nm = CaptureNumerics(self)
            self.base_seed = base_seed
            self.ctx: LayerCtx | None = None

        # BF16 sources have no FP8 scale / the I64 buffers are optional in tests ------------------------------
        def _check_ple_buffers(self) -> None:
            g = self.cfg.ple
            self.ple_scale = None
            if g is None:
                return
            lp = g.layer_prefix()
            if all(self.w.has(lp + s) for s in ple_pack.PLE_BUFFER_SUFFIXES):
                bufs = [self.w.get(lp + s).astype(np.int64) for s in ple_pack.PLE_BUFFER_SUFFIXES]
                ple_pack.assert_ple_buffers(g, *bufs)
            self.ple_scale = self.w.ple_scale(lp)

        def ple_rows_bf16(self, ids, ctx=None):  # type: ignore[override]
            g = self.cfg.ple
            assert g is not None
            rows = ple_pack.ple_row_ids(ids, g, ctx)
            vals = torch.from_numpy(self.w.ple_rows(g.layer_prefix(), rows)).to(torch.float32)
            if self.ple_scale is not None:  # FP8 table (tiny fixture only): exact product, one BF16 rounding
                vals = vals * torch.tensor(self.ple_scale, dtype=torch.float32)
            E = self.nm.rA(vals)
            return rows, E.reshape(len(ids), g.embed_dim).to(self.nm.dtype)

        def W(self, name: str) -> "torch.Tensor":  # type: ignore[override]
            t = self.nm.t(self.w.get(name))
            self.nm.register(t, name)
            return t

        # ---- hooks -----------------------------------------------------------------------------------------
        def _seed(self, group: str) -> int:
            assert self.ctx is not None
            return wht.derive_seed(self.base_seed, self.ctx.layer, al.ACT_GROUP_CODE[group])

        def _acc(self, group: str, K: int) -> HessianAccumulator:
            assert self.ctx is not None
            a = self.ctx.acc.get(group)
            if a is None:
                a = self.ctx.acc[group] = HessianAccumulator(K, self._seed(group))
            return a

        def on_linear(self, name: str, x: "torch.Tensor") -> None:
            if self.ctx is None:
                return
            role = al.classify(name)
            group = RECORDED_ROLES.get(role.role)
            if group is None or role.layer != self.ctx.layer or role.is_mtp:
                return
            self._acc(group, x.shape[-1]).add(x.reshape(-1, x.shape[-1]).double().numpy())

        def moe(self, x: "torch.Tensor", p: str, dumps):  # type: ignore[override]
            """`Qwen4Reference.moe` verbatim + spill of (x_in, routing) and the pooled MoE Hessians."""
            nm, c = self.nm, self.cfg
            ctx = self.ctx
            logits = nm.linear(x, self.W(p + "gate.weight"))
            probs = torch.softmax(logits, dim=-1)
            order = torch.sort(probs.to(torch.float64), dim=-1, descending=True, stable=True).indices[:, : c.top_k]
            topv = torch.gather(probs, 1, order)
            w = nm.rA(topv / topv.sum(-1, keepdim=True)) if c.norm_topk_prob else nm.rA(topv)
            if ctx is not None:
                self._acc("moe_in", x.shape[-1]).add(x.double().numpy())
                ctx.moe_in.write(ctx.seq, dt.f32_to_bf16_u16(x.numpy()))
                ctx.route_ids.write(ctx.seq, order.numpy().astype(np.int16))
                ctx.route_w.write(ctx.seq, w.numpy())
            acc = torch.zeros_like(x)
            for e in sorted(set(order.flatten().tolist())):
                rows, slot = (order == e).nonzero(as_tuple=True)
                xe = x[rows]
                ep = f"{p}experts.{e}."
                gp = nm.rA(xe @ nm.t(self.w.expert(ep + "gate_proj.weight")).T)
                up = nm.rA(xe @ nm.t(self.w.expert(ep + "up_proj.weight")).T)
                h = nm.rA(nm.rA(torch.nn.functional.silu(gp)) * up)
                d = nm.rA(h @ nm.t(self.w.expert(ep + "down_proj.weight")).T)
                y = nm.rA(d * w[rows, slot][:, None])
                upd = acc[rows] + y
                acc[rows] = nm.rA(upd) if self.moe_sum == "hf" else upd
                if ctx is not None:
                    self._acc("expert_down", h.shape[-1]).add(h.double().numpy())
                    ctx.counts[e] += int(rows.numel())
            sg = nm.linear(x, self.W(p + "shared_expert.gate_proj.weight"))
            su = nm.linear(x, self.W(p + "shared_expert.up_proj.weight"))
            hs = nm.rA(nm.rA(torch.nn.functional.silu(sg)) * su)
            if ctx is not None:
                self._acc("shared_down", hs.shape[-1]).add(hs.double().numpy())
            s = nm.linear(hs, self.W(p + "shared_expert.down_proj.weight"))
            sig = nm.rA(torch.sigmoid(nm.linear(x, self.W(p + "shared_expert_gate.weight"))))
            return nm.rA(acc + nm.rA(sig * s))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
class HessianCapture:
    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        tokens: np.ndarray,
        scratch_dir: str | os.PathLike[str],
        out_dir: str | os.PathLike[str],
        *,
        quantize_inline: bool = False,
        shards_dir: str | os.PathLike[str] | None = None,
        formats: Mapping[str, al.Fmt] | None = None,
        routed_bits: int = 4,
        tau: float = DEFAULT_TAU,
        expert_group: int | str = "auto",
        ram_gib: float = 8.0,
        enforce_ram: bool = True,
        base_seed: int = pd.DEFAULT_BASE_SEED,
        backend: str | None = None,
        device: str = "cpu",
        allow_fp8_source: bool = False,
        save_dense_hessians: bool = True,
        pool_expert_hessian: bool = False,
        corpus_sha256: str | None = None,
        log: Any = None,
        profile: str = "v1",
        lm_head_bits: int = 8,
        down_i4_layers: Sequence[int] | None = None,
    ):
        al.check_profile(profile, lm_head_bits, routed_bits, None, down_i4_layers)
        self.profile = profile
        self.plan_key = [profile, int(lm_head_bits), al.resolve_down_i4_layers(profile, down_i4_layers)]
        self.plan_key = json.loads(json.dumps(self.plan_key))  # JSON shape, comparable with progress.json
        if not HAVE_TORCH:
            raise RuntimeError("capture_hessians needs torch (the HF-eager reference math)")
        torch.set_grad_enabled(False)
        self.tokens = np.asarray(tokens, dtype=np.int32)
        self.n_seq, self.T = self.tokens.shape
        self.scratch, self.out = Path(scratch_dir), Path(out_dir)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.quantize_inline = quantize_inline
        self.shards_dir = Path(shards_dir) if shards_dir else self.out / "shards"
        self.tau, self.base_seed, self.backend, self.device = float(tau), base_seed, backend, device
        self.save_dense = save_dense_hessians
        self.pool_expert_hessian = bool(pool_expert_hessian)
        self.corpus_sha256 = corpus_sha256
        self.log = log or (lambda *a: print(*a, file=sys.stderr, flush=True))
        self.guard = RamGuard(ram_gib, enforce_ram)
        self.weights = StreamingWeights(model_dir, allow_fp8_source=allow_fp8_source)
        self.reader = self.weights.reader
        self.tc = self.weights.ck.text_config
        self.ref = CaptureReference(self.weights, self.weights.config, base_seed)
        self.cfg = self.ref.cfg
        if self.pool_expert_hessian:
            expert_group = 1
        elif expert_group == "auto":
            expert_group = choose_expert_group(self.tc, seq_len=self.T, budget_gib=ram_gib)
        self.expert_group = int(expert_group)
        self.plan = plan_ram(self.tc, seq_len=self.T, expert_group=self.expert_group)
        if enforce_ram and self.plan["total"] > ram_gib * GIB:
            raise MemoryError(f"predicted peak {self.plan['total'] / GIB:.2f} GiB exceeds {ram_gib} GiB: {self.plan}")
        names = [n for n in self.weights.t if not n.startswith(pq.VISUAL_PREFIX) and not n.startswith(pq.MTP_PREFIX)
                 and not ple_pack.PLE_SHARD_RE.match(n)]
        self.fmts = al.plan_formats({n: tuple(self.weights.t[n].shape) for n in names}, routed_bits=routed_bits,
                                    overrides=formats, profile=profile, lm_head_bits=lm_head_bits,
                                    down_i4_layers=down_i4_layers)
        self.D, self.hc, self.k = self.cfg.hidden_size, self.cfg.hc_count, self.cfg.top_k
        self._check_disk()
        self.res = [Scratch(self.scratch / f"resid{i}.bin", self.n_seq, (self.T, self.hc, self.D), np.uint16)
                    for i in (0, 1)]
        self.moe_in = Scratch(self.scratch / "moe_in.bin", self.n_seq, (self.T, self.D), np.uint16)
        self.route_ids = Scratch(self.scratch / "route_ids.bin", self.n_seq, (self.T, self.k), np.int16)
        self.route_w = Scratch(self.scratch / "route_w.bin", self.n_seq, (self.T, self.k), np.float32)
        self.shard_tags: list[str] = []
        self.stats: dict[str, Any] = {"layers": {}}

    # -- bookkeeping --------------------------------------------------------------------------------------------
    def _check_disk(self) -> None:
        need = 2 * self.n_seq * self.T * self.hc * self.D * 2 + self.n_seq * self.T * (self.D * 2 + 6 * self.k)
        free = shutil.disk_usage(self.scratch).free
        if free < need * 1.05:
            raise OSError(f"scratch needs {need / GIB:.1f} GiB, only {free / GIB:.1f} GiB free at {self.scratch}")

    def _progress_path(self) -> Path:
        return self.out / "progress.json"

    def _write_progress(self, layers_done: int) -> None:
        tmp = self._progress_path().with_suffix(".tmp")
        tmp.write_text(json.dumps({"layers_done": layers_done, "n_seq": self.n_seq, "seq_len": self.T,
                                   "corpus_sha256": self.corpus_sha256, "base_seed": self.base_seed,
                                   "plan": self.plan_key, "stats": self.stats}))
        os.replace(tmp, self._progress_path())

    def _write_shard(self, tag: str, tensors: Sequence["pd.DqTensor"]) -> None:
        if self.profile != "v1":  # lets the packer reject a shard planned for another profile
            for t in tensors:
                t.stats["profile"] = self.profile
        pd.write_shard(self.shards_dir, tag, tensors)
        self.shard_tags.append(tag)

    def _quantize_expert(self, prefix: str, e: int, solve: Mapping[str, tuple[Any, Any]]) -> list["pd.DqTensor"]:
        """LDLQ of one routed expert (`solve[proj] = (H, factor)`).  The loader requires gate and up to share the scale
        dtype, so a disagreeing pair is re-solved in BF16 here, while the Hessian is still at hand (the packer could
        only do it from `--hessians`, or by RTN)."""
        done: dict[str, pd.DqTensor] = {}

        def one(proj: str, scale_dtype: str = "auto") -> None:
            n = f"{prefix}{e}.{proj}_proj.weight"
            role = al.classify(n)
            fmt = self.fmts.get(n, al.FMT_BF16)
            if not fmt.rotated:
                return
            H, factor = solve[proj]
            ql = pd.quantize_linear(pd.source_rows_fn(self.reader, n), tuple(self.weights.t[n].shape), fmt,
                                    seed=pd.seed_for(role, self.base_seed), H=H, factor=factor,
                                    backend=self.backend, device=self.device, scale_dtype=scale_dtype)
            done[proj] = pd.dq_tensor_for(n, ql, role, base_seed=self.base_seed, num_layers=self.cfg.num_layers)

        for proj in ("gate", "up", "down"):
            one(proj)
        g, u = done.get("gate"), done.get("up")
        if g and u and g.quant_kind == u.quant_kind and g.stats["scale_dtype"] != u.stats["scale_dtype"]:
            one("gate" if g.stats["scale_dtype"] != gq.SCALE_BF16 else "up", gq.SCALE_BF16)
        return list(done.values())

    def _tag(self, layer: int) -> str:
        return f"L{layer:02d}"

    # -- residual init ------------------------------------------------------------------------------------------
    def init_residual(self) -> None:
        for s in range(self.n_seq):
            emb = self.ref.nm.t(self.weights.rows(pq.LM + "embed_tokens.weight", self.tokens[s]))
            X = emb[:, None, :].repeat(1, self.hc, 1)
            self.res[0].write(s, dt.f32_to_bf16_u16(X.numpy()))
            self.guard.check("init")

    # -- one layer ----------------------------------------------------------------------------------------------
    def run_layer(self, layer: int) -> None:
        t0 = time.time()
        c, ref = self.cfg, self.ref
        prefix = f"{pq.LM}layers.{layer}."
        ltype = c.layer_types[layer]
        self.weights.begin_layer()
        ctx = LayerCtx(layer, moe_in=self.moe_in, route_ids=self.route_ids, route_w=self.route_w,
                       counts=np.zeros(c.num_experts, dtype=np.int64))
        ref.ctx = ctx
        src, dst = self.res[layer % 2], self.res[(layer + 1) % 2]
        ple_layer = c.ple.ple_layer_id if c.ple is not None else -1
        pos = torch.arange(self.T)
        for s in range(self.n_seq):
            ctx.seq = s
            ref.nm.reset()
            X = _bf16_to_torch(src.read(s))
            X = ref.decoder_layer(X, prefix, ltype, pos, None, self.tokens[s].tolist(), ple=(layer == ple_layer))
            dst.write(s, dt.f32_to_bf16_u16(X.numpy()))
            del X
            self.guard.check(f"L{layer} seq {s}")
        ref.nm.reset()
        ref.ctx = None
        tensors = self._finish_dense(layer, ctx) if self.quantize_inline else []
        if self.save_dense:
            self._save_dense(layer, ctx)
        tensors += self._expert_phase(layer, ctx)
        if self.quantize_inline:
            self._write_shard(self._tag(layer), tensors)
        n_active = int((ctx.counts > 0).sum())
        self.stats["layers"][str(layer)] = {
            "seconds": round(time.time() - t0, 1), "peak_rss_gib": round(max(self.guard.peak, peak_rss_bytes()) / GIB, 3),
            "tokens_routed": int(ctx.counts.sum()), "active_experts": n_active,
            "h_error": float(sum(t.stats.get("h_error") or 0.0 for t in tensors)) if tensors else None}
        del ctx, tensors
        self.weights.begin_layer()
        self._write_progress(layer + 1)
        self.log(f"layer {layer:2d} done in {time.time() - t0:6.1f}s  rss peak {self.guard.peak / GIB:.2f} GiB")

    def _dense_names(self, layer: int) -> list[str]:
        pre = f"{pq.LM}layers.{layer}."
        return sorted((n for n in self.weights.t if n.startswith(pre) and al.classify(n).role in DENSE_GROUPS),
                      key=pq.natural_key)

    def _save_dense(self, layer: int, ctx: LayerCtx) -> None:
        d = self.out / "hessians"
        d.mkdir(parents=True, exist_ok=True)
        for g, a in ctx.acc.items():
            np.save(d / f"L{layer}.{g}.npy", a.mean())

    def _finish_dense(self, layer: int, ctx: LayerCtx) -> list["pd.DqTensor"]:
        out: list[pd.DqTensor] = []
        factors: dict[str, gq.HessianFactor | None] = {}
        for n in self._dense_names(layer):
            role = al.classify(n)
            fmt = self.fmts.get(n, al.FMT_BF16)
            if not fmt.rotated:
                continue
            g = DENSE_GROUPS[role.role]
            acc = ctx.acc.get(g)
            H = acc.mean() if acc is not None and acc.n else None
            if g not in factors:
                factors[g] = gq.prepare_hessian(H, backend=self.backend or gq.default_backend(),
                                                device=self.device) if H is not None else None
            shape = tuple(self.weights.t[n].shape)
            ql = pd.quantize_linear(pd.source_rows_fn(self.reader, n), shape, fmt, seed=pd.seed_for(role, self.base_seed),
                                    H=H, factor=factors[g], backend=self.backend, device=self.device)
            out.append(pd.dq_tensor_for(n, ql, role, base_seed=self.base_seed, num_layers=self.cfg.num_layers))
            self.guard.check(f"quantize {n}")
        return out

    def _expert_phase(self, layer: int, ctx: LayerCtx) -> list["pd.DqTensor"]:
        """Per-expert `H_e` in expert groups (bounded RAM), blend with the pool, quantise inline."""
        c, ref = self.cfg, self.ref
        E, I, D = c.num_experts, c.moe_inter, self.D
        pool_in, pool_dn = ctx.acc.get("moe_in"), ctx.acc.get("expert_down")
        out: list[pd.DqTensor] = []
        if pool_in is None or pool_dn is None:
            return out
        Hin_pool, Hdn_pool = pool_in.mean(), pool_dn.mean()
        seed_in = wht.derive_seed(self.base_seed, layer, al.ACT_GROUP_CODE["moe_in"])
        seed_dn = wht.derive_seed(self.base_seed, layer, al.ACT_GROUP_CODE["expert_down"])
        prefix = f"{pq.LM}layers.{layer}.mlp.experts."
        if self.pool_expert_hessian:
            if not self.quantize_inline:
                return out
            from concurrent.futures import ThreadPoolExecutor

            fac_in = gq.prepare_hessian(Hin_pool, backend=self.backend or gq.default_backend(), device=self.device)
            fac_dn = gq.prepare_hessian(Hdn_pool, backend=self.backend or gq.default_backend(), device=self.device)

            solve = {"gate": (Hin_pool, fac_in), "up": (Hin_pool, fac_in), "down": (Hdn_pool, fac_dn)}
            _quant_expert = partial(self._quantize_expert, prefix, solve=solve)

            workers = min(8, os.cpu_count() or 4)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for loc in pool.map(_quant_expert, range(E)):
                    out.extend(loc)
            self.guard.check(f"L{layer} pool experts done")
            del solve, _quant_expert, fac_in, fac_dn, Hin_pool, Hdn_pool
            gc.collect()
            self.guard.check(f"L{layer} pool experts free")
            return out
        for g0 in range(0, E, self.expert_group):
            g1 = min(E, g0 + self.expert_group)
            n = g1 - g0
            Hin = np.zeros((n, D, D))
            Hdn = np.zeros((n, I, I))
            W = {}
            for e in range(g0, g1):
                W[e] = tuple(ref.nm.t(self.weights.expert(f"{prefix}{e}.{p}_proj.weight")) for p in ("gate", "up", "down"))
            for s in range(self.n_seq):
                ids = ctx.route_ids.read(s)
                if not np.any((ids >= g0) & (ids < g1)):
                    continue
                x = _bf16_to_torch(ctx.moe_in.read(s))
                for e in range(g0, g1):
                    rows = np.nonzero((ids == e).any(axis=1))[0]
                    if rows.size == 0:
                        continue
                    wg, wu, _ = W[e]
                    xe = x[torch.from_numpy(rows)]
                    gp = ref.nm.rA(xe @ wg.T)
                    up = ref.nm.rA(xe @ wu.T)
                    h = ref.nm.rA(ref.nm.rA(torch.nn.functional.silu(gp)) * up)
                    Hin[e - g0] += rotated_gram(xe.double().numpy(), seed_in)
                    Hdn[e - g0] += rotated_gram(h.double().numpy(), seed_dn)
                self.guard.check(f"L{layer} experts {g0}:{g1} seq {s}")
            if self.quantize_inline:
                for e in range(g0, g1):
                    ne = int(ctx.counts[e])
                    H_in = blend_hessian(Hin[e - g0], ne, Hin_pool, self.tau)
                    H_dn = blend_hessian(Hdn[e - g0], ne, Hdn_pool, self.tau)
                    fac_in = gq.prepare_hessian(H_in, backend=self.backend or gq.default_backend(), device=self.device)
                    out.extend(self._quantize_expert(
                        prefix, e, {"gate": (H_in, fac_in), "up": (H_in, fac_in), "down": (H_dn, None)}))
            del Hin, Hdn, W
            gc.collect()
            self.guard.check(f"L{layer} experts {g0}:{g1}")
        return out

    # -- head: lm_head Hessian + quantisation -----------------------------------------------------------------------
    def run_head(self, n_layers: int) -> None:
        ref = self.ref
        src = self.res[n_layers % 2]
        seed = wht.derive_seed(self.base_seed, 40, al.ACT_GROUP_CODE["lm_head"])
        acc = HessianAccumulator(self.D, seed)
        for s in range(self.n_seq):
            X = _bf16_to_torch(src.read(s))
            h, _ = ref.hc_read(X, pq.LM + "hyper_connection_mixer.", inject=False)
            acc.add(h.double().numpy())
            self.guard.check(f"head seq {s}")
        if self.save_dense:
            d = self.out / "hessians"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "lm_head.npy", acc.mean())
        if self.quantize_inline:
            fmt = self.fmts.get("lm_head.weight", al.FMT_BF16)
            if fmt.rotated:
                role = al.classify("lm_head.weight")
                shape = tuple(self.weights.t["lm_head.weight"].shape)
                ql = pd.quantize_linear(pd.source_rows_fn(self.reader, "lm_head.weight"), shape, fmt,
                                        seed=pd.seed_for(role, self.base_seed), H=acc.mean(), backend=self.backend,
                                        device=self.device)
                t = pd.dq_tensor_for("lm_head.weight", ql, role, base_seed=self.base_seed,
                                     num_layers=self.cfg.num_layers)
                self._write_shard("lm_head", [t])
                self.stats["lm_head"] = {"h_error": ql.h_error, "damp": ql.damp}
        self.log(f"lm_head done  rss peak {self.guard.peak / GIB:.2f} GiB")

    def run(self, *, stop_after_layer: int | None = None, resume: bool = False) -> dict[str, Any]:
        L = self.cfg.num_layers
        start = 0
        pp = self._progress_path()
        if resume and pp.exists():
            st = json.loads(pp.read_text())
            if (st.get("corpus_sha256") == self.corpus_sha256 and st.get("n_seq") == self.n_seq
                    and st.get("seq_len") == self.T and st.get("base_seed") == self.base_seed
                    and st.get("plan", ["v1", 8, None]) == self.plan_key):
                start = int(st["layers_done"])
                self.stats = st.get("stats", self.stats)
        if start == 0:
            self.init_residual()
        last = L if stop_after_layer is None else min(L, stop_after_layer + 1)
        for layer in range(start, last):
            self.run_layer(layer)
        if last == L:
            self.run_head(L)
        self.stats["peak_rss_gib"] = round(max(self.guard.peak, peak_rss_bytes()) / GIB, 3)
        self.stats["ram_plan_gib"] = round(self.plan["total"] / GIB, 3)
        self.stats["expert_group"] = self.expert_group
        (self.out / "capture_stats.json").write_text(json.dumps(self.stats, indent=1))
        return self.stats

    def close(self, remove_scratch: bool = False) -> None:
        for s in (*self.res, self.moe_in, self.route_ids, self.route_w):
            s.close(unlink=remove_scratch)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    from .calib_corpus import CalibCorpus

    ap = argparse.ArgumentParser(description="DynamoQ layer-streaming rotated-Hessian capture (< 8 GiB RAM)")
    ap.add_argument("model_dir")
    ap.add_argument("--corpus", required=True, help="dir written by calib_corpus (tokens.npy + manifest.json)")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize-inline", action="store_true")
    ap.add_argument("--shards", help="shard dir for --quantize-inline (default OUT/shards)")
    ap.add_argument("--formats-json")
    ap.add_argument("--routed-bits", type=int, default=4, choices=(2, 4, 8))
    ap.add_argument("--profile", default="v1", choices=al.PROFILES, help="format plan of --quantize-inline shards")
    ap.add_argument("--lm-head-bits", type=int, default=8, choices=al.LM_HEAD_BITS)
    ap.add_argument("--down-i4-range", type=al.parse_down_i4_range, metavar="LO:HI", help="v2 only (default 4:35)")
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--pool-expert-hessian", action="store_true")
    ap.add_argument("--expert-group", default="auto")
    ap.add_argument("--ram-gib", type=float, default=8.0)
    ap.add_argument("--no-enforce-ram", action="store_true")
    ap.add_argument("--base-seed", type=lambda s: int(s, 0), default=pd.DEFAULT_BASE_SEED)
    ap.add_argument("--backend", choices=("torch", "numpy"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-fp8-source", action="store_true")
    ap.add_argument("--max-seqs", type=int, help="use only the first N calibration sequences")
    ap.add_argument("--stop-after-layer", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--keep-scratch", action="store_true")
    a = ap.parse_args(argv)
    corpus = CalibCorpus.load(a.corpus)
    toks = corpus.tokens[: a.max_seqs] if a.max_seqs else corpus.tokens
    fmts = None
    if a.formats_json:
        fmts = {k: al.FORMATS[v] for k, v in json.loads(Path(a.formats_json).read_text()).items()}
    cap = HessianCapture(
        a.model_dir, toks, a.scratch, a.out, quantize_inline=a.quantize_inline, shards_dir=a.shards, formats=fmts,
        routed_bits=a.routed_bits, tau=a.tau, pool_expert_hessian=a.pool_expert_hessian,
        expert_group=a.expert_group if a.expert_group == "auto" else int(a.expert_group),
        ram_gib=a.ram_gib, enforce_ram=not a.no_enforce_ram, base_seed=a.base_seed, backend=a.backend, device=a.device,
        allow_fp8_source=a.allow_fp8_source, corpus_sha256=corpus.sha256(), profile=a.profile,
        lm_head_bits=a.lm_head_bits, down_i4_layers=a.down_i4_range)
    try:
        stats = cap.run(stop_after_layer=a.stop_after_layer, resume=a.resume)
    finally:
        cap.close(remove_scratch=not a.keep_scratch)
    print(json.dumps({k: v for k, v in stats.items() if k != "layers"}, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

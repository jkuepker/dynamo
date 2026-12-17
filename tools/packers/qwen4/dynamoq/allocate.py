"""DynamoQ tensor roles, §3.3 *Hard Precision Floor*, reference allocation and the Pareto / ILP allocator.

Single source of truth (imported by `capture_hessians.py` and `pack_dynamoq.py`) for:

  * `classify(name)`            tensor name -> `TensorRole` (role, layer, expert, activation-rotation group)
  * `default_format(role)`      the spec §3.3 reference allocation + hard precision floor (`profile="v1"`), the
                                `DynamoQ-Q4` preset (`profile="q4"`), the layer-allocated `DynamoQ-Q3` presets
                                (`profile="q3"` / `"q3-lite"`, INT2 middle-layer routed experts, `int2_layers`) or the
                                hybrid-down `DynamoQ-v2` preset (`profile="v2"`, INT4 middle-layer routed down,
                                `down_i4_layers`); `lm_head_bits` 8 | 4 in all of them
  * `reference_allocation(tc)`  the §3.3 byte table (sums to 20,397,042,202 B for the 35B text trunk; `profile=`
                                re-prices it for `q4` / `q3` / `q3-lite`)
  * `solve_allocation(...)`     multiple-choice knapsack over {BF16, WHT-INT8, WHT-INT4, WHT-INT2}:
                                exact ILP via `scipy.optimize.milp` (<= 10^4 groups) else convex-hull greedy by
                                `dKL / dbyte`; hard-floor groups are single-candidate (never relaxed)

Only NumPy is a hard dependency; SciPy is imported lazily by the ILP path.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

LM = "model.language_model."
MTP = "mtp."
WHT_BLOCK = 128

# ---------------------------------------------------------------------------
# Formats
# ---------------------------------------------------------------------------
KIND_BF16, KIND_INT8, KIND_INT4, KIND_INT2, KIND_ROW_INT4 = "bf16", "wht_int8", "wht_int4", "wht_int2", "row_int4"


@dataclass(frozen=True)
class Fmt:
    kind: str
    bits: int = 16
    group_size: int = 0

    @property
    def name(self) -> str:
        if self.kind == KIND_BF16:
            return "BF16"
        if self.kind == KIND_ROW_INT4:
            return "DynamoQ_Row_Int4"
        return f"WHT-INT{self.bits}-g{self.group_size}"

    @property
    def quantized(self) -> bool:
        return self.kind != KIND_BF16

    @property
    def rotated(self) -> bool:
        return self.kind in (KIND_INT8, KIND_INT4, KIND_INT2)


FMT_BF16 = Fmt(KIND_BF16, 16, 0)
FMT_INT8 = Fmt(KIND_INT8, 8, 128)
FMT_INT4 = Fmt(KIND_INT4, 4, 128)
FMT_INT2 = Fmt(KIND_INT2, 2, 128)
FMT_INT2_G64 = Fmt(KIND_INT2, 2, 64)
FMT_ROW_INT4 = Fmt(KIND_ROW_INT4, 4, 0)
FORMATS = {f.name: f for f in (FMT_BF16, FMT_INT8, FMT_INT4, FMT_INT2, FMT_INT2_G64, FMT_ROW_INT4)}


def tensor_bytes(fmt: Fmt, shape: Sequence[int]) -> int:
    """Payload + aux bytes of one tensor of logical `shape` in `fmt` (excludes 128 B / 16 KiB alignment)."""
    n = 1
    for d in shape:
        n *= int(d)
    if fmt.kind == KIND_BF16:
        return 2 * n
    N, K = int(shape[0]), int(shape[-1])
    if fmt.kind == KIND_ROW_INT4:
        return N * (K // 2) + 2 * N
    if K % fmt.group_size:
        raise ValueError(f"K={K} not a multiple of group {fmt.group_size}")
    return n * fmt.bits // 8 + 2 * N * (K // fmt.group_size)


# ---------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------
# Activation-rotation groups: consumers with the same (layer, group) share one rotated activation + sign vector.
ACT_GROUP_CODE = {"gdn_in": 0, "gdn_out": 1, "attn_in": 2, "attn_out": 3, "moe_in": 4, "expert_down": 5,
                  "shared_down": 6, "lm_head": 7}

_LAYER = re.compile(r"^(?P<root>model\.language_model\.|mtp\.)layers\.(?P<l>\d+)\.(?P<rest>.+)$")
_EXPERT = re.compile(r"^mlp\.experts\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$")
_PLE_SHARD = re.compile(r"ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")

# role -> (activation group, default format).  Anything not listed is on the hard precision floor (BF16).
_ROLE_TABLE: dict[str, tuple[str | None, Fmt]] = {
    "routed_gate": ("moe_in", FMT_INT4),
    "routed_up": ("moe_in", FMT_INT4),
    "routed_down": ("expert_down", FMT_INT4),
    "shared_gate": ("moe_in", FMT_INT8),
    "shared_up": ("moe_in", FMT_INT8),
    "shared_down": ("shared_down", FMT_INT8),
    "gdn_qkv": ("gdn_in", FMT_INT8),
    "gdn_z": ("gdn_in", FMT_INT8),
    "gdn_out": ("gdn_out", FMT_INT8),
    "attn_q": ("attn_in", FMT_INT8),
    "attn_o": ("attn_out", FMT_INT8),
    "lm_head": ("lm_head", FMT_INT8),
}


@dataclass(frozen=True)
class TensorRole:
    name: str
    role: str                     # key of _ROLE_TABLE, "ple_table", or "floor"
    layer: int | None = None      # trunk layer index; MTP layer index if `is_mtp`; 40-style index for lm_head = None
    is_mtp: bool = False
    expert: int | None = None
    act_group: str | None = None

    @property
    def quantizable(self) -> bool:
        return self.role in _ROLE_TABLE

    @property
    def floor(self) -> bool:
        """Hard precision floor: never quantized with a WHT code (BF16 / FP32 as in [MC §1.2])."""
        return self.role == "floor"

    def act_group_id(self, num_layers: int = 40) -> int:
        """`DynamoQMeta.act_group_id`: `(layer slot) * 16 + group code` (trunk 0.., lm_head slot = num_layers, MTP +64)."""
        if self.act_group is None:
            return 0
        slot = num_layers if self.layer is None else (64 + self.layer if self.is_mtp else self.layer)
        return slot * 16 + ACT_GROUP_CODE[self.act_group]

    @property
    def layer_slot(self) -> int:
        return 40 if self.layer is None and not self.is_mtp else ((64 if self.is_mtp else 0) + int(self.layer or 0))


def classify(name: str) -> TensorRole:
    """Map an HF tensor name to its DynamoQ role (spec §3.3)."""
    if name == "lm_head.weight":
        return TensorRole(name, "lm_head", None, False, None, "lm_head")
    if name == LM + "embed_tokens.weight":
        return TensorRole(name, "floor")  # BF16 row gather
    m = _LAYER.match(name)
    if not m:
        return TensorRole(name, "ple_table" if _PLE_SHARD.search(name) else "floor")
    mtp, li, rest = m.group("root") == MTP, int(m.group("l")), m.group("rest")
    em = _EXPERT.match(rest)
    if em:
        proj = em.group("proj")
        role = {"gate_proj": "routed_gate", "up_proj": "routed_up", "down_proj": "routed_down"}[proj]
        return TensorRole(name, role, li, mtp, int(em.group("e")), _ROLE_TABLE[role][0])
    simple = {
        "mlp.shared_expert.gate_proj.weight": "shared_gate",
        "mlp.shared_expert.up_proj.weight": "shared_up",
        "mlp.shared_expert.down_proj.weight": "shared_down",
        "linear_attn.in_proj_qkv.weight": "gdn_qkv",
        "linear_attn.in_proj_z.weight": "gdn_z",
        "linear_attn.out_proj.weight": "gdn_out",
        "self_attn.q_proj.weight": "attn_q",
        "self_attn.o_proj.weight": "attn_o",
    }
    if rest in simple:
        role = simple[rest]
        return TensorRole(name, role, li, mtp, None, _ROLE_TABLE[role][0])
    if _PLE_SHARD.search(name):
        return TensorRole(name, "ple_table", li, mtp)
    # norms, router, shared_expert_gate, HC weights, GDN a/b/conv/A_log/dt_bias/norm, attn k/v + q/k norms,
    # QSA indexer, PLE key/value/norms/conv, embeddings, MTP fusion: hard precision floor
    return TensorRole(name, "floor", li, mtp)


# Packer presets.  `v1`: the spec §3.3 reference allocation (routed experts `routed_bits`, every other quantizable
# linear WHT-INT8).  `q4` ("DynamoQ-Q4"): every quantizable linear except lm_head is WHT-INT4-g128 (routed experts,
# shared expert, GDN qkv/z/out, attention q/o; trunk and `mtp.layers.*` alike).  `q3` / `q3-lite` ("DynamoQ-Q3",
# sensitivity / layer-allocated): `q4`, except that the *trunk* routed experts (gate/up/down) of the middle layers
# `lo <= layer <= hi` are WHT-INT2-g128 (`q3`: 4..35, `q3-lite`: 8..31 by default, overridable with `int2_layers` /
# `--q3-int2-range LO:HI`); boundary trunk layers and every `mtp.layers.*` expert stay WHT-INT4-g128.  In every
# profile lm_head is WHT-INT8 (`lm_head_bits = 8`, default) or WHT-INT4 (`lm_head_bits = 4`), `ple_table` is
# `DynamoQ_Row_Int4` and the §3.3 hard precision floor stays BF16.  `q4` / `q3*` pin the routed experts (to 4 bits,
# resp. the INT2/INT4 layer split): any other `routed_bits` is a ValueError.
#
# `v2` ("DynamoQ-v2", sensitivity-guided hybrid `down_proj`): the v1 INT8 quality floor for *every* shared / GDN /
# attention linear and lm_head, routed gate/up WHT-INT4-g128, and routed `down_proj` WHT-INT4-g128 only on the middle
# trunk layers `lo <= layer <= hi` (default 4..35, `down_i4_layers` / `--down-i4-range LO:HI`); the boundary trunk
# layers and every `mtp.layers.*` routed `down_proj` stay WHT-INT8-g128.  All experts of one layer share their down
# width, so the C++ loader's per-layer `bits_mask_dn` is uniform: middle layers take the `i4 + sh8` fused down/combine
# path (`qw4_dq_moe_dc_p6p_i4_sh8` & co.), boundary layers the `i8` one (`qw4_dq_moe_dc_p6p_i8`).  No new header /
# descriptor flag is needed: every tensor's width is self-described by its descriptor + `DynamoQMeta`.
PROFILES = ("v1", "q4", "q3", "q3-lite", "v2")
LM_HEAD_BITS = (8, 4)
V2_DOWN_I4_LAYERS: tuple[int, int] = (4, 35)
_Q4_ROLES = frozenset(("routed_gate", "routed_up", "routed_down", "shared_gate", "shared_up", "shared_down",
                       "gdn_qkv", "gdn_z", "gdn_out", "attn_q", "attn_o"))
_ROUTED_ROLES = frozenset(("routed_gate", "routed_up", "routed_down"))
# Default inclusive trunk-layer range of WHT-INT2 routed experts per Q3 profile (35B: 40 trunk layers 0..39).
Q3_INT2_LAYERS: dict[str, tuple[int, int]] = {"q3": (4, 35), "q3-lite": (8, 31)}
Q3_PROFILES = tuple(Q3_INT2_LAYERS)


def parse_int2_range(spec: str) -> tuple[int, int]:
    """`"LO:HI"` (inclusive trunk layers) -> `(LO, HI)`; ValueError on anything else (CLI `--q3-int2-range`)."""
    parts = str(spec).split(":")
    if len(parts) != 2:
        raise ValueError(f"int2 layer range must be LO:HI, got {spec!r}")
    try:
        lo, hi = int(parts[0], 10), int(parts[1], 10)
    except ValueError:
        raise ValueError(f"int2 layer range must be two decimal integers LO:HI, got {spec!r}") from None
    _check_int2_layers((lo, hi))
    return lo, hi


def _check_int2_layers(rng: Any) -> tuple[int, int]:
    if not isinstance(rng, (tuple, list)) or len(rng) != 2 or \
            not all(isinstance(x, int) and not isinstance(x, bool) for x in rng):
        raise ValueError(f"int2_layers must be a (lo, hi) pair of ints, got {rng!r}")
    lo, hi = int(rng[0]), int(rng[1])
    if lo < 0 or hi < lo:
        raise ValueError(f"int2_layers must satisfy 0 <= lo <= hi, got ({lo}, {hi})")
    return lo, hi


def resolve_int2_layers(profile: str, int2_layers: Sequence[int] | None = None) -> tuple[int, int] | None:
    """Effective inclusive INT2 trunk-layer range: `None` for `v1` / `q4` / `v2`, the profile default or `int2_layers`."""
    if profile not in Q3_INT2_LAYERS:
        return None
    return Q3_INT2_LAYERS[profile] if int2_layers is None else _check_int2_layers(int2_layers)


def _check_down_i4_layers(rng: Any) -> tuple[int, int]:
    if not isinstance(rng, (tuple, list)) or len(rng) != 2 or \
            not all(isinstance(x, int) and not isinstance(x, bool) for x in rng):
        raise ValueError(f"down_i4_layers must be a (lo, hi) pair of ints, got {rng!r}")
    lo, hi = int(rng[0]), int(rng[1])
    if lo < 0 or hi < lo:
        raise ValueError(f"down_i4_layers must satisfy 0 <= lo <= hi, got ({lo}, {hi})")
    return lo, hi


def parse_down_i4_range(spec: str) -> tuple[int, int]:
    """`"LO:HI"` (inclusive trunk layers) -> `(LO, HI)`; ValueError on anything else (CLI `--down-i4-range`)."""
    parts = str(spec).split(":")
    if len(parts) != 2:
        raise ValueError(f"down_i4 layer range must be LO:HI, got {spec!r}")
    try:
        lo, hi = int(parts[0], 10), int(parts[1], 10)
    except ValueError:
        raise ValueError(f"down_i4 layer range must be two decimal integers LO:HI, got {spec!r}") from None
    return _check_down_i4_layers((lo, hi))


def resolve_down_i4_layers(profile: str, down_i4_layers: Sequence[int] | None = None) -> tuple[int, int] | None:
    """Effective inclusive WHT-INT4 routed-`down_proj` trunk-layer range: `None` unless `profile == "v2"`."""
    if profile != "v2":
        return None
    return V2_DOWN_I4_LAYERS if down_i4_layers is None else _check_down_i4_layers(down_i4_layers)


def is_v2_down_i4(role: TensorRole, rng: tuple[int, int]) -> bool:
    """`True` iff `role` is a *trunk* routed `down_proj` inside the inclusive range (MTP experts never relax)."""
    return (role.role == "routed_down" and not role.is_mtp and role.layer is not None
            and rng[0] <= role.layer <= rng[1])


def check_profile(profile: str = "v1", lm_head_bits: int = 8, routed_bits: int = 4,
                  int2_layers: Sequence[int] | None = None, down_i4_layers: Sequence[int] | None = None) -> None:
    """Raise `ValueError` for an unknown profile / lm_head width, a `routed_bits` that contradicts `q4` / `q3*` / `v2`,
    an `int2_layers` range that is malformed or given to a profile without INT2 layers, or a `down_i4_layers` range
    that is malformed or given to any profile but `v2`."""
    if profile not in PROFILES:
        raise ValueError(f"unknown DynamoQ profile {profile!r} (expected one of {PROFILES})")
    if lm_head_bits not in LM_HEAD_BITS:
        raise ValueError(f"lm_head_bits must be one of {LM_HEAD_BITS}, got {lm_head_bits!r}")
    if profile == "q4" and routed_bits != 4:
        raise ValueError(f"profile 'q4' pins routed experts to WHT-INT4-g128; routed_bits={routed_bits} conflicts")
    if profile in Q3_INT2_LAYERS and routed_bits != 4:
        raise ValueError(f"profile {profile!r} pins routed experts (WHT-INT2-g128 middle / WHT-INT4-g128 boundary "
                         f"trunk layers); routed_bits={routed_bits} conflicts (use int2_layers / --q3-int2-range)")
    if profile == "v2" and routed_bits != 4:
        raise ValueError(f"profile 'v2' pins routed experts (gate/up WHT-INT4-g128, down WHT-INT4-g128 middle / "
                         f"WHT-INT8-g128 boundary + MTP layers); routed_bits={routed_bits} conflicts "
                         f"(use down_i4_layers / --down-i4-range)")
    if int2_layers is not None:
        if profile not in Q3_INT2_LAYERS:
            raise ValueError(f"int2_layers / --q3-int2-range only applies to profiles {Q3_PROFILES}, "
                             f"not {profile!r}")
        _check_int2_layers(int2_layers)
    if down_i4_layers is not None:
        if profile != "v2":
            raise ValueError(f"down_i4_layers / --down-i4-range only applies to profile 'v2', not {profile!r}")
        _check_down_i4_layers(down_i4_layers)


def default_format(role: TensorRole, *, routed_bits: int = 4, profile: str = "v1", lm_head_bits: int = 8,
                   int2_layers: Sequence[int] | None = None, down_i4_layers: Sequence[int] | None = None) -> Fmt:
    """Reference allocation for one tensor (spec §3.3, or the `q4` / `q3` / `q3-lite` / `v2` preset).  `ple_table` ->
    `DynamoQ_Row_Int4`, floor -> BF16, lm_head -> WHT-INT`lm_head_bits`."""
    check_profile(profile, lm_head_bits, routed_bits, int2_layers, down_i4_layers)
    if role.role == "ple_table":
        return FMT_ROW_INT4
    if role.role == "lm_head":
        return {8: FMT_INT8, 4: FMT_INT4}[lm_head_bits]
    if profile == "v2" and role.role in _ROUTED_ROLES:
        if role.role != "routed_down":
            return FMT_INT4
        rng = resolve_down_i4_layers(profile, down_i4_layers)
        return FMT_INT4 if is_v2_down_i4(role, rng) else FMT_INT8  # type: ignore[arg-type]
    if profile in Q3_INT2_LAYERS and role.role in _ROUTED_ROLES:
        lo, hi = resolve_int2_layers(profile, int2_layers)  # type: ignore[misc]
        # MTP experts are never INT2 (their layer index is the MTP slot, not a trunk layer)
        if not role.is_mtp and role.layer is not None and lo <= role.layer <= hi:
            return FMT_INT2
        return FMT_INT4
    if profile in ("q4",) + Q3_PROFILES and role.role in _Q4_ROLES:
        return FMT_INT4
    if role.role in _ROUTED_ROLES:
        return {8: FMT_INT8, 4: FMT_INT4, 2: FMT_INT2}[routed_bits]
    ent = _ROLE_TABLE.get(role.role)
    return ent[1] if ent else FMT_BF16


def plan_formats(shapes: Mapping[str, Sequence[int]], *, routed_bits: int = 4,
                 overrides: Mapping[str, Fmt] | None = None, profile: str = "v1",
                 lm_head_bits: int = 8, int2_layers: Sequence[int] | None = None,
                 down_i4_layers: Sequence[int] | None = None) -> dict[str, Fmt]:
    """Default per-tensor formats.  A tensor whose `K % 128 != 0` (cannot carry a WHT-128) falls back to BF16.
    Explicit `overrides` win over the profile preset."""
    check_profile(profile, lm_head_bits, routed_bits, int2_layers, down_i4_layers)
    out: dict[str, Fmt] = {}
    for name, shp in shapes.items():
        r = classify(name)
        f = (overrides or {}).get(name) or default_format(r, routed_bits=routed_bits, profile=profile,
                                                          lm_head_bits=lm_head_bits, int2_layers=int2_layers,
                                                          down_i4_layers=down_i4_layers)
        if f.rotated and (len(shp) != 2 or int(shp[-1]) % WHT_BLOCK):
            f = FMT_BF16
        out[name] = f
    return out


# ---------------------------------------------------------------------------
# Reference allocation table (§3.3), parameterised on the checkpoint config
# ---------------------------------------------------------------------------
def _int_bytes(params: int, bits: int, group: int = 128) -> int:
    return params * bits // 8 + (params // group) * 2


def reference_allocation(tc: Mapping[str, Any] | None = None, *, profile: str = "v1", lm_head_bits: int = 8,
                         int2_layers: Sequence[int] | None = None,
                         down_i4_layers: Sequence[int] | None = None) -> dict[str, int]:
    """Per-group byte table for the *35B* geometry (or any `tc`); the `wired_trunk` row is the sum of the component
    rows (trunk only: no `mtp.*`, no alignment padding).  `profile="v1"` is the §3.3 table (20,397,042,202 B);
    `q4` / `q3` / `q3-lite` / `v2` re-price the quantizable rows.  For `q3*` the informational rows
    `routed_experts_int2` / `routed_experts_int4` (and `int2_layers`, the number of INT2 trunk layers) split
    `routed_experts`; for `v2` the rows `routed_gate_up_int4` / `routed_down_int4` / `routed_down_int8` (and
    `down_i4_layers`, the number of INT4-down trunk layers) do.  Informational rows are *not* part of `wired_trunk`."""
    check_profile(profile, lm_head_bits, 4, int2_layers, down_i4_layers)
    if tc is None:
        tc = {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256, "moe_intermediate_size": 512,
              "shared_expert_intermediate_size": 512, "vocab_size": 248320, "hc_count": 4}
    D, L, E = int(tc["hidden_size"]), int(tc["num_hidden_layers"]), int(tc["num_experts"])
    I, Is, V = int(tc["moe_intermediate_size"]), int(tc["shared_expert_intermediate_size"]), int(tc["vocab_size"])
    dense_bits = 8 if profile in ("v1", "v2") else 4
    per_layer_routed = E * 3 * I * D
    shared = L * 3 * Is * D
    rng = resolve_int2_layers(profile, int2_layers)
    n_int2 = 0 if rng is None else sum(1 for li in range(L) if rng[0] <= li <= rng[1])
    routed_int2 = _int_bytes(n_int2 * per_layer_routed, 2)
    routed_int4 = _int_bytes((L - n_int2) * per_layer_routed, 4)
    v2_rows: dict[str, int] = {}
    drng = resolve_down_i4_layers(profile, down_i4_layers)
    if drng is not None:
        per_layer_down = E * I * D
        n_dn4 = sum(1 for li in range(L) if drng[0] <= li <= drng[1])
        v2_rows = {"routed_gate_up_int4": _int_bytes(L * 2 * per_layer_down, 4),
                   "routed_down_int4": _int_bytes(n_dn4 * per_layer_down, 4),
                   "routed_down_int8": _int_bytes((L - n_dn4) * per_layer_down, 8)}
        routed_int4 = sum(v2_rows.values())  # gate/up INT4 + down INT4/INT8 split (n_int2 == 0 for v2)
        v2_rows["down_i4_layers"] = n_dn4
    rows = {
        "routed_experts": routed_int2 + routed_int4,
        "gdn_qkv_z_out": _int_bytes(1_006_632_960, dense_bits) if D == 2048 and L == 40 else 0,
        "attn_q_o": _int_bytes(251_658_240, dense_bits) if D == 2048 and L == 40 else 0,
        "shared_experts": _int_bytes(shared, dense_bits),
        "lm_head": _int_bytes(V * D, lm_head_bits),
    }
    if D == 2048 and L == 40 and V == 248320:  # BF16 floor rows of §3.3 (35B)
        rows.update({"gdn_small": 9_841_920, "attn_kv_indexer_norms": 68_172_800, "router_shared_gate": 42_106_880,
                     "hyper_connections": 686_047_232, "embed_tokens": 1_017_118_720, "ple_dense": 42_058_010})
    rows["wired_trunk"] = sum(rows.values())
    rows["ple_unwired_row_int4"] = 160_003_584 * (128 // 2 + 2) if D == 2048 else 0
    if rng is not None:
        rows.update({"routed_experts_int2": routed_int2, "routed_experts_int4": routed_int4, "int2_layers": n_int2})
    rows.update(v2_rows)
    return rows


def v2_byte_report(tc: Mapping[str, Any] | None = None, *, lm_head_bits: int = 8,
                   down_i4_layers: Sequence[int] | None = None) -> dict[str, Any]:
    """Projected `wired_trunk` bytes of `v2` vs the two `v1` baselines (trunk only, no MTP / alignment):

    * `v1`               -- spec §3.3 reference (`routed_bits = 4`: every routed down already WHT-INT4); `v2` is
                            *larger* by the INT8 boundary-layer downs (`delta_vs_v1 > 0`).
    * `v1_down_int8`     -- `v1` with every routed `down_proj` WHT-INT8 (the "all-INT8 down" quality floor); `v2`
                            saves exactly `n_i4_layers * (INT8 - INT4 down bytes per layer)`.
    `delta_*` are `v2 - baseline` (negative = saving)."""
    v2 = reference_allocation(tc, profile="v2", lm_head_bits=lm_head_bits, down_i4_layers=down_i4_layers)
    v1 = reference_allocation(tc, profile="v1", lm_head_bits=lm_head_bits)
    v1_dn8 = v1["wired_trunk"] + _int_bytes(_down_params(tc), 8) - _int_bytes(_down_params(tc), 4)
    return {"down_i4_range": list(resolve_down_i4_layers("v2", down_i4_layers)),  # type: ignore[arg-type]
            "down_i4_layers": v2["down_i4_layers"], "v2_wired_trunk": v2["wired_trunk"],
            "v1_wired_trunk": v1["wired_trunk"], "v1_down_int8_wired_trunk": v1_dn8,
            "delta_vs_v1": v2["wired_trunk"] - v1["wired_trunk"],
            "delta_vs_v1_down_int8": v2["wired_trunk"] - v1_dn8}


def _down_params(tc: Mapping[str, Any] | None) -> int:
    t = tc or {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256, "moe_intermediate_size": 512}
    return int(t["num_hidden_layers"]) * int(t["num_experts"]) * int(t["moe_intermediate_size"]) * int(t["hidden_size"])


# ---------------------------------------------------------------------------
# Pareto / ILP allocator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    fmt: Fmt
    nbytes: int
    dkl: float                # estimated delta-KL21 of choosing `fmt` for the group (BF16 = 0)


@dataclass
class Group:
    key: str
    members: list[str]
    candidates: list[Candidate]
    fixed: bool = False       # hard-floor / pinned group: exactly one candidate


def prior_dkl(params: int, bits: int, weight: float = 1.0) -> float:
    """Sensitivity prior used when no probe data exists: noise power `~ 4^-bits`, linear in parameter count."""
    return 0.0 if bits >= 16 else weight * params * (4.0 ** -bits) * 1e-12


def build_groups(
    shapes: Mapping[str, Sequence[int]],
    *,
    sensitivity: Mapping[tuple[str, str], float] | None = None,
    hot_experts: Mapping[tuple[int, int], float] | None = None,
    allow_int2: bool = False,
    pin: Mapping[str, Fmt] | None = None,
) -> list[Group]:
    """Group tensors into allocation units (one expert = gate/up/down; every other quantizable tensor alone).

    `sensitivity[(group_key, fmt.name)]` is the measured per-tensor-group ΔKL21 (probe runs); missing entries use
    the `4^-bits` prior, scaled by `1 + 3 * hotness` for experts when `hot_experts[(layer, expert)] in [0, 1]`.
    Hard-floor tensors are not returned (they are fixed BF16 and accounted separately by `floor_bytes`).
    """
    groups: dict[str, Group] = {}
    for name, shp in shapes.items():
        r = classify(name)
        if not r.quantizable or len(shp) != 2 or int(shp[-1]) % WHT_BLOCK:
            continue
        if r.expert is not None:
            key = f"{'mtp' if r.is_mtp else 'L'}{r.layer}.expert{r.expert}"
        else:
            key = name
        groups.setdefault(key, Group(key, [], [])).members.append(name)
    out: list[Group] = []
    for key, g in groups.items():
        r0 = classify(g.members[0])
        hot = (hot_experts or {}).get((r0.layer, r0.expert), 0.0) if r0.expert is not None else 0.0
        cands = [Candidate(FMT_BF16, sum(tensor_bytes(FMT_BF16, shapes[m]) for m in g.members), 0.0)]
        fmts = [FMT_INT8, FMT_INT4] + ([FMT_INT2] if allow_int2 and r0.expert is not None else [])
        for f in fmts:
            params = sum(int(shapes[m][0]) * int(shapes[m][1]) for m in g.members)
            d = (sensitivity or {}).get((key, f.name))
            if d is None:
                d = prior_dkl(params, f.bits, 1.0 + 3.0 * hot)
            cands.append(Candidate(f, sum(tensor_bytes(f, shapes[m]) for m in g.members), float(d)))
        if pin and g.members[0] in pin:
            cands = [c for c in cands if c.fmt == pin[g.members[0]]] or cands
            g.fixed = len(cands) == 1
        g.candidates = cands
        out.append(g)
    return out


def floor_bytes(shapes: Mapping[str, Sequence[int]]) -> int:
    """BF16/raw bytes of every tensor that is not an allocation group member (hard floor + non-WHT-able)."""
    grouped = {m for g in build_groups(shapes) for m in g.members}
    return sum(2 * _prod(shp) for n, shp in shapes.items() if n not in grouped and classify(n).role != "ple_table")


def _prod(shp: Iterable[int]) -> int:
    n = 1
    for d in shp:
        n *= int(d)
    return n


def _pareto(cands: Sequence[Candidate]) -> list[int]:
    """Indices of candidates on the lower convex hull of (bytes, dkl) (strictly decreasing dkl with growing bytes)."""
    order = sorted(range(len(cands)), key=lambda i: (cands[i].nbytes, cands[i].dkl))
    nd: list[int] = []
    for i in order:  # non-dominated: more bytes must buy a strictly lower dkl
        if not nd or cands[i].dkl < cands[nd[-1]].dkl:
            nd.append(i)
    hull: list[int] = []
    for i in nd:
        while len(hull) >= 2:
            a, b = cands[hull[-2]], cands[hull[-1]]
            c = cands[i]
            # drop b if it lies above the segment a->c
            if (b.dkl - a.dkl) * (c.nbytes - a.nbytes) >= (c.dkl - a.dkl) * (b.nbytes - a.nbytes):
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def solve_greedy(groups: Sequence[Group], budget_bytes: int) -> dict[str, int]:
    """Convex-hull incremental greedy (`dKL reduction / extra byte`).  Returns `{group.key: candidate index}`."""
    pick: dict[str, int] = {}
    hulls: dict[str, list[int]] = {}
    used = 0
    for g in groups:
        h = _pareto(g.candidates)
        hulls[g.key] = h
        pick[g.key] = h[0]
        used += g.candidates[h[0]].nbytes
    if used > budget_bytes:
        raise ValueError(f"budget {budget_bytes} B below the cheapest allocation {used} B")
    heap: list[tuple[float, str, int]] = []
    pos = {g.key: 0 for g in groups}
    by_key = {g.key: g for g in groups}

    def push(key: str) -> None:
        h, p = hulls[key], pos[key]
        if p + 1 < len(h):
            a, b = by_key[key].candidates[h[p]], by_key[key].candidates[h[p + 1]]
            heapq.heappush(heap, (-(a.dkl - b.dkl) / max(1, b.nbytes - a.nbytes), key, p))

    for g in groups:
        push(g.key)
    while heap:
        _, key, p = heapq.heappop(heap)
        if pos[key] != p:
            continue
        h = hulls[key]
        a, b = by_key[key].candidates[h[p]], by_key[key].candidates[h[p + 1]]
        extra = b.nbytes - a.nbytes
        if used + extra > budget_bytes:
            continue  # this upgrade no longer fits; cheaper ones elsewhere still may
        used += extra
        pos[key] = p + 1
        pick[key] = h[p + 1]
        push(key)
    return pick


def solve_ilp(groups: Sequence[Group], budget_bytes: int) -> dict[str, int]:
    """Exact multiple-choice knapsack with `scipy.optimize.milp` (binary `x[g, c]`)."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    cols: list[tuple[int, int]] = [(gi, ci) for gi, g in enumerate(groups) for ci in range(len(g.candidates))]
    n = len(cols)
    c = np.array([groups[gi].candidates[ci].dkl for gi, ci in cols])
    c = c / (float(np.abs(c).max()) or 1.0)                      # O(1) objective: HiGHS tolerances are absolute
    w = np.array([groups[gi].candidates[ci].nbytes for gi, ci in cols], dtype=np.float64) / max(1.0, float(budget_bytes))
    rows_i = np.array([gi for gi, _ in cols])
    A_eq = coo_matrix((np.ones(n), (rows_i, np.arange(n))), shape=(len(groups), n))
    res = milp(c, integrality=np.ones(n), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(A_eq, 1, 1), LinearConstraint(w[None, :], -np.inf, 1.0)],
               options={"mip_rel_gap": 0.0})
    if not res.success or res.x is None:
        raise ValueError(f"ILP infeasible/failed: {res.message}")
    pick: dict[str, int] = {}
    for (gi, ci), x in zip(cols, res.x):
        if x > 0.5:
            pick[groups[gi].key] = ci
    used = sum(g.candidates[pick[g.key]].nbytes for g in groups)
    if used > budget_bytes:  # HiGHS feasibility tolerance is relative: never return an over-budget plan
        return solve_greedy(groups, budget_bytes)
    return pick


def solve_allocation(groups: Sequence[Group], budget_bytes: int, method: str = "auto",
                     ilp_max_groups: int = 10_000) -> tuple[dict[str, Fmt], dict[str, Any]]:
    """`method`: `auto` (ILP when SciPy is present and `len(groups) <= 1e4`, else greedy), `ilp`, `greedy`."""
    groups = list(groups)
    used_method = method
    if method in ("auto", "ilp") and len(groups) <= ilp_max_groups:
        try:
            pick = solve_ilp(groups, budget_bytes)
            used_method = "ilp"
        except ImportError:
            if method == "ilp":
                raise
            pick, used_method = solve_greedy(groups, budget_bytes), "greedy"
    else:
        pick, used_method = solve_greedy(groups, budget_bytes), "greedy"
    fmts = {g.key: g.candidates[pick[g.key]].fmt for g in groups}
    total = sum(g.candidates[pick[g.key]].nbytes for g in groups)
    dkl = sum(g.candidates[pick[g.key]].dkl for g in groups)
    return fmts, {"method": used_method, "bytes": total, "dkl": dkl, "budget": budget_bytes, "groups": len(groups)}


def expand_group_formats(groups: Sequence[Group], fmts: Mapping[str, Fmt]) -> dict[str, Fmt]:
    """`{group key: Fmt}` -> `{tensor name: Fmt}`."""
    return {m: fmts[g.key] for g in groups for m in g.members}

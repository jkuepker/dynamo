// shaders/qwen4/qw4_nax_draft16.metal — Qwen4 NAX-Draft-16 kernels over FITQ `int8row` embed tables (P6V Wave 3).
//
// MATH MODE: this file name matches the CMake fast-math rule (*nax*), so it is compiled with `-ffast-math`. Every
// kernel here is a rows-exact G0 mirror of an IEEE-strict kernel, so the pragmas below switch the whole translation
// unit back to IEEE `safe` math with FP contraction OFF (no `fast` / `nnan` / `ninf` / `nsz` / `reassoc` flags on
// fadd / fmul / fcmp; only the header-selected `air.fma` calls keep a `fast` tag, and a fused multiply-add has exactly
// one rounding in every mode). In addition every value-changing step is either integer-only (fp16 / BF16 conversions),
// exact (int8 x fp16 product: 8 x 11 significant bits fit FP32), or a single explicitly ordered IEEE op / `fma`,
// mirroring qw4_nd16_embed_carry (qw4_nd16_ops.metal, strict) op for op. G0 (bit-exact vs the strict kernel on the
// gather-materialised table): test_qwen4_nax_draft16 test_p6v_embed_carry_fitq.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#include "dyn_fitq.h"
#include "qw4_nd16.h"

// FITQ int8row embed element as BF16 bits: EXACTLY dyn_fitq_int8row_elem (shaders/common/dyn_fitq_gather.metal), i.e.
// rA((u8[id, h] - 128) * f16(scale[id])) with dyn_f2bf's RNE + NaN quieting (u >> 16 | 0x40). `id` pre-validated.
static inline ushort qw4_nd16f_emb_bits(device const uchar* u8, device const ushort* scale, uint id, uint H, uint h) {
    const float s = fitq_f16(scale[id]);
    return dyn_f2bf(float(int(u8[ulong(id) * ulong(H) + h]) - 128) * s);
}

static inline float qw4_nd16f_bf2f(ushort b) { return as_type<float>(uint(b) << 16); }

// == nd16_f2bf (qw4_nd16_ops.metal): RNE, every NaN -> canonical 0x7FC0.
static inline ushort qw4_nd16f_f2bf(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort(0x7FC0u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_embed_carry_fitq: qw4_nd16_embed_carry (see qw4_nd16.h) with the BF16 embed row e[t] replaced by the FITQ
// int8row gather row g[t] = dyn_fitq_int8row_elem(t, :) (bit-identical to FitqKernels::gather / embed_rows):
//   row 0:                g[anchor_tok]                                     (exact copy)
//   rows 1 .. carry_rows: rA(fma(beta, acc, (1 - beta) * g[mask_id]))        acc = fma chain over c = 0..k_carry-1
//                         of carry_w[r, c] * g[carry_id[r, c]] (ids outside [0, V) skipped)
//                         -> exact g[mask_id] copy when beta == 0 or the valid-id weight sum == 0
//   rows > carry_rows:    g[mask_id]                                        (exact copy)
// => bit-identical to qw4_nd16_embed_carry over the gather-materialised BF16 table.
// Buffers: 0 u8 [V, H] | 1 scale fp16 [V] | 2 carry_id I32 [rows, carry_stride] | 3 carry_w F32 [rows, carry_stride]
//   4 x0 BF16 [rows, H] | 5 Qw4Nd16EmbedCarryParams. Grid (ceil(H / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_embed_carry_fitq(
    device const uchar*              u8       [[buffer(0)]],
    device const ushort*             scale    [[buffer(1)]],
    device const int*                carry_id [[buffer(2)]],
    device const float*              carry_w  [[buffer(3)]],
    device ushort*                   x0       [[buffer(4)]],
    constant Qw4Nd16EmbedCarryParams& p       [[buffer(5)]],
    uint2                            tg       [[threadgroup_position_in_grid]],
    uint                             tid      [[thread_index_in_threadgroup]])
{
    const uint h = tg.x * 256u + tid;
    const uint r = tg.y;
    if (h >= p.H || r >= p.rows) {
        return;
    }
    device ushort* out = x0 + ulong(r) * p.H + h;
    if (r == 0u) {
        *out = qw4_nd16f_emb_bits(u8, scale, p.anchor_tok, p.H, h);
        return;
    }
    const ushort em_bits = qw4_nd16f_emb_bits(u8, scale, p.mask_id, p.H, h);
    if (r > p.carry_rows || p.beta == 0.0f) {
        *out = em_bits;
        return;
    }
    device const int*   ids = carry_id + ulong(r) * p.carry_stride;
    device const float* ws  = carry_w + ulong(r) * p.carry_stride;
    float wsum = 0.0f;
    for (uint c = 0u; c < p.k_carry; ++c) {
        const int id = ids[c];
        if (id >= 0 && uint(id) < p.V) {
            wsum += ws[c];
        }
    }
    if (wsum == 0.0f) {
        *out = em_bits;
        return;
    }
    float acc = 0.0f;
    for (uint c = 0u; c < p.k_carry; ++c) {
        const int id = ids[c];
        if (id >= 0 && uint(id) < p.V) {
            acc = fma(ws[c], qw4_nd16f_bf2f(qw4_nd16f_emb_bits(u8, scale, uint(id), p.H, h)), acc);
        }
    }
    const float base = (1.0f - p.beta) * qw4_nd16f_bf2f(em_bits);
    *out = qw4_nd16f_f2bf(fma(p.beta, acc, base));
}

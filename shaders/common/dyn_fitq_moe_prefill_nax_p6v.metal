// shaders/common/dyn_fitq_moe_prefill_nax_p6v.metal — FAST (-ffast-math: "nax"/"prefill" in the name) Phase V FITQ
// routed-MoE prefill on the Metal 4 NAX. Same math contract as dyn_fitq_moe.metal (STRICT decode) up to FP32
// reduction order; host: src/kernels/fitq_moe_prefill_p6v.{hpp,mm}; G0 + ABBA: tests/test_fitq_p6v_moe_prefill.mm.
//
//   dyn_fitq_moe_prefill_nax_scan_p6v     : 1 x 1024 threads, fully parallel (no serial tid == 0 loop): histogram ->
//                                           simd/TG prefix over experts (offsets) and over per-expert tile counts ->
//                                           ONE unified mixed-code tile list per stage (tiles_gu, tiles_dn) + one
//                                           indirect-args triple per stage. Adaptive tiles (policy word): BM = bm_main
//                                           (16 | 32 | 64) rows, the expert's tail uses BM = 16 / 32 when it fits.
//   dyn_fitq_moe_prefill_nax_gather_p6v   : FP32 x' (STRICT rot_in) -> sorted rows xs_hi = rA(x'), xs_lo = rA(x' - hi)
//                                           (split mode), xs_sum = Σ (hi + lo)
//   dyn_fitq_moe_prefill_nax_gu_{m32,w8}_p6v : ONE dispatch for every code (`switch (ref.ct)` only inside the B
//                                           staging): gu[s, n] = rA(σ_out ⊙ Ĥ_128(...)) over the fused [2I, D] matrix
//   dyn_fitq_moe_prefill_nax_rot_down_p6v : h = rA(rA(act(g)) * u) (fused GLU), hs = Ĥ_256(σ_down,e ⊙ h) -> hi (/ lo), Σ
//   dyn_fitq_moe_prefill_nax_dn_{m32,w8}_p6v : ONE dispatch for every code, y_sorted[s] = rA(rA(σ_out ⊙ Ĥ_128(...)) * w)
// Shared with the Phase B file (reused by name): _bucket, _combine.
//
// GEMM: C[BM, 128] += A[BM, 64] . B[128, 64]^T per K chunk. A = bfloat (device; tile reads always cover BM rows, rows
// >= nrows are never stored). Split mode runs a second bfloat x int8 op on A_lo = rA(x - rA(x)) into the same FP32
// accumulator (activation error 2^-17 instead of 2^-9 — the rows-exact STRICT path uses FP32 activations; host default
// splits gate_up only). B = int8 `q - z_ct` staged by the 3-op SWAR dyn_fitq_sub_z_swar into an 8 KiB threadgroup
// buffer (BK = 64); the raw stream words of chunk k + 1 are loaded into registers before the NAX op of chunk k.
// bfloat x int8 -> float only (Metal 4 NAX operand rule). Epilogue: v = ((acc - Δc * rowsum) * unit) * f16(s_row),
// 16 rows at a time through the same 8 KiB buffer, σ_out ⊙ Ĥ_128 per row (register/shuffle butterflies).
// Forms: `_m32` 4 simdgroups BM <= 32; `_w8` 8 simdgroups BM <= 64 (<= 32 accumulator floats per thread either way).
// Grid (N / 128, n_tiles) x (128 | 256) threads (indirect). Tile = uint4 {expert, row0, nrows, bm}.
// Measured losers (removed, fleetq #20182 / #20195 / #20205 / #20215): double-buffered 16 KiB B, warp-specialized decode/NAX
// simdgroups (decode and NAX contend for the same core issue slots — times add, they do not overlap), 4-simdgroup
// BM = 64 (64-float accumulator spills), A8 int8 activations (rel_l2 1.35e-2 vs STRICT > 5e-3 gate).

#define DYN_FITQ_NAX_CORE 1
#include "dyn_fitq.h"

#define P6V_BN 128u
#define P6V_BK 64u

// Byte-identical to dynamo::FitqMoeNaxParams (the reused Phase B bucket / combine read n_assign, top_k, N,
// out_stride, tokens from the same constant buffer).
struct DynFitqMoePrefillP6vParams {
    uint n_assign;
    uint top_k;
    uint N;           // GEMM output rows (gate_up: 2 * d_ff, down / combine: d_model)
    uint K;           // GEMM reduction (gate_up: d_model, down: d_ff)
    uint d_ff;
    uint act;         // 0 GELU-tanh, 1 SiLU
    uint flags;       // bit0: split (hi + lo) gate_up activations, bit1: split down activations
    uint out_stride;
    uint tokens;
    uint n_experts;
    uint max_tiles;
    uint grid_x_gu;   // 2 * d_ff / 128
    uint grid_x_dn;   // d_model / 128
    uint policy_gu;   // bits 0..7 bm_main (16 | 32 | 64), 8..15 bm16 tail rows, 16..23 bm32 tail rows
    uint policy_dn;
    uint pad0;
};

#define P6V_SPLIT_GU 1u
#define P6V_SPLIT_DN 2u

// Packed per-byte (q - Z) as int8 without cross-byte borrow (Z < 128): lo7 = (a | 0x80) - Z never borrows across
// bytes and bit 7 of (a - Z) = a7 ^ ~d7. Bit-identical to fitq_sub_z for every decodable q (dyn_fitq.h ranges).
template <int CT> static inline uint dyn_fitq_sub_z_swar(uint v) {
    constexpr int Z = FitqTraits<CT>::Z;
    if constexpr (Z == 128) {
        return v ^ 0x80808080u;
    } else if constexpr (Z == 0) {
        return v;
    } else {
        return ((v | 0x80808080u) - 0x01010101u * uint(Z)) ^ (~v & 0x80808080u);
    }
}

// Δc = c - z_ct per code-type index (exact, see the dyn_fitq.h table).
static inline float p6v_delta_c(uint ct) {
    switch (ct) {
        case 0u: return fitq_delta_c<0>();
        case 1u: return fitq_delta_c<1>();
        case 2u: return fitq_delta_c<2>();
        case 3u: return fitq_delta_c<3>();
        case 4u: return fitq_delta_c<4>();
        case 5u: return fitq_delta_c<5>();
        case 6u: return fitq_delta_c<6>();
        default: return fitq_delta_c<7>();
    }
}

// ---------------------------------------------------------------------------------------------------------
// Parallel scan + unified tile lists. Grid 1 x 1024 (E <= 1024).
// ---------------------------------------------------------------------------------------------------------
static inline uint p6v_bm_main(uint pol) {
    const uint b = pol & 0xFFu;
    return b == 16u ? 16u : (b == 64u ? 64u : 32u);
}

// Emits the tiles of one expert (c rows at sorted offset `off`) starting at list index `ti`.
static inline void p6v_emit_tiles(device uint4* tiles, uint ti, uint max_tiles, uint e, uint off, uint c, uint pol) {
    const uint bm = p6v_bm_main(pol);
    const uint t16 = (pol >> 8) & 0xFFu;
    const uint t32 = (pol >> 16) & 0xFFu;
    for (uint m0 = 0u; m0 < c; m0 += bm) {
        const uint r = min(bm, c - m0);
        if (ti < max_tiles) {
            tiles[ti] = uint4(e, off + m0, r, r <= t16 ? 16u : (r <= t32 ? 32u : bm));
        }
        ++ti;
    }
}

kernel void dyn_fitq_moe_prefill_nax_scan_p6v(device const int*                ids        [[buffer(0)]],
                                              device uint*                     offsets    [[buffer(1)]],
                                              device uint*                     counts     [[buffer(2)]],
                                              device uint4*                    tiles_gu   [[buffer(3)]],
                                              device uint4*                    tiles_dn   [[buffer(4)]],
                                              device uint*                     indirect   [[buffer(5)]],
                                              device uint*                     inv        [[buffer(6)]],
                                              device uint*                     sorted     [[buffer(7)]],
                                              device uint*                     row_expert [[buffer(8)]],
                                              constant DynFitqMoePrefillP6vParams&    p          [[buffer(9)]],
                                              uint                             tid        [[thread_index_in_threadgroup]],
                                              uint                             sg         [[simdgroup_index_in_threadgroup]],
                                              uint                             lane       [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[1024];
    threadgroup uint4 part[32];
    const uint E = min(p.n_experts, 1024u);
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    for (uint a = tid; a < p.n_assign; a += 1024u) {
        inv[a] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = tid; a < p.n_assign; a += 1024u) {
        const int e = ids[a];
        if (e >= 0 && uint(e) < E) {
            atomic_fetch_add_explicit(&hist[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tid < E ? atomic_load_explicit(&hist[tid], memory_order_relaxed) : 0u;
    const uint bg = p6v_bm_main(p.policy_gu), bd = p6v_bm_main(p.policy_dn);
    const uint4 v = uint4(c, (c + bg - 1u) / bg, (c + bd - 1u) / bd, 0u);
    const uint4 xv = uint4(simd_prefix_exclusive_sum(v.x), simd_prefix_exclusive_sum(v.y),
                           simd_prefix_exclusive_sum(v.z), 0u);
    if (lane == 31u) {
        part[sg] = xv + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 before = uint4(0u);
    uint4 total = uint4(0u);
    for (uint i = 0u; i < 32u; ++i) {
        const uint4 q = part[i];
        before += (i < sg) ? q : uint4(0u);
        total += q;
    }
    const uint4 base = before + xv;
    if (tid < E) {
        offsets[tid] = base.x;
        counts[tid] = c;
        p6v_emit_tiles(tiles_gu, base.y, p.max_tiles, tid, base.x, c, p.policy_gu);
        p6v_emit_tiles(tiles_dn, base.z, p.max_tiles, tid, base.x, c, p.policy_dn);
    }
    if (tid == 0u) {
        offsets[E] = total.x;
        indirect[0] = p.grid_x_gu;
        indirect[1] = min(total.y, p.max_tiles);
        indirect[2] = 1u;
        indirect[3] = p.grid_x_dn;
        indirect[4] = min(total.z, p.max_tiles);
        indirect[5] = 1u;
    }
    for (uint s = total.x + tid; s < p.n_assign; s += 1024u) {
        sorted[s] = 0u;
        row_expert[s] = 0u;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Activation split helpers: hi = rA(v), lo = rA(v - hi) (exact FP32 subtraction: hi is v rounded to 8 mantissa bits).
// ---------------------------------------------------------------------------------------------------------
static inline uint p6v_pack_bf2(float a, float b) { return uint(dyn_f2bf(a)) | (uint(dyn_f2bf(b)) << 16); }

// ---------------------------------------------------------------------------------------------------------
// Gather: one simdgroup per sorted row, 8 rows per threadgroup. Grid ceil(n_assign / 8) x 256. K % 256 == 0.
// Rows >= the valid count are never read as stored output (tile padding rows only), so they are left untouched.
// ---------------------------------------------------------------------------------------------------------
kernel void dyn_fitq_moe_prefill_nax_gather_p6v(device const float4*           xr      [[buffer(0)]],
                                                device const uint*             sorted  [[buffer(1)]],
                                                device const uint*             offsets [[buffer(2)]],
                                                device uint2*                  xs_hi   [[buffer(3)]],
                                                device uint2*                  xs_lo   [[buffer(4)]],
                                                device float*                  xs_sum  [[buffer(5)]],
                                                constant DynFitqMoePrefillP6vParams&  p       [[buffer(6)]],
                                                uint                           tg      [[threadgroup_position_in_grid]],
                                                uint                           sg      [[simdgroup_index_in_threadgroup]],
                                                uint                           lane    [[thread_index_in_simdgroup]]) {
    const uint s = tg * 8u + sg;
    if (s >= offsets[min(p.n_experts, 1024u)]) {
        return;
    }
    const uint t = sorted[s] / p.top_k;
    const uint nv = p.K / 4u;
    const bool split = (p.flags & P6V_SPLIT_GU) != 0u;
    device const float4* src = xr + ulong(t) * ulong(nv);
    device uint2* dh = xs_hi + ulong(s) * ulong(nv);
    device uint2* dl = xs_lo + ulong(s) * ulong(nv);
    float sum = 0.0f;
    for (uint i = lane; i < nv; i += 32u) {
        const float4 v = src[i];
        const float4 h = float4(dyn_rA(v.x), dyn_rA(v.y), dyn_rA(v.z), dyn_rA(v.w));
        dh[i] = uint2(p6v_pack_bf2(h.x, h.y), p6v_pack_bf2(h.z, h.w));
        if (split) {
            const float4 l = float4(dyn_rA(v.x - h.x), dyn_rA(v.y - h.y), dyn_rA(v.z - h.z), dyn_rA(v.w - h.w));
            dl[i] = uint2(p6v_pack_bf2(l.x, l.y), p6v_pack_bf2(l.z, l.w));
            sum += ((h.x + l.x) + (h.y + l.y)) + ((h.z + l.z) + (h.w + l.w));
        } else {
            sum += (h.x + h.y) + (h.z + h.w);
        }
    }
    const float total = simd_sum(sum);
    if (lane == 0u) {
        xs_sum[s] = total;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Fused GLU + per-row down-input rotation: h = rA(rA(act(g)) * u) from the gate_up output gu [s, 2 * d_ff]
// (g = gu[s, k], u = gu[s, d_ff + k], already rA), hs = Ĥ_256(σ_down,e ⊙ h) -> hi / lo (split) + Σ.
// One simdgroup per sorted row; grid ceil(n_assign / 8) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void dyn_fitq_moe_prefill_nax_rot_down_p6v(device const DynFitqExpertRef* refs       [[buffer(0)]],
                                                  device const ushort*           gu         [[buffer(1)]],
                                                  device const uint*             row_expert [[buffer(2)]],
                                                  device const uint*             offsets    [[buffer(3)]],
                                                  device ushort*                 hs_hi      [[buffer(4)]],
                                                  device ushort*                 hs_lo      [[buffer(5)]],
                                                  device float*                  hs_sum     [[buffer(6)]],
                                                  constant DynFitqMoePrefillP6vParams&  p          [[buffer(7)]],
                                                  uint                           tg         [[threadgroup_position_in_grid]],
                                                  uint                           sg         [[simdgroup_index_in_threadgroup]],
                                                  uint                           lane       [[thread_index_in_simdgroup]]) {
    const uint s = tg * 8u + sg;
    if (s >= offsets[min(p.n_experts, 1024u)]) {
        return;
    }
    const uint I = p.d_ff;
    const bool split = (p.flags & P6V_SPLIT_DN) != 0u;
    device const uint* signs = refs[row_expert[s]].sign_in;
    device const ushort* gr = gu + ulong(s) * ulong(2u * I);
    device ushort* oh = hs_hi + ulong(s) * ulong(I);
    device ushort* ol = hs_lo + ulong(s) * ulong(I);
    float lsum = 0.0f;
    for (uint base = 0u; base < I; base += 256u) {
        const uint k0 = base + 8u * lane;
        const uint4 gw = *reinterpret_cast<device const uint4*>(gr + k0);
        const uint4 uw = *reinterpret_cast<device const uint4*>(gr + I + k0);
        float v[8];
        const uint sb = dyn_wht_lane_sign_bits<256u>(signs, base, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            const uint gq = gw[i >> 1] >> (16u * (i & 1u));
            const uint uq = uw[i >> 1] >> (16u * (i & 1u));
            const float h = dyn_fitq_glu(dyn_bf2f(ushort(gq & 0xFFFFu)), dyn_bf2f(ushort(uq & 0xFFFFu)), p.act);
            v[i] = dyn_sign_apply(h, (sb >> i) & 1u);
        }
        dyn_wht_sg<256u, true>(v, lane);
        uint4 hw, lw;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            const float h0 = dyn_rA(v[2u * i]), h1 = dyn_rA(v[2u * i + 1u]);
            hw[i] = p6v_pack_bf2(h0, h1);
            if (split) {
                const float l0 = dyn_rA(v[2u * i] - h0), l1 = dyn_rA(v[2u * i + 1u] - h1);
                lw[i] = p6v_pack_bf2(l0, l1);
                lsum += (h0 + l0) + (h1 + l1);
            } else {
                lw[i] = 0u;
                lsum += h0 + h1;
            }
        }
        *reinterpret_cast<device uint4*>(oh + k0) = hw;
        if (split) {
            *reinterpret_cast<device uint4*>(ol + k0) = lw;
        }
    }
    const float total = simd_sum(lsum);
    if (lane == 0u) {
        hs_sum[s] = total;
    }
}

// ---------------------------------------------------------------------------------------------------------
// B staging, split in two so the stream words of chunk k + 1 are in flight during the NAX op of chunk k:
//   p6v_load        : raw per-lane words of the simdgroup's 32 / NSG 16x16 tiles of the [128 x 64] chunk (k-tile
//                     sg & 3, n-tiles (sg >> 2) + (NSG / 4) * j): packed codes .x = coarse word `lane`
//                     (lane < WC), .y = fine word `lane` (lane < WF); plain8 = the lane's 8 u8 codes.
//   p6v_decode_store: trellis decode (simd shuffles, identical to fitq_decode_tile_sg) + SWAR `q - z_ct` -> TG int8.
// TG-uniform code switch (ref.ct is per expert matrix: every thread of the threadgroup takes the same case).
// ---------------------------------------------------------------------------------------------------------
template <int CT, uint NSG>
static inline void p6v_load_ct(thread uint2* raw, device const uint* streams, uint K, uint nrow0, uint k0, uint sg,
                               uint lane) {
    typedef FitqTraits<CT> Tr;
    constexpr uint NJ = 32u / NSG;  // tiles per simdgroup per chunk
    constexpr uint TS = NSG / 4u;   // n-tile step
    const uint tk = sg & 3u;
    const uint tn0 = sg >> 2;
    if constexpr (Tr::PLAIN) {
        device const uchar* u8 = reinterpret_cast<device const uchar*>(streams) +
                                 ulong(nrow0 + 16u * tn0 + (lane & 15u)) * ulong(K) + k0 + 16u * tk + 8u * (lane >> 4);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NJ; ++j) {
            raw[j] = *reinterpret_cast<device const uint2*>(u8 + ulong(16u * TS * j) * ulong(K));
        }
    } else {
        const ulong stride = ulong(K / 16u) * ulong(Tr::W) * ulong(TS);  // words per TS 16-row n-tiles
        device const uint* t0 =
            streams + (ulong(nrow0 / 16u + tn0) * ulong(K / 16u) + ulong(k0 / 16u + tk)) * ulong(Tr::W);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NJ; ++j) {
            device const uint* tile = t0 + ulong(j) * stride;
            raw[j].x = lane < Tr::WC ? tile[lane] : 0u;
            if constexpr (Tr::SPLIT) {
                raw[j].y = lane < Tr::WF ? tile[Tr::WC + lane] : 0u;
            } else {
                raw[j].y = 0u;
            }
        }
    }
}

// Trellis decode of one tile from the lane's raw words (same math as fitq_decode_tile_sg, loads hoisted out).
template <int CT> static inline uint2 p6v_decode(uint wc, uint wf, thread const FitqLaneMap& m) {
    typedef FitqTraits<CT> Tr;
    uint x0 = fitq_window(simd_shuffle(wc, ushort(m.j00)), simd_shuffle(wc, ushort(m.j10)), m.off0);
    uint x1 = fitq_window(simd_shuffle(wc, ushort(m.j01)), simd_shuffle(wc, ushort(m.j11)), m.off1);
    if constexpr (Tr::L == 24u) {
        x0 >>= 8;
        x1 >>= 8;
    }
    const uint ph0 = 2u * m.kh, ph1 = ph0 + 1u;
    if constexpr (!Tr::SPLIT) {
        return uint2(fitq_syav(x0, ph0), fitq_syav(x1, ph1));
    } else {
        const uint cv0 = Tr::Q2 ? fitq_coarse_q2(x0, ph0) : fitq_coarse_q3(x0, ph0);
        const uint cv1 = Tr::Q2 ? fitq_coarse_q2(x1, ph1) : fitq_coarse_q3(x1, ph1);
        uint fv0, fv1;
        if constexpr (Tr::F == 2u) {
            const uint u = simd_shuffle(wf, ushort(m.n));
            const uint sh = 4u * m.kh;
            fv0 = (u >> sh) & 0x03030303u;
            fv1 = (u >> (sh + 2u)) & 0x03030303u;
        } else if constexpr (Tr::F == 3u) {
            const uint g = m.n >> 1;
            const uint u0 = simd_shuffle(wf, ushort(3u * g));
            const uint u1 = simd_shuffle(wf, ushort(3u * g + 1u));
            const uint u2 = simd_shuffle(wf, ushort(3u * g + 2u));
            const uint sel = ((m.n & 1u) << 1) | m.kh;
            if (sel == 0u) {
                fv0 = u0 & 0x07070707u;
                fv1 = (u0 >> 3) & 0x07070707u;
            } else if (sel == 1u) {
                fv0 = u1 & 0x07070707u;
                fv1 = (u1 >> 3) & 0x07070707u;
            } else if (sel == 2u) {
                fv0 = u2 & 0x07070707u;
                fv1 = (u2 >> 3) & 0x07070707u;
            } else {
                fv0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fv1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
        } else {
            const uint u = simd_shuffle(wf, ushort(2u * m.n + m.kh));
            fv0 = u & 0x0F0F0F0Fu;
            fv1 = (u >> 4) & 0x0F0F0F0Fu;
        }
        return uint2(Tr::SC * cv0 + Tr::DELTA * fv0, Tr::SC * cv1 + Tr::DELTA * fv1);
    }
}

template <int CT, uint NSG>
static inline void p6v_decode_store_ct(threadgroup int8_t* wt, thread const uint2* raw, uint sg, uint lane) {
    constexpr uint NJ = 32u / NSG;
    constexpr uint TS = NSG / 4u;
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    threadgroup int8_t* dst = wt + (16u * (sg >> 2) + (lane & 15u)) * P6V_BK + 16u * (sg & 3u) + 8u * (lane >> 4);
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NJ; ++j) {
        uint2 v;
        if constexpr (FitqTraits<CT>::PLAIN) {
            v = raw[j];
        } else {
            v = p6v_decode<CT>(raw[j].x, raw[j].y, m);
        }
        *reinterpret_cast<threadgroup uint2*>(dst + 16u * TS * j * P6V_BK) =
            uint2(dyn_fitq_sub_z_swar<CT>(v.x), dyn_fitq_sub_z_swar<CT>(v.y));
    }
}

#define P6V_CT_SWITCH(CALL)          \
    switch (ct) {                    \
        case 0u: CALL(0); break;     \
        case 1u: CALL(1); break;     \
        case 2u: CALL(2); break;     \
        case 3u: CALL(3); break;     \
        case 4u: CALL(4); break;     \
        case 5u: CALL(5); break;     \
        case 6u: CALL(6); break;     \
        default: CALL(7); break;     \
    }

template <uint NSG>
static inline void p6v_load(uint ct, thread uint2* raw, device const uint* streams, uint K, uint nrow0, uint k0,
                            uint sg, uint lane) {
#define P6V_LOAD(C) p6v_load_ct<C, NSG>(raw, streams, K, nrow0, k0, sg, lane)
    P6V_CT_SWITCH(P6V_LOAD)
#undef P6V_LOAD
}

template <uint NSG>
static inline void p6v_decode_store(uint ct, threadgroup int8_t* wt, thread const uint2* raw, uint sg, uint lane) {
#define P6V_DEC(C) p6v_decode_store_ct<C, NSG>(wt, raw, sg, lane)
    P6V_CT_SWITCH(P6V_DEC)
#undef P6V_DEC
}

#define P6V_DBG_SKIP_NAX 16u     // profiling only (host `debug` bit0)
#define P6V_DBG_SKIP_DECODE 32u  // profiling only (host `debug` bit1)

// ---------------------------------------------------------------------------------------------------------
// bfloat x int8 tile GEMM over one 128-row matrix block (rows nrow0..), finished + rotated, handed row by row
// (4 values per lane: columns 4*lane .. 4*lane + 3) to `out(ml, float4)`.
// ---------------------------------------------------------------------------------------------------------
// Epilogue: finish (Δc row-sum correction, unit, s_row) the accumulator, stage 16 rows at a time into the 8 KiB
// stage[16][128] (aliasing the B buffer) and hand σ_out ⊙ Ĥ_128-rotated rows to `out`.
template <uint NSG, typename C, typename OUT>
static inline void p6v_epilogue(thread C& acc, uint mrows, thread const DynFitqExpertRef& ref, uint nrow0,
                                device const float* rsum, threadgroup float* stage, uint sg, uint lane,
                                thread OUT& out) {
    const float dc = p6v_delta_c(ref.ct);
    const float unit = ref.unit;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml < mrows) {
                acc[i] = ((acc[i] - dc * rsum[ml]) * unit) * fitq_f16(ref.s_row[nrow0 + nl]);
            }
        }
    }
    const uint npass = (mrows + 15u) / 16u;
    for (uint pass = 0u; pass < npass; ++pass) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dyn_nax_stage_rows(stage, acc, acc, mrows, pass);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint RPS = 16u / NSG;  // rows per simdgroup per 16-row pass
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < RPS; ++q) {
            const uint rr = RPS * sg + q;
            const uint ml = 16u * pass + rr;
            if (ml < mrows) {
                out(ml, dyn_nax_rot_row(stage + rr * P6V_BN, ref.out_signs, nrow0, lane));
            }
        }
    }
}

template <uint BM, uint NSG, typename OUT>
static inline void p6v_gemm_rot(device bfloat* Ahi, device bfloat* Alo, uint flags, bool split, uint K, uint mrows,
                                thread const DynFitqExpertRef& ref, uint nrow0, device const float* rsum,
                                threadgroup int8_t* wt, uint sg, uint lane, thread OUT& out) {
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(int(BM), int(P6V_BN), int(P6V_BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    using TA = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TB = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    TB tB(wt, dextents<int, 2>(int(P6V_BK), int(P6V_BN)), array<int, 2>{1, int(P6V_BK)});
    auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    const uint ct = ref.ct;
    const bool do_dec = (flags & P6V_DBG_SKIP_DECODE) == 0u;
    const bool do_nax = (flags & P6V_DBG_SKIP_NAX) == 0u;
    uint2 raw[32u / NSG];
    if (do_dec) {
        p6v_load<NSG>(ct, raw, ref.streams, K, nrow0, 0u, sg, lane);
    }
    for (uint k0 = 0u; k0 < K; k0 += P6V_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (do_dec) {
            p6v_decode_store<NSG>(ct, wt, raw, sg, lane);
            if (k0 + P6V_BK < K) {
                p6v_load<NSG>(ct, raw, ref.streams, K, nrow0, k0 + P6V_BK, sg, lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (do_nax) {
            TA tA(Ahi + k0, dextents<int, 2>(int(P6V_BK), int(BM)), array<int, 2>{1, int(K)});
            op.run(tA, tB, acc);
            if (split) {
                TA tL(Alo + k0, dextents<int, 2>(int(P6V_BK), int(BM)), array<int, 2>{1, int(K)});
                op.run(tL, tB, acc);
            }
        }
    }
    p6v_epilogue<NSG>(acc, mrows, ref, nrow0, rsum, reinterpret_cast<threadgroup float*>(wt), sg, lane, out);
}

// gate_up: gu[s, n] = rA(o) (gate rows n < d_ff, up rows d_ff + n; the GLU is fused into rot_down_p6v).
struct P6vGuOut {
    device ushort* y;  // gu + row0 * N + n0
    uint           N, lane;
    void operator()(uint ml, float4 o) {
        *reinterpret_cast<device uint2*>(y + ulong(ml) * ulong(N) + 4u * lane) =
            uint2(p6v_pack_bf2(o.x, o.y), p6v_pack_bf2(o.z, o.w));
    }
};

// down: y_sorted[s] = rA(rA(o) * w[a(s)]).
struct P6vDownOut {
    device ushort*       y;       // y + row0 * D + n0
    device const uint*   sorted;  // sorted + row0
    device const ushort* w;
    uint                 N, lane;
    void operator()(uint ml, float4 o) {
        const float wt = dyn_bf2f(w[sorted[ml]]);
        *reinterpret_cast<device uint2*>(y + ulong(ml) * ulong(N) + 4u * lane) =
            uint2(p6v_pack_bf2(dyn_rA(o.x) * wt, dyn_rA(o.y) * wt), p6v_pack_bf2(dyn_rA(o.z) * wt, dyn_rA(o.w) * wt));
    }
};

// Tile-size dispatch (t.w = BM chosen by the scan; TG-uniform).
template <uint BMAX, uint NSG, typename OUT>
static inline void p6v_tile(uint4 t, thread const DynFitqExpertRef& ref, device bfloat* Ahi, device bfloat* Alo,
                            uint flags, bool split, uint K, uint n0, device const float* rsum, threadgroup int8_t* wt,
                            uint sg, uint lane, thread OUT& out) {
    if (BMAX >= 64u && t.w == 64u) {
        p6v_gemm_rot<(BMAX >= 64u ? 64u : 32u), NSG>(Ahi, Alo, flags, split, K, t.z, ref, n0, rsum, wt, sg, lane, out);
    } else if (t.w == 16u) {
        p6v_gemm_rot<16u, NSG>(Ahi, Alo, flags, split, K, t.z, ref, n0, rsum, wt, sg, lane, out);
    } else {
        p6v_gemm_rot<32u, NSG>(Ahi, Alo, flags, split, K, t.z, ref, n0, rsum, wt, sg, lane, out);
    }
}

// Unified kernels (all codes, one dispatch per stage; 8 KiB threadgroup memory):
//   `_m32` : 4 simdgroups (128 threads), BM <= 32 (32 FP32 accumulator values per thread)
//   `_w8`  : 8 simdgroups (256 threads), BM <= 64 (<= 32 FP32 accumulator values per thread; one B decode feeds 64 rows)
#define P6V_GEMM_KERNELS(SUF, BMAX, NSG)                                                                             \
    kernel void dyn_fitq_moe_prefill_nax_gu##SUF##_p6v(                                                             \
        device const DynFitqExpertRef* refs [[buffer(0)]], device bfloat* xs_hi [[buffer(1)]],                      \
        device bfloat* xs_lo [[buffer(2)]], device const float* xs_sum [[buffer(3)]],                               \
        device const uint4* tiles [[buffer(4)]], device ushort* gu [[buffer(5)]],                                   \
        constant DynFitqMoePrefillP6vParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],                    \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                      \
        threadgroup uint tg_raw[(P6V_BN * P6V_BK) / 4u];  /* 8 KiB: B chunk / 16-row FP32 epilogue stage */      \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                     \
        const uint4 t = tiles[tg.y];                                                                                \
        if (t.z == 0u) {                                                                                            \
            return;                                                                                                 \
        }                                                                                                           \
        const DynFitqExpertRef ref = refs[t.x];                                                                     \
        const uint n0 = tg.x * P6V_BN;                                                                              \
        P6vGuOut o;                                                                                                 \
        o.y = gu + ulong(t.y) * ulong(p.N) + n0;                                                                    \
        o.N = p.N;                                                                                                  \
        o.lane = lane;                                                                                              \
        const ulong a0 = ulong(t.y) * ulong(p.K);                                                                   \
        p6v_tile<BMAX, NSG>(t, ref, xs_hi + a0, xs_lo + a0, p.flags, (p.flags & P6V_SPLIT_GU) != 0u, p.K, n0,       \
                            xs_sum + t.y, wt, sg, lane, o);                                                         \
    }                                                                                                               \
    kernel void dyn_fitq_moe_prefill_nax_dn##SUF##_p6v(                                                             \
        device const DynFitqExpertRef* refs [[buffer(0)]], device bfloat* hs_hi [[buffer(1)]],                      \
        device bfloat* hs_lo [[buffer(2)]], device const float* hs_sum [[buffer(3)]],                               \
        device const uint4* tiles [[buffer(4)]], device const uint* sorted [[buffer(5)]],                           \
        device const ushort* w [[buffer(6)]], device ushort* y [[buffer(7)]],                                       \
        constant DynFitqMoePrefillP6vParams& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],                    \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                      \
        threadgroup uint tg_raw[(P6V_BN * P6V_BK) / 4u];                                                            \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                     \
        const uint4 t = tiles[tg.y];                                                                                \
        if (t.z == 0u) {                                                                                            \
            return;                                                                                                 \
        }                                                                                                           \
        const DynFitqExpertRef ref = refs[t.x];                                                                     \
        const uint n0 = tg.x * P6V_BN;                                                                              \
        P6vDownOut o;                                                                                               \
        o.y = y + ulong(t.y) * ulong(p.N) + n0;                                                                     \
        o.sorted = sorted + t.y;                                                                                    \
        o.w = w;                                                                                                    \
        o.N = p.N;                                                                                                  \
        o.lane = lane;                                                                                              \
        const ulong a0 = ulong(t.y) * ulong(p.K);                                                                   \
        p6v_tile<BMAX, NSG>(t, ref, hs_hi + a0, hs_lo + a0, p.flags, (p.flags & P6V_SPLIT_DN) != 0u, p.K, n0,       \
                            hs_sum + t.y, wt, sg, lane, o);                                                         \
    }

P6V_GEMM_KERNELS(_m32, 32u, 4u)
P6V_GEMM_KERNELS(_w8, 64u, 8u)

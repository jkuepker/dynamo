// shaders/qwen4/qw4_fp8b128_moe_prefill_nax.metal — Qwen4 M3.1 grouped routed-expert FP8_Block128 MoE
// prefill on the M5 NAX, compiled -ffast-math by file name.
//
// Contract §7.1 / §7.3 / §7.4:
//   W[n, k] = e4m3(Wq[n, k]) * S[n / 128, k / 128]           (S = weight_scale_inv, multiplicative, F32)
//   g = rA(Wg x), u = rA(Wu x), h = rA(rA(silu(g)) * u), y_e = rA(rA(Wd h) * w_k)
//   out = rA( sum_{experts ascending id} y_e + rA(sigma_s * s) )      (FP32 sum, one rounding; + HcWrite)
// The K loop splits at every 128 columns: each 128-K block product is a FRESH FP32 cooperative-tensor partial,
// scaled by its scalar S[n_blk, k_blk] (an N tile of 32 / 64 columns never straddles a 128-row block) and
// added to the FP32 accumulator — the scale is never folded into a half / bfloat tile.
//
// Range-guarded dual path per (expert, 64-row M tile) — decided on integer |x| bits (fast-math safe):
//   Path A  amax_bits <= bits(65504.0f): activations pre-cast to half (exact for 2^-14 <= |x| <= 65504),
//           zero-staging `matmul2d<half, metal_fp8_e4m3_format, float>` straight from device memory.
//   Path B  otherwise (|x| > 65504, Inf, NaN): raw E4M3 decoded EXACTLY to threadgroup bfloat (LUT), then
//           `matmul2d<bfloat, bfloat, float>` against the BF16 activations (no FP16 overflow possible).
// The gate/up input is x; the down input is the SwiGLU intermediate h (its per-row amax is reduced in the
// gate/up epilogue), so the guard is applied independently to both GEMMs.
//
// Bucketing (deterministic): scan (histogram + exclusive offsets + per-expert M-tile map, one threadgroup)
//   -> bucket (per expert, ascending assignment index a = t * top_k + slot) -> gather:
//   M5 (default): gather_tile, one threadgroup per M tile: x rows -> sorted half copies + per-row amax; the BF16
//     copy is written only for tiles that will run Path B (Path-A dead-write elimination).
//   M4 (DYNAMO_NO_QW4_M5_NAX_OPT=1): gather, one threadgroup per row: BF16 + half copies of every row + amax.
// Both give bit-identical GEMM inputs for every tile's path. Grouped GEMM grids are (max_tiles, N tiles);
// tiles >= n_tiles exit.

#include "qw4_nax_common.h"

using namespace mpp::tensor_ops;

constant constexpr uint kQw4MoeBM   = QW4_NAX_MOE_BM;
constant constexpr uint kQw4MoeGuBN = QW4_NAX_MOE_GU_BN;
constant constexpr uint kQw4MoeDnBN = QW4_NAX_MOE_DN_BN;

static inline float qw4_moe_silu(float x) {
    return precise::divide(x, 1.0f + precise::exp(-x));
}

// Exact E4M3 -> BF16 bits LUT (256 entries) in threadgroup memory.
static inline void qw4_moe_build_lut(threadgroup ushort* lut, uint tid, uint nthreads) {
    for (uint v = tid; v < 256u; v += nthreads) {
        lut[v] = qw4_f2bf(qw4_e4m3_to_f32(v));
    }
}

// Path decision for rows [row0, row0 + nrows): every thread returns the same answer (true = Path A).
static inline bool qw4_moe_path_a(device const uint* amax, uint row0, uint nrows, uint force,
                                  threadgroup atomic_uint* flag, uint tid) {
    if (force == 1u) {
        return true;
    }
    if (force == 2u) {
        return false;
    }
    if (tid == 0u) {
        atomic_store_explicit(flag, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nrows && amax[row0 + tid] > QW4_NAX_FP16_MAX_BITS) {
        atomic_store_explicit(flag, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return atomic_load_explicit(flag, memory_order_relaxed) == 0u;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_moe_prefill_nax_scan: histogram -> offsets[E + 1], counts[E], tile map, n_tiles; zero h_amax.
// Buffers: 0 ids I32 [n_assign] | 1 offsets U32 [E + 1] | 2 counts U32 [E] | 3 tile_expert U32 [max_tiles]
//          4 tile_mt U32 [max_tiles] | 5 n_tiles U32 [1] | 6 h_amax U32 [n_assign + 64] | 7 params
// Grid 1 x 1024.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_moe_prefill_nax_scan(
    device const int*         ids         [[buffer(0)]],
    device uint*              offsets     [[buffer(1)]],
    device uint*              counts      [[buffer(2)]],
    device uint*              tile_expert [[buffer(3)]],
    device uint*              tile_mt     [[buffer(4)]],
    device uint*              n_tiles     [[buffer(5)]],
    device uint*              h_amax      [[buffer(6)]],
    constant Qw4NaxMoeParams& p           [[buffer(7)]],
    uint                      tid         [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[1024];
    const uint E = min(p.n_experts, 1024u);
    for (uint e = tid; e < 1024u; e += 1024u) {
        atomic_store_explicit(&hist[e], 0u, memory_order_relaxed);
    }
    for (uint i = tid; i < p.n_assign + kQw4MoeBM; i += 1024u) {
        h_amax[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = tid; a < p.n_assign; a += 1024u) {
        const int e = ids[a];
        if (e >= 0 && uint(e) < E) {
            atomic_fetch_add_explicit(&hist[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint off = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < E; ++e) {
            const uint ce = atomic_load_explicit(&hist[e], memory_order_relaxed);
            offsets[e] = off;
            counts[e] = ce;
            const uint tiles = (ce + kQw4MoeBM - 1u) / kQw4MoeBM;
            for (uint m = 0u; m < tiles && nt < p.max_tiles; ++m) {
                tile_expert[nt] = e;
                tile_mt[nt] = m;
                ++nt;
            }
            off += ce;
        }
        offsets[E] = off;
        n_tiles[0] = nt;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_moe_prefill_nax_bucket: per expert, ascending assignment order -> sorted_assign, inv.
// Buffers: 0 ids | 1 offsets | 2 counts | 3 sorted_assign U32 [n_assign] | 4 inv U32 [n_assign] | 5 params
// Grid E x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_moe_prefill_nax_bucket(
    device const int*         ids           [[buffer(0)]],
    device const uint*        offsets       [[buffer(1)]],
    device const uint*        counts        [[buffer(2)]],
    device uint*              sorted_assign [[buffer(3)]],
    device uint*              inv           [[buffer(4)]],
    constant Qw4NaxMoeParams& p             [[buffer(5)]],
    uint                      e             [[threadgroup_position_in_grid]],
    uint                      tid           [[thread_index_in_threadgroup]],
    uint                      sg            [[simdgroup_index_in_threadgroup]],
    uint                      lane          [[thread_index_in_simdgroup]])
{
    threadgroup uint sg_tot[8];
    const uint ce = counts[e];
    if (ce == 0u) {
        return;
    }
    const uint base = offsets[e];
    uint run = 0u;
    for (uint a0 = 0u; a0 < p.n_assign && run < ce; a0 += 256u) {
        const uint a = a0 + tid;
        const uint m = (a < p.n_assign && ids[a] == int(e)) ? 1u : 0u;
        const uint ex = simd_prefix_exclusive_sum(m);
        if (lane == 31u) {
            sg_tot[sg] = ex + m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = 0u;
        uint total = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            before += (i < sg) ? sg_tot[i] : 0u;
            total += sg_tot[i];
        }
        if (m != 0u) {
            const uint pos = base + run + before + ex;
            sorted_assign[pos] = a;
            inv[a] = pos;
        }
        run += total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_moe_prefill_nax_gather: sorted row s <- x[sorted_assign[s] / top_k] as BF16 + half + amax bits.
// Buffers: 0 x BF16 [T, x_stride] | 1 sorted_assign | 2 xs_bf16 [n_assign + 64, D] | 3 xs_half
//          4 x_amax U32 | 5 params. Grid n_assign x 64.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_moe_prefill_nax_gather(
    device const ushort*      x             [[buffer(0)]],
    device const uint*        sorted_assign [[buffer(1)]],
    device ushort*            xs_bf16       [[buffer(2)]],
    device half*              xs_half       [[buffer(3)]],
    device uint*              x_amax        [[buffer(4)]],
    constant Qw4NaxMoeParams& p             [[buffer(5)]],
    uint                      s             [[threadgroup_position_in_grid]],
    uint                      tid           [[thread_index_in_threadgroup]],
    uint                      sg            [[simdgroup_index_in_threadgroup]],
    uint                      lane          [[thread_index_in_simdgroup]])
{
    threadgroup uint red[2];
    const uint t = sorted_assign[s] / p.top_k;
    device const ushort* src = x + ulong(t) * p.x_stride;
    device ushort* db = xs_bf16 + ulong(s) * p.d_model;
    device half* dh = xs_half + ulong(s) * p.d_model;
    uint am = 0u;
    for (uint c = tid * 8u; c < p.d_model; c += 64u * 8u) {
        const uint4 v = *reinterpret_cast<device const uint4*>(src + c);
        *reinterpret_cast<device uint4*>(db + c) = v;
        const uint w[4] = {v.x, v.y, v.z, v.w};
        half hv[8];
        for (uint i = 0u; i < 4u; ++i) {
            const uint lo = w[i] & 0xFFFFu;
            const uint hi = w[i] >> 16;
            am = max(am, max(qw4_nax_abs_bits_bf(ushort(lo)), qw4_nax_abs_bits_bf(ushort(hi))));
            hv[2u * i] = half(qw4_bf2f(ushort(lo)));
            hv[2u * i + 1u] = half(qw4_bf2f(ushort(hi)));
        }
        *reinterpret_cast<device half4*>(dh + c) = half4(hv[0], hv[1], hv[2], hv[3]);
        *reinterpret_cast<device half4*>(dh + c + 4u) = half4(hv[4], hv[5], hv[6], hv[7]);
    }
    am = simd_max(am);
    if (lane == 0u) {
        red[sg] = am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        x_amax[s] = max(red[0], red[1]);
    }
}

// Tile header shared by the per-tile gather and the two grouped GEMMs.
struct Qw4MoeTile {
    uint e;
    uint row0;
    uint nrows;
};

static inline bool qw4_moe_tile(device const uint* n_tiles, device const uint* tile_expert,
                                device const uint* tile_mt, device const uint* offsets, device const uint* counts,
                                uint tile, thread Qw4MoeTile& T) {
    if (tile >= n_tiles[0]) {
        return false;
    }
    T.e = tile_expert[tile];
    const uint mt = tile_mt[tile];
    T.row0 = offsets[T.e] + mt * kQw4MoeBM;
    T.nrows = min(kQw4MoeBM, counts[T.e] - mt * kQw4MoeBM);
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_moe_prefill_nax_gather_tile (M5): per M tile, sorted rows <- x as half + amax bits; the BF16 copy
// is written only when THIS tile will run Path B, using exactly qw4_moe_path_a's predicate (force 2 -> always,
// force 1 -> never, else tile amax > bits(65504)). Path A tiles never read xs_bf16, and a Path B tile reads all
// of its rows, so a per-row decision would be wrong. xs_half / x_amax / (Path B) xs_bf16 are bit-identical to
// qw4_fp8b128_moe_prefill_nax_gather (rollback DYNAMO_NO_QW4_M5_NAX_OPT=1).
// Buffers: 0 x | 1 sorted_assign | 2 xs_bf16 | 3 xs_half | 4 x_amax | 5 offsets | 6 counts | 7 tile_expert
//          8 tile_mt | 9 n_tiles | 10 params. Grid max_tiles x 256 (tiles >= n_tiles exit).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_moe_prefill_nax_gather_tile(
    device const ushort*      x             [[buffer(0)]],
    device const uint*        sorted_assign [[buffer(1)]],
    device ushort*            xs_bf16       [[buffer(2)]],
    device half*              xs_half       [[buffer(3)]],
    device uint*              x_amax        [[buffer(4)]],
    device const uint*        offsets       [[buffer(5)]],
    device const uint*        counts        [[buffer(6)]],
    device const uint*        tile_expert   [[buffer(7)]],
    device const uint*        tile_mt       [[buffer(8)]],
    device const uint*        n_tiles       [[buffer(9)]],
    constant Qw4NaxMoeParams& p             [[buffer(10)]],
    uint                      tile          [[threadgroup_position_in_grid]],
    uint                      sg            [[simdgroup_index_in_threadgroup]],
    uint                      lane          [[thread_index_in_simdgroup]])
{
    threadgroup uint sg_max[8];
    Qw4MoeTile T;
    if (!qw4_moe_tile(n_tiles, tile_expert, tile_mt, offsets, counts, tile, T)) {
        return;
    }
    const uint D = p.d_model;
    uint tmax = 0u;
    for (uint m = sg; m < T.nrows; m += 8u) {
        const uint s = T.row0 + m;
        device const ushort* src = x + ulong(sorted_assign[s] / p.top_k) * p.x_stride;
        device half* dh = xs_half + ulong(s) * D;
        uint am = 0u;
        for (uint c = lane * 8u; c < D; c += 32u * 8u) {
            const uint4 v = *reinterpret_cast<device const uint4*>(src + c);
            const uint w[4] = {v.x, v.y, v.z, v.w};
            half hv[8];
            for (uint i = 0u; i < 4u; ++i) {
                const uint lo = w[i] & 0xFFFFu;
                const uint hi = w[i] >> 16;
                am = max(am, max(qw4_nax_abs_bits_bf(ushort(lo)), qw4_nax_abs_bits_bf(ushort(hi))));
                hv[2u * i] = half(qw4_bf2f(ushort(lo)));
                hv[2u * i + 1u] = half(qw4_bf2f(ushort(hi)));
            }
            *reinterpret_cast<device half4*>(dh + c) = half4(hv[0], hv[1], hv[2], hv[3]);
            *reinterpret_cast<device half4*>(dh + c + 4u) = half4(hv[4], hv[5], hv[6], hv[7]);
        }
        am = simd_max(am);
        if (lane == 0u) {
            x_amax[s] = am;
        }
        tmax = max(tmax, am);
    }
    bool write_bf16;
    if (p.force_path == 1u) {
        write_bf16 = false;
    } else if (p.force_path == 2u) {
        write_bf16 = true;
    } else {
        if (lane == 0u) {
            sg_max[sg] = tmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tm = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            tm = max(tm, sg_max[i]);
        }
        write_bf16 = tm > QW4_NAX_FP16_MAX_BITS;
    }
    if (!write_bf16) {
        return;
    }
    for (uint m = sg; m < T.nrows; m += 8u) {
        const uint s = T.row0 + m;
        device const ushort* src = x + ulong(sorted_assign[s] / p.top_k) * p.x_stride;
        device ushort* db = xs_bf16 + ulong(s) * D;
        for (uint c = lane * 8u; c < D; c += 32u * 8u) {
            *reinterpret_cast<device uint4*>(db + c) = *reinterpret_cast<device const uint4*>(src + c);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Grouped GEMM core: acc[64 x BN] = sum_kb S[n_blk, kb] * (A[rows, kb] . W[n0 .., kb]^T)
//   Path A: A half (device), W fp8_e4m3 (device), zero staging.
//   Path B: A bfloat (device), W decoded to threadgroup bfloat [BN x 128] per K block.
// Results are handed to `epi(ct)` (a cooperative tensor of the active path, FP32).
// ---------------------------------------------------------------------------------------------------------
template <uint BN, uint NMAT>
struct Qw4MoeMats {
    device uchar*       w[NMAT];   // expert weight base (row-major [N, K] E4M3)
    device const float* s[NMAT];   // scale rows for this N block: s[kb]
};

// Exact E4M3 -> bfloat decode of one [BN x 128] weight block (rows >= ncols / columns >= kc zero-filled) into
// threadgroup memory (row stride 128). 128 threads, 4 codes per thread-iteration.
template <uint BN>
static inline void qw4_moe_decode_tile(threadgroup bfloat* wt, device const uchar* src, uint K, uint ncols, uint kc,
                                       threadgroup const ushort* lut, uint tid) {
    for (uint u = tid; u < BN * 32u; u += 128u) {
        const uint rr = u / 32u;
        const uint q4 = (u % 32u) * 4u;
        uint wv = 0u;
        if (rr < ncols && q4 < kc) {
            wv = *reinterpret_cast<device const uint*>(src + ulong(rr) * K + q4);
        }
        const ushort b0 = lut[wv & 0xFFu];
        const ushort b1 = lut[(wv >> 8) & 0xFFu];
        const ushort b2 = lut[(wv >> 16) & 0xFFu];
        const ushort b3 = lut[wv >> 24];
        *reinterpret_cast<threadgroup uint2*>(wt + rr * 128u + q4) =
            uint2(uint(b0) | (uint(b1) << 16), uint(b2) | (uint(b3) << 16));
    }
}

template <uint BN, uint NMAT, typename EPI>
static inline void qw4_moe_gemm_a(device half* A, uint K, thread const Qw4MoeMats<BN, NMAT>& W, uint n0, uint N,
                                  thread EPI& epi) {
    if ((K & 127u) == 0u && n0 + BN <= N) {
        // Interior fast path: static [64 x 128] x [BN x 128] blocks (no bounds handling in the NAX op).
        constexpr auto sdesc = matmul2d_descriptor(int(kQw4MoeBM), int(BN), 128, false, true, false,
                                                   matmul2d_descriptor::mode::multiply);
        matmul2d<sdesc, execution_simdgroups<4>> sop;
        using sa = tensor<device half, extents<int, 128, int(kQw4MoeBM)>, tensor_inline>;
        using sw = tensor<device metal_fp8_e4m3_format, extents<int, 128, int(BN)>, tensor_inline>;
        // Two independent FP32 partials in flight (gate + up of one K block, or two consecutive K blocks of
        // the single down matrix) so the second NAX product overlaps the first one's scale-accumulate. The
        // accumulation order (ascending K block, per matrix) is unchanged.
        auto p0   = sop.template get_destination_cooperative_tensor<sa, sw, float>();
        auto p1   = sop.template get_destination_cooperative_tensor<sa, sw, float>();
        auto acc0 = sop.template get_destination_cooperative_tensor<sa, sw, float>();
        auto acc1 = sop.template get_destination_cooperative_tensor<sa, sw, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
        const uint nkb = K / 128u;
        uint kb = 0u;
        if constexpr (NMAT == 2u) {
            for (; kb < nkb; ++kb) {
                const uint k0 = kb * 128u;
                sa tA(A + k0, extents<int, 128, int(kQw4MoeBM)>(), array<int, 2>{1, int(K)});
                sw tW0(W.w[0] + ulong(n0) * K + k0, extents<int, 128, int(BN)>(), array<int, 2>{1, int(K)});
                sw tW1(W.w[1] + ulong(n0) * K + k0, extents<int, 128, int(BN)>(), array<int, 2>{1, int(K)});
                sop.run(tA, tW0, p0);
                sop.run(tA, tW1, p1);
                const float s0 = W.s[0][kb];
                const float s1 = W.s[1][kb];
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
                    acc0[i] = fma(p0[i], s0, acc0[i]);
                    acc1[i] = fma(p1[i], s1, acc1[i]);
                }
            }
        } else {
            device uchar* wb = W.w[0] + ulong(n0) * K;
            for (; kb + 1u < nkb; kb += 2u) {
                const uint k0 = kb * 128u;
                sa tA0(A + k0, extents<int, 128, int(kQw4MoeBM)>(), array<int, 2>{1, int(K)});
                sa tA1(A + k0 + 128u, extents<int, 128, int(kQw4MoeBM)>(), array<int, 2>{1, int(K)});
                sw tW0(wb + k0, extents<int, 128, int(BN)>(), array<int, 2>{1, int(K)});
                sw tW1(wb + k0 + 128u, extents<int, 128, int(BN)>(), array<int, 2>{1, int(K)});
                sop.run(tA0, tW0, p0);
                sop.run(tA1, tW1, p1);
                const float s0 = W.s[0][kb];
                const float s1 = W.s[0][kb + 1u];
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
                    acc0[i] = fma(p1[i], s1, fma(p0[i], s0, acc0[i]));
                }
            }
            if (kb < nkb) {
                const uint k0 = kb * 128u;
                sa tA0(A + k0, extents<int, 128, int(kQw4MoeBM)>(), array<int, 2>{1, int(K)});
                sw tW0(wb + k0, extents<int, 128, int(BN)>(), array<int, 2>{1, int(K)});
                sop.run(tA0, tW0, p0);
                const float s0 = W.s[0][kb];
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < p0.get_capacity(); ++i) {
                    acc0[i] = fma(p0[i], s0, acc0[i]);
                }
            }
        }
        epi(acc0, acc1);
        return;
    }
    constexpr auto desc = matmul2d_descriptor(int(kQw4MoeBM), int(BN), static_cast<int>(dynamic_extent), false, true,
                                              false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tw = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline>;
    const int ncols = int(min(BN, N - n0));
    auto part = op.template get_destination_cooperative_tensor<ta, tw, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<ta, tw, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }
    const uint nkb = (K + 127u) / 128u;
    for (uint kb = 0u; kb < nkb; ++kb) {
        const uint k0 = kb * 128u;
        const int kc = int(min(128u, K - k0));
        ta tA(A + k0, dextents<int, 2>(kc, int(kQw4MoeBM)), array<int, 2>{1, int(K)});
        for (uint mi = 0u; mi < NMAT; ++mi) {
            tw tW(W.w[mi] + ulong(n0) * K + k0, dextents<int, 2>(kc, ncols),
                  array<int, 2>{1, int(K)});
            op.run(tA, tW, part);
            const float sc = W.s[mi][kb];
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                if (part.is_valid_element(i)) {
                    if (mi == 0u) {
                        acc0[i] = fma(part[i], sc, acc0[i]);
                    } else {
                        acc1[i] = fma(part[i], sc, acc1[i]);
                    }
                }
            }
        }
    }
    epi(acc0, acc1);
}

template <uint BN, uint NMAT, typename EPI>
static inline void qw4_moe_gemm_b(device bfloat* A, uint K, thread const Qw4MoeMats<BN, NMAT>& W, uint n0, uint N,
                                  threadgroup bfloat* wt, threadgroup const ushort* lut, uint tid, thread EPI& epi) {
    if ((K & 127u) == 0u && n0 + BN <= N) {
        // Interior fast path: static extents, full 128-column decode without bounds checks.
        constexpr auto sdesc = matmul2d_descriptor(int(kQw4MoeBM), int(BN), 128, false, true, false,
                                                   matmul2d_descriptor::mode::multiply);
        matmul2d<sdesc, execution_simdgroups<4>> sop;
        using sa = tensor<device bfloat, extents<int, 128, int(kQw4MoeBM)>, tensor_inline>;
        using sw = tensor<threadgroup bfloat, extents<int, 128, int(BN)>, tensor_inline>;
        auto part = sop.template get_destination_cooperative_tensor<sa, sw, float>();
        auto acc0 = sop.template get_destination_cooperative_tensor<sa, sw, float>();
        auto acc1 = sop.template get_destination_cooperative_tensor<sa, sw, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
        const uint nkb = K / 128u;
        sw tW(wt, extents<int, 128, int(BN)>(), array<int, 2>{1, 128});
        for (uint kb = 0u; kb < nkb; ++kb) {
            const uint k0 = kb * 128u;
            sa tA(A + k0, extents<int, 128, int(kQw4MoeBM)>(), array<int, 2>{1, int(K)});
            _Pragma("clang loop unroll(full)")
            for (uint mi = 0u; mi < NMAT; ++mi) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qw4_moe_decode_tile<BN>(wt, W.w[mi] + ulong(n0) * K + k0, K, BN, 128u, lut, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sop.run(tA, tW, part);
                const float sc = W.s[mi][kb];
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                    if (mi == 0u) {
                        acc0[i] = fma(part[i], sc, acc0[i]);
                    } else {
                        acc1[i] = fma(part[i], sc, acc1[i]);
                    }
                }
            }
        }
        epi(acc0, acc1);
        return;
    }
    constexpr auto desc = matmul2d_descriptor(int(kQw4MoeBM), int(BN), static_cast<int>(dynamic_extent), false, true,
                                              false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tw = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    const uint ncols = min(BN, N - n0);
    auto part = op.template get_destination_cooperative_tensor<ta, tw, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<ta, tw, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }
    const uint nkb = (K + 127u) / 128u;
    for (uint kb = 0u; kb < nkb; ++kb) {
        const uint k0 = kb * 128u;
        const uint kc = min(128u, K - k0);
        ta tA(A + k0, dextents<int, 2>(int(kc), int(kQw4MoeBM)), array<int, 2>{1, int(K)});
        tw tW(wt, dextents<int, 2>(int(kc), int(ncols)), array<int, 2>{1, 128});
        for (uint mi = 0u; mi < NMAT; ++mi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qw4_moe_decode_tile<BN>(wt, W.w[mi] + ulong(n0) * K + k0, K, ncols, kc, lut, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, part);
            const float sc = W.s[mi][kb];
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                if (part.is_valid_element(i)) {
                    if (mi == 0u) {
                        acc0[i] = fma(part[i], sc, acc0[i]);
                    } else {
                        acc1[i] = fma(part[i], sc, acc1[i]);
                    }
                }
            }
        }
    }
    epi(acc0, acc1);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_moe_prefill_nax_gate_up: h[s, n] = rA(rA(silu(rA(g))) * rA(u)) for the 64 sorted rows of a tile.
// Buffers: 0 xs_bf16 | 1 xs_half | 2 x_amax | 3 offsets | 4 counts | 5 tile_expert | 6 tile_mt | 7 n_tiles
//          8 Wg U8 [E, I, D] | 9 Sg F32 [E, I/128, D/128] | 10 Wu | 11 Su | 12 h_bf16 [n_assign + 64, I]
//          13 h_half | 14 h_amax U32 | 15 stats U32 [4] | 16 params.
// Grid (max_tiles, ceil(I / QW4_NAX_MOE_GU_BN)) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_moe_prefill_nax_gate_up(
    device bfloat*            xs_bf16     [[buffer(0)]],
    device half*              xs_half     [[buffer(1)]],
    device const uint*        x_amax      [[buffer(2)]],
    device const uint*        offsets     [[buffer(3)]],
    device const uint*        counts      [[buffer(4)]],
    device const uint*        tile_expert [[buffer(5)]],
    device const uint*        tile_mt     [[buffer(6)]],
    device const uint*        n_tiles     [[buffer(7)]],
    device uchar*             wg          [[buffer(8)]],
    device const float*       sg_scale    [[buffer(9)]],
    device uchar*             wu          [[buffer(10)]],
    device const float*       su_scale    [[buffer(11)]],
    device ushort*            h_bf16      [[buffer(12)]],
    device half*              h_half      [[buffer(13)]],
    device atomic_uint*       h_amax      [[buffer(14)]],
    device atomic_uint*       stats       [[buffer(15)]],
    constant Qw4NaxMoeParams& p           [[buffer(16)]],
    uint2                     tg          [[threadgroup_position_in_grid]],
    uint                      tid         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat      wt[kQw4MoeGuBN * 128u];
    threadgroup ushort      lut[256];
    threadgroup atomic_uint flag;
    threadgroup atomic_uint row_amax[kQw4MoeBM];

    Qw4MoeTile T;
    if (!qw4_moe_tile(n_tiles, tile_expert, tile_mt, offsets, counts, tg.x, T)) {
        return;
    }
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint n0 = tg.y * kQw4MoeGuBN;
    if (tid < kQw4MoeBM) {
        atomic_store_explicit(&row_amax[tid], 0u, memory_order_relaxed);
    }
    const bool path_a = qw4_moe_path_a(x_amax, T.row0, T.nrows, p.force_path, &flag, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.write_stats != 0u && tg.y == 0u && tid == 0u) {
        atomic_fetch_add_explicit(&stats[path_a ? 0u : 1u], 1u, memory_order_relaxed);
    }

    const uint nkb = (D + 127u) / 128u;
    Qw4MoeMats<kQw4MoeGuBN, 2> W;
    W.w[0] = wg + ulong(T.e) * I * D;
    W.w[1] = wu + ulong(T.e) * I * D;
    const ulong srow = (ulong(T.e) * ((I + 127u) / 128u) + n0 / 128u) * nkb;
    W.s[0] = sg_scale + srow;
    W.s[1] = su_scale + srow;

    auto epi = [&](thread auto& ag, thread auto& au) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ag.get_capacity(); ++i) {
            if (!ag.is_valid_element(i)) {
                continue;
            }
            const auto cc = ag.get_multidimensional_index(i);
            const uint row = uint(cc[1]);
            const uint n = n0 + uint(cc[0]);
            if (row >= T.nrows || n >= I) {
                continue;
            }
            const float g = qw4_rA(ag[i]);
            const float u = qw4_rA(au[i]);
            const ushort hb = qw4_f2bf(qw4_rA(qw4_moe_silu(g)) * u);
            const ulong hi = ulong(T.row0 + row) * I + n;
            h_bf16[hi] = hb;
            h_half[hi] = half(qw4_bf2f(hb));
            atomic_fetch_max_explicit(&row_amax[row], qw4_nax_abs_bits_bf(hb), memory_order_relaxed);
        }
    };
    if (path_a) {
        qw4_moe_gemm_a<kQw4MoeGuBN, 2>(xs_half + ulong(T.row0) * D, D, W, n0, I, epi);
    } else {
        qw4_moe_build_lut(lut, tid, 128u);
        qw4_moe_gemm_b<kQw4MoeGuBN, 2>(xs_bf16 + ulong(T.row0) * D, D, W, n0, I, wt, lut, tid, epi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T.nrows) {
        atomic_fetch_max_explicit(&h_amax[T.row0 + tid], atomic_load_explicit(&row_amax[tid], memory_order_relaxed),
                                  memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_moe_prefill_nax_down: y_sorted[s, n] = rA(rA(Wd_e . h[s]) * w[a]),  a = sorted_assign[s].
// Buffers: 0 h_bf16 | 1 h_half | 2 h_amax | 3 offsets | 4 counts | 5 tile_expert | 6 tile_mt | 7 n_tiles
//          8 Wd U8 [E, D, I] | 9 Sd F32 [E, D/128, I/128] | 10 sorted_assign | 11 weights BF16 [n_assign]
//          12 y_sorted BF16 [n_assign, D] | 13 stats U32 [4] | 14 params.
// Grid (max_tiles, ceil(D / 64)) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_moe_prefill_nax_down(
    device bfloat*            h_bf16        [[buffer(0)]],
    device half*              h_half        [[buffer(1)]],
    device const uint*        h_amax        [[buffer(2)]],
    device const uint*        offsets       [[buffer(3)]],
    device const uint*        counts        [[buffer(4)]],
    device const uint*        tile_expert   [[buffer(5)]],
    device const uint*        tile_mt       [[buffer(6)]],
    device const uint*        n_tiles       [[buffer(7)]],
    device uchar*             wd            [[buffer(8)]],
    device const float*       sd_scale      [[buffer(9)]],
    device const uint*        sorted_assign [[buffer(10)]],
    device const ushort*      wts           [[buffer(11)]],
    device ushort*            y_sorted      [[buffer(12)]],
    device atomic_uint*       stats         [[buffer(13)]],
    constant Qw4NaxMoeParams& p             [[buffer(14)]],
    uint2                     tg            [[threadgroup_position_in_grid]],
    uint                      tid           [[thread_index_in_threadgroup]])
{
    threadgroup bfloat      wt[kQw4MoeDnBN * 128u];
    threadgroup ushort      lut[256];
    threadgroup atomic_uint flag;
    threadgroup float       row_w[kQw4MoeBM];

    Qw4MoeTile T;
    if (!qw4_moe_tile(n_tiles, tile_expert, tile_mt, offsets, counts, tg.x, T)) {
        return;
    }
    const uint D = p.d_model;
    const uint I = p.d_ff;
    const uint n0 = tg.y * kQw4MoeDnBN;
    if (tid < kQw4MoeBM) {
        row_w[tid] = (tid < T.nrows) ? qw4_bf2f(wts[sorted_assign[T.row0 + tid]]) : 0.0f;
    }
    const bool path_a = qw4_moe_path_a(h_amax, T.row0, T.nrows, p.force_path, &flag, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.write_stats != 0u && tg.y == 0u && tid == 0u) {
        atomic_fetch_add_explicit(&stats[path_a ? 2u : 3u], 1u, memory_order_relaxed);
    }

    const uint nkb = (I + 127u) / 128u;
    Qw4MoeMats<kQw4MoeDnBN, 1> W;
    W.w[0] = wd + ulong(T.e) * D * I;
    W.s[0] = sd_scale + (ulong(T.e) * ((D + 127u) / 128u) + n0 / 128u) * nkb;

    auto epi = [&](thread auto& acc, thread auto&) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) {
                continue;
            }
            const auto cc = acc.get_multidimensional_index(i);
            const uint row = uint(cc[1]);
            const uint n = n0 + uint(cc[0]);
            if (row >= T.nrows || n >= D) {
                continue;
            }
            y_sorted[ulong(T.row0 + row) * D + n] = qw4_f2bf(qw4_rA(acc[i]) * row_w[row]);
        }
    };
    if (path_a) {
        qw4_moe_gemm_a<kQw4MoeDnBN, 1>(h_half + ulong(T.row0) * I, I, W, n0, D, epi);
    } else {
        qw4_moe_build_lut(lut, tid, 128u);
        qw4_moe_gemm_b<kQw4MoeDnBN, 1>(h_bf16 + ulong(T.row0) * I, I, W, n0, D, wt, lut, tid, epi);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_moe_prefill_nax_combine: out = rA(sum_{asc expert id} y_e + rA(sigma_s * s)) (+ HcWrite).
// Buffers: 0 y_sorted | 1 inv U32 [n_assign] | 2 ids I32 [T, k] | 3 s BF16 | 4 gate logit BF16 | 5 out BF16
//          6 X BF16 (hc_fuse) | 7 inj BF16 (hc_fuse) | 8 params.
// Grid (ceil(D / 1024), T) x 256: the ascending-id slot order (and the shared-expert sigmoid) is resolved once
// per token in threadgroup memory; each thread then combines 4 consecutive columns (D % 4 == 0).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_moe_prefill_nax_combine(
    device const ushort*      y_sorted [[buffer(0)]],
    device const uint*        inv      [[buffer(1)]],
    device const int*         ids      [[buffer(2)]],
    device const ushort*      sh       [[buffer(3)]],
    device const ushort*      gate     [[buffer(4)]],
    device ushort*            out      [[buffer(5)]],
    device ushort*            hc_x     [[buffer(6)]],
    device const ushort*      hc_inj   [[buffer(7)]],
    constant Qw4NaxMoeParams& p        [[buffer(8)]],
    uint2                     tg       [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_index_in_threadgroup]])
{
    threadgroup uint  s_row[16];
    threadgroup float s_sig;
    const uint t = tg.y;
    const uint K = min(p.top_k, 16u);
    if (tid == 0u) {
        uint ord[16];
        int  key[16];
        for (uint s = 0u; s < K; ++s) {
            const int e = ids[ulong(t) * K + s];
            uint j = s;
            while (j > 0u && key[j - 1u] > e) {
                key[j] = key[j - 1u];
                ord[j] = ord[j - 1u];
                --j;
            }
            key[j] = e;
            ord[j] = s;
        }
        for (uint i = 0u; i < K; ++i) {
            s_row[i] = inv[ulong(t) * K + ord[i]];
        }
        float sig = 0.0f;
        if (p.has_shared != 0u) {
            const float gl = qw4_bf2f(gate[ulong(t) * p.gate_stride]);
            sig = qw4_rA(precise::divide(1.0f, 1.0f + precise::exp(-gl)));
        }
        s_sig = sig;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d0 = (tg.x * 256u + tid) * 4u;
    if (d0 >= p.d_model) {
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool hf = p.hf_bitwise != 0u;
    for (uint i = 0u; i < K; ++i) {
        const uint2 raw = *reinterpret_cast<device const uint2*>(y_sorted + ulong(s_row[i]) * p.d_model + d0);
        float yv[4];
        qw4_unpack4(raw, yv);
        for (uint q = 0u; q < 4u; ++q) {
            acc[q] = hf ? qw4_rA(acc[q] + yv[q]) : (acc[q] + yv[q]);
        }
    }
    const float sig = s_sig;
    for (uint q = 0u; q < 4u; ++q) {
        const uint d = d0 + q;
        const float shv = (p.has_shared != 0u) ? qw4_rA(sig * qw4_bf2f(sh[ulong(t) * p.shared_stride + d])) : 0.0f;
        const ushort ob = qw4_f2bf(acc[q] + shv);
        out[ulong(t) * p.out_stride + d] = ob;
        if (p.hc_fuse != 0u) {
            const float ov = qw4_bf2f(ob);
            for (uint st = 0u; st < p.hc_count; ++st) {
                const ulong xi = ulong(t) * p.hc_row_stride + ulong(st) * p.d_model + d;
                hc_x[xi] = qw4_hc_write_elem(hc_x[xi], ov, qw4_bf2f(hc_inj[ulong(t) * p.inj_stride + st]));
            }
        }
    }
}

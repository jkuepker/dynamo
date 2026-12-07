// shaders/common/dyn_fitq_moe_prefill_nax.metal — FAST (-ffast-math: "nax"/"prefill") grouped routed-expert FITQ
// MoE prefill on the Metal 4 NAX (spec §2.3.3 "Grouped MoE"). Same math contract as dyn_fitq_moe.metal (STRICT
// decode) up to FP32 reduction order (tolerance-checked against it and the FP64 oracle):
//
//   assignments a = t*top_k + j sorted by (expert, a) (host or GPU bucketing; tiles never straddle experts and are
//   grouped by the expert's code => one dispatch per code present, spec "union buckets keyed by code").
//   dyn_fitq_moe_prefill_nax_gather         : xs[s] = rA(x'_{t(s)}) rows, xs_sum[s] = Σ_k rA(x'_k)
//   dyn_fitq_moe_prefill_nax_gate_up_{code} : g, u = rA(σ_out ⊙ Ĥ_128((acc - Δc·xs_sum)·unit·s_row)) per 128 block
//                                             (gate block n0 and up block I + n0 in the same threadgroup),
//                                             h_sorted[s] = rA(rA(act(g)) * u)
//   dyn_fitq_moe_prefill_nax_rot_down       : hs[s] = rA(Ĥ_256(σ_down,e ⊙ h_sorted[s])), hs_sum[s]
//   dyn_fitq_moe_prefill_nax_down_{code}    : y_sorted[s] = rA(rA(σ_out ⊙ Ĥ_128(...)) * w[a(s)])
//   dyn_fitq_moe_prefill_nax_combine        : out[t] = rA(Σ_{j ascending} y_sorted[inv[t*top_k + j]])
// Tiles: uint4 {expert, row0 (sorted position), nrows <= 64, 0}; grid (n_tiles, N/128) x 128 threads.

#define DYN_FITQ_NAX_CORE 1
#include "dyn_fitq.h"

struct DynFitqMoeNaxParams {
    uint n_assign;
    uint top_k;
    uint N;           // gate_up: d_ff; down: d_model
    uint K;           // gate_up: d_model; down: d_ff
    uint x_stride;    // gather: x_bf16 row stride
    uint act;         // 0 GELU-tanh, 1 SiLU
    uint ct;
    uint out_stride;  // combine output row stride
    uint tokens;
    uint n_experts;
    uint max_tiles;
    uint grid_y_gu;
    uint grid_y_dn;
    uint pad0, pad1, pad2;
};

// ---------------------------------------------------------------------------------------------------------
// GPU-driven MoE scan + deterministic bucketing (matches fitq_build_moe_plan 0-bit).
// ---------------------------------------------------------------------------------------------------------
// Scan: Grid 1 x 1024.
kernel void dyn_fitq_moe_prefill_nax_scan(
    device const int*              ids         [[buffer(0)]],
    device const DynFitqExpertRef* gu_refs     [[buffer(1)]],
    device const DynFitqExpertRef* dn_refs     [[buffer(2)]],
    device uint*                   offsets     [[buffer(3)]],
    device uint*                   counts      [[buffer(4)]],
    device uint4*                  tiles_gu    [[buffer(5)]],
    device uint4*                  tiles_dn    [[buffer(6)]],
    device uint*                   indirect_gu [[buffer(7)]],
    device uint*                   indirect_dn [[buffer(8)]],
    device uint*                   inv         [[buffer(9)]],
    device uint*                   sorted      [[buffer(10)]],
    device uint*                   row_expert  [[buffer(11)]],
    constant DynFitqMoeNaxParams&  p           [[buffer(12)]],
    uint                           tid         [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[1024];
    const uint E = min(p.n_experts, 1024u);
    for (uint e = tid; e < 1024u; e += 1024u) {
        atomic_store_explicit(&hist[e], 0u, memory_order_relaxed);
    }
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
    if (tid == 0u) {
        uint off = 0u;
        for (uint e = 0u; e < E; ++e) {
            const uint ce = atomic_load_explicit(&hist[e], memory_order_relaxed);
            offsets[e] = off;
            counts[e] = ce;
            off += ce;
        }
        offsets[E] = off;
        for (uint ct = 0u; ct < 8u; ++ct) {
            uint kgu = 0u;
            uint kdn = 0u;
            for (uint e = 0u; e < E; ++e) {
                const uint ce = counts[e];
                if (ce == 0u) {
                    continue;
                }
                const uint base = offsets[e];
                if (gu_refs[e].ct == ct) {
                    for (uint m0 = 0u; m0 < ce && kgu < p.max_tiles; m0 += 64u) {
                        tiles_gu[ct * p.max_tiles + kgu++] = uint4(e, base + m0, min(64u, ce - m0), 0u);
                    }
                }
                if (dn_refs[e].ct == ct) {
                    for (uint m0 = 0u; m0 < ce && kdn < p.max_tiles; m0 += 64u) {
                        tiles_dn[ct * p.max_tiles + kdn++] = uint4(e, base + m0, min(64u, ce - m0), 0u);
                    }
                }
            }
            indirect_gu[ct * 3u + 0u] = kgu;
            indirect_gu[ct * 3u + 1u] = p.grid_y_gu;
            indirect_gu[ct * 3u + 2u] = 1u;
            indirect_dn[ct * 3u + 0u] = kdn;
            indirect_dn[ct * 3u + 1u] = p.grid_y_dn;
            indirect_dn[ct * 3u + 2u] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint valid = offsets[E];
    for (uint s = valid + tid; s < p.n_assign; s += 1024u) {
        sorted[s] = 0u;
        row_expert[s] = 0u;
    }
}

// Bucket: Grid n_experts x 256.
kernel void dyn_fitq_moe_prefill_nax_bucket(
    device const int*             ids        [[buffer(0)]],
    device const uint*            offsets    [[buffer(1)]],
    device const uint*            counts     [[buffer(2)]],
    device uint*                  sorted     [[buffer(3)]],
    device uint*                  row_expert [[buffer(4)]],
    device uint*                  inv        [[buffer(5)]],
    constant DynFitqMoeNaxParams& p          [[buffer(6)]],
    uint                          e          [[threadgroup_position_in_grid]],
    uint                          tid        [[thread_index_in_threadgroup]],
    uint                          sg         [[simdgroup_index_in_threadgroup]],
    uint                          lane       [[thread_index_in_simdgroup]]) {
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
            sorted[pos] = a;
            row_expert[pos] = e;
            inv[a] = pos;
        }
        run += total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Gather rows into sorted order. Grid n_assign x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void dyn_fitq_moe_prefill_nax_gather(device const ushort* xb [[buffer(0)]], device const float* rs [[buffer(1)]],
                                            device const uint* sorted [[buffer(2)]], device ushort* xs [[buffer(3)]],
                                            device float* xs_sum [[buffer(4)]],
                                            constant DynFitqMoeNaxParams& p [[buffer(5)]],
                                            uint s [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    if (s >= p.n_assign) {
        return;
    }
    const uint t = sorted[s] / p.top_k;
    device const ushort* src = xb + ulong(t) * ulong(p.x_stride);
    device ushort* dst = xs + ulong(s) * ulong(p.K);
    for (uint k = tid; k < p.K; k += 128u) {
        dst[k] = src[k];
    }
    if (tid == 0u) {
        xs_sum[s] = rs[t];
    }
}

// ---------------------------------------------------------------------------------------------------------
// Per-row down-input rotation with the row's expert signs. One simdgroup per sorted row; grid ceil(n/8) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void dyn_fitq_moe_prefill_nax_rot_down(device const DynFitqExpertRef* refs [[buffer(0)]],
                                              device const ushort* h [[buffer(1)]],
                                              device const uint* row_expert [[buffer(2)]],
                                              device ushort* hs [[buffer(3)]], device float* hs_sum [[buffer(4)]],
                                              constant DynFitqMoeNaxParams& p [[buffer(5)]],
                                              uint tg [[threadgroup_position_in_grid]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg * 8u + sg;
    if (s >= p.n_assign) {
        return;
    }
    device const uint* signs = refs[row_expert[s]].sign_in;
    device const ushort* hr = h + ulong(s) * ulong(p.K);
    device ushort* o = hs + ulong(s) * ulong(p.K);
    float lsum = 0.0f;
    for (uint base = 0u; base < p.K; base += 256u) {
        float v[8];
        const uint sb = dyn_wht_lane_sign_bits<256u>(signs, base, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = dyn_sign_apply(dyn_bf2f(hr[base + 8u * lane + i]), (sb >> i) & 1u);
        }
        dyn_wht_sg<256u, true>(v, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            const ushort b = dyn_f2bf(v[i]);
            o[base + 8u * lane + i] = b;
            lsum += dyn_bf2f(b);
        }
    }
    const float total = simd_sum(lsum);
    if (lane == 0u) {
        hs_sum[s] = total;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Epilogues
// ---------------------------------------------------------------------------------------------------------
template <typename V>
static inline void dyn_moe_nax_finish(thread V& v, uint16_t i, uint nl, uint ml, device const float* rs,
                                      device const ushort* s_row, uint nrow, float dc, float unit) {
    v[i] = ((v[i] - dc * rs[ml]) * unit) * fitq_f16(s_row[nrow + nl]);
}

struct DynMoeNaxGateUpEpi {
    device ushort*       h;
    device const ushort* s_row;
    device const uint*   out_signs;
    device const float*  rs;
    threadgroup float*   stage_g;
    threadgroup float*   stage_u;
    uint                 row0, mrows, n0, I, act, sg, lane;
    float                dc, unit;

    template <typename V, typename C> void operator()(thread V& vg, thread V& vu, thread C& ct) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                const uint nl = uint(c[0]);
                const uint ml = uint(c[1]);
                if (ml < mrows) {
                    dyn_moe_nax_finish(vg, i, nl, ml, rs, s_row, n0, dc, unit);
                    dyn_moe_nax_finish(vu, i, nl, ml, rs, s_row, I + n0, dc, unit);
                }
            }
        }
        const uint npass = (mrows + 15u) / 16u;
        for (uint pass = 0u; pass < npass; ++pass) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_nax_stage_rows(stage_g, vg, ct, mrows, pass);
            dyn_nax_stage_rows(stage_u, vu, ct, mrows, pass);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < 4u; ++q) {
                const uint rr = 4u * sg + q;
                const uint ml = 16u * pass + rr;
                if (ml < mrows) {
                    const float4 og = dyn_nax_rot_row(stage_g + rr * DYN_NAX_BN, out_signs, n0, lane);
                    const float4 ou = dyn_nax_rot_row(stage_u + rr * DYN_NAX_BN, out_signs, I + n0, lane);
                    device ushort* dst = h + ulong(row0 + ml) * ulong(I) + n0 + 4u * lane;
                    dst[0] = dyn_f2bf(dyn_fitq_glu(dyn_rA(og.x), dyn_rA(ou.x), act));
                    dst[1] = dyn_f2bf(dyn_fitq_glu(dyn_rA(og.y), dyn_rA(ou.y), act));
                    dst[2] = dyn_f2bf(dyn_fitq_glu(dyn_rA(og.z), dyn_rA(ou.z), act));
                    dst[3] = dyn_f2bf(dyn_fitq_glu(dyn_rA(og.w), dyn_rA(ou.w), act));
                }
            }
        }
    }
};

struct DynMoeNaxDownEpi {
    device ushort*       y;
    device const ushort* s_row;
    device const uint*   out_signs;
    device const float*  rs;
    device const uint*   sorted;
    device const ushort* w;
    threadgroup float*   stage;
    uint                 row0, mrows, n0, D, sg, lane;
    float                dc, unit;

    template <typename V, typename C> void operator()(thread V& v, thread V&, thread C& ct) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                const uint nl = uint(c[0]);
                const uint ml = uint(c[1]);
                if (ml < mrows) {
                    dyn_moe_nax_finish(v, i, nl, ml, rs, s_row, n0, dc, unit);
                }
            }
        }
        const uint npass = (mrows + 15u) / 16u;
        for (uint pass = 0u; pass < npass; ++pass) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_nax_stage_rows(stage, v, ct, mrows, pass);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < 4u; ++q) {
                const uint rr = 4u * sg + q;
                const uint ml = 16u * pass + rr;
                if (ml < mrows) {
                    const float4 o = dyn_nax_rot_row(stage + rr * DYN_NAX_BN, out_signs, n0, lane);
                    const float wt = dyn_bf2f(w[sorted[row0 + ml]]);
                    device ushort* dst = y + ulong(row0 + ml) * ulong(D) + n0 + 4u * lane;
                    dst[0] = dyn_f2bf(dyn_rA(o.x) * wt);
                    dst[1] = dyn_f2bf(dyn_rA(o.y) * wt);
                    dst[2] = dyn_f2bf(dyn_rA(o.z) * wt);
                    dst[3] = dyn_f2bf(dyn_rA(o.w) * wt);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------
// Grouped GEMMs
// ---------------------------------------------------------------------------------------------------------
template <int CT>
static inline void dyn_moe_nax_gate_up_impl(device const DynFitqExpertRef* refs, device bfloat* xs,
                                            device const float* xs_sum, device const uint4* tiles, device ushort* h,
                                            constant DynFitqMoeNaxParams& p, uint2 tg, uint sg, uint lane,
                                            threadgroup int8_t* wt, threadgroup float* stage_g,
                                            threadgroup float* stage_u) {
    const uint4 tile = tiles[tg.x];
    const DynFitqExpertRef ref = refs[tile.x];
    if (ref.ct != uint(CT) || tile.z == 0u) {
        return;
    }
    DynMoeNaxGateUpEpi epi;
    epi.h = h;
    epi.s_row = ref.s_row;
    epi.out_signs = ref.out_signs;
    epi.rs = xs_sum + tile.y;
    epi.stage_g = stage_g;
    epi.stage_u = stage_u;
    epi.row0 = tile.y;
    epi.mrows = tile.z;
    epi.n0 = tg.y * DYN_NAX_BN;
    epi.I = p.N;
    epi.act = p.act;
    epi.sg = sg;
    epi.lane = lane;
    epi.dc = fitq_delta_c<CT>();
    epi.unit = ref.unit;
    dyn_fitq_nax_gemm_bf_i8<CT, 2u>(xs + ulong(tile.y) * ulong(p.K), p.K, tile.z, p.K, ref.streams, epi.n0,
                                    ref.streams, p.N + epi.n0, DYN_NAX_BN, wt, sg, lane, epi);
}

template <int CT>
static inline void dyn_moe_nax_down_impl(device const DynFitqExpertRef* refs, device bfloat* hs,
                                         device const float* hs_sum, device const uint4* tiles,
                                         device const uint* sorted, device const ushort* w, device ushort* y,
                                         constant DynFitqMoeNaxParams& p, uint2 tg, uint sg, uint lane,
                                         threadgroup int8_t* wt, threadgroup float* stage) {
    const uint4 tile = tiles[tg.x];
    const DynFitqExpertRef ref = refs[tile.x];
    if (ref.ct != uint(CT) || tile.z == 0u) {
        return;
    }
    DynMoeNaxDownEpi epi;
    epi.y = y;
    epi.s_row = ref.s_row;
    epi.out_signs = ref.out_signs;
    epi.rs = hs_sum + tile.y;
    epi.sorted = sorted;
    epi.w = w;
    epi.stage = stage;
    epi.row0 = tile.y;
    epi.mrows = tile.z;
    epi.n0 = tg.y * DYN_NAX_BN;
    epi.D = p.N;
    epi.sg = sg;
    epi.lane = lane;
    epi.dc = fitq_delta_c<CT>();
    epi.unit = ref.unit;
    dyn_fitq_nax_gemm_bf_i8<CT, 1u>(hs + ulong(tile.y) * ulong(p.K), p.K, tile.z, p.K, ref.streams, epi.n0,
                                    ref.streams, epi.n0, DYN_NAX_BN, wt, sg, lane, epi);
}

#define DYN_FITQ_MOE_PREFILL_KERNELS(SUF, CT)                                                                      \
    kernel void dyn_fitq_moe_prefill_nax_gate_up_##SUF(                                                           \
        device const DynFitqExpertRef* refs [[buffer(0)]], device bfloat* xs [[buffer(1)]],                       \
        device const float* xs_sum [[buffer(2)]], device const uint4* tiles [[buffer(3)]],                        \
        device ushort* h [[buffer(4)]], constant DynFitqMoeNaxParams& p [[buffer(5)]],                            \
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
        uint lane [[thread_index_in_simdgroup]]) {                                                                \
        threadgroup uint tg_raw[4096];                                                                             \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                    \
        threadgroup float* stage_g = reinterpret_cast<threadgroup float*>(tg_raw);                                 \
        threadgroup float* stage_u = stage_g + 16u * DYN_NAX_BN;                                                   \
        dyn_moe_nax_gate_up_impl<CT>(refs, xs, xs_sum, tiles, h, p, tg, sg, lane, wt, stage_g, stage_u);           \
    }                                                                                                              \
    kernel void dyn_fitq_moe_prefill_nax_down_##SUF(                                                              \
        device const DynFitqExpertRef* refs [[buffer(0)]], device bfloat* hs [[buffer(1)]],                       \
        device const float* hs_sum [[buffer(2)]], device const uint4* tiles [[buffer(3)]],                        \
        device const uint* sorted [[buffer(4)]], device const ushort* w [[buffer(5)]],                            \
        device ushort* y [[buffer(6)]], constant DynFitqMoeNaxParams& p [[buffer(7)]],                            \
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
        uint lane [[thread_index_in_simdgroup]]) {                                                                \
        threadgroup uint tg_raw[4096];                                                                             \
        threadgroup int8_t* wt = reinterpret_cast<threadgroup int8_t*>(tg_raw);                                    \
        threadgroup float* stage = reinterpret_cast<threadgroup float*>(tg_raw);                                   \
        dyn_moe_nax_down_impl<CT>(refs, hs, hs_sum, tiles, sorted, w, y, p, tg, sg, lane, wt, stage);              \
    }

DYN_FITQ_MOE_PREFILL_KERNELS(t2, DYN_FITQ_CT_T2)
DYN_FITQ_MOE_PREFILL_KERNELS(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_MOE_PREFILL_KERNELS(t3, DYN_FITQ_CT_T3)
DYN_FITQ_MOE_PREFILL_KERNELS(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_MOE_PREFILL_KERNELS(t4, DYN_FITQ_CT_T4)
DYN_FITQ_MOE_PREFILL_KERNELS(t5, DYN_FITQ_CT_T5)
DYN_FITQ_MOE_PREFILL_KERNELS(t6, DYN_FITQ_CT_T6)
DYN_FITQ_MOE_PREFILL_KERNELS(plain8, DYN_FITQ_CT_PLAIN8)

// ---------------------------------------------------------------------------------------------------------
// Combine: out[t, n] = rA(Σ_{j ascending, valid} y_sorted[inv[t*top_k + j], n]). Grid (ceil(D/256), tokens) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void dyn_fitq_moe_prefill_nax_combine(device const ushort* y [[buffer(0)]], device const uint* inv [[buffer(1)]],
                                             device ushort* out [[buffer(2)]],
                                             constant DynFitqMoeNaxParams& p [[buffer(3)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.y;
    const uint n = tg.x * 256u + tid;
    if (t >= p.tokens || n >= p.N) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        const uint pos = inv[t * p.top_k + j];
        if (pos != 0xFFFFFFFFu) {
            acc += dyn_bf2f(y[ulong(pos) * ulong(p.N) + n]);
        }
    }
    out[ulong(t) * ulong(p.out_stride) + n] = dyn_f2bf(acc);
}

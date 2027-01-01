// shaders/muse_glimmer/mg_nvfp4_gemv.metal — Muse-Glimmer ModelOpt NVFP4_G16 decode / verify GEMV (IEEE-strict).
//
//   y_m[r, n] = rb( (sum_g e4m3(s[n, g]) * (sum_{j<16} e2m1(w[n, 16g + j]) * x[r, 16g + j])) * gscale_m )
//
// Rows-exact (R = 1..32): every (r, n) result runs the SAME instruction sequence whatever R is — lane l owns the
// 16-column groups g = l, l + 32, ... in ascending order (fixed fma chain inside the group, fma into the row
// accumulator), then one `simd_sum` — so row t of an R-row pass is bit-identical to the R = 1 decode.
//
// Fused projections: up to MG_GEMV_MAX_MATS matrices sharing X in one dispatch (Q + K + V + G, gate + up);
// grid.y selects the matrix. Threadgroup = 4 simdgroups x 2 output columns = 8 columns; rows walk in blocks of 8
// (weights decoded once per block).
// mg_nvfp4_gemv_alu_rb{1,4,8} (default): same arithmetic and bits; E2M1 decodes in registers instead of through the
// byte-pair table, and the row block is sized to R (rollback: DYNAMO_NO_MG_C2R1_ALU_GEMV=1).
// Buffers: 0 X BF16 [R, x_stride] | 1..4 W u8 [N_m, K/2] | 5..8 S u8 E4M3 [N_m, K/16] | 9..12 Y | 13 params

#include "mg_common.h"

constant constexpr uint kMgGemvRB  = 8u;   // rows per register block (reference / LUT kernels)
constant constexpr uint kMgGemvCPS = 2u;   // output columns per simdgroup

static inline void mg_load_x16(device const ushort* xr, thread float* xf) {
    const uint4 a = *reinterpret_cast<device const uint4*>(xr);
    const uint4 b = *reinterpret_cast<device const uint4*>(xr + 8);
    const uint w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 8u; ++i) {
        xf[2u * i]      = as_type<float>(w[i] << 16);
        xf[2u * i + 1u] = as_type<float>(w[i] & 0xFFFF0000u);
    }
}

static inline void mg_decode_w16(uint2 wv, thread float* wf) {
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 16u; ++j) {
        const uint word = (j < 8u) ? wv.x : wv.y;
        wf[j] = mg_e2m1_to_f32((word >> ((j & 7u) * 4u)) & 0xFu);
    }
}

// Branchless ALU decode of one group, bit-identical to the table: |e2m1| * 2 is the nibble of 0xC8643210 picked by
// the 3 magnitude bits; halve, then OR in the sign bit (nibble 8 -> -0.0f). Word x holds columns 0..7, y 8..15.
static inline void mg_decode_w16_alu(uint2 wv, thread float* wf) {
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 8u; ++j) {
        const uint2  nib = (wv >> (4u * j)) & 0xFu;
        const uint2  mag = (uint2(0xC8643210u) >> ((nib & 7u) << 2u)) & 0xFu;
        const float2 e   = as_type<float2>(as_type<uint2>(float2(mag) * 0.5f) | ((nib & 8u) << 28u));
        wf[j]      = e.x;
        wf[8u + j] = e.y;
    }
}

static inline float mg_dot16(thread const float* wf, thread const float* xf) {
    float p = wf[0] * xf[0];
    _Pragma("clang loop unroll(full)")
    for (uint j = 1u; j < 16u; ++j) {
        p = fma(wf[j], xf[j], p);
    }
    return p;
}

enum class MgGemvDecode { Bits, Lut, Alu };

template <MgGemvDecode DEC, uint RB = kMgGemvRB>
static inline void mg_nvfp4_gemv_body(
    device const ushort*   x,
    device const uchar*    w0,
    device const uchar*    w1,
    device const uchar*    w2,
    device const uchar*    w3,
    device const uchar*    s0,
    device const uchar*    s1,
    device const uchar*    s2,
    device const uchar*    s3,
    device void*           y0,
    device void*           y1,
    device void*           y2,
    device void*           y3,
    constant MgGemvParams& p,
    uint2                  tg,
    uint                   sg,
    uint                   lane)
{
    const uint mat = tg.y;
    if (mat >= p.n_mats) {
        return;
    }
    device const uchar* W;
    device const uchar* S;
    device void*        Y;
    switch (mat) {
        case 0u: W = w0; S = s0; Y = y0; break;
        case 1u: W = w1; S = s1; Y = y1; break;
        case 2u: W = w2; S = s2; Y = y2; break;
        default: W = w3; S = s3; Y = y3; break;
    }
    const uint N  = p.n[mat];
    const uint n0 = (tg.x * 4u + sg) * kMgGemvCPS;
    if (n0 >= N) {
        return;
    }
    const uint  ncol = min(kMgGemvCPS, N - n0);
    const uint  K    = p.k;
    const uint  KG   = K / 16u;
    const float gs   = p.gscale[mat];
    const uint  ys   = p.y_stride[mat];

    for (uint rb = 0u; rb < p.rows; rb += RB) {
        const uint nr = min(RB, p.rows - rb);
        float acc[RB][kMgGemvCPS];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RB; ++r) {
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
        }
        for (uint g = lane; g < KG; g += 32u) {
            float wf[kMgGemvCPS][16];
            float sc[kMgGemvCPS];
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < kMgGemvCPS; ++c) {
                const ulong n = ulong(n0 + min(c, ncol - 1u));
                const uint2 wv = *reinterpret_cast<device const uint2*>(W + n * (K / 2u) + ulong(g) * 8u);
                if (DEC == MgGemvDecode::Alu) {
                    mg_decode_w16_alu(wv, wf[c]);
                } else if (DEC == MgGemvDecode::Lut) {
                    mg_decode_w16_lut(wv, wf[c]);
                } else {
                    mg_decode_w16(wv, wf[c]);
                }
                sc[c] = mg_e4m3_to_f32(S[n * KG + g]);
            }
            for (uint r = 0u; r < nr; ++r) {
                float xf[16];
                mg_load_x16(x + ulong(rb + r) * p.x_stride + ulong(g) * 16u, xf);
                _Pragma("clang loop unroll(full)")
                for (uint c = 0u; c < kMgGemvCPS; ++c) {
                    acc[r][c] = fma(mg_dot16(wf[c], xf), sc[c], acc[r][c]);
                }
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < kMgGemvCPS; ++c) {
                const float v = simd_sum(acc[r][c]) * gs;
                if (lane == 0u && c < ncol) {
                    const ulong yi = ulong(rb + r) * ys + n0 + c;
                    if (p.out_f32 != 0u) {
                        reinterpret_cast<device float*>(Y)[yi] = v;
                    } else {
                        reinterpret_cast<device ushort*>(Y)[yi] = mg_f2bf(v);
                    }
                }
            }
        }
    }
}

// Same arithmetic, two weight decoders: per-nibble bit construction (reference / DYNAMO_NO_MG_FAST_GEMV=1) and the
// 256-entry byte-pair table (default). Outputs are bit-identical.
kernel void mg_nvfp4_gemv(
    device const ushort*   x    [[buffer(0)]],
    device const uchar*    w0   [[buffer(1)]],
    device const uchar*    w1   [[buffer(2)]],
    device const uchar*    w2   [[buffer(3)]],
    device const uchar*    w3   [[buffer(4)]],
    device const uchar*    s0   [[buffer(5)]],
    device const uchar*    s1   [[buffer(6)]],
    device const uchar*    s2   [[buffer(7)]],
    device const uchar*    s3   [[buffer(8)]],
    device void*           y0   [[buffer(9)]],
    device void*           y1   [[buffer(10)]],
    device void*           y2   [[buffer(11)]],
    device void*           y3   [[buffer(12)]],
    constant MgGemvParams& p    [[buffer(13)]],
    uint2                  tg   [[threadgroup_position_in_grid]],
    uint                   sg   [[simdgroup_index_in_threadgroup]],
    uint                   lane [[thread_index_in_simdgroup]])
{
    mg_nvfp4_gemv_body<MgGemvDecode::Bits>(x, w0, w1, w2, w3, s0, s1, s2, s3, y0, y1, y2, y3, p, tg, sg, lane);
}

kernel void mg_nvfp4_gemv_lut(
    device const ushort*   x    [[buffer(0)]],
    device const uchar*    w0   [[buffer(1)]],
    device const uchar*    w1   [[buffer(2)]],
    device const uchar*    w2   [[buffer(3)]],
    device const uchar*    w3   [[buffer(4)]],
    device const uchar*    s0   [[buffer(5)]],
    device const uchar*    s1   [[buffer(6)]],
    device const uchar*    s2   [[buffer(7)]],
    device const uchar*    s3   [[buffer(8)]],
    device void*           y0   [[buffer(9)]],
    device void*           y1   [[buffer(10)]],
    device void*           y2   [[buffer(11)]],
    device void*           y3   [[buffer(12)]],
    constant MgGemvParams& p    [[buffer(13)]],
    uint2                  tg   [[threadgroup_position_in_grid]],
    uint                   sg   [[simdgroup_index_in_threadgroup]],
    uint                   lane [[thread_index_in_simdgroup]])
{
    mg_nvfp4_gemv_body<MgGemvDecode::Lut>(x, w0, w1, w2, w3, s0, s1, s2, s3, y0, y1, y2, y3, p, tg, sg, lane);
}

#define MG_GEMV_ALU_KERNEL(RB)                                                                                \
kernel void mg_nvfp4_gemv_alu_rb##RB(                                                                         \
    device const ushort*   x    [[buffer(0)]],                                                                \
    device const uchar*    w0   [[buffer(1)]],                                                                \
    device const uchar*    w1   [[buffer(2)]],                                                                \
    device const uchar*    w2   [[buffer(3)]],                                                                \
    device const uchar*    w3   [[buffer(4)]],                                                                \
    device const uchar*    s0   [[buffer(5)]],                                                                \
    device const uchar*    s1   [[buffer(6)]],                                                                \
    device const uchar*    s2   [[buffer(7)]],                                                                \
    device const uchar*    s3   [[buffer(8)]],                                                                \
    device void*           y0   [[buffer(9)]],                                                                \
    device void*           y1   [[buffer(10)]],                                                               \
    device void*           y2   [[buffer(11)]],                                                               \
    device void*           y3   [[buffer(12)]],                                                               \
    constant MgGemvParams& p    [[buffer(13)]],                                                               \
    uint2                  tg   [[threadgroup_position_in_grid]],                                             \
    uint                   sg   [[simdgroup_index_in_threadgroup]],                                           \
    uint                   lane [[thread_index_in_simdgroup]])                                                \
{                                                                                                             \
    mg_nvfp4_gemv_body<MgGemvDecode::Alu, RB##u>(x, w0, w1, w2, w3, s0, s1, s2, s3, y0, y1, y2, y3, p, tg, sg, lane);\
}

MG_GEMV_ALU_KERNEL(1)
MG_GEMV_ALU_KERNEL(4)
MG_GEMV_ALU_KERNEL(8)
#undef MG_GEMV_ALU_KERNEL

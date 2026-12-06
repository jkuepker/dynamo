// shaders/common/dyn_fitq_rot.metal — STRICT (-fno-fast-math by file name) FITQ rotations (spec §2.3.1).
//
//   dyn_fitq_rot_in_b{32,64,128,256,2048}  : x' = Ĥ_b(σ_in ⊙ x)   BF16 x [rows, x_stride] -> FP32 x' [rows, out_stride]
//   dyn_fitq_rot_out_b{32,64,128,256,2048} : y  = σ_out ⊙ Ĥ_b(y~) FP32 y~ [rows, x_stride] -> BF16 (or FP32) y
//
// One simdgroup owns one row (blocks processed in ascending order); 8 rows per 256-thread threadgroup; grid =
// ceil(rows / 8). Register / simd_shuffle butterflies only (dyn_wht.h) => 0 ULP vs the CPU `fitq_hadamard_f32`
// order; rows are independent => R = 1..8 rows-exact by construction.
// Buffers: 0 in | 1 sign bits (u32, set <=> -1) | 2 out | 3 DynFitqRotParams.

#include "dyn_fitq.h"
#include "dyn_wht.h"

struct DynFitqRotParams {
    uint rows;
    uint cols;        // K (rot_in) or N (rot_out); multiple of the block size
    uint x_stride;    // input row stride (elements)
    uint out_stride;  // output row stride (elements)
    uint flags;       // bit0: apply signs; bit1: (rot_out) FP32 output instead of BF16
    uint pad0, pad1, pad2;
};

#define DYN_ROT_SIGNS 1u
#define DYN_ROT_OUT_F32 2u

// Input loaders: BF16 (rot_in) or FP32 (rot_out).
static inline float dyn_rot_load(device const ushort* x, uint i) { return dyn_bf2f(x[i]); }
static inline float dyn_rot_load(device const float* x, uint i) { return x[i]; }

template <uint B, bool SIGN_FIRST, typename TIn>
static inline void dyn_fitq_rot_row(device const TIn* x, device const uint* signs, device void* out,
                                    constant DynFitqRotParams& p, uint row, uint lane) {
    const bool use_signs = (p.flags & DYN_ROT_SIGNS) != 0u;
    const bool out_f32 = SIGN_FIRST || (p.flags & DYN_ROT_OUT_F32) != 0u;
    device const TIn* xr = x + ulong(row) * ulong(p.x_stride);
    device float* of = reinterpret_cast<device float*>(out) + ulong(row) * ulong(p.out_stride);
    device ushort* ob = reinterpret_cast<device ushort*>(out) + ulong(row) * ulong(p.out_stride);
    if constexpr (B == 2048u) {
        for (uint base = 0u; base < p.cols; base += 2048u) {
            float v[64];
            _Pragma("clang loop unroll(full)")
            for (uint ih = 0u; ih < 16u; ++ih) {
                const uint nib = use_signs ? dyn_wht2048_sign_nib(signs, base, ih, lane) : 0u;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    const float a = dyn_rot_load(xr, base + 128u * ih + 4u * lane + j);
                    v[4u * ih + j] = SIGN_FIRST ? dyn_sign_apply(a, (nib >> j) & 1u) : a;
                }
            }
            dyn_wht2048_kron<true>(v, lane);
            _Pragma("clang loop unroll(full)")
            for (uint ih = 0u; ih < 16u; ++ih) {
                const uint nib = (!SIGN_FIRST && use_signs) ? dyn_wht2048_sign_nib(signs, base, ih, lane) : 0u;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    const uint idx = base + 128u * ih + 4u * lane + j;
                    const float o = SIGN_FIRST ? v[4u * ih + j] : dyn_sign_apply(v[4u * ih + j], (nib >> j) & 1u);
                    if (out_f32) {
                        of[idx] = o;
                    } else {
                        ob[idx] = dyn_f2bf(o);
                    }
                }
            }
        }
    } else {
    constexpr uint E = B / 32u;
    for (uint base = 0u; base < p.cols; base += B) {
        float v[E];
        const uint sb = (SIGN_FIRST && use_signs) ? dyn_wht_lane_sign_bits<B>(signs, base, lane) : 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            const float a = dyn_rot_load(xr, base + E * lane + i);
            v[i] = SIGN_FIRST ? dyn_sign_apply(a, (sb >> i) & 1u) : a;
        }
        dyn_wht_sg<B, true>(v, lane);
        const uint ob_bits = (!SIGN_FIRST && use_signs) ? dyn_wht_lane_sign_bits<B>(signs, base, lane) : 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            const uint idx = base + E * lane + i;
            const float o = SIGN_FIRST ? v[i] : dyn_sign_apply(v[i], (ob_bits >> i) & 1u);
            if (out_f32) {
                of[idx] = o;
            } else {
                ob[idx] = dyn_f2bf(o);
            }
        }
    }
    }
}

#define DYN_FITQ_ROT_IN_KERNEL(B)                                                                              \
    kernel void dyn_fitq_rot_in_b##B(device const ushort* x [[buffer(0)]], device const uint* signs [[buffer(1)]], \
                                     device float* out [[buffer(2)]], constant DynFitqRotParams& p [[buffer(3)]],   \
                                     uint tg [[threadgroup_position_in_grid]],                                      \
                                     uint sg [[simdgroup_index_in_threadgroup]],                                    \
                                     uint lane [[thread_index_in_simdgroup]]) {                                     \
        const uint row = tg * 8u + sg;                                                                         \
        if (row >= p.rows) {                                                                                   \
            return;                                                                                            \
        }                                                                                                      \
        dyn_fitq_rot_row<B##u, true, ushort>(x, signs, out, p, row, lane);                                     \
    }

#define DYN_FITQ_ROT_OUT_KERNEL(B)                                                                              \
    kernel void dyn_fitq_rot_out_b##B(device const float* y [[buffer(0)]], device const uint* signs [[buffer(1)]], \
                                      device void* out [[buffer(2)]], constant DynFitqRotParams& p [[buffer(3)]],   \
                                      uint tg [[threadgroup_position_in_grid]],                                     \
                                      uint sg [[simdgroup_index_in_threadgroup]],                                   \
                                      uint lane [[thread_index_in_simdgroup]]) {                                    \
        const uint row = tg * 8u + sg;                                                                          \
        if (row >= p.rows) {                                                                                    \
            return;                                                                                             \
        }                                                                                                       \
        dyn_fitq_rot_row<B##u, false, float>(y, signs, out, p, row, lane);                                      \
    }

DYN_FITQ_ROT_IN_KERNEL(32)
DYN_FITQ_ROT_IN_KERNEL(64)
DYN_FITQ_ROT_IN_KERNEL(128)
DYN_FITQ_ROT_IN_KERNEL(256)
DYN_FITQ_ROT_IN_KERNEL(2048)

DYN_FITQ_ROT_OUT_KERNEL(32)
DYN_FITQ_ROT_OUT_KERNEL(64)
DYN_FITQ_ROT_OUT_KERNEL(128)
DYN_FITQ_ROT_OUT_KERNEL(256)
DYN_FITQ_ROT_OUT_KERNEL(2048)

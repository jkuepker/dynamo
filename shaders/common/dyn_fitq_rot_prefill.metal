// shaders/common/dyn_fitq_rot_prefill.metal — FAST (-ffast-math: "prefill" in the file name) FITQ input rotation
// feeding the NAX prefill GEMMs (spec §1.3.3, §1.6, §2.3.3).
//
//   dyn_fitq_rot_in_prefill_b{32,64,128,256,2048}: x_bf16 = rA(Ĥ_b(σ ⊙ x)) [rows, out_stride] and
//       row_sums[r] = Σ_k rA(x'_k) over exactly the BF16 values fed to the NAX (the Δc zero-point correction).
//   dyn_fitq_rot_in_prefill_a8_b{256,2048} (opt-in A8): per 256-block j of the rotated row
//       s_x[r, j] = amax/127, q = clamp(rne(x'/s_x), -127, 127) (s_x = 0 => q = 0), qsum[r, j] = Σ q (exact int32).
// One simdgroup per row (8 rows / 256-thread threadgroup); register / simd_shuffle butterflies only (dyn_wht.h).
// Buffers (bf16): 0 x BF16 | 1 sign bits | 2 x_bf16 | 3 row_sums F32 [rows] | 4 DynFitqRotParams
// Buffers (a8)  : 0 x BF16 | 1 sign bits | 2 q I8 | 3 s_x F32 [rows, cols/256] | 4 qsum I32 | 5 DynFitqRotParams

#include "dyn_fitq.h"

struct DynFitqRotParams {
    uint rows, cols, x_stride, out_stride, flags, pad0, pad1, pad2;
};

// Load + sign + rotate one block for the lane (B <= 256: E contiguous; B = 2048: Kronecker layout).
template <uint B>
static inline void dyn_prefill_rot_block(device const ushort* xr, device const uint* signs, bool use_signs, uint base,
                                         uint lane, thread float* v) {
    if constexpr (B == 2048u) {
        _Pragma("clang loop unroll(full)")
        for (uint ih = 0u; ih < 16u; ++ih) {
            const uint nib = use_signs ? dyn_wht2048_sign_nib(signs, base, ih, lane) : 0u;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                v[4u * ih + j] = dyn_sign_apply(dyn_bf2f(xr[base + 128u * ih + 4u * lane + j]), (nib >> j) & 1u);
            }
        }
        dyn_wht2048_kron<true>(v, lane);
    } else {
        constexpr uint E = B / 32u;
        const uint sb = use_signs ? dyn_wht_lane_sign_bits<B>(signs, base, lane) : 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            v[i] = dyn_sign_apply(dyn_bf2f(xr[base + E * lane + i]), (sb >> i) & 1u);
        }
        dyn_wht_sg<B, true>(v, lane);
    }
}

template <uint B>
static inline void dyn_prefill_rot_row(device const ushort* x, device const uint* signs, device ushort* xb,
                                       device float* row_sums, constant DynFitqRotParams& p, uint row, uint lane) {
    constexpr uint E = B == 2048u ? 64u : B / 32u;
    const bool use_signs = (p.flags & 1u) != 0u;
    device const ushort* xr = x + ulong(row) * ulong(p.x_stride);
    device ushort* o = xb + ulong(row) * ulong(p.out_stride);
    float lsum = 0.0f;
    for (uint base = 0u; base < p.cols; base += B) {
        float v[E];
        dyn_prefill_rot_block<B>(xr, signs, use_signs, base, lane, v);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            const ushort b = dyn_f2bf(v[i]);
            o[dyn_wht_index<B>(base, lane, i)] = b;
            lsum += dyn_bf2f(b);
        }
    }
    const float total = simd_sum(lsum);
    if (lane == 0u) {
        row_sums[row] = total;
    }
}

template <uint B>
static inline void dyn_prefill_rot_row_a8(device const ushort* x, device const uint* signs, device char* q,
                                          device float* s_x, device int* qsum, constant DynFitqRotParams& p,
                                          uint row, uint lane) {
    const bool use_signs = (p.flags & 1u) != 0u;
    const uint nb = p.cols / 256u;
    device const ushort* xr = x + ulong(row) * ulong(p.x_stride);
    device char* qo = q + ulong(row) * ulong(p.out_stride);
    for (uint base = 0u; base < p.cols; base += B) {
        if constexpr (B == 2048u) {
            float v[64];
            dyn_prefill_rot_block<2048u>(xr, signs, use_signs, base, lane, v);
            // 256-wide sub-block j = Kronecker blocks ih in {2j, 2j + 1} (8 registers per lane).
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 8u; ++j) {
                char qq[8];
                int qs = 0;
                const float s = dyn_wht256_quant_i8(v + 8u * j, qq, qs);
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 8u; ++i) {
                    qo[dyn_wht_index<2048u>(base, lane, 8u * j + i)] = qq[i];
                }
                if (lane == 0u) {
                    s_x[row * nb + base / 256u + j] = s;
                    qsum[row * nb + base / 256u + j] = qs;
                }
            }
        } else {
            float v[8];
            dyn_prefill_rot_block<256u>(xr, signs, use_signs, base, lane, v);
            char qq[8];
            int qs = 0;
            const float s = dyn_wht256_quant_i8(v, qq, qs);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 8u; ++i) {
                qo[base + 8u * lane + i] = qq[i];
            }
            if (lane == 0u) {
                s_x[row * nb + base / 256u] = s;
                qsum[row * nb + base / 256u] = qs;
            }
        }
    }
}

#define DYN_FITQ_ROT_PREFILL_KERNEL(B)                                                                         \
    kernel void dyn_fitq_rot_in_prefill_b##B(device const ushort* x [[buffer(0)]],                            \
                                             device const uint* signs [[buffer(1)]],                          \
                                             device ushort* xb [[buffer(2)]], device float* rs [[buffer(3)]], \
                                             constant DynFitqRotParams& p [[buffer(4)]],                      \
                                             uint tg [[threadgroup_position_in_grid]],                        \
                                             uint sg [[simdgroup_index_in_threadgroup]],                      \
                                             uint lane [[thread_index_in_simdgroup]]) {                       \
        const uint row = tg * 8u + sg;                                                                         \
        if (row >= p.rows) {                                                                                   \
            return;                                                                                            \
        }                                                                                                      \
        dyn_prefill_rot_row<B##u>(x, signs, xb, rs, p, row, lane);                                             \
    }

#define DYN_FITQ_ROT_PREFILL_A8_KERNEL(B)                                                                       \
    kernel void dyn_fitq_rot_in_prefill_a8_b##B(device const ushort* x [[buffer(0)]],                          \
                                                device const uint* signs [[buffer(1)]],                        \
                                                device char* q [[buffer(2)]], device float* s_x [[buffer(3)]], \
                                                device int* qsum [[buffer(4)]],                                \
                                                constant DynFitqRotParams& p [[buffer(5)]],                    \
                                                uint tg [[threadgroup_position_in_grid]],                      \
                                                uint sg [[simdgroup_index_in_threadgroup]],                    \
                                                uint lane [[thread_index_in_simdgroup]]) {                     \
        const uint row = tg * 8u + sg;                                                                          \
        if (row >= p.rows) {                                                                                    \
            return;                                                                                             \
        }                                                                                                       \
        dyn_prefill_rot_row_a8<B##u>(x, signs, q, s_x, qsum, p, row, lane);                                     \
    }

DYN_FITQ_ROT_PREFILL_KERNEL(32)
DYN_FITQ_ROT_PREFILL_KERNEL(64)
DYN_FITQ_ROT_PREFILL_KERNEL(128)
DYN_FITQ_ROT_PREFILL_KERNEL(256)
DYN_FITQ_ROT_PREFILL_KERNEL(2048)
DYN_FITQ_ROT_PREFILL_A8_KERNEL(256)
DYN_FITQ_ROT_PREFILL_A8_KERNEL(2048)

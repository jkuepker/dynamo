// shaders/qwen4/qw4_solospec_lora.metal — Phase T SoloSpec row-selective LoRA delta (IEEE-strict, -fno-fast-math).
//
// The file name deliberately avoids `nax` / `prefill` / `screen` so CMake compiles it with `-fno-fast-math`.
//
// SoloSpec self-speculative draft pass: a rank-r BF16 LoRA delta is added to a base projection output ONLY on the
// draft rows. With `rows` draft rows starting at `row_start` of a frame whose first `row_start` rows are verified
// context rows, rows [0, row_start) and [row_start + rows, ...) of `y` are never read or written (0-bit untouched).
//
//   Stage 1  qw4_lora_down_bf16    z[r, j] = sum_k x[row_start + r, k] * A[j, k]           (FP32 fma chain over k/4 chunks,
//                                                                                          fixed lane order + simd_sum)
//   Stage 2  qw4_lora_up_add_bf16  y[row_start + r, n] = rA(float(y[..]) + scale * sum_j z[r, j] * B[n, j])
//
// `scale = alpha / rank` (host computed). `rA` = IEEE round-to-nearest-even BF16 (`qw4_lora_f2bf`, NaN quietened).
// Every row's accumulation is the same instruction sequence for any `rows` (rows-exact: row r of an R-row call is
// bit-identical to a 1-row call on that row).
//
// A tiny FP32 scratch z [rows, rank] sits between the stages; the host MUST place a stage barrier between them.
//
// Buffers  down: 0 x BF16 [*, x_stride] | 1 A BF16 [rank, k] | 2 z F32 [rows, rank] | 3 params
//          up  : 0 z F32 [rows, rank]   | 1 B BF16 [n, rank] | 2 y BF16 [*, y_stride] | 3 params
// Grids    down: ceil(rank / 8) threadgroups x 256 threads (one simdgroup per rank column j)
//          up  : ceil(n / 256)  threadgroups x 256 threads (one thread per output feature n)
// Limits   1 <= rows <= 16, 1 <= rank <= 128, rank % 4 == 0, k % 4 == 0, x_stride % 4 == 0 (ushort4 loads, 8 B aligned).
//          n is unbounded by the kernel (Qwen4 projections use n <= 8192).

#include <metal_stdlib>
using namespace metal;

#define QW4_LORA_MAX_ROWS 16u
#define QW4_LORA_MAX_RANK 128u

struct Qw4LoraDownParams {
    uint rows;       // 1..16 draft rows receiving the delta
    uint row_start;  // first draft row inside x / y
    uint k;          // input features (% 4 == 0)
    uint rank;       // 1..128 (% 4 == 0)
    uint x_stride;   // elements between x rows (% 4 == 0)
    uint pad0;
    uint pad1;
    uint pad2;
};

struct Qw4LoraUpParams {
    uint  rows;       // 1..16
    uint  row_start;  // first draft row inside y
    uint  n;          // output features
    uint  rank;       // 1..128 (% 4 == 0)
    uint  y_stride;   // elements between y rows
    float scale;      // alpha / rank
    uint  pad0;
    uint  pad1;
};

static inline float qw4_lora_bf2f(ushort b) {
    return as_type<float>(uint(b) << 16);
}

// Bit-exact IEEE round-to-nearest-even FP32 -> BF16 (NaN stays NaN, quietened; +-Inf preserved).
static inline ushort qw4_lora_f2bf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

static inline float4 qw4_lora_bf4(ushort4 b) {
    return float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                  as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
}

kernel void qw4_lora_down_bf16(
    device const ushort*          x   [[buffer(0)]],
    device const ushort*          A   [[buffer(1)]],
    device float*                 z   [[buffer(2)]],
    constant Qw4LoraDownParams&   p   [[buffer(3)]],
    uint                          tg  [[threadgroup_position_in_grid]],
    uint                          sg  [[simdgroup_index_in_threadgroup]],
    uint                          lane [[thread_index_in_simdgroup]])
{
    const uint j = tg * 8u + sg;
    if (j >= p.rank || p.rows == 0u || p.rows > QW4_LORA_MAX_ROWS || p.rank > QW4_LORA_MAX_RANK) {
        return; // uniform per simdgroup
    }
    const uint R  = p.rows;
    const uint k4 = p.k >> 2;
    device const ushort4* a4 = reinterpret_cast<device const ushort4*>(A) + ulong(j) * ulong(k4);

    float acc[QW4_LORA_MAX_ROWS];
    for (uint r = 0u; r < QW4_LORA_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint c = lane; c < k4; c += 32u) {
        const float4 af = qw4_lora_bf4(a4[c]);
        for (uint r = 0u; r < QW4_LORA_MAX_ROWS; ++r) {
            if (r < R) {
                device const ushort4* x4 =
                    reinterpret_cast<device const ushort4*>(x + ulong(p.row_start + r) * ulong(p.x_stride));
                const float4 xf = qw4_lora_bf4(x4[c]);
                float a = acc[r];
                a = fma(af.x, xf.x, a);
                a = fma(af.y, xf.y, a);
                a = fma(af.z, xf.z, a);
                a = fma(af.w, xf.w, a);
                acc[r] = a;
            }
        }
    }

    for (uint r = 0u; r < QW4_LORA_MAX_ROWS; ++r) {
        if (r < R) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u) {
                z[ulong(r) * ulong(p.rank) + j] = s;
            }
        }
    }
}

kernel void qw4_lora_up_add_bf16(
    device const float*           z   [[buffer(0)]],
    device const ushort*          B   [[buffer(1)]],
    device ushort*                y   [[buffer(2)]],
    constant Qw4LoraUpParams&     p   [[buffer(3)]],
    uint                          gid [[thread_position_in_grid]])
{
    const uint n = gid;
    if (n >= p.n || p.rows == 0u || p.rows > QW4_LORA_MAX_ROWS || p.rank == 0u || p.rank > QW4_LORA_MAX_RANK) {
        return;
    }
    const uint R  = p.rows;
    const uint r4 = p.rank >> 2;
    device const ushort4* b4 = reinterpret_cast<device const ushort4*>(B) + ulong(n) * ulong(r4);

    float acc[QW4_LORA_MAX_ROWS];
    for (uint r = 0u; r < QW4_LORA_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint c = 0u; c < r4; ++c) {
        const float4 bf = qw4_lora_bf4(b4[c]);
        for (uint r = 0u; r < QW4_LORA_MAX_ROWS; ++r) {
            if (r < R) {
                const float4 zf = reinterpret_cast<device const float4*>(z + ulong(r) * ulong(p.rank))[c];
                float a = acc[r];
                a = fma(zf.x, bf.x, a);
                a = fma(zf.y, bf.y, a);
                a = fma(zf.z, bf.z, a);
                a = fma(zf.w, bf.w, a);
                acc[r] = a;
            }
        }
    }

    for (uint r = 0u; r < QW4_LORA_MAX_ROWS; ++r) {
        if (r < R) {
            device ushort* yp = y + ulong(p.row_start + r) * ulong(p.y_stride) + n;
            const float yf = qw4_lora_bf2f(*yp);
            *yp = qw4_lora_f2bf(fma(p.scale, acc[r], yf)); // single-rounding FP32 add, then one BF16 RNE
        }
    }
}

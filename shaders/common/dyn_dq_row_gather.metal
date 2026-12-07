// shaders/common/dyn_dq_row_gather.metal — STRICT (-fno-fast-math) DynamoQ_Row_Int4 gather (spec §3.1.4, §3.4):
//
//   out[t, c*heads*dim + h*dim + d] = rA(float(q[id, d]) * f16(s_r[id])),   id = ids[t, h],  c = 0..copies-1
//
// q: I4_PACKED [table_rows, dim/2] (LSB-first two's complement, -8..7), s_r: fp16 (or bf16 via kDqScaleBf16)
// [table_rows]. The FP32 product (4-bit x 11-bit significands) is exact => ONE RNE rounding (rA). Ids outside
// [0, table_rows) produce zeros. `copies` > 1 writes bit-identical copies (e.g. hyper-connection streams).
//
// Buffers: 0 q (uchar) | 1 s_r (ushort) | 2 ids (int [tokens, heads]) | 3 out (BF16) | 4 DqGatherParams.
// Grid (tokens, heads) x 64 threads; thread handles 8 elements (one u32 word) per step. dim % 8 == 0,
// out_stride % 4 == 0 (host-validated).

#include "dyn_dq.h"

kernel void dyn_dq_row_i4_gather(device const uchar* q [[buffer(0)]], device const ushort* s_r [[buffer(1)]],
                                 device const int* ids [[buffer(2)]], device ushort* out [[buffer(3)]],
                                 constant DqGatherParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint h = tg.y;
    if (t >= p.tokens || h >= p.heads) {
        return;
    }
    const int id = ids[ulong(t) * ulong(p.heads) + h];
    const bool valid = id >= 0 && uint(id) < p.table_rows;
    const float s = valid ? dq_scale(s_r[uint(id)], dq_scale_is_bf16(p.mode)) : 0.0f;
    const uint row_bytes = p.dim / 2u;
    device const uint* row =
        reinterpret_cast<device const uint*>(q + (valid ? ulong(uint(id)) * ulong(row_bytes) : 0ul));
    const uint copies = max(p.copies, 1u);
    for (uint w = tid; w < p.dim / 8u; w += 64u) {
        const uint word = valid ? row[w] : 0u;
        ushort o[8];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            o[j] = valid ? dq_f2bf(float(dq_word_elem<4u>(word, j)) * s) : ushort(0);
        }
        for (uint c = 0u; c < copies; ++c) {
            device ushort4* op = reinterpret_cast<device ushort4*>(
                out + ulong(t) * ulong(p.out_stride) + ulong(c) * ulong(p.heads) * ulong(p.dim) + h * p.dim + 8u * w);
            op[0] = ushort4(o[0], o[1], o[2], o[3]);
            op[1] = ushort4(o[4], o[5], o[6], o[7]);
        }
    }
}

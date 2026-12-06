// shaders/common/dyn_fitq_gather.metal — STRICT (-fno-fast-math by file name) FITQ `int8row` gathers (spec §2.3.4).
//
//   dyn_fitq_int8row_gather     : X[t, c, :] = rA((u8[id_t, :] - 128) * f16(scale[id_t])) for c = 0..copies-1
//                                 (embed_tokens; the `copies` = hc_streams outputs are bit copies).
//   dyn_fitq_int8row_ple_gather : E[t, dim*h + d] = rA((u8[row_{t,h}, d] - 128) * f16(scale[row_{t,h}]))
//                                 (PLE: `heads` table rows per token, e.g. 16 x 128).
// The FP32 product is exact (8 x 11 significant bits) => exactly one RNE (to BF16). Ids outside [0, table_rows)
// (e.g. padding = -1) produce +0.0 rows. Every output element depends only on its own id => rows-exact.
// Buffers: 0 u8 [table_rows, dim] | 1 scale fp16 [table_rows] | 2 ids I32 | 3 out BF16 | 4 DynFitqGatherParams.

#include "dyn_fitq.h"

struct DynFitqGatherParams {
    uint tokens;
    uint dim;          // row length (per head for PLE)
    uint table_rows;
    uint copies;       // embed: hc_streams; PLE: heads
    uint out_stride;   // elements per output token row
    uint pad0, pad1, pad2;
};

static inline ushort dyn_fitq_int8row_elem(device const uchar* u8, device const ushort* scale, int id, uint rows,
                                           uint dim, uint d) {
    if (id < 0 || uint(id) >= rows) {
        return ushort(0);
    }
    const float s = fitq_f16(scale[id]);
    return dyn_f2bf(float(int(u8[ulong(id) * ulong(dim) + d]) - 128) * s);
}

// Grid (tokens) x 256.
kernel void dyn_fitq_int8row_gather(device const uchar* u8 [[buffer(0)]], device const ushort* scale [[buffer(1)]],
                                    device const int* ids [[buffer(2)]], device ushort* out [[buffer(3)]],
                                    constant DynFitqGatherParams& p [[buffer(4)]],
                                    uint t [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.tokens) {
        return;
    }
    const int id = ids[t];
    device ushort* o = out + ulong(t) * ulong(p.out_stride);
    for (uint d = tid; d < p.dim; d += 256u) {
        const ushort v = dyn_fitq_int8row_elem(u8, scale, id, p.table_rows, p.dim, d);
        for (uint c = 0u; c < p.copies; ++c) {
            o[c * p.dim + d] = v;
        }
    }
}

// Grid (tokens, heads) x 128.
kernel void dyn_fitq_int8row_ple_gather(device const uchar* u8 [[buffer(0)]], device const ushort* scale [[buffer(1)]],
                                        device const int* ids [[buffer(2)]], device ushort* out [[buffer(3)]],
                                        constant DynFitqGatherParams& p [[buffer(4)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint h = tg.y;
    if (t >= p.tokens || h >= p.copies) {
        return;
    }
    const int id = ids[t * p.copies + h];
    device ushort* o = out + ulong(t) * ulong(p.out_stride) + ulong(h) * ulong(p.dim);
    for (uint d = tid; d < p.dim; d += 128u) {
        o[d] = dyn_fitq_int8row_elem(u8, scale, id, p.table_rows, p.dim, d);
    }
}

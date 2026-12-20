// src/models/qwen4/qwen4_litetree.cpp — Phase T (SoloSpec LiteTree): NEON one-pass tree scorer + best-first,
// throughput-optimal TreePlan builder. Math contract: qwen4_litetree.hpp.

#include "models/qwen4/qwen4_litetree.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace dynamo::qwen4 {

namespace {

inline Status lt_bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "litetree: " + m); }
inline Status lt_fmt(const std::string& m) { return Status::Err(ErrorCode::FormatError, "litetree: " + m); }

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

inline float lpf(float x) noexcept { return (x >= kLiteTreeLpFloor) ? x : kLiteTreeLpFloor; }

inline bool is_mult4(uint32_t v) noexcept { return v > 0u && (v & 3u) == 0u; }

// n % 4 == 0.
inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    for (; i < n; i += 4u) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    return vaddvq_f32(vaddq_f32(s0, s1));
}

// y[j] += s * x[j], n % 4 == 0.
inline void axpy_f32(float* y, const float* x, float s, uint32_t n) noexcept {
    const float32x4_t vs = vdupq_n_f32(s);
    for (uint32_t i = 0; i < n; i += 4u) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), vs));
}

// Y[n, o] = X[n, k] W[o, k]^T, k % 4 == 0. 4x4 register blocks (16 independent FMA chains).
void gemm_nt(const float* X, uint32_t n, const float* W, uint32_t o, uint32_t k, float* Y) noexcept {
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        const float* x0 = X + size_t(i) * k;
        const float* x1 = x0 + k;
        const float* x2 = x1 + k;
        const float* x3 = x2 + k;
        uint32_t j = 0;
        for (; j + 4u <= o; j += 4u) {
            const float* w0 = W + size_t(j) * k;
            const float* w1 = w0 + k;
            const float* w2 = w1 + k;
            const float* w3 = w2 + k;
            float32x4_t a00 = vdupq_n_f32(0.f), a01 = a00, a02 = a00, a03 = a00, a10 = a00, a11 = a00, a12 = a00,
                        a13 = a00, a20 = a00, a21 = a00, a22 = a00, a23 = a00, a30 = a00, a31 = a00, a32 = a00,
                        a33 = a00;
            for (uint32_t kk = 0; kk < k; kk += 4u) {
                const float32x4_t v0 = vld1q_f32(x0 + kk), v1 = vld1q_f32(x1 + kk), v2 = vld1q_f32(x2 + kk),
                                  v3 = vld1q_f32(x3 + kk);
                const float32x4_t u0 = vld1q_f32(w0 + kk), u1 = vld1q_f32(w1 + kk), u2 = vld1q_f32(w2 + kk),
                                  u3 = vld1q_f32(w3 + kk);
                a00 = vfmaq_f32(a00, v0, u0); a01 = vfmaq_f32(a01, v0, u1);
                a02 = vfmaq_f32(a02, v0, u2); a03 = vfmaq_f32(a03, v0, u3);
                a10 = vfmaq_f32(a10, v1, u0); a11 = vfmaq_f32(a11, v1, u1);
                a12 = vfmaq_f32(a12, v1, u2); a13 = vfmaq_f32(a13, v1, u3);
                a20 = vfmaq_f32(a20, v2, u0); a21 = vfmaq_f32(a21, v2, u1);
                a22 = vfmaq_f32(a22, v2, u2); a23 = vfmaq_f32(a23, v2, u3);
                a30 = vfmaq_f32(a30, v3, u0); a31 = vfmaq_f32(a31, v3, u1);
                a32 = vfmaq_f32(a32, v3, u2); a33 = vfmaq_f32(a33, v3, u3);
            }
            float* y0 = Y + size_t(i) * o + j;
            float* y1 = y0 + o;
            float* y2 = y1 + o;
            float* y3 = y2 + o;
            y0[0] = vaddvq_f32(a00); y0[1] = vaddvq_f32(a01); y0[2] = vaddvq_f32(a02); y0[3] = vaddvq_f32(a03);
            y1[0] = vaddvq_f32(a10); y1[1] = vaddvq_f32(a11); y1[2] = vaddvq_f32(a12); y1[3] = vaddvq_f32(a13);
            y2[0] = vaddvq_f32(a20); y2[1] = vaddvq_f32(a21); y2[2] = vaddvq_f32(a22); y2[3] = vaddvq_f32(a23);
            y3[0] = vaddvq_f32(a30); y3[1] = vaddvq_f32(a31); y3[2] = vaddvq_f32(a32); y3[3] = vaddvq_f32(a33);
        }
        for (; j < o; ++j) {
            const float* w = W + size_t(j) * k;
            Y[size_t(i) * o + j] = dot_f32(x0, w, k);
            Y[size_t(i + 1u) * o + j] = dot_f32(x1, w, k);
            Y[size_t(i + 2u) * o + j] = dot_f32(x2, w, k);
            Y[size_t(i + 3u) * o + j] = dot_f32(x3, w, k);
        }
    }
    for (; i < n; ++i) {
        const float* x = X + size_t(i) * k;
        uint32_t j = 0;
        for (; j + 4u <= o; j += 4u) {
            const float* w0 = W + size_t(j) * k;
            const float* w1 = w0 + k;
            const float* w2 = w1 + k;
            const float* w3 = w2 + k;
            float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
            for (uint32_t kk = 0; kk < k; kk += 4u) {
                const float32x4_t v = vld1q_f32(x + kk);
                a0 = vfmaq_f32(a0, v, vld1q_f32(w0 + kk));
                a1 = vfmaq_f32(a1, v, vld1q_f32(w1 + kk));
                a2 = vfmaq_f32(a2, v, vld1q_f32(w2 + kk));
                a3 = vfmaq_f32(a3, v, vld1q_f32(w3 + kk));
            }
            float* y = Y + size_t(i) * o + j;
            y[0] = vaddvq_f32(a0); y[1] = vaddvq_f32(a1); y[2] = vaddvq_f32(a2); y[3] = vaddvq_f32(a3);
        }
        for (; j < o; ++j) Y[size_t(i) * o + j] = dot_f32(x, W + size_t(j) * k, k);
    }
}

// out[i] = rA(x_i / sqrt(mean(x^2) + eps)) from a BF16 row (d % 4 == 0).
void rms_bf16_row(const uint16_t* src, uint32_t d, float eps, float* out) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
    uint32_t i = 0;
    for (; i + 8u <= d; i += 8u) {
        const uint16x8_t b = vld1q_u16(src + i);
        const float32x4_t lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        const float32x4_t hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        vst1q_f32(out + i, lo);
        vst1q_f32(out + i + 4u, hi);
        s0 = vfmaq_f32(s0, lo, lo);
        s1 = vfmaq_f32(s1, hi, hi);
    }
    for (; i < d; i += 4u) {
        const float32x4_t v = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(src + i), 16));
        vst1q_f32(out + i, v);
        s0 = vfmaq_f32(s0, v, v);
    }
    const float ss = vaddvq_f32(vaddq_f32(s0, s1));
    const float inv = 1.0f / std::sqrt(ss / float(d) + eps);
    // BF16 round-to-nearest-even of x * inv (finite inputs; NaN propagate as NaN).
    const float32x4_t vinv = vdupq_n_f32(inv);
    const uint32x4_t bias = vdupq_n_u32(0x7FFFu), one = vdupq_n_u32(1u), mask = vdupq_n_u32(0xFFFF0000u);
    for (uint32_t j = 0; j < d; j += 4u) {
        const uint32x4_t u = vreinterpretq_u32_f32(vmulq_f32(vld1q_f32(out + j), vinv));
        const uint32x4_t r = vaddq_u32(u, vaddq_u32(bias, vandq_u32(vshrq_n_u32(u, 16), one)));
        vst1q_f32(out + j, vreinterpretq_f32_u32(vandq_u32(r, mask)));
    }
}

void layernorm(float* y, uint32_t n, const float* w, const float* b, float eps) noexcept {
    float mean = 0.f;
    for (uint32_t i = 0; i < n; ++i) mean += y[i];
    mean /= float(n);
    float var = 0.f;
    for (uint32_t i = 0; i < n; ++i) {
        const float c = y[i] - mean;
        var += c * c;
    }
    var /= float(n);
    const float inv = 1.0f / std::sqrt(var + eps);
    for (uint32_t i = 0; i < n; ++i) y[i] = (y[i] - mean) * inv * w[i] + b[i];
}

inline uint32_t cache_slot(int32_t id, uint32_t cap) noexcept {
    return (uint32_t(id) * 2654435761u) & (cap - 1u);
}

// Exact IEEE fp16 -> fp32, integer-only: a bit-for-bit mirror of fitq_f16 (shaders/common/dyn_fitq.h).
inline float lt_fitq_f16(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h >> 15) << 31;
    const uint32_t e = (uint32_t(h) >> 10) & 31u;
    const uint32_t m = uint32_t(h) & 1023u;
    uint32_t f;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        const uint32_t p = 31u - uint32_t(__builtin_clz(m));  // MSB position 0..9
        f = s | ((p + 103u) << 23) | ((m << (23u - p)) & 0x7FFFFFu);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// FP32 -> BF16 bits: a bit-for-bit mirror of dyn_f2bf (shaders/common/dyn_fitq.h): RNE, NaN quieted keeping payload.
inline uint16_t lt_dyn_f2bf(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// FITQ int8row embed row t -> BF16 [d]: exactly dyn_fitq_int8row_elem (FitqKernels::gather / embed_rows on FITQ),
// rA((u8[t, j] - 128) * f16(scale[t])). The FP32 product is exact (8 x 11 significant bits) => one RNE.
void fitq_int8row_row(const uint8_t* u8, const uint16_t* scale, uint32_t t, uint32_t d, uint16_t* out) noexcept {
    const float s = lt_fitq_f16(scale[t]);
    const uint8_t* row = u8 + size_t(t) * d;
    for (uint32_t j = 0; j < d; ++j) out[j] = lt_dyn_f2bf(float(int32_t(row[j]) - 128) * s);
}

} // namespace

// ------------------------------------------------------------------------------------------------------------
// Config / tensor table
// ------------------------------------------------------------------------------------------------------------
Status validate_litetree_config(const LiteTreeConfig& c) {
    if (c.K == 0u || c.K > kLiteTreeMaxK) return lt_fmt("K must be in 1..16");
    if (c.max_depth == 0u || c.max_depth > kLiteTreeMaxDepth) return lt_fmt("max_depth must be in 1..15");
    if (!is_mult4(c.d_embed) || !is_mult4(c.r) || !is_mult4(c.m_h) || !is_mult4(c.mlp_hid)) {
        return lt_fmt("d_embed, r, m_h and mlp_hid must be positive multiples of 4");
    }
    if (!(c.rms_eps > 0.0f) || !(c.ln_eps > 0.0f) || !std::isfinite(c.rms_eps) || !std::isfinite(c.ln_eps)) {
        return lt_fmt("eps must be finite and > 0");
    }
    return Status::Ok();
}

LiteTreeTensorInfo litetree_tensor_info(const LiteTreeConfig& c, uint32_t i) {
    const uint64_t d = c.d_embed, r = c.r, S = c.slots(), K = c.K, Dm = c.max_depth;
    auto t1 = [](const char* n, uint64_t a) { return LiteTreeTensorInfo{n, 1u, {a, 0, 0}}; };
    auto t2 = [](const char* n, uint64_t a, uint64_t b) { return LiteTreeTensorInfo{n, 2u, {a, b, 0}}; };
    switch (i) {
    case 0:  return t2("Wh.weight", r, d);
    case 1:  return t1("ln_h.weight", r);
    case 2:  return t1("ln_h.bias", r);
    case 3:  return t2("Wm.weight", c.m_h, d);
    case 4:  return t2("mlp1.weight", c.mlp_hid, c.in_feat());
    case 5:  return t1("mlp1.bias", c.mlp_hid);
    case 6:  return t2("mlp2.weight", K + 2u, c.mlp_hid);
    case 7:  return t1("mlp2.bias", K + 2u);
    case 8:  return t2("Wu.weight", r, d);
    case 9:  return t1("ln_u.weight", r);
    case 10: return t1("ln_u.bias", r);
    case 11: return t2("Wv.weight", r, d);
    case 12: return t2("M", r, r);
    case 13: return t1("g", r);
    case 14: return t1("gh", r);
    case 15: return t2("w_tok.weight", 1u, d);
    case 16: return t2("cross.weight", 1u, 2u * S);
    case 17: return t1("log_a", Dm);
    case 18: return LiteTreeTensorInfo{"T", 3u, {Dm, S, K}};
    case 19: return t1("eq", Dm);
    case 20: return t1("bn", Dm);
    default: return LiteTreeTensorInfo{};
    }
}

std::vector<float>* litetree_tensor_slot(LiteTreeWeights& w, uint32_t i) {
    std::vector<float>* const slots[kLiteTreeNumTensors] = {
        &w.Wh, &w.ln_h_w, &w.ln_h_b, &w.Wm, &w.mlp1_w, &w.mlp1_b, &w.mlp2_w, &w.mlp2_b, &w.Wu, &w.ln_u_w, &w.ln_u_b,
        &w.Wv, &w.M, &w.g, &w.gh, &w.w_tok, &w.cross, &w.log_a, &w.T, &w.eq, &w.bn};
    return i < kLiteTreeNumTensors ? slots[i] : nullptr;
}

const std::vector<float>* litetree_tensor_slot(const LiteTreeWeights& w, uint32_t i) {
    return litetree_tensor_slot(const_cast<LiteTreeWeights&>(w), i);
}

// ------------------------------------------------------------------------------------------------------------
// Planner
// ------------------------------------------------------------------------------------------------------------
namespace {

struct HeapEntry {
    double   key;     // -(cumulative log-prob)
    uint32_t parent;  // parent pop order
    uint32_t rank;    // candidate rank in the row
    float    cond;    // score given parent
};

// std heap is a max-heap on `less`: `worse(a, b)` == a pops after b.
inline bool heap_worse(const HeapEntry& a, const HeapEntry& b) noexcept {
    if (a.key != b.key) return a.key > b.key;
    if (a.parent != b.parent) return a.parent > b.parent;
    return a.rank > b.rank;
}

struct DenseCtx {
    const float* scores;
    uint32_t     depth;
    uint32_t     K;
};

const float* dense_row(void* ctx, uint32_t d, uint32_t s) {
    const auto* c = static_cast<const DenseCtx*>(ctx);
    if (d >= c->depth || s > c->K) return nullptr;
    return c->scores + (size_t(d) * (c->K + 1u) + s) * c->K;
}

} // namespace

Status qwen4_litetree_build_plan(int32_t root_tok, const int32_t* cand_ids, uint32_t cand_stride, uint32_t depth,
                                 uint32_t K, LiteTreeRowFn row_fn, void* ctx, const LiteTreePlanPolicy& policy,
                                 LiteTreePlanResult* out) {
    if (out == nullptr) return lt_bad("null out");
    if (K == 0u || K > kLiteTreeMaxK) return lt_bad("K must be in 1..16");
    if (depth > kLiteTreeMaxDepth) return lt_bad("depth must be <= 15");
    if (depth > 0u && (cand_ids == nullptr || row_fn == nullptr || cand_stride < K)) {
        return lt_bad("null candidates / row source or cand_stride < K");
    }
    if (policy.min_R == 0u || policy.min_R > kMaxTreeRows) return lt_bad("min_R must be in 1..16");
    if (policy.fixed_R > kMaxTreeRows) return lt_bad("fixed_R must be <= 16");
    if (!std::isfinite(policy.fixed_ms)) return lt_bad("fixed_ms must be finite");
    for (uint32_t i = 0; i <= kMaxTreeRows; ++i) {
        if (!std::isfinite(policy.ver_ms[i])) return lt_bad("ver_ms entries must be finite");
    }

    LiteTreePlanResult& o = *out;
    o = LiteTreePlanResult{};
    const uint32_t r_cap = (policy.fixed_R > 0u) ? policy.fixed_R
                                                 : std::max(1u, std::min(policy.max_R, kMaxTreeRows));
    const uint32_t bp_cap = std::min(policy.max_branch_points, kMaxTreeBranchPoints);

    o.tokens_lo[0] = root_tok;
    o.parents_lo[0] = -1;
    o.depth_lo[0] = 0u;
    o.slot_lo[0] = static_cast<uint8_t>(K);
    o.cum_lp[0] = 0.0;
    o.cond_lp[0] = 0.0f;
    uint32_t count = 1u;

    HeapEntry heap[kMaxTreeRows * kLiteTreeMaxK];
    uint32_t hn = 0u;
    uint32_t child_cnt[kMaxTreeRows] = {};
    uint32_t branch_pts = 0u;

    auto push_children = [&](uint32_t u) -> Status {
        const uint32_t d = o.depth_lo[u];
        if (d >= depth) return Status::Ok();
        const float* row = row_fn(ctx, d, o.slot_lo[u]);
        if (row == nullptr) return lt_bad("row source returned null");
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t id = cand_ids[size_t(d) * cand_stride + k];
            if (id < 0 || !std::isfinite(row[k])) continue;
            heap[hn++] = HeapEntry{-(o.cum_lp[u] + double(row[k])), u, k, row[k]};
            std::push_heap(heap, heap + hn, heap_worse);
        }
        return Status::Ok();
    };

    Status st = push_children(0u);
    if (!st.ok()) return st;
    while (count < r_cap && hn > 0u) {
        std::pop_heap(heap, heap + hn, heap_worse);
        const HeapEntry e = heap[--hn];
        if (child_cnt[e.parent] == 1u) {
            if (branch_pts >= bp_cap) continue;  // would create one branch point too many
            ++branch_pts;
        }
        ++child_cnt[e.parent];
        const uint32_t u = count++;
        const uint32_t pd = o.depth_lo[e.parent];
        o.tokens_lo[u] = cand_ids[size_t(pd) * cand_stride + e.rank];
        o.parents_lo[u] = static_cast<int8_t>(e.parent);
        o.depth_lo[u] = static_cast<uint8_t>(pd + 1u);
        o.slot_lo[u] = static_cast<uint8_t>(e.rank);
        o.cum_lp[u] = -e.key;
        o.cond_lp[u] = e.cond;
        if (count < r_cap) {  // the final node's children could never be popped: skip its row evaluation
            st = push_children(u);
            if (!st.ok()) return st;
        }
    }
    o.popped = count;

    // Throughput-optimal prefix size.
    uint32_t R = 1u;
    double   E[kMaxTreeRows + 1] = {};
    E[1] = 1.0;
    for (uint32_t i = 1; i < count; ++i) E[i + 1u] = E[i] + std::exp(o.cum_lp[i]);
    auto objective = [&](uint32_t n) { return E[n] / (double(policy.fixed_ms) + double(policy.ver_ms[n])); };
    if (policy.fixed_R > 0u) {
        R = std::min(policy.fixed_R, count);
        if (!(double(policy.fixed_ms) + double(policy.ver_ms[R]) > 0.0)) return lt_bad("fixed_ms + ver_ms[R] <= 0");
    } else {
        const uint32_t hi = std::min(r_cap, count);
        const uint32_t lo = std::min(policy.min_R, hi);
        double best = -1.0;
        for (uint32_t n = lo; n <= hi; ++n) {
            if (!(double(policy.fixed_ms) + double(policy.ver_ms[n]) > 0.0)) return lt_bad("fixed_ms + ver_ms[R] <= 0");
            const double v = objective(n);
            if (v > best) {
                best = v;
                R = n;
            }
        }
    }
    o.R = R;
    o.expected_len = E[R];
    o.objective = objective(R);

    float cond_probs[kMaxTreeRows] = {};
    for (uint32_t i = 0; i < R; ++i) cond_probs[i] = (i == 0u) ? 1.0f : std::exp(o.cond_lp[i]);
    return build_tree_plan_from_level_order(o.tokens_lo, o.parents_lo, cond_probs, R, &o.plan, o.plan_index);
}

Status qwen4_litetree_build_plan(int32_t root_tok, const int32_t* cand_ids, uint32_t cand_stride, uint32_t depth,
                                 uint32_t K, const float* scores, const LiteTreePlanPolicy& policy,
                                 LiteTreePlanResult* out) {
    if (depth > 0u && scores == nullptr) return lt_bad("null scores");
    DenseCtx ctx{scores, depth, K};
    return qwen4_litetree_build_plan(root_tok, cand_ids, cand_stride, depth, K, dense_row, &ctx, policy, out);
}

Status qwen4_litetree_fill_draft_q(const LiteTreePlanResult& res, const int32_t* cand_ids, uint32_t cand_stride,
                                   uint32_t depth, uint32_t K, LiteTreeRowFn row_fn, void* ctx,
                                   LiteTreeDraftQStore* store, DraftQ q_nodes[kMaxTreeRows]) {
    if (store == nullptr || q_nodes == nullptr) return lt_bad("null DraftQ store / array");
    if (K == 0u || K > kLiteTreeMaxK || res.R == 0u || res.R > kMaxTreeRows) return lt_bad("bad K / plan size");
    for (uint32_t i = 0; i < kMaxTreeRows; ++i) q_nodes[i] = DraftQ{};
    for (uint32_t u = 0; u < res.R; ++u) {
        const uint32_t pi = res.plan_index[u];
        if (pi >= res.R) return lt_bad("plan_index out of range");
        const uint32_t d = res.depth_lo[u];
        if (d >= depth) continue;  // no candidate row: leaf by construction -> PointMass
        if (cand_ids == nullptr || row_fn == nullptr) return lt_bad("null candidates / row source");
        const float* row = row_fn(ctx, d, res.slot_lo[u]);
        if (row == nullptr) return lt_bad("row source returned null");
        uint32_t n = 0;
        double sum = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t id = cand_ids[size_t(d) * cand_stride + k];
            if (id < 0 || !std::isfinite(row[k])) continue;
            store->ids[pi][n] = id;
            store->probs[pi][n] = std::exp(row[k]);
            sum += double(store->probs[pi][n]);
            ++n;
        }
        if (n == 0u || !(sum > 0.0)) continue;
        for (uint32_t k = 0; k < n; ++k) store->probs[pi][k] = float(double(store->probs[pi][k]) / sum);
        DraftQ& q = q_nodes[pi];
        q.kind = DraftQ::Kind::Sparse;
        q.cand_ids = store->ids[pi];
        q.cand_probs = store->probs[pi];
        q.n_cand = n;
    }
    return Status::Ok();
}

// ------------------------------------------------------------------------------------------------------------
// Scorer
// ------------------------------------------------------------------------------------------------------------
Qwen4LiteTreeScorer::~Qwen4LiteTreeScorer() = default;

Status Qwen4LiteTreeScorer::create(const LiteTreeConfig& cfg, LiteTreeWeights weights,
                                   std::unique_ptr<Qwen4LiteTreeScorer>* out, uint32_t cache_entries) {
    if (out == nullptr) return lt_bad("null out");
    out->reset();
    Status st = validate_litetree_config(cfg);
    if (!st.ok()) return st;
    if (cache_entries != 0u && (cache_entries & (cache_entries - 1u)) != 0u) {
        return lt_bad("cache_entries must be 0 or a power of two");
    }
    for (uint32_t i = 0; i < kLiteTreeNumTensors; ++i) {
        const LiteTreeTensorInfo ti = litetree_tensor_info(cfg, i);
        const std::vector<float>* v = litetree_tensor_slot(weights, i);
        if (v->size() != ti.elems()) return lt_fmt(std::string("weight size mismatch for ") + ti.name);
        for (float x : *v) {
            if (!std::isfinite(x)) return lt_fmt(std::string("non-finite weight in ") + ti.name);
        }
    }

    std::unique_ptr<Qwen4LiteTreeScorer> self(new Qwen4LiteTreeScorer());
    self->cfg_ = cfg;
    self->w_ = std::move(weights);
    const uint32_t d = cfg.d_embed, r = cfg.r, H1 = cfg.mlp_hid, F = cfg.in_feat();
    const LiteTreeWeights& w = self->w_;

    self->Wdep_.resize(size_t(r + cfg.m_h) * d);
    std::memcpy(self->Wdep_.data(), w.Wh.data(), w.Wh.size() * sizeof(float));
    std::memcpy(self->Wdep_.data() + w.Wh.size(), w.Wm.data(), w.Wm.size() * sizeof(float));

    self->Wtok_.resize(size_t(2u * r + 1u) * d);
    std::memcpy(self->Wtok_.data(), w.Wu.data(), w.Wu.size() * sizeof(float));
    std::memcpy(self->Wtok_.data() + w.Wu.size(), w.Wv.data(), w.Wv.size() * sizeof(float));
    std::memcpy(self->Wtok_.data() + w.Wu.size() + w.Wv.size(), w.w_tok.data(), w.w_tok.size() * sizeof(float));

    self->W1T_.resize(size_t(F) * H1);
    for (uint32_t h = 0; h < H1; ++h) {
        for (uint32_t f = 0; f < F; ++f) self->W1T_[size_t(f) * H1 + h] = w.mlp1_w[size_t(h) * F + f];
    }
    self->a_.resize(cfg.max_depth);
    for (uint32_t i = 0; i < cfg.max_depth; ++i) {
        self->a_[i] = std::exp(w.log_a[i]);
        if (!std::isfinite(self->a_[i])) return lt_fmt("exp(log_a) overflows to non-finite");
    }

    self->entry_floats_ = (3u * r + 1u + 3u) & ~3u;
    self->cache_cap_ = cache_entries;
    if (cache_entries > 0u) {
        self->cache_.assign(size_t(cache_entries) * self->entry_floats_, 0.0f);
        self->cache_tag_.assign(cache_entries, -1);
        self->cache_epoch_.assign(cache_entries, 0u);
    }
    const size_t max_tok = 1u + size_t(cfg.max_depth) * cfg.K;
    self->overflow_.resize(max_tok * self->entry_floats_);
    self->xbuf_.resize(max_tok * d);
    self->ebuf_.resize(d);
    self->ybuf_.resize(max_tok * std::max(2u * r + 1u, r + cfg.m_h));
    self->hbuf_.resize(H1);
    *out = std::move(self);
    return Status::Ok();
}

void Qwen4LiteTreeScorer::clear_cache() noexcept {
    std::fill(cache_tag_.begin(), cache_tag_.end(), -1);
    hits_ = misses_ = 0;
}

const float* Qwen4LiteTreeScorer::token_entry(int32_t id) const noexcept {
    const auto it = std::lower_bound(uniq_.begin(), uniq_.end(), id);
    if (it == uniq_.end() || *it != id) return nullptr;
    return uniq_ptr_[size_t(it - uniq_.begin())];
}

Status Qwen4LiteTreeScorer::prepare(const LiteTreeInputs& in) {
    const LiteTreeConfig& c = cfg_;
    const uint32_t K = c.K, d = c.d_embed, r = c.r, S = c.slots(), H1 = c.mlp_hid;
    if (in.depth > c.max_depth) return lt_bad("depth exceeds max_depth");
    // BF16 `embed` wins; else the FITQ int8row pair (u8 + fp16 scale) must be complete.
    const bool fitq_embed = in.embed == nullptr && in.embed_u8 != nullptr && in.embed_scale_f16 != nullptr;
    if ((in.embed == nullptr && !fitq_embed) || in.vocab == 0u) return lt_bad("null embed table");
    if (in.root_tok < 0 || uint32_t(in.root_tok) >= in.vocab) return lt_bad("root token out of range");
    if (in.depth > 0u && (in.cand_ids == nullptr || in.cand_lp == nullptr || in.none_lp == nullptr ||
                          in.hidden == nullptr || in.cand_stride < K)) {
        return lt_bad("null candidate / hidden inputs or cand_stride < K");
    }
    const uint32_t hs = in.hidden_stride ? in.hidden_stride : d;
    if (hs < d) return lt_bad("hidden_stride < d_embed");
    in_ = in;
    D_ = in.depth;

    // ---- unique tokens + cache lookup ----
    if (++epoch_ == 0u) {
        std::fill(cache_epoch_.begin(), cache_epoch_.end(), 0u);
        epoch_ = 1u;
    }
    uniq_.clear();
    uniq_.push_back(in.root_tok);
    for (uint32_t dd = 0; dd < D_; ++dd) {
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t id = in.cand_ids[size_t(dd) * in.cand_stride + k];
            if (id >= 0 && uint32_t(id) < in.vocab) uniq_.push_back(id);
        }
    }
    std::sort(uniq_.begin(), uniq_.end());
    uniq_.erase(std::unique(uniq_.begin(), uniq_.end()), uniq_.end());
    uniq_ptr_.assign(uniq_.size(), nullptr);

    const uint32_t E = entry_floats_;
    uint32_t n_over = 0, n_miss = 0;
    // miss list reuses cand_ptr_ storage temporarily via a local small vector
    int32_t  miss_id[1u + kLiteTreeMaxDepth * kLiteTreeMaxK];
    float*   miss_dst[1u + kLiteTreeMaxDepth * kLiteTreeMaxK];
    for (size_t i = 0; i < uniq_.size(); ++i) {
        const int32_t id = uniq_[i];
        float* dst = nullptr;
        if (cache_cap_ > 0u) {
            const uint32_t sl = cache_slot(id, cache_cap_);
            if (cache_tag_[sl] == id) {
                cache_epoch_[sl] = epoch_;
                uniq_ptr_[i] = cache_.data() + size_t(sl) * E;
                ++hits_;
                continue;
            }
            if (cache_epoch_[sl] != epoch_) {
                cache_tag_[sl] = id;
                cache_epoch_[sl] = epoch_;
                dst = cache_.data() + size_t(sl) * E;
            }
        }
        if (dst == nullptr) dst = overflow_.data() + size_t(n_over++) * E;
        uniq_ptr_[i] = dst;
        miss_id[n_miss] = id;
        miss_dst[n_miss] = dst;
        ++n_miss;
    }
    misses_ += n_miss;

    if (n_miss > 0u) {
        for (uint32_t m = 0; m < n_miss; ++m) {
            // miss ids are unique valid ids (root checked above, candidates filtered to [0, vocab)).
            const uint16_t* row = nullptr;
            if (fitq_embed) {
                fitq_int8row_row(in.embed_u8, in.embed_scale_f16, uint32_t(miss_id[m]), d, ebuf_.data());
                row = ebuf_.data();
            } else {
                row = in.embed + size_t(miss_id[m]) * d;
            }
            rms_bf16_row(row, d, c.rms_eps, xbuf_.data() + size_t(m) * d);
        }
        const uint32_t O = 2u * r + 1u;
        gemm_nt(xbuf_.data(), n_miss, Wtok_.data(), O, d, ybuf_.data());
        for (uint32_t m = 0; m < n_miss; ++m) {
            const float* y = ybuf_.data() + size_t(m) * O;
            float* e = miss_dst[m];
            std::memcpy(e, y, size_t(2u * r + 1u) * sizeof(float));  // uu (pre-LN) | vv | sig
            float sig = e[2u * r];
            layernorm(e, r, w_.ln_u_w.data(), w_.ln_u_b.data(), c.ln_eps);
            for (uint32_t j = 0; j < r; ++j) e[2u * r + j] = dot_f32(w_.M.data() + size_t(j) * r, e, r);
            e[3u * r] = sig;
        }
    }
    root_ptr_ = token_entry(in.root_tok);
    cand_ptr_.assign(size_t(D_) * K, nullptr);
    for (uint32_t dd = 0; dd < D_; ++dd) {
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t id = in.cand_ids[size_t(dd) * in.cand_stride + k];
            if (id >= 0 && uint32_t(id) < in.vocab) cand_ptr_[size_t(dd) * K + k] = token_entry(id);
        }
    }

    // ---- per-depth hidden projections ----
    const float isr = 1.0f / std::sqrt(float(r));
    hh_g_.assign(size_t(D_) * r, 0.0f);
    hh_gh_.assign(size_t(D_) * r, 0.0f);
    base1_.assign(size_t(D_) * H1, 0.0f);
    child_base_.assign(size_t(D_) * K, kNegInf);
    cross_.assign(D_, 0.0f);
    rows_.assign(size_t(D_) * S * (K + 1u), 0.0f);
    row_done_.assign(size_t(D_) * S, 0u);
    if (D_ == 0u) return Status::Ok();

    for (uint32_t dd = 0; dd < D_; ++dd) {
        rms_bf16_row(in.hidden + size_t(dd) * hs, d, c.rms_eps, xbuf_.data() + size_t(dd) * d);
    }
    const uint32_t Od = r + c.m_h;
    gemm_nt(xbuf_.data(), D_, Wdep_.data(), Od, d, ybuf_.data());

    const uint32_t off_none = 2u * K, off_dep = off_none + 1u, off_mm = c.in_feat() - c.m_h;
    for (uint32_t dd = 0; dd < D_; ++dd) {
        float* y = ybuf_.data() + size_t(dd) * Od;
        layernorm(y, r, w_.ln_h_w.data(), w_.ln_h_b.data(), c.ln_eps);
        float* hg = hh_g_.data() + size_t(dd) * r;
        float* hgh = hh_gh_.data() + size_t(dd) * r;
        for (uint32_t j = 0; j < r; ++j) {
            hg[j] = w_.g[j] * y[j];
            hgh[j] = w_.gh[j] * y[j];
        }
        const float* mm = y + r;
        const float* lp = in.cand_lp + size_t(dd) * in.cand_stride;
        const float* lpp = (dd > 0u) ? in.cand_lp + size_t(dd - 1u) * in.cand_stride : nullptr;
        const float none = lpf(in.none_lp[dd]);
        const float none_p = (dd > 0u) ? lpf(in.none_lp[dd - 1u]) : 0.0f;

        float* b1 = base1_.data() + size_t(dd) * H1;
        std::memcpy(b1, w_.mlp1_b.data(), size_t(H1) * sizeof(float));
        for (uint32_t k = 0; k < K; ++k) axpy_f32(b1, W1T_.data() + size_t(k) * H1, lpf(lp[k]), H1);
        if (lpp != nullptr) {
            for (uint32_t k = 0; k < K; ++k) axpy_f32(b1, W1T_.data() + size_t(K + k) * H1, lpf(lpp[k]), H1);
        }
        axpy_f32(b1, W1T_.data() + size_t(off_none) * H1, none, H1);
        axpy_f32(b1, W1T_.data() + size_t(off_dep + dd) * H1, 1.0f, H1);
        for (uint32_t j = 0; j < c.m_h; ++j) axpy_f32(b1, W1T_.data() + size_t(off_mm + j) * H1, mm[j], H1);

        float cr = 0.0f;
        for (uint32_t k = 0; k < K; ++k) cr += w_.cross[k] * lpf(lp[k]);
        cr += w_.cross[K] * none;
        if (lpp != nullptr) {
            for (uint32_t k = 0; k < K; ++k) cr += w_.cross[S + k] * lpf(lpp[k]);
        }
        cr += w_.cross[S + K] * none_p;
        cross_[dd] = cr;

        const float a = a_[dd];
        for (uint32_t k = 0; k < K; ++k) {
            const float* ce = cand_ptr_[size_t(dd) * K + k];
            if (ce == nullptr || !(lp[k] > kNegInf)) continue;
            child_base_[size_t(dd) * K + k] = a * lp[k] + ce[3u * r] + isr * dot_f32(hg, ce, r);
        }
    }
    return Status::Ok();
}

void Qwen4LiteTreeScorer::compute_row(uint32_t d, uint32_t s, float* out) {
    const LiteTreeConfig& c = cfg_;
    const uint32_t K = c.K, r = c.r, S = c.slots(), H1 = c.mlp_hid;
    const bool cand_parent = (d > 0u && s < K);
    const int32_t ptok = cand_parent ? in_.cand_ids[size_t(d - 1u) * in_.cand_stride + s] : in_.root_tok;
    const float* pe = cand_parent ? cand_ptr_[size_t(d - 1u) * K + s] : root_ptr_;
    if (pe == nullptr) {
        for (uint32_t k = 0; k < K; ++k) out[k] = kNegInf;
        out[K] = 0.0f;
        return;
    }
    const float isr = 1.0f / std::sqrt(float(r));
    const float plp = cand_parent ? lpf(in_.cand_lp[size_t(d - 1u) * in_.cand_stride + s]) : 0.0f;
    const uint32_t off_slot = 2u * K + 1u + c.max_depth, off_plp = off_slot + S, off_eqv = off_plp + 1u;
    const int32_t* row_ids = in_.cand_ids + size_t(d) * in_.cand_stride;

    float* h = hbuf_.data();
    std::memcpy(h, base1_.data() + size_t(d) * H1, size_t(H1) * sizeof(float));
    axpy_f32(h, W1T_.data() + size_t(off_slot + s) * H1, 1.0f, H1);
    axpy_f32(h, W1T_.data() + size_t(off_plp) * H1, plp, H1);
    for (uint32_t k = 0; k < K; ++k) {
        if (row_ids[k] == ptok) axpy_f32(h, W1T_.data() + size_t(off_eqv + k) * H1, 1.0f, H1);
    }
    if (s == K) axpy_f32(h, W1T_.data() + size_t(off_eqv + K) * H1, 1.0f, H1);
    for (uint32_t j = 0; j < H1; ++j) h[j] = h[j] / (1.0f + std::exp(-h[j]));

    float o[kLiteTreeMaxK + 2u];
    for (uint32_t j = 0; j < K + 2u; ++j) o[j] = w_.mlp2_b[j] + dot_f32(w_.mlp2_w.data() + size_t(j) * H1, h, H1);

    const float ctx = isr * dot_f32(hh_gh_.data() + size_t(d) * r, pe + r, r) + o[K + 1u] * cross_[d];
    const float* Trow = w_.T.data() + (size_t(d) * S + s) * K;
    float z[kLiteTreeMaxK + 1u];
    float mx = kNegInf;
    for (uint32_t k = 0; k < K; ++k) {
        const float cb = child_base_[size_t(d) * K + k];
        if (!(cb > kNegInf)) {
            z[k] = kNegInf;
            continue;
        }
        const float* ce = cand_ptr_[size_t(d) * K + k];
        float v = cb + Trow[k] + isr * dot_f32(pe + r, ce + 2u * r, r) + o[k] + ctx;
        if (row_ids[k] == ptok) v += w_.eq[d];
        z[k] = v;
        mx = std::max(mx, v);
    }
    z[K] = w_.bn[d] + a_[d] * lpf(in_.none_lp[d]) + o[K];
    mx = std::max(mx, z[K]);
    float sum = 0.0f;
    for (uint32_t k = 0; k <= K; ++k) sum += (z[k] > kNegInf) ? std::exp(z[k] - mx) : 0.0f;
    const float lse = mx + std::log(sum);
    for (uint32_t k = 0; k <= K; ++k) out[k] = (z[k] > kNegInf) ? (z[k] - lse) : kNegInf;
}

const float* Qwen4LiteTreeScorer::scores_row(uint32_t d, uint32_t s) {
    const uint32_t S = cfg_.slots();
    if (d >= D_ || s >= S) return nullptr;
    float* row = rows_.data() + (size_t(d) * S + s) * (cfg_.K + 1u);
    uint8_t& done = row_done_[size_t(d) * S + s];
    if (!done) {
        compute_row(d, s, row);
        done = 1u;
    }
    return row;
}

const float* Qwen4LiteTreeScorer::row_thunk(void* ctx, uint32_t d, uint32_t s) {
    return static_cast<Qwen4LiteTreeScorer*>(ctx)->scores_row(d, s);
}

Status Qwen4LiteTreeScorer::score_all(float* scores, float* none_scores) {
    if (scores == nullptr) return lt_bad("null scores");
    const uint32_t K = cfg_.K, S = cfg_.slots();
    for (uint32_t d = 0; d < D_; ++d) {
        for (uint32_t s = 0; s < S; ++s) {
            const float* row = scores_row(d, s);
            std::memcpy(scores + (size_t(d) * S + s) * K, row, size_t(K) * sizeof(float));
            if (none_scores != nullptr) none_scores[size_t(d) * S + s] = row[K];
        }
    }
    return Status::Ok();
}

Status Qwen4LiteTreeScorer::build_plan(const LiteTreePlanPolicy& policy, LiteTreePlanResult* out) {
    return qwen4_litetree_build_plan(in_.root_tok, in_.cand_ids, in_.cand_stride, D_, cfg_.K, &row_thunk, this,
                                     policy, out);
}

Status Qwen4LiteTreeScorer::fill_draft_q(const LiteTreePlanResult& res, LiteTreeDraftQStore* store,
                                         DraftQ q_nodes[kMaxTreeRows]) {
    return qwen4_litetree_fill_draft_q(res, in_.cand_ids, in_.cand_stride, D_, cfg_.K, &row_thunk, this, store,
                                       q_nodes);
}

} // namespace dynamo::qwen4

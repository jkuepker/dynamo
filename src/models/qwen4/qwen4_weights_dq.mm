// src/models/qwen4/qwen4_weights_dq.mm — Qwen4 DynamoQ (P6 Phase C, spec §3.1-§3.5) weight resolution.
//
// Bundle: `.dynamo` v2, weight_tier = WeightTier::DynamoQ (2), header flag kQw4FlagDynamoQ (written by
// tools/packers/qwen4/dynamoq/pack_dynamoq.py). Every DynamoQ tensor carries a DynamoQMeta overlay in reserved[40]
// (validated with validate_dynamoq_meta before anything is resolved).
//
// Residency model:
//   * Every WIRED tensor (BF16 floor, WHT-INT8/4/2 data + group-scale aux, routed experts included) is read in place:
//     page-aligned islands of the wired slab (split so no island exceeds maxBufferLength) are wrapped with
//     wrap_mmap_readonly and spread round-robin over <= kWeightShardCount (20) residency shards. Routed DynamoQ
//     experts are NOT restacked: a per-layer DqExpertRef table (device addresses into the spans) indexes them.
//   * An FP8 `mtp.*` sidecar copied verbatim by the packer (FP8_Block128 experts) is restacked exactly like the FP8
//     loader does (one wired alloc_shared buffer), so the MTP layer runs on the FP8 MoE kernels.
//   * The PLE table is one UNWIRED `DynamoQ_Row_Int4` tensor read ONLY through its host pointer by the CPU gather
//     (dq_ple_row_bf16); it is never wrapped and contributes 0 B to any MTLResidencySet.

#include "qwen4_weights.hpp"

#include "qwen4_constants.hpp"
#include "qwen4_tensor_names.hpp"
#include "qwen4_weights_impl.hpp"

#include "format/bundle_mmap.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dynamo::qwen4 {

using wdetail::align_down;
using wdetail::align_up;
using wdetail::is_expert_tensor;
using wdetail::kIslandMergeGap;
using wdetail::kPage;
using wdetail::werr;

namespace {

constexpr uint16_t kQkInt8        = static_cast<uint16_t>(QuantKind::DynamoQ_WHT_Int8);
constexpr uint16_t kQkInt2        = static_cast<uint16_t>(QuantKind::DynamoQ_WHT_Int2);
constexpr uint16_t kQkRow4        = static_cast<uint16_t>(QuantKind::DynamoQ_Row_Int4);
constexpr uint16_t kQkFitqInt8Row = static_cast<uint16_t>(QuantKind::Fitq_Int8Row);

bool is_dq_wht(uint16_t qk) { return qk >= kQkInt8 && qk <= kQkInt2; }

uint32_t bucket_mask_of(uint32_t bits) {
    return bits == 8u ? kDqBucketMaskI8 : (bits == 4u ? kDqBucketMaskI4 : (bits == 2u ? kDqBucketMaskI2 : 0u));
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// RNE FP32 -> BF16 (NaN quieted) — the host twin of dq_f2bf / qw4_f2bf.
uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

} // namespace

void Qwen4Weights::dq_ple_row_bf16(uint64_t row, uint16_t* out) const noexcept {
    const DqPleTable& T = dq_ple;
    if (!T.valid() || row >= T.rows) {
        std::memset(out, 0, size_t(T.head_dim) * 2u);
        return;
    }
    const uint16_t sraw = T.scales_f16[row];
    const float s = T.scale_bf16 ? bf16_bits_to_f32(sraw) : fitq_f16_to_f32(sraw);
    if (T.int8_row) {
        const uint8_t* src = T.i4_data + row * T.head_dim;
        for (uint32_t d = 0; d < T.head_dim; ++d) {
            const int q = int(src[d]) - 128;
            out[d] = f32_to_bf16_bits(float(q) * s);  // exact product (8 x 11 significant bits), one RNE
        }
        return;
    }
    const uint8_t* src = T.i4_data + row * (T.head_dim / 2u);
    for (uint32_t d = 0; d < T.head_dim; ++d) {
        const int q = int(((uint32_t(src[d >> 1]) >> (4u * (d & 1u))) & 0xFu) ^ 0x8u) - 8;
        out[d] = f32_to_bf16_bits(float(q) * s);  // exact product (4 x 11 significant bits), one RNE
    }
}

Status Qwen4Weights::load_dynamoq(MetalDevice& device, const Qwen4Config& c, const WeightLoadOptions& opts,
                                  std::unique_ptr<Qwen4Weights> w, std::unique_ptr<Qwen4Weights>* out) {
    Impl& I = *w->impl_;
    w->dynamoq = true;
    const std::vector<TensorEntry>& tensors = I.bundle->tensors();
    const uint32_t ntens = static_cast<uint32_t>(tensors.size());
    const auto* wbase = static_cast<const uint8_t*>(I.bundle->wired_data_ptr());
    const uint64_t wlen = I.bundle->wired_mapped_bytes();
    if (wbase == nullptr || wlen == 0) return werr("empty wired slab");
    const bool want_mtp = opts.load_mtp && c.mtp_included && c.mtp_layers == 1;

    // ---- 0. every DynamoQ overlay is validated before anything is resolved ------------------------------------
    for (const TensorEntry& e : tensors) {
        const uint16_t qk = e.desc.quant_kind;
        if (qk < kQkInt8 || qk > kQkRow4) continue;
        const Status st = validate_dynamoq_meta(e.desc, ntens);
        if (!st.ok()) return werr(std::string(e.desc.name) + ": invalid DynamoQMeta: " + st.message);
        ++w->dq_tensors;
    }
    if (w->dq_tensors == 0) return werr("DynamoQ bundle carries no DynamoQ tensor");

    // ---- 1. wired byte ranges -> islands (<= maxBufferLength) -> wrapped spans ---------------------------------
    struct Range { uint64_t lo, hi; };
    auto is_fp8_expert = [](const TensorEntry& e, const std::string& name) {
        return is_expert_tensor(name) && e.desc.quant_kind == static_cast<uint16_t>(QuantKind::FP8_Block128);
    };
    auto skip_span = [&](const TensorEntry& e, const std::string& name) {
        const bool is_mtp = (e.desc.tensor_flags & kTensorMtpModule) != 0;
        return e.unwired || (!want_mtp && is_mtp) || is_fp8_expert(e, name);  // FP8 sidecar experts are restacked
    };
    auto rel = [&](const void* p) { return static_cast<uint64_t>(static_cast<const uint8_t*>(p) - wbase); };
    std::vector<Range> ranges;
    for (const TensorEntry& e : tensors) {
        const std::string name(e.desc.name);
        if (skip_span(e, name) || e.data.host_ptr == nullptr || e.desc.byte_length == 0) continue;
        const uint64_t off = rel(e.data.host_ptr);
        ranges.push_back({off, off + e.desc.byte_length});
        if (e.desc.aux_bytes > 0 && e.aux.host_ptr != nullptr) {
            const uint64_t ao = rel(e.aux.host_ptr);
            ranges.push_back({ao, ao + e.desc.aux_bytes});
        }
    }
    if (ranges.empty()) return werr("no wired tensors");
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.lo < b.lo; });
    const uint64_t max_len = device.caps().max_buffer_length;
    const uint64_t slab_end = align_up(wlen, kPage);
    std::vector<Range> islands;
    for (const Range& r : ranges) {
        const uint64_t lo = align_down(r.lo, kPage), hi = std::min(align_up(r.hi, kPage), slab_end);
        if (max_len != 0 && hi - lo > max_len) return werr("a wired tensor exceeds maxBufferLength");
        if (!islands.empty() && lo <= islands.back().hi + kIslandMergeGap &&
            (max_len == 0 || std::max(islands.back().hi, hi) - islands.back().lo <= max_len)) {
            islands.back().hi = std::max(islands.back().hi, hi);
        } else {
            islands.push_back({lo, hi});
        }
    }
    for (const Range& isl : islands) {
        MetalBuffer buf;
        QW4W_TRY(device.wrap_mmap_readonly(const_cast<uint8_t*>(wbase + isl.lo), isl.hi - isl.lo, &buf));
        I.spans.push_back(buf);
        I.span_start.push_back(isl.lo);
        I.track(buf);
    }
    // The island holding [off, off + len): the last span starting at or below off (or the one before it when two
    // islands split at a shared page).
    auto find_span = [&](uint64_t off, uint64_t len, BufferView* v) -> bool {
        auto it = std::upper_bound(I.span_start.begin(), I.span_start.end(), off);
        if (it == I.span_start.begin()) return false;
        size_t si = static_cast<size_t>(it - I.span_start.begin()) - 1u;
        for (int tries = 0; tries < 2; ++tries, --si) {
            const uint64_t r = off - I.span_start[si];
            if (r + len <= I.spans[si].size) {
                *v = I.spans[si].view(r, len);
                return true;
            }
            if (si == 0) break;
        }
        return false;
    };
    std::unordered_map<std::string, BufferView> aux_views;
    for (const TensorEntry& e : tensors) {
        const std::string name(e.desc.name);
        if (skip_span(e, name) || e.data.host_ptr == nullptr || e.desc.byte_length == 0) continue;
        BufferView v;
        if (!find_span(rel(e.data.host_ptr), e.desc.byte_length, &v)) return werr("tensor " + name + " not covered by a span");
        I.views.emplace(name, v);
        if (e.desc.aux_bytes > 0 && e.aux.host_ptr != nullptr) {
            BufferView a;
            if (!find_span(rel(e.aux.host_ptr), e.desc.aux_bytes, &a)) return werr("aux of " + name + " not covered by a span");
            aux_views.emplace(name, a);
        }
    }

    // ---- 2. DynamoQ projection resolution ----------------------------------------------------------------------
    // A WHT-INT8/4/2 tensor [n, k] -> DqLin; anything else -> the BF16 view (`bf` == nullptr: DynamoQ required).
    auto resolve_dq = [&](const TensorEntry& e, const std::string& name, uint64_t n, uint64_t k, DqLin* q) -> Status {
        const DynamoTensorDesc& d = e.desc;
        const DynamoQMeta m = dynamoq_meta(d);
        const uint32_t bits = m.bits;
        const uint16_t want_qk = bits == 8 ? kQkInt8 : (bits == 4 ? kQkInt8 + 1u : (bits == 2 ? kQkInt2 : 0u));
        const uint16_t want_dt = static_cast<uint16_t>(bits == 8 ? DType::I8 : (bits == 4 ? DType::I4_PACKED : DType::I2_PACKED));
        const uint32_t G = d.group_size;
        if (d.quant_kind != want_qk || d.dtype != want_dt) return werr(name + ": DynamoQ bits / quant_kind / dtype mismatch");
        if (d.ndim != 2 || d.shape[0] != n || d.shape[1] != k) {
            return werr(name + ": DynamoQ shape != [" + std::to_string(n) + ", " + std::to_string(k) + "]");
        }
        if ((G != 64u && G != 128u) || (k % G) != 0 || d.byte_length != n * k * bits / 8u ||
            d.aux_bytes != n * (k / G) * 2u) {
            return werr(name + ": DynamoQ group size / payload / scale bytes mismatch");
        }
        if ((d.layout_flags & kLayoutNaxNativePacked) == 0 || m.pack_order != 0 || m.rot_out_log2 != 0) {
            return werr(name + ": DynamoQ layout must be kLayoutNaxNativePacked LSB-first without output rotation");
        }
        if (m.scale_dtype != static_cast<uint8_t>(DType::F16) && m.scale_dtype != static_cast<uint8_t>(DType::BF16)) {
            return werr(name + ": DynamoQ scale dtype must be F16 or BF16");
        }
        const uint32_t rot = m.rot_in_log2 == 7 ? 128u : (m.rot_in_log2 == 8 ? 256u : 0u);
        if (rot == 0 || (k % rot) != 0) return werr(name + ": DynamoQ input rotation must be WHT-128 / WHT-256 over K");
        if (m.sign_mode == 1) {
            return Status::Err(ErrorCode::Unsupported, "qwen4 weights: " + name + ": SIGN_BITS sign tensors unsupported");
        }
        if (m.sign_mode != 0 && m.sign_mode != 2) return werr(name + ": bad DynamoQ sign_mode");
        auto dv = I.views.find(name);
        auto av = aux_views.find(name);
        if (dv == I.views.end() || av == aux_views.end()) return werr(name + ": DynamoQ tensor not wired");
        DqLin r;
        r.w.q = dv->second;
        r.w.scales = av->second;
        r.w.n = static_cast<uint32_t>(n);
        r.w.k = static_cast<uint32_t>(k);
        r.w.bits = bits;
        r.w.group_size = G;
        r.w.scale_bf16 = m.scale_dtype == static_cast<uint8_t>(DType::BF16);
        r.sign_mode = m.sign_mode;
        r.sign_seed = m.sign_seed;
        r.rot = rot;
        r.act_group_id = m.act_group_id;
        *q = r;
        return Status::Ok();
    };
    auto dq_lin = [&](const std::string& name, uint64_t n, uint64_t k, DqLin* q, BufferView* bf) -> Status {
        const TensorEntry* e = I.bundle->find_tensor(name);
        if (e == nullptr) return werr("missing tensor " + name);
        if (!is_dq_wht(e->desc.quant_kind)) {
            if (bf == nullptr) return werr(name + ": expected a DynamoQ WHT tensor");
            return I.bf16(name, n * k, bf);
        }
        return resolve_dq(*e, name, n, k, q);
    };
    auto same_rot = [](const DqLin& a, const DqLin& b) {
        return a.sign_mode == b.sign_mode && a.sign_seed == b.sign_seed && a.rot == b.rot && a.w.k == b.w.k;
    };

    const uint64_t D = c.hidden, V = c.vocab, E = c.num_experts, Iff = c.moe_inter, Is = c.shared_inter;

    // Routed experts of one MoE block: DynamoQ (ref table) or FP8_Block128 (restacked, FP8 MTP sidecar).
    auto load_experts = [&](const std::string& mp, MoeWeights& M, bool is_mtp) -> Status {
        const std::string e0 = mp + "experts.0.gate_proj.weight";
        const TensorEntry* t0 = I.bundle->find_tensor(e0);
        if (t0 == nullptr) return werr("missing expert tensor " + e0);
        if (t0->desc.quant_kind == static_cast<uint16_t>(QuantKind::FP8_Block128)) {
            // Verbatim FP8 module: restack [E, I, D] (+ F32 scale blocks) like the FP8 loader. The FP8 MoE path
            // (qw4_moe_* / NAX FP8) runs the whole block, so its shared expert must be BF16 too.
            if (M.dq_sh_gate.valid() || M.dq_sh_up.valid() || M.dq_sh_down.valid()) {
                return werr(mp + "FP8_Block128 routed experts with a DynamoQ shared expert are unsupported");
            }
            const uint64_t eg = Iff * D, es = (Iff / 128u) * (D / 128u) * 4u;
            const uint64_t off_up = align_up(E * eg, kPage), off_down = off_up + align_up(E * eg, kPage);
            const uint64_t off_sg = off_down + align_up(E * eg, kPage), off_su = off_sg + align_up(E * es, kPage);
            const uint64_t off_sd = off_su + align_up(E * es, kPage), bytes = off_sd + align_up(E * es, kPage);
            MetalBuffer buf;
            QW4W_TRY(device.alloc_shared(bytes, kPage, &buf));
            if (buf.host_ptr == nullptr) return werr("expert buffer has no host pointer");
            auto* dst = static_cast<uint8_t*>(buf.host_ptr);
            struct ProjDesc { const char* name; uint64_t woff, soff, n, k; };
            const ProjDesc projs[3] = {{"gate_proj", 0, off_sg, Iff, D},
                                       {"up_proj", off_up, off_su, Iff, D},
                                       {"down_proj", off_down, off_sd, D, Iff}};
            for (uint64_t e = 0; e < E; ++e) {
                for (const ProjDesc& pd : projs) {
                    const std::string nm = mp + "experts." + std::to_string(e) + "." + pd.name + ".weight";
                    const TensorEntry* te = I.bundle->find_tensor(nm);
                    if (te == nullptr) return werr("missing expert tensor " + nm);
                    if (te->desc.dtype != static_cast<uint16_t>(DType::FP8_E4M3) ||
                        te->desc.quant_kind != static_cast<uint16_t>(QuantKind::FP8_Block128) ||
                        te->desc.group_size != 128 || te->desc.shape[0] != pd.n || te->desc.shape[1] != pd.k ||
                        te->desc.byte_length != pd.n * pd.k || te->desc.aux_bytes != es || te->aux.host_ptr == nullptr ||
                        te->data.host_ptr == nullptr) {
                        return werr(nm + ": expected FP8_Block128 with an F32 weight_scale_inv aux");
                    }
                    std::memcpy(dst + pd.woff + e * eg, te->data.host_ptr, eg);
                    std::memcpy(dst + pd.soff + e * es, te->aux.host_ptr, es);
                }
            }
            MoeExpertWeights& ew = M.experts;
            ew.w_gate = buf.view(0, E * eg);
            ew.w_up = buf.view(off_up, E * eg);
            ew.w_down = buf.view(off_down, E * eg);
            ew.s_gate = buf.view(off_sg, E * es);
            ew.s_up = buf.view(off_su, E * es);
            ew.s_down = buf.view(off_sd, E * es);
            ew.n_experts = c.num_experts;
            ew.d_model = c.hidden;
            ew.d_ff = c.moe_inter;
            I.experts.push_back(buf);
            I.track(buf);
            if (is_mtp) w->mtp_fp8_experts = true;
            return Status::Ok();
        }
        DqMoeWeights& X = M.dq_experts;
        X.gate.assign(E, {});
        X.up.assign(E, {});
        X.down.assign(E, {});
        X.host_refs.assign(E, {});
        X.uniform_group128 = true;
        for (uint64_t e = 0; e < E; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            QW4W_TRY(dq_lin(ep + "gate_proj.weight", Iff, D, &X.gate[e], nullptr));
            QW4W_TRY(dq_lin(ep + "up_proj.weight", Iff, D, &X.up[e], nullptr));
            QW4W_TRY(dq_lin(ep + "down_proj.weight", D, Iff, &X.down[e], nullptr));
            const DqLin &g = X.gate[e], &u = X.up[e], &dn = X.down[e];
            if (g.w.bits != u.w.bits || g.w.group_size != u.w.group_size || g.w.scale_bf16 != u.w.scale_bf16) {
                return werr(ep + "gate_proj / up_proj must share bits, group size and scale dtype");
            }
            if (g.rot != 128u || dn.rot != 128u) return werr(ep + "routed experts must use the WHT-128 input rotation");
            if (!same_rot(g, u) || !same_rot(g, X.gate[0])) return werr(ep + "gate/up σ_gu differs within the layer");
            if (!same_rot(dn, X.down[0])) return werr(ep + "down σ_dn differs within the layer");
            if (g.w.group_size != 128u || dn.w.group_size != 128u) X.uniform_group128 = false;
            X.bits_mask_gu |= bucket_mask_of(g.w.bits);
            X.bits_mask_dn |= bucket_mask_of(dn.w.bits);
            X.bits_mask = X.bits_mask_gu | X.bits_mask_dn;
            DqExpertRef r{};
            r.gate_q = g.w.q.gpu_addr;
            r.up_q = u.w.q.gpu_addr;
            r.down_q = dn.w.q.gpu_addr;
            r.gate_s = g.w.scales.gpu_addr;
            r.up_s = u.w.scales.gpu_addr;
            r.down_s = dn.w.scales.gpu_addr;
            r.bits_gu = g.w.bits;
            r.bits_dn = dn.w.bits;
            r.group_gu = g.w.group_size;
            r.group_dn = dn.w.group_size;
            r.scale_flags = (g.w.scale_bf16 ? QW4_DQ_SCALE_GU_BF16 : 0u) | (dn.w.scale_bf16 ? QW4_DQ_SCALE_DN_BF16 : 0u);
            if (r.gate_q == 0 || r.up_q == 0 || r.down_q == 0 || r.gate_s == 0 || r.up_s == 0 || r.down_s == 0) {
                return werr(ep + "expert view without a GPU address");
            }
            X.host_refs[e] = r;
        }
        X.sign_mode_gu = X.gate[0].sign_mode;
        X.sign_seed_gu = X.gate[0].sign_seed;
        X.sign_mode_dn = X.down[0].sign_mode;
        X.sign_seed_dn = X.down[0].sign_seed;
        X.act_group_id_gu = X.gate[0].act_group_id;
        X.act_group_id_dn = X.down[0].act_group_id;
        // One σ_gu rotation per row feeds the shared AND the routed gate/up (spec §3.2: act group "moe_in").
        for (const DqLin* s : {&M.dq_sh_gate, &M.dq_sh_up}) {
            if (s->valid() && (!same_rot(*s, X.gate[0]) || s->act_group_id != X.act_group_id_gu)) {
                return werr(mp + "shared expert gate/up rotation differs from the routed σ_gu");
            }
        }
        MetalBuffer tb;
        const uint64_t tbytes = E * sizeof(DqExpertRef);
        QW4W_TRY(device.alloc_shared(align_up(tbytes, 256u), 256u, &tb));
        if (tb.host_ptr == nullptr) return werr("expert ref table has no host pointer");
        std::memcpy(tb.host_ptr, X.host_refs.data(), tbytes);
        X.refs = tb.view(0, tbytes);
        X.present = true;
        I.experts.push_back(tb);
        I.track(tb);
        ++w->dq_moe_layers;
        return Status::Ok();
    };

    // Dense per-layer tensors (+ routed experts). `lp` = layer prefix ("model.language_model.layers.{l}." | "mtp.layers.0.").
    auto load_layer = [&](const std::string& lp, bool full, uint32_t sub, LayerWeights* Lp, bool is_mtp) -> Status {
        LayerWeights& L = *Lp;
        L.full = full;
        L.sub = sub;
        QW4W_TRY(I.hc(lp + "attn_hyper_connection.", c, true, &L.attn_hc));
        QW4W_TRY(I.hc(lp + "mlp_hyper_connection.", c, true, &L.mlp_hc));
        if (L.full) {
            const std::string p = lp + "self_attn.";
            const uint64_t hd = c.head_dim, Hq = c.num_heads, Hk = c.num_kv_heads;
            QW4W_TRY(dq_lin(p + "q_proj.weight", 2u * Hq * hd, D, &L.attn.dq_q, &L.attn.q));
            QW4W_TRY(I.bf16(p + "k_proj.weight", Hk * hd * D, &L.attn.k));
            QW4W_TRY(I.bf16(p + "v_proj.weight", Hk * hd * D, &L.attn.v));
            QW4W_TRY(dq_lin(p + "o_proj.weight", D, Hq * hd, &L.attn.dq_o, &L.attn.o));
            QW4W_TRY(I.bf16(p + "q_norm.weight", hd, &L.attn.q_norm));
            QW4W_TRY(I.bf16(p + "k_norm.weight", hd, &L.attn.k_norm));
            QW4W_TRY(I.bf16(p + "indexer.index_qk_proj.weight", uint64_t(c.idx_heads + 1u) * c.idx_head_dim * D,
                            &L.attn.idx_qk));
            QW4W_TRY(I.bf16(p + "indexer.q_layernorm.weight", c.idx_head_dim, &L.attn.idx_q_norm));
            QW4W_TRY(I.bf16(p + "indexer.k_layernorm.weight", c.idx_head_dim, &L.attn.idx_k_norm));
        } else {
            const std::string p = lp + "linear_attn.";
            const uint64_t C = c.gdn_conv_dim(), Hv = c.lin_v_heads;
            QW4W_TRY(dq_lin(p + "in_proj_qkv.weight", C, D, &L.gdn.dq_qkv, &L.gdn.qkv));
            QW4W_TRY(dq_lin(p + "in_proj_z.weight", Hv * 128u, D, &L.gdn.dq_z, &L.gdn.z));
            QW4W_TRY(I.bf16(p + "in_proj_b.weight", Hv * D, &L.gdn.b));
            QW4W_TRY(I.bf16(p + "in_proj_a.weight", Hv * D, &L.gdn.a));
            QW4W_TRY(I.bf16(p + "conv1d.weight", C * 4u, &L.gdn.conv));
            QW4W_TRY(I.bf16(p + "A_log", Hv, &L.gdn.a_log));
            QW4W_TRY(I.bf16(p + "dt_bias", Hv, &L.gdn.dt_bias));
            QW4W_TRY(I.bf16(p + "norm.weight", 128u, &L.gdn.norm));
            QW4W_TRY(dq_lin(p + "out_proj.weight", D, Hv * 128u, &L.gdn.dq_out, &L.gdn.out));
            if (L.gdn.dq_qkv.valid() && L.gdn.dq_z.valid() && L.gdn.dq_qkv.act_group_id == L.gdn.dq_z.act_group_id &&
                !same_rot(L.gdn.dq_qkv, L.gdn.dq_z)) {
                return werr(p + "in_proj_qkv / in_proj_z share an act group but not its rotation");
            }
        }
        const std::string mp = lp + "mlp.";
        QW4W_TRY(I.bf16(mp + "gate.weight", E * D, &L.moe.router));
        QW4W_TRY(dq_lin(mp + "shared_expert.gate_proj.weight", Is, D, &L.moe.dq_sh_gate, &L.moe.sh_gate));
        QW4W_TRY(dq_lin(mp + "shared_expert.up_proj.weight", Is, D, &L.moe.dq_sh_up, &L.moe.sh_up));
        QW4W_TRY(dq_lin(mp + "shared_expert.down_proj.weight", D, Is, &L.moe.dq_sh_down, &L.moe.sh_down));
        QW4W_TRY(I.bf16(mp + "shared_expert_gate.weight", D, &L.moe.sh_gate_scalar));
        return load_experts(mp, L.moe, is_mtp);
    };

    // ---- 3. trunk + MTP ----------------------------------------------------------------------------------------
    QW4W_TRY(I.bf16(names::kEmbed, V * D, &w->embed));  // BF16 row gather (hard floor)
    QW4W_TRY(dq_lin(names::kLmHead, V, D, &w->dq_lm_head, &w->lm_head));
    QW4W_TRY(I.hc(names::kMixer, c, /*inject=*/false, &w->mixer));
    w->layers.resize(c.num_layers);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        QW4W_TRY(load_layer(names::layer(l), c.is_full[l] != 0, c.sub_index[l], &w->layers[l], false));
    }
    if (want_mtp) {
        MtpWeights& M = w->mtp;
        const std::string mp = names::kMtpPrefix;
        const uint64_t W = c.hc_width();
        QW4W_TRY(I.bf16(mp + "pre_fc_norm_embedding.weight", D, &M.pre_fc_norm_embedding));
        QW4W_TRY(I.bf16(mp + "fc_embedding.weight", D * D, &M.fc_embedding));
        QW4W_TRY(I.bf16(mp + "pre_fc_norm_hidden.weight", W, &M.pre_fc_norm_hidden));
        QW4W_TRY(I.bf16(mp + "fc_hidden.weight", D * D, &M.fc_hidden));
        QW4W_TRY(I.hc(mp + "hyper_connection_mixer.", c, /*inject=*/false, &M.mixer));
        QW4W_TRY(load_layer(mp + "layers.0.", /*full=*/true, c.num_full(), &M.layer, true));
        M.present = true;
    }

    // ---- 4. PLE (BF16 dense tensors wired; the Row_Int4 table host-only) ---------------------------------------
    if (c.ple.present) {
        PleWeights& P = w->ple;
        const uint64_t W = c.hc_width();
        const std::string pp = names::ple(c.ple.layer);
        QW4W_TRY(I.bf16(pp + names::kPleKey, W * c.ple.embed_dim, &P.key));
        QW4W_TRY(I.bf16(pp + names::kPleValue, D * c.ple.embed_dim, &P.value));
        QW4W_TRY(I.bf16(pp + names::kPleNormKey, W, &P.norm_key));
        QW4W_TRY(I.bf16(pp + names::kPleNormQuery, W, &P.norm_query));
        QW4W_TRY(I.bf16(pp + names::kPleNormConv, W, &P.norm_conv));
        QW4W_TRY(I.bf16(pp + names::kPleConv, W * 4u, &P.conv));
        const TensorEntry* t = I.bundle->find_tensor(pp + names::kPleTable);
        if (t == nullptr) return werr("missing PLE table " + pp + names::kPleTable);
        if (!t->unwired || (t->desc.tensor_flags & kTensorUnwired) == 0) return werr("PLE table must live in the unwired slab");
        const uint64_t rows = c.ple.padded_rows, hd = c.ple.head_dim;
        const bool is_int8 = t->desc.quant_kind == kQkFitqInt8Row;
        bool scale_bf16 = false;
        if (is_int8) {
            if (t->desc.dtype != static_cast<uint16_t>(DType::U8) || t->desc.shape[0] != rows ||
                t->desc.shape[1] != hd || t->desc.byte_length != rows * hd || t->desc.aux_bytes != rows * 2u) {
                return werr("PLE table (Fitq_Int8Row) must be U8 [padded_rows, head_dim] + F16 scales [rows]");
            }
        } else {
            if (t->desc.quant_kind != kQkRow4 || t->desc.dtype != static_cast<uint16_t>(DType::I4_PACKED) ||
                t->desc.shape[0] != rows || t->desc.shape[1] != hd || (hd % 2u) != 0 ||
                t->desc.byte_length != rows * (hd / 2u) || t->desc.aux_bytes != rows * 2u) {
                return werr("PLE table must be DynamoQ_Row_Int4 or Fitq_Int8Row [padded_rows, head_dim]");
            }
            const DynamoQMeta m = dynamoq_meta(t->desc);
            if (m.bits != 4 || m.rot_in_log2 != 0 || m.sign_mode != 0 ||
                (m.scale_dtype != static_cast<uint8_t>(DType::F16) && m.scale_dtype != static_cast<uint8_t>(DType::BF16))) {
                return werr("PLE Row_Int4 meta must be 4-bit, unrotated, F16|BF16 scales");
            }
            scale_bf16 = m.scale_dtype == static_cast<uint8_t>(DType::BF16);
        }
        const auto* ub = static_cast<const uint8_t*>(I.bundle->unwired_data_ptr());
        const uint64_t ul = I.bundle->unwired_mapped_bytes();
        const auto* dp = static_cast<const uint8_t*>(t->data.host_ptr);
        const auto* sp = static_cast<const uint8_t*>(t->aux.host_ptr);
        auto inside = [&](const uint8_t* p, uint64_t n) { return ub != nullptr && p != nullptr && p >= ub && p + n <= ub + ul; };
        if (!inside(dp, t->desc.byte_length) || !inside(sp, t->desc.aux_bytes)) {
            return werr("PLE table data / scales outside the unwired mapping");
        }
        if ((reinterpret_cast<uintptr_t>(sp) & 1u) != 0) return werr("PLE table scales misaligned");
        w->dq_ple.i4_data = dp;
        w->dq_ple.scales_f16 = reinterpret_cast<const uint16_t*>(sp);
        w->dq_ple.rows = rows;
        w->dq_ple.head_dim = static_cast<uint32_t>(hd);
        w->dq_ple.scale_bf16 = scale_bf16;
        w->dq_ple.int8_row = is_int8;
        P.present = true;
        P.table = nullptr;  // no FP8 table: the gather decodes Row_Int4 through dq_ple_row_bf16
        P.table_rows = rows;
        P.head_dim = static_cast<uint32_t>(hd);
        P.scale = 0.0f;
        auto check_u64 = [&](const char* suffix, uint32_t n, const uint64_t* expect) -> Status {
            const std::string nm = pp + suffix;
            const TensorEntry* b = I.bundle->find_tensor(nm);
            if (b == nullptr) return werr("missing PLE hash buffer " + nm);
            if (b->desc.dtype != static_cast<uint16_t>(DType::U64) || b->desc.byte_length != uint64_t(n) * 8u ||
                b->data.host_ptr == nullptr) {
                return werr(nm + ": expected U64 [" + std::to_string(n) + "]");
            }
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t v = 0;
                std::memcpy(&v, static_cast<const uint8_t*>(b->data.host_ptr) + uint64_t(i) * 8u, 8);
                if (v > uint64_t(std::numeric_limits<int64_t>::max())) return werr(nm + ": element exceeds INT64_MAX");
                if (v != expect[i]) return werr(nm + "[" + std::to_string(i) + "] != contract §5.1 formula");
            }
            return Status::Ok();
        };
        QW4W_TRY(check_u64(names::kPleMultipliers, c.ple.ngram_size, c.ple.multipliers.data()));
        QW4W_TRY(check_u64(names::kPleVocabSizes, c.ple.num_heads, c.ple.primes.data()));
        QW4W_TRY(check_u64(names::kPleOffsets, c.ple.num_heads, c.ple.offsets.data()));
        for (uint32_t i = 0; i < 3; ++i) P.consts.mult[i] = c.ple.multipliers[i];
        P.consts.mult[3] = 0;
        for (uint32_t h = 0; h < 16; ++h) {
            P.consts.prime[h] = static_cast<uint32_t>(c.ple.primes[h]);
            P.consts.off[h] = static_cast<uint32_t>(c.ple.offsets[h]);
        }
    }

    // ---- 5. residency: spans + expert ref tables (+ FP8 MTP restack) over <= 20 weight shards ------------------
    if (opts.wire_weights_on_start) {
        uint32_t shard = 0, used = 0;
        auto add = [&](const MetalBuffer& b) -> Status {
            QW4W_TRY(device.add_to_residency_shard(shard, b));
            I.wired_bytes += b.size;
            used = std::max(used, shard + 1u);
            shard = (shard + 1u) % kWeightShardCount;
            return Status::Ok();
        };
        for (const MetalBuffer& b : I.spans) QW4W_TRY(add(b));
        for (const MetalBuffer& b : I.experts) QW4W_TRY(add(b));
        I.weight_shards_used = used;
        QW4W_TRY(device.commit_residency_shards());
        for (const MetalBuffer& b : I.spans) QW4W_TRY(device.warmup_wire_buffer(b.view()));
        for (const MetalBuffer& b : I.experts) QW4W_TRY(device.warmup_wire_buffer(b.view()));
    }

    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo::qwen4

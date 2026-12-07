// src/models/qwen4/qwen4_weights_fitq.mm — Qwen4 weight resolution for FITQ v1.0 containers (spec §2.2.2-§2.2.4).
//
//   * `FitqMmap::load(path, /*device=*/nullptr, ...)` with the family-local classify callback below: PLE
//     `ngram_embedding.shard_*` -> UnwiredHostOnly (host pointers only, NEVER a MetalBuffer), `model.visual.*` and
//     `mtp.*` -> Skip, every other (text) record -> Wired.
//   * This loader wraps only the wired byte ranges actually referenced by text tensors (merged islands, each clipped
//     to its wired mmap span and to maxBufferLength) and adds them to residency shards 0..19.
//   * Quantized projections (packed t2..t6 / plain8) resolve into `FitqLin` views; projections kept as BF16 `exact`
//     records keep their BF16 view (the forward picks per projection). Shared `sign_in` records get a dense id so the
//     forward rotates an activation once per distinct (sign record, rot_in, K).
//   * Routed experts (fused `gate_up` [2I, D] + `down` [D, I]) become per-layer FitqExpertRef tables (wired).
//   * The int8row PLE table is a 128-entry host-pointer shard table; the CPU gather decodes
//     bf16(rA((u8 - 128) * f16(scale[row]))) exactly (no `ple_bf16_lut[256]`, which belongs to the FP8 path only).
//   * `--mtp-sidecar`: only the `kTensorMtpModule` tensors of an FP8 `.dynamo` whose config identity matches.

#include "qwen4_weights.hpp"

#include "qwen4_constants.hpp"
#include "qwen4_tensor_names.hpp"
#include "qwen4_weights_impl.hpp"

#include "format/bundle_mmap.hpp"
#include "format/fitq_container.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dynamo::qwen4 {

using wdetail::align_down;
using wdetail::align_up;
using wdetail::kIslandMergeGap;
using wdetail::kPage;
using wdetail::werr;

// ---------------------------------------------------------------------------------------------------------------
// int8row decode (bit-exact; shared by the CPU PLE gather and the tests)
// ---------------------------------------------------------------------------------------------------------------
float fitq_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t       man  = h & 0x3FFu;
    uint32_t       bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: normalise
            int e = -1;
            do {
                ++e;
                man <<= 1;
            } while ((man & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t fitq_int8row_to_bf16(uint8_t u8, uint16_t scale_f16) noexcept {
    // (u8 - 128) has <= 8 significant bits and an fp16 scale <= 11: the FP32 product is exact; one RNE to BF16.
    const float v = static_cast<float>(static_cast<int>(u8) - 128) * fitq_f16_to_f32(scale_f16);
    uint32_t    b;
    std::memcpy(&b, &v, 4);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0) return static_cast<uint16_t>((b >> 16) | 0x40u);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return static_cast<uint16_t>(b >> 16);
}

void Qwen4Weights::fitq_ple_row_bf16(uint64_t row, uint16_t* out) const noexcept {
    const uint32_t hd = ple.head_dim;
    if (fq_ple_rows_per_shard == 0 || fq_ple_shards.empty()) {
        std::memset(out, 0, size_t(hd) * 2u);
        return;
    }
    const uint64_t s = std::min<uint64_t>(row / fq_ple_rows_per_shard, fq_ple_shards.size() - 1u);
    const uint64_t r = row - s * fq_ple_rows_per_shard;
    const FitqPleShard& sh = fq_ple_shards[s];
    if (r >= sh.rows) {
        std::memset(out, 0, size_t(hd) * 2u);
        return;
    }
    uint16_t sc;
    std::memcpy(&sc, sh.scale + r, 2);  // fp16 scales are 2-byte aligned within a 64 B aligned part
    const uint8_t* u = sh.u8 + r * hd;
    for (uint32_t c = 0; c < hd; ++c) out[c] = fitq_int8row_to_bf16(u[c], sc);
}

uint32_t Qwen4Weights::fitq_unwired_buffer_count() const noexcept {
    return impl_->fitq ? impl_->fitq->unwired_buffer_count() : 0u;
}

// ---------------------------------------------------------------------------------------------------------------
// Config identity (MTP sidecar pairing)
// ---------------------------------------------------------------------------------------------------------------
bool qwen4_config_identity_matches(const Qwen4Config& a, const Qwen4Config& b, std::string* why) {
#define QW4_ID(f)                                                   \
    if (!(a.f == b.f)) {                                            \
        if (why != nullptr) *why = "config field '" #f "' differs"; \
        return false;                                               \
    }
    QW4_ID(hidden) QW4_ID(vocab) QW4_ID(num_layers) QW4_ID(is_full) QW4_ID(hc_count) QW4_ID(hc_lowrank)
    QW4_ID(eps) QW4_ID(num_heads) QW4_ID(num_kv_heads) QW4_ID(head_dim) QW4_ID(rotary_dim) QW4_ID(rope_theta)
    QW4_ID(mrope_section) QW4_ID(idx_heads) QW4_ID(idx_head_dim) QW4_ID(idx_budget) QW4_ID(idx_ratio)
    QW4_ID(lin_k_heads) QW4_ID(lin_v_heads) QW4_ID(lin_k_dim) QW4_ID(lin_v_dim) QW4_ID(conv_kernel)
    QW4_ID(num_experts) QW4_ID(top_k) QW4_ID(moe_inter) QW4_ID(shared_inter) QW4_ID(norm_topk_prob)
    QW4_ID(ple.present) QW4_ID(ple.layer) QW4_ID(ple.embed_dim) QW4_ID(ple.padded_rows) QW4_ID(eos_id)
#undef QW4_ID
    return true;
}

namespace {

// Family-local residency classification (spec §2.2.3 item 0a). Called once per record at load.
FitqResidency qwen4_fitq_classify(const FitqTensorInfo& /*info*/, std::string_view name, void* /*ctx*/) {
    if (name.find("ngram_embedding.shard_") != std::string_view::npos) return FitqResidency::UnwiredHostOnly;
    if (name.substr(0, 13) == "model.visual.") return FitqResidency::Skip;
    if (name.substr(0, 4) == "mtp.") return FitqResidency::Skip;  // FITQ MTP is never used (see --mtp-sidecar)
    return FitqResidency::Wired;
}

bool rot_in_supported(uint32_t r) { return r == 32 || r == 64 || r == 128 || r == 256 || r == 2048; }

} // namespace

Status Qwen4Weights::load_fitq(MetalDevice& device, const std::string& path, const Qwen4Config& c,
                               const WeightLoadOptions& opts, std::unique_ptr<Qwen4Weights>* out) {
    std::unique_ptr<Qwen4Weights> w(new Qwen4Weights());
    Impl& I = *w->impl_;
    w->fitq = true;

    FitqLoadOptions fo{};
    fo.classify              = &qwen4_fitq_classify;
    fo.classify_ctx          = nullptr;
    fo.skip_vision           = true;
    fo.verify_payload        = opts.verify_fitq_payload;
    fo.wire_weights_on_start = false;  // no device: nothing is wrapped by FitqMmap; this loader wraps + wires
    fo.prefault_unwired      = opts.prefault_unwired;
    QW4W_TRY(FitqMmap::load(path, /*device=*/nullptr, fo, &I.fitq));
    FitqMmap& F = *I.fitq;
    if (F.unwired_buffer_count() != 0) return werr("FITQ unwired spans unexpectedly wrapped");
    I.model_fp = F.info().model_fp;
    w->fq_skipped_records = F.skipped_record_count();
    w->fq_unwired_spans   = F.unwired_span_count();
    for (const FitqMappedSpan& s : F.unwired_spans()) {
        I.unwired.emplace_back(reinterpret_cast<uintptr_t>(s.host_ptr), s.length);
    }

    // ---- 1. wired host ranges -> islands (per mmap span, <= maxBufferLength) -> wrapped buffers -------------------
    struct HRange { uintptr_t lo, hi; };
    std::vector<HRange> ranges;
    const auto& tensors = F.tensors();
    const auto& infos   = F.fitq_tensors();
    auto add_slice = [&](const FitqPartSlice& s) {
        if (s.host_ptr == nullptr || s.byte_length == 0) return;
        const uintptr_t p = reinterpret_cast<uintptr_t>(s.host_ptr);
        ranges.push_back({p, p + s.byte_length});
    };
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (tensors[i].unwired) continue;
        add_slice(infos[i].primary);
        add_slice(infos[i].s_row);
        add_slice(infos[i].out_signs);
    }
    if (ranges.empty()) return werr("FITQ container has no wired tensors");
    std::sort(ranges.begin(), ranges.end(), [](const HRange& a, const HRange& b) { return a.lo < b.lo; });
    const uint64_t max_len = device.caps().max_buffer_length;
    auto span_of = [&](uintptr_t p) -> const FitqMappedSpan* {
        for (const FitqMappedSpan& s : F.wired_spans()) {
            const uintptr_t b = reinterpret_cast<uintptr_t>(s.host_ptr);
            if (p >= b && p < b + s.length) return &s;
        }
        return nullptr;
    };
    struct Island { uintptr_t lo, hi, span_lo, span_hi; };
    std::vector<Island> islands;
    for (const HRange& r : ranges) {
        const FitqMappedSpan* s = span_of(r.lo);
        if (s == nullptr) return werr("wired FITQ part outside every wired span");
        const uintptr_t sb = reinterpret_cast<uintptr_t>(s->host_ptr), se = sb + s->length;
        if (r.hi > se) return werr("wired FITQ part straddles a wired span boundary");
        const uintptr_t lo = std::max<uintptr_t>(align_down(r.lo, kPage), sb);
        const uintptr_t hi = std::min<uintptr_t>(align_up(r.hi, kPage), se);
        if (!islands.empty()) {
            Island& b = islands.back();
            const bool same_span = b.span_lo == sb;
            const uintptr_t nhi = std::max(b.hi, hi);
            if (same_span && lo <= b.hi + kIslandMergeGap && (max_len == 0 || nhi - b.lo <= max_len)) {
                b.hi = nhi;
                continue;
            }
        }
        islands.push_back({lo, hi, sb, se});
    }
    for (const Island& isl : islands) {
        if (max_len != 0 && isl.hi - isl.lo > max_len) return werr("FITQ wired island exceeds maxBufferLength");
        MetalBuffer buf;
        QW4W_TRY(device.wrap_mmap_readonly(reinterpret_cast<void*>(isl.lo), isl.hi - isl.lo, &buf));
        I.spans.push_back(buf);
        I.span_start.push_back(static_cast<uint64_t>(isl.lo));
        I.track(buf);
    }
    // Islands may overlap at a shared boundary page; pick the LAST island starting at or before `p` that covers it.
    auto view_of = [&](const void* host, uint64_t len, BufferView* v) -> bool {
        if (host == nullptr || len == 0) return false;
        const uint64_t p = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host));
        auto it = std::upper_bound(I.span_start.begin(), I.span_start.end(), p);
        while (it != I.span_start.begin()) {
            --it;
            const size_t si = static_cast<size_t>(it - I.span_start.begin());
            const uint64_t rel = p - I.span_start[si];
            if (rel + len <= I.spans[si].size) {
                *v = I.spans[si].view(rel, len);
                return true;
            }
        }
        return false;
    };
    for (size_t i = 0; i < tensors.size(); ++i) {
        const TensorEntry& e = tensors[i];
        if (e.unwired || e.data.host_ptr == nullptr || e.desc.byte_length == 0) continue;
        BufferView v;
        if (!view_of(e.data.host_ptr, e.desc.byte_length, &v)) {
            return werr(std::string("tensor ") + e.desc.name + " not covered by a wired island");
        }
        I.views.emplace(std::string(e.desc.name), v);
    }

    // ---- 2. projection resolver -----------------------------------------------------------------------------------
    std::unordered_map<std::string, uint32_t> sign_ids;
    auto fitq_info = [&](const std::string& name, const TensorEntry** te) -> const FitqTensorInfo* {
        const TensorEntry* e = I.find_tensor(name);
        if (te != nullptr) *te = e;
        return e == nullptr ? nullptr : F.find_fitq_tensor(std::string_view(e->desc.name));
    };
    auto signs_view = [&](const char* sign_name, uint64_t k, BufferView* v, uint32_t* id) -> Status {
        const std::string sn(sign_name);
        const TensorEntry*    se = nullptr;
        const FitqTensorInfo* si = fitq_info(sn, &se);
        if (si == nullptr || si->kind != FitqRecordKind::Signs) return werr("missing sign_in record " + sn);
        if (si->primary.byte_length < ((k + 31u) / 32u) * 4u) return werr("sign_in record " + sn + " too short");
        if (!view_of(si->primary.host_ptr, si->primary.byte_length, v)) return werr("sign_in " + sn + " unmapped");
        if (id != nullptr) {
            auto it = sign_ids.find(sn);
            if (it == sign_ids.end()) it = sign_ids.emplace(sn, static_cast<uint32_t>(sign_ids.size())).first;
            *id = it->second;
        }
        return Status::Ok();
    };
    auto fitq_weight = [&](const std::string& name, const FitqTensorInfo& fi, uint64_t n, uint64_t k,
                           FitqWeight* fw) -> Status {
        if (fi.rows != n || fi.cols != k) {
            return werr(name + ": FITQ shape [" + std::to_string(fi.rows) + ", " + std::to_string(fi.cols) +
                        "] != expected [" + std::to_string(n) + ", " + std::to_string(k) + "]");
        }
        if (fitq_code_info(fi.code) == nullptr) return werr(name + ": unsupported FITQ code");
        if (fi.rot_out != 1 && fi.rot_out != 128) return werr(name + ": rot_out must be 1 or 128");
        fw->code    = fi.code;
        fw->n       = static_cast<uint32_t>(n);
        fw->k       = static_cast<uint32_t>(k);
        fw->rot_out = fi.rot_out;
        fw->unit    = fi.unit;
        if (!view_of(fi.primary.host_ptr, fi.primary.byte_length, &fw->streams)) return werr(name + ": streams unmapped");
        if (!view_of(fi.s_row.host_ptr, fi.s_row.byte_length, &fw->s_row)) return werr(name + ": s_row unmapped");
        if (fi.rot_out > 1 && !view_of(fi.out_signs.host_ptr, fi.out_signs.byte_length, &fw->out_signs)) {
            return werr(name + ": out_signs unmapped");
        }
        return Status::Ok();
    };
    // Quantized (packed / plain8) -> FitqLin; exact BF16 -> BF16 view (shape-checked by byte length).
    auto lin = [&](const std::string& name, uint64_t n, uint64_t k, FitqLin* fq, BufferView* bf) -> Status {
        const TensorEntry*    te = nullptr;
        const FitqTensorInfo* fi = fitq_info(name, &te);
        if (fi == nullptr) return werr("missing tensor " + name);
        if (fi->kind == FitqRecordKind::Exact) return I.bf16(name, n * k, bf);
        if (fi->kind != FitqRecordKind::Packed && fi->kind != FitqRecordKind::Plain8) {
            return werr(name + ": expected a packed / plain8 / exact BF16 record");
        }
        QW4W_TRY(fitq_weight(name, *fi, n, k, &fq->w));
        if (!rot_in_supported(fi->rot_in) || k % fi->rot_in != 0) {
            return werr(name + ": unsupported rot_in " + std::to_string(fi->rot_in));
        }
        if (fi->sign_in[0] == '\0') return werr(name + ": rotated projection without sign_in");
        QW4W_TRY(signs_view(fi->sign_in, k, &fq->sign_in, &fq->sign_id));
        fq->rot_in = fi->rot_in;
        return Status::Ok();
    };

    // ---- 3. trunk -------------------------------------------------------------------------------------------------
    const uint64_t D = c.hidden, V = c.vocab, W = c.hc_width();
    {
        const TensorEntry*    te = nullptr;
        const FitqTensorInfo* fi = fitq_info(names::kEmbed, &te);
        if (fi == nullptr) return werr("missing tensor " + std::string(names::kEmbed));
        if (fi->kind == FitqRecordKind::Int8Row) {
            if (fi->rows != V || fi->cols != D) return werr("embed_tokens int8row shape mismatch");
            if (!view_of(fi->primary.host_ptr, fi->primary.byte_length, &w->fq_embed_u8) ||
                !view_of(fi->s_row.host_ptr, fi->s_row.byte_length, &w->fq_embed_scale)) {
                return werr("embed_tokens int8row unmapped");
            }
        } else {
            QW4W_TRY(I.bf16(names::kEmbed, V * D, &w->embed));
        }
    }
    QW4W_TRY(lin(names::kLmHead, V, D, &w->fq_lm_head, &w->lm_head));
    QW4W_TRY(I.hc(names::kMixer, c, /*inject=*/false, &w->mixer));

    const uint64_t E = c.num_experts, Iff = c.moe_inter, Is = c.shared_inter;
    w->layers.resize(c.num_layers);
    std::vector<FitqMoeWeights*> moe_tables;
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        LayerWeights& L = w->layers[l];
        const std::string lp = names::layer(l);
        L.full = c.is_full[l] != 0;
        L.sub  = c.sub_index[l];
        QW4W_TRY(I.hc(lp + "attn_hyper_connection.", c, true, &L.attn_hc));
        QW4W_TRY(I.hc(lp + "mlp_hyper_connection.", c, true, &L.mlp_hc));
        if (L.full) {
            const std::string p = lp + "self_attn.";
            const uint64_t hd = c.head_dim, Hq = c.num_heads, Hk = c.num_kv_heads;
            QW4W_TRY(lin(p + "q_proj.weight", 2u * Hq * hd, D, &L.attn.fq_q, &L.attn.q));
            QW4W_TRY(lin(p + "k_proj.weight", Hk * hd, D, &L.attn.fq_k, &L.attn.k));
            QW4W_TRY(lin(p + "v_proj.weight", Hk * hd, D, &L.attn.fq_v, &L.attn.v));
            QW4W_TRY(lin(p + "o_proj.weight", D, Hq * hd, &L.attn.fq_o, &L.attn.o));
            QW4W_TRY(I.bf16(p + "q_norm.weight", hd, &L.attn.q_norm));
            QW4W_TRY(I.bf16(p + "k_norm.weight", hd, &L.attn.k_norm));
            QW4W_TRY(lin(p + "indexer.index_qk_proj.weight", uint64_t(c.idx_heads + 1u) * c.idx_head_dim, D,
                         &L.attn.fq_idx_qk, &L.attn.idx_qk));
            QW4W_TRY(I.bf16(p + "indexer.q_layernorm.weight", c.idx_head_dim, &L.attn.idx_q_norm));
            QW4W_TRY(I.bf16(p + "indexer.k_layernorm.weight", c.idx_head_dim, &L.attn.idx_k_norm));
        } else {
            const std::string p = lp + "linear_attn.";
            const uint64_t C = c.gdn_conv_dim(), Hv = c.lin_v_heads;
            QW4W_TRY(lin(p + "in_proj_qkv.weight", C, D, &L.gdn.fq_qkv, &L.gdn.qkv));
            QW4W_TRY(lin(p + "in_proj_z.weight", Hv * 128u, D, &L.gdn.fq_z, &L.gdn.z));
            QW4W_TRY(lin(p + "in_proj_b.weight", Hv, D, &L.gdn.fq_b, &L.gdn.b));
            QW4W_TRY(lin(p + "in_proj_a.weight", Hv, D, &L.gdn.fq_a, &L.gdn.a));
            QW4W_TRY(I.bf16(p + "conv1d.weight", C * 4u, &L.gdn.conv));
            QW4W_TRY(I.bf16(p + "A_log", Hv, &L.gdn.a_log));
            QW4W_TRY(I.bf16(p + "dt_bias", Hv, &L.gdn.dt_bias));
            QW4W_TRY(I.bf16(p + "norm.weight", 128u, &L.gdn.norm));
            QW4W_TRY(lin(p + "out_proj.weight", D, Hv * 128u, &L.gdn.fq_out, &L.gdn.out));
        }
        const std::string mp = lp + "mlp.";
        QW4W_TRY(lin(mp + "gate.weight", E, D, &L.moe.fq_router, &L.moe.router));
        QW4W_TRY(lin(mp + "shared_expert.gate_proj.weight", Is, D, &L.moe.fq_sh_gate, &L.moe.sh_gate));
        QW4W_TRY(lin(mp + "shared_expert.up_proj.weight", Is, D, &L.moe.fq_sh_up, &L.moe.sh_up));
        QW4W_TRY(lin(mp + "shared_expert.down_proj.weight", D, Is, &L.moe.fq_sh_down, &L.moe.sh_down));
        QW4W_TRY(lin(mp + "shared_expert_gate.weight", 1, D, &L.moe.fq_sh_gate_scalar, &L.moe.sh_gate_scalar));

        // Routed experts: fused gate_up [2I, D] (shared σ_gu) + down [D, I] (per-expert σ_down, rot_in 256).
        FitqMoeWeights& X = L.moe.fq_experts;
        X.host_gate_up.resize(E);
        X.host_down.resize(E);
        std::string gu_sign;
        for (uint64_t e = 0; e < E; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            for (int which = 0; which < 2; ++which) {
                const std::string nm = ep + (which == 0 ? "gate_up" : "down");
                const FitqTensorInfo* fi = fitq_info(nm, nullptr);
                if (fi == nullptr) return werr("missing expert tensor " + nm);
                if (fi->kind != FitqRecordKind::Packed && fi->kind != FitqRecordKind::Plain8) {
                    return werr(nm + ": routed experts must be packed / plain8");
                }
                FitqWeight fw;
                QW4W_TRY(fitq_weight(nm, *fi, which == 0 ? 2u * Iff : D, which == 0 ? D : Iff, &fw));
                if (fw.rot_out != 128) return werr(nm + ": routed experts require rot_out 128");
                if (fi->sign_in[0] == '\0') return werr(nm + ": missing sign_in");
                FitqExpertRef ref{};
                ref.streams   = fw.streams.gpu_addr;
                ref.s_row     = fw.s_row.gpu_addr;
                ref.out_signs = fw.out_signs.gpu_addr;
                ref.unit      = fw.unit;
                ref.ct        = fitq_code_info(fw.code)->ct;
                if (which == 0) {
                    if (e == 0) {
                        gu_sign  = fi->sign_in;
                        X.rot_gu = fi->rot_in;
                        if (!rot_in_supported(X.rot_gu) || D % X.rot_gu != 0) return werr(nm + ": unsupported rot_in");
                        QW4W_TRY(signs_view(fi->sign_in, D, &X.sign_gu, &X.sign_id_gu));
                    } else if (gu_sign != fi->sign_in || X.rot_gu != fi->rot_in) {
                        return werr(nm + ": gate_up experts of one layer must share sign_in / rot_in");
                    }
                    X.host_gate_up[e] = ref;
                    X.ct_mask_gu |= 1u << (ref.ct & 7u);
                } else {
                    if (fi->rot_in != 256) return werr(nm + ": expert down requires rot_in 256");
                    BufferView sv;
                    QW4W_TRY(signs_view(fi->sign_in, Iff, &sv, nullptr));
                    ref.sign_in    = sv.gpu_addr;
                    X.host_down[e] = ref;
                    X.ct_mask_dn |= 1u << (ref.ct & 7u);
                }
            }
        }
        X.present = true;
        moe_tables.push_back(&X);
    }
    // Ref tables: one wired allocation per layer ([gate_up E] ++ [down E], 40 B entries).
    for (FitqMoeWeights* X : moe_tables) {
        const uint64_t tb = E * sizeof(FitqExpertRef);
        MetalBuffer buf;
        QW4W_TRY(device.alloc_shared(align_up(2u * tb, kPage), kPage, &buf));
        if (buf.host_ptr == nullptr) return werr("expert ref table has no host pointer");
        std::memcpy(buf.host_ptr, X->host_gate_up.data(), tb);
        std::memcpy(static_cast<uint8_t*>(buf.host_ptr) + tb, X->host_down.data(), tb);
        X->gate_up_refs = buf.view(0, tb);
        X->down_refs    = buf.view(tb, tb);
        I.experts.push_back(buf);
        I.track(buf);
    }

    // ---- 4. PLE ---------------------------------------------------------------------------------------------------
    if (c.ple.present) {
        PleWeights& P = w->ple;
        const std::string pp = names::ple(c.ple.layer);
        P.present = true;
        // key/value may be quantized; the FITQ forward consumes fq views when present (BF16 views otherwise).
        FitqLin key_fq, value_fq;
        QW4W_TRY(lin(pp + names::kPleKey, W, c.ple.embed_dim, &key_fq, &P.key));
        QW4W_TRY(lin(pp + names::kPleValue, D, c.ple.embed_dim, &value_fq, &P.value));
        if (key_fq.valid() || value_fq.valid()) return werr("FITQ PLE key/value projections must be exact BF16");
        QW4W_TRY(I.bf16(pp + names::kPleNormKey, W, &P.norm_key));
        QW4W_TRY(I.bf16(pp + names::kPleNormQuery, W, &P.norm_query));
        QW4W_TRY(I.bf16(pp + names::kPleNormConv, W, &P.norm_conv));
        QW4W_TRY(I.bf16(pp + names::kPleConv, W * 4u, &P.conv));

        // 128-shard host-pointer table (row r -> shard r / rows_per_shard), never wrapped.
        uint64_t total = 0, per = 0;
        for (uint32_t s = 0; s < kFitqPleMaxShards; ++s) {
            const std::string nm = pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
            const TensorEntry*    te = nullptr;
            const FitqTensorInfo* fi = fitq_info(nm, &te);
            if (fi == nullptr) break;
            if (fi->kind != FitqRecordKind::Int8Row) return werr(nm + ": PLE shards must be int8row");
            if (!te->unwired) return werr(nm + ": PLE shards must be UnwiredHostOnly");
            if (fi->cols != c.ple.head_dim) return werr(nm + ": PLE shard width != head_dim");
            if (fi->primary.host_ptr == nullptr || fi->s_row.host_ptr == nullptr) return werr(nm + ": unmapped");
            if (s == 0) per = fi->rows;
            FitqPleShard sh;
            sh.u8    = static_cast<const uint8_t*>(fi->primary.host_ptr);
            sh.scale = static_cast<const uint16_t*>(fi->s_row.host_ptr);
            sh.rows  = fi->rows;
            w->fq_ple_shards.push_back(sh);
            total += fi->rows;
        }
        if (w->fq_ple_shards.empty()) return werr("missing FITQ PLE shards (" + pp + "ple_embedding.ngram_embedding.shard_*)");
        for (size_t s = 0; s + 1 < w->fq_ple_shards.size(); ++s) {
            if (w->fq_ple_shards[s].rows != per) return werr("FITQ PLE shards must have equal rows (except the last)");
        }
        if (w->fq_ple_shards.back().rows > per) return werr("FITQ PLE last shard larger than rows_per_shard");
        if (total != c.ple.padded_rows) {
            return werr("FITQ PLE rows " + std::to_string(total) + " != padded_rows " + std::to_string(c.ple.padded_rows));
        }
        // Every shard must live inside a host-only unwired span.
        for (const FitqPleShard& sh : w->fq_ple_shards) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(sh.u8);
            bool inside = false;
            for (const auto& [b, n] : I.unwired) inside |= (a >= b && a + sh.rows * c.ple.head_dim <= b + n);
            if (!inside) return werr("FITQ PLE shard outside the unwired mapping");
        }
        w->fq_ple_rows_per_shard = per;
        P.table      = nullptr;  // FITQ: no FP8 table / no ple_bf16_lut
        P.table_rows = c.ple.padded_rows;
        P.head_dim   = c.ple.head_dim;
        P.scale      = 0.0f;

        auto check_u64 = [&](const char* suffix, uint32_t n, const uint64_t* expect) -> Status {
            const std::string nm = pp + suffix;
            const TensorEntry* b = I.find_tensor(nm);
            if (b == nullptr) return werr("missing PLE hash buffer " + nm);
            if (b->desc.dtype != static_cast<uint16_t>(DType::U64) || b->desc.byte_length != uint64_t(n) * 8u ||
                b->data.host_ptr == nullptr) {
                return werr(nm + ": expected I64/U64 [" + std::to_string(n) + "]");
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
            P.consts.off[h]   = static_cast<uint32_t>(c.ple.offsets[h]);
        }
    }
    w->fq_sign_records = static_cast<uint32_t>(sign_ids.size());

    // ---- 5. residency: wired islands + ref tables -> shards 0..19, committed + warmed ------------------------------
    if (opts.wire_weights_on_start) {
        uint32_t shard = 0;
        for (const MetalBuffer& b : I.spans) {
            QW4W_TRY(device.add_to_residency_shard(shard, b));
            I.wired_bytes += b.size;
            shard = (shard + 1u) % kWeightShardCount;
        }
        for (const MetalBuffer& b : I.experts) {
            QW4W_TRY(device.add_to_residency_shard(shard, b));
            I.wired_bytes += b.size;
            shard = (shard + 1u) % kWeightShardCount;
        }
        QW4W_TRY(device.commit_residency_shards());
        for (const MetalBuffer& b : I.spans) QW4W_TRY(device.warmup_wire_buffer(b.view()));
    }

    // ---- 6. optional MTP sidecar (FP8 `.dynamo`, MTP tensors only) ------------------------------------------------
    if (!opts.mtp_sidecar_path.empty()) {
        BundleInfo si;
        QW4W_TRY(peek_bundle_info(opts.mtp_sidecar_path, &si));
        if (si.family != ModelFamily::Qwen4 || si.container != BundleContainer::Dynamo) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: --mtp-sidecar must be a Qwen4 FP8 .dynamo bundle");
        }
        Qwen4Config sc;
        QW4W_TRY(parse_qwen4_config(si, &sc));
        std::string why;
        if (!qwen4_config_identity_matches(c, sc, &why)) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: --mtp-sidecar config identity mismatch (" + why + ")");
        }
        if (!sc.mtp_included || sc.mtp_layers != 1) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4: --mtp-sidecar bundle carries no MTP module");
        }
        WeightLoadOptions so = opts;
        so.mtp_only            = true;
        so.load_mtp            = true;
        so.mtp_sidecar_path    = std::string();
        so.verify_fitq_payload = false;
        QW4W_TRY(Qwen4Weights::load(device, opts.mtp_sidecar_path, sc, so, &I.sidecar));
        w->mtp              = I.sidecar->mtp;
        w->mtp.layer.sub    = c.num_full();
        w->mtp_from_sidecar = w->mtp.present;
        w->sidecar_fp       = I.sidecar->model_fp();
    }

    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo::qwen4

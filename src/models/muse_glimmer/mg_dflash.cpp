// src/models/muse_glimmer/mg_dflash.cpp — DFlash-2 drafter: context ingest + block draft + candidate selector.

#include "mg_dflash.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace dynamo::muse_glimmer {
namespace {

#define MGD_TRY(expr)               \
    do {                            \
        const Status _s = (expr);   \
        if (!_s.ok()) return _s;    \
    } while (0)

Status bad(const std::string& m) {
    return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: " + m);
}

inline void barrier(MetalCommandStream& s) {
    s.stage_barrier(StageBarrier::DispatchToDispatch);
}

Status alloc_buf(MetalDevice& dev, uint64_t bytes, MetalBuffer* out) {
    MGD_TRY(dev.alloc_shared(std::max<uint64_t>(bytes, 256u), 256, out));
    std::memset(out->host_ptr, 0, out->size);
    return Status::Ok();
}

} // namespace

Status mg_linear(MgKernels& k, MetalCommandStream& s, bool nax, const BufferView& x, uint32_t rows, uint32_t x_stride,
                 const NvFp4Weight& w, const BufferView& y, uint32_t y_stride, bool out_f32) {
    if (rows == 0) return Status::Ok();
    const uint32_t xs = x_stride != 0 ? x_stride : w.k;
    const uint32_t ys = y_stride != 0 ? y_stride : w.n;
    const uint64_t eb = out_f32 ? 4u : 2u;
    if (nax) {
        return k.nvfp4_prefill(s, NaxPath::Bf16, x, rows, xs, w, y, BufferView{}, BufferView{}, ys, out_f32);
    }
    for (uint32_t r0 = 0; r0 < rows; r0 += kMaxStepRows) {
        const uint32_t n = std::min(kMaxStepRows, rows - r0);
        const uint64_t xo = uint64_t(r0) * xs * 2u, yo = uint64_t(r0) * ys * eb;
        if (xo >= x.size || yo >= y.size) return bad("mg_linear: row offset outside the buffers");
        const BufferView xv = x.slice(xo, x.size - xo);
        const BufferView yv = y.slice(yo, y.size - yo);
        const uint32_t ysa[1] = {ys};
        MGD_TRY(k.nvfp4_gemv(s, xv, n, xs, &w, &yv, 1, out_f32, ysa));
    }
    return Status::Ok();
}

Status MgDrafter::create(MetalDevice& dev, MgKernels& kern, const MgConfig& tcfg, const MgWeights& tw,
                         std::unique_ptr<MgDraftWeights> dw, const MgDraftConfig& cfg, uint32_t max_rows,
                         std::unique_ptr<MgDrafter>* out) {
    if (!kern.ready() || dw == nullptr || out == nullptr) return bad("create: kernels / weights not ready");
    MGD_TRY(validate_mg_draft_pair(tcfg, cfg));
    std::unique_ptr<MgDrafter> d(new MgDrafter());
    d->k_ = &kern;
    d->tw_ = &tw;
    d->tcfg_ = tcfg;
    d->cfg_ = cfg;
    d->dw_ = std::move(dw);
    d->max_rows_ = std::max(max_rows, kMaxStepRows);
    MGD_TRY(d->alloc(dev, d->max_rows_));
    *out = std::move(d);
    return Status::Ok();
}

Status MgDrafter::alloc(MetalDevice& dev, uint32_t R) {
    const MgDraftConfig& c = cfg_;
    const uint64_t H = c.hidden, B = c.block_size, K = c.k_rows(), V = c.vocab;
    MGD_TRY(alloc_buf(dev, uint64_t(R) * c.num_taps * H * 2u, &tapcat_));
    MGD_TRY(alloc_buf(dev, uint64_t(R) * H * 2u, &fco_));
    MGD_TRY(alloc_buf(dev, uint64_t(R) * H * 2u, &fcn_));
    MGD_TRY(alloc_buf(dev, uint64_t(R) * c.kv_dim() * 2u, &ik_));
    MGD_TRY(alloc_buf(dev, uint64_t(R) * c.kv_dim() * 2u, &iv_));
    MGD_TRY(alloc_buf(dev, uint64_t(kMaxSpecBatch) * R * 4u, &ipos_));
    MGD_TRY(alloc_buf(dev, kMaxSpecBatch * B * 4u, &bids_));
    MGD_TRY(alloc_buf(dev, kMaxSpecBatch * B * 4u, &bpos_));
    MGD_TRY(alloc_buf(dev, kMaxSpecBatch * B * 4u, &bmask_));
    for (MetalBuffer& x : x_) MGD_TRY(alloc_buf(dev, B * H * 2u, &x));
    MGD_TRY(alloc_buf(dev, B * H * 2u, &n_));
    MGD_TRY(alloc_buf(dev, B * c.kp_dim() * 2u, &kpa_));
    MGD_TRY(alloc_buf(dev, B * c.kp_dim() * 2u, &kpm_));
    MGD_TRY(alloc_buf(dev, B * H * 2u, &c_));
    MGD_TRY(alloc_buf(dev, B * c.q_dim() * 2u, &q_));
    MGD_TRY(alloc_buf(dev, B * c.kv_dim() * 2u, &kk_));
    MGD_TRY(alloc_buf(dev, B * c.kv_dim() * 2u, &vv_));
    MGD_TRY(alloc_buf(dev, B * c.q_dim() * 2u, &ao_));
    MGD_TRY(alloc_buf(dev, B * H * 2u, &o_));
    MGD_TRY(alloc_buf(dev, B * uint64_t(c.inter) * 2u, &mg_));
    MGD_TRY(alloc_buf(dev, B * uint64_t(c.inter) * 2u, &mu_));
    MGD_TRY(alloc_buf(dev, B * uint64_t(c.inter) * 2u, &act_));
    MGD_TRY(alloc_buf(dev, B * H * 2u, &md_));
    MGD_TRY(alloc_buf(dev, B * H * 2u, &hidden_));
    MGD_TRY(alloc_buf(dev, K * V * 4u, &logits_));
    MGD_TRY(alloc_buf(dev, kMaxSpecBatch * K * kTopK * 4u, &top_ids_));
    MGD_TRY(alloc_buf(dev, kMaxSpecBatch * K * kTopK * 4u, &top_vals_));
    MGD_TRY(alloc_buf(dev, K * c.sel_rank * 4u, &hp_));
    MGD_TRY(alloc_buf(dev, kMaxSpecBatch * K * 4u, &picks_));
    MGD_TRY(alloc_buf(dev, kMaxSpecBatch * K * kTopK * 4u, &sel_));
    MGD_TRY(alloc_buf(dev, 64u * 4u, &inv_freq_));
    MGD_TRY(alloc_buf(dev, uint64_t(c.layers) * B * H * 2u, &dbg_x_));
    mg_rope_inv_freq_fp32(c.rope_theta, static_cast<float*>(inv_freq_.host_ptr));
    return Status::Ok();
}

Status MgDrafter::encode_ingest(MetalCommandStream& s, const BufferView& taps, uint32_t tap_rows_stride,
                                const MgIngestGroup* groups, uint32_t n_groups, bool nax, uint32_t io_slot) {
    if (groups == nullptr || n_groups == 0) return Status::Ok();
    if (io_slot >= kMaxSpecBatch) return bad("ingest: io slot");
    const MgDraftConfig& c = cfg_;
    const uint32_t H = c.hidden, KVd = c.kv_dim();
    // Groups must tile one contiguous tap-row range [lo, hi) in ascending order.
    const uint32_t lo = groups[0].row0;
    uint32_t hi = lo;
    for (uint32_t g = 0; g < n_groups; ++g) {
        const MgIngestGroup& G = groups[g];
        if (G.st == nullptr || G.rows == 0 || G.row0 != hi) return bad("ingest: groups must tile a contiguous row range");
        const MgRingGeometry& rg = G.st->geom;
        if (rg.df_layers != c.layers || !mg_ring_fits(rg.df_capacity, rg.table_len, rg.df_window, G.rows, G.pos0 + G.rows)) {
            return bad("ingest: drafter ring bounds");
        }
        hi += G.rows;
    }
    const uint32_t N = hi - lo;
    if (hi > tap_rows_stride || N > max_rows_) return bad("ingest: too many rows");
    const uint64_t ipos_base = uint64_t(io_slot) * max_rows_;
    auto* ipos = static_cast<int32_t*>(ipos_.host_ptr) + ipos_base;
    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint32_t r = 0; r < groups[g].rows; ++r) ipos[groups[g].row0 - lo + r] = static_cast<int32_t>(groups[g].pos0 + r);
    }
    const uint64_t tap_off = uint64_t(lo) * H * 2u;
    if (tap_off >= taps.size) return bad("ingest: taps view");
    MGD_TRY(k_->df_tap_concat(s, taps.slice(tap_off, taps.size - tap_off), tapcat_.view(), N, H, c.num_taps, H,
                              tap_rows_stride * H, c.num_taps * H));
    barrier(s);
    MGD_TRY(mg_linear(*k_, s, nax, tapcat_.view(), N, c.num_taps * H, dw_->fc, fco_.view()));
    barrier(s);
    MGD_TRY(k_->standard_rmsnorm(s, fco_.view(), dw_->hidden_norm, fcn_.view(), N, H, c.eps));
    barrier(s);
    for (uint32_t l = 0; l < c.layers; ++l) {
        const MgDraftLayerWeights& L = dw_->layers[l];
        if (nax) {
            MGD_TRY(mg_linear(*k_, s, true, fcn_.view(), N, H, L.k, ik_.view()));
            MGD_TRY(mg_linear(*k_, s, true, fcn_.view(), N, H, L.v, iv_.view()));
        } else {
            for (uint32_t r0 = 0; r0 < N; r0 += kMaxStepRows) {
                const uint32_t n = std::min(kMaxStepRows, N - r0);
                const NvFp4Weight mats[2] = {L.k, L.v};
                const BufferView ys[2] = {ik_.view(uint64_t(r0) * KVd * 2u), iv_.view(uint64_t(r0) * KVd * 2u)};
                MGD_TRY(k_->nvfp4_gemv(s, fcn_.view(uint64_t(r0) * H * 2u), n, H, mats, ys, 2));
            }
        }
        barrier(s);
        MGD_TRY(k_->qk_norm_rope(s, ik_.view(), ik_.view(), ipos_.view(ipos_base * 4u), N, c.hkv, QkNorm::Weighted, 1.0f, true,
                                 inv_freq_.view(), L.k_norm, c.eps));
        barrier(s);
        for (uint32_t g = 0; g < n_groups; ++g) {
            const MgIngestGroup& G = groups[g];
            const uint32_t r = G.row0 - lo;
            MGD_TRY(k_->kv_append(s, ik_.view(uint64_t(r) * KVd * 2u), iv_.view(uint64_t(r) * KVd * 2u),
                                  G.st->df_k_plane(l), G.st->df_v_plane(l), G.st->table(),
                                  ipos_.view((ipos_base + r) * 4u), G.rows, c.hkv, G.st->geom.df_capacity));
        }
        barrier(s);
    }
    for (uint32_t g = 0; g < n_groups; ++g) {
        MgSlotState& st = *groups[g].st;
        if (groups[g].pos0 != st.df_len) st.df_lo = groups[g].pos0;  // context hole below this ingest
        st.df_len = groups[g].pos0 + groups[g].rows;
    }
    return Status::Ok();
}

Status MgDrafter::block_linear(MetalCommandStream& s, const BufferView& x, uint32_t rows, const NvFp4Weight* mats,
                               const BufferView* ys, uint32_t n_mats, bool out_f32) {
    if (nax_block_ && (mats[0].k % MG_NAX_BK) == 0) {
        for (uint32_t i = 0; i < n_mats; ++i) {  // independent outputs: no barrier between matrices
            MGD_TRY(mg_linear(*k_, s, true, x, rows, mats[i].k, mats[i], ys[i], 0, out_f32));
        }
        return Status::Ok();
    }
    return k_->nvfp4_gemv(s, x, rows, 0, mats, ys, n_mats, out_f32);
}

Status MgDrafter::encode_block(MetalCommandStream& s, MgSlotState& st, int32_t anchor_tok, uint32_t anchor_pos,
                               bool collect, uint32_t io_slot) {
    if (io_slot >= kMaxSpecBatch) return bad("block: io slot");
    const MgDraftConfig& c = cfg_;
    const uint32_t H = c.hidden, B = c.block_size, K = c.k_rows(), Kp = c.kp_dim();
    const MgRingGeometry& rg = st.geom;
    if (st.df_len != anchor_pos) return bad("block: drafter context incomplete (df_len != anchor)");
    if (anchor_tok < 0 || static_cast<uint32_t>(anchor_tok) >= c.vocab) return bad("block: anchor token outside vocab");
    if (rg.df_layers != c.layers || !mg_ring_fits(rg.df_capacity, rg.table_len, rg.df_window, B, anchor_pos + B)) {
        return bad("block: drafter ring bounds");
    }
    const uint64_t in_off = uint64_t(io_slot) * B * 4u;
    const BufferView bids = bids_.view(in_off, uint64_t(B) * 4u);
    const BufferView bpos = bpos_.view(in_off, uint64_t(B) * 4u);
    const BufferView bmask = bmask_.view(in_off, uint64_t(B) * 4u);
    const uint64_t k0 = uint64_t(io_slot) * K;  // first output row of this slot
    const BufferView top_ids = top_ids_.view(k0 * kTopK * 4u, uint64_t(K) * kTopK * 4u);
    const BufferView top_vals = top_vals_.view(k0 * kTopK * 4u, uint64_t(K) * kTopK * 4u);
    auto* ids = static_cast<int32_t*>(bids_.host_ptr) + uint64_t(io_slot) * B;
    auto* pos = static_cast<int32_t*>(bpos_.host_ptr) + uint64_t(io_slot) * B;
    auto* msk = static_cast<uint32_t*>(bmask_.host_ptr) + uint64_t(io_slot) * B;
    const uint32_t all = (B >= 32u) ? 0xFFFFFFFFu : ((1u << B) - 1u);
    for (uint32_t r = 0; r < B; ++r) {
        ids[r] = r == 0 ? anchor_tok : c.mask_id;
        pos[r] = static_cast<int32_t>(anchor_pos + r);
        msk[r] = all;
    }
    MgKernels& k = *k_;
    // RAW target embedding (no embed norm) -> n = Standard(x, layers.0.input_layernorm).
    MGD_TRY(k.embed_nvfp4(s, bids, tw_->embed, tcfg_.vocab, x_[0].view(), B, false, c.eps));
    barrier(s);
    MGD_TRY(k.standard_rmsnorm(s, x_[0].view(), dw_->layers[0].in_norm, n_.view(), B, H, c.eps));
    uint32_t cur = 0;
    for (uint32_t l = 0; l < c.layers; ++l) {
        const MgDraftLayerWeights& L = dw_->layers[l];
        barrier(s);
        MGD_TRY(k.bf16_gemv(s, n_.view(), L.attn_conv_kp, kpa_.view(), B, Kp, H));
        barrier(s);
        DynConvArgs ca{};
        ca.x = n_.view(); ca.dkp = kpa_.view(); ca.base = L.attn_conv_base; ca.y = c_.view();
        ca.rows = B; ca.dim = H; ca.ktaps = c.conv_k; ca.branch = 0; ca.eps = c.eps;
        MGD_TRY(k.df_dyn_conv(s, ca));
        barrier(s);
        {
            const NvFp4Weight mats[3] = {L.q, L.k, L.v};
            const BufferView ys[3] = {q_.view(), kk_.view(), vv_.view()};
            MGD_TRY(block_linear(s, c_.view(), B, mats, ys, 3));
        }
        barrier(s);
        MGD_TRY(k.qk_norm_rope(s, q_.view(), q_.view(), bpos, B, c.hq, QkNorm::Weighted, 1.0f, true,
                               inv_freq_.view(), L.q_norm, c.eps));
        MGD_TRY(k.qk_norm_rope(s, kk_.view(), kk_.view(), bpos, B, c.hkv, QkNorm::Weighted, 1.0f, true,
                               inv_freq_.view(), L.k_norm, c.eps));
        barrier(s);
        MGD_TRY(k.kv_append(s, kk_.view(), vv_.view(), st.df_k_plane(l), st.df_v_plane(l), st.table(), bpos, B,
                            c.hkv, rg.df_capacity));
        barrier(s);
        AttnArgs aa{};
        aa.q = q_.view(); aa.k_pool = st.df_k_plane(l); aa.v_pool = st.df_v_plane(l); aa.page_table = st.table();
        aa.positions = bpos; aa.masks = bmask; aa.out = ao_.view();
        aa.rows = B; aa.hq = c.hq; aa.hkv = c.hkv; aa.pos0 = anchor_pos; aa.window = c.window;
        aa.page_tokens = rg.df_capacity; aa.use_mask = true; aa.window_from_pos0 = false; aa.lo_min = st.df_lo;
        MGD_TRY(k.attn_decode(s, aa));
        barrier(s);
        {
            const BufferView y = o_.view();
            MGD_TRY(block_linear(s, ao_.view(), B, &L.o, &y, 1));
        }
        barrier(s);
        // x' = x + conv(o, branch 1); n = Standard(x', post_attention_layernorm) from the unrounded sum.
        DynConvArgs cb{};
        cb.x = o_.view(); cb.dkp = kpa_.view(); cb.base = L.attn_conv_base; cb.resid = x_[cur].view();
        cb.norm_w = L.post_attn_norm; cb.y = x_[1 - cur].view(); cb.n_out = n_.view();
        cb.rows = B; cb.dim = H; cb.ktaps = c.conv_k; cb.branch = 1; cb.res_norm = true; cb.eps = c.eps;
        MGD_TRY(k.df_dyn_conv(s, cb));
        cur = 1 - cur;
        barrier(s);
        MGD_TRY(k.bf16_gemv(s, n_.view(), L.mlp_conv_kp, kpm_.view(), B, Kp, H));
        barrier(s);
        DynConvArgs cm{};
        cm.x = n_.view(); cm.dkp = kpm_.view(); cm.base = L.mlp_conv_base; cm.y = c_.view();
        cm.rows = B; cm.dim = H; cm.ktaps = c.conv_k; cm.branch = 0; cm.eps = c.eps;
        MGD_TRY(k.df_dyn_conv(s, cm));
        barrier(s);
        {
            const NvFp4Weight mats[2] = {L.gate, L.up};
            const BufferView ys[2] = {mg_.view(), mu_.view()};
            MGD_TRY(block_linear(s, c_.view(), B, mats, ys, 2));
        }
        barrier(s);
        MGD_TRY(k.swiglu(s, mg_.view(), mu_.view(), act_.view(), B, c.inter));
        barrier(s);
        {
            const BufferView y = md_.view();
            MGD_TRY(block_linear(s, act_.view(), B, &L.down, &y, 1));
        }
        barrier(s);
        const bool last = l + 1u == c.layers;
        DynConvArgs cd{};
        cd.x = md_.view(); cd.dkp = kpm_.view(); cd.base = L.mlp_conv_base; cd.resid = x_[cur].view();
        cd.norm_w = last ? dw_->norm : dw_->layers[l + 1].in_norm;
        cd.y = x_[1 - cur].view(); cd.n_out = last ? hidden_.view() : n_.view();
        cd.rows = B; cd.dim = H; cd.ktaps = c.conv_k; cd.branch = 1; cd.res_norm = true; cd.eps = c.eps;
        MGD_TRY(k.df_dyn_conv(s, cd));
        cur = 1 - cur;
        if (collect) {
            s.stage_barrier(StageBarrier::AllToAll);
            s.copy_buffer(x_[cur].view(), dbg_x_.view(uint64_t(l) * B * H * 2u, uint64_t(B) * H * 2u), uint64_t(B) * H * 2u);
            s.stage_barrier(StageBarrier::AllToAll);
        }
    }
    barrier(s);
    // Candidates: raw lm_head logits of rows 1..B-1 -> top-16 (raw order) -> softcap(raw * mult) on the 16.
    const BufferView hid1 = hidden_.view(uint64_t(H) * 2u, uint64_t(K) * H * 2u);
    {
        const BufferView y = logits_.view();
        MGD_TRY(block_linear(s, hid1, K, &tw_->lm_head, &y, 1, true));
    }
    MGD_TRY(k.bf16_gemv(s, hid1, dw_->sel_hproj, hp_.view(), K, c.sel_rank, H, true));
    barrier(s);
    MGD_TRY(k.df_top16(s, logits_.view(), K, c.vocab, top_ids, top_vals, 1.0f));
    barrier(s);
    MGD_TRY(k.softcap(s, top_vals, top_vals, K, kTopK, tcfg_.out_mult, tcfg_.softcap));
    barrier(s);
    SelectorArgs sa{};
    sa.cand_ids = top_ids; sa.cand_vals = top_vals; sa.hproj = hp_.view();
    sa.pred = dw_->sel_pred; sa.succ = dw_->sel_succ; sa.picks = picks_.view(k0 * 4u, uint64_t(K) * 4u); sa.sel = sel_.view(k0 * kTopK * 4u, uint64_t(K) * kTopK * 4u);
    sa.k_rows = K; sa.rank = c.sel_rank; sa.vocab = c.vocab; sa.anchor = anchor_tok; sa.softcap = 0.0f;
    MGD_TRY(k.df_candidate_selector(s, sa));
    return Status::Ok();
}

int32_t MgDrafter::alt(uint32_t s, uint32_t slot) const noexcept {
    if (s >= k_rows() || slot >= kMaxSpecBatch) return -1;
    const int32_t pick = picks(slot)[s];
    const float* v = sel(slot) + uint64_t(s) * kTopK;
    const int32_t* id = cand_ids(slot) + uint64_t(s) * kTopK;
    int32_t best = -1;
    float bv = 0.0f;
    for (uint32_t j = 0; j < kTopK; ++j) {
        if (!std::isfinite(v[j]) || id[j] < 0 || id[j] == pick) continue;
        if (best < 0 || v[j] > bv || (v[j] == bv && id[j] < best)) {
            best = id[j];
            bv = v[j];
        }
    }
    return best;
}

float MgDrafter::pick_prob(uint32_t s, uint32_t slot) const noexcept {
    if (s >= k_rows() || slot >= kMaxSpecBatch) return 0.0f;
    const int32_t pick = picks(slot)[s];
    const float* v = sel(slot) + uint64_t(s) * kTopK;
    const int32_t* id = cand_ids(slot) + uint64_t(s) * kTopK;
    float mx = -INFINITY;
    for (uint32_t j = 0; j < kTopK; ++j) {
        if (std::isfinite(v[j])) mx = std::max(mx, v[j]);
    }
    if (!std::isfinite(mx)) return 0.0f;
    double z = 0.0, pp = 0.0;
    for (uint32_t j = 0; j < kTopK; ++j) {
        if (!std::isfinite(v[j])) continue;
        const double e = std::exp(double(v[j]) - double(mx));
        z += e;
        if (id[j] == pick) pp = e;
    }
    return z > 0.0 ? float(pp / z) : 0.0f;
}

float MgDrafter::alt_prob(uint32_t s, uint32_t slot) const noexcept {
    const int32_t a = alt(s, slot);
    if (a < 0 || s >= k_rows()) return 0.0f;
    const float* v = sel(slot) + uint64_t(s) * kTopK;
    const int32_t* id = cand_ids(slot) + uint64_t(s) * kTopK;
    float mx = -INFINITY;
    for (uint32_t j = 0; j < kTopK; ++j) {
        if (std::isfinite(v[j])) mx = std::max(mx, v[j]);
    }
    if (!std::isfinite(mx)) return 0.0f;
    double z = 0.0, pa = 0.0;
    for (uint32_t j = 0; j < kTopK; ++j) {
        if (!std::isfinite(v[j])) continue;
        const double e = std::exp(double(v[j]) - double(mx));
        z += e;
        if (id[j] == a) pa = e;
    }
    return z > 0.0 ? float(pa / z) : 0.0f;
}

} // namespace dynamo::muse_glimmer

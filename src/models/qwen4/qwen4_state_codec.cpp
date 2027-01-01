// src/models/qwen4/qwen4_state_codec.cpp — Qwen4SlotState allocation + RecurrentStateCodec (sectioned snapshots).

#include "qwen4_state_codec.hpp"

#include "qwen4_constants.hpp"
#include "kernels/qwen4_kernels.hpp"

#include "cache/kv_pool_views.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace dynamo::qwen4 {

namespace {

constexpr uint64_t kAlign = kSsdFileAlign;
uint64_t align_up(uint64_t v) { return ((v + kAlign - 1u) / kAlign) * kAlign; }

Status cerr(const std::string& m) { return Status::Err(ErrorCode::FormatError, "qwen4 codec: " + m); }

uint64_t gdn_state_bytes(const Qwen4Config& c) { return uint64_t(c.num_gdn()) * c.lin_v_heads * 128u * 128u * 4u; }
uint64_t gdn_conv_bytes(const Qwen4Config& c) { return uint64_t(c.num_gdn()) * 3u * c.gdn_conv_dim() * 2u; }
uint64_t ple_ring_bytes(const Qwen4Config& c) { return uint64_t(QW4_PLE_CONV_LAGS) * c.hc_width() * 2u; }
uint64_t qsa_tail_bytes(const Qwen4Config& c, bool mtp) {
    return uint64_t(c.num_full() + (mtp ? 1u : 0u)) * QW4_QSA_RATIO * QW4_QSA_DIM * 2u;
}
uint64_t mtp_x_bytes(const Qwen4Config& c) { return uint64_t(c.hc_width()) * 2u; }
constexpr uint64_t kMtpFlagBytes = 16;
uint64_t kv_row_bytes(const Qwen4Config& c) { return uint64_t(c.num_kv_heads) * c.head_dim * 2u; }
constexpr uint64_t kKeyRowBytes = QW4_QSA_DIM * 2u;

Status alloc_zeroed(MetalDevice& dev, uint64_t bytes, MetalBuffer* out) {
    Status st = dev.alloc_shared(std::max<uint64_t>(bytes, 16), 16384, out);
    if (!st.ok()) return st;
    if (out->host_ptr == nullptr) return Status::Err(ErrorCode::BackendError, "qwen4 slot state: buffer not host visible");
    std::memset(out->host_ptr, 0, static_cast<size_t>(out->size));
    return Status::Ok();
}

} // namespace

// =============================================================================================================
// Qwen4SlotState
// =============================================================================================================
Status Qwen4SlotState::create(MetalDevice& dev, const Qwen4Config& c, uint32_t max_model_len,
                              std::unique_ptr<Qwen4SlotState>* out, bool with_mtp, uint32_t gdn_tape_rows) {
    auto s = std::make_unique<Qwen4SlotState>();
    s->with_mtp = with_mtp;
    for (uint32_t i = 0; i < 2; ++i) {
        Status st = alloc_zeroed(dev, gdn_state_bytes(c), &s->gdn_state[i]);
        if (!st.ok()) return st;
        st = alloc_zeroed(dev, gdn_conv_bytes(c), &s->gdn_conv[i]);
        if (!st.ok()) return st;
        st = alloc_zeroed(dev, ple_ring_bytes(c), &s->ple_ring[i]);
        if (!st.ok()) return st;
    }
    const uint32_t tape_rows = std::max(gdn_tape_rows, kGdnTapeRows);
    Status st = alloc_zeroed(dev, uint64_t(tape_rows) * c.num_gdn() * gdn_tape_row_bytes(c.lin_k_heads, c.lin_v_heads),
                             &s->gdn_tape);
    if (!st.ok()) return st;
    st = alloc_zeroed(dev, qsa_tail_bytes(c, with_mtp), &s->qsa_tail);
    if (!st.ok()) return st;
    if (with_mtp) {
        st = alloc_zeroed(dev, mtp_x_bytes(c), &s->mtp_last_x);
        if (!st.ok()) return st;
    }
    s->qsa_groups_cap = (max_model_len + QW4_QSA_RATIO - 1u) / QW4_QSA_RATIO + 1u;
    s->qsa_keys.resize(c.num_full() + (with_mtp ? 1u : 0u));
    for (auto& kb : s->qsa_keys) {
        st = dev.alloc_unwired_shared(((uint64_t(s->qsa_groups_cap) * kKeyRowBytes + 16383u) / 16384u) * 16384u, &kb);
        if (!st.ok()) return st;
        if (kb.host_ptr == nullptr) return Status::Err(ErrorCode::BackendError, "qwen4 slot state: qsa keys not host visible");
    }
    s->reset(c.eos_id);
    *out = std::move(s);
    return Status::Ok();
}

Status Qwen4SlotState::ensure_staged(MetalDevice& dev, const Qwen4Config& c) {
    if (staged.allocated()) return Status::Ok();
    StagedSnapshot s;
    auto alloc = [&](uint64_t bytes, MetalBuffer* out) -> Status {
        Status st = dev.alloc_unwired_shared(((std::max<uint64_t>(bytes, 16) + 16383u) / 16384u) * 16384u, out);
        if (!st.ok()) return st;
        if (out->host_ptr == nullptr) return Status::Err(ErrorCode::BackendError, "qwen4 staged snapshot: not host visible");
        return Status::Ok();
    };
    Status st = alloc(gdn_conv_bytes(c), &s.gdn_conv);
    if (st.ok()) st = alloc(ple_ring_bytes(c), &s.ple_ring);
    if (st.ok()) st = alloc(qsa_tail_bytes(c, with_mtp), &s.qsa_tail);
    if (st.ok() && with_mtp) st = alloc(mtp_x_bytes(c), &s.mtp_last_x);
    if (st.ok()) st = alloc(gdn_state_bytes(c), &s.gdn_state);
    if (!st.ok()) return st;
    staged = std::move(s);
    return Status::Ok();
}

void Qwen4SlotState::reset(int32_t eos) noexcept {
    staged.valid = false;
    for (uint32_t i = 0; i < 2; ++i) {
        std::memset(gdn_state[i].host_ptr, 0, static_cast<size_t>(gdn_state[i].size));
        std::memset(gdn_conv[i].host_ptr, 0, static_cast<size_t>(gdn_conv[i].size));
        std::memset(ple_ring[i].host_ptr, 0, static_cast<size_t>(ple_ring[i].size));
    }
    std::memset(qsa_tail.host_ptr, 0, static_cast<size_t>(qsa_tail.size));
    if (mtp_last_x.host_ptr != nullptr) std::memset(mtp_last_x.host_ptr, 0, static_cast<size_t>(mtp_last_x.size));
    mtp_ready = false;
    cached_mtp_valid = false;
    cached_S = 0;
    cached_t0 = -1;
    cached_k = 0;
    cached_drafts.fill(0);
    gdn_cur = conv_cur = ple_cur = 0;
    ple_ctx[0] = ple_ctx[1] = eos;
    // qsa_keys rows are always written (compress) before they are read (score), so they need no clearing.
}

uint64_t Qwen4SlotState::wired_bytes() const noexcept {
    uint64_t b = gdn_tape.size + qsa_tail.size + (mtp_last_x.valid() ? mtp_last_x.size : 0u);
    for (uint32_t i = 0; i < 2; ++i) b += gdn_state[i].size + gdn_conv[i].size + ple_ring[i].size;
    return b;
}

void Qwen4SlotState::for_each_wired(void (*fn)(void*, const MetalBuffer&), void* ctx) const {
    for (uint32_t i = 0; i < 2; ++i) {
        fn(ctx, gdn_state[i]);
        fn(ctx, gdn_conv[i]);
        fn(ctx, ple_ring[i]);
    }
    fn(ctx, gdn_tape);
    fn(ctx, qsa_tail);
    if (mtp_last_x.valid()) fn(ctx, mtp_last_x);
}

// =============================================================================================================
// Qwen4StateCodec
// =============================================================================================================
Qwen4StateCodec::Qwen4StateCodec(const Qwen4Config& cfg, bool with_mtp) : cfg_(cfg), with_mtp_(with_mtp) {}

uint16_t Qwen4StateCodec::layout_version() const noexcept {
    return with_mtp_ ? kCodecLayoutVersionMtp : kCodecLayoutVersion;
}
uint32_t Qwen4StateCodec::resume_granularity() const noexcept { return kResumeGranularity; }

bool Qwen4StateCodec::is_snapshot_boundary(int32_t token_id) const noexcept {
    return token_id >= 0 && (token_id == cfg_.eos_id || token_id == cfg_.im_end_id);
}

uint32_t Qwen4StateCodec::page_tokens() const noexcept {
    return mgr_ != nullptr ? kv_pool_geometry(*mgr_).page_tokens : kDefaultGlobalPageTokens;
}

Qwen4StateCodec::Layout Qwen4StateCodec::layout_for(uint32_t prompt_len) const noexcept {
    Layout L{};
    const uint32_t pt = page_tokens();
    L.base           = (prompt_len / pt) * pt;
    L.partial_rows   = prompt_len - L.base;
    L.partial_groups = prompt_len / QW4_QSA_RATIO - L.base / QW4_QSA_RATIO;
    L.n = with_mtp_ ? 6u : 5u;
    const uint32_t tags[kMaxSections] = {kTagGdnState, kTagGdnConv, kTagQsaTail, kTagPleConv, kTagPartialKv, kTagMtpX};
    L.size[0] = gdn_state_bytes(cfg_);
    L.size[1] = gdn_conv_bytes(cfg_);
    L.size[2] = qsa_tail_bytes(cfg_, with_mtp_);
    L.size[3] = cfg_.ple.present ? ple_ring_bytes(cfg_) + 2u * sizeof(int32_t) : 0;
    L.size[4] = uint64_t(paged_layers()) *
                (2u * uint64_t(L.partial_rows) * kv_row_bytes(cfg_) + uint64_t(L.partial_groups) * kKeyRowBytes);
    L.size[5] = with_mtp_ ? mtp_x_bytes(cfg_) + kMtpFlagBytes : 0;
    uint64_t off = 0;
    for (uint32_t i = 0; i < L.n; ++i) {
        L.tag[i] = tags[i];
        L.off[i] = off;
        off = align_up(off + L.size[i]);
    }
    L.total = std::max<uint64_t>(off, kAlign);
    return L;
}

uint64_t Qwen4StateCodec::snapshot_bytes(const SequenceKVState&, uint32_t prompt_len) const noexcept {
    return layout_for(prompt_len).total;
}

Status Qwen4StateCodec::mirror_qsa_keys_to_pool(const SequenceKVState& slot, uint32_t first_token, uint32_t n_tokens,
                                                 std::vector<int32_t>* written) const {
    if (written != nullptr) written->clear();
    if (mgr_ == nullptr || slot.family == nullptr) return cerr("mirror: codec not bound");
    const auto* st = static_cast<const Qwen4SlotState*>(slot.family);
    const uint32_t pt = page_tokens();
    const uint64_t gpp = pt / QW4_QSA_RATIO;            // groups per page
    const uint64_t page_key_bytes = gpp * kKeyRowBytes;
    const uint32_t first_page = first_token / pt;       // pages below are shared radix pages: never written
    const uint32_t end_page = std::min<uint32_t>(n_tokens / pt, static_cast<uint32_t>(slot.full_page_ids.size()));
    if (first_page >= end_page) return Status::Ok();
    for (uint32_t i = first_page; i < end_page; ++i) {
        const int32_t pid = slot.full_page_ids[i];
        if (pid < 0) return cerr("mirror: bad page id");
        if (written != nullptr) written->push_back(pid);
    }
    for (uint32_t f = 0; f < paged_layers(); ++f) {
        const FullLayerKVViews v = get_full_layer_kv_views(*mgr_, slot, f);
        if (v.index_keys.host_ptr == nullptr) return cerr("mirror: pool index plane not host visible");
        const auto* src = static_cast<const uint8_t*>(st->qsa_keys[f].host_ptr);
        auto* dst = static_cast<uint8_t*>(v.index_keys.host_ptr);
        for (uint32_t i = first_page; i < end_page; ++i) {
            const int32_t pid = slot.full_page_ids[i];
            if (uint64_t(pid + 1) * page_key_bytes > v.index_keys.size) return cerr("mirror: bad page id");
            std::memcpy(dst + uint64_t(pid) * page_key_bytes, src + uint64_t(i) * page_key_bytes, page_key_bytes);
        }
    }
    return Status::Ok();
}

Status Qwen4StateCodec::mirror_mtp_qsa_keys_page(const SequenceKVState& slot, uint32_t page_index,
                                                  std::vector<int32_t>* written) const {
    if (written != nullptr) written->clear();
    if (!with_mtp_) return cerr("mirror_mtp: codec without the MTP layer");
    if (mgr_ == nullptr || slot.family == nullptr) return cerr("mirror_mtp: codec not bound");
    const auto* st = static_cast<const Qwen4SlotState*>(slot.family);
    const uint32_t f = cfg_.num_full(); // f_mtp
    if (!st->with_mtp || st->qsa_keys.size() <= f) return cerr("mirror_mtp: slot without the MTP layer");
    if (page_index >= slot.full_page_ids.size()) return cerr("mirror_mtp: page index beyond the slot");
    const int32_t pid = slot.full_page_ids[page_index];
    if (pid < 0) return cerr("mirror_mtp: bad page id");
    const uint64_t page_key_bytes = uint64_t(page_tokens() / QW4_QSA_RATIO) * kKeyRowBytes;
    const FullLayerKVViews v = get_full_layer_kv_views(*mgr_, slot, f);
    if (v.index_keys.host_ptr == nullptr) return cerr("mirror_mtp: pool index plane not host visible");
    if (uint64_t(pid + 1) * page_key_bytes > v.index_keys.size ||
        uint64_t(page_index + 1) * page_key_bytes > st->qsa_keys[f].size) {
        return cerr("mirror_mtp: bad page id");
    }
    std::memcpy(static_cast<uint8_t*>(v.index_keys.host_ptr) + uint64_t(pid) * page_key_bytes,
                static_cast<const uint8_t*>(st->qsa_keys[f].host_ptr) + uint64_t(page_index) * page_key_bytes,
                page_key_bytes);
    if (written != nullptr) written->push_back(pid);
    return Status::Ok();
}

Status Qwen4StateCodec::capture(const SequenceKVState& slot, MetalCommandStream&, uint32_t prompt_len,
                                RecurrentStateSnapshot* out) {
    if (out == nullptr || slot.family == nullptr || mgr_ == nullptr) return cerr("capture: codec/slot not bound");
    if ((prompt_len % kResumeGranularity) != 0) return cerr("capture: prompt_len off the 64-token grid");
    if (prompt_len > slot.seq_len) return cerr("capture: prompt_len beyond committed tokens");
    const auto* st = static_cast<const Qwen4SlotState*>(slot.family);
    const Layout L = layout_for(prompt_len);
    Status s = cache::AlignedBuffer::allocate(L.total, &out->payload);
    if (!s.ok()) return s;
    uint8_t* p = out->payload.ptr;

    if (st->with_mtp != with_mtp_) return cerr("capture: slot / codec MTP layout mismatch");
    // R2: recurrent sections come from the staged checkpoint when the pass wrote one for exactly this length.
    const StagedSnapshot* sg = st->staged.valid && st->staged.prompt_len == prompt_len ? &st->staged : nullptr;
    std::memcpy(p + L.off[0], (sg ? sg->gdn_state : st->gdn_state[st->gdn_cur]).host_ptr, L.size[0]);
    std::memcpy(p + L.off[1], (sg ? sg->gdn_conv : st->gdn_conv[st->conv_cur]).host_ptr, L.size[1]);
    std::memcpy(p + L.off[2], (sg ? sg->qsa_tail : st->qsa_tail).host_ptr, L.size[2]);
    if (L.size[3] > 0) {
        const uint64_t rb = ple_ring_bytes(cfg_);
        std::memcpy(p + L.off[3], (sg ? sg->ple_ring : st->ple_ring[st->ple_cur]).host_ptr, rb);
        std::memcpy(p + L.off[3] + rb, sg ? sg->ple_ctx : st->ple_ctx, 2u * sizeof(int32_t));
    }
    if (L.size[4] > 0) {
        const uint32_t pt = page_tokens();
        const uint32_t pidx = L.base / pt;
        if (pidx >= slot.full_page_ids.size()) return cerr("capture: partial page not allocated");
        const int32_t pid = slot.full_page_ids[pidx];
        const uint64_t rb = kv_row_bytes(cfg_), page_bytes = uint64_t(pt) * rb;
        uint8_t* q = p + L.off[4];
        for (uint32_t f = 0; f < paged_layers(); ++f) {
            const FullLayerKVViews v = get_full_layer_kv_views(*mgr_, slot, f);
            if (v.kv_cache_k.host_ptr == nullptr || v.kv_cache_v.host_ptr == nullptr) return cerr("capture: pool not host visible");
            const uint64_t n = uint64_t(L.partial_rows) * rb;
            std::memcpy(q, static_cast<const uint8_t*>(v.kv_cache_k.host_ptr) + uint64_t(pid) * page_bytes, n);
            q += n;
            std::memcpy(q, static_cast<const uint8_t*>(v.kv_cache_v.host_ptr) + uint64_t(pid) * page_bytes, n);
            q += n;
            const uint64_t kn = uint64_t(L.partial_groups) * kKeyRowBytes;
            std::memcpy(q, static_cast<const uint8_t*>(st->qsa_keys[f].host_ptr) +
                               uint64_t(L.base / QW4_QSA_RATIO) * kKeyRowBytes, kn);
            q += kn;
        }
    }
    if (L.n > 5) {
        std::memcpy(p + L.off[5], (sg ? sg->mtp_last_x : st->mtp_last_x).host_ptr, mtp_x_bytes(cfg_));
        const uint32_t flags[4] = {(sg ? sg->mtp_ready : st->mtp_ready) ? 1u : 0u, 0u, 0u, 0u};
        std::memcpy(p + L.off[5] + mtp_x_bytes(cfg_), flags, sizeof(flags));
    }
    out->num_sections = L.n;
    for (uint32_t i = 0; i < L.n; ++i) out->sections[i] = SnapshotSectionDesc{L.tag[i], 0u, L.off[i], L.size[i]};
    out->prompt_len = prompt_len;
    out->family = ModelFamily::Qwen4;
    out->layout_version = layout_version();
    return Status::Ok();
}

Status Qwen4StateCodec::restore(SequenceKVState& slot, MetalCommandStream&, const RecurrentStateSnapshot& snap,
                                uint32_t resume_len) {
    if (slot.family == nullptr || mgr_ == nullptr) return cerr("restore: codec/slot not bound");
    if (snap.family != ModelFamily::Qwen4 || snap.layout_version != layout_version()) return cerr("restore: foreign snapshot");
    if (resume_len != snap.prompt_len || (resume_len % kResumeGranularity) != 0) {
        return cerr("restore: Qwen4 resumes only exactly at the 64-aligned snapshot length");
    }
    auto* st = static_cast<Qwen4SlotState*>(slot.family);
    if (st->with_mtp != with_mtp_) return cerr("restore: slot / codec MTP layout mismatch");
    st->cached_mtp_valid = false; // snapshots never carry speculative (unverified) drafts
    const Layout L = layout_for(resume_len);
    if (snap.num_sections != L.n || !snap.payload.valid()) return cerr("restore: bad section count");
    for (uint32_t i = 0; i < L.n; ++i) {
        const SnapshotSectionDesc& d = snap.sections[i];
        if (d.tag != L.tag[i] || d.bytes != L.size[i] || d.offset + d.bytes > snap.payload.size) {
            return cerr("restore: section " + std::to_string(i) + " mismatch (geometry changed?)");
        }
    }
    const uint8_t* p = snap.payload.ptr;
    std::memcpy(st->gdn_state[st->gdn_cur].host_ptr, p + snap.sections[0].offset, L.size[0]);
    std::memcpy(st->gdn_conv[st->conv_cur].host_ptr, p + snap.sections[1].offset, L.size[1]);
    std::memcpy(st->qsa_tail.host_ptr, p + snap.sections[2].offset, L.size[2]);
    if (L.n > 5) {
        std::memcpy(st->mtp_last_x.host_ptr, p + snap.sections[5].offset, mtp_x_bytes(cfg_));
        uint32_t flags[4] = {0, 0, 0, 0};
        std::memcpy(flags, p + snap.sections[5].offset + mtp_x_bytes(cfg_), sizeof(flags));
        st->mtp_ready = flags[0] != 0;
    }
    if (L.size[3] > 0) {
        const uint64_t rb = ple_ring_bytes(cfg_);
        std::memcpy(st->ple_ring[st->ple_cur].host_ptr, p + snap.sections[3].offset, rb);
        std::memcpy(st->ple_ctx, p + snap.sections[3].offset + rb, 2u * sizeof(int32_t));
    }

    const uint32_t pt = page_tokens();
    const uint64_t gpp = pt / QW4_QSA_RATIO, page_key_bytes = gpp * kKeyRowBytes;
    const uint64_t rb = kv_row_bytes(cfg_), page_bytes = uint64_t(pt) * rb;
    const uint32_t full_pages = L.base / pt;
    if (slot.full_page_ids.size() < full_pages + (L.partial_rows > 0 ? 1u : 0u)) return cerr("restore: pages not allocated");
    const uint8_t* q = p + snap.sections[4].offset;
    for (uint32_t f = 0; f < paged_layers(); ++f) {
        const FullLayerKVViews v = get_full_layer_kv_views(*mgr_, slot, f);
        if (v.index_keys.host_ptr == nullptr || v.kv_cache_k.host_ptr == nullptr) return cerr("restore: pool not host visible");
        auto* keys = static_cast<uint8_t*>(st->qsa_keys[f].host_ptr);
        // Completed groups of restored FULL pages come from the pool's index plane (mirrored at capture time).
        for (uint32_t i = 0; i < full_pages; ++i) {
            const int32_t pid = slot.full_page_ids[i];
            std::memcpy(keys + uint64_t(i) * page_key_bytes,
                        static_cast<const uint8_t*>(v.index_keys.host_ptr) + uint64_t(pid) * page_key_bytes,
                        page_key_bytes);
        }
        if (L.partial_rows > 0) {
            const int32_t pid = slot.full_page_ids[full_pages];
            const uint64_t n = uint64_t(L.partial_rows) * rb;
            std::memcpy(static_cast<uint8_t*>(v.kv_cache_k.host_ptr) + uint64_t(pid) * page_bytes, q, n);
            q += n;
            std::memcpy(static_cast<uint8_t*>(v.kv_cache_v.host_ptr) + uint64_t(pid) * page_bytes, q, n);
            q += n;
            const uint64_t kn = uint64_t(L.partial_groups) * kKeyRowBytes;
            std::memcpy(keys + uint64_t(L.base / QW4_QSA_RATIO) * kKeyRowBytes, q, kn);
            q += kn;
        }
    }
    return Status::Ok();
}

} // namespace dynamo::qwen4

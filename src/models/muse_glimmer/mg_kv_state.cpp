// src/models/muse_glimmer/mg_kv_state.cpp — SWA / drafter rings, KV bounds checks, prefix-cache codec.

#include "mg_kv_state.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace dynamo::muse_glimmer {
namespace {

Status cerr(const std::string& m) {
    return Status::Err(ErrorCode::FormatError, "muse_glimmer codec: " + m);
}

constexpr uint32_t align32(uint32_t v) noexcept {
    return (v + 31u) & ~31u;
}

// Copy `rows` ring rows (positions p0 .. p0 + rows - 1) between a ring plane (C slots of `row_bytes`) and a dense
// buffer, in position order. `to_ring` selects the direction. At most two contiguous runs (wrap-around).
void ring_copy(uint8_t* ring, uint32_t capacity, uint64_t row_bytes, uint32_t p0, uint32_t rows, uint8_t* dense,
               bool to_ring) noexcept {
    uint32_t done = 0;
    while (done < rows) {
        const uint32_t slot = (p0 + done) % capacity;
        const uint32_t run = std::min(rows - done, capacity - slot);
        uint8_t* r = ring + uint64_t(slot) * row_bytes;
        uint8_t* d = dense + uint64_t(done) * row_bytes;
        if (to_ring) {
            std::memcpy(r, d, uint64_t(run) * row_bytes);
        } else {
            std::memcpy(d, r, uint64_t(run) * row_bytes);
        }
        done += run;
    }
}

} // namespace

Status mg_ring_geometry(const MgConfig& c, const MgDraftConfig* d, uint32_t max_model_len, uint32_t pass_rows,
                        MgRingGeometry* out) {
    if (out == nullptr || max_model_len == 0 || pass_rows == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_ring_geometry: bad arguments");
    }
    MgRingGeometry g{};
    g.window   = c.window;
    g.num_swa  = c.num_swa;
    g.kv_dim   = c.kv_dim();
    // Rows that one pass writes before any of its rows reads: a prompt pass (<= pass_rows), a verify frame
    // (<= kMaxTreeRows) or a decode frame (1).
    g.max_rows = std::max(pass_rows, kSpecRowMargin);
    // window - 1 committed keys + every row of the pass + one spare row so the newest write never aliases the
    // oldest key still in a window.
    g.capacity = align32(c.window + g.max_rows + kSpecRowMargin);
    uint32_t table_len = (max_model_len + kSpecRowMargin + kMaxBlock) / g.capacity + 2u;
    if (d != nullptr) {
        g.df_window   = d->window;
        g.df_layers   = d->layers;
        g.df_kv_dim   = d->kv_dim();
        // Drafter ring: window - 1 context keys + one block + ingest rows of one pass.
        g.df_capacity = align32(d->window + std::max(g.max_rows, kMaxBlock) + kSpecRowMargin);
        table_len = std::max(table_len, (max_model_len + kSpecRowMargin + kMaxBlock) / g.df_capacity + 2u);
    }
    g.table_len = table_len;
    *out = g;
    return Status::Ok();
}

Status MgSlotState::create(MetalDevice& dev, const MgRingGeometry& g, std::unique_ptr<MgSlotState>* out) {
    auto s = std::make_unique<MgSlotState>();
    s->geom = g;
    const uint64_t swa_bytes = std::max<uint64_t>(uint64_t(g.num_swa) * g.swa_plane_bytes(), 16384u);
    Status st = dev.alloc_unwired_shared(swa_bytes, &s->swa_k);
    if (!st.ok()) return st;
    st = dev.alloc_unwired_shared(swa_bytes, &s->swa_v);
    if (!st.ok()) return st;
    if (g.df_layers > 0) {
        const uint64_t df_bytes = uint64_t(g.df_layers) * g.df_plane_bytes();
        st = dev.alloc_unwired_shared(df_bytes, &s->df_k);
        if (!st.ok()) return st;
        st = dev.alloc_unwired_shared(df_bytes, &s->df_v);
        if (!st.ok()) return st;
    }
    st = dev.alloc_shared(std::max<uint64_t>(uint64_t(g.table_len) * 4u, 256u), 256, &s->zero_table);
    if (!st.ok()) return st;
    std::memset(s->zero_table.host_ptr, 0, s->zero_table.size);
    *out = std::move(s);
    return Status::Ok();
}

void MgSlotState::reset() noexcept {
    df_lo  = 0;
    df_len = 0;
    df_pend_rows = 0;
    df_pend_pos0 = 0;
}

bool mg_ring_fits(uint32_t capacity, uint32_t table_len, uint32_t window, uint32_t rows, uint32_t end_pos) noexcept {
    if (capacity == 0 || rows == 0 || window == 0) return false;
    if (uint64_t(window) - 1u + rows > capacity) return false;
    // Page-table index of the largest position touched (end_pos - 1) must be inside the zero table.
    return end_pos > 0 && (uint64_t(end_pos) - 1u) / capacity < table_len;
}

bool mg_paged_fits(const SequenceKVState& kv, uint32_t page_tokens, uint32_t pages_total, uint32_t end_pos) noexcept {
    if (page_tokens == 0 || end_pos == 0) return false;
    const uint64_t need = (uint64_t(end_pos) + page_tokens - 1u) / page_tokens;
    if (kv.full_page_ids.size() < need) return false;
    if (!kv.full_page_table_gpu.valid() || kv.full_page_table_gpu.size < need * 4u) return false;
    const auto* gpu = static_cast<const int32_t*>(kv.full_page_table_gpu.host_ptr);
    for (uint64_t i = 0; i < need; ++i) {
        const int32_t pid = kv.full_page_ids[i];
        if (pid < 0 || static_cast<uint32_t>(pid) >= pages_total) return false;
        if (gpu != nullptr && gpu[i] != pid) return false;  // GPU mirror must agree with the host page list
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// MgStateCodec
// ---------------------------------------------------------------------------------------------------------------
MgStateCodec::MgStateCodec(const MgConfig& cfg, const MgRingGeometry& g, uint32_t grid) noexcept
    : eos_(cfg.eos), eot_(cfg.eot), eom_(cfg.eom), geom_(g), grid_(grid > 0 ? grid : 1u) {}

bool MgStateCodec::is_snapshot_boundary(int32_t token_id) const noexcept {
    return token_id >= 0 && (token_id == eos_ || token_id == eot_ || token_id == eom_);
}

uint64_t MgStateCodec::snapshot_bytes(const SequenceKVState&, uint32_t prompt_len) const noexcept {
    const uint64_t b = uint64_t(geom_.num_swa) * 2u * rows_for(prompt_len) * geom_.kv_dim * 2u;
    return std::max<uint64_t>(b, kSsdFileAlign);
}

Status MgStateCodec::capture(const SequenceKVState& slot, MetalCommandStream&, uint32_t prompt_len,
                             RecurrentStateSnapshot* out) {
    if (out == nullptr || slot.family == nullptr) return cerr("capture: slot not bound");
    if (prompt_len == 0 || (prompt_len % grid_) != 0) return cerr("capture: prompt_len off the resume grid");
    if (prompt_len > slot.seq_len) return cerr("capture: prompt_len beyond committed tokens");
    const auto* st = static_cast<const MgSlotState*>(slot.family);
    if (st->geom.capacity != geom_.capacity || st->geom.num_swa != geom_.num_swa) return cerr("capture: ring geometry mismatch");
    const uint32_t rows = rows_for(prompt_len);
    const uint64_t row_bytes = uint64_t(geom_.kv_dim) * 2u;
    const uint64_t layer_bytes = uint64_t(rows) * row_bytes;
    const uint64_t total = uint64_t(geom_.num_swa) * 2u * layer_bytes;
    Status s = cache::AlignedBuffer::allocate(std::max<uint64_t>(total, kSsdFileAlign), &out->payload);
    if (!s.ok()) return s;
    if (st->swa_k.host_ptr == nullptr || st->swa_v.host_ptr == nullptr) return cerr("capture: ring not host visible");
    uint8_t* p = out->payload.ptr;
    const uint32_t p0 = prompt_len - rows;
    for (uint32_t i = 0; i < geom_.num_swa; ++i) {
        auto* kr = static_cast<uint8_t*>(st->swa_k.host_ptr) + uint64_t(i) * geom_.swa_plane_bytes();
        auto* vr = static_cast<uint8_t*>(st->swa_v.host_ptr) + uint64_t(i) * geom_.swa_plane_bytes();
        ring_copy(kr, geom_.capacity, row_bytes, p0, rows, p, false);
        p += layer_bytes;
        ring_copy(vr, geom_.capacity, row_bytes, p0, rows, p, false);
        p += layer_bytes;
    }
    out->num_sections = 1;
    out->sections[0]  = SnapshotSectionDesc{kTagSwaRing, rows, 0u, total};
    out->prompt_len   = prompt_len;
    out->family       = ModelFamily::MuseGlimmer;
    out->layout_version = kCodecLayoutVersion;
    return Status::Ok();
}

Status MgStateCodec::restore(SequenceKVState& slot, MetalCommandStream&, const RecurrentStateSnapshot& snap,
                             uint32_t resume_len) {
    if (slot.family == nullptr) return cerr("restore: slot not bound");
    if (snap.family != ModelFamily::MuseGlimmer || snap.layout_version != kCodecLayoutVersion) return cerr("restore: foreign snapshot");
    if (resume_len != snap.prompt_len || resume_len == 0 || (resume_len % grid_) != 0) {
        return cerr("restore: Muse-Glimmer resumes only exactly at a grid-aligned snapshot length");
    }
    auto* st = static_cast<MgSlotState*>(slot.family);
    if (st->geom.capacity != geom_.capacity || st->geom.num_swa != geom_.num_swa) return cerr("restore: ring geometry mismatch");
    const uint32_t rows = rows_for(resume_len);
    const uint64_t row_bytes = uint64_t(geom_.kv_dim) * 2u;
    const uint64_t layer_bytes = uint64_t(rows) * row_bytes;
    const uint64_t total = uint64_t(geom_.num_swa) * 2u * layer_bytes;
    const SnapshotSectionDesc& d = snap.sections[0];
    if (snap.num_sections != 1 || !snap.payload.valid() || d.tag != kTagSwaRing || d.flags != rows || d.bytes != total ||
        d.offset > snap.payload.size || d.bytes > snap.payload.size - d.offset) {
        return cerr("restore: section mismatch (geometry changed?)");
    }
    if (st->swa_k.host_ptr == nullptr || st->swa_v.host_ptr == nullptr) return cerr("restore: ring not host visible");
    uint8_t* p = snap.payload.ptr + d.offset;
    const uint32_t p0 = resume_len - rows;
    for (uint32_t i = 0; i < geom_.num_swa; ++i) {
        auto* kr = static_cast<uint8_t*>(st->swa_k.host_ptr) + uint64_t(i) * geom_.swa_plane_bytes();
        auto* vr = static_cast<uint8_t*>(st->swa_v.host_ptr) + uint64_t(i) * geom_.swa_plane_bytes();
        ring_copy(kr, geom_.capacity, row_bytes, p0, rows, p, true);
        p += layer_bytes;
        ring_copy(vr, geom_.capacity, row_bytes, p0, rows, p, true);
        p += layer_bytes;
    }
    // The drafter context ring is not part of the snapshot: drafting resumes with a hole below resume_len.
    st->df_lo  = resume_len;
    st->df_len = resume_len;
    return Status::Ok();
}

} // namespace dynamo::muse_glimmer

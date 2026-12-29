// src/models/nemochonk/nc_state.cpp — NemoChonk single-GPU unwired state pool implementation.

#include "nc_state.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace dynamo::nemochonk {
namespace {

inline uint32_t align_u32(uint32_t v, uint32_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint64_t align_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

} // namespace

Status NcStatePool::create(MetalDevice& dev,
                           const NcConfig& cfg,
                           uint32_t max_slots,
                           uint32_t max_model_len,
                           uint32_t page_tokens,
                           uint64_t kv_budget_bytes,
                           uint32_t spec_records_per_slot,
                           std::unique_ptr<NcStatePool>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::create: null out");
    if (max_slots == 0 || max_model_len == 0 || page_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::create: zero capacity");
    }

    std::unique_ptr<NcStatePool> p(new NcStatePool());
    p->max_slots_          = max_slots;
    p->max_model_len_      = max_model_len;
    p->page_tokens_        = page_tokens;
    p->max_pages_per_slot_ = (max_model_len + page_tokens - 1u) / page_tokens;
    p->spec_per_slot_      = spec_records_per_slot;
    p->total_records_      = max_slots * (1u + spec_records_per_slot);
    p->num_gdp_            = cfg.num_gdp;
    p->num_dsa_total_      = cfg.total_dsa_kv_layers();
    p->dsa_head_dim_       = cfg.dsa_head_dim;
    p->idx_head_dim_       = cfg.index_head_dim;

    // 1. GDP recurrent state & conv buffers (unwired demand-paged)
    if (p->num_gdp_ > 0) {
        p->gdp_state_layer_floats_ = align_u32(cfg.gdp_v_heads * kGdpDv * kGdpDk, 64u);
        p->gdp_state_rec_floats_   = p->gdp_state_layer_floats_ * p->num_gdp_;
        const uint64_t ssm_bytes   = uint64_t(p->total_records_) * p->gdp_state_rec_floats_ * 4u;
        Status st = dev.alloc_unwired_shared(align_u64(ssm_bytes, 16384u), &p->gdp_state_buf_);
        if (!st.ok()) return st;

        p->gdp_conv_layer_elems_ = align_u32((cfg.gdp_conv_kernel - 1u) * cfg.gdp_conv_channels(), 128u);
        p->gdp_conv_rec_elems_   = p->gdp_conv_layer_elems_ * p->num_gdp_;
        const uint64_t conv_bytes = uint64_t(p->total_records_) * p->gdp_conv_rec_elems_ * 2u;
        st = dev.alloc_unwired_shared(align_u64(conv_bytes, 16384u), &p->gdp_conv_buf_);
        if (!st.ok()) return st;
    }

    // 2. DSA paged BF16 KV + IK pool (unwired demand-paged)
    const uint64_t per_page_bytes =
        uint64_t(std::max<uint32_t>(1u, p->num_dsa_total_)) * uint64_t(page_tokens) *
        (2ull * p->dsa_head_dim_ + p->idx_head_dim_) * 2ull;
    const uint64_t min_pages = std::max<uint64_t>(4u, p->max_pages_per_slot_);
    uint64_t target_pages = min_pages;
    if (kv_budget_bytes > 0) {
        target_pages = std::max(min_pages, kv_budget_bytes / std::max<uint64_t>(1ull, per_page_bytes));
    }
    // Cap at 4096 pages (~1M tokens at page_tokens=256)
    p->num_pages_ = static_cast<uint32_t>(std::min<uint64_t>(target_pages, 4096ull));

    if (p->num_dsa_total_ > 0) {
        p->k_layer_bytes_  = align_u64(uint64_t(p->num_pages_) * page_tokens * p->dsa_head_dim_ * 2u, 256u);
        p->ik_layer_bytes_ = align_u64(uint64_t(p->num_pages_) * page_tokens * p->idx_head_dim_ * 2u, 256u);
        Status st = dev.alloc_unwired_shared(align_u64(p->k_layer_bytes_ * p->num_dsa_total_, 16384u), &p->k_slab_buf_);
        if (!st.ok()) return st;
        st = dev.alloc_unwired_shared(align_u64(p->k_layer_bytes_ * p->num_dsa_total_, 16384u), &p->v_slab_buf_);
        if (!st.ok()) return st;
        st = dev.alloc_unwired_shared(align_u64(p->ik_layer_bytes_ * p->num_dsa_total_, 16384u), &p->ik_slab_buf_);
        if (!st.ok()) return st;
    }

    const uint64_t pt_bytes = align_u64(uint64_t(max_slots) * p->max_pages_per_slot_ * sizeof(int32_t), 256u);
    Status st = dev.alloc_shared(pt_bytes, 128u, &p->page_table_buf_);
    if (!st.ok()) return st;
    std::memset(p->page_table_buf_.host_ptr, 0xFF, static_cast<size_t>(pt_bytes));

    p->slots_.resize(max_slots);
    for (uint32_t s = 0; s < max_slots; ++s) {
        p->slots_[s].cur = static_cast<int32_t>(s);
        p->slots_[s].spec.resize(spec_records_per_slot);
        for (uint32_t j = 0; j < spec_records_per_slot; ++j) {
            p->slots_[s].spec[j] = static_cast<int32_t>(max_slots + s * spec_records_per_slot + j);
        }
        p->slots_[s].pages.reserve(p->max_pages_per_slot_);
    }

    p->free_pages_.reserve(p->num_pages_);
    for (uint32_t i = 0; i < p->num_pages_; ++i) {
        p->free_pages_.push_back(static_cast<int32_t>(p->num_pages_ - 1u - i));
    }

    *out = std::move(p);
    return Status::Ok();
}

Status NcStatePool::acquire_any_slot(uint32_t* out_slot) {
    if (out_slot == nullptr) return Status::Err(ErrorCode::InvalidArgument, "acquire_any_slot: null out");
    for (uint32_t s = 0; s < max_slots_; ++s) {
        if (!slots_[s].active) {
            slots_[s].active      = true;
            slots_[s].state_valid = false;
            slots_[s].seq_len     = 0;
            slots_[s].pages.clear();
            *out_slot = s;
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::Busy, "NcStatePool: no free sequence slots");
}

void NcStatePool::release_pages(Slot& s) noexcept {
    for (int32_t pid : s.pages) {
        free_pages_.push_back(pid);
    }
    s.pages.clear();
}

void NcStatePool::free_slot(uint32_t slot) noexcept {
    if (slot >= max_slots_) return;
    Slot& s = slots_[slot];
    release_pages(s);
    s.active      = false;
    s.state_valid = false;
    s.seq_len     = 0;
    auto* pt = static_cast<int32_t*>(page_table_buf_.host_ptr);
    if (pt != nullptr) {
        std::memset(pt + static_cast<size_t>(slot) * max_pages_per_slot_, 0xFF,
                    static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t));
    }
}

void NcStatePool::reset_slot(uint32_t slot) noexcept {
    if (slot >= max_slots_) return;
    Slot& s = slots_[slot];
    release_pages(s);
    s.state_valid = false;
    s.seq_len     = 0;
    auto* pt = static_cast<int32_t*>(page_table_buf_.host_ptr);
    if (pt != nullptr) {
        std::memset(pt + static_cast<size_t>(slot) * max_pages_per_slot_, 0xFF,
                    static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t));
    }
}

bool NcStatePool::slot_active(uint32_t slot) const noexcept {
    return slot < max_slots_ && slots_[slot].active;
}

uint32_t NcStatePool::seq_len(uint32_t slot) const noexcept {
    return slot < max_slots_ ? slots_[slot].seq_len : 0u;
}

Status NcStatePool::ensure_capacity(uint32_t slot, uint32_t target_len) {
    if (slot >= max_slots_ || !slots_[slot].active) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::ensure_capacity: inactive slot");
    }
    if (target_len > max_model_len_) {
        return Status::Err(ErrorCode::ContextOverflow, "NcStatePool::ensure_capacity: exceeds max_model_len");
    }
    Slot& s = slots_[slot];
    const uint32_t need = (target_len + page_tokens_ - 1u) / page_tokens_;
    auto* pt = static_cast<int32_t*>(page_table_buf_.host_ptr) + static_cast<size_t>(slot) * max_pages_per_slot_;
    while (s.pages.size() < need) {
        if (free_pages_.empty()) {
            return Status::Err(ErrorCode::OutOfMemory, "NcStatePool: KV page pool exhausted");
        }
        const int32_t pid = free_pages_.back();
        free_pages_.pop_back();
        pt[s.pages.size()] = pid;
        s.pages.push_back(pid);
    }
    return Status::Ok();
}

int32_t NcStatePool::state_in_record(uint32_t slot) const noexcept {
    if (slot >= max_slots_ || !slots_[slot].state_valid) return -1;
    return slots_[slot].cur;
}

int32_t NcStatePool::current_record(uint32_t slot) const noexcept {
    return slot < max_slots_ ? slots_[slot].cur : -1;
}

int32_t NcStatePool::spec_record(uint32_t slot, uint32_t j) const noexcept {
    if (slot >= max_slots_ || j >= slots_[slot].spec.size()) return -1;
    return slots_[slot].spec[j];
}

void NcStatePool::commit_tokens(uint32_t slot, uint32_t new_len) noexcept {
    if (slot >= max_slots_) return;
    slots_[slot].seq_len     = new_len;
    slots_[slot].state_valid = (new_len > 0);
}

void NcStatePool::accept_spec(uint32_t slot, uint32_t new_len, uint32_t accepted_rows) noexcept {
    if (slot >= max_slots_) return;
    Slot& s = slots_[slot];
    if (accepted_rows >= 2u && (accepted_rows - 2u) < s.spec.size()) {
        std::swap(s.cur, s.spec[accepted_rows - 2u]);
    }
    s.seq_len     = new_len;
    s.state_valid = (new_len > 0);
}

size_t NcStatePool::prefix_snapshot_bytes(uint32_t n_tokens) const noexcept {
    if (n_tokens == 0u || n_tokens > max_model_len_ || page_tokens_ == 0u || (n_tokens % page_tokens_) != 0u) {
        return 0u;
    }
    const size_t n_pages         = n_tokens / page_tokens_;
    const size_t gdp_state_bytes = (num_gdp_ > 0u) ? size_t(gdp_state_rec_floats_) * sizeof(float) : 0u;
    const size_t gdp_conv_bytes  = (num_gdp_ > 0u) ? size_t(gdp_conv_rec_elems_) * sizeof(uint16_t) : 0u;
    const size_t k_page_bytes    = size_t(page_tokens_) * dsa_head_dim_ * sizeof(uint16_t);
    const size_t ik_page_bytes   = size_t(page_tokens_) * idx_head_dim_ * sizeof(uint16_t);
    const size_t dsa_bytes       = size_t(num_dsa_total_) * n_pages * (2u * k_page_bytes + ik_page_bytes);
    return gdp_state_bytes + gdp_conv_bytes + dsa_bytes;
}

Status NcStatePool::export_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<uint8_t> out) const {
    if (slot >= max_slots_ || !slots_[slot].active || !slots_[slot].state_valid) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: invalid/uncommitted slot");
    }
    const size_t want = prefix_snapshot_bytes(n_tokens);
    if (want == 0u || slots_[slot].seq_len != n_tokens) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "NcStatePool::export_prefix_snapshot: n_tokens must be page-aligned and match seq_len");
    }
    if (out.size() != want) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: buffer size mismatch");
    }
    const Slot&    s       = slots_[slot];
    const uint32_t n_pages = n_tokens / page_tokens_;
    if (s.pages.size() < n_pages) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: insufficient slot pages");
    }

    uint8_t* dst = out.data();
    if (num_gdp_ > 0u) {
        const size_t ssm_bytes  = size_t(gdp_state_rec_floats_) * sizeof(float);
        const size_t conv_bytes = size_t(gdp_conv_rec_elems_) * sizeof(uint16_t);
        const auto*  ssm_src    = static_cast<const uint8_t*>(gdp_state_buf_.host_ptr) + size_t(s.cur) * ssm_bytes;
        const auto*  conv_src   = static_cast<const uint8_t*>(gdp_conv_buf_.host_ptr) + size_t(s.cur) * conv_bytes;
        std::memcpy(dst, ssm_src, ssm_bytes);
        dst += ssm_bytes;
        std::memcpy(dst, conv_src, conv_bytes);
        dst += conv_bytes;
    }

    if (num_dsa_total_ > 0u) {
        const size_t k_page_bytes  = size_t(page_tokens_) * dsa_head_dim_ * sizeof(uint16_t);
        const size_t ik_page_bytes = size_t(page_tokens_) * idx_head_dim_ * sizeof(uint16_t);
        const auto*  k_base        = static_cast<const uint8_t*>(k_slab_buf_.host_ptr);
        const auto*  v_base        = static_cast<const uint8_t*>(v_slab_buf_.host_ptr);
        const auto*  ik_base       = static_cast<const uint8_t*>(ik_slab_buf_.host_ptr);
        for (uint32_t d = 0; d < num_dsa_total_; ++d) {
            const uint8_t* kl  = k_base + uint64_t(d) * k_layer_bytes_;
            const uint8_t* vl  = v_base + uint64_t(d) * k_layer_bytes_;
            const uint8_t* ikl = ik_base + uint64_t(d) * ik_layer_bytes_;
            for (uint32_t p = 0; p < n_pages; ++p) {
                const uint32_t pid = static_cast<uint32_t>(s.pages[p]);
                std::memcpy(dst, kl + size_t(pid) * k_page_bytes, k_page_bytes);
                dst += k_page_bytes;
                std::memcpy(dst, vl + size_t(pid) * k_page_bytes, k_page_bytes);
                dst += k_page_bytes;
                std::memcpy(dst, ikl + size_t(pid) * ik_page_bytes, ik_page_bytes);
                dst += ik_page_bytes;
            }
        }
    }
    return Status::Ok();
}

Status NcStatePool::import_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<const uint8_t> data) {
    if (slot >= max_slots_ || !slots_[slot].active) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::import_prefix_snapshot: inactive slot");
    }
    const size_t want = prefix_snapshot_bytes(n_tokens);
    if (want == 0u || data.size() != want) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "NcStatePool::import_prefix_snapshot: invalid n_tokens or payload size");
    }

    reset_slot(slot);
    Status st = ensure_capacity(slot, n_tokens);
    if (!st.ok()) {
        reset_slot(slot);
        return st;
    }

    Slot&          s       = slots_[slot];
    const uint32_t n_pages = n_tokens / page_tokens_;
    const uint8_t* src     = data.data();

    if (num_gdp_ > 0u) {
        const size_t ssm_bytes  = size_t(gdp_state_rec_floats_) * sizeof(float);
        const size_t conv_bytes = size_t(gdp_conv_rec_elems_) * sizeof(uint16_t);
        auto*        ssm_dst    = static_cast<uint8_t*>(gdp_state_buf_.host_ptr) + size_t(s.cur) * ssm_bytes;
        auto*        conv_dst   = static_cast<uint8_t*>(gdp_conv_buf_.host_ptr) + size_t(s.cur) * conv_bytes;
        std::memcpy(ssm_dst, src, ssm_bytes);
        src += ssm_bytes;
        std::memcpy(conv_dst, src, conv_bytes);
        src += conv_bytes;
    }

    if (num_dsa_total_ > 0u) {
        const size_t k_page_bytes  = size_t(page_tokens_) * dsa_head_dim_ * sizeof(uint16_t);
        const size_t ik_page_bytes = size_t(page_tokens_) * idx_head_dim_ * sizeof(uint16_t);
        auto*        k_base        = static_cast<uint8_t*>(k_slab_buf_.host_ptr);
        auto*        v_base        = static_cast<uint8_t*>(v_slab_buf_.host_ptr);
        auto*        ik_base       = static_cast<uint8_t*>(ik_slab_buf_.host_ptr);
        for (uint32_t d = 0; d < num_dsa_total_; ++d) {
            uint8_t* kl  = k_base + uint64_t(d) * k_layer_bytes_;
            uint8_t* vl  = v_base + uint64_t(d) * k_layer_bytes_;
            uint8_t* ikl = ik_base + uint64_t(d) * ik_layer_bytes_;
            for (uint32_t p = 0; p < n_pages; ++p) {
                const uint32_t pid = static_cast<uint32_t>(s.pages[p]);
                std::memcpy(kl + size_t(pid) * k_page_bytes, src, k_page_bytes);
                src += k_page_bytes;
                std::memcpy(vl + size_t(pid) * k_page_bytes, src, k_page_bytes);
                src += k_page_bytes;
                std::memcpy(ikl + size_t(pid) * ik_page_bytes, src, ik_page_bytes);
                src += ik_page_bytes;
            }
        }
    }

    commit_tokens(slot, n_tokens);
    return Status::Ok();
}

void NcStatePool::clear_dsa_layer_range(uint32_t slot,
                                        uint32_t dsa_ordinal,
                                        uint32_t pos_begin,
                                        uint32_t pos_end) noexcept {
    if (slot >= max_slots_ || !slots_[slot].active || dsa_ordinal >= num_dsa_total_ ||
        pos_begin >= pos_end || !k_slab_buf_.valid()) {
        return;
    }
    const Slot&  s      = slots_[slot];
    const size_t k_row  = size_t(dsa_head_dim_) * sizeof(uint16_t);
    const size_t ik_row = size_t(idx_head_dim_) * sizeof(uint16_t);
    uint8_t*     kl     = static_cast<uint8_t*>(k_slab_buf_.host_ptr) + uint64_t(dsa_ordinal) * k_layer_bytes_;
    uint8_t*     vl     = static_cast<uint8_t*>(v_slab_buf_.host_ptr) + uint64_t(dsa_ordinal) * k_layer_bytes_;
    uint8_t*     ikl    = static_cast<uint8_t*>(ik_slab_buf_.host_ptr) + uint64_t(dsa_ordinal) * ik_layer_bytes_;

    uint32_t pos = pos_begin;
    while (pos < pos_end) {
        const uint32_t pidx = pos / page_tokens_;
        const uint32_t poff = pos % page_tokens_;
        const uint32_t span = std::min<uint32_t>(page_tokens_ - poff, pos_end - pos);
        if (pidx < s.pages.size() && s.pages[pidx] >= 0) {
            const size_t row0 = size_t(static_cast<uint32_t>(s.pages[pidx])) * page_tokens_ + poff;
            std::memset(kl + row0 * k_row, 0, size_t(span) * k_row);
            std::memset(vl + row0 * k_row, 0, size_t(span) * k_row);
            std::memset(ikl + row0 * ik_row, 0, size_t(span) * ik_row);
        }
        pos += span;
    }
}

int32_t NcStatePool::slot_page_id(uint32_t slot, uint32_t logical_page) const noexcept {
    if (slot >= max_slots_ || logical_page >= slots_[slot].pages.size()) return -1;
    return slots_[slot].pages[logical_page];
}

BufferView NcStatePool::gdp_state_layer(uint32_t gdp_ordinal) const noexcept {
    if (gdp_ordinal >= num_gdp_ || !gdp_state_buf_.valid()) return {};
    const uint64_t off = uint64_t(gdp_ordinal) * gdp_state_layer_floats_ * 4u;
    return gdp_state_buf_.view(off, gdp_state_buf_.size - off);
}

BufferView NcStatePool::gdp_conv_layer(uint32_t gdp_ordinal) const noexcept {
    if (gdp_ordinal >= num_gdp_ || !gdp_conv_buf_.valid()) return {};
    const uint64_t off = uint64_t(gdp_ordinal) * gdp_conv_layer_elems_ * 2u;
    return gdp_conv_buf_.view(off, gdp_conv_buf_.size - off);
}

NcDsaLayerView NcStatePool::dsa_layer(uint32_t dsa_ordinal) const noexcept {
    NcDsaLayerView v{};
    if (dsa_ordinal >= num_dsa_total_ || !k_slab_buf_.valid()) return v;
    v.k_slab  = k_slab_buf_.view(uint64_t(dsa_ordinal) * k_layer_bytes_, k_layer_bytes_);
    v.v_slab  = v_slab_buf_.view(uint64_t(dsa_ordinal) * k_layer_bytes_, k_layer_bytes_);
    v.ik_slab = ik_slab_buf_.view(uint64_t(dsa_ordinal) * ik_layer_bytes_, ik_layer_bytes_);
    return v;
}

} // namespace dynamo::nemochonk

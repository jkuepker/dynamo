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
                           std::unique_ptr<NcStatePool>* out,
                           const NcPoolOptions& opts) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::create: null out");
    if (max_slots == 0 || max_model_len == 0 || page_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::create: zero capacity");
    }

    std::unique_ptr<NcStatePool> p(new NcStatePool());
    p->opts_               = opts;
    p->opts_.factor_tape   = opts.factor_tape && spec_records_per_slot > 0 && cfg.num_gdp > 0;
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

    // 1. GDP recurrent state & conv buffers (unwired demand-paged; +1 dedicated mid-pass checkpoint record)
    if (p->num_gdp_ > 0) {
        p->gdp_state_layer_floats_ = align_u32(cfg.gdp_v_heads * kGdpDv * kGdpDk, 64u);
        p->gdp_state_rec_floats_   = p->gdp_state_layer_floats_ * p->num_gdp_;
        const uint64_t ssm_base    = p->opts_.factor_tape ? max_slots : p->total_records_;
        const uint64_t ssm_records = ssm_base + 1u;
        p->ckpt_ssm_rec_           = static_cast<int32_t>(ssm_base);
        const uint64_t ssm_bytes   = ssm_records * p->gdp_state_rec_floats_ * 4u;
        Status st = dev.alloc_unwired_shared(align_u64(ssm_bytes, 16384u), &p->gdp_state_buf_);
        if (!st.ok()) return st;

        p->gdp_conv_layer_elems_ = align_u32((cfg.gdp_conv_kernel - 1u) * cfg.gdp_conv_channels(), 128u);
        p->gdp_conv_rec_elems_   = p->gdp_conv_layer_elems_ * p->num_gdp_;
        const uint64_t conv_records = uint64_t(p->total_records_) + 1u;
        p->ckpt_conv_rec_           = static_cast<int32_t>(p->total_records_);
        const uint64_t conv_bytes   = conv_records * p->gdp_conv_rec_elems_ * 2u;
        st = dev.alloc_unwired_shared(align_u64(conv_bytes, 16384u), &p->gdp_conv_buf_);
        if (!st.ok()) return st;

        if (p->opts_.factor_tape) {
            // Two banks per slot: a verify step writes one while it replays the other.
            const uint32_t reflections = cfg.gdp_v_heads * cfg.gdp_householder;
            p->tape_row_elems_   = align_u32(reflections * (kGdpDk + kGdpDv + 1u) + cfg.gdp_v_heads, 64u);
            p->tape_layer_bytes_ = align_u64(uint64_t(max_slots) * 2u * spec_records_per_slot *
                                                 p->tape_row_elems_ * 2u, 256u);
            st = dev.alloc_unwired_shared(align_u64(p->tape_layer_bytes_ * p->num_gdp_, 16384u), &p->tape_buf_);
            if (!st.ok()) return st;
        }
    }

    // 2. DSA paged BF16 KV + IK pool (unwired demand-paged)
    const uint64_t per_page_bytes =
        uint64_t(std::max<uint32_t>(1u, p->num_dsa_total_)) * uint64_t(page_tokens) *
        (2ull * p->dsa_head_dim_ + p->idx_head_dim_) * 2ull;
    const uint64_t min_pages = std::max<uint64_t>(4u, p->max_pages_per_slot_);
    uint64_t target_pages = min_pages;
    if (kv_budget_bytes == 0 && opts.pages_for_two_slots) {
        // Room for two full-length sequences, at most 1024 pages unless one sequence alone needs more.
        const uint64_t per_slot = p->max_pages_per_slot_;
        target_pages = std::max(min_pages, std::min<uint64_t>(1024u, per_slot * std::min<uint32_t>(max_slots, 2u)));
    }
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

    p->page_refs_.assign(p->num_pages_, 0u);
    p->free_pages_.reserve(p->num_pages_);
    for (uint32_t i = 0; i < p->num_pages_; ++i) {
        p->free_pages_.push_back(static_cast<int32_t>(p->num_pages_ - 1u - i));
    }

    *out = std::move(p);
    return Status::Ok();
}

uint32_t NcStatePool::free_pages() const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return static_cast<uint32_t>(free_pages_.size());
}

Status NcStatePool::acquire_any_slot(uint32_t* out_slot) {
    if (out_slot == nullptr) return Status::Err(ErrorCode::InvalidArgument, "acquire_any_slot: null out");
    std::lock_guard<std::mutex> lk(snap_mu_);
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

void NcStatePool::release_pages_locked(Slot& s) noexcept {
    for (int32_t pid : s.pages) release_page_locked(pid);
    s.pages.clear();
    s.replay = 0;
}

void NcStatePool::reset_slot_locked(uint32_t slot) noexcept {
    if (slot >= max_slots_) return;
    Slot& s = slots_[slot];
    release_pages_locked(s);
    s.state_valid = false;
    s.seq_len     = 0;
    auto* pt = static_cast<int32_t*>(page_table_buf_.host_ptr);
    if (pt != nullptr) {
        std::memset(pt + static_cast<size_t>(slot) * max_pages_per_slot_, 0xFF,
                    static_cast<size_t>(max_pages_per_slot_) * sizeof(int32_t));
    }
}

void NcStatePool::free_slot(uint32_t slot) noexcept {
    if (slot >= max_slots_) return;
    std::lock_guard<std::mutex> lk(snap_mu_);
    reset_slot_locked(slot);
    slots_[slot].active = false;
}

void NcStatePool::reset_slot(uint32_t slot) noexcept {
    if (slot >= max_slots_) return;
    std::lock_guard<std::mutex> lk(snap_mu_);
    reset_slot_locked(slot);
}

bool NcStatePool::slot_active(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return slot < max_slots_ && slots_[slot].active;
}

uint32_t NcStatePool::seq_len(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return slot < max_slots_ ? slots_[slot].seq_len : 0u;
}

Status NcStatePool::ensure_capacity_locked(uint32_t slot, uint32_t target_len) {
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
        const int32_t pid = alloc_page_locked();
        if (pid < 0) {
            return Status::Err(ErrorCode::OutOfMemory, "NcStatePool: KV page pool exhausted");
        }
        pt[s.pages.size()] = pid;
        s.pages.push_back(pid);
    }
    return Status::Ok();
}

Status NcStatePool::ensure_capacity(uint32_t slot, uint32_t target_len) {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return ensure_capacity_locked(slot, target_len);
}

Status NcStatePool::ensure_writable(uint32_t slot, uint32_t pos_begin, uint32_t pos_end) {
    std::lock_guard<std::mutex> lk(snap_mu_);
    Status st = ensure_capacity_locked(slot, pos_end);
    if (!st.ok() || pos_begin >= pos_end) return st;
    Slot& s = slots_[slot];
    for (uint32_t p = pos_begin / page_tokens_; p <= (pos_end - 1u) / page_tokens_; ++p) {
        const int32_t old = s.pages[p];
        if (old < 0 || static_cast<size_t>(old) >= page_refs_.size()) {
            return Status::Err(ErrorCode::BackendError, "NcStatePool::ensure_writable: corrupt page id");
        }
        if (page_refs_[static_cast<size_t>(old)] <= 1u) continue;
        const int32_t pid = alloc_page_locked();
        if (pid < 0) return Status::Err(ErrorCode::OutOfMemory, "NcStatePool: KV page pool exhausted");
        // alloc_page_locked may have evicted the last other owner; the copy is then redundant but still correct.
        copy_page(old, pid);
        s.pages[p]        = pid;
        page_row(slot)[p] = pid;
        release_page_locked(old);
    }
    return Status::Ok();
}

int32_t* NcStatePool::page_row(uint32_t slot) const noexcept {
    return static_cast<int32_t*>(page_table_buf_.host_ptr) + static_cast<size_t>(slot) * max_pages_per_slot_;
}

int32_t NcStatePool::alloc_page_locked() {
    while (free_pages_.empty() && evict_one_locked(nullptr)) {}
    if (free_pages_.empty()) return -1;
    const int32_t pid = free_pages_.back();
    free_pages_.pop_back();
    if (pid < 0 || static_cast<size_t>(pid) >= page_refs_.size()) return -1;
    page_refs_[static_cast<size_t>(pid)] = 1u;
    return pid;
}

void NcStatePool::release_page_locked(int32_t pid) noexcept {
    if (pid < 0 || static_cast<size_t>(pid) >= page_refs_.size()) return;
    uint32_t& refs = page_refs_[static_cast<size_t>(pid)];
    if (refs > 0u && --refs == 0u) free_pages_.push_back(pid);
}

int32_t NcStatePool::alloc_page() {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return alloc_page_locked();
}

void NcStatePool::release_page(int32_t pid) noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    release_page_locked(pid);
}

void NcStatePool::copy_page(int32_t src, int32_t dst) noexcept {
    const size_t k_page  = size_t(page_tokens_) * dsa_head_dim_ * sizeof(uint16_t);
    const size_t ik_page = size_t(page_tokens_) * idx_head_dim_ * sizeof(uint16_t);
    auto copy = [&](const MetalBuffer& buf, uint64_t layer_bytes, size_t page_bytes) {
        for (uint32_t d = 0; d < num_dsa_total_; ++d) {
            uint8_t* base = static_cast<uint8_t*>(buf.host_ptr) + uint64_t(d) * layer_bytes;
            std::memcpy(base + size_t(dst) * page_bytes, base + size_t(src) * page_bytes, page_bytes);
        }
    };
    copy(k_slab_buf_, k_layer_bytes_, k_page);
    copy(v_slab_buf_, k_layer_bytes_, k_page);
    copy(ik_slab_buf_, ik_layer_bytes_, ik_page);
}

int32_t NcStatePool::current_record_locked(uint32_t slot) const noexcept {
    return slot < max_slots_ ? slots_[slot].cur : -1;
}

int32_t NcStatePool::gdp_record_locked(uint32_t slot) const noexcept {
    if (slot >= max_slots_) return -1;
    return opts_.factor_tape ? static_cast<int32_t>(slot) : current_record_locked(slot);
}

int32_t NcStatePool::gdp_record(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return gdp_record_locked(slot);
}

int32_t NcStatePool::gdp_in_record(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (slot >= max_slots_ || !slots_[slot].state_valid) return -1;
    return gdp_record_locked(slot);
}

int32_t NcStatePool::tape_write_row(uint32_t slot, uint32_t j) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (!opts_.factor_tape || slot >= max_slots_ || j >= spec_per_slot_) return -1;
    return static_cast<int32_t>((slot * 2u + (slots_[slot].tape_bank ^ 1u)) * spec_per_slot_ + j);
}

int32_t NcStatePool::replay_row0(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (slot >= max_slots_) return -1;
    return static_cast<int32_t>((slot * 2u + slots_[slot].tape_bank) * spec_per_slot_);
}

uint32_t NcStatePool::replay_count(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return slot < max_slots_ ? slots_[slot].replay : 0u;
}

void NcStatePool::replay_done(uint32_t slot) noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (slot < max_slots_) slots_[slot].replay = 0u;
}

BufferView NcStatePool::tape_layer(uint32_t gdp_ordinal) const noexcept {
    if (!tape_buf_.valid() || gdp_ordinal >= num_gdp_) return {};
    return tape_buf_.view(uint64_t(gdp_ordinal) * tape_layer_bytes_, tape_layer_bytes_);
}

int32_t NcStatePool::state_in_record(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (slot >= max_slots_ || !slots_[slot].state_valid) return -1;
    return slots_[slot].cur;
}

int32_t NcStatePool::current_record(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return current_record_locked(slot);
}

int32_t NcStatePool::spec_record(uint32_t slot, uint32_t j) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (slot >= max_slots_ || j >= slots_[slot].spec.size()) return -1;
    return slots_[slot].spec[j];
}

void NcStatePool::commit_tokens_locked(uint32_t slot, uint32_t new_len) noexcept {
    if (slot >= max_slots_) return;
    slots_[slot].seq_len     = new_len;
    slots_[slot].state_valid = (new_len > 0);
}

void NcStatePool::commit_tokens(uint32_t slot, uint32_t new_len) noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    commit_tokens_locked(slot, new_len);
}

void NcStatePool::accept_spec(uint32_t slot, uint32_t new_len, uint32_t accepted_rows) noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (slot >= max_slots_) return;
    Slot& s = slots_[slot];
    if (accepted_rows >= 2u && (accepted_rows - 2u) < s.spec.size()) {
        std::swap(s.cur, s.spec[accepted_rows - 2u]);
        if (opts_.factor_tape) {
            s.tape_bank ^= 1u;
            s.replay = accepted_rows - 1u;
        }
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

Status NcStatePool::export_prefix_snapshot_from_locked(uint32_t slot, uint32_t n_tokens,
                                                       int32_t ssm_rec, int32_t conv_rec,
                                                       bool exact_len, std::span<uint8_t> out) const {
    if (slot >= max_slots_ || !slots_[slot].active || !slots_[slot].state_valid) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: invalid/uncommitted slot");
    }
    if (exact_len && slots_[slot].replay != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: replay pending");
    }
    const size_t want = prefix_snapshot_bytes(n_tokens);
    const bool len_ok = exact_len ? (slots_[slot].seq_len == n_tokens) : (n_tokens <= slots_[slot].seq_len);
    if (want == 0u || !len_ok) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "NcStatePool::export_prefix_snapshot: n_tokens must be page-aligned and within seq_len");
    }
    if (out.size() != want) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: buffer size mismatch");
    }
    const Slot&    s       = slots_[slot];
    const uint32_t n_pages = n_tokens / page_tokens_;
    if (s.pages.size() < n_pages) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: insufficient slot pages");
    }
    if (num_dsa_total_ > 0u) {
        if (!k_slab_buf_.valid() || !v_slab_buf_.valid() || !ik_slab_buf_.valid() ||
            k_slab_buf_.host_ptr == nullptr || v_slab_buf_.host_ptr == nullptr || ik_slab_buf_.host_ptr == nullptr) {
            return Status::Err(ErrorCode::BackendError, "NcStatePool::export_prefix_snapshot: invalid DSA slab");
        }
        for (uint32_t p = 0; p < n_pages; ++p) {
            if (s.pages[p] < 0 || static_cast<size_t>(s.pages[p]) >= num_pages_) {
                return Status::Err(ErrorCode::BackendError,
                                   "NcStatePool::export_prefix_snapshot: corrupt page id");
            }
        }
    }

    uint8_t* dst = out.data();
    copy_state_records_out(ssm_rec, conv_rec, dst);
    dst += state_bytes();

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

Status NcStatePool::export_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<uint8_t> out) const {
    if (slot >= max_slots_) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: invalid slot");
    }
    std::lock_guard<std::mutex> lk(snap_mu_);
    return export_prefix_snapshot_from_locked(slot, n_tokens, gdp_record_locked(slot), slots_[slot].cur,
                                              /*exact_len=*/true, out);
}

Status NcStatePool::export_checkpoint_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<uint8_t> out) const {
    if (slot >= max_slots_) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::export_prefix_snapshot: invalid slot");
    }
    std::lock_guard<std::mutex> lk(snap_mu_);
    return export_prefix_snapshot_from_locked(slot, n_tokens, ckpt_ssm_rec_, ckpt_conv_rec_, /*exact_len=*/false, out);
}

Status NcStatePool::import_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<const uint8_t> data) {
    if (slot >= max_slots_) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::import_prefix_snapshot: inactive slot");
    }
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (!slots_[slot].active) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::import_prefix_snapshot: inactive slot");
    }
    const size_t want = prefix_snapshot_bytes(n_tokens);
    if (want == 0u || data.size() != want) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "NcStatePool::import_prefix_snapshot: invalid n_tokens or payload size");
    }

    reset_slot_locked(slot);
    Status st = ensure_capacity_locked(slot, n_tokens);
    if (!st.ok()) {
        reset_slot_locked(slot);
        return st;
    }

    Slot&          s       = slots_[slot];
    const uint32_t n_pages = n_tokens / page_tokens_;
    const uint8_t* src     = data.data();

    copy_state_in(s, slot, src);
    src += state_bytes();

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

    commit_tokens_locked(slot, n_tokens);
    return Status::Ok();
}

size_t NcStatePool::state_bytes() const noexcept {
    return size_t(gdp_state_rec_floats_) * sizeof(float) + size_t(gdp_conv_rec_elems_) * sizeof(uint16_t);
}

void NcStatePool::copy_state_records_out(int32_t ssm_rec, int32_t conv_rec, uint8_t* dst) const noexcept {
    if (num_gdp_ == 0u || ssm_rec < 0 || conv_rec < 0) return;
    const size_t ssm  = size_t(gdp_state_rec_floats_) * sizeof(float);
    const size_t conv = size_t(gdp_conv_rec_elems_) * sizeof(uint16_t);
    std::memcpy(dst, static_cast<const uint8_t*>(gdp_state_buf_.host_ptr) + size_t(ssm_rec) * ssm, ssm);
    std::memcpy(dst + ssm, static_cast<const uint8_t*>(gdp_conv_buf_.host_ptr) + size_t(conv_rec) * conv, conv);
}

void NcStatePool::copy_state_out(const Slot& s, uint32_t slot, uint8_t* dst) const noexcept {
    copy_state_records_out(gdp_record_locked(slot), s.cur, dst);
}

void NcStatePool::copy_state_in(const Slot& s, uint32_t slot, const uint8_t* src) noexcept {
    if (num_gdp_ == 0u) return;
    const size_t ssm  = size_t(gdp_state_rec_floats_) * sizeof(float);
    const size_t conv = size_t(gdp_conv_rec_elems_) * sizeof(uint16_t);
    std::memcpy(static_cast<uint8_t*>(gdp_state_buf_.host_ptr) + size_t(gdp_record_locked(slot)) * ssm, src, ssm);
    std::memcpy(static_cast<uint8_t*>(gdp_conv_buf_.host_ptr) + size_t(s.cur) * conv, src + ssm, conv);
}

// ---------------------------------------------------------------------------------------------------------
// In-memory snapshots
// ---------------------------------------------------------------------------------------------------------
NcStatePool::Snapshot* NcStatePool::find_exact_locked(std::span<const int32_t> tokens) noexcept {
    for (auto& e : snaps_) {
        if (e->tokens.size() == tokens.size() && std::equal(tokens.begin(), tokens.end(), e->tokens.begin())) {
            return e.get();
        }
    }
    return nullptr;
}

void NcStatePool::erase_snapshot_locked(size_t i) noexcept {
    for (int32_t pid : snaps_[i]->pages) release_page_locked(pid);
    snap_bytes_ -= snaps_[i]->bytes();
    snaps_.erase(snaps_.begin() + static_cast<std::ptrdiff_t>(i));
}

bool NcStatePool::evict_one_locked(const Snapshot* keep) noexcept {
    size_t victim = snaps_.size();
    for (size_t i = 0; i < snaps_.size(); ++i) {
        if (snaps_[i].get() == keep) continue;
        if (victim == snaps_.size() || snaps_[i]->pinned < snaps_[victim]->pinned ||
            (snaps_[i]->pinned == snaps_[victim]->pinned && snaps_[i]->tick < snaps_[victim]->tick)) {
            victim = i;
        }
    }
    if (victim == snaps_.size()) return false;
    erase_snapshot_locked(victim);
    ++snap_evictions_;
    return true;
}

// Unpins least-recently-used entries until pinned bytes and pinned pages fit their share.
void NcStatePool::enforce_pin_share_locked(const Snapshot* keep) noexcept {
    for (;;) {
        uint64_t  bytes = 0, pages = 0;
        Snapshot* lru = nullptr;
        Snapshot* own = nullptr;
        for (auto& e : snaps_) {
            if (!e->pinned) continue;
            bytes += e->bytes();
            pages += e->pages.size();
            if (e.get() == keep) own = e.get();
            else if (lru == nullptr || e->tick < lru->tick) lru = e.get();
        }
        if (double(bytes) <= opts_.max_pinned_fraction * double(opts_.snapshot_ram_bytes) &&
            double(pages) <= opts_.max_pinned_fraction * double(num_pages_)) {
            return;
        }
        Snapshot* drop = lru != nullptr ? lru : own;
        if (drop == nullptr) return;
        drop->pinned = false;
    }
}

Status NcStatePool::capture_snapshot_from_locked(uint32_t slot, std::span<const int32_t> tokens,
                                                 int32_t ssm_rec, int32_t conv_rec, bool exact_len,
                                                 const armature::cache::RecurrentEntryMeta& meta, bool pinned) {
    if (!snapshots_enabled() || slot >= max_slots_) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::capture_snapshot: slot is not at a page boundary");
    }
    const Slot& s = slots_[slot];
    const bool size_ok = tokens.size() > 0u && tokens.size() <= max_model_len_;
    const uint32_t n = size_ok ? static_cast<uint32_t>(tokens.size()) : 0u;
    const bool len_ok = exact_len ? (s.seq_len == n) : (n <= s.seq_len);
    if (!s.active || !s.state_valid || (exact_len && s.replay != 0u) ||
        !size_ok || (n % page_tokens_) != 0u || !len_ok) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::capture_snapshot: slot is not at a page boundary");
    }
    const uint32_t n_pages = n / page_tokens_;
    if (s.pages.size() < n_pages) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::capture_snapshot: insufficient slot pages");
    }
    auto e = std::make_unique<Snapshot>();
    e->tokens.assign(tokens.begin(), tokens.end());
    e->state.resize(state_bytes());
    copy_state_records_out(ssm_rec, conv_rec, e->state.data());
    e->pages.assign(s.pages.begin(), s.pages.begin() + n_pages);
    e->meta = meta;

    if (e->bytes() > opts_.snapshot_ram_bytes) return Status::Ok();  // can never fit
    for (int32_t pid : e->pages) {
        if (pid < 0 || static_cast<size_t>(pid) >= page_refs_.size()) {
            return Status::Err(ErrorCode::BackendError, "NcStatePool::capture_snapshot: corrupt page id");
        }
    }
    for (int32_t pid : e->pages) ++page_refs_[static_cast<size_t>(pid)];
    if (Snapshot* old = find_exact_locked(tokens)) {
        pinned = pinned || old->pinned;
        for (size_t i = 0; i < snaps_.size(); ++i) {
            if (snaps_[i].get() == old) {
                erase_snapshot_locked(i);
                break;
            }
        }
    }
    e->pinned = pinned;
    e->tick   = ++snap_tick_;
    snap_bytes_ += e->bytes();
    snaps_.push_back(std::move(e));
    const Snapshot* self = snaps_.back().get();
    if (pinned) enforce_pin_share_locked(self);
    while (snap_bytes_ > opts_.snapshot_ram_bytes && evict_one_locked(self)) {}
    return Status::Ok();
}

Status NcStatePool::capture_snapshot(uint32_t slot, std::span<const int32_t> tokens,
                                     const armature::cache::RecurrentEntryMeta& meta, bool pinned) {
    if (!snapshots_enabled() || slot >= max_slots_) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::capture_snapshot: invalid slot");
    }
    std::lock_guard<std::mutex> lk(snap_mu_);
    return capture_snapshot_from_locked(slot, tokens, gdp_record_locked(slot), slots_[slot].cur,
                                        /*exact_len=*/true, meta, pinned);
}

Status NcStatePool::capture_checkpoint_snapshot(uint32_t slot, std::span<const int32_t> tokens,
                                                const armature::cache::RecurrentEntryMeta& meta, bool pinned) {
    if (!snapshots_enabled() || slot >= max_slots_) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::capture_snapshot: invalid slot");
    }
    std::lock_guard<std::mutex> lk(snap_mu_);
    return capture_snapshot_from_locked(slot, tokens, ckpt_ssm_rec_, ckpt_conv_rec_, /*exact_len=*/false, meta, pinned);
}

size_t NcStatePool::find_snapshot(std::span<const int32_t> tokens, size_t max_match) const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    size_t best = 0;
    for (const auto& e : snaps_) {
        const size_t n = e->tokens.size();
        if (n > best && n <= max_match && n <= tokens.size() &&
            std::equal(e->tokens.begin(), e->tokens.end(), tokens.begin())) {
            best = n;
        }
    }
    return best;
}

Status NcStatePool::restore_snapshot(uint32_t slot, std::span<const int32_t> tokens,
                                     armature::cache::RecurrentEntryMeta* meta, bool* pinned) {
    if (slot >= max_slots_) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::restore_snapshot: inactive slot");
    }
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (!slots_[slot].active) {
        return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::restore_snapshot: inactive slot");
    }
    Snapshot* e = find_exact_locked(tokens);
    if (e == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcStatePool::restore_snapshot: no such snapshot");
    reset_slot_locked(slot);
    Slot& s = slots_[slot];
    s.pages = e->pages;
    for (size_t p = 0; p < s.pages.size(); ++p) {
        ++page_refs_[static_cast<size_t>(s.pages[p])];
        page_row(slot)[p] = s.pages[p];
    }
    copy_state_in(s, slot, e->state.data());
    commit_tokens_locked(slot, static_cast<uint32_t>(tokens.size()));
    e->tick = ++snap_tick_;
    ++snap_hits_;
    if (meta != nullptr) *meta = e->meta;
    if (pinned != nullptr) *pinned = e->pinned;
    return Status::Ok();
}

bool NcStatePool::pin_snapshot(std::span<const int32_t> tokens) {
    std::lock_guard<std::mutex> lk(snap_mu_);
    Snapshot* e = find_exact_locked(tokens);
    if (e == nullptr) return false;
    e->pinned = true;
    e->tick   = ++snap_tick_;
    enforce_pin_share_locked(e);
    return e->pinned;
}

NcSnapshotStats NcStatePool::snapshot_stats() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    NcSnapshotStats r;
    r.hits      = snap_hits_;
    r.entries   = snaps_.size();
    r.bytes     = snap_bytes_;
    r.evictions = snap_evictions_;
    r.clear_dsa_cow_skips = clear_dsa_cow_skips_;
    for (const auto& e : snaps_) {
        if (e->pinned) r.pinned_bytes += e->bytes();
    }
    return r;
}

uint32_t NcStatePool::page_refs(int32_t page_id) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return page_id >= 0 && static_cast<uint32_t>(page_id) < num_pages_ ? page_refs_[static_cast<size_t>(page_id)] : 0u;
}

bool NcStatePool::check_invariants() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    std::vector<uint32_t> refs(num_pages_, 0u);
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < max_slots_; ++i) {
        const Slot& s = slots_[i];
        if (!s.active && !s.pages.empty()) return false;
        for (uint32_t p = 0; p < max_pages_per_slot_; ++p) {
            const int32_t want = p < s.pages.size() ? s.pages[p] : -1;
            if (page_row(i)[p] != want) return false;
            if (want >= 0) ++refs[static_cast<size_t>(want)];
        }
    }
    for (const auto& e : snaps_) {
        bytes += e->bytes();
        for (int32_t pid : e->pages) ++refs[static_cast<size_t>(pid)];
    }
    if (refs != page_refs_ || bytes != snap_bytes_) return false;
    std::vector<bool> is_free(num_pages_, false);
    for (int32_t pid : free_pages_) {
        if (is_free[static_cast<size_t>(pid)]) return false;
        is_free[static_cast<size_t>(pid)] = true;
    }
    for (uint32_t i = 0; i < num_pages_; ++i) {
        if (is_free[i] != (refs[i] == 0u)) return false;
    }
    return true;
}

void NcStatePool::clear_dsa_layer_range(uint32_t slot,
                                        uint32_t dsa_ordinal,
                                        uint32_t pos_begin,
                                        uint32_t pos_end) noexcept {
    if (slot >= max_slots_ || dsa_ordinal >= num_dsa_total_ || pos_begin >= pos_end ||
        !k_slab_buf_.valid() || !v_slab_buf_.valid() || !ik_slab_buf_.valid() ||
        k_slab_buf_.host_ptr == nullptr || v_slab_buf_.host_ptr == nullptr || ik_slab_buf_.host_ptr == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(snap_mu_);
    Slot& s = slots_[slot];
    if (!s.active) {
        return;
    }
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
        if (pidx < s.pages.size()) {
            int32_t pid = s.pages[pidx];
            if (pid >= 0 && static_cast<size_t>(pid) < num_pages_) {
                if (page_refs_[static_cast<size_t>(pid)] > 1u) {
                    const int32_t cow_pid = alloc_page_locked();
                    if (cow_pid >= 0 && static_cast<size_t>(cow_pid) < num_pages_) {
                        copy_page(pid, cow_pid);
                        s.pages[pidx]        = cow_pid;
                        page_row(slot)[pidx] = cow_pid;
                        release_page_locked(pid);
                        pid = cow_pid;
                    }
                }
                if (page_refs_[static_cast<size_t>(pid)] == 1u) {
                    const size_t row0 = size_t(static_cast<uint32_t>(pid)) * page_tokens_ + poff;
                    std::memset(kl + row0 * k_row, 0, size_t(span) * k_row);
                    std::memset(vl + row0 * k_row, 0, size_t(span) * k_row);
                    std::memset(ikl + row0 * ik_row, 0, size_t(span) * ik_row);
                } else if (page_refs_[static_cast<size_t>(pid)] > 1u) {
                    ++clear_dsa_cow_skips_;  // still shared: zeroing would corrupt the other owners
                }
            }
        }
        pos += span;
    }
}

uint64_t NcStatePool::clear_dsa_cow_skips() const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return clear_dsa_cow_skips_;
}

int32_t NcStatePool::slot_page_id(uint32_t slot, uint32_t logical_page) const noexcept {
    std::lock_guard<std::mutex> lk(snap_mu_);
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

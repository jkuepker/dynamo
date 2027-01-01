// src/models/qwen4/qwen4_weights.mm — Qwen4 weight resolution, wired-span wrapping, expert restacking, PLE
// table binding and the unwired-residency audit. See qwen4_weights.hpp for the residency model.

#include "qwen4_weights.hpp"

#include "qwen4_constants.hpp"
#include "qwen4_tensor_names.hpp"
#include "qwen4_weights_impl.hpp"

#include "format/bundle_mmap.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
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

// Container sniff (load time): "FITQ" magic => FITQ v1.0 container, anything else => `.dynamo` path.
bool path_is_fitq(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char magic[4] = {};
    const ssize_t n = ::pread(fd, magic, sizeof(magic), 0);
    ::close(fd);
    return n == 4 && std::memcmp(magic, "FITQ", 4) == 0;
}

} // namespace

Qwen4Weights::Qwen4Weights() : impl_(std::make_unique<Impl>()) {}
Qwen4Weights::~Qwen4Weights() = default;

const void* Qwen4Weights::unwired_base() const noexcept {
    if (impl_->bundle) return impl_->bundle->unwired_data_ptr();
    return impl_->unwired.empty() ? nullptr : reinterpret_cast<const void*>(impl_->unwired.front().first);
}
uint64_t Qwen4Weights::unwired_bytes() const noexcept {
    if (impl_->bundle) return impl_->bundle->unwired_mapped_bytes();
    uint64_t n = 0;
    for (const auto& r : impl_->unwired) n += r.second;
    return n;
}
const Hash256& Qwen4Weights::model_fp() const noexcept { return impl_->model_fp; }

HostMemory query_host_memory() noexcept {
    HostMemory m{};
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    if (host_page_size(host, &page) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &n) == KERN_SUCCESS) {
        m.available_bytes = (uint64_t(vs.free_count) + vs.inactive_count) * page;
        m.pressure_events = vs.compressions + vs.swapouts;
        m.ok = true;
    }
    (void)mach_port_deallocate(mach_task_self(), host);
    return m;
}

PrefaultResult Qwen4Weights::auto_prefault_unwired(const PrefaultPolicy& pol, HostMemory (*mem)() noexcept) const noexcept {
    PrefaultResult r{};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::pair<uintptr_t, uint64_t>> ranges = impl_->unwired;
    if (impl_->bundle && impl_->bundle->unwired_data_ptr() != nullptr) {
        ranges.emplace_back(reinterpret_cast<uintptr_t>(impl_->bundle->unwired_data_ptr()),
                            impl_->bundle->unwired_mapped_bytes());
    }
    for (const auto& rg : ranges) r.table_bytes += rg.second;
    if (r.table_bytes == 0 || pol.chunk_bytes == 0) return r;
    const HostMemory m0 = mem();
    r.available_before = r.available_after = m0.available_bytes;
    if (!m0.ok) {
        r.outcome = "skipped: host memory statistics unavailable";
        return r;
    }
    if (m0.available_bytes < r.table_bytes + pol.start_headroom) {
        r.outcome = "skipped: not enough free memory";
        return r;
    }
    constexpr uint64_t kPressureSlack = 1024;  // pages per chunk: background noise of an idle host
    uint64_t pressure = m0.pressure_events;
    for (const auto& [base, len] : ranges) {
        for (uint64_t off = 0; off < len; off += pol.chunk_bytes) {
            const HostMemory m = mem();
            r.available_after = m.available_bytes;
            const char* stop = !m.ok ? "stopped: host memory statistics unavailable"
                               : m.available_bytes < pol.stop_headroom ? "stopped: memory headroom reached"
                               : m.pressure_events > pressure + kPressureSlack ? "stopped: memory compression or swap active"
                                                               : nullptr;
            if (stop != nullptr) {
                r.outcome = stop;
                r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return r;
            }
            const uint64_t n = std::min(pol.chunk_bytes, len - off);
            auto* p = reinterpret_cast<uint8_t*>(base + off);
            // The mapping is MADV_RANDOM (no read-ahead): lift that for the sequential sweep only.
            (void)::madvise(p, static_cast<size_t>(n), MADV_SEQUENTIAL);
            (void)::madvise(p, static_cast<size_t>(n), MADV_WILLNEED);
            constexpr size_t kStripes = 8;
            dispatch_apply(kStripes, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t s) {
                const volatile uint8_t* q = p;
                const uint64_t lo = n / kStripes * s;
                const uint64_t hi = s + 1u == kStripes ? n : n / kStripes * (s + 1u);
                uint8_t acc = 0;
                for (uint64_t i = lo; i < hi; i += 16384u) {
                    acc = static_cast<uint8_t>(acc ^ q[i]);
                }
                if (hi > lo) acc = static_cast<uint8_t>(acc ^ q[hi - 1u]);
                (void)acc;
            });
            (void)::madvise(p, static_cast<size_t>(n), MADV_RANDOM);
            r.done_bytes += n;
            pressure = m.pressure_events;
        }
    }
    r.available_after = mem().available_bytes;
    r.outcome = "complete";
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

void Qwen4Weights::track_buffer(const MetalBuffer& buf) { impl_->track(buf); }

uint64_t Qwen4Weights::unwired_ple_bytes_in_residency_sets() const noexcept { return audit().unwired_bytes_in_residency_sets; }

ResidencyAudit Qwen4Weights::audit() const noexcept {
    ResidencyAudit a{};
    std::vector<std::pair<uintptr_t, uint64_t>> ranges = impl_->unwired;
    if (impl_->bundle && impl_->bundle->unwired_data_ptr() != nullptr && impl_->bundle->unwired_mapped_bytes() > 0) {
        ranges.emplace_back(reinterpret_cast<uintptr_t>(impl_->bundle->unwired_data_ptr()),
                            impl_->bundle->unwired_mapped_bytes());
    }
    uint64_t ul = 0;
    for (const auto& r : ranges) ul += r.second;
    a.unwired_slab_bytes = ul;
    a.wired_weight_bytes = impl_->wired_bytes;
    a.weight_spans       = static_cast<uint32_t>(impl_->spans.size());
    a.weight_shards      = impl_->weight_shards_used;
    a.bundle_unwired_buffers = impl_->bundle ? impl_->bundle->unwired_buffer_count()
                             : impl_->fitq   ? impl_->fitq->unwired_buffer_count()
                                             : 0;
    auto overlap = [&](uintptr_t p, uint64_t n) {
        for (const auto& [ub, len] : ranges) {
            const uintptr_t lo = std::max(p, ub);
            const uintptr_t hi = std::min(p + n, ub + len);
            if (hi > lo) a.unwired_bytes_in_residency_sets += hi - lo;
        }
    };
    for (const auto& [p, n] : impl_->tracked) {
        ++a.audited_buffers;
        overlap(p, n);
    }
    if (impl_->sidecar) {
        // The MTP sidecar's own wrapped spans (FP8 `.dynamo`) are audited against THIS bundle's unwired ranges too.
        for (const auto& [p, n] : impl_->sidecar->impl_->tracked) {
            ++a.audited_buffers;
            overlap(p, n);
        }
        const ResidencyAudit s = impl_->sidecar->audit();
        a.unwired_bytes_in_residency_sets += s.unwired_bytes_in_residency_sets;
        a.bundle_unwired_buffers += s.bundle_unwired_buffers;
        a.wired_weight_bytes += s.wired_weight_bytes;
        a.weight_spans += s.weight_spans;
    }
    // Any BundleMmap unwired wrapper would sit in the device's residency bookkeeping: count it as fully exposed.
    if (a.bundle_unwired_buffers != 0) a.unwired_bytes_in_residency_sets += ul;
    return a;
}

Status Qwen4Weights::load(MetalDevice& device, const std::string& bundle_path, const Qwen4Config& c,
                          const WeightLoadOptions& opts, std::unique_ptr<Qwen4Weights>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "Qwen4Weights::load: null out");
    if (!opts.mtp_only && path_is_fitq(bundle_path)) return load_fitq(device, bundle_path, c, opts, out);
    std::unique_ptr<Qwen4Weights> w(new Qwen4Weights());
    Impl& I = *w->impl_;

    BundleLoadOptions bo{};
    bo.verify_xxh64_checksums = opts.verify_checksums;
    bo.require_nonzero_blake3 = false;
    bo.wire_weights_on_start  = false;          // nothing is wrapped without a device; we wire our own spans
    bo.prefault_unwired       = opts.prefault_unwired;
    QW4W_TRY(BundleMmap::load(bundle_path, /*device=*/nullptr, bo, &I.bundle));
    const BundleInfo& info = I.bundle->info();
    if (info.family != ModelFamily::Qwen4 || info.format_version != kDynamoFormatVersionV2) {
        return werr("bundle is not a Qwen4 .dynamo v2 bundle");
    }
    I.model_fp = info.model_fp;
    if (I.bundle->unwired_buffer_count() != 0) return werr("unwired slab unexpectedly wrapped");
    // P6 Phase C: DynamoQ bundles (weight_tier 2 + bundle flag 1 << 4) resolve through qwen4_weights_dq.mm.
    const bool dq_tier = info.weight_tier == static_cast<uint8_t>(WeightTier::DynamoQ);
    const bool dq_flag = (info.flags & kQw4FlagDynamoQ) != 0u;
    if (dq_tier != dq_flag) return werr("DynamoQ weight_tier / bundle flag (1 << 4) mismatch");
    if (dq_tier) {
        if (opts.mtp_only) return werr("a DynamoQ bundle cannot serve as an FP8 MTP sidecar");
        return load_dynamoq(device, c, opts, std::move(w), out);
    }

    const auto* wbase = static_cast<const uint8_t*>(I.bundle->wired_data_ptr());
    const uint64_t wlen = I.bundle->wired_mapped_bytes();
    if (wbase == nullptr || wlen == 0) return werr("empty wired slab");

    // ---- 1. dense wired byte ranges -> islands -> wrapped spans ------------------------------------------------
    struct Range { uint64_t lo, hi; };
    const bool want_mtp = (opts.load_mtp || opts.mtp_only) && c.mtp_included && c.mtp_layers == 1;
    if (opts.mtp_only && !want_mtp) return werr("MTP sidecar carries no 1-layer MTP module");
    auto skip_dense = [&](const TensorEntry& e, const std::string& name) {
        const bool is_mtp = (e.desc.tensor_flags & kTensorMtpModule) != 0;
        if (opts.mtp_only && !is_mtp) return true;   // sidecar: the trunk is never wrapped
        return e.unwired || is_expert_tensor(name) || (!want_mtp && is_mtp);
    };
    std::vector<Range> ranges;
    for (const TensorEntry& e : I.bundle->tensors()) {
        const std::string name(e.desc.name);
        if (skip_dense(e, name)) continue;
        if (e.data.host_ptr == nullptr || e.desc.byte_length == 0) continue;
        const uint64_t off = static_cast<uint64_t>(static_cast<const uint8_t*>(e.data.host_ptr) - wbase);
        ranges.push_back({off, off + e.desc.byte_length});
        if (e.desc.aux_bytes > 0 && e.aux.host_ptr != nullptr) {
            const uint64_t ao = static_cast<uint64_t>(static_cast<const uint8_t*>(e.aux.host_ptr) - wbase);
            ranges.push_back({ao, ao + e.desc.aux_bytes});
        }
    }
    if (ranges.empty()) return werr("no dense wired tensors");
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.lo < b.lo; });
    std::vector<Range> islands;
    for (const Range& r : ranges) {
        const uint64_t lo = align_down(r.lo, kPage), hi = std::min(align_up(r.hi, kPage), align_up(wlen, kPage));
        if (!islands.empty() && lo <= islands.back().hi + kIslandMergeGap) {
            islands.back().hi = std::max(islands.back().hi, hi);
        } else {
            islands.push_back({lo, hi});
        }
    }
    const uint64_t max_len = device.caps().max_buffer_length;
    std::unordered_map<std::string, BufferView>& views = I.views;
    for (const Range& isl : islands) {
        if (max_len != 0 && isl.hi - isl.lo > max_len) return werr("dense wired island exceeds maxBufferLength");
        MetalBuffer buf;
        QW4W_TRY(device.wrap_mmap_readonly(const_cast<uint8_t*>(wbase + isl.lo), isl.hi - isl.lo, &buf));
        I.spans.push_back(buf);
        I.span_start.push_back(isl.lo);
        I.track(buf); // wired_bytes counts only what is actually added to residency shards (section 4)
    }
    auto find_span = [&](uint64_t off, uint64_t len, BufferView* v) -> bool {
        auto it = std::upper_bound(I.span_start.begin(), I.span_start.end(), off);
        if (it == I.span_start.begin()) return false;
        const size_t si = static_cast<size_t>(it - I.span_start.begin()) - 1u;
        const uint64_t rel = off - I.span_start[si];
        if (rel + len > I.spans[si].size) return false;
        *v = I.spans[si].view(rel, len);
        return true;
    };
    for (const TensorEntry& e : I.bundle->tensors()) {
        const std::string name(e.desc.name);
        if (skip_dense(e, name)) continue;
        if (e.data.host_ptr == nullptr || e.desc.byte_length == 0) continue;
        BufferView v;
        const uint64_t off = static_cast<uint64_t>(static_cast<const uint8_t*>(e.data.host_ptr) - wbase);
        if (!find_span(off, e.desc.byte_length, &v)) return werr("tensor " + name + " not covered by a wired span");
        views.emplace(name, v);
    }

    // ---- 2. trunk tensors ---------------------------------------------------------------------------------------
    const uint64_t D = c.hidden, V = c.vocab, W = c.hc_width();
    if (!opts.mtp_only) {
        QW4W_TRY(I.bf16(names::kEmbed, V * D, &w->embed));
        QW4W_TRY(I.bf16(names::kLmHead, V * D, &w->lm_head));
        QW4W_TRY(I.hc(names::kMixer, c, /*inject=*/false, &w->mixer));
    }

    const uint64_t E = c.num_experts, Iff = c.moe_inter, Is = c.shared_inter;
    const uint64_t eg = Iff * D;                                    // bytes of one expert gate/up/down (E4M3)
    const uint64_t es = (Iff / 128u) * (D / 128u) * 4u;             // bytes of one expert scale block
    const uint64_t off_gate = 0, off_up = align_up(E * eg, kPage), off_down = off_up + align_up(E * eg, kPage);
    const uint64_t off_sg = off_down + align_up(E * eg, kPage), off_su = off_sg + align_up(E * es, kPage);
    const uint64_t off_sd = off_su + align_up(E * es, kPage), expert_bytes = off_sd + align_up(E * es, kPage);

    // Source byte ranges (relative to the wired slab) of every restacked expert tensor: dropped from the page cache
    // once copied (the restacked buffers are the only copy the kernels read).
    std::vector<Range> expert_src;
    auto tensor_off = [&](const void* p) -> uint64_t {
        return static_cast<uint64_t>(static_cast<const uint8_t*>(p) - wbase);
    };
    // Dense per-layer tensors. `lp` = layer prefix ("model.language_model.layers.{l}." or "mtp.layers.0.").
    auto load_layer = [&](const std::string& lp, bool full, uint32_t sub, LayerWeights* Lp) -> Status {
        LayerWeights& L = *Lp;
        L.full = full;
        L.sub  = sub;
        QW4W_TRY(I.hc(lp + "attn_hyper_connection.", c, true, &L.attn_hc));
        QW4W_TRY(I.hc(lp + "mlp_hyper_connection.", c, true, &L.mlp_hc));
        if (L.full) {
            const std::string p = lp + "self_attn.";
            const uint64_t hd = c.head_dim, Hq = c.num_heads, Hk = c.num_kv_heads;
            QW4W_TRY(I.bf16(p + "q_proj.weight", 2u * Hq * hd * D, &L.attn.q));
            QW4W_TRY(I.bf16(p + "k_proj.weight", Hk * hd * D, &L.attn.k));
            QW4W_TRY(I.bf16(p + "v_proj.weight", Hk * hd * D, &L.attn.v));
            QW4W_TRY(I.bf16(p + "o_proj.weight", D * Hq * hd, &L.attn.o));
            QW4W_TRY(I.bf16(p + "q_norm.weight", hd, &L.attn.q_norm));
            QW4W_TRY(I.bf16(p + "k_norm.weight", hd, &L.attn.k_norm));
            QW4W_TRY(I.bf16(p + "indexer.index_qk_proj.weight", uint64_t(c.idx_heads + 1u) * c.idx_head_dim * D,
                            &L.attn.idx_qk));
            QW4W_TRY(I.bf16(p + "indexer.q_layernorm.weight", c.idx_head_dim, &L.attn.idx_q_norm));
            QW4W_TRY(I.bf16(p + "indexer.k_layernorm.weight", c.idx_head_dim, &L.attn.idx_k_norm));
        } else {
            const std::string p = lp + "linear_attn.";
            const uint64_t C = c.gdn_conv_dim(), Hv = c.lin_v_heads;
            QW4W_TRY(I.bf16(p + "in_proj_qkv.weight", C * D, &L.gdn.qkv));
            QW4W_TRY(I.bf16(p + "in_proj_z.weight", Hv * 128u * D, &L.gdn.z));
            QW4W_TRY(I.bf16(p + "in_proj_b.weight", Hv * D, &L.gdn.b));
            QW4W_TRY(I.bf16(p + "in_proj_a.weight", Hv * D, &L.gdn.a));
            QW4W_TRY(I.bf16(p + "conv1d.weight", C * 4u, &L.gdn.conv));
            QW4W_TRY(I.bf16(p + "A_log", Hv, &L.gdn.a_log));
            QW4W_TRY(I.bf16(p + "dt_bias", Hv, &L.gdn.dt_bias));
            QW4W_TRY(I.bf16(p + "norm.weight", 128u, &L.gdn.norm));
            QW4W_TRY(I.bf16(p + "out_proj.weight", D * Hv * 128u, &L.gdn.out));
        }
        const std::string mp = lp + "mlp.";
        QW4W_TRY(I.bf16(mp + "gate.weight", E * D, &L.moe.router));
        QW4W_TRY(I.bf16(mp + "shared_expert.gate_proj.weight", Is * D, &L.moe.sh_gate));
        QW4W_TRY(I.bf16(mp + "shared_expert.up_proj.weight", Is * D, &L.moe.sh_up));
        QW4W_TRY(I.bf16(mp + "shared_expert.down_proj.weight", D * Is, &L.moe.sh_down));
        QW4W_TRY(I.bf16(mp + "shared_expert_gate.weight", D, &L.moe.sh_gate_scalar));
        return Status::Ok();
    };

    // ---- restack routed experts [E, I, D] (+ scales) into one wired buffer per layer ----------------------------
    // One job per trunk layer (+ the MTP layer). Buffers are allocated serially (device bookkeeping); the memcpys
    // run on min(jobs, 8) threads pulling job indices from an atomic counter. Same layout as the serial M2 loader.
    struct RestackJob {
        std::string        mlp_prefix;   // "...layers.{l}.mlp."
        MoeExpertWeights*  ew = nullptr;
        MetalBuffer        buf;
        std::vector<Range> src;          // copied source ranges (relative to the wired slab)
        Status             st = Status::Ok();
    };
    std::vector<RestackJob> jobs;
    if (!opts.mtp_only) w->layers.resize(c.num_layers);
    for (uint32_t l = 0; l < (opts.mtp_only ? 0u : c.num_layers); ++l) {
        QW4W_TRY(load_layer(names::layer(l), c.is_full[l] != 0, c.sub_index[l], &w->layers[l]));
        jobs.push_back(RestackJob{names::mlp(l), &w->layers[l].moe.experts, {}, {}, Status::Ok()});
    }
    if (want_mtp) {
        MtpWeights& M = w->mtp;
        const std::string mp = names::kMtpPrefix;
        QW4W_TRY(I.bf16(mp + "pre_fc_norm_embedding.weight", D, &M.pre_fc_norm_embedding));
        QW4W_TRY(I.bf16(mp + "fc_embedding.weight", D * D, &M.fc_embedding));
        QW4W_TRY(I.bf16(mp + "pre_fc_norm_hidden.weight", W, &M.pre_fc_norm_hidden));
        QW4W_TRY(I.bf16(mp + "fc_hidden.weight", D * D, &M.fc_hidden));
        QW4W_TRY(I.hc(mp + "hyper_connection_mixer.", c, /*inject=*/false, &M.mixer));
        QW4W_TRY(load_layer(mp + "layers.0.", /*full=*/true, c.num_full(), &M.layer));
        jobs.push_back(RestackJob{mp + "layers.0.mlp.", &M.layer.moe.experts, {}, {}, Status::Ok()});
        M.present = true;
    }
    for (RestackJob& j : jobs) {
        QW4W_TRY(device.alloc_shared(expert_bytes, kPage, &j.buf));
        if (j.buf.host_ptr == nullptr) return werr("expert buffer has no host pointer");
    }
    struct ProjDesc { const char* name; uint64_t woff, soff; uint64_t n, k; };
    const ProjDesc projs[3] = {{"gate_proj", off_gate, off_sg, Iff, D},
                               {"up_proj", off_up, off_su, Iff, D},
                               {"down_proj", off_down, off_sd, D, Iff}};
    auto run_job = [&](RestackJob& j) -> Status {
        auto* dst = static_cast<uint8_t*>(j.buf.host_ptr);
        for (uint64_t e = 0; e < E; ++e) {
            for (const ProjDesc& pd : projs) {
                const std::string nm = j.mlp_prefix + "experts." + std::to_string(e) + "." + pd.name + ".weight";
                const TensorEntry* te = I.bundle->find_tensor(nm);
                if (te == nullptr) return werr("missing expert tensor " + nm);
                if (te->desc.dtype != static_cast<uint16_t>(DType::FP8_E4M3) ||
                    te->desc.quant_kind != static_cast<uint16_t>(QuantKind::FP8_Block128) ||
                    te->desc.group_size != 128 || te->desc.shape[0] != pd.n || te->desc.shape[1] != pd.k ||
                    te->desc.byte_length != pd.n * pd.k || te->desc.aux_bytes != es || te->aux.host_ptr == nullptr ||
                    te->data.host_ptr == nullptr) {
                    return werr(nm + ": expected FP8_Block128 [" + std::to_string(pd.n) + ", " + std::to_string(pd.k) +
                                "] with an F32 weight_scale_inv aux");
                }
                std::memcpy(dst + pd.woff + e * eg, te->data.host_ptr, eg);
                std::memcpy(dst + pd.soff + e * es, te->aux.host_ptr, es);
                const uint64_t wo = tensor_off(te->data.host_ptr), so = tensor_off(te->aux.host_ptr);
                j.src.push_back({wo, wo + eg});
                j.src.push_back({so, so + es});
            }
        }
        return Status::Ok();
    };
    {
        const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
        const uint32_t want = opts.restack_jobs != 0 ? opts.restack_jobs : hw;
        const uint32_t nthreads = std::max(1u, std::min<uint32_t>({want, 8u, static_cast<uint32_t>(jobs.size())}));
        std::atomic<size_t> next{0};
        // Each job writes only its own RestackJob (status + ranges): no shared mutable state besides `next`.
        auto worker = [&] {
            for (size_t i = next.fetch_add(1); i < jobs.size(); i = next.fetch_add(1)) jobs[i].st = run_job(jobs[i]);
        };
        std::vector<std::thread> pool;
        pool.reserve(nthreads - 1u);
        for (uint32_t t = 1; t < nthreads; ++t) pool.emplace_back(worker);
        worker();
        for (std::thread& t : pool) t.join();
    }
    for (RestackJob& j : jobs) {
        if (!j.st.ok()) return j.st; // first failing job in layer order (deterministic)
        MoeExpertWeights& ew = *j.ew;
        ew.w_gate = j.buf.view(off_gate, E * eg);
        ew.w_up   = j.buf.view(off_up, E * eg);
        ew.w_down = j.buf.view(off_down, E * eg);
        ew.s_gate = j.buf.view(off_sg, E * es);
        ew.s_up   = j.buf.view(off_su, E * es);
        ew.s_down = j.buf.view(off_sd, E * es);
        ew.n_experts = c.num_experts;
        ew.d_model   = c.hidden;
        ew.d_ff      = c.moe_inter;
        I.experts.push_back(j.buf);
        I.track(j.buf);
        expert_src.insert(expert_src.end(), j.src.begin(), j.src.end());
    }

    // ---- 2b. drop the copied expert source pages from the page cache ---------------------------------------------
    // Only whole pages strictly inside an expert tensor (data or scale aux) and outside every wrapped dense island
    // are advised: pages shared with a neighbouring dense tensor or covered by a wired span are never touched. The
    // mapping is read-only and file-backed, so the advice is purely a residency hint (contents are unchanged).
    {
        const long sys_pg = sysconf(_SC_PAGESIZE);
        const uint64_t pg = sys_pg > 0 ? static_cast<uint64_t>(sys_pg) : kPage;
        const uint64_t base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(wbase));
        auto advise = [](uint64_t lo, uint64_t hi) {
            if (hi > lo) (void)posix_madvise(reinterpret_cast<void*>(static_cast<uintptr_t>(lo)), hi - lo, POSIX_MADV_DONTNEED);
        };
        for (const Range& r : expert_src) {
            const uint64_t lo = align_up(base + r.lo, pg), hi = align_down(base + r.hi, pg);
            if (hi <= lo) continue;
            uint64_t cur = lo;
            for (const Range& isl : islands) { // sorted, disjoint
                const uint64_t ilo = align_down(base + isl.lo, pg), ihi = align_up(base + isl.hi, pg);
                if (ihi <= cur) continue;
                if (ilo >= hi) break;
                if (ilo > cur) advise(cur, ilo);
                cur = std::max(cur, ihi);
                if (cur >= hi) break;
            }
            if (cur < hi) advise(cur, hi);
        }
    }

    // ---- 3. PLE ---------------------------------------------------------------------------------------------------
    if (c.ple.present && !opts.mtp_only) {
        PleWeights& P = w->ple;
        const std::string pp = names::ple(c.ple.layer);
        P.present = true;
        QW4W_TRY(I.bf16(pp + names::kPleKey, W * c.ple.embed_dim, &P.key));
        QW4W_TRY(I.bf16(pp + names::kPleValue, D * c.ple.embed_dim, &P.value));
        QW4W_TRY(I.bf16(pp + names::kPleNormKey, W, &P.norm_key));
        QW4W_TRY(I.bf16(pp + names::kPleNormQuery, W, &P.norm_query));
        QW4W_TRY(I.bf16(pp + names::kPleNormConv, W, &P.norm_conv));
        QW4W_TRY(I.bf16(pp + names::kPleConv, W * 4u, &P.conv));

        const TensorEntry* t = I.bundle->find_tensor(pp + names::kPleTable);
        if (t == nullptr) return werr("missing PLE table " + pp + names::kPleTable);
        if (!t->unwired || (t->desc.tensor_flags & kTensorUnwired) == 0) return werr("PLE table must live in the unwired slab");
        if (t->desc.dtype != static_cast<uint16_t>(DType::FP8_E4M3) ||
            t->desc.quant_kind != static_cast<uint16_t>(QuantKind::FP8_Embedding) || t->desc.aux_bytes != 0) {
            return werr("PLE table must be F8_E4M3 FP8_Embedding without aux");
        }
        if (t->desc.shape[0] != c.ple.padded_rows || t->desc.shape[1] != c.ple.head_dim ||
            t->desc.byte_length != c.ple.padded_rows * c.ple.head_dim) {
            return werr("PLE table shape mismatch vs config");
        }
        if (t->desc.scalar_scale != kPleScalarScale) return werr("PLE scalar_scale != 0.005126953125f (BF16 0x3BA8)");
        P.table      = static_cast<const uint8_t*>(t->data.host_ptr);
        P.table_rows = c.ple.padded_rows;
        P.head_dim   = c.ple.head_dim;
        P.scale      = t->desc.scalar_scale;
        if (P.table == nullptr) return werr("PLE table has no host mapping");
        const auto* ub = static_cast<const uint8_t*>(I.bundle->unwired_data_ptr());
        if (ub == nullptr || P.table < ub || P.table + t->desc.byte_length > ub + I.bundle->unwired_mapped_bytes()) {
            return werr("PLE table outside the unwired mapping");
        }

        // I64 hash buffers stored as U64: every element <= INT64_MAX and equal to the closed-form formulas.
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
            P.consts.off[h]   = static_cast<uint32_t>(c.ple.offsets[h]);
        }
    }

    // ---- 4. residency: <= 20 weight shards, committed + warmed --------------------------------------------------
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
        for (const MetalBuffer& b : I.experts) QW4W_TRY(device.warmup_wire_buffer(b.view()));
    }

    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo::qwen4

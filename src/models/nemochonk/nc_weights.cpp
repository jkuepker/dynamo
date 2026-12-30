// src/models/nemochonk/nc_weights.cpp — NemoChonk `.dynamo` v2 tensor resolution, strict validation,
// and Wave 8 streaming per-row FP8 E4M3 trunk + `lm_head` quantization (`DYNAMO_NC_W8_TRUNK_FP8=1`).
//
// Wired RAM discipline when `trunk_fp8 == true`:
//   * Opens `.dynamo` via `BundleMmap::load(..., device=nullptr)` (pure read-only `F_NOCACHE` mmap,
//     zero MTLBuffers, zero wired bytes).
//   * Quantizes trunk linear projections + `lm_head` directly from mmap pages into packed FP8 Metal
//     slabs (`uint8_t w_fp8[N*K]` + `float row_scale[N]`) in parallel across CPU cores, immediately
//     calling `madvise(MADV_DONTNEED)` on strictly interior 16 KiB BF16 pages so RSS drops while
//     streaming and NO quantized BF16 bytes are ever wrapped or wired into `MTLResidencySet`.
//   * Copies small native tensors (< 4 MiB) into a compact Metal buffer and zero-copy wraps only large
//     native tensors (`tok_embeddings` + MXFP4 experts) via `wrap_mmap_readonly`, wiring only those
//     spans + FP8 slabs into `<= kMaxWeightResidencyShards` residency shards.

#include "nc_weights.hpp"
#include "nc_fp8.hpp"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace dynamo::nemochonk {
namespace {

inline constexpr uint64_t kAlign128                 = 128ull;
inline constexpr uint64_t kSmallNativeCopyThreshold = 4ull << 20;  // 4 MiB
inline constexpr uint64_t kSpanMergeGap             = 64ull << 10; // 64 KiB

inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline uint64_t align_down(uint64_t v, uint64_t a) noexcept {
    return v & ~(a - 1ull);
}

// Drop strictly interior 16 KiB pages of a read-only mmap range so they never linger in RSS.
void advise_drop_interior(const void* slab_base, uint64_t rel_off, uint64_t len) noexcept {
    if (slab_base == nullptr || len < kDynamoPageAlign) return;
    const uint64_t p0 = align_up(rel_off, kDynamoPageAlign);
    const uint64_t p1 = align_down(rel_off + len, kDynamoPageAlign);
    if (p1 > p0) {
        void* ptr = const_cast<uint8_t*>(static_cast<const uint8_t*>(slab_base) + p0);
        (void)::madvise(ptr, static_cast<size_t>(p1 - p0), MADV_DONTNEED);
    }
}

Status fmt(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "nemochonk weights: " + msg);
}

#define NCW_TRY(expr)               \
    do {                            \
        const Status _s = (expr);   \
        if (!_s.ok()) return _s;    \
    } while (0)

std::string shape_str(const DynamoTensorDesc& d) {
    std::string s = "[";
    for (uint32_t i = 0; i < d.ndim && i < 4; ++i) {
        if (i) s += ", ";
        s += std::to_string(d.shape[i]);
    }
    return s + "]";
}

struct QuantTask {
    const TensorEntry* entry = nullptr;
    uint32_t           n     = 0;
    uint32_t           k     = 0;
    NcLinearWeight*    dst   = nullptr;
};

struct NativeTask {
    const TensorEntry* entry  = nullptr;
    bool               is_aux = false;
    uint64_t           bytes  = 0;
    BufferView*        dst    = nullptr;
};

struct LoadCollector {
    const BundleMmap&       bm;
    bool                    trunk_fp8 = false;
    std::vector<QuantTask>  qtasks;
    std::vector<NativeTask> ntasks;

    Status validate_dense(const std::string& name,
                          DType want_dt,
                          uint64_t elem_bytes,
                          std::initializer_list<uint64_t> shape,
                          const TensorEntry** out_entry,
                          uint64_t* out_bytes) const {
        const TensorEntry* t = bm.find_tensor(name);
        if (t == nullptr) return fmt("missing tensor " + name);
        const DynamoTensorDesc& d = t->desc;
        if (d.dtype != static_cast<uint16_t>(want_dt) || d.quant_kind != static_cast<uint16_t>(QuantKind::None)) {
            return fmt(name + " has unexpected dtype/quant_kind");
        }
        if (d.ndim != shape.size()) {
            return fmt(name + " rank " + std::to_string(d.ndim) + " != " + std::to_string(shape.size()));
        }
        uint64_t numel = 1;
        uint32_t i     = 0;
        for (uint64_t s : shape) {
            if (d.shape[i] != s) {
                return fmt(name + " shape " + shape_str(d) + " mismatch at dim " + std::to_string(i));
            }
            numel *= s;
            ++i;
        }
        const uint64_t bytes = numel * elem_bytes;
        if (d.byte_length != bytes || t->data.host_ptr == nullptr || t->data.size < bytes) {
            return fmt(name + " byte length mismatch");
        }
        if (!trunk_fp8 && !t->data.valid() && bm.residency_shard_count() > 0) {
            return fmt(name + " missing GPU buffer");
        }
        *out_entry = t;
        *out_bytes = bytes;
        return Status::Ok();
    }

    Status add_native_dense(const std::string& name,
                            DType want_dt,
                            uint64_t elem_bytes,
                            std::initializer_list<uint64_t> shape,
                            BufferView* out) {
        const TensorEntry* t     = nullptr;
        uint64_t           bytes = 0;
        NCW_TRY(validate_dense(name, want_dt, elem_bytes, shape, &t, &bytes));
        if (!trunk_fp8) {
            *out = t->data.slice(0, bytes);
        } else {
            ntasks.push_back(NativeTask{t, false, bytes, out});
        }
        return Status::Ok();
    }

    Status add_bf16(const std::string& name, std::initializer_list<uint64_t> shape, BufferView* out) {
        return add_native_dense(name, DType::BF16, 2u, shape, out);
    }

    Status add_f32(const std::string& name, std::initializer_list<uint64_t> shape, BufferView* out) {
        return add_native_dense(name, DType::F32, 4u, shape, out);
    }

    Status add_linear(const std::string& name, uint32_t n, uint32_t k, NcLinearWeight* out) {
        const TensorEntry* t     = nullptr;
        uint64_t           bytes = 0;
        NCW_TRY(validate_dense(name, DType::BF16, 2u, {n, k}, &t, &bytes));
        if (!trunk_fp8) {
            out->data   = t->data.slice(0, bytes);
            out->scales = BufferView{};
            out->is_fp8 = false;
        } else {
            qtasks.push_back(QuantTask{t, n, k, out});
        }
        return Status::Ok();
    }

    Status add_mxfp4_experts(const std::string& name, uint32_t E, uint32_t N, uint32_t K, Mxfp4ExpertWeight* out) {
        const TensorEntry* t = bm.find_tensor(name);
        if (t == nullptr) return fmt("missing tensor " + name);
        const DynamoTensorDesc& d = t->desc;
        if (d.dtype != static_cast<uint16_t>(DType::FP4_E2M1_PACKED) || d.quant_kind != kQuantMxfp4G32 ||
            d.group_size != kMxfp4Block) {
            return fmt(name + " is not MXFP4_G32 (FP4_E2M1_PACKED, quant_kind=20, group=32)");
        }
        if (d.ndim != 3 || d.shape[0] != E || d.shape[1] != N || d.shape[2] != K) {
            return fmt(name + " shape " + shape_str(d) + " != [" + std::to_string(E) + ", " +
                       std::to_string(N) + ", " + std::to_string(K) + "]");
        }
        const uint64_t bbytes = uint64_t(E) * N * (K / 2u);
        const uint64_t sbytes = uint64_t(E) * N * (K / kMxfp4Block);
        if (d.byte_length != bbytes || d.aux_bytes != sbytes || t->data.host_ptr == nullptr ||
            t->aux.host_ptr == nullptr || t->data.size < bbytes || t->aux.size < sbytes) {
            return fmt(name + " payload/scale byte length mismatch");
        }
        out->num_experts = E;
        out->n           = N;
        out->k           = K;
        if (!trunk_fp8) {
            out->blocks = t->data.slice(0, bbytes);
            out->scales = t->aux.slice(0, sbytes);
        } else {
            ntasks.push_back(NativeTask{t, false, bbytes, &out->blocks});
            ntasks.push_back(NativeTask{t, true, sbytes, &out->scales});
        }
        return Status::Ok();
    }

    Status load_dsa_and_indexer(const std::string& p, const NcConfig& c, NcBlockWeights* bw) {
        const uint32_t D = c.dim, Q = c.dsa_q_dim(), KV = c.dsa_kv_dim();
        const uint32_t IH = c.index_heads, IHD = c.index_head_dim;
        NCW_TRY(add_linear(p + "attention.wq.weight", Q, D, &bw->dsa_wq));
        NCW_TRY(add_linear(p + "attention.wk.weight", KV, D, &bw->dsa_wk));
        NCW_TRY(add_linear(p + "attention.wv.weight", KV, D, &bw->dsa_wv));
        NCW_TRY(add_linear(p + "attention.wo.weight", D, Q, &bw->dsa_wo));
        NCW_TRY(add_bf16(p + "attention.indexer.q_input_norm.weight", {D}, &bw->idx_q_norm_w));
        NCW_TRY(add_bf16(p + "attention.indexer.q_input_norm.bias", {D}, &bw->idx_q_norm_b));
        NCW_TRY(add_linear(p + "attention.indexer.wq_b.weight", IH * IHD, D, &bw->idx_wq_b));
        NCW_TRY(add_linear(p + "attention.indexer.wk.weight", IHD, D, &bw->idx_wk));
        NCW_TRY(add_bf16(p + "attention.indexer.k_norm.weight", {IHD}, &bw->idx_k_norm_w));
        NCW_TRY(add_bf16(p + "attention.indexer.k_norm.bias", {IHD}, &bw->idx_k_norm_b));
        NCW_TRY(add_bf16(p + "attention.indexer.weights_proj.weight", {IH, D}, &bw->idx_weights_proj));
        return Status::Ok();
    }

    Status load_shortcut_moe(const std::string& p, const NcConfig& c, bool has_wide_conn, NcBlockWeights* bw) {
        const uint32_t D = c.dim, E = c.num_experts, I = c.expert_hidden_dim, L = c.expert_latent_dim;
        const uint32_t S = c.shared_hidden_dim;
        if (has_wide_conn) {
            NCW_TRY(add_f32(p + "shortcut_moe_reader.read_logit", {c.num_residuals}, &bw->shortcut_read_logit));
        }
        NCW_TRY(add_bf16(p + "shortcut_moe_pre_norm.weight", {D}, &bw->shortcut_pre_norm));
        NCW_TRY(add_bf16(p + "gate.weight", {E, D}, &bw->moe_gate));
        NCW_TRY(add_f32(p + "router_biases", {E}, &bw->moe_router_bias));
        NCW_TRY(add_linear(p + "routed_expert_down_proj.weight", L, D, &bw->moe_down_proj));
        NCW_TRY(add_bf16(p + "routed_expert_norm.weight", {L}, &bw->moe_expert_norm));
        NCW_TRY(add_linear(p + "routed_expert_up_proj.weight", D, L, &bw->moe_up_proj));
        NCW_TRY(add_mxfp4_experts(p + "experts.w1", E, I, L, &bw->experts_w1));
        NCW_TRY(add_mxfp4_experts(p + "experts.w2", E, L, I, &bw->experts_w2));
        NCW_TRY(add_linear(p + "shared_experts.w1.weight", S, D, &bw->shared_w1));
        NCW_TRY(add_linear(p + "shared_experts.w2.weight", D, S, &bw->shared_w2));
        return Status::Ok();
    }
};

// Allocates a GPU `MetalBuffer` slab (when `dev != nullptr`) or CPU vector slab (`dev == nullptr`).
struct SlabAlloc {
    MetalBuffer*          gpu_buf = nullptr;
    std::vector<uint8_t>* cpu_buf = nullptr;
    uint64_t              cap     = 0;
    uint64_t              cur     = 0;

    BufferView alloc(uint64_t bytes) noexcept {
        const uint64_t off = align_up(cur, kAlign128);
        cur                = off + bytes;
        if (gpu_buf != nullptr) {
            return gpu_buf->view(off, bytes);
        }
        BufferView v{};
        v.offset   = off;
        v.size     = bytes;
        v.host_ptr = cpu_buf->data() + off;
        return v;
    }
};

} // namespace

NcWeights::~NcWeights() {
    // CRITICAL: release no-copy mmap MetalBuffers BEFORE `bm_` unmaps the file!
    mmap_wrapped_buffers_.clear();
    fp8_buffers_.clear();
    native_copy_buffers_.clear();
    bm_.reset();
}

Status NcWeights::load(const std::string& path,
                       MetalDevice* dev,
                       const BundleLoadOptions& opts,
                       const NcConfig& c,
                       std::unique_ptr<NcWeights>* out,
                       bool trunk_fp8) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcWeights::load: null out");
    std::unique_ptr<NcWeights> w(new NcWeights());
    w->trunk_fp8_ = trunk_fp8;

    BundleLoadOptions bopts = opts;
    if (trunk_fp8) {
        bopts.wire_weights_on_start = false;
    }
    NCW_TRY(BundleMmap::load(path, trunk_fp8 ? nullptr : dev, bopts, &w->bm_));
    const BundleMmap& bm = *w->bm_;
    if (bm.info().family != ModelFamily::NemoChonk || bm.info().format_version != kDynamoFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "nemochonk weights: " + path + " is not a NemoChonk .dynamo v2 bundle");
    }
    w->info_ = bm.info();

    LoadCollector col{bm, trunk_fp8, {}, {}};

    const uint32_t D = c.dim, V = c.vocab_size, R = c.num_residuals;
    NCW_TRY(col.add_bf16("tok_embeddings.weight", {V, D}, &w->embed));
    NCW_TRY(col.add_linear("output.weight", V, D, &w->output));
    NCW_TRY(col.add_bf16("norm.weight", {D}, &w->final_norm));
    NCW_TRY(col.add_f32("wide_residual_readout.read_logit", {R}, &w->readout_logit));

    w->blocks.resize(c.blocks.size());
    for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
        const NcBlockSpec& sp = c.blocks[bi];
        NcBlockWeights& bw    = w->blocks[bi];
        bw.spec = sp;
        const std::string mp = "layers." + std::to_string(sp.mixer_sublayer) + ".";

        NCW_TRY(col.add_f32(mp + "attention_connection.reader.read_logit", {R}, &bw.attn_wr.read_logit));
        NCW_TRY(col.add_f32(mp + "attention_connection.writer.write_logit", {R}, &bw.attn_wr.write_logit));
        NCW_TRY(col.add_f32(mp + "attention_connection.writer.discount.retention_logit", {R},
                            &bw.attn_wr.retention_logit));
        NCW_TRY(col.add_bf16(mp + "attention_norm.weight", {D}, &bw.att_norm));

        if (sp.is_gdp()) {
            const uint32_t NH = c.gdp_v_heads, HR = c.gdp_householder, K = c.gdp_conv_kernel;
            const uint32_t QD = c.gdp_q_dim(), KD = c.gdp_k_dim(), VD = c.gdp_v_dim(), OD = c.gdp_o_dim();
            NCW_TRY(col.add_linear(mp + "attention.wq.weight", QD, D, &bw.gdp_wq));
            NCW_TRY(col.add_linear(mp + "attention.wk.weight", KD, D, &bw.gdp_wk));
            NCW_TRY(col.add_linear(mp + "attention.wv.weight", VD, D, &bw.gdp_wv));
            NCW_TRY(col.add_linear(mp + "attention.wo_gate.weight", OD, D, &bw.gdp_wo_gate));
            NCW_TRY(col.add_bf16(mp + "attention.w_decay.weight", {NH, D}, &bw.gdp_w_decay));
            NCW_TRY(col.add_bf16(mp + "attention.w_beta.weight", {NH * HR, D}, &bw.gdp_w_beta));
            NCW_TRY(col.add_bf16(mp + "attention.q_conv1d.weight", {QD, K}, &bw.gdp_q_conv));
            NCW_TRY(col.add_bf16(mp + "attention.k_conv1d.weight", {KD, K}, &bw.gdp_k_conv));
            NCW_TRY(col.add_bf16(mp + "attention.v_conv1d.weight", {VD, K}, &bw.gdp_v_conv));
            NCW_TRY(col.add_f32(mp + "attention.decay.A_log", {NH}, &bw.gdp_a_log));
            NCW_TRY(col.add_f32(mp + "attention.decay.dt_bias", {NH}, &bw.gdp_dt_bias));
            // o_norm is either per-channel [NH * dv] (real checkpoint) or shared [dv].
            const TensorEntry* on = bm.find_tensor(mp + "attention.o_norm.weight");
            if (on != nullptr && on->desc.shape[0] == c.gdp_v_head_dim) {
                bw.gdp_o_norm_per_channel = false;
                NCW_TRY(col.add_bf16(mp + "attention.o_norm.weight", {c.gdp_v_head_dim}, &bw.gdp_o_norm));
            } else {
                bw.gdp_o_norm_per_channel = true;
                NCW_TRY(col.add_bf16(mp + "attention.o_norm.weight", {OD}, &bw.gdp_o_norm));
            }
            NCW_TRY(col.add_linear(mp + "attention.wo.weight", D, OD, &bw.gdp_wo));
        } else {
            NCW_TRY(col.load_dsa_and_indexer(mp, c, &bw));
        }

        if (!sp.has_ffn()) continue;
        const std::string fp = "layers." + std::to_string(sp.ffn_weight_sublayer()) + ".";
        NCW_TRY(col.add_f32(fp + "ffn_connection.reader.read_logit", {R}, &bw.ffn_wr.read_logit));
        NCW_TRY(col.add_f32(fp + "ffn_connection.writer.write_logit", {R}, &bw.ffn_wr.write_logit));
        NCW_TRY(col.add_f32(fp + "ffn_connection.writer.discount.retention_logit", {R},
                            &bw.ffn_wr.retention_logit));
        NCW_TRY(col.add_bf16(fp + "ffn_norm.weight", {D}, &bw.ffn_norm));
        if (sp.is_dense()) {
            NCW_TRY(col.add_linear(fp + "ffn.ffn.w1.weight", c.hidden_dim, D, &bw.dense_w1));
            NCW_TRY(col.add_linear(fp + "ffn.ffn.w2.weight", D, c.hidden_dim, &bw.dense_w2));
        } else {
            NCW_TRY(col.load_shortcut_moe(fp, c, /*has_wide_conn=*/true, &bw));
        }
    }

    if (c.has_mtp) {
        w->mtp.valid = true;
        NCW_TRY(col.add_bf16("mtp_norm_e.weight", {D}, &w->mtp.norm_e));
        NCW_TRY(col.add_bf16("mtp_norm_h.weight", {D}, &w->mtp.norm_h));
        NCW_TRY(col.add_bf16("mtp_norm.weight", {D}, &w->mtp.norm));
        NCW_TRY(col.add_linear("mtp_linear.weight", D, 2u * D, &w->mtp.linear));
        const std::string mp = "mtp_layers.0.";
        NCW_TRY(col.add_bf16(mp + "attention_norm.weight", {D}, &w->mtp.blk.att_norm));
        NCW_TRY(col.add_bf16(mp + "ffn_norm.weight", {D}, &w->mtp.blk.ffn_norm));
        NCW_TRY(col.load_dsa_and_indexer(mp, c, &w->mtp.blk));
        NCW_TRY(col.load_shortcut_moe(mp, c, /*has_wide_conn=*/false, &w->mtp.blk));
    }

    if (!trunk_fp8) {
        w->wired_mmap_bytes_ = bm.wired_mapped_bytes();
        *out                 = std::move(w);
        return Status::Ok();
    }

    // =========================================================================
    // Wave 8 streaming per-row FP8 E4M3 quantization + selective native wiring
    // =========================================================================
    uint64_t max_buf_len = (dev != nullptr && dev->caps().max_buffer_length > 0)
                               ? align_down(dev->caps().max_buffer_length, kDynamoPageAlign)
                               : (64ull << 30);
    if (max_buf_len == 0) max_buf_len = 4ull << 30;
    const uint64_t target_slab = std::min<uint64_t>(1024ull << 20, max_buf_len);

    // 1. Plan & allocate FP8 slabs (each tensor's data + row scales live contiguously in one slab).
    struct SlabPlan {
        uint64_t              total_bytes = 0;
        std::vector<size_t>   task_indices;
    };
    auto build_slab_plans = [&](auto&& task_bytes_fn, size_t count) {
        std::vector<SlabPlan> plans;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t need = task_bytes_fn(i);
            if (plans.empty() ||
                (plans.back().total_bytes > 0 && plans.back().total_bytes + need > target_slab)) {
                plans.push_back(SlabPlan{});
            }
            plans.back().total_bytes += need;
            plans.back().task_indices.push_back(i);
        }
        return plans;
    };

    const auto qplans = build_slab_plans(
        [&](size_t i) -> uint64_t {
            const QuantTask& q = col.qtasks[i];
            return align_up(uint64_t(q.n) * q.k, kAlign128) + align_up(uint64_t(q.n) * 4u, kAlign128);
        },
        col.qtasks.size());

    w->fp8_buffers_.reserve(qplans.size());
    for (const SlabPlan& sp : qplans) {
        const uint64_t alloc_bytes = align_up(std::max<uint64_t>(256u, sp.total_bytes), kDynamoPageAlign);
        SlabAlloc alloc{};
        if (dev != nullptr) {
            MetalBuffer buf;
            NCW_TRY(dev->alloc_shared(alloc_bytes, kDynamoPageAlign, &buf));
            w->fp8_buffers_.push_back(std::move(buf));
            alloc.gpu_buf = &w->fp8_buffers_.back();
        } else {
            w->cpu_slabs_.emplace_back(static_cast<size_t>(alloc_bytes), 0u);
            alloc.cpu_buf = &w->cpu_slabs_.back();
        }
        alloc.cap = alloc_bytes;
        w->fp8_allocated_bytes_ += alloc_bytes;

        for (size_t idx : sp.task_indices) {
            const QuantTask& q = col.qtasks[idx];
            const uint64_t fp8_bytes   = uint64_t(q.n) * q.k;
            const uint64_t scale_bytes = uint64_t(q.n) * 4u;
            const BufferView w_view    = alloc.alloc(fp8_bytes);
            const BufferView s_view    = alloc.alloc(scale_bytes);

            nc_quantize_bf16_rows_to_fp8(
                static_cast<const uint16_t*>(q.entry->data.host_ptr),
                q.n, q.k,
                static_cast<uint8_t*>(w_view.host_ptr),
                static_cast<float*>(s_view.host_ptr));

            q.dst->data   = w_view;
            q.dst->scales = s_view;
            q.dst->is_fp8 = true;
            w->quantized_bf16_bytes_ += q.entry->desc.byte_length;

            // Immediately release clean file-backed BF16 pages from RSS while streaming.
            const void* slab_base = q.entry->unwired ? bm.unwired_data_ptr() : bm.wired_data_ptr();
            advise_drop_interior(slab_base, q.entry->desc.data_offset, q.entry->desc.byte_length);
        }
    }

    // 2. Split native tensors into small (< 4 MiB, copied to compact buffer) vs large (zero-copy mmap spans).
    std::vector<size_t> small_native;
    std::vector<size_t> large_native[2];  // 0 = wired slab, 1 = unwired slab
    for (size_t i = 0; i < col.ntasks.size(); ++i) {
        const NativeTask& nt = col.ntasks[i];
        if (nt.bytes < kSmallNativeCopyThreshold || dev == nullptr) {
            small_native.push_back(i);
        } else {
            large_native[nt.entry->unwired ? 1 : 0].push_back(i);
        }
    }

    // 2a. Copy small native tensors into compact Metal buffer(s) and drop their interior mmap pages.
    if (!small_native.empty()) {
        const auto nplans = build_slab_plans(
            [&](size_t i) -> uint64_t {
                return align_up(col.ntasks[small_native[i]].bytes, kAlign128);
            },
            small_native.size());

        w->native_copy_buffers_.reserve(nplans.size());
        for (const SlabPlan& sp : nplans) {
            const uint64_t alloc_bytes = align_up(std::max<uint64_t>(256u, sp.total_bytes), kDynamoPageAlign);
            SlabAlloc alloc{};
            if (dev != nullptr) {
                MetalBuffer buf;
                NCW_TRY(dev->alloc_shared(alloc_bytes, kDynamoPageAlign, &buf));
                w->native_copy_buffers_.push_back(std::move(buf));
                alloc.gpu_buf = &w->native_copy_buffers_.back();
            } else {
                w->cpu_slabs_.emplace_back(static_cast<size_t>(alloc_bytes), 0u);
                alloc.cpu_buf = &w->cpu_slabs_.back();
            }
            alloc.cap = alloc_bytes;
            w->native_copy_bytes_ += alloc_bytes;

            for (size_t local_i : sp.task_indices) {
                const NativeTask& nt  = col.ntasks[small_native[local_i]];
                const BufferView& src = nt.is_aux ? nt.entry->aux : nt.entry->data;
                const BufferView  dst = alloc.alloc(nt.bytes);
                std::memcpy(dst.host_ptr, src.host_ptr, static_cast<size_t>(nt.bytes));
                *nt.dst = dst;

                const void*    slab_base = nt.entry->unwired ? bm.unwired_data_ptr() : bm.wired_data_ptr();
                const uint64_t rel_off   = nt.is_aux ? nt.entry->desc.aux_offset : nt.entry->desc.data_offset;
                advise_drop_interior(slab_base, rel_off, nt.bytes);
            }
        }
    }

    // 2b. Zero-copy wrap ONLY large native tensors (`tok_embeddings`, MXFP4 experts) with `wrap_mmap_readonly`.
    std::vector<MetalBuffer> wired_residency_list;
    for (int unwired = 0; unwired < 2; ++unwired) {
        auto& indices = large_native[unwired];
        if (indices.empty()) continue;

        const void*    slab_ptr = (unwired != 0) ? bm.unwired_data_ptr() : bm.wired_data_ptr();
        const uint64_t slab_len = (unwired != 0) ? bm.unwired_mapped_bytes() : bm.wired_mapped_bytes();

        struct RangeItem {
            size_t   task_idx;
            uint64_t off;
            uint64_t len;
            uint64_t page_start;
            uint64_t page_end;
        };
        std::vector<RangeItem> items;
        items.reserve(indices.size());
        for (size_t ti : indices) {
            const NativeTask& nt  = col.ntasks[ti];
            const uint64_t    off = nt.is_aux ? nt.entry->desc.aux_offset : nt.entry->desc.data_offset;
            const uint64_t    ps  = align_down(off, kDynamoPageAlign);
            const uint64_t    pe  = std::min(align_up(off + nt.bytes, kDynamoPageAlign), slab_len);
            items.push_back(RangeItem{ti, off, nt.bytes, ps, pe});
        }
        std::sort(items.begin(), items.end(), [](const RangeItem& a, const RangeItem& b) {
            return a.page_start < b.page_start || (a.page_start == b.page_start && a.page_end < b.page_end);
        });

        // Coalesce adjacent native spans separated by <= 64 KiB (merges contiguous experts.w1 + w2
        // without ever bridging across a quantized BF16 tensor).
        struct SpanGroup {
            uint64_t            start = 0;
            uint64_t            end   = 0;
            std::vector<size_t> item_indices;
        };
        std::vector<SpanGroup> groups;
        for (size_t i = 0; i < items.size(); ++i) {
            const RangeItem& it = items[i];
            if (!groups.empty()) {
                SpanGroup& g = groups.back();
                const uint64_t new_end = std::max(g.end, it.page_end);
                if (it.page_start <= g.end + kSpanMergeGap && (new_end - g.start) <= max_buf_len) {
                    g.end = new_end;
                    g.item_indices.push_back(i);
                    continue;
                }
            }
            SpanGroup g;
            g.start = it.page_start;
            g.end   = it.page_end;
            g.item_indices.push_back(i);
            groups.push_back(std::move(g));
        }

        for (const SpanGroup& g : groups) {
            const uint64_t span_len = g.end - g.start;
            void*          span_ptr = const_cast<uint8_t*>(static_cast<const uint8_t*>(slab_ptr) + g.start);
            MetalBuffer    buf;
            NCW_TRY(dev->wrap_mmap_readonly(span_ptr, span_len, &buf));
            for (size_t ii : g.item_indices) {
                const RangeItem&  it = items[ii];
                const NativeTask& nt = col.ntasks[it.task_idx];
                *nt.dst              = buf.view(it.off - g.start, it.len);
            }
            if (unwired == 0) {
                w->wired_mmap_bytes_ += span_len;
                wired_residency_list.push_back(buf);
            }
            w->mmap_wrapped_buffers_.push_back(std::move(buf));
        }
    }

    // If zero mmap spans were needed (e.g., small models where all native tensors were copied),
    // release the `.dynamo` mmap immediately so zero BF16 file memory stays mapped.
    if (w->mmap_wrapped_buffers_.empty()) {
        w->bm_.reset();
    }

    // 3. Wire ONLY the retained native spans + FP8 slabs + small native buffers into <= 20 residency shards.
    if (dev != nullptr && opts.wire_weights_on_start) {
        for (const MetalBuffer& buf : w->fp8_buffers_) wired_residency_list.push_back(buf);
        for (const MetalBuffer& buf : w->native_copy_buffers_) wired_residency_list.push_back(buf);

        for (size_t i = 0; i < wired_residency_list.size(); ++i) {
            const uint32_t shard = static_cast<uint32_t>(i % kMaxWeightResidencyShards);
            NCW_TRY(dev->add_to_residency_shard(shard, wired_residency_list[i]));
        }
        NCW_TRY(dev->commit_residency_shards());
        for (const MetalBuffer& buf : wired_residency_list) {
            NCW_TRY(dev->warmup_wire_buffer(buf.view()));
        }
    }

    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo::nemochonk

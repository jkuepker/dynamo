// src/models/qwen4/qwen4_dflash.cpp — standalone Qwen4 DFlash2 drafter (spec §2.4). See qwen4_dflash.hpp for the
// model math, ring semantics and hot-path rules. Kernels: shaders/qwen4/qw4_df_ops.metal (+ shared dyn_fitq_*).

#include "models/qwen4/qwen4_dflash.hpp"

#include "models/qwen4/qwen4_spec_cascade.hpp"

#include "format/fitq_container.hpp"
#include "format/hash.hpp"
#include "format/json_meta.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dynamo::qwen4 {

namespace {

// ---------------------------------------------------------------------------------------------------------
// Kernel parameter blocks (byte-identical to shaders/qwen4/qw4_df_ops.metal)
// ---------------------------------------------------------------------------------------------------------
struct LinParams {
    uint32_t M, N, K, x_stride, y_stride, out_f32, pad0, pad1;
};
struct NormParams {
    uint32_t rows, dim, x_stride, y_stride;
    float    eps;
    uint32_t pad0, pad1, pad2;
};
struct ConvParams {
    uint32_t T, H, group_size, G, branch, has_res, pad0, pad1;
};
struct RopeParams {
    uint32_t rows, nq, nkv, hd, pos0, ring_cap, pad0, pad1;
    float    eps;
    uint32_t pad2, pad3, pad4;
};
struct AttnParams {
    uint32_t T, pos0, nq, nkv, hd, ring_cap, ctx_lo, pad0;
    float    scale;
    uint32_t pad1, pad2, pad3;
};
struct SwigluParams {
    uint32_t T, I, pad0, pad1;
};
struct FuseParams {  // Qw4DfFuseParams (bf16 == 1: BF16 rA(x') + row sums for the NAX operand mode)
    uint32_t T = 0, H = 0, group_size = 0, G = 0, branch = 0, has_res = 0, nsign = 0, slot_stride = 0;
    uint32_t out_stride = 0, x_stride = 0, bf16 = 0, rs_stride = 0;
    float    eps = 0.0f;
    uint32_t nblk = 1, grid_blk = 1, pad4 = 0;
};
struct SplitParams {  // Qw4DfSplitParams (Phase J Split-KV attention + merge / merge_rot2048)
    uint32_t T, pos0, nq, nkv, hd, ring_cap, ctx_lo, n_splits;
    uint32_t chunk, bf16, out_stride, nblk, grid_blk, out_f32, pad1, pad2;
    float    scale;
    uint32_t pad3, pad4, pad5;
};
static_assert(sizeof(SplitParams) == 80 && offsetof(SplitParams, n_splits) == 28 &&
                  offsetof(SplitParams, chunk) == 32 && offsetof(SplitParams, bf16) == 36 &&
                  offsetof(SplitParams, grid_blk) == 48 && offsetof(SplitParams, out_f32) == 52 &&
                  offsetof(SplitParams, scale) == 64,
              "param ABI");
static_assert(sizeof(FuseParams) == 64, "param ABI");
static_assert(sizeof(LinParams) == 32 && sizeof(NormParams) == 32 && sizeof(ConvParams) == 32, "param ABI");
static_assert(sizeof(RopeParams) == 48 && sizeof(AttnParams) == 48 && sizeof(SwigluParams) == 16, "param ABI");

constexpr uint64_t kPage = 16384;
constexpr uint32_t kRsSlotFloats = 16;  // row-sum floats per rotated slot (>= kMaxTokensPerStep rows)

Status err(ErrorCode c, const std::string& m) { return Status::Err(c, "dflash2: " + m); }
Status bad(const std::string& m) { return err(ErrorCode::InvalidArgument, m); }
Status fmt_err(const std::string& m) { return err(ErrorCode::FormatError, m); }

#define DF_TRY(expr)                        \
    do {                                    \
        Status _st = (expr);                \
        if (!_st.ok()) return _st;          \
    } while (0)

inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
inline uint64_t round_up(uint64_t a, uint64_t b) { return (a + b - 1) / b * b; }

// BF16 helpers (CPU twins of qw4_df_bf / qw4_df_ra)
inline float bf(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t ra(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

bool read_file(const std::string& path, std::string* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    out->clear();
    char buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
    const bool ok = std::ferror(f) == 0;
    std::fclose(f);
    return ok;
}

bool is_dir(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool is_file(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
std::string parent_dir(const std::string& p) {
    const size_t s = p.find_last_of('/');
    if (s == std::string::npos) return ".";
    if (s == 0) return "/";
    return p.substr(0, s);
}
bool ends_with(const std::string& s, std::string_view suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
bool is_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
}
std::string lower(std::string s) {
    for (char& c : s) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
    return s;
}

// Resolve `path` to (format, weight file). Directory: exactly one *.fitq => FITQ, else model.safetensors.
Status resolve_weight_file(const std::string& path, DFlash2WeightFormat* fmt, std::string* file) {
    if (path.empty()) return bad("options.path is empty");
    if (is_dir(path)) {
        std::vector<std::string> fitqs;
        if (DIR* d = ::opendir(path.c_str())) {
            while (struct dirent* e = ::readdir(d)) {
                const std::string n = e->d_name;
                if (ends_with(n, ".fitq")) fitqs.push_back(path + "/" + n);
            }
            ::closedir(d);
        }
        if (fitqs.size() > 1) return bad("drafter directory holds more than one .fitq: " + path);
        if (fitqs.size() == 1) {
            *fmt  = DFlash2WeightFormat::Fitq;
            *file = fitqs[0];
            return Status::Ok();
        }
        const std::string st = path + "/model.safetensors";
        if (!is_file(st)) return err(ErrorCode::IoError, "no .fitq or model.safetensors in " + path);
        *fmt  = DFlash2WeightFormat::Bf16;
        *file = st;
        return Status::Ok();
    }
    if (!is_file(path)) return err(ErrorCode::IoError, "drafter path not found: " + path);
    char magic[4] = {};
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        const size_t n = std::fread(magic, 1, 4, f);
        std::fclose(f);
        if (n == 4 && std::memcmp(magic, "FITQ", 4) == 0) {
            *fmt  = DFlash2WeightFormat::Fitq;
            *file = path;
            return Status::Ok();
        }
    }
    *fmt  = DFlash2WeightFormat::Bf16;
    *file = path;
    return Status::Ok();
}

Status json_u32(const format::JsonMeta& j, const char* ptr, uint32_t* out) {
    uint64_t v = 0;
    DF_TRY(j.get_u64(ptr, &v));
    if (v > 0xFFFFFFFFull) return fmt_err(std::string("config value too large: ") + ptr);
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}
// First present pointer wins (u32).
Status json_u32_any(const format::JsonMeta& j, const char* a, const char* b, uint32_t* out) {
    if (j.has(a)) return json_u32(j, a, out);
    if (b != nullptr && j.has(b)) return json_u32(j, b, out);
    return fmt_err(std::string("config missing ") + a);
}
bool json_double_opt(const format::JsonMeta& j, const char* ptr, double* out) {
    return j.has(ptr) && j.get_double(ptr, out).ok();
}

}  // namespace

// =========================================================================================================
// Config
// =========================================================================================================
Status parse_dflash2_config(const std::string& json, DFlash2Config* out) {
    if (out == nullptr) return bad("parse_dflash2_config: out == nullptr");
    if (!format::json_meta_backend_available()) return err(ErrorCode::Unsupported, "JSON backend unavailable");
    format::JsonMeta j;
    DF_TRY(format::JsonMeta::parse(json, &j));
    DFlash2Config c;
    DF_TRY(json_u32(j, "/hidden_size", &c.hidden));
    DF_TRY(json_u32(j, "/num_hidden_layers", &c.layers));
    DF_TRY(json_u32(j, "/num_attention_heads", &c.heads));
    DF_TRY(json_u32(j, "/num_key_value_heads", &c.kv_heads));
    if (j.has("/head_dim")) {
        DF_TRY(json_u32(j, "/head_dim", &c.head_dim));
    } else {
        c.head_dim = c.heads ? c.hidden / c.heads : 0;
    }
    DF_TRY(json_u32(j, "/intermediate_size", &c.inter));
    DF_TRY(json_u32(j, "/vocab_size", &c.vocab));
    double d = 0.0;
    if (json_double_opt(j, "/rope_theta", &d) || json_double_opt(j, "/rope_parameters/rope_theta", &d)) {
        c.rope_theta = static_cast<float>(d);
    } else {
        return fmt_err("config missing /rope_theta");
    }
    if (json_double_opt(j, "/rms_norm_eps", &d)) c.rms_eps = static_cast<float>(d);
    if (j.has("/sliding_window")) DF_TRY(json_u32(j, "/sliding_window", &c.sliding_window));
    if (j.has("/use_gemma_norm")) DF_TRY(j.get_bool("/use_gemma_norm", &c.use_gemma_norm));
    if (j.has("/is_causal")) DF_TRY(j.get_bool("/is_causal", &c.is_causal));
    if (json_double_opt(j, "/partial_rotary_factor", &d) && d != 1.0) {
        return err(ErrorCode::Unsupported, "partial_rotary_factor != 1.0");
    }
    if (json_double_opt(j, "/dflash_config/final_logit_softcapping", &d) && d != 0.0) {
        return err(ErrorCode::Unsupported, "final_logit_softcapping is not supported (Qwen4 drafter has none)");
    }
    DF_TRY(json_u32_any(j, "/dflash_config/block_size", "/block_size", &c.block_size));
    DF_TRY(json_u32_any(j, "/dflash_config/conv_kernel_size", nullptr, &c.conv_kernel));
    DF_TRY(json_u32_any(j, "/dflash_config/conv_group_size", nullptr, &c.conv_groups));
    DF_TRY(json_u32_any(j, "/dflash_config/selector_rank", nullptr, &c.sel_rank));
    DF_TRY(json_u32_any(j, "/dflash_config/selector_top_k", nullptr, &c.sel_top_k));
    {
        int64_t m = -1;
        DF_TRY(j.get_i64("/dflash_config/mask_token_id", &m));
        c.mask_token_id = static_cast<int32_t>(m);
    }
    c.num_taps = 0;
    for (uint32_t i = 0;; ++i) {
        char ptr[64];
        std::snprintf(ptr, sizeof ptr, "/dflash_config/target_layer_ids/%u", i);
        if (!j.has(ptr)) break;
        if (i >= kDfMaxTaps) return err(ErrorCode::Unsupported, "more than kDfMaxTaps target_layer_ids");
        DF_TRY(json_u32(j, ptr, &c.target_layer_ids[i]));
        c.num_taps = i + 1;
    }
    std::string sha;
    if (j.has("/target_config_sha256") && j.get_string("/target_config_sha256", &sha).ok()) {
        c.target_config_sha256 = lower(sha);
    } else if (j.has("/dflash_config/target_config_sha256") &&
               j.get_string("/dflash_config/target_config_sha256", &sha).ok()) {
        c.target_config_sha256 = lower(sha);
    }
    c.target_hidden = c.hidden;

    // ---- validation (the kernels' structural assumptions) ----
    if (c.hidden == 0 || c.layers == 0 || c.heads == 0 || c.kv_heads == 0 || c.inter == 0 || c.vocab == 0) {
        return fmt_err("config: zero dimension");
    }
    if (c.head_dim != kDfHeadDim) return err(ErrorCode::Unsupported, "config: head_dim must be 128");
    if (c.heads % c.kv_heads != 0) return fmt_err("config: num_attention_heads % num_key_value_heads != 0");
    if (c.hidden % 4 != 0 || c.inter % 4 != 0) return fmt_err("config: hidden / intermediate must be multiples of 4");
    if (c.conv_kernel != 2) return err(ErrorCode::Unsupported, "config: conv_kernel_size must be 2");
    if (c.conv_groups == 0 || c.hidden % c.conv_groups != 0) return fmt_err("config: hidden % conv_group_size != 0");
    if (c.sel_top_k != kDfTopK) return err(ErrorCode::Unsupported, "config: selector_top_k must be 16");
    if (c.sel_rank == 0 || c.sel_rank % 4 != 0) return fmt_err("config: selector_rank must be a multiple of 4");
    if (c.block_size < 2 || c.block_size > kDfMaxBlock) return err(ErrorCode::Unsupported, "config: block_size 2..8");
    if (c.num_taps == 0) return fmt_err("config: empty dflash_config.target_layer_ids");
    if (c.use_gemma_norm) return err(ErrorCode::Unsupported, "config: use_gemma_norm = true is not supported");
    if (!c.is_causal) return err(ErrorCode::Unsupported, "config: non-causal drafter is not supported");
    if (c.sliding_window == 0 || c.sliding_window + 64 > kDfKvRingCap) {
        return err(ErrorCode::Unsupported, "config: sliding_window must be 1..2048 (ring capacity 2112)");
    }
    if (c.mask_token_id < 0 || uint32_t(c.mask_token_id) >= c.vocab) return fmt_err("config: mask_token_id");
    *out = c;
    return Status::Ok();
}

// =========================================================================================================
// Pairing
// =========================================================================================================
Status check_dflash2_pairing(const DFlash2Options& opts, std::string* paired_sha, DFlash2WeightFormat* fmt,
                             std::string* weight_file) {
    if (!is_hex64(opts.expected_target_config_sha256)) {
        return bad("pairing: expected_target_config_sha256 (SHA-256 hex of the target config.json) is required");
    }
    const std::string expected = lower(opts.expected_target_config_sha256);
    DFlash2WeightFormat f = DFlash2WeightFormat::Bf16;
    std::string file;
    DF_TRY(resolve_weight_file(opts.path, &f, &file));
    std::string got;
    if (f == DFlash2WeightFormat::Fitq) {
        FitqContainer c;
        FitqContainerOptions co;
        DF_TRY(FitqContainer::open(file, co, &c));
        if (!c.meta().has_drafter) return fmt_err("pairing: FITQ container has no meta.drafter block: " + file);
        got = lower(c.meta().drafter_target_config_sha256);
        if (!is_hex64(got)) return fmt_err("pairing: FITQ meta.drafter.target.config_sha256 missing / malformed");
    } else {
        const std::string cfg_path = parent_dir(file) + "/config.json";
        std::string cfg_bytes;
        if (!read_file(cfg_path, &cfg_bytes)) return err(ErrorCode::IoError, "pairing: cannot read " + cfg_path);
        DFlash2Config cfg;
        DF_TRY(parse_dflash2_config(cfg_bytes, &cfg));
        if (!cfg.target_config_sha256.empty()) {
            got = cfg.target_config_sha256;
        } else if (format::sha256_hex(cfg_bytes.data(), cfg_bytes.size()) == k35bDrafterConfigSha256) {
            got = k35bTargetConfigSha256;
        } else if (!opts.bf16_paired_target_config_sha256.empty()) {
            got = lower(opts.bf16_paired_target_config_sha256);
        } else {
            return fmt_err("pairing: BF16 drafter " + cfg_path +
                           " carries no pairing info (no target_config_sha256 key, unknown config, and "
                           "options.bf16_paired_target_config_sha256 is empty)");
        }
        if (!is_hex64(got)) return fmt_err("pairing: malformed paired target config sha256 '" + got + "'");
    }
    if (got != expected) {
        return bad("pairing: drafter " + file + " is paired with target config.json sha256 " + got +
                   " but the loaded target's config.json sha256 is " + expected +
                   "; refusing --spec dflash2 (spec §2.4.2)");
    }
    if (paired_sha != nullptr) *paired_sha = got;
    if (fmt != nullptr) *fmt = f;
    if (weight_file != nullptr) *weight_file = file;
    return Status::Ok();
}

// =========================================================================================================
// Selector core
// =========================================================================================================
namespace {

struct Cand {
    float   v;
    int32_t id;
};

// Top-16 by (value desc, id asc); NaN skipped. Returns the number found.
uint32_t top16(const float* row, uint32_t V, Cand* out) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < V; ++i) {
        const float v = row[i];
        if (v != v) continue;
        if (n == kDfTopK && !(v > out[kDfTopK - 1].v)) continue;  // ids ascend => equal value never beats
        uint32_t p = (n < kDfTopK) ? n++ : kDfTopK - 1;
        while (p > 0 && v > out[p - 1].v) {
            out[p] = out[p - 1];
            --p;
        }
        out[p] = Cand{v, int32_t(i)};
    }
    return n;
}

double draw_uniform(uint64_t seed, uint32_t pos) {
    Philox4 c{};
    c.v[0] = pos;
    c.v[1] = kDf2DrawPurpose;
    const Philox4 r = philox4x32_10(c, uint32_t(seed), uint32_t(seed >> 32));
    return double((uint64_t(r.v[0] >> 5) << 26) | uint64_t(r.v[1] >> 6)) * 0x1p-53;
}

template <typename FillTop16>
Status select_from_top16(const float* selproj, const uint16_t* pred_cb, const uint16_t* succ_cb, uint32_t cb_rows,
                         uint32_t rank, uint32_t k, int32_t anchor_tok, uint32_t anchor_pos, float temperature,
                         uint64_t seed, float cum_cut, uint32_t min_k, int32_t eos_id, FillTop16&& fill_top16,
                         DFlash2Draft* out) {
    if (out == nullptr) return bad("select: out == nullptr");
    *out = DFlash2Draft{};
    if (selproj == nullptr || pred_cb == nullptr || succ_cb == nullptr) return bad("select: null input");
    if (k == 0 || k > 7) return bad("select: k must be 1..7");
    if (rank == 0 || cb_rows == 0) return bad("select: vocab / rank / cb_rows");
    if (!(temperature >= 0.0f) || !std::isfinite(temperature)) return bad("select: temperature");
    if (rank > 1024) return bad("select: rank > 1024");
    const bool sampled = temperature > 0.0f;
    out->has_cand_probs = sampled;
    float  ph[1024];
    int32_t prev    = anchor_tok;
    double  running = 1.0;
    for (uint32_t s = 0; s < k; ++s) {
        Cand c[kDfTopK];
        if (fill_top16(s, c) < kDfTopK) return bad("select: fewer than 16 non-NaN target logits");
        const float* hp      = selproj + size_t(s) * rank;
        const bool   prev_ok = prev >= 0 && uint32_t(prev) < cb_rows;
        for (uint32_t i = 0; i < rank; ++i) {
            ph[i] = prev_ok ? bf(pred_cb[size_t(prev) * rank + i]) * hp[i] : 0.0f;
        }
        float l[kDfTopK];
        for (uint32_t j = 0; j < kDfTopK; ++j) {
            const int32_t id = c[j].id;
            out->cand_ids[s][j] = id;
            if (uint32_t(id) >= cb_rows || !(c[j].v > -std::numeric_limits<float>::infinity())) {
                l[j] = -std::numeric_limits<float>::infinity();
                continue;
            }
            const uint16_t* sc = succ_cb + size_t(id) * rank;
            double dot = 0.0;
            for (uint32_t i = 0; i < rank; ++i) dot += double(bf(sc[i])) * double(ph[i]);
            const float v = c[j].v + static_cast<float>(dot);
            l[j] = (v == v) ? v : -std::numeric_limits<float>::infinity();
        }
        const float inv_t = sampled ? 1.0f / temperature : 1.0f;
        float z[kDfTopK];
        float zmax = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0; j < kDfTopK; ++j) {
            z[j] = sampled ? l[j] * inv_t : l[j];
            if (z[j] > zmax) zmax = z[j];
        }
        if (!(zmax > -std::numeric_limits<float>::infinity())) return bad("select: no finite candidate logit");
        double e[kDfTopK];
        double esum = 0.0;
        for (uint32_t j = 0; j < kDfTopK; ++j) {
            e[j] = (z[j] > -std::numeric_limits<float>::infinity()) ? std::exp(double(z[j]) - double(zmax)) : 0.0;
            esum += e[j];
        }
        uint32_t best = 0;
        float    stop_conf = 1.0f;
        if (sampled) {
            float  q[kDfTopK];
            double qsum = 0.0, qmax = 0.0;
            for (uint32_t j = 0; j < kDfTopK; ++j) {
                q[j] = static_cast<float>(e[j] / esum);
                qsum += double(q[j]);
                qmax = std::max(qmax, double(q[j]));
                out->cand_probs[s][j] = q[j];
            }
            const double target = draw_uniform(seed, anchor_pos + 1u + s) * qsum;
            double acc = 0.0;
            int32_t pick = -1;
            for (uint32_t j = 0; j < kDfTopK; ++j) {
                if (!(q[j] > 0.0f)) continue;
                acc += double(q[j]);
                pick = int32_t(j);
                if (acc > target) break;
            }
            if (pick < 0) return bad("select: empty draft distribution");
            best = uint32_t(pick);
            stop_conf = static_cast<float>(qmax);
            out->draw_probs[s] = q[best];
        } else {
            for (uint32_t j = 1; j < kDfTopK; ++j) {
                if (l[j] > l[best] || (l[j] == l[best] && c[j].id < c[best].id)) best = j;
            }
            for (uint32_t j = 0; j < kDfTopK; ++j) out->cand_probs[s][j] = (j == best) ? 1.0f : 0.0f;
            stop_conf = static_cast<float>(e[best] / esum);
            out->draw_probs[s] = stop_conf;
        }
        const double next = running * double(stop_conf);
        if (s >= min_k && cum_cut > 0.0f && next < double(cum_cut)) break;
        running = next;
        out->ids[s] = c[best].id;
        out->k      = s + 1;
        prev        = c[best].id;
        if (eos_id >= 0 && c[best].id == eos_id) break;
    }
    return Status::Ok();
}

}  // namespace

Status dflash2_select(const DFlash2SelectArgs& a, DFlash2Draft* out) {
    if (a.target_logits == nullptr) return bad("select: null input");
    if (a.vocab_stride < kDfTopK) return bad("select: vocab / rank / cb_rows");
    return select_from_top16(
        a.selproj, a.pred_cb, a.succ_cb, a.cb_rows, a.rank, a.k, a.anchor_tok, a.anchor_pos, a.temperature, a.seed,
        a.cum_cut, a.min_k, a.eos_id,
        [&](uint32_t s, Cand* c) { return top16(a.target_logits + size_t(s) * a.vocab_stride, a.vocab_stride, c); },
        out);
}

Status dflash2_select_top16(const DFlash2SelectTop16Args& a, DFlash2Draft* out) {
    if (a.cand_vals == nullptr || a.cand_ids == nullptr) return bad("select: null input");
    return select_from_top16(
        a.selproj, a.pred_cb, a.succ_cb, a.cb_rows, a.rank, a.k, a.anchor_tok, a.anchor_pos, a.temperature, a.seed,
        a.cum_cut, a.min_k, a.eos_id,
        [&](uint32_t s, Cand* c) {
            uint32_t n = 0;
            for (uint32_t j = 0; j < kDfTopK; ++j) {
                const int32_t id = a.cand_ids[size_t(s) * kDfTopK + j];
                const float   v  = a.cand_vals[size_t(s) * kDfTopK + j];
                if (id < 0 || v != v) break;
                c[n++] = Cand{v, id};
            }
            return n;
        },
        out);
}

// =========================================================================================================
// Qwen4DFlash2 — load
// =========================================================================================================
Qwen4DFlash2::~Qwen4DFlash2() {
    // Metal wrappers of the mmap must die before the mapping.
    weight_bufs_.clear();
    fitq_map_.reset();
    if (map_base_ != nullptr) ::munmap(map_base_, map_len_);
    if (fd_ >= 0) ::close(fd_);
}

uint64_t Qwen4DFlash2::ring_bytes_per_slot() const noexcept {
    return uint64_t(cfg_.layers) * 2u * kDfKvRingCap * cfg_.kv_dim() * 2u;
}

uint64_t Qwen4DFlash2::ring_layer_off(uint32_t layer, uint32_t kv) const noexcept {
    return (uint64_t(layer) * 2u + kv) * kDfKvRingCap * cfg_.kv_dim() * 2u;
}

void Qwen4DFlash2::for_each_buffer(void (*fn)(const MetalBuffer&, void*), void* ctx) const {
    if (fn == nullptr) return;
    for (const MetalBuffer& b : weight_bufs_) fn(b, ctx);
    for (const Slot& s : slots_) fn(s.ring, ctx);
    for (const MetalBuffer& b : scratch_list_) fn(b, ctx);
}

Status Qwen4DFlash2::load(MetalDevice& dev, const DFlash2Options& opts, std::unique_ptr<Qwen4DFlash2>* out) {
    if (out == nullptr) return bad("load: out == nullptr");
    out->reset();
    // Pairing first: a rejected drafter never maps or wires a byte of payload.
    std::string paired, file;
    DFlash2WeightFormat fmt = DFlash2WeightFormat::Bf16;
    DF_TRY(check_dflash2_pairing(opts, &paired, &fmt, &file));
    if (opts.slots == 0 || opts.slots > 64) return bad("load: slots must be 1..64");

    std::unique_ptr<Qwen4DFlash2> d(new Qwen4DFlash2());
    d->dev_        = &dev;
    d->fmt_        = fmt;
    d->paired_sha_ = paired;
    if (fmt == DFlash2WeightFormat::Fitq) {
        DF_TRY(d->load_fitq(dev, file, opts));
    } else {
        DF_TRY(d->load_bf16(dev, file));
    }
    DF_TRY(d->init_common(dev, opts));
    *out = std::move(d);
    return Status::Ok();
}

namespace {

std::string lname(uint32_t l, const char* suffix) { return "layers." + std::to_string(l) + "." + suffix; }

}  // namespace

Status Qwen4DFlash2::load_bf16(MetalDevice& dev, const std::string& file) {
    std::string cfg_bytes;
    const std::string cfg_path = parent_dir(file) + "/config.json";
    if (!read_file(cfg_path, &cfg_bytes)) return err(ErrorCode::IoError, "cannot read " + cfg_path);
    DF_TRY(parse_dflash2_config(cfg_bytes, &cfg_));

    fd_ = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) return err(ErrorCode::IoError, "open " + file + ": " + std::strerror(errno));
    struct stat st {};
    if (::fstat(fd_, &st) != 0) return err(ErrorCode::IoError, "fstat " + file);
    const uint64_t fsize = uint64_t(st.st_size);
    uint64_t hlen = 0;
    if (fsize < 8 || ::pread(fd_, &hlen, 8, 0) != 8) return fmt_err("safetensors: short file " + file);
    if (hlen == 0 || hlen > (64ull << 20) || 8 + hlen > fsize) return fmt_err("safetensors: bad header length");
    std::string header(size_t(hlen), '\0');
    if (::pread(fd_, header.data(), size_t(hlen), 8) != ssize_t(hlen)) return fmt_err("safetensors: header read");
    format::JsonMeta j;
    DF_TRY(format::JsonMeta::parse(header, &j));

    (void)::fcntl(fd_, F_NOCACHE, 1);
    map_len_  = round_up(fsize, kPage);
    map_base_ = ::mmap(nullptr, map_len_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_base_ == MAP_FAILED) {
        map_base_ = nullptr;
        return err(ErrorCode::IoError, "mmap " + file + ": " + std::strerror(errno));
    }
    MetalBuffer wb;
    DF_TRY(dev.wrap_mmap_readonly(map_base_, map_len_, &wb));
    weight_bufs_.push_back(wb);
    weight_bytes_ = fsize;
    const uint64_t data0 = 8 + hlen;
    const auto* base = static_cast<const uint8_t*>(map_base_);

    auto find = [&](const std::string& name, uint32_t d0, uint32_t d1, BufferView* v, const uint16_t** host) -> Status {
        const std::string p = "/" + name;
        if (!j.has(p)) return fmt_err("safetensors: missing tensor " + name);
        std::string dtype;
        DF_TRY(j.get_string(p + "/dtype", &dtype));
        if (dtype != "BF16") return fmt_err("safetensors: " + name + " dtype " + dtype + " (BF16 required)");
        uint64_t n_el = 1;
        std::vector<uint64_t> shape;
        for (uint32_t i = 0; j.has(p + "/shape/" + std::to_string(i)); ++i) {
            uint64_t s = 0;
            DF_TRY(j.get_u64(p + "/shape/" + std::to_string(i), &s));
            shape.push_back(s);
            n_el *= s;
        }
        const uint64_t want = uint64_t(d0) * (d1 ? d1 : 1);
        if (n_el != want || (d1 != 0 && (shape.size() != 2 || shape[0] != d0 || shape[1] != d1))) {
            return fmt_err("safetensors: " + name + " has an unexpected shape");
        }
        uint64_t o0 = 0, o1 = 0;
        DF_TRY(j.get_u64(p + "/data_offsets/0", &o0));
        DF_TRY(j.get_u64(p + "/data_offsets/1", &o1));
        if (o1 < o0 || o1 - o0 != n_el * 2 || data0 + o1 > fsize) return fmt_err("safetensors: " + name + " offsets");
        if ((data0 + o0) % 8 != 0) return fmt_err("safetensors: " + name + " is not 8 B aligned");
        *v    = wb.view(data0 + o0, o1 - o0);
        *host = reinterpret_cast<const uint16_t*>(base + data0 + o0);
        return Status::Ok();
    };
    auto lin = [&](const std::string& name, uint32_t n, uint32_t k, Lin* w) -> Status {
        w->n = n;
        w->k = k;
        return find(name, n, k, &w->bf16, &w->host);
    };
    auto vec = [&](const std::string& name, uint32_t n, Vec* v) -> Status {
        v->n = n;
        return find(name, n, 0, &v->buf, &v->host);
    };

    const DFlash2Config& c = cfg_;
    const uint32_t H = c.hidden;
    // fc: [H, num_taps * target_hidden] — derive target_hidden from the stored shape.
    {
        uint64_t s1 = 0;
        DF_TRY(j.get_u64("/fc.weight/shape/1", &s1));
        if (s1 == 0 || s1 % c.num_taps != 0) return fmt_err("safetensors: fc.weight width % num_taps != 0");
        cfg_.target_hidden = uint32_t(s1 / c.num_taps);
    }
    DF_TRY(lin("fc.weight", H, cfg_.fc_in(), &fc_));
    DF_TRY(vec("hidden_norm.weight", H, &hidden_norm_));
    DF_TRY(vec("norm.weight", H, &final_norm_));
    DF_TRY(lin("candidate_selector.hidden_projection.weight", c.sel_rank, H, &selproj_w_));
    {
        BufferView v;
        DF_TRY(find("candidate_selector.predecessor_codebook", c.vocab, c.sel_rank, &v, &pred_cb_));
        DF_TRY(find("candidate_selector.successor_codebook", c.vocab, c.sel_rank, &v, &succ_cb_));
    }
    layers_.assign(c.layers, Layer{});
    for (uint32_t l = 0; l < c.layers; ++l) {
        Layer& L = layers_[l];
        DF_TRY(vec(lname(l, "input_layernorm.weight"), H, &L.ln1));
        DF_TRY(vec(lname(l, "post_attention_layernorm.weight"), H, &L.ln2));
        DF_TRY(vec(lname(l, "self_attn.q_norm.weight"), c.head_dim, &L.q_norm));
        DF_TRY(vec(lname(l, "self_attn.k_norm.weight"), c.head_dim, &L.k_norm));
        DF_TRY(vec(lname(l, "attention_conv.base_kernel"), 4u * H, &L.a_base));
        DF_TRY(vec(lname(l, "mlp_conv.base_kernel"), 4u * H, &L.m_base));
        DF_TRY(lin(lname(l, "self_attn.q_proj.weight"), c.q_dim(), H, &L.q));
        DF_TRY(lin(lname(l, "self_attn.k_proj.weight"), c.kv_dim(), H, &L.k));
        DF_TRY(lin(lname(l, "self_attn.v_proj.weight"), c.kv_dim(), H, &L.v));
        DF_TRY(lin(lname(l, "self_attn.o_proj.weight"), H, c.q_dim(), &L.o));
        DF_TRY(lin(lname(l, "mlp.gate_proj.weight"), c.inter, H, &L.gate));
        DF_TRY(lin(lname(l, "mlp.up_proj.weight"), c.inter, H, &L.up));
        DF_TRY(lin(lname(l, "mlp.down_proj.weight"), H, c.inter, &L.down));
        DF_TRY(lin(lname(l, "attention_conv.kernel_projection.weight"), c.kp_dim(), H, &L.a_kp));
        DF_TRY(lin(lname(l, "mlp_conv.kernel_projection.weight"), c.kp_dim(), H, &L.m_kp));
    }

    // model_fp = BLAKE3(domain || "bf16" || header || file size || config.json)
    format::Blake3Hasher h;
    static const char kDomain[] = "dynamo.dflash2.model_fp";
    h.update(kDomain, sizeof kDomain);  // includes the trailing NUL
    h.update("bf16", 4);
    h.update(header.data(), header.size());
    h.update(&fsize, sizeof fsize);
    h.update(cfg_bytes.data(), cfg_bytes.size());
    model_fp_ = h.finalize();
    return Status::Ok();
}

namespace {
FitqResidency classify_all_wired(const FitqTensorInfo&, std::string_view, void*) { return FitqResidency::Wired; }
}  // namespace

Status Qwen4DFlash2::load_fitq(MetalDevice& dev, const std::string& file, const DFlash2Options& opts) {
    FitqLoadOptions lo;
    lo.classify       = &classify_all_wired;
    lo.classify_ctx   = nullptr;
    lo.verify_payload = opts.verify_fitq_payload;
    DF_TRY(FitqMmap::load(file, nullptr, lo, &fitq_map_));
    const FitqMmap& F = *fitq_map_;
    if (F.unwired_buffer_count() != 0 || F.unwired_span_count() != 0) {
        return fmt_err("FITQ drafter: unwired spans present (all records must be Wired)");
    }
    for (FitqResidency r : F.plan().residency) {
        if (r != FitqResidency::Wired) return fmt_err("FITQ drafter: a record is not Wired");
    }
    // Config: embedded meta.drafter.source.config.
    {
        format::JsonMeta j;
        DF_TRY(format::JsonMeta::parse(F.container().header_json(), &j));
        std::string cfg_json;
        DF_TRY(j.get_object_json("/meta/drafter/source/config", &cfg_json));
        DF_TRY(parse_dflash2_config(cfg_json, &cfg_));
    }
    // Wrap every wired span (16 KiB aligned mappings owned by FitqMmap).
    struct SpanBuf {
        uintptr_t lo, hi;
        size_t    idx;
    };
    std::vector<SpanBuf> spans;
    for (const FitqMappedSpan& s : F.wired_spans()) {
        MetalBuffer b;
        DF_TRY(dev.wrap_mmap_readonly(s.host_ptr, s.length, &b));
        spans.push_back({reinterpret_cast<uintptr_t>(s.host_ptr), reinterpret_cast<uintptr_t>(s.host_ptr) + s.length,
                         weight_bufs_.size()});
        weight_bufs_.push_back(b);
        weight_bytes_ += s.length;
    }
    auto view_of = [&](const FitqPartSlice& p, BufferView* v) -> Status {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p.host_ptr);
        for (const SpanBuf& s : spans) {
            if (a >= s.lo && a + p.byte_length <= s.hi) {
                *v = weight_bufs_[s.idx].view(a - s.lo, p.byte_length);
                return Status::Ok();
            }
        }
        return fmt_err("FITQ drafter: part outside every wired span");
    };
    auto lin = [&](const std::string& name, uint32_t n, uint32_t k, Lin* w) -> Status {
        const FitqTensorInfo* t = F.find_fitq_tensor(name);
        if (t == nullptr) return fmt_err("FITQ drafter: missing record " + name);
        if (t->kind != FitqRecordKind::Packed && t->kind != FitqRecordKind::Plain8) {
            return fmt_err("FITQ drafter: " + name + " must be packed / plain8");
        }
        if (fitq_code_info(t->code) == nullptr) return fmt_err("FITQ drafter: " + name + " has no GEMV code");
        if (t->rows != n || t->cols != k) return fmt_err("FITQ drafter: " + name + " has an unexpected shape");
        if (t->rot_in != 256 && t->rot_in != 2048 && t->rot_in != 128 && t->rot_in != 64 && t->rot_in != 32) {
            return fmt_err("FITQ drafter: " + name + " rot_in");
        }
        if (k % t->rot_in != 0) return fmt_err("FITQ drafter: " + name + " k % rot_in != 0");
        if (t->rot_out != 1 && t->rot_out != 128) return fmt_err("FITQ drafter: " + name + " rot_out must be 1 | 128");
        w->n = n;
        w->k = k;
        w->rot_in = t->rot_in;
        w->fq.code = t->code;
        w->fq.n = n;
        w->fq.k = k;
        w->fq.rot_out = t->rot_out;
        w->fq.unit = t->unit;
        DF_TRY(view_of(t->primary, &w->fq.streams));
        DF_TRY(view_of(t->s_row, &w->fq.s_row));
        if (t->rot_out > 1) DF_TRY(view_of(t->out_signs, &w->fq.out_signs));
        if (t->sign_in[0] == '\0') return fmt_err("FITQ drafter: " + name + " has no sign_in record");
        const FitqTensorInfo* sg = F.find_fitq_tensor(t->sign_in);
        if (sg == nullptr || sg->kind != FitqRecordKind::Signs) {
            return fmt_err("FITQ drafter: sign record " + std::string(t->sign_in) + " missing");
        }
        if (sg->primary.byte_length * 8 < k) return fmt_err("FITQ drafter: sign record too short for " + name);
        DF_TRY(view_of(sg->primary, &w->sign_in));
        return Status::Ok();
    };
    auto exact = [&](const std::string& name, uint64_t n_el, BufferView* v, const uint16_t** host) -> Status {
        const FitqTensorInfo* t = F.find_fitq_tensor(name);
        if (t == nullptr) return fmt_err("FITQ drafter: missing record " + name);
        if (t->kind != FitqRecordKind::Exact || t->code != FitqCode::Bf16) {
            return fmt_err("FITQ drafter: " + name + " must be exact BF16");
        }
        if (t->primary.byte_length != n_el * 2) return fmt_err("FITQ drafter: " + name + " has an unexpected size");
        DF_TRY(view_of(t->primary, v));
        *host = static_cast<const uint16_t*>(t->primary.host_ptr);
        return Status::Ok();
    };
    auto vec = [&](const std::string& name, uint32_t n, Vec* v) -> Status {
        v->n = n;
        return exact(name, n, &v->buf, &v->host);
    };

    const DFlash2Config& c = cfg_;
    const uint32_t H = c.hidden;
    {
        const FitqTensorInfo* t = F.find_fitq_tensor("fc.weight");
        if (t == nullptr || t->cols == 0 || t->cols % c.num_taps != 0) return fmt_err("FITQ drafter: fc.weight");
        cfg_.target_hidden = t->cols / c.num_taps;
    }
    DF_TRY(lin("fc.weight", H, cfg_.fc_in(), &fc_));
    DF_TRY(vec("hidden_norm.weight", H, &hidden_norm_));
    DF_TRY(vec("norm.weight", H, &final_norm_));
    DF_TRY(lin("candidate_selector.hidden_projection.weight", c.sel_rank, H, &selproj_w_));
    {
        BufferView v;
        DF_TRY(exact("candidate_selector.predecessor_codebook", uint64_t(c.vocab) * c.sel_rank, &v, &pred_cb_));
        DF_TRY(exact("candidate_selector.successor_codebook", uint64_t(c.vocab) * c.sel_rank, &v, &succ_cb_));
    }
    layers_.assign(c.layers, Layer{});
    for (uint32_t l = 0; l < c.layers; ++l) {
        Layer& L = layers_[l];
        DF_TRY(vec(lname(l, "input_layernorm.weight"), H, &L.ln1));
        DF_TRY(vec(lname(l, "post_attention_layernorm.weight"), H, &L.ln2));
        DF_TRY(vec(lname(l, "self_attn.q_norm.weight"), c.head_dim, &L.q_norm));
        DF_TRY(vec(lname(l, "self_attn.k_norm.weight"), c.head_dim, &L.k_norm));
        DF_TRY(vec(lname(l, "attention_conv.base_kernel"), 4u * H, &L.a_base));
        DF_TRY(vec(lname(l, "mlp_conv.base_kernel"), 4u * H, &L.m_base));
        DF_TRY(lin(lname(l, "self_attn.q_proj.weight"), c.q_dim(), H, &L.q));
        DF_TRY(lin(lname(l, "self_attn.k_proj.weight"), c.kv_dim(), H, &L.k));
        DF_TRY(lin(lname(l, "self_attn.v_proj.weight"), c.kv_dim(), H, &L.v));
        DF_TRY(lin(lname(l, "self_attn.o_proj.weight"), H, c.q_dim(), &L.o));
        DF_TRY(lin(lname(l, "mlp.gate_proj.weight"), c.inter, H, &L.gate));
        DF_TRY(lin(lname(l, "mlp.up_proj.weight"), c.inter, H, &L.up));
        DF_TRY(lin(lname(l, "mlp.down_proj.weight"), H, c.inter, &L.down));
        DF_TRY(lin(lname(l, "attention_conv.kernel_projection.weight"), c.kp_dim(), H, &L.a_kp));
        DF_TRY(lin(lname(l, "mlp_conv.kernel_projection.weight"), c.kp_dim(), H, &L.m_kp));
    }
    fitq_k_ = std::make_unique<FitqKernels>();
    DF_TRY(fitq_k_->init(dev));

    format::Blake3Hasher h;
    static const char kDomain[] = "dynamo.dflash2.model_fp";
    h.update(kDomain, sizeof kDomain);
    h.update("fitq", 4);
    h.update(F.info().model_fp.data(), F.info().model_fp.size());
    model_fp_ = h.finalize();
    return Status::Ok();
}

Status Qwen4DFlash2::init_common(MetalDevice& dev, const DFlash2Options& opts) {
    const DFlash2Config& c = cfg_;
    if (opts.target_hidden != 0 && opts.target_hidden != c.target_hidden) {
        return bad("load: drafter tap width " + std::to_string(c.target_hidden) + " != target hidden " +
                   std::to_string(opts.target_hidden));
    }
    if (opts.target_tap_layers_allowed_max != 0) {
        for (uint32_t i = 0; i < c.num_taps; ++i) {
            if (c.target_layer_ids[i] > opts.target_tap_layers_allowed_max) {
                return bad("load: target_layer_ids[" + std::to_string(i) + "] = " +
                           std::to_string(c.target_layer_ids[i]) + " exceeds the target's allowed tap layer " +
                           std::to_string(opts.target_tap_layers_allowed_max));
            }
        }
    }
    target_vocab_    = opts.target_vocab ? opts.target_vocab : c.vocab;
    residency_shard_ = opts.residency_shard;
    if (residency_shard_ >= kMaxResidencyShards) return bad("load: residency_shard >= kMaxResidencyShards");
    if (c.fc_in() % 4 != 0) return fmt_err("fc input width must be a multiple of 4");

    DF_TRY(dev.get_pipeline("qw4_df_linear_bf16", &pipes_.linear));
    DF_TRY(dev.get_pipeline("qw4_df_rmsnorm", &pipes_.rmsnorm));
    DF_TRY(dev.get_pipeline("qw4_df_dyn_conv", &pipes_.conv));
    DF_TRY(dev.get_pipeline("qw4_df_qk_rope", &pipes_.rope));
    DF_TRY(dev.get_pipeline("qw4_df_attn", &pipes_.attn));
    DF_TRY(dev.get_pipeline("qw4_df_swiglu", &pipes_.swiglu));
    DF_TRY(dev.get_pipeline("qw4_df_tap_store", &pipes_.tap_store));
    DF_TRY(dev.get_pipeline("qw4_df_attn_split", &pipes_.attn_split));
    DF_TRY(dev.get_pipeline("qw4_df_attn_merge", &pipes_.attn_merge));
    DF_TRY(dev.get_pipeline("qw4_df_attn_merge_rot2048", &pipes_.attn_merge_rot));
    if (fmt_ == DFlash2WeightFormat::Fitq) {
        DF_TRY(dev.get_pipeline("qw4_df_rmsnorm_rot2048", &pipes_.rn_rot));
        DF_TRY(dev.get_pipeline("qw4_df_conv1_rmsnorm_rot2048", &pipes_.conv1_rn_rot));
        DF_TRY(dev.get_pipeline("qw4_df_conv0_rot2048", &pipes_.conv0_rot));
        DF_TRY(dev.get_pipeline("qw4_df_swiglu_rot2048", &pipes_.swiglu_rot));
        DF_TRY(dev.get_pipeline("qw4_df_rot2048_2d", &pipes_.rot2d));
    }

    // RoPE inverse frequencies, FP32 like torch's default init: 1 / theta ^ (float(2i) / hd).
    const uint32_t half = c.head_dim / 2;
    inv_freq_host_.resize(half);
    for (uint32_t i = 0; i < half; ++i) {
        inv_freq_host_[i] = 1.0f / std::pow(c.rope_theta, float(2 * i) / float(c.head_dim));
    }

    auto alloc = [&](uint64_t bytes, MetalBuffer* b) -> Status {
        DF_TRY(dev.alloc_shared(round_up(std::max<uint64_t>(bytes, 256), 256), 256, b));
        if (b->host_ptr != nullptr) std::memset(b->host_ptr, 0, b->size);
        scratch_list_.push_back(*b);
        scratch_bytes_ += b->size;
        return Status::Ok();
    };
    const uint64_t B = c.block_size, H = c.hidden, R = kDfMaxIngestRows;
    DF_TRY(alloc(half * 4ull, &inv_freq_));
    std::memcpy(inv_freq_.host_ptr, inv_freq_host_.data(), half * 4ull);
    DF_TRY(alloc(B * H * 2, &x0_));
    DF_TRY(alloc(B * H * 2, &x_));
    DF_TRY(alloc(B * H * 2, &n_));
    DF_TRY(alloc(B * c.kp_dim() * 2, &dyn_));
    DF_TRY(alloc(B * H * 2, &c_));
    DF_TRY(alloc(B * c.q_dim() * 2, &q_));
    DF_TRY(alloc(B * c.kv_dim() * 2, &kb_));
    DF_TRY(alloc(B * c.kv_dim() * 2, &vb_));
    DF_TRY(alloc(B * c.q_dim() * 2, &qr_));
    DF_TRY(alloc(B * c.q_dim() * 2, &att_));
    DF_TRY(alloc(B * H * 2, &o_));
    DF_TRY(alloc(B * c.inter * 2, &g_));
    DF_TRY(alloc(B * c.inter * 2, &u_));
    DF_TRY(alloc(B * c.inter * 2, &m_));
    DF_TRY(alloc(B * H * 2, &hfinal_));
    DF_TRY(alloc(B * c.sel_rank * 4, &selproj_));
    DF_TRY(alloc(R * H * 2, &ih_));
    DF_TRY(alloc(R * H * 2, &ihn_));
    DF_TRY(alloc(uint64_t(c.layers) * R * c.kv_dim() * 2, &ik_));
    DF_TRY(alloc(uint64_t(c.layers) * R * c.kv_dim() * 2, &iv_));
    // Phase J Split-KV gate (resolved once; zero env lookups on the hot path). One simdgroup per query head of the GQA
    // group => G * 32 threads must fit the split pipeline, and the kernel's tiles assume head_dim == 128, G <= 8.
    {
        const char* no_j = std::getenv("DYNAMO_NO_P6J_DF_SPLITKV");
        p6j_env_off_ = no_j != nullptr && no_j[0] != '\0' && std::string_view(no_j) != "0";
        const uint32_t G = c.kv_heads != 0 ? c.heads / c.kv_heads : 0u;
        p6j_gate_ = c.head_dim == 128 && c.kv_heads != 0 && c.heads % c.kv_heads == 0 && G >= 1 && G <= 8 &&
                    pipes_.attn_split.max_threads_per_threadgroup >= G * 32u;
        if (p6j_gate_ && !p6j_env_off_) {
            const uint64_t parts = uint64_t(16) * c.heads * kP6jMaxSplits;  // max_T = 16 rows
            DF_TRY(alloc(parts * 4u, &df_split_m_));
            DF_TRY(alloc(parts * 4u, &df_split_l_));
            DF_TRY(alloc(parts * c.head_dim * 4u, &df_split_o_));
        }
        p6j_on_ = p6j_gate_ && !p6j_env_off_;
    }
    if (fmt_ == DFlash2WeightFormat::Fitq) {
        const char* no_opt = std::getenv("DYNAMO_NO_P6B_DF_OPT");
        opt_on_ = !(no_opt != nullptr && no_opt[0] != '\0' && std::string_view(no_opt) != "0");
        fitq_kmax_ = std::max({c.fc_in(), c.inter, c.hidden, c.q_dim()});
        fitq_nmax_ = std::max({c.hidden, c.inter, c.kp_dim(), c.sel_rank, c.q_dim()});
        DF_TRY(alloc(fitq_linear_workspace_bytes(kDfMaxIngestRows, fitq_kmax_, fitq_nmax_, 8u), &fitq_ws_));
        // Phase H: shape gate (resolved once; zero env lookups on the hot path). The fused kernels are specialised
        // for hidden == 2048 and rot_in == 2048 on every linear; 2 * layers rotations must fit the 10-sign kernel.
        bool gate = opt_on_ && c.hidden == 2048 && c.inter % 2048 == 0 && c.q_dim() % 2048 == 0 &&
                    c.fc_in() % 2048 == 0 && c.block_size <= kMaxTokensPerStep && 2u * c.layers <= 10u &&
                    c.conv_groups != 0 && c.hidden % c.conv_groups == 0 && c.head_dim == 128;
        auto rot_ok = [&](const Lin& w) { return w.rot_in == 2048 && w.sign_in.valid() && w.k % 2048 == 0; };
        gate = gate && rot_ok(fc_) && rot_ok(selproj_w_);
        for (const Layer& L : layers_) {
            gate = gate && rot_ok(L.q) && rot_ok(L.k) && rot_ok(L.v) && rot_ok(L.o) && rot_ok(L.gate) &&
                   rot_ok(L.up) && rot_ok(L.down) && rot_ok(L.a_kp) && rot_ok(L.m_kp);
        }
        p6h_gate_ = gate;
        const char* no_h = std::getenv("DYNAMO_NO_P6H_DF_OPT");
        p6h_env_off_ = no_h != nullptr && no_h[0] != '\0' && std::string_view(no_h) != "0";
        p6h_opt_on_ = gate && !p6h_env_off_;
        if (gate) {
            xrm_slot_bytes_ = round_up(uint64_t(kMaxTokensPerStep) * fitq_kmax_ * 4u, 256u);
            DF_TRY(alloc(xrm_slot_bytes_ * 10u, &xrm_));
            DF_TRY(alloc(uint64_t(10u) * kRsSlotFloats * 4u, &rsm_));
            bool ro1_all = fc_.fq.rot_out == 1 && selproj_w_.fq.rot_out == 1;
            for (const Layer& L : layers_) {
                for (const Lin* w : {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down, &L.a_kp, &L.m_kp}) {
                    ro1_all = ro1_all && w->fq.rot_out == 1;
                }
            }
            p6h_nax16_ok_ = ro1_all;
            const char* nx = std::getenv("DYNAMO_P6H_DF_NAX16");
            p6h_nax16_ = p6h_opt_on_ && p6h_nax16_ok_ && nx != nullptr && nx[0] != '\0' && std::string_view(nx) != "0";
        }
        // Proven-winner defaults (all behind DYNAMO_NO_P6H_DF_OPT): gemv_ro1 for T <= 8, BM=16 for ingest n > 8.
        const char* nw = std::getenv("DYNAMO_NO_P6H_WIDE_BM16");
        p6h_bm16_ = fitq_k_ != nullptr && fitq_k_->opts().bm16;  // DYNAMO_NO_P6H_NAX_BM16=1 clears it
        p6h_wide_bm16_ = p6h_bm16_ && p6h_nax16_ok_ && !(nw != nullptr && nw[0] != '\0' && std::string_view(nw) != "0");
        p6h_ro1_ = fitq_k_ != nullptr && fitq_k_->opts().gemv_ro1;
        apply_fitq_p6h();
    }
    slots_.assign(opts.slots, Slot{});
    for (Slot& s : slots_) {
        DF_TRY(dev.alloc_shared(ring_bytes_per_slot(), kPage, &s.ring));
        if (s.ring.host_ptr != nullptr) std::memset(s.ring.host_ptr, 0, s.ring.size);
    }
    if (opts.wire_weights) {
        for (const MetalBuffer& b : weight_bufs_) DF_TRY(dev.add_to_residency_shard(residency_shard_, b));
        for (const Slot& s : slots_) DF_TRY(dev.add_to_residency_shard(residency_shard_, s.ring));
        for (const MetalBuffer& b : scratch_list_) DF_TRY(dev.add_to_residency_shard(residency_shard_, b));
        DF_TRY(dev.commit_residency_shards());
        for (const MetalBuffer& b : weight_bufs_) DF_TRY(dev.warmup_wire_buffer(b.view()));
    }
    return Status::Ok();
}

// =========================================================================================================
// Encoders
// =========================================================================================================
Status Qwen4DFlash2::encode_linear(MetalCommandStream& s, const Lin& w, const BufferView& x, uint32_t x_stride,
                                   uint32_t rows, const BufferView& y, uint32_t y_stride, bool out_f32,
                                   bool allow_split_k) {
    if (fmt_ == DFlash2WeightFormat::Bf16) {
        if (x_stride % 4 != 0 || w.k % 4 != 0) return bad("linear: k / x_stride must be multiples of 4");
        LinParams p{rows, w.n, w.k, x_stride, y_stride, out_f32 ? 1u : 0u, 0u, 0u};
        const BufferView b[3] = {x, w.bf16, y};
        s.dispatch_threadgroups(pipes_.linear, div_up(w.n, 8), div_up(rows, 8), 1, 256, 1, 1, b, 3, &p, sizeof p);
        return Status::Ok();
    }
    if (opt_on_ && rows <= kMaxTokensPerStep) {
        const uint64_t xr_bytes = std::max<uint64_t>(uint64_t(rows) * w.k * 4u, 16u);
        const BufferView x_rot = fitq_ws_.view(0, xr_bytes);
        const uint64_t saddr = w.sign_in.valid() ? w.sign_in.gpu_addr : 0ull;
        const bool hit = fq_rot_.valid && fq_rot_.x_addr == x.gpu_addr && fq_rot_.sign_addr == saddr &&
                         fq_rot_.rot_in == w.rot_in && fq_rot_.k == w.k && fq_rot_.rows == rows;
        if (!hit) {
            if (fq_rot_.valid) s.stage_barrier(StageBarrier::DispatchToDispatch);
            FitqRotInArgs r;
            r.x = x;
            r.sign_bits = w.sign_in;
            r.x_rot = x_rot;
            r.rows = rows;
            r.cols = w.k;
            r.rot_in = w.rot_in;
            r.x_stride = x_stride;
            r.out_stride = w.k;
            DF_TRY(fitq_k_->rot_in(s, r));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            fq_rot_ = FqRot{true, x.gpu_addr, saddr, w.rot_in, w.k, rows};
        }
        return encode_gemv_rot(s, w, x_rot, rows, y, y_stride, out_f32, allow_split_k);
    }
    rot_reset();
    FitqLinearArgs a;
    a.w         = w.fq;
    a.x         = x;
    a.sign_in   = w.sign_in;
    a.y         = y;
    a.workspace = fitq_ws_.view();
    a.rows      = rows;
    a.x_stride  = x_stride;
    a.y_stride  = y_stride;
    a.rot_in    = w.rot_in;
    a.split_k   = 1;
    a.out_f32   = out_f32;
    DF_TRY(fitq_k_->linear(s, a));
    s.stage_barrier(StageBarrier::DispatchToDispatch);  // the FITQ workspace is shared by every linear
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// Phase H helpers
// ---------------------------------------------------------------------------------------------------------
Status Qwen4DFlash2::encode_gemv_rot(MetalCommandStream& s, const Lin& w, const BufferView& x_rot, uint32_t rows,
                                     const BufferView& y, uint32_t y_stride, bool out_f32, bool allow_split_k) {
    const BufferView xbase = xrm_.view();
    if (p6h_nax16_ && x_rot.gpu_addr >= xbase.gpu_addr && x_rot.gpu_addr < xbase.gpu_addr + xbase.size) {
        // BF16 operand mode: x_rot is a slot of xrm_ holding rA(x') (+ row sums in rsm_) -> BM=16 NAX tile.
        const uint64_t slot = (x_rot.gpu_addr - xbase.gpu_addr) / xrm_slot_bytes_;
        FitqGemmNaxArgs g;
        g.code = w.fq.code;
        g.streams = w.fq.streams;
        g.s_row = w.fq.s_row;
        g.out_signs = w.fq.out_signs;
        g.x_bf16 = x_rot;
        g.row_sums = rsm_.view(slot * kRsSlotFloats * 4u, kRsSlotFloats * 4u);
        g.y = y;
        g.rows = rows;
        g.n = w.n;
        g.k = w.k;
        g.rot_out = w.fq.rot_out;
        g.unit = w.fq.unit;
        g.u8_direct = false;
        return fitq_k_->gemm_nax_bm16(s, g, out_f32, w.k, y_stride);
    }
    const uint64_t xr_cap = round_up(uint64_t(kMaxTokensPerStep) * fitq_kmax_ * 4u, 256u);
    const BufferView part = fitq_ws_.view(xr_cap, fitq_ws_.size - xr_cap);
    uint32_t sk = 1u;
    if (allow_split_k && (w.k % 16u) == 0u) {
        const uint32_t kt = w.k / 16u;
        if (w.n <= 512u && (kt % 8u) == 0u) sk = 8u;
        else if (w.n <= 2048u && (kt % 4u) == 0u) sk = 4u;
        if (uint64_t(sk) * kMaxTokensPerStep * w.n * 4u > part.size) sk = 1u;
    }
    FitqGemvArgs g;
    g.code = w.fq.code;
    g.streams = w.fq.streams;
    g.s_row = w.fq.s_row;
    g.out_signs = w.fq.out_signs;
    g.x_rot = x_rot;
    g.y = y;
    g.part = part;
    g.rows = rows;
    g.n = w.n;
    g.k = w.k;
    g.rot_out = w.fq.rot_out;
    g.split_k = sk;
    g.x_stride = w.k;
    g.y_stride = y_stride;
    g.unit = w.fq.unit;
    g.out_f32 = out_f32;
    return fitq_k_->gemv(s, g);
}

BufferView Qwen4DFlash2::xrot_slot(uint32_t slot, uint32_t rows, uint32_t k) const {
    return xrm_.view(uint64_t(slot) * xrm_slot_bytes_, std::max<uint64_t>(uint64_t(rows) * k * 4u, 16u));
}

void Qwen4DFlash2::fused_rmsnorm_rot(MetalCommandStream& s, const Vec& w, const BufferView& x, uint32_t x_stride,
                                     const BufferView& y, uint32_t rows, const BufferView* signs, uint32_t nsign) {
    FuseParams p;
    p.T = rows;
    p.H = cfg_.hidden;
    p.nsign = nsign;
    p.slot_stride = uint32_t(xrm_slot_bytes_ / 4u);
    p.out_stride = cfg_.hidden;
    p.x_stride = x_stride;
    p.bf16 = p6h_nax16_ ? 1u : 0u;
    p.rs_stride = kRsSlotFloats;
    p.eps = cfg_.rms_eps;
    BufferView b[15] = {x, w.buf, y, xrm_.view()};
    for (uint32_t i = 0; i < 10u; ++i) b[4 + i] = signs[i < nsign ? i : 0u];
    b[14] = rsm_.view();
    s.dispatch_threadgroups(pipes_.rn_rot, rows, 1, 1, 256, 1, 1, b, 15, &p, sizeof p);
}

void Qwen4DFlash2::fused_conv1_rmsnorm_rot(MetalCommandStream& s, const BufferView& x, const Vec& base,
                                           uint32_t branch, const BufferView& res, const Vec& w,
                                           const BufferView& x_out, const BufferView& n_out, const BufferView& sign,
                                           uint32_t rows) {
    FuseParams p;
    p.T = rows;
    p.H = cfg_.hidden;
    p.group_size = cfg_.conv_groups;
    p.G = cfg_.num_groups();
    p.branch = branch;
    p.has_res = res.valid() ? 1u : 0u;
    p.nsign = 1u;
    p.slot_stride = uint32_t(xrm_slot_bytes_ / 4u);
    p.out_stride = cfg_.hidden;
    p.bf16 = p6h_nax16_ ? 1u : 0u;
    p.rs_stride = kRsSlotFloats;
    p.eps = cfg_.rms_eps;
    const BufferView b[10] = {x, dyn_.view(), base.buf, res.valid() ? res : x, w.buf,
                              x_out, n_out, xrm_.view(), sign, rsm_.view()};
    s.dispatch_threadgroups(pipes_.conv1_rn_rot, rows, 1, 1, 256, 1, 1, b, 10, &p, sizeof p);
}

void Qwen4DFlash2::fused_conv0_rot(MetalCommandStream& s, const BufferView& x, const Vec& base,
                                   const BufferView* signs, uint32_t nsign, uint32_t rows) {
    FuseParams p;
    p.T = rows;
    p.H = cfg_.hidden;
    p.group_size = cfg_.conv_groups;
    p.G = cfg_.num_groups();
    p.nsign = nsign;
    p.slot_stride = uint32_t(xrm_slot_bytes_ / 4u);
    p.out_stride = cfg_.hidden;
    p.bf16 = p6h_nax16_ ? 1u : 0u;
    p.rs_stride = kRsSlotFloats;
    const BufferView b[8] = {x, dyn_.view(), base.buf, xrm_.view(),
                             signs[0], signs[nsign > 1 ? 1u : 0u], signs[nsign > 2 ? 2u : 0u], rsm_.view()};
    s.dispatch_threadgroups(pipes_.conv0_rot, rows, 1, 1, 256, 1, 1, b, 8, &p, sizeof p);
}

void Qwen4DFlash2::dispatch_rot2d(MetalCommandStream& s, const BufferView& x, uint32_t x_stride,
                                  const BufferView& sign, uint32_t slot, uint32_t rows, uint32_t cols) {
    // Parallel rot_in_b2048: grid (cols / 2048, rows) x one simdgroup. BF16 operand mode: all blocks of a row run
    // on one simdgroup so the row sum accumulates in a fixed block order.
    FuseParams p;
    p.T = rows;
    p.H = cols;
    p.out_stride = cols;
    p.x_stride = x_stride;
    p.slot_stride = uint32_t(xrm_slot_bytes_ / 4u);
    p.bf16 = p6h_nax16_ ? 1u : 0u;
    p.rs_stride = kRsSlotFloats;
    p.nblk = cols / 2048u;
    p.grid_blk = p6h_nax16_ ? 1u : p.nblk;
    // Rotated slot `slot`; the kernel writes slot 0 of the bound views, so bind slot-offset views.
    const BufferView xr = xrm_.view(uint64_t(slot) * xrm_slot_bytes_, xrm_slot_bytes_);
    const BufferView rs = rsm_.view(uint64_t(slot) * kRsSlotFloats * 4u, kRsSlotFloats * 4u);
    const BufferView b[4] = {x, sign, xr, rs};
    s.dispatch_threadgroups(pipes_.rot2d, p.grid_blk, rows, 1, 32, 1, 1, b, 4, &p, sizeof p);
}

uint32_t Qwen4DFlash2::p6j_plan_for(uint32_t span, uint32_t T, uint32_t nkv, uint32_t* chunk) noexcept {
    if (span < kP6jSplitMinSpan || T == 0 || T > 16u || nkv == 0) return 0;
    // ~4 CTAs per core on 40 cores, but never chunks below 64 keys (a tile is 32 keys); chunk is a multiple of 32.
    const uint32_t want = std::max(2u, div_up(160u, nkv * T));
    const uint32_t cap  = std::max(2u, span / 64u);
    const uint32_t S    = std::min({want, cap, kP6jMaxSplits});
    const uint32_t ch   = div_up(div_up(span, S), 32u) * 32u;
    *chunk = ch;
    return div_up(span, ch);
}

bool Qwen4DFlash2::encode_attn_split(MetalCommandStream& s, const BufferView& rk, const BufferView& rv,
                                     uint32_t anchor_pos, uint32_t T, uint32_t ctx_lo, const BufferView* rot_sign) {
    uint32_t chunk = 0;
    const uint32_t ns = p6j_plan(anchor_pos + T - ctx_lo, T, &chunk);
    if (ns == 0) return false;
    const DFlash2Config& c = cfg_;
    SplitParams p{};
    p.T = T;
    p.pos0 = anchor_pos;
    p.nq = c.heads;
    p.nkv = c.kv_heads;
    p.hd = c.head_dim;
    p.ring_cap = kDfKvRingCap;
    p.ctx_lo = ctx_lo;
    p.n_splits = ns;
    p.chunk = chunk;
    p.scale = 1.0f / std::sqrt(float(c.head_dim));
    const BufferView pm = df_split_m_.view(), pl = df_split_l_.view(), po = df_split_o_.view();
    {
        const BufferView b[6] = {qr_.view(), rk, rv, pm, pl, po};
        s.dispatch_threadgroups(pipes_.attn_split, c.kv_heads, T, ns, (c.heads / c.kv_heads) * 32u, 1, 1, b, 6, &p,
                                sizeof p);
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    if (rot_sign != nullptr) {
        const uint32_t qd = c.q_dim();
        p.bf16 = p6h_nax16_ ? 1u : 0u;
        p.out_stride = qd;
        p.nblk = qd / 2048u;
        p.grid_blk = p6h_nax16_ ? 1u : p.nblk;
        const BufferView xr = xrm_.view(0, xrm_slot_bytes_);
        const BufferView rs = rsm_.view(0, kRsSlotFloats * 4u);
        const BufferView b[6] = {pm, pl, po, *rot_sign, xr, rs};
        s.dispatch_threadgroups(pipes_.attn_merge_rot, p.grid_blk, T, 1, 32, 1, 1, b, 6, &p, sizeof p);
    } else {
        const BufferView b[4] = {pm, pl, po, att_.view()};
        s.dispatch_threadgroups(pipes_.attn_merge, c.heads, T, 1, 32, 1, 1, b, 4, &p, sizeof p);
    }
    return true;
}

Status Qwen4DFlash2::encode_block_fused(MetalCommandStream& s, uint32_t slot, uint32_t anchor_pos, uint32_t T,
                                        uint32_t ctx_lo) {
    const DFlash2Config& c = cfg_;
    Slot& S = slots_[slot];
    const uint32_t H = c.hidden, kvd = c.kv_dim(), qd = c.q_dim();
    const uint64_t rb = uint64_t(kDfKvRingCap) * kvd * 2;
    const auto barrier = [&s]() { s.stage_barrier(StageBarrier::DispatchToDispatch); };

    // Layer 0 input norm + the a_kp rotation (the caller already issued the entry barrier).
    {
        const BufferView sg[1] = {layers_[0].a_kp.sign_in};
        fused_rmsnorm_rot(s, layers_[0].ln1, x0_.view(), H, n_.view(), T, sg, 1);
    }
    barrier();
    for (uint32_t l = 0; l < c.layers; ++l) {
        const Layer& L = layers_[l];
        const BufferView res = (l == 0) ? x0_.view() : x_.view();
        const BufferView rk = S.ring.view(ring_layer_off(l, 0), rb);
        const BufferView rv = S.ring.view(ring_layer_off(l, 1), rb);
        // ---- attention half ----
        DF_TRY(encode_gemv_rot(s, L.a_kp, xrot_slot(0, T, H), T, dyn_.view(), c.kp_dim(), false, true));
        barrier();
        {
            const BufferView sg[3] = {L.q.sign_in, L.k.sign_in, L.v.sign_in};
            fused_conv0_rot(s, n_.view(), L.a_base, sg, 3, T);
        }
        barrier();
        // q / k / v read distinct rotated slots and write distinct outputs: no barrier between them (sk == 1).
        DF_TRY(encode_gemv_rot(s, L.q, xrot_slot(0, T, H), T, q_.view(), qd, false, false));
        DF_TRY(encode_gemv_rot(s, L.k, xrot_slot(1, T, H), T, kb_.view(), kvd, false, false));
        DF_TRY(encode_gemv_rot(s, L.v, xrot_slot(2, T, H), T, vb_.view(), kvd, false, false));
        barrier();
        {
            RopeParams p{T, c.heads, c.kv_heads, c.head_dim, anchor_pos, kDfKvRingCap, 0u, 0u, c.rms_eps, 0u, 0u, 0u};
            const BufferView b[9] = {q_.view(), kb_.view(), vb_.view(), L.q_norm.buf, L.k_norm.buf,
                                     qr_.view(), rk, rv, inv_freq_.view()};
            s.dispatch_threadgroups(pipes_.rope, c.heads + 2 * c.kv_heads, T, 1, c.head_dim, 1, 1, b, 9, &p, sizeof p);
        }
        barrier();
        if (!encode_attn_split(s, rk, rv, anchor_pos, T, ctx_lo, &L.o.sign_in)) {  // Phase J: split + merge_rot2048
            AttnParams p{T, anchor_pos, c.heads, c.kv_heads, c.head_dim, kDfKvRingCap, ctx_lo, 0u,
                         1.0f / std::sqrt(float(c.head_dim)), 0u, 0u, 0u};
            const BufferView b[4] = {qr_.view(), rk, rv, att_.view()};
            s.dispatch_threadgroups(pipes_.attn, c.heads, T, 1, 128, 1, 1, b, 4, &p, sizeof p);
            barrier();
            dispatch_rot2d(s, att_.view(), qd, L.o.sign_in, 0u, T, qd);
        }
        barrier();
        DF_TRY(encode_gemv_rot(s, L.o, xrot_slot(0, T, qd), T, o_.view(), H, false, true));
        barrier();
        // conv(branch 1, res) + ln2 rmsnorm + m_kp rotation.
        fused_conv1_rmsnorm_rot(s, o_.view(), L.a_base, 1, res, L.ln2, x_.view(), n_.view(), L.m_kp.sign_in, T);
        barrier();
        // ---- MLP half ----
        DF_TRY(encode_gemv_rot(s, L.m_kp, xrot_slot(0, T, H), T, dyn_.view(), c.kp_dim(), false, true));
        barrier();
        {
            const BufferView sg[2] = {L.gate.sign_in, L.up.sign_in};
            fused_conv0_rot(s, n_.view(), L.m_base, sg, 2, T);
        }
        barrier();
        DF_TRY(encode_gemv_rot(s, L.gate, xrot_slot(0, T, H), T, g_.view(), c.inter, false, false));
        DF_TRY(encode_gemv_rot(s, L.up, xrot_slot(1, T, H), T, u_.view(), c.inter, false, false));
        barrier();
        {
            FuseParams p;
            p.T = T;
            p.H = c.inter;
            p.nsign = 1u;
            p.out_stride = c.inter;
            p.slot_stride = uint32_t(xrm_slot_bytes_ / 4u);
            p.bf16 = p6h_nax16_ ? 1u : 0u;
            p.rs_stride = kRsSlotFloats;
            p.nblk = c.inter / 2048u;
            p.grid_blk = p6h_nax16_ ? 1u : p.nblk;
            const BufferView b[5] = {g_.view(), u_.view(), xrot_slot(0, T, c.inter), L.down.sign_in, rsm_.view()};
            s.dispatch_threadgroups(pipes_.swiglu_rot, p.grid_blk, T, 1, 32, 1, 1, b, 5, &p, sizeof p);
        }
        barrier();
        DF_TRY(encode_gemv_rot(s, L.down, xrot_slot(0, T, c.inter), T, o_.view(), H, false, true));
        barrier();
        // conv(branch 1, res = x_) + next layer's ln1 (or the final norm) + the next a_kp (or selproj) rotation.
        const bool last = (l + 1 == c.layers);
        fused_conv1_rmsnorm_rot(s, o_.view(), L.m_base, 1, x_.view(), last ? final_norm_ : layers_[l + 1].ln1,
                                x_.view(), last ? hfinal_.view() : n_.view(),
                                last ? selproj_w_.sign_in : layers_[l + 1].a_kp.sign_in, T);
        barrier();
    }
    DF_TRY(encode_gemv_rot(s, selproj_w_, xrot_slot(0, T, H), T, selproj_.view(), c.sel_rank, true, true));
    barrier();
    return Status::Ok();
}

Status Qwen4DFlash2::encode_ingest_fused(MetalCommandStream& s, uint32_t slot, const BufferView& x, uint32_t stride,
                                         uint32_t n, uint32_t r0) {
    const DFlash2Config& c = cfg_;
    Slot& S = slots_[slot];
    const uint32_t H = c.hidden, kvd = c.kv_dim();
    const auto barrier = [&s]() { s.stage_barrier(StageBarrier::DispatchToDispatch); };
    // fc: parallel (blocks x rows) rotation, then the split-K GEMV.
    dispatch_rot2d(s, x, stride, fc_.sign_in, 0u, n, fc_.k);
    barrier();
    DF_TRY(encode_gemv_rot(s, fc_, xrot_slot(0, n, fc_.k), n, ih_.view(), H, false, true));
    barrier();
    // hidden_norm + all 2 * layers (k, v) rotations of the normed rows in one dispatch.
    BufferView signs[10];
    const uint32_t nsign = 2u * c.layers;
    for (uint32_t l = 0; l < c.layers; ++l) {
        signs[2 * l]     = layers_[l].k.sign_in;
        signs[2 * l + 1] = layers_[l].v.sign_in;
    }
    fused_rmsnorm_rot(s, hidden_norm_, ih_.view(), H, ihn_.view(), n, signs, nsign);
    barrier();
    const uint64_t lstride = uint64_t(kDfMaxIngestRows) * kvd * 2;
    for (uint32_t l = 0; l < c.layers; ++l) {  // 2 * layers independent GEMVs (split_k == 1, distinct slots / outputs)
        DF_TRY(encode_gemv_rot(s, layers_[l].k, xrot_slot(2 * l, n, H), n, ik_.view(l * lstride, lstride), kvd, false,
                               false));
        DF_TRY(encode_gemv_rot(s, layers_[l].v, xrot_slot(2 * l + 1, n, H), n, iv_.view(l * lstride, lstride), kvd,
                               false, false));
    }
    barrier();
    encode_ingest_ropes(s, S, n, r0);
    barrier();
    return Status::Ok();
}

void Qwen4DFlash2::encode_ingest_ropes(MetalCommandStream& s, Slot& S, uint32_t n, uint32_t r0) {
    const DFlash2Config& c = cfg_;
    const uint32_t kvd = c.kv_dim();
    const uint64_t lstride = uint64_t(kDfMaxIngestRows) * kvd * 2;
    for (uint32_t l = 0; l < c.layers; ++l) {
        const BufferView kin = ik_.view(l * lstride, lstride);
        RopeParams p{n, 0u, c.kv_heads, c.head_dim, r0, kDfKvRingCap, 0u, 0u, c.rms_eps, 0u, 0u, 0u};
        const uint64_t rb = uint64_t(kDfKvRingCap) * kvd * 2;
        const BufferView b[9] = {kin,
                                 kin,
                                 iv_.view(l * lstride, lstride),
                                 layers_[l].k_norm.buf,
                                 layers_[l].k_norm.buf,
                                 kin,  // q_out: never written (nq = 0)
                                 S.ring.view(ring_layer_off(l, 0), rb),
                                 S.ring.view(ring_layer_off(l, 1), rb),
                                 inv_freq_.view()};
        s.dispatch_threadgroups(pipes_.rope, 2 * c.kv_heads, n, 1, c.head_dim, 1, 1, b, 9, &p, sizeof p);
    }
}

void Qwen4DFlash2::apply_fitq_p6h() noexcept {
    if (!fitq_k_) return;
    FitqOpts o = fitq_k_->opts();
    o.gemv_ro1 = p6h_opt_on_ && p6h_ro1_;  // p6h off => the exact pre-Phase-H kernels
    o.bm16 = p6h_opt_on_ && p6h_bm16_ && p6h_wide_bm16_;
    fitq_k_->set_opts(o);
}

void Qwen4DFlash2::set_p6h_opt(bool on) noexcept {
    p6h_opt_on_ = on && p6h_gate_ && !p6h_env_off_;  // DYNAMO_NO_P6H_DF_OPT=1 at load is sticky
    if (!p6h_opt_on_) p6h_nax16_ = false;
    apply_fitq_p6h();
}

void Qwen4DFlash2::set_p6h_gemv_ro1(bool on) noexcept {
    p6h_ro1_ = on;
    apply_fitq_p6h();
}

bool Qwen4DFlash2::wide_ingest_ok(uint32_t n) const {
    if (!p6h_opt_on_ || !p6h_wide_ingest_ || n <= kMaxTokensPerStep || n > kDfMaxIngestRows) return false;
    const FitqOpts& fo = fitq_k_->opts();
    if (!fo.nax || fo.a8_prefill) return false;  // the routed linear() takes the same NAX path only then
    const uint64_t need = round_up(uint64_t(n) * cfg_.hidden * 2u, 256u) + round_up(uint64_t(n) * 4u, 256u);
    if (need > xrm_slot_bytes_) return false;
    for (const Layer& L : layers_) {
        const FitqCodeInfo* ck = fitq_code_info(L.k.fq.code);
        const FitqCodeInfo* cv = fitq_code_info(L.v.fq.code);
        if (ck == nullptr || cv == nullptr || ck->plain || cv->plain) return false;
        if (L.k.fq.rot_out != 1 || L.v.fq.rot_out != 1) return false;
    }
    return true;
}

// ingest rows > 8 (NAX): the 10 (k, v) projections are independent, so the 10 prefill rotations run concurrently
// (distinct slots), one barrier, then the 10 GEMMs run concurrently, one barrier. Same kernels / operands as
// FitqKernels::linear => bit-identical to the sequential path with BM=64; BM=16 (p6h_nax16_) is tolerance-equal.
Status Qwen4DFlash2::encode_ingest_wide(MetalCommandStream& s, uint32_t slot, const BufferView& x, uint32_t stride,
                                        uint32_t n, uint32_t r0) {
    const DFlash2Config& c = cfg_;
    Slot& S = slots_[slot];
    const uint32_t H = c.hidden, kvd = c.kv_dim();
    const auto barrier = [&s]() { s.stage_barrier(StageBarrier::DispatchToDispatch); };
    if (p6h_wide_bm16_) {  // fc_ [N = 2048]: BM=16 beats BM=64 at every M <= 64 (barriered single-dispatch ABBA)
        const uint32_t K = fc_.k;
        const BufferView xb = fitq_ws_.view(0, uint64_t(n) * K * 2u);
        const BufferView rs = fitq_ws_.view(round_up(uint64_t(n) * K * 2u, 256u), std::max<uint64_t>(uint64_t(n) * 4u, 16u));
        FitqRotInArgs r;
        r.x = x;
        r.sign_bits = fc_.sign_in;
        r.x_bf16 = xb;
        r.row_sums = rs;
        r.rows = n;
        r.cols = K;
        r.rot_in = fc_.rot_in;
        r.x_stride = stride;
        r.out_stride = K;
        DF_TRY(fitq_k_->rot_in_prefill(s, r));
        barrier();
        FitqGemmNaxArgs g;
        g.code = fc_.fq.code;
        g.streams = fc_.fq.streams;
        g.s_row = fc_.fq.s_row;
        g.out_signs = fc_.fq.out_signs;
        g.x_bf16 = xb;
        g.row_sums = rs;
        g.y = ih_.view();
        g.rows = n;
        g.n = fc_.n;
        g.k = K;
        g.rot_out = fc_.fq.rot_out;
        g.unit = fc_.fq.unit;
        DF_TRY(fitq_k_->gemm_nax_bm16(s, g, false, K, H));
        barrier();
    } else {
        DF_TRY(encode_linear(s, fc_, x, stride, n, ih_.view(), H, false, true));  // ends with its own barrier
    }
    encode_rmsnorm(s, hidden_norm_, ih_.view(), H, ihn_.view(), n);
    barrier();
    const uint64_t lstride = uint64_t(kDfMaxIngestRows) * kvd * 2;
    const uint64_t rs_off = round_up(uint64_t(n) * H * 2u, 256u);
    const uint64_t rs_bytes = std::max<uint64_t>(uint64_t(n) * 4u, 16u);
    for (uint32_t i = 0; i < 2u * c.layers; ++i) {
        const Lin& W = (i & 1u) ? layers_[i >> 1].v : layers_[i >> 1].k;
        FitqRotInArgs r;
        r.x = ihn_.view();
        r.sign_bits = W.sign_in;
        r.x_bf16 = xrm_.view(uint64_t(i) * xrm_slot_bytes_, uint64_t(n) * H * 2u);
        r.row_sums = xrm_.view(uint64_t(i) * xrm_slot_bytes_ + rs_off, rs_bytes);
        r.rows = n;
        r.cols = W.k;
        r.rot_in = W.rot_in;
        r.x_stride = H;
        r.out_stride = W.k;
        DF_TRY(fitq_k_->rot_in_prefill(s, r));
    }
    barrier();
    for (uint32_t i = 0; i < 2u * c.layers; ++i) {
        const uint32_t l = i >> 1;
        const Lin& W = (i & 1u) ? layers_[l].v : layers_[l].k;
        FitqGemmNaxArgs g;
        g.code = W.fq.code;
        g.streams = W.fq.streams;
        g.s_row = W.fq.s_row;
        g.out_signs = W.fq.out_signs;
        g.x_bf16 = xrm_.view(uint64_t(i) * xrm_slot_bytes_, uint64_t(n) * H * 2u);
        g.row_sums = xrm_.view(uint64_t(i) * xrm_slot_bytes_ + rs_off, rs_bytes);
        g.y = (i & 1u) ? iv_.view(l * lstride, lstride) : ik_.view(l * lstride, lstride);
        g.rows = n;
        g.n = W.n;
        g.k = W.k;
        g.rot_out = W.fq.rot_out;
        g.unit = W.fq.unit;
        g.u8_direct = false;
        // N = 256 (<= 512) and n <= 64: the BM=16 tile always wins (160 vs 20 threadgroups across the 10 matrices).
        DF_TRY(p6h_wide_bm16_ ? fitq_k_->gemm_nax_bm16(s, g, false, W.k, kvd)
                              : fitq_k_->gemm_nax(s, g, false, W.k, kvd));
    }
    barrier();
    encode_ingest_ropes(s, S, n, r0);
    barrier();
    return Status::Ok();
}

void Qwen4DFlash2::encode_rmsnorm(MetalCommandStream& s, const Vec& w, const BufferView& x, uint32_t x_stride,
                                  const BufferView& y, uint32_t rows) {
    NormParams p{rows, cfg_.hidden, x_stride, cfg_.hidden, cfg_.rms_eps, 0u, 0u, 0u};
    const BufferView b[3] = {x, w.buf, y};
    s.dispatch_threadgroups(pipes_.rmsnorm, rows, 1, 1, 256, 1, 1, b, 3, &p, sizeof p);
}

void Qwen4DFlash2::encode_conv(MetalCommandStream& s, const BufferView& x, const BufferView& dyn, const Vec& base,
                               uint32_t branch, const BufferView& res, const BufferView& out, uint32_t rows) {
    ConvParams p{rows, cfg_.hidden, cfg_.conv_groups, cfg_.num_groups(), branch, res.valid() ? 1u : 0u, 0u, 0u};
    const BufferView b[5] = {x, dyn, base.buf, res.valid() ? res : x, out};
    s.dispatch_threadgroups(pipes_.conv, div_up(cfg_.hidden, 256), rows, 1, 256, 1, 1, b, 5, &p, sizeof p);
}

Status Qwen4DFlash2::encode_tap_store(MetalCommandStream& s, const BufferView& src, uint32_t src_stride,
                                      const BufferView& dst, uint32_t dst_stride, uint32_t rows,
                                      uint32_t cols) const {
    if (rows == 0 || cols == 0) return Status::Ok();
    if (src_stride < cols || dst_stride < cols || !src.valid() || !dst.valid() ||
        src.size < (uint64_t(rows - 1) * src_stride + cols) * 2 || dst.size < (uint64_t(rows - 1) * dst_stride + cols) * 2) {
        return bad("tap_store: bad views / strides");
    }
    SwigluParams p{rows, cols, src_stride, dst_stride};
    const BufferView b[2] = {src, dst};
    s.dispatch_threadgroups(pipes_.tap_store, div_up(cols, 256), rows, 1, 256, 1, 1, b, 2, &p, sizeof p);
    return Status::Ok();
}

Status Qwen4DFlash2::encode_ingest(MetalCommandStream& s, uint32_t slot, const BufferView& taps,
                                   uint32_t tap_row_stride_elems, uint32_t rows, uint32_t pos0) {
    if (slot >= slots_.size()) return bad("ingest: slot out of range");
    if (rows == 0) return Status::Ok();
    const DFlash2Config& c = cfg_;
    const uint32_t stride = tap_row_stride_elems ? tap_row_stride_elems : c.fc_in();
    if (stride < c.fc_in() || stride % 4 != 0) return bad("ingest: tap row stride");
    if (!taps.valid() || taps.size < (uint64_t(rows - 1) * stride + c.fc_in()) * 2) return bad("ingest: taps too small");
    if (uint64_t(pos0) + rows > 0xFFFFFFF0ull) return bad("ingest: position overflow");
    Slot& S = slots_[slot];
    const uint32_t end = pos0 + rows;
    if (pos0 > S.kv_len) S.valid_lo = pos0;  // hole: keys below pos0 are unknown
    // Rows older than the last window are never visible to a future anchor (>= end): skip them.
    const uint32_t keep_lo = (end > c.sliding_window - 1) ? std::max(pos0, end - (c.sliding_window - 1)) : pos0;

    s.stage_barrier(StageBarrier::DispatchToDispatch);
    rot_reset();
    const uint32_t kvd = c.kv_dim();
    for (uint32_t r0 = keep_lo; r0 < end; r0 += kDfMaxIngestRows) {
        const uint32_t n = std::min(kDfMaxIngestRows, end - r0);
        const BufferView x = taps.slice(uint64_t(r0 - pos0) * stride * 2, uint64_t(n - 1) * stride * 2 + c.fc_in() * 2);
        rot_reset();
        if (p6h_opt_on_ && n <= kMaxTokensPerStep) {
            DF_TRY(encode_ingest_fused(s, slot, x, stride, n, r0));
            continue;
        }
        if (wide_ingest_ok(n)) {
            DF_TRY(encode_ingest_wide(s, slot, x, stride, n, r0));
            continue;
        }
        DF_TRY(encode_linear(s, fc_, x, stride, n, ih_.view(), c.hidden, false, true));
        // n > 8 (p6h): FitqKernels::linear already ends with the stage barrier.
        if (!(p6h_opt_on_ && n > kMaxTokensPerStep)) s.stage_barrier(StageBarrier::DispatchToDispatch);
        encode_rmsnorm(s, hidden_norm_, ih_.view(), c.hidden, ihn_.view(), n);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        rot_reset();
        const uint64_t lstride = uint64_t(kDfMaxIngestRows) * kvd * 2;
        for (uint32_t l = 0; l < c.layers; ++l) {
            DF_TRY(encode_linear(s, layers_[l].k, ihn_.view(), c.hidden, n, ik_.view(l * lstride, lstride), kvd, false, false));
            DF_TRY(encode_linear(s, layers_[l].v, ihn_.view(), c.hidden, n, iv_.view(l * lstride, lstride), kvd, false, false));
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        for (uint32_t l = 0; l < c.layers; ++l) {
            const BufferView kin = ik_.view(l * lstride, lstride);
            RopeParams p{n, 0u, c.kv_heads, c.head_dim, r0, kDfKvRingCap, 0u, 0u, c.rms_eps, 0u, 0u, 0u};
            const uint64_t rb = uint64_t(kDfKvRingCap) * kvd * 2;
            const BufferView b[9] = {kin,
                                     kin,
                                     iv_.view(l * lstride, lstride),
                                     layers_[l].k_norm.buf,
                                     layers_[l].k_norm.buf,
                                     kin,  // q_out: never written (nq = 0)
                                     S.ring.view(ring_layer_off(l, 0), rb),
                                     S.ring.view(ring_layer_off(l, 1), rb),
                                     inv_freq_.view()};
            s.dispatch_threadgroups(pipes_.rope, 2 * c.kv_heads, n, 1, c.head_dim, 1, 1, b, 9, &p, sizeof p);
        }
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }
    S.kv_len = end;
    return Status::Ok();
}

Status Qwen4DFlash2::encode_block(MetalCommandStream& s, uint32_t slot, uint32_t anchor_pos, uint32_t k) {
    if (slot >= slots_.size()) return bad("block: slot out of range");
    const DFlash2Config& c = cfg_;
    if (k == 0 || k + 1 > c.block_size) return bad("block: k must be 1..block_size - 1");
    Slot& S = slots_[slot];
    if (anchor_pos > S.kv_len) return bad("block: anchor_pos > kv_len (ingest the context first)");
    if (anchor_pos < S.valid_lo) return bad("block: anchor_pos < valid_pos_lo");
    S.kv_len = anchor_pos;  // block rows overwrite ring rows >= anchor_pos
    const uint32_t T  = k + 1;
    const uint32_t W1 = c.sliding_window - 1;
    const uint32_t ctx_lo = std::max(S.valid_lo, anchor_pos > W1 ? anchor_pos - W1 : 0u);
    const uint32_t H = c.hidden, kvd = c.kv_dim(), qd = c.q_dim();
    const uint64_t rb = uint64_t(kDfKvRingCap) * kvd * 2;
    const auto barrier = [&s]() { s.stage_barrier(StageBarrier::DispatchToDispatch); };

    barrier();
    rot_reset();
    if (p6h_opt_on_ && T <= kMaxTokensPerStep) return encode_block_fused(s, slot, anchor_pos, T, ctx_lo);
    for (uint32_t l = 0; l < c.layers; ++l) {
        const Layer& L = layers_[l];
        const BufferView res = (l == 0) ? x0_.view() : x_.view();
        const BufferView rk = S.ring.view(ring_layer_off(l, 0), rb);
        const BufferView rv = S.ring.view(ring_layer_off(l, 1), rb);
        // ---- attention half ----
        encode_rmsnorm(s, L.ln1, res, H, n_.view(), T);
        barrier();
        rot_reset();
        DF_TRY(encode_linear(s, L.a_kp, n_.view(), H, T, dyn_.view(), c.kp_dim(), false, true));
        barrier();
        encode_conv(s, n_.view(), dyn_.view(), L.a_base, 0, BufferView{}, c_.view(), T);
        barrier();
        rot_reset();
        DF_TRY(encode_linear(s, L.q, c_.view(), H, T, q_.view(), qd, false, false));
        DF_TRY(encode_linear(s, L.k, c_.view(), H, T, kb_.view(), kvd, false, false));
        DF_TRY(encode_linear(s, L.v, c_.view(), H, T, vb_.view(), kvd, false, false));
        barrier();
        {
            RopeParams p{T, c.heads, c.kv_heads, c.head_dim, anchor_pos, kDfKvRingCap, 0u, 0u, c.rms_eps, 0u, 0u, 0u};
            const BufferView b[9] = {q_.view(), kb_.view(), vb_.view(), L.q_norm.buf, L.k_norm.buf,
                                     qr_.view(), rk, rv, inv_freq_.view()};
            s.dispatch_threadgroups(pipes_.rope, c.heads + 2 * c.kv_heads, T, 1, c.head_dim, 1, 1, b, 9, &p, sizeof p);
        }
        barrier();
        if (!encode_attn_split(s, rk, rv, anchor_pos, T, ctx_lo, nullptr)) {  // Phase J: Split-KV + plain merge
            AttnParams p{T, anchor_pos, c.heads, c.kv_heads, c.head_dim, kDfKvRingCap, ctx_lo, 0u,
                         1.0f / std::sqrt(float(c.head_dim)), 0u, 0u, 0u};
            const BufferView b[4] = {qr_.view(), rk, rv, att_.view()};
            s.dispatch_threadgroups(pipes_.attn, c.heads, T, 1, 128, 1, 1, b, 4, &p, sizeof p);
        }
        barrier();
        rot_reset();
        DF_TRY(encode_linear(s, L.o, att_.view(), qd, T, o_.view(), H, false, true));
        barrier();
        encode_conv(s, o_.view(), dyn_.view(), L.a_base, 1, res, x_.view(), T);
        barrier();
        // ---- MLP half ----
        encode_rmsnorm(s, L.ln2, x_.view(), H, n_.view(), T);
        barrier();
        rot_reset();
        DF_TRY(encode_linear(s, L.m_kp, n_.view(), H, T, dyn_.view(), c.kp_dim(), false, true));
        barrier();
        encode_conv(s, n_.view(), dyn_.view(), L.m_base, 0, BufferView{}, c_.view(), T);
        barrier();
        rot_reset();
        DF_TRY(encode_linear(s, L.gate, c_.view(), H, T, g_.view(), c.inter, false, false));
        DF_TRY(encode_linear(s, L.up, c_.view(), H, T, u_.view(), c.inter, false, false));
        barrier();
        {
            SwigluParams p{T, c.inter, 0u, 0u};
            const BufferView b[3] = {g_.view(), u_.view(), m_.view()};
            s.dispatch_threadgroups(pipes_.swiglu, div_up(c.inter, 256), T, 1, 256, 1, 1, b, 3, &p, sizeof p);
        }
        barrier();
        rot_reset();
        DF_TRY(encode_linear(s, L.down, m_.view(), c.inter, T, o_.view(), H, false, true));
        barrier();
        encode_conv(s, o_.view(), dyn_.view(), L.m_base, 1, x_.view(), x_.view(), T);
        barrier();
    }
    encode_rmsnorm(s, final_norm_, x_.view(), H, hfinal_.view(), T);
    barrier();
    rot_reset();
    DF_TRY(encode_linear(s, selproj_w_, hfinal_.view(), H, T, selproj_.view(), c.sel_rank, true, true));
    barrier();
    return Status::Ok();
}

// =========================================================================================================
// Select / slot state
// =========================================================================================================
Status Qwen4DFlash2::select_rows(const float* target_logits, const float* selproj_rows, uint32_t k,
                                 int32_t anchor_tok, uint32_t anchor_pos, float temperature, uint64_t seed,
                                 float cum_cut, int32_t eos_id, DFlash2Draft* out) const {
    DFlash2SelectArgs a;
    a.target_logits = target_logits;
    a.vocab_stride  = target_vocab_;
    a.selproj       = selproj_rows;
    a.pred_cb       = pred_cb_;
    a.succ_cb       = succ_cb_;
    a.cb_rows       = cfg_.vocab;
    a.rank          = cfg_.sel_rank;
    a.k             = k;
    a.anchor_tok    = anchor_tok;
    a.anchor_pos    = anchor_pos;
    a.temperature   = temperature;
    a.seed          = seed;
    a.cum_cut       = cum_cut;
    a.eos_id        = eos_id;
    return dflash2_select(a, out);
}

Status Qwen4DFlash2::select(const float* target_logits, uint32_t k, int32_t anchor_tok, uint32_t anchor_pos,
                            float temperature, uint64_t seed, float cum_cut, int32_t eos_id,
                            DFlash2Draft* out) const {
    if (selproj_.host_ptr == nullptr) return err(ErrorCode::Unsupported, "select: selproj has no host view");
    const float* rows = static_cast<const float*>(selproj_.host_ptr) + cfg_.sel_rank;  // hfinal row 1
    return select_rows(target_logits, rows, k, anchor_tok, anchor_pos, temperature, seed, cum_cut, eos_id, out);
}

Status Qwen4DFlash2::select_top16(const float* cand_vals, const int32_t* cand_ids, uint32_t k, int32_t anchor_tok,
                                  uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut,
                                  int32_t eos_id, DFlash2Draft* out) const {
    if (selproj_.host_ptr == nullptr) return err(ErrorCode::Unsupported, "select: selproj has no host view");
    DFlash2SelectTop16Args a;
    a.cand_vals   = cand_vals;
    a.cand_ids    = cand_ids;
    a.selproj     = static_cast<const float*>(selproj_.host_ptr) + cfg_.sel_rank;
    a.pred_cb     = pred_cb_;
    a.succ_cb     = succ_cb_;
    a.cb_rows     = cfg_.vocab;
    a.rank        = cfg_.sel_rank;
    a.k           = k;
    a.anchor_tok  = anchor_tok;
    a.anchor_pos  = anchor_pos;
    a.temperature = temperature;
    a.seed        = seed;
    a.cum_cut     = cum_cut;
    a.eos_id      = eos_id;
    return dflash2_select_top16(a, out);
}

uint32_t Qwen4DFlash2::kv_len(uint32_t slot) const noexcept {
    return slot < slots_.size() ? slots_[slot].kv_len : 0;
}
uint32_t Qwen4DFlash2::valid_pos_lo(uint32_t slot) const noexcept {
    return slot < slots_.size() ? slots_[slot].valid_lo : 0;
}
void Qwen4DFlash2::rollback(uint32_t slot, uint32_t new_len) noexcept {
    if (slot >= slots_.size()) return;
    Slot& S = slots_[slot];
    S.kv_len   = std::min(S.kv_len, new_len);
    S.valid_lo = std::min(S.valid_lo, S.kv_len);
}
void Qwen4DFlash2::reset_slot(uint32_t slot, uint32_t valid_pos_lo) noexcept {
    if (slot >= slots_.size()) return;
    slots_[slot].kv_len   = valid_pos_lo;
    slots_[slot].valid_lo = valid_pos_lo;
}
const uint16_t* Qwen4DFlash2::ring_host(uint32_t slot) const noexcept {
    return slot < slots_.size() ? static_cast<const uint16_t*>(slots_[slot].ring.host_ptr) : nullptr;
}

// =========================================================================================================
// CPU reference (FP32 elementwise / FP64 dot products; same BF16 rounding points as the kernels)
// =========================================================================================================
namespace {

void ref_linear(const Qwen4DFlash2::Lin& w, const uint16_t* x, uint32_t x_stride, uint32_t rows, uint16_t* y,
                float* yf, uint32_t y_stride) {
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* xr = x + size_t(r) * x_stride;
        for (uint32_t n = 0; n < w.n; ++n) {
            const uint16_t* wr = w.host + size_t(n) * w.k;
            double acc = 0.0;
            for (uint32_t i = 0; i < w.k; ++i) acc += double(bf(xr[i])) * double(bf(wr[i]));
            if (yf != nullptr) {
                yf[size_t(r) * y_stride + n] = static_cast<float>(acc);
            } else {
                y[size_t(r) * y_stride + n] = ra(static_cast<float>(acc));
            }
        }
    }
}

void ref_rmsnorm(const uint16_t* w, const uint16_t* x, uint32_t x_stride, uint32_t dim, uint32_t rows, float eps,
                 uint16_t* y, uint32_t y_stride) {
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* xr = x + size_t(r) * x_stride;
        double ss = 0.0;
        for (uint32_t i = 0; i < dim; ++i) ss += double(bf(xr[i])) * double(bf(xr[i]));
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss) / float(dim) + eps);
        for (uint32_t i = 0; i < dim; ++i) y[size_t(r) * y_stride + i] = ra((bf(xr[i]) * inv) * bf(w[i]));
    }
}

void ref_conv(const uint16_t* x, const uint16_t* dyn, const uint16_t* base, uint32_t branch, const uint16_t* res,
              uint16_t* out, uint32_t T, uint32_t H, uint32_t gsize, uint32_t G) {
    for (uint32_t t = 0; t < T; ++t) {
        const uint16_t* drow = dyn + size_t(t) * 4 * G + size_t(2 * branch) * G;
        const uint16_t* brow = base + size_t(2 * branch) * H;
        for (uint32_t ch = 0; ch < H; ++ch) {
            const uint32_t g = ch / gsize;
            float acc = (bf(brow[ch]) + bf(drow[g])) * bf(x[size_t(t) * H + ch]);
            if (t > 0) acc = acc + (bf(brow[H + ch]) + bf(drow[G + g])) * bf(x[size_t(t - 1) * H + ch]);
            if (res != nullptr) acc = acc + bf(res[size_t(t) * H + ch]);
            out[size_t(t) * H + ch] = ra(acc);
        }
    }
}

// One head: RMSNorm (w) + NeoX RoPE at `pos` -> out (BF16).
void ref_head_rope(const uint16_t* in, const uint16_t* w, uint32_t hd, float eps, uint32_t pos, const float* inv_freq,
                   uint16_t* out) {
    double ss = 0.0;
    for (uint32_t d = 0; d < hd; ++d) ss += double(bf(in[d])) * double(bf(in[d]));
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) / float(hd) + eps);
    float xn[256];
    for (uint32_t d = 0; d < hd; ++d) xn[d] = bf(ra((bf(in[d]) * inv) * bf(w[d])));
    const uint32_t half = hd / 2;
    for (uint32_t d = 0; d < hd; ++d) {
        const uint32_t i = d < half ? d : d - half;
        const float angle = float(pos) * inv_freq[i];
        const float cs = std::cos(angle), sn = std::sin(angle);
        const float other = xn[d < half ? d + half : d - half];
        out[d] = ra(d < half ? (xn[d] * cs - other * sn) : (xn[d] * cs + other * sn));
    }
}

}  // namespace

DFlash2RefSlot Qwen4DFlash2::new_ref_slot() const {
    DFlash2RefSlot r;
    r.ring.assign(size_t(ring_bytes_per_slot() / 2), 0);
    return r;
}

void Qwen4DFlash2::ref_ingest_rows(DFlash2RefSlot* st, const uint16_t* taps, uint32_t stride, uint32_t rows,
                                   uint32_t pos0) const {
    const DFlash2Config& c = cfg_;
    const uint32_t H = c.hidden, kvd = c.kv_dim();
    std::vector<uint16_t> h(size_t(rows) * H), hn(size_t(rows) * H), kk(size_t(rows) * kvd), vv(size_t(rows) * kvd);
    ref_linear(fc_, taps, stride, rows, h.data(), nullptr, H);
    ref_rmsnorm(hidden_norm_.host, h.data(), H, H, rows, c.rms_eps, hn.data(), H);
    for (uint32_t l = 0; l < c.layers; ++l) {
        ref_linear(layers_[l].k, hn.data(), H, rows, kk.data(), nullptr, kvd);
        ref_linear(layers_[l].v, hn.data(), H, rows, vv.data(), nullptr, kvd);
        uint16_t* rk = st->ring.data() + ring_layer_off(l, 0) / 2;
        uint16_t* rv = st->ring.data() + ring_layer_off(l, 1) / 2;
        for (uint32_t r = 0; r < rows; ++r) {
            const size_t slot = size_t((pos0 + r) % kDfKvRingCap);
            for (uint32_t hh = 0; hh < c.kv_heads; ++hh) {
                ref_head_rope(kk.data() + size_t(r) * kvd + hh * c.head_dim, layers_[l].k_norm.host, c.head_dim,
                              c.rms_eps, pos0 + r, inv_freq_host_.data(), rk + slot * kvd + hh * c.head_dim);
            }
            std::memcpy(rv + slot * kvd, vv.data() + size_t(r) * kvd, size_t(kvd) * 2);
        }
    }
}

Status Qwen4DFlash2::reference_ingest(DFlash2RefSlot* st, const uint16_t* taps, uint32_t tap_row_stride_elems,
                                      uint32_t rows, uint32_t pos0) const {
    if (fmt_ != DFlash2WeightFormat::Bf16) return err(ErrorCode::Unsupported, "reference: BF16 drafters only");
    if (st == nullptr || taps == nullptr || st->ring.size() * 2 != ring_bytes_per_slot()) return bad("reference_ingest");
    if (rows == 0) return Status::Ok();
    const DFlash2Config& c = cfg_;
    const uint32_t stride = tap_row_stride_elems ? tap_row_stride_elems : c.fc_in();
    const uint32_t end = pos0 + rows;
    if (pos0 > st->kv_len) st->valid_pos_lo = pos0;
    const uint32_t keep_lo = (end > c.sliding_window - 1) ? std::max(pos0, end - (c.sliding_window - 1)) : pos0;
    ref_ingest_rows(st, taps + size_t(keep_lo - pos0) * stride, stride, end - keep_lo, keep_lo);
    st->kv_len = end;
    return Status::Ok();
}

Status Qwen4DFlash2::reference_block(DFlash2RefSlot* st, const uint16_t* x0, uint32_t anchor_pos, uint32_t k,
                                     std::vector<uint16_t>* hfinal, std::vector<float>* selproj) const {
    if (fmt_ != DFlash2WeightFormat::Bf16) return err(ErrorCode::Unsupported, "reference: BF16 drafters only");
    if (st == nullptr || x0 == nullptr || hfinal == nullptr || selproj == nullptr) return bad("reference_block");
    const DFlash2Config& c = cfg_;
    if (k == 0 || k + 1 > c.block_size) return bad("reference_block: k");
    if (anchor_pos > st->kv_len || anchor_pos < st->valid_pos_lo) return bad("reference_block: anchor_pos");
    st->kv_len = anchor_pos;
    const uint32_t T = k + 1, H = c.hidden, kvd = c.kv_dim(), qd = c.q_dim(), I = c.inter, hd = c.head_dim;
    const uint32_t W1 = c.sliding_window - 1;
    const uint32_t ctx_lo = std::max(st->valid_pos_lo, anchor_pos > W1 ? anchor_pos - W1 : 0u);
    const uint32_t gqa = c.heads / c.kv_heads;
    std::vector<uint16_t> x(x0, x0 + size_t(T) * H), n(size_t(T) * H), dyn(size_t(T) * c.kp_dim()), cc(size_t(T) * H);
    std::vector<uint16_t> q(size_t(T) * qd), kb(size_t(T) * kvd), vb(size_t(T) * kvd), qr(size_t(T) * qd);
    std::vector<uint16_t> att(size_t(T) * qd), o(size_t(T) * H), g(size_t(T) * I), u(size_t(T) * I), m(size_t(T) * I);
    std::vector<double> sc;
    for (uint32_t l = 0; l < c.layers; ++l) {
        const Layer& L = layers_[l];
        uint16_t* rk = st->ring.data() + ring_layer_off(l, 0) / 2;
        uint16_t* rv = st->ring.data() + ring_layer_off(l, 1) / 2;
        ref_rmsnorm(L.ln1.host, x.data(), H, H, T, c.rms_eps, n.data(), H);
        ref_linear(L.a_kp, n.data(), H, T, dyn.data(), nullptr, c.kp_dim());
        ref_conv(n.data(), dyn.data(), L.a_base.host, 0, nullptr, cc.data(), T, H, c.conv_groups, c.num_groups());
        ref_linear(L.q, cc.data(), H, T, q.data(), nullptr, qd);
        ref_linear(L.k, cc.data(), H, T, kb.data(), nullptr, kvd);
        ref_linear(L.v, cc.data(), H, T, vb.data(), nullptr, kvd);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t pos = anchor_pos + t;
            const size_t slot = size_t(pos % kDfKvRingCap);
            for (uint32_t h = 0; h < c.heads; ++h) {
                ref_head_rope(q.data() + size_t(t) * qd + h * hd, L.q_norm.host, hd, c.rms_eps, pos,
                              inv_freq_host_.data(), qr.data() + size_t(t) * qd + h * hd);
            }
            for (uint32_t h = 0; h < c.kv_heads; ++h) {
                ref_head_rope(kb.data() + size_t(t) * kvd + h * hd, L.k_norm.host, hd, c.rms_eps, pos,
                              inv_freq_host_.data(), rk + slot * kvd + h * hd);
            }
            std::memcpy(rv + slot * kvd, vb.data() + size_t(t) * kvd, size_t(kvd) * 2);
        }
        const double scale = 1.0 / std::sqrt(double(hd));
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t qpos = anchor_pos + t;
            for (uint32_t h = 0; h < c.heads; ++h) {
                const uint32_t hk = h / gqa;
                const uint16_t* qv = qr.data() + size_t(t) * qd + h * hd;
                sc.assign(size_t(qpos - ctx_lo + 1), 0.0);
                double mx = -std::numeric_limits<double>::infinity();
                for (uint32_t kp = ctx_lo; kp <= qpos; ++kp) {
                    const uint16_t* kv = rk + size_t(kp % kDfKvRingCap) * kvd + hk * hd;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) dot += double(bf(qv[d])) * double(bf(kv[d]));
                    sc[kp - ctx_lo] = dot * scale;
                    mx = std::max(mx, sc[kp - ctx_lo]);
                }
                double sum = 0.0;
                for (double& v : sc) {
                    v = std::exp(v - mx);
                    sum += v;
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t kp = ctx_lo; kp <= qpos; ++kp) {
                        acc += sc[kp - ctx_lo] * double(bf(rv[size_t(kp % kDfKvRingCap) * kvd + hk * hd + d]));
                    }
                    att[size_t(t) * qd + h * hd + d] = ra(static_cast<float>(acc / sum));
                }
            }
        }
        ref_linear(L.o, att.data(), qd, T, o.data(), nullptr, H);
        ref_conv(o.data(), dyn.data(), L.a_base.host, 1, x.data(), x.data(), T, H, c.conv_groups, c.num_groups());
        ref_rmsnorm(L.ln2.host, x.data(), H, H, T, c.rms_eps, n.data(), H);
        ref_linear(L.m_kp, n.data(), H, T, dyn.data(), nullptr, c.kp_dim());
        ref_conv(n.data(), dyn.data(), L.m_base.host, 0, nullptr, cc.data(), T, H, c.conv_groups, c.num_groups());
        ref_linear(L.gate, cc.data(), H, T, g.data(), nullptr, I);
        ref_linear(L.up, cc.data(), H, T, u.data(), nullptr, I);
        for (size_t i = 0; i < m.size(); ++i) {
            const float gv = bf(g[i]);
            m[i] = ra(bf(ra(gv / (1.0f + std::exp(-gv)))) * bf(u[i]));
        }
        ref_linear(L.down, m.data(), I, T, o.data(), nullptr, H);
        ref_conv(o.data(), dyn.data(), L.m_base.host, 1, x.data(), x.data(), T, H, c.conv_groups, c.num_groups());
    }
    hfinal->assign(size_t(T) * H, 0);
    ref_rmsnorm(final_norm_.host, x.data(), H, H, T, c.rms_eps, hfinal->data(), H);
    selproj->assign(size_t(T) * c.sel_rank, 0.0f);
    ref_linear(selproj_w_, hfinal->data(), H, T, nullptr, selproj->data(), c.sel_rank);
    return Status::Ok();
}

}  // namespace dynamo::qwen4

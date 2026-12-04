// src/model/dflash_drafter.cpp — Native Metal 4.0 Block-Diffusion DFlash2 Speculative Drafter

#include "dflash_drafter.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unordered_map>

namespace dynamo::inkling2 {

namespace {

inline constexpr uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

const std::array<float, 256>& fp8_e4m3_lut() noexcept {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> t{};
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint32_t s = (b >> 7) & 1u;
            const uint32_t e = (b >> 3) & 0xFu;
            const uint32_t m = b & 0x7u;
            float v = 0.0f;
            if (e == 0u) {
                v = std::ldexp(static_cast<float>(m), -9);
            } else if (e == 15u && m == 7u) {
                v = 0.0f; // E4M3FN NaN guard
            } else {
                v = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
            }
            t[b] = s ? -v : v;
        }
        return t;
    }();
    return kLut;
}

// Multi-threaded ModelOpt NVFP4 QAT dequantization (`e2m1[nibble] * fp8_e4m3(scale) * scale_2`) -> BF16 [N, K].
void dequant_modelopt_nvfp4_to_bf16(const uint8_t* w_u8,
                                    const uint8_t* sc_fp8,
                                    float sc2,
                                    uint32_t N,
                                    uint32_t K,
                                    uint16_t* dst_bf16) {
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const auto& lut = fp8_e4m3_lut();
    const uint32_t K_bytes  = K / 2u;
    const uint32_t K_blocks = K / 16u;
    auto worker = [&](uint32_t n_beg, uint32_t n_end) {
        for (uint32_t n = n_beg; n < n_end; ++n) {
            const uint8_t* wrow = w_u8   + static_cast<size_t>(n) * K_bytes;
            const uint8_t* srow = sc_fp8 + static_cast<size_t>(n) * K_blocks;
            uint16_t*      drow = dst_bf16 + static_cast<size_t>(n) * K;
            for (uint32_t b = 0u; b < K_blocks; ++b) {
                const float sc = lut[srow[b]] * sc2;
                const uint8_t* wb = wrow + static_cast<size_t>(b) * 8u;
                uint16_t*      db = drow + static_cast<size_t>(b) * 16u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t u = wb[j];
                    db[2u * j + 0u] = f32_to_bf16(kE2M1[u & 0x0Fu] * sc);
                    db[2u * j + 1u] = f32_to_bf16(kE2M1[u >> 4u]   * sc);
                }
            }
        }
    };
    const uint64_t work = static_cast<uint64_t>(N) * K;
    const uint32_t nt = (work >= 262144ULL) ? std::min<uint32_t>(8u, N) : 1u;
    if (nt <= 1u) {
        worker(0u, N);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(nt);
    const uint32_t step = (N + nt - 1u) / nt;
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint32_t b = t * step;
        const uint32_t e = std::min(N, b + step);
        if (b < e) ths.emplace_back(worker, b, e);
    }
    for (auto& th : ths) th.join();
}

// Parameter structs matching shaders/dflash_ops.metal & shaders/dspark_ops.metal
struct DFlashLookupParams {
    uint32_t num_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t pad0;
};

struct DFlashConcatParams {
    uint32_t num_rows;
    uint32_t hidden_size;
    uint32_t pad0;
    uint32_t pad1;
};

struct DFlashBlockInputParams {
    uint32_t hidden_size;
    uint32_t block_size;
    uint32_t seq_len;
    uint32_t pad0;
};

struct DFlashNormParams {
    uint32_t num_rows;
    uint32_t dim;
    uint32_t src_row_offset;
    float    eps;
    uint32_t seq_stride;
    uint32_t pack_k;
    uint32_t pad0;
    uint32_t pad1;
};

struct DFlashDynConvParams {
    uint32_t T;
    uint32_t H;
    uint32_t G;
    uint32_t K_conv;
    uint32_t branch_idx;
    uint32_t add_residual;
    uint32_t seq_len;
    uint32_t pack_k;
    float    eps;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DFlashLinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_scales;
    uint32_t out_f32;
    uint32_t add_residual;
    uint32_t row_offset_w;
    uint32_t pad0;
};

struct DFlashNvfp4LinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t seg0_n;
    uint32_t seg1_n;
    uint32_t out_f32;
    uint32_t row_offset_w;
    uint32_t pad0;
    float    sc2_0;
    float    sc2_1;
    float    sc2_2;
    float    pad1;
};

struct DFlashQkRopeParams {
    uint32_t M;
    uint32_t pos0;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t has_q;
    float    eps;
    float    rope_theta;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DFlashAttnParams {
    uint32_t T;
    uint32_t pos0;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t window;
    uint32_t num_splits;
    float    attn_scale;
    uint32_t valid_pos_lo;
    uint32_t pad1;
    uint32_t pad2;
};

struct DFlashTop16Params {
    uint32_t vocab_size;
    uint32_t num_rows;
    uint32_t num_chunks;
    uint32_t row_stride;
};

struct DFlashKpConvParams {
    uint32_t M;
    uint32_t H;
    uint32_t G;
    uint32_t K_conv;
    uint32_t seq_len;
    uint32_t has_scales;
    uint32_t pad0;
    uint32_t pad1;
};

struct DFlashWriteKvAll5Params {
    uint32_t chunk;
    uint32_t pos0;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t num_layers;
    float    eps;
    float    rope_theta;
};

struct DFlashConcatGatherParams {
    uint32_t num_rows;
    uint32_t hidden_size;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t src_row[64];
};

struct DFlashWriteKvAll5BatchParams {
    uint32_t chunk;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t num_layers;
    uint32_t pad0;
    float    eps;
    float    rope_theta;
    uint32_t slot_idx[64];
    uint32_t pos[64];
};

struct DFlashConcatFcInt8Params {
    uint32_t M;
    uint32_t N;
    uint32_t H;
    uint32_t is_gather;
    uint32_t src_row[64];
};

struct DFlashIngestKvProjNvfp4Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t kv_dim;
    float    kv_sc2[10];
    uint32_t pad[2];
};

struct DFlashV015LargeBatchIngestParams {
    uint32_t num_streams;
    uint32_t total_rows;
    uint32_t H;
    uint32_t N;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t num_layers;
    float    eps;
    float    rope_theta;
    uint32_t total_m_tiles;
    uint32_t flags;
    uint32_t out_off[16];
    uint32_t num_commit[16];
    uint32_t tap_row_off[16];
    uint32_t pos0[16];
    uint32_t tile_start[16];
};

struct DFlashTop16CandParams {
    uint32_t vocab_size;
    uint32_t num_rows;
    uint32_t num_chunks;
    uint32_t row_stride;
    uint32_t K_draft;
    uint32_t top_k;
    uint32_t rank;
    uint32_t batch_count;
    uint32_t out_stride;
    int32_t  eos_token_id;
    uint32_t ignore_eos_mask;
    uint32_t min_draft_k;
    uint32_t vocab_cb;
    uint32_t write_cand_probs;
    float    softcap;
    float    step_tau;
    float    cum_cut;
    uint32_t pad0;
    uint32_t anchor_pos[16];
    float    stream_temp[16];
    uint32_t seed_lo[16];
    uint32_t seed_hi[16];
};

struct DFlashUnembedTop16S1Params {
    uint32_t vocab_size;
    uint32_t num_rows;
    uint32_t num_chunks;
    uint32_t K;
    uint32_t scale_stride;
    float    scalar_scale;
    uint32_t pad0;
    uint32_t pad1;
};

struct DFlashIngestKvAll5Nvfp4Params {
    uint32_t chunk;
    uint32_t H;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t num_layers;
    float    eps;
    float    rope_theta;
    float    kv_sc2[10];
    uint32_t slot_idx[64];
    uint32_t pos[64];
};

struct DFlashBatchRopeParams {
    uint32_t T;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t batch_count;
    uint32_t layer_idx;
    uint32_t pad0;
    float    eps;
    float    rope_theta;
    uint32_t pos0[16];
};

struct DFlashBatchAttnParams {
    uint32_t T;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t window;
    uint32_t max_splits;
    uint32_t batch_count;
    uint32_t layer_idx;
    float    attn_scale;
    uint32_t pos0[16];
    uint32_t valid_pos_lo[16];
    uint32_t num_splits[16];
};

struct DFlashQuantFp8Params {
    uint32_t N;
    uint32_t K;
    uint32_t scale_stride;
    float    scalar_scale;
};

struct DFlashSelectorParams {
    uint32_t K_draft;
    uint32_t top_k;
    uint32_t rank;
    uint32_t anchor_pos;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t  eos_token_id;
    uint32_t ignore_eos;
    float    softcap;
    float    temperature;
    uint32_t batch_count;
    uint32_t out_stride;
    uint32_t anchor_pos4[4];
    float    step_tau;
    float    cum_cut;
    uint32_t min_draft_k;
    uint32_t vocab_cb;
};

struct DFlashSelectorBatchParams {
    uint32_t K_draft;
    uint32_t top_k;
    uint32_t rank;
    uint32_t batch_count;
    uint32_t out_stride;
    int32_t  eos_token_id;
    uint32_t ignore_eos_mask;
    uint32_t min_draft_k;
    uint32_t vocab_cb;
    float    softcap;
    float    step_tau;
    float    cum_cut;
    uint32_t anchor_pos[16];
    float    stream_temp[16];
    uint32_t seed_lo[16];
    uint32_t seed_hi[16];
};
static_assert(sizeof(DFlashSelectorBatchParams) == 304u, "DFlashSelectorBatchParams ABI mismatch");

struct DFlashBatchQkvRopeParams {
    uint32_t T;
    uint32_t H;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t batch_count;
    uint32_t layer_idx;
    uint32_t has_scales;
    uint32_t sc_stride;
    uint32_t group_shift;
    uint32_t pad0;
    float    eps;
    float    rope_theta;
    uint32_t pos0[16];
};

struct DFlashBatchQkvRopeNvfp4Params {
    uint32_t T;
    uint32_t H;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t batch_count;
    uint32_t layer_idx;
    float    eps;
    float    rope_theta;
    float    sc2_q;
    float    sc2_k;
    float    sc2_v;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    uint32_t pos0[16];
};
static_assert(sizeof(DFlashBatchQkvRopeNvfp4Params) == 128u, "DFlashBatchQkvRopeNvfp4Params ABI mismatch");

struct DFlashProjConvNormParams {
    uint32_t M;
    uint32_t H;
    uint32_t K;
    uint32_t has_scales;
    uint32_t sc_stride;
    uint32_t group_shift;
    uint32_t G;
    uint32_t K_conv;
    uint32_t seq_len;
    uint32_t pack_k;
    float    eps;
    uint32_t pad0;
};

struct DSparkUnembedFp8Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_f32;
    uint32_t scale_stride;
    uint32_t pad0;
    float    scalar_scale;
    uint32_t pad1;
};

struct DSparkGemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_f32;
    uint32_t add_residual;
    uint32_t amax_stride;
    float    outer_denom;
    uint32_t pad;
};

struct DFlashTreeBuildParams {
    uint32_t K_draft;
    uint32_t max_tree_rows;
    uint32_t top_k;
    uint32_t rank;
    uint32_t anchor_pos;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t  eos_token_id;
    uint32_t ignore_eos;
    uint32_t tree_enabled;
    uint32_t vocab_cb;
    uint32_t min_draft_k;
    float    softcap;
    float    temperature;
    float    step_tau;
    float    cum_cut;
    float    tau_branch_top1;
    float    tau_alt;
    float    tau_alt3;
    float    tau_branch_path;
    float    tau_branch_path3;
    float    tau_ext_step;
    float    tau_ext_path;
    uint32_t max_branch_s;
    uint32_t max_branch_depth;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DFlashCompactTapsParams {
    uint32_t H;
    uint32_t win_len;
    uint32_t win_lanes[16];
    uint32_t pad0;
    uint32_t pad1;
};

static_assert(sizeof(DFlashTreeOutput) == 1416u, "DFlashTreeOutput ABI mismatch");

struct SafeTensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin_off = 0;
    uint64_t end_off   = 0;
};

// Minimal zero-dependency JSON parser for safetensors header & DFlash2 config.json
void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

std::string parse_json_str(const std::string& s, size_t& i) {
    if (i >= s.size() || s[i] != '"') return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
        }
        out.push_back(s[i++]);
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

void skip_json_val(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') {
        (void)parse_json_str(s, i);
    } else if (s[i] == '{') {
        ++i;
        skip_ws(s, i);
        while (i < s.size() && s[i] != '}') {
            (void)parse_json_str(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            skip_json_val(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; skip_ws(s, i); }
        }
        if (i < s.size() && s[i] == '}') ++i;
    } else if (s[i] == '[') {
        ++i;
        skip_ws(s, i);
        while (i < s.size() && s[i] != ']') {
            skip_json_val(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; skip_ws(s, i); }
        }
        if (i < s.size() && s[i] == ']') ++i;
    } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               !std::isspace(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    }
}

bool parse_safetensors_header(const std::string& hdr,
                              std::unordered_map<std::string, SafeTensorInfo>* out) {
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;
    skip_ws(hdr, i);
    while (i < hdr.size() && hdr[i] != '}') {
        std::string key = parse_json_str(hdr, i);
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != ':') return false;
        ++i;
        skip_ws(hdr, i);
        if (key == "__metadata__") {
            skip_json_val(hdr, i);
        } else if (i < hdr.size() && hdr[i] == '{') {
            SafeTensorInfo info{};
            ++i;
            skip_ws(hdr, i);
            while (i < hdr.size() && hdr[i] != '}') {
                std::string fk = parse_json_str(hdr, i);
                skip_ws(hdr, i);
                if (i >= hdr.size() || hdr[i] != ':') return false;
                ++i;
                skip_ws(hdr, i);
                if (fk == "dtype") {
                    info.dtype = parse_json_str(hdr, i);
                } else if (fk == "shape" && hdr[i] == '[') {
                    ++i;
                    skip_ws(hdr, i);
                    while (i < hdr.size() && hdr[i] != ']') {
                        char* endp = nullptr;
                        uint64_t v = std::strtoull(hdr.c_str() + i, &endp, 10);
                        i = static_cast<size_t>(endp - hdr.c_str());
                        info.shape.push_back(v);
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') { ++i; skip_ws(hdr, i); }
                    }
                    if (i < hdr.size() && hdr[i] == ']') ++i;
                } else if (fk == "data_offsets" && hdr[i] == '[') {
                    ++i;
                    skip_ws(hdr, i);
                    char* endp = nullptr;
                    info.begin_off = std::strtoull(hdr.c_str() + i, &endp, 10);
                    i = static_cast<size_t>(endp - hdr.c_str());
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ',') ++i;
                    skip_ws(hdr, i);
                    info.end_off = std::strtoull(hdr.c_str() + i, &endp, 10);
                    i = static_cast<size_t>(endp - hdr.c_str());
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    skip_json_val(hdr, i);
                }
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') { ++i; skip_ws(hdr, i); }
            }
            if (i < hdr.size() && hdr[i] == '}') ++i;
            (*out)[key] = std::move(info);
        } else {
            skip_json_val(hdr, i);
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') { ++i; skip_ws(hdr, i); }
    }
    return true;
}

bool extract_json_int(const std::string& json, const char* key, uint32_t* out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size() || !std::isdigit(static_cast<unsigned char>(json[pos]))) return false;
    *out = static_cast<uint32_t>(std::strtoul(json.c_str() + pos, nullptr, 10));
    return true;
}

bool extract_json_float(const std::string& json, const char* key, float* out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    char* endp = nullptr;
    float v = std::strtof(json.c_str() + pos, &endp);
    if (endp == json.c_str() + pos) return false;
    *out = v;
    return true;
}

// Quantize BF16 [N, K] into symmetric per-row INT8 + F32 scales
void quantize_bf16_rows_to_int8(const uint16_t* src,
                                uint32_t N,
                                uint32_t K,
                                int8_t* dst_q,
                                float* dst_sc) {
    for (uint32_t n = 0; n < N; ++n) {
        const uint16_t* row = src + static_cast<size_t>(n) * K;
        float max_abs = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            const float av = std::fabs(bf16_to_f32(row[k]));
            if (av > max_abs) max_abs = av;
        }
        const float sc  = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        dst_sc[n] = sc;
        int8_t* qrow = dst_q + static_cast<size_t>(n) * K;
        for (uint32_t k = 0; k < K; ++k) {
            const long q = std::lrintf(bf16_to_f32(row[k]) * inv);
            qrow[k] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
        }
    }
}

// Quantize BF16 [N, K] into symmetric per-row INT4 (two's complement [-7, 7], low nibble = 2j, high nibble = 2j+1)
void quantize_bf16_rows_to_int4(const uint16_t* src,
                                uint32_t N,
                                uint32_t K,
                                uint8_t* dst_q,
                                float* dst_sc) {
    const uint32_t K_bytes = K / 2u;
    for (uint32_t n = 0; n < N; ++n) {
        const uint16_t* row = src + static_cast<size_t>(n) * K;
        float max_abs = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            const float av = std::fabs(bf16_to_f32(row[k]));
            if (av > max_abs) max_abs = av;
        }
        const float sc  = (max_abs > 1e-12f) ? (max_abs / 7.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        dst_sc[n] = sc;
        uint8_t* qrow = dst_q + static_cast<size_t>(n) * K_bytes;
        for (uint32_t kb = 0; kb < K_bytes; ++kb) {
            const long q0 = std::clamp<long>(std::lrintf(bf16_to_f32(row[2u * kb + 0u]) * inv), -7L, 7L);
            const long q1 = std::clamp<long>(std::lrintf(bf16_to_f32(row[2u * kb + 1u]) * inv), -7L, 7L);
            qrow[kb] = static_cast<uint8_t>((q0 & 0x0FL) | ((q1 & 0x0FL) << 4));
        }
    }
}

// Multi-threaded symmetric Grouped (`G=64` or `G=32`) INT4 quantization (`dst_q [N, K/2]`, `dst_sc [K/G, scale_row_stride]`).
void quantize_bf16_rows_to_int4_g64(const uint16_t* src,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t row_offset,
                                    uint32_t scale_row_stride,
                                    uint8_t* dst_q,
                                    float* dst_sc,
                                    uint32_t group_size = 64u) {
    const uint32_t K_bytes  = K / 2u;
    const uint32_t n_groups = K / group_size;
    const uint32_t half_g   = group_size / 2u;
    auto worker = [&](uint32_t n_beg, uint32_t n_end) {
        for (uint32_t n = n_beg; n < n_end; ++n) {
            const uint16_t* row = src + static_cast<size_t>(n) * K;
            uint8_t* qrow = dst_q + static_cast<size_t>(n) * K_bytes;
            const uint32_t gn = row_offset + n;
            for (uint32_t kg = 0u; kg < n_groups; ++kg) {
                const uint32_t k0 = kg * group_size;
                float max_abs = 0.0f;
                for (uint32_t k = 0u; k < group_size; ++k) {
                    const float av = std::fabs(bf16_to_f32(row[k0 + k]));
                    if (av > max_abs) max_abs = av;
                }
                const float sc  = (max_abs > 1e-12f) ? (max_abs / 7.0f) : 0.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                dst_sc[static_cast<size_t>(kg) * scale_row_stride + gn] = sc;
                for (uint32_t kb = 0u; kb < half_g; ++kb) {
                    const long q0 = std::clamp<long>(std::lrintf(bf16_to_f32(row[k0 + 2u * kb + 0u]) * inv), -7L, 7L);
                    const long q1 = std::clamp<long>(std::lrintf(bf16_to_f32(row[k0 + 2u * kb + 1u]) * inv), -7L, 7L);
                    qrow[kg * half_g + kb] = static_cast<uint8_t>((q0 & 0x0FL) | ((q1 & 0x0FL) << 4));
                }
            }
        }
    };
    const uint64_t work = static_cast<uint64_t>(N) * K;
    const uint32_t nt = (work >= 262144ULL) ? std::min<uint32_t>(8u, N) : 1u;
    if (nt <= 1u) {
        worker(0u, N);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(nt);
    const uint32_t step = (N + nt - 1u) / nt;
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint32_t b = t * step;
        const uint32_t e = std::min(N, b + step);
        if (b < e) ths.emplace_back(worker, b, e);
    }
    for (auto& th : ths) th.join();
}

// Quantize kernel_projection [2*2*G, H] into group-packed [G, 4=(b0k0,b0k1,b1k0,b1k1), H/2] G=64/G=32 INT4.
void quantize_kp_bf16_to_int4_g64(const uint16_t* src,
                                  uint32_t G,
                                  uint32_t K_conv,
                                  uint32_t H,
                                  uint8_t* dst_q,
                                  float* dst_sc,
                                  uint32_t group_size = 64u) {
    const uint32_t N_kp     = 4u * G;
    const uint32_t H_bytes  = H / 2u;
    const uint32_t n_groups = H / group_size;
    const uint32_t half_g   = group_size / 2u;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t src_rows[4] = {
            (0u * K_conv + 0u) * G + g,
            (0u * K_conv + (K_conv > 1u ? 1u : 0u)) * G + g,
            (1u * K_conv + 0u) * G + g,
            (1u * K_conv + (K_conv > 1u ? 1u : 0u)) * G + g,
        };
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t dst_row = g * 4u + sub;
            const uint16_t* row = src + static_cast<size_t>(src_rows[sub]) * H;
            uint8_t* qrow = dst_q + static_cast<size_t>(dst_row) * H_bytes;
            for (uint32_t kg = 0u; kg < n_groups; ++kg) {
                const uint32_t k0 = kg * group_size;
                float max_abs = 0.0f;
                for (uint32_t k = 0u; k < group_size; ++k) {
                    const float av = std::fabs(bf16_to_f32(row[k0 + k]));
                    if (av > max_abs) max_abs = av;
                }
                const float sc  = (max_abs > 1e-12f) ? (max_abs / 7.0f) : 0.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                dst_sc[static_cast<size_t>(kg) * N_kp + dst_row] = sc;
                for (uint32_t kb = 0u; kb < half_g; ++kb) {
                    const long q0 = std::clamp<long>(std::lrintf(bf16_to_f32(row[k0 + 2u * kb + 0u]) * inv), -7L, 7L);
                    const long q1 = std::clamp<long>(std::lrintf(bf16_to_f32(row[k0 + 2u * kb + 1u]) * inv), -7L, 7L);
                    qrow[kg * half_g + kb] = static_cast<uint8_t>((q0 & 0x0FL) | ((q1 & 0x0FL) << 4));
                }
            }
        }
    }
}

// Quantize kernel_projection [2*2*G, H] into group-packed [G, 4=(b0k0,b0k1,b1k0,b1k1), H] INT8.
void quantize_kp_bf16_to_int8(const uint16_t* src,
                              uint32_t G,
                              uint32_t K_conv,
                              uint32_t H,
                              int8_t* dst_q,
                              float* dst_sc) {
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t src_rows[4] = {
            (0u * K_conv + 0u) * G + g,
            (0u * K_conv + (K_conv > 1u ? 1u : 0u)) * G + g,
            (1u * K_conv + 0u) * G + g,
            (1u * K_conv + (K_conv > 1u ? 1u : 0u)) * G + g,
        };
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t dst_row = g * 4u + sub;
            const uint16_t* row = src + static_cast<size_t>(src_rows[sub]) * H;
            int8_t* qrow = dst_q + static_cast<size_t>(dst_row) * H;
            float max_abs = 0.0f;
            for (uint32_t k = 0u; k < H; ++k) {
                const float av = std::fabs(bf16_to_f32(row[k]));
                if (av > max_abs) max_abs = av;
            }
            const float sc  = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dst_sc[dst_row] = sc;
            for (uint32_t k = 0u; k < H; ++k) {
                const long qv = std::lrintf(bf16_to_f32(row[k]) * inv);
                qrow[k] = static_cast<int8_t>(std::clamp<long>(qv, -127L, 127L));
            }
        }
    }
}

} // namespace

Status DFlash2Drafter::load_and_init(const std::string& model_dir,
                                     MetalDevice& device,
                                     uint32_t max_seqs) {
    device_   = &device;
    max_seqs_ = std::max<uint32_t>(1u, max_seqs);

    const char* prec_env = std::getenv("DYNAMO_DFLASH_PREC");
    if (prec_env != nullptr && std::strcmp(prec_env, "bf16") == 0) {
        fc_prec_ = kp_prec_ = qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::BF16;
    } else if (prec_env != nullptr && std::strcmp(prec_env, "int4_perrow") == 0) {
        kp_prec_ = DFlashWeightPrec::INT8;
        fc_prec_ = qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::INT4_PERROW;
    } else if (prec_env != nullptr &&
               (std::strcmp(prec_env, "int4") == 0 || std::strcmp(prec_env, "int4_g64") == 0)) {
        fc_prec_ = kp_prec_ = qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::INT4_G64;
    } else if (prec_env != nullptr && std::strcmp(prec_env, "int4_g32") == 0) {
        fc_prec_ = DFlashWeightPrec::INT4_G64;
        kp_prec_ = qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::INT4_G32;
    } else if (prec_env != nullptr && std::strcmp(prec_env, "int4_g32_kp8") == 0) {
        fc_prec_ = DFlashWeightPrec::INT4_G64;
        kp_prec_ = DFlashWeightPrec::INT8;
        qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::INT4_G32;
    } else if (prec_env != nullptr && std::strcmp(prec_env, "int4_g64_kp8") == 0) {
        fc_prec_ = qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::INT4_G64;
        kp_prec_ = DFlashWeightPrec::INT8;
    } else if (prec_env != nullptr && std::strcmp(prec_env, "mixed") == 0) {
        fc_prec_  = kp_prec_ = qkvo_prec_ = DFlashWeightPrec::INT8;
        mlp_prec_ = DFlashWeightPrec::INT4_G64;
    } else if (prec_env != nullptr && std::strcmp(prec_env, "mixed32") == 0) {
        fc_prec_  = kp_prec_ = qkvo_prec_ = DFlashWeightPrec::INT8;
        mlp_prec_ = DFlashWeightPrec::INT4_G32;
    } else if (prec_env != nullptr && std::strcmp(prec_env, "int8") == 0) {
        fc_prec_ = kp_prec_ = qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::INT8;
    } else if (prec_env != nullptr &&
               (std::strcmp(prec_env, "nvfp4") == 0 || std::strcmp(prec_env, "nvfp4_g16") == 0)) {
        fc_prec_ = kp_prec_ = DFlashWeightPrec::INT8;
        qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::NVFP4_G16;
    } else {
        // Default: Group-32 INT4 body + INT8 pre-permuted KP (faster 36-TG ln_kp_int8_g4).
        fc_prec_ = DFlashWeightPrec::INT4_G64;
        kp_prec_ = DFlashWeightPrec::INT8;
        qkvo_prec_ = mlp_prec_ = DFlashWeightPrec::INT4_G32;
    }
    const char* en_env = std::getenv("DYNAMO_DFLASH_EMBED_NORM");
    use_embed_norm_ = !(en_env != nullptr && std::strcmp(en_env, "0") == 0);
    if (const char* t_env = std::getenv("DYNAMO_DFLASH_TAU")) {
        step_tau_    = std::strtof(t_env, nullptr);
        tau_env_set_ = true;
    }
    if (const char* c_env = std::getenv("DYNAMO_DFLASH_CUT")) {
        cum_cut_     = std::strtof(c_env, nullptr);
        cut_env_set_ = true;
    }
    if (std::getenv("DYNAMO_BATCH_POLICY_LEGACY") != nullptr) {
        batch_policy_legacy_ = true;
        b4_step_tau_ = b16_step_tau_ = 0.45f;
        b4_cum_cut_  = b16_cum_cut_  = 0.35f;
        b16_tau_env_set_ = b16_cut_env_set_ = true;
    }
    if (const char* t4_env = std::getenv("DYNAMO_DFLASH_B4_TAU")) {
        b4_step_tau_ = b16_step_tau_ = std::strtof(t4_env, nullptr);
        b16_tau_env_set_ = true;
    }
    if (const char* c4_env = std::getenv("DYNAMO_DFLASH_B4_CUT")) {
        b4_cum_cut_ = b16_cum_cut_ = std::strtof(c4_env, nullptr);
        b16_cut_env_set_ = true;
    }
    if (const char* t16_env = std::getenv("DYNAMO_DFLASH_B16_TAU")) {
        b16_step_tau_    = std::strtof(t16_env, nullptr);
        b16_tau_env_set_ = true;
    }
    if (const char* c16_env = std::getenv("DYNAMO_DFLASH_B16_CUT")) {
        b16_cum_cut_     = std::strtof(c16_env, nullptr);
        b16_cut_env_set_ = true;
    }
    if (const char* mk_env = std::getenv("DYNAMO_DFLASH_MIN_K")) {
        min_draft_k_ = static_cast<uint32_t>(std::strtoul(mk_env, nullptr, 10));
        min_k_env_set_ = true;
    }

    // 1. Resolve snapshot dir (handles direct snapshot dir, HF refs/main, or snapshots/<hash>/)
    std::string snap_dir = model_dir;
    {
        auto has_cfg = [](const std::string& d) -> bool {
            std::ifstream tf(d + "/config.json");
            return tf.good();
        };
        if (!has_cfg(snap_dir)) {
            bool resolved = false;
            std::ifstream rf(snap_dir + "/refs/main");
            if (rf.good()) {
                std::string rev;
                std::getline(rf, rev);
                while (!rev.empty() && std::isspace(static_cast<unsigned char>(rev.back()))) rev.pop_back();
                const std::string cand = snap_dir + "/snapshots/" + rev;
                if (!rev.empty() && has_cfg(cand)) {
                    snap_dir = cand;
                    resolved = true;
                }
            }
            if (!resolved && std::filesystem::is_directory(snap_dir + "/snapshots")) {
                std::error_code ec;
                for (const auto& ent : std::filesystem::directory_iterator(snap_dir + "/snapshots", ec)) {
                    if (ent.is_directory(ec) && has_cfg(ent.path().string())) {
                        snap_dir = ent.path().string();
                        resolved = true;
                        break;
                    }
                }
            }
        }
    }

    // 2. Parse config.json
    {
        std::ifstream cf(snap_dir + "/config.json");
        if (!cf.good()) {
            return Status::Err(ErrorCode::IoError, "DFlash2: cannot open " + snap_dir + "/config.json");
        }
        std::string cfg_str((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        extract_json_int(cfg_str, "hidden_size", &cfg_.hidden_size);
        extract_json_int(cfg_str, "num_hidden_layers", &cfg_.num_layers);
        extract_json_int(cfg_str, "num_attention_heads", &cfg_.num_q_heads);
        extract_json_int(cfg_str, "num_key_value_heads", &cfg_.num_kv_heads);
        extract_json_int(cfg_str, "head_dim", &cfg_.head_dim);
        extract_json_int(cfg_str, "intermediate_size", &cfg_.intermediate_size);
        extract_json_int(cfg_str, "vocab_size", &cfg_.vocab_size_padded);
        extract_json_int(cfg_str, "block_size", &cfg_.block_size);
        extract_json_int(cfg_str, "conv_group_size", &cfg_.conv_group_size);
        extract_json_int(cfg_str, "conv_kernel_size", &cfg_.conv_kernel_size);
        extract_json_int(cfg_str, "sliding_window", &cfg_.sliding_window);
        extract_json_int(cfg_str, "mask_token_id", &cfg_.mask_token_id);
        extract_json_int(cfg_str, "selector_rank", &cfg_.selector_rank);
        extract_json_int(cfg_str, "selector_top_k", &cfg_.selector_top_k);
        extract_json_float(cfg_str, "rms_norm_eps", &cfg_.rms_norm_eps);
        extract_json_float(cfg_str, "rope_theta", &cfg_.rope_theta);
        extract_json_float(cfg_str, "final_logit_softcapping", &cfg_.softcap);
        cfg_.after_correction = (cfg_str.find("before_correction") == std::string::npos);

        if (const char* k_env = std::getenv("DYNAMO_DFLASH_K")) {
            uint32_t k_val = static_cast<uint32_t>(std::strtoul(k_env, nullptr, 10));
            if (k_val >= 1u) {
                k_val = std::min<uint32_t>(k_val, 15u);
                cfg_.block_size = k_val + 1u;
            }
        }
    }

    if (cfg_.num_layers == 0 || cfg_.num_layers > kMaxLayers ||
        cfg_.block_size < 2 || cfg_.block_size > kMaxBlockRows) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: unsupported geometry");
    }

    // 3. Load pipelines from dynamo.metallib
    auto load_pl = [&](const char* name, MetalPipeline* out) -> Status {
        return device.get_pipeline(name, out);
    };
    Status st;
    if (!(st = load_pl("dflash_lookup_embed_bf16",&pl_lookup_embed_)).ok()) return st;
    if (!(st = load_pl("dflash_concat_taps",       &pl_concat_taps_)).ok()) return st;
    if (!(st = load_pl("dflash_build_block_input", &pl_build_block_in_)).ok()) return st;
    if (!(st = load_pl("dflash_rmsnorm_bf16",      &pl_rmsnorm_)).ok()) return st;
    if (!(st = load_pl("dflash_dyn_conv_bf16",     &pl_dyn_conv_)).ok()) return st;
    if (!(st = load_pl("dflash_dyn_conv_res_norm_bf16", &pl_dyn_conv_res_norm_)).ok()) return st;
    if (!(st = load_pl("dflash_linear_nax_int8",   &pl_lin_int8_)).ok()) return st;
    has_int8_m64_ = device.get_pipeline("dflash_linear_nax_int8_m64", &pl_lin_int8_m64_).ok();
    if (!(st = load_pl("dflash_linear_nax_bf16",   &pl_lin_bf16_)).ok()) return st;
    if (!(st = load_pl("dflash_swiglu_nax_int8",   &pl_swiglu_int8_)).ok()) return st;
    if (!(st = load_pl("dflash_swiglu_nax_bf16",   &pl_swiglu_bf16_)).ok()) return st;
    has_int4_nax_ = device.get_pipeline("dflash_linear_nax_int4", &pl_lin_int4_).ok() &&
                    device.get_pipeline("dflash_swiglu_nax_int4", &pl_swiglu_int4_).ok();
    has_int4_g64_nax_ = device.get_pipeline("dflash_linear_nax_int4_g64", &pl_lin_int4_g64_).ok() &&
                        device.get_pipeline("dflash_swiglu_nax_int4_g64", &pl_swiglu_int4_g64_).ok() &&
                        device.get_pipeline("dflash_concat_fc_int4_g64", &pl_concat_fc_g64_).ok() &&
                        device.get_pipeline("dflash_kp_dyn_conv_int4_g64", &pl_kp_dyn_conv_g64_).ok();
    has_kp_int8_ = device.get_pipeline("dflash_kp_dyn_conv_int8", &pl_kp_dyn_conv_int8_).ok();
    (void)device.get_pipeline("dflash_linear_nax_int4_bn64", &pl_lin_int4_bn64_);
    has_batch_kernels_ = device.get_pipeline("dflash_build_block_and_ln1_bf16", &pl_build_and_norm_).ok() &&
                         device.get_pipeline("dflash_write_kv_all5", &pl_write_kv_all5_).ok() &&
                         device.get_pipeline("dflash_qk_rope_write_ring_batch", &pl_qk_rope_batch_).ok() &&
                         device.get_pipeline("dflash_block_attn_single_batch", &pl_attn_single_batch_).ok() &&
                         device.get_pipeline("dflash_block_attn_s1_batch", &pl_attn_s1_batch_).ok() &&
                         device.get_pipeline("dflash_block_attn_comb_batch", &pl_attn_comb_batch_).ok();
    has_attn_nax_ = has_batch_kernels_ &&
                    device.get_pipeline("dflash_block_attn_single_nax", &pl_attn_single_nax_).ok() &&
                    device.get_pipeline("dflash_block_attn_s1_nax", &pl_attn_s1_nax_).ok();
    has_pass2_fused_ = has_attn_nax_ &&
                       device.get_pipeline("dflash_qkv_rope_ring_int8", &pl_qkv_rope_int8_).ok() &&
                       device.get_pipeline("dflash_qkv_rope_ring_int4", &pl_qkv_rope_int4_).ok() &&
                       device.get_pipeline("dflash_proj_conv_res_norm_int8", &pl_proj_conv_norm_int8_).ok() &&
                       device.get_pipeline("dflash_proj_conv_res_norm_int4", &pl_proj_conv_norm_int4_).ok() &&
                       device.get_pipeline("dflash_block_attn_fused_nax", &pl_attn_fused_nax_).ok() &&
                       device.get_pipeline("dflash_topk16_fused_bf16", &pl_top16_fused_).ok();
    has_attn_q16_ = has_attn_nax_ &&
                    device.get_pipeline("dflash_block_attn_single_nax_q16", &pl_attn_single_nax_q16_).ok() &&
                    device.get_pipeline("dflash_block_attn_fused_nax_q16", &pl_attn_fused_nax_q16_).ok();
    has_attn_q16_v2_ = has_attn_q16_ &&
                       device.get_pipeline("dflash_block_attn_single_nax_q16_v2", &pl_attn_single_nax_q16_v2_).ok() &&
                       device.get_pipeline("dflash_block_attn_fused_nax_q16_v2", &pl_attn_fused_nax_q16_v2_).ok();
    has_nvfp4_msplit64_ = device.get_pipeline("dflash_linear_nax_nvfp4_msplit64", &pl_lin_nvfp4_msplit64_).ok() &&
                          device.get_pipeline("dflash_swiglu_nax_nvfp4_msplit64", &pl_swiglu_nvfp4_msplit64_).ok() &&
                          device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_msplit64", &pl_pcn_ss_nvfp4_msplit64_).ok();
    (void)device.get_pipeline("dflash_ln_kp_dyn_conv_int8_direct16", &pl_ln_kp_int8_direct16_);
    (void)device.get_pipeline("dflash_final_norm_pack_dual", &pl_final_norm_pack_dual_);
    (void)device.get_pipeline("dflash_topk16_fused_bf16_remap", &pl_top16_fused_remap_);
    (void)device.get_pipeline("dflash_concat_fc_int8", &pl_concat_fc_int8_);
    (void)device.get_pipeline("dflash_ingest_kv_all5_nvfp4_batch", &pl_ingest_kv_all5_nvfp4_);
    (void)device.get_pipeline("dflash_rmsnorm_bf16_to_half", &pl_rmsnorm_to_half_);
    (void)device.get_pipeline("dflash_ingest_kv_proj_nvfp4_all5_h16", &pl_ingest_kv_proj_nvfp4_all5_h16_);
    (void)device.get_pipeline("dflash_topk16_remap_cand_select_fused", &pl_top16_remap_cand_fused_);
    has_v080_fp16_body_ =
        device.get_pipeline("dflash_build_block_ln1_kp0_int8_h16", &pl_build_ln1_kp0_int8_h16_).ok() &&
        device.get_pipeline("dflash_ln_kp_dyn_conv_int8_direct16_half", &pl_ln_kp_int8_direct16_half_).ok() &&
        device.get_pipeline("dflash_linear_nax_nvfp4_h16", &pl_lin_nvfp4_h16_).ok() &&
        device.get_pipeline("dflash_linear_nax_nvfp4_h64", &pl_lin_nvfp4_h64_).ok() &&
        device.get_pipeline("dflash_block_attn_single_nax_q16_v2_half", &pl_attn_single_nax_q16_v2_half_).ok() &&
        device.get_pipeline("dflash_block_attn_fused_nax_q16_v2_half", &pl_attn_fused_nax_q16_v2_half_).ok() &&
        device.get_pipeline("dflash_swiglu_nax_nvfp4_h16", &pl_swiglu_nvfp4_h16_).ok() &&
        device.get_pipeline("dflash_swiglu_nax_nvfp4_h64", &pl_swiglu_nvfp4_h64_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_h16", &pl_pcn_ss_nvfp4_h16_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_h64_bn16", &pl_pcn_ss_nvfp4_h64_bn16_).ok();
    has_v090_fp16_body_ =
        has_v080_fp16_body_ &&
        device.get_pipeline("dflash_ln_kp_dyn_conv_int8_db16_half", &pl_ln_kp_int8_db16_half_).ok() &&
        device.get_pipeline("dflash_ln_kp_dyn_conv_int8_msplit32_half", &pl_ln_kp_int8_msplit32_half_).ok() &&
        device.get_pipeline("dflash_ln_kp_dyn_conv_int8_msplit64_half", &pl_ln_kp_int8_msplit64_half_).ok() &&
        device.get_pipeline("dflash_qkv_rope_ring_nvfp4_h16", &pl_qkv_rope_nvfp4_h16_).ok() &&
        device.get_pipeline("dflash_qkv_rope_ring_nvfp4_h32", &pl_qkv_rope_nvfp4_h32_).ok() &&
        device.get_pipeline("dflash_block_attn_single_nax_q32_v2_half", &pl_attn_single_nax_q32_v2_half_).ok() &&
        device.get_pipeline("dflash_block_attn_fused_nax_q32_v2_half", &pl_attn_fused_nax_q32_v2_half_).ok() &&
        device.get_pipeline("dflash_block_attn_single_nax_q16_v2_3tg_half", &pl_attn_single_nax_q16_v2_3tg_half_).ok() &&
        device.get_pipeline("dflash_block_attn_fused_nax_q16_v2_3tg_half", &pl_attn_fused_nax_q16_v2_3tg_half_).ok() &&
        device.get_pipeline("dflash_linear_nax_nvfp4_h16_bk256", &pl_lin_nvfp4_h16_bk256_).ok() &&
        device.get_pipeline("dflash_linear_nax_nvfp4_h32", &pl_lin_nvfp4_h32_).ok() &&
        device.get_pipeline("dflash_swiglu_nax_nvfp4_h16_bk256", &pl_swiglu_nvfp4_h16_bk256_).ok() &&
        device.get_pipeline("dflash_swiglu_nax_nvfp4_h32", &pl_swiglu_nvfp4_h32_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_h32_bn16", &pl_pcn_ss_nvfp4_h32_bn16_).ok() &&
        device.get_pipeline("dflash_swiglu_nax_nvfp4_db_h16", &pl_swiglu_nvfp4_db_h16_).ok() &&
        device.get_pipeline("dflash_swiglu_nax_nvfp4_db_h32", &pl_swiglu_nvfp4_db_h32_).ok() &&
        device.get_pipeline("dflash_swiglu_nax_nvfp4_db_h64", &pl_swiglu_nvfp4_db_h64_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_db_h16_bn16", &pl_pcn_ss_nvfp4_db_h16_bn16_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_db_h32_bn32", &pl_pcn_ss_nvfp4_db_h32_bn32_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_db_h64_bn32", &pl_pcn_ss_nvfp4_db_h64_bn32_).ok() &&
        device.get_pipeline("dflash_build_block_ln1_kp0_int8_8sg_bk512_h16", &pl_build_ln1_kp0_int8_8sg_bk512_h16_).ok() &&
        device.get_pipeline("dflash_ln_kp_dyn_conv_int8_8sg_bk512_half", &pl_ln_kp_int8_8sg_bk512_half_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_db256_h16", &pl_pcn_ss_nvfp4_db256_h16_).ok() &&
        device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_db256_h64_bn16", &pl_pcn_ss_nvfp4_db256_h64_bn16_).ok();
    (void)device.get_pipeline("dflash_linear_nax_nvfp4_db128_h16", &pl_lin_nvfp4_db128_h16_);
    (void)device.get_pipeline("dflash_linear_nax_nvfp4_db128_h64", &pl_lin_nvfp4_db128_h64_);
    (void)device.get_pipeline("dflash_swiglu_nax_nvfp4_db128_h16", &pl_swiglu_nvfp4_db128_h16_);
    (void)device.get_pipeline("dflash_swiglu_nax_nvfp4_db128_h64", &pl_swiglu_nvfp4_db128_h64_);
    has_v011_df_opt_ =
        has_v090_fp16_body_ &&
        device.get_pipeline("dflash_v011_pcn_ss_nvfp4_simt_m8", &pl_v011_pcn_ss_nvfp4_simt_m8_).ok() &&
        device.get_pipeline("dflash_v011_qk_rope_write_ring_batch", &pl_v011_qk_rope_batch_).ok();
    has_v012_df_opt_ =
        has_v011_df_opt_ &&
        device.get_pipeline("dflash_v012_ln_kp_int8_6sg_bk384_half", &pl_v012_ln_kp_int8_6sg_bk384_half_).ok() &&
        device.get_pipeline("dflash_v012_top16_s2_remap_cand_batch", &pl_v012_top16_s2_remap_cand_batch_).ok() &&
        device.get_pipeline("dflash_v012_concat_fc_int8_m64", &pl_v012_concat_fc_int8_m64_).ok();
    has_v013_df_fuse_ =
        has_v012_df_opt_ &&
        device.get_pipeline("dflash_v013_attn_single_nax_q16_v2_3tg_half", &pl_v013_attn_single_q16_v2_3tg_half_).ok() &&
        device.get_pipeline("dflash_v013_attn_fused_nax_q16_v2_3tg_half", &pl_v013_attn_fused_q16_v2_3tg_half_).ok() &&
        device.get_pipeline("dflash_v013_topk16_s1_fast_bf16", &pl_v013_topk16_s1_fast_bf16_).ok() &&
        device.get_pipeline("dflash_v013_top16_s2_remap_cand_batch", &pl_v013_top16_s2_remap_cand_batch_).ok() &&
        device.get_pipeline("dflash_v013_build_ln1_kp0_int8_nax_u16_half", &pl_v013_build_ln1_kp0_int8_nax_u16_half_).ok();
    (void)device.get_pipeline("dspark_unembed_fp8_nax_direct_m16_sg4", &pl_unembed_fp8_nax_direct_m16_sg4_);
    has_v014_df_opt_ =
        has_v013_df_fuse_ &&
        device.get_pipeline("dflash_v014_pcn_ss_nvfp4_simt_m8_lg8", &pl_v014_pcn_ss_nvfp4_simt_m8_lg8_).ok() &&
        device.get_pipeline("dflash_v014_swiglu_nvfp4_h16_3tg", &pl_v014_swiglu_nvfp4_h16_3tg_).ok() &&
        device.get_pipeline("dflash_v014_linear_nvfp4_h16_u4", &pl_v014_linear_nvfp4_h16_u4_).ok() &&
        device.get_pipeline("dflash_v014_swiglu_nvfp4_h64_u4", &pl_v014_swiglu_nvfp4_h64_u4_).ok() &&
        device.get_pipeline("dflash_v014_linear_nvfp4_h64_u4", &pl_v014_linear_nvfp4_h64_u4_).ok() &&
        device.get_pipeline("dflash_v014_pcn_ss_nvfp4_h64_bn16_u4", &pl_v014_pcn_ss_nvfp4_h64_bn16_u4_).ok() &&
        device.get_pipeline("dspark_v014_unembed_fp8_nax_direct_m64_static", &pl_v014_unembed_fp8_nax_direct_m64_static_).ok() &&
        device.get_pipeline("dspark_v014_unembed_fp8_simt_m8_p1", &pl_v014_unembed_fp8_simt_m8_p1_).ok();
    has_v090_ingest_ =
        device.get_pipeline("dflash_concat_fc_int8_ss", &pl_concat_fc_int8_ss_).ok() &&
        device.get_pipeline("dflash_ingest_kv_norm_rope_all5_nvfp4_h16", &pl_ingest_kv_norm_rope_all5_nvfp4_h16_).ok() &&
        device.get_pipeline("dflash_ingest_kv_norm_proj_all5_nvfp4_h16", &pl_ingest_kv_norm_proj_all5_nvfp4_h16_).ok();
    has_p9_body_ = has_attn_nax_ &&
                   device.get_pipeline("dflash_proj_conv_res_ss_int4", &pl_pcn_ss_int4_).ok() &&
                   device.get_pipeline("dflash_proj_conv_res_ss_int8", &pl_pcn_ss_int8_).ok() &&
                   device.get_pipeline("dflash_ln_kp_dyn_conv_int4_g4", &pl_ln_kp_int4_g4_).ok() &&
                   device.get_pipeline("dflash_ln_kp_dyn_conv_int8_g4", &pl_ln_kp_int8_g4_).ok() &&
                   device.get_pipeline("dflash_final_norm_pack", &pl_final_norm_pack_).ok();
    (void)device.get_pipeline("dflash_swiglu_nax_int4_g64_slim", &pl_swiglu_int4_slim_);
    (void)device.get_pipeline("dflash_quantize_fp8_to_int4_g64", &pl_quant_fp8_int4_g64_);
    (void)device.get_pipeline("dflash_quantize_fp8_to_int4_g128_h", &pl_quant_fp8_int4_g128_h_);
    (void)device.get_pipeline("dflash_quantize_fp8_to_int4_pr", &pl_quant_fp8_int4_pr_);
    (void)device.get_pipeline("dflash_head_int4_dma_g128_h", &pl_head_int4_g128_h_);
    (void)device.get_pipeline("dflash_linear_nax_int4_bn64_pr", &pl_head_int4_pr_bn64_);
    (void)device.get_pipeline("dflash_quantize_fp8_to_uint2_g128_h", &pl_quant_fp8_uint2_g128_h_);
    (void)device.get_pipeline("dflash_head_uint2_dma_g128_h", &pl_head_uint2_g128_h_);
    (void)device.get_pipeline("dflash_topk64_fp8_refine_fused_bf16", &pl_top64_fp8_refine_fused_);
    (void)device.get_pipeline("dflash_proj_conv_res_ss_int4_bn32", &pl_proj_conv_res_ss_int4_bn32_);
    (void)device.get_pipeline("dflash_swiglu_nax_int4_bn16_dual", &pl_swiglu_int4_bn16_dual_);
    (void)device.get_pipeline("dflash_proj_conv_res_ss_int4_bk256", &pl_proj_conv_res_ss_int4_bk256_);
    (void)device.get_pipeline("dflash_ln_kp_dyn_conv_int8_bk256", &pl_ln_kp_int8_bk256_);
    (void)device.get_pipeline("dflash_head_uint2_nax_bn16_bk256", &pl_head_uint2_bn16_bk256_);
    (void)device.get_pipeline("dflash_head_uint2_nax_bn32_bk256", &pl_head_uint2_bn32_bk256_);
    (void)device.get_pipeline("dflash_head_uint2_nax_bn64_4sg", &pl_head_uint2_bn64_4sg_);
    (void)device.get_pipeline("dflash_head_uint2_nax_bn32_k64_2x2", &pl_head_uint2_bn32_k64_2x2_);
    (void)device.get_pipeline("dflash_head_uint2_simt_m8", &pl_head_uint2_simt_m8_);
    (void)device.get_pipeline("dflash_head_uint2_nax_bn64_k128", &pl_head_uint2_bn64_k128_);
    (void)device.get_pipeline("dflash_head_uint2_nax_bn64_k128_2x2", &pl_head_uint2_bn64_k128_2x2_);
    (void)device.get_pipeline("dflash_build_block_ln1_kp0_int8", &pl_build_ln1_kp0_int8_);
    (void)device.get_pipeline("dflash_qkv_rope_ring_int4_splitk2", &pl_qkv_rope_splitk2_);
    (void)device.get_pipeline("dflash_quantize_fp8_to_int4_g256_h", &pl_quant_fp8_int4_g256_h_);
    (void)device.get_pipeline("dflash_head_int4_dma_g256_h", &pl_head_int4_g256_h_);
    (void)device.get_pipeline("dflash_head_int4_dma_g128_2x64", &pl_head_int4_g128_2x64_);
    (void)device.get_pipeline("dflash_swiglu_nax_int4_bn32_dual", &pl_swiglu_int4_bn32_dual_);
    (void)device.get_pipeline("dflash_linear_nax_int4_bn16_bk256", &pl_lin_int4_bn16_bk256_);
    has_nvfp4_body_ = device.get_pipeline("dflash_linear_nax_nvfp4", &pl_lin_nvfp4_).ok() &&
                      device.get_pipeline("dflash_swiglu_nax_nvfp4", &pl_swiglu_nvfp4_).ok() &&
                      device.get_pipeline("dflash_proj_conv_res_ss_nvfp4", &pl_pcn_ss_nvfp4_).ok();
    has_nvfp4_multi_m_ = has_nvfp4_body_ &&
                         device.get_pipeline("dflash_linear_nax_nvfp4_m32", &pl_lin_nvfp4_m32_).ok() &&
                         device.get_pipeline("dflash_linear_nax_nvfp4_m48", &pl_lin_nvfp4_m48_).ok() &&
                         device.get_pipeline("dflash_linear_nax_nvfp4_m64", &pl_lin_nvfp4_m64_).ok() &&
                         device.get_pipeline("dflash_swiglu_nax_nvfp4_m32", &pl_swiglu_nvfp4_m32_).ok() &&
                         device.get_pipeline("dflash_swiglu_nax_nvfp4_m48", &pl_swiglu_nvfp4_m48_).ok() &&
                         device.get_pipeline("dflash_swiglu_nax_nvfp4_m64", &pl_swiglu_nvfp4_m64_).ok() &&
                         device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_m32", &pl_pcn_ss_nvfp4_m32_).ok() &&
                         device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_m48", &pl_pcn_ss_nvfp4_m48_).ok() &&
                         device.get_pipeline("dflash_proj_conv_res_ss_nvfp4_m64", &pl_pcn_ss_nvfp4_m64_).ok();
    has_batch_ingest_ = device.get_pipeline("dflash_concat_taps_gather", &pl_concat_taps_gather_).ok() &&
                        device.get_pipeline("dflash_write_kv_all5_batch", &pl_write_kv_all5_batch_).ok();
    has_v015_large_batch_ingest_ =
        has_batch_ingest_ &&
        device.get_pipeline("dflash_v015_concat_fc_int8_t32x64w2_batch", &pl_v015_concat_fc_int8_t32x64w2_batch_).ok() &&
        device.get_pipeline("dflash_v015_linear_nax_int8_t32x64w2_swz", &pl_v015_linear_nax_int8_t32x64w2_swz_).ok() &&
        device.get_pipeline("dflash_v015_write_kv_1layer_batch_large", &pl_v015_write_kv_1layer_batch_large_).ok();
    has_v016_large_batch_ingest_ =
        has_v015_large_batch_ingest_ &&
        device.get_pipeline("dflash_v016_concat_fc_int8_t32x128w4_esg", &pl_v016_concat_fc_int8_t32x128w4_esg_).ok() &&
        device.get_pipeline("dflash_v016_rmsnorm_rope_bf16", &pl_v016_rmsnorm_rope_bf16_).ok() &&
        device.get_pipeline("dflash_v016_kv_fused_all5_t32x128w4_esg_rc", &pl_v016_kv_fused_all5_t32x128w4_esg_rc_).ok();
    has_v015_df_opt_ =
        has_v014_df_opt_ &&
        device.get_pipeline("dflash_v015_ln_kp_int8_8sg_bk768", &pl_v015_ln_kp_int8_8sg_bk768_).ok() &&
        device.get_pipeline("dflash_v015_pcn_ss_nvfp4_h64_m32_bn32", &pl_v015_pcn_ss_nvfp4_h64_m32_bn32_).ok() &&
        device.get_pipeline("dflash_v015_swiglu_nvfp4_m32_k2", &pl_v015_swiglu_nvfp4_m32_k2_).ok() &&
        device.get_pipeline("dflash_v015_attn_single_nax_q16_v2_3tg_half", &pl_v015_attn_single_q16_v2_3tg_half_).ok() &&
        device.get_pipeline("dflash_v015_attn_fused_nax_q16_v2_3tg_half", &pl_v015_attn_fused_q16_v2_3tg_half_).ok();
    has_v016_df_opt_ =
        has_v015_df_opt_ &&
        device.get_pipeline("dflash_v016_pcn_ss_nvfp4_simt_m8_lg8_u4", &pl_v016_pcn_ss_nvfp4_simt_m8_lg8_u4_).ok() &&
        device.get_pipeline("dspark_v016_unembed_fp8_simt_m8_1r_u4", &pl_v016_unembed_fp8_simt_m8_1r_u4_).ok();
    has_v017_batch_spec_ =
        has_v016_df_opt_ &&
        device.get_pipeline("dflash_v017_pcn_ss_nvfp4_m64_bn32", &pl_v017_pcn_ss_nvfp4_m64_bn32_).ok() &&
        device.get_pipeline("dflash_v017_linear_nvfp4_m96_6sg", &pl_v017_linear_nvfp4_m96_6sg_).ok() &&
        device.get_pipeline("dflash_v017_swiglu_nvfp4_m96_6sg", &pl_v017_swiglu_nvfp4_m96_6sg_).ok() &&
        device.get_pipeline("dspark_v017_unembed_fp8_nax_direct_m96_6sg", &pl_v017_unembed_fp8_nax_direct_m96_6sg_).ok() &&
        device.get_pipeline("dflash_v017_top16_s2_remap_cand_batch", &pl_v017_top16_s2_remap_cand_batch_).ok();
    has_v017_df_opt_ =
        has_v016_df_opt_ &&
        device.get_pipeline("dflash_v017_attn_simt_gqa4_m8_half", &pl_v017_attn_simt_gqa4_m8_half_).ok() &&
        device.get_pipeline("dflash_v017_pcn_ss_nvfp4_simt_m8_lg8_u4", &pl_v017_pcn_ss_nvfp4_simt_m8_lg8_u4_).ok() &&
        device.get_pipeline("dspark_v017_unembed_fp8_simt_m8_1r_u4", &pl_v017_unembed_fp8_simt_m8_1r_u4_).ok();
    auto fallback_prec = [&](DFlashWeightPrec& p) {
        if (p == DFlashWeightPrec::NVFP4_G16 && !has_nvfp4_body_) {
            p = DFlashWeightPrec::INT8;
        }
        if ((p == DFlashWeightPrec::INT4_G64 || p == DFlashWeightPrec::INT4_G32) && !has_int4_g64_nax_) {
            p = has_int4_nax_ ? DFlashWeightPrec::INT4_PERROW : DFlashWeightPrec::INT8;
        }
        if (p == DFlashWeightPrec::INT4_PERROW && !has_int4_nax_) {
            p = DFlashWeightPrec::INT8;
        }
    };
    fallback_prec(fc_prec_);
    fallback_prec(kp_prec_);
    fallback_prec(qkvo_prec_);
    fallback_prec(mlp_prec_);
    if (!(st = load_pl("dflash_qk_rope_write_ring",&pl_qk_rope_ring_)).ok()) return st;
    if (!(st = load_pl("dflash_block_attn_s1",     &pl_attn_s1_)).ok()) return st;
    if (!(st = load_pl("dflash_block_attn_comb",   &pl_attn_comb_)).ok()) return st;
    if (!(st = load_pl("dflash_topk16_stage1_bf16",&pl_top16_s1_)).ok()) return st;
    if (!(st = load_pl("dflash_topk16_stage2",     &pl_top16_s2_)).ok()) return st;
    if (!(st = load_pl("dflash_candidate_select",  &pl_cand_select_)).ok()) return st;
    has_cand_probs_       = device.get_pipeline("dflash_candidate_select_probs", &pl_cand_select_probs_).ok();
    has_cand_probs_batch_ = device.get_pipeline("dflash_candidate_select_probs_batch", &pl_cand_select_probs_batch_).ok();
    has_tree_build_       = device.get_pipeline("dflash_tree_build", &pl_tree_build_).ok();
    has_compact_taps_     = device.get_pipeline("dflash_compact_taps", &pl_compact_taps_).ok();
    (void)device.get_pipeline("dflash_remap_shortlist_ids", &pl_remap_shortlist_);

    has_fp8_nax_ = device.get_pipeline("dspark_unembed_fp8_nax", &pl_unembed_fp8_nax_).ok() &&
                   device.get_pipeline("dspark_unembed_fp8_simt", &pl_unembed_fp8_simt_).ok();
    (void)device.get_pipeline("dspark_unembed_fp8_nax_m32", &pl_unembed_fp8_nax_m32_);
    (void)device.get_pipeline("dspark_unembed_fp8_nax_m48", &pl_unembed_fp8_nax_m48_);
    (void)device.get_pipeline("dspark_unembed_fp8_nax_m64", &pl_unembed_fp8_nax_m64_);
    has_fp8_nax_direct_ =
        device.get_pipeline("dspark_unembed_fp8_nax_direct_m16", &pl_unembed_fp8_nax_direct_m16_).ok() &&
        device.get_pipeline("dspark_unembed_fp8_nax_direct_m32", &pl_unembed_fp8_nax_direct_m32_).ok() &&
        device.get_pipeline("dspark_unembed_fp8_nax_direct_m64", &pl_unembed_fp8_nax_direct_m64_).ok();
    has_nvfp4_nax_ = device.get_pipeline("dspark_gemv_nvfp4_nax_k4_h2", &pl_unembed_nvfp4_nax_).ok();
    has_nvfp4_simt_ = device.get_pipeline("dspark_gemv_nvfp4_simt_m4", &pl_unembed_nvfp4_simt_m4_).ok() &&
                      device.get_pipeline("dspark_gemv_nvfp4_simt_m7", &pl_unembed_nvfp4_simt_m7_).ok() &&
                      device.get_pipeline("dspark_gemv_nvfp4_simt_p2_m7", &pl_unembed_nvfp4_simt_p2_m7_).ok() &&
                      device.get_pipeline("dspark_gemv_nvfp4_simt_m8", &pl_unembed_nvfp4_simt_m8_).ok() &&
                      device.get_pipeline("dspark_gemv_nvfp4_simt_m16", &pl_unembed_nvfp4_simt_m16_).ok();
    has_p12_ = device.get_pipeline("dspark_gemv_p12", &pl_gemv_p12_).ok();

    // 4. Mmap model.safetensors and load weights into Metal unified memory
    const std::string st_path = snap_dir + "/model.safetensors";
    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "DFlash2: cannot open " + st_path);
    }
    (void)::fcntl(fd, F_NOCACHE, 1);
    (void)::fcntl(fd, F_RDAHEAD, 0);
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || sb.st_size < 16) {
        ::close(fd);
        return Status::Err(ErrorCode::IoError, "DFlash2: stat failed on " + st_path);
    }
    const size_t file_sz = static_cast<size_t>(sb.st_size);
    void* mapped = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return Status::Err(ErrorCode::IoError, "DFlash2: mmap failed on " + st_path);
    }
    const auto* raw = static_cast<const uint8_t*>(mapped);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, raw, sizeof(uint64_t));
    if (8ULL + hdr_len > file_sz) {
        ::munmap(mapped, file_sz);
        return Status::Err(ErrorCode::FormatError, "DFlash2: invalid safetensors header length");
    }
    std::string hdr_str(reinterpret_cast<const char*>(raw + 8), static_cast<size_t>(hdr_len));
    std::unordered_map<std::string, SafeTensorInfo> tensors;
    if (!parse_safetensors_header(hdr_str, &tensors)) {
        ::munmap(mapped, file_sz);
        return Status::Err(ErrorCode::FormatError, "DFlash2: failed to parse safetensors header");
    }
    const uint8_t* data_base = raw + 8ULL + hdr_len;

    // Auto-select native NVFP4_G16 body (+ INT8 fc/kp) for ModelOpt NVFP4 QAT checkpoints unless user explicitly
    // overrode --dflash-prec / DYNAMO_DFLASH_PREC: zero re-quantization loss and -43.8% body DRAM traffic!
    if (prec_env == nullptr || prec_env[0] == '\0') {
        auto it_fc = tensors.find("fc.weight");
        if (it_fc != tensors.end() && it_fc->second.dtype == "U8") {
            fc_prec_   = DFlashWeightPrec::INT8;
            kp_prec_   = DFlashWeightPrec::INT8;
            qkvo_prec_ = has_nvfp4_body_ ? DFlashWeightPrec::NVFP4_G16 : DFlashWeightPrec::INT8;
            mlp_prec_  = has_nvfp4_body_ ? DFlashWeightPrec::NVFP4_G16 : DFlashWeightPrec::INT8;
        }
    }

    auto find_t = [&](const std::string& name, const SafeTensorInfo** out_t) -> Status {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            return Status::Err(ErrorCode::FormatError, "DFlash2 missing tensor: " + name);
        }
        if (8ULL + hdr_len + it->second.end_off > file_sz) {
            return Status::Err(ErrorCode::FormatError, "DFlash2 truncated tensor: " + name);
        }
        *out_t = &it->second;
        return Status::Ok();
    };

    auto alloc = [&](uint64_t bytes, MetalBuffer* buf) -> Status {
        return device.alloc_shared(std::max<uint64_t>(bytes, 128ULL), kDynamoTensorAlign, buf);
    };

    loaded_nvfp4_qat_ = false;
    auto resolve_bf16_rows = [&](const std::string& name,
                                 const SafeTensorInfo* info,
                                 uint32_t K_expected,
                                 std::vector<uint16_t>* tmp_buf,
                                 const uint16_t** out_ptr) -> Status {
        if (info->dtype == "U8") {
            if (info->shape.size() != 2u || info->shape[1] * 2ULL != K_expected || (K_expected % 16u) != 0u) {
                return Status::Err(ErrorCode::FormatError, "DFlash2 NVFP4 shape mismatch on " + name);
            }
            const uint32_t N = static_cast<uint32_t>(info->shape[0]);
            const SafeTensorInfo* sc_info  = nullptr;
            const SafeTensorInfo* sc2_info = nullptr;
            Status s = find_t(name + "_scale", &sc_info);
            if (!s.ok()) return s;
            s = find_t(name + "_scale_2", &sc2_info);
            if (!s.ok()) return s;
            if (sc_info->shape.size() != 2u || sc_info->shape[0] != N || sc_info->shape[1] != (K_expected / 16u) ||
                (sc2_info->end_off - sc2_info->begin_off) < sizeof(float)) {
                return Status::Err(ErrorCode::FormatError, "DFlash2 NVFP4 scale shape mismatch on " + name);
            }
            float sc2 = 1.0f;
            std::memcpy(&sc2, data_base + sc2_info->begin_off, sizeof(float));
            tmp_buf->resize(static_cast<size_t>(N) * K_expected);
            dequant_modelopt_nvfp4_to_bf16(
                data_base + info->begin_off,
                data_base + sc_info->begin_off,
                sc2, N, K_expected, tmp_buf->data());
            loaded_nvfp4_qat_ = true;
            *out_ptr = tmp_buf->data();
            return Status::Ok();
        }
        if (info->shape.size() != 2u || info->shape[1] != K_expected) {
            return Status::Err(ErrorCode::FormatError, "DFlash2 shape mismatch on " + name);
        }
        *out_ptr = reinterpret_cast<const uint16_t*>(data_base + info->begin_off);
        return Status::Ok();
    };

    auto copy_bf16 = [&](const std::string& name, MetalBuffer* buf) -> Status {
        const SafeTensorInfo* info = nullptr;
        Status s = find_t(name, &info);
        if (!s.ok()) return s;
        if (info->dtype == "U8" && info->shape.size() == 2u) {
            const uint32_t N = static_cast<uint32_t>(info->shape[0]);
            const uint32_t K = static_cast<uint32_t>(info->shape[1] * 2ULL);
            std::vector<uint16_t> tmp;
            const uint16_t* src_u16 = nullptr;
            s = resolve_bf16_rows(name, info, K, &tmp, &src_u16);
            if (!s.ok()) return s;
            const size_t nbytes = static_cast<size_t>(N) * K * sizeof(uint16_t);
            s = alloc(nbytes, buf);
            if (!s.ok()) return s;
            std::memcpy(buf->host_ptr, src_u16, nbytes);
            return Status::Ok();
        }
        const size_t nbytes = static_cast<size_t>(info->end_off - info->begin_off);
        s = alloc(nbytes, buf);
        if (!s.ok()) return s;
        std::memcpy(buf->host_ptr, data_base + info->begin_off, nbytes);
        return Status::Ok();
    };

    auto try_load_prequant_linear = [&](const std::string& base_name,
                                        uint32_t N_tot,
                                        uint32_t K_expected,
                                        DFlashWeightPrec prec,
                                        MetalBuffer* out_w,
                                        MetalBuffer* out_sc,
                                        bool* loaded) -> Status {
        *loaded = false;
        if (base_name.empty()) return Status::Ok();
        const char* w_suf  = nullptr;
        const char* sc_suf = nullptr;
        uint64_t exp_w = 0, exp_sc = 0;
        if (prec == DFlashWeightPrec::INT4_G32 && (K_expected % 32u) == 0u) {
            w_suf = ".int4_g32"; sc_suf = ".int4_g32_sc";
            exp_w = static_cast<uint64_t>(N_tot) * (K_expected / 2u);
            exp_sc = static_cast<uint64_t>(K_expected / 32u) * N_tot * sizeof(float);
        } else if (prec == DFlashWeightPrec::INT4_G64 && (K_expected % 64u) == 0u) {
            w_suf = ".int4_g64"; sc_suf = ".int4_g64_sc";
            exp_w = static_cast<uint64_t>(N_tot) * (K_expected / 2u);
            exp_sc = static_cast<uint64_t>(K_expected / 64u) * N_tot * sizeof(float);
        } else if (prec == DFlashWeightPrec::INT4_PERROW && (K_expected % 2u) == 0u) {
            w_suf = ".int4"; sc_suf = ".int4_sc";
            exp_w = static_cast<uint64_t>(N_tot) * (K_expected / 2u);
            exp_sc = static_cast<uint64_t>(N_tot) * sizeof(float);
        } else if (prec == DFlashWeightPrec::INT8) {
            w_suf = ".int8"; sc_suf = ".int8_sc";
            exp_w = static_cast<uint64_t>(N_tot) * K_expected;
            exp_sc = static_cast<uint64_t>(N_tot) * sizeof(float);
        } else {
            return Status::Ok();
        }
        auto it_w  = tensors.find(base_name + w_suf);
        auto it_sc = tensors.find(base_name + sc_suf);
        if (it_w == tensors.end() || it_sc == tensors.end()) return Status::Ok();
        const uint64_t nw  = it_w->second.end_off - it_w->second.begin_off;
        const uint64_t nsc = it_sc->second.end_off - it_sc->second.begin_off;
        if (nw != exp_w || nsc != exp_sc ||
            8ULL + hdr_len + it_w->second.end_off > file_sz ||
            8ULL + hdr_len + it_sc->second.end_off > file_sz) {
            return Status::Ok();
        }
        Status s = alloc(exp_w, out_w);
        if (!s.ok()) return s;
        s = alloc(exp_sc, out_sc);
        if (!s.ok()) return s;
        std::memcpy(out_w->host_ptr, data_base + it_w->second.begin_off, static_cast<size_t>(exp_w));
        std::memcpy(out_sc->host_ptr, data_base + it_sc->second.begin_off, static_cast<size_t>(exp_sc));
        *loaded = true;
        return Status::Ok();
    };

    auto load_linear_list = [&](const std::vector<std::string>& names,
                                uint32_t K_expected,
                                DFlashWeightPrec prec,
                                MetalBuffer* out_w,
                                MetalBuffer* out_sc,
                                const std::string& prequant_base = std::string(),
                                float* out_sc2 = nullptr) -> Status {
        const std::string& pq_key = !prequant_base.empty() ? prequant_base
                                                           : (names.size() == 1u ? names[0] : std::string());
        if (!pq_key.empty() && prec != DFlashWeightPrec::BF16 && prec != DFlashWeightPrec::NVFP4_G16) {
            // Compute exact N_tot from metadata (using prequant weight shape if split tensors omitted)
            uint32_t N_pq = 0u;
            bool ok_pq_shape = false;
            auto it_pq = tensors.find(pq_key + ".int8");
            if (it_pq == tensors.end()) it_pq = tensors.find(pq_key + ".int4_g32");
            if (it_pq == tensors.end()) it_pq = tensors.find(pq_key + ".int4_g64");
            if (it_pq == tensors.end()) it_pq = tensors.find(pq_key + ".int4");
            if (it_pq != tensors.end() && it_pq->second.shape.size() == 2u) {
                N_pq = static_cast<uint32_t>(it_pq->second.shape[0]);
                ok_pq_shape = (N_pq > 0u);
            }
            if (ok_pq_shape) {
                bool loaded = false;
                Status s = try_load_prequant_linear(pq_key, N_pq, K_expected, prec, out_w, out_sc, &loaded);
                if (!s.ok()) return s;
                if (loaded) return Status::Ok();
            }
        }
        uint32_t N_tot = 0;
        bool all_u8_nvfp4 = (prec == DFlashWeightPrec::NVFP4_G16) && ((K_expected % 32u) == 0u);
        std::vector<const SafeTensorInfo*> infos;
        infos.reserve(names.size());
        for (const auto& nm : names) {
            const SafeTensorInfo* ti = nullptr;
            Status s = find_t(nm, &ti);
            if (!s.ok()) return s;
            const bool shape_ok = (ti->shape.size() == 2u) &&
                ((ti->dtype == "U8") ? (ti->shape[1] * 2ULL == K_expected) : (ti->shape[1] == K_expected));
            if (!shape_ok) {
                return Status::Err(ErrorCode::FormatError, "DFlash2 shape mismatch on " + nm);
            }
            if (ti->dtype != "U8") all_u8_nvfp4 = false;
            N_tot += static_cast<uint32_t>(ti->shape[0]);
            infos.push_back(ti);
        }
        if (all_u8_nvfp4) {
            Status s = alloc(static_cast<uint64_t>(N_tot) * (K_expected / 2u), out_w);
            if (!s.ok()) return s;
            s = alloc(static_cast<uint64_t>(N_tot) * (K_expected / 16u), out_sc);
            if (!s.ok()) return s;
            uint32_t row_off = 0u;
            for (size_t idx = 0; idx < infos.size(); ++idx) {
                const auto* ti = infos[idx];
                const uint32_t N_part = static_cast<uint32_t>(ti->shape[0]);
                const SafeTensorInfo* sc_info  = nullptr;
                const SafeTensorInfo* sc2_info = nullptr;
                if (!(s = find_t(names[idx] + "_scale", &sc_info)).ok()) return s;
                if (!(s = find_t(names[idx] + "_scale_2", &sc2_info)).ok()) return s;
                if (sc_info->shape.size() != 2u || sc_info->shape[0] != N_part ||
                    sc_info->shape[1] != (K_expected / 16u) ||
                    (sc2_info->end_off - sc2_info->begin_off) < sizeof(float)) {
                    return Status::Err(ErrorCode::FormatError, "DFlash2 NVFP4 scale shape mismatch on " + names[idx]);
                }
                std::memcpy(static_cast<uint8_t*>(out_w->host_ptr) + static_cast<size_t>(row_off) * (K_expected / 2u),
                            data_base + ti->begin_off,
                            static_cast<size_t>(N_part) * (K_expected / 2u));
                std::memcpy(static_cast<uint8_t*>(out_sc->host_ptr) + static_cast<size_t>(row_off) * (K_expected / 16u),
                            data_base + sc_info->begin_off,
                            static_cast<size_t>(N_part) * (K_expected / 16u));
                float sc2 = 1.0f;
                std::memcpy(&sc2, data_base + sc2_info->begin_off, sizeof(float));
                if (out_sc2 != nullptr) out_sc2[idx] = sc2;
                row_off += N_part;
            }
            loaded_nvfp4_qat_ = true;
            return Status::Ok();
        }
        const bool is_grp_i4 = (prec == DFlashWeightPrec::INT4_G64 || prec == DFlashWeightPrec::INT4_G32);
        const uint32_t grp_sz = (prec == DFlashWeightPrec::INT4_G32) ? 32u : 64u;
        std::vector<uint16_t> tmp_bf16;
        if (is_grp_i4 && (K_expected % grp_sz) == 0u) {
            const uint32_t n_groups = K_expected / grp_sz;
            Status s = alloc(static_cast<uint64_t>(N_tot) * (K_expected / 2u), out_w);
            if (!s.ok()) return s;
            s = alloc(static_cast<uint64_t>(n_groups) * N_tot * sizeof(float), out_sc);
            if (!s.ok()) return s;
            uint32_t row_off = 0;
            for (size_t idx = 0; idx < infos.size(); ++idx) {
                const auto* ti = infos[idx];
                const uint32_t N_part = static_cast<uint32_t>(ti->shape[0]);
                const uint16_t* src_u16 = nullptr;
                if (!(s = resolve_bf16_rows(names[idx], ti, K_expected, &tmp_bf16, &src_u16)).ok()) return s;
                quantize_bf16_rows_to_int4_g64(
                    src_u16, N_part, K_expected, row_off, N_tot,
                    static_cast<uint8_t*>(out_w->host_ptr) + static_cast<size_t>(row_off) * (K_expected / 2u),
                    static_cast<float*>(out_sc->host_ptr), grp_sz);
                row_off += N_part;
            }
        } else if ((prec == DFlashWeightPrec::INT4_PERROW || is_grp_i4) &&
                   (K_expected % 2u) == 0u) {
            Status s = alloc(static_cast<uint64_t>(N_tot) * (K_expected / 2u), out_w);
            if (!s.ok()) return s;
            s = alloc(static_cast<uint64_t>(N_tot) * sizeof(float), out_sc);
            if (!s.ok()) return s;
            uint32_t row_off = 0;
            for (size_t idx = 0; idx < infos.size(); ++idx) {
                const auto* ti = infos[idx];
                const uint32_t N_part = static_cast<uint32_t>(ti->shape[0]);
                const uint16_t* src_u16 = nullptr;
                if (!(s = resolve_bf16_rows(names[idx], ti, K_expected, &tmp_bf16, &src_u16)).ok()) return s;
                quantize_bf16_rows_to_int4(
                    src_u16, N_part, K_expected,
                    static_cast<uint8_t*>(out_w->host_ptr) + static_cast<size_t>(row_off) * (K_expected / 2u),
                    static_cast<float*>(out_sc->host_ptr) + row_off);
                row_off += N_part;
            }
        } else if (prec != DFlashWeightPrec::BF16) {
            Status s = alloc(static_cast<uint64_t>(N_tot) * K_expected, out_w);
            if (!s.ok()) return s;
            s = alloc(static_cast<uint64_t>(N_tot) * sizeof(float), out_sc);
            if (!s.ok()) return s;
            uint32_t row_off = 0;
            for (size_t idx = 0; idx < infos.size(); ++idx) {
                const auto* ti = infos[idx];
                const uint32_t N_part = static_cast<uint32_t>(ti->shape[0]);
                const uint16_t* src_u16 = nullptr;
                if (!(s = resolve_bf16_rows(names[idx], ti, K_expected, &tmp_bf16, &src_u16)).ok()) return s;
                quantize_bf16_rows_to_int8(
                    src_u16, N_part, K_expected,
                    static_cast<int8_t*>(out_w->host_ptr) + static_cast<size_t>(row_off) * K_expected,
                    static_cast<float*>(out_sc->host_ptr) + row_off);
                row_off += N_part;
            }
        } else {
            Status s = alloc(static_cast<uint64_t>(N_tot) * K_expected * 2ULL, out_w);
            if (!s.ok()) return s;
            uint64_t byte_off = 0;
            for (size_t idx = 0; idx < infos.size(); ++idx) {
                const auto* ti = infos[idx];
                const uint32_t N_part = static_cast<uint32_t>(ti->shape[0]);
                const uint16_t* src_u16 = nullptr;
                if (!(s = resolve_bf16_rows(names[idx], ti, K_expected, &tmp_bf16, &src_u16)).ok()) return s;
                const size_t nbytes = static_cast<size_t>(N_part) * K_expected * sizeof(uint16_t);
                std::memcpy(static_cast<uint8_t*>(out_w->host_ptr) + byte_off, src_u16, nbytes);
                byte_off += nbytes;
            }
        }
        return Status::Ok();
    };

    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.intermediate_size;
    const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    if (!(st = load_linear_list({"fc.weight"}, 4u * H, fc_prec_, &fc_w_, &fc_sc_)).ok()) { ::munmap(mapped, file_sz); return st; }
    if (!(st = copy_bf16("hidden_norm.weight", &hidden_norm_w_)).ok()) { ::munmap(mapped, file_sz); return st; }
    if (!(st = copy_bf16("norm.weight", &final_norm_w_)).ok()) { ::munmap(mapped, file_sz); return st; }
    if (!(st = copy_bf16("candidate_selector.hidden_projection.weight", &sel_proj_w_)).ok()) { ::munmap(mapped, file_sz); return st; }
    if (!(st = copy_bf16("candidate_selector.predecessor_codebook", &sel_pred_cb_)).ok()) { ::munmap(mapped, file_sz); return st; }
    if (!(st = copy_bf16("candidate_selector.successor_codebook", &sel_succ_cb_)).ok()) { ::munmap(mapped, file_sz); return st; }

    auto load_kp = [&](const std::string& name, ConvWeights* cw) -> Status {
        const bool kp_grp_i4 = (kp_prec_ == DFlashWeightPrec::INT4_G64 || kp_prec_ == DFlashWeightPrec::INT4_G32);
        const uint32_t kp_gsz = (kp_prec_ == DFlashWeightPrec::INT4_G32) ? 32u : 64u;
        if ((H % 64u) == 0u && cfg_.conv_kernel_size <= 2u &&
            ((kp_grp_i4 && has_int4_g64_nax_) ||
             (kp_prec_ == DFlashWeightPrec::INT8 && has_kp_int8_))) {
            const uint32_t G_c = H / cfg_.conv_group_size;
            const uint32_t N_kp = 4u * G_c;
            const char* w_suf  = kp_grp_i4 ? ((kp_prec_ == DFlashWeightPrec::INT4_G32) ? ".kp_int4_g32" : ".kp_int4_g64") : ".kp_int8";
            const char* sc_suf = kp_grp_i4 ? ((kp_prec_ == DFlashWeightPrec::INT4_G32) ? ".kp_int4_g32_sc" : ".kp_int4_g64_sc") : ".kp_int8_sc";
            const uint64_t exp_w  = kp_grp_i4 ? static_cast<uint64_t>(N_kp) * (H / 2u) : static_cast<uint64_t>(N_kp) * H;
            const uint64_t exp_sc = kp_grp_i4 ? static_cast<uint64_t>(H / kp_gsz) * N_kp * sizeof(float)
                                              : static_cast<uint64_t>(N_kp) * sizeof(float);
            auto it_w  = tensors.find(name + w_suf);
            auto it_sc = tensors.find(name + sc_suf);
            if (it_w != tensors.end() && it_sc != tensors.end() &&
                (it_w->second.end_off - it_w->second.begin_off) == exp_w &&
                (it_sc->second.end_off - it_sc->second.begin_off) == exp_sc &&
                8ULL + hdr_len + it_w->second.end_off <= file_sz &&
                8ULL + hdr_len + it_sc->second.end_off <= file_sz) {
                Status s = alloc(exp_w, &cw->kp_w);
                if (!s.ok()) return s;
                s = alloc(exp_sc, &cw->kp_sc);
                if (!s.ok()) return s;
                std::memcpy(cw->kp_w.host_ptr, data_base + it_w->second.begin_off, static_cast<size_t>(exp_w));
                std::memcpy(cw->kp_sc.host_ptr, data_base + it_sc->second.begin_off, static_cast<size_t>(exp_sc));
                return Status::Ok();
            }
            const SafeTensorInfo* ti = nullptr;
            Status s = find_t(name, &ti);
            if (!s.ok()) return s;
            if (ti->shape.size() != 2 || ti->shape[0] != 2u * cfg_.conv_kernel_size * G_c) {
                return Status::Err(ErrorCode::FormatError, "DFlash2 kp shape mismatch on " + name);
            }
            std::vector<uint16_t> tmp_kp;
            const uint16_t* src_kp = nullptr;
            if (!(s = resolve_bf16_rows(name, ti, H, &tmp_kp, &src_kp)).ok()) return s;
            if (kp_grp_i4) {
                if (!(s = alloc(static_cast<uint64_t>(N_kp) * (H / 2u), &cw->kp_w)).ok()) return s;
                if (!(s = alloc(static_cast<uint64_t>(H / kp_gsz) * N_kp * sizeof(float), &cw->kp_sc)).ok()) return s;
                quantize_kp_bf16_to_int4_g64(
                    src_kp, G_c, cfg_.conv_kernel_size, H,
                    static_cast<uint8_t*>(cw->kp_w.host_ptr),
                    static_cast<float*>(cw->kp_sc.host_ptr), kp_gsz);
            } else {
                if (!(s = alloc(static_cast<uint64_t>(N_kp) * H, &cw->kp_w)).ok()) return s;
                if (!(s = alloc(static_cast<uint64_t>(N_kp) * sizeof(float), &cw->kp_sc)).ok()) return s;
                quantize_kp_bf16_to_int8(
                    src_kp, G_c, cfg_.conv_kernel_size, H,
                    static_cast<int8_t*>(cw->kp_w.host_ptr),
                    static_cast<float*>(cw->kp_sc.host_ptr));
            }
            return Status::Ok();
        }
        return load_linear_list({name}, H, kp_prec_, &cw->kp_w, &cw->kp_sc);
    };

    layers_.resize(cfg_.num_layers);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[l];
        if (!(st = copy_bf16(p + "input_layernorm.weight", &lw.ln1)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = copy_bf16(p + "post_attention_layernorm.weight", &lw.ln2)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = copy_bf16(p + "self_attn.q_norm.weight", &lw.q_norm)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = copy_bf16(p + "self_attn.k_norm.weight", &lw.k_norm)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = load_linear_list({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                                    H, qkvo_prec_, &lw.qkv_w, &lw.qkv_sc, p + "self_attn.qkv_proj.weight", lw.qkv_sc2)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = load_linear_list({p + "self_attn.o_proj.weight"}, q_dim, qkvo_prec_, &lw.o_w, &lw.o_sc, std::string(), &lw.o_sc2)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = load_linear_list({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
                                    H, mlp_prec_, &lw.gu_w, &lw.gu_sc, p + "mlp.gu_proj.weight", lw.gu_sc2)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = load_linear_list({p + "mlp.down_proj.weight"}, I, mlp_prec_, &lw.down_w, &lw.down_sc, std::string(), &lw.down_sc2)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = load_kp(p + "attention_conv.kernel_projection.weight", &lw.aconv)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = copy_bf16(p + "attention_conv.base_kernel", &lw.aconv.base_bf16)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = load_kp(p + "mlp_conv.kernel_projection.weight", &lw.mconv)).ok()) { ::munmap(mapped, file_sz); return st; }
        if (!(st = copy_bf16(p + "mlp_conv.base_kernel", &lw.mconv.base_bf16)).ok()) { ::munmap(mapped, file_sz); return st; }
    }
    ::munmap(mapped, file_sz);

    // Optional vocab shortlist LUT (`df2-vocab-32k.u32` or `DYNAMO_DFLASH_SHORTLIST`)
    shortlist_vocab_ = 0u;
    shortlist_host_.clear();
    {
        const char* no_sl = std::getenv("DYNAMO_DFLASH_NO_SHORTLIST");
        const bool disable_sl = (no_sl != nullptr && std::strcmp(no_sl, "0") != 0);
        if (!disable_sl && pl_remap_shortlist_.valid()) {
            const char* env_sl = std::getenv("DYNAMO_DFLASH_SHORTLIST");
            const std::string sl_path = (env_sl != nullptr && env_sl[0] != '\0')
                ? std::string(env_sl)
                : (snap_dir + "/df2-vocab-32k.u32");
            std::ifstream sf(sl_path, std::ios::binary | std::ios::ate);
            if (sf.good()) {
                const std::streamoff sz = sf.tellg();
                if (sz >= 64 && (sz % 4) == 0) {
                    const uint32_t cnt = static_cast<uint32_t>(sz / 4);
                    sf.seekg(0, std::ios::beg);
                    std::vector<uint32_t> ids(cnt);
                    if (sf.read(reinterpret_cast<char*>(ids.data()), sz)) {
                        bool valid_ids = (cnt <= cfg_.vocab_size_real);
                        for (uint32_t v : ids) {
                            if (v >= cfg_.vocab_size_real) { valid_ids = false; break; }
                        }
                        if (valid_ids && alloc(static_cast<uint64_t>(cnt) * sizeof(uint32_t), &shortlist_ids_).ok()) {
                            std::memcpy(shortlist_ids_.host_ptr, ids.data(), static_cast<size_t>(cnt) * sizeof(uint32_t));
                            shortlist_host_  = std::move(ids);
                            shortlist_vocab_ = cnt;
                        }
                    }
                }
            }
        }
    }
    if (loaded_nvfp4_qat_ || shortlist_vocab_ > 0u) {
        const char* pstr = (mlp_prec_ == DFlashWeightPrec::NVFP4_G16) ? "nvfp4_g16"
                         : (mlp_prec_ == DFlashWeightPrec::INT8) ? "int8"
                         : (mlp_prec_ == DFlashWeightPrec::BF16) ? "bf16"
                         : (mlp_prec_ == DFlashWeightPrec::INT4_G32) ? "int4_g32"
                         : (mlp_prec_ == DFlashWeightPrec::INT4_G64) ? "int4_g64" : "int4";
        std::fprintf(stderr, "[DFlash2] loaded nvfp4_qat=%d prec=%s shortlist_vocab=%u\n",
                     loaded_nvfp4_qat_ ? 1 : 0, pstr, shortlist_vocab_);
    }

    // Pack layer 0..4 K/V projections [q_dim .. q_dim + 2*kv_dim) for 1-dispatch ingest.
    // (Skipped for NVFP4_G16 so encode_ingest runs 5 concurrent dispatches with per-layer k/v scale_2.)
    if (cfg_.num_layers == 5u && qkvo_prec_ != DFlashWeightPrec::NVFP4_G16) {
        const uint32_t kv2   = 2u * kv_dim;
        const uint32_t N_all = cfg_.num_layers * kv2;
        const uint32_t g_sz  = (qkvo_prec_ == DFlashWeightPrec::INT4_G32) ? 32u : 64u;
        const bool is_grp_kv = (qkvo_prec_ == DFlashWeightPrec::INT4_G64 || qkvo_prec_ == DFlashWeightPrec::INT4_G32) &&
                               has_int4_g64_nax_ && ((H % g_sz) == 0u);
        const bool is_i4_pr  = (!is_grp_kv) && (qkvo_prec_ == DFlashWeightPrec::INT4_PERROW ||
                                                qkvo_prec_ == DFlashWeightPrec::INT4_G64 ||
                                                qkvo_prec_ == DFlashWeightPrec::INT4_G32) && has_int4_nax_;
        const bool is_i8_kv  = (!is_grp_kv && !is_i4_pr && qkvo_prec_ != DFlashWeightPrec::BF16);
        const uint64_t row_bytes = (is_grp_kv || is_i4_pr) ? (H / 2u) : (is_i8_kv ? H : (2u * H));
        if (alloc(static_cast<uint64_t>(N_all) * row_bytes, &ingest_kv_w_).ok()) {
            const uint32_t n_groups = is_grp_kv ? (H / g_sz) : 1u;
            const bool sc_ok = (!is_grp_kv && !is_i4_pr && !is_i8_kv) ||
                               alloc(static_cast<uint64_t>(n_groups) * N_all * sizeof(float), &ingest_kv_sc_).ok();
            if (sc_ok) {
                for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
                    const LayerWeights& lw = layers_[l];
                    std::memcpy(static_cast<uint8_t*>(ingest_kv_w_.host_ptr) + static_cast<size_t>(l) * kv2 * row_bytes,
                                static_cast<const uint8_t*>(lw.qkv_w.host_ptr) + static_cast<size_t>(q_dim) * row_bytes,
                                static_cast<size_t>(kv2) * row_bytes);
                    if (is_grp_kv) {
                        const auto* ssc = static_cast<const float*>(lw.qkv_sc.host_ptr);
                        auto* dsc = static_cast<float*>(ingest_kv_sc_.host_ptr);
                        for (uint32_t kg = 0u; kg < n_groups; ++kg) {
                            std::memcpy(dsc + static_cast<size_t>(kg) * N_all + l * kv2,
                                        ssc + static_cast<size_t>(kg) * (q_dim + kv2) + q_dim,
                                        kv2 * sizeof(float));
                        }
                    } else if (is_i4_pr || is_i8_kv) {
                        std::memcpy(static_cast<float*>(ingest_kv_sc_.host_ptr) + l * kv2,
                                    static_cast<const float*>(lw.qkv_sc.host_ptr) + q_dim,
                                    kv2 * sizeof(float));
                    }
                }
                has_packed_ingest_kv_ = true;
                ingest_kv_is_int8_    = false;
            }
        }
    } else if (cfg_.num_layers == 5u && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16) {
        // Pack layer 0..4 K/V projections as INT8 (23.6 MB total) so prefill ingest (`chunk >= 16`)
        // executes in ONE BM=64 BN=128 hardware `bfloat x int8_t` NAX dispatch instead of 5 BM=16
        // software-decoded NVFP4 dispatches, while decode commit (`chunk < 16`) stays native NVFP4_G16.
        const uint32_t kv2   = 2u * kv_dim;
        const uint32_t N_all = cfg_.num_layers * kv2;
        if (alloc(static_cast<uint64_t>(N_all) * H, &ingest_kv_w_).ok() &&
            alloc(static_cast<uint64_t>(N_all) * sizeof(float), &ingest_kv_sc_).ok()) {
            std::vector<uint16_t> tmp_bf16(static_cast<size_t>(kv_dim) * H);
            const size_t w_row_b  = H / 2u;
            const size_t sc_row_b = H / 16u;
            for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
                const LayerWeights& lw = layers_[l];
                const auto* w_base  = static_cast<const uint8_t*>(lw.qkv_w.host_ptr);
                const auto* sc_base = static_cast<const uint8_t*>(lw.qkv_sc.host_ptr);
                // K rows: [q_dim .. q_dim + kv_dim)
                dequant_modelopt_nvfp4_to_bf16(
                    w_base  + static_cast<size_t>(q_dim) * w_row_b,
                    sc_base + static_cast<size_t>(q_dim) * sc_row_b,
                    lw.qkv_sc2[1], kv_dim, H, tmp_bf16.data());
                quantize_bf16_rows_to_int8(
                    tmp_bf16.data(), kv_dim, H,
                    static_cast<int8_t*>(ingest_kv_w_.host_ptr) + static_cast<size_t>(l * kv2) * H,
                    static_cast<float*>(ingest_kv_sc_.host_ptr) + static_cast<size_t>(l * kv2));
                // V rows: [q_dim + kv_dim .. q_dim + 2*kv_dim)
                dequant_modelopt_nvfp4_to_bf16(
                    w_base  + static_cast<size_t>(q_dim + kv_dim) * w_row_b,
                    sc_base + static_cast<size_t>(q_dim + kv_dim) * sc_row_b,
                    lw.qkv_sc2[2], kv_dim, H, tmp_bf16.data());
                quantize_bf16_rows_to_int8(
                    tmp_bf16.data(), kv_dim, H,
                    static_cast<int8_t*>(ingest_kv_w_.host_ptr) + static_cast<size_t>(l * kv2 + kv_dim) * H,
                    static_cast<float*>(ingest_kv_sc_.host_ptr) + static_cast<size_t>(l * kv2 + kv_dim));
            }
            has_packed_ingest_kv_ = true;
            ingest_kv_is_int8_    = true;
        }
        // Also pack contiguous NVFP4 K/V slices [5 * 2 * kv_dim, H/2] + scales for 1-dispatch decode ingest!
        if (alloc(static_cast<uint64_t>(N_all) * (H / 2u), &ingest_kv_nvfp4_w_).ok() &&
            alloc(static_cast<uint64_t>(N_all) * (H / 16u), &ingest_kv_nvfp4_sc_).ok()) {
            const size_t w_row_b  = H / 2u;
            const size_t sc_row_b = H / 16u;
            for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
                const LayerWeights& lw = layers_[l];
                std::memcpy(static_cast<uint8_t*>(ingest_kv_nvfp4_w_.host_ptr) + static_cast<size_t>(l) * kv2 * w_row_b,
                            static_cast<const uint8_t*>(lw.qkv_w.host_ptr) + static_cast<size_t>(q_dim) * w_row_b,
                            static_cast<size_t>(kv2) * w_row_b);
                std::memcpy(static_cast<uint8_t*>(ingest_kv_nvfp4_sc_.host_ptr) + static_cast<size_t>(l) * kv2 * sc_row_b,
                            static_cast<const uint8_t*>(lw.qkv_sc.host_ptr) + static_cast<size_t>(q_dim) * sc_row_b,
                            static_cast<size_t>(kv2) * sc_row_b);
                ingest_kv_nvfp4_sc2_[l * 2u + 0u] = lw.qkv_sc2[1];
                ingest_kv_nvfp4_sc2_[l * 2u + 1u] = lw.qkv_sc2[2];
            }
        }
    }

    // 5. Allocate scratch buffers (pre-allocated statically for 0 serving allocations)
    // v0.15.0: size scratch_h_ctx_ for kMaxLargeIngestRows (4864 -> 22.4 MB) and scratch_kv_ingest_ for
    // max(5 * kIngestChunkRows, kMaxLargeIngestRows) (19.9 MB L2-hot layer-pipelined, saving 80 MB vs 5-layer!).
    const uint32_t large_ing_rows = has_v015_large_batch_ingest_ ? kMaxLargeIngestRows : kIngestChunkRows;
    const uint64_t kv_ing_rows    = std::max<uint64_t>(uint64_t(cfg_.num_layers) * kIngestChunkRows, large_ing_rows);
    if (!(st = alloc(uint64_t(kIngestChunkRows) * (4u * H) * 2ULL, &scratch_taps_cat_)).ok()) return st;
    if (!(st = alloc(uint64_t(large_ing_rows) * H * 2ULL, &scratch_h_ctx_)).ok()) return st;
    if (!(st = alloc(kv_ing_rows * (2u * kv_dim) * 2ULL, &scratch_kv_ingest_)).ok()) return st;

    const uint32_t groups = H / cfg_.conv_group_size;
    const uint32_t kp_dim = 2u * cfg_.conv_kernel_size * groups; // 576
    if (!(st = alloc(uint64_t(kMaxBlockRows) * H * 2ULL, &scratch_x_[0])).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * H * 2ULL, &scratch_x_[1])).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * H * 2ULL, &scratch_n_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * kp_dim * 2ULL, &scratch_dyn_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * H * 2ULL, &scratch_c_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * (q_dim + 2u * kv_dim) * 2ULL, &scratch_qkv_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * q_dim * 2ULL, &scratch_q_rot_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxSplits) * cfg_.num_q_heads * kMaxBlockRows * sizeof(float) * 2ULL, &scratch_attn_ml_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxSplits) * cfg_.num_q_heads * kMaxBlockRows * cfg_.head_dim * sizeof(float), &scratch_attn_acc_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows + 16u) * q_dim * 2ULL, &scratch_attn_out_)).ok()) return st;
    if (scratch_attn_out_.host_ptr) std::memset(scratch_attn_out_.host_ptr, 0, scratch_attn_out_.size);
    if (!(st = alloc(uint64_t(kMaxBlockRows) * H * 2ULL, &scratch_o_out_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows + 16u) * I * 2ULL, &scratch_mlp_mid_)).ok()) return st;
    if (scratch_mlp_mid_.host_ptr) std::memset(scratch_mlp_mid_.host_ptr, 0, scratch_mlp_mid_.size);
    if (!(st = alloc(uint64_t(kMaxBlockRows) * H * 2ULL, &scratch_h_final_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows + 64u) * H * 2ULL, &scratch_h_final_half_)).ok()) return st;
    if (scratch_h_final_half_.host_ptr) std::memset(scratch_h_final_half_.host_ptr, 0, scratch_h_final_half_.size);
    if (!(st = alloc(uint64_t(kMaxBlockRows + 64u) * sizeof(float), &scratch_h_final_scales_)).ok()) return st;
    if (scratch_h_final_scales_.host_ptr) std::memset(scratch_h_final_scales_.host_ptr, 0, scratch_h_final_scales_.size);
    if (!(st = alloc(uint64_t(kMaxBlockRows) * cfg_.selector_rank * sizeof(float), &scratch_sel_proj_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * std::max(cfg_.vocab_size_padded, cfg_.vocab_size_real) * sizeof(float),
                     &scratch_base_logits_)).ok()) return st;
    const uint32_t s1_chunks_cap = std::max<uint32_t>(kTop16Chunks, 128u);
    if (!(st = alloc(uint64_t(kMaxBlockRows) * s1_chunks_cap * cfg_.selector_top_k * sizeof(int32_t), &scratch_s1_ids_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * s1_chunks_cap * cfg_.selector_top_k * sizeof(float), &scratch_s1_vals_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * cfg_.selector_top_k * sizeof(int32_t), &scratch_cand_ids_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * cfg_.selector_top_k * sizeof(float), &scratch_cand_base_)).ok()) return st;
    if (!(st = alloc(uint64_t(kMaxBlockRows) * cfg_.selector_top_k * sizeof(float), &scratch_cand_probs_)).ok()) return st;
    if (!(st = alloc(sizeof(DFlashTreeOutput), &scratch_tree_out_)).ok()) return st;
    if (!(st = alloc(16ULL * cfg_.selector_top_k * sizeof(int32_t), &scratch_tree_cand_ids_)).ok()) return st;
    if (!(st = alloc(16ULL * cfg_.selector_top_k * sizeof(float), &scratch_tree_cand_probs_)).ok()) return st;
    if (!(st = alloc(sizeof(int32_t) * 32ULL, &scratch_anchor_id_)).ok()) return st;
    if (!(st = alloc(256ULL * sizeof(float), &scratch_draft_cum_)).ok()) return st;
    if (scratch_draft_cum_.host_ptr) {
        auto* cp = static_cast<float*>(scratch_draft_cum_.host_ptr);
        for (uint32_t i = 0u; i < 256u; ++i) cp[i] = 1.0f;
    }
    if (!(st = alloc(uint64_t(kMaxBlockRows) * std::max<uint64_t>(288ULL, ceil_div(H, 8u)) * sizeof(float),
                     &scratch_ss_ws_)).ok()) return st;
    if (!(st = alloc(1024ULL * sizeof(uint32_t), &scratch_fused_ctr_)).ok()) return st;
    std::memset(scratch_fused_ctr_.host_ptr, 0, scratch_fused_ctr_.size);

    kv_slots_.resize(max_seqs_);
    ready_ = true;
    return Status::Ok();
}

void DFlash2Drafter::bind_target_heads(const QuantWeightView& fp8_unembed,
                                       const QuantWeightView& nvfp4_unembed,
                                       const QuantWeightView& exact_unembed) noexcept {
    target_fp8_head_   = fp8_unembed;
    target_nvfp4_head_ = nvfp4_unembed;
    target_exact_head_ = exact_unembed;
    has_shortlist_fp8_ = false;
    shortlist_fp8_head_ = QuantWeightView{};
    int4_head_rows_    = 0u;

    // Build compact FP8 shortlist unembed table [shortlist_vocab_, K] when shortlist is loaded.
    if (shortlist_vocab_ > 0u && device_ && fp8_unembed.data.valid() &&
        fp8_unembed.data.host_ptr != nullptr &&
        fp8_unembed.rows >= cfg_.vocab_size_real && fp8_unembed.cols > 0u) {
        const uint32_t S = shortlist_vocab_;
        const uint32_t K = fp8_unembed.cols;
        if (device_->alloc_shared(static_cast<uint64_t>(S) * K, kDynamoTensorAlign, &shortlist_fp8_w_).ok()) {
            const auto* src_w = static_cast<const uint8_t*>(fp8_unembed.data.host_ptr);
            auto*       dst_w = static_cast<uint8_t*>(shortlist_fp8_w_.host_ptr);
            for (uint32_t i = 0u; i < S; ++i) {
                const uint32_t tok = shortlist_host_[i];
                std::memcpy(dst_w + static_cast<size_t>(i) * K,
                            src_w + static_cast<size_t>(tok) * K, K);
            }
            bool sc_ok = true;
            BufferView sc_view{};
            if (fp8_unembed.scales.valid()) {
                if (fp8_unembed.scales.size >= static_cast<uint64_t>(fp8_unembed.rows) * sizeof(float) &&
                    fp8_unembed.scales.host_ptr != nullptr) {
                    sc_ok = device_->alloc_shared(static_cast<uint64_t>(S) * sizeof(float),
                                                  kDynamoTensorAlign, &shortlist_fp8_sc_).ok();
                    if (sc_ok) {
                        const auto* src_sc = static_cast<const float*>(fp8_unembed.scales.host_ptr);
                        auto*       dst_sc = static_cast<float*>(shortlist_fp8_sc_.host_ptr);
                        for (uint32_t i = 0u; i < S; ++i) {
                            dst_sc[i] = src_sc[shortlist_host_[i]];
                        }
                        sc_view = shortlist_fp8_sc_.view();
                    }
                } else {
                    sc_view = fp8_unembed.scales; // scalar scale
                }
            }
            if (sc_ok) {
                shortlist_fp8_head_.data       = shortlist_fp8_w_.view();
                shortlist_fp8_head_.scales     = sc_view;
                shortlist_fp8_head_.quant_kind = fp8_unembed.quant_kind;
                shortlist_fp8_head_.rows       = S;
                shortlist_fp8_head_.cols       = K;
                has_shortlist_fp8_             = true;
            }
        }
    }

    const QuantWeightView& q_src_fp8 = has_shortlist_fp8_ ? shortlist_fp8_head_ : fp8_unembed;

    const char* head_env = std::getenv("DYNAMO_DFLASH_HEAD");
    const bool head_env_set = (head_env != nullptr && head_env[0] != '\0');
    // When a compact vocab shortlist (e.g. 32K) is active and user didn't force an INT4 head,
    // prefer the lossless shortlist FP8 head (75.5 MB, ~155 us vs 545 us full-vocab INT4, higher acceptance).
    const bool auto_shortlist_fp8 = !head_env_set && has_shortlist_fp8_ && has_fp8_nax_;
    const bool env_override_non_i4 = auto_shortlist_fp8 || (head_env_set &&
        (std::strcmp(head_env, "nvfp4") == 0 || std::strcmp(head_env, "fp8") == 0 || std::strcmp(head_env, "exact") == 0));
    const bool want_g64       = (head_env_set && std::strcmp(head_env, "int4") == 0);
    const bool want_pr        = (head_env_set && std::strcmp(head_env, "int4_pr") == 0);
    const bool want_g256      = (head_env_set && std::strcmp(head_env, "int4_g256") == 0);
    const bool want_uint2     = (head_env_set && std::strcmp(head_env, "uint2") == 0);
    const bool want_uint2_fp8 = (head_env_set && std::strcmp(head_env, "uint2_fp8") == 0);
    const bool want_g128      = !env_override_non_i4 && !want_g64 && !want_pr && !want_g256 && !want_uint2 && !want_uint2_fp8;
    int4_head_mode_ = 0u;
    if (!env_override_non_i4 && device_ && q_src_fp8.data.valid() && q_src_fp8.rows > 0u) {
        const uint32_t N = q_src_fp8.rows;
        const uint32_t K = q_src_fp8.cols;
        auto run_fp8_quant = [&](const MetalPipeline& qpl, uint64_t w_bytes, uint32_t gx, uint32_t gy, uint64_t sc_bytes, uint32_t mode) {
            if (device_->alloc_shared(w_bytes, kDynamoTensorAlign, &int4_head_w_).ok() &&
                device_->alloc_shared(sc_bytes, kDynamoTensorAlign, &int4_head_sc_).ok()) {
                std::unique_ptr<MetalCommandStream> qs;
                if (MetalCommandStream::create(*device_, 4u, &qs).ok() && qs->begin_frame().ok()) {
                    DFlashQuantFp8Params qp{};
                    qp.N = N;
                    qp.K = K;
                    qp.scale_stride = q_src_fp8.scales.valid()
                        ? ((q_src_fp8.scales.size >= static_cast<uint64_t>(N) * sizeof(float)) ? 1u : 0u)
                        : 2u;
                    qp.scalar_scale = 1.0f;
                    const BufferView bufs[4] = {
                        q_src_fp8.data,
                        q_src_fp8.scales.valid() ? q_src_fp8.scales : q_src_fp8.data,
                        int4_head_w_.view(),
                        int4_head_sc_.view(),
                    };
                    qs->dispatch_threadgroups(qpl, gx, gy, 1u, 256u, 1u, 1u, bufs, 4u, &qp, sizeof(qp));
                    uint64_t ev = 0;
                    if (qs->commit(&ev).ok() && qs->wait_event(ev).ok()) {
                        int4_head_mode_ = mode;
                        int4_head_rows_ = N;
                    }
                }
            }
        };
        if ((want_uint2_fp8 || want_uint2) && pl_quant_fp8_uint2_g128_h_.valid() && pl_head_uint2_g128_h_.valid() && (K % 128u) == 0u) {
            const uint32_t mode = (want_uint2_fp8 && pl_top64_fp8_refine_fused_.valid()) ? 5u : 4u;
            run_fp8_quant(pl_quant_fp8_uint2_g128_h_, static_cast<uint64_t>(N) * (K / 4u),
                          ceil_div(N, 8u), K / 128u, static_cast<uint64_t>(K / 128u) * N * 4ULL, mode);
        } else if (want_pr && pl_quant_fp8_int4_pr_.valid() && has_int4_nax_ && (K % 4u) == 0u) {
            run_fp8_quant(pl_quant_fp8_int4_pr_, static_cast<uint64_t>(N) * (K / 2u),
                          ceil_div(N, 8u), 1u, static_cast<uint64_t>(N) * sizeof(float), 3u);
        } else if (want_g256 && pl_quant_fp8_int4_g256_h_.valid() && pl_head_int4_g256_h_.valid() && (K % 256u) == 0u) {
            run_fp8_quant(pl_quant_fp8_int4_g256_h_, static_cast<uint64_t>(N) * (K / 2u),
                          ceil_div(N, 8u), K / 256u, static_cast<uint64_t>(K / 256u) * N * 2ULL, 6u);
        } else if (want_g128 && pl_quant_fp8_int4_g128_h_.valid() && pl_head_int4_g128_h_.valid() && (K % 128u) == 0u) {
            run_fp8_quant(pl_quant_fp8_int4_g128_h_, static_cast<uint64_t>(N) * (K / 2u),
                          ceil_div(N, 8u), K / 128u, static_cast<uint64_t>(K / 128u) * N * 2ULL, 2u);
        } else if (has_int4_g64_nax_ && pl_quant_fp8_int4_g64_.valid() && (K % 64u) == 0u) {
            run_fp8_quant(pl_quant_fp8_int4_g64_, static_cast<uint64_t>(N) * (K / 2u),
                          ceil_div(N, 8u), K / 64u, static_cast<uint64_t>(K / 64u) * N * sizeof(float), 1u);
        }
    }
}

QuantWeightView DFlash2Drafter::select_head_weight() const noexcept {
    static const char* kHeadEnv = std::getenv("DYNAMO_DFLASH_HEAD");
    if (kHeadEnv != nullptr) {
        if (std::strcmp(kHeadEnv, "fp8") == 0) {
            if (has_shortlist_fp8_ && has_fp8_nax_) return shortlist_fp8_head_;
            if (target_fp8_head_.data.valid()) return target_fp8_head_;
        }
        if (std::strcmp(kHeadEnv, "nvfp4") == 0 && target_nvfp4_head_.data.valid()) {
            return target_nvfp4_head_;
        }
        if (std::strcmp(kHeadEnv, "exact") == 0 && target_exact_head_.data.valid()) {
            return target_exact_head_;
        }
    }
    if (has_shortlist_fp8_ && has_fp8_nax_) {
        return shortlist_fp8_head_;
    }
    if (target_nvfp4_head_.data.valid() && (has_nvfp4_nax_ || has_nvfp4_simt_)) {
        return target_nvfp4_head_;
    }
    if (target_fp8_head_.data.valid() && has_fp8_nax_) {
        return target_fp8_head_;
    }
    return target_exact_head_;
}

bool DFlash2Drafter::supports_head_kind(QuantKind qk) const noexcept {
    switch (qk) {
        case QuantKind::FP8_PerRow:
        case QuantKind::FP8_HeadScreen:
            return has_fp8_nax_;
        case QuantKind::NVFP4_G16:
        case QuantKind::NVFP4_AWQ_GPTQ:
            return has_nvfp4_simt_ || has_nvfp4_nax_;
        case QuantKind::P12_Lossless:
            return has_p12_;
        case QuantKind::None:
            return true;
        default:
            return false;
    }
}

void DFlash2Drafter::reset_slot(uint32_t slot_idx, uint32_t valid_pos_lo) noexcept {
    if (slot_idx >= kv_slots_.size()) {
        kv_slots_.resize(slot_idx + 1u);
    }
    kv_slots_[slot_idx].valid_pos_lo = valid_pos_lo;
}

Status DFlash2Drafter::ensure_slot_kv(uint32_t slot_idx) {
    if (!ready_ || !device_) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 not initialized");
    }
    if (slot_idx >= kv_slots_.size()) {
        kv_slots_.resize(slot_idx + 1u);
    }
    SlotKV& sk = kv_slots_[slot_idx];
    if (sk.allocated) return Status::Ok();
    const uint32_t kv_dim      = cfg_.num_kv_heads * cfg_.head_dim;
    const uint64_t plane_bytes = static_cast<uint64_t>(kKvRingCap) * kv_dim * 2ULL;
    const uint64_t slab_bytes  = static_cast<uint64_t>(cfg_.num_layers) * 2ULL * plane_bytes;
    Status st = device_->alloc_shared(slab_bytes, kDynamoTensorAlign, &sk.kv_slab);
    if (!st.ok()) return st;
    if (sk.kv_slab.host_ptr) std::memset(sk.kv_slab.host_ptr, 0, static_cast<size_t>(slab_bytes));
    sk.k.resize(cfg_.num_layers);
    sk.v.resize(cfg_.num_layers);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        sk.k[l] = sk.kv_slab.view((2ULL * l + 0ULL) * plane_bytes, plane_bytes);
        sk.v[l] = sk.kv_slab.view((2ULL * l + 1ULL) * plane_bytes, plane_bytes);
    }
    sk.allocated = true;
    return Status::Ok();
}

void DFlash2Drafter::encode_linear(MetalCommandStream& s,
                                   const BufferView& x,
                                   const MetalBuffer& w,
                                   const MetalBuffer& sc,
                                   const BufferView& residual,
                                   const BufferView& out,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   DFlashWeightPrec prec,
                                   bool out_f32,
                                   bool add_residual,
                                   uint32_t w_row_offset,
                                   uint32_t w_row_total,
                                   const float* sc2,
                                   uint32_t seg0_n,
                                   uint32_t seg1_n) {
    if (prec == DFlashWeightPrec::NVFP4_G16 && has_nvfp4_body_ && sc.view().valid() &&
        !add_residual && (K % 32u) == 0u) {
        const float s0 = (sc2 != nullptr) ? sc2[0] : 1.0f;
        const float s1 = (sc2 != nullptr) ? sc2[1] : s0;
        const float s2 = (sc2 != nullptr) ? sc2[2] : s1;
        const uint32_t g0 = (seg0_n > 0u) ? seg0_n : N;
        const uint32_t g1 = (seg1_n > 0u) ? seg1_n : N;
        DFlashNvfp4LinearParams np{M, N, K, g0, g1, out_f32 ? 1u : 0u, w_row_offset, 0u, s0, s1, s2, 0.0f};
        const BufferView bufs[4] = {x, w.view(), sc.view(), out};
        static const bool kNoMultiM = (std::getenv("DYNAMO_DFLASH_NO_MULTIM") != nullptr);
        if (!kNoMultiM && has_nvfp4_multi_m_ && M > 48u && pl_lin_nvfp4_m64_.valid()) {
            s.dispatch_threadgroups(pl_lin_nvfp4_m64_, ceil_div(N, 32u), ceil_div(M, 64u), 1,
                                    128, 1, 1, bufs, 4, &np, sizeof(np));
        } else if (!kNoMultiM && has_nvfp4_multi_m_ && M > 32u && pl_lin_nvfp4_m48_.valid()) {
            s.dispatch_threadgroups(pl_lin_nvfp4_m48_, ceil_div(N, 32u), ceil_div(M, 48u), 1,
                                    128, 1, 1, bufs, 4, &np, sizeof(np));
        } else if (!kNoMultiM && has_nvfp4_multi_m_ && M > 16u && pl_lin_nvfp4_m32_.valid()) {
            s.dispatch_threadgroups(pl_lin_nvfp4_m32_, ceil_div(N, 32u), ceil_div(M, 32u), 1,
                                    128, 1, 1, bufs, 4, &np, sizeof(np));
        } else {
            s.dispatch_threadgroups(pl_lin_nvfp4_, ceil_div(N, 32u), ceil_div(M, 16u), 1,
                                    128, 1, 1, bufs, 4, &np, sizeof(np));
        }
        return;
    }
    const bool is_grp_i4  = (prec == DFlashWeightPrec::INT4_G64 || prec == DFlashWeightPrec::INT4_G32);
    const uint32_t grp_sz = (prec == DFlashWeightPrec::INT4_G32) ? 32u : 64u;
    const bool use_i4_g64 = (is_grp_i4 && has_int4_g64_nax_ && sc.view().valid() && (K % grp_sz) == 0u);
    const bool use_i4_pr  = (!use_i4_g64 &&
                             (prec == DFlashWeightPrec::INT4_PERROW || is_grp_i4) &&
                             has_int4_nax_ && sc.view().valid());
    const bool use_i8     = (!use_i4_g64 && !use_i4_pr && prec != DFlashWeightPrec::BF16 && sc.view().valid());
    const uint32_t sc_str = (w_row_total > 0u) ? w_row_total : (w_row_offset + N);
    const uint32_t g32_bit = (use_i4_g64 && prec == DFlashWeightPrec::INT4_G32) ? 0x80000000u : 0u;
    DFlashLinearParams lp{M, N, K, (use_i4_g64 || use_i4_pr || use_i8) ? 1u : 0u,
                          out_f32 ? 1u : 0u, add_residual ? 1u : 0u, w_row_offset,
                          use_i4_g64 ? (g32_bit | sc_str) : 0u};
    const BufferView bufs[5] = {
        x, w.view(),
        sc.view().valid() ? sc.view() : out,
        residual.valid() ? residual : out,
        out,
    };
    if (use_i8 && has_int8_m64_ && M >= 32u) {
        s.dispatch_threadgroups(pl_lin_int8_m64_, ceil_div(N, 128u), ceil_div(M, 64u), 1,
                                128, 1, 1, bufs, 5, &lp, sizeof(lp));
        return;
    }
    const MetalPipeline& pl = use_i4_g64 ? pl_lin_int4_g64_
                                         : (use_i4_pr ? pl_lin_int4_ : (use_i8 ? pl_lin_int8_ : pl_lin_bf16_));
    s.dispatch_threadgroups(pl, ceil_div(N, 32u), ceil_div(M, 16u), 1,
                            128, 1, 1, bufs, 5, &lp, sizeof(lp));
}

void DFlash2Drafter::encode_lookup_embed(MetalCommandStream& s,
                                         const BufferView& tok_ids,
                                         uint32_t num_tokens,
                                         const BufferView& embed_table,
                                         const BufferView& out_embeds) {
    if (!ready_ || num_tokens == 0u || !tok_ids.valid() || !embed_table.valid() || !out_embeds.valid()) {
        return;
    }
    DFlashLookupParams lp{num_tokens, cfg_.hidden_size, cfg_.vocab_size_real, 0u};
    const BufferView bufs[3] = {tok_ids, embed_table, out_embeds};
    s.dispatch_threadgroups(pl_lookup_embed_, ceil_div(cfg_.hidden_size / 8u, 64u), num_tokens, 1,
                            64, 1, 1, bufs, 3, &lp, sizeof(lp));
}

void DFlash2Drafter::encode_ingest_batch_large(MetalCommandStream& s, const DFlashBatchedIngestDispatch& p) {
    const uint32_t H      = cfg_.hidden_size;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    DFlashV015LargeBatchIngestParams lp{};
    lp.H            = H;
    lp.N            = H;
    lp.num_kv_heads = cfg_.num_kv_heads;
    lp.head_dim     = cfg_.head_dim;
    lp.ring_cap     = kKvRingCap;
    lp.num_layers   = cfg_.num_layers;
    lp.eps          = cfg_.rms_norm_eps;
    lp.rope_theta   = cfg_.rope_theta;

    const char* no_v016_ing_env = std::getenv("DYNAMO_NO_V016_INGEST_OPT");
    const bool  use_v016_ing    = has_v016_large_batch_ingest_ && cfg_.num_layers == 5u && cfg_.head_dim == 128u &&
                                  !(no_v016_ing_env != nullptr && no_v016_ing_env[0] != '\0' &&
                                    std::strcmp(no_v016_ing_env, "0") != 0);

    uint32_t act_slots[16]{};
    uint32_t B_act = 0u;
    uint32_t total_rows = 0u;
    uint32_t total_tiles = 0u;
    const uint32_t B_in = std::min<uint32_t>(p.num_streams, 16u);
    for (uint32_t b = 0u; b < B_in; ++b) {
        if (p.num_commit[b] == 0u) continue;
        if (!ensure_slot_kv(p.slot_idxs[b]).ok()) return;
        lp.out_off[B_act]     = total_rows;
        lp.num_commit[B_act]  = p.num_commit[b];
        lp.tap_row_off[B_act] = p.tap_row_off[b];
        lp.pos0[B_act]        = p.pos0[b];
        lp.tile_start[B_act]  = total_tiles;
        act_slots[B_act]      = p.slot_idxs[b];
        total_rows           += p.num_commit[b];
        total_tiles          += ceil_div(p.num_commit[b], 32u);
        ++B_act;
    }
    if (B_act == 0u || total_rows == 0u) return;
    lp.num_streams   = B_act;
    lp.total_rows    = total_rows;
    lp.total_m_tiles = total_tiles;

    // 1. Batched per-stream tile-aligned concat+fc INT8 NAX (reads fc_w 1x!)
    const BufferView fbufs[7] = {
        p.tap_bufs[0], p.tap_bufs[1], p.tap_bufs[2], p.tap_bufs[3],
        fc_w_.view(), fc_sc_.view(), scratch_h_ctx_.view(),
    };
    if (use_v016_ing) {
        s.dispatch_threadgroups(pl_v016_concat_fc_int8_t32x128w4_esg_, ceil_div(H, 128u), total_tiles, 1u,
                                128u, 1u, 1u, fbufs, 7u, &lp, sizeof(lp));
    } else {
        s.dispatch_threadgroups(pl_v015_concat_fc_int8_t32x64w2_batch_, ceil_div(H, 64u), total_tiles, 1u,
                                64u, 1u, 1u, fbufs, 7u, &lp, sizeof(lp));
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    // 2. Hidden RMSNorm in-place across all total_rows (+ 1x RoPE cos/sin table precompute in v0.16!)
    if (use_v016_ing) {
        const BufferView nbufs[4] = {
            scratch_h_ctx_.view(), hidden_norm_w_.view(), scratch_h_ctx_.view(), scratch_kv_ingest_.view(),
        };
        s.dispatch_threadgroups(pl_v016_rmsnorm_rope_bf16_, total_rows, 1u, 1u,
                                256u, 1u, 1u, nbufs, 4u, &lp, sizeof(lp));
    } else {
        DFlashNormParams np{total_rows, H, 0u, cfg_.rms_norm_eps, 0u, 0u, 0u, 0u};
        const BufferView nbufs[3] = {scratch_h_ctx_.view(), hidden_norm_w_.view(), scratch_h_ctx_.view()};
        s.dispatch_threadgroups(pl_rmsnorm_, total_rows, 1u, 1u, 256u, 1u, 1u, nbufs, 3u, &np, sizeof(np));
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    // 3. Fused 1-dispatch all-5-layers KV INT8 NAX + inline K-Norm + cached RoPE + coalesced V scatter (eliminates 193 MB scratch!)
    if (use_v016_ing) {
        BufferView kvbufs[25];
        kvbufs[0] = scratch_h_ctx_.view();
        kvbufs[1] = ingest_kv_w_.view();
        kvbufs[2] = ingest_kv_sc_.view();
        kvbufs[3] = scratch_kv_ingest_.view();
        for (uint32_t l = 0u; l < 5u; ++l) kvbufs[4u + l] = layers_[l].k_norm.view();
        for (uint32_t b = 0u; b < 16u; ++b) {
            kvbufs[9u + b] = kv_slots_[act_slots[(b < B_act) ? b : 0u]].kv_slab.view();
        }
        const uint32_t n_tiles = cfg_.num_layers * 2u * cfg_.num_kv_heads; // 80
        s.dispatch_threadgroups(pl_v016_kv_fused_all5_t32x128w4_esg_rc_, n_tiles, ceil_div(total_rows, 32u), 1u,
                                128u, 1u, 1u, kvbufs, 25u, &lp, sizeof(lp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        return;
    }

    // Legacy v0.15.0: Layer-pipelined L2-hot K/V INT8 NAX + zero-barrier scatter K-Norm+RoPE+V write (12d total)
    const uint32_t kv2 = 2u * kv_dim;
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        DFlashLinearParams linp{total_rows, kv2, H, 1u, 0u, 0u, l * kv2, 0u};
        const BufferView lbufs[4] = {
            scratch_h_ctx_.view(), ingest_kv_w_.view(), ingest_kv_sc_.view(), scratch_kv_ingest_.view(),
        };
        s.dispatch_threadgroups(pl_v015_linear_nax_int8_t32x64w2_swz_, ceil_div(kv2, 64u), ceil_div(total_rows, 32u), 1u,
                                64u, 1u, 1u, lbufs, 4u, &linp, sizeof(linp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        DFlashV015LargeBatchIngestParams wp = lp;
        wp.num_layers = l;
        BufferView wbufs[18];
        wbufs[0] = scratch_kv_ingest_.view();
        wbufs[1] = layers_[l].k_norm.view();
        for (uint32_t b = 0u; b < 16u; ++b) {
            wbufs[2u + b] = kv_slots_[act_slots[(b < B_act) ? b : 0u]].kv_slab.view();
        }
        s.dispatch_threadgroups(pl_v015_write_kv_1layer_batch_large_, ceil_div(total_rows, 4u), 1u, 1u,
                                128u, 1u, 1u, wbufs, 18u, &wp, sizeof(wp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }
}

void DFlash2Drafter::encode_ingest(MetalCommandStream& s, const DFlashIngestDispatch& p) {
    if (!ready_ || p.num_commit == 0) return;
    if (!ensure_slot_kv(p.slot_idx).ok()) return;
    const SlotKV& sk = kv_slots_[p.slot_idx];
    const uint32_t H = cfg_.hidden_size;
    const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    const char* no_v015_ing_env = std::getenv("DYNAMO_NO_V015_BATCH_INGEST");
    const bool  no_v015_ing     = (no_v015_ing_env != nullptr && no_v015_ing_env[0] != '\0' &&
                                   std::strcmp(no_v015_ing_env, "0") != 0);
    static const bool kV070Legacy   = (std::getenv("DYNAMO_DFLASH_V070_LEGACY") != nullptr);
    static const bool kV080Legacy   = (std::getenv("DYNAMO_DFLASH_V080_LEGACY") != nullptr);
    static const bool kV090Legacy   = (std::getenv("DYNAMO_DFLASH_V090_LEGACY") != nullptr);
    static const bool kNoV090Ing2   = (std::getenv("DYNAMO_DF_V090_NO_INGEST2") != nullptr);

    // v0.15.0: Large single-stream prompt ingest (>64 rows) uses 1-chunk large path (reads fc+KV weights 1x instead of 8x!).
    if (!no_v015_ing && !kV070Legacy && has_v015_large_batch_ingest_ && has_batch_kernels_ &&
        cfg_.num_layers == 5u && cfg_.head_dim == 128u && (H % 128u) == 0u &&
        fc_prec_ == DFlashWeightPrec::INT8 && fc_sc_.view().valid() &&
        has_packed_ingest_kv_ && ingest_kv_is_int8_ && has_int8_m64_ &&
        p.num_commit > 64u) {
        for (uint32_t off = 0u; off < p.num_commit; off += kMaxLargeIngestRows) {
            const uint32_t chunk = std::min<uint32_t>(kMaxLargeIngestRows, p.num_commit - off);
            DFlashBatchedIngestDispatch bdi{};
            for (int i = 0; i < 4; ++i) bdi.tap_bufs[i] = p.tap_bufs[i];
            bdi.num_streams    = 1u;
            bdi.slot_idxs[0]   = p.slot_idx;
            bdi.pos0[0]        = p.pos0 + off;
            bdi.num_commit[0]  = chunk;
            bdi.tap_row_off[0] = off;
            encode_ingest_batch_large(s, bdi);
        }
        return;
    }
    for (uint32_t off = 0u; off < p.num_commit; off += kIngestChunkRows) {
        const uint32_t chunk = std::min(kIngestChunkRows, p.num_commit - off);
        const uint64_t tap_off = static_cast<uint64_t>(off) * H * 2ULL;

        // v0.9.0 3-dispatch ingest (`concat_fc_int8_ss` -> `ingest_kv_norm_proj_all5_nvfp4_h16` -> `write_kv_all5`): 8 -> 3 disp for B=1 (ch<=4)!
        if (!kV090Legacy && !kNoV090Ing2 && !kV080Legacy && !kV070Legacy &&
            has_v090_ingest_ && has_batch_kernels_ && cfg_.num_layers == 5u &&
            fc_prec_ == DFlashWeightPrec::INT8 && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 &&
            chunk >= 1u && chunk <= 4u && (H % 128u) == 0u &&
            fc_sc_.view().valid() && ingest_kv_nvfp4_w_.view().valid()) {
            DFlashConcatFcInt8Params cfp{};
            cfp.M = chunk; cfp.N = H; cfp.H = H; cfp.is_gather = 0u;
            const BufferView fbufs[8] = {
                p.tap_bufs[0].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[1].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[2].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[3].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                fc_w_.view(), fc_sc_.view(), scratch_h_ctx_.view(), scratch_ss_ws_.view(),
            };
            s.dispatch_threadgroups(pl_concat_fc_int8_ss_, ceil_div(H, 32u), ceil_div(chunk, 16u), 1,
                                    128, 1, 1, fbufs, 8, &cfp, sizeof(cfp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const uint32_t N_all = cfg_.num_layers * 2u * kv_dim;
            DFlashIngestKvProjNvfp4Params kp{};
            kp.M = chunk; kp.N = N_all; kp.K = H; kp.kv_dim = kv_dim;
            std::memcpy(&kp.pad[0], &cfg_.rms_norm_eps, sizeof(float));
            for (uint32_t i = 0u; i < 10u; ++i) kp.kv_sc2[i] = ingest_kv_nvfp4_sc2_[i];
            const BufferView kbufs[6] = {
                scratch_h_ctx_.view(), scratch_ss_ws_.view(), hidden_norm_w_.view(),
                ingest_kv_nvfp4_w_.view(), ingest_kv_nvfp4_sc_.view(), scratch_kv_ingest_.view(),
            };
            s.dispatch_threadgroups(pl_ingest_kv_norm_proj_all5_nvfp4_h16_, ceil_div(N_all, 32u), ceil_div(chunk, 16u), 1,
                                    128, 1, 1, kbufs, 6, &kp, sizeof(kp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            DFlashWriteKvAll5Params wp{chunk, p.pos0 + off, cfg_.num_kv_heads, cfg_.head_dim,
                                       kKvRingCap, cfg_.num_layers | 0x80000000u, cfg_.rms_norm_eps, cfg_.rope_theta};
            const BufferView wbufs[7] = {
                scratch_kv_ingest_.view(),
                layers_[0].k_norm.view(), layers_[1].k_norm.view(), layers_[2].k_norm.view(),
                layers_[3].k_norm.view(), layers_[4].k_norm.view(), sk.kv_slab.view(),
            };
            s.dispatch_threadgroups(pl_write_kv_all5_, 2u * cfg_.num_kv_heads, chunk, cfg_.num_layers,
                                    cfg_.head_dim, 1, 1, wbufs, 7, &wp, sizeof(wp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            continue;
        }

        const char* no_v012_ing_env = std::getenv("DYNAMO_NO_V012_DFLASH_OPT");
        const bool  v012_ing_off    = (no_v012_ing_env != nullptr && no_v012_ing_env[0] != '\0' &&
                                       std::strcmp(no_v012_ing_env, "0") != 0);
        if (!v012_ing_off && !kV070Legacy && fc_prec_ == DFlashWeightPrec::INT8 &&
            pl_v012_concat_fc_int8_m64_.valid() && chunk > 64u && (H % 128u) == 0u && fc_sc_.view().valid()) {
            DFlashConcatFcInt8Params cfp{};
            cfp.M = chunk; cfp.N = H; cfp.H = H; cfp.is_gather = 0u;
            const BufferView fbufs[7] = {
                p.tap_bufs[0].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[1].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[2].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[3].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                fc_w_.view(), fc_sc_.view(), scratch_h_ctx_.view(),
            };
            s.dispatch_threadgroups(pl_v012_concat_fc_int8_m64_, ceil_div(H, 128u), ceil_div(chunk, 64u), 1,
                                    128, 1, 1, fbufs, 7, &cfp, sizeof(cfp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (!kV070Legacy && fc_prec_ == DFlashWeightPrec::INT8 && pl_concat_fc_int8_.valid() &&
            chunk <= 64u && (H % 128u) == 0u && fc_sc_.view().valid()) {
            DFlashConcatFcInt8Params cfp{};
            cfp.M = chunk; cfp.N = H; cfp.H = H; cfp.is_gather = 0u;
            const BufferView fbufs[7] = {
                p.tap_bufs[0].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[1].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[2].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[3].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                fc_w_.view(), fc_sc_.view(), scratch_h_ctx_.view(),
            };
            s.dispatch_threadgroups(pl_concat_fc_int8_, ceil_div(H, 32u), ceil_div(chunk, 16u), 1,
                                    128, 1, 1, fbufs, 7, &cfp, sizeof(cfp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (fc_prec_ == DFlashWeightPrec::INT4_G64 && has_int4_g64_nax_ && (H % 64u) == 0u) {
            DFlashLinearParams lp{chunk, H, 4u * H, 1u, 0u, 0u, 0u, H};
            const BufferView fbufs[7] = {
                p.tap_bufs[0].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[1].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[2].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[3].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                fc_w_.view(),
                fc_sc_.view(),
                scratch_h_ctx_.view(),
            };
            s.dispatch_threadgroups(pl_concat_fc_g64_, ceil_div(H, 32u), ceil_div(chunk, 16u), 1,
                                    128, 1, 1, fbufs, 7, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            DFlashConcatParams cp{chunk, H, 0u, 0u};
            const BufferView cbufs[5] = {
                p.tap_bufs[0].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[1].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[2].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                p.tap_bufs[3].slice(tap_off, static_cast<uint64_t>(chunk) * H * 2ULL),
                scratch_taps_cat_.view(),
            };
            s.dispatch_threadgroups(pl_concat_taps_, ceil_div(H / 8u, 64u), chunk, 1, 64, 1, 1, cbufs, 5, &cp, sizeof(cp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            encode_linear(s, scratch_taps_cat_.view(), fc_w_, fc_sc_, BufferView{},
                          scratch_h_ctx_.view(), chunk, H, 4u * H, fc_prec_, false, false, 0u, H);
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        const bool use_v080_ing_nv4 = !kV080Legacy && !kV070Legacy && has_batch_kernels_ && cfg_.num_layers == 5u &&
                                      qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && chunk >= 5u && chunk <= 64u &&
                                      (H % 128u) == 0u && ingest_kv_nvfp4_w_.view().valid() &&
                                      pl_rmsnorm_to_half_.valid() && pl_ingest_kv_proj_nvfp4_all5_h16_.valid();
        DFlashNormParams np{chunk, H, 0u, cfg_.rms_norm_eps, 0u, 0u, 0u, 0u};
        const BufferView nbufs[3] = {scratch_h_ctx_.view(), hidden_norm_w_.view(), scratch_h_ctx_.view()};
        s.dispatch_threadgroups(use_v080_ing_nv4 ? pl_rmsnorm_to_half_ : pl_rmsnorm_,
                                chunk, 1, 1, 256, 1, 1, nbufs, 3, &np, sizeof(np));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        static const bool kFusedIngestNv4 = (std::getenv("DYNAMO_DFLASH_FUSED_INGEST") != nullptr);
        if (use_v080_ing_nv4) {
            const uint32_t N_all = cfg_.num_layers * 2u * kv_dim;
            DFlashIngestKvProjNvfp4Params kp{};
            kp.M = chunk; kp.N = N_all; kp.K = H; kp.kv_dim = kv_dim;
            for (uint32_t i = 0u; i < 10u; ++i) kp.kv_sc2[i] = ingest_kv_nvfp4_sc2_[i];
            const BufferView kbufs[4] = {
                scratch_h_ctx_.view(), ingest_kv_nvfp4_w_.view(), ingest_kv_nvfp4_sc_.view(), scratch_kv_ingest_.view(),
            };
            s.dispatch_threadgroups(pl_ingest_kv_proj_nvfp4_all5_h16_, ceil_div(N_all, 32u), ceil_div(chunk, 16u), 1,
                                    128, 1, 1, kbufs, 4, &kp, sizeof(kp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            DFlashWriteKvAll5Params wp{chunk, p.pos0 + off, cfg_.num_kv_heads, cfg_.head_dim,
                                       kKvRingCap, cfg_.num_layers | 0x80000000u, cfg_.rms_norm_eps, cfg_.rope_theta};
            const BufferView wbufs[7] = {
                scratch_kv_ingest_.view(),
                layers_[0].k_norm.view(), layers_[1].k_norm.view(), layers_[2].k_norm.view(),
                layers_[3].k_norm.view(), layers_[4].k_norm.view(), sk.kv_slab.view(),
            };
            s.dispatch_threadgroups(pl_write_kv_all5_, 2u * cfg_.num_kv_heads, chunk, cfg_.num_layers,
                                    cfg_.head_dim, 1, 1, wbufs, 7, &wp, sizeof(wp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (kFusedIngestNv4 && !kV070Legacy && has_batch_kernels_ && cfg_.num_layers == 5u &&
            qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && chunk < 16u &&
            pl_ingest_kv_all5_nvfp4_.valid() && ingest_kv_nvfp4_w_.view().valid()) {
            DFlashIngestKvAll5Nvfp4Params ip{};
            ip.chunk = chunk; ip.H = H; ip.num_kv_heads = cfg_.num_kv_heads; ip.head_dim = cfg_.head_dim;
            ip.ring_cap = kKvRingCap; ip.num_layers = cfg_.num_layers;
            ip.eps = cfg_.rms_norm_eps; ip.rope_theta = cfg_.rope_theta;
            for (uint32_t i = 0u; i < 10u; ++i) ip.kv_sc2[i] = ingest_kv_nvfp4_sc2_[i];
            for (uint32_t m = 0u; m < chunk; ++m) { ip.slot_idx[m] = 0u; ip.pos[m] = p.pos0 + off + m; }
            BufferView ibufs[24];
            ibufs[0] = scratch_h_ctx_.view();
            ibufs[1] = ingest_kv_nvfp4_w_.view();
            ibufs[2] = ingest_kv_nvfp4_sc_.view();
            for (uint32_t l = 0u; l < 5u; ++l) ibufs[3u + l] = layers_[l].k_norm.view();
            for (uint32_t b = 0u; b < 16u; ++b) ibufs[8u + b] = sk.kv_slab.view();
            s.dispatch_threadgroups(pl_ingest_kv_all5_nvfp4_, 2u * cfg_.num_kv_heads, ceil_div(chunk, 16u), cfg_.num_layers,
                                    128, 1, 1, ibufs, 24, &ip, sizeof(ip));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (has_batch_kernels_ && cfg_.num_layers == 5u) {
            const bool use_packed_kv = has_packed_ingest_kv_ && (!ingest_kv_is_int8_ || chunk >= 16u);
            if (use_packed_kv) {
                const DFlashWeightPrec kv_prec = ingest_kv_is_int8_ ? DFlashWeightPrec::INT8 : qkvo_prec_;
                encode_linear(s, scratch_h_ctx_.view(), ingest_kv_w_, ingest_kv_sc_, BufferView{},
                              scratch_kv_ingest_.view(), chunk, cfg_.num_layers * 2u * kv_dim, H,
                              kv_prec, false, false, 0u, cfg_.num_layers * 2u * kv_dim);
            } else {
                const uint64_t layer_kv_bytes = static_cast<uint64_t>(chunk) * (2u * kv_dim) * 2ULL;
                for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
                    const LayerWeights& lw = layers_[l];
                    const float kv_sc2[3] = {lw.qkv_sc2[1], lw.qkv_sc2[2], 1.0f};
                    encode_linear(s, scratch_h_ctx_.view(), lw.qkv_w, lw.qkv_sc, BufferView{},
                                  scratch_kv_ingest_.view().slice(l * layer_kv_bytes, layer_kv_bytes),
                                  chunk, 2u * kv_dim, H, qkvo_prec_, false, false, q_dim, q_dim + 2u * kv_dim,
                                  kv_sc2, kv_dim, 2u * kv_dim);
                }
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const uint32_t nl_flags = use_packed_kv ? (cfg_.num_layers | 0x80000000u) : cfg_.num_layers;
            DFlashWriteKvAll5Params wp{chunk, p.pos0 + off, cfg_.num_kv_heads, cfg_.head_dim,
                                       kKvRingCap, nl_flags, cfg_.rms_norm_eps, cfg_.rope_theta};
            const BufferView wbufs[7] = {
                scratch_kv_ingest_.view(),
                layers_[0].k_norm.view(),
                layers_[1].k_norm.view(),
                layers_[2].k_norm.view(),
                layers_[3].k_norm.view(),
                layers_[4].k_norm.view(),
                sk.kv_slab.view(),
            };
            s.dispatch_threadgroups(pl_write_kv_all5_, 2u * cfg_.num_kv_heads, chunk, cfg_.num_layers,
                                    cfg_.head_dim, 1, 1, wbufs, 7, &wp, sizeof(wp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& lw = layers_[l];
                const float kv_sc2[3] = {lw.qkv_sc2[1], lw.qkv_sc2[2], 1.0f};
                encode_linear(s, scratch_h_ctx_.view(), lw.qkv_w, lw.qkv_sc, BufferView{},
                              scratch_kv_ingest_.view(), chunk, 2u * kv_dim, H, qkvo_prec_,
                              false, false, q_dim, q_dim + 2u * kv_dim, kv_sc2, kv_dim, 2u * kv_dim);
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                DFlashQkRopeParams rp{};
                rp.M            = chunk;
                rp.pos0         = p.pos0 + off;
                rp.num_q_heads  = cfg_.num_q_heads;
                rp.num_kv_heads = cfg_.num_kv_heads;
                rp.head_dim     = cfg_.head_dim;
                rp.ring_cap     = kKvRingCap;
                rp.has_q        = 0u;
                rp.eps          = cfg_.rms_norm_eps;
                rp.rope_theta   = cfg_.rope_theta;

                const BufferView rbufs[6] = {
                    scratch_kv_ingest_.view(), lw.q_norm.view(), lw.k_norm.view(),
                    scratch_q_rot_.view(), sk.k[l], sk.v[l],
                };
                s.dispatch_threadgroups(pl_qk_rope_ring_, 2u * cfg_.num_kv_heads, chunk, 1,
                                        cfg_.head_dim, 1, 1, rbufs, 6, &rp, sizeof(rp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        }
    }
}

void DFlash2Drafter::encode_ingest_batch(MetalCommandStream& s, const DFlashBatchedIngestDispatch& p) {
    if (!ready_ || p.num_streams == 0u) return;
    const uint32_t B = std::min<uint32_t>(p.num_streams, 16u);
    uint32_t total_rows = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        total_rows += p.num_commit[b];
    }
    if (total_rows == 0u) return;

    const char* no_v015_ing_env = std::getenv("DYNAMO_NO_V015_BATCH_INGEST");
    const bool  no_v015_ing     = (no_v015_ing_env != nullptr && no_v015_ing_env[0] != '\0' &&
                                   std::strcmp(no_v015_ing_env, "0") != 0);
    const uint32_t H_chk = cfg_.hidden_size;
    if (!no_v015_ing && has_v015_large_batch_ingest_ && has_batch_kernels_ &&
        cfg_.num_layers == 5u && cfg_.head_dim == 128u && (H_chk % 128u) == 0u &&
        fc_prec_ == DFlashWeightPrec::INT8 && fc_sc_.view().valid() &&
        has_packed_ingest_kv_ && ingest_kv_is_int8_ && has_int8_m64_ &&
        total_rows > 64u && total_rows <= kMaxLargeIngestRows) {
        encode_ingest_batch_large(s, p);
        return;
    }

    if (!has_batch_ingest_ || !has_batch_kernels_ || cfg_.num_layers != 5u || total_rows > 64u) {
        const uint32_t H = cfg_.hidden_size;
        for (uint32_t b = 0u; b < B; ++b) {
            if (p.num_commit[b] == 0u) continue;
            DFlashIngestDispatch dfi{};
            const uint64_t off_bytes = static_cast<uint64_t>(p.tap_row_off[b]) * H * 2ULL;
            for (int i = 0; i < 4; ++i) {
                dfi.tap_bufs[i] = (p.tap_row_off[b] > 0u && off_bytes < p.tap_bufs[i].size)
                    ? p.tap_bufs[i].slice(off_bytes, p.tap_bufs[i].size - off_bytes)
                    : p.tap_bufs[i];
            }
            dfi.slot_idx   = p.slot_idxs[b];
            dfi.pos0       = p.pos0[b];
            dfi.num_commit = p.num_commit[b];
            encode_ingest(s, dfi);
        }
        return;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        if (!ensure_slot_kv(p.slot_idxs[b]).ok()) return;
    }

    const uint32_t H      = cfg_.hidden_size;
    const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    DFlashConcatGatherParams gp{};
    gp.num_rows    = total_rows;
    gp.hidden_size = H;

    DFlashWriteKvAll5BatchParams wp{};
    wp.chunk        = total_rows;
    wp.num_kv_heads = cfg_.num_kv_heads;
    wp.head_dim     = cfg_.head_dim;
    wp.ring_cap     = kKvRingCap;
    wp.eps          = cfg_.rms_norm_eps;
    wp.rope_theta   = cfg_.rope_theta;

    uint32_t m = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t j = 0u; j < p.num_commit[b]; ++j) {
            gp.src_row[m]  = p.tap_row_off[b] + j;
            wp.slot_idx[m] = b;
            wp.pos[m]      = p.pos0[b] + j;
            ++m;
        }
    }

    static const bool kV070Legacy  = (std::getenv("DYNAMO_DFLASH_V070_LEGACY") != nullptr);
    static const bool kV080LegacyB = (std::getenv("DYNAMO_DFLASH_V080_LEGACY") != nullptr);
    static const bool kV090LegacyB = (std::getenv("DYNAMO_DFLASH_V090_LEGACY") != nullptr);
    static const bool kNoV090Ing2B = (std::getenv("DYNAMO_DF_V090_NO_INGEST2") != nullptr);

    // v0.9.0 3-dispatch batched ingest (`concat_fc_int8_ss` -> `ingest_kv_norm_proj_all5_nvfp4_h16` -> `write_kv_all5_batch`): 8 -> 3 disp for total_rows<=4!
    if (!kV090LegacyB && !kNoV090Ing2B && !kV080LegacyB && !kV070Legacy &&
        has_v090_ingest_ && fc_prec_ == DFlashWeightPrec::INT8 &&
        qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && total_rows >= 1u && total_rows <= 4u &&
        (H % 128u) == 0u && fc_sc_.view().valid() && ingest_kv_nvfp4_w_.view().valid()) {
        DFlashConcatFcInt8Params cfp{};
        cfp.M = total_rows; cfp.N = H; cfp.H = H; cfp.is_gather = 1u;
        for (uint32_t r = 0u; r < total_rows; ++r) cfp.src_row[r] = gp.src_row[r];
        const BufferView fbufs[8] = {
            p.tap_bufs[0], p.tap_bufs[1], p.tap_bufs[2], p.tap_bufs[3],
            fc_w_.view(), fc_sc_.view(), scratch_h_ctx_.view(), scratch_ss_ws_.view(),
        };
        s.dispatch_threadgroups(pl_concat_fc_int8_ss_, ceil_div(H, 32u), ceil_div(total_rows, 16u), 1,
                                128, 1, 1, fbufs, 8, &cfp, sizeof(cfp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        const uint32_t N_all = cfg_.num_layers * 2u * kv_dim;
        DFlashIngestKvProjNvfp4Params kp{};
        kp.M = total_rows; kp.N = N_all; kp.K = H; kp.kv_dim = kv_dim;
        std::memcpy(&kp.pad[0], &cfg_.rms_norm_eps, sizeof(float));
        for (uint32_t i = 0u; i < 10u; ++i) kp.kv_sc2[i] = ingest_kv_nvfp4_sc2_[i];
        const BufferView kbufs[6] = {
            scratch_h_ctx_.view(), scratch_ss_ws_.view(), hidden_norm_w_.view(),
            ingest_kv_nvfp4_w_.view(), ingest_kv_nvfp4_sc_.view(), scratch_kv_ingest_.view(),
        };
        s.dispatch_threadgroups(pl_ingest_kv_norm_proj_all5_nvfp4_h16_, ceil_div(N_all, 32u), ceil_div(total_rows, 16u), 1,
                                128, 1, 1, kbufs, 6, &kp, sizeof(kp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        wp.num_layers = cfg_.num_layers | 0x80000000u;
        BufferView wbufs[22];
        wbufs[0] = scratch_kv_ingest_.view();
        wbufs[1] = layers_[0].k_norm.view();
        wbufs[2] = layers_[1].k_norm.view();
        wbufs[3] = layers_[2].k_norm.view();
        wbufs[4] = layers_[3].k_norm.view();
        wbufs[5] = layers_[4].k_norm.view();
        for (uint32_t b = 0u; b < 16u; ++b) {
            wbufs[6u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
        }
        s.dispatch_threadgroups(pl_write_kv_all5_batch_, 2u * cfg_.num_kv_heads, total_rows, cfg_.num_layers,
                                cfg_.head_dim, 1, 1, wbufs, 22, &wp, sizeof(wp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        return;
    }

    if (!kV070Legacy && fc_prec_ == DFlashWeightPrec::INT8 && pl_concat_fc_int8_.valid() &&
        total_rows <= 64u && (H % 128u) == 0u && fc_sc_.view().valid()) {
        DFlashConcatFcInt8Params cfp{};
        cfp.M = total_rows; cfp.N = H; cfp.H = H; cfp.is_gather = 1u;
        for (uint32_t r = 0u; r < total_rows; ++r) cfp.src_row[r] = gp.src_row[r];
        const BufferView fbufs[7] = {
            p.tap_bufs[0], p.tap_bufs[1], p.tap_bufs[2], p.tap_bufs[3],
            fc_w_.view(), fc_sc_.view(), scratch_h_ctx_.view(),
        };
        s.dispatch_threadgroups(pl_concat_fc_int8_, ceil_div(H, 32u), ceil_div(total_rows, 16u), 1,
                                128, 1, 1, fbufs, 7, &cfp, sizeof(cfp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    } else {
        const BufferView cbufs[5] = {
            p.tap_bufs[0], p.tap_bufs[1], p.tap_bufs[2], p.tap_bufs[3], scratch_taps_cat_.view(),
        };
        s.dispatch_threadgroups(pl_concat_taps_gather_, ceil_div(H / 8u, 64u), total_rows, 1,
                                64, 1, 1, cbufs, 5, &gp, sizeof(gp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        encode_linear(s, scratch_taps_cat_.view(), fc_w_, fc_sc_, BufferView{},
                      scratch_h_ctx_.view(), total_rows, H, 4u * H, fc_prec_, false, false, 0u, H);
        s.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    const bool use_v080_ing_nv4_b = !kV080LegacyB && !kV070Legacy && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 &&
                                    total_rows >= 5u && total_rows <= 64u && (H % 128u) == 0u && ingest_kv_nvfp4_w_.view().valid() &&
                                    pl_rmsnorm_to_half_.valid() && pl_ingest_kv_proj_nvfp4_all5_h16_.valid();
    DFlashNormParams np{total_rows, H, 0u, cfg_.rms_norm_eps, 0u, 0u, 0u, 0u};
    const BufferView nbufs[3] = {scratch_h_ctx_.view(), hidden_norm_w_.view(), scratch_h_ctx_.view()};
    s.dispatch_threadgroups(use_v080_ing_nv4_b ? pl_rmsnorm_to_half_ : pl_rmsnorm_,
                            total_rows, 1, 1, 256, 1, 1, nbufs, 3, &np, sizeof(np));
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    static const bool kFusedIngestNv4B = (std::getenv("DYNAMO_DFLASH_FUSED_INGEST") != nullptr);
    if (use_v080_ing_nv4_b) {
        const uint32_t N_all = cfg_.num_layers * 2u * kv_dim;
        DFlashIngestKvProjNvfp4Params kp{};
        kp.M = total_rows; kp.N = N_all; kp.K = H; kp.kv_dim = kv_dim;
        for (uint32_t i = 0u; i < 10u; ++i) kp.kv_sc2[i] = ingest_kv_nvfp4_sc2_[i];
        const BufferView kbufs[4] = {
            scratch_h_ctx_.view(), ingest_kv_nvfp4_w_.view(), ingest_kv_nvfp4_sc_.view(), scratch_kv_ingest_.view(),
        };
        s.dispatch_threadgroups(pl_ingest_kv_proj_nvfp4_all5_h16_, ceil_div(N_all, 32u), ceil_div(total_rows, 16u), 1,
                                128, 1, 1, kbufs, 4, &kp, sizeof(kp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);

        wp.num_layers = cfg_.num_layers | 0x80000000u;
        BufferView wbufs[22];
        wbufs[0] = scratch_kv_ingest_.view();
        wbufs[1] = layers_[0].k_norm.view();
        wbufs[2] = layers_[1].k_norm.view();
        wbufs[3] = layers_[2].k_norm.view();
        wbufs[4] = layers_[3].k_norm.view();
        wbufs[5] = layers_[4].k_norm.view();
        for (uint32_t b = 0u; b < 16u; ++b) {
            wbufs[6u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
        }
        s.dispatch_threadgroups(pl_write_kv_all5_batch_, 2u * cfg_.num_kv_heads, total_rows, cfg_.num_layers,
                                cfg_.head_dim, 1, 1, wbufs, 22, &wp, sizeof(wp));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        return;
    } else if (kFusedIngestNv4B && !kV070Legacy && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && total_rows < 16u &&
        pl_ingest_kv_all5_nvfp4_.valid() && ingest_kv_nvfp4_w_.view().valid()) {
        DFlashIngestKvAll5Nvfp4Params ip{};
        ip.chunk = total_rows; ip.H = H; ip.num_kv_heads = cfg_.num_kv_heads; ip.head_dim = cfg_.head_dim;
        ip.ring_cap = kKvRingCap; ip.num_layers = cfg_.num_layers;
        ip.eps = cfg_.rms_norm_eps; ip.rope_theta = cfg_.rope_theta;
        for (uint32_t i = 0u; i < 10u; ++i) ip.kv_sc2[i] = ingest_kv_nvfp4_sc2_[i];
        for (uint32_t r = 0u; r < total_rows; ++r) { ip.slot_idx[r] = wp.slot_idx[r]; ip.pos[r] = wp.pos[r]; }
        BufferView ibufs[24];
        ibufs[0] = scratch_h_ctx_.view();
        ibufs[1] = ingest_kv_nvfp4_w_.view();
        ibufs[2] = ingest_kv_nvfp4_sc_.view();
        for (uint32_t l = 0u; l < 5u; ++l) ibufs[3u + l] = layers_[l].k_norm.view();
        for (uint32_t b = 0u; b < 16u; ++b) ibufs[8u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
        s.dispatch_threadgroups(pl_ingest_kv_all5_nvfp4_, 2u * cfg_.num_kv_heads, ceil_div(total_rows, 16u), cfg_.num_layers,
                                128, 1, 1, ibufs, 24, &ip, sizeof(ip));
        s.stage_barrier(StageBarrier::DispatchToDispatch);
        return;
    }

    const bool use_packed_kv = has_packed_ingest_kv_ && (!ingest_kv_is_int8_ || total_rows >= 16u);
    if (use_packed_kv) {
        const DFlashWeightPrec kv_prec = ingest_kv_is_int8_ ? DFlashWeightPrec::INT8 : qkvo_prec_;
        encode_linear(s, scratch_h_ctx_.view(), ingest_kv_w_, ingest_kv_sc_, BufferView{},
                      scratch_kv_ingest_.view(), total_rows, cfg_.num_layers * 2u * kv_dim, H,
                      kv_prec, false, false, 0u, cfg_.num_layers * 2u * kv_dim);
    } else {
        const uint64_t layer_kv_bytes = static_cast<uint64_t>(total_rows) * (2u * kv_dim) * 2ULL;
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const LayerWeights& lw = layers_[l];
            const float kv_sc2[3] = {lw.qkv_sc2[1], lw.qkv_sc2[2], 1.0f};
            encode_linear(s, scratch_h_ctx_.view(), lw.qkv_w, lw.qkv_sc, BufferView{},
                          scratch_kv_ingest_.view().slice(l * layer_kv_bytes, layer_kv_bytes),
                          total_rows, 2u * kv_dim, H, qkvo_prec_, false, false, q_dim, q_dim + 2u * kv_dim,
                          kv_sc2, kv_dim, 2u * kv_dim);
        }
    }
    s.stage_barrier(StageBarrier::DispatchToDispatch);

    wp.num_layers = use_packed_kv ? (cfg_.num_layers | 0x80000000u) : cfg_.num_layers;
    BufferView wbufs[22];
    wbufs[0] = scratch_kv_ingest_.view();
    wbufs[1] = layers_[0].k_norm.view();
    wbufs[2] = layers_[1].k_norm.view();
    wbufs[3] = layers_[2].k_norm.view();
    wbufs[4] = layers_[3].k_norm.view();
    wbufs[5] = layers_[4].k_norm.view();
    for (uint32_t b = 0u; b < 16u; ++b) {
        wbufs[6u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
    }
    s.dispatch_threadgroups(pl_write_kv_all5_batch_, 2u * cfg_.num_kv_heads, total_rows, cfg_.num_layers,
                            cfg_.head_dim, 1, 1, wbufs, 22, &wp, sizeof(wp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);
}

void DFlash2Drafter::encode_unembed_head(MetalCommandStream& s,
                                         const BufferView& h_rows,
                                         const QuantWeightView& w_head,
                                         uint32_t M_rows) {
    if (int4_head_mode_ != 0u && has_int4_head()) {
        const uint32_t N = (int4_head_rows_ > 0u) ? int4_head_rows_ : cfg_.vocab_size_real;
        const uint32_t K = cfg_.hidden_size;
        DFlashLinearParams lp{M_rows, N, K, 1u, 0u, 0u, 0u, (int4_head_mode_ == 1u) ? N : 0u};
        if ((int4_head_mode_ == 4u || int4_head_mode_ == 5u) && pl_head_uint2_g128_h_.valid()) {
            const BufferView bufs[4] = {h_rows, int4_head_w_.view(), int4_head_sc_.view(), scratch_base_logits_.view()};
            static const bool kUi2_2x2 = (std::getenv("DYNAMO_DFLASH_UI2_2X2") != nullptr);
            if (kUi2_2x2 && pl_head_uint2_bn64_k128_2x2_.valid()) {
                s.dispatch_threadgroups(pl_head_uint2_bn64_k128_2x2_, ceil_div(N, 64u), ceil_div(M_rows, 16u), 1,
                                        128, 1, 1, bufs, 4, &lp, sizeof(lp));
            } else if (pl_head_uint2_bn64_k128_.valid()) {
                s.dispatch_threadgroups(pl_head_uint2_bn64_k128_, ceil_div(N, 64u), ceil_div(M_rows, 16u), 1,
                                        128, 1, 1, bufs, 4, &lp, sizeof(lp));
            } else {
                s.dispatch_threadgroups(pl_head_uint2_g128_h_, ceil_div(N, 32u), ceil_div(M_rows, 16u), 1,
                                        128, 1, 1, bufs, 4, &lp, sizeof(lp));
            }
            return;
        }
        if (int4_head_mode_ == 6u && pl_head_int4_g256_h_.valid()) {
            const BufferView bufs[4] = {h_rows, int4_head_w_.view(), int4_head_sc_.view(), scratch_base_logits_.view()};
            s.dispatch_threadgroups(pl_head_int4_g256_h_, ceil_div(N, 64u), ceil_div(M_rows, 16u), 1,
                                    128, 1, 1, bufs, 4, &lp, sizeof(lp));
            return;
        }
        if (int4_head_mode_ == 2u && pl_head_int4_g128_h_.valid()) {
            const BufferView bufs[4] = {h_rows, int4_head_w_.view(), int4_head_sc_.view(), scratch_base_logits_.view()};
            static const bool kUse2x64 = (std::getenv("DYNAMO_DFLASH_HEAD_2X64") != nullptr);
            if (kUse2x64 && pl_head_int4_g128_2x64_.valid()) {
                s.dispatch_threadgroups(pl_head_int4_g128_2x64_, ceil_div(N, 128u), ceil_div(M_rows, 16u), 1,
                                        128, 1, 1, bufs, 4, &lp, sizeof(lp));
            } else {
                s.dispatch_threadgroups(pl_head_int4_g128_h_, ceil_div(N, 64u), ceil_div(M_rows, 16u), 1,
                                        128, 1, 1, bufs, 4, &lp, sizeof(lp));
            }
            return;
        }
        if (int4_head_mode_ == 3u && has_int4_nax_) {
            const BufferView bufs[5] = {h_rows, int4_head_w_.view(), int4_head_sc_.view(), h_rows, scratch_base_logits_.view()};
            s.dispatch_threadgroups(pl_lin_int4_, ceil_div(N, 32u), ceil_div(M_rows, 16u), 1,
                                    128, 1, 1, bufs, 5, &lp, sizeof(lp));
            return;
        }
        if (int4_head_mode_ == 1u && has_int4_g64_nax_) {
            const BufferView bufs[5] = {h_rows, int4_head_w_.view(), int4_head_sc_.view(), h_rows, scratch_base_logits_.view()};
            s.dispatch_threadgroups(pl_lin_int4_g64_, ceil_div(N, 32u), ceil_div(M_rows, 16u), 1,
                                    128, 1, 1, bufs, 5, &lp, sizeof(lp));
            return;
        }
    }
    if ((w_head.quant_kind == QuantKind::FP8_PerRow || w_head.quant_kind == QuantKind::FP8_HeadScreen) &&
        has_fp8_nax_) {
        DSparkUnembedFp8Params up{};
        up.M            = M_rows;
        up.N            = w_head.rows;
        up.K            = w_head.cols;
        up.out_f32      = 0u; // BF16 base logits
        up.scale_stride = w_head.scales.valid()
                              ? ((w_head.scales.size >= static_cast<uint64_t>(up.N) * sizeof(float)) ? 1u : 0u)
                              : 2u;
        up.scalar_scale = 1.0f;
        const BufferView bufs[4] = {
            h_rows, w_head.data, w_head.scales, scratch_base_logits_.view(),
        };
        static const bool kNoMultiMHead = (std::getenv("DYNAMO_DFLASH_NO_MULTIM") != nullptr);
        static const bool kV070Legacy   = (std::getenv("DYNAMO_DFLASH_V070_LEGACY") != nullptr);
        static const bool kV080LegacyH  = (std::getenv("DYNAMO_DFLASH_V080_LEGACY") != nullptr);
        if (!kV070Legacy && has_fp8_nax_direct_ && h_final_half_ready_ && (!kV080LegacyH || up.M > 24u) &&
            (up.K % 128u) == 0u &&
            scratch_h_final_half_.view().valid() && scratch_h_final_scales_.view().valid() &&
            h_rows.buffer == scratch_h_final_.view().buffer) {
            const BufferView dbufs[5] = {
                scratch_h_final_half_.view(), scratch_h_final_scales_.view(),
                w_head.data, w_head.scales, scratch_base_logits_.view(),
            };
            const char* no_v013_h = std::getenv("DYNAMO_NO_V013_DFLASH_FUSE");
            const bool v013_h_on  = has_v013_df_fuse_ &&
                                    !(no_v013_h != nullptr && no_v013_h[0] != '\0' && std::strcmp(no_v013_h, "0") != 0);
            const char* no_v014_h = std::getenv("DYNAMO_NO_V014_DFLASH_OPT");
            const bool v014_h_on  = v013_h_on && has_v014_df_opt_ &&
                                    !(no_v014_h != nullptr && no_v014_h[0] != '\0' && std::strcmp(no_v014_h, "0") != 0);
            const char* no_v015_h = std::getenv("DYNAMO_NO_V015_DFLASH_OPT");
            const bool v015_h_on  = v014_h_on && has_v015_df_opt_ &&
                                    !(no_v015_h != nullptr && no_v015_h[0] != '\0' && std::strcmp(no_v015_h, "0") != 0);
            const char* no_v016_h = std::getenv("DYNAMO_NO_V016_DFLASH_OPT");
            const bool v016_h_on  = v015_h_on && has_v016_df_opt_ &&
                                    !(no_v016_h != nullptr && no_v016_h[0] != '\0' && std::strcmp(no_v016_h, "0") != 0);
            const char* no_v017_h = std::getenv("DYNAMO_NO_V017_DFLASH_OPT");
            const bool v017_h_ok  = v016_h_on && has_v017_df_opt_ &&
                                    !(no_v017_h != nullptr && no_v017_h[0] != '\0' && std::strcmp(no_v017_h, "0") != 0);
            if (v017_h_ok && up.M <= 8u && (up.K % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v017_unembed_fp8_simt_m8_1r_u4_, ceil_div(up.N, 16u), 1u, 1,
                                        128, 1, 1, dbufs, 5, &up, sizeof(up));
            } else if (v016_h_on && up.M <= 8u && (up.K % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v016_unembed_fp8_simt_m8_1r_u4_, ceil_div(up.N, 16u), 1u, 1,
                                        128, 1, 1, dbufs, 5, &up, sizeof(up));
            } else if (v014_h_on && up.M <= 8u && (up.K % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v014_unembed_fp8_simt_m8_p1_, ceil_div(up.N, 16u), 1u, 1,
                                        128, 1, 1, dbufs, 5, &up, sizeof(up));
            } else if (has_v017_batch_spec_ && v014_h_on && up.M > 64u && up.M <= kMaxBlockRows) {
                s.dispatch_threadgroups(pl_v017_unembed_fp8_nax_direct_m96_6sg_, ceil_div(up.N, 64u), 1u, 1,
                                        192, 1, 1, dbufs, 5, &up, sizeof(up));
            } else if (v014_h_on && up.M > 32u && up.M <= kMaxBlockRows) {
                s.dispatch_threadgroups(pl_v014_unembed_fp8_nax_direct_m64_static_, ceil_div(up.N, 64u), ceil_div(up.M, 64u), 1,
                                        128, 1, 1, dbufs, 5, &up, sizeof(up));
            } else {
                const MetalPipeline& pl_d = (up.M <= 16u)
                    ? ((v013_h_on && pl_unembed_fp8_nax_direct_m16_sg4_.valid())
                           ? pl_unembed_fp8_nax_direct_m16_sg4_ : pl_unembed_fp8_nax_direct_m16_)
                    : ((up.M <= 32u) ? pl_unembed_fp8_nax_direct_m32_ : pl_unembed_fp8_nax_direct_m64_);
                const uint32_t bm_d = (up.M <= 16u) ? 16u : ((up.M <= 32u) ? 32u : 64u);
                s.dispatch_threadgroups(pl_d, ceil_div(up.N, 64u), ceil_div(up.M, bm_d), 1,
                                        128, 1, 1, dbufs, 5, &up, sizeof(up));
            }
        } else if ((up.K % 128u) == 0u) {
            // M5 Max ABBA: m48/m64 beats BM=16 at M>32 (reads 75.5 MB FP8 head once); BM=16 wins at M<=32.
            if (!kNoMultiMHead && up.M > 48u && pl_unembed_fp8_nax_m64_.valid()) {
                s.dispatch_threadgroups(pl_unembed_fp8_nax_m64_, ceil_div(up.N, 32u), ceil_div(up.M, 64u), 1,
                                        128, 1, 1, bufs, 4, &up, sizeof(up));
            } else if (!kNoMultiMHead && up.M > 32u && pl_unembed_fp8_nax_m48_.valid()) {
                s.dispatch_threadgroups(pl_unembed_fp8_nax_m48_, ceil_div(up.N, 32u), ceil_div(up.M, 48u), 1,
                                        128, 1, 1, bufs, 4, &up, sizeof(up));
            } else {
                s.dispatch_threadgroups(pl_unembed_fp8_nax_, ceil_div(up.N, 32u), ceil_div(up.M, 16u), 1,
                                        128, 1, 1, bufs, 4, &up, sizeof(up));
            }
        } else {
            s.dispatch_threadgroups(pl_unembed_fp8_simt_, ceil_div(up.N, 16u), ceil_div(up.M, 8u), 1,
                                    128, 1, 1, bufs, 4, &up, sizeof(up));
        }
        return;
    }

    if ((w_head.quant_kind == QuantKind::NVFP4_G16 || w_head.quant_kind == QuantKind::NVFP4_AWQ_GPTQ) &&
        (has_nvfp4_simt_ || has_nvfp4_nax_)) {
        DSparkGemvParams gp{};
        gp.M            = M_rows;
        gp.N            = w_head.rows;
        gp.K            = w_head.cols;
        gp.out_f32      = 0u;
        gp.add_residual = 0u;
        gp.amax_stride  = (w_head.amax.size >= static_cast<uint64_t>(gp.N) * sizeof(float)) ? 1u : 0u;
        gp.outer_denom  = (w_head.outer_denom > 0.0f) ? w_head.outer_denom : kNvfp4OuterDenom;
        const BufferView bufs[6] = {
            h_rows, w_head.data, w_head.scales, w_head.amax,
            BufferView{}, scratch_base_logits_.view(),
        };
        if (has_nvfp4_nax_ && (gp.K % 128u) == 0u) {
            s.dispatch_threadgroups(pl_unembed_nvfp4_nax_,
                                    ceil_div(gp.N, 32u), ceil_div(gp.M, 16u), 1,
                                    128, 1, 1, bufs, 6, &gp, sizeof(gp));
        } else if (M_rows == 7u) {
            s.dispatch_threadgroups(pl_unembed_nvfp4_simt_p2_m7_,
                                    ceil_div(gp.N, 32u), 1, 1,
                                    128, 1, 1, bufs, 6, &gp, sizeof(gp));
        } else {
            s.dispatch_threadgroups((M_rows <= 8u) ? pl_unembed_nvfp4_simt_m8_ : pl_unembed_nvfp4_simt_m16_,
                                    ceil_div(gp.N, 16u), 1, 1,
                                    128, 1, 1, bufs, 6, &gp, sizeof(gp));
        }
        return;
    }

    if (w_head.quant_kind == QuantKind::P12_Lossless && has_p12_) {
        DSparkGemvParams gp{};
        gp.M            = M_rows;
        gp.N            = w_head.rows;
        gp.K            = w_head.cols;
        gp.out_f32      = 0u; // BF16 base logits
        gp.add_residual = 0u;
        gp.amax_stride  = 0u;
        gp.outer_denom  = 0.0f;
        const BufferView bufs[5] = {
            h_rows, w_head.data, w_head.scales, h_rows, scratch_base_logits_.view(),
        };
        s.dispatch_threadgroups(pl_gemv_p12_, ceil_div(gp.N, 4u), ceil_div(gp.M, 8u), 1,
                                128, 1, 1, bufs, 5, &gp, sizeof(gp));
        return;
    }

    if (w_head.quant_kind == QuantKind::None && w_head.data.valid()) {
        DFlashLinearParams lp{M_rows, w_head.rows, w_head.cols, 0u, 0u, 0u, 0u, 0u};
        const BufferView bufs[5] = {
            h_rows, w_head.data, scratch_base_logits_.view(), h_rows, scratch_base_logits_.view(),
        };
        s.dispatch_threadgroups(pl_lin_bf16_, ceil_div(w_head.rows, 32u), ceil_div(M_rows, 16u), 1,
                                128, 1, 1, bufs, 5, &lp, sizeof(lp));
    }
}

void DFlash2Drafter::encode_draft(MetalCommandStream& s, const DFlashDraftDispatch& p) {
    if (!ready_ || p.max_k == 0) return;
    DFlashBatchedDraftDispatch bp{};
    bp.anchor_embeds   = p.anchor_embed;
    bp.mask_embed      = p.mask_embed;
    bp.draft_unembed   = p.draft_unembed;
    bp.out_draft_ids   = p.out_draft_ids;
    bp.out_draft_probs = p.out_draft_probs;
    bp.out_draft_k     = p.out_draft_k;
    bp.B               = 1u;
    bp.max_k           = std::min<uint32_t>(p.max_k, kMaxBlockRows - 1u);
    bp.slot_idxs[0]    = p.slot_idx;
    bp.anchor_pos[0]   = p.anchor_pos;
    bp.anchor_tok[0]   = p.anchor_tok;
    bp.temperature     = p.temperature;
    bp.rng_seed        = p.rng_seed;
    bp.ignore_eos_mask = p.ignore_eos ? 1u : 0u;
    encode_draft_batched_impl(s, bp, nullptr);
}

void DFlash2Drafter::encode_draft_tree(MetalCommandStream& s,
                                       const DFlashDraftDispatch& p,
                                       const DFlashTreeConfig& tree_cfg) {
    if (!ready_ || p.max_k == 0) return;
    if (!has_tree_build_) {
        encode_draft(s, p);
        return;
    }
    DFlashBatchedDraftDispatch bp{};
    bp.anchor_embeds   = p.anchor_embed;
    bp.mask_embed      = p.mask_embed;
    bp.draft_unembed   = p.draft_unembed;
    bp.out_draft_ids   = p.out_draft_ids;
    bp.out_draft_probs = p.out_draft_probs;
    bp.out_draft_k     = p.out_draft_k;
    bp.B               = 1u;
    bp.max_k           = std::min<uint32_t>(p.max_k, kMaxBlockRows - 1u);
    bp.slot_idxs[0]    = p.slot_idx;
    bp.anchor_pos[0]   = p.anchor_pos;
    bp.anchor_tok[0]   = p.anchor_tok;
    bp.temperature     = p.temperature;
    bp.rng_seed        = p.rng_seed;
    bp.ignore_eos_mask = p.ignore_eos ? 1u : 0u;
    encode_draft_batched_impl(s, bp, &tree_cfg);
}

void DFlash2Drafter::encode_compact_taps(MetalCommandStream& s,
                                         const BufferView tap_bufs[4],
                                         const uint32_t win_lanes[16],
                                         uint32_t win_len) {
    if (!ready_ || !has_compact_taps_ || win_len <= 1u) return;
    DFlashCompactTapsParams cp{};
    cp.H       = cfg_.hidden_size;
    cp.win_len = std::min<uint32_t>(win_len, 16u);
    for (uint32_t i = 0u; i < cp.win_len; ++i) {
        cp.win_lanes[i] = win_lanes[i];
    }
    const BufferView bufs[4] = {tap_bufs[0], tap_bufs[1], tap_bufs[2], tap_bufs[3]};
    s.dispatch_threadgroups(pl_compact_taps_, 4u, 1u, 1u, 256u, 1u, 1u, bufs, 4u, &cp, sizeof(cp));
    s.stage_barrier(StageBarrier::DispatchToDispatch);
}

DFlashTreePlan DFlash2Drafter::read_tree_plan(uint32_t pos0, uint32_t trunk_k) const noexcept {
    DFlashTreePlan plan{};
    plan.trunk_k = trunk_k;
    if (!scratch_tree_out_.host_ptr) {
        plan.R = 1u;
        return plan;
    }
    const auto* raw = static_cast<const DFlashTreeOutput*>(scratch_tree_out_.host_ptr);
    plan.R       = std::clamp<uint32_t>(raw->R, 1u, 16u);
    plan.is_tree = (raw->is_tree != 0u);
    for (uint32_t r = 0u; r < plan.R; ++r) {
        plan.token_ids[r]     = raw->token_ids[r];
        plan.parent[r]        = static_cast<int8_t>(raw->parent[r]);
        plan.depth[r]         = raw->depth[r];
        plan.pos_lane[r]      = pos0 + raw->depth[r];
        plan.ancestor_mask[r] = raw->ancestor_mask[r];
        plan.node_probs[r]    = raw->node_probs[r];
        plan.child_count[r]   = raw->child_count[r];
    }
    std::memcpy(plan.children, raw->children, sizeof(plan.children));
    return plan;
}

void DFlash2Drafter::encode_draft_batched(MetalCommandStream& s, const DFlashBatchedDraftDispatch& p) {
    encode_draft_batched_impl(s, p, nullptr);
}

void DFlash2Drafter::encode_draft_batched_impl(MetalCommandStream& s,
                                               const DFlashBatchedDraftDispatch& p,
                                               const DFlashTreeConfig* tree_cfg) {
    if (!ready_ || p.B == 0 || p.B > 16u || p.max_k == 0) return;

    const uint32_t B       = p.B;
    const uint32_t K_draft = std::min<uint32_t>(p.max_k, (kMaxBlockRows / B) - 1u);
    if (K_draft == 0u) return;
    const uint32_t T       = K_draft + 1u;
    const uint32_t M_tot   = B * T;          // <= 64
    const uint32_t M_prop  = B * K_draft;    // <= 62
    const uint32_t H       = cfg_.hidden_size;
    const uint32_t I       = cfg_.intermediate_size;
    const uint32_t G       = H / cfg_.conv_group_size;
    const uint32_t kp_dim  = 2u * cfg_.conv_kernel_size * G;
    const uint32_t q_dim   = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim  = cfg_.num_kv_heads * cfg_.head_dim;
    const uint32_t conv_sl = (B > 1u) ? T : 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        if (!ensure_slot_kv(p.slot_idxs[b]).ok()) return;
    }

    if (scratch_anchor_id_.host_ptr) {
        auto* dst = static_cast<int32_t*>(scratch_anchor_id_.host_ptr);
        std::memcpy(dst, p.anchor_tok, B * sizeof(int32_t));
        for (uint32_t b = 0u; b < B; ++b) {
            dst[16u + b] = static_cast<int32_t>(p.anchor_pos[b]);
        }
    }

    static const char* kProfDfEnv = std::getenv("DYNAMO_PROFILE_DFLASH");
    static const bool  kProfDf    = (kProfDfEnv != nullptr);
    static const bool  kProfDfAll = (kProfDfEnv != nullptr && std::strcmp(kProfDfEnv, "all") == 0);
    static const bool  kProfDfAb  = (kProfDfEnv != nullptr && std::strcmp(kProfDfEnv, "ab") == 0);
    static uint32_t s_df_calls[17] = {};
    const uint32_t b_prof_key = std::min<uint32_t>(B, 16u);
    const uint32_t call_n = ++s_df_calls[b_prof_key];
    const bool prof_df = kProfDf && ((kProfDfAb && (call_n == 3u || call_n == 4u)) ||
                                     (!kProfDfAb && (kProfDfAll || B == 1u) && (call_n == 4u)));
    double df_us[12] = {};
    uint32_t df_disp[12] = {};
    auto df_flush = [&](int stg) {
        if (!prof_df) return;
        df_disp[stg] += s.dispatches_in_current_frame();
        uint64_t ev = 0;
        if (s.commit(&ev).ok() && s.wait_event(ev).ok()) {
            df_us[stg] += s.last_gpu_duration_us();
        }
        (void)s.begin_frame();
    };
    if (prof_df) df_flush(0); // flush prior pending ops (embed_norm / taps) before timing stage 0

    // Hoist pass-2 / Phase-9 body dispatch gates so Step 1 and Step 2b agree unconditionally.
    // v0.6.0: `dflash_proj_conv_res_ss_*` supports `m_stride` alignment (via `pack_k`) for INT4/INT8
    // and single-pass multi-M (`m32/m48/m64`) with cross-tile `y_prev` for NVFP4 up to `M_tot <= 64`!
    static const uint32_t kPass2Mask = []() -> uint32_t {
        if (std::getenv("DYNAMO_DFLASH_NO_PASS2") != nullptr) return 0u;
        if (const char* m = std::getenv("DYNAMO_DFLASH_PASS2_MASK")) {
            return static_cast<uint32_t>(std::strtoul(m, nullptr, 0));
        }
        return 3u; // attn_fused_nax (1) + top16_fused_bf16 (2, gated to M_prop<8); qkv_rope (4)/proj_norm (8) opt-in
    }();
    static const bool kNoP9     = (std::getenv("DYNAMO_DFLASH_NO_P9") != nullptr);
    static const bool kNoQ16    = (std::getenv("DYNAMO_DFLASH_NO_Q16") != nullptr);
    static const bool kNoSlimSw  = (std::getenv("DYNAMO_DFLASH_NO_SLIM_SW") != nullptr);
    static const bool kMultiMPcn = (std::getenv("DYNAMO_DFLASH_MULTIM_PCN") != nullptr);
    static const bool kMultiMSw  = (std::getenv("DYNAMO_DFLASH_MULTIM_SW") != nullptr);
    static const bool kV070Legacy     = (std::getenv("DYNAMO_DFLASH_V070_LEGACY") != nullptr);
    static const bool kV080Legacy     = (std::getenv("DYNAMO_DFLASH_V080_LEGACY") != nullptr);
    static const bool kV090Legacy     = (std::getenv("DYNAMO_DFLASH_V090_LEGACY") != nullptr);
    static const bool kDfV090No8SgKp  = (std::getenv("DYNAMO_DF_V090_NO_8SG_KP") != nullptr);
    static const bool kDfV090Db256Pcn = (std::getenv("DYNAMO_DF_V090_DB256_PCN") != nullptr);
    static const bool kDfV090No3Tg    = (std::getenv("DYNAMO_DF_V090_NO_3TG") != nullptr);
    static const bool kDfV090L0Ext    = (std::getenv("DYNAMO_DF_V090_L0_EXT") != nullptr);
    static const bool kDfV090ForceQkv = (std::getenv("DYNAMO_DF_V090_FORCE_QKV_FUSE") != nullptr);

    const bool use_pass2   = (kPass2Mask != 0u) && has_pass2_fused_ && (M_tot <= kMaxBlockRows);
    const bool use_p2_attn = use_pass2 && ((kPass2Mask & 1u) != 0u);
    const bool use_p2_qkv  = use_pass2 && ((kPass2Mask & 4u) != 0u) && (M_tot <= 16u);
    const bool use_p2_pcn  = use_pass2 && ((kPass2Mask & 8u) != 0u) && (M_tot <= 16u);
    const bool kp_grp_i4   = (kp_prec_ == DFlashWeightPrec::INT4_G64 || kp_prec_ == DFlashWeightPrec::INT4_G32);
    const uint32_t kp_pad0 = (kp_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 0u;

    bool all_p9_scales_ok = true;
    for (uint32_t ll = 0u; ll < cfg_.num_layers && all_p9_scales_ok; ++ll) {
        const LayerWeights& llw = layers_[ll];
        all_p9_scales_ok = llw.o_sc.view().valid() && llw.down_sc.view().valid() &&
                           llw.aconv.kp_sc.view().valid() && llw.mconv.kp_sc.view().valid();
    }
    const bool p9_conv_tile_ok  = (M_tot <= 16u) || (T <= 16u);
    const bool use_p9_body = !kNoP9 && !use_p2_pcn && has_p9_body_ && (M_tot <= kMaxBlockRows) &&
                             p9_conv_tile_ok &&
                             (cfg_.conv_kernel_size <= 2u) && ((H % 64u) == 0u) &&
                             ((q_dim % 128u) == 0u) && ((I % 128u) == 0u) &&
                             all_p9_scales_ok &&
                             (qkvo_prec_ == DFlashWeightPrec::INT8 ||
                              qkvo_prec_ == DFlashWeightPrec::INT4_G64 ||
                              qkvo_prec_ == DFlashWeightPrec::INT4_G32 ||
                              (qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && has_nvfp4_body_)) &&
                             (mlp_prec_ == DFlashWeightPrec::INT8 ||
                              mlp_prec_ == DFlashWeightPrec::INT4_G64 ||
                              mlp_prec_ == DFlashWeightPrec::INT4_G32 ||
                              (mlp_prec_ == DFlashWeightPrec::NVFP4_G16 && has_nvfp4_body_)) &&
                             (kp_grp_i4 || kp_prec_ == DFlashWeightPrec::INT8);

    // 1. Build block input + L0 input_layernorm (skipped when fused into L0 build_ln1_kp0!)
    const bool use_v080_fp16 = !kV080Legacy && !kV070Legacy && use_p9_body && use_p2_attn &&
                               has_v080_fp16_body_ && has_batch_kernels_ && has_attn_q16_v2_ && !kNoQ16 &&
                               (qkvo_prec_ == DFlashWeightPrec::NVFP4_G16) &&
                               (mlp_prec_ == DFlashWeightPrec::NVFP4_G16) &&
                               (kp_prec_ == DFlashWeightPrec::INT8) &&
                               (cfg_.head_dim == 128u) && ((H % 256u) == 0u) &&
                               ((q_dim % 256u) == 0u) && ((I % 256u) == 0u);
    const bool v010_df_legacy  = (std::getenv("DYNAMO_V010_BATCH_LEGACY") != nullptr) || kV090Legacy;
    const bool use_v090_fp16   = !kV090Legacy && use_v080_fp16 && has_v090_fp16_body_;
    const bool use_v090_8sg_kp = use_v090_fp16 && !kDfV090No8SgKp;
    const bool use_v090_db_pcn = use_v090_fp16 && kDfV090Db256Pcn;
    const bool use_v010_db_pcn64 = use_v090_fp16 && !v010_df_legacy;
    const char* no_v011_df_env = std::getenv("DYNAMO_NO_V011_DFLASH_OPT");
    const bool v011_df_off = (no_v011_df_env != nullptr && no_v011_df_env[0] != '\0' &&
                              std::strcmp(no_v011_df_env, "0") != 0);
    const char* no_v012_df_env = std::getenv("DYNAMO_NO_V012_DFLASH_OPT");
    const bool v012_df_off = (no_v012_df_env != nullptr && no_v012_df_env[0] != '\0' &&
                              std::strcmp(no_v012_df_env, "0") != 0);
    const char* no_v013_df_env = std::getenv("DYNAMO_NO_V013_DFLASH_FUSE");
    const bool v013_df_off = (no_v013_df_env != nullptr && no_v013_df_env[0] != '\0' &&
                              std::strcmp(no_v013_df_env, "0") != 0);
    const char* no_v014_df_env = std::getenv("DYNAMO_NO_V014_DFLASH_OPT");
    const bool v014_df_off = (no_v014_df_env != nullptr && no_v014_df_env[0] != '\0' &&
                              std::strcmp(no_v014_df_env, "0") != 0);
    const char* no_v015_df_env = std::getenv("DYNAMO_NO_V015_DFLASH_OPT");
    const bool v015_df_off = (no_v015_df_env != nullptr && no_v015_df_env[0] != '\0' &&
                              std::strcmp(no_v015_df_env, "0") != 0);
    const char* no_v016_df_env = std::getenv("DYNAMO_NO_V016_DFLASH_OPT");
    const bool v016_df_off = (no_v016_df_env != nullptr && no_v016_df_env[0] != '\0' &&
                              std::strcmp(no_v016_df_env, "0") != 0);
    const bool use_v011_df        = !v011_df_off && use_v090_fp16 && has_v011_df_opt_;
    const bool use_v012_df        = !v012_df_off && use_v011_df && has_v012_df_opt_;
    const bool use_v013_df        = !v013_df_off && use_v012_df && has_v013_df_fuse_;
    const bool use_v014_df        = !v014_df_off && use_v013_df && has_v014_df_opt_;
    const bool use_v015_df        = !v015_df_off && use_v014_df && has_v015_df_opt_;
    const bool use_v016_df        = !v016_df_off && use_v015_df && has_v016_df_opt_;
    const bool v015_kp_bk768      = use_v015_df && (M_tot <= 32u) && ((H % 768u) == 0u);
    const bool v015_pcn_m32       = use_v015_df && (M_tot > 32u)  && (M_tot <= 64u) && ((H % 32u) == 0u) &&
                                    (T > 0u && (32u % T) == 0u);
    const bool v017_pcn_m64_bn32  = has_v017_batch_spec_ && use_v015_df && !v015_pcn_m32 &&
                                    (M_tot > 32u) && (M_tot <= kMaxBlockRows) && ((H % 32u) == 0u) &&
                                    (qkvo_prec_ == DFlashWeightPrec::NVFP4_G16) && (mlp_prec_ == DFlashWeightPrec::NVFP4_G16) &&
                                    ((q_dim % 128u) == 0u) && ((I % 128u) == 0u) && (T > 0u && T <= 16u);
    uint32_t v017_pcn_m_stride    = 32u;
    if (v017_pcn_m64_bn32) {
        const uint32_t max_s   = std::max<uint32_t>(1u, 32u / T);
        const uint32_t n_tiles = ceil_div(B, max_s);
        const uint32_t s_tile  = ceil_div(B, n_tiles);
        v017_pcn_m_stride      = s_tile * T; // <= 32 and exact multiple of T!
    }
    const bool v016_pcn_m8_lg8    = use_v016_df && (M_tot <= 8u) && ((H % 16u) == 0u) &&
                                    (qkvo_prec_ == DFlashWeightPrec::NVFP4_G16) && (mlp_prec_ == DFlashWeightPrec::NVFP4_G16) &&
                                    ((q_dim % 256u) == 0u) && ((I % 256u) == 0u);
    const char* no_v017_df_env    = std::getenv("DYNAMO_NO_V017_DFLASH_OPT");
    const bool  use_v017_df       = use_v016_df && has_v017_df_opt_ &&
                                    !(no_v017_df_env != nullptr && no_v017_df_env[0] != '\0' &&
                                      std::strcmp(no_v017_df_env, "0") != 0);
    const bool v017_df_attn_gqa4  = use_v017_df && (B == 1u) && (T <= 8u) &&
                                    (cfg_.head_dim == 128u) && (cfg_.num_q_heads == 4u * cfg_.num_kv_heads);
    const bool v017_df_pcn_simt   = use_v017_df && v016_pcn_m8_lg8;
    const bool v015_swiglu_m32_k2 = use_v015_df && (M_tot > 16u)  && (M_tot <= 32u) && ((H % 128u) == 0u);
    const bool v015_attn_tail     = use_v015_df && ((B >= 8u) || use_v016_df);
    const bool use_v013_attn      = use_v013_df;
    const bool use_v013_l0u16     = use_v013_df && (B <= 15u);
    const bool use_v013_kp64_6sg  = use_v013_df && (M_tot > 32u) && (H == 2304u);
    const bool use_v012_swiglu32  = use_v012_df && (M_tot > 16u && M_tot <= 32u);
    const bool use_v012_kp32      = (use_v012_df && (M_tot > 8u && M_tot <= 32u) && (H == 2304u)) || use_v013_kp64_6sg;
    const bool use_v012_pcn64     = use_v012_df && (M_tot > 32u);
    const bool use_v012_head_b8   = use_v012_df && (B >= 8u);
    const bool use_v011_simt_pcn  = use_v011_df && (M_tot <= 8u);
    const bool use_v011_rope      = !v011_df_off && has_v011_df_opt_ && (cfg_.head_dim == 128u) && ((M_tot > 8u) || use_v013_df);
    const bool use_l0_build_kp = use_p9_body &&
                                 ((M_tot <= 16u) || (use_v090_8sg_kp && (!v010_df_legacy || kDfV090L0Ext) && M_tot <= kMaxBlockRows)) &&
                                 ((H % 256u) == 0u) &&
                                 (kp_prec_ == DFlashWeightPrec::INT8) &&
                                 (use_v080_fp16 ? pl_build_ln1_kp0_int8_h16_.valid() : pl_build_ln1_kp0_int8_.valid());
    if (!use_l0_build_kp) {
        if (has_batch_kernels_) {
            uint32_t eps_bits0 = 0u;
            std::memcpy(&eps_bits0, &cfg_.rms_norm_eps, sizeof(eps_bits0));
            DFlashBlockInputParams bp{H, M_tot, conv_sl, eps_bits0};
            const BufferView bufs[5] = {
                p.anchor_embeds,
                p.mask_embed.valid() ? p.mask_embed : mask_embed_,
                layers_[0].ln1.view(),
                scratch_x_[0].view(),
                scratch_n_.view(),
            };
            s.dispatch_threadgroups(pl_build_and_norm_, M_tot, 1, 1, 256, 1, 1, bufs, 5, &bp, sizeof(bp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            DFlashBlockInputParams bp{H, M_tot, conv_sl, 0u};
            const BufferView bufs[3] = {
                p.anchor_embeds,
                p.mask_embed.valid() ? p.mask_embed : mask_embed_,
                scratch_x_[0].view(),
            };
            s.dispatch_threadgroups(pl_build_block_in_, ceil_div(H / 4u, 64u), M_tot, 1,
                                    64, 1, 1, bufs, 3, &bp, sizeof(bp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            DFlashNormParams np{M_tot, H, 0u, cfg_.rms_norm_eps, 0u, 0u, 0u, 0u};
            const BufferView nbufs[3] = {scratch_x_[0].view(), layers_[0].ln1.view(), scratch_n_.view()};
            s.dispatch_threadgroups(pl_rmsnorm_, M_tot, 1, 1, 256, 1, 1, nbufs, 3, &np, sizeof(np));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }
    if (prof_df) {
        uint32_t d0 = s.dispatches_in_current_frame();
        uint64_t ev = 0;
        if (s.commit(&ev).ok() && s.wait_event(ev).ok()) df_us[0] = s.last_gpu_duration_us();
        df_disp[0] = d0;
        (void)s.begin_frame();
    }

    // 2. 5 DFlash2 block-diffusion layers (Phase 9 144-TG SS-proj + 36-TG LN-KP + Q16/Q32 NAX Attn!)
    h_final_half_ready_ = false;
    uint32_t eps_bits = 0u;
    std::memcpy(&eps_bits, &cfg_.rms_norm_eps, sizeof(eps_bits));
    const uint32_t n_ss_active = (v015_pcn_m32 || v017_pcn_m64_bn32)
        ? ceil_div(H, 32u) : ceil_div(H, 16u);
    uint32_t cur_x = 0u;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        const BufferView x_in  = scratch_x_[cur_x].view();
        const BufferView x_out = scratch_x_[1u - cur_x].view();

        const bool qkvo_p2_ok = use_p2_qkv && (cfg_.head_dim == 128u) && lw.qkv_sc.view().valid() &&
                                (qkvo_prec_ == DFlashWeightPrec::INT8 ||
                                 qkvo_prec_ == DFlashWeightPrec::INT4_G64 ||
                                 qkvo_prec_ == DFlashWeightPrec::INT4_G32);
        const bool o_p2_ok    = use_p2_pcn && lw.o_sc.view().valid() &&
                                (qkvo_prec_ == DFlashWeightPrec::INT8 ||
                                 qkvo_prec_ == DFlashWeightPrec::INT4_G64 ||
                                 qkvo_prec_ == DFlashWeightPrec::INT4_G32);

        // 2b+2c. Layer-0 (fused build+ln1+aconv0) or fused RMSNorm+aconv.kernel_projection + aconv branch 0 -> scratch_c_
        if (l == 0u && use_l0_build_kp) {
            DFlashKpConvParams kcp{M_tot, H, G, cfg_.conv_kernel_size, conv_sl, 1u, 0u, eps_bits};
            const BufferView bufs[9] = {
                p.anchor_embeds,
                p.mask_embed.valid() ? p.mask_embed : mask_embed_,
                lw.ln1.view(),
                lw.aconv.kp_w.view(), lw.aconv.kp_sc.view(),
                lw.aconv.base_bf16.view(), scratch_dyn_.view(), scratch_c_.view(),
                scratch_x_[0].view(),
            };
            if (use_v013_l0u16) {
                s.dispatch_threadgroups(pl_v013_build_ln1_kp0_int8_nax_u16_half_, ceil_div(G, 4u), 1u, 1u,
                                        256u, 1, 1, bufs, 9, &kcp, sizeof(kcp));
            } else {
                const MetalPipeline& pl_l0 = use_v090_8sg_kp
                    ? pl_build_ln1_kp0_int8_8sg_bk512_h16_
                    : (use_v080_fp16 ? pl_build_ln1_kp0_int8_h16_ : pl_build_ln1_kp0_int8_);
                s.dispatch_threadgroups(pl_l0, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1u,
                                        use_v090_8sg_kp ? 256u : 128u, 1, 1, bufs, 9, &kcp, sizeof(kcp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (use_p9_body) {
            const uint32_t n_ss_in = (l == 0u) ? 0u : n_ss_active;
            const uint32_t kp_p0   = ((n_ss_in & 0xFFFFu) << 8u) | (kp_grp_i4 ? kp_pad0 : 0u);
            DFlashKpConvParams kcp{M_tot, H, G, cfg_.conv_kernel_size, conv_sl, 1u, kp_p0, eps_bits};
            const BufferView bufs[8] = {
                (l == 0u) ? scratch_n_.view() : x_in,
                scratch_ss_ws_.view(), lw.ln1.view(),
                lw.aconv.kp_w.view(), lw.aconv.kp_sc.view(),
                lw.aconv.base_bf16.view(), scratch_dyn_.view(), scratch_c_.view(),
            };
            if (v015_kp_bk768) {
                s.dispatch_threadgroups(pl_v015_ln_kp_int8_8sg_bk768_, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                        256u, 1, 1, bufs, 8, &kcp, sizeof(kcp));
            } else if (use_v012_kp32) {
                s.dispatch_threadgroups(pl_v012_ln_kp_int8_6sg_bk384_half_, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                        192u, 1, 1, bufs, 8, &kcp, sizeof(kcp));
            } else {
                const MetalPipeline& pl_kp = use_v090_8sg_kp
                    ? pl_ln_kp_int8_8sg_bk512_half_
                    : (use_v080_fp16
                        ? pl_ln_kp_int8_direct16_half_
                        : (kp_grp_i4
                            ? pl_ln_kp_int4_g4_
                            : ((!kV070Legacy && M_tot <= 32u && (H % 256u) == 0u && pl_ln_kp_int8_direct16_.valid())
                               ? pl_ln_kp_int8_direct16_
                               : (((H % 256u) == 0u && pl_ln_kp_int8_bk256_.valid()) ? pl_ln_kp_int8_bk256_ : pl_ln_kp_int8_g4_))));
                s.dispatch_threadgroups(pl_kp, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                        use_v090_8sg_kp ? 256u : 128u, 1, 1, bufs, 8, &kcp, sizeof(kcp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if ((H % 64u) == 0u && cfg_.conv_kernel_size <= 2u &&
                   ((kp_grp_i4 && has_int4_g64_nax_) ||
                    (kp_prec_ == DFlashWeightPrec::INT8 && has_kp_int8_))) {
            DFlashKpConvParams kcp{M_tot, H, G, cfg_.conv_kernel_size, conv_sl, 1u, kp_grp_i4 ? kp_pad0 : 0u, 0u};
            const BufferView bufs[6] = {
                scratch_n_.view(), lw.aconv.kp_w.view(), lw.aconv.kp_sc.view(),
                lw.aconv.base_bf16.view(), scratch_dyn_.view(), scratch_c_.view(),
            };
            const MetalPipeline& pl_kp = kp_grp_i4 ? pl_kp_dyn_conv_g64_ : pl_kp_dyn_conv_int8_;
            s.dispatch_threadgroups(pl_kp, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                    128, 1, 1, bufs, 6, &kcp, sizeof(kcp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            encode_linear(s, scratch_n_.view(), lw.aconv.kp_w, lw.aconv.kp_sc, BufferView{},
                          scratch_dyn_.view(), M_tot, kp_dim, H, kp_prec_, false, false, 0u, kp_dim);
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            DFlashDynConvParams cp{M_tot, H, G, cfg_.conv_kernel_size, 0u, 0u, conv_sl, 0u, 0.0f, 0u, 0u, 0u};
            const BufferView bufs[5] = {
                scratch_n_.view(), scratch_dyn_.view(), lw.aconv.base_bf16.view(),
                scratch_c_.view(), scratch_c_.view(),
            };
            s.dispatch_threadgroups(pl_dyn_conv_, ceil_div(H, 64u), M_tot, 1, 64, 1, 1, bufs, 5, &cp, sizeof(cp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(1);

        // 2d+2e. Fused QKV + QK-norm + RoPE + Ring Write (`splitk2` at 40 TGs when enabled, else QKV + RoPE)
        static const bool kUseSplitK2Qkv = (std::getenv("DYNAMO_DFLASH_SPLITK2") != nullptr);
        const bool can_splitk2_qkv = kUseSplitK2Qkv && has_batch_kernels_ && pl_qkv_rope_splitk2_.valid() &&
                                     (M_tot <= 16u) && (cfg_.head_dim == 128u) && ((H % 256u) == 0u) &&
                                     lw.qkv_sc.view().valid() &&
                                     (qkvo_prec_ == DFlashWeightPrec::INT4_G64 || qkvo_prec_ == DFlashWeightPrec::INT4_G32);
        const bool use_v090_qkv_fuse = kDfV090ForceQkv && use_v090_fp16 && lw.qkv_sc.view().valid() &&
                                       (cfg_.head_dim == 128u);
        const bool fused_qkv_rope = can_splitk2_qkv || (has_batch_kernels_ && qkvo_p2_ok) || use_v090_qkv_fuse;
        if (can_splitk2_qkv) {
            DFlashBatchQkvRopeParams qrp{};
            qrp.T            = T;
            qrp.H            = H;
            qrp.num_q_heads  = cfg_.num_q_heads;
            qrp.num_kv_heads = cfg_.num_kv_heads;
            qrp.head_dim     = cfg_.head_dim;
            qrp.ring_cap     = kKvRingCap;
            qrp.batch_count  = B;
            qrp.layer_idx    = l;
            qrp.has_scales   = 1u;
            qrp.sc_stride    = q_dim + 2u * kv_dim;
            qrp.group_shift  = (qkvo_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 6u;
            qrp.eps          = cfg_.rms_norm_eps;
            qrp.rope_theta   = cfg_.rope_theta;
            BufferView qrbufs[25];
            qrbufs[0] = scratch_c_.view();
            qrbufs[1] = lw.qkv_w.view();
            qrbufs[2] = lw.qkv_sc.view();
            qrbufs[3] = lw.q_norm.view();
            qrbufs[4] = lw.k_norm.view();
            qrbufs[5] = scratch_q_rot_.view();
            for (uint32_t b = 0u; b < 16u; ++b) {
                if (b < B) {
                    qrp.pos0[b]    = p.anchor_pos[b];
                    qrbufs[6u + b] = kv_slots_[p.slot_idxs[b]].kv_slab.view();
                } else {
                    qrbufs[6u + b] = kv_slots_[p.slot_idxs[0]].kv_slab.view();
                }
            }
            qrbufs[22] = scratch_base_logits_.view();
            qrbufs[23] = scratch_fused_ctr_.view().slice(1536u, 256u);
            s.dispatch_threadgroups(pl_qkv_rope_splitk2_, cfg_.num_q_heads + 2u * cfg_.num_kv_heads, 2u, 1u,
                                    128, 1, 1, qrbufs, 24, &qrp, sizeof(qrp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (use_v090_qkv_fuse) {
            DFlashBatchQkvRopeNvfp4Params qrp{};
            qrp.T            = T;
            qrp.H            = H;
            qrp.num_q_heads  = cfg_.num_q_heads;
            qrp.num_kv_heads = cfg_.num_kv_heads;
            qrp.head_dim     = cfg_.head_dim;
            qrp.ring_cap     = kKvRingCap;
            qrp.batch_count  = B;
            qrp.layer_idx    = l;
            qrp.eps          = cfg_.rms_norm_eps;
            qrp.rope_theta   = cfg_.rope_theta;
            qrp.sc2_q        = lw.qkv_sc2[0];
            qrp.sc2_k        = lw.qkv_sc2[1];
            qrp.sc2_v        = lw.qkv_sc2[2];
            BufferView qrbufs[22];
            qrbufs[0] = scratch_c_.view();
            qrbufs[1] = lw.qkv_w.view();
            qrbufs[2] = lw.qkv_sc.view();
            qrbufs[3] = lw.q_norm.view();
            qrbufs[4] = lw.k_norm.view();
            qrbufs[5] = scratch_q_rot_.view();
            for (uint32_t b = 0u; b < 16u; ++b) {
                if (b < B) {
                    qrp.pos0[b]    = p.anchor_pos[b];
                    qrbufs[6u + b] = kv_slots_[p.slot_idxs[b]].kv_slab.view();
                } else {
                    qrbufs[6u + b] = kv_slots_[p.slot_idxs[0]].kv_slab.view();
                }
            }
            const bool use_h32 = (M_tot > 16u);
            s.dispatch_threadgroups(use_h32 ? pl_qkv_rope_nvfp4_h32_ : pl_qkv_rope_nvfp4_h16_,
                                    cfg_.num_q_heads + 2u * cfg_.num_kv_heads,
                                    use_h32 ? ceil_div(M_tot, 32u) : 1u, 1u,
                                    128, 1, 1, qrbufs, 22, &qrp, sizeof(qrp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (fused_qkv_rope) {
            DFlashBatchQkvRopeParams qrp{};
            qrp.T            = T;
            qrp.H            = H;
            qrp.num_q_heads  = cfg_.num_q_heads;
            qrp.num_kv_heads = cfg_.num_kv_heads;
            qrp.head_dim     = cfg_.head_dim;
            qrp.ring_cap     = kKvRingCap;
            qrp.batch_count  = B;
            qrp.layer_idx    = l;
            qrp.has_scales   = 1u;
            qrp.sc_stride    = q_dim + 2u * kv_dim;
            qrp.group_shift  = (qkvo_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 6u;
            qrp.eps          = cfg_.rms_norm_eps;
            qrp.rope_theta   = cfg_.rope_theta;
            BufferView qrbufs[22];
            qrbufs[0] = scratch_c_.view();
            qrbufs[1] = lw.qkv_w.view();
            qrbufs[2] = lw.qkv_sc.view();
            qrbufs[3] = lw.q_norm.view();
            qrbufs[4] = lw.k_norm.view();
            qrbufs[5] = scratch_q_rot_.view();
            for (uint32_t b = 0u; b < 16u; ++b) {
                if (b < B) {
                    qrp.pos0[b]    = p.anchor_pos[b];
                    qrbufs[6u + b] = kv_slots_[p.slot_idxs[b]].kv_slab.view();
                } else {
                    qrbufs[6u + b] = kv_slots_[p.slot_idxs[0]].kv_slab.view();
                }
            }
            const MetalPipeline& pl_qr = (qkvo_prec_ == DFlashWeightPrec::INT8) ? pl_qkv_rope_int8_ : pl_qkv_rope_int4_;
            s.dispatch_threadgroups(pl_qr, cfg_.num_q_heads + 2u * cfg_.num_kv_heads, 1u, 1u,
                                    128, 1, 1, qrbufs, 22, &qrp, sizeof(qrp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (use_v080_fp16 && lw.qkv_sc.view().valid()) {
            const uint32_t N_qkv = q_dim + 2u * kv_dim;
            DFlashNvfp4LinearParams np{M_tot, N_qkv, H, q_dim, q_dim + kv_dim, 0u, 0u, 0u,
                                       lw.qkv_sc2[0], lw.qkv_sc2[1], lw.qkv_sc2[2], 0.0f};
            const BufferView bufs[4] = {
                scratch_c_.view(), lw.qkv_w.view(), lw.qkv_sc.view(), scratch_qkv_.view(),
            };
            const bool use_h64 = (M_tot > 32u);
            if (use_v014_df && M_tot <= 16u && (H % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v014_linear_nvfp4_h16_u4_,
                                        ceil_div(N_qkv, 32u), 1u, 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (has_v017_batch_spec_ && use_v014_df && M_tot > 64u && M_tot <= kMaxBlockRows && (H % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v017_linear_nvfp4_m96_6sg_,
                                        ceil_div(N_qkv, 32u), 1u, 1,
                                        192, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (use_v014_df && use_h64 && (H % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v014_linear_nvfp4_h64_u4_,
                                        ceil_div(N_qkv, 32u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else {
                s.dispatch_threadgroups(use_h64 ? pl_lin_nvfp4_h64_ : pl_lin_nvfp4_h16_,
                                        ceil_div(N_qkv, 32u), use_h64 ? ceil_div(M_tot, 64u) : ceil_div(M_tot, 16u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (!kV070Legacy && has_nvfp4_msplit64_ && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 &&
                   M_tot > 32u && (H % 128u) == 0u && lw.qkv_sc.view().valid()) {
            const uint32_t N_qkv = q_dim + 2u * kv_dim;
            DFlashNvfp4LinearParams np{M_tot, N_qkv, H, q_dim, q_dim + kv_dim, 0u, 0u, 0u,
                                       lw.qkv_sc2[0], lw.qkv_sc2[1], lw.qkv_sc2[2], 0.0f};
            const BufferView bufs[4] = {
                scratch_c_.view(), lw.qkv_w.view(), lw.qkv_sc.view(), scratch_qkv_.view(),
            };
            s.dispatch_threadgroups(pl_lin_nvfp4_msplit64_, ceil_div(N_qkv, 32u), ceil_div(M_tot, 64u), 1,
                                    128, 1, 1, bufs, 4, &np, sizeof(np));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            encode_linear(s, scratch_c_.view(), lw.qkv_w, lw.qkv_sc, BufferView{},
                          scratch_qkv_.view(), M_tot, q_dim + 2u * kv_dim, H, qkvo_prec_,
                          false, false, 0u, q_dim + 2u * kv_dim, lw.qkv_sc2, q_dim, q_dim + kv_dim);
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(2);

        // 2f. Single-dispatch batched/fused GQA SWA-2048 block attention (grid.z = B*q_chunks)
        if (has_batch_kernels_) {
            if (!fused_qkv_rope) {
                DFlashBatchRopeParams rp{};
                rp.T            = T;
                rp.num_q_heads  = cfg_.num_q_heads;
                rp.num_kv_heads = cfg_.num_kv_heads;
                rp.head_dim     = cfg_.head_dim;
                rp.ring_cap     = kKvRingCap;
                rp.batch_count  = B;
                rp.layer_idx    = l;
                rp.eps          = cfg_.rms_norm_eps;
                rp.rope_theta   = cfg_.rope_theta;
                BufferView rbufs[20];
                rbufs[0] = scratch_qkv_.view();
                rbufs[1] = lw.q_norm.view();
                rbufs[2] = lw.k_norm.view();
                rbufs[3] = scratch_q_rot_.view();
                for (uint32_t b = 0u; b < 16u; ++b) {
                    if (b < B) {
                        rp.pos0[b] = p.anchor_pos[b];
                        rbufs[4u + b] = kv_slots_[p.slot_idxs[b]].kv_slab.view();
                    } else {
                        rbufs[4u + b] = kv_slots_[p.slot_idxs[0]].kv_slab.view();
                    }
                }
                if (use_v011_rope) {
                    const uint32_t total_h = cfg_.num_q_heads + 2u * cfg_.num_kv_heads;
                    s.dispatch_threadgroups(pl_v011_qk_rope_batch_, ceil_div(total_h, 4u), T, B,
                                            128, 1, 1, rbufs, 20, &rp, sizeof(rp));
                } else {
                    s.dispatch_threadgroups(pl_qk_rope_batch_, cfg_.num_q_heads + 2u * cfg_.num_kv_heads, T, B,
                                            cfg_.head_dim, 1, 1, rbufs, 20, &rp, sizeof(rp));
                }
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            df_flush(3);

            DFlashBatchAttnParams ap{};
            ap.T            = T;
            ap.num_q_heads  = cfg_.num_q_heads;
            ap.num_kv_heads = cfg_.num_kv_heads;
            ap.head_dim     = cfg_.head_dim;
            ap.ring_cap     = kKvRingCap;
            ap.window       = cfg_.sliding_window;
            ap.batch_count  = B;
            ap.layer_idx    = l;
            ap.attn_scale   = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
            const bool use_nax_attn = has_attn_nax_ && (cfg_.head_dim == 128u);
            const bool use_q16_attn = use_nax_attn && has_attn_q16_ && !kNoQ16;
            const uint32_t gqa      = cfg_.num_q_heads / std::max<uint32_t>(1u, cfg_.num_kv_heads);
            const bool use_v090_3tg = use_v090_fp16 && !kDfV090No3Tg;
            const uint32_t q_chunks_est = use_q16_attn ? ceil_div(gqa * T, 16u) : ceil_div(gqa * T, 32u);
            const uint32_t base_tgs = B * cfg_.num_kv_heads * q_chunks_est;
            uint32_t max_tot_k = 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                const SlotKV& sk = kv_slots_[p.slot_idxs[b]];
                const uint32_t win_lo = (p.anchor_pos[b] > (cfg_.sliding_window - 1u))
                                          ? (p.anchor_pos[b] - (cfg_.sliding_window - 1u)) : 0u;
                const uint32_t ctx_lo = std::max(win_lo, sk.valid_pos_lo);
                const uint32_t tot_k  = ((p.anchor_pos[b] + T) > ctx_lo) ? ((p.anchor_pos[b] + T) - ctx_lo) : T;
                max_tot_k = std::max(max_tot_k, tot_k);
            }
            // Direct-device 4-SG BK_KV=64 v2 (tile-balanced 64-key split!) wins across all tot_k when FP16 body active.
            const bool use_q16_v2   = use_v080_fp16 || (use_q16_attn && !kV070Legacy && has_attn_q16_v2_ && (max_tot_k >= 128u));
            const uint32_t sp_cap   = use_q16_v2
                ? ((base_tgs >= 64u) ? 1u : ((B == 1u) ? kMaxSplits : std::max<uint32_t>(2u, kMaxSplits / B)))
                : (use_nax_attn
                    ? ((B == 1u) ? kMaxSplits : std::max<uint32_t>(2u, kMaxSplits / B))
                    : kMaxSplits);
            static const uint32_t kEnvSpGran = []() -> uint32_t {
                if (const char* s = std::getenv("DYNAMO_DFLASH_SP_GRAN")) {
                    return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 16u, 256u);
                }
                return 128u;
            }();
            const uint32_t sp_gran  = use_nax_attn ? kEnvSpGran : 128u;
            uint32_t max_sp = 1u;
            for (uint32_t b = 0u; b < B; ++b) {
                const SlotKV& sk = kv_slots_[p.slot_idxs[b]];
                const uint32_t win_lo = (p.anchor_pos[b] > (cfg_.sliding_window - 1u))
                                          ? (p.anchor_pos[b] - (cfg_.sliding_window - 1u)) : 0u;
                const uint32_t ctx_lo = std::max(win_lo, sk.valid_pos_lo);
                const uint32_t tot_k  = ((p.anchor_pos[b] + T) > ctx_lo) ? ((p.anchor_pos[b] + T) - ctx_lo) : T;
                const uint32_t n_sp   = (tot_k <= sp_gran) ? 1u : std::min<uint32_t>(sp_cap, ceil_div(tot_k, sp_gran));
                ap.pos0[b]         = p.anchor_pos[b];
                ap.valid_pos_lo[b] = sk.valid_pos_lo;
                ap.num_splits[b]   = n_sp;
                max_sp = std::max(max_sp, n_sp);
            }
            ap.max_splits = max_sp;
            const bool use_q16_dispatch = use_q16_attn && (max_sp == 1u || use_p2_attn);
            const uint32_t q_chunks = use_q16_dispatch ? ceil_div(gqa * T, 16u)
                                                       : (use_nax_attn ? ceil_div(gqa * T, 32u) : 1u);

            // Paired-ABBA crossover: 64-TG SIMT GQA-4 beats 16-TG NAX by -63..-75us when max_sp==1 (tot_k <= 128),
            // whereas Split-K NAX wins for tot_k >= 256! Gate strictly on `max_tot_k <= 160u` for 0 long-context regression!
            if (v017_df_attn_gqa4 && max_tot_k <= 160u) {
                BufferView abufs[18];
                abufs[0] = scratch_q_rot_.view();
                abufs[1] = scratch_attn_out_.view();
                for (uint32_t b = 0u; b < 16u; ++b) {
                    abufs[2u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
                }
                s.dispatch_threadgroups(pl_v017_attn_simt_gqa4_m8_half_,
                                        cfg_.num_kv_heads, T, B,
                                        128, 1, 1, abufs, 18, &ap, sizeof(ap));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            } else if (max_sp == 1u) {
                BufferView abufs[18];
                abufs[0] = scratch_q_rot_.view();
                abufs[1] = scratch_attn_out_.view();
                for (uint32_t b = 0u; b < 16u; ++b) {
                    abufs[2u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
                }
                const MetalPipeline& pl_s = (use_v090_3tg && v015_attn_tail)
                    ? pl_v015_attn_single_q16_v2_3tg_half_
                    : ((use_v090_3tg && use_v013_attn)
                        ? pl_v013_attn_single_q16_v2_3tg_half_
                        : (use_v090_3tg
                            ? pl_attn_single_nax_q16_v2_3tg_half_
                            : (use_v080_fp16
                                ? pl_attn_single_nax_q16_v2_half_
                                : (use_q16_dispatch
                                    ? (use_q16_v2 ? pl_attn_single_nax_q16_v2_ : pl_attn_single_nax_q16_)
                                    : (use_nax_attn ? pl_attn_single_nax_ : pl_attn_single_batch_)))));
                s.dispatch_threadgroups(pl_s,
                                        cfg_.num_kv_heads, 1u, B * q_chunks,
                                        128, 1, 1, abufs, 18, &ap, sizeof(ap));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            } else if (use_nax_attn && use_p2_attn) {
                BufferView abufs_f[21];
                abufs_f[0] = scratch_q_rot_.view();
                abufs_f[1] = scratch_attn_ml_.view();
                abufs_f[2] = scratch_attn_acc_.view();
                abufs_f[3] = scratch_attn_out_.view();
                abufs_f[4] = scratch_fused_ctr_.view().slice(0u, 1024u);
                for (uint32_t b = 0u; b < 16u; ++b) {
                    abufs_f[5u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
                }
                const MetalPipeline& pl_f = (use_v090_3tg && v015_attn_tail)
                    ? pl_v015_attn_fused_q16_v2_3tg_half_
                    : ((use_v090_3tg && use_v013_attn)
                        ? pl_v013_attn_fused_q16_v2_3tg_half_
                        : (use_v090_3tg
                            ? pl_attn_fused_nax_q16_v2_3tg_half_
                            : (use_v080_fp16
                                ? pl_attn_fused_nax_q16_v2_half_
                                : (use_q16_dispatch
                                    ? (use_q16_v2 ? pl_attn_fused_nax_q16_v2_ : pl_attn_fused_nax_q16_)
                                    : pl_attn_fused_nax_))));
                s.dispatch_threadgroups(pl_f,
                                        cfg_.num_kv_heads, max_sp, B * q_chunks,
                                        128, 1, 1, abufs_f, 21, &ap, sizeof(ap));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
                BufferView abufs1[19];
                abufs1[0] = scratch_q_rot_.view();
                abufs1[1] = scratch_attn_ml_.view();
                abufs1[2] = scratch_attn_acc_.view();
                for (uint32_t b = 0u; b < 16u; ++b) {
                    abufs1[3u + b] = kv_slots_[p.slot_idxs[(b < B) ? b : 0u]].kv_slab.view();
                }
                s.dispatch_threadgroups(use_nax_attn ? pl_attn_s1_nax_ : pl_attn_s1_batch_,
                                        cfg_.num_kv_heads, max_sp, B * q_chunks,
                                        128, 1, 1, abufs1, 19, &ap, sizeof(ap));
                s.stage_barrier(StageBarrier::DispatchToDispatch);

                const BufferView abufs2[3] = {
                    scratch_attn_ml_.view(), scratch_attn_acc_.view(), scratch_attn_out_.view(),
                };
                s.dispatch_threadgroups(pl_attn_comb_batch_, cfg_.num_q_heads, T, B,
                                        cfg_.head_dim, 1, 1, abufs2, 3, &ap, sizeof(ap));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        } else {
            const uint64_t qkv_stream_bytes = static_cast<uint64_t>(T) * (q_dim + 2u * kv_dim) * 2ULL;
            const uint64_t q_stream_bytes   = static_cast<uint64_t>(T) * q_dim * 2ULL;
            for (uint32_t b = 0u; b < B; ++b) {
                const SlotKV& sk = kv_slots_[p.slot_idxs[b]];
                DFlashQkRopeParams rp{};
                rp.M            = T;
                rp.pos0         = p.anchor_pos[b];
                rp.num_q_heads  = cfg_.num_q_heads;
                rp.num_kv_heads = cfg_.num_kv_heads;
                rp.head_dim     = cfg_.head_dim;
                rp.ring_cap     = kKvRingCap;
                rp.has_q        = 1u;
                rp.eps          = cfg_.rms_norm_eps;
                rp.rope_theta   = cfg_.rope_theta;
                const BufferView rbufs[6] = {
                    scratch_qkv_.view().slice(b * qkv_stream_bytes, qkv_stream_bytes),
                    lw.q_norm.view(),
                    lw.k_norm.view(),
                    scratch_q_rot_.view().slice(b * q_stream_bytes, q_stream_bytes),
                    sk.k[l],
                    sk.v[l],
                };
                s.dispatch_threadgroups(pl_qk_rope_ring_, cfg_.num_q_heads + 2u * cfg_.num_kv_heads, T, 1,
                                        cfg_.head_dim, 1, 1, rbufs, 6, &rp, sizeof(rp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const uint64_t ml_stride  = static_cast<uint64_t>(kMaxSplits) * cfg_.num_q_heads * T * sizeof(float) * 2ULL;
            const uint64_t acc_stride = static_cast<uint64_t>(kMaxSplits) * cfg_.num_q_heads * T * cfg_.head_dim * sizeof(float);
            std::array<DFlashAttnParams, 16> aps{};
            for (uint32_t b = 0u; b < B; ++b) {
                const SlotKV& sk = kv_slots_[p.slot_idxs[b]];
                const uint32_t win_lo = (p.anchor_pos[b] > (cfg_.sliding_window - 1u))
                                          ? (p.anchor_pos[b] - (cfg_.sliding_window - 1u)) : 0u;
                const uint32_t ctx_lo = std::max(win_lo, sk.valid_pos_lo);
                const uint32_t tot_k  = ((p.anchor_pos[b] + T) > ctx_lo) ? ((p.anchor_pos[b] + T) - ctx_lo) : T;
                const uint32_t n_sp   = (tot_k <= 128u) ? 1u : std::min<uint32_t>(kMaxSplits, ceil_div(tot_k, 128u));

                DFlashAttnParams& ap = aps[b];
                ap.T            = T;
                ap.pos0         = p.anchor_pos[b];
                ap.num_q_heads  = cfg_.num_q_heads;
                ap.num_kv_heads = cfg_.num_kv_heads;
                ap.head_dim     = cfg_.head_dim;
                ap.ring_cap     = kKvRingCap;
                ap.window       = cfg_.sliding_window;
                ap.num_splits   = n_sp;
                ap.attn_scale   = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
                ap.valid_pos_lo = sk.valid_pos_lo;

                const BufferView abufs1[5] = {
                    scratch_q_rot_.view().slice(b * q_stream_bytes, q_stream_bytes),
                    sk.k[l],
                    sk.v[l],
                    scratch_attn_ml_.view().slice(b * ml_stride, ml_stride),
                    scratch_attn_acc_.view().slice(b * acc_stride, acc_stride),
                };
                s.dispatch_threadgroups(pl_attn_s1_, cfg_.num_kv_heads, n_sp, 1,
                                        128, 1, 1, abufs1, 5, &ap, sizeof(ap));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            for (uint32_t b = 0u; b < B; ++b) {
                const BufferView abufs2[3] = {
                    scratch_attn_ml_.view().slice(b * ml_stride, ml_stride),
                    scratch_attn_acc_.view().slice(b * acc_stride, acc_stride),
                    scratch_attn_out_.view().slice(b * q_stream_bytes, q_stream_bytes),
                };
                s.dispatch_threadgroups(pl_attn_comb_, cfg_.num_q_heads, T, 1,
                                        cfg_.head_dim, 1, 1, abufs2, 3, &aps[b], sizeof(aps[b]));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(4);

        // 2g+2h. o_proj + aconv branch 1 + residual -> x_out (+ ss_ws when Phase 9 body active)
        const uint32_t p9_m_stride = (M_tot > 16u && T > 1u && T <= 16u && (16u % T) != 0u)
                                         ? (16u - (16u % T)) : 16u;
        if (use_p9_body) {
            DFlashProjConvNormParams pcp{};
            pcp.M           = M_tot;
            pcp.H           = H;
            pcp.K           = q_dim;
            pcp.has_scales  = 1u;
            pcp.sc_stride   = H;
            pcp.group_shift = (qkvo_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 6u;
            pcp.G           = G;
            pcp.K_conv      = cfg_.conv_kernel_size;
            pcp.seq_len     = T;
            pcp.pack_k      = 0u;
            pcp.eps         = cfg_.rms_norm_eps;
            if (qkvo_prec_ == DFlashWeightPrec::NVFP4_G16) {
                std::memcpy(&pcp.pad0, &lw.o_sc2, sizeof(float));
            }
            const BufferView pbufs[8] = {
                scratch_attn_out_.view(), lw.o_w.view(), lw.o_sc.view(),
                lw.aconv.base_bf16.view(), scratch_dyn_.view(), x_in,
                x_out, scratch_ss_ws_.view(),
            };
            // v0.17.0 / v0.16.0 / v0.15.0 / v0.14.0 / v0.11.0 pure-FP16 NVFP4 o_proj
            if (v017_df_pcn_simt) {
                s.dispatch_threadgroups(pl_v017_pcn_ss_nvfp4_simt_m8_lg8_u4_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (v016_pcn_m8_lg8) {
                s.dispatch_threadgroups(pl_v016_pcn_ss_nvfp4_simt_m8_lg8_u4_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v014_df && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 &&
                       (q_dim % 256u) == 0u && (H % 32u) == 0u && M_tot <= 8u) {
                s.dispatch_threadgroups(pl_v014_pcn_ss_nvfp4_simt_m8_lg8_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (v015_pcn_m32 && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && (q_dim % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v015_pcn_ss_nvfp4_h64_m32_bn32_, ceil_div(H, 32u), ceil_div(M_tot, 32u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (v017_pcn_m64_bn32) {
                pcp.pack_k = v017_pcn_m_stride;
                s.dispatch_threadgroups(pl_v017_pcn_ss_nvfp4_m64_bn32_, ceil_div(H, 32u), ceil_div(M_tot, v017_pcn_m_stride), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v014_df && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 &&
                       (q_dim % 256u) == 0u && M_tot > 32u) {
                s.dispatch_threadgroups(pl_v014_pcn_ss_nvfp4_h64_bn16_u4_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v011_simt_pcn) {
                s.dispatch_threadgroups(pl_v011_pcn_ss_nvfp4_simt_m8_, ceil_div(H, 16u), 1u, 1,
                                        256, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v090_db_pcn && M_tot <= 16u) {
                s.dispatch_threadgroups(pl_pcn_ss_nvfp4_db256_h16_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if ((use_v090_db_pcn || use_v010_db_pcn64) && !use_v012_pcn64 && M_tot > 32u) {
                s.dispatch_threadgroups(pl_pcn_ss_nvfp4_db256_h64_bn16_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v080_fp16) {
                if (M_tot > 32u) {
                    s.dispatch_threadgroups(pl_pcn_ss_nvfp4_h64_bn16_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                            128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
                } else {
                    pcp.pack_k = (p9_m_stride < 16u) ? p9_m_stride : 0u;
                    s.dispatch_threadgroups(pl_pcn_ss_nvfp4_h16_, ceil_div(H, 16u), ceil_div(M_tot, p9_m_stride), 1,
                                            128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
                }
            } else if (!kV070Legacy && qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && has_nvfp4_msplit64_ &&
                M_tot > 32u && (q_dim % 256u) == 0u) {
                s.dispatch_threadgroups(pl_pcn_ss_nvfp4_msplit64_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (qkvo_prec_ == DFlashWeightPrec::NVFP4_G16 && kMultiMPcn && has_nvfp4_multi_m_ &&
                M_tot > 16u && (q_dim % 256u) == 0u) {
                const MetalPipeline& pl_om = (M_tot > 48u) ? pl_pcn_ss_nvfp4_m64_
                                           : ((M_tot > 32u) ? pl_pcn_ss_nvfp4_m48_ : pl_pcn_ss_nvfp4_m32_);
                const uint32_t bm_om = (M_tot > 48u) ? 64u : ((M_tot > 32u) ? 48u : 32u);
                s.dispatch_threadgroups(pl_om, ceil_div(H, 16u), ceil_div(M_tot, bm_om), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else {
                pcp.pack_k = (p9_m_stride < 16u) ? p9_m_stride : 0u;
                const MetalPipeline& pl_o = (qkvo_prec_ == DFlashWeightPrec::NVFP4_G16)
                    ? pl_pcn_ss_nvfp4_
                    : ((qkvo_prec_ == DFlashWeightPrec::INT8)
                        ? pl_pcn_ss_int8_
                        : (((q_dim % 256u) == 0u && pl_proj_conv_res_ss_int4_bk256_.valid())
                           ? pl_proj_conv_res_ss_int4_bk256_
                           : pl_pcn_ss_int4_));
                s.dispatch_threadgroups(pl_o, ceil_div(H, 16u), ceil_div(M_tot, p9_m_stride), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (o_p2_ok && cfg_.conv_kernel_size <= 2u && (q_dim % 128u) == 0u && (H % 32u) == 0u) {
            DFlashProjConvNormParams pcp{};
            pcp.M           = M_tot;
            pcp.H           = H;
            pcp.K           = q_dim;
            pcp.has_scales  = 1u;
            pcp.sc_stride   = H;
            pcp.group_shift = (qkvo_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 6u;
            pcp.G           = G;
            pcp.K_conv      = cfg_.conv_kernel_size;
            pcp.seq_len     = T;
            pcp.pack_k      = 0u;
            pcp.eps         = cfg_.rms_norm_eps;
            const BufferView pbufs[11] = {
                scratch_attn_out_.view(), lw.o_w.view(), lw.o_sc.view(),
                lw.aconv.base_bf16.view(), scratch_dyn_.view(), x_in, lw.ln2.view(),
                x_out, scratch_ss_ws_.view(), scratch_fused_ctr_.view().slice(1024u, 256u),
                scratch_n_.view(),
            };
            const MetalPipeline& pl_o = (qkvo_prec_ == DFlashWeightPrec::INT8) ? pl_proj_conv_norm_int8_ : pl_proj_conv_norm_int4_;
            s.dispatch_threadgroups(pl_o, ceil_div(H, 32u), 1u, 1u, 128, 1, 1, pbufs, 11, &pcp, sizeof(pcp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            const float o_sc2[3] = {lw.o_sc2, lw.o_sc2, lw.o_sc2};
            encode_linear(s, scratch_attn_out_.view(), lw.o_w, lw.o_sc, BufferView{},
                          scratch_o_out_.view(), M_tot, H, q_dim, qkvo_prec_, false, false, 0u, H, o_sc2, H, H);
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            DFlashDynConvParams cp{M_tot, H, G, cfg_.conv_kernel_size, 1u, 1u, T, 0u, cfg_.rms_norm_eps, 0u, 0u, 0u};
            const BufferView bufs[7] = {
                scratch_o_out_.view(), scratch_dyn_.view(), lw.aconv.base_bf16.view(),
                x_in, lw.ln2.view(), x_out, scratch_n_.view(),
            };
            s.dispatch_threadgroups(pl_dyn_conv_res_norm_, M_tot, 1, 1, 256, 1, 1, bufs, 7, &cp, sizeof(cp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(5);

        // 2i. Fused RMSNorm(from ss_ws) + mconv.kernel_projection + mconv branch 0
        if (use_p9_body) {
            const uint32_t kp_p0 = ((n_ss_active & 0xFFFFu) << 8u) | (kp_grp_i4 ? kp_pad0 : 0u);
            DFlashKpConvParams kcp{M_tot, H, G, cfg_.conv_kernel_size, conv_sl, 1u, kp_p0, eps_bits};
            const BufferView bufs[8] = {
                x_out, scratch_ss_ws_.view(), lw.ln2.view(),
                lw.mconv.kp_w.view(), lw.mconv.kp_sc.view(),
                lw.mconv.base_bf16.view(), scratch_dyn_.view(), scratch_c_.view(),
            };
            if (v015_kp_bk768) {
                s.dispatch_threadgroups(pl_v015_ln_kp_int8_8sg_bk768_, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                        256u, 1, 1, bufs, 8, &kcp, sizeof(kcp));
            } else if (use_v012_kp32) {
                s.dispatch_threadgroups(pl_v012_ln_kp_int8_6sg_bk384_half_, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                        192u, 1, 1, bufs, 8, &kcp, sizeof(kcp));
            } else {
                const MetalPipeline& pl_kp = use_v090_8sg_kp
                    ? pl_ln_kp_int8_8sg_bk512_half_
                    : (use_v080_fp16
                        ? pl_ln_kp_int8_direct16_half_
                        : (kp_grp_i4
                            ? pl_ln_kp_int4_g4_
                            : ((!kV070Legacy && M_tot <= 32u && (H % 256u) == 0u && pl_ln_kp_int8_direct16_.valid())
                               ? pl_ln_kp_int8_direct16_
                               : (((H % 256u) == 0u && pl_ln_kp_int8_bk256_.valid()) ? pl_ln_kp_int8_bk256_ : pl_ln_kp_int8_g4_))));
                s.dispatch_threadgroups(pl_kp, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                        use_v090_8sg_kp ? 256u : 128u, 1, 1, bufs, 8, &kcp, sizeof(kcp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if ((H % 64u) == 0u && cfg_.conv_kernel_size <= 2u &&
                   ((kp_grp_i4 && has_int4_g64_nax_) ||
                    (kp_prec_ == DFlashWeightPrec::INT8 && has_kp_int8_))) {
            DFlashKpConvParams kcp{M_tot, H, G, cfg_.conv_kernel_size, conv_sl, 1u, kp_grp_i4 ? kp_pad0 : 0u, 0u};
            const BufferView bufs[6] = {
                scratch_n_.view(), lw.mconv.kp_w.view(), lw.mconv.kp_sc.view(),
                lw.mconv.base_bf16.view(), scratch_dyn_.view(), scratch_c_.view(),
            };
            const MetalPipeline& pl_kp = kp_grp_i4 ? pl_kp_dyn_conv_g64_ : pl_kp_dyn_conv_int8_;
            s.dispatch_threadgroups(pl_kp, ceil_div(G, 4u), ceil_div(M_tot, 16u), 1,
                                    128, 1, 1, bufs, 6, &kcp, sizeof(kcp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            encode_linear(s, scratch_n_.view(), lw.mconv.kp_w, lw.mconv.kp_sc, BufferView{},
                          scratch_dyn_.view(), M_tot, kp_dim, H, kp_prec_, false, false, 0u, kp_dim);
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            DFlashDynConvParams cp{M_tot, H, G, cfg_.conv_kernel_size, 0u, 0u, conv_sl, 0u, 0.0f, 0u, 0u, 0u};
            const BufferView bufs[5] = {
                scratch_n_.view(), scratch_dyn_.view(), lw.mconv.base_bf16.view(),
                scratch_c_.view(), scratch_c_.view(),
            };
            s.dispatch_threadgroups(pl_dyn_conv_, ceil_div(H, 64u), M_tot, 1, 64, 1, 1, bufs, 5, &cp, sizeof(cp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(6);

        // 2j. Fused SwiGLU gate_up -> Fused (down_proj + mconv branch 1 + residual -> x_in + ss_ws)
        if (mlp_prec_ == DFlashWeightPrec::NVFP4_G16 && has_nvfp4_body_ && lw.gu_sc.view().valid()) {
            DFlashNvfp4LinearParams np{M_tot, I, H, I, I, 0u, 0u, 0u, lw.gu_sc2[0], lw.gu_sc2[1], 1.0f, 0.0f};
            const BufferView bufs[4] = {
                scratch_c_.view(), lw.gu_w.view(), lw.gu_sc.view(), scratch_mlp_mid_.view(),
            };
            if (use_v014_df && M_tot <= 16u && (H % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v014_swiglu_nvfp4_h16_3tg_, ceil_div(I, 32u), 1u, 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (v015_swiglu_m32_k2) {
                s.dispatch_threadgroups(pl_v015_swiglu_nvfp4_m32_k2_, ceil_div(I, 32u), ceil_div(M_tot, 32u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (has_v017_batch_spec_ && use_v014_df && M_tot > 64u && M_tot <= kMaxBlockRows && (H % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v017_swiglu_nvfp4_m96_6sg_, ceil_div(I, 32u), 1u, 1,
                                        192, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (use_v014_df && M_tot > 32u && (H % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v014_swiglu_nvfp4_h64_u4_, ceil_div(I, 32u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (use_v012_swiglu32) {
                s.dispatch_threadgroups(pl_swiglu_nvfp4_h32_, ceil_div(I, 32u), ceil_div(M_tot, 32u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (use_v080_fp16) {
                const bool use_h64 = (M_tot > 32u);
                s.dispatch_threadgroups(use_h64 ? pl_swiglu_nvfp4_h64_ : pl_swiglu_nvfp4_h16_,
                                        ceil_div(I, 32u), use_h64 ? ceil_div(M_tot, 64u) : ceil_div(M_tot, 16u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (!kV070Legacy && has_nvfp4_msplit64_ && M_tot > 32u && (H % 128u) == 0u) {
                s.dispatch_threadgroups(pl_swiglu_nvfp4_msplit64_, ceil_div(I, 32u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else if (kMultiMSw && has_nvfp4_multi_m_ && M_tot > 16u && (H % 256u) == 0u) {
                const MetalPipeline& pl_swm = (M_tot > 48u) ? pl_swiglu_nvfp4_m64_
                                            : ((M_tot > 32u) ? pl_swiglu_nvfp4_m48_ : pl_swiglu_nvfp4_m32_);
                const uint32_t bm_swm = (M_tot > 48u) ? 64u : ((M_tot > 32u) ? 48u : 32u);
                s.dispatch_threadgroups(pl_swm, ceil_div(I, 16u), ceil_div(M_tot, bm_swm), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            } else {
                s.dispatch_threadgroups(pl_swiglu_nvfp4_, ceil_div(I, 32u), ceil_div(M_tot, 16u), 1,
                                        128, 1, 1, bufs, 4, &np, sizeof(np));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            const bool sw_i4_grp = ((mlp_prec_ == DFlashWeightPrec::INT4_G64 || mlp_prec_ == DFlashWeightPrec::INT4_G32) &&
                                    has_int4_g64_nax_ && lw.gu_sc.view().valid() &&
                                    (H % ((mlp_prec_ == DFlashWeightPrec::INT4_G32) ? 32u : 64u)) == 0u);
            const bool sw_i4_pr  = (!sw_i4_grp &&
                                    (mlp_prec_ == DFlashWeightPrec::INT4_PERROW ||
                                     mlp_prec_ == DFlashWeightPrec::INT4_G64 ||
                                     mlp_prec_ == DFlashWeightPrec::INT4_G32) &&
                                    has_int4_nax_ && lw.gu_sc.view().valid());
            const bool sw_i8     = (!sw_i4_grp && !sw_i4_pr && mlp_prec_ != DFlashWeightPrec::BF16 && lw.gu_sc.view().valid());
            const uint32_t sw_pad0 = (sw_i4_grp && mlp_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 0u;
            DFlashLinearParams lp{M_tot, I, H, (sw_i4_grp || sw_i4_pr || sw_i8) ? 1u : 0u, 0u, 0u, 0u, sw_pad0};
            const BufferView bufs[4] = {
                scratch_c_.view(), lw.gu_w.view(),
                lw.gu_sc.view().valid() ? lw.gu_sc.view() : scratch_mlp_mid_.view(),
                scratch_mlp_mid_.view(),
            };
            const bool use_dual_sw = sw_i4_grp && !kNoSlimSw && pl_swiglu_int4_bn16_dual_.valid() &&
                                     (I <= 4096u) && ((I % 16u) == 0u);
            const MetalPipeline& pl_sw_i4g = use_dual_sw
                ? pl_swiglu_int4_bn16_dual_
                : ((!kNoSlimSw && pl_swiglu_int4_slim_.valid()) ? pl_swiglu_int4_slim_ : pl_swiglu_int4_g64_);
            const MetalPipeline& pl_sw = sw_i4_grp ? pl_sw_i4g
                                                   : (sw_i4_pr ? pl_swiglu_int4_ : (sw_i8 ? pl_swiglu_int8_ : pl_swiglu_bf16_));
            const uint32_t sw_bn = use_dual_sw ? 16u : 32u;
            s.dispatch_threadgroups(pl_sw, ceil_div(I, sw_bn), ceil_div(M_tot, 16u), 1,
                                    128, 1, 1, bufs, 4, &lp, sizeof(lp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(7);

        const bool is_last = (l + 1u == cfg_.num_layers);
        const bool can_fuse_d = use_p2_pcn && cfg_.conv_kernel_size <= 2u && (I % 128u) == 0u && (H % 32u) == 0u &&
                                lw.down_sc.view().valid() &&
                                (mlp_prec_ == DFlashWeightPrec::INT8 ||
                                 mlp_prec_ == DFlashWeightPrec::INT4_G64 ||
                                 mlp_prec_ == DFlashWeightPrec::INT4_G32);
        if (use_p9_body) {
            DFlashProjConvNormParams pcp{};
            pcp.M           = M_tot;
            pcp.H           = H;
            pcp.K           = I;
            pcp.has_scales  = 1u;
            pcp.sc_stride   = H;
            pcp.group_shift = (mlp_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 6u;
            pcp.G           = G;
            pcp.K_conv      = cfg_.conv_kernel_size;
            pcp.seq_len     = T;
            pcp.pack_k      = 0u;
            pcp.eps         = cfg_.rms_norm_eps;
            if (mlp_prec_ == DFlashWeightPrec::NVFP4_G16) {
                std::memcpy(&pcp.pad0, &lw.down_sc2, sizeof(float));
            }
            const BufferView pbufs[8] = {
                scratch_mlp_mid_.view(), lw.down_w.view(), lw.down_sc.view(),
                lw.mconv.base_bf16.view(), scratch_dyn_.view(), x_out,
                x_in, scratch_ss_ws_.view(),
            };
            if (v017_df_pcn_simt) {
                s.dispatch_threadgroups(pl_v017_pcn_ss_nvfp4_simt_m8_lg8_u4_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (v016_pcn_m8_lg8) {
                s.dispatch_threadgroups(pl_v016_pcn_ss_nvfp4_simt_m8_lg8_u4_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v014_df && mlp_prec_ == DFlashWeightPrec::NVFP4_G16 &&
                       (I % 256u) == 0u && (H % 32u) == 0u && M_tot <= 8u) {
                s.dispatch_threadgroups(pl_v014_pcn_ss_nvfp4_simt_m8_lg8_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (v015_pcn_m32 && mlp_prec_ == DFlashWeightPrec::NVFP4_G16 && (I % 128u) == 0u) {
                s.dispatch_threadgroups(pl_v015_pcn_ss_nvfp4_h64_m32_bn32_, ceil_div(H, 32u), ceil_div(M_tot, 32u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (v017_pcn_m64_bn32) {
                pcp.pack_k = v017_pcn_m_stride;
                s.dispatch_threadgroups(pl_v017_pcn_ss_nvfp4_m64_bn32_, ceil_div(H, 32u), ceil_div(M_tot, v017_pcn_m_stride), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v014_df && mlp_prec_ == DFlashWeightPrec::NVFP4_G16 &&
                       (I % 256u) == 0u && M_tot > 32u) {
                s.dispatch_threadgroups(pl_v014_pcn_ss_nvfp4_h64_bn16_u4_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v011_simt_pcn) {
                s.dispatch_threadgroups(pl_v011_pcn_ss_nvfp4_simt_m8_, ceil_div(H, 16u), 1u, 1,
                                        256, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v090_db_pcn && M_tot <= 16u) {
                s.dispatch_threadgroups(pl_pcn_ss_nvfp4_db256_h16_, ceil_div(H, 16u), 1u, 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if ((use_v090_db_pcn || use_v010_db_pcn64) && !use_v012_pcn64 && M_tot > 32u) {
                s.dispatch_threadgroups(pl_pcn_ss_nvfp4_db256_h64_bn16_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (use_v080_fp16) {
                if (M_tot > 32u) {
                    s.dispatch_threadgroups(pl_pcn_ss_nvfp4_h64_bn16_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                            128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
                } else {
                    pcp.pack_k = (p9_m_stride < 16u) ? p9_m_stride : 0u;
                    s.dispatch_threadgroups(pl_pcn_ss_nvfp4_h16_, ceil_div(H, 16u), ceil_div(M_tot, p9_m_stride), 1,
                                            128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
                }
            } else if (!kV070Legacy && mlp_prec_ == DFlashWeightPrec::NVFP4_G16 && has_nvfp4_msplit64_ &&
                M_tot > 32u && (I % 256u) == 0u) {
                s.dispatch_threadgroups(pl_pcn_ss_nvfp4_msplit64_, ceil_div(H, 16u), ceil_div(M_tot, 64u), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else if (mlp_prec_ == DFlashWeightPrec::NVFP4_G16 && kMultiMPcn && has_nvfp4_multi_m_ &&
                M_tot > 16u && (I % 256u) == 0u) {
                const MetalPipeline& pl_dm = (M_tot > 48u) ? pl_pcn_ss_nvfp4_m64_
                                           : ((M_tot > 32u) ? pl_pcn_ss_nvfp4_m48_ : pl_pcn_ss_nvfp4_m32_);
                const uint32_t bm_dm = (M_tot > 48u) ? 64u : ((M_tot > 32u) ? 48u : 32u);
                s.dispatch_threadgroups(pl_dm, ceil_div(H, 16u), ceil_div(M_tot, bm_dm), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            } else {
                pcp.pack_k = (p9_m_stride < 16u) ? p9_m_stride : 0u;
                const MetalPipeline& pl_d = (mlp_prec_ == DFlashWeightPrec::NVFP4_G16)
                    ? pl_pcn_ss_nvfp4_
                    : ((mlp_prec_ == DFlashWeightPrec::INT8)
                        ? pl_pcn_ss_int8_
                        : (((I % 256u) == 0u && pl_proj_conv_res_ss_int4_bk256_.valid())
                           ? pl_proj_conv_res_ss_int4_bk256_
                           : pl_pcn_ss_int4_));
                s.dispatch_threadgroups(pl_d, ceil_div(H, 16u), ceil_div(M_tot, p9_m_stride), 1,
                                        128, 1, 1, pbufs, 8, &pcp, sizeof(pcp));
            }
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            if (is_last) {
                DFlashNormParams np{M_prop, H, 0u, cfg_.rms_norm_eps, T, K_draft, n_ss_active, M_tot};
                if (!kV070Legacy && has_fp8_nax_direct_ && pl_final_norm_pack_dual_.valid() &&
                    (!kV080Legacy || M_prop > 24u) && (H == 2304u)) {
                    const BufferView dbufs[6] = {
                        x_in, scratch_ss_ws_.view(), final_norm_w_.view(),
                        scratch_h_final_.view(), scratch_h_final_half_.view(), scratch_h_final_scales_.view(),
                    };
                    s.dispatch_threadgroups(pl_final_norm_pack_dual_, M_prop, 1u, 1u,
                                            288, 1, 1, dbufs, 6, &np, sizeof(np));
                    h_final_half_ready_ = true;
                } else {
                    const BufferView nbufs[4] = {
                        x_in, scratch_ss_ws_.view(), final_norm_w_.view(), scratch_h_final_.view(),
                    };
                    s.dispatch_threadgroups(pl_final_norm_pack_, ceil_div(H, 32u), 1u, 1u,
                                            128, 1, 1, nbufs, 4, &np, sizeof(np));
                    h_final_half_ready_ = false;
                }
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
        } else if (can_fuse_d) {
            DFlashProjConvNormParams pcp{};
            pcp.M           = M_tot;
            pcp.H           = H;
            pcp.K           = I;
            pcp.has_scales  = 1u;
            pcp.sc_stride   = H;
            pcp.group_shift = (mlp_prec_ == DFlashWeightPrec::INT4_G32) ? 5u : 6u;
            pcp.G           = G;
            pcp.K_conv      = cfg_.conv_kernel_size;
            pcp.seq_len     = T;
            pcp.pack_k      = is_last ? K_draft : 0u;
            pcp.eps         = cfg_.rms_norm_eps;
            const BufferView pbufs[11] = {
                scratch_mlp_mid_.view(), lw.down_w.view(), lw.down_sc.view(),
                lw.mconv.base_bf16.view(), scratch_dyn_.view(), x_out,
                is_last ? final_norm_w_.view() : layers_[l + 1u].ln1.view(),
                x_in, scratch_ss_ws_.view(), scratch_fused_ctr_.view().slice(1280u, 256u),
                is_last ? scratch_h_final_.view() : scratch_n_.view(),
            };
            const MetalPipeline& pl_d = (mlp_prec_ == DFlashWeightPrec::INT8) ? pl_proj_conv_norm_int8_ : pl_proj_conv_norm_int4_;
            s.dispatch_threadgroups(pl_d, ceil_div(H, 32u), 1u, 1u, 128, 1, 1, pbufs, 11, &pcp, sizeof(pcp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            const float dn_sc2[3] = {lw.down_sc2, lw.down_sc2, lw.down_sc2};
            encode_linear(s, scratch_mlp_mid_.view(), lw.down_w, lw.down_sc, BufferView{},
                          scratch_o_out_.view(), M_tot, H, I, mlp_prec_, false, false, 0u, H, dn_sc2, H, H);
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            DFlashDynConvParams cp{M_tot, H, G, cfg_.conv_kernel_size, 1u, 1u, T,
                                   is_last ? K_draft : 0u, cfg_.rms_norm_eps, 0u, 0u, 0u};
            const BufferView bufs[7] = {
                scratch_o_out_.view(), scratch_dyn_.view(), lw.mconv.base_bf16.view(),
                x_out, is_last ? final_norm_w_.view() : layers_[l + 1u].ln1.view(),
                x_in,  is_last ? scratch_h_final_.view() : scratch_n_.view(),
            };
            s.dispatch_threadgroups(pl_dyn_conv_res_norm_, M_tot, 1, 1, 256, 1, 1, bufs, 7, &cp, sizeof(cp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(8);
    }

    // 4+5+6. Head projection (`sel_proj` + `unembed` + `top16` + `remap` + `cand_select`).
    const QuantWeightView w_head = p.draft_unembed.data.valid() ? p.draft_unembed : select_head_weight();
    const bool using_int4_head = (int4_head_mode_ != 0u && !p.draft_unembed.data.valid() && has_int4_head());
    const uint32_t head_row_stride = using_int4_head
        ? ((int4_head_rows_ > 0u) ? int4_head_rows_ : cfg_.vocab_size_real)
        : w_head.rows;
    const bool using_shortlist_head = (shortlist_vocab_ > 0u) && pl_remap_shortlist_.valid() &&
                                      shortlist_ids_.view().valid() && !p.draft_unembed.data.valid() &&
                                      (head_row_stride == shortlist_vocab_);
    const uint32_t head_vocab = using_shortlist_head ? shortlist_vocab_ : cfg_.vocab_size_real;
    const uint32_t top_chunks = (head_vocab <= 32768u)
        ? std::max<uint32_t>(1u, ceil_div(head_vocab, 2048u))
        : kTop16Chunks;

    bool cand_selected_inline = false;
    const bool use_v013_top16_fast =
        use_v013_df && (tree_cfg == nullptr) &&
        !kV080Legacy && !kV070Legacy && (M_prop > 0u && M_prop <= kMaxBlockRows) &&
        (int4_head_mode_ != 5u);
    {
        DFlashLinearParams lp{M_prop, cfg_.selector_rank, H, 0u, 1u, 0u, 0u, 0u};
        const BufferView bufs[5] = {
            scratch_h_final_.view(), sel_proj_w_.view(),
            scratch_sel_proj_.view(), scratch_sel_proj_.view(), scratch_sel_proj_.view(),
        };
        s.dispatch_threadgroups(pl_lin_bf16_, ceil_div(cfg_.selector_rank, 32u), ceil_div(M_prop, 16u), 1,
                                128, 1, 1, bufs, 5, &lp, sizeof(lp));
    }
    encode_unembed_head(s, scratch_h_final_.view(), w_head, M_prop);
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    df_flush(9);

    // v0.16.0 / v0.17.0: Tier-calibrated c=1 T=0 & B=5..16 DFlash2 survival policy.
    // Preserves T>0 Mode B unbiased F_{s-1}-measurable stopping; respects explicit user env overrides.
    // Rollback: `DYNAMO_NO_V016_SPEC_OPT=1` / `DYNAMO_NO_V017_BATCH_SPEC=1`.
    const char* no_v017_spec_env = std::getenv("DYNAMO_NO_V017_BATCH_SPEC");
    const bool  v017_spec_on     = !(no_v017_spec_env != nullptr && no_v017_spec_env[0] != '\0' &&
                                     std::strcmp(no_v017_spec_env, "0") != 0);
    float    eff_c1_tau  = step_tau_;
    float    eff_c1_cut  = cum_cut_;
    uint32_t eff_c1_mink = min_draft_k_;
    float    eff_b4_tau  = b4_step_tau_;
    float    eff_b4_cut  = b4_cum_cut_;
    float    eff_b16_tau = b16_step_tau_;
    float    eff_b16_cut = b16_cum_cut_;
    if (B <= 1u) {
        const float t0 = p.use_per_stream_sampling ? p.stream_temp[0] : p.temperature;
        const char* no_spec_env = std::getenv("DYNAMO_NO_V016_SPEC_OPT");
        const bool  v016_spec   = !(no_spec_env != nullptr && no_spec_env[0] != '\0' && std::strcmp(no_spec_env, "0") != 0);
        const char* no_v018_c1_env = std::getenv("DYNAMO_NO_V018_C1_SPEC");
        const bool  v018_c1_spec   = !(no_v018_c1_env != nullptr && no_v018_c1_env[0] != '\0' && std::strcmp(no_v018_c1_env, "0") != 0);
        if (v016_spec && t0 == 0.0f) {
            if (!min_k_env_set_) eff_c1_mink = 0u;
            if (target_weight_tier_ == WeightTier::Turbo) {
                if (!tau_env_set_) eff_c1_tau = 0.60f;
                if (!cut_env_set_) eff_c1_cut = 0.45f;
            } else if (!v018_c1_spec && v017_spec_on && target_weight_tier_ == WeightTier::P12) {
                if (!tau_env_set_) eff_c1_tau = 0.55f;
                if (!cut_env_set_) eff_c1_cut = 0.40f;
            } else if (!v018_c1_spec && v017_spec_on && target_weight_tier_ == WeightTier::EXL3) {
                if (!tau_env_set_) eff_c1_tau = 0.70f;
                if (!cut_env_set_) eff_c1_cut = 0.55f;
            }
        }
    } else if (B >= 5u && v017_spec_on) {
        // Paired-ABBA calibrated B=5..16 dynamic K<=4 R<=64 survival thresholds (Turbo stays 0.50/0.35).
        if (target_weight_tier_ == WeightTier::P12 || target_weight_tier_ == WeightTier::EXL3) {
            if (!b16_tau_env_set_) eff_b16_tau = 0.60f;
            if (!b16_cut_env_set_) eff_b16_cut = 0.45f;
        }
    }

    // 5. Fast Top-16 Extraction on raw logits (+ fused CandidateSelector when enabled -> 2 -> 1 disp!)
    {
        DFlashTop16Params tp{head_vocab, M_prop, top_chunks, head_row_stride};
        const QuantWeightView& refine_fp8 = using_shortlist_head ? shortlist_fp8_head_ : target_fp8_head_;
        bool remapped_inline = false;
        if (use_v013_top16_fast) {
            const BufferView bufs1[3] = {
                scratch_base_logits_.view(),
                scratch_s1_ids_.view(),
                scratch_s1_vals_.view(),
            };
            s.dispatch_threadgroups(pl_v013_topk16_s1_fast_bf16_, top_chunks, M_prop, 1,
                                    256, 1, 1, bufs1, 3, &tp, sizeof(tp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            const bool want_probs = ((p.use_per_stream_sampling || (B > 1u && p.temperature > 0.0f)) && has_cand_probs_batch_) ||
                                    (p.temperature > 0.0f && has_cand_probs_);
            DFlashTop16CandParams fp{};
            fp.vocab_size       = head_vocab;
            fp.num_rows         = M_prop;
            fp.num_chunks       = using_shortlist_head ? (top_chunks | 0x80000000u) : top_chunks;
            fp.row_stride       = head_row_stride;
            fp.K_draft          = K_draft;
            fp.top_k            = cfg_.selector_top_k;
            fp.rank             = cfg_.selector_rank;
            fp.batch_count      = B;
            fp.out_stride       = K_draft;
            fp.eos_token_id     = kTokEos;
            fp.ignore_eos_mask  = p.ignore_eos_mask;
            fp.min_draft_k      = (B > 1u && !min_k_env_set_)
                                    ? ((batch_policy_legacy_ && B <= 4u) ? 1u : 0u)
                                    : eff_c1_mink;
            fp.vocab_cb         = cfg_.vocab_size_padded;
            fp.write_cand_probs = want_probs ? 1u : 0u;
            fp.softcap          = cfg_.after_correction ? cfg_.softcap : 0.0f;
            fp.step_tau         = (B <= 1u) ? eff_c1_tau : ((B <= 4u) ? eff_b4_tau : eff_b16_tau);
            fp.cum_cut          = (B <= 1u) ? eff_c1_cut : ((B <= 4u) ? eff_b4_cut : eff_b16_cut);
            for (uint32_t b = 0u; b < B; ++b) {
                const float    tb = p.use_per_stream_sampling ? p.stream_temp[b] : p.temperature;
                const uint64_t sb = p.use_per_stream_sampling ? p.stream_seed[b] : p.rng_seed;
                fp.anchor_pos[b]  = p.anchor_pos[b];
                fp.stream_temp[b] = tb;
                fp.seed_lo[b]     = static_cast<uint32_t>(sb & 0xFFFFFFFFULL);
                fp.seed_hi[b]     = static_cast<uint32_t>(sb >> 32);
            }
            if (has_v017_batch_spec_ && B > 1u && v017_spec_on) {
                const BufferView s2bufs14[14] = {
                    scratch_s1_ids_.view(),
                    scratch_s1_vals_.view(),
                    scratch_cand_ids_.view(),
                    scratch_cand_base_.view(),
                    using_shortlist_head ? shortlist_ids_.view() : scratch_cand_ids_.view(),
                    scratch_sel_proj_.view(),
                    sel_pred_cb_.view(),
                    sel_succ_cb_.view(),
                    scratch_anchor_id_.view(),
                    p.out_draft_ids,
                    p.out_draft_probs,
                    p.out_draft_k,
                    scratch_cand_probs_.view(),
                    scratch_draft_cum_.view(),
                };
                s.dispatch_threadgroups(pl_v017_top16_s2_remap_cand_batch_, B, 1u, 1u,
                                        256, 1, 1, s2bufs14, 14, &fp, sizeof(fp));
            } else {
                const BufferView s2bufs[13] = {
                    scratch_s1_ids_.view(),
                    scratch_s1_vals_.view(),
                    scratch_cand_ids_.view(),
                    scratch_cand_base_.view(),
                    using_shortlist_head ? shortlist_ids_.view() : scratch_cand_ids_.view(),
                    scratch_sel_proj_.view(),
                    sel_pred_cb_.view(),
                    sel_succ_cb_.view(),
                    scratch_anchor_id_.view(),
                    p.out_draft_ids,
                    p.out_draft_probs,
                    p.out_draft_k,
                    scratch_cand_probs_.view(),
                };
                s.dispatch_threadgroups(pl_v013_top16_s2_remap_cand_batch_, B, 1u, 1u,
                                        256, 1, 1, s2bufs, 13, &fp, sizeof(fp));
            }
            remapped_inline      = using_shortlist_head;
            cand_selected_inline = true;
        } else if (int4_head_mode_ == 5u && !p.draft_unembed.data.valid() &&
            refine_fp8.data.valid() && pl_top64_fp8_refine_fused_.valid()) {
            struct alignas(4) DFlashTop64RefineParams {
                uint32_t vocab_size;
                uint32_t num_rows;
                uint32_t num_chunks;
                uint32_t row_stride;
                uint32_t K;
                uint32_t fp8_scale_stride;
                float    fp8_scalar_scale;
                uint32_t coarse_k;
            };
            DFlashTop64RefineParams rp{};
            rp.vocab_size       = head_vocab;
            rp.num_rows         = M_prop;
            rp.num_chunks       = top_chunks;
            rp.row_stride       = head_row_stride;
            rp.K                = H;
            rp.fp8_scale_stride = refine_fp8.scales.valid()
                ? ((refine_fp8.scales.size >= static_cast<uint64_t>(head_vocab) * sizeof(float)) ? 1u : 0u)
                : 2u;
            rp.fp8_scalar_scale = 1.0f;
            static const uint32_t kCoarseK = []() -> uint32_t {
                if (const char* s = std::getenv("DYNAMO_DFLASH_COARSE_K")) {
                    return std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(s, nullptr, 10)), 16u, 128u);
                }
                return 64u;
            }();
            rp.coarse_k         = kCoarseK;
            const BufferView rbufs[9] = {
                scratch_base_logits_.view(),
                scratch_h_final_.view(),
                refine_fp8.data,
                refine_fp8.scales.valid() ? refine_fp8.scales : refine_fp8.data,
                scratch_s1_ids_.view(),
                scratch_s1_vals_.view(),
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
                scratch_fused_ctr_.view().slice(0u, 256u),
            };
            s.dispatch_threadgroups(pl_top64_fp8_refine_fused_, top_chunks, M_prop, 1,
                                    256, 1, 1, rbufs, 9, &rp, sizeof(rp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (!kV080Legacy && !kV070Legacy && tree_cfg == nullptr &&
                   pl_top16_remap_cand_fused_.valid() && M_prop <= 64u && (top_chunks * M_prop) <= 1024u) {
            const bool want_probs = ((p.use_per_stream_sampling || (B > 1u && p.temperature > 0.0f)) && has_cand_probs_batch_) ||
                                    (p.temperature > 0.0f && has_cand_probs_);
            DFlashTop16CandParams fp{};
            fp.vocab_size       = head_vocab;
            fp.num_rows         = M_prop;
            fp.num_chunks       = using_shortlist_head ? (top_chunks | 0x80000000u) : top_chunks;
            fp.row_stride       = head_row_stride;
            fp.K_draft          = K_draft;
            fp.top_k            = cfg_.selector_top_k;
            fp.rank             = cfg_.selector_rank;
            fp.batch_count      = B;
            fp.out_stride       = K_draft;
            fp.eos_token_id     = kTokEos;
            fp.ignore_eos_mask  = p.ignore_eos_mask;
            fp.min_draft_k      = (B > 1u && !min_k_env_set_)
                                    ? ((batch_policy_legacy_ && B <= 4u) ? 1u : 0u)
                                    : eff_c1_mink;
            fp.vocab_cb         = cfg_.vocab_size_padded;
            fp.write_cand_probs = want_probs ? 1u : 0u;
            fp.softcap          = cfg_.after_correction ? cfg_.softcap : 0.0f;
            fp.step_tau         = (B <= 1u) ? eff_c1_tau : ((B <= 4u) ? eff_b4_tau : eff_b16_tau);
            fp.cum_cut          = (B <= 1u) ? eff_c1_cut : ((B <= 4u) ? eff_b4_cut : eff_b16_cut);
            for (uint32_t b = 0u; b < B; ++b) {
                const float    tb = p.use_per_stream_sampling ? p.stream_temp[b] : p.temperature;
                const uint64_t sb = p.use_per_stream_sampling ? p.stream_seed[b] : p.rng_seed;
                fp.anchor_pos[b]  = p.anchor_pos[b];
                fp.stream_temp[b] = tb;
                fp.seed_lo[b]     = static_cast<uint32_t>(sb & 0xFFFFFFFFULL);
                fp.seed_hi[b]     = static_cast<uint32_t>(sb >> 32);
            }
            if (use_v012_head_b8) {
                const BufferView bufs1[3] = {
                    scratch_base_logits_.view(),
                    scratch_s1_ids_.view(),
                    scratch_s1_vals_.view(),
                };
                s.dispatch_threadgroups(pl_top16_s1_, top_chunks, M_prop, 1,
                                        256, 1, 1, bufs1, 3, &tp, sizeof(tp));
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView s2bufs[13] = {
                    scratch_s1_ids_.view(),
                    scratch_s1_vals_.view(),
                    scratch_cand_ids_.view(),
                    scratch_cand_base_.view(),
                    using_shortlist_head ? shortlist_ids_.view() : scratch_cand_ids_.view(),
                    scratch_sel_proj_.view(),
                    sel_pred_cb_.view(),
                    sel_succ_cb_.view(),
                    scratch_anchor_id_.view(),
                    p.out_draft_ids,
                    p.out_draft_probs,
                    p.out_draft_k,
                    scratch_cand_probs_.view(),
                };
                s.dispatch_threadgroups(pl_v012_top16_s2_remap_cand_batch_, B, 1u, 1u,
                                        256, 1, 1, s2bufs, 13, &fp, sizeof(fp));
            } else {
                const BufferView fbufs[15] = {
                    scratch_base_logits_.view(),
                    scratch_s1_ids_.view(),
                    scratch_s1_vals_.view(),
                    scratch_cand_ids_.view(),
                    scratch_cand_base_.view(),
                    scratch_fused_ctr_.view().slice(0u, 384u),
                    using_shortlist_head ? shortlist_ids_.view() : scratch_cand_ids_.view(),
                    scratch_sel_proj_.view(),
                    sel_pred_cb_.view(),
                    sel_succ_cb_.view(),
                    scratch_anchor_id_.view(),
                    p.out_draft_ids,
                    p.out_draft_probs,
                    p.out_draft_k,
                    scratch_cand_probs_.view(),
                };
                s.dispatch_threadgroups(pl_top16_remap_cand_fused_, top_chunks, M_prop, 1,
                                        256, 1, 1, fbufs, 15, &fp, sizeof(fp));
            }
            remapped_inline      = using_shortlist_head;
            cand_selected_inline = true;
        } else if (!kV070Legacy && pl_top16_fused_remap_.valid() &&
                   M_prop <= 64u && (top_chunks * M_prop) <= 1024u) {
            DFlashTop16Params tpr = tp;
            if (using_shortlist_head) tpr.num_chunks |= 0x80000000u;
            const BufferView fbufs[7] = {
                scratch_base_logits_.view(),
                scratch_s1_ids_.view(),
                scratch_s1_vals_.view(),
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
                scratch_fused_ctr_.view().slice(0u, 256u),
                using_shortlist_head ? shortlist_ids_.view() : scratch_cand_ids_.view(),
            };
            s.dispatch_threadgroups(pl_top16_fused_remap_, top_chunks, M_prop, 1,
                                    256, 1, 1, fbufs, 7, &tpr, sizeof(tpr));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            remapped_inline = using_shortlist_head;
        } else if (((kPass2Mask & 2u) != 0u) && has_pass2_fused_ &&
                   (M_prop < 8u) && ((top_chunks * M_prop) < 128u)) {
            const BufferView fbufs[6] = {
                scratch_base_logits_.view(),
                scratch_s1_ids_.view(),
                scratch_s1_vals_.view(),
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
                scratch_fused_ctr_.view().slice(0u, 256u),
            };
            s.dispatch_threadgroups(pl_top16_fused_, top_chunks, M_prop, 1,
                                    256, 1, 1, fbufs, 6, &tp, sizeof(tp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            const BufferView bufs1[3] = {
                scratch_base_logits_.view(),
                scratch_s1_ids_.view(),
                scratch_s1_vals_.view(),
            };
            s.dispatch_threadgroups(pl_top16_s1_, top_chunks, M_prop, 1,
                                    256, 1, 1, bufs1, 3, &tp, sizeof(tp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);

            const BufferView bufs2[4] = {
                scratch_s1_ids_.view(),
                scratch_s1_vals_.view(),
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
            };
            s.dispatch_threadgroups(pl_top16_s2_, M_prop, 1, 1,
                                    256, 1, 1, bufs2, 4, &tp, sizeof(tp));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }

        if (using_shortlist_head && !remapped_inline) {
            const uint32_t cnt = M_prop * cfg_.selector_top_k;
            const uint32_t rp_u2[2] = {cnt, shortlist_vocab_};
            const BufferView rmbufs[2] = {scratch_cand_ids_.view(), shortlist_ids_.view()};
            s.dispatch_threadgroups(pl_remap_shortlist_, ceil_div(cnt, 128u), 1u, 1u,
                                    128u, 1u, 1u, rmbufs, 2u, rp_u2, sizeof(rp_u2));
            s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        df_flush(10);
    }

    // 6. Parallel B-stream CandidateSelector or Adaptive Multi-Branch Tree Builder (`after_correction` softcap-30)
    if (cand_selected_inline) {
        // Completed inline inside `dflash_topk16_remap_cand_select_fused` (2 -> 1 disp, exact 0-bit-diff!).
    } else if (tree_cfg != nullptr && B == 1u && has_tree_build_) {
        DFlashTreeBuildParams tp{};
        tp.K_draft          = K_draft;
        tp.max_tree_rows    = std::clamp<uint32_t>(tree_cfg->max_tree_rows, 2u, 16u);
        tp.top_k            = cfg_.selector_top_k;
        tp.rank             = cfg_.selector_rank;
        tp.anchor_pos       = p.anchor_pos[0];
        tp.seed_lo          = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
        tp.seed_hi          = static_cast<uint32_t>(p.rng_seed >> 32);
        tp.eos_token_id     = kTokEos;
        tp.ignore_eos       = (p.ignore_eos_mask & 1u);
        tp.tree_enabled     = tree_cfg->tree_enabled ? 1u : 0u;
        tp.vocab_cb         = cfg_.vocab_size_padded;
        tp.min_draft_k      = eff_c1_mink;
        tp.softcap          = cfg_.after_correction ? cfg_.softcap : 0.0f;
        tp.temperature      = p.temperature;
        tp.step_tau         = eff_c1_tau;
        tp.cum_cut          = eff_c1_cut;
        tp.tau_branch_top1  = tree_cfg->tau_branch_top1;
        tp.tau_alt          = tree_cfg->tau_alt;
        tp.tau_alt3         = tree_cfg->tau_alt3;
        tp.tau_branch_path  = tree_cfg->tau_branch_path;
        tp.tau_branch_path3 = tree_cfg->tau_branch_path3;
        tp.tau_ext_step     = tree_cfg->tau_ext_step;
        tp.tau_ext_path     = tree_cfg->tau_ext_path;
        tp.max_branch_s     = tree_cfg->max_branch_s;
        tp.max_branch_depth = tree_cfg->max_branch_depth;

        const BufferView bufs[12] = {
            scratch_cand_ids_.view(),
            scratch_cand_base_.view(),
            scratch_sel_proj_.view(),
            sel_pred_cb_.view(),
            sel_succ_cb_.view(),
            scratch_anchor_id_.view(),
            p.out_draft_ids,
            p.out_draft_probs,
            p.out_draft_k,
            scratch_tree_out_.view(),
            scratch_tree_cand_ids_.view(),
            scratch_tree_cand_probs_.view(),
        };
        s.dispatch_threadgroups(pl_tree_build_, 1u, 1u, 1u, 256u, 1u, 1u, bufs, 12u, &tp, sizeof(tp));
    } else if ((p.use_per_stream_sampling || (B > 1u && p.temperature > 0.0f)) && has_cand_probs_batch_) {
        DFlashSelectorBatchParams bp{};
        bp.K_draft         = K_draft;
        bp.top_k           = cfg_.selector_top_k;
        bp.rank            = cfg_.selector_rank;
        bp.batch_count     = B;
        bp.out_stride      = K_draft;
        bp.eos_token_id    = kTokEos;
        bp.ignore_eos_mask = p.ignore_eos_mask;
        bp.min_draft_k     = (B > 1u && !min_k_env_set_)
                                ? ((batch_policy_legacy_ && B <= 4u) ? 1u : 0u)
                                : eff_c1_mink;
        bp.vocab_cb        = cfg_.vocab_size_padded;
        bp.softcap         = cfg_.after_correction ? cfg_.softcap : 0.0f;
        bp.step_tau        = (B <= 1u) ? eff_c1_tau : ((B <= 4u) ? eff_b4_tau : eff_b16_tau);
        bp.cum_cut         = (B <= 1u) ? eff_c1_cut : ((B <= 4u) ? eff_b4_cut : eff_b16_cut);
        for (uint32_t b = 0u; b < B; ++b) {
            const float    tb = p.use_per_stream_sampling ? p.stream_temp[b] : p.temperature;
            const uint64_t sb = p.use_per_stream_sampling ? p.stream_seed[b] : p.rng_seed;
            bp.anchor_pos[b]  = p.anchor_pos[b];
            bp.stream_temp[b] = tb;
            bp.seed_lo[b]     = static_cast<uint32_t>(sb & 0xFFFFFFFFULL);
            bp.seed_hi[b]     = static_cast<uint32_t>(sb >> 32);
        }
        const BufferView bufs[10] = {
            scratch_cand_ids_.view(),
            scratch_cand_base_.view(),
            scratch_sel_proj_.view(),
            sel_pred_cb_.view(),
            sel_succ_cb_.view(),
            scratch_anchor_id_.view(),
            p.out_draft_ids,
            p.out_draft_probs,
            p.out_draft_k,
            scratch_cand_probs_.view(),
        };
        s.dispatch_threadgroups(pl_cand_select_probs_batch_, B, 1, 1, 256, 1, 1, bufs, 10, &bp, sizeof(bp));
    } else {
        DFlashSelectorParams sp{};
        sp.K_draft      = K_draft;
        sp.top_k        = cfg_.selector_top_k;
        sp.rank         = cfg_.selector_rank;
        sp.anchor_pos   = p.anchor_pos[0];
        sp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
        sp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
        sp.eos_token_id = kTokEos;
        sp.ignore_eos   = p.ignore_eos_mask;
        sp.softcap      = cfg_.after_correction ? cfg_.softcap : 0.0f;
        sp.temperature  = p.temperature;
        sp.batch_count  = B;
        sp.out_stride   = K_draft;
        for (uint32_t b = 0u; b < std::min(B, 4u); ++b) sp.anchor_pos4[b] = p.anchor_pos[b];
        sp.step_tau     = (B <= 1u) ? eff_c1_tau : ((B <= 4u) ? eff_b4_tau : eff_b16_tau);
        sp.cum_cut      = (B <= 1u) ? eff_c1_cut : ((B <= 4u) ? eff_b4_cut : eff_b16_cut);
        sp.min_draft_k  = (B > 1u && !min_k_env_set_)
                            ? ((batch_policy_legacy_ && B <= 4u) ? 1u : 0u)
                            : eff_c1_mink;
        sp.vocab_cb     = cfg_.vocab_size_padded;

        if (p.temperature > 0.0f && has_cand_probs_) {
            const BufferView bufs[10] = {
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
                scratch_sel_proj_.view(),
                sel_pred_cb_.view(),
                sel_succ_cb_.view(),
                scratch_anchor_id_.view(),
                p.out_draft_ids,
                p.out_draft_probs,
                p.out_draft_k,
                scratch_cand_probs_.view(),
            };
            s.dispatch_threadgroups(pl_cand_select_probs_, B, 1, 1, 256, 1, 1, bufs, 10, &sp, sizeof(sp));
        } else {
            const BufferView bufs[9] = {
                scratch_cand_ids_.view(),
                scratch_cand_base_.view(),
                scratch_sel_proj_.view(),
                sel_pred_cb_.view(),
                sel_succ_cb_.view(),
                scratch_anchor_id_.view(),
                p.out_draft_ids,
                p.out_draft_probs,
                p.out_draft_k,
            };
            s.dispatch_threadgroups(pl_cand_select_, B, 1, 1, 256, 1, 1, bufs, 9, &sp, sizeof(sp));
        }
    }
    df_flush(11);
    if (prof_df) {
        double tot_us = 0.0;
        for (double u : df_us) tot_us += u;
        std::fprintf(stderr,
            "[DYNAMO_PROFILE_DFLASH M=%u K=%u] build=%.0fus kp_a=%.0fus(%u) qkv=%.0fus(%u) rope=%.0fus(%u) "
            "attn=%.0fus(%u) o_conv=%.0fus(%u) kp_m=%.0fus(%u) swiglu=%.0fus(%u) dn_conv=%.0fus(%u) "
            "sel_head=%.0fus(%u) top16=%.0fus(%u) cand=%.0fus(%u) SUM=%.3fms\n",
            M_tot, K_draft, df_us[0], df_us[1], df_disp[1], df_us[2], df_disp[2], df_us[3], df_disp[3],
            df_us[4], df_disp[4], df_us[5], df_disp[5], df_us[6], df_disp[6], df_us[7], df_disp[7],
            df_us[8], df_disp[8], df_us[9], df_disp[9], df_us[10], df_disp[10], df_us[11], df_disp[11],
            tot_us * 1e-3);
    }
}

} // namespace dynamo::inkling2

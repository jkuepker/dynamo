#pragma once

// tests/qwen4/qwen4_df_fixture.hpp — tiny BF16 DFlash2 drafter writer shared by test_qwen4_dflash (G0 kernel
// parity) and test_qwen4_forward (P1a engine parity). Writes `model.safetensors` + `config.json` in the RadixArk
// `DFlash2DraftModel` layout (the names Qwen4DFlash2::load_bf16 resolves), deterministic in `seed`.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace qwen4_df_fixture {

struct TinyDrafterSpec {
    uint32_t              hidden = 256;         // == target hidden (x0 = target embeddings)
    uint32_t              target_hidden = 256;  // per-tap width
    uint32_t              vocab = 640;          // == target vocab (codebook rows)
    uint32_t              layers = 2;
    uint32_t              heads = 2;            // head_dim is fixed at 128
    uint32_t              kv_heads = 1;
    uint32_t              inter = 512;
    uint32_t              rank = 16;            // selector rank (% 4)
    std::vector<uint32_t> taps;                 // target_layer_ids
    int32_t               mask_id = 639;
    std::string           target_sha;           // dflash pairing key ("" => no key)
    uint64_t              seed = 1;
    bool                  gemma_norm = false;   // must be rejected when true
};

inline uint64_t df_splitmix(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline uint16_t df_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Uniform in [center - amp, center + amp], BF16.
inline std::vector<uint16_t> df_rand(uint64_t* s, size_t n, float amp, float center = 0.0f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        const double u = double(df_splitmix(s) >> 11) * (1.0 / 9007199254740992.0);
        v[i] = df_bf16(center + amp * float(2.0 * u - 1.0));
    }
    return v;
}

inline std::string df_config_json(const TinyDrafterSpec& s) {
    std::string taps;
    for (size_t i = 0; i < s.taps.size(); ++i) taps += (i ? "," : "") + std::to_string(s.taps[i]);
    std::string j = "{\n";
    j += "  \"architectures\": [\"DFlash2DraftModel\"],\n";
    j += "  \"hidden_size\": " + std::to_string(s.hidden) + ",\n";
    j += "  \"num_hidden_layers\": " + std::to_string(s.layers) + ",\n";
    j += "  \"num_attention_heads\": " + std::to_string(s.heads) + ",\n";
    j += "  \"num_key_value_heads\": " + std::to_string(s.kv_heads) + ",\n";
    j += "  \"head_dim\": 128,\n";
    j += "  \"intermediate_size\": " + std::to_string(s.inter) + ",\n";
    j += "  \"vocab_size\": " + std::to_string(s.vocab) + ",\n";
    j += "  \"rope_theta\": 10000000,\n  \"rms_norm_eps\": 1e-06,\n  \"sliding_window\": 2048,\n";
    j += std::string("  \"use_gemma_norm\": ") + (s.gemma_norm ? "true" : "false") + ",\n";
    j += "  \"is_causal\": true,\n  \"partial_rotary_factor\": 1.0,\n";
    if (!s.target_sha.empty()) j += "  \"target_config_sha256\": \"" + s.target_sha + "\",\n";
    j += "  \"dflash_config\": {\"block_size\": 8, \"conv_kernel_size\": 2, \"conv_group_size\": 16, ";
    j += "\"selector_rank\": " + std::to_string(s.rank) + ", \"selector_top_k\": 16, ";
    j += "\"mask_token_id\": " + std::to_string(s.mask_id) + ", \"target_layer_ids\": [" + taps + "], ";
    j += "\"final_logit_softcapping\": null}\n}\n";
    return j;
}

// Writes dir/model.safetensors + dir/config.json (dir must exist). Returns false on I/O failure.
inline bool write_tiny_drafter(const std::string& dir, const TinyDrafterSpec& s) {
    const uint32_t H = s.hidden, hd = 128, qd = s.heads * hd, kvd = s.kv_heads * hd, I = s.inter;
    const uint32_t G = H / 16, kp = 2u * 2u * G, ntap = static_cast<uint32_t>(s.taps.size());
    uint64_t rng = s.seed * 0x2545F4914F6CDD1Dull + 7;
    struct T {
        std::string           name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> data;
    };
    std::vector<T> ts;
    auto lin = [&](const std::string& n, uint32_t rows, uint32_t cols) {
        ts.push_back({n, {rows, cols}, df_rand(&rng, size_t(rows) * cols, 1.0f / std::sqrt(float(cols)))});
    };
    auto vec = [&](const std::string& n, std::vector<uint64_t> shape, size_t count, float amp, float center) {
        ts.push_back({n, std::move(shape), df_rand(&rng, count, amp, center)});
    };
    lin("fc.weight", H, ntap * s.target_hidden);
    vec("hidden_norm.weight", {H}, H, 0.1f, 1.0f);
    vec("norm.weight", {H}, H, 0.1f, 1.0f);
    lin("candidate_selector.hidden_projection.weight", s.rank, H);
    vec("candidate_selector.predecessor_codebook", {s.vocab, s.rank}, size_t(s.vocab) * s.rank, 0.5f, 0.0f);
    vec("candidate_selector.successor_codebook", {s.vocab, s.rank}, size_t(s.vocab) * s.rank, 0.5f, 0.0f);
    for (uint32_t l = 0; l < s.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        vec(p + "input_layernorm.weight", {H}, H, 0.1f, 1.0f);
        vec(p + "post_attention_layernorm.weight", {H}, H, 0.1f, 1.0f);
        vec(p + "self_attn.q_norm.weight", {hd}, hd, 0.1f, 1.0f);
        vec(p + "self_attn.k_norm.weight", {hd}, hd, 0.1f, 1.0f);
        vec(p + "attention_conv.base_kernel", {2, 2, H}, size_t(4) * H, 0.5f, 0.0f);
        vec(p + "mlp_conv.base_kernel", {2, 2, H}, size_t(4) * H, 0.5f, 0.0f);
        lin(p + "self_attn.q_proj.weight", qd, H);
        lin(p + "self_attn.k_proj.weight", kvd, H);
        lin(p + "self_attn.v_proj.weight", kvd, H);
        lin(p + "self_attn.o_proj.weight", H, qd);
        lin(p + "mlp.gate_proj.weight", I, H);
        lin(p + "mlp.up_proj.weight", I, H);
        lin(p + "mlp.down_proj.weight", H, I);
        lin(p + "attention_conv.kernel_projection.weight", kp, H);
        lin(p + "mlp_conv.kernel_projection.weight", kp, H);
    }
    // Header with 8-byte aligned tensor offsets (data section starts 8-aligned after the padded header).
    std::string hdr = "{";
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (size_t i = 0; i < ts.size(); ++i) {
        const uint64_t bytes = uint64_t(ts[i].data.size()) * 2u;
        std::string sh;
        for (size_t d = 0; d < ts[i].shape.size(); ++d) sh += (d ? "," : "") + std::to_string(ts[i].shape[d]);
        hdr += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[" + sh +
               "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        offs.push_back(off);
        off += (bytes + 7u) & ~uint64_t(7);
    }
    hdr += "}";
    while ((8u + hdr.size()) % 8u != 0) hdr += ' ';
    std::FILE* f = std::fopen((dir + "/model.safetensors").c_str(), "wb");
    if (f == nullptr) return false;
    const uint64_t hlen = hdr.size();
    bool ok = std::fwrite(&hlen, 8, 1, f) == 1 && std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    uint64_t pos = 0;
    static const uint8_t zeros[8] = {};
    for (size_t i = 0; i < ts.size() && ok; ++i) {
        if (offs[i] > pos) ok = std::fwrite(zeros, 1, size_t(offs[i] - pos), f) == size_t(offs[i] - pos);
        const size_t bytes = ts[i].data.size() * 2u;
        ok = ok && std::fwrite(ts[i].data.data(), 1, bytes, f) == bytes;
        pos = offs[i] + bytes;
    }
    ok = (std::fclose(f) == 0) && ok;
    std::FILE* c = std::fopen((dir + "/config.json").c_str(), "wb");
    if (c == nullptr) return false;
    const std::string js = df_config_json(s);
    ok = std::fwrite(js.data(), 1, js.size(), c) == js.size() && ok;
    return (std::fclose(c) == 0) && ok;
}

}  // namespace qwen4_df_fixture

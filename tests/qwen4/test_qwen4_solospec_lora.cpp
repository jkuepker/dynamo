// tests/qwen4/test_qwen4_solospec_lora.cpp — Phase T SoloSpec row-selective LoRA suite:
//   * CPU : /solospec/ JSON parse + validation, `.dynamo` v2 adapter bundle pairing (SHA-256) checks
//   * GPU : bundle load/negative loads, skip_layers no-op, qw4_lora_down_bf16 + qw4_lora_up_add_bf16 vs FP64 across
//           rank {32,64,128} x rows {1,8,16} x row_start {0,3,5} (rows [0,row_start) and the tail 0-bit untouched,
//           x rows [0,row_start) = NaN never read), exact stage-2 FP32 emulation, rows-exactness (R-row == 1-row),
//           NaN propagation isolation and zero (scale = 0 / B = 0) identity properties.
// ctest registers this without `--gpu`, so the GPU checks run unconditionally (exit 77 only without a Metal GPU).

#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_solospec_lora.hpp"

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "format/fitq_container.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace dynamo;
using namespace dynamo::qwen4;

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        ++g_checks;                                                                       \
        const Status _s = (expr);                                                         \
        if (!_s.ok()) {                                                                   \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                         _s.message.c_str());                                             \
        }                                                                                 \
    } while (0)

uint16_t f2bf(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf2f(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

constexpr uint16_t kBf16Nan = 0x7FC0u;

// ---------------------------------------------------------------------------------------------------------
// Synthetic `.dynamo` v2 adapter bundle writer (local copy of the NAX-Draft-16 test writer; lanes cannot share).
// ---------------------------------------------------------------------------------------------------------
struct TensorSpec {
    std::string           name;
    std::vector<uint64_t> shape;
    std::vector<uint16_t> bf; // BF16 payload
};

uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

void write_bundle(const std::string& path, const std::vector<TensorSpec>& items, const std::string& json) {
    const uint64_t table_off = kDynamoHeaderBytes;
    const uint64_t table_bytes = uint64_t(items.size()) * kDynamoTensorDescBytes;
    const uint64_t json_off = table_off + table_bytes;
    const uint64_t data_off = align_up_u64(json_off + json.size(), kDynamoPageAlign);

    std::vector<DynamoTensorDesc> descs(items.size());
    uint64_t cursor = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        DynamoTensorDesc& d = descs[i];
        std::memset(&d, 0, sizeof(d));
        std::strncpy(d.name, items[i].name.c_str(), kDynamoNameMax - 1u);
        d.dtype = static_cast<uint16_t>(DType::BF16);
        d.quant_kind = static_cast<uint16_t>(QuantKind::None);
        d.ndim = static_cast<uint8_t>(items[i].shape.size());
        d.scalar_scale = 1.0f;
        for (size_t s = 0; s < items[i].shape.size(); ++s) d.shape[s] = items[i].shape[s];
        cursor = align_up_u64(cursor, 128u);
        d.data_offset = cursor;
        d.byte_length = items[i].bf.size() * 2u;
        cursor += d.byte_length;
    }
    const uint64_t data_bytes = align_up_u64(cursor, kDynamoPageAlign);
    const uint64_t total_bytes = data_off + data_bytes;

    DynamoHeader hdr{};
    std::memcpy(hdr.magic, kDynamoMagic, 8);
    hdr.format_version = kDynamoFormatVersionV2;
    hdr.header_size = kDynamoHeaderBytes;
    hdr.weight_tier = static_cast<uint8_t>(WeightTier::DynamoQ);
    hdr.model_family = static_cast<uint16_t>(ModelFamily::Qwen4);
    hdr.flags = kQw4FlagDrafterBundle;
    hdr.num_tensors = static_cast<uint32_t>(items.size());
    hdr.tensor_desc_size = kDynamoTensorDescBytes;
    hdr.table_offset = table_off;
    hdr.table_bytes = table_bytes;
    hdr.json_meta_offset = json_off;
    hdr.json_meta_bytes = json.size();
    hdr.data_offset = data_off;
    hdr.data_bytes = data_bytes;
    hdr.total_file_bytes = total_bytes;
    hdr.model_fp_blake3[0] = 0x50u;
    hdr.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::Qwen4HfTokenizerJson);

    std::vector<uint8_t> file(total_bytes, 0);
    std::memcpy(file.data(), &hdr, sizeof(hdr));
    std::memcpy(file.data() + table_off, descs.data(), table_bytes);
    std::memcpy(file.data() + json_off, json.data(), json.size());
    for (size_t i = 0; i < items.size(); ++i) {
        std::memcpy(file.data() + data_off + descs[i].data_offset, items[i].bf.data(), items[i].bf.size() * 2u);
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (f != nullptr) {
        std::fwrite(file.data(), 1, file.size(), f);
        std::fclose(f);
    }
}

struct JsonOpts {
    std::string rank = "32";
    std::string alpha = "24.0";
    std::string kind = "solospec-lora";
    std::string block = "16";
    std::string carry_topk = "8";
    std::string carry_beta = "0.5";
    std::string moe = "shared_only";
    std::string skip = "[]"; // raw JSON value
    std::string sha;         // empty -> key omitted
    bool        omit_alpha = false;
};

std::string solospec_object(const JsonOpts& o) {
    std::string s = "\"solospec\":{\"kind\":\"" + o.kind + "\",\"rank\":" + o.rank;
    if (!o.omit_alpha) s += ",\"alpha\":" + o.alpha;
    s += ",\"block_size\":" + o.block + ",\"mask_token_id\":151669,\"carry_topk\":" + o.carry_topk +
         ",\"carry_beta\":" + o.carry_beta + ",\"moe_routing\":\"" + o.moe + "\",\"skip_layers\":" + o.skip;
    if (!o.sha.empty()) s += ",\"target_config_sha256\":\"" + o.sha + "\"";
    return s + "}";
}

std::string bundle_json(const JsonOpts& o) {
    return "{\"schema\":\"dynamo.bundle/v2\",\"family\":\"qwen4\",\"family_config_version\":1,"
           "\"tokenizer\":{\"kind\":\"qwen4_hf_tokenizer_json\"}," + solospec_object(o) + "}";
}

// ---------------------------------------------------------------------------------------------------------
// CPU: JSON parsing
// ---------------------------------------------------------------------------------------------------------
std::string doc(const JsonOpts& o) { return "{" + solospec_object(o) + "}"; }

void test_json_parse() {
    const std::string sha(64, 'a');
    {
        JsonOpts o; o.sha = sha; o.skip = "[3,7,39]";
        Qwen4SoloSpecConfig c{};
        CHECK_OK(parse_solospec_json(doc(o), &c));
        CHECK(c.rank == 32 && c.alpha == 24.0f && c.block_size == 16 && c.mask_token_id == 151669);
        CHECK(c.carry_topk == 8 && c.carry_beta == 0.5f && c.moe_routing == SoloSpecMoeRouting::SharedOnly);
        CHECK(c.skip_layers == ((1ull << 3) | (1ull << 7) | (1ull << 39)));
        CHECK(c.layer_skipped(7) && !c.layer_skipped(8) && c.target_config_sha256 == sha);
        CHECK(c.scale() == 0.75f);
    }
    {
        JsonOpts o; o.skip = "549755813888"; o.moe = "full"; // bit 39
        Qwen4SoloSpecConfig c{};
        CHECK_OK(parse_solospec_json(doc(o), &c));
        CHECK(c.skip_layers == (1ull << 39) && c.moe_routing == SoloSpecMoeRouting::Full);
    }
    {   // upper-case SHA is normalised
        JsonOpts o; o.sha = std::string(64, 'A');
        Qwen4SoloSpecConfig c{};
        CHECK_OK(parse_solospec_json(doc(o), &c));
        CHECK(c.target_config_sha256 == sha);
    }
    auto bad = [&](JsonOpts o) {
        Qwen4SoloSpecConfig c{};
        return !parse_solospec_json(doc(o), &c).ok();
    };
    { JsonOpts o; o.kind = "nax-draft-16"; CHECK(bad(o)); }
    { JsonOpts o; o.rank = "6"; CHECK(bad(o)); }
    { JsonOpts o; o.rank = "132"; CHECK(bad(o)); }
    { JsonOpts o; o.rank = "0"; CHECK(bad(o)); }
    { JsonOpts o; o.omit_alpha = true; CHECK(bad(o)); }
    { JsonOpts o; o.alpha = "0.0"; CHECK(bad(o)); }
    { JsonOpts o; o.block = "17"; CHECK(bad(o)); }
    { JsonOpts o; o.block = "0"; CHECK(bad(o)); }
    { JsonOpts o; o.carry_topk = "9"; CHECK(bad(o)); }
    { JsonOpts o; o.carry_beta = "1.5"; CHECK(bad(o)); }
    { JsonOpts o; o.moe = "routed"; CHECK(bad(o)); }
    { JsonOpts o; o.skip = "[64]"; CHECK(bad(o)); }
    {
        Qwen4SoloSpecConfig c{};
        CHECK(!parse_solospec_json("{\"drafter\":{\"kind\":\"nax-draft-16\"}}", &c).ok()); // no /solospec
    }
}

// ---------------------------------------------------------------------------------------------------------
// Random data helpers
// ---------------------------------------------------------------------------------------------------------
std::vector<uint16_t> rand_bf(std::mt19937& rng, size_t n, float lo, float hi, bool nonzero = false) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<uint16_t> v(n);
    for (auto& e : v) {
        do { e = f2bf(d(rng)); } while (nonzero && (e & 0x7FFFu) == 0u);
    }
    return v;
}

TensorSpec make_tensor(const std::string& name, uint64_t r, uint64_t c, std::mt19937& rng, float amp) {
    TensorSpec t;
    t.name = name;
    t.shape = {r, c};
    t.bf = rand_bf(rng, size_t(r * c), -amp, amp);
    return t;
}

struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> s;
};

bool open_gpu(Gpu* g) {
    if (!MetalDevice::create(&g->dev).ok()) return false;
    EngineConfig ec;
    if (!load_qwen4_metallib(*g->dev, ec).ok()) return false;
    return MetalCommandStream::create(*g->dev, kMaxArgTableSlots, &g->s).ok();
}

Status alloc_buf(Gpu& g, uint64_t bytes, MetalBuffer* b) {
    Status st = g.dev->alloc_shared(std::max<uint64_t>(bytes, 256u), 256u, b);
    if (st.ok()) std::memset(b->host_ptr, 0, b->size);
    return st;
}

template <typename F>
void run_frame(Gpu& g, F&& encode) {
    CHECK_OK(g.s->begin_frame());
    encode();
    uint64_t ev = 0;
    CHECK_OK(g.s->commit(&ev));
    CHECK_OK(g.s->wait_event(ev));
}

// ---------------------------------------------------------------------------------------------------------
// Per-rank adapter fixture: layer 0 `q` [K=512 -> N=1000] and layer 1 `gdn_qkv` [K=2048 -> N=8192].
// ---------------------------------------------------------------------------------------------------------
struct Target { uint32_t layer; SoloSpecTarget t; uint32_t K, N; };
constexpr Target kTargets[2] = {{0, SoloSpecTarget::Q, 512, 1000}, {1, SoloSpecTarget::GdnQkv, 2048, 8192}};

struct Fixture {
    uint32_t rank = 0;
    float    scale = 0.0f;
    std::unique_ptr<Qwen4SoloSpecLora> lora;
};

bool make_fixture(Gpu& g, const std::filesystem::path& dir, uint32_t rank, Fixture* fx) {
    std::mt19937 rng(0x5010u + rank);
    std::vector<TensorSpec> items;
    for (const Target& tg : kTargets) {
        const std::string base = "layers." + std::to_string(tg.layer) + "." + solospec_target_name(tg.t) + ".lora_";
        items.push_back(make_tensor(base + "A", rank, tg.K, rng, 0.1f));
        items.push_back(make_tensor(base + "B", tg.N, rank, rng, 0.1f));
    }
    JsonOpts jo;
    jo.rank = std::to_string(rank);
    jo.alpha = std::to_string(double(rank) * 0.75); // scale = 0.75
    const std::string path = (dir / ("rank" + std::to_string(rank) + ".dynamo")).string();
    write_bundle(path, items, bundle_json(jo));
    SoloSpecLoraOptions opts;
    opts.path = path;
    opts.allow_unpaired_for_test = true;
    opts.num_layers = 2;
    const Status st = Qwen4SoloSpecLora::load(*g.dev, opts, &fx->lora);
    CHECK_OK(st);
    fx->rank = rank;
    fx->scale = 0.75f;
    return st.ok() && fx->lora != nullptr;
}

struct Frame {
    uint32_t total_rows = 0, x_stride = 0, y_stride = 0;
    MetalBuffer xb, yb;
    uint16_t* x() const { return static_cast<uint16_t*>(xb.host_ptr); }
    uint16_t* y() const { return static_cast<uint16_t*>(yb.host_ptr); }
};

bool make_frame(Gpu& g, const Target& tg, uint32_t rows, uint32_t row_start, std::mt19937& rng, Frame* f) {
    f->total_rows = row_start + rows + 2u; // 2 sentinel rows after the draft block
    f->x_stride = tg.K + 8u;
    f->y_stride = tg.N + 8u;
    if (!alloc_buf(g, uint64_t(f->total_rows) * f->x_stride * 2u, &f->xb).ok() ||
        !alloc_buf(g, uint64_t(f->total_rows) * f->y_stride * 2u, &f->yb).ok()) {
        CHECK(false);
        return false;
    }
    const auto xv = rand_bf(rng, size_t(f->total_rows) * f->x_stride, -1.0f, 1.0f);
    const auto yv = rand_bf(rng, size_t(f->total_rows) * f->y_stride, -2.0f, 2.0f, /*nonzero=*/true);
    std::memcpy(f->x(), xv.data(), xv.size() * 2u);
    std::memcpy(f->y(), yv.data(), yv.size() * 2u);
    // Context rows (< row_start) of x are NaN: they must never be read.
    for (uint32_t r = 0; r < row_start; ++r)
        for (uint32_t k = 0; k < tg.K; ++k) f->x()[size_t(r) * f->x_stride + k] = kBf16Nan;
    return true;
}

void encode_add(Gpu& g, const Fixture& fx, const Target& tg, Frame& f, uint32_t rows, uint32_t row_start,
                uint32_t slot = 0) {
    run_frame(g, [&] {
        CHECK_OK(fx.lora->encode_lora_add(*g.s, tg.layer, tg.t, f.xb.view(), f.x_stride, f.yb.view(), f.y_stride, rows,
                                          row_start, slot));
    });
}

void check_case(Gpu& g, const Fixture& fx, const Target& tg, uint32_t rows, uint32_t row_start, uint32_t seed) {
    std::mt19937 rng(seed);
    Frame f;
    if (!make_frame(g, tg, rows, row_start, rng, &f)) return;
    const std::vector<uint16_t> y0(f.y(), f.y() + size_t(f.total_rows) * f.y_stride);
    encode_add(g, fx, tg, f, rows, row_start);

    const uint32_t rank = fx.rank;
    const uint16_t* A = static_cast<const uint16_t*>(fx.lora->lora_a(tg.layer, tg.t).host_ptr);
    const uint16_t* B = static_cast<const uint16_t*>(fx.lora->lora_b(tg.layer, tg.t).host_ptr);
    const float* zg = static_cast<const float*>(fx.lora->z_scratch(0).host_ptr);
    CHECK(A != nullptr && B != nullptr);
    if (A == nullptr || B == nullptr) return;

    // (1) rows outside the draft block + padded columns: 0-bit untouched.
    bool untouched = true;
    for (uint32_t r = 0; r < f.total_rows; ++r) {
        const bool draft = r >= row_start && r < row_start + rows;
        const size_t base = size_t(r) * f.y_stride;
        const size_t cmp_cols = draft ? (f.y_stride - tg.N) : f.y_stride;
        const size_t cmp_off = draft ? tg.N : 0;
        if (std::memcmp(&f.y()[base + cmp_off], &y0[base + cmp_off], cmp_cols * 2u) != 0) untouched = false;
    }
    CHECK(untouched);

    // (2) stage 1 vs FP64 + (3) stage 2 exact FP32 emulation from the GPU's own z + (4) end-to-end vs FP64.
    uint32_t bad_z = 0, bad_exact = 0, bad_e2e = 0;
    std::vector<double> z64(rank);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* xr = f.x() + size_t(row_start + r) * f.x_stride;
        for (uint32_t j = 0; j < rank; ++j) {
            double acc = 0.0, sabs = 0.0;
            for (uint32_t k = 0; k < tg.K; ++k) {
                const double t = double(bf2f(xr[k])) * double(bf2f(A[size_t(j) * tg.K + k]));
                acc += t;
                sabs += std::fabs(t);
            }
            z64[j] = acc;
            if (std::fabs(double(zg[size_t(r) * rank + j]) - acc) > 1e-4 * sabs + 1e-7) ++bad_z;
        }
        for (uint32_t n = 0; n < tg.N; ++n) {
            float accf = 0.0f;
            double d64 = 0.0, dabs = 0.0;
            for (uint32_t j = 0; j < rank; ++j) {
                const float b = bf2f(B[size_t(n) * rank + j]);
                accf = std::fmaf(zg[size_t(r) * rank + j], b, accf);
                d64 += z64[j] * double(b);
                dabs += std::fabs(z64[j] * double(b));
            }
            const size_t yi = size_t(row_start + r) * f.y_stride + n;
            const float yf = bf2f(y0[yi]);
            const uint16_t expect = f2bf(std::fmaf(fx.scale, accf, yf));
            if (f.y()[yi] != expect) ++bad_exact;
            const double ref = double(yf) + double(fx.scale) * d64;
            const double tol = std::ldexp(std::fabs(ref), -7) + 2e-4 * double(fx.scale) * dabs + 1e-6;
            if (std::fabs(double(bf2f(f.y()[yi])) - ref) > tol) ++bad_e2e;
        }
    }
    CHECK(bad_z == 0);
    CHECK(bad_exact == 0);
    CHECK(bad_e2e == 0);
    if (bad_z || bad_exact || bad_e2e) {
        std::fprintf(stderr, "  case rank=%u K=%u N=%u rows=%u row_start=%u: bad_z=%u bad_exact=%u bad_e2e=%u\n", rank,
                     tg.K, tg.N, rows, row_start, bad_z, bad_exact, bad_e2e);
    }
}

void test_rank_sweep(Gpu& g, const std::filesystem::path& dir) {
    uint32_t seed = 1;
    for (uint32_t rank : {32u, 64u, 128u}) {
        Fixture fx;
        if (!make_fixture(g, dir, rank, &fx)) continue;
        CHECK(fx.lora->has_lora(0, SoloSpecTarget::Q) && fx.lora->has_lora(1, SoloSpecTarget::GdnQkv));
        CHECK(!fx.lora->has_lora(0, SoloSpecTarget::K) && !fx.lora->has_lora(2, SoloSpecTarget::Q));
        CHECK(fx.lora->lora_in_features(1, SoloSpecTarget::GdnQkv) == 2048 &&
              fx.lora->lora_out_features(1, SoloSpecTarget::GdnQkv) == 8192);
        for (const Target& tg : kTargets) {
            for (uint32_t rows : {1u, 8u, 16u}) {
                for (uint32_t row_start : {0u, 3u, 5u}) check_case(g, fx, tg, rows, row_start, seed++);
            }
        }
        std::printf("[g0] solospec lora rank=%u rows{1,8,16} x row_start{0,3,5} x {N=1000, N=8192} done\n", rank);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Rows-exactness, NaN isolation and zero properties (rank 64 fixture, target 0).
// ---------------------------------------------------------------------------------------------------------
void test_properties(Gpu& g, const std::filesystem::path& dir) {
    Fixture fx;
    if (!make_fixture(g, dir, 64u, &fx)) return;
    const Target& tg = kTargets[0];
    const uint32_t rows = 16u, rs = 2u;
    std::mt19937 rng(777u);

    Frame base;
    if (!make_frame(g, tg, rows, rs, rng, &base)) return;
    const std::vector<uint16_t> y0(base.y(), base.y() + size_t(base.total_rows) * base.y_stride);
    const std::vector<uint16_t> x0(base.x(), base.x() + size_t(base.total_rows) * base.x_stride);
    encode_add(g, fx, tg, base, rows, rs);
    const std::vector<uint16_t> y_batch(base.y(), base.y() + size_t(base.total_rows) * base.y_stride);

    // Rows-exact: row r of the 16-row call == a 1-row call at row_start + r.
    for (uint32_t r = 0; r < rows; ++r) {
        Frame one;
        one.total_rows = base.total_rows; one.x_stride = base.x_stride; one.y_stride = base.y_stride;
        CHECK_OK(alloc_buf(g, x0.size() * 2u, &one.xb));
        CHECK_OK(alloc_buf(g, y0.size() * 2u, &one.yb));
        std::memcpy(one.x(), x0.data(), x0.size() * 2u);
        std::memcpy(one.y(), y0.data(), y0.size() * 2u);
        encode_add(g, fx, tg, one, 1u, rs + r);
        const size_t row = size_t(rs + r) * base.y_stride;
        CHECK(std::memcmp(&one.y()[row], &y_batch[row], size_t(tg.N) * 2u) == 0);
    }

    // NaN in an x draft row poisons exactly that output row; every other row is bit-identical to the baseline.
    {
        Frame f;
        f.total_rows = base.total_rows; f.x_stride = base.x_stride; f.y_stride = base.y_stride;
        CHECK_OK(alloc_buf(g, x0.size() * 2u, &f.xb));
        CHECK_OK(alloc_buf(g, y0.size() * 2u, &f.yb));
        std::memcpy(f.x(), x0.data(), x0.size() * 2u);
        std::memcpy(f.y(), y0.data(), y0.size() * 2u);
        const uint32_t nan_row = rs + 5u;
        f.x()[size_t(nan_row) * f.x_stride + 17u] = kBf16Nan;
        encode_add(g, fx, tg, f, rows, rs);
        bool all_nan = true, others_equal = true;
        for (uint32_t r = 0; r < f.total_rows; ++r) {
            const size_t row = size_t(r) * f.y_stride;
            if (r == nan_row) {
                for (uint32_t n = 0; n < tg.N; ++n) all_nan = all_nan && std::isnan(bf2f(f.y()[row + n]));
            } else if (std::memcmp(&f.y()[row], &y_batch[row], size_t(f.y_stride) * 2u) != 0) {
                others_equal = false;
            }
        }
        CHECK(all_nan);
        CHECK(others_equal);
    }

    // NaN in a y element stays NaN (quietened) and touches nothing else.
    {
        Frame f;
        f.total_rows = base.total_rows; f.x_stride = base.x_stride; f.y_stride = base.y_stride;
        CHECK_OK(alloc_buf(g, x0.size() * 2u, &f.xb));
        CHECK_OK(alloc_buf(g, y0.size() * 2u, &f.yb));
        std::memcpy(f.x(), x0.data(), x0.size() * 2u);
        std::memcpy(f.y(), y0.data(), y0.size() * 2u);
        const size_t hit = size_t(rs + 4u) * f.y_stride + 7u;
        f.y()[hit] = 0x7F81u; // signalling NaN pattern
        encode_add(g, fx, tg, f, rows, rs);
        CHECK(std::isnan(bf2f(f.y()[hit])));
        bool rest_equal = true;
        for (size_t i = 0; i < y_batch.size(); ++i) {
            if (i != hit && f.y()[i] != y_batch[i]) rest_equal = false;
        }
        CHECK(rest_equal);
    }

    // Zero properties: scale = 0 and B = 0 leave y 0-bit identical (finite, non-zero y).
    {
        MetalBuffer zeroB;
        CHECK_OK(alloc_buf(g, uint64_t(tg.N) * 64u * 2u, &zeroB));
        for (int mode = 0; mode < 2; ++mode) {
            Frame f;
            f.total_rows = base.total_rows; f.x_stride = base.x_stride; f.y_stride = base.y_stride;
            CHECK_OK(alloc_buf(g, x0.size() * 2u, &f.xb));
            CHECK_OK(alloc_buf(g, y0.size() * 2u, &f.yb));
            std::memcpy(f.x(), x0.data(), x0.size() * 2u);
            std::memcpy(f.y(), y0.data(), y0.size() * 2u);
            run_frame(g, [&] {
                CHECK_OK(fx.lora->encode_lora_add_views(
                    *g.s, fx.lora->lora_a(tg.layer, tg.t), mode == 0 ? fx.lora->lora_b(tg.layer, tg.t) : zeroB.view(),
                    tg.K, tg.N, mode == 0 ? 0.0f : 0.75f, f.xb.view(), f.x_stride, f.yb.view(), f.y_stride, rows, rs));
            });
            CHECK(std::memcmp(f.y(), y0.data(), y0.size() * 2u) == 0);
        }
    }

    // Two independent adds in one frame (distinct scratch slots, no barrier between) match two separate frames.
    {
        Frame f1, f2;
        std::mt19937 r2(4242u);
        if (make_frame(g, kTargets[0], 4u, 1u, r2, &f1) && make_frame(g, kTargets[1], 4u, 1u, r2, &f2)) {
            const std::vector<uint16_t> a0(f1.y(), f1.y() + size_t(f1.total_rows) * f1.y_stride);
            const std::vector<uint16_t> b0(f2.y(), f2.y() + size_t(f2.total_rows) * f2.y_stride);
            run_frame(g, [&] {
                CHECK_OK(fx.lora->encode_lora_add(*g.s, 0, SoloSpecTarget::Q, f1.xb.view(), f1.x_stride, f1.yb.view(),
                                                  f1.y_stride, 4u, 1u, 0u));
                CHECK_OK(fx.lora->encode_lora_add(*g.s, 1, SoloSpecTarget::GdnQkv, f2.xb.view(), f2.x_stride,
                                                  f2.yb.view(), f2.y_stride, 4u, 1u, 1u));
            });
            const std::vector<uint16_t> a1(f1.y(), f1.y() + a0.size());
            const std::vector<uint16_t> b1(f2.y(), f2.y() + b0.size());
            std::memcpy(f1.y(), a0.data(), a0.size() * 2u);
            std::memcpy(f2.y(), b0.data(), b0.size() * 2u);
            encode_add(g, fx, kTargets[0], f1, 4u, 1u);
            encode_add(g, fx, kTargets[1], f2, 4u, 1u);
            CHECK(std::memcmp(f1.y(), a1.data(), a0.size() * 2u) == 0);
            CHECK(std::memcmp(f2.y(), b1.data(), b0.size() * 2u) == 0);
            CHECK(a1 != a0 && b1 != b0);
        }
    }

    // Encode-time argument validation.
    {
        Frame f;
        if (make_frame(g, tg, 4u, 1u, rng, &f)) {
            CHECK_OK(g.s->begin_frame());
            CHECK(!fx.lora->encode_lora_add(*g.s, 0, SoloSpecTarget::Q, f.xb.view(), f.x_stride, f.yb.view(), f.y_stride,
                                            0u, 1u).ok());
            CHECK(!fx.lora->encode_lora_add(*g.s, 0, SoloSpecTarget::Q, f.xb.view(), f.x_stride, f.yb.view(), f.y_stride,
                                            17u, 0u).ok());
            CHECK(!fx.lora->encode_lora_add(*g.s, 0, SoloSpecTarget::Q, f.xb.view(), f.x_stride, f.yb.view(), f.y_stride,
                                            4u, 100u).ok()); // row_start + rows past the views
            CHECK(!fx.lora->encode_lora_add(*g.s, 0, SoloSpecTarget::Q, f.xb.view(), f.x_stride, f.yb.view(), f.y_stride,
                                            4u, 1u, kSoloSpecScratchSlots).ok());
            CHECK(!fx.lora->encode_lora_add(*g.s, 99u, SoloSpecTarget::Q, f.xb.view(), f.x_stride, f.yb.view(),
                                            f.y_stride, 4u, 1u).ok());
            // Absent LoRA is a successful no-op.
            CHECK_OK(fx.lora->encode_lora_add(*g.s, 0, SoloSpecTarget::K, f.xb.view(), f.x_stride, f.yb.view(),
                                              f.y_stride, 4u, 1u));
            uint64_t ev = 0;
            CHECK_OK(g.s->commit(&ev));
            CHECK_OK(g.s->wait_event(ev));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Bundle loading: pairing, negative loads, skip_layers.
// ---------------------------------------------------------------------------------------------------------
void test_bundle_load(Gpu& g, const std::filesystem::path& dir) {
    std::mt19937 rng(99u);
    const std::string cfg_bytes = "{\"model_type\":\"qwen4_moe\",\"hidden_size\":2048}";
    const std::string sha = format::sha256_hex(cfg_bytes.data(), cfg_bytes.size());
    const std::string other_sha = format::sha256_hex("different", 9);

    auto items_for = [&](uint32_t rank) {
        std::vector<TensorSpec> it;
        it.push_back(make_tensor("layers.0.q.lora_A", rank, 256, rng, 0.1f));
        it.push_back(make_tensor("layers.0.q.lora_B", 128, rank, rng, 0.1f));
        it.push_back(make_tensor("layers.1.gdn_out.lora_A", rank, 128, rng, 0.1f));
        it.push_back(make_tensor("layers.1.gdn_out.lora_B", 256, rank, rng, 0.1f));
        return it;
    };

    // Paired bundle (layer 1 skipped via bitmask).
    JsonOpts jo; jo.sha = sha; jo.skip = "2"; jo.moe = "full";
    const std::string paired = (dir / "paired.dynamo").string();
    write_bundle(paired, items_for(32u), bundle_json(jo));

    SoloSpecLoraOptions o;
    o.path = paired;
    o.expected_target_config_sha256 = sha;
    o.num_layers = 2;
    std::string got;
    CHECK_OK(check_solospec_pairing(o, &got));
    CHECK(got == sha);
    {
        std::unique_ptr<Qwen4SoloSpecLora> l;
        CHECK_OK(Qwen4SoloSpecLora::load(*g.dev, o, &l));
        if (l) {
            CHECK(l->config().rank == 32 && l->config().moe_routing == SoloSpecMoeRouting::Full);
            CHECK(l->config().layer_skipped(1) && !l->config().layer_skipped(0));
            CHECK(l->has_lora(0, SoloSpecTarget::Q) && l->has_lora(1, SoloSpecTarget::GdnOut));
            CHECK(l->lora_in_features(1, SoloSpecTarget::GdnOut) == 128 &&
                  l->lora_out_features(1, SoloSpecTarget::GdnOut) == 256);

            // Skipped layer 1: encode is a no-op (y 0-bit unchanged); layer 0 modifies y.
            const Target skipped{1, SoloSpecTarget::GdnOut, 128, 256};
            const Target active{0, SoloSpecTarget::Q, 256, 128};
            for (const Target& tg : {skipped, active}) {
                Frame f;
                std::mt19937 r2(5u);
                if (!make_frame(g, tg, 4u, 2u, r2, &f)) continue;
                const std::vector<uint16_t> y0(f.y(), f.y() + size_t(f.total_rows) * f.y_stride);
                run_frame(g, [&] {
                    CHECK_OK(l->encode_lora_add(*g.s, tg.layer, tg.t, f.xb.view(), f.x_stride, f.yb.view(), f.y_stride,
                                                4u, 2u));
                });
                const bool same = std::memcmp(f.y(), y0.data(), y0.size() * 2u) == 0;
                CHECK(tg.layer == 1 ? same : !same);
            }
        }
    }
    // Pairing mismatch / missing expected sha / missing bundle sha.
    {
        SoloSpecLoraOptions bad = o;
        bad.expected_target_config_sha256 = other_sha;
        CHECK(!check_solospec_pairing(bad).ok());
        std::unique_ptr<Qwen4SoloSpecLora> l;
        CHECK(!Qwen4SoloSpecLora::load(*g.dev, bad, &l).ok() && l == nullptr);
        bad.expected_target_config_sha256 = "";
        CHECK(!check_solospec_pairing(bad).ok());
        bad.expected_target_config_sha256 = "not-hex";
        CHECK(!check_solospec_pairing(bad).ok());
        // Upper-case expected SHA still pairs.
        SoloSpecLoraOptions up = o;
        for (char& c : up.expected_target_config_sha256) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        CHECK_OK(check_solospec_pairing(up));
    }
    {
        JsonOpts nj; nj.sha = ""; // bundle without target_config_sha256
        const std::string p = (dir / "nosha.dynamo").string();
        write_bundle(p, items_for(32u), bundle_json(nj));
        SoloSpecLoraOptions q = o; q.path = p;
        CHECK(!check_solospec_pairing(q).ok());
        q.allow_unpaired_for_test = true;
        CHECK_OK(check_solospec_pairing(q));
    }
    // Negative loads: lone lora_A, rank mismatch, skip_layers beyond num_layers.
    {
        auto it = items_for(32u);
        it.erase(it.begin() + 1); // drop layers.0.q.lora_B
        const std::string p = (dir / "lone_a.dynamo").string();
        write_bundle(p, it, bundle_json(jo));
        SoloSpecLoraOptions q = o; q.path = p;
        std::unique_ptr<Qwen4SoloSpecLora> l;
        CHECK(!Qwen4SoloSpecLora::load(*g.dev, q, &l).ok());
    }
    {
        const std::string p = (dir / "rank_mismatch.dynamo").string();
        write_bundle(p, items_for(64u), bundle_json(jo)); // tensors rank 64, JSON rank 32
        SoloSpecLoraOptions q = o; q.path = p;
        std::unique_ptr<Qwen4SoloSpecLora> l;
        CHECK(!Qwen4SoloSpecLora::load(*g.dev, q, &l).ok());
    }
    {
        JsonOpts sj = jo; sj.skip = "[5]";
        const std::string p = (dir / "skip_oob.dynamo").string();
        write_bundle(p, items_for(32u), bundle_json(sj));
        SoloSpecLoraOptions q = o; q.path = p;
        std::unique_ptr<Qwen4SoloSpecLora> l;
        CHECK(!Qwen4SoloSpecLora::load(*g.dev, q, &l).ok());
    }
}

} // namespace

int main() {
    test_json_parse();

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("dynamo_solospec_lora_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);

    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("test_qwen4_solospec_lora: Metal 4 GPU / metallib unavailable -> skip GPU tests\n");
        std::filesystem::remove_all(dir, ec);
        return g_fail == 0 ? 77 : 1;
    }
    test_bundle_load(g, dir);
    test_rank_sweep(g, dir);
    test_properties(g, dir);

    std::filesystem::remove_all(dir, ec);
    std::printf("test_qwen4_solospec_lora: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}

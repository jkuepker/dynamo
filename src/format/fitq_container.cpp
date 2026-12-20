// src/format/fitq_container.cpp — FITQ v1.0 container reader (header-only pread), integrity, residency planner.
//
// Port of the reference reader's record rules (FORMAT.md §3-§5, §11.1) with Status instead of exceptions.
// Family-agnostic: no model tensor names appear in this file.

#include "format/fitq_container.hpp"

#include "format/fitq_codes.hpp"
#include "format/hash.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

namespace dynamo {

// =============================================================================================
// SHA-256
// =============================================================================================
namespace format {

namespace {
constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }
}  // namespace

void Sha256::reset() noexcept {
    state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u; state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu; state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
    total_bytes_ = 0;
    buf_len_     = 0;
}

void Sha256::update(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    total_bytes_ += len;
    if (buf_len_ > 0) {
        const size_t take = std::min(len, size_t(64) - buf_len_);
        std::memcpy(buf_ + buf_len_, p, take);
        buf_len_ += take;
        p += take;
        len -= take;
        if (buf_len_ == 64) {
            compress(buf_);
            buf_len_ = 0;
        }
    }
    while (len >= 64) {
        compress(p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        std::memcpy(buf_, p, len);
        buf_len_ = len;
    }
}

std::string Sha256::final_hex() noexcept {
    const uint64_t bit_len = total_bytes_ * 8ULL;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
        std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
        compress(buf_);
        buf_len_ = 0;
    }
    std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
    for (int i = 0; i < 8; ++i) buf_[56 + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    compress(buf_);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        const uint32_t v = state_[i];
        for (int j = 0; j < 8; ++j) out[static_cast<size_t>(i * 8 + j)] = kHex[(v >> (28 - 4 * j)) & 0xFu];
    }
    return out;
}

void Sha256::compress(const uint8_t blk[64]) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(blk[4 * i + 0]) << 24) | (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(blk[4 * i + 2]) << 8) | static_cast<uint32_t>(blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1    = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch    = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
        const uint32_t S0    = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

std::string sha256_hex(const void* data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.final_hex();
}

}  // namespace format

// =============================================================================================
// Raw JSON value spans
// =============================================================================================
// `meta.weights_sha256` hashes the EXACT header bytes of `meta.tensor_sha256` and `tensors`, which a DOM parse
// (armature::format::parse_fitq) does not expose. The header was already fully validated by parse_fitq, so this
// is a minimal string/bracket-aware scanner that only locates member value spans of well-formed JSON.
namespace {

struct RawSpan {
    size_t begin = 0, end = 0;
};

size_t json_skip_ws(std::string_view t, size_t i) noexcept {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\r' || t[i] == '\n')) ++i;
    return i;
}

// `i` at the opening quote; returns the index one past the closing quote (npos on truncation).
size_t json_skip_string(std::string_view t, size_t i) noexcept {
    for (++i; i < t.size(); ++i) {
        if (t[i] == '\\') ++i;
        else if (t[i] == '"') return i + 1;
    }
    return std::string_view::npos;
}

// `i` at the first byte of a value; returns the index one past it (npos on truncation).
size_t json_skip_value(std::string_view t, size_t i) noexcept {
    if (i >= t.size()) return std::string_view::npos;
    if (t[i] == '"') return json_skip_string(t, i);
    if (t[i] == '{' || t[i] == '[') {
        size_t depth = 0;
        while (i < t.size()) {
            const char c = t[i];
            if (c == '"') {
                i = json_skip_string(t, i);
                if (i == std::string_view::npos) return i;
                continue;
            }
            if (c == '{' || c == '[') ++depth;
            if ((c == '}' || c == ']') && --depth == 0) return i + 1;
            ++i;
        }
        return std::string_view::npos;
    }
    while (i < t.size() && t[i] != ',' && t[i] != '}' && t[i] != ']' && t[i] != ' ') ++i;  // number / true / false / null
    return i;
}

// Span of the value of member `key` of the object starting at `obj_begin` (`t[obj_begin] == '{'`).
// Keys are compared raw, so a key spelled with escapes is not found (fails closed).
bool json_member_span(std::string_view t, size_t obj_begin, std::string_view key, RawSpan* out) noexcept {
    size_t i = json_skip_ws(t, obj_begin + 1);
    while (i < t.size() && t[i] == '"') {
        const size_t key_end = json_skip_string(t, i);
        if (key_end == std::string_view::npos) return false;
        const bool match = t.substr(i + 1, key_end - i - 2) == key;
        i = json_skip_ws(t, key_end);
        if (i >= t.size() || t[i] != ':') return false;
        const size_t vb = json_skip_ws(t, i + 1);
        const size_t ve = json_skip_value(t, vb);
        if (ve == std::string_view::npos) return false;
        if (match) {
            *out = {vb, ve};
            return true;
        }
        i = json_skip_ws(t, ve);
        if (i < t.size() && t[i] == ',') i = json_skip_ws(t, i + 1);
    }
    return false;
}

// =============================================================================================
// Helpers
// =============================================================================================
Status fmt_err(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, msg + " (" + path + ")");
}

// armature::format errors carry no file path; keep dynamo's "<msg> (<path>)" convention and the error code.
Status with_path(Status st, const std::string& path) {
    st.message += " (" + path + ")";
    return st;
}

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept { return (v + a - 1) / a * a; }
constexpr uint64_t align_down_u64(uint64_t v, uint64_t a) noexcept { return v / a * a; }

bool pread_exact(int fd, void* dst, size_t n, uint64_t off) noexcept {
    auto*  p    = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

uint32_t rd_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

bool f16_finite_nonzero(uint16_t h) noexcept { return ((h >> 10) & 31u) != 31u && (h & 0x7FFFu) != 0; }

}  // namespace

// =============================================================================================
// FitqContainer
// =============================================================================================
FitqContainer& FitqContainer::operator=(FitqContainer&& o) noexcept {
    if (this != &o) {
        path_         = std::move(o.path_);
        file_bytes_   = o.file_bytes_;
        header_bytes_ = o.header_bytes_;
        payload_end_  = o.payload_end_;
        header_json_  = std::move(o.header_json_);
        meta_         = std::move(o.meta_);
        records_      = std::move(o.records_);
        rebuild_index();
        o.index_.clear();
    }
    return *this;
}

void FitqContainer::rebuild_index() {
    index_.clear();
    index_.reserve(records_.size() * 2 + 1);
    for (size_t i = 0; i < records_.size(); ++i) index_.emplace(std::string_view(records_[i].name), i);
}

const FitqRecord* FitqContainer::find(std::string_view name) const noexcept {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &records_[it->second];
}

namespace {

// Full payload verification (FORMAT.md §3.3 zero gaps + §4 tensor_sha256 + §5 value constraints).
Status verify_payload_bytes(int fd,
                            const std::string& path,
                            uint64_t data_start,
                            const std::vector<FitqRecord>& recs,
                            const std::vector<std::pair<uint64_t, uint64_t>>& sorted_spans) {
    std::vector<uint8_t> buf(1u << 20);
    // Gaps between parts must be zero.
    uint64_t prev_end = 0;
    for (const auto& [off, len] : sorted_spans) {
        if (off > prev_end) {
            uint64_t pos = prev_end;
            while (pos < off) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), off - pos));
                if (!pread_exact(fd, buf.data(), n, data_start + pos)) return fmt_err(path, "FITQ: failed to read payload gap");
                for (size_t i = 0; i < n; ++i) {
                    if (buf[i] != 0) return fmt_err(path, "FITQ: non-zero gap byte at payload offset " + std::to_string(pos + i));
                }
                pos += n;
            }
        }
        prev_end = std::max(prev_end, off + len);
    }
    auto read_part = [&](const FitqPartRec& p, std::vector<uint8_t>* dst) {
        dst->resize(static_cast<size_t>(p.nbytes));
        return pread_exact(fd, dst->data(), dst->size(), data_start + p.offset);
    };
    std::vector<uint8_t> tmp;
    for (const auto& rec : recs) {
        format::Sha256 th;
        for (const auto& p : rec.parts) {
            uint64_t rem = p.nbytes, off = 0;
            while (rem > 0) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), rem));
                if (!pread_exact(fd, buf.data(), n, data_start + p.offset + off)) {
                    return fmt_err(path, "FITQ: failed to read payload of '" + rec.name + "'");
                }
                th.update(buf.data(), n);
                off += n;
                rem -= n;
            }
        }
        if (th.final_hex() != rec.tensor_sha256) return fmt_err(path, "FITQ: tensor_sha256 mismatch for '" + rec.name + "'");
        if (rec.is_unknown) continue;

        auto check_scales = [&](const FitqPartRec& sp, uint64_t n) -> Status {
            if (!read_part(sp, &tmp)) return fmt_err(path, "FITQ: failed to read scales of '" + rec.name + "'");
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, tmp.data() + 2 * i, 2);
                if (!f16_finite_nonzero(h)) return fmt_err(path, "FITQ '" + rec.name + "': scale is zero or non-finite");
            }
            return Status::Ok();
        };
        auto check_sign_pad = [&](const FitqPartRec& bp, uint64_t n) -> Status {
            const uint64_t rem = n & 31;
            if (rem == 0) return Status::Ok();
            if (!read_part(bp, &tmp)) return fmt_err(path, "FITQ: failed to read sign bits of '" + rec.name + "'");
            const uint32_t last = rd_u32(tmp.data() + 4 * (n >> 5));
            if ((last & ~((1u << rem) - 1u)) != 0) return fmt_err(path, "FITQ '" + rec.name + "': non-zero unused sign bits");
            return Status::Ok();
        };
        Status st;
        switch (rec.kind) {
            case FitqRecordKind::Signs:
                st = check_sign_pad(rec.parts[static_cast<size_t>(rec.primary)], rec.signs_n);
                break;
            case FitqRecordKind::Packed:
            case FitqRecordKind::Plain8:
                st = check_scales(rec.parts[static_cast<size_t>(rec.s_row)], rec.shape[0]);
                if (st.ok() && rec.out_signs >= 0) {
                    st = check_sign_pad(rec.parts[static_cast<size_t>(rec.out_signs)], rec.shape[0]);
                }
                break;
            case FitqRecordKind::Int8Row:
                st = check_scales(rec.parts[static_cast<size_t>(rec.s_row)], rec.shape[0]);
                break;
            case FitqRecordKind::Exact:
                if (rec.exact_dtype == "BOOL") {
                    if (!read_part(rec.parts[static_cast<size_t>(rec.primary)], &tmp)) {
                        return fmt_err(path, "FITQ: failed to read BOOL data of '" + rec.name + "'");
                    }
                    for (uint8_t b : tmp) {
                        if (b > 1) return fmt_err(path, "FITQ exact BOOL '" + rec.name + "': byte is not 0/1");
                    }
                }
                break;
            default: break;
        }
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

}  // namespace

Status FitqContainer::open(const std::string& path, const FitqContainerOptions& opts, FitqContainer* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FitqContainer::open: null out");

    struct Fd {
        int fd;
        ~Fd() {
            if (fd >= 0) ::close(fd);
        }
    } f{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
    if (f.fd < 0) return Status::Err(ErrorCode::IoError, "failed to open .fitq (" + path + "): " + std::strerror(errno));
    struct stat sb{};
    if (::fstat(f.fd, &sb) != 0 || !S_ISREG(sb.st_mode)) return fmt_err(path, "FITQ: not a regular file");
    const uint64_t file_bytes = static_cast<uint64_t>(sb.st_size);
    if (file_bytes < 64) return fmt_err(path, "FITQ: file too short (< 64 bytes)");

    // Prefix + header structure, record rules, layout and sign_in cross-references: armature::format
    // (parse_fitq_prefix / parse_fitq). It deliberately does NOT recompute SHA-256 values; the signature and
    // weights_sha256 integrity checks below stay dynamo-side and always on.
    uint8_t prefix[armature::format::kFitqPrefixBytes];
    if (!pread_exact(f.fd, prefix, sizeof(prefix), 0)) {
        return Status::Err(ErrorCode::IoError, "failed to read FITQ prefix (" + path + ")");
    }
    uint64_t H  = 0;
    Status   ps = armature::format::parse_fitq_prefix(prefix, file_bytes, &H);
    if (!ps.ok()) return with_path(std::move(ps), path);

    // Prefix + header bytes (H <= 128 MiB, validated against the file size above).
    std::string raw(static_cast<size_t>(armature::format::kFitqPrefixBytes + H), '\0');
    if (!pread_exact(f.fd, raw.data(), raw.size(), 0)) {
        return Status::Err(ErrorCode::IoError, "failed to read FITQ header (" + path + ")");
    }
    armature::format::FitqParseOptions popts;
    popts.allow_partial = opts.allow_partial;
    popts.allow_overlap = opts.allow_overlap;
    armature::format::FitqInfo finfo;
    ps = armature::format::parse_fitq({reinterpret_cast<const uint8_t*>(raw.data()), raw.size()}, file_bytes, popts, &finfo);
    if (!ps.ok()) return with_path(std::move(ps), path);

    // Trimmed canonical header JSON (parse_fitq already enforced minimal space padding).
    raw.erase(0, static_cast<size_t>(armature::format::kFitqPrefixBytes));
    while (!raw.empty() && raw.back() == ' ') raw.pop_back();
    const std::string_view text = raw;

    FitqContainer c;
    c.path_         = path;
    c.file_bytes_   = file_bytes;
    c.header_bytes_ = H;
    c.payload_end_  = finfo.payload_end;
    c.meta_         = std::move(finfo.meta);
    c.records_      = std::move(finfo.records);
    c.rebuild_index();
    const FitqMetaSummary& m = c.meta_;

    // meta.signature: SHA-256 of the (trimmed) header text with the 64 signature hex bytes zeroed.
    {
        const std::string_view marker = "\"signature\":\"";
        const size_t           first  = text.find(marker);
        if (first == std::string_view::npos || text.find(marker, first + 1) != std::string_view::npos) {
            return fmt_err(path, "FITQ: header must contain \"signature\":\" exactly once");
        }
        const size_t hex_off = first + marker.size();
        if (hex_off + 64 >= text.size() || text[hex_off + 64] != '"') return fmt_err(path, "FITQ: malformed signature field");
        std::string zeroed(text);
        std::memset(zeroed.data() + hex_off, '0', 64);
        if (format::sha256_hex(zeroed.data(), zeroed.size()) != m.signature) {
            return fmt_err(path, "FITQ: meta.signature mismatch");
        }
    }
    // meta.weights_sha256: SHA-256 of {"tensor_sha256":T,"tensors":R} over the raw spans.
    {
        RawSpan tensors_span, meta_span, tsha_span;
        const size_t root_begin = json_skip_ws(text, 0);
        if (root_begin >= text.size() || text[root_begin] != '{' ||
            !json_member_span(text, root_begin, "tensors", &tensors_span) ||
            !json_member_span(text, root_begin, "meta", &meta_span) || text[meta_span.begin] != '{' ||
            !json_member_span(text, meta_span.begin, "tensor_sha256", &tsha_span)) {
            return fmt_err(path, "FITQ: cannot locate meta.tensor_sha256 / tensors spans in the header");
        }
        format::Sha256 wh;
        wh.update("{\"tensor_sha256\":", 17);
        wh.update(text.data() + tsha_span.begin, tsha_span.end - tsha_span.begin);
        wh.update(",\"tensors\":", 11);
        wh.update(text.data() + tensors_span.begin, tensors_span.end - tensors_span.begin);
        wh.update("}", 1);
        if (wh.final_hex() != m.weights_sha256) return fmt_err(path, "FITQ: meta.weights_sha256 mismatch");
    }

    if (opts.verify_payload) {
        // Part spans sorted by (offset, length), as parse_fitq validated them.
        std::vector<std::pair<uint64_t, uint64_t>> sorted_spans;
        for (const auto& rec : c.records_) {
            for (const auto& p : rec.parts) sorted_spans.emplace_back(p.offset, p.nbytes);
        }
        std::sort(sorted_spans.begin(), sorted_spans.end());
        Status st = verify_payload_bytes(f.fd, path, armature::format::kFitqPrefixBytes + H, c.records_, sorted_spans);
        if (!st.ok()) return st;
    }

    c.header_json_ = std::move(raw);
    *out           = std::move(c);
    return Status::Ok();
}

// =============================================================================================
// Record views / classification
// =============================================================================================
FitqTensorInfo fitq_tensor_info(const FitqRecord& rec) {
    FitqTensorInfo t;
    t.kind = rec.kind;
    t.code = rec.code;
    auto sat = [](uint64_t v) { return static_cast<uint32_t>(std::min<uint64_t>(v, std::numeric_limits<uint32_t>::max())); };
    if (!rec.shape.empty()) {
        t.rows = sat(rec.shape[0]);
        uint64_t cols = 1;
        for (size_t i = 1; i < rec.shape.size(); ++i) cols = rec.shape[i] != 0 && cols > UINT64_MAX / rec.shape[i] ? UINT64_MAX : cols * rec.shape[i];
        t.cols = sat(cols);
    }
    t.rot_in     = rec.rot_in;
    t.rot_out    = rec.rot_out;
    t.sign_block = rec.signs_block;
    t.unit       = rec.unit;
    std::strncpy(t.role, rec.role.c_str(), sizeof(t.role) - 1);
    std::strncpy(t.sign_in, rec.sign_in.c_str(), sizeof(t.sign_in) - 1);
    auto slice = [&](int32_t idx) {
        FitqPartSlice s;
        if (idx >= 0) {
            s.rel_offset  = rec.parts[static_cast<size_t>(idx)].offset;
            s.byte_length = rec.parts[static_cast<size_t>(idx)].nbytes;
        }
        return s;
    };
    t.primary   = slice(rec.primary);
    t.s_row     = slice(rec.s_row);
    t.out_signs = slice(rec.out_signs);
    return t;
}

FitqResidency fitq_classify_record(const FitqRecord& rec, const FitqLoadOptions& opts) {
    if (rec.is_unknown) return FitqResidency::Skip;
    if (opts.classify != nullptr) {
        const FitqTensorInfo info = fitq_tensor_info(rec);
        return opts.classify(info, rec.name, opts.classify_ctx);
    }
    if (rec.role == "table") return FitqResidency::UnwiredHostOnly;
    if (rec.role == "vision") return opts.skip_vision ? FitqResidency::Skip : FitqResidency::Wired;
    return FitqResidency::Wired;
}

// =============================================================================================
// Residency planner (§2.2.4)
// =============================================================================================
namespace {

constexpr uint64_t kPage = kDynamoPageAlign;  // 16 KiB

struct PPart {
    uint64_t      off, end;  // absolute file offsets
    FitqResidency cls;
};

Status layout_err(const std::string& path, const std::string& detail) {
    return Status::Err(ErrorCode::FormatError, std::string(DYNAMO_FITQ_REPACK_HINT) + " (" + detail + "; " + path + ")");
}

// Index of the first part whose end > x (parts are sorted and non-overlapping, so ends are sorted too).
size_t first_ending_after(const std::vector<PPart>& v, uint64_t x) {
    return static_cast<size_t>(std::partition_point(v.begin(), v.end(), [&](const PPart& p) { return p.end <= x; }) - v.begin());
}

// True when a part of class != `self` (or exactly == `only` when `only_cls`) overlaps [a, b).
bool other_class_in(const std::vector<PPart>& v, uint64_t a, uint64_t b, FitqResidency self) {
    for (size_t i = first_ending_after(v, a); i < v.size() && v[i].off < b; ++i) {
        if (v[i].cls != self) return true;
    }
    return false;
}

bool class_in(const std::vector<PPart>& v, uint64_t a, uint64_t b, FitqResidency cls) {
    for (size_t i = first_ending_after(v, a); i < v.size() && v[i].off < b; ++i) {
        if (v[i].cls == cls) return true;
    }
    return false;
}

uint64_t class_bytes_in(const std::vector<PPart>& v, uint64_t a, uint64_t b, FitqResidency cls) {
    uint64_t total = 0;
    for (size_t i = first_ending_after(v, a); i < v.size() && v[i].off < b; ++i) {
        if (v[i].cls != cls) continue;
        total += std::min(v[i].end, b) - std::max(v[i].off, a);
    }
    return total;
}

struct Run {
    uint64_t      start, end;
    FitqResidency cls;
};

}  // namespace

Status plan_fitq_residency(const FitqContainer& c,
                           const FitqLoadOptions& opts,
                           uint64_t max_buffer_bytes,
                           FitqResidencyPlan* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "plan_fitq_residency: null out");
    const std::string& path = c.path();
    const auto&        recs = c.records();
    FitqResidencyPlan  plan;
    plan.residency.resize(recs.size());
    for (size_t i = 0; i < recs.size(); ++i) {
        const FitqResidency r = fitq_classify_record(recs[i], opts);
        if (static_cast<uint8_t>(r) > static_cast<uint8_t>(FitqResidency::Skip)) {
            return Status::Err(ErrorCode::InvalidArgument, "FITQ classify callback returned an invalid residency for '" + recs[i].name + "'");
        }
        plan.residency[i] = r;
    }
    // A record that stays resident may not depend on a Skip'd sign record.
    for (size_t i = 0; i < recs.size(); ++i) {
        if (plan.residency[i] == FitqResidency::Skip || recs[i].sign_in.empty()) continue;
        const FitqRecord* sr = c.find(recs[i].sign_in);
        if (sr != nullptr && plan.residency[static_cast<size_t>(sr - recs.data())] == FitqResidency::Skip) {
            return Status::Err(ErrorCode::FormatError, "FITQ '" + recs[i].name + "' depends on skipped sign_in '" + recs[i].sign_in + "' (" + path + ")");
        }
    }

    const uint64_t ds = c.data_start();
    std::vector<PPart> parts;
    for (size_t i = 0; i < recs.size(); ++i) {
        for (const auto& p : recs[i].parts) parts.push_back({ds + p.offset, ds + p.offset + p.nbytes, plan.residency[i]});
    }
    std::sort(parts.begin(), parts.end(), [](const PPart& a, const PPart& b) { return a.off < b.off || (a.off == b.off && a.end < b.end); });

    // 1. Pairwise byte-disjointness.
    uint64_t       max_end = 0;
    FitqResidency  max_cls = FitqResidency::Wired;
    for (const auto& p : parts) {
        if (p.off < max_end) {
            if (p.cls != max_cls) return layout_err(path, "byte overlap between residency classes");
            return Status::Err(ErrorCode::FormatError, "FITQ: overlapping parts within one residency class (" + path + ")");
        }
        if (p.end > max_end) {
            max_end = p.end;
            max_cls = p.cls;
        }
        const uint64_t len = p.end - p.off;
        switch (p.cls) {
            case FitqResidency::Wired: plan.wired_part_bytes += len; break;
            case FitqResidency::UnwiredHostOnly: plan.unwired_part_bytes += len; break;
            case FitqResidency::Skip: plan.skip_part_bytes += len; break;
        }
    }

    // 2. Maximal contiguous runs of UnwiredHostOnly / Skip parts (any other part ends a run; gaps are padding).
    std::vector<Run> uruns, sruns;
    {
        std::vector<Run> all;
        for (const auto& p : parts) {
            if (!all.empty() && all.back().cls == p.cls) {
                all.back().end = p.end;
            } else {
                all.push_back({p.off, p.end, p.cls});
            }
        }
        for (const auto& r : all) {
            if (r.cls == FitqResidency::UnwiredHostOnly) uruns.push_back(r);
            else if (r.cls == FitqResidency::Skip) sruns.push_back(r);
        }
    }
    if (uruns.size() > kFitqMaxUnwiredSpans) {
        return layout_err(path, "K=" + std::to_string(uruns.size()) + " unwired spans > " + std::to_string(kFitqMaxUnwiredSpans));
    }
    plan.skip_span_count = static_cast<uint32_t>(sruns.size());

    // 3. Only the first / last 16 KiB page of a run may be shared with another class.
    uint64_t boundary_pages = 0;
    {
        std::set<uint64_t> pages;
        for (const auto* rs : {&uruns, &sruns}) {
            for (const Run& r : *rs) {
                const uint64_t fp = r.start / kPage, lp = (r.end - 1) / kPage;
                if (lp >= fp + 2 && other_class_in(parts, (fp + 1) * kPage, lp * kPage, r.cls)) {
                    return layout_err(path, "another residency class inside an interior page of a run");
                }
                for (uint64_t pg : {fp, lp}) {
                    if (class_in(parts, pg * kPage, (pg + 1) * kPage, FitqResidency::Wired)) pages.insert(pg);
                }
            }
        }
        boundary_pages = pages.size();
    }
    plan.boundary_pinned_bytes = boundary_pages * kPage;

    // 4. Wired spans: 16 KiB outward-rounded, <= kMaxWeightResidencyShards, no unwired interior pages, no part split.
    struct Unit {
        uint64_t s, e;  // page aligned
    };
    std::vector<Unit> units;
    for (const auto& p : parts) {
        if (p.cls != FitqResidency::Wired) continue;
        const uint64_t ps = align_down_u64(p.off, kPage), pe = align_up_u64(p.end, kPage);
        if (!units.empty() && ps < units.back().e) units.back().e = std::max(units.back().e, pe);
        else units.push_back({ps, pe});
    }
    if (!units.empty()) {
        const size_t ngaps = units.size() - 1;
        std::vector<char>     forced(ngaps, 0), mergeable(ngaps, 0);
        std::vector<uint64_t> cost(ngaps, 0);
        for (size_t g = 0; g < ngaps; ++g) {
            const uint64_t a = units[g].e, b = units[g + 1].s;  // a < b (page aligned, non-empty)
            if (class_in(parts, a, b, FitqResidency::UnwiredHostOnly)) {
                forced[g] = 1;
            } else {
                cost[g]      = class_bytes_in(parts, a, b, FitqResidency::Skip);
                mergeable[g] = (cost[g] == 0) ? 1 : 0;
            }
        }
        uint64_t total = 0;
        for (const auto& u : units) total += u.e - u.s;

        auto build = [&](uint64_t target, const std::vector<char>& merge, std::vector<FitqSpanRange>* spans) {
            spans->clear();
            uint64_t cs = units[0].s, ce = units[0].e;
            for (size_t j = 1; j < units.size(); ++j) {
                const size_t g = j - 1;
                if (!forced[g] && merge[g] && units[j].e - cs <= target) {
                    ce = units[j].e;
                } else {
                    spans->push_back({cs, ce - cs});
                    cs = units[j].s;
                    ce = units[j].e;
                }
            }
            spans->push_back({cs, ce - cs});
        };
        // Free gaps (g == 0 distance between page-adjacent units) are always mergeable; padding-only gaps too.
        for (size_t g = 0; g < ngaps; ++g) {
            if (units[g].e == units[g + 1].s) mergeable[g] = 1;
        }

        uint64_t cap = max_buffer_bytes != 0 ? align_down_u64(max_buffer_bytes, kPage) : (64ULL << 30);
        if (cap == 0) cap = kPage;
        const uint64_t t_lo = std::max<uint64_t>(std::min<uint64_t>(1ULL << 30, cap),
                                                 align_up_u64((total + kMaxWeightResidencyShards - 1) / kMaxWeightResidencyShards, kPage));
        const uint64_t t_hi = std::max(cap, t_lo);

        auto solve = [&](const std::vector<char>& merge, std::vector<FitqSpanRange>* spans) -> bool {
            build(t_lo, merge, spans);
            if (spans->size() <= kMaxWeightResidencyShards) return true;
            std::vector<FitqSpanRange> probe;
            build(t_hi, merge, &probe);
            if (probe.size() > kMaxWeightResidencyShards) return false;
            uint64_t lo = t_lo, hi = t_hi;  // count(lo) > 20, count(hi) <= 20
            while (hi - lo > kPage) {
                const uint64_t mid = align_down_u64(lo + (hi - lo) / 2, kPage);
                if (mid <= lo) break;
                build(mid, merge, &probe);
                if (probe.size() <= kMaxWeightResidencyShards) hi = mid;
                else lo = mid;
            }
            build(hi, merge, spans);
            return spans->size() <= kMaxWeightResidencyShards;
        };

        std::vector<FitqSpanRange> spans;
        bool ok = solve(mergeable, &spans);
        if (!ok) {
            // Merge across Skip gaps, cheapest first, within the 1 MiB waste tolerance.
            std::vector<size_t> order;
            for (size_t g = 0; g < ngaps; ++g) {
                if (!forced[g] && !mergeable[g]) order.push_back(g);
            }
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cost[a] < cost[b]; });
            size_t   max_k  = 0;
            uint64_t budget = kFitqMaxWiredWasteBytes;
            for (size_t g : order) {
                if (cost[g] > budget) break;
                budget -= cost[g];
                ++max_k;
            }
            auto with_k = [&](size_t k) {
                std::vector<char> mg = mergeable;
                for (size_t i = 0; i < k; ++i) mg[order[i]] = 1;
                return mg;
            };
            ok = max_k > 0 && solve(with_k(max_k), &spans);
            if (ok) {
                size_t lo = 1, hi = max_k;  // smallest number of cheapest merges that fits in 20 spans
                std::vector<FitqSpanRange> probe;
                while (lo < hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (solve(with_k(mid), &probe)) hi = mid;
                    else lo = mid + 1;
                }
                ok = solve(with_k(hi), &spans);
            }
        }
        if (!ok) {
            return layout_err(path, "more than " + std::to_string(kMaxWeightResidencyShards) + " wired spans after splitting at unwired/skip gaps");
        }
        plan.wired_spans = std::move(spans);
        for (const auto& s : plan.wired_spans) plan.wired_waste_bytes += class_bytes_in(parts, s.file_offset, s.file_offset + s.length, FitqResidency::Skip);
        if (plan.wired_waste_bytes > kFitqMaxWiredWasteBytes) {
            return layout_err(path, std::to_string(plan.wired_waste_bytes) + " B of skipped bytes inside wired spans (> 1 MiB)");
        }
    }

    // 5. Unwired spans: one per host-only run, rounded outward to 16 KiB, clamped to the (rounded) file end.
    const uint64_t file_end = align_up_u64(c.file_bytes(), kPage);
    for (const Run& r : uruns) {
        const uint64_t s = align_down_u64(r.start, kPage), e = std::min(align_up_u64(r.end, kPage), file_end);
        plan.unwired_spans.push_back({s, e - s});
    }
    *out = std::move(plan);
    return Status::Ok();
}

// =============================================================================================
// BundleInfo synthesis
// =============================================================================================
void fitq_fill_bundle_info(const FitqContainer& c, const FitqResidencyPlan* plan, BundleInfo* out) {
    BundleInfo bi;
    bi.path           = c.path();
    bi.family         = ModelFamily::Unknown;  // the registry maps meta().model_type -> ModelFamily
    bi.format_version = 1;                     // FITQ container version; disambiguated by `container`
    bi.container      = BundleContainer::Fitq;
    bi.weight_tier    = 1;                     // family-scoped: "FITQ" tier in the owning backend's enum
    bi.draft_tier     = 0;
    bi.flags          = 0;
    bi.total_file_bytes   = c.file_bytes();
    bi.wired_data_offset  = c.data_start();
    uint64_t wired = 0, unwired = 0;
    if (plan != nullptr) {
        for (const auto& s : plan->wired_spans) wired += s.length;
        for (const auto& s : plan->unwired_spans) unwired += s.length;
        if (!plan->unwired_spans.empty()) bi.unwired_data_offset = plan->unwired_spans.front().file_offset;
    } else {
        wired = c.file_bytes() - c.data_start();
    }
    bi.wired_data_bytes   = wired;
    bi.unwired_data_bytes = unwired;

    // tokenizer: "tiktoken.model" listed in meta.source_files and present next to the container.
    for (const auto& f : c.meta().source_files) {
        if (f != "tiktoken.model") continue;
        const std::string& p   = c.path();
        const size_t       cut = p.find_last_of('/');
        const std::string  dir = (cut == std::string::npos) ? std::string(".") : p.substr(0, cut);
        struct stat sb{};
        if (::stat((dir + "/" + f).c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) bi.tokenizer_kind = TokenizerKind::Qwen4Tiktoken;
    }

    // model_fp = BLAKE3("dynamo.fitq.model_fp\0" || signature_hex(64) || weights_sha256_hex(64))  (21 + 64 + 64 B)
    std::string fp("dynamo.fitq.model_fp", 20);
    fp.push_back('\0');
    fp += c.meta().signature;
    fp += c.meta().weights_sha256;
    bi.model_fp  = format::blake3_hash(fp.data(), fp.size());
    bi.json_meta = c.header_json();
    *out         = std::move(bi);
}

Status peek_fitq_info(const std::string& path, BundleInfo* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "peek_fitq_info: null out");
    FitqContainer      c;
    FitqContainerOptions co;
    co.allow_overlap = true;
    Status st        = FitqContainer::open(path, co, &c);
    if (!st.ok()) return st;
    FitqResidencyPlan plan;
    const bool        planned = plan_fitq_residency(c, FitqLoadOptions{}, 0, &plan).ok();
    fitq_fill_bundle_info(c, planned ? &plan : nullptr, out);
    return Status::Ok();
}

}  // namespace dynamo

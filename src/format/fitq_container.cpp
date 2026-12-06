// src/format/fitq_container.cpp — FITQ v1.0 container reader (header-only pread), integrity, residency planner.
//
// Port of the reference reader's record rules (FORMAT.md §3-§5, §11.1) with Status instead of exceptions.
// Family-agnostic: no model tensor names appear in this file.

#include "format/fitq_container.hpp"

#include "format/fitq_codes.hpp"
#include "format/hash.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <stdexcept>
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
// Strict JSON (exact raw spans, int-vs-real, duplicate-key refusal)
// =============================================================================================
namespace {

struct JMember;

struct JVal {
    enum Kind : uint8_t { Null, Bool, Int, Real, String, Array, Object };
    Kind                 kind = Null;
    bool                 bval = false;
    bool                 ovf  = false;  // integer does not fit int64 (legal only outside shapes/offsets)
    int64_t              ival = 0;
    double               dval = 0.0;
    std::string          sval;
    std::vector<JVal>    arr;
    std::vector<JMember> obj;
    size_t               rb = 0, re = 0;  // raw byte span in the header text

    const JVal* find(std::string_view key) const noexcept;
};

struct JMember {
    std::string key;
    JVal        val;
};

const JVal* JVal::find(std::string_view key) const noexcept {
    if (kind != Object) return nullptr;
    for (const auto& m : obj) {
        if (m.key == key) return &m.val;
    }
    return nullptr;
}

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    JVal parse() {
        skip_ws();
        JVal v = parse_val(0);
        skip_ws();
        if (pos_ != s_.size()) fail("trailing characters after root value");
        return v;
    }

private:
    static constexpr int kMaxDepth = 128;

    [[noreturn]] static void fail(const char* msg) { throw std::runtime_error(std::string("FITQ JSON: ") + msg); }

    void skip_ws() noexcept {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) ++pos_;
    }
    char peek() const {
        if (pos_ >= s_.size()) fail("unexpected EOF");
        return s_[pos_];
    }
    static uint32_t hex4(std::string_view s, size_t p) {
        if (p + 4 > s.size()) fail("truncated \\u escape");
        uint32_t v = 0;
        for (size_t i = 0; i < 4; ++i) {
            const char c = s[p + i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else fail("invalid hex digit in \\u escape");
        }
        return v;
    }
    static void put_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_string() {
        if (peek() != '"') fail("expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20u) fail("unescaped control character in string");
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) fail("truncated string escape");
            const char e = s_[pos_++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4(s_, pos_);
                    pos_ += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 6 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') fail("unpaired high surrogate");
                        pos_ += 2;
                        const uint32_t lo = hex4(s_, pos_);
                        pos_ += 4;
                        if (lo < 0xDC00u || lo > 0xDFFFu) fail("invalid low surrogate");
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        fail("unpaired low surrogate");
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: fail("invalid escape sequence");
            }
        }
        fail("unterminated string");
    }

    JVal parse_number() {
        JVal v;
        v.rb = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) fail("invalid number");
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') fail("leading zero in number");
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            fail("invalid number");
        }
        bool real = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            real = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') fail("expected digit after '.'");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            real = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') fail("expected digit in exponent");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        v.re = pos_;
        const std::string tok(s_.substr(v.rb, v.re - v.rb));
        if (real) {
            v.kind = JVal::Real;
            char* endp = nullptr;
            v.dval = std::strtod(tok.c_str(), &endp);
            if (endp == nullptr || *endp != '\0' || !std::isfinite(v.dval)) fail("non-finite or malformed real");
        } else {
            v.kind = JVal::Int;
            char* endp = nullptr;
            errno = 0;
            const long long ll = std::strtoll(tok.c_str(), &endp, 10);
            if (errno == ERANGE) {
                v.ovf  = true;
                v.ival = 0;
            } else if (endp == nullptr || *endp != '\0') {
                fail("malformed integer");
            } else {
                v.ival = static_cast<int64_t>(ll);
            }
        }
        return v;
    }

    static void check_duplicates(const std::vector<JMember>& obj) {
        bool sorted = true;
        for (size_t i = 1; i < obj.size(); ++i) {
            if (!(obj[i - 1].key < obj[i].key)) {
                sorted = false;
                break;
            }
        }
        if (sorted) return;
        std::vector<std::string_view> keys;
        keys.reserve(obj.size());
        for (const auto& m : obj) keys.emplace_back(m.key);
        std::sort(keys.begin(), keys.end());
        for (size_t i = 1; i < keys.size(); ++i) {
            if (keys[i - 1] == keys[i]) fail("duplicate object key");
        }
    }

    JVal parse_val(int depth) {
        if (depth > kMaxDepth) fail("max nesting depth exceeded");
        skip_ws();
        const char c = peek();
        JVal v;
        if (c == '"') {
            v.kind = JVal::String;
            v.rb   = pos_;
            v.sval = parse_string();
            v.re   = pos_;
            return v;
        }
        if (c == '{') {
            v.kind = JVal::Object;
            v.rb   = pos_++;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                v.re = pos_;
                return v;
            }
            for (;;) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (peek() != ':') fail("expected ':'");
                ++pos_;
                JMember m;
                m.key = std::move(k);
                m.val = parse_val(depth + 1);
                v.obj.push_back(std::move(m));
                skip_ws();
                const char sep = peek();
                ++pos_;
                if (sep == ',') continue;
                if (sep == '}') break;
                fail("expected ',' or '}'");
            }
            v.re = pos_;
            check_duplicates(v.obj);
            return v;
        }
        if (c == '[') {
            v.kind = JVal::Array;
            v.rb   = pos_++;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                v.re = pos_;
                return v;
            }
            for (;;) {
                v.arr.push_back(parse_val(depth + 1));
                skip_ws();
                const char sep = peek();
                ++pos_;
                if (sep == ',') continue;
                if (sep == ']') break;
                fail("expected ',' or ']'");
            }
            v.re = pos_;
            return v;
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            v.kind = JVal::Bool;
            v.bval = true;
            v.rb   = pos_;
            pos_ += 4;
            v.re = pos_;
            return v;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            v.kind = JVal::Bool;
            v.rb   = pos_;
            pos_ += 5;
            v.re = pos_;
            return v;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            v.kind = JVal::Null;
            v.rb   = pos_;
            pos_ += 4;
            v.re = pos_;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail("unexpected character");
    }

    std::string_view s_;
    size_t           pos_ = 0;
};

// =============================================================================================
// Helpers
// =============================================================================================
Status fmt_err(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, msg + " (" + path + ")");
}

constexpr bool is_pow2(uint64_t x) noexcept { return x > 0 && (x & (x - 1)) == 0; }
constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept { return (v + a - 1) / a * a; }
constexpr uint64_t align_down_u64(uint64_t v, uint64_t a) noexcept { return v / a * a; }

bool is_hex64(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool valid_source_filename(std::string_view n) noexcept {
    if (n.empty() || n == "." || n == "..") return false;
    if (n.size() >= 5 && n.substr(n.size() - 5) == ".fitq") return false;
    for (char c : n) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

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
uint64_t rd_u64(const uint8_t* p) noexcept { return rd_u32(p) | (static_cast<uint64_t>(rd_u32(p + 4)) << 32); }

uint32_t exact_elem_size(std::string_view dt) noexcept {
    if (dt == "BOOL" || dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1;
    if (dt == "U16" || dt == "I16" || dt == "F16" || dt == "BF16") return 2;
    if (dt == "U32" || dt == "I32" || dt == "F32") return 4;
    if (dt == "U64" || dt == "I64" || dt == "F64") return 8;
    return 0;
}

bool allowed_keys(const JVal& rec, std::initializer_list<const char*> allowed, std::string* bad) {
    for (const auto& m : rec.obj) {
        bool ok = false;
        for (const char* a : allowed) {
            if (m.key == a) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            *bad = m.key;
            return false;
        }
    }
    return true;
}

// Parses one tensor record. Forward-compat deviations mark the record unknown (§11.1); malformed known
// records are hard errors.
Status parse_record(const std::string& path, const std::string& name, const JVal& jrec, FitqRecord* rec) {
    auto bad = [&](const std::string& msg) { return fmt_err(path, "FITQ '" + name + "': " + msg); };
    if (jrec.kind != JVal::Object) return bad("record is not an object");
    rec->name = name;

    const JVal* jk = jrec.find("kind");
    const JVal* jl = jrec.find("layer");
    const JVal* jr = jrec.find("role");
    const JVal* js = jrec.find("shape");
    const JVal* jp = jrec.find("parts");
    if (!jk || jk->kind != JVal::String || !jl || jl->kind != JVal::Int || !jr || jr->kind != JVal::String || !js ||
        js->kind != JVal::Array || !jp || jp->kind != JVal::Object || jp->obj.empty()) {
        return bad("malformed common keys (kind, layer, role, shape, parts)");
    }
    rec->kind_raw = jk->sval;
    rec->layer    = static_cast<int32_t>(jl->ival);
    rec->role     = jr->sval;
    for (const auto& d : js->arr) {
        if (d.kind != JVal::Int || d.ival < 0 || d.ovf) return bad("invalid shape entry");
        rec->shape.push_back(static_cast<uint64_t>(d.ival));
    }
    for (const auto& m : jp->obj) {
        const JVal& pv = m.val;
        if (pv.kind != JVal::Array || pv.arr.size() != 2 || pv.arr[0].kind != JVal::Int || pv.arr[0].ival < 0 ||
            pv.arr[0].ovf || pv.arr[1].kind != JVal::Int || pv.arr[1].ival <= 0 || pv.arr[1].ovf) {
            return bad("invalid part span '" + m.key + "'");
        }
        FitqPartRec pr;
        pr.name   = m.key;
        pr.offset = static_cast<uint64_t>(pv.arr[0].ival);
        pr.nbytes = static_cast<uint64_t>(pv.arr[1].ival);
        if ((pr.offset % kFitqPartAlign) != 0) return bad("part '" + m.key + "' offset is not 64 B aligned");
        if (pr.nbytes > std::numeric_limits<uint64_t>::max() - pr.offset) return bad("part span overflows");
        rec->parts.push_back(std::move(pr));
    }
    std::sort(rec->parts.begin(), rec->parts.end(),
              [](const FitqPartRec& a, const FitqPartRec& b) { return a.name < b.name; });

    auto part_idx = [&](std::string_view pn) -> int32_t {
        for (size_t i = 0; i < rec->parts.size(); ++i) {
            if (rec->parts[i].name == pn) return static_cast<int32_t>(i);
        }
        return -1;
    };
    auto nbytes_of = [&](int32_t i) -> uint64_t { return i < 0 ? 0 : rec->parts[static_cast<size_t>(i)].nbytes; };
    auto mark_unknown = [&](const std::string& why) {
        rec->is_unknown     = true;
        rec->unknown_reason = why;
        rec->kind           = FitqRecordKind::Unknown;
    };
    auto parts_within = [&](std::initializer_list<const char*> allowed) -> bool {
        for (const auto& p : rec->parts) {
            bool ok = false;
            for (const char* a : allowed) ok = ok || (p.name == a);
            if (!ok) {
                mark_unknown("unknown part '" + p.name + "'");
                return false;
            }
        }
        return true;
    };
    auto keys_within = [&](std::initializer_list<const char*> allowed) -> bool {
        std::string badkey;
        if (!allowed_keys(jrec, allowed, &badkey)) {
            mark_unknown("unknown key '" + badkey + "'");
            return false;
        }
        return true;
    };
    auto parse_rot = [&](bool with_sign) -> Status {
        const JVal* jri = jrec.find("rot_in");
        const JVal* jro = jrec.find("rot_out");
        const JVal* jsi = jrec.find("sign_in");
        if (!jri || jri->kind != JVal::Int || jri->ival <= 0 || jri->ovf || !jro || jro->kind != JVal::Int ||
            jro->ival <= 0 || jro->ovf || !jsi || (jsi->kind != JVal::String && jsi->kind != JVal::Null)) {
            return bad("invalid rot_in / rot_out / sign_in field types");
        }
        (void)with_sign;
        rec->rot_in  = static_cast<uint32_t>(std::min<int64_t>(jri->ival, std::numeric_limits<uint32_t>::max()));
        rec->rot_out = static_cast<uint32_t>(std::min<int64_t>(jro->ival, std::numeric_limits<uint32_t>::max()));
        if (!is_pow2(rec->rot_in) || (rec->shape[1] % rec->rot_in) != 0 || !is_pow2(rec->rot_out) ||
            (rec->shape[0] % rec->rot_out) != 0) {
            return bad("invalid rot_in / rot_out");
        }
        const bool has_sign = (jsi->kind == JVal::String);
        if (has_sign) rec->sign_in = jsi->sval;
        if ((rec->rot_in > 1) != has_sign) return bad("sign_in / rot_in mismatch");
        if (rec->sign_in.size() >= kDynamoNameMax) return bad("sign_in name too long");
        return Status::Ok();
    };
    auto check_out_signs = [&](uint64_t N) -> Status {
        const int32_t os = part_idx("out_signs");
        if (rec->rot_out > 1) {
            if (os < 0 || nbytes_of(os) != 4 * ((N + 31) / 32)) return bad("out_signs missing or wrong size");
            rec->out_signs = os;
        } else if (os >= 0) {
            return bad("unexpected out_signs when rot_out == 1");
        }
        return Status::Ok();
    };
    auto mat_shape_ok = [&]() {
        return rec->shape.size() == 2 && rec->shape[0] > 0 && rec->shape[1] > 0 && (rec->shape[0] % 16) == 0 &&
               (rec->shape[1] % 16) == 0;
    };

    const std::string_view kind = rec->kind_raw;
    if (kind == "packed") {
        rec->kind = FitqRecordKind::Packed;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "code", "effort", "unit", "centre", "L", "kS", "V",
                         "rot_in", "rot_out", "sign_in"}) &&
            parts_within({"streams", "s_row", "out_signs"})) {
            const JVal* jc  = jrec.find("code");
            const JVal* je  = jrec.find("effort");
            const JVal* ju  = jrec.find("unit");
            const JVal* jce = jrec.find("centre");
            const JVal* jL  = jrec.find("L");
            const JVal* jkS = jrec.find("kS");
            const JVal* jV  = jrec.find("V");
            if (!jc || jc->kind != JVal::String) return bad("missing or invalid code");
            rec->code_raw = jc->sval;
            rec->code     = format::fitq_code_from_name(jc->sval);
            if (rec->code == FitqCode::Unknown) {
                mark_unknown("unknown code type '" + rec->code_raw + "'");
            } else {
                const format::FitqCodeSpec* sp = format::fitq_code_spec(rec->code);
                if (!je || je->kind != JVal::String || !ju || ju->kind != JVal::Real || !jce || jce->kind != JVal::Real ||
                    !jL || jL->kind != JVal::Int || !jkS || jkS->kind != JVal::Int || !jV || jV->kind != JVal::Int) {
                    return bad("invalid field types");
                }
                const double ud = ju->dval;
                const float  uf = static_cast<float>(ud);
                if (!std::isfinite(ud) || ud <= 0.0 || static_cast<double>(uf) != ud) {
                    return bad("unit must be a finite positive exact fp32");
                }
                rec->unit = uf;
                if (jce->dval != sp->centre() || jL->ival != static_cast<int64_t>(sp->L) ||
                    jkS->ival != static_cast<int64_t>(sp->kS) || jV->ival != static_cast<int64_t>(sp->V)) {
                    return bad("redundant code constants mismatch");
                }
                if (!mat_shape_ok()) return bad("shape must be [N,K], multiples of 16");
                Status st = parse_rot(true);
                if (!st.ok()) return st;
                const uint64_t N = rec->shape[0], K = rec->shape[1];
                const int32_t  si = part_idx("streams"), sr = part_idx("s_row");
                if (si < 0 || nbytes_of(si) != (N / 16) * (K / 16) * sp->W * 4ULL || sr < 0 || nbytes_of(sr) != 2 * N) {
                    return bad("streams / s_row size mismatch");
                }
                rec->primary = si;
                rec->s_row   = sr;
                st           = check_out_signs(N);
                if (!st.ok()) return st;
            }
        }
    } else if (kind == "plain8") {
        rec->kind = FitqRecordKind::Plain8;
        rec->code = FitqCode::Plain8;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "rot_in", "rot_out", "sign_in"}) &&
            parts_within({"u8", "s_row", "out_signs"})) {
            if (!mat_shape_ok()) return bad("shape must be [N,K], multiples of 16");
            Status st = parse_rot(true);
            if (!st.ok()) return st;
            const uint64_t N = rec->shape[0], K = rec->shape[1];
            const int32_t  u8 = part_idx("u8"), sr = part_idx("s_row");
            if (u8 < 0 || nbytes_of(u8) != N * K || sr < 0 || nbytes_of(sr) != 2 * N) return bad("u8 / s_row size mismatch");
            rec->primary = u8;
            rec->s_row   = sr;
            st           = check_out_signs(N);
            if (!st.ok()) return st;
        }
    } else if (kind == "int8row") {
        rec->kind     = FitqRecordKind::Int8Row;
        rec->code     = FitqCode::Int8Row;
        rec->rot_in   = 0;
        rec->rot_out  = 0;
        if (keys_within({"kind", "layer", "role", "shape", "parts"}) && parts_within({"scale", "u8"})) {
            if (rec->shape.size() != 2 || rec->shape[0] == 0 || rec->shape[1] == 0) return bad("shape must be [R, d]");
            const uint64_t R = rec->shape[0], d = rec->shape[1];
            const int32_t  sc = part_idx("scale"), u8 = part_idx("u8");
            if (sc < 0 || nbytes_of(sc) != 2 * R || u8 < 0 || nbytes_of(u8) != R * d) return bad("scale / u8 size mismatch");
            rec->primary = u8;
            rec->s_row   = sc;
        }
    } else if (kind == "exact") {
        rec->kind    = FitqRecordKind::Exact;
        rec->rot_in  = 0;
        rec->rot_out = 0;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "dtype"}) && parts_within({"data"})) {
            const JVal* jdt = jrec.find("dtype");
            if (!jdt || jdt->kind != JVal::String) return bad("missing or invalid dtype");
            rec->exact_dtype      = jdt->sval;
            rec->exact_elem_bytes = exact_elem_size(jdt->sval);
            if (rec->exact_elem_bytes == 0) {
                mark_unknown("unknown dtype '" + jdt->sval + "'");
            } else {
                uint64_t nelem = 1;
                for (uint64_t d : rec->shape) {
                    if (d != 0 && nelem > std::numeric_limits<uint64_t>::max() / d) return bad("shape overflows");
                    nelem *= d;
                }
                const int32_t di = part_idx("data");
                if (di < 0 || nbytes_of(di) != nelem * rec->exact_elem_bytes) return bad("data size mismatch");
                rec->primary = di;
                if (jdt->sval == "BF16") rec->code = FitqCode::Bf16;
                else if (jdt->sval == "I64") rec->code = FitqCode::I64;
            }
        }
    } else if (kind == "signs") {
        rec->kind    = FitqRecordKind::Signs;
        rec->code    = FitqCode::SignBits;
        rec->rot_in  = 0;
        rec->rot_out = 0;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "n", "block"}) && parts_within({"bits"})) {
            const JVal* jn = jrec.find("n");
            const JVal* jb = jrec.find("block");
            if (!jn || jn->kind != JVal::Int || jn->ival <= 0 || jn->ovf || !jb || jb->kind != JVal::Int ||
                jb->ival <= 0 || jb->ovf) {
                return bad("invalid n / block");
            }
            if (rec->shape.size() != 1 || rec->shape[0] != static_cast<uint64_t>(jn->ival)) return bad("shape != [n]");
            rec->signs_n     = static_cast<uint64_t>(jn->ival);
            rec->signs_block = static_cast<uint32_t>(std::min<int64_t>(jb->ival, std::numeric_limits<uint32_t>::max()));
            if (!is_pow2(rec->signs_block) || (rec->signs_n % rec->signs_block) != 0) {
                return bad("block must be a power of two dividing n");
            }
            const int32_t bi = part_idx("bits");
            if (bi < 0 || nbytes_of(bi) != 4 * ((rec->signs_n + 31) / 32)) return bad("bits size mismatch");
            rec->primary = bi;
        }
    } else {
        // Includes `packedrow` (not part of the engine's 5 storage kinds) and any future kind.
        mark_unknown("unsupported kind '" + rec->kind_raw + "'");
    }
    return Status::Ok();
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

    uint8_t prefix[16];
    if (!pread_exact(f.fd, prefix, 16, 0)) return Status::Err(ErrorCode::IoError, "failed to read FITQ prefix (" + path + ")");
    if (std::memcmp(prefix, "FITQ", 4) != 0) return fmt_err(path, "FITQ: bad magic (expected 'FITQ')");
    const uint32_t ver = rd_u32(prefix + 4);
    if (ver != 1) return fmt_err(path, "FITQ: unsupported container version " + std::to_string(ver));
    const uint64_t H = rd_u64(prefix + 8);
    if (H == 0 || H > kFitqMaxHeaderBytes || ((16 + H) % 64) != 0 || 16 + H > file_bytes) {
        return fmt_err(path, "FITQ: invalid header length H=" + std::to_string(H));
    }

    std::string raw(static_cast<size_t>(H), '\0');
    if (!pread_exact(f.fd, raw.data(), raw.size(), 16)) return Status::Err(ErrorCode::IoError, "failed to read FITQ header (" + path + ")");
    size_t json_len = raw.size();
    while (json_len > 0 && raw[json_len - 1] == ' ') --json_len;
    const size_t pad_len = raw.size() - json_len;
    if (json_len == 0 || pad_len >= 64) return fmt_err(path, "FITQ: header padding is not minimal");
    for (size_t i = 0; i < json_len; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c < 0x20u || c > 0x7Eu) return fmt_err(path, "FITQ: non-printable-ASCII byte in header JSON");
    }
    raw.resize(json_len);
    const std::string_view text = raw;

    FitqContainer c;
    c.path_         = path;
    c.file_bytes_   = file_bytes;
    c.header_bytes_ = H;

    JVal root;
    try {
        JsonParser parser(text);
        root = parser.parse();
    } catch (const std::exception& e) {
        return fmt_err(path, e.what());
    }
    if (root.kind != JVal::Object || root.obj.size() != 4) {
        return fmt_err(path, "FITQ: header must be an object with exactly 4 keys (format, version, meta, tensors)");
    }
    const JVal* j_format  = root.find("format");
    const JVal* j_version = root.find("version");
    const JVal* j_meta    = root.find("meta");
    const JVal* j_tensors = root.find("tensors");
    if (!j_format || j_format->kind != JVal::String || j_format->sval != "FITQ") return fmt_err(path, "FITQ: invalid 'format'");
    if (!j_version || j_version->kind != JVal::Int || j_version->ival != 1) return fmt_err(path, "FITQ: invalid 'version'");
    if (!j_meta || j_meta->kind != JVal::Object) return fmt_err(path, "FITQ: missing 'meta' object");
    if (!j_tensors || j_tensors->kind != JVal::Object) return fmt_err(path, "FITQ: missing 'tensors' object");

    FitqMetaSummary& m = c.meta_;
    if (const JVal* v = j_meta->find("snapshot"); v && v->kind == JVal::String) m.snapshot = v->sval;
    if (j_meta->find("sizes") != nullptr || j_meta->find("stats") != nullptr) {
        return fmt_err(path, "FITQ 1.0 header must not carry meta.sizes or meta.stats");
    }
    if (const JVal* v = j_meta->find("activation_route"); v && v->kind == JVal::String) m.activation_route = v->sval;
    if (const JVal* v = j_meta->find("partial")) {
        m.partial = (v->kind != JVal::Null);
        if (m.partial && !opts.allow_partial) return fmt_err(path, "FITQ: file is partial (meta.partial != null)");
    }

    const JVal* j_tsha = j_meta->find("tensor_sha256");
    const JVal* j_wsha = j_meta->find("weights_sha256");
    const JVal* j_sig  = j_meta->find("signature");
    if (!j_tsha || j_tsha->kind != JVal::Object) return fmt_err(path, "FITQ: missing meta.tensor_sha256");
    if (!j_wsha || j_wsha->kind != JVal::String || !is_hex64(j_wsha->sval)) return fmt_err(path, "FITQ: invalid meta.weights_sha256");
    if (!j_sig || j_sig->kind != JVal::String || !is_hex64(j_sig->sval)) return fmt_err(path, "FITQ: invalid meta.signature");
    m.weights_sha256 = j_wsha->sval;
    m.signature      = j_sig->sval;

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
        format::Sha256 wh;
        wh.update("{\"tensor_sha256\":", 17);
        wh.update(text.data() + j_tsha->rb, j_tsha->re - j_tsha->rb);
        wh.update(",\"tensors\":", 11);
        wh.update(text.data() + j_tensors->rb, j_tensors->re - j_tensors->rb);
        wh.update("}", 1);
        if (wh.final_hex() != m.weights_sha256) return fmt_err(path, "FITQ: meta.weights_sha256 mismatch");
    }

    // meta.names: exactly 4 non-empty strings.
    {
        const JVal* jn = j_meta->find("names");
        if (!jn || jn->kind != JVal::Object || jn->obj.size() != 4) return fmt_err(path, "FITQ: malformed meta.names");
        auto req = [&](const char* k, std::string* dst) -> bool {
            const JVal* v = jn->find(k);
            if (!v || v->kind != JVal::String || v->sval.empty()) return false;
            *dst = v->sval;
            return true;
        };
        if (!req("layers", &m.names_layers) || !req("experts", &m.names_experts) || !req("embedding", &m.names_embedding) ||
            !req("head", &m.names_head)) {
            return fmt_err(path, "FITQ: meta.names entries must be non-empty strings");
        }
    }
    if (const JVal* jm = j_meta->find("model"); jm && jm->kind == JVal::Object) {
        if (const JVal* v = jm->find("model_type"); v && v->kind == JVal::String) m.model_type = v->sval;
        if (m.model_type.empty()) {
            if (const JVal* cfg = jm->find("config"); cfg && cfg->kind == JVal::Object) {
                if (const JVal* v = cfg->find("model_type"); v && v->kind == JVal::String) m.model_type = v->sval;
            }
        }
        if (const JVal* v = jm->find("config_sha256"); v && v->kind == JVal::String) m.model_config_sha256 = v->sval;
    }
    if (const JVal* jd = j_meta->find("drafter"); jd && jd->kind != JVal::Null) {
        if (jd->kind != JVal::Object) return fmt_err(path, "FITQ: meta.drafter must be an object");
        const JVal* jt = jd->find("target");
        if (!jt || jt->kind != JVal::Object) return fmt_err(path, "FITQ: meta.drafter.target missing");
        const JVal* jmt = jt->find("model_type");
        const JVal* jcs = jt->find("config_sha256");
        if (!jmt || jmt->kind != JVal::String || jmt->sval.empty()) return fmt_err(path, "FITQ: meta.drafter.target.model_type invalid");
        if (!jcs || jcs->kind != JVal::String || !is_hex64(jcs->sval)) return fmt_err(path, "FITQ: meta.drafter.target.config_sha256 invalid");
        m.has_drafter                    = true;
        m.drafter_target_model_type      = jmt->sval;
        m.drafter_target_config_sha256   = jcs->sval;
        if (const JVal* jw = jt->find("weights_sha256"); jw && jw->kind != JVal::Null) {
            if (jw->kind != JVal::String || !is_hex64(jw->sval)) return fmt_err(path, "FITQ: meta.drafter.target.weights_sha256 invalid");
            m.drafter_target_weights_sha256 = jw->sval;
        }
        if (const JVal* jl = jd->find("linear"); jl && jl->kind == JVal::String) m.drafter_linear = jl->sval;
    }
    if (const JVal* jsf = j_meta->find("source_files"); jsf && jsf->kind != JVal::Null) {
        if (jsf->kind != JVal::Object) return fmt_err(path, "FITQ: meta.source_files must be an object");
        for (const auto& e : jsf->obj) {
            if (!valid_source_filename(e.key)) return fmt_err(path, "FITQ: invalid meta.source_files entry '" + e.key + "'");
            const JVal* jb = e.val.find("bytes");
            const JVal* jh = e.val.find("sha256");
            if (e.val.kind != JVal::Object || e.val.obj.size() != 2 || !jb || jb->kind != JVal::Int || jb->ival < 0 || !jh ||
                jh->kind != JVal::String || !is_hex64(jh->sval)) {
                return fmt_err(path, "FITQ: invalid meta.source_files['" + e.key + "']");
            }
            m.source_files.push_back(e.key);
        }
    }

    // tensor_sha256 <-> tensors 1:1
    if (j_tsha->obj.size() != j_tensors->obj.size()) return fmt_err(path, "FITQ: meta.tensor_sha256 key count != tensors");
    std::unordered_map<std::string_view, const JVal*> tsha;
    tsha.reserve(j_tsha->obj.size() * 2 + 1);
    for (const auto& e : j_tsha->obj) {
        if (e.val.kind != JVal::String || !is_hex64(e.val.sval)) return fmt_err(path, "FITQ: invalid tensor_sha256 for '" + e.key + "'");
        tsha.emplace(std::string_view(e.key), &e.val);
    }

    c.records_.reserve(j_tensors->obj.size());
    for (const auto& e : j_tensors->obj) {
        auto it = tsha.find(std::string_view(e.key));
        if (it == tsha.end()) return fmt_err(path, "FITQ: tensors contains '" + e.key + "' without tensor_sha256");
        FitqRecord rec;
        Status     st = parse_record(path, e.key, e.val, &rec);
        if (!st.ok()) return st;
        rec.tensor_sha256 = it->second->sval;
        c.records_.push_back(std::move(rec));
    }
    root = JVal{};  // free the DOM before the (large) bookkeeping below
    std::sort(c.records_.begin(), c.records_.end(), [](const FitqRecord& a, const FitqRecord& b) { return a.name < b.name; });
    c.rebuild_index();

    // Layout: every part 64 B aligned (checked per part), within the file, non-overlapping unless deferred.
    struct SpanRef {
        uint64_t off, len;
        uint32_t rec;
    };
    std::vector<SpanRef> spans;
    for (size_t i = 0; i < c.records_.size(); ++i) {
        for (const auto& p : c.records_[i].parts) spans.push_back({p.offset, p.nbytes, static_cast<uint32_t>(i)});
    }
    std::sort(spans.begin(), spans.end(), [](const SpanRef& a, const SpanRef& b) {
        return a.off < b.off || (a.off == b.off && a.len < b.len);
    });
    uint64_t max_end = 0;
    for (const auto& s : spans) {
        if (!opts.allow_overlap && s.off < max_end) {
            return fmt_err(path, "FITQ: overlapping parts (second part belongs to '" + c.records_[s.rec].name + "')");
        }
        max_end = std::max(max_end, s.off + s.len);
    }
    c.payload_end_ = max_end;
    if (16 + H + max_end != file_bytes) {
        return fmt_err(path, "FITQ: file size " + std::to_string(file_bytes) + " != expected " + std::to_string(16 + H + max_end));
    }

    // sign_in cross-record checks.
    for (const auto& rec : c.records_) {
        if (rec.is_unknown || (rec.kind != FitqRecordKind::Packed && rec.kind != FitqRecordKind::Plain8) || rec.rot_in <= 1) continue;
        const FitqRecord* sr = c.find(rec.sign_in);
        if (sr == nullptr || sr->kind != FitqRecordKind::Signs) {
            return fmt_err(path, "FITQ '" + rec.name + "': sign_in '" + rec.sign_in + "' does not name a signs record");
        }
        if (sr->signs_n != rec.shape[1] || sr->signs_block != rec.rot_in) {
            return fmt_err(path, "FITQ '" + rec.name + "': sign_in '" + rec.sign_in + "' (n, block) mismatch");
        }
    }

    if (opts.verify_payload) {
        std::vector<std::pair<uint64_t, uint64_t>> sorted_spans;
        sorted_spans.reserve(spans.size());
        for (const auto& s : spans) sorted_spans.emplace_back(s.off, s.len);
        Status st = verify_payload_bytes(f.fd, path, 16 + H, c.records_, sorted_spans);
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

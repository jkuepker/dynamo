#pragma once

// src/server/cli_parse.hpp — Strict CLI numeric parsers for dynamo-serve.
// Rejects leading signs/whitespace, trailing garbage, integer overflow, << 30 overflow, and NaN/Inf floats.

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace dynamo::cli {

inline constexpr uint64_t kMaxGiB = std::numeric_limits<uint64_t>::max() >> 30; // 17179869183 GiB

inline bool parse_u32(std::string_view sv, uint32_t* out) noexcept {
    if (sv.empty() || out == nullptr) return false;
    if (sv.front() < '0' || sv.front() > '9') return false;
    uint32_t val = 0;
    const char* begin = sv.data();
    const char* end   = sv.data() + sv.size();
    const auto res = std::from_chars(begin, end, val, 10);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    *out = val;
    return true;
}

inline bool parse_u64(std::string_view sv, uint64_t* out) noexcept {
    if (sv.empty() || out == nullptr) return false;
    if (sv.front() < '0' || sv.front() > '9') return false;
    uint64_t val = 0;
    const char* begin = sv.data();
    const char* end   = sv.data() + sv.size();
    const auto res = std::from_chars(begin, end, val, 10);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    *out = val;
    return true;
}

inline bool parse_gib_to_bytes(std::string_view sv, uint64_t* out_bytes) noexcept {
    if (out_bytes == nullptr) return false;
    uint64_t gb = 0;
    if (!parse_u64(sv, &gb) || gb > kMaxGiB) return false;
    *out_bytes = gb * (1ULL << 30);
    return true;
}

inline bool parse_f32(std::string_view sv, float* out) {
    if (sv.empty() || out == nullptr) return false;
    const char first = sv.front();
    if (first == ' ' || first == '\t' || first == '\n' || first == '\r' || first == '\v' || first == '\f') {
        return false;
    }
    std::string buf(sv);
    if (buf.find('\0') != std::string::npos) return false;
    errno = 0;
    char* endptr = nullptr;
    const float v = std::strtof(buf.c_str(), &endptr);
    if (endptr != buf.c_str() + buf.size()) return false;
    if (errno == ERANGE) return false;
    if (!std::isfinite(v)) return false;
    *out = v;
    return true;
}

inline bool parse_spec_cut(std::string_view sv, bool* out_adaptive, float* out_fixed_cut) {
    if (out_adaptive == nullptr || out_fixed_cut == nullptr) return false;
    if (sv == "adaptive") {
        *out_adaptive = true;
        return true;
    }
    float c = 0.0f;
    if (!parse_f32(sv, &c) || !std::isfinite(c) || c < 0.0f || c > 1.0f) {
        return false;
    }
    *out_adaptive  = false;
    *out_fixed_cut = c;
    return true;
}

} // namespace dynamo::cli

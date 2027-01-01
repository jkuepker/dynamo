#pragma once

// src/server/cli_parse.hpp — Strict CLI numeric parsers for dynamo-serve and dynamo-bench.
// Rejects leading whitespace (and signs on unsigned), trailing garbage, embedded NUL, overflow (incl. GiB -> bytes),
// hex floats, NaN/Inf and empty CSV items. Outputs are only written on success.

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

// Decimal int32 with an optional leading '-' ('+' is rejected).
inline bool parse_i32(std::string_view sv, int32_t* out) noexcept {
    if (sv.empty() || out == nullptr) return false;
    int32_t val = 0;
    const char* end = sv.data() + sv.size();
    const auto res = std::from_chars(sv.data(), end, val, 10);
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

namespace detail {

// Shared strtof/strtod front end: decimal or scientific notation only, fully consumed, finite, no ERANGE.
template <typename T>
inline bool parse_float(std::string_view sv, T (*conv)(const char*, char**), T* out) {
    if (sv.empty() || out == nullptr) return false;
    const char first = sv.front();
    if (first == ' ' || first == '\t' || first == '\n' || first == '\r' || first == '\v' || first == '\f') {
        return false;
    }
    // 'x' only appears in hex floats ("0x1p4"), which strtof/strtod would otherwise accept.
    if (sv.find_first_of("xX") != std::string_view::npos) return false;
    const std::string buf(sv);
    if (buf.find('\0') != std::string::npos) return false;
    errno = 0;
    char* endptr = nullptr;
    const T v = conv(buf.c_str(), &endptr);
    if (endptr != buf.c_str() + buf.size()) return false;
    if (errno == ERANGE) return false;
    if (!std::isfinite(v)) return false;
    *out = v;
    return true;
}

template <typename T>
inline bool parse_list(std::string_view sv, bool (*item)(std::string_view, T*) noexcept, std::vector<T>* out) {
    if (out == nullptr) return false;
    std::vector<T> vals;
    for (;;) {
        const size_t comma = sv.find(',');
        T v{};
        if (!item(sv.substr(0, comma), &v)) return false;  // also rejects empty items
        vals.push_back(v);
        if (comma == std::string_view::npos) break;
        sv.remove_prefix(comma + 1);
    }
    *out = std::move(vals);
    return true;
}

} // namespace detail

inline bool parse_f32(std::string_view sv, float* out) {
    return detail::parse_float<float>(sv, &std::strtof, out);
}

inline bool parse_f64(std::string_view sv, double* out) {
    return detail::parse_float<double>(sv, &std::strtod, out);
}

// Fractional GiB -> bytes (truncated). Negative values (including "-0") and products >= 2^64 are rejected.
inline bool parse_gib_f64_to_bytes(std::string_view sv, uint64_t* out_bytes) {
    if (out_bytes == nullptr) return false;
    double gib = 0.0;
    if (!parse_f64(sv, &gib) || std::signbit(gib)) return false;
    const double bytes = gib * 0x1p30;
    if (!(bytes < 0x1p64)) return false;
    *out_bytes = static_cast<uint64_t>(bytes);
    return true;
}

// Comma-separated integer lists. At least one item; no empty items or whitespace.
inline bool parse_u32_list(std::string_view sv, std::vector<uint32_t>* out) {
    return detail::parse_list<uint32_t>(sv, &parse_u32, out);
}

inline bool parse_i32_list(std::string_view sv, std::vector<int32_t>* out) {
    return detail::parse_list<int32_t>(sv, &parse_i32, out);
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

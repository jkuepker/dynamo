// tests/test_cli_parse.cpp — Round 5 regression & deterministic-seed randomized property tests:
//   Strict CLI numeric parsers (`server/cli_parse.hpp` used by `src/main_serve.cpp`):
//     - Rejects negative wraparound (`"-1"`), leading signs/spaces, trailing garbage (`"8080xyz"`),
//       integer overflow, `<< 30` overflow (`"17179869184"`), non-finite floats (`"nan"`, `"inf"`), hex floats,
//       and empty CSV items (helpers added for `src/main_bench.cpp`).

#include "server/cli_parse.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace dynamo::cli;

int g_failures = 0;

#define CLI_CHECK(cond, msg)                                                                    \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

void test_targeted_regressions() {
    // 1. parse_u32
    {
        uint32_t v = 999u;
        for (const char* bad : {"", "-1", "-0", "+1", "+8080", " 8080", "8080 ", "8080xyz", "8080.0",
                                "0x10", "4294967296", "99999999999999999999", "abc"}) {
            CLI_CHECK(!parse_u32(bad, &v), bad);
        }
        CLI_CHECK(!parse_u32("123", nullptr), "null out rejected");
        CLI_CHECK(parse_u32("0", &v) && v == 0u, "u32 0");
        CLI_CHECK(parse_u32("8080", &v) && v == 8080u, "u32 8080");
        CLI_CHECK(parse_u32("4294967295", &v) && v == UINT32_MAX, "u32 UINT32_MAX");
    }

    // 2. parse_u64
    {
        uint64_t v = 999u;
        for (const char* bad : {"", "-1", "-18446744073709551615", "+64", " 64", "64gb", "64 ",
                                "18446744073709551616", "99999999999999999999999"}) {
            CLI_CHECK(!parse_u64(bad, &v), bad);
        }
        CLI_CHECK(!parse_u64("64", nullptr), "null out rejected");
        CLI_CHECK(parse_u64("0", &v) && v == 0u, "u64 0");
        CLI_CHECK(parse_u64("18446744073709551615", &v) && v == UINT64_MAX, "u64 UINT64_MAX");
    }

    // 3. parse_gib_to_bytes (<< 30 overflow guard: kMaxGiB == 17179869183)
    {
        uint64_t bytes = 999u;
        for (const char* bad : {"", "-1", "8gb", "17179869184", "17179869185", "34359738368",
                                "18446744073709551615"}) {
            CLI_CHECK(!parse_gib_to_bytes(bad, &bytes), bad);
        }
        CLI_CHECK(parse_gib_to_bytes("0", &bytes) && bytes == 0ULL, "0 GiB");
        CLI_CHECK(parse_gib_to_bytes("1", &bytes) && bytes == (1ULL << 30), "1 GiB");
        CLI_CHECK(parse_gib_to_bytes("64", &bytes) && bytes == (64ULL << 30), "64 GiB");
        CLI_CHECK(parse_gib_to_bytes("17179869183", &bytes) && bytes == (kMaxGiB << 30),
                  "kMaxGiB exact boundary succeeds");
    }

    // 4. parse_f32 & parse_spec_cut (NaN / Inf / trailing garbage / range)
    {
        float f = 0.0f;
        for (const char* bad : {"", " ", " 0.5", "0.5 ", "0.5xyz", "nan", "NaN", "NAN", "-nan", "+nan",
                                "nan(123)", "inf", "-inf", "+inf", "Inf", "infinity", "-Infinity",
                                "1e40", "-1e40", "abc"}) {
            CLI_CHECK(!parse_f32(bad, &f), bad);
        }
        const std::string embedded_nul("0.5\0xyz", 7);
        CLI_CHECK(!parse_f32(embedded_nul, &f), "embedded nul rejected");

        bool adaptive = false;
        float cut = -1.0f;
        for (const char* bad : {"", "nan", "NaN", "-nan", "inf", "-inf", "+inf", "infinity",
                                "-0.001", "1.001", "2.0", "0.5xyz", " 0.5", "adaptive1"}) {
            CLI_CHECK(!parse_spec_cut(bad, &adaptive, &cut), bad);
        }
        CLI_CHECK(parse_spec_cut("adaptive", &adaptive, &cut) && adaptive, "spec-cut adaptive");
        CLI_CHECK(parse_spec_cut("0", &adaptive, &cut) && !adaptive && cut == 0.0f, "spec-cut 0");
        CLI_CHECK(parse_spec_cut("0.0", &adaptive, &cut) && !adaptive && cut == 0.0f, "spec-cut 0.0");
        CLI_CHECK(parse_spec_cut("0.5", &adaptive, &cut) && !adaptive && std::fabs(cut - 0.5f) < 1e-6f,
                  "spec-cut 0.5");
        CLI_CHECK(parse_spec_cut("1.0", &adaptive, &cut) && !adaptive && cut == 1.0f, "spec-cut 1.0");
    }

    std::printf("[PASS] test_targeted_regressions\n");
}

void test_bench_helper_regressions() {
    const std::string nul("1\0" "2", 3);

    int32_t i = 7;
    for (const char* bad : {"", "-", "+1", " 1", "1 ", "--1", "1-2", "0x1", "1.0", "2147483648", "-2147483649"}) {
        CLI_CHECK(!parse_i32(bad, &i) && i == 7, bad);
    }
    CLI_CHECK(!parse_i32(nul, &i) && !parse_i32("1", nullptr), "i32 NUL / null out");
    CLI_CHECK(parse_i32("2147483647", &i) && i == INT32_MAX, "INT32_MAX");
    CLI_CHECK(parse_i32("-2147483648", &i) && i == INT32_MIN, "INT32_MIN");

    double d = 7.0;
    for (const char* bad : {"", " 1", "\t1", "1 ", "1x", "0x10", "0X1p4", "-0x1", "nan", "inf", "-inf", "1e309",
                            "-1e309", "1e-400", "1,5", "--1"}) {
        CLI_CHECK(!parse_f64(bad, &d) && d == 7.0, bad);
    }
    CLI_CHECK(!parse_f64(nul, &d) && !parse_f64("1", nullptr), "f64 NUL / null out");
    CLI_CHECK(parse_f64("-2.5", &d) && d == -2.5, "f64 negative");
    CLI_CHECK(parse_f64("1e3", &d) && d == 1000.0, "f64 scientific");
    float f = 7.0f;
    CLI_CHECK(!parse_f32("0x1p-1", &f) && f == 7.0f, "f32 hex float rejected");

    uint64_t bytes = 7u;
    for (const char* bad : {"", "-1", "-0", "-0.5", " 1", "1gb", "nan", "inf", "0x10", "17179869184", "1e300"}) {
        CLI_CHECK(!parse_gib_f64_to_bytes(bad, &bytes) && bytes == 7u, bad);
    }
    CLI_CHECK(!parse_gib_f64_to_bytes(nul, &bytes) && !parse_gib_f64_to_bytes("1", nullptr), "gib NUL / null out");
    CLI_CHECK(parse_gib_f64_to_bytes("0", &bytes) && bytes == 0u, "gib 0");
    CLI_CHECK(parse_gib_f64_to_bytes("0.5", &bytes) && bytes == (1ULL << 29), "gib 0.5");
    CLI_CHECK(parse_gib_f64_to_bytes("64", &bytes) && bytes == (64ULL << 30), "gib 64");
    CLI_CHECK(parse_gib_f64_to_bytes("17179869183", &bytes) && bytes == (kMaxGiB << 30), "gib max");

    std::vector<uint32_t> u = {7u};
    for (const char* bad : {"", ",", "1,", ",1", "1,,2", "1, 2", " 1", "1 ", "-1", "1,-1", "+1", "1;2", "1,x",
                            "4294967296", "0x10"}) {
        CLI_CHECK(!parse_u32_list(bad, &u) && u == std::vector<uint32_t>{7u}, bad);
    }
    CLI_CHECK(!parse_u32_list(nul, &u) && !parse_u32_list("1", nullptr), "u32 list NUL / null out");
    CLI_CHECK(parse_u32_list("128,1024,4294967295", &u) && (u == std::vector<uint32_t>{128u, 1024u, UINT32_MAX}),
              "u32 list");

    std::vector<int32_t> s = {7};
    for (const char* bad : {"", "1,", "1,,2", "1, 2", "2147483648", "1,+2"}) {
        CLI_CHECK(!parse_i32_list(bad, &s) && s == std::vector<int32_t>{7}, bad);
    }
    CLI_CHECK(!parse_i32_list("1", nullptr), "i32 list null out");
    CLI_CHECK(parse_i32_list("200000,-1,0", &s) && (s == std::vector<int32_t>{200000, -1, 0}), "i32 list");

    std::printf("[PASS] test_bench_helper_regressions\n");
}

void test_bench_helper_property() {
    std::mt19937_64 rng(0xBE7C4C11ull);
    constexpr uint32_t kTrials = 2000u;

    for (uint32_t t = 0; t < kTrials; ++t) {
        // CSV roundtrip, then one random corruption that must reject the whole list without touching `out`.
        const size_t n = 1u + rng() % 8u;
        std::vector<uint32_t> u;
        std::vector<int32_t> s;
        std::string ucsv, scsv;
        for (size_t k = 0; k < n; ++k) {
            u.push_back(static_cast<uint32_t>(rng() >> (rng() % 64u)));
            s.push_back(static_cast<int32_t>(static_cast<uint32_t>(rng())));
            if (k > 0) {
                ucsv += ',';
                scsv += ',';
            }
            ucsv += std::to_string(u.back());
            scsv += std::to_string(s.back());
        }
        std::vector<uint32_t> got_u;
        std::vector<int32_t> got_s;
        CLI_CHECK(parse_u32_list(ucsv, &got_u) && got_u == u, "prop: u32 list roundtrip");
        CLI_CHECK(parse_i32_list(scsv, &got_s) && got_s == s, "prop: i32 list roundtrip");
        int32_t one = 0;
        CLI_CHECK(parse_i32(std::to_string(s[0]), &one) && one == s[0], "prop: i32 roundtrip");

        static constexpr char kJunk[] = {'x', ' ', '+', '.', ';', 'e', '\t', '\0'};
        const char junk = kJunk[rng() % sizeof(kJunk)];
        std::string bad = ucsv;
        bad.insert(rng() % (bad.size() + 1u), 1, junk);
        got_u = {7u};
        CLI_CHECK(!parse_u32_list(bad, &got_u) && got_u == std::vector<uint32_t>{7u}, "prop: junk rejects u32 list");
        const std::string empty_item = (rng() & 1u) ? ucsv + "," : "," + ucsv;
        CLI_CHECK(!parse_u32_list(empty_item, &got_u), "prop: empty item rejected");

        // f64 / GiB: exact roundtrip of q/1024 values, plus corruption.
        const uint64_t q = rng() % (1ULL << 40);
        const double want = static_cast<double>(q) / 1024.0;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", want);
        double d = -1.0;
        uint64_t bytes = 0;
        CLI_CHECK(parse_f64(buf, &d) && d == want, "prop: f64 roundtrip");
        CLI_CHECK(parse_gib_f64_to_bytes(buf, &bytes) && bytes == (q << 20), "prop: GiB bytes exact");
        const std::string neg = "-" + std::string(buf);
        CLI_CHECK(!parse_gib_f64_to_bytes(neg, &bytes), "prop: negative GiB rejected");
        CLI_CHECK(parse_f64(neg, &d) && d == -want, "prop: negative f64 accepted");

        const char tail = (junk == 'e' || junk == '.') ? 'q' : junk;  // "1." is a valid float
        CLI_CHECK(!parse_f64(std::string(buf) + tail, &d), "prop: trailing junk rejects f64");
        CLI_CHECK(!parse_gib_f64_to_bytes(std::string(buf) + tail, &bytes), "prop: trailing junk rejects GiB");
        std::snprintf(buf, sizeof(buf), "%a", want);
        CLI_CHECK(!parse_f64(buf, &d), "prop: hex float rejected");

        // GiB overflow boundary: everything >= 2^34 GiB must fail.
        const uint64_t over = (1ULL << 34) + rng() % (1ULL << 40);
        CLI_CHECK(!parse_gib_f64_to_bytes(std::to_string(over), &bytes), "prop: GiB overflow rejected");
    }

    std::printf("[PASS] test_bench_helper_property (%u trials)\n", kTrials);
}

void test_cli_parser_property() {
    std::mt19937_64 rng(0xC115AFE5ull);
    constexpr uint32_t kTrials = 2000u;

    // 1. Randomized u32 / u64 / GiB property test against exact 128-bit oracle.
    for (uint32_t t = 0; t < kTrials; ++t) {
        const uint32_t mode = static_cast<uint32_t>(rng() % 8u);
        if (mode == 0u) {
            // Valid u32
            const uint32_t x = static_cast<uint32_t>(rng());
            const std::string s = std::to_string(x);
            uint32_t got32 = 0;
            uint64_t got64 = 0;
            CLI_CHECK(parse_u32(s, &got32) && got32 == x, "prop: valid u32 roundtrips");
            CLI_CHECK(parse_u64(s, &got64) && got64 == x, "prop: valid u32 fits u64");
        } else if (mode == 1u) {
            // Negative integers must ALWAYS be rejected by u32, u64, gib!
            const uint64_t mag = 1u + (rng() % (1ULL << 40));
            const std::string s = "-" + std::to_string(mag);
            uint32_t g32 = 0;
            uint64_t g64 = 0;
            CLI_CHECK(!parse_u32(s, &g32), "prop: negative rejected by parse_u32");
            CLI_CHECK(!parse_u64(s, &g64), "prop: negative rejected by parse_u64");
            CLI_CHECK(!parse_gib_to_bytes(s, &g64), "prop: negative rejected by parse_gib_to_bytes");
        } else if (mode == 2u) {
            // Trailing garbage must ALWAYS be rejected!
            const uint64_t x = rng() % 100000u;
            static constexpr char kJunk[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.-/+ ";
            const char c = kJunk[rng() % (sizeof(kJunk) - 1u)];
            const std::string s = std::to_string(x) + c;
            uint32_t g32 = 0;
            uint64_t g64 = 0;
            CLI_CHECK(!parse_u32(s, &g32), "prop: trailing junk rejected by parse_u32");
            CLI_CHECK(!parse_u64(s, &g64), "prop: trailing junk rejected by parse_u64");
            CLI_CHECK(!parse_gib_to_bytes(s, &g64), "prop: trailing junk rejected by parse_gib_to_bytes");
        } else if (mode == 3u) {
            // Leading whitespace or '+' must ALWAYS be rejected!
            const uint64_t x = rng() % 100000u;
            const char lead = (rng() & 1u) ? ' ' : '+';
            const std::string s = std::string(1, lead) + std::to_string(x);
            uint32_t g32 = 0;
            uint64_t g64 = 0;
            CLI_CHECK(!parse_u32(s, &g32), "prop: leading char rejected by parse_u32");
            CLI_CHECK(!parse_u64(s, &g64), "prop: leading char rejected by parse_u64");
        } else if (mode == 4u) {
            // GiB boundary & 128-bit overflow oracle
            const uint64_t gb = (rng() & 1u)
                                    ? (kMaxGiB - (rng() % 1024u))
                                    : (kMaxGiB + 1u + (rng() % (1ULL << 32)));
            const unsigned __int128 exact = static_cast<unsigned __int128>(gb) << 30;
            const bool should_ok = exact <= static_cast<unsigned __int128>(UINT64_MAX);
            uint64_t got = 0;
            const bool ok = parse_gib_to_bytes(std::to_string(gb), &got);
            CLI_CHECK(ok == should_ok, "prop: parse_gib_to_bytes matches 128-bit overflow oracle");
            if (ok) {
                CLI_CHECK(got == static_cast<uint64_t>(exact), "prop: GiB byte product exact");
            }
        } else if (mode == 5u) {
            // u32 overflow (> UINT32_MAX)
            const uint64_t big = uint64_t(UINT32_MAX) + 1u + (rng() % 1000000u);
            uint32_t g32 = 0;
            uint64_t g64 = 0;
            const std::string s = std::to_string(big);
            CLI_CHECK(!parse_u32(s, &g32), "prop: >UINT32_MAX rejected by parse_u32");
            CLI_CHECK(parse_u64(s, &g64) && g64 == big, "prop: >UINT32_MAX accepted by parse_u64");
        } else if (mode == 6u) {
            // Random valid/invalid spec-cut floats
            const double x = (static_cast<double>(rng() % 3000u) - 1000.0) / 1000.0; // [-1.0, 2.0)
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.4f", x);
            bool ad = false;
            float c = -1.0f;
            const bool ok = parse_spec_cut(buf, &ad, &c);
            const bool want_ok = (x >= 0.0 && x <= 1.0);
            CLI_CHECK(ok == want_ok, "prop: parse_spec_cut range check exact");
            if (ok) {
                CLI_CHECK(!ad && std::isfinite(c) && c >= 0.0f && c <= 1.0f, "prop: spec-cut finite in [0,1]");
            }
        } else {
            // Random NaN / Inf / suffix mutations
            static constexpr const char* kSpecial[] = {"nan", "NaN", "-nan", "inf", "-inf", "+inf", "infinity",
                                                       "1e39", "-1e39", "0.5f", "0.5x", "0.5 "};
            const char* s = kSpecial[rng() % (sizeof(kSpecial) / sizeof(kSpecial[0]))];
            bool ad = false;
            float c = 0.0f;
            CLI_CHECK(!parse_spec_cut(s, &ad, &c), "prop: special non-finite/garbage spec-cut rejected");
            CLI_CHECK(!parse_f32(s, &c), "prop: special non-finite/garbage f32 rejected");
        }
    }

    std::printf("[PASS] test_cli_parser_property (%u trials)\n", kTrials);
}

} // namespace

int main() {
    std::printf("=== CLI Parser Round 5 Safety & Property Suite ===\n");
    test_targeted_regressions();
    test_cli_parser_property();
    test_bench_helper_regressions();
    test_bench_helper_property();
    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== CLI PARSER ROUND 5 SAFETY SUITE PASSED ===\n");
    return 0;
}

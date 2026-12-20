#pragma once

// src/format/fitq_codes.hpp — FITQ v1.0 trellis code table (7 codes): the container fields derive from
// `armature::format::kFitqCodeSpecs` (FITQ FORMAT.md §6.6), extended with the split-trellis geometry the
// kernels need, and cross-checked by `static_assert`s.
//
//   monolithic SyAv codes  t2 / t2p5 / t3 : r = (x*K_syav[t&3] & 0x87878787)*0x11 + x*K_syav[t&3]
//   split codes            t3p5 (Q2) / t4 / t5 / t6 (Q3):  r = sc*coarse(x,t) + delta*fine(t)
//
// Per 16x16 tile (256 values = 64 four-value steps): coarse ring B_c = 64*kS_c bits (cyclic window of
// L bits), fine stream = 256*f_bits bits. Family-agnostic (AGENTS.md §2.3).

#include "dynamo/format.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace dynamo::format {

inline constexpr uint32_t kFitqNumTrellisCodes = 7;
inline constexpr uint32_t kFitqTileValues      = 256;  // one 16x16 tile
inline constexpr uint32_t kFitqStepsPerTile    = 64;   // V = 4 values per step

// Normative multiplier tables (FORMAT.md §6.6).
inline constexpr std::array<uint32_t, 4> kFitqKSyav = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
inline constexpr std::array<uint32_t, 4> kFitqK0    = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr std::array<uint32_t, 4> kFitqK1    = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct FitqCodeSpec {
    FitqCode    code;
    const char* name;
    uint32_t    V;          // values per step (always 4)
    uint32_t    L;          // window length in bits (32, or 24 for t3p5)
    uint32_t    kS;         // total bits per 4-value step
    uint32_t    W;          // u32 words per 16x16 tile (W_c + W_f for split codes)
    int32_t     centre256;  // centre = centre256 / 256.0
    uint32_t    kS_c;       // coarse bits per step (0 for monolithic)
    uint32_t    f_bits;     // fine bits per weight (0 monolithic; 2/3/4 split)
    bool        is_q2;      // t3p5 only (coarse_q2); other split codes use coarse_q3
    uint32_t    sc;         // coarse multiplier (0 for monolithic)
    uint32_t    delta;      // fine multiplier (0 for monolithic)
    uint32_t    W_c;        // coarse words per tile (== W for monolithic)
    uint32_t    W_f;        // fine words per tile (0 for monolithic)

    constexpr bool   is_split() const noexcept { return f_bits > 0; }
    constexpr double centre() const noexcept { return static_cast<double>(centre256) / 256.0; }
    constexpr double bpw() const noexcept { return static_cast<double>(kS) / 4.0; }
    constexpr uint32_t coarse_ring_bits() const noexcept { return kStepsPerTile() * (is_split() ? kS_c : kS); }
    constexpr uint32_t fine_bits_per_tile() const noexcept { return kFitqTileValues * f_bits; }
    constexpr uint32_t kStepsPerTile() const noexcept { return kFitqStepsPerTile; }
};

// The container-level fields (code, name, V, L, kS, W, centre256) come from `armature::format::kFitqCodeSpecs`
// (the table `parse_fitq` validates records against); only the split-trellis geometry that the kernels need
// (coarse/fine words, multipliers) is added here, and the static_asserts below pin both halves.
constexpr FitqCodeSpec fitq_make_spec(const armature::format::FitqCodeSpec& a, uint32_t kS_c, uint32_t f_bits, bool is_q2,
                                      uint32_t sc, uint32_t delta, uint32_t W_c, uint32_t W_f) noexcept {
    return {a.code, a.name, a.V, a.L, a.kS, a.W, a.centre256, kS_c, f_bits, is_q2, sc, delta, W_c, W_f};
}

inline constexpr std::array<FitqCodeSpec, kFitqNumTrellisCodes> kFitqCodeSpecs = {{
    //                                          kS_c f  q2     sc dl  W_c W_f
    fitq_make_spec(armature::format::kFitqCodeSpecs[0], 0, 0, false, 0, 0, 16,  0),  // t2
    fitq_make_spec(armature::format::kFitqCodeSpecs[1], 0, 0, false, 0, 0, 20,  0),  // t2p5
    fitq_make_spec(armature::format::kFitqCodeSpecs[2], 0, 0, false, 0, 0, 24,  0),  // t3
    fitq_make_spec(armature::format::kFitqCodeSpecs[3], 6, 2, true,  1, 4, 12, 16),  // t3p5
    fitq_make_spec(armature::format::kFitqCodeSpecs[4], 8, 2, false, 1, 4, 16, 16),  // t4
    fitq_make_spec(armature::format::kFitqCodeSpecs[5], 8, 3, false, 4, 7, 16, 24),  // t5
    fitq_make_spec(armature::format::kFitqCodeSpecs[6], 8, 4, false, 4, 3, 16, 32),  // t6
}};

// Spec for a trellis code (T2..T6); nullptr for Unknown / Plain8 / Int8Row / Bf16 / I64 / SignBits.
// (Qualify calls as `format::fitq_code_spec`: an unqualified call is ambiguous with armature's through ADL.)
constexpr const FitqCodeSpec* fitq_code_spec(FitqCode c) noexcept {
    const uint32_t i = static_cast<uint32_t>(c);
    return (i >= 1 && i <= kFitqNumTrellisCodes) ? &kFitqCodeSpecs[i - 1] : nullptr;
}

using armature::format::fitq_code_from_name;  // same entity: ADL-safe

// Compile-time traits, one specialization per trellis code.
template <FitqCode C>
struct FitqTraits {
    static constexpr const FitqCodeSpec& spec = kFitqCodeSpecs[static_cast<uint32_t>(C) - 1];
    static constexpr uint32_t L = spec.L, kS = spec.kS, kS_c = spec.kS_c, f_bits = spec.f_bits;
    static constexpr uint32_t sc = spec.sc, delta = spec.delta, W = spec.W, W_c = spec.W_c, W_f = spec.W_f;
    static constexpr int32_t  centre256 = spec.centre256;
    static constexpr bool     is_split = spec.is_split(), is_q2 = spec.is_q2;
};

// Words in one trellis ring of `nvals = 32*m` values (full tile: nvals = 256).
constexpr uint32_t fitq_ring_words(const FitqCodeSpec& s, uint32_t nvals) noexcept {
    if (nvals == 0 || (nvals % 32) != 0) return 0;
    const uint64_t steps = nvals / s.V;
    if (s.is_split()) {
        const uint64_t Bc = steps * s.kS_c;
        const uint64_t Wc = (Bc + 31) / 32;
        const uint64_t Wf = (static_cast<uint64_t>(nvals) * s.f_bits + 31) / 32;
        return static_cast<uint32_t>(Wc + Wf);
    }
    return static_cast<uint32_t>((steps * s.kS + 31) / 32);
}

// ---------------------------------------------------------------------------------------------
// Compile-time validation against the reference table (FORMAT.md §6.6 / magneto kFitqCodeSpecs).
// ---------------------------------------------------------------------------------------------
namespace detail {

constexpr bool codes_consistent() {
    for (uint32_t i = 0; i < kFitqNumTrellisCodes; ++i) {
        const FitqCodeSpec& s = kFitqCodeSpecs[i];
        if (static_cast<uint32_t>(s.code) != i + 1) return false;            // FitqCode enum mapping
        if (s.V != 4) return false;
        if (s.W != s.W_c + s.W_f) return false;                              // W = W_c + W_f
        if (fitq_ring_words(s, kFitqTileValues) != s.W) return false;        // 256-value ring word count
        if (s.is_split()) {
            if (s.kS != s.kS_c + 4 * s.f_bits) return false;                 // kS = kS_c + 4*f_bits
            if (s.W_c != 2 * s.kS_c) return false;                           // B_c = 64*kS_c -> 2*kS_c words
            if (s.W_f != 8 * s.f_bits) return false;                         // 256*f_bits bits
            if (s.coarse_ring_bits() != 64 * s.kS_c) return false;           // B_c = 64 * kS_c
            if (s.coarse_ring_bits() != 32 * s.W_c) return false;            // ring is word aligned (no pad)
            if (s.sc == 0 || s.delta == 0) return false;
        } else {
            if (s.W != 2 * s.kS || s.W_c != s.W || s.W_f != 0) return false;
            if (s.kS_c != 0 || s.sc != 0 || s.delta != 0 || s.is_q2) return false;
            if (s.coarse_ring_bits() != 32 * s.W) return false;
        }
        if (s.L > 32) return false;
    }
    return true;
}

}  // namespace detail

static_assert(detail::codes_consistent(), "FITQ code table internally inconsistent");
static_assert(kFitqCodeSpecs.size() == 7, "FITQ v1.0 has exactly 7 trellis codes");

// t2 / t2p5 / t3 (monolithic SyAv): 2.0 / 2.5 / 3.0 bpw.
static_assert(FitqTraits<FitqCode::T2>::L == 32 && FitqTraits<FitqCode::T2>::kS == 8 && FitqTraits<FitqCode::T2>::W == 16 &&
              FitqTraits<FitqCode::T2>::centre256 == 32347 && !FitqTraits<FitqCode::T2>::is_split, "t2");
static_assert(FitqTraits<FitqCode::T2p5>::L == 32 && FitqTraits<FitqCode::T2p5>::kS == 10 && FitqTraits<FitqCode::T2p5>::W == 20 &&
              FitqTraits<FitqCode::T2p5>::centre256 == 32347 && !FitqTraits<FitqCode::T2p5>::is_split, "t2p5");
static_assert(FitqTraits<FitqCode::T3>::L == 32 && FitqTraits<FitqCode::T3>::kS == 12 && FitqTraits<FitqCode::T3>::W == 24 &&
              FitqTraits<FitqCode::T3>::centre256 == 32347 && !FitqTraits<FitqCode::T3>::is_split, "t3");
// t3p5 (split Q2, L = 24): kS_c = 6, f = 2, sc = 1, delta = 4, W = 12 + 16.
static_assert(FitqTraits<FitqCode::T3p5>::L == 24 && FitqTraits<FitqCode::T3p5>::kS == 14 && FitqTraits<FitqCode::T3p5>::kS_c == 6 &&
              FitqTraits<FitqCode::T3p5>::f_bits == 2 && FitqTraits<FitqCode::T3p5>::sc == 1 && FitqTraits<FitqCode::T3p5>::delta == 4 &&
              FitqTraits<FitqCode::T3p5>::W_c == 12 && FitqTraits<FitqCode::T3p5>::W_f == 16 && FitqTraits<FitqCode::T3p5>::W == 28 &&
              FitqTraits<FitqCode::T3p5>::centre256 == 5376 && FitqTraits<FitqCode::T3p5>::is_q2, "t3p5");
// t4 / t5 / t6 (split Q3, L = 32).
static_assert(FitqTraits<FitqCode::T4>::L == 32 && FitqTraits<FitqCode::T4>::kS == 16 && FitqTraits<FitqCode::T4>::kS_c == 8 &&
              FitqTraits<FitqCode::T4>::f_bits == 2 && FitqTraits<FitqCode::T4>::sc == 1 && FitqTraits<FitqCode::T4>::delta == 4 &&
              FitqTraits<FitqCode::T4>::W_c == 16 && FitqTraits<FitqCode::T4>::W_f == 16 && FitqTraits<FitqCode::T4>::W == 32 &&
              FitqTraits<FitqCode::T4>::centre256 == 7296 && !FitqTraits<FitqCode::T4>::is_q2, "t4");
static_assert(FitqTraits<FitqCode::T5>::L == 32 && FitqTraits<FitqCode::T5>::kS == 20 && FitqTraits<FitqCode::T5>::kS_c == 8 &&
              FitqTraits<FitqCode::T5>::f_bits == 3 && FitqTraits<FitqCode::T5>::sc == 4 && FitqTraits<FitqCode::T5>::delta == 7 &&
              FitqTraits<FitqCode::T5>::W_c == 16 && FitqTraits<FitqCode::T5>::W_f == 24 && FitqTraits<FitqCode::T5>::W == 40 &&
              FitqTraits<FitqCode::T5>::centre256 == 29312 && !FitqTraits<FitqCode::T5>::is_q2, "t5");
static_assert(FitqTraits<FitqCode::T6>::L == 32 && FitqTraits<FitqCode::T6>::kS == 24 && FitqTraits<FitqCode::T6>::kS_c == 8 &&
              FitqTraits<FitqCode::T6>::f_bits == 4 && FitqTraits<FitqCode::T6>::sc == 4 && FitqTraits<FitqCode::T6>::delta == 3 &&
              FitqTraits<FitqCode::T6>::W_c == 16 && FitqTraits<FitqCode::T6>::W_f == 32 && FitqTraits<FitqCode::T6>::W == 48 &&
              FitqTraits<FitqCode::T6>::centre256 == 28800 && !FitqTraits<FitqCode::T6>::is_q2, "t6");
// Bit rings B_c = 64 * kS_c.
static_assert(kFitqCodeSpecs[3].coarse_ring_bits() == 384 && kFitqCodeSpecs[4].coarse_ring_bits() == 512 &&
              kFitqCodeSpecs[5].coarse_ring_bits() == 512 && kFitqCodeSpecs[6].coarse_ring_bits() == 512, "split coarse rings");
// FitqCode enum values (format.hpp): T2..T6 = 1..7, Plain8 = 8, Int8Row = 9.
static_assert(static_cast<uint8_t>(FitqCode::T2) == 1 && static_cast<uint8_t>(FitqCode::T6) == 7 &&
              static_cast<uint8_t>(FitqCode::Plain8) == 8 && static_cast<uint8_t>(FitqCode::Int8Row) == 9 &&
              static_cast<uint8_t>(FitqCode::Bf16) == 10 && static_cast<uint8_t>(FitqCode::I64) == 11 &&
              static_cast<uint8_t>(FitqCode::SignBits) == 12, "FitqCode on-disk values");
static_assert(fitq_code_from_name("t3p5") == FitqCode::T3p5 && fitq_code_from_name("t7") == FitqCode::Unknown, "name lookup");
static_assert(format::fitq_code_spec(FitqCode::Plain8) == nullptr &&
              format::fitq_code_spec(FitqCode::T6) == &kFitqCodeSpecs[6], "spec lookup");

}  // namespace dynamo::format

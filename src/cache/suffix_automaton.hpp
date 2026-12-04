#pragma once

// src/cache/suffix_automaton.hpp — Family-agnostic factory for the Stage-0 Suffix-Automaton drafter.
// `SuffixAutomaton::create` (include/dynamo/engine.hpp) proposes without any stop truncation; family
// engines pass their tokenizer's EOS / stop ids here so proposals stop strictly before them.

#include "dynamo/engine.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace dynamo::cache {

std::unique_ptr<SuffixAutomaton> create_suffix_automaton(uint32_t min_ngram,
                                                         uint32_t confident_match,
                                                         uint32_t max_copy_k,
                                                         uint32_t cooldown_steps,
                                                         std::vector<int32_t> stop_token_ids);

} // namespace dynamo::cache

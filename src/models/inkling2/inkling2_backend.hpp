#pragma once

// src/models/inkling2/inkling2_backend.hpp — Inkling2 `ModelBackend` singleton (roadmap §4.2, Appendix A).
// The only Inkling2 symbol the registry (`src/models/registry.cpp`) needs.

#include "dynamo/model_registry.hpp"

#include <string>

namespace dynamo::inkling2 {

// Immutable process-wide Inkling2 backend (`ModelFamily::Inkling2`, "inkling2").
const ModelBackend& backend() noexcept;

// v0.18.0 `dynamo-serve` DFlash2 drafter directory discovery (moved here per roadmap Appendix A):
// `<model_parent>/dflash2-prequant`, `weights/dflash2-prequant`, `.worktrees/weights/dflash2-prequant`
// (each needs `model.safetensors` + `config.json`), then `<hf hub>/models--incoai--Inkling-2-Mini-DFlash2`.
// Returns an empty string when nothing is found.
std::string discover_dflash2_dir(const std::string& model_path);

} // namespace dynamo::inkling2

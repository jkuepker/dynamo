// src/models/nemochonk/nc_graph.cpp — Temporary M0 engine stub (replaced in Step 6 by full Metal 4 NemoChonkEngine).

#include "nc_config.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"

#include <memory>

namespace dynamo::nemochonk {

Status create_nemochonk_engine(const EngineConfig& /*cfg*/, const BundleInfo& /*info*/, std::unique_ptr<Engine>* out) {
    if (out != nullptr) out->reset();
    return Status::Err(ErrorCode::Unsupported, "nemochonk: NemoChonkEngine runtime bring-up in progress");
}

} // namespace dynamo::nemochonk

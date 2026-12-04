// src/kernels/kernel_library.mm — Per-family `.metallib` path resolution (roadmap §3.2, §3.3).
//
// Family-agnostic (AGENTS.md §2.3): knows only the metallib FILE NAME handed in by the family backend
// (`ModelDefaults::metallib_name`, e.g. "inkling2.metallib"), never any family constant.
//
// Precedence (include/dynamo/kernels.hpp):
//   1. EngineConfig::metallib_path                    (explicit `--metallib <file>`)
//   2. EngineConfig::metallib_dir / metallib_name     (`--metallib-dir`)
//   3. $DYNAMO_METALLIB_DIR / metallib_name           (exported to every ctest by CMake)
//   4. DYNAMO_DEFAULT_METALLIB_DIR / metallib_name    (compile-time build directory)
// The first candidate that is set wins for (1) and (2): an explicit user choice that does not exist is a hard
// error (never silently fall through to a different library). (3) and (4) are probed in order and the first
// existing file is returned.

#include "dynamo/kernels.hpp"

#include <cstdlib>
#include <string>
#include <string_view>
#include <sys/stat.h>

#ifndef DYNAMO_DEFAULT_METALLIB_DIR
#define DYNAMO_DEFAULT_METALLIB_DIR ""
#endif

namespace dynamo {

namespace {

bool is_regular_file(const std::string& path) noexcept {
    if (path.empty()) return false;
    struct stat sb{};
    return ::stat(path.c_str(), &sb) == 0 && S_ISREG(sb.st_mode);
}

std::string join_path(std::string_view dir, std::string_view name) {
    std::string out(dir);
    if (!out.empty() && out.back() != '/') out.push_back('/');
    out.append(name);
    return out;
}

} // namespace

Status resolve_metallib_path(const EngineConfig& cfg,
                             std::string_view metallib_name,
                             std::string* out_path) {
    if (out_path == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "resolve_metallib_path: null out_path");
    }
    out_path->clear();

    // 1. Explicit file override.
    if (!cfg.metallib_path.empty()) {
        if (!is_regular_file(cfg.metallib_path)) {
            return Status::Err(ErrorCode::IoError,
                               "metallib not found (--metallib): " + cfg.metallib_path);
        }
        *out_path = cfg.metallib_path;
        return Status::Ok();
    }

    if (metallib_name.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "resolve_metallib_path: empty metallib_name and no explicit metallib_path");
    }

    // 2. Explicit directory override.
    if (!cfg.metallib_dir.empty()) {
        std::string cand = join_path(cfg.metallib_dir, metallib_name);
        if (!is_regular_file(cand)) {
            return Status::Err(ErrorCode::IoError, "metallib not found (--metallib-dir): " + cand);
        }
        *out_path = std::move(cand);
        return Status::Ok();
    }

    std::string tried;
    // 3. Environment directory.
    if (const char* env = std::getenv(kMetallibDirEnv); env != nullptr && env[0] != '\0') {
        std::string cand = join_path(env, metallib_name);
        if (is_regular_file(cand)) {
            *out_path = std::move(cand);
            return Status::Ok();
        }
        tried += " $" + std::string(kMetallibDirEnv) + "=" + cand;
    }

    // 4. Compile-time build directory default.
    constexpr std::string_view kDefaultDir = DYNAMO_DEFAULT_METALLIB_DIR;
    if (!kDefaultDir.empty()) {
        std::string cand = join_path(kDefaultDir, metallib_name);
        if (is_regular_file(cand)) {
            *out_path = std::move(cand);
            return Status::Ok();
        }
        tried += " default=" + cand;
    }

    return Status::Err(ErrorCode::IoError,
                       "metallib '" + std::string(metallib_name) + "' not found; tried:" +
                           (tried.empty() ? std::string(" (no candidates configured)") : tried) +
                           " (use --metallib <file>, --metallib-dir <dir>, or $" + kMetallibDirEnv + ")");
}

} // namespace dynamo

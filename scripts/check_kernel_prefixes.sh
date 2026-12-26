#!/usr/bin/env bash
# scripts/check_kernel_prefixes.sh — enforce kernel-name prefixes (AGENTS.md §1.6, roadmap §3.3.5).
#
#   shaders/common/  kernels must start with `dyn_`
#   shaders/qwen4/   kernels must start with `qw4_`
#   shaders/inkling2/ is grandfathered (pre-existing Inkling names unchanged; new ones use `ink_` by review).
#
# Scans `kernel void <name>` and `[[kernel]] void <name>` declarations in *.metal, *.h and *.metalh
# (line comments stripped). Missing or empty directories pass. Exits 1 on any violation.
#
# Usage: scripts/check_kernel_prefixes.sh [repo_root]   (default: the repo containing this script)

set -eo pipefail

if [ $# -ge 1 ]; then
    ROOT="$1"
else
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$ROOT"

KERNEL_RE='(^|[^[:alnum:]_])kernel(\]\])?[[:space:]]+void[[:space:]]+[[:alpha:]_][[:alnum:]_]*'

violations=0
checked=0

check_dir() {
    local dir="$1" prefix="$2" f matches line lineno name
    [ -d "$dir" ] || return 0
    for f in "$dir"/*.metal "$dir"/*.h "$dir"/*.metalh; do
        [ -f "$f" ] || continue
        # Strip // comments (line numbers preserved), then list each declaration as `lineno:match`.
        matches="$(sed -e 's://.*$::' "$f" | grep -noE "$KERNEL_RE" || true)"
        [ -n "$matches" ] || continue
        while IFS= read -r line; do
            lineno="${line%%:*}"
            name="$(printf '%s\n' "${line#*:}" | sed -E 's/.*void[[:space:]]+//')"
            checked=$((checked + 1))
            case "$name" in
                "$prefix"*) ;;
                *)
                    echo "VIOLATION: $f:$lineno: kernel '$name' must start with '$prefix'" >&2
                    violations=$((violations + 1))
                    ;;
            esac
        done <<< "$matches"
    done
}

check_dir shaders/common       dyn_
check_dir shaders/qwen4        qw4_
check_dir shaders/muse_glimmer mg_
check_dir shaders/nemochonk    nc_

if [ "$violations" -gt 0 ]; then
    echo "check_kernel_prefixes: FAIL ($violations violation(s) in $checked kernel declaration(s))" >&2
    exit 1
fi
echo "check_kernel_prefixes: OK ($checked kernel declaration(s) checked in shaders/common, shaders/qwen4, shaders/muse_glimmer, shaders/nemochonk)"

#!/usr/bin/env bash
# scripts/fleetq_bench.sh — GPU build, G0-G3 verification & benchmark launcher for macOS Metal 4.
#
# Usage:
#   scripts/fleetq_bench.sh [--dry-run] <command> [args...]
#
# Commands:
#   build                 Configure + build Release binaries in `build/`
#   g0                    Run G0 unit tests (`test_metal_runtime`, `test_kernels_*`, `test_model_forward`, `test_cache`, `test_server_contract`)
#   bench [MODEL_PATH]    Run `dynamo-bench` paired ABBA & burst/sustained prefill sweep + optional `macmon`
#   accuracy [MODEL] [g2|g3|all] Launch `dynamo-serve` and run `tools/eval/verify_golden.py` (`g2` short/long, `g3` short/long/4k)
#   localeval [CELL]      Launch `dynamo-serve` and run `localeval` (`speed`, `quality`, `suite`, `accuracy`)
#
# Environment overrides:
#   USE_FLEETQ=1          Wrap commands with `fleetq run --host "${FLEETQ_HOST}"` (off by default)
#   HF_SNAPSHOT=<dir>     Path to local thinkingmachines/Inkling-2-Mini snapshot
#   DYNAMO_GOLDEN_DIR=<d> Path to golden reference top-20 .safetensors directory
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DYNAMO_ROOT="${DYNAMO_ROOT:-/opt/code/dynamo}"  # main checkout; shared weights/logs live under it
PY_TOOLS="${PY_TOOLS:-$(command -v python3 || echo python3)}"
LOCALEVAL_BIN="${LOCALEVAL_BIN:-$(command -v localeval || echo localeval)}"
HF_HUB="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"
if [[ -z "${HF_SNAPSHOT:-}" ]]; then
  for _cand in "${HF_HUB}/models--thinkingmachines--Inkling-2-Mini/snapshots"/*; do
    if [[ -f "${_cand}/model-00001-of-00001.safetensors" ]]; then
      HF_SNAPSHOT="${_cand}"
      break
    fi
  done
fi
DEFAULT_BUNDLE="${DEFAULT_BUNDLE:-${REPO_ROOT}/weights/inkling2-p12.dynamo}"
if [[ ! -f "${DEFAULT_BUNDLE}" && -f "${DYNAMO_ROOT}/.worktrees/weights/inkling2-p12.dynamo" ]]; then
  DEFAULT_BUNDLE="${DYNAMO_ROOT}/.worktrees/weights/inkling2-p12.dynamo"
fi
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
METALLIB="${METALLIB:-${BUILD_DIR}/metallib/inkling2.metallib}"  # one metallib per family
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
PORT="${DYNAMO_PORT:-8090}"
HOST="${DYNAMO_HOST:-127.0.0.1}"
USE_FLEETQ="${USE_FLEETQ:-0}"
FLEETQ_HOST="${FLEETQ_HOST:-$(hostname -s)}"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

CMD="${1:-}"
if [[ -z "${CMD}" ]]; then
  sed -n '2,12p' "${BASH_SOURCE[0]}"
  exit 2
fi
shift || true

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] %q' "$1"
    shift
    for a in "$@"; do printf ' %q' "$a"; done
    printf '\n'
  else
    "$@"
  fi
}

run_slot() {
  local fq_args="$1"
  local label="$2"
  local script="$3"
  if [[ "${USE_FLEETQ}" -eq 1 ]]; then
    # shellcheck disable=SC2086
    run_cmd fleetq run --host "${FLEETQ_HOST}" ${fq_args} --label "${label}" -- bash -c "${script}"
  else
    run_cmd bash -c "${script}"
  fi
}

mkdir -p "${LOG_DIR}"

case "${CMD}" in
  build)
    run_slot "--load cpu --mem 6 --expect 10" "dynamo: cmake build" "
      set -euo pipefail
      export DEVELOPER_DIR=\$(xcode-select -p)
      xcrun --sdk macosx --show-sdk-version
      cmake -S '${REPO_ROOT}' -B '${BUILD_DIR}' -DCMAKE_BUILD_TYPE=Release
      cmake --build '${BUILD_DIR}' -j\$(sysctl -n hw.ncpu)
    "
    ;;

  g0)
    run_slot "--exclusive --expect 15" "dynamo: G0 suite" "
      set -euo pipefail
      cd '${BUILD_DIR}'
      ctest --output-on-failure -V
    "
    ;;

  bench)
    MODEL_PATH="${1:-${DEFAULT_BUNDLE}}"
    STAMP="$(date +%Y%m%d-%H%M%S)"
    AB_OUT="${LOG_DIR}/bench-${STAMP}.json"
    MAC_OUT="${LOG_DIR}/macmon-${STAMP}.jsonl"
    run_slot "--exclusive --expect 20" "dynamo: speed ABBA" "
      set -euo pipefail
      export PATH=\"\${HOME}/bin:\$PATH\"
      export PYTHONPATH='${REPO_ROOT}'
      '${PY_TOOLS}' -m tools.eval.bench_ab \
        --bench-bin '${BUILD_DIR}/dynamo-bench' \
        --model '${MODEL_PATH}' \
        --cycles 6 \
        --burst-idle-gap 45 \
        --macmon-log '${MAC_OUT}' \
        --json-out '${AB_OUT}' \
        -- --tokenizer-dir '${HF_SNAPSHOT}' --metallib '${METALLIB}'
    "
    ;;

  accuracy)
    MODEL_PATH="${1:-${DEFAULT_BUNDLE}}"
    GATE="${2:-g2}"
    case "${GATE}" in
      g2|g3|all) ;;
      *) echo "Unsupported accuracy gate: ${GATE} (expected g2|g3|all)" >&2; exit 2 ;;
    esac
    STAMP="$(date +%Y%m%d-%H%M%S)"
    run_slot "--exclusive --expect 20" "dynamo: KL21 accuracy (${GATE})" "
      set -euo pipefail
      export PYTHONPATH='${REPO_ROOT}'
      '${BUILD_DIR}/dynamo-serve' \
        --model '${MODEL_PATH}' \
        --tokenizer-dir '${HF_SNAPSHOT}' \
        --metallib '${METALLIB}' \
        --host '${HOST}' --port '${PORT}' \
        --served-model-name thinkingmachines/Inkling-2-Mini \
        --spec off > '${LOG_DIR}/serve-acc-${STAMP}.log' 2>&1 &
      SRV_PID=\$!
      trap 'kill \${SRV_PID} 2>/dev/null || true; wait \${SRV_PID} 2>/dev/null || true' EXIT
      for _ in \$(seq 1 120); do
        if curl -sf \"http://${HOST}:${PORT}/health\" >/dev/null; then break; fi
        sleep 1
      done
      run_gate() {
        local g=\"\$1\"
        shift
        for pset in \"\$@\"; do
          '${PY_TOOLS}' -m tools.eval.verify_golden \
            --prompt-set \"\${pset}\" \
            --url \"http://${HOST}:${PORT}/v1\" \
            --model thinkingmachines/Inkling-2-Mini \
            --gate \"\${g}\" \
            --json-out \"${LOG_DIR}/golden-\${g}-\${pset}-${STAMP}.json\"
        done
      }
      case '${GATE}' in
        g2) run_gate g2 short long ;;
        g3) run_gate g3 short long 4k ;;
        all) run_gate g2 short long && run_gate g3 short long 4k ;;
      esac
    "
    ;;

  localeval)
    SUBCMD="${1:-suite}"
    MODEL_PATH="${2:-${DEFAULT_BUNDLE}}"
    SPEC_MODE="${3:-dflash}"
    STAMP="$(date +%Y%m%d-%H%M%S)"
    MAC_OUT="${LOG_DIR}/macmon-localeval-${STAMP}.jsonl"
    run_slot "--exclusive --expect 30" "dynamo: localeval ${SUBCMD}" "
      set -euo pipefail
      export PATH=\"\${HOME}/bin:\$PATH\"
      MAC_PID=''
      if command -v macmon >/dev/null 2>&1; then
        macmon pipe -i 250 > '${MAC_OUT}' 2>/dev/null &
        MAC_PID=\$!
      fi
      '${BUILD_DIR}/dynamo-serve' \
        --model '${MODEL_PATH}' \
        --tokenizer-dir '${HF_SNAPSHOT}' \
        --metallib '${METALLIB}' \
        --host '${HOST}' --port '${PORT}' \
        --served-model-name thinkingmachines/Inkling-2-Mini \
        --spec '${SPEC_MODE}' > '${LOG_DIR}/serve-localeval-${STAMP}.log' 2>&1 &
      SRV_PID=\$!
      trap 'kill \${SRV_PID} \${MAC_PID:-} 2>/dev/null || true; wait \${SRV_PID} \${MAC_PID:-} 2>/dev/null || true' EXIT
      for _ in \$(seq 1 120); do
        if curl -sf \"http://${HOST}:${PORT}/health\" >/dev/null; then break; fi
        sleep 1
      done
      if [[ '${SUBCMD}' == 'suite' ]]; then
        '${LOCALEVAL_BIN}' suite --url \"http://${HOST}:${PORT}/v1\" --model thinkingmachines/Inkling-2-Mini \
          --tokenizer-file '${HF_SNAPSHOT}' --no-queue --label \"dynamo-${SPEC_MODE}-${STAMP}\"
      elif [[ '${SUBCMD}' == 'speed' ]]; then
        '${LOCALEVAL_BIN}' speed --url \"http://${HOST}:${PORT}/v1\" --model thinkingmachines/Inkling-2-Mini \
          --sizes 128,1024,4096,16384 --gen 128 --reps 3 --no-queue --label \"dynamo-${SPEC_MODE}-${STAMP}\"
      else
        '${LOCALEVAL_BIN}' '${SUBCMD}' --url \"http://${HOST}:${PORT}/v1\" --model thinkingmachines/Inkling-2-Mini \
          --tokenizer-file '${HF_SNAPSHOT}' --no-queue
      fi
    "
    ;;

  *)
    echo "Unknown command: ${CMD}" >&2
    exit 2
    ;;
esac

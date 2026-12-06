#!/usr/bin/env bash
# scripts/p6_parity_35b.sh — P6b 35B parity gate (spec §5.3 P1b, §3.6 G1/G2) on Apple silicon.
#
#   G1  determinism   3x `dynamo-bench --mode golden-dump` on the FITQ-5.00bpw target; canonical dumps (wall-clock
#                     `eval_ms` stripped) must be byte-identical across all 3 runs (0-bit).
#   G2  KL21          `tools/eval/verify_golden.py` of the run-1 dumps vs the Qwen4 HF BF16 short + long goldens,
#                     mean KL21 <= 0.213097 (per-set ceilings G2_MAX_KL_SHORT / G2_MAX_KL_LONG).
#   G3  live parity   For each target+drafter combo, `dynamo-serve` at `--spec off`, `dflash2`, `suffix+dflash2`:
#                     10 diverse `temperature: 0` prompts must be 10/10 0-bit identical across the three specs, and the
#                     Prometheus `/metrics` contract must hold (off => no `vllm:spec_decode_*` / `dynamo_dflash2_*`;
#                     spec on => both present with draft tokens > 0).
#                       1. FITQ-5.00bpw  + DFlash2-FITQ-6.00bpw
#                       2. FP8 (.dynamo) + DFlash2-FITQ-6.00bpw
#                       3. FITQ-5.00bpw  + BF16 Dflash2 (safetensors dir)
#
# Usage:  scripts/p6_parity_35b.sh [--dry-run]
#
# Environment (all optional):
#   BUILD_DIR      build tree                         (default <repo>/build)
#   BENCH_BIN      dynamo-bench                       (default $BUILD_DIR/dynamo-bench)
#   SERVE_BIN      dynamo-serve                       (default $BUILD_DIR/dynamo-serve)
#   WEIGHTS_DIR    staged weights                     (default /opt/code/dynamo/.worktrees/weights)
#   VERIFY_PY      python with numpy for verify_golden (default /opt/code/TensorFold/.venv/bin/python3, else python3)
#   GOLDEN_DIR     Qwen4 goldens                      (default <repo>/tools/eval/golden/qwen4)
#   STAGES         space list of g1 g2 g3             (default "g1 g2 g3"; g2 needs g1's dumps from the same OUT_DIR)
#   G1_SETS        golden sets for G1/G2              (default "short long")
#   G2_MAX_KL      KL21 threshold, both sets          (default 0.213097)
#   G2_MAX_KL_SHORT / G2_MAX_KL_LONG   per-set override (spec §3.6 tight long gate: G2_MAX_KL_LONG=0.050)
#   DRAFT_FITQ / DRAFT_BF16 / FITQ_MODEL / FP8_MODEL   weight paths (BF16 default: .../Qwen4-35B-A3B-Dflash2/model.safetensors)
#   COMBOS         subset of "1 2 3"                  (default "1 2 3")
#   SPECS          spec modes per combo               (default "off dflash2 suffix+dflash2")
#   PORT_BASE      first port tried; a free one is picked upward from it (default 8090)
#   HOST           bind/connect host                  (default 127.0.0.1)
#   MAX_TOKENS     tokens per prompt                  (default 128)
#   READY_TIMEOUT  seconds to wait for /health        (default 900)
#   OUT_DIR        artifacts (dumps, responses, logs) (default <repo>/logs/p6_parity_<stamp>)
#   USE_FLEETQ=1   re-exec under `fleetq run --quiet gpu,cpu` (skipped when already inside fleetq)
#   DRY_RUN=1      same as --dry-run: print the plan/commands without running anything
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DRY_RUN="${DRY_RUN:-0}"
if [[ "${1:-}" == "--dry-run" ]]; then DRY_RUN=1; shift; fi
if [[ $# -gt 0 ]]; then echo "usage: $0 [--dry-run]" >&2; exit 2; fi

# ---- fleetq wrapper (no double wrapping) -----------------------------------------------------------------------------
inside_fleetq() {
  [[ -n "${P6_PARITY_UNDER_FLEETQ:-}" || -n "${FLEETQ_RUN_ID:-}" || -n "${FLEETQ_JOB_ID:-}" || -n "${FLEETQ_SLOT:-}" ]]
}
if [[ "${USE_FLEETQ:-0}" == "1" && "${DRY_RUN}" != "1" ]] && ! inside_fleetq; then
  if ! command -v fleetq >/dev/null 2>&1; then echo "USE_FLEETQ=1 but fleetq not found in PATH" >&2; exit 2; fi
  exec fleetq run --quiet gpu,cpu -- env P6_PARITY_UNDER_FLEETQ=1 bash "${BASH_SOURCE[0]}"
fi

# ---- configuration ---------------------------------------------------------------------------------------------------
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
BENCH_BIN="${BENCH_BIN:-${BUILD_DIR}/dynamo-bench}"
SERVE_BIN="${SERVE_BIN:-${BUILD_DIR}/dynamo-serve}"
WEIGHTS_DIR="${WEIGHTS_DIR:-/opt/code/dynamo/.worktrees/weights}"
VERIFY_PY="${VERIFY_PY:-/opt/code/TensorFold/.venv/bin/python3}"
if [[ ! -x "${VERIFY_PY}" ]]; then VERIFY_PY="$(command -v python3 || echo python3)"; fi
GOLDEN_DIR="${GOLDEN_DIR:-${REPO_ROOT}/tools/eval/golden/qwen4}"
STAGES="${STAGES:-g1 g2 g3}"
G1_SETS="${G1_SETS:-short long}"
G2_MAX_KL="${G2_MAX_KL:-0.213097}"
# Per-set KL21 ceilings; both default to the brief's 0.213097. Spec §3.6 soft gate for long is tighter: G2_MAX_KL_LONG=0.050
G2_MAX_KL_SHORT="${G2_MAX_KL_SHORT:-${G2_MAX_KL}}"
G2_MAX_KL_LONG="${G2_MAX_KL_LONG:-${G2_MAX_KL}}"
COMBOS="${COMBOS:-1 2 3}"
SPECS="${SPECS:-off dflash2 suffix+dflash2}"
PORT_BASE="${PORT_BASE:-8090}"
HOST="${HOST:-127.0.0.1}"
MAX_TOKENS="${MAX_TOKENS:-128}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/logs/p6_parity_${STAMP}}"
HELPER=(-m tools.eval.qwen4_parity_http)

FITQ_DIR="${WEIGHTS_DIR}/Qwen4-35B-A3B-FITQ-5.00bpw"
FITQ_MODEL="${FITQ_MODEL:-${FITQ_DIR}/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq}"
FP8_MODEL="${FP8_MODEL:-${WEIGHTS_DIR}/qwen4-35b-a3b-fp8.dynamo}"
DRAFT_FITQ="${DRAFT_FITQ:-${WEIGHTS_DIR}/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq}"
# BF16 drafter: the brief's exact file. `--draft-model` also accepts the containing directory (model.safetensors +
# config.json); override with DRAFT_BF16=${WEIGHTS_DIR}/Qwen4-35B-A3B-Dflash2 if the server wants the dir form.
DRAFT_BF16="${DRAFT_BF16:-${WEIGHTS_DIR}/Qwen4-35B-A3B-Dflash2/model.safetensors}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${FITQ_DIR}}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"

FAILURES=0
SERVER_PID=""

log()  { printf '[p6-parity] %s\n' "$*"; }
fail() { printf '[p6-parity] FAIL: %s\n' "$*" >&2; FAILURES=$((FAILURES + 1)); }
run()  {
  if [[ "${DRY_RUN}" == "1" ]]; then printf '[dry-run]'; printf ' %q' "$@"; printf '\n'; return 0; fi
  "$@"
}
py() { PYTHONPATH="${REPO_ROOT}" run "${VERIFY_PY}" "$@"; }

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" 2>/dev/null || true
    # bounded wait, then SIGKILL (GPU memory must be released before the next load)
    for _ in $(seq 1 30); do kill -0 "${SERVER_PID}" 2>/dev/null || break; sleep 1; done
    kill -9 "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap 'stop_server' EXIT
trap 'stop_server; exit 130' INT TERM

port_free() { ! (exec 3<>"/dev/tcp/${HOST}/$1") 2>/dev/null; }
pick_port() {
  local p="${PORT_BASE}"
  while ! port_free "${p}"; do p=$((p + 1)); [[ ${p} -lt $((PORT_BASE + 200)) ]] || { echo "no free port" >&2; return 1; }; done
  echo "${p}"
}

require_file() { [[ "${DRY_RUN}" == "1" || -e "$1" ]] || { fail "missing: $1"; return 1; }; }

stage_wanted() { [[ " ${STAGES} " == *" $1 "* ]]; }

mkdir -p "${OUT_DIR}"
log "repo=${REPO_ROOT} out=${OUT_DIR} stages='${STAGES}' verify_py=${VERIFY_PY}"
if [[ "${DRY_RUN}" != "1" ]]; then
  [[ -x "${BENCH_BIN}" ]] || { echo "missing BENCH_BIN ${BENCH_BIN}" >&2; exit 2; }
fi

# ---- G1: determinism + G2: KL21 --------------------------------------------------------------------------------------
if stage_wanted g1; then
  log "== G1: 3x golden-dump determinism on $(basename "${FITQ_MODEL}")"
  require_file "${FITQ_MODEL}" || true
  for set in ${G1_SETS}; do
    golden="${GOLDEN_DIR}/hf-${set}-top20.safetensors"
    require_file "${golden}" || continue
    for run_i in 1 2 3; do
      run "${BENCH_BIN}" --mode golden-dump --model "${FITQ_MODEL}" --tokenizer-dir "${TOKENIZER_DIR}" \
        --metallib-dir "${BUILD_DIR}/metallib" --spec off --golden "${golden}" \
        --json-out "${OUT_DIR}/dump-${set}-run${run_i}.json" > "${OUT_DIR}/dump-${set}-run${run_i}.log" 2>&1 \
        || { fail "golden-dump ${set} run ${run_i} (see ${OUT_DIR}/dump-${set}-run${run_i}.log)"; continue; }
    done
    if [[ "${DRY_RUN}" != "1" ]]; then
      if h="$(py "${HELPER[@]}" canon-hash "${OUT_DIR}"/dump-"${set}"-run{1,2,3}.json 2>/dev/null)"; then
        printf '%s\n' "${h}"
        uniq_n="$(printf '%s\n' "${h}" | awk '{print $1}' | sort -u | wc -l | tr -d ' ')"
        n_files="$(printf '%s\n' "${h}" | wc -l | tr -d ' ')"
        if [[ "${uniq_n}" == "1" && "${n_files}" == "3" ]]; then
          log "G1 ${set}: PASS (3/3 canonical dumps bit-identical)"
          cmp -s "${OUT_DIR}/dump-${set}-run1.json" "${OUT_DIR}/dump-${set}-run2.json" \
            && log "G1 ${set}: raw run1==run2 byte-identical too" || log "G1 ${set}: raw files differ only in eval_ms timing (canonical identical)"
        else
          fail "G1 ${set}: canonical dumps differ (${uniq_n} distinct hashes of ${n_files})"
        fi
      else
        fail "G1 ${set}: could not hash dumps (missing run outputs)"
      fi
    fi
  done
fi

if stage_wanted g2; then
  log "== G2: KL21 vs HF BF16 goldens (short <= ${G2_MAX_KL_SHORT}, long <= ${G2_MAX_KL_LONG})"
  for set in ${G1_SETS}; do
    golden="${GOLDEN_DIR}/hf-${set}-top20.safetensors"
    dump="${OUT_DIR}/dump-${set}-run1.json"
    max_kl="${G2_MAX_KL_SHORT}"
    [[ "${set}" == "long" ]] && max_kl="${G2_MAX_KL_LONG}"
    require_file "${golden}" || continue
    require_file "${dump}" || { log "G2 ${set}: no dump (run stage g1 first)"; continue; }
    if py -m tools.eval.verify_golden --golden "${golden}" --dump "${dump}" --gate none --max-kl "${max_kl}" \
         --json-out "${OUT_DIR}/kl21-${set}.json"; then
      log "G2 ${set}: PASS (<= ${max_kl})"
    else
      fail "G2 ${set}: KL21 gate failed (> ${max_kl})"
    fi
  done
fi

# ---- G3: live dynamo-serve T=0 parity + /metrics contract --------------------------------------------------------------
serve_and_probe() {  # combo_tag model draft spec
  local tag="$1" model="$2" draft="$3" spec="$4"
  local safe="${spec//+/_}" port url log_file
  log "-- ${tag} spec=${spec}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %q --model %q --spec %q%s ...\n' "${SERVE_BIN}" "${model}" "${spec}" "${draft:+ --draft-model ${draft}}"
    return 0
  fi
  port="$(pick_port)" || { fail "${tag}/${spec}: no free port"; return 1; }
  url="http://${HOST}:${port}"
  log_file="${OUT_DIR}/serve-${tag}-${safe}.log"
  local args=(--model "${model}" --tokenizer-dir "${TOKENIZER_DIR}" --metallib-dir "${BUILD_DIR}/metallib"
              --host "${HOST}" --port "${port}" --served-model-name "${SERVED_NAME}" --spec "${spec}")
  [[ "${spec}" != "off" ]] && args+=(--draft-model "${draft}")
  "${SERVE_BIN}" "${args[@]}" > "${log_file}" 2>&1 &
  SERVER_PID=$!
  local ready=0
  for _ in $(seq 1 "${READY_TIMEOUT}"); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then break; fi
    if curl -sf "${url}/health" >/dev/null 2>&1; then ready=1; break; fi
    sleep 1
  done
  if [[ ${ready} -ne 1 ]]; then
    fail "${tag}/${spec}: server not ready (see ${log_file})"; stop_server; return 1
  fi
  local rc=0
  py "${HELPER[@]}" gen --url "${url}/v1" --model "${SERVED_NAME}" --max-tokens "${MAX_TOKENS}" \
      --out "${OUT_DIR}/resp-${tag}-${safe}.json" || { fail "${tag}/${spec}: generation failed"; rc=1; }
  if [[ "${spec}" == "off" ]]; then
    py "${HELPER[@]}" metrics --url "${url}" --expect absent || { fail "${tag}/${spec}: /metrics contract (expected absent)"; rc=1; }
  else
    py "${HELPER[@]}" metrics --url "${url}" --expect present --require-draft-tokens \
      || { fail "${tag}/${spec}: /metrics contract (expected present, draft tokens > 0)"; rc=1; }
  fi
  stop_server
  return ${rc}
}

run_combo() {  # tag title model draft
  local tag="$1" title="$2" model="$3" draft="$4"
  log "== G3 combo ${tag}: ${title}"
  require_file "${model}" || return 0
  require_file "${draft}" || return 0
  local ok_specs=() spec
  for spec in ${SPECS}; do
    if serve_and_probe "${tag}" "${model}" "${draft}" "${spec}"; then ok_specs+=("${spec}"); fi
  done
  [[ "${DRY_RUN}" == "1" ]] && return 0
  local files=() safe
  for spec in ${SPECS}; do safe="${spec//+/_}"; files+=("${OUT_DIR}/resp-${tag}-${safe}.json"); done
  if py "${HELPER[@]}" compare "${files[@]}"; then
    log "G3 ${tag}: PASS (10/10 identical across: ${SPECS})"
  else
    fail "G3 ${tag}: T=0 parity broken across: ${SPECS}"
  fi
}

if stage_wanted g3; then
  if [[ "${DRY_RUN}" != "1" ]]; then
    [[ -x "${SERVE_BIN}" ]] || { echo "missing SERVE_BIN ${SERVE_BIN}" >&2; exit 2; }
  fi
  for c in ${COMBOS}; do
    case "${c}" in
      1) run_combo c1-fitq-dflash2fitq "FITQ-5.00bpw + DFlash2-FITQ-6.00bpw" "${FITQ_MODEL}" "${DRAFT_FITQ}" ;;
      2) run_combo c2-fp8-dflash2fitq  "FP8 + DFlash2-FITQ-6.00bpw"          "${FP8_MODEL}"  "${DRAFT_FITQ}" ;;
      3) run_combo c3-fitq-dflash2bf16 "FITQ-5.00bpw + BF16 Dflash2"         "${FITQ_MODEL}" "${DRAFT_BF16}" ;;
      *) fail "unknown combo '${c}'" ;;
    esac
  done
fi

if [[ ${FAILURES} -eq 0 ]]; then
  log "ALL PASS (artifacts: ${OUT_DIR})"
  exit 0
fi
log "${FAILURES} FAILURE(S) (artifacts: ${OUT_DIR})"
exit 1

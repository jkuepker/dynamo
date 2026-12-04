#!/usr/bin/env bash
# scripts/run_final_localeval.sh — Automated thermally-fair benchmark + G2/G3 KL21
# & L2 NVMe SSD cache suite across `p12`, `fp8attn`, and `turbo` tiers for `dynamo` (Inkling2).
#
# Usage:
#   scripts/run_final_localeval.sh [--dry-run] [--tiers p12,fp8attn,turbo-v4,turbo-v5] [--spec dflash,dflash-tree] \
#     [--dflash-model <dir>] [--dflash-k <N>] [--cooldown 45] [--kv-dtype bf16] [--long-context] [--skip-quality]
#
# Thermal-Fair Execution Order (direct local execution by default; set USE_FLEETQ=1 to wrap with fleetq):
#   1. Full G2/G3 KL21 verification (`tools.eval.verify_golden` short & long) + 3-tier L1/L2 NVMe SSD 16K TTFT
#      (including async SSD cold-prefill tax < 2% and WHT-128 KV reload) + 32K/64K WHT-128 long-context sweep
#      + optional `macmon` power summary across tiers.
#   2. PHASE 2A (ALL SPEED SWEEPS FIRST, WITH 45s IDLE COOLDOWN BETWEEN TIERS/SPECS):
#      For each tier and spec mode:
#        - 45 s thermal idle cooldown (restoring 1617 MHz burst baseline)
#        - `localeval probe` (contract, /v1/models max_model_len, /metrics vllm:* + dynamo_*, cached_tokens)
#        - `localeval speed --sizes 128,1024,4096,16384 --concurrency 4,16 --gen 256 --reps 3` (+ per-tier `macmon`)
#   3. PHASE 2B (LONG QUALITY SUITES STRICTLY AFTER ALL SPEED SWEEPS):
#      `localeval quality --bench gsm8k,ifeval` and `mmlu` 8x10 (so long MMLU never thermally clamps speed runs!).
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
GOLDEN_DIR="${DYNAMO_GOLDEN_DIR:-${REPO_ROOT}/golden}"
if [[ -z "${WEIGHTS_DIR:-}" ]]; then
  if [[ -d "${REPO_ROOT}/weights" ]]; then
    WEIGHTS_DIR="${REPO_ROOT}/weights"
  else
    WEIGHTS_DIR="${DYNAMO_ROOT}/.worktrees/weights"
  fi
fi
if [[ -z "${DFLASH_MODEL:-}" ]]; then
  if [[ -f "${WEIGHTS_DIR}/dflash2-prequant/model.safetensors" ]]; then
    DFLASH_MODEL="${WEIGHTS_DIR}/dflash2-prequant"
  else
    DFLASH_MODEL="${HF_HUB}/models--incoai--Inkling-2-Mini-DFlash2"
  fi
fi
USE_FLEETQ="${USE_FLEETQ:-0}"
FLEETQ_HOST="${FLEETQ_HOST:-$(hostname -s)}"
DFLASH_K="${DFLASH_K:-}"
DFLASH_PREC="${DFLASH_PREC:-}"
DFLASH_TREE="${DFLASH_TREE:-}"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
METALLIB="${METALLIB:-${BUILD_DIR}/metallib/inkling2.metallib}"  # one metallib per family
LOG_DIR="${LOG_DIR:-${DYNAMO_ROOT}/.worktrees/logs/final-localeval}"
SSD_CACHE_DIR="${SSD_CACHE_DIR:-${DYNAMO_ROOT}/.worktrees/ssd-bench-cache}"
PORT="${DYNAMO_PORT:-18090}"
HOST="${DYNAMO_HOST:-127.0.0.1}"

DRY_RUN=0
if [[ -f "${WEIGHTS_DIR}/inkling2-turbo-v5.dynamo" ]]; then
  TIERS_CSV="p12,fp8attn,turbo-v4,turbo-v5"
elif [[ -f "${WEIGHTS_DIR}/inkling2-turbo-v4.dynamo" ]]; then
  TIERS_CSV="p12,fp8attn,turbo-v2,turbo-v3,turbo-v4"
elif [[ -f "${WEIGHTS_DIR}/inkling2-turbo-v3.dynamo" ]]; then
  TIERS_CSV="p12,fp8attn,turbo-v2,turbo-v3"
else
  TIERS_CSV="p12,fp8attn,turbo-v2"
fi
SPEC_CSV="dflash-tree"
COOLDOWN_SEC=45
KV_DTYPE="bf16"
RUN_LONG_CTX=1
SKIP_QUALITY=0
JUDGE_MODE="${LOCALEVAL_JUDGE:-none}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --tiers)
      TIERS_CSV="$2"
      shift 2
      ;;
    --spec|--specs)
      SPEC_CSV="$2"
      shift 2
      ;;
    --dflash-model)
      DFLASH_MODEL="$2"
      shift 2
      ;;
    --dflash-k)
      DFLASH_K="$2"
      shift 2
      ;;
    --dflash-prec)
      DFLASH_PREC="$2"
      shift 2
      ;;
    --dflash-tree)
      DFLASH_TREE="1"
      shift
      ;;
    --no-dflash-tree)
      DFLASH_TREE="0"
      shift
      ;;
    --cooldown)
      COOLDOWN_SEC="$2"
      shift 2
      ;;
    --kv-dtype)
      KV_DTYPE="$2"
      shift 2
      ;;
    --long-context)
      RUN_LONG_CTX=1
      shift
      ;;
    --no-long-context)
      RUN_LONG_CTX=0
      shift
      ;;
    --skip-quality)
      SKIP_QUALITY=1
      shift
      ;;
    --judge)
      JUDGE_MODE="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,18p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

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
STAMP="$(date +%Y%m%d-%H%M%S)"

tier_bundle_path() {
  local tier="$1"
  case "${tier}" in
    p12)              echo "${WEIGHTS_DIR}/inkling2-p12.dynamo" ;;
    fp8attn|fp8_attn) echo "${WEIGHTS_DIR}/inkling2-fp8attn.dynamo" ;;
    turbo-v2|turbov2) echo "${WEIGHTS_DIR}/inkling2-turbo-v2.dynamo" ;;
    turbo-v3|turbov3) echo "${WEIGHTS_DIR}/inkling2-turbo-v3.dynamo" ;;
    turbo-v4|turbov4) echo "${WEIGHTS_DIR}/inkling2-turbo-v4.dynamo" ;;
    turbo-v5|turbov5) echo "${WEIGHTS_DIR}/inkling2-turbo-v5.dynamo" ;;
    turbo)
      if [[ -f "${WEIGHTS_DIR}/inkling2-turbo-v5.dynamo" ]]; then
        echo "${WEIGHTS_DIR}/inkling2-turbo-v5.dynamo"
      elif [[ -f "${WEIGHTS_DIR}/inkling2-turbo-v4.dynamo" ]]; then
        echo "${WEIGHTS_DIR}/inkling2-turbo-v4.dynamo"
      elif [[ -f "${WEIGHTS_DIR}/inkling2-turbo-v3.dynamo" ]]; then
        echo "${WEIGHTS_DIR}/inkling2-turbo-v3.dynamo"
      elif [[ -f "${WEIGHTS_DIR}/inkling2-turbo-v2.dynamo" ]]; then
        echo "${WEIGHTS_DIR}/inkling2-turbo-v2.dynamo"
      else
        echo "${WEIGHTS_DIR}/inkling2-turbo.dynamo"
      fi
      ;;
    *) echo "Unknown tier: ${tier}" >&2; exit 2 ;;
  esac
}

tier_gate() {
  local tier="$1"
  case "${tier}" in
    p12)              echo "g2" ;;
    fp8attn|fp8_attn) echo "g2" ;;
    turbo|turbo-v2|turbov2|turbo-v3|turbov3|turbo-v4|turbov4|turbo-v5|turbov5) echo "g3" ;;
    *)                echo "g3" ;;
  esac
}

is_dflash_spec() {
  local sm="$1"
  [[ "${sm}" == "dflash" || "${sm}" == "dflash2" || "${sm}" == "dflash-tree" || "${sm}" == "dflash-chain" || "${sm}" == "dflash-cascade" ]]
}

build_dflash_args() {
  local sm="$1"
  local args=""
  if is_dflash_spec "${sm}"; then
    args="--dflash-model '${DFLASH_MODEL}'"
    if [[ -n "${DFLASH_K}" ]]; then
      args="${args} --dflash-k '${DFLASH_K}'"
    fi
    if [[ -n "${DFLASH_PREC}" ]]; then
      args="${args} --dflash-prec '${DFLASH_PREC}'"
    fi
    if [[ -n "${DFLASH_TREE}" ]]; then
      args="${args} --dflash-tree '${DFLASH_TREE}'"
    fi
  fi
  echo "${args}"
}

IFS=',' read -r -a TIERS <<< "${TIERS_CSV}"
IFS=',' read -r -a SPECS <<< "${SPEC_CSV}"
SPEC_MODE="${SPECS[0]}"
BENCH_DFLASH_ARGS="$(build_dflash_args "${SPEC_MODE}")"

# Step 1: Across `p12`, `fp8attn`, and `turbo-v2`, run G2/G3 KL21 accuracy + 3-tier L1/L2 async SSD 16K TTFT
# (BF16 + WHT-128 KV) + 128..16K speed + 32K/64K WHT-128 long-context sweep + macmon power summary.
for TIER in "${TIERS[@]}"; do
  BUNDLE="$(tier_bundle_path "${TIER}")"
  GATE="$(tier_gate "${TIER}")"
  MAC_JSONL="${LOG_DIR}/macmon-${TIER}-${STAMP}.jsonl"
  SSD_JSON="${LOG_DIR}/ssd-16k-${TIER}-${STAMP}.json"
  SSD_WHT_JSON="${LOG_DIR}/ssd-16k-wht128-${TIER}-${STAMP}.json"
  SPEED_JSON="${LOG_DIR}/dynamo-speed-${TIER}-${STAMP}.json"
  LONG_WHT_JSON="${LOG_DIR}/dynamo-long32k64k-wht128-${TIER}-${STAMP}.json"

  run_slot "--quiet gpu --mem 46 --expect 15" "dynamo: ${TIER} KL21 + SSD + speed" "
    set -euo pipefail
    export PATH=\"\${HOME}/bin:\$PATH\"
    export PYTHONPATH='${REPO_ROOT}'

    '${BUILD_DIR}/dynamo-bench' --mode info --model '${BUNDLE}'

    MAC_PID=''
    if command -v macmon >/dev/null 2>&1; then
      macmon pipe -i 250 > '${MAC_JSONL}' 2>/dev/null &
      MAC_PID=\$!
    fi
    trap 'kill \${MAC_PID:-} 2>/dev/null || true; wait \${MAC_PID:-} 2>/dev/null || true' EXIT

    # 1a. True 3-Tier L2 Cold-RAM / Warm-NVMe-SSD F_NOCACHE 16K Benchmark (BF16 KV + WHT-128 KV)
    '${BUILD_DIR}/dynamo-bench' \
      --mode ssd-bench \
      --model '${BUNDLE}' \
      --tokenizer-dir '${HF_SNAPSHOT}' \
      --metallib '${METALLIB}' \
      --ssd-cache-dir '${SSD_CACHE_DIR}' \
      --kv-dtype '${KV_DTYPE}' \
      --spec off \
      --sizes 16384 \
      --json-out '${SSD_JSON}'

    '${BUILD_DIR}/dynamo-bench' \
      --mode ssd-bench \
      --model '${BUNDLE}' \
      --tokenizer-dir '${HF_SNAPSHOT}' \
      --metallib '${METALLIB}' \
      --ssd-cache-dir '${SSD_CACHE_DIR}' \
      --kv-dtype wht_q8_q4 \
      --spec off \
      --sizes 16384 \
      --json-out '${SSD_WHT_JSON}'

    # 1b. G2 & G3 KL21 Verification (short + long prompt sets via golden-dump + verify_golden)
    for PSET in short long; do
      for G in g2 g3; do
        GOLDEN_PATH=\"\$('${PY_TOOLS}' -c \"from pathlib import Path; from tools.eval.verify_golden import resolve_golden_path; print(resolve_golden_path(None, '\${PSET}', Path('${GOLDEN_DIR}'), gate='\${G}'))\")\"
        DUMP_JSON=\"${LOG_DIR}/dump-${TIER}-\${G}-\${PSET}-${STAMP}.json\"
        '${BUILD_DIR}/dynamo-bench' \
          --mode golden-dump \
          --model '${BUNDLE}' \
          --tokenizer-dir '${HF_SNAPSHOT}' \
          --metallib '${METALLIB}' \
          --golden \"\${GOLDEN_PATH}\" \
          --top-k 20 \
          --json-out \"\${DUMP_JSON}\"
        '${PY_TOOLS}' -m tools.eval.verify_golden \
          --prompt-set \"\${PSET}\" \
          --dump \"\${DUMP_JSON}\" \
          --gate \"\${G}\" \
          --json-out \"${LOG_DIR}/kl21-${TIER}-\${G}-\${PSET}-${STAMP}.json\" || true
      done
    done

    # 1c. Enhanced Prefill + Decode Stage Telemetry (128, 1024, 4096, 16384; concurrency 1, 4, 16; T=0.0 & T=1.0)
    '${BUILD_DIR}/dynamo-bench' \
      --mode speed \
      --model '${BUNDLE}' \
      --tokenizer-dir '${HF_SNAPSHOT}' \
      --metallib '${METALLIB}' \
      --kv-dtype '${KV_DTYPE}' \
      --spec '${SPEC_MODE}' ${BENCH_DFLASH_ARGS} \
      --sizes 128,1024,4096,16384 \
      --concurrency 1,4,16 \
      --gen 128 \
      --reps 2 \
      --json-out '${SPEED_JSON}'

    '${BUILD_DIR}/dynamo-bench' \
      --mode speed \
      --model '${BUNDLE}' \
      --tokenizer-dir '${HF_SNAPSHOT}' \
      --metallib '${METALLIB}' \
      --kv-dtype '${KV_DTYPE}' \
      --spec '${SPEC_MODE}' ${BENCH_DFLASH_ARGS} \
      --sizes 128,1024 \
      --concurrency 1 \
      --gen 128 \
      --reps 2 \
      --temp 1.0 \
      --json-out '${LOG_DIR}/dynamo-speed-temp1-${TIER}-${STAMP}.json'

    # 1d. 32K / 64K Long-Context + Asymmetric WHT-128 (K=WHT+Q8_b16, V=Q4_b32) Benchmark
    if [[ '${RUN_LONG_CTX}' -eq 1 ]]; then
      '${BUILD_DIR}/dynamo-bench' \
        --mode speed \
        --model '${BUNDLE}' \
        --tokenizer-dir '${HF_SNAPSHOT}' \
        --metallib '${METALLIB}' \
        --kv-dtype wht_q8_q4 \
        --spec '${SPEC_MODE}' ${BENCH_DFLASH_ARGS} \
        --sizes 32768,65536 \
        --concurrency 1 \
        --gen 64 \
        --reps 1 \
        --json-out '${LONG_WHT_JSON}'
    fi

    kill \${MAC_PID} 2>/dev/null || true
    wait \${MAC_PID} 2>/dev/null || true

    '${PY_TOOLS}' -c \"
import json, pathlib
p = pathlib.Path('${MAC_JSONL}')
gpu_w, sys_w = [], []
if p.exists():
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        try:
            row = json.loads(line)
            if 'gpu_power' in row: gpu_w.append(float(row['gpu_power']))
            if 'all_power' in row: sys_w.append(float(row['all_power']))
            elif 'sys_power' in row: sys_w.append(float(row['sys_power']))
        except Exception:
            pass
summary = {
    'tier': '${TIER}',
    'samples': len(gpu_w),
    'mean_gpu_w': round(sum(gpu_w)/len(gpu_w), 2) if gpu_w else 0.0,
    'peak_gpu_w': round(max(gpu_w), 2) if gpu_w else 0.0,
    'mean_sys_w': round(sum(sys_w)/len(sys_w), 2) if sys_w else 0.0,
    'peak_sys_w': round(max(sys_w), 2) if sys_w else 0.0,
}
print('MACMON POWER SUMMARY:', json.dumps(summary))
pathlib.Path('${LOG_DIR}/power-${TIER}-${STAMP}.json').write_text(json.dumps(summary, indent=2) + '\n')
\"
  "
done

# Step 2A: THERMALLY-FAIR OFFICIAL `localeval` SPEED + CONCURRENCY SWEEPS FIRST!
# Runs ALL speed + c=4,16 sweeps across every requested tier (`p12`, `fp8attn`, `turbo-v2`) and
# spec mode (`cascade` / `dflash`) BEFORE any long quality runs, with a ${COOLDOWN_SEC}s idle cooldown
# between runs and per-tier `macmon` frequency/power telemetry.
SERVE_KV_DTYPE="${KV_DTYPE}"
case "${SERVE_KV_DTYPE}" in
  wht_q8_q4|wht_q4|wht-q4|wht128)
    SERVE_KV_DTYPE="wht-q4"
    ;;
  wht_q8|wht-q8)
    SERVE_KV_DTYPE="wht-q8"
    ;;
esac

SPEED_RUN_INDEX=0
for PRIMARY_TIER in "${TIERS[@]}"; do
  PRIMARY_BUNDLE="$(tier_bundle_path "${PRIMARY_TIER}")"
  for CUR_SPEC in "${SPECS[@]}"; do
    MAC_LOCALEVAL="${LOG_DIR}/macmon-localeval-speed-${PRIMARY_TIER}-${CUR_SPEC}-${STAMP}.jsonl"
    DFLASH_ARGS="$(build_dflash_args "${CUR_SPEC}")"
    NEED_COOLDOWN=0
    if [[ "${SPEED_RUN_INDEX}" -gt 0 && "${COOLDOWN_SEC}" -gt 0 ]]; then
      NEED_COOLDOWN=1
    fi
    SPEED_RUN_INDEX=$((SPEED_RUN_INDEX + 1))

    run_slot "--quiet gpu --mem 46 --expect 15" "dynamo: localeval speed (${PRIMARY_TIER}, ${CUR_SPEC})" "
      set -euo pipefail
      export PATH=\"\${HOME}/bin:\$PATH\"

      if [[ '${NEED_COOLDOWN}' -eq 1 ]]; then
        echo '[thermal-cooldown] Sleeping ${COOLDOWN_SEC}s for 1617 MHz burst thermal baseline...'
        sleep '${COOLDOWN_SEC}'
      fi

      MAC_PID=''
      if command -v macmon >/dev/null 2>&1; then
        macmon pipe -i 250 > '${MAC_LOCALEVAL}' 2>/dev/null &
        MAC_PID=\$!
      fi

      '${BUILD_DIR}/dynamo-serve' \
        --model '${PRIMARY_BUNDLE}' \
        --tokenizer-dir '${HF_SNAPSHOT}' \
        --metallib '${METALLIB}' \
        --ssd-cache-dir '${SSD_CACHE_DIR}' \
        --kv-dtype '${SERVE_KV_DTYPE}' \
        --host '${HOST}' --port '${PORT}' \
        --served-model-name thinkingmachines/Inkling-2-Mini \
        --spec '${CUR_SPEC}' ${DFLASH_ARGS} > '${LOG_DIR}/serve-localeval-speed-${PRIMARY_TIER}-${CUR_SPEC}-${STAMP}.log' 2>&1 &
      SRV_PID=\$!
      trap 'kill \${SRV_PID} \${MAC_PID} 2>/dev/null || true; wait \${SRV_PID} \${MAC_PID} 2>/dev/null || true' EXIT

      for _ in \$(seq 1 120); do
        if curl -sf \"http://${HOST}:${PORT}/health\" >/dev/null; then break; fi
        sleep 1
      done

      RECIPE_STR=\"${BUILD_DIR}/dynamo-serve --model ${PRIMARY_BUNDLE} --tokenizer-dir ${HF_SNAPSHOT} --metallib ${METALLIB} --ssd-cache-dir ${SSD_CACHE_DIR} --kv-dtype ${SERVE_KV_DTYPE} --spec ${CUR_SPEC} ${DFLASH_ARGS}  # dynamo C++20/Metal4 NAX (inkling2) (${PRIMARY_TIER}, ${CUR_SPEC})\"

      # 2a. localeval probe
      '${LOCALEVAL_BIN}' probe \
        --url \"http://${HOST}:${PORT}/v1\" \
        --model thinkingmachines/Inkling-2-Mini \
        --no-queue

      # 2b. localeval speed --sizes 128,1024,4096,16384 --concurrency 4,16 --gen 256 --reps 3
      '${LOCALEVAL_BIN}' speed \
        --url \"http://${HOST}:${PORT}/v1\" \
        --model thinkingmachines/Inkling-2-Mini \
        --sizes 128,1024,4096,16384 \
        --concurrency 4,16 \
        --gen 256 \
        --reps 3 \
        --no-queue \
        --recipe \"\${RECIPE_STR}\" \
        --label \"dynamo-${PRIMARY_TIER}-${CUR_SPEC}-${STAMP}\"

      kill \${SRV_PID} \${MAC_PID} 2>/dev/null || true
      wait \${SRV_PID} \${MAC_PID} 2>/dev/null || true

      '${PY_TOOLS}' -c \"
import json, pathlib
p = pathlib.Path('${MAC_LOCALEVAL}')
freqs, gpu_w, sys_w = [], [], []
if p.exists():
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        try:
            row = json.loads(line)
            if 'gpu_usage' in row and row['gpu_usage']: freqs.append(int(row['gpu_usage'][0]))
            if 'gpu_power' in row: gpu_w.append(float(row['gpu_power']))
            if 'all_power' in row: sys_w.append(float(row['all_power']))
            elif 'sys_power' in row: sys_w.append(float(row['sys_power']))
        except Exception:
            pass
sf = sorted(freqs)
summary = {
    'tier': '${PRIMARY_TIER}',
    'spec': '${CUR_SPEC}',
    'samples': len(gpu_w),
    'med_gpu_mhz': sf[len(sf)//2] if sf else 0,
    'max_gpu_mhz': sf[-1] if sf else 0,
    'mean_gpu_w': round(sum(gpu_w)/len(gpu_w), 2) if gpu_w else 0.0,
    'peak_gpu_w': round(max(gpu_w), 2) if gpu_w else 0.0,
    'mean_sys_w': round(sum(sys_w)/len(sys_w), 2) if sys_w else 0.0,
    'peak_sys_w': round(max(sys_w), 2) if sys_w else 0.0,
}
print('MACMON LOCALEVAL SPEED SUMMARY:', json.dumps(summary))
pathlib.Path('${LOG_DIR}/power-localeval-speed-${PRIMARY_TIER}-${CUR_SPEC}-${STAMP}.json').write_text(json.dumps(summary, indent=2) + '\n')
\"
    "
  done
done

# Step 2B: OFFICIAL `localeval` QUALITY SUITES (GSM8K, IFEval, MMLU 8x10)
# Runs STRICTLY AFTER all speed sweeps have completed so long quality runs never thermally clamp speed measurements!
if [[ "${SKIP_QUALITY}" -eq 0 ]]; then
  for PRIMARY_TIER in "${TIERS[@]}"; do
    PRIMARY_BUNDLE="$(tier_bundle_path "${PRIMARY_TIER}")"
    MAC_QUAL="${LOG_DIR}/macmon-localeval-quality-${PRIMARY_TIER}-${SPEC_MODE}-${STAMP}.jsonl"
    DFLASH_ARGS="$(build_dflash_args "${SPEC_MODE}")"

    run_slot "--quiet gpu --mem 46 --expect 25" "dynamo: localeval quality (${PRIMARY_TIER}, ${SPEC_MODE})" "
      set -euo pipefail
      export PATH=\"\${HOME}/bin:\$PATH\"

      MAC_PID=''
      if command -v macmon >/dev/null 2>&1; then
        macmon pipe -i 250 > '${MAC_QUAL}' 2>/dev/null &
        MAC_PID=\$!
      fi

      '${BUILD_DIR}/dynamo-serve' \
        --model '${PRIMARY_BUNDLE}' \
        --tokenizer-dir '${HF_SNAPSHOT}' \
        --metallib '${METALLIB}' \
        --ssd-cache-dir '${SSD_CACHE_DIR}' \
        --kv-dtype '${SERVE_KV_DTYPE}' \
        --host '${HOST}' --port '${PORT}' \
        --served-model-name thinkingmachines/Inkling-2-Mini \
        --spec '${SPEC_MODE}' ${DFLASH_ARGS} > '${LOG_DIR}/serve-localeval-quality-${PRIMARY_TIER}-${SPEC_MODE}-${STAMP}.log' 2>&1 &
      SRV_PID=\$!
      trap 'kill \${SRV_PID} \${MAC_PID} 2>/dev/null || true; wait \${SRV_PID} \${MAC_PID} 2>/dev/null || true' EXIT

      for _ in \$(seq 1 120); do
        if curl -sf \"http://${HOST}:${PORT}/health\" >/dev/null; then break; fi
        sleep 1
      done

      RECIPE_STR=\"${BUILD_DIR}/dynamo-serve --model ${PRIMARY_BUNDLE} --tokenizer-dir ${HF_SNAPSHOT} --metallib ${METALLIB} --ssd-cache-dir ${SSD_CACHE_DIR} --kv-dtype ${SERVE_KV_DTYPE} --spec ${SPEC_MODE} ${DFLASH_ARGS}  # dynamo C++20/Metal4 NAX (inkling2) (${PRIMARY_TIER}, ${SPEC_MODE})\"

      '${LOCALEVAL_BIN}' quality \
        --url \"http://${HOST}:${PORT}/v1\" \
        --model thinkingmachines/Inkling-2-Mini \
        --bench gsm8k,ifeval \
        --limit 25 \
        --pin-gsm8k \
        --judge '${JUDGE_MODE}' \
        --no-queue \
        --recipe \"\${RECIPE_STR}\" \
        --label \"dynamo-${PRIMARY_TIER}-${SPEC_MODE}-gsm8k-ifeval-${STAMP}\"

      '${LOCALEVAL_BIN}' quality \
        --url \"http://${HOST}:${PORT}/v1\" \
        --model thinkingmachines/Inkling-2-Mini \
        --bench mmlu \
        --tasks abstract_algebra,college_computer_science,high_school_biology,high_school_chemistry,high_school_macroeconomics,philosophy,world_religions,clinical_knowledge \
        --limit 10 \
        --judge '${JUDGE_MODE}' \
        --no-queue \
        --recipe \"\${RECIPE_STR}\" \
        --label \"dynamo-${PRIMARY_TIER}-${SPEC_MODE}-mmlu8x10-${STAMP}\"
    "
  done
fi

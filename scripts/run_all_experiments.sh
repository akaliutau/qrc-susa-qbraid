#!/usr/bin/env bash
set -Eeuo pipefail

OUTPUT="${1:-$HOME/analysis/results.csv}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MATRIX_SCRIPT="${MATRIX_SCRIPT:-scripts/run_matrix.py}"
CURRENT_STAGE="initialization"
CURRENT_COMMAND=""
WORKFLOW_STARTED_AT=$SECONDS

format_duration() {
  local total_seconds=${1:-0}
  local hours=$((total_seconds / 3600))
  local minutes=$(((total_seconds % 3600) / 60))
  local seconds=$((total_seconds % 60))

  if ((hours > 0)); then
    printf '%d:%02d:%02d' "$hours" "$minutes" "$seconds"
  else
    printf '%02d:%02d' "$minutes" "$seconds"
  fi
}

handle_error() {
  local exit_code=$1
  local line_number=$2
  local failed_command=$3
  local command_display=${CURRENT_COMMAND:-$failed_command}

  trap - ERR
  printf '\n[ERROR] Stage failed: %s\n' "$CURRENT_STAGE" >&2
  printf '        Exit code: %d\n' "$exit_code" >&2
  printf '        Line: %s\n' "$line_number" >&2
  printf '        Command: %s\n' "$command_display" >&2
  printf '        Elapsed: %s\n' "$(format_duration "$((SECONDS - WORKFLOW_STARTED_AT))")" >&2
  exit "$exit_code"
}

handle_signal() {
  local signal_name=$1
  trap - INT TERM
  printf '\n[ERROR] Workflow interrupted by %s during: %s\n' \
    "$signal_name" "$CURRENT_STAGE" >&2
  exit 130
}

trap 'handle_error "$?" "$LINENO" "$BASH_COMMAND"' ERR
trap 'handle_signal SIGINT' INT
trap 'handle_signal SIGTERM' TERM

run_stage() {
  local stage_name=$1
  shift

  CURRENT_STAGE=$stage_name
  printf -v CURRENT_COMMAND '%q ' "$@"
  CURRENT_COMMAND=${CURRENT_COMMAND% }
  local stage_started_at=$SECONDS
  printf '\n==> START  %s\n' "$stage_name"
  "$@"
  printf '==> DONE   %s (%s)\n' \
    "$stage_name" "$(format_duration "$((SECONDS - stage_started_at))")"
  CURRENT_COMMAND=""
}

collect_results() {
  local output_path=$1

  qrc-run collect \
    --runs-dir runs/ \
    --out "$output_path"

  if [[ ! -f "$output_path" ]]; then
    printf '[ERROR] Collection returned success but output is missing: %s\n' \
      "$output_path" >&2
    return 1
  fi
}

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  printf '[ERROR] Python executable not found: %s\n' "$PYTHON_BIN" >&2
  exit 127
}
command -v qrc-run >/dev/null 2>&1 || {
  printf '[ERROR] Required command not found: qrc-run\n' >&2
  exit 127
}
[[ -f "$MATRIX_SCRIPT" ]] || {
  printf '[ERROR] Matrix launcher not found: %s\n' "$MATRIX_SCRIPT" >&2
  exit 2
}

mkdir -p "$(dirname "$OUTPUT")"

SYMBOLS="SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA"
COMMON_ARGS=(
  --data-root data
  --base-config configs/sample-q4.json
  --symbols "$SYMBOLS"
  --folds 1,2,3
  --workers "${WORKERS:-$(nproc)}"
  --set quantum.engine=qiskit_density_matrix
  --set quantum.cache_dir=.qrc_cache/qiskit
)

run_stage "Classical baselines" \
  "$PYTHON_BIN" "$MATRIX_SCRIPT" \
  "${COMMON_ARGS[@]}" \
  --output-root runs/baselines \
  --models ar_ridge,harq,garch,esn

run_stage "Quantum Inspired SC and MoE models" \
  "$PYTHON_BIN" "$MATRIX_SCRIPT" \
  "${COMMON_ARGS[@]}" \
  --output-root runs/test-q4 \
  --models sc_rc,phase_rc_moe

run_stage "Qiskit SC and MoE models" \
  "$PYTHON_BIN" "$MATRIX_SCRIPT" \
  "${COMMON_ARGS[@]}" \
  --output-root runs/quantum-q4 \
  --models sc_osqrc,phase_osqrc_moe

run_stage "Collect experiment results" collect_results "$OUTPUT"

CURRENT_STAGE="complete"
printf '\n[SUCCESS] All experiment stages completed in %s.\n' "$(format_duration "$((SECONDS - WORKFLOW_STARTED_AT))")"
printf '          Results: %s\n' "$OUTPUT"

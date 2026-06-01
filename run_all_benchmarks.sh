#!/usr/bin/env bash
# run_all_benchmarks.sh — sequentially run all 15 benchmarks.
#
# Order: cheap (HotpotQA, text-only) → expensive (ManyModalQA, multimodal).
# If you run out of API budget partway, the cheaper datasets are already done.
#
# Within each dataset: LOTUS → Nirvana → PZ.
#
# USAGE:
#   bash run_all_benchmarks.sh                            # run all 15 from scratch
#   START_FROM=lotus_mmqa bash run_all_benchmarks.sh      # resume from a specific benchmark
#   SKIP_BENCHMARKS="abacus_mmqa,manymodal" bash run_all_benchmarks.sh  # comma-list to skip
#
# Each benchmark writes its own log to logs/gpt-5-mini/<DatasetName>/.
# This runner writes a top-level status log to logs/run_all_<timestamp>.log.
#
# Exits 0 if all benchmarks succeeded, non-zero (count of failures) otherwise.

set -u  # error on undefined vars
# Note: we don't use `set -e` because we handle exit codes explicitly per
# benchmark (see the if/then/else around `python -m ...` below). On any
# benchmark failure we stop the sweep and tell the user how to resume.

# ---- Python interpreter auto-detection ----
# bash on Windows doesn't inherit PowerShell's venv, so we have to find the
# Python interpreter ourselves. Override with: PYTHON=python3 bash run_all_benchmarks.sh
if [ -z "${PYTHON:-}" ]; then
  if [ -x ".venv312/Scripts/python.exe" ]; then
    PYTHON=".venv312/Scripts/python.exe"     # Windows venv
  elif [ -x ".venv312/bin/python" ]; then
    PYTHON=".venv312/bin/python"             # Unix venv
  elif command -v python >/dev/null 2>&1; then
    PYTHON="python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
  elif command -v py >/dev/null 2>&1; then
    PYTHON="py"
  else
    echo "ERROR: no Python interpreter found. Set PYTHON=/path/to/python and re-run." >&2
    exit 1
  fi
fi
echo "Using Python: $PYTHON ($("$PYTHON" --version 2>&1))"

# Cheap → expensive. Within dataset: LOTUS → Nirvana → PZ.
BENCHMARKS=(
  "lotus_hotpotqa"     # 1  HotpotQA × LOTUS    (text only, simplest)
  "nirvana_hotpotqa"   # 2  HotpotQA × Nirvana
  "hotpotqa"           # 3  HotpotQA × PZ
  "lotus_hybridqa"     # 4  HybridQA × LOTUS    (table + text)
  "nirvana_hybridqa"   # 5  HybridQA × Nirvana
  "hybridqa"           # 6  HybridQA × PZ
  "lotus_tatqa"        # 7  TAT-QA × LOTUS      (table-heavy with numeric reasoning)
  "nirvana_tatqa"      # 8  TAT-QA × Nirvana
  "tatqa"              # 9  TAT-QA × PZ
  "lotus_mmqa"         # 10 MMQA × LOTUS        (multimodal)
  "nirvana_mmqa"       # 11 MMQA × Nirvana
  "abacus_mmqa"        # 12 MMQA × PZ
  "lotus_manymodal"    # 13 ManyModalQA × LOTUS (multimodal, image-heavy)
  "nirvana_manymodal"  # 14 ManyModalQA × Nirvana
  "manymodal"          # 15 ManyModalQA × PZ
)

TOTAL=${#BENCHMARKS[@]}
START_FROM="${START_FROM:-}"
SKIP_LIST="${SKIP_BENCHMARKS:-}"
START_TIME=$(date +%s)

# Top-level status log
mkdir -p logs
RESULTS_LOG="logs/run_all_$(date +%Y%m%d_%H%M%S).log"

log() {
  echo "$@" | tee -a "$RESULTS_LOG"
}

# ---- skip-list helper ----
should_skip() {
  local name="$1"
  IFS=',' read -ra SKIP_ARR <<< "$SKIP_LIST"
  for s in "${SKIP_ARR[@]}"; do
    if [ "$(echo "$s" | tr -d ' ')" = "$name" ]; then
      return 0
    fi
  done
  return 1
}

# ---- header ----
log "==========================================================="
log "Full benchmark sweep — $TOTAL benchmarks"
log "Started:    $(date)"
log "Status log: $RESULTS_LOG"
[ -n "$START_FROM" ] && log "Resume from: $START_FROM"
[ -n "$SKIP_LIST" ]  && log "Skipping:    $SKIP_LIST"
log "==========================================================="
log ""

# ---- main loop ----
ok_count=0
skip_count=0
should_run=true
[ -n "$START_FROM" ] && should_run=false

for i in "${!BENCHMARKS[@]}"; do
  bench="${BENCHMARKS[$i]}"
  num=$((i + 1))

  # START_FROM gate
  if [ "$should_run" = false ]; then
    if [ "$bench" = "$START_FROM" ]; then
      should_run=true
    else
      log "[$num/$TOTAL] SKIP $bench (before START_FROM)"
      skip_count=$((skip_count + 1))
      continue
    fi
  fi

  # SKIP_BENCHMARKS gate
  if should_skip "$bench"; then
    log "[$num/$TOTAL] SKIP $bench (in SKIP_BENCHMARKS)"
    skip_count=$((skip_count + 1))
    continue
  fi

  log ""
  log "=========================================================="
  log "[$num/$TOTAL] Starting: evaluation.benchmarks.$bench    @ $(date +%H:%M:%S)"
  log "=========================================================="
  bench_start=$(date +%s)

  # Stop the sweep on any benchmark failure — most failures are systemic
  # (rate limit, auth, OOM, network) and would block all subsequent
  # benchmarks. Fix the issue and resume with START_FROM.
  "$PYTHON" -m "evaluation.benchmarks.$bench"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    bench_elapsed=$(($(date +%s) - bench_start))
    total_elapsed=$(($(date +%s) - START_TIME))
    log ""
    log "[$num/$TOTAL] $bench: FAILED (exit $rc)    bench=${bench_elapsed}s    total=${total_elapsed}s"
    log ""
    log "==========================================================="
    log "STOPPING the sweep. Fix the issue, then resume with:"
    log "    START_FROM=$bench bash run_all_benchmarks.sh"
    log "==========================================================="
    exit "$rc"
  fi

  ok_count=$((ok_count + 1))
  bench_elapsed=$(($(date +%s) - bench_start))
  total_elapsed=$(($(date +%s) - START_TIME))
  log ""
  log "[$num/$TOTAL] $bench: OK    bench=${bench_elapsed}s    total=${total_elapsed}s"
done

# ---- summary (only reached if all benchmarks succeeded) ----
log ""
log "==========================================================="
log "All done at $(date)"
log "  OK:      $ok_count"
log "  SKIPPED: $skip_count"
log "  Total elapsed: $(($(date +%s) - START_TIME))s"
log "==========================================================="
exit 0

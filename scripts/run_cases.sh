#!/usr/bin/env bash
# Run an explicit list of cases (EXPERIMENT:POISONKEY) one after the other on the current machine. Used to split
# experiments over several machines that share the output folder (give each case to ONE machine only).
# Output in $WB_RESULTS_DIR (default runs/; never results/, which holds the published results).
# Resume-safe like run_all.sh: relaunching the same list continues where it stopped.
# Optional: STOP_AT=HH:MM stops the list at that time (SIGINT; at most the victim in progress is lost).
#
#   bash scripts/run_cases.sh no_diff_aug:2111000000 euclidean:2000000000 -- --data_path ~/data
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/experiments.sh

JOBS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do JOBS+=("$1"); shift; done
[ $# -gt 0 ] && shift            # drop the "--"
[ ${#JOBS[@]} -gt 0 ] || { echo "usage: run_cases.sh EXP:KEY [EXP:KEY ...] [-- extra flags]"; exit 1; }

CHAIN=""
EXTRA_CLI=""
[ $# -gt 0 ] && EXTRA_CLI="$(printf '%q ' "$@")"
for JOB in "${JOBS[@]}"; do
  EXP="${JOB%%:*}"; KEY="${JOB##*:}"
  EXTRA="$(experiment_args "$EXP")"
  if [ "$EXTRA" = "UNKNOWN_EXPERIMENT" ]; then echo "Unknown experiment $EXP"; exit 1; fi
  case " $PAPER_KEYS " in *" $KEY "*) ;; *) echo "Unknown poisonkey $KEY"; exit 1 ;; esac
  REUSE=""
  if [ "$(experiment_reuses_surrogate "$EXP")" = "yes" ]; then
    # a missing surrogate would silently be retrained: the comparison would no longer be paired
    SURROGATES="$(surrogate_paths "$KEY" "$(experiment_ensemble_size "$EXP")")"
    for SURROGATE in $SURROGATES; do
      if [ ! -f "$SURROGATE" ]; then echo "Missing $SURROGATE (needed by $EXP): run the baseline first"; exit 1; fi
    done
    REUSE="--clean_model $SURROGATES"
  fi
  SRC="$(experiment_reuses_poisons "$EXP")"
  if [ "$SRC" != "no" ]; then
    if [ ! -f "$WB_RESULTS_DIR/$SRC/case_${KEY}/poisons.pt" ]; then echo "Missing $SRC poisons of case $KEY (needed by $EXP)"; exit 1; fi
    REUSE="$REUSE --poisons_from $SRC"
  fi
  CHAIN+="echo '==== $(hostname -s) | experiment $EXP | case $KEY'; "
  CHAIN+="python scripts/run_experiment.py --name $EXP --poisonkey $KEY --results_dir $(printf %q "$WB_RESULTS_DIR") $EXTRA $REUSE $EXTRA_CLI || echo 'case $KEY failed (see its log.txt)'; "
done
CHAIN+="true"

echo "== $(date '+%F %T') | $(hostname -s) | jobs: ${JOBS[*]}"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true

set +e
if [ -n "${STOP_AT:-}" ]; then
  STOP_TS=$(date -d "today $STOP_AT" +%s)
  [ "$STOP_TS" -gt "$(date +%s)" ] || STOP_TS=$(date -d "tomorrow $STOP_AT" +%s)
  echo "self-stop at $(date -d "@$STOP_TS" '+%F %T')"
  timeout --signal=INT --kill-after=2m $(( STOP_TS - $(date +%s) )) bash -c "$CHAIN"
else
  bash -c "$CHAIN"
fi
STATUS=$?
set -e
echo "== $(date '+%F %T') | exit status $STATUS (124 = stopped at STOP_AT, resume with the same command)"
for JOB in "${JOBS[@]}"; do
  EXP="${JOB%%:*}"; KEY="${JOB##*:}"
  echo "-- $JOB: $(grep -h DONE "$WB_RESULTS_DIR/$EXP/case_$KEY/log.txt" 2>/dev/null | tail -1 | sed 's/.*DONE: //' || true)"
done

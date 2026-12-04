#!/usr/bin/env bash
# Run all 10 cases of one experiment sequentially on the current GPU.
#
#   bash scripts/run_all.sh baseline                 # 10 cases x (1 surrogate + 8 victims)
#   bash scripts/run_all.sh baseline --vruns 4       # extra flags are passed to run_experiment.py
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_all.sh no_diff_aug
#
# Output in $WB_RESULTS_DIR (default runs/; never results/, which holds the published results).
# Safe to re-launch: finished parts of each case are reloaded from there.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/experiments.sh

EXP="${1:?usage: run_all.sh EXPERIMENT [extra flags]}"; shift || true
EXTRA="$(experiment_args "$EXP")"
if [ "$EXTRA" = "UNKNOWN_EXPERIMENT" ]; then echo "Unknown experiment $EXP (see scripts/experiments.sh)"; exit 1; fi

for KEY in $PAPER_KEYS; do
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
  echo "==== experiment $EXP | case $KEY | $EXTRA $REUSE $*"
  python scripts/run_experiment.py --name "$EXP" --poisonkey "$KEY" --results_dir "$WB_RESULTS_DIR" $EXTRA $REUSE "$@"
done
python scripts/aggregate.py --results_dir "$WB_RESULTS_DIR" --names "$EXP"

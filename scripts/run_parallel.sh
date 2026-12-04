#!/usr/bin/env bash
# Run the 10 cases of one experiment in parallel on several GPUs of ONE machine (no SLURM).
# Cases are distributed round-robin; each GPU processes its cases one after the other.
#
#   bash scripts/run_parallel.sh baseline "0 1 2 3"            # 4 GPUs
#   bash scripts/run_parallel.sh baseline "0 1" --vruns 4
#
# Output in $WB_RESULTS_DIR (default runs/; never results/, which holds the published results).
# Logs: $WB_RESULTS_DIR/<experiment>/gpu_<id>.log  (each case also has its own log.txt)
# Run it inside a terminal multiplexer (tmux, screen) if you want to detach from it.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/experiments.sh

EXP="${1:?usage: run_parallel.sh EXPERIMENT \"GPU_IDS\" [extra flags]}"
GPUS="${2:?give the GPU ids, e.g. \"0 1 2 3\"}"
shift 2
EXTRA="$(experiment_args "$EXP")"
if [ "$EXTRA" = "UNKNOWN_EXPERIMENT" ]; then echo "Unknown experiment $EXP"; exit 1; fi
mkdir -p "$WB_RESULTS_DIR/$EXP"

read -r -a GPU_ARRAY <<< "$GPUS"
read -r -a KEY_ARRAY <<< "$PAPER_KEYS"
N_GPUS=${#GPU_ARRAY[@]}

for ((g = 0; g < N_GPUS; g++)); do
  (
    for ((k = g; k < ${#KEY_ARRAY[@]}; k += N_GPUS)); do
      KEY=${KEY_ARRAY[$k]}
      REUSE=""
      if [ "$(experiment_reuses_surrogate "$EXP")" = "yes" ]; then
        REUSE="--clean_model $(surrogate_paths "$KEY" "$(experiment_ensemble_size "$EXP")")"
      fi
      SRC="$(experiment_reuses_poisons "$EXP")"
      if [ "$SRC" != "no" ]; then
        REUSE="$REUSE --poisons_from $SRC"
      fi
      CUDA_VISIBLE_DEVICES=${GPU_ARRAY[$g]} python scripts/run_experiment.py --name "$EXP" --poisonkey "$KEY" \
        --results_dir "$WB_RESULTS_DIR" $EXTRA $REUSE "$@" || echo "case $KEY failed (see its log.txt)"
    done
  ) > "$WB_RESULTS_DIR/$EXP/gpu_${GPU_ARRAY[$g]}.log" 2>&1 &
  echo "GPU ${GPU_ARRAY[$g]}: started (log $WB_RESULTS_DIR/$EXP/gpu_${GPU_ARRAY[$g]}.log)"
done
wait
python scripts/aggregate.py --results_dir "$WB_RESULTS_DIR" --names "$EXP"

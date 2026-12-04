#!/usr/bin/env bash
# 5-minute check that everything works, WITHOUT CIFAR-10 (synthetic data) and without a GPU.
# Run this first after installing the environment.
#
#   bash scripts/smoke_test.sh            # add --device cpu if the GPU is busy
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

echo "== 1/3 unit tests"
python tests/test_core.py

echo "== 2/3 tiny end-to-end run on synthetic data (results in a temporary folder)"
python scripts/run_experiment.py --name smoke --results_dir "$OUT" --fake_data --poisonkey 2000000000 \
  --epochs 2 --restarts 2 --attackiter 5 --vruns 1 --clean_vruns 1 --max_batches 4 "$@"

echo "== 3/3 aggregation"
python scripts/aggregate.py --results_dir "$OUT" --names smoke

echo
echo "Smoke test OK. Next: python scripts/verify_setup.py --data_path ~/data (downloads CIFAR-10, ~170 MB, and checks Table 4)."

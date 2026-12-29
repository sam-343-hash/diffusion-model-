#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for mask_seed in 202 303 404 505 606; do
  for training_seed in 13 21 42; do
    cell_dir="results/train${training_seed}_mask${mask_seed}_test"
    if [ -f "$cell_dir/cell_complete.json" ]; then
      echo "Skipping completed cell $cell_dir"
      continue
    fi
    PYTHONPATH=../../work/pydeps:. python3 scripts/run_v3_cell.py \
      --checkpoint "models/seed${training_seed}.pt" \
      --training-seed "$training_seed" \
      --mask-seed "$mask_seed" \
      --eval-split test \
      --max-items 1686 \
      --output-root . 2>&1 | tee -a "logs/train${training_seed}_mask${mask_seed}_test.log"
  done
done

# Reproduction commands

Run from the `outputs/` directory. The runtime used in this environment was installed in the project sibling `work/pydeps`; replace that path with the environment where PyTorch is installed. Use `set -euo pipefail` so a failed command stops the sequence.

## Train three independent seeds

```sh
set -euo pipefail
export PYTHONPATH=../work/pydeps:.
for seed in 13 21 42; do
  python3 tiny_dlmver2.py train \
    --manifest data/combined_train_dev_test_manifest.csv \
    --device cpu --seed "$seed" \
    --checkpoint "logs/full/seed${seed}.pt" \
    --steps 3000 --batch-size 8 --hidden-size 64 --num-heads 4 --num-layers 2 \
    --dropout 0.1 --learning-rate 0.0003 --warmup-steps 100 \
    --eval-every 500 --log-every 250 2>&1 | tee "logs/full_seed${seed}_train.log"
done
```

## Dev-only threshold/budget grid

```sh
PYTHONPATH=../work/pydeps:. python3 scripts/run_dev_grid.py
```

This reads the seed-13 checkpoint and evaluates only dev records. The grid and selected configuration are recorded under `reports/DEV_GRID_CONFIGS.csv` and `reports/DEV_SELECTION.csv`.

## Held-out test evaluation

```sh
for seed in 13 21 42; do
  python3 tiny_dlmver2.py benchmark \
    --manifest data/combined_train_dev_test_manifest.csv \
    --checkpoint "logs/full/seed${seed}.pt" --device cpu \
    --real-benchmark --eval-split test --seed 777 --seeds 101 \
    --max-items 100000 --mask-rate 0.5 --denoise-steps 16 \
    --threshold 0.4 --budget 4 --max-remasks 1 --extra-passes 1 \
    --methods cgr_token_stored,cgr_word_stored,cgr_token_entropy,cgr_token_probed,cgr_word_probed,cgr_word_probed_joint \
    --bootstrap-resamples 2000 --output-dir test_results --output-prefix "test_seed${seed}" \
    2>&1 | tee "logs/full_seed${seed}_test.log"
done
PYTHONPATH=../work/pydeps:. python3 scripts/analyze_source_comparisons.py
PYTHONPATH=../work/pydeps:. python3 scripts/aggregate_test_results.py
```

The commands above were run successfully for all three seeds. Their logs retain the initial corrected/retried launch errors as well as the successful completions.

# Experiment reproduction status

## Saved-checkpoint evaluation test: passed

The following exact command was run in the clean Python 3.12.14, PyTorch 2.14.1, NumPy 2.2.6 environment. It verifies the manifest-bound seed-13 checkpoint on the development split; it does not regenerate the held-out benchmark.

```sh
python bharatdlm-reproducibility/project/outputs/v3_mask_robustness/tiny_dlmver2.py evaluate --manifest bharatdlm-reproducibility/project/outputs/v3_mask_robustness/data/group_modelview_v2_manifest.csv --checkpoint bharatdlm-reproducibility/project/outputs/v3_mask_robustness/models/seed13.pt --device cpu --eval-split dev --batch-size 64 --seed 13 --min-mask-rate 0.05
```

Observed output:

```text
device=cpu checkpoint_step=3000 eval_split=dev examples=1686
val_weighted_loss 3.3927
val_masked_cross_entropy 3.3774
val_masked_accuracy 0.1801
```

The weighted loss is the program's single-draw Monte Carlo estimate, not a published-comparable perplexity. The historical v3 held-out results were made with a fixed external mask protocol; this development command is a checkpoint smoke evaluation, not a substitute for those benchmark metrics.

## Full training reproduction: not run

No model was retrained in this milestone. The saved checkpoint metadata records 3,000 training steps, batch size 8, hidden size 64, four attention heads, two layers, dropout 0.1, learning rate 0.0003, weight decay 0.01, warmup 100, gradient clip 1.0, and minimum mask rate 0.05. The three saved checkpoints remain unchanged. The code's defaults differ from these checkpoint-specific settings, so users must not infer an exact training command from defaults. The original launch commands are not all preserved as a single tested script; exact retraining is therefore not claimed.

## Full benchmark regeneration: not run in the clean environment

The frozen v3 result package has all 15 checkpoint × mask cells validated, 1,686 records per cell, 25 methods per cell, and recorded forward-hook/MC-control checks. The v3 project source includes `scripts/run_remaining_grid.sh`, which resumes cells lacking completion markers. Its historical completed outputs live under `bharatdlm-reproducibility/results/csv-json/outputs/v3_mask_robustness/`; the tracked project output directory also includes the checkpoints, data, logs, and scripts. This milestone did not execute the multi-hour full grid from a clean clone or claim that those original results were regenerated.

A fresh full run is a separate multi-hour experiment and should target a new output directory or a copy of the v3 project directory so the historical cell results remain preserved. The saved validation and source-group sensitivity analysis are available in the tracked result package. Do not count five mask seeds as five independent test samples.

## Exact checkpoint-bound data

The corrected manifest has 30,338 train, 1,686 dev, and 1,686 test records. Its uncompressed SHA-256 is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`. The compressed artifact SHA-256 is `661e99d01a24076c9a6429a79093774baf6311941a64dacc718339542f72b72d`. Keep the tracked CSV associated with the saved checkpoint.

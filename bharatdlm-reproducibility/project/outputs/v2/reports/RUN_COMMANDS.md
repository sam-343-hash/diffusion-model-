# Reproduction commands

These commands assume PyTorch is available and `PYTHONPATH` points to the runtime containing it. This environment used the workspace-local `work/pydeps` installation.

```sh
PYTHONPATH=work/pydeps:outputs/v2 python3 outputs/v2/scripts/prepare_group_split.py
cd outputs/v2
PYTHONPATH=../../work/pydeps:. python3 -m unittest discover -s tests -v
PYTHONPATH=../../work/pydeps:. python3 tiny_dlmver2.py smoke --device cpu --output-dir logs/smoke_final
```

The pilot and all three training commands, the dev grid, and final tests are preserved verbatim in `logs/pilot_train.log`, `logs/pilot_benchmark.log`, `logs/train_seed{13,21,42}.log`, `logs/dev_grid_driver.log`, and `logs/test_seed{13,21,42}.log`. The final test configuration was threshold 0.4, budget 1, 16 denoising steps, maximum one remask, one extra pass, one test mask seed (101), and all 1,686 test records. Test rows were not used for selection or tuning.

The group split uses the retained real-data records in `data/previous_manifest.csv`; raw data provenance and source filtering are documented in `DATA_PROVENANCE.md`. To change filtering or sources, rerun acquisition/preparation from the source cards and then regenerate the group/model-view split; do not reuse checkpoints or scores after a manifest change.

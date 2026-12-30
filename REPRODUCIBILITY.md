# BharatDLM reproducibility status

## Verified milestone

The repository is [`sam-343-hash/diffusion-model-`](https://github.com/sam-343-hash/diffusion-model-) and this milestone is on branch `codex/research-benchmark-foundation`, not `main`. The exact commit to clone will be recorded in the completion report after the branch is pushed.

The CPU-only clean-install path was tested with Python 3.12.14, PyTorch 2.14.1, and NumPy 2.2.6 in a newly created virtual environment with pip cache disabled. It loaded the tracked seed-13 checkpoint, reconstructed a masked Hindi span, and evaluated the checkpoint on the manifest-bound development split. The tested command sequence is automated by [`scripts/test_clean_install.sh`](scripts/test_clean_install.sh).

The verified inference example is documented in [`RUN_MODEL_LOCALLY.md`](RUN_MODEL_LOCALLY.md). Exact tested dependencies are in [`requirements-lock-py312.txt`](requirements-lock-py312.txt), with platform notes in [`ENVIRONMENT_LOCK.md`](ENVIRONMENT_LOCK.md).

## Test status

| Test | Status | Evidence |
|---|---|---|
| Clean Python 3.12.14 environment install | Passed | `scripts/test_clean_install.sh` |
| Load saved seed-13 checkpoint | Passed | `tests/test_local_reconstruction.py` |
| Hindi masked-span reconstruction on CPU | Passed | Reconstructed output in `RUN_MODEL_LOCALLY.md` |
| Saved-checkpoint evaluation on dev | Passed | Output in `EXPERIMENT_REPRODUCTION.md` |
| Full training from scratch | Not run in this milestone | No new training was started |
| Full 15-cell benchmark regeneration from clean clone | Not run in this milestone | Historical results exist and are separately audited |
| GPU inference | Not tested | This Mac reports neither CUDA nor MPS |

The current Python 3.14 environment does not have PyTorch. The clean test uses a separate Python 3.12.14 virtual environment and never imports global packages. Do not infer full benchmark reproducibility from the sample inference test.

## Empirical result and limits

The final existing v3 validation report marks all 15 saved checkpoint × mask cells complete. The five masks reuse the same 1,686 test records and are a post-hoc exploratory robustness extension. A source-group clustered, paired 5-gram comparison is summarized in [`research/STATISTICAL_RESULTS_V2.md`](research/STATISTICAL_RESULTS_V2.md). The observed baseline gap is not evidence of general language-generation superiority: this is masked reconstruction, and the n-gram and model have different contextual reach.

## Professor checklist

- [ ] Check out the exact milestone commit reported with the GitHub branch.
- [ ] Run `bash scripts/test_clean_install.sh` on a machine with Python 3.12 and network access.
- [ ] Confirm the script's installed PyTorch/NumPy versions and CPU device.
- [ ] Confirm the test uses `models/seed13.pt` and emits the masked and reconstructed Hindi text.
- [ ] Confirm the development evaluation reports 1,686 examples and the checkpoint step.
- [ ] Review the corrected manifest/checkpoint digest before any benchmark rerun.
- [ ] Treat v3 masks as repeated conditions on the same test records.
- [ ] Do not describe a full training or all-cell rerun as reproduced unless those jobs are run and validated.

## Paper-readiness evidence

See [`research/CLAIM_EVIDENCE_MATRIX.md`](research/CLAIM_EVIDENCE_MATRIX.md) and [`research/ERROR_ANALYSIS.md`](research/ERROR_ANALYSIS.md) for each proposed claim, experiment, split, checkpoint, configuration, metrics file, and statistical evidence. The paper source folder `bharatdlm-paper/` was not modified.

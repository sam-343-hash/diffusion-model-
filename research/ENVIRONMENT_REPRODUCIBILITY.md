# Environment and reproduction notes

## Saved experiment environment

The authoritative v3 environment record is `bharatdlm-reproducibility/results/csv-json/outputs/v3_mask_robustness/reports/ENVIRONMENT.json`: macOS 26.6.2, ARM64 Apple Silicon, Python 3.14.6, PyTorch 2.14.1, CPU execution, CUDA unavailable, MPS unavailable, four Torch intra-op threads, and eight inter-op threads. The added n-gram runs also used CPU. Per-mask wall times are in the n-gram `run.log` files and the dashboard.

## Current session environment

The historical Python 3.14.6 interpreter used during benchmark validation did not have PyTorch installed, so that session did not run neural training or inference or the PyTorch-dependent v2/v3 suites. Separately, the local reproducibility milestone tested a fresh Python 3.12.14 environment with PyTorch 2.14.1 and NumPy 2.2.6: checkpoint loading, Hindi sample reconstruction, and development evaluation passed. This clean-environment test does not rerun training or the full benchmark. The saved v3 outputs remain the evidence for the historical benchmark runs.

## Reproduction environment

For local inference and development evaluation, use the tested Python 3.12.14 environment and `requirements-lock-py312.txt`. For historical benchmark reproduction, the v3 project requirements file is a range (`torch>=2.14,<3`), not a complete lockfile, so byte-identical dependency resolution is not guaranteed. Record the exact resolved package list, OS build, device, and thread settings for any rerun. Do not overwrite the saved v2/v3 results when reproducing.

Example setup from the repository root:

```sh
python3.14 -m venv .venv-bharatdlm
. .venv-bharatdlm/bin/activate
python -m pip install --upgrade pip
python -m pip install -r bharatdlm-reproducibility/project/outputs/v3_mask_robustness/requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())'
```

No expensive training is part of the local reproducibility test. The seed-13 checkpoint was loaded and used for CPU sample reconstruction and development evaluation; none of the three checkpoints was retrained. Saved v3 weights remain unchanged.

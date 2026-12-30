# Tested environment lock

## Exact tested versions

- macOS 26.6.2, ARM64 Apple Silicon
- CPython 3.12.14
- PyTorch 2.14.1
- NumPy 2.2.6
- Device: CPU
- CUDA: unavailable
- MPS: unavailable

The complete resolved dependency set is pinned in [`requirements-lock-py312.txt`](requirements-lock-py312.txt). The clean install test used a new venv, pip with `--no-cache-dir`, and the same lock file. The sample inference and development checkpoint evaluation both passed.

PyTorch's published compatibility information lists Python 3.10 through 3.15 for the 2.14 release line; this project specifically tested Python 3.12.14 with 2.14.1. See the [PyTorch 2.14 release compatibility discussion](https://dev-discuss.pytorch.org/t/reminder-call-for-features-pytorch-2-14/3423/) and [official installer selector](https://pytorch.org/get-started/locally/). The earlier Python 3.14 shell environment lacked PyTorch; Python 3.14 is not the tested environment for this repository.

## Scope

The lock supports the documented CPU inference and dev evaluation. It is a platform-resolved lock and does not pin accelerator runtimes. CUDA, ROCm, and MPS paths need their platform-specific PyTorch installation and were not tested here. Full training and all-cell benchmark regeneration were not run as part of the clean environment test.

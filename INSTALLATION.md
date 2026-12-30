# Installation

## Tested CPU environment

The tested combination is Python 3.12.14, PyTorch 2.14.1, and NumPy 2.2.6 on Apple Silicon macOS. The exact resolved package set is pinned in [`requirements-lock-py312.txt`](requirements-lock-py312.txt). The project's broad `requirements.txt` files are retained as historical files and are not used by the clean-install test.

The exact clean environment test command, run from the repository root, is:

```sh
bash scripts/test_clean_install.sh
```

That script creates a new virtual environment, installs the lock file with pip cache disabled, runs an inference test against the saved checkpoint, then evaluates that checkpoint on development data. It removes only its temporary environment after finishing.

For an interactive environment, the same tested setup is:

```sh
python3.12 -m venv .venv-bharatdlm
. .venv-bharatdlm/bin/activate
python -m pip install --no-cache-dir -r requirements-lock-py312.txt
```

These installation steps were exercised by the clean-install script. The venv name above is a local convenience; the script itself uses a temporary directory.

## Hardware

CPU is the supported and tested path. The checkpoint is approximately 570 KB, the model uses a 64-codepoint input view and 293 output symbols, and the observed single-sample command used about 219 MB maximum resident memory and took about 1.4 seconds wall time on this Apple Silicon host after environment installation. The dev evaluation took about 2.26 seconds. These measurements are machine-specific and exclude package installation. About 1 GB of available RAM is recommended for comfortable CPU inference and evaluation.

CUDA and Apple MPS are selected by the program when available through `--device auto`, but GPU execution was not tested in this milestone. Install the PyTorch build for the exact OS, accelerator, and Python combination using the [official PyTorch installer selector](https://pytorch.org/get-started/locally/); do not reuse the CPU lock blindly for accelerator-specific wheels. This project has no GPU-specific custom kernels.

## Troubleshooting

- `No module named torch`: activate the created venv or rerun the clean-install script with Python 3.12 available.
- `manifest hash differs from the manifest bound to this checkpoint`: use the tracked `data/group_modelview_v2_manifest.csv` with the checkpoint; do not substitute another split or rewrite the file.
- `text must already be NFC-normalized`: normalize the input to NFC before calculating codepoint offsets.
- `text exceeds checkpoint seq_len=64`: shorten the input while keeping mask offsets in the shortened string.
- `mask offsets must define a non-empty [start, end) span`: offsets are zero-based Unicode codepoint indexes, with an exclusive end.
- Hindi output may be wrong or blank. The tested model output below is an actual result and is not presented as a correct reconstruction.

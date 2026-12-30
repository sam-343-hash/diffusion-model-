#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
PROJECT="$REPO_ROOT/bharatdlm-reproducibility/project/outputs/v3_mask_robustness"
TEMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/bharatdlm-clean-install.XXXXXX")"
trap 'rm -rf "$TEMP_ROOT"' EXIT
"$PYTHON_BIN" -m venv "$TEMP_ROOT/venv"
PYTHON="$TEMP_ROOT/venv/bin/python"
"$PYTHON" -m pip install --no-cache-dir -r "$REPO_ROOT/requirements-lock-py312.txt"
"$PYTHON" -c 'import numpy, torch; assert torch.__version__ == "2.14.1"; assert numpy.__version__ == "2.2.6"; print(f"torch={torch.__version__} numpy={numpy.__version__} device=cpu")'
"$PYTHON" -m unittest discover -s "$PROJECT/tests" -p 'test_local_reconstruction.py' -v
"$PYTHON" "$PROJECT/tiny_dlmver2.py" evaluate --manifest "$PROJECT/data/group_modelview_v2_manifest.csv" --checkpoint "$PROJECT/models/seed13.pt" --device cpu --eval-split dev --batch-size 64 --seed 13 --min-mask-rate 0.05
printf 'clean-install, checkpoint reconstruction, and saved-checkpoint dev evaluation passed\n'

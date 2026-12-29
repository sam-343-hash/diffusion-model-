import itertools
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tiny_dlmver2.py"
MANIFEST = ROOT / "data" / "combined_train_dev_test_manifest.csv"
CHECKPOINT = ROOT / "logs" / "full" / "seed13.pt"
OUTPUT = ROOT / "logs" / "dev_grid"
METHODS = "cgr_token_stored,cgr_word_stored,cgr_token_entropy,cgr_token_probed,cgr_word_probed,cgr_word_probed_joint"
THRESHOLDS = (0.2, 0.4, 0.6, 0.8)
BUDGETS = (1, 2, 4)
MASK_SEEDS = "101,202,303"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for threshold, budget in itertools.product(THRESHOLDS, BUDGETS):
        tag = f"t{int(threshold * 10):02d}_b{budget}"
        command = [
            sys.executable,
            str(SOURCE),
            "benchmark",
            "--manifest",
            str(MANIFEST),
            "--checkpoint",
            str(CHECKPOINT),
            "--device",
            "cpu",
            "--real-benchmark",
            "--eval-split",
            "dev",
            "--seed",
            "777",
            "--seeds",
            MASK_SEEDS,
            "--max-items",
            "24",
            "--denoise-steps",
            "16",
            "--threshold",
            str(threshold),
            "--budget",
            str(budget),
            "--max-remasks",
            "1",
            "--extra-passes",
            "1",
            "--methods",
            METHODS,
            "--bootstrap-resamples",
            "500",
            "--output-dir",
            str(OUTPUT),
            "--output-prefix",
            tag,
        ]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (OUTPUT / f"{tag}.log").write_text(result.stdout, encoding="utf-8")
        print(f"{tag} returncode={result.returncode}", flush=True)
        if result.returncode:
            print(result.stdout[-6000:], flush=True)
            raise SystemExit(result.returncode)
    print(f"completed {len(THRESHOLDS) * len(BUDGETS)} dev-only grid configurations", flush=True)


if __name__ == "__main__":
    main()

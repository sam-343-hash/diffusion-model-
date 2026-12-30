# BharatDLM implementation and reproducibility package

This directory adds the research implementation and evidence to the repository. The existing bharatdlm-paper directory is preserved unchanged. The bundled project under project/outputs/ follows the local project's layout and includes model source, architecture and loss, tokenization and preprocessing, data preparation, v2/v3 scripts, manifests, checkpoints, logs, reports, tests, and audit analyses.

## Status and interpretation

The benchmark results and execution logs here are saved local outputs. This upload does not retrain models or rerun benchmark cells. V3 is a post-hoc exploratory mask-robustness extension over the same held-out examples; repeated masks are not independent test sets. The model is a small character-level masked-reconstruction research prototype, not a general chat model.

## Tree

    bharatdlm-reproducibility/
    ├── README.md
    ├── ARTIFACT_SHA256SUMS.txt
    ├── results/RESULT_FILE_INDEX.csv
    ├── results/restore_csv_json.sh
    ├── results/csv-json/                 compressed CSVs and verbatim JSONs
    └── project/outputs/
        ├── tiny_dlmver2.py, scripts/, reports/   initial implementation
        ├── v2/                                   corrected benchmark
        ├── v3_mask_robustness/                   post-hoc 15-cell extension
        └── research_audit/                       audit and clustered bootstrap

The package does not contain raw PHINC or IndicCorpV2 downloads. Dataset sources and license notes are documented in project/outputs/v2/reports/DATA_PROVENANCE.md.

## Environment

The recorded experiments used macOS 26.6.2 arm64, Python 3.14.6, and PyTorch 2.14.1. CUDA and runtime MPS were unavailable; training and evaluation used CPU. The model has about 0.14 million parameters, checkpoint vocabulary size 293 symbols total: 3 special symbols (`<pad>`, `<mask>`, `<unk>`) and 290 training-derived character symbols; sequence length 64. The model has no vocabulary truncation: `build_symbols` sorts the unique training characters and prepends the three special symbols. The token embedding and output layer both use all 293 symbols. Other historical checkpoints/configurations may have different vocabulary sizes; 305 is not the v3 seed-13 checkpoint vocabulary. The original requirements files specify torch>=2.14,<3.

Create a fresh environment from this directory:

    python3.14 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r project/outputs/v3_mask_robustness/requirements.txt

The source is otherwise standard-library Python. The source-group bootstrap additionally needs NumPy.

## Result files and checksums

results/RESULT_FILE_INDEX.csv catalogs every CSV and JSON file under the original local v2 and v3 benchmark directories: 328 CSVs and 41 JSONs. JSON files are stored verbatim. Each CSV is losslessly Zstandard-compressed at its original relative path with .zst appended.

The large v3 aggregate position CSV was rebuilt by concatenating the 15 frozen per-cell position CSVs in the same cell order used by aggregate_v3.py. Its restored size matches the recorded aggregate size, 3,512,156,559 bytes. The original aggregate file could not be read directly by the packaging environment, so no direct hash comparison is claimed for it.

Restore the saved CSV/JSON files to project/outputs/ from this package directory:

    ./results/restore_csv_json.sh

This requires zstd. The restore script refuses to replace a different existing file. The durable SQLite ledger is excluded because it is 14,373,646,336 bytes (about 14.4 GB). Its exported evidence, per-cell CSVs, completion JSON, validation JSON, and execution logs are included.

Verify package files with:

    shasum -a 256 -c ARTIFACT_SHA256SUMS.txt

The corrected manifest SHA-256 is 08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77. It has 30,338 train, 1,686 dev, and 1,686 test records. Do not change the manifest while reusing included checkpoints.

## Reproduce v2 in a clean output workspace

The following commands write into /tmp and do not overwrite the included checkpoints or historical results. Run them from this package directory after restoring the CSV/JSON files:

    set -euo pipefail
    source .venv/bin/activate
    WORK=/tmp/bharatdlm-v2-reproduction
    mkdir -p "$WORK/outputs/v2/data" "$WORK/outputs/v2/models" "$WORK/outputs/v2/reports"
    cp project/outputs/v2/tiny_dlmver2.py "$WORK/outputs/v2/"
    cp -R project/outputs/v2/scripts project/outputs/v2/tests "$WORK/outputs/v2/"
    cp project/outputs/v2/data/group_modelview_v2_manifest.csv "$WORK/outputs/v2/data/"
    cd "$WORK/outputs/v2"
    python -m unittest discover -s tests -v
    for seed in 13 21 42; do python tiny_dlmver2.py train --manifest data/group_modelview_v2_manifest.csv --device cpu --seed "$seed" --checkpoint "models/seed$seed.pt" --steps 3000 --batch-size 8 --hidden-size 64 --num-heads 4 --num-layers 2 --dropout 0.1 --learning-rate 0.0003 --warmup-steps 100 --eval-every 500 --log-every 250; done
    python scripts/run_dev_grid.py
    for seed in 13 21 42; do python tiny_dlmver2.py benchmark --manifest data/group_modelview_v2_manifest.csv --checkpoint "models/seed$seed.pt" --device cpu --real-benchmark --eval-split test --seed 777 --seeds 101 --max-items 100000 --mask-rate 0.5 --denoise-steps 16 --threshold 0.4 --budget 1 --max-remasks 1 --extra-passes 1 --methods cgr_token_stored,cgr_word_stored,cgr_token_entropy,cgr_token_probed,cgr_word_probed,cgr_word_probed_joint --bootstrap-resamples 2000 --output-dir test_results --output-prefix "test_seed$seed"; done
    python scripts/aggregate_and_audit.py

These are reproduction instructions, not runs performed by this publication. Historical commands, source filtering, and saved logs are in project/outputs/v2/reports/RUN_COMMANDS.md, EXPERIMENT_PROTOCOL.md, and logs/.

## Reproduce v3 in a clean output workspace

V3 reuses the corrected manifest and the three trained checkpoints. The following workspace keeps saved result files untouched:

    set -euo pipefail
    source .venv/bin/activate
    WORK=/tmp/bharatdlm-v3-reproduction/outputs/v3_mask_robustness
    mkdir -p "$WORK/data" "$WORK/models" "$WORK/logs"
    cp project/outputs/v3_mask_robustness/tiny_dlmver2.py "$WORK/"
    cp -R project/outputs/v3_mask_robustness/scripts project/outputs/v3_mask_robustness/tests "$WORK/"
    cp project/outputs/v3_mask_robustness/data/group_modelview_v2_manifest.csv "$WORK/data/"
    cp project/outputs/v3_mask_robustness/models/seed13.pt project/outputs/v3_mask_robustness/models/seed21.pt project/outputs/v3_mask_robustness/models/seed42.pt "$WORK/models/"
    cd "$WORK"
    bash scripts/run_remaining_grid.sh
    python scripts/final_v3_validation.py
    python scripts/aggregate_v3.py
    python scripts/write_final_v3_report.py
    python scripts/make_sha256_manifest.py

The grid is 3 training seeds × 5 fixed mask seeds: 202, 303, 404, 505, and 606. This publication did not rerun those jobs. Counts, settings, methods, and limitations are documented in project/outputs/v3_mask_robustness/FINAL_BENCHMARK_REPORT.md and the archived validation JSON.

## Source-group bootstrap

This post-hoc sensitivity analysis reads the corrected manifest and saved per-cell item CSVs. It does not retrain or rerun the benchmark. From this directory after restoring outputs:

    source .venv/bin/activate
    python -m pip install numpy
    cd project/outputs/research_audit
    python -m unittest discover -s tests -v
    python source_group_bootstrap.py

The saved analysis used 10,000 replicates and base RNG seed 8,675,309. SOURCE_GROUP_BOOTSTRAP_REPORT.md describes the source-dataset-stratified sampler, paired estimands, validation, and uncertainty limits.

## Checkpoints and demo

The six final v2/v3 checkpoints are included in project/outputs/v2/models/ and project/outputs/v3_mask_robustness/models/; each is under 600 KB. The v2 directory also contains pilot and .last checkpoints. The v3 masked-text demo is project/outputs/v3_mask_robustness/scripts/use_model.py. It runs the saved model but does not make this prototype a useful free-text generator.

## Important limits

- No experiment is claimed as rerun by this upload.
- V3 is post-hoc and exploratory because v2 test results had already been inspected.
- Repeated masks reuse the same held-out records; they are not independent test sets.
- Forward-call matching is not a claim of equal FLOPs or equal total computation.
- The approximately 14.4 GB SQLite ledger is not included; its CSV/JSON exports and logs are.
- bharatdlm-paper/ is unchanged.

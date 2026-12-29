import hashlib
import json
import shutil
import zipfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
OUTPUTS = PROJECT / "outputs"
AUDIT = OUTPUTS / "research_audit"
RELEASE = AUDIT / "release" / "BharatDLM_review_release"
ARCHIVE = AUDIT / "BharatDLM_review_release.zip"
V2_FILES = [
    "tiny_dlmver2.py", "requirements.txt",
    "data/group_modelview_v2_manifest.csv", "data/source_preparation_metadata.json",
    "data/model_view_dedup_audit.csv", "data/parent_group_split_audit.csv",
    "data/corrected_split_counts.csv", "data/group_split_summary.json",
    "models/seed13.pt", "models/seed21.pt", "models/seed42.pt",
    "reports/FINAL_BENCHMARK_REPORT.md", "reports/EXPERIMENT_PROTOCOL.md",
    "reports/ARTIFACT_AUDIT.md", "reports/METRIC_AUDIT.md", "reports/RUN_COMMANDS.md",
    "reports/MANIFEST_SCHEMA.md", "reports/DATA_PROVENANCE.md", "reports/DEV_SELECTION.md",
    "reports/DEV_SELECTION.json", "reports/DEV_GRID_CONFIGS.csv", "reports/ENVIRONMENT.md",
    "reports/FINAL_AUDIT.json", "reports/checkpoint_bindings.json", "reports/PREVIOUS_VS_CORRECTED.md",
    "scripts/prepare_group_split.py", "scripts/aggregate_and_audit.py", "scripts/run_dev_grid.py",
    "test_results/test_seed_aggregate.csv", "test_results/test_seed_level_metrics.csv",
    "test_results/test_source_aggregate.csv",
    "test_results/previous_vs_corrected_split.csv",
]
V3_FILES = [
    "tiny_dlmver2.py", "requirements.txt", "FINAL_BENCHMARK_REPORT.md", "PREVIOUS_V2_VS_V3.md",
    "data/group_modelview_v2_manifest.csv", "models/seed13.pt", "models/seed21.pt", "models/seed42.pt",
    "reports/ENVIRONMENT.json", "reports/DATA_LEAKAGE_CHECKPOINT_AUDIT.json",
    "reports/FINAL_RESULTS_VALIDATION.json", "reports/INCOMPLETE_EXECUTION_STATUS.md",
    "logs/safeguard_tests.log", "logs/final_validation.log", "logs/aggregate_all_cells.log",
    "scripts/run_v3_cell.py", "scripts/run_remaining_grid.sh", "scripts/aggregate_v3.py",
    "scripts/final_v3_validation.py", "scripts/write_final_v3_report.py", "scripts/make_sha256_manifest.py",
    "scripts/audit_v3.py", "scripts/run_dev_grid.py", "scripts/package_v3_results.py",
    "results/test_cell_metrics.csv", "results/per_cell_all_method_summary.csv",
    "results/per_training_seed_mask_averages.csv", "results/aggregate_across_training_seeds.csv",
    "results/per_mask_seed_training_averages.csv", "results/aggregate_across_mask_seeds.csv",
    "results/pooled_metrics_all_cells.csv", "results/paired_bootstrap_by_cell.csv",
    "results/paired_difference_by_training_seed.csv", "results/paired_difference_by_mask_seed.csv",
    "results/paired_difference_all_cells.csv", "results/source_stratified_all_cells.csv",
    "results/source_stratified_by_cell.csv", "results/confidence_metrics_by_cell.csv",
    "results/confidence_bins_by_cell.csv", "results/first_commit_vs_final_by_cell.csv",
    "results/method_costs_all_cells.csv", "results/historical_v2_seed101_vs_v3_mask202.csv",
]
AUDIT_FILES = [
    "CODEX_AUDIT_REPORT.md", "METHOD_TRACE_DIAGNOSTICS.md", "RESULTS_RECOMPUTATION.md",
    "ARTIFACT_PACKAGE_AUDIT.md", "METHOD_TRACE_DIAGNOSTICS.json", "RESULTS_RECOMPUTATION.json",
    "RESULTS_RECOMPUTATION.csv", "audit_recompute.py", "trace_word_cgr.py", "package_review_release.py", "requirements-audit.txt",
    "tests/test_word_cgr_scoring.py", "log_audit_recompute.txt", "log_targeted_tests.txt",
]
METHODS = {"v2": V2_FILES, "v3_mask_robustness": V3_FILES, "research_audit": AUDIT_FILES}


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def copy_evidence():
    for section, files in METHODS.items():
        for relative in files:
            source = OUTPUTS / section / relative
            destination = RELEASE / "outputs" / section / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    source = RELEASE / "outputs" / "v3_mask_robustness" / "reports" / "DATA_LEAKAGE_CHECKPOINT_AUDIT.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    old_root = str((OUTPUTS / "v3_mask_robustness").resolve())
    old_v2 = str((OUTPUTS / "v2").resolve())
    project_root = str(PROJECT.resolve())

    def sanitize(value):
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        if isinstance(value, str):
            return value.replace(old_root, "v3_mask_robustness").replace(old_v2, "v2").replace(project_root, ".")
        return value

    source.write_text(json.dumps(sanitize(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    environment = RELEASE / "outputs" / "v3_mask_robustness" / "reports" / "ENVIRONMENT.json"
    environment_data = json.loads(environment.read_text(encoding="utf-8"))
    environment_data["python_executable"] = "python3 (absolute host path omitted in portable copy)"
    environment.write_text(json.dumps(environment_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    status_report = RELEASE / "outputs" / "v3_mask_robustness" / "reports" / "INCOMPLETE_EXECUTION_STATUS.md"
    status_text = status_report.read_text(encoding="utf-8")
    status_text = status_text.replace("(FINAL_BENCHMARK_REPORT.md)", "(../FINAL_BENCHMARK_REPORT.md)")
    status_text = status_text.replace("(reports/FINAL_RESULTS_VALIDATION.json)", "(FINAL_RESULTS_VALIDATION.json)")
    status_report.write_text(status_text, encoding="utf-8")
    package_audit = RELEASE / "outputs" / "research_audit" / "ARTIFACT_PACKAGE_AUDIT.md"
    package_text = package_audit.read_text(encoding="utf-8")
    package_text = package_text.replace(
        "The compact package is at [BharatDLM_review_release.zip](BharatDLM_review_release.zip); its SHA-256 sidecar is adjacent.",
        "This compact package is distributed as `BharatDLM_review_release.zip`; its SHA-256 sidecar is distributed beside it in the outputs directory, not embedded in the ZIP.",
    )
    package_text = package_text.replace(
        "The original archive remains separately available at `../BharatDLM_v3_complete_results.zip` from this audit folder’s parent outputs directory.",
        "The original archive is separately identified by `outputs/BharatDLM_v3_complete_results.zip.md`; the multi-gigabyte archive itself is external to this compact ZIP.",
    )
    package_audit.write_text(package_text, encoding="utf-8")
    report = RELEASE / "outputs" / "v3_mask_robustness" / "FINAL_BENCHMARK_REPORT.md"
    text = report.read_text(encoding="utf-8")
    text = text.replace("[artifact SHA-256 manifest](reports/ARTIFACT_SHA256.json)", "[portable v3 SHA-256 manifest](reports/ARTIFACT_SHA256.json)")
    text = text.replace("[reproducibility ZIP](../BharatDLM_v3_complete_results.zip)", "[full archival package pointer](../BharatDLM_v3_complete_results.zip.md)")
    report.write_text(text, encoding="utf-8")
    archive_pointer = RELEASE / "outputs" / "BharatDLM_v3_complete_results.zip.md"
    archive_pointer.write_text(
        "# Full v3 archival package\n\n"
        "The full archive is a separate file distributed beside this compact review package in the original outputs directory: `BharatDLM_v3_complete_results.zip`. "
        "It contains the large per-cell outputs, combined position/item exports, SQLite ledger, logs, and scripts omitted from this compact package. "
        "SHA-256: `66e385c18ce29a1fcddfcaf0e037f8158ff3e59df96c1a734e59d3d9285e1936`.\n",
        encoding="utf-8",
    )


def write_readme():
    readme = """# BharatDLM v2/v3 review release

This compact review package contains the v2 and v3 experiment source, the three frozen checkpoints, the corrected manifest, protocol and provenance documentation, compact result tables, validation evidence, and the independent audit reports/tests. Paths within this release are relative to this README.

The original v3 `requirements.txt` only declares PyTorch even though aggregate scripts import NumPy. The supplied `outputs/research_audit/requirements-audit.txt` records the audited versions (`torch==2.14.1`, `numpy==2.5.1`). The original run used Python 3.14.6 on Apple Silicon CPU, 4 PyTorch threads. Install the environment into a virtual environment before running scripts.

## What is included

- `outputs/v2/`: v2 source, corrected data manifest and preparation audits, frozen checkpoints, reports, protocol, configuration, and compact test aggregates.
- `outputs/v3_mask_robustness/`: executed v3 source and runners, checkpoints, corrected manifest, final report, final validation and environment evidence, plus per-cell/seed/source/confidence/cost/paired aggregate tables.
- `outputs/research_audit/`: all four independent audit reports, recomputation/trace scripts and outputs, and targeted score/selection unit tests.
- Relative SHA-256 manifests for the portable package and v3 subtree.

The corrected manifest includes the actual prepared records and source/group IDs. Source attribution and license notes are in `outputs/v2/reports/DATA_PROVENANCE.md`. PHINC requires CC BY 4.0 attribution; IndicCorpV2 is documented by its authors as CC0.

## What is excluded

The compact package excludes the 13 GB SQLite ledger, 3.3 GB combined position export, 212 MB combined item export, raw per-cell item/position CSVs, per-cell logs, caches, and transient SQLite files. These originals were not changed; they remain in the full v3 archival package identified by `outputs/BharatDLM_v3_complete_results.zip.md`. The compact package is not a substitute for that raw archive and cannot recreate excluded raw outputs without rerunning the benchmark.

## Recompute or rerun

From this package root, after installing the recorded dependencies:

```sh
PYTHONPATH=outputs/v3_mask_robustness python3 outputs/research_audit/audit_recompute.py
PYTHONPATH=outputs/v3_mask_robustness python3 outputs/research_audit/trace_word_cgr.py
PYTHONPATH=outputs/v3_mask_robustness python3 -m unittest discover -s outputs/research_audit/tests -v
```

To rerun the v3 test grid on the included CPU checkpoints, run `bash outputs/v3_mask_robustness/scripts/run_remaining_grid.sh` from this package root after installing PyTorch and NumPy. The runner skips cells with completion markers. To regenerate aggregate tables, run `python3 outputs/v3_mask_robustness/scripts/aggregate_v3.py` from the v3 directory. A full rerun can take multiple hours and write many gigabytes. The paper/review package does not include the original database or raw cell exports.

## Scope

V3 is a post-hoc exploratory repeated-mask extension using the v2 held-out records and checkpoints after v2 test results had been inspected. The five masks are not independent test sets. Record-level bootstraps average repeated masks within record IDs but do not cluster IndicCorpV2 sibling segments by source line. Do not describe either control as fully compute-matched: MC dropout matches sequence-evaluation budgets and the idle diagnostic matches forward calls, while FLOPs were not measured.
"""
    (RELEASE / "README.md").write_text(readme, encoding="utf-8")


def write_v3_manifest():
    v3_root = RELEASE / "outputs" / "v3_mask_robustness"
    files = {}
    for path in sorted(v3_root.rglob("*")):
        if not path.is_file() or path.name == "ARTIFACT_SHA256.json" or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        files[str(path.relative_to(v3_root))] = {"sha256": digest(path), "bytes": path.stat().st_size}
    payload = {"hash_algorithm": "SHA-256", "root": ".", "files": files}
    (v3_root / "reports" / "ARTIFACT_SHA256.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_release_manifest():
    files = {}
    for path in sorted(RELEASE.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.json":
            continue
        files[str(path.relative_to(RELEASE))] = {"sha256": digest(path), "bytes": path.stat().st_size}
    payload = {"hash_algorithm": "SHA-256", "root": ".", "files": files}
    (RELEASE / "SHA256SUMS.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def make_archive():
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in sorted(RELEASE.rglob("*")):
            if path.is_file():
                archive.write(path, Path("BharatDLM_review_release") / path.relative_to(RELEASE))
    checksum = digest(ARCHIVE)
    (AUDIT / "BharatDLM_review_release.zip.sha256").write_text(f"{checksum}  {ARCHIVE.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(ARCHIVE), "bytes": ARCHIVE.stat().st_size, "sha256": checksum, "files": len([path for path in RELEASE.rglob("*") if path.is_file()])}, indent=2))


def main():
    RELEASE.mkdir(parents=True, exist_ok=True)
    copy_evidence()
    write_readme()
    write_v3_manifest()
    write_release_manifest()
    make_archive()


if __name__ == "__main__":
    main()

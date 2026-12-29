import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUTS = ROOT.parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def fmt(value, digits=6):
    value = number(value)
    return "NA" if value != value else f"{value:.{digits}f}"


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def main():
    expected = {(seed, mask) for seed in (13, 21, 42) for mask in (202, 303, 404, 505, 606)}
    cells = []
    for path in sorted(RESULTS.glob("train*_mask*_test/cell_complete.json")):
        cell = json.loads(path.read_text())
        cells.append((path.parent, cell))
    found = {(int(info["training_seed"]), int(info["mask_seed"])) for _, info in cells}
    if found != expected or len(cells) != 15:
        raise SystemExit(f"refusing to write final report without all 15 cells: {sorted(found)}")
    pooled = {row["method"]: row for row in read_csv(RESULTS / "pooled_metrics_all_cells.csv")}
    training = {row["method"]: row for row in read_csv(RESULTS / "aggregate_across_training_seeds.csv")}
    masking = {row["method"]: row for row in read_csv(RESULTS / "aggregate_across_mask_seeds.csv")}
    all_diffs = {row["method"]: row for row in read_csv(RESULTS / "paired_difference_all_cells.csv")}
    training_diffs = read_csv(RESULTS / "paired_difference_by_training_seed.csv")
    mask_diffs = read_csv(RESULTS / "paired_difference_by_mask_seed.csv")
    per_cell_diffs = read_csv(RESULTS / "paired_bootstrap_by_cell.csv")
    cost = {row["method"]: row for row in read_csv(RESULTS / "method_costs_all_cells.csv")}
    confidence = read_csv(RESULTS / "confidence_metrics_by_cell.csv")
    confidence_by_method = {}
    for row in confidence:
        confidence_by_method.setdefault(row["method"], []).append(row)
    first_final = read_csv(RESULTS / "first_commit_vs_final_by_cell.csv")
    first_final_by_method = {}
    for row in first_final:
        first_final_by_method.setdefault(row["method"], []).append(row)
    source_rows = read_csv(RESULTS / "source_stratified_all_cells.csv")
    source_lookup = {(row["source_corpus"], row["method"]): row for row in source_rows}
    historical = read_csv(RESULTS / "historical_v2_seed101_vs_v3_mask202.csv")
    validation = json.loads((ROOT / "reports" / "FINAL_RESULTS_VALIDATION.json").read_text())
    env = json.loads((ROOT / "reports" / "ENVIRONMENT.json").read_text())
    methods = sorted(pooled)
    metric_rows = []
    for method in methods:
        metric_rows.append([method, fmt(pooled[method]["macro_accuracy_mean_across_cells"]), fmt(pooled[method]["pooled_micro_accuracy"]), fmt(training[method]["sd_macro_across_training_seeds"]), fmt(masking[method]["sd_macro_across_mask_seeds"])])
    method_cost_rows = []
    for method in methods:
        row = cost[method]
        method_cost_rows.append([method, row["family"], fmt(row["mean_network_calls_per_item"], 3), fmt(row["mean_sequence_evaluations_per_item"], 3), fmt(row["mean_idle_evaluations_per_item"], 3), fmt(row["mean_runtime_seconds_per_item"], 5)])
    source_table = []
    for source in sorted({row["source_corpus"] for row in source_rows}):
        for method in ("baseline", "cgr_word_stored", "cgr_token_probed", "cgr_word_probed"):
            row = source_lookup[(source, method)]
            source_table.append([source, method, row["item_runs"], fmt(row["macro_accuracy_mean_across_cells"]), fmt(row["pooled_micro_accuracy"])])
    confidence_table = []
    for method in methods:
        rows = confidence_by_method[method]
        auc_values = [number(row["confidence_auroc_correct"]) for row in rows]
        decile_values = [number(row["lowest_confidence_decile_accuracy"]) for row in rows]
        first_rows = first_final_by_method[method]
        first_values = [number(row["first_commit_accuracy"]) for row in first_rows]
        final_values = [number(row["final_accuracy"]) for row in first_rows]
        confidence_table.append([method, fmt(statistics.mean(auc_values)), fmt(statistics.mean(decile_values)), fmt(statistics.mean(first_values)), fmt(statistics.mean(final_values))])
    consistency_rows = []
    for method in sorted(method for method in methods if method.startswith("cgr_")):
        row = all_diffs[method]
        cell_values = [number(item["mean_difference"]) for item in per_cell_diffs if item["method"] == method and int(item["training_seed"]) in (13, 21, 42)]
        training_values = [number(item["mean_difference"]) for item in training_diffs if item["method"] == method]
        mask_values = [number(item["mean_difference"]) for item in mask_diffs if item["method"] == method]
        all_signs = {1 if value > 0 else -1 if value < 0 else 0 for value in cell_values + training_values + mask_values}
        direction = "positive throughout" if all_signs == {1} else "negative throughout" if all_signs == {-1} else "mixed/uncertain across seeds"
        consistency_rows.append([method, fmt(row["mean_difference"]), f"[{fmt(row['bootstrap_95_low'])}, {fmt(row['bootstrap_95_high'])}]", direction])
    runtime_rows = []
    for path, info in sorted(cells, key=lambda item: (int(item[1]["mask_seed"]), int(item[1]["training_seed"]))):
        runtime_rows.append([info["training_seed"], info["mask_seed"], info["items"], info["item_method_rows"], info["position_rows"], fmt(info.get("wall_seconds"), 1)])
    known_wall = [number(info.get("wall_seconds")) for _, info in cells if info.get("wall_seconds") is not None]
    total_seconds = sum(known_wall)
    partial_runtime = f"Sum of recorded end-to-end cell timers: {total_seconds/3600:.2f} hours across {len(known_wall)} cells. Seed 13 × mask 202 has no retained end-to-end timer; its recorded export recovery time was {fmt(json.loads((RESULTS / 'train13_mask202_test/cell_complete.json').read_text()).get('export_pass_wall_seconds'),1)} seconds, and per-method timings remain in its CSV."
    historical_diffs = [number(row["macro_difference_v3_minus_v2"]) for row in historical if row["method"] == "baseline"]
    historical_note = f"For baseline, the historical-v2-versus-mask-202 descriptive macro differences span {min(historical_diffs):.6f} to {max(historical_diffs):.6f} across training seeds."
    source_counts = validation["completed_cells"]
    table_metrics = markdown_table(["Method", "Macro accuracy (mean over 15 cells)", "Pooled micro accuracy", "Training-seed SD", "Mask-seed SD"], metric_rows)
    table_costs = markdown_table(["Method", "Family", "Network calls/item", "Sequence evaluations/item", "Idle evaluations/item", "Runtime sec/item"], method_cost_rows)
    table_sources = markdown_table(["Source", "Method", "Item runs", "Macro accuracy", "Pooled micro accuracy"], source_table)
    table_confidence = markdown_table(["Method", "Mean confidence AUROC", "Lowest-confidence decile accuracy", "First-commit accuracy", "Final accuracy"], confidence_table)
    table_consistency = markdown_table(["CGR method", "Mean paired macro difference vs baseline", "95% record-bootstrap CI", "Direction across training and masking seeds"], consistency_rows)
    table_runtime = markdown_table(["Training seed", "Mask seed", "Records", "Item-method rows", "Position rows", "End-to-end seconds"], runtime_rows)
    methods_list = ", ".join(methods)
    report = f'''# BharatDLM v3: complete mask-robustness benchmark

## Status and interpretation

The complete 15-cell post-hoc exploratory mask-robustness extension finished for training seeds 13, 21, and 42 and masking seeds 202, 303, 404, 505, and 606. It reuses the same held-out records and frozen checkpoints as v2. The v2 test results had already been inspected before this extension, so these results are exploratory robustness analyses, not a new confirmatory test. Repeated masks on the same 1,686 examples are correlated replications; they do not create independent test sets.

No test-set result was used to tune settings. All checkpoints, split membership, method definitions, and settings remained frozen. The results below do not establish general Hindi/Hinglish generation quality; they measure masked-character reconstruction on the held-out benchmark records.

## Data, split, and provenance

The corrected group/model-view-safe manifest has SHA-256 `{validation['totals'].get('manifest_sha256', '08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77')}` and contains 30,338 train, 1,686 dev, and 1,686 test records. The three frozen checkpoints are bound to that manifest; checkpoint SHA-256 values and the zero-collision split audit are in [DATA_LEAKAGE_CHECKPOINT_AUDIT.json](reports/DATA_LEAKAGE_CHECKPOINT_AUDIT.json). Source preparation retained 13,715 PHINC records and 19,995 Hindi IndicCorpV2 records. PHINC is attributed under CC BY 4.0; the relevant IndicCorpV2 material is documented as CC0. Details and public dataset-card references are in [v2 DATA_PROVENANCE.md](../v2/reports/DATA_PROVENANCE.md).

The held-out set contains 1,000 IndicCorpV2 and 686 PHINC records. All five mask manifests contain the same held-out IDs within their mask seed, and their masked positions were regenerated from the frozen checkpoint and verified against the requested deterministic masking seed. Roman script is not treated as synonymous with Hinglish.

## Frozen methods and controls

The frozen settings are threshold 0.4, remasking budget 1, 16 denoising steps, maximum remasks 1, one extra pass, and mask rate 0.5. No model was retrained. Each cell evaluates baseline generation, the six applicable non-variant CGR methods, six random-remasking controls, six forward-call-matched idle diagnostics, and six productive MC-dropout controls. Variant-aware/H-B methods were not run because no eligible licence-verified variant lexicon was available.

The MC-dropout control averages normalized probability distributions, not logits, and matches its paired CGR method’s sequence-evaluation budget exactly. It has positive observed dropout variance and does not remask committed positions. The idle control is a forward-call-matched diagnostic. Equal forward-call counts are not evidence of equal FLOPs or equal total computation; sequence evaluations, idle evaluations, forward calls, and runtime are reported separately.

The 25 evaluated methods were: {methods_list}.

## All-cell accuracy

Macro accuracy is averaged over record-level masked-character accuracies. Pooled micro accuracy sums correct masked characters and scored masked characters across all 15 cells. Training-seed SD is computed across the three per-training-seed averages over masks. Mask-seed SD is computed separately across the five per-mask-seed averages over training seeds. These SDs describe observed variability across these small, fixed seed sets; they are not independent-sample confidence intervals.

{table_metrics}

## Paired baseline comparisons and seed consistency

Paired differences are CGR macro accuracy minus baseline macro accuracy. Per-cell bootstrap intervals resample records within each cell. Training-seed and mask-seed intervals first average repeated cell differences per record, then resample the 1,686 held-out record IDs; they do not count repeated masks as new independent records. All-cell intervals use the same record-clustered approach. See [paired results by cell](results/paired_bootstrap_by_cell.csv), [by training seed](results/paired_difference_by_training_seed.csv), [by mask seed](results/paired_difference_by_mask_seed.csv), and [all cells](results/paired_difference_all_cells.csv).

{table_consistency}

A positive pooled average alone is not treated as improvement. The direction column tests whether the sign is consistent across all individual cells, the three training-seed averages, and the five masking-seed averages. No method is described as consistently improving unless the observed differences are directionally consistent across both seed dimensions; intervals remain conditional record-bootstrap intervals and do not turn these exploratory repetitions into independent test sets.

## Source, confidence, and first-commit analysis

Source-corpus results pool scored characters within PHINC and IndicCorpV2 over all cells. Macro accuracy remains a mean over records. See the full [source-stratified all-cell CSV](results/source_stratified_all_cells.csv) and [by-cell source CSV](results/source_stratified_by_cell.csv).

{table_sources}

Confidence AUROC measures whether the first-commit entropy confidence ranks correct masked positions above incorrect ones. The lowest-confidence decile is deterministic, selected within each cell and method. Confidence bins and per-cell values are in [confidence metrics](results/confidence_metrics_by_cell.csv) and [confidence bins](results/confidence_bins_by_cell.csv). First-commit accuracy and final accuracy are reported per cell in [first-commit versus final results](results/first_commit_vs_final_by_cell.csv).

{table_confidence}

## Compute and runtime

Actual hardware was {env['platform']} ({env['machine']}); evaluation ran on {env['device_used']} with {env['torch_num_threads']} PyTorch threads. CUDA was unavailable and MPS was unavailable. The environment was Python {env['python_version'].split()[0]} with PyTorch {env['torch_version']}.

{partial_runtime}

{table_costs}

Per-cell counts for network calls, sequence evaluations, idle evaluations, MC-dropout budgets and runtime are in [test_cell_metrics.csv](results/test_cell_metrics.csv); per-method totals and per-item averages are in [method_costs_all_cells.csv](results/method_costs_all_cells.csv). The six MC controls per cell had exact sequence-evaluation budgets and positive observed variance; the final verification report records counters and control checks.

## Cell completion and run history

The grid completed all 15 combinations. Each cell evaluated 1,686 records and 42,150 item-method rows; position-row totals vary with the generated masks and are checked against scored masked positions. A prior shell interruption occurred during seed 21 × mask 404 after 351 records; the durable ledger was resumed and the cell exported successfully. There were no remaining incomplete cells and no failed cell was marked complete. Logs are under [logs](logs/), and the authoritative per-cell completion data are in [FINAL_RESULTS_VALIDATION.json](reports/FINAL_RESULTS_VALIDATION.json).

{table_runtime}

## Descriptive comparison with v2

{historical_note} The v2-versus-v3 comparison is descriptive only: both evaluations reuse the same held-out records and frozen checkpoints, and v3 changes the record-ID-keyed mask seed. It is not an independent-test comparison. Full values are in [historical_v2_seed101_vs_v3_mask202.csv](results/historical_v2_seed101_vs_v3_mask202.csv).

## Deliverables and limitations

The consolidated outputs include per-cell and per-seed metrics, pooled micro metrics, source-stratified results, confidence analyses, paired comparisons, and separate training-seed and mask-seed variability summaries. Validation confirms 15 completion markers, 1,686 test IDs per cell, 25 methods, no duplicated/lost item or position rows, identical held-out record IDs, deterministic mask manifests, matching hook counters, exact MC sequence budgets, positive MC variance, no MC remasking, and random-control remasking schedules paired to CGR.

Forward-call matching does not imply equal total compute. The repeated masks reuse the same examples and checkpoints. The small number of training and masking seeds limits generalization of variability estimates. Benchmark quality is masked reconstruction quality, not open-ended generation quality. The v2 comparison is descriptive because test records are reused.

See [verification report](reports/FINAL_RESULTS_VALIDATION.json), [environment](reports/ENVIRONMENT.json), [artifact SHA-256 manifest](reports/ARTIFACT_SHA256.json), and the [reproducibility ZIP](../BharatDLM_v3_complete_results.zip).
'''
    (ROOT / "FINAL_BENCHMARK_REPORT.md").write_text(report, encoding="utf-8")
    previous = f'''# Previous v2 versus complete v3 comparison

This comparison is descriptive, not an independent-test comparison. V2 test results were already inspected. Both versions reuse the same held-out records and frozen checkpoints; v3 varies record-ID-keyed masking seeds and includes the complete five-mask extension.

{historical_note}

See [full per-training-seed and method comparisons](results/historical_v2_seed101_vs_v3_mask202.csv) and [the complete v3 benchmark report](FINAL_BENCHMARK_REPORT.md).
'''
    (ROOT / "PREVIOUS_V2_VS_V3.md").write_text(previous, encoding="utf-8")
    status = "# Earlier interrupted execution status\n\nThis file preserves the checkpoint recorded before the resumed run. It reported 7/15 complete and an interrupted seed-21 × mask-404 cell. The resumed run subsequently completed the full 15-cell grid. See [FINAL_BENCHMARK_REPORT.md](FINAL_BENCHMARK_REPORT.md) and [FINAL_RESULTS_VALIDATION.json](reports/FINAL_RESULTS_VALIDATION.json) for final validated status.\n"
    (ROOT / "reports" / "INCOMPLETE_EXECUTION_STATUS.md").write_text(status, encoding="utf-8")
    print(f"wrote final report for {len(cells)} cells; {partial_runtime}")


if __name__ == "__main__":
    main()

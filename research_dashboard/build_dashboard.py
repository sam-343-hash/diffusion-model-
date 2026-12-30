import csv
import html
import json
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarking/results/all-mask-analysis"
BASELINES = ROOT / "benchmarking/results"
V3 = ROOT / "bharatdlm-reproducibility/results/csv-json/outputs/v3_mask_robustness"
MANIFEST = V3 / "data/group_modelview_v2_manifest.csv.zst"
OUT = ROOT / "research_dashboard/index.html"


def csv_rows(path):
    if not path.exists():
        return []
    if path.suffix == ".zst":
        process = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
        try:
            data = list(csv.DictReader(process.stdout))
        finally:
            process.stdout.close()
            if process.wait():
                raise RuntimeError(f"zstd failed: {path}")
        return data
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(rows, columns, limit=100):
    head = "".join(f"<th>{html.escape(label)}</th>" for label, _ in columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(key) or 'N/A'))}</td>" for _, key in columns) + "</tr>" for row in rows[:limit])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body or '<tr><td colspan=10>No validated rows available</td></tr>'}</tbody></table>"


def pct(value):
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def fmt(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def make_examples():
    manifest = {row["row_id"]: row for row in csv_rows(MANIFEST) if row["split"] == "test"}
    prediction_path = BASELINES / "char-ngram-mask202-tuned-6f039d8/metrics_predictions.csv"
    pred = defaultdict(dict)
    for row in csv_rows(prediction_path):
        if row["model"] == "char_5gram_bidir":
            pred[row["record_id"]][int(row["position"])] = row["prediction"]
    examples = []
    seen_source = set()
    for rid, positions in pred.items():
        record = manifest.get(rid)
        if not record or record["source_corpus"] in seen_source:
            continue
        reference = record["text"][:64]
        masked = list(reference)
        restored = list(reference)
        for position, prediction in positions.items():
            masked[position] = "□"
            restored[position] = prediction
        examples.append({"source_corpus": record["source_corpus"], "reference": reference[:48],
                         "masked": "".join(masked[:48]), "restored": "".join(restored[:48]),
                         "masked_positions": len(positions)})
        seen_source.add(record["source_corpus"])
        if len(examples) == 2:
            break
    return examples


def main():
    cells = csv_rows(RESULTS / "all_cell_metrics.csv")
    source_cells = csv_rows(RESULTS / "source_metrics_by_cell.csv")
    paired = csv_rows(RESULTS / "record_level_paired_metrics.csv")
    char = csv_rows(RESULTS / "character_metrics_by_mask.csv")
    error_strata = csv_rows(RESULTS / "error_analysis_strata.csv")
    boot = csv_rows(RESULTS / "cluster_bootstrap_5gram_vs_bharatdlm.csv")
    fairness = json.loads((BASELINES / "baseline_fairness_audit.json").read_text(encoding="utf-8"))
    validation = json.loads((V3 / "reports/FINAL_RESULTS_VALIDATION.json").read_text(encoding="utf-8"))
    confidence = csv_rows(V3 / "results/confidence_metrics_by_cell.csv.zst")
    confidence_recomputed = csv_rows(BASELINES / "metric_audit_all_cells.csv")
    costs = csv_rows(V3 / "results/method_costs_all_cells.csv.zst")
    mask_summary = []
    for mask in (202, 303, 404, 505, 606):
        rows = [r for r in cells if int(r["mask_seed"]) == mask and r["model"] == "char_5gram_bidir"]
        character = next((r for r in char if int(r["mask_seed"]) == mask and r["model"] == "char_5gram_bidir"), {})
        run_name = "char-ngram-mask202-tuned-6f039d8" if mask == 202 else f"char-ngram-mask{mask}-tuned-1bb37e9"
        if mask == 303 and (BASELINES / "char-ngram-mask303-rerun-1bb37e9/run.log").exists():
            run_name = "char-ngram-mask303-rerun-1bb37e9"
        log = (BASELINES / run_name / "run.log").read_text(encoding="utf-8")
        baseline_seconds = next((line.split()[1] for line in log.splitlines() if line.startswith("real ")), "N/A")
        mask_summary.append({"mask": mask, "positions": rows[0]["positions"],
            "ngram_micro": pct(sum(float(r["baseline_micro_accuracy"]) for r in rows) / len(rows)),
            "ngram_record_macro": pct(sum(float(r["baseline_record_macro_accuracy"]) for r in rows) / len(rows)),
            "dlm_micro": pct(sum(float(r["bharatdlm_micro_accuracy"]) for r in rows) / len(rows)),
            "dlm_record_macro": pct(sum(float(r["bharatdlm_record_macro_accuracy"]) for r in rows) / len(rows)),
            "ngram_macro_f1": pct(character.get("masked_character_f1_macro")),
            "ngram_cer": pct(character.get("cer_micro_reconstructed_text")),
            "ngram_seconds": baseline_seconds})
    seed_rows = []
    for seed in (13, 21, 42):
        rows = [r for r in cells if int(r["training_seed"]) == seed and r["model"] == "char_5gram_bidir"]
        seed_rows.append({"seed": seed, "cells": len(rows),
            "ngram_macro": pct(sum(float(r["baseline_record_macro_accuracy"]) for r in rows) / len(rows)),
            "dlm_macro": pct(sum(float(r["bharatdlm_record_macro_accuracy"]) for r in rows) / len(rows)),
            "paired_difference": pct(sum(float(r["paired_record_macro_difference"]) for r in rows) / len(rows))})
    source_rows = []
    for source in sorted({r["source_corpus"] for r in source_cells}):
        rows = [r for r in source_cells if r["source_corpus"] == source and r["model"] == "char_5gram_bidir"]
        source_rows.append({"source": source, "records": rows[0]["records"],
            "ngram_micro": pct(sum(float(r["baseline_micro_accuracy"]) for r in rows) / len(rows)),
            "dlm_micro": pct(sum(float(r["bharatdlm_micro_accuracy"]) for r in rows) / len(rows)),
            "paired_record_macro": pct(sum(float(r["paired_record_macro_difference"]) for r in rows) / len(rows))})
    overall = next((r for r in boot if r["analysis"] == "all_training_and_mask_seeds_mean_within_record"), {})
    overall_table = [{"unit": "Source-group clustered, source-stratified", "macro": pct(overall.get("mean_record_source_macro_difference")),
        "macro_ci": f"[{pct(overall.get('record_source_macro_ci_low'))}, {pct(overall.get('record_source_macro_ci_high'))}]",
        "micro": pct(overall.get("pooled_micro_difference")),
        "micro_ci": f"[{pct(overall.get('pooled_micro_cluster_ci_low'))}, {pct(overall.get('pooled_micro_cluster_ci_high'))}]"},
        {"unit": "Record bootstrap, same paired estimand", "macro": pct(overall.get("mean_record_source_macro_difference")),
        "macro_ci": f"[{pct(overall.get('record_bootstrap_macro_ci_low'))}, {pct(overall.get('record_bootstrap_macro_ci_high'))}]",
        "micro": pct(overall.get("pooled_micro_difference")),
        "micro_ci": f"[{pct(overall.get('pooled_micro_record_bootstrap_ci_low'))}, {pct(overall.get('pooled_micro_record_bootstrap_ci_high'))}]"}]
    baseline_conf = [r for r in confidence if r["method"] == "baseline"]
    top1_conf = [r for r in confidence_recomputed if r["method"] == "baseline"]
    avg_conf = {
        "confidence_auroc_correct": sum(float(r["confidence_auroc_correct"]) for r in baseline_conf) / len(baseline_conf),
        "lowest_confidence_decile_accuracy": sum(float(r["lowest_confidence_decile_accuracy"]) for r in baseline_conf) / len(baseline_conf),
        "top1_probability_auroc": sum(float(r["top1_probability_auroc"]) for r in top1_conf) / len(top1_conf),
    }
    selected_cost = [r for r in costs if r["method"] == "baseline"]
    examples = make_examples()
    error_groups = defaultdict(lambda: {"ngram_correct": 0, "ngram_n": 0, "dlm_correct": 0, "dlm_n": 0})
    for row in error_strata:
        key = (row["dimension"], row["bucket"])
        group = error_groups[key]
        if row["method"] == "char_5gram_bidir":
            group["ngram_correct"] += int(row["correct"])
            group["ngram_n"] += int(row["positions"])
        elif row["method"].startswith("bharatdlm_seed"):
            group["dlm_correct"] += int(row["correct"])
            group["dlm_n"] += int(row["positions"])
    error_rows = [{"dimension": dimension, "bucket": bucket, "positions": values["ngram_n"],
        "ngram_accuracy": pct(values["ngram_correct"] / values["ngram_n"] if values["ngram_n"] else None),
        "dlm_accuracy": pct(values["dlm_correct"] / values["dlm_n"] if values["dlm_n"] else None)}
        for (dimension, bucket), values in sorted(error_groups.items())]
    completed = len(validation["completed_cells"])
    v3_secs = sum(float(r["wall_seconds"]) for r in validation["completed_cells"] if r["wall_seconds"] is not None)
    html_doc = """<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>BharatDLM research evidence</title><style>body{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#1c2733}h1,h2{color:#123b5d;margin-top:1.6em}.note{background:#fff3cf;border-left:5px solid #bd8b00;padding:14px}table{border-collapse:collapse;width:100%;margin:14px 0 30px;font-size:.94em}th,td{border:1px solid #ccd5df;padding:8px;text-align:left}th{background:#e8f0f6}code{background:#f1f3f5;padding:2px 4px}.story{padding:12px 18px;background:#f4f8fb;border-radius:8px}.example{overflow-wrap:anywhere;background:#f6f8fa;padding:8px}</style></head><body><h1>BharatDLM research evidence dashboard</h1>"""
    html_doc += "<p class='note'>Post-hoc exploratory results. Five masking seeds reuse the same 1,686 held-out records; they do not form five independent test sets. The n-gram and BharatDLM targets and 64-codepoint views match, but contextual reach differs.</p>"
    html_doc += f"<p>Validated BharatDLM cells: <b>{completed}/15</b>. Saved v3 reports record CPU execution on ARM64 macOS; sum of available cell wall times is {v3_secs/3600:.2f} hours (one cell wall-time field is unavailable). New n-gram evaluations ran on CPU.</p>"
    html_doc += "<h2>Research story</h2><div class='story'><ol><li>Original method: confidence-guided remasking for a compact masked diffusion model.</li><li>Limitation: the existing prototype does not yet beat basic character restoration baselines.</li><li>Discovery: a train-only bidirectional 5-gram reaches about 34% accuracy on matched masked positions, versus about 18% for saved BharatDLM first commits.</li><li>Implication: improve representation and establish a fair context/compute baseline before claiming gains from remasking.</li><li>Next direction: controlled codepoint, grapheme-cluster, and akshara experiments.</li><li>Next steps: store decoded predictions, report source-group uncertainty, and tune only on development data.</li></ol></div>"
    html_doc += "<h2>Mask-seed comparison</h2>" + table(mask_summary, [("Mask seed", "mask"), ("Positions", "positions"), ("5-gram micro", "ngram_micro"), ("5-gram record macro", "ngram_record_macro"), ("BharatDLM micro", "dlm_micro"), ("BharatDLM record macro", "dlm_record_macro"), ("5-gram macro character F1", "ngram_macro_f1"), ("5-gram reconstructed CER", "ngram_cer"), ("5-gram CPU wall seconds", "ngram_seconds")])
    html_doc += "<h2>Training-seed variation</h2>" + table(seed_rows, [("Training seed", "seed"), ("Mask cells", "cells"), ("5-gram record macro", "ngram_macro"), ("BharatDLM record macro", "dlm_macro"), ("Paired difference", "paired_difference")])
    html_doc += "<h2>Source-corpus results, averaged over saved cells</h2>" + table(source_rows, [("Source", "source"), ("Records", "records"), ("5-gram micro", "ngram_micro"), ("BharatDLM micro", "dlm_micro"), ("Paired record-macro difference", "paired_record_macro")])
    html_doc += "<h2>Error analysis strata</h2><p>Descriptive pooled position accuracy by target-character training frequency, whitespace word-boundary position, contiguous visible local context, nearby mask density, and contiguous masked-span length. BharatDLM results pool the three saved training seeds; repeated masks reuse records. These strata are not independent comparisons.</p>" + table(error_rows, [("Dimension", "dimension"), ("Bucket", "bucket"), ("5-gram positions", "positions"), ("5-gram accuracy", "ngram_accuracy"), ("BharatDLM accuracy", "dlm_accuracy")])
    html_doc += "<h2>Paired uncertainty</h2><p>For the overall analysis, repeated masks and training seeds are averaged within record before resampling. The cluster bootstrap resamples source groups within each source corpus; the record bootstrap resamples records within source. Both use 10,000 replicates and RNG seed 20301230.</p>" + table(overall_table, [("Sampling unit", "unit"), ("Source-macro effect", "macro"), ("95% interval", "macro_ci"), ("Pooled micro effect", "micro"), ("95% interval", "micro_ci")])
    html_doc += "<h2>Confidence metrics</h2><p>Means over the 15 saved BharatDLM baseline cells: top-1 probability AUROC for correctness " + pct(avg_conf["top1_probability_auroc"]) + "; normalized-entropy confidence AUROC " + pct(avg_conf["confidence_auroc_correct"]) + "; lowest-confidence-decile accuracy " + pct(avg_conf["lowest_confidence_decile_accuracy"]) + ". Per-cell confidence bins, metric definitions, and reliability outputs remain in the frozen v3 result directory.</p>"
    html_doc += "<h2>Reconstruction examples from the bidirectional 5-gram</h2><p>These are actual mask-202 examples reconstructed with the baseline. BharatDLM predicted character IDs were not retained, so its full strings cannot be shown.</p>"
    for example in examples:
        html_doc += f"<p><b>{html.escape(example['source_corpus'])}</b><br>Reference: <span class='example'>{html.escape(example['reference'])}</span><br>Masked: <span class='example'>{html.escape(example['masked'])}</span><br>5-gram: <span class='example'>{html.escape(example['restored'])}</span></p>"
    html_doc += "<h2>Experiment and reproducibility details</h2><ul><li>Manifest: corrected group/model-view split; 30,338 train, 1,686 dev, 1,686 test.</li><li>Baseline alpha: 0.01, selected on development only.</li><li>Per-mask paired position counts: 47,193; 47,167; 47,200; 47,418; 47,175.</li><li>Count-baseline logs are preserved in <code>benchmarking/results/char-ngram-mask*-*</code>.</li><li>Saved v3 validation report confirms hooks and MC budgets. Check <code>reports/FINAL_RESULTS_VALIDATION.json</code>.</li><li>Current Python has no PyTorch; the saved v3 environment used PyTorch 2.14.1 on CPU. No neural run was started here.</li></ul>"
    html_doc += "<h2>Interpretation</h2><p>The bidirectional 5-gram performs better on every saved training/mask combination. This is a descriptive baseline result, not evidence that the model's CGR mechanism should be selected or rejected: the comparison is post-hoc, repeated masks share records, and context/parameter budgets are not matched.</p><p>Source-group bootstrap details, all cells, source rows, and per-record paired outcomes are saved under <code>benchmarking/results/all-mask-analysis/</code>.</p></body></html>"
    OUT.write_text(html_doc, encoding="utf-8")
    print(f"wrote {OUT}; cells={completed}; comparison rows={len(cells)}; paired records={len(paired)}; bootstrap={len(boot)}; cost rows={len(selected_cost)}")


if __name__ == "__main__":
    main()

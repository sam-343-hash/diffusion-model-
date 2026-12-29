import csv
import html
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarking/results/char-ngram-mask202-tuned-6f039d8/metrics.csv"
PAIRED = ROOT / "benchmarking/results/char-ngram-mask202-tuned-6f039d8/paired_comparison.csv"
RECORDS = ROOT / "benchmarking/results/char-ngram-mask202-tuned-6f039d8/record_macro_metrics.csv"
METRICS = ROOT / "benchmarking/results/metric-audit-c12da13/metrics.csv"
V2_SANITY = ROOT / "benchmarking/results/v2-sanity-reproduction/metrics.csv"
CONFIG = ROOT / "benchmarking/configs/char-ngram-mask202-tuned-6f039d8.json"
OUT = ROOT / "research_dashboard/index.html"


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(data, columns):
    head = "".join(f"<th>{html.escape(label)}</th>" for label, _ in columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(key) or 'N/A'))}</td>" for _, key in columns) + "</tr>" for row in data)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body or '<tr><td colspan=8>N/A: result file not available</td></tr>'}</tbody></table>"


def main():
    baseline = rows(BASELINES)
    paired = rows(PAIRED)
    record_metrics = rows(RECORDS)
    metrics = rows(METRICS)
    sanity = rows(V2_SANITY)
    config = __import__("json").loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
    predictions = rows(ROOT / "benchmarking/results/char-ngram-mask202/metrics_predictions.csv")
    by_script = {}
    for row in predictions:
        key = (row["model"], row["script"])
        value = by_script.setdefault(key, [0, 0])
        value[0] += int(row["correct"])
        value[1] += 1
    script_rows = [{"model": key[0], "script": key[1], "correct": v[0], "positions": v[1], "accuracy": v[0] / v[1]} for key, v in sorted(by_script.items())]
    html_doc = """<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>BharatDLM research dashboard</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 18px;color:#172033}h1,h2{color:#12355b}.note{padding:12px;background:#fff5d6}table{border-collapse:collapse;width:100%;margin:16px 0 32px}th,td{border:1px solid #ccd5df;padding:8px;text-align:left}th{background:#e9f1f8}small{color:#526170}</style></head><body><h1>BharatDLM experimental dashboard</h1><p class='note'>Post-hoc exploratory evidence only. Mask seeds reuse the same held-out records. Missing results are shown as N/A.</p><h2>Frozen-mask character baseline results</h2>"""
    html_doc += table(baseline, [("Method", "model"), ("Source", "source_corpus"), ("Correct", "correct"), ("Positions", "positions"), ("Accuracy", "micro_accuracy")])
    html_doc += "<h2>Paired correctness outcomes versus saved BharatDLM</h2>"
    html_doc += table(paired, [("Method", "model"), ("Source", "source_corpus"), ("Positions", "positions"), ("Baseline accuracy", "baseline_accuracy"), ("BharatDLM accuracy", "bharatdlm_accuracy"), ("Difference", "paired_difference"), ("Baseline only correct", "baseline_only_correct"), ("BharatDLM only correct", "bharatdlm_only_correct")])
    html_doc += "<h2>Record-macro paired metrics</h2>" + table([r for r in record_metrics if r.get("source_corpus") == "ALL"], [("Method", "model"), ("Records", "records"), ("Positions", "positions"), ("Micro accuracy", "micro_accuracy"), ("Record macro", "record_macro_accuracy"), ("Source macro", "source_macro_accuracy"), ("BharatDLM record macro", "bharatdlm_record_macro_accuracy")])
    html_doc += "<h2>Script-wise character restoration</h2>" + table(script_rows, [("Method", "model"), ("Script", "script"), ("Correct", "correct"), ("Positions", "positions"), ("Accuracy", "accuracy")])
    html_doc += "<h2>Saved v2 training-seed breakdown</h2>" + table([r for r in sanity if not r.get("source_corpus")], [("Seed", "training_seed"), ("Model", "model"), ("Correct", "correct"), ("Positions", "positions"), ("Micro", "micro_accuracy"), ("Record macro", "record_macro_accuracy")])
    html_doc += "<h2>Confidence metric audit</h2><p>Showing saved per-cell baseline rows. This table keeps training and mask cells separate.</p>"
    base_metrics = [r for r in metrics if r.get("method") == "baseline"]
    html_doc += table(base_metrics, [("Cell", "cell"), ("Positions", "positions"), ("Top-1 correctness AUROC", "top1_probability_auroc"), ("Entropy correctness AUROC", "normalized_entropy_confidence_auroc"), ("Top-1 error PR-AUC", "top1_error_detection_pr_auc"), ("Entropy error PR-AUC", "entropy_error_detection_pr_auc"), ("ECE", "top1_probability_ece_10_equal_width"), ("Brier", "top1_probability_brier_correctness")])
    html_doc += f"<h2>Run and model details</h2><p>Mask seed: {html.escape(str(config.get('mask_seed', 'N/A')))}. Fit + evaluation runtime: {html.escape(str(config.get('count_fit_and_evaluation_runtime_seconds', 'N/A')))} seconds. BharatDLM parameter count: approximately 0.14M in the saved report. New baseline parameter counts: N/A (count tables have not been serialized as model checkpoints).</p>"
    html_doc += "<h2>Unavailable from current artifacts</h2><p>Training/validation curves, CER/WER, exact BharatDLM reconstructed strings, FLOPs, context-length ablations, grapheme results, learned neural-baseline metrics and qualitative BharatDLM examples: N/A.</p><small>Rebuild: python3 research_dashboard/build_dashboard.py</small></body></html>"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html_doc, encoding="utf-8")
    print(f"wrote {OUT}; baseline rows={len(baseline)} paired rows={len(paired)} confidence baseline cells={len(base_metrics)}")


if __name__ == "__main__":
    main()

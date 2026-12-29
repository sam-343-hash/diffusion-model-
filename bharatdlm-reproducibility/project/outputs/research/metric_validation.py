import argparse
import csv
import math
import subprocess
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score


def auc(scores, labels):
    if len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def error_detection_metrics(confidence, correct):
    errors = [1 - label for label in correct]
    error_score = [1.0 - score for score in confidence]
    return auc(error_score, errors), (float(average_precision_score(errors, error_score))
                                      if sum(errors) else float("nan"))


def decile_accuracy(scores, labels, lowest):
    n = max(1, math.ceil(len(scores) * 0.1))
    indices = sorted(range(len(scores)), key=lambda i: (scores[i], i))
    chosen = indices[:n] if lowest else indices[-n:]
    return sum(labels[i] for i in chosen) / len(chosen)


def calibration(scores, labels, bins=10):
    counts = [0] * bins
    confidence = [0.0] * bins
    accuracy = [0.0] * bins
    brier = sum((score - label) ** 2 for score, label in zip(scores, labels)) / len(scores)
    for score, label in zip(scores, labels):
        index = min(bins - 1, int(score * bins))
        counts[index] += 1
        confidence[index] += score
        accuracy[index] += label
    ece = sum(counts[i] * abs(confidence[i] / counts[i] - accuracy[i] / counts[i])
              for i in range(bins) if counts[i]) / len(scores)
    return ece, brier, [(i, counts[i], confidence[i] / counts[i], accuracy[i] / counts[i])
                        for i in range(bins) if counts[i]]


def read_compressed_csv(path):
    process = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    try:
        yield from csv.DictReader(process.stdout)
    finally:
        process.stdout.close()
        code = process.wait()
        if code:
            raise RuntimeError(f"zstd failed for {path}: {code}")


def recompute(results_dir, output_csv, bins=10):
    paths = sorted(Path(results_dir).glob("train*_mask*_test/position_results.csv.zst"))
    if len(paths) != 15:
        raise ValueError(f"expected 15 test cell position files, found {len(paths)}")
    rows = []
    bin_rows = []
    for path in paths:
        groups = defaultdict(lambda: {"p": [], "h": [], "y": []})
        for row in read_compressed_csv(path):
            group = groups[row["method"]]
            group["p"].append(float(row["first_probability"]))
            group["h"].append(float(row["first_entropy_confidence"]))
            group["y"].append(int(row["first_correct"]))
        for method, g in sorted(groups.items()):
            ece, brier, nonempty = calibration(g["p"], g["y"], bins)
            p_error_auc, p_error_ap = error_detection_metrics(g["p"], g["y"])
            h_error_auc, h_error_ap = error_detection_metrics(g["h"], g["y"])
            low = decile_accuracy(g["p"], g["y"], True)
            high = decile_accuracy(g["p"], g["y"], False)
            rows.append({"cell": path.parent.name, "method": method, "positions": len(g["y"]),
                         "top1_probability_auroc": auc(g["p"], g["y"]),
                         "normalized_entropy_confidence_auroc": auc(g["h"], g["y"]),
                         "top1_error_detection_auroc": p_error_auc,
                         "top1_error_detection_pr_auc": p_error_ap,
                         "entropy_error_detection_auroc": h_error_auc,
                         "entropy_error_detection_pr_auc": h_error_ap,
                         "lowest_confidence_decile_accuracy": low,
                         "highest_confidence_decile_accuracy": high,
                         "top1_probability_ece_10_equal_width": ece,
                         "top1_probability_brier_correctness": brier})
            for i, count, conf, acc in nonempty:
                bin_rows.append({"cell": path.parent.name, "method": method, "bin_index": i,
                                 "bin_low": i / bins, "bin_high": (i + 1) / bins,
                                 "positions": count, "mean_top1_probability": conf,
                                 "accuracy": acc})
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bins_path = output_csv.with_name(output_csv.stem + "_reliability_bins.csv")
    with bins_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bin_rows[0]))
        w.writeheader()
        w.writerows(bin_rows)
    return rows, bins_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows, bins = recompute(args.results_dir, args.output)
    print(f"cells=15 method_cells={len(rows)} reliability_bins={bins}")


if __name__ == "__main__":
    main()

import argparse
import csv
from collections import defaultdict


def summarize(path, out):
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    seen = set()
    keys_by_method = defaultdict(set)
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["record_id"], int(row["position"]))
            method = row["model"]
            if key in keys_by_method[method]:
                raise ValueError(f"duplicate method-position key: {method} {key}")
            keys_by_method[method].add(key)
            if row["bharatdlm_first_correct"] == "":
                raise ValueError("BharatDLM correctness missing for a paired position")
            pred = int(row["correct"])
            model = int(row["bharatdlm_first_correct"])
            cell = counts[method][row["source_corpus"]]
            cell["positions"] += 1
            cell["baseline_correct"] += pred
            cell["bharatdlm_correct"] += model
            cell["baseline_only_correct"] += pred == 1 and model == 0
            cell["bharatdlm_only_correct"] += pred == 0 and model == 1
    if len({frozenset(v) for v in keys_by_method.values()}) != 1:
        raise ValueError("methods were not evaluated on identical positions")
    fields = ["model", "source_corpus", "positions", "baseline_correct", "baseline_accuracy",
              "bharatdlm_correct", "bharatdlm_accuracy", "paired_difference", "baseline_only_correct",
              "bharatdlm_only_correct"]
    with open(out, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, corpora in sorted(counts.items()):
            for corpus, c in sorted(corpora.items()):
                n = c["positions"]
                a = c["baseline_correct"] / n
                b = c["bharatdlm_correct"] / n
                writer.writerow({"model": method, "source_corpus": corpus, "positions": n,
                    "baseline_correct": c["baseline_correct"], "baseline_accuracy": a,
                    "bharatdlm_correct": c["bharatdlm_correct"], "bharatdlm_accuracy": b,
                    "paired_difference": a - b, "baseline_only_correct": c["baseline_only_correct"],
                    "bharatdlm_only_correct": c["bharatdlm_only_correct"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    summarize(args.predictions, args.output)


if __name__ == "__main__":
    main()

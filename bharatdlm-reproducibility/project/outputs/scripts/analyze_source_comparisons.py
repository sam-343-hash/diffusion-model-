import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "test_results"
SEEDS = (13, 21, 42)
RESAMPLES = 2000


def plan(names):
    available = set(names)
    output = []
    for method in names:
        if not method.startswith("cgr_"):
            continue
        output.append((method, "baseline", "final_accuracy"))
        for prefix in ("random_matched__", "compute_matched__"):
            other = prefix + method
            if other in available:
                output.append((method, other, "final_accuracy"))
        if "_word_" in method:
            token = method.replace("_word_", "_token_", 1)
            if token in available:
                output.extend(((method, token, "oov_excess"), (method, token, "invalid_mark_excess")))
    return output


def interval(differences, seed):
    if len(differences) < 2:
        return (sum(differences) / len(differences), None, None)
    generator = random.Random(seed)
    means = []
    for _ in range(RESAMPLES):
        means.append(sum(differences[generator.randrange(len(differences))] for _ in differences) / len(differences))
    means.sort()
    return sum(differences) / len(differences), means[int(0.025 * RESAMPLES)], means[min(RESAMPLES - 1, int(0.975 * RESAMPLES))]


def main():
    result_rows = []
    for training_seed in SEEDS:
        with (RESULTS / f"test_seed{training_seed}_item_results.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        names = list(dict.fromkeys(row["method"] for row in rows))
        methods = defaultdict(dict)
        sources = sorted({row["source_corpus"] for row in rows})
        for row in rows:
            methods[(row["source_corpus"], row["method"])][row["record_id"]] = row
        for source in sources:
            for candidate, reference, metric in plan(names):
                left = methods[(source, candidate)]
                right = methods[(source, reference)]
                shared = sorted(set(left) & set(right))
                differences = [float(left[item][metric]) - float(right[item][metric]) for item in shared]
                mean_difference, lower, upper = interval(differences, training_seed * 100003 + len(result_rows))
                result_rows.append({"training_seed": training_seed, "source_corpus": source, "candidate": candidate, "reference": reference, "metric": metric, "paired_items": len(shared), "mean_difference": mean_difference, "ci_low": lower, "ci_high": upper, "bootstrap_unit": "test record ID"})
    target = RESULTS / "test_source_comparisons.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=result_rows[0].keys())
        writer.writeheader()
        writer.writerows(result_rows)
    print(f"wrote {len(result_rows)} source-stratified paired comparisons to {target}")


if __name__ == "__main__":
    main()

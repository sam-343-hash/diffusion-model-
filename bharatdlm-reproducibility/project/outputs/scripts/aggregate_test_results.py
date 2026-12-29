import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "test_results"
SEEDS = (13, 21, 42)
METRICS = ("final_accuracy", "first_commit_accuracy", "network_calls", "sequence_evaluations", "idle_evaluations", "positions_remasked", "flipped_positions", "seconds", "oov_excess", "invalid_mark_excess")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def mean(values):
    usable = [float(value) for value in values if value not in ("", "nan", "None") and not math.isnan(float(value))]
    return statistics.mean(usable) if usable else float("nan")


def sd(values):
    usable = [float(value) for value in values if value not in ("", "nan", "None") and not math.isnan(float(value))]
    return statistics.stdev(usable) if len(usable) > 1 else 0.0


def main():
    rows = []
    for seed in SEEDS:
        rows.extend(read_csv(RESULTS / f"test_seed{seed}_item_results.csv"))
    per_seed = defaultdict(list)
    for row in rows:
        per_seed[(int(row["training_seed"]), row["method"], row["source_corpus"])].append(row)
    seed_rows = []
    for (seed, method, source), members in sorted(per_seed.items()):
        result = {"training_seed": seed, "method": method, "source_corpus": source, "items": len(members)}
        for metric in METRICS:
            result[metric] = mean([member[metric] for member in members])
        result["hook_verified_all"] = all(member["hook_verified"] == "True" for member in members)
        seed_rows.append(result)
    overall_groups = defaultdict(list)
    for row in rows:
        overall_groups[(int(row["training_seed"]), row["method"])].append(row)
    for (seed, method), members in sorted(overall_groups.items()):
        result = {"training_seed": seed, "method": method, "source_corpus": "all", "items": len(members)}
        for metric in METRICS:
            result[metric] = mean([member[metric] for member in members])
        result["hook_verified_all"] = all(member["hook_verified"] == "True" for member in members)
        seed_rows.append(result)
    seed_path = RESULTS / "test_seed_level_metrics.csv"
    with seed_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=seed_rows[0].keys())
        writer.writeheader()
        writer.writerows(seed_rows)
    grouped = defaultdict(list)
    for row in seed_rows:
        grouped[(row["method"], row["source_corpus"])].append(row)
    aggregate = []
    for (method, source), members in sorted(grouped.items()):
        result = {"method": method, "source_corpus": source, "training_seeds": len(members)}
        for metric in METRICS:
            result[f"mean_{metric}"] = mean([member[metric] for member in members])
            result[f"sd_across_training_seeds_{metric}"] = sd([member[metric] for member in members])
        result["hook_verified_all"] = all(member["hook_verified_all"] for member in members)
        aggregate.append(result)
    aggregate_path = RESULTS / "test_seed_aggregate.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=aggregate[0].keys())
        writer.writeheader()
        writer.writerows(aggregate)
    for row in aggregate:
        if row["source_corpus"] == "PHINC" and row["method"] in ("baseline", "cgr_word_stored", "cgr_token_stored"):
            print(row["method"], row["source_corpus"], row["mean_final_accuracy"], row["sd_across_training_seeds_final_accuracy"])
        if row["source_corpus"] == "IndicCorpV2" and row["method"] in ("baseline", "cgr_word_stored", "cgr_token_stored"):
            print(row["method"], row["source_corpus"], row["mean_final_accuracy"], row["sd_across_training_seeds_final_accuracy"])
    print(f"wrote {seed_path} and {aggregate_path}")


if __name__ == "__main__":
    main()

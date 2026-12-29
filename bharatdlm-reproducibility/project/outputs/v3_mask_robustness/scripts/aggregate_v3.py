import csv
import hashlib
import json
import math
import random
import statistics
import os
import numpy as np
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def auc(rows):
    positives = [float(row["first_entropy_confidence"]) for row in rows if int(row["first_correct"])]
    negatives = [float(row["first_entropy_confidence"]) for row in rows if not int(row["first_correct"])]
    if not positives or not negatives:
        return float("nan")
    pairs = sorted((value, 1) for value in positives) + sorted((value, 0) for value in negatives)
    ranks = {}
    i = 0
    rank_sum = 0.0
    values = sorted(value for value, _ in pairs)
    while i < len(values):
        j = i + 1
        while j < len(values) and values[j] == values[i]:
            j += 1
        rank = (i + 1 + j) / 2
        ranks[values[i]] = rank
        i = j
    rank_sum = sum(ranks[value] for value in positives)
    return (rank_sum - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives))


def bootstrap(values, seed, n=2000):
    if not values:
        return float("nan"), float("nan"), float("nan")
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(n, len(array)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975], method="linear")
    return float(array.mean()), float(low), float(high)


def main():
    cells = []
    for path in sorted(RESULTS.glob("train*_mask*_test")):
        if (path / "cell_complete.json").exists():
            cells.append(path)
    expected_cells = {(seed, mask) for seed in (13, 21, 42) for mask in (202, 303, 404, 505, 606)}
    observed_cells = set()
    for path in cells:
        info = json.loads((path / "cell_complete.json").read_text())
        observed_cells.add((int(info["training_seed"]), int(info["mask_seed"])))
    if observed_cells != expected_cells or len(cells) != 15:
        raise SystemExit(f"refusing to aggregate incomplete or unexpected grid: found {len(cells)} cells: {sorted(observed_cells)}")
    combined_items = []
    combined_position_rows = 0
    paired_rows = []
    confidence_rows = []
    bin_rows = []
    metric_rows = []
    source_rows = []
    per_cell_rows = []
    micro_counts = defaultdict(lambda: [0, 0])
    paired_training_records = defaultdict(lambda: defaultdict(list))
    paired_mask_records = defaultdict(lambda: defaultdict(list))
    paired_grid_records = defaultdict(lambda: defaultdict(list))
    position_temp = RESULTS / "all_test_position_results.csv.tmp"
    position_stream = position_temp.open("w", newline="", encoding="utf-8")
    position_writer = None
    for cell in cells:
        info = json.loads((cell / "cell_complete.json").read_text())
        items = read_csv(cell / "item_results.csv")
        positions = read_csv(cell / "position_results.csv")
        combined_items.extend(items)
        if positions:
            if position_writer is None:
                position_writer = csv.DictWriter(position_stream, fieldnames=list(positions[0]))
                position_writer.writeheader()
            position_writer.writerows(positions)
            combined_position_rows += len(positions)
        training_seed = int(info["training_seed"])
        mask_seed = int(info["mask_seed"])
        for row in items:
            counts = micro_counts[(training_seed, mask_seed, row["method"])]
            counts[0] += int(row["correct_masked_characters"])
            counts[1] += int(row["scored_masked_characters"])
        values = defaultdict(dict)
        for row in items:
            values[row["method"]][row["record_id"]] = float(row["macro_accuracy"])
        baseline = values["baseline"]
        for method, by_id in values.items():
            if method == "baseline":
                continue
            shared = sorted(set(baseline) & set(by_id))
            diffs = [by_id[key] - baseline[key] for key in shared]
            mean, low, high = bootstrap(diffs, int(hashlib.sha256(f"{training_seed}:{mask_seed}:{method}".encode()).hexdigest()[:8], 16))
            paired_rows.append({"training_seed": training_seed, "mask_seed": mask_seed, "method": method, "reference": "baseline", "metric": "per_record_macro_accuracy", "n_records": len(shared), "mean_difference": mean, "bootstrap_95_low": low, "bootstrap_95_high": high})
            for record_id, difference in zip(shared, diffs):
                paired_training_records[(training_seed, method)][record_id].append(difference)
                paired_mask_records[(mask_seed, method)][record_id].append(difference)
                paired_grid_records[method][record_id].append(difference)
        grouped = defaultdict(list)
        for row in positions:
            grouped[row["method"]].append(row)
        for method, group in grouped.items():
            confidence_rows.append({"training_seed": training_seed, "mask_seed": mask_seed, "method": method, "scored_positions": len(group), "confidence_auroc_correct": auc(group)})
            ordered = sorted(group, key=lambda row: (float(row["first_entropy_confidence"]), row["record_id"], int(row["position"])))
            nlow = max(1, math.ceil(len(ordered) / 10))
            low_accuracy = statistics.mean(int(row["first_correct"]) for row in ordered[:nlow])
            confidence_rows[-1]["lowest_confidence_decile_n"] = nlow
            confidence_rows[-1]["lowest_confidence_decile_accuracy"] = low_accuracy
            for index in range(5):
                subset = [row for row in group if index / 5 <= float(row["first_probability"]) < (index + 1) / 5 or index == 4 and float(row["first_probability"]) == 1]
                bin_rows.append({"training_seed": training_seed, "mask_seed": mask_seed, "method": method, "bin_lower": index / 5, "bin_upper": (index + 1) / 5, "n": len(subset), "mean_confidence": statistics.mean(float(row["first_probability"]) for row in subset) if subset else float("nan"), "accuracy": statistics.mean(int(row["first_correct"]) for row in subset) if subset else float("nan")})
        for row in read_csv(cell / "source_summary.csv"):
            source_rows.append({"training_seed": training_seed, "mask_seed": mask_seed, **row})
        for row in read_csv(cell / "summary.csv"):
            if row["script"] == "all":
                per_cell_rows.append({"training_seed": training_seed, "mask_seed": mask_seed, **row})
        verify = read_csv(cell / "compute_budget_verification.csv")
        mc = [row for row in verify if row["method"].startswith("compute_matched_mc_dropout__")]
        idle = [row for row in verify if row["method"].startswith("forward_call_idle_matched__")]
        if len(mc) != len(items) // 25 * 6 or any(float(row["sequence_evaluation_mismatch"]) != 0 for row in mc) or any(float(row["dropout_probability_variance"]) <= 0 for row in mc):
            raise RuntimeError(f"MC-dropout budget/variance check failed in {cell.name}")
        if any(row["matching_mode"] not in ("padded_idle", "scheduled") for row in idle):
            raise RuntimeError(f"idle diagnostic mislabeled in {cell.name}")
        if any(row["hook_verified"] != "True" for row in verify):
            raise RuntimeError(f"independent forward-hook validation failed in {cell.name}")
        for row in mc:
            if int(row["target_sequence_evaluations"]) != int(row["actual_sequence_evaluations"]) or int(row["sequence_evaluation_mismatch"]) != 0 or float(row["dropout_probability_variance"]) <= 0:
                raise RuntimeError(f"MC-dropout compute/variance validation failed in {cell.name}")
        item_map = {(row["record_id"], row["method"]): row for row in items}
        for item in items:
            if item["family"] == "productive_mc_dropout_control" and (float(item["units_remasked"]) != 0 or float(item["positions_remasked"]) != 0):
                raise RuntimeError(f"MC-dropout remasked committed content in {cell.name}")
            if item["family"] == "random_control":
                parent = item["parent"]
                cgr_item = item_map[(item["record_id"], parent)]
                if float(item["units_remasked"]) != float(cgr_item["units_remasked"]):
                    raise RuntimeError(f"random-control remasked-unit schedule mismatch in {cell.name}")
        metric_rows.append({"training_seed": training_seed, "mask_seed": mask_seed, "test_items": len(set(row["record_id"] for row in items)), "item_method_rows": len(items), "position_rows": len(positions), "mc_rows": len(mc), "mc_budget_exact": True, "mc_positive_variance_rows": sum(float(row["dropout_probability_variance"]) > 0 for row in mc), "mc_network_calls": sum(int(row["network_calls"]) for row in mc), "mc_sequence_evaluations": sum(int(row["sequence_evaluations"]) for row in mc), "mc_seconds": sum(float(row["seconds"]) for row in mc), "idle_control_rows": len(idle), "idle_evaluations": sum(int(row["idle_evaluations"]) for row in verify), "network_calls": sum(int(row["network_calls"]) for row in verify), "sequence_evaluations": sum(int(row["sequence_evaluations"]) for row in verify), "total_recorded_seconds": sum(float(row["seconds"]) for row in verify)})
    write_csv(RESULTS / "paired_bootstrap_by_cell.csv", paired_rows)
    def paired_summary(groups, label):
        output = []
        for key, record_values in sorted(groups.items()):
            paired = [statistics.mean(values) for _, values in sorted(record_values.items())]
            seed_value = int(hashlib.sha256(f"{label}:{key}".encode()).hexdigest()[:8], 16)
            mean, low, high = bootstrap(paired, seed_value)
            group_fields = {"training_seed": key[0]} if label == "training_seed" else {"mask_seed": key[0]} if label == "mask_seed" else {"grid": "all_cells"}
            output.append({**group_fields, "method": key[1] if isinstance(key, tuple) else key, "reference": "baseline", "metric": "per_record_macro_accuracy_averaged_over_repeated_cells", "n_records": len(paired), "mean_difference": mean, "bootstrap_95_low": low, "bootstrap_95_high": high})
        return output
    write_csv(RESULTS / "paired_difference_by_training_seed.csv", paired_summary(paired_training_records, "training_seed"))
    write_csv(RESULTS / "paired_difference_by_mask_seed.csv", paired_summary(paired_mask_records, "mask_seed"))
    write_csv(RESULTS / "paired_difference_all_cells.csv", paired_summary(paired_grid_records, "grid"))
    write_csv(RESULTS / "confidence_metrics_by_cell.csv", confidence_rows)
    write_csv(RESULTS / "confidence_bins_by_cell.csv", bin_rows)
    write_csv(RESULTS / "test_cell_metrics.csv", metric_rows)
    write_csv(RESULTS / "source_stratified_by_cell.csv", source_rows)
    write_csv(RESULTS / "per_cell_all_method_summary.csv", per_cell_rows)
    write_csv(RESULTS / "all_test_item_results.csv", combined_items)
    position_stream.close()
    os.replace(position_temp, RESULTS / "all_test_position_results.csv")
    by_key = defaultdict(list)
    for row in per_cell_rows:
        by_key[(int(row["training_seed"]), row["method"])].append(row)
    averages = []
    for (training_seed, method), rows in sorted(by_key.items()):
        averages.append({"training_seed": training_seed, "method": method, "mask_seed_cells": len(rows), "mean_macro_across_masks": statistics.mean(float(row["macro_accuracy"]) for row in rows), "sd_macro_across_masks": statistics.stdev(float(row["macro_accuracy"]) for row in rows) if len(rows) > 1 else 0.0, "mean_micro_across_masks": statistics.mean(float(row["micro_accuracy"]) for row in rows), "sd_micro_across_masks": statistics.stdev(float(row["micro_accuracy"]) for row in rows) if len(rows) > 1 else 0.0, "mean_network_calls_per_item": statistics.mean(float(row["network_calls"]) for row in rows), "mean_sequence_evaluations_per_item": statistics.mean(float(row["sequence_evaluations"]) for row in rows), "mean_seconds_per_item": statistics.mean(float(row["seconds"]) for row in rows)})
    write_csv(RESULTS / "per_training_seed_mask_averages.csv", averages)
    seeds_by_method = defaultdict(list)
    for row in averages:
        seeds_by_method[row["method"]].append(row)
    seed_aggregate = []
    for method, rows in sorted(seeds_by_method.items()):
        seed_aggregate.append({"method": method, "training_seed_count": len(rows), "mask_seed_cells_per_training_seed": ";".join(f"{row['training_seed']}:{row['mask_seed_cells']}" for row in rows), "mean_macro_across_training_seeds": statistics.mean(float(row["mean_macro_across_masks"]) for row in rows), "sd_macro_across_training_seeds": statistics.stdev(float(row["mean_macro_across_masks"]) for row in rows) if len(rows) > 1 else 0.0, "mean_micro_across_training_seeds": statistics.mean(float(row["mean_micro_across_masks"]) for row in rows), "mean_network_calls_per_item": statistics.mean(float(row["mean_network_calls_per_item"]) for row in rows), "mean_sequence_evaluations_per_item": statistics.mean(float(row["mean_sequence_evaluations_per_item"]) for row in rows), "mean_seconds_per_item": statistics.mean(float(row["mean_seconds_per_item"]) for row in rows)})
    write_csv(RESULTS / "aggregate_across_training_seeds.csv", seed_aggregate)
    by_mask_method = defaultdict(list)
    for row in per_cell_rows:
        by_mask_method[(int(row["mask_seed"]), row["method"])].append(row)
    per_mask_rows = []
    for (mask_seed, method), rows in sorted(by_mask_method.items()):
        correct = sum(micro_counts[(int(row["training_seed"]), mask_seed, method)][0] for row in rows)
        scored = sum(micro_counts[(int(row["training_seed"]), mask_seed, method)][1] for row in rows)
        per_mask_rows.append({"mask_seed": mask_seed, "method": method, "training_seed_count": len(rows), "mean_macro_across_training_seeds": statistics.mean(float(row["macro_accuracy"]) for row in rows), "sd_macro_across_training_seeds": statistics.stdev(float(row["macro_accuracy"]) for row in rows) if len(rows) > 1 else 0.0, "mean_micro_across_training_seeds": statistics.mean(float(row["micro_accuracy"]) for row in rows), "pooled_micro_accuracy": correct / scored})
    write_csv(RESULTS / "per_mask_seed_training_averages.csv", per_mask_rows)
    by_method_mask = defaultdict(list)
    for row in per_mask_rows:
        by_method_mask[row["method"]].append(row)
    mask_aggregate = []
    for method, rows in sorted(by_method_mask.items()):
        mask_aggregate.append({"method": method, "mask_seed_count": len(rows), "mean_macro_across_mask_seeds": statistics.mean(float(row["mean_macro_across_training_seeds"]) for row in rows), "sd_macro_across_mask_seeds": statistics.stdev(float(row["mean_macro_across_training_seeds"]) for row in rows) if len(rows) > 1 else 0.0, "mean_micro_across_mask_seeds": statistics.mean(float(row["pooled_micro_accuracy"]) for row in rows), "sd_micro_across_mask_seeds": statistics.stdev(float(row["pooled_micro_accuracy"]) for row in rows) if len(rows) > 1 else 0.0})
    write_csv(RESULTS / "aggregate_across_mask_seeds.csv", mask_aggregate)
    pooled_by_method = defaultdict(list)
    for row in combined_items:
        pooled_by_method[row["method"]].append(row)
    pooled_metrics = []
    for method, rows in sorted(pooled_by_method.items()):
        pooled_metrics.append({"method": method, "cell_count": len(expected_cells), "item_method_rows": len(rows), "macro_accuracy_mean_across_cells": statistics.mean(float(row["macro_accuracy"]) for row in rows), "pooled_micro_accuracy": sum(int(row["correct_masked_characters"]) for row in rows) / sum(int(row["scored_masked_characters"]) for row in rows)})
    write_csv(RESULTS / "pooled_metrics_all_cells.csv", pooled_metrics)
    source_groups = defaultdict(list)
    cost_groups = defaultdict(list)
    for row in combined_items:
        source_groups[(row["source_corpus"], row["method"])].append(row)
        cost_groups[row["method"]].append(row)
    source_all = []
    for (source, method), rows in sorted(source_groups.items()):
        source_all.append({"source_corpus": source, "method": method, "item_runs": len(rows), "macro_accuracy_mean_across_cells": statistics.mean(float(row["macro_accuracy"]) for row in rows), "pooled_micro_accuracy": sum(int(row["correct_masked_characters"]) for row in rows) / sum(int(row["scored_masked_characters"]) for row in rows)})
    write_csv(RESULTS / "source_stratified_all_cells.csv", source_all)
    write_csv(RESULTS / "first_commit_vs_final_by_cell.csv", [{"training_seed": row["training_seed"], "mask_seed": row["mask_seed"], "method": row["method"], "first_commit_accuracy": row["first_commit_accuracy"], "final_accuracy": row["macro_accuracy"], "item_runs": row["item_runs"]} for row in per_cell_rows])
    method_costs = []
    for method, rows in sorted(cost_groups.items()):
        method_costs.append({"method": method, "family": rows[0]["family"], "item_runs": len(rows), "mean_network_calls_per_item": statistics.mean(int(row["network_calls"]) for row in rows), "mean_sequence_evaluations_per_item": statistics.mean(int(row["sequence_evaluations"]) for row in rows), "mean_idle_evaluations_per_item": statistics.mean(int(row["idle_evaluations"]) for row in rows), "mean_runtime_seconds_per_item": statistics.mean(float(row["seconds"]) for row in rows), "total_recorded_runtime_seconds": sum(float(row["seconds"]) for row in rows)})
    write_csv(RESULTS / "method_costs_all_cells.csv", method_costs)
    legacy_root = ROOT.parent / "v2" / "test_results"
    historical = []
    for cell in cells:
        info = json.loads((cell / "cell_complete.json").read_text())
        training_seed = int(info["training_seed"])
        if int(info["mask_seed"]) != 202:
            continue
        legacy_rows = read_csv(legacy_root / f"seed{training_seed}_summary.csv")
        current_rows = read_csv(cell / "summary.csv")
        legacy_by_method = {row["method"]: row for row in legacy_rows if row["script"] == "all"}
        current_by_method = {row["method"]: row for row in current_rows if row["script"] == "all"}
        for method in sorted(set(legacy_by_method) & set(current_by_method) & {"baseline", "cgr_token_stored", "cgr_word_stored", "cgr_token_entropy", "cgr_token_probed", "cgr_word_probed", "cgr_word_probed_joint"}):
            old_row, new_row = legacy_by_method[method], current_by_method[method]
            historical.append({"training_seed": training_seed, "historical_mask_seed": 101, "extension_mask_seed": 202, "method": method, "v2_seed101_macro_accuracy": old_row["macro_accuracy"], "v3_mask202_macro_accuracy": new_row["macro_accuracy"], "macro_difference_v3_minus_v2": float(new_row["macro_accuracy"]) - float(old_row["macro_accuracy"]), "v2_seed101_micro_accuracy": old_row["micro_accuracy"], "v3_mask202_micro_accuracy": new_row["micro_accuracy"], "micro_difference_v3_minus_v2": float(new_row["micro_accuracy"]) - float(old_row["micro_accuracy"])})
    write_csv(RESULTS / "historical_v2_seed101_vs_v3_mask202.csv", historical)
    ids_by_cell = {}
    for cell in cells:
        info = json.loads((cell / "cell_complete.json").read_text())
        items = read_csv(cell / "item_results.csv")
        ids_by_cell[(int(info["training_seed"]), int(info["mask_seed"]))] = set(row["record_id"] for row in items)
    id_sets = list(ids_by_cell.values())
    if id_sets and any(ids != id_sets[0] for ids in id_sets[1:]):
        raise RuntimeError("completed test cells do not contain the same record IDs")
    print(f"aggregated {len(cells)} completed cells; {len(combined_items)} item-method rows; {combined_position_rows} positions")


if __name__ == "__main__":
    main()

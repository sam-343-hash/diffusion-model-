import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1] / "v3_mask_robustness"
RESULTS = ROOT / "results"
METHODS = sorted({row["method"] for row in csv.DictReader((RESULTS / "pooled_metrics_all_cells.csv").open())})
CELLS = [(training_seed, mask_seed) for training_seed in (13, 21, 42) for mask_seed in (202, 303, 404, 505, 606)]


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values, seed, count=2000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(count, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975], method="linear")
    return float(values.mean()), float(low), float(high)


def auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and ordered[end] == ordered[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def close(a, b, tolerance=2e-12):
    if math.isnan(float(a)) and math.isnan(float(b)):
        return True
    return abs(float(a) - float(b)) <= tolerance


def audit_manifest_checkpoints_and_masks():
    sys.path.insert(0, str(ROOT))
    import tiny_dlmver2 as dlm

    manifest_path = ROOT / "data" / "group_modelview_v2_manifest.csv"
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    records = defaultdict(list)
    source_groups = defaultdict(set)
    model_views = set()
    full_texts = set()
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            records[row["split"]].append(row)
            source_groups[(row["source_corpus"], row["source_group_id"])].add(row["split"])
            model_view = row["text"][:64]
            if model_view in model_views or row["text"] in full_texts:
                raise AssertionError("duplicate effective model view or full text in frozen manifest")
            model_views.add(model_view)
            full_texts.add(row["text"])
    if {split: len(rows) for split, rows in records.items()} != {"train": 30338, "dev": 1686, "test": 1686}:
        raise AssertionError("split row counts differ from expected frozen manifest")
    if any(len(splits) != 1 for splits in source_groups.values()):
        raise AssertionError("a source group crosses frozen splits")
    checkpoint_states = {}
    for seed in (13, 21, 42):
        state = dlm.load_checkpoint(str(ROOT / "models" / f"seed{seed}.pt"), torch.device("cpu"))[1]
        if state.get("manifest_sha256") != manifest_digest:
            raise AssertionError(f"checkpoint {seed} does not bind the frozen manifest")
        checkpoint_states[seed] = state
    symbols = checkpoint_states[13]["symbols"]
    stoi = {symbol: index for index, symbol in enumerate(symbols)}
    expected_test_ids = [row["row_id"] for row in records["test"]]
    masks_by_seed = {}
    for mask_seed in (202, 303, 404, 505, 606):
        expected_map = {}
        for training_seed in (13, 21, 42):
            path = RESULTS / f"train{training_seed}_mask{mask_seed}_test" / "mask_manifest.csv"
            rows = read_rows(path)
            current = {row["record_id"]: row["masked_positions"] for row in rows}
            if len(rows) != 1686 or len(current) != 1686 or list(current) != expected_test_ids:
                raise AssertionError(f"mask manifest record coverage/order mismatch: {(training_seed, mask_seed)}")
            if training_seed == 13:
                expected_map = current
            elif current != expected_map:
                raise AssertionError(f"same mask seed differs across training seeds: {(training_seed, mask_seed)}")
        expected = {}
        for index, record in enumerate(records["test"]):
            tokens = dlm.encode_lines([record["text"]], stoi, 64)[0]
            scorable = tokens.ne(dlm.PAD_ID) & tokens.ne(dlm.UNK_ID)
            mask = dlm.choose_generated_mask(scorable, 0.5, mask_seed, record["row_id"])
            positions = ",".join(str(position) for position, selected in enumerate(mask.tolist()) if selected)
            expected[record["row_id"]] = positions
        if expected != expected_map:
            raise AssertionError(f"mask manifest differs from deterministic generator for seed {mask_seed}")
        masks_by_seed[mask_seed] = expected_map
    return {
        "manifest_sha256": manifest_digest,
        "split_counts": {split: len(rows) for split, rows in records.items()},
        "source_group_cross_split_collisions": 0,
        "cross_split_full_text_or_64_char_model_view_collisions": 0,
        "checkpoint_manifest_bindings": {str(seed): checkpoint_states[seed]["manifest_sha256"] for seed in checkpoint_states},
        "deterministic_test_masks_recreated": {str(seed): len(mapping) for seed, mapping in masks_by_seed.items()},
    }


def main():
    manifest_audit = audit_manifest_checkpoints_and_masks()
    stored_cell_metrics = {(int(row["training_seed"]), int(row["mask_seed"]), row["method"]): row for row in read_rows(RESULTS / "per_cell_all_method_summary.csv")}
    paired_cell_stored = {(int(row["training_seed"]), int(row["mask_seed"]), row["method"]): row for row in read_rows(RESULTS / "paired_bootstrap_by_cell.csv")}
    paired_training_stored = {(int(row["training_seed"]), row["method"]): row for row in read_rows(RESULTS / "paired_difference_by_training_seed.csv")}
    paired_mask_stored = {(int(row["mask_seed"]), row["method"]): row for row in read_rows(RESULTS / "paired_difference_by_mask_seed.csv")}
    paired_grid_stored = {row["method"]: row for row in read_rows(RESULTS / "paired_difference_all_cells.csv")}
    macro_by_cell = {}
    micro_counts = {}
    macro_diffs = defaultdict(dict)
    item_rows_total = 0
    position_rows_total = 0
    duplicate_rows = 0
    word_equivalence = defaultdict(lambda: {"item_rows": 0, "macro_equal": 0, "units_equal": 0, "positions_equal": 0, "remasked_position_sets_equal": 0, "first_correct_vector_equal": 0, "final_correct_vector_equal": 0})
    cgr_pairs = [("cgr_word_stored", "cgr_word_probed"), ("cgr_word_stored", "cgr_word_probed_joint"), ("cgr_word_probed", "cgr_word_probed_joint")]
    for training_seed, mask_seed in CELLS:
        cell = RESULTS / f"train{training_seed}_mask{mask_seed}_test"
        rows = read_rows(cell / "item_results.csv")
        item_rows_total += len(rows)
        grouped = defaultdict(list)
        unique = set()
        counts = defaultdict(lambda: [0, 0])
        for row in rows:
            key = row["record_id"], row["method"]
            if key in unique:
                duplicate_rows += 1
            unique.add(key)
            grouped[row["method"]].append(row)
            counts[row["method"]][0] += int(row["correct_masked_characters"])
            counts[row["method"]][1] += int(row["scored_masked_characters"])
        if len(rows) != 42150 or len(unique) != 42150 or len({row["record_id"] for row in rows}) != 1686:
            raise AssertionError(f"item count or key integrity failed: {training_seed=} {mask_seed=}")
        baseline = {row["record_id"]: float(row["macro_accuracy"]) for row in grouped["baseline"]}
        macro_by_cell[(training_seed, mask_seed)] = {}
        for method in METHODS:
            method_rows = grouped[method]
            macro = float(np.mean([float(row["macro_accuracy"]) for row in method_rows]))
            micro = counts[method][0] / counts[method][1]
            saved = stored_cell_metrics[(training_seed, mask_seed, method)]
            if not close(macro, saved["macro_accuracy"]) or not close(micro, saved["micro_accuracy"]):
                raise AssertionError(f"per-cell aggregate mismatch: {(training_seed, mask_seed, method)} {macro=} {micro=}")
            macro_by_cell[(training_seed, mask_seed)][method] = macro
            micro_counts[(training_seed, mask_seed, method)] = tuple(counts[method])
            macro_diffs[(training_seed, mask_seed, method)] = {row["record_id"]: float(row["macro_accuracy"]) - baseline[row["record_id"]] for row in method_rows if method != "baseline"}
            if method != "baseline":
                diff_values = [value for _, value in sorted(macro_diffs[(training_seed, mask_seed, method)].items())]
                seed_value = int(hashlib.sha256(f"{training_seed}:{mask_seed}:{method}".encode()).hexdigest()[:8], 16)
                observed = bootstrap(diff_values, seed_value)
                saved_diff = paired_cell_stored[(training_seed, mask_seed, method)]
                if any(not close(observed[index], saved_diff[name]) for index, name in enumerate(("mean_difference", "bootstrap_95_low", "bootstrap_95_high"))):
                    raise AssertionError(f"cell paired bootstrap mismatch: {(training_seed, mask_seed, method)} {observed}")
        for first, second in cgr_pairs:
            left = {row["record_id"]: row for row in grouped[first]}
            right = {row["record_id"]: row for row in grouped[second]}
            target = word_equivalence[(first, second)]
            for record_id in left:
                a, b = left[record_id], right[record_id]
                target["item_rows"] += 1
                target["macro_equal"] += float(a["macro_accuracy"]) == float(b["macro_accuracy"])
                target["units_equal"] += float(a["units_remasked"]) == float(b["units_remasked"])
                target["positions_equal"] += float(a["positions_remasked"]) == float(b["positions_remasked"])
    if item_rows_total != 632250 or duplicate_rows:
        raise AssertionError(f"item row integrity failed: {item_rows_total=} {duplicate_rows=}")
    per_method = []
    for method in METHODS:
        macro = float(np.mean([macro_by_cell[cell][method] for cell in CELLS]))
        correct = sum(micro_counts[(*cell, method)][0] for cell in CELLS)
        total = sum(micro_counts[(*cell, method)][1] for cell in CELLS)
        pooled_micro = correct / total
        saved = {row["method"]: row for row in read_rows(RESULTS / "pooled_metrics_all_cells.csv")}[method]
        if not close(macro, saved["macro_accuracy_mean_across_cells"]) or not close(pooled_micro, saved["pooled_micro_accuracy"]):
            raise AssertionError(f"all-cell aggregate mismatch: {method} {macro=} {pooled_micro=}")
        per_method.append({"method": method, "independent_macro_mean_over_15_cells": macro, "independent_pooled_micro_accuracy": pooled_micro})
    paired_groups = {"training_seed": defaultdict(lambda: defaultdict(list)), "mask_seed": defaultdict(lambda: defaultdict(list)), "grid": defaultdict(lambda: defaultdict(list))}
    for (training_seed, mask_seed, method), record_diffs in macro_diffs.items():
        for record_id, diff in record_diffs.items():
            paired_groups["training_seed"][(training_seed, method)][record_id].append(diff)
            paired_groups["mask_seed"][(mask_seed, method)][record_id].append(diff)
            paired_groups["grid"][method][record_id].append(diff)
    for label, groups in paired_groups.items():
        for key, grouped_diffs in groups.items():
            values = [float(np.mean(repeated)) for _, repeated in sorted(grouped_diffs.items())]
            seed_value = int(hashlib.sha256(f"{label}:{key}".encode()).hexdigest()[:8], 16)
            observed = bootstrap(values, seed_value)
            method = key[1] if isinstance(key, tuple) else key
            if label == "training_seed":
                saved = paired_training_stored[(key[0], method)]
            elif label == "mask_seed":
                saved = paired_mask_stored[(key[0], method)]
            else:
                saved = paired_grid_stored[method]
            if any(not close(observed[index], saved[name]) for index, name in enumerate(("mean_difference", "bootstrap_95_low", "bootstrap_95_high"))):
                raise AssertionError(f"{label} paired bootstrap mismatch: {key} {observed}")
    confidence_rows = []
    confidence_stored = {(int(row["training_seed"]), int(row["mask_seed"]), row["method"]): row for row in read_rows(RESULTS / "confidence_metrics_by_cell.csv")}
    for training_seed, mask_seed in CELLS:
        cell = RESULTS / f"train{training_seed}_mask{mask_seed}_test"
        collected = defaultdict(lambda: {"entropy": [], "correct": [], "prob": [], "id": [], "position": []})
        word_positions = defaultdict(lambda: defaultdict(dict))
        with (cell / "position_results.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                group = collected[row["method"]]
                group["entropy"].append(float(row["first_entropy_confidence"]))
                group["correct"].append(int(row["first_correct"]))
                group["prob"].append(float(row["first_probability"]))
                group["id"].append(row["record_id"])
                group["position"].append(int(row["position"]))
                if row["method"] in {method for pair in cgr_pairs for method in pair}:
                    word_positions[row["method"]][row["record_id"]][int(row["position"])] = (int(row["remask_count"]), int(row["first_correct"]), int(row["final_correct"]))
        for first, second in cgr_pairs:
            target = word_equivalence[(first, second)]
            for record_id in word_positions[first]:
                left = word_positions[first][record_id]
                right = word_positions[second][record_id]
                if set(left) != set(right):
                    raise AssertionError(f"masked-position mismatch: {(training_seed, mask_seed, record_id, first, second)}")
                target["remasked_position_sets_equal"] += {position for position, values in left.items() if values[0] > 0} == {position for position, values in right.items() if values[0] > 0}
                target["first_correct_vector_equal"] += all(left[position][1] == right[position][1] for position in left)
                target["final_correct_vector_equal"] += all(left[position][2] == right[position][2] for position in left)
        if set(collected) != set(METHODS):
            raise AssertionError(f"position file method set differs: {(training_seed, mask_seed)}")
        baseline_pairs = set(zip(collected["baseline"]["id"], collected["baseline"]["position"]))
        if len(baseline_pairs) != len(collected["baseline"]["position"]):
            raise AssertionError(f"duplicate baseline position key: {(training_seed, mask_seed)}")
        for method, group in collected.items():
            pairs = list(zip(group["id"], group["position"]))
            if len(set(pairs)) != len(pairs) or set(pairs) != baseline_pairs:
                raise AssertionError(f"duplicate or non-paired masked positions: {(training_seed, mask_seed, method)}")
            position_rows_total += len(pairs)
            score = auc(group["entropy"], group["correct"])
            ordering = sorted(range(len(group["prob"])), key=lambda i: (group["entropy"][i], group["id"][i], group["position"][i]))
            low_n = max(1, math.ceil(len(ordering) / 10))
            low_acc = float(np.mean([group["correct"][i] for i in ordering[:low_n]]))
            saved = confidence_stored[(training_seed, mask_seed, method)]
            if not close(score, saved["confidence_auroc_correct"]) or not close(low_acc, saved["lowest_confidence_decile_accuracy"]):
                raise AssertionError(f"confidence metric mismatch: {(training_seed, mask_seed, method)} {score=} {low_acc=}")
            confidence_rows.append({"training_seed": training_seed, "mask_seed": mask_seed, "method": method, "independent_auroc": score, "independent_lowest_decile_accuracy": low_acc, "position_count": len(group["correct"])})
    if position_rows_total != 17711475:
        raise AssertionError(f"position row total mismatch: {position_rows_total}")
    write_rows(Path(__file__).resolve().parent / "RESULTS_RECOMPUTATION.csv", per_method)
    report = {
        "status": "passed",
        "cells": len(CELLS),
        "methods": len(METHODS),
        "item_method_rows": item_rows_total,
        "position_rows": position_rows_total,
        "duplicate_item_keys": duplicate_rows,
        "cell_macro_micro_and_paired_bootstraps": "all matched saved aggregate tables within 2e-12",
        "training_seed_mask_seed_and_all_cell_record_bootstraps": "all matched saved aggregate tables within 2e-12",
        "position_confidence_auc_and_lowest_decile": "all 375 cell-method rows independently recomputed and matched",
        "word_method_output_equivalence": {f"{first}__vs__{second}": values for (first, second), values in word_equivalence.items()},
        "independent_pooled_metrics": per_method,
        "repeat_mask_dependence_handling": "repeated cells are averaged within record ID before seed-level and all-grid record bootstrap",
        "bootstrap_scope_caveat": "record bootstrap does not cluster IndicCorpV2 segments sharing a source_group_id",
        "manifest_checkpoint_and_deterministic_masks": manifest_audit,
    }
    (Path(__file__).resolve().parent / "RESULTS_RECOMPUTATION.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("independent_pooled_metrics", "word_method_output_equivalence")}, indent=2))


if __name__ == "__main__":
    main()

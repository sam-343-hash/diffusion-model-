import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
AUDIT = OUTPUTS / "research_audit"
MANIFEST = OUTPUTS / "v2" / "data" / "group_modelview_v2_manifest.csv"
SEEDS = (13, 21, 42)
MASKS = (202, 303, 404, 505, 606)
METHODS = (
    "cgr_token_entropy", "cgr_token_probed", "cgr_token_stored",
    "cgr_word_probed", "cgr_word_probed_joint", "cgr_word_stored",
)
BOOTSTRAP_SEED = 8675309
BOOTSTRAP_REPLICATES = 10000


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def cluster_samples(records, corpus_by_id, group_by_id, rng):
    strata = defaultdict(lambda: defaultdict(list))
    for record_id in records:
        corpus = corpus_by_id[record_id]
        group = group_by_id[record_id]
        strata[corpus][group].append(record_id)
    samples = []
    for corpus in sorted(strata):
        groups = strata[corpus]
        names = sorted(groups)
        chosen = rng.choice(len(names), size=len(names), replace=True)
        indices = []
        for index in chosen:
            indices.extend(groups[names[int(index)]])
        samples.append(indices)
    return samples


def percentile_bootstrap(record_values, corpus_by_id, group_by_id, seed, replicates=BOOTSTRAP_REPLICATES):
    denominator = {key: 1 for key in record_values}
    return grouped_ratio_bootstrap(record_values, denominator, corpus_by_id, group_by_id, seed, replicates)


def record_bootstrap(record_values, seed, replicates=BOOTSTRAP_REPLICATES):
    values = np.asarray([record_values[key] for key in sorted(record_values)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975], method="linear")
    return float(values.mean()), float(low), float(high)


def paired_cell_rows(files, expected_cells):
    per_cell = defaultdict(dict)
    seen = set()
    for cell, path in files:
        rows = read_csv(path)
        for row in rows:
            key = (cell, row["record_id"], row["method"])
            if key in seen:
                raise ValueError(f"duplicate record-method-cell key: {key}")
            seen.add(key)
            if int(row["training_seed"]) != int(cell[0]) or int(row["seed"]) != int(cell[1]):
                raise ValueError(f"seed/cell mismatch: {key}")
            if row["method"] in ("baseline", *METHODS):
                per_cell[(cell, row["record_id"])][row["method"]] = row
    observed = {cell for cell, _ in per_cell}
    if observed != set(expected_cells):
        raise ValueError(f"unexpected cells: {sorted(observed)}")
    return per_cell


def aggregate_grid(per_cell, expected_cells, manifest, metric, expected_records=1686):
    records = defaultdict(list)
    for cell in expected_cells:
        ids = {record_id for (this_cell, record_id) in per_cell if this_cell == cell}
        if len(ids) != expected_records:
            raise ValueError(f"cell {cell} has {len(ids)} records, expected {expected_records}")
        for record_id in ids:
            rows = per_cell[(cell, record_id)]
            if set(rows) != {"baseline", *METHODS}:
                raise ValueError(f"incomplete paired methods in {cell}, {record_id}")
            records[record_id].append(rows)
    if len(records) != expected_records or any(len(values) != len(expected_cells) for values in records.values()):
        raise ValueError("test record coverage differs across cells")
    paired = {}
    micro_numerator = {}
    micro_denominator = {}
    for method in METHODS:
        paired[method] = {}
        micro_numerator[method] = {}
        micro_denominator[method] = {}
        for record_id, cells in records.items():
            if metric == "macro":
                diffs = [float(rows[method]["macro_accuracy"]) - float(rows["baseline"]["macro_accuracy"]) for rows in cells]
                paired[method][record_id] = float(np.mean(diffs))
            else:
                numerator = 0
                denominator = 0
                for rows in cells:
                    method_row = rows[method]
                    baseline_row = rows["baseline"]
                    if int(method_row["scored_masked_characters"]) != int(baseline_row["scored_masked_characters"]):
                        raise ValueError(f"paired micro denominators differ: {record_id}")
                    numerator += int(method_row["correct_masked_characters"]) - int(baseline_row["correct_masked_characters"])
                    denominator += int(baseline_row["scored_masked_characters"])
                micro_numerator[method][record_id] = numerator
                micro_denominator[method][record_id] = denominator
    return records, paired, micro_numerator, micro_denominator


def weighted_cluster_interval(numerator, denominator, corpus_by_id, group_by_id, seed, replicates):
    return grouped_ratio_bootstrap(numerator, denominator, corpus_by_id, group_by_id, seed, replicates)


def grouped_ratio_bootstrap(numerator, denominator, corpus_by_id, group_by_id, seed, replicates):
    strata = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for record_id in sorted(numerator):
        values = strata[corpus_by_id[record_id]][group_by_id[record_id]]
        values[0] += numerator[record_id]
        values[1] += denominator[record_id]
    prepared = {}
    corpus_denominators = {}
    for corpus, groups in strata.items():
        names = sorted(groups)
        prepared[corpus] = (
            np.asarray([groups[name][0] for name in names], dtype=np.float64),
            np.asarray([groups[name][1] for name in names], dtype=np.float64),
        )
        corpus_denominators[corpus] = float(prepared[corpus][1].sum())
    total_reference_denominator = sum(corpus_denominators.values())
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    batch_size = 500
    for start in range(0, replicates, batch_size):
        count = min(batch_size, replicates - start)
        combined = np.zeros(count, dtype=np.float64)
        for corpus, (group_num, group_den) in prepared.items():
            chosen = rng.integers(0, len(group_num), size=(count, len(group_num)))
            numerator_draw = group_num[chosen].sum(axis=1)
            denominator_draw = group_den[chosen].sum(axis=1)
            combined += (numerator_draw / denominator_draw) * (corpus_denominators[corpus] / total_reference_denominator)
        draws[start:start + count] = combined
    observed = sum(numerator[key] for key in sorted(numerator)) / sum(denominator[key] for key in sorted(denominator))
    low, high = np.quantile(draws, [0.025, 0.975], method="linear")
    return float(observed), float(low), float(high)


def weighted_record_interval(numerator, denominator, seed, replicates):
    ids = sorted(numerator)
    nums = np.asarray([numerator[key] for key in ids], dtype=np.float64)
    dens = np.asarray([denominator[key] for key in ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for draw in range(replicates):
        indices = rng.integers(0, len(ids), size=len(ids))
        draws[draw] = nums[indices].sum() / dens[indices].sum()
    low, high = np.quantile(draws, [0.025, 0.975], method="linear")
    return float(nums.sum() / dens.sum()), float(low), float(high)


def main():
    manifest_rows = read_csv(MANIFEST)
    manifest = {}
    for row in manifest_rows:
        key = row["row_id"]
        if key in manifest:
            raise ValueError(f"duplicate manifest ID {key}")
        if row["split"] == "test":
            manifest[key] = row
    corpus_by_id = {key: row["source_corpus"] for key, row in manifest.items()}
    group_by_id = {key: row["source_group_id"] for key, row in manifest.items()}
    group_corpora = defaultdict(set)
    group_splits = defaultdict(set)
    for row in manifest_rows:
        group_corpora[row["source_group_id"]].add(row["source_corpus"])
        group_splits[(row["source_corpus"], row["source_group_id"])].add(row["split"])
    if any(len(value) != 1 for value in group_corpora.values()):
        raise ValueError("raw source_group_id is reused across datasets")
    if any(len(value) != 1 for value in group_splits.values()):
        raise ValueError("source group crosses train/dev/test")
    if len(manifest) != 1686:
        raise ValueError(f"test manifest has {len(manifest)} records")
    v3_cells = [(seed, mask) for seed in SEEDS for mask in MASKS]
    v3_files = [((seed, mask), OUTPUTS / "v3_mask_robustness" / "results" / f"train{seed}_mask{mask}_test" / "item_results.csv") for seed, mask in v3_cells]
    v3 = paired_cell_rows(v3_files, v3_cells)
    v2_cells = [(seed, 101) for seed in SEEDS]
    v2_files = [((seed, 101), OUTPUTS / "v2" / "test_results" / f"seed{seed}_item_results.csv") for seed in SEEDS]
    v2 = paired_cell_rows(v2_files, v2_cells)
    for label, table, cells in (("v2", v2, v2_cells), ("v3", v3, v3_cells)):
        found = {record_id for cell, record_id in table}
        missing = set(manifest) - found
        unmatched = found - set(manifest)
        if missing or unmatched:
            raise ValueError(f"{label} IDs missing={len(missing)} unmatched={len(unmatched)}")
        for (cell, record_id), methods in table.items():
            for row in methods.values():
                if row["record_id"] != record_id or row["source_corpus"] != corpus_by_id[record_id]:
                    raise ValueError(f"result/manifest identity mismatch: {label} {cell} {record_id}")
    output_rows = []
    comparison_rows = []
    summaries = {}
    for label, table, cells in (("v2", v2, v2_cells), ("v3", v3, v3_cells)):
        for metric in ("macro", "micro"):
            records, paired, micro_num, micro_den = aggregate_grid(table, cells, manifest, metric)
            for method in METHODS:
                key_seed = BOOTSTRAP_SEED + (0 if label == "v2" else 1000) + (0 if metric == "macro" else 100)
                key_seed += METHODS.index(method)
                if metric == "macro":
                    record_interval = record_bootstrap(paired[method], key_seed)
                    cluster_interval = percentile_bootstrap(paired[method], corpus_by_id, group_by_id, key_seed, BOOTSTRAP_REPLICATES)
                else:
                    record_interval = weighted_record_interval(micro_num[method], micro_den[method], key_seed, BOOTSTRAP_REPLICATES)
                    cluster_interval = weighted_cluster_interval(micro_num[method], micro_den[method], corpus_by_id, group_by_id, key_seed, BOOTSTRAP_REPLICATES)
                row = {
                    "grid": label, "metric": metric, "method": method, "reference": "baseline",
                    "n_records": len(manifest), "n_source_groups": len(set(group_by_id.values())),
                    "cells_averaged_per_record": len(cells), "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "rng_seed": key_seed, "record_bootstrap_mean_difference": record_interval[0],
                    "record_bootstrap_95_low": record_interval[1], "record_bootstrap_95_high": record_interval[2],
                    "cluster_bootstrap_mean_difference": cluster_interval[0],
                    "cluster_bootstrap_95_low": cluster_interval[1], "cluster_bootstrap_95_high": cluster_interval[2],
                    "estimand": "mean record-level macro difference" if metric == "macro" else "pooled correct-character difference / baseline scored-character total",
                    "resampling": "source-dataset-stratified source-group bootstrap; all records in selected groups retained",
                }
                output_rows.append(row)
                if metric == "macro":
                    comparison_rows.append({
                        "grid": label, "method": method,
                        "existing_v3_record_bootstrap_95_low": "", "existing_v3_record_bootstrap_95_high": "",
                        "recomputed_record_bootstrap_95_low": record_interval[1], "recomputed_record_bootstrap_95_high": record_interval[2],
                        "source_group_cluster_95_low": cluster_interval[1], "source_group_cluster_95_high": cluster_interval[2],
                        "record_interval_width": record_interval[2] - record_interval[1],
                        "cluster_interval_width": cluster_interval[2] - cluster_interval[1],
                    })
    existing = {row["method"]: row for row in read_csv(OUTPUTS / "v3_mask_robustness" / "results" / "paired_difference_all_cells.csv") if row["grid"] == "all_cells" and row["metric"] == "per_record_macro_accuracy_averaged_over_repeated_cells"}
    for row in comparison_rows:
        if row["grid"] == "v3":
            saved = existing[row["method"]]
            computed = next(value for value in output_rows if value["grid"] == "v3" and value["metric"] == "macro" and value["method"] == row["method"])
            if abs(float(saved["mean_difference"]) - float(computed["cluster_bootstrap_mean_difference"])) > 2e-12:
                raise ValueError(f"paired mean differs from saved aggregate for {row['method']}")
            row["existing_v3_record_bootstrap_95_low"] = saved["bootstrap_95_low"]
            row["existing_v3_record_bootstrap_95_high"] = saved["bootstrap_95_high"]
    out = AUDIT / "source_group_bootstrap_results.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    comp = AUDIT / "record_vs_cluster_bootstrap.csv"
    with comp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)
    sizes = {}
    for corpus in sorted(set(corpus_by_id.values())):
        counter = Counter(group_by_id[key] for key in manifest if corpus_by_id[key] == corpus)
        sizes[corpus] = {"records": sum(counter.values()), "groups": len(counter), "group_size_distribution": dict(sorted(Counter(counter.values()).items()))}
    result = {
        "bootstrap_seed_base": BOOTSTRAP_SEED,
        "replicates": BOOTSTRAP_REPLICATES,
        "manifest_test_records": len(manifest),
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "datasets": sizes,
        "raw_group_ids_globally_unique_across_corpora": True,
        "source_groups_cross_splits": 0,
        "v2_cells": len(v2_cells),
        "v3_cells": len(v3_cells),
        "method": "stratified by source_corpus; sample source groups with replacement within each corpus at the observed group count; retain all records for every draw; average repeated-cell per-record paired differences before resampling; combine corpus-specific draw estimates with fixed observed corpus denominators (record counts for macro, baseline scored characters for micro)",
        "outputs": [str(out), str(comp)],
    }
    (AUDIT / "source_group_bootstrap_metadata.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np


METHOD = "char_5gram_bidir"


def read_rows(path):
    if str(path).endswith(".zst"):
        process = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
        try:
            return list(csv.DictReader(process.stdout))
        finally:
            process.stdout.close()
            if process.wait():
                raise RuntimeError(f"zstd failed: {path}")
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize_source_stratified(records):
    by_source = defaultdict(list)
    for row in records:
        by_source[row["source_corpus"]].append(row)
    source_macro = np.mean([np.mean([float(r["difference"]) for r in rows]) for rows in by_source.values()])
    micro = sum(float(r["baseline_correct"]) - float(r["bharatdlm_correct"]) for r in records) / sum(float(r["positions"]) for r in records)
    return float(source_macro), float(micro), by_source


def bootstrap(records, replicates, rng):
    point, micro, by_source = summarize_source_stratified(records)
    source_groups = {}
    group_sizes = {}
    for source, source_records in by_source.items():
        groups = defaultdict(list)
        for row in source_records:
            groups[row["cluster_id"]].append(row)
        source_groups[source] = []
        group_sizes[source] = sorted(len(rows) for rows in groups.values())
        for group, rows in groups.items():
            source_groups[source].append({
                "delta_sum": sum(float(r["difference"]) for r in rows),
                "records": len(rows),
                "position_delta": sum(float(r["baseline_correct"]) - float(r["bharatdlm_correct"]) for r in rows),
                "positions": sum(float(r["positions"]) for r in rows),
                "source_delta": sum(float(r["difference"]) for r in rows) / len(rows),
            })
    macro_draws = np.empty(replicates, dtype=float)
    micro_draws = np.empty(replicates, dtype=float)
    record_macro_draws = np.empty(replicates, dtype=float)
    record_micro_draws = np.empty(replicates, dtype=float)
    source_draws = {source: np.empty(replicates, dtype=float) for source in source_groups}
    records_by_source = {source: rows for source, rows in by_source.items()}
    for i in range(replicates):
        record_deltas = []
        pos_delta = 0
        pos_count = 0
        record_deltas_iid = []
        record_pos_delta = 0
        record_pos_count = 0
        for source, clusters in source_groups.items():
            selected = rng.integers(0, len(clusters), size=len(clusters))
            sample = [clusters[j] for j in selected]
            rec_n = sum(g["records"] for g in sample)
            delta = sum(g["delta_sum"] for g in sample) / rec_n
            source_draws[source][i] = delta
            record_deltas.append(delta)
            pos_delta += sum(g["position_delta"] for g in sample)
            pos_count += sum(g["positions"] for g in sample)
            source_record_rows = records_by_source[source]
            record_sample = [source_record_rows[j] for j in rng.integers(0, len(source_record_rows), size=len(source_record_rows))]
            record_deltas_iid.append(float(np.mean([float(r["difference"]) for r in record_sample])))
            record_pos_delta += sum(float(r["baseline_correct"]) - float(r["bharatdlm_correct"]) for r in record_sample)
            record_pos_count += sum(float(r["positions"]) for r in record_sample)
        macro_draws[i] = float(np.mean(record_deltas))
        micro_draws[i] = pos_delta / pos_count
        record_macro_draws[i] = float(np.mean(record_deltas_iid))
        record_micro_draws[i] = record_pos_delta / record_pos_count
    sd = float(np.std([float(r["difference"]) for r in records], ddof=1))
    record_mean = float(np.mean([float(r["difference"]) for r in records]))
    return {"records": len(records), "clusters": sum(len(x) for x in source_groups.values()),
            "mean_record_source_macro_difference": point,
            "mean_record_paired_difference": record_mean,
            "record_source_macro_ci_low": float(np.quantile(macro_draws, .025)),
            "record_source_macro_ci_high": float(np.quantile(macro_draws, .975)),
            "record_bootstrap_macro_ci_low": float(np.quantile(record_macro_draws, .025)),
            "record_bootstrap_macro_ci_high": float(np.quantile(record_macro_draws, .975)),
            "pooled_micro_difference": micro,
            "pooled_micro_cluster_ci_low": float(np.quantile(micro_draws, .025)),
            "pooled_micro_cluster_ci_high": float(np.quantile(micro_draws, .975)),
            "pooled_micro_record_bootstrap_ci_low": float(np.quantile(record_micro_draws, .025)),
            "pooled_micro_record_bootstrap_ci_high": float(np.quantile(record_micro_draws, .975)),
            "paired_record_standard_deviation": sd,
            "cohen_dz_record_difference": record_mean / sd if sd else float("nan"),
            "source_differences": {s: {"estimate": float(np.mean([float(r["difference"]) for r in rs])),
                  "ci_low": float(np.quantile(source_draws[s], .025)), "ci_high": float(np.quantile(source_draws[s], .975)),
                  "clusters": len(source_groups[s]), "cluster_sizes": group_sizes[s]} for s, rs in by_source.items()}}


def run(manifest_path, record_path, output_dir, replicates=10000, seed=20301230):
    manifest = {}
    group_splits = defaultdict(set)
    for row in read_rows(manifest_path):
        cluster = (row["source_corpus"], row["source_group_id"])
        group_splits[cluster].add(row["split"])
        if row["split"] == "test":
            manifest[row["row_id"]] = row
    split_cross = [cluster for cluster, splits in group_splits.items() if len(splits) > 1]
    if split_cross:
        raise ValueError(f"source groups cross splits: {len(split_cross)}")
    raw = [r for r in read_rows(record_path) if r["model"] == METHOD]
    keys = [(int(r["training_seed"]), int(r["mask_seed"]), r["record_id"]) for r in raw]
    if len(keys) != 15 * len(manifest) or len(set(keys)) != len(keys):
        raise ValueError(f"expected 15 unique paired cells for each test record; rows={len(keys)} unique={len(set(keys))}")
    for row in raw:
        if row["record_id"] not in manifest:
            raise ValueError(f"unmatched result ID: {row['record_id']}")
        meta = manifest[row["record_id"]]
        if row["source_corpus"] != meta["source_corpus"] or row["source_group_id"] != meta["source_group_id"]:
            raise ValueError(f"result cluster metadata mismatch: {row['record_id']}")
        row["cluster_id"] = f"{meta['source_corpus']}::{meta['source_group_id']}"
    seed_records = {}
    for train_seed in (13, 21, 42):
        selected = [r for r in raw if int(r["training_seed"]) == train_seed]
        by_record = defaultdict(list)
        for r in selected:
            by_record[r["record_id"]].append(r)
        means = []
        for rows in by_record.values():
            first = rows[0].copy()
            first["difference"] = np.mean([float(r["difference"]) for r in rows])
            first["baseline_accuracy"] = np.mean([float(r["baseline_accuracy"]) for r in rows])
            first["bharatdlm_accuracy"] = np.mean([float(r["bharatdlm_accuracy"]) for r in rows])
            first["positions"] = sum(int(r["positions"]) for r in rows)
            first["baseline_correct"] = sum(int(r["baseline_correct"]) for r in rows)
            first["bharatdlm_correct"] = sum(int(r["bharatdlm_correct"]) for r in rows)
            means.append(first)
        seed_records[train_seed] = means
    overall = defaultdict(list)
    for row in raw:
        overall[(row["record_id"], row["source_corpus"], row["source_group_id"])].append(row)
    overall_records = []
    for (rid, source, group), rows in overall.items():
        overall_records.append({"record_id": rid, "source_corpus": source,
            "cluster_id": f"{source}::{group}", "difference": float(np.mean([float(r["difference"]) for r in rows])),
            "baseline_correct": sum(int(r["baseline_correct"]) for r in rows),
            "bharatdlm_correct": sum(int(r["bharatdlm_correct"]) for r in rows),
            "positions": sum(int(r["positions"]) for r in rows)})
    jobs = []
    for train_seed in (13, 21, 42):
        for mask_seed in (202, 303, 404, 505, 606):
            jobs.append((f"train{train_seed}_mask{mask_seed}", [r for r in raw if int(r["training_seed"]) == train_seed and int(r["mask_seed"]) == mask_seed]))
        jobs.append((f"train{train_seed}_masks_mean", seed_records[train_seed]))
    jobs.append(("all_training_and_mask_seeds_mean_within_record", overall_records))
    rng = np.random.default_rng(seed)
    rows_out = []
    detail = {}
    for name, rows in jobs:
        result = bootstrap(rows, replicates, rng)
        detail[name] = result
        rows_out.append({"analysis": name, "replicates": replicates, "rng_seed": seed,
                         **{k: v for k, v in result.items() if k != "source_differences"}})
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows_out[0])
    with (out / "cluster_bootstrap_5gram_vs_bharatdlm.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)
    (out / "cluster_bootstrap_details.json").write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
    print(f"analyses={len(jobs)} replicates_each={replicates} rng_seed={seed} split_crossing_clusters={len(split_cross)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--record-metrics", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20301230)
    args = parser.parse_args()
    run(args.manifest, args.record_metrics, args.output_dir, args.replicates, args.seed)


if __name__ == "__main__":
    main()

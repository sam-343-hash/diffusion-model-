import csv
import hashlib
import json
import math
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "group_modelview_v2_manifest.csv"
RESULTS = ROOT / "test_results"
SEEDS = (13, 21, 42)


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


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    manifest = read_csv(MANIFEST)
    split_counts = defaultdict(int)
    source_split = defaultdict(int)
    group_splits = defaultdict(set)
    full_text = defaultdict(set)
    model_views = defaultdict(set)
    for row in manifest:
        split_counts[row["split"]] += 1
        source_split[(row["source_corpus"], row["split"])] += 1
        group_splits[(row["source_corpus"], row["source_group_id"])].add(row["split"])
        text = unicodedata.normalize("NFC", row["text"])
        full_text[text].add(row["split"])
        model_views[text[:64]].add(row["split"])
    assert all(len(v) == 1 for v in group_splits.values())
    assert all(len(v) == 1 for v in full_text.values())
    assert all(len(v) == 1 for v in model_views.values())
    source_names = sorted({row["source_corpus"] for row in manifest})
    assert all(source_split[(source, split)] > 0 for source in source_names for split in ("train", "dev", "test"))
    group_counts = defaultdict(int)
    for (source, group), splits in group_splits.items():
        group_counts[(source, next(iter(splits)))] += 1
    with (ROOT / "data" / "corrected_split_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_corpus", "split", "records", "parent_groups"])
        writer.writeheader()
        for source in source_names:
            for split in ("train", "dev", "test"):
                writer.writerow({"source_corpus": source, "split": split, "records": source_split[(source, split)], "parent_groups": group_counts[(source, split)]})
    mask_sets = []
    test_ids = []
    for seed in SEEDS:
        masks = read_csv(RESULTS / f"seed{seed}_mask_manifest.csv")
        mask_sets.append([(r["mask_seed"], r["item_index"], r["record_id"], r["masked_positions"]) for r in masks])
        test_ids.append([(r["item_index"], r["record_id"], r["source_corpus"]) for r in masks])
        assert len(masks) == 1686
        item_rows = read_csv(RESULTS / f"seed{seed}_item_results.csv")
        matching = read_csv(RESULTS / f"seed{seed}_compute_matching.csv")
        assert len(item_rows) == 1686 * 19
        assert all(r["hook_verified"] == "True" for r in item_rows)
        forward = [r for r in matching if r["family"] == "forward_call_control"]
        assert len(forward) == 1686 * 6
        assert all(float(r["call_mismatch"]) == 0 for r in forward)
    assert mask_sets[0] == mask_sets[1] == mask_sets[2]
    assert test_ids[0] == test_ids[1] == test_ids[2]
    methods = [r["method"] for r in read_csv(RESULTS / "seed13_summary.csv") if r["script"] == "all"]
    per_seed_rows = []
    aggregate = []
    source_aggregate = []
    for method in methods:
        macro_values, micro_values = [], []
        for seed in SEEDS:
            summary = read_csv(RESULTS / f"seed{seed}_summary.csv")
            row = next(r for r in summary if r["script"] == "all" and r["method"] == method)
            macro, micro = float(row["macro_accuracy"]), float(row["micro_accuracy"])
            macro_values.append(macro)
            micro_values.append(micro)
            per_seed_rows.append({"training_seed": seed, "method": method, "macro_accuracy": macro, "micro_accuracy": micro, "network_calls_per_item": row["network_calls"], "sequence_evaluations_per_item": row["sequence_evaluations"], "idle_evaluations_per_item": row["idle_evaluations"], "wall_seconds_per_item": row["seconds"]})
        aggregate.append({"method": method, "mean_macro_accuracy": statistics.mean(macro_values), "sd_training_seed_macro_accuracy": sd(macro_values), "mean_micro_accuracy": statistics.mean(micro_values), "sd_training_seed_micro_accuracy": sd(micro_values)})
    write_csv(RESULTS / "test_seed_level_metrics.csv", per_seed_rows)
    write_csv(RESULTS / "test_seed_aggregate.csv", aggregate)
    for source in source_names:
        for method in methods:
            vals = []
            for seed in SEEDS:
                rows = read_csv(RESULTS / f"seed{seed}_source_summary.csv")
                row = next(r for r in rows if r["source_corpus"] == source and r["method"] == method)
                vals.append(float(row["macro_accuracy"]))
            source_aggregate.append({"source_corpus": source, "method": method, "mean_macro_accuracy": statistics.mean(vals), "sd_training_seed_macro_accuracy": sd(vals)})
    write_csv(RESULTS / "test_source_aggregate.csv", source_aggregate)
    old_methods = {}
    old_root = ROOT.parent / "test_results"
    for method in methods:
        old_method = method.replace("forward_call_matched__", "compute_matched__", 1) if method.startswith("forward_call_matched__") else method
        old_values = []
        for seed in SEEDS:
            old_path = old_root / f"test_seed{seed}_summary.csv"
            if not old_path.exists():
                continue
            old_rows = read_csv(old_path)
            found = next((r for r in old_rows if r["script"] == "all" and r["method"] == old_method), None)
            if found:
                old_values.append(float(found["final_accuracy"]))
        old_methods[method] = statistics.mean(old_values) if old_values else None
    comparison = []
    for row in aggregate:
        comparison.append({"method": row["method"], "previous_sentence_split_mean_macro_accuracy": old_methods[row["method"]], "corrected_group_split_mean_macro_accuracy": row["mean_macro_accuracy"], "corrected_training_seed_sd_macro_accuracy": row["sd_training_seed_macro_accuracy"], "corrected_mean_micro_accuracy": row["mean_micro_accuracy"], "comparison_note": "Separate split protocols; comparison is descriptive and not a pooled estimate"})
    write_csv(RESULTS / "previous_vs_corrected_split.csv", comparison)
    import torch
    checkpoint_bindings = {}
    for seed in SEEDS:
        state = torch.load(ROOT / "models" / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        assert state["manifest_sha256"] == file_hash(MANIFEST)
        assert state["split_counts"] == {"train": 30338, "dev": 1686, "test": 1686}
        checkpoint_bindings[str(seed)] = {"manifest_sha256": state["manifest_sha256"], "split_counts": state["split_counts"], "split_digests": state["split_digests"], "source_group_digests": state["source_group_digests"], "preprocessing_settings": state["preprocessing_settings"], "vocabulary_sha256": state["vocabulary_sha256"], "best_dev_step": state["best_dev_step"]}
    (ROOT / "reports" / "checkpoint_bindings.json").write_text(json.dumps(checkpoint_bindings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    audit = {"manifest_sha256": file_hash(MANIFEST), "manifest_rows": len(manifest), "split_record_counts": dict(split_counts), "full_text_unique_count": len(full_text), "effective_model_view_unique_count": len(model_views), "source_group_count": len(group_splits), "source_group_cross_split_count": sum(len(v) > 1 for v in group_splits.values()), "full_text_cross_split_count": sum(len(v) > 1 for v in full_text.values()), "model_view_cross_split_count": sum(len(v) > 1 for v in model_views.values()), "test_records_per_seed": 1686, "item_method_rows_per_seed": 32034, "position_rows_per_seed": 898852, "shared_test_masks_across_seeds": True, "all_hook_checks_verified": True, "forward_call_mismatch_rows": 0, "forward_call_control_rows_per_seed": 10116, "test_mask_seed": 101, "checkpoint_bindings": checkpoint_bindings}
    (ROOT / "reports" / "FINAL_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "checkpoint_bindings"}, indent=2))


if __name__ == "__main__":
    main()

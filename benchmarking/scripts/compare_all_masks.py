import argparse
import csv
import subprocess
from collections import defaultdict
from pathlib import Path


METHODS = ("always_space", "majority_character", "char_1gram", "char_2gram", "char_3gram",
           "char_5gram", "char_2gram_bidir", "char_3gram_bidir", "char_5gram_bidir")


def paired_record_difference(baseline_correct, model_correct, positions):
    if positions <= 0 or not 0 <= baseline_correct <= positions or not 0 <= model_correct <= positions:
        raise ValueError("correct counts must be within a positive position count")
    return (baseline_correct - model_correct) / positions


def zstd_rows(path):
    process = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    try:
        yield from csv.DictReader(process.stdout)
    finally:
        process.stdout.close()
        if process.wait():
            raise RuntimeError(f"zstd failed: {path}")


def read_manifest(path):
    path = Path(path)
    if str(path).endswith(".zst"):
        return {row["row_id"]: row for row in zstd_rows(path) if row["split"] == "test"}
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["row_id"]: row for row in csv.DictReader(stream) if row["split"] == "test"}


def source_summary(rows, model, train_seed, mask_seed):
    out = []
    for source in sorted({row["source_corpus"] for row in rows.values()}):
        selected = [row for row in rows.values() if row["source_corpus"] == source]
        n = sum(row["positions"] for row in selected)
        base_correct = sum(row["baseline_correct"] for row in selected)
        model_correct = sum(row["bharatdlm_correct"] for row in selected)
        out.append({"training_seed": train_seed, "mask_seed": mask_seed, "model": model, "source_corpus": source,
            "records": len(selected), "positions": n, "baseline_correct": base_correct,
            "baseline_micro_accuracy": base_correct / n, "baseline_record_macro_accuracy": sum(row["baseline_accuracy"] for row in selected) / len(selected),
            "bharatdlm_correct": model_correct, "bharatdlm_micro_accuracy": model_correct / n,
            "bharatdlm_record_macro_accuracy": sum(row["bharatdlm_accuracy"] for row in selected) / len(selected),
            "paired_record_macro_difference": sum(row["difference"] for row in selected) / len(selected),
            "baseline_only_exact_records": sum(row["baseline_exact"] and not row["bharatdlm_exact"] for row in selected),
            "bharatdlm_only_exact_records": sum(row["bharatdlm_exact"] and not row["baseline_exact"] for row in selected)})
    return out


def aggregate(manifest_path, saved_root, baseline_root, output_dir):
    manifest = read_manifest(manifest_path)
    seeds, masks = (13, 21, 42), (202, 303, 404, 505, 606)
    source_rows, cell_rows, record_rows = [], [], []
    for mask in masks:
        baseline_dir = Path(baseline_root) / ("char-ngram-mask202-tuned-6f039d8" if mask == 202 else f"char-ngram-mask{mask}-tuned-1bb37e9")
        if mask == 303:
            retry = Path(baseline_root) / "char-ngram-mask303-rerun-1bb37e9"
            if (retry / "metrics_predictions.csv").exists():
                baseline_dir = retry
        predictions = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        baseline_items = defaultdict(lambda: {"source_corpus": "", "source_group_id": "", "script": "", "positions": 0, "correct": 0})
        for row in csv.DictReader((baseline_dir / "metrics_predictions.csv").open(newline="", encoding="utf-8")):
            method, rid, pos = row["model"], row["record_id"], int(row["position"])
            rec = manifest[rid]
            if row["target"] != rec["text"][:64][pos]:
                raise ValueError(f"target mismatch {mask=} {method=} {rid=} {pos=}")
            predictions[method][(rid, pos)] = [int(row["correct"]), 1]
            item = baseline_items[(method, rid)]
            item["source_corpus"] = rec["source_corpus"]
            item["source_group_id"] = rec["source_group_id"]
            item["script"] = rec["script"]
            item["positions"] += 1
            item["correct"] += int(row["correct"])
        all_keys = set(next(iter(predictions.values())))
        positions_by_record = defaultdict(list)
        for rid, pos in all_keys:
            positions_by_record[rid].append(pos)
        record_ids = set(positions_by_record)
        for train_seed in seeds:
            result_path = Path(saved_root) / f"train{train_seed}_mask{mask}_test/position_results.csv.zst"
            saved = defaultdict(lambda: defaultdict(lambda: [0, 0]))
            for row in zstd_rows(result_path):
                if row["method"] != "baseline":
                    continue
                rid, pos = row["record_id"], int(row["position"])
                saved[rid][pos] = int(row["first_correct"])
            saved_keys = {(rid, pos) for rid, values in saved.items() for pos in values}
            if not saved or saved_keys != all_keys:
                raise ValueError(f"position mismatch {train_seed=} {mask=}")
            for method in METHODS:
                if set(predictions[method]) != all_keys:
                    raise ValueError(f"baseline key mismatch {method=} {mask=}")
            for method in METHODS:
                records = {}
                for rid in record_ids:
                    positions = positions_by_record[rid]
                    bcorrect = sum(predictions[method][(rid, pos)][0] for pos in positions)
                    mcorrect = sum(saved[rid][pos] for pos in positions)
                    n = len(positions)
                    meta = manifest[rid]
                    row = {"training_seed": train_seed, "mask_seed": mask, "model": method,
                           "record_id": rid, "source_corpus": meta["source_corpus"],
                           "source_group_id": meta["source_group_id"], "script": meta["script"],
                           "positions": n, "baseline_correct": bcorrect, "bharatdlm_correct": mcorrect,
                           "baseline_accuracy": bcorrect / n, "bharatdlm_accuracy": mcorrect / n,
                           "difference": paired_record_difference(bcorrect, mcorrect, n),
                           "baseline_exact": bcorrect == n, "bharatdlm_exact": mcorrect == n}
                    records[rid] = row
                    record_rows.append(row)
                n = sum(r["positions"] for r in records.values())
                bc = sum(r["baseline_correct"] for r in records.values())
                mc = sum(r["bharatdlm_correct"] for r in records.values())
                by_source = defaultdict(list)
                for row in records.values():
                    by_source[row["source_corpus"]].append(row)
                cell_rows.append({"training_seed": train_seed, "mask_seed": mask, "model": method,
                    "records": len(records), "positions": n, "baseline_correct": bc,
                    "baseline_micro_accuracy": bc / n, "baseline_record_macro_accuracy": sum(r["baseline_accuracy"] for r in records.values()) / len(records),
                    "baseline_source_macro_accuracy": sum(sum(r["baseline_accuracy"] for r in rs) / len(rs) for rs in by_source.values()) / len(by_source),
                    "bharatdlm_correct": mc, "bharatdlm_micro_accuracy": mc / n,
                    "bharatdlm_record_macro_accuracy": sum(r["bharatdlm_accuracy"] for r in records.values()) / len(records),
                    "bharatdlm_source_macro_accuracy": sum(sum(r["bharatdlm_accuracy"] for r in rs) / len(rs) for rs in by_source.values()) / len(by_source),
                    "paired_record_macro_difference": sum(r["difference"] for r in records.values()) / len(records),
                    "paired_micro_difference": (bc - mc) / n,
                    "baseline_exact_records": sum(r["baseline_exact"] for r in records.values()),
                    "bharatdlm_exact_records": sum(r["bharatdlm_exact"] for r in records.values()),
                    "baseline_only_exact_records": sum(r["baseline_exact"] and not r["bharatdlm_exact"] for r in records.values()),
                    "bharatdlm_only_exact_records": sum(r["bharatdlm_exact"] and not r["baseline_exact"] for r in records.values())})
                source_rows.extend(source_summary(records, method, train_seed, mask))
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("all_cell_metrics.csv", cell_rows), ("source_metrics_by_cell.csv", source_rows), ("record_level_paired_metrics.csv", record_rows)):
        with (outdir / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"cells={len(cell_rows)} methods={len(METHODS)} records_per_cell=1686 record_rows={len(record_rows)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--saved-root", required=True)
    p.add_argument("--baseline-root", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    aggregate(a.manifest, a.saved_root, a.baseline_root, a.output_dir)


if __name__ == "__main__":
    main()

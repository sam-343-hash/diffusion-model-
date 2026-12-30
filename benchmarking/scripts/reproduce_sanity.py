import argparse
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def zstd_rows(path):
    proc = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    try:
        yield from csv.DictReader(proc.stdout)
    finally:
        proc.stdout.close()
        if proc.wait():
            raise RuntimeError(f"failed to read {path}")


def run(manifest, results, output):
    digest = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    records = {}
    with open(manifest, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                records[row["row_id"]] = row
    summaries = []
    paired_path = Path(output).with_name("v2_sanity_paired_positions.csv")
    with paired_path.open("w", newline="", encoding="utf-8") as paired_stream:
        paired_writer = csv.DictWriter(paired_stream, fieldnames=["training_seed", "record_id", "source_corpus", "position", "target", "always_space_correct", "bharatdlm_first_correct"])
        paired_writer.writeheader()
        for seed in (13, 21, 42):
            base = Path(results) / "test_results"
            masks = {}
            for row in zstd_rows(base / f"seed{seed}_mask_manifest.csv.zst"):
                masks[row["record_id"]] = {int(x) for x in row["masked_positions"].split(",") if x}
            observed = set()
            model_counts = defaultdict(lambda: [0, 0])
            space_counts = defaultdict(lambda: [0, 0])
            record_counts = defaultdict(lambda: [0, 0])
            record_ids = set()
            for row in zstd_rows(base / f"seed{seed}_position_results.csv.zst"):
                if row["method"] != "baseline":
                    continue
                rid, pos = row["record_id"], int(row["position"])
                if pos not in masks.get(rid, set()):
                    raise ValueError(f"result is not a masked target: seed={seed} id={rid} pos={pos}")
                record = records[rid]
                target = record["text"][:64][pos]
                sc = space_counts[record["source_corpus"]]
                sc[1] += 1
                sc[0] += target == " "
                sr = record_counts[("always_space", rid)]
                sr[1] += 1
                sr[0] += target == " "
                mc = model_counts[record["source_corpus"]]
                mc[1] += 1
                mc[0] += int(row["first_correct"])
                mr = record_counts[("bharatdlm_baseline", rid)]
                mr[1] += 1
                mr[0] += int(row["first_correct"])
                paired_writer.writerow({"training_seed": seed, "record_id": rid, "source_corpus": record["source_corpus"], "position": pos, "target": target, "always_space_correct": int(target == " "), "bharatdlm_first_correct": int(row["first_correct"])})
                observed.add((rid, pos))
                record_ids.add(rid)
            expected = {(rid, pos) for rid, positions in masks.items() for pos in positions}
            if observed != expected:
                raise ValueError(f"mask/result mismatch seed={seed} observed={len(observed)} expected={len(expected)}")
            for model, counts in (("always_space", space_counts), ("bharatdlm_baseline", model_counts)):
                correct = sum(v[0] for v in counts.values())
                n = sum(v[1] for v in counts.values())
                macro = sum(v[0] / v[1] for v in counts.values()) / len(counts)
                record_macro = sum(v[0] / v[1] for (name, _), v in record_counts.items() if name == model) / len(record_ids)
                summaries.append({"training_seed": seed, "model": model, "correct": correct, "positions": n, "records": len(record_ids), "micro_accuracy": correct / n, "record_macro_accuracy": record_macro, "source_macro_accuracy": macro, "manifest_sha256": digest})
                for source, (c, den) in sorted(counts.items()):
                    summaries.append({"training_seed": seed, "model": model, "source_corpus": source, "correct": c, "positions": den, "records": "", "micro_accuracy": c / den, "source_macro_accuracy": macro, "manifest_sha256": digest})
    with open(output, "w", newline="", encoding="utf-8") as stream:
        fields = ["training_seed", "model", "source_corpus", "correct", "positions", "records", "micro_accuracy", "record_macro_accuracy", "source_macro_accuracy", "manifest_sha256"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"manifest_sha256={digest} test_records={len(records)} paired_file={paired_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.manifest, a.results, a.output)


if __name__ == "__main__":
    main()

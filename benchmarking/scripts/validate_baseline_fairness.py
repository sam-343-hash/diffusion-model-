import argparse
import csv
import hashlib
import json
import subprocess
import unicodedata
from pathlib import Path


def compressed_rows(path):
    proc = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    try:
        yield from csv.DictReader(proc.stdout)
    finally:
        proc.stdout.close()
        if proc.wait():
            raise RuntimeError(f"zstd failed: {path}")


def manifest_rows(path):
    if str(path).endswith(".zst"):
        yield from compressed_rows(path)
    else:
        with open(path, newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)


def manifest_content_sha256(path):
    if not str(path).endswith(".zst"):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    process = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE)
    digest = hashlib.sha256()
    for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
        digest.update(chunk)
    process.stdout.close()
    if process.wait():
        raise RuntimeError(f"zstd failed: {path}")
    return digest.hexdigest()


def validate(manifest_path, saved_root, baseline_root, seeds, masks):
    manifest = {}
    manifest_artifact_sha = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    manifest_content_sha = manifest_content_sha256(manifest_path)
    for row in manifest_rows(manifest_path):
        if row["split"] == "test":
            normalized = unicodedata.normalize("NFC", row["text"])
            if normalized != row["text"]:
                raise AssertionError(f"manifest text is not NFC: {row['row_id']}")
            manifest[row["row_id"]] = row
    expected_records = set(manifest)
    cell_report = []
    for mask_seed in masks:
        source_dir = Path(baseline_root) / f"char-ngram-mask{mask_seed}-tuned-1bb37e9"
        if mask_seed == 202:
            source_dir = Path(baseline_root) / "char-ngram-mask202-tuned-6f039d8"
        if mask_seed == 303 and (Path(baseline_root) / "char-ngram-mask303-rerun-1bb37e9/metrics_predictions.csv").exists():
            source_dir = Path(baseline_root) / "char-ngram-mask303-rerun-1bb37e9"
        pred_path = source_dir / "metrics_predictions.csv"
        mask_path = Path(saved_root) / f"train13_mask{mask_seed}_test/mask_manifest.csv.zst"
        expected = set()
        expected_per_record = {}
        for row in compressed_rows(mask_path):
            rid = row["record_id"]
            if rid not in expected_records:
                raise AssertionError(f"mask id outside test split: {rid}")
            positions = {int(x) for x in row["masked_positions"].split(",") if x}
            expected_per_record[rid] = positions
            expected.update((rid, pos) for pos in positions)
        seen = set()
        model_keys = {}
        with pred_path.open(newline="", encoding="utf-8") as pred_stream:
            for row in csv.DictReader(pred_stream):
                model = row["model"]
                rid = row["record_id"]
                pos = int(row["position"])
                key = (rid, pos)
                if key not in expected:
                    raise AssertionError(f"prediction key is not a target: {mask_seed} {model} {key}")
                unique = (model, rid, pos)
                if unique in seen:
                    raise AssertionError(f"duplicate prediction: {mask_seed} {unique}")
                seen.add(unique)
                record = manifest[rid]
                text = record["text"][:64]
                if row["target"] != text[pos]:
                    raise AssertionError(f"target mismatch: {mask_seed} {model} {key}")
                if row["source_corpus"] != record["source_corpus"] or row["script"] != record["script"]:
                    raise AssertionError(f"metadata mismatch: {mask_seed} {model} {key}")
                model_keys.setdefault(model, set()).add(key)
        for model, keys in model_keys.items():
            if keys != expected:
                raise AssertionError(f"position mismatch {mask_seed} {model}: {len(keys)} vs {len(expected)}")
        if set(model_keys) != {"always_space", "majority_character", "char_1gram", "char_2gram", "char_3gram", "char_5gram", "char_2gram_bidir", "char_3gram_bidir", "char_5gram_bidir"}:
            raise AssertionError(f"method list mismatch at mask {mask_seed}: {set(model_keys)}")
        for train_seed in seeds:
            position_path = Path(saved_root) / f"train{train_seed}_mask{mask_seed}_test/position_results.csv.zst"
            baseline_keys = set()
            baseline_count = 0
            for row in compressed_rows(position_path):
                if row["method"] == "baseline":
                    baseline_count += 1
                    baseline_keys.add((row["record_id"], int(row["position"])))
            if baseline_keys != expected or baseline_count != len(baseline_keys):
                raise AssertionError(f"BharatDLM position mismatch seed={train_seed} mask={mask_seed}: {len(baseline_keys)} vs {len(expected)}")
        cell_report.append({"mask_seed": mask_seed, "records": len(expected_per_record),
                            "masked_positions": len(expected), "methods": len(model_keys),
                            "matched_training_seeds": list(seeds),
                            "model_view": "NFC(text)[:64] Unicode codepoints",
                            "ngram_5gram_visible_context": "up to four visible codepoints on each side",
                            "bharatdlm_view_context": "bidirectional attention over the 64-position view"})
    return {"manifest_content_sha256": manifest_content_sha,
            "manifest_artifact_sha256": manifest_artifact_sha, "test_records": len(manifest),
            "alpha": 0.01, "alpha_selection": "development split only",
            "leakage_controls": ["count fitting reads train rows only", "all masked positions are replaced before model.predict", "model.predict receives only corrupted view and position", "test targets are read by evaluator after predictions for scoring"],
            "cells": cell_report}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--saved-root", required=True)
    p.add_argument("--baseline-root", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    report = validate(a.manifest, a.saved_root, a.baseline_root, [13, 21, 42], [202, 303, 404, 505, 606])
    Path(a.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"masks": len(report["cells"]), "records_per_mask": report["test_records"],
                      "positions": {r["mask_seed"]: r["masked_positions"] for r in report["cells"]}}))


if __name__ == "__main__":
    main()

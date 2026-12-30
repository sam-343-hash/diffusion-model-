import argparse
import csv
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


METHODS = ("always_space", "majority_character", "char_1gram", "char_2gram", "char_3gram",
           "char_5gram", "char_2gram_bidir", "char_3gram_bidir", "char_5gram_bidir")


def zstd_rows(path):
    process = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    try:
        yield from csv.DictReader(process.stdout)
    finally:
        process.stdout.close()
        if process.wait():
            raise RuntimeError(f"zstd failed: {path}")


def rows(path):
    path = Path(path)
    if str(path).endswith(".zst"):
        yield from zstd_rows(path)
    else:
        with path.open(newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)


def frequency_bucket(count):
    if count == 0:
        return "unseen"
    if count == 1:
        return "1"
    if count <= 5:
        return "2-5"
    if count <= 20:
        return "6-20"
    if count <= 100:
        return "21-100"
    return ">100"


def word_boundary(text, pos):
    char = text[pos]
    if char.isspace():
        return "whitespace"
    left_space = pos == 0 or text[pos - 1].isspace()
    right_space = pos + 1 == len(text) or text[pos + 1].isspace()
    if left_space and right_space:
        return "single_character_word"
    if left_space:
        return "word_initial"
    if right_space:
        return "word_final"
    return "word_internal"


def adjacent_visible(masked, pos, direction, text_length, radius=4):
    count = 0
    for offset in range(1, radius + 1):
        index = pos - offset if direction == "left" else pos + offset
        if index < 0 or index >= text_length or index in masked:
            break
        count += 1
    return str(count)


def features(text, pos, masked, train_counts):
    local_masked = sum(index in masked for index in range(max(0, pos - 4), min(len(text), pos + 5)) if index != pos)
    left, right = pos, pos
    while left - 1 in masked:
        left -= 1
    while right + 1 in masked:
        right += 1
    span = right - left + 1
    span_bucket = "1" if span == 1 else "2-3" if span <= 3 else "4+"
    return {
        "character_frequency": frequency_bucket(train_counts[text[pos]]),
        "word_boundary": word_boundary(text, pos),
        "left_visible_context": adjacent_visible(masked, pos, "left", len(text)),
        "right_visible_context": adjacent_visible(masked, pos, "right", len(text)),
        "local_mask_density": "0-2" if local_masked <= 2 else "3-5" if local_masked <= 5 else "6-8",
        "masked_span_length": span_bucket,
    }


def load_data(manifest_path):
    manifest = {}
    train_counts = Counter()
    for row in rows(manifest_path):
        if row["split"] == "train":
            train_counts.update(row["text"][:64])
        elif row["split"] == "test":
            manifest[row["row_id"]] = row
    return manifest, train_counts


def run(manifest_path, saved_root, baseline_root, output):
    manifest, train_counts = load_data(manifest_path)
    totals = defaultdict(lambda: [0, 0])
    masks = (202, 303, 404, 505, 606)
    seeds = (13, 21, 42)
    for mask_seed in masks:
        mask_file = Path(saved_root) / f"train13_mask{mask_seed}_test/mask_manifest.csv.zst"
        masks_by_record = {}
        for row in zstd_rows(mask_file):
            if row["record_id"] not in manifest:
                raise ValueError(f"mask record missing from manifest: {row['record_id']}")
            masks_by_record[row["record_id"]] = {int(x) for x in row["masked_positions"].split(",") if x}
        expected_keys = {(rid, pos) for rid, positions in masks_by_record.items() for pos in positions}
        baseline_dir = Path(baseline_root) / ("char-ngram-mask202-tuned-6f039d8" if mask_seed == 202 else f"char-ngram-mask{mask_seed}-tuned-1bb37e9")
        if mask_seed == 303 and (Path(baseline_root) / "char-ngram-mask303-rerun-1bb37e9/metrics_predictions.csv").exists():
            baseline_dir = Path(baseline_root) / "char-ngram-mask303-rerun-1bb37e9"
        seen = set()
        for row in rows(baseline_dir / "metrics_predictions.csv"):
            method, rid, pos = row["model"], row["record_id"], int(row["position"])
            key = (method, rid, pos)
            if method not in METHODS or key in seen or (rid, pos) not in expected_keys:
                raise ValueError(f"unexpected or duplicate baseline position: {mask_seed} {key}")
            seen.add(key)
            text = manifest[rid]["text"][:64]
            if row["target"] != text[pos]:
                raise ValueError(f"target mismatch: {mask_seed} {key}")
            f = features(text, pos, masks_by_record[rid], train_counts)
            for dimension, bucket in f.items():
                cell = (dimension, bucket, method, "NA", mask_seed)
                totals[cell][0] += int(row["correct"])
                totals[cell][1] += 1
        if len(seen) != len(METHODS) * len(expected_keys):
            raise ValueError(f"baseline rows missing at mask {mask_seed}: {len(seen)}")
        for train_seed in seeds:
            result_path = Path(saved_root) / f"train{train_seed}_mask{mask_seed}_test/position_results.csv.zst"
            observed = set()
            for row in zstd_rows(result_path):
                if row["method"] != "baseline":
                    continue
                rid, pos = row["record_id"], int(row["position"])
                if (rid, pos) in observed or (rid, pos) not in expected_keys:
                    raise ValueError(f"unexpected or duplicate BharatDLM target: {train_seed} {mask_seed} {rid} {pos}")
                observed.add((rid, pos))
                text = manifest[rid]["text"][:64]
                f = features(text, pos, masks_by_record[rid], train_counts)
                for dimension, bucket in f.items():
                    cell = (dimension, bucket, f"bharatdlm_seed{train_seed}", train_seed, mask_seed)
                    totals[cell][0] += int(row["first_correct"])
                    totals[cell][1] += 1
            if observed != expected_keys:
                raise ValueError(f"BharatDLM mask mismatch: {train_seed} {mask_seed}")
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dimension", "bucket", "method", "training_seed", "mask_seed", "positions", "correct", "accuracy"]
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (dimension, bucket, method, seed, mask), (correct, count) in sorted(totals.items()):
            writer.writerow({"dimension": dimension, "bucket": bucket, "method": method,
                "training_seed": seed, "mask_seed": mask, "positions": count,
                "correct": correct, "accuracy": correct / count})
    print(f"rows={len(totals)} masks={len(masks)} train_seeds={len(seeds)} test_records={len(manifest)} output={out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--saved-root", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.manifest, args.saved_root, args.baseline_root, args.output)


if __name__ == "__main__":
    main()

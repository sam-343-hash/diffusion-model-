import argparse
import csv
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def levenshtein(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def f1_metrics(targets, predictions):
    true_counts = Counter(targets)
    pred_counts = Counter(predictions)
    correct = Counter(t for t, p in zip(targets, predictions) if t == p)
    classes = set(true_counts)
    values = {c: 2 * correct[c] / (true_counts[c] + pred_counts[c])
              if true_counts[c] + pred_counts[c] else 0.0 for c in classes}
    macro = sum(values.values()) / len(values) if values else float("nan")
    weighted = sum(values[c] * true_counts[c] for c in classes) / len(targets) if targets else float("nan")
    return sum(t == p for t, p in zip(targets, predictions)) / len(targets), macro, weighted


def evaluate(prediction_path, manifest, mask_seed):
    test = {}
    if str(manifest).endswith(".zst"):
        stream = subprocess.Popen(["zstd", "-dc", str(manifest)], stdout=subprocess.PIPE, text=True)
        try:
            for row in csv.DictReader(stream.stdout):
                if row["split"] == "test":
                    test[row["row_id"]] = row
        finally:
            stream.stdout.close()
            if stream.wait():
                raise RuntimeError(f"zstd failed: {manifest}")
    else:
        with open(manifest, newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                if row["split"] == "test":
                    test[row["row_id"]] = row
    groups = defaultdict(lambda: defaultdict(dict))
    with open(prediction_path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            groups[row["model"]][row["record_id"]][int(row["position"])] = (row["target"], row["prediction"], row["source_corpus"], row["script"])
    out = []
    source_out = []
    for model, records in groups.items():
        targets, predictions = [], []
        edit_total = ref_total = 0
        record_cer, exact_records = [], 0
        by_source = defaultdict(list)
        for rid, positions in records.items():
            reference = test[rid]["text"][:64]
            reconstructed = list(reference)
            for position, values in positions.items():
                target, prediction, source, script = values
                targets.append(target)
                predictions.append(prediction)
                reconstructed[position] = prediction
            output = "".join(reconstructed)
            distance = levenshtein(reference, output)
            edit_total += distance
            ref_total += len(reference)
            record_cer.append(distance / len(reference) if reference else 0.0)
            exact_records += reference == output
            by_source[test[rid]["source_corpus"]].append((distance, len(reference), distance / len(reference) if reference else 0.0))
        accuracy, macro_f1, weighted_f1 = f1_metrics(targets, predictions)
        out.append({"mask_seed": mask_seed, "model": model, "records": len(records), "masked_positions": len(targets),
                    "masked_character_accuracy_micro": accuracy, "masked_character_f1_micro": accuracy,
                    "masked_character_f1_macro": macro_f1, "masked_character_f1_weighted": weighted_f1,
                    "cer_micro_reconstructed_text": edit_total / ref_total,
                    "cer_macro_record": sum(record_cer) / len(record_cer),
                    "exact_reconstruction_records": exact_records,
                    "exact_reconstruction_accuracy": exact_records / len(records)})
        for source, rows in sorted(by_source.items()):
            chars = [(t, p) for rid, posmap in records.items() if test[rid]["source_corpus"] == source
                     for t, p, _, _ in posmap.values()]
            source_acc, source_f1, source_weighted = f1_metrics([x[0] for x in chars], [x[1] for x in chars])
            source_out.append({"mask_seed": mask_seed, "model": model, "source_corpus": source,
                "records": len(rows), "masked_positions": len(chars),
                "accuracy_micro": source_acc, "character_f1_macro": source_f1,
                "character_f1_weighted": source_weighted,
                "cer_micro_reconstructed_text": sum(r[0] for r in rows) / sum(r[1] for r in rows),
                "cer_macro_record": sum(r[2] for r in rows) / len(rows)})
    return out, source_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cells = []
    sources = []
    for seed in (202, 303, 404, 505, 606):
        directory = Path(args.baseline_root) / ("char-ngram-mask202-tuned-6f039d8" if seed == 202 else f"char-ngram-mask{seed}-tuned-1bb37e9")
        if seed == 303 and (Path(args.baseline_root) / "char-ngram-mask303-rerun-1bb37e9/metrics_predictions.csv").exists():
            directory = Path(args.baseline_root) / "char-ngram-mask303-rerun-1bb37e9"
        result, source = evaluate(directory / "metrics_predictions.csv", args.manifest, seed)
        cells.extend(result)
        sources.extend(source)
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("character_metrics_by_mask.csv", cells), ("character_metrics_by_source_and_mask.csv", sources)):
        with (outdir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"masks=5 method_cells={len(cells)} source_rows={len(sources)}")


if __name__ == "__main__":
    main()

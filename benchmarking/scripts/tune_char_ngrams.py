import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
from character_baselines import BidirectionalCharacterNGram, CharacterNGram, MASK, load_manifest, read_zstd_csv


def tune(manifest_path, mask_path, output, alphas):
    rows = load_manifest(manifest_path)
    train = [r for r in rows if r["split"] == "train"]
    dev = {r["row_id"]: r for r in rows if r["split"] == "dev"}
    if len(train) != 30338 or len(dev) != 1686:
        raise ValueError(f"unexpected train/dev counts {len(train)}/{len(dev)}")
    model_specs = [(f"char_{n}gram", n, False) for n in (1, 2, 3, 5)] + [(f"char_{n}gram_bidir", n, True) for n in (2, 3, 5)]
    models = {}
    for name, order, bidirectional in model_specs:
        cls = BidirectionalCharacterNGram if bidirectional else CharacterNGram
        models[name] = cls(order, alphas[0]).fit(r["text"] for r in train)
    output_rows = []
    mask_rows = list(read_zstd_csv(mask_path))
    for name, _, bidirectional in model_specs:
        model = models[name]
        for alpha in alphas:
            if bidirectional:
                model.left.alpha = alpha
                model.right.alpha = alpha
            else:
                model.alpha = alpha
            counts = defaultdict(lambda: [0, 0])
            for mask_row in mask_rows:
                record = dev.get(mask_row["record_id"])
                if record is None:
                    raise ValueError(f"mask ID not in dev split: {mask_row['record_id']}")
                text = record["text"][:64]
                positions = [int(x) for x in mask_row["masked_positions"].split(",") if x]
                corrupted = list(text)
                for position in positions:
                    if position < len(corrupted):
                        corrupted[position] = MASK
                for position in positions:
                    if position >= len(text):
                        continue
                    correct = int(model.predict(corrupted, position) == text[position])
                    counts[record["source_corpus"]][0] += correct
                    counts[record["source_corpus"]][1] += 1
            source_macro = sum(c / n for c, n in counts.values()) / len(counts)
            total_correct = sum(c for c, _ in counts.values())
            total_positions = sum(n for _, n in counts.values())
            output_rows.append({"model": name, "alpha": alpha, "source_macro_accuracy": source_macro,
                "micro_accuracy": total_correct / total_positions, "correct": total_correct,
                "positions": total_positions, "dev_records": len(dev)})
    best = {}
    for name, _, _ in model_specs:
        candidates = [r for r in output_rows if r["model"] == name]
        best[name] = min(candidates, key=lambda r: (-r["source_macro_accuracy"], r["alpha"]))["alpha"]
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    config = {"selection_metric": "unweighted mean of source-level dev masked-position accuracy",
              "tie_break": "smallest alpha", "alpha_grid": alphas, "selected_alpha_by_model": best,
              "training_records": len(train), "dev_records": len(dev),
              "test_used_for_tuning": False, "mask_seed": 202}
    Path(output).with_name("selected_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--mask-manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--alphas", default="0.01,0.1,1.0")
    a = p.parse_args()
    tune(a.manifest, a.mask_manifest, a.output, [float(x) for x in a.alphas.split(",")])


if __name__ == "__main__":
    main()

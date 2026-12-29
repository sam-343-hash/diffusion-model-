import argparse
import csv
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


MASK = "\0"


def view(text, length=64):
    return text[:length]


class CharacterNGram:
    def __init__(self, order, alpha=0.1):
        if order < 1 or alpha <= 0:
            raise ValueError("order must be positive and alpha must be positive")
        self.order = order
        self.alpha = alpha
        self.context_counts = defaultdict(Counter)
        self.unigram = Counter()
        self.alphabet = set()

    def fit(self, texts):
        for text in texts:
            chars = view(text)
            for i, target in enumerate(chars):
                self.alphabet.add(target)
                self.unigram[target] += 1
                for n in range(1, self.order + 1):
                    context = chars[max(0, i - n + 1):i]
                    if len(context) == n - 1:
                        self.context_counts[(n, context)][target] += 1
        if not self.alphabet:
            raise ValueError("training data is empty")
        return self

    def predict(self, corrupted, position):
        for n in range(min(self.order, position + 1), 1, -1):
            context = "".join(corrupted[max(0, position - n + 1):position])
            if MASK in context:
                continue
            counts = self.context_counts.get((n, context))
            if counts:
                return self._smoothed_argmax(counts)
        return self._smoothed_argmax(self.unigram)

    def _smoothed_argmax(self, counts):
        total = sum(counts.values())
        size = len(self.alphabet)
        return min(self.alphabet, key=lambda ch: (-(counts[ch] + self.alpha) / (total + self.alpha * size), ch))


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_zstd_csv(path):
    p = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    try:
        yield from csv.DictReader(p.stdout)
    finally:
        p.stdout.close()
        code = p.wait()
        if code:
            raise RuntimeError(f"zstd failed: {path}")


def evaluate(manifest_path, mask_path, output_path, mask_seed=202):
    manifest = load_manifest(manifest_path)
    train = [r for r in manifest if r["split"] == "train"]
    test = {r["row_id"]: r for r in manifest if r["split"] == "test"}
    if not train or len(test) != 1686:
        raise ValueError(f"unexpected split counts: train={len(train)} test={len(test)}")
    models = {f"char_{n}gram": CharacterNGram(n).fit(r["text"] for r in train) for n in (1, 2, 3, 5)}
    models["majority_character"] = CharacterNGram(1).fit(r["text"] for r in train)
    models["always_space"] = None
    totals = defaultdict(lambda: [0, 0])
    source = defaultdict(lambda: [0, 0])
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        fields = ["mask_seed", "model", "source_corpus", "correct", "positions", "micro_accuracy", "macro_source_accuracy"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        per_model = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        source_records = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for mr in read_zstd_csv(mask_path):
            record = test.get(mr["record_id"])
            if record is None:
                raise ValueError(f"mask ID is not in test split: {mr['record_id']}")
            text = view(record["text"])
            masked = [int(x) for x in mr["masked_positions"].split(",") if x]
            for pos in masked:
                if pos >= len(text):
                    continue
                corrupted = list(text)
                for mpos in masked:
                    if mpos < len(corrupted):
                        corrupted[mpos] = MASK
                target = text[pos]
                for name, model in models.items():
                    pred = " " if name == "always_space" else model.predict(corrupted, pos)
                    pair = per_model[name][record["source_corpus"]]
                    pair[1] += 1
                    pair[0] += pred == target
                    rec = source_records[(name, record["source_corpus"])][mr["record_id"]]
                    rec[1] += 1
                    rec[0] += pred == target
        for name, corpora in sorted(per_model.items()):
            micro_correct = sum(v[0] for v in corpora.values())
            micro_n = sum(v[1] for v in corpora.values())
            macro = sum(v[0] / v[1] for v in corpora.values() if v[1]) / sum(bool(v[1]) for v in corpora.values())
            for corpus, (correct, n) in sorted(corpora.items()):
                writer.writerow({"mask_seed": mask_seed, "model": name, "source_corpus": corpus,
                                 "correct": correct, "positions": n, "micro_accuracy": correct / n,
                                 "macro_source_accuracy": macro})
            print(name, micro_correct, micro_n, micro_correct / micro_n, macro)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--mask-manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mask-seed", type=int, default=202)
    a = p.parse_args()
    evaluate(a.manifest, a.mask_manifest, a.output, a.mask_seed)


if __name__ == "__main__":
    main()

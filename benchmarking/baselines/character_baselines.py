import argparse
import csv
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


MASK = "\0"


def view(text, length=64):
    return text[:length]


def corrupt_view(text, masked_positions):
    corrupted = list(view(text))
    for position in masked_positions:
        if 0 <= position < len(corrupted):
            corrupted[position] = MASK
    return corrupted


class CharacterNGram:
    def __init__(self, order, alpha=0.1, direction="left"):
        if order < 1 or alpha <= 0:
            raise ValueError("order must be positive and alpha must be positive")
        self.order = order
        self.alpha = alpha
        self.direction = direction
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
                    context = chars[max(0, i - n + 1):i] if self.direction == "left" else chars[i + 1:i + n]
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

    def probability(self, context, candidate):
        counts = self.context_counts.get((len(context) + 1, context), self.unigram)
        return (counts[candidate] + self.alpha) / (sum(counts.values()) + self.alpha * len(self.alphabet))

    def _smoothed_argmax(self, counts):
        total = sum(counts.values())
        size = len(self.alphabet)
        return min(self.alphabet, key=lambda ch: (-(counts[ch] + self.alpha) / (total + self.alpha * size), ch))


class BidirectionalCharacterNGram:
    def __init__(self, order, alpha=0.1):
        self.left = CharacterNGram(order, alpha, "left")
        self.right = CharacterNGram(order, alpha, "right")

    def fit(self, texts):
        texts = list(texts)
        self.left.fit(texts)
        self.right.fit(texts)
        self.alphabet = self.left.alphabet
        return self

    def _context(self, corrupted, position, direction):
        chars = []
        if direction == "left":
            for i in range(position - 1, max(-1, position - self.left.order), -1):
                if corrupted[i] == MASK:
                    break
                chars.append(corrupted[i])
            return "".join(reversed(chars))
        for i in range(position + 1, min(len(corrupted), position + self.right.order)):
            if corrupted[i] == MASK:
                break
            chars.append(corrupted[i])
        return "".join(chars)

    def predict(self, corrupted, position):
        left_context = self._context(corrupted, position, "left")
        right_context = self._context(corrupted, position, "right")
        prior_counts = self.left.unigram
        prior_total = sum(prior_counts.values())
        alpha = self.left.alpha
        prior_size = len(self.alphabet)
        def score(ch):
            p0 = (prior_counts[ch] + alpha) / (prior_total + alpha * prior_size)
            return (math.log(self.left.probability(left_context, ch))
                    + math.log(self.right.probability(right_context, ch)) - math.log(p0))
        return max(self.alphabet, key=lambda ch: (score(ch), -ord(ch)))


def load_alpha_map(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "selected_alpha_by_model" in data:
        data = data["selected_alpha_by_model"]
    expected = {f"char_{n}gram" for n in (1, 2, 3, 5)} | {f"char_{n}gram_bidir" for n in (2, 3, 5)}
    if not isinstance(data, dict) or expected - data.keys():
        raise ValueError("alpha map missing required model keys")
    if any(not isinstance(value, (int, float)) or value <= 0 for value in data.values()):
        raise ValueError("all alpha values must be positive numbers")
    return data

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


def evaluate(manifest_path, mask_path, output_path, mask_seed=202, position_path=None, alpha_map=None, default_alpha=0.1):
    manifest = load_manifest(manifest_path)
    train = [r for r in manifest if r["split"] == "train"]
    test = {r["row_id"]: r for r in manifest if r["split"] == "test"}
    if not train or len(test) != 1686:
        raise ValueError(f"unexpected split counts: train={len(train)} test={len(test)}")
    train_texts = [r["text"] for r in train]
    alpha_map = alpha_map or {}
    models = {f"char_{n}gram": CharacterNGram(n, alpha_map.get(f"char_{n}gram", default_alpha)).fit(train_texts) for n in (1, 2, 3, 5)}
    models.update({f"char_{n}gram_bidir": BidirectionalCharacterNGram(n, alpha_map.get(f"char_{n}gram_bidir", default_alpha)).fit(train_texts) for n in (2, 3, 5)})
    models["majority_character"] = CharacterNGram(1).fit(r["text"] for r in train)
    models["always_space"] = None
    totals = defaultdict(lambda: [0, 0])
    source = defaultdict(lambda: [0, 0])
    baseline_correct = {}
    if position_path:
        for row in read_zstd_csv(position_path):
            if row["method"] == "baseline":
                baseline_correct[(row["record_id"], int(row["position"]))] = int(row["first_correct"])
    prediction_path = Path(output_path).with_name(Path(output_path).stem + "_predictions.csv")
    predictions = prediction_path.open("w", newline="", encoding="utf-8")
    prediction_writer = csv.DictWriter(predictions, fieldnames=["mask_seed", "record_id", "source_corpus", "script", "position", "target", "model", "prediction", "correct", "bharatdlm_first_correct"])
    prediction_writer.writeheader()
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
                corrupted = corrupt_view(record["text"], masked)
                target = text[pos]
                for name, model in models.items():
                    pred = " " if name == "always_space" else model.predict(corrupted, pos)
                    prediction_writer.writerow({"mask_seed": mask_seed, "record_id": mr["record_id"],
                        "source_corpus": record["source_corpus"], "script": record["script"],
                        "position": pos, "target": target, "model": name, "prediction": pred,
                        "correct": int(pred == target),
                        "bharatdlm_first_correct": baseline_correct.get((mr["record_id"], pos), "")})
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
    predictions.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--mask-manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mask-seed", type=int, default=202)
    p.add_argument("--position-results")
    p.add_argument("--alpha-map")
    p.add_argument("--alpha", type=float, default=0.1)
    a = p.parse_args()
    alpha_map = load_alpha_map(a.alpha_map) if a.alpha_map else None
    evaluate(a.manifest, a.mask_manifest, a.output, a.mask_seed, a.position_results, alpha_map, a.alpha)


if __name__ == "__main__":
    main()

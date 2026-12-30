import argparse
import csv
from collections import defaultdict


def aggregate(path, output):
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0, 0]))
    seen = set()
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            model = row["model"]
            rid = row["record_id"]
            source = row["source_corpus"]
            pos = int(row["position"])
            key = (model, rid, pos)
            if key in seen:
                raise ValueError(f"duplicate key {key}")
            seen.add(key)
            b = int(row["correct"])
            m = int(row["bharatdlm_first_correct"])
            values = groups[model][(source, rid)]
            values[0] += b
            values[1] += 1
            values[2] += m
            values[3] += 1
            values[4] += b == 1 and m == 0
            values[5] += b == 0 and m == 1
    out = []
    for model, records in sorted(groups.items()):
        by_source = defaultdict(list)
        bc = bn = mc = mn = discord_b = discord_m = 0
        for (source, rid), (b, n, m, mn_rec, bo, mo) in records.items():
            by_source[source].append((b / n, m / mn_rec))
            bc += b
            bn += n
            mc += m
            mn += mn_rec
            discord_b += bo
            discord_m += mo
        record_b = sum(b for pairs in by_source.values() for b, _ in pairs) / sum(map(len, by_source.values()))
        record_m = sum(m for pairs in by_source.values() for _, m in pairs) / sum(map(len, by_source.values()))
        source_macro_b = sum(sum(b for b, _ in pairs) / len(pairs) for pairs in by_source.values()) / len(by_source)
        source_macro_m = sum(sum(m for _, m in pairs) / len(pairs) for pairs in by_source.values()) / len(by_source)
        out.append({"model": model, "source_corpus": "ALL", "records": sum(map(len, by_source.values())),
                    "positions": bn, "correct": bc, "micro_accuracy": bc / bn,
                    "record_macro_accuracy": record_b, "source_macro_accuracy": source_macro_b,
                    "bharatdlm_correct": mc, "bharatdlm_micro_accuracy": mc / mn,
                    "bharatdlm_record_macro_accuracy": record_m, "bharatdlm_source_macro_accuracy": source_macro_m,
                    "baseline_only_correct": discord_b, "bharatdlm_only_correct": discord_m})
        for source, pairs in sorted(by_source.items()):
            source_values = [value for (s, _), value in records.items() if s == source]
            bcorrect = sum(value[0] for value in source_values)
            n = sum(value[1] for value in source_values)
            mcorrect = sum(value[2] for value in source_values)
            bo = sum(value[4] for value in source_values)
            mo = sum(value[5] for value in source_values)
            out.append({"model": model, "source_corpus": source, "records": len(pairs), "positions": n,
                        "correct": bcorrect, "micro_accuracy": bcorrect / n,
                        "record_macro_accuracy": sum(b for b, _ in pairs) / len(pairs),
                        "source_macro_accuracy": sum(b for b, _ in pairs) / len(pairs),
                        "bharatdlm_correct": mcorrect, "bharatdlm_micro_accuracy": mcorrect / n,
                        "bharatdlm_record_macro_accuracy": sum(m for _, m in pairs) / len(pairs),
                        "bharatdlm_source_macro_accuracy": sum(m for _, m in pairs) / len(pairs),
                        "baseline_only_correct": bo, "bharatdlm_only_correct": mo})
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    aggregate(args.predictions, args.output)


if __name__ == "__main__":
    main()

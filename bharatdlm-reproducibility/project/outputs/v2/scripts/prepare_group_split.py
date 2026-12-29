import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "previous_manifest.csv"
TARGET = ROOT / "data" / "group_modelview_v2_manifest.csv"
AUDIT = ROOT / "data" / "model_view_dedup_audit.csv"
GROUP_AUDIT = ROOT / "data" / "parent_group_split_audit.csv"
SEQ_LEN = 64
SEED = 20261011
CONFIG = json.dumps({"algorithm": "randomized_largest_group_first_greedy_count_balance", "seed": SEED, "target_record_fractions": {"train": 0.90, "dev": 0.05, "test": 0.05}, "grouping": "IndicCorpV2 source filename plus original line; PHINC row_id", "model_view": "NFC(text)[:64]", "dedup_order": "sorted source_corpus,row_id; retain first"}, sort_keys=True)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def group_id(record):
    rid = record["row_id"]
    if record["source_corpus"] == "IndicCorpV2":
        match = re.fullmatch(r"indiccorp:([^:]+):(\d+):(\d+)", rid)
        if not match:
            raise ValueError(f"cannot safely parse IndicCorpV2 source line from row_id: {rid}")
        filename, line, _ = match.groups()
        return f"indiccorp:{filename}:{line}"
    if record["source_corpus"] == "PHINC":
        return f"phinc:{rid}"
    raise ValueError(f"unsupported source corpus: {record['source_corpus']}")


def main():
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: (row["source_corpus"], row["row_id"]))
    seen_full, seen_view = set(), {}
    kept, dropped = [], []
    for row in rows:
        text = unicodedata.normalize("NFC", row["text"])
        if text != row["text"]:
            raise ValueError(f"non-NFC source record {row['row_id']}")
        view = text[:SEQ_LEN]
        reason = ""
        if text in seen_full:
            reason = "duplicate_full_text"
        elif view in seen_view:
            reason = f"duplicate_model_view_of:{seen_view[view]}"
        if reason:
            dropped.append({"row_id": row["row_id"], "source_corpus": row["source_corpus"], "reason": reason, "model_view_sha256": digest(view), "full_text_sha256": digest(text)})
            continue
        seen_full.add(text)
        seen_view[view] = row["row_id"]
        row["text"] = text
        row["source_group_id"] = group_id(row)
        row["effective_model_view_sha256"] = digest(view)
        row["split_configuration"] = CONFIG
        kept.append(row)
    by_source_groups = defaultdict(lambda: defaultdict(list))
    for row in kept:
        by_source_groups[row["source_corpus"]][row["source_group_id"]].append(row)
    assignment = {}
    rng = random.Random(SEED)
    fractions = {"train": .90, "dev": .05, "test": .05}
    for source, groups in sorted(by_source_groups.items()):
        entries = list(groups.items())
        rng.shuffle(entries)
        entries.sort(key=lambda item: len(item[1]), reverse=True)
        totals = {split: 0 for split in fractions}
        target_counts = {split: len([r for r in kept if r["source_corpus"] == source]) * frac for split, frac in fractions.items()}
        for group, members in entries:
            split = min(fractions, key=lambda name: (totals[name] / max(target_counts[name], 1), name))
            assignment[group] = split
            totals[split] += len(members)
        present = set(assignment[group] for group in groups)
        if present != set(fractions):
            raise ValueError(f"source {source} is not represented in every split: {present}")
    for row in kept:
        row["split"] = assignment[row["source_group_id"]]
    fields = ["row_id", "source_corpus", "script", "source_group_id", "text", "effective_model_view_sha256", "split_configuration", "split"]
    with TARGET.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    with AUDIT.open("w", newline="", encoding="utf-8") as stream:
        fields_a = ["row_id", "source_corpus", "reason", "model_view_sha256", "full_text_sha256"]
        writer = csv.DictWriter(stream, fieldnames=fields_a)
        writer.writeheader()
        writer.writerows(dropped)
    group_splits = defaultdict(set)
    group_sizes = defaultdict(int)
    for row in kept:
        group_splits[(row["source_corpus"], row["source_group_id"])].add(row["split"])
        group_sizes[(row["source_corpus"], row["source_group_id"])] += 1
    with GROUP_AUDIT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_corpus", "source_group_id", "split", "record_count"])
        writer.writeheader()
        for (source, group), splits in sorted(group_splits.items()):
            if len(splits) != 1:
                raise ValueError(f"source group spans splits: {group}")
            writer.writerow({"source_corpus": source, "source_group_id": group, "split": next(iter(splits)), "record_count": group_sizes[(source, group)]})
    summary = {"manifest": TARGET.name, "manifest_sha256": hashlib.sha256(TARGET.read_bytes()).hexdigest(), "records": len(kept), "removed_modelview_or_fulltext_duplicates": len(dropped), "counts": {source: {split: sum(r['source_corpus'] == source and r['split'] == split for r in kept) for split in fractions} for source in sorted(by_source_groups)}, "groups": {source: {split: sum(g[0] == source and next(iter(splits)) == split for g, splits in group_splits.items()) for split in fractions} for source in sorted(by_source_groups)}, "configuration": json.loads(CONFIG)}
    (ROOT / "data" / "group_split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

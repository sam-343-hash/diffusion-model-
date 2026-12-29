import csv
import hashlib
import json
import unicodedata
import torch
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "group_modelview_v2_manifest.csv"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main():
    rows = list(csv.DictReader(MANIFEST.open(newline="", encoding="utf-8")))
    splits = defaultdict(list)
    groups = defaultdict(set)
    texts = defaultdict(set)
    views = defaultdict(set)
    source_counts = defaultdict(int)
    for row in rows:
        split = row["split"]
        source = row["source_corpus"]
        group = row["source_group_id"]
        text = unicodedata.normalize("NFC", row["text"])
        splits[split].append(row)
        groups[(source, group)].add(split)
        texts[text].add(split)
        views[text[:64]].add(split)
        source_counts[(source, split)] += 1
    assert all(len(value) == 1 for value in groups.values())
    assert all(len(value) == 1 for value in texts.values())
    assert all(len(value) == 1 for value in views.values())
    assert all(source_counts[(source, split)] for source in {r["source_corpus"] for r in rows} for split in ("train", "dev", "test"))
    report = {"manifest_path": str(MANIFEST.resolve()), "manifest_sha256": digest(MANIFEST), "record_counts": {key: len(value) for key, value in splits.items()}, "source_counts": {f"{source}:{split}": count for (source, split), count in sorted(source_counts.items())}, "parent_groups": len(groups), "parent_group_cross_split_collisions": 0, "full_text_cross_split_collisions": 0, "nfc_first64_model_view_cross_split_collisions": 0, "checkpoint_audits": {}}
    for seed in (13, 21, 42):
        path = ROOT / "models" / f"seed{seed}.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        report["checkpoint_audits"][str(seed)] = {"path": str(path.resolve()), "sha256": digest(path), "manifest_sha256": state.get("manifest_sha256"), "split_counts": state.get("split_counts"), "split_digests": state.get("split_digests"), "source_group_digests": state.get("source_group_digests"), "preprocessing_settings": state.get("preprocessing_settings"), "vocabulary_sha256": hashlib.sha256("\n".join(state["symbols"]).encode("utf-8")).hexdigest(), "best_dev_step": state.get("best_step")}
        assert report["checkpoint_audits"][str(seed)]["manifest_sha256"] == report["manifest_sha256"]
        assert report["checkpoint_audits"][str(seed)]["split_counts"] == {key: len(value) for key, value in splits.items()}
    for path in (ROOT / "tiny_dlmver2.py", ROOT / "scripts" / "run_v3_cell.py", ROOT / "scripts" / "aggregate_v3.py", ROOT / "scripts" / "audit_v3.py", ROOT / "scripts" / "run_remaining_grid.sh", ROOT / "scripts" / "make_sha256_manifest.py", ROOT / "scripts" / "final_v3_validation.py", ROOT / "tests" / "test_manifest.py", ROOT / "tests" / "test_mc_dropout.py"):
        report.setdefault("code_sha256", {})[str(path.relative_to(ROOT))] = digest(path)
    (ROOT / "reports" / "DATA_LEAKAGE_CHECKPOINT_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

import csv
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
PHINC_URL = "https://huggingface.co/datasets/LingoIITGN/PHINC/resolve/main/PHINC.csv"
HINDI_URLS = [f"https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/main/data/hi-{part}.txt" for part in range(1, 4)]
TARGET_HINDI = 20000
MIN_LENGTH = 8
SPLIT_SEED = 20261011


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def script_of(text):
    devanagari = sum("\u0900" <= c <= "\u097f" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    count = devanagari + latin
    if not count:
        return "other"
    if devanagari / count >= 0.8:
        return "devanagari"
    if latin / count >= 0.8:
        return "roman"
    return "mixed"


def get_file(url, path):
    if path.exists():
        return
    request = urllib.request.Request(url, headers={"User-Agent": "BharatDLM-research/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as output:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            output.write(block)


def read_phinc():
    import io
    import csv as csv_module
    request = urllib.request.Request(PHINC_URL, headers={"User-Agent": "BharatDLM-research/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    raw_path = DATA / "PHINC.csv"
    raw_path.write_bytes(content)
    records = []
    counts = {"source_rows": 0, "empty": 0, "short": 0, "duplicate": 0}
    seen = set()
    for row_index, row in enumerate(csv_module.DictReader(io.StringIO(content.decode("utf-8-sig"))), start=1):
        counts["source_rows"] += 1
        text = unicodedata.normalize("NFC", (row.get("Sentence") or "").strip())
        if not text:
            counts["empty"] += 1
            continue
        if len(text) < MIN_LENGTH:
            counts["short"] += 1
            continue
        if text in seen:
            counts["duplicate"] += 1
            continue
        seen.add(text)
        records.append({"row_id": f"phinc:{row_index}", "source_corpus": "PHINC", "script": script_of(text), "text": text})
    return raw_path, records, counts


def iter_hindi_segments():
    for url in HINDI_URLS:
        request = urllib.request.Request(url, headers={"User-Agent": "BharatDLM-research/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            for line_index, raw in enumerate(response, start=1):
                line = unicodedata.normalize("NFC", raw.decode("utf-8", errors="replace").strip())
                for segment_index, sentence in enumerate(re.split(r"(?<=[।!?])\s+|\n+", line)):
                    text = sentence.strip()
                    if text:
                        yield url.rsplit("/", 1)[-1], line_index, segment_index, text


def main():
    phinc_path, phinc, phinc_counts = read_phinc()
    hindi = []
    hindi_seen = set()
    hindi_counts = {"segments_seen": 0, "empty": 0, "short": 0, "non_devanagari": 0, "duplicate": 0}
    for source_file, line_index, segment_index, text in iter_hindi_segments():
        hindi_counts["segments_seen"] += 1
        if len(text) < MIN_LENGTH:
            hindi_counts["short"] += 1
            continue
        if not any("\u0900" <= c <= "\u097f" for c in text):
            hindi_counts["non_devanagari"] += 1
            continue
        if text in hindi_seen:
            hindi_counts["duplicate"] += 1
            continue
        hindi_seen.add(text)
        hindi.append({"row_id": f"indiccorp:{source_file}:{line_index}:{segment_index}", "source_corpus": "IndicCorpV2", "script": "devanagari", "text": text})
        if len(hindi) >= TARGET_HINDI:
            break
    records = phinc + hindi
    global_seen = set()
    deduped = []
    for record in records:
        if record["text"] in global_seen:
            record["filter_reason"] = "cross_source_exact_duplicate"
            continue
        global_seen.add(record["text"])
        deduped.append(record)
    split_rng = random.Random(SPLIT_SEED)
    split_records = []
    for source in ("PHINC", "IndicCorpV2"):
        group = [row for row in deduped if row["source_corpus"] == source]
        split_rng.shuffle(group)
        n = len(group)
        train_end = int(n * 0.9)
        dev_end = train_end + int(n * 0.05)
        for index, record in enumerate(group):
            record["split"] = "train" if index < train_end else "dev" if index < dev_end else "test"
            split_records.append(record)
    target = DATA / "combined_train_dev_test_manifest.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["row_id", "source_corpus", "script", "text", "split"])
        writer.writeheader()
        writer.writerows(split_records)
    for source, filename in (("PHINC", "phinc_hinglish.txt"), ("IndicCorpV2", "indiccorp_hindi.txt")):
        (DATA / filename).write_text("\n".join(row["text"] for row in split_records if row["source_corpus"] == source) + "\n", encoding="utf-8")
    for split in ("train", "dev", "test"):
        (DATA / f"{split}.txt").write_text("\n".join(row["text"] for row in split_records if row["split"] == split) + "\n", encoding="utf-8")
    counts = {"PHINC": phinc_counts, "IndicCorpV2": hindi_counts, "final_by_source_split": {source: {split: sum(row['source_corpus'] == source and row['split'] == split for row in split_records) for split in ("train", "dev", "test")} for source in ("PHINC", "IndicCorpV2")}}
    manifest_info = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "phinc_url": PHINC_URL, "phinc_sha256": sha256(phinc_path), "indiccorp_hindi_urls": HINDI_URLS, "split_seed": SPLIT_SEED, "min_length": MIN_LENGTH, "counts": counts}
    (DATA / "preparation_metadata.json").write_text(json.dumps(manifest_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest_info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

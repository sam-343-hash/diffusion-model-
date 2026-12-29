import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "BharatDLM_v3_complete_results.zip"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    validation = json.loads((ROOT / "reports" / "FINAL_RESULTS_VALIDATION.json").read_text())
    if validation.get("status") != "all_15_cells_validated" or validation.get("totals", {}).get("completed_cell_count") != 15:
        raise SystemExit("refusing to package before all 15 cells pass validation")
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc" or path.name.endswith(("-wal", "-shm")) or path.name.endswith(".tmp"):
            continue
        files.append(path)
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in files:
            archive.write(path, Path("BharatDLM_v3_complete_results") / path.relative_to(ROOT))
    checksum = digest(ARCHIVE)
    (ROOT.parent / "BharatDLM_v3_complete_results.zip.sha256").write_text(f"{checksum}  {ARCHIVE.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(ARCHIVE), "files": len(files), "bytes": ARCHIVE.stat().st_size, "sha256": checksum}, indent=2))


if __name__ == "__main__":
    main()

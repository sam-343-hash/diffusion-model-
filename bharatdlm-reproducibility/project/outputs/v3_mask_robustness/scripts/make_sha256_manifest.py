import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1]
EXTERNAL = {
    "v2_source": PROJECT_ROOT / "outputs" / "v2" / "tiny_dlmver2.py",
    "v2_manifest": PROJECT_ROOT / "outputs" / "v2" / "data" / "group_modelview_v2_manifest.csv",
    "v2_final_report": PROJECT_ROOT / "outputs" / "v2" / "reports" / "FINAL_BENCHMARK_REPORT.md",
    "v2_checkpoint_seed13": PROJECT_ROOT / "outputs" / "v2" / "models" / "seed13.pt",
    "v2_checkpoint_seed21": PROJECT_ROOT / "outputs" / "v2" / "models" / "seed21.pt",
    "v2_checkpoint_seed42": PROJECT_ROOT / "outputs" / "v2" / "models" / "seed42.pt",
}


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.name == "ARTIFACT_SHA256.json" or "__pycache__" in path.parts:
            continue
        files[str(path.relative_to(ROOT))] = {"sha256": digest(path), "bytes": path.stat().st_size}
    for label, path in EXTERNAL.items():
        files[str(path.resolve())] = {"sha256": digest(path), "bytes": path.stat().st_size}
    output = {"hash_algorithm": "SHA-256", "v3_root": str(ROOT.resolve()), "files": files}
    destination = ROOT / "reports" / "ARTIFACT_SHA256.json"
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(f"hashed {len(files)} files to {destination}")


if __name__ == "__main__":
    main()

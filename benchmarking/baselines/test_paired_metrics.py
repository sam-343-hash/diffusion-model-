import csv
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_metrics import summarize


class PairedMetricsTests(unittest.TestCase):
    def test_paired_counts_preserve_common_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "predictions.csv"
            output = Path(directory) / "paired.csv"
            rows = [
                {"record_id": "r1", "position": "0", "model": "m", "source_corpus": "A", "correct": "1", "bharatdlm_first_correct": "0"},
                {"record_id": "r2", "position": "2", "model": "m", "source_corpus": "A", "correct": "0", "bharatdlm_first_correct": "1"},
                {"record_id": "r1", "position": "0", "model": "n", "source_corpus": "A", "correct": "1", "bharatdlm_first_correct": "0"},
                {"record_id": "r2", "position": "2", "model": "n", "source_corpus": "A", "correct": "1", "bharatdlm_first_correct": "1"},
            ]
            with source.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            summarize(source, output)
            with output.open() as stream:
                result = {row["model"]: row for row in csv.DictReader(stream)}
            self.assertEqual(result["m"]["positions"], "2")
            self.assertEqual(result["m"]["baseline_only_correct"], "1")
            self.assertEqual(result["m"]["bharatdlm_only_correct"], "1")

    def test_duplicate_method_position_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "predictions.csv"
            output = Path(directory) / "paired.csv"
            fields = ["record_id", "position", "model", "source_corpus", "correct", "bharatdlm_first_correct"]
            row = {"record_id": "r", "position": "0", "model": "m", "source_corpus": "A", "correct": "1", "bharatdlm_first_correct": "0"}
            with source.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
                writer.writerow(row)
            with self.assertRaises(ValueError):
                summarize(source, output)


if __name__ == "__main__":
    unittest.main()

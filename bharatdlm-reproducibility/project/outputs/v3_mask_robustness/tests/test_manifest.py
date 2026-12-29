import csv
import hashlib
import os
import shutil
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

import tiny_dlmver2 as dlm


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "group_modelview_v2_manifest.csv"


def read_manifest():
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ManifestWorkflowTests(unittest.TestCase):
    def test_prepared_manifest_integrity_and_split_disjointness(self):
        data = dlm.prepare_manifest(str(MANIFEST), dlm.DataSettings(min_lines=1))
        self.assertEqual(data.split_counts, {"train": 30338, "dev": 1686, "test": 1686})
        self.assertEqual(len({row["row_id"] for row in data.train_records + data.val_records + data.test_records}), 33710)
        self.assertFalse(set(data.train_lines) & set(data.val_lines))
        self.assertFalse(set(data.train_lines) & set(data.test_lines))
        self.assertFalse(set(data.val_lines) & set(data.test_lines))
        self.assertEqual(data.manifest_sha256, dlm.file_digest(str(MANIFEST)))

    def test_vocabulary_uses_train_only_and_unknown_characters_map_to_unk(self):
        symbols = dlm.build_symbols(["train text"])
        stoi = {symbol: index for index, symbol in enumerate(symbols)}
        self.assertNotIn("Ω", symbols)
        encoded = dlm.encode_lines(["Ω unseen"], stoi, 16)
        self.assertEqual(int(encoded[0, 0]), dlm.UNK_ID)

    def test_test_records_are_selected_only_for_test_mode(self):
        data = dlm.prepare_manifest(str(MANIFEST), dlm.DataSettings(min_lines=1))
        dev = dlm.evaluation_records(data, "dev")
        test = dlm.evaluation_records(data, "test")
        self.assertEqual(dev, data.val_records)
        self.assertEqual(test, data.test_records)
        self.assertNotEqual({row["row_id"] for row in dev}, {row["row_id"] for row in test})

    def test_test_content_cannot_change_train_dev_selection_data(self):
        with tempfile.TemporaryDirectory() as directory:
            changed_path = Path(directory) / "manifest.csv"
            with MANIFEST.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            original = dlm.prepare_manifest(str(MANIFEST), dlm.DataSettings(min_lines=1))
            target = next(row for row in rows if row["split"] == "test")
            target["text"] = target["text"] + " Ω"
            target["effective_model_view_sha256"] = hashlib.sha256(target["text"][:64].encode()).hexdigest()
            with changed_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            changed = dlm.prepare_manifest(str(changed_path), dlm.DataSettings(min_lines=1))
            self.assertNotEqual(original.manifest_sha256, changed.manifest_sha256)
            self.assertEqual(original.train_lines, changed.train_lines)
            self.assertEqual(original.val_lines, changed.val_lines)
            self.assertEqual(dlm.build_symbols(original.train_lines), dlm.build_symbols(changed.train_lines))
            self.assertEqual(original.split_digests["dev"], changed.split_digests["dev"])

    def test_manifest_hash_is_checkpoint_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            data = dlm.prepare_manifest(str(MANIFEST), dlm.DataSettings(min_lines=1))
            symbols = dlm.build_symbols(data.train_lines)
            config = dlm.ModelConfig(vocab_size=len(symbols), seq_len=8, hidden_size=8, num_heads=2, num_layers=1, dropout=0.0)
            model = dlm.TinyDLM(config)
            args = Namespace(seed=13)
            dlm.save_checkpoint(str(checkpoint), model, config, symbols, dlm.DataSettings(min_lines=1), data, args, 1, {"dev_weighted_loss": 1.0}, 8)
            _, state = dlm.load_checkpoint(str(checkpoint), torch.device("cpu"))
            self.assertEqual(state["manifest_sha256"], data.manifest_sha256)
            self.assertEqual(state["split_digests"], data.split_digests)
            with MANIFEST.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            changed_row = next(row for row in rows if row["split"] == "test")
            changed_row["text"] += " Ω"
            changed_row["effective_model_view_sha256"] = hashlib.sha256(changed_row["text"][:64].encode()).hexdigest()
            changed_manifest = Path(directory) / "changed.csv"
            with changed_manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            args = Namespace(checkpoint=str(checkpoint), device="cpu", manifest=str(changed_manifest), data=None, variants_file=None)
            with self.assertRaisesRegex(ValueError, "manifest hash differs"):
                dlm.build_context(args, True)


    def test_parent_groups_cannot_cross_splits(self):
        data = dlm.prepare_manifest(str(MANIFEST), dlm.DataSettings(min_lines=1))
        splits = {}
        for row in data.train_records + data.val_records + data.test_records:
            key = (row["source_corpus"], row["source_group_id"])
            splits.setdefault(key, set()).add(row["split"])
        self.assertTrue(all(len(value) == 1 for value in splits.values()))

    def test_effective_model_views_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = read_manifest()
            train = next(row for row in rows if row["split"] == "train")
            test = next(row for row in rows if row["split"] == "test")
            train["text"] = "Z" * 64 + "train suffix"
            train["effective_model_view_sha256"] = hashlib.sha256(train["text"][:64].encode()).hexdigest()
            test["text"] = "Z" * 64 + "different suffix"
            test["effective_model_view_sha256"] = hashlib.sha256(test["text"][:64].encode()).hexdigest()
            target = Path(directory) / "collision.csv"
            with target.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "duplicate effective model view"):
                dlm.prepare_manifest(str(target), dlm.DataSettings(min_lines=1))

    def test_parent_group_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = read_manifest()
            train = next(row for row in rows if row["source_corpus"] == "IndicCorpV2" and row["split"] == "train")
            test = next(row for row in rows if row["source_corpus"] == "IndicCorpV2" and row["split"] == "test")
            test["source_group_id"] = train["source_group_id"]
            target = Path(directory) / "group.csv"
            with target.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "source group appears in multiple splits"):
                dlm.prepare_manifest(str(target), dlm.DataSettings(min_lines=1))


    def test_dev_grid_is_explicitly_dev_only(self):
        script = (ROOT / "scripts" / "run_dev_grid.py").read_text(encoding="utf-8")
        position = script.index("--eval-split")
        setting = script[position:position + 45]
        self.assertIn("dev", setting)
        self.assertNotIn("test", setting)

    def test_real_benchmark_cannot_fall_back_to_legacy_split(self):
        args = Namespace(manifest=None, data=None, real_benchmark=True)
        with self.assertRaisesRegex(ValueError, "requires --manifest"):
            dlm.load_prepared_data(args, dlm.DataSettings(min_lines=1))
        legacy = dlm.PreparedData(["train line"], ["validation line"], 2, 2, "digest")
        with self.assertRaisesRegex(ValueError, "test benchmark requires manifest"):
            dlm.evaluation_records(legacy, "test")


if __name__ == "__main__":
    unittest.main()

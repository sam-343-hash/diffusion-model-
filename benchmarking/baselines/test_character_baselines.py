import unittest
import json
import tempfile
from pathlib import Path

from character_baselines import BidirectionalCharacterNGram, CharacterNGram, MASK, load_alpha_map


class CharacterBaselineTests(unittest.TestCase):
    def test_unigram_uses_training_only(self):
        model = CharacterNGram(1).fit(["aaab"])
        self.assertEqual(model.predict([MASK], 0), "a")

    def test_left_ngram_backs_off_when_context_is_masked(self):
        model = CharacterNGram(2).fit(["ab", "ac"])
        self.assertEqual(model.predict([MASK, MASK], 1), "a")

    def test_right_context_changes_bidirectional_prediction(self):
        model = BidirectionalCharacterNGram(2).fit(["ax", "by", "by"])
        self.assertEqual(model.predict([MASK, "y"], 0), "b")

    def test_empty_training_is_rejected(self):
        with self.assertRaises(ValueError):
            CharacterNGram(3).fit([])

    def test_alpha_map_reads_tuner_output_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            names = [f"char_{n}gram" for n in (1, 2, 3, 5)] + [f"char_{n}gram_bidir" for n in (2, 3, 5)]
            path.write_text(json.dumps({"selected_alpha_by_model": {name: 0.01 for name in names}}))
            self.assertEqual(load_alpha_map(path)["char_5gram_bidir"], 0.01)


if __name__ == "__main__":
    unittest.main()

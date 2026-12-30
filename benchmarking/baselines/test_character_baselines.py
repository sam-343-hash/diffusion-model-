import unittest
import json
import tempfile
from pathlib import Path

from character_baselines import BidirectionalCharacterNGram, CharacterNGram, MASK, corrupt_view, load_alpha_map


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

    def test_hidden_target_value_cannot_change_prediction(self):
        model = BidirectionalCharacterNGram(3).fit(["abc", "bbc", "abc"])
        corrupted_left = corrupt_view("abc", [1])
        corrupted_right = corrupt_view("axc", [1])
        self.assertEqual(corrupted_left, corrupted_right)
        self.assertEqual(model.predict(corrupted_left, 1), model.predict(corrupted_right, 1))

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

import unittest

from character_baselines import CharacterNGram, MASK


class CharacterBaselineTests(unittest.TestCase):
    def test_unigram_uses_training_only_and_smoothing(self):
        model = CharacterNGram(1, alpha=0.1).fit(["aaab"])
        self.assertEqual(model.predict([MASK], 0), "a")

    def test_bigram_backs_off_when_context_is_masked(self):
        model = CharacterNGram(2, alpha=0.1).fit(["ab", "ac"])
        self.assertEqual(model.predict([MASK, MASK], 1), "a")

    def test_context_prediction_uses_training_counts(self):
        model = CharacterNGram(2, alpha=0.1).fit(["ab", "ab", "ac"])
        self.assertEqual(model.predict(["a", MASK], 1), "b")

    def test_empty_training_is_rejected(self):
        with self.assertRaises(ValueError):
            CharacterNGram(3).fit([])


if __name__ == "__main__":
    unittest.main()

import unittest

from character_baselines import BidirectionalCharacterNGram, CharacterNGram, MASK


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


if __name__ == "__main__":
    unittest.main()

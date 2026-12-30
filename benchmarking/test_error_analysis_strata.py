import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from error_analysis_strata import features, frequency_bucket, word_boundary


class ErrorAnalysisStrataTests(unittest.TestCase):
    def test_frequency_and_word_boundary_buckets(self):
        self.assertEqual(frequency_bucket(0), "unseen")
        self.assertEqual(frequency_bucket(1), "1")
        self.assertEqual(frequency_bucket(5), "2-5")
        self.assertEqual(word_boundary("राम घर", 0), "word_initial")
        self.assertEqual(word_boundary("राम घर", 2), "word_final")
        self.assertEqual(word_boundary("राम घर", 3), "whitespace")

    def test_context_and_mask_features_stop_at_masked_positions(self):
        result = features("abcdefghi", 4, {0, 4, 6, 7}, {ch: 10 for ch in "abcdefghi"})
        self.assertEqual(result["left_visible_context"], "3")
        self.assertEqual(result["right_visible_context"], "1")
        self.assertEqual(result["local_mask_density"], "3-5")
        self.assertEqual(result["masked_span_length"], "1")


if __name__ == "__main__":
    unittest.main()

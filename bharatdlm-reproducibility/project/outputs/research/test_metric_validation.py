import unittest

from metric_validation import auc, calibration, decile_accuracy, error_detection_metrics


class MetricValidationTests(unittest.TestCase):
    def test_auc_ties_use_half_credit(self):
        self.assertAlmostEqual(auc([0.5, 0.5, 0.9, 0.1], [1, 0, 1, 0]), 0.875)

    def test_auroc_is_undefined_for_one_class(self):
        self.assertTrue(__import__("math").isnan(auc([0.1, 0.9], [1, 1])))

    def test_deciles_have_deterministic_tie_order(self):
        self.assertEqual(decile_accuracy([0.5] * 10, [0, 1] * 5, True), 0.0)
        self.assertEqual(decile_accuracy([0.5] * 10, [0, 1] * 5, False), 1.0)

    def test_ece_and_brier_correctness_target(self):
        ece, brier, entries = calibration([0.9, 0.1], [1, 0], bins=10)
        self.assertAlmostEqual(ece, 0.1)
        self.assertAlmostEqual(brier, 0.01)
        self.assertEqual(sum(row[1] for row in entries), 2)

    def test_error_scores_and_labels_are_both_inverted(self):
        area, ap = error_detection_metrics([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0])
        self.assertAlmostEqual(area, 0.75)
        self.assertAlmostEqual(ap, 0.8333333333333333)

    def test_error_detection_handles_empty_positive_class(self):
        area, ap = error_detection_metrics([0.2, 0.8], [1, 1])
        self.assertTrue(__import__("math").isnan(area))
        self.assertTrue(__import__("math").isnan(ap))


if __name__ == "__main__":
    unittest.main()

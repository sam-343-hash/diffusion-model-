import unittest

from metric_validation import auc, calibration, decile_accuracy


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


if __name__ == "__main__":
    unittest.main()

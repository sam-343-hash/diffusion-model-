import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
sys.path.insert(0, str(Path(__file__).parent / "baselines"))

from cluster_bootstrap_baselines import bootstrap
from compare_all_masks import paired_record_difference
import numpy as np


class ClusterBootstrapTests(unittest.TestCase):
    def test_cluster_sampler_preserves_cluster_records_and_is_reproducible(self):
        records = [
            {"record_id": "a1", "source_corpus": "A", "cluster_id": "A:g1", "difference": 0.0,
             "baseline_correct": 1, "bharatdlm_correct": 1, "positions": 1},
            {"record_id": "a2", "source_corpus": "A", "cluster_id": "A:g1", "difference": 1.0,
             "baseline_correct": 2, "bharatdlm_correct": 0, "positions": 2},
            {"record_id": "b1", "source_corpus": "A", "cluster_id": "A:g2", "difference": -1.0,
             "baseline_correct": 0, "bharatdlm_correct": 1, "positions": 1},
            {"record_id": "c1", "source_corpus": "B", "cluster_id": "B:g1", "difference": 0.5,
             "baseline_correct": 2, "bharatdlm_correct": 1, "positions": 2},
        ]
        first = bootstrap(records, 200, np.random.default_rng(71))
        second = bootstrap(records, 200, np.random.default_rng(71))
        self.assertEqual(first, second)
        self.assertEqual(first["records"], 4)
        self.assertEqual(first["clusters"], 3)
        self.assertAlmostEqual(first["mean_record_paired_difference"], 0.125)
        self.assertEqual(first["source_differences"]["A"]["cluster_sizes"], [1, 2])
        self.assertEqual(first["source_differences"]["B"]["clusters"], 1)

    def test_paired_difference_uses_matched_correct_counts(self):
        self.assertAlmostEqual(paired_record_difference(7, 3, 10), 0.4)
        with self.assertRaises(ValueError):
            paired_record_difference(2, 1, 0)


if __name__ == "__main__":
    unittest.main()

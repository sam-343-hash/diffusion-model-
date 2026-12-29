import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "source_group_bootstrap.py"
SPEC = importlib.util.spec_from_file_location("source_group_bootstrap", SCRIPT)
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


class SourceGroupBootstrapTests(unittest.TestCase):
    def test_sampler_keeps_clusters_whole_and_stratified(self):
        records = ["a1", "a2", "b1", "c1", "c2"]
        corpus = {"a1": "A", "a2": "A", "b1": "A", "c1": "B", "c2": "B"}
        group = {"a1": "g1", "a2": "g1", "b1": "g2", "c1": "g3", "c2": "g3"}
        samples = bootstrap.cluster_samples(records, corpus, group, __import__("numpy").random.default_rng(9))
        self.assertEqual(len(samples), 2)
        selected_a = samples[0]
        self.assertEqual(selected_a.count("a1"), selected_a.count("a2"))
        self.assertGreaterEqual(len(selected_a), 2)
        self.assertLessEqual(len(selected_a), 4)
        self.assertTrue(all(record in {"a1", "a2", "b1"} for record in selected_a))
        self.assertTrue(all(record in {"c1", "c2"} for record in samples[1]))

    def test_paired_difference_aggregation_averages_cells_per_record(self):
        cells = [(13, 202), (13, 303)]
        table = {}
        for cell, baseline, cgr, base_correct, cgr_correct in [
            (cells[0], 0.0, 1.0, 1, 2),
            (cells[1], 0.5, 0.0, 2, 1),
        ]:
            table[(cell, "r1")] = {
                "baseline": {"macro_accuracy": str(baseline), "correct_masked_characters": str(base_correct), "scored_masked_characters": "4"},
                "cgr_token_entropy": {"macro_accuracy": str(cgr), "correct_masked_characters": str(cgr_correct), "scored_masked_characters": "4"},
                **{method: {"macro_accuracy": str(baseline), "correct_masked_characters": str(base_correct), "scored_masked_characters": "4"} for method in bootstrap.METHODS if method != "cgr_token_entropy"},
            }
        manifest = {"r1": {}}
        _, macro, _, _ = bootstrap.aggregate_grid(table, cells, manifest, "macro", expected_records=1)
        self.assertEqual(macro["cgr_token_entropy"]["r1"], 0.25)
        _, _, numerator, denominator = bootstrap.aggregate_grid(table, cells, manifest, "micro", expected_records=1)
        self.assertEqual(numerator["cgr_token_entropy"]["r1"], 0)
        self.assertEqual(denominator["cgr_token_entropy"]["r1"], 8)

    def test_cluster_interval_is_reproducible(self):
        values = {"r1": 1.0, "r2": 0.0, "r3": -0.5}
        corpus = {"r1": "A", "r2": "A", "r3": "B"}
        groups = {"r1": "g1", "r2": "g1", "r3": "g2"}
        first = bootstrap.percentile_bootstrap(values, corpus, groups, 77, 300)
        second = bootstrap.percentile_bootstrap(values, corpus, groups, 77, 300)
        self.assertEqual(first, second)
        self.assertEqual(first[0], sum(values.values()) / len(values))


if __name__ == "__main__":
    unittest.main()

import importlib.util
import math
import unittest
from pathlib import Path

import torch
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "v3_mask_robustness" / "tiny_dlmver2.py"
SPEC = importlib.util.spec_from_file_location("bharatdlm_audit_target", SOURCE)
dlm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dlm)


class ControlledModel(torch.nn.Module):
    def forward(self, batch):
        batch_size, length = batch.shape
        logits = torch.full((batch_size, length, 7), -100.0)
        for row_index, row in enumerate(batch.tolist()):
            hidden = {position for position, token in enumerate(row) if token == dlm.MASK_ID}
            if hidden == {1}:
                probabilities = {1: (4, 0.8), 2: (5, 0.6)}
            elif hidden == {2}:
                probabilities = {1: (4, 0.9), 2: (5, 0.7)}
            elif hidden == {1, 2}:
                probabilities = {1: (4, 0.4), 2: (5, 0.5)}
            else:
                probabilities = {1: (4, 0.5), 2: (5, 0.5)}
            for position in range(length):
                target_id, probability = probabilities.get(position, (4, 0.5))
                alternatives = [index for index in range(3, 7) if index != target_id]
                logits[row_index, position, target_id] = math.log(probability)
                for alternative in alternatives:
                    logits[row_index, position, alternative] = math.log((1.0 - probability) / len(alternatives))
        return logits


class WordCGRScoringTests(unittest.TestCase):
    def setUp(self):
        symbols = ["<pad>", "<mask>", "<unk>", " ", "a", "b", "c"]
        self.sampler = dlm.DiffusionSampler(ControlledModel(), torch.device("cpu"), symbols, [False] * len(symbols), {})
        self.tokens = torch.tensor([3, 4, 5, 3], dtype=torch.long)
        self.token_list = [3, 4, 5, 3]
        self.units = [dlm.Unit((1, 2), (1, 3))]
        self.counter = dlm.EvaluationCounter()

    def config(self, source):
        return dlm.SamplerConfig(name=source, unit="word", confidence_source=source)

    def test_probed_score_is_minimum_of_separately_hidden_character_probabilities(self):
        scores = self.sampler.probe_confidences(self.units, self.tokens, self.token_list, self.config("probed"), self.counter)
        self.assertAlmostEqual(scores[0], 0.7, places=5)
        self.assertEqual(self.counter.sequence_evaluations, 2)

    def test_joint_score_is_product_under_jointly_hidden_word(self):
        scores = self.sampler.probe_confidences(self.units, self.tokens, self.token_list, self.config("probed_joint"), self.counter)
        self.assertAlmostEqual(scores[0], 0.2, places=5)
        self.assertEqual(self.counter.sequence_evaluations, 1)

    def test_scores_are_deliberately_distinct_and_joint_is_not_a_shared_path_alias(self):
        separate = self.sampler.probe_confidences(self.units, self.tokens, self.token_list, self.config("probed"), dlm.EvaluationCounter())[0]
        joint = self.sampler.probe_confidences(self.units, self.tokens, self.token_list, self.config("probed_joint"), dlm.EvaluationCounter())[0]
        self.assertGreater(separate, joint)

    def test_distinct_probe_scores_can_reverse_the_selected_word(self):
        units = [dlm.Unit((1,), (1, 2)), dlm.Unit((2,), (2, 3))]
        probed_config = dlm.replace(self.config("probed"), selection="threshold", threshold=0.4, budget=1, probe_fraction=1.0)
        joint_config = dlm.replace(self.config("probed_joint"), selection="threshold", threshold=0.4, budget=1, probe_fraction=1.0)
        args = (probed_config, 0, self.tokens, self.token_list, [True] * 4, [0] * 4,
                [0.2] * 4, [0.2] * 4, dlm.EvaluationCounter(), __import__("random").Random(0), None)
        with patch.object(self.sampler, "build_units", return_value=units), patch.object(self.sampler, "probe_confidences", return_value=[0.1, 0.2]):
            separate_selected = self.sampler.select_units(*args)
        joint_args = (joint_config,) + args[1:]
        with patch.object(self.sampler, "build_units", return_value=units), patch.object(self.sampler, "probe_confidences", return_value=[0.3, 0.05]):
            joint_selected = self.sampler.select_units(*joint_args)
        self.assertEqual([unit.positions for unit in separate_selected], [(1,)])
        self.assertEqual([unit.positions for unit in joint_selected], [(2,)])


if __name__ == "__main__":
    unittest.main()

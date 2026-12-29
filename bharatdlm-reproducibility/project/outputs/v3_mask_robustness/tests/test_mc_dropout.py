import unittest

import torch
from torch import nn

import tiny_dlmver2 as dlm


class MCDropoutControlTests(unittest.TestCase):
    def make_sampler(self):
        symbols = ["<pad>", "<mask>", "<unk>", "क", "ख", "ग", "घ", "ङ"]
        config = dlm.ModelConfig(vocab_size=len(symbols), seq_len=8, hidden_size=8, num_heads=2, num_layers=1, dropout=0.5)
        model = dlm.TinyDLM(config)
        sampler = dlm.DiffusionSampler(model, torch.device("cpu"), symbols, dlm.build_word_flags(symbols), {})
        dropout = next(module for module in model.modules() if isinstance(module, nn.Dropout))
        dropout.train(True)
        return sampler, model

    def test_exact_budget_output_context_no_remask_and_dropout_restore(self):
        sampler, model = self.make_sampler()
        reference = torch.tensor([3, 4, 5, 6, 7, 3, 4, 5])
        generated = torch.tensor([False, False, True, True, True, True, False, False])
        baseline_state = [module.training for module in model.modules()]
        observed = {"calls": 0, "sequences": 0}

        def hook(module, inputs, output):
            observed["calls"] += 1
            observed["sequences"] += inputs[0].size(0)

        handle = model.register_forward_hook(hook)
        result = sampler.generate_mc_dropout(reference, generated, dlm.SamplerConfig(name="mc", steps=4, selection="none"), 8, seed=12345)
        handle.remove()
        self.assertEqual(result.sequence_evaluations, 8)
        self.assertEqual(result.target_sequence_evaluations, 8)
        self.assertEqual(result.sequence_evaluations - result.target_sequence_evaluations, 0)
        self.assertEqual(observed, {"calls": 8, "sequences": 8})
        self.assertEqual(len(result.tokens), len(reference))
        self.assertEqual(result.active_steps, 4)
        self.assertEqual(result.stochastic_repeats_per_step, "2,2,2,2")
        self.assertEqual(result.units_remasked, 0)
        self.assertEqual(result.positions_remasked, 0)
        self.assertTrue(all(value == 0 for value in result.remask_counts))
        self.assertTrue(all(result.tokens[position] == int(reference[position]) for position in (0, 1, 6, 7)))
        self.assertTrue(all(result.tokens[position] not in (dlm.PAD_ID, dlm.MASK_ID, dlm.UNK_ID) for position in (2, 3, 4, 5)))
        self.assertGreater(result.dropout_probability_variance, 0.0)
        self.assertEqual(baseline_state, [module.training for module in model.modules()])

    def test_seeded_mc_dropout_is_deterministic(self):
        sampler, _ = self.make_sampler()
        reference = torch.tensor([3, 4, 5, 6, 7, 3, 4, 5])
        generated = torch.tensor([False, False, True, True, True, True, False, False])
        config = dlm.SamplerConfig(name="mc", steps=4, selection="none")
        first = sampler.generate_mc_dropout(reference, generated, config, 8, seed=24680)
        second = sampler.generate_mc_dropout(reference, generated, config, 8, seed=24680)
        self.assertEqual(first.tokens, second.tokens)
        for position in (2, 3, 4, 5):
            self.assertEqual(first.first_probability[position], second.first_probability[position])
            self.assertEqual(first.final_true_probability[position], second.final_true_probability[position])
        self.assertEqual(first.stochastic_repeats_per_step, second.stochastic_repeats_per_step)

    def test_budget_below_two_fails_instead_of_idle_padding(self):
        sampler, _ = self.make_sampler()
        reference = torch.tensor([3, 4, 5, 6, 7, 3, 4, 5])
        generated = torch.tensor([False, False, True, True, True, True, False, False])
        with self.assertRaisesRegex(RuntimeError, "at least two productive"):
            sampler.generate_mc_dropout(reference, generated, dlm.SamplerConfig(name="mc", steps=4, selection="none"), 1, seed=1)

    def test_record_id_mask_generation_is_order_independent(self):
        scorable = torch.tensor([True, True, True, True, True, True, True, True])
        first = dlm.choose_generated_mask(scorable, 0.5, 202, "record:alpha")
        reordered = dlm.choose_generated_mask(scorable, 0.5, 202, "record:alpha")
        other_record = dlm.choose_generated_mask(scorable, 0.5, 202, "record:beta")
        self.assertTrue(torch.equal(first, reordered))
        self.assertFalse(torch.equal(first, other_record))


if __name__ == "__main__":
    unittest.main()

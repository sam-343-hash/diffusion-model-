import subprocess
import sys
import unittest
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[1]


class LocalCheckpointReconstructionTests(unittest.TestCase):
    def test_checkpoint_vocabulary_matches_model_dimensions(self):
        state = torch.load(PROJECT / "models" / "seed13.pt", map_location="cpu", weights_only=True)
        vocabulary_size = len(state["symbols"])
        self.assertEqual(vocabulary_size, state["model_config"]["vocab_size"])
        self.assertEqual(state["model_state"]["token_embedding.weight"].shape[0], vocabulary_size)
        self.assertEqual(state["model_state"]["output.weight"].shape[0], vocabulary_size)
        self.assertEqual(state["model_state"]["output.bias"].shape[0], vocabulary_size)
        self.assertEqual(vocabulary_size - dlm_special_count(), 290)

    def test_saved_checkpoint_reconstructs_a_masked_hindi_span(self):
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT / "scripts" / "reconstruct.py"),
                "--checkpoint",
                str(PROJECT / "models" / "seed13.pt"),
                "--device",
                "cpu",
                "--text",
                "भारत की राजधानी दिल्ली है।",
                "--mask-start",
                "8",
                "--mask-end",
                "15",
                "--denoise-steps",
                "16",
                "--seed",
                "13",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=PROJECT,
        )
        self.assertIn("Masked: भारत की □□□□□□□ दिल्ली है।", result.stdout)
        self.assertIn("Reconstructed: ", result.stdout)
        self.assertIn("[network_calls=", result.stdout)
        self.assertNotIn("Traceback", result.stderr)


def dlm_special_count():
    return 3


if __name__ == "__main__":
    unittest.main()

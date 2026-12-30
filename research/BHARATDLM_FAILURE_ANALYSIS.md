# BharatDLM performance limitation analysis

## What the evidence establishes

The existing model is a small character-level masked denoiser with a 64-codepoint view, absolute position embeddings, two bidirectional Transformer encoder layers (64 hidden units, four attention heads), and a training vocabulary built only from characters observed in the train split. The saved checkpoints contain 293 codepoint classes and about 0.14 million parameters. Checkpoint metadata records 3,000 optimization steps with batch size 8; the V2 logs show best development masked accuracy around 18.1% for seed 13, 18.1% for seed 21, and 17.9% for seed 42. Development weighted loss improves through the final logged steps; the logs do not establish overfitting.

On the five matched test masks, the simple bidirectional 5-gram reaches 33.97% mean pooled masked-character accuracy and 34.34% mean record-macro accuracy, versus 18.02% and 17.90% for BharatDLM's first-commit predictions. Because the n-gram sees only local adjacent context while the denoiser can attend across its 64-position input, this gap is a strong baseline warning, not an architecture-controlled causal result.

## Three plausible contributors, ranked as hypotheses

1. **A very small optimization budget.** Training used 3,000 updates with batches sampled with replacement from 30,338 training records. The checkpoint records batch size 8, or about 24,000 sampled row draws (0.79 dataset-size equivalents), not 3,000 full epochs. The best development losses continue to improve or nearly flatten late in the schedule. This makes insufficient optimization plausible, but the record is not enough to establish that longer training fixes the gap.
2. **A representation/task mismatch.** One Unicode code point is treated as one model token and a 64-codepoint prefix is the entire context. Devanagari orthographic units span multiple codepoints, and codepoint prediction may distribute probability across several valid marks or conjunct components. The strong count baselines show substantial local regularity. Saved artifacts do not include controlled grapheme/akshara comparisons, so this remains a testable hypothesis.
3. **Noise and objective mismatch across mask rates.** Each training example samples a mask rate uniformly from a lower bound to 1, forces at least one target, and applies inverse-rate weighting to masked cross-entropy. The held-out benchmark uses its fixed mask protocol and evaluates first commits. This may leave a train/evaluation mismatch or high-variance gradient weighting. Existing logs do not isolate this factor.

## Checks that do not support stronger claims

The vocabulary is built from train characters, so every output class is observed at least once in training; the current evidence does not show dead output classes. Test characters outside that vocabulary may map to UNK, which should be measured by character and source in a controlled follow-up. The model truncates to 64 codepoints, but the baselines use the same view, so truncation cannot explain their matched-view gap by itself. Validation loss decreases late in training; saved evidence does not establish overfitting. There is no controlled loss-weighting, mask-rate, context-length, Unicode-unit, or compute-budget ablation.

## Recommendation

Keep BharatDLM as a research prototype and comparison point, not as a usable Hindi/Hinglish reconstruction model. Do not replace it solely on this result: the n-gram comparison is not capacity- or context-matched. The next study should test Unicode representation and training-mask design under a preregistered, dev-tuned, record/source-group-safe comparison before committing to a larger model.

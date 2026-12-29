# Experiment protocol and execution record

## Frozen corpus and split

The experiment used `data/combined_train_dev_test_manifest.csv` as its sole split source. The manifest SHA-256 is `99936ef85925f1d1b3553427d801f87d394d6696835c5b1dfe7d50593d9f0592`. Exact normalized text is unique across all 33,733 records. Training used 30,359 train records; best-checkpoint selection and threshold/budget tuning used dev only (1,686 records); final evaluation used the held-out test only (1,688 records). Each split contains both source corpora.

## Model and training

The model is a small character-level masked denoiser, not a reproduction of LLaDA, iLLaDA, SEDD, or a subword diffusion language model. Sequence length was 64. All seeds used the same vocabulary built from train records only and the same data split. Three independent fresh initializations were trained: 13, 21, and 42. Each ran 3,000 steps with batch size 8, hidden size 64, four attention heads, two layers, dropout 0.1, AdamW learning rate 0.0003, warmup 100, and gradient clipping 1.0. Checkpoints were selected by dev weighted loss; no test metric was used for selection.

## Dev configuration selection

A grid tested thresholds 0.2, 0.4, 0.6, 0.8 and budgets 1, 2, 4, with six non-variant CGR methods and random-remasking and forward-call-matched controls. The grid used the seed-13 3,000-step checkpoint, 24 balanced dev records (12 per source), and mask seeds 101, 202, and 303. The post-grid selection rule maximized mean masked-character accuracy; ties were resolved by lower mean sequence evaluations, then lower calls, then fewer remasked positions. The selected shared setting was threshold 0.4, budget 4. All 12 grid configurations tied in mean masked-character accuracy (0.1775503); the selection is therefore a cost tie-break, not an observed accuracy gain. Detailed results are in `DEV_GRID_CONFIGS.csv` and `DEV_SELECTION.csv`.

## Methods and controls

Every final test item was evaluated with baseline generation and six implemented non-variant methods: token stored confidence, word stored confidence, token entropy, token probed confidence, word probed confidence, and word joint probed confidence. Each CGR method was paired with a random-remasking control and a forward-call-matched control with idle padding. Random controls matched parent remasking-unit counts per step; random word selection can touch a different number of character positions because word lengths differ. Forward-call controls matched actual network-call counts exactly. Hook counters verified actual model invocations and sequence evaluations. Equal network-call counts do not imply equal FLOPs or equal sequence evaluations; token-probed CGR batches more sequences per call than the idle-padded control.

## Final test evaluation

All 1,688 test records were run for each of the three checkpoints using the frozen dev setting and the same deterministic mask manifest (mask seed 101). The mask manifest was saved separately for every run and compared across seeds. Paired bootstrap confidence intervals use the test record as the resampling unit (2,000 resamples); comparisons and confidence analyses are saved per training seed. Training-seed variability is reported separately in `test_results/test_seed_aggregate.csv`.

One final mask seed was used because the machine had no usable GPU; the 100-record pilot predicted a multi-hour CPU burden for three full mask seeds. The mask seed is independent of all training seeds and common to every method. The earlier 12-item test pilot used mask seeds 101, 202, and 303 with the initial default threshold/budget strictly to verify test-path execution; those results were not used for tuning or the final report.

## Variant-aware method

The general Aksharantar card was reviewed, but row-level source/split/license records were not verified and the corpus was not downloaded. No variant lexicon was built, and `cgr_word_probed_joint_variant` was not run. H-B is untested. Even if added, the existing per-character product is only a factorized approximation, not a complete-word probability sum.

## Integrity and validation

Six manifest/vocabulary/checkpoint/selection safeguards passed. The existing synthetic smoke and compute-hook test also passed; its outputs are under `logs/smoke_verified/` and are software-only. Full benchmark outputs carry stable record IDs, source labels, identical mask positions across methods/seeds, observed-hook counts, and explicit separate network-call and sequence-evaluation counts.

# Corrected experiment protocol

## Split and leakage controls

The frozen data source is `data/group_modelview_v2_manifest.csv` (SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`). The manifest contains 30,338 train, 1,686 dev, and 1,686 test records. IndicCorpV2 records from one source filename and original source line are indivisible; PHINC rows are individual groups. Duplicate full texts and duplicate model inputs (`NFC(text)[:64]`) were removed deterministically before assignment. Validation rejects non-NFC text, duplicate IDs/text/model views, cross-split groups, missing sources, invalid counts, and mismatched effective-input digests.

Only train records create the character vocabulary. Dev selects checkpoints and remasking settings. Test is selected only for the final benchmark; test rows do not influence vocabulary, training, dev selection, or the grid.

## Model and training

The prototype is a 0.14M-parameter character-level masked denoiser with sequence length 64; it is not a reproduction of LLaDA, iLLaDA, SEDD, or a subword diffusion model. Three independent models were freshly trained with seeds 13, 21, and 42, each for 3,000 steps, batch size 8, hidden size 64, four heads, two layers, dropout 0.1, AdamW learning rate 0.0003, warmup 100, and gradient clipping 1.0. Checkpoints were selected by dev weighted loss. No old checkpoint was reused. Checkpoint state binds the manifest digest, record split digests, source-group split digests, preprocessing/split settings, and train-only vocabulary digest.

## Dev tuning

The 12-configuration grid used seed 13's checkpoint, 24 balanced dev records (12 per source), and mask seeds 101, 202, and 303. It compared six non-variant CGR methods with random-remasking and forward-call-matched controls over thresholds 0.2, 0.4, 0.6, 0.8 and budgets 1, 2, 4. The rule was to maximize average macro masked-character accuracy across the six CGR methods, then prefer fewer mean sequence evaluations, fewer calls, lower threshold, and lower budget. The frozen choice was threshold 0.4, budget 1. The top accuracy was 0.1783770 (macro) and 0.1812490 (pooled micro); settings tied across thresholds for budget 1, with threshold 0.4 using fewer sequence evaluations than threshold 0.2. Full grid results are in `reports/DEV_GRID_CONFIGS.csv`.

## Final methods and metrics

Each checkpoint evaluated all 1,686 test records, with the same record order and mask seed 101. Baseline generation and six applicable non-variant methods ran: token stored, word stored, token entropy, token probed, word probed, and word joint probed. Each method had a random-remasking control and a forward-call-matched control. H-B/variant-aware generation was not run because row-level source/split/license metadata for a suitable variant lexicon was not verified.

`macro_accuracy` is the unweighted mean of each record's masked-character accuracy. `micro_accuracy` pools correct masked characters across all scored positions. Both are written to summary CSVs and reported separately. Paired bootstrap intervals resample test records (2,000 resamples) and do not capture training-seed variance; sample standard deviations across the three fresh training seeds are reported separately. Only one final mask seed was used due CPU runtime.

The forward-call-matched control uses idle padded model calls when needed. It is matched on forward-call counts only; network calls, sequence evaluations, idle evaluations, and wall time are reported separately. No claim of FLOP or sequence-evaluation matching is made. Hooks verified each model invocation. Random-remasking controls match remasked unit counts; word lengths can yield different character-position totals.

## Pilot and safeguard status

A corrected-manifest pilot trained 100 steps with seed 13, then evaluated a balanced 12-record subset across both sources, three mask seeds, six CGR methods, and both controls. Pilot output is under `logs/pilot/`; it is procedural validation, not the headline research estimate. Ten manifest/checkpoint/dev-only safeguards passed, and the synthetic smoke test passed as software validation only.

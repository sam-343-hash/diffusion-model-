# Exploratory masked-character baseline comparison

The final count-model settings were selected only on the frozen dev mask-202 set from alpha `{0.01, 0.1, 1.0}`, maximizing the unweighted mean of PHINC and IndicCorpV2 dev accuracy (ties to smaller alpha). Every order selected alpha 0.01. Experiment `char-ngram-mask202-tuned-6f039d8` then refit counts on the corrected 30,338-record train split and evaluated the frozen mask-202 positions for 1,686 test records. All methods have identical 47,193 `(record_id, position)` targets. The manifest SHA-256 is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.

| Method | Correct / positions | Micro accuracy | Record macro | Source macro |
|---|---:|---:|---:|---:|
| Always space | 8,342 / 47,193 | 17.676% | 17.463% | 17.327% |
| Character unigram / majority | 8,342 / 47,193 | 17.676% | 17.463% | 17.327% |
| Character bigram | 10,174 / 47,193 | 21.558% | 21.469% | 21.237% |
| Character trigram | 11,443 / 47,193 | 24.247% | 24.256% | 24.037% |
| Character 5-gram | 12,278 / 47,193 | 26.017% | 26.179% | 25.939% |
| Bidirectional character bigram | 12,422 / 47,193 | 26.322% | 26.265% | 25.855% |
| Bidirectional character trigram | 14,915 / 47,193 | 31.604% | 31.753% | 31.356% |
| Bidirectional character 5-gram | 16,066 / 47,193 | 34.043% | 34.426% | 34.025% |
| Saved BharatDLM baseline, first-commit correctness | 8,601 / 47,193 | 18.225% | 18.095% | 18.033% |

Per-source paired counts and discordances are in `benchmarking/results/char-ngram-mask202-tuned-6f039d8/paired_comparison.csv`; per-record macro results are in `record_macro_metrics.csv`; exact baseline predictions and target positions are in `metrics_predictions.csv`. Training-view vocabulary (271 observed codepoints) is saved with a SHA-256 in `vocabulary.json`. Bidirectional n-grams combine alpha-smoothed left/right conditionals as `log P(c|left) + log P(c|right) - log P(c)`; this product-of-experts approximation is not a normalized joint model. The saved BharatDLM position file gives only `first_correct`, not the predicted character. Accordingly, the pair file compares correctness outcomes at the same position, not exact output strings. No inferential p-values are reported because positions cluster within records and source groups and this is one mask seed.

This result is exploratory on the already-inspected test split. Alpha tuning used dev only; model orders were predeclared. The models have not been evaluated across the full mask/training-seed design or a new confirmatory test set. The observed gap is a reason to strengthen baselines and protocol, not a claim of general superiority.

## Reproduction of the previously quoted sanity figures

The v2 mask-101 artifacts were independently joined to the corrected manifest and checked position-by-position. Each training seed has 1,686 test records and 47,308 masked positions. Always-space is 8,418/47,308 = 17.794% micro on each seed, and 17.610% macro when averaging each record's masked-position accuracy. BharatDLM is 18.295%, 18.265% and 17.904% micro across training seeds; its saved record-macro scores are 18.175%, 18.141% and 17.720%, averaging 18.012%. Thus the quoted 18.02% is reproduced as the mean of the three saved seed-level **record-macro** values (rounding). The quoted 17.73% does not match the independently computed always-space micro or record-macro estimand from the available saved mask-101 positions; its original source/aggregation was not found. Do not silently treat 17.73% and 18.02% as same-definition paired metrics.

Exact seed/source numerators, denominators and matched correctness outcomes are in `benchmarking/results/v2-sanity-reproduction/metrics.csv` and `v2_sanity_paired_positions.csv`. The new mask-202 table is a different mask set and is not used to explain the v2 figures.

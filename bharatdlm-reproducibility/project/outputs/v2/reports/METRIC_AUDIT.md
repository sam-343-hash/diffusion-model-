# Metric definitions and audit

- `macro_accuracy`: mean across test records of that record's correct masked characters divided by its scored masked characters. Each record receives equal weight.
- `micro_accuracy`: sum of correct masked characters divided by all scored masked characters, pooling positions across records.
- `sd_training_seed_*`: sample standard deviation across the three independent checkpoints, not a test-record bootstrap interval.
- Paired comparison CSV intervals resample test records within a checkpoint (2,000 bootstrap resamples); they do not cover training-seed variability.

The benchmark CSVs contain both macro and micro accuracy in each method summary. The test seed aggregate reports the mean and sample SD across training seeds for both measures. The independent audit's previous benchmark `final_accuracy` was a macro average; it is relabeled as `macro_accuracy` in the separate corrected results and previous-versus-corrected comparison.

The final corrected run used 1,686 records and 898,852 masked positions per checkpoint. The denominator of micro accuracy is therefore the total number of scored positions, not the number of records. The paired CGR word-probed versus baseline macro differences and confidence intervals by seed are in `test_results/seed*_comparisons.csv`.

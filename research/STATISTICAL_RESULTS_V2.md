# Statistical results: paired 5-gram versus BharatDLM

## Estimands

For every `(training seed, mask seed, record, masked position)`, predictions were matched by record and position. The paired difference is **bidirectional 5-gram correctness minus BharatDLM baseline first-commit correctness**. First, position correctness is averaged within record for record-macro results. For the overall robustness summary, each record's paired difference is averaged over all 15 cells before any resampling; masks and checkpoints are not treated as independent documents.

The main cluster interval is a source-stratified source-group bootstrap: sample `IndicCorpV2` groups with replacement within IndicCorpV2 and `PHINC` groups with replacement within PHINC, retaining all records of each selected group. This preserves the observed two-corpus composition. Composite cluster keys are `(source_corpus, source_group_id)`. The random seed is 20301230; 10,000 percentile-bootstrap replicates were run for each cell, each training-seed average, and the overall repeated-cell average. The pooled micro estimand weights every masked position across the finite cells. The macro estimand first averages records within each source and then gives the two sources equal weight.

## Group structure and matching

There are 1,686 test records: 1,000 IndicCorpV2 records in 358 source groups, and 686 PHINC records in 686 singleton groups. IndicCorpV2 test group sizes range from 1 to 71 records (median 1, mean 2.79); PHINC group size is 1 throughout. Source-group identifiers do not cross train/dev/test. Using the source corpus in the key avoids collisions between datasets.

All 15 cells have 1,686 records. The paired outcomes cover 47,167–47,418 target positions per mask. The baseline fairness audit confirms no missing manifest/result IDs, duplicate method-position keys, or target mismatches. The overall bootstrap averages the 15 paired cell outcomes within each record before resampling, so repeated masks do not inflate the sampling count.

## Overall paired result

Across all 15 cells, the average paired record-macro difference without source reweighting is **+16.448 percentage points**. Under the preselected equal-source macro estimand, the effect is **+16.078 points** with source-group clustered 95% percentile CI **[+15.737, +16.406]**. The pooled micro effect is **+15.951 points**, cluster 95% CI **[+15.577, +16.311]**. Both intervals are above zero for this finite, post-hoc comparison.

The record-bootstrap sensitivity interval for the equal-source macro effect is **[+15.781, +16.385]**; the record-bootstrap pooled micro interval is **[+15.687, +16.226]**. Source-group clustering modestly widens the intervals here; it does not change the sign or qualitative uncertainty interpretation. The source-group interval accounts for dependence among IndicCorpV2 segments sharing a source file/group, conditional on the available groups. It does not capture uncertainty from new corpora, new training seeds, a new masking design, or unobserved distribution shifts.

The mean record-level paired difference is +16.448 points with paired standard deviation 6.329 points; the descriptive paired standardized effect (Cohen d_z) is 2.599. These summarize the repeated-cell average and are not a population-wide model effect.

## Per-cell source-stratified macro intervals

Each row is a paired 5-gram-minus-BharatDLM first-commit difference in percentage points, source-macro point estimate and source-group clustered 95% interval.

| Training seed | Mask seed | Difference [95% CI] |
|---:|---:|---:|
| 13 | 202 | +15.99 [15.48, 16.52] |
| 13 | 303 | +15.56 [15.03, 16.09] |
| 13 | 404 | +16.14 [15.63, 16.65] |
| 13 | 505 | +15.82 [15.32, 16.33] |
| 13 | 606 | +15.94 [15.43, 16.46] |
| 21 | 202 | +15.98 [15.48, 16.49] |
| 21 | 303 | +15.67 [15.13, 16.21] |
| 21 | 404 | +16.17 [15.67, 16.69] |
| 21 | 505 | +15.83 [15.33, 16.34] |
| 21 | 606 | +16.02 [15.52, 16.52] |
| 42 | 202 | +16.52 [16.00, 17.06] |
| 42 | 303 | +16.05 [15.50, 16.56] |
| 42 | 404 | +16.72 [16.20, 17.24] |
| 42 | 505 | +16.30 [15.77, 16.81] |
| 42 | 606 | +16.45 [15.96, 16.94] |

The paired direction is consistent across all 15 observed cells and both corpora. This consistency is conditional on the three saved training seeds and five masks, not a claim about all model trainings or future test samples.

## Separate finite-seed variability

For the source-macro paired effect averaged over the five masks, the estimates are 15.892 points (training seed 13), 15.935 points (seed 21), and 16.407 points (seed 42). This is **training-seed variability** for the fixed mask set. Averaged over the three training seeds, mask-seed effects are 16.163 (202), 15.760 (303), 16.343 (404), 15.986 (505), and 16.138 points (606). This is **mask-seed variability** for the fixed checkpoints. The ranges are about 0.52 and 0.58 points, respectively. These are separate summaries of a finite crossed design; they are not independent variance components estimated from a large random-effects sample.

## Source-level comparison

Averaged across the saved cells, IndicCorpV2 has 36.12% 5-gram micro accuracy and 18.54% BharatDLM micro accuracy, with a 18.07-point record-macro paired difference. PHINC has 30.61% 5-gram micro and 17.20% BharatDLM micro, with a 14.09-point record-macro paired difference. Source-specific values for each cell are in `source_metrics_by_cell.csv`.

## McNemar interpretation

The data are paired at the record level, but IndicCorpV2 records share source groups and masks repeat records. Standard McNemar p-values would assume independent paired records and would understate uncertainty if within-group dependence is present. Therefore no ordinary McNemar p-value is reported. Per-cell baseline-only and n-gram-only exact-record discordance counts are present in `all_cell_metrics.csv`; they are descriptive. Source-group bootstrap intervals provide the inferential sensitivity analysis used here.

## Files and reproducibility

- `benchmarking/results/all-mask-analysis/record_level_paired_metrics.csv`: record/method/cell paired outcomes.
- `benchmarking/results/all-mask-analysis/source_metrics_by_cell.csv`: per-source metrics.
- `benchmarking/results/all-mask-analysis/cluster_bootstrap_5gram_vs_bharatdlm.csv`: all 19 bootstrap analyses, including record-bootstrap comparators.
- `benchmarking/results/all-mask-analysis/cluster_bootstrap_details.json`: source-specific intervals and group-size detail.
- `benchmarking/scripts/cluster_bootstrap_baselines.py`: reusable sampler and paired analysis implementation.

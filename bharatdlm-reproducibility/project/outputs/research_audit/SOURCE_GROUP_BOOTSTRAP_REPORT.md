# Source-group cluster bootstrap sensitivity analysis

## Scope

This is a post-hoc sensitivity analysis of saved test outputs. No model was retrained, no benchmark cell was rerun, and no held-out record or method was changed. The analysis uses the corrected manifest at `outputs/v2/data/group_modelview_v2_manifest.csv` (SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`), v2's three `seed*_item_results.csv` files, and all 15 v3 `item_results.csv` files. It also reads the existing v3 `paired_difference_all_cells.csv` and the final validation record.

Input schemas were inspected before analysis. The manifest keys are `row_id`, `source_corpus`, `source_group_id`, and `split`. Both result formats identify items with `record_id`; v3 adds per-record `micro_accuracy` and both formats contain `macro_accuracy`, `correct_masked_characters`, and `scored_masked_characters`. Item keys were checked as `(cell, record_id, method)`. Every cell had 1,686 unique test records, all seven required methods (baseline plus six CGR methods), and no duplicate result keys. Training/mask seed fields matched their file/cell identities. All result IDs and corpus labels matched the corrected manifest; no test IDs were missing or unmatched. Paired outcomes are calculated directly as CGR minus baseline from the matched item rows.

## Sampling frame and group structure

The held-out set has 1,686 records and 1,044 source groups. There were no source groups crossing train/dev/test. Raw `source_group_id` values were globally unique across source corpora in the full corrected manifest, so a composite key was not necessary; checks nevertheless used `(source_corpus, source_group_id)` for split integrity.

| Test corpus | Records | Source groups | Group-size distribution (records per group: number of groups) |
| --- | ---: | ---: | --- |
| IndicCorpV2 | 1,000 | 358 | 1:185, 2:45, 3:40, 4:29, 5:21, 6:11, 7:8, 8:5, 9:4, 10:2, 11:1, 12:2, 13:1, 14:1, 15:1, 18:1, 71:1 |
| PHINC | 686 | 686 | 1:686 |
| **Total** | **1,686** | **1,044** | — |

The largest IndicCorpV2 source group contributes 71 segments. Consequently, independent-record resampling is not the only plausible uncertainty model. The group structure is also uneven, and most PHINC records are singleton groups; these facts limit how much clustering can be estimated from this test set.

## Bootstrap design

The primary estimand is the average record-level macro-accuracy difference (CGR minus baseline). For v3, the 15 observed training-seed × mask-seed cell differences are averaged within each record first; the 15 cells are not treated as independent test sets, and repeated masks of an example do not increase the bootstrap sample size. For the v2 sensitivity result, the three observed training-seed differences at mask seed 101 are averaged within record. Training seeds and mask seeds are fixed finite design levels here. The intervals do not estimate variation over new training seeds, new mask seeds, or model training.

Each replicate samples source groups with replacement within each corpus, drawing the observed number of groups for that corpus, and keeps all records in every selected group. Each corpus's replicate estimate is combined using its fixed observed test-set record weight for macro accuracy. Thus records remain paired by ID and the corpus contribution is held to the observed corpus mix. This is a source-dataset-stratified cluster bootstrap; it targets repeated samples of source groups within these two observed corpora, conditional on the fixed model/mask grid.

We ran 10,000 replicates for each method, metric, and grid. The RNG uses NumPy `default_rng`; the base seed is 8,675,309, with deterministic offsets by grid, metric, and method index recorded in `source_group_bootstrap_results.csv`. Percentile endpoints use the 2.5th and 97.5th quantiles with linear interpolation. Repeating the full analysis with the same inputs and seed reproduced both result CSVs byte-for-byte.

Micro-accuracy sensitivity uses the pooled paired character estimand: sum of (CGR correct masked characters minus baseline correct masked characters) divided by the baseline scored masked-character total. The denominator is verified equal between paired methods per record. For each replicate, corpus-specific ratios are combined with fixed observed corpus shares of baseline scored characters. This is not an average of per-record micro accuracies.

## v3 macro-accuracy comparison

Intervals are differences in accuracy units. The existing record-bootstrap intervals are the saved 2,000-replicate intervals. The cluster intervals below use the new 10,000-replicate analysis. The separately recomputed record-bootstrap column in the companion CSV uses the new analysis's RNG and replicate count, allowing a like-for-like interval-width sensitivity comparison.

| CGR method | Existing record bootstrap 95% CI | Source-group cluster bootstrap 95% CI |
| --- | --- | --- |
| `cgr_token_entropy` | [-1.283e-5, 4.492e-6] | [-1.204e-5, 4.308e-6] |
| `cgr_token_probed` | [-3.533e-5, 8.870e-6] | [-3.536e-5, 8.621e-6] |
| `cgr_token_stored` | [-3.288e-5, 1.052e-5] | [-3.285e-5, 9.973e-6] |
| `cgr_word_probed` | [-4.969e-5, 2.306e-5] | [-4.997e-5, 2.294e-5] |
| `cgr_word_probed_joint` | [-4.898e-5, 2.322e-5] | [-5.048e-5, 2.177e-5] |
| `cgr_word_stored` | [-5.117e-5, 2.152e-5] | [-5.056e-5, 2.218e-5] |

All six cluster intervals include zero. Their widths are close to the corresponding 10,000-draw record-bootstrap widths (cluster/record width ratios range from 0.98 to 1.02). The cluster analysis therefore changes the sampling unit and makes the dependence assumption explicit, but does not materially widen these intervals in this dataset. This similarity is a sensitivity result, not proof that the source segments are independent or that the intervals cover all uncertainty.

## Micro and v2 sensitivity results

All six v3 micro-difference cluster intervals also include zero. The point estimates and 95% intervals are in `source_group_bootstrap_results.csv`; for example, `cgr_token_entropy` is -4.23e-6 [-1.43e-5, 5.71e-6], and `cgr_word_probed` is -4.23e-6 [-3.69e-5, 2.82e-5].

The three-training-seed v2 macro sensitivity intervals likewise include zero for all six methods. Those estimates are included in the result CSV, but should not be treated as a new independent comparison to v3: v2 and v3 reuse the same held-out records and checkpoints, and v3 reuses that test set across repeated masks.

The comparison table `record_vs_cluster_bootstrap.csv` places the six v3 saved record-bootstrap intervals beside the new cluster intervals and includes newly recomputed record intervals. `source_group_bootstrap_results.csv` additionally contains all six methods for v2/v3, macro/micro estimands, means, endpoints, seed, replicate count, and design notes.

## Validation and limitations

- All 3 v2 and 15 v3 evaluation cells had the same 1,686 manifest test IDs, with matching dataset labels and no duplicate `(cell, record_id, method)` keys.
- Baseline subtraction is paired within each record and cell. V3 cell differences are averaged per record before either resampling scheme.
- The deterministic cluster sampler keeps each sampled group intact and samples separately by corpus; unit tests cover whole-cluster retention, paired aggregation, and repeatability.
- Re-running the full 10,000-replicate analysis with the recorded seeds produced identical result CSV hashes.
- No benchmark, training, or held-out evaluation was rerun.
- The inference is conditional on the three observed training seeds and (for v3) five observed mask seeds. It does not capture model-training or mask-randomness uncertainty.
- Only 358 IndicCorpV2 groups are available, and one contains 71 test segments. Cluster-bootstrap coverage with this uneven group structure is not guaranteed. Treat the intervals as sensitivity evidence; they do not establish a definitive population-level confidence interval.
- The results do not justify selecting a CGR method or claiming accuracy improvement. All estimates are small and all reported intervals include zero.

## Defensible paper wording

> As a post-hoc sensitivity analysis, we recomputed paired CGR-minus-baseline accuracy differences using a source-group cluster bootstrap stratified by corpus (10,000 percentile replicates; fixed NumPy seed). For v3, repeated mask-seed and training-seed cell differences were averaged within each test record before resampling, so the 15 cells were not treated as independent test sets. The source-group intervals were similar in width to record-level bootstrap intervals, and all six macro-accuracy intervals included zero. This analysis is conditional on the observed training and masking seeds and the available source groups; it does not capture training or masking randomness, and the uneven IndicCorpV2 cluster sizes limit population-level inference. We found no evidence here of a consistent CGR accuracy improvement.

This paragraph should accompany, not replace, the original benchmark methods and the explicit post-hoc/exploratory description of v3.

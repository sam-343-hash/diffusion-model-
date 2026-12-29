# Independent v3 results recomputation

## Scope and method

`audit_recompute.py` reads each of the 15 per-cell item CSVs and one cell position CSV at a time. It does not load the 3.3 GB consolidated position file or the 13 GB SQLite ledger. It independently verifies the manifest/checkpoint bindings, regenerates every mask from the record-ID-keyed masking function, compares paired test IDs/positions across methods, recomputes item-level summaries, paired differences, seeded record bootstraps, pooled metrics, AUROC, and lowest-confidence-decile accuracy.

Run:

```sh
PYTHONPATH=work/pydeps python3 outputs/research_audit/audit_recompute.py
```

## Integrity findings

- 15 cells × 25 methods × 1,686 records = 632,250 item-method rows; no duplicate `(record_id, method)` keys.
- 17,711,475 per-position rows, matching the v3 validation total. For every cell, all methods have the same `(record_id, masked_position)` keys as baseline; no duplicate method-position keys were found.
- The actual v3 record-ID mask generator reproduced all 1,686 masks for each of the five mask seeds. Each mask was identical across all three training checkpoints for the same mask seed.
- The 33,710-row manifest digest is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`. Group, full-text, and 64-character model-view cross-split collision counts are zero. All three checkpoint states load and bind this digest.
- Independently calculated cell macro accuracy, cell micro accuracy, all-cell macro means, pooled micro accuracy, paired mean differences, and all stored bootstrap interval endpoints matched the saved tables within 2e-12.
- Independently recalculated all 375 cell × method AUROCs and lowest-confidence-decile accuracies matched the saved confidence table within 2e-12.
- For the three word-method pairs, raw position CSVs independently show identical remasked-position sets and identical first-commit correctness vectors in all 25,290 paired records. Final-correctness vectors match in all probed-vs-joint pairs and in 25,289/25,290 stored-vs-probed and stored-vs-joint pairs. Token IDs were not persisted, so exact output strings remain unavailable.

## Independently recomputed headline metrics

Macro is the equal-weight average of 1,686 record-level masked-character accuracies inside each cell, then equal-weighted across 15 cells. Pooled micro accuracy sums correct masked characters over all scored masked characters across the 15 cells.

| Method | Macro mean over cells | Pooled micro accuracy |
| --- | ---: | ---: |
| baseline | 0.1789512443 | 0.1801515684 |
| cgr_token_entropy | 0.1789474348 | 0.1801473339 |
| cgr_token_probed | 0.1789376982 | 0.1801374533 |
| cgr_token_stored | 0.1789396447 | 0.1801402763 |
| cgr_word_probed | 0.1789380981 | 0.1801473339 |
| cgr_word_probed_joint | 0.1789380981 | 0.1801473339 |
| cgr_word_stored | 0.1789369351 | 0.1801459223 |

The full 25-method independent table is [RESULTS_RECOMPUTATION.csv](RESULTS_RECOMPUTATION.csv). It is a recomputation of saved outputs, not a new run or a replacement for the original artifacts.

## Paired differences and interpretation

All six CGR method mean paired macro differences versus baseline are slightly negative over the all-cell grid. Their saved record-bootstrap intervals include zero:

| CGR method | Difference | 95% record-bootstrap interval |
| --- | ---: | ---: |
| cgr_token_entropy | -0.0000038 | [-0.0000128, 0.0000045] |
| cgr_token_probed | -0.0000135 | [-0.0000353, 0.0000089] |
| cgr_token_stored | -0.0000116 | [-0.0000329, 0.0000105] |
| cgr_word_probed | -0.0000131 | [-0.0000497, 0.0000231] |
| cgr_word_probed_joint | -0.0000131 | [-0.0000490, 0.0000232] |
| cgr_word_stored | -0.0000143 | [-0.0000512, 0.0000215] |

Per-cell intervals independently match the saved bootstrap calculations. For training-seed and mask-seed comparisons, the implementation averages repeated cell differences within record ID before resampling record IDs; it does not treat repeated masks on one record as independent test examples. The all-grid bootstrap also averages all 15 cell differences within each record ID before resampling.

However, the bootstrap sampling unit is still the record ID. IndicCorpV2 contains multiple segments from one source line; those records are kept together in a split but are not clustered together by the reported bootstrap. The saved confidence intervals therefore do not address possible within-source-line dependence. A source-group bootstrap sensitivity check is needed before paper-level inferential claims.

The extension is post-hoc exploratory because v2 test results were inspected and v3 reuses the same held-out records and frozen checkpoints. The small CGR differences and overlapping intervals do not support an improvement claim.

## Confidence metric meaning

AUROC ranks `first_entropy_confidence = 1 - normalized predictive entropy` against binary correctness of the first committed character prediction. This is a discrimination/ranking measure, not calibration and not a probability of correctness. The first-probability bins are descriptive calibration summaries. Confidence positions refer only to masked characters; they are not independent examples when several positions belong to one record.

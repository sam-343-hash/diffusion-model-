# Metric audit: correctness and error detection

## Target and score semantics

Every row in a position-results file represents an originally masked test position; `first_correct=1` means the first committed predicted character equals the held-out character. This is the positive class for correctness detection. The field is not a visible-position label. We verify unique `(record_id, position, method, training_seed, mask_seed)` keys and common baseline/method position sets in the existing audit. The new metric script reads only these masked-position rows.

I found no label-orientation bug in the independent audit: it uses `first_correct` as the positive class with normalized entropy confidence. The discrepancy is that the production function uses top-1 probability while the independent calculation uses entropy confidence, not that the independent labels were reversed.

`first_probability` is the predicted top-1 class probability. `first_entropy_confidence` is normalized entropy confidence, where higher means a sharper predictive distribution. For correctness AUROC, each is scored against `first_correct`. For error detection, use label `1-first_correct` and score `1-confidence`; inverting labels without inverting score would be wrong. Ties receive half-credit through ROC AUC. A one-class target returns N/A. Error PR-AUC uses average precision with the error class positive and the inverted confidence score.

## Results and conventions

`benchmarking/results/metric-audit-c12da13/metrics.csv` has all 375 method-cell combinations, including top-1 AUROC, normalized-entropy AUROC, correctly oriented error AUROC and error PR-AUC for both confidence families, top-1 correctness Brier and equal-width 10-bin ECE, plus low/high confidence decile accuracy. `metrics_reliability_bins.csv` has the occupied bins. ECE uses count-weighted absolute calibration gap on equal-width probability bins; 1.0 is included in the final bin. Brier is appropriate here only for the binary event “first committed token is correct,” with top-1 probability as confidence. It is not the multiclass Brier score.

Across the 15 baseline cells, the mean top-1 correctness AUROC and equivalently oriented error AUROC are 0.52751. Normalized entropy confidence AUROC is 0.50156. Error PR-AUC means are 0.84002 (top-1 error score) and 0.82937 (entropy error score); these values depend on the high error prevalence and must be read alongside the per-cell prevalence/accuracy. Error AUROC equals correctness AUROC here because both score and binary label are inverted; it is not evidence of a separate better metric.

The output is grouped by each training-seed × masking-seed cell and method. It is not a pooled independent-test interval. Repeated masks reuse documents and source groups.

## Regression tests

Tests cover tie credit, one-class/empty-error behavior, score and label inversion, ECE/Brier definition and deterministic confidence-decile tie ordering. See `bharatdlm-reproducibility/project/outputs/research/test_metric_validation.py` and the recorded test log.

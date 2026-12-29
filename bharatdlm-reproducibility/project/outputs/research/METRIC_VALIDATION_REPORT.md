# Confidence metric validation

The two saved columns implement differently named confidence scores: `first_probability` is the predicted top-1 class probability; `first_entropy_confidence` is `clip(1 - H(p)/log(V), 0, 1)`. Both are oriented so larger should rank more reliable predictions. The prior implementations used different columns for a generic AUROC label. This branch recomputes both directly from all 15 compressed v3 position-result files, preserving each cell and method separately.

Outputs: `metric_validation_all_cells.csv` and `metric_validation_all_cells_reliability_bins.csv`. The 10-bin convention uses equal-width intervals on [0,1], includes p=1 in the final bin, and reports occupied bins. ECE is the count-weighted absolute difference between average probability and observed first-commit correctness. Brier is mean squared error for that binary correctness event. Low/high deciles use ceil(0.1N), with stable row order for ties.

Across the 15 baseline cells, mean top-1-probability AUROC is 0.52751 and mean normalized-entropy-confidence AUROC is 0.50156. These are different estimands; the latter is near chance in these saved outputs. This does not validate either as a calibrated probability, and no method selection is based on this result. The full per-cell results, not only averages, are authoritative.

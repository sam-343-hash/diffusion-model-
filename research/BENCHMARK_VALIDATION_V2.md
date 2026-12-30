# BharatDLM benchmark validation

## Scope and status

This report validates the available real-data v2 and v3 results and adds character n-gram baselines on the five frozen v3 mask sets. It does not retrain BharatDLM. The v3 mask study is a post-hoc exploratory robustness extension: the same 1,686 held-out records are reused across masks, so five masks are not five independent test sets.

The corrected group/model-view-safe manifest contains 33,710 records: 30,338 train, 1,686 development, and 1,686 test. Its uncompressed content SHA-256, which is the digest bound into checkpoints, is `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`. The compressed artifact SHA-256 is `661e99d01a24076c9a6429a79093774baf6311941a64dacc718339542f72b72d`. The recorded split audit has no cross-split source groups or model-view duplicates. The saved validation report lists all 15 checkpoint-seed × mask-seed cells complete and verifies identical test IDs, mask manifests, forward hooks, and MC budgets.

## Matched evaluation

Every baseline prediction was joined to saved BharatDLM `baseline` first-commit outcomes by `(training_seed, mask_seed, record_id, position)`. All methods use the same target keys and NFC `text[:64]` Unicode-codepoint view. For the five masks, the counts are:

| Mask seed | Test records | Paired masked positions |
|---:|---:|---:|
| 202 | 1,686 | 47,193 |
| 303 | 1,686 | 47,167 |
| 404 | 1,686 | 47,200 |
| 505 | 1,686 | 47,418 |
| 606 | 1,686 | 47,175 |

All nine count baselines contain one row per target position, with no duplicate method-position keys. All 15 BharatDLM cells have the same keys as their corresponding mask manifest. The reference character and source/script metadata match the corrected manifest. The n-gram fit routine receives training rows only; alpha was selected on development data from `{0.01, 0.1, 1.0}` and frozen at 0.01. Before prediction, every masked location in the input view is replaced with a sentinel. The predictor receives only that corrupted view and a position; the target is used to score after prediction.

## Context comparability

Boundaries and normalization match, but the information available is not identical. BharatDLM has bidirectional self-attention over the complete 64-codepoint view (visible characters plus mask markers). The bidirectional order-5 count model uses at most four adjacent visible codepoints on each side and stops at another masked position; it backs off when a complete local context is unavailable. Thus this is a matched-target, matched-preprocessing comparison, not a context-capacity-matched comparison. The n-gram wins below cannot isolate architecture quality.

## Main result

Across the 15 frozen v3 cells, the bidirectional 5-gram averages 33.966% micro accuracy and 34.343% record-macro accuracy. BharatDLM averages 18.015% micro and 17.895% record-macro first-commit accuracy on the same positions. The mean paired record-macro advantage for the 5-gram is 16.448 percentage points; the pooled position-weighted difference is also provided in `benchmarking/results/all-mask-analysis/all_cell_metrics.csv`. These are descriptive estimates over a finite 3 × 5 design.

The paired record-macro difference is positive for every training seed and every mask seed. It is not evidence that CGR improves BharatDLM: this comparison is against count baselines, and CGR method comparisons remain in the frozen v3 outputs. The 15 cells do not create independent held-out sets.

## Complete outputs

`benchmarking/results/all-mask-analysis/` contains 135 cell × baseline rows, source-stratified metrics, 227,610 per-record paired outcomes, 45 method × mask character metric rows, source/mask character metrics, and reproducible source-group bootstrap summaries. `benchmarking/results/baseline_fairness_audit.json` records the matching audit. Baseline execution logs are preserved next to each run; the first mask-303 run had an interrupted duplicate process, and a separate clean rerun supplies the validated mask-303 file.

`bharatdlm-reproducibility/results/csv-json/outputs/v3_mask_robustness/reports/FINAL_RESULTS_VALIDATION.json` remains the authoritative validation of the saved BharatDLM cells and method-control budgets. Historical v2/v3 files were not overwritten.

## Compute and limits

The saved v3 environment reports macOS ARM64, Python 3.14.6, PyTorch 2.14.1, CPU inference, no CUDA and no MPS. Current shell Python 3.14.6 does not import PyTorch, so neural unit tests could not be rerun here. The additional n-gram, pairing, and cluster tests pass. No new neural model evaluation or training was launched.

# Benchmark protocol

## Completed baseline cell

- Data: corrected frozen group/model-view manifest, SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.
- Fit split: train only, 30,338 records. No dev tuning in this first fixed-parameter run. Evaluation: held-out test, 1,686 records.
- View: first 64 Unicode codepoints, as in frozen model views.
- Mask: exact saved mask-seed-202 manifest. Each model sees the same test record and masked positions; masked positions are replaced together by a sentinel and prediction is scored at each target.
- Models: fixed space; training majority; left n-gram orders 1, 2, 3 and 5; bidirectional product-of-experts n-gram orders 2, 3 and 5. Add-alpha 0.1; contexts with masked neighboring units back off to the visible context and ultimately training unigram. No count or vocabulary is fit on dev/test.
- Metrics: exact correct masked positions / exact masked positions (micro), source-wise correct/positions, saved BharatDLM `first_correct` at matched positions. Exact emitted BharatDLM strings are unavailable in old artifacts.
- Outputs: JSON configuration, training-view vocabulary, source counts, predictions, paired correctness table, stdout/time log. Baseline prediction file contains all 47,193 targets × nine baseline labels.

## Limits and next fair comparison

This is one masking seed for one set of frozen test records. Training seeds do not apply to non-neural count models. It does not estimate variance across mask seeds, source groups or training sets. V2 and v3 results are post-hoc exploratory. Before selecting n-gram smoothing/backoff parameters, tune on dev with a predeclared grid, freeze the configuration, then evaluate all common mask seeds and report record/source-clustered intervals. Any causal n-gram next-character metric is a different task and must not be presented as directly comparable to bidirectional masked accuracy.

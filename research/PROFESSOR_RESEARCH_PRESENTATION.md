# BharatDLM: professor discussion brief

## Research story

1. **Original idea.** BharatDLM applies confidence-guided remasking to a compact Hindi/Hinglish masked diffusion language model.
2. **What the current benchmark can test.** Saved real-data evaluations contain 1,686 held-out records, three fixed training seeds, and five mask seeds. The v3 masks revisit the same records and are a post-hoc robustness extension.
3. **Baseline discovery.** On the same masked positions, a train-only bidirectional 5-gram with development-selected alpha 0.01 averages 33.97% micro and 34.34% record-macro accuracy. BharatDLM first-commit predictions average 18.02% and 17.90%. The n-gram uses only local visible neighbors, while BharatDLM can attend to the full 64-codepoint view, so the difference does not identify the cause.
4. **Scientific implication.** This prototype has not demonstrated an advantage over simple reconstruction baselines. Confidence-guided remasking should be judged after establishing strong representation and objective baselines.
5. **Proposed next direction.** Compare codepoint, Unicode grapheme-cluster, and Hindi akshara representations with matched source text spans and compute, then separately test whether explicit within-akshara structure helps.
6. **Next experiments.** First add character-span predictions to saved outputs; measure train-vocabulary coverage by source; use dev-only tuning for mask-rate schedules and model capacity; report source-group clustered intervals; then evaluate one frozen final protocol.

## Key numbers

The full mask table, training-seed table, source breakdown, per-record paired outcomes, bootstrap intervals, and character metrics are in `benchmarking/results/all-mask-analysis/`. The verification narrative is `BENCHMARK_VALIDATION_V2.md`. The mask counts are 47,193; 47,167; 47,200; 47,418; and 47,175 positions for seeds 202, 303, 404, 505, and 606, respectively.

## Limitations to say aloud

- v3 is post-hoc exploratory because v2 test outcomes were inspected before this extension.
- Repeated masks share records and are not independent test sets.
- The n-gram comparison is matched in target positions, normalization, and 64-codepoint boundaries, but not in contextual reach or model capacity.
- The saved BharatDLM outcomes do not retain predicted character IDs, so exact restoration strings, character F1, and CER cannot be computed for BharatDLM from these files.
- No new neural training or evaluation was run; current shell Python does not import PyTorch. The recorded v3 run used CPU PyTorch 2.14.1 on ARM64 macOS.

## Demonstration dashboard

Open `research_dashboard/index.html`. It is generated from the checked CSV and JSON outputs and shows unavailable neural reconstruction examples as unavailable rather than substituting text.

A descriptive error-strata table is in [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md): BharatDLM's saved baseline is highly accurate on whitespace but rarely predicts masked non-space word characters, while bidirectional 5-gram accuracy is strongest when visible local context is available. Repeated-mask and subgroup limitations apply.
